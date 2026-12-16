"""WHAT a sample designs -- one class per way of choosing it.

WHY CLASSES
-----------
These started as four module functions with a string switch
(``if shape == "chain": ... elif shape == "single": ...``). That shape was
wrong in three ways that only show up as the set grows:

* every shape re-derived which residues are designable, and the filters
  encode measured bug fixes -- a second copy is how one shape quietly
  reacquires a bug another already fixed;
* "can this structure realise this shape" lived in a lookup table far
  from the shape itself, so adding a shape meant editing two places and
  forgetting the second was silent;
* the knobs were flat per-shape floats (``full_fold_span_min`` shared by
  every shape), so a multi-span could not want shorter spans than a
  single one.

Each shape now owns its feasibility, its knobs and its selection, and the
base class owns everything reusable: the designable pool, residues by
chain, contiguous runs, and the spatial neighbourhood.

SEQUENCE OR SPACE
-----------------
Every shape takes ``spatial``. False -- the default -- selects a
contiguous run of residue numbers, which is what a CDR, a loop or a
linker is. True selects the nearest residues in 3-D instead, which is
what a discontinuous epitope or a packed core is, and is how BoltzGen
selects every region it designs (`data/select/protein.py`, via the
cropper's ``select_cropped_indices``).

A sequence span and a spatial neighbourhood of the same SIZE are very
different tasks: the first is one loop, the second can touch four
strands at once.

Under ``spatial`` the two span knobs carry different units --
``span_min`` is a RADIUS IN ANGSTROM and ``span_max`` a CEILING ON THE
RESIDUE COUNT. That reads oddly until you see what each is for: the
radius asks one physical question the same way in every structure, and
the cap stops the answer running away where the seed lands in a packed
core. BoltzGen bounds its walk by count alone; this is a radius bounded
by a count.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from mol.data.constants import STD_RESIDUES
from mol.design.cdr import as_int

logger = logging.getLogger(__name__)

#: Residues of clear space either side of a span before the next may start.
#: Without it two draws land adjacent, merge, and a multi-span sample is a
#: single-span sample with a wrong label -- corrupting the shape counts.
SPAN_GAP: int = 3

#: The own-chain context a designed region must leave behind, in residues.
#: Below this there is not enough local structure to place the region at
#: all: xid 439 trained at 16.5 A designed-RMSD on spans that ate their own
#: chain, against xid 435's 2.1 A.
MIN_OWN_CONTEXT: int = 20

#: How close two chains must come for a residue to count as "at an
#: interface". The same 5 A the epitope marks use, so the two cannot
#: disagree about the same pair.
INTERFACE_CUTOFF: float = 5.0


def designable(atom_array, eligible: np.ndarray):
    """``(pool, chains, seq_ids, keys)`` -- atoms any shape may design.

    ONE definition, because every filter is a measured bug fix:

    * standard residues only -- a modified amino acid is tokenised one
      token per atom, matches no codeword, and kills the confidence head
      with a shape error (xid 449, ~2% of protenix samples, a day lost);
    * resolved is a property of the RESIDUE -- a partially-resolved one
      leaves ``n_design_atoms != n_tokens * N_SLOTS`` and
      ``codebook_recovery`` returns {} for the whole step (8.7% of spans
      on design_demo).
    """
    categories = set(atom_array.get_annotation_categories())
    pool = np.asarray(eligible, dtype=bool).copy()
    if "mol_type" in categories:
        pool &= np.asarray(atom_array.mol_type).astype(str) == "protein"
    pool &= np.isin(np.asarray(atom_array.res_name).astype(str),
                    list(STD_RESIDUES))
    chains = np.asarray(atom_array.chain_id).astype(str)
    seq_ids = as_int(atom_array.label_seq_id)
    pool &= seq_ids >= 0
    keys = np.array([f"{c}:{s}" for c, s in zip(chains, seq_ids)], dtype=object)
    if "is_resolved" in categories:
        resolved = np.asarray(atom_array.is_resolved).astype(bool)
        broken = set(keys[~resolved].tolist())
        if broken:
            pool &= ~np.isin(keys, list(broken))
    return pool, chains, seq_ids, keys


def composition(atom_array) -> str:
    """Which shapes this structure can realise, as one word.

    BoltzGen keys its whole selection table on this
    (`data/select/protein.py:420-437`): it counts protein and non-protein
    chains BEFORE choosing a task, so a binder task is only drawn where a
    binder makes sense. Reduced here to the distinction our shapes turn
    on -- is anything left to condition on once a whole chain is designed?
    """
    cats = set(atom_array.get_annotation_categories())
    chains = np.asarray(atom_array.chain_id).astype(str)
    mol = (np.asarray(atom_array.mol_type).astype(str) if "mol_type" in cats
           else np.full(len(chains), "protein"))
    real = mol != "water"
    prot = sorted(set(chains[real & (mol == "protein")].tolist()))
    other = sorted(set(chains[real & (mol != "protein")].tolist()))
    if not prot:
        return "none"
    # THE 2x2 BOLTZGEN KEYS ON (`data/const.py:3273-3315`): protein count
    # crossed with "is there anything non-protein". We used to collapse the
    # second axis once there were two protein chains, which was harmless
    # while every shape's target side could be protein -- `nonprot_interface`
    # is the first shape that NEEDS a non-protein chain, and without the
    # split it would be drawn on multi-protein structures that have none and
    # silently fall back.
    if len(prot) > 1:
        return "multi_prot+partner" if other else "multi_prot"
    return "prot+partner" if other else "monomer"


def spec_of(value: Any, **defaults) -> dict:
    """Normalise a shape's config entry.

    Accepts BOTH forms on purpose::

        "single": 0.3
        "single": {"weight": 0.3, "span_min": 5, "span_max": 25}

    A bare number is the weight with every other knob defaulting. This is
    a shorthand, not a compatibility shim: the vast majority of what an
    experiment varies is the weights, and `{"single": 0.5, "chain": 0.5}`
    says that in one line where the long form buries it. The shipped
    config in `mol/config/data.py` always writes the long form, because
    there the per-shape knobs are the point.
    """
    out = dict(defaults)
    if isinstance(value, Mapping):
        out.update({k: v for k, v in value.items()
                    if v is not None and k != "kind"})
    elif value is not None:
        out["weight"] = value
    return out


def kind_of(value: Any, key: str) -> str:
    """Which SHAPES class a `shape` entry asks for.

    The shipped config always writes ``kind`` explicitly::

        "paratope_ball": {"kind": "single", "weight": 0.3, "spatial": True}

    because the key is a FREE NAME and nothing else in the entry says what
    it is. Two fallbacks exist and both are deliberate:

    * a bare number (``"chain": 0.4``) has nowhere to put a ``kind``, and
      the shorthand is worth keeping -- see :func:`spec_of`;
    * an entry whose KEY IS ITSELF A KIND needs no ``kind``, which is what
      lets a test write ``{"single": 1, "chain": 0}`` and mean it.

    Anything else is a name with no kind, and that is an error rather than
    a guess: the alternative is a typo'd kind silently becoming a shape
    nobody asked for, at a weight somebody did.
    """
    kind = None
    if isinstance(value, Mapping):
        kind = value.get("kind")
    kind = str(kind) if kind else key
    if kind not in SHAPES:
        raise ValueError(
            f"shape entry {key!r} asks for kind {kind!r}, which is not a "
            f"shape. Known kinds: {sorted(SHAPES)}. Give the entry an "
            f"explicit \"kind\" unless its key is already one of them."
        )
    return kind


class DesignShape:
    """One way of choosing what a sample designs.

    Subclasses implement :meth:`select` and declare :attr:`realisable`.
    Everything reusable lives here.
    """

    name: str = "shape"
    #: Compositions this shape can realise; empty means all of them.
    realisable: tuple[str, ...] = ()

    def __init__(self, weight: float = 0.0, span_min: int = 5,
                 span_max: int = 30, spatial: bool = False,
                 interface_bias: float = 0.0,
                 interface_cutoff: float = INTERFACE_CUTOFF,
                 name: Optional[str] = None, multi_chain: bool = False,
                 window: int = 1, **extra: Any):
        #: The CONFIG KEY this instance was built from, which is not the
        #: same as its kind. `SHAPES` maps kind -> class, and a config may
        #: name the same kind more than once, so the instance carries the
        #: key and `kind` carries the class. Without the split there is
        #: exactly one `single` per experiment, and a run cannot hold a
        #: spatial single AND a sequence single at different weights --
        #: which is the whole reason the two are separable knobs.
        self.name = name or type(self).name
        #: Spatial only, and ignored on the sequence path. A ball that is
        #: not stopped by a chain boundary: the seed is drawn on one chain
        #: and the ball takes every designable residue within the radius,
        #: whichever chain it belongs to. That is a different task from
        #: `interface` -- it designs BOTH sides of whatever it lands on
        #: rather than one side of a split, and it needs no split to exist,
        #: so it is realisable on a monomer with two domains in contact.
        self.multi_chain = bool(multi_chain)
        #: Residues of SEQUENCE CONTEXT each selected residue drags in with
        #: it, on its own chain. 1 = off, which is what most shapes ship.
        #:
        #: WHY IT EXISTS. A rank-ordered selection -- `InterfaceRegion`,
        #: or any `spatial` ball -- picks residues by distance, and
        #: distance order is scattered in SEQUENCE order. Measured on xid
        #: 532, `design/span_pieces` sat at a median of 26.5: the designed
        #: region was ~27 disjoint fragments, under two residues each.
        #: That is a scatter, not a region, and it is what drove that
        #: run's `rmsd_designed` (median 11.3 A) against xid 533's 3.2 A
        #: on the same codebase.
        #:
        #: BoltzGen does not have this problem because its distance-ordered
        #: walk drags a contiguous window in with every token it accepts
        #: (`data/crop/multimer.py:368-401`, `neighborhood_size` 2-18
        #: sampled per sample). Their region is compact in space AND made
        #: of runs. This is that, as one knob.
        self.window = max(1, int(window))
        self.weight = max(0.0, float(weight))
        #: ``span_min`` read as ANGSTROM -- what it means when `spatial`.
        #: Kept before the int cast so a fractional radius survives; as a
        #: residue count 8.5 is meaningless, as a distance it is not.
        self.radius = float(span_min)
        self.span_min = int(span_min)
        self.spatial = bool(spatial)
        #: Under `spatial` this is a CEILING ON THE RESIDUE COUNT, not on a
        #: length -- BoltzGen's ``max_tokens`` (`data/crop/multimer.py:413`,
        #: where the distance-ordered walk stops). The radius alone has a
        #: long right tail: measured on 40 design_train structures a 10 A
        #: ball holds a median 18 residues, but 15 A exceeds 25 residues
        #: 93% of the time and reaches 86 -- a sub-domain, not a region.
        #: The cap is what keeps a ball a region when the seed lands in a
        #: dense core.
        #:
        #: The `max()` is SEQUENCE-ONLY. There both knobs are residue
        #: counts and a max below a min is incoherent, so raising it is a
        #: kindness. Spatially they are a count and a DISTANCE, and the
        #: same line would read `span_max = max(10 A, 15 residues)` -- it
        #: silently raised every cap to the radius, which is how a cap of
        #: 15 under a 40 A radius came back as 40.
        self.span_max = (int(span_max) if self.spatial
                         else max(int(span_min), int(span_max)))
        self.interface_bias = float(interface_bias)
        self.interface_cutoff = float(interface_cutoff)
        self.extra = extra

    @property
    def kind(self) -> str:
        """The registry name -- what this shape IS, not what it is called.

        Branch on this, never on `name`: `name` is a config key an
        experiment chooses freely.
        """
        return type(self).name

    def __repr__(self) -> str:
        size = (f"r={self.radius:g}A<={self.span_max}res" if self.spatial
                else f"{self.span_min}-{self.span_max}")
        scope = ",multi-chain" if (self.spatial and self.multi_chain) else ""
        tag = "" if self.name == self.kind else f"{self.name}:"
        return (f"{tag}{type(self).__name__}(weight={self.weight:.3f}, {size}, "
                f"{'spatial' if self.spatial else 'sequence'}{scope})")

    # ---- feasibility -----------------------------------------------------
    def feasible(self, comp: str) -> bool:
        """Can this shape be realised on a structure of composition `comp`?

        Asked per sample and used to renormalise the weights, so a shape
        that could only fall back never consumes a draw. Lives on the
        shape rather than in a table, so adding a shape cannot leave the
        table half-updated.
        """
        return not self.realisable or comp in self.realisable

    # ---- shared selection helpers ---------------------------------------
    @staticmethod
    def residues(pool, chains, seq_ids, chain: str) -> list[int]:
        """Sorted designable residue numbers of one chain."""
        return sorted(set(seq_ids[pool & (chains == chain)].tolist()))

    @staticmethod
    def runs(residues: Sequence[int]) -> list[list[int]]:
        """Split residue numbers into maximal consecutive runs.

        A numbering gap is a chain break, and a region that straddles one
        is not contiguous in the structure however contiguous it looks in
        a list.
        """
        out: list[list[int]] = []
        run: list[int] = []
        for r in residues:
            if run and r != run[-1] + 1:
                out.append(run)
                run = []
            run.append(r)
        if run:
            out.append(run)
        return out

    def centroids(self, atom_array, pool, chains, seq_ids, chain: str):
        """``(residue numbers, [n,3] centroids)`` for one chain.

        Used by the spatial path. A residue centroid rather than its CA:
        a spatial neighbourhood should follow the side chains that
        actually pack together, and CA alone misses which way they point.
        """
        on = pool & (chains == chain)
        nums = np.array(sorted(set(seq_ids[on].tolist())))
        coord = np.asarray(atom_array.coord)
        cents = np.stack([coord[on & (seq_ids == n)].mean(axis=0) for n in nums])
        return nums, cents

    def centroids_all(self, atom_array, pool, chains, seq_ids):
        """``(chain ids, residue numbers, [n,3] centroids)`` for EVERY
        designable residue of the assembly.

        The chain-scoped :meth:`centroids` returns residue numbers alone,
        which identify a residue only once the caller has already fixed a
        chain. Across chains that is not an identity: two chains routinely
        both have a residue 42, so a mask rebuilt from bare `seq_ids`
        would design both. This returns the chain alongside the number so
        the pair can be rebuilt unambiguously.
        """
        on = pool
        coord = np.asarray(atom_array.coord)
        pairs = sorted(set(zip(chains[on].tolist(), seq_ids[on].tolist())))
        if not pairs:
            return np.array([]), np.array([]), np.zeros((0, 3))
        ch = np.array([c for c, _ in pairs])
        nums = np.array([int(n) for _, n in pairs])
        cents = np.stack([coord[on & (chains == c) & (seq_ids == n)].mean(axis=0)
                          for c, n in pairs])
        return ch, nums, cents

    def region_of(self, rng, atom_array, pool, chains, seq_ids, chain: str,
                  size: Optional[int] = None,
                  max_take: Optional[int] = None,
                  min_take: int = 0,
                  eligible: Optional[np.ndarray] = None) -> set[int]:
        """A region of `chain` -- a sequence run, or a ball when `spatial`.

        The one place the sequence/space choice is made, so every shape
        gets it by setting a flag rather than by reimplementing it.

        THE TWO BRANCHES ARE SIZED DIFFERENTLY, ON PURPOSE.
        A sequence run is sized in RESIDUES and the caller says how many
        (`size`). A ball is sized in ANGSTROM by ``span_min``, and how
        many residues that comes to is the STRUCTURE's answer, not the
        config's -- which is the whole point of selecting spatially. The
        caller bounds it instead (`min_take`, `max_take`), because the
        bounds that matter are structural: leave the chain enough context,
        and leave a scaffold something to design.
        """
        nums = self.residues(pool, chains, seq_ids, chain)
        if not nums:
            return set()
        if self.spatial:
            return self.ball(rng, atom_array, pool, chains, seq_ids, chain,
                             min_take=min_take, max_take=max_take,
                             eligible=eligible)
        size = max(1, min(int(self.span_min if size is None else size),
                          len(nums)))
        segments = [r for r in self.runs(nums) if len(r) >= size]
        if not segments:
            segments = [max(self.runs(nums), key=len)]
            size = min(size, len(segments[0]))
        seg = segments[int(rng.integers(len(segments)))]
        start = int(rng.integers(0, len(seg) - size + 1))
        return set(seg[start:start + size])

    def ball(self, rng, atom_array, pool, chains, seq_ids, chain: str,
             min_take: int = 0, max_take: Optional[int] = None,
             eligible: Optional[np.ndarray] = None) -> set[int]:
        """Designable residues of `chain` within `span_min` ANGSTROM,
        at most ``span_max`` of them.

        A seed residue is drawn and the ball is taken around its centroid.
        Under `spatial` the two span knobs carry DIFFERENT UNITS, which is
        the one thing to hold on to here:

        ===============  ==========================================
        ``span_min``     the radius, in ANGSTROM
        ``span_max``     a ceiling on the RESIDUE COUNT
        ===============  ==========================================

        Why a radius rather than the N nearest: N nearest is a count
        wearing a distance's clothes. It takes the same number of
        residues from a loosely packed surface loop as from a buried
        core, so "a 15-residue spatial region" is a different physical
        neighbourhood in every sample. A radius is one physical question
        asked the same way everywhere, which is what makes the arm
        interpretable.

        Why a count cap on top of it: the radius has a long right tail.
        A seed in a packed core reaches three times what the same radius
        reaches on a surface loop, so without a ceiling the arm
        occasionally designs a sub-domain and calls it a region.
        BoltzGen bounds its distance-ordered walk the same way, by
        ``max_tokens``/``max_atoms`` (`data/crop/multimer.py:413`) --
        ours is a radius bounded by a count, theirs a count alone.

        `min_take`/`max_take` are STRUCTURAL floors and caps -- the
        caller's, not the config's (see `region_of`), so they bracket the
        config cap rather than being bracketed by it: a ball must leave
        the chain its context whatever ``span_max`` says. The nearest
        residues are the ones kept when a cap bites, and the
        next-nearest the ones added when the floor does, so every
        adjustment leaves it a ball.
        """
        order, cents = self.centroids(atom_array, pool, chains, seq_ids, chain)
        if not len(order):
            return set()
        seed = self._seed(rng, atom_array, pool, chains, seq_ids, chain,
                          order, eligible)
        d = np.linalg.norm(cents - cents[seed], axis=-1)
        take = int((d <= self.radius).sum())      # >= 1: the seed itself
        take = min(take, int(self.span_max))      # the config's ceiling
        take = max(take, int(min_take), 1)        # the caller's floor
        if max_take is not None:
            take = min(take, int(max_take))       # the caller's ceiling
        take = max(1, min(take, len(order)))
        return set(order[np.argsort(d)[:take]].tolist())

    def _seed(self, rng, atom_array, pool, chains, seq_ids, chain: str,
              order: np.ndarray, eligible: Optional[np.ndarray]) -> int:
        """Index into `order` of the residue the ball is centred on.

        Uniform, unless ``interface_bias`` wins its coin -- in which case
        the seed is drawn from the residues of this chain that touch
        another one, so the ball lands ON the binding site rather than
        somewhere that happens to include it.

        This exists because the knob was INERT here. `interface_bias`
        shipped at 0.5 and was read only by the sequence path
        (`task._design_span`), so every `spatial: true` arm silently
        trained without it -- a config saying "half my regions are
        interfaces" while none of them were. Seeding is the spatial
        analogue of that path's three stages: there the bias filters the
        segments, weights them by contact count and restricts the window
        start; here the one draw that decides everything is the seed.

        THE RNG CONTRACT holds, as it must for the sequence path: the
        coin is tossed before the structure is consulted, so a monomer
        consumes the same draws as a complex. A structure with no
        contacts falls back to the uniform draw rather than refusing --
        a monomer has no interface and that is not an error.
        """
        uniform = int(rng.integers(len(order)))
        if self.interface_bias <= 0.0 or eligible is None:
            return uniform
        if rng.random() >= self.interface_bias:
            return uniform
        from mol.design.task import _interface_residues

        keys = np.array([f"{c}:{s}" for c, s in zip(chains, seq_ids)],
                        dtype=object)
        touching = _interface_residues(
            atom_array, pool, np.asarray(eligible, dtype=bool), keys,
            self.interface_cutoff)
        if not touching:
            return uniform
        # `order` is this chain's residue numbers, so the key is direct.
        at = [i for i, n in enumerate(order.tolist())
              if f"{chain}:{n}" in touching]
        return uniform if not at else at[int(rng.integers(len(at)))]

    # ---- the assembly-wide cap -------------------------------------------
    @staticmethod
    def cap_fraction(region: np.ndarray, atom_array, eligible: np.ndarray,
                     fraction: float) -> tuple[np.ndarray, str]:
        """Trim `region` so no chain designs more than `fraction` of itself.

        WHY THIS EXISTS, in one measurement. Nothing bounded how much of a
        chain a shape could take: `Scaffold` keeps a motif and designs
        everything else, `WholeChain` designs all of it, and on a
        400-residue protenix chain both produce a task window the size of
        the whole crop. xid 529 ran with `mean_window_residues` 334-388
        against `train_crop_size` 384 and threw two kinds of exception
        from it -- a crop that could not keep its promise
        (`ContiguousCropping dropped 25 of 346`) and a chain permutation
        that KeyError'd because whole entities had been cropped away to
        make room. Every component downstream assumes a chain has some
        context left; this is the knob that makes that true.

        Applied per CHAIN and not per assembly: the thing that runs out is
        one chain's room, and a cap on the total would let a long chain be
        taken whole as long as a short one was spared.

        The kept residues are the FIRST ones in sequence order, which keeps
        a contiguous task contiguous. A scattered task stays scattered --
        this bounds size, it does not repair shape.

        ``fraction >= 1.0`` returns the region untouched and costs nothing,
        which is what ships: this changes no existing run unless it is set.
        """
        if fraction >= 1.0 or not region.any():
            return region, ""
        pool, chains, seq_ids, _k = designable(atom_array, eligible)
        out = region.copy()
        trimmed: list[str] = []
        for chain in np.unique(chains[region]):
            on = chains == chain
            n_designable = len(set(seq_ids[pool & on].tolist()))
            picked = sorted(set(seq_ids[region & on].tolist()))
            allowed = max(1, int(n_designable * float(fraction)))
            if len(picked) <= allowed:
                continue
            drop = picked[allowed:]
            out &= ~(on & np.isin(seq_ids, drop))
            trimmed.append(f"{chain}:{len(picked)}->{allowed}")
        if not trimmed:
            return region, ""
        return out, f"capped at {fraction:g} of chain ({', '.join(trimmed)})"

    def dilate(self, keys: Sequence[str], pool_keys: set[str]) -> set[str]:
        """`keys` plus their +/- `window//2` sequence neighbours.

        Keys are ``"chain:seq_id"``, so growing along sequence is an
        integer step on the second field and the chain is carried along --
        a window cannot leak onto the chain next door.

        `pool_keys` is the shape's own candidate set, so dilation can only
        reach residues the shape was already allowed to design. Without it
        a window would quietly pull in a non-standard or unresolved
        residue that `designable` had excluded for a measured reason.

        ``window = 1`` returns the keys unchanged and costs one set()
        -- which is what every shape but the rank-ordered ones ships.
        """
        if self.window <= 1:
            return set(keys)
        reach = self.window // 2
        out: set[str] = set()
        for key in keys:
            chain, _, num = str(key).rpartition(":")
            try:
                centre = int(num)
            except ValueError:
                out.add(key)
                continue
            for step in range(-reach, reach + 1):
                neighbour = f"{chain}:{centre + step}"
                if neighbour in pool_keys:
                    out.add(neighbour)
        return out

    # ---- the thing subclasses implement ----------------------------------
    def select(self, rng, atom_array, eligible: np.ndarray
               ) -> tuple[np.ndarray, str]:
        raise NotImplementedError


class SingleSpan(DesignShape):
    """One region on one chain -- the original generate task.

    Delegates to `mol.design.task._design_span`, which carries the
    own-chain context floor and the interface bias and is the most
    exercised path in the module. Wrapping rather than reimplementing
    keeps one definition of "a span".
    """

    name = "single"

    def select(self, rng, atom_array, eligible):
        from mol.design.task import _design_span

        if self.spatial:
            return self._spatial(rng, atom_array, eligible)
        return _design_span(rng, atom_array, eligible, self.span_min,
                            self.span_max, self.interface_bias,
                            self.interface_cutoff)

    def _spatial(self, rng, atom_array, eligible):
        """A ball of radius ``span_min`` A, bounded two ways.

        No size is drawn. The chain only has to have room for ONE designed
        residue once MIN_OWN_CONTEXT is paid -- how many the radius
        actually reaches is the structure's answer, up to ``span_max``
        residues and whatever the context floor leaves.
        """
        if self.multi_chain:
            return self._spatial_multi(rng, atom_array, eligible)
        pool, chains, seq_ids, _k = designable(atom_array, eligible)
        if not pool.any():
            return np.zeros(len(pool), dtype=bool), f"{self.name}: nothing designable"
        usable = [c for c in sorted(set(chains[pool].tolist()))
                  if len(self.residues(pool, chains, seq_ids, c))
                  > MIN_OWN_CONTEXT]
        if not usable:
            return (np.zeros(len(pool), dtype=bool),
                    "single(spatial): no chain with room for context")
        chain = usable[int(rng.integers(len(usable)))]
        n = len(self.residues(pool, chains, seq_ids, chain))
        picked = self.region_of(rng, atom_array, pool, chains, seq_ids,
                                chain, max_take=n - MIN_OWN_CONTEXT,
                                eligible=eligible)
        mask = pool & (chains == chain) & np.isin(seq_ids, list(picked))
        return mask, (f"single(spatial) on {chain}: {len(picked)} residues "
                      f"within {self.radius:g} A (cap {self.span_max})")


    def _spatial_multi(self, rng, atom_array, eligible):
        """A ball around a random point that CHAIN BOUNDARIES DO NOT STOP.

        The single-chain ball asks "what is near this residue, on its own
        chain". This asks "what is near this point", full stop -- so where
        it lands on a contact it designs BOTH sides of it.

        NOT THE SAME TASK AS `interface`, which splits the protein chains
        into a redesign side and a target side and rewrites one of them.
        This needs no split: it is realisable on a monomer whose two
        domains touch, and on a complex it produces a region that spans
        the interface rather than facing it. The two answer different
        questions and a mix can hold both.

        THE SEED IS STILL DRAWN ON ONE CHAIN, through the same `_seed` the
        single-chain path uses, so `interface_bias` keeps working
        unchanged: bias the seed onto a contact and the ball straddles it.

        EVERY CHAIN KEEPS ITS CONTEXT. The count cap is global, but
        `MIN_OWN_CONTEXT` is per chain -- the thing that runs out is one
        chain's room, exactly as in `cap_fraction`. When a chain is over
        its allowance the FARTHEST residues go first, so what is left is
        still a ball rather than an arbitrary subset.
        """
        pool, chains, seq_ids, _k = designable(atom_array, eligible)
        empty = np.zeros(len(pool), dtype=bool)
        if not pool.any():
            return empty, f"{self.name}: nothing designable"
        usable = [c for c in sorted(set(chains[pool].tolist()))
                  if len(self.residues(pool, chains, seq_ids, c))
                  > MIN_OWN_CONTEXT]
        if not usable:
            return empty, (f"{self.name}(spatial,multi): no chain with room "
                           f"for context")
        seed_chain = usable[int(rng.integers(len(usable)))]
        order, cents = self.centroids(atom_array, pool, chains, seq_ids,
                                      seed_chain)
        if not len(order):
            return empty, f"{self.name}(spatial,multi): no seed"
        seed = self._seed(rng, atom_array, pool, chains, seq_ids, seed_chain,
                          order, eligible)
        centre = cents[seed]

        ch, nums, all_cents = self.centroids_all(atom_array, pool, chains,
                                                 seq_ids)
        d = np.linalg.norm(all_cents - centre, axis=-1)
        take = int((d <= self.radius).sum())        # >= 1: the seed itself
        take = min(take, int(self.span_max))        # the config's ceiling
        take = max(1, min(take, len(nums)))
        picked = np.argsort(d)[:take]

        # Per-chain context floor, farthest-first.
        keep: dict[str, list[int]] = {}
        for idx in picked:                          # already nearest-first
            c = ch[idx]
            room = (len(self.residues(pool, chains, seq_ids, c))
                    - MIN_OWN_CONTEXT)
            if room <= 0:
                continue
            if len(keep.setdefault(c, [])) < room:
                keep[c].append(int(nums[idx]))
        if not keep:
            return empty, (f"{self.name}(spatial,multi): every chain at its "
                           f"context floor")
        mask = empty.copy()
        for c, ns in keep.items():
            mask |= pool & (chains == c) & np.isin(seq_ids, ns)
        spread = ", ".join(f"{c}:{len(ns)}" for c, ns in sorted(keep.items()))
        n_res = sum(len(ns) for ns in keep.values())
        return mask, (f"{self.name}(spatial,multi) seeded on {seed_chain}: "
                      f"{n_res} residues within {self.radius:g} A over "
                      f"{len(keep)} chain(s) [{spread}] (cap {self.span_max})")


class InterfaceRegion(DesignShape):
    """The part of one SIDE of a protein-protein interface, redesigned.

    BoltzGen's ``select_protein_intefaces``
    (`data/select/protein.py:787`), ported. It replaced `MultiSpan`, which
    drew 2-5 disjoint spans with no reason to prefer one place over
    another -- a task nothing in the reference implementations asks for,
    and the shape whose scattered masks broke ContiguousCropping.

    THE ALGORITHM, and why each step is what it is:

    1. Split the protein chains into a REDESIGN side (a uniform 1..n-1 of
       them) and a TARGET side (everything else, ligands included). This
       is why the shape needs two protein chains and says so in
       `realisable` -- BoltzGen asserts the same thing.
    2. Rank the redesign side's residues by distance to the target side.
    3. Design a UNIFORM count of the nearest, 1..all of them.

    Step 3 is the part that looks wrong and is not. The count is drawn
    uniformly over the whole redesign side, so the task ranges from one
    contact residue to the entire interface-bearing chain -- the same
    uniform sizing BoltzGen uses everywhere (`num_crop`,
    `num_selected`). A fixed size would teach one scale of interface.

    DISTINCT FROM `interface_bias`, which only moves another shape's
    region onto a contact. Here the interface IS the region, ordered by
    proximity to the partner, which is what makes it a redesign task for
    a binding surface rather than a span that happens to touch one.
    """

    name = "interface"
    #: Two PROTEIN chains, not "a partner": the target side is the rest of
    #: the protein, so a lone chain beside a ligand cannot be split.
    realisable = ("multi_prot", "multi_prot+partner")

    def __init__(self, noise_std: float = 1.0, **kw):
        super().__init__(**kw)
        #: Jitter on the distances before ranking -- BoltzGen's
        #: ``distance_noise_std`` (boltzgen.yaml:188). A hard ranking is a
        #: rule the model can learn exactly, which teaches it the cutoff
        #: rather than the interface. Same argument as the epitope marks.
        self.noise_std = float(noise_std)

    def select(self, rng, atom_array, eligible):
        pool, chains, seq_ids, keys = designable(atom_array, eligible)
        if not pool.any():
            return np.zeros(len(pool), dtype=bool), "interface: nothing designable"
        sides = sorted(set(chains[pool].tolist()))
        if len(sides) < 2:
            return (np.zeros(len(pool), dtype=bool),
                    "interface: needs two designable protein chains")

        # 1..n-1 chains on the redesign side, so the target side is never
        # empty. `rng.choice` without replacement, as BoltzGen does.
        n_pick = int(rng.integers(1, len(sides)))
        picked = set(np.asarray(sides, dtype=object)[
            rng.choice(len(sides), size=n_pick, replace=False)].tolist())

        redesign = pool & np.isin(chains, list(picked))
        # The target side is every atom NOT on a redesign chain, ligands
        # and nucleic acids included -- `tokens[~isin(asym_id, select_ids)]`
        # in the original. Restricted to real, resolved atoms: an
        # unresolved one sits at the origin and would drag the whole
        # ranking toward it.
        target = ~np.isin(chains, list(picked))
        cats = set(atom_array.get_annotation_categories())
        if "is_resolved" in cats:
            target &= np.asarray(atom_array.is_resolved).astype(bool)
        if "mol_type" in cats:
            target &= np.asarray(atom_array.mol_type).astype(str) != "water"
        if not redesign.any() or not target.any():
            return (np.zeros(len(pool), dtype=bool),
                    "interface: one side is empty")

        order, dist = self._rank(rng, atom_array, redesign, target,
                                 chains, seq_ids)
        if not len(order):
            return np.zeros(len(pool), dtype=bool), "interface: nothing to rank"
        take = int(rng.integers(1, len(order) + 1))

        # Walk the ranking and take each seed WITH ITS WINDOW, stopping once
        # `take` residues are held. Dilating afterwards instead would blow
        # past the draw by a factor of `window` and make the uniform sizing
        # a lie; this keeps the count the draw asked for and spends it on
        # whole runs rather than on scattered singletons. It is BoltzGen's
        # accumulate-until-`max_tokens` loop (`crop/multimer.py:404-421`).
        pool_keys = {f"{c}:{s}" for c, s in zip(chains[redesign],
                                                seq_ids[redesign])}
        chosen: set[str] = set()
        for key in order.tolist():
            if len(chosen) >= take:
                break
            chosen |= self.dilate([key], pool_keys)
        mask = redesign & np.array(
            [f"{c}:{s}" in chosen for c, s in zip(chains, seq_ids)], dtype=bool)
        if not mask.any():
            return np.zeros(len(pool), dtype=bool), "interface: nothing selected"
        grown = "" if self.window <= 1 else f", window {self.window}"
        return mask, (f"{self.name}: {len(picked)} of {len(sides)} chains, "
                      f"{len(chosen)} of {len(order)} residues nearest the "
                      f"partner{grown}")

    def _rank(self, rng, atom_array, redesign, target, chains, seq_ids):
        """Redesign-side residue keys, nearest the target side first.

        Distance is residue-centroid to nearest TARGET ATOM, not centroid
        to centroid: a long side chain reaching across the interface is a
        contact, and a centroid-only measure would rank its residue by
        where its backbone sits instead.
        """
        from scipy.spatial import cKDTree

        coord = np.asarray(atom_array.coord, dtype=float)
        tree = cKDTree(coord[target])
        keys, cents = [], []
        for chain in sorted(set(chains[redesign].tolist())):
            on = redesign & (chains == chain)
            for num in sorted(set(seq_ids[on].tolist())):
                keys.append(f"{chain}:{num}")
                cents.append(coord[on & (seq_ids == num)].mean(axis=0))
        if not keys:
            return np.array([], dtype=object), np.array([])
        d, _ = tree.query(np.stack(cents), k=1)
        if self.noise_std > 0.0:
            d = d + rng.normal(0.0, self.noise_std, size=len(d))
        idx = np.argsort(d)
        return np.asarray(keys, dtype=object)[idx], d[idx]


class NonProtInterface(InterfaceRegion):
    """The protein surface that wraps a LIGAND or a NUCLEIC ACID.

    BoltzGen's ``select_nonprot_interface``
    (`data/select/protein.py:749`), ported. Structurally it is
    `InterfaceRegion` with the target side swapped: the same
    distance-ordered walk, the same noisy ranking, the same uniform
    count -- which is why it subclasses rather than copies, and why
    :meth:`_rank` is shared.

    WHAT CHANGES, and it is only the two sides:

    1. The REDESIGN side is EVERY standard protein residue, not a subset
       of the chains. There is no split to make: the target is not
       protein, so no protein has to be held back to be the partner.
    2. The TARGET side is a uniform 1..n of the NON-PROTEIN chains --
       ligands and nucleic acids. BoltzGen takes `tokens[~prot_mask]` and
       picks `random.choice(arange(1, len+1))` of those chains, so a
       structure with three ligands sometimes designs around one of them
       and sometimes around all three.

    WHY IT IS WORTH HAVING, on our corpus specifically: 73.0% of the
    protenix training index is protein PLUS something non-protein (58.2%
    a ligand, 6.9% a nucleic acid), and 25.9% of the rows that survive
    the ions exclusion are `intra_ligand`. Every other shape treats all
    of that as context it may not touch. This is the only one that aims
    at it, and it is the largest single gap between our mix and
    BoltzGen's -- they weight it 0.2 on `1prot_>0nonprot`.

    NOT the epitope channel (`mol/design/epitope_channel.py`), which
    MARKS a binding site on the partner and erases nothing. Here the
    binding site IS what gets designed.
    """

    name = "nonprot_interface"
    #: Needs a non-protein chain to aim at. Both compositions that have
    #: one -- which is what the `composition()` 2x2 is for.
    realisable = ("prot+partner", "multi_prot+partner")

    def select(self, rng, atom_array, eligible):
        pool, chains, seq_ids, keys = designable(atom_array, eligible)
        empty = np.zeros(len(pool), dtype=bool)
        if not pool.any():
            return empty, f"{self.name}: nothing designable"

        cats = set(atom_array.get_annotation_categories())
        if "mol_type" not in cats:
            return empty, f"{self.name}: no mol_type to find a target with"
        mol = np.asarray(atom_array.mol_type).astype(str)
        real = mol != "water"
        if "is_resolved" in cats:
            # An unresolved atom sits at the origin and would drag the
            # whole ranking toward it -- same guard as `interface`.
            real &= np.asarray(atom_array.is_resolved).astype(bool)
        nonprot = real & (mol != "protein")
        if not nonprot.any():
            return empty, f"{self.name}: no non-protein chain to aim at"

        # A UNIFORM 1..n OF THE NON-PROTEIN CHAINS, not all of them:
        # BoltzGen draws the count, so a structure with several ligands
        # teaches both "design around this one" and "design around all".
        tgt_chains = sorted(set(chains[nonprot].tolist()))
        n_pick = int(rng.integers(1, len(tgt_chains) + 1))
        picked = set(np.asarray(tgt_chains, dtype=object)[
            rng.choice(len(tgt_chains), size=n_pick, replace=False)].tolist())
        target = nonprot & np.isin(chains, list(picked))
        if not target.any():
            return empty, f"{self.name}: target side is empty"

        # The redesign side is the WHOLE protein -- no chain is held back,
        # because the partner is not protein.
        order, _d = self._rank(rng, atom_array, pool, target, chains, seq_ids)
        if not len(order):
            return empty, f"{self.name}: nothing to rank"
        take = int(rng.integers(1, len(order) + 1))
        chosen = set(order[:take].tolist())
        mask = pool & np.array(
            [f"{c}:{s}" in chosen for c, s in zip(chains, seq_ids)], dtype=bool)
        if not mask.any():
            return empty, f"{self.name}: nothing selected"
        return mask, (f"{self.name}: {n_pick} of {len(tgt_chains)} non-protein "
                      f"chain(s), {take} of {len(order)} residues nearest them")


class WholeChain(DesignShape):
    """EVERY designable residue of ONE protein chain.

    BoltzGen's ``select_standard_prot`` (`data/select/protein.py:743`),
    with one restriction it does not need and we do: a whole-chain design
    leaves NO own-chain context, so MIN_OWN_CONTEXT cannot be met by
    construction and the context must come from ANOTHER chain. That makes
    this binder design against a target, and meaningless on a monomer --
    which is why `realisable` excludes it rather than leaving the sample
    to fall back.
    """

    name = "chain"
    realisable = ("prot+partner", "multi_prot", "multi_prot+partner")

    def select(self, rng, atom_array, eligible):
        pool, chains, _s, keys = designable(atom_array, eligible)
        if not pool.any():
            return np.zeros(len(pool), dtype=bool), "chain: nothing designable"
        all_chains = set(chains.tolist())
        usable = [c for c in sorted(set(chains[pool].tolist()))
                  if all_chains - {c}]
        if not usable:
            return (np.zeros(len(pool), dtype=bool),
                    "chain: monomer, no partner left as context")
        chosen = usable[int(rng.integers(len(usable)))]
        mask = pool & (chains == chosen)
        return mask, f"chain {chosen} ({len(set(keys[mask].tolist()))} residues)"


class Scaffold(DesignShape):
    """KEEP a motif; design the rest of its chain.

    BoltzGen's ``select_scaffold`` (`data/select/protein.py:699`) --
    ``select_motif`` inverted. This is motif scaffolding, and unlike
    `WholeChain` it works on a MONOMER, because the kept motif is itself
    own-chain context. That difference is the whole point of having both.

    ``span_min``/``span_max`` size the KEPT motif here, not the designed
    part, floored at MIN_OWN_CONTEXT: a smaller motif would leave the
    designed remainder with less context than a plain span would have
    been given. Under ``spatial`` the motif is a ball of ``span_min``
    ANGSTROM instead -- a compact, foldable motif rather than a run of
    sequence -- MIN_OWN_CONTEXT becomes a floor on how many residues that
    ball must contain, grown to the next-nearest if the radius alone does
    not reach it, and ``span_max`` becomes the ceiling that keeps the
    motif a motif: at 15 A the ball holds a median 47 residues, which is
    a sub-domain, and the measured literature motif is 10-20.

    ``interface_bias`` INVERTS HERE, and usefully. Everywhere else it
    puts the DESIGNED region at a binding site; here the ball is the KEPT
    region, so it puts the MOTIF there -- "hold this binding site fixed
    and rebuild the protein around it", which is motif scaffolding as the
    literature means it rather than as a config accident. Said out loud
    because one knob with two meanings is otherwise a trap; the
    alternative was a second knob that only this shape reads, and two
    names for one question is the worse trap.
    """

    name = "scaffold"

    def select(self, rng, atom_array, eligible):
        pool, chains, seq_ids, keys = designable(atom_array, eligible)
        if not pool.any():
            return np.zeros(len(pool), dtype=bool), "scaffold: nothing designable"
        lo = max(self.span_min, MIN_OWN_CONTEXT)
        hi = max(lo, self.span_max)
        # The motif must fit AND leave a remainder to design. Spatially
        # the motif's residue count is the radius's answer, so the only
        # requirement on the chain is that it can pay the context floor
        # and still have one residue over.
        need = (MIN_OWN_CONTEXT + 1) if self.spatial else (lo + self.span_min)
        usable = [c for c in sorted(set(chains[pool].tolist()))
                  if len(self.residues(pool, chains, seq_ids, c)) >= need]
        if not usable:
            return (np.zeros(len(pool), dtype=bool),
                    f"scaffold: no chain with a {lo}+ motif and a remainder")
        chain = usable[int(rng.integers(len(usable)))]
        nums = self.residues(pool, chains, seq_ids, chain)
        if self.spatial:
            motif = self.region_of(rng, atom_array, pool, chains, seq_ids,
                                   chain, min_take=MIN_OWN_CONTEXT,
                                   max_take=len(nums) - 1, eligible=eligible)
        else:
            size = int(rng.integers(lo, min(hi, len(nums) - self.span_min) + 1))
            motif = self.region_of(rng, atom_array, pool, chains, seq_ids,
                                   chain, size)
        on = chains == chain
        mask = pool & on & ~np.isin(seq_ids, list(motif))
        if not mask.any():
            return np.zeros(len(pool), dtype=bool), "scaffold: nothing left"
        kind = "spatial" if self.spatial else "sequence"
        return mask, (f"scaffold({kind}) on {chain}: keep {len(motif)}, "
                      f"design {len(set(keys[mask].tolist()))}")


class CdrLoops(DesignShape):
    """The CDR windows an antibody sample asks for.

    `abselector`'s selection, expressed as a shape so the two modes share
    one vocabulary. It is the only shape that reads the CDR annotation
    rather than choosing a region itself, which is also why it is the only
    one that cannot run on a general-protein corpus -- the reason
    `generate` exists at all.
    """

    name = "cdr"
    realisable = ()

    def select(self, rng, atom_array, eligible, in_antibody=None, groups=None,
               window=()):
        if in_antibody is None or groups is None or not window:
            return (np.zeros(len(np.asarray(eligible)), dtype=bool),
                    "cdr: no antibody window")
        mask = in_antibody & np.isin(groups, list(window))
        return mask, f"cdr: {len(window)} loop(s)"


#: Every generate shape, by config suffix. `task_for` builds from this, so
#: adding a shape is one entry plus one config line.
SHAPES: dict[str, type] = {
    "single": SingleSpan,
    "interface": InterfaceRegion,
    "nonprot_interface": NonProtInterface,
    "chain": WholeChain,
    "scaffold": Scaffold,
}


def build_shapes(design: Any) -> list[DesignShape]:
    """The shapes the generate block asks for, weights already bound.

    Reads ``task_mode.generate.shape`` -- one entry per shape, each with
    its own knobs, or a bare number for "just the weight"
    (:func:`spec_of`).
    """
    from mol.design.config import DesignConfig

    if not isinstance(design, DesignConfig):
        design = DesignConfig(design, validate=False)

    defaults = {
        "single": dict(weight=0.3, span_min=5, span_max=30),
        # Size is a uniform draw over the redesign side, so no span knobs.
        "interface": dict(weight=0.3, noise_std=1.0, window=8),
        # Ships at 0.0: it is a new task, and no run has drawn it yet.
        "nonprot_interface": dict(weight=0.0, noise_std=1.0, window=8),
        "chain": dict(weight=0.4),
        # Scaffold's weight is NOT the 0.0 it shipped as. BoltzGen draws
        # it as the single most likely task on a monomer -- 0.5 against
        # motif's 0.3 (`data/const.py:3273`, key `1prot_0nonprot`) -- and
        # a monomer is where `chain` is unrealisable, so weighting it off
        # left single and multi to split every monomer between them.
        "scaffold": dict(weight=0.4, span_min=MIN_OWN_CONTEXT, span_max=30),
    }
    gen = design.block("generate")
    shared = dict(interface_bias=float(gen.get("interface_bias", 0.0) or 0.0))
    # The block's own span bounds size any shape that states none.
    flat = {}
    for key in ("span_min", "span_max"):
        if gen.get(key) is not None:
            flat[key] = int(gen[key])

    specs = gen.get("shape") or {}
    if hasattr(specs, "to_dict"):
        specs = specs.to_dict()
    # A config that names no shapes still gets the registry's four, at
    # their default weights. `GenerateTask` builds from `build_shapes({})`
    # when it is handed no shapes, and that path must keep meaning "the
    # shipped mix" rather than "design nothing".
    if not specs:
        specs = {k: {"kind": k} for k in SHAPES}

    out = []
    # ITERATES THE CONFIG, NOT THE REGISTRY. That is the whole change:
    # keying the block by kind meant one instance per kind per run, so a
    # run could hold a spatial `single` OR a sequence one, never both at
    # their own weights -- and those are different tasks wearing one name.
    # Now the KEY IS A FREE NAME and `kind` picks the class, so an
    # experiment declares as many maskers as it wants.
    #
    # ORDER IS THE CONFIG'S, not sorted: the shape draw in
    # `GenerateTask.region` walks a cumulative weight vector, so the order
    # decides which shape a given random number selects. Config order is
    # stable across processes (dicts preserve insertion order) and is the
    # order a reader sees. Reordering the block reorders the draw -- runs
    # are not bit-comparable across such an edit, the task distribution is.
    for key in specs:
        spec = specs[key]
        kind = kind_of(spec, key)
        base = dict(defaults[kind])
        if kind != "scaffold":
            base.update(flat)
        out.append(SHAPES[kind](name=key, **spec_of(spec, **base, **shared)))
    return out
