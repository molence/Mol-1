"""WHAT a sample designs -- one class per way of choosing it.

WHY CLASSES
-----------
These started as four module functions with a string switch
(``if shape == "chain": ... elif shape == "multi": ...``). That shape was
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
    if len(prot) > 1:
        return "multi_prot"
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
        out.update({k: v for k, v in value.items() if v is not None})
    elif value is not None:
        out["weight"] = value
    return out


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
                 interface_cutoff: float = INTERFACE_CUTOFF, **extra: Any):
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

    def __repr__(self) -> str:
        size = (f"r={self.radius:g}A<={self.span_max}res" if self.spatial
                else f"{self.span_min}-{self.span_max}")
        return (f"{type(self).__name__}(weight={self.weight:.3f}, {size}, "
                f"{'spatial' if self.spatial else 'sequence'})")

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
        pool, chains, seq_ids, _k = designable(atom_array, eligible)
        if not pool.any():
            return np.zeros(len(pool), dtype=bool), "single: nothing designable"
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


class MultiSpan(DesignShape):
    """Several disjoint regions, drawn one at a time.

    BoltzGen's ``structure_crops`` draws 2-5 disjoint regions the same
    way -- pick one, remove it from the pool, repeat
    (`data/select/protein.py:566`).
    """

    name = "multi"

    def __init__(self, n_min: int = 2, n_max: int = 4, **kw):
        super().__init__(**kw)
        self.n_min = max(1, int(n_min))
        self.n_max = max(self.n_min, int(n_max))

    def select(self, rng, atom_array, eligible):
        # `self.radius`, not `self.span_min`: under `spatial` this number
        # is a distance and the int cast would silently round it.
        one = SingleSpan(span_min=self.radius, span_max=self.span_max,
                         spatial=self.spatial,
                         interface_bias=self.interface_bias,
                         interface_cutoff=self.interface_cutoff)
        remaining = np.asarray(eligible, dtype=bool).copy()
        _p, chains, seq_ids, _k = designable(atom_array, remaining)
        want = int(rng.integers(self.n_min, self.n_max + 1))
        total = np.zeros(len(remaining), dtype=bool)
        notes: list[str] = []
        for _ in range(max(1, want)):
            mask, note = one.select(rng, atom_array, remaining)
            if not mask.any():
                break
            total |= mask
            # Retire the region AND a gap either side, on its own chain,
            # so the next draw cannot land adjacent and merge with it.
            for chain in np.unique(chains[mask]):
                on = chains == chain
                got = seq_ids[mask & on]
                remaining &= ~(on & (seq_ids >= got.min() - SPAN_GAP)
                               & (seq_ids <= got.max() + SPAN_GAP))
            notes.append(note)
        if not total.any():
            return total, "multi: none drawn"
        return total, f"multi x{len(notes)}: " + "; ".join(notes)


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
    realisable = ("prot+partner", "multi_prot")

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
    "multi": MultiSpan,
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
        "multi": dict(weight=0.3, span_min=5, span_max=30, n_min=2, n_max=4),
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

    out = []
    for key, cls in SHAPES.items():
        base = dict(defaults[key])
        if key != "scaffold":
            base.update(flat)
        out.append(cls(**spec_of(specs.get(key), **base, **shared)))
    return out
