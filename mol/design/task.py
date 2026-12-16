"""Design tasks: one class per ``task_mode``, over a shared base.

WHY THIS FILE EXISTS
--------------------
``data.design.task_mode`` decides what a design sample is allowed to be,
and the answer used to be spelled as `if task_mode == "generate"` tests in
four files -- the dataset's schedule, its crop mode, its row filter, and
two branches inside the blanker. Each one carried its own copy of the
reasoning and they drifted. One class per mode, asked rather than tested.

    DesignTask            what every design task answers
      AbselectorTask      CDR tasks on antibody data
      GenerateTask        a contiguous span, on any corpus

WHAT A TASK DECIDES
-------------------
    needs_design_roles    whether the index must carry a design_role column
    schedule_shares()     the task-mix, or None to honour the config
    crop_mode()           which tokens the crop is told the task is about
    region()              what gets designed
    crop_masks()          what the crop must keep, and what it centres on

The CROPPER is chosen the same way and lives next door, in
`mol.design.cropper`. Two files, one question each.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np

from mol.data.constants import STD_RESIDUES
from mol.design.cdr import as_int
# One home for selection: constants, the designable pool, the composition
# key and the shape classes. Only what THIS module uses is imported --
# `mol.design.shapes` is the place to import a shape from.
from mol.design.config import DesignConfig
from mol.design.shapes import (
    INTERFACE_CUTOFF, MIN_OWN_CONTEXT, CdrLoops, SingleSpan, build_shapes,
    composition, designable as _designable,
)

__all__ = ["DesignTask", "AbselectorTask", "GenerateTask", "task_for",
           "TASK_MODES", "SPAN_CONTEXT_MARGIN"]

#: The modes `data.design.task_mode` accepts.
TASK_MODES: tuple[str, ...] = ("abselector", "generate")


#: Residues of its own chain, either side, that a generate span is banked
#: with so the crop cannot strand it.
#:
#: WITHOUT THIS THE SPAN ARRIVES WITH NO NEIGHBOURS. `task_token_mask`
#: already carries `design_mask`, so the span itself always survives -- but
#: `centre_token_mask` decided where the crop GROWS FROM, and on antibody
#: data that was the CDRs. The crop then expanded around the paratope and
#: evicted the span's own chain. Measured on design_demo under `generate`:
#: 27 of 46 designed samples reached the model with fewer than 20 context
#: tokens on the designed chain, and the worst had ZERO -- a 2-residue mask
#: floating beside two unrelated chains of 118 and 108 tokens. xid 439
#: trained at 16.5 A designed-RMSD against xid 435's 2.1 A on that alone,
#: and the codebook decodes at 0.5 A, so recovery sat at 0.004.
#:
#: 32 either side, because `abselector` -- which works -- delivers a median
#: 186 own-chain context tokens, and a 30-residue span plus 64 of margin is
#: the same order without crowding out the rest of a 256-token crop.
SPAN_CONTEXT_MARGIN: int = 32





def _interface_residues(
    atom_array,
    pool: np.ndarray,
    present: np.ndarray,
    keys: np.ndarray,
    cutoff: float,
) -> set:
    """Residue keys with any atom within ``cutoff`` of a DIFFERENT chain.

    "A different chain" and not "a different protein": a residue packed
    against a nucleic acid or a ligand is doing interface chemistry too, and
    a pocket is the same conditional as an epitope. Water is excluded --
    every surface residue touches water, so counting it would mark the whole
    surface and the bias would be inert.

    Only RESOLVED partner atoms count. An unresolved atom sits at the origin,
    so leaving them in would make every residue near the origin look like an
    interface.

    ``present`` is the caller's keep mask, and partners are restricted to it
    for a reason that is invisible until it bites: by the time the span is
    drawn the blanker has already dropped the chains outside the design
    system. Scanning the whole assembly would mark a residue against a chain
    that is about to vanish, and the span would be placed at an interface
    the model never sees.
    """
    from scipy.spatial import cKDTree

    coord = np.asarray(atom_array.coord, dtype=np.float32)
    chains = np.asarray(atom_array.chain_id).astype(str)
    categories = atom_array.get_annotation_categories()

    partner = np.asarray(present, dtype=bool).copy()
    if "is_resolved" in categories:
        partner &= np.asarray(atom_array.is_resolved).astype(bool)
    if "mol_type" in categories:
        partner &= np.asarray(atom_array.mol_type).astype(str) != "water"

    touching: set = set()
    # One tree per chain that holds a candidate residue. The alternative --
    # one tree over everything, then filter the hits by chain -- materialises
    # every neighbour pair in the assembly, which on a 20k-atom complex is
    # millions of pairs for an answer that is one bit per atom.
    for chain in np.unique(chains[pool]):
        mine = pool & (chains == chain)
        theirs = partner & (chains != chain)
        if not mine.any() or not theirs.any():
            continue
        hits = cKDTree(coord[theirs]).query_ball_point(
            coord[mine], cutoff, return_length=True)
        touching.update(keys[mine][np.asarray(hits) > 0].tolist())
    return touching




def _design_span(
    rng: Any,
    atom_array,
    eligible: np.ndarray,
    span_min: int,
    span_max: int,
    interface_bias: float = 0.0,
    interface_cutoff: float = INTERFACE_CUTOFF,
) -> tuple[np.ndarray, str]:
    """A contiguous run of residues on ONE protein chain, as an atom mask.

    The generate-mode counterpart of :func:`dfutils.sampling.contiguous_window`,
    which cannot serve here: that one walks CDR *groups*, and a structure on
    this path has none.

    CONTIGUOUS, AND WITHIN ONE CHAIN
    --------------------------------
    Every design task anyone actually runs -- a CDR, a binder, a scaffolded
    motif -- is a contiguous stretch of one chain. Scattered positions would
    train a conditional that is never queried at inference, and a span that
    crossed a chain boundary would ask the model to invent a covalent link
    that does not exist.

    WHY PROTEIN AND RESOLVED ONLY
    -----------------------------
    A designed residue becomes ``UNK`` and is graded against an amino acid,
    so a nucleic or ligand chain cannot carry one, and neither can a
    MODIFIED one: ``mol_type == "protein"`` is true of MLY, KCX and SEP,
    but they are off the standard list, carry no codeword, and are
    tokenised per ATOM rather than per residue. A residue is excluded
    unless EVERY one of its atoms is resolved: an unresolved atom has no
    coordinate to erase and no target to score, and under the codebook a
    residue that is only partly real cannot be padded to 14 slots at all.

    "Contiguous" means contiguous in ``label_seq_id``, not merely in the
    filtered residue list -- see the run-splitting below.

    THE INTERFACE BIAS
    ------------------
    ``interface_bias`` is the probability that THIS span is required to touch
    another chain. Without it the span is near-uniform over positions, which
    on an antibody-antigen corpus put only 11 of 30 designed regions within
    5 A of a partner chain (median 7.7 A) -- so a run aimed at
    interface-conditioned refolding was mostly rebuilding ordinary surface
    loops, and the CDR path only looked interface-aware because a paratope
    IS an interface.

    It is a probability and not a switch because one checkpoint has to serve
    "design at this interface" and "design this loop" both; pinning it to 1.0
    would train a conditional that is never queried away from a contact.
    When the structure has no partner chain at all -- a monomer, which is
    much of a general-PDB corpus -- it falls back to the unbiased draw and
    says so in the note, rather than refusing to design.

    THE RNG CONTRACT
    ----------------
    The bias costs exactly ONE extra draw, taken whenever ``interface_bias``
    is non-zero, before anything is known about the structure. Drawing it
    only when a partner exists would make the stream depend on the data, so
    two runs over the same seed would diverge the moment one of them met a
    monomer. With the knob at 0 no draw is taken and the selection is
    identical, value for value, to what it was before the bias existed.

    Returns ``(mask, note)``; the mask is all-False when no chain has a long
    enough run, which is a legitimate outcome for a short or badly
    disordered peptide rather than a reason to force a shorter span.
    """
    categories = atom_array.get_annotation_categories()
    pool, chains, seq_ids, keys = _designable(atom_array, eligible)
    if not pool.any():
        return np.zeros(len(pool), dtype=bool), "no designable protein residue"

    # Ordered unique residues per chain, carrying their seq_id so the runs
    # below can be cut on a real numbering gap.
    # One row per RESIDUE of the whole structure, not just the designable
    # ones: the context a span will be banked with is every token of its
    # chain inside the margin, designable or not.
    _, _first = np.unique(keys, return_index=True)
    res_chain = chains[_first]
    res_seq = seq_ids[_first]
    _names, _counts = np.unique(res_chain, return_counts=True)
    chain_total = dict(zip(_names.tolist(), _counts.tolist()))

    by_chain: dict[str, list[tuple[str, int]]] = {}
    seen: set[str] = set()
    for chain, key, seq_id in zip(chains[pool], keys[pool], seq_ids[pool]):
        if key in seen:
            continue
        seen.add(key)
        by_chain.setdefault(str(chain), []).append((key, int(seq_id)))

    # CONTIGUOUS MEANS CONTIGUOUS IN THE STRUCTURE.
    # Dropping unresolved residues above leaves holes, and a span taken from
    # the filtered LIST could sit either side of one -- two disjoint segments
    # presented as one loop. Cutting each chain into maximal runs of
    # consecutive `seq_id` first makes the span contiguous by construction.
    segments: list[tuple[str, list[str]]] = []
    for chain, residues in by_chain.items():
        run: list[str] = []
        previous: Optional[int] = None
        for key, seq_id in residues:
            if previous is not None and seq_id != previous + 1:
                if len(run) >= span_min:
                    segments.append((chain, run))
                run = []
            run.append(key)
            previous = seq_id
        if len(run) >= span_min:
            segments.append((chain, run))

    # A chain with fewer than `span_min + MIN_OWN_CONTEXT` residues cannot
    # hold a span AND the context that makes it placeable, whatever the
    # length draw does. Dropped here rather than after the draw, so the
    # weighted pick never spends its probability on a chain that would only
    # be refused below.
    segments = [(c, r) for c, r in segments
                if chain_total.get(c, 0) - MIN_OWN_CONTEXT >= span_min]

    if not segments:
        return (np.zeros(len(pool), dtype=bool),
                f"no chain has {span_min} consecutive designable residues "
                f"and {MIN_OWN_CONTEXT} more for context")

    # See THE RNG CONTRACT above: the coin is tossed before the structure is
    # consulted, so a monomer consumes the same draws as a complex.
    at_interface: set = set()
    if float(interface_bias) > 0.0 and rng.random() < float(interface_bias):
        at_interface = _interface_residues(
            atom_array, pool, np.asarray(eligible, dtype=bool), keys,
            float(interface_cutoff))

    candidates = segments
    biased = False
    if at_interface:
        marked = [(c, r) for c, r in segments
                  if any(k in at_interface for k in r)]
        # No run long enough TOUCHES a partner: the structure is a monomer,
        # or its only contacts are through residues too disordered to design.
        # Fall back rather than refuse -- see the docstring.
        if marked:
            candidates, biased = marked, True

    # Weighted by residue count, so a span is near-uniform over POSITIONS
    # rather than over chains -- otherwise a 10-residue peptide beside a
    # 300-residue domain would be designed half the time.
    # Under the bias the weight is the count of CONTACTING residues, not of
    # residues: a 300-residue chain touching the partner at one loop should
    # not outrank a 40-residue binder that is nothing but interface.
    if biased:
        weights = np.array([sum(k in at_interface for k in r)
                            for _, r in candidates], dtype=float)
    else:
        weights = np.array([len(r) for _, r in candidates], dtype=float)
    cumulative = np.cumsum(weights)
    pick = int(np.searchsorted(cumulative, rng.random() * cumulative[-1]))
    chain, residues = candidates[min(pick, len(candidates) - 1)]

    # `.random()` and not `.integers()`: the schedule's RNG is duck-typed on
    # the three methods `dfutils.sampling` already uses, and `_design_span`
    # must not be the one that widens that contract.
    # Capped so the chain keeps `MIN_OWN_CONTEXT` residues whatever is
    # drawn. The draw itself is untouched -- still exactly one `.random()`,
    # so the RNG stream is identical to before for every sample whose cap
    # does not bite.
    high = min(int(span_max), len(residues),
               int(chain_total.get(chain, 0)) - MIN_OWN_CONTEXT)
    length = span_min + int(rng.random() * (high - span_min + 1))
    length = max(span_min, min(length, high))
    # Choosing the segment is not enough -- a 200-residue segment can touch
    # the partner over 8 of them, and an unbiased start would miss the
    # contact 96% of the time. Restrict the start to windows that actually
    # COVER a contacting residue. Still exactly one draw either way, so the
    # stream is unchanged when the bias is off.
    starts = np.arange(len(residues) - length + 1)
    if biased:
        flags = np.array([k in at_interface for k in residues], dtype=int)
        covered = np.concatenate([[0], np.cumsum(flags)])
        covers = (covered[starts + length] - covered[starts]) > 0
        if covers.any():
            starts = starts[covers]
    start = int(starts[min(int(rng.random() * len(starts)), len(starts) - 1)])
    chosen = set(residues[start:start + length])

    mask = pool & np.isin(keys, list(chosen))

    # The cap above uses the chain's TOTAL residue count, which a chain with
    # numbering gaps can satisfy while the margin around this particular
    # span still comes up short. Counted here on the span that was actually
    # drawn, so the guarantee holds for every cause rather than only for
    # short chains. No RNG is consulted, so refusing costs no draw and the
    # stream stays aligned with a run that did not refuse.
    span_seq = seq_ids[mask]
    if len(span_seq):
        in_margin = ((res_chain == chain)
                     & (res_seq >= int(span_seq.min()) - SPAN_CONTEXT_MARGIN)
                     & (res_seq <= int(span_seq.max()) + SPAN_CONTEXT_MARGIN))
        context = int(in_margin.sum()) - length
        if context < MIN_OWN_CONTEXT:
            return (np.zeros(len(pool), dtype=bool),
                    f"span on chain {chain} would arrive with {context} "
                    f"own-chain context residues, under {MIN_OWN_CONTEXT}")

    where = " at an interface" if biased else ""
    return mask, f"designing {length} residues of chain {chain}{where}"


class DesignTask:
    """What a ``task_mode`` decides. Subclass per mode; never branch on the
    string outside this file.

    The base class is the ANTIBODY shape, because that is what the pipeline
    did before `generate` existed -- so a subclass that overrides nothing
    behaves exactly as the pipeline always has.
    """

    name: str = "base"

    #: Must the index carry a `design_role` column, and be filtered to it?
    needs_design_roles: bool = True

    #: Can a sample with no antibody instance still be a design sample?
    #: False means the blanker takes its early return and consumes NO
    #: randomness, which is what keeps `abselector` replayable against
    #: every run that predates `task_mode`.
    designs_without_antibody: bool = False

    def schedule_shares(self) -> Optional[dict]:
        """The task mix, or None to honour whatever the config says."""
        return None

    def crop_mode(self, configured: str) -> str:
        """Which tokens the crop is told the task is about."""
        return configured

    # --- the blanker's two hooks -------------------------------------------

    def region(self, rng, atom_array, keep, mode, window, in_antibody,
               groups) -> tuple[np.ndarray, list[str]]:
        """What this sample designs, as an ATOM mask, plus notes.

        The CDR branch goes through `CdrLoops` so there is ONE definition
        of "the designed CDR windows" -- see `AbselectorTask.cdr_shape`.
        """
        if mode == "loop_design" and window:
            region, _note = CdrLoops(weight=1.0).select(
                rng, atom_array, keep, in_antibody=in_antibody,
                groups=groups, window=window)
            return region, []
        return np.zeros(len(keep), dtype=bool), []

    def crop_masks(self, design, chains, centres, atom_array, has_antibody,
                   instances, chosen, groups):
        """What the crop must KEEP, and what it CENTRES on -- token masks.

        Both None means "no opinion": the crop is drawn the way the base
        pipeline would draw it.
        """
        if not has_antibody:
            return None, None
        antibody_chains = list(instances[chosen]["antibody"])
        in_ab = np.isin(chains[centres], antibody_chains)
        centre = in_ab & (np.asarray(groups)[centres] > 0)
        return in_ab, (centre if centre.any() else None)


class AbselectorTask(DesignTask):
    """`abselector` -- CDR tasks, and nothing else.

    A structure with no CDR table can only ever FOLD under this mode: the
    blanker takes its no-instance early return and `design_mask` is never
    written. That is why a general-protein corpus contributes nothing to
    the design objective here, and why `generate` exists.

    Every behaviour is the base class's, which is the point: `abselector`
    IS the pipeline as it was, and this class exists so that saying so is
    a line of code rather than a claim in a comment.
    """

    name = "abselector"

    #: The CDR selection, as a shape. `abselector` and `generate` now
    #: describe what they design in ONE vocabulary: this mode has a single
    #: shape that reads the CDR annotation, and `generate` has four that
    #: choose a region themselves. Before this the CDR branch was an
    #: `if mode == "loop_design"` inside `region`, which is why "what can
    #: this mode design" had two different answers depending on which
    #: function you read.
    cdr_shape = CdrLoops(weight=1.0)

    def region(self, rng, atom_array, keep, mode, window, in_antibody,
               groups) -> tuple[np.ndarray, list[str]]:
        if mode != "loop_design" or not window:
            return np.zeros(len(keep), dtype=bool), []
        region, note = self.cdr_shape.select(
            rng, atom_array, keep, in_antibody=in_antibody, groups=groups,
            window=window)
        return region, [note]


class GenerateTask(DesignTask):
    """`generate` -- a contiguous span of one chain, on any corpus.

    PINS `full_fold=1.0`. `loop_fold` and `loop_design` both name a CDR
    window and this path has none, so a schedule that drew them would make
    `task_mode=generate` do nothing at all on a corpus without antibodies
    -- silently, since the shares would look configured.

    PINS `crop_mode='span'`. The rest of the ladder is antibody
    vocabulary; see `crop_mode` below.

    NEEDS NO design_role COLUMN. The filter exists so an antibody crop
    centres on CDRs rather than on a structure's glycans. On a corpus with
    no CDRs there is nothing to centre on and every row is an equally good
    design candidate, which is what pretraining already assumes.
    """

    name = "generate"
    needs_design_roles = False
    designs_without_antibody = True

    def __init__(self, design_rate: float = 0.3, span_min: int = 5,
                 span_max: int = 30, interface_bias: float = 0.0,
                 interface_cutoff: float = INTERFACE_CUTOFF,
                 max_design_fraction: float = 1.0,
                 shapes: Optional[list] = None):
        self.design_rate = float(design_rate)
        self.span_min = int(span_min)
        self.span_max = int(span_max)
        self.interface_bias = float(interface_bias)
        self.interface_cutoff = float(interface_cutoff)
        #: Largest share of a chain any shape may design. 1.0 = no cap,
        #: which is what ships -- see `DesignShape.cap_fraction` for the
        #: measurement that motivated having the knob at all.
        self.max_design_fraction = float(max_design_fraction)
        # SHAPE OBJECTS, not a weight vector. Each owns its knobs and its
        # feasibility, so adding a shape touches one class and one config
        # entry rather than a constructor, a table and a string switch.
        if shapes is None:
            shapes = build_shapes({})
        self.shapes = list(shapes)

    @property
    def shape_weights(self) -> dict:
        """Normalised weights by shape name, for logs and tests."""
        total = sum(s.weight for s in self.shapes) or 1.0
        return {s.name: s.weight / total for s in self.shapes}

    def schedule_shares(self) -> Optional[dict]:
        return {"full_fold": 1.0, "loop_fold": 0.0, "loop_design": 0.0}

    def crop_mode(self, configured: str) -> str:
        """Always `span`.

        `paratope` and `paratope+epitope` both name parts of a Fab, and the
        shipped default is `paratope+epitope`. The epitope half is not
        merely misnamed on a general corpus: those marks are SCATTERED
        contact residues on the partner chain, so unioning them into the
        task mask makes it discontiguous and spread over two chains.
        `ContiguousCropping` models the task as one solid interval per
        chain, so it read the two intervals as a claim on 328 tokens of a
        256-token crop and kept 41 of 78 task tokens.

        What `span` keeps is what a generate task actually is: the designed
        residues plus the own-chain context banked around them, centred on
        the designed residues. The partner chain is not forced in and does
        not need to be -- with `interface_bias` the span sits against it,
        so the spatial ranking admits it first anyway, as CONTEXT rather
        than as a second task window.
        """
        return "span"

    def region(self, rng, atom_array, keep, mode, window, in_antibody,
               groups) -> tuple[np.ndarray, list[str]]:
        """A random contiguous span on a full_fold sample.

        The rate is deliberately below 1.0 -- if every full_fold sample
        designed, nothing in the schedule would be plain folding any more
        and the prior-erosion guard that full_fold is in the mix to provide
        would be gone. Boltz-1 switches its pocket conditioning on in 30%
        of iterations and RFantibody reveals 0-100% of hotspots for the
        same reason: one checkpoint has to serve "design here", "design
        elsewhere" and "just fold".

        The rate draw happens BEFORE the span so it is honoured even when
        no chain is long enough -- otherwise a dataset of short peptides
        would consume a different number of draws per sample and the
        stream would depend on the data.
        """
        # The CDR branch is INHERITED, not replaced. `generate` adds a
        # full_fold design path; it does not take anything away, so a
        # loop_design sample drawn under this mode erases exactly what it
        # would have erased under `abselector` -- which is what keeps the
        # two comparable on the task they share.
        region, notes = super().region(rng, atom_array, keep, mode, window,
                                       in_antibody, groups)
        if mode != "full_fold":
            return region, notes
        if rng.random() >= self.design_rate:
            return region, notes
        # WHICH SHAPE. One draw, always taken, so the RNG stream does not
        # depend on which shape wins or on whether it can be realised.
        #
        # NOTE: this draw is NEW. A run from before it consumed one fewer
        # number per designing sample, so replaying an older xid against
        # this code gives different spans. The runs are not bit-comparable
        # across this change; the task distribution is.
        # KEYED ON COMPOSITION, and each shape decides its own
        # feasibility. The weights are renormalised over the shapes this
        # structure can realise, so a monomer spends none of its draws on
        # `chain`, which could only ever fall back.
        comp = composition(atom_array)
        usable = [sh for sh in self.shapes if sh.feasible(comp) and sh.weight > 0]
        if not usable:
            # Weighted off entirely, or a composition nothing fits: a
            # single span is always legal.
            usable = [SingleSpan(weight=1.0, span_min=self.span_min,
                                 span_max=self.span_max,
                                 interface_bias=self.interface_bias,
                                 interface_cutoff=self.interface_cutoff)]
        w = np.array([sh.weight for sh in usable], dtype=float)
        w /= w.sum()
        shape = usable[int(np.argmax(rng.random() < np.cumsum(w)))]
        region, note = shape.select(rng, atom_array, keep)

        # A shape this structure cannot realise falls back to a single
        # span rather than designing nothing: without it those samples
        # silently become plain folding and the realised design rate sits
        # below the configured one.
        # BRANCHES ON `kind`, NOT `name`. `name` is a free config key
        # now, so a sequence masker called `span` is still kind `single`
        # and must not be re-drawn as a fallback of itself.
        if not region.any() and shape.kind != "single":
            region, fb = _design_span(rng, atom_array, keep, self.span_min,
                                      self.span_max, self.interface_bias,
                                      self.interface_cutoff)
            note = f"{note} -> fell back to span: {fb}"

        # AFTER the fallback, so a span drawn to rescue an infeasible shape
        # is capped too, and ONCE for every shape rather than inside each
        # of them -- a cap a shape could forget to apply is not a cap.
        region, capped = shape.cap_fraction(region, atom_array, keep,
                                            self.max_design_fraction)
        if capped:
            note = f"{note}; {capped}"
        return region, notes + [f"composition={comp}", f"shape={shape.name}", note]

    def crop_masks(self, design, chains, centres, atom_array, has_antibody,
                   instances, chosen, groups):
        """Bank the span's own-chain flanks; centre on the span itself.

        This OUTRANKS the antibody path, and the discriminating case is an
        antibody structure under `generate`: the base class would bank the
        Fv and centre on the CDRs because the data has them, while the span
        was designed somewhere else entirely and arrived with no context at
        all. That is xid 439, which trained at 16.5 A designed-RMSD against
        xid 435's 2.1 A.

        Flanks by SEQUENCE NUMBER, not by distance: the point is to keep
        the residues that determine where the span attaches, and those are
        its covalent neighbours whether or not they are close in the
        deposition.

        Nothing designed means no opinion -- a plain-folding sample, and
        banking anything would crop it differently from the fold-only run
        it is meant to be comparable with.
        """
        if not design.any():
            return None, None
        token_chain = chains[centres]
        token_seq = as_int(atom_array.label_seq_id)[centres]
        near = np.zeros(len(design), dtype=bool)
        for chain in np.unique(token_chain[design]):
            on_chain = token_chain == chain
            span_seq = token_seq[design & on_chain]
            near |= (on_chain
                     & (token_seq >= span_seq.min() - SPAN_CONTEXT_MARGIN)
                     & (token_seq <= span_seq.max() + SPAN_CONTEXT_MARGIN))
        return near, design.copy()


TASKS = {"abselector": AbselectorTask, "generate": GenerateTask}


def task_for(design_configs: Any) -> DesignTask:
    """The task a design config asks for, knobs already bound.

    Takes a `DesignConfig`, or anything it can be built from. Which mode
    is active is resolved THERE, once, so this function does not repeat
    the "which of these sub-blocks is enabled" question that every other
    call site used to ask for itself.
    """
    design = (design_configs if isinstance(design_configs, DesignConfig)
              else DesignConfig(design_configs))
    mode = design.mode
    if mode is None:
        # Design is OFF -- `DesignConfig.validate` refuses design-on with no
        # mode, so that is the only way to get here. A task object is still
        # wanted by callers that ask one what it pins; the CDR task is inert
        # on a sample that has no CDR table, so it is the harmless answer.
        return AbselectorTask()
    if mode not in TASKS:
        raise ValueError(
            f"data.design.task_mode has {mode!r} enabled; known modes are "
            f"{sorted(TASKS)}")
    if mode == "generate":
        return GenerateTask(
            design_rate=float(design.active("design_rate", 0.3)),
            span_min=int(design.active("span_min", 5)),
            span_max=int(design.active("span_max", 30)),
            interface_bias=float(design.active("interface_bias", 0.0)),
            max_design_fraction=float(
                design.active("max_design_fraction", 1.0)),
            shapes=build_shapes(design),
        )
    return AbselectorTask()
