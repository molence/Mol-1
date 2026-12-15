"""
Turn one loaded structure into one antibody design task, at load time.

Five stages, in order. Only the third is "blanking"; the rest decide what
the sample even consists of:

1. **Pick the instance.** A crystal often holds several Fabs on one antigen
   (7WI0 has three). One sample is ONE design task, so one instance is
   chosen -- preferring the one the sampled ``indices.csv`` row names, so
   the cluster-weighted sampler decides rather than a second dice roll.
2. **Keep the design system, drop the ballast.** Everything outside
   ``antibody | antigen | context`` goes. ``context`` is resolved once at
   prep time (``mol/design/cdr.py``) as the chains within 8 A of the loops
   and the epitope they face. Measured: the ballast was 83% of glycan
   tokens and took 17.9% of a 256-token crop.
3. **Trim the antibody to its variable region** (``crop_to_fv``). The
   constant domain carries no design signal and is about half a Fab;
   dropping it hands that budget to the antigen. Boundary from the
   numbering, so an scFv keeps both domains and the linker.
4. **Erase part of the chosen loops.** The window says WHICH loops (a
   contiguous, wrap-around run), ``masked_subset`` says HOW MUCH of them.
   The loop never changes length -- an unmasked CDR residue keeps its name,
   side chain and coordinates and becomes context.
5. **Hand the cropper two masks.** ``keep_mask`` is everything the crop must
   keep whatever the budget; ``centre_mask`` is what it should centre ON.
   They are separate because a region's own centre of mass need not sit at
   the part being designed -- the Fv's sits between its two domains rather
   than at the paratope. Without this the cropper discarded 61% of the
   residues just erased, and the sequence loss trained on nothing.

   WHAT goes in them is chosen by the TASK, not by the data. Under
   ``abselector`` it is the Fv and its CDRs; under ``generate`` it is the
   designed span plus ``SPAN_CONTEXT_MARGIN`` residues of its own chain
   either side, centred on the span itself. Reading the data instead was
   worth 14 A of designed-RMSD -- see ``SPAN_CONTEXT_MARGIN``.

TWO TASK MODES
--------------
``data.design.task_mode`` picks what a design sample is allowed to be.

``abselector`` (the default, and the behaviour everything above describes)
designs CDR loops and nothing else. A ``full_fold`` sample erases nothing.

``generate`` replaces the CDR tasks instead of joining them. It **pins
``full_fold`` to 1.0** and ignores ``loop_fold`` and ``loop_design``
(`BaseSingleDataset.design_schedule`), because both of those name a CDR
window and the generate path has none: every sample is a ``full_fold``
sample, and each designs a random contiguous span on one protein chain with
probability ``task_mode.generate.design_rate``, sized in
``[task_mode.generate.span_min, .span_max]``. The span is erased by exactly the code path a CDR
window is, so the codebook, the reference-conformer replacement and the
crop masks all behave identically -- there is no second blanking route to
keep in step.

The pin exists because the alternative was silent. The shipped antibody
recipe sets ``full_fold=0.0``, so adding ``task_mode=generate`` to it
turned nothing on at all while reading as though it had: the span path is
reached only from ``full_fold``, and that mode was never drawn. Three
knobs ignored loudly beat one combination that quietly does nothing.

So ``task_mode.generate.design_rate`` -- not ``full_fold`` -- is what
splits design from plain folding under ``generate``.

Two deliberate choices. The span is **contiguous**, not scattered, because a
scattered mask is a different task (side-chain packing) and because an
inserted CDR loop is contiguous. And ``design_rate`` is **below 1.0**, because at 1.0 no sample is plain folding any more and the
prior-erosion guard is gone. Under ``generate`` that rate is the only thing
providing it, which is why it is a probability and not a mode share.
Marking a span without erasing it is NOT an option here: ``restype_clone``
grades against the visible identity, and the codebook's 14-slot layout
assumes every design token was rebuilt, so one marked-but-intact token
returns an empty recovery readout for the whole step.

WHY FOUR ATOMS AND NOT FIVE
---------------------------
Every blanked residue must end up with the SAME atom count, because the count
is itself an identity leak -- 14 atoms can only be tryptophan. ``N CA C O`` is
the shared prefix of all twenty standard residues. ``CB`` is tempting as a
fifth, and 19 of 20 do have it fifth, but **GLY does not**: its fifth entry in
``RES_ATOMS_DICT`` is ``OXT``, a terminal oxygen that only exists at a chain
end. Taking "the first five" would therefore hand GLY a different atom from
everyone else, and GLY is 10.9% of CDR residues -- far too common to skip.

Dropping CB costs one thing: the distogram representative atom is CB for
standard residues, so it has to move for blanked ones. It moves to the
TOKEN'S CENTRE ATOM, which is CA for a standard residue -- not a new code
path, CA is already the convention for GLY -- and is the atom itself for a
modified residue, which the tokenizer splits one token per atom.

SAFE TO MUTATE
--------------
``DataPipeline.get_data_bioassembly`` unpickles on every call with no cache,
so editing the arrays in place cannot leak between samples. **If a cache is
ever added there, this becomes a corruption bug.**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from biotite.structure import get_residue_starts

from mol.data.constants import STD_RESIDUES
from mol.data.tokenizer import Token, TokenArray
from mol.design import codebook
from mol.design.config import DesignConfig
from mol.design.cdr import (CONTEXT_CUTOFF, GROUP_ANNOTATION, INSTANCES_KEY,
                            as_int, context_chains_for, fv_ranges_for)

__all__ = [
    "BACKBONE_ATOMS",
    "BINDING_ANNOTATION",
    "BLANK_RESNAME",
    "CLONE_ANNOTATION",
    "DESIGN_ANNOTATION",
    "BlankResult",
    "IGNORE_INDEX",
    "blank_sample",
]

#: Written as per-ATOM annotations, not returned as per-token arrays, because
#: the blanker runs BEFORE cropping. Cropping selects a subset of tokens, so a
#: returned mask would silently refer to the wrong ones; an annotation rides
#: through the crop's fancy-index with every other annotation and the
#: featuriser reads it back off `centre_atoms`, exactly as it does `restype`.
DESIGN_ANNOTATION = "design_mask"
CLONE_ANNOTATION = "restype_clone"

#: Task 8. Written the same way and for the same reason: the marks are
#: computed before cropping, so they have to ride the crop as an annotation
#: rather than be returned as a mask over tokens the crop is about to change.
BINDING_ANNOTATION = "binding_type"

#: The shared prefix of all twenty standard residues. See the module docstring
#: for why this is four atoms and not five.
BACKBONE_ATOMS: tuple[str, ...] = ("N", "CA", "C", "O")

#: Mol-1 already encodes this as restype 20.
BLANK_RESNAME = "UNK"

#: torch's cross-entropy default, so unblanked positions drop out of the loss.
IGNORE_INDEX = -100

#: What a design sample is, selected by ``data.design.task_mode``.
#:
#: ``abselector``
#:     An antibody CDR task and nothing else. A structure with no antibody
#:     annotation is returned untouched, and a ``full_fold`` draw erases
#:     nothing. Mirrors BoltzGen's ``ABSelector``, and is the behaviour that
#:     predates this knob -- bit-identical, including the RNG draw order.
#: ``generate``
#:     The same, PLUS a ``full_fold`` sample may design a random contiguous
#:     span. That is what lets a non-antibody structure contribute design
#:     supervision at all: `pharma_targets` and anything else without a CDR
#:     table takes the no-instance path below, which under ``abselector``
#:     can only ever fold.
# Re-exported: `TASK_MODES`, `SPAN_CONTEXT_MARGIN` and the span machinery
# moved to `mol.design.task`, which is where a mode's behaviour lives now.
# Importers that predate the split keep working.
from mol.design.task import (SPAN_CONTEXT_MARGIN, TASK_MODES,  # noqa: E402,F401
                             INTERFACE_CUTOFF, task_for)



@dataclass
class BlankResult:
    """What the blanker did, and the two arrays the loss needs."""

    mode: str
    instance: int
    window: tuple[int, ...] = ()
    design_mask: Optional[np.ndarray] = None      # [n_token] bool
    restype_clone: Optional[np.ndarray] = None    # [n_token] int64, -100 elsewhere
    blanked_residues: int = 0
    # (blanked, in the window) -- the window fixes which loops, this fixes
    # how much of them. The second number is the CDR length, which never
    # changes; only the first varies.
    blanked_of_window: tuple[int, int] = (0, 0)
    dropped_chains: tuple[str, ...] = ()
    #: [n_token] bool -- everything the crop must keep whatever the budget.
    #: `abselector`: the whole variable region, not merely the blanked
    #: loops, which stops a loop being evicted AND leaves the rest of the
    #: budget for the antigen. `generate`: the span plus
    #: `SPAN_CONTEXT_MARGIN` residues of its own chain either side.
    keep_mask: Optional[np.ndarray] = None
    #: [n_token] bool -- the tokens the crop should centre ON.
    #: `abselector`: the CDRs of the chosen instance, separate from
    #: `keep_mask` because the Fv's own centre of mass sits between the two
    #: domains rather than at the loops. `generate`: the design mask.
    centre_mask: Optional[np.ndarray] = None
    #: residues removed as constant domain, for the log.
    trimmed_residues: int = 0
    #: [n_token] bool -- the antigen tokens marked BINDING, for the cropper.
    #: Separate from `centre_mask` (the CDRs) because the two answer
    #: different questions: centre says where the crop should grow FROM, this
    #: says what it must not evict. None when nothing was marked.
    epitope_mask: Optional[np.ndarray] = None
    #: Which of the four `specify_*` tasks the schedule drew. Recorded
    #: separately from `binding_marks` because an unmarked sample has three
    #: distinct causes and only this tells them apart -- see
    #: :class:`mol.design.epitope_channel.BindingMarks`. Empty when the
    #: marks were switched off.
    binding_task: str = ""
    #: Antigen residues inside the contact cutoff, BEFORE the partial
    #: reveal. The denominator for "how much of the epitope was shown".
    binding_contacts: int = 0
    #: (BINDING, NOT_BINDING) antigen RESIDUES marked, for the log. (0, 0) is
    #: the common case by design -- the schedule leaves 70% of samples
    #: unmarked -- so an all-zero epoch is NOT the alarm here that a zero
    #: design fraction is.
    binding_marks: tuple[int, int] = (0, 0)
    notes: list = field(default_factory=list)

    def __str__(self) -> str:
        bits = [f"mode={self.mode}", f"instance={self.instance}",
                f"window={list(self.window)}",
                f"blanked={self.blanked_residues}"]
        if self.trimmed_residues:
            bits.append(f"trimmed {self.trimmed_residues} constant-domain res")
        if self.blanked_of_window[1]:
            bits.append("of %d in window" % self.blanked_of_window[1])
        if self.dropped_chains:
            bits.append(f"dropped {list(self.dropped_chains)}")
        if self.notes:
            bits.append("; ".join(self.notes))
        return " ".join(bits)


def _restype_of(names: Sequence[str]) -> np.ndarray:
    """Residue names -> Mol-1 restype index, IGNORE_INDEX for anything unknown."""
    return np.array([STD_RESIDUES.get(str(n), IGNORE_INDEX) for n in names],
                    dtype=np.int64)


def _rebuild_tokens(token_array, keep: np.ndarray, atom_names: np.ndarray):
    """New TokenArray over the surviving atoms, with indices rebased.

    The sibling of ``CropData.select_by_token_indices``
    (``mol/utils/cropping.py:547``): same rebasing of ``atom_indices`` and
    ``centre_atom_index``, but trimming atoms *within* a token rather than
    dropping whole tokens. Re-tokenising instead would be slower and would
    rebuild annotations we want to keep exactly as they are.

    Returns ``(new_token_array, surviving_token_indices)``.
    """
    new_index = np.cumsum(keep) - 1
    tokens, survivors = [], []
    for position, token in enumerate(token_array):
        kept = [i for i in token.atom_indices if keep[i]]
        if not kept:
            continue
        centre = int(token.centre_atom_index)
        if not keep[centre]:
            # Cannot happen while BACKBONE_ATOMS contains CA, which is the
            # centre atom of every protein residue -- but a token with no
            # centre would break the featuriser far downstream, so say so here.
            raise AssertionError(
                f"token {position} lost its centre atom; BACKBONE_ATOMS="
                f"{BACKBONE_ATOMS} must keep the centre atom of every token"
            )
        fresh = Token(token.value, **dict(token._annot))
        fresh.atom_indices = [int(new_index[i]) for i in kept]
        fresh.atom_names = [str(atom_names[i]) for i in kept]
        fresh.centre_atom_index = int(new_index[centre])
        tokens.append(fresh)
        survivors.append(position)
    return TokenArray(tokens), np.asarray(survivors, dtype=int)



def _rebuild_tokens_from_gather(token_array, gather: np.ndarray,
                                atom_names: np.ndarray):
    """``_rebuild_tokens`` for a gather that may REPEAT an atom.

    The keep-mask version maps old index to new with ``cumsum``, which assumes
    each surviving atom appears exactly once. The codebook's surplus slots are
    duplicated rows, so that mapping is one-to-many and the rebuild has to go
    the other way: group OUTPUT positions by the token their source atom
    belonged to.

    The centre atom takes the FIRST output position of its source index. A
    parked slot can duplicate the backbone ``N``, and ``CA`` is the centre for
    every protein residue, so in practice the centre is never a duplicated
    row -- but taking the first is correct either way.
    """
    owner = np.full(int(gather.max()) + 1 if len(gather) else 0, -1, dtype=int)
    for position, token in enumerate(token_array):
        for index in token.atom_indices:
            if index < len(owner):
                owner[index] = position

    token_of_output = owner[gather]
    first_output: dict[int, int] = {}
    for out_index, src in enumerate(gather):
        first_output.setdefault(int(src), out_index)

    tokens, survivors = [], []
    for position, token in enumerate(token_array):
        members = np.flatnonzero(token_of_output == position)
        if not len(members):
            continue
        centre = int(token.centre_atom_index)
        if centre not in first_output:
            raise AssertionError(
                f"token {position} lost its centre atom under the gather")
        fresh = Token(token.value, **dict(token._annot))
        fresh.atom_indices = [int(i) for i in members]
        fresh.atom_names = [str(atom_names[i]) for i in members]
        fresh.centre_atom_index = int(first_output[centre])
        tokens.append(fresh)
        survivors.append(position)
    return TokenArray(tokens), np.asarray(survivors, dtype=int)


_UNK_REFERENCE: dict | None = None


def _unk_reference() -> dict:
    """``{atom_name: xyz}`` of UNK's reference conformer, loaded once.

    `ref_pos` is the CCD ideal conformer of the residue, and it is a
    PERFECT codebook for the identity we are trying to hide. Measured over
    the blanked residues of the demo set, the N-O distance alone has:

        within-type std   0.0000 A      (one conformer per residue type)
        between-type span 1.3079 A      (ARG 2.3263 ... THR 3.6342)
        all 19 observed types distinct, every adjacent pair > 3 sigma

    and it survives the featuriser's per-`ref_space_uid` random rigid
    transform, because a rotation preserves distances. Trimming to four
    atoms and renaming to UNK hides the identity from the atom COUNT and
    the residue NAME while leaving it legible in the reference geometry.

    `ref_element`, `ref_charge` and `ref_mask` carry no such signal HERE --
    measured identical across all 19 types -- so only `ref_pos` is replaced.
    "Here" is load-bearing: this is the SEQUENCE path, which trims to
    `N CA C O CB`, and those five atoms are neutral in every residue type.
    The codebook path keeps the whole side chain, where LYS/ARG/HIS carry a
    formal +1, so it has to mask `ref_charge` as well -- see
    `codebook.mask_reference`.
    """
    global _UNK_REFERENCE
    if _UNK_REFERENCE is None:
        from mol.data.core.ccd import get_ccd_ref_info

        info = get_ccd_ref_info(BLANK_RESNAME)
        coord = np.asarray(info["coord"], dtype=np.float32)
        _UNK_REFERENCE = {name: coord[i] for name, i in info["atom_map"].items()
                          if name in BACKBONE_ATOMS}
    return _UNK_REFERENCE


def blank_sample(
    bioassembly: dict,
    rng: Any,
    schedule: Any,
    loop_design_rate: float = 0.5,
    mask_full_prob: float = 0.5,
    mask_ratio_min: float = 0.15,
    crop_to_fv: bool = True,
    context_cutoff: float = CONTEXT_CUTOFF,
    specify_binding_sites: bool = True,
    binding_probs: Optional[Mapping[str, float]] = None,
    binding_atom_cutoff: float = 5.0,
    binding_noise_std: float = 1.0,
    fv_spans: Optional[Mapping[str, Any]] = None,
    sequences: Optional[Mapping[str, str]] = None,
    instance: Optional[int] = None,
    prefer_chains: Sequence[str] = (),
    identity: str = "sequence",
    codebook_reference: str = "zero",
    task_mode: str = "abselector",
    full_fold_design_rate: float = 0.3,
    full_fold_span_min: int = 5,
    full_fold_span_max: int = 30,
    # A shape spec is a bare weight OR a dict of that shape's own knobs
    # (`mol.design.shapes.spec_of`), so these stay untyped and untouched.
    # The whole `task_mode.generate.shape` block, forwarded untouched --
    # each shape owns its knobs and this function has no opinion on them.
    shape_specs: Any = None,
    interface_bias: float = 0.0,
) -> BlankResult:
    """Pick a task, erase the chosen CDR loops, and report what was erased.

    Mutates ``bioassembly["atom_array"]`` and ``["token_array"]`` in place.

    `rng` should already be seeded from the sample's identity (see
    :func:`dfutils.sampling.derive`), so the same sample gets the same task
    whichever dataloader worker draws it. `schedule` is a
    :class:`dfutils.sampling.TaskSchedule` over ``full_fold`` / ``loop_fold``
    / ``loop_design``.

    The CDR's LENGTH never changes -- only how many of its residues are
    blanked. `mask_full_prob` is the chance of blanking the whole window,
    which is the inference condition; otherwise a ratio in
    ``[mask_ratio_min, 1]`` of the window's residues is blanked, chosen at
    random. Training only at 100% throws away a curriculum and the ability
    to decode iteratively; training only at a fixed small fraction would
    teach the model to lean on flanking residues that are absent when it
    matters. See :func:`dfutils.sampling.masked_subset`.

    `prefer_chains` are chains the caller must keep -- in training, the
    ``chain_1_id`` / ``chain_2_id`` the sampled ``indices.csv`` row names,
    which cropping then looks up. Without it the blanker and the sampler
    choose independently, and dropping the row's chain makes the crop fail
    with ``chain_1_id:A not in atom_array``. They are used twice: to prefer
    the antibody instance that owns them, and as a hard backstop so no
    preferred chain is ever dropped even if that means keeping an extra Fab.

    ``task_mode`` selects what a sample IS -- see :data:`TASK_MODES`.
    ``abselector`` is bit-identical to the behaviour that predates the knob,
    RNG draw order included; ``generate`` adds the random-span path and
    consumes extra draws, which is why the two are a mode and not a rate.

    Returns the masks for the loss: ``design_mask`` over the surviving tokens
    and ``restype_clone``, the identity of each blanked residue.
    """
    from dfutils.sampling import contiguous_window, masked_subset

    if task_mode not in TASK_MODES:
        raise ValueError(
            f"design.task_mode must be one of {list(TASK_MODES)}, "
            f"got {task_mode!r}")
    # One object answers every "what does this mode do" question below --
    # see `mol.design.task`. Built from this call's own arguments so the
    # public signature is unchanged.
    # This call's OWN arguments, expressed in the nested shape the config
    # file uses, so `task_for` has exactly one input format to understand.
    task = task_for(DesignConfig({
        "enable": True,
        "task_mode": {
            task_mode: {
                "enable": True,
                "design_rate": full_fold_design_rate,
                "span_min": full_fold_span_min,
                "span_max": full_fold_span_max,
                "interface_bias": interface_bias,
                **({"shape": shape_specs} if shape_specs else {}),
            },
        },
    }, validate=False))

    atom_array = bioassembly["atom_array"]
    token_array = bioassembly["token_array"]
    instances = bioassembly.get(INSTANCES_KEY) or []
    n_atoms = len(atom_array)

    if not instances and not task.designs_without_antibody:
        # Not an antibody, or it was never annotated. Folding, untouched.
        # Consumes NO randomness, which is what keeps `abselector` replayable
        # against every run that predates `task_mode`.
        return BlankResult(mode="full_fold", instance=-1,
                           design_mask=np.zeros(len(token_array), dtype=bool),
                           restype_clone=np.full(len(token_array), IGNORE_INDEX,
                                                 dtype=np.int64),
                           notes=["no antibody instances"])

    # From here `has_antibody` gates every step that needs an instance: the
    # chain pruning, the Fv trim, the CDR window, the epitope marks and the
    # crop masks. A generate-mode structure with no CDR table runs the span
    # path instead, and must not touch any of them.
    has_antibody = bool(instances)

    preferred = {str(c) for c in prefer_chains if c and str(c) != "nan"}
    # chain_id, matching the instance table and indices.csv. A
    # label_asym_id is shared by every symmetry copy, so a label-keyed
    # mask would blank all of them at once -- 5.3% of design_train.
    chains = np.asarray(atom_array.chain_id).astype(str)

    if not has_antibody:
        # No instance to choose and no CDR to schedule over. The mode is NOT
        # drawn: `loop_fold` and `loop_design` both name a CDR window that
        # does not exist here, so drawing one and forcing it back to
        # `full_fold` would skew the realised mode shares the audit checks
        # against `data.design.*` -- reporting a broken schedule that is in
        # fact doing the only sensible thing.
        chosen, mode, mine = -1, "full_fold", set()
    elif instance is not None:
        chosen = instance
        mode = schedule.draw(rng)
        mine = set(instances[chosen]["antibody"]) | set(instances[chosen]["antigen"])
    else:
        # Prefer the instance the sampled row already points at, so the
        # cluster-weighted sampler decides which Fab is designed rather than
        # a second, independent dice roll.
        owners = [i for i, inst in enumerate(instances)
                  if preferred & set(inst["antibody"])]
        # One owner needs no draw. Several, and the draw stays INSIDE the
        # owners: falling back to the full instance list there could pick a
        # Fab that owns neither of the row's chains, which is the case the
        # preference exists to rule out. Exactly one draw either way, so the
        # rng stream below is unchanged.
        if len(owners) == 1:
            chosen = owners[0]
        elif owners:
            chosen = owners[int(rng.integers(len(owners)))]
        else:
            chosen = int(rng.integers(len(instances)))
        mode = schedule.draw(rng)
        mine = set(instances[chosen]["antibody"]) | set(instances[chosen]["antigen"])

    # --- keep the design system, drop the ballast ----------------------------
    # One training sample is ONE design task: this Fab, its antigen, and the
    # chains near enough to matter. `context` is resolved once at prep time
    # (mol/design/cdr.py), so nothing is computed per sample and no randomness
    # is consumed here -- an extra draw would shift every seeded decision
    # below it. It already excludes the other Fabs (a second antibody holds
    # surface that will be free at inference) and crystallographic copies of
    # this scaffold. Measured: the ballast was 83% of glycan tokens and took
    # 17.9% of a 256-token crop.
    #
    # Computed here rather than read off the record: a KD-tree query of
    # 5-19 ms against ~1-2 s a sample, and keeping it out of the data means
    # changing the rule no longer forces a dataset rebuild.
    # Skipped without an instance: "the design system" is defined relative to
    # a Fab, and with no antibody every chain is already context. Dropping
    # anything here would silently shrink a plain folding sample.
    dropped: set = set()
    rescued: set = set()
    keep = np.ones(n_atoms, bool)
    if has_antibody:
        context = context_chains_for(atom_array, instances[chosen], instances,
                                     context_cutoff)
        keep_chains = mine | set(context)
        # Backstop: never drop a chain the caller needs, even at the cost of
        # keeping ballast. A failed crop costs the whole sample.
        dropped = set(chains.tolist()) - keep_chains
        rescued = dropped & preferred
        dropped -= preferred
        if dropped:
            keep = ~np.isin(chains, sorted(dropped))

    # --- trim the antibody to its variable region ----------------------------
    # The constant domain carries no design signal and is about half a Fab.
    # Dropping it hands that budget to the antigen, which is the part the
    # model has to learn to bind. The span comes from the numbering (see
    # mol/design/cdr.py), so it is exact and an scFv stays in one piece.
    # A chain with no span is left whole: a wasteful crop beats a silently
    # truncated antibody.
    fv = (fv_ranges_for(atom_array, instances[chosen], sequences, fv_spans)
          if crop_to_fv and has_antibody else {})
    seq_ids = as_int(atom_array.label_seq_id)
    trimmed = 0
    if fv:
        outside = np.zeros(n_atoms, dtype=bool)
        for chain_id, span in fv.items():
            first, last = int(span[0]), int(span[1])
            on_chain = chains == str(chain_id)
            outside |= on_chain & ((seq_ids < first) | (seq_ids > last))
        if outside.any():
            trimmed = len({(c, int(s_)) for c, s_ in
                           zip(chains[outside], seq_ids[outside])})
            keep &= ~outside

    # --- choose the window ---------------------------------------------------
    if has_antibody:
        groups = atom_array.get_annotation(GROUP_ANNOTATION)
        in_antibody = np.isin(chains, list(instances[chosen]["antibody"]))
    else:
        groups = np.zeros(n_atoms, dtype=int)
        in_antibody = np.zeros(n_atoms, dtype=bool)
    present = sorted({int(g) for g in groups[in_antibody] if g > 0})
    window: tuple[int, ...] = ()
    if present and mode in ("loop_fold", "loop_design"):
        picked = contiguous_window(rng, len(present), loop_design_rate)
        window = tuple(present[i] for i in picked)

    result = BlankResult(mode=mode, instance=chosen, window=window,
                         dropped_chains=tuple(sorted(dropped)),
                         trimmed_residues=trimmed)
    if rescued:
        result.notes.append(f"kept {sorted(rescued)} (named by the sampled row)")
    if not present:
        # "on this instance" would be a lie without one -- and the two cases
        # want different follow-up: a missing CDR table is a prep bug, no
        # antibody at all is just a folding structure doing its job.
        result.notes.append("no CDR groups on this instance" if has_antibody
                            else "no antibody instances")

    # --- choose the region to design -----------------------------------------
    # `abselector`: only loop_design removes anything. loop_fold keeps the
    # sequence and withholds structure conditioning instead, which needs the
    # structure-group channel (Stage 1b); until then it behaves as full_fold.
    #
    # `generate`: a full_fold sample may ALSO design a random contiguous
    # span. The rate is deliberately below 1.0 -- if every full_fold sample
    # designed, nothing in the schedule would be plain folding any more and
    # the prior-erosion guard that full_fold is in the mix to provide would
    # be gone. Boltz-1 switches its pocket conditioning on in 30% of
    # iterations and RFantibody reveals 0-100% of hotspots for the same
    # reason: one checkpoint has to serve "design here", "design elsewhere"
    # and "just fold".
    region, notes = task.region(rng, atom_array, keep, mode, window,
                                in_antibody, groups)
    result.notes.extend(notes)

    # --- erase ---------------------------------------------------------------
    original = _restype_of(atom_array.get_annotation("cano_seq_resname"))
    # Snapshot BEFORE the rename below. The codebook lays a residue's slots
    # out from its native name, and the rename to UNK is what hides that name
    # from the model -- so the two must read different arrays.
    native_resname = np.asarray(
        atom_array.get_annotation("cano_seq_resname")).astype(str).copy()
    blanked_atoms = np.zeros(n_atoms, dtype=bool)
    if region.any():
        in_window = region
        names = np.asarray(atom_array.atom_name).astype(str)

        # Which residues OF the window to blank. The window fixes the loops;
        # this fixes how much of them goes. Residue keys are built in order
        # of appearance so the choice is reproducible.
        seq_text = np.asarray(atom_array.label_seq_id).astype(str)
        keys = np.array([f"{c}:{s_}" for c, s_ in zip(chains, seq_text)], dtype=object)
        ordered: dict[str, int] = {}
        for key in keys[in_window]:
            ordered.setdefault(key, len(ordered))
        residues = list(ordered)
        selected = masked_subset(rng, len(residues), mask_full_prob, mask_ratio_min)
        blanked_keys = {residues[i] for i in selected}
        result.blanked_of_window = (len(blanked_keys), len(residues))
        result.notes.append(
            f"blanked {len(blanked_keys)}/{len(residues)} residues of the region")
        blanked_atoms = in_window & np.isin(keys, list(blanked_keys))
        in_window = blanked_atoms
        if identity == "codebook":
            # The side chain STAYS. Its atom count is the codebook's primary
            # identity signal -- dropping it is precisely what reduced
            # `rilango/sft_bk` to the N/O parking alone and collapsed it onto
            # O. Only OXT goes, because it would make a C-terminal designed
            # residue 15 atoms where every other one is 14.
            keep &= ~(in_window & np.isin(names, codebook.EXCLUDED_ATOMS))
        else:
            keep &= ~(in_window & ~np.isin(names, BACKBONE_ATOMS))
        # The identity has to go from BOTH names: the featuriser reads
        # `cano_seq_resname` for restype, and `res_name` at three further
        # places (featurizer.py:282, 300, 494). "UNK" is in STD_RESIDUES, so
        # those checks still pass.
        for field_name in ("cano_seq_resname", "res_name"):
            values = np.asarray(atom_array.get_annotation(field_name)).astype(object)
            values[in_window] = BLANK_RESNAME
            atom_array.set_annotation(field_name, values.astype("<U5"))
        # The distogram representative is CB for a standard residue and CB is
        # gone; move it to CA, which is already the convention for GLY.
        # Replace the reference conformer too. Without this the hidden
        # identity is still readable straight off `ref_pos` -- see
        # `_unk_reference` for the measurement. Every blanked residue now
        # carries UNK's geometry, so the four atoms are identical whatever
        # they used to be.
        if (identity != "codebook"
                and "ref_pos" in atom_array.get_annotation_categories()):
            reference = np.asarray(atom_array.ref_pos).copy()
            for atom_name, xyz in _unk_reference().items():
                reference[in_window & (names == atom_name)] = xyz
            atom_array.set_annotation("ref_pos", reference)

        # PER TOKEN, NOT PER RESIDUE. Writing the representative onto "the
        # atom named CA" assumes one token per residue, which holds for the
        # 20 standard amino acids and FAILS for a modified one: those are
        # tokenised one token per ATOM, so clearing `in_window` stripped the
        # representative off every atom-token and only the token holding CA
        # got one back. The rest reached the confidence head with none, and
        # `confidence.py:224` died on 384 tokens against 378 representatives
        # -- xid 449, ~2% of protenix samples, the same step every restart.
        #
        # The token's CENTRE atom is the right anchor: it is CA for a
        # standard residue, so this is value-for-value what the old line did
        # there, and it is the atom itself for a per-atom token. It also
        # restores the parser's own invariant by construction --
        # `parser.py:837` asserts `centre_atom_mask.sum() ==
        # distogram_rep_atom_mask.sum()`, which is exactly one representative
        # per token.
        #
        # `_design_span` now refuses modified residues outright, so under
        # `generate` this should never fire. It stays because the CDR path
        # does NOT filter them: a modified residue inside a CDR window would
        # reach here through `loop_design`.
        rep = np.asarray(atom_array.distogram_rep_atom_mask).copy()
        rep[in_window] = 0
        centre_of = np.array([int(t.centre_atom_index) for t in token_array],
                             dtype=int)
        rep[centre_of[in_window[centre_of]]] = 1
        atom_array.set_annotation("distogram_rep_atom_mask", rep)

    # --- apply ---------------------------------------------------------------
    plan = None
    if identity == "codebook" and blanked_atoms.any():
        plan = codebook.build_gather(atom_array, keep, blanked_atoms,
                                     res_names=native_resname)
        if plan.undesignable:
            result.notes.append(
                f"{len(plan.undesignable)} residue(s) left intact: atom count "
                f"disagrees with the codeword, so they cannot be encoded")
        new_tokens, survivors = _rebuild_tokens_from_gather(
            token_array, plan.gather,
            np.asarray(atom_array.atom_name).astype(str)[plan.gather])
        bioassembly["atom_array"] = codebook.apply_gather(atom_array,
                                                          plan.gather)
        # `None` zeroes every designed slot -- boltzgen's rule, and the
        # default. The "unk" arm exists only to A/B the out-of-distribution
        # cost of an all-zero reference conformer on a pretrained folder;
        # see `codebook._designed_reference`.
        codebook.mask_reference(
            bioassembly["atom_array"], plan.designed, plan.slot,
            _unk_reference() if codebook_reference == "unk" else None)
    else:
        new_tokens, survivors = _rebuild_tokens(
            token_array, keep, np.asarray(atom_array.atom_name).astype(str))
        bioassembly["atom_array"] = atom_array[keep]
    # One name for "where each output atom came from", so anything written
    # after this point indexes the output array correctly whichever branch
    # ran. Under the codebook the gather both drops and DUPLICATES rows, so
    # `keep` no longer describes the output and using it would mis-size every
    # later annotation.
    output_index = plan.gather if plan is not None else np.flatnonzero(keep)
    bioassembly["token_array"] = new_tokens

    centres = np.array([int(t.centre_atom_index) for t in token_array],
                       dtype=int)[survivors]
    design = blanked_atoms[centres]
    clone = np.where(design, original[centres], IGNORE_INDEX).astype(np.int64)

    # Spread the per-token answer back over that token's atoms. Only the
    # centre atom is ever read (the featuriser indexes `centre_atoms`), but
    # filling the whole token keeps the annotation meaningful if anything
    # looks at it per atom.
    new_array = bioassembly["atom_array"]
    design_atoms = np.zeros(len(new_array), dtype=bool)
    clone_atoms = np.full(len(new_array), IGNORE_INDEX, dtype=np.int64)
    for token, is_design, value in zip(new_tokens, design, clone):
        if is_design:
            design_atoms[token.atom_indices] = True
            clone_atoms[token.atom_indices] = value
    new_array.set_annotation(DESIGN_ANNOTATION, design_atoms)
    new_array.set_annotation(CLONE_ANNOTATION, clone_atoms)

    # --- mark the epitope (Task 8) -------------------------------------------
    # LAST, because this is the only step that draws from `rng` after the
    # window. Everything above has a fixed draw order and a new draw inserted
    # among them would shift every seeded decision below it; appending cannot,
    # since nothing follows and `blank_for_sample` discards the generator.
    #
    # Always computed, never gated on whether the model's channel is on. That
    # makes the channel-off / channel-on A/B differ in the MODEL alone, with
    # a byte-identical data pipeline -- and this plan has already been burned
    # once by an A/B (xid 290/292) that moved two things at a time.
    #
    # Measured on the ORIGINAL array, before `keep` slices the side chains
    # away, and seeded from the instance's WHOLE CDR set rather than from the
    # residues this iteration happened to blank. Two separate reasons, both
    # found by the end-to-end test rather than reasoned out in advance:
    #
    #   * A blanked residue is down to `N CA C O`, and a CDR backbone is
    #     usually further from the antigen than its side chain is. Measuring
    #     after the strip found 2-9 epitope residues on the demo structures
    #     against the 15-25 a Fab interface really has, and NONE of them
    #     survived to the loss. The epitope is a property of the native
    #     complex; the mark is ground truth supplied from outside at
    #     inference, not something read off the degraded input, so it must be
    #     measured on the native geometry.
    #   * Seeding from the blanked subset would make the epitope jitter with
    #     the `masked_subset` draw -- the same complex would carry a
    #     different "where to bind" from epoch to epoch, which is noise in
    #     the one signal this channel exists to carry.
    #
    # Still gated on the sample actually designing something: "where to bind"
    # has no meaning for a plain folding sample, and marking one would teach
    # that a specified epitope does not imply a design task.
    # `has_antibody` as well: the marks are drawn relative to an antigen,
    # and a generate-mode span on a lone protein has no antibody-antigen
    # pair to define one. The annotation is still written below, so the
    # feature dict keeps the same keys whatever path ran.
    if specify_binding_sites and has_antibody:
        from mol.design.epitope_channel import sample_binding_marks

        resolved = (np.asarray(atom_array.is_resolved).astype(bool)
                    if "is_resolved" in atom_array.get_annotation_categories()
                    else np.ones(n_atoms, dtype=bool))
        # Constant within a residue, distinct across residues -- segmented
        # by biotite rather than keyed on `chain:label_seq_id`.
        #
        # The key looked safe ("an antigen is a polymer, so label_seq_id is
        # well defined") and is not. Measured on 6cxg: 197 of chain E's 355
        # atoms carry a BLANK label_seq_id, spanning about 24 real residues,
        # and a blank key collapses all of them into ONE index. The contact
        # query then counts them as a single residue -- under-counting the
        # epitope -- and the partial reveal, drawing that one index, marks
        # all 197 atoms at once. Both errors at the same time, and neither
        # visible to any per-sample invariant.
        #
        # `get_residue_starts` segments on a change in chain, res_id,
        # ins_code or res_name, so two distinct residues can never merge.
        # Blanking renames CDR residues to UNK before this runs, which is
        # safe: consecutive residues differ in res_id regardless of name.
        starts = get_residue_starts(atom_array, add_exclusive_stop=True)
        residue_index = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        # Empty unless this sample designs something, which makes
        # `sample_binding_marks` return all-UNSPECIFIED while still drawing
        # its task -- so the annotation is written in every mode and the
        # feature dict has the same keys whatever the schedule drew.
        loops = (in_antibody & (np.asarray(groups) > 0) & resolved
                 if blanked_atoms.any() else np.zeros(n_atoms, dtype=bool))
        antigen_atoms = (np.isin(chains, list(instances[chosen]["antigen"]))
                         & resolved)
        drawn = sample_binding_marks(
            rng,
            coords=np.asarray(atom_array.coord, dtype=float),
            residue_index=residue_index,
            design_mask=loops,
            target_mask=antigen_atoms,
            probs=binding_probs,
            atom_cutoff=binding_atom_cutoff,
            noise_std=binding_noise_std,
        )
        marks_full = drawn.marks
        marks = marks_full[output_index]
        new_array.set_annotation(BINDING_ANNOTATION, marks)
        kept_residues = residue_index[output_index]
        result.binding_marks = tuple(
            int(len(np.unique(kept_residues[marks == cls]))) for cls in (1, 2))
        result.binding_task = drawn.task
        result.binding_contacts = drawn.n_contact_residues
        # `centres` indexes the ORIGINAL array, which is the space
        # `marks_full` lives in -- so this is the per-surviving-token view
        # without a second alignment step that could drift.
        epitope = marks_full[centres] == 1
        result.epitope_mask = epitope if epitope.any() else None

    # What the cropper needs, in the surviving token index space.
    #
    # `abselector`:
    #   keep   -- the whole (already Fv-trimmed) antibody. Banking it is what
    #             stops a loop being evicted by the budget, and it leaves the
    #             remainder for the antigen.
    #   centre -- every CDR of the instance, not just the designed window, so
    #             the crop grows outward from the paratope and the antigen it
    #             admits is the part facing the loops.
    # `generate`:
    #   keep   -- the span and SPAN_CONTEXT_MARGIN residues either side.
    #   centre -- the span itself.
    #
    # Both left None when NOTHING WAS DESIGNED -- a plain-folding sample,
    # or an abselector sample on a structure with no antibody instance.
    # There is then nothing to protect and nowhere to centre, and the crop
    # should behave exactly as it would in a fold-only run; `design_mask`
    # alone is the task mask, which is what `crop_mode="loops"` already
    # passes, and the cropper guards `keep_mask is not None` (dataset.py).
    #
    # Gated on the TASK and not only on the data. Under `generate` the
    # designed span is the task, and banking the Fv while centring on the
    # CDRs built the crop around a region the sample is not designing --
    # see `SPAN_CONTEXT_MARGIN` for what that cost.
    result.keep_mask, result.centre_mask = task.crop_masks(
        design, chains, centres, atom_array, has_antibody, instances,
        chosen, groups)

    result.design_mask = design
    result.restype_clone = clone
    result.blanked_residues = int(design.sum())
    return result


def blank_for_sample(
    bioassembly: dict,
    sample_indice,
    design_configs: Mapping[str, Any],
    schedule,
    *,
    fv_spans: Optional[Mapping[str, Any]] = None,
    seed: int,
    epoch: int,
    name: str,
    idx: int,
) -> BlankResult:
    """Blank one sample the way the training pipeline does. THE call site.

    Exists so there is exactly one place that knows how a sample's identity
    becomes a blanking decision: the seed derivation and which config knobs
    reach :func:`blank_sample`. The dataset calls it, and so does anything
    that needs to re-derive what the dataset did -- a notebook, an audit, a
    debugging script.

    Without it, every such caller hand-copies this body, and each new knob
    silently desynchronises them: the copy keeps running with the old
    defaults and reports a decision that is *not* the one in the batch
    beside it. That has already happened twice here, once for
    ``mask_full_prob`` and once for ``mask_ratio_min``.

    The seed comes from ``(seed, epoch, name, idx)`` and never from worker
    RNG state, so a sample gets the same task whichever dataloader worker
    draws it and whatever ``num_workers`` is set to.
    """
    import numpy as _np

    from dfutils.sampling import derive

    # ONE resolver, so this function does not re-derive which mode is
    # active for every knob it forwards.
    design = (design_configs if isinstance(design_configs, DesignConfig)
              else DesignConfig(design_configs, validate=False))
    return blank_sample(
        bioassembly,
        _np.random.default_rng(derive(seed, epoch, name, idx)),
        schedule,
        loop_design_rate=float(design.of("abselector", "loop_design_rate", 0.5)),
        mask_full_prob=float(design.shared("mask_full_prob", 0.5)),
        mask_ratio_min=float(design.shared("mask_ratio_min", 0.15)),
        identity=str(design.shared("identity", "sequence") or "sequence"),
        task_mode=design.mode,
        full_fold_design_rate=float(design.of("generate", "design_rate", 0.3)),
        full_fold_span_min=int(design.of("generate", "span_min", 5)),
        full_fold_span_max=int(design.of("generate", "span_max", 30)),
        shape_specs=design.of("generate", "shape", None),
        interface_bias=float(design.of("generate", "interface_bias", 0.0)),
        codebook_reference=str(
            design.shared("codebook_reference", "zero") or "zero"),
        crop_to_fv=bool(design.of("abselector", "crop_to_fv", False)),
        context_cutoff=float(design.shared("context_cutoff", CONTEXT_CUTOFF)),
        specify_binding_sites=bool(
            design.shared("specify_binding_sites", False)),
        binding_probs={name: float(design.shared(name, 0.0))
                       for name in ("specify_binding", "specify_not_binding",
                                    "specify_binding_not_binding",
                                    "specify_none")},
        binding_atom_cutoff=float(design.shared("binding_atom_cutoff", 5.0)),
        binding_noise_std=float(design.shared("binding_noise_std", 1.0)),
        fv_spans=fv_spans,
        sequences=bioassembly.get("sequences"),
        prefer_chains=(sample_indice.get("chain_1_id"),
                       sample_indice.get("chain_2_id")),
    )
