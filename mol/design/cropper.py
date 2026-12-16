"""Croppers: one per ``task_mode``, over a shared design-aware base.

WHY THIS FILE EXISTS
--------------------
`mol.utils.cropping.CropData` is the vendor cropper, forked from Protenix.
Everything a DESIGN task needs on top of it lives here instead of as
`if task_mode == "generate"` tests scattered through the dataset, the
blanker and the cropper -- which is what it was, and which made the answer
to "what does generate do differently" a grep rather than a class.

CropData offers exactly two hooks and this module fills them:

    prefer_method()     last word on WHICH crop method runs
    refine_selection()  last word on WHICH TOKENS it keeps

Nothing here can evict a task token. `CropData.get_crop_indices` asserts
the task-token guarantee AFTER calling `refine_selection`, so a mistake in
this file fails loudly at the sample rather than quietly at the loss.

THE LADDER
----------
    CropData            vendor: rank and take the best N
      DesignCropper     + coherence, + method feasibility   (every task)
        AbselectorCropper   CDR tasks on antibody data
        GenerateCropper     a span anywhere on any corpus
"""

from typing import Optional

import numpy as np
import torch
from scipy.spatial.distance import cdist

from mol.utils.cropping import CropData

__all__ = ["DesignCropper", "AbselectorCropper", "GenerateCropper",
           "cropper_for", "enforce_crop_coherence",
           "MIN_FRAGMENT_TOKENS", "ISLAND_CUTOFF"]


#: A kept run shorter than this, which is a PROPER FRAGMENT of a longer
#: chain and holds no task token, is dropped as debris. 16 residues is
#: about a beta-hairpin: below it a piece has no fold of its own, so all it
#: can contribute to a rigid superposition is the error in where the model
#: put it.
#:
#: Chosen by measurement. Sweeping it over 100 generate samples of
#: `design_overfit`, counting the pieces the designed chain arrives in:
#:
#:     off    >1 piece 46%   3+ 28%   mean 2.58   max 12
#:     4      >1 piece 43%   3+ 18%   mean 2.06   max  8
#:     8      >1 piece 42%   3+ 18%   mean 1.75   max  6
#:     16     >1 piece 27%   3+  1%   mean 1.28   max  3
#:
#: and it costs nothing: context tokens for the fit went UP across that
#: sweep (110 -> 115), because the budget freed from stubs is spent
#: extending the run that matters. Interface contact was unchanged.
MIN_FRAGMENT_TOKENS = 16

#: Two pieces of the crop this far apart, with nothing between them, are
#: not in contact. 8 A is the same cutoff `data.design.context_cutoff` uses
#: to decide which chains belong to a design system, so "in the crop" and
#: "in the context" cannot disagree.
ISLAND_CUTOFF = 8.0


def enforce_crop_coherence(
    selected: torch.Tensor,
    centre_coords: np.ndarray,
    chain_id: torch.Tensor,
    resolved: np.ndarray,
    crop_size: int,
    forced: Optional[np.ndarray] = None,
    uid: Optional[np.ndarray] = None,
    min_fragment: int = MIN_FRAGMENT_TOKENS,
    island_cutoff: float = ISLAND_CUTOFF,
) -> torch.Tensor:
    """Make a crop one connected thing instead of a bag of nearby tokens.

    WHY
    ---
    Both crop methods pick what to keep by ranking and taking the best N --
    a `topk` over distance for the spatial methods, chain order for the
    contiguous one. Neither asks whether the result HANGS TOGETHER, and two
    distinct failures fall out of that one omission.

    ISLANDS. A whole chain kept with nothing near it. Measured on
    `design_demo`: 6 occurrences over 2 of 120 generate samples, 70 of
    30,317 tokens, one sitting 35 A from the nearest atom of anything else
    in the crop (6b3m, a second protomer copy that cleared the distance cut
    by ~1 A). The model is handed a chain floating in space and asked to
    place it, which is a docking problem it was not given the information
    to solve.

    FRAGMENTS. More common, and invisible to an island check because the
    pieces TOUCH. A chain coils, so a crop grown outward from a short span
    picks up loops of the same chain that are adjacent in space but far
    apart in sequence -- measured gaps up to 126 residues, against at most
    15 on the antibody path where the crop keeps a whole Fv. 42% of
    generate samples arrived with the designed chain in more than one
    piece, 34% in three or more.

    The second is what breaks `design/rmsd_context`, which fits one rigid
    superposition on exactly those atoms. On xid 445 it failed (>5 A) on
    119 of 216 steps with a median of 7.7 A, against 7 of 272 and a median
    of 1.1 A on the antibody run -- and `rmsd_designed` is read in that
    same broken frame, so half that run's headline numbers describe
    nothing.

    WHAT IT DOES
    ------------
    1. Cut the selection into maximal runs of consecutive token indices on
       one chain. Drop a run only if ALL of: shorter than ``min_fragment``,
       holds no task token, is a proper fragment of a longer chain, and
       sits on a chain that carries the task.
    2. Drop any remaining group not within ``island_cutoff`` of the group
       holding the task -- or, with no task, of the largest group.
    3. Spend the freed budget GROWING the survivors outward along the
       chain, nearest the task first, rather than re-running the distance
       ranking. Re-ranking would hand the budget straight back to the
       debris just removed; extending an existing run cannot create a new
       fragment, which is the property the whole pass is for.

    SHORT IS NOT THE SAME AS DEBRIS
    -------------------------------
    The length test is scoped to chains that carry task tokens, and the
    reason is the whole point of an interface crop: `SpatialInterfaceCropping`
    admits the partner's CONTACT residues, which are short runs by
    construction. They are the most valuable tokens in the crop, not debris.

    Measured when the rule was applied to every chain: 25 of 40 abselector
    crops lost their antigen outright -- partner present in 15 of 40 rather
    than 40 of 40, mean chain count 3.38 -> 2.38, the minimum being heavy
    plus light and nothing else. An antibody run would have been training
    against no antigen at all.

    Scoping it costs nothing it was bought for. `rmsd_context` fits on the
    DESIGNED chain's own atoms, so only that chain's fragmentation ever
    entered the number; a scattered antigen was never part of that fit.
    Islands are still caught on every chain, which is the test that should
    catch a chain adrift.

    A WHOLE CHAIN IS NOT A FRAGMENT
    -------------------------------
    The length test asks whether a run is a BROKEN PIECE, not whether it is
    small. A 10-token glycan, a bound peptide, an ion -- these arrive
    complete and are real data; dropping them would quietly delete ligands
    from antibody crops. Measured before the distinction was drawn: every
    one of 60 abselector crops changed and the mean chain count fell from
    3.48 to 2.37. Only a run with more of its own chain left outside the
    crop is debris. A complete chain that is genuinely adrift is still
    caught, by the island test, which is the test that should catch it.

    WHAT IT DELIBERATELY DOES NOT DO
    --------------------------------
    Nothing here can evict a task token: step 1 protects any run holding
    one, step 2 anchors on them, and the caller still asserts they
    survived.

    Growth stops at anything tokenised per atom. `ref_space_uid` groups a
    ligand or modified residue into several tokens and this pass runs AFTER
    `crop_complete_ligand_unstdRes` has made those groups whole, so growing
    into the middle of one would undo that silently.

    And the pass is skipped when no cropping happened (``crop_size`` at or
    above the token count, or non-positive). An assembly that was never cut
    is not debris -- it is the structure as deposited.
    """
    idx = np.unique(np.asarray(selected, dtype=int).reshape(-1))
    chains = np.asarray(chain_id).reshape(-1)
    n_tokens = len(chains)
    if crop_size is None or crop_size <= 0 or crop_size >= n_tokens:
        return selected
    if len(idx) < 2:
        return selected

    coords = np.asarray(centre_coords, dtype=np.float64)
    resolved = np.asarray(resolved, dtype=bool).reshape(-1)
    force = (np.zeros(n_tokens, dtype=bool) if forced is None
             else np.asarray(forced, dtype=bool).reshape(-1).copy())

    # --- 1. cut into runs ----------------------------------------------------
    cut = np.flatnonzero((np.diff(idx) != 1)
                         | (chains[idx[1:]] != chains[idx[:-1]])) + 1
    runs = np.split(idx, cut)
    _, chain_index = np.unique(chains, return_inverse=True)
    chain_sizes = np.bincount(chain_index)

    def is_whole_chain(run):
        return len(run) == int(chain_sizes[chain_index[run[0]]])

    # The length test applies ONLY to chains that carry the task -- see
    # "SHORT IS NOT THE SAME AS DEBRIS" in the docstring.
    task_chains = set(chains[force].tolist()) if force.any() else set()
    keep_runs = [r for r in runs
                 if len(r) >= min_fragment
                 or force[r].any()
                 or is_whole_chain(r)
                 or chains[r[0]] not in task_chains]
    if not keep_runs:
        return selected

    # --- 2. drop what is not in contact --------------------------------------
    if len(keep_runs) > 1:
        n = len(keep_runs)
        near = np.zeros((n, n), dtype=bool)
        for a in range(n):
            for b in range(a + 1, n):
                close = cdist(coords[keep_runs[a]],
                              coords[keep_runs[b]]).min() <= island_cutoff
                near[a, b] = near[b, a] = close
        # Connected components, by hand: at most a few dozen runs, and a
        # breadth-first walk is easier to read than a sparse-graph import.
        label = -np.ones(n, dtype=int)
        group = 0
        for start in range(n):
            if label[start] >= 0:
                continue
            stack, label[start] = [start], group
            while stack:
                a = stack.pop()
                for b in np.flatnonzero(near[a] & (label < 0)):
                    label[b] = group
                    stack.append(int(b))
            group += 1
        anchored = {label[i] for i, r in enumerate(keep_runs) if force[r].any()}
        if not anchored:
            # No task to anchor on -- a plain folding sample. Keep the
            # biggest group by TOKEN count, not by number of runs: one long
            # chain is the structure, three stray loops are not.
            sizes = np.bincount(label, weights=[len(r) for r in keep_runs],
                                minlength=group)
            anchored = {int(np.argmax(sizes))}
        keep_runs = [r for i, r in enumerate(keep_runs) if label[i] in anchored]

    kept = np.zeros(n_tokens, dtype=bool)
    for r in keep_runs:
        kept[r] = True
    if not kept.any():
        return selected

    # --- 3. grow the survivors back out --------------------------------------
    multi_token = None
    if uid is not None:
        _, inverse = np.unique(np.asarray(uid).reshape(-1), return_inverse=True)
        multi_token = np.bincount(inverse)[inverse] > 1

    # Nearest the task first, so the budget buys context where the loss is.
    anchor = coords[force] if force.any() else coords[kept]
    order = sorted(range(len(keep_runs)),
                   key=lambda i: float(cdist(coords[keep_runs[i]], anchor).min())
                   if len(anchor) else 0.0)
    edges = [[int(r[0]) - 1, int(r[-1]) + 1] for r in keep_runs]
    budget = int(crop_size) - int(kept.sum())
    moved = True
    while budget > 0 and moved:
        moved = False
        for i in order:
            for side in (0, 1):
                if budget <= 0:
                    break
                j = edges[i][side]
                if j < 0 or j >= n_tokens:
                    continue
                if chains[j] != chains[keep_runs[i][0]]:
                    continue
                if kept[j]:
                    # Ran into another kept run -- step past it rather than
                    # stop, so two runs on one chain can knit together.
                    edges[i][side] = j - 1 if side == 0 else j + 1
                    moved = True
                    continue
                if not resolved[j] or (multi_token is not None
                                        and multi_token[j]):
                    # STEP OVER, do not stall. An unresolved token has no
                    # coordinate, and a multi-token residue was made whole
                    # by `crop_complete_ligand_unstdRes` -- neither belongs
                    # in the crop, but neither is a reason to stop growing
                    # a chain that continues past it. Stopping wasted the
                    # budget outright: an untrimmed antibody at crop 512
                    # came back with 333 tokens, because growth hit the
                    # constant domain's disorder and gave up there.
                    #
                    # The gap this leaves is a gap in UNPLACEABLE tokens,
                    # which is the same gap `abselector` has always had --
                    # median 3 residues, at most 15 -- and it cannot
                    # contribute error to a superposition it is not in.
                    edges[i][side] = j - 1 if side == 0 else j + 1
                    moved = True
                    continue
                kept[j] = True
                budget -= 1
                moved = True
                edges[i][side] = j - 1 if side == 0 else j + 1

    out = np.flatnonzero(kept)
    # Against the budget OR the input, whichever is larger. The pass only
    # ever drops and regrows, so it must not GROW a selection that arrived
    # over budget -- but it must not crash on one either.
    assert len(out) <= max(int(crop_size), len(idx)), (
        f"coherence pass returned {len(out)} tokens for a crop of "
        f"{crop_size} from {len(idx)}")
    return torch.as_tensor(out, dtype=torch.long)


class DesignCropper(CropData):
    """What every design task needs on top of the vendor cropper.

    Two behaviours, both keyed on the TASK MASK rather than on the mode, so
    a sample that carries no design task is left exactly as the base
    pipeline would have left it -- which is what keeps the plain-folding
    share of a design run comparable to base Mol-1.
    """

    #: Subclass hook. ``None`` means "honour whatever the dataset passed".
    force_spatial_only: Optional[bool] = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.force_spatial_only is not None:
            self.spatial_only = bool(self.force_spatial_only)

    def prefer_method(self, method: str) -> str:
        """Move a scattered task off ContiguousCropping.

        That method models the task as ONE solid interval per chain: it
        takes the (min, max) of the task tokens on a chain and treats
        everything between as owed. A scattered task breaks the assumption
        silently -- measured on an interface sample, 18 tokens across local
        15..177 of one chain and 60 across 0..164 of another claimed 328
        tokens of a 256-token crop, and the method kept 41 of 78 task
        tokens.

        Per SAMPLE, deliberately. `spatial_only` is the per-dataset form of
        the same idea and it costs too much: pinned on, it changed the crop
        method for 14 of 40 rows that had no design task at all, because
        dropping an option re-rolls the weighted choice.
        """
        if method == "ContiguousCropping" and not self.contiguous_can_serve():
            return "SpatialCropping"
        return method

    def contiguous_can_serve(self) -> bool:
        """Can ContiguousCropping actually deliver this task?

        TWO questions, because the method makes one promise and the crop
        guarantee asserts a different one.

        ContiguousCropping keeps ONE INTERVAL PER CHAIN -- it takes the
        (min, max) of the task tokens on a chain and a window around it.
        So what it must afford is the sum of those interval WIDTHS, not
        the task's token COUNT. The guarantee in `cropping.py` asserts on
        the count ("n_task <= crop_size"), and the two disagree exactly
        when the task is sparse: xid 529 raised "dropped 25 of 346
        resolved task tokens that fit in a crop of 384" on a scaffold
        sample whose 346 tokens were spread over an interval wider than
        384. They fit; they do not fit CONTIGUOUSLY.

        Checking width here, rather than relaxing the assertion, keeps the
        guarantee as strong as it was -- it caught this -- and moves the
        sample to a method that can honour it.
        """
        return self.task_is_one_run() and self.task_fits_contiguously()

    def task_is_one_run(self) -> bool:
        """Is the task one contiguous run on one chain?

        A CDR window, and a generate span with its banked context, both
        are -- which is what ContiguousCropping was taught to honour.
        """
        if self.task_token_mask is None:
            return True
        idx = np.flatnonzero(np.asarray(self.task_token_mask, dtype=bool))
        if len(idx) == 0:
            return True
        chains = np.asarray(self.atom_array.asym_id_int[
            self.token_array.get_annotation("centre_atom_index")])
        if len(np.unique(chains[idx])) > 1:
            return False
        return int(idx[-1] - idx[0] + 1) == len(idx)

    def task_fits_contiguously(self) -> bool:
        """Do the task's per-chain INTERVALS fit the crop budget?

        `get_continues_crop_index` reserves `hi - lo + 1` per task chain
        and allots the rest in shuffled order, so a task needs the SUM of
        its interval widths, not its token count. A sparse task on a chain
        longer than the crop cannot be served however few tokens it has.
        """
        if self.task_token_mask is None:
            return True
        mask = np.asarray(self.task_token_mask, dtype=bool)
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return True
        # `getattr`, because the gate is also reachable from a cropper built
        # without a budget -- the base class sets `crop_size` in __init__,
        # but the contiguity half of this check never needed it and tests
        # construct the object directly. No budget means nothing to exceed.
        crop_size = getattr(self, "crop_size", None)
        if not crop_size:
            return True
        chains = np.asarray(self.atom_array.asym_id_int[
            self.token_array.get_annotation("centre_atom_index")])
        width = 0
        for chain in np.unique(chains[idx]):
            on = idx[chains[idx] == chain]
            width += int(on[-1] - on[0] + 1)
        return width <= int(crop_size)

    def refine_selection(self, selected, chain_id, resolved, uid=None):
        return enforce_crop_coherence(
            selected=selected,
            centre_coords=self.atom_array.coord[
                self.token_array.get_annotation("centre_atom_index")],
            chain_id=chain_id,
            resolved=resolved,
            crop_size=self.crop_size,
            forced=self.task_token_mask,
            uid=uid,
        )


class AbselectorCropper(DesignCropper):
    """`task_mode='abselector'` -- CDR tasks on antibody data.

    Keeps `spatial_only` as configured. The flag bars ContiguousCropping
    because a sequence-contiguous crop cannot respect an antibody-antigen
    interface, and an antibody-antigen sample is nothing but an interface.
    BoltzGen's antibody path is spatial-only for the same reason.
    """

    force_spatial_only = None


class GenerateCropper(DesignCropper):
    """`task_mode='generate'` -- a span anywhere, on any corpus.

    PINS `spatial_only` OFF. Barring ContiguousCropping outright is too
    blunt here: a generate task mask is one contiguous run on one chain,
    which that method honours, and `prefer_method` moves the rare sample
    whose mask is not.

    Leaving it on cost more than it bought. The gate is per DATASET, so it
    applied to every draw in a generate run: measured on protenix, the crop
    method changed on 14 of 40 rows against the base pipeline, and 4 of 9
    samples that designed NOTHING -- the plain-folding share that exists to
    preserve the prior -- stopped matching base Mol-1 on that alone.
    """

    force_spatial_only = False


CROPPERS = {"abselector": AbselectorCropper, "generate": GenerateCropper}


def cropper_for(task_mode: Optional[str]) -> type:
    """The cropper class a ``task_mode`` asks for.

    Falls back to the vendor `CropData` when design is off entirely, so a
    plain folding run never pays for -- or is changed by -- any of this.
    """
    if not task_mode:
        return CropData
    try:
        return CROPPERS[str(task_mode)]
    except KeyError:
        raise ValueError(
            f"task_mode {task_mode!r} has no cropper; choose one of "
            f"{sorted(CROPPERS)}") from None
