"""Chain permutation, when one copy of a symmetric entity has been blanked.

WHY THIS EXISTS
---------------
`mol.utils.permutation.chain_permutation` corrects a real ambiguity: for a
homomer the model cannot know WHICH copy of an entity it drew where, because
the two copies are identical in its input. Scoring a swapped-but-correct
answer against a fixed chain assignment would punish the model for being
right, so the label is reassigned to whichever copy the prediction matches.

A design task destroys that premise. The blanked chain carries `UNK`
restypes, five-atom backbone stubs, the codebook's 14-slot padding and a
`design_mask` channel that is SET on it and CLEAR on its twin. The model can
tell them apart -- the features exist precisely so it can -- so there is no
symmetry left to correct for that chain, and permuting it onto its twin is
not a correction but a mislabelling.

The pipeline also cannot perform that permutation even if it wanted to. The
blanker pads each designed residue to `codebook.N_SLOTS` by DUPLICATING its
own N and O atoms, and `_select_atoms_by_mol_atom_index` pairs the n-th
occurrence of a `mol_atom_index` on one side with the n-th on the other.
Against the chain's own label that works -- the label was gathered from the
same array, so it holds the same duplicates. Against an UNBLANKED sibling
there is no second occurrence to pair with, so every parked slot is orphaned
and `build_permuted_indice` refuses the match.

Measured on 60 protenix `generate` samples:

* 26 (43%) had a sibling copy of the designed chain's entity;
* the cross-copy match failed on **26 of 26**;
* the number of orphaned atoms equalled the number of parked slots
  EXACTLY on all 26 -- median 104 of each.

In production that surfaced as ``chain permutation 0 -> 1: 133 of 682
predicted atoms have no counterpart`` on roughly one designing sample in
six -- the share where the heuristic actually proposed a cross-copy
assignment rather than mapping the chain to itself.

WHAT THE FAILURE COSTS
----------------------
More than the log line suggests. `chain_permutation.run` catches the refusal
and leaves the label unpermuted for the WHOLE CROP, because the raise
happens inside the loop over `best_match` -- so one designed chain's
orphaned slots discard the symmetry correction for every other chain in the
complex. And in training the chain permutation runs once, against the
mini-rollout (`mol.model.mol:1048`), so the label it produces is the target
for every loss term: the diffusion MSE, `label_dict["distance"]` for the
distogram (`loss.py:1573`), smooth-lDDT, bond, and all four confidence heads
via `lddt_mask`/`distance_mask` (`loss.py:1585-1591`). It is not a metrics
problem.

HOW IT IS FIXED
---------------
By saying what is already true: a blanked chain is no longer the same entity
as its unblanked twin. Giving it its own `entity_mol_id` makes it a
singleton entity on both sides, and the existing machinery does the rest --
the greedy matcher only ever considers chains of the same entity, so the
chain can only match itself, and `process_input`'s symmetry test
(`len(unique(entity_mol_id)) == len(unique(mol_id))`) takes the no-symmetry
fast path for a structure whose only symmetry was that pair.

Nothing special-cases the matching loop, and every chain WITHOUT a design
task keeps the permutation behaviour it has always had.

WHAT THIS GIVES UP, STATED RATHER THAN BURIED
---------------------------------------------
If the model genuinely swaps the designed chain with its twin, that is now
scored as an error instead of being corrected. That is the intended
reading: the two chains are distinguishable in the input, so a swap is a
mistake and not an equivalent solution. For a true homomer the sibling
carries the same SEQUENCE, so identity recovery would be unaffected either
way -- what differs is the conformation and the contacts, and those belong
to the chain that was actually blanked.
"""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Optional

import torch

__all__ = ["designed_chain_ids", "isolate_designed_chains"]


def designed_chain_ids(
    pred_dict: Mapping[str, Any],
) -> Optional[torch.Tensor]:
    """The `mol_id` of every chain carrying at least one designed token.

    Returns None when the question does not apply -- design is off, or the
    features needed to answer it are absent. None and an empty tensor are
    deliberately different: the first means "not a design run", the second
    means "a design run that blanked nothing in this crop".

    Args:
        pred_dict: the permutation's prediction dict, which is
            `input_feature_dict` plus `coordinate`
            (`chain_permutation/__init__.py:101`) -- so `design_mask` and
            `atom_to_token_idx` are already in it on a design run.

    Returns:
        A 1-D tensor of chain ids, or None.
    """
    for key in ("design_mask", "atom_to_token_idx", "mol_id"):
        if key not in pred_dict:
            return None

    design_mask = torch.as_tensor(pred_dict["design_mask"]).reshape(-1).bool()
    atom_to_token = torch.as_tensor(
        pred_dict["atom_to_token_idx"]).reshape(-1).long()
    mol_id = torch.as_tensor(pred_dict["mol_id"]).reshape(-1).long()

    # A per-TOKEN mask indexed by per-ATOM indices. Guarded rather than
    # assumed: an out-of-range gather here would raise from inside vendor
    # code at a point that says nothing about design.
    if int(design_mask.numel()) == 0 or int(atom_to_token.numel()) == 0:
        return None
    if int(atom_to_token.max()) >= int(design_mask.numel()):
        return None
    if int(mol_id.numel()) != int(atom_to_token.numel()):
        return None

    return torch.unique(mol_id[design_mask[atom_to_token]])


def isolate_designed_chains(
    pred_dict: MutableMapping[str, Any],
    label_full_dict: MutableMapping[str, Any],
) -> int:
    """Give each designed chain its own entity id, in BOTH dicts.

    A no-op on a folding run, on a design run whose crop blanked nothing,
    and on any structure whose chain numbering does not line up between the
    two dicts (see the subset guard below).

    The tensors are REPLACED, never written through. `pred_dict` shares its
    tensors with `input_feature_dict` and `label_full_dict` is the label
    itself, so an in-place write would leak a fabricated entity id into the
    rest of the step -- `process_input`'s own ``pred_dict[key].long()``
    returns the SAME tensor when the dtype already matches, so there is no
    copy upstream to rely on.

    Args:
        pred_dict: prediction side; mutated by key assignment.
        label_full_dict: ground-truth side; mutated by key assignment.

    Returns:
        How many chains were isolated. 0 means nothing was changed.
    """
    designed = designed_chain_ids(pred_dict)
    if designed is None or int(designed.numel()) == 0:
        return 0
    if "entity_mol_id" not in pred_dict or "entity_mol_id" not in label_full_dict:
        return 0
    if "mol_id" not in label_full_dict:
        return 0

    pred_mol = torch.as_tensor(pred_dict["mol_id"]).reshape(-1).long()
    label_mol = torch.as_tensor(label_full_dict["mol_id"]).reshape(-1).long()

    # KEYED ON `mol_id`, so the two dicts must agree about what a chain id
    # means. `process_input` tolerates them disagreeing -- it rebuilds the
    # mapping with `check_pattern_and_create_mapping` -- and under that
    # branch a chain id is not a shared key and this relabelling would
    # isolate two different chains. Skipping leaves the previous behaviour,
    # which is the failure we started with and not something worse.
    if not bool(torch.isin(torch.unique(pred_mol), torch.unique(label_mol)).all()):
        return 0

    pred_entity = torch.as_tensor(pred_dict["entity_mol_id"]).reshape(-1).long()
    label_entity = torch.as_tensor(
        label_full_dict["entity_mol_id"]).reshape(-1).long()

    pred_entity = pred_entity.clone()
    label_entity = label_entity.clone()

    # Above every id in use on EITHER side, so the fresh ids cannot collide
    # with a real entity or with each other.
    next_id = int(max(int(pred_entity.max()), int(label_entity.max()))) + 1

    isolated = 0
    for chain in designed.tolist():
        on_pred = pred_mol == int(chain)
        on_label = label_mol == int(chain)
        if not bool(on_pred.any()) or not bool(on_label.any()):
            # A designed chain the label does not have. There is nothing to
            # pin it to, and inventing an entity for one side only would
            # make the two dicts disagree about the entity table.
            continue
        pred_entity[on_pred] = next_id
        label_entity[on_label] = next_id
        next_id += 1
        isolated += 1

    if isolated:
        pred_dict["entity_mol_id"] = pred_entity
        label_full_dict["entity_mol_id"] = label_entity
    return isolated
