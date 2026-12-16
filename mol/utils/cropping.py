# Copyright 2024 ByteDance and/or its affiliates.
# Modifications Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified by Molence Bio
# Based on Protenix: https://github.com/bytedance/Protenix
# Upstream revision: bd54a05d047b8925a241056f36d619700604068a
# Upstream file: protenix/utils/cropping.py

import copy
import random
from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
from biotite.structure import AtomArray
from scipy.spatial.distance import cdist

from mol.data.tokenizer import TokenArray


def identify_mol_type(
    ref_space_uid: torch.Tensor,
    atom_sums: torch.Tensor,
    chain_id: torch.Tensor,
    chain_lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Generate mol_type masks based on the given rules.

    Args:
        ref_space_uid (torch.Tensor): A tensor of unique ids, shape (N,).
        atom_sums (torch.Tensor): A tensor of atom sums corresponding to each unique id, shape (N,).
        chain_id (torch.Tensor): A tensor of chain IDs corresponding to each unique id, shape (N,).
        chain_lengths (torch.Tensor): A tensor of chain lengths, shape (num_chains,).

    Returns:
        is_metal (torch.Tensor): A mask indicating metals.
        first_indices (torch.Tensor): A tensor of first indices for each unique id, shape (N,).
        last_indices (torch.Tensor): A tensor of last indices for each unique id, shape (N,).
    """

    assert (
        ref_space_uid.shape == atom_sums.shape
    ), "ref_space_uid and atom_sums must have the same shape."
    # Initialize masks
    is_metal = torch.zeros_like(ref_space_uid, dtype=torch.bool)
    first_indices = torch.zeros_like(ref_space_uid, dtype=torch.long)
    last_indices = torch.zeros_like(ref_space_uid, dtype=torch.long)

    # Count occurrences of each ref_space_uid
    unique_ids, counts = torch.unique(ref_space_uid, return_counts=True)
    for unique_id, count in zip(unique_ids, counts):
        mask = ref_space_uid == unique_id
        first_index = mask.nonzero(as_tuple=False)[0].item()
        last_index = mask.nonzero(as_tuple=False)[-1].item()
        first_indices[mask] = first_index
        last_indices[mask] = last_index
        atom_sum = atom_sums[mask]

        if count == 1 and chain_lengths[chain_id[mask].long()] == 1:
            is_metal[mask] = atom_sum == 1

    return (
        is_metal,
        first_indices,
        last_indices,
    )


def get_interface_token(
    chain_id: torch.Tensor,
    reference_chain_id: torch.Tensor,
    token_distance: torch.Tensor,
    token_distance_mask: torch.Tensor,
    interface_minimal_distance: int = 15,
) -> torch.Tensor:
    """
    Get tokens in contact with the other chain.
    Args:
        chain_id:           [all_token_length, ], chain ID of each token
        reference_chain_id: [1] or [2], the reference atom is selected within the reference chains
        token_distance:     [chain/interface_token_length, all_token_length], distance matrix between the chain/interface tokens and the assembly tokens
        token_distance_mask:[chain/interface_token_length, all_token_length], indicates valid distance
        interface_minimal_distance: the minimal distance to any other chains
    Returns:
        interface_token_indices: indices of tokens of interface
    """
    # expand reference_chain_id to chain_id shape
    expand_reference_chain_id = torch.zeros(chain_id.size(), dtype=torch.int)
    for _chain_id in reference_chain_id:
        expand_reference_chain_id += chain_id == _chain_id

    # get distance mask, difference chain mask
    mask_distance = token_distance < interface_minimal_distance
    mask_diff_chain = (chain_id[None, :] != chain_id[:, None])[
        expand_reference_chain_id.nonzero(as_tuple=True)[0]
    ]

    mask = mask_distance * mask_diff_chain * token_distance_mask
    mask_interface = torch.sum(mask, dim=-1)
    interface_token_indices = torch.nonzero(mask_interface, as_tuple=True)[0]
    return interface_token_indices


def pick_token_nearest_centroid(
    centre_mask: np.ndarray,
    coords: np.ndarray,
    resolved: np.ndarray,
) -> Optional[int]:
    """Index of the token closest to the centroid of the selected tokens.

    The crop then grows outward from there, so these are the tokens it is
    centred ON -- which is not the same question as which tokens it KEEPS.
    An antibody crop keeps the whole Fv but centres on the CDRs, because the
    Fv's own centre of mass sits between the two domains rather than at the
    paratope.

    Only RESOLVED tokens count: an unresolved one carries coordinates of
    exactly the origin and would drag the centroid off the paratope.

    Returns None when nothing is selected, so the caller falls back to the
    stock random pick.
    """
    selected = np.asarray(centre_mask, dtype=bool) & np.asarray(resolved, dtype=bool)
    if not selected.any():
        return None
    centroid = np.asarray(coords)[selected].mean(axis=0)
    distance = cdist(np.asarray(coords), centroid[None]).reshape(-1)
    distance[~selected] = np.inf       # the centre must be one of the CDRs
    return int(np.argmin(distance))


def get_spatial_crop_index(
    tokens: torch.Tensor,
    chain_id: torch.Tensor,
    token_distance: torch.Tensor,
    token_distance_mask: torch.Tensor,
    reference_chain_id: torch.Tensor,
    ref_space_uid_token: torch.Tensor,
    crop_size: int,
    crop_complete_ligand_unstdRes: bool = False,
    interface_crop: bool = False,
    interface_minimal_distance: int = 15,
    task_token_mask: Optional[torch.Tensor] = None,
    token_indices_in_ref: Optional[np.ndarray] = None,
    centre_token_mask: Optional[np.ndarray] = None,
    centre_coords: Optional[np.ndarray] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Crop sequences continuesly across chains.
    Args:
        tokens:   [all_token_length,], all tokens within an assembly
        chain_id: [all_token_length,], all tokens' chain ID within an assembly
        token_distance: [chain/interface_token_length, all_token_length], distance matrix between the chain/interface tokens and the assembly tokens
        token_distance_mask: [chain/interface_token_length, all_token_length], indicates valid distance
        reference_chain_id:  [1] or [2],the reference atom is selected within the reference_chains ID
        crop_size: total crop size of the whole assembly
        interface_crop: whether use interface tokens as referenced token
        interface_minimal_distance: the minimal distance to any other chains
        task_token_mask: [all_token_length,] bool, the tokens the training
            task is ABOUT -- the blanked CDR loops. Tokens it selects are
            guaranteed a place in the crop, and the reference token is drawn
            from inside it. Named for the task rather than for blanking
            because loop_fold will mark a window without erasing it and needs
            the same guarantee. None reproduces the stock behaviour exactly.
        token_indices_in_ref: [ref_token_length,] the global token index of
            each row of `token_distance`, needed to read `task_token_mask` in
            the reference index space.
    Returns:
        selected_token_indices: torch.Tensor, shape=(min(crop_size, tokens.shape[0]), )
    """

    # A named paratope overrides everything below. `token_indices_in_ref`
    # has already been narrowed to those tokens by the caller, so the query
    # is simply whichever of them is nearest their centroid -- deterministic,
    # and it decides how much antigen the crop admits.
    #
    # It must short-circuit the interface path rather than run after it:
    # `get_interface_token` indexes by the ROW's reference chains, which no
    # longer match the narrowed subset, and raises a shape error.
    centred = None
    if centre_token_mask is not None and centre_coords is not None \
            and token_indices_in_ref is not None:
        in_ref = np.asarray(centre_token_mask)[np.asarray(token_indices_in_ref)]
        centred = pick_token_nearest_centroid(
            in_ref, np.asarray(centre_coords)[np.asarray(token_indices_in_ref)],
            np.asarray(token_distance_mask.bool().any(-1)))

    # interface spatial cropping: select reference tokens with contact to the other
    if centred is not None:
        reference_token_indices = torch.tensor([int(centred)])
    elif interface_crop and interface_minimal_distance is not None:
        reference_token_indices = get_interface_token(
            chain_id=chain_id,
            reference_chain_id=reference_chain_id,
            token_distance=token_distance,
            token_distance_mask=token_distance_mask,
            interface_minimal_distance=interface_minimal_distance,
        )
        if len(reference_token_indices) < 1 and len(reference_chain_id) == 1:
            # If a chain does not contain any interfacial atoms, use all resolved tokens.
            reference_token_indices = torch.nonzero(
                token_distance_mask.bool().any(-1), as_tuple=True
            )[0]
    else:
        # select reference tokens within the given chain or interface
        reference_token_indices = torch.nonzero(
            token_distance_mask.bool().any(-1), as_tuple=True
        )[0]

    # random select one token from reference_token_indices
    assert len(reference_token_indices) > 0, "No resolved atoms in reference tokens!"

    # No paratope named: fall back to preferring a reference inside the
    # task window, which is what Task 4b did before the Fv crop existed.
    if centred is None and task_token_mask is not None \
            and token_indices_in_ref is not None:
        task_in_ref = torch.as_tensor(
            np.asarray(task_token_mask)[np.asarray(token_indices_in_ref)],
            dtype=torch.bool,
        )
        in_task = task_in_ref[reference_token_indices]
        if bool(in_task.any()):
            reference_token_indices = reference_token_indices[in_task]

    random_idx = torch.randint(0, reference_token_indices.shape[0], (1,),
                               generator=generator).item()
    reference_token_idx = reference_token_indices[random_idx].item()

    assert (
        token_distance_mask[reference_token_idx].bool().any()
    ), "Select a unresolved reference token"
    distance_to_reference = token_distance[reference_token_idx]
    distance_to_reference_mask = token_distance_mask[reference_token_idx]

    if centre_token_mask is not None:
        # Distance to the PARATOPE, not to one token at its centre. The rows
        # of `token_distance` are already exactly the paratope tokens (the
        # caller narrowed the reference set to them), so an elementwise min
        # over rows is the distance to the loop surface.
        #
        # One token is a poor stand-in for that surface: with a window of
        # H3 + L1 the loops sit at opposite ends of the paratope, and
        # ranking by the centre admitted antigen residues out to 10.9 A
        # while leaving out ones at 6.3 A -- only 12 of 20 of the residues
        # kept were the nearest 20. The crop is meant to be the interface.
        valid = token_distance_mask.bool()
        distance_to_reference = torch.where(
            valid, token_distance, torch.inf).min(dim=0).values
        distance_to_reference_mask = valid.any(dim=0)
    # add noise to break tie
    noise_break_tie = torch.arange(0, distance_to_reference.shape[0]).float() * 1e-3

    # NB: `distance_to_reference_mask` is set above -- once from the single
    # reference row, and again from `valid.any(0)` when a paratope is named.
    # Re-deriving it here would silently undo the second, and the symptom is
    # remote: a task token unresolved relative to that one reference token
    # stops being forced, and the crop guarantee fails by one.
    distance_to_reference = torch.where(
        distance_to_reference_mask.bool(), distance_to_reference, torch.inf
    )

    # Guarantee the task window a place in the crop. Selection below is a
    # topk over distance, so a large negative distance cannot be outranked.
    # -1e6 and not -1 because noise_break_tie is arange(n) * 1e-3 and reaches
    # ~5 on a large assembly. Only RESOLVED task tokens: the unresolved ones
    # were just set to inf, and forcing those in would put unplaceable atoms
    # in the crop.
    if task_token_mask is not None:
        force = torch.as_tensor(np.asarray(task_token_mask), dtype=torch.bool)
        force = force & distance_to_reference_mask.bool()
        if bool(force.any()):
            # SUBTRACT the offset rather than assign it. Assigning a flat
            # -1e6 makes every forced token equal, so when the forced set is
            # larger than the budget `topk` falls back to index order and
            # keeps an arbitrary slice -- measured as 5 of 21 blanked loops
            # surviving a crop whose forced set was 439 against 256.
            # Subtracting keeps their relative distances, so forced tokens
            # still outrank everything else but the ones nearest the
            # reference -- the paratope -- win among themselves.
            distance_to_reference = torch.where(
                force, distance_to_reference - 1e6, distance_to_reference)

    # find k nearest tokens
    nearest_k = min(crop_size, tokens.shape[0])
    selected_token_indices = (
        torch.topk(distance_to_reference + noise_break_tie, nearest_k, largest=False)
        .indices.sort()
        .values
    )

    def drop_uncompleted_mol(selected_token_indices):
        selected_uid = ref_space_uid_token[selected_token_indices]
        mask = torch.ones_like(ref_space_uid_token, dtype=torch.bool)
        mask[selected_token_indices] = False
        unselected_uid = ref_space_uid_token[mask]

        # Find overlap elements
        overlap_uid = torch.Tensor(np.intersect1d(selected_uid, unselected_uid))

        # Remove overlap elements from elements_B
        remain_indices = selected_token_indices[
            ~torch.isin(selected_uid, overlap_uid)
        ].long()
        return remain_indices

    selected_token_indices = torch.flatten(selected_token_indices)
    if crop_complete_ligand_unstdRes is True:
        kept = drop_uncompleted_mol(selected_token_indices)
        if task_token_mask is not None:
            # `drop_uncompleted_mol` evicts a whole ref_space_uid group when
            # only part of it was selected. A residue tokenised per atom --
            # a modified one inside the Fv -- is such a group, so a token we
            # had promised to keep can be thrown out here, AFTER the topk
            # that protected it. Observed as "dropped 1 of 231 task tokens".
            #
            # Restore exactly those, and only up to the budget: an
            # incomplete molecule is a lesser problem than a design target
            # the loss is still asked to grade.
            forced = torch.as_tensor(np.asarray(task_token_mask), dtype=torch.bool)
            lost = forced.clone()
            lost[kept.long()] = False
            lost = lost & torch.isin(
                torch.arange(len(forced)), selected_token_indices.long())
            if bool(lost.any()):
                room = crop_size - int(kept.numel())
                recover = torch.nonzero(lost, as_tuple=True)[0][:max(room, 0)]
                kept = torch.cat([kept, recover]).sort().values
        selected_token_indices = kept
    assert (
        selected_token_indices.shape[0] <= crop_size
    ), f"Spatial cropping crop {selected_token_indices.shape[0]}, more than {crop_size} tokens!!"
    return selected_token_indices, reference_token_idx


def get_continues_crop_index(
    tokens: torch.Tensor,
    chain_id: torch.Tensor,
    ref_space_uid_token: torch.Tensor,
    atom_sums: torch.Tensor,
    crop_size: int,
    crop_complete_ligand_unstdRes: Optional[bool] = False,
    drop_last: Optional[bool] = False,
    remove_metal: Optional[bool] = False,
    task_token_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Crop sequences continuesly across chains. Reference: AF-multimer Algorithm 1.
    Args:
        tokens:    [all_token_length,], flatten tokens
        chain_id:  [all_token_length,], all tokens' chain ID within an assembly
        atom_sums: [all_token_length,] sum of atoms within one ref_space_uid
        ref_space_uid: [all_atom_length,] unique chain-residue id
        crop_size: total crop size of the whole assembly
        crop_complete_ligand_unstdRes: Whether to crop the complete ligand or unstandard residues.
                              If False, the ligand is usually fragmented during sequential cropping.
        drop_last: whether to ensure all ligands or unstandard residues to be cropped completely,
                    if not, we will ignore the completion of the last one to meet the crop_size quota.
        remove_metal: whether remove all metal/ions
        task_token_mask: [all_token_length,] bool, the tokens the training
            task is about. Two narrowings of Algorithm 1, not a new
            algorithm: chains holding task tokens are visited FIRST, and
            within such a chain the span start is drawn only from the range
            that covers the window. None reproduces the stock behaviour.
    Returns:
        selected_token_indices: torch.Tensor, shape=(crop_size, )
    """
    # get chain counts info
    unique_chain_id = torch.unique(chain_id)
    chain_lengths = torch.bincount(chain_id.long())
    chain_offset_list = torch.tensor(
        [torch.where(chain_id == chain_idx)[0][0] for chain_idx in unique_chain_id],
    )

    # identify the mol type
    (
        is_metal,
        uid_first_indices,
        uid_last_indices,
    ) = identify_mol_type(ref_space_uid_token, atom_sums, chain_id, chain_lengths)

    def _qualify_crop_size(cur_crop_size, crop_size_min, N_added):
        if cur_crop_size < crop_size_min:
            return False
        if cur_crop_size + N_added > crop_size:
            return False
        return True

    def _determine_start_end_point(start_idx, end_idx, crop_size_min, N_added):
        if start_idx == end_idx:
            return start_idx, end_idx

        # determine the start_idx
        left_start_point = right_start_point = start_idx
        # if this is not the first time this uid occurants, then it must be a middle point
        if uid_first_indices[start_idx] != start_idx:
            start_in_middle = True
            left_start_point = uid_first_indices[start_idx]
            right_start_point = uid_last_indices[start_idx] + 1
        else:
            start_in_middle = False

        # determine the end_idx
        left_end_point = right_end_point = end_idx
        # if this is not the last time this uid occurants, then it must be a middle point
        if end_idx > 0 and uid_last_indices[end_idx - 1] != end_idx - 1:
            end_in_middle = True
            left_end_point = uid_first_indices[end_idx - 1]
            right_end_point = uid_last_indices[end_idx - 1] + 1
        else:
            end_in_middle = False

        if start_in_middle is False and end_in_middle is False:
            return start_idx, end_idx
        elif start_in_middle is True and end_in_middle is True:
            # alwalys use left edge
            start_in_middle = False
            start_idx = left_start_point

        if start_in_middle is False and end_in_middle is True:
            # need to determine: use left end or right end
            left_crop_size = left_end_point - start_idx
            right_crop_size = right_end_point - start_idx
            is_left_ok = _qualify_crop_size(left_crop_size, crop_size_min, N_added)
            is_right_ok = _qualify_crop_size(right_crop_size, crop_size_min, N_added)
            if is_left_ok and is_right_ok:
                end_idx = (
                    left_end_point
                    if torch.randint(low=0, high=2, size=(1,),
                                      generator=generator).item() == 0
                    else right_end_point
                )
                return start_idx, end_idx
            elif is_left_ok:
                return start_idx, left_end_point
            elif is_right_ok:
                return start_idx, right_end_point
            elif drop_last is True:
                end_point = left_end_point
                while end_point - start_idx + N_added > crop_size:
                    if end_point > start_idx:
                        end_point = uid_first_indices[end_point - 1]
                    else:
                        break
                return start_idx, end_point
            else:
                cur_crop_size = min(end_idx - start_idx, crop_size - N_added)
                return start_idx, start_idx + cur_crop_size
        elif start_in_middle is True and end_in_middle is False:
            # need to determine: use left start or right start
            left_crop_size = end_idx - left_start_point
            right_crop_size = end_idx - right_start_point
            is_left_ok = _qualify_crop_size(left_crop_size, crop_size_min, N_added)
            is_right_ok = _qualify_crop_size(right_crop_size, crop_size_min, N_added)
            if is_left_ok and is_right_ok:
                start_idx = (
                    left_start_point
                    if torch.randint(low=0, high=2, size=(1,),
                                      generator=generator).item() == 0
                    else right_start_point
                )
                return start_idx, end_idx
            elif is_left_ok:
                return left_start_point, end_idx
            elif is_right_ok:
                return right_start_point, end_idx
            elif drop_last is True:
                return right_start_point, end_idx
            else:
                return start_idx, end_idx

    # shuffle the list of chains
    chain_shuffle_index = torch.randperm(len(unique_chain_id), generator=generator)

    # Visit the chains holding the task window first. crop_size_max shrinks
    # as N_added grows, so a chain visited last is allotted whatever is left
    # -- which is how a designed loop ends up with no room. Order within each
    # group stays the shuffled one, so this biases nothing else.
    task_mask_t = None
    spans: dict[int, tuple[int, int]] = {}
    if task_token_mask is not None:
        task_mask_t = torch.as_tensor(np.asarray(task_token_mask), dtype=torch.bool)
        if bool(task_mask_t.any()):
            for position, cid in enumerate(unique_chain_id):
                in_chain = task_mask_t & (chain_id == cid)
                if bool(in_chain.any()):
                    local = (torch.nonzero(in_chain, as_tuple=True)[0]
                             - chain_offset_list[position])
                    spans[position] = (int(local.min()), int(local.max()))
            task_chains = set(chain_id[task_mask_t].tolist())
            chain_shuffle_index = torch.cat([
                chain_shuffle_index[torch.tensor(
                    [unique_chain_id[i].item() in task_chains
                     for i in chain_shuffle_index], dtype=torch.bool)],
                chain_shuffle_index[torch.tensor(
                    [unique_chain_id[i].item() not in task_chains
                     for i in chain_shuffle_index], dtype=torch.bool)],
            ])

    # Budget still owed to task chains not yet visited. A Fab carries CDRs on
    # BOTH chains, so letting the first spend freely starves the second.
    reserved = sum(hi - lo + 1 for lo, hi in spans.values())

    # crop over chains iteratively
    selected_token_indices = []
    N_added = 0  # number of tokens already selected
    N_remaining = len(tokens)  # number of tokens in remaining chains
    if remove_metal is True:
        N_remaining -= sum(is_metal).item()
    for idx in chain_shuffle_index:
        if N_added >= crop_size:
            break

        # get chain type: whether it is metal/ions
        curr_is_metal = is_metal[chain_offset_list[idx]]
        # whether remove metal chain
        if remove_metal is True and curr_is_metal:
            # skip if it is metal/ions
            continue

        chain_length = chain_lengths[unique_chain_id[idx].int()]
        N_remaining -= chain_length

        # determine the crop size
        crop_size_min = min(chain_length, max(0, crop_size - (N_added + N_remaining)))
        crop_size_max = min(crop_size - N_added, chain_length)
        window = spans.get(int(idx))
        if spans:
            span_len = (window[1] - window[0] + 1) if window else 0
            reserved -= span_len            # this chain's own claim is now live
            crop_size_max = min(crop_size_max, max(0, crop_size - N_added - reserved))
            if span_len:
                # ... but never below what this chain's own window needs.
                crop_size_max = max(crop_size_max,
                                    min(span_len, chain_length, crop_size - N_added))
            crop_size_min = min(crop_size_min, crop_size_max)
        if crop_size_min > crop_size_max:
            print(f"error crop_size: {crop_size_min} > {crop_size_max}")

        chain_crop_size = torch.randint(
            low=crop_size_min,
            high=crop_size_max + 1,
            size=(1,),
            generator=generator,
        ).item()
        if window is not None:
            # Take at least the window, up to whatever budget is left. The
            # clamp is one-sided: a draw that was already large is untouched.
            chain_crop_size = max(chain_crop_size,
                                  min(window[1] - window[0] + 1, crop_size_max))

        # Narrow the uniform draw to the starts that cover the task window.
        low, high = 0, chain_length - chain_crop_size      # inclusive bounds
        if window is not None:
            lo, hi = window
            if chain_crop_size >= hi - lo + 1:
                # The span fits the window: start late enough to reach `lo`
                # and early enough to still cover `hi`.
                low = max(0, hi + 1 - chain_crop_size)
                high = min(lo, chain_length - chain_crop_size)
            else:
                # The span could not be grown to the window (the budget ran
                # out). Centre on it, so what survives is window rather than
                # framework.
                low, high = lo, hi + 1 - chain_crop_size
            low = max(0, low)
            high = max(0, min(high, chain_length - chain_crop_size))
            if low > high:
                low = high
        chain_crop_start = torch.randint(
            low=int(low),
            high=int(high) + 1,
            size=(1,),
            generator=generator,
        ).item()

        chain_offset = chain_offset_list[idx]
        start_token_index = chain_offset + chain_crop_start
        end_token_index = chain_offset + chain_crop_start + chain_crop_size
        if crop_complete_ligand_unstdRes is True:
            start_token_index, end_token_index = _determine_start_end_point(
                start_token_index, end_token_index, crop_size_min, N_added
            )
            assert (
                end_token_index >= start_token_index
            ), f"invalid crop indices!! {start_token_index}, {end_token_index}"
            chain_crop_size = end_token_index - start_token_index

        selected_token_indices.append(
            torch.arange(
                start_token_index,
                end_token_index,
            )
        )
        N_added += chain_crop_size
        if crop_complete_ligand_unstdRes is True and drop_last is True:
            if start_token_index < end_token_index:
                assert uid_first_indices[start_token_index] == start_token_index
                assert uid_last_indices[end_token_index - 1] == end_token_index - 1

    selected_token_indices = torch.concat(selected_token_indices).sort().values
    selected_token_indices = torch.flatten(selected_token_indices)
    if drop_last is True:
        assert (
            selected_token_indices.shape[0] <= crop_size
        ), f"Continuous cropping crop {selected_token_indices.shape[0]}, more than {crop_size} tokens!!"
    return selected_token_indices


class CropData(object):
    """
    Crop the data based on the given crop size and reference chain indices (asym_id).

    Args:
        crop_size (int): The size of the crop to be sampled.
        ref_chain_indices (list[int]): The "asym_id_int" of the reference chains.
        token_array (TokenArray): The token array.
        atom_array (AtomArray): The atom array.
        method_weights (list[float], optional): The weights corresponding to these three cropping methods:
                                      ["ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"]. Defaults to [0.2, 0.4, 0.4].
        contiguous_crop_complete_lig (bool, optional): Whether to crop the complete ligand in ContiguousCropping method. Defaults to False.
        spatial_crop_complete_lig (bool, optional): Whether to crop the complete ligand in SpatialCropping method. Defaults to False.
        drop_last (bool, optional): whether to ensure all ligands or unstandard residues to be cropped completely. Defaults to False.
        remove_metal (bool, optional): whether remove all metal/ions. Defaults to False.
        task_token_mask (np.ndarray, optional): [n_token] bool over
            `token_array`, marking the tokens the training task is about --
            for antibody design, the blanked CDR loops. When given, every
            token it selects is GUARANTEED to survive the crop and the
            spatial reference is drawn from inside it. Defaults to None,
            which reproduces the stock behaviour bit for bit.
    """

    def __init__(
        self,
        crop_size: int,
        ref_chain_indices: list[int],
        token_array: TokenArray,
        atom_array: AtomArray,
        method_weights: list[float] = [0.2, 0.4, 0.4],
        contiguous_crop_complete_lig: bool = False,
        spatial_crop_complete_lig: bool = False,
        drop_last: bool = False,
        remove_metal: bool = False,
        task_token_mask: Optional[np.ndarray] = None,
        centre_token_mask: Optional[np.ndarray] = None,
        spatial_only: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.crop_size = crop_size
        self.ref_chain_indices = ref_chain_indices
        if task_token_mask is not None:
            task_token_mask = np.asarray(task_token_mask, dtype=bool)
            if len(task_token_mask) != len(token_array):
                raise ValueError(
                    f"task_token_mask has {len(task_token_mask)} entries for "
                    f"{len(token_array)} tokens. It must be indexed like the "
                    "token array the cropper was handed -- after the blanker "
                    "dropped chains, not before.")
            if not task_token_mask.any():
                task_token_mask = None
        self.task_token_mask = task_token_mask
        if centre_token_mask is not None:
            centre_token_mask = np.asarray(centre_token_mask, dtype=bool)
            if len(centre_token_mask) != len(token_array):
                raise ValueError(
                    f"centre_token_mask has {len(centre_token_mask)} entries "
                    f"for {len(token_array)} tokens")
            if not centre_token_mask.any():
                centre_token_mask = None
        self.centre_token_mask = centre_token_mask
        self.spatial_only = bool(spatial_only)
        self.token_array = token_array
        self.atom_array = atom_array
        self.method_weights = method_weights
        self.cand_crop_methods = [
            "ContiguousCropping",
            "SpatialCropping",
            "SpatialInterfaceCropping",
        ]
        self.contiguous_crop_complete_lig = contiguous_crop_complete_lig
        self.spatial_crop_complete_lig = spatial_crop_complete_lig
        self.drop_last = drop_last
        self.remove_metal = remove_metal
        # Every random choice the crop makes comes from HERE, not from the
        # global `random`/`torch` state.
        #
        # Without a seed the crop a sample gets depends on how many samples
        # the worker happened to process before it: ten identical calls for
        # one row of 5kel gave [0, 0, 39, 39, 0, 0, 0, 0, 39, 39] design
        # tokens, while the blanker produced 39 every time. The BLANKING was
        # already reproducible -- it derives its own generator from
        # (seed, epoch, name, idx) -- so a run could replay which residues
        # were erased and not which ones survived. That makes an A/B
        # differing only in a model flag differ in its crops too, and it is
        # why `data_augmentation.ipynb` could show a different crop for the
        # same row on a re-run.
        #
        # `seed=None` keeps the global streams, so every existing caller and
        # every test that does not pass one is bit-identical to before.
        self.seed = seed
        self.generator = None
        self.rng = random
        if seed is not None:
            self.generator = torch.Generator().manual_seed(int(seed))
            self.rng = random.Random(int(seed))

    def random_crop_method(self) -> str:
        """
        Choose a random cropping method based on the given weights.

        With ``spatial_only`` a sample never gets ContiguousCropping. That method slices by
        SEQUENCE index: it banks the Fv, then hands whatever budget is left
        to chains in shuffled order, so the leftovers land on whichever chain
        the shuffle reached first rather than on the epitope. On 6B3M that
        produced disconnected fragments of another Fab from the far side of
        the trimer and, in 3 of 8 draws, no antigen at all -- while the real
        antigen sat 2.9 A from the loops. A sequence-contiguous crop cannot
        respect an interface, and an antibody-antigen sample is nothing but
        an interface. BoltzGen's antibody path is spatial-only for the same
        reason (`MultimerCropper` has no contiguous mode).

        Returns:
            str: The name of the randomly selected cropping method.
        """
        methods, weights = self.cand_crop_methods, self.method_weights
        if self.spatial_only:
            spatial = [(m, w) for m, w in zip(methods, weights)
                       if m != "ContiguousCropping"]
            if spatial and sum(w for _, w in spatial) > 0:
                methods = [m for m, _ in spatial]
                weights = [w for _, w in spatial]
        # The draw happens FIRST and unconditionally, so a subclass that
        # overrides the hook cannot change how much randomness a sample
        # consumes -- only which method it ends up with.
        return self.prefer_method(
            self.rng.choices(methods, k=1, weights=weights)[0])

    def prefer_method(self, method: str) -> str:
        """Hook: last word on the crop method. Identity for the base class.

        A subclass overrides it when the drawn method cannot serve the
        sample -- see `mol.design.cropper.DesignCropper`.
        """
        return method

    def refine_selection(self, selected: torch.Tensor, chain_id: torch.Tensor,
                         resolved: np.ndarray,
                         uid: Optional[np.ndarray] = None) -> torch.Tensor:
        """Hook: last word on which tokens the crop keeps. Identity here.

        Runs after the method has chosen and before the task-token
        guarantee is asserted, so a subclass that narrows the selection is
        held to the same promise as the method it is correcting.
        """
        return selected


    def get_token_dist_mat(self, token_indices_in_ref: np.ndarray) -> np.ndarray:
        """
        Get the distance matrix of the tokens in the reference chain.

        Args:
            token_indices_in_ref (list): The indices of the tokens in the reference chain.

        Returns:
            numpy.ndarray: The distance matrix of the tokens in the reference chain,
                           shape=(len(tokens_in_ref_chain), len(tokens)).
        """
        centre_atom_indices = self.token_array.get_annotation("centre_atom_index")
        centre_atom_coords = self.atom_array.coord[centre_atom_indices]

        partial_token_dist_matrix = cdist(
            centre_atom_coords[token_indices_in_ref],
            centre_atom_coords,
            "euclidean",
        )

        assert partial_token_dist_matrix.shape == (
            len(token_indices_in_ref),
            len(self.token_array),
        )
        return partial_token_dist_matrix

    def extract_info(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """
        Extract information from the token array and atom array.

        Returns:
            tuple: A tuple containing the following elements:
                - tokens (torch.Tensor): The token array.
                - chain_id (torch.Tensor): The chain IDs of the atoms.
                - token_dist_mask_1d (torch.Tensor): The distance mask of the tokens.
                - token_indices_in_ref (list[int]): The indices of the tokens in the reference chain.
                - is_ligand (torch.Tensor): Whether chain type is ligand.
        """
        tokens = self.token_array.get_values()
        chain_id = []
        token_dist_mask_1d = []
        token_indices_in_ref = []

        token_centre_atom_indices = self.token_array.get_annotation("centre_atom_index")
        centre_atoms = self.atom_array[token_centre_atom_indices]
        chain_id = centre_atoms.asym_id_int
        token_dist_mask_1d = centre_atoms.is_resolved
        token_indices_in_ref = np.where(
            np.isin(centre_atoms.asym_id_int, self.ref_chain_indices)
        )[0]
        is_ligand = centre_atoms.is_ligand

        tokens = torch.Tensor(tokens)
        chain_id = torch.Tensor(chain_id)
        token_dist_mask_1d = torch.Tensor(token_dist_mask_1d)
        is_ligand = torch.Tensor(is_ligand)
        return tokens, chain_id, token_dist_mask_1d, token_indices_in_ref, is_ligand

    def crop_by_indices(
        self,
        selected_token_indices: torch.Tensor,
    ) -> tuple[TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        """
        Crop the token array, atom array, msa features and template features based on the selected token indices.
        """
        return self.select_by_token_indices(
            token_array=self.token_array,
            atom_array=self.atom_array,
            selected_token_indices=selected_token_indices,
        )

    @staticmethod
    def select_by_token_indices(
        token_array: TokenArray,
        atom_array: AtomArray,
        selected_token_indices: torch.Tensor,
    ) -> tuple[TokenArray, AtomArray, dict[str, Any], dict[str, Any]]:
        """
        Crop the token array, atom array, msa features and template features based on the selected token indices.

        Args:
            token_array (TokenArray): the input token array
            atom_array (AtomArray): the input atom array
            selected_token_indices (torch.Tensor): The indices of the tokens to be cropped.

        Returns:
            cropped_token_array (TokenArray): The cropped token array.
            cropped_atom_array (AtomArray): The cropped atom array.
        """
        cropped_token_array = copy.deepcopy(token_array[selected_token_indices])

        cropped_atom_indices = []
        totol_atom_num = 0
        for idx, token in enumerate(cropped_token_array):
            cropped_atom_indices.extend(token.atom_indices)
            centre_idx_in_token_atoms = token.atom_indices.index(
                token.centre_atom_index
            )
            token_atom_num = len(token.atom_indices)
            token.atom_indices = list(
                range(totol_atom_num, totol_atom_num + token_atom_num)
            )
            token.centre_atom_index = token.atom_indices[centre_idx_in_token_atoms]
            totol_atom_num += token_atom_num

        cropped_atom_array = copy.deepcopy(atom_array[cropped_atom_indices])
        assert len(cropped_token_array) == selected_token_indices.shape[0]

        return (
            cropped_token_array,
            cropped_atom_array,
        )

    def get_crop_indices(self, crop_method: str = None) -> torch.Tensor:
        """
        Get selected indices based on the selected crop method.

        Args:
            crop_method (str): The cropping method to be used. Default is None.
        Returns:
            selected_indices : torch.Tensor, shape=(N_selected, )
        """
        (
            tokens,
            chain_id,
            token_dist_mask_1d,
            token_indices_in_ref,
            is_ligand,
        ) = self.extract_info()

        assert (
            crop_method in self.cand_crop_methods
        ), f"Unknown crop method: {crop_method}"

        # add token level ref_space_uid
        ref_space_uid_token = self.atom_array.ref_space_uid[
            self.token_array.get_annotation("centre_atom_index")
        ]

        atom_num_in_tokens = []
        for token in self.token_array:
            atom_num_in_tokens.append(len(token.atom_indices))

        uid_num_dict = defaultdict(int)
        for idx, uid in enumerate(ref_space_uid_token):
            uid_num_dict[uid] += atom_num_in_tokens[idx]
        atom_sums = torch.tensor(
            [uid_num_dict[uid] for idx, uid in enumerate(ref_space_uid_token)]
        )
        assert (atom_sums > 0).all().item(), "zero atoms"

        ref_space_uid_token = torch.Tensor(ref_space_uid_token)

        if crop_method == "ContiguousCropping":
            selected_token_indices = get_continues_crop_index(
                tokens=tokens,
                chain_id=chain_id,
                ref_space_uid_token=ref_space_uid_token,
                atom_sums=atom_sums,
                crop_size=self.crop_size,
                crop_complete_ligand_unstdRes=self.contiguous_crop_complete_lig,
                drop_last=self.drop_last,
                remove_metal=self.remove_metal,
                task_token_mask=self.task_token_mask,
                generator=self.generator,
            )
            reference_token_index = -1

        else:
            interface_crop = (
                True if crop_method == "SpatialInterfaceCropping" else False
            )
            # Only meaningful once the reference rows ARE the paratope; the
            # min-over-rows ranking in `get_spatial_crop_index` reads them
            # that way. If every CDR token is unresolved there is no paratope
            # to narrow to, and handing the mask on anyway would silently
            # re-rank against the row's whole reference chain instead.
            centre_token_mask = None
            if self.centre_token_mask is not None:
                # The row names a chain or an interface; for a design task
                # neither is where the crop belongs. Replace the reference
                # set with the paratope so the crop grows outward from the
                # loops and the antigen it admits is the part facing them.
                resolved_1d = np.asarray(token_dist_mask_1d).astype(bool)
                centre_ref = np.flatnonzero(self.centre_token_mask & resolved_1d)
                if len(centre_ref):
                    token_indices_in_ref = centre_ref
                    centre_token_mask = self.centre_token_mask
            token_distance = self.get_token_dist_mat(
                token_indices_in_ref=token_indices_in_ref
            )
            token_distance_mask = (
                token_dist_mask_1d[token_indices_in_ref][:, None]
                * token_dist_mask_1d[None, :]
            )
            selected_token_indices, reference_token_index = get_spatial_crop_index(
                tokens=tokens,
                chain_id=chain_id,
                token_distance=torch.Tensor(token_distance),
                token_distance_mask=torch.Tensor(token_distance_mask),
                reference_chain_id=self.ref_chain_indices,
                ref_space_uid_token=ref_space_uid_token,
                crop_size=self.crop_size,
                crop_complete_ligand_unstdRes=self.spatial_crop_complete_lig,
                interface_crop=interface_crop,
                task_token_mask=self.task_token_mask,
                token_indices_in_ref=token_indices_in_ref,
                centre_token_mask=centre_token_mask,
                # Only when a paratope was actually named. Gathering the
                # centre atom of every token is a full fancy-index of the
                # atom array per sample, and `get_spatial_crop_index`
                # ignores it unless `centre_token_mask` is set -- a stock
                # folding crop should not pay for it.
                centre_coords=(
                    self.atom_array.coord[
                        self.token_array.get_annotation("centre_atom_index")]
                    if centre_token_mask is not None else None),
                generator=self.generator,
            )
        # BEFORE the guarantee below, so a subclass that narrows the
        # selection is caught by the existing assertion rather than by the
        # model discovering it 2,000 steps later.
        selected_token_indices = self.refine_selection(
            selected_token_indices, chain_id,
            np.asarray(token_dist_mask_1d).astype(bool),
            np.asarray(ref_space_uid_token))

        # The guarantee, asserted rather than hoped for: a task token that
        # went in must come out. Silently losing them is the failure this
        # whole change exists to remove, and it reads as a model that will
        # not learn rather than as a bug.
        # Scoped to RESOLVED task tokens, which is exactly what the crop
        # promises: an unresolved token has coordinates of the origin and is
        # deliberately never forced in, so counting one as lost would fail a
        # promise nobody made. Seen with crop_to_fv off, where the untrimmed
        # constant domain brings unresolved residues into the keep set.
        if self.task_token_mask is not None:
            promised = self.task_token_mask & np.asarray(
                token_dist_mask_1d).astype(bool)
            n_task = int(promised.sum())
            if n_task and n_task <= self.crop_size:
                kept = np.zeros(len(promised), dtype=bool)
                kept[np.asarray(selected_token_indices, dtype=int)] = True
                lost = int((promised & ~kept).sum())
                if lost:
                    raise AssertionError(
                        f"{crop_method} dropped {lost} of {n_task} resolved "
                        f"task tokens that fit in a crop of {self.crop_size}")

        return (
            selected_token_indices,
            token_indices_in_ref[reference_token_index].item(),
        )
