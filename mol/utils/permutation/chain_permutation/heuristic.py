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
# Upstream file: protenix/utils/permutation/chain_permutation/heuristic.py

import random

import torch

from mol.metrics.rmsd import rmsd, self_aligned_rmsd
from mol.utils.logger import get_logger
from mol.utils.permutation.chain_permutation.utils import (
    apply_transform,
    get_optimal_transform,
    num_unique_matches,
)
from mol.utils.permutation.utils import Checker

logger = get_logger(__name__)

ExtraLabelKeys = [
    "pocket_mask",
    "interested_ligand_mask",
    "chain_1_mask",
    "chain_2_mask",
    "entity_mol_id",
    "mol_id",
    "mol_atom_index",
    "pae_rep_atom_mask",
]


def correct_symmetric_chains(
    pred_dict: dict,
    label_full_dict: dict,
    extra_label_keys: list[str] = ExtraLabelKeys,
    max_num_chains: int = 20,
    permute_label: bool = True,
    **kwargs,
):
    """Inputs

    Args:
        pred_dict (dict[str, torch.Tensor]): A dictionary containing:
            - coordinate: pred_dict["coordinate"]
                shape = [N_cropped_atom, 3] or [Batch, N_cropped_atom, 3].
            - other keys: entity_mol_id, mol_id, mol_atom_index, pae_rep_atom_mask, is_ligand.
                shape = [N_cropped_atom]
        label_full_dict (dict[str, torch.Tensor]): A dictionary containing
            - coordinate: label_full_dict["coordinate"] and label_full_dict["coordinate_mask"]
                shape = [N_atom, 3] and [N_atom] (for coordinate_mask)
            - other keys: entity_mol_id, mol_id, mol_atom_index, pae_rep_atom_mask.
                shape = [N_atom]
            - extra keys: keys specified by extra_feature_keys.
        extra_label_keys (list[str]):
            - Additional features in label_full_dict that should be returned along with the permuted coordinates.
        max_num_chains (int): if the number of chains is more than this number, than skip permutation to
            avoid expensive computations.
        permute_label (bool): if true, permute the groundtruth chains, otherwise premute the prediction chains

    Return:
        output_dict:
            If permute_label=True, this is a dictionary containing
            - coordinate
            - coordinate_mask
            - features specified by extra_label_keys.
            If permute_label=False, this is a dictionary containing
            - coordinate.

        log_dict: statistics.

        permute_pred_indices / permute_label_indices:
            If batch_mode, this is a list of LongTensor. Otherwise, this is a LongTensor.
            The LongTensor gives the indices to permute either prediction or label.
    """

    assert pred_dict["coordinate"].dim() in [2, 3]
    batch_mode = pred_dict["coordinate"].dim() > 2

    # A blanked chain is not interchangeable with its unblanked twin -- it
    # differs in restype, atom count, slot padding and the design mask
    # channel -- so it gets its own entity and can only match itself. That
    # then lets the symmetry test in `process_input` take the
    # no-permutation fast path for a pair that is no longer symmetric. See
    # `mol.design.permutation` for the measurements.
    #
    # HERE and not in `process_input`, which is where it used to live: the
    # answer depends only on `design_mask`, `mol_id` and `entity_mol_id`,
    # so it is the same for every diffusion sample, and `process_input`
    # runs once PER SAMPLE. Hoisting it costs nothing and saves ~15 host
    # syncs per sample. The per-sample dicts below are built with
    # `{**pred_dict, ...}`, so they inherit the replaced `entity_mol_id`.
    from mol.design.permutation import isolate_designed_chains

    isolate_designed_chains(pred_dict, label_full_dict)

    if not batch_mode:
        (
            best_match,
            permute_pred_indices,
            permute_label_indices,
            output_dict,
            log_dict,
        ) = _correct_symmetric_chains_for_one_sample(
            pred_dict,
            label_full_dict,
            max_num_chains,
            permute_label,
            extra_label_keys=extra_label_keys,
            **kwargs,
        )
        return output_dict, log_dict, permute_pred_indices, permute_label_indices
    else:
        assert not permute_label, "Only supports prediction permutations in batch mode."
        pred_coord = []
        log_dict = {}
        best_matches = []
        permute_pred_indices = []
        permute_label_indices = []
        # Loop over all samples to find best matches one by one
        for i, pred_coord_i in enumerate(pred_dict["coordinate"]):
            (
                best_match_i,
                permute_pred_indices_i,
                permute_label_indices_i,
                pred_dict_i,
                log_dict_i,
            ) = _correct_symmetric_chains_for_one_sample(
                {**pred_dict, "coordinate": pred_coord_i},
                label_full_dict,
                max_num_chains,
                permute_label=False,
                extra_label_keys=[],
                **kwargs,
            )

            best_matches.append(best_match_i)
            permute_pred_indices.append(permute_pred_indices_i)
            permute_label_indices.append(permute_label_indices_i)
            pred_coord.append(pred_dict_i["coordinate"])
            for key, value in log_dict_i.items():
                log_dict.setdefault(key, []).append(value)

        output_dict = {"coordinate": torch.stack(pred_coord, dim=0)}

        log_dict = {key: sum(value) / len(value) for key, value in log_dict.items()}
        log_dict["N_unique_perm"] = num_unique_matches(best_matches)

        return output_dict, log_dict, permute_pred_indices, permute_label_indices


def _correct_symmetric_chains_for_one_sample(
    pred_dict: dict,
    label_full_dict: dict,
    max_num_chains: int = 20,
    permute_label: bool = False,
    extra_label_keys: list[str] = [],
    **kwargs,
):
    """
    Correct symmetric chains for a single sample by permuting either the predicted or the ground truth coordinates.
    """

    if not permute_label:
        """
        Permutation will act on the predicted coordinate.
        In this case, predicted structures and true structure need to have
        the same number of atoms.
        """
        assert pred_dict["coordinate"].size(-2) == label_full_dict["coordinate"].size(
            -2
        )

    with torch.no_grad():
        # Do not compute gradient while optimizing the permutation
        (
            best_match,
            permute_pred_indices,
            permute_label_indices,
            log_dict,
        ) = MultiChainPermutation(**kwargs)(
            pred_dict=pred_dict,
            label_full_dict=label_full_dict,
            max_num_chains=max_num_chains,
        )

    if permute_label:
        # Permute groundtruth coord and coord mask with indices, along the first dimension.
        indices = permute_label_indices.tolist()
        output_dict = {
            "coordinate": label_full_dict["coordinate"][indices, :],
            "coordinate_mask": label_full_dict["coordinate_mask"][indices],
        }
        # Permute extra label features, along the last dimension.
        output_dict.update(
            {
                k: label_full_dict[k][..., indices]
                for k in extra_label_keys
                if k in label_full_dict
            }
        )

    else:
        # Permute the predicted coord with permuted_indices
        indices = permute_pred_indices.tolist()
        output_dict = {
            "coordinate": pred_dict["coordinate"][indices, :],
        }

    return (
        best_match,
        permute_pred_indices,
        permute_label_indices,
        output_dict,
        log_dict,
    )


def _occurrence_rank(x: torch.Tensor) -> torch.Tensor:
    """How many earlier entries of `x` hold this same value.

    `[7, 3, 7, 7]` -> `[0, 0, 1, 2]`. Used to make a repeated
    `mol_atom_index` addressable: the codebook's parked slots inherit the
    index of the backbone atom they duplicate, so the value alone no longer
    identifies an atom.
    """
    if x.numel() == 0:
        return x.clone()
    order = torch.argsort(x, stable=True)
    ordered = x[order]
    positions = torch.arange(len(x), device=x.device)
    is_first = torch.ones(len(x), dtype=torch.bool, device=x.device)
    is_first[1:] = ordered[1:] != ordered[:-1]
    # Index at which each value's run begins, carried forward along the run.
    run_start = torch.cummax(torch.where(is_first, positions,
                                         torch.zeros_like(positions)), 0)[0]
    rank = torch.empty_like(positions)
    rank[order] = positions - run_start
    return rank


def _occurrence_span(*tensors: torch.Tensor) -> int:
    """One more than the highest occurrence rank across `tensors`.

    The radix for :func:`_match_key`. Any value strictly greater than every
    rank on BOTH sides of a match encodes `(value, rank)` injectively and in
    the same order, so a span taken once over the whole complex gives
    bit-identical results to one taken per chain pair -- which is what lets
    the keys be cached. See :func:`_match_key`.

    Empty tensors contribute nothing rather than raising, so a chain the
    crop left with no atoms does not take down the span for the rest.
    """
    highest = 0
    for x in tensors:
        if x.numel():
            highest = max(highest, int(_occurrence_rank(x).max()))
    return highest + 1


def _match_key(x: torch.Tensor, n_rank: int) -> torch.Tensor:
    """Pack `(value, occurrence rank)` into one sortable integer.

    With `0 <= rank < n_rank`, `v * n_rank + rank` is strictly monotonic in
    the pair `(v, rank)` and injective -- so sorting by the key sorts
    lexicographically, and two keys are equal exactly when both components
    are. Both facts are what `_select_atoms_by_mol_atom_index` relies on,
    and both hold for ANY `n_rank` above the highest rank present, which is
    why the radix can be hoisted out of the per-chain-pair loop.
    """
    return x * n_rank + _occurrence_rank(x)


class MultiChainPermutation(object):
    """Anchor-based heuristic method.
    Find the best match that maps predicted chains to chains in the true complex.
    Here the predicted chains could be cropped, which could be fewer and shorter than
    those in the true complex.
    """

    def __init__(
        self, use_center_rmsd, find_gt_anchor_first, accept_it_as_it_is, *args, **kwargs
    ):
        self.use_center_rmsd = use_center_rmsd
        self.find_gt_anchor_first = find_gt_anchor_first
        self.accept_it_as_it_is = accept_it_as_it_is

        # Sort keys for `_select_atoms_by_mol_atom_index`, cached per chain.
        # That function is called O(chains^2) times per sample -- once per
        # (pred chain, candidate gt chain) pair in
        # `match_pred_asym_to_gt_asym`, again in `calculate_rmsd`, again in
        # `build_permuted_indice` -- and recomputed the same two occurrence
        # ranks and the same argsort on every one of them. The keys depend
        # only on `mol_atom_index`, which is fixed for the whole call, so
        # they are built once per chain and reused. Measured 10x faster per
        # call at 1,200 atoms, before counting the two host syncs per call
        # that `_occurrence_span` now also avoids.
        self._n_rank = None
        self._label_sorted_cache = {}
        self._pred_key_cache = {}

    @staticmethod
    def dict_of_interested_keys(
        input_dict: dict,
        keys: list = [
            "mol_id",
            "entity_mol_id",
            "mol_atom_index",
            "pae_rep_atom_mask",
            "coordinate",
            "coordinate_mask",
            "is_ligand",
        ],
    ):
        """
        Extract a subset of keys from the input dictionary from the list `keys`.
        """

        return {k: input_dict[k] for k in keys if k in input_dict}

    def process_input(
        self,
        pred_dict: dict[str, torch.Tensor],
        label_full_dict: dict[str, torch.Tensor],
        max_num_chains: int = 20,
    ):
        """Process the input dicts

        Args:
            pred_dict (dict[str, torch.Tensor]): A dictionary containing
                entity_mol_id, mol_id, mol_atom_index, pae_rep_atom_mask, coordinate, is_ligand.
                All Tensors have shape = [N_cropped_atom]
            label_full_dict (dict[str, torch.Tensor]): A dictionary containing
                entity_mol_id, mol_id, mol_atom_index, pae_rep_atom_mask, coordinate, coordinate_mask.
                All Tensors have shape = [N_atom]
            max_num_chains (int): if the number of chains is more than this number, than skip permutation to
                avoid expensive computations.
            permute_label (bool): if true, permute the groundtruth chains, otherwise premute the prediction chains
        """

        log_dict = {}

        for key in ["entity_mol_id", "mol_id", "mol_atom_index"]:
            pred_dict[key] = pred_dict[key].long()
            label_full_dict[key] = label_full_dict[key].long()

        # NOTE: `isolate_designed_chains` used to run here. It depends only
        # on `design_mask`, `mol_id` and `entity_mol_id` -- never on
        # coordinates -- so in batch mode it produced the identical answer
        # once per diffusion sample, at ~15 host syncs a time. It now runs
        # once in `correct_symmetric_chains`, above the sample loop, and the
        # per-sample dicts inherit the result. Anything calling this class
        # directly must isolate first; see that call site for why.

        # The radix for the match keys, taken ONCE over the whole complex.
        # Every per-chain `mol_atom_index` is a subset of one of these two
        # arrays, so a value's occurrence count within a chain can only be
        # lower -- this is an upper bound for every pair, and `_match_key`
        # gives the same answer for any upper bound. Computed here, above
        # the early returns, because `build_permuted_indice` is reached on
        # those paths too.
        self._n_rank = _occurrence_span(
            pred_dict["mol_atom_index"], label_full_dict["mol_atom_index"]
        )
        self._label_sorted_cache = {}
        self._pred_key_cache = {}

        # get original unpermuted match
        pred_mol_id = set(torch.unique(pred_dict["mol_id"]).tolist())
        label_mol_id = set(torch.unique(label_full_dict["mol_id"]).tolist())
        if pred_mol_id.intersection(label_mol_id) != pred_mol_id:
            # if the mol_id in predicted structure is not a subset of label structure,
            # assert they contain the same number of atoms.
            assert pred_dict["coordinate"].size(-2) == label_full_dict[
                "coordinate"
            ].size(-2)
            self.unpermuted_match = self.check_pattern_and_create_mapping(
                pred_dict["mol_id"], label_full_dict["mol_id"]
            )
        else:
            self.unpermuted_match = {
                i: i for i in torch.unique(pred_dict["mol_id"]).tolist()
            }

        if len(torch.unique(label_full_dict["entity_mol_id"])) == len(
            torch.unique(label_full_dict["mol_id"])
        ):
            # No permutation is needed
            has_sym_chain = False
            return self.unpermuted_match, has_sym_chain
        else:
            has_sym_chain = True

        n_label_chain = len(torch.unique(label_full_dict["mol_id"]))
        if n_label_chain > 20:
            logger.warning(f"The label_full_dict contains {n_label_chain} asym chains.")

        if max_num_chains > 0 and n_label_chain > max_num_chains:
            logger.warning(
                f"The label_full_dict contains {n_label_chain} asym chains (max_num_chains: {max_num_chains}). Will skip chain permutation and keep the original chain assignment."
            )
            return self.unpermuted_match, has_sym_chain

        # parse features to token-level
        self.label_token_dict, self.label_asym_dict = self._parse_atom_feature_dict(
            self.dict_of_interested_keys(label_full_dict),
            rep_atom_mask=label_full_dict["pae_rep_atom_mask"],
        )
        self.pred_token_dict, self.pred_asym_dict = self._parse_atom_feature_dict(
            self.dict_of_interested_keys(pred_dict),
            rep_atom_mask=pred_dict["pae_rep_atom_mask"],
        )

        # get mapping between entity_id and asym_id
        self.label_token_dict.update(
            self._get_entity_asym_mapping(
                self.label_token_dict["entity_mol_id"], self.label_token_dict["mol_id"]
            )
        )
        self.pred_token_dict.update(
            self._get_entity_asym_mapping(
                self.pred_token_dict["entity_mol_id"], self.pred_token_dict["mol_id"]
            )
        )
        return None, has_sym_chain

    @staticmethod
    def check_pattern_and_create_mapping(mol_id1: torch.Tensor, mol_id2: torch.Tensor):
        """
        Check if the patterns between two mol_id tensors match and create a mapping between them.

        Args:
            mol_id1 (torch.Tensor): A tensor of mol IDs from the first set.
            mol_id2 (torch.Tensor): A tensor of mol IDs from the second set.

        Returns:
            dict: A dictionary mapping mol IDs from mol_id1 to mol_id2.
        """
        if mol_id1.shape != mol_id2.shape:
            raise ValueError("mol_id1 and mol_id2 must have the same shape")

        pattern_mapping = {}
        for id1, id2 in zip(mol_id1.tolist(), mol_id2.tolist()):
            if id1 in pattern_mapping:
                if pattern_mapping[id1] != id2:
                    raise ValueError(
                        f"Inconsistent pattern: {id1} mapped to different values in mol_id2"
                    )
            else:
                if id2 in pattern_mapping.values():
                    raise ValueError(
                        f"Value {id2} in mol_id2 already mapped to another value"
                    )
                pattern_mapping[id1] = id2

        return pattern_mapping

    def _parse_atom_feature_dict(
        self, atom_features: dict, rep_atom_mask: torch.Tensor
    ):
        """
        Parse the atom feature dictionary and convert it to token features and per-asym token features.

        Args:
            atom_features (dict): A dictionary containing atom features.
            rep_atom_mask (torch.Tensor): The rep atom mask.

        Returns:
            tuple: A tuple containing:
                - token_dict (dict): A dictionary containing the token features corresponding to the rep atoms.
                - asym_token_dict (dict): A dictionary where keys are asym IDs and values are dictionaries of features corresponding to each asym ID.
        """

        # Atom features --> Token features
        token_dict = self._convert_to_token_dict(
            atom_dict=atom_features,
            rep_atom_mask=rep_atom_mask.bool(),
        )

        # Token features --> per asym token features
        asym_token_dict = self._convert_to_per_asym_feature_dict(
            asym_id=token_dict["mol_id"],
            feature_dict={
                "coordinate": token_dict.get("coordinate"),
                "coordinate_mask": token_dict.get("coordinate_mask", None),
                "mol_atom_index": token_dict.get("mol_atom_index"),
            },
        )

        return token_dict, asym_token_dict

    @staticmethod
    def _convert_to_token_dict(
        atom_dict: dict[str, torch.Tensor], rep_atom_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Convert the atom feature dictionary to a token feature dictionary based on the rep atom mask.

        Args:
            atom_dict (dict[str, torch.Tensor]): A dictionary containing atom features.
            rep_atom_mask (torch.Tensor): The rep atom mask.

        Returns:
            dict[str, torch.Tensor]: A dictionary containing the token features corresponding to the rep atoms.
        """

        rep_atom_mask = rep_atom_mask.bool()
        return {k: v[rep_atom_mask] for k, v in atom_dict.items() if v is not None}

    @staticmethod
    def _convert_to_per_asym_feature_dict(asym_id: torch.Tensor, feature_dict: dict):
        """
        Convert the feature dictionary to a dictionary where keys are asym IDs and values are dictionaries of features corresponding to each asym ID.

        Args:
            asym_id (torch.Tensor): A tensor of asym IDs.
            feature_dict (dict): A dictionary containing features for all atoms.

        Returns:
            dict: A dictionary where keys are asym IDs and values are dictionaries of features corresponding to each asym.
        """
        out = {}

        for aid in torch.unique(asym_id):
            mask = asym_id == aid
            out[aid.item()] = {
                k: v[mask] for k, v in feature_dict.items() if v is not None
            }
        return out

    @staticmethod
    def _get_entity_asym_mapping(
        entity_id: torch.Tensor, asym_id: torch.Tensor
    ) -> tuple[dict]:
        """
        Generate mappings between entity IDs and asym IDs.

        Args:
            entity_id (torch.Tensor): A tensor of entity IDs.
            asym_id (torch.Tensor): A tensor of asym IDs.

        Returns:
            tuple[dict]: A tuple containing two dictionaries:
                - entity_to_asym: A dictionary mapping entity IDs to their corresponding asym IDs.
                - asym_to_entity: A dictionary mapping asym IDs to their corresponding entity IDs.
        """

        entity_to_asym = {}
        asym_to_entity = {}
        for ein in torch.unique(entity_id):
            ein = ein.item()
            asyms = torch.unique(asym_id[entity_id == ein])
            entity_to_asym[ein] = asyms
            asym_to_entity.update({a.item(): ein for a in asyms})

        return {"entity_to_asym": entity_to_asym, "asym_to_entity": asym_to_entity}

    def find_anchor_asym_chain_in_predictions(self) -> tuple[int]:
        """
        Find anchor chains in the prediction.

        Ref: AlphaFold3 SI Chapter 4.2. -> AlphaFold Multimer Chapter 7.3.1
        In the alignment phase, we pick a pair of anchor asyms to align,
        one in the ground truth and one in the prediction.
        The ground truth anchor asym a_gt is chosen to be the least ambiguous possible,
        for example in an A3B2 complex an arbitrary B asym is chosen.
        In the event of a tie e.g. A2B2 stoichiometry, the longest asym is chosen,
        with the hope that in general the longer asyms are likely to have higher confident predictions.
        The prediction anchor asym is chosen from the set {a^pred_m} of all prediction asyms
        with the same sequence as the ground truth anchor asym.

        Return:
            anchor_pred_asym_id (int): selected asym chain.
        """

        # Do not consider asym with fewer than 4 tokens in Prediction
        asym_to_asym_length = {
            asym_id: len(asym_dict["coordinate"])
            for asym_id, asym_dict in self.pred_asym_dict.items()
        }
        valid_asyms = [asym_id for asym_id, l in asym_to_asym_length.items() if l >= 4]

        # Do not consider entities with fewer than 4 resolved tokens in GT
        valid_entities = []
        for ent, asyms in self.label_token_dict["entity_to_asym"].items():
            if any(
                self.label_asym_dict[asym.item()]["coordinate_mask"].sum().item() >= 4
                for asym in asyms
            ):
                valid_entities.append(ent)

        # `.get(ent, [])` and not `[ent]`: the entities come from the LABEL
        # (`label_full_dict`, the whole deposited structure) while the asyms
        # come from the PREDICTION (the cropped sample), so the two key sets
        # are not the same. A crop that leaves no room for a chain drops its
        # entity from the prediction entirely, and indexing raised
        # `KeyError: 0` -- caught upstream by the broad `except Exception` in
        # `chain_permutation/__init__.py`, which logs it and falls back to
        # the UNPERMUTED label. So the symptom was not a crash but a silent
        # loss of the correction, on exactly the symmetric multimers that
        # need it. Seen in xid 529, where the design window was 346 tokens
        # of a 384 crop and whole entities were cropped away.
        #
        # Skipping is the right semantics rather than a patch: an entity
        # with no chain in the prediction has nothing to permute.
        valid_entity_asym = [
            (ent, asym.item())
            for ent in valid_entities
            for asym in self.pred_token_dict["entity_to_asym"].get(ent, [])
            if asym.item() in valid_asyms
        ]

        candidate_entities = set(ent for ent, _ in valid_entity_asym)

        # Find polymer chains in the prediction
        pred_polymer_entity_id = []
        for ent_id in candidate_entities:
            mask = self.pred_token_dict["entity_mol_id"] == ent_id
            is_ligand = self.pred_token_dict["is_ligand"][mask]
            if (
                torch.sum(is_ligand) <= is_ligand.shape[0] / 2
                and is_ligand.shape[0]
                >= 12  # do not prioritize asym with too few tokens
            ):
                pred_polymer_entity_id.append(ent_id)

        # Prioritize polymer
        if len(pred_polymer_entity_id) > 0:
            candidate_entities = pred_polymer_entity_id

        # Choose entities with fewest asyms in GT
        entity_to_asym_count = {
            k: len(self.label_token_dict["entity_to_asym"][k])
            for k in candidate_entities
        }
        min_asym_count = min(list(entity_to_asym_count.values()))
        candidate_entities = [
            ent
            for ent, count in entity_to_asym_count.items()
            if count == min_asym_count
        ]

        # Choose longest asyms in Prediction
        candidate_asyms = [
            asym_id for ent, asym_id in valid_entity_asym if ent in candidate_entities
        ]
        max_asym_length = max(
            asym_to_asym_length[asym_id] for asym_id in candidate_asyms
        )
        candidate_asyms = [
            asym_id
            for asym_id in candidate_asyms
            if asym_to_asym_length[asym_id] == max_asym_length
        ]

        # If multiple asym chains remain, return a random one.
        anchor_pred_asym_id = random.choice(candidate_asyms)

        return anchor_pred_asym_id

    @staticmethod
    def _select_atoms_by_mol_atom_index(
        input_dict: dict,
        mol_atom_index: torch.Tensor,
        n_rank: int = None,
        src_sorted: tuple = None,
        qry_key: torch.Tensor = None,
    ):
        """
        Align `input_dict`'s atoms to `mol_atom_index`, POSITION BY POSITION.

        `n_rank`, `src_sorted` and `qry_key` are the cached halves of the
        match-key construction below; all three default to being computed
        here, which is what the two-argument form does and what every test
        calls. `MultiChainPermutation._select_label_asym` supplies them from
        a per-chain cache -- see that method for why they can be hoisted.

        The caller compares a predicted chain against each candidate
        ground-truth chain of the same entity, and then indexes BOTH with
        one mask::

            gt_center   = label_asym_dict["aligned_coordinate"][mask].mean(0)
            pred_center = pred_asym_dict["coordinate"][mask].mean(0)

        so the returned dict must be the same length as `mol_atom_index`
        and in its order. This used to be a set-membership select::

            mask = torch.isin(input_dict["mol_atom_index"], mol_atom_index)

        which is neither. It happens to be both when the two chains hold
        exactly the same atoms -- which is true when you compare a chain
        against ITSELF, and false in general when you compare it against
        the OTHER copy of a symmetric entity, because the two copies rarely
        have the same residues resolved.

        Measured on a saved failure from xid 375 (an 8-structure overfit
        run), comparing predicted chain 15 against the two ground-truth
        copies of its entity::

            pred chain 15 (640 atoms) vs GT chain 15 (1169) -> selects 640
            pred chain 15 (640 atoms) vs GT chain 17 (1084) -> selects 555
            pred chain  0 (183 atoms) vs GT chain  2 (  36) -> selects   0

        The second and third raised `RuntimeError: The size of tensor a
        (66) must match the size of tensor b (151)` out of the assert
        below, `chain_permutation.run` swallowed it, and the caller did
        `label_dict.update({})` -- a silent no-op. The diffusion loss was
        then computed against an UNPERMUTED label, which for a symmetric
        complex can train the model away from a correct answer. It fired on
        roughly a third of xid 375's steps and on 5 of 5 saved dumps, every
        one of which had an entity on two chains.

        Atoms that the ground-truth chain does not have are returned at an
        arbitrary position and marked absent in `coordinate_mask`, so they
        drop out of the centre-of-mass comparison instead of shifting it.
        A chain with no overlap at all comes back fully masked, which the
        caller already treats as "unresolved" and skips.
        """
        source = input_dict["mol_atom_index"]
        if source.numel() == 0:
            # An empty candidate chain. Gathering from it is an IndexError
            # even at position 0, so answer directly: nothing is found, and
            # the caller's `if not mask.any()` treats it as unresolved.
            found = torch.zeros_like(mol_atom_index, dtype=torch.bool)
            out_dict = {k: v[:0] for k, v in input_dict.items()}
            out_dict["mol_atom_index"] = mol_atom_index
            out_dict["coordinate_mask"] = torch.zeros_like(
                mol_atom_index, dtype=torch.float)
            out_dict["_found"] = found
            return out_dict
        # `mol_atom_index` is NOT unique under the geometric codebook: a
        # designed residue's parked slots duplicate its own N or O, and
        # `apply_gather` copies the source row's annotations wholesale, so
        # the duplicates carry the source atom's index too. Measured on
        # xid 399, dump T_20261208_221200: 177 of 3412 atoms repeat a
        # `(mol_id, mol_atom_index)` pair -- exactly the 177 parked slots.
        #
        # Plain `searchsorted` answers with the FIRST occurrence, so all k
        # copies collect the same source row, `build_permuted_indice`'s
        # result stops being a bijection, and its assert fires. That
        # exception is swallowed by `chain_permutation.run`, which falls
        # back to the UNPERMUTED label for the whole crop -- the same
        # silent failure mode the xid 375 rewrite above was written for.
        #
        # So match on (index, occurrence rank) instead: the n-th copy of a
        # value pairs with the n-th copy on the other side. That is the
        # right pairing because `gather_indices` emits a residue's slots in
        # one deterministic order, and prediction and label are gathered
        # from the same array. With no duplicates every rank is 0 and this
        # reduces to the previous behaviour exactly.
        #
        # The radix and the two keys are hoisted out of the caller's
        # chain-pair loop when it supplies them; recomputed here otherwise.
        # `_occurrence_span` explains why any sufficiently large radix gives
        # the same answer, which is what makes the cache sound.
        if n_rank is None:
            n_rank = _occurrence_span(source, mol_atom_index)
        if src_sorted is None:
            src_key = _match_key(source, n_rank)
            order = torch.argsort(src_key)
            src_sorted = (order, src_key[order])
        if qry_key is None:
            qry_key = _match_key(mol_atom_index, n_rank)

        order, ordered = src_sorted
        position = torch.searchsorted(ordered, qry_key)
        position = position.clamp(max=len(ordered) - 1)
        gather = order[position]
        found = ordered[position] == qry_key

        out_dict = {k: v[gather] for k, v in input_dict.items()}
        # `build_permuted_indice` calls this with only `mol_atom_index` and
        # `indices`, so the mask is not always there to fold `found` into.
        # It is returned separately for callers that need it.
        if "coordinate_mask" in out_dict:
            mask = out_dict["coordinate_mask"]
            out_dict["coordinate_mask"] = mask * found.to(mask.dtype)
        out_dict["_found"] = found
        # Holds by construction wherever the atom exists; the point of the
        # rewrite is that it no longer has to hold everywhere.
        assert (out_dict["mol_atom_index"][found] == mol_atom_index[found]).all()
        return out_dict

    def _label_sorted(self, gt_asym_id: int) -> tuple:
        """`(order, sorted key)` for a ground-truth chain, built once."""
        cached = self._label_sorted_cache.get(gt_asym_id)
        if cached is None:
            key = _match_key(
                self.label_asym_dict[gt_asym_id]["mol_atom_index"], self._n_rank
            )
            order = torch.argsort(key)
            cached = (order, key[order])
            self._label_sorted_cache[gt_asym_id] = cached
        return cached

    def _pred_key(self, pred_asym_id: int) -> torch.Tensor:
        """Match key for a predicted chain, built once."""
        cached = self._pred_key_cache.get(pred_asym_id)
        if cached is None:
            cached = _match_key(
                self.pred_asym_dict[pred_asym_id]["mol_atom_index"], self._n_rank
            )
            self._pred_key_cache[pred_asym_id] = cached
        return cached

    def _select_label_asym(self, gt_asym_id: int, pred_asym_id: int) -> dict:
        """Ground-truth chain `gt_asym_id` aligned to predicted chain's atoms.

        The cached form of `_select_atoms_by_mol_atom_index`, and the one
        every call inside the matching loops should use. Only the KEYS are
        cached, never the result: `compute_best_match_heuristic` writes a
        fresh `aligned_coordinate` into every label chain on each anchor
        iteration, so the gathered values change while `mol_atom_index` --
        and therefore the key -- does not.
        """
        return self._select_atoms_by_mol_atom_index(
            self.label_asym_dict[gt_asym_id],
            self.pred_asym_dict[pred_asym_id]["mol_atom_index"],
            n_rank=self._n_rank,
            src_sorted=self._label_sorted(gt_asym_id),
            qry_key=self._pred_key(pred_asym_id),
        )

    def compute_best_match_heuristic(self):
        """
        Compute the best chain permutation between prediction and groundtruth.


        Returns:
            dict[int, int]: A dictionary mapping pred chain IDs to those of the groundtruth.
        """

        # Find anchor asym chain in predictions
        anchor_pred_asym_id = self.find_anchor_asym_chain_in_predictions()
        anchor_entity_id = self.pred_token_dict["asym_to_entity"][anchor_pred_asym_id]

        if self.find_gt_anchor_first:
            # Randomly sample a groundtruth asym chain using this entity id
            anchor_gt_asym_id = self.label_token_dict["entity_to_asym"][
                anchor_entity_id
            ].tolist()
            anchor_gt_asym_id = random.choice(anchor_gt_asym_id)

            # The candidate anchors to be matched are from prediction
            candidate_anchors = self.pred_token_dict["entity_to_asym"][anchor_entity_id]
        else:

            # The candidate anchors to be matched are from groundtruth
            candidate_anchors = self.label_token_dict["entity_to_asym"][
                anchor_entity_id
            ]

        # Find best match
        best_rmsd = torch.inf
        best_match = None

        for anchor_k in candidate_anchors:
            anchor_k = anchor_k.item()

            if self.find_gt_anchor_first:
                gt_anchor, pred_anchor = anchor_gt_asym_id, anchor_k
            else:
                gt_anchor, pred_anchor = anchor_k, anchor_pred_asym_id

            # Find atoms in GT chain to match atoms in predicted chain (which could be cropped)
            gt_anchor_dict = self._select_label_asym(gt_anchor, pred_anchor)

            # Align GT Anchor to Pred Anchor
            mask = gt_anchor_dict["coordinate_mask"].bool()  # use GT coordinate_mask
            if not mask.any():
                continue
            rot, trans = get_optimal_transform(
                gt_anchor_dict["coordinate"][mask],
                self.pred_asym_dict[pred_anchor]["coordinate"][mask],
            )

            # Transform all GT coordinates according to the aligment results
            aligned_coordinate = apply_transform(
                self.label_token_dict["coordinate"], rot, trans
            )
            for asym_id in self.label_asym_dict:
                self.label_asym_dict[asym_id][
                    "aligned_coordinate"
                ] = aligned_coordinate[self.label_token_dict["mol_id"] == asym_id]

            # Greedily matches all remaining chains
            matched_asym = {pred_anchor: gt_anchor}
            to_be_matched = [k for k in self.pred_asym_dict if k != pred_anchor]
            candidate_gt_asym_id = [k for k in self.label_asym_dict if k != gt_anchor]

            # Sort the remaining chains by their length, so that longer chain chooses its match first.
            to_be_matched = sorted(
                to_be_matched,
                key=lambda k: -self.pred_asym_dict[k]["coordinate"].size(-2),
            )

            while len(to_be_matched) > 0:
                cur_pred_asym_id = to_be_matched.pop(0)
                cur_entity_id = self.pred_token_dict["asym_to_entity"][cur_pred_asym_id]
                cur_gt_asym_ids = self.label_token_dict["entity_to_asym"][
                    cur_entity_id
                ].tolist()
                matched_gt_asym_id, _ = self.match_pred_asym_to_gt_asym(
                    cur_pred_asym_id,
                    [asym for asym in cur_gt_asym_ids if asym in candidate_gt_asym_id],
                )
                matched_asym[cur_pred_asym_id] = matched_gt_asym_id
                candidate_gt_asym_id.remove(matched_gt_asym_id)

            assert len(matched_asym) == len(self.pred_asym_dict)

            # Calculate RMSD
            total_rmsd = self.calculate_rmsd(matched_asym)

            if total_rmsd < best_rmsd:
                best_rmsd = total_rmsd
                best_match = matched_asym

        assert best_match is not None

        return best_match

    def calculate_rmsd(self, asym_match: dict):
        """
        Calculate the RMSD given a match.
        """

        return sum(self._calculate_rmsd(a, b) for a, b in asym_match.items()) / len(
            asym_match
        )

    def _calculate_rmsd(self, pred_asym_id: int, gt_asym_id: int):
        """
        Calculate the RMSD between the predicted and ground truth chains, either using the average of the representative atoms or all of them.

        Args:
            pred_asym_id (int): The ID of the predicted asymmetric chain.
            gt_asym_id (int): The ID of the ground truth asymmetric chain.

        Returns:
            float: The calculated RMSD.
        """

        pred_asym_dict = self.pred_asym_dict[pred_asym_id]
        label_asym_dict = self._select_label_asym(gt_asym_id, pred_asym_id)
        mask = label_asym_dict["coordinate_mask"].bool()
        if not mask.any():
            return 0.0
        elif self.use_center_rmsd:
            return rmsd(
                pred_asym_dict["coordinate"][mask].mean(dim=-2, keepdim=True),
                label_asym_dict["aligned_coordinate"][mask].mean(dim=-2, keepdim=True),
            ).item()
        else:
            return rmsd(
                pred_asym_dict["coordinate"][mask],
                label_asym_dict["aligned_coordinate"][mask],
            ).item()

    def match_pred_asym_to_gt_asym(self, pred_asym_id: int, gt_asym_ids: list):
        """
        Match a predicted  chain to the groundtruth chain based on the average of the representative atoms.

        Args:
            pred_asym_id (int): The ID of the predicted asymmetric chain.
            gt_asym_ids (list[int]): A list or tensor of ground truth asymmetric chain IDs.

        Returns:
            tuple: A tuple containing:
                - best_gt_asym_id (int): The ID of the best matched ground truth asymmetric chain.
                - best_error (float): The distance error between the centers of mass of the best matched chains.
        """

        pred_asym_dict = self.pred_asym_dict[pred_asym_id]

        best_error = torch.inf
        best_gt_asym_id = None
        unresolved_gt_asym_id = []
        for gt_asym_id in gt_asym_ids:
            if isinstance(gt_asym_id, torch.Tensor):
                gt_asym_id = gt_asym_id.item()

            # Select cropped atoms by comparing to mol_atom_index in prediction
            label_asym_dict = self._select_label_asym(gt_asym_id, pred_asym_id)
            mask = label_asym_dict["coordinate_mask"].bool()

            if not mask.any():
                # Skip unresolved ones
                unresolved_gt_asym_id.append(gt_asym_id)
                continue

            gt_center = label_asym_dict["aligned_coordinate"][mask].mean(dim=0)
            pred_center = pred_asym_dict["coordinate"][mask].mean(dim=0)

            delta = torch.linalg.vector_norm(gt_center - pred_center)

            if delta < best_error:
                best_error = delta
                best_gt_asym_id = gt_asym_id

        if best_gt_asym_id is None:
            # If only unresolved ones remains, return the first one
            assert len(unresolved_gt_asym_id) > 0
            best_gt_asym_id, best_error = gt_asym_ids[0], 0

        return best_gt_asym_id, best_error

    @staticmethod
    def build_permuted_indice(
        pred_dict: dict,
        label_full_dict: dict,
        best_match: dict[int, int],
        n_rank: int = None,
    ):
        """
        Build permutation indices from the pred-gt chain mapping.
        Args:
            pred_dict (dict): A dictionary containing the predicted coordinates.
            label_full_dict (dict): A dictionary containing the true coordinates and their masks.
            best_match (dict[int, int]): {pred_mol_id: gt_mol_id} best match between pred asym chains and gt asym chains
            n_rank (int, optional): match-key radix from `_occurrence_span`,
                taken once over the whole complex. Passing it keeps the two
                host syncs it would otherwise cost PER CHAIN out of the loop
                below. None recomputes per chain, which is what a direct
                caller outside `__call__` gets.

        Returns:
            indices (torch.Tensor): Permutation indices.
        """

        # Get the number of predicted (cropped) atoms
        N_pred_atom = pred_dict["mol_id"].size(0)
        N_label_atom = label_full_dict["mol_id"].size(0)
        indices = pred_dict["mol_id"].new_zeros(size=(N_pred_atom,))
        full_indices = torch.arange(N_label_atom, device=indices.device)

        for pred_asym_id, gt_asym_id in best_match.items():
            # Create a mask for the predicted asym_id
            mask = pred_dict["mol_id"] == pred_asym_id
            mol_atom_index = pred_dict["mol_atom_index"][mask]

            # Creat a mask for the matched gt asym_id
            gt_mask = label_full_dict["mol_id"] == gt_asym_id
            # Extract indices according to 'mol_atom_index'
            gt_asym_dict = MultiChainPermutation._select_atoms_by_mol_atom_index(
                {
                    "mol_atom_index": label_full_dict["mol_atom_index"][gt_mask],
                    "indices": full_indices[gt_mask],
                },
                mol_atom_index,
                n_rank=n_rank,
            )
            # An atom of the predicted chain with no counterpart in the
            # MATCHED ground-truth chain has no permuted target: the two
            # copies of a symmetric entity rarely have the same residues
            # resolved. `indices` must stay a bijection -- it is consumed by
            # `torch.argsort` below -- so there is nowhere to put such an
            # atom, and the clamped position it would otherwise receive is
            # some OTHER atom's label. Writing that would silently train
            # against a wrong target, which is worse than not permuting at
            # all, so refuse explicitly.
            #
            # `chain_permutation.run` catches this and falls back to the
            # unpermuted label, exactly as it did before -- the difference
            # is that the reason is now legible instead of surfacing as
            # "The size of tensor a (66) must match the size of tensor b
            # (151)" from an assert three frames down.
            #
            # Measured over the 8 saved failures from xid 373/375: 170 of
            # 24,700 atoms (0.69%) across 41 chain mappings.
            if not bool(gt_asym_dict["_found"].all()):
                missing = int((~gt_asym_dict["_found"]).sum())
                raise ValueError(
                    f"chain permutation {pred_asym_id} -> {gt_asym_id}: "
                    f"{missing} of {int(mask.sum())} predicted atoms have no "
                    f"counterpart in the matched ground-truth chain, so the "
                    f"permutation is not a bijection. Falling back to the "
                    f"unpermuted label.")
            indices[mask] = gt_asym_dict["indices"].clone()

        assert len(torch.unique(indices)) == len(indices)
        return indices

    @staticmethod
    def aligned_rmsd(
        pred_dict: dict,
        label_full_dict: dict,
        indices: torch.Tensor,
        reduce: bool = True,
        eps: float = 1e-8,
    ):
        """
        Calculate the global aligned RMSD between predicted and true coordinates.

        Args:
            pred_dict (dict): A dictionary containing the predicted coordinates.
            label_full_dict (dict): A dictionary containing the true coordinates and their masks.
            indices (torch.Tensor): Indices to select from the true coordinates.
            reduce (bool): If True, reduce the RMSD over the batch dimension.
            eps (float): A small value to avoid division by zero.

        Returns:
            float: The aligned RMSD value.
        """

        with torch.amp.autocast("cuda", enabled=False):
            aligned_rmsd, _, _, _ = self_aligned_rmsd(
                pred_pose=pred_dict["coordinate"].to(torch.float32),
                true_pose=label_full_dict["coordinate"][indices, :].to(torch.float32),
                atom_mask=label_full_dict["coordinate_mask"][indices],
                allowing_reflection=False,
                reduce=reduce,
                eps=eps,
            )
        return aligned_rmsd.item()

    def __call__(
        self,
        pred_dict: dict[str, torch.Tensor],
        label_full_dict: dict[str, torch.Tensor],
        max_num_chains: int = 20,
    ):
        """
        Call function for the class

        Args:
            pred_dict (dict): A dictionary containing the predicted coordinates.
            label_full_dict (dict): A dictionary containing the groundtruth and its attributes.
            max_num_chains (int): Maximum number of chains allowed.

        Returns:
            tuple: A tuple containing:
                - best_match (dict[int, int]): The best match between predicted and groundtruth chains.
                - permute_pred_indices (torch.Tensor or None): Indices to permute the predicted coordinates.
                - permuted_indices (torch.Tensor): Indices to permute the groundtruth coordinates.
                - log_dict (dict): A dictionary detailing the permutation information.
        """
        match, has_sym_chain = self.process_input(
            pred_dict, label_full_dict, max_num_chains
        )

        if match is not None:
            """
            Either the structure does not contain symmetric chains, or
            there are too many chains so that the algorithm gives up.
            """
            indices = self.build_permuted_indice(
                pred_dict, label_full_dict, match, n_rank=self._n_rank
            )
            pred_indices = torch.argsort(indices)
            return match, pred_indices, indices, {"has_sym_chain": False}

        # Core step: get best mol_id match

        best_match = self.compute_best_match_heuristic()

        permuted_indices = self.build_permuted_indice(
            pred_dict, label_full_dict, best_match, n_rank=self._n_rank
        )

        log_dict = {
            "has_sym_chain": True,
            "is_permuted": num_unique_matches([best_match, self.unpermuted_match]) > 1,
            "algo:no_permute": num_unique_matches([best_match, self.unpermuted_match])
            == 1,
        }

        if log_dict["algo:no_permute"]:
            # No permutation, return now
            pred_indices = torch.argsort(permuted_indices)
            return best_match, pred_indices, permuted_indices, log_dict

        # Compare rmsd before/after permutation
        unpermuted_indices = self.build_permuted_indice(
            pred_dict, label_full_dict, self.unpermuted_match, n_rank=self._n_rank
        )

        permuted_rmsd = self.aligned_rmsd(pred_dict, label_full_dict, permuted_indices)
        unpermuted_rmsd = self.aligned_rmsd(
            pred_dict, label_full_dict, unpermuted_indices
        )
        improved_rmsd = unpermuted_rmsd - permuted_rmsd
        if improved_rmsd >= 1e-12:
            # Case with better permutation
            log_dict.update(
                {
                    "algo:equivalent_permute": False,
                    "algo:worse_permute": False,
                    "algo:better_permute": True,
                    "algo:better_rmsd": improved_rmsd,
                }
            )
        elif improved_rmsd < 0:
            # Case with worse permutation
            log_dict.update(
                {
                    "algo:equivalent_permute": False,
                    "algo:worse_permute": True,
                    "algo:better_permute": False,
                    "algo:worse_rmsd": -improved_rmsd,
                }
            )
        elif not log_dict["algo:no_permute"]:
            # Case with equivalent permutation
            log_dict.update(
                {
                    "algo:equivalent_permute": True,
                    "algo:worse_permute": False,
                    "algo:better_permute": False,
                }
            )
        else:
            # No permutation
            log_dict["debug:zero_rmsd"] = improved_rmsd

        # Revert worse/equivalent permute to original chain assignment
        if (not self.accept_it_as_it_is) and (
            log_dict["algo:equivalent_permute"] or log_dict["algo:worse_permute"]
        ):
            # Revert to original chain assignment
            best_match = self.unpermuted_match
            permuted_indices = unpermuted_indices
            log_dict["is_permuted"] = False

        if pred_dict["coordinate"].size(-2) == label_full_dict["coordinate"].size(-2):
            Checker.is_permutation(permuted_indices)  # indices to permute/crop label
            permute_pred_indices = torch.argsort(
                permuted_indices
            )  # Indices to permute pred
        else:
            # Hard to `define` permute_pred_indices in this case
            permute_pred_indices = None

        return best_match, permute_pred_indices, permuted_indices, log_dict
