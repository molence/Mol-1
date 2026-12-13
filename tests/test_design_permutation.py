"""A blanked chain must not be permuted onto its unblanked twin.

The property under test is an ASSIGNMENT, not a number: after
`isolate_designed_chains`, a chain carrying a design task shares its entity
with nothing, so the greedy matcher in `MultiChainPermutation` has exactly
one candidate for it -- itself. Everything else about chain permutation is
left alone, and several tests below exist only to pin that down.
"""

from __future__ import annotations

import torch

from mol.design.permutation import designed_chain_ids, isolate_designed_chains

N_TOKEN = 12
ATOMS_PER_TOKEN = 4
N_ATOM = N_TOKEN * ATOMS_PER_TOKEN


def _homodimer(designed_tokens=(1, 2)):
    """Two copies of one entity: tokens 0-5 are chain 0, 6-11 are chain 1.

    Both chains carry `entity_mol_id == 7`, which is what makes them
    permutable, and `designed_tokens` are blanked on chain 0.
    """
    atom_to_token = torch.arange(N_TOKEN).repeat_interleave(ATOMS_PER_TOKEN)
    mol_id = torch.zeros(N_ATOM, dtype=torch.long)
    mol_id[atom_to_token >= 6] = 1
    entity = torch.full((N_ATOM,), 7, dtype=torch.long)
    design_mask = torch.zeros(N_TOKEN, dtype=torch.bool)
    design_mask[list(designed_tokens)] = True
    pred = {
        "mol_id": mol_id.clone(),
        "entity_mol_id": entity.clone(),
        "atom_to_token_idx": atom_to_token,
        "design_mask": design_mask,
    }
    label = {"mol_id": mol_id.clone(), "entity_mol_id": entity.clone()}
    return pred, label


class TestWhichChainsAreDesigned:
    def test_it_finds_the_blanked_chain(self):
        pred, _ = _homodimer()
        assert designed_chain_ids(pred).tolist() == [0]

    def test_a_design_on_both_chains_finds_both(self):
        pred, _ = _homodimer(designed_tokens=(1, 2, 8))
        assert designed_chain_ids(pred).tolist() == [0, 1]

    def test_no_design_mask_is_not_a_design_run(self):
        pred, _ = _homodimer()
        del pred["design_mask"]
        assert designed_chain_ids(pred) is None

    def test_a_design_run_that_blanked_nothing_is_empty_not_none(self):
        # The distinction matters: None means "folding run", empty means
        # "design run, nothing blanked in this crop". Both are no-ops here,
        # but only one of them would be a bug if it changed.
        pred, _ = _homodimer()
        pred["design_mask"] = torch.zeros(N_TOKEN, dtype=torch.bool)
        ids = designed_chain_ids(pred)
        assert ids is not None and ids.numel() == 0


class TestIsolation:
    def test_the_designed_chain_gets_its_own_entity(self):
        pred, label = _homodimer()
        assert isolate_designed_chains(pred, label) == 1
        on_pred = pred["mol_id"] == 0
        assert len(torch.unique(pred["entity_mol_id"][on_pred])) == 1
        assert not bool(
            torch.isin(pred["entity_mol_id"][on_pred],
                       pred["entity_mol_id"][~on_pred]).any())

    def test_both_sides_agree_on_the_new_id(self):
        # The pin only works if prediction and label name the new entity
        # identically -- otherwise the matcher sees a pred chain whose
        # entity has no ground-truth member at all.
        pred, label = _homodimer()
        isolate_designed_chains(pred, label)
        new_pred = torch.unique(pred["entity_mol_id"][pred["mol_id"] == 0])
        new_label = torch.unique(label["entity_mol_id"][label["mol_id"] == 0])
        assert new_pred.tolist() == new_label.tolist()

    def test_the_untouched_twin_keeps_its_entity(self):
        pred, label = _homodimer()
        isolate_designed_chains(pred, label)
        assert torch.unique(pred["entity_mol_id"][pred["mol_id"] == 1]).tolist() == [7]
        assert torch.unique(label["entity_mol_id"][label["mol_id"] == 1]).tolist() == [7]

    def test_the_new_id_collides_with_nothing(self):
        pred, label = _homodimer()
        isolate_designed_chains(pred, label)
        new = int(torch.unique(pred["entity_mol_id"][pred["mol_id"] == 0])[0])
        assert new > 7

    def test_two_designed_chains_get_two_different_ids(self):
        pred, label = _homodimer(designed_tokens=(1, 8))
        assert isolate_designed_chains(pred, label) == 2
        a = torch.unique(pred["entity_mol_id"][pred["mol_id"] == 0])
        b = torch.unique(pred["entity_mol_id"][pred["mol_id"] == 1])
        assert a.tolist() != b.tolist()

    def test_the_symmetry_TEST_now_reports_no_symmetry(self):
        # `process_input` decides there is nothing to permute when the
        # entity count equals the chain count. That is the mechanism by
        # which this fix removes the failure, so it is asserted directly
        # rather than inferred.
        pred, label = _homodimer()
        before = (len(torch.unique(label["entity_mol_id"]))
                  == len(torch.unique(label["mol_id"])))
        isolate_designed_chains(pred, label)
        after = (len(torch.unique(label["entity_mol_id"]))
                 == len(torch.unique(label["mol_id"])))
        assert not before and after


class TestItLeavesEverythingElseAlone:
    def test_a_folding_run_is_untouched(self):
        pred, label = _homodimer()
        del pred["design_mask"]
        before = pred["entity_mol_id"].clone()
        assert isolate_designed_chains(pred, label) == 0
        assert torch.equal(pred["entity_mol_id"], before)

    def test_a_crop_that_blanked_nothing_is_untouched(self):
        pred, label = _homodimer()
        pred["design_mask"] = torch.zeros(N_TOKEN, dtype=torch.bool)
        before = label["entity_mol_id"].clone()
        assert isolate_designed_chains(pred, label) == 0
        assert torch.equal(label["entity_mol_id"], before)

    def test_mismatched_chain_numbering_is_skipped(self):
        # `process_input` tolerates the two dicts disagreeing about chain
        # ids and rebuilds the mapping itself. Under that branch an id is
        # not a shared key, so relabelling by id could isolate two
        # DIFFERENT chains. Refusing leaves the old behaviour.
        pred, label = _homodimer()
        label["mol_id"] = label["mol_id"] + 10
        assert isolate_designed_chains(pred, label) == 0

    def test_a_designed_chain_absent_from_the_label_is_skipped(self):
        pred, label = _homodimer()
        keep = label["mol_id"] != 0
        label["mol_id"] = label["mol_id"][keep]
        label["entity_mol_id"] = label["entity_mol_id"][keep]
        # Chain 0 is not in the label at all, so there is nothing to pin to
        # and the subset guard refuses before anything is written.
        before = label["entity_mol_id"].clone()
        isolate_designed_chains(pred, label)
        assert torch.equal(label["entity_mol_id"], before)

    def test_the_input_feature_tensors_are_not_written_through(self):
        # `pred_dict` shares tensors with `input_feature_dict`, and
        # `process_input`'s `.long()` is a no-op when the dtype already
        # matches -- so an in-place write would leak a fabricated entity id
        # into the rest of the training step.
        pred, label = _homodimer()
        shared = pred["entity_mol_id"]
        snapshot = shared.clone()
        isolate_designed_chains(pred, label)
        assert torch.equal(shared, snapshot)
        assert pred["entity_mol_id"] is not shared


class TestTheMatcherCanOnlyPickItself:
    """The point of the whole change, asserted on the matcher's own inputs.

    `compute_best_match_heuristic` builds its candidate list from
    `entity_to_asym[entity_of(chain)]`, so a singleton entity leaves it one
    choice. This reproduces that lookup rather than running the full
    heuristic, which needs coordinates and a label structure.
    """

    @staticmethod
    def _entity_to_asym(d):
        out = {}
        for chain in torch.unique(d["mol_id"]).tolist():
            ent = int(torch.unique(d["entity_mol_id"][d["mol_id"] == chain])[0])
            out.setdefault(ent, []).append(int(chain))
        return out

    def test_before_the_fix_the_twin_is_a_candidate(self):
        pred, _ = _homodimer()
        table = self._entity_to_asym(pred)
        assert sorted(table[7]) == [0, 1]

    def test_after_the_fix_the_only_candidate_is_itself(self):
        pred, label = _homodimer()
        isolate_designed_chains(pred, label)
        table = self._entity_to_asym(pred)
        ent = int(torch.unique(pred["entity_mol_id"][pred["mol_id"] == 0])[0])
        assert table[ent] == [0]

    def test_an_undesigned_entity_with_two_copies_still_permutes(self):
        # Three chains: 0 and 1 are one entity (0 is designed), 2 and 3 are
        # another and must keep their symmetry.
        atom_to_token = torch.arange(N_TOKEN).repeat_interleave(ATOMS_PER_TOKEN)
        mol_id = torch.zeros(N_ATOM, dtype=torch.long)
        mol_id[atom_to_token >= 3] = 1
        mol_id[atom_to_token >= 6] = 2
        mol_id[atom_to_token >= 9] = 3
        entity = torch.where(mol_id <= 1, 7, 8)
        design_mask = torch.zeros(N_TOKEN, dtype=torch.bool)
        design_mask[1] = True
        pred = {"mol_id": mol_id.clone(), "entity_mol_id": entity.clone(),
                "atom_to_token_idx": atom_to_token, "design_mask": design_mask}
        label = {"mol_id": mol_id.clone(), "entity_mol_id": entity.clone()}
        assert isolate_designed_chains(pred, label) == 1
        table = self._entity_to_asym(pred)
        assert sorted(table[8]) == [2, 3]
        assert table[7] == [1]
