"""The codebook's parked slots must not be scored as structure.

Two properties carry the change: excluding an atom from a PAIR loss has to
exclude every pair it appears in (not just its row), and the exclusion must
be inert whenever the flag is off or the sample is not designing.
"""

from __future__ import annotations

import torch

from mol.design.fake_atoms import drop_fake_pairs, real_atom_mask
from mol.model.loss import ExperimentallyResolvedLoss

N_ATOM = 8


def _feat(fake_idx=(2, 5)):
    fake = torch.zeros(N_ATOM, dtype=torch.bool)
    for i in fake_idx:
        fake[i] = True
    return {"fake_atom_mask": fake}


class TestRealAtomMask:
    def test_it_marks_the_parked_slots(self):
        m = real_atom_mask(_feat(), enabled=True)
        assert m.tolist() == [True, True, False, True, True, False, True, True]

    def test_the_flag_off_is_a_no_op(self):
        assert real_atom_mask(_feat(), enabled=False) is None

    def test_a_folding_sample_has_no_mask(self):
        # `fake_atom_mask` is absent entirely on non-designing samples --
        # verified against the real pipeline, where reading it raised
        # KeyError at design_rate 0.3.
        assert real_atom_mask({}, enabled=True) is None

    def test_a_crop_that_blanked_nothing_is_a_no_op(self):
        # None rather than an all-True mask: callers treat None as "no
        # restriction", and an all-True mask would cost a pointless
        # N_atom x N_atom multiply on every folding step.
        assert real_atom_mask(_feat(fake_idx=()), enabled=True) is None

    def test_a_shape_mismatch_refuses_rather_than_masks_the_wrong_atoms(self):
        ref = torch.zeros(1, N_ATOM + 3)
        assert real_atom_mask(_feat(), enabled=True, reference=ref) is None

    def test_a_matching_shape_is_accepted(self):
        ref = torch.zeros(1, N_ATOM)
        assert real_atom_mask(_feat(), enabled=True, reference=ref) is not None


class TestDropFakePairs:
    def test_none_leaves_the_mask_untouched(self):
        pair = torch.ones(N_ATOM, N_ATOM)
        assert drop_fake_pairs(pair, None) is pair

    def test_both_the_row_AND_the_column_go(self):
        # The mutation this catches: masking only rows leaves a parked slot
        # acting as a NEIGHBOUR for every other atom, which is most of its
        # contribution to lDDT.
        pair = torch.ones(N_ATOM, N_ATOM)
        out = drop_fake_pairs(pair, real_atom_mask(_feat(), enabled=True))
        assert out[2].sum() == 0 and out[5].sum() == 0
        assert out[:, 2].sum() == 0 and out[:, 5].sum() == 0
        assert out[0, 1] == 1

    def test_no_surviving_pair_touches_a_parked_slot(self):
        real = real_atom_mask(_feat(), enabled=True)
        out = drop_fake_pairs(torch.ones(N_ATOM, N_ATOM), real)
        fake = ~real
        involves = (fake[:, None] | fake[None, :]) & out.bool()
        assert int(involves.sum()) == 0

    def test_the_kept_pairs_are_exactly_the_real_ones(self):
        real = real_atom_mask(_feat(), enabled=True)
        out = drop_fake_pairs(torch.ones(N_ATOM, N_ATOM), real)
        assert int(out.sum()) == (N_ATOM - 2) ** 2

    def test_dtype_survives(self):
        b = drop_fake_pairs(torch.ones(N_ATOM, N_ATOM, dtype=torch.bool),
                            real_atom_mask(_feat(), enabled=True))
        assert b.dtype == torch.bool
        f = drop_fake_pairs(torch.ones(N_ATOM, N_ATOM),
                            real_atom_mask(_feat(), enabled=True))
        assert f.dtype == torch.float32

    def test_batch_dimensions_broadcast(self):
        pair = torch.ones(3, N_ATOM, N_ATOM)
        out = drop_fake_pairs(pair, real_atom_mask(_feat(), enabled=True))
        assert out.shape == (3, N_ATOM, N_ATOM)
        assert out[:, 2, :].sum() == 0

    def test_a_mismatched_mask_is_refused(self):
        pair = torch.ones(N_ATOM, N_ATOM)
        bad = torch.ones(N_ATOM + 2, dtype=torch.bool)
        assert torch.equal(drop_fake_pairs(pair, bad), pair)


class TestZeroDistancePairsActuallyDisappear:
    """The concrete defect: a slot sits ON its host, so the pair is at true
    distance 0, inside every inclusion radius, and rewards the model for a
    number it can copy. Measured at a median of 397 such pairs per crop."""

    def _coords_with_parked_slots(self):
        xyz = torch.randn(N_ATOM, 3) * 5.0
        xyz[2] = xyz[1]   # slot 2 parked on atom 1
        xyz[5] = xyz[4]   # slot 5 parked on atom 4
        return xyz

    def test_before_the_fix_the_degenerate_pairs_are_scored(self):
        xyz = self._coords_with_parked_slots()
        d = torch.cdist(xyz, xyz)
        mask = (d < 15.0)
        mask.fill_diagonal_(False)
        zero = (d < 1e-6) & mask
        assert int(zero.sum()) == 4  # (1,2) (2,1) (4,5) (5,4)

    def test_after_the_fix_they_are_gone(self):
        xyz = self._coords_with_parked_slots()
        d = torch.cdist(xyz, xyz)
        mask = (d < 15.0)
        mask.fill_diagonal_(False)
        mask = drop_fake_pairs(mask, real_atom_mask(_feat(), enabled=True))
        assert int(((d < 1e-6) & mask.bool()).sum()) == 0


class TestResolvedHeadIgnoresThem:
    """`ExperimentallyResolvedLoss` already took `atom_mask`; the call site
    never passed it. A parked slot's target is forced to "observed" by the
    `coordinate_mask` it inherits from its host."""

    def _setup(self):
        torch.manual_seed(0)
        logits = torch.zeros(1, N_ATOM, 2)
        coordinate_mask = torch.ones(N_ATOM)
        return ExperimentallyResolvedLoss(), logits, coordinate_mask

    def test_a_wrong_answer_on_a_parked_slot_still_costs_without_the_mask(self):
        loss_fn, logits, cm = self._setup()
        base = loss_fn(logits=logits, coordinate_mask=cm)
        logits[0, 2, 0] = 20.0  # confidently wrong on a parked slot
        assert not torch.isclose(loss_fn(logits=logits, coordinate_mask=cm), base)

    def test_with_the_mask_it_costs_nothing(self):
        loss_fn, logits, cm = self._setup()
        atom_mask = real_atom_mask(_feat(), enabled=True).float()
        base = loss_fn(logits=logits, coordinate_mask=cm, atom_mask=atom_mask)
        logits[0, 2, 0] = 20.0
        after = loss_fn(logits=logits, coordinate_mask=cm, atom_mask=atom_mask)
        assert torch.isclose(after, base)

    def test_a_real_atom_still_counts(self):
        loss_fn, logits, cm = self._setup()
        atom_mask = real_atom_mask(_feat(), enabled=True).float()
        base = loss_fn(logits=logits, coordinate_mask=cm, atom_mask=atom_mask)
        logits[0, 3, 0] = 20.0  # a real atom
        after = loss_fn(logits=logits, coordinate_mask=cm, atom_mask=atom_mask)
        assert not torch.isclose(after, base)

    def test_the_loss_is_a_mean_over_kept_atoms_not_all_atoms(self):
        # Normalising by N_atom instead of sum(atom_mask) would shrink the
        # loss by the fake fraction rather than removing those atoms.
        loss_fn, logits, cm = self._setup()
        logits[0, :, 1] = 3.0
        full = loss_fn(logits=logits, coordinate_mask=cm)
        masked = loss_fn(logits=logits, coordinate_mask=cm,
                         atom_mask=real_atom_mask(_feat(), enabled=True).float())
        assert torch.isclose(full, masked, atol=1e-6)
