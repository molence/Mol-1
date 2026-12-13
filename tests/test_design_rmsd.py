"""Designed-region RMSD: the Stage 1a criterion, measured in the framework's frame.

The property these tests exist to protect is the ALIGNMENT SET. RMSD on a
diffusion sample is meaningless without a superposition, and fitting that
superposition on the designed atoms themselves would let a badly placed
loop hide its own error by dragging the scaffold after it. Several tests
below are therefore about where the fit was made, not about the number.
"""

from __future__ import annotations

import torch

from mol.design.readout import (
    DESIGN_PREFIX,
    design_rmsd,
    maybe_design_rmsd,
)

N_TOKEN = 12
ATOMS_PER_TOKEN = 4
N_ATOM = N_TOKEN * ATOMS_PER_TOKEN
DESIGNED_TOKENS = (3, 4, 5)


def _fixture(seed: int = 0):
    """A small system: 12 tokens of 4 atoms, 3 of them designed."""
    g = torch.Generator().manual_seed(seed)
    true = torch.randn(N_ATOM, 3, generator=g) * 10.0
    atom_to_token_idx = torch.arange(N_TOKEN).repeat_interleave(ATOMS_PER_TOKEN)
    design_mask = torch.zeros(N_TOKEN, dtype=torch.bool)
    design_mask[list(DESIGNED_TOKENS)] = True
    coordinate_mask = torch.ones(N_ATOM, dtype=torch.bool)
    # One representative atom per token -- atom 1 of each, standing in for CA.
    rep = torch.zeros(N_ATOM, dtype=torch.bool)
    rep[1::ATOMS_PER_TOKEN] = True
    return true, atom_to_token_idx, design_mask, coordinate_mask, rep


def _call(pred, true, atom_to_token_idx, design_mask, coordinate_mask, rep=None):
    return design_rmsd(
        pred_coords=pred,
        true_coords=true,
        coordinate_mask=coordinate_mask,
        atom_to_token_idx=atom_to_token_idx,
        design_mask=design_mask,
        rep_atom_mask=rep,
    )


def _rotation(angle: float = 0.7) -> torch.Tensor:
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class TestPerfectPrediction:
    def test_exact_copy_scores_zero(self):
        true, a2t, dm, cm, rep = _fixture()
        out = _call(true.clone(), true, a2t, dm, cm, rep)
        for key in ("rmsd_designed", "rmsd_context", "rmsd_designed_ca"):
            assert out[f"{DESIGN_PREFIX}{key}"] < 1e-3, key

    def test_a_rigid_transform_of_the_whole_system_still_scores_zero(self):
        # THE point of aligning at all. A diffusion sample arrives in an
        # arbitrary frame; if this test fails the metric is reporting the
        # sampler's random pose rather than the model's accuracy.
        true, a2t, dm, cm, rep = _fixture()
        pred = true @ _rotation().T + torch.tensor([30.0, -12.0, 7.0])
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2
        assert out[f"{DESIGN_PREFIX}rmsd_context"] < 1e-2


class TestItMeasuresTheDesignedAtoms:
    def test_a_known_displacement_is_reported_verbatim(self):
        true, a2t, dm, cm, rep = _fixture()
        pred = true.clone()
        designed_atoms = dm[a2t]
        pred[designed_atoms] += torch.tensor([3.0, 0.0, 0.0])
        out = _call(pred, true, a2t, dm, cm, rep)
        assert abs(float(out[f"{DESIGN_PREFIX}rmsd_designed"]) - 3.0) < 1e-2

    def test_the_fit_is_made_on_the_framework_only(self):
        # If the designed atoms were in the alignment set, a 3 A error on
        # them would pull the superposition and push rmsd_context off zero.
        # That it stays at zero is what proves the split.
        true, a2t, dm, cm, rep = _fixture()
        pred = true.clone()
        pred[dm[a2t]] += torch.tensor([3.0, 0.0, 0.0])
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_context"] < 1e-2

    def test_a_framework_error_does_not_vanish_into_the_designed_number(self):
        true, a2t, dm, cm, rep = _fixture()
        pred = true.clone()
        pred[~dm[a2t]] += torch.randn(int((~dm[a2t]).sum()), 3) * 2.0
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_context"] > 0.5

    def test_atom_count_is_reported(self):
        true, a2t, dm, cm, rep = _fixture()
        out = _call(true.clone(), true, a2t, dm, cm, rep)
        expected = len(DESIGNED_TOKENS) * ATOMS_PER_TOKEN
        assert int(out[f"{DESIGN_PREFIX}n_designed_atoms"]) == expected


class TestTheRepresentativeAtomNumber:
    def test_ca_ignores_the_non_representative_designed_atoms(self):
        # The codebook's parked slots live among the non-representative
        # atoms, so this is the property that makes rmsd_designed_ca the
        # clean backbone number and rmsd_designed the mixed one.
        true, a2t, dm, cm, rep = _fixture()
        pred = true.clone()
        noisy = dm[a2t] & ~rep
        pred[noisy] += torch.tensor([5.0, 0.0, 0.0])
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed_ca"] < 1e-2
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] > 3.0

    def test_without_a_rep_mask_the_key_is_absent_rather_than_wrong(self):
        true, a2t, dm, cm, _ = _fixture()
        out = _call(true.clone(), true, a2t, dm, cm, rep=None)
        assert f"{DESIGN_PREFIX}rmsd_designed_ca" not in out
        assert f"{DESIGN_PREFIX}rmsd_designed" in out


class TestMasksAndInertBatches:
    def test_unresolved_atoms_are_excluded(self):
        true, a2t, dm, cm, rep = _fixture()
        cm = cm.clone()
        unresolved = torch.zeros(N_ATOM, dtype=torch.bool)
        unresolved[dm[a2t].nonzero()[0]] = True
        cm[unresolved] = False
        pred = true.clone()
        pred[unresolved] = 999.0          # garbage, as an unresolved atom is
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2

    def test_nothing_designed_emits_no_keys(self):
        true, a2t, _, cm, rep = _fixture()
        dm = torch.zeros(N_TOKEN, dtype=torch.bool)
        assert _call(true.clone(), true, a2t, dm, cm, rep) == {}

    def test_every_designed_atom_unresolved_emits_no_keys(self):
        # A nan here would propagate into the running mean and poison the
        # whole chart, so the guard matters more than the number.
        true, a2t, dm, cm, rep = _fixture()
        cm = cm.clone()
        cm[dm[a2t]] = False
        assert _call(true.clone(), true, a2t, dm, cm, rep) == {}

    def test_no_output_is_nan(self):
        true, a2t, dm, cm, rep = _fixture()
        pred = true + torch.randn(N_ATOM, 3)
        for value in _call(pred, true, a2t, dm, cm, rep).values():
            assert torch.isfinite(value).all()


class TestSampleDimension:
    def test_several_samples_are_averaged(self):
        true, a2t, dm, cm, rep = _fixture()
        designed = dm[a2t]
        a, b = true.clone(), true.clone()
        a[designed] += torch.tensor([2.0, 0.0, 0.0])
        b[designed] += torch.tensor([4.0, 0.0, 0.0])
        pred = torch.stack([a, b])                       # [2, N_atom, 3]
        out = _call(pred, true, a2t, dm, cm, rep)
        assert abs(float(out[f"{DESIGN_PREFIX}rmsd_designed"]) - 3.0) < 1e-2

    def test_a_single_label_broadcasts_over_samples(self):
        true, a2t, dm, cm, rep = _fixture()
        pred = torch.stack([true.clone(), true.clone()])
        out = _call(pred, true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-3


class TestParkedSlotsAreExcluded:
    """The codebook pads every designed residue to 14 slots, up to 10 of
    which are duplicates of their host N or O. Scoring them would make this
    metric part structure accuracy and part "did the surplus slots park" --
    so a run that designed nothing but parked perfectly would post a
    falling RMSD. That is exactly the xid 405/406/409 failure, and exactly
    what this metric exists to detect, so it must not be able to show it.
    """

    @staticmethod
    def _with_fakes():
        true, a2t, dm, cm, rep = _fixture()
        # Atoms 2 and 3 of each designed token stand in for parked slots.
        fake = torch.zeros(N_ATOM, dtype=torch.bool)
        for token in DESIGNED_TOKENS:
            base = token * ATOMS_PER_TOKEN
            fake[base + 2] = True
            fake[base + 3] = True
        return true, a2t, dm, cm, rep, fake

    def test_error_on_a_parked_slot_does_not_reach_the_number(self):
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        pred = true.clone()
        pred[fake] += torch.tensor([8.0, 0.0, 0.0])
        out = design_rmsd(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=fake,
        )
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2

    def test_the_mask_is_what_does_it(self):
        # The mutation control. Same inputs, mask withheld -- if this does
        # not blow up, the test above proves nothing about the exclusion.
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        pred = true.clone()
        pred[fake] += torch.tensor([8.0, 0.0, 0.0])
        out = design_rmsd(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=None,
        )
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] > 4.0

    def test_real_designed_atoms_are_still_scored(self):
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        pred = true.clone()
        pred[dm[a2t] & ~fake] += torch.tensor([3.0, 0.0, 0.0])
        out = design_rmsd(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=fake,
        )
        assert abs(float(out[f"{DESIGN_PREFIX}rmsd_designed"]) - 3.0) < 1e-2

    def test_the_atom_count_drops_to_the_real_atoms(self):
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        out = design_rmsd(
            pred_coords=true.clone(), true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=fake,
        )
        # 3 designed tokens x (4 atoms - 2 parked)
        assert int(out[f"{DESIGN_PREFIX}n_designed_atoms"]) == 6

    def test_ca_was_never_at_risk(self):
        # DS01 = CA is always a real atom, so the exclusion is a no-op on
        # the headline number. Asserted rather than assumed, because a
        # fake atom landing in the rep mask would silently contaminate it.
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        assert not bool((rep & fake).any())
        pred = true.clone()
        pred[fake] += torch.tensor([8.0, 0.0, 0.0])
        out = design_rmsd(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=fake,
        )
        assert out[f"{DESIGN_PREFIX}rmsd_designed_ca"] < 1e-2

    def test_the_fit_is_untouched(self):
        # A fake atom only ever sits on a designed residue, which is
        # already outside the alignment set -- so excluding it must not
        # move the framework number by even a float's width.
        true, a2t, dm, cm, rep, fake = self._with_fakes()
        pred = true + torch.randn(N_ATOM, 3) * 0.5
        kwargs = dict(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
        )
        with_mask = design_rmsd(**kwargs, fake_atom_mask=fake)
        without = design_rmsd(**kwargs, fake_atom_mask=None)
        assert torch.allclose(
            with_mask[f"{DESIGN_PREFIX}rmsd_context"],
            without[f"{DESIGN_PREFIX}rmsd_context"],
        )

    def test_all_designed_atoms_fake_emits_no_keys(self):
        true, a2t, dm, cm, rep, _ = self._with_fakes()
        fake = dm[a2t].clone()          # every designed atom parked
        assert design_rmsd(
            pred_coords=true.clone(), true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            fake_atom_mask=fake,
        ) == {}

    def test_a_sequence_head_run_is_unaffected(self):
        # No codebook, no fake_atom_mask key, no behaviour change.
        true, a2t, dm, cm, rep = _fixture()
        pred = true + torch.randn(N_ATOM, 3) * 0.5
        kwargs = dict(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
        )
        assert design_rmsd(**kwargs, fake_atom_mask=None) == design_rmsd(**kwargs)


class TestTheAdapter:
    """`maybe_design_rmsd` is the only part that runs on a cluster but not
    in these tests' usual shapes, so the shapes are what it is tested on.
    Every guard returns {} rather than raising: a metric must never be the
    thing that kills a training run.
    """

    @staticmethod
    def _dicts(batched: bool):
        true, a2t, dm, cm, rep = _fixture()
        def maybe_batch(t):
            return t.unsqueeze(0) if batched else t
        pred = {"coordinate_mini": torch.stack([true.clone(), true.clone()])}
        feat = {
            "atom_to_token_idx": a2t,
            "design_mask": maybe_batch(dm),
            "distogram_rep_atom_mask": rep,
        }
        label = {
            "coordinate": maybe_batch(true),
            "coordinate_mask": maybe_batch(cm),
        }
        return pred, feat, label

    def test_unbatched_label(self):
        out = maybe_design_rmsd(*self._dicts(batched=False))
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-3

    def test_a_leading_batch_dimension_is_handled(self):
        # The real label_dict carries one; the unit fixtures do not.
        out = maybe_design_rmsd(*self._dicts(batched=True))
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-3

    def test_it_prefers_the_mini_rollout(self):
        pred, feat, label = self._dicts(batched=True)
        # `coordinate` on the training path is one denoising step from a
        # random noise level; reading it would make the metric a function
        # of the noise draw. Garbage here must not reach the number.
        pred["coordinate"] = torch.full_like(pred["coordinate_mini"], 99.0)
        out = maybe_design_rmsd(pred, feat, label)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-3

    def test_it_falls_back_to_coordinate_on_the_eval_path(self):
        pred, feat, label = self._dicts(batched=True)
        pred = {"coordinate": pred["coordinate_mini"]}
        out = maybe_design_rmsd(pred, feat, label)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-3

    def test_no_label_returns_empty(self):
        pred, feat, _ = self._dicts(batched=True)
        assert maybe_design_rmsd(pred, feat, None) == {}

    def test_a_missing_key_returns_empty_rather_than_raising(self):
        for drop_from, key in (
            ("feat", "design_mask"),
            ("feat", "atom_to_token_idx"),
            ("label", "coordinate"),
            ("label", "coordinate_mask"),
            ("pred", "coordinate_mini"),
        ):
            pred, feat, label = self._dicts(batched=True)
            {"pred": pred, "feat": feat, "label": label}[drop_from].pop(key)
            assert maybe_design_rmsd(pred, feat, label) == {}, key

    def test_a_missing_rep_mask_still_yields_the_all_atom_number(self):
        pred, feat, label = self._dicts(batched=True)
        feat.pop("distogram_rep_atom_mask")
        out = maybe_design_rmsd(pred, feat, label)
        assert f"{DESIGN_PREFIX}rmsd_designed" in out
        assert f"{DESIGN_PREFIX}rmsd_designed_ca" not in out

    def test_the_fake_atom_mask_is_read_from_the_feature_dict(self):
        pred, feat, label = self._dicts(batched=True)
        a2t, dm = feat["atom_to_token_idx"], feat["design_mask"].reshape(-1)
        fake = torch.zeros(N_ATOM, dtype=torch.bool)
        fake[(dm[a2t]).nonzero().reshape(-1)[:4]] = True
        pred["coordinate_mini"] = pred["coordinate_mini"].clone()
        pred["coordinate_mini"][:, fake] += 8.0
        assert maybe_design_rmsd(pred, feat, label)[
            f"{DESIGN_PREFIX}rmsd_designed"] > 3.0      # no mask -> scored
        feat["fake_atom_mask"] = fake
        assert maybe_design_rmsd(pred, feat, label)[
            f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2     # masked -> excluded

    def test_no_gradient_escapes(self):
        # It runs inside the training forward. A retained graph here would
        # be a memory leak that only shows up at scale.
        pred, feat, label = self._dicts(batched=True)
        pred["coordinate_mini"] = pred["coordinate_mini"].clone().requires_grad_()
        for value in maybe_design_rmsd(pred, feat, label).values():
            assert not value.requires_grad


class TestTrainingDtypes:
    """Every other test in this file runs in float32. The training run does
    not -- it ships `--dtype bf16` -- and that gap is not academic: the
    Kabsch fit runs an SVD, `linalg_svd` has no bf16 or fp16 kernel on CPU
    or CUDA, and the first version of this metric took xid 412 down on step
    0 with `"svd_cuda_gesvdjBatched" not implemented for 'BFloat16'`.

    So dtype is a test axis here, not an incidental detail. A metric is the
    last thing that should be able to kill a training run.
    """

    DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)

    def test_every_training_dtype_runs(self):
        true, a2t, dm, cm, rep = _fixture()
        for dtype in self.DTYPES:
            out = _call(true.to(dtype), true.to(dtype), a2t, dm, cm, rep)
            assert out, dtype
            for key, value in out.items():
                assert torch.isfinite(value).all(), (dtype, key)

    def test_a_known_displacement_survives_every_dtype(self):
        # Not just "does not raise" -- the answer has to be right too, or
        # the cast could be silently destroying the measurement.
        true, a2t, dm, cm, rep = _fixture()
        for dtype in self.DTYPES:
            pred = true.clone()
            pred[dm[a2t]] += torch.tensor([3.0, 0.0, 0.0])
            out = _call(pred.to(dtype), true.to(dtype), a2t, dm, cm, rep)
            got = float(out[f"{DESIGN_PREFIX}rmsd_designed"])
            # bf16 carries ~3 decimal digits, so the tolerance is the
            # dtype's, not the metric's.
            tol = 0.2 if dtype in (torch.bfloat16, torch.float16) else 1e-2
            assert abs(got - 3.0) < tol, (dtype, got)

    def test_the_output_is_float32_whatever_went_in(self):
        # W&B gets a float either way, but a bf16 scalar reduced over a
        # long run accumulates visible error in the running mean.
        true, a2t, dm, cm, rep = _fixture()
        for dtype in self.DTYPES:
            out = _call(true.to(dtype), true.to(dtype), a2t, dm, cm, rep)
            assert out[f"{DESIGN_PREFIX}rmsd_designed"].dtype == torch.float32

    def test_a_mixed_precision_pair_is_handled(self):
        # The real call site can hand us a bf16 rollout against a float32
        # label; nothing promises the two agree.
        true, a2t, dm, cm, rep = _fixture()
        out = _call(true.to(torch.bfloat16), true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 0.2

    def test_it_runs_under_an_active_autocast(self):
        # Disabling autocast is half the fix: without it autocast would
        # re-cast the operands back to bf16 inside the SVD and undo the
        # conversion. CPU autocast exercises the same code path.
        true, a2t, dm, cm, rep = _fixture()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = _call(true.clone(), true, a2t, dm, cm, rep)
        assert out[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2


class TestTheFitIsScopedToTheDesignedChains:
    """The xid 415 symptom, reproduced and fixed.

    A single rigid superposition across every non-designed atom makes the
    number dominated by inter-chain docking error. On xid 415 `rmsd_context`
    swung 3.5 -> 17.1 -> 5.4 A between adjacent steps while the structure
    barely moved -- the antigen's pose relative to the Fv was what changed.
    Scoping the fit to the chains that carry designed residues removes it.
    """

    @staticmethod
    def _two_chains():
        """Tokens 0-5 are the designed chain, 6-11 an 'antigen'."""
        true, a2t, dm, cm, rep = _fixture()
        asym = torch.zeros(N_TOKEN, dtype=torch.long)
        asym[6:] = 1
        assert bool(dm[:6].any()) and not bool(dm[6:].any())
        return true, a2t, dm, cm, rep, asym

    def _call(self, pred, true, a2t, dm, cm, rep, asym):
        return design_rmsd(
            pred_coords=pred, true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            asym_id=asym,
        )

    def test_a_docking_error_no_longer_contaminates_the_number(self):
        true, a2t, dm, cm, rep, asym = self._two_chains()
        pred = true.clone()
        # Move the antigen 25 A away and spin it: a pure docking error,
        # every chain's internal geometry untouched.
        other = (asym[a2t] == 1)
        pred[other] = pred[other] @ _rotation(1.1).T + torch.tensor([25., 0., 0.])

        scoped = self._call(pred, true, a2t, dm, cm, rep, asym)
        assert scoped[f"{DESIGN_PREFIX}rmsd_context"] < 1e-2
        assert scoped[f"{DESIGN_PREFIX}rmsd_designed"] < 1e-2

    def test_the_scoping_is_what_does_it(self):
        # Mutation control: same inputs, asym_id withheld.
        true, a2t, dm, cm, rep, asym = self._two_chains()
        pred = true.clone()
        other = (asym[a2t] == 1)
        pred[other] = pred[other] @ _rotation(1.1).T + torch.tensor([25., 0., 0.])
        unscoped = self._call(pred, true, a2t, dm, cm, rep, asym=None)
        assert unscoped[f"{DESIGN_PREFIX}rmsd_context"] > 5.0

    def test_a_real_loop_error_still_registers(self):
        # The fix must not make everything zero.
        true, a2t, dm, cm, rep, asym = self._two_chains()
        pred = true.clone()
        pred[dm[a2t]] += torch.tensor([3.0, 0.0, 0.0])
        out = self._call(pred, true, a2t, dm, cm, rep, asym)
        assert abs(float(out[f"{DESIGN_PREFIX}rmsd_designed"]) - 3.0) < 1e-2
        assert out[f"{DESIGN_PREFIX}rmsd_context"] < 1e-2

    def test_atoms_outside_the_designed_chains_are_dropped_entirely(self):
        # Not merely excluded from the fit -- excluded from the scored set
        # too, since a chain cannot be scored in a frame never fitted to it.
        true, a2t, dm, cm, rep, asym = self._two_chains()
        pred = true.clone()
        pred[asym[a2t] == 1] += 100.0
        out = self._call(pred, true, a2t, dm, cm, rep, asym)
        assert out[f"{DESIGN_PREFIX}rmsd_context"] < 1e-2

    def test_it_reports_how_many_chains_it_fitted(self):
        true, a2t, dm, cm, rep, asym = self._two_chains()
        one = self._call(true.clone(), true, a2t, dm, cm, rep, asym)
        assert int(one[f"{DESIGN_PREFIX}n_context_chains"]) == 1
        # Designed residues in BOTH chains -- heavy and light, the usual Fv.
        dm2 = dm.clone(); dm2[8] = True
        both = design_rmsd(
            pred_coords=true.clone(), true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm2, rep_atom_mask=rep,
            asym_id=asym)
        assert int(both[f"{DESIGN_PREFIX}n_context_chains"]) == 2

    def test_the_fallback_is_visible_not_silent(self):
        # Without asym_id the old all-chain behaviour is used. That changes
        # what every other number means, so it must be readable off the
        # metrics rather than inferred from the config.
        true, a2t, dm, cm, rep, _ = self._two_chains()
        out = design_rmsd(
            pred_coords=true.clone(), true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            asym_id=None)
        assert int(out[f"{DESIGN_PREFIX}n_context_chains"]) == 0

    def test_a_single_chain_system_is_unchanged_by_scoping(self):
        true, a2t, dm, cm, rep = _fixture()
        asym = torch.zeros(N_TOKEN, dtype=torch.long)
        pred = true + torch.randn(N_ATOM, 3) * 0.5
        a = design_rmsd(pred_coords=pred, true_coords=true, coordinate_mask=cm,
                        atom_to_token_idx=a2t, design_mask=dm,
                        rep_atom_mask=rep, asym_id=asym)
        b = design_rmsd(pred_coords=pred, true_coords=true, coordinate_mask=cm,
                        atom_to_token_idx=a2t, design_mask=dm,
                        rep_atom_mask=rep, asym_id=None)
        for key in ("rmsd_designed", "rmsd_context", "rmsd_designed_ca"):
            assert torch.allclose(a[f"{DESIGN_PREFIX}{key}"],
                                  b[f"{DESIGN_PREFIX}{key}"]), key

    def test_the_adapter_passes_asym_id_through(self):
        true, a2t, dm, cm, rep, asym = self._two_chains()
        pred_d = {"coordinate_mini": torch.stack([true.clone(), true.clone()])}
        feat = {"atom_to_token_idx": a2t, "design_mask": dm,
                "distogram_rep_atom_mask": rep, "asym_id": asym}
        label = {"coordinate": true, "coordinate_mask": cm}
        out = maybe_design_rmsd(pred_d, feat, label)
        assert int(out[f"{DESIGN_PREFIX}n_context_chains"]) == 1
        feat.pop("asym_id")
        assert int(maybe_design_rmsd(pred_d, feat, label)[
            f"{DESIGN_PREFIX}n_context_chains"]) == 0


class TestThePieceCounts:
    """`chain_pieces` and `span_pieces`: is the fit answerable at all?

    The fit is ONE rigid superposition. A chain delivered to the model in
    several disjoint segments cannot be explained by one, so a large
    `rmsd_context` is ambiguous between a model that cannot fold and a
    question with no answer. Measured on 200 protenix `generate` draws,
    56% of designing samples arrive with the designed chain in two pieces
    or more -- so the ambiguity is the common case, not a corner.

    These counts are diagnostics only: they must never move the RMSD.
    """

    @staticmethod
    def _call(residue_index, asym=None, design_mask=None):
        true, a2t, dm, cm, rep = _fixture()
        if design_mask is not None:
            dm = design_mask
        return design_rmsd(
            pred_coords=true.clone(), true_coords=true, coordinate_mask=cm,
            atom_to_token_idx=a2t, design_mask=dm, rep_atom_mask=rep,
            asym_id=asym, residue_index=residue_index,
        )

    def test_a_whole_chain_is_one_piece(self):
        out = self._call(torch.arange(N_TOKEN))
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 1.0

    def test_a_split_chain_is_counted(self):
        # Tokens 6-11 jump to residue 40: the crop kept two segments.
        ridx = torch.arange(N_TOKEN)
        ridx[6:] += 34
        out = self._call(ridx)
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 2.0

    def test_counting_does_not_disturb_the_rmsd(self):
        # The whole point: a diagnostic that changes the measurement is
        # worse than no diagnostic.
        ridx = torch.arange(N_TOKEN)
        ridx[6:] += 34
        with_counts = self._call(ridx)
        without = self._call(None)
        for key in ("rmsd_designed", "rmsd_context", "rmsd_designed_ca"):
            assert torch.allclose(with_counts[f"{DESIGN_PREFIX}{key}"],
                                  without[f"{DESIGN_PREFIX}{key}"])

    def test_without_residue_index_neither_key_appears(self):
        out = self._call(None)
        assert f"{DESIGN_PREFIX}chain_pieces" not in out
        assert f"{DESIGN_PREFIX}span_pieces" not in out

    def test_runs_are_counted_per_chain_not_pooled(self):
        # Chain 0 is tokens 0-5 and carries the design; chain 1 is 6-11.
        # Residue numbering runs 0..11 straight through, so a pooled count
        # would see one run spanning both chains. Only chain 0 is in scope.
        asym = torch.zeros(N_TOKEN, dtype=torch.long)
        asym[6:] = 1
        out = self._call(torch.arange(N_TOKEN), asym=asym)
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 1.0

    def test_a_chain_not_carrying_the_design_is_not_counted(self):
        # Shatter the antigen; the designed chain is still whole.
        asym = torch.zeros(N_TOKEN, dtype=torch.long)
        asym[6:] = 1
        ridx = torch.arange(N_TOKEN)
        ridx[7] += 20
        ridx[9] += 40
        out = self._call(ridx, asym=asym)
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 1.0

    def test_a_repeated_residue_index_is_not_a_break(self):
        # A modified residue or ligand is tokenised one token per ATOM, so
        # its residue index repeats. Without the dedup those repeats read
        # as breaks and a whole chain reports three pieces.
        ridx = torch.tensor([0, 1, 2, 3, 4, 5, 5, 5, 6, 7, 8, 9])
        out = self._call(ridx)
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 1.0

    def test_a_contiguous_span_is_one_piece(self):
        out = self._call(torch.arange(N_TOKEN))
        assert float(out[f"{DESIGN_PREFIX}span_pieces"]) == 1.0

    def test_a_span_straddling_a_gap_is_two(self):
        # Designed tokens are 3, 4, 5. Push 5 away: the span is contiguous
        # in the resolved-residue POOL it was drawn from and not in the
        # structure -- the 39.7% case.
        ridx = torch.arange(N_TOKEN)
        ridx[5:] += 45
        out = self._call(ridx)
        assert float(out[f"{DESIGN_PREFIX}span_pieces"]) == 2.0

    def test_the_counts_reach_the_adapter(self):
        # `maybe_design_rmsd` must pass `residue_index` through; without
        # that the keys exist but never appear in a run.
        true, a2t, dm, cm, rep = _fixture()
        out = maybe_design_rmsd(
            pred_dict={"coordinate_mini": true.clone()},
            input_feature_dict={
                "design_mask": dm, "atom_to_token_idx": a2t,
                "distogram_rep_atom_mask": rep,
                "residue_index": torch.arange(N_TOKEN),
            },
            label_dict={"coordinate": true, "coordinate_mask": cm},
        )
        assert float(out[f"{DESIGN_PREFIX}chain_pieces"]) == 1.0
        assert float(out[f"{DESIGN_PREFIX}span_pieces"]) == 1.0
