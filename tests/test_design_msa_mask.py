"""The MSA must not carry the answer at a designed position."""

import numpy as np
import torch

from mol.design import msa_mask
from mol.design.msa_mask import MSA_UNKNOWN


def _features(n_seq=4, n_token=6, n_profile=32, design=None):
    """A minimal stand-in for the post-`data_type_transform` feature dict."""
    rng = np.random.default_rng(0)
    msa = torch.tensor(rng.integers(0, 20, size=(n_seq, n_token)),
                       dtype=torch.int64)
    feats = {
        "msa": msa,
        "has_deletion": torch.ones(n_seq, n_token, dtype=torch.float32),
        "deletion_value": torch.full((n_seq, n_token), 0.5),
        "deletion_mean": torch.full((n_token,), 0.7),
        "profile": torch.full((n_token, n_profile), 1.0 / n_profile),
    }
    if design is not None:
        feats["design_mask"] = torch.tensor(design, dtype=torch.bool)
    return feats


class TestMaskColumns:
    def test_the_msa_gets_unknown_at_every_row(self):
        feats = _features()
        cols = torch.tensor([False, True, False, True, False, False])
        msa_mask.mask_columns(feats, cols)
        assert (feats["msa"][:, cols] == MSA_UNKNOWN).all()

    def test_homolog_rows_are_masked_too(self):
        # Masking only row 0 would leave the profile reconstructible from
        # the rows below it -- the whole leak, moved one step down.
        feats = _features(n_seq=8)
        cols = torch.zeros(6, dtype=torch.bool)
        cols[2] = True
        msa_mask.mask_columns(feats, cols)
        assert (feats["msa"][:, 2] == MSA_UNKNOWN).all()
        assert feats["msa"].shape[0] == 8

    def test_untouched_columns_keep_their_residues(self):
        feats = _features()
        before = feats["msa"].clone()
        cols = torch.tensor([False, True, False, False, False, False])
        msa_mask.mask_columns(feats, cols)
        keep = ~cols
        assert torch.equal(feats["msa"][:, keep], before[:, keep])

    def test_the_profile_is_one_hot_at_unknown(self):
        feats = _features()
        cols = torch.tensor([True, False, False, False, False, False])
        msa_mask.mask_columns(feats, cols)
        row = feats["profile"][0]
        assert row[MSA_UNKNOWN] == 1.0
        assert row.sum() == 1.0

    def test_the_masked_profile_is_what_the_masked_msa_would_produce(self):
        # The invariant that makes the mask self-consistent: profile[i]
        # counts msa == i, so an all-X column has a one-hot profile.
        feats = _features()
        cols = torch.tensor([False, False, True, False, False, False])
        msa_mask.mask_columns(feats, cols)
        n_profile = feats["profile"].shape[1]
        recomputed = (
            (feats["msa"][:, 2, None] == torch.arange(n_profile)).sum(0)
            / feats["msa"].shape[0]
        ).float()
        assert torch.allclose(recomputed, feats["profile"][2])

    def test_deletion_features_are_zeroed(self):
        feats = _features()
        cols = torch.tensor([True, False, False, False, False, False])
        msa_mask.mask_columns(feats, cols)
        assert (feats["has_deletion"][:, 0] == 0).all()
        assert (feats["deletion_value"][:, 0] == 0).all()
        assert feats["deletion_mean"][0] == 0.0
        assert feats["deletion_mean"][1] == 0.7

    def test_it_returns_the_column_count(self):
        feats = _features()
        cols = torch.tensor([True, True, False, True, False, False])
        assert msa_mask.mask_columns(feats, cols) == 3

    def test_an_empty_mask_changes_nothing(self):
        feats = _features()
        before = {k: v.clone() for k, v in feats.items()}
        assert msa_mask.mask_columns(feats, torch.zeros(6, dtype=torch.bool)) == 0
        for key, value in before.items():
            assert torch.equal(feats[key], value)

    def test_missing_keys_do_not_raise(self):
        # A sample with no MSA carries dummy features; the pass must not
        # be the thing that kills the sample.
        feats = {"profile": torch.zeros(6, 32)}
        msa_mask.mask_columns(feats, torch.ones(6, dtype=torch.bool))

    def test_dtypes_survive(self):
        feats = _features()
        feats["msa"] = feats["msa"].to(torch.uint8)
        msa_mask.mask_columns(feats, torch.ones(6, dtype=torch.bool))
        assert feats["msa"].dtype == torch.uint8
        assert feats["profile"].dtype == torch.float32


class TestDesignedColumns:
    def test_none_when_the_sample_has_no_task(self):
        assert msa_mask.designed_columns(_features()) is None

    def test_the_design_mask_becomes_bool(self):
        feats = _features(design=[0, 1, 1, 0, 0, 0])
        cols = msa_mask.designed_columns(feats)
        assert cols.dtype == torch.bool
        assert cols.tolist() == [False, True, True, False, False, False]

    def test_a_float_mask_is_accepted(self):
        feats = _features()
        feats["design_mask"] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        assert msa_mask.designed_columns(feats).tolist() == [
            False, True, False, False, False, False]

    def test_an_all_false_mask_is_not_none(self):
        # Distinct states: "no task" vs "a task the crop removed".
        feats = _features(design=[0] * 6)
        cols = msa_mask.designed_columns(feats)
        assert cols is not None and not cols.any()


class TestDropoutColumns:
    def test_zero_rate_picks_nothing(self):
        cols = msa_mask.dropout_columns(100, 0.0, np.random.default_rng(0))
        assert not cols.any()

    def test_the_rate_is_roughly_honoured(self):
        cols = msa_mask.dropout_columns(20000, 0.05, np.random.default_rng(0))
        assert 0.04 < cols.float().mean() < 0.06

    def test_designed_columns_are_not_candidates(self):
        exclude = torch.zeros(100, dtype=torch.bool)
        exclude[:50] = True
        cols = msa_mask.dropout_columns(100, 1.0, np.random.default_rng(0),
                                        exclude=exclude)
        assert not (cols & exclude).any()
        assert cols[50:].all()

    def test_the_same_seed_gives_the_same_columns(self):
        a = msa_mask.dropout_columns(50, 0.2, np.random.default_rng(7))
        b = msa_mask.dropout_columns(50, 0.2, np.random.default_rng(7))
        assert torch.equal(a, b)

    def test_different_seeds_differ(self):
        a = msa_mask.dropout_columns(200, 0.2, np.random.default_rng(1))
        b = msa_mask.dropout_columns(200, 0.2, np.random.default_rng(2))
        assert not torch.equal(a, b)


class TestApply:
    def test_designed_columns_are_masked(self):
        feats = _features(design=[0, 1, 1, 0, 0, 0])
        stats = msa_mask.apply(feats, mask_designed=True, dropout_rate=0.0)
        assert stats["msa_masked_designed"] == 2
        assert (feats["msa"][:, 1:3] == MSA_UNKNOWN).all()

    def test_masking_off_leaves_the_leak(self):
        feats = _features(design=[0, 1, 1, 0, 0, 0])
        before = feats["msa"].clone()
        stats = msa_mask.apply(feats, mask_designed=False, dropout_rate=0.0)
        assert stats["msa_masked_designed"] == 0
        assert torch.equal(feats["msa"], before)

    def test_dropout_runs_on_a_sample_with_no_task(self):
        # The augmentation's entire point: it applies to folding samples.
        feats = _features(n_token=200)
        feats["deletion_mean"] = torch.zeros(200)
        stats = msa_mask.apply(feats, mask_designed=True, dropout_rate=0.1,
                               rng=np.random.default_rng(0))
        assert stats["msa_masked_designed"] == 0
        assert stats["msa_masked_random"] > 0

    def test_the_two_counts_do_not_overlap(self):
        feats = _features(n_token=200,
                          design=[1] * 20 + [0] * 180)
        stats = msa_mask.apply(feats, mask_designed=True, dropout_rate=1.0,
                               rng=np.random.default_rng(0))
        assert stats["msa_masked_designed"] == 20
        assert stats["msa_masked_random"] == 180

    def test_both_sets_of_columns_end_up_masked(self):
        feats = _features(n_token=200, design=[1] * 20 + [0] * 180)
        msa_mask.apply(feats, mask_designed=True, dropout_rate=1.0,
                       rng=np.random.default_rng(0))
        assert (feats["msa"] == MSA_UNKNOWN).all()
        assert (feats["profile"][:, MSA_UNKNOWN] == 1.0).all()

    def test_a_sample_with_no_msa_is_a_no_op(self):
        feats = {"design_mask": torch.ones(6, dtype=torch.bool)}
        stats = msa_mask.apply(feats, mask_designed=True, dropout_rate=0.5)
        assert stats == {"msa_masked_designed": 0, "msa_masked_random": 0}

    def test_a_design_mask_of_the_wrong_length_is_ignored(self):
        # Belt and braces: a shape disagreement must not mask the WRONG
        # columns, which would be silent and would look like training noise.
        feats = _features(n_token=6)
        feats["design_mask"] = torch.ones(9, dtype=torch.bool)
        before = feats["msa"].clone()
        stats = msa_mask.apply(feats, mask_designed=True, dropout_rate=0.0)
        assert stats["msa_masked_designed"] == 0
        assert torch.equal(feats["msa"], before)

    def test_stats_are_always_present(self):
        stats = msa_mask.apply(_features(), mask_designed=False,
                               dropout_rate=0.0)
        assert set(stats) == {"msa_masked_designed", "msa_masked_random"}


class TestTheConstantMatchesTheRealAlphabet:
    """`MSA_UNKNOWN` is a copy of two numbers that must stay equal.

    If the alphabet is ever reordered, a stale 20 would quietly mask every
    designed column to the WRONG residue -- a leak that looks like a mask.
    """

    def test_it_is_X_in_the_msa_alphabet(self):
        from mol.data.msa.msa_utils import MSA_PROTEIN_SEQ_TO_ID

        assert MSA_PROTEIN_SEQ_TO_ID["X"] == MSA_UNKNOWN

    def test_it_is_not_the_gap_token(self):
        # Gap says "this chain has no residue here", which is false and
        # would also change what the pair stack reads off the column.
        from mol.data.msa.msa_utils import MSA_PROTEIN_SEQ_TO_ID

        assert MSA_PROTEIN_SEQ_TO_ID["-"] != MSA_UNKNOWN

    def test_the_profile_has_a_channel_for_it(self):
        from mol.data.constants import STD_RESIDUES_WITH_GAP

        assert len(STD_RESIDUES_WITH_GAP) > MSA_UNKNOWN


class TestPlumbing:
    """The flags have to reach the dataset, and only the right datasets."""

    @staticmethod
    def _built(arg_str=""):
        from tests.test_design_eval_set import build, capture

        return capture(build(arg_str))

    def test_the_dropout_rate_reaches_the_train_set(self):
        seen = self._built("--data.msa.column_dropout 0.05")
        train = next(kw for kw in seen.values()
                     if kw["name"] not in ("protenix_recentPDB",))
        assert float(train["msa_column_dropout"]) == 0.05

    def test_the_train_rate_does_NOT_reach_the_eval_set(self):
        # Randomising a held-out input makes the prior-erosion alarm ring
        # for the wrong reason. The two rates are separate keys so that a
        # training run cannot do this to its own eval by accident.
        seen = self._built("--data.test_sets protenix_recentPDB "
                           "--data.msa.column_dropout 0.5")
        assert float(seen["protenix_recentPDB"]["msa_column_dropout"]) == 0.0

    def test_the_eval_rate_reaches_the_eval_set(self):
        seen = self._built("--data.test_sets protenix_recentPDB "
                           "--data.msa.eval_column_dropout 0.15")
        assert float(seen["protenix_recentPDB"]["msa_column_dropout"]) == 0.15

    def test_the_eval_rate_does_NOT_reach_the_train_set(self):
        seen = self._built("--data.test_sets protenix_recentPDB "
                           "--data.msa.eval_column_dropout 0.15")
        train = next(kw for kw in seen.values()
                     if kw["name"] != "protenix_recentPDB")
        assert float(train["msa_column_dropout"]) == 0.0

    def test_protenix_msa_paths_point_at_its_own_subtree(self):
        # The global defaults point at $MOL_ROOT_DIR, where no MSA exists.
        from tests.test_design_eval_set import build

        cfg = build().data.protenix.msa
        for path in cfg.prot_msadir_raw_paths:
            assert "protenix" in str(path)
        for path in cfg.prot_seq_or_filename_to_msadir_jsons:
            assert "protenix" in str(path)

    def test_the_mask_flag_defaults_on(self):
        from tests.test_design_eval_set import build

        assert build().data.design.msa_mask is True

    def test_both_dropout_rates_default_off(self):
        from tests.test_design_eval_set import build

        cfg = build().data.msa
        assert float(cfg.column_dropout) == 0.0
        assert float(cfg.eval_column_dropout) == 0.0


class TestDatasetProperties:
    """`msa_mask_designed` and `msa_column_dropout` read the right keys."""

    @staticmethod
    def _dataset(design=None, msa=None):
        from types import SimpleNamespace

        from mol.data.pipeline.dataset import BaseSingleDataset

        from mol.design.config import DesignConfig

        rate = float((msa or {}).get("column_dropout", 0.0) or 0.0)
        stub = SimpleNamespace(design_configs=design, _msa_column_dropout=rate,
                               _design=DesignConfig(design, validate=False))
        stub.msa_mask_designed = BaseSingleDataset.msa_mask_designed.fget(stub)
        stub.msa_column_dropout = (
            BaseSingleDataset.msa_column_dropout.fget(stub))
        return stub

    def test_masking_is_off_when_design_is_off(self):
        assert self._dataset(design={"enable": False}).msa_mask_designed is False

    def test_masking_is_off_when_there_is_no_design_config(self):
        assert self._dataset(design=None).msa_mask_designed is False

    def test_masking_is_on_by_default_with_design_on(self):
        assert self._dataset(design={"enable": True}).msa_mask_designed is True

    def test_masking_can_be_turned_off(self):
        ds = self._dataset(design={"enable": True, "msa_mask": False})
        assert ds.msa_mask_designed is False

    def test_dropout_is_zero_when_unset(self):
        assert self._dataset(msa=None).msa_column_dropout == 0.0

    def test_dropout_is_read_from_the_msa_config(self):
        assert self._dataset(msa={"column_dropout": 0.05}).msa_column_dropout \
            == 0.05

    def test_dropout_survives_design_being_off(self):
        # The augmentation is for folding runs too, so it must not be
        # gated on the design flag.
        ds = self._dataset(design={"enable": False},
                           msa={"column_dropout": 0.1})
        assert ds.msa_column_dropout == 0.1


class TestNoAliasing:
    """`apply` must never write through a view onto cached data."""

    def test_the_input_tensors_are_not_written_through(self):
        feats = _features(design=[0, 1, 1, 0, 0, 0])
        originals = {k: v for k, v in feats.items()}
        msa_mask.apply(feats, mask_designed=True, dropout_rate=0.0)
        # The dict now holds copies; the tensors handed in are untouched,
        # so a cache they were views of is untouched too.
        assert (originals["msa"][:, 1] != MSA_UNKNOWN).any()
        assert feats["msa"] is not originals["msa"]

    def test_a_shared_numpy_buffer_survives(self):
        # The concrete shape of the risk: torch.from_numpy shares memory.
        buf = np.zeros((3, 6), dtype=np.int64)
        feats = _features(design=[0, 1, 0, 0, 0, 0])
        feats["msa"] = torch.from_numpy(buf)
        msa_mask.apply(feats, mask_designed=True, dropout_rate=0.0)
        assert (buf == 0).all()

    def test_nothing_is_cloned_when_nothing_is_masked(self):
        # The copy is not free, so it must not happen on a folding sample
        # of a run with both knobs off.
        feats = _features()
        before = feats["msa"]
        msa_mask.apply(feats, mask_designed=False, dropout_rate=0.0)
        assert feats["msa"] is before


class TestTrainerLogging:
    """A counter at zero is how you notice the mask did nothing."""

    @staticmethod
    def _log(feats):
        """Bind the REAL method to a stub, so this cannot pass by copying
        the trainer's logic into the test."""
        from types import SimpleNamespace

        from mol.runner.train import MolTrainer

        added = []
        stub = SimpleNamespace(train_metric_wrapper=SimpleNamespace(
            add=lambda k, v, namespace=None: added.append((namespace, k, v))))
        MolTrainer.log_msa_mask_stats(stub, {"input_feature_dict": feats})
        return added

    def test_both_counters_are_logged_under_design(self):
        assert self._log({"msa_masked_designed": torch.tensor([7]),
                          "msa_masked_random": torch.tensor([3])}) == [
            ("design", "msa_masked_designed", 7.0),
            ("design", "msa_masked_random", 3.0)]

    def test_absent_counters_log_nothing(self):
        # A run with MSAs off has no columns to mask; a flat zero would
        # read as a mask that is failing rather than one never asked for.
        assert self._log({}) == []

    def test_a_zero_count_is_still_logged(self):
        # The whole point. Zero is the value that means "look at me".
        assert self._log({"msa_masked_designed": torch.tensor([0])}) == [
            ("design", "msa_masked_designed", 0.0)]

    def test_a_batch_with_no_features_does_not_raise(self):
        from types import SimpleNamespace

        from mol.runner.train import MolTrainer

        stub = SimpleNamespace(train_metric_wrapper=SimpleNamespace(
            add=lambda *a, **k: None))
        MolTrainer.log_msa_mask_stats(stub, {})

    def test_train_step_calls_it(self):
        import inspect

        from mol.runner.train import MolTrainer

        assert "self.log_msa_mask_stats(batch)" in inspect.getsource(
            MolTrainer.train_step)


class TestTheCountIsNotALie:
    """A count must mean columns written, not columns requested."""

    def test_mismatched_features_count_zero(self):
        feats = {"msa": torch.zeros(3, 9, dtype=torch.int64)}  # 9, not 6
        assert msa_mask.mask_columns(feats, torch.ones(6, dtype=torch.bool)) == 0

    def test_it_says_so_in_the_log(self, caplog):
        feats = {"msa": torch.zeros(3, 9, dtype=torch.int64)}
        with caplog.at_level("WARNING"):
            msa_mask.mask_columns(feats, torch.ones(6, dtype=torch.bool))
        assert "Nothing was masked" in caplog.text

    def test_a_partial_match_still_counts(self):
        # profile alone is enough: it is the feature that reaches diffusion.
        feats = {"profile": torch.zeros(6, 32)}
        assert msa_mask.mask_columns(feats, torch.ones(6, dtype=torch.bool)) == 6


class TestEvalLogging:
    """An eval arm that hides columns must be able to prove it did."""

    def test_the_eval_loop_reads_the_counters(self):
        import inspect

        from mol.runner.train import MolTrainer

        # `_evaluate` is the one with the loop; `evaluate` wraps it
        # for the EMA pass.
        src = inspect.getsource(MolTrainer._evaluate)
        assert "msa_masked_designed" in src and "msa_masked_random" in src
        assert "simple_metrics[stat]" in src

    def test_the_counters_survive_the_forward_pass(self):
        # `mol.py` deletes the msa features before diffusion. If it ever
        # deleted these too, the eval counters would silently vanish.
        import inspect

        from mol.model.mol import Mol

        src = inspect.getsource(Mol)
        start = src.index("keys_to_delete = []")
        window = src[start:start + 600]
        assert "msa_masked" not in window


class TestProbeDatasets:
    """One eval job, several dropout rates."""

    @staticmethod
    def _cfg():
        from tests.test_design_eval_set import build

        return build().data

    def test_all_three_probe_sets_are_declared(self):
        cfg = self._cfg()
        for tag in ("d05", "d15", "d30"):
            assert f"protenix_recentPDB_{tag}" in cfg

    def test_each_carries_its_own_rate(self):
        cfg = self._cfg()
        for tag, rate in (("d05", 0.05), ("d15", 0.15), ("d30", 0.30)):
            got = cfg[f"protenix_recentPDB_{tag}"].msa.eval_column_dropout
            assert float(got) == rate, tag

    def test_the_base_set_has_no_override(self):
        # The control must take the global rate, which is 0 by default.
        assert "eval_column_dropout" not in self._cfg().protenix_recentPDB.msa

    def test_they_are_derived_not_hand_copied(self):
        # Everything except the rate must match the base, or the arms
        # differ by more than the one variable under test.
        cfg = self._cfg()
        base = cfg.protenix_recentPDB
        for tag in ("d05", "d15", "d30"):
            probe = cfg[f"protenix_recentPDB_{tag}"]
            assert probe.base_info.to_dict() == base.base_info.to_dict(), tag
            assert probe.base_info.pdb_list == base.base_info.pdb_list

    def test_they_keep_the_protenix_msa_paths(self):
        cfg = self._cfg()
        for tag in ("d05", "d15", "d30"):
            probe = cfg[f"protenix_recentPDB_{tag}"]
            for path in probe.msa.prot_msadir_raw_paths:
                assert "protenix" in str(path), tag


class TestPerDatasetDropout:
    """`_msa_dropout` prefers the dataset's own value."""

    @staticmethod
    def _resolve(stage, name):
        from tests.test_design_eval_set import build
        from mol.data.pipeline.dataset import _msa_dropout

        return _msa_dropout(build().data, stage, name)

    def test_the_per_dataset_value_wins(self):
        assert self._resolve("test", "protenix_recentPDB_d15") == 0.15

    def test_the_global_value_applies_without_an_override(self):
        assert self._resolve("test", "protenix_recentPDB") == 0.0

    def test_an_unknown_name_falls_back_to_the_global(self):
        assert self._resolve("test", "no_such_dataset") == 0.0

    def test_the_train_key_is_not_read_on_the_test_path(self):
        from tests.test_design_eval_set import build
        from mol.data.pipeline.dataset import _msa_dropout

        cfg = build("--data.msa.column_dropout 0.4").data
        assert _msa_dropout(cfg, "test", "protenix_recentPDB") == 0.0
        assert _msa_dropout(cfg, "train", "protenix") == 0.4

    def test_a_probe_override_does_not_leak_into_train(self):
        from tests.test_design_eval_set import build
        from mol.data.pipeline.dataset import _msa_dropout

        cfg = build().data
        assert _msa_dropout(cfg, "train", "protenix_recentPDB_d30") == 0.0
