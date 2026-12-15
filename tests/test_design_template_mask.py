"""The templates must not carry the backbone at a designed position."""

import torch

from mol.design import template_mask
from mol.design.template_mask import TEMPLATE_GAP


def _features(n_templ=2, n_token=6, n_dense=24, design=None):
    """A stand-in for the post-`data_type_transform` template features."""
    g = torch.Generator().manual_seed(0)
    feats = {
        "template_aatype": torch.randint(0, 20, (n_templ, n_token),
                                         generator=g, dtype=torch.int64),
        "template_distogram": torch.rand(n_templ, n_token, n_token, 39,
                                         generator=g),
        "template_unit_vector": torch.rand(n_templ, n_token, n_token, 3,
                                           generator=g),
        "template_pseudo_beta_mask": torch.ones(n_templ, n_token, n_token),
        "template_backbone_frame_mask": torch.ones(n_templ, n_token, n_token),
        "template_atom_mask": torch.ones(n_templ, n_token, n_dense),
        "template_atom_positions": torch.rand(n_templ, n_token, n_dense, 3,
                                              generator=g),
    }
    if design is not None:
        feats["design_mask"] = torch.tensor(design, dtype=torch.bool)
    return feats


class TestTheGapToken:
    """Gap, not unknown -- the two say different things."""

    def test_it_matches_the_codebase_convention(self):
        # `empty_template_features` is the authority: it is what the
        # featurizer writes for a position no template covers.
        from mol.data.constants import STD_RESIDUES_WITH_GAP

        assert STD_RESIDUES_WITH_GAP["-"] == TEMPLATE_GAP

    def test_it_is_NOT_the_msa_unknown(self):
        # Copying msa_mask's 20 here would assert "the template covers
        # this but the residue is unknown", which is false.
        from mol.design.msa_mask import MSA_UNKNOWN

        assert TEMPLATE_GAP != MSA_UNKNOWN


class TestMaskColumns:
    def test_aatype_becomes_gap(self):
        f = _features()
        cols = torch.tensor([False, True, True, False, False, False])
        template_mask.mask_columns(f, cols)
        assert (f["template_aatype"][:, cols] == TEMPLATE_GAP).all()

    def test_untouched_columns_keep_their_residues(self):
        f = _features()
        before = f["template_aatype"].clone()
        cols = torch.tensor([False, True, False, False, False, False])
        template_mask.mask_columns(f, cols)
        keep = ~cols
        assert torch.equal(f["template_aatype"][:, keep], before[:, keep])

    def test_the_distogram_row_AND_column_are_zeroed(self):
        # A pair (designed_i, context_j) leaks as much as the transpose.
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[2] = True
        template_mask.mask_columns(f, cols)
        assert (f["template_distogram"][:, 2, :, :] == 0).all()
        assert (f["template_distogram"][:, :, 2, :] == 0).all()

    def test_only_one_axis_would_not_be_enough(self):
        # Pins the bug this guards: masking rows alone leaves the
        # transpose intact and looks like a closed leak.
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[2] = True
        f["template_distogram"][:, 2, :, :] = 0      # rows only
        assert not (f["template_distogram"][:, :, 2, :] == 0).all()

    def test_the_unit_vector_is_zeroed_both_ways(self):
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[4] = True
        template_mask.mask_columns(f, cols)
        assert (f["template_unit_vector"][:, 4, :, :] == 0).all()
        assert (f["template_unit_vector"][:, :, 4, :] == 0).all()

    def test_both_pair_masks_are_zeroed(self):
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[1] = True
        template_mask.mask_columns(f, cols)
        for key in ("template_pseudo_beta_mask", "template_backbone_frame_mask"):
            assert (f[key][:, 1, :] == 0).all(), key
            assert (f[key][:, :, 1] == 0).all(), key

    def test_context_pairs_survive(self):
        # The control: the rest of the template must still be usable.
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[0] = True
        template_mask.mask_columns(f, cols)
        assert (f["template_pseudo_beta_mask"][:, 1:, 1:] == 1).all()
        assert f["template_distogram"][:, 1:, 1:, :].sum() > 0

    def test_atom_level_features_are_zeroed(self):
        f = _features()
        cols = torch.zeros(6, dtype=torch.bool)
        cols[3] = True
        template_mask.mask_columns(f, cols)
        assert (f["template_atom_mask"][:, 3] == 0).all()
        assert (f["template_atom_positions"][:, 3] == 0).all()

    def test_every_template_is_masked_not_just_the_first(self):
        f = _features(n_templ=4)
        cols = torch.zeros(6, dtype=torch.bool)
        cols[2] = True
        template_mask.mask_columns(f, cols)
        assert f["template_aatype"].shape[0] == 4
        assert (f["template_aatype"][:, 2] == TEMPLATE_GAP).all()

    def test_an_empty_mask_changes_nothing(self):
        f = _features()
        before = {k: v.clone() for k, v in f.items()}
        assert template_mask.mask_columns(f, torch.zeros(6, dtype=torch.bool)) == 0
        for k, v in before.items():
            assert torch.equal(f[k], v), k

    def test_missing_keys_do_not_raise(self):
        template_mask.mask_columns({"template_aatype": torch.zeros(1, 6,
                                                                   dtype=torch.int64)},
                                   torch.ones(6, dtype=torch.bool))

    def test_dtypes_survive(self):
        f = _features()
        f["template_aatype"] = f["template_aatype"].to(torch.int32)
        template_mask.mask_columns(f, torch.ones(6, dtype=torch.bool))
        assert f["template_aatype"].dtype == torch.int32


class TestTheCountIsNotALie:
    def test_mismatched_features_count_zero(self):
        f = {"template_aatype": torch.zeros(2, 9, dtype=torch.int64)}
        assert template_mask.mask_columns(f, torch.ones(6, dtype=torch.bool)) == 0

    def test_it_says_so_in_the_log(self, caplog):
        f = {"template_aatype": torch.zeros(2, 9, dtype=torch.int64)}
        with caplog.at_level("WARNING"):
            template_mask.mask_columns(f, torch.ones(6, dtype=torch.bool))
        assert "Nothing was masked" in caplog.text


class TestApply:
    def test_designed_columns_are_masked(self):
        f = _features(design=[0, 1, 1, 0, 0, 0])
        stats = template_mask.apply(f, mask_designed=True)
        assert stats["template_masked_designed"] == 2
        assert (f["template_aatype"][:, 1:3] == TEMPLATE_GAP).all()

    def test_masking_off_leaves_the_leak(self):
        f = _features(design=[0, 1, 1, 0, 0, 0])
        before = f["template_distogram"].clone()
        stats = template_mask.apply(f, mask_designed=False)
        assert stats["template_masked_designed"] == 0
        assert torch.equal(f["template_distogram"], before)

    def test_a_sample_with_no_task_is_a_no_op(self):
        f = _features()
        before = f["template_distogram"].clone()
        assert template_mask.apply(f, mask_designed=True)[
            "template_masked_designed"] == 0
        assert torch.equal(f["template_distogram"], before)

    def test_a_sample_with_no_templates_is_a_no_op(self):
        f = {"design_mask": torch.ones(6, dtype=torch.bool)}
        assert template_mask.apply(f, mask_designed=True) == {
            "template_masked_designed": 0}

    def test_a_design_mask_of_the_wrong_length_is_ignored(self):
        f = _features(n_token=6)
        f["design_mask"] = torch.ones(9, dtype=torch.bool)
        before = f["template_distogram"].clone()
        stats = template_mask.apply(f, mask_designed=True)
        assert stats["template_masked_designed"] == 0
        assert torch.equal(f["template_distogram"], before)

    def test_the_input_tensors_are_not_written_through(self):
        # These can be views onto cached arrays; masking one would blank
        # the template for every later sample of the same entity.
        f = _features(design=[0, 1, 0, 0, 0, 0])
        originals = dict(f)
        template_mask.apply(f, mask_designed=True)
        assert f["template_distogram"] is not originals["template_distogram"]
        assert originals["template_distogram"][:, 1, :, :].sum() > 0

    def test_nothing_is_cloned_when_nothing_is_masked(self):
        f = _features()
        before = f["template_distogram"]
        template_mask.apply(f, mask_designed=False)
        assert f["template_distogram"] is before


class TestCounterPlumbing:
    """A counter at zero is how you notice the mask did nothing."""

    def test_the_trainer_logs_it(self):
        from types import SimpleNamespace

        from mol.runner.train import MolTrainer

        added = []
        stub = SimpleNamespace(train_metric_wrapper=SimpleNamespace(
            add=lambda k, v, namespace=None: added.append((namespace, k, v))))
        MolTrainer.log_msa_mask_stats(stub, {"input_feature_dict": {
            "template_masked_designed": torch.tensor([7])}})
        assert added == [("design", "template_masked_designed", 7.0)]

    def test_the_eval_loop_reads_it(self):
        import inspect

        from mol.runner.train import MolTrainer

        assert "template_masked_designed" in inspect.getsource(
            MolTrainer._evaluate)

    def test_the_dataset_has_the_flag(self):
        from types import SimpleNamespace

        from mol.data.pipeline.dataset import BaseSingleDataset

        from mol.design.config import DesignConfig

        get = BaseSingleDataset.template_mask_designed.fget

        def probe(cfg):
            return get(SimpleNamespace(design_configs=cfg,
                                       _design=DesignConfig(cfg, validate=False)))

        assert probe({"enable": True}) is True
        assert probe({"enable": False}) is False
        assert probe(None) is False
        assert probe({"enable": True, "template_mask": False}) is False

    def test_the_config_defaults_on(self):
        from tests.test_design_eval_set import build

        assert build().data.design.template_mask is True
