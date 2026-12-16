"""
The held-out arm: `design_eval`, and the wiring that lets it be a DESIGN eval.

Three of Stage 1c's five success criteria need held-out numbers -- CDR
recovery against a baseline, designed-region RMSD against the control, and
the folding-lDDT prior-erosion alarm -- and until now `data.test_sets` was
empty and the eval path never saw the blanker at all. A design eval set
loaded through that path would have measured plain folding and
`design_sequence_loss` would have had nothing to grade.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.config import configs as base_configs, parse_configs  # noqa: E402
from mol.config.data import data_configs  # noqa: E402

HOLDOUT = Path("/mnt/shared_storage/.cache/mol1/design_train/holdout.txt")


def build(arg_str: str = ""):
    cfg = {**copy.deepcopy(base_configs), **{"data": copy.deepcopy(data_configs)}}
    return parse_configs(cfg, arg_str=arg_str, fill_required_with_null=True)


def capture(cfg):
    """Run `get_datasets` with every heavy dependency stubbed, and record
    the kwargs each dataset would have been constructed with."""
    import mol.data.pipeline.dataset as ds

    seen: list[dict] = []

    class Fake:
        def __init__(self, **kw):
            seen.append(kw)
            self.indices_list = [1]

    with mock.patch.object(ds, "BaseSingleDataset", Fake), \
            mock.patch.object(ds, "get_msa_featurizer", lambda *a, **k: None), \
            mock.patch.object(ds, "get_template_featurizer", lambda *a, **k: None), \
            mock.patch.object(ds, "WeightedMultiDataset", lambda **kw: None), \
            mock.patch.object(ds, "get_sample_weights", lambda **kw: [1.0]):
        ds.get_datasets(cfg, error_dir=None)
    return {kw["name"]: kw for kw in seen}


class TestDeclaration(unittest.TestCase):
    def test_design_eval_is_declared(self):
        self.assertIn("design_eval", build().data)

    def test_its_paths_sit_under_the_eval_directory(self):
        base = build().data.design_eval.base_info
        self.assertTrue(str(base.indices_fpath).endswith("design_eval/indices.csv"))
        self.assertTrue(
            str(base.bioassembly_dict_dir).endswith("design_eval/bioassembly"))

    def test_it_samples_uniformly(self):
        """An eval set weighted like the training set would measure the
        weighting as much as the model."""
        self.assertEqual(build().data.design_eval.sampler_configs.sampler_type,
                         "uniform")

    def test_it_crops_exactly_as_the_training_set_does(self):
        """`default_test_configs` ships crop_size -1 (no crop) and a pure
        interface crop. Either would measure a different task from the one
        that was trained: an uncropped Fab-plus-antigen is ~900 tokens
        against a 384 crop."""
        cfg = build("--train_crop_size 384")
        self.assertEqual(cfg.data.design_eval.cropping_configs.crop_size, 384)
        self.assertEqual(list(cfg.data.design_eval.cropping_configs.method_weights),
                         list(cfg.data.design_train.cropping_configs.method_weights))

    def test_it_does_not_resample_on_failure(self):
        """A training set may quietly substitute another structure; an eval
        set that did would silently change the question being asked."""
        self.assertFalse(build().data.design_eval.base_info.random_sample_if_failed)


class TestEvalPathWiring(unittest.TestCase):
    def test_the_eval_path_receives_the_design_config(self):
        """Without this the blanker never runs on the eval set and
        `design_sequence_loss` has nothing to grade."""
        kw = capture(build("--data.test_sets design_eval "
                           "--data.design.enable true --data.design.task_mode.abselector.enable true"))
        self.assertIsNotNone(kw["design_eval"].get("design"))
        self.assertTrue(kw["design_eval"]["design"]["enable"])

    def test_the_eval_seed_is_fixed_and_not_the_run_seed(self):
        """Every evaluation must ask the SAME questions, or the metric
        moves because the sample changed rather than the model."""
        kw = capture(build("--data.test_sets design_eval --seed 1234 "
                           "--data.design.enable true --data.design.task_mode.abselector.enable true"))
        self.assertEqual(kw["design_eval"]["seed"], 0)
        self.assertEqual(kw["weightedPDB_before210930_v20260101"]["seed"], 1234)

    def test_the_eval_seed_is_configurable(self):
        kw = capture(build("--data.test_sets design_eval "
                           "--data.test_design_seed 7"))
        self.assertEqual(kw["design_eval"]["seed"], 7)

    def test_a_folding_eval_set_is_unaffected(self):
        """The stock test set must NOT receive the design config.

        Blanking itself would be harmless -- `blank_sample` returns
        `full_fold` with an untouched atom array when a structure carries
        no antibody annotation (blank.py:263). But switching it on also
        switches on the `design_role` row filter in `read_indices_list`,
        which RAISES when the column is absent, and only a set prepared
        with `--cdr_annotations` has it. So a design run that left
        `data.test_sets` at its stock value would die at dataset
        construction rather than evaluate as before."""
        kw = capture(build("--data.design.enable true --data.design.task_mode.abselector.enable true"))
        stock = kw["recentPDB_1536_sample384_0925"]
        self.assertIsNone(stock.get("design"))
        self.assertEqual(stock["cropping_configs"]["crop_size"], -1)


@unittest.skipUnless(HOLDOUT.is_file(), "needs design_train/holdout.txt")
class TestHoldoutIsActuallyHeldOut(unittest.TestCase):
    def test_no_holdout_id_appears_in_the_training_index(self):
        """The property the whole eval rests on. Checked against the index
        the trainer actually reads, not against list.txt."""
        import pandas as pd

        train_csv = HOLDOUT.parent / "indices.csv"
        if not train_csv.is_file():
            self.skipTest("design_train/indices.csv not present")
        df = pd.read_csv(train_csv)
        train = set(df.pdb_id.astype(str).str.lower())
        held = {line.strip().lower() for line in HOLDOUT.read_text().split()
                if line.strip()}
        self.assertTrue(held, "holdout.txt is empty")
        self.assertEqual(held & train, set(),
                         "these ids are in BOTH the eval and training sets")


class TestEvalProducesDesignNumbers(unittest.TestCase):
    """The eval path must emit sequence logits, or `design_eval` is useless.

    `MolLoss` registers `design_sequence_loss` on `LOGITS_KEY in pred_dict`
    (loss.py:1756). `forward(mode="eval")` routes to `main_inference_loop`,
    which did not set that key -- so an eval set built specifically to give
    held-out CDR recovery would have reported folding metrics and silence
    on design, with nothing indicating the number was missing rather than
    bad.
    """

    def test_both_loops_emit_the_logits(self):
        """Asserted on the source of BOTH paths rather than on one, because
        the defect was exactly that they disagreed."""
        import inspect

        from mol.model.mol import Mol

        for fn in (Mol.main_train_loop, Mol._main_inference_loop):
            self.assertIn("LOGITS_KEY", inspect.getsource(fn), fn.__name__)

    def test_the_multi_seed_path_does_not_drop_them(self):
        """`main_inference_loop` rebuilds an explicit allow-list dict when
        N_model_seed > 1, so a key absent from that literal is silently
        discarded."""
        import inspect

        from mol.model.mol import Mol

        self.assertIn("LOGITS_KEY", inspect.getsource(Mol.main_inference_loop))

    def test_the_loss_reads_its_target_from_the_feature_dict(self):
        """Why this is safe at eval. `label_dict` is rewritten by symmetric
        permutation (mol.py), so a per-token target there would
        desynchronise from the coordinates it belongs to. `restype_clone`
        and `design_mask` are FEATURES, which permutation leaves alone."""
        import inspect

        from mol.model.loss import MolLoss

        src = inspect.getsource(MolLoss)
        start = src.index("LOGITS_KEY in pred_dict")
        block = src[start:start + 600]
        self.assertIn('feat_dict["restype_clone"]', block)
        self.assertIn('feat_dict["design_mask"]', block)
        self.assertNotIn('label_dict["restype_clone"]', block)


class TestCroppedEvalLabels(unittest.TestCase):
    """`forward(mode="eval")` must tolerate a CROPPED label.

    It used to assert `label_dict["coordinate"].size() ==
    label_full_dict["coordinate"].size()`, which only holds when the eval
    set is uncropped -- the reason `default_test_configs` ships
    `crop_size: -1`. `design_eval` crops to match training, so every run
    with `data.test_sets=design_eval` died at the first evaluation.

    Tested through `resolve_eval_labels`, which is the policy extracted
    from `forward` precisely so it can be exercised without standing up a
    577M model and running diffusion sampling to reach three lines of
    control flow.
    """

    @staticmethod
    def _labels(label_n, full_n):
        import torch

        return ({"coordinate": torch.zeros(label_n, 3)},
                {"coordinate": torch.zeros(full_n, 3), "marker": "FULL"})

    def test_an_uncropped_eval_keeps_the_old_behaviour(self):
        """Same sizes: substitute the full labels and keep the permutation,
        exactly as before. A folding eval must be unchanged."""
        from mol.model.mol import resolve_eval_labels

        label, full = self._labels(10, 10)
        sentinel = object()
        perm, cropped = resolve_eval_labels(label, full, sentinel)
        self.assertIs(perm, sentinel)
        self.assertFalse(cropped)
        self.assertEqual(label.get("marker"), "FULL")

    def test_a_cropped_eval_keeps_its_labels_and_drops_the_permutation(self):
        """Different sizes used to raise AssertionError and kill the run.
        Now it scores against the labels the prediction corresponds to."""
        from mol.model.mol import resolve_eval_labels

        label, full = self._labels(10, 40)
        perm, cropped = resolve_eval_labels(label, full, object())
        self.assertIsNone(perm)
        self.assertTrue(cropped)
        self.assertNotIn("marker", label,
                         "the full labels must NOT be swapped in")
        self.assertEqual(label["coordinate"].shape[0], 10)

    def test_no_label_is_not_a_cropped_eval(self):
        """Inference passes no label at all; that must not be reported as a
        cropped one, or the flag stops meaning anything."""
        from mol.model.mol import resolve_eval_labels

        sentinel = object()
        perm, cropped = resolve_eval_labels(None, {}, sentinel)
        self.assertIs(perm, sentinel)
        self.assertFalse(cropped)

    def test_forward_records_the_flag_on_every_eval_sample(self):
        """It averages to a FRACTION of eval samples. Emitted only when it
        trips, it would read 1.0 whenever it appeared."""
        import inspect

        from mol.model.mol import Mol

        src = inspect.getsource(Mol.forward)
        self.assertIn('log_dict["eval_cropped_label"] = float(cropped_label)', src)


class TestEvalAtAndCost(unittest.TestCase):
    """Evaluate at named steps, and bound what that costs."""

    def test_the_spec_declares_eval_at_as_a_list_of_steps(self):
        """The VALUE is a run decision -- [0] reproduces the old `eval_first`,
        [] leaves the interval in sole charge. What the spec must not do is
        carry the removed key or a scalar, either of which the renderer would
        pass through and the parser would then read as one step."""
        import yaml

        spec = yaml.safe_load((REPO / "config" / "train" / "generator.yaml").read_text())
        self.assertNotIn("eval_first", spec["flags"])
        self.assertIsInstance(spec["flags"]["eval_at"], list)
        self.assertTrue(all(isinstance(s, int) for s in spec["flags"]["eval_at"]))

    def test_eval_at_defaults_to_empty_and_parses_a_list(self):
        """An empty default must survive the parser: `ListValue([])` used to
        be unrepresentable, so the entry could not have an empty default at
        all."""
        self.assertEqual(build().eval_at, [])
        self.assertEqual(build("--eval_at 1,10").eval_at, [1, 10])

    def test_eval_at_fires_before_the_step_it_names(self):
        """"At step k" has to mean the model that has taken k steps, or
        `eval_at: [0]` scores a model that has already moved once and the
        baseline is not a baseline."""
        import inspect

        from mol.runner.train import MolTrainer

        src = inspect.getsource(MolTrainer.run)
        body = src[src.index("for batch in self.train_dl"):]
        trigger = body.index("self.step in eval_at")
        self.assertLess(trigger, body.index("self.train_step(batch)"))

    def test_eval_at_is_gated_on_the_accumulation_boundary(self):
        """Without the gate the whole eval set reruns once per micro-batch,
        since `self.step` is constant across an accumulation window."""
        import inspect

        from mol.runner.train import MolTrainer

        src = inspect.getsource(MolTrainer.run)
        self.assertIn(
            "self.global_step % self.iters_to_accumulate == 0", src)

    def test_eval_only_still_returns_without_training(self):
        import inspect

        from mol.runner.train import MolTrainer

        src = inspect.getsource(MolTrainer.run)
        head = src[:src.index("eval_at = ")]
        self.assertIn("if self.configs.eval_only:", head)
        self.assertIn("return", head)

    def test_the_eval_set_is_bounded(self):
        """An eval runs the full sampler -- N_sample x N_step sequential
        denoiser calls per structure -- so the whole 133-structure holdout
        at every `eval_interval` is a long job. `limits` makes the subset
        declared rather than the choice being all-or-nothing."""
        self.assertEqual(build().data.design_eval.limits, 24)

    def test_the_test_branch_threads_limits(self):
        """It did not: `limits` was read only for train datasets, so
        setting it on an eval set would have been silently ignored."""
        kw = capture(build("--data.test_sets design_eval"))
        self.assertEqual(kw["design_eval"]["limits"], 24)

    def test_limits_is_overridable_from_the_command_line(self):
        kw = capture(build("--data.test_sets design_eval --data.design_eval.limits 8"))
        self.assertEqual(kw["design_eval"]["limits"], 8)


class TestEvalMetricNamespace(unittest.TestCase):
    """Held-out metrics belong in an `eval/` section.

    The namespace was the dataset name, so W&B built a section called
    `design_eval` -- naming the data rather than the thing a reader looks
    for, and splitting into a new section for every test set.
    """

    def test_a_single_test_set_gives_a_flat_eval_section(self):
        from mol.runner.train import eval_namespace

        self.assertEqual(eval_namespace("design_eval", 1), "eval")

    def test_several_test_sets_stay_distinct_under_one_section(self):
        """Not cosmetic. `SimpleMetricAggregator` is built ONCE outside the
        per-dataset loop and `calc()` runs inside it, so two datasets
        sharing a namespace would make the second `calc()` average over
        both -- silently reporting one set's numbers as the other's."""
        from mol.runner.train import eval_namespace

        a = eval_namespace("design_eval", 2)
        b = eval_namespace("recentPDB", 2)
        self.assertNotEqual(a, b)
        for ns in (a, b):
            self.assertTrue(ns.startswith("eval/"), ns)

    def test_the_aggregator_really_is_shared_across_test_sets(self):
        """The premise of the test above, asserted rather than assumed --
        if it ever becomes per-dataset, the collision guard is dead weight
        and this test says so."""
        import inspect

        from mol.runner.train import MolTrainer

        # `_evaluate` is the inner per-model-state loop; `evaluate`
        # only dispatches to it for the live and EMA weights.
        src = inspect.getsource(MolTrainer._evaluate)
        made = src.index("simple_metric_wrapper = SimpleMetricAggregator")
        looped = src.index("for test_name, test_dl in self.test_dls.items()")
        self.assertLess(made, looped,
                        "aggregator is now per-dataset; revisit eval_namespace")

    def test_design_metrics_keep_their_shortened_names_under_eval(self):
        """`eval/recovery`, not `eval/design_sequence_loss/recovery`, so it
        reads against `design/recovery` from training."""
        from mol.runner.train import design_metric_name

        self.assertEqual(design_metric_name("design_sequence_loss/recovery"),
                         ("design", "recovery"))

    def test_the_eval_path_discards_the_namespace(self):
        """Everything evaluated goes under `eval/` whichever section its
        training twin lives in, so the codebook decode reads as
        `eval/count_exact` rather than `eval/codebook/count_exact`."""
        import inspect

        from mol.runner.train import MolTrainer

        src = inspect.getsource(MolTrainer._evaluate)
        self.assertIn("renamed[1] if renamed is not None else key", src)


if __name__ == "__main__":
    unittest.main()
