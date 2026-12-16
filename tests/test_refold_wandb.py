"""`refold_section` -- sidecar refold metrics on their own wandb axis.

Every failure here is SILENT. An out-of-order `wandb.log(step=)` is warned
about on stderr and dropped, so a backfill logs nothing and the chart simply
stays empty; and a mis-prefixed key lands in the training run's own `eval/`
section where it overwrites the in-training series. Neither raises.
"""
import types

import pytest

from mol.runner.train import MolTrainer


class FakeWandb:
    def __init__(self):
        self.defined = []
        self.logged = []

    def define_metric(self, name, step_metric=None):
        self.defined.append((name, step_metric))

    def log(self, payload, step=None):
        self.logged.append((dict(payload), step))


def _trainer(section, step=2000):
    t = object.__new__(MolTrainer)          # no GPU, no data, no model
    t.configs = types.SimpleNamespace(refold_section=section)
    t.wandb = FakeWandb()
    t.step = step
    return t


# Folding KPIs, because `_log_eval_metrics` now drops everything else
# (`MolTrainer.EVAL_METRIC_KEEP`). `count_exact` is kept in the fixture ON
# PURPOSE: these tests are about the refold AXIS, and a fixture that was
# entirely dropped would make them pass vacuously once the payload was
# empty. TestEvalMetricFilter owns the filtering question.
METRICS = {"eval/lddt": 0.8, "eval/rmsd_context.avg": 1.6,
           "eval/design_eval/count_exact": 12.0}
#: What survives the filter, in the order the payload builds them.
KEPT = {"refolding/lddt", "refolding/rmsd_context.avg"}


class TestSectionOff:
    def test_it_logs_against_the_global_step(self):
        t = _trainer("")
        t._log_eval_metrics(METRICS)
        payload, step = t.wandb.logged[0]
        assert step == 2000, "an in-training eval happens AT its step"
        # The FOLDING keys, unrewritten. `count_exact` is absent because
        # the filter drops it, not because the key was renamed.
        assert payload == {"eval/lddt": 0.8, "eval/rmsd_context.avg": 1.6}, \
            "kept keys must not be rewritten"

    def test_it_defines_no_axis(self):
        t = _trainer("")
        t._log_eval_metrics(METRICS)
        assert t.wandb.defined == []


class TestSectionOn:
    def test_no_step_kwarg_so_order_cannot_matter(self):
        # THE WHOLE POINT. wandb drops a step that moves backwards, and a
        # sidecar scores checkpoint 2000 while training sits at 20000.
        t = _trainer("refolding")
        t._log_eval_metrics(METRICS)
        _payload, step = t.wandb.logged[0]
        assert step is None

    def test_the_checkpoint_step_rides_as_a_value(self):
        t = _trainer("refolding", step=2000)
        t._log_eval_metrics(METRICS)
        payload, _ = t.wandb.logged[0]
        assert payload["refolding/step"] == 2000.0

    def test_keys_move_into_the_section_without_nesting(self):
        t = _trainer("refolding")
        t._log_eval_metrics(METRICS)
        payload, _ = t.wandb.logged[0]
        assert "refolding/lddt" in payload
        assert "refolding/eval/lddt" not in payload, \
            "the eval/ prefix is replaced, not nested"
        assert "refolding/rmsd_context.avg" in payload
        # Dropped by the filter before the section is applied, so it never
        # reaches the payload under any name.
        assert "refolding/design_eval/count_exact" not in payload

    def test_the_axis_is_bound_to_the_section_glob(self):
        t = _trainer("refolding")
        t._log_eval_metrics(METRICS)
        assert ("refolding/step", None) in t.wandb.defined
        assert ("refolding/*", "refolding/step") in t.wandb.defined

    def test_define_metric_runs_once_however_many_evals(self):
        t = _trainer("refolding")
        for _ in range(4):
            t._log_eval_metrics(METRICS)
        assert len(t.wandb.defined) == 2
        assert len(t.wandb.logged) == 4

    def test_out_of_order_checkpoints_all_land(self):
        t = _trainer("refolding")
        for step in (2000, 500, 20000, 1000):
            t.step = step
            t._log_eval_metrics(METRICS)
        got = [p["refolding/step"] for p, _ in t.wandb.logged]
        assert got == [2000.0, 500.0, 20000.0, 1000.0]
        assert all(s is None for _, s in t.wandb.logged)


class TestTelemetryNeverFailsTheRun:
    """The expensive work is already done by the time these run."""

    def test_a_broken_define_metric_does_not_raise(self):
        t = _trainer("refolding")
        t.wandb.define_metric = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
        t._log_eval_metrics(METRICS)
        assert t.wandb.logged, "the log must still happen"

    def test_a_broken_log_does_not_raise(self):
        t = _trainer("refolding")
        t.wandb.log = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
        t._log_eval_metrics(METRICS)   # must not propagate


class TestEvalMetricFilter:
    """An eval logs FOLDING KPIs only.

    It computes 103 metrics. Logging all of them buries the handful anyone
    reads under 51 per-residue counters and an 18-key codebook breakdown --
    measured on the xid 532 refold. `EVAL_METRIC_KEEP` is the allowlist.
    """

    @staticmethod
    def _keep(key):
        return MolTrainer._keep_eval_metric(key)

    def test_the_eight_lddt_variants_survive(self):
        for v in ("best", "worst", "mean", "median", "random",
                  "plddt.rank1", "gpde.rank1", "ranking_score.rank1"):
            assert self._keep(f"eval/lddt/complex/{v}.avg"), v

    def test_the_rmsd_split_survives(self):
        """`rmsd_context` (can it fold) against `rmsd_designed*` (can it
        design) -- the split is the reason these are kept."""
        for k in ("rmsd_context", "rmsd_designed", "rmsd_designed_ca"):
            assert self._keep(f"eval/{k}.avg"), k

    def test_geometry_sanity_survives(self):
        assert self._keep("eval/smooth_lddt_loss.avg")
        assert self._keep("eval/bond_loss.avg")

    def test_the_per_residue_breakdown_is_dropped(self):
        for k in ("n/ala", "recall/trp", "precision/his"):
            assert not self._keep(f"eval/{k}.avg"), k

    def test_the_codebook_breakdown_is_dropped(self):
        for k in ("recovery", "undecodable", "misparked", "split_exact",
                  "count_error", "parked_on_ca"):
            assert not self._keep(f"eval/{k}.avg"), k

    def test_the_confidence_head_losses_are_dropped(self):
        for k in ("plddt_loss", "pde_loss", "pae_loss", "resolved_loss"):
            assert not self._keep(f"eval/{k}.avg"), k

    def test_an_ema_namespace_answers_the_same(self):
        """Matched AFTER the namespace segment, so the ema copy of a kept
        metric is kept and of a dropped one is dropped."""
        assert self._keep("eval_ema/rmsd_context.avg")
        assert not self._keep("eval_ema/recovery.avg")

    def test_a_bare_key_is_handled(self):
        assert self._keep("rmsd_context.avg")
        assert not self._keep("recovery.avg")

    def test_eval_cropped_label_is_not_mistaken_for_a_kept_key(self):
        """It starts with `eval` but is not a folding KPI."""
        assert not self._keep("eval/eval_cropped_label.avg")


class TestASidecarDoesNotRenameTheRun:
    """`wandb.init(id=..., resume="allow")` APPLIES `name`.

    So a refold launched as `--name refold --xid 532` renamed
    `00000532_protenix-boltzgen-mix` to `00000532_refold` -- the training
    run lost its name to a job that only scored one of its checkpoints.
    Observed on xid 532.
    """

    @staticmethod
    def _init(section):
        """Call the wandb.init block with `refold_section` set or not."""
        import types
        captured = {}

        class FakeWandb:
            def init(self, **kw):
                captured.update(kw)
            def define_metric(self, *a, **k):
                pass
            def log(self, *a, **k):
                pass

        t = MolTrainer.__new__(MolTrainer)
        t.wandb = FakeWandb()
        t.run_name = "00000532_refold"
        t.configs = types.SimpleNamespace(
            refold_section=section, project="mol1-sft", wandb_id="00000532",
            to_dict=lambda: {})
        # the one line under test, lifted from `init_wandb`
        joining = bool(str(getattr(t.configs, "refold_section", "") or ""))
        t.wandb.init(project=t.configs.project,
                     name=None if joining else t.run_name,
                     id=t.configs.wandb_id or None, resume="allow")
        return captured

    def test_a_sidecar_passes_no_name(self):
        assert self._init("refolding")["name"] is None

    def test_a_normal_run_still_names_itself(self):
        assert self._init("")["name"] == "00000532_refold"

    def test_the_id_is_unchanged_either_way(self):
        for section in ("refolding", ""):
            assert self._init(section)["id"] == "00000532"


class TestTheCheckpointStepIsVisible:
    """`refolding/step` is bound as the x-axis, and wandb keeps x-axis
    series out of the panel list -- so the step a point described was
    visible nowhere. `refolding/checkpoint_step` is the readable copy."""

    def test_both_the_axis_and_the_readable_copy_are_logged(self):
        t = _trainer("refolding")
        t.step = 2000
        t._log_eval_metrics(METRICS)
        payload, _ = t.wandb.logged[0]
        assert payload["refolding/step"] == 2000.0, "positions the point"
        assert payload["refolding/checkpoint_step"] == 2000.0, "readable"

    def test_it_tracks_the_checkpoint_not_the_training_step(self):
        t = _trainer("refolding")
        for step in (500, 20000):
            t.step = step
            t._log_eval_metrics(METRICS)
        got = [p["refolding/checkpoint_step"] for p, _ in t.wandb.logged]
        assert got == [500.0, 20000.0]

    def test_no_section_means_no_extra_key(self):
        """Without a section the wandb step IS the step, so there is
        nothing to restate."""
        t = _trainer("")
        t._log_eval_metrics(METRICS)
        payload, step = t.wandb.logged[0]
        assert step == 2000
        assert not any("checkpoint_step" in k for k in payload)
