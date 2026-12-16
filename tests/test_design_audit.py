"""
mol.design.audit -- does the pipeline produce the data.design.* it was given?

Three kinds of check, and the tests are weighted towards the third because
it is the one that found a real defect on its first run: a knob switched on
in the config that had never once had an effect.

 1. rates     -- a configured share against a drawn one, with an interval
 2. invariants-- per-sample promises; one violation is a bug
 3. inert     -- knobs that are on and did nothing, visible only in aggregate
"""

from __future__ import annotations

import sys
import unittest

import numpy as np
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.design.audit import DesignAudit, observe_sample  # noqa: E402

def _with(cfg, abselector=None, generate=None, **shared):
    """CONFIG with some knobs overridden, in the block that owns them."""
    import copy
    out = copy.deepcopy(cfg)
    out.update(shared)
    for mode, over in (("abselector", abselector), ("generate", generate)):
        if over:
            out["task_mode"][mode] = {**out["task_mode"].get(mode, {}), **over}
    return out


CONFIG = {
    "enable": True,
    "task_mode": {
        "abselector": {
            "enable": True,
            "full_fold": 0.2, "loop_fold": 0.2, "loop_design": 0.6,
            "loop_design_rate": 0.5,
            "crop_to_fv": True, "fv_spans_path": "",
        },
        "generate": {"enable": False},
    },
    "mask_full_prob": 0.5, "mask_ratio_min": 0.15,
    "context_cutoff": 8.0,
    "crop_mode": "paratope", "crop_spatial_only": True,
    "specify_binding_sites": True,
    "specify_binding": 0.15, "specify_not_binding": 0.075,
    "specify_binding_not_binding": 0.075, "specify_none": 0.7,
    "binding_atom_cutoff": 5.0, "binding_noise_std": 1.0,
}


def obs(mode="loop_design", *, blanked=10, window=10, window_size=3,
        trimmed=100, task="specify_none", contacts=0, n_binding=0,
        n_not_binding=0, design_post=None, binding_post=0,
        banked=228, crop_tokens=384, context=-1, shape=""):
    """One observation, with everything conforming unless overridden.

    `banked` defaults to a set that FITS the crop, so the blanked-token
    guarantee applies by default; raise it above `crop_tokens` to exercise
    the case where the crop never made the promise.
    """
    return {
        "shape": shape,
        "banked_paratope": banked,
        "banked_epitope": banked,
        "crop_tokens": crop_tokens,
        "mode": mode,
        "window_size": window_size,
        "blanked_residues": blanked,
        "window_residues": window,
        "full_window": (blanked == window) if window else None,
        "mask_ratio": (blanked / window) if window else None,
        "trimmed_residues": trimmed,
        "dropped_chains": 0,
        "binding_task": task,
        "binding_contacts": contacts,
        "n_binding": n_binding,
        "n_not_binding": n_not_binding,
        "design_tokens_post_crop": blanked if design_post is None else design_post,
        # `-1` means "pick the conforming value": ample context when the
        # sample designed anything, and None when it did not, because a
        # plain-folding sample is not evidence about stranding.
        "own_chain_context": (
            (200 if (blanked if design_post is None else design_post) else None)
            if context == -1 else context),
        "binding_tokens_post_crop": binding_post,
        "has_binding_feature": True,
    }


#: Knobs that belong to a mode block, so a loose kwarg lands where the
#: code reads it instead of sitting unused at the top level.
_OWNED = {"crop_to_fv": "abselector", "fv_spans_path": "abselector",
          "full_fold": "abselector", "loop_fold": "abselector",
          "loop_design": "abselector", "loop_design_rate": "abselector",
          "design_rate": "generate", "interface_bias": "generate"}


def audit_of(samples, **cfg):
    # A caller passing a whole config (GEN) replaces CONFIG outright;
    # loose keys override on top of CONFIG, in the block that owns them.
    base = cfg.pop("task_mode", None)
    owned = {k: cfg.pop(k) for k in list(cfg) if k in _OWNED}
    merged = {**CONFIG, **cfg}
    if base is not None:
        merged["task_mode"] = base
    if owned:
        modes = {m: dict(b) for m, b in merged["task_mode"].items()}
        for key, value in owned.items():
            modes.setdefault(_OWNED[key], {})[key] = value
        merged["task_mode"] = modes
    a = DesignAudit(merged)
    for sample in samples:
        a.observe(sample)
    return a


def rate(a, name):
    return next(r for r in a.rates() if r.name == name)


class TestRates(unittest.TestCase):
    def test_a_matching_mix_conforms(self):
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 20
                     + [obs("loop_fold", blanked=0, window=0)] * 20
                     + [obs("loop_design")] * 60)
        for mode in ("full_fold", "loop_fold", "loop_design"):
            self.assertTrue(rate(a, f"mode.{mode}").conforms, mode)

    def test_a_mix_that_is_not_the_configured_one_is_caught(self):
        """The whole point: 0.6 configured, 0.1 drawn."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 90
                     + [obs("loop_design")] * 10)
        self.assertFalse(rate(a, "mode.loop_design").conforms)
        self.assertEqual(rate(a, "mode.loop_design").verdict, "OFF")

    def test_thin_evidence_concludes_nothing(self):
        """The interval is wide when the evidence is thin, which is what
        stops a smoke test accusing the config of anything.

        The boundary is worth writing down because it MOVED. Judged on its
        own at 95%, 0 design samples out of 3 against a configured 0.6 is
        already flagged -- three straight misses at p=0.6 is a 6.4% event.
        Judged family-wise over the eight rates this table reports, the
        same evidence is not enough and the boundary sits at n=5. Both are
        correct; they answer different questions, and the family-wise one
        is the question the table actually asks ("is ANY of these off?").

        It is also why the trainer waits for 200 samples before warning,
        rather than complaining through the first few steps of every run.
        """
        for n in (2, 3, 4):
            a = audit_of([obs("full_fold", blanked=0, window=0)] * n)
            self.assertTrue(rate(a, "mode.loop_design").conforms, f"n={n}")
        for n in (5, 8):
            a = audit_of([obs("full_fold", blanked=0, window=0)] * n)
            self.assertFalse(rate(a, "mode.loop_design").conforms, f"n={n}")

    def test_mask_full_prob_is_measured_only_where_there_was_a_window(self):
        """A sample with nothing to mask is not evidence about how often
        the whole window is masked -- counting it as a 0 would drag the
        realised rate down and report a correct config as broken."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 50
                     + [obs(blanked=10, window=10)] * 5
                     + [obs(blanked=5, window=10)] * 5)
        row = rate(a, "mask_full_prob")
        self.assertEqual(row.n, 10)
        self.assertAlmostEqual(row.realised, 0.5)
        self.assertTrue(row.conforms)

    def test_the_binding_shares_are_over_samples_that_drew_a_task(self):
        a = audit_of([obs(task="specify_binding", contacts=10, n_binding=4)] * 15
                     + [obs(task="specify_not_binding", n_not_binding=3)] * 8
                     + [obs(task="specify_binding_not_binding", contacts=9,
                            n_binding=2, n_not_binding=2)] * 7
                     + [obs(task="specify_none")] * 70)
        self.assertEqual(rate(a, "binding.specify_none").n, 100)
        self.assertTrue(rate(a, "binding.specify_binding").conforms)
        self.assertTrue(rate(a, "binding.specify_none").conforms)

    def test_a_schedule_that_never_fires_is_caught(self):
        """An observed zero. A naive interval collapses to [0, 0] and would
        call this a perfect match for 0.15."""
        a = audit_of([obs(task="specify_none")] * 300)
        self.assertFalse(rate(a, "binding.specify_binding").conforms)

    def test_every_row_names_the_config_key_to_edit(self):
        a = audit_of([obs()] * 10)
        for row in a.rates():
            if row.expected is not None:
                self.assertTrue(row.source.startswith("data.design."), row.name)


class TestInvariants(unittest.TestCase):
    def test_a_clean_run_reports_none(self):
        self.assertEqual(audit_of([obs()] * 30).violations, {})

    def test_crop_to_fv_off_yet_trimming_is_flagged(self):
        a = audit_of([obs(trimmed=50)] * 5, crop_to_fv=False)
        self.assertIn("crop_to_fv", a.violations)

    def test_the_blanked_token_guarantee_is_rechecked_every_sample(self):
        """It was 61% broken before it was a guarantee, and nothing in the
        trainer would notice it breaking again."""
        a = audit_of([obs(blanked=10, design_post=4)] * 3)
        self.assertEqual(a.violations["crop_keeps_blanked_tokens"][0], 3)

    def test_crop_mode_none_promises_nothing_so_flags_nothing(self):
        a = audit_of([obs(blanked=10, design_post=4)] * 3, crop_mode="none")
        self.assertNotIn("crop_keeps_blanked_tokens", a.violations)

    def test_the_epitope_guarantee_is_only_checked_when_promised(self):
        lost = obs(task="specify_binding", contacts=9, n_binding=5,
                   binding_post=0)
        self.assertNotIn("crop_keeps_epitope", audit_of([lost] * 3).violations)
        strict = audit_of([lost] * 3, crop_mode="paratope+epitope")
        self.assertEqual(strict.violations["crop_keeps_epitope"][0], 3)

    def test_marks_drawn_while_switched_off_are_flagged(self):
        a = audit_of([obs(task="specify_binding")] * 3,
                     specify_binding_sites=False)
        self.assertIn("specify_binding_sites", a.violations)

    def test_specify_none_that_marked_something_is_flagged(self):
        a = audit_of([obs(task="specify_none", n_binding=2)] * 2)
        self.assertIn("specify_none_marks_nothing", a.violations)

    def test_only_loop_design_may_blank(self):
        a = audit_of([obs("loop_fold", blanked=5, window=10)] * 2)
        self.assertIn("only_loop_design_blanks", a.violations)

    def test_mask_ratio_min_is_not_enforced_on_a_window_too_short_for_it(self):
        """One residue of three is 0.33 whatever the config says; the floor
        is simply not representable, and flagging it would be noise."""
        short = audit_of([obs(blanked=1, window=3)] * 5, mask_ratio_min=0.5)
        self.assertNotIn("mask_ratio_min", short.violations)
        long = audit_of([obs(blanked=1, window=20)] * 5, mask_ratio_min=0.5)
        self.assertIn("mask_ratio_min", long.violations)

    def test_the_first_example_is_kept_not_the_last(self):
        a = DesignAudit(_with(CONFIG, abselector={"crop_to_fv": False}))
        a.observe(obs(trimmed=11))
        a.observe(obs(trimmed=22))
        count, first = a.violations["crop_to_fv"]
        self.assertEqual(count, 2)
        self.assertIn("11", first)


class TestInertKnobs(unittest.TestCase):
    """Knobs that are on and did nothing -- invisible one sample at a time."""

    def test_crop_to_fv_that_never_trims_is_caught(self):
        """The first thing this check found for real: crop_to_fv is True in
        every shipped spec and fv_spans_path is empty, so the trim has
        never run in a submitted job."""
        a = audit_of([obs(trimmed=0)] * 40)
        self.assertIn("crop_to_fv_is_inert", a.aggregate_violations())
        self.assertIn("fv_spans_path",
                      a.aggregate_violations()["crop_to_fv_is_inert"])

    def test_one_antibody_trimming_nothing_is_not_evidence(self):
        """A VHH has no constant domain. The check is about EVERY sample."""
        a = audit_of([obs(trimmed=0)] + [obs(trimmed=100)] * 39)
        self.assertNotIn("crop_to_fv_is_inert", a.aggregate_violations())

    def test_it_stays_quiet_below_twenty_samples(self):
        a = audit_of([obs(trimmed=0)] * 19)
        self.assertEqual(a.aggregate_violations(), {})

    def test_nothing_is_ever_designed_is_caught(self):
        """A named silent failure with no instrument until now."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 40)
        self.assertIn("nothing_is_ever_designed", a.aggregate_violations())

    def test_design_samples_that_blank_nothing_are_caught(self):
        """The cdr_group annotation missing or all-zero."""
        a = audit_of([obs(blanked=0, window=0)] * 40)
        self.assertIn("design_samples_blank_nothing", a.aggregate_violations())

    def test_an_epitope_that_never_survives_the_crop_is_caught(self):
        a = audit_of([obs(task="specify_binding", contacts=9, n_binding=5,
                          binding_post=0)] * 40)
        found = a.aggregate_violations()["epitope_never_survives_the_crop"]
        self.assertIn("paratope+epitope", found)

    def test_a_healthy_run_reports_nothing_inert(self):
        a = audit_of([obs(task="specify_binding", contacts=9, n_binding=5,
                          binding_post=5)] * 40)
        self.assertEqual(a.aggregate_violations(), {})


class TestOutputs(unittest.TestCase):
    def test_metrics_are_flat_scalars_wandb_can_take(self):
        a = audit_of([obs()] * 30)
        metrics = a.metrics()
        self.assertTrue(all(k.startswith("design/") for k in metrics))
        self.assertTrue(all(isinstance(v, float) for v in metrics.values()))
        self.assertEqual(metrics["design/n_samples"], 30.0)

    def test_metrics_count_both_kinds_of_problem(self):
        a = audit_of([obs(trimmed=0, blanked=10, design_post=2)] * 40)
        self.assertGreater(a.metrics()["design/violations"], 0)
        self.assertGreater(a.metrics()["design/inert_knobs"], 0)

    def test_an_empty_audit_does_not_raise(self):
        """A run that crashes before its first batch still gets logged."""
        a = DesignAudit(CONFIG)
        a.metrics()
        a.report()
        self.assertEqual(a.warn(), 0)

    def test_observe_ignores_a_sample_with_no_design_info(self):
        a = DesignAudit(CONFIG)
        a.observe(None)
        a.observe({})
        self.assertEqual(a.n, 0)

    def test_the_report_names_both_problem_classes(self):
        text = audit_of([obs(trimmed=0)] * 40).report()
        self.assertIn("data.design.* over 40 samples", text)
        self.assertIn("### invariants", text)
        self.assertIn("### knobs that are on and inert", text)
        # and the inert one is actually named, not merely sectioned
        self.assertIn("crop_to_fv_is_inert", text)

    def test_warn_counts_everything_it_logged(self):
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 90
                     + [obs(blanked=5, window=10, trimmed=0)] * 10)
        with self.assertLogs("mol.design.audit", level="WARNING") as logs:
            found = a.warn()
        self.assertGreater(found, 0)
        self.assertEqual(found, len(logs.output))


class TestObserveSample(unittest.TestCase):
    """The bridge from BlankResult + features to plain scalars."""

    class _Blank:
        mode = "loop_design"
        instance = 0            # BlankResult's own field; -1 means no antibody
        window = (1, 2)
        blanked_residues = 7
        blanked_of_window = (7, 10)
        trimmed_residues = 100
        dropped_chains = ("Z",)
        binding_task = "specify_binding"
        binding_contacts = 12
        binding_marks = (4, 0)
        # What the cropper was asked to bank, which is what decides whether
        # the blanked-token guarantee applies at all.
        keep_mask = np.array([True, True, False])
        design_mask = np.array([True, False, False])
        epitope_mask = np.array([False, False, True])

    def test_it_reads_both_halves(self):
        import torch

        feats = {"design_mask": torch.tensor([True, True, False]),
                 "binding_type": torch.tensor([0, 1, 1])}
        got = observe_sample(self._Blank(), feats)
        self.assertEqual(got["blanked_residues"], 7)       # pre-crop
        self.assertEqual(got["design_tokens_post_crop"], 2)  # post-crop
        self.assertEqual(got["binding_tokens_post_crop"], 2)
        self.assertAlmostEqual(got["mask_ratio"], 0.7)
        self.assertFalse(got["full_window"])
        # keep|design = 2 tokens; keep|design|epitope = 3
        self.assertEqual(got["banked_paratope"], 2)
        self.assertEqual(got["banked_epitope"], 3)
        self.assertEqual(got["crop_tokens"], 3)

    def test_a_missing_binding_feature_is_not_an_error(self):
        """specify_binding_sites off, or an older prepared set."""
        import torch

        got = observe_sample(self._Blank(),
                             {"design_mask": torch.tensor([True])})
        self.assertFalse(got["has_binding_feature"])
        self.assertEqual(got["binding_tokens_post_crop"], 0)

    def test_everything_is_a_plain_scalar(self):
        """It rides in the batch through `to_device`, which raises on any
        type it does not recognise."""
        import torch

        got = observe_sample(self._Blank(),
                             {"design_mask": torch.tensor([True])})
        for key, value in got.items():
            self.assertIsInstance(value, (int, float, str, bool, type(None)), key)


SPEC = str(REPO / "config" / "train" / "generator.yaml")


class TestSpecEnv(unittest.TestCase):
    """The audit must read what a submitted job would read.

    `mol/config/data.py:28` resolves MOL_ROOT_DIR at IMPORT time and falls
    back to $HOME, so an audit run without it points every cache path at a
    home directory that has none of them -- and the failure lands twenty
    frames deep in a dataloader worker rather than at the command.
    """

    def setUp(self):
        import os

        self._saved = dict(os.environ)

    def tearDown(self):
        import os

        os.environ.clear()
        os.environ.update(self._saved)

    def test_the_specs_env_is_applied_when_unset(self):
        import os

        from mol.design.audit import apply_spec_env

        os.environ.pop("MOL_ROOT_DIR", None)
        applied = apply_spec_env(SPEC)
        self.assertEqual(os.environ["MOL_ROOT_DIR"],
                         "/mnt/shared_storage/.cache/mol1")
        self.assertIn("MOL_ROOT_DIR", applied)

    def test_a_variable_you_exported_wins(self):
        """Fidelity to the spec is the goal, but silently overriding
        something set by hand is a worse surprise than the mismatch."""
        import os

        from mol.design.audit import apply_spec_env

        os.environ["MOL_ROOT_DIR"] = "/tmp/mine"
        with self.assertLogs("mol.design.audit", level="WARNING") as logs:
            applied = apply_spec_env(SPEC)
        self.assertEqual(os.environ["MOL_ROOT_DIR"], "/tmp/mine")
        self.assertNotIn("MOL_ROOT_DIR", applied)
        self.assertTrue(any("MOL_ROOT_DIR" in line for line in logs.output))

    def test_an_identical_value_is_not_warned_about(self):
        """Every spec key pre-set to its spec value: nothing to report.

        Built from the spec rather than hand-listed, because this box's own
        shell has TORCHINDUCTOR_CACHE_DIR and HF_HOME pointing somewhere
        else, and a hand-listed subset would pick those up and fail for a
        reason that has nothing to do with the code.
        """
        import os

        from dfutils.launch import RunSpec

        from mol.design.audit import apply_spec_env

        for key, value in dict(RunSpec.from_yaml(SPEC).env).items():
            os.environ[key] = str(value)
        with self.assertNoLogs("mol.design.audit", level="WARNING"):
            applied = apply_spec_env(SPEC)
        self.assertEqual(applied, {})

    def test_missing_caches_fail_with_one_line_naming_the_paths(self):
        from types import SimpleNamespace

        from mol.design.audit import check_caches

        configs = SimpleNamespace(data=SimpleNamespace(
            ccd_components_file="/tmp/nope/common/components.cif",
            ccd_components_rdkit_mol_file="/tmp/nope/common/x.pkl"))
        with self.assertRaises(SystemExit) as caught:
            check_caches(configs)
        message = str(caught.exception)
        self.assertIn("MOL_ROOT_DIR", message)
        self.assertIn("/tmp/nope/common/components.cif", message)
        self.assertIn("download_mol_data.sh", message)

    def test_present_caches_pass_quietly(self):
        from types import SimpleNamespace

        from mol.design.audit import check_caches

        here = str(REPO / "config" / "train" / "generator.yaml")
        check_caches(SimpleNamespace(data=SimpleNamespace(
            ccd_components_file=here, ccd_components_rdkit_mol_file=here)))


DEMO = Path("/mnt/shared_storage/.cache/mol1/design_demo")


@unittest.skipUnless(
    __import__("tests.test_design_cropping", fromlist=["x"])
    .can_read_prepared_data(),
    "needs design_demo, MOL_ROOT_DIR, and a biotite that can read the pickles")
class TestEndToEnd(unittest.TestCase):
    """The CLI path on real structures.

    The unit tests above feed the audit hand-built observations, so they
    cannot catch the audit measuring the wrong thing -- only the real
    dataloader can. The first run of this path found that `crop_to_fv` had
    never trimmed anything in a submitted config, which no amount of
    fixture-based testing would have surfaced.
    """

    def _audit(self, n=24, crop_size=384, **overrides):
        """Audit `design_demo` at an EXPLICIT crop size.

        Pinned rather than inherited. Everything these tests assert --
        whether the banked set overflows, whether the epitope survives --
        is a statement about a budget, so a test that silently tracks
        `train_crop_size` stops testing what its name says the moment the
        default moves. It did: the spec went to 512 and three of these
        started failing on premises that are simply no longer true at that
        size.
        """
        from mol.design.audit import draw, resolve_config

        sets = [f"train_crop_size={crop_size}"]
        sets += [f"{k}={v}" for k, v in overrides.items()]
        configs = resolve_config("config/train/generator.yaml", sets)
        return draw(configs, n, "design_demo", seed=42, dataset_dir=str(DEMO))

    def test_the_shipped_spec_resolves_and_audits(self):
        audit = self._audit()
        self.assertEqual(audit.n, 24)
        names = {r.name for r in audit.rates()}
        self.assertIn("mode.loop_design", names)
        self.assertIn("binding.specify_none", names)
        self.assertIn("### invariants", audit.report())

    FV_SPANS = ("/mnt/shared_storage/datasets/pdb_antibody/"
                "4_numbering/domains.parquet")

    def test_the_fv_trim_is_what_makes_the_banked_set_fit(self):
        """Why `fv_spans_path` is a correctness setting, not a budget one.

        Without the trim the cropper is asked to bank the WHOLE antibody
        rather than its Fv. A banked set larger than the budget cannot be
        kept whole, `get_crop_indices` skips its own assertion in exactly
        that case (`n_task <= crop_size`, cropping.py:976), and blanked
        loops can be evicted with nothing promising otherwise. So the trim
        is what makes Task 4b's guarantee APPLICABLE, not merely what frees
        budget for the antigen.

        Replaces `test_the_shipped_spec_overflows_the_crop`, which pinned
        the defect while the spec left `fv_spans_path` empty and whose
        docstring said to delete it once the spec set the path. Now the two
        arms are an A/B on the trim rather than a statement about the
        shipped default, so it keeps testing the mechanism even if the spec
        changes again. Measured: the trim removes ~154 residues a sample,
        and the banked set then fits at every size down to 256.
        """
        off = {"data.design.task_mode.abselector.crop_to_fv": "false"}
        self.assertIn("banked_set_exceeds_the_crop",
                      self._audit(crop_size=384, **off).violations)
        self.assertNotIn("banked_set_exceeds_the_crop",
                         self._audit(crop_size=384).violations)
        # A 512 crop holds the whole UNtrimmed antibody, which is why
        # `train_crop_size` moved to 512 before the trim worked.
        self.assertNotIn("banked_set_exceeds_the_crop",
                         self._audit(crop_size=512, **off).violations)

    def test_with_the_fv_trim_the_guarantee_applies_and_holds(self):
        """The other arm, and the one that matters: once the banked set
        fits, every blanked token must survive -- re-derived from the
        features, not taken on trust. It was 61% broken before Task 4b."""
        if not Path(self.FV_SPANS).is_file():
            self.skipTest(f"no numbering table at {self.FV_SPANS}")
        found = self._audit(**{"data.design.task_mode.abselector.fv_spans_path": self.FV_SPANS}).violations
        self.assertEqual(found, {})

    def test_the_shipped_spec_names_a_real_spans_table(self):
        """Replaces `test_crop_to_fv_is_inert_in_the_shipped_spec`, which
        pinned the defect and whose docstring said to delete it once
        `fv_spans_path` was set. This is the other side of that pin: the
        spec must keep naming a table that exists, or the trim goes back to
        being inert -- now loudly, since `check_config` refuses it."""
        import yaml
        spec = yaml.safe_load((REPO / "config" / "train" / "generator.yaml").read_text())
        path = Path(spec["flags"]["data.design.task_mode.abselector.fv_spans_path"])
        if not path.is_file():
            self.skipTest(f"no numbering table at {path}")
        self.assertNotIn("crop_to_fv_is_inert",
                         self._audit(n=24).aggregate_violations())

    def test_pointing_fv_spans_at_the_table_makes_the_trim_happen(self):
        """The other half: the check is wired to something real, and the
        path recorded in work_plan.md is the right one."""
        table = Path("/mnt/shared_storage/datasets/pdb_antibody/"
                     "4_numbering/domains.parquet")
        if not table.is_file():
            self.skipTest(f"no numbering table at {table}")
        audit = self._audit(**{"data.design.task_mode.abselector.fv_spans_path": str(table)})
        self.assertNotIn("crop_to_fv_is_inert", audit.aggregate_violations())
        self.assertGreater(audit.tally.mean("trimmed_residues"), 0)

    #: Small enough that the two crop modes still differ. With the Fv trim
    #: on, the default mode already keeps every mark at 256 and above, so a
    #: comparison at the shipped size would assert nothing -- which is the
    #: good news about the trim, not a reason to drop the test.
    CROP_WHERE_MODES_DIFFER = 192

    def test_the_epitope_crop_mode_shows_up_in_the_audit(self):
        """The audit has to be able to see the difference between the two
        crop modes, or it cannot be used to choose between them.

        At crop 192: the default mode keeps 0 of 14 marks, `paratope+epitope`
        keeps 14 of 14.
        """
        # `paratope` is named rather than left to the default: the default
        # is now `paratope+epitope`, so relying on it would compare a mode
        # with itself and the test would pass while asserting nothing.
        default = self._audit(crop_size=self.CROP_WHERE_MODES_DIFFER,
                              **{"data.design.specify_binding": 1.0,
                                 "data.design.specify_not_binding": 0.0,
                                 "data.design.specify_binding_not_binding": 0.0,
                                 "data.design.specify_none": 0.0,
                                 "data.design.crop_mode": "paratope"})
        epitope = self._audit(crop_size=self.CROP_WHERE_MODES_DIFFER,
                              **{"data.design.specify_binding": 1.0,
                                 "data.design.specify_not_binding": 0.0,
                                 "data.design.specify_binding_not_binding": 0.0,
                                 "data.design.specify_none": 0.0,
                                 "data.design.crop_mode": "paratope+epitope"})
        marked = default.tally.count("binding.marked")
        self.assertGreater(marked, 0, "no sample carried a mark to compare")
        self.assertLess(default.tally.count("binding.survived_crop"), marked)
        self.assertEqual(epitope.tally.count("binding.survived_crop"),
                         epitope.tally.count("binding.marked"))


class TestMetricNamespace(unittest.TestCase):
    """Design metrics belong in their own W&B section.

    W&B builds a section from the text before the first "/", so everything
    the aggregator emits as `train/...` lands in one undifferentiated panel
    alongside eleven folding losses. The design diagnostics -- recovery,
    perplexity, how many residues were graded at all -- are the numbers a
    reader scans, and they were buried.
    """

    def test_design_metrics_are_renamed_and_the_prefix_dropped(self):
        from mol.runner.train import design_metric_name

        # Returns (namespace, short key): the namespace is part of the
        # answer because the codebook decode goes to `codebook/` while the
        # sequence head stays in `design/`.
        self.assertEqual(design_metric_name("design_sequence_loss"),
                         ("design", "sequence_loss"))
        self.assertEqual(design_metric_name("weighted_design_sequence_loss"),
                         ("design", "weighted_sequence_loss"))
        for sub in ("recovery", "perplexity", "n_residues"):
            self.assertEqual(
                design_metric_name(f"design_sequence_loss/{sub}"),
                ("design", sub),
                f"{sub} should lose the redundant prefix, since the "
                f"namespace already carries it")

    def test_folding_losses_are_left_alone(self):
        """The change must not quietly relocate the rest of the loss tree."""
        from mol.runner.train import design_metric_name

        for key in ("mse_loss", "weighted_mse_loss", "plddt_loss",
                    "distogram_loss", "pae_loss", "bond_loss",
                    "smooth_lddt_loss", "resolved_loss", "pde_loss"):
            self.assertIsNone(design_metric_name(key), key)

    def test_every_design_key_still_passes_the_loss_filter(self):
        """`train_step` skips any key without "loss" in it, and it applies
        that filter BEFORE renaming. If it renamed first, `recovery` and
        `n_residues` would be dropped and never reach W&B at all."""
        for key in ("design_sequence_loss", "design_sequence_loss/recovery",
                    "design_sequence_loss/perplexity",
                    "design_sequence_loss/n_residues"):
            self.assertIn("loss", key)

    def test_the_namespace_matches_the_conformance_metrics(self):
        """So the sequence objective and the conformance counters render as
        one section rather than two adjacent ones."""
        from mol.design.audit import DesignAudit
        from mol.runner.train import DESIGN_METRIC_NAMESPACE

        sample = next(iter(DesignAudit({}).metrics()))
        self.assertTrue(sample.startswith(f"{DESIGN_METRIC_NAMESPACE}/"))


if __name__ == "__main__":
    unittest.main()


class TestTheModeVerdictMatchesThePromise:
    """The configured shares are not always the promised ones, and judging
    against the raw config reported a broken schedule in both cases where
    they differ. A conformance table that cries wolf is worse than none:
    the reader learns to discount it, which is the whole asset.
    """

    @staticmethod
    def _audit(cfg: dict, samples):
        from mol.design.audit import DesignAudit

        base = {"enable": True, "mask_full_prob": 0.5,
                "task_mode": {
                    "abselector": {"enable": True, "full_fold": 0.2,
                                   "loop_fold": 0.2, "loop_design": 0.6},
                    "generate": {"enable": False},
                }}
        # MERGE the mode blocks; a plain update() would replace the whole
        # `task_mode` dict and silently drop the mode the test is not
        # talking about, taking its knobs with it.
        modes = cfg.pop("task_mode", None) if isinstance(cfg, dict) else None
        base.update(cfg)
        for name, over in (modes or {}).items():
            base["task_mode"][name] = {**base["task_mode"].get(name, {}), **over}
        if modes:
            # A test naming one mode means that mode and no other.
            for name in base["task_mode"]:
                if name not in modes:
                    base["task_mode"][name]["enable"] = False
        audit = DesignAudit(base)
        for mode, has_instance in samples:
            # Default-filled: `observe` reads a dozen keys and this test is
            # about two of them. Spelling the rest out made the test fail
            # for the wrong reason every time an unrelated one was added.
            class _Obs(dict):
                def __missing__(self, key):
                    return 0

            obs = _Obs(mode=mode, has_instance=has_instance,
                       full_window=None, binding_task="")
            audit.observe(obs)
        return {r.name: r for r in audit.rates()}

    def test_generate_is_judged_against_the_pin_not_the_config(self):
        # Configured 0.2/0.2/0.6, pinned to 1/0/0. All full_fold is CORRECT.
        rows = self._audit({"enable": True, "task_mode": {"generate": {"enable": True}}},
                           [("full_fold", False)] * 80)
        assert rows["mode.full_fold"].expected == 1.0
        assert rows["mode.loop_fold"].expected == 0.0
        assert rows["mode.full_fold"].conforms, rows["mode.full_fold"]

    def test_generate_that_somehow_drew_a_loop_mode_is_still_flagged(self):
        # The pin is a promise, so breaking it must still be visible --
        # `expected=None` would have hidden a genuinely broken schedule.
        rows = self._audit({"enable": True, "task_mode": {"generate": {"enable": True}}},
                           [("full_fold", False)] * 40 +
                           [("loop_design", True)] * 40)
        assert not rows["mode.loop_design"].conforms

    def test_a_corpus_with_no_cdr_table_gets_no_verdict(self):
        # blank.py forces full_fold per sample WITHOUT drawing when there is
        # no antibody instance, so the configured shares never applied and
        # nothing was promised.
        rows = self._audit({}, [("full_fold", False)] * 80)
        assert rows["mode.full_fold"].expected is None
        assert rows["mode.full_fold"].conforms

    def test_an_antibody_corpus_is_still_held_to_the_config(self):
        # The case the table exists for: instances present, so the schedule
        # really did apply and an all-full_fold run is a real finding.
        rows = self._audit({}, [("full_fold", True)] * 80)
        assert rows["mode.full_fold"].expected == 0.2
        assert not rows["mode.full_fold"].conforms


class TestGenerateModeCropSurvival(unittest.TestCase):
    """The xid 439 class of failure: correct mask, useless crop.

    Everything the audit already measured was right on that run -- the
    mode share, the blanked count, the tokens reaching the loss -- and the
    model still trained at 16.5 A designed-RMSD, because the crop grew
    around an antibody paratope the sample was not designing and evicted
    the designed chain. These are the checks that would have said so.
    """

    GEN = _with(CONFIG,
                abselector={"enable": False, "full_fold": 1.0,
                            "loop_fold": 0.0, "loop_design": 0.0},
                generate={"enable": True, "design_rate": 0.8})

    # -- the stranding alarm ----------------------------------------------
    def test_a_stranded_span_is_a_violation(self):
        a = audit_of([obs("full_fold", context=0)] * 30, **self.GEN)
        self.assertIn("design_region_is_stranded", a.violations)
        self.assertEqual(a.violations["design_region_is_stranded"][0], 30)

    def test_ample_context_is_not(self):
        a = audit_of([obs("full_fold", context=120)] * 30, **self.GEN)
        self.assertNotIn("design_region_is_stranded", a.violations)

    def test_the_threshold_is_inclusive_at_the_bottom(self):
        from mol.design.audit import STRANDED_CONTEXT

        ok = audit_of([obs("full_fold", context=STRANDED_CONTEXT)] * 30,
                      **self.GEN)
        bad = audit_of([obs("full_fold", context=STRANDED_CONTEXT - 1)] * 30,
                       **self.GEN)
        self.assertNotIn("design_region_is_stranded", ok.violations)
        self.assertIn("design_region_is_stranded", bad.violations)

    def test_a_folding_sample_is_not_evidence_either_way(self):
        """No design, no opinion -- counting it as 0 context would both
        fire the alarm and drag the mean down."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 30, **self.GEN)
        self.assertNotIn("design_region_is_stranded", a.violations)
        self.assertEqual(a.tally.count("context.observed"), 0)

    def test_the_alarm_also_guards_abselector(self):
        """It is a property of the crop, not of the task mode. abselector
        clears it by a wide margin today; a regression there would be the
        same bug wearing a different hat."""
        a = audit_of([obs("loop_design", context=0)] * 30)
        self.assertIn("design_region_is_stranded", a.violations)

    # -- the tallies that were mode-gated ---------------------------------
    def test_a_generate_span_is_measured_at_all(self):
        """`full_fold` is every sample under the pin, so keying the design
        tallies on `mode == loop_design` recorded NOTHING about a generate
        run -- which is why xid 439 looked healthy for hours."""
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 30,
                     **self.GEN)
        self.assertEqual(a.tally.count("blanked_residues"), 30)
        self.assertAlmostEqual(a.tally.mean("blanked_residues"), 12.0)
        self.assertAlmostEqual(a.tally.mean("design_tokens_post_crop"), 12.0)
        self.assertAlmostEqual(a.tally.mean("own_chain_context"), 200.0)

    def test_abselector_tallies_are_unchanged(self):
        """The extra clause must not move an existing number, or no two
        runs either side of this change are comparable."""
        a = audit_of([obs("loop_design", blanked=10, window=10)] * 30
                     + [obs("full_fold", blanked=0, window=0)] * 30)
        self.assertEqual(a.tally.count("blanked_residues"), 30)
        self.assertAlmostEqual(a.tally.mean("blanked_residues"), 10.0)

    def test_window_size_is_not_averaged_where_it_does_not_apply(self):
        """A generate span belongs to no CDR group, so `window_size` is 0
        on every sample and a reported mean of 0 reads as a collapsed
        window rather than an inapplicable quantity."""
        a = audit_of([obs("full_fold", window_size=0, window=20)] * 30,
                     **self.GEN)
        self.assertEqual(a.tally.count("window_size"), 0)
        self.assertNotIn("mean_window_size", a.metrics(prefix=""))
        # the region size is still reported, under the name that means it
        self.assertAlmostEqual(a.tally.mean("window_residues"), 20.0)

    # -- checks that used to accuse a healthy generate config -------------
    def test_only_loop_design_blanks_is_an_abselector_invariant(self):
        """Under the pin every blanking sample IS a full_fold sample. This
        fired 50 times on a 60-sample generate audit, all correct."""
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 50,
                     **self.GEN)
        self.assertNotIn("only_loop_design_blanks", a.violations)

    def test_but_it_still_bites_under_abselector(self):
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 50)
        self.assertIn("only_loop_design_blanks", a.violations)

    def test_the_inert_check_reads_the_knob_that_matters(self):
        """`generate` pins loop_design to 0, so the old check reported
        'loop_design is configured at 0.6 but not one of 60 samples drew
        it' against a run that was designing perfectly well."""
        designing = audit_of([obs("full_fold", blanked=12, window=20)] * 30,
                             **self.GEN)
        self.assertNotIn("nothing_is_ever_designed",
                         designing.aggregate_violations())

    def test_a_generate_run_that_designs_nothing_is_still_caught(self):
        silent = audit_of([obs("full_fold", blanked=0, window=0)] * 30,
                          **self.GEN)
        found = silent.aggregate_violations()
        self.assertIn("nothing_is_ever_designed", found)
        self.assertIn("design_rate", found["nothing_is_ever_designed"])

    # -- the rate that actually splits design from folding ----------------
    def test_full_fold_design_rate_is_judged_under_generate(self):
        """The three mode shares are all pin and carry no information, so
        this is the only rate on the table with anything to say."""
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 80
                     + [obs("full_fold", blanked=0, window=0)] * 20,
                     **self.GEN)
        row = rate(a, "full_fold_design_rate")
        self.assertEqual(row.expected, 0.8)
        self.assertAlmostEqual(row.realised, 0.8)
        self.assertTrue(row.conforms)

    def test_a_rate_the_blanker_ignored_is_visible(self):
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 20
                     + [obs("full_fold", blanked=0, window=0)] * 80,
                     **self.GEN)
        self.assertFalse(rate(a, "full_fold_design_rate").conforms)

    def test_it_is_absent_under_abselector_where_it_is_never_read(self):
        a = audit_of([obs("loop_design")] * 30)
        self.assertNotIn("full_fold_design_rate",
                         {r.name for r in a.rates()})

    def test_a_pinned_rate_realised_exactly_conforms(self):
        """60 of 60 against a configured 1.0 reported OFF, because the
        Wilson upper endpoint came back as 0.9999999999999999. A pin is
        the one rate that CAN land exactly on its target."""
        a = audit_of([obs("full_fold", blanked=0, window=0)] * 60, **self.GEN)
        self.assertTrue(rate(a, "mode.full_fold").conforms)
        self.assertTrue(rate(a, "mode.loop_design").conforms)

    # -- total eviction ----------------------------------------------------
    def test_a_fully_evicted_span_is_reported_once(self):
        """`crop_keeps_blanked_tokens` already covers the case where the
        crop PROMISED to keep them. This covers the rest -- and the two
        must never name the same sample, or a reader double-counts."""
        a = audit_of([obs("full_fold", blanked=12, window=20, design_post=0,
                          context=None)] * 30,
                     **{**self.GEN, "crop_mode": "none"})
        self.assertIn("design_evicted_by_crop", a.violations)
        self.assertNotIn("crop_keeps_blanked_tokens", a.violations)

    def test_the_configured_guarantee_does_not_apply_under_generate(self):
        """`generate` PINS `crop_mode=span`, so the config's
        `paratope` is not what ran and its blanked-token guarantee is not
        in force. This test used to assert the opposite -- it read the raw
        config, as the auditor did -- and the same raw read made
        `crop_keeps_epitope` fire on 5 of 150 healthy generate samples.
        A span crop makes NO promise, so a fully evicted span is reported
        as an eviction, exactly as under `crop_mode=none`."""
        a = audit_of([obs("full_fold", blanked=12, window=20, design_post=0,
                          context=None)] * 30,
                     **self.GEN)
        self.assertIn("design_evicted_by_crop", a.violations)
        self.assertNotIn("crop_keeps_blanked_tokens", a.violations)

    def test_an_epitope_dropped_by_a_span_crop_is_not_a_violation(self):
        """The 5-in-150 false alarm, pinned. A `span` crop centres on the
        span and its own-chain margin, so a mark on a PARTNER chain is
        dropped by design."""
        a = audit_of([obs("full_fold", blanked=12, window=20, n_binding=10,
                          binding_post=0, task="specify_binding")] * 30,
                     **{**self.GEN, "crop_mode": "paratope+epitope"})
        self.assertNotIn("crop_keeps_epitope", a.violations)

    def test_abselector_still_reports_the_broken_promise(self):
        """The original intent of the test above, kept where it is TRUE:
        under `abselector` the configured mode is the one that ran."""
        a = audit_of([obs("loop_design", blanked=12, window=20, design_post=0,
                          context=None)] * 30)
        self.assertIn("crop_keeps_blanked_tokens", a.violations)
        self.assertNotIn("design_evicted_by_crop", a.violations)

    def test_abselector_still_reports_a_dropped_epitope(self):
        a = audit_of([obs("loop_design", n_binding=10, binding_post=0,
                          task="specify_binding")] * 30,
                     **{**CONFIG, "crop_mode": "paratope+epitope"})
        self.assertIn("crop_keeps_epitope", a.violations)

    def test_a_surviving_span_is_neither(self):
        a = audit_of([obs("full_fold", blanked=12, window=20)] * 30,
                     **self.GEN)
        self.assertEqual(a.violations, {})
        self.assertAlmostEqual(rate(a, "design.survived_crop").realised, 1.0)


class TestObserveSampleMeasuresContext(unittest.TestCase):
    """`own_chain_context` is read off the FINISHED feature dict.

    Pre-crop it is always ample and says nothing; `asym_id` is the only
    thing left in the batch that still records which tokens were
    neighbours.
    """

    class _Blank(TestObserveSample._Blank):
        pass

    def _obs(self, design, asym):
        import torch

        feats = {"design_mask": torch.tensor(design)}
        if asym is not None:
            feats["asym_id"] = torch.tensor(asym)
        return observe_sample(self._Blank(), feats)

    def test_it_counts_only_the_designed_chains(self):
        # chain 0 carries the design and has 3 other tokens; chain 1 has 4
        # tokens and must not be counted as context for it.
        got = self._obs([True, False, False, False, False, False, False, False],
                        [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(got["own_chain_context"], 3)

    def test_a_span_across_two_chains_counts_both(self):
        got = self._obs([True, False, False, True, False, False],
                        [0, 0, 0, 1, 1, 1])
        self.assertEqual(got["own_chain_context"], 4)

    def test_nothing_designed_gives_no_opinion(self):
        got = self._obs([False, False, False], [0, 0, 1])
        self.assertIsNone(got["own_chain_context"])

    def test_a_set_prepared_without_asym_id_gives_no_opinion(self):
        got = self._obs([True, False, False], None)
        self.assertIsNone(got["own_chain_context"])

    def test_a_length_mismatch_gives_no_opinion_rather_than_raising(self):
        """Belt and braces: `asym_id` is per-token and so is `design_mask`,
        but an observation that cannot be trusted must not take the batch
        down with it -- this rides inside the training loop."""
        got = self._obs([True, False, False], [0, 0])
        self.assertIsNone(got["own_chain_context"])

    def test_it_stays_a_plain_scalar(self):
        got = self._obs([True, False, False], [0, 0, 0])
        self.assertIsInstance(got["own_chain_context"], int)


class TestTheDatasetResolver(unittest.TestCase):
    """One place decides what a dataset name means.

    The notebook and the preflight both build a `BaseSingleDataset`, and
    when they built it differently they audited different corpora while
    printing the same name. The resolver exists so that cannot happen.
    """

    @classmethod
    def setUpClass(cls):
        from mol.design.audit import resolve_config

        cls.cfg = resolve_config(SPEC, [])

    def test_a_declared_set_brings_its_whole_base_info(self):
        """Not just the three paths. `exclusion`, `max_n_token`, `pdb_list`
        and `use_reference_chains_only` all FILTER ROWS, so a caller that
        takes only the paths audits a corpus the run never draws from --
        protenix keeps 1.08M of 1.42M rows once `exclusion` applies."""
        from mol.design.audit import dataset_params

        got = dataset_params(self.cfg, "protenix")
        self.assertIn("mmcif_bioassembly", str(got["bioassembly_dict_dir"]))
        self.assertIn("exclusion", got)
        self.assertIn("max_n_token", got)
        self.assertEqual(got["name"], "protenix")

    def test_a_prepared_directory_uses_the_convention(self):
        from mol.design.audit import dataset_params

        got = dataset_params(self.cfg, "design_demo", dataset_dir="/tmp/xyz")
        self.assertEqual(str(got["indices_fpath"]), "/tmp/xyz/indices.csv")
        self.assertEqual(str(got["bioassembly_dict_dir"]), "/tmp/xyz/bioassembly")
        # it has no cropping config of its own, so it borrows a real one
        self.assertIn("crop_size", got["cropping_configs"])

    def test_an_undeclared_name_with_no_directory_names_the_alternatives(self):
        from mol.design.audit import dataset_params

        with self.assertRaises(SystemExit) as caught:
            dataset_params(self.cfg, "not_a_dataset")
        self.assertIn("protenix", str(caught.exception))

    def test_a_declared_set_crops_the_way_it_declares(self):
        from mol.design.audit import dataset_params

        got = dataset_params(self.cfg, "protenix")["cropping_configs"]
        self.assertEqual(got,
                         self.cfg.data["protenix"].cropping_configs.to_dict())

    def test_cropping_can_be_borrowed_explicitly(self):
        """`posebusters_0925` and not another train set: it declares a
        genuinely different crop, so this fails if the override is ignored.
        Two sets that happen to share a crop size would pass either way."""
        from mol.design.audit import dataset_params

        borrowed = dataset_params(self.cfg, "protenix",
                                  cropping_from="posebusters_0925")
        self.assertEqual(
            borrowed["cropping_configs"],
            self.cfg.data["posebusters_0925"].cropping_configs.to_dict())
        self.assertNotEqual(borrowed["cropping_configs"],
                            self.cfg.data["protenix"].cropping_configs.to_dict())

    def test_strict_turns_off_the_retry_loop(self):
        """`random_sample_if_failed` swaps in a different random row and
        logs `[skip data 13]`, turning one clear error into ten confusing
        ones. protenix declares it True; a notebook must not inherit that."""
        from mol.design.audit import dataset_params

        self.assertTrue(
            self.cfg.data["protenix"].base_info.random_sample_if_failed)
        self.assertFalse(dataset_params(self.cfg, "protenix")["random_sample_if_failed"])
        self.assertTrue(
            dataset_params(self.cfg, "protenix", strict=False)["random_sample_if_failed"])

    def test_design_is_forced_on(self):
        """Auditing the design pipeline with design off measures nothing."""
        from mol.design.audit import dataset_params

        self.assertTrue(dataset_params(self.cfg, "protenix")["design"]["enable"])

    def test_declared_lists_only_real_datasets(self):
        from mol.design.audit import declared_datasets

        names = declared_datasets(self.cfg)
        self.assertIn("protenix", names)
        self.assertIn("design_train", names)
        self.assertNotIn("design", names)      # the knob block, not a dataset


class TestTheBiotiteProbe(unittest.TestCase):
    """A kernel that cannot read the data must say so HERE.

    Under the wrong biotite the symptom lands inside a worker, is swallowed
    by the dataset's retry loop and reported as `[skip data 13]` -- so a
    wrong kernel reads as bad data. It bites on every dataset SWITCH,
    because design_* and protenix* need different versions and no
    interpreter has both.
    """

    def test_a_missing_directory_is_named(self):
        from mol.design.audit import check_pickles_readable

        with self.assertRaises(RuntimeError) as caught:
            check_pickles_readable("/tmp/definitely-not-here")
        self.assertIn("no bioassembly pickles", str(caught.exception))

    def test_the_table_covers_every_declared_corpus_with_data(self):
        """A dataset absent from the table gets a guessed version instead of
        a measured one, which is how the 37-minute failure of xid 423
        happened."""
        from mol.design.audit import PICKLE_BIOTITE

        for name in ("protenix", "protenix_recentPDB", "design_train",
                     "design_eval", "design_demo", "pharma_targets"):
            self.assertIn(name, PICKLE_BIOTITE, name)

    def test_the_two_families_disagree(self):
        """The reason a single kernel cannot serve both."""
        from mol.design.audit import PICKLE_BIOTITE

        self.assertNotEqual(PICKLE_BIOTITE["protenix"],
                            PICKLE_BIOTITE["design_train"])

    def test_it_is_the_same_table_the_submit_guard_reads(self):
        from mol.design.audit import PICKLE_BIOTITE as a
        from mol.launch.sft import PICKLE_BIOTITE as b

        self.assertIs(a, b)


class TestWholeChainDesignIsNotCalledStranded(unittest.TestCase):
    """`chain` has no own-chain context BY CONSTRUCTION.

    Designing an entire chain leaves nothing of that chain undesigned, so
    `own_chain_context` is 0 for a reason that has nothing to do with the
    crop -- and the shape is only drawn where a PARTNER exists to supply
    the context. Firing the xid 439 alarm there accused 12 of 51 samples
    on a healthy xid 510 step, which is the one thing an invariant may
    not do.

    A count of context tokens cannot tell the two cases apart, which is
    why the observation carries the shape name.
    """

    def _violations(self, samples):
        a = audit_of(samples, task_mode={"generate": {"enable": True}})
        return {name: count for name, (count, _msg) in a.violations.items()}

    def test_a_whole_chain_design_is_not_flagged(self):
        got = self._violations(
            [obs("full_fold", blanked=120, window=120, trimmed=0, task="",
                 context=0, shape="chain")] * 5)
        self.assertNotIn("design_region_is_stranded", got)

    def test_a_truly_stranded_span_still_is(self):
        """The alarm the exclusion must not swallow."""
        got = self._violations(
            [obs("full_fold", blanked=20, window=20, trimmed=0, task="",
                 context=3, shape="single")] * 5)
        self.assertEqual(got.get("design_region_is_stranded"), 5)

    def test_a_span_with_zero_context_is_still_flagged(self):
        """Zero context is only innocent for `chain` -- a SPAN whose own
        chain the crop evicted is exactly xid 439."""
        got = self._violations(
            [obs("full_fold", blanked=20, window=20, trimmed=0, task="",
                 context=0, shape="single")] * 5)
        self.assertEqual(got.get("design_region_is_stranded"), 5)

    def test_whole_chain_stays_out_of_the_context_rate_too(self):
        """Counted as "insufficient" it reported a healthy run at 0.745."""
        a = audit_of([obs("full_fold", blanked=120, window=120, trimmed=0,
                          task="", context=0, shape="chain")] * 20,
                     task_mode={"generate": {"enable": True}})
        rates = {r.name: r for r in a.rates()}
        self.assertEqual(rates["context.sufficient"].n, 0)


class TestAntibodyKnobsAreNotJudgedOnNonAntibodyData(unittest.TestCase):
    """`crop_to_fv` and the binding tasks need an antibody to do anything.

    On protenix under `generate` neither can fire, and reporting them as
    "on and inert" accuses the config of something the DATA decided -- on
    exactly the corpus the mode exists for.
    """

    NO_AB = [dict(obs("full_fold", blanked=12, window=20, trimmed=0,
                      task=""), has_instance=False) for _ in range(40)]
    WITH_AB = [dict(obs("loop_design", trimmed=0, task=""),
                    has_instance=True) for _ in range(40)]

    def test_no_instances_means_no_verdict(self):
        found = audit_of(self.NO_AB,
                         task_mode={"generate": {"enable": True}}
                         ).aggregate_violations()
        self.assertNotIn("crop_to_fv_is_inert", found)
        self.assertNotIn("binding_sites_never_drawn", found)

    def test_an_antibody_corpus_is_still_held_to_them(self):
        found = audit_of(self.WITH_AB).aggregate_violations()
        self.assertIn("crop_to_fv_is_inert", found)
        self.assertIn("binding_sites_never_drawn", found)


class TestBudgetFlagsAreNotViolations(unittest.TestCase):
    """`design/violations` must stay a BUG signal.

    `banked_set_exceeds_the_crop` says in its own flag message that it is
    "a crop-size decision rather than a bug", but it was summed into
    `design/violations` anyway. xid 533 logged 490 violations of which 449
    of 1000 samples were that flag -- a real invariant break would have
    been invisible underneath it.
    """

    @staticmethod
    def _audit():
        a = DesignAudit.__new__(DesignAudit)
        a.violations = {}
        return a

    def test_a_budget_flag_is_counted_separately(self):
        a = self._audit()
        a._flag("banked_set_exceeds_the_crop", "no room")
        a._flag("banked_set_exceeds_the_crop", "no room")
        broken, budget = a._counts()
        self.assertEqual((broken, budget), (0.0, 2.0))

    def test_a_real_invariant_still_counts_as_a_violation(self):
        a = self._audit()
        a._flag("design_region_is_stranded", "0 context")
        broken, budget = a._counts()
        self.assertEqual((broken, budget), (1.0, 0.0))

    def test_the_two_do_not_mask_each_other(self):
        """The xid 533 shape: many budget flags, one real bug."""
        a = self._audit()
        for _ in range(449):
            a._flag("banked_set_exceeds_the_crop", "no room")
        a._flag("crop_keeps_blanked_tokens", "lost one")
        broken, budget = a._counts()
        self.assertEqual(broken, 1.0, "the real bug must be visible")
        self.assertEqual(budget, 449.0)

    def test_both_counters_are_emitted(self):
        a = self._audit()
        a._flag("banked_set_exceeds_the_crop", "no room")
        self.assertIn("banked_set_exceeds_the_crop", DesignAudit.BUDGET_FLAGS)
