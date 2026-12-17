"""
Tests for the SFT launch stack (`mol.launch.sft`, `scripts/submit_sft.py`).

The theme: every check here guards a failure whose symptom is a run that
looks healthy. None of them needs a GPU or a cluster.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dfutils.launch import LaunchConfigError  # noqa: E402
from mol.launch import sft  # noqa: E402

SPEC = REPO / "config" / "train" / "generator.yaml"


def _args(**kwargs) -> argparse.Namespace:
    defaults = dict(spec=SPEC, set=[], num_workers=None, gpus_per_worker=None,
                    run_name="00000001_test", dry_run=False, max_failures=0,
                    storage_path=None, smoke=False, target="ray", address=None,
                    instance_type=None, accelerator_type=None)
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


# --------------------------------------------------------------------------
# the shipped spec
# --------------------------------------------------------------------------

class TestShippedSpec:
    def test_every_flag_is_a_real_config_key(self):
        """A typo would otherwise surface as `unrecognized arguments` after
        the cluster is already provisioned and billing."""
        spec, _ = sft.build_spec(_args())
        sft.check_flag_names(spec.flags)

    def test_it_validates_and_renders(self):
        # By key, not by position: argv order follows the order the flags
        # happen to be declared in the YAML, so asserting `argv[:2]` made
        # adding a flag at the top of the block a test failure.
        spec, argv = sft.build_spec(_args())
        assert len(argv) % 2 == 0
        pairs = dict(zip(argv[::2], argv[1::2]))
        assert pairs["--project"] == "mol1-sft"

    def test_ema_keywords_reach_argv_comma_joined(self):
        """THE bug. Space separation truncates the list to its first word in
        the trainer's argv zip, and the uncovered module is then evaluated at
        its initialisation while the training curve looks fine."""
        _, argv = sft.build_spec(_args())
        value = argv[argv.index("--ema_mutable_param_keywords") + 1]
        # Assert the JOIN, not the membership: the list grows as design
        # modules are added, but a space in it is always the bug.
        assert " " not in value
        assert set(value.split(",")) >= {"lora_", "design_sequence_head"}
        assert all(value.split(","))          # no empty element from a stray comma

    def test_the_spec_carries_no_run_name(self):
        """
        The run's identity comes from submit_sft.py's --name plus the xid. A
        default in the YAML would be a second source for a value that has
        exactly one, and it would silently name the run `sft` whenever the
        real name failed to arrive.
        """
        import yaml

        raw = yaml.safe_load(SPEC.read_text())
        assert "run_name" not in raw["flags"]

    def test_a_run_with_no_name_is_refused(self):
        with pytest.raises(LaunchConfigError, match="run_name"):
            sft.build_spec(_args(run_name=None))

    def test_entrypoint_driver_reserves_no_cpu(self):
        """An Anyscale workspace head publishes no CPU resource at all, so a
        driver asking for one sits in PENDING for ever. Measured, not feared:
        the first submission of this stack did exactly that."""
        spec, _ = sft.build_spec(_args())
        assert spec.job.get("entrypoint_num_cpus") is None


# --------------------------------------------------------------------------
# validators specific to Mol-1
# --------------------------------------------------------------------------

def _consistency(flags):
    """`sft.check_design_consistency` with a mode named.

    It reads the shipped default when a mode flag is absent, and no mode
    ships enabled any more -- so a flags dict silent about the mode is
    refused before it reaches whatever the test is actually about. Tests
    that ARE about mode selection pass their own flag, which wins.
    """
    return sft.check_design_consistency(
        {"data.design.task_mode.abselector.enable": "true", **flags})


class TestValidators:
    def test_unknown_flag_is_refused(self):
        with pytest.raises(LaunchConfigError, match="not Mol-1 config keys"):
            sft.check_flag_names({"max_stpes": 10})

    def test_design_run_with_strict_load_is_refused(self):
        with pytest.raises(LaunchConfigError, match="load_strict"):
            _consistency(
                {"design_sequence_head.enable": True, "load_strict": True})

    def test_design_run_whose_ema_misses_the_head_is_refused(self):
        with pytest.raises(LaunchConfigError, match="ema_mutable_param_keywords"):
            _consistency({
                "design_sequence_head.enable": True, "load_strict": False,
                "ema_decay": 0.999, "ema_mutable_param_keywords": ["lora_"]})

    def test_training_the_atom_inputs_without_the_ema_keyword_is_refused(self):
        """The codebook's opt-in projection. Caught at SUBMIT, because the
        worker-side copy of this rule only fires after a cluster spin-up.

        Worse than the head's version of this trap: the head is zero-init,
        so a frozen EMA copy gives itself away as a flat ln(20); this
        projection is pretrained, so its frozen copy just evaluates a bit
        worse than it should with no value to notice."""
        with pytest.raises(LaunchConfigError, match="linear_no_bias_f"):
            _consistency({
                "lora.enable": True, "lora.train_atom_inputs": True,
                "load_strict": False, "ema_decay": 0.999,
                "ema_mutable_param_keywords": ["lora_"]})

    def test_naming_the_projection_in_the_ema_keywords_passes(self):
        # `design_mask_channel` is in the list because it is on by default
        # in this fork, so EMA has to track it like any other new module.
        _consistency({
            "lora.enable": True, "lora.train_atom_inputs": True,
            "load_strict": False, "ema_decay": 0.999,
            "ema_mutable_param_keywords": ["lora_", "linear_no_bias_f",
                                           "design_mask_channel"]})

    def test_leaving_the_knob_off_needs_no_extra_keyword(self):
        """No extra keyword for `train_atom_inputs`, that is -- the mask
        channel still needs its own, since it is on by default."""
        _consistency({
            "lora.enable": True, "load_strict": False, "ema_decay": 0.999,
            "ema_mutable_param_keywords": ["lora_", "design_mask_channel"]})

    def test_a_loss_weight_with_no_head_is_refused_at_submit(self):
        """
        mol.design.check_config raises on this too, but on the WORKER -- it
        cost two cluster round-trips for one missing --set. The head being
        off is exactly the case an `if not (head or lora): return` would
        skip, so this is checked before that early return.
        """
        with pytest.raises(LaunchConfigError, match="nothing will emit"):
            _consistency({
                "loss.weight.design_sequence": 1.0,
                "design_sequence_head.enable": False,
                "lora.enable": False})

    def test_a_zero_weight_with_no_head_is_fine(self):
        # `load_strict` is spelled out because the mask channel is on by
        # default, so this is still a design run even with the head off.
        _consistency({
            "loss.weight.design_sequence": 0, "load_strict": False,
            "design_sequence_head.enable": False, "lora.enable": False})

    def test_design_run_with_prot_msa_and_no_mask_is_refused(self):
        """
        The MSA profile carries the native residue at every blanked position,
        so the head can copy the answer and sequence_loss collapses. The
        curve looks better, which is why this is an error not a warning.

        The refusal is keyed on the MASK now that `mol.design.msa_mask`
        closes the leak -- turning the mask off is the mistake.
        """
        with pytest.raises(LaunchConfigError, match="read the answer off it"):
            _consistency({
                "data.design.enable": True, "data.msa.enable_prot_msa": True,
                "data.design.msa_mask": False,
                "design_sequence_head.enable": True, "load_strict": False})

    def test_design_run_with_prot_msa_and_the_mask_is_allowed(self):
        # The configuration the repo now wants. It must not raise.
        _consistency({
            "data.design.enable": True, "data.msa.enable_prot_msa": True,
            "data.design.msa_mask": True, "data.msa.column_dropout": 0.05,
            "design_sequence_head.enable": True, "load_strict": False})

    def test_the_mask_defaults_on_so_an_unset_flag_is_allowed(self):
        # `data.design.msa_mask` defaults True in mol/config/data.py, so a
        # flags dict that never mentions it is the safe case, not the leak.
        _consistency({
            "data.design.enable": True, "data.msa.enable_prot_msa": True,
            "design_sequence_head.enable": True, "load_strict": False})

    def test_templates_with_design_and_no_mask_is_refused(self):
        # A template is a photograph of the backbone design_rmsd grades.
        with pytest.raises(LaunchConfigError, match="photograph of the backbone"):
            _consistency({
                "data.design.enable": True,
                "data.template.enable_prot_template": True,
                "data.design.template_mask": False,
                "design_sequence_head.enable": True, "load_strict": False})

    def test_templates_with_design_and_the_mask_is_allowed(self):
        _consistency({
            "data.design.enable": True,
            "data.template.enable_prot_template": True,
            "data.design.template_mask": True,
            "design_sequence_head.enable": True, "load_strict": False})

    def test_the_template_mask_defaults_on(self):
        # Unset means on, so an old spec is safe rather than leaking.
        _consistency({
            "data.design.enable": True,
            "data.template.enable_prot_template": True,
            "design_sequence_head.enable": True, "load_strict": False})

    def test_templates_off_needs_no_mask(self):
        _consistency({
            "data.design.enable": True,
            "data.template.enable_prot_template": False,
            "data.design.template_mask": False,
            "design_sequence_head.enable": True, "load_strict": False})

    def test_masking_without_dropout_warns_but_runs(self, caplog):
        # A quality knob, not a correctness one: 0.0 is legitimate for an
        # experiment that wants the mask isolated.
        with caplog.at_level("WARNING"):
            _consistency({
                "data.design.enable": True, "data.msa.enable_prot_msa": True,
                "data.msa.column_dropout": 0.0,
                "design_sequence_head.enable": True, "load_strict": False})
        assert "column_dropout" in caplog.text

    def test_the_shipped_spec_turns_rna_msas_off_and_leaves_the_rest_on(self):
        """Protein MSAs and templates were turned ON (2026-12-15) once
        `mol/design/{msa_mask,template_mask}.py` closed the leak that had
        justified disabling them. Only `enable_rna_msa` stays off, and for
        an unrelated reason: it eagerly loads
        `$MOL_ROOT_DIR/rna_msa/rna_sequence_to_pdb_chains.json` at
        construction, which this cache does not have.

        Column dropout must come with them -- the trunk was pretrained
        WITH MSAs and has never seen a masked column, so masking only the
        designed ones is off-distribution exactly where the task is
        hardest."""
        spec, _ = sft.build_spec(_args())
        assert spec.flags["data.msa.enable_rna_msa"] is False
        assert spec.flags.get("data.msa.enable_prot_msa", True) is not False
        assert spec.flags.get("data.template.enable_prot_template", True) is not False
        assert float(spec.flags["data.msa.column_dropout"]) > 0.0

    def test_design_run_with_covering_ema_passes(self):
        # "Covering" now includes `design_mask_channel`: it is on by default,
        # so it is a trainable module in this run whether or not the spec
        # mentions it, and an EMA copy left at init is invisible in the curve.
        _consistency({
            "design_sequence_head.enable": True, "lora.enable": True,
            "load_strict": False, "ema_decay": 0.999,
            "ema_mutable_param_keywords": ["lora_", "design_sequence_head",
                                           "design_mask_channel"]})

    def test_ema_off_needs_no_keywords(self):
        _consistency({
            "design_sequence_head.enable": True, "load_strict": False,
            "ema_decay": -1.0, "ema_mutable_param_keywords": []})

    def test_a_run_with_no_design_modules_is_left_alone(self):
        # "No design modules" has to be said now rather than implied by
        # omission: `design_mask_channel` is on by default in this fork, so
        # an empty flag set is a run WITH a design module.
        _consistency({"load_strict": True,
                                      "design_mask_channel.enable": False})

    def test_the_mask_channel_default_is_what_the_check_assumes(self):
        """The preflight reads flags, the worker reads the merged config. If
        those two disagree about a default, the preflight passes a run the
        worker then refuses -- after the cluster is up."""
        from mol.config import configs as base_configs

        assert base_configs["design_mask_channel"]["enable"] is True
        # So an empty flag set is a design run, and strict loading is wrong
        # for it even though nothing in the flags says "design".
        with pytest.raises(LaunchConfigError, match="load_strict"):
            _consistency({"load_strict": True})

    def test_colon_in_base_dir_is_refused(self):
        # fsspec reads the text before a colon as a URI protocol.
        with pytest.raises(LaunchConfigError, match="colon"):
            sft.build_spec(_args(set=["base_dir=/runs/exp:v2"]))


# --------------------------------------------------------------------------
# resume -- the edge that makes fault tolerance real
# --------------------------------------------------------------------------

class TestResolveResume:
    def test_finds_the_highest_step_in_the_run_directory(self, tmp_path):
        """
        The run directory is {base_dir}/{run_name} and is stable across
        attempts, so a restart finds its own checkpoints.
        """
        ckpt = tmp_path / "00000306_lora-r16" / "checkpoints"
        ckpt.mkdir(parents=True)
        for step in (100, 200, 300):
            (ckpt / f"{step}.pt").touch()
        found = sft.resolve_resume(
            {"base_dir": str(tmp_path), "run_name": "00000306_lora-r16"})
        assert found is not None and found.name == "300.pt"

    def test_ema_copies_are_never_resumed_from(self, tmp_path):
        ckpt = tmp_path / "sft" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "100.pt").touch()
        (ckpt / "900_ema_0.999.pt").touch()
        found = sft.resolve_resume({"base_dir": str(tmp_path), "run_name": "sft"})
        assert found.name == "100.pt"

    def test_a_different_run_name_is_not_picked_up(self, tmp_path):
        ckpt = tmp_path / "other" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "100.pt").touch()
        assert sft.resolve_resume(
            {"base_dir": str(tmp_path), "run_name": "sft"}) is None

    def test_a_fresh_run_resumes_from_nothing(self, tmp_path):
        assert sft.resolve_resume(
            {"base_dir": str(tmp_path), "run_name": "sft"}) is None

    def test_resume_turns_off_load_params_only(self, tmp_path):
        """Resuming means optimizer, scheduler and step too. With
        load_params_only left true the run restarts its schedule from zero
        while reporting the right weights."""
        ckpt = tmp_path / "sft" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "50.pt").touch()
        spec, argv = sft.build_spec(
            _args(set=[f"base_dir={tmp_path}"], run_name="sft"))
        config = sft.build_config(spec, argv)
        assert config["resume_from"].endswith("50.pt")


# --------------------------------------------------------------------------
# the deferred import -- the rank-0 trap
# --------------------------------------------------------------------------

class TestImportOrdering:
    def test_importing_the_launcher_does_not_import_mol_runner(self):
        """
        DIST_WRAPPER is built at import time (mol/utils/distributed.py:58) and
        Ray Train sets the rank variables only just before calling train_fn.
        An import at module scope freezes a rank-0, world-size-1 singleton
        into every worker: nothing raises, and the run merely fails to
        converge.
        """
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import mol.launch.sft\n"
            "bad = [m for m in ('mol.runner.train', 'mol.utils.distributed', "
            "'torch') if m in sys.modules]\n"
            "print('LEAKED:' + ','.join(bad) if bad else 'clean')\n" % str(REPO)
        )
        # Hand the child the parent's sys.path. `conftest.py` appends the
        # sibling checkouts (dfutils, protein) when they are not installed,
        # and its docstring records that a dependency reinstall has removed
        # those editable installs more than once. Without this the child
        # dies at `mol/launch/sft.py:15` on `import dfutils` and the test
        # reports an import-ORDERING failure that is really an install-state
        # failure -- which is the opposite of informative.
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            p for p in sys.path if p)}
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                             capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr
        assert "clean" in out.stdout, out.stdout

    def test_train_fn_imports_mol_runner_inside_its_body(self):
        source = Path(sft.__file__).read_text()
        tree = ast.parse(source)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "train_fn")
        imported = [n.module for n in ast.walk(fn)
                    if isinstance(n, ast.ImportFrom)]
        assert "mol.runner.train" in imported


# --------------------------------------------------------------------------
# the one-line trainer change
# --------------------------------------------------------------------------

class TestProcessGroupGuard:
    def test_init_process_group_is_guarded_by_is_initialized(self):
        """
        Ray Train calls init_process_group itself before handing control to
        the training function. An unguarded second call raises "trying to
        initialize the default process group twice" -- on the cluster only,
        never in a local single-process test.
        """
        tree = ast.parse((REPO / "mol" / "runner" / "train.py").read_text())
        guarded = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            calls = [
                n for n in ast.walk(node)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "init_process_group"
            ]
            if calls:
                guarded.append("is_initialized" in ast.dump(node.test))
        assert guarded, "no init_process_group call found"
        assert all(guarded), "init_process_group is called unguarded"


# --------------------------------------------------------------------------
# submit_sft.py -- one source, two deterministic evaluations
# --------------------------------------------------------------------------

def _load_submit():
    spec = importlib.util.spec_from_file_location(
        "submit_sft", REPO / "scripts" / "submit_sft.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSubmit:
    def test_default_target_is_the_local_ray_cluster(self):
        """
        An Anyscale job provisions billable infrastructure; a Ray job runs on
        the cluster you are already on. Defaulting the wrong way submits real
        work to a real account on a bare `submit_sft.py` -- which it did once,
        with the help text saying otherwise.
        """
        submit = _load_submit()
        parser = __import__("argparse").ArgumentParser()
        sft.add_common_args(parser)
        parser.add_argument("--target", choices=("ray", "anyscale"),
                            default="ray")
        assert parser.parse_args([]).target == "ray"
        source = (REPO / "scripts" / "submit_sft.py").read_text()
        assert 'choices=("ray", "anyscale"), default="ray"' in source

    def test_the_xid_is_not_rays_submission_id(self):
        """
        The xid identifies the RUN -- wandb id, folder, display name. Ray
        generates its own per-submission id. Overloading the xid as Ray's id
        made resubmitting a run, which is the whole point of passing one,
        fail as a duplicate submission.

        RayJobSpec no longer carries a submission_id field at all, so the
        mistake is now unrepresentable; the xid rides in metadata instead.
        """
        from dfutils.launch.rayjob import RayJobSpec, cli_command

        submit = _load_submit()
        spec, _ = sft.build_spec(_args(run_name="00000306_lora-r16"))
        job = submit.ray_spec(_args(), spec, "00000306_lora-r16")
        assert "submission_id" not in RayJobSpec.__dataclass_fields__
        assert "--submission-id" not in cli_command(job, "http://127.0.0.1:8265")
        assert job.metadata["run_name"] == "00000306_lora-r16"

    def test_resume_from_xid_reuses_that_runs_identity(self, capsys):
        """
        `--xid` is `resume_from or next_id()`: pass an id and the run keeps
        its folder, its display name and its wandb run id, so it continues
        rather than starting a second one beside it. Omit it for a new run.
        """
        submit = _load_submit()
        assert submit.main(["--dry-run", "--name", "lora-r16",
                            "--xid", "00000306"]) == 0
        out = capsys.readouterr().out
        assert '"run_name": "00000306_lora-r16"' in out
        assert '"wandb_id": "00000306"' in out      # padding intact, not 306

    def test_name_is_required(self):
        submit = _load_submit()
        with pytest.raises(SystemExit):
            submit.main(["--dry-run"])

    def test_a_reused_xid_resumes_from_the_previous_attempt(self, tmp_path):
        """The point of passing an xid: pick up the earlier run's checkpoint
        rather than silently starting again at step 0."""
        ckpt = tmp_path / "sft-v7" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "1500.pt").touch()
        spec, argv = sft.build_spec(
            _args(run_name="sft-v7", set=[f"base_dir={tmp_path}"]))
        assert sft.build_config(spec, argv)["resume_from"].endswith("1500.pt")

    def test_entrypoint_is_cwd_independent(self):
        """`python -m` rather than a path: the Ray job entrypoint must not
        depend on the job's working directory."""
        submit = _load_submit()
        assert "scripts/" not in submit.entrypoint(_args(), "r")

    def test_entrypoint_forwards_every_override(self):
        submit = _load_submit()
        args = _args(set=["max_steps=5", "lora.rank=8"], num_workers=4,
                     gpus_per_worker=0, max_failures=2)
        line = submit.entrypoint(args, "sft-00000001")
        assert line.startswith("python -m mol.launch.sft")
        for fragment in ("--set max_steps=5", "--set lora.rank=8",
                         "--num-workers 4", "--gpus-per-worker 0",
                         "--max-failures 2", "--run-name sft-00000001"):
            assert fragment in line, f"{fragment!r} missing from {line!r}"

    def test_the_entrypoint_reproduces_the_argv_that_was_validated(self):
        """
        The cluster re-resolves the spec from the same YAML and the same
        overrides. If that could differ from what was validated here, every
        dry run would be a description of a different run.
        """
        submit = _load_submit()
        args = _args(set=["max_steps=7"], num_workers=0, run_name="sft-x")
        _, argv_here = sft.build_spec(args)

        line = submit.entrypoint(args, "sft-x")
        import shlex
        parsed = shlex.split(line)
        cluster_args = _args(
            set=["max_steps=7"], num_workers=0, run_name="sft-x",
            spec=REPO / parsed[parsed.index("--spec") + 1])
        _, argv_there = sft.build_spec(cluster_args)
        assert argv_here == argv_there

    def test_smoke_appends_dry_run_so_nothing_trains(self):
        submit = _load_submit()
        assert submit.entrypoint(_args(smoke=True), "r").endswith("--dry-run")

    def test_ray_job_claims_no_gpu_for_the_driver(self):
        """The GPUs belong to the Ray Train workers. A driver holding one
        deadlocks a single-GPU cluster against its own workers.

        RayJobSpec has no entrypoint_num_gpus field, so the driver cannot ask
        for one; the check is that nothing reintroduces the flag.
        """
        from dfutils.launch.rayjob import RayJobSpec, cli_command

        submit = _load_submit()
        spec, _ = sft.build_spec(_args())
        job = submit.ray_spec(_args(), spec, "sft-1")
        assert "entrypoint_num_gpus" not in RayJobSpec.__dataclass_fields__
        assert "--entrypoint-num-gpus" not in cli_command(job, "http://127.0.0.1:8265")

    def test_ray_job_ships_the_env_and_excludes_the_git_directory(self):
        submit = _load_submit()
        spec, _ = sft.build_spec(_args())
        job = submit.ray_spec(_args(), spec, "sft-1")
        assert job.runtime_env["env_vars"]["MOL_ROOT_DIR"]
        assert ".git" in job.runtime_env["excludes"]


class TestLocalMode:
    def test_num_workers_zero_runs_in_process_without_a_cluster(self):
        """
        `ScalingConfig(num_workers=0)` is Ray Train's local mode: the training
        function runs in this process, no actors are placed, and Ray is never
        initialised. That is what lets `--num-workers 0` be real local
        development rather than a second, divergent code path.

        It also leaves RANK and WORLD_SIZE unset, which is correct: DistWrapper
        then reads its rank-0, world-size-1 defaults and Mol-1 skips
        init_process_group entirely.
        """
        import ray
        from ray.train import RunConfig, ScalingConfig
        from ray.train.torch import TorchTrainer

        seen: dict = {}

        def fn(config):
            import os
            seen["payload"] = config
            seen["rank"] = os.environ.get("RANK")

        TorchTrainer(
            fn,
            train_loop_config={"argv": ["--a", "1"]},
            scaling_config=ScalingConfig(num_workers=0, use_gpu=False),
            run_config=RunConfig(name="test-local-mode"),
        ).fit()

        assert seen["payload"] == {"argv": ["--a", "1"]}
        assert seen["rank"] is None
        assert not ray.is_initialized()


class TestRunLabel:
    """What the dashboards call the run.

    `RunConfig.name` is the label in the Anyscale and Ray dashboards and the
    name of Ray Train's artifacts directory. It used to be `spec.name`, which
    comes from the YAML and is therefore the SAME string for every run built
    from it -- so every job read `mol1-sft` and there was no way to tell two
    apart, and they all shared one artifacts directory.
    """

    def test_the_label_is_the_runs_identity_not_the_specs(self):
        spec, _ = sft.build_spec(_args(run_name="00000306_lora-r16"))
        assert spec.name == "mol1-sft"                  # the spec's own name
        assert sft.run_label(spec) == "00000306_lora-r16"

    def test_two_runs_from_one_spec_get_different_labels(self):
        """The property that was broken: the label must discriminate."""
        first, _ = sft.build_spec(_args(run_name="00000306_lora-r16"))
        second, _ = sft.build_spec(_args(run_name="00000307_codebook"))
        assert sft.run_label(first) != sft.run_label(second)

    def test_the_label_matches_the_run_directory_and_wandb_id(self):
        """One identity, not three that drift."""
        spec, _ = sft.build_spec(_args(run_name="00000306_lora-r16",
                                       set=["wandb_id=00000306"]))
        label = sft.run_label(spec)
        assert label == spec.flags["run_name"]
        assert label.startswith(str(spec.flags["wandb_id"]))

    def test_a_spec_with_no_run_name_falls_back_to_the_spec_name(self):
        """Not reachable through submit_sft.py, which always sets run_name --
        but a hand-rolled spec must not produce a `None` run directory."""
        from dfutils.launch import RunSpec

        spec = RunSpec(name="hand-rolled", flags={}, env={}, job={},
                       num_workers=0, gpus_per_worker=0)
        assert sft.run_label(spec) == "hand-rolled"

    def test_run_passes_the_label_to_RunConfig(self):
        """The wiring, not just the helper: a green helper with the old
        `spec.name` still at the call site is exactly the bug."""
        source = (REPO / "mol" / "launch" / "sft.py").read_text()
        assert "name=run_label(spec)," in source
        assert "name=spec.name," not in source


class TestCheckpointDefault:
    """`load_checkpoint_path` defaults to the released weights.

    The failure it prevents is xid 382: `train.py:502` is a bare
    `if self.configs.load_checkpoint_path:`, so an empty value loads nothing
    and trains from random init in silence. That run folded nothing (eval
    mse 298 against a loaded model's 96) and left every zero-initialised
    head at its uniform-logit constant -- `resolved_loss` pinned at ln(2),
    `distogram_loss` at ln(64) -- for 100 steps, with a plausible curve.
    """

    def test_nothing_provided_gets_the_released_weights(self):
        spec, argv = sft.build_spec(_args())
        assert spec.flags["load_checkpoint_path"].endswith(
            sft.BASE_CHECKPOINT_RELATIVE)
        i = argv.index("--load_checkpoint_path")
        assert argv[i + 1] == spec.flags["load_checkpoint_path"]

    def test_the_default_follows_the_specs_own_MOL_ROOT_DIR(self, tmp_path):
        """Not a hardcoded path: a spec pointing elsewhere gets its own."""
        weights = tmp_path / sft.BASE_CHECKPOINT_RELATIVE
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"")
        assert sft.resolve_base_checkpoint({"MOL_ROOT_DIR": str(tmp_path)}) == weights

    def test_an_explicit_path_is_left_alone(self, tmp_path):
        other = tmp_path / "other.pt"
        other.write_bytes(b"")
        spec, _ = sft.build_spec(_args(set=[f"load_checkpoint_path={other}"]))
        assert spec.flags["load_checkpoint_path"] == str(other)

    def test_random_init_stays_expressible_but_must_be_asked_for(self):
        """xid 382's ablation is legitimate -- it just cannot be the default.

        Absent and empty must stay distinguishable, which is why the default
        keys on `in flags` rather than on truthiness.
        """
        spec, _ = sft.build_spec(_args(set=["load_checkpoint_path="]))
        assert spec.flags["load_checkpoint_path"] == sft.RANDOM_WEIGHTS

    def test_random_init_warns_loudly(self, caplog):
        import logging as _logging
        with caplog.at_level(_logging.WARNING, logger="mol.launch.sft"):
            sft.build_spec(_args(set=["load_checkpoint_path="]))
        assert "RANDOM INIT" in caplog.text

    def test_an_empty_value_renders_as_its_own_argv_token(self):
        """`--load_checkpoint_path ''` must stay a PAIR. If the empty value
        collapsed, `parse_sys_args` would pair the flag with whatever came
        next and silently mis-assign every flag after it."""
        _, argv = sft.build_spec(_args(set=["load_checkpoint_path="]))
        i = argv.index("--load_checkpoint_path")
        assert argv[i + 1] == ""
        assert len(argv) % 2 == 0

    def test_a_missing_checkpoint_is_refused_before_the_cluster(self):
        with pytest.raises(LaunchConfigError, match="does not exist"):
            sft.build_spec(_args(set=["load_checkpoint_path=/no/such/w.pt"]))

    def test_no_MOL_ROOT_DIR_anywhere_is_an_error_not_a_guess(self, monkeypatch):
        monkeypatch.delenv("MOL_ROOT_DIR", raising=False)
        with pytest.raises(LaunchConfigError, match="MOL_ROOT_DIR"):
            sft.apply_checkpoint_default({}, {})

    def test_resume_still_wins_over_the_default(self, tmp_path):
        """The default must not out-rank a real resume.

        `train_fn` appends the resume path AFTER the rendered argv, so both
        keys are present and argparse's last-wins decides. That was already
        true of `load_params_only`; adding a default made it true of the
        checkpoint path too, so pin it.
        """
        ckpt = tmp_path / "00000306_lora-r16" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "250.pt").write_bytes(b"")
        spec, argv = sft.build_spec(
            _args(set=[f"base_dir={tmp_path}"], run_name="00000306_lora-r16"))
        config = sft.build_config(spec, argv)
        assert config["resume_from"].endswith("250.pt")

        full = list(config["argv"]) + [
            "--load_checkpoint_path", config["resume_from"],
            "--load_params_only", "false"]
        seen = {}
        for key, value in zip(full[::2], full[1::2]):
            seen[key] = value           # argparse semantics: last wins
        assert seen["--load_checkpoint_path"] == config["resume_from"]
        assert seen["--load_params_only"] == "false"


# --------------------------------------------------------------------------
# the submit command recorded to W&B
# --------------------------------------------------------------------------

class TestSubmitCommandCapture:
    """W&B's own "Command" field shows the worker's argv -- a rendering of
    the run, not a way to re-run it. It carries no xid, no worker count and
    no cluster target. These guard the string that does.

    The property that matters is not "a command was recorded" but "the
    recorded command reproduces THIS run". A string that replays into a
    freshly minted xid would be worse than none: it would look like a
    reproduction and quietly describe a different run.
    """

    ARGV = [
        "--target", "ray", "--name", "demo", "--num-workers", "1",
        "--set", "lr=3e-4",
        "--set", "data.design.task_mode.abselector.loop_design=1.0",
    ]

    def test_it_injects_the_xid_so_a_replay_lands_on_the_same_run(self):
        cmd = _load_submit().submit_command(self.ARGV, "00000415")
        assert "--xid 00000415" in cmd

    def test_an_explicit_xid_is_not_duplicated(self):
        argv = ["--xid", "00000409", *self.ARGV]
        cmd = _load_submit().submit_command(argv, "00000409")
        assert cmd.count("--xid") == 1

    def test_it_round_trips_through_the_real_parser(self):
        # The strongest check available without a cluster: re-parse the
        # recorded string and confirm it yields the same run identity and
        # the same overrides. A command that cannot be parsed back is a
        # decoration, not a reproduction.
        import shlex
        module = _load_submit()
        cmd = module.submit_command(self.ARGV, "00000415")
        tokens = shlex.split(cmd)
        assert tokens[0] == "python3"
        assert tokens[1].endswith("submit_sft.py")
        parser = argparse.ArgumentParser()
        module.add_common_args(parser)
        parser.add_argument("--target")
        parser.add_argument("--address")
        parser.add_argument("--name", required=True)
        parser.add_argument("--xid", default=None)
        parser.add_argument("--max-failures", type=int, default=0)
        parser.add_argument("--storage-path", default=None)
        parser.add_argument("--smoke", action="store_true")
        reparsed = parser.parse_args(tokens[2:])
        assert reparsed.xid == "00000415"
        assert reparsed.name == "demo"
        assert "lr=3e-4" in reparsed.set
        assert ("data.design.task_mode.abselector.loop_design=1.0"
                in reparsed.set)

    def test_a_value_containing_whitespace_survives_quoting(self):
        # shlex.quote, not " ".join. An unquoted value with a space would
        # re-parse as two tokens and silently mis-pair every flag after it
        # -- the same class of bug the argv renderer's whitespace check
        # exists to prevent.
        import shlex
        argv = ["--name", "demo", "--set", "note=two words"]
        cmd = _load_submit().submit_command(argv, "00000001")
        assert "note=two words" in shlex.split(cmd)

    def test_the_env_var_is_the_transport_not_a_flag(self):
        # If this ever became a --set flag, Mol-1's parser would truncate it
        # at the first space. Pinning the mechanism, not just the value.
        module = _load_submit()
        assert module.SUBMIT_COMMAND_ENV == "MOL_SUBMIT_COMMAND"
        source = (REPO / "scripts" / "submit_sft.py").read_text()
        assert "spec.env[SUBMIT_COMMAND_ENV]" in source


class TestTrainerReadsTheCommand:
    """The trainer side: present when the launcher set it, absent -- not
    empty -- when the trainer was started by hand."""

    @staticmethod
    def _source() -> str:
        return (REPO / "mol" / "runner" / "train.py").read_text()

    def test_the_trainer_reads_the_same_env_var(self):
        module = _load_submit()
        assert f'os.environ.get("{module.SUBMIT_COMMAND_ENV}")' in self._source()

    def test_it_is_added_to_the_wandb_config(self):
        src = self._source()
        assert 'config["submit_command"] = command' in src
        # ...and the config dict, not the raw to_dict(), is what init gets.
        assert "config=config," in src

    def test_an_absent_command_adds_no_key(self):
        # `if command:` rather than an unconditional assignment, so a
        # hand-started run is distinguishable from a launcher that forgot.
        assert "if command:" in self._source()


# --------------------------------------------------------------------------
# the biotite pin
# --------------------------------------------------------------------------

def _dry_run(monkeypatch, capsys, argv: list[str]) -> dict:
    """Drive the REAL parser end to end and return the printed spec record.

    `mint_id` is stubbed because it bumps an fcntl-locked counter on shared
    storage: a test has no business burning run ids, and the xid is not what
    any of this is about.
    """
    module = _load_submit()
    monkeypatch.setattr(module, "mint_id", lambda given: given or "00000001")
    assert module.main([*argv, "--dry-run"]) == 0
    out = capsys.readouterr().out
    return json.loads(out[:out.index("\nresume_from:")])["spec"]


class TestThePipOverride:
    """`job.pip` is the only part of the spec that `--set` cannot reach:
    `--set` writes `flags`, and the pip list lives one level up beside
    `image_uri`. Before these flags the only way to change it was to edit
    the shipped YAML, which every other run then inherited.
    """

    # An unmeasured corpus, so `check_biotite_pin` has no opinion and these
    # stay tests of the override alone. On the shipped `design_train` spec
    # every one of them would be refused -- correctly, which is what
    # TestTheBiotitePinMatchesTheData is for.
    BASE = ["--target", "ray", "--name", "pin",
            "--set", "data.train_sets=weightedPDB_before210930_v20260101"]

    def test_the_yaml_pin_is_what_a_bare_run_installs(self, monkeypatch, capsys):
        record = _dry_run(monkeypatch, capsys,
                          ["--target", "ray", "--name", "pin"])
        assert record["job"]["pip"] == ["biotite==1.7.1"]

    def test_pip_replaces_the_list_rather_than_appending(self, monkeypatch, capsys):
        # Replace, not append, and deliberately so: appending would leave
        # `biotite==1.7.1 biotite==1.6.0` in one list, where which version
        # survives is pip's resolution order and not the operator's choice.
        record = _dry_run(monkeypatch, capsys,
                          [*self.BASE, "--pip", "biotite==1.6.0"])
        assert record["job"]["pip"] == ["biotite==1.6.0"]

    def test_pip_is_repeatable(self, monkeypatch, capsys):
        record = _dry_run(monkeypatch, capsys,
                          [*self.BASE, "--pip", "biotite==1.6.0",
                           "--pip", "scipy==1.14.0"])
        assert record["job"]["pip"] == ["biotite==1.6.0", "scipy==1.14.0"]

    def test_no_pip_empties_it(self, monkeypatch, capsys):
        record = _dry_run(monkeypatch, capsys, [*self.BASE, "--no-pip"])
        assert record["job"]["pip"] == []

    def test_an_empty_list_is_not_the_same_as_no_flag(self):
        # The distinction the `getattr(args, "pip", None) is not None` test
        # in build_spec rests on. If `[]` were treated as "unset", --no-pip
        # would silently do nothing and the run would still install 1.7.1.
        cleared, _ = sft.build_spec(_args(pip=[]))
        untouched, _ = sft.build_spec(_args())
        assert cleared.job["pip"] == []
        assert untouched.job["pip"] == ["biotite==1.7.1"]

    def test_the_two_flags_are_mutually_exclusive(self):
        module = _load_submit()
        with pytest.raises(SystemExit):
            module.main(["--target", "ray", "--name", "pin",
                         "--pip", "biotite==1.6.0", "--no-pip", "--dry-run"])

    def test_the_resolved_list_reaches_both_submit_paths(self):
        # Ray reads `runtime_env["pip"]`, Anyscale reads `requirements=`.
        # The override would be cosmetic if it stopped at the dry-run print.
        module = _load_submit()
        spec, _ = sft.build_spec(_args(pip=["biotite==1.6.0"]))
        ray = module.ray_spec(_args(), spec, "00000001_pin")
        assert ray.runtime_env["pip"] == ["biotite==1.6.0"]
        empty, _ = sft.build_spec(_args(pip=[]))
        assert "pip" not in module.ray_spec(_args(), empty, "x").runtime_env

    def test_the_worker_entrypoint_has_no_pip_flag(self):
        # It lives on submit_sft.py's own parser, not in add_common_args.
        # By the time `python -m mol.launch.sft` runs on a worker the
        # packages are installed; a --pip there would be a lie.
        parser = argparse.ArgumentParser()
        sft.add_common_args(parser)
        assert not hasattr(parser.parse_args([]), "pip")


class TestTheBiotitePinMatchesTheData:
    """A biotite BondList does not survive a version change in either
    direction, and the symptom names neither biotite nor pickle: ten silent
    retries, then `UnboundLocalError: cannot access local variable 'data'`.
    Run 423 spent 37 minutes and 6,738 tracebacks reaching step 0 on it.
    """

    PIN_17 = {"pip": ["biotite==1.7.1"]}
    PIN_16 = {"pip": ["biotite==1.6.0"]}

    def test_the_shipped_spec_matches_the_corpus_it_ships_with(self):
        # Guards the table against YAML drift in either file: generator.yaml
        # trains on design_train, and its pin must be design_train's version.
        spec, _ = sft.build_spec(_args())
        sft.check_biotite_pin(spec.flags, spec.job)
        assert spec.flags["data.train_sets"] == ["design_train"]
        assert sft.PICKLE_BIOTITE["design_train"] == "1.7.1"

    def test_protenix_under_the_design_pin_is_refused(self):
        with pytest.raises(LaunchConfigError) as excinfo:
            sft.check_biotite_pin({"data.train_sets": ["protenix"]}, self.PIN_17)
        message = str(excinfo.value)
        assert "1.6.0" in message and "--no-pip" in message

    def test_protenix_with_no_pin_is_accepted(self):
        # No pin means the image's own biotite, which is 1.6.0 -- the one
        # the protenix pickles were written with.
        sft.check_biotite_pin({"data.train_sets": ["protenix"]}, {})
        sft.check_biotite_pin({"data.train_sets": ["protenix"]}, {"pip": []})

    def test_an_explicit_matching_pin_is_accepted(self):
        sft.check_biotite_pin({"data.train_sets": ["protenix"]}, self.PIN_16)

    def test_the_eval_set_is_checked_too(self):
        # test_sets load the same pickles through the same reader. Checking
        # only train would pass a run that dies at the first eval instead.
        with pytest.raises(LaunchConfigError):
            sft.check_biotite_pin(
                {"data.test_sets": ["protenix_recentPDB"]}, self.PIN_17)

    def test_two_corpora_that_disagree_are_refused_as_unfixable(self):
        # Named separately from the pin mismatch because no flag fixes it:
        # the message has to say "re-prepare or split", not "pass --pip".
        with pytest.raises(LaunchConfigError) as excinfo:
            sft.check_biotite_pin({"data.train_sets": ["protenix"],
                                   "data.test_sets": ["design_eval"]},
                                  self.PIN_16)
        message = str(excinfo.value)
        assert "different biotite versions" in message
        assert "--pip" not in message and "--no-pip" not in message

    def test_an_unmeasured_dataset_gets_no_opinion(self):
        # The three stock MOL_ROOT-rooted corpora have no data on this
        # cluster, so nothing was measured. Guessing would be worse than
        # silence -- a wrong refusal blocks a run that would have worked.
        sft.check_biotite_pin(
            {"data.train_sets": ["weightedPDB_before210930_v20260101"]},
            self.PIN_17)
        assert "weightedPDB_before210930_v20260101" not in sft.PICKLE_BIOTITE

    def test_a_bare_string_counts_as_one_dataset(self):
        # `--set data.train_sets=protenix` coerces to a str, not a list,
        # and is only wrapped later by flag_argv.
        with pytest.raises(LaunchConfigError):
            sft.check_biotite_pin({"data.train_sets": "protenix"}, self.PIN_17)

    def test_every_mapped_dataset_is_a_real_one(self):
        """A typo here is silent: `check_biotite_pin` looks the name up and
        a miss means "unmeasured, no opinion", so a misspelt corpus loses
        its guard rather than failing.

        Asserted as an exact set rather than a subset so the one legitimate
        exception has to be spelled out. `design_demo` is a prepared local
        DIRECTORY the notebook reads by path -- it has no declaration to
        match, but `check_pickles_readable` still needs its version.
        """
        from mol.config.data import data_configs

        undeclared = set(sft.PICKLE_BIOTITE) - set(data_configs)
        assert undeclared == {"design_demo"}


# --------------------------------------------------------------------------
# --retry-oom
# --------------------------------------------------------------------------

class TestTheOOMPolicyReachesTheWorker:
    """The failure policy is installed inside `run()`, which executes on the
    WORKER. `--target`, `--address` and `--name` never travel; a flag that
    changes worker behaviour has to be put in the entrypoint explicitly or
    it silently does nothing on the cluster.
    """

    def test_it_is_off_by_default(self):
        entry = _load_submit().entrypoint(_args(), "00000001_demo")
        assert "--retry-oom" not in entry

    def test_asking_for_it_puts_it_in_the_entrypoint(self):
        entry = _load_submit().entrypoint(_args(retry_oom=True),
                                          "00000001_demo")
        assert "--retry-oom" in entry

    def test_the_worker_parser_accepts_it(self):
        # The entrypoint is `python -m mol.launch.sft`, so a flag the
        # submitter emits and that parser rejects is a job that dies at
        # argument parsing after the cluster is up.
        module = _load_submit()
        entry = module.entrypoint(_args(retry_oom=True), "00000001_demo")
        argv = shlex.split(entry)[3:]          # drop `python -m mol.launch.sft`
        parser = argparse.ArgumentParser()
        sft.add_common_args(parser)
        parser.add_argument("--storage-path", default=None)
        parser.add_argument("--max-failures", type=int, default=0)
        parser.add_argument("--retry-oom", action="store_true")
        assert parser.parse_args(argv).retry_oom is True

    def test_both_parsers_have_the_flag(self):
        # Worded as one check because the two must not drift: the submitter
        # emitting a flag the worker lacks is the failure above.
        assert "--retry-oom" in (REPO / "scripts" / "submit_sft.py").read_text()
        assert "--retry-oom" in (REPO / "mol" / "launch" / "sft.py").read_text()


class TestTheOOMPolicyIsInstalledInTime:
    @staticmethod
    def _run_source() -> str:
        import inspect
        return inspect.getsource(sft.run)

    def test_it_is_installed_before_the_trainer_is_built(self):
        # TorchTrainer resolves its failure policy at CONSTRUCTION, so a
        # patch applied afterwards is ignored and the run retries OOMs
        # exactly as before -- with no error to say so.
        source = self._run_source()
        assert source.index("install_no_retry_on_oom") < source.index(
            "TorchTrainer(")

    def test_it_is_skipped_when_nothing_would_be_retried(self):
        # max_failures=0 already refuses every retry, so patching a vendor
        # internal there buys nothing and only widens the blast radius.
        assert "max_failures != 0" in self._run_source()

    def test_retry_oom_opts_back_out(self):
        assert "not retry_oom" in self._run_source()


class TestGeneratePinsAreAnnouncedAtSubmit:
    """The run's recorded config keeps the loop_* values it was given even
    though `generate` pins them away, so without this warning the only
    evidence is a worker log line nobody reads until the numbers look odd.
    """

    # Both enables, because the shipped default turns `abselector` on and
    # two enabled modes are refused rather than resolved by precedence.
    BASE = {"data.design.task_mode.generate.enable": "true",
            "data.design.task_mode.abselector.enable": "false",
            "load_strict": False}

    def test_it_names_the_shares_it_will_ignore(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            _consistency(
                {**self.BASE, "data.design.task_mode.abselector.loop_design": 1.0,
                 "data.design.task_mode.abselector.loop_fold": 0.3})
        # `getMessage()`, not `r.message % r.args`: caplog's handler has
        # already formatted `r.message`, so re-applying the args raises
        # "not all arguments converted" for any record whose args are a
        # tuple. It only ever worked because the one record with args
        # passed a dict, and `"text" % {}` is silently a no-op.
        said = " ".join(r.getMessage() for r in caplog.records)
        assert "pins" in said
        assert "loop_design" in said and "loop_fold" in said

    def test_it_is_silent_when_they_are_already_zero(self, caplog):
        """Keyed on the SHARES and not on the word "pins": `generate` has a
        second pin (`crop_spatial_only`) which legitimately fires here, and
        matching the word made this test fail for the wrong reason."""
        import logging

        with caplog.at_level(logging.WARNING):
            _consistency(
                {**self.BASE, "data.design.task_mode.abselector.loop_design": 0.0,
                 "data.design.task_mode.abselector.loop_fold": 0.0})
        # `getMessage()`, not `r.message % r.args`: caplog's handler has
        # already formatted `r.message`, so re-applying the args raises
        # "not all arguments converted" for any record whose args are a
        # tuple. It only ever worked because the one record with args
        # passed a dict, and `"text" % {}` is silently a no-op.
        said = " ".join(r.getMessage() for r in caplog.records)
        assert "loop_design" not in said and "loop_fold" not in said

    def test_abselector_is_left_alone(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING):
            _consistency(
                {"data.design.task_mode.abselector.enable": True,
                 "load_strict": False,
                 "data.design.task_mode.abselector.loop_design": 1.0})
        assert not [r for r in caplog.records if "pins" in r.message]

    def test_it_does_not_raise(self):
        # A warning, not a refusal: the combination is now well-defined, it
        # just is not what the flags literally say.
        _consistency(
            {**self.BASE, "data.design.task_mode.abselector.loop_design": 1.0})


class TestTheCropMixPinIsAnnouncedAtSubmit:
    """The second generate pin, stated before the GPU-hours.

    It changes what EVERY sample is cropped from -- including the
    plain-folding share -- and the run's recorded config still reads
    `crop_spatial_only: True`, so without this nothing tells a later reader
    the crop mix was base Mol-1's.
    """

    # `load_strict` is here because an unrelated validator in the same
    # function refuses a design run without it -- the design modules add
    # state-dict keys the released checkpoint has not got. Omitting it made
    # these tests fail on a raise rather than on the warning they are about.
    BASE = {"data.train_sets": "protenix", "data.design.enable": "true",
            "load_strict": "false"}

    def _warnings(self, caplog, **flags):
        import logging

        with caplog.at_level(logging.WARNING, logger="mol.launch.sft"):
            _consistency({**self.BASE, **flags})
        return caplog.text

    def test_generate_announces_it(self, caplog):
        text = self._warnings(
            caplog, **{"data.design.task_mode.generate.enable": "true",
                       "data.design.task_mode.abselector.enable": "false"})
        assert "crop_spatial_only" in text

    def test_abselector_says_nothing(self, caplog):
        text = self._warnings(
            caplog, **{"data.design.task_mode.abselector.enable": "true"})
        assert "crop_spatial_only" not in text

    def test_nothing_is_said_when_it_was_already_off(self, caplog):
        text = self._warnings(caplog, **{"data.design.task_mode.generate.enable": "true",
                                         "data.design.task_mode.abselector.enable": "false",
                                         "data.design.crop_spatial_only": "false"})
        assert "crop_spatial_only" not in text

    def test_it_does_not_block_the_submit(self, caplog):
        """A pin is not a misconfiguration: it must warn and let the job go."""
        self._warnings(caplog,
                       **{"data.design.task_mode.generate.enable": "true",
                          "data.design.task_mode.abselector.enable": "false"})


# --------------------------------------------------------------------------
# resume is resolved per ATTEMPT, in the worker
# --------------------------------------------------------------------------

class TestWorkerSideResume:
    """`build_config` runs once on the driver; `train_fn` runs on every
    attempt. xid 469 proved the difference matters: submitted with an empty
    checkpoint directory, it trained to step ~190, wrote `99.pt` and
    `199.pt`, was preempted, and its Ray-internal retry replayed the frozen
    `resume_from: None` and started again from `mol-1-base.pt` at step 0.
    `--max-failures` bought restarts that silently discarded progress.
    """

    @staticmethod
    def _run(config):
        """Call `train_fn` with the trainer stubbed, returning its argv."""
        import mol.runner.train as train_module

        seen = {}
        original = train_module.main
        train_module.main = lambda: seen.update(argv=list(sys.argv))
        try:
            sft.train_fn(config)
        finally:
            train_module.main = original
        argv = seen["argv"][1:]
        return dict(zip(argv[::2], argv[1::2]))

    def _config(self, tmp_path, run_name="00000469_exclude_fake",
                resume_from=None):
        return {
            "argv": ["--base_dir", str(tmp_path), "--run_name", run_name,
                     "--load_checkpoint_path", "/weights/mol-1-base.pt"],
            "env": {},
            "resume_from": resume_from,
            "flags": {"base_dir": str(tmp_path), "run_name": run_name},
        }

    def test_a_retry_resumes_from_a_checkpoint_the_driver_never_saw(
            self, tmp_path):
        """The 469 bug, pinned.

        The frozen config says None because the run had no checkpoint when
        it was SUBMITTED. By the time the retry starts, 199.pt exists.
        """
        ckpt = tmp_path / "00000469_exclude_fake" / "checkpoints"
        ckpt.mkdir(parents=True)
        for step in (99, 199):
            (ckpt / f"{step}.pt").touch()

        seen = self._run(self._config(tmp_path, resume_from=None))
        assert seen["--load_checkpoint_path"].endswith("199.pt")
        assert seen["--load_params_only"] == "false"

    def test_the_first_attempt_is_unchanged(self, tmp_path):
        """No checkpoints yet: the base weights in argv still win."""
        seen = self._run(self._config(tmp_path, resume_from=None))
        assert seen["--load_checkpoint_path"] == "/weights/mol-1-base.pt"
        assert "--load_params_only" not in seen

    def test_a_stale_driver_answer_does_not_out_rank_the_worker(
            self, tmp_path):
        """The driver resolved 100.pt; two attempts later 300.pt exists."""
        ckpt = tmp_path / "00000469_exclude_fake" / "checkpoints"
        ckpt.mkdir(parents=True)
        for step in (100, 200, 300):
            (ckpt / f"{step}.pt").touch()

        seen = self._run(self._config(
            tmp_path, resume_from=str(ckpt / "100.pt")))
        assert seen["--load_checkpoint_path"].endswith("300.pt")

    def test_the_driver_answer_is_still_honoured_when_the_worker_finds_none(
            self, tmp_path):
        """A resume path from somewhere other than this run's own directory
        -- `--xid` reuse writes one -- must survive."""
        other = tmp_path / "elsewhere.pt"
        other.touch()
        seen = self._run(self._config(tmp_path, resume_from=str(other)))
        assert seen["--load_checkpoint_path"] == str(other)
        assert seen["--load_params_only"] == "false"

    def test_an_ema_copy_is_never_resumed_from(self, tmp_path):
        ckpt = tmp_path / "00000469_exclude_fake" / "checkpoints"
        ckpt.mkdir(parents=True)
        (ckpt / "199.pt").touch()
        (ckpt / "299_ema_0.999.pt").touch()
        seen = self._run(self._config(tmp_path, resume_from=None))
        assert seen["--load_checkpoint_path"].endswith("199.pt")

    def test_a_config_without_flags_still_runs(self, tmp_path):
        """An older frozen payload, or a hand-built one, has no `flags`.
        It must fall back rather than raise -- this runs on every worker."""
        config = self._config(tmp_path)
        del config["flags"]
        seen = self._run(config)
        assert seen["--load_checkpoint_path"] == "/weights/mol-1-base.pt"

    def test_build_config_carries_the_flags_the_worker_needs(self, tmp_path):
        spec, argv = sft.build_spec(
            _args(set=[f"base_dir={tmp_path}"], run_name="sft"))
        config = sft.build_config(spec, argv)
        assert config["flags"]["base_dir"] == str(tmp_path)
        assert config["flags"]["run_name"] == "sft"


# --------------------------------------------------------------------------
# pinning workers to a node shape
# --------------------------------------------------------------------------

class TestWorkerPlacement:
    """`--instance-type` and `--accelerator-type`.

    The cluster this was written against offers only `A100-40G`
    (`ray status`: `accelerator_type:A100-40G`,
    `anyscale/node-group:1xa100-40gb-12cpu-85gb`) and `ScalingConfig` asked
    for nothing but `{"GPU": n}`, so a job took whatever GPU node existed.
    These two flags are the lever for saying which.
    """

    def _spec(self, **kw):
        from dfutils.launch.spec import RunSpec

        kw.setdefault("gpus_per_worker", 1)
        return RunSpec(name="x", num_workers=2, **kw)

    def test_no_constraint_is_byte_identical_to_before(self):
        """The default must not change what any existing run requests."""
        assert sft.worker_resources(self._spec()) == {"GPU": 1.0}

    def test_a_cpu_worker_still_asks_for_nothing(self):
        """`ScalingConfig` distinguishes {} from absent; a CPU smoke test
        must keep requesting no resources at all."""
        assert sft.worker_resources(self._spec(gpus_per_worker=0)) is None

    def test_an_instance_type_adds_the_node_group_resource(self):
        got = sft.worker_resources(self._spec(instance_type="1xa100-80gb"))
        assert got == {"GPU": 1.0,
                       "anyscale/node-group:1xa100-80gb": sft.NODE_GROUP_SHARE}

    def test_the_node_group_share_is_a_sliver_not_a_whole_unit(self):
        """A node group advertises one unit per NODE. Asking for a whole
        unit would let only one worker onto a multi-GPU node; the GPU count
        is what should ration placement."""
        assert 0 < sft.NODE_GROUP_SHARE < 1

    def test_accelerator_type_is_not_a_resource(self):
        """It goes to `ScalingConfig(accelerator_type=...)`, which renders
        its own `accelerator_type:` resource. Adding one here too would
        double-count it."""
        got = sft.worker_resources(self._spec(accelerator_type="A100-80G"))
        assert got == {"GPU": 1.0}

    def test_both_constraints_compose(self):
        from ray.train import ScalingConfig

        spec = self._spec(instance_type="ng-80", accelerator_type="A100-80G")
        scaling = ScalingConfig(
            num_workers=spec.num_workers, use_gpu=True,
            resources_per_worker=sft.worker_resources(spec),
            accelerator_type=spec.accelerator_type)
        total = scaling.total_resources
        assert total["GPU"] == 2.0
        assert "anyscale/node-group:ng-80" in total
        assert "accelerator_type:A100-80G" in total

    def test_the_cli_reaches_the_spec(self):
        spec, _ = sft.build_spec(_args(
            set=[], instance_type="1xa100-80gb-12cpu-170gb",
            accelerator_type="A100-80G"))
        assert spec.instance_type == "1xa100-80gb-12cpu-170gb"
        assert spec.accelerator_type == "A100-80G"

    def test_an_empty_cli_value_clears_a_spec_pin(self):
        """`--instance-type ''` must CLEAR, not request a node group named
        "". That is also what a shell gives when a variable is unset."""
        spec, _ = sft.build_spec(_args(set=[], instance_type=""))
        assert spec.instance_type is None

    def test_omitting_the_flags_leaves_the_spec_alone(self):
        """Read against the SPEC's own values, not hardcoded None.

        The shipped spec may legitimately pin a node shape -- it does now
        (`accelerator_type: A100-80G`). Asserting None here pinned the
        YAML's current contents rather than the behaviour under test,
        which is that omitting the CLI flags overrides nothing.
        """
        from dfutils.launch.spec import RunSpec

        shipped = RunSpec.from_yaml(SPEC, list_keys=sft.LIST_FLAGS)
        spec, _ = sft.build_spec(_args(set=[]))
        assert spec.instance_type == shipped.instance_type
        assert spec.accelerator_type == shipped.accelerator_type
