"""
Resolving, validating and launching a Mol-1 SFT run.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

from dfutils.launch import LaunchConfigError, RunSpec, validate

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]

DEFAULT_SPEC = REPO / "config" / "train" / "generator.yaml"

# Flags whose config default is a list.
LIST_FLAGS: tuple[str, ...] = (
    "ema_mutable_param_keywords",
    "finetune_params_with_substring",
    "data.train_sets",
    "data.test_sets",
)

# `RequiredValue` in mol-1. Needed for Mol-1 trainer to start.
REQUIRED_FLAGS: tuple[str, ...] = (
    "project", "run_name", "base_dir", "eval_interval", "log_interval",
    "max_steps",
)

# Values that become path components.
PATH_FLAGS: tuple[str, ...] = ("project", "run_name", "base_dir")

# The released weights, at the path the whole repo already agrees on --
# README.md, docs/installation.md and `mol.data.sources.RELATIVE_PATH`
# ("checkpoint/mol-1-base.pt"). Resolved against the spec's OWN
# `MOL_ROOT_DIR` rather than hardcoded, so a spec pointing somewhere else
# gets the checkpoint from there.
BASE_CHECKPOINT_RELATIVE: str = "checkpoint/mol-1-base.pt"

#: Explicitly asking for an untrained model: `--set load_checkpoint_path=`.
RANDOM_WEIGHTS: str = ""


def train_fn(config: dict) -> None:
    """
    Run Mol-1's own trainer inside whatever worker is calling us.
    """
    # Mol-1 reads MOL_ROOT_DIR and the cache locations at import time.
    for key, value in (config.get("env") or {}).items():
        os.environ.setdefault(str(key), str(value))

    argv = list(config["argv"])
    # Resolved HERE, in the worker, at the start of every attempt -- not
    # once on the driver.
    #
    # `config` is built once at submit time and frozen into the Ray job.
    # A worker that Ray restarts after a preemption replays that same
    # dict, so a `resume_from` decided on the driver is the answer to
    # "did this run have a checkpoint when it was SUBMITTED" -- which for
    # a fresh run is always None. xid 469 was submitted at 16:39 with an
    # empty checkpoint directory, trained to step ~190, wrote 99.pt and
    # 199.pt, was preempted, and its retry replayed `resume_from: None`
    # and started again from `mol-1-base.pt` at step 0. Its whole log
    # contains one "Finish loading checkpoint, current step: 0" and the
    # driver's one-time "has no checkpoint; starting from step 0". On a
    # spot node preempted more often than `eval_interval`, such a run can
    # never reach its first eval.
    #
    # The driver's answer is still used when the worker finds nothing, so
    # an explicitly supplied `--load_checkpoint_path` and the
    # resolve-at-submit path both behave as before on the first attempt.
    resume = resolve_resume(config.get("flags") or {}) or config.get(
        "resume_from")
    if resume:
        argv += ["--load_checkpoint_path", str(resume),
                 "--load_params_only", "false"]

    from mol.runner.train import main  # noqa: PLC0415 -- see docstring

    sys.argv = ["train.py", *argv]
    main()


def known_config_keys() -> set[str]:
    """Every dotted key Mol-1's generated argparse will accept."""
    from mol.config.base import configs as configs_base
    from mol.config.data import data_configs

    def flatten(node: dict, prefix: str = "") -> set[str]:
        out: set[str] = set()
        for key, value in node.items():
            full = f"{prefix}.{key}" if prefix else key
            out |= flatten(value, full) if isinstance(value, dict) else {full}
        return out

    return flatten({**configs_base, "data": data_configs})


def check_flag_names(flags: dict[str, Any]) -> None:
    """
    Every flag must be a real config key.
    """
    unknown = sorted(set(flags) - known_config_keys())
    if unknown:
        raise LaunchConfigError(
            f"not Mol-1 config keys: {unknown}. The trainer builds its "
            f"argparse from the config tree, so these would be rejected as "
            f"unrecognized arguments once the cluster is already up."
        )


def check_design_consistency(flags: dict[str, Any]) -> None:
    """
    Refuse the design misconfigurations that are silent rather than loud.

    Repeating the two cheapest checks here saves a cluster spin-up, and they are
    the two whose symptom is a healthy-looking loss curve.
    """
    # `default` must be whatever `mol/config/base.py` ships, because an
    # omitted flag means "the worker will use the default", not "off". Get
    # that wrong and this check silently disagrees with the run it is
    # checking -- which is the one failure mode a preflight cannot have.
    def on(key: str, default: str = "false") -> bool:
        return str(flags.get(key, default)).lower() in ("true", "1", "yes")

    head, lora = on("design_sequence_head.enable"), on("lora.enable")
    mask_channel = on("design_mask_channel.enable", default="true")
    epitope = on("design_epitope_channel.enable")
    atom_inputs = on("lora.train_atom_inputs")

    # A loss term with nothing to produce its input. mol.design.check_config
    # raises on this too, but only on the worker -- which has now cost two
    # cluster round-trips for one missing --set. It costs nothing here.
    # Checked BEFORE the early return: this is exactly the case where the
    # head is off, so an `if not (head or lora): return` would skip it.
    alpha = float(flags.get("loss.weight.design_sequence", 0.0) or 0.0)
    if alpha and not head:
        raise LaunchConfigError(
            f"loss.weight.design_sequence={alpha} but "
            f"design_sequence_head.enable is False, so nothing will emit "
            f"sequence logits. Add --set loss.weight.design_sequence=0, or "
            f"enable the head."
        )

    # The epitope schedule must be a distribution. numpy raises
    # "probabilities do not sum to 1" inside a dataloader worker otherwise,
    # which surfaces as an opaque worker crash minutes into a run.
    # `generate` pins the schedule, so the loop_* shares a run asks for are
    # not the ones it gets. Warned at submit because the recorded config
    # keeps the values it was given: without this the only evidence is a
    # worker log line nobody reads until something looks wrong.
    # Ask the task what it pins -- `mol.design.task` decides, this only
    # reports. A second copy of the pin values here is how they drift.
    from mol.design.task import task_for

    # Flags are flat dotted paths; the config they set is nested. Rebuild
    # the shape `task_for` expects rather than teaching it a second one.
    #
    # An OMITTED mode flag means "whatever the spec ships", exactly as for
    # the booleans above -- read it from `mol/config/data.py` rather than
    # assuming off, or this preflight disagrees with the run it is checking
    # about which task that run trains.
    from mol.config.data import data_configs

    _shipped = (data_configs.get("design", {}) or {}).get("task_mode", {}) or {}

    def _on(mode: str) -> bool:
        key = f"data.design.task_mode.{mode}.enable"
        if key not in flags:
            return bool((_shipped.get(mode) or {}).get("enable", False))
        return str(flags[key]).lower() in ("true", "1", "yes")

    task = task_for({
        "enable": True,
        "task_mode": {m: {"enable": _on(m)} for m in ("abselector", "generate")},
    })
    if task.schedule_shares() is not None:
        pinned = {k: flags[k]
                  for k in ("data.design.task_mode.abselector.loop_fold",
                            "data.design.task_mode.abselector.loop_design")
                  if k in flags and float(flags[k] or 0.0)}
        if pinned:
            logger.warning(
                "data.design.task_mode.generate pins "
                "data.design.task_mode.abselector.full_fold=1.0, so %s "
                "will be ignored. The "
                "generate path designs a random span and never a CDR "
                "window; use task_mode='abselector' for the CDR tasks.",
                pinned)
        # The second generate pin. Stated at submit because it changes what
        # EVERY sample is cropped from, including the plain-folding share,
        # and the recorded config will still read `True`.
        if str(flags.get("data.design.crop_spatial_only", "true")
               ).lower() not in ("false", "0"):
            logger.warning(
                "data.design.task_mode.generate pins "
                "data.design.crop_spatial_only=False, so the crop method "
                "mix is base Mol-1's. The flag bars ContiguousCropping "
                "outright, which is too blunt here: a generate task mask is "
                "ONE contiguous run on one chain, which that method can "
                "honour. A sample whose mask is not -- and only that sample "
                "-- is moved to SpatialCropping by the cropper itself.")
        # The third generate pin.
        mode = str(flags.get("data.design.crop_mode", "paratope"))
        if task.crop_mode(mode) != mode:
            logger.warning(
                "data.design.task_mode.generate pins "
                "data.design.crop_mode='span' (config says %r). "
                "paratope/epitope name parts of a Fab. The epitope marks in "
                "particular are scattered contact residues on the partner "
                "chain, and forcing them into the crop makes the task mask "
                "discontiguous -- measured as 41 of 78 task tokens kept.",
                mode)

    names = ("data.design.specify_binding", "data.design.specify_not_binding",
             "data.design.specify_binding_not_binding",
             "data.design.specify_none")
    given = {n: float(flags[n]) for n in names if n in flags}
    if given:
        if any(v < 0 for v in given.values()):
            raise LaunchConfigError(
                f"epitope task probabilities must be >= 0, got {given}")
        # Partially overriding them is the trap: setting specify_binding
        # alone leaves the other three at their defaults and the total is no
        # longer 1, so all four have to be given together.
        if len(given) != len(names):
            raise LaunchConfigError(
                f"set all four of {list(names)} or none; got "
                f"{sorted(given)}. They are one distribution.")
        total = sum(given.values())
        if abs(total - 1.0) > 1e-6:
            raise LaunchConfigError(
                f"epitope task probabilities must sum to 1, got {total:.6f} "
                f"from {given}")

    if not (head or lora or mask_channel or epitope):
        return

    # Same rule as `on` above: the fallback tracks the shipped default, which
    # is True. So a spec that says nothing about `load_strict` is refused --
    # correctly, since the mask channel is on and a strict load of
    # `mol-1-base` would raise on the worker.
    if str(flags.get("load_strict", "true")).lower() not in ("false", "0", "no"):
        raise LaunchConfigError(
            "a design module (sequence head, LoRA, design-mask or epitope "
            "channel) adds state-dict keys the released checkpoint does not "
            "have, but load_strict is not false."
        )

    # The MSA answer-key leak. msa[0] and `profile` are built from the native
    # entity sequence (mol/data/msa/msa_featurizer.py:490) and the runtime
    # blanker edits atom_array only, so at a blanked position the profile's
    # argmax is the residue the head is being asked to predict. The head
    # learns to copy it and sequence_loss collapses -- the curve looks
    # BETTER, which is why this is a hard error rather than a warning.
    #
    # `mol.design.msa_mask` closes it, so the refusal is now keyed on the
    # MASK and not on the MSA: MSAs with design are the configuration this
    # repo wants, and turning the mask off to get them back is the mistake
    # worth refusing. The flag defaults True, so an unset key is safe.
    if on("data.design.enable") and on("data.msa.enable_prot_msa"):
        if str(flags.get("data.design.msa_mask", "true")
               ).lower() in ("false", "0", "no"):
            raise LaunchConfigError(
                "data.design.enable and data.msa.enable_prot_msa are both on "
                "with data.design.msa_mask=false. The MSA profile carries the "
                "native residue at every blanked position, so the design head "
                "can read the answer off it -- and `profile` reaches the "
                "diffusion module too, baked into s_inputs. Leave "
                "data.design.msa_mask on, or set "
                "data.msa.enable_prot_msa=false."
            )
        # Masking alone is a distribution the pretrained trunk has never
        # seen. Warned, not refused: it is a quality knob, and 0.0 is a
        # legitimate choice for an experiment that wants the mask isolated.
        if not float(flags.get("data.msa.column_dropout", 0.0) or 0.0):
            logger.warning(
                "data.design.msa_mask is on with data.msa.column_dropout=0. "
                "`mol-1-base` was pretrained with MSAs and has never seen a "
                "masked column, so every masked column is off-distribution "
                "exactly where the task is hardest. Consider "
                "data.msa.column_dropout=0.05 so folding samples carry "
                "masked columns too.")

    # Templates leak the other half of the answer.
    #
    # `mol.design.msa_mask` closes the SEQUENCE leak;
    # `mol.design.template_mask` closes the STRUCTURE one. Without the
    # second, a template hands the model a homolog's BACKBONE over the
    # designed span -- exactly what `design_rmsd` asks it to invent, and
    # it would make the geometry numbers look better than the model is.
    #
    # Keyed on the MASK, not on the template: templates are worth +0.263
    # lDDT on plain folding (477 vs 478), so they are wanted. Turning the
    # mask off while designing is the mistake worth refusing. The flag
    # defaults True, so an unset key is safe.
    if on("data.design.enable") and on("data.template.enable_prot_template"):
        if str(flags.get("data.design.template_mask", "true")
               ).lower() in ("false", "0", "no"):
            raise LaunchConfigError(
                "data.design.enable and data.template.enable_prot_template "
                "are both on with data.design.template_mask=false. A "
                "template is a solved structure of a relative, so across "
                "the designed span it is a photograph of the backbone the "
                "model is being asked to invent -- design_rmsd would look "
                "better than the model is. Leave data.design.template_mask "
                "on, or set data.template.enable_prot_template=false."
            )

    keywords = flags.get("ema_mutable_param_keywords") or []
    decay = float(flags.get("ema_decay", -1.0))
    if decay > 0 and [k for k in keywords if str(k).strip()]:
        missing = [
            name for name, enabled in (("lora_", lora),
                                       ("design_sequence_head", head),
                                       ("design_mask_channel", mask_channel),
                                       ("design_epitope_channel", epitope),
                                       # Pretrained, unlike the three above:
                                       # its frozen EMA copy is a plausible
                                       # projection rather than an obvious
                                       # no-op, so there is no canary value
                                       # to notice it by.
                                       ("linear_no_bias_f",
                                        lora and atom_inputs))
            if enabled and not any(str(k) in name or name in str(k)
                                   for k in keywords)
        ]
        if missing:
            raise LaunchConfigError(
                f"ema_decay={decay} but {missing} are not covered by "
                f"ema_mutable_param_keywords={keywords}. Their EMA copies "
                f"would stay at init while the live weights trained, and "
                f"evaluation reads the EMA copy -- invisible in the curve."
            )


def resolve_base_checkpoint(env: dict[str, Any]) -> Optional[Path]:
    """`$MOL_ROOT_DIR/checkpoint/mol-1-base.pt`, from the spec's env.

    The spec's own `MOL_ROOT_DIR` wins over this process's, because the spec
    is what the worker will run under. Returns None when neither sets one,
    which `apply_checkpoint_default` then reports rather than guessing.
    """
    root = env.get("MOL_ROOT_DIR") or os.environ.get("MOL_ROOT_DIR")
    return Path(str(root)) / BASE_CHECKPOINT_RELATIVE if root else None


def apply_checkpoint_default(flags: dict[str, Any],
                             env: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Default `load_checkpoint_path` to the released weights.

    Returns the override to apply, or None to leave the flags alone.

    WHY THIS EXISTS. `mol/runner/train.py:502` is a bare
    `if self.configs.load_checkpoint_path:` -- an empty value loads nothing
    and trains from random init, silently. xid 382 did exactly that for 100
    steps: it folds nothing (eval mse 298 against a loaded model's 96) and
    every zero-initialised head sits at its uniform-logit value forever
    (`resolved_loss` pinned at ln(2), `distogram_loss` at ln(64)). The run
    looks healthy unless you recognise those constants.

    Three cases, and the middle one is why "absent" and "empty" must stay
    distinguishable:

    * key absent        -> the released weights. Nothing was provided.
    * key present, ""   -> random init, on purpose (xid 382's ablation).
                           Kept expressible, but it now has to be asked for.
    * key present, path -> that path, untouched.
    """
    if "load_checkpoint_path" in flags:
        if str(flags["load_checkpoint_path"]) == RANDOM_WEIGHTS:
            logger.warning(
                "load_checkpoint_path is empty: training from RANDOM INIT. "
                "No weights are loaded, the zero-initialised heads stay at "
                "uniform logits, and the loss curve still looks plausible. "
                "Omit the flag to start from %s.", BASE_CHECKPOINT_RELATIVE)
        return None

    default = resolve_base_checkpoint(env)
    if default is None:
        raise LaunchConfigError(
            "no load_checkpoint_path and no MOL_ROOT_DIR to derive one from. "
            "Set MOL_ROOT_DIR in the spec's env, pass "
            "--set load_checkpoint_path=/path/to/weights.pt, or ask for an "
            "untrained model with --set load_checkpoint_path=")
    logger.info("load_checkpoint_path defaulted to %s", default)
    return {"flags": {"load_checkpoint_path": str(default)}}


def check_checkpoint_exists(flags: dict[str, Any]) -> None:
    """A named checkpoint must be there, checked before the cluster spins up.

    Not a redundant guard: the trainer's own failure for a missing path is a
    `FileNotFoundError` minutes into a job, after provisioning. An empty
    value is the deliberate random-init case and is left alone.
    """
    path = str(flags.get("load_checkpoint_path", RANDOM_WEIGHTS))
    if path and not Path(path).exists():
        raise LaunchConfigError(
            f"load_checkpoint_path={path} does not exist. Fix the path, or "
            f"ask for an untrained model with --set load_checkpoint_path=")


#: The biotite version each prepared corpus's bioassembly pickles were
#: written with. Measured, not assumed: eight pickles from every directory
#: were unpickled under both 1.6.0 and 1.7.1, and each corpus loads cleanly
#: under exactly one of them and fails on 100% of files under the other.
#:
#: A biotite `BondList` does not survive a version change in EITHER
#: direction. 1.7.1 pickles carry a `_from_state` reconstructor that 1.6.0
#: has no attribute for (`AttributeError`); 1.6.0 pickles replay a
#: `__new__` signature that 1.7.1 widened (`TypeError: BondList.__new__()
#: missing 1 required positional argument: 'atom_count'`). So the two
#: corpora here are mutually exclusive, and a run that mixes them cannot be
#: made to work by choosing a pin -- it needs one of them rebuilt.
#:
#: This is worth a submit-time check rather than a line in a doc because of
#: how the failure presents: `dataset.py` retries a failed sample ten times
#: and then raises `UnboundLocalError: cannot access local variable 'data'`,
#: which names neither pickle nor biotite. Run 423 burned 37 minutes and
#: 6,738 tracebacks reaching 0 training steps on exactly this.
#:
#: Datasets absent from this table get no opinion -- the three stock
#: MOL_ROOT-rooted corpora have no data on this cluster, so there was
#: nothing to measure and guessing would be worse than staying quiet.
PICKLE_BIOTITE: dict[str, str] = {
    "protenix": "1.6.0",
    "protenix_recentPDB": "1.6.0",
    "protenix_posebusters": "1.6.0",
    "design_train": "1.7.1",
    "design_eval": "1.7.1",
    # A prepared LOCAL directory, deliberately not declared in
    # mol/config/data.py -- the notebook reads it by path. It is here
    # because `mol.design.audit.check_pickles_readable` still has to name
    # its version, and the typo guard in the tests allows exactly this one.
    "design_demo": "1.7.1",
    "design_overfit": "1.7.1",   # reads design_train/bioassembly
    "pharma_targets": "1.7.1",
}

#: What the workers get when `job.pip` carries no biotite pin. Stated by
#: `config/train/generator.yaml` ("Worker nodes run the image's 1.6.0") and
#: matched by the cluster interpreter at /home/ray/anaconda3.
IMAGE_BIOTITE = "1.6.0"


def check_biotite_pin(flags: dict[str, Any], job: dict[str, Any]) -> None:
    """Refuse a run whose datasets cannot be read by the biotite it installs.

    Reads the pin out of `job.pip` and compares it against `PICKLE_BIOTITE`
    for every dataset the run touches. Only the submitter calls this: by the
    time a worker runs, the pin has already been installed, and re-reading
    the YAML there would re-raise on a run whose pin was overridden at
    submit with `--pip`.
    """
    names = []
    for key in ("data.train_sets", "data.test_sets"):
        value = flags.get(key) or []
        names += [value] if isinstance(value, str) else list(value)

    wanted: dict[str, list[str]] = {}
    for name in names:
        version = PICKLE_BIOTITE.get(str(name))
        if version:
            wanted.setdefault(version, []).append(str(name))
    if not wanted:
        return

    if len(wanted) > 1:
        detail = "; ".join(f"{v} for {', '.join(sorted(n))}"
                           for v, n in sorted(wanted.items()))
        raise LaunchConfigError(
            f"these datasets need different biotite versions to unpickle -- "
            f"{detail}. No pin satisfies both; re-prepare one corpus under "
            f"the other's version, or run them as two jobs.")

    need, used_by = next(iter(wanted.items()))
    pins = [str(entry) for entry in (job.get("pip") or [])
            if str(entry).replace(" ", "").startswith("biotite==")]
    have = pins[-1].split("==", 1)[1].strip() if pins else IMAGE_BIOTITE
    if have == need:
        return

    fix = ("--no-pip" if need == IMAGE_BIOTITE and len(pins) == 1
           else f"--pip biotite=={need}")
    raise LaunchConfigError(
        f"{', '.join(sorted(used_by))} was written with biotite {need}, but "
        f"this job installs {have} "
        f"({'job.pip in the spec' if pins else 'no pin -- the image default'})"
        f". Every sample would fail to unpickle and the dataset would raise "
        f"UnboundLocalError after ten retries. Pass {fix}.")


#: The Ray resource an Anyscale node group advertises. Printed by
#: `ray status` as `anyscale/node-group:1xa100-40gb-12cpu-85gb`, so the
#: value a user passes to `--instance-type` is the part after the colon.
NODE_GROUP_RESOURCE: str = "anyscale/node-group:{}"

#: How much of that resource a worker asks for. A node group advertises one
#: unit per NODE, so asking for a whole unit would let only one worker onto
#: a node that has several GPUs. A sliver expresses "must be this kind of
#: node" without expressing "must be alone on it", which is the whole
#: intent -- the GPU count is what actually rations placement.
NODE_GROUP_SHARE: float = 0.001


def worker_resources(spec: Any) -> Optional[dict[str, float]]:
    """``resources_per_worker`` for this spec's placement constraints.

    GPUs ration placement; `instance_type` narrows WHICH nodes qualify.
    They are separate keys in one dict because Ray treats every entry as a
    conjunction -- a worker needs all of them -- which is exactly the
    meaning wanted: this many GPUs, on that node group.

    Returns None when nothing is constrained, because `ScalingConfig`
    distinguishes an empty dict from absent and a CPU smoke test must keep
    asking for nothing.
    """
    resources: dict[str, float] = {}
    if spec.gpus_per_worker:
        resources["GPU"] = float(spec.gpus_per_worker)
    instance_type = getattr(spec, "instance_type", None)
    if instance_type:
        resources[NODE_GROUP_RESOURCE.format(instance_type)] = NODE_GROUP_SHARE
    return resources or None


def resolve_resume(flags: dict[str, Any]) -> Optional[Path]:
    """
    The latest checkpoint of this run, if it has one.

    The run directory is `{base_dir}/{run_name}` and `run_name` is stable
    across attempts, so restarting a run finds its own checkpoints. Resuming
    without this silently begins again at step 0 with a fresh LR schedule,
    which looks exactly like training.
    """
    from dfutils.resource import latest_checkpoint

    base_dir, run_name = flags.get("base_dir"), flags.get("run_name")
    if not base_dir or not run_name:
        return None
    return latest_checkpoint(Path(base_dir) / str(run_name) / "checkpoints")


def build_config(spec: RunSpec, argv: list[str]) -> dict[str, Any]:
    """The payload `train_fn` receives, identical in every launch mode."""
    resume = resolve_resume(spec.flags)
    if resume:
        logger.info("resuming run %s from %s", spec.flags.get("run_name"), resume)
    else:
        logger.info("run %s has no checkpoint; starting from step 0",
                    spec.flags.get("run_name"))
    return {
        "argv": argv,
        "env": dict(spec.env),
        "resume_from": str(resume) if resume else None,
        # Carried so the WORKER can re-resolve on every attempt; see
        # `train_fn`. Only `base_dir` and `run_name` are read, but the
        # whole flag dict goes rather than two strings, so a later change
        # to `resolve_resume` does not need the payload widened to match.
        "flags": dict(spec.flags),
    }


def run_label(spec: RunSpec) -> str:
    """What this run is called everywhere a human looks.

    `<xid>_<name>`, the same string as the run directory, the wandb run and
    the job metadata. Falls back to the spec's own name only when a spec
    carries no `run_name` -- which `submit_sft.py` always sets, so the
    fallback is for a hand-rolled spec rather than a normal run.
    """
    return str(spec.flags.get("run_name") or spec.name)


def run(spec: RunSpec, argv: list[str], storage_path: Optional[str] = None,
        max_failures: int = 0, retry_oom: bool = False) -> Any:
    """
    Hand `train_fn` to Ray Train. ``num_workers == 0`` is its local mode.

    `retry_oom=False` makes an out-of-memory failure end the run instead of
    spending a retry on an attempt that fails identically -- see
    `dfutils.launch.raytrain`. It only bites when `max_failures > 0`; at the
    default of 0 nothing is retried anyway.
    """
    from ray.train import FailureConfig, RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    # BEFORE TorchTrainer is constructed: the trainer resolves its failure
    # policy at construction, so a patch applied afterwards is ignored.
    if not retry_oom and max_failures != 0:
        from dfutils.launch.raytrain import install_no_retry_on_oom

        install_no_retry_on_oom()

    config = build_config(spec, argv)
    scaling = ScalingConfig(
        num_workers=spec.num_workers,
        use_gpu=bool(spec.gpus_per_worker),
        resources_per_worker=worker_resources(spec),
        accelerator_type=spec.accelerator_type,
    )
    # `RunConfig.name` is what the Anyscale and Ray dashboards label the run
    # with, and what names Ray Train's artifacts directory. It must be the
    # RUN's identity (`<xid>_<name>`), not the SPEC's: `spec.name` comes from
    # the YAML, so it is the same string for every run built from it and
    # every job showed up as "mol1-sft" with no way to tell them apart. It
    # also meant every run shared one artifacts directory.
    run_config = RunConfig(
        name=run_label(spec),
        storage_path=storage_path,
        failure_config=FailureConfig(max_failures=max_failures),
    )
    trainer = TorchTrainer(
        train_fn,
        train_loop_config=config,
        scaling_config=scaling,
        run_config=run_config,
    )
    return trainer.fit()


def build_spec(args: argparse.Namespace) -> tuple[RunSpec, list[str]]:
    """Read the YAML, apply overrides, validate, and render argv once."""
    overrides: list[dict[str, Any]] = [
        {"flags": RunSpec.parse_overrides(args.set)}
    ]
    if args.num_workers is not None:
        overrides.append({"num_workers": args.num_workers})
    if args.gpus_per_worker is not None:
        overrides.append({"gpus_per_worker": args.gpus_per_worker})
    # `getattr`, for the same reason as `--pip` below: `build_spec` is
    # called with hand-built namespaces too, and a flag added later must
    # not break a caller that predates it.
    #
    # `is not None`, not truthiness: an empty string is how a caller CLEARS
    # a constraint the spec set, and `RunSpec.override` normalises it back
    # to None. Truthiness would silently ignore that.
    instance_type = getattr(args, "instance_type", None)
    if instance_type is not None:
        overrides.append({"instance_type": instance_type})
    accelerator_type = getattr(args, "accelerator_type", None)
    if accelerator_type is not None:
        overrides.append({"accelerator_type": accelerator_type})
    if args.run_name:
        overrides.append({"flags": {"run_name": args.run_name}})
    # `getattr`, because `--pip` lives on submit_sft.py's parser and not in
    # `add_common_args`: the worker-side entrypoint never reads `job.pip`,
    # since by the time it runs the packages are already installed. `[]`
    # from `--no-pip` is meaningful and must not be confused with `None`.
    pip = getattr(args, "pip", None)
    if pip is not None:
        overrides.append({"job": {"pip": list(pip)}})

    # Resolved against the merged flags/env, so `--set` still decides and
    # the default only fills a gap. Re-merged rather than mutated: RunSpec is
    # frozen, and `as_record` promises exactly one value per key.
    probe = RunSpec.from_yaml(args.spec, *overrides, list_keys=LIST_FLAGS)
    fallback = apply_checkpoint_default(probe.flags, probe.env)
    if fallback:
        overrides.append(fallback)

    spec = RunSpec.from_yaml(args.spec, *overrides, list_keys=LIST_FLAGS)
    check_flag_names(spec.flags)
    check_checkpoint_exists(spec.flags)
    check_design_consistency(spec.flags)
    argv = validate(spec, required=REQUIRED_FLAGS, path_flags=PATH_FLAGS)
    return spec, argv


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Shared by train_sft.py and submit_sft.py, so the two cannot diverge."""
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC,
                        help="YAML base spec")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a flag; repeatable")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="0 = in-process, no Ray; N = N Ray Train workers")
    parser.add_argument("--gpus-per-worker", type=int, default=None,
                        help="0 runs on CPU -- for smoke tests, not training")
    parser.add_argument("--instance-type", default=None, metavar="NODE_GROUP",
                        help="pin workers to an Anyscale node group, as named "
                             "by `ray status` (anyscale/node-group:NAME). "
                             "Pass '' to clear one the spec set")
    parser.add_argument("--accelerator-type", default=None, metavar="CHIP",
                        help="pin workers to a Ray accelerator type, e.g. "
                             "A100-80G, A100-40G, H100")
    parser.add_argument("--run-name", default=None, help="override run_name")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved spec and argv, submit nothing")


def main(argv_in: Optional[list[str]] = None) -> int:
    """`python -m mol.launch.sft` -- works from any cwd, unlike a loose script."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--storage-path", default=None,
                        help="Ray Train run storage; shared path on multi-node")
    parser.add_argument("--max-failures", type=int, default=0,
                        help="worker-group restarts on failure or preemption")
    parser.add_argument("--retry-oom", action="store_true",
                        help="let an OOM spend a retry like any other error "
                             "(default: an OOM ends the run)")
    args = parser.parse_args(argv_in)
    # The same format mol/runner/train.py:802 uses. basicConfig is a no-op
    # once the root logger has handlers, so under --num-workers 0 -- where
    # the trainer runs in this very process -- whichever call lands first
    # wins. Matching the format means it does not matter which.
    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s,%(msecs)-3d %(levelname)-8s "
                "[%(filename)s:%(lineno)s %(funcName)s] %(message)s"),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    spec, argv = build_spec(args)

    if args.dry_run:
        record = spec.as_record()
        record["resume_from"] = build_config(spec, argv)["resume_from"]
        # What the dashboards will call this run. In the record because it
        # is derived, not configured -- and because "which run is this in
        # the dashboard" was unanswerable before it had its own line.
        record["run_label"] = run_label(spec)
        # print, not logger: under --dry-run this IS the command's
        # output. Logging it would send it to stderr behind a level
        # prefix and stop `--dry-run | jq` working.
        print(json.dumps(record, indent=2, sort_keys=True, default=str))
        print("\nargv:\n  " + " ".join(argv))
        return 0

    run(spec, argv, storage_path=args.storage_path,
        max_failures=args.max_failures,
        retry_oom=getattr(args, "retry_oom", False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
