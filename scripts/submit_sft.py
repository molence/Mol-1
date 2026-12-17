#!/usr/bin/env python3
"""
Submit the finetuning training run to a cluster.

    # an Anyscale job - Default behavior.
    scripts/submit_sft.py --num-workers 8
    scripts/submit_sft.py --target anyscale --num-workers 8

        # a Ray cluster -- the local one by default
    scripts/submit_sft.py --target ray --num-workers 1
    scripts/submit_sft.py --target ray --address http://127.0.0.1:8265

    # Overrides: `KEY=VALUE` on the train_sft.py / submit_sft.py command line.

"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Importable here but not on a worker node, so shipped with the job. These
# are editable installs under /mnt/user_storage, which only the submitting
# node mounts. Note `structure_processing` is the package name; its
# repository is called `protein`, and probing for `protein` finds nothing.
SHIP_MODULES: tuple[str, ...] = ("dfutils", "structure_processing")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dfutils.launch import package_dirs  # noqa: E402
from dfutils.launch.anyscale import job_config  # noqa: E402
from dfutils.launch.anyscale import submit as submit_anyscale  # noqa: E402
from dfutils.launch.rayjob import DEFAULT_EXCLUDES, RayJobSpec  # noqa: E402
from dfutils.launch.rayjob import submit_job as submit_ray  # noqa: E402
from dfutils.versioning import mint_id  # noqa: E402
from mol.launch.sft import (  # noqa: E402
    add_common_args, build_spec, check_biotite_pin)

#: Steps `--profile` records when given no number.
#:
#: ONE. xid 504 asked for 8 and the worker was OOM-killed summarising them
#: -- 9.5 GB of events on a 162 GB node. A single step of this model is
#: already hundreds of thousands of kernel launches, which is plenty for an
#: operator table, and the table is the thing that gets read.
PROFILE_DEFAULT_STEPS = 1


def entrypoint(args: argparse.Namespace, run_name: str) -> str:
    """
    The command the cluster runs: train_sft.py, with our own arguments.

    `python -m` rather than a path, so it does not depend on the job's
    working directory. `--spec` is made relative to the repository root so it
    resolves against the uploaded tree rather than this machine's paths.
    """
    spec_path = Path(args.spec).resolve()
    try:
        spec_arg = str(spec_path.relative_to(REPO))
    except ValueError:
        spec_arg = str(spec_path)

    parts = ["python", "-m", "mol.launch.sft", "--spec", spec_arg,
             "--run-name", run_name]
    for item in args.set:
        parts += ["--set", item]
    if args.num_workers is not None:
        parts += ["--num-workers", str(args.num_workers)]
    if args.gpus_per_worker is not None:
        parts += ["--gpus-per-worker", str(args.gpus_per_worker)]
    # Forwarded to the WORKER entrypoint, because `ScalingConfig` is built
    # there (`mol.launch.sft.run_ray`) and not here. Omitted when None so
    # the spec's own value stands; an empty string is forwarded, because
    # that is how the spec's value is cleared.
    if getattr(args, "instance_type", None) is not None:
        parts += ["--instance-type", args.instance_type]
    if getattr(args, "accelerator_type", None) is not None:
        parts += ["--accelerator-type", args.accelerator_type]
    if args.max_failures:
        parts += ["--max-failures", str(args.max_failures)]
    # Only meaningful alongside a retry budget, and the worker is where the
    # policy is installed -- so it has to travel in the entrypoint.
    if getattr(args, "retry_oom", False):
        parts += ["--retry-oom"]
    if args.storage_path:
        parts += ["--storage-path", args.storage_path]
    if getattr(args, "smoke", False):
        # The job runs train_sft.py --dry-run: it exercises upload, env vars,
        # imports and spec resolution ON THE CLUSTER, and starts no training.
        parts += ["--dry-run"]
    return " ".join(shlex.quote(p) for p in parts)


def ray_spec(args: argparse.Namespace, spec, run_name: str) -> RayJobSpec:
    job = spec.job or {}
    runtime_env: dict[str, Any] = {
        "working_dir": str(REPO),
        "excludes": list(job.get("excludes") or DEFAULT_EXCLUDES),
    }
    if spec.env:
        runtime_env["env_vars"] = dict(spec.env)
    # mol/ travels in working_dir; dfutils is an editable install pointing at
    # a path only the submitting node mounts, so it has to be shipped too.
    runtime_env["py_modules"] = package_dirs(*SHIP_MODULES)
    if job.get("pip"):
        runtime_env["pip"] = list(job["pip"])
    return RayJobSpec(
        entrypoint=entrypoint(args, run_name),
        runtime_env=runtime_env,
        # No submission_id: Ray generates a unique one. The xid is the RUN's
        # identity -- wandb id, folder name, display name -- and overloading
        # it as Ray's per-submission id made resubmitting a run, which is the
        # whole point of passing an xid, fail as a duplicate.
        metadata={"project": str(spec.flags.get("project", "")),
                  "run_name": run_name},
        entrypoint_num_cpus=job.get("entrypoint_num_cpus"),
        # Not entrypoint_num_gpus: the GPUs belong to the Ray Train workers.
        # A driver that also reserves one deadlocks a single-GPU cluster
        # against its own workers, and the job just sits in PENDING.
    )


def anyscale_spec(args: argparse.Namespace, spec, run_name: str):
    """An `anyscale.job.models.JobConfig` -- the SDK's own type, not a mirror."""
    job = spec.job or {}
    return job_config(
        name=run_name,
        entrypoint=entrypoint(args, run_name),
        image_uri=job.get("image_uri"),
        compute_config=job.get("compute_config"),
        working_dir=str(REPO),
        excludes=list(job.get("excludes") or DEFAULT_EXCLUDES),
        env_vars=dict(spec.env),
        py_modules=package_dirs(*SHIP_MODULES),
        requirements=list(job["pip"]) if job.get("pip") else None,
        max_retries=args.max_failures,
    )


#: Env var carrying the submit command to the worker, where `mol.runner.train`
#: attaches it to the W&B run config.
#:
#: An env var and NOT a `--set` flag: the argv renderer rejects whitespace
#: inside a rendered value (`dfutils.launch.cli.flag_argv`), and Mol-1's own
#: parser zips argv into `--key value` pairs, so a command string passed as a
#: flag would be silently truncated at its first space and every flag after it
#: would mis-pair. The env path has no such ambiguity.
SUBMIT_COMMAND_ENV: str = "MOL_SUBMIT_COMMAND"


def submit_command(argv_in: Optional[list[str]], xid: str) -> str:
    """The exact command that launched this run, as a re-runnable string.

    Re-running it reproduces the run rather than merely resembling it, which
    is the whole point: `--xid` is injected when it was not given, so the
    replay lands on the same run folder and the same W&B run instead of
    minting a fresh id. Without that the recorded command would silently
    describe a *different* run every time it was used.

    Paths are repo-relative so the string is copy-pasteable from the W&B UI
    into a shell sitting in the repo root, which is where it would be used.
    """
    argv = list(sys.argv[1:] if argv_in is None else argv_in)
    if "--xid" not in argv:
        # Prepended, not appended, so it reads first -- and so it survives
        # being truncated by a UI that elides long strings in the middle.
        argv = ["--xid", xid] + argv
    return " ".join(shlex.quote(token)
                    for token in ["python3", "scripts/submit_sft.py", *argv])


def main(argv_in: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    # Defaults to the Ray cluster you are already on. An Anyscale job
    # provisions billable infrastructure, so it has to be asked for by name.
    parser.add_argument("--target", choices=("ray", "anyscale"), default="ray",
                        help="ray = any Ray cluster incl. the local one "
                             "(default); anyscale = a new Anyscale job")
    parser.add_argument("--address", default=None,
                        help="Ray dashboard address; default RAY_ADDRESS or "
                             "http://127.0.0.1:8265")
    parser.add_argument("--name", required=True,
                        help="short run name, e.g. 'lora-r16'")
    parser.add_argument("--xid", default=None, metavar="XID",
                        help="xid of a run to resume: same folders, same "
                             "wandb run. Omit to mint a new xid.")
    parser.add_argument("--max-failures", type=int, default=0,
                        help="worker-group restarts on failure or preemption")
    parser.add_argument("--retry-oom", action="store_true",
                        help="let an OOM spend a retry like any other error. "
                             "Off by default: the next attempt runs the same "
                             "config on the same sample and fails identically")
    parser.add_argument("--storage-path", default=None,
                        help="Ray Train run storage; shared path on multi-node")
    parser.add_argument("--smoke", action="store_true",
                        help="submit a job that only resolves and prints the "
                             "spec -- proves the submit path without training")
    parser.add_argument("--profile", type=int, default=None, metavar="STEPS",
                        nargs="?", const=PROFILE_DEFAULT_STEPS,
                        help=f"record STEPS training steps with torch.profiler "
                             f"(default {PROFILE_DEFAULT_STEPS}) and print the "
                             f"operator table. Shorthand for --set "
                             f"profile_steps=STEPS; --set profile_start=N moves "
                             f"the window, --set profile_trace=true also writes "
                             f"a chrome trace (gigabytes -- see profiling.py)")
    # Both write `args.pip`, so build_spec reads one value: a list replaces
    # the spec's `job.pip` outright, and `--no-pip` empties it. `None` --
    # neither flag given -- leaves the YAML alone. Mutually exclusive
    # because "clear it, then add one" is better said as a plain `--pip`.
    pip_group = parser.add_mutually_exclusive_group()
    pip_group.add_argument("--pip", action="append", default=None,
                           metavar="SPEC",
                           help="replace the spec's job.pip; repeatable, "
                                "e.g. --pip biotite==1.6.0")
    pip_group.add_argument("--no-pip", action="store_const", const=[],
                           dest="pip",
                           help="install nothing extra -- use the image's "
                                "own packages")
    args = parser.parse_args(argv_in)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")  # submit only; no trainer here

    # One identity, three uses: the folder under base_dir, the wandb display
    # name, and -- as the bare xid -- the wandb run id, so `resume="allow"`
    # continues one chart instead of starting a second beside it.
    xid = mint_id(args.xid)
    run_name = f"{xid}_{args.name}"
    args.run_name = run_name
    args.set = list(args.set) + [f"wandb_id={xid}"]

    # Expanded into `--set` rather than carried as its own argument, so it
    # travels to the worker through the forwarding that already exists and
    # lands in the recorded submit command. `profile_start` is NOT set here:
    # the config default already skips the unrepresentative first steps, and
    # a run that wants a different window says so with --set.
    if args.profile:
        args.set = args.set + [f"profile_steps={int(args.profile)}"]

    # Resolve the spec exactly as the cluster will, so validation and the dry
    # run describe the run that is actually about to happen.
    spec, argv = build_spec(args)
    # After build_spec, so it judges the pip list `--pip`/`--no-pip` actually
    # resolved to. Submit-side only -- see the function's docstring.
    check_biotite_pin(spec.flags, spec.job)

    # After build_spec, so the recorded command is the one that passed
    # validation rather than one that might not have.
    command = submit_command(argv_in, xid)
    spec.env[SUBMIT_COMMAND_ENV] = command

    builder = ray_spec if args.target == "ray" else anyscale_spec
    job = builder(args, spec, run_name)

    if args.dry_run:
        from dfutils.cli import redact

        record = spec.as_record()
        record["env"] = redact(spec.env)
        # print, not logger: under --dry-run this IS the command's
        # output. Logging it would send it to stderr behind a level
        # prefix and stop `--dry-run | jq` working.
        print(json.dumps({"target": args.target, "xid": xid,
                          "spec": record}, indent=2, sort_keys=True, default=str))
        from mol.launch.sft import build_config

        resume = build_config(spec, argv)["resume_from"]
        print("\nresume_from:\n  " + (resume or
              "nothing -- no checkpoint found for this run_name, so this "
              "starts from step 0"))
        print("\nsubmit command (recorded to W&B):\n  " + command)
        print("\nentrypoint:\n  " + job.entrypoint)
        print("\ntrainer argv:\n  " + " ".join(argv))
        if args.target == "ray":
            print("\nsubmit:\n  " + submit_ray(job, args.address, dry_run=True))
        else:
            print("\nJobConfig:\n" + json.dumps(
                submit_anyscale(job, dry_run=True), indent=2, default=str))
        return 0

    if args.target == "ray":
        submission_id = submit_ray(job, args.address)
        address = args.address or "http://127.0.0.1:8265"
        logger.info("submitted %s as run %s", submission_id, run_name)
        logger.info("  logs:   ray job logs -f --address %s %s", address, submission_id)
        logger.info("  status: ray job status --address %s %s", address, submission_id)
        logger.info("  stop:   ray job stop --address %s %s", address, submission_id)
    else:
        logger.info("submitted %s as run %s", submit_anyscale(job), run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
