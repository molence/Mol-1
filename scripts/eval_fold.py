#!/usr/bin/env python3
"""Fold an eval set with ONE checkpoint, through the Mol-1 INFERENCE path.

    python3 scripts/eval_fold.py \\
      --checkpoint .../checkpoints/1999.pt \\
      --input /mnt/shared_storage/mol1/inference/eval_cfg \\
      --output-dir /mnt/shared_storage/runs/mol1-sft/00000534_design-abselector

    # the whole run has ONE id, so stopping it is one command
    ray job stop --address http://127.0.0.1:8265 <submission_id>

WHAT IS HERE AND WHAT IS NOT
----------------------------
The mechanics of a fan-out run -- composing a job, submitting it, re-entering
inside the cluster, gathering results, consolidating, reporting -- are not
folding-specific and live in `dfutils.launch.rayjob.RayTaskWorkflow`. This
file answers only what is about FOLDING.

There is no mode flag. Running this script means ONE thing: submit the job.
A run does re-enter itself twice, but neither role belongs in the interface:
the driver is the generic `dfutils.launch.rayjob`, and one task is
`--fold-one <json>`, suppressed from `--help` because it is the body of a
task rather than something to type. It stays pasteable, which is the point --
you can debug a single complex by hand.

ALREADY-FOLDED COMPLEXES ARE ALWAYS SKIPPED
-------------------------------------------
Read from the OUTPUT, not from bookkeeping: a complex with structures on
disk is done, whether this run folded it, an earlier one did, or a job was
killed after it published. So rerunning the same command is how you finish a
partial run, and it costs nothing for the parts already done. To refold
something, delete its structures.

GPU SIZE AND HOW MUCH CLUSTER TO CLAIM
--------------------------------------
`--accelerator` names the shape every task runs on. Getting it wrong is a
crash, not a slowdown: this set reaches 5,988 tokens, an L4 is 22 GiB and
OOMs at ~1,300, and a 40 GB A100 at ~2,000 -- about the median here. So the
default is 80G and "any GPU node" is something you ask for.

`--workers` caps how many fold at once, and is the lever on cost. The cap is
held by not submitting: a queued task still counts as demand, so submitting
all of them at once would have an autoscaling cluster raise a node apiece.

Output:

    <output_dir>/folding/<step>/<name>/structures/<name>_sample_<rank>.cif
    <output_dir>/folding/<step>/<name>/confidence/<name>_summary_confidence_*.json
    <output_dir>/folding/<step>/fold_report.json       counts + failures
    <output_dir>/folding/<step>/results.csv            refold_score.py

One directory per complex: a complex is folded by one task, fails on its
own and is refolded on its own, so it is the unit its outputs are grouped
by. `9HVW/` holds everything 9HVW produced.

The step comes from the checkpoint filename (`train.py` writes `<step>.pt`),
so `1999.pt` lands in `folding/1999/` whatever order checkpoints are folded
in. A non-numeric stem is kept, so the released baseline lands in
`folding/mol-1-base/` beside it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dfutils.launch import package_dirs  # noqa: E402
from dfutils.launch.rayjob import (  # noqa: E402
    DEFAULT_EXCLUDES,
    RayTaskWorkflow,
    TaskSpec,
)

#: Shipped to the cluster: `mol/` rides in `working_dir`, but these are
#: editable installs pointing at paths only the submitting node mounts.
SHIP_MODULES: tuple[str, ...] = ("dfutils", "structure_processing")

#: Written beside the inference JSONs by `prepare_refold_inputs.py`, and not
#: an input. Named rather than pattern-matched so a future report file has to
#: be added here deliberately instead of folded by accident.
#:
#: `all.json` is every complex in ONE entry, for a single-shot run. Folding
#: the directory must not pick it up: that would ask for one structure of all
#: 133 complexes at once, on top of folding each of them separately.
NOT_INPUTS: frozenset[str] = frozenset({"msa_coverage.json", "all.json"})

#: The column `--input` reads paths from when it is handed a CSV. One fixed
#: name rather than a flag: a guess about which column holds paths is a
#: silent way to fold the wrong set.
INPUT_COLUMN = "path"


# ---------------------------------------------------------------------------
# folding
# ---------------------------------------------------------------------------

def resolve_step(checkpoint: str) -> str:
    """The checkpoint's identity, and so the output directory's name."""
    stem = Path(checkpoint).stem
    return stem if stem.isdigit() else stem.replace(".", "_")


def read_input_csv(path: Path) -> list[Path]:
    """The JSONs named by a CSV's `path` column.

    A CSV is how a SELECTION travels. The size report names the entries that
    will OOM, a scoring run names the ones that scored badly, and either can
    be filtered into a column of paths -- so a subset can be folded without
    copying JSONs into a directory of their own.

    A path that does not exist is an error here rather than a failed task
    later: the whole point of naming a subset is that every member of it was
    chosen, so a typo is a mistake to report before a job is submitted.
    """
    import csv  # noqa: PLC0415

    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or INPUT_COLUMN not in reader.fieldnames:
            raise ValueError(f"{path}: no {INPUT_COLUMN!r} column -- it has "
                             f"{list(reader.fieldnames or [])}")
        values = [(row.get(INPUT_COLUMN) or "").strip() for row in reader]

    named = [Path(v) for v in values if v]  # tolerate blank trailing rows
    missing = [str(p) for p in named if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{path}: {len(missing)} of {len(named)} paths do not exist, "
            f"starting with {missing[0]}")
    return named


def collect_inputs(inputs: list[str]) -> list[Path]:
    """The JSONs to fold, from a directory, a CSV, or an explicit list."""
    found: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            found += [p for p in sorted(path.glob("*.json"))
                      if p.name not in NOT_INPUTS]
        elif path.suffix.lower() == ".csv":
            # Before is_file(), or a CSV would be folded as if it were an
            # inference JSON.
            found += read_input_csv(path)
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(f"no such file or directory: {item}")
    # De-duplicate while keeping order: a caller may pass a directory AND one
    # of its files, and folding it twice would just race on the output name.
    seen, unique = set(), []
    for path in found:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def complex_dir(out_root: Path, name: str) -> Path:
    """Where one complex's results live.

    One directory per complex, rather than two flat directories shared by
    the whole run. A complex is the unit of everything here -- it is folded
    by one task, it succeeds or fails on its own, and it is refolded on its
    own -- so it is also the unit its outputs should be grouped by. Flat
    directories made "what did 9HVW produce?" a filename-prefix search
    across 665 files.
    """
    return out_root / name


def published_cifs(out_root: Path) -> list[Path]:
    """Every structure published under `out_root`, across all complexes.

    `_work` is skipped by name: it is the raw inference dump, it holds CIFs
    of its own, and counting those would double every total.
    """
    return sorted(cif for cif in out_root.glob("*/structures/*.cif")
                  if not cif.parts[len(out_root.parts)].startswith("_"))


def already_folded(out_root: Path, name: str) -> bool:
    """Has this complex already produced a structure?"""
    return any((complex_dir(out_root, name) / "structures").glob(f"{name}_sample_*.cif"))


def fold_one_input(checkpoint: str, input_json: Path, out_root: Path,
                   seeds: list[int]) -> int:
    """Fold one complex and publish it. The body of `--fold-one`.

    Mol-1 is imported inside the function because on a cluster this runs in a
    worker that only has the code once the runtime env is unpacked;
    importing at module scope would fail at definition time.
    """
    import shlex

    from mol.config import configs as configs_base, parse_configs
    from mol.config.data import data_configs
    from mol.config.refold import refold_configs_for

    merged = {**configs_base, **{"data": data_configs},
              **refold_configs_for(checkpoint)}
    work = out_root / "_work" / input_json.stem
    arg_str = " ".join(shlex.quote(tok) for tok in [
        "--input_json_path", str(input_json),
        "--dump_dir", str(work),
        "--load_checkpoint_path", checkpoint,
        "--device", "cuda",
        "--seeds", ",".join(str(s) for s in seeds),
    ])
    configs = parse_configs(configs=merged, arg_str=arg_str,
                            fill_required_with_null=True)

    from mol.runner.inference import main as infer_main

    started = time.time()
    infer_main(configs)

    moved = publish(work, out_root, input_json.stem)
    print(f"{input_json.stem}: {moved} structures in "
          f"{(time.time() - started) / 60:.1f} min")
    return 0


def publish(work: Path, out_root: Path, name: str) -> int:
    """Lift one complex's CIFs -- and their confidence summaries -- out of the dump.

        <out_root>/<name>/structures/<name>_sample_<rank>.cif
        <out_root>/<name>/confidence/<name>_summary_confidence_sample_<rank>.json

    The confidence JSONs travel with the structures because the scorer needs
    them for the `protenix_*` columns, and `ranking_score` in particular is
    what `sorted_by_ranking_score` ranks on. Left in `_work` they are
    effectively lost: the scorer reads the published layout, not the dump.
    """
    target = complex_dir(out_root, name)
    structures = target / "structures"
    structures.mkdir(parents=True, exist_ok=True)
    moved = 0
    for cif in work.rglob("*.cif"):
        shutil.copy2(cif, structures / cif.name)
        moved += 1
    summaries = list(work.rglob("*_summary_confidence_sample_*.json"))
    if summaries:
        confidence = target / "confidence"
        confidence.mkdir(parents=True, exist_ok=True)
        for summary in summaries:
            shutil.copy2(summary, confidence / summary.name)
    return moved


# ---------------------------------------------------------------------------
# the workflow: only what RayTaskWorkflow cannot know
# ---------------------------------------------------------------------------

class RefoldWorkflow(RayTaskWorkflow):
    """Fold an eval set with one checkpoint."""

    project = "mol1-refold"
    task_label = "complexes"

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.workers = args.workers
        self.step = resolve_step(args.checkpoint)
        self.out_root = Path(args.output_dir) / "folding" / self.step
        self.inputs = collect_inputs(args.input)
        self._skipped: list[str] = []

    # --- what the workflow asks for ----------------------------------------

    def name(self) -> str:
        return f"refold_{self.step}"

    def runtime_env(self) -> dict:
        return {
            "working_dir": str(REPO),
            "excludes": list(DEFAULT_EXCLUDES),
            "py_modules": package_dirs(*SHIP_MODULES),
            # PATH is deliberately NOT set. Overriding it drops the image's
            # anaconda bin from the worker's path, `python` falls back to a
            # bare /usr/bin/python3, and the job dies on
            # `No module named 'yaml'`. The one thing worth adding there --
            # DockQ -- is scoring-only, on storage a worker does not mount.
            "env_vars": {
                "MOL_ROOT_DIR": os.environ.get(
                    "MOL_ROOT_DIR", "/mnt/shared_storage/.cache/mol1"),
                # Token counts span 322..5,988, so block sizes vary wildly
                # within one worker and the caching allocator fragments.
                # This is the setting the OOM message itself recommends.
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        }

    def spec(self) -> dict:
        """The parsed CLI, as a dict.

        `--input` travels as given -- a directory stays one entry rather than
        133 -- and the driver re-expands it with the same `collect_inputs`
        the submitter used.
        """
        return dict(vars(self.args))

    @classmethod
    def from_spec(cls, spec: dict) -> "RefoldWorkflow":
        return cls(argparse.Namespace(**spec))

    def task_specs(self) -> list[TaskSpec]:
        args = self.args
        specs, self._skipped = [], []
        for input_json in self.inputs:
            if already_folded(self.out_root, input_json.stem):
                self._skipped.append(input_json.stem)
                continue
            specs.append(TaskSpec(
                name=input_json.stem,
                script="scripts/eval_fold.py",
                args=("--fold-one", str(input_json),
                      "--checkpoint", str(args.checkpoint),
                      "--output-dir", str(args.output_dir),
                      "--seeds", str(args.seeds)),
                num_gpus=1,
                # A placement label, not a quantity -- hence the sliver.
                # `num_gpus` stays the real capacity bound. Empty means any
                # GPU node, which this cluster reads as "including 22 GiB
                # L4s", so it is a choice rather than a default.
                resources=({f"anyscale/accelerator_shape:{args.accelerator}": 0.001}
                           if args.accelerator else None),
            ))
        return specs

    def skipped(self) -> list[str]:
        return self._skipped

    def driver_resources(self) -> dict | None:
        if not self.args.driver_node_group:
            return None
        # Keep the DRIVER off spot. Tasks are preemptible work -- losing one
        # costs one complex, and the next run picks it up. The driver is not:
        # it holds the whole fan-out, so if its node dies the run dies with
        # it. That is exactly how an earlier run ended, with the dashboard
        # unable to reach the driver's host at all.
        return {f"anyscale/node-group:{self.args.driver_node_group}": 0.001}

    # --- reporting ---------------------------------------------------------

    def before_tasks(self, specs, skipped) -> None:
        print(f"step {self.step}: {len(specs)} to fold, "
              f"{len(skipped)} already done", flush=True)
        print(f"  accelerator: {self.args.accelerator or 'any GPU node'}",
              flush=True)
        print(f"  workers    : {self.workers or 'no cap'}", flush=True)

    def on_submitted(self, submission_id: str) -> None:
        """Keep the id beside the output it will produce.

        It is the only handle on the run -- what `ray job stop` takes -- and
        a terminal that has scrolled is not a record.
        """
        self.out_root.mkdir(parents=True, exist_ok=True)
        with open(self.out_root / "submit_manifest.json", "w") as handle:
            json.dump({"submission_id": submission_id, "step": self.step,
                       "checkpoint": str(self.args.checkpoint),
                       "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                      handle, indent=2)

    def report_path(self) -> Path:
        self.out_root.mkdir(parents=True, exist_ok=True)
        return self.out_root / "fold_report.json"

    def consolidate(self, results, skipped) -> dict:
        report = super().consolidate(results, skipped)
        report |= {
            "step": self.step,
            "checkpoint": str(self.args.checkpoint),
            "n_structures": len(published_cifs(self.out_root)),
        }
        return report

    def after_tasks(self, results, report) -> None:
        print(f"structures : {report['n_structures']} cif under "
              f"{self.out_root}/<complex>/structures/", flush=True)
        if report["n_failed"]:
            print("rerun the same command to retry the failures -- the "
                  "complexes already folded cost nothing.", flush=True)
        print(f"next       : scripts/refold_score.py --step-dir {self.out_root}",
              flush=True)


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", nargs="+",
                    help=f"a DIRECTORY of inference JSONs, a CSV with a "
                         f"{INPUT_COLUMN!r} column naming them, or the files "
                         f"themselves. See scripts/prepare_refold_inputs.py")
    ap.add_argument("--output-dir", required=True,
                    help="the RUN directory; output goes under "
                         "<output_dir>/folding/<step>/")
    ap.add_argument("--seeds", default="101",
                    help="comma-separated. More than one is what makes "
                         "lddt/complex/*.rank1 meaningful at scoring time.")
    ap.add_argument("--accelerator", default="1xA100-80G",
                    help="Anyscale accelerator shape every task runs on.")
    ap.add_argument("--workers", type=int, default=1,
                    help="how many complexes fold at once. This is the lever "
                         "on how much cluster the run claims: tasks are only "
                         "submitted as workers free up, so an autoscaler sees "
                         "demand for this many nodes and no more. 0 removes "
                         "the cap.")
    ap.add_argument("--driver-node-group", default="head",
                    help="pin the DRIVER to this Anyscale node group; the "
                         "default keeps it on the non-preemptible head node")
    ap.add_argument("--address", default=None,
                    help="Ray DASHBOARD address; None reads RAY_ADDRESS then "
                         "falls back to the local dashboard")
    ap.add_argument("--dry-run", action="store_true")
    # The body of one task -- built by task_specs(), not typed by hand.
    ap.add_argument("--fold-one", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not os.path.isfile(args.checkpoint):
        print(f"no such checkpoint: {args.checkpoint}", file=sys.stderr)
        return 2

    out_root = Path(args.output_dir) / "folding" / resolve_step(args.checkpoint)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    if args.fold_one:
        source = Path(args.fold_one)
        if not source.is_file():
            print(f"no such input json: {source}", file=sys.stderr)
            return 2
        out_root.mkdir(parents=True, exist_ok=True)
        return fold_one_input(args.checkpoint, source, out_root, seeds)

    if not args.input:
        print("--input is required", file=sys.stderr)
        return 2
    try:
        workflow = RefoldWorkflow(args)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    if not workflow.inputs:
        print(f"no .json inputs found in {args.input}", file=sys.stderr)
        return 2

    print(f"checkpoint : {args.checkpoint}")
    print(f"inputs     : {len(workflow.inputs)} json")
    print(f"output     : {out_root}")
    workflow.submit(address=args.address, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
