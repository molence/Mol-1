"""A torch profiler over a window of training steps.

WHY THIS EXISTS
---------------
Step time is the only number that settles an optimisation argument, and it
is the one thing a loss curve cannot tell you. Every candidate in
`docs/sft/` -- the chain permutation, the metric syncs, the codebook's
inflated atom count, a fused lDDT mask -- is worth a different amount
depending on what fraction of the step it actually occupies, and the answer
differs by dataset, crop size and `N_cycle`. Guessing at it spends
engineering time on a 2%.

OFF BY DEFAULT, AND CHEAP TO ASK FOR
------------------------------------
`profile_steps: 0` builds nothing and adds no call into the step. A run
that wants a trace sets `profile_steps` to a handful of steps and gets a
Chrome trace plus a printed table of the heaviest operators, then is
expected to turn it back off: the profiler holds every recorded event in
memory and the trace for a few hundred steps is gigabytes.

WHICH STEPS TO RECORD, AND WHY NOT THE FIRST
--------------------------------------------
`profile_start` exists because the first steps of a run are not
representative of any of them: cuDNN autotuning, Triton compilation into
`TRITON_CACHE_DIR`, the allocator growing its pools, and -- on a resumed
run -- the checkpoint load all land there. Recording them produces a trace
whose hottest entry is a one-off. The default skips enough steps for those
to finish and then takes two more as profiler warm-up, which the torch
profiler itself recommends because its first active step carries the cost
of starting CUPTI.

RANK 0 ONLY
-----------
N ranks would write N multi-gigabyte traces of the same thing into one
directory. A rank-0 trace is not the whole picture on a multi-node run --
it cannot show you a straggler -- but it is the right tool for "which part
of my own step is slow", which is the question this is for.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

__all__ = ["StepProfiler"]

#: Profiler warm-up steps between `profile_start` and the first recorded
#: step. The torch profiler's first active step pays for starting CUPTI, so
#: recording it would attribute that cost to whatever ran first.
WARMUP_STEPS = 2

#: Recorded steps above which the trace is refused rather than attempted.
#:
#: MEASURED, not guessed. xid 504 asked for 8 steps of the protenix design
#: config -- 512-token crop, N_cycle 20, diffusion_batch_size 48 -- and
#: every one of those steps launches enough kernels that the recorded
#: events came to a 9.5 GB trace. Exporting it and then calling
#: `key_averages()` over the same events took the worker to 154 GB RSS on a
#: 162 GB node and Ray killed it for running the node out of memory. The
#: run died at step 29 of 100 and printed no table, so the profiling cost a
#: run and produced nothing.
#:
#: One step of this model is already hundreds of thousands of events. The
#: cap is a guard rail, not a recommendation: prefer 1.
MAX_SAFE_STEPS = 4

#: How many rows of the operator table to print. Enough to see past the
#: handful of kernels that dominate any transformer and into the ones a
#: change might actually move.
TABLE_ROWS = 30


class StepProfiler:
    """Record `steps` optimizer steps, beginning `start` steps from now.

    Build it beside the training loop and call :meth:`step` once per
    OPTIMIZER step -- not per micro-batch, or the window would mean
    something different under gradient accumulation. It starts itself on
    the first step and closes itself when the window ends, so the loop
    needs no `with`; :meth:`close` after the loop covers a run that stops
    before the window does.

    Disabled is the common case and is a true no-op: :meth:`step` returns
    immediately, no profiler is constructed and no directory is created.
    """

    def __init__(
        self,
        steps: int = 0,
        start: int = 0,
        out_dir: Optional[str] = None,
        enabled: bool = True,
        export_trace: bool = False,
        printer=print,
    ) -> None:
        self.steps = max(int(steps or 0), 0)
        self.start = max(int(start or 0), 0)
        self.out_dir = out_dir
        # Opt-in, because the trace is the expensive half and the table is
        # the half that gets read. See `_on_ready` and `MAX_SAFE_STEPS`.
        self.export_trace = bool(export_trace)
        self.enabled = bool(enabled) and self.steps > 0 and bool(out_dir)
        self._print = printer
        if self.enabled and self.steps > MAX_SAFE_STEPS:
            # Clamped rather than refused: someone asking for a profile
            # wants a profile, and the difference between 8 steps and 4 is
            # noise next to the difference between a table and a dead run.
            self._print(
                f"Profiling: {self.steps} steps would record more events "
                f"than this model can summarise in memory; recording "
                f"{MAX_SAFE_STEPS}. See MAX_SAFE_STEPS.")
            self.steps = MAX_SAFE_STEPS
        self._profiler = None
        self._seen = 0
        self._finished = False

    def begin(self) -> "StepProfiler":
        """Begin recording. Idempotent, and a no-op when disabled.

        NOT named `start`: that is the constructor argument for WHICH step
        to begin at, and a method of the same name shadows it on the
        instance.

        Called from :meth:`step` on the first step rather than requiring the
        caller to wrap the training loop in a `with`: the loop is deep
        enough already, and an extra indent level over three hundred lines
        to hold a feature that is off by default is a poor trade.
        """
        if not self.enabled or self._profiler is not None or self._finished:
            return self
        os.makedirs(self.out_dir, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self._profiler = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=self.start, warmup=WARMUP_STEPS, active=self.steps, repeat=1
            ),
            on_trace_ready=self._on_ready,
            # All three off, and the two that were not are why xid 504
            # died. `record_shapes` attaches four lists of dimensions to
            # EVERY op -- it roughly doubled the trace and bought nothing
            # the operator names do not already say. `with_stack` would
            # make the trace attributable to Python lines, which is what
            # you want for "which call is slow", and multiplies both the
            # size and the overhead again. A run that genuinely needs
            # either can turn it on here and profile a single step.
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        )
        self._profiler.__enter__()
        self._print(
            f"Profiling: recording {self.steps} step(s) after {self.start} "
            f"(+{WARMUP_STEPS} warm-up) into {self.out_dir}"
        )
        return self

    def __enter__(self) -> "StepProfiler":
        return self.begin()

    def step(self) -> None:
        """Advance the profiler's schedule. Call once per optimizer step."""
        if self._profiler is None:
            self.begin()
        if self._profiler is None:
            return
        self._profiler.step()
        self._seen += 1
        if self._seen >= self.start + WARMUP_STEPS + self.steps:
            # Stop as soon as the window closes rather than carrying the
            # profiler for the rest of the run. `repeat=1` means it records
            # nothing further, but it still holds the recorded events, and
            # a long run would keep them until the loop ended.
            self.close()

    def close(self) -> None:
        if self._profiler is None:
            return
        profiler, self._profiler = self._profiler, None
        profiler.__exit__(None, None, None)
        self._finished = True

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _on_ready(self, profiler) -> None:
        """Summarise first, then write the trace, once the window closes.

        THE ORDER IS THE FIX. It used to export and then summarise, and on
        xid 504 the export produced 9.5 GB and `key_averages()` over the
        same events then took the worker past the node's memory and Ray
        killed the run -- so the one artefact that answers "where does the
        step go" was the one that never arrived. The table is cheap, it is
        what gets read, and it now comes out first and reaches the log
        before anything large is attempted.
        """
        # The answer, before the artefact. Sorted by SELF time, not total:
        # total double-counts every parent of a hot kernel, so an
        # `aten::linear` that merely contains the matmul outranks the
        # matmul and the table says nothing.
        sort_key = ("self_cuda_time_total" if torch.cuda.is_available()
                    else "self_cpu_time_total")
        try:
            table = profiler.key_averages().table(
                sort_by=sort_key, row_limit=TABLE_ROWS)
            self._print(f"Profiling: top operators by {sort_key}\n{table}")
        except Exception as exc:
            self._print(f"Profiling: could not summarise: {exc}")

        if not self.export_trace:
            self._print("Profiling: no trace written (export_trace=False); "
                        "the table above is the result")
            return

        path = os.path.join(self.out_dir, f"trace_step{self._seen}.json")
        try:
            profiler.export_chrome_trace(path)
            # Checked, not assumed. `export_chrome_trace` does NOT raise on
            # a path it cannot open -- kineto logs "Failed to write to log
            # file!" to stderr and the call returns normally -- so reporting
            # success on the strength of no exception announces a trace that
            # is not there, in the one line anyone greps for afterwards.
            if os.path.isfile(path):
                self._print(f"Profiling: wrote {path}")
            else:
                self._print(f"Profiling: could not write {path} "
                            f"(see the kineto error above)")
        except Exception as exc:  # a trace is a diagnostic, never the run
            self._print(f"Profiling: could not write {path}: {exc}")
