"""`StepProfiler` is a diagnostic, so it must never be able to fail a run.

Two properties carry that: disabled is a TRUE no-op -- nothing imported,
nothing allocated, no directory created -- and a trace that cannot be
written is reported rather than raised. Everything else here is about the
window landing where it was asked for.
"""

import os
import tempfile
import unittest

import torch

from mol.utils.profiling import (MAX_SAFE_STEPS, WARMUP_STEPS,
                                 StepProfiler)


class TestDisabledIsFree(unittest.TestCase):
    def test_zero_steps_builds_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "profile")
            p = StepProfiler(steps=0, out_dir=out)
            self.assertFalse(p.enabled)
            for _ in range(20):
                p.step()
            p.close()
            self.assertFalse(os.path.exists(out),
                             "a disabled profiler made its output directory")

    def test_a_non_master_rank_is_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = StepProfiler(steps=4, out_dir=os.path.join(tmp, "profile"),
                             enabled=False)
            self.assertFalse(p.enabled)
            p.step()
            self.assertIsNone(p._profiler)

    def test_no_output_dir_is_disabled(self):
        """Rather than writing a trace into the current directory."""
        self.assertFalse(StepProfiler(steps=4, out_dir=None).enabled)

    def test_close_without_ever_starting_is_fine(self):
        StepProfiler(steps=0, out_dir=None).close()


class TestTheWindow(unittest.TestCase):
    def _run(self, steps, start, n_iterations):
        printed = []
        tmp = tempfile.TemporaryDirectory()
        out = os.path.join(tmp.name, "profile")
        p = StepProfiler(steps=steps, start=start, out_dir=out,
                         export_trace=True, printer=printed.append)
        for _ in range(n_iterations):
            with torch.profiler.record_function("fake_work"):
                torch.randn(64, 64) @ torch.randn(64, 64)
            p.step()
        p.close()
        traces = sorted(os.listdir(out)) if os.path.exists(out) else []
        return p, printed, traces, tmp

    def test_it_writes_a_trace_once_the_window_closes(self):
        p, printed, traces, tmp = self._run(steps=3, start=2, n_iterations=12)
        with tmp:
            self.assertEqual(len(traces), 1, traces)
            self.assertTrue(traces[0].endswith(".json"))
            self.assertTrue(any("wrote" in m for m in printed), printed)

    def test_the_summary_names_the_recorded_work(self):
        """A trace file nobody opens is worth less than a printed table."""
        p, printed, traces, tmp = self._run(steps=3, start=2, n_iterations=12)
        with tmp:
            self.assertTrue(any("fake_work" in m for m in printed),
                            "the operator table did not reach the log")

    def test_it_closes_itself_when_the_window_ends(self):
        """Otherwise it holds every recorded event for the rest of the run."""
        p, printed, traces, tmp = self._run(steps=2, start=1, n_iterations=10)
        with tmp:
            self.assertIsNone(p._profiler)
            self.assertTrue(p._finished)

    def test_it_starts_itself_without_a_with_block(self):
        p, printed, traces, tmp = self._run(steps=1, start=0, n_iterations=6)
        with tmp:
            self.assertTrue(p._finished)
            self.assertEqual(len(traces), 1)

    def test_a_run_shorter_than_the_window_still_ends_cleanly(self):
        """max_steps below profile_start, or an early break."""
        p, printed, traces, tmp = self._run(steps=5, start=50, n_iterations=3)
        with tmp:
            self.assertIsNone(p._profiler)

    def test_the_schedule_covers_start_plus_warmup_plus_steps(self):
        steps, start = 2, 3
        p, printed, traces, tmp = self._run(
            steps=steps, start=start, n_iterations=start + WARMUP_STEPS + steps)
        with tmp:
            self.assertTrue(p._finished,
                            "the window did not close on the last step")


class TestAFailedTraceDoesNotFailTheRun(unittest.TestCase):
    def test_an_unwritable_path_is_reported_not_raised(self):
        printed = []
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "profile")
            p = StepProfiler(steps=1, start=0, out_dir=out,
                             export_trace=True, printer=printed.append)
            p.begin()
            # Replace the directory with a file so the export cannot land.
            for name in os.listdir(out):
                os.remove(os.path.join(out, name))
            os.rmdir(out)
            open(out, "w").close()
            for _ in range(WARMUP_STEPS + 2):
                p.step()
            p.close()
        self.assertTrue(any("could not write" in m for m in printed), printed)


class TestItCannotKillTheRun(unittest.TestCase):
    """xid 504: 8 recorded steps of the protenix design config produced a
    9.5 GB trace, and `key_averages()` over the same events took the worker
    to 154 GB RSS on a 162 GB node. Ray killed it at step 29 of 100 and no
    table was ever printed -- the profiling cost a run and returned
    nothing."""

    def test_too_many_steps_are_clamped_not_honoured(self):
        printed = []
        p = StepProfiler(steps=MAX_SAFE_STEPS + 20, out_dir="/tmp",
                         printer=printed.append)
        self.assertEqual(p.steps, MAX_SAFE_STEPS)
        self.assertTrue(any("MAX_SAFE_STEPS" in m for m in printed), printed)

    def test_a_safe_count_is_left_alone(self):
        self.assertEqual(
            StepProfiler(steps=MAX_SAFE_STEPS, out_dir="/tmp").steps,
            MAX_SAFE_STEPS)

    def test_the_trace_is_opt_in(self):
        """The expensive half. The table is what gets read."""
        self.assertFalse(StepProfiler(steps=1, out_dir="/tmp").export_trace)

    def test_no_trace_is_written_by_default(self):
        printed = []
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "profile")
            p = StepProfiler(steps=1, start=0, out_dir=out,
                             printer=printed.append)
            for _ in range(WARMUP_STEPS + 3):
                with torch.profiler.record_function("fake_work"):
                    torch.randn(32, 32) @ torch.randn(32, 32)
                p.step()
            p.close()
            self.assertEqual(
                [f for f in os.listdir(out) if f.endswith(".json")], [])
        self.assertTrue(any("no trace written" in m for m in printed), printed)

    def test_the_table_is_printed_before_the_trace(self):
        """The ordering that the OOM turned into a requirement: the export
        is what exhausts memory, so the summary must already be out."""
        printed = []
        with tempfile.TemporaryDirectory() as tmp:
            p = StepProfiler(steps=1, start=0,
                             out_dir=os.path.join(tmp, "profile"),
                             export_trace=True, printer=printed.append)
            for _ in range(WARMUP_STEPS + 3):
                with torch.profiler.record_function("fake_work"):
                    torch.randn(32, 32) @ torch.randn(32, 32)
                p.step()
            p.close()
        table_at = next(i for i, m in enumerate(printed)
                        if "top operators" in m)
        wrote_at = next(i for i, m in enumerate(printed) if "wrote" in m)
        self.assertLess(table_at, wrote_at,
                        "the trace was exported before the table was printed")


class TestBeginIsNotShadowed(unittest.TestCase):
    """`start` is the constructor argument for WHICH step to begin at. A
    method of the same name shadows it on the instance and `step()` then
    raises `'int' object is not callable` on the first call -- which is
    exactly how this was first written."""

    def test_start_stays_an_integer(self):
        p = StepProfiler(steps=1, start=5, out_dir=None)
        self.assertIsInstance(p.start, int)
        self.assertTrue(callable(p.begin))


if __name__ == "__main__":
    unittest.main()
