"""`_write_per_structure_csv` -- one CSV per checkpoint, one row per structure.

The aggregate answers "is the model worse"; it cannot answer "worse
everywhere, or broken on four structures". A mean lDDT of 0.65 -> 0.63 is
the same number whether every structure slipped a little or a handful
collapsed, and only one of those is a folding regression.
"""
from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mol.runner.train import MolTrainer  # noqa: E402


def _trainer(tmp_path, step=2000, n_test=1):
    t = MolTrainer.__new__(MolTrainer)
    t.run_dir = str(tmp_path)
    t.step = step
    t.test_dls = {f"set{i}": None for i in range(n_test)}
    t.print = lambda *a, **k: None
    return t


ROWS = [
    {"pdb_id": "1abc", "lddt/complex/mean.avg": 0.81, "rmsd_context": 1.2},
    {"pdb_id": "2xyz", "lddt/complex/mean.avg": 0.42, "rmsd_context": 4.9},
]


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


class TestItWrites:
    def test_the_file_is_named_by_the_checkpoint_step(self, tmp_path):
        t = _trainer(tmp_path, step=2000)
        t._write_per_structure_csv("design_eval", "", ROWS)
        assert (tmp_path / "refold" / "2000.csv").is_file()

    def test_one_row_per_structure(self, tmp_path):
        t = _trainer(tmp_path)
        t._write_per_structure_csv("design_eval", "", ROWS)
        got = _read(tmp_path / "refold" / "2000.csv")
        assert [r["pdb_id"] for r in got] == ["1abc", "2xyz"]

    def test_every_row_carries_its_step_and_test_set(self, tmp_path):
        """So a concatenation of many CSVs is self-describing."""
        t = _trainer(tmp_path, step=500)
        t._write_per_structure_csv("design_eval", "", ROWS)
        for r in _read(tmp_path / "refold" / "500.csv"):
            assert r["step"] == "500"
            assert r["test_set"] == "design_eval"

    def test_the_metrics_survive(self, tmp_path):
        t = _trainer(tmp_path)
        t._write_per_structure_csv("design_eval", "", ROWS)
        got = _read(tmp_path / "refold" / "2000.csv")
        assert float(got[0]["lddt/complex/mean.avg"]) == pytest.approx(0.81)
        assert float(got[1]["rmsd_context"]) == pytest.approx(4.9)


class TestNaming:
    def test_two_test_sets_do_not_collide(self, tmp_path):
        t = _trainer(tmp_path, n_test=2)
        t._write_per_structure_csv("design_eval", "", ROWS)
        t._write_per_structure_csv("protenix_recentPDB", "", ROWS)
        names = sorted(p.name for p in (tmp_path / "refold").iterdir())
        assert names == ["2000_design_eval.csv", "2000_protenix_recentPDB.csv"]

    def test_one_test_set_keeps_the_bare_step_name(self, tmp_path):
        t = _trainer(tmp_path, n_test=1)
        t._write_per_structure_csv("design_eval", "", ROWS)
        assert [p.name for p in (tmp_path / "refold").iterdir()] == ["2000.csv"]

    def test_the_ema_copy_is_a_separate_file(self, tmp_path):
        """A different model, so a different file."""
        t = _trainer(tmp_path)
        t._write_per_structure_csv("design_eval", "", ROWS)
        t._write_per_structure_csv("design_eval", "ema_", ROWS)
        names = sorted(p.name for p in (tmp_path / "refold").iterdir())
        assert names == ["2000.csv", "2000_ema.csv"]


class TestItNeverBreaksTheRun:
    def test_no_rows_writes_nothing(self, tmp_path):
        t = _trainer(tmp_path)
        t._write_per_structure_csv("design_eval", "", [])
        assert not (tmp_path / "refold").exists()

    def test_a_ragged_row_set_still_writes(self, tmp_path):
        """A structure that failed a readout is MISSING that column, not
        carrying a zero -- an absent lDDT and a zero one differ."""
        t = _trainer(tmp_path)
        t._write_per_structure_csv("design_eval", "", [
            {"pdb_id": "1abc", "lddt": 0.8},
            {"pdb_id": "2xyz", "rmsd_context": 3.0},
        ])
        got = _read(tmp_path / "refold" / "2000.csv")
        assert got[0]["rmsd_context"] == ""
        assert got[1]["lddt"] == ""

    def test_an_unwritable_dir_does_not_raise(self, tmp_path):
        t = _trainer(tmp_path)
        t.run_dir = "/proc/nonexistent/nope"
        t._write_per_structure_csv("design_eval", "", ROWS)  # must not raise
