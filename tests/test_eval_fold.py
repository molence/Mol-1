"""The pure helpers of `scripts/eval_fold.py`.

Nothing here touches Ray, a GPU or a checkpoint. These are the decisions the
script makes BEFORE it submits anything -- which files are inputs, what the
output directory is called, what counts as already done -- and each of them
has cost a real run.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "eval_fold", REPO / "scripts" / "eval_fold.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_fold"] = module
    spec.loader.exec_module(module)
    return module


eval_fold = _load()


class TestCollectInputs:
    def test_all_json_is_not_an_input(self, tmp_path):
        """`all.json` is every complex in ONE entry, for a single-shot run.

        prepare_refold_inputs.py writes it beside the per-complex JSONs. When
        it was not excluded, folding the directory asked for one structure of
        all 133 complexes AS WELL AS folding each of them -- a 134th task
        nobody wanted, on the one input guaranteed not to fit a GPU.
        """
        for name in ("9ABC.json", "9DEF.json", "all.json", "msa_coverage.json"):
            (tmp_path / name).write_text("{}")

        found = [p.name for p in eval_fold.collect_inputs([str(tmp_path)])]
        assert found == ["9ABC.json", "9DEF.json"]

    def test_the_exclusions_are_named_not_guessed(self):
        # A pattern would quietly swallow a future report file; a name has to
        # be added here on purpose.
        assert eval_fold.NOT_INPUTS == frozenset({"msa_coverage.json", "all.json"})

    def test_an_explicit_file_is_taken_even_if_it_is_excluded(self, tmp_path):
        # The exclusion is about what a DIRECTORY sweep picks up. Naming the
        # file is an instruction, not an accident.
        target = tmp_path / "all.json"
        target.write_text("{}")
        assert eval_fold.collect_inputs([str(target)]) == [target]

    def test_a_directory_and_one_of_its_files_fold_once(self, tmp_path):
        (tmp_path / "9ABC.json").write_text("{}")
        found = eval_fold.collect_inputs([str(tmp_path), str(tmp_path / "9ABC.json")])
        assert [p.name for p in found] == ["9ABC.json"]

    def test_a_missing_path_is_an_error_before_anything_is_submitted(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            eval_fold.collect_inputs([str(tmp_path / "nope")])


class TestCsvInput:
    """A CSV is how a SELECTION travels -- the size report, a scoring run,
    or a hand-made shortlist, filtered down to a column of paths."""

    def _jsons(self, tmp_path, *names):
        made = []
        for name in names:
            target = tmp_path / name
            target.write_text("{}")
            made.append(target)
        return made

    def test_paths_come_from_the_path_column(self, tmp_path):
        a, b = self._jsons(tmp_path, "9ABC.json", "9DEF.json")
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text(f"pdb_id,path,tokens\n9ABC,{a},1707\n9DEF,{b},900\n")

        assert eval_fold.collect_inputs([str(csv_file)]) == [a, b]

    def test_other_columns_are_ignored_and_order_is_kept(self, tmp_path):
        a, b, c = self._jsons(tmp_path, "9A.json", "9B.json", "9C.json")
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text(f"path,note\n{c},third\n{a},first\n{b},second\n")

        assert eval_fold.collect_inputs([str(csv_file)]) == [c, a, b]

    def test_blank_rows_are_tolerated(self, tmp_path):
        a, = self._jsons(tmp_path, "9A.json")
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text(f"path\n{a}\n\n")

        assert eval_fold.collect_inputs([str(csv_file)]) == [a]

    def test_a_missing_column_names_the_ones_it_found(self, tmp_path):
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text("pdb_id,json_file\n9ABC,/tmp/x.json\n")

        with pytest.raises(ValueError) as exc:
            eval_fold.collect_inputs([str(csv_file)])
        assert "'path'" in str(exc.value)
        assert "json_file" in str(exc.value)

    def test_a_path_that_does_not_exist_fails_before_submitting(self, tmp_path):
        # Every member of a named subset was chosen, so a typo is a mistake
        # to report now -- not a task that fails on a GPU twenty minutes in.
        a, = self._jsons(tmp_path, "9A.json")
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text(f"path\n{a}\n{tmp_path / 'gone.json'}\n")

        with pytest.raises(FileNotFoundError) as exc:
            eval_fold.collect_inputs([str(csv_file)])
        assert "1 of 2" in str(exc.value)

    def test_a_csv_is_never_folded_as_if_it_were_an_input(self, tmp_path):
        # It is also a file, so the CSV branch has to be tested before the
        # plain-file one or the CSV itself becomes a task.
        a, = self._jsons(tmp_path, "9A.json")
        csv_file = tmp_path / "pick.CSV"          # and the suffix is case-insensitive
        csv_file.write_text(f"path\n{a}\n")

        assert eval_fold.collect_inputs([str(csv_file)]) == [a]

    def test_a_csv_composes_with_a_directory(self, tmp_path):
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        (inbox / "9A.json").write_text("{}")
        extra, = self._jsons(tmp_path, "9Z.json")
        csv_file = tmp_path / "pick.csv"
        csv_file.write_text(f"path\n{extra}\n")

        found = eval_fold.collect_inputs([str(inbox), str(csv_file)])
        assert [p.name for p in found] == ["9A.json", "9Z.json"]


class TestResolveStep:
    def test_a_numbered_checkpoint_names_its_directory(self):
        assert eval_fold.resolve_step("/runs/x/checkpoints/1999.pt") == "1999"

    def test_a_named_checkpoint_keeps_its_name(self):
        # The baseline has to land somewhere other than a step number, or it
        # would collide with a step of the run being evaluated.
        assert eval_fold.resolve_step("/cache/mol-1-base.pt") == "mol-1-base"


def _fold_output(out_root, name, n_samples=2, confidence=True):
    """A complex's published output, as `publish()` lays it out."""
    structures = out_root / name / "structures"
    structures.mkdir(parents=True)
    for rank in range(n_samples):
        (structures / f"{name}_sample_{rank}.cif").write_text("")
    if confidence:
        conf = out_root / name / "confidence"
        conf.mkdir(parents=True)
        for rank in range(n_samples):
            (conf / f"{name}_summary_confidence_sample_{rank}.json").write_text("{}")


class TestLayout:
    """One directory per complex:

        <step>/9HVW/structures/9HVW_sample_0.cif
        <step>/9HVW/confidence/9HVW_summary_confidence_sample_0.json
    """

    def test_publish_groups_a_complex_under_its_own_name(self, tmp_path):
        work = tmp_path / "_work" / "9HVW" / "seed_101" / "predictions"
        work.mkdir(parents=True)
        (work / "9HVW_sample_0.cif").write_text("")
        (work / "9HVW_sample_1.cif").write_text("")
        (work / "9HVW_summary_confidence_sample_0.json").write_text("{}")

        moved = eval_fold.publish(work, tmp_path, "9HVW")

        assert moved == 2
        assert sorted(p.name for p in (tmp_path / "9HVW" / "structures").iterdir()) == [
            "9HVW_sample_0.cif", "9HVW_sample_1.cif"]
        assert [p.name for p in (tmp_path / "9HVW" / "confidence").iterdir()] == [
            "9HVW_summary_confidence_sample_0.json"]

    def test_no_confidence_directory_when_there_are_no_summaries(self, tmp_path):
        work = tmp_path / "_work" / "9HVW"
        work.mkdir(parents=True)
        (work / "9HVW_sample_0.cif").write_text("")

        eval_fold.publish(work, tmp_path, "9HVW")
        assert not (tmp_path / "9HVW" / "confidence").exists()

    def test_published_cifs_spans_complexes_but_skips_the_dump(self, tmp_path):
        _fold_output(tmp_path, "9HVW", n_samples=2)
        _fold_output(tmp_path, "9I1Q", n_samples=3)
        # The raw dump holds CIFs of its own; counting them doubles every total.
        dump = tmp_path / "_work" / "structures"
        dump.mkdir(parents=True)
        (dump / "9HVW_sample_0.cif").write_text("")

        found = eval_fold.published_cifs(tmp_path)
        assert len(found) == 5
        assert all("_work" not in p.parts for p in found)

    def test_complex_dir_is_one_place_to_look(self, tmp_path):
        assert eval_fold.complex_dir(tmp_path, "9HVW") == tmp_path / "9HVW"


class TestAlreadyFolded:
    def test_a_complex_with_a_structure_is_skipped(self, tmp_path):
        _fold_output(tmp_path, "9ABC")
        assert eval_fold.already_folded(tmp_path, "9ABC")
        assert not eval_fold.already_folded(tmp_path, "9DEF")

    def test_a_prefix_is_not_a_match(self, tmp_path):
        # "9AB" must not be considered done because "9ABC" was folded.
        _fold_output(tmp_path, "9ABC")
        assert not eval_fold.already_folded(tmp_path, "9AB")

    def test_an_empty_complex_directory_is_not_done(self, tmp_path):
        # A task that died after mkdir but before publishing must be retried.
        (tmp_path / "9ABC" / "structures").mkdir(parents=True)
        assert not eval_fold.already_folded(tmp_path, "9ABC")
