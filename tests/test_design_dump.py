"""Tests for `mol.design.dump` -- the mid-training design dumper.

The dumper exists to be LOOKED at, which means nothing downstream will
catch a mistake in it: a mislabelled parked slot or a prediction filtered
on the wrong mask produces a perfectly valid CIF that quietly shows the
wrong thing. So the invariants a reader would rely on are asserted here
rather than trusted.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mol.design.dump import (B_CONTEXT, B_DESIGNED, B_PARKED, build_atom_array,
                             chain_letters, decode_atom_names, dump_batch,
                             dump_sample, should_dump, write_cif)

pdbx = pytest.importorskip("biotite.structure.io.pdbx")


def _names_to_chars(names: list[str]) -> torch.Tensor:
    """The inverse of `decode_atom_names`: [N_atom, 4, 64] one-hot."""
    out = torch.zeros(len(names), 4, 64)
    for i, name in enumerate(names):
        padded = f"{name:<4}"[:4]
        for j, ch in enumerate(padded):
            out[i, j, ord(ch) - 32] = 1.0
    return out


def make_feat(n_res: int = 6, n_design: int = 2, slots: int = 4,
              n_chain: int = 2) -> dict:
    """A minimal feature dict in the shape the trainer passes.

    Two chains, the first `n_design` residues of chain 0 designed, each
    designed residue padded to `slots` atoms with the last one parked --
    the codebook layout in miniature.
    """
    atom_names, atom_to_token, fake = [], [], []
    for token in range(n_res):
        designed = token < n_design
        per = slots if designed else 2
        for k in range(per):
            if designed:
                atom_names.append("N" if k == 0 else f"DS{k:02d}")
                fake.append(k >= slots - 1)
            else:
                atom_names.append(["N", "CA"][k])
                fake.append(False)
            atom_to_token.append(token)
    n_atom = len(atom_to_token)
    restype = torch.zeros(n_res, 32)
    restype[:, 0] = 1.0
    return {
        "ref_atom_name_chars": _names_to_chars(atom_names),
        "restype": restype,
        "atom_to_token_idx": torch.tensor(atom_to_token),
        "asym_id": torch.tensor([i % n_chain for i in range(n_res)]),
        "residue_index": torch.arange(n_res),
        "design_mask": torch.tensor([i < n_design for i in range(n_res)]),
        "fake_atom_mask": torch.tensor(fake),
    }, n_atom


def make_batch(n_res: int = 6, n_design: int = 2, with_pred: bool = True,
               pdb_id: str = "1abc") -> dict:
    feat, n_atom = make_feat(n_res=n_res, n_design=n_design)
    batch = {
        "input_feature_dict": feat,
        "label_dict": {
            "coordinate": torch.arange(n_atom * 3).reshape(n_atom, 3).float(),
            "coordinate_mask": torch.ones(n_atom, dtype=torch.bool),
        },
        "basic": {"pdb_id": pdb_id},
    }
    if with_pred:
        batch["pred_dict"] = {
            "coordinate_mini": torch.zeros(1, n_atom, 3)}
    return batch


# --------------------------------------------------------------- decoding


def test_atom_names_round_trip():
    feat, _ = make_feat()
    assert decode_atom_names(feat)[:3] == ["N", "DS01", "DS02"]


def test_decode_accepts_already_argmaxed_indices():
    """A caller that stored indices rather than one-hot must still decode."""
    feat, _ = make_feat()
    feat["ref_atom_name_chars"] = feat["ref_atom_name_chars"].argmax(-1)
    assert decode_atom_names(feat)[0] == "N"


def test_chain_letters_are_stable_and_distinct():
    letters = chain_letters(np.array([7, 3, 7, 11]))
    assert len(set(letters.values())) == 3
    assert letters == chain_letters(np.array([11, 3, 7]))


# ------------------------------------------------------------- the markings


def test_b_factor_separates_context_designed_and_parked():
    feat, _ = make_feat(n_res=6, n_design=2, slots=4)
    array, designed, fake = build_atom_array(
        feat, torch.zeros(len(feat["atom_to_token_idx"]), 3))
    assert set(np.unique(array.b_factor)) == {B_CONTEXT, B_DESIGNED, B_PARKED}
    # Exactly one parked slot per designed residue, by construction.
    assert int(fake.sum()) == 2
    assert np.array_equal(array.b_factor == B_PARKED, fake)
    assert np.array_equal(array.b_factor == B_DESIGNED, designed & ~fake)


def test_occupancy_hides_exactly_the_parked_slots():
    """`remove occupancy < 0.5` is the documented one-liner; it must be true."""
    feat, _ = make_feat()
    array, _, fake = build_atom_array(
        feat, torch.zeros(len(feat["atom_to_token_idx"]), 3))
    assert np.array_equal(array.occupancy < 0.5, fake)


def test_a_folding_sample_has_no_parked_slots_and_does_not_raise():
    """`fake_atom_mask` is written only when the blanker ran."""
    feat, n_atom = make_feat(n_design=0)
    del feat["fake_atom_mask"]
    array, designed, fake = build_atom_array(feat, torch.zeros(n_atom, 3))
    assert not fake.any() and not designed.any()
    assert np.all(array.b_factor == B_CONTEXT)


def test_designed_residues_keep_their_restype_from_features():
    feat, n_atom = make_feat()
    array, _, _ = build_atom_array(feat, torch.zeros(n_atom, 3))
    assert len(np.unique(array.res_name)) == 1


def test_coordinate_count_mismatch_is_refused():
    """Silently broadcasting would attach the wrong atom's position."""
    feat, n_atom = make_feat()
    with pytest.raises(ValueError, match="atoms"):
        build_atom_array(feat, torch.zeros(n_atom - 1, 3))


# ------------------------------------------------------------- the schedule


@pytest.mark.parametrize("step,interval,expect", [
    (0, 0, False), (10, 0, False), (0, 100, True), (100, 100, True),
    (150, 100, False), (10, -1, False)])
def test_should_dump(step, interval, expect):
    assert should_dump(step, interval) is expect


# ----------------------------------------------------------------- writing


def test_dump_sample_writes_three_files(tmp_path):
    batch = make_batch()
    feat = batch["input_feature_dict"]
    written = dump_sample(
        feat=feat, label_coords=batch["label_dict"]["coordinate"],
        label_mask=batch["label_dict"]["coordinate_mask"],
        pred_coords=batch["pred_dict"]["coordinate_mini"],
        pdb_id="1abc", step=7,
        structure_dir=tmp_path / "structures",
        prediction_dir=tmp_path / "predictions")
    assert [p.name for p in written] == [
        "1abc_task.cif", "1abc_pred.cif", "1abc.npz"]
    assert written[0].parent.name == "step_000007"
    assert all(p.exists() for p in written)


def test_the_written_cif_parses_back_with_its_markings(tmp_path):
    batch = make_batch()
    written = dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                         prediction_dir=tmp_path / "p")
    array = pdbx.get_structure(pdbx.CIFFile.read(str(written[0])), model=1,
                               extra_fields=["b_factor", "occupancy"])
    assert set(np.unique(array.b_factor)) == {B_CONTEXT, B_DESIGNED, B_PARKED}
    assert (array.occupancy < 0.5).sum() == 2


def test_task_and_pred_stay_atom_for_atom_comparable(tmp_path):
    """The one thing a side-by-side dump must not get wrong.

    Half the atoms are unresolved. Both files must be filtered by the
    LABEL's mask, so they keep the same atoms in the same order -- a
    prediction filtered on its own mask would misalign the pair.
    """
    batch = make_batch()
    n_atom = len(batch["input_feature_dict"]["atom_to_token_idx"])
    mask = torch.ones(n_atom, dtype=torch.bool)
    mask[::2] = False
    batch["label_dict"]["coordinate_mask"] = mask
    written = dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                         prediction_dir=tmp_path / "p")
    task = pdbx.get_structure(pdbx.CIFFile.read(str(written[0])), model=1)
    pred = pdbx.get_structure(pdbx.CIFFile.read(str(written[1])), model=1)
    assert task.array_length() == pred.array_length() == int(mask.sum())
    assert np.array_equal(task.atom_name, pred.atom_name)
    assert np.array_equal(task.res_id, pred.res_id)


def test_npz_carries_the_features_for_replay(tmp_path):
    batch = make_batch()
    written = dump_batch(batch, step=3, structure_dir=tmp_path / "s",
                         prediction_dir=tmp_path / "p")
    payload = np.load(written[-1])
    assert "feat.design_mask" in payload
    assert "feat.atom_to_token_idx" in payload
    assert "label.coordinate" in payload
    assert "pred.coordinate_mini" in payload
    n_atom = len(batch["input_feature_dict"]["atom_to_token_idx"])
    assert payload["label.coordinate"].shape == (n_atom, 3)


def test_a_folding_sample_is_skipped(tmp_path):
    batch = make_batch(n_design=0)
    assert dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                      prediction_dir=tmp_path / "p") == []


def test_a_sample_with_no_prediction_still_writes_the_task(tmp_path):
    """Eval has no mini-rollout; the task is still worth having."""
    batch = make_batch(with_pred=False)
    written = dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                         prediction_dir=tmp_path / "p")
    assert [p.name for p in written] == ["1abc_task.cif", "1abc.npz"]


def test_a_batch_without_labels_is_skipped(tmp_path):
    batch = make_batch()
    del batch["label_dict"]["coordinate_mask"]
    assert dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                      prediction_dir=tmp_path / "p") == []


def test_a_dump_failure_cannot_end_the_run(tmp_path, caplog):
    """A debug artifact must never be able to kill training."""
    batch = make_batch()
    batch["label_dict"]["coordinate"] = torch.zeros(3, 3)  # wrong atom count
    assert dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                      prediction_dir=tmp_path / "p") == []
    assert "design dump failed" in caplog.text


def test_pdb_id_arriving_as_a_list_is_unwrapped(tmp_path):
    batch = make_batch()
    batch["basic"]["pdb_id"] = ["7xyz"]
    written = dump_batch(batch, step=1, structure_dir=tmp_path / "s",
                         prediction_dir=tmp_path / "p")
    assert written[0].name == "7xyz_task.cif"


def test_keep_unresolved_keeps_every_atom(tmp_path):
    batch = make_batch()
    n_atom = len(batch["input_feature_dict"]["atom_to_token_idx"])
    mask = torch.zeros(n_atom, dtype=torch.bool)
    mask[0] = True
    written = dump_sample(
        feat=batch["input_feature_dict"],
        label_coords=batch["label_dict"]["coordinate"], label_mask=mask,
        pred_coords=None, pdb_id="1abc", step=1,
        structure_dir=tmp_path / "s", prediction_dir=tmp_path / "p",
        keep_unresolved=True)
    array = pdbx.get_structure(pdbx.CIFFile.read(str(written[0])), model=1)
    assert array.array_length() == n_atom


def test_two_steps_land_in_separate_directories(tmp_path):
    for step in (1, 2):
        dump_batch(make_batch(), step=step, structure_dir=tmp_path / "s",
                   prediction_dir=tmp_path / "p")
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == [
        "step_000001", "step_000002"]


def test_write_cif_names_the_data_block(tmp_path):
    feat, n_atom = make_feat()
    array, _, _ = build_atom_array(feat, torch.zeros(n_atom, 3))
    path = tmp_path / "x.cif"
    write_cif(array, path, "6xyz")
    assert path.read_text().startswith("data_6xyz")


# ------------------------------------------- the trainer's dump schedule
#
# Exercised against the REAL method, bound to a stub, because the bug this
# guards against is a scheduling one: a plain `step % interval == 0` test
# dumps nothing on a folding sample and then waits a whole interval, so at
# a design rate of 0.3 most dump steps would produce no file at all.


def _trainer_stub(tmp_path, interval):
    import types

    stub = types.SimpleNamespace(
        design_dump_interval=interval, _design_dump_due=0, step=0,
        structure_dir=str(tmp_path / "s"), prediction_dir=str(tmp_path / "p"),
        print=lambda *a, **k: None)
    return stub


def _run_schedule(stub, designing: list[bool]) -> list[int]:
    """Step the stub through `designing`, returning the steps that dumped."""
    from mol.runner.train import MolTrainer

    dumped = []
    for step, designs in enumerate(designing):
        stub.step = step
        before = stub._design_dump_due
        MolTrainer.maybe_dump_design(
            stub, make_batch(n_design=2 if designs else 0, pdb_id=f"p{step}"))
        if stub._design_dump_due != before:
            dumped.append(step)
    return dumped


def test_interval_zero_writes_nothing(tmp_path):
    stub = _trainer_stub(tmp_path, interval=0)
    assert _run_schedule(stub, [True] * 5) == []
    assert not (tmp_path / "s").exists()


def test_the_interval_is_a_floor_on_the_gap(tmp_path):
    stub = _trainer_stub(tmp_path, interval=3)
    assert _run_schedule(stub, [True] * 10) == [0, 3, 6, 9]


def test_a_due_step_waits_for_a_designing_sample(tmp_path):
    """Steps 0-2 fold, 3 designs: the dump happens at 3, not never."""
    stub = _trainer_stub(tmp_path, interval=3)
    assert _run_schedule(stub, [False, False, False, True, True]) == [3]


def test_folding_samples_do_not_consume_the_schedule(tmp_path):
    """A 1-in-3 design rate must still dump about every `interval` steps."""
    stub = _trainer_stub(tmp_path, interval=2)
    designing = [i % 3 == 0 for i in range(12)]
    assert _run_schedule(stub, designing) == [0, 3, 6, 9]
