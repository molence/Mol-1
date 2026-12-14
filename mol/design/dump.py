"""Writing a design sample to disk mid-training, for looking at.

WHY THIS EXISTS
---------------
`design/rmsd_designed` and `design/rmsd_context` both sit at 14-15 A, and
`design_rmsd`'s own docstring says that when the context number is large
the designed number "describes nothing" -- the superposition failed, so
neither value can be read. A metric that cannot be read is diagnosed by
looking at the structure, not by adding a second metric.

Nothing in the trainer wrote structures before this. `mol/runner/train.py`
declares `prediction_dir` and `structure_dir`, creates them, logs them,
and never writes to either; `mol/runner/dumper.py` is reachable only from
the inference path. Every run so far therefore left those two directories
empty. This fills them, under the names they already promise.

WHAT A DUMP CONTAINS, and what each part honestly is
----------------------------------------------------
``<structure_dir>/step_<n>/<pdb_id>_task.cif``
    The ground-truth coordinates carrying the TASK: designed residues
    renamed ``UNK``, the codebook's parked slots present and flagged.
    This is what the model must reproduce, plus a drawing of what it was
    told to invent.

``<structure_dir>/step_<n>/<pdb_id>_pred.cif``
    ``coordinate_mini``. **Not** a design in the inference sense: it is a
    `N_step_mini_rollout`-step rollout at `N_sample_mini_rollout` samples
    (20 and 1 in the shipped config, against 200 at inference). It is the
    exact object the training-path readouts score, which is why it is
    worth seeing -- but a reader comparing it to published inference
    structures is comparing two different things.

``<prediction_dir>/step_<n>/<pdb_id>.npz``
    Every feature tensor, plus the label and the rollout, for exact
    replay. This is the only honest answer to "save the input to the
    model": during TRAINING the model is never shown the structure.
    ``ref_pos`` is per-residue reference-conformer geometry, randomly
    rotated and translated per ``ref_space_uid``
    (`mol/data/core/featurizer.py`), so rendering it as a structure would
    draw a pile of idealised residues in scrambled frames -- a picture of
    something that does not exist. The features are the input; the CIF is
    the task.

TWO MARKINGS, because a CIF has nowhere else to put them
--------------------------------------------------------
``b_factor``  0 context, 50 designed real atom, 100 parked slot.
``occupancy`` 0 for parked slots, 1 elsewhere.

So `remove occupancy < 0.5` drops the codebook padding and
`spectrum b, blue_red` colours the task, with no selection string to get
wrong.

COST, stated because the last disk accident cost a run
-------------------------------------------------------
Rank 0 only and off by default. xid 462 died of `ENOSPC` mid-checkpoint
and left a truncated file that only announced itself on the next resume,
so anything that writes per-step is opt-in here: `design_dump_interval`
of 0 disables, and `design_dump_samples` caps how many samples a dump
step writes. One sample is roughly 0.6 MB of CIF and a few MB of npz.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

#: 0 context, 50 designed real atom, 100 parked slot -- see module docstring.
B_CONTEXT, B_DESIGNED, B_PARKED = 0.0, 50.0, 100.0


def _np(value: Any) -> np.ndarray:
    """A numpy view of a tensor that may be on a GPU and inside autograd."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def decode_atom_names(feat: dict) -> list[str]:
    """`ref_atom_name_chars` is [N_atom, 4, 64], one-hot over chr(code + 32).

    Taken from the feature dict rather than rebuilt from the residue type,
    so the CIF shows the model's own view of each atom -- including a
    blanked residue's stub and the codebook's parked slots, neither of
    which a residue-type lookup would produce.
    """
    chars = _np(feat["ref_atom_name_chars"])
    index = chars.argmax(-1) if chars.ndim == 3 else chars
    return ["".join(chr(int(c) + 32) for c in row).strip() for row in index]


def restype_names(feat: dict) -> list[str]:
    """Per-token residue names, as the model sees them -- so `UNK` for a
    designed residue, which is the point of looking."""
    from mol.data.constants import STD_RESIDUES_WITH_GAP_ID_TO_NAME as NAMES

    restype = _np(feat["restype"])
    ids = restype.argmax(-1) if restype.ndim == 2 else restype
    return [NAMES.get(int(i), "UNK") for i in ids]


def chain_letters(asym_id: np.ndarray) -> dict[int, str]:
    """`asym_id` -> a chain letter, stable within one sample.

    mmCIF wants a short label and `asym_id` is an arbitrary integer. The
    mapping is per-sample and carries no meaning across files, so two
    dumps must not be compared by chain letter.
    """
    alphabet = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "abcdefghijklmnopqrstuvwxyz0123456789")
    return {int(a): alphabet[k % len(alphabet)]
            for k, a in enumerate(np.unique(asym_id))}


def build_atom_array(feat: dict, coords: Any):
    """A biotite `AtomArray` for one cropped sample, with the task marked.

    Built from the FEATURE DICT, not from the deposited file, because the
    question is what the model was given: after the crop, after the
    blanking, with the codebook's padding present. A file rebuilt from the
    PDB entry would show a structure the run never saw.

    Args:
        feat: one sample's `input_feature_dict` (no batch dimension).
        coords: `[N_atom, 3]` coordinates to attach -- the label for a
            task file, `coordinate_mini` for a prediction.

    Returns:
        `(array, designed_atom, fake)` -- the array plus the two per-atom
        boolean masks it was marked from, so a caller can subset the array
        and the masks together rather than recomputing them.
    """
    from biotite.structure import AtomArray

    atom_to_token = _np(feat["atom_to_token_idx"]).reshape(-1).astype(int)
    n_atom = len(atom_to_token)
    coords = _np(coords).reshape(-1, 3).astype(np.float32)
    if len(coords) != n_atom:
        raise ValueError(
            f"coordinates have {len(coords)} atoms, features have {n_atom}")

    names = decode_atom_names(feat)
    resnames = restype_names(feat)
    asym = _np(feat["asym_id"]).reshape(-1).astype(int)
    residue_index = _np(feat["residue_index"]).reshape(-1).astype(int)
    design = _np(feat["design_mask"]).reshape(-1).astype(bool)
    # `fake_atom_mask` is written only on a sample the blanker touched, so
    # its ABSENCE is normal and must not raise -- a folding sample simply
    # has no parked slots.
    fake = (_np(feat["fake_atom_mask"]).reshape(-1).astype(bool)
            if "fake_atom_mask" in feat else np.zeros(n_atom, dtype=bool))
    letter = chain_letters(asym)

    array = AtomArray(n_atom)
    array.coord = coords
    array.atom_name = np.array([n or "X" for n in names], dtype="U6")
    array.element = np.array([(n[:1] if n else "C") for n in names], dtype="U2")
    array.res_name = np.array([resnames[t] for t in atom_to_token], dtype="U5")
    array.res_id = residue_index[atom_to_token].astype(int)
    array.chain_id = np.array([letter[int(asym[t])] for t in atom_to_token],
                              dtype="U4")
    array.hetero = np.zeros(n_atom, dtype=bool)

    designed_atom = design[atom_to_token]
    array.set_annotation(
        "b_factor",
        np.where(fake, B_PARKED,
                 np.where(designed_atom, B_DESIGNED, B_CONTEXT)).astype(float))
    array.set_annotation("occupancy", np.where(fake, 0.0, 1.0).astype(float))
    return array, designed_atom, fake


def write_cif(array, path: Path, block: str) -> None:
    """One `AtomArray` to one mmCIF file."""
    import biotite.structure.io.pdbx as pdbx

    cif_block = pdbx.CIFBlock()
    pdbx.set_structure(cif_block, array)
    pdbx.CIFFile({block: cif_block}).write(str(path))


def should_dump(step: int, interval: int) -> bool:
    """Whether `step` is a dump step.

    Zero disables, matching `keep_last_checkpoints` and
    `checkpoint_interval`: one convention for "off" across the run's
    disk-writing knobs, so a reader does not have to remember which one
    uses -1.
    """
    return bool(interval) and interval > 0 and step % interval == 0


def dump_sample(
    feat: dict,
    label_coords: Any,
    label_mask: Any,
    pred_coords: Optional[Any],
    pdb_id: str,
    step: int,
    structure_dir: str | Path,
    prediction_dir: str | Path,
    keep_unresolved: bool = False,
) -> list[Path]:
    """Write one sample's task CIF, prediction CIF and feature npz.

    An unresolved atom carries `(0, 0, 0)`, which is not a position. Left
    in, it draws a knot at the origin that no viewer can tell from
    structure, so by default those atoms are dropped -- and dropped by the
    LABEL's mask on both files, never each file's own, so the task and the
    prediction stay atom-for-atom comparable. Filtering the prediction on
    its own mask would silently misalign the pair, which is the one thing
    a side-by-side dump must not do.

    Returns:
        The paths written, in the order task, prediction, features. A
        prediction path is absent when `pred_coords` is None.
    """
    structure_dir = Path(structure_dir) / f"step_{step:06d}"
    prediction_dir = Path(prediction_dir) / f"step_{step:06d}"
    structure_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    array, _, _ = build_atom_array(feat, label_coords)
    keep = _np(label_mask).reshape(-1).astype(bool)
    if not keep_unresolved:
        array = array[keep]

    written: list[Path] = []
    task_path = structure_dir / f"{pdb_id}_task.cif"
    write_cif(array, task_path, pdb_id)
    written.append(task_path)

    if pred_coords is not None:
        # `coordinate_mini` is [..., N_sample, N_atom, 3]; one sample is
        # dumped because `N_sample_mini_rollout` is 1 and a reader looking
        # at a structure wants one structure.
        pred = _np(pred_coords).reshape(-1, 3)
        parray, _, _ = build_atom_array(feat, pred)
        if not keep_unresolved:
            parray = parray[keep]
        pred_path = structure_dir / f"{pdb_id}_pred.cif"
        write_cif(parray, pred_path, pdb_id)
        written.append(pred_path)

    npz_path = prediction_dir / f"{pdb_id}.npz"
    payload = {f"feat.{k}": _np(v) for k, v in feat.items()
               if hasattr(v, "detach") or isinstance(v, np.ndarray)}
    payload["label.coordinate"] = _np(label_coords)
    payload["label.coordinate_mask"] = keep
    if pred_coords is not None:
        payload["pred.coordinate_mini"] = _np(pred_coords)
    np.savez_compressed(npz_path, **payload)
    written.append(npz_path)
    return written


def dump_batch(
    batch: dict,
    step: int,
    structure_dir: str | Path,
    prediction_dir: str | Path,
    designing_only: bool = True,
) -> list[Path]:
    """Dump one batch, which is one sample.

    Every Mol-1 loader is built with `batch_size=1` and `collate_fn_first`
    (`mol/data/pipeline/dataloader.py:344-382`), so a batch holds exactly
    one structure and there is no per-batch quota to spend. A
    `max_samples` argument here would be a parameter that cannot do
    anything.

    Returns `[]` on a folding sample when `designing_only`, because the
    files exist to show a design task. The caller is expected to treat
    that as "not yet" and ask again on the next step rather than counting
    the step as dumped -- at a design rate of 0.3 a fixed schedule would
    otherwise skip two dumps out of three.

    Never raises. A dump is a debug artifact and must not be able to end a
    training run -- a failure is logged with its sample and the step
    continues. That is the opposite of the checkpoint policy, where a
    silent failure is the danger.
    """
    feat = batch.get("input_feature_dict") or {}
    if "design_mask" not in feat or "atom_to_token_idx" not in feat:
        return []
    design = _np(feat["design_mask"]).reshape(-1).astype(bool)
    if designing_only and not design.any():
        return []

    label = (batch.get("label_dict") or {}).get("coordinate")
    mask = (batch.get("label_dict") or {}).get("coordinate_mask")
    if label is None or mask is None:
        return []
    pred = (batch.get("pred_dict") or {}).get("coordinate_mini")

    basic = batch.get("basic") or {}
    pdb_id = basic.get("pdb_id", "sample")
    if isinstance(pdb_id, (list, tuple)):
        pdb_id = pdb_id[0]
    pdb_id = str(pdb_id)

    try:
        return dump_sample(
            feat=feat, label_coords=label, label_mask=mask, pred_coords=pred,
            pdb_id=pdb_id, step=step, structure_dir=structure_dir,
            prediction_dir=prediction_dir)
    except Exception as error:  # noqa: BLE001 -- see docstring
        logger.warning("design dump failed for %s at step %s: %s",
                       pdb_id, step, error)
        return []
