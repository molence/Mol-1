#!/usr/bin/env python
"""Write a design sample's structure to CIF, for looking at in PyMOL.

WHY THIS EXISTS
---------------
`design/rmsd_designed` sits at 14-15 A across every generate run, and the
readout's own sanity rail says the number cannot be read: `rmsd_context` --
the RMSD of the atoms the superposition was FITTED ON -- is 15 A too, and
`design_rmsd`'s docstring is explicit that "if this is large the
superposition failed and the two numbers above describe nothing".

The suspected cause is fragmentation: `chain_pieces` averages 1.93, so the
designed chain reaches the model in about two disjoint segments and one
rigid transform cannot explain both. That is a claim about SHAPE, and the
honest way to check a claim about shape is to look at it.

WHAT IT WRITES
--------------
Per sample, into `--out`:

``<pdb_id>_<idx>_label.cif``
    The cropped ground truth -- what the model is asked to reproduce.
``<pdb_id>_<idx>_pred.cif``
    A prediction, when ``--pred`` supplies one. Same atom order, so the two
    load into PyMOL as a matched pair.

MARKED FOR THE EYE, since a CIF has nowhere else to put this:

* ``b_factor``  0 = context, 50 = designed REAL atom, 100 = parked slot.
  `spectrum b` in PyMOL then colours the task without a selection string.
* ``occupancy`` 0 for the codebook's parked slots, 1 elsewhere, so
  `remove occupancy < 0.5` drops the padding in one command. They are
  duplicates of their residue's own N and O and would otherwise look like
  a knot of atoms on top of the backbone.

NO GPU IS NEEDED for the label. A prediction needs one, so it is passed in
rather than computed here -- see ``--pred``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO, REPO.parent / "dfutils", REPO.parent / "protein"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("MOL_ROOT_DIR", "/mnt/shared_storage/.cache/mol1")

import numpy as np  # noqa: E402

# The array builder and the CIF writer live in `mol.design.dump`, which
# the TRAINER also calls. Two implementations would drift, and the first
# symptom would be a mid-training dump that disagrees with an offline one
# about which atoms are parked -- the exact thing these files exist to
# settle.
from mol.design.dump import build_atom_array, write_cif  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="protenix")
    ap.add_argument("--out", default="/mnt/shared_storage/design_cif")
    ap.add_argument("-n", "--num", type=int, default=5,
                    help="how many DESIGNING samples to write")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--design-rate", type=float, default=1.0)
    ap.add_argument("--max-draws", type=int, default=60)
    ap.add_argument("--keep-unresolved", action="store_true",
                    help="keep atoms the label never resolved. They sit at "
                         "the origin, so by default they are dropped")
    ap.add_argument("--pred", default=None,
                    help="npz with 'coordinate' per sample key '<pdb_id>_<idx>'; "
                         "writes a matching _pred.cif when the key is present")
    args = ap.parse_args()

    from mol.data.pipeline.dataloader import IterDataLoader, WeightedSampler
    from mol.data.pipeline.dataset import BaseSingleDataset
    from mol.design.audit import dataset_params, resolve_config
    from mol.utils.torch_utils import collate_fn_first

    cfg = resolve_config(str(REPO / "config" / "train" / "generator.yaml"), [
        f"data.train_sets={args.dataset}",
        "data.design.task_mode.generate.enable=true",
        "data.design.task_mode.abselector.enable=false",
        "data.design.task_mode.abselector.crop_to_fv=false",
        "data.design.identity=codebook",
        f"data.design.task_mode.generate.design_rate={args.design_rate}",
        f"train_crop_size={args.crop_size}",
    ])
    params = dataset_params(cfg, args.dataset, seed=args.seed)
    dataset = BaseSingleDataset(**params)
    sampler = WeightedSampler(weights=[1.0] * len(dataset.indices_list),
                              num_samples=args.max_draws, replacement=True,
                              seed=args.seed)
    sampler.set_epoch(0)
    loader = IterDataLoader(dataset=dataset, batch_size=1, sampler=sampler,
                            num_workers=0, collate_fn=collate_fn_first)
    loader.counter = 0

    pred = np.load(args.pred) if args.pred else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    for order, batch in enumerate(loader):
        if written >= args.num:
            break
        feat = batch["input_feature_dict"]
        design = np.asarray(feat["design_mask"]).reshape(-1).astype(bool)
        if not design.any():
            continue
        pdb_id = str(batch["basic"]["pdb_id"])
        label = batch["label_dict"]["coordinate"]
        array, designed_atom, fake = build_atom_array(feat, label)

        # An unresolved atom carries coordinate (0, 0, 0), not a position.
        # Left in, it draws a knot at the origin that no viewer can tell
        # from structure. The SAME subset is applied to the prediction, so
        # the two files stay atom-for-atom comparable -- filtering each on
        # its own mask would silently misalign them.
        keep = np.asarray(
            batch["label_dict"]["coordinate_mask"]).reshape(-1).astype(bool)
        dropped = int((~keep).sum())
        if not args.keep_unresolved:
            array = array[keep]
            designed_atom, fake = designed_atom[keep], fake[keep]

        stem = f"{pdb_id}_{order}"
        write_cif(array, out / f"{stem}_label.cif", pdb_id)

        # Pieces: how many maximal runs of consecutive residues the designed
        # chain arrives in. `_count_pieces` is IMPORTED from the readout
        # rather than reimplemented, so the number printed beside a file is
        # the same `design/chain_pieces` the run logs -- a second
        # implementation could drift and then the file and the metric would
        # disagree about the thing the file exists to show.
        import torch

        from mol.design.readout import _count_pieces

        ridx = torch.as_tensor(np.asarray(feat["residue_index"]).reshape(-1)).long()
        chains = torch.as_tensor(np.asarray(feat["asym_id"]).reshape(-1)).long()
        sel = torch.as_tensor(design)
        on_chain = torch.isin(chains, torch.unique(chains[sel]))
        pieces = _count_pieces(ridx, chains, on_chain)
        span_pieces = _count_pieces(ridx, chains, sel)

        note = ""
        if pred is not None and stem in pred:
            parray, _, _ = build_atom_array(feat, pred[stem])
            if not args.keep_unresolved:
                parray = parray[keep]
            write_cif(parray, out / f"{stem}_pred.cif", pdb_id)
            note = " + pred"
        print(f"{stem}: {int(design.sum())} designed tokens in "
              f"{span_pieces} span(s), {int(fake.sum())} parked slots, "
              f"designed chain in {pieces} piece(s), "
              f"{len(array)} atoms ({dropped} unresolved dropped){note}")
        written += 1

    if not written:
        print("no designing sample in the draw; raise --max-draws")
        return 1
    print(f"\n{written} structure(s) -> {out}")
    print("PyMOL:  load *_label.cif; remove occupancy < 0.5; spectrum b, blue_red")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
