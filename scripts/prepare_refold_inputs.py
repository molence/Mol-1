#!/usr/bin/env python3
"""eval.csv -> Mol-1 inference JSONs, with an MSA-coverage report.

    python3 scripts/prepare_refold_inputs.py \
      --eval-csv /mnt/shared_storage/datasets/representative_ab/eval.csv \
      --cif-dir  /mnt/shared_storage/datasets/representative_ab/cifs \
      --msa-root /mnt/shared_storage/datasets/boltzgen/msa/all \
      --out-dir  /mnt/shared_storage/mol1/inference/eval_cfg

The structure/MSA work lives in `dfutils.eval` and
`structure_processing.antibody` so it is reusable; this file is only the
wiring and the report.

THE REPORT IS THE POINT OF THE --report FLAG. A refold whose targets
quietly went in single-sequence looks like a model that got worse. The
coverage table is written beside the JSONs so the folding numbers can
always be read against what the model was actually given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-csv", required=True)
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--msa-root", default="/mnt/shared_storage/datasets/boltzgen/msa/all",
                    help="per-PDB store (BoltzGen layout)")
    ap.add_argument("--msa-store", default="/mnt/shared_storage/datasets/mol1/msa/by_seq",
                    help="by-SEQUENCE store, as written by "
                         "scripts/fetch_msa_colabfold.py. Consulted second, so a "
                         "fetched alignment fills a gap but never displaces one "
                         "that shipped with the deposition.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="101",
                    help="comma-separated modelSeeds; more seeds is what makes "
                         "lddt/complex/*.rank1 meaningful")
    ap.add_argument("--assembly", default="1",
                    help="which biological assembly to fold, by name as the "
                         "mmCIF declares it. Empty string keeps the whole "
                         "asymmetric unit, which is what every entry used to "
                         "get and is usually more than one complex.")
    ap.add_argument("--limit", type=int, default=0, help="first N entries, for a smoke test")
    args = ap.parse_args()

    import pandas as pd
    from dfutils.eval.inference_json import build_entry, write_entries
    from dfutils.eval.msa import index_entry, load_by_seq_store
    from structure_processing.antibody import chain_sequences_chunk

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    pdb_ids = list(dict.fromkeys(
        str(x).upper() for x in pd.read_csv(args.eval_csv).pdb_id.dropna()))
    if args.limit:
        pdb_ids = pdb_ids[: args.limit]
    print(f"{len(pdb_ids)} entries from {args.eval_csv}")

    # Loaded once: it is one JSON for the whole corpus, not one per entry.
    by_seq = load_by_seq_store(args.msa_store) if args.msa_store else {}
    if by_seq:
        print(f"by-sequence store: {len(by_seq)} alignments from {args.msa_store}")

    assembly = args.assembly or None
    print(f"chains from: {'assembly ' + assembly if assembly else 'the whole asymmetric unit'}")
    chains_df = chain_sequences_chunk(pdb_ids, args.cif_dir, assembly)["chain_sequences"]
    entries, coverage, failed, sizes = [], [], [], {}
    for pdb_id in pdb_ids:
        rows = chains_df[chains_df.pdb_id == pdb_id]
        err = rows.error.dropna().tolist()
        if err:
            failed.append({"pdb_id": pdb_id, "error": err[0]})
            continue
        entry, cover = build_entry(
            pdb_id,
            rows[["chain_id", "sequence"]].to_dict("records"),
            # Deposition store first, fetched store second.
            {**by_seq, **index_entry(args.msa_root, pdb_id)},
            seeds=seeds,
        )
        coverage.append(cover)
        sizes[pdb_id] = {"n_chains": len(rows),
                         "n_tokens": int(rows.sequence.str.len().sum())}
        if entry:
            entries.append(entry)

    written = write_entries(args.out_dir, entries)

    full = [c for c in coverage if c.complete]
    none_ = [c for c in coverage if c.n_with_msa == 0]
    partial = [c for c in coverage if c not in full and c not in none_]
    token_counts = sorted(v["n_tokens"] for v in sizes.values())
    report = {
        "assembly": assembly,
        "n_requested": len(pdb_ids),
        "n_written": written["n"],
        "n_parse_failed": len(failed),
        "msa_complete": len(full),
        "msa_partial": len(partial),
        "msa_none": len(none_),
        "chains_total": sum(c.n_chains for c in coverage),
        "chains_with_msa": sum(c.n_with_msa for c in coverage),
        "entries_without_any_msa": sorted(c.pdb_id for c in none_),
        "partial_detail": {c.pdb_id: c.missing_chains for c in partial},
        "parse_failures": failed,
        # Size is what decides whether an entry folds at all: the pair
        # representation is quadratic in tokens, and the largest entries OOM
        # even on an 80 GiB card. Recorded per entry so a failed fold can be
        # read against what was asked for.
        "tokens_median": token_counts[len(token_counts) // 2] if token_counts else 0,
        "tokens_max": token_counts[-1] if token_counts else 0,
        "entries_over_3000_tokens": sorted(
            pid for pid, v in sizes.items() if v["n_tokens"] > 3000),
        "sizes": dict(sorted(sizes.items())),
    }
    path = os.path.join(args.out_dir, "msa_coverage.json")
    with open(path, "w") as handle:
        json.dump(report, handle, indent=2)

    ch_tot, ch_msa = report["chains_total"], report["chains_with_msa"]
    print(f"wrote {written['n']} JSONs -> {args.out_dir}")
    print(f"  combined: {written['combined']}")
    print(f"  parse failures          : {len(failed)}")
    print(f"  MSA complete / partial / none : "
          f"{len(full)} / {len(partial)} / {len(none_)}")
    print(f"  chains with an MSA      : {ch_msa}/{ch_tot} = "
          f"{100 * ch_msa / ch_tot if ch_tot else 0:.1f}%")
    if none_:
        print(f"  !! NO MSA AT ALL        : {', '.join(sorted(c.pdb_id for c in none_)[:12])}"
              f"{' ...' if len(none_) > 12 else ''}")
    over = report["entries_over_3000_tokens"]
    print(f"  tokens median / max     : {report['tokens_median']} / {report['tokens_max']}")
    if over:
        print(f"  !! over 3000 tokens     : {len(over)} entries, these may OOM "
              f"({', '.join(over[:8])}{' ...' if len(over) > 8 else ''})")
    print(f"  report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
