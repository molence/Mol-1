#!/usr/bin/env python3
"""Fetch unpaired MSAs from the public ColabFold MMseqs2 API, politely.

    python3 scripts/fetch_msa_colabfold.py \
      --json-dir /mnt/shared_storage/mol1/inference/eval_cfg \
      --store    /mnt/shared_storage/datasets/mol1/msa/by_seq \
      --limit 1          # ALWAYS test with 1 first

USE THIS ONLY FOR MODEST BATCHES.
---------------------------------
api.colabfold.com is a free service run for the community. Its wiki states
the server rate-limits requests so no single user overloads it, asks that
requests not be spread across multiple IPs, and says large-scale work should
NOT use the public server -- for that, run `colabfold_search` against local
databases or host your own API.

This script is written for the ~364-sequence gap in the antibody eval set,
which is modest. It is deliberately slow: one sequence at a time, a delay
between submissions, and it resumes rather than refetching. Do not "speed it
up" by parallelising -- that is the behaviour the policy asks people not to
exhibit, and it gets an institution blocked for everyone on it.

WHAT IT PRODUCES, AND WHAT IT DOES NOT
--------------------------------------
    <store>/<sha1(seq)[:16]>/non_pairing.a3m     the unpaired alignment
    <store>/index.json                           {sequence: directory}

UNPAIRED ONLY. A paired alignment is a property of a COMPLEX, not of a
chain -- it requires submitting every chain of the complex together so the
server can pair by species. This fetches per unique sequence, which is what
makes it dedupe 1,014 chains down to 364. If paired MSAs turn out to matter
for the interface numbers, that is a different job with a different unit.

The store is keyed by sequence, so `dfutils.eval.msa` can consult it as a
second source beside the per-PDB BoltzGen store without either knowing
about the other.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.colabfold.com"
# A generic client name. Some services ask automated clients for a contact
# address; this one does not, and a user's email is not ours to publish.
UA = "mol1-refold-msa/1.0 (batch MSA for an internal antibody eval set)"


def seq_key(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()[:16]


def _post(path: str, data: dict) -> dict:
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(f"{API}{path}", data=body,
                                 headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def _get(path: str) -> dict:
    req = urllib.request.Request(f"{API}{path}", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def submit(seq: str, mode: str = "env") -> str:
    """Submit one sequence, return the ticket id."""
    out = _post("/ticket/msa", {"q": f">query\n{seq}\n", "mode": mode})
    if "id" not in out:
        raise RuntimeError(f"no ticket id in response: {out}")
    return out["id"]


def wait(ticket: str, poll: float, timeout: float) -> str:
    """Poll until the ticket leaves PENDING/RUNNING. Returns final status."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = _get(f"/ticket/{ticket}").get("status", "UNKNOWN")
        if status not in ("PENDING", "RUNNING"):
            return status
        time.sleep(poll)
    return "TIMEOUT"


def download(ticket: str, out_dir: str) -> bool:
    """Fetch the result tarball and keep the unpaired a3m."""
    url = f"{API}/result/download/{ticket}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        with urllib.request.urlopen(req, timeout=600) as resp:
            tmp.write(resp.read())
        tar_path = tmp.name
    try:
        with tarfile.open(tar_path) as tar:
            # `uniref.a3m` is the unpaired alignment ColabFold returns in
            # env mode; `bfd...a3m` is the environmental half.
            members = {os.path.basename(m.name): m for m in tar.getmembers()
                       if m.name.endswith(".a3m")}
            pick = members.get("uniref.a3m") or next(iter(members.values()), None)
            if pick is None:
                return False
            extracted = tar.extractfile(pick)
            if extracted is None:
                return False
            with open(os.path.join(out_dir, "non_pairing.a3m"), "wb") as handle:
                handle.write(extracted.read())
        return True
    finally:
        os.unlink(tar_path)


def missing_sequences(json_dir: str) -> list[str]:
    """Unique protein sequences in the inference JSONs with no MSA attached."""
    missing = {}
    for path in glob.glob(os.path.join(json_dir, "*.json")):
        if os.path.basename(path) in ("all.json", "msa_coverage.json"):
            continue
        try:
            entries = json.load(open(path))
        except Exception:
            continue
        for entry in entries:
            for item in entry.get("sequences", []):
                chain = item.get("proteinChain")
                if not chain:
                    continue
                if "unpairedMsaPath" not in chain and chain.get("sequence"):
                    missing.setdefault(chain["sequence"], None)
    return list(missing)


def missing_from_eval_set(eval_csv: str, cif_dir: str, msa_root: str) -> list[str]:
    """Unique chain sequences of the eval set with no MSA in `msa_root`.

    The same dedup the whole exercise turns on: a sequence shared by several
    chains, or several entries, is searched once.
    """
    import pandas as pd

    from dfutils.eval.msa import index_entry
    from structure_processing.antibody import chain_sequences_chunk

    pdb_ids = list(dict.fromkeys(
        str(x).upper() for x in pd.read_csv(eval_csv).pdb_id.dropna()))
    chains = chain_sequences_chunk(pdb_ids, cif_dir)["chain_sequences"]
    missing: dict[str, None] = {}
    for pdb_id in pdb_ids:
        have = index_entry(msa_root, pdb_id)
        rows = chains[chains.pdb_id == pdb_id]
        for seq in rows.sequence.dropna():
            if seq not in have:
                missing.setdefault(seq, None)
    return list(missing)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # TWO WAYS IN, because this is the FIRST step. Reading the inference
    # JSONs only works once they exist, and they should be built with the
    # fetched alignments already in hand -- so the primary source is the
    # eval CSV plus the CIFs, exactly what step 1 reads.
    ap.add_argument("--eval-csv", help="primary source: the eval set")
    ap.add_argument("--cif-dir", help="CIFs for --eval-csv")
    ap.add_argument("--msa-root", default="/mnt/shared_storage/datasets/boltzgen/msa/all",
                    help="per-PDB store to check BEFORE fetching")
    ap.add_argument("--json-dir", help="alternative source: already-built inference JSONs")
    ap.add_argument("--store", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N; use 1 to test")
    ap.add_argument("--delay", type=float, default=6.0,
                    help="seconds between SUBMISSIONS (politeness, not speed)")
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--mode", default="env")
    args = ap.parse_args()

    if args.eval_csv:
        if not args.cif_dir:
            print("--eval-csv needs --cif-dir", file=sys.stderr)
            return 2
        seqs = missing_from_eval_set(args.eval_csv, args.cif_dir, args.msa_root)
    elif args.json_dir:
        seqs = missing_sequences(args.json_dir)
    else:
        print("give --eval-csv/--cif-dir or --json-dir", file=sys.stderr)
        return 2
    if args.limit:
        seqs = seqs[: args.limit]
    os.makedirs(args.store, exist_ok=True)
    index_path = os.path.join(args.store, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}

    todo = [s for s in seqs
            if not os.path.exists(os.path.join(args.store, seq_key(s), "non_pairing.a3m"))]
    print(f"{len(seqs)} sequences without an MSA | {len(seqs) - len(todo)} already fetched "
          f"| {len(todo)} to do")
    print(f"delay {args.delay}s between submissions -- this is deliberate, see the docstring")

    ok = fail = 0
    for i, seq in enumerate(todo, start=1):
        out_dir = os.path.join(args.store, seq_key(seq))
        try:
            ticket = submit(seq, args.mode)
            status = wait(ticket, args.poll, args.timeout)
            if status != "COMPLETE":
                print(f"  [{i}/{len(todo)}] len={len(seq):4d} {status}")
                fail += 1
            elif download(ticket, out_dir):
                index[seq] = out_dir
                ok += 1
                depth = sum(1 for line in open(os.path.join(out_dir, "non_pairing.a3m"))
                            if line.startswith(">"))
                print(f"  [{i}/{len(todo)}] len={len(seq):4d} OK depth={depth}")
            else:
                print(f"  [{i}/{len(todo)}] len={len(seq):4d} no a3m in result")
                fail += 1
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError) as e:
            print(f"  [{i}/{len(todo)}] len={len(seq):4d} ERROR {type(e).__name__}: {e}")
            fail += 1
            time.sleep(args.delay * 3)      # back off harder after a failure
        # Write the index every time: a run that dies mid-batch keeps what it got.
        with open(index_path, "w") as handle:
            json.dump(index, handle, indent=2)
        time.sleep(args.delay + random.uniform(0, 2))

    print(f"\ndone: {ok} fetched, {fail} failed, index -> {index_path}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
