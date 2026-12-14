"""Differential test: current `correct_symmetric_chains` vs a frozen snapshot.

Kept as a tool rather than a test because it needs a COPY of the module as
it stood before a change, which only exists while that change is being
made:

    cp mol/utils/permutation/chain_permutation/heuristic.py /tmp/ref.py
    # ... edit the real one ...
    python tools/equiv_chain_permutation.py /tmp/ref.py 500

The invariants the optimisation relies on are covered permanently in
`tests/test_chain_permutation_keys.py`; this is the belt to that braces,
for when the whole algorithm has to come out identical.

Loads a snapshot of the pre-optimisation module from a path given on the
command line, runs both implementations over randomised multi-chain inputs
that exercise the cases the optimisation touches -- symmetric entities,
duplicated `mol_atom_index` (the codebook's parked slots), cropped
predictions, design masks -- and asserts the outputs are identical.

Usage:
    python tools/equiv_chain_permutation.py /tmp/molperf/heuristic_ref.py [n_cases]
"""

import importlib.util
import random
import sys
import time

import torch


def load_reference(path: str):
    spec = importlib.util.spec_from_file_location("heuristic_ref", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["heuristic_ref"] = module
    spec.loader.exec_module(module)
    return module


def make_case(seed: int):
    """A randomised complex with symmetric entities and codebook padding."""
    g = torch.Generator().manual_seed(seed)

    n_entity = int(torch.randint(1, 4, (1,), generator=g))
    chains, entities = [], []
    for e in range(n_entity):
        copies = int(torch.randint(1, 4, (1,), generator=g))
        length = int(torch.randint(8, 40, (1,), generator=g))
        for _ in range(copies):
            chains.append(length)
            entities.append(e)

    mol_id, entity_mol_id, mol_atom_index = [], [], []
    for asym, (length, entity) in enumerate(zip(chains, entities)):
        idx = torch.arange(length)
        # The codebook parks surplus slots on their host atom, so the n-th
        # slot inherits the host's mol_atom_index. Reproduce that: some
        # values repeat, in runs, exactly as `apply_gather` leaves them.
        if int(torch.randint(0, 2, (1,), generator=g)):
            n_dup = int(torch.randint(1, max(2, length // 3), (1,), generator=g))
            dup_at = torch.randperm(length, generator=g)[:n_dup]
            idx[dup_at] = idx[(dup_at - 1).clamp(min=0)]
        mol_atom_index.append(idx)
        mol_id.append(torch.full((length,), asym))
        entity_mol_id.append(torch.full((length,), entity))

    mol_id = torch.cat(mol_id)
    entity_mol_id = torch.cat(entity_mol_id)
    mol_atom_index = torch.cat(mol_atom_index)
    n_atom = len(mol_id)

    coordinate = torch.randn(n_atom, 3, generator=g) * 10
    coordinate_mask = (torch.rand(n_atom, generator=g) > 0.1).float()
    # Every atom is its own token representative for part of the cases, a
    # sparse subset for the rest -- both reach `_parse_atom_feature_dict`.
    if int(torch.randint(0, 2, (1,), generator=g)):
        rep = torch.ones(n_atom)
    else:
        rep = (torch.rand(n_atom, generator=g) > 0.3).float()
        rep[0] = 1.0

    label = {
        "coordinate": coordinate,
        "coordinate_mask": coordinate_mask,
        "mol_id": mol_id,
        "entity_mol_id": entity_mol_id,
        "mol_atom_index": mol_atom_index,
        "pae_rep_atom_mask": rep,
    }

    n_sample = int(torch.randint(1, 4, (1,), generator=g))
    pred_coordinate = coordinate.clone()
    # Swap two symmetric copies in the prediction for a third of the cases,
    # so the matcher has to actually find a non-identity permutation --
    # otherwise `build_permuted_indice` is only ever exercised on the
    # identity match and the interesting path goes untested.
    if int(torch.randint(0, 3, (1,), generator=g)) == 0:
        for entity in range(n_entity):
            copies = [a for a, e in enumerate(entities) if e == entity]
            if len(copies) >= 2:
                a, b = copies[0], copies[1]
                mask_a, mask_b = mol_id == a, mol_id == b
                if int(mask_a.sum()) == int(mask_b.sum()):
                    swap = pred_coordinate[mask_a].clone()
                    pred_coordinate[mask_a] = pred_coordinate[mask_b]
                    pred_coordinate[mask_b] = swap
                break

    pred = {
        "coordinate": torch.stack([
            pred_coordinate + torch.randn(n_atom, 3, generator=g) * 0.5
            for _ in range(n_sample)
        ]),
        "mol_id": mol_id.clone(),
        "entity_mol_id": entity_mol_id.clone(),
        "mol_atom_index": mol_atom_index.clone(),
        "pae_rep_atom_mask": rep.clone(),
        "is_ligand": torch.zeros(n_atom),
    }

    # `isolate_designed_chains` only fires when the design keys are present,
    # so half the cases carry them and half do not.
    if int(torch.randint(0, 2, (1,), generator=g)):
        n_token = n_atom
        design_mask = torch.zeros(n_token, dtype=torch.bool)
        designed_chain = int(torch.randint(0, len(chains), (1,), generator=g))
        design_mask[mol_id == designed_chain] = True
        pred["design_mask"] = design_mask
        pred["atom_to_token_idx"] = torch.arange(n_atom)
    return pred, label


def fresh(case):
    """Deep-ish copy: both implementations mutate their inputs in place."""
    pred, label = case
    return ({k: v.clone() for k, v in pred.items()},
            {k: v.clone() for k, v in label.items()})


def compare(a, b, path=""):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor), path
        assert a.shape == b.shape, f"{path}: shape {a.shape} vs {b.shape}"
        assert torch.equal(a, b), f"{path}: values differ"
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys differ"
        for k in a:
            compare(a[k], b[k], f"{path}.{k}")
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
        return
    if a is None or b is None:
        assert a is None and b is None, f"{path}: {a} vs {b}"
        return
    if isinstance(a, float):
        assert abs(a - b) < 1e-9, f"{path}: {a} vs {b}"
        return
    assert a == b, f"{path}: {a} vs {b}"


KWARGS = dict(use_center_rmsd=True, find_gt_anchor_first=False,
              accept_it_as_it_is=False)


def run(fn, case, seed):
    # `find_anchor_asym_chain_in_predictions` picks its anchor with
    # `random.choice` off the global RNG, so the algorithm is stochastic.
    # Pin the stream identically for both sides or the comparison measures
    # the RNG rather than the change.
    random.seed(seed)
    pred, label = fresh(case)
    try:
        out = fn(pred, label, permute_label=False, **KWARGS)
        return ("ok", out[0], out[1], out[2], out[3])
    except Exception as exc:        # a refused permutation is also an output
        return ("raised", type(exc).__name__, str(exc))


def main():
    ref_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/molperf/heuristic_ref.py"
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    ref = load_reference(ref_path)
    from mol.utils.permutation.chain_permutation import heuristic as cur

    t_ref = t_cur = 0.0
    outcomes = {}
    for seed in range(n_cases):
        case = make_case(seed)

        t0 = time.perf_counter()
        a = run(ref.correct_symmetric_chains, case, seed)
        t_ref += time.perf_counter() - t0

        t0 = time.perf_counter()
        b = run(cur.correct_symmetric_chains, case, seed)
        t_cur += time.perf_counter() - t0

        outcomes[a[0]] = outcomes.get(a[0], 0) + 1
        try:
            compare(a, b, f"seed{seed}")
        except AssertionError as exc:
            print(f"MISMATCH on seed {seed}: {exc}")
            raise SystemExit(1)

    print(f"{n_cases} cases identical  ({outcomes})")
    print(f"reference {t_ref:.2f}s   current {t_cur:.2f}s   "
          f"speedup {t_ref / max(t_cur, 1e-9):.2f}x")


if __name__ == "__main__":
    main()
