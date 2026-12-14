"""The cached match keys in `MultiChainPermutation` must change nothing.

`_select_atoms_by_mol_atom_index` used to rebuild two occurrence ranks and
an argsort on every call, and it is called O(samples x chains^2) times --
once per (pred chain, candidate gt chain) pair in
`match_pred_asym_to_gt_asym`, again in `calculate_rmsd`, again in
`build_permuted_indice`. The keys depend only on `mol_atom_index`, which is
fixed for the whole call, so they are now built once per chain.

Two things make that sound, and both are tested here:

* the radix (`_occurrence_span`) can be taken over the WHOLE complex
  instead of per chain pair, because `_match_key` gives the same ordering
  and the same equalities for any radix above the highest rank present;
* only the KEYS are cached, never the gathered result -- which matters
  because `compute_best_match_heuristic` writes a fresh
  `aligned_coordinate` into every label chain on each anchor iteration.
"""

import unittest

import torch

from mol.utils.permutation.chain_permutation.heuristic import (
    MultiChainPermutation,
    _match_key,
    _occurrence_rank,
    _occurrence_span,
)

select = MultiChainPermutation._select_atoms_by_mol_atom_index


def chain(indices, **extra):
    idx = torch.as_tensor(indices, dtype=torch.long)
    out = {
        "mol_atom_index": idx,
        "coordinate": torch.arange(len(idx) * 3, dtype=torch.float).reshape(-1, 3),
        "coordinate_mask": torch.ones(len(idx)),
    }
    out.update(extra)
    return out


class TestOccurrenceSpan(unittest.TestCase):
    def test_it_bounds_the_highest_rank(self):
        x = torch.tensor([4, 5, 5, 5, 6])
        self.assertEqual(_occurrence_span(x), int(_occurrence_rank(x).max()) + 1)

    def test_an_empty_tensor_contributes_nothing(self):
        """A chain the crop left empty must not take the span down with it."""
        empty = torch.tensor([], dtype=torch.long)
        self.assertEqual(_occurrence_span(empty), 1)
        full = torch.tensor([1, 1, 1])
        self.assertEqual(_occurrence_span(empty, full), _occurrence_span(full))

    def test_it_takes_the_max_over_every_argument(self):
        self.assertEqual(
            _occurrence_span(torch.tensor([1, 1]), torch.tensor([2, 2, 2, 2])), 4)


class TestRadixIsFree(unittest.TestCase):
    """Any radix above the highest rank gives the same answer.

    This is the whole justification for hoisting `_occurrence_span` out of
    the per-chain-pair loop: a span taken over the whole complex is an
    upper bound for every chain in it, and an upper bound is enough.
    """

    def test_the_key_is_order_preserving_and_injective(self):
        x = torch.tensor([4, 5, 5, 5, 6, 4])
        need = _occurrence_span(x)
        base = _match_key(x, need)
        for radix in (need, need + 1, need + 7, need + 100):
            key = _match_key(x, radix)
            self.assertEqual(len(set(key.tolist())), len(key),
                             "keys must stay distinct")
            self.assertEqual(torch.argsort(key).tolist(),
                             torch.argsort(base).tolist(),
                             f"radix {radix} reordered the keys")

    def test_an_inflated_radix_selects_identically(self):
        source = chain([4, 5, 5, 5, 6])
        query = torch.tensor([6, 5, 5, 4, 5])
        tight = select(source, query)
        for radix in (_occurrence_span(source["mol_atom_index"], query) + bump
                      for bump in (1, 5, 64)):
            loose = select(source, query, n_rank=radix)
            self.assertTrue(torch.equal(tight["_found"], loose["_found"]))
            self.assertTrue(torch.equal(tight["coordinate"],
                                        loose["coordinate"]))
            self.assertTrue(torch.equal(tight["mol_atom_index"],
                                        loose["mol_atom_index"]))

    def test_negative_indices_still_order_correctly(self):
        """Not expected in practice, but the packing holds for them and a
        silent failure here would be a misaligned gather, not a crash."""
        x = torch.tensor([-3, -3, 0, 2])
        key = _match_key(x, _occurrence_span(x))
        self.assertEqual(key.tolist(), sorted(key.tolist()))


class TestPrecomputedKeysMatchTheDefault(unittest.TestCase):
    """Passing the cached halves must equal computing them in place."""

    def _both(self, source, query):
        radix = _occurrence_span(source["mol_atom_index"], query)
        src_key = _match_key(source["mol_atom_index"], radix)
        order = torch.argsort(src_key)
        cached = select(source, query, n_rank=radix,
                        src_sorted=(order, src_key[order]),
                        qry_key=_match_key(query, radix))
        return select(source, query), cached

    def _assert_same(self, plain, cached):
        self.assertEqual(set(plain), set(cached))
        for key in plain:
            self.assertTrue(torch.equal(plain[key], cached[key]), key)

    def test_a_plain_chain(self):
        self._assert_same(*self._both(chain([1, 2, 3]),
                                      torch.tensor([3, 1, 2])))

    def test_duplicated_indices_from_parked_slots(self):
        # 5 parks on 5 twice -- the codebook's shape in miniature.
        self._assert_same(*self._both(chain([4, 5, 5, 5, 6]),
                                      torch.tensor([4, 5, 5, 5, 6])))

    def test_a_query_atom_the_chain_does_not_have(self):
        plain, cached = self._both(chain([1, 2]), torch.tensor([1, 2, 9]))
        self._assert_same(plain, cached)
        self.assertEqual(plain["_found"].tolist(), [True, True, False])

    def test_more_copies_in_the_query_than_the_source(self):
        plain, cached = self._both(chain([5, 5]), torch.tensor([5, 5, 5]))
        self._assert_same(plain, cached)
        self.assertEqual(plain["_found"].tolist(), [True, True, False])


class TestTheCacheHoldsKeysNotResults(unittest.TestCase):
    """`compute_best_match_heuristic` rewrites `aligned_coordinate` on every
    anchor iteration. Caching the gathered dict would freeze the first
    anchor's alignment into every later chain comparison -- a wrong RMSD
    that looks like a model that cannot fold."""

    def _permuter(self):
        p = MultiChainPermutation(use_center_rmsd=True,
                                  find_gt_anchor_first=False,
                                  accept_it_as_it_is=False)
        p._n_rank = 4
        p._label_sorted_cache = {}
        p._pred_key_cache = {}
        p.label_asym_dict = {0: chain([1, 2, 3])}
        p.pred_asym_dict = {0: chain([3, 2, 1])}
        return p

    def test_a_rewritten_annotation_is_picked_up(self):
        p = self._permuter()
        p.label_asym_dict[0]["aligned_coordinate"] = torch.zeros(3, 3)
        first = p._select_label_asym(0, 0)["aligned_coordinate"]
        self.assertTrue(torch.equal(first, torch.zeros(3, 3)))

        p.label_asym_dict[0]["aligned_coordinate"] = torch.full((3, 3), 7.0)
        second = p._select_label_asym(0, 0)["aligned_coordinate"]
        self.assertTrue(torch.equal(second, torch.full((3, 3), 7.0)),
                        "the cache served a stale alignment")

    def test_the_keys_are_built_once(self):
        p = self._permuter()
        p._select_label_asym(0, 0)
        first_order = p._label_sorted_cache[0][0]
        first_key = p._pred_key_cache[0]
        p._select_label_asym(0, 0)
        self.assertIs(p._label_sorted_cache[0][0], first_order)
        self.assertIs(p._pred_key_cache[0], first_key)

    def test_it_agrees_with_the_uncached_call(self):
        p = self._permuter()
        p.label_asym_dict[0]["aligned_coordinate"] = torch.rand(3, 3)
        cached = p._select_label_asym(0, 0)
        plain = select(p.label_asym_dict[0],
                       p.pred_asym_dict[0]["mol_atom_index"])
        self.assertEqual(set(plain), set(cached))
        for key in plain:
            self.assertTrue(torch.equal(plain[key], cached[key]), key)


class TestIsolationRunsOncePerCall(unittest.TestCase):
    """`isolate_designed_chains` reads `design_mask`, `mol_id` and
    `entity_mol_id` and nothing else -- never the coordinates -- so in batch
    mode it produced the identical answer once per diffusion sample, at
    ~15 host syncs a time. It now runs above the sample loop."""

    def _batch(self, n_sample):
        n = 12
        mol_id = torch.cat([torch.zeros(6), torch.ones(6)]).long()
        coord = torch.randn(n, 3)
        label = {"coordinate": coord, "coordinate_mask": torch.ones(n),
                 "mol_id": mol_id, "entity_mol_id": torch.zeros(n).long(),
                 "mol_atom_index": torch.cat([torch.arange(6)] * 2),
                 "pae_rep_atom_mask": torch.ones(n)}
        pred = {"coordinate": torch.stack([coord] * n_sample),
                "mol_id": mol_id.clone(),
                "entity_mol_id": torch.zeros(n).long(),
                "mol_atom_index": label["mol_atom_index"].clone(),
                "pae_rep_atom_mask": torch.ones(n),
                "is_ligand": torch.zeros(n),
                "design_mask": mol_id.bool(),
                "atom_to_token_idx": torch.arange(n)}
        return pred, label

    def test_it_is_called_once_whatever_the_sample_count(self):
        from mol.utils.permutation.chain_permutation import heuristic
        import mol.design.permutation as design_permutation

        calls = []
        original = design_permutation.isolate_designed_chains

        def counting(pred, label):
            calls.append(1)
            return original(pred, label)

        design_permutation.isolate_designed_chains = counting
        try:
            for n_sample in (1, 2, 5):
                calls.clear()
                heuristic.correct_symmetric_chains(
                    *self._batch(n_sample), permute_label=False,
                    use_center_rmsd=True, find_gt_anchor_first=False,
                    accept_it_as_it_is=False)
                self.assertEqual(sum(calls), 1,
                                 f"{sum(calls)} calls for {n_sample} samples")
        finally:
            design_permutation.isolate_designed_chains = original


if __name__ == "__main__":
    unittest.main()
