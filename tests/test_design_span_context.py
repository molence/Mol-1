"""A designed span must arrive with enough of its own chain to be placeable.

`SPAN_CONTEXT_MARGIN` banks the context and the cropper may not evict a
banked token, so a span that reaches the loss stranded was never GIVEN the
context. The cause is upstream, in the length draw: a segment qualified on
`span_min` alone, so a short chain could give most of itself to the span.
xid 467 logged 18 designed residues arriving with 11 context, 3 times in
600 samples.
"""

from __future__ import annotations

import sys
import unittest

import numpy as np

sys.path.insert(0, "tests")
from test_design_blank import long_chain, make_system, rng  # noqa: E402

from mol.design.task import (MIN_OWN_CONTEXT, SPAN_CONTEXT_MARGIN,  # noqa: E402
                             _design_span)

SPAN_MIN = 5


def span(system, seed, span_min=SPAN_MIN, span_max=30):
    array = system["atom_array"]
    keep = np.ones(len(array), dtype=bool)
    return _design_span(rng(seed), array, keep, span_min, span_max)


def context_of(system, mask):
    """Own-chain residues inside the banked margin, excluding the span."""
    array = system["atom_array"]
    chains = np.asarray(array.chain_id).astype(str)
    seqs = np.asarray(array.label_seq_id).astype(int)
    residues = {(c, s) for c, s in zip(chains, seqs)}
    designed = {(c, s) for c, s in zip(chains[mask], seqs[mask])}
    chain = next(iter(designed))[0]
    lo = min(s for c, s in designed if c == chain) - SPAN_CONTEXT_MARGIN
    hi = max(s for c, s in designed if c == chain) + SPAN_CONTEXT_MARGIN
    near = {(c, s) for c, s in residues if c == chain and lo <= s <= hi}
    return len(near - designed)


class TestTheGuarantee(unittest.TestCase):

    def test_every_span_leaves_enough_context(self):
        # The property itself, over chain lengths that straddle the limit.
        for n in (25, 30, 40, 60, 120):
            for seed in range(12):
                mask, note = span(long_chain(n=n), seed)
                if not mask.any():
                    continue
                self.assertGreaterEqual(
                    context_of(long_chain(n=n), mask), MIN_OWN_CONTEXT,
                    f"n={n} seed={seed}: {note}")

    def test_the_xid_467_case_is_refused_or_shortened(self):
        # 29 residues: the exact shape that logged "18 designed, 11 context".
        for seed in range(20):
            mask, _ = span(long_chain(n=29), seed)
            if mask.any():
                designed = int(np.unique(
                    np.asarray(long_chain(n=29)["atom_array"].label_seq_id)
                    [mask]).size)
                self.assertLessEqual(designed, 29 - MIN_OWN_CONTEXT)

    def test_a_chain_too_short_for_both_designs_nothing(self):
        # 24 residues cannot hold 5 designed and 20 context.
        mask, note = span(long_chain(n=24), 0)
        self.assertFalse(mask.any())
        self.assertIn("context", note)

    def test_the_smallest_workable_chain_still_designs(self):
        # span_min + MIN_OWN_CONTEXT exactly.
        mask, note = span(long_chain(n=SPAN_MIN + MIN_OWN_CONTEXT), 0)
        self.assertTrue(mask.any(), note)


class TestItDoesNotDisturbTheNormalCase(unittest.TestCase):

    def test_a_long_chain_still_spans_up_to_span_max(self):
        lengths = set()
        for seed in range(40):
            mask, _ = span(long_chain(n=300), seed, span_max=30)
            if mask.any():
                array = long_chain(n=300)["atom_array"]
                lengths.add(int(np.unique(
                    np.asarray(array.label_seq_id)[mask]).size))
        self.assertTrue(lengths, "a 300-residue chain must still design")
        self.assertLessEqual(max(lengths), 30)
        self.assertGreater(max(lengths), 20, "the cap must not bite here")

    def test_a_long_chain_is_never_refused(self):
        for seed in range(30):
            mask, note = span(long_chain(n=200), seed)
            self.assertTrue(mask.any(), f"seed={seed}: {note}")

    def test_the_rng_stream_is_unchanged(self):
        # THE RNG CONTRACT: the cap changes which length is drawn, never how
        # many draws are taken, so a run that differs in one sample stays
        # aligned for every later one.
        class Counting:
            def __init__(self, inner):
                self.inner, self.n = inner, 0

            def random(self, *a, **k):
                self.n += 1
                return self.inner.random(*a, **k)

        counts = []
        for n in (29, 300):
            counter = Counting(rng(3))
            array = long_chain(n=n)["atom_array"]
            _design_span(counter, array, np.ones(len(array), dtype=bool),
                         SPAN_MIN, 30)
            counts.append(counter.n)
        self.assertEqual(counts[0], counts[1])


class TestMultipleChains(unittest.TestCase):

    def test_a_short_chain_is_skipped_for_a_long_one(self):
        # Both present: the span must land on the chain that can hold it.
        system = make_system(
            [("S", i, "SER", 0) for i in range(1, 16)]
            + [("L", i, "SER", 0) for i in range(1, 121)], [])
        for seed in range(15):
            mask, note = span(system, seed)
            if not mask.any():
                continue
            chains = np.asarray(system["atom_array"].chain_id).astype(str)
            self.assertEqual(set(chains[mask]), {"L"}, note)


if __name__ == "__main__":
    unittest.main()
