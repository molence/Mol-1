"""`to_host` moves the metric transfer earlier; it must move nothing else.

`SimpleMetricAggregator.add` calls `.item()` on every scalar, and on CUDA
each of those is a `cudaStreamSynchronize` that stops the CPU running ahead
of the GPU. A codebook run logs ~90 scalars a step -- three per residue
class out of `codebook_recovery`, plus the design RMSDs, plus the folding
losses -- so `train_step` was paying ~90 of them mid-step for numbers read
once per `log_interval`.

`to_host` batches that into one transfer per `(device, dtype)`. The
aggregator itself is untouched, so the only thing that can go wrong is a
value changing on the way across, and that is what these check.
"""

import unittest

import numpy as np
import torch

from mol.utils.metrics import SimpleMetricAggregator, to_host

AGGS = ["avg", "median", "pct90", "pct99", "max", "min"]


def aggregate(batches, transform):
    agg = SimpleMetricAggregator(AGGS, need_gather=False)
    for batch in batches:
        for key, value in transform(batch).items():
            agg.add(key, value, namespace="train")
    return agg.calc()


class TestValuesAreUnchanged(unittest.TestCase):
    def _batches(self, n=6):
        g = torch.Generator().manual_seed(0)
        out = []
        for _ in range(n):
            batch = {f"codebook_readout/recall/res{i}": torch.rand((), generator=g)
                     for i in range(20)}
            batch.update({f"loss{i}": torch.randn((), generator=g)
                          for i in range(6)})
            # The dtypes the readout and the losses actually emit, plus the
            # shapes `add` has its own branches for.
            batch["bf16"] = torch.randn((), generator=g).to(torch.bfloat16)
            batch["f64"] = torch.randn((), generator=g, dtype=torch.float64)
            batch["counter"] = torch.randint(0, 99, (), generator=g)
            batch["plain_float"] = 0.25
            batch["plain_int"] = 7
            batch["vector"] = torch.randn(4, generator=g)
            batch["numpy"] = np.array([1.0, 2.0])
            batch["with_grad"] = (
                torch.randn((), generator=g).requires_grad_(True) * 2)
            out.append(batch)
        return out

    def test_the_aggregated_numbers_are_identical(self):
        batches = self._batches()
        before = aggregate(batches, lambda b: b)
        after = aggregate(batches, to_host)
        self.assertEqual(set(before), set(after))
        for key in before:
            a, b = before[key], after[key]
            if isinstance(a, float) and np.isnan(a):
                self.assertTrue(np.isnan(b), key)
            else:
                self.assertEqual(a, b, key)

    def test_the_stacked_path_is_exact_for_every_dtype(self):
        """The batched route goes through `torch.stack(...).cpu().tolist()`
        rather than `.item()`, so it has to produce the same NUMBER and the
        same Python TYPE -- an int metric that came back as a float would
        change what `np.concatenate` stores and, for `median`, what it
        returns. A single value of a dtype takes the `.item()` branch, so
        this needs several of each to reach the stacking one."""
        g = torch.Generator().manual_seed(1)
        for dtype in (torch.bfloat16, torch.float16, torch.float32,
                      torch.float64, torch.int64, torch.int32, torch.int8,
                      torch.bool):
            if dtype is torch.bool:
                values = [torch.tensor(b) for b in (True, False, True)]
            elif dtype.is_floating_point:
                values = [torch.randn((), generator=g).to(dtype)
                          for _ in range(3)]
            else:
                values = [torch.randint(-50, 50, (), generator=g).to(dtype)
                          for _ in range(3)]
            got = to_host({f"k{i}": v for i, v in enumerate(values)})
            for i, value in enumerate(values):
                self.assertEqual(got[f"k{i}"], value.item(), f"{dtype} k{i}")
                self.assertIs(type(got[f"k{i}"]), type(value.item()),
                              f"{dtype} k{i} changed Python type")

    def test_a_lone_dtype_is_not_stacked_but_still_converted(self):
        """One value of a dtype buys nothing from stacking, so that branch
        takes `.item()` directly -- it must still produce a scalar."""
        out = to_host({"only": torch.tensor(3, dtype=torch.int8)})
        self.assertEqual(out["only"], 3)
        self.assertNotIsInstance(out["only"], torch.Tensor)

    def test_a_tensor_requiring_grad_is_detached_not_refused(self):
        value = torch.randn((), requires_grad=True) * 2
        twin = torch.randn((), requires_grad=True) * 2
        out = to_host({"a": value, "b": twin})
        self.assertAlmostEqual(out["a"], value.item(), places=6)
        self.assertAlmostEqual(out["b"], twin.item(), places=6)


class TestItLeavesEverythingElseAlone(unittest.TestCase):
    def test_non_scalars_pass_through_untouched(self):
        """`add` has its own `.cpu().numpy()` path for vectors. Metrics are
        overwhelmingly scalars, so there is nothing material to gain by
        duplicating it here, and duplicating it is a second thing to keep
        in step."""
        vector = torch.randn(5)
        out = to_host({"v": vector})
        self.assertIs(out["v"], vector)

    def test_non_tensors_pass_through_untouched(self):
        out = to_host({"f": 1.5, "i": 2, "s": "text", "n": None})
        self.assertEqual(out, {"f": 1.5, "i": 2, "s": "text", "n": None})

    def test_an_empty_dict_is_fine(self):
        self.assertEqual(to_host({}), {})

    def test_it_does_not_mutate_its_input(self):
        """`loss_dict` is still read after the metric loop."""
        original = {"a": torch.tensor(1.0), "b": torch.tensor(2.0)}
        snapshot = dict(original)
        to_host(original)
        self.assertEqual(original.keys(), snapshot.keys())
        for key in original:
            self.assertIs(original[key], snapshot[key])
            self.assertIsInstance(original[key], torch.Tensor)

    def test_it_returns_a_new_dict_even_with_nothing_to_do(self):
        source = {"v": torch.randn(3)}
        self.assertIsNot(to_host(source), source)


class TestOneTransferPerDtype(unittest.TestCase):
    """The point of the exercise. Counted through `Tensor.cpu`, which is
    what actually crosses the boundary."""

    def test_many_scalars_of_one_dtype_cross_once(self):
        calls = []
        original = torch.Tensor.cpu

        def counting(self, *args, **kwargs):
            calls.append(1)
            return original(self, *args, **kwargs)

        values = {f"k{i}": torch.tensor(float(i)) for i in range(40)}
        torch.Tensor.cpu = counting
        try:
            out = to_host(values)
        finally:
            torch.Tensor.cpu = original
        self.assertEqual(sum(calls), 1, f"{sum(calls)} transfers for 40 keys")
        self.assertEqual([out[f"k{i}"] for i in range(40)],
                         [float(i) for i in range(40)])


if __name__ == "__main__":
    unittest.main()
