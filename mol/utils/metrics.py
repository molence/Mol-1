# Copyright 2024 ByteDance and/or its affiliates.
# Modifications Copyright 2026 Molence Bio
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified by Molence Bio
# Based on Protenix: https://github.com/bytedance/Protenix
# Upstream revision: bd54a05d047b8925a241056f36d619700604068a
# Upstream file: protenix/utils/metrics.py

import numpy as np
import torch

from mol.utils.distributed import gather_and_merge

common_aggregator = {
    "avg": lambda x: np.mean(x),
    "median": lambda x: np.median(x),
    "pct90": lambda x: np.percentile(x, 90),
    "pct99": lambda x: np.percentile(x, 99),
    "max": lambda x: np.max(x),
    "min": lambda x: np.min(x),
}


def to_host(values):
    """Bring a dict of metric values to the host in ONE transfer per dtype.

    `SimpleMetricAggregator.add` calls `.item()` on every scalar it is
    given, and each `.item()` on a CUDA tensor is a
    `cudaStreamSynchronize`: it drains the launch queue and stops the CPU
    running ahead of the GPU. One or two of those a step is nothing. A
    codebook run emits ~76 keys from `mol.design.readout.codebook_recovery`
    -- three per residue class -- plus the design RMSDs plus the eleven
    folding losses, so the loop in `train_step` was paying ~90 of them
    every step, in the middle of the step, for numbers that are only read
    once per `log_interval`.

    `codebook_recovery` already avoids a sync per class internally (see the
    `bincount` note there); this is the other half of the same fix, since
    `add` put them straight back.

    Grouped by `(device, dtype)` and stacked, so the values that cross the
    boundary are bit-identical to what `.item()` returned -- a stacked
    float32 tensor converts to Python floats exactly as a scalar one does.
    Non-scalar and non-tensor entries are passed through untouched for
    `add` to handle as before; metrics are overwhelmingly scalars, so this
    leaves nothing material on the table.

    Returns a NEW dict. The input is not mutated, because `loss_dict` is
    still read for other purposes by the caller.
    """
    grouped = {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor) and value.dim() == 0:
            grouped.setdefault((value.device, value.dtype), []).append(key)
    if not grouped:
        return dict(values)

    out = dict(values)
    for keys in grouped.values():
        if len(keys) == 1:
            # Stacking one value buys nothing and costs a kernel launch.
            out[keys[0]] = values[keys[0]].item()
            continue
        stacked = torch.stack([values[k].detach() for k in keys])
        out.update(zip(keys, stacked.cpu().tolist()))
    return out


class SimpleMetricAggregator(object):
    """A quite simple metrics calculator that only do simple metrics aggregation."""

    def __init__(
        self, aggregator_names=None, gather_before_calc=True, need_gather=True
    ):
        super(SimpleMetricAggregator, self).__init__()
        self.gather_before_calc = gather_before_calc
        self.need_gather = need_gather
        self._metric_data = {}

        self.aggregators = {name: common_aggregator[name] for name in aggregator_names}

    def add(self, key, value, namespace="default"):
        value_dict = self._metric_data.setdefault(namespace, {})
        value_dict.setdefault(key, [])
        if isinstance(value, (float, int)):
            value = np.array([value])
        elif isinstance(value, torch.Tensor):
            if value.dim() == 0:
                value = np.array([value.item()])
            else:
                value = value.detach().cpu().numpy()
        elif isinstance(value, np.ndarray):
            pass
        else:
            raise ValueError(f"Unsupported type for metric data: {type(value)}")
        value_dict[key].append(value)

    def calc(self):
        metric_data, self._metric_data = self._metric_data, {}
        if self.need_gather and self.gather_before_calc:
            metric_data = gather_and_merge(
                metric_data, aggregation_func=lambda l: sum(l, [])
            )
        results = {}
        for agg_name, agg_func in self.aggregators.items():
            for namespace, value_dict in metric_data.items():
                for key, data in value_dict.items():
                    plain_key = f"{namespace}/{key}" if namespace != "default" else key
                    plain_key = f"{plain_key}.{agg_name}"
                    results[plain_key] = agg_func(np.concatenate(data, axis=0))
        if self.need_gather and not self.gather_before_calc:  # need gather after calc
            results = gather_and_merge(results, aggregation_func=np.mean)
        return results
