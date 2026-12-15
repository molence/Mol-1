"""
Task 8a — the design-mask channel.

The point of the channel is that `restype = UNK` is overloaded: it also means
unresolved, untypeable, and "ligand atom". Every test here guards a way the
channel could be present but silent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.design import DesignConfigError, check_config  # noqa: E402
from mol.design.mask_channel import (  # noqa: E402
    N_MASK_CLASSES,
    DesignMaskEmbedder,
    mask_from_features,
)

C_S_INPUTS = 449


class TestEmbedder:
    def test_zero_init_is_an_exact_no_op(self):
        """An enabled but untrained channel must change nothing at all."""
        m = DesignMaskEmbedder(C_S_INPUTS)
        s = torch.randn(11, C_S_INPUTS)
        mask = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0])
        assert torch.equal(m(s, mask), s)

    def test_it_is_additive_not_concatenative(self):
        """Widening c_s_inputs past 449 breaks the strict checkpoint load."""
        m = DesignMaskEmbedder(C_S_INPUTS)
        s = torch.randn(5, C_S_INPUTS)
        assert m(s, torch.zeros(5, dtype=torch.long)).shape == s.shape

    def test_once_trained_designed_and_undesigned_differ(self):
        m = DesignMaskEmbedder(C_S_INPUTS)
        torch.nn.init.normal_(m.embedding.weight, std=0.02)
        s = torch.zeros(2, C_S_INPUTS)
        out = m(s, torch.tensor([0, 1]))
        assert not torch.allclose(out[0], out[1])

    def test_gradient_reaches_the_embedding(self):
        """A channel that cannot learn is a channel that stays a no-op."""
        m = DesignMaskEmbedder(C_S_INPUTS)
        out = m(torch.randn(4, C_S_INPUTS), torch.tensor([0, 1, 1, 0]))
        out.sum().backward()
        assert m.embedding.weight.grad is not None
        assert m.embedding.weight.grad.abs().sum() > 0

    def test_token_count_mismatch_is_refused(self):
        m = DesignMaskEmbedder(C_S_INPUTS)
        with pytest.raises(ValueError, match="tokens but s_inputs has"):
            m(torch.randn(6, C_S_INPUTS), torch.zeros(5, dtype=torch.long))

    def test_a_class_outside_the_range_is_refused(self):
        m = DesignMaskEmbedder(C_S_INPUTS, n_classes=2)
        with pytest.raises(ValueError, match="outside"):
            m(torch.randn(3, C_S_INPUTS), torch.tensor([0, 1, 2]))

    def test_n_classes_below_two_is_refused(self):
        with pytest.raises(ValueError, match="at least 2"):
            DesignMaskEmbedder(C_S_INPUTS, n_classes=1)

    def test_parameter_count_is_small(self):
        m = DesignMaskEmbedder(C_S_INPUTS)
        assert sum(p.numel() for p in m.parameters()) == N_MASK_CLASSES * C_S_INPUTS


class TestMaskFromFeatures:
    def test_a_missing_key_means_nothing_is_designed(self):
        """A stock folding run has no design_mask key and must still work."""
        got = mask_from_features({}, 6, torch.device("cpu"))
        assert got.shape == (6,) and got.sum() == 0 and got.dtype == torch.long

    def test_a_bool_mask_is_converted_to_classes(self):
        feats = {"design_mask": torch.tensor([False, True, True, False])}
        got = mask_from_features(feats, 4, torch.device("cpu"))
        assert got.tolist() == [0, 1, 1, 0] and got.dtype == torch.long


class TestPreflight:
    def _cfg(self, **kw):
        base = {"design_sequence_head": {"enable": False},
                "design_mask_channel": {"enable": False},
                "lora": {"enable": False},
                "loss": {"weight": {"design_sequence": 0.0}},
                "data": {"design": {"enable": True, "task_mode": {"abselector": {"enable": True}}}},
                "load_strict": False, "ema_decay": -1.0,
                "ema_mutable_param_keywords": [], "train_confidence_only": False}
        for k, v in kw.items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k].update(v)
            else:
                base[k] = v
        return base

    def test_all_off_reports_the_channel_off(self):
        assert check_config(self._cfg()) == {
            "sequence_head": False, "lora": False, "mask_channel": False,
            "epitope": False, "codebook": False}

    def test_enabling_it_is_reported(self):
        out = check_config(self._cfg(design_mask_channel={"enable": True}))
        assert out["mask_channel"] is True

    def test_it_forces_a_non_strict_load(self):
        """It adds state-dict keys the released checkpoint does not have."""
        with pytest.raises(DesignConfigError, match="load_strict"):
            check_config(self._cfg(design_mask_channel={"enable": True},
                                   load_strict=True))

    def test_ema_must_cover_it(self):
        """Evaluation reads the EMA copy; an uncovered channel is evaluated
        at its zero init while the live weights train. Invisible in the curve."""
        with pytest.raises(DesignConfigError, match="design_mask_channel"):
            check_config(self._cfg(design_mask_channel={"enable": True},
                                   ema_decay=0.999,
                                   ema_mutable_param_keywords=["lora_"]))

    def test_ema_covering_it_passes(self):
        check_config(self._cfg(
            design_mask_channel={"enable": True}, ema_decay=0.999,
            ema_mutable_param_keywords=["lora_", "design_mask_channel"]))

    def test_without_blanking_it_warns(self, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            check_config(self._cfg(design_mask_channel={"enable": True},
                                   data={"design": {"enable": False}}))
        assert "all zeros" in caplog.text


class TestLoRAKeepsItTrainable:
    def test_it_is_in_default_also_trainable(self):
        """mark_only_lora_trainable freezes everything not named here. A
        frozen zero-init channel is an exact no-op for ever."""
        from mol.model.lora import DEFAULT_ALSO_TRAINABLE

        assert "design_mask_channel" in DEFAULT_ALSO_TRAINABLE
