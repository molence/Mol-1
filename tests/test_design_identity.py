"""mol.design.identity -- the identity mechanism as a swappable component.

The contract these protect: `sequence` is the default and must behave exactly
as it did before this module existed, and a config that selects the
codebook must never silently get the head instead.
"""

import unittest

import numpy as np

from mol.design import identity as im
from mol.design.blank import BACKBONE_ATOMS


class _Cfg(dict):
    """Stands in for the nested config object, which only needs `.get`."""


class TestSelection(unittest.TestCase):
    def test_both_mechanisms_are_registered(self):
        self.assertEqual(sorted(im.MECHANISMS), ["codebook", "sequence"])

    def test_the_default_is_the_pre_existing_behaviour(self):
        """An old spec has no `identity` key and must keep running."""
        self.assertEqual(im.get(None).name, "sequence")
        self.assertEqual(im.get(_Cfg()).name, "sequence")

    def test_an_empty_value_falls_back_to_the_default(self):
        self.assertEqual(im.get(_Cfg(identity="")).name, "sequence")

    def test_each_name_selects_its_own_mechanism(self):
        self.assertEqual(im.get(_Cfg(identity="sequence")).name, "sequence")
        self.assertEqual(im.get(_Cfg(identity="codebook")).name, "codebook")

    def test_an_unknown_name_raises_rather_than_falling_back(self):
        """Falling back would produce a run whose recorded config does not
        describe what trained."""
        with self.assertRaises(ValueError):
            im.get(_Cfg(identity="geometric"))

    def test_every_mechanism_satisfies_the_protocol(self):
        for s in im.MECHANISMS.values():
            self.assertIsInstance(s, im.IdentityMechanism)


class TestSeamsDiffer(unittest.TestCase):
    """Each mechanism must answer all four seams, and differ at each."""

    def setUp(self):
        self.seq = im.MECHANISMS["sequence"]
        self.cb = im.MECHANISMS["codebook"]

    def test_only_the_codebook_keeps_the_side_chain(self):
        """The property `rilango/sft_bk` dropped, which is why it failed."""
        self.assertFalse(self.seq.keeps_side_chain)
        self.assertTrue(self.cb.keeps_side_chain)

    def test_the_gathers_differ_in_the_expected_direction(self):
        names = list(BACKBONE_ATOMS) + ["CB", "CG", "OD1", "ND2"]   # ASN
        idx = list(range(len(names)))
        seq_g = self.seq.atom_gather(atom_indices=idx, atom_names=names,
                                     res_name="ASN")
        cb_g = self.cb.atom_gather(atom_indices=idx, atom_names=names,
                                   res_name="ASN")
        self.assertEqual(len(seq_g), 4)          # backbone only
        self.assertEqual(len(cb_g), 14)          # padded to the slot count
        self.assertEqual(list(cb_g[:8]), idx)    # native side chain retained

    def test_the_sequence_gather_drops_the_side_chain(self):
        names = list(BACKBONE_ATOMS) + ["CB", "CG"]
        g = self.seq.atom_gather(atom_indices=list(range(6)),
                                 atom_names=names, res_name="LEU")
        self.assertEqual(list(g), [0, 1, 2, 3])

    def test_only_the_codebook_reads_identity_from_coordinates(self):
        self.assertFalse(self.seq.reads_identity_from_coords)
        self.assertTrue(self.cb.reads_identity_from_coords)

    def test_the_sequence_mechanism_refuses_to_decode(self):
        """Identity never enters its coordinates, so a geometric readout
        would return noise that looks like a measurement."""
        with self.assertRaises(NotImplementedError):
            self.seq.decode(np.zeros((1, 14, 3)))

    def test_the_codebook_builds_no_head(self):
        """A head here would reintroduce the second currency the codebook
        exists to avoid."""
        self.assertIsNone(self.cb.build_head(_Cfg()))

    def test_the_sequence_mechanism_builds_no_head_when_disabled(self):
        self.assertIsNone(self.seq.build_head(_Cfg()))
        self.assertIsNone(
            self.seq.build_head(_Cfg(design_sequence_head={"enable": False})))


class TestMutualExclusion(unittest.TestCase):
    """check_config must refuse the combinations that train two mechanisms."""

    def _configs(self, **over):
        """The trainer's own config path, as `test_design_config.build` does."""
        import copy

        from mol.config import configs as base_configs
        from mol.config import parse_configs
        from mol.config.data import data_configs

        cfg = {**copy.deepcopy(base_configs),
               **{"data": copy.deepcopy(data_configs)}}
        parsed = parse_configs(cfg, arg_str="", fill_required_with_null=True)
        parsed.data.design.enable = over.pop("blanking", True)
        # Name the mode: nothing ships enabled, and design-on-with-no-mode
        # is refused rather than defaulted. These tests are about the
        # identity mechanism, not about mode selection.
        parsed.data.design.task_mode.abselector.enable = True
        parsed.data.design.task_mode.generate.enable = False
        parsed.data.design.identity = over.pop("identity", "codebook")
        parsed.data.design.codebook_reference = over.pop("reference", "zero")
        parsed.design_sequence_head.enable = over.pop("head", False)
        parsed.loss.weight.design_sequence = over.pop("alpha", 0.0)
        # `design_mask_channel` is on by default and adds state-dict keys the
        # released checkpoint lacks, so check_config refuses a strict load.
        # These tests are about the identity mechanism, not about loading, so
        # they opt out the way a real design run does.
        parsed.load_strict = over.pop("load_strict", False)
        return parsed

    def test_codebook_with_the_head_on_is_refused(self):
        from mol.design import check_config

        with self.assertRaises(ValueError):
            check_config(self._configs(head=True))

    def test_codebook_with_a_sequence_loss_weight_is_refused(self):
        """The term can never fire -- no logits exist -- so a non-zero
        weight means the spec is describing a run that is not happening."""
        from mol.design import check_config

        with self.assertRaises(ValueError):
            check_config(self._configs(alpha=1.0))

    def test_codebook_without_blanking_warns_rather_than_raising(self):
        """It used to raise. It cannot any more: `identity` ships as
        "codebook", so raising would make every ordinary folding run -- which
        leaves `data.design.enable` at its own default of False -- refuse to
        start. The combination is dormant rather than wrong (nothing is
        blanked, so nothing is ever encoded), and a warning still catches the
        case the guard was written for: codebook set, blanker forgotten."""
        from mol.design import check_config

        with self.assertLogs("mol.design", level="WARNING") as caught:
            reported = check_config(self._configs(blanking=False))
        self.assertIn("data.design.enable", "\n".join(caught.output))
        # ...and it must not claim the codebook is running.
        self.assertFalse(reported["codebook"])

    def test_an_unknown_identity_is_refused(self):
        from mol.design import check_config

        with self.assertRaises(ValueError):
            check_config(self._configs(identity="geometric"))

    def test_an_unknown_codebook_reference_is_refused(self):
        """Same silent-fallback shape as `identity`: a typo would fall to
        the zero arm and train a reference geometry nobody chose, with
        nothing in the log to say the spec was ignored."""
        from mol.design import check_config

        with self.assertRaises(ValueError):
            check_config(self._configs(reference="unknown"))

    def test_both_codebook_reference_arms_pass(self):
        from mol.design import check_config

        for arm in ("zero", "unk"):
            self.assertTrue(
                check_config(self._configs(reference=arm))["codebook"], arm)

    def test_the_codebook_alone_passes_and_is_reported(self):
        from mol.design import check_config

        out = check_config(self._configs())
        self.assertTrue(out["codebook"])
        self.assertFalse(out["sequence_head"])


class TestAtomInputEmaGuard(unittest.TestCase):
    """`lora.train_atom_inputs` must bring the EMA keyword with it.

    LoRA trap 4, and this instance is worse than the others. The design
    head and the channels are ZERO-initialised, so a frozen EMA copy emits
    nothing and `sequence_loss` pinned at ln(20) eventually gives it away.
    `linear_no_bias_f` is PRETRAINED: its frozen copy is a perfectly
    plausible projection, evaluation would look merely mediocre, and there
    is no canary value to notice.
    """

    BASE = {
        "data": {"design": {"enable": True, "identity": "codebook",
                            "task_mode": {"abselector": {"enable": True}}}},
        "design_sequence_head": {"enable": False},
        "design_mask_channel": {"enable": True},
        "loss": {"weight": {"design_sequence": 0.0}},
        "load_strict": False,
        "ema_decay": 0.999,
    }

    def _configs(self, train_atom_inputs, keywords):
        import copy
        cfg = copy.deepcopy(self.BASE)
        cfg["lora"] = {"enable": True, "train_atom_inputs": train_atom_inputs}
        cfg["ema_mutable_param_keywords"] = keywords
        return cfg

    def test_opting_in_without_the_keyword_is_refused(self):
        from mol.design import check_config, DesignConfigError

        with self.assertRaises(DesignConfigError) as ctx:
            check_config(self._configs(
                True, ["lora_", "design_mask_channel"]))
        self.assertIn("linear_no_bias_f", str(ctx.exception))

    def test_opting_in_with_the_keyword_passes(self):
        from mol.design import check_config

        check_config(self._configs(
            True, ["lora_", "design_mask_channel", "linear_no_bias_f"]))

    def test_leaving_it_off_needs_no_keyword(self):
        """The default must not become harder to configure."""
        from mol.design import check_config

        check_config(self._configs(False, ["lora_", "design_mask_channel"]))


if __name__ == "__main__":
    unittest.main()
