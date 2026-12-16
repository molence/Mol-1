"""
Task 8 -- the epitope channel.

Two halves, and they fail differently. The EMBEDDER fails loudly (a shape or
a class out of range), so its tests are short. The MARK SAMPLER fails
silently -- a mark on the wrong chain, a mark on atoms whose token centre is
unmarked, a schedule that quietly never fires -- and every one of those
produces a run that trains, logs a plausible curve, and learns nothing about
where to bind. That is where the weight of this file sits.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mol.design import DesignConfigError, check_config  # noqa: E402
from mol.design.blank import BINDING_ANNOTATION, blank_sample  # noqa: E402
from mol.design.epitope_channel import (  # noqa: E402
    BINDING_TYPE_IDS,
    BINDING_TYPES,
    DEFAULT_BINDING_PROBS,
    N_BINDING_CLASSES,
    EpitopeEmbedder,
    binding_from_features,
    resolve_probs,
    sample_binding_marks,
)
from tests.test_design_blank import (  # noqa: E402
    ONLY_DESIGN,
    ONLY_FOLD,
    make_system,
    one_fab,
    rng,
)

C_S_INPUTS = 449

ALWAYS_BINDING = {"specify_binding": 1.0, "specify_not_binding": 0.0,
                  "specify_binding_not_binding": 0.0, "specify_none": 0.0}
ALWAYS_NOT_BINDING = {"specify_binding": 0.0, "specify_not_binding": 1.0,
                      "specify_binding_not_binding": 0.0, "specify_none": 0.0}
ALWAYS_BOTH = {"specify_binding": 0.0, "specify_not_binding": 0.0,
               "specify_binding_not_binding": 1.0, "specify_none": 0.0}
ALWAYS_NONE = {"specify_binding": 0.0, "specify_not_binding": 0.0,
               "specify_binding_not_binding": 0.0, "specify_none": 1.0}


# --------------------------------------------------------------------------
# a geometry we control: one designed residue, and an antigen some of whose
# residues are inside the cutoff and some outside.
# --------------------------------------------------------------------------
def spread_system(near=2.0, far=30.0):
    """A Fab whose antigen has two near residues and two far ones.

    `make_system` puts a whole chain at one x, which cannot express "part of
    the antigen is the epitope" -- and that distinction is the entire point
    of having a NOT_BINDING class, so it has to be built here.
    """
    d = make_system(
        [("H", 26, "TRP", 1), ("H", 27, "GLY", 1),     # the CDR, designed
         ("H", 10, "TYR", 0),                          # framework
         ("A", 5, "SER", 0), ("A", 6, "ALA", 0),       # antigen, near
         ("A", 7, "SER", 0), ("A", 8, "ALA", 0)],      # antigen, far
        [{"antibody": ["H"], "antigen": ["A"]}])
    array = d["atom_array"]
    seq = np.asarray(array.label_seq_id).astype(str)
    chain = np.asarray(array.chain_id).astype(str)
    x = np.zeros(len(array), dtype=np.float32)
    # The framework sits as close to the CDR as the near antigen does. If
    # the mark pool were "everything not designed" rather than "this
    # instance's antigen", it would be marked -- which is the failure
    # boltzgen's `target_mask` argument exists to prevent.
    x[(chain == "H") & (seq == "10")] = near
    x[(chain == "A") & np.isin(seq, ["5", "6"])] = near
    x[(chain == "A") & np.isin(seq, ["7", "8"])] = far
    array.coord[:, 0] = x
    return d


def marks_of(d, **kwargs):
    """Run the sampler over a prepared system, at the atom level."""
    array = d["atom_array"]
    chain = np.asarray(array.chain_id).astype(str)
    seq = np.asarray(array.label_seq_id).astype(str)
    # Segment the way `blank_sample` does, so a unit test here cannot pass
    # on a residue identity the real caller never uses.
    from biotite.structure import get_residue_starts
    starts = get_residue_starts(array, add_exclusive_stop=True)
    residue_index = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    design = (chain == "H") & np.isin(seq, ["26", "27"])
    target = chain == "A"
    kwargs.setdefault("probs", ALWAYS_BINDING)
    kwargs.setdefault("noise_std", 0.0)
    drawn = sample_binding_marks(
        kwargs.pop("rng", rng(0)),
        coords=np.asarray(array.coord, dtype=float),
        residue_index=residue_index,
        design_mask=design,
        target_mask=target,
        **kwargs)
    return drawn.marks, residue_index, chain, seq


class TestEmbedder(unittest.TestCase):
    def test_the_class_order_matches_boltzgen(self):
        """A mark computed by either codebase must mean the same thing."""
        self.assertEqual(BINDING_TYPES,
                         ("UNSPECIFIED", "BINDING", "NOT_BINDING"))
        self.assertEqual(BINDING_TYPE_IDS["UNSPECIFIED"], 0)
        self.assertEqual(N_BINDING_CLASSES, 3)

    def test_zero_init_is_an_exact_no_op(self):
        m = EpitopeEmbedder(C_S_INPUTS)
        s = torch.randn(7, C_S_INPUTS)
        marks = torch.tensor([0, 1, 2, 0, 1, 2, 0])
        self.assertTrue(torch.equal(m(s, marks), s))

    def test_it_is_additive_not_concatenative(self):
        """Widening c_s_inputs past 449 breaks the strict checkpoint load."""
        m = EpitopeEmbedder(C_S_INPUTS)
        s = torch.randn(5, C_S_INPUTS)
        self.assertEqual(m(s, torch.zeros(5, dtype=torch.long)).shape, s.shape)

    def test_all_three_classes_are_distinguishable_once_trained(self):
        m = EpitopeEmbedder(C_S_INPUTS)
        torch.nn.init.normal_(m.embedding.weight, std=0.02)
        out = m(torch.zeros(3, C_S_INPUTS), torch.tensor([0, 1, 2]))
        for a, b in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(torch.allclose(out[a], out[b]))

    def test_gradient_reaches_the_embedding(self):
        m = EpitopeEmbedder(C_S_INPUTS)
        m(torch.randn(3, C_S_INPUTS), torch.tensor([0, 1, 2])).sum().backward()
        self.assertIsNotNone(m.embedding.weight.grad)
        self.assertGreater(m.embedding.weight.grad.abs().sum().item(), 0)

    def test_a_class_out_of_range_is_refused(self):
        m = EpitopeEmbedder(C_S_INPUTS)
        with self.assertRaises(ValueError):
            m(torch.randn(2, C_S_INPUTS), torch.tensor([0, 3]))

    def test_a_token_count_mismatch_is_refused(self):
        m = EpitopeEmbedder(C_S_INPUTS)
        with self.assertRaises(ValueError):
            m(torch.randn(4, C_S_INPUTS), torch.tensor([0, 1]))


class TestBindingFromFeatures(unittest.TestCase):
    def test_a_missing_key_is_unspecified_not_an_error(self):
        """The 70% case in training, and the 'I don't know' case at inference."""
        out = binding_from_features({}, 6, torch.device("cpu"))
        self.assertTrue(torch.equal(out, torch.zeros(6, dtype=torch.long)))

    def test_a_present_key_arrives_as_long(self):
        feats = {"binding_type": torch.tensor([0, 1, 2], dtype=torch.uint8)}
        out = binding_from_features(feats, 3, torch.device("cpu"))
        self.assertEqual(out.dtype, torch.long)
        self.assertTrue(torch.equal(out, torch.tensor([0, 1, 2])))


class TestProbs(unittest.TestCase):
    def test_the_defaults_are_boltzgens_shipped_values(self):
        """30% conditioned, not the 65% the plan claimed."""
        self.assertAlmostEqual(DEFAULT_BINDING_PROBS["specify_none"], 0.7)
        self.assertAlmostEqual(1.0 - DEFAULT_BINDING_PROBS["specify_none"], 0.3)
        self.assertAlmostEqual(sum(DEFAULT_BINDING_PROBS.values()), 1.0)

    def test_a_typo_is_refused_rather_than_absorbed(self):
        with self.assertRaises(ValueError):
            resolve_probs({"specify_bindng": 0.3, "specify_none": 0.7})

    def test_a_distribution_that_does_not_sum_to_one_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_probs({"specify_binding": 0.5, "specify_none": 0.4,
                           "specify_not_binding": 0.0,
                           "specify_binding_not_binding": 0.0})

    def test_a_negative_share_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_probs({"specify_binding": -0.1, "specify_none": 1.1,
                           "specify_not_binding": 0.0,
                           "specify_binding_not_binding": 0.0})


class TestSampling(unittest.TestCase):
    def test_specify_none_marks_nothing(self):
        marks, _, _, _ = marks_of(spread_system(), probs=ALWAYS_NONE)
        self.assertEqual(int(marks.sum()), 0)

    def test_binding_marks_land_on_the_near_antigen_only(self):
        marks, _, chain, seq = marks_of(spread_system(), probs=ALWAYS_BINDING)
        marked = marks == BINDING_TYPE_IDS["BINDING"]
        self.assertTrue(marked.any())
        self.assertTrue((chain[marked] == "A").all())
        self.assertTrue(np.isin(seq[marked], ["5", "6"]).all())

    def test_the_framework_is_never_marked(self):
        """boltzgen's target_mask trap: the Fab's own framework packs against
        its CDRs and would dominate any unrestricted contact cutoff."""
        for seed in range(25):
            marks, _, chain, seq = marks_of(
                spread_system(), probs=ALWAYS_BOTH, rng=rng(seed))
            self.assertEqual(int(marks[chain == "H"].sum()), 0)

    def test_not_binding_lands_only_outside_the_contact_set(self):
        for seed in range(25):
            marks, _, chain, seq = marks_of(
                spread_system(), probs=ALWAYS_NOT_BINDING, rng=rng(seed))
            marked = marks == BINDING_TYPE_IDS["NOT_BINDING"]
            if marked.any():
                self.assertTrue(np.isin(seq[marked], ["7", "8"]).all())

    def test_both_produces_both_classes_and_they_do_not_overlap(self):
        seen = set()
        for seed in range(25):
            marks, _, _, _ = marks_of(spread_system(), probs=ALWAYS_BOTH,
                                      rng=rng(seed))
            seen |= set(np.unique(marks).tolist())
        self.assertIn(BINDING_TYPE_IDS["BINDING"], seen)
        self.assertIn(BINDING_TYPE_IDS["NOT_BINDING"], seen)

    def test_a_mark_covers_every_atom_of_its_residue(self):
        """The one that would be silent. The featuriser reads ONE value per
        token, off that token's centre atom -- so marking only the atoms
        that happen to be in contact leaves most marked residues reading
        UNSPECIFIED at the centre and the channel nearly mute."""
        for seed in range(25):
            marks, residue_index, _, _ = marks_of(
                spread_system(), probs=ALWAYS_BOTH, rng=rng(seed))
            for res in np.unique(residue_index[marks > 0]):
                values = set(marks[residue_index == res].tolist())
                self.assertEqual(len(values), 1,
                                 f"residue {res} is partly marked: {values}")

    def test_the_full_epitope_is_reachable(self):
        """Deliberate difference from boltzgen, whose `integers(1, n)` is
        exclusive of n and so never reveals a complete epitope. One
        checkpoint has to serve zero, partial AND full specification."""
        full = False
        for seed in range(200):
            marks, residue_index, _, seq = marks_of(
                spread_system(), probs=ALWAYS_BINDING, rng=rng(seed))
            n_marked = len(np.unique(residue_index[marks == 1]))
            self.assertLessEqual(n_marked, 2)
            full |= n_marked == 2
        self.assertTrue(full, "the whole 2-residue epitope was never revealed")

    def test_the_same_seed_gives_the_same_marks(self):
        a, _, _, _ = marks_of(spread_system(), probs=ALWAYS_BOTH, rng=rng(7))
        b, _, _, _ = marks_of(spread_system(), probs=ALWAYS_BOTH, rng=rng(7))
        self.assertTrue(np.array_equal(a, b))

    def test_an_overlapping_design_and_target_is_refused(self):
        with self.assertRaises(ValueError):
            sample_binding_marks(
                rng(0), coords=np.zeros((2, 3)), residue_index=np.array([0, 1]),
                design_mask=np.array([True, True]),
                target_mask=np.array([False, True]), probs=ALWAYS_BINDING)

    def test_nothing_designed_marks_nothing(self):
        """A full_fold sample has no loops to measure contacts from."""
        drawn = sample_binding_marks(
            rng(0), coords=np.zeros((2, 3)), residue_index=np.array([0, 1]),
            design_mask=np.zeros(2, bool), target_mask=np.ones(2, bool),
            probs=ALWAYS_BINDING)
        self.assertEqual(int(drawn.marks.sum()), 0)
        # The task is still drawn and still reported, which is what lets the
        # audit tell this case apart from `specify_none`.
        self.assertEqual(drawn.task, "specify_binding")
        self.assertEqual(drawn.n_contact_residues, 0)

    def test_the_task_draw_happens_even_when_nothing_can_be_marked(self):
        """A draw count that depends on the data is reproducible only for
        that data -- the subtlest way a seeded pipeline stops being seeded."""
        def draws(design_present):
            generator = rng(3)
            sample_binding_marks(
                generator, coords=np.zeros((2, 3)),
                residue_index=np.array([0, 1]),
                design_mask=np.array([True, False]) if design_present
                else np.zeros(2, bool),
                target_mask=np.array([False, True]),
                probs=ALWAYS_NONE)
            return generator.integers(0, 2 ** 31)
        self.assertEqual(draws(True), draws(False))

    def test_noise_softens_the_boundary(self):
        """A hard cutoff is a rule the model can learn instead of the
        interface. With jitter, a residue just outside it is sometimes in."""
        outcomes = set()
        for seed in range(60):
            marks, _, _, seq = marks_of(
                spread_system(near=2.0, far=6.0), probs=ALWAYS_BINDING,
                noise_std=2.0, rng=rng(seed))
            outcomes.add(bool(np.isin(seq[marks == 1], ["7", "8"]).any()))
        self.assertEqual(outcomes, {True, False})


class TestBlankerIntegration(unittest.TestCase):
    def test_a_blank_label_seq_id_does_not_collapse_the_antigen(self):
        """The bug this file did not catch until real data did.

        `blank_sample` keyed `residue_index` on `chain:label_seq_id`, on the
        reasoning that an antigen is a polymer so the id is always set. It
        is not: on 6cxg, 197 of chain E's 355 atoms carry a BLANK
        label_seq_id across about 24 real residues, and 54.7% of 148
        design_train structures have at least one such antigen atom. A
        blank key collapses them all into ONE index, which under-counts the
        epitope AND marks every one of those atoms whenever that index is
        drawn -- two errors at once, invisible to every per-sample
        invariant.

        It has to go through `blank_sample`: `sample_binding_marks` takes
        `residue_index` as an argument, so a unit test of it would only be
        testing whatever the test helper built. The first version of this
        test did exactly that and passed against the bug.
        """
        patterns = set()
        for seed in range(30):
            d = spread_system()
            array = d["atom_array"]
            seq = np.asarray(array.label_seq_id).astype(object)
            chain = np.asarray(array.chain_id).astype(str)
            # Wipe the ids on the far antigen, as a real deposition does.
            # res_id survives, which is what segments them.
            seq[(chain == "A") & np.isin(seq.astype(str), ["7", "8"])] = ""
            array.set_annotation("label_seq_id", seq.astype("<U4"))
            blank_sample(d, rng(seed), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0, crop_to_fv=False,
                         binding_probs=ALWAYS_NOT_BINDING, binding_noise_std=0.0)
            marks = np.asarray(
                d["atom_array"].get_annotation(BINDING_ANNOTATION))
            if (marks == 2).any():
                patterns.add(frozenset(np.flatnonzero(marks == 2).tolist()))
        # Counted in ATOMS. Counting with the sampler's own residue_index
        # is self-referential: a collapsed index reports "one residue" and
        # the assertion passes against the very bug it should catch.
        # Two separable residues give three reachable atom sets -- each
        # alone, and both. Collapsed into one index there is exactly one.
        self.assertGreater(len(patterns), 1,
                           "every draw marked the same atoms -- the two "
                           "id-less antigen residues are being treated as one")

    def test_the_annotation_is_written_and_covers_every_atom(self):
        d = spread_system()
        blank_sample(d, rng(0), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0, crop_to_fv=False,
                     binding_probs=ALWAYS_BINDING, binding_noise_std=0.0)
        array = d["atom_array"]
        self.assertIn(BINDING_ANNOTATION, array.get_annotation_categories())
        self.assertEqual(len(array.get_annotation(BINDING_ANNOTATION)), len(array))

    def test_marking_does_not_disturb_any_blanking_decision(self):
        """ABSelector invariant 1, extended. The marks are drawn LAST, so
        turning them on must leave mode, window and design_mask untouched."""
        for seed in range(20):
            off = blank_sample(spread_system(), rng(seed), ONLY_DESIGN,
                               crop_to_fv=False, specify_binding_sites=False)
            on = blank_sample(spread_system(), rng(seed), ONLY_DESIGN,
                              crop_to_fv=False, specify_binding_sites=True)
            self.assertEqual(off.mode, on.mode)
            self.assertEqual(off.window, on.window)
            self.assertEqual(off.blanked_of_window, on.blanked_of_window)
            self.assertTrue(np.array_equal(off.design_mask, on.design_mask))
            self.assertTrue(np.array_equal(off.restype_clone, on.restype_clone))

    def test_switching_the_marks_off_writes_no_annotation(self):
        d = spread_system()
        blank_sample(d, rng(0), ONLY_DESIGN, crop_to_fv=False,
                     specify_binding_sites=False)
        self.assertNotIn(BINDING_ANNOTATION,
                         d["atom_array"].get_annotation_categories())

    def test_a_full_fold_sample_still_gets_the_annotation_unmarked(self):
        """Keeping the key present in every mode means the feature dict has
        the same shape whatever the schedule drew."""
        d = spread_system()
        blank_sample(d, rng(0), ONLY_FOLD, crop_to_fv=False,
                     binding_probs=ALWAYS_BINDING)
        marks = d["atom_array"].get_annotation(BINDING_ANNOTATION)
        self.assertEqual(int(np.asarray(marks).sum()), 0)

    def test_the_result_reports_what_was_marked(self):
        d = spread_system()
        r = blank_sample(d, rng(0), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0, crop_to_fv=False,
                         binding_probs=ALWAYS_BINDING, binding_noise_std=0.0)
        self.assertGreater(r.binding_marks[0], 0)
        self.assertEqual(r.binding_marks[1], 0)

    def test_a_structure_with_no_antibody_is_untouched(self):
        d = make_system([("A", 1, "SER", 0)], [])
        r = blank_sample(d, rng(0), ONLY_DESIGN)
        self.assertEqual(r.mode, "full_fold")
        self.assertEqual(r.binding_marks, (0, 0))


class TestPreflight(unittest.TestCase):
    """check_config, which runs before the 577M model is even built."""

    @staticmethod
    def _config(**over):
        cfg = {
            "design_sequence_head": {"enable": False, "use_coordinates": False},
            "design_mask_channel": {"enable": False},
            "design_epitope_channel": {"enable": True},
            "lora": {"enable": False},
            "loss": {"weight": {"design_sequence": 0.0}},
            "load_strict": False,
            "ema_decay": -1.0,
            "ema_mutable_param_keywords": [],
            "train_confidence_only": False,
            "data": {"design": dict({"enable": True, "task_mode": {"abselector": {"enable": True}}},
                                    **DEFAULT_BINDING_PROBS)},
        }
        cfg.update(over)
        return cfg

    def test_the_channel_is_reported(self):
        self.assertTrue(check_config(self._config())["epitope"])

    def test_a_strict_load_is_refused(self):
        with self.assertRaises(DesignConfigError):
            check_config(self._config(load_strict=True))

    def test_ema_that_does_not_cover_the_channel_is_refused(self):
        with self.assertRaises(DesignConfigError):
            check_config(self._config(ema_decay=0.999,
                                      ema_mutable_param_keywords=["lora_"]))

    def test_ema_that_covers_the_channel_passes(self):
        check_config(self._config(
            ema_decay=0.999,
            ema_mutable_param_keywords=["lora_", "design_epitope_channel"]))

    def test_a_schedule_that_is_not_a_distribution_is_refused(self):
        bad = dict(DEFAULT_BINDING_PROBS, specify_none=0.9)
        with self.assertRaises(DesignConfigError):
            check_config(self._config(
                data={"design": dict({"enable": True, "task_mode": {"abselector": {"enable": True}}},
                                     **bad)}))

    def test_the_shipped_defaults_pass(self):
        """The config this ships with must survive its own preflight."""
        from mol.config.data import data_configs

        # `enable=True` plus a NAMED mode is what a real run sends: no mode
        # ships enabled, and design-on-with-no-mode is refused by design so
        # that a run's recorded config always shows what it trained.
        design = dict(data_configs["design"], enable=True)
        design["task_mode"] = {k: {**v, "enable": k == "abselector"}
                               for k, v in design["task_mode"].items()}
        check_config(self._config(data={"design": design}))


class TestSubmitTime(unittest.TestCase):
    """The same checks at submit time, where they cost 0.3 s not a cluster."""

    @staticmethod
    def _check(flags):
        """`check_design_consistency` reads the SHIPPED default when a mode
        flag is absent, and no mode ships enabled any more -- so a flags
        dict that says nothing about the mode is refused before it reaches
        what these tests are actually about. Naming the mode here keeps
        each test on its own subject."""
        from mol.launch.sft import LaunchConfigError, check_design_consistency
        flags = {"data.design.task_mode.abselector.enable": "true", **flags}
        return check_design_consistency, LaunchConfigError, flags

    def test_a_partial_override_is_refused(self):
        """Setting one share leaves the other three at their defaults and the
        total is no longer 1 -- the likeliest way to get this wrong."""
        fn, err, flags = self._check({"data.design.specify_binding": 0.5})
        with self.assertRaises(err):
            fn(flags)

    def test_all_four_summing_to_one_passes(self):
        # `load_strict` is spelled out because `design_mask_channel` is on by
        # default, so this is a design run and the preflight would otherwise
        # refuse it for that unrelated reason before reaching the shares.
        fn, _, flags = self._check({
            "load_strict": False,
            "data.design.specify_binding": 0.3,
            "data.design.specify_not_binding": 0.1,
            "data.design.specify_binding_not_binding": 0.1,
            "data.design.specify_none": 0.5})
        fn(flags)

    def test_all_four_not_summing_to_one_is_refused(self):
        fn, err, flags = self._check({
            "data.design.specify_binding": 0.3,
            "data.design.specify_not_binding": 0.1,
            "data.design.specify_binding_not_binding": 0.1,
            "data.design.specify_none": 0.9})
        with self.assertRaises(err):
            fn(flags)

    def test_the_channel_alone_still_requires_a_non_strict_load(self):
        fn, err, flags = self._check({
            "design_epitope_channel.enable": "true", "load_strict": "true"})
        with self.assertRaises(err):
            fn(flags)


class TestLoRAKeepsItTrainable(unittest.TestCase):
    def test_the_channel_is_in_the_default_also_trainable_set(self):
        """Frozen at a zero init, it stays an exact no-op for ever and the
        run looks identical to one without the channel."""
        from mol.model.lora import DEFAULT_ALSO_TRAINABLE

        self.assertIn("design_epitope_channel", DEFAULT_ALSO_TRAINABLE)


if __name__ == "__main__":
    unittest.main()
