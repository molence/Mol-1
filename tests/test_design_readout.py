"""mol.design.readout -- recovery for a mechanism that emits no logits.

A codebook run has no sequence loss, so it has no `ln(20)` canary and
nothing in its loss curve distinguishes designing well from designing
nothing. These tests pin the one number that does.
"""

import unittest

import numpy as np
import torch

from mol.data.constants import STD_RESIDUES
from mol.design import codebook as cb
from mol.design import identity
from mol.design.readout import CODEBOOK_PREFIX, codebook_recovery, \
    maybe_codebook_recovery

IGNORE = -100


def _residue_slots(res_name, jitter=0.0):
    """14 slot coordinates whose parking spells `res_name`."""
    backbone = np.array([[0.0, 0.0, 0.0],      # N
                         [1.5, 0.0, 0.0],      # CA
                         [3.0, 0.0, 0.0],      # C
                         [4.5, 0.0, 0.0]])     # O
    on_n, on_o = cb.CODEWORD[res_name]
    real = cb.n_real(res_name)
    side = np.stack([np.array([0.0, 8.0 + i, 0.0]) for i in range(real - 4)]) \
        if real > 4 else np.zeros((0, 3))
    offset = np.array([jitter, 0.0, 0.0])
    parked = ([backbone[0] + offset] * on_n) + ([backbone[3] + offset] * on_o)
    slots = np.concatenate(
        [backbone, side, np.asarray(parked).reshape(-1, 3)], axis=0)
    assert len(slots) == cb.N_SLOTS, (res_name, len(slots))
    return slots


def _batch(res_names, predicted=None, jitter=0.0):
    """One designed token per name, plus a 3-atom undesigned token."""
    predicted = predicted or res_names
    coords, atom_to_token, design, clone = [], [], [], []
    for token, (truth, guess) in enumerate(zip(res_names, predicted)):
        coords.append(_residue_slots(guess, jitter))
        atom_to_token += [token] * cb.N_SLOTS
        design.append(True)
        clone.append(STD_RESIDUES[truth])
    coords.append(np.zeros((3, 3)))
    atom_to_token += [len(res_names)] * 3
    design.append(False)
    clone.append(IGNORE)
    return (torch.tensor(np.concatenate(coords), dtype=torch.float32)[None],
            torch.tensor(atom_to_token),
            torch.tensor(design),
            torch.tensor(clone))


class TestRecovery(unittest.TestCase):
    def test_a_perfect_prediction_scores_one(self):
        out = codebook_recovery(*_batch(["SER", "TRP", "GLY", "ARG"]))
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 1.0)
        self.assertEqual(int(out[f"{CODEBOOK_PREFIX}n_residues"]), 4)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}undecodable"]), 0.0)

    def test_a_wrong_but_valid_prediction_scores_zero_and_decodes(self):
        """The codebook's real error mode: a clean miss, not a crash."""
        out = codebook_recovery(*_batch(["SER", "TRP"], predicted=["LYS", "TRP"]))
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 0.5)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}undecodable"]), 0.0)

    def test_undecodable_is_reported_separately_from_wrong(self):
        """Recovery alone cannot tell "no codeword" from "wrong residue",
        and they mean different things about the model."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6] = torch.tensor([1.5, 0.0, 0.0])    # park a slot on CA
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}undecodable"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 0.0)

    def test_undesigned_tokens_are_not_graded(self):
        out = codebook_recovery(*_batch(["GLY", "ALA"]))
        self.assertEqual(int(out[f"{CODEBOOK_PREFIX}n_residues"]), 2)

    def test_a_batch_that_designs_nothing_adds_no_keys(self):
        """An inert batch must not log a misleading zero."""
        coords, a2t, design, clone = _batch(["SER"])
        self.assertEqual(
            codebook_recovery(coords, a2t, torch.zeros_like(design), clone), {})

    def test_a_layout_that_is_not_14_slots_refuses_to_guess(self):
        """A reshape that happens to fit would score a misaligned decode,
        which reads as a model that cannot learn."""
        coords, a2t, design, clone = _batch(["SER"])
        self.assertEqual(
            codebook_recovery(coords[:, 1:], a2t[1:], design, clone), {})

    def test_sub_threshold_jitter_still_decodes(self):
        """The model will never place a fake atom exactly on the backbone."""
        out = codebook_recovery(*_batch(["LYS", "ASP"], jitter=0.3))
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 1.0)

    def test_jitter_past_the_threshold_becomes_a_different_residue(self):
        """Documented failure: a displaced slot reads as one fewer parked
        atom, i.e. the neighbouring residue -- quietly, never as an error."""
        out = codebook_recovery(*_batch(["LYS"], jitter=0.7))
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 0.0)

    def test_every_sample_is_graded_not_just_the_first(self):
        coords, a2t, design, clone = _batch(["SER", "TRP"])
        wrong, _, _, _ = _batch(["SER", "TRP"], predicted=["LYS", "TRP"])
        both = torch.cat([coords, wrong], dim=0)
        out = codebook_recovery(both, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 0.75)


class TestDispatch(unittest.TestCase):
    """The readout asks the mechanism, never a config string."""

    def _feats(self):
        coords, a2t, design, clone = _batch(["SER"])
        return coords, {"atom_to_token_idx": a2t, "design_mask": design,
                        "restype_clone": clone}

    def test_the_sequence_mechanism_emits_nothing(self):
        coords, feats = self._feats()
        self.assertEqual(maybe_codebook_recovery(
            identity.MECHANISMS["sequence"], {"coordinate_mini": coords},
            feats), {})

    def test_the_codebook_mechanism_emits_recovery(self):
        coords, feats = self._feats()
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate_mini": coords}, feats)
        self.assertIn(f"{CODEBOOK_PREFIX}recovery", out)

    def test_the_mini_rollout_is_preferred_over_the_denoiser_output(self):
        """On the training path `coordinate` is one step from a random noise
        level; scoring it would measure the noise draw, not the model."""
        good, feats = self._feats()
        bad, _, _, _ = _batch(["SER"], predicted=["LYS"])
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"],
            {"coordinate_mini": good, "coordinate": bad}, feats)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 1.0)

    def test_the_sample_is_used_when_there_is_no_mini_rollout(self):
        """The eval path has no mini-rollout; `coordinate` is a real sample."""
        coords, feats = self._feats()
        out = maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate": coords}, feats)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 1.0)

    def test_a_missing_feature_is_not_an_exception(self):
        coords, _ = self._feats()
        self.assertEqual(maybe_codebook_recovery(
            identity.MECHANISMS["codebook"], {"coordinate_mini": coords},
            {}), {})


class TestNamespacing(unittest.TestCase):
    """Two sections, and the rule for which key goes where.

    The codebook decode gets `codebook/` to itself: ~40 keys that exist
    only for a mechanism which hides identity in atom placement. Anything
    true of ANY design run stays in `design/`, so the sequence head and
    the codebook remain comparable on one chart.
    """

    def test_the_codebook_decode_gets_its_own_section(self):
        from mol.runner.train import design_metric_name
        self.assertEqual(
            design_metric_name(f"{CODEBOOK_PREFIX}recovery"),
            ("codebook", "recovery"))
        self.assertEqual(
            design_metric_name(f"{CODEBOOK_PREFIX}precision/trp"),
            ("codebook", "precision/trp"))

    def test_the_mechanism_agnostic_keys_stay_in_design(self):
        """The RMSDs are computed whatever the mechanism, so they belong
        beside the sequence head's own numbers rather than in a section
        that is empty on a non-codebook run."""
        from mol.design.readout import DESIGN_PREFIX
        from mol.runner.train import design_metric_name
        self.assertEqual(
            design_metric_name(f"{DESIGN_PREFIX}rmsd_designed"),
            ("design", "rmsd_designed"))
        self.assertEqual(
            design_metric_name("design_sequence_loss/recovery"),
            ("design", "recovery"))
        self.assertEqual(
            design_metric_name("design_sequence_loss"),
            ("design", "sequence_loss"))

    def test_a_plain_training_loss_is_not_a_design_metric(self):
        from mol.runner.train import design_metric_name
        self.assertIsNone(design_metric_name("mse_loss"))
        self.assertIsNone(design_metric_name("train/smooth_lddt_loss"))

    def test_the_two_sections_are_actually_different(self):
        """Guards the whole point of the split: a refactor that collapsed
        them back into one would pass every other test here."""
        from mol.design.readout import DESIGN_PREFIX
        from mol.runner.train import design_metric_name
        self.assertNotEqual(
            design_metric_name(f"{CODEBOOK_PREFIX}recovery")[0],
            design_metric_name(f"{DESIGN_PREFIX}rmsd_designed")[0])

    def test_both_prefixes_survive_the_trainer_filter(self):
        """`train_step` keeps only keys containing "loss". Neither readout
        does, so the filter needs its exemption -- without it the decode is
        computed and silently dropped. Both prefixes must be exempt, not
        just the one that existed first."""
        from mol.runner.train import is_readout_key
        self.assertTrue(is_readout_key(f"{CODEBOOK_PREFIX}recovery"))
        from mol.design.readout import DESIGN_PREFIX
        self.assertTrue(is_readout_key(f"{DESIGN_PREFIX}rmsd_designed"))
        self.assertFalse(is_readout_key("mse_loss"))

    def test_the_filter_is_wired_to_that_helper(self):
        """The source check the previous version of this test made, kept:
        `is_readout_key` being correct is no use if `train_step` does not
        call it.

        Matched loosely on purpose. The exact spelling of the filter has
        already changed once -- it moved inside the dict comprehension
        `to_host` is given, so the batched host transfer carries only the
        keys that are logged -- and pinning the literal line made this fail
        for a change that kept the wiring intact. What matters is that the
        helper is consulted where the keys are selected.
        """
        from pathlib import Path
        source = Path("mol/runner/train.py").read_text()
        self.assertIn("is_readout_key(key)", source)
        self.assertIn('"loss" in key or is_readout_key(key)', source)
        self.assertNotIn("namespace=DESIGN_METRIC_NAMESPACE)", source)


class TestParkedSlotStats(unittest.TestCase):
    """The counts move continuously; recovery does not. On xid 389 these
    would have said in one glance that the model was aiming at CA."""

    def test_a_perfect_prediction_matches_its_own_target_counts(self):
        out = codebook_recovery(*_batch(["SER", "TRP", "GLY"]))
        for atom in ("n", "o"):
            self.assertAlmostEqual(
                float(out[f"{CODEBOOK_PREFIX}parked_on_{atom}"]),
                float(out[f"{CODEBOOK_PREFIX}target_on_{atom}"]), places=5)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}misparked"]), 0.0)

    def test_target_counts_come_from_the_codeword_not_the_coordinates(self):
        """They must survive a model that predicts nothing useful, or the
        chart loses its reference line exactly when it is needed."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[:] = 0.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(
            float(out[f"{CODEBOOK_PREFIX}target_on_n"]), float(cb.CODEWORD["SER"][0]))

    def test_parking_on_ca_is_counted_as_misparked(self):
        """The xid 389 failure: slots collapse onto the backbone but onto
        CA, which the convention forbids, so every residue is undecodable."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6] = torch.tensor([1.5, 0.0, 0.0])        # CA
        coords[0, 7] = torch.tensor([3.0, 0.0, 0.0])        # C
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}parked_on_ca"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}parked_on_c"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}misparked"]), 0.2)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}undecodable"]), 1.0)

    def test_an_unparked_prediction_reads_zero_in_parked_frac(self):
        """A model that has learned nothing scatters its slots, and
        `parked_frac` says so.

        It does NOT read as undecodable: TRP's codeword is (0, 0), i.e.
        "nothing parked", so the decode returns TRP. That aliasing is
        inherent to the encoding and is exposed by `decoded_trp` rather
        than removed -- see `test_an_unparked_prediction_aliases_to_trp`.
        """
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6:14] = torch.arange(8.0).reshape(8, 1) * 20.0 + 50.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}parked_frac"]), 0.0)

    def test_an_unparked_prediction_aliases_to_trp(self):
        """The trap, pinned. A total failure on a SER scores `undecodable`
        0.0 and is reported as TRP -- so `undecodable` alone would call this
        a clean decode. `decoded_trp` is what makes it visible."""
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6:14] = torch.arange(8.0).reshape(8, 1) * 20.0 + 50.0
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}undecodable"]), 0.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}decoded_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}target_trp"]), 0.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 0.0)

    def test_a_real_trp_is_not_flagged_as_degenerate(self):
        """The gauge must not cry wolf: a correct TRP has decoded_trp and
        target_trp both 1.0, which is agreement, not collapse."""
        out = codebook_recovery(*_batch(["TRP"]))
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}decoded_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}target_trp"]), 1.0)
        self.assertAlmostEqual(float(out[f"{CODEBOOK_PREFIX}recovery"]), 1.0)

    def test_undecodable_is_non_monotonic_in_coordinate_error(self):
        """Measured on real data and reproduced here: jittering the label
        drives `undecodable` UP then back DOWN, because at large error every
        residue reads (0, 0) = TRP. A falling `undecodable` is not progress.
        """
        torch.manual_seed(0)
        names = ["SER", "GLY", "LEU", "TYR"] * 4
        undec, trp = [], []
        for sigma in (0.3, 3.0):
            coords, a2t, design, clone = _batch(names)
            out = codebook_recovery(
                coords + torch.randn_like(coords) * sigma, a2t, design, clone)
            undec.append(float(out[f"{CODEBOOK_PREFIX}undecodable"]))
            trp.append(float(out[f"{CODEBOOK_PREFIX}decoded_trp"]))
        self.assertGreater(undec[0], undec[1],
                           "undecodable should FALL as error grows")
        self.assertGreater(trp[1], trp[0],
                           "decoded_trp is what rises instead")
        self.assertGreater(trp[1], 0.5)

    def test_the_stats_are_graded_only_over_gradable_residues(self):
        out = codebook_recovery(*_batch(["GLY"]))
        self.assertEqual(int(out[f"{CODEBOOK_PREFIX}n_residues"]), 1)
        self.assertAlmostEqual(
            float(out[f"{CODEBOOK_PREFIX}parked_frac"]), 1.0)   # GLY parks all 10

    def test_every_stat_reaches_the_design_namespace(self):
        from mol.runner.train import design_metric_name
        out = codebook_recovery(*_batch(["SER"]))
        for key in out:
            self.assertIsNotNone(design_metric_name(key), key)


class TestCountAndSplitDecomposition(unittest.TestCase):
    """`misparked` counts only slots on CA or C. Once the model learns that
    rule it reads ~0 while recovery sits far below 1, and nothing says why.

    These two pairs say why. The invariant `n_real + on_N + on_O == 14`
    means the TOTAL parked count fixes the residue's atom count -- its
    group -- and the N/O split chooses within the group. Getting the total
    wrong is unrecoverable; getting only the split wrong confuses residues
    that share an atom count (ASP 2+4, LEU 4+2, MET 6+0 are all n_real=8).
    """

    def _get(self, out, key):
        return float(out[f"{CODEBOOK_PREFIX}{key}"])

    def test_a_perfect_prediction_zeroes_both(self):
        out = codebook_recovery(*_batch(["LEU", "GLY", "TRP", "SER"]))
        self.assertAlmostEqual(self._get(out, "count_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_exact"), 1.0, places=5)

    def test_a_split_error_leaves_the_count_perfect(self):
        # ASP(2+4) and LEU(4+2): same total, same group, different member.
        out = codebook_recovery(*_batch(["LEU"], predicted=["ASP"]))
        self.assertAlmostEqual(self._get(out, "count_exact"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_error"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_exact"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "split_error"), 2.0, places=5)
        self.assertAlmostEqual(self._get(out, "recovery"), 0.0, places=5)
        # ...and the old metric is blind to it, which is the whole point.
        self.assertAlmostEqual(self._get(out, "misparked"), 0.0, places=5)

    def test_a_count_error_is_unrecoverable_and_excludes_the_split(self):
        # GLY(0+10) vs TRP(0+0): different group entirely.
        out = codebook_recovery(*_batch(["GLY"], predicted=["TRP"]))
        self.assertAlmostEqual(self._get(out, "count_error"), 10.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 0.0, places=5)
        # No residue had the right total, so a split accuracy would be an
        # average over nothing. Absent, not zero and not nan.
        self.assertNotIn(f"{CODEBOOK_PREFIX}split_error", out)
        self.assertNotIn(f"{CODEBOOK_PREFIX}split_exact", out)

    def test_count_exact_is_the_ceiling_on_recovery(self):
        for truth, guess in (("LEU", "ASP"), ("GLY", "TRP"), ("SER", "SER"),
                             ("MET", "ILE"), ("ARG", "PHE")):
            out = codebook_recovery(*_batch([truth], predicted=[guess]))
            self.assertLessEqual(self._get(out, "recovery"),
                                 self._get(out, "count_exact") + 1e-6,
                                 f"{truth}->{guess}")

    def test_the_product_identity_holds(self):
        # count_exact * split_exact == recovery. This is what makes the
        # pair self-checking: if a future edit breaks the conditioning,
        # the identity stops holding and this fails.
        truth = ["LEU", "GLY", "TRP", "SER", "ASP", "MET", "ARG", "TYR"]
        guess = ["ASP", "GLY", "TRP", "SER", "ASP", "ILE", "PHE", "TYR"]
        out = codebook_recovery(*_batch(truth, predicted=guess))
        self.assertAlmostEqual(
            self._get(out, "count_exact") * self._get(out, "split_exact"),
            self._get(out, "recovery"), places=5)

    def test_a_slot_parked_nowhere_shows_up_only_in_the_count(self):
        # The failure mode neither `misparked` nor the split can see: a
        # surplus slot that lands near no backbone atom at all. It is not
        # on CA or C, so `misparked` stays clean; it simply makes the
        # codeword short.
        coords, a2t, design, clone = _batch(["GLY"])        # GLY parks 10
        coords = coords.clone()
        coords[0, 4:, 2] += 50.0        # shove every surplus slot off in z
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(self._get(out, "misparked"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "parked_frac"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_error"), 10.0, places=5)
        self.assertAlmostEqual(self._get(out, "count_exact"), 0.0, places=5)

    def test_an_inert_batch_adds_none_of_them(self):
        coords, a2t, design, clone = _batch(["LEU"])
        out = codebook_recovery(coords, a2t, torch.zeros_like(design), clone)
        self.assertEqual(out, {})


class TestSplitDenominatorAndCleanFactor(unittest.TestCase):
    """`split_exact` is a share of a SUBSET, so 1.000 over two residues is
    indistinguishable on a chart from 1.000 over twenty-five. And a residue
    can have the right total AND the right split and still fail, because a
    stray slot on CA or C vetoes the decode -- which neither error term can
    see, since both read only on_N and on_O.

    `split_n` exposes the first; `clean_exact` closes the second and makes
    the three-factor product exact.
    """

    def _get(self, out, key):
        return float(out[f"{CODEBOOK_PREFIX}{key}"])

    @staticmethod
    def _misparked(res_name):
        """`res_name`'s slots, with its parked ones moved onto CA.

        The right count and the right split would both still read correct
        if they were derived from "how many slots are near SOME backbone
        atom" -- they are not, which is the point: a CA slot is counted by
        neither, so only `clean_exact` can see it.
        """
        slots = _residue_slots(res_name).copy()
        on_n, on_o = cb.CODEWORD[res_name]
        if on_n + on_o:
            slots[cb.N_SLOTS - (on_n + on_o):] = slots[1]      # CA
        return slots

    def test_split_n_is_the_denominator_not_a_share(self):
        # Four residues, all perfectly predicted -> all four qualify.
        out = codebook_recovery(*_batch(["LEU", "GLY", "SER", "TYR"]))
        self.assertEqual(self._get(out, "split_n"), 4.0)
        self.assertEqual(self._get(out, "count_exact"), 1.0)

    def test_split_n_shrinks_with_the_qualifying_set(self):
        # Only LEU keeps its total; the other three are sent to a
        # different group, so they drop out of the split's denominator.
        out = codebook_recovery(
            *_batch(["LEU", "GLY", "SER", "TYR"],
                    predicted=["ASP", "TRP", "TRP", "TRP"]))
        self.assertEqual(self._get(out, "split_n"), 1.0)
        self.assertAlmostEqual(self._get(out, "count_exact"), 0.25, places=5)

    def test_the_xid_419_artifact_is_now_readable(self):
        # split_exact == 1.0 on a denominator of one. Before `split_n`
        # this was indistinguishable from a solved split.
        out = codebook_recovery(
            *_batch(["LEU", "GLY", "SER", "TYR"],
                    predicted=["LEU", "TRP", "TRP", "TRP"]))
        self.assertEqual(self._get(out, "split_exact"), 1.0)
        self.assertEqual(self._get(out, "split_n"), 1.0)      # ...of four
        self.assertAlmostEqual(self._get(out, "recovery"), 0.25, places=5)

    def test_a_ca_slot_is_invisible_to_count_and_split(self):
        coords, a2t, design, clone = _batch(["LEU"])
        coords[0, :cb.N_SLOTS] = torch.tensor(
            self._misparked("LEU"), dtype=coords.dtype)
        out = codebook_recovery(coords, a2t, design, clone)
        # Nothing parked on N or O now, so the COUNT is wrong -- this is
        # the honest behaviour, and it is why clean_exact is conditioned
        # on count and split rather than standing alone.
        self.assertGreater(self._get(out, "misparked"), 0.0)
        self.assertAlmostEqual(self._get(out, "recovery"), 0.0, places=5)

    def test_clean_exact_appears_and_is_one_when_nothing_is_misparked(self):
        out = codebook_recovery(*_batch(["LEU", "GLY", "SER", "TYR"]))
        self.assertAlmostEqual(self._get(out, "clean_exact"), 1.0, places=5)

    def test_the_three_factor_identity_is_exact(self):
        truth = ["LEU", "GLY", "TRP", "SER", "ASP", "MET", "ARG", "TYR"]
        guess = ["ASP", "GLY", "TRP", "SER", "ASP", "ILE", "PHE", "TYR"]
        out = codebook_recovery(*_batch(truth, predicted=guess))
        product = (self._get(out, "count_exact")
                   * self._get(out, "split_exact")
                   * self._get(out, "clean_exact"))
        self.assertAlmostEqual(product, self._get(out, "recovery"), places=5)

    def test_no_qualifying_residue_omits_both_rather_than_reporting_zero(self):
        out = codebook_recovery(*_batch(["GLY"], predicted=["TRP"]))
        self.assertNotIn(f"{CODEBOOK_PREFIX}split_n", out)
        self.assertNotIn(f"{CODEBOOK_PREFIX}clean_exact", out)

    def test_every_emitted_value_is_finite(self):
        for truth, guess in (("LEU", "ASP"), ("GLY", "TRP"), ("TRP", "GLY"),
                             ("SER", "SER"), ("ALA", "CYS")):
            out = codebook_recovery(*_batch([truth], predicted=[guess]))
            for key, value in out.items():
                self.assertTrue(torch.isfinite(value).all(), f"{key} {truth}>{guess}")


class TestTheExtremeCodewords(unittest.TestCase):
    """TRP (0,0) and GLY (0,10) are the attractors of the codebook's two
    collapse modes -- "park nothing" and "park everything". Each is the
    sole member of its group, so a miss on either is always a cross-group
    miss, which is why they are the two worth watching by name.

    Precision is the degeneracy gauge. A collapse inflates the predicted
    class without finding more of them, so precision falls while recall
    can RISE -- the pair separates those; a marginal count cannot.
    """

    def _get(self, out, key):
        return float(out[f"{CODEBOOK_PREFIX}{key}"])

    def test_the_two_are_derived_from_the_codebook_not_hardcoded(self):
        from mol.design.readout import EXTREME_RESIDUES
        self.assertEqual(EXTREME_RESIDUES, ("TRP", "GLY"))
        totals = {r: n + o for r, (n, o) in cb.CODEWORD.items()}
        self.assertEqual(totals["TRP"], 0)
        self.assertEqual(totals["GLY"], cb.N_SLOTS - 4)
        # sole members of their groups -- the property that makes a miss
        # on them unambiguous
        self.assertEqual([r for r, t in totals.items() if t == 0], ["TRP"])
        self.assertEqual([r for r, t in totals.items() if t == 10], ["GLY"])

    def test_a_perfect_prediction_gives_one_and_one(self):
        out = codebook_recovery(*_batch(["TRP", "GLY", "LEU", "SER"]))
        for key in ("trp", "gly"):
            self.assertAlmostEqual(self._get(out, f"recall/{key}"), 1.0, places=5)
            self.assertAlmostEqual(self._get(out, f"precision/{key}"), 1.0, places=5)
            self.assertEqual(self._get(out, f"n/{key}"), 1.0)

    def test_precision_catches_a_collapse_that_recall_hides(self):
        # The whole reason this is not a marginal count. Everything is
        # predicted TRP: recall is PERFECT, precision is 1/4.
        truth = ["TRP", "GLY", "LEU", "SER"]
        out = codebook_recovery(*_batch(truth, predicted=["TRP"] * 4))
        self.assertAlmostEqual(self._get(out, "recall/trp"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "precision/trp"), 0.25, places=5)

    def test_the_gly_collapse_is_caught_the_same_way(self):
        truth = ["TRP", "GLY", "LEU", "SER"]
        out = codebook_recovery(*_batch(truth, predicted=["GLY"] * 4))
        self.assertAlmostEqual(self._get(out, "recall/gly"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "precision/gly"), 0.25, places=5)

    def test_matching_marginals_do_not_imply_a_correct_pairing(self):
        # One real TRP and one predicted TRP -- a count comparison reads
        # this as perfect. They are different residues, so both precision
        # and recall are 0.
        out = codebook_recovery(*_batch(["TRP", "GLY"], predicted=["GLY", "TRP"]))
        self.assertEqual(self._get(out, "n/trp"), 1.0)
        self.assertAlmostEqual(self._get(out, "recall/trp"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "precision/trp"), 0.0, places=5)

    def test_a_class_never_predicted_omits_precision_but_keeps_recall(self):
        # "never guessed TRP" is not "always guessed TRP wrongly".
        out = codebook_recovery(*_batch(["TRP", "GLY"], predicted=["GLY", "GLY"]))
        self.assertNotIn(f"{CODEBOOK_PREFIX}precision/trp", out)
        self.assertAlmostEqual(self._get(out, "recall/trp"), 0.0, places=5)

    def test_a_class_absent_from_the_batch_omits_recall(self):
        out = codebook_recovery(*_batch(["LEU", "SER"]))
        self.assertEqual(self._get(out, "n/trp"), 0.0)
        self.assertNotIn(f"{CODEBOOK_PREFIX}recall/trp", out)

    def test_the_count_ratio_is_still_recoverable(self):
        # recall / precision == n_predicted / n_target, so nothing the
        # marginal comparison offered has been given up.
        truth = ["TRP", "GLY", "LEU", "SER"]
        guess = ["TRP", "TRP", "LEU", "SER"]
        out = codebook_recovery(*_batch(truth, predicted=guess))
        ratio = self._get(out, "recall/trp") / self._get(out, "precision/trp")
        self.assertAlmostEqual(ratio, 2.0 / 1.0, places=5)   # 2 predicted, 1 real


class TestEveryResidueIsScored(unittest.TestCase):
    """Precision and recall for all 20 classes, not just the two extremes.

    The extremes answer "has it collapsed". These answer "collapsed onto
    WHAT, and which residues is it actually getting" -- the question the
    TRP/GLY pair could only hint at.
    """

    def _get(self, out, key):
        return float(out[f"{CODEBOOK_PREFIX}{key}"])

    def test_the_class_list_covers_the_whole_codebook(self):
        from mol.design.readout import RESIDUE_CLASSES
        self.assertEqual(len(RESIDUE_CLASSES), len(cb.CODEWORD))
        self.assertEqual(
            {name for name, _ in RESIDUE_CLASSES},
            {name.lower() for name in cb.CODEWORD})

    def test_the_indices_are_the_std_residues_indices(self):
        """Not positions in some local list. If these drifted, every
        per-class number would be attributed to the wrong residue -- which
        would look like a model with a strange but stable bias."""
        from mol.design.readout import RESIDUE_CLASSES
        for name, index in RESIDUE_CLASSES:
            self.assertEqual(index, int(STD_RESIDUES[name.upper()]))

    def test_unk_is_not_a_class(self):
        """UNK is a valid STD_RESIDUES entry and is NOT a codeword, so a
        per-class metric for it could only ever read zero."""
        from mol.design.readout import RESIDUE_CLASSES
        self.assertNotIn("unk", {name for name, _ in RESIDUE_CLASSES})
        self.assertNotIn(int(STD_RESIDUES["UNK"]),
                         {index for _, index in RESIDUE_CLASSES})

    def test_n_is_emitted_for_every_class_present_or_not(self):
        """`n` is unconditional -- a zero there is information ("this
        residue was not in the batch"), unlike a zero precision."""
        from mol.design.readout import RESIDUE_CLASSES
        out = codebook_recovery(*_batch(["LEU", "SER"]))
        for name, _ in RESIDUE_CLASSES:
            self.assertIn(f"{CODEBOOK_PREFIX}n/{name}", out)

    def test_a_mid_code_residue_is_scored_like_the_extremes(self):
        # ASP is interior to the code -- it shares its atom count with LEU
        # and MET -- so it was invisible before this change.
        out = codebook_recovery(
            *_batch(["ASP", "LEU", "MET", "SER"], predicted=["ASP"] * 4))
        self.assertAlmostEqual(self._get(out, "recall/asp"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "precision/asp"), 0.25, places=5)
        self.assertAlmostEqual(self._get(out, "recall/leu"), 0.0, places=5)
        self.assertNotIn(f"{CODEBOOK_PREFIX}precision/leu", out)

    def test_a_within_group_confusion_is_localised(self):
        """The failure the count/split decomposition reports in aggregate,
        now attributed to a residue: LEU(4+2) called ASP(2+4) keeps the
        right atom count, so only the per-class pair says who lost."""
        out = codebook_recovery(*_batch(["LEU"], predicted=["ASP"]))
        self.assertAlmostEqual(self._get(out, "count_exact"), 1.0, places=5)
        self.assertAlmostEqual(self._get(out, "recall/leu"), 0.0, places=5)
        self.assertAlmostEqual(self._get(out, "precision/asp"), 0.0, places=5)

    def test_recall_weighted_by_n_reproduces_recovery(self):
        """The per-class table must be a decomposition of the headline
        number, not a second opinion on it. sum(hits) / sum(targets) over
        all classes IS recovery, so the two cannot drift apart."""
        from mol.design.readout import RESIDUE_CLASSES
        truth = ["LEU", "GLY", "TRP", "SER", "ASP", "MET", "ARG", "TYR"]
        guess = ["ASP", "GLY", "TRP", "SER", "ASP", "ILE", "PHE", "TYR"]
        out = codebook_recovery(*_batch(truth, predicted=guess))
        hits = sum(self._get(out, f"n/{name}")
                   * self._get(out, f"recall/{name}")
                   for name, _ in RESIDUE_CLASSES
                   if f"{CODEBOOK_PREFIX}recall/{name}" in out)
        total = sum(self._get(out, f"n/{name}") for name, _ in RESIDUE_CLASSES)
        self.assertAlmostEqual(total, float(len(truth)), places=5)
        self.assertAlmostEqual(hits / total, self._get(out, "recovery"), places=5)

    def test_an_undecodable_prediction_is_in_no_precision_denominator(self):
        """A -1 decode is not a vote for any class. Counting it as one
        would deflate some innocent residue's precision."""
        from mol.design.readout import RESIDUE_CLASSES
        coords, a2t, design, clone = _batch(["SER"])
        coords[0, 6] = torch.tensor([1.5, 0.0, 0.0])        # park on CA
        out = codebook_recovery(coords, a2t, design, clone)
        self.assertAlmostEqual(self._get(out, "undecodable"), 1.0, places=5)
        for name, _ in RESIDUE_CLASSES:
            self.assertNotIn(f"{CODEBOOK_PREFIX}precision/{name}", out)

    def test_every_per_class_value_is_a_share_or_a_count(self):
        out = codebook_recovery(
            *_batch(["LEU", "GLY", "TRP", "SER"], predicted=["ASP"] * 4))
        for key, value in out.items():
            short = key[len(CODEBOOK_PREFIX):]
            if short.startswith(("recall/", "precision/")):
                self.assertGreaterEqual(float(value), 0.0, key)
                self.assertLessEqual(float(value), 1.0, key)
            elif short.startswith("n/"):
                self.assertGreaterEqual(float(value), 0.0, key)

    def test_the_whole_table_lands_in_the_codebook_section(self):
        from mol.runner.train import design_metric_name
        out = codebook_recovery(*_batch(["LEU", "TRP"]))
        for key in out:
            namespace, _ = design_metric_name(key)
            self.assertEqual(namespace, "codebook", key)


class TestThePerClassToggle(unittest.TestCase):
    """`data.design.per_class_metrics` turns the 60-key table off.

    The point of the flag is that it changes ONLY the table. If it moved
    any other number, a run logged with it off could not be compared with
    one logged with it on, which is the main reason to flip it.
    """

    NAMES = ["LEU", "GLY", "TRP", "SER", "ASP"]

    @staticmethod
    def _per_class_keys(out):
        return {k for k in out
                if k[len(CODEBOOK_PREFIX):].startswith(
                    ("n/", "recall/", "precision/"))}

    def test_on_by_default(self):
        from mol.design.readout import PER_CLASS_DEFAULT
        self.assertTrue(PER_CLASS_DEFAULT)
        out = codebook_recovery(*_batch(self.NAMES))
        self.assertTrue(self._per_class_keys(out))

    def test_off_emits_none_of_them(self):
        out = codebook_recovery(*_batch(self.NAMES), per_class=False)
        self.assertEqual(self._per_class_keys(out), set())

    def test_off_leaves_every_other_key_bit_identical(self):
        """The guarantee that makes the two settings comparable."""
        on = codebook_recovery(*_batch(self.NAMES, predicted=["ASP"] * 5))
        off = codebook_recovery(*_batch(self.NAMES, predicted=["ASP"] * 5),
                                per_class=False)
        self.assertEqual(set(off), set(on) - self._per_class_keys(on))
        for key in off:
            self.assertEqual(float(off[key]), float(on[key]), key)

    def test_the_headline_numbers_survive(self):
        """Named explicitly, so a future refactor that put `recovery`
        inside the per-class branch fails here rather than in a run."""
        out = codebook_recovery(*_batch(self.NAMES), per_class=False)
        for key in ("recovery", "undecodable", "n_residues", "count_exact",
                    "split_exact", "clean_exact", "misparked", "parked_frac",
                    "decoded_trp", "target_trp"):
            self.assertIn(f"{CODEBOOK_PREFIX}{key}", out)

    def test_the_config_reader_defaults_to_on(self):
        """An absent key, and an absent config entirely, both mean the
        behaviour that predates the flag."""
        from mol.design.readout import per_class_enabled
        self.assertTrue(per_class_enabled(None))
        self.assertTrue(per_class_enabled({}))
        self.assertTrue(per_class_enabled({"identity": "codebook"}))

    def test_the_config_reader_honours_an_explicit_setting(self):
        from mol.design.readout import per_class_enabled
        self.assertFalse(per_class_enabled({"per_class_metrics": False}))
        self.assertTrue(per_class_enabled({"per_class_metrics": True}))

    def test_the_config_reader_takes_an_attribute_object_too(self):
        """`parse_configs` yields an object, not a dict, and `resolve_name`
        beside it already handles both. This must not be the one that
        silently falls back to the default on a real run."""
        from mol.design.readout import per_class_enabled

        class Cfg:
            per_class_metrics = False

        self.assertFalse(per_class_enabled(Cfg()))

    def test_the_flag_is_declared_in_the_design_config(self):
        """Reachable as `--data.design.per_class_metrics`, which is the
        only way a run can actually set it."""
        from mol.config.data import data_configs
        self.assertIn("per_class_metrics", data_configs["design"])
        self.assertIs(data_configs["design"]["per_class_metrics"], True)

    def test_the_adapter_passes_it_through(self):
        from mol.design import identity
        from mol.design.readout import maybe_codebook_recovery

        coords, a2t, design, clone = _batch(self.NAMES)
        feats = {"atom_to_token_idx": a2t, "design_mask": design,
                 "restype_clone": clone}
        mech = identity.MECHANISMS["codebook"]
        on = maybe_codebook_recovery(mech, {"coordinate_mini": coords}, feats)
        off = maybe_codebook_recovery(mech, {"coordinate_mini": coords}, feats,
                                      per_class=False)
        self.assertTrue(self._per_class_keys(on))
        self.assertEqual(self._per_class_keys(off), set())

    def test_the_flag_is_not_stored_on_the_shared_mechanism(self):
        """`MECHANISMS` holds one instance per name for the whole process,
        so a per-run attribute set there would leak between models. The
        flag must live on the model, not on the mechanism."""
        from mol.design import identity
        mech = identity.MECHANISMS["codebook"]
        self.assertFalse(hasattr(mech, "per_class_metrics"))
        self.assertIs(identity.get({"identity": "codebook"}), mech)


if __name__ == "__main__":
    unittest.main()
