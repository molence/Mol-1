"""mol.design.blank -- erasing CDR loops at load time.

Task 4 of Stage 1. The invariant that matters most is the atom count:
a blanked residue must look exactly like every other blanked residue, because
the number of atoms is itself an identity leak (14 atoms can only be TRP).
"""

import collections
import unittest

import numpy as np
from biotite.structure import AtomArray

from dfutils.sampling import TaskSchedule
from mol.data.constants import STD_RESIDUES
from mol.data.tokenizer import Token, TokenArray
from mol.design.blank import (
    BACKBONE_ATOMS,
    BLANK_RESNAME,
    IGNORE_INDEX,
    blank_sample,
)
from mol.design import codebook
from mol.design.cdr import GROUP_ANNOTATION, INSTANCES_KEY

ONLY_DESIGN = TaskSchedule({"loop_design": 1.0})
ONLY_FOLD = TaskSchedule({"full_fold": 1.0})

#: side-chain atoms per residue, so the atom count differs by residue type
SIDE = {"TRP": ["CB", "CG", "CD1", "CD2"], "TYR": ["CB", "CG"],
        "GLY": [], "ALA": ["CB"], "SER": ["CB", "OG"]}


def make_system(residues, instances, chain_x=None, entities=None, side=None):
    """residues = [(chain, seq_id, res_name, cdr_group), ...] -> bioassembly dict.

    `side` overrides the per-residue side-chain atom names. The default
    SIDE is deliberately too short to be a real residue, which is fine for
    the sequence path but not for the codebook, whose layout is keyed on the
    real heavy-atom count -- so the codebook tests pass their own.

    `chain_x` places a chain along x, in angstrom: context is decided by
    geometry at load time now, so a test that cares about it has to say
    where its chains are. Default 0 puts everything on top of everything.
    """
    side = SIDE if side is None else side
    rows = []
    for chain, seq, name, group in residues:
        for atom in list(BACKBONE_ATOMS) + side.get(name, []):
            rows.append((chain, str(seq), name, atom, group))
    n = len(rows)
    array = AtomArray(n)
    array.coord = np.zeros((n, 3), dtype=np.float32)
    if chain_x:
        array.coord[:, 0] = [float(chain_x.get(r[0], 0.0)) for r in rows]
    array.set_annotation("label_asym_id", np.array([r[0] for r in rows], dtype="<U4"))
    # chain_id is what the design module keys on: unique per physical
    # chain, where label_asym_id is shared by symmetry copies.
    array.set_annotation("chain_id", np.array([r[0] for r in rows], dtype="<U6"))
    array.set_annotation("label_seq_id", np.array([r[1] for r in rows], dtype="<U4"))
    # res_id, which biotite's `get_residue_starts` segments on. Without it
    # every atom carries res_id -1 and two adjacent residues of the SAME name
    # merge into one -- so a fixture that omits it passes or fails by accident
    # of which residue names happen to sit next to each other.
    array.res_id = np.array([int(r[1]) if str(r[1]).isdigit() else -1
                             for r in rows], dtype=int)
    for field in ("res_name", "cano_seq_resname"):
        array.set_annotation(field, np.array([r[2] for r in rows], dtype="<U5"))
    array.set_annotation("atom_name", np.array([r[3] for r in rows], dtype="<U5"))
    array.set_annotation(GROUP_ANNOTATION, np.array([r[4] for r in rows], dtype=np.int8))
    array.set_annotation("distogram_rep_atom_mask",
                         np.array([1 if r[3] == "CB" else 0 for r in rows], dtype=np.int8))
    array.set_annotation("is_ligand", np.zeros(n, dtype=bool))
    array.set_annotation("is_resolved", np.ones(n, dtype=bool))
    # ref_pos is the CCD ideal conformer of the TRUE residue, which is a
    # perfect codebook for identity -- give each residue type a distinct
    # one so a test can tell whether blanking erased it.
    offset = {name: float(i + 1) for i, name in enumerate(sorted(side))}
    array.set_annotation("ref_pos", np.array(
        [[offset.get(r[2], 0.0), 0.0, 0.0] for r in rows], dtype=np.float32))
    array.set_annotation("label_entity_id", np.array(
        [(entities or {}).get(r[0], r[0]) for r in rows], dtype="<U4"))

    tokens, cursor = [], 0
    for chain, seq, name, group in residues:
        size = len(BACKBONE_ATOMS) + len(side.get(name, []))
        token = Token(STD_RESIDUES.get(name, 20))
        token.atom_indices = list(range(cursor, cursor + size))
        token.atom_names = list(BACKBONE_ATOMS) + side.get(name, [])
        token.centre_atom_index = cursor + 1          # CA
        tokens.append(token)
        cursor += size
    return {"atom_array": array, "token_array": TokenArray(tokens),
            INSTANCES_KEY: instances}


def one_fab():
    return make_system(
        [("H", 26, "TRP", 1), ("H", 27, "GLY", 1), ("H", 28, "TYR", 1),
         ("H", 50, "SER", 2), ("H", 99, "ALA", 3),
         ("H", 10, "TYR", 0),                      # framework
         ("A", 5, "SER", 0), ("A", 6, "ALA", 0)],  # antigen
        [{"antibody": ["H"], "antigen": ["A"]}])


def fab_with_framework(n=30):
    """`one_fab` plus enough framework for a span to keep its context.

    `one_fab` is six residues, which no longer designs anything: since
    2026-12-12 `_design_span` refuses a chain that cannot spare
    `MIN_OWN_CONTEXT` (20) residues beside the span, because a span that
    eats its own chain arrives stranded and unplaceable. Real chains clear
    that easily -- measured median own-chain context 145 over 692 protenix
    samples -- so the fixture, not the rule, is what was unrealistic.
    """
    CDR = {26: ("TRP", 1), 27: ("GLY", 1), 28: ("TYR", 1),
           50: ("SER", 2), 55: ("ALA", 3)}
    # CONTIGUOUS. `one_fab` numbers its residues 26..28, 50, 99 -- Kabat
    # style, with real gaps between them -- and the margin around a span on
    # the 26..28 island holds four residues however long the chain is. A
    # chain with numbering gaps is exactly what the guard is for, so the
    # fixture has to be a chain the guard should pass.
    rows = [("H", i, *CDR.get(i, ("SER", 0))) for i in range(20, 20 + n + 11)]
    rows += [("A", 5, "SER", 0), ("A", 6, "ALA", 0)]
    return make_system(rows, [{"antibody": ["H"], "antigen": ["A"]}])


def rng(seed=0):
    return np.random.default_rng(seed)


class TestAtomCountInvariant(unittest.TestCase):
    """A varying atom count is exactly what would leak identity."""

    def test_every_blanked_residue_has_the_same_atom_count(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        blanked = [t for t, m in zip(d["token_array"], r.design_mask) if m]
        self.assertGreater(len(blanked), 1)
        self.assertEqual({len(t.atom_indices) for t in blanked},
                         {len(BACKBONE_ATOMS)})

    def test_TRP_and_GLY_end_up_indistinguishable(self):
        # TRP has the most side-chain atoms and GLY has none. If the count
        # survived blanking, a 4-atom blank would simply mean "glycine".
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        by_name = {}
        for token, blank in zip(d["token_array"], r.design_mask):
            if blank:
                by_name.setdefault(tuple(token.atom_names), 0)
                by_name[tuple(token.atom_names)] += 1
        self.assertEqual(list(by_name), [tuple(BACKBONE_ATOMS)])

    def test_the_fifth_atom_is_not_CB_because_GLY_would_get_OXT(self):
        # The reason the layout is four atoms and not five.
        from mol.data.constants import RES_ATOMS_DICT
        self.assertEqual(list(RES_ATOMS_DICT["GLY"])[4], "OXT")
        self.assertEqual(list(RES_ATOMS_DICT["TYR"])[4], "CB")
        self.assertNotIn("CB", BACKBONE_ATOMS)


class TestBlanking(unittest.TestCase):
    def test_blanked_residues_are_renamed_in_both_name_fields(self):
        # The featuriser reads cano_seq_resname for restype and res_name at
        # three further places; leaving either would leak the identity.
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        centres = [t.centre_atom_index for t, m in zip(d["token_array"], r.design_mask) if m]
        for field in ("res_name", "cano_seq_resname"):
            values = np.asarray(array.get_annotation(field)).astype(str)
            self.assertEqual(set(values[centres]), {BLANK_RESNAME})

    def test_restype_clone_holds_the_erased_identity(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        recovered = {int(v) for v in r.restype_clone[r.design_mask]}
        self.assertTrue(recovered <= set(range(20)))
        self.assertIn(STD_RESIDUES["TRP"], recovered)

    def test_unblanked_positions_carry_the_ignore_index(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        self.assertTrue((r.restype_clone[~r.design_mask] == IGNORE_INDEX).all())

    def test_framework_and_antigen_are_never_blanked(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        chains = np.asarray(d["atom_array"].label_asym_id).astype(str)
        centres = np.array([t.centre_atom_index for t in d["token_array"]])
        groups = np.asarray(d["atom_array"].get_annotation(GROUP_ANNOTATION))[centres]
        self.assertFalse(bool((r.design_mask & (groups == 0)).any()))

    def test_the_distogram_representative_moves_to_CA(self):
        # CB carried it and CB is gone; CA is already the convention for GLY.
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        rep = np.asarray(array.distogram_rep_atom_mask).astype(bool)
        names = np.asarray(array.atom_name).astype(str)
        for token, blank in zip(d["token_array"], r.design_mask):
            if blank:
                flagged = [names[i] for i in token.atom_indices if rep[i]]
                self.assertEqual(flagged, ["CA"], f"token flagged {flagged}")

    def test_full_fold_changes_nothing(self):
        before = one_fab()
        n_atoms, n_tokens = len(before["atom_array"]), len(before["token_array"])
        r = blank_sample(before, rng(), ONLY_FOLD)
        self.assertEqual(r.blanked_residues, 0)
        self.assertEqual(len(before["atom_array"]), n_atoms)
        self.assertEqual(len(before["token_array"]), n_tokens)
        self.assertFalse(r.design_mask.any())


class TestTokenRebasing(unittest.TestCase):
    def test_atom_indices_stay_consistent_with_the_trimmed_array(self):
        d = one_fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array, tokens = d["atom_array"], d["token_array"]
        seen = []
        for token in tokens:
            self.assertEqual(len(token.atom_indices), len(token.atom_names))
            for index, name in zip(token.atom_indices, token.atom_names):
                self.assertEqual(str(array.atom_name[index]), name)
            seen.extend(token.atom_indices)
        self.assertEqual(sorted(seen), list(range(len(array))))

    def test_centre_atom_is_still_CA(self):
        d = one_fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0, mask_full_prob=1.0)
        array = d["atom_array"]
        for token in d["token_array"]:
            self.assertEqual(str(array.atom_name[token.centre_atom_index]), "CA")


class TestDroppingOtherFabs(unittest.TestCase):
    def _two_fabs(self):
        return make_system(
            [("B", 26, "TRP", 1), ("D", 26, "TYR", 4),
             ("C", 26, "SER", 1), ("E", 26, "ALA", 4),
             ("A", 5, "SER", 0)],
            [{"antibody": ["B", "D"], "antigen": ["A"]},
             {"antibody": ["C", "E"], "antigen": ["A"]}])

    def test_the_other_fabs_chains_are_removed(self):
        d = self._two_fabs()
        r = blank_sample(d, rng(), ONLY_DESIGN, instance=0)
        kept = set(np.asarray(d["atom_array"].label_asym_id).astype(str))
        self.assertEqual(r.dropped_chains, ("C", "E"))
        self.assertFalse({"C", "E"} & kept)
        self.assertTrue({"B", "D"} <= kept)

    def test_the_shared_antigen_survives(self):
        # Several Fabs routinely bind one antigen chain; it belongs to all.
        d = self._two_fabs()
        blank_sample(d, rng(), ONLY_DESIGN, instance=1)
        self.assertIn("A", set(np.asarray(d["atom_array"].label_asym_id).astype(str)))

    def test_a_single_fab_structure_drops_nothing(self):
        d = one_fab()
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertEqual(r.dropped_chains, ())


class TestNoAntibody(unittest.TestCase):
    def test_a_structure_with_no_instances_is_left_alone(self):
        d = make_system([("A", 1, "SER", 0), ("A", 2, "ALA", 0)], [])
        n = len(d["atom_array"])
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertEqual(r.mode, "full_fold")
        self.assertEqual(r.blanked_residues, 0)
        self.assertEqual(len(d["atom_array"]), n)
        self.assertFalse(r.design_mask.any())


class TestDeterminism(unittest.TestCase):
    def test_the_same_seed_reproduces_the_same_task(self):
        a = blank_sample(one_fab(), rng(7), ONLY_DESIGN)
        b = blank_sample(one_fab(), rng(7), ONLY_DESIGN)
        self.assertEqual((a.mode, a.instance, a.window), (b.mode, b.instance, b.window))
        np.testing.assert_array_equal(a.design_mask, b.design_mask)

    def test_different_seeds_give_different_windows(self):
        windows = {blank_sample(one_fab(), rng(s), ONLY_DESIGN).window
                   for s in range(40)}
        self.assertGreater(len(windows), 1)


class TestPartialMasking(unittest.TestCase):
    """How MUCH of the chosen loop is blanked, at constant loop length.

    A CDR of length 15 may be asked for 4 residues or for all 15. The loop
    itself is never shortened -- an unmasked CDR residue keeps its name, its
    side chain and its coordinates, and is simply context.
    """

    def _long_cdr(self, length=15):
        return make_system(
            [("H", 26 + i, "TRP" if i % 2 else "SER", 1) for i in range(length)]
            + [("H", 10, "TYR", 0), ("A", 5, "ALA", 0)],
            [{"antibody": ["H"], "antigen": ["A"]}])

    def _window_tokens(self, d):
        array = d["atom_array"]
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION))
        return [t for t in d["token_array"] if groups[t.centre_atom_index] > 0]

    def test_full_prob_one_blanks_the_whole_window(self):
        d = self._long_cdr()
        r = blank_sample(d, rng(3), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0)
        self.assertEqual(r.blanked_of_window, (15, 15))
        self.assertEqual(int(r.design_mask.sum()), 15)

    def test_full_prob_zero_blanks_only_part_of_it(self):
        counts = {blank_sample(self._long_cdr(), rng(s), ONLY_DESIGN,
                               loop_design_rate=1.0, mask_full_prob=0.0,
                               mask_ratio_min=0.15).blanked_of_window[0]
                  for s in range(60)}
        self.assertGreater(len(counts), 3, f"no variety: {sorted(counts)}")
        self.assertLessEqual(max(counts), 15)
        self.assertGreaterEqual(min(counts), 3)   # ceil(0.15 * 15)

    def test_the_cdr_keeps_its_length_whatever_is_masked(self):
        # The point of the whole exercise: masking 4 of 15 must leave 15
        # residues standing, not 4 plus a gap.
        for seed in range(12):
            d = self._long_cdr()
            r = blank_sample(d, rng(seed), ONLY_DESIGN, loop_design_rate=1.0,
                             mask_full_prob=0.0)
            self.assertEqual(len(self._window_tokens(d)), 15,
                             f"seed {seed} changed the loop length")
            self.assertLess(r.blanked_of_window[0], 16)

    def test_unmasked_cdr_residues_keep_their_identity_and_side_chains(self):
        d = self._long_cdr()
        r = blank_sample(d, rng(1), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=0.0)
        array = d["atom_array"]
        names = np.asarray(array.get_annotation("cano_seq_resname")).astype(str)
        in_window = [t for t in self._window_tokens(d)
                     if names[t.centre_atom_index] != BLANK_RESNAME]
        self.assertGreater(len(in_window), 0, "nothing was left unmasked")
        for token in in_window:
            self.assertIn(names[token.centre_atom_index], {"TRP", "SER"})
            self.assertGreater(len(token.atom_indices), len(BACKBONE_ATOMS),
                               "an unmasked residue lost its side chain")
        # ... and none of them is in the design mask.
        masked = {t.centre_atom_index
                  for t, m in zip(d["token_array"], r.design_mask) if m}
        self.assertFalse(masked & {t.centre_atom_index for t in in_window})
        self.assertEqual(len(in_window) + len(masked), 15)

    def test_unmasked_cdr_residues_are_not_graded(self):
        # They are context, not blanks. A -100 here is what keeps the loss
        # from rewarding the model for echoing what it was shown.
        d = self._long_cdr()
        r = blank_sample(d, rng(1), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=0.0)
        self.assertTrue((r.restype_clone[~r.design_mask] == IGNORE_INDEX).all())
        self.assertEqual(int(r.design_mask.sum()), r.blanked_of_window[0])

    def test_masked_residues_still_have_exactly_the_backbone(self):
        # The atom-count invariant must survive partial masking too.
        for seed in range(8):
            d = self._long_cdr()
            r = blank_sample(d, rng(seed), ONLY_DESIGN, loop_design_rate=1.0,
                             mask_full_prob=0.0)
            sizes = {len(t.atom_indices)
                     for t, m in zip(d["token_array"], r.design_mask) if m}
            self.assertEqual(sizes, {len(BACKBONE_ATOMS)}, f"seed {seed}")

    def test_the_same_seed_masks_the_same_residues(self):
        a = blank_sample(self._long_cdr(), rng(5), ONLY_DESIGN, mask_full_prob=0.0)
        b = blank_sample(self._long_cdr(), rng(5), ONLY_DESIGN, mask_full_prob=0.0)
        np.testing.assert_array_equal(a.design_mask, b.design_mask)


class TestContextChains(unittest.TestCase):
    """Only the design system survives: this Fab, its antigen, its context.

    Context is computed from geometry at load time (not read off the
    record), so these place their chains explicitly.
    """

    def _system(self, g_at=5.0, z_at=60.0):
        return make_system(
            [("H", 26, "TRP", 1), ("A", 5, "SER", 0),
             ("G", 1, "ALA", 0),          # near the site
             ("Z", 1, "ALA", 0)],         # ballast, far away
            [{"antibody": ["H"], "antigen": ["A"]}],
            chain_x={"H": 0.0, "A": 3.0, "G": g_at, "Z": z_at})

    def _chains(self, d):
        return set(np.asarray(d["atom_array"].label_asym_id).astype(str).tolist())

    def test_a_nearby_chain_is_kept(self):
        d = self._system()
        r = blank_sample(d, rng(), ONLY_DESIGN)
        self.assertIn("G", self._chains(d))
        self.assertEqual(r.dropped_chains, ("Z",))

    def test_a_distant_chain_is_dropped(self):
        d = self._system()
        blank_sample(d, rng(), ONLY_DESIGN)
        self.assertNotIn("Z", self._chains(d))

    def test_the_cutoff_is_honoured(self):
        # The knob is a runtime parameter now, so this is a config question
        # rather than a dataset rebuild.
        d = self._system(g_at=60.0)
        blank_sample(d, rng(), ONLY_DESIGN, context_cutoff=200.0)
        self.assertIn("G", self._chains(d))

    def test_the_instances_own_chains_always_survive(self):
        # INVARIANT 2. If the antibody chain went, the drawn window would
        # silently differ from the window the schedule chose.
        d = self._system()
        blank_sample(d, rng(), ONLY_DESIGN)
        self.assertTrue({"H", "A"} <= self._chains(d))

    def test_a_preferred_chain_is_never_dropped(self):
        # A failed crop costs the whole sample, so the row's chains win.
        d = self._system()
        r = blank_sample(d, rng(), ONLY_DESIGN, prefer_chains=("Z",))
        self.assertIn("Z", self._chains(d))
        self.assertNotIn("Z", r.dropped_chains)

    def test_pruning_applies_in_every_mode(self):
        # INVARIANT 3. Chain composition is a property of the system; the
        # schedule decides what is ERASED within it.
        for schedule in (ONLY_FOLD, ONLY_DESIGN):
            d = self._system()
            blank_sample(d, rng(), schedule)
            self.assertNotIn("Z", self._chains(d))


class TestFvTrim(unittest.TestCase):
    """Cropping the antibody to its variable region.

    The constant domain carries no design signal and is about half a Fab.
    Dropping it hands that budget to the antigen -- measured on design_demo,
    102 residues per sample, and the antigen's share of a 384-token crop
    went from a median of 67 tokens to 142.
    """

    #: what the dataset loads once from the numbering table
    SPANS = {"SEQH": (1, 120)}
    SEQS = {"1": "SEQH", "2": "SEQA"}

    def _fab(self):
        residues = ([("H", s, "TRP", 1 if s < 30 else 0) for s in (26, 27, 28)]
                    + [("H", s, "TYR", 0) for s in (150, 151)]      # constant
                    + [("A", 5, "SER", 0)])
        d = make_system(residues, [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0},
                        entities={"H": "1", "A": "2"})
        d["sequences"] = dict(self.SEQS)
        return d

    def _seq_ids(self, d, chain="H"):
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        sid = np.asarray(array.label_seq_id).astype(str)
        return sorted({int(x) for x in sid[ch == chain]})

    def test_residues_outside_the_fv_are_dropped(self):
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d), [26, 27, 28])
        self.assertEqual(r.trimmed_residues, 2)

    def test_the_antigen_is_never_trimmed(self):
        d = self._fab()
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d, "A"), [5])

    def test_without_a_numbering_table_the_antibody_is_left_whole(self):
        # No table configured, or a sequence it does not know. A wasteful
        # crop beats a silently truncated antibody, so nothing is guessed.
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                         fv_spans=None, sequences=d["sequences"])
        self.assertEqual(self._seq_ids(d), [26, 27, 28, 150, 151])
        self.assertEqual(r.trimmed_residues, 0)

    def test_the_masks_the_cropper_needs_are_emitted(self):
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        # keep = the whole surviving antibody; centre = its CDRs only
        self.assertIsNotNone(r.keep_mask)
        self.assertIsNotNone(r.centre_mask)
        self.assertTrue((r.centre_mask <= r.keep_mask).all(),
                        "a centre token must also be kept")
        self.assertGreaterEqual(int(r.keep_mask.sum()), int(r.centre_mask.sum()))

    def test_the_blanked_loops_are_inside_the_kept_set(self):
        # Otherwise banking the keep set would not protect them.
        d = self._fab()
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     fv_spans=self.SPANS, sequences=d["sequences"])
        self.assertTrue((r.design_mask <= r.keep_mask).all())


class TestReferenceConformerLeak(unittest.TestCase):
    """`ref_pos` must not still name the residue we just erased.

    Measured on the demo set before this was fixed: the N-O distance in
    `ref_pos` had ZERO within-type variance and 19 distinct values across
    residue types, spanning 1.31 A -- a single scalar recovering the hidden
    answer exactly, and invariant to the featuriser's random rigid
    transform because rotations preserve distances. Hiding the atom count
    and the residue name while leaving this in place achieves nothing.
    """

    def _blanked_reference(self, resname):
        d = make_system(
            [("H", 26, resname, 1), ("A", 5, "SER", 0)],
            [{"antibody": ["H"], "antigen": ["A"]}],
            chain_x={"H": 0.0, "A": 3.0})
        r = blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0)
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        self.assertTrue(r.design_mask.any(), "nothing was blanked")
        return np.asarray(array.ref_pos)[ch == "H"]

    def test_two_different_residues_blank_to_the_same_reference(self):
        trp = self._blanked_reference("TRP")
        gly = self._blanked_reference("GLY")
        self.assertEqual(trp.shape, gly.shape)
        np.testing.assert_allclose(trp, gly, atol=1e-6,
                                   err_msg="ref_pos still distinguishes the "
                                           "residue that was erased")

    def test_the_substituted_geometry_is_UNK_s_own(self):
        from mol.design.blank import _unk_reference

        d = make_system([("H", 26, "TRP", 1), ("A", 5, "SER", 0)],
                        [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0})
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0)
        array = d["atom_array"]
        names = np.asarray(array.atom_name).astype(str)
        ref = np.asarray(array.ref_pos)
        ch = np.asarray(array.label_asym_id).astype(str)
        for atom_name, xyz in _unk_reference().items():
            pick = (ch == "H") & (names == atom_name)
            if pick.any():
                np.testing.assert_allclose(ref[pick][0], xyz, atol=1e-6)

    def test_an_unblanked_residue_keeps_its_own_reference(self):
        # Only the erased ones are rewritten; context must be untouched.
        d = make_system([("H", 26, "TRP", 1), ("A", 5, "SER", 0)],
                        [{"antibody": ["H"], "antigen": ["A"]}],
                        chain_x={"H": 0.0, "A": 3.0})
        before = np.asarray(d["atom_array"].ref_pos).copy()
        ch_before = np.asarray(d["atom_array"].label_asym_id).astype(str)
        antigen = before[ch_before == "A"]
        blank_sample(d, rng(), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0)
        array = d["atom_array"]
        ch = np.asarray(array.label_asym_id).astype(str)
        np.testing.assert_allclose(np.asarray(array.ref_pos)[ch == "A"], antigen)


# Real heavy-atom counts, so a residue actually matches its codeword. The
# names past the backbone do not matter to the codebook -- only how many
# there are and that they sit away from the backbone -- so they are
# generic. The default SIDE above is deliberately NOT a real residue.
CODEBOOK_SIDE = {
    name: [f"S{i}" for i in range(codebook.n_real(name) - 4)]
    for name in codebook.CODEWORD
}


def codebook_fab(side=None):
    """One Fab whose designable residues have real heavy-atom counts."""
    system = make_system(
        [("H", 26, "TRP", 1), ("H", 27, "GLY", 1), ("H", 28, "TYR", 1),
         ("H", 50, "SER", 2), ("H", 99, "ALA", 3),
         ("H", 10, "TYR", 0),
         ("A", 5, "SER", 0), ("A", 6, "ALA", 0)],
        [{"antibody": ["H"], "antigen": ["A"]}],
        side=side or CODEBOOK_SIDE)
    # Geometry matters here in a way it does not for the sequence path,
    # because the decoder reads it. Two requirements, and the fixture is
    # wrong without either: the four backbone atoms must be DISTINCT, or a
    # slot parked on O is equidistant from N and `argmin` calls it N; and
    # side-chain atoms must be further than DECODE_THRESHOLD from all four,
    # or a real atom is miscounted as parked.
    array = system["atom_array"]
    coord = np.asarray(array.coord).copy()
    names = np.asarray(array.atom_name).astype(str)
    for slot, atom in enumerate(BACKBONE_ATOMS):
        coord[names == atom, 2] = 1.5 * slot
    side_atom = ~np.isin(names, BACKBONE_ATOMS)
    coord[side_atom, 1] = 5.0 + np.arange(int(side_atom.sum()))
    array.coord = coord
    return system


class TestCodebookIdentity(unittest.TestCase):
    """`identity="codebook"` must change the data path, not just the flag.

    Checked end to end on real prepared bioassemblies too (727/727 designed
    residues round-tripped); these pin the same properties cheaply.
    """

    def _design(self, **kwargs):
        system = codebook_fab()
        result = blank_sample(system, rng(0), ONLY_DESIGN,
                              loop_design_rate=1.0, mask_full_prob=1.0,
                              identity="codebook", **kwargs)
        return system, result

    def _designed_tokens(self, system):
        mask = np.asarray(
            system["atom_array"].get_annotation("design_mask")).astype(bool)
        return [t for t in system["token_array"] if mask[t.atom_indices[0]]]

    def test_every_designed_residue_has_exactly_the_slot_count(self):
        system, _ = self._design()
        tokens = self._designed_tokens(system)
        self.assertTrue(tokens, "nothing was designed")
        for token in tokens:
            self.assertEqual(len(token.atom_indices), codebook.N_SLOTS)

    def test_the_slots_are_named_by_POSITION_not_by_atom(self):
        system, _ = self._design()
        names = np.asarray(system["atom_array"].atom_name).astype(str)
        for token in self._designed_tokens(system):
            self.assertEqual(list(names[token.atom_indices]),
                             list(codebook.slot_names()))

    def test_the_input_restype_is_UNK_so_the_name_leaks_nothing(self):
        system, _ = self._design()
        resname = np.asarray(
            system["atom_array"].cano_seq_resname).astype(str)
        for token in self._designed_tokens(system):
            self.assertEqual(set(resname[token.atom_indices]), {BLANK_RESNAME})

    def test_the_coordinates_decode_back_to_the_native_residue(self):
        """The whole point: identity survives in the TARGET geometry."""
        system, _ = self._design()
        array = system["atom_array"]
        clone = np.asarray(array.get_annotation("restype_clone"))
        inverse = {v: k for k, v in STD_RESIDUES.items()}
        decoded = 0
        for token in self._designed_tokens(system):
            coords = np.asarray(array.coord)[token.atom_indices][None]
            self.assertEqual(
                codebook.decode_residue(coords)[0],
                inverse[int(clone[token.centre_atom_index])])
            decoded += 1
        self.assertEqual(decoded, len(self._designed_tokens(system)))

    def test_the_side_chain_SURVIVES_unlike_the_sequence_path(self):
        """The failure that killed `rilango/sft_bk`, pinned as a test."""
        system, _ = self._design()
        array = system["atom_array"]
        clone = np.asarray(array.get_annotation("restype_clone"))
        inverse = {v: k for k, v in STD_RESIDUES.items()}
        for token in self._designed_tokens(system):
            native = inverse[int(clone[token.centre_atom_index])]
            coords = np.asarray(array.coord)[token.atom_indices][None]
            parked = int(codebook.decode_counts(coords).sum())
            # Slots NOT parked on the backbone are the real side chain.
            self.assertEqual(codebook.N_SLOTS - parked,
                             codebook.n_real(native),
                             f"{native} lost side-chain atoms")
        # and the sequence path still trims to the backbone
        plain = make_system(
            [("H", 26, "TRP", 1), ("A", 5, "SER", 0)],
            [{"antibody": ["H"], "antigen": ["A"]}], side=CODEBOOK_SIDE)
        blank_sample(plain, rng(0), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0, identity="sequence")
        trimmed = np.asarray(plain["atom_array"].atom_name).astype(str)
        design = np.asarray(
            plain["atom_array"].get_annotation("design_mask")).astype(bool)
        self.assertEqual(set(trimmed[design]), set(BACKBONE_ATOMS))

    def test_every_annotation_is_as_long_as_the_gathered_array(self):
        """The gather DUPLICATES rows, so `keep` no longer sizes the output.

        Found end to end: the epitope marks were still indexed with `keep`
        and biotite raised on the length mismatch. A per-atom annotation
        written against the wrong length is the class of bug this pins.
        """
        system, _ = self._design(specify_binding_sites=True)
        array = system["atom_array"]
        for name in array.get_annotation_categories():
            self.assertEqual(len(array.get_annotation(name)), array.array_length(),
                             f"{name} is not one value per atom")

    def test_the_default_reference_arm_zeroes_every_designed_slot(self):
        """boltzgen's rule, and the default: `masker.py:222-255` zeroes
        `ref_pos` for every designed atom, backbone included, because the
        backbone conformer differs between residue types too."""
        system, _ = self._design()
        ref = np.asarray(system["atom_array"].ref_pos)
        for token in self._designed_tokens(system):
            np.testing.assert_array_equal(
                ref[token.atom_indices],
                np.zeros((codebook.N_SLOTS, 3), dtype=ref.dtype))

    def test_the_unk_arm_keeps_the_backbone_and_zeroes_the_surplus(self):
        from mol.design.blank import _unk_reference

        unk = _unk_reference()
        system, _ = self._design(codebook_reference="unk")
        ref = np.asarray(system["atom_array"].ref_pos)
        for token in self._designed_tokens(system):
            rows = ref[token.atom_indices]
            for index, name in enumerate(codebook.BACKBONE_4):
                np.testing.assert_allclose(rows[index], unk[name], atol=1e-6)
            np.testing.assert_array_equal(
                rows[4:], np.zeros((codebook.N_SLOTS - 4, 3), dtype=ref.dtype))

    def test_the_reference_cannot_tell_a_TRP_from_a_GLY(self):
        """The leak this whole step exists to close, on the codebook path.

        A GLY has ten parked slots and a TRP none, so any `ref_pos` that
        varies by slot would encode `n_real` -- and `n_real` is one
        subtraction away from the identity. Both arms must be flat against
        it, so both are asserted.
        """
        def reference(res_name, **kwargs):
            system = make_system(
                [("H", 26, res_name, 1), ("A", 5, "SER", 0)],
                [{"antibody": ["H"], "antigen": ["A"]}], side=CODEBOOK_SIDE)
            blank_sample(system, rng(0), ONLY_DESIGN, loop_design_rate=1.0,
                         mask_full_prob=1.0, identity="codebook", **kwargs)
            array = system["atom_array"]
            mask = np.asarray(
                array.get_annotation("design_mask")).astype(bool)
            self.assertTrue(mask.any(), f"{res_name}: nothing was designed")
            return np.asarray(array.ref_pos)[mask]

        for kwargs in ({}, {"codebook_reference": "unk"}):
            np.testing.assert_allclose(
                reference("TRP", **kwargs), reference("GLY", **kwargs),
                atol=1e-6,
                err_msg=f"{kwargs or 'zero arm'}: ref_pos still encodes "
                        f"the real atom count")

    def test_the_sequence_path_is_untouched_by_any_of_this(self):
        plain = codebook_fab()
        other = codebook_fab()
        blank_sample(plain, rng(3), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0, identity="sequence")
        blank_sample(other, rng(3), ONLY_DESIGN, loop_design_rate=1.0,
                     mask_full_prob=1.0)
        np.testing.assert_array_equal(
            np.asarray(plain["atom_array"].atom_name),
            np.asarray(other["atom_array"].atom_name))

class _CountingRng:
    """Wraps an RNG and counts how many draws came out of it.

    The replay guarantee is about the NUMBER and ORDER of draws, not just
    the result: an extra draw anywhere shifts every seeded decision after
    it, so a run started before `task_mode` existed would stop reproducing.
    """

    def __init__(self, inner):
        self._inner, self.draws = inner, 0

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def counted(*a, **kw):
            self.draws += 1
            return attr(*a, **kw)

        return counted


def long_chain(n=60, chain="B"):
    """One protein chain with no antibody annotation, long enough to span."""
    return make_system(
        [(chain, i, "SER", 0) for i in range(1, n + 1)], [])


class TestGenerateMode(unittest.TestCase):
    """`task_mode="generate"` lets a full_fold sample design a random span.

    The point is supervision from structures that have no CDR table at all
    -- under `abselector` those can only ever fold, so a prior-preservation
    set contributes nothing to the design objective.
    """

    def test_abselector_is_the_default(self):
        import inspect
        self.assertEqual(
            inspect.signature(blank_sample).parameters["task_mode"].default,
            "abselector")

    def test_an_unknown_mode_raises_rather_than_falling_back(self):
        with self.assertRaises(ValueError) as caught:
            blank_sample(one_fab(), rng(), ONLY_FOLD, task_mode="generative")
        self.assertIn("task_mode", str(caught.exception))

    # --- the guarantee that old runs still replay ---------------------------

    def test_abselector_leaves_full_fold_untouched(self):
        d = one_fab()
        n = len(d["atom_array"])
        r = blank_sample(d, rng(0), ONLY_FOLD, task_mode="abselector")
        self.assertEqual(r.blanked_residues, 0)
        self.assertEqual(len(d["atom_array"]), n)

    def test_abselector_draws_nothing_on_a_structure_with_no_antibody(self):
        """The early return must stay free. Anything drawn here would shift
        every later decision for every non-antibody sample in the set."""
        counter = _CountingRng(rng(0))
        blank_sample(long_chain(), counter, ONLY_FOLD, task_mode="abselector")
        self.assertEqual(counter.draws, 0)

    def test_generate_does_not_disturb_loop_design(self):
        """Same seed, same erasure. The two modes differ on full_fold only,
        so a `generate` run must stay comparable to an `abselector` one on
        the task they share."""
        for seed in range(12):
            a = blank_sample(one_fab(), rng(seed), ONLY_DESIGN,
                             task_mode="abselector")
            g = blank_sample(one_fab(), rng(seed), ONLY_DESIGN,
                             task_mode="generate", full_fold_design_rate=1.0)
            self.assertEqual((a.mode, a.window), (g.mode, g.window), seed)
            np.testing.assert_array_equal(a.design_mask, g.design_mask)

    def test_generate_does_not_disturb_loop_fold(self):
        """Only full_fold gained a design path; loop_fold is unchanged."""
        schedule = TaskSchedule({"loop_fold": 1.0})
        g = blank_sample(one_fab(), rng(0), schedule, task_mode="generate",
                         full_fold_design_rate=1.0)
        self.assertEqual(g.blanked_residues, 0)
        self.assertFalse(g.design_mask.any())

    # --- what generate actually adds ----------------------------------------

    def test_generate_designs_a_full_fold_sample(self):
        # `fab_with_framework`, not `one_fab`: see that helper.
        d = fab_with_framework()
        r = blank_sample(d, rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, full_fold_span_min=2,
                         full_fold_span_max=4, mask_full_prob=1.0)
        self.assertEqual(r.mode, "full_fold")
        self.assertGreater(r.blanked_residues, 0)
        self.assertTrue(r.design_mask.any())

    def test_generate_designs_a_structure_with_no_antibody(self):
        """The case `abselector` cannot reach at all."""
        r = blank_sample(long_chain(), rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0)
        self.assertEqual(r.mode, "full_fold")
        self.assertEqual(r.instance, -1)
        self.assertGreater(r.blanked_residues, 0)

    # --- the crop masks: the task decides them, not the data ----------------
    #
    # These USED to assert that `generate` banks nothing and centres on
    # nothing, which is what xid 439 trained on: `design_mask` alone as the
    # task mask, and no centre, so the cropper grew the crop wherever it
    # liked -- around the paratope on antibody data, and from an arbitrary
    # seed elsewhere. The span survived every time and arrived with no
    # neighbours, which the codebook cannot decode at any training budget.

    def test_a_generate_span_banks_its_own_neighbours(self):
        r = blank_sample(long_chain(), rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0)
        self.assertTrue(r.design_mask.any())
        self.assertIsNotNone(r.keep_mask)
        # the span itself, and strictly more than the span
        self.assertTrue((r.keep_mask | r.design_mask == r.keep_mask).all())
        self.assertGreater(int(r.keep_mask.sum()), int(r.design_mask.sum()))

    def test_the_crop_is_centred_on_the_design_and_nothing_else(self):
        """`centre_token_mask` is where the crop GROWS FROM. Anything other
        than the designed region puts the context somewhere the task is
        not."""
        r = blank_sample(long_chain(), rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0)
        np.testing.assert_array_equal(r.centre_mask, r.design_mask)

    def test_the_margin_is_bounded_by_the_constant(self):
        """One token per residue here, so the mask counts residues
        directly: the bank cannot quietly grow to swallow a whole chain."""
        from mol.design.blank import SPAN_CONTEXT_MARGIN

        r = blank_sample(long_chain(n=400), rng(0), ONLY_FOLD,
                         task_mode="generate", full_fold_design_rate=1.0,
                         full_fold_span_min=5, full_fold_span_max=5,
                         mask_full_prob=1.0)
        self.assertEqual(int(r.design_mask.sum()), 5)
        self.assertLessEqual(int(r.keep_mask.sum()), 5 + 2 * SPAN_CONTEXT_MARGIN)
        self.assertGreater(int(r.keep_mask.sum()), 5)

    def test_a_folding_sample_banks_nothing(self):
        """A sample that designs nothing must crop exactly as the same
        structure would in a fold-only run, or the two are not comparable."""
        r = blank_sample(long_chain(), rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=0.0)
        self.assertFalse(r.design_mask.any())
        self.assertIsNone(r.keep_mask)
        self.assertIsNone(r.centre_mask)

    def test_generate_outranks_the_antibody_path_on_antibody_data(self):
        """The discriminating case the `elif` creates, and the one that
        cost xid 439: an ANTIBODY structure under `generate`. The old code
        banked the Fv and centred on the CDRs because the data had them;
        the span was designed elsewhere and arrived alone.

        `TestFvCropMasks` above covers the antibody path itself, which this
        branch must leave reachable and unchanged under `abselector`.
        """
        r = blank_sample(fab_with_framework(), rng(0), ONLY_FOLD,
                         task_mode="generate",
                         full_fold_design_rate=1.0, full_fold_span_min=2,
                         full_fold_span_max=3, mask_full_prob=1.0)
        self.assertEqual(r.mode, "full_fold")
        self.assertTrue(r.design_mask.any())
        # centred on the span, NOT on the CDR groups
        np.testing.assert_array_equal(r.centre_mask, r.design_mask)
        self.assertTrue((r.design_mask <= r.keep_mask).all())

    # --- the rate -----------------------------------------------------------

    def test_rate_zero_never_designs(self):
        for seed in range(25):
            r = blank_sample(long_chain(), rng(seed), ONLY_FOLD,
                             task_mode="generate", full_fold_design_rate=0.0)
            self.assertEqual(r.blanked_residues, 0)

    def test_rate_one_always_designs(self):
        for seed in range(25):
            r = blank_sample(long_chain(), rng(seed), ONLY_FOLD,
                             task_mode="generate", full_fold_design_rate=1.0,
                             mask_full_prob=1.0)
            self.assertGreater(r.blanked_residues, 0)

    def test_an_intermediate_rate_lands_near_its_target(self):
        """The knob that keeps full_fold a prior-erosion guard. If it did
        not bite, nothing in the schedule would be plain folding."""
        hits = sum(blank_sample(long_chain(), rng(seed), ONLY_FOLD,
                                task_mode="generate",
                                full_fold_design_rate=0.3).blanked_residues > 0
                   for seed in range(300))
        self.assertGreater(hits / 300, 0.2)
        self.assertLess(hits / 300, 0.4)

    # --- the span -----------------------------------------------------------

    def test_the_span_honours_its_bounds(self):
        for lo, hi in ((3, 5), (10, 10), (20, 40)):
            sizes = []
            for seed in range(20):
                r = blank_sample(long_chain(), rng(seed), ONLY_FOLD,
                                 task_mode="generate",
                         shape_specs={"single": 1.0, "interface": 0.0,
                                      "chain": 0.0, "scaffold": 0.0},
                                 full_fold_design_rate=1.0,
                                 full_fold_span_min=lo, full_fold_span_max=hi)
                if r.blanked_of_window:
                    sizes.append(r.blanked_of_window[1])
            self.assertTrue(sizes, f"nothing designed for [{lo}, {hi}]")
            self.assertGreaterEqual(min(sizes), lo)
            self.assertLessEqual(max(sizes), hi)

    def test_a_chain_too_short_to_span_designs_nothing(self):
        """Honest refusal rather than a silently shortened span -- a span
        below the configured minimum is not the task that was asked for."""
        r = blank_sample(long_chain(n=4), rng(0), ONLY_FOLD,
                         task_mode="generate", full_fold_design_rate=1.0,
                         full_fold_span_min=20, full_fold_span_max=30)
        self.assertEqual(r.blanked_residues, 0)
        self.assertTrue(any("designable" in n for n in r.notes), r.notes)

    def test_the_span_is_contiguous_and_within_one_chain(self):
        """Every real design task is a contiguous stretch of one chain.
        Scattered positions would train a conditional never queried, and a
        span across a boundary would imply a bond that does not exist."""
        system = make_system(
            [("B", i, "SER", 0) for i in range(1, 31)]
            + [("C", i, "SER", 0) for i in range(1, 31)], [])
        # `single` pinned, because this is `single`'s invariant and not
        # the task's: `multi` draws its regions one at a time and each
        # picks its own chain, so a two-chain multi is correct. Left to
        # the default mix this passed only while the shipped weights
        # happened to send seed 3 to a single-chain shape.
        r = blank_sample(system, rng(3), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0,
                         full_fold_span_min=5, full_fold_span_max=10,
                         shape_specs={"single": 1, "interface": 0, "chain": 0,
                                      "scaffold": 0})
        array = system["atom_array"]
        designed = np.asarray(array.res_name).astype(str) == BLANK_RESNAME
        self.assertTrue(designed.any())
        chains = set(np.asarray(array.chain_id).astype(str)[designed])
        self.assertEqual(len(chains), 1, f"span crossed chains: {chains}")
        seqs = sorted({int(s) for s in
                       np.asarray(array.label_seq_id)[designed]})
        self.assertEqual(seqs, list(range(seqs[0], seqs[0] + len(seqs))),
                         "span is not contiguous")

    # --- the masks stay coherent -------------------------------------------

    def test_restype_clone_is_set_exactly_where_design_mask_is(self):
        """The invariant the whole feature rests on: `design_mask` means
        "blanked AND graded". If a token were marked without being erased,
        the model would be graded for copying an identity it can still see.
        """
        r = blank_sample(long_chain(), rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0)
        graded = r.restype_clone != IGNORE_INDEX
        np.testing.assert_array_equal(graded, r.design_mask)

    def test_a_designed_residue_is_renamed_and_trimmed(self):
        system = long_chain()
        before = len(system["atom_array"])
        r = blank_sample(system, rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0,
                         full_fold_span_min=5, full_fold_span_max=5)
        array = system["atom_array"]
        names = np.asarray(array.res_name).astype(str)
        self.assertEqual(int((names == BLANK_RESNAME).sum()) // len(BACKBONE_ATOMS), 5)
        self.assertLess(len(array), before, "side chains should have gone")
        self.assertEqual(r.blanked_residues, 5)

    def test_the_codebook_layout_survives_a_generate_span(self):
        """`codebook_recovery` returns {} outright unless every designed
        token has exactly N_SLOTS atoms, so a generate-mode span has to
        produce the same 14-slot layout the CDR path does."""
        system = make_system(
            [("B", i, name, 0) for i, name in
             # x6, not x4: 20 residues cannot spare `MIN_OWN_CONTEXT`
             # beside a span, so the old fixture now designs nothing.
             enumerate(["TRP", "GLY", "TYR", "SER", "ALA"] * 6, start=1)],
            [], side=CODEBOOK_SIDE)
        array = system["atom_array"]
        coord = np.asarray(array.coord).copy()
        names = np.asarray(array.atom_name).astype(str)
        for slot, atom in enumerate(BACKBONE_ATOMS):
            coord[names == atom, 2] = 1.5 * slot
        side_atom = ~np.isin(names, BACKBONE_ATOMS)
        coord[side_atom, 1] = 5.0 + np.arange(int(side_atom.sum()))
        array.coord = coord

        r = blank_sample(system, rng(0), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=1.0, mask_full_prob=1.0,
                         full_fold_span_min=5, full_fold_span_max=5,
                         identity="codebook")
        self.assertGreater(r.blanked_residues, 0)
        tokens = system["token_array"]
        designed = [t for t, flag in zip(tokens, r.design_mask) if flag]
        for token in designed:
            self.assertEqual(len(token.atom_indices), codebook.N_SLOTS)

    def test_determinism_holds_in_generate_mode(self):
        a = blank_sample(long_chain(), rng(11), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=0.5)
        b = blank_sample(long_chain(), rng(11), ONLY_FOLD, task_mode="generate",
                         full_fold_design_rate=0.5)
        np.testing.assert_array_equal(a.design_mask, b.design_mask)
        self.assertEqual(a.notes, b.notes)


class TestTheSpanIsWholeResiduesAndTrulyContiguous(unittest.TestCase):
    """Two properties `_design_span` has to hold on real, disordered data.

    RESOLVED IS A PROPERTY OF THE RESIDUE. Testing `is_resolved` per atom
    leaves a partially-resolved residue half-erased, and the codebook then
    reads `is_design` off the residue's first atom but `design_mask` off its
    centre atom. When those disagree `n_design_atoms != n_tokens * N_SLOTS`
    and `codebook_recovery` returns {} -- losing the readout for the whole
    step, not just the bad residue.

    CONTIGUOUS MEANS CONTIGUOUS IN THE STRUCTURE. Dropping residues leaves
    holes in the numbering, and a span taken from the filtered list could
    sit either side of one: two disjoint segments presented as one loop.

    Measured on 200 spans from 40 real protenix bioassemblies, the version
    before this fix produced 22 partially-erased and 5 non-contiguous spans;
    after it, zero of each.
    """

    def _span(self, system, seed, span_min=5, span_max=10):
        from mol.design.task import _design_span

        array = system["atom_array"]
        keep = np.ones(len(array), dtype=bool)
        return _design_span(rng(seed), array, keep, span_min, span_max)

    def _residues(self, system, mask):
        array = system["atom_array"]
        chains = np.asarray(array.chain_id).astype(str)
        seqs = np.asarray(array.label_seq_id).astype(str)
        return sorted({(c, int(s)) for c, s in zip(chains[mask], seqs[mask])})

    def test_a_residue_with_one_unresolved_atom_is_never_designed(self):
        for seed in range(40):
            system = long_chain(n=40)
            array = system["atom_array"]
            seqs = np.asarray(array.label_seq_id).astype(str)
            names = np.asarray(array.atom_name).astype(str)
            resolved = np.ones(len(array), dtype=bool)
            # One atom gone from residue 20 -- the rest of it is perfect.
            resolved[(seqs == "20") & (names == "O")] = False
            array.set_annotation("is_resolved", resolved)

            mask, _ = self._span(system, seed)
            if not mask.any():
                continue
            self.assertNotIn(("B", 20), self._residues(system, mask),
                             "a partially-resolved residue entered the span")

    def test_every_atom_of_a_designed_residue_is_in_the_mask(self):
        """The invariant the codebook actually depends on."""
        for seed in range(40):
            system = long_chain(n=40)
            array = system["atom_array"]
            seqs = np.asarray(array.label_seq_id).astype(str)
            names = np.asarray(array.atom_name).astype(str)
            resolved = np.ones(len(array), dtype=bool)
            resolved[(seqs == "15") & (names == "N")] = False
            resolved[(seqs == "16") & (names == "CB")] = False
            array.set_annotation("is_resolved", resolved)

            mask, _ = self._span(system, seed)
            if not mask.any():
                continue
            chosen = {f"{c}:{s}" for c, s in self._residues(system, mask)}
            chains = np.asarray(array.chain_id).astype(str)
            keys = np.array([f"{c}:{s}" for c, s in zip(chains, seqs)],
                            dtype=object)
            in_residue = np.isin(keys, list(chosen))
            self.assertFalse((in_residue & ~mask).any(),
                             "a designed residue was only partly masked")

    def test_a_span_never_straddles_a_numbering_gap(self):
        # 1..12 then 40..51: two segments, neither reachable from the other.
        system = make_system(
            [("B", i, "SER", 0) for i in list(range(1, 13)) + list(range(40, 52))],
            [])
        for seed in range(60):
            mask, _ = self._span(system, seed, span_min=5, span_max=10)
            if not mask.any():
                continue
            ids = [s for _, s in self._residues(system, mask)]
            self.assertEqual(ids, list(range(ids[0], ids[0] + len(ids))),
                             f"span {ids} crosses the 12->40 gap")

    def test_a_gap_made_by_disorder_also_splits_the_span(self):
        """The two rules compose: an unresolved residue IS a numbering gap
        as far as the span is concerned."""
        for seed in range(60):
            system = make_system(
                [("B", i, "SER", 0) for i in range(1, 31)], [])
            array = system["atom_array"]
            seqs = np.asarray(array.label_seq_id).astype(str)
            resolved = np.ones(len(array), dtype=bool)
            resolved[seqs == "15"] = False
            array.set_annotation("is_resolved", resolved)

            mask, _ = self._span(system, seed, span_min=5, span_max=10)
            if not mask.any():
                continue
            ids = [s for _, s in self._residues(system, mask)]
            self.assertEqual(ids, list(range(ids[0], ids[0] + len(ids))))
            self.assertNotIn(15, ids)

    def test_a_chain_with_no_long_enough_run_yields_nothing(self):
        # Runs of 4 and 4, both below span_min=5.
        system = make_system(
            [("B", i, "SER", 0) for i in [1, 2, 3, 4, 20, 21, 22, 23]], [])
        mask, note = self._span(system, 0, span_min=5, span_max=10)
        self.assertFalse(mask.any())
        self.assertIn("consecutive", note)


def interface_pair(n=40):
    """Chain B of `n` designable residues; chain A touches ONLY B's last one.

    B is laid along x at 10 A per residue, so exactly one residue can be
    within the 5 A contact cutoff of anything. A sits 3 A off the end. That
    makes "the span is at the interface" a statement with one right answer
    instead of a statistical one.
    """
    d = make_system([("B", i, "SER", 0) for i in range(1, n + 1)]
                    + [("A", 1, "SER", 0), ("A", 2, "SER", 0)], [])
    arr = d["atom_array"]
    chains = np.asarray(arr.chain_id).astype(str)
    seq = np.array([int(x) for x in np.asarray(arr.label_seq_id)])
    arr.coord = np.zeros((len(chains), 3), dtype=np.float32)
    on_b = chains == "B"
    arr.coord[on_b, 0] = seq[on_b] * 10.0
    arr.coord[~on_b, 0] = float(n) * 10.0
    arr.coord[~on_b, 1] = 3.0
    return d


def _span_seq_ids(result, d):
    """The seq_ids the span covers. `design_mask` is TOKEN-level, so it has
    to be read through the tokens' centre atoms, not against the atoms."""
    centres = [t.centre_atom_index for t in d["token_array"]]
    seq = np.asarray(d["atom_array"].label_seq_id).astype(str)[centres]
    return {int(x) for x in seq[result.design_mask] if x.isdigit()}


# `mask_full_prob=1.0` so `design_mask` IS the span. At the default 0.5 the
# blanker erases only part of the region half the time, and a test asking
# where the span went would be reading the partial-masking draw instead.
GEN = dict(task_mode="generate", full_fold_design_rate=1.0,
           full_fold_span_min=3, full_fold_span_max=6, mask_full_prob=1.0,
           # These tests are about WHERE a single span lands, so the
           # shape is pinned. With the default 30/30/40 mix most samples
           # would be a whole chain or several spans and the interface
           # bias would have nothing single-span to bias.
           shape_specs={"single": 1.0, "interface": 0.0, "chain": 0.0,
                        "scaffold": 0.0})


class TestTheInterfaceBias(unittest.TestCase):
    """`interface_bias` is the probability the span must touch another chain.

    It exists because an unbiased span is near-uniform over POSITIONS, which
    on antibody-antigen data put only 11 of 30 designed regions within 5 A
    of a partner chain. A run aimed at interface-conditioned refolding was
    mostly rebuilding ordinary surface loops.
    """

    def test_at_one_the_span_always_reaches_the_contact(self):
        for seed in range(25):
            d = interface_pair()
            r = blank_sample(d, rng(seed), ONLY_FOLD, interface_bias=1.0, **GEN)
            self.assertIn(40, _span_seq_ids(r, d),
                          f"seed {seed} designed away from the only contact")

    def test_at_zero_the_span_is_free_to_go_anywhere(self):
        reached = 0
        for seed in range(25):
            d = interface_pair()
            r = blank_sample(d, rng(seed), ONLY_FOLD, interface_bias=0.0, **GEN)
            reached += 40 in _span_seq_ids(r, d)
        # 6 of 40 start positions touch residue 40, so a handful is expected
        # and 25 of 25 would mean the knob is stuck on.
        self.assertLess(reached, 20, "unbiased selection looks biased")

    def test_the_note_says_which_happened(self):
        d = interface_pair()
        self.assertIn("at an interface", " ".join(
            blank_sample(d, rng(0), ONLY_FOLD, interface_bias=1.0,
                         **GEN).notes))
        self.assertNotIn("at an interface", " ".join(
            blank_sample(interface_pair(), rng(0), ONLY_FOLD,
                         interface_bias=0.0, **GEN).notes))

    def test_a_monomer_still_designs(self):
        """Much of a general-PDB corpus has no partner chain at all. The
        bias must fall back to the free draw, not refuse to design."""
        for seed in range(10):
            r = blank_sample(long_chain(), rng(seed), ONLY_FOLD,
                             interface_bias=1.0, **GEN)
            self.assertTrue(r.design_mask.any(), f"seed {seed} designed nothing")
            self.assertNotIn("at an interface", " ".join(r.notes))

    def test_the_bias_costs_exactly_one_draw(self):
        """The replay guarantee: an extra draw shifts every seeded decision
        after it. One draw, taken whenever the knob is on -- and NOT taken
        when it is off, so an existing run still reproduces."""
        def draws(bias):
            counter = _CountingRng(rng(3))
            blank_sample(interface_pair(), counter, ONLY_FOLD,
                         interface_bias=bias, **GEN)
            return counter.draws
        self.assertEqual(draws(1.0), draws(0.0) + 1)
        self.assertEqual(draws(0.5), draws(0.0) + 1)

    def test_with_the_knob_off_geometry_does_not_matter(self):
        """Proof the bias is inert at 0: moving the partner chain -- the
        only thing `_interface_residues` reads -- changes nothing."""
        near = interface_pair()
        far = interface_pair()
        chains = np.asarray(far["atom_array"].chain_id).astype(str)
        far["atom_array"].coord[chains == "A", 1] = 500.0
        a = blank_sample(near, rng(5), ONLY_FOLD, interface_bias=0.0, **GEN)
        b = blank_sample(far, rng(5), ONLY_FOLD, interface_bias=0.0, **GEN)
        np.testing.assert_array_equal(a.design_mask, b.design_mask)

    def test_a_chain_the_blanker_dropped_is_not_a_partner(self):
        """By the time the span is drawn the blanker has already dropped the
        chains outside the design system. Marking a residue against one of
        those would put the span at an interface the model never sees."""
        from mol.design.task import _interface_residues
        d = interface_pair()
        arr = d["atom_array"]
        chains = np.asarray(arr.chain_id).astype(str)
        seq = np.asarray(arr.label_seq_id).astype(str)
        keys = np.array([f"{c}:{s_}" for c, s_ in zip(chains, seq)], dtype=object)
        pool = chains == "B"
        everything = np.ones(len(chains), dtype=bool)
        self.assertEqual(_interface_residues(arr, pool, everything, keys, 5.0),
                         {"B:40"})
        # the same geometry, with chain A no longer part of the sample
        self.assertEqual(
            _interface_residues(arr, pool, pool, keys, 5.0), set())


if __name__ == "__main__":
    unittest.main()


def modified_chain(n=40, chain="B", modified=(10, 11, 12), name="MLY"):
    """One protein chain in which a few residues are MODIFIED amino acids.

    The real tokenizer splits a non-standard residue ONE TOKEN PER ATOM,
    because it has no canonical atom layout to tokenise as a unit. That is
    the property both fixes turn on, so the fixture reproduces it rather
    than faking a single fat token: `centre_atom_mask` and
    `distogram_rep_atom_mask` then mark EVERY atom of that residue, one per
    token, which is what `parser.py:837` asserts on real data.
    """
    residues = [(chain, i, name if i in modified else "SER", 0)
                for i in range(1, n + 1)]
    system = make_system(residues, [])
    array = system["atom_array"]
    seqs = np.asarray(array.label_seq_id).astype(str)
    names = np.asarray(array.res_name).astype(str)
    rep = np.asarray(array.distogram_rep_atom_mask).copy()

    tokens = []
    for token in system["token_array"]:
        idx = list(token.atom_indices)
        if names[idx[0]] != name:
            tokens.append(token)
            continue
        for offset, atom in enumerate(idx):          # one token per atom
            piece = Token(STD_RESIDUES.get(name, 20))
            piece.atom_indices = [atom]
            piece.atom_names = [token.atom_names[offset]]
            piece.centre_atom_index = atom
            tokens.append(piece)
        rep[idx] = 1                                 # one rep per atom-token
    array.set_annotation("distogram_rep_atom_mask", rep)
    system["token_array"] = TokenArray(tokens)
    return system


class TestModifiedResiduesAreNotDesignable(unittest.TestCase):
    """xid 449: 384 tokens, 378 distogram representatives, dead at step 656.

    A modified amino acid -- MLY, KCX, SEP, ORN, PHI, SAR, CSO -- is
    `mol_type == "protein"`, is fully resolved, and passes every filter
    `_design_span` had. It is also tokenised one token per ATOM and carries
    no codeword. Measured on ~2% of protenix samples; `design_train` never
    showed it because CDR residues are canonical.
    """

    def _span(self, system, seed):
        from mol.design.task import _design_span

        array = system["atom_array"]
        keep = np.ones(len(array), dtype=bool)
        return _design_span(rng(seed), array, keep, 5, 10)

    def test_a_modified_residue_is_never_inside_a_span(self):
        for seed in range(40):
            system = modified_chain()
            mask, _ = self._span(system, seed)
            if not mask.any():
                continue
            names = np.asarray(system["atom_array"].res_name).astype(str)
            self.assertNotIn("MLY", set(names[mask]),
                             f"seed {seed} designed a modified residue")

    def test_the_span_still_forms_around_them(self):
        """The filter must not make the chain undesignable -- it has to keep
        picking spans out of the canonical stretches on either side."""
        drawn = sum(1 for seed in range(40)
                    if self._span(modified_chain(), seed)[0].any())
        self.assertGreater(drawn, 30, f"only {drawn}/40 seeds designed at all")

    def test_an_all_modified_chain_designs_nothing_rather_than_crashing(self):
        system = modified_chain(n=12, modified=tuple(range(1, 13)))
        mask, note = self._span(system, 0)
        self.assertFalse(mask.any())
        self.assertIn("no designable protein residue", note)

    def test_every_token_keeps_exactly_one_representative(self):
        """The crash itself. The CDR path does NOT filter modified residues,
        so the per-token relocation in `blank_sample` is what holds here."""
        system = modified_chain(n=20, modified=(5, 6, 7))
        array = system["atom_array"]
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION)).copy()
        seqs = np.asarray(array.label_seq_id).astype(str)
        groups[np.isin(seqs, ["4", "5", "6", "7", "8"])] = 1
        array.set_annotation(GROUP_ANNOTATION, groups)
        system[INSTANCES_KEY] = [{"antibody": ["B"], "antigen": []}]

        blank_sample(system, rng(0), ONLY_DESIGN,
                     loop_design_rate=1.0, mask_full_prob=1.0)

        out = system["atom_array"]
        rep = np.asarray(out.distogram_rep_atom_mask).astype(bool)
        counts = [int(rep[np.asarray(t.atom_indices)].sum())
                  for t in system["token_array"]]
        self.assertEqual(set(counts), {1},
                         f"tokens with !=1 representative: "
                         f"{[c for c in counts if c != 1]}")

    def test_the_total_matches_the_centre_atom_count(self):
        """`parser.py:837`'s invariant, re-checked after blanking: exactly
        one representative per token is the same as one per centre atom."""
        system = modified_chain(n=20, modified=(5, 6, 7))
        array = system["atom_array"]
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION)).copy()
        seqs = np.asarray(array.label_seq_id).astype(str)
        groups[np.isin(seqs, ["4", "5", "6", "7", "8"])] = 1
        array.set_annotation(GROUP_ANNOTATION, groups)
        system[INSTANCES_KEY] = [{"antibody": ["B"], "antigen": []}]

        blank_sample(system, rng(0), ONLY_DESIGN,
                     loop_design_rate=1.0, mask_full_prob=1.0)

        out = system["atom_array"]
        rep = int(np.asarray(out.distogram_rep_atom_mask).astype(bool).sum())
        self.assertEqual(rep, len(system["token_array"]))

    def test_a_canonical_residue_still_puts_it_on_CA(self):
        """The standard path must be value-for-value what it was: the centre
        atom of a standard residue IS its CA."""
        system = modified_chain(n=20, modified=())
        array = system["atom_array"]
        groups = np.asarray(array.get_annotation(GROUP_ANNOTATION)).copy()
        seqs = np.asarray(array.label_seq_id).astype(str)
        groups[np.isin(seqs, ["4", "5", "6"])] = 1
        array.set_annotation(GROUP_ANNOTATION, groups)
        system[INSTANCES_KEY] = [{"antibody": ["B"], "antigen": []}]

        result = blank_sample(system, rng(0), ONLY_DESIGN,
                              loop_design_rate=1.0, mask_full_prob=1.0)
        out = system["atom_array"]
        rep = np.asarray(out.distogram_rep_atom_mask).astype(bool)
        names = np.asarray(out.atom_name).astype(str)
        for token, designed in zip(system["token_array"], result.design_mask):
            if designed:
                self.assertEqual(names[np.asarray(token.atom_indices)[
                    rep[np.asarray(token.atom_indices)]]][0], "CA")
