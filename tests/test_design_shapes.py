"""generate's three shapes: one span, several spans, a whole chain."""

import numpy as np
import pytest

from mol.design import shapes as S
from mol.design import task as T


def gen_cfg(shape=None, **knobs):
    """A design config with `generate` enabled -- the nested form."""
    block = {"enable": True, **knobs}
    if shape is not None:
        block["shape"] = shape
    return {"enable": True, "task_mode": {"generate": block}}


class _Rng:
    """Deterministic stand-in: scripted uniforms, round-robin integers."""

    def __init__(self, uniforms=(), ints=()):
        self._u = list(uniforms); self._i = list(ints)

    def random(self):
        return self._u.pop(0) if self._u else 0.5

    def integers(self, a, b=None):
        if self._i:
            return self._i.pop(0)
        return a if b is None else a


def _array(chains=("A",), n_res=40):
    """A minimal AtomArray-like object with the annotations _designable reads."""
    import types
    res, ch, names = [], [], []
    for c in chains:
        for i in range(1, n_res + 1):
            for nm in ("N", "CA", "C", "O"):
                res.append(i); ch.append(c); names.append(nm)
    n = len(res)
    a = types.SimpleNamespace()
    a.chain_id = np.array(ch)
    a.label_seq_id = np.array(res)
    a.res_name = np.array(["ALA"] * n)
    a.atom_name = np.array(names)
    a.mol_type = np.array(["protein"] * n)
    a.is_resolved = np.ones(n, dtype=bool)
    a.coord = np.zeros((n, 3), dtype=float)
    a.get_annotation_categories = lambda: [
        "chain_id", "label_seq_id", "res_name", "atom_name", "mol_type",
        "is_resolved"]
    return a


class TestDesignable:
    def test_it_is_the_single_definition(self):
        # _design_span must not keep its own copy of the filters.
        import inspect
        src = inspect.getsource(T._design_span)
        assert "_designable(atom_array, eligible)" in src
        assert "STD_RESIDUES" not in src, "filters duplicated in _design_span"

    def test_modified_residues_are_excluded(self):
        a = _array()
        a.res_name = np.array(["MLY"] * len(a.res_name))
        pool, *_ = S.designable(a, np.ones(len(a.res_name), dtype=bool))
        assert not pool.any()

    def test_a_partially_resolved_residue_is_excluded_whole(self):
        a = _array()
        a.is_resolved = np.ones(len(a.res_name), dtype=bool)
        a.is_resolved[4] = False          # one atom of residue 2
        pool, _c, seq, _k = S.designable(a, np.ones(len(a.res_name), dtype=bool))
        assert not pool[seq == 2].any(), "whole residue must go, not one atom"
        assert pool[seq == 3].all()


class TestDesignChain:
    def test_a_monomer_refuses(self):
        # No partner chain means nothing to condition on.
        a = _array(chains=("A",))
        mask, note = S.WholeChain(weight=1).select(_Rng(), a, np.ones(len(a.res_name), dtype=bool))
        assert not mask.any()
        assert "monomer" in note

    def test_a_complex_designs_one_whole_chain(self):
        a = _array(chains=("A", "B"))
        mask, note = S.WholeChain(weight=1).select(_Rng(ints=[0]), a,
                                     np.ones(len(a.res_name), dtype=bool))
        assert mask.any()
        picked = set(a.chain_id[mask].tolist())
        assert len(picked) == 1, "exactly one chain"
        # Every designable residue of that chain, not a subset.
        c = picked.pop()
        assert mask[a.chain_id == c].all()
        assert not mask[a.chain_id != c].any(), "the partner must survive"

    def test_the_partner_is_left_as_context(self):
        a = _array(chains=("A", "B"))
        mask, _ = S.WholeChain(weight=1).select(_Rng(ints=[0]), a,
                                  np.ones(len(a.res_name), dtype=bool))
        assert (~mask).any()


class TestMultiSpan:
    def test_it_draws_disjoint_spans(self):
        a = _array(chains=("A",), n_res=120)
        mask, note = S.MultiSpan(weight=1, span_min=5, span_max=10,
                                 n_min=3, n_max=3).select(
            np.random.default_rng(0), a, np.ones(len(a.res_name), dtype=bool))
        assert mask.any()
        seq = np.unique(a.label_seq_id[mask])
        runs = np.split(seq, np.where(np.diff(seq) != 1)[0] + 1)
        assert len(runs) >= 2, f"expected several spans, got {len(runs)}"

    def test_spans_are_separated_by_a_gap(self):
        a = _array(chains=("A",), n_res=120)
        mask, _ = S.MultiSpan(weight=1, span_min=5, span_max=8,
                              n_min=3, n_max=3).select(
            np.random.default_rng(1), a, np.ones(len(a.res_name), dtype=bool))
        seq = np.unique(a.label_seq_id[mask])
        runs = np.split(seq, np.where(np.diff(seq) != 1)[0] + 1)
        for x, y in zip(runs, runs[1:]):
            assert y[0] - x[-1] > S.SPAN_GAP, "spans must not abut"

    def test_the_note_counts_them(self):
        a = _array(chains=("A",), n_res=120)
        _, note = S.MultiSpan(weight=1, span_min=5, span_max=8,
                              n_min=2, n_max=2).select(
            np.random.default_rng(2), a, np.ones(len(a.res_name), dtype=bool))
        # The label matches the shape name, which is what `shape=` in the
        # run logs says, so a note and a log line cannot disagree.
        assert "multi x" in note


class TestShapeWeights:
    def test_weights_are_normalised(self):
        # Every shape is named, scaffold included: an unnamed shape keeps
        # its shipped weight and still takes a share, which is exactly
        # how the old version of this test silently measured 3 of 4.
        t = T.task_for(gen_cfg(shape={"single": 1, "multi": 1, "chain": 2,
                                      "scaffold": 0}))
        assert abs(sum(t.shape_weights.values()) - 1.0) < 1e-9
        assert t.shape_weights["chain"] == 0.5
        assert t.shape_weights["single"] == 0.25

    def test_a_zero_weight_removes_a_shape(self):
        t = T.task_for(gen_cfg(shape={"single": 0, "multi": 0, "chain": 1,
                                      "scaffold": 0}))
        assert t.shape_weights["single"] == 0.0
        assert t.shape_weights["chain"] == 1.0

    def test_config_reaches_the_task(self):
        t = T.task_for(gen_cfg(shape={
            "single": 0.1, "multi": {"weight": 0.2, "n_min": 3, "n_max": 6},
            "chain": 0.6, "scaffold": 0.1}))
        w = {k: round(v, 6) for k, v in t.shape_weights.items()}
        assert w == {"single": 0.1, "multi": 0.2, "chain": 0.6, "scaffold": 0.1}
        # The span-count knobs belong to the shape that uses them.
        multi = next(sh for sh in t.shapes if sh.name == "multi")
        assert (multi.n_min, multi.n_max) == (3, 6)

    def test_spans_max_cannot_be_below_spans_min(self):
        t = T.task_for(gen_cfg(shape={"multi": {"weight": 1, "n_min": 5,
                                                "n_max": 2}}))
        multi = next(sh for sh in t.shapes if sh.name == "multi")
        assert multi.n_max == 5


class TestComposition:
    def test_a_lone_protein_chain_is_a_monomer(self):
        assert S.composition(_array(chains=("A",))) == "monomer"

    def test_two_protein_chains(self):
        assert S.composition(_array(chains=("A", "B"))) == "multi_prot"

    def test_protein_plus_a_ligand_partner(self):
        a = _array(chains=("A", "L"))
        a.mol_type = np.where(a.chain_id == "L", "ligand", "protein")
        assert S.composition(a) == "prot+partner"

    def test_water_is_not_a_partner(self):
        # A crystallographic water must not make a monomer look like a complex.
        a = _array(chains=("A", "W"))
        a.mol_type = np.where(a.chain_id == "W", "water", "protein")
        assert S.composition(a) == "monomer"

    def test_no_protein_at_all(self):
        a = _array(chains=("L",))
        a.mol_type = np.array(["ligand"] * len(a.chain_id))
        assert S.composition(a) == "none"


class TestCompositionGatesShapes:
    def test_a_monomer_cannot_draw_chain(self):
        # Feasibility lives on the shape, not in a separate table.
        assert not S.WholeChain(weight=1).feasible("monomer")

    def test_a_monomer_CAN_draw_scaffold(self):
        # The kept motif is its own-chain context, which `chain` lacks.
        assert S.Scaffold(weight=1).feasible("monomer")

    def test_a_complex_can_draw_everything(self):
        for cls in (S.SingleSpan, S.MultiSpan, S.WholeChain, S.Scaffold):
            assert cls(weight=1).feasible("multi_prot"), cls.__name__

    def test_weights_are_a_named_map(self):
        t = T.GenerateTask()
        assert set(t.shape_weights) == {"single", "multi", "chain", "scaffold"}
        assert abs(sum(t.shape_weights.values()) - 1.0) < 1e-9

    def test_the_requested_mix_is_the_default(self):
        """The shipped mix, as RAW weights -- `shape_weights` normalises,
        so reading it would pin the ratio and miss a shape turned off."""
        raw = {sh.name: sh.weight for sh in T.GenerateTask().shapes}
        assert raw == {"single": 0.3, "multi": 0.3,
                       "chain": 0.4, "scaffold": 0.4}

    def test_scaffold_ships_ON(self):
        """It shipped at 0.0, which left a monomer -- where `chain` is
        unrealisable -- split between single and multi and never
        scaffolded. BoltzGen draws scaffold as the MOST likely task on a
        monomer (0.5, `data/const.py:3273`)."""
        raw = {sh.name: sh.weight for sh in T.GenerateTask().shapes}
        assert raw["scaffold"] > 0.0


class TestScaffold:
    def test_it_designs_the_chain_minus_a_motif(self):
        a = _array(chains=("A",), n_res=120)
        mask, note = S.Scaffold(weight=1, span_min=20, span_max=30).select(
                                        np.random.default_rng(0), a, np.ones(len(a.res_name), dtype=bool))
        assert mask.any()
        kept = set(np.unique(a.label_seq_id[~mask]).tolist())
        designed = set(np.unique(a.label_seq_id[mask]).tolist())
        assert kept and designed
        assert not (kept & designed), "a residue is kept or designed, not both"

    def test_the_kept_motif_is_contiguous(self):
        a = _array(chains=("A",), n_res=120)
        mask, _ = S.Scaffold(weight=1, span_min=20, span_max=30).select(
                                     np.random.default_rng(1), a, np.ones(len(a.res_name), dtype=bool))
        kept = np.array(sorted(set(np.unique(a.label_seq_id[~mask]).tolist())))
        assert (np.diff(kept) == 1).all(), "the motif must be one run"

    def test_the_motif_is_at_least_min_own_context(self):
        # Asking for a 5-residue motif must still keep MIN_OWN_CONTEXT.
        a = _array(chains=("A",), n_res=120)
        mask, _ = S.Scaffold(weight=1, span_min=5, span_max=8).select(
                                     np.random.default_rng(2), a, np.ones(len(a.res_name), dtype=bool))
        kept = set(np.unique(a.label_seq_id[~mask]).tolist())
        assert len(kept) >= S.MIN_OWN_CONTEXT

    def test_it_designs_more_than_a_span_would(self):
        a = _array(chains=("A",), n_res=120)
        mask, _ = S.Scaffold(weight=1, span_min=20, span_max=25).select(
                                     np.random.default_rng(3), a, np.ones(len(a.res_name), dtype=bool))
        designed = len(set(np.unique(a.label_seq_id[mask]).tolist()))
        assert designed > 30, "scaffolding designs most of the chain"

    def test_a_chain_too_short_refuses(self):
        a = _array(chains=("A",), n_res=12)
        mask, note = S.Scaffold(weight=1, span_min=20, span_max=30).select(
                                        np.random.default_rng(0), a, np.ones(len(a.res_name), dtype=bool))
        assert not mask.any() and "no chain" in note


class TestNestedConfig:
    """Each shape carries its own knobs."""

    def test_a_dict_sets_weight_and_spans(self):
        t = T.task_for(gen_cfg(shape={"single": {"weight": 0.5,
                                                 "span_min": 7,
                                                 "span_max": 9}}))
        one = next(sh for sh in t.shapes if sh.name == "single")
        assert (one.span_min, one.span_max) == (7, 9)
        assert t.shape_weights["single"] > 0

    def test_shapes_can_want_different_spans(self):
        # The flat knobs could not express this at all.
        t = T.task_for(gen_cfg(shape={
            "single": {"weight": 1, "span_min": 20, "span_max": 30},
            "multi": {"weight": 1, "span_min": 4, "span_max": 6}}))
        one = next(sh for sh in t.shapes if sh.name == "single")
        many = next(sh for sh in t.shapes if sh.name == "multi")
        assert (one.span_min, one.span_max) == (20, 30)
        assert (many.span_min, many.span_max) == (4, 6)

    def test_a_bare_float_still_means_weight(self):
        # Every run command and saved config.yaml written so far uses this.
        # The RAW weight, not the normalised share: the share depends on
        # what the other three ship at, which is not what this tests.
        t = T.task_for(gen_cfg(shape={"chain": 0.9}))
        assert next(sh.weight for sh in t.shapes if sh.name == "chain") == 0.9

    def test_the_shipped_defaults_parse(self):
        from tests.test_design_eval_set import build
        d = build().data.design.to_dict()
        d["enable"] = True
        d["task_mode"]["abselector"]["enable"] = False
        d["task_mode"]["generate"]["enable"] = True
        t = T.task_for(d)
        assert abs(sum(t.shape_weights.values()) - 1.0) < 1e-9
        raw = {sh.name: sh.weight for sh in t.shapes}
        assert raw["chain"] == 0.4 and raw["scaffold"] == 0.4


class TestSpatial:
    """`spatial` swaps a sequence run for a 3-D neighbourhood."""

    @staticmethod
    def _folded(n_res=80):
        """A chain whose sequence order is NOT its spatial order."""
        a = _array(chains=("A",), n_res=n_res)
        # A hairpin: residue i and residue n-i sit next to each other.
        coord = np.zeros((len(a.res_name), 3))
        for k, r in enumerate(a.label_seq_id):
            arm = 0 if r <= n_res // 2 else 1
            along = r if arm == 0 else (n_res + 1 - r)
            coord[k] = (along * 3.0, arm * 5.0, 0.0)
        a.coord = coord
        return a

    def test_sequence_mode_gives_one_run(self):
        a = self._folded()
        sh = S.SingleSpan(weight=1, span_min=8, span_max=8, spatial=False)
        mask, _ = sh.select(np.random.default_rng(0), a,
                            np.ones(len(a.res_name), dtype=bool))
        seq = np.array(sorted(set(a.label_seq_id[mask].tolist())))
        assert (np.diff(seq) == 1).all(), "sequence mode must be contiguous"

    def test_spatial_mode_can_cross_the_sequence(self):
        # On a hairpin the spatial neighbours of residue i include n-i,
        # which a contiguous run can never reach.
        a = self._folded()
        sh = S.SingleSpan(weight=1, span_min=10, span_max=10, spatial=True)
        crossed = False
        for seed in range(12):
            mask, _ = sh.select(np.random.default_rng(seed), a,
                                np.ones(len(a.res_name), dtype=bool))
            if not mask.any():
                continue
            seq = np.array(sorted(set(a.label_seq_id[mask].tolist())))
            if (np.diff(seq) != 1).any():
                crossed = True
                break
        assert crossed, "spatial selection never left the sequence run"

    def test_the_note_says_which_mode(self):
        a = self._folded()
        sh = S.SingleSpan(weight=1, span_min=10, span_max=10, spatial=True)
        _, note = sh.select(np.random.default_rng(0), a,
                            np.ones(len(a.res_name), dtype=bool))
        assert "spatial" in note

    def test_scaffold_honours_it_too(self):
        a = self._folded(120)
        sh = S.Scaffold(weight=1, span_min=20, span_max=25, spatial=True)
        mask, note = sh.select(np.random.default_rng(0), a,
                               np.ones(len(a.res_name), dtype=bool))
        assert mask.any() and "spatial" in note

    def test_config_switches_it_on(self):
        t = T.task_for(gen_cfg(shape={"single": {"weight": 1,
                                                 "spatial": True}}))
        assert next(sh for sh in t.shapes if sh.name == "single").spatial


class TestSpatialSpanMinIsAngstrom:
    """Under `spatial`, `span_min` is a RADIUS in A -- not a residue count.

    The count is then the STRUCTURE's answer: a 10 A ball takes however
    many residues pack within 10 A of the seed, which is more in a core
    than on a surface loop. That is the point -- "the N nearest" is a
    count wearing a distance's clothes, and asks a different physical
    question in every sample.
    """

    @staticmethod
    def _line(n_res=120, step=2.0):
        """One chain, residues `step` A apart along x.

        A straight line makes the arithmetic checkable by hand: a ball of
        radius r around residue i reaches floor(r/step) either side, so
        it holds 2*floor(r/step) + 1 residues away from the ends.
        """
        a = _array(chains=("A",), n_res=n_res)
        a.coord = np.stack([a.label_seq_id * step,
                            np.zeros(len(a.label_seq_id)),
                            np.zeros(len(a.label_seq_id))], axis=-1).astype(float)
        return a

    @staticmethod
    def _picked(sh, a, seed=0):
        mask, note = sh.select(np.random.default_rng(seed), a,
                               np.ones(len(a.res_name), dtype=bool))
        return sorted(set(a.label_seq_id[mask].tolist())), note

    def test_the_radius_decides_the_count(self):
        # 2 A spacing, radius 7 A -> 3 residues either side, 7 in all.
        a = self._line(step=2.0)
        got, _ = self._picked(S.SingleSpan(weight=1, span_min=7, span_max=7,
                                           spatial=True), a)
        assert len(got) == 7, got

    def test_a_bigger_radius_takes_more(self):
        a = self._line(step=2.0)
        sizes = [len(self._picked(S.SingleSpan(weight=1, span_min=r,
                                               span_max=r, spatial=True),
                                  a)[0])
                 for r in (4, 8, 16)]
        assert sizes == sorted(sizes) and sizes[0] < sizes[-1], sizes

    def test_span_max_caps_the_count_without_resizing_the_radius(self):
        """`span_max` bounds the ANSWER, it does not change the QUESTION.

        This is the one thing the two spatial knobs must not blur. The
        radius decides which residues are near enough; the cap decides
        how many of those are taken, nearest first. So a 21 A ball on 2 A
        spacing finds 21 residues and a cap of 5 returns the 5 nearest --
        NOT the residues within some smaller radius, which is what
        "span_max shrinks the ball" would mean.

        (This test previously asserted the cap did not exist at all. It
        was correct for the version of `ball` that had no ceiling, and
        that version put a median 44 and a max 86 residues into a
        15 A "region" -- see TestSpatialSpanMaxIsAResidueCount.)
        """
        a = self._line(step=2.0)
        uncapped, _ = self._picked(
            S.SingleSpan(weight=1, span_min=21, span_max=9999, spatial=True), a)
        assert len(uncapped) == 21, uncapped
        capped, _ = self._picked(
            S.SingleSpan(weight=1, span_min=21, span_max=5, spatial=True), a)
        assert len(capped) == 5, capped
        assert set(capped) <= set(uncapped), "the cap must keep a subset"

    def test_a_fractional_radius_is_not_rounded_away(self):
        """A radius is a distance, so int() would move the boundary.

        At 2.5 A spacing a 7.6 A ball reaches 3 residues either side (7.5
        <= 7.6), making 7. Truncated to int -- 7.0 A -- it would reach
        only 2, making 5. The counts differ, so this pins the cast rather
        than merely exercising it.
        """
        a = self._line(step=2.5)
        got, _ = self._picked(S.SingleSpan(weight=1, span_min=7.6,
                                           span_max=7, spatial=True), a)
        assert len(got) == 7, got

    def test_the_note_states_the_radius(self):
        a = self._line()
        _, note = self._picked(S.SingleSpan(weight=1, span_min=7, span_max=7,
                                            spatial=True), a)
        assert "7 A" in note, note

    def test_the_own_context_floor_still_caps_it(self):
        """A radius big enough to swallow the chain must not strand it.

        MIN_OWN_CONTEXT is the one bound a radius does NOT get to
        overrule: a region that eats its own chain trained at 16.5 A
        designed-RMSD.
        """
        a = self._line(n_res=40, step=2.0)
        got, _ = self._picked(S.SingleSpan(weight=1, span_min=500,
                                           span_max=500, spatial=True), a)
        assert len(got) == 40 - S.MIN_OWN_CONTEXT, len(got)

    def test_sequence_mode_is_untouched(self):
        """`span_min` is still a residue COUNT when spatial is off."""
        a = self._line(step=2.0)
        got, _ = self._picked(S.SingleSpan(weight=1, span_min=6, span_max=6,
                                           spatial=False), a)
        assert len(got) == 6 and np.diff(got).tolist() == [1] * 5, got

    def test_multi_forwards_the_radius_unrounded(self):
        """MultiSpan builds a SingleSpan per region -- it must pass the
        distance, not the int-cast count."""
        sh = S.MultiSpan(weight=1, span_min=9.5, span_max=9, spatial=True,
                         n_min=1, n_max=1)
        assert sh.radius == 9.5
        a = self._line(step=2.0)
        n9 = len(self._picked(sh, a)[0])
        small = S.MultiSpan(weight=1, span_min=4, span_max=4, spatial=True,
                            n_min=1, n_max=1)
        assert n9 > len(self._picked(small, a)[0])

    def test_scaffold_keeps_a_ball_and_designs_the_rest(self):
        a = self._line(n_res=120, step=2.0)
        sh = S.Scaffold(weight=1, span_min=12, span_max=99, spatial=True)
        got, note = self._picked(sh, a)
        kept = sorted(set(range(1, 121)) - set(got))
        # 12 A at 2 A spacing reaches 6 either side -> a 13-residue ball,
        # grown to MIN_OWN_CONTEXT because the motif IS the context.
        assert len(kept) == S.MIN_OWN_CONTEXT, (len(kept), note)
        assert len(got) == 120 - S.MIN_OWN_CONTEXT

    def test_scaffold_motif_is_not_shrunk_below_the_context_floor(self):
        """A radius reaching 3 residues would leave a 3-residue motif as
        the only context. The floor grows it to the next-nearest."""
        a = self._line(n_res=120, step=2.0)
        sh = S.Scaffold(weight=1, span_min=1, span_max=99, spatial=True)
        got, _ = self._picked(sh, a)
        assert len(set(range(1, 121)) - set(got)) == S.MIN_OWN_CONTEXT


class TestAbselectorUsesTheSameVocabulary:
    def test_the_cdr_selection_is_a_shape(self):
        assert isinstance(T.AbselectorTask.cdr_shape, S.CdrLoops)

    def test_the_base_class_delegates_to_it(self):
        import inspect
        assert "CdrLoops" in inspect.getsource(T.DesignTask.region)

    def test_cdr_shape_selects_the_window(self):
        groups = np.array([0, 1, 1, 2, 2, 0, 3, 3])
        in_ab = np.ones(8, dtype=bool)
        mask, note = S.CdrLoops(weight=1).select(
            None, None, np.ones(8, dtype=bool),
            in_antibody=in_ab, groups=groups, window=(1, 3))
        assert mask.tolist() == [False, True, True, False, False, False,
                                 True, True]
        assert "2 loop" in note

    def test_no_window_designs_nothing(self):
        mask, note = S.CdrLoops(weight=1).select(
            None, None, np.ones(8, dtype=bool))
        assert not mask.any() and "no antibody window" in note


class TestSpatialSpanMaxIsAResidueCount:
    """Under `spatial`, `span_max` caps the ball's RESIDUE COUNT.

    The radius asks one physical question everywhere, which is why it is
    the radius; but its answer has a long right tail -- measured on 40
    design_train structures, a 10 A ball holds a median 18 residues and a
    max of 30, and a 15 A ball exceeds 25 residues 93% of the time and
    reaches 86. Without a ceiling the arm occasionally designs a
    sub-domain and logs it as a region. BoltzGen bounds its own
    distance-ordered walk the same way (`max_tokens`,
    `data/crop/multimer.py:413`).
    """

    # staticmethod(), or the alias rebinds as an instance method and
    # every call below passes self as the first argument.
    _line = staticmethod(TestSpatialSpanMinIsAngstrom._line)
    _picked = staticmethod(TestSpatialSpanMinIsAngstrom._picked)

    def test_the_cap_bites_when_the_radius_overshoots(self):
        a = self._line(n_res=200, step=1.0)
        # 40 A either side reaches ~81 residues; the cap says 15.
        wide, _ = self._picked(
            S.SingleSpan(weight=1, span_min=40, span_max=15, spatial=True), a)
        assert len(wide) == 15

    def test_the_cap_keeps_the_nearest_so_it_stays_a_ball(self):
        a = self._line(n_res=200, step=1.0)
        picked, _ = self._picked(
            S.SingleSpan(weight=1, span_min=40, span_max=11, spatial=True), a)
        # Nearest-first means the survivors are consecutive on a line.
        assert picked == list(range(min(picked), min(picked) + 11))

    def test_an_ample_cap_does_not_touch_the_radius_answer(self):
        a = self._line(n_res=200, step=1.0)
        capped, _ = self._picked(
            S.SingleSpan(weight=1, span_min=6, span_max=99, spatial=True), a)
        free, _ = self._picked(
            S.SingleSpan(weight=1, span_min=6, span_max=9999, spatial=True), a)
        assert capped == free

    def test_the_context_floor_outranks_the_cap(self):
        """`span_max` is the config's ceiling; MIN_OWN_CONTEXT is the
        structure's floor, and a config must not be able to starve a
        scaffold of the context that makes its remainder placeable."""
        a = self._line(n_res=200, step=1.0)
        mask, note = S.Scaffold(weight=1, span_min=1, span_max=3,
                                spatial=True).select(
            np.random.default_rng(0), a, np.ones(len(a.res_name), dtype=bool))
        kept = int(note.split("keep ")[1].split(",")[0])
        assert kept >= S.MIN_OWN_CONTEXT, note

    def test_the_cap_is_ignored_on_the_sequence_path(self):
        """There `span_min`/`span_max` are both counts and bound the
        length draw -- the dual unit is a property of `spatial` alone."""
        a = self._line(n_res=200, step=1.0)
        picked, _ = self._picked(
            S.SingleSpan(weight=1, span_min=7, span_max=7, spatial=False), a)
        assert len(picked) == 7


class TestInterfaceBiasReachesTheSpatialPath:
    """`interface_bias` was INERT under `spatial`.

    It shipped at 0.5 and was read only by `task._design_span`, the
    sequence path, so every spatial arm trained with the knob doing
    nothing -- a config claiming half its regions were interfaces while
    none of them were. The spatial analogue is the SEED: the one draw
    that decides where the ball lands.
    """

    @staticmethod
    def _two_chains(n_res=60, gap=40.0):
        """A and B side by side; only A's last residues touch B."""
        a = _array(chains=("A", "B"), n_res=n_res)
        ch = np.asarray(a.chain_id)
        seq = np.asarray(a.label_seq_id).astype(float)
        x = np.where(ch == "A", seq * 2.0, gap + 2.0)
        y = np.where(ch == "A", 0.0, (seq - n_res) * 2.0)
        a.coord = np.stack([x, y, np.zeros(len(seq))], axis=-1).astype(float)
        return a

    def _regions(self, bias, n=40):
        a = self._two_chains()
        el = np.ones(len(a.res_name), dtype=bool)
        from mol.design.task import _interface_residues
        pool, ch, sq, keys = S.designable(a, el)
        touching = _interface_residues(a, pool, el, keys, 5.0)
        sh = S.SingleSpan(weight=1, span_min=6, span_max=99, spatial=True,
                          interface_bias=bias, interface_cutoff=5.0)
        rng = np.random.default_rng(0)
        hits = []
        for _ in range(n):
            mask, _note = sh.select(rng, a, el)
            if mask.any():
                hits.append(bool(set(keys[mask].tolist()) & touching))
        return touching, hits

    def test_the_fixture_actually_has_an_interface(self):
        touching, hits = self._regions(0.0)
        assert touching, "no contacts: the test below would be vacuous"
        assert hits

    def test_a_full_bias_lands_the_ball_at_the_interface(self):
        _t, biased = self._regions(1.0)
        _t, free = self._regions(0.0)
        assert np.mean(biased) > np.mean(free), (np.mean(biased), np.mean(free))
        assert np.mean(biased) > 0.9

    def test_zero_bias_leaves_the_seed_uniform(self):
        """The knob off must cost nothing -- including the RNG draws, so
        an arm that never asks for the bias keeps its stream."""
        a = self._two_chains()
        el = np.ones(len(a.res_name), dtype=bool)
        off = S.SingleSpan(weight=1, span_min=6, spatial=True,
                           interface_bias=0.0)
        same = S.SingleSpan(weight=1, span_min=6, spatial=True)
        m1, _ = off.select(np.random.default_rng(7), a, el)
        m2, _ = same.select(np.random.default_rng(7), a, el)
        assert (m1 == m2).all()

    def test_a_monomer_falls_back_rather_than_refusing(self):
        """A monomer has no interface. That is not an error, and a bias
        of 1.0 must still produce a region -- the sequence path makes the
        same promise (`_design_span`: "fall back rather than refuse")."""
        a = _array(chains=("A",), n_res=80)
        a.coord = np.stack([a.label_seq_id * 2.0,
                            np.zeros(len(a.label_seq_id)),
                            np.zeros(len(a.label_seq_id))], axis=-1).astype(float)
        mask, note = S.SingleSpan(weight=1, span_min=6, spatial=True,
                                  interface_bias=1.0).select(
            np.random.default_rng(0), a, np.ones(len(a.res_name), dtype=bool))
        assert mask.any(), note

    def test_scaffold_biases_the_KEPT_motif(self):
        """The inversion is deliberate: everywhere else the bias puts the
        DESIGNED region at a binding site, but Scaffold's ball is the
        motif it keeps -- so the knob scaffolds a binding site, which is
        motif scaffolding as the literature means it."""
        a = self._two_chains(n_res=80)
        el = np.ones(len(a.res_name), dtype=bool)
        from mol.design.task import _interface_residues
        pool, _c, _s, keys = S.designable(a, el)
        touching = _interface_residues(a, pool, el, keys, 5.0)
        sh = S.Scaffold(weight=1, span_min=8, span_max=40, spatial=True,
                        interface_bias=1.0, interface_cutoff=5.0)
        rng = np.random.default_rng(0)
        kept_at_interface = 0
        trials = 20
        for _ in range(trials):
            mask, _n = sh.select(rng, a, el)
            if not mask.any():
                continue
            kept = set(keys[pool & ~mask].tolist())
            kept_at_interface += bool(kept & touching)
        assert kept_at_interface > trials // 2, kept_at_interface
