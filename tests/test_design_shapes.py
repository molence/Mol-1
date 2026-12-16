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


class TestInterfaceRegion:
    """BoltzGen's `select_protein_intefaces` (`protein.py:787`), ported.

    Replaced `MultiSpan`, which drew 2-5 disjoint spans with no reason to
    prefer one place over another -- a task neither reference
    implementation asks for, and the shape whose scattered masks were the
    worst offender for ContiguousCropping.
    """

    @staticmethod
    def _pair(n_res=60, gap=30.0):
        """Chains A and B, with only A's tail near B."""
        a = _array(chains=("A", "B"), n_res=n_res)
        ch = np.asarray(a.chain_id)
        seq = np.asarray(a.label_seq_id).astype(float)
        # A runs along x; B sits beside A's HIGH-numbered end.
        x = np.where(ch == "A", seq, float(n_res))
        y = np.where(ch == "A", 0.0, gap - (seq / n_res) * gap)
        a.coord = np.stack([x, y, np.zeros(len(seq))], axis=-1).astype(float)
        return a

    def _sel(self, sh, a, seed=0):
        mask, note = sh.select(np.random.default_rng(seed), a,
                               np.ones(len(a.res_name), dtype=bool))
        return mask, note

    def test_it_needs_two_protein_chains(self):
        assert not S.InterfaceRegion(weight=1).feasible("monomer")
        assert not S.InterfaceRegion(weight=1).feasible("prot+partner")
        assert S.InterfaceRegion(weight=1).feasible("multi_prot")

    def test_a_monomer_returns_nothing_rather_than_raising(self):
        a = _array(chains=("A",), n_res=40)
        mask, note = self._sel(S.InterfaceRegion(weight=1), a)
        assert not mask.any() and "two designable protein chains" in note

    def test_it_designs_only_the_redesign_side(self):
        """One side is redesigned, the other is the target it is ranked
        against -- so a sample never designs every chain."""
        a = self._pair()
        for seed in range(8):
            mask, _ = self._sel(S.InterfaceRegion(weight=1, noise_std=0.0),
                                a, seed)
            if not mask.any():
                continue
            touched = set(np.asarray(a.chain_id)[mask].tolist())
            assert touched < {"A", "B"}, touched

    def test_the_nearest_residues_go_first(self):
        """The ranking is the point. With noise off and a small draw, the
        selected residues must be the ones facing the other chain."""
        a = self._pair(n_res=60)
        sh = S.InterfaceRegion(weight=1, noise_std=0.0)
        best = None
        for seed in range(40):
            mask, _ = self._sel(sh, a, seed)
            chains = np.asarray(a.chain_id)
            if mask.any() and set(chains[mask].tolist()) == {"A"} \
                    and len(set(np.asarray(a.label_seq_id)[mask].tolist())) <= 8:
                best = sorted(set(np.asarray(a.label_seq_id)[mask].tolist()))
                break
        assert best is not None, "no small A-only draw in 40 seeds"
        # B sits beside A's high-numbered end, so the nearest are the tail.
        assert min(best) > 30, best

    def test_noise_changes_the_ranking(self):
        """`noise_std` is BoltzGen's `distance_noise_std`: a hard ranking
        is a rule the model learns exactly, teaching it the cutoff rather
        than the interface.

        `_rank` directly, not `select`: noise consumes randomness between
        the two `integers` draws in `select`, so comparing whole
        selections would confound a changed RANKING with a changed stream.
        """
        a = self._pair()
        ch = np.asarray(a.chain_id)
        redesign = ch == "A"
        target = ch == "B"
        seq = np.asarray(a.label_seq_id)
        quiet, _ = S.InterfaceRegion(weight=1, noise_std=0.0)._rank(
            np.random.default_rng(0), a, redesign, target, ch, seq)
        loud, _ = S.InterfaceRegion(weight=1, noise_std=12.0)._rank(
            np.random.default_rng(0), a, redesign, target, ch, seq)
        assert set(quiet) == set(loud), "noise reorders, it does not drop"
        assert list(quiet) != list(loud), "the order must actually change"

    def test_the_note_names_the_shape(self):
        a = self._pair()
        _, note = self._sel(S.InterfaceRegion(weight=1), a)
        assert note.startswith("interface:")

class TestShapeWeights:
    def test_weights_are_normalised(self):
        # Every shape is named, scaffold included: an unnamed shape keeps
        # its shipped weight and still takes a share, which is exactly
        # how the old version of this test silently measured 3 of 4.
        t = T.task_for(gen_cfg(shape={"single": 1, "interface": 1, "chain": 2,
                                      "scaffold": 0}))
        assert abs(sum(t.shape_weights.values()) - 1.0) < 1e-9
        assert t.shape_weights["chain"] == 0.5
        assert t.shape_weights["single"] == 0.25

    def test_a_zero_weight_removes_a_shape(self):
        t = T.task_for(gen_cfg(shape={"single": 0, "interface": 0, "chain": 1,
                                      "scaffold": 0}))
        assert t.shape_weights["single"] == 0.0
        assert t.shape_weights["chain"] == 1.0

    def test_config_reaches_the_task(self):
        t = T.task_for(gen_cfg(shape={
            "single": 0.1, "interface": {"weight": 0.2, "noise_std": 2.0},
            "chain": 0.6, "scaffold": 0.1}))
        w = {k: round(v, 6) for k, v in t.shape_weights.items()}
        assert w == {"single": 0.1, "interface": 0.2, "chain": 0.6, "scaffold": 0.1}
        # A shape's own knob belongs to the shape that uses it.
        iface = next(sh for sh in t.shapes if sh.name == "interface")
        assert iface.noise_std == 2.0

    def test_an_unnamed_shape_keeps_its_shipped_knob(self):
        t = T.task_for(gen_cfg(shape={"interface": {"weight": 1}}))
        iface = next(sh for sh in t.shapes if sh.name == "interface")
        assert iface.noise_std == 1.0, "boltzgen's distance_noise_std"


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
        for cls in (S.SingleSpan, S.InterfaceRegion, S.WholeChain, S.Scaffold):
            assert cls(weight=1).feasible("multi_prot"), cls.__name__

    def test_weights_are_a_named_map(self):
        t = T.GenerateTask()
        assert set(t.shape_weights) == {"single", "interface", "chain",
                                        "scaffold", "nonprot_interface"}
        assert abs(sum(t.shape_weights.values()) - 1.0) < 1e-9

    def test_the_requested_mix_is_the_default(self):
        """The shipped mix, as RAW weights -- `shape_weights` normalises,
        so reading it would pin the ratio and miss a shape turned off."""
        raw = {sh.name: sh.weight for sh in T.GenerateTask().shapes}
        assert raw == {"single": 0.3, "interface": 0.3,
                       "chain": 0.4, "scaffold": 0.4,
                       # New, and OFF: no run has drawn it yet.
                       "nonprot_interface": 0.0}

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
            "scaffold": {"weight": 1, "span_min": 4, "span_max": 6}}))
        one = next(sh for sh in t.shapes if sh.name == "single")
        motif = next(sh for sh in t.shapes if sh.name == "scaffold")
        assert (one.span_min, one.span_max) == (20, 30)
        assert (motif.span_min, motif.span_max) == (4, 6)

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


class TestMaxDesignFraction:
    """`max_design_fraction` bounds how much of a chain one sample designs.

    Nothing bounded this before. `Scaffold` keeps a motif and designs the
    rest; `WholeChain` designs all of it. On a 400-residue protenix chain
    both produce a task window the size of the whole crop -- xid 529 ran at
    `mean_window_residues` 334-388 against `train_crop_size` 384 and threw
    two kinds of exception from it. Every component downstream assumes a
    chain has context left.
    """

    @staticmethod
    def _chain(n_res=100):
        a = _array(chains=("A",), n_res=n_res)
        a.coord = np.stack([a.label_seq_id * 2.0,
                            np.zeros(len(a.label_seq_id)),
                            np.zeros(len(a.label_seq_id))], axis=-1).astype(float)
        return a

    def _designed(self, region, a):
        return len(set(np.asarray(a.label_seq_id)[region].tolist()))

    def test_one_point_zero_is_an_exact_no_op(self):
        """What ships. A cap that changed a run nobody asked to cap would
        be a silent behaviour change on every existing config."""
        a = self._chain()
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.asarray(a.label_seq_id) <= 80
        out, note = S.DesignShape.cap_fraction(region, a, el, 1.0)
        assert (out == region).all() and note == ""

    def test_it_caps_a_whole_chain_design(self):
        a = self._chain()
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.ones(len(a.res_name), dtype=bool)
        out, note = S.DesignShape.cap_fraction(region, a, el, 0.5)
        assert self._designed(out, a) == 50, note
        assert "capped at 0.5" in note

    def test_a_region_under_the_cap_is_untouched(self):
        a = self._chain()
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.asarray(a.label_seq_id) <= 30
        out, note = S.DesignShape.cap_fraction(region, a, el, 0.5)
        assert (out == region).all() and note == ""

    def test_it_keeps_a_contiguous_task_contiguous(self):
        """The kept residues are the first in sequence order, so a span
        stays a span. This bounds SIZE; it does not repair shape."""
        a = self._chain()
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.asarray(a.label_seq_id) <= 80
        out, _ = S.DesignShape.cap_fraction(region, a, el, 0.4)
        kept = sorted(set(np.asarray(a.label_seq_id)[out].tolist()))
        assert kept == list(range(kept[0], kept[0] + len(kept)))

    def test_it_never_empties_the_task(self):
        """A cap that designed nothing would turn a design sample into a
        folding sample and quietly lower the realised design rate."""
        a = self._chain()
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.ones(len(a.res_name), dtype=bool)
        out, _ = S.DesignShape.cap_fraction(region, a, el, 0.0001)
        assert out.any()

    def test_it_is_per_chain_not_per_assembly(self):
        """What runs out is one chain's room. A total cap would let a long
        chain be taken whole as long as a short one was spared."""
        a = _array(chains=("A", "B"), n_res=100)
        a.coord = np.zeros((len(a.res_name), 3), dtype=float)
        el = np.ones(len(a.res_name), dtype=bool)
        region = np.ones(len(a.res_name), dtype=bool)
        out, _ = S.DesignShape.cap_fraction(region, a, el, 0.5)
        chains = np.asarray(a.chain_id)
        for c in ("A", "B"):
            n = len(set(np.asarray(a.label_seq_id)[out & (chains == c)].tolist()))
            assert n == 50, c

    def test_the_task_applies_it_once_for_every_shape(self):
        """Wired in `GenerateTask.select`, not inside each shape -- a cap a
        shape could forget to apply is not a cap."""
        a = self._chain(n_res=120)
        el = np.ones(len(a.res_name), dtype=bool)
        t = T.GenerateTask(design_rate=1.0, max_design_fraction=0.25,
                           shapes=[S.Scaffold(weight=1, span_min=20,
                                              span_max=30)])
        region, notes = t.region(np.random.default_rng(0), a, el,
                                 "full_fold", (), None, None)
        assert region.any()
        assert self._designed(region, a) <= 30, notes
        assert any("capped at 0.25" in str(n) for n in notes), notes

    def test_the_default_leaves_the_task_uncapped(self):
        assert T.GenerateTask().max_design_fraction == 1.0


class TestNamedInstances:
    """The `shape` block is keyed by a FREE NAME; `kind` picks the class.

    Before this, the block was keyed by kind and `build_shapes` iterated
    the registry, so a run held exactly one `single` -- and `spatial` is a
    boolean on it. A spatial ball and a sequence span are different tasks
    with different units on the span knobs, and no mix could hold both.
    """

    def test_one_kind_twice_at_its_own_weight(self):
        t = T.task_for(gen_cfg(shape={
            "ball": {"kind": "single", "weight": 0.1, "spatial": True,
                     "span_min": 10, "span_max": 25},
            "span": {"kind": "single", "weight": 0.2, "spatial": False,
                     "span_min": 5, "span_max": 60},
            "chain": {"kind": "chain", "weight": 0.7},
        }))
        w = {k: round(v, 6) for k, v in t.shape_weights.items()}
        assert w == {"ball": 0.1, "span": 0.2, "chain": 0.7}
        ball = next(sh for sh in t.shapes if sh.name == "ball")
        span = next(sh for sh in t.shapes if sh.name == "span")
        # Same kind, independent knobs -- the thing that was impossible.
        assert ball.kind == span.kind == "single"
        assert ball.spatial and not span.spatial
        assert ball.span_max == 25 and span.span_max == 60

    def test_name_is_free_but_kind_is_the_behaviour(self):
        t = T.task_for(gen_cfg(shape={"wibble": {"kind": "interface",
                                                 "weight": 1.0}}))
        sh = t.shapes[0]
        assert sh.name == "wibble" and sh.kind == "interface"
        assert isinstance(sh, S.InterfaceRegion)

    def test_a_key_that_is_already_a_kind_needs_no_kind(self):
        t = T.task_for(gen_cfg(shape={"chain": {"weight": 1.0}}))
        assert t.shapes[0].kind == "chain"

    def test_the_bare_number_shorthand_still_works(self):
        t = T.task_for(gen_cfg(shape={"single": 1, "chain": 0}))
        assert t.shape_weights["single"] == 1.0

    def test_a_name_with_no_kind_is_an_error_not_a_guess(self):
        # The alternative is a typo'd kind silently becoming some other
        # shape, at a weight somebody meant for this one.
        with pytest.raises(ValueError) as e:
            T.task_for(gen_cfg(shape={"paratope": {"weight": 1.0}}))
        assert "paratope" in str(e.value) and "single" in str(e.value)

    def test_an_unknown_kind_is_an_error(self):
        with pytest.raises(ValueError) as e:
            T.task_for(gen_cfg(shape={"x": {"kind": "sphere", "weight": 1}}))
        assert "sphere" in str(e.value)

    def test_no_shape_block_still_means_the_shipped_mix(self):
        # `GenerateTask` builds from `build_shapes({})` when handed none;
        # that must keep meaning "the four", not "design nothing".
        assert {sh.kind for sh in S.build_shapes({})} == set(S.SHAPES)


class TestMultiChainBall:
    """`multi_chain` -- a ball that a chain boundary does not stop."""

    @staticmethod
    def _touching(n_res=40):
        """Two chains whose middles sit against each other."""
        a = _array(chains=("A", "B"), n_res=n_res)
        coord = np.zeros((len(a.res_name), 3))
        for k, (c, r) in enumerate(zip(a.chain_id, a.label_seq_id)):
            # Both chains run along x; B is 4 A away in y, so residues of
            # equal number are spatial neighbours across the boundary.
            coord[k] = (r * 3.0, 0.0 if c == "A" else 4.0, 0.0)
        a.coord = coord
        return a

    def _sel(self, sh, a, seed=0):
        return sh.select(np.random.default_rng(seed), a,
                         np.ones(len(a.res_name), dtype=bool))

    def test_single_chain_ball_stays_on_one_chain(self):
        a = self._touching()
        sh = S.SingleSpan(weight=1, span_min=12, span_max=30, spatial=True,
                          multi_chain=False)
        for seed in range(6):
            mask, _ = self._sel(sh, a, seed)
            assert len(set(a.chain_id[mask].tolist())) == 1

    def test_multi_chain_ball_spans_the_boundary(self):
        a = self._touching()
        sh = S.SingleSpan(weight=1, span_min=12, span_max=30, spatial=True,
                          multi_chain=True)
        spanned = False
        for seed in range(8):
            mask, note = self._sel(sh, a, seed)
            if len(set(a.chain_id[mask].tolist())) == 2:
                spanned = True
                assert "multi" in note
                break
        assert spanned, "a 12 A ball must reach a chain 4 A away"

    def test_every_chain_keeps_its_context(self):
        a = self._touching(n_res=40)
        sh = S.SingleSpan(weight=1, span_min=200, span_max=999, spatial=True,
                          multi_chain=True)
        mask, _ = self._sel(sh, a)
        for c in ("A", "B"):
            on = a.chain_id == c
            designed = len(set(a.label_seq_id[mask & on].tolist()))
            total = len(set(a.label_seq_id[on].tolist()))
            assert total - designed >= S.MIN_OWN_CONTEXT, (
                f"chain {c} left {total - designed} context residues")

    def test_multi_chain_is_ignored_on_the_sequence_path(self):
        a = self._touching()
        sh = S.SingleSpan(weight=1, span_min=8, span_max=8, spatial=False,
                          multi_chain=True)
        mask, _ = self._sel(sh, a)
        assert len(set(a.chain_id[mask].tolist())) == 1


class TestNonProtInterface:
    """`nonprot_interface` -- the protein surface around a ligand."""

    @staticmethod
    def _with_ligand(n_res=30, n_lig=2):
        """One protein chain A, plus `n_lig` single-residue ligand chains
        sitting near the START of A, so proximity is checkable."""
        import types
        res, ch, names, mol, rname = [], [], [], [], []
        for i in range(1, n_res + 1):
            for nm in ("N", "CA", "C", "O"):
                res.append(i); ch.append("A"); names.append(nm)
                mol.append("protein"); rname.append("ALA")
        for j in range(n_lig):
            res.append(1); ch.append(f"L{j}"); names.append("C1")
            mol.append("ligand"); rname.append("LIG")
        n = len(res)
        a = types.SimpleNamespace()
        a.chain_id = np.array(ch); a.label_seq_id = np.array(res)
        a.res_name = np.array(rname); a.atom_name = np.array(names)
        a.mol_type = np.array(mol); a.is_resolved = np.ones(n, dtype=bool)
        coord = np.zeros((n, 3))
        for k in range(n):
            if mol[k] == "protein":
                coord[k] = (res[k] * 3.0, 0.0, 0.0)
            else:
                coord[k] = (3.0, 2.0, 0.0)   # beside residue 1 of A
        a.coord = coord
        a.get_annotation_categories = lambda: [
            "chain_id", "label_seq_id", "res_name", "atom_name", "mol_type",
            "is_resolved"]
        return a

    def _sel(self, sh, a, seed=0):
        return sh.select(np.random.default_rng(seed), a,
                         np.ones(len(a.res_name), dtype=bool))

    def test_composition_separates_the_nonprotein_axis(self):
        # The 2x2 boltzgen keys on. Without the split, a multi-protein
        # structure with no ligand would still draw this shape.
        a = self._with_ligand()
        assert S.composition(a) == "prot+partner"
        two = _array(chains=("A", "B"))
        assert S.composition(two) == "multi_prot"

    def test_it_needs_a_nonprotein_chain(self):
        sh = S.NonProtInterface(weight=1)
        assert not sh.feasible("monomer")
        assert not sh.feasible("multi_prot")
        assert sh.feasible("prot+partner")
        assert sh.feasible("multi_prot+partner")

    def test_it_designs_protein_only(self):
        a = self._with_ligand()
        mask, _ = self._sel(S.NonProtInterface(weight=1, noise_std=0.0), a)
        assert mask.any()
        assert set(a.mol_type[mask].tolist()) == {"protein"}, \
            "the ligand is the target, never the thing designed"

    def test_it_starts_at_the_ligand(self):
        # With no distance noise the nearest residue must be selected first.
        a = self._with_ligand()
        sh = S.NonProtInterface(weight=1, noise_std=0.0)
        for seed in range(6):
            mask, _ = self._sel(sh, a, seed)
            picked = sorted(set(a.label_seq_id[mask].tolist()))
            assert picked[0] == 1, f"seed {seed}: {picked[:4]}"

    def test_no_ligand_means_no_region(self):
        a = _array(chains=("A",))
        mask, note = self._sel(S.NonProtInterface(weight=1), a)
        assert not mask.any() and "non-protein" in note

    def test_it_is_reachable_from_the_registry(self):
        t = T.task_for(gen_cfg(shape={
            "lig": {"kind": "nonprot_interface", "weight": 1.0}}))
        assert isinstance(t.shapes[0], S.NonProtInterface)


class TestWindowDilation:
    """A rank-ordered selection is scattered in SEQUENCE order.

    `InterfaceRegion` picks residues by distance to the partner, and
    distance order has nothing to do with sequence order. Measured on xid
    532, `design/span_pieces` sat at a median of 26.5 -- the designed
    region was ~27 disjoint fragments of under two residues each. That is
    a scatter, not a region, and it is what drove that run's
    `rmsd_designed` (median 11.3 A) against xid 533's 3.2 A on the same
    codebase.

    BoltzGen avoids it by dragging a contiguous window in with every token
    its distance-ordered walk accepts (`crop/multimer.py:368-401`,
    `neighborhood_size` 2-18). `window` is that.
    """

    @staticmethod
    def _pool(chain="A", lo=1, hi=100):
        return {f"{chain}:{i}" for i in range(lo, hi + 1)}

    def test_window_one_is_an_exact_no_op(self):
        """What every shape but the ranked ones ships, so it must cost
        nothing and change nothing."""
        sh = S.InterfaceRegion(weight=1, window=1)
        keys = ["A:10", "A:50", "A:90"]
        assert sh.dilate(keys, self._pool()) == set(keys)

    def test_it_grows_each_seed_into_a_run(self):
        sh = S.InterfaceRegion(weight=1, window=8)
        got = sh.dilate(["A:50"], self._pool())
        assert got == {f"A:{i}" for i in range(46, 55)}, sorted(got)

    def test_it_cannot_leak_onto_another_chain(self):
        """Keys carry the chain, so growing along sequence is an integer
        step that keeps it -- a window must not reach the chain next door."""
        sh = S.InterfaceRegion(weight=1, window=8)
        pool = self._pool("A", 1, 100) | self._pool("B", 1, 100)
        got = sh.dilate(["A:2"], pool)
        assert all(k.startswith("A:") for k in got), sorted(got)

    def test_it_stays_inside_the_shapes_own_candidate_pool(self):
        """Dilation must not reach a residue `designable` excluded -- a
        non-standard or unresolved one, each a measured bug fix."""
        sh = S.InterfaceRegion(weight=1, window=8)
        pool = self._pool("A", 48, 52)            # a 5-residue island
        got = sh.dilate(["A:50"], pool)
        assert got == pool, sorted(got)

    def test_a_chain_edge_truncates_rather_than_wraps(self):
        sh = S.InterfaceRegion(weight=1, window=8)
        got = sh.dilate(["A:1"], self._pool())
        assert got == {f"A:{i}" for i in range(1, 6)}, sorted(got)

    def test_a_malformed_key_is_kept_rather_than_dropped(self):
        sh = S.InterfaceRegion(weight=1, window=8)
        assert "A:x" in sh.dilate(["A:x"], {"A:x"})


class TestDilationOnRealSelection:
    """End to end through `select`, which is where the count bound lives."""

    @staticmethod
    def _pair(n_res=80):
        a = _array(chains=("A", "B"), n_res=n_res)
        ch = np.asarray(a.chain_id)
        seq = np.asarray(a.label_seq_id).astype(float)
        # B sits beside A, so A's residues rank by proximity to B.
        x = np.where(ch == "A", seq, seq)
        y = np.where(ch == "A", 0.0, 8.0)
        a.coord = np.stack([x, y, np.zeros(len(seq))], axis=-1).astype(float)
        return a

    @staticmethod
    def _pieces(mask, a):
        seq = sorted(set(np.asarray(a.label_seq_id)[mask].tolist()))
        if not seq:
            return 0
        return 1 + sum(1 for x, y in zip(seq, seq[1:]) if y != x + 1)

    def _runs(self, window, seeds=25):
        a = self._pair()
        el = np.ones(len(a.res_name), dtype=bool)
        out = []
        for seed in range(seeds):
            sh = S.InterfaceRegion(weight=1, noise_std=3.0, window=window)
            mask, _ = sh.select(np.random.default_rng(seed), a, el)
            if mask.any():
                out.append((self._pieces(mask, a), int(mask.sum())))
        return out

    def test_dilation_reduces_the_number_of_pieces(self):
        plain = [p for p, _ in self._runs(1)]
        grown = [p for p, _ in self._runs(8)]
        assert plain and grown
        assert np.median(grown) < np.median(plain), (np.median(plain),
                                                     np.median(grown))

    def test_the_size_bound_still_holds(self):
        """Dilating AFTER the draw would blow past it by a factor of
        `window`; the loop takes seeds WITH their windows and stops at the
        count the draw asked for."""
        a = self._pair()
        n_designable = len(set(np.asarray(a.label_seq_id).tolist()))
        for pieces, atoms in self._runs(8):
            assert atoms > 0
        # No sample may design more than one whole chain's worth.
        for seed in range(25):
            sh = S.InterfaceRegion(weight=1, noise_std=0.0, window=8)
            mask, _ = sh.select(np.random.default_rng(seed), a,
                                np.ones(len(a.res_name), dtype=bool))
            got = len(set(np.asarray(a.label_seq_id)[mask].tolist()))
            assert got <= n_designable, got

    def test_the_note_records_the_window(self):
        a = self._pair()
        sh = S.InterfaceRegion(weight=1, window=8)
        _, note = sh.select(np.random.default_rng(0), a,
                            np.ones(len(a.res_name), dtype=bool))
        assert "window 8" in note, note
