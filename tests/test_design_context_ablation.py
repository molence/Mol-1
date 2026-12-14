"""The neighbour ablation: remove context, keep the scored set identical."""

import torch

from mol.design import context_ablation as ca


def _feats(n=10, design=(4, 5), asym=None):
    d = torch.zeros(n, dtype=torch.bool)
    for i in design:
        d[i] = True
    rt = torch.zeros(n, 32)
    rt[torch.arange(n), torch.arange(n) % 20] = 1.0
    f = {"design_mask": d, "restype": rt}
    if asym is not None:
        f["asym_id"] = torch.tensor(asym)
    return f


class TestNeighbourColumns:
    def test_radius_one_takes_one_each_side(self):
        d = torch.zeros(10, dtype=torch.bool); d[4] = d[5] = True
        c = ca.neighbour_columns(d, 1)
        assert c.tolist() == [False]*3 + [True, False, False, True] + [False]*3

    def test_it_excludes_the_designed_tokens(self):
        d = torch.zeros(8, dtype=torch.bool); d[3] = True
        assert not (ca.neighbour_columns(d, 3) & d).any()

    def test_radius_zero_takes_nothing(self):
        d = torch.zeros(8, dtype=torch.bool); d[3] = True
        assert not ca.neighbour_columns(d, 0).any()

    def test_it_stops_at_a_chain_boundary(self):
        # Token 5 starts a new chain; a span ending at 4 must not blank it.
        d = torch.zeros(8, dtype=torch.bool); d[4] = True
        asym = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1])
        c = ca.neighbour_columns(d, 2, asym)
        assert c[5].item() is False and c[6].item() is False
        assert c[3].item() is True and c[2].item() is True

    def test_without_asym_it_would_cross(self):
        # Pins that the chain guard is what prevents it, not luck.
        d = torch.zeros(8, dtype=torch.bool); d[4] = True
        assert ca.neighbour_columns(d, 2, None)[5].item() is True


class TestApply:
    def test_neighbours_become_unk(self):
        f = _feats()
        st = ca.apply(f, 1)
        assert st["context_ablated"] == 2
        assert f["restype"][3].argmax().item() == ca.RESTYPE_UNK
        assert f["restype"][6].argmax().item() == ca.RESTYPE_UNK

    def test_design_mask_is_NOT_touched(self):
        # The whole point: both arms must score the same residues.
        f = _feats()
        before = f["design_mask"].clone()
        ca.apply(f, 3)
        assert torch.equal(f["design_mask"], before)

    def test_distant_tokens_keep_their_identity(self):
        f = _feats()
        before = f["restype"].clone()
        ca.apply(f, 1)
        assert torch.equal(f["restype"][0], before[0])
        assert torch.equal(f["restype"][9], before[9])

    def test_radius_zero_is_a_no_op(self):
        f = _feats()
        before = f["restype"].clone()
        assert ca.apply(f, 0)["context_ablated"] == 0
        assert torch.equal(f["restype"], before)

    def test_a_sample_with_no_design_is_a_no_op(self):
        f = _feats(design=())
        before = f["restype"].clone()
        assert ca.apply(f, 2)["context_ablated"] == 0
        assert torch.equal(f["restype"], before)

    def test_the_input_tensor_is_not_written_through(self):
        f = _feats()
        original = f["restype"]
        ca.apply(f, 1)
        assert f["restype"] is not original
        assert original[3].argmax().item() != ca.RESTYPE_UNK

    def test_each_ablated_row_is_a_valid_one_hot(self):
        f = _feats()
        ca.apply(f, 2)
        d = f["design_mask"]
        for i in range(10):
            if not d[i]:
                assert abs(f["restype"][i].sum().item() - 1.0) < 1e-6

    def test_the_count_is_reported(self):
        f = _feats(n=20, design=(10,))
        assert ca.apply(f, 4)["context_ablated"] == 8
