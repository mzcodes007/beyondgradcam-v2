"""Forward shapes for all MIL models, and L_bc behaviour on hand-made toy graphs."""
import pytest
import torch

from core.config import load_config
from core.tissue import N_CLASSES, TUM
from models.graph import edge_list, neighbour_table
from models.losses import boundary_consistency_loss, tv_loss
from models.mil import attention_rollout, build_model
from models.morphsal import js_divergence, morphsal_map

G, D = 4, 16


def onehot_map(tum_cells, other=6):
    P = torch.full((1, G * G, N_CLASSES), 1e-3)
    lab = torch.full((G * G,), other)
    lab[list(tum_cells)] = TUM
    P[0, torch.arange(G * G), lab] = 1.0
    return P / P.sum(-1, keepdim=True)


@pytest.mark.parametrize("name", ["abmil", "clam_sb", "transmil", "morphsal"])
def test_forward_shapes(name):
    cfg = load_config("smoke")
    torch.manual_seed(0)
    m = build_model(name, D, cfg)
    H = torch.randn(3, G * G, D)
    P = torch.softmax(torch.randn(3, G * G, N_CLASSES), -1)
    out = m(H, P)
    assert out["logit"].shape == (3,)
    assert out["Z"].ndim == 2
    if out["attn"] is not None:
        assert out["attn"].shape == (3, G * G)
        assert torch.allclose(out["attn"].sum(1), torch.ones(3), atol=1e-5)
    if name == "transmil":
        o = m(H, P, return_attn=True)
        r = attention_rollout(o["layer_attn"])
        assert r.shape == (3, G * G)


@pytest.mark.parametrize("abl", ["no_graph", "no_prior", "no_concept", "const_gate"])
def test_morphsal_ablations_run(abl):
    cfg = load_config("smoke")
    m = build_model("morphsal", D, cfg, abl)
    out = m(torch.randn(2, G * G, D), torch.softmax(torch.randn(2, G * G, N_CLASSES), -1))
    assert out["logit"].shape == (2,)


def test_graph_tables():
    nbr, mask = neighbour_table(G)
    assert mask.sum().item() == G * G + 2 * len(edge_list(G))  # self + both directions
    assert (nbr[:, 0] == torch.arange(G * G)).all()


def test_bc_loss_prefers_region_aligned_attention():
    tum = [5, 6, 9, 10]  # 2x2 tumor block in the middle
    P = onehot_map(tum)
    aligned = torch.zeros(1, G * G)
    aligned[0, tum] = 1.0
    leaky = torch.full((1, G * G), 0.9)  # attention bleeds into the surrounding normal tissue
    leaky[0, tum] = 1.0
    leaky[0, [0, 15]] = 0.3
    l_al = boundary_consistency_loss(aligned, P, 0.3).item()
    l_lk = boundary_consistency_loss(leaky, P, 0.3).item()
    assert l_al == pytest.approx(0.0, abs=1e-6)
    assert l_lk > 0.15  # hinge: |1.0-0.9| = 0.1 < margin 0.3 on every boundary edge


def test_bc_loss_no_tumor_only_smoothness():
    P = onehot_map([])
    flat = torch.ones(1, G * G)
    assert boundary_consistency_loss(flat, P, 0.3).item() == pytest.approx(0.0, abs=1e-6)
    assert tv_loss(flat).item() == pytest.approx(0.0, abs=1e-6)


def test_js_gate_and_map():
    p = torch.tensor([[1.0, 0.0]])
    assert js_divergence(p, p).item() == pytest.approx(0.0, abs=1e-5)
    assert js_divergence(p, torch.tensor([[0.0, 1.0]])).item() == pytest.approx(0.6931, abs=1e-3)
    cfg = load_config("smoke")
    m = build_model("morphsal", D, cfg)
    P = onehot_map([5, 6, 9, 10])
    gate, _, mask = m.edge_gate(P)
    assert gate[0, 5, 0].item() == pytest.approx(1.0)  # self
    # tumor cell 5 -> neighbour 6 (tumor) open, -> neighbour 0 (normal) almost closed
    k6 = 5  # offset (0,+1) is column 5 in OFFSETS order
    assert gate[0, 5, k6] > 0.9
    assert gate[0, 5, 1] < 0.1
    a = torch.softmax(torch.randn(1, G * G), 1)
    s = morphsal_map(a, gate)
    assert s.shape == a.shape and s.max().item() == pytest.approx(1.0)
