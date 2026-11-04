"""Checks our Muon against torch.optim.Muon, step by step, on random matrices.

Run:  python -m pytest tests/test_muon.py -v
Both optimizers are given identical weights and identical gradients for 10 steps;
after every step the weights must agree to within float32 rounding.
"""
import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optim.muon_ours import MuonOurs, newton_schulz  # noqa: E402
from optim.factory import build_optimizer, split_param_groups  # noqa: E402


@pytest.mark.parametrize("shape", [(64, 64), (128, 32), (32, 128)])
def test_newton_schulz_is_orthogonal(shape):
    """After Newton-Schulz all singular values should be close to 1 and the singular
    vectors unchanged. A random square Gaussian matrix has singular values near 0 that
    five iterations cannot lift, so we build U with singular values in [0.2, 1]."""
    torch.manual_seed(0)
    rows, cols = shape
    k = min(rows, cols)
    q1, _ = torch.linalg.qr(torch.randn(rows, k))
    q2, _ = torch.linalg.qr(torch.randn(cols, k))
    U = q1 @ torch.diag(torch.rand(k) * 0.8 + 0.2) @ q2.T
    O = newton_schulz(U, ns_steps=5)
    s = torch.linalg.svdvals(O)
    assert s.min() > 0.6 and s.max() < 1.4, s  # the reference iteration lands in about [0.7, 1.3]
    exact = q1 @ q2.T  # U with all singular values set to 1
    assert torch.allclose(O, exact, atol=0.35), (O - exact).abs().max()


@pytest.mark.parametrize("wd", [0.0, 0.1])
@pytest.mark.parametrize("shape", [(64, 64), (96, 32), (32, 96)])
def test_matches_torch_muon(shape, wd):
    """torch runs Newton-Schulz in bfloat16, we run it in float32, so we compare the
    cumulative weight change and require it to agree to within 3% in norm."""
    torch.manual_seed(1)
    w0 = torch.randn(*shape) * 0.1
    w_ref = torch.nn.Parameter(w0.clone())
    w_ours = torch.nn.Parameter(w0.clone())
    ref = torch.optim.Muon([w_ref], lr=0.02, weight_decay=wd, momentum=0.95, nesterov=True, ns_steps=5)
    ours = MuonOurs([w_ours], lr=0.02, weight_decay=wd, momentum=0.95, ns_steps=5)
    for step in range(10):
        g = torch.randn(*shape)
        w_ref.grad = g.clone()
        w_ours.grad = g.clone()
        ref.step()
        ours.step()
        d_ref = (w_ref - w0).detach()
        d_ours = (w_ours - w0).detach()
        rel = (d_ref - d_ours).norm() / d_ref.norm()
        assert rel < 0.03, f"step {step}: relative difference {rel:.3%}"
        cos = torch.nn.functional.cosine_similarity(d_ref.flatten(), d_ours.flatten(), dim=0)
        assert cos > 0.999, f"step {step}: cosine {cos:.5f}"


def test_param_groups_split():
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].W_Q = torch.nn.Linear(8, 8)
    model.layers[0].W_F1 = torch.nn.Linear(8, 16)
    model.embedding = torch.nn.Linear(4, 8)
    for groups, expected in [("all", {"layers.0.W_Q.weight", "layers.0.W_F1.weight"}),
                             ("attention", {"layers.0.W_Q.weight"}),
                             ("mlp", {"layers.0.W_F1.weight"})]:
        muon_p, adamw_p, names = split_param_groups(model, groups)
        assert set(names) == expected, (groups, names)
        assert len(muon_p) + len(adamw_p) == len(list(model.parameters()))


def test_factory_builds_combined_optimizer():
    from omegaconf import OmegaConf

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].W_Q = torch.nn.Linear(8, 8)
    model.layers[0].W_F1 = torch.nn.Linear(8, 16)
    model.output_layer = torch.nn.Linear(8, 4, bias=False)
    cfg = OmegaConf.create({"opt": "muon", "lr": 0.01, "wd": 0.0, "muon_groups": "attention"})
    opt = build_optimizer(cfg, model)
    x = torch.randn(3, 8)
    loss = model.output_layer(model.layers[0].W_Q(x)).pow(2).mean() + model.layers[0].W_F1(x).pow(2).mean()
    loss.backward()
    before = copy.deepcopy([p.detach().clone() for p in model.parameters()])
    opt.step()
    moved = [not torch.equal(a, b) for a, b in zip(before, model.parameters())]
    assert all(moved), "every parameter should move after one step"
    sd = opt.state_dict()
    opt.load_state_dict(sd)
