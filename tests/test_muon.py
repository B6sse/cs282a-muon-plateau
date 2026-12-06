"""Checks the code we added around torch.optim.Muon: which parameters go to Muon and which to
AdamW, and that the combined optimizer steps every parameter and can be checkpointed.

Run:  python -m pytest tests/test_muon.py -v
"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optim.factory import (  # noqa: E402
    build_optimizer,
    param_group_of,
    parse_muon_groups,
    split_param_groups,
)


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


def _layer_model():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    for name, shape in [("W_Q", (8, 8)), ("W_K", (8, 8)), ("W_V", (8, 8)), ("W_out", (8, 8)),
                        ("W_F1", (8, 16)), ("W_F2", (16, 8))]:
        setattr(model.layers[0], name, torch.nn.Linear(*shape))
    model.embedding = torch.nn.Linear(4, 8)
    model.output_layer = torch.nn.Linear(8, 4, bias=False)
    return model


def test_every_parameter_has_one_group():
    model = _layer_model()
    groups = {name: param_group_of(name, p) for name, p in model.named_parameters()}
    assert groups["layers.0.W_Q.weight"] == groups["layers.0.W_K.weight"] == "qk"
    assert groups["layers.0.W_V.weight"] == groups["layers.0.W_out.weight"] == "vo"
    assert groups["layers.0.W_F1.weight"] == groups["layers.0.W_F2.weight"] == "mlp"
    # biases, the embedding and the output layer are never given to Muon
    assert groups["layers.0.W_Q.bias"] == groups["embedding.weight"] == groups["output_layer.weight"] == "other"


def test_muon_group_subsets():
    assert parse_muon_groups("all") == {"qk", "vo", "mlp"}
    assert parse_muon_groups("attention") == {"qk", "vo"}
    assert parse_muon_groups("qk+mlp") == {"qk", "mlp"}
    model = _layer_model()
    for spec, expected in [("qk", {"W_Q", "W_K"}), ("vo", {"W_V", "W_out"}),
                           ("vo+mlp", {"W_V", "W_out", "W_F1", "W_F2"})]:
        muon_p, adamw_p, names = split_param_groups(model, spec)
        assert {n.split(".")[2] for n in names} == expected, (spec, names)
        assert len(muon_p) + len(adamw_p) == len(list(model.parameters()))
    try:
        parse_muon_groups("qk+typo")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown group name should be rejected")


def test_adam_with_two_rates():
    from omegaconf import OmegaConf

    torch.manual_seed(0)
    model = _layer_model()
    cfg = OmegaConf.create({"opt": "adamw_split", "lr": 0.01, "adamw_lr": 0.001, "wd": 0.0, "muon_groups": "all"})
    opt = build_optimizer(cfg, model)
    assert isinstance(opt, torch.optim.AdamW) and [g["lr"] for g in opt.param_groups] == [0.01, 0.001]
    hidden = {id(p) for p in opt.param_groups[0]["params"]}
    assert hidden == {id(p) for n, p in model.named_parameters() if param_group_of(n, p) != "other"}
    assert len(hidden) + len(opt.param_groups[1]["params"]) == len(list(model.parameters()))

    # with both rates equal it must take exactly the same steps as plain AdamW
    def three_steps(opt_name):
        torch.manual_seed(1)
        m = _layer_model()
        o = build_optimizer(OmegaConf.create({"opt": opt_name, "lr": 0.01, "adamw_lr": 0.01, "wd": 0.0}), m)
        x = torch.randn(5, 8)
        for _ in range(3):
            o.zero_grad()
            h = m.layers[0].W_out(m.layers[0].W_V(m.layers[0].W_Q(x) + m.layers[0].W_K(x)))
            loss = m.output_layer(m.layers[0].W_F2(m.layers[0].W_F1(h))).pow(2).mean() + m.embedding.weight.pow(2).mean()
            loss.backward()
            o.step()
        return [p.detach().clone() for p in m.parameters()]

    for a, b in zip(three_steps("adamw"), three_steps("adamw_split")):
        assert torch.equal(a, b)
