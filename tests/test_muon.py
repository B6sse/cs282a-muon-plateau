"""Checks the code we added around torch.optim.Muon: which parameters go to Muon and which to
AdamW, and that the combined optimizer steps every parameter and can be checkpointed.

Run:  python -m pytest tests/test_muon.py -v
"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optim.factory import build_optimizer, split_param_groups  # noqa: E402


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
