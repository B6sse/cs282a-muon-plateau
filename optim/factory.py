"""Builds the optimizer for a run.

Supported ``training.opt`` values:
  adam, sgd, adamw   -- as in the original code base (one group, all parameters)
  muon               -- torch.optim.Muon on hidden weight matrices, AdamW on the rest
  adamw_split        -- AdamW on everything, but with two learning rates: ``training.lr`` for
                        the hidden weight matrices and ``training.adamw_lr`` for the rest.
                        This is the Muon setup with the Muon update swapped for AdamW, so the
                        two differ only in the update rule of the hidden matrices. With both
                        rates equal it is the same as ``adamw``.

``training.muon_groups`` selects which hidden matrices Muon handles. The hidden matrices are
split into three groups:
  qk   -- query/key weights (W_Q, W_K)
  vo   -- value/output weights (W_V, W_out)
  mlp  -- MLP weights (W_F1, W_F2)
and the option is one of them, several joined by "+" (for example qk+mlp), or a short name:
  all        -- qk+vo+mlp   [default]
  attention  -- qk+vo
Hidden matrices outside the chosen groups go to AdamW.

Embeddings, biases, norms and the output layer are always trained with AdamW, as in
Jordan et al. (2024). ``training.lr`` is the Muon learning rate; the AdamW learning rate
for the remaining parameters is ``training.adamw_lr`` (defaults to ``training.lr``).
"""
import torch
from torch.optim import Adam, SGD, AdamW

QK_KEYS = ("W_Q", "W_K", "W_A", "Wq", "Wk")
VO_KEYS = ("W_V", "W_out", "Wv", "Wout")
ATTENTION_KEYS = QK_KEYS + VO_KEYS
MLP_KEYS = ("W_F1", "W_F2")
HIDDEN_GROUPS = ("qk", "vo", "mlp")
PARAM_GROUPS = HIDDEN_GROUPS + ("other",)  # every parameter belongs to exactly one of these


def classify_param(name, param):
    """Return 'attention', 'mlp' or 'other' for a named parameter."""
    if param.ndim != 2 or not name.startswith("layers."):
        return "other"  # embeddings, output layer, biases, norms, positional encodings
    module = name.split(".")[2]  # layers.<i>.<module>.weight
    if module in ATTENTION_KEYS:
        return "attention"
    if module in MLP_KEYS:
        return "mlp"
    return "other"


def param_group_of(name, param):
    """Return 'qk', 'vo', 'mlp' or 'other' for a named parameter (finer than classify_param)."""
    kind = classify_param(name, param)
    if kind != "attention":
        return kind
    return "qk" if name.split(".")[2] in QK_KEYS else "vo"


def parse_muon_groups(spec):
    """Turn the muon_groups option into a set of hidden groups, e.g. 'qk+mlp' -> {'qk', 'mlp'}."""
    spec = str(spec).strip().lower()
    if spec == "all":
        return set(HIDDEN_GROUPS)
    groups = set()
    for part in spec.split("+"):
        if part == "attention":
            groups.update(("qk", "vo"))
        elif part in HIDDEN_GROUPS:
            groups.add(part)
        else:
            raise ValueError(
                f"muon_groups must be all, attention, or a '+'-joined list of {HIDDEN_GROUPS}; got '{spec}'"
            )
    return groups


def split_param_groups(model, muon_groups="all"):
    """Split parameters into those Muon updates and those AdamW updates."""
    chosen = parse_muon_groups(muon_groups)
    muon_params, adamw_params, muon_names = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        use_muon = param_group_of(name, p) in chosen
        (muon_params if use_muon else adamw_params).append(p)
        if use_muon:
            muon_names.append(name)
    return muon_params, adamw_params, muon_names


class CombinedOptimizer(torch.optim.Optimizer):
    """Wraps several optimizers so the training loop can call step()/zero_grad() once.

    state_dict/load_state_dict delegate to the members, so checkpoints keep working.
    """

    def __init__(self, optimizers):
        self.optimizers = [o for o in optimizers if len(o.param_groups) > 0]
        params = [p for o in self.optimizers for g in o.param_groups for p in g["params"]]
        super().__init__(params, defaults={})
        # Expose the member groups so schedulers and logging code see real lrs.
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"members": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict):
        for o, s in zip(self.optimizers, state_dict["members"]):
            o.load_state_dict(s)


def build_optimizer(training_cfg, model):
    """Create the optimizer described by the ``training`` section of the Hydra config."""
    opt = str(training_cfg.opt).lower()
    lr = float(training_cfg.lr)
    wd = float(training_cfg.get("wd", 0.0))

    if opt == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "sgd":
        return SGD(model.parameters(), lr=lr, weight_decay=wd)
    if opt == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=wd)

    if opt == "adamw_split":
        groups = str(training_cfg.get("muon_groups", "all"))
        other_lr = float(training_cfg.get("adamw_lr") or lr)
        hidden_params, other_params, hidden_names = split_param_groups(model, groups)
        print(f"[optim] AdamW, two rates: lr={lr} on {len(hidden_params)} hidden matrices ({groups}): {hidden_names}")
        print(f"[optim] AdamW, two rates: lr={other_lr} on the {len(other_params)} remaining tensors")
        # The hidden matrices are the first group, so logged "lr" is theirs, as for Muon.
        return AdamW(
            [{"params": hidden_params, "lr": lr}, {"params": other_params, "lr": other_lr}],
            lr=lr,
            weight_decay=wd,
        )

    if opt == "muon":
        muon_groups = str(training_cfg.get("muon_groups", "all"))
        adamw_lr = float(training_cfg.get("adamw_lr") or lr)
        momentum = float(training_cfg.get("muon_momentum", 0.95))
        ns_steps = int(training_cfg.get("muon_ns_steps", 5))
        muon_params, adamw_params, muon_names = split_param_groups(model, muon_groups)
        print(f"[optim] Muon ({opt}, groups={muon_groups}) on {len(muon_params)} matrices: {muon_names}")
        print(f"[optim] AdamW on {len(adamw_params)} remaining tensors, lr={adamw_lr}")
        muon = torch.optim.Muon(
            muon_params, lr=lr, weight_decay=wd, momentum=momentum, nesterov=True, ns_steps=ns_steps
        )
        adamw = AdamW(adamw_params, lr=adamw_lr, weight_decay=wd)
        return CombinedOptimizer([muon, adamw])

    raise ValueError(f"Unknown optimizer '{training_cfg.opt}'")
