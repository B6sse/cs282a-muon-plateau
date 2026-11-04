"""Our own implementation of Muon (Jordan et al., 2024).

THIS FILE IS DELIBERATELY INCOMPLETE. Fill in the three TODOs below, then run

    python -m pytest tests/test_muon.py -v

which compares every update against torch.optim.Muon on random matrices.
The whole optimizer is about 40 lines. Keep it readable: you will explain it
at the oral exam.

The algorithm, for one weight matrix W (rows x cols) with gradient G, written
exactly as torch.optim.Muon does it (so the test can compare the two):

  1. Momentum, exponential-moving-average form, with Nesterov look-ahead:
         B <- mu * B + (1 - mu) * G             (B is the running momentum buffer)
         U <- (1 - mu) * G + mu * B             (the direction to orthogonalize)
  2. Orthogonalize U with Newton-Schulz iterations. Writing U = S V^T (SVD), the
     goal is the matrix with the same singular vectors and all singular values
     equal to 1. The iteration approximates that without an SVD:
         X <- U / max(||U||_F, eps)             (so that all singular values are <= 1)
         repeat ns_steps times:
             A <- X X^T
             X <- a X + (b A + c A A) X          (a, b, c) = (3.4445, -4.7750, 2.0315)
     Work on the transposed matrix when rows > cols so that A stays small.
     (torch does this in bfloat16; we use float32, so results differ at the
     third decimal. The test allows for that.)
  3. Scale and apply:
         W <- W * (1 - lr * wd)                  (decoupled weight decay)
         W <- W - lr * sqrt(max(1, rows / cols)) * O
     The factor sqrt(max(1, rows/cols)) is the "original" learning-rate
     adjustment of Keller Jordan's implementation and torch's default.

Why this helps on a plateau (the hypothesis of our project): after step 2 every
singular direction of the update has the same size, so a direction with a tiny
gradient, such as the attention pattern that has not formed yet, moves as far per
step as the dominant directions. Adam scales each coordinate separately and does
not do this.

References:
  https://kellerjordan.github.io/posts/muon/
  torch/optim/_muon.py in PyTorch >= 2.9 (read it after writing yours).
"""
import math

import torch


def newton_schulz(U, ns_steps=5, eps=1e-7, coefficients=(3.4445, -4.7750, 2.0315)):
    """Return an approximately orthogonal matrix with U's singular vectors (works for rectangles)."""
    a, b, c = coefficients
    X = U.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    # TODO 1: normalize X so that its spectral norm is at most 1
    #         (divide by the Frobenius norm, clamped below at eps).
    raise NotImplementedError("TODO 1: normalize X")
    # TODO 2: run the quintic iteration ns_steps times:
    #         A = X @ X.T ; X = a * X + (b * A + c * (A @ A)) @ X
    raise NotImplementedError("TODO 2: Newton-Schulz iterations")
    if transposed:
        X = X.T
    return X.to(U.dtype)


class MuonOurs(torch.optim.Optimizer):
    """Muon for 2-D parameters only. Use AdamW for everything else (see optim/factory.py)."""

    def __init__(self, params, lr=0.02, weight_decay=0.0, momentum=0.95, ns_steps=5):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError("MuonOurs only handles 2-D weight matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, mu, ns = group["lr"], group["weight_decay"], group["momentum"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                G = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(G)
                B = state["momentum_buffer"]
                rows, cols = p.shape
                # TODO 3: (a) update B in place (B.lerp_(G, 1 - mu)) and form U = (1 - mu) G + mu B,
                #         (b) O = newton_schulz(U, ns),
                #         (c) apply decoupled weight decay p.mul_(1 - lr * wd), then
                #         (d) p.add_(O, alpha=-lr * math.sqrt(max(1, rows / cols))).
                raise NotImplementedError("TODO 3: the Muon update")
        return loss
