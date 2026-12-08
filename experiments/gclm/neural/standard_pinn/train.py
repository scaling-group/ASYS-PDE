"""gCLM similarity profile with the same jaxpi-recipe PINN as the Allen–Cahn and Fujita runs
(the components of `baseline/standard_pinn/pinn.py`), for a like-for-like comparison.

The profile f (odd, real line, a = 0.25) and the exponent beta satisfy

    f + beta y f_y + a lambda V f_y - lambda g f = 0,  g = -H[f],  V' = g,  lambda = (1 + beta)/(1 - a),

with the gauges f(0) = 0, f'(0) = 1, g(0) = 1 (`configs/eve/application/asys-gclm-profile`).
The equation terms, the Hilbert transform and V come from the shared differentiable operators
(`baseline/gclm/kernel/operators.py`: `terms`, 256 Gauss–Legendre nodes, reciprocal split).

Network, as the old end-to-end PINN (`baseline/gclm/pinn/model.py`) and so using the problem's
supplied power-law envelope (a supplied prior; reported as such):

    h(x) = x exp(-(1 + 1/beta)/2 log(1 + x^2) + N(log(1 + x^2) / 14)),  beta = exp(theta),

with N the jaxpi network: random Fourier embedding (dim 256, scale 1), random weight
factorization (mean 0.5, sd 0.1), 4 x 256 tanh Mlp, standard (not zero) output initialization.
The input is even in x, so h is exactly odd with h(0) = 0; a plain network without the
envelope cannot carry the algebraic tail the nonlocal integrals need.

Recipe items: loss = mean relative residual (as `operators.losses`) + gauge term
f(0)^2 + (f'(0) - 1)^2 + (g(0) - 1)^2, balanced by grad-norm weights every 1,000 steps
(momentum 0.9); fresh collocation points every step, uniform in log radius over
[-9, 9] (x from 1.2e-4 to 8.1e3; the readout grid is 1e-3 to 1e3); Adam 1e-3 decaying by 0.9
every 2,000 steps. There is no time axis, so no causal weights. The network runs in float32
and the quadrature in float64 (reciprocal nodes reach 1/u^2 ~ 1e38).

    python experiments/gclm/neural/standard_pinn/train.py --steps 200000 --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "baseline/standard_pinn"))
sys.path.insert(0, str(ROOT / "baseline/gclm/kernel"))
from operators import Operators, terms  # noqa: E402
from pinn import Network, TrainConfig, train  # noqa: E402

A = 0.25
LOG_RANGE = 9.0
INPUT_SCALE = 14.0


class Raw(torch.nn.Module):
    """Raw odd profile h(x) of any shape (float64 in, float64 out); `beta()` as the kernel expects."""

    def __init__(self, fourier_scale: float = 1.0, layers: int = 4, width: int = 256):
        super().__init__()
        self.net = Network(1, arch="mlp", layers=layers, width=width,
                           fourier={"dim": 256, "scale": fourier_scale}, fact={"mean": 0.5, "stddev": 0.1})
        self.log_beta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))

    def beta(self):
        return self.log_beta.exp()

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, 1).to(torch.float64)
        logr = torch.log1p(x.square())
        dtype = next(self.net.parameters()).dtype
        n = self.net((logr / INPUT_SCALE).to(dtype)).to(torch.float64)
        return (x * torch.exp(-(1 + 1 / self.beta()) / 2 * logr + n)).reshape(shape)


def operators_on(device, nodes=256):
    ops = Operators(nodes=nodes)
    ops.u, ops.w = ops.u.to(device), ops.w.to(device)
    return ops


def gauges(model, ops, device):
    zero = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True)
    value = model(zero)
    slope = torch.autograd.grad(value.sum(), zero, create_graph=True)[0]
    return value.square().sum() + (slope - 1).square().sum() + (ops.center(model) - 1).square()


def relative_residual(model, y, ops, create_graph=True):
    pieces = terms(model, model.beta(), y, ops, A, create_graph=create_graph)
    return pieces.sum(0) ** 2 / (pieces**2).sum(0).clamp_min(1e-28)


class GCLM:
    def __init__(self, batch: int, device: str, seed: int, val_points: int = 2048):
        self.batch, self.device = batch, device
        self.ops = operators_on(device)
        self.val_ops = operators_on(device, 512)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        val_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.val = torch.exp(LOG_RANGE * (2 * torch.rand(val_points, device=device, generator=val_gen,
                                                         dtype=torch.float64) - 1))

    def losses(self, model, step):
        y = torch.exp(LOG_RANGE * (2 * torch.rand(self.batch, device=self.device, generator=self.gen,
                                                  dtype=torch.float64) - 1))
        return {"res": relative_residual(model, y, self.ops).mean().float(),
                "gauge": gauges(model, self.ops, self.device).float()}

    def evaluate(self, model):
        """Selection quantities: relative residual on fixed fresh points with 512 nodes; gauges; beta."""
        total = 0.0
        for chunk in self.val.split(512):
            total += relative_residual(model, chunk, self.val_ops, create_graph=False).sum().item()
        return {"val_res": total / len(self.val), "val_gauge": gauges(model, self.val_ops, self.device).item(),
                "beta": model.beta().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=5000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Raw(a.fourier_scale)
    problem = GCLM(a.batch, device, a.seed)
    cfg = TrainConfig(steps=a.steps, log_every=a.log_every, eval_every=a.eval_every, seed=a.seed,
                      extra={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
    result = train(problem, model, cfg, a.out, device)
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
