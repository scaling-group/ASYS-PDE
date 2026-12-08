"""Periodic NLS with the jaxpi-recipe PINN (`baseline/standard_pinn/pinn.py`), for the appendix
comparison: one network per box width, trained directly on that width.

The problem (`../../problem.py`): h = u + i v on the periodic box x in [-L, L], t in [0, pi/2],

    i h_t + h_xx / 2 + |h|^2 h = 0,  h(x, 0) = 2 sech(x)  (periodic extension),

the setting of Raissi, Perdikaris & Karniadakis (2019, J. Comput. Phys. 378, 686), whose PINN
example is the width L = 5. Real and imaginary parts:

    -v_t + u_xx / 2 + (u^2 + v^2) u = 0,   u_t + v_xx / 2 + (u^2 + v^2) v = 0.

Recipe as the Allen–Cahn baseline (jaxpi's Allen–Cahn default): periodic embedding of x
(period 2L, so periodicity holds exactly), random Fourier embedding (dim 256, scale 1), random
weight factorization (mean 0.5, sd 0.1), 4 x 256 tanh Mlp of (x/L, t/T) with two outputs;
loss = initial term on 512 fixed points + causally weighted residual (32 chunks, tol 1.0, on
|res|^2 summed over the two parts); grad-norm weights every 1,000 steps (momentum 0.9); 4,096
fresh uniform points per step; Adam 1e-3 decaying by 0.9 every 2,000 steps; float32.

    python experiments/nonlinear_schrodinger/neural/standard_pinn/train.py --width 5 --steps 200000 --out OUT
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
from pinn import PI, Network, TrainConfig, causal_residual_loss, derivative, train  # noqa: E402

T_MAX = math.pi / 2


class Field(torch.nn.Module):
    """(u, v)(x, t) on one box; accepts (N, 2) = (x, t) or (N, 3) = (x, t, L) as the shared readout
    passes (L must equal the trained width)."""

    def __init__(self, width: float, fourier_scale: float = 1.0, layers: int = 4, hidden: int = 256):
        super().__init__()
        self.width = width
        self.net = Network(2, arch="mlp", layers=layers, width=hidden, periodic={0: PI},
                           fourier={"dim": 256, "scale": fourier_scale}, fact={"mean": 0.5, "stddev": 0.1},
                           out_dim=2)

    def forward(self, p):
        if p.shape[1] == 3 and not torch.all(p[:, 2] == self.width):
            raise ValueError("field evaluated on a box width it was not trained on")
        return self.net(torch.cat([p[:, :1] / self.width, p[:, 1:2] / T_MAX], 1))


def residual(model, xt):
    uv = model(xt)
    u, v = uv[:, :1], uv[:, 1:]
    du, dv = derivative(u, xt), derivative(v, xt)
    uxx, vxx = derivative(du[:, :1], xt)[:, :1], derivative(dv[:, :1], xt)[:, :1]
    q = u.square() + v.square()
    return torch.cat([-dv[:, 1:] + 0.5 * uxx + q * u, du[:, 1:] + 0.5 * vxx + q * v], 1)


class NLS:
    def __init__(self, width: float, batch: int, device: str, seed: int, ic_points: int = 512,
                 val_points: int = 8192):
        self.width, self.batch, self.device = width, batch, device
        x = torch.linspace(-width, width, ic_points + 1, device=device)[:-1]
        self.ic = torch.stack([x, torch.zeros_like(x)], 1)
        self.h0 = torch.stack([2 / torch.cosh(x), torch.zeros_like(x)], 1)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        val_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.val = self.sample(val_points, val_gen)

    def sample(self, n, gen):
        z = torch.rand(n, 2, device=self.device, generator=gen)
        return torch.stack([self.width * (2 * z[:, 0] - 1), T_MAX * z[:, 1]], 1)

    def losses(self, model, step):
        z = self.sample(self.batch, self.gen).requires_grad_(True)
        r = residual(model, z).norm(dim=1)  # |res|; norm has a zero (not NaN) gradient at a zero residual
        res, _ = causal_residual_loss(z[:, 1].detach(), r, 32, 1.0)
        return {"ics": (model(self.ic) - self.h0).square().mean(), "res": res}

    def evaluate(self, model):
        """Selection quantity: mean |residual|^2 on fixed fresh uniform points."""
        total = 0.0
        for chunk in self.val.split(4096):
            total += residual(model, chunk.clone().requires_grad_(True)).square().sum().item()
        return {"val_res": total / len(self.val)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=10000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TrainConfig(steps=a.steps, log_every=a.log_every, eval_every=a.eval_every, seed=a.seed,
                      extra={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
    result = train(NLS(a.width, a.batch, device, a.seed), Field(a.width, a.fourier_scale), cfg, a.out, device)
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
