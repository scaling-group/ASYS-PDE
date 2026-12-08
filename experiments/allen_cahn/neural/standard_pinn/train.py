"""Allen–Cahn 2D PINN baseline on the jaxpi recipe (`examples/allen_cahn/configs/default.py`).

    u_t = 0.04^2 (u_xx + u_yy) + u - u^3,  (x, y) in [-1, 1]^2 periodic, t in [0, 8],
    u(x, y, 0) = the two-disc union of `../sources/official14/problem.py`.

The network starts from nothing but the static initial field, as ASYS does: there is no
outer window and no initial-velocity scaffold. Recipe items, all as in jaxpi's 1D
Allen–Cahn default: periodic embedding of x and y (angular frequency pi), random Fourier
embedding (dim 256, scale 1 or 2), random weight factorization (mean 0.5, sd 0.1), 4 x 256
tanh Mlp or ModifiedMlp; loss = initial-condition term + causally weighted residual (32
chunks, tol 1.0); grad-norm loss weights every 1,000 steps (momentum 0.9); 4,096 fresh
uniform residual points per step; Adam 1e-3 decaying by 0.9 every 2,000 steps; 200k steps.

Time enters the network as t / 8, so the time input spans [0, 1] as in the 1D benchmark;
the residual uses the chain rule. The initial term uses a fixed 128 x 128 periodic grid
(jaxpi uses its fixed reference grid). Selection uses the mean squared residual on 65,536
fresh uniform points drawn from a separate seed; no reference field enters training.

    python experiments/allen_cahn/neural/standard_pinn/train.py --out runs/ac2d/mlp-s1-seed0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "baseline/standard_pinn"))
from pinn import PI, Network, TrainConfig, causal_residual_loss, derivative, train  # noqa: E402

EPS, T_END = 0.04, 8.0
DISCS = ((-0.15, 0.02, 0.22), (0.18, -0.03, 0.18))


def initial_condition(x, y, floor=1e-12):
    """Same field as `../sources/official14/problem.py` (regularizer 1e-12, as the 1e-12 bank)."""
    a, b = (torch.tanh((r - torch.sqrt((x - cx) ** 2 + (y - cy) ** 2 + floor)) / (2**0.5 * EPS))
            for cx, cy, r in DISCS)
    return (a + b + 1 - a * b) / 2


class Field(torch.nn.Module):
    """u(x, y, t) for physical inputs (x, y, t); the readout calls this in float64."""

    def __init__(self, arch: str, fourier_scale: float, layers: int = 4, width: int = 256):
        super().__init__()
        self.net = Network(3, arch=arch, layers=layers, width=width, periodic={0: PI, 1: PI},
                           fourier={"dim": 256, "scale": fourier_scale},
                           fact={"mean": 0.5, "stddev": 0.1})

    def forward(self, xyt):
        return self.net(torch.cat([xyt[:, :2], xyt[:, 2:] / T_END], dim=1))


def residual(model, xyt):
    u = model(xyt)
    du = derivative(u, xyt)
    lap = derivative(du[:, :1], xyt)[:, :1] + derivative(du[:, 1:2], xyt)[:, 1:2]
    return du[:, 2:] - EPS**2 * lap - u + u**3


class AllenCahn2D:
    def __init__(self, batch: int, chunks: int, tol: float, device: str, seed: int,
                 ic_grid: int = 128, val_points: int = 65536):
        self.batch, self.chunks, self.tol, self.device = batch, chunks, tol, device
        axis = -1 + 2 * torch.arange(ic_grid, device=device) / ic_grid
        xx, yy = torch.meshgrid(axis, axis, indexing="ij")
        self.ic = torch.stack([xx.ravel(), yy.ravel(), torch.zeros_like(xx.ravel())], 1)
        self.u0 = initial_condition(self.ic[:, :1].double(), self.ic[:, 1:2].double()).float()
        self.lo = torch.tensor([-1.0, -1.0, 0.0], device=device)
        self.span = torch.tensor([2.0, 2.0, T_END], device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        val_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.val = self.lo + self.span * torch.rand(val_points, 3, device=device, generator=val_gen)

    def losses(self, model, step):
        z = self.lo + self.span * torch.rand(self.batch, 3, device=self.device, generator=self.gen)
        z.requires_grad_(True)
        r = residual(model, z)
        res, _ = causal_residual_loss(z[:, 2].detach(), r, self.chunks, self.tol)
        ics = ((model(self.ic) - self.u0) ** 2).mean()
        return {"ics": ics, "res": res}

    def evaluate(self, model):
        """Selection quantities only: plain residual on fresh points and the initial misfit."""
        total = 0.0
        for chunk in self.val.split(8192):
            chunk = chunk.clone().requires_grad_(True)
            total += (residual(model, chunk) ** 2).sum().item()
        with torch.no_grad():
            ic = ((model(self.ic) - self.u0) ** 2).mean().item()
        return {"val_res": total / len(self.val), "val_ics": ic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--arch", default="mlp", choices=["mlp", "modified_mlp"])
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=10000)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.backends.cudnn.allow_tf32 = a.tf32
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    field = Field(a.arch, a.fourier_scale)
    model = torch.compile(field) if a.compile else field
    problem = AllenCahn2D(a.batch, chunks=32, tol=1.0, device=device, seed=a.seed)
    cfg = TrainConfig(steps=a.steps, log_every=a.log_every, eval_every=a.eval_every, seed=a.seed,
                      extra={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
    result = train(problem, model, cfg, a.out, device)
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
