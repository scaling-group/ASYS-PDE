"""Implementation check: jaxpi's 1D Allen–Cahn benchmark with the same recipe.

    u_t - 1e-4 u_xx + 5 u^3 - 5 u = 0,  x in [-1, 1], t in [0, 1], periodic in x,
    u(0, x) = x^2 cos(pi x).

Reference: `allen_cahn.mat` from jaxpi `examples/allen_cahn/data/` (201 times x 512 points).
jaxpi `configs/default.py` reports a relative L2 error of 5.84e-4 after 200k steps; this
script only has to reach that order to show the PyTorch port is right.

    python baseline/standard_pinn/allen_cahn_1d.py --data allen_cahn.mat --steps 200000 --out runs/ac1d
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.io
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinn import PI, Network, TrainConfig, causal_residual_loss, derivative, relative_l2, train  # noqa: E402


class AllenCahn1D:
    def __init__(self, data: Path, batch: int, chunks: int, tol: float, causal: bool, device: str,
                 seed: int):
        d = scipy.io.loadmat(data)
        self.u_ref = torch.tensor(d["usol"], dtype=torch.float32, device=device)  # (nt, nx)
        self.t = torch.tensor(d["t"].ravel(), dtype=torch.float32, device=device)
        self.x = torch.tensor(d["x"].ravel(), dtype=torch.float32, device=device)
        self.ic = torch.stack([torch.full_like(self.x, self.t[0]), self.x], dim=1)
        self.lo = torch.tensor([self.t[0], self.x[0]], device=device)
        self.hi = torch.tensor([self.t[-1], self.x[-1]], device=device)
        tt, xx = torch.meshgrid(self.t, self.x, indexing="ij")
        self.grid = torch.stack([tt.ravel(), xx.ravel()], dim=1)
        self.batch, self.chunks, self.tol, self.causal = batch, chunks, tol, causal
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def losses(self, model, step):
        z = self.lo + (self.hi - self.lo) * torch.rand(self.batch, 2, device=self.lo.device,
                                                        generator=self.gen)
        z.requires_grad_(True)
        u = model(z)
        du = derivative(u, z)
        u_t, u_x = du[:, :1], du[:, 1:]
        u_xx = derivative(u_x, z)[:, 1:]
        r = u_t + 5 * u**3 - 5 * u - 1e-4 * u_xx
        if self.causal:
            res, _ = causal_residual_loss(z[:, 0].detach(), r, self.chunks, self.tol)
        else:
            res = (r**2).mean()
        ics = ((model(self.ic).squeeze(-1) - self.u_ref[0]) ** 2).mean()
        return {"ics": ics, "res": res}

    @torch.no_grad()
    def evaluate(self, model):
        pred = torch.cat([model(c) for c in self.grid.split(32768)]).reshape(self.u_ref.shape)
        return {"rel_l2": relative_l2(pred, self.u_ref)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--arch", default="mlp", choices=["mlp", "modified_mlp"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--weighting", default="grad_norm", choices=["grad_norm", "none"])
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls (Ampere)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the network")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=5000)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    torch.backends.cudnn.allow_tf32 = a.tf32
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Network(2, arch=a.arch, layers=a.layers, width=a.width, periodic={1: PI},
                  fourier={"dim": 256, "scale": a.fourier_scale},
                  fact={"mean": 0.5, "stddev": 0.1})
    model = torch.compile(net) if a.compile else net
    problem = AllenCahn1D(a.data, a.batch, chunks=32, tol=1.0, causal=not a.no_causal,
                          device=device, seed=a.seed)
    cfg = TrainConfig(steps=a.steps, weighting=a.weighting, log_every=a.log_every,
                      eval_every=a.eval_every, seed=a.seed, extra=vars(a) | {
                          "data": str(a.data), "out": str(a.out)})
    result = train(problem, model, cfg, a.out, device)
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
