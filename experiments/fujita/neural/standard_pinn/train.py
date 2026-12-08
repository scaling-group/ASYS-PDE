"""Fujita PINN on the jaxpi recipe (the components of `baseline/standard_pinn/pinn.py`), with two
standard remedies from the literature that can be switched on one at a time.

    u_t = u_rr + (4/r) u_r + u^3,  r in [0, 5],  t in [0, t_f],  t_f = 0.020385594,
    u(r, 0) = 5 cos(pi r / 10),  u_r(0, t) = 0,  u(5, t) = 0.

Recipe items as in jaxpi's defaults (Wang et al. 2023, "An Expert's Guide to Training
Physics-informed Neural Networks"; github.com/PredictiveIntelligenceLab/jaxpi): random Fourier
embedding (dim 256), random weight factorization (mean 0.5, sd 0.1), 4 x 256 tanh Mlp; causal
residual weights (32 chunks, tol 1.0); grad-norm loss weights every 1,000 steps (momentum 0.9);
4,096 fresh uniform residual points per step; Adam 1e-3 decaying by 0.9 every 2,000 steps.
Inputs are r / 5 and t / t_f. None of the old `../strong/` machinery (supplied seed u_start,
sweep, best-of-8, L-BFGS, RAR-D, core points) is used.

Forms (`--variant`):

* ``std-plain``: u = N(r/5, t/t_f); loss = initial term + origin term (u_r = 0) + outer term
  (u = 0) + causally weighted plain residual u_t - u_rr - 4 u_r / r - u^3.
* ``std-norm``: as ``std-plain`` with the problem's normalized residual
  rho = residual / (|u_t| + |u_rr + 4 u_r / r| + |u^3|).
* ``free-norm``: u = 5 cos(pi r / 10) exp[(t / t_f) N((r/5)^2, t/t_f)], which holds the initial
  value, the outer zero and the origin symmetry exactly (hard constraints); loss = rho^2 only.

Remedies:

* ``--windows M`` time-marching (jaxpi's sota configurations; Wight & Zhao 2020,
  arXiv:2007.04542; Krishnapriyan et al. 2021, NeurIPS): [0, t_f] is cut into M equal windows,
  one network each, trained in order for steps / M steps each; window k starts from window
  k - 1's weights. For the std forms window k's initial term is window k - 1's prediction at
  its end on a 4,096-point grid; for free-norm the chain is exact,
  u = 5 cos(pi r/10) exp[sum_{j<k} N_j(r, t_{j+1}) + s N_k(r, t)], s = (t - t_k)/(t_{k+1} - t_k).
* ``--sampling rad`` residual-based adaptive distribution (Wu et al. 2023, CMAME 403, 115671):
  every 1,000 steps the 4,096 residual points are redrawn from 16,384 uniform candidates with
  probability proportional to |res| / mean|res| + 1 (k = 1, c = 1) and kept until the next draw.

States are saved at every evaluation (`--eval-every`) for a float64 readout after training
(`readout.py`); no reference data are opened here.

    python experiments/fujita/neural/standard_pinn/train.py --variant free-norm --steps 50000 --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "baseline/standard_pinn"))
from pinn import Network, TrainConfig, causal_residual_loss, derivative, train  # noqa: E402

R_MAX, T_F = 5.0, 0.020385594
K = math.pi / 10


class Field(torch.nn.Module):
    """u(r, t) for physical inputs (N, 2) = (r, t); the readout calls this in float64."""

    def __init__(self, variant: str, fourier_scale: float = 1.0, windows: int = 1, layers: int = 4,
                 width: int = 256):
        super().__init__()
        self.variant, self.windows = variant, windows
        self.nets = torch.nn.ModuleList(
            Network(2, arch="mlp", layers=layers, width=width, fourier={"dim": 256, "scale": fourier_scale},
                    fact={"mean": 0.5, "stddev": 0.1}) for _ in range(windows))
        self.register_buffer("bounds", torch.linspace(0, T_F, windows + 1), persistent=False)

    def window(self, t):
        return torch.clamp(torch.bucketize(t, self.bounds[1:-1], right=True), 0, self.windows - 1)

    def net(self, j, r, t):
        x = (r / R_MAX) ** 2 if self.variant == "free-norm" else r / R_MAX
        return self.nets[j](torch.cat([x, t / T_F], 1))

    def forward(self, rt):
        r, t = rt[:, :1], rt[:, 1:]
        k = self.window(t[:, 0])
        out = torch.zeros_like(r)
        for j in range(self.windows):
            if self.variant == "free-norm":
                idx = (k >= j).nonzero()[:, 0]
                if len(idx) == 0:
                    continue
                rj, tj, kj = r[idx], t[idx], k[idx]
                lo, hi = self.bounds[j], self.bounds[j + 1]
                after = (kj > j).unsqueeze(1)
                n = self.net(j, rj, torch.where(after, hi.expand_as(tj), tj))
                s = torch.where(after, torch.ones_like(tj), (tj - lo) / (hi - lo))
                out = out.index_put((idx,), s * n, accumulate=True)
            else:
                idx = (k == j).nonzero()[:, 0]
                if len(idx) == 0:
                    continue
                out = out.index_put((idx,), self.net(j, r[idx], t[idx]), accumulate=True)
        if self.variant == "free-norm":
            return 5 * torch.cos(K * r) * torch.exp(out)
        return out


def residual(model, rt, normalized: bool):
    u = model(rt)
    du = derivative(u, rt)
    ur, ut = du[:, :1], du[:, 1:]
    urr = derivative(ur, rt)[:, :1]
    r = rt[:, :1]
    safe = torch.where(r == 0, torch.ones_like(r), r)
    d = urr + 4 * torch.where(r == 0, urr, ur / safe)
    res = ut - d - u**3
    if normalized:
        res = res / (ut.abs() + d.abs() + (u**3).abs()).clamp_min(1e-12)
    return res


class Fujita:
    """One window [lo, hi] of the problem (the whole interval without time-marching)."""

    def __init__(self, model, variant: str, batch: int, chunks: int, tol: float, device: str, seed: int,
                 lo: float = 0.0, hi: float = T_F, sampling: str = "uniform", bc_points: int = 256,
                 val_points: int = 8192, save_dir: Path | None = None, step_offset: int = 0):
        self.variant, self.batch, self.chunks, self.tol, self.device = variant, batch, chunks, tol, device
        self.normalized = variant != "std-plain"
        self.lo, self.hi, self.sampling, self.bc_points = lo, hi, sampling, bc_points
        self.save_dir, self.step, self.step_offset = save_dir, 0, step_offset
        self.gen = torch.Generator(device=device).manual_seed(seed)
        if variant != "free-norm":
            r = torch.linspace(0, R_MAX, 256 if lo == 0 else 4096, device=device)
            self.ic = torch.stack([r, torch.full_like(r, lo)], 1)
            with torch.no_grad():
                self.u0 = (5 * torch.cos(K * r)).unsqueeze(1) if lo == 0 else model(self.ic).detach()
        val_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.val = torch.tensor([R_MAX, T_F], device=device) * torch.rand(val_points, 2, device=device,
                                                                          generator=val_gen)
        self.points = None

    def uniform(self, n):
        z = torch.rand(n, 2, device=self.device, generator=self.gen)
        return torch.stack([R_MAX * z[:, 0], self.lo + (self.hi - self.lo) * z[:, 1]], 1)

    def collocation(self, model, step):
        if self.sampling == "uniform":
            return self.uniform(self.batch)
        if self.points is None or step % 1000 == 0:
            pool = self.uniform(4 * self.batch)
            score = torch.cat([residual(model, c.clone().requires_grad_(True), self.normalized).abs().detach()
                               for c in pool.split(4096)])[:, 0]
            score = torch.nan_to_num(score, nan=0.0, posinf=0.0)  # overflowed candidates are not drawn
            p = score / score.mean().clamp_min(1e-30) + 1
            self.points = pool[torch.multinomial(p, self.batch, replacement=False, generator=self.gen)]
        return self.points

    def losses(self, model, step):
        self.step = step
        z = self.collocation(model, step).clone().requires_grad_(True)
        res, _ = causal_residual_loss(z[:, 1].detach(), residual(model, z, self.normalized), self.chunks, self.tol)
        out = {"res": res}
        if self.variant != "free-norm":
            t = self.lo + (self.hi - self.lo) * torch.rand(self.bc_points, 1, device=self.device, generator=self.gen)
            origin = torch.cat([torch.zeros_like(t), t], 1).requires_grad_(True)
            outer = torch.cat([torch.full_like(t, R_MAX), t], 1)
            out["ics"] = ((model(self.ic) - self.u0) ** 2).mean()
            out["bc0"] = (derivative(model(origin), origin)[:, :1] ** 2).mean()
            out["bc5"] = (model(outer) ** 2).mean()
        return out

    def evaluate(self, model):
        """Normalized and plain residuals on fixed fresh uniform points over the whole interval,
        and the field at the origin; saves the state (named by completed steps) for the readout."""
        if self.save_dir is not None:
            torch.save(model.state_dict(), self.save_dir / f"step{self.step_offset + self.step + 1:06d}.pt")
        rho = plain = 0.0
        for chunk in self.val.split(4096):
            chunk = chunk.clone().requires_grad_(True)
            rho += (residual(model, chunk, True) ** 2).sum().item()
            chunk = chunk.detach().clone().requires_grad_(True)
            plain += (residual(model, chunk, False) ** 2).sum().item()
        with torch.no_grad():
            t = torch.tensor([[0.0, 0.0], [0.0, 0.5 * T_F], [0.0, 0.9 * T_F], [0.0, 0.99 * T_F], [0.0, T_F]],
                             device=self.device)
            u_origin = model(t)[:, 0].tolist()
        return {"val_rho": rho / len(self.val), "val_plain": plain / len(self.val), "u_origin": u_origin}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["std-plain", "std-norm", "free-norm"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--windows", type=int, default=1)
    ap.add_argument("--sampling", default="uniform", choices=["uniform", "rad"])
    ap.add_argument("--causal-tol", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=5000)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Field(a.variant, a.fourier_scale, a.windows).to(device)
    save_dir = a.out / "states"
    save_dir.mkdir(parents=True, exist_ok=True)
    extra = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    per_window, t0, results = a.steps // a.windows, time.perf_counter(), []
    for k in range(a.windows):
        if k > 0:
            model.nets[k].load_state_dict(model.nets[k - 1].state_dict())
        for j, net in enumerate(model.nets):
            net.requires_grad_(j == k)
        lo, hi = float(model.bounds[k]), float(model.bounds[k + 1])
        problem = Fujita(model, a.variant, a.batch, chunks=32, tol=a.causal_tol, device=device, seed=a.seed + 1000 * k,
                         lo=lo, hi=hi, sampling=a.sampling, save_dir=save_dir, step_offset=k * per_window)
        cfg = TrainConfig(steps=per_window, log_every=a.log_every, eval_every=a.eval_every, seed=a.seed,
                          extra=dict(extra, window=k))
        results.append(train(problem, model, cfg, a.out / f"window{k}" if a.windows > 1 else a.out, device))
    model.requires_grad_(True)
    result = {"config": {"extra": extra}, "final": results[-1]["final"], "seconds": time.perf_counter() - t0,
              "parameters": sum(p.numel() for p in model.parameters()), "device": results[-1].get("device"),
              "max_memory_gb": max(r.get("max_memory_gb", 0) for r in results)}
    (a.out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
