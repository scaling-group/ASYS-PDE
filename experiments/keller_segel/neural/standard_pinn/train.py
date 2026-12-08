"""Radial Keller–Segel density with the jaxpi-recipe PINN (`baseline/standard_pinn/pinn.py`), for the
appendix comparison.

The problem (`../../problem.py`): parabolic–elliptic Keller–Segel in two dimensions, radial,

    u_t = u_rr + u_r / r + (u_r / r) m + u^2,  m(r, t) = integral_0^r u(s, t) s ds,

on r in [0, 30], t in [0, 0.86652] (0.9 of the approximate blow-up time 0.9628), with
u(r, 0) = 9.5 exp(-r^2) (radial mass 4.75, above the critical 4). The chemotactic term is nonlocal in u;
the PINN works with the cumulative mass m instead, the standard radial reformulation
(Jäger & Luckhaus 1992, Trans. AMS 329), where the equation is local:

    m_t = m_rr - m_r / r + m m_r / r,  m(r, 0) = 4.75 (1 - exp(-r^2)),  m(0, t) = 0,  m(30, t) = 4.75,

and the density is u = m_r / r (u(0, t) = m_rr(0, t)). The density then needs two derivatives of
the fitted m, which amplifies small errors in m near the origin.

``--form uc`` instead fits the PDE unknowns directly, the default PINN setup (Raissi, Perdikaris &
Karniadakis 2019, J. Comput. Phys. 378): one network with two outputs (u, c), c the chemical
potential of the parabolic-elliptic system u_t = Lap u - div(u grad c), -Lap c = u (radial Lap
f = f_rr + f_r / r), so

    R_u = u_t - Lap u + u_r c_r + u Lap c,   R_c = Lap c + u,

with u(r, 0) = 9.5 exp(-r^2), u_r = c_r = 0 at r = 0 and u = c = 0 at r = 30 (c is fixed up to a
constant; this picks the Dirichlet potential, whose gradient c_r = -m / r is the one in the
problem). The causal weights act on |R|^2 = R_u^2 + R_c^2.

``--form uc-even`` is the same with the origin symmetry built in: the network sees (r/30)^2, so u and
c are even in r and u_r = c_r = 0 at r = 0 hold exactly (hard constraint; Lagaris, Likas & Fotiadis
1998, IEEE TNN 9) and the origin term is dropped. With ``uc`` that term is met to round-off within
a few thousand steps, after which its grad-norm weight (mean gradient norm over its own) grows
without bound (1e21 by 50k steps) and the network saturates.

Recipe as the other problems: random Fourier embedding (dim 256, scale 1), random weight
factorization (mean 0.5, sd 0.1), 4 x 256 tanh Mlp of (r/30, t/T); loss = initial term + the two
boundary terms + causally weighted residual (32 chunks, tol 1.0); grad-norm weights every 1,000
steps (momentum 0.9); 4,096 fresh uniform points per step; Adam 1e-3 decaying by 0.9 every 2,000
steps. ``--sampling rad`` switches on residual-based adaptive sampling (Wu et al. 2023, CMAME 403,
115671) as in the Fujita runs. States are saved at every evaluation for the readout.

    python experiments/keller_segel/neural/standard_pinn/train.py --steps 200000 --out OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "baseline/standard_pinn"))
from pinn import Network, TrainConfig, causal_residual_loss, derivative, train  # noqa: E402

R_MAX, T_END, MASS = 30.0, 0.86652, 4.75


class UC(torch.nn.Module):
    """(u, c)(r, t) for physical inputs (N, 2) = (r, t); ``even`` feeds (r/30)^2 instead of r/30."""

    def __init__(self, fourier_scale: float = 1.0, layers: int = 4, width: int = 256, even: bool = False):
        super().__init__()
        self.even = even
        self.net = Network(2, arch="mlp", layers=layers, width=width, fourier={"dim": 256, "scale": fourier_scale},
                           fact={"mean": 0.5, "stddev": 0.1}, out_dim=2)

    def forward(self, rt):
        r = rt[:, :1] / R_MAX
        return self.net(torch.cat([r * r if self.even else r, rt[:, 1:] / T_END], 1))


def residual_uc(model, rt):
    uc = model(rt)
    u, c = uc[:, :1], uc[:, 1:]
    du, dc = derivative(u, rt), derivative(c, rt)
    urr, crr = derivative(du[:, :1], rt)[:, :1], derivative(dc[:, :1], rt)[:, :1]
    r = rt[:, :1].clamp_min(1e-6)
    lap_u, lap_c = urr + du[:, :1] / r, crr + dc[:, :1] / r
    return torch.cat([du[:, 1:] - lap_u + du[:, :1] * dc[:, :1] + u * lap_c, lap_c + u], 1)


def make_model(form: str, fourier_scale: float):
    return UC(fourier_scale, even=form == "uc-even") if form.startswith("uc") else Mass(fourier_scale)


def density_of(form: str, model, rt):
    if form.startswith("uc"):
        with torch.no_grad():
            return model(rt)[:, :1]
    return density(model, rt)


class Mass(torch.nn.Module):
    """m(r, t) for physical inputs (N, 2) = (r, t)."""

    def __init__(self, fourier_scale: float = 1.0, layers: int = 4, width: int = 256):
        super().__init__()
        self.net = Network(2, arch="mlp", layers=layers, width=width, fourier={"dim": 256, "scale": fourier_scale},
                           fact={"mean": 0.5, "stddev": 0.1})

    def forward(self, rt):
        return self.net(torch.cat([rt[:, :1] / R_MAX, rt[:, 1:] / T_END], 1))


def residual(model, rt):
    m = model(rt)
    dm = derivative(m, rt)
    mr, mt = dm[:, :1], dm[:, 1:]
    mrr = derivative(mr, rt)[:, :1]
    r = rt[:, :1].clamp_min(1e-6)
    return mt - mrr + mr / r - m * mr / r


def density(model, rt):
    """u = m_r / r, with u = m_rr at r = 0."""
    rt = rt.detach().clone().requires_grad_(True)
    mr = derivative(model(rt), rt, create_graph=True)[:, :1]
    mrr = derivative(mr, rt, create_graph=False)[:, :1]
    r = rt[:, :1]
    return torch.where(r > 0, mr / torch.where(r > 0, r, torch.ones_like(r)), mrr).detach()


class KellerSegel:
    def __init__(self, batch: int, chunks: int, tol: float, device: str, seed: int, sampling: str = "uniform", form: str = "mass",
                 ic_points: int = 1024, bc_points: int = 256, val_points: int = 8192, save_dir: Path | None = None):
        self.batch, self.chunks, self.tol, self.device, self.sampling = batch, chunks, tol, device, sampling
        self.bc_points, self.save_dir, self.step, self.form = bc_points, save_dir, 0, form
        r = torch.linspace(0, R_MAX, ic_points, device=device)
        self.ic = torch.stack([r, torch.zeros_like(r)], 1)
        self.m0 = (MASS * (1 - torch.exp(-r**2))).unsqueeze(1)
        self.u0 = (2 * MASS * torch.exp(-r**2)).unsqueeze(1)
        self.span = torch.tensor([R_MAX, T_END], device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        val_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
        self.val = self.span * torch.rand(val_points, 2, device=device, generator=val_gen)
        self.points = None

    def collocation(self, model, step):
        uniform = lambda n: self.span * torch.rand(n, 2, device=self.device, generator=self.gen)  # noqa: E731
        if self.sampling == "uniform":
            return uniform(self.batch)
        if self.points is None or step % 1000 == 0:
            pool = uniform(4 * self.batch)
            score = torch.cat([self.residual(model, c.clone().requires_grad_(True)).norm(dim=1).detach()
                               for c in pool.split(4096)])
            score = torch.nan_to_num(score, nan=0.0, posinf=0.0)
            p = score / score.mean().clamp_min(1e-30) + 1
            self.points = pool[torch.multinomial(p, self.batch, replacement=False, generator=self.gen)]
        return self.points

    def residual(self, model, rt):
        return residual_uc(model, rt) if self.form.startswith("uc") else residual(model, rt)

    def losses(self, model, step):
        self.step = step
        z = self.collocation(model, step).clone().requires_grad_(True)
        res, _ = causal_residual_loss(z[:, 1].detach(), self.residual(model, z).norm(dim=1), self.chunks, self.tol)
        t = T_END * torch.rand(self.bc_points, 1, device=self.device, generator=self.gen)
        if self.form.startswith("uc"):
            out = {"res": res, "ics": ((model(self.ic)[:, :1] - self.u0) ** 2).mean(),
                   "bcR": (model(torch.cat([torch.full_like(t, R_MAX), t], 1)) ** 2).sum(1).mean()}
            if self.form == "uc":
                origin = torch.cat([torch.zeros_like(t), t], 1).requires_grad_(True)
                uc0 = model(origin)
                slopes = torch.cat([derivative(uc0[:, k:k + 1], origin)[:, :1] for k in range(2)], 1)
                out["bc0"] = (slopes ** 2).sum(1).mean()
            return out
        return {"res": res, "ics": ((model(self.ic) - self.m0) ** 2).mean(),
                "bc0": (model(torch.cat([torch.zeros_like(t), t], 1)) ** 2).mean(),
                "bcR": ((model(torch.cat([torch.full_like(t, R_MAX), t], 1)) - MASS) ** 2).mean()}

    def evaluate(self, model):
        """Selection quantity: mean squared residual on fixed fresh uniform points; density at the origin."""
        if self.save_dir is not None:
            torch.save(model.state_dict(), self.save_dir / f"step{self.step + 1:06d}.pt")
        total = 0.0
        for chunk in self.val.split(4096):
            total += (self.residual(model, chunk.clone().requires_grad_(True)) ** 2).sum().item()
        t = torch.tensor([[0.0, 0.0], [0.0, 0.5 * T_END], [0.0, 0.9 * T_END], [0.0, T_END]], device=self.device)
        return {"val_res": total / len(self.val), "u_origin": density_of(self.form, model, t)[:, 0].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--fourier-scale", type=float, default=1.0)
    ap.add_argument("--sampling", default="uniform", choices=["uniform", "rad"])
    ap.add_argument("--form", default="uc-even", choices=["mass", "uc", "uc-even"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=20000)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = a.out / "states"
    save_dir.mkdir(parents=True, exist_ok=True)
    problem = KellerSegel(a.batch, 32, 1.0, device, a.seed, a.sampling, a.form, save_dir=save_dir)
    cfg = TrainConfig(steps=a.steps, log_every=a.log_every, eval_every=a.eval_every, seed=a.seed,
                      extra={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()})
    result = train(problem, make_model(a.form, a.fourier_scale), cfg, a.out, device)
    print(json.dumps({k: result[k] for k in result if k != "config"}))


if __name__ == "__main__":
    main()
