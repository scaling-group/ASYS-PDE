"""Standard PINN components following the jaxpi recipe (Wang et al., "An Expert's Guide
to Training Physics-informed Neural Networks", 2023; github.com/PredictiveIntelligenceLab/jaxpi).

The pieces are those of jaxpi's `archs.py` and `models.py`, written in PyTorch:
periodic and random Fourier input embeddings, random weight factorization, the plain
and modified MLPs, causal residual weights, gradient-norm loss weights and Adam with
exponential learning-rate decay. A problem supplies its sampler, its losses and its
readout; `train` runs the loop and records throughput and errors.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn


# --------------------------------------------------------------------------- network
class PeriodicEmbedding(nn.Module):
    """Replace input column `axis` by cos(w x), sin(w x) with fixed angular frequency w."""

    def __init__(self, axes: dict[int, float]):
        super().__init__()
        self.axes = dict(axes)

    def out_dim(self, in_dim: int) -> int:
        return in_dim + len(self.axes)

    def forward(self, x):
        cols = []
        for i in range(x.shape[-1]):
            xi = x[..., i : i + 1]
            if i in self.axes:
                w = self.axes[i]
                cols += [torch.cos(w * xi), torch.sin(w * xi)]
            else:
                cols.append(xi)
        return torch.cat(cols, dim=-1)


class FourierEmbedding(nn.Module):
    """Random Fourier features [cos(xB), sin(xB)], B ~ N(0, scale^2); B is trainable as in jaxpi."""

    def __init__(self, in_dim: int, dim: int, scale: float):
        super().__init__()
        self.kernel = nn.Parameter(scale * torch.randn(in_dim, dim // 2))

    def forward(self, x):
        z = x @ self.kernel
        return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


class Dense(nn.Module):
    """Glorot-normal dense layer, optionally with random weight factorization W = diag(g) V,
    g = exp(mean + stddev * N(0, 1)) per output unit."""

    def __init__(self, in_dim: int, out_dim: int, fact: dict | None):
        super().__init__()
        w = torch.empty(in_dim, out_dim)
        nn.init.xavier_normal_(w)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        if fact:
            g = torch.exp(fact["mean"] + fact["stddev"] * torch.randn(out_dim))
            self.g = nn.Parameter(g)
            self.v = nn.Parameter(w / g)
        else:
            self.g = None
            self.v = nn.Parameter(w)

    def forward(self, x):
        w = self.v if self.g is None else self.g * self.v
        return x @ w + self.bias


class Network(nn.Module):
    """jaxpi `Mlp` (arch='mlp') or `ModifiedMlp` (arch='modified_mlp')."""

    def __init__(self, in_dim: int, *, arch: str = "mlp", layers: int = 4, width: int = 256,
                 periodic: dict[int, float] | None = None, fourier: dict | None = None,
                 fact: dict | None = None, out_dim: int = 1):
        super().__init__()
        self.periodic = PeriodicEmbedding(periodic) if periodic else None
        d = self.periodic.out_dim(in_dim) if self.periodic else in_dim
        self.fourier = FourierEmbedding(d, fourier["dim"], fourier["scale"]) if fourier else None
        d = fourier["dim"] if fourier else d
        self.modified = arch == "modified_mlp"
        if self.modified:
            self.enc_u, self.enc_v = Dense(d, width, fact), Dense(d, width, fact)
        self.hidden = nn.ModuleList()
        for _ in range(layers):
            self.hidden.append(Dense(d, width, fact))
            d = width
        self.head = Dense(d, out_dim, fact)

    def forward(self, x):
        if self.periodic is not None:
            x = self.periodic(x)
        if self.fourier is not None:
            x = self.fourier(x)
        if self.modified:
            u, v = torch.tanh(self.enc_u(x)), torch.tanh(self.enc_v(x))
            for layer in self.hidden:
                h = torch.tanh(layer(x))
                x = h * u + (1 - h) * v
        else:
            for layer in self.hidden:
                x = torch.tanh(layer(x))
        return self.head(x)


# --------------------------------------------------------------------------- weights
def causal_residual_loss(t, r, chunks: int, tol: float):
    """jaxpi causal weighting: sort by time, split into `chunks`, weight chunk i by
    exp(-tol * sum_{j<i} L_j) with the weights detached. Returns (loss, weights)."""
    order = torch.argsort(t.reshape(-1))
    per_chunk = (r.reshape(-1)[order] ** 2).reshape(chunks, -1).mean(dim=1)
    prior = torch.cumsum(per_chunk, 0) - per_chunk
    w = torch.exp(-tol * prior).detach()
    return (per_chunk * w).mean(), w


def grad_norm_weights(losses: dict, params) -> dict:
    """jaxpi grad-norm weights: w_k = mean_j ||grad L_j|| / ||grad L_k||."""
    norms = {}
    for k, v in losses.items():
        g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        norms[k] = torch.sqrt(sum((gi.detach() ** 2).sum() for gi in g if gi is not None))
    mean = torch.stack(list(norms.values())).mean()
    return {k: (mean / n).item() for k, n in norms.items()}


def derivative(y, x, create_graph=True):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=create_graph)[0]


# --------------------------------------------------------------------------- training
@dataclass
class TrainConfig:
    steps: int = 200_000
    lr: float = 1e-3
    decay_rate: float = 0.9
    decay_steps: int = 2000
    weighting: str = "grad_norm"  # or "none"
    weight_every: int = 1000
    weight_momentum: float = 0.9
    log_every: int = 1000
    eval_every: int = 5000
    seed: int = 0
    extra: dict = field(default_factory=dict)


def train(problem, model: nn.Module, cfg: TrainConfig, out: Path | None = None,
          device: str = "cuda") -> dict:
    """Adam with continuous exponential decay lr * rate^(step/decay_steps), as optax
    `exponential_decay`. `problem.losses(model, step)` returns a dict of scalar losses;
    `problem.evaluate(model)` returns a dict of readouts (relative errors, validation
    residuals); it runs with autograd on so that residual readouts can differentiate."""
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cfg.decay_rate ** (s / cfg.decay_steps))
    weights = None
    history, t0 = [], time.perf_counter()
    last_t, last_step = t0, 0
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.steps):
        losses = problem.losses(model, step)
        if weights is None:
            weights = {k: 1.0 for k in losses}
        if cfg.weighting == "grad_norm" and step % cfg.weight_every == 0:
            new = grad_norm_weights(losses, params)
            m = cfg.weight_momentum
            # A term whose gradient is exactly zero (e.g. a time-marching window's initial term at
            # the window's first step) keeps its previous weight instead of an infinite one.
            weights = {k: m * weights[k] + (1 - m) * new[k] if math.isfinite(new[k]) else weights[k]
                       for k in losses}
        loss = sum(weights[k] * v for k, v in losses.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        last = step == cfg.steps - 1
        if step % cfg.log_every == 0 or last:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            now = time.perf_counter()
            rate = (step - last_step) / (now - last_t) if step > last_step else float("nan")
            rec = {"step": step, "seconds": now - t0, "steps_per_s": rate,
                   "loss": loss.item(), "lr": sched.get_last_lr()[0],
                   **{f"loss_{k}": v.item() for k, v in losses.items()},
                   **{f"w_{k}": w for k, w in weights.items()}}
            if step % cfg.eval_every == 0 or last:
                rec.update(problem.evaluate(model))  # the problem chooses no_grad itself
            history.append(rec)
            print(json.dumps(rec), flush=True)
            last_t, last_step = now, step
    result = {"config": cfg.__dict__, "final": history[-1], "seconds": time.perf_counter() - t0,
              "parameters": sum(p.numel() for p in params)}
    if device.startswith("cuda"):
        result["max_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
        result["device"] = torch.cuda.get_device_name()
    if out is not None:
        (out / "history.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
        (out / "result.json").write_text(json.dumps(result, indent=2))
        torch.save(getattr(model, "_orig_mod", model).state_dict(), out / "state.pt")
    return result


def relative_l2(pred, ref) -> float:
    return (torch.linalg.norm(pred - ref) / torch.linalg.norm(ref)).item()


PI = math.pi
