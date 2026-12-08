"""Exact far-field expansion of a frozen PINN profile, read from its weights.

With alpha = 1/beta, h(x) = x^-alpha (1 + x^-2)^-((1+alpha)/2) exp(N(x)), so
h ~ C_h x^-alpha (1 + sum_m c_m x^-gamma_m + products of these terms), where

  * the envelope gives gamma = 2;
  * an `s` stage tends to its value at s = 0 with gamma = 2 (s ~ x^-2);
  * each first-layer tanh unit j of an unbounded `logr` stage tends to
    sign(w_j), with gamma = 4|w_j| (tanh(u) = sign(u)(1 - 2 exp(-2|u|) + ...)
    and exp(-2|w| log(1+x^2)) ~ x^-4|w|);
  * a bounded stage tends to its value at zeta = 1 with gamma = 4 * stretch.

Only first-order terms are listed. The limits and coefficients are evaluated
exactly in float64 from the saved parameters; nothing subtracts far-field
profile values. For the frozen f(y) = h((A/k) y)/A the leading coefficient is
C = C_h (A/k)^-alpha / A and a term c x^-gamma becomes C c (A/k)^-gamma
y^-(alpha+gamma). The paper's tail balance needs the y^-2alpha coefficient D
(gamma = alpha); no first-order term in this expansion has gamma = alpha unless
some weight produces gamma = alpha exactly.

    python baseline/gclm/pinn/tail.py --candidate FIT_DIR
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import build_model


def stage_limit(stage):
    """Return (limit of the stage output, [(gamma, coefficient), ...])."""
    spec, net = stage.spec, stage.net
    scale, shift, stretch = float(stage.scale), float(stage.shift), float(stage.stretch)
    if spec["coordinate"] == "s" or spec.get("bounded"):
        if spec["coordinate"] == "s":
            z = torch.tensor([(0 - shift) * stretch])
            if spec.get("bounded"):
                dz = stretch * (1 - math.tanh(float(z)) ** 2)  # d zeta / d s
                z = torch.tanh(z)
            else:
                dz = stretch
            gamma, factor = 2.0, dz  # s = x^-2 - x^-4 + ...
        else:  # bounded logr: zeta -> 1 - 2 exp(2 stretch shift) (1+x^2)^-2stretch
            z = torch.tensor([1.0])
            gamma, factor = 4 * stretch, -2 * math.exp(2 * stretch * shift)
        z = z.clone().requires_grad_(True)
        value = scale * net(z)
        slope = torch.autograd.grad(value.sum(), z)[0]
        return float(value), [(gamma, float(slope) * factor)]
    # Unbounded logr stage: saturate every first-layer unit.
    if net.fourier_sigma is not None:
        raise ValueError("Unbounded Fourier stage has no far-field limit")
    first = net.hidden[0]
    w = first.weight.detach().reshape(-1) * stretch
    b = first.bias.detach() - first.weight.detach().reshape(-1) * stretch * shift
    sign = torch.sign(w)
    a = torch.where(sign == 0, torch.tanh(b), sign).clone().requires_grad_(True)
    h = a.reshape(1, -1)
    for layer in net.hidden[1:]:
        h = torch.tanh(layer(h))
    value = scale * net.out(h).reshape(())
    grad = torch.autograd.grad(value, a)[0]
    terms = []
    for j in range(len(w)):
        if sign[j] != 0:
            delta = -2 * float(sign[j]) * math.exp(-2 * float(sign[j]) * float(b[j]))
            terms.append((4 * abs(float(w[j])), float(grad[j]) * delta))
    return float(value), terms


def expansion(folder):
    config = json.loads((folder / "model_config.json").read_text())
    normal = json.loads((folder / "normalization.json").read_text())
    raw = build_model(config)
    raw.load_state_dict(torch.load(folder / "raw_state.pt", weights_only=True), strict=True)
    beta = float(raw.beta())
    alpha = 1 / beta
    limit, terms = 0.0, [(2.0, -(1 + alpha) / 2)]
    for stage in raw.stages:
        value, more = stage_limit(stage)
        limit += value
        terms += more
    amplitude, slope = normal["amplitude"], normal["origin_slope"]
    c = amplitude / slope
    C = math.exp(limit) * c ** -alpha / amplitude
    merged = {}
    for gamma, coef in terms:
        key = round(gamma, 12)
        merged[key] = merged.get(key, 0.0) + coef
    rows = sorted((g, C * k * c ** -g) for g, k in merged.items())
    lam = (1 + beta) / .75
    K = lam / math.tan(math.pi * alpha / 2) * (.25 * alpha / (alpha - 1) - 1)
    near = min(rows, key=lambda r: abs(r[0] - alpha))
    D = sum(k for g, k in rows if g == alpha)
    return dict(
        beta=beta, alpha=alpha, A=amplitude, origin_slope=slope, C=C, K=K,
        D=D, tail_balance_error_percent=100 * (D / (C * C * K) - 1),
        nearest_exponent_to_alpha=dict(gamma=near[0], coefficient=near[1],
                                       balance_if_taken_as_D_percent=100 * (near[1] / (C * C * K) - 1)),
        leading_terms=[dict(gamma=g, coefficient=k) for g, k in rows[:12]],
        first_order_terms=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    print(json.dumps(expansion(args.candidate), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
