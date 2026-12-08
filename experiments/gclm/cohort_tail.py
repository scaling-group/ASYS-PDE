"""Tail coefficients of the five saved ASYS profiles (Runs 1-5, H1-H5) by exact algebra.

Each raw profile has the form h(x) = (x/r) exp(-alpha log r + Q(x)), with r = (1+x^2)^(1/2),
tau = r^(-alpha) and alpha = 1/beta. As x -> infinity, Q = b + ell tau + o(tau), so
h = e^b x^(-alpha) (1 + ell x^(-alpha) + ...). With the saved normalization f(y) = h(A y)/A,

    C = e^b A^(-alpha-1),   D = e^b ell A^(-2 alpha-1),   rho = D / (C^2 K(alpha)).

b and ell are read from the saved coefficients of each formula (see `endpoint` below); no
far-field values are evaluated or subtracted. Here 1 < alpha < 2, so r^-2 and tau^2 are o(tau). H3 reuses the 80-digit endpoint algebra of
`matched_coordinates/source/endpoint.py` (b = Q(0), ell = Q'(0) - 2 Q(0) in its coordinate
v = tau). The remaining arithmetic uses 80-digit mpmath. Nothing is fitted.

    python experiments/gclm/cohort_tail.py --output tail.json
"""
import argparse
import json
from pathlib import Path
import sys

import mpmath as mp
import torch

from cohort_readout import load, manifest

ROOT = Path(__file__).resolve().parent
RUNS = {"asys-h1": 1, "asys-h2": 2, "asys-h3": 3, "asys-h4": 4, "asys-h5": 5}


def value(tensor):
    return mp.mpf(float(tensor))


def endpoint(name, raw):
    """(b, ell) for the saved formula; each branch follows the source's forward()."""
    p = 1 / value(raw.beta())
    if not 1 < p < 2:
        raise ValueError("The expansion assumes 1 < alpha < 2")
    if name == "asys-h1":
        # q = u^2 [tail_amplitude + s P4 + fractional + confluent + mixed] with u = (x/r)^2 -> 1;
        # fractional = (1+k0) tail[0] tau + O(tau^2); s P4, confluent (tau^2 - s)/(p-1) and
        # mixed terms are O(r^-2) or O(tau^2).
        return value(raw.tail_amplitude), (1 + value(raw.tail_scales[0])) * value(raw.tail[0])
    if name == "asys-h2":
        # log_correction = -correction u + O(r^-2) + tail u tau, with u -> 1.
        return -value(raw.correction), value(raw.tail)
    if name == "asys-h3":
        sys.path.insert(0, str(ROOT / "matched_coordinates/source"))
        from endpoint import endpoint_algebra
        q0, q1, _ = endpoint_algebra(raw, "asys")
        return mp.mpf(q0), mp.mpf(q1) - 2 * mp.mpf(q0)
    if name == "asys-h4":
        # Every log correction vanishes at infinity. Only the tail term is O(tau):
        # 2 u^2 (r^-p - r^-2)/(2-p) tail. The core, window and second-tail terms are
        # O(r^-2 + tau^2).
        return mp.mpf(0), 2 * value(raw.tail) / (2 - p)
    if name == "asys-h5":
        # The spline is clamped to the start of its last segment (log r >= 41/8), where it equals
        # that segment's constant coefficient. q = tau/(scale + tau) and w -> -1, so the tail
        # polynomial tends to d0 - d1 + d2 - d3. The (p-1) u s/2, even_tail and d4 terms are O(r^-2).
        row = raw.core_polynomial_map[41 * 6]
        spline = mp.fsum(value(a) * value(c) for a, c in zip(row, raw.core))
        d = [value(v) for v in raw.fractional_tail]
        return value(raw.tail_amplitude) + spline, (d[0] - d[1] + d[2] - d[3]) / value(raw.tail_scale)
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    mp.mp.dps = 80
    rows = []
    for row in manifest()["rows"]:
        if row["id"] not in RUNS:
            continue
        model = load(row)
        normalization = json.loads((ROOT / row["folder"] / "normalization.json").read_text())
        b, ell = endpoint(row["id"], model.raw)
        mp.mp.dps = 80  # endpoint_algebra sets the same precision
        beta = value(model.raw.beta())
        alpha = 1 / beta
        amplitude = mp.mpf(normalization["amplitude"])
        c = mp.exp(b) * amplitude**(-alpha - 1)
        d = mp.exp(b) * ell * amplitude**(-2 * alpha - 1)
        lam = (1 + beta) / mp.mpf("0.75")
        k = lam / mp.tan(mp.pi * alpha / 2) * (mp.mpf("0.25") * alpha / (alpha - 1) - 1)
        rho = d / (c * c * k)
        rows.append(dict(run=RUNS[row["id"]], id=row["id"], beta=float(beta), alpha=float(alpha),
                         A=float(amplitude), b=float(b), ell=float(ell), C=float(c), D=float(d),
                         K=float(k), rho_minus_one=float(rho - 1),
                         D_over_C2_minus_K=float(d / (c * c) - k),
                         tail_balance_error_percent=float(100 * (rho - 1))))
    result = dict(units="rho_minus_one and D_over_C2_minus_K are absolute; tail balance is percent",
                  rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for r in rows:
        print("Run %d  beta=%.6f  C=%.6g  D=%.6g  rho-1=%+.3g  D/C^2-K=%+.3g" % (
            r["run"], r["beta"], r["C"], r["D"], r["rho_minus_one"], r["D_over_C2_minus_K"]))


if __name__ == "__main__":
    main()
