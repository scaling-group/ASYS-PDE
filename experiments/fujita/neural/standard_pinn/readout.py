"""Float64 readout of the saved states of `train.py` trials with the existing Fujita readout
(`experiments/fujita/evaluate.py`: relative full-trajectory and final-time field errors on the
289-time, 3,549-radius reference with dr dt quadrature; normalized residual objectives on the
original and independent points for the last state). Runs after training; nothing here feeds
back into training.

    python experiments/fujita/neural/standard_pinn/readout.py \
        --reference references/fujita/fujita-forward.npz --runs RUN_DIR [RUN_DIR ...] --output out.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/fujita (evaluate.py, metrics.py)
sys.path.insert(0, str(HERE))
import evaluate  # noqa: E402
from metrics import weights  # noqa: E402
from train import Field  # noqa: E402

FRACTIONS = (0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0)


def per_time(model, radii, times, truth):
    """Relative field error (dr) and the origin value at the reference times nearest the given
    fractions of t_f: where along the trajectory the fit departs."""
    wr = weights(radii)
    rows = []
    with torch.inference_mode():
        for f in FRACTIONS:
            i = int(np.argmin(np.abs(times - f * times[-1])))
            pts = torch.from_numpy(np.column_stack([radii, np.full_like(radii, times[i])]))
            v = model(pts).numpy().ravel()
            rows.append(dict(t_fraction=float(times[i] / times[-1]),
                             percent=100 * float(np.sqrt(((v - truth[i]) ** 2) @ wr / (truth[i] ** 2 @ wr))),
                             u_origin=float(v[0]), u_origin_reference=float(truth[i, 0])))
    return rows


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # States from before time-marching held one network under "net."
    return {("nets.0." + k[4:] if k.startswith("net.") else k): v for k, v in state.items()}


def steps_of(path, result):
    return int(path.stem[4:]) if path.stem.startswith("step") else int(result["final"]["step"]) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    with np.load(a.reference, allow_pickle=False) as bank:
        radii, times, truth = bank["r"], bank["t"], bank["u"]
    assert truth.shape == (289, 3549) and radii[-1] == 5 and times[-1] == .020385594
    rows = []
    for run in a.runs:
        result = json.loads((run / "result.json").read_text())
        extra = result["config"]["extra"]
        # a training output dir (states/step*.pt) or a stored final state (state.pt)
        states = sorted((run / "states").glob("step*.pt")) or [run / "state.pt"]
        for i, path in enumerate(states):
            model = Field(extra["variant"], float(extra["fourier_scale"]), int(extra.get("windows", 1))).double()
            model.load_state_dict(load_state(path), strict=True)
            try:
                fields = dict(**evaluate.assess(model, radii, times, truth),
                              per_time=per_time(model, radii, times, truth))
            except ValueError as exc:  # a diverged state (overflow) is recorded, not scored
                rows.append(dict(run=str(run), state=path.name, steps=steps_of(path, result), nonfinite=str(exc)))
                print(json.dumps(rows[-1]), flush=True)
                continue
            row = dict(run=str(run), variant=extra["variant"], windows=extra.get("windows", 1),
                       sampling=extra.get("sampling", "uniform"), causal_tol=extra.get("causal_tol", 1.0), seed=extra["seed"], state=path.name,
                       steps=steps_of(path, result), state_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       **fields)
            if i == len(states) - 1 and np.isfinite(row["full_percent"]):
                row.update(evaluate.residuals(model), train_seconds=result["seconds"],
                           parameters=result["parameters"], device=result.get("device"))
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("run", "steps", "full_percent", "full_final_percent")}
                             | {"t99": row["per_time"][6]["percent"], "u_end": row["per_time"][-1]["u_origin"]}),
                  flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(reference=str(a.reference),
                                        reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                                        units="Field errors are percentages (relative L2, dr dt).", rows=rows),
                                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
