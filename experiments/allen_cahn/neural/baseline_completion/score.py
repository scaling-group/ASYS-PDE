"""Score the frozen continuation states on the historical full trajectory."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from evaluate import load  # noqa: E402
from metrics import crossings, energy, interface, pool, predict, weights  # noqa: E402


def assess(reference, runs):
    metadata = json.loads(reference.with_suffix(".json").read_text())
    if metadata["initial_regularizer"] != 1e-12:
        raise ValueError("The continuation comparison requires the historical 1e-12 bank")
    with np.load(reference, allow_pickle=False) as bank:
        axis, times, truth = bank["x"], bank["t"], bank["u"]
    if truth.shape != (262, 384, 384) or times[0] != 0 or times[-1] != 8:
        raise ValueError("Unexpected reference dimensions or time span")
    time_weights = weights(times)
    contours = [crossings(field) for field in truth]
    rows = []
    for run in runs:
        fit = json.loads((run / "result.json").read_text())
        config = {key: fit["config"][key] for key in ("depth", "width")}
        model = load(HERE.parent / "end_to_end/model.py", run / "selected.pt", config)
        curve = []
        for i, t in enumerate(times):
            field = predict(model, axis, float(t))
            if not np.isfinite(field).all():
                raise ValueError(f"Nonfinite prediction for {run.name} at t={t}")
            curve.append(
                dict(
                    time=float(t),
                    weight=float(time_weights[i]),
                    **energy(field, truth[i]),
                    **interface(crossings(field), contours[i]),
                )
            )
        rows.append(
            dict(run=run.name, training_loss=fit["best_loss"], **pool(curve), per_time=curve)
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = assess(args.reference, args.runs)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
