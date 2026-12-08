"""Read out frozen jaxpi-recipe PINN states with the repository's Allen–Cahn metrics.

Same quantities as `experiments/allen_cahn/evaluate.py` (float64, CPU): squared field errors
and reference energies on the 384-square periodic grid at all 262 saved times, pooled with
trapezoidal time weights; interface-band error; symmetric periodic contour distances. The
reference is the `1e-12` bank from `scripts/prepare_references.sh allen-cahn`. Run only after
the states are frozen; nothing here feeds back into training or selection.

    python experiments/allen_cahn/neural/standard_pinn/readout.py \
        --reference references/allen-cahn/etdrk4-n384.npz --runs RUN_DIR [RUN_DIR ...] --output out.json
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
sys.path.insert(0, str(HERE.parents[1]))  # experiments/allen_cahn (metrics.py)
sys.path.insert(0, str(HERE))
from metrics import crossings, energy, interface, pool, predict, weights  # noqa: E402
from train import Field  # noqa: E402


def load(run: Path) -> tuple[dict, torch.nn.Module]:
    result = json.loads((run / "result.json").read_text())
    extra = result["config"]["extra"]
    model = Field(extra["arch"], float(extra["fourier_scale"])).double()
    model.load_state_dict(torch.load(run / "state.pt", map_location="cpu", weights_only=True), strict=True)
    return result, model.eval().requires_grad_(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    meta = json.loads(a.reference.with_suffix(".json").read_text())
    if meta["initial_regularizer"] != 1e-12:
        raise ValueError("the PINN comparison uses the 1e-12 bank")
    with np.load(a.reference, allow_pickle=False) as bank:
        axis, times, truth = bank["x"], bank["t"], bank["u"]
    if truth.shape != (262, 384, 384) or times[0] != 0 or times[-1] != 8:
        raise ValueError("expected the full 384-square, 262-time bank")
    tw = weights(times)
    contours = [crossings(v) for v in truth]
    rows = []
    for run in a.runs:
        result, model = load(run)
        per_time = []
        for i, t in enumerate(times):
            values = predict(model, axis, float(t))
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite field in {run}")
            per_time.append(dict(time=float(t), weight=float(tw[i]), **energy(values, truth[i]),
                                 **interface(crossings(values), contours[i])))
        final = result["final"]
        rows.append(dict(run=str(run), state_sha256=hashlib.sha256((run / "state.pt").read_bytes()).hexdigest(),
                         arch=result["config"]["extra"]["arch"],
                         fourier_scale=result["config"]["extra"]["fourier_scale"],
                         seed=result["config"]["seed"], steps=final["step"] + 1, parameters=result["parameters"],
                         train_seconds=result["seconds"], device=result.get("device"),
                         val_res=final.get("val_res"), val_ics=final.get("val_ics"),
                         **pool(per_time), per_time=per_time))
        print(json.dumps({k: rows[-1][k] for k in ("run", "field_error_percent", "band_error_percent",
                                                   "interface_time_rms", "val_res")}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(reference=str(a.reference),
                                        reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                                        units="Field and band errors are percentages; interface distances "
                                              "use physical coordinates.", rows=rows),
                                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
