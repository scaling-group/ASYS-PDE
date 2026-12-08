"""Float64 readout of frozen `train.py` states with the shared NLS metrics (`../../metrics.py`):
1,024 periodic points x 161 times per width, full-field and correction-relative errors, mass
drift, and the pooled result over the widths read. Runs after training; nothing feeds back.

    python experiments/nonlinear_schrodinger/neural/standard_pinn/readout.py --reference-root references/nls --runs RUN [RUN ...] --output out.json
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
sys.path.insert(0, str(HERE.parents[1]))  # experiments/nonlinear_schrodinger (metrics.py)
sys.path.insert(0, str(HERE))
from metrics import breather, metrics, pool, predict  # noqa: E402
from train import Field  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = []
    for run in a.runs:
        result = json.loads((run / "result.json").read_text())
        extra = result["config"]["extra"]
        width = float(extra["width"])
        model = Field(width, float(extra["fourier_scale"])).double().eval()
        model.load_state_dict(torch.load(run / "state.pt", map_location="cpu", weights_only=True), strict=True)
        with np.load(a.reference_root / f"L{width:g}/reference.npz", allow_pickle=False) as data:
            x, times, truth = data["readout_x"], data["readout_times"], data["readout_state"]
            if float(data["width"]) != width or truth.shape != (len(times), len(x)):
                raise ValueError("reference width or field shape mismatch")
        values = predict(model, x, times, width)
        rows.append(dict(run=str(run), width=width, seed=extra["seed"],
                         state_sha256=hashlib.sha256((run / "state.pt").read_bytes()).hexdigest(),
                         val_res=result["final"].get("val_res"), train_seconds=result["seconds"],
                         parameters=result["parameters"], device=result.get("device"),
                         **metrics(values, truth, breather(x, times), times, width)))
        print(json.dumps({k: rows[-1][k] for k in ("run", "width", "field_relative", "mass_drift_relative")}),
              flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(units="Relative errors are fractions, not percentages.", rows=rows,
                                        pooled=pool(rows), widths=[r["width"] for r in rows]),
                                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
