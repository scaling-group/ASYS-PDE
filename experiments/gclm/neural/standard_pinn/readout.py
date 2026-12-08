"""Float64 readout of frozen `train.py` states with the shared gCLM profile readout.

Export as the protected canonical export (`configs/eve/application/asys-gclm-profile/frozen_profile.py`):
amplitude A = (2/pi) integral h(e^t) dt (trapezoid, t in [-40, 60], step 0.005), slope k = h'(0),
f(y) = h((A/k) y)/A. Errors as `baseline/gclm/readout.py`: relative L2 on 257 logarithmic radii
from 1e-3 to 1e3 (primary), physical-radius L2, peak-normalized maximum error and |beta - beta_ref|
against the fine, coarse, medium and extended-domain banks (`scripts/prepare_references.sh gclm`).
Runs only after training; nothing here feeds back.

    python experiments/gclm/neural/standard_pinn/readout.py --references references/gclm --runs RUN [RUN ...] --output out.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/references"))
from train import Raw  # noqa: E402


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    from fixed_point_reference import CanonicalProfile, LogProfile
    shared = module(ROOT / "baseline/gclm/readout.py", "shared_gclm_readout")
    shared.CanonicalProfile, shared.LogProfile = CanonicalProfile, LogProfile
    frozen = module(ROOT / "configs/eve/application/asys-gclm-profile/frozen_profile.py", "gclm_frozen")
    y = np.logspace(-3, 3, 257)
    rows = []
    for run in a.runs:
        result = json.loads((run / "result.json").read_text())
        extra = result["config"]["extra"]
        raw = Raw(float(extra["fourier_scale"])).double()
        raw.load_state_dict(torch.load(run / "state.pt", map_location="cpu", weights_only=True), strict=True)
        raw.eval()
        t = torch.arange(-40.0, 60.0 + 1e-9, 0.005)
        with torch.no_grad():
            amplitude = float(2 / math.pi * torch.trapezoid(raw(torch.exp(t)), t))
        model = frozen.FrozenProfile(raw, amplitude, frozen.origin_slope(raw)).eval()
        with torch.no_grad():
            values = model(.25, torch.tensor(y)).numpy()
        beta = float(model.beta(.25))
        if not np.isfinite(values).all() or not math.isfinite(beta):
            raise ValueError(f"invalid frozen profile in {run}")
        metrics = {}
        for name in ("fine", "coarse", "medium", "extended_domain"):
            truth, b = shared.reference(a.references / name)
            metrics[name] = dict(**shared.errors(values, truth.evaluate(y)[0], y), absolute_beta_error=abs(beta - b))
        final = result["final"]
        rows.append(dict(run=str(run), seed=extra["seed"], steps=final["step"] + 1, beta=beta,
                         amplitude=amplitude, state_sha256=hashlib.sha256((run / "state.pt").read_bytes()).hexdigest(),
                         parameters=result["parameters"], train_seconds=result["seconds"], device=result.get("device"),
                         val_res=final.get("val_res"), val_gauge=final.get("val_gauge"), reference_metrics=metrics))
        print(json.dumps(dict(run=str(run), beta=beta, val_res=final.get("val_res"),
                              fine=metrics["fine"]["log_grid_relative_l2"])), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(relative_error_units="fraction", rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
