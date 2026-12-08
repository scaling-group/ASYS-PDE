"""Float64 readout of frozen `train.py` states with the Keller–Segel reference assessment of
`../../evaluate.py`: density reconstructed from the reference mass (`reference.density_nodes`) on
the common 48,001-node grid at all 77 times, relative space-time L2 error weighted by r dr dt,
per-time errors and the relative error at the origin. The PINN density is u = m_r / r (m_rr at
r = 0). Runs after training; nothing here feeds back.

    python experiments/keller_segel/neural/standard_pinn/readout.py --reference ks-96k.npz --runs RUN [RUN ...] --output out.json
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
sys.path.insert(0, str(HERE.parents[1]))  # experiments/keller_segel (reference.py)
sys.path.insert(0, str(HERE))
from reference import density_nodes  # noqa: E402
from train import density_of, make_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--states", default="last", choices=["last", "all"])
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    with np.load(a.reference, allow_pickle=False) as data:
        radius, times, mass = data["radius"], data["times"], data["mass"]
    if len(radius) not in (96001, 192001) or mass.shape != (len(radius) - 2, 77):
        raise ValueError("expected the 96k/192k mass-reference geometry")
    stride = (len(radius) - 1) // 48000
    truth = density_nodes(radius, mass, stride)
    radius = radius[::stride]
    rows = []
    for run in a.runs:
        result = json.loads((run / "result.json").read_text())
        extra = result["config"]["extra"]
        # a training output dir (states/step*.pt) or a stored final state (state.pt)
        states = sorted((run / "states").glob("step*.pt")) or [run / "state.pt"]
        for path in states if a.states == "all" else states[-1:]:
            form = extra.get("form", "mass")
            model = make_model(form, float(extra["fourier_scale"])).double().eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            errors, norms, centers = [], [], []
            for time, target in zip(times, truth):
                points = torch.tensor(np.column_stack((radius, np.full(len(radius), time))))
                values = torch.cat([density_of(form, model, p)[:, 0] for p in points.split(16384)]).numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite density in {path}")
                errors.append(float(np.trapezoid((values - target) ** 2 * radius, radius)))
                norms.append(float(np.trapezoid(target**2 * radius, radius)))
                centers.append(float(values[0] / target[0] - 1))
            rows.append(dict(run=str(run), state=path.name, steps=int(path.stem[4:]) if path.stem.startswith("step") else int(result["final"]["step"]) + 1, seed=extra["seed"],
                             sampling=extra["sampling"], form=form, state_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             relative_space_time_radial_l2=float(np.sqrt(np.trapezoid(errors, times)
                                                                         / np.trapezoid(norms, times))),
                             per_time_relative_radial_l2=np.sqrt(np.array(errors) / norms).tolist(),
                             per_time_relative_center_error=centers, times=times.tolist(),
                             val_res=result["final"].get("val_res"), train_seconds=result["seconds"],
                             parameters=result["parameters"], device=result.get("device")))
            print(json.dumps({k: rows[-1][k] for k in ("run", "steps", "relative_space_time_radial_l2")}
                             | {"final_time": rows[-1]["per_time_relative_radial_l2"][-1],
                                "center_final": centers[-1]}), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(units="Relative errors are fractions; field norm uses r dr dt.",
                                        reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                                        rows=rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
