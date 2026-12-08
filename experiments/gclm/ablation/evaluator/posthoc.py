"""Post-hoc reference errors for finished ablation evaluations (both arms).

Reads only frozen states written by the evaluators; nothing is refitted or
renormalized. Reference banks are read here for the first time, after the
search has ended. Metrics follow baseline/gclm/readout.py: relative L2 error on
257 logarithmic radii from 1e-3 to 1e3 and the absolute exponent error.

usage: posthoc.py --evals <run>/evals --references <references/gclm> --out out.json
"""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FROZEN = REPO / "configs" / "eve" / "application" / "asys-gclm-profile" / "frozen_profile.py"


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def reference(path):
    sys.path.insert(0, str(REPO / "scripts" / "references"))
    from fixed_point_reference import CanonicalProfile, LogProfile
    state = np.load(path / "profile.npz")
    profile = LogProfile(state["w"], state["log_values"], float(state["tail_power"]))
    return CanonicalProfile(profile, float(state["b"])), float(state["beta"])


def load_asys(folder):
    log, solver = folder / "log", folder / "solver"
    config = json.loads((log / "model_config.json").read_text())
    raw = module(solver / "model.py", f"posthoc_model_{folder.name}").build_model(dict(config)).cpu().double()
    normal = json.loads((log / "normalization.json").read_text())
    frozen = module(FROZEN, "posthoc_frozen").FrozenProfile(raw, normal["amplitude"], normal["origin_slope"])
    frozen.load_state_dict(torch.load(log / "state_dict.pt", weights_only=True, map_location="cpu"), strict=True)
    return frozen, sum(p.numel() for p in raw.parameters())


def load_symbolic(folder):
    log = folder / "log"
    selected = log / "selected"
    config = json.loads((selected / "raw_config.json").read_text())
    os.environ["ABLATION_SPEC"] = str(log / "spec.json")
    if config["solver"] == "fex":
        sys.path.insert(0, str(HERE))
        import fex_arm
        raw = fex_arm.CoordinatedModel({k: v for k, v in config.items() if k != "solver"})
    else:
        sys.path[:0] = [str(HERE / "sigs_shadow"), str(HERE.parent / "tail_capable" / "sigs")]
        import expression
        raw = expression.Profile(config["expression"])
    normal = json.loads((selected / "normalization.json").read_text())
    frozen = module(FROZEN, "posthoc_frozen").FrozenProfile(raw, normal["amplitude"], normal["origin_slope"])
    frozen.load_state_dict(torch.load(selected / "state_dict.pt", weights_only=True, map_location="cpu"), strict=True)
    return frozen, sum(p.numel() for p in raw.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evals", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    truth, beta_ref = reference(args.references / "fine")
    y = np.logspace(-3, 3, 257)
    target = truth.evaluate(y)[0]
    rows = []
    for folder in sorted(p for p in args.evals.iterdir() if p.is_dir()):
        row = dict(eval=folder.name)
        try:
            score = json.loads((folder / "log" / "score.yaml").read_text())
            row.update(score=score["score"], summary=score.get("summary"))
            if not math.isfinite(score["score"]) or score["score"] <= -1e8:
                rows.append(row)
                continue
            arm = "asys" if (folder / "solver" / "model.py").exists() else "symbolic"
            frozen, scalars = (load_asys if arm == "asys" else load_symbolic)(folder)
            with torch.no_grad():
                values = frozen.profile(torch.tensor(y)).numpy()
            beta = float(frozen.raw.beta())
            row.update(arm=arm, beta=beta, fitted_scalars=scalars,
                       relative_l2=float(np.linalg.norm(values - target) / np.linalg.norm(target)),
                       absolute_beta_error=abs(beta - beta_ref))
        except Exception as error:  # noqa: BLE001
            row["posthoc_error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
    args.out.write_text(json.dumps(dict(reference_beta=beta_ref, units="fraction", rows=rows), indent=2) + "\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
