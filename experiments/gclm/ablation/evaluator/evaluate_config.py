"""Evaluate one coordinator-supplied SIGS/FEX configuration on gCLM at a=0.25.

1. Validate `solver_config.yaml` against the closed feedable schema (spec.py).
2. Run one cold SIGS or FEX search with that configuration; its terminal fits
   use the same support-aware fitter and 20,000-update schedule as ASYS.
3. Freeze the search's own publicly selected terminal and score it with the
   same public assessment and score formula as the ASYS gCLM evaluator
   (`configs/eve/application/asys-gclm-profile/asys_eval.py`): minus the
   qualified common loss, -1e9 otherwise. No reference data are read.

Writes score.yaml (same keys as the ASYS evaluator), summary.md for the
coordinator, spec.json, search.json and selected/ into --log; the full search
tree goes to --work.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GCLM = HERE.parent
REPO = GCLM.parents[1]
ASYS_APP = REPO / "configs" / "eve" / "application" / "asys-gclm-profile"
sys.path[:0] = [str(HERE), str(GCLM / "kernel")]

FAIL = dict(score=-1e9, physics=-1e9, normalization=-1e9, refinement=-1e9)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compose_policy(solver):
    """The arm's native coarse phase plus ASYS's terminal fit and support survey."""
    asys = json.loads((ASYS_APP / "fit_policy.json").read_text())
    native = json.loads((GCLM / "tail_capable" / solver / "policy.json").read_text())
    if native["support"] != asys["support"] or native["terminal"] != asys["terminal"]:
        raise RuntimeError("Native terminal/support policy differs from the ASYS evaluator")
    return native


def cpu_seconds():
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


def assess(raw, amplitude, slope):
    """Same frozen export, replay and public assessment as the ASYS evaluator."""
    import numpy as np
    import torch
    import common_single
    import core_fitting
    import importlib.util
    loader = importlib.util.spec_from_file_location("asys_frozen_profile", ASYS_APP / "frozen_profile.py")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    FrozenProfile, origin_slope = module.FrozenProfile, module.origin_slope

    measured = origin_slope(raw)
    slope = measured if slope is None else slope
    if abs(measured - slope) > 1e-12 * max(1.0, abs(slope)):
        raise ValueError("Origin slope differs from the search's frozen normalization")
    frozen = FrozenProfile(raw, amplitude, slope)
    config = json.loads((ASYS_APP / "assessment_config.json").read_text())
    budget = core_fitting.Work(120, config["max_field_elements"])
    y = torch.tensor(np.r_[-np.logspace(-3, 3, 11), 0., np.logspace(-3, 3, 11)], dtype=torch.float64)
    with torch.no_grad():
        values = frozen.profile(y)
    assessment = common_single.assess_family(frozen, anchors=(.25,), config=config, budget=budget)
    return frozen, assessment, values.tolist()


def summary_markdown(spec, search, selected, assessment, score, cpu, wall):
    lines = ["# SIGS/FEX search result", "",
             f"- solver: {spec['solver']}  settings: {json.dumps(spec['settings'])}",
             f"- coordinate: s = {spec['coordinate']}  (q = x**2)",
             f"- initial_beta: {spec['initial_beta']}  seed: {spec['seed']}  "
             f"coarse_seconds: {spec['coarse_seconds']}  pool: {spec['pool']}",
             f"- score (higher is better; -1e9 = no qualified profile): {score}",
             f"- process CPU seconds: {cpu:.0f}  wall seconds: {wall:.0f}", ""]
    if selected:
        f = selected["formula"]
        lines += ["## Selected terminal", "", f"- identity: {selected['identity']}",
                  f"- beta: {f.get('beta')}",
                  f"- fitted expression E: `{f.get('fitted_expression', f.get('expression'))}`",
                  f"- variable: {f.get('variable', f.get('coordinate'))}",
                  f"- raw profile: `{f.get('raw_profile', f.get('correction'))}`", ""]
    if assessment is not None:
        keep = {k: assessment.get(k) for k in ("status", "reason") if k in assessment}
        if "score" in assessment:
            keep["qualified_loss (score = -this)"] = assessment["score"]
        lines += ["## Public assessment", "", "```", json.dumps(keep, indent=2, default=str), "```", ""]
    lines += ["## Search ledger", "", "```", json.dumps(search, indent=2, default=str)[:6000], "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    args.log.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    import torch
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    import spec as spec_module
    try:
        spec, budget = spec_module.load(args.config, args.budget)
    except spec_module.Rejected as error:
        result = dict(FAIL, summary=f"Configuration rejected: {error}",
                      info=dict(config_rejected=True, reason=str(error)))
        write(args.log / "score.yaml", result)
        (args.log / "summary.md").write_text(f"# Configuration rejected\n\n{error}\n")
        return
    write(args.log / "spec.json", spec)
    os.environ["ABLATION_SPEC"] = str((args.log / "spec.json").resolve())
    search, selected, assessment, frozen = None, None, None, None
    try:
        policy = compose_policy(spec["solver"])
        if spec["solver"] == "fex":
            import fex_arm as arm
        else:
            import sigs_arm as arm
        search, selected = arm.run(spec, args.work, policy)
        write(args.log / "search.json", search)
        if selected is None:
            raise ValueError("The search returned no qualified terminal profile")
        frozen, assessment, sampled = assess(selected["raw"], selected["amplitude"], selected["slope"])
        write(args.log / "public.json", assessment)
        out = args.log / "selected"
        out.mkdir(exist_ok=True)
        torch.save(frozen.state_dict(), out / "state_dict.pt")
        write(out / "formula.json", selected["formula"])
        write(out / "raw_config.json", dict(solver=spec["solver"], **selected["config"]))
        write(out / "normalization.json", dict(amplitude=float(frozen.amplitude),
                                               coordinate_scale=float(frozen.coordinate_scale),
                                               origin_slope=float(frozen.creation_slope),
                                               beta=float(frozen.raw.beta())))
        write(out / "sampled_profile.json", dict(note="f(y) at 23 fixed public sites", values=sampled))
        valid = assessment["status"] == "qualified" and assessment["score"] is not None
        score = -float(assessment["score"]) if valid else -1e9
        result = dict(score=score, physics=score, normalization=0. if valid else -1e9,
                      refinement=0. if valid else -1e9,
                      summary=f"{spec['solver'].upper()} search; common finite instrument {assessment['status']}")
    except Exception as error:  # noqa: BLE001 - every failure is a scored, recorded outcome
        result = dict(FAIL, summary=f"{type(error).__name__}: {error}")
        score = -1e9
    cpu, wall = cpu_seconds(), time.monotonic() - started
    result["info"] = dict(solver=spec["solver"], coordinate=spec["coordinate"],
                          selected=selected["identity"] if selected else None,
                          beta=float(selected["raw"].beta()) if selected else None,
                          fitted_parameters=sum(p.numel() for p in selected["raw"].parameters()) if selected else None,
                          cpu_seconds=cpu, wall_seconds=wall, reference_access=False,
                          scorer_sources={str(p.relative_to(REPO)): sha(p) for p in (
                              ASYS_APP / "assessment_config.json", ASYS_APP / "frozen_profile.py",
                              GCLM / "kernel" / "common_single.py", GCLM / "kernel" / "core_fitting.py",
                              GCLM / "kernel" / "operators.py")})
    write(args.log / "score.yaml", result)
    (args.log / "summary.md").write_text(summary_markdown(spec, search, selected, assessment,
                                                          result["score"], cpu, wall))


if __name__ == "__main__":
    main()
