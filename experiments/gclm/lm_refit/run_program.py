"""Refit one program with Levenberg-Marquardt inside its own original evaluator.

The program's original evaluator directory (asys_eval.py, kernel/,
frozen_profile.py, assessment_config.json) is staged with its model and
configuration, as experiments/gclm/refit.py stages the H1-H5 cases. Only
fit_policy.json changes (one "lm" stage, 1,200 s, field ceiling lifted) and
core_fitting.fit is replaced by lm_fit.fit. Initialization, the fixed or
fitted beta, normalization freeze, replay and public assessment are the
evaluator's own. No reference data is read.

    python experiments/gclm/lm_refit/run_program.py --program H3 --out DIR
"""
import argparse
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
PINN = HERE.parents[2] / "baseline/gclm/pinn"
sys.path[:0] = [str(HERE), str(PINN)]
from programs import BY_ID  # noqa: E402

SECONDS = 1200
LM_STAGE = dict(kind="lm", initial_damping=1e-3, stall_steps=3)
FIELD_CEILING = 10**15


def stage(program, case, seconds=SECONDS):
    source = program["evaluator"]
    for name in ("asys_eval.py", "assessment_config.json", "frozen_profile.py",
                 "kernel/common_single.py", "kernel/core_fitting.py", "kernel/operators.py",
                 "kernel/single_anchor.py"):
        (case / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, case / name)
    shutil.copyfile(program["model"], case / "model.py")
    for extra in program["extra"]:
        shutil.copyfile(extra, case / extra.name)
    shutil.copyfile(program["config"], case / "config.json")
    policy = json.loads((source / "fit_policy.json").read_text())
    original_terminal = dict(policy["terminal"])
    policy["terminal"] = dict(policy["terminal"], seconds=seconds, stages=[LM_STAGE],
                              max_field_elements=FIELD_CEILING)
    (case / "fit_policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    return original_terminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", choices=sorted(BY_ID), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=SECONDS,
                        help="fit limit; production fits use the default 1,200 s")
    args = parser.parse_args()
    program = BY_ID[args.program]
    args.out.mkdir(parents=True, exist_ok=False)
    case = args.out / "case"
    case.mkdir()
    original_terminal = stage(program, case, args.seconds)
    os.environ["ASYS_SEED"] = str(program["seed"])
    if program["arm"]:
        os.environ["MATCHED_ARM"] = program["arm"]
    log = args.out / "fit"
    log.mkdir()
    sys.path.insert(0, str(case))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    numpy_trapz_alias = not hasattr(np, "trapz")
    if numpy_trapz_alias:
        # NumPy 2.4 removed np.trapz; the matched-arm common_single.py calls it.
        # np.trapezoid is the same function under its new name (NumPy 2.0+).
        np.trapz = np.trapezoid
    spec = importlib.util.spec_from_file_location("lm_case_asys_eval", case / "asys_eval.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    import lm_fit
    evaluator.core_fitting.fit = functools.partial(lm_fit.fit, kernel=evaluator.core_fitting)
    started = time.time()
    try:
        result = evaluator.evaluate(log)
    except Exception as error:  # the evaluator's own __main__ handles failures this way
        result = dict(score=-1e9, physics=-1e9, normalization=-1e9, refinement=-1e9,
                      summary=type(error).__name__ + ": " + str(error))
        evaluator.write(log / "failure.json", result)
    evaluator.write(log / "score.yaml", result)
    staged = {str(p.relative_to(case)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(case.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    lm_code = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (HERE / "lm_fit.py", PINN / "jacobian.py", HERE / "run_program.py",
                            HERE / "programs.py")}
    run = dict(program=program["id"], group=program["group"], seed=program["seed"],
               matched_arm=program["arm"], original_fit=program["original_fit"],
               original_terminal_policy=original_terminal,
               lm_stage=LM_STAGE, seconds=args.seconds, field_ceiling=FIELD_CEILING,
               torch_threads=torch.get_num_threads(), numpy=np.__version__,
               numpy_trapz_alias=numpy_trapz_alias,
               parameter_dtypes=sorted({str(p.dtype) for p in
                                        evaluator.build(json.loads((log / "model_config.json").read_text())).parameters()}),
               started_unix=started, ended_unix=time.time(), host=socket.gethostname(),
               pbs_job=os.environ.get("PBS_JOBID"), python=sys.version.split()[0],
               torch=torch.__version__, platform=platform.platform(),
               staged_sha256=staged, lm_code_sha256=lm_code, reference_access=False)
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(dict(program=program["id"], summary=result.get("summary"),
                          info={k: result.get("info", {}).get(k) for k in ("fit_updates", "fit_stop", "elapsed_seconds")})))


if __name__ == "__main__":
    main()
