"""Score one program's saved Adam state and its LM state with one scorer.

Readout (both states): the frozen profile f(y) at a=0.25 on 257 logarithmic
radii in [1e-3, 1e3], against the fine reference bank, with the release's
baseline/gclm/readout.py errors() and scripts/references/fixed_point_reference.py,
as experiments/gclm/cohort_readout.py does. Normalization is restored from the
saved state, never recomputed.

Tail balance (both states): the release's experiments/gclm/evaluate.py
tail_readout (80-digit endpoint algebra) where it applies: the H3 coefficient
layout ("asys") and the matched polynomial family ("poly"). Otherwise it is
reported as not computable, with the reason.

Conditioning (LM state): the exact residual Jacobian (jacobian.py) with respect
to the fitted parameters, on a fresh support survey with the program's own
fit-policy mesh (193 sites, 256 nodes). Its 2-norm condition number is given in
the program's own coordinates and, where the program has a fixed Gram
transform of its shape coefficients, in identity and Gram coordinates.

The reference bank is read only here, after every fit has ended.

    python experiments/gclm/lm_refit/score.py --program H3 --lm-run experiments/gclm/lm_refit/states/H3 \
        --references references/gclm --output JSON
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PINN = HERE.parents[2] / "baseline/gclm/pinn"
sys.path[:0] = [str(HERE), str(PINN)]
from programs import BY_ID, RELEASE  # noqa: E402
import run_program  # noqa: E402

FINE_SHA256 = "1f5f0bffa349bc4b19e84567a66a8d1dbf241fa2bba825aaa67fec66ae10002b"
NO_TAIL = ("not computed here: experiments/gclm/evaluate.py tail_readout (endpoint.py) is "
           "written for the H3 coefficient layout and the matched polynomial family only; "
           "the saved Adam states of Runs 1-5 are read by experiments/gclm/cohort_tail.py")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(evaluator, folder, config, state_name="state_dict.pt"):
    import torch
    normal = json.loads((folder / "normalization.json").read_text())
    raw = evaluator.build(config)
    frozen = evaluator.FrozenProfile(raw, normal["amplitude"], normal["origin_slope"])
    frozen.load_state_dict(torch.load(folder / state_name, map_location="cpu", weights_only=True),
                           strict=True)
    for key, saved in (("amplitude", "amplitude"), ("coordinate_scale", "coordinate_scale"),
                       ("creation_slope", "origin_slope")):
        if float(getattr(frozen, key)) != normal[saved]:
            raise ValueError("Saved normalization metadata/state disagreement: " + str(folder))
    return frozen.eval(), normal


def readout(frozen, normal, program, truth, beta_ref, y, errors, evaluate):
    import numpy as np
    import torch
    with torch.no_grad():
        values = frozen(.25, torch.tensor(y)).numpy()
        beta = float(frozen.beta(.25))
    if values.shape != y.shape or not np.isfinite(values).all() or not math.isfinite(beta):
        raise ValueError("Invalid frozen profile")
    e = errors(values, truth, y)
    row = dict(beta=beta, absolute_beta_error=abs(beta - beta_ref),
               profile_error_percent=100 * e["log_grid_relative_l2"],
               physical_radius_l2_error_percent=100 * e["physical_radius_relative_l2"],
               peak_normalized_max_error_percent=100 * e["peak_normalized_maximum_error"])
    if program["tail"]:
        tail = evaluate.tail_readout(frozen.raw, normal, program["tail"])
        row["tail"] = tail
        row["tail_balance_error_percent"] = tail["tail_balance_error_percent"]
    else:
        row["tail_balance_error_percent"] = None
        row["tail_note"] = NO_TAIL
    return row


def transports(evaluator, program, raw, config):
    """Return (block parameter name, native coordinate kind, T) with c = T theta, or None."""
    import torch
    kind = program["gram"]
    if kind is None:
        return None
    if kind == "h3":
        return "correction", "gram", raw.coefficient_transport.detach().clone()
    if kind in ("poly", "asys"):
        native = program["arm"].split("_")[1]
        if native == "gram":
            return "correction", "gram", raw.coefficient_transport.detach().clone()
        os.environ["MATCHED_ARM"] = kind + "_gram"
        try:
            sibling = evaluator.build(config)
        finally:
            os.environ["MATCHED_ARM"] = program["arm"]
        return "correction", "identity", sibling.coefficient_transport.detach().clone()
    if kind == "h2_sobolev_core":
        # H2: chebyshev = core @ M with M = W @ Jac, W = sqrt(3/20) C^-1 (Sobolev Gram
        # Cholesky whitening), Jac = scaled Jacobi rows in Chebyshev coefficients.
        # Identity coordinates a = core @ W, so core = a @ W^-1. As c = T theta
        # (column form): a = W^T core, T = W^T.
        M = raw.core_to_chebyshev.detach().clone()
        size = 12
        scales = [math.sqrt((2*n+3)*(n+2)/(6*(n+1))) for n in range(size)]
        jacobi = [[1.0] + [0.0]*(size-1), [0.0, 2.0] + [0.0]*(size-2)]
        for n in range(1, size-1):  # the recurrence in H2's _core_to_chebyshev
            times_t = [0.0]*size
            times_t[1] = jacobi[n][0]
            for j in range(1, n+1):
                times_t[j-1] += .5*jacobi[n][j]
                times_t[j+1] += .5*jacobi[n][j]
            leading = (2*n+3)*(n+2)/((n+1)*(n+3))
            trailing = (n+2)/(n+3)
            jacobi.append([leading*times_t[j]-trailing*jacobi[n-1][j] for j in range(size)])
        Jac = torch.tensor([[scales[n]*v for v in row] for n, row in enumerate(jacobi)],
                           dtype=torch.float64)
        W = M @ torch.linalg.inv(Jac)
        upper = float(torch.triu(W, 1).abs().max())
        if upper > 1e-10 * float(W.abs().max()):
            raise ValueError("H2 whitening factor is not lower triangular: %g" % upper)
        return "core", "gram", W.T.contiguous()
    raise ValueError(kind)


def conditioning(evaluator, jacobian, program, frozen, config, fitted):
    import torch
    raw = frozen.raw
    for name, p in raw.named_parameters():
        p.requires_grad_(name in fitted)
    policy = json.loads((program["evaluator"] / "fit_policy.json").read_text())
    work = evaluator.core_fitting.Work(3600, 10**15)
    objective = evaluator.core_fitting.Objective(policy, policy["terminal"], work)
    objective.refresh(raw)
    r, J = jacobian.jacobian(objective, raw)
    names = [n for n, p in raw.named_parameters() if p.requires_grad]
    if names != fitted:
        raise ValueError("Fitted parameter order differs")
    sizes = [raw.get_parameter(n).numel() for n in names]

    labels = [n if size == 1 else "%s[%d]" % (n, k) for n, size in zip(names, sizes)
              for k in range(size)]

    def cond(matrix):
        """2-norm condition number; None (infinite) when a singular value is exactly zero."""
        s = torch.linalg.svdvals(matrix)
        zero = [labels[j] for j in range(matrix.shape[1]) if not bool((matrix[:, j] != 0).any())]
        row = dict(condition=float(s[0] / s[-1]) if float(s[-1]) > 0 else None,
                   singular_values=[float(v) for v in s], exactly_zero_columns=zero)
        if zero:
            keep = [j for j in range(matrix.shape[1]) if labels[j] not in zero]
            kept = torch.linalg.svdvals(matrix[:, keep])
            row["condition_without_zero_columns"] = float(kept[0] / kept[-1])
        return row

    result = dict(parameters=names, fitted_scalars=sum(sizes), sites=int(J.shape[0]),
                  residual_sum_squares=float(r.square().sum()), native=cond(J))
    transport = transports(evaluator, program, raw, config)
    if transport is None:
        result.update(native_coordinates="own (no Gram transform)", identity=result["native"],
                      gram=None,
                      gram_note="no Gram transform in this program; its own coordinates are reported as identity")
        return result
    block, kind, T = transport
    start = sum(sizes[:names.index(block)])
    width = sizes[names.index(block)]
    Jb = J[:, start:start + width]
    if kind == "gram":
        J_gram = J
        J_identity = torch.cat((J[:, :start], Jb @ torch.linalg.inv(T), J[:, start + width:]), dim=1)
    else:
        J_identity = J
        J_gram = torch.cat((J[:, :start], Jb @ T, J[:, start + width:]), dim=1)
    result.update(native_coordinates=kind, transformed_block=block,
                  transform_condition=float(torch.linalg.cond(T)),
                  identity=cond(J_identity), gram=cond(J_gram))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", choices=sorted(BY_ID), required=True)
    parser.add_argument("--lm-run", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    program = BY_ID[args.program]
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid  # see run_program.py
    fine = args.references / "fine/profile.npz"
    if sha(fine) != FINE_SHA256:
        raise ValueError("Fine bank hash differs")
    with tempfile.TemporaryDirectory(prefix="gclm-lm-score-") as temporary:
        case = Path(temporary)
        run_program.stage(program, case)
        os.environ["ASYS_SEED"] = str(program["seed"])
        if program["arm"]:
            os.environ["MATCHED_ARM"] = program["arm"]
        sys.path[:0] = [str(case), str(case / "kernel")]
        evaluator = module(case / "asys_eval.py", "score_case_asys_eval")
        import jacobian
        sys.path.insert(0, str(RELEASE / "scripts/references"))
        from fixed_point_reference import CanonicalProfile, LogProfile
        errors = module(RELEASE / "baseline/gclm/readout.py", "gclm_baseline_readout").errors
        evaluate = module(RELEASE / "experiments/gclm/evaluate.py", "gclm_release_evaluate")
        y = np.logspace(-3, 3, 257)
        with np.load(fine, allow_pickle=False) as data:
            profile = LogProfile(data["w"], data["log_values"], float(data["tail_power"]))
            truth = CanonicalProfile(profile, float(data["b"])).evaluate(y)[0]
            beta_ref = float(data["beta"])
        adam_config = json.loads((program["adam"] / "model_config.json").read_text())
        adam, adam_normal = load(evaluator, program["adam"], adam_config, program["adam_state"])
        lm_dir = args.lm_run / "fit" if (args.lm_run / "fit").is_dir() else args.lm_run
        lm_config = json.loads((lm_dir / "model_config.json").read_text())
        lm, lm_normal = load(evaluator, lm_dir, lm_config)
        fit = json.loads((lm_dir / "fit.json").read_text())
        result = dict(
            program=program["id"], group=program["group"],
            adam=readout(adam, adam_normal, program, truth, beta_ref, y, errors, evaluate),
            lm=readout(lm, lm_normal, program, truth, beta_ref, y, errors, evaluate),
            lm_jacobian_condition=conditioning(evaluator, jacobian, program, lm, lm_config,
                                               fit["fitted_parameter_names"]),
            adam_state_sha256=sha(program["adam"] / program["adam_state"]),
            lm_state_sha256=sha(lm_dir / "state_dict.pt"),
            fine_bank=dict(path=str(fine), sha256=FINE_SHA256),
            scorer_sha256={str(p.relative_to(RELEASE)): sha(p) for p in (
                HERE / "score.py", PINN / "jacobian.py",
                RELEASE / "baseline/gclm/readout.py",
                RELEASE / "scripts/references/fixed_point_reference.py",
                RELEASE / "scripts/references/integral_reference.py",
                RELEASE / "experiments/gclm/evaluate.py",
                RELEASE / "experiments/gclm/matched_coordinates/source/endpoint.py")},
            numpy=np.__version__, torch=torch.__version__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(program=program["id"], adam=result["adam"]["profile_error_percent"],
                          lm=result["lm"]["profile_error_percent"])))


if __name__ == "__main__":
    main()
