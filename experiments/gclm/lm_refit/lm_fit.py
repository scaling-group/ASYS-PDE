"""Levenberg-Marquardt replacement for core_fitting.fit, same contract and objective.

The protected evaluator calls core_fitting.fit(raw, policy, "terminal") and
uses the returned record (eligible, stop, updates, validation, ...). This
module supplies a function with the same signature and record, so the
evaluator's normalization freeze, replay and public assessment run unchanged.

What is reused unchanged from the release kernel: Work (wall and field
ceilings), Objective (support survey, 193 collocation sites, 256 quadrature
nodes, relative residual) and Objective.validate (fresh survey, doubled
resolution proxy). The residual vector r and its exact Jacobian come from the
PINN baseline's jacobian.py (sum r^2 equals Objective's value).

The damping loop is the PINN baseline's lm_phase (fit.py), adapted:
  * state kept: the last accepted step (the release fit policy keeps the last
    complete measured update; there is no best-state pick and no checkpoints);
  * the support survey and collocation mesh are refreshed before every
    iteration (the PINN lm_phase also did this);
  * the clock is the policy's Work clock: the loop stops
    validation_reserve_seconds before the policy's seconds;
  * a trial that leaves the admissible set (negative or nonfinite profile,
    nonpositive mass) is rejected, as in the PINN code.
Damping: per-tensor Marquardt scaling (RMS Jacobian column norm per parameter
tensor, floored at 1e-6 of the median), SVD solve, trial factors
1, 1/16, 4, 1/256, 16, 64, 256, 1024, 4096 on mu, Nielsen update, mu/65536
after an iteration with no accepted trial, floor 1e-20 sigma_max^2, initial
mu = initial_damping * sigma_max^2. The fit stops after stall_steps
consecutive iterations without an accepted trial, or at the time limit.
"""
import copy
import math
import time

import torch

from jacobian import jacobian

FACTORS = (1, 1 / 16, 4, 1 / 256, 16, 64, 256, 1024, 4096)


def fit(raw, cfg, phase_name, kernel):
    """Same signature/record as kernel.fit; `kernel` is the evaluator's core_fitting."""
    phase = cfg[phase_name]
    spec = phase["stages"][0]
    if len(phase["stages"]) != 1 or spec["kind"] != "lm":
        raise ValueError("LM policy expects one lm stage")
    work = kernel.Work(phase["seconds"], phase["max_field_elements"])
    objective = kernel.Objective(cfg, phase, work)
    deadline = work.deadline - phase["validation_reserve_seconds"]
    params = [p for p in raw.parameters() if p.requires_grad]
    names = [n for n, p in raw.named_parameters() if p.requires_grad]
    sizes = [p.numel() for p in params]
    committed = copy.deepcopy(raw.state_dict())
    trace, iterations, updates, initial_loss = [], 0, 0, None
    stop, failure, validation, mu, stalled = "time_limit", None, None, None, 0
    try:
        while True:
            if time.monotonic() >= deadline:
                stop = "time_limit"
                break
            objective.refresh(raw)
            r, J = jacobian(objective, raw)
            loss = float(r.square().sum())
            if initial_loss is None:
                initial_loss = loss
            if not math.isfinite(loss) or not bool(torch.isfinite(J).all()):
                raise kernel.FitUnresolved("Nonfinite residual or Jacobian")
            norms = torch.stack([c.norm() / c.shape[1] ** .5 for c in J.split(sizes, dim=1)])
            norms = norms.clamp_min(1e-6 * float(norms.median()))
            scale = torch.cat([v.expand(n) for v, n in zip(norms, sizes)])
            U, S, Vh = torch.linalg.svd(J / scale, full_matrices=False)
            g = U.T @ r
            floor = 1e-20 * float(S[0] ** 2)
            mu = max(spec["initial_damping"] * float(S[0] ** 2) if mu is None else mu, floor)
            base = torch.nn.utils.parameters_to_vector(params).detach().clone()
            accepted, trials, row = False, 0, None
            for factor in FACTORS:
                trial_mu = max(mu * factor, floor)
                coef = S / (S.square() + trial_mu) * g
                delta = -(Vh.T @ coef) / scale
                predicted = loss - float((r + J @ delta).square().sum())
                with torch.no_grad():
                    torch.nn.utils.vector_to_parameters(base + delta, params)
                trials += 1
                try:
                    trial = float(objective(raw).detach())
                except (ValueError, RuntimeError, OverflowError):
                    trial = math.inf
                if math.isfinite(trial) and trial < loss and predicted > 0:
                    rho = (loss - trial) / predicted
                    mu = max(trial_mu * max(1 / 3, 1 - (2 * rho - 1) ** 3), floor)
                    accepted = True
                    row = dict(trial_loss=trial, gain_ratio=rho, damping=trial_mu,
                               step_norm=float(delta.norm()))
                    break
                with torch.no_grad():
                    torch.nn.utils.vector_to_parameters(base, params)
                if time.monotonic() >= deadline:
                    break
            iterations += 1
            if accepted:
                committed = copy.deepcopy(raw.state_dict())
                updates += 1
                stalled = 0
            else:
                mu = max(mu / 65536, floor)
                stalled += 1
            trace.append(dict(iteration=iterations, loss=loss, accepted=accepted, trials=trials,
                              sigma_max=float(S[0]), sigma_min=float(S[-1]),
                              beta=float(raw.beta()), seconds=time.monotonic() - work.start,
                              **(row or {})))
            if stalled >= spec["stall_steps"]:
                stop = "lm_stalled"
                break
    except TimeoutError as error:
        stop = str(error)
    except (ValueError, RuntimeError, OverflowError) as error:
        stop, failure = "failed", type(error).__name__ + ": " + str(error)
    raw.load_state_dict(committed)
    if failure is None:
        try:
            validation = objective.validate(raw)
        except (TimeoutError, ValueError, RuntimeError, OverflowError) as error:
            failure = type(error).__name__ + ": " + str(error)
    eligible = failure is None and updates > 0 and validation is not None and validation["resolved"]
    return None, dict(eligible=eligible, stop=stop, failure=failure, optimizer="levenberg_marquardt",
                      initial_loss=initial_loss, updates=updates, lm_iterations=iterations,
                      closures=None, fitted_parameter_names=names,
                      fitted_parameters=sum(sizes),
                      selected_state="last_accepted_lm_step", trace=trace,
                      validation=validation, work=work.summary())
