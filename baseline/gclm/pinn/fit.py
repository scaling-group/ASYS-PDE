"""One gCLM PINN fit on the shared support-aware objective.

A spec gives the stage-1 network, its optimizer phases (adam, lbfgs, lm), and
optionally a multi-stage second network with its own phases. Training uses
only the equation objective; no reference data is read. The state kept is the
checkpoint with the lowest selection loss: the shared validation's doubled
resolution training objective (385 sites, 512 nodes, fresh support survey),
which the gCLM SIGS/FEX baselines also select by. The protected export then
freezes f(y) = h((A/k) y) / A.

    python baseline/gclm/pinn/fit.py --spec spec.json --out DIR
"""
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

START, CPU_START = time.monotonic(), time.process_time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROFILE = ROOT / "configs/eve/application/asys-gclm-profile"
sys.path[:0] = [str(HERE.parent / "kernel"), str(HERE)]

import numpy as np
import torch

import core_fitting
from jacobian import jacobian, residuals
from model import build_model, coordinate, parameter_count


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


frozen_profile = _load(PROFILE / "frozen_profile.py", "gclm_protected_frozen_profile")


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def policy(seconds):
    """Shared fit policy (support survey, 193 sites, 256 nodes) with this fit's clock."""
    value = json.loads((PROFILE / "fit_policy.json").read_text())
    value["terminal"] = dict(value["terminal"], seconds=seconds, max_field_elements=10**15,
                             max_closures=10**9)
    return value


class Run:
    def __init__(self, raw, cfg, deadline, trace):
        self.raw, self.cfg, self.deadline, self.trace = raw, cfg, deadline, trace
        self.work = core_fitting.Work(max(1.0, deadline - time.monotonic()) + 3600, 10**15)
        self.objective = core_fitting.Objective(cfg, cfg["terminal"], self.work)
        self.best = (math.inf, None)
        self.updates = 0

    def trainable(self):
        return [p for p in self.raw.parameters() if p.requires_grad]

    def record(self, phase, loss):
        """Record the training loss of the current state, measured before it changes."""
        if not math.isfinite(loss):
            raise core_fitting.FitUnresolved("Nonfinite training loss")
        self.trace.append(dict(update=self.updates, phase=phase, loss=loss,
                               seconds=time.monotonic() - START))

    def checkpoint(self, phase):
        """Measure the selection loss of the current state and keep the best state."""
        try:
            check = core_fitting.Objective(self.cfg, self.cfg["terminal"], self.work).validate(self.raw)
        except core_fitting.FitUnresolved:
            return
        self.trace.append(dict(update=self.updates, phase=phase, checkpoint=True,
                               training_loss=check["coarse"], selection_loss=check["fine"],
                               beta=float(self.raw.beta()), seconds=time.monotonic() - START))
        if math.isfinite(check["fine"]) and check["fine"] < self.best[0]:
            self.best = (check["fine"], copy.deepcopy(self.raw.state_dict()))

    def gradient_phase(self, spec, end):
        kind = spec["kind"]
        optimizer, step = None, 0
        start = time.monotonic()
        while time.monotonic() < end:
            if step % self.cfg["terminal"]["refresh_updates"] == 0:
                self.checkpoint(kind)
                self.objective.refresh(self.raw)
                if kind == "lbfgs":
                    optimizer = None  # history is reset when the mesh changes
            if optimizer is None:
                if kind == "adam":
                    optimizer = torch.optim.Adam(self.trainable(), lr=spec["lr"])
                else:
                    optimizer = torch.optim.LBFGS(
                        self.trainable(), lr=1, max_iter=1, max_eval=20, history_size=20,
                        tolerance_grad=1e-14, tolerance_change=1e-18,
                        line_search_fn="strong_wolfe")
            if kind == "adam" and spec.get("cosine"):
                fraction = (time.monotonic() - start) / max(end - start, 1e-9)
                for group in optimizer.param_groups:
                    group["lr"] = spec["lr"] * .5 * (1 + math.cos(math.pi * min(fraction, 1)))
            first = []

            def closure():
                self.raw.zero_grad(set_to_none=True)
                value = self.objective(self.raw)
                value.backward()
                if not first:
                    first.append(float(value.detach()))
                return value

            if kind == "adam":
                closure()
                self.record(kind, first[0])
                optimizer.step()
            else:
                snapshot = copy.deepcopy(self.raw.state_dict())
                try:
                    optimizer.step(closure)
                except core_fitting.FitUnresolved:
                    # Line-search trial left the admissible set: restore, reset history.
                    self.raw.load_state_dict(snapshot)
                    optimizer = None
                    continue
                self.record(kind, first[0])
            step += 1
            self.updates += 1

    def lm_phase(self, spec, end):
        """Levenberg-Marquardt on r with sum(r^2) = training loss.

        Each step tries the damping mu times 1, 1/16, 4, 1/256, 16, 64, ...,
        4096 and takes the first trial that lowers the loss; Nielsen's rule then
        updates mu from the accepted value. After a step with no accepted trial
        the next step starts from mu / 65536. Trying smaller damping matters near
        convergence, where steps at the current mu are too short to change the
        loss measurably. Damping is kept above 1e-20 * sigma_max^2. Each
        parameter tensor is scaled by the RMS norm of its Jacobian columns
        (Marquardt-type scaling: beta and an epsilon-scaled later stage differ by
        orders of magnitude), floored at 1e-6 of the median tensor scale so that
        exact symmetry directions such as an output bias stay null.
        """
        mu, stalled = None, 0
        while time.monotonic() < end:
            self.objective.refresh(self.raw)
            r, J = jacobian(self.objective, self.raw)
            loss = float(r.square().sum())
            self.record("lm", loss)
            if not bool(torch.isfinite(J).all()):
                return "lm_nonfinite_jacobian"
            sizes = [p.numel() for p in self.trainable()]
            norms = torch.stack([c.norm() / c.shape[1] ** .5 for c in J.split(sizes, dim=1)])
            norms = norms.clamp_min(1e-6 * float(norms.median()))
            scale = torch.cat([v.expand(n) for v, n in zip(norms, sizes)])
            U, S, Vh = torch.linalg.svd(J / scale, full_matrices=False)
            g = U.T @ r
            floor = 1e-20 * float(S[0] ** 2)
            mu = max(spec.get("initial_damping", 1e-3) * float(S[0] ** 2) if mu is None else mu,
                     floor)
            params = self.trainable()
            base = torch.nn.utils.parameters_to_vector(params).detach().clone()
            accepted = False
            for factor in (1, 1 / 16, 4, 1 / 256, 16, 64, 256, 1024, 4096):
                trial_mu = max(mu * factor, floor)
                coef = S / (S.square() + trial_mu) * g
                delta = -(Vh.T @ coef) / scale
                predicted = loss - float((r + J @ delta).square().sum())
                torch.nn.utils.vector_to_parameters(base + delta, params)
                try:
                    trial = float(self.objective(self.raw).detach())
                except core_fitting.FitUnresolved:
                    trial = math.inf
                if math.isfinite(trial) and trial < loss and predicted > 0:
                    rho = (loss - trial) / predicted
                    mu = max(trial_mu * max(1 / 3, 1 - (2 * rho - 1) ** 3), floor)
                    accepted = True
                    break
                torch.nn.utils.vector_to_parameters(base, params)
                if time.monotonic() >= end:
                    break
            if not accepted:  # no trial in [mu/256, 4096 mu] helped: look at smaller damping next
                mu = max(mu / 65536, floor)
            self.updates += 1
            if self.updates % spec.get("checkpoint_steps", 5) == 0:
                self.checkpoint("lm")
            stalled = 0 if accepted else stalled + 1
            if stalled >= spec.get("stall_steps", 3):
                return "lm_stalled"
        return "time"

    def phases(self, phases):
        stops = []
        for spec in phases:
            end = min(time.monotonic() + spec["seconds"], self.deadline)
            if time.monotonic() >= end:
                stops.append("deadline")
                break
            if self.best[1] is not None:
                self.raw.load_state_dict(self.best[1])  # each phase starts from the best state
            if spec["kind"] == "lm":
                stops.append(self.lm_phase(spec, end))
            else:
                self.gradient_phase(spec, end)
                stops.append("time")
            self.checkpoint(spec["kind"])
        if self.best[1] is not None:
            self.raw.load_state_dict(self.best[1])
        return stops


def second_stage(raw, config, cfg, spec, work):
    """Wang & Lai (2024) magnitude/frequency rules applied to the stage-1 residual."""
    objective = core_fitting.Objective(cfg, cfg["terminal"], work)
    objective.refresh(raw)
    lo, hi = objective.support["core"]
    sites = spec.get("analysis_sites", 1025)
    dense = core_fitting.Objective(cfg, dict(cfg["terminal"], collocation=sites), work)
    dense.support = objective.support
    dense.t = np.linspace(lo, hi, sites)
    dense.w = torch.ones(sites, dtype=torch.float64)
    ratio = residuals(dense, raw).detach().numpy()  # sqrt(w)=1: unweighted relative residual
    rms = float(np.sqrt(np.mean(ratio**2)))
    spectrum = np.abs(np.fft.rfft(ratio - ratio.mean()))
    frequencies = np.fft.rfftfreq(sites, d=(hi - lo) / (sites - 1))  # cycles per unit log x
    f_t = float(frequencies[1 + int(np.argmax(spectrum[1:]))])
    magnitude = rms / (2 * math.pi * f_t)  # first-order operator in log x: eps = eps_r/(2 pi f_d)
    name = config["stages"][0]["coordinate"]
    z = coordinate(name, torch.tensor(np.exp([lo, hi]))).numpy()
    shift, stretch = float(z.mean()), float(2 / abs(z[1] - z[0]))
    zeta = np.tanh((z - shift) * stretch)
    f_zeta = f_t * (hi - lo) / abs(zeta[1] - zeta[0])
    cap = objective.phase["collocation"] / (6 * math.pi) / abs(zeta[1] - zeta[0]) * 2
    f_zeta = min(f_zeta, cap)  # Wang & Lai: N_d > 6 pi f_d on a unit-normalized domain
    stage = dict(coordinate=name, width=spec["width"], depth=spec["depth"],
                 fourier_features=spec["width"], fourier_sigma=2 * math.pi * f_zeta,
                 scale=magnitude, input_shift=shift, input_stretch=stretch, bounded=True,
                 zero_output=False, seed=spec["seed"])
    analysis = dict(residual_rms=rms, dominant_frequency_log_x=f_t,
                    dominant_frequency_input=f_zeta, frequency_cap=cap, magnitude=magnitude,
                    analysis_sites=sites, core=[lo, hi])
    return stage, analysis


def fit(spec, out):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    deadline = START + spec["seconds"] - spec.get("export_reserve_seconds", 60)
    cfg = policy(spec["seconds"])
    if spec.get("init_from"):
        source = Path(spec["init_from"])
        config = json.loads((source / "model_config.json").read_text())
        raw = build_model(config)
        raw.load_state_dict(torch.load(source / "raw_state.pt", weights_only=True), strict=True)
    else:
        config = dict(initial_beta=1.0, stages=[dict(
            coordinate=spec["coordinate"], width=spec["width"], depth=spec["depth"],
            seed=spec["seed"])])
        raw = build_model(config)
    write(out / "spec.json", spec)
    trace, stops, analysis = [], {}, None
    run = Run(raw, cfg, deadline, trace)
    failure = None
    kept_second_stage = None
    try:
        stops["stage1"] = run.phases(spec.get("phases", []))
        if spec.get("second_stage") and time.monotonic() < deadline:
            first = (run.best[0], config, copy.deepcopy(raw.state_dict()))
            stage, analysis = second_stage(raw, config, cfg, spec["second_stage"], run.work)
            config = dict(config, stages=config["stages"] + [stage])
            state = raw.state_dict()
            raw = build_model(config)
            missing = raw.load_state_dict(state, strict=False)
            if missing.unexpected_keys or any(not k.startswith("stages.%d." % (len(config["stages"]) - 1))
                                              for k in missing.missing_keys):
                raise RuntimeError("Unexpected stage state keys")
            for stage_module in raw.stages[:-1]:
                stage_module.requires_grad_(False)
            run = Run(raw, cfg, deadline, trace)
            run.updates = len(trace)
            stops["stage2"] = run.phases(spec["second_stage"]["phases"])
            kept_second_stage = run.best[0] < first[0]
            if not kept_second_stage:  # the second network did not lower the selection loss
                config, raw = first[1], build_model(first[1])
                raw.load_state_dict(first[2], strict=True)
    except (core_fitting.FitUnresolved, TimeoutError, ValueError, RuntimeError,
            OverflowError) as error:
        failure = type(error).__name__ + ": " + str(error)
        if run.best[1] is not None:
            raw.load_state_dict(run.best[1])
    validation, normalization = None, None
    try:
        work = core_fitting.Work(600, 10**15)
        validation = core_fitting.Objective(cfg, cfg["terminal"], work).validate(raw)
        slope = frozen_profile.origin_slope(raw)
        amplitude = validation["mass"]
        frozen = frozen_profile.FrozenProfile(raw, amplitude, slope)
        normalization = dict(amplitude=amplitude, origin_slope=slope,
                             coordinate_scale=amplitude / slope, beta=float(raw.beta()))
    except (TimeoutError, core_fitting.FitUnresolved, ValueError, RuntimeError, OverflowError) as error:
        failure = (failure + "; " if failure else "") + type(error).__name__ + ": " + str(error)
    eligible = validation is not None and validation["resolved"] and normalization is not None
    write(out / "model_config.json", config)
    torch.save(raw.state_dict(), out / "raw_state.pt")
    replay = None
    if eligible:
        write(out / "normalization.json", normalization)
        torch.save(frozen.state_dict(), out / "state_dict.pt")
        rebuilt = frozen_profile.FrozenProfile(build_model(config), normalization["amplitude"],
                                               normalization["origin_slope"])
        rebuilt.load_state_dict(torch.load(out / "state_dict.pt", weights_only=True), strict=True)
        y = torch.tensor(np.logspace(-3, 3, 33))
        with torch.no_grad():
            replay = bool(torch.equal(frozen.profile(y), rebuilt.profile(y)))
        eligible = replay
    with (out / "trace.jsonl").open("w") as handle:
        for row in trace:
            handle.write(json.dumps(row) + "\n")
    result = dict(
        name=spec.get("name"), eligible=eligible, failure=failure, stops=stops,
        training_loss=validation["coarse"] if validation else None,
        selection_loss=validation["fine"] if validation else None,
        lowest_recorded_training_loss=min((r["loss"] for r in trace if "loss" in r), default=None),
        parameters=parameter_count(raw),
        trainable_parameters=sum(p.numel() for p in raw.parameters() if p.requires_grad),
        beta=float(raw.beta()), updates=len(trace), second_stage=analysis,
        kept_second_stage=kept_second_stage,
        replay_exact=replay, validation=validation, reference_access=False,
        wall_seconds=time.monotonic() - START, cpu_seconds=time.process_time() - CPU_START)
    write(out / "fit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    spec = json.loads(args.spec.read_text())
    result = fit(spec, args.out)
    print(json.dumps({k: result[k] for k in ("name", "eligible", "training_loss", "beta",
                                             "wall_seconds", "failure")}), flush=True)


if __name__ == "__main__":
    main()
