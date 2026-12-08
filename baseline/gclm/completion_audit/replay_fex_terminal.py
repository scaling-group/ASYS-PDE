"""Replay a time-limited FEX terminal from its archived coarse initialization."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

SAVE_EVERY = 100
CHOSEN_STAGES = 20_000


def read(path):
    return json.loads(path.read_text())


def atomic_write(path, writer):
    temp = path.with_suffix(path.suffix + ".tmp")
    writer(temp)
    temp.replace(path)


def replay(folder, identity, code, out, smoke_steps):
    if (out / "result.json").exists():
        return
    sys.path.insert(0, str(code / "baseline/gclm/coordinated"))
    from evaluate_config import compose_policy

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    terminal = folder / "work/terminal" / identity
    config = read(terminal / "model_config.json")
    legacy = read(terminal / "fit.json")
    if legacy["stop"] != "fit_time":
        raise ValueError(f"Unexpected source stop {legacy['stop']}")
    spec = read(folder / "log/spec.json")
    if spec["solver"] != "fex" or spec["coordinate"] != config["coordinate"]:
        raise ValueError("Archived terminal configuration mismatch")
    candidates = read(folder / "log/search.json")["terminal"]
    origin = next(row["origin"] for row in candidates if row["identity"] == identity)
    initial = folder / "work/coarse" / origin / "state_dict.pt"
    fit_terminal(
        spec,
        config,
        initial,
        compose_policy("fex"),
        out,
        identity,
        source=folder,
        old_fit=legacy["fit"],
        smoke_steps=smoke_steps,
    )


def fit_terminal(
    spec, config, initial, policy, out, identity, *, source, old_fit=None, smoke_steps=None
):
    """Run the archived fixed update recipe from a supplied coarse state."""
    out.mkdir(parents=True, exist_ok=True)
    report = out / "result.json"
    if report.exists():
        return read(report)
    from core_fitting import Objective, Work
    from fex_arm import CoordinatedModel, CoordinatedNumerical, formula
    from fex_workflow import FrozenProfile, origin_slope

    phase = policy["terminal"]
    (schedule,) = phase["stages"]
    if schedule["kind"] != "adam" or schedule["updates"] != CHOSEN_STAGES:
        raise ValueError("Archived recipe does not prescribe 20,000 Adam steps")
    work = Work(math.inf, phase["max_field_elements"])
    objective = Objective(policy, phase, work)
    model = CoordinatedModel(config)
    model.load_state_dict(torch.load(initial, weights_only=True, map_location="cpu"))
    opt = torch.optim.Adam(model.parameters(), lr=schedule["lr"])
    checkpoint = out / "checkpoint.pt"
    step, offset, previous_seconds, initial_loss, historical_step_loss = 0, 0, 0.0, None, None
    previous_cpu = 0.0
    jobs = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        step, offset, previous_seconds = saved["step"], saved["offset"], saved["seconds"]
        initial_loss, historical_step_loss = saved["initial_loss"], saved["historical_step_loss"]
        work.fields, work.calls = saved["fields"], saved["calls"]
        objective.support = saved["support"]
        for key in ("t", "weights"):
            objective.support[key] = objective.support[key].numpy()
        objective.t, objective.w = saved["sites"].numpy(), saved["weights"]
        previous_cpu = saved.get("cpu_seconds", 0.0)
        jobs = saved["jobs"]
    job = os.environ.get("PBS_JOBID", "local")
    jobs = list(dict.fromkeys(jobs + [job]))
    start, cpu_start = time.monotonic(), time.process_time()
    entry_step = step
    old_updates = old_fit["updates"] if old_fit else None
    old_loss = old_fit["trace"][-1]["loss"] if old_fit else None

    with (out / "history.jsonl").open("a+b") as trace:
        trace.truncate(offset)
        trace.seek(0, os.SEEK_END)

        def save():
            trace.flush()
            os.fsync(trace.fileno())
            atomic_write(
                checkpoint,
                lambda path: torch.save(
                    dict(
                        state=model.state_dict(),
                        optimizer=opt.state_dict(),
                        step=step,
                        offset=trace.tell(),
                        seconds=previous_seconds + time.monotonic() - start,
                        cpu_seconds=previous_cpu + time.process_time() - cpu_start,
                        initial_loss=initial_loss,
                        historical_step_loss=historical_step_loss,
                        fields=work.fields,
                        calls=work.calls,
                        support=dict(
                            objective.support,
                            t=torch.from_numpy(objective.support["t"]),
                            weights=torch.from_numpy(objective.support["weights"]),
                        ),
                        sites=torch.from_numpy(objective.t),
                        weights=objective.w,
                        jobs=jobs,
                    ),
                    path,
                ),
            )

        while step < schedule["updates"]:
            if step % phase["refresh_updates"] == 0:
                objective.refresh(model)
            if schedule.get("cosine"):
                opt.param_groups[0]["lr"] = (
                    schedule["lr"] * 0.5 * (1 + math.cos(math.pi * step / schedule["updates"]))
                )
            work.check()
            if step >= phase["max_closures"]:
                raise RuntimeError("Archived terminal closure ceiling reached")
            opt.zero_grad(set_to_none=True)
            value = objective(model)
            if not bool(torch.isfinite(value)):
                raise FloatingPointError("Nonfinite terminal objective")
            if initial_loss is None:
                initial_loss = float(value.detach())
                if old_fit and not math.isclose(
                    initial_loss, old_fit["initial_loss"], rel_tol=1e-7, abs_tol=1e-15
                ):
                    raise ValueError(
                        "Archived coarse initialization or terminal objective did not reproduce"
                    )
            value.backward()
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError("Nonfinite terminal gradient")
            opt.step()
            loss = float(objective(model).detach())
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite measured terminal update")
            step += 1
            if step == old_updates:
                historical_step_loss = loss
            row = dict(
                step=step,
                loss=loss,
                beta=float(model.beta().detach()),
                seconds=previous_seconds + time.monotonic() - start,
                pbs_job_id=job,
            )
            trace.write((json.dumps(row, allow_nan=False) + "\n").encode())
            if step % SAVE_EVERY == 0:
                save()
            if smoke_steps and step - entry_step >= smoke_steps:
                save()
                return
        save()

    validation = objective.validate(model)
    engine = CoordinatedNumerical({}, spec, policy)
    fit = dict(
        eligible=validation["resolved"], stop="stage_limits", updates=step, validation=validation
    )
    atomic_write(
        out / "fit.json", lambda p: p.write_text(json.dumps({"fit": fit}, indent=2) + "\n")
    )
    atomic_write(out / "state_dict.pt", lambda p: torch.save(model.state_dict(), p))
    atomic_write(
        out / "model_config.json", lambda p: p.write_text(json.dumps(config, indent=2) + "\n")
    )
    atomic_write(
        out / "formula.json", lambda p: p.write_text(json.dumps(formula(model), indent=2) + "\n")
    )
    public = None
    if validation["resolved"]:
        amplitude, slope = validation["mass"], origin_slope(model)
        frozen = FrozenProfile(model, amplitude, slope)
        atomic_write(out / "frozen_state_dict.pt", lambda p: torch.save(frozen.state_dict(), p))
        normalization = dict(amplitude=amplitude, origin_slope=slope)
        atomic_write(
            out / "normalization.json",
            lambda p: p.write_text(json.dumps(normalization, indent=2) + "\n"),
        )
        public = engine.score(out)
    result = dict(
        source=str(source),
        terminal=identity,
        coarse_origin=initial.parent.name,
        older_updates=old_updates,
        old_training_loss=old_loss,
        replayed_loss_at_old_step=historical_step_loss,
        initial_loss=initial_loss,
        pbs_job_ids=jobs,
        training_seconds=previous_seconds + time.monotonic() - start,
        cpu_seconds=previous_cpu + time.process_time() - cpu_start,
        public=public,
        reference_access=False,
        **fit,
    )
    atomic_write(
        report, lambda p: p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--terminal", required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args()
    replay(args.source, args.terminal, args.code, args.out, args.smoke_steps)
