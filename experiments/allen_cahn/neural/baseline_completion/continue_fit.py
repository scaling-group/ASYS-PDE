"""Continue the originally selected Allen–Cahn fits from their last accepted state."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "end_to_end"))
from fit import base, setup  # noqa: E402

PLATEAU_STEPS = 200
PLATEAU_RTOL = 1e-4
UNCHANGED_STEPS = 50
SAVE_EVERY = 20


def store(path, writer):
    temp = path.with_suffix(path.suffix + ".tmp")
    writer(temp)
    temp.replace(path)


def fit(source, out, smoke_steps):
    out.mkdir(parents=True, exist_ok=True)
    result_file = out / "result.json"
    if result_file.exists():
        return
    legacy = json.loads((source / "fit.json").read_text())
    problem_config = legacy["config"]
    problem, model, batch = setup(
        problem_config, legacy["base_seed"], legacy["initialization_seed"], legacy["counts"]
    )
    if base.batch_hash(batch) != legacy["batch_sha256"]:
        raise ValueError("Original collocation batch hash mismatch")
    opt = base.lbfgs(model)
    checkpoint = out / "checkpoint.pt"
    history_name = out / "history.jsonl"
    job = os.environ.get("PBS_JOBID", "local")
    prior_steps = legacy["accepted_steps"]
    previous = dict(
        step=prior_steps,
        closures=legacy["closures_completed"],
        loss=None,
        seconds=0.0,
        unchanged=0,
        recent=[],
        offset=0,
        jobs=[],
        stop=None,
    )
    best_loss = legacy["best_loss"]
    best = torch.load(source / "selected.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(
        torch.load(source / "last_complete.pt", weights_only=True, map_location="cpu")
    )
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        best, best_loss, previous = saved["best"], saved["best_loss"], saved["progress"]
    step, closures, unchanged = previous["step"], previous["closures"], previous["unchanged"]
    recent, stop = previous["recent"], previous["stop"]
    jobs = list(dict.fromkeys(previous["jobs"] + [job]))
    start = time.monotonic()
    initial_step = step

    def loss():
        value = base.objective(problem, model, batch)
        if not bool(torch.isfinite(value)):
            raise FloatingPointError("Nonfinite equation objective")
        return value

    current = float(loss().detach())
    if not checkpoint.exists():
        last = json.loads((source / "history.json").read_text())[-1]
        if last["step"] != prior_steps or not math.isclose(last["loss"], current, rel_tol=1e-9):
            raise ValueError("Last accepted legacy step does not reproduce")

    with history_name.open("a+b") as rows:
        rows.truncate(previous["offset"])
        rows.seek(0, os.SEEK_END)

        def save():
            rows.flush()
            os.fsync(rows.fileno())
            progress = dict(
                step=step,
                closures=closures,
                loss=current,
                seconds=previous["seconds"] + time.monotonic() - start,
                unchanged=unchanged,
                recent=recent,
                offset=rows.tell(),
                jobs=jobs,
                stop=stop,
            )
            store(
                checkpoint,
                lambda p: torch.save(
                    dict(
                        state=model.state_dict(),
                        optimizer=opt.state_dict(),
                        best=best,
                        best_loss=best_loss,
                        progress=progress,
                    ),
                    p,
                ),
            )
            return progress

        def closure():
            nonlocal closures
            opt.zero_grad(set_to_none=True)
            value = loss()
            value.backward()
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError("Nonfinite gradient")
            closures += 1
            return value

        while stop is None:
            before = base.clone_state(model)
            opt.step(closure)
            current = float(loss().detach())
            step += 1
            if current < best_loss:
                best, best_loss = base.clone_state(model), current
            changed = any(
                not torch.equal(before[key], value) for key, value in model.state_dict().items()
            )
            unchanged = 0 if changed else unchanged + 1
            recent.append(best_loss)
            recent = recent[-(PLATEAU_STEPS + 1) :]
            row = dict(
                step=step,
                phase="lbfgs",
                loss=current,
                best_loss=best_loss,
                closure=closures,
                seconds=previous["seconds"] + time.monotonic() - start,
                pbs_job_id=job,
                unchanged=unchanged,
            )
            rows.write((json.dumps(row, allow_nan=False) + "\n").encode())
            if unchanged >= UNCHANGED_STEPS:
                stop = "unchanged_lbfgs_steps"
            elif len(recent) == PLATEAU_STEPS + 1 and best_loss >= (1 - PLATEAU_RTOL) * recent[0]:
                stop = "relative_loss_plateau"
            if (step - initial_step) % SAVE_EVERY == 0:
                save()
            if smoke_steps and step - initial_step >= smoke_steps:
                save()
                return
        progress = save()
    store(out / "selected.pt", lambda p: torch.save(best, p))
    report = dict(
        original_steps=prior_steps,
        original_phase_steps=legacy["phase_steps"],
        new_lbfgs_steps=step - prior_steps,
        best_loss=best_loss,
        original_best_loss=legacy["best_loss"],
        legacy_stop=legacy["stop"],
        initial_optimizer="fresh_LBFGS_from_last_complete",
        config=problem_config,
        parameters=legacy["parameters"],
        **progress,
    )
    store(result_file, lambda p: p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-steps", type=int)
    args = parser.parse_args()
    fit(args.source, args.out, args.smoke_steps)
