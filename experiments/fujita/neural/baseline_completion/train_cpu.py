"""Run the step-counted Fujita recipe on the CPU-selected configurations in float64."""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "strong"))

import fit as cpu  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ADAM_STEPS = 200_000
LBFGS_STEPS = 20_000
VALIDATE_EVERY = 1000
SAVE_EVERY = 100
OBJECTIVE_FIELDS = (
    "uniform",
    "core",
    "lam_u",
    "lam_c",
    "eps_index",
    "active_bins",
    "frozen",
    "last_weights",
)


def write_atomic(path, writer):
    temp = path.with_suffix(path.suffix + ".tmp")
    writer(temp)
    temp.replace(path)


def write_result(out, old, original, best, validations, events, final, adam_steps):
    result_path = out / "run.json"
    write_atomic(out / "selected.pt", lambda p: torch.save(best["state"], p))
    report = dict(
        run=old["run"],
        pilot=False,
        config=old["config"],
        selected_config=old["selected_config"],
        selected_seed=original["seed"],
        selected_fit=original["name"],
        parameters=original["parameters"],
        selected_validation_loss=best["row"]["validation_loss"],
        selected_training_loss=best["row"]["training_loss"],
        selected=best["row"],
        initial_validation_loss=validations[0]["validation_loss"],
        legacy_selected_validation_loss=original["selected_validation_loss"],
        adam_steps=adam_steps,
        lbfgs_steps=final["step"] - adam_steps,
        validation=validations,
        events=events,
        precision="float64",
        device="cpu",
        reference_access=False,
        files_opened=cpu.audit.opened(),
        **final,
    )
    write_atomic(
        result_path, lambda p: p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    )


def export_post_recipe_stop(source, out, finalist):
    if (out / "run.json").exists():
        return
    old = json.loads(source.read_text())
    original = next(row for row in old["final"] if row["name"] == finalist)
    saved = torch.load(out / "checkpoint.pt", weights_only=True, map_location="cpu")
    progress = saved["progress"]
    if saved["adam_steps"] != ADAM_STEPS or progress["step"] <= ADAM_STEPS + LBFGS_STEPS:
        raise ValueError(f"Checkpoint has not passed the original recipe at {out}")
    best, validations = saved["best"], saved["validations"]
    if best["row"] != min(validations, key=lambda row: row["validation_loss"]):
        raise ValueError(f"Best state does not match the validation history at {out}")
    if not all(torch.isfinite(weight).all() for weight in best["state"].values()):
        raise ValueError(f"Nonfinite selected parameters at {out}")
    final = dict(progress, stop=progress["stop"] or "post_recipe_lbfgs_stop")
    write_result(out, old, original, best, validations, saved["events"], final, ADAM_STEPS)


def fit(source, out, adam_steps, lbfgs_steps, smoke_steps, finalist):
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "run.json"
    if result_path.exists():
        return
    if lbfgs_steps <= 0:
        raise ValueError("L-BFGS step limit must be positive")
    lbfgs_end = adam_steps + lbfgs_steps
    old = json.loads(source.read_text())
    finalist = finalist or old["selected_fit"]
    original = next(row for row in old["final"] if row["name"] == finalist)
    cfg, chosen = old["config"], old["selected_config"]
    seed = original["seed"]
    if any(original[key] != chosen[key] for key in ("arm", "inputs", "depth", "width")):
        raise ValueError("Finalist configuration differs from the original sweep winner")
    arm = chosen["arm"]
    if arm != "causal":
        raise ValueError("The selected original CPU fits use the causal arm")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    problem = cpu.Problem("cpu")
    model = cpu.StrongNeural(
        seed, chosen["depth"], chosen["width"], chosen["inputs"], cfg["fourier_scale"]
    )
    (uniform, _, _), core, _ = cpu.dense_batch(problem, blocks=8)
    val_u = problem.batch(count=cpu.VALIDATION_UNIFORM, seed=old["validation_seeds"][0])[0]
    val_c = problem.core_points(cpu.VALIDATION_CORE, old["validation_seeds"][1])
    objective = cpu.Objective(problem, model, arm, uniform, core)
    refresh_steps = [
        round(adam_steps * j / (cpu.REFRESHES + 1)) for j in range(1, cpu.REFRESHES + 1)
    ]
    checkpoint = out / "checkpoint.pt"
    best, validations, events = {}, [], []
    progress = dict(
        step=0, phase="adam", next_refresh=0, unchanged=0, offset=0, seconds=0.0, jobs=[], stop=None
    )
    if checkpoint.exists():
        saved = torch.load(checkpoint, weights_only=True)
        if saved["adam_steps"] != adam_steps:
            raise ValueError("Checkpoint Adam schedule differs from requested schedule")
        if saved.get("lbfgs_update_limit", lbfgs_steps) != lbfgs_steps:
            raise ValueError("Checkpoint L-BFGS schedule differs from requested schedule")
        if saved["progress"]["step"] > lbfgs_end:
            raise ValueError("Checkpoint is past the requested L-BFGS step limit")
        model.load_state_dict(saved["state"])
        fields = saved["objective"]
        objective.add(fields["uniform"][len(uniform) :], fields["core"][len(core) :])
        for field in OBJECTIVE_FIELDS[2:]:
            setattr(objective, field, fields[field])
        best, validations, events, progress = (
            saved[k] for k in ("best", "validations", "events", "progress")
        )
    step, phase, next_refresh, unchanged, stop = (
        progress[key] for key in ("step", "phase", "next_refresh", "unchanged", "stop")
    )
    start = time.monotonic()

    def wall():
        return progress["seconds"] + time.monotonic() - start

    job = os.environ.get("PBS_JOBID", "local")
    jobs = list(dict.fromkeys(progress["jobs"] + [job]))

    def optimizer(name):
        if name == "adam":
            return torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        return torch.optim.LBFGS(
            model.parameters(),
            lr=0.5,
            max_iter=1,
            max_eval=25,
            history_size=20,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

    opt = optimizer(phase)
    if checkpoint.exists():
        opt.load_state_dict(saved["optimizer"])

    def validate(label):
        value = cpu.equation(problem, model, val_u, val_c)
        training = cpu.equation(problem, model, objective.uniform, objective.core)
        if not math.isfinite(value + training):
            raise FloatingPointError("Nonfinite equation loss")
        row = dict(
            step=step, phase=label, validation_loss=value, training_loss=training, seconds=wall()
        )
        validations.append(row)
        if not best or value < best["row"]["validation_loss"]:
            best.update(row=row, state=cpu.snapshot(model))
        print(json.dumps(row), flush=True)

    closure_eq = []

    def closure():
        opt.zero_grad(set_to_none=True)
        value, eq = objective()
        if not bool(torch.isfinite(value)) or not math.isfinite(eq):
            raise FloatingPointError("Nonfinite training objective")
        value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite training gradient")
        closure_eq.append(eq)
        return value

    with (out / "history.jsonl").open("a+b") as rows:
        rows.truncate(progress["offset"])
        rows.seek(0, os.SEEK_END)

        def save():
            rows.flush()
            os.fsync(rows.fileno())
            current = dict(
                step=step,
                phase=phase,
                next_refresh=next_refresh,
                unchanged=unchanged,
                offset=rows.tell(),
                seconds=wall(),
                jobs=jobs,
                stop=stop,
            )
            write_atomic(
                checkpoint,
                lambda p: torch.save(
                    dict(
                        adam_steps=adam_steps,
                        lbfgs_update_limit=lbfgs_steps,
                        state=model.state_dict(),
                        optimizer=opt.state_dict(),
                        objective={k: getattr(objective, k) for k in OBJECTIVE_FIELDS},
                        best=best,
                        validations=validations,
                        events=events,
                        progress=current,
                    ),
                    p,
                ),
            )
            return current

        if not validations:
            validate("start")
        initial_step = step
        if step == lbfgs_end and stop is None:
            validate("end")
            stop = "lbfgs_step_limit"
        while stop is None:
            if phase == "adam" and step == adam_steps:
                validate("adam_end")
                phase = "lbfgs"
                balance = objective.update_lambdas()
                objective.freeze()
                opt = optimizer(phase)
                events.append(
                    dict(
                        event="adam_to_lbfgs",
                        step=step,
                        balance=balance,
                        weights=objective.frozen.tolist(),
                    )
                )
            if phase == "adam":
                while next_refresh < cpu.REFRESHES and step >= refresh_steps[next_refresh]:
                    j = next_refresh + 1
                    pool_u = problem.batch(count=cpu.POOL, seed=seed * 1000 + j)[0]
                    pool_c = problem.core_points(cpu.POOL, seed * 1000 + 100 + j)
                    rng = np.random.default_rng(seed * 1000 + 200 + j)
                    new_u = cpu.rar_d(problem, model, objective, pool_u, rng, cpu.ADD_UNIFORM)
                    new_c = cpu.rar_d(problem, model, objective, pool_c, rng, cpu.ADD_CORE)
                    objective.add(new_u, new_c)
                    events.append(
                        dict(
                            event="rar_d",
                            refresh=j,
                            step=step,
                            added_uniform_sha256=cpu.sha(new_u),
                            added_core_sha256=cpu.sha(new_c),
                        )
                    )
                    next_refresh = j
                fraction = step / adam_steps
                lr = cfg["lr"]
                opt.param_groups[0]["lr"] = lr / 10 + (lr - lr / 10) * 0.5 * (
                    1 + math.cos(math.pi * fraction)
                )
                closure_eq.clear()
                value = closure()
                opt.step()
                step += 1
                if step % cpu.WEIGHT_EVERY == 0:
                    objective.update_lambdas()
                if (
                    objective.eps_index < len(cpu.EPSILONS) - 1
                    and float(objective.last_weights.min()) > cpu.DELTA
                ):
                    objective.eps_index += 1
                    events.append(
                        dict(event="epsilon", step=step, epsilon=cpu.EPSILONS[objective.eps_index])
                    )
            else:
                before = cpu.snapshot(model)
                closure_eq.clear()
                value = opt.step(closure)
                step += 1
                unchanged = (
                    unchanged + 1
                    if all(torch.equal(v, model.state_dict()[key]) for key, v in before.items())
                    else 0
                )
            row = dict(
                step=step,
                phase=phase,
                objective=float(value.detach()),
                training_loss=closure_eq[0],
                seconds=wall(),
                epsilon=cpu.EPSILONS[objective.eps_index],
                lam_u=objective.lam_u,
                lam_c=objective.lam_c,
                pbs_job_id=job,
            )
            rows.write((json.dumps(row, allow_nan=False) + "\n").encode())
            validation_stride = VALIDATE_EVERY if phase == "adam" else VALIDATE_EVERY // 10
            if step % validation_stride == 0:
                validate(phase)
            if phase == "lbfgs" and (unchanged >= cpu.UNCHANGED_STOP or step == lbfgs_end):
                validate("end")
                stop = "unchanged_lbfgs_steps" if unchanged >= cpu.UNCHANGED_STOP else "lbfgs_step_limit"
            if step % SAVE_EVERY == 0:
                save()
            if smoke_steps and stop is None and step - initial_step >= smoke_steps:
                save()
                return
        final = save()
    write_result(out, old, original, best, validations, events, final, adam_steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--finalist", help="Original final fit ID, defaults to the original winner")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--export-post-recipe-stop", action="store_true")
    parser.add_argument("--lbfgs-steps", type=int, default=LBFGS_STEPS)
    args = parser.parse_args()
    if args.export_post_recipe_stop:
        if args.finalist is None:
            parser.error("--finalist is required when exporting a stopped checkpoint")
        export_post_recipe_stop(args.source, args.out, args.finalist)
    else:
        fit(
            args.source,
            args.out,
            adam_steps=32 if args.smoke else ADAM_STEPS,
            lbfgs_steps=args.lbfgs_steps,
            smoke_steps=20 if args.smoke else None,
            finalist=args.finalist,
        )
