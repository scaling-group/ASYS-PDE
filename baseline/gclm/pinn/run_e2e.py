"""One end-to-end gCLM PINN run: tuning sweep, selection, final fits, selection.

Started once; it makes every decision itself from the plan and equation losses.
No reference data is read. Each fit is a separate one-thread process.

  1. Sweep: every (input coordinate, architecture, optimizer schedule) in the
     plan is trained from the starter for the sweep allowance, all concurrently.
  2. The `top` sweep fits with the lowest selection loss are continued with the
     last optimizer kind of their own schedule, once as a single network and
     once with a multi-stage second network, until the run allowance ends.
  3. The fit with the lowest selection loss among all eligible fits is the
     run's result.

    python baseline/gclm/pinn/run_e2e.py --run 0 --out DIR
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

START = time.monotonic()
HERE = Path(__file__).resolve().parent


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def log(out, message):
    line = "%9.1f s  %s" % (time.monotonic() - START, message)
    print(line, flush=True)
    with (out / "driver.log").open("a") as handle:
        handle.write(line + "\n")


def phases(schedule, seconds):
    result = []
    for item in schedule:
        spec = {k: v for k, v in item.items() if k != "fraction"}
        spec["seconds"] = item["fraction"] * seconds
        result.append(spec)
    return result


def run_pool(out, jobs, workers, deadline):
    """Run fit specs as one-thread subprocesses, at most `workers` at once."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    pending, running, results = list(jobs), {}, {}
    while pending or running:
        while pending and len(running) < workers:
            spec = pending.pop(0)
            folder = out / "fits" / spec["name"]
            spec_path = out / "specs" / (spec["name"] + ".json")
            write(spec_path, spec)
            handle = (out / "logs" / (spec["name"] + ".log")).open("w")
            process = subprocess.Popen(
                [sys.executable, str(HERE / "fit.py"), "--spec", str(spec_path), "--out", str(folder)],
                stdout=handle, stderr=subprocess.STDOUT, env=env)
            running[spec["name"]] = (process, handle, time.monotonic() + spec["seconds"] + 300, folder)
            log(out, "start " + spec["name"])
        time.sleep(5)
        for name, (process, handle, limit, folder) in list(running.items()):
            now = time.monotonic()
            if process.poll() is None and (now > limit or now > deadline):
                process.kill()
                log(out, "killed " + name)
            if process.poll() is not None:
                handle.close()
                path = folder / "fit.json"
                results[name] = json.loads(path.read_text()) if path.exists() else dict(
                    name=name, eligible=False, failure="no fit.json (exit %s)" % process.returncode)
                results[name]["folder"] = str(folder)
                del running[name]
                log(out, "done %s eligible=%s selection=%s" % (
                    name, results[name].get("eligible"), results[name].get("selection_loss")))
    return results


def ranked(results):
    good = [r for r in results.values()
            if r.get("eligible") and isinstance(r.get("selection_loss"), float)]
    return sorted(good, key=lambda r: (r["selection_loss"], r["name"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=HERE / "e2e_plan.json")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for name in ("fits", "specs", "logs"):
        (out / name).mkdir()
    plan = json.loads(args.plan.read_text())
    write(out / "plan.json", plan)
    deadline = START + plan["budget_seconds"]
    workers = plan["workers"]
    seed = plan["seed_base"] + 100 * args.run
    sweep = plan["sweep"]
    jobs = []
    combos = itertools.product(sweep["coordinates"], sweep["architectures"], sweep["optimizers"])
    for index, (coordinate, (width, depth), optimizer) in enumerate(combos):
        jobs.append(dict(
            name="sweep-%s-w%d-d%d-%s" % (coordinate, width, depth, optimizer),
            seed=seed + index, coordinate=coordinate, width=width, depth=depth,
            optimizer=optimizer, seconds=sweep["seconds"],
            export_reserve_seconds=plan["export_reserve_seconds"],
            phases=phases(sweep["optimizers"][optimizer],
                          sweep["seconds"] - plan["export_reserve_seconds"])))
    log(out, "run %d: %d sweep fits, %d workers, seed %d" % (args.run, len(jobs), workers, seed))
    results = run_pool(out, jobs, workers, deadline)
    order = ranked(results)
    final = plan["final"]
    remaining = deadline - time.monotonic() - final["reserve_seconds"]
    finals = []
    for rank, row in enumerate(order[:final["top"]]):
        spec = json.loads((out / "specs" / (row["name"] + ".json")).read_text())
        kind = spec["phases"][-1]["kind"]
        seconds = remaining
        body = seconds - plan["export_reserve_seconds"]
        base = dict(init_from=row["folder"], seconds=seconds, coordinate=spec["coordinate"],
                    width=spec["width"], depth=spec["depth"], optimizer=spec["optimizer"],
                    export_reserve_seconds=plan["export_reserve_seconds"], parent=row["name"])
        finals.append(dict(base, name="final-%d-single" % rank,
                           phases=[dict(kind=kind, seconds=f * body)
                                   for f in final["single_stage_fractions"]]))
        multi = final["multi_stage_fractions"]
        finals.append(dict(base, name="final-%d-multi" % rank,
                           phases=[dict(kind=kind, seconds=multi["stage1"] * body)],
                           second_stage=dict(width=spec["width"], depth=spec["depth"],
                                             seed=spec["seed"] + 50,
                                             phases=[dict(kind=kind, seconds=multi["stage2"] * body)])))
    log(out, "sweep ranking: " + ", ".join("%s=%.3e" % (r["name"], r["selection_loss"]) for r in order))
    if finals and remaining > final["min_seconds"]:
        results.update(run_pool(out, finals, workers, deadline))
    order = ranked(results)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = dict(
        run=args.run, seed=seed, workers=workers, budget_seconds=plan["budget_seconds"],
        wall_seconds=time.monotonic() - START,
        child_cpu_seconds=usage.ru_utime + usage.ru_stime,
        selected=order[0]["name"] if order else None,
        selected_folder=order[0]["folder"] if order else None,
        ranking=[dict(name=r["name"], selection_loss=r["selection_loss"],
                      training_loss=r["training_loss"], beta=r["beta"],
                      parameters=r["parameters"], wall_seconds=r["wall_seconds"],
                      cpu_seconds=r["cpu_seconds"]) for r in order],
        fits={k: {key: v.get(key) for key in ("eligible", "failure", "selection_loss",
                                               "training_loss", "parameters", "wall_seconds",
                                               "cpu_seconds", "stops", "kept_second_stage",
                                               "second_stage", "folder")}
              for k, v in results.items()},
        reference_access=False)
    write(out / "summary.json", summary)
    log(out, "selected %s; wall %.1f s; child CPU %.1f s" % (
        summary["selected"], summary["wall_seconds"], summary["child_cpu_seconds"]))


if __name__ == "__main__":
    main()
