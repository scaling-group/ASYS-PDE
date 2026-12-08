"""Replay a frozen FEX specification with 7,200 s coarse search and four terminals."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from archive_paths import archive_path
from replay_fex_terminal import CHOSEN_STAGES, atomic_write, fit_terminal, read

COARSE_SECONDS = 7200
POOL_SIZE = 4
MAX_BATCHES = 100_000


def write(path, data):
    atomic_write(
        path, lambda temp: temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    )


def append(handle, data):
    handle.write((json.dumps(data, allow_nan=False) + "\n").encode())
    handle.flush()


def coarse_search(spec, policy, out, single_batch=False):
    from fex_arm import CoordinatedNumerical
    from run import clean

    settings = spec["settings"]
    depth, seed = settings["depth"], spec["seed"]
    engine = CoordinatedNumerical({}, spec, policy)
    pool = engine.Pool(POOL_SIZE)
    controller, optimizer = engine.controller(depth, seed)
    phase = policy["coarse"]
    per_fit = phase["seconds"]
    root = out / "coarse"
    root.mkdir(exist_ok=True)
    result_path, checkpoint = out / "coarse-result.json", out / "coarse-checkpoint.pt"
    if result_path.exists():
        return read(result_path)

    progress = dict(
        batch=0,
        attempts=0,
        failures=0,
        fit_seconds=0.0,
        elapsed=0.0,
        cpu_seconds=0.0,
        attempts_offset=0,
        controller_offset=0,
        stop=None,
        jobs=[],
    )
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        progress = state["progress"]
        controller.load_state_dict(state["controller"])
        controller.generator.set_state(state["rng"])
        optimizer.load_state_dict(state["optimizer"])
        pool.entries = state["pool"]
    # A dead job may leave files from one batch beyond the last committed controller update.
    dangling = [
        path
        for path in root.glob("proposal-*")
        if int(path.name.removeprefix("proposal-")) >= progress["attempts"]
    ]
    if dangling:
        abandoned = out / "interrupted" / str(time.time_ns())
        abandoned.mkdir(parents=True)
        for path in dangling:
            path.rename(abandoned / path.name)

    job = os.environ.get("PBS_JOBID", "local")
    if job not in progress["jobs"]:
        progress["jobs"].append(job)
    start, cpu_start = time.monotonic(), time.process_time()
    previous_wall, previous_cpu = progress["elapsed"], progress["cpu_seconds"]

    def elapsed():
        return previous_wall + time.monotonic() - start

    with (
        (out / "attempts.jsonl").open("a+b") as attempts,
        (out / "controller.jsonl").open("a+b") as batches,
    ):
        for handle, key in ((attempts, "attempts_offset"), (batches, "controller_offset")):
            handle.truncate(progress[key])
            handle.seek(0, os.SEEK_END)

        def save():
            for handle in (attempts, batches):
                os.fsync(handle.fileno())
            progress.update(
                elapsed=elapsed(),
                cpu_seconds=previous_cpu + time.process_time() - cpu_start,
                attempts_offset=attempts.tell(),
                controller_offset=batches.tell(),
            )
            atomic_write(
                checkpoint,
                lambda temp: torch.save(
                    dict(
                        progress=progress,
                        pool=pool.entries,
                        controller=controller.state_dict(),
                        optimizer=optimizer.state_dict(),
                        rng=controller.generator.get_state(),
                    ),
                    temp,
                ),
            )

        if not checkpoint.exists():
            save()
        while progress["stop"] is None:
            actions = engine.sample(controller, settings["batch_size"])
            attempted, rewards = [], []
            for action in actions:
                if (
                    min(COARSE_SECONDS - elapsed(), COARSE_SECONDS - progress["fit_seconds"])
                    < per_fit
                ):
                    progress["stop"] = "coarse_budget"
                    break
                ordinal = progress["attempts"]
                identity = f"proposal-{ordinal:05d}"
                config = dict(
                    depth=depth,
                    actions=action,
                    seed=1_000_000 + depth * 100_000 + seed * 10_000 + ordinal,
                    initial_beta=spec["initial_beta"],
                    initial_sd=settings["initial_sd"],
                )
                fit = engine.fit(root / identity, config, phase["stages"], per_fit)
                loss = fit["selection_loss"] if fit["completed"] else None
                pool.add(identity, action, loss)
                attempted.append(action)
                rewards.append(engine.reward(loss))
                progress["fit_seconds"] += fit["seconds"]
                progress["attempts"] += 1
                progress["failures"] += not fit["completed"]
                append(
                    attempts,
                    clean(
                        dict(
                            ordinal=ordinal,
                            identity=identity,
                            actions=action,
                            fit=fit,
                            cumulative_fitting_seconds=progress["fit_seconds"],
                            elapsed_seconds=elapsed(),
                            pbs_job_id=job,
                        )
                    ),
                )
            loss = (
                engine.update(controller, optimizer, attempted, rewards)
                if len(attempted) >= 2
                else None
            )
            progress["batch"] += 1
            append(
                batches,
                dict(
                    batch=progress["batch"],
                    attempted=len(attempted),
                    rewards=rewards,
                    policy_loss=loss,
                    pbs_job_id=job,
                ),
            )
            if progress["batch"] == MAX_BATCHES and not progress["stop"]:
                progress["stop"] = "batch_limit"
            save()
            if single_batch:
                return None
    if len(pool.entries) != POOL_SIZE:
        raise ValueError(f"Retained {len(pool.entries)} of {POOL_SIZE} required coarse states")
    result = dict(pool=pool.entries, **progress)
    write(result_path, result)
    return result


def bind_case(row, archive_root=None, server=None):
    source = archive_path(row["source"], archive_root, server)
    spec_bytes = (source / "log/spec.json").read_bytes()
    config = (source / "solver/solver_config.yaml").read_bytes()
    hashes = ((spec_bytes, "archived_spec_sha256"), (config, "solver_config_sha256"))
    if any(hashlib.sha256(data).hexdigest() != row[key] for data, key in hashes):
        raise ValueError(f"Source identity changed for {source}")
    spec = json.loads(spec_bytes)
    if spec != row["solver_spec"] or spec["solver"] != "fex":
        raise ValueError(f"Unrecognized frozen FEX spec in {source}")
    return dict(spec, coarse_seconds=COARSE_SECONDS, pool=POOL_SIZE)


def run_case(row, out, single_batch=False, archive_root=None, server=None):
    from evaluate_config import assess, compose_policy
    from run import choose
    from select_fex import load_terminal

    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists():
        return
    spec = bind_case(row, archive_root, server)
    policy = compose_policy("fex")
    coarse = coarse_search(spec, policy, out, single_batch=single_batch)
    if single_batch:
        return
    terminals = []
    for number, candidate in enumerate(coarse["pool"]):
        origin = out / "coarse" / candidate["identity"]
        identity = f"terminal-{number:02d}"
        endpoint = out / "terminal" / identity
        fitted = fit_terminal(
            spec,
            read(origin / "model_config.json"),
            origin / "state_dict.pt",
            policy,
            endpoint,
            identity,
            source=row["source"],
        )
        if fitted["stop"] != "stage_limits" or fitted["updates"] != CHOSEN_STAGES:
            raise ValueError(f"Unexpected termination at {endpoint}")
        terminals.append(
            dict(
                identity=identity,
                path=str(endpoint),
                fit={"completed": fitted["eligible"]},
                public=fitted["public"],
                updates=fitted["updates"],
                coarse_origin=candidate["identity"],
                seconds=fitted["training_seconds"],
                cpu_seconds=fitted["cpu_seconds"],
            )
        )
    selected = choose(terminals)
    score, residual_rms = None, None
    if selected:
        model, normalization = load_terminal(out / "terminal" / selected)
        _, assessment, _ = assess(model, normalization["amplitude"], normalization["origin_slope"])
        if assessment["status"] == "qualified" and assessment["score"] is not None:
            score = -float(assessment["score"])
            residual_rms = assessment["anchors"][0]["residual_rms"]
    write(
        result_path,
        dict(
            run=row["run"],
            rank=row["rank"],
            workspace=row["workspace"],
            solver_seed=spec["seed"],
            original_score=row["matched_score"],
            score=score,
            residual_rms=residual_rms,
            selected=selected,
            coarse=coarse,
            terminal=terminals,
            cpu_seconds=coarse["cpu_seconds"] + sum(t["cpu_seconds"] for t in terminals),
            reference_access=False,
        ),
    )


def report(manifest, completed, root, references, output, archive_root=None, server=None):
    from evaluate_config import assess
    from fex_workflow import FrozenProfile
    from posthoc import reference
    from select_fex import load_terminal

    selected = []
    completed_rows = read(completed)
    if isinstance(completed_rows, dict):
        completed_rows = completed_rows["selections"]
    for old in completed_rows:
        inputs = [row for row in manifest if row["run"] == old["run"]]
        cases = [read(root / f"{row['run']}-r{row['rank']}" / "result.json") for row in inputs]
        qualified = [r for r in cases if r["score"] is not None]
        winner = max(qualified, key=lambda r: r["score"]) if qualified else None
        original = next(
            row for row in old["candidates"] if row["workspace"] == old["original_winner"]
        )
        original_path = archive_path(original["source"], archive_root, server)
        original_assessment = read(original_path / "log/public.json")
        completed_path = archive_path(old["winner"]["path"], archive_root, server)
        completed_model, normalization = load_terminal(completed_path)
        _, completed_assessment, _ = assess(
            completed_model, normalization["amplitude"], normalization["origin_slope"]
        )
        if completed_assessment["status"] != "qualified":
            raise ValueError(f"Completed terminal assessment did not replay for {old['run']}")
        stages = dict(
            matched_budget=dict(
                workspace=old["original_winner"],
                score=old["original_score"],
                residual_rms=original_assessment["anchors"][0]["residual_rms"],
                relative_l2=old["original_relative_l2"],
                absolute_beta_error=old["original_abs_beta_error"],
            ),
            completed_terminal=dict(
                workspace=old["winner"]["workspace"],
                score=old["winner"]["completed_score"],
                residual_rms=completed_assessment["anchors"][0]["residual_rms"],
                relative_l2=old["winner"]["relative_l2"],
                absolute_beta_error=old["winner"]["absolute_beta_error"],
                winner_changed=old["winner"]["workspace"] != old["original_winner"],
            ),
            extended_coarse=None,
        )
        selected.append((dict(run=old["run"], **stages, cases=cases), winner))

    # Reference fields enter only after all selections have been made.
    truth, beta_ref = reference(references / "fine")
    radius = np.logspace(-3, 3, 257)
    target = truth.evaluate(radius)[0]
    for row, winner in selected:
        if winner is None:
            continue
        path = root / f"{winner['run']}-r{winner['rank']}" / "terminal" / winner["selected"]
        raw, normal = load_terminal(path)
        profile = FrozenProfile(raw, normal["amplitude"], normal["origin_slope"])
        with torch.no_grad():
            values = profile.profile(torch.tensor(radius)).numpy()
        row["extended_coarse"] = dict(
            workspace=winner["workspace"],
            score=winner["score"],
            residual_rms=winner["residual_rms"],
            solver_seed=winner["solver_seed"],
            matched_rank=winner["rank"],
            relative_l2=float(np.linalg.norm(values - target) / np.linalg.norm(target)),
            absolute_beta_error=abs(float(raw.beta().detach()) - beta_ref),
            winner_changed=winner["workspace"] != row["matched_budget"]["workspace"],
            winner_changed_vs_completed=winner["workspace"]
            != row["completed_terminal"]["workspace"],
            aggregate_replay_cpu_seconds=sum(case["cpu_seconds"] for case in row["cases"]),
        )
    write(output, [row for row, _ in selected])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--archive-root", type=Path, help="Directory for <scratch> in archived paths"
    )
    parser.add_argument("--pbs-server", help="Scheduler suffix used by archived replay directories")
    sub = parser.add_subparsers(dest="mode", required=True)
    case = sub.add_parser("case")
    case.add_argument("key")
    case.add_argument("--single-batch", action="store_true")
    score = sub.add_parser("report")
    score.add_argument("--terminal-completed", type=Path, required=True)
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code / "baseline/gclm/coordinated"))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # This loads the pinned solver and establishes its own import path for the public assessor.
    import fex_arm  # noqa: F401

    manifest = read(args.manifest)
    if args.mode == "report":
        report(
            manifest,
            args.terminal_completed,
            args.root,
            args.references,
            args.output,
            archive_root=args.archive_root,
            server=args.pbs_server,
        )
    else:
        row = next(row for row in manifest if f"{row['run']}-r{row['rank']}" == args.key)
        run_case(
            row,
            args.root / args.key,
            single_batch=args.single_batch,
            archive_root=args.archive_root,
            server=args.pbs_server,
        )


if __name__ == "__main__":
    main()
