"""Reselect the official FEX ablation candidates after the terminal replays."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from archive_paths import archive_path, pbs_job_id


def read(path):
    return json.loads(path.read_text())


def load_terminal(path):
    from fex_arm import CoordinatedModel

    model = CoordinatedModel(read(path / "model_config.json"))
    model.load_state_dict(torch.load(path / "state_dict.pt", weights_only=True, map_location="cpu"))
    return model, read(path / "normalization.json")


def choose(
    audit, ledger, replay_root, historical_code, references, out, archive_root=None, server=None
):
    evaluator = historical_code / "baseline/gclm/coordinated"
    sys.path.insert(0, str(evaluator))
    from evaluate_config import assess
    from posthoc import reference

    official = [
        row
        for row in read(audit)["runs"]
        if row["workspace"] or re.search(r"_seed-[0-9]+$", row["source"])
    ]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    selections = []
    for run in read(ledger)["runs"]:
        if run["arm"] != "symbolic":
            continue
        original_workspaces = [row["workspace"] for row in run["rollouts"]]
        rows = sorted(
            (row for row in official if row["run"] == run["label"]),
            key=lambda row: original_workspaces.index(row["workspace"]) if row["workspace"] else -1,
        )
        candidates = []
        for row in rows:
            original = archive_path(row["source"], archive_root, server)
            terminals = []
            for fit in row["terminal"]:
                identity = fit["identity"]
                path = original / "work/terminal" / identity
                replayed = fit["stop"] == "fit_time"
                if replayed:
                    path = replay_root / run["label"] / pbs_job_id(row["job_id"], server) / identity
                    receipt = read(path / "result.json")
                    if receipt["updates"] != 20_000 or receipt["stop"] != "stage_limits":
                        raise ValueError(f"Unfinished terminal at {path}")
                    public = receipt["public"]
                elif fit["stop"] == "stage_limits" and fit["updates"] == 20_000:
                    public = read(path / "public.json")
                else:
                    raise ValueError(f"Unaccounted original endpoint at {path}")
                if public and public["admissible"] and math.isfinite(public["score"]):
                    terminals.append(
                        dict(
                            terminal=identity,
                            native_score=public["score"],
                            path=str(path),
                            replayed=replayed,
                        )
                    )
            old_score = read(original / "log/score.yaml")["score"]
            if not terminals:
                candidates.append(
                    dict(
                        workspace=row["workspace"],
                        source=str(original),
                        original_score=old_score,
                        completed_score=None,
                        terminal=None,
                    )
                )
                continue
            best = max(terminals, key=lambda item: item["native_score"])
            selected = best["terminal"]
            if not best["replayed"] and selected == row["public_selected"]:
                score = old_score
            else:
                model, normal = load_terminal(Path(best["path"]))
                _, assessment, _ = assess(model, normal["amplitude"], normal["origin_slope"])
                score = None
                if assessment["status"] == "qualified" and assessment["score"] is not None:
                    score = -float(assessment["score"])
            candidates.append(
                dict(
                    workspace=row["workspace"],
                    source=str(original),
                    original_score=old_score,
                    completed_score=score,
                    **best,
                )
            )
        old = next(row for row in candidates if row["workspace"] == run["best_workspace"])
        if not math.isclose(old["original_score"], run["best_score"], rel_tol=1e-10):
            raise ValueError(f"Release winner score disagrees with archive for {run['label']}")
        qualified = [row for row in candidates if row["completed_score"] is not None]
        winner = max(qualified, key=lambda row: row["completed_score"])
        selections.append(
            dict(
                run=run["label"],
                original_winner=run["best_workspace"],
                original_score=run["best_score"],
                original_relative_l2=run["relative_l2"],
                original_abs_beta_error=run["abs_beta_error"],
                winner=winner,
                candidates=candidates,
            )
        )

    # Only the finalized run winners are compared to the reference.
    truth, beta_ref = reference(references / "fine")
    radius = np.logspace(-3, 3, 257)
    target = truth.evaluate(radius)[0]
    from fex_workflow import FrozenProfile

    for row in selections:
        winner = row["winner"]
        model, normal = load_terminal(Path(winner["path"]))
        state = FrozenProfile(model, normal["amplitude"], normal["origin_slope"])
        with torch.no_grad():
            prediction = state.profile(torch.tensor(radius)).numpy()
        winner["relative_l2"] = float(np.linalg.norm(prediction - target) / np.linalg.norm(target))
        winner["absolute_beta_error"] = abs(float(model.beta().detach()) - beta_ref)
    out.write_text(json.dumps(selections, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--historical-code", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--archive-root", type=Path, help="Directory for <scratch> in archived paths"
    )
    parser.add_argument("--pbs-server", help="Scheduler suffix used by archived replay directories")
    args = parser.parse_args()
    choose(
        args.audit,
        args.ledger,
        args.replays,
        args.historical_code,
        args.references,
        args.out,
        archive_root=args.archive_root,
        server=args.pbs_server,
    )
