"""Reconcile the release's symbolic ablation arms with their archived PBS fit receipts."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/gclm/ablation/evaluator"))
from coarse_budget import analyse  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def measure_fit(path):
    outer = read(path)
    fit = outer.get("fit") or outer
    trace = [row["loss"] for row in fit.get("trace", [])]
    split = 4 * len(trace) // 5
    before, after = trace[:split], trace[split:]
    training_min_drop = None
    if before and after and min(before) > 0:
        training_min_drop = (min(before) - min(after)) / min(before)
    return dict(
        identity=path.parent.name,
        stop=outer.get("stop", fit.get("stop")),
        updates=fit.get("updates"),
        seconds=outer.get("seconds", fit.get("seconds")),
        trace_rows=len(trace),
        final_loss=trace[-1] if trace else None,
        training_min_drop_last_fifth=training_min_drop,
        median_loss_first_four_fifths=median(before) if before else None,
        median_loss_last_fifth=median(after) if after else None,
    )


def audit(ledger, runs):
    matched = []
    excluded = []
    for row in read(ledger)["runs"]:
        if "symbolic" not in row["label"]:
            continue
        run = row["label"]
        expected = {rollout["workspace"] for rollout in row["rollouts"]}
        accounted = set()
        for folder in sorted((runs / run / "evals").iterdir()):
            if not (folder / "log/search.json").exists() or not (folder / "DONE").exists():
                excluded.append(str(folder))
                continue
            work = folder / "work"
            search = read(folder / "log/search.json")
            coarse = analyse(folder)
            records = list(sorted(work.glob("terminal/*/fit.json")))
            if not records:
                records = list(sorted(work.glob("case/terminal-*/result.json")))
            terminal = [measure_fit(path) for path in records]
            if not terminal:
                raise ValueError(f"Missing terminal records in {folder}")
            submitted = folder / "SUBMITTED"
            if submitted.exists():
                job_id = submitted.read_text().strip()
            else:
                job_id = re.search(r" job (\S+)", (folder / "job.out").read_text()).group(1)
            workspaces = [name for name in expected if name in folder.name]
            if len(workspaces) > 1 or any(name in accounted for name in workspaces):
                raise ValueError(f"Ambiguous usable receipt for {folder}")
            accounted.update(workspaces)
            matched.append(
                dict(
                    run=run,
                    workspace=workspaces[0] if workspaces else None,
                    job_id=job_id,
                    source=str(folder),
                    coarse=coarse,
                    terminal=terminal,
                    public_selected=search.get("public_selected"),
                )
            )
        if expected - accounted:
            raise ValueError(
                f"Missing release rollout receipts in {run}: {sorted(expected - accounted)}"
            )
    return dict(
        runs=matched,
        excluded=excluded,
        terminal_stops=dict(Counter(f["stop"] for row in matched for f in row["terminal"])),
        coarse_stops=dict(Counter(row["coarse"]["coarse_stop"] for row in matched)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger", type=Path, default=ROOT / "experiments/gclm/ablation/results/runs.json"
    )
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.ledger, args.runs), indent=2, allow_nan=False) + "\n")
