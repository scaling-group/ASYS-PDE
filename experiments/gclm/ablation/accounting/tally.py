"""Tally one ablation run: per-candidate score, LLM tokens and Cluster CPU time.

usage: python scripts/ablation/tally.py <run_root> [--json out.json]

Tokens come from each candidate's optimize-log `token_usage.json` (written by
EvE from the Claude Code stream). CPU comes from the PBS record that
scripts/ablation/cluster_eval.sh copies into each evaluation log
(`resources_used.cput`, `resources_used.walltime`).
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path

import yaml

TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens",
              "agent_turns", "wallclock_seconds", "model_cost_usd")


def hms(text):
    h, m, s = (int(v) for v in text.split(":"))
    return 3600 * h + 60 * m + s


def pbs(path):
    record = {}
    if path.exists():
        for line in path.read_text().splitlines():
            match = re.match(r"\s*resources_used\.(cput|walltime) = (\S+)", line)
            if match:
                record[match.group(1) + "_seconds"] = hms(match.group(2))
    return record


def session_usage(workspace):
    """Fallback for rollouts stopped before Claude Code's final result event
    (e.g. the rollout time cap): sum per-message usage from the session log
    Claude Code keeps for that workspace, one entry per assistant message id.
    Matches token_usage.json exactly on rollouts that did finish."""
    key = workspace.replace("_", "-").replace(".", "-")
    seen = {}
    for path in Path.home().glob(f".claude/projects/*{key}/*.jsonl"):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            message = record.get("message") or {}
            if record.get("type") == "assistant" and message.get("id") and message.get("usage"):
                seen[message["id"]] = message["usage"]
    if not seen:
        return None
    total = dict(input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_creation_tokens=0)
    for u in seen.values():
        total["input_tokens"] += u.get("input_tokens", 0)
        total["output_tokens"] += u.get("output_tokens", 0)
        total["cache_read_tokens"] += u.get("cache_read_input_tokens", 0)
        total["cache_creation_tokens"] += u.get("cache_creation_input_tokens", 0)
    total["agent_turns"] = len(seen)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    root = args.run_root
    rows = []
    for ws in sorted((root / "evaluation_workspaces").iterdir()):
        log = ws / "logs" / "evaluate"
        if not (log / "score.yaml").exists():
            continue
        score = yaml.safe_load((log / "score.yaml").read_text())
        row = dict(workspace=ws.name, score=score.get("score"), summary=score.get("summary"),
                   **pbs(log / "pbs_resources.txt"))
        # EvE writes the Claude Code usage of the rollout that produced this
        # candidate next to the evaluation copy of its optimize log.
        for usage in (ws / "logs" / "optimize" / "token_usage.json",
                      root / "solver_workspaces" / ws.name / "logs" / "optimize" / "token_usage.json"):
            if usage.exists():
                total = json.loads(usage.read_text())["total"]
                row.update({k: total.get(k, 0) for k in TOKEN_KEYS})
                row["token_source"] = "token_usage.json"
                break
        recovered = ws / "logs" / "evaluate_recovered"
        if (recovered / "score.yaml").exists():
            # Evaluation finished after the loop had already recorded a failure;
            # reported separately, never mixed into the loop's score.
            row["score_recovered"] = yaml.safe_load((recovered / "score.yaml").read_text()).get("score")
            row.update({f"recovered_{k}": v for k, v in pbs(recovered / "pbs_resources.txt").items()})
        if not row.get("agent_turns") and not ws.name.endswith("_seed"):
            fallback = session_usage(ws.name)
            if fallback:
                row.update(fallback, token_source="session log (rollout stopped before result)")
        rows.append(row)
    totals = {k: sum(r.get(k, 0) or 0 for r in rows) for k in TOKEN_KEYS + ("cput_seconds", "walltime_seconds")}
    finite = [r["score"] for r in rows if isinstance(r["score"], (int, float)) and r["score"] > -1e8]
    report = dict(run_root=str(root), candidates=len(rows), qualified=len(finite),
                  best_score=max(finite) if finite else None, totals=totals, rows=rows)
    try:
        con = sqlite3.connect(root / "solver_lineage.db")
        report["population_entries"] = con.execute("select count(*) from eve_population_entries").fetchone()[0]
    except sqlite3.Error:
        pass
    text = json.dumps(report, indent=2, default=str)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
