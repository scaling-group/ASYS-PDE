"""Coarse statistics for the gCLM ablation (v0 online, v1 offline) from the per-run artifacts.

usage: python scripts/ablation/summarize.py --runs ~/eve-ablation-runs --outs '.runs/ablation' \
           --posthoc <dir with <label>.json> --labels v0-asys-s0 ... [--json out.json] [--md out.md]

Inputs, per run label (e.g. v1-asys-s0):
  <runs>/<label>.tally.json     scripts/ablation/tally.py (scores, tokens, Cluster CPU per candidate);
  <posthoc>/<label>.json        posthoc.py (relative L2 / beta error against the references);
  <outs>/<label>.out            runner output (rollouts that hit the time cap, workspace -> entry);
  <runs>/local_cpu.json         scripts/ablation/local_cpu.py (local CPU per workspace, lower bound);
  <runs>/gov_pause.json         scripts/ablation/gov_pause.py (paused / starved seconds per workspace);
  <runs>/offline_audit.json     scripts/ablation/offline_audit.py (optional; guard denials).
Rollouts that hit the time cap have no token_usage.json; their tokens are summed from the
Claude Code stream in the workspace (assistant messages deduplicated by message id). Their
model cost is not recorded; it is estimated from those tokens with per-token prices fitted
by least squares to all rollouts of the given runs that did record a cost (the fit and its
largest relative error are printed and stored), and reported separately as an estimate.
Rollouts interrupted by a pause and archived on resume (`.resume_archive`) are not part of
the run and are counted only in the infrastructure-loss table.
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

FAILED = re.compile(r"^\[(\S+ \S+?),\d+\].*Iteration (\d+)/\d+ \| Phase 2: agent failed for workspace `([^`]+)`")
EVALUATING = re.compile(r"Phase 2: evaluating workspace `([^`]+)` as solver candidate `([^`]+)`")
ARCHIVED = re.compile(r"Archived post-anchor (?:solver|evaluation)_workspace (\S+)")


def stream_tokens(workspace):
    usage, seen = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0,
                   "cache_creation_tokens": 0}, set()
    for path in glob.glob(os.path.join(workspace, ".claude-driver-transcripts", "*.jsonl")):
        for line in open(path, errors="replace"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            msg = rec.get("message") if isinstance(rec, dict) else None
            if not isinstance(msg, dict) or msg.get("role") != "assistant" or msg.get("id") in seen:
                continue
            seen.add(msg.get("id"))
            u = msg.get("usage") or {}
            usage["input_tokens"] += u.get("input_tokens", 0) or 0
            usage["output_tokens"] += u.get("output_tokens", 0) or 0
            usage["cache_read_tokens"] += u.get("cache_read_input_tokens", 0) or 0
            usage["cache_creation_tokens"] += u.get("cache_creation_input_tokens", 0) or 0
    return usage


def load(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def run_stats(label, args, local_cpu, gov, audit):
    tally = load(os.path.join(args.runs, f"{label}.tally.json"))
    root = tally["run_root"]
    run_id = os.path.basename(root)
    rows = {r["workspace"]: r for r in tally["rows"]}
    out_text = open(os.path.join(args.outs, f"{label}.out"), errors="replace").read().splitlines()
    archived = {os.path.basename(m.group(1)) for line in out_text for m in [ARCHIVED.search(line)] if m}
    capped, entry_ws = {}, {}
    for line in out_text:
        m = FAILED.match(line)
        if m:
            capped[m.group(3)] = {"at": m.group(1), "iteration": int(m.group(2))}
        m = EVALUATING.search(line)
        if m:
            entry_ws[m.group(2)] = m.group(1)
    # A workspace archived on resume was interrupted by the pause, not by the time cap.
    interrupted = {ws: v for ws, v in capped.items() if ws in archived}
    capped = {ws: v for ws, v in capped.items() if ws not in archived}

    for ws in capped:
        if ws in rows and not rows[ws].get("wallclock_seconds"):
            rows[ws].update(stream_tokens(os.path.join(root, "solver_workspaces", ws)))
            rows[ws]["wallclock_seconds"] = 3600.0
            rows[ws]["token_source"] = "stream (time cap)"
            rows[ws]["model_cost_usd"] = None

    posthoc = load(os.path.join(args.posthoc, f"{label}.json"))
    post_rows = posthoc["rows"] if isinstance(posthoc, dict) else (posthoc or [])
    best = max(post_rows, key=lambda r: r["score"] if r.get("score") is not None else -1e300) if post_rows else None
    best_ws = None
    if best:
        best_ws = next((ws for ws in rows if ws in best["eval"]), None)

    parents = {}
    for ws in rows:
        ex = os.path.join(root, "solver_workspaces", ws, "solver_examples")
        parents[ws] = [entry_ws.get(e, e) for e in (sorted(os.listdir(ex)) if os.path.isdir(ex) else [])]
    lineage, frontier = [], [best_ws] if best_ws else []
    while frontier:
        ws = frontier.pop()
        if ws in lineage or ws is None:
            continue
        lineage.append(ws)
        frontier.extend(parents.get(ws, []))

    cpu = local_cpu.get("totals", {}).get(run_id, {})
    gov_rows = {g["workspace"]: g for g in gov if run_id.endswith(g["run"])}
    rollouts = []
    for ws, r in sorted(rows.items()):
        g = gov_rows.get(ws[-12:], {})
        wall = r.get("wallclock_seconds") or 0
        rollouts.append({
            "workspace": ws, "score": r.get("score"), "qualified": "qualified" in (r.get("summary") or ""),
            "time_cap": ws in capped, "agent_wall_s": round(wall),
            "local_cpu_s": round(cpu.get("workspaces", {}).get(ws, 0)),
            "cluster_cpu_s": r.get("cput_seconds") or 0,
            "paused_wall_s": g.get("paused_wall_s", 0), "starved_s": g.get("starved_s", 0),
            "starved_frac": round(g.get("starved_s", 0) / wall, 4) if wall else 0.0,
            "best": ws == best_ws, "in_best_lineage": ws in lineage,
            "model_cost_usd": r.get("model_cost_usd") or None,
            "model_cost_est_usd": (round(sum(PRICES[k] * (r.get(k) or 0) for k in PRICES), 2)
                                   if ws in capped and PRICES else None),
            "output_tokens": r.get("output_tokens", 0), "token_source": r.get("token_source", ""),
        })
    rollouts = [x for x in rollouts if not x["workspace"].endswith("_seed")]
    costs = [x["model_cost_usd"] for x in rollouts if x["model_cost_usd"] is not None]
    est = [x["model_cost_est_usd"] for x in rollouts if x["model_cost_est_usd"] is not None]
    run_audit = next((a for a in audit if a["run_root"] == root), None)
    return {
        "label": label, "arm": "asys" if "-asys-" in label else "symbolic", "run_root": root,
        "candidates": tally["candidates"], "qualified": tally["qualified"],
        "best_workspace": best_ws, "best_score": best["score"] if best else None,
        "relative_l2": best.get("relative_l2") if best else None,
        "abs_beta_error": best.get("absolute_beta_error") if best else None,
        "model_cost_usd": round(sum(costs), 2), "cost_missing_rollouts": len(rollouts) - len(costs),
        "model_cost_est_capped_usd": round(sum(est), 2),
        "output_tokens": sum(x["output_tokens"] or 0 for x in rollouts),
        "cluster_cpu_h": round(sum(x["cluster_cpu_s"] for x in rollouts) / 3600, 2),
        "local_cpu_h": round(cpu.get("cpu_seconds", 0) / 3600, 2),
        "time_cap_rollouts": sorted(capped), "pause_interrupted_rollouts": sorted(interrupted),
        "starved_s": sum(x["starved_s"] for x in rollouts),
        "max_starved_frac": max([x["starved_frac"] for x in rollouts] or [0]),
        "best_lineage": lineage,
        "best_lineage_capped_or_starved": [ws for ws in lineage
                                           if ws in capped or gov_rows.get(ws[-12:], {}).get("starved_s", 0) > 0],
        "guard_denials": run_audit["denied_by_reason"] if run_audit else None,
        "rollouts": rollouts,
    }


TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")
PRICES = {}


def fit_prices(labels, runs):
    import numpy as np
    xs, ys = [], []
    for label in labels:
        for r in load(os.path.join(runs, f"{label}.tally.json"))["rows"]:
            if r.get("model_cost_usd") and r.get("wallclock_seconds"):
                xs.append([r.get(k) or 0 for k in TOKENS])
                ys.append(r["model_cost_usd"])
    x, y = np.array(xs, float), np.array(ys, float)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    PRICES.update(dict(zip(TOKENS, coef.tolist())))
    return {"usd_per_mtok": {k: round(v * 1e6, 3) for k, v in PRICES.items()},
            "rollouts": len(y), "max_rel_error": round(float(np.max(np.abs(x @ coef - y) / y)), 3)}


def fmt(v, spec):
    return "—" if v is None else format(v, spec)


def markdown(stats):
    lines = ["| run | cand / qual | best rel L2 | best abs Δβ | cost $ recorded + est. capped | out tok | Cluster CPU h | local CPU h | time-cap | starved s (max frac) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        lines.append(f"| {s['label']} | {s['candidates']} / {s['qualified']} | {fmt(s['relative_l2'], '.2e')} | "
                     f"{fmt(s['abs_beta_error'], '.1e')} | {s['model_cost_usd']:.2f} + {s['model_cost_est_capped_usd']:.2f} | "
                     f"{s['output_tokens']} | {s['cluster_cpu_h']:.2f} | {s['local_cpu_h']:.2f} | "
                     f"{len(s['time_cap_rollouts'])} | {s['starved_s']} ({s['max_starved_frac']:.1%}) |")
    lines += ["", "| run | rollout | time cap | agent wall s | paused wall s | starved s | local CPU s | Cluster CPU s | best / lineage |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        for r in s["rollouts"]:
            if r["time_cap"] or r["starved_s"] or r["in_best_lineage"] or r["paused_wall_s"]:
                tag = "best" if r["best"] else ("lineage" if r["in_best_lineage"] else "")
                lines.append(f"| {s['label']} | {r['workspace'][-24:]} | {'yes' if r['time_cap'] else ''} | {r['agent_wall_s']} | "
                             f"{r['paused_wall_s']} | {r['starved_s']} | {r['local_cpu_s']} | {r['cluster_cpu_s']} | {tag} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--outs", required=True)
    parser.add_argument("--posthoc", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--json")
    parser.add_argument("--md")
    args = parser.parse_args()
    local_cpu = load(os.path.join(args.runs, "local_cpu.json"), {})
    gov = load(os.path.join(args.runs, "gov_pause.json"), [])
    audit = load(os.path.join(args.runs, "offline_audit.json"), [])
    fit = fit_prices(args.labels, args.runs)
    stats = [run_stats(label, args, local_cpu, gov, audit) for label in args.labels]
    text = markdown(stats) + f"\n\nprice fit for capped rollouts: {json.dumps(fit)}"
    print(text)
    if args.json:
        json.dump({"price_fit": fit, "runs": stats}, open(args.json, "w"), indent=1)
    if args.md:
        Path(args.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
