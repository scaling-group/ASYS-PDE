"""Sample the local CPU time used by rollout processes of ablation runs.

Workers run their own experiments (fits, probes) on the coordinator host; that CPU is
part of an arm's budget next to the cluster CPU of its evaluations. Every INTERVAL
seconds this lists all processes, attributes each new PID once to a run by its working
directory (`<runs>/<application>/<run_id>/...`), keeps the largest CPU time seen per
PID and writes per-run (and per-workspace) totals to OUT.

Processes that start and end between two samples are missed, and a PID's CPU after
its last sample is lost, so totals are lower bounds (INTERVAL=15 s by default).

usage: python scripts/ablation/local_cpu.py --runs ~/eve-ablation-runs --out cpu.json
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path


def cputime(text):
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [float(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    h, m, s = parts
    return days * 86400 + h * 3600 + m * 60 + s


def cwds(pids):
    found = {}
    for i in range(0, len(pids), 200):
        chunk = ",".join(str(p) for p in pids[i:i + 200])
        out = subprocess.run(["lsof", "-a", "-d", "cwd", "-Fpn", "-p", chunk],
                             capture_output=True, text=True).stdout
        pid = None
        for line in out.splitlines():
            if line.startswith("p"):
                pid = int(line[1:])
            elif line.startswith("n") and pid is not None:
                found[pid] = line[1:]
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=15.0)
    args = parser.parse_args()
    root = str(args.runs.expanduser().resolve())
    pattern = re.compile(re.escape(root) + r"/([^/]+)/([^/]+)(?:/(?:solver|evaluation)_workspaces/([^/]+))?")
    state = json.loads(args.out.read_text()) if args.out.exists() else {"pids": {}}
    pids = state["pids"]  # "pid:start" -> {run, workspace, cpu}
    unattributed = set()
    while True:
        ps = subprocess.run(["ps", "-axo", "pid=,lstart=,time="], capture_output=True, text=True).stdout
        live = {}
        for line in ps.splitlines():
            fields = line.split()
            if len(fields) < 7:
                continue
            pid = int(fields[0])
            key = f"{pid}:{' '.join(fields[1:6])}"
            live[key] = (pid, cputime(fields[6]))
        new = [pid for key, (pid, _) in live.items() if key not in pids and key not in unattributed]
        where = cwds(new) if new else {}
        for key, (pid, cpu) in live.items():
            if key in pids:
                pids[key]["cpu"] = max(pids[key]["cpu"], cpu)
            elif key not in unattributed:
                match = pattern.match(where.get(pid, ""))
                if match:
                    pids[key] = dict(run=match.group(2), app=match.group(1),
                                     workspace=match.group(3), cpu=cpu)
                else:
                    unattributed.add(key)
        totals = {}
        for rec in pids.values():
            run = totals.setdefault(rec["run"], {"cpu_seconds": 0.0, "workspaces": {}})
            run["cpu_seconds"] += rec["cpu"]
            ws = rec["workspace"] or "(run root)"
            run["workspaces"][ws] = run["workspaces"].get(ws, 0.0) + rec["cpu"]
        state = {"updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "interval_seconds": args.interval,
                 "totals": totals, "pids": pids}
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        os.replace(tmp, args.out)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
