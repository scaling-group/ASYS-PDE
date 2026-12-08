"""Keep the rollouts' local computation within a fixed share of the coordinator host.

Same rule for both arms. Every INTERVAL seconds:
- find compute processes (Python/Node/Julia/R interpreters, excluding the EvE runner
  and the workspace hook) whose working directory is inside a solver workspace of an
  ablation run;
- renice them to NICE;
- per workspace, let at most PER_WORKSPACE of them run (oldest first) and stop the
  rest with SIGSTOP; across all workspaces let at most TOTAL run (oldest first);
- resume (SIGCONT) a stopped process as soon as a slot is free.
On exit every process it stopped is resumed. Stopped PIDs are also kept in STATE so a
restart of this script can resume them.

usage: python scripts/ablation/local_governor.py --runs ~/eve-ablation-runs --log gov.log
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

COMPUTE = re.compile(r"(^|/)(python[0-9.]*|Python|node|julia|Rscript|R|octave)$")
NEVER = ("scaling_evolve.providers.agent.hooks", "scaling_evolve.algorithms.eve.runner",
         "local_governor.py", "local_cpu.py")


def seconds(etime):
    days, _, rest = etime.rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def processes():
    # `comm` is cut to 16 characters when followed by other columns; use argv[0].
    out = subprocess.run(["ps", "-axo", "pid=,etime=,stat=,args="],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, age, stat, args = parts
        comm = args.split()[0]
        rows.append(dict(pid=int(pid), age=seconds(age), stat=stat, comm=comm, args=args))
    return rows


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
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--per-workspace", type=int, default=1)
    parser.add_argument("--total", type=int, default=8)
    parser.add_argument("--nice", type=int, default=15)
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    root = str(args.runs.expanduser().resolve())
    ws_re = re.compile(re.escape(root) + r"/[^/]+/([^/]+)/solver_workspaces/([^/]+)")
    state_path = args.state or args.log.with_suffix(".state.json")
    stopped = set(json.loads(state_path.read_text())) if state_path.exists() else set()
    where = {}
    reniced = set()
    log = args.log.open("a")

    def note(msg):
        log.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")
        log.flush()

    def resume_all(*_):
        for pid in list(stopped):
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        stopped.clear()
        state_path.write_text("[]")
        note("exit: resumed all")
        sys.exit(0)

    signal.signal(signal.SIGTERM, resume_all)
    signal.signal(signal.SIGINT, resume_all)
    starved = set()
    note(f"start per_workspace={args.per_workspace} total={args.total} nice={args.nice}")
    while True:
        rows = [r for r in processes()
                if COMPUTE.search(r["comm"]) and not any(n in r["args"] for n in NEVER)]
        live = {r["pid"] for r in rows}
        stopped &= live | set()  # forget processes that ended
        new = [r["pid"] for r in rows if r["pid"] not in where]
        where.update(cwds(new) if new else {})
        for pid in [p for p in where if p not in live]:
            where.pop(pid, None)
            reniced.discard(pid)
        groups = {}
        for r in rows:
            m = ws_re.match(where.get(r["pid"], "") or "")
            if m:
                r["run"], r["ws"] = m.group(1), m.group(2)
                groups.setdefault(r["ws"], []).append(r)
        allowed = []
        for ws, procs in groups.items():
            procs.sort(key=lambda r: -r["age"])  # oldest first
            allowed += procs[:args.per_workspace]
        allowed.sort(key=lambda r: -r["age"])
        run_set = {r["pid"] for r in allowed[:args.total]}
        # A workspace is starved when none of its compute processes may run
        # (only the total cap can do this; per-workspace keeps one running).
        now_starved = {ws for ws, procs in groups.items()
                       if not any(r["pid"] in run_set for r in procs)}
        for ws in now_starved - starved:
            note(f"starve {groups[ws][0]['run'][-22:]} {ws[-12:]}")
        for ws in starved - now_starved:
            note(f"fed {ws[-12:]}")
        starved.clear()
        starved.update(now_starved)
        for procs in groups.values():
            for r in procs:
                pid = r["pid"]
                if pid not in reniced:
                    subprocess.run(["renice", str(args.nice), "-p", str(pid)], capture_output=True)
                    reniced.add(pid)
                try:
                    if pid in run_set and pid in stopped:
                        os.kill(pid, signal.SIGCONT)
                        stopped.discard(pid)
                        note(f"cont {pid} {r['run'][-22:]} {r['ws'][-12:]}")
                    elif pid not in run_set and (pid not in stopped or not r["stat"].startswith("T")):
                        # (re)stop: also when something resumed a process we had stopped
                        os.kill(pid, signal.SIGSTOP)
                        stopped.add(pid)
                        note(f"stop {pid} {r['run'][-22:]} {r['ws'][-12:]} {r['args'][:80]}")
                except OSError:
                    stopped.discard(pid)
        state_path.write_text(json.dumps(sorted(stopped)))
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
