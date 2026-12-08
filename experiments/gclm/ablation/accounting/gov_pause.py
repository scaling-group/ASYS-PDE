"""Per-rollout seconds paused by the local governor.

usage: python scripts/ablation/gov_pause.py <governor.log> [--json out.json]

The governor (local_governor.py) logs one `stop`/`cont` line per process with
the run tag and workspace id. For every rollout workspace this reports:
  paused_wall_s  wall seconds during which at least one of its processes was
                 stopped (time the worker's local computation was held back);
  paused_proc_s  sum over processes of their stopped seconds;
  stops          number of stop events;
  starved_s      wall seconds during which none of its processes could run
                 (logged by the governor as starve/fed since 2026-11-21 23:33;
                 only the total cap causes this). This, not paused_wall_s, is
                 the time the worker had no local computation at all.
A process still stopped when the governor exits is closed at that `exit:
resumed all` line; one still stopped at the end of the log is closed at the
last log time and counted under `open`. A process killed while stopped (the
rollout ended, e.g. at its time cap) gets no `cont`; with --outs, every
interval is clipped at the moment the runner started evaluating that
workspace (`Evaluation: starting workspace ...` in the runner output), after
which the rollout and its processes are gone.
"""
import glob
import argparse
import collections
import json
import re
from datetime import datetime

LINE = re.compile(r"^(\S+) (stop|cont) (\d+) (\S+) (\S+)")


def ts(text):
    return datetime.fromisoformat(text).timestamp()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--json")
    parser.add_argument("--outs", nargs="*", default=[],
                        help="runner output files used to clip intervals at rollout end")
    args = parser.parse_args()

    ends = {}
    pattern = re.compile(r"^\[(\S+ \S+?),\d+\].*Evaluation: starting workspace `\S*_([0-9a-f]{12})`")
    for path in [f for g in args.outs for f in glob.glob(g)]:
        for line in open(path, errors="replace"):
            m = pattern.match(line)
            if m:
                ends[m.group(2)] = datetime.fromisoformat(m.group(1)).timestamp()

    stopped = {}  # pid -> (start, run, workspace)
    intervals = collections.defaultdict(list)  # (run, ws) -> [(a, b)]
    stops = collections.Counter()
    opened = collections.Counter()
    last = None
    starving = {}  # ws12 -> start
    starved = collections.Counter()
    ws_run = {}
    for line in open(args.log):
        stamp = line.split(" ", 1)[0]
        try:
            now = ts(stamp)
        except ValueError:
            continue
        last = now
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "starve":
            ws_run[parts[3]] = parts[2]
            starving.setdefault(parts[3], now)
            continue
        if len(parts) >= 3 and parts[1] == "fed":
            a = starving.pop(parts[2], None)
            if a is not None:
                starved[parts[2]] += min(now, ends.get(parts[2], now)) - a
            continue
        if "exit: resumed all" in line:
            for ws, a in starving.items():
                starved[ws] += min(now, ends.get(ws, now)) - a
            starving.clear()
            for pid, (a, run, ws) in stopped.items():
                intervals[(run, ws)].append((a, now))
            stopped.clear()
            continue
        match = LINE.match(line)
        if not match:
            continue
        _, kind, pid, run, ws = match.groups()
        if kind == "stop":
            if pid not in stopped:
                stopped[pid] = (now, run, ws)
                stops[(run, ws)] += 1
        elif pid in stopped:
            a, run0, ws0 = stopped.pop(pid)
            intervals[(run0, ws0)].append((a, now))
    for pid, (a, run, ws) in stopped.items():
        intervals[(run, ws)].append((a, last))
        opened[(run, ws)] += 1
    for ws, a in starving.items():
        starved[ws] += min(last, ends.get(ws, last)) - a
    for ws in starved:
        if not any(k[1] == ws for k in intervals):
            intervals[(ws_run[ws], ws)] = []

    rows = []
    for key, spans in sorted(intervals.items()):
        end = ends.get(key[1])
        if end is not None:
            spans = [(a, min(b, end)) for a, b in spans if a < end]
        proc = sum(b - a for a, b in spans)
        merged, wall = [], 0.0
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        wall = sum(b - a for a, b in merged)
        rows.append({"run": key[0], "workspace": key[1], "paused_wall_s": round(wall),
                     "paused_proc_s": round(proc), "stops": stops[key], "open": opened[key],
                     "starved_s": round(starved.get(key[1], 0)),
                     "clipped_at_rollout_end": end is not None})
    for r in rows:
        print(f"{r['run']:28s} {r['workspace']}  wall {r['paused_wall_s']:6d} s  "
              f"proc {r['paused_proc_s']:7d} s  stops {r['stops']:4d}  open {r['open']}  "
              f"starved {r['starved_s']:5d} s")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
