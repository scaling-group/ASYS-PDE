"""Is the SIGS/FEX coarse phase limited by its time allowance?

For every SIGS/FEX evaluation of an ablation run, read the coarse attempt ledger
the search wrote (`attempts.jsonl` under the evaluation's work directory) and
report:

- coarse time used against `search.coarse_seconds`, the number of proposals and
  why the coarse phase stopped;
- the best coarse loss reached by 25, 50, 75 and 100 per cent of the coarse
  time, and its relative drop over the last quarter and the last half;
- where in the coarse phase the proposals behind the terminal expressions and
  the publicly selected one were found (ordinal and fraction of coarse time).

A coarse phase that used its allowance and was still improving in its last
quarter, or whose selected expression came from the last quarter, is evidence
that a longer allowance would help.

usage: coarse_budget.py --evals <run>/evals [--evals ...] --out out.json
"""
import argparse
import json
import math
from pathlib import Path

FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def fex_ledger(path):
    """FEX: one row per proposal; time is cumulative fitting seconds."""
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        fit = row.get("fit", {})
        loss = fit.get("selection_loss") if fit.get("completed") else None
        rows.append(dict(identity=row["identity"], ordinal=row["ordinal"],
                         seconds=row["cumulative_fitting_seconds"],
                         loss=loss if finite(loss) else None))
    return rows


def sigs_ledger(path):
    """SIGS: started/finished events; time is seconds since the case started."""
    rows = []
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get("event") != "finished":
            continue
        loss = event.get("loss") if event.get("eligible") else None
        rows.append(dict(identity=event["identity"], ordinal=event["ordinal"],
                         seconds=event["seconds"], loss=loss if finite(loss) else None))
    return rows


def best_by(rows, limit):
    losses = [r["loss"] for r in rows if r["seconds"] <= limit and r["loss"] is not None]
    return min(losses) if losses else None


def drop(earlier, later):
    if earlier is None or later is None or earlier == 0:
        return None
    return (earlier - later) / abs(earlier)


def analyse(folder):
    log = folder / "log"
    spec = json.loads((log / "spec.json").read_text())
    search = json.loads((log / "search.json").read_text())
    ledgers = sorted((folder / "work").rglob("attempts.jsonl"))
    if not ledgers:
        return dict(eval=folder.name, error="no attempts.jsonl under work/")
    path = ledgers[0]
    solver = spec.get("solver") if isinstance(spec.get("solver"), str) else spec.get("solver", {}).get("name")
    rows = fex_ledger(path) if solver == "fex" else sigs_ledger(path)
    stop = search.get("coarse_stop")
    for candidate in sorted(path.parent.glob("*.json")):
        try:
            record = json.loads(candidate.read_text())
        except ValueError:
            continue
        if isinstance(record, dict) and "coarse_stop" in record:
            stop = record["coarse_stop"]
            break
    allowance = float(spec.get("coarse_seconds") or spec.get("search", {}).get("coarse_seconds"))
    end = max((r["seconds"] for r in rows), default=0.0)
    best = {f: best_by(rows, f * end) for f in FRACTIONS}
    origin = {r["identity"]: r for r in rows}

    def where(identity):
        row = origin.get(identity)
        if row is None:
            return None
        return dict(identity=identity, ordinal=row["ordinal"], loss=row["loss"],
                    fraction_of_coarse_time=row["seconds"] / end if end else None)

    terminals = [dict(identity=t.get("identity"), public_score=t.get("public_score"),
                      found=where(t.get("origin"))) for t in search.get("terminal", [])]
    selected = next((t for t in terminals if t["identity"] == search.get("public_selected")), None)
    return dict(
        eval=folder.name, solver=solver, ledger=str(path.relative_to(folder)),
        coarse_allowance_seconds=allowance, coarse_used_seconds=end,
        coarse_used_fraction=end / allowance if allowance else None,
        coarse_stop=stop,
        proposals=len(rows), eligible=sum(r["loss"] is not None for r in rows),
        best_coarse_loss_at={str(f): best[f] for f in FRACTIONS},
        relative_drop_last_quarter=drop(best[0.75], best[1.0]),
        relative_drop_last_half=drop(best[0.5], best[1.0]),
        terminals=terminals, selected=selected,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evals", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for evals in args.evals:
        for folder in sorted(p for p in evals.iterdir() if p.is_dir()):
            if not (folder / "log" / "search.json").exists():
                continue
            try:
                rows.append(dict(run=evals.parent.name, **analyse(folder)))
            except Exception as error:  # noqa: BLE001
                rows.append(dict(run=evals.parent.name, eval=folder.name,
                                 error=f"{type(error).__name__}: {error}"))
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        if "error" in r:
            print(r["run"], r["eval"][-30:], r["error"])
            continue
        sel = (r["selected"] or {}).get("found") or {}
        print(f'{r["run"]:>20} {r["eval"][-26:]} {r["solver"]} used {r["coarse_used_seconds"]:.0f}/'
              f'{r["coarse_allowance_seconds"]:.0f}s n={r["proposals"]} stop={r["coarse_stop"]} '
              f'drop_last_q={r["relative_drop_last_quarter"]} selected_at={sel.get("fraction_of_coarse_time")}')


if __name__ == "__main__":
    main()
