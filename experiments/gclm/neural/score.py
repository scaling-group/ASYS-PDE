"""Score the frozen end-to-end PINN runs; the only step that reads references.

For each run directory, take the fit its driver selected (`selected/`, named in
`run.json`), run the shared readout (`baseline/gclm/readout.py --family pinn`)
and the exact far-field expansion (`baseline/gclm/pinn/tail.py`), and report
per-run values and medians.

    python experiments/gclm/neural/score.py --runs experiments/gclm/neural/states/run* \
        --references references/gclm --output results.json
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BANKS = ("fine", "coarse", "medium", "extended_domain")
METRICS = ("log_grid_relative_l2", "physical_radius_relative_l2", "peak_normalized_maximum_error",
           "absolute_beta_error")


def run_json(args):
    done = subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for folder in args.runs:
        summary = json.loads((folder / "run.json").read_text())
        selected = folder / "selected"
        fit = json.loads((selected / "fit.json").read_text())
        if fit["name"] != summary["selected"]:
            raise ValueError("Selected state differs from the run record: " + str(folder))
        readout = run_json([ROOT / "baseline/gclm/readout.py", "--family", "pinn",
                            "--candidate", selected, "--references", args.references])
        tail = run_json([ROOT / "baseline/gclm/pinn/tail.py", "--candidate", selected])
        rows.append(dict(
            run=summary["run"], selected=summary["selected"], seed=summary["seed"],
            parameters=fit["parameters"], selection_loss=fit["selection_loss"],
            training_loss=fit["training_loss"], beta=readout["beta"],
            wall_hours=summary["wall_seconds"] / 3600,
            cpu_hours=summary["child_cpu_seconds"] / 3600, workers=summary["workers"],
            reference_metrics=readout["reference_metrics"], tail=tail))
    median = {bank: {m: statistics.median(r["reference_metrics"][bank][m] for r in rows)
                     for m in METRICS} for bank in BANKS}
    result = dict(units="relative errors are fractions", runs=rows, median=median,
                  median_over_runs=[r["run"] for r in rows],
                  median_wall_hours=statistics.median(r["wall_hours"] for r in rows),
                  median_cpu_hours=statistics.median(r["cpu_hours"] for r in rows),
                  total_cpu_hours=sum(r["cpu_hours"] for r in rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(median=median["fine"], selected=[r["selected"] for r in rows]), indent=2))


if __name__ == "__main__":
    main()
