"""Select the lowest independent equation loss among all eight completed fits."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOPS = {"unchanged_lbfgs_steps", "lbfgs_step_limit", "post_recipe_lbfgs_stop"}


def select(root):
    winners = []
    for run in range(1, 4):
        original = json.loads((HERE.parent / f"strong/states/run{run}/run.json").read_text())
        original_winner = original["selected_fit"]
        finalists = []
        for candidate in original["final"]:
            name = candidate["name"]
            path = root / f"finalists/run{run}" / name
            if name == original_winner:
                path = root / f"run{run}"
            fit = json.loads((path / "run.json").read_text())
            if (
                fit["stop"] not in STOPS
                or fit["adam_steps"] != 200_000
                or fit["selected_seed"] != candidate["seed"]
                or fit["selected_fit"] != name
                or not math.isfinite(fit["selected_validation_loss"])
            ):
                raise ValueError(f"Ineligible or mismatched result at {path}")
            if not (path / "selected.pt").is_file():
                raise ValueError(f"Missing selected state at {path}")
            finalists.append(
                dict(
                    fit=name,
                    seed=fit["selected_seed"],
                    state_directory=str(path),
                    validation_loss=fit["selected_validation_loss"],
                    original_validation_loss=candidate["selected_validation_loss"],
                )
            )
        winner = min(finalists, key=lambda row: (row["validation_loss"], row["fit"]))
        winners.append(
            dict(run=run, original_winner=original_winner, winner=winner, finalists=finalists)
        )
    return winners


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    winners = select(args.root)
    args.output.write_text(json.dumps(winners, indent=2, allow_nan=False) + "\n")
    for row in winners:
        print(row["winner"]["state_directory"])
