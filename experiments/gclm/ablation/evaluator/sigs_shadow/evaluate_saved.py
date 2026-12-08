"""Run the unchanged SIGS common assessment child with the declared coordinate."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIGS = HERE.parents[1] / "tail_capable" / "sigs"
sys.path[:0] = [str(HERE), str(SIGS)]
runpy.run_path(str(SIGS / "evaluate_saved.py"), run_name="__main__")
