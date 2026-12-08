"""The twelve programs: original sources, seeds, saved Adam states, tail and Gram data.

Paths are in this repository. The single-session programs use the shared task evaluator
(`configs/eve/application/asys-gclm-profile`), as in their original sessions.
"""
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[3]
TASK = RELEASE / "configs/eve/application/asys-gclm-profile"
MATCHED = RELEASE / "experiments/gclm/matched_coordinates"
SINGLE = RELEASE / "experiments/single_session"


def _asys(name, folder, seed, tail=None, gram=None):
    folder = RELEASE / "experiments/gclm" / folder
    return dict(id=name, group="ASYS", evaluator=TASK, model=folder / "model.py",
                extra=[], config=folder / "model_config.json", seed=seed, arm=None,
                adam=folder, adam_state="state_dict.pt", tail=tail, gram=gram,
                original_fit="20,000 Adam updates, shared release evaluator, beta fitted")


def _matched(arm):
    family, coordinates = arm.split("_")
    return dict(id=arm, group="matched_coordinates", evaluator=MATCHED / "source",
                model=MATCHED / "source/model.py",
                extra=[MATCHED / "source/panel_models.py", MATCHED / "source/h3_native.py"],
                config=MATCHED / "source/config.json", seed=2, arm=arm,
                adam=MATCHED / "states" / arm, adam_state="state_dict.pt",
                tail=family, gram=family,
                original_fit="20,000 Adam updates, matched evaluator, beta fixed at 0.6845136212067134")


def _single(index):
    run = SINGLE / ("gclm-%d" % index)
    return dict(id="single_session_%d" % index, group="single_session", evaluator=TASK,
                model=run / "model.py", extra=[], config=run / "config.json", seed=2,
                arm=None, adam=run, adam_state="state_dict.pt", tail=None, gram=None,
                original_fit="20,000 Adam updates, shared release evaluator (ASYS_SEED=2), beta fitted")


PROGRAMS = [
    _asys("H1", "cohort/asys-h1", 0),
    _asys("H2", "cohort/asys-h2", 1, gram="h2_sobolev_core"),
    _asys("H3", "selected", 2, tail="asys", gram="h3"),
    _asys("H4", "cohort/asys-h4", 0),
    _asys("H5", "cohort/asys-h5", 1),
] + [_matched(arm) for arm in ("poly_identity", "poly_gram", "asys_identity", "asys_gram")] + [
    _single(i) for i in (1, 2, 3)]
BY_ID = {p["id"]: p for p in PROGRAMS}
