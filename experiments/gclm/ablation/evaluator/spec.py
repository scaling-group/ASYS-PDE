"""Closed schema for one coordinator-supplied SIGS/FEX solver configuration.

The coordinator may choose only the fields declared here. Every other key is
rejected, and the only free-form text is the compactified coordinate, which is
restricted to a small grammar in q = x**2 and beta with fixed numbers (see
`coordinate.py`). No correction expression, atom, action sequence, fitted
state or reference value can be expressed in this schema.
"""

import json
import math
from pathlib import Path

from coordinate import Coordinate

FEX_UNARY = ("zero", "one", "identity", "square", "cube", "fourth", "exp", "sin", "cos")
FEX_BINARY = ("add", "multiply", "subtract")
SIGS_FUNCTIONS = ("sin", "cos", "exp", "log", "sqrt", "tanh")

TOP_KEYS = {"solver", "coordinate", "initial_beta", "seed", "search", "notes"}
FEX_KEYS = {"depth", "unary", "binary", "initial_sd", "temperature", "exploration",
            "retained_fraction", "learning_rate", "batch_size"}
SIGS_KEYS = {"slots", "functions", "broad_draws", "focused_rounds", "focused_draws",
             "cma_population", "cma_generations", "cma_sigma"}
SEARCH_KEYS = {"coarse_seconds", "pool"}


class Rejected(ValueError):
    """The configuration asks for something outside the declared feedable list."""


def _number(value, name, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Rejected(f"{name} must be a number")
    if integer and int(value) != value:
        raise Rejected(f"{name} must be an integer")
    if not math.isfinite(float(value)) or not low <= value <= high:
        raise Rejected(f"{name}={value} outside [{low}, {high}]")
    return int(value) if integer else float(value)


def _closed(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise Rejected(f"{where} must be a mapping")
    extra = sorted(set(mapping) - allowed)
    if extra:
        raise Rejected(f"{where}: keys outside the feedable list: {extra}")


def _subset(values, universe, name):
    if not isinstance(values, list) or not values:
        raise Rejected(f"{name} must be a non-empty list")
    bad = [v for v in values if v not in universe]
    if bad or len(set(values)) != len(values):
        raise Rejected(f"{name} must be distinct members of {list(universe)}; got {values}")
    return [v for v in universe if v in values]


def normalize(raw, budget):
    """Validate a parsed solver_config mapping; return the normalized spec."""
    _closed(raw, TOP_KEYS, "solver_config")
    solver = raw.get("solver")
    if not isinstance(solver, dict) or set(solver) - {"name", "settings"}:
        raise Rejected("solver must be {name: fex|sigs, settings: {...}}")
    name = solver.get("name")
    settings = solver.get("settings") or {}
    if name == "fex":
        _closed(settings, FEX_KEYS, "solver.settings (fex)")
        s = dict(
            depth=_number(settings.get("depth", 2), "depth", 1, 3, integer=True),
            unary=_subset(settings.get("unary", list(FEX_UNARY)), FEX_UNARY, "unary"),
            binary=_subset(settings.get("binary", list(FEX_BINARY)), FEX_BINARY, "binary"),
            initial_sd=_number(settings.get("initial_sd", 0.1), "initial_sd", 1e-3, 1.0),
            temperature=_number(settings.get("temperature", 5.0), "temperature", 0.1, 50.0),
            exploration=_number(settings.get("exploration", 0.1), "exploration", 0.0, 1.0),
            retained_fraction=_number(settings.get("retained_fraction", 0.5), "retained_fraction", 0.05, 1.0),
            learning_rate=_number(settings.get("learning_rate", 0.002), "learning_rate", 1e-5, 0.1),
            batch_size=_number(settings.get("batch_size", 10), "batch_size", 2, 100, integer=True),
        )
    elif name == "sigs":
        _closed(settings, SIGS_KEYS, "solver.settings (sigs)")
        s = dict(
            slots=_number(settings.get("slots", 2), "slots", 1, 4, integer=True),
            functions=_subset(settings.get("functions", list(SIGS_FUNCTIONS)), SIGS_FUNCTIONS, "functions"),
            broad_draws=_number(settings.get("broad_draws", 60), "broad_draws", 1, 2000, integer=True),
            focused_rounds=_number(settings.get("focused_rounds", 2), "focused_rounds", 0, 10, integer=True),
            focused_draws=_number(settings.get("focused_draws", 60), "focused_draws", 1, 2000, integer=True),
            cma_population=_number(settings.get("cma_population", 20), "cma_population", 4, 200, integer=True),
            cma_generations=_number(settings.get("cma_generations", 100), "cma_generations", 0, 2000, integer=True),
            cma_sigma=_number(settings.get("cma_sigma", 0.5), "cma_sigma", 1e-3, 10.0),
        )
    else:
        raise Rejected("solver.name must be 'fex' or 'sigs'")
    search = raw.get("search") or {}
    _closed(search, SEARCH_KEYS, "search")
    coarse = _number(search.get("coarse_seconds", budget["coarse_seconds_max"]), "search.coarse_seconds",
                     budget["coarse_seconds_min"], budget["coarse_seconds_max"])
    pool = _number(search.get("pool", budget["pool_max"]), "search.pool", 1, budget["pool_max"], integer=True)
    text = raw.get("coordinate")
    if not isinstance(text, str):
        raise Rejected("coordinate must be a string expression in q and beta")
    coordinate = Coordinate(text)  # Raises Rejected-compatible ValueError on any violation.
    notes = raw.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 4000:
        raise Rejected("notes must be a string of at most 4000 characters")
    return dict(
        solver=name,
        settings=s,
        coordinate=coordinate.text,
        coordinate_nodes=coordinate.nodes,
        initial_beta=_number(raw.get("initial_beta", 1.0), "initial_beta", 0.05, 20.0),
        seed=_number(raw.get("seed", 0), "seed", 0, 10**6, integer=True),
        coarse_seconds=coarse,
        pool=pool,
        notes=notes,
    )


def load(path, budget_path):
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    budget = json.loads(Path(budget_path).read_text())
    try:
        return normalize(raw, budget), budget
    except Rejected:
        raise
    except ValueError as error:
        raise Rejected(str(error)) from error
