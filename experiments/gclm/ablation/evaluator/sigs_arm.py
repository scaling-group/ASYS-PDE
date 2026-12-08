"""SIGS search with coordinator-chosen coordinate, function subset and settings.

Reuses the tail-capable SIGS adaptation (stored-atom broad/focused sampling,
latent decoding with CMA, the common fitter, export and the common assessment
child). Parameterized: the coordinate (via `sigs_shadow/expression.py`), the
elementary functions an atom may contain, the slot count and search settings.
"""
import ast
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIGS = HERE.parent / "tail_capable" / "sigs"
SHADOW = HERE / "sigs_shadow"
UPSTREAM = HERE.parent / "sigs_upstream"
sys.path[:0] = [str(SHADOW), str(SIGS), str(UPSTREAM / "upstream" / "src")]

import torch  # noqa: E402

import search_core  # noqa: E402
import structure  # noqa: E402
from expression import Profile  # noqa: E402
from single_anchor import load_profile  # noqa: E402

ALL_FUNCTIONS = ("sin", "cos", "exp", "log", "sqrt", "tanh")


def functions_in(text):
    tree = ast.parse(text.replace("^", "**"), mode="eval")
    return {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def substitute(parameterized, coefficients):
    """Fitted E with p0, p1, ... replaced by their values (readable record only)."""
    class Fill(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id.startswith("p") and node.id[1:].isdigit():
                return ast.copy_location(ast.Constant(float(coefficients[int(node.id[1:])])), node)
            return node
    tree = Fill().visit(ast.parse(parameterized, mode="eval"))
    return ast.unparse(ast.fix_missing_locations(tree))


def run(spec, output, policy_base):
    s = spec["settings"]
    allowed = set(s["functions"])
    terminal = policy_base["terminal"]["seconds"]
    policy = dict(policy_base)
    policy["proposed_search"] = dict(
        slots=[s["slots"]], seeds=[spec["seed"]], broad_draws=s["broad_draws"],
        focused_rounds=s["focused_rounds"], focused_draws=s["focused_draws"],
        cma=dict(population=s["cma_population"], generations=s["cma_generations"], sigma=s["cma_sigma"]),
        attempt_ceiling=100000, coarse_seconds=spec["coarse_seconds"], pool=spec["pool"],
        terminal_initialization="retained coarse raw state from this cold run only",
        common_assess_and_fresh_replay_seconds_per_terminal=120,
        booked_upper_bound_seconds=spec["coarse_seconds"] + spec["pool"] * (terminal + 180) + 600)
    original_candidate = structure.candidate

    def candidate(proposal, beta=1.0, amplitude=0.1):
        outside = set().union(*(functions_in(a) for a in proposal["atoms"])) - allowed
        if outside:
            raise ValueError(f"Atom uses functions outside the declared set: {sorted(outside)}")
        return original_candidate(proposal, beta=spec["initial_beta"], amplitude=amplitude)

    structure.candidate = candidate
    search_core.ROOT = SHADOW  # common assessment child runs through the shadow wrapper
    engine = search_core.Engine(UPSTREAM, policy)
    kept = [a for a in engine.atoms if functions_in(a["expression"]) <= allowed]
    engine.exclusions = engine.exclusions + [dict(index=a["index"], original=a["original"],
                                                  failure="function outside declared set")
                                             for a in engine.atoms if a not in kept]
    engine.atoms = kept
    if len(kept) < 5:
        raise ValueError(f"Only {len(kept)} stored atoms use the declared functions")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    search_core.write(root / "library.json", dict(accepted=len(kept), excluded=len(engine.exclusions),
                                                  functions=sorted(allowed)))
    result = search_core.run_case(root / "case", engine, s["slots"], spec["seed"], started=time.monotonic())
    chosen = result["public_selected"]
    selected = None
    if chosen:
        path = root / "case" / chosen
        frozen = load_profile(path / "saved")
        record = json.loads((path / "result.json").read_text())
        selected = dict(identity=chosen, raw=frozen.raw, amplitude=float(frozen.center_mass), slope=None,
                        config=dict(expression=frozen.raw.expression.original),
                        formula=json.loads((path / "formula.json").read_text()), fit=record.get("fit"))
        f = selected["formula"]
        f["coordinate"] = f"s={spec['coordinate']}, q=x**2"
        f["correction"] = "E(s)-E(s(0)); in E the atom variable x stands for s"
        f["raw_profile"] = "h(x)=x*exp(-(1+1/beta)/2*log1p(x**2)+E(s)-E(s(0)))"
        f["fitted_expression"] = substitute(f["parameterized"], f["coefficients"])
    summary = dict(coarse_attempts=result["coarse_attempts"], coarse_eligible=result["coarse_eligible"],
                   library_atoms=len(kept),
                   terminal=[dict(identity=t["identity"], status=t.get("status"),
                                  public_score=(t.get("assessment") or {}).get("score"),
                                  public_status=(t.get("assessment") or {}).get("status"),
                                  structure=t.get("structure")) for t in result["terminal"]],
                   cma=result.get("cma"), public_selected=chosen, elapsed_seconds=result["elapsed_seconds"],
                   failure=result.get("failure"))
    return summary, selected
