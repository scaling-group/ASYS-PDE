"""FEX search with coordinator-chosen coordinate, operator subset and settings.

Reuses the tail-capable FEX adaptation unchanged (controller, pool, the common
support-aware fitter, the frozen export and the common public assessment).
Only three things are parameterized: the compactified coordinate inside the
supplied envelope, the unary/binary operator subsets the controller may draw
from, and the search settings and budget.
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FEX = HERE.parent / "tail_capable" / "fex"
sys.path[:0] = [str(FEX), str(FEX / "kernel")]

import torch  # noqa: E402

import model as fex_model  # noqa: E402
import search as fex_search  # noqa: E402
from coordinate import Coordinate  # noqa: E402
from fex_workflow import CommonNumerical  # noqa: E402
from run import run_case  # noqa: E402

UNARY, BINARY = fex_model.UNARY, fex_model.BINARY
_ORIGINAL_FORMULA = fex_search.formula


class CoordinatedModel(fex_model.Model):
    """Same tree and coefficients; z = 1 - 2 s(q, beta) with the declared s."""

    def __init__(self, config):
        super().__init__(config)
        self.coordinate_text = config["coordinate"]
        self._coordinate = Coordinate(self.coordinate_text)

    def forward(self, y):
        z = 1 - 2 * self._coordinate.of_x(y, self.beta())
        origin = 1 - 2 * self._coordinate(torch.zeros_like(y[:1]), self.beta())
        correction = self.expression(z) - self.expression(origin.expand_as(z))
        power = (1 + 1 / self.beta()) / 2
        return y * torch.exp(-power * torch.log1p(y.square()) + correction)


class SubsetController(fex_search.Controller):
    """The original controller over a declared subset of each node's operators."""

    def __init__(self, depth, seed, temperature, unary, binary):
        super().__init__(depth, seed, temperature)
        self.unary = [UNARY.index(u) for u in unary]
        self.binary = [BINARY.index(b) for b in binary]
        self.kinds = [n["kind"] for n in fex_model.topology(depth)]
        self.choices = [len(self.unary) if k == "unary" else len(self.binary) for k in self.kinds]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = torch.nn.Sequential(
                torch.nn.Linear(20, 50), torch.nn.ReLU(), torch.nn.Linear(50, sum(self.choices))
            ).double()

    def to_global(self, local):
        return [[(self.unary if k == "unary" else self.binary)[a] for k, a in zip(self.kinds, row)]
                for row in local]

    def to_local(self, actions):
        return [[(self.unary if k == "unary" else self.binary).index(a) for k, a in zip(self.kinds, row)]
                for row in actions]


class CoordinatedNumerical(CommonNumerical):
    def __init__(self, settings, spec, policy):
        super().__init__(settings)
        self.Model = CoordinatedModel
        self.policy = policy
        self.spec = spec

    def controller(self, depth, seed):
        s = self.spec["settings"]
        policy = SubsetController(depth, 700000 + depth * 100 + seed, s["temperature"], s["unary"], s["binary"])
        optimizer = torch.optim.Adam(policy.parameters(), lr=s["learning_rate"])
        return policy, optimizer

    def sample(self, policy, count):
        local = policy.sample(count, self.spec["settings"]["exploration"]).tolist()
        return policy.to_global(local)

    def update(self, policy, optimizer, actions, rewards):
        optimizer.zero_grad()
        loss = policy.loss(torch.tensor(policy.to_local(actions)), rewards,
                           self.spec["settings"]["retained_fraction"])
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    def fit(self, path, config, stages, seconds, initial=None):
        config = dict(config, coordinate=self.spec["coordinate"])
        return super().fit(path, config, stages, seconds, initial)


def formula(model):
    record = _ORIGINAL_FORMULA(model)
    record["variable"] = f"z=1-2*s, s={model.coordinate_text}, q=x**2"
    record["raw_profile"] = "h(x)=x*exp(-(1+1/beta)/2*log1p(x**2)+E(z)-E(z(0)))"
    return record


def run(spec, output, policy):
    """One FEX search under the declared spec; returns run_case's result."""
    s = spec["settings"]
    terminal_seconds = policy["terminal"]["seconds"]
    settings = dict(
        mode="target",
        depths=[s["depth"]],
        seeds=[spec["seed"]],
        initial_beta=spec["initial_beta"],
        initial_sd=s["initial_sd"],
        controller=dict(temperature=s["temperature"], exploration=s["exploration"],
                        retained_fraction=s["retained_fraction"], learning_rate=s["learning_rate"],
                        batch_size=s["batch_size"], maximum_batches=100000),
        coarse=dict(fit_seconds_per_proposal=policy["coarse"]["seconds"],
                    total_fit_seconds=spec["coarse_seconds"],
                    phase_wall_seconds=spec["coarse_seconds"],
                    snapshots_after_batches=[], stages=policy["coarse"]["stages"]),
        pool_size=spec["pool"],
        terminal=dict(initialization="retained_coarse_state_from_this_run",
                      fit_seconds_per_expression=terminal_seconds, stages=policy["terminal"]["stages"]),
        case_wall_seconds=spec["coarse_seconds"] + spec["pool"] * (terminal_seconds + 180) + 600,
    )
    engine = CoordinatedNumerical(settings, spec, policy)
    engine.formula = formula  # readable records name the declared coordinate
    result = run_case(FEX, s["depth"], spec["seed"], settings, engine, output=output)
    chosen = result["public_selected"]
    selected = None
    if chosen:
        path = Path(output) / "terminal" / chosen
        config = json.loads((path / "model_config.json").read_text())
        raw = CoordinatedModel(config)
        raw.load_state_dict(torch.load(path / "state_dict.pt", weights_only=True, map_location="cpu"), strict=True)
        normal = json.loads((path / "normalization.json").read_text())
        selected = dict(identity=chosen, raw=raw, amplitude=normal["amplitude"], config=config,
                        slope=normal["origin_slope"], formula=json.loads((path / "formula.json").read_text()),
                        fit=json.loads((path / "fit.json").read_text()))
    summary = dict(coarse_attempts=result["coarse_attempts"], coarse_failures=result["coarse_failures"],
                   coarse_fitting_seconds=result["coarse_fitting_seconds"],
                   terminal=[dict(identity=t["identity"], origin=t["origin"],
                                  completed=t["fit"].get("completed"),
                                  public_score=(t.get("public") or {}).get("score"),
                                  admissible=(t.get("public") or {}).get("admissible"))
                             for t in result["terminal"]],
                   public_selected=chosen, elapsed_seconds=result["elapsed_seconds"])
    if not all(math.isfinite(v) for v in [summary["coarse_fitting_seconds"]]):
        raise ValueError("Nonfinite search accounting")
    return summary, selected
