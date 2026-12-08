"""gCLM PINN baseline: representation, residual Jacobian and far-field expansion."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PINN = ROOT / "baseline/gclm/pinn"
KERNEL = ROOT / "baseline/gclm/kernel"
POLICY = ROOT / "configs/eve/application/asys-gclm-profile/fit_policy.json"


@pytest.fixture(scope="module")
def modules():
    sys.path[:0] = [str(KERNEL), str(PINN)]
    torch.set_default_dtype(torch.float64)
    import core_fitting
    import jacobian
    import model

    spec = importlib.util.spec_from_file_location("pinn_tail", PINN / "tail.py")
    tail = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tail)
    return core_fitting, jacobian, model, tail


def perturbed(model, coordinate, seed=1):
    raw = model.build_model(dict(initial_beta=1.0, stages=[dict(
        coordinate=coordinate, width=8, depth=2, seed=seed)]))
    with torch.no_grad():
        raw.stages[0].net.out.weight.normal_(0, 0.1)
        raw.log_beta.fill_(-0.3)
    return raw


def objective(core_fitting, raw):
    policy = json.loads(POLICY.read_text())
    work = core_fitting.Work(600, 10**12)
    value = core_fitting.Objective(policy, policy["terminal"], work)
    value.refresh(raw)
    return value


@pytest.mark.parametrize("coordinate", ["s", "logr"])
def test_untrained_model_is_the_starter(modules, coordinate):
    _, _, model, _ = modules
    raw = model.build_model(dict(initial_beta=1.0, stages=[dict(
        coordinate=coordinate, width=8, depth=2, seed=3)]))
    x = torch.linspace(-50, 50, 101)
    assert torch.equal(raw(x), x * torch.exp(-torch.log1p(x.square())))
    y = perturbed(model, coordinate)
    assert torch.equal(y(-x), -y(x)) and float(y(torch.zeros(1))[0]) == 0


@pytest.mark.parametrize("coordinate", ["s", "logr"])
def test_residuals_and_jacobian_match_the_shared_objective(modules, coordinate):
    core_fitting, jacobian, model, _ = modules
    raw = perturbed(model, coordinate)
    obj = objective(core_fitting, raw)
    r, J = jacobian.jacobian(obj, raw)
    assert math.isclose(float(r.square().sum()), float(obj(raw)), rel_tol=1e-12)
    params = list(raw.parameters())
    for i in (0, 96, 192):
        row = torch.autograd.grad(jacobian.residuals(obj, raw)[i], params)
        row = torch.cat([g.reshape(-1) for g in row])
        assert torch.allclose(row, J[i], rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("coordinate", ["s", "logr"])
def test_far_field_expansion_matches_direct_evaluation(modules, coordinate, tmp_path):
    _, _, model, tail = modules
    raw = perturbed(model, coordinate)
    config = dict(initial_beta=1.0, stages=[dict(coordinate=coordinate, width=8, depth=2, seed=1)])
    (tmp_path / "model_config.json").write_text(json.dumps(config))
    torch.save(raw.state_dict(), tmp_path / "raw_state.pt")
    (tmp_path / "normalization.json").write_text(json.dumps(dict(amplitude=1.0, origin_slope=1.0)))
    e = tail.expansion(tmp_path)
    alpha = e["alpha"]
    errors = []
    for x in (1e4, 1e8, 1e16):
        with torch.no_grad():
            value = float(raw(torch.tensor([x]))[0])
        first = e["C"] * x**-alpha * (1 + sum(t["coefficient"] / e["C"] * x**-t["gamma"]
                                               for t in e["leading_terms"]))
        errors.append(abs(value / first - 1))
    # Dropped second-order terms decay faster than the listed first-order ones.
    assert errors[0] < 1e-2 and errors[2] < 1e-6
    assert errors[2] <= errors[1] + 1e-14 and errors[1] <= errors[0] + 1e-14
