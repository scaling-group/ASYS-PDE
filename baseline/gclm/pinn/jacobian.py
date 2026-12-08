"""Residual vector and parameter Jacobian of the shared support-aware objective.

core_fitting.Objective returns sum_i w_i * ratio_i with
ratio_i = (sum_k T_ki)^2 / sum_k T_ki^2 (its detached term scale cancels).
residuals() returns r_i = sqrt(w_i) * sum_k T_ki / sqrt(sum_k T_ki^2), so that
sum(r^2) equals the objective; tests check this against Objective itself.

Residual i depends on the profile only through its own collocation radius x_i,
the 2 x Q quadrature radii x_i*u and x_i/u used by the shared Operators, the
weighted mass (shared by every site) and beta. jacobian() first takes one
backward pass from the residuals to those values, then forms every row as the
gradient of a weighted sum of profile values over that row's own radii.
"""
import numpy as np
import torch
from torch.func import functional_call, grad, jvp, vmap

from single_anchor import ANCHOR


def _terms(objective, h, hp, lower, upper, mass, beta):
    """Objective.__call__ terms from profile values; Operators code is reused."""
    x = torch.tensor(np.exp(objective.t), dtype=torch.float64)
    calls = [lower, upper, h.reshape(-1, 1)]

    def profile(_):
        return calls.pop(0)

    g, V = objective.operator(profile, x)
    if calls:
        raise RuntimeError("Unexpected Operators call pattern")
    lam = (1 + beta) / (1 - ANCHOR)
    D = x * hp
    return torch.stack((h, beta * D, ANCHOR * lam * ((V / x) / mass) * D, -lam * (g / mass) * h))


def _ratio(objective, terms):
    return objective.w.sqrt() * terms.sum(0) / terms.square().sum(0).sqrt()


def points(objective):
    x = torch.tensor(np.exp(objective.t), dtype=torch.float64)
    u = objective.operator.u
    return x, x.reshape(-1, 1) * u, x.reshape(-1, 1) / u


def residuals(objective, raw):
    """Differentiable residual vector; sum of squares equals objective(raw)."""
    x = torch.tensor(np.exp(objective.t), dtype=torch.float64, requires_grad=True)
    h = raw(x)
    hp = torch.autograd.grad(h.sum(), x, create_graph=True)[0]
    _, lower_x, upper_x = points(objective)
    lower, upper = raw(lower_x), raw(upper_x)
    mass = objective.mass(raw)
    terms = _terms(objective, h, hp, lower, upper, mass, raw.beta())
    if not bool(torch.isfinite(terms).all()):
        raise ValueError("Nonfinite residual terms")
    return _ratio(objective, terms)


def jacobian(objective, raw):
    """Return r (n) and J (n x P) for the trainable parameters, in named order."""
    names = [n for n, p in raw.named_parameters() if p.requires_grad]
    params = {n: raw.get_parameter(n).detach() for n in names}
    fixed = {n: p.detach() for n, p in raw.named_parameters() if not p.requires_grad}
    fixed.update(dict(raw.named_buffers()))

    def h_fn(p, z):
        return functional_call(raw, (p, fixed), (z,))

    def beta_fn(p):
        return p["log_beta"].exp() if "log_beta" in p else fixed["log_beta"].exp()

    x, lower_x, upper_x = points(objective)
    with torch.no_grad():
        h = h_fn(params, x)
        lower, upper = h_fn(params, lower_x), h_fn(params, upper_x)
    hp = jvp(lambda z: h_fn(params, z), (x,), (torch.ones_like(x),))[1].detach()
    leaves = [v.detach().clone().requires_grad_(True) for v in (h, hp, lower, upper)]
    n = len(x)
    mass_value = objective.mass(raw).detach()
    mass_leaf = mass_value.expand(n).clone().requires_grad_(True)
    beta_leaf = beta_fn(params).expand(n).clone().requires_grad_(True)
    r = _ratio(objective, _terms(objective, *leaves, mass_leaf, beta_leaf))
    a_h, a_hp, a_low, a_up, a_mass, a_beta = torch.autograd.grad(
        r.sum(), leaves + [mass_leaf, beta_leaf])

    def row(xi, low_i, up_i, ah, ahp, alow, aup, abeta):
        def q(p):
            hi = lambda z: h_fn(p, z)
            pts = torch.cat((xi.reshape(1), low_i, up_i))
            vals = hi(pts)
            deriv = jvp(hi, (xi.reshape(1),), (torch.ones(1, dtype=xi.dtype),))[1][0]
            return (ah * vals[0] + (alow * vals[1:1 + len(low_i)]).sum()
                    + (aup * vals[1 + len(low_i):]).sum() + ahp * deriv + abeta * beta_fn(p))
        return grad(q)(params)

    rows = vmap(row)(x, lower_x, upper_x, a_h, a_hp, a_low, a_up, a_beta)
    # Mass is shared by every residual: add its rank-one contribution.
    raw.zero_grad(set_to_none=True)
    objective.mass(raw).backward()
    mass_grad = {k: raw.get_parameter(k).grad.detach().clone() for k in names}
    raw.zero_grad(set_to_none=True)
    J = torch.cat([(rows[k] + a_mass.reshape(-1, *[1] * mass_grad[k].dim()) * mass_grad[k]
                    ).reshape(n, -1) for k in names], dim=1)
    return r.detach(), J
