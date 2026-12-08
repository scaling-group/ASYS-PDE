"""Radial-profile references: collocation plus independent two-sided IVP."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import root

ANCHOR = 'f5bd9987fada497e789969dde5657d070e7a2eee'
S = np.array([[0., 0.], [0., -4.]])


def ode(x, y, p=None):
    return np.vstack((y[1], .5*x*y[1] + .5*y[0] - y[0]**3))


def ivp(x, y):
    return [y[1], (.5*x-4/x)*y[1] + .5*y[0] - y[0]**3]


def tail(c, x):
    d = 2*c-c**3
    e = -1.5*c*c*d
    f = -(10+3*c*c)*e/3-c*d*d
    g = -((28+3*c*c)*f+6*c*d*e+d**3)/4
    powers = np.array([1, 3, 5, 7, 9])
    coefficients = np.array([c, d, e, f, g])
    return (np.sum(coefficients/x**powers),
            np.sum(-powers*coefficients/x**(powers+1)))


def collocation(previous, R, tol, guess_a, guess_b, *, analytic_jacobian=False):
    x = np.unique(np.r_[np.linspace(0, 6, 601), np.geomspace(6, R, 401)])
    if previous is None:
        y = np.array([guess_a/np.sqrt(1+guess_b*x*x),
                      -guess_a*guess_b*x/(1+guess_b*x*x)**1.5])
        c = float(R*y[0, -1])
    else:
        y = previous.sol(np.minimum(x, previous.x[-1]))
        c = float(previous.p[0])
        for i in np.flatnonzero(x > previous.x[-1]):
            y[:, i] = tail(c, x[i])
    def boundary(left, right, p):
        value, derivative = tail(p[0], R)
        return np.array([left[1], right[0]-value, right[1]-derivative])
    def fun_jac(x, y, p):
        derivative = np.zeros((2, 2, len(x)))
        derivative[0, 1] = 1
        derivative[1, 0] = .5-3*y[0]**2
        derivative[1, 1] = .5*x
        return derivative, np.zeros((2, 1, len(x)))
    def boundary_jac(left, right, p):
        left_jac, right_jac, parameter_jac = np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 1))
        left_jac[0, 1], right_jac[1, 0], right_jac[2, 1] = 1, 1, 1
        parameter_jac[1:, 0] = -np.imag(np.array(tail(p[0]+1e-30j, R)))/1e-30
        return left_jac, right_jac, parameter_jac
    jacobians = dict(fun_jac=fun_jac, bc_jac=boundary_jac) if analytic_jacobian else {}
    max_nodes = 120000 if analytic_jacobian else 40000
    answer = solve_bvp(ode, boundary, x, y, p=np.array([c]), S=S,
                       tol=tol, bc_tol=tol/10, max_nodes=max_nodes, **jacobians)
    if not answer.success:
        raise ValueError(f'collocation failed: R={R}, tol={tol}: {answer.message}')
    return answer


def weights(x):
    return np.r_[(x[1]-x[0])/2, (x[2:]-x[:-2])/2, (x[-1]-x[-2])/2]


def relative(a, b, x):
    return float(np.sqrt(np.sum(weights(x)*(a-b)**2)/np.sum(weights(x)*b*b)))


def shooting(a, c, R):
    epsilon, match = 1e-6, 3.
    def halves(log_parameters, dense=False):
        origin, coefficient = np.exp(log_parameters)
        b = (.5*origin-origin**3)/10
        d = (1.5-3*origin*origin)*b/28
        initial = [origin+b*epsilon**2+d*epsilon**4,
                   2*b*epsilon+4*d*epsilon**3]
        outward = solve_ivp(ivp, (epsilon, match), initial, method='DOP853',
                             rtol=2e-11, atol=2e-13, dense_output=dense)
        inward = solve_ivp(ivp, (R, match), tail(coefficient, R), method='Radau',
                            rtol=2e-11, atol=2e-13, dense_output=dense)
        if not (outward.success and inward.success):
            raise ValueError('independent two-sided integration failed')
        return outward, inward
    def mismatch(log_parameters):
        outward, inward = halves(log_parameters)
        return outward.y[:, -1]-inward.y[:, -1]
    answer = root(mismatch, np.log([a, c]), tol=1e-9)
    error = float(np.max(np.abs(mismatch(answer.x))))
    if error > 1e-9:
        raise ValueError(f'two-sided matching did not converge: {error}')
    origin, coefficient = np.exp(answer.x)
    outward, inward = halves(answer.x, True)
    def profile(x):
        result = np.empty_like(x)
        result[x == 0] = origin
        core = (x > 0) & (x <= match)
        middle = (x > match) & (x <= R)
        result[core] = outward.sol(x[core])[0]
        result[middle] = inward.sol(x[middle])[0]
        for i in np.flatnonzero(x > R): result[i] = tail(coefficient, x[i])[0]
        return result
    return profile, dict(R=R, method='DOP853 outward; Radau inward; root matching at eta=3',
                         rtol=2e-11, atol=2e-13, origin_epsilon=epsilon,
                         matching_error=error, a=float(origin), c=float(coefficient))


def scaled_collocation(previous, X, tolerance, seed):
    # f(x) = Phi(x/a)/a, where x = a*eta. Solve for log(a) and log(c).
    epsilon = 1e-4
    x = np.unique(np.r_[np.geomspace(epsilon, .1, 101), np.linspace(.1, 30, 801),
                        np.geomspace(30, X, 501)])
    if previous is None:
        a = float(seed.y[0, 0])
        c = float(seed.p[0])
        p = np.log([a, c])
        physical = x/a
        values = seed.sol(np.minimum(physical, seed.x[-1]))
        for i in np.flatnonzero(physical > seed.x[-1]):
            values[:, i] = tail(c, physical[i])
        values[0] /= a
        values[1] /= a*a
    else:
        p = previous.p.copy()
        a, c = np.exp(p)
        values = previous.sol(np.minimum(x, previous.x[-1]))
        for i in np.flatnonzero(x > previous.x[-1]):
            value, derivative = tail(c, x[i]/a)
            values[:, i] = [value/a, derivative/(a*a)]

    def function(x, y, p):
        lam = .5*np.exp(-2*p[0])
        return np.vstack((y[1], (lam*x-4/x)*y[1]+lam*y[0]-y[0]**3))

    def function_jac(x, y, p):
        lam = .5*np.exp(-2*p[0])
        dy = np.zeros((2, 2, len(x)))
        dp = np.zeros((2, 2, len(x)))
        dy[0, 1] = 1
        dy[1, 0] = lam-3*y[0]**2
        dy[1, 1] = lam*x-4/x
        dp[1, 0] = -2*lam*(x*y[1]+y[0])
        return dy, dp

    def boundary(left, right, p):
        a, c = np.exp(p)
        lam = .5/(a*a)
        b = (lam-1)/10
        d = 3*(lam-1)*b/28
        e = ((5*lam-3)*d-3*b*b)/54
        value, derivative = tail(c, X/a)
        return np.array([left[0]-(1+b*epsilon**2+d*epsilon**4+e*epsilon**6),
                         left[1]-(2*b*epsilon+4*d*epsilon**3+6*e*epsilon**5),
                         right[0]-value/a, right[1]-derivative/(a*a)])

    def boundary_jac(left, right, p):
        dl = np.zeros((4, 2))
        dr = np.zeros((4, 2))
        dp = np.zeros((4, 2))
        dl[0, 0] = dl[1, 1] = dr[2, 0] = dr[3, 1] = 1
        for j in range(2):
            complex_p = p.astype(complex)
            complex_p[j] += 1e-30j
            dp[:, j] = np.imag(boundary(left, right, complex_p))/1e-30
        return dl, dr, dp

    answer = solve_bvp(function, boundary, x, values, p=p, tol=tolerance,
                       bc_tol=tolerance/10, fun_jac=function_jac,
                       bc_jac=boundary_jac, max_nodes=60000)
    if not answer.success:
        raise ValueError(f'Scaled collocation failed: X={X}, tol={tolerance}: {answer.message}')
    return answer


def solve_unscaled(eta):
    solution = None
    refinements = []
    previous_values = None
    for R, tolerance in ((20., 1e-6), (40., 1e-7), (80., 1e-8),
                         (160., 1e-8), (350., 1e-8), (700., 1e-10)):
        solution = collocation(solution, R, tolerance, 2., 1.)
        values = solution.sol(np.minimum(eta, R))[0]
        overlap = eta <= (refinements[-1]['R'] if refinements else R)
        change = relative(values[overlap], previous_values[overlap], eta[overlap]) if refinements else None
        refinements.append(dict(R=R, tolerance=tolerance, nodes=len(solution.x),
                                max_rms_residual=float(solution.rms_residuals.max()),
                                a=float(solution.y[0, 0]), c=float(solution.p[0]),
                                overlap_relative_l2_change=change))
        previous_values = values
    phi, derivative = solution.sol(eta)
    return phi, derivative, refinements


def solve_scaled(eta):
    seed = collocation(None, 20., 1e-6, 10., 10., analytic_jacobian=True)
    solution = None
    refinements = []
    previous_values = None
    for X, tolerance in ((1000., 1e-7), (2500., 1e-8), (5000., 1e-9),
                         (11000., 1e-10), (22000., 1e-10)):
        solution = scaled_collocation(solution, X, tolerance, seed)
        a, c = np.exp(solution.p)
        physical_outer = float(X/np.exp(solution.p[0]))
        scaled_eta = np.maximum(a*eta, solution.x[0])
        values = a*solution.sol(scaled_eta)[0]
        values[eta == 0] = a
        overlap = eta <= (min(physical_outer, refinements[-1]['physical_outer'])
                          if refinements else physical_outer)
        change = relative(values[overlap], previous_values[overlap], eta[overlap]) if refinements else None
        refinements.append(dict(scaled_outer=X, physical_outer=physical_outer, tolerance=tolerance,
                                nodes=len(solution.x), max_rms_residual=float(solution.rms_residuals.max()),
                                a=float(a), c=float(c), success=True, overlap_relative_l2_change=change))
        previous_values = values
    return values, solution.sol(scaled_eta)[1], refinements


def write_branch(destination, number, eta, generator, generator_sha):
    scaled = number == 2
    phi, derivative, refinements = (solve_scaled if scaled else solve_unscaled)(eta)
    final = refinements[-1]
    independent = []
    for R in (40., 80.):
        profile, receipt = shooting(final['a'], final['c'], R)
        values = profile(eta)
        receipt['relative_l2_to_collocation'] = relative(values, phi, eta)
        receipt['max_absolute_to_collocation'] = float(np.max(np.abs(values-phi)))
        independent.append(receipt)
    checks = dict(positive_on_dense_grid=bool(np.all(phi > 0)),
                  nonconstant=bool(phi[0] > np.sqrt(.5)+1e-3),
                  nonincreasing_on_dense_grid=bool(np.all(derivative <= 1e-10)),
                  domain_and_tolerance_change_below_1e_7=bool(final['overlap_relative_l2_change'] < 1e-7),
                  independent_methods_l2_below_1e_7=all(v['relative_l2_to_collocation'] < 1e-7 for v in independent),
                  independent_origins_relative_change_below_1e_7=bool(abs(independent[0]['a']-independent[1]['a'])/phi[0] < 1e-7))
    provenance = dict(file=generator.name, sha256=generator_sha, numpy=np.__version__, scipy=scipy.__version__,
                      source_anchor=ANCHOR, equation='Phi"+4 Phi\'/eta+Phi^3-Phi/2-eta Phi\'/2=0',
                      initial_guesses='exploratory numerical basins, outside all fresh candidate inputs')
    if scaled:
        checks['scaled_collocation_rms_below_2e_10'] = final['max_rms_residual'] < 2e-10
        checks['physical_outer_above_700'] = final['physical_outer'] > 700
        provenance['variable_scaling'] = 'x=a*eta, f=Phi/a; lambda=1/(2a^2); unknown log(a),log(c)'
        boundary = dict(origin='analytic expansion through scaled x^6 at x=1e-4',
                        far_field='algebraic expansion through eta^-9; physical outer above 700')
    else:
        checks['collocation_rms_below_2e_10'] = final['max_rms_residual'] < 2e-10
        boundary = dict(origin='regular radial expansion and derivative zero',
                        far_field='algebraic expansion through eta^-9; domain through 700')

    branch = f'observed-positive-branch-{number}'
    path = destination/f'{branch}.npz'
    np.savez_compressed(path, eta=eta, phi=phi)
    manifest = dict(qualified=all(checks.values()), case='fujita_profile', branch_id=branch,
                    branch_completeness='not claimed; two observed branches only',
                    file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    metric='resolved_trapezoid', generator_provenance=provenance,
                    refinement_evidence=dict(collocation=refinements, independent_shooting=independent, checks=checks),
                    grid=dict(eta_min=0, eta_max=350, core_step=.001, tail_log_points=4001, points=len(eta)),
                    boundary=boundary)
    (destination/f'{branch}.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(branch=branch, qualified=manifest['qualified'], checks=checks)), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    destination = parser.parse_args().output
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    generator = Path(__file__)
    generator_sha = hashlib.sha256(generator.read_bytes()).hexdigest()
    eta = np.unique(np.r_[np.linspace(0, 10, 10001), np.geomspace(10, 350, 4001)])
    records = [write_branch(destination, number, eta, generator, generator_sha) for number in (1, 2)]
    receipt = dict(model_calls=0, numerical_reference_work=True, generator_sha256=generator_sha,
                   destination=str(destination), elapsed_seconds=time.monotonic()-started, records=records)
    (destination/'qualification.json').write_text(json.dumps(receipt, indent=2)+'\n')
    qualified = all(record['qualified'] for record in records)
    print(json.dumps(dict(elapsed_seconds=receipt['elapsed_seconds'], all_qualified=qualified)), flush=True)
    return 0 if qualified else 1


if __name__ == '__main__':
    raise SystemExit(main())
