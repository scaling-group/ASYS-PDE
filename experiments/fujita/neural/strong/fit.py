"""One Fujita PINN fit with a wall-clock deadline; returns the state with the lowest
equation loss on independent validation points.

Unchanged from the standard end-to-end record (``../standard/``): the ansatz (``model.py``), the
equation and its normalized residual rho = (u_t - Delta_r u - u^3) / (|u_t| + |Delta_r u| + |u^3|)
(``fujita_problem.Problem.pde_terms``), the initial dense points (4,096 uniform + 1,664 core,
``dense_sampling.dense_batch``), float64. The equation loss is
E = mean_uniform rho^2 + 0.2 mean_core rho^2.

Training tools (cited in ``experiments/fujita/README.md``):

* time bins: eta in [0, 1] is split into ``BINS`` equal bins; L_k is the bin-k part of a loss,
  so that sum_k L_k is the whole loss;
* arm ``causal``: causal weights w_k = exp(-eps sum_{j<k} E_j), not differentiated, with eps
  raised through ``EPSILONS`` whenever min_k w_k > ``DELTA`` (Wang, Sankaran & Perdikaris 2024);
* arm ``windows``: time marching over ``WINDOWS`` growing windows in eta during Adam,
  [0, 1/W], [0, 2/W], ..., [0, 1], one window per equal share of the Adam time; L-BFGS on the
  whole domain (Wight & Zhao 2020; Mattey & Ghosh 2022);
* loss weights lambda_u, lambda_c of the uniform and core terms, from the gradient norms of the
  two terms over the whole domain (without time weights),
  lambda_i <- 0.9 lambda_i + 0.1 (|g_u| + |g_c|) / |g_i| every ``WEIGHT_EVERY`` Adam steps and at
  every refresh (Wang, Teng & Perdikaris 2021; gradient-norm form of Wang et al. 2023);
* RAR-D (Wu et al. 2023): at ``REFRESHES`` equally spaced times, draw fresh candidate pools of
  uniform and core points, and add ``ADD_UNIFORM`` / ``ADD_CORE`` of them drawn without
  replacement with probability proportional to s / mean(s) + 1, s = w_bin |rho| (k = 1, c = 1);
* Adam with a cosine learning rate from lr to lr/10 for ``adam_fraction`` of the allowance, then
  L-BFGS (lr 0.5, strong Wolfe, max_iter 1, max_eval 25, history 20, tolerances 1e-9/1e-12) with
  the weights frozen between refreshes and the optimizer restarted at each refresh.

The objective trained is sum_k w_k (lambda_u L_{u,k} + lambda_c L_{c,k}). Every
``VALIDATE_SECONDS`` and at the end, E is measured on the validation points (fresh uniform and
core points given by the driver, used for nothing else); the returned state has the lowest
validation E. The reference bank is never opened (``audit.py``).
"""
import time

START = time.monotonic()
CPU = time.process_time()
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

NEURAL = HERE.parent
sys.path.insert(0, str(NEURAL / 'sources'))
sys.path.insert(0, str(NEURAL))
from model import StrongNeural, parameter_count  # noqa: E402
from fujita_problem import Problem  # noqa: E402
from dense_sampling import dense_batch  # noqa: E402

CORE_WEIGHT = .2
BINS = 32
EPSILONS = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
DELTA = .99
WINDOWS = 8
WEIGHT_EVERY = 100
WEIGHT_ALPHA = .9
REFRESHES = 16
ADD_UNIFORM, ADD_CORE = 128, 52
POOL = 4096
RAR_K, RAR_C = 1., 1.
VALIDATION_UNIFORM = VALIDATION_CORE = 8192
VALIDATE_SECONDS = 60.
FINALIZE_MARGIN = 30.
UNCHANGED_STOP = 50
BLOCK = 2048


class Budget(Exception):
    pass


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def bins(points):
    eta = StrongNeural.eta(points[:, 1]).detach()
    return torch.clamp((eta * BINS).floor().long(), 0, BINS - 1)


def squared(problem, model, points):
    residual, scale = problem.pde_terms(model, points)
    return (residual / scale).square()[:, 0]


def measured(problem, model, points):
    return torch.cat([squared(problem, model, b).detach() for b in points.split(BLOCK)])


def equation(problem, model, uniform, core):
    return float(measured(problem, model, uniform).mean() + CORE_WEIGHT * measured(problem, model, core).mean())


class Objective:
    def __init__(self, problem, model, arm, uniform, core):
        self.problem, self.model, self.arm = problem, model, arm
        self.uniform, self.core = uniform, core
        self.bu, self.bc = bins(uniform), bins(core)
        self.lam_u, self.lam_c = 1., CORE_WEIGHT
        self.eps_index = 0
        self.active_bins = BINS // WINDOWS if arm == 'windows' else BINS
        self.frozen = None
        self.last_weights = torch.ones(BINS)

    def add(self, uniform, core):
        self.uniform, self.core = torch.cat([self.uniform, uniform]), torch.cat([self.core, core])
        self.bu, self.bc = bins(self.uniform), bins(self.core)

    def parts(self):
        qu = squared(self.problem, self.model, self.uniform)
        qc = squared(self.problem, self.model, self.core)
        lu = torch.zeros(BINS).index_add(0, self.bu, qu) / len(qu)
        lc = torch.zeros(BINS).index_add(0, self.bc, qc) / len(qc)
        return lu, lc

    def weights(self, lu, lc):
        if self.frozen is not None:
            return self.frozen
        if self.arm == 'windows':
            return (torch.arange(BINS) < self.active_bins).double()
        e = (lu + CORE_WEIGHT * lc).detach()
        before = torch.cat([e.new_zeros(1), torch.cumsum(e, 0)[:-1]])
        return torch.exp(-EPSILONS[self.eps_index] * before)

    def __call__(self):
        lu, lc = self.parts()
        w = self.weights(lu, lc)
        self.last_weights = w.detach()
        value = (w * (self.lam_u * lu + self.lam_c * lc)).sum()
        return value, float((lu + CORE_WEIGHT * lc).sum().detach())

    def update_lambdas(self):
        """Gradient-norm balance of the uniform and core terms over the whole domain.

        The time weights are left out: with them, the causal weights' suppression of the late
        core points would be undone by a large core weight.
        """
        lu, lc = self.parts()
        params = [p for p in self.model.parameters() if p.requires_grad]
        norms = []
        for term in (lu.sum(), lc.sum()):
            grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            norms.append(float(torch.cat([g.reshape(-1) for g in grads if g is not None]).norm())
                         if term.requires_grad else 0.)
        nu, nc = norms
        if nu > 0 and nc > 0 and math.isfinite(nu + nc):
            self.lam_u = WEIGHT_ALPHA * self.lam_u + (1 - WEIGHT_ALPHA) * (nu + nc) / nu
            self.lam_c = WEIGHT_ALPHA * self.lam_c + (1 - WEIGHT_ALPHA) * (nu + nc) / nc
        return dict(grad_norm_uniform=nu, grad_norm_core=nc, lam_u=self.lam_u, lam_c=self.lam_c)

    def freeze(self):
        """Fix the time weights for L-BFGS (windows: the whole domain)."""
        self.frozen = None
        if self.arm == 'windows':
            self.active_bins = BINS
        qu = measured(self.problem, self.model, self.uniform)
        qc = measured(self.problem, self.model, self.core)
        lu = torch.zeros(BINS).index_add(0, self.bu, qu) / len(qu)
        lc = torch.zeros(BINS).index_add(0, self.bc, qc) / len(qc)
        self.frozen = self.weights(lu, lc).detach()
        self.last_weights = self.frozen

    def bin_weight(self, points):
        return self.last_weights[bins(points)]


def rar_d(problem, model, objective, pool, rng, count):
    """Pick ``count`` pool points with probability proportional to s/mean(s) + 1, s = w |rho|."""
    s = (objective.bin_weight(pool) * measured(problem, model, pool).sqrt()).numpy() ** RAR_K
    mean = s.mean()
    density = (s / mean if mean > 0 and np.isfinite(mean) else np.zeros_like(s)) + RAR_C
    index = rng.choice(len(pool), size=count, replace=False, p=density / density.sum())
    return pool[np.sort(index)]


def fit(seed, arm, inputs, depth, width, fourier_scale, adam_fraction, lr, validation_seeds, deadline, out):
    start_wall = time.time() - (time.monotonic() - START)
    allowance = deadline - start_wall
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    elapsed = lambda: time.monotonic() - START  # noqa: E731
    train_end = allowance - FINALIZE_MARGIN
    adam_end = adam_fraction * allowance
    assert 0 < adam_end < train_end, (adam_end, train_end)
    refresh_times = [allowance * j / (REFRESHES + 1) for j in range(1, REFRESHES + 1)]

    problem = Problem('cpu')
    model = StrongNeural(seed, depth, width, inputs, fourier_scale)
    count = sum(v.numel() for v in model.parameters())
    assert count == parameter_count(depth, width)
    (uniform, _, _), core, sampling = dense_batch(problem, blocks=8)
    val_u = problem.batch(count=VALIDATION_UNIFORM, seed=validation_seeds[0])[0]
    val_c = problem.core_points(VALIDATION_CORE, validation_seeds[1])
    objective = Objective(problem, model, arm, uniform, core)

    history, validation, events = [], [], []
    best = dict(loss=math.inf)

    def validate(step, phase):
        v = equation(problem, model, val_u, val_c)
        tr = equation(problem, model, objective.uniform, objective.core)
        if not math.isfinite(v):
            raise ValueError('nonfinite validation loss')
        row = dict(step=step, phase=phase, elapsed=elapsed(), validation_loss=v, training_loss=tr,
                   uniform_points=len(objective.uniform), core_points=len(objective.core))
        validation.append(row)
        if v < best['loss']:
            best.update(loss=v, state=snapshot(model), row=row)

    def make_lbfgs():
        return torch.optim.LBFGS(model.parameters(), lr=.5, max_iter=1, max_eval=25, history_size=20,
                                 tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def refresh(j, step, phase):
        pool_u = problem.batch(count=POOL, seed=seed * 1000 + j)[0]
        pool_c = problem.core_points(POOL, seed * 1000 + 100 + j)
        rng = np.random.default_rng(seed * 1000 + 200 + j)
        new_u = rar_d(problem, model, objective, pool_u, rng, ADD_UNIFORM)
        new_c = rar_d(problem, model, objective, pool_c, rng, ADD_CORE)
        objective.add(new_u, new_c)
        event = dict(event='rar_d', refresh=j, step=step, phase=phase, elapsed=elapsed(),
                     uniform_points=len(objective.uniform), core_points=len(objective.core),
                     added_uniform_sha256=sha(new_u), added_core_sha256=sha(new_c),
                     added_core_eta_mean=float(StrongNeural.eta(new_c[:, 1]).mean()),
                     added_uniform_eta_mean=float(StrongNeural.eta(new_u[:, 1]).mean()))
        if phase == 'lbfgs':
            objective.frozen = None
            event.update(objective.update_lambdas())
            objective.freeze()
        events.append(event)

    step, phase, stop, failure = 0, 'adam', 'training_time', None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    next_refresh, next_validation = 0, 0.
    unchanged = 0

    def closure():
        if elapsed() >= train_end:
            raise Budget('training_time')
        opt.zero_grad()
        value, eq = objective()
        if not torch.isfinite(value):
            raise ValueError('nonfinite loss')
        value.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('nonfinite gradient')
        closure.eqs.append(eq)
        return value

    try:
        while True:
            now = elapsed()
            if now >= next_validation:
                validate(step, phase)
                next_validation = elapsed() + VALIDATE_SECONDS
            if now >= train_end:
                raise Budget('training_time')
            if next_refresh < REFRESHES and now >= refresh_times[next_refresh]:
                next_refresh += 1
                refresh(next_refresh, step, phase)
                if phase == 'lbfgs':
                    opt, unchanged = make_lbfgs(), 0
            if phase == 'adam' and now >= adam_end:
                phase = 'lbfgs'
                validate(step, 'adam_end')
                events.append(dict(event='adam_to_lbfgs', step=step, elapsed=elapsed(), **objective.update_lambdas()))
                objective.freeze()
                events.append(dict(event='frozen_time_weights', weights=objective.frozen.tolist(), elapsed=elapsed()))
                opt, unchanged = make_lbfgs(), 0
            if phase == 'adam' and arm == 'windows':
                window = min(WINDOWS, int(now / adam_end * WINDOWS) + 1)
                if window * BINS // WINDOWS != objective.active_bins:
                    objective.active_bins = window * BINS // WINDOWS
                    events.append(dict(event='window', window=window, eta_end=window / WINDOWS, step=step,
                                       elapsed=now))
            before = snapshot(model)
            closure.eqs = []
            step += 1
            try:
                if phase == 'adam':
                    fraction = min(1., now / adam_end)
                    opt.param_groups[0]['lr'] = lr / 10 + (lr - lr / 10) * .5 * (1 + math.cos(math.pi * fraction))
                    value = closure()
                    opt.step()
                    if step % WEIGHT_EVERY == 0:
                        objective.update_lambdas()
                    if arm == 'causal' and objective.eps_index < len(EPSILONS) - 1 \
                            and float(objective.last_weights.min()) > DELTA:
                        objective.eps_index += 1
                        events.append(dict(event='epsilon', epsilon=EPSILONS[objective.eps_index], step=step,
                                           elapsed=elapsed()))
                else:
                    value = opt.step(closure)
                    after = model.state_dict()
                    unchanged = unchanged + 1 if all(torch.equal(v, after[k]) for k, v in before.items()) else 0
            except Budget:
                model.load_state_dict(before)
                raise
            history.append(dict(step=step, phase=phase, elapsed=elapsed(), objective=float(value.detach()),
                                training_loss=closure.eqs[0], eps=EPSILONS[objective.eps_index] if arm == 'causal' else None,
                                lam_u=objective.lam_u, lam_c=objective.lam_c,
                                min_weight=float(objective.last_weights.min())))
            if phase == 'lbfgs' and unchanged >= UNCHANGED_STOP:
                stop = 'unchanged_lbfgs_steps'
                break
    except Budget as exc:
        stop = str(exc)
    except (ValueError, RuntimeError) as exc:
        failure, stop = type(exc).__name__ + ': ' + str(exc), 'failed'
    try:
        validate(step, 'end')
    except (ValueError, RuntimeError) as exc:
        failure = failure or type(exc).__name__ + ': ' + str(exc)

    eligible = 'state' in best
    if eligible:
        torch.save(best['state'], out / 'selected.pt')
    write(out / 'history.json', history)
    result = dict(seed=seed, arm=arm, inputs=inputs, depth=depth, width=width, fourier_scale=fourier_scale,
                  adam_fraction=adam_fraction, lr=lr, parameters=count, validation_seeds=list(validation_seeds),
                  start_wall=start_wall, allowance_seconds=allowance, adam_end_seconds=adam_end,
                  train_end_seconds=train_end, refresh_times=refresh_times, stop=stop, failure=failure,
                  eligible=eligible,
                  selected_validation_loss=best['loss'] if eligible else None,
                  selected=best.get('row'), steps=step, validation=validation, events=events,
                  final_points=dict(uniform=len(objective.uniform), core=len(objective.core),
                                    uniform_sha256=sha(objective.uniform), core_sha256=sha(objective.core)),
                  initial_sampling=sampling, validation_sha256=dict(uniform=sha(val_u), core=sha(val_c)),
                  constants=dict(core_weight=CORE_WEIGHT, bins=BINS, epsilons=EPSILONS, delta=DELTA,
                                 windows=WINDOWS, weight_every=WEIGHT_EVERY, weight_alpha=WEIGHT_ALPHA,
                                 refreshes=REFRESHES, add_uniform=ADD_UNIFORM, add_core=ADD_CORE, pool=POOL,
                                 rar_k=RAR_K, rar_c=RAR_C, validation_uniform=VALIDATION_UNIFORM,
                                 validation_core=VALIDATION_CORE, validate_seconds=VALIDATE_SECONDS,
                                 finalize_margin=FINALIZE_MARGIN, unchanged_stop=UNCHANGED_STOP),
                  reference_access=False, opened_files=audit.opened(),
                  torch=torch.__version__, threads=torch.get_num_threads())
    result.update(wall_seconds=elapsed(), cpu_seconds=time.process_time() - CPU)
    write(out / 'fit.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', choices=('causal', 'windows'), required=True)
    parser.add_argument('--inputs', choices=('base', 'similarity'), required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--fourier-scale', type=float, required=True)
    parser.add_argument('--adam-fraction', type=float, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--validation-seeds', type=int, nargs=2, required=True)
    parser.add_argument('--deadline', type=float, required=True, help='absolute time.time() deadline')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    result = fit(args.seed, args.arm, args.inputs, args.depth, args.width, args.fourier_scale, args.adam_fraction,
                 args.lr, args.validation_seeds, args.deadline, args.out)
    print(json.dumps({k: result[k] for k in ('seed', 'stop', 'selected_validation_loss', 'steps', 'wall_seconds')}),
          flush=True)
    return 0 if result['eligible'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
