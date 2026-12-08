"""One Fujita PINN fit on a fixed step schedule (GPU, float32 by default); returns the state
with the lowest equation loss on independent validation points.

This is ``../strong/fit.py`` with three changes and nothing else:

1. the schedule is counted in steps instead of wall-clock seconds: ``adam_steps`` Adam steps
   (cosine learning rate lr -> lr/10), then at most ``lbfgs_steps`` L-BFGS steps (stopping
   early after ``UNCHANGED_STOP`` steps that leave the parameters unchanged, as before). The 16
   RAR-D refreshes sit at equally spaced Adam steps (``../strong/`` spread them over the whole
   allowance, which on CPU ended long before 200k steps); the windows arm advances its window
   in equal shares of the Adam steps; validation runs every ``validate_every`` steps and at the
   end of each phase;
2. ``--device`` and ``--dtype`` (training only; the readout stays float64 on CPU);
3. ``--ansatz free`` (``model.py``) besides the supplied seed.

Unchanged from ``../strong/``: the network, the normalized residual
rho = (u_t - Delta_r u - u^3) / (|u_t| + |Delta_r u| + |u^3|), the initial dense points (4,096
uniform + 1,664 core), E = mean_uniform rho^2 + 0.2 mean_core rho^2, 32 time bins, causal
weights with eps raised through 1e1..1e6 whenever min_k w_k > 0.99, 8 growing windows,
grad-norm weights lambda_u, lambda_c every 100 Adam steps and at refreshes, RAR-D (128 uniform +
52 core points from fresh pools of 4,096, density s/mean(s) + 1, s = w_bin |rho|), L-BFGS
(lr 0.5, strong Wolfe, max_iter 1, max_eval 25, history 20, tolerances 1e-9/1e-12) restarted
at refreshes, 8,192 + 8,192 validation points (plus the core's origin points). The reference
bank is never opened (``audit.py``).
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
UNCHANGED_STOP = 50
BLOCK = 8192

DEVICE, DTYPE = 'cpu', torch.float64


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def put(t):
    return t.to(device=DEVICE, dtype=DTYPE)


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


def zeros():
    return torch.zeros(BINS, device=DEVICE, dtype=DTYPE)


class Objective:
    def __init__(self, problem, model, arm, uniform, core):
        self.problem, self.model, self.arm = problem, model, arm
        self.uniform, self.core = uniform, core
        self.bu, self.bc = bins(uniform), bins(core)
        self.lam_u, self.lam_c = 1., CORE_WEIGHT
        self.eps_index = 0
        self.active_bins = BINS // WINDOWS if arm == 'windows' else BINS
        self.frozen = None
        self.last_weights = torch.ones(BINS, device=DEVICE, dtype=DTYPE)

        self.joined = torch.cat([uniform, core])

    def add(self, uniform, core):
        self.uniform, self.core = torch.cat([self.uniform, uniform]), torch.cat([self.core, core])
        self.bu, self.bc = bins(self.uniform), bins(self.core)
        self.joined = torch.cat([self.uniform, self.core])

    def parts(self):
        # One residual pass over uniform and core points together (fewer GPU launches; same values).
        qu, qc = squared(self.problem, self.model, self.joined).split([len(self.uniform), len(self.core)])
        lu = zeros().index_add(0, self.bu, qu) / len(qu)
        lc = zeros().index_add(0, self.bc, qc) / len(qc)
        return lu, lc

    def weights(self, lu, lc):
        if self.frozen is not None:
            return self.frozen
        if self.arm == 'windows':
            return (torch.arange(BINS, device=DEVICE) < self.active_bins).to(DTYPE)
        e = (lu + CORE_WEIGHT * lc).detach()
        before = torch.cat([e.new_zeros(1), torch.cumsum(e, 0)[:-1]])
        return torch.exp(-EPSILONS[self.eps_index] * before)

    def __call__(self):
        lu, lc = self.parts()
        w = self.weights(lu, lc)
        self.last_weights = w.detach()
        value = (w * (self.lam_u * lu + self.lam_c * lc)).sum()
        return value, (lu + CORE_WEIGHT * lc).sum().detach()

    def update_lambdas(self):
        """Gradient-norm balance of the uniform and core terms over the whole domain, without
        the time weights (as ``../strong/``)."""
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
        lu = zeros().index_add(0, self.bu, qu) / len(qu)
        lc = zeros().index_add(0, self.bc, qc) / len(qc)
        self.frozen = self.weights(lu, lc).detach()
        self.last_weights = self.frozen

    def bin_weight(self, points):
        return self.last_weights[bins(points)]


def rar_d(problem, model, objective, pool, rng, count):
    """Pick ``count`` pool points with probability proportional to s/mean(s) + 1, s = w |rho|."""
    s = (objective.bin_weight(pool) * measured(problem, model, pool).sqrt()).double().cpu().numpy() ** RAR_K
    mean = s.mean()
    density = (s / mean if mean > 0 and np.isfinite(mean) else np.zeros_like(s)) + RAR_C
    index = rng.choice(len(pool), size=count, replace=False, p=density / density.sum())
    return pool[torch.as_tensor(np.sort(index), device=pool.device)]


def fit(seed, arm, inputs, depth, width, fourier_scale, ansatz, lr, adam_steps, lbfgs_steps,
        validate_every, validation_seeds, out):
    torch.set_default_dtype(DTYPE)
    elapsed = lambda: time.monotonic() - START  # noqa: E731
    refresh_steps = [round(adam_steps * j / (REFRESHES + 1)) for j in range(1, REFRESHES + 1)]

    problem = Problem(DEVICE)
    model = StrongNeural(seed, depth, width, inputs, fourier_scale, ansatz).to(device=DEVICE, dtype=DTYPE)
    count = sum(v.numel() for v in model.parameters())
    assert count == parameter_count(depth, width, ansatz)
    (uniform, _, _), core, sampling = dense_batch(_CpuProblem(), blocks=8)
    uniform, core = put(uniform), put(core)
    val_u = put(problem.batch(count=VALIDATION_UNIFORM, seed=validation_seeds[0])[0])
    val_c = put(problem.core_points(VALIDATION_CORE, validation_seeds[1]))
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
        print(json.dumps(row), flush=True)
        if v < best['loss']:
            best.update(loss=v, state=snapshot(model), row=row)

    def make_lbfgs():
        return torch.optim.LBFGS(model.parameters(), lr=.5, max_iter=1, max_eval=25, history_size=20,
                                 tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn='strong_wolfe')

    def refresh(j, step, phase):
        pool_u = put(problem.batch(count=POOL, seed=seed * 1000 + j)[0])
        pool_c = put(problem.core_points(POOL, seed * 1000 + 100 + j))
        rng = np.random.default_rng(seed * 1000 + 200 + j)
        new_u = rar_d(problem, model, objective, pool_u, rng, ADD_UNIFORM)
        new_c = rar_d(problem, model, objective, pool_c, rng, ADD_CORE)
        objective.add(new_u, new_c)
        events.append(dict(event='rar_d', refresh=j, step=step, phase=phase, elapsed=elapsed(),
                           uniform_points=len(objective.uniform), core_points=len(objective.core),
                           added_uniform_sha256=sha(new_u), added_core_sha256=sha(new_c),
                           added_core_eta_mean=float(StrongNeural.eta(new_c[:, 1]).mean()),
                           added_uniform_eta_mean=float(StrongNeural.eta(new_u[:, 1]).mean())))

    step, phase, stop, failure = 0, 'adam', 'schedule_complete', None
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    unchanged, lbfgs_done, adam_seconds = 0, 0, None

    def closure():
        opt.zero_grad()
        value, eq = objective()
        if not torch.isfinite(value):
            raise ValueError('nonfinite loss')
        value.backward()
        closure.eqs.append(eq)
        return value

    def record(value):
        if step % 100 == 0 or phase == 'lbfgs':
            history.append(dict(step=step, phase=phase, elapsed=elapsed(), objective=float(value.detach()),
                                training_loss=float(closure.eqs[0]),
                                eps=EPSILONS[objective.eps_index] if arm == 'causal' else None,
                                lam_u=objective.lam_u, lam_c=objective.lam_c,
                                min_weight=float(objective.last_weights.min())))

    try:
        validate(0, 'start')
        next_refresh = 0
        while step < adam_steps:
            if next_refresh < REFRESHES and step >= refresh_steps[next_refresh]:
                next_refresh += 1
                refresh(next_refresh, step, phase)
            if arm == 'windows':
                window = min(WINDOWS, step * WINDOWS // adam_steps + 1)
                if window * BINS // WINDOWS != objective.active_bins:
                    objective.active_bins = window * BINS // WINDOWS
                    events.append(dict(event='window', window=window, eta_end=window / WINDOWS, step=step,
                                       elapsed=elapsed()))
            fraction = step / adam_steps
            opt.param_groups[0]['lr'] = lr / 10 + (lr - lr / 10) * .5 * (1 + math.cos(math.pi * fraction))
            closure.eqs = []
            value = closure()
            opt.step()
            step += 1
            if step % WEIGHT_EVERY == 0:
                objective.update_lambdas()
            if arm == 'causal' and objective.eps_index < len(EPSILONS) - 1 \
                    and float(objective.last_weights.min()) > DELTA:
                objective.eps_index += 1
                events.append(dict(event='epsilon', epsilon=EPSILONS[objective.eps_index], step=step,
                                   elapsed=elapsed()))
            record(value)
            if step % validate_every == 0:
                validate(step, phase)
        adam_seconds = elapsed()
        phase = 'lbfgs'
        validate(step, 'adam_end')
        events.append(dict(event='adam_to_lbfgs', step=step, elapsed=elapsed(), **objective.update_lambdas()))
        objective.freeze()
        events.append(dict(event='frozen_time_weights', weights=objective.frozen.tolist(), elapsed=elapsed()))
        opt, unchanged = make_lbfgs(), 0
        while lbfgs_done < lbfgs_steps:
            before = snapshot(model)
            closure.eqs = []
            value = opt.step(closure)
            step += 1
            lbfgs_done += 1
            after = model.state_dict()
            unchanged = unchanged + 1 if all(torch.equal(v, after[k]) for k, v in before.items()) else 0
            record(value)
            if lbfgs_done % (validate_every // 10 or 1) == 0:
                validate(step, phase)
            if unchanged >= UNCHANGED_STOP:
                stop = 'unchanged_lbfgs_steps'
                break
    except (ValueError, RuntimeError) as exc:
        failure, stop = type(exc).__name__ + ': ' + str(exc), 'failed'
    try:
        validate(step, 'end')
    except (ValueError, RuntimeError) as exc:
        failure = failure or type(exc).__name__ + ': ' + str(exc)

    eligible = 'state' in best
    if eligible:
        torch.save({k: v.cpu() for k, v in best['state'].items()}, out / 'selected.pt')
    write(out / 'history.json', history)
    result = dict(seed=seed, arm=arm, inputs=inputs, depth=depth, width=width, fourier_scale=fourier_scale,
                  ansatz=ansatz, lr=lr, parameters=count, validation_seeds=list(validation_seeds),
                  adam_steps=adam_steps, lbfgs_steps=lbfgs_steps, lbfgs_done=lbfgs_done,
                  refresh_steps=refresh_steps, stop=stop, failure=failure, eligible=eligible,
                  selected_validation_loss=best['loss'] if eligible else None,
                  selected=best.get('row'), steps=step, adam_seconds=adam_seconds,
                  validation=validation, events=events,
                  final_points=dict(uniform=len(objective.uniform), core=len(objective.core),
                                    uniform_sha256=sha(objective.uniform), core_sha256=sha(objective.core)),
                  initial_sampling=sampling, validation_sha256=dict(uniform=sha(val_u), core=sha(val_c)),
                  constants=dict(core_weight=CORE_WEIGHT, bins=BINS, epsilons=EPSILONS, delta=DELTA,
                                 windows=WINDOWS, weight_every=WEIGHT_EVERY, weight_alpha=WEIGHT_ALPHA,
                                 refreshes=REFRESHES, add_uniform=ADD_UNIFORM, add_core=ADD_CORE, pool=POOL,
                                 rar_k=RAR_K, rar_c=RAR_C, validation_uniform=VALIDATION_UNIFORM,
                                 validation_core=VALIDATION_CORE, validate_every=validate_every,
                                 unchanged_stop=UNCHANGED_STOP),
                  device=DEVICE, dtype=str(DTYPE).removeprefix('torch.'),
                  device_name=torch.cuda.get_device_name() if DEVICE.startswith('cuda') else 'cpu',
                  max_memory_gb=torch.cuda.max_memory_allocated() / 2**30 if DEVICE.startswith('cuda') else None,
                  reference_access=False, opened_files=audit.opened(), torch=torch.__version__)
    result.update(wall_seconds=elapsed(), cpu_seconds=time.process_time() - CPU)
    write(out / 'fit.json', result)
    return result


class _CpuProblem(Problem):
    """The fixed dense blocks are built on the CPU in float64 so that their hashes match
    ``../strong/``; they are moved to the device afterwards."""

    def __init__(self):
        super().__init__('cpu')


def main(argv=None):
    global DEVICE, DTYPE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', choices=('causal', 'windows'), required=True)
    parser.add_argument('--inputs', choices=('base', 'similarity'), required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--fourier-scale', type=float, required=True)
    parser.add_argument('--ansatz', choices=('seed', 'free'), default='seed')
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--adam-steps', type=int, required=True)
    parser.add_argument('--lbfgs-steps', type=int, required=True)
    parser.add_argument('--validate-every', type=int, default=1000)
    parser.add_argument('--validation-seeds', type=int, nargs=2, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--dtype', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    DEVICE, DTYPE = args.device, getattr(torch, args.dtype)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=False)
    result = fit(args.seed, args.arm, args.inputs, args.depth, args.width, args.fourier_scale, args.ansatz,
                 args.lr, args.adam_steps, args.lbfgs_steps, args.validate_every, args.validation_seeds, args.out)
    print(json.dumps({k: result[k] for k in ('seed', 'stop', 'selected_validation_loss', 'steps', 'wall_seconds')}),
          flush=True)
    return 0 if result['eligible'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
