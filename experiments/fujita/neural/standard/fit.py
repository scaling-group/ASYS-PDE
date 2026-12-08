"""One Fujita neural fit with a wall-clock deadline; selects the lowest training loss.

Objective, sampling and optimizer settings: the dense 4,096 uniform + 1,664 core points,
loss = uniform mean of rho^2 + 0.2 * core mean, Adam with a cosine learning rate from lr to
lr/10, then L-BFGS (lr 0.5, strong Wolfe, max_iter 1, max_eval 25, history 20, tolerances
1e-9/1e-12). Training stops 15 s before the deadline or after 50 consecutive unchanged
L-BFGS steps. The returned state has the lowest training loss among the initial state and
all completed steps. Interrupted steps are discarded. No reference data are read.
"""
import time

START = time.monotonic()
CPU = time.process_time()
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(NEURAL / 'sources'))
sys.path.insert(0, str(NEURAL))
from model import Neural, parameter_count  # noqa: E402
from fujita_problem import Problem  # noqa: E402
from dense_sampling import dense_batch  # noqa: E402

FINALIZE_MARGIN = 15.
UNCHANGED_STOP = 50
MAX_CLOSURES = 10_000_000


class Budget(Exception):
    pass


class AdamEnd(Exception):
    pass


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fit(seed, depth, width, adam_fraction, lr, deadline, out):
    """Fit until the absolute ``deadline`` (time.time()); write selected.pt, history.json, fit.json."""
    start_wall = time.time() - (time.monotonic() - START)
    allowance = deadline - start_wall
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    elapsed = lambda: time.monotonic() - START  # noqa: E731
    train_end = allowance - FINALIZE_MARGIN
    adam_end = adam_fraction * allowance
    assert 0 <= adam_end < train_end, (adam_end, train_end)

    problem = Problem('cpu')
    model = Neural(seed, depth, width)
    count = sum(v.numel() for v in model.parameters())
    assert count == parameter_count(depth, width)
    batch, core, sampling = dense_batch(problem, blocks=8)
    batch_sha256 = {'uniform': hashlib.sha256(batch[0].numpy().tobytes()).hexdigest(),
                    'core': hashlib.sha256(core.numpy().tobytes()).hexdigest()}

    def objective():
        return problem.physics_loss(model, batch[0]) + .2 * problem.physics_loss(model, core)

    best = float(objective().detach())
    assert math.isfinite(best)
    selected, selected_step, selected_elapsed = snapshot(model), 0, elapsed()
    history = [dict(step=0, phase='initial', loss=best, elapsed=elapsed())]
    events = []
    attempted = completed = accepted = unchanged = 0
    stop, failure = 'training_time', None
    phase = 'adam' if adam_end > elapsed() else 'lbfgs'
    lr_min = lr / 10

    def make_lbfgs():
        return torch.optim.LBFGS(model.parameters(), lr=.5, max_iter=1, max_eval=25, history_size=20,
                                 tolerance_grad=1e-9, tolerance_change=1e-12,
                                 line_search_fn='strong_wolfe')

    opt = torch.optim.Adam(model.parameters(), lr=lr) if phase == 'adam' else make_lbfgs()

    def closure():
        nonlocal attempted, completed
        if attempted >= MAX_CLOSURES:
            raise Budget('closure_cap')
        attempted += 1
        if elapsed() >= train_end:
            raise Budget('training_time')
        if phase == 'adam' and elapsed() >= adam_end:
            raise AdamEnd()
        opt.zero_grad()
        loss = objective()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite loss')
        loss.backward()
        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
            raise ValueError('nonfinite gradient')
        completed += 1
        return loss

    step = 0
    try:
        while True:
            if elapsed() >= train_end:
                raise Budget('training_time')
            if phase == 'adam' and elapsed() >= adam_end:
                phase, opt, unchanged = 'lbfgs', make_lbfgs(), 0
                events.append(dict(event='adam_to_lbfgs', elapsed=elapsed(), step=step))
            before = snapshot(model)
            step += 1
            try:
                if phase == 'adam':
                    fraction = min(1., elapsed() / adam_end)
                    opt.param_groups[0]['lr'] = lr_min + (lr - lr_min) * .5 * (1 + math.cos(math.pi * fraction))
                    closure()
                    opt.step()
                else:
                    opt.step(closure)
                val = float(objective().detach())
                if not math.isfinite(val):
                    raise ValueError('nonfinite post-step loss')
                state = snapshot(model)
                done = elapsed()
                if done >= train_end:
                    raise Budget('training_time')
                if phase == 'adam' and done >= adam_end:
                    raise AdamEnd()
                accepted += 1
                same = all(torch.equal(v, state[k]) for k, v in before.items())
                unchanged = unchanged + 1 if phase == 'lbfgs' and same else 0
                history.append(dict(step=step, phase=phase, loss=val, elapsed=done))
                if val < best:
                    best, selected, selected_step, selected_elapsed = val, state, step, done
                if phase == 'lbfgs' and unchanged >= UNCHANGED_STOP:
                    stop = 'unchanged_lbfgs_steps'
                    break
            except AdamEnd:
                model.load_state_dict(before)
                phase, opt, unchanged = 'lbfgs', make_lbfgs(), 0
                events.append(dict(event='expired_adam_step_rollback_to_lbfgs', elapsed=elapsed(), step=step))
            except BaseException:
                model.load_state_dict(before)
                raise
    except Budget as exc:
        stop = str(exc)
    except (ValueError, RuntimeError) as exc:
        failure, stop = type(exc).__name__ + ': ' + str(exc), 'failed'

    model.load_state_dict(selected)
    torch.save(selected, out / 'selected.pt')
    write(out / 'history.json', history)
    result = dict(seed=seed, depth=depth, width=width, adam_fraction=adam_fraction, lr=lr,
                  parameters=count, start_wall=start_wall, allowance_seconds=allowance, adam_end_seconds=adam_end,
                  train_end_seconds=train_end, stop=stop, failure=failure,
                  eligible=failure is None and accepted > 0, selected_training_loss=best,
                  selected_step=selected_step, selected_elapsed=selected_elapsed, steps=step,
                  accepted_steps=accepted, attempted_closures=attempted, completed_closures=completed,
                  events=events, sampling=sampling, batch_sha256=batch_sha256, reference_access=False,
                  torch=torch.__version__, threads=torch.get_num_threads())
    result.update(wall_seconds=elapsed(), cpu_seconds=time.process_time() - CPU)
    write(out / 'fit.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--adam-fraction', type=float, required=True)
    parser.add_argument('--lr', type=float, required=True)
    parser.add_argument('--deadline', type=float, required=True, help='absolute time.time() deadline')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    result = fit(args.seed, args.depth, args.width, args.adam_fraction, args.lr, args.deadline, args.out)
    print(json.dumps({k: result[k] for k in ('seed', 'stop', 'selected_training_loss', 'steps', 'wall_seconds')}),
          flush=True)
    return 0 if result['eligible'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
