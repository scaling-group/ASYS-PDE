"""One timed fit of the Allen-Cahn neural control for the end-to-end driver.

The loss, samples, L-BFGS settings, completed-step selection and rollback rules
are those of `../shared_runner.py`; the network size and an optional Adam stage
come from the configuration. No reference data are read.
"""
import time
PROCESS_STARTED = time.monotonic()
PROCESS_CPU_STARTED = time.process_time()
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import shared_runner as base  # noqa: E402  (pins one interop thread on import)


def setup(config, base_seed, init_seed, counts):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    path = base.ROOT / 'sources/official14'
    sys.path.insert(0, str(path))
    problem = base.load(path/'problem.py', '_current_ac_problem').Problem('cpu')
    torch.manual_seed(init_seed)
    model = base.load(HERE/'model.py', '_ac_sized_candidate').Candidate(
        dict(depth=config['depth'], width=config['width'])).cpu().double()
    batch = problem.batch(count=counts[0], ic_count=counts[1], boundary_count=counts[2], seed=base_seed)
    return problem, model, batch


def run(config, settings, base_seed, init_seed, out, seconds, started):
    reserve = float(settings['save_reserve_seconds'])
    counts = tuple(settings['counts'])
    scale = seconds / 1200.
    max_steps = int(settings['guards_per_1200_seconds']['steps'] * scale)
    max_closures = int(settings['guards_per_1200_seconds']['closures'] * scale)
    adam = settings['adam']
    adam_seconds = float(config['adam_fraction']) * seconds
    if seconds <= reserve:
        raise ValueError('Invalid budget')
    start = started
    deadline = start + seconds
    numerical_deadline = deadline - reserve
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    problem, model, batch = setup(config, base_seed, init_seed, counts)
    initial = base.clone_state(model)
    accepted = base.clone_state(model)
    best_state = base.clone_state(model)
    best = math.inf
    stop, failure = 'fit_time', None
    closures = completed_closures = accepted_steps = post_evaluations = outer_attempts = 0
    phase_counts = {}
    history = []
    source_paths = [HERE/'fit.py', HERE/'model.py', base.ROOT/'shared_runner.py',
        base.ROOT/'sources/neural_template.py', base.ROOT/'sources/official14/problem.py',
        base.ROOT/'sources/official14/asys_task/problem.py', base.ROOT/'sources/official14/asys_task/operators.py']
    sources = {str(p.relative_to(base.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}

    def guard(phase_end=None):
        if time.monotonic() >= numerical_deadline:
            raise base.BudgetStop('fit_time_including_save_reserve')
        if phase_end is not None and time.monotonic() >= phase_end:
            raise base.PhaseStop('adam_phase_time')

    try:
        guard()
        initial_loss = float(base.objective(problem, model, batch).detach())
        post_evaluations += 1
        if not math.isfinite(initial_loss):
            raise FloatingPointError('Nonfinite initial loss')
        best = initial_loss
        history.append(dict(kind='initial', step=0, seconds=time.monotonic()-start, loss=initial_loss))
        stages = ('adam', 'lbfgs') if adam_seconds > 0 else ('lbfgs',)
        for phase in stages:
            if phase == 'adam':
                optimizer = torch.optim.Adam(model.parameters(), lr=adam['lr_start'])
                phase_start = time.monotonic()
                phase_end = min(start+adam_seconds, numerical_deadline)
            else:
                optimizer, phase_end = base.lbfgs(model), None
            phase_counts[phase] = 0
            while True:
                guard()
                if accepted_steps >= max_steps: raise base.BudgetStop('outer_step_cap')
                if closures >= max_closures: raise base.BudgetStop('closure_cap')
                if phase == 'adam' and time.monotonic() >= phase_end:
                    break
                before = base.clone_state(model)
                if phase == 'adam':
                    # Cosine decay over the Adam stage's wall-clock allowance.
                    progress = min(1., (time.monotonic()-phase_start)/max(phase_end-phase_start, 1e-9))
                    optimizer.param_groups[0]['lr'] = adam['lr_end'] + (adam['lr_start']-adam['lr_end'])*.5*(1+math.cos(math.pi*progress))

                def closure():
                    nonlocal closures, completed_closures
                    guard(phase_end)
                    if closures >= max_closures: raise base.BudgetStop('closure_cap')
                    closures += 1
                    optimizer.zero_grad(set_to_none=True)
                    value = base.objective(problem, model, batch)
                    if value.ndim or not bool(torch.isfinite(value)):
                        raise FloatingPointError('Nonfinite closure objective')
                    value.backward()
                    if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                        raise FloatingPointError('Nonfinite closure gradient')
                    completed_closures += 1
                    guard(phase_end)
                    return value
                try:
                    outer_attempts += 1
                    optimizer.step(closure)
                    guard(phase_end)
                    optimizer.zero_grad(set_to_none=True)
                    value = float(base.objective(problem, model, batch).detach())
                    post_evaluations += 1
                    if not math.isfinite(value): raise FloatingPointError('Nonfinite post-step loss')
                    guard(phase_end)
                except base.PhaseStop:
                    model.load_state_dict(before, strict=True)
                    accepted = before
                    break
                except BaseException:
                    model.load_state_dict(before, strict=True)
                    accepted = before
                    raise
                accepted_steps += 1
                phase_counts[phase] += 1
                accepted = base.clone_state(model)
                if value < best:
                    best, best_state = value, base.clone_state(model)
                history.append(dict(kind='accepted', phase=phase, step=accepted_steps, closure=closures,
                    seconds=time.monotonic()-start, loss=value))
        stop = 'stage_caps'
    except base.BudgetStop as exc:
        stop = str(exc)
    except (FloatingPointError, ValueError, RuntimeError, OverflowError) as exc:
        stop, failure = 'failed', type(exc).__name__+': '+str(exc)
    save_start = time.monotonic()
    model.load_state_dict(best_state, strict=True)
    torch.save(initial, out/'initial.pt')
    torch.save(accepted, out/'last_complete.pt')
    torch.save(best_state, out/'selected.pt')
    (out/'history.json').write_text(json.dumps(history, separators=(',', ':'))+'\n')
    for name, expected in sources.items():
        if hashlib.sha256((base.ROOT/name).read_bytes()).hexdigest() != expected:
            failure, stop = 'Scientific source changed during fitting', 'failed'
    artifact_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    elapsed = time.monotonic()-start
    result = dict(config=config, base_seed=base_seed, initialization_seed=init_seed,
        component_seeds=dict(residual=base_seed, initial=base_seed+1, boundary=base_seed+2),
        counts=list(counts), batch_sha256=base.batch_hash(batch),
        source_sha256=sources, artifact_sha256=artifact_hashes,
        parameters=sum(p.numel() for p in model.parameters()),
        dtype=str(next(model.parameters()).dtype), device='cpu',
        threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        initial_loss=history[0]['loss'] if history else None,
        best_loss=best if math.isfinite(best) else None, accepted_steps=accepted_steps,
        outer_attempts=outer_attempts, closures_attempted=closures, closures_completed=completed_closures,
        post_step_objective_evaluations=post_evaluations, phase_steps=phase_counts,
        adam_seconds=adam_seconds, max_steps=max_steps, max_closures=max_closures,
        stop=stop, failure=failure, eligible=failure is None and accepted_steps > 0,
        budget_seconds=seconds, save_reserve_seconds=reserve,
        elapsed_including_setup_sampling_posteval_and_saving=elapsed,
        cpu_seconds=time.process_time()-PROCESS_CPU_STARTED, save_seconds=time.monotonic()-save_start,
        budget_overrun=elapsed > seconds, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch_version=str(torch.__version__), reference_access=False)
    path = out/'fit.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    result['elapsed_including_setup_sampling_posteval_and_saving'] = time.monotonic()-start
    result['budget_overrun'] = time.monotonic() > deadline
    if result['budget_overrun']:
        result.update(eligible=False, stop='budget_overrun', failure='Budget includes final writes; no silent overrun acceptance')
    path.write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='JSON object: name, depth, width, adam_fraction')
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--base-seed', type=int, required=True)
    parser.add_argument('--init-seed', type=int, required=True)
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Output already exists; no overwrite/retry of recorded fit')
    config = json.loads(args.config)
    settings = json.loads(args.settings.read_text())
    try:
        result = run(config, settings, args.base_seed, args.init_seed, args.out, args.seconds, PROCESS_STARTED)
    except Exception as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        result = dict(config=config, base_seed=args.base_seed, initialization_seed=args.init_seed,
            eligible=False, stop='failed', failure=type(exc).__name__+': '+str(exc), reference_access=False,
            elapsed_including_setup_sampling_posteval_and_saving=time.monotonic()-PROCESS_STARTED)
        (args.out/'fit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result.get(k) for k in ('config', 'best_loss', 'accepted_steps', 'stop', 'failure')}))
    if result['failure']: raise SystemExit(1)


if __name__ == '__main__':
    main()
