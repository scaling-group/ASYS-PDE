"""Fujita PINN run on one GPU: sweep, selection by independent equation loss, final fits.

``../strong/driver.py`` with step counts instead of a wall-clock allowance. It
1. fits every (arm, inputs, architecture, ansatz) combination in ``config.json`` for
   ``sweep_adam_steps`` Adam steps and then L-BFGS, ``concurrent_fits`` processes at a time on
   the one GPU;
2. selects the configuration whose returned state has the lowest equation loss on the run's
   validation points (fresh uniform and core points, seeds ``seed_base + 100 run + 98/99``,
   used for nothing else);
3. fits ``final_fits`` fresh initializations of that configuration on the full schedule
   (``adam_steps`` Adam steps, then at most ``lbfgs_steps`` L-BFGS steps);
4. returns the final fit with the lowest validation equation loss as the run's frozen state.
No reference data are read (``audit.py``); no decision uses the training-point loss.

Shared sweep (to keep three runs within the GPU budget): ``--sweep-only`` stops after step 2
and records the selected configuration; ``--sweep-from DIR`` skips steps 1-2 and takes the
configuration selected in DIR (selected on that run's validation points). Each run still selects
its own final fit on its own validation points. Sweep cells use ``sweep_lbfgs_steps`` L-BFGS
steps (default ``lbfgs_steps``).
"""
import time

T0_WALL = time.time()
T0 = time.monotonic()
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

PYTHON = sys.executable
DROP = ('validation', 'events', 'initial_sampling', 'refresh_times', 'constants')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def launch(jobs, adam_steps, folder, cfg, validation_seeds, lbfgs_steps=None):
    """Run fit.py for each job, ``concurrent_fits`` at a time; return their fit.json summaries."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    pending, running, done = list(jobs), [], []
    while pending or running:
        while pending and len(running) < cfg['concurrent_fits']:
            job = pending.pop(0)
            out = folder / job['name']
            cmd = [PYTHON, '-u', str(HERE / 'fit.py'), '--seed', str(job['seed']), '--arm', job['arm'],
                   '--inputs', job['inputs'], '--depth', str(job['depth']), '--width', str(job['width']),
                   '--ansatz', job['ansatz'], '--fourier-scale', repr(cfg['fourier_scale']),
                   '--lr', repr(cfg['lr']), '--adam-steps', str(adam_steps),
                   '--lbfgs-steps', str(cfg['lbfgs_steps'] if lbfgs_steps is None else lbfgs_steps), '--validate-every', str(cfg['validate_every']),
                   '--dtype', cfg['dtype'], '--validation-seeds', *map(str, validation_seeds),
                   '--out', str(out)]
            log = (folder / f"{job['name']}.log").open('w')
            running.append((job, out, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        time.sleep(5)
        for item in [r for r in running if r[2].poll() is not None]:
            running.remove(item)
            done.append(item)
    results = []
    for job, out, proc, log in done:
        log.close()
        try:
            fit = json.loads((out / 'fit.json').read_text())
        except (OSError, ValueError) as exc:
            fit = dict(eligible=False, failure=f'no fit.json: {exc}')
        fit = {k: v for k, v in fit.items() if k not in DROP}
        results.append(dict(job, returncode=proc.returncode, **fit))
    results.sort(key=lambda r: r['name'])
    return results


def best(results):
    eligible = [r for r in results if r.get('eligible')]
    if not eligible:
        raise RuntimeError('no eligible fit')
    return min(eligible, key=lambda r: r['selected_validation_loss'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=int, required=True, choices=(1, 2, 3))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--pilot-steps', type=int, nargs=3, metavar=('SWEEP_ADAM', 'ADAM', 'LBFGS'),
                        help='debugging pilots only (shortened schedule)')
    parser.add_argument('--sweep-only', action='store_true', help='stop after the sweep and its selection')
    parser.add_argument('--sweep-from', type=Path, help='reuse the configuration selected by this finished sweep')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    pilot = args.pilot_steps is not None
    if pilot:
        cfg.update(zip(('sweep_adam_steps', 'adam_steps', 'lbfgs_steps'), args.pilot_steps))
        cfg['sweep_lbfgs_steps'] = cfg['lbfgs_steps']
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, args.out / 'config.json')
    base = cfg['seed_base'] + 100 * args.run
    validation_seeds = (base + 98, base + 99)
    record = dict(run=args.run, pilot=pilot, config=cfg, validation_seeds=validation_seeds, start_wall=T0_WALL,
                  host=os.uname().nodename, pbs_job=os.environ.get('PBS_JOBID'), python=PYTHON,
                  reference_access=False)
    write(args.out / 'run.json', record)

    keys = ('name', 'arm', 'inputs', 'depth', 'width', 'ansatz')
    if args.sweep_from is not None:
        shared = json.loads((args.sweep_from / 'run.json').read_text())
        assert shared['pilot'] == pilot and 'selected_config' in shared
        sweep, chosen = [], shared['selected_config']
        record.update(sweep_from=str(args.sweep_from), sweep_from_run=shared['run'],
                      sweep_from_validation_seeds=shared['validation_seeds'], selected_config=chosen)
    else:
        sweep_jobs = [dict(name=f'sweep-{i:02d}', seed=base + i, arm=a, inputs=n, depth=d, width=w, ansatz=z)
                      for i, (z, a, n, (d, w)) in enumerate(itertools.product(cfg['ansatz'], cfg['arms'],
                                                                              cfg['inputs'], cfg['architectures']), 1)]
        (args.out / 'sweep').mkdir()
        sweep = launch(sweep_jobs, cfg['sweep_adam_steps'], args.out / 'sweep', cfg, validation_seeds,
                       cfg.get('sweep_lbfgs_steps'))
        chosen = best(sweep)
        record.update(sweep=sweep, selected_config={k: chosen[k] for k in keys})
    record.update(sweep_end_elapsed=time.monotonic() - T0)
    write(args.out / 'run.json', record)
    if args.sweep_only:
        record.update(wall_seconds=time.monotonic() - T0, opened_files=audit.opened())
        record.update(gpu_hours=record['wall_seconds'] / 3600)
        write(args.out / 'run.json', record)
        print(json.dumps({k: record[k] for k in ('run', 'selected_config', 'wall_seconds')}), flush=True)
        return 0

    final_jobs = [dict(name=f'final-{j:02d}', seed=base + 50 + j, **{k: chosen[k] for k in keys[1:]})
                  for j in range(1, cfg['final_fits'] + 1)]
    (args.out / 'final').mkdir()
    final = launch(final_jobs, cfg['adam_steps'], args.out / 'final', cfg, validation_seeds)
    winner = best(final)
    shutil.copy(args.out / 'final' / winner['name'] / 'selected.pt', args.out / 'selected.pt')
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(final=final, selected_fit=winner['name'], selected_seed=winner['seed'],
                  selected_validation_loss=winner['selected_validation_loss'],
                  selected_training_loss=winner['selected']['training_loss'], parameters=winner['parameters'],
                  fit_cpu_seconds=sum(r.get('cpu_seconds', 0.) for r in sweep + final),
                  children_cpu_seconds=children.ru_utime + children.ru_stime,
                  wall_seconds=time.monotonic() - T0, opened_files=audit.opened())
    record.update(gpu_hours=record['wall_seconds'] / 3600)
    write(args.out / 'run.json', record)
    print(json.dumps({k: record[k] for k in ('run', 'selected_config', 'selected_fit', 'selected_validation_loss',
                                             'parameters', 'wall_seconds', 'gpu_hours')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
