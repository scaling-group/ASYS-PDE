"""Fully automated end-to-end Fujita PINN run: sweep, selection by independent equation loss, final fits.

Started once per run. Within ``total_seconds`` of wall time from its own start it
1. fits every (arm, inputs, architecture) triple in ``config.json`` concurrently until
   ``sweep_seconds``, one CPU thread per fit;
2. selects the configuration whose returned state has the lowest equation loss on the run's
   validation points (fresh uniform and core points, seeds ``seed_base + 100 run + 98/99``,
   used for nothing else);
3. fits ``final_fits`` fresh initializations of that configuration concurrently until
   ``total_seconds - driver_margin_seconds``;
4. returns the final fit with the lowest validation equation loss as the run's frozen state.
No reference data are read (``audit.py``); no decision uses the training-point loss.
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
KILL_GRACE = 30.
DROP = ('validation', 'events', 'initial_sampling', 'refresh_times', 'constants')


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def launch(jobs, deadline, folder, cfg, validation_seeds):
    """Run fit.py for each job concurrently and wait; return their fit.json summaries."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    procs = []
    for job in jobs:
        out = folder / job['name']
        cmd = [PYTHON, '-u', str(HERE / 'fit.py'), '--seed', str(job['seed']), '--arm', job['arm'],
               '--inputs', job['inputs'], '--depth', str(job['depth']), '--width', str(job['width']),
               '--fourier-scale', repr(cfg['fourier_scale']), '--adam-fraction', repr(cfg['adam_fraction']),
               '--lr', repr(cfg['lr']), '--validation-seeds', *map(str, validation_seeds),
               '--deadline', repr(deadline), '--out', str(out)]
        log = (folder / f"{job['name']}.log").open('w')
        procs.append((job, out, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    results = []
    for job, out, proc, log in procs:
        try:
            proc.wait(timeout=max(1., deadline + KILL_GRACE - time.time()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
        try:
            fit = json.loads((out / 'fit.json').read_text())
        except (OSError, ValueError) as exc:
            fit = dict(eligible=False, failure=f'no fit.json: {exc}')
        fit = {k: v for k, v in fit.items() if k not in DROP}
        results.append(dict(job, returncode=proc.returncode, **fit))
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
    parser.add_argument('--pilot-total-seconds', type=float, help='debugging pilots only')
    parser.add_argument('--pilot-sweep-seconds', type=float, help='debugging pilots only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    pilot = args.pilot_total_seconds is not None
    if pilot:
        cfg.update(total_seconds=args.pilot_total_seconds, sweep_seconds=args.pilot_sweep_seconds)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy(args.config, args.out / 'config.json')
    base = cfg['seed_base'] + 100 * args.run
    validation_seeds = (base + 98, base + 99)
    record = dict(run=args.run, pilot=pilot, config=cfg, validation_seeds=validation_seeds, start_wall=T0_WALL,
                  host=os.uname().nodename, pbs_job=os.environ.get('PBS_JOBID'), python=PYTHON,
                  reference_access=False)
    write(args.out / 'run.json', record)

    sweep_jobs = [dict(name=f'sweep-{i:02d}', seed=base + i, arm=a, inputs=n, depth=d, width=w)
                  for i, (a, n, (d, w)) in enumerate(itertools.product(cfg['arms'], cfg['inputs'],
                                                                       cfg['architectures']), 1)]
    (args.out / 'sweep').mkdir()
    sweep = launch(sweep_jobs, T0_WALL + cfg['sweep_seconds'], args.out / 'sweep', cfg, validation_seeds)
    chosen = best(sweep)
    keys = ('name', 'arm', 'inputs', 'depth', 'width')
    record.update(sweep=sweep, selected_config={k: chosen[k] for k in keys},
                  sweep_end_elapsed=time.monotonic() - T0)
    write(args.out / 'run.json', record)

    final_jobs = [dict(name=f'final-{j:02d}', seed=base + 50 + j, **{k: chosen[k] for k in keys[1:]})
                  for j in range(1, cfg['final_fits'] + 1)]
    (args.out / 'final').mkdir()
    final = launch(final_jobs, T0_WALL + cfg['total_seconds'] - cfg['driver_margin_seconds'],
                   args.out / 'final', cfg, validation_seeds)
    winner = best(final)
    shutil.copy(args.out / 'final' / winner['name'] / 'selected.pt', args.out / 'selected.pt')
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(final=final, selected_fit=winner['name'], selected_seed=winner['seed'],
                  selected_validation_loss=winner['selected_validation_loss'],
                  selected_training_loss=winner['selected']['training_loss'], parameters=winner['parameters'],
                  fit_cpu_seconds=sum(r.get('cpu_seconds', 0.) for r in sweep + final),
                  children_cpu_seconds=children.ru_utime + children.ru_stime,
                  wall_seconds=time.monotonic() - T0, opened_files=audit.opened())
    record.update(within_allowance=record['wall_seconds'] <= cfg['total_seconds'])
    write(args.out / 'run.json', record)
    print(json.dumps({k: record[k] for k in ('run', 'selected_config', 'selected_fit', 'selected_validation_loss',
                                             'parameters', 'wall_seconds', 'within_allowance')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
