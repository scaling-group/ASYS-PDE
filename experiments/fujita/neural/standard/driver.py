"""Fully automated end-to-end Fujita neural run: tuning sweep, selection by training loss, final fits.

Started once per run. Within ``total_seconds`` of wall time from its own start it
1. fits every (architecture, Adam fraction) pair in ``config.json`` concurrently until
   ``sweep_seconds``, one CPU thread per fit;
2. selects the configuration whose fit reached the lowest training loss;
3. fits ``final_fits`` fresh initializations of that configuration concurrently until
   ``total_seconds - driver_margin_seconds``;
4. returns the final fit with the lowest training loss as the run's frozen state.
No reference data are read; no decision depends on anything but training loss.
"""
import time

T0_WALL = time.time()
T0 = time.monotonic()
import argparse
import itertools
import json
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
KILL_GRACE = 30.


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def launch(jobs, deadline, folder):
    """Run fit.py for each job concurrently and wait; return their fit.json summaries."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    procs = []
    for job in jobs:
        out = folder / job['name']
        cmd = [PYTHON, '-u', str(HERE / 'fit.py'), '--seed', str(job['seed']), '--depth', str(job['depth']),
               '--width', str(job['width']), '--adam-fraction', repr(job['adam_fraction']),
               '--lr', repr(job['lr']), '--deadline', repr(deadline), '--out', str(out)]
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
        fit = {k: v for k, v in fit.items() if k not in ('sampling', 'batch_sha256')}
        results.append(dict(job, returncode=proc.returncode, **fit))
    return results


def best(results):
    eligible = [r for r in results if r.get('eligible')]
    if not eligible:
        raise RuntimeError('no eligible fit')
    return min(eligible, key=lambda r: r['selected_training_loss'])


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
    record = dict(run=args.run, pilot=pilot, config=cfg, start_wall=T0_WALL, host=os.uname().nodename,
                  pbs_job=os.environ.get('PBS_JOBID'), python=PYTHON, reference_access=False)
    write(args.out / 'run.json', record)

    base = cfg['seed_base'] + 100 * args.run
    sweep_jobs = [dict(name=f'sweep-{i:02d}', seed=base + i, depth=d, width=w, adam_fraction=f, lr=cfg['lr'])
                  for i, ((d, w), f) in enumerate(itertools.product(cfg['architectures'], cfg['adam_fractions']), 1)]
    sweep_deadline = T0_WALL + cfg['sweep_seconds']
    (args.out / 'sweep').mkdir()
    sweep = launch(sweep_jobs, sweep_deadline, args.out / 'sweep')
    chosen = best(sweep)
    record.update(sweep=sweep, selected_config={k: chosen[k] for k in ('name', 'depth', 'width', 'adam_fraction', 'lr')},
                  sweep_end_elapsed=time.monotonic() - T0)
    write(args.out / 'run.json', record)

    final_jobs = [dict(name=f'final-{j:02d}', seed=base + 50 + j, depth=chosen['depth'], width=chosen['width'],
                       adam_fraction=chosen['adam_fraction'], lr=chosen['lr'])
                  for j in range(1, cfg['final_fits'] + 1)]
    final_deadline = T0_WALL + cfg['total_seconds'] - cfg['driver_margin_seconds']
    (args.out / 'final').mkdir()
    final = launch(final_jobs, final_deadline, args.out / 'final')
    winner = best(final)
    shutil.copy(args.out / 'final' / winner['name'] / 'selected.pt', args.out / 'selected.pt')
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    record.update(final=final, selected_fit=winner['name'], selected_seed=winner['seed'],
                  selected_training_loss=winner['selected_training_loss'], parameters=winner['parameters'],
                  fit_cpu_seconds=sum(r.get('cpu_seconds', 0.) for r in sweep + final),
                  children_cpu_seconds=children.ru_utime + children.ru_stime,
                  wall_seconds=time.monotonic() - T0,
                  within_allowance=time.monotonic() - T0 <= cfg['total_seconds'])
    write(args.out / 'run.json', record)
    print(json.dumps({k: record[k] for k in ('run', 'selected_config', 'selected_fit', 'selected_training_loss',
                                             'parameters', 'wall_seconds', 'within_allowance')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
