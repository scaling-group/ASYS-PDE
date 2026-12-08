"""End-to-end Allen-Cahn neural run: tuning sweep, selection by training loss, final fits.

Started once per run. Every decision inside the wall-time allowance is made
here from training losses only; no reference data are read.
"""
import time
DRIVER_STARTED = time.monotonic()
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WATCHDOG_GRACE = 60.


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def elapsed():
    return time.monotonic() - DRIVER_STARTED


def launch(fits, settings_path, out, log):
    """Run fits concurrently, one process and one thread each; kill only hung processes."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    running = []
    for fit in fits:
        folder = out/fit['id']
        stdout = open(out/f"{fit['id']}.stdout", 'w')
        stderr = open(out/f"{fit['id']}.stderr", 'w')
        command = [sys.executable, '-u', str(HERE/'fit.py'), '--config', json.dumps(fit['config']),
                   '--settings', str(settings_path), '--base-seed', str(fit['base_seed']),
                   '--init-seed', str(fit['init_seed']), '--seconds', repr(fit['seconds']), '--out', str(folder)]
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env)
        running.append((fit, process, time.monotonic(), stdout, stderr))
        log(dict(event='launched', id=fit['id'], seconds=fit['seconds'], pid=process.pid))
    results = {}
    for fit, process, launched, stdout, stderr in running:
        try:
            process.wait(timeout=max(1., launched + fit['seconds'] + WATCHDOG_GRACE - time.monotonic()))
            killed = False
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            killed = True
        stdout.close(); stderr.close()
        path = out/fit['id']/'fit.json'
        record = json.loads(path.read_text()) if path.is_file() else dict(eligible=False, failure='no fit.json')
        if killed:
            record.update(eligible=False, failure='watchdog_kill')
        record.update(id=fit['id'], returncode=process.returncode, watchdog_killed=killed)
        results[fit['id']] = record
        log(dict(event='finished', id=fit['id'], returncode=process.returncode, best_loss=record.get('best_loss'),
                 eligible=record.get('eligible'), stop=record.get('stop')))
    return results


def select(results):
    eligible = [r for r in results.values() if r.get('eligible') and r.get('best_loss') is not None]
    if not eligible:
        return None
    return min(eligible, key=lambda r: r['best_loss'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings', type=Path, default=HERE/'settings.json')
    parser.add_argument('--base-seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Output already exists; no overwrite/retry of a recorded run')
    args.out.mkdir(parents=True)
    settings_path = args.out/'settings.json'
    shutil.copyfile(args.settings, settings_path)
    settings = json.loads(settings_path.read_text())
    wall = float(settings['wall_seconds'])
    events = open(args.out/'events.jsonl', 'w')

    def log(entry):
        events.write(json.dumps(dict(at=stamp(), driver_seconds=elapsed(), **entry))+'\n')
        events.flush()

    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'driver.py', HERE/'fit.py', HERE/'model.py')}
    log(dict(event='start', base_seed=args.base_seed, wall_seconds=wall, host=os.uname().nodename,
             python=sys.executable, sources=sources))

    sweep_dir = args.out/'sweep'; sweep_dir.mkdir()
    sweep = [dict(id=c['name'], config=c, base_seed=args.base_seed, init_seed=args.base_seed+1000000,
                  seconds=float(settings['sweep_seconds'])) for c in settings['configs']]
    sweep_results = launch(sweep, settings_path, sweep_dir, log)
    chosen = select(sweep_results)
    selection = dict(rule='lowest best training loss among eligible sweep fits',
                     ranking=sorted(([r['id'], r.get('best_loss'), r.get('eligible')] for r in sweep_results.values()),
                                    key=lambda x: (not x[2], x[1] if x[1] is not None else float('inf'))),
                     selected=chosen['id'] if chosen else None, driver_seconds=elapsed())
    (args.out/'sweep_selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    log(dict(event='sweep_selected', selected=selection['selected']))

    final_results, final_choice = {}, None
    if chosen is not None:
        final_dir = args.out/'final'; final_dir.mkdir()
        seconds = wall - elapsed() - float(settings['final_margin_seconds'])
        finals = [dict(id=f"final-{j}", config=chosen['config'], base_seed=args.base_seed,
                       init_seed=args.base_seed+2000000+j, seconds=seconds) for j in range(int(settings['final_fits']))]
        final_results = launch(finals, settings_path, final_dir, log)
        final_choice = select(final_results)
    frozen = None
    if final_choice is not None:
        frozen_dir = args.out/'frozen'; frozen_dir.mkdir()
        source = args.out/'final'/final_choice['id']/'selected.pt'
        shutil.copyfile(source, frozen_dir/'selected.pt')
        frozen = dict(fit=final_choice['id'], config=final_choice['config'], best_loss=final_choice['best_loss'],
                      parameters=final_choice['parameters'], initialization_seed=final_choice['initialization_seed'],
                      selected_sha256=hashlib.sha256((frozen_dir/'selected.pt').read_bytes()).hexdigest())
        (frozen_dir/'frozen.json').write_text(json.dumps(frozen, indent=2)+'\n')
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    own = resource.getrusage(resource.RUSAGE_SELF)
    summary = dict(base_seed=args.base_seed, wall_allowance_seconds=wall, driver_wall_seconds=elapsed(),
                   within_allowance=elapsed() <= wall,
                   cpu_seconds_children=children.ru_utime+children.ru_stime, cpu_seconds_driver=own.ru_utime+own.ru_stime,
                   concurrency=max(len(settings['configs']), int(settings['final_fits'])),
                   sweep=selection, final_ranking=sorted(([r['id'], r.get('best_loss'), r.get('eligible')]
                                                         for r in final_results.values()),
                                                        key=lambda x: (not x[2], x[1] if x[1] is not None else float('inf'))),
                   frozen=frozen, reference_access=False, sources=sources)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    log(dict(event='end', frozen=frozen['fit'] if frozen else None))
    events.close()
    print(json.dumps(summary, indent=2))
    if frozen is None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
