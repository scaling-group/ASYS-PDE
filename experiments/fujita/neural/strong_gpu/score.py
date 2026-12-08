"""Score the frozen state of each completed run with the existing Fujita readout (float64, CPU).

Uses ``experiments/fujita/evaluate.py`` (``assess`` and ``residuals``): relative
full-trajectory and final-time field error with the dr dt quadrature on the 289-time,
3,549-radius reference, plus the normalized residual diagnostics on the original training
points and the readout's independent points. Run only after all runs have finished; the result
is never fed back into fitting or selection. Pilots are refused.

``--fits`` scores individual fit directories instead (each sweep cell's frozen state, for
reporting whether residual-based selection picked well); it reads ``fit.json`` and
``selected.pt`` of each fit and is run only after the driver has finished.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import evaluate  # noqa: E402
from model import StrongNeural  # noqa: E402


def load(run):
    record = json.loads((run / 'run.json').read_text())
    assert not record['pilot'], 'Pilots are never scored against reference data'
    chosen, cfg = record['selected_config'], record['config']
    model = StrongNeural(record['selected_seed'], chosen['depth'], chosen['width'], chosen['inputs'],
                         cfg['fourier_scale'], chosen['ansatz']).double()
    model.load_state_dict(torch.load(run / 'selected.pt', map_location='cpu', weights_only=True), strict=True)
    return record, model


def load_fit(fit_dir):
    fit = json.loads((fit_dir / 'fit.json').read_text())
    model = StrongNeural(fit['seed'], fit['depth'], fit['width'], fit['inputs'], fit['fourier_scale'],
                         fit['ansatz']).double()
    model.load_state_dict(torch.load(fit_dir / 'selected.pt', map_location='cpu', weights_only=True), strict=True)
    return fit, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', default=[])
    parser.add_argument('--fits', type=Path, nargs='+', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    reference_sha256 = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    with np.load(args.reference, allow_pickle=False) as data:
        radii, times, truth = data['r'], data['t'], data['u']
    assert truth.shape == (289, 3549) and radii[-1] == 5 and times[-1] == .020385594
    rows = []
    if args.fits:
        for fit_dir in args.fits:
            fit, model = load_fit(fit_dir)
            rows.append(dict(fit=str(fit_dir), **{k: fit[k] for k in ('seed', 'arm', 'inputs', 'depth', 'width',
                                                                        'ansatz', 'parameters', 'steps', 'stop',
                                                                        'selected_validation_loss')},
                             state_sha256=hashlib.sha256((fit_dir / 'selected.pt').read_bytes()).hexdigest(),
                             **evaluate.assess(model, radii, times, truth)))
            print(json.dumps({k: rows[-1][k] for k in ('fit', 'selected_validation_loss', 'full_percent',
                                                       'full_final_percent')}), flush=True)
        args.output.write_text(json.dumps(dict(units='Field errors are percentages (relative L2, dr dt).',
                                               reference=str(args.reference), reference_sha256=reference_sha256,
                                               rows=rows), indent=2, allow_nan=False) + '\n')
        return
    for run in args.runs:
        record, model = load(run)
        state_sha256 = hashlib.sha256((run / 'selected.pt').read_bytes()).hexdigest()
        rows.append(dict(run=record['run'], selected_fit=record['selected_fit'], seed=record['selected_seed'],
                         selected_state_sha256=state_sha256, parameters=record['parameters'],
                         selected_config=record['selected_config'],
                         selected_validation_loss=record['selected_validation_loss'],
                         selected_training_loss=record['selected_training_loss'],
                         **evaluate.residuals(model), **evaluate.assess(model, radii, times, truth)))
    summary = {key: dict(values=[r[key] for r in rows], median=float(np.median([r[key] for r in rows])))
               for key in ('full_percent', 'full_final_percent', 'selected_training_loss',
                           'selected_validation_loss', 'independent_objective')}
    args.output.write_text(json.dumps(dict(units='Field errors are percentages (relative L2, dr dt).',
                                           reference=str(args.reference), reference_sha256=reference_sha256,
                                           summary=summary, rows=rows), indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
