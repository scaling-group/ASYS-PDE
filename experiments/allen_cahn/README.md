# Coupled Allen–Cahn interface modes

`selected/formula14/` contains the manuscript's selected 14-scalar expression;
`selected/formula12/` contains its 12-scalar extension. Each directory supplies
the original model, configuration, coefficient state and fitting definitions.
`neural/` supplies the three end-to-end PINN runs: their driver, fitter and
frozen states.

Each run had 3.5 hours, the elapsed time of the ASYS search, for both tuning
and final fits. A tanh network corrects a prescribed two-interface field. That
field already has the initial velocity required by the equation, which makes it
a stronger starting point than the static field given to ASYS. The field
preserves the initial trace and tangent, a bounded output and periodic outer
closure. A one-hour sweep fits six configurations: three tanh networks (four
hidden layers of 64 or 128 units, or six of 64), each with L-BFGS alone or
after Adam for the first third of the fit. Six new initializations of the
configuration with the lowest training loss are then fitted for the remaining
time. The run returns the fit with the lowest training loss among completed
steps. Incomplete steps are rolled back. Numerical reference fields do not
enter fitting or selection.

Two reference conventions are retained. The original-formula references use a
squared radial regularizer of `1e-14`; the PINN comparison uses `1e-12`. Both
use epsilon `0.04`. Their saved trajectory errors are:

| Construction | Fitted scalars | Relative field error |
| --- | ---: | ---: |
| 14-scalar formula | 14 | 0.7981% |
| 12-scalar formula | 12 | 0.9162% |
| PINN run 1 | 12,801 | 0.0819% |
| PINN run 2 | 12,801 | 0.1155% |
| PINN run 3 | 21,121 | 0.0557% |

The median PINN error is `0.0819%`. Runs 1 and 2 selected four hidden layers
of 64 units, and run 3 six of 64, each after an Adam stage. Each run's
driver wall time was 3.48 hours. Its six concurrent one-thread fits used
20.71, 20.74 and 20.75 CPU hours in runs 1–3. Each `neural/states/runN/` holds
the frozen state (`selected.pt`), its configuration (`frozen.json`) and the
driver's summary (`summary.json`), which records the run's base seed: 2026110401,
2026110411 and 2026110421 for runs 1–3.

Generate and assess the two banks from the repository root:

```bash
scripts/prepare_references.sh allen-cahn-original
scripts/prepare_references.sh allen-cahn
uv run python experiments/allen_cahn/evaluate.py \
  --original-reference references/allen-cahn-original/etdrk4-n384.npz \
  --current-reference references/allen-cahn/etdrk4-n384.npz \
  --output /tmp/allen-cahn.json
```

Either reference argument can be used alone. `--original-reference` assesses
both selected formulas against the `1e-14` bank. `--current-reference` assesses
the same frozen 14-scalar formula and all three PINN runs against the
`1e-12` bank, providing their comparison on a common reference. The readout
integrates squared field errors and reference energies over all 262 saved times
on the 384-square periodic grid, then takes their ratio's square root. It also reports the
reference interface-band error and symmetric periodic contour distances.
`expected.json` gives the saved results with their reference labels.

To repeat a 3.5-hour run with six concurrent processes, choose a fresh output
directory:

```bash
uv run python experiments/allen_cahn/neural/end_to_end/driver.py \
  --base-seed 2026110401 --out /tmp/ac-pinn-run1
```

The base seed fixes the samples and the initializations. Each run uses 4,096
residual, 512 initial and 64 boundary samples, plus a focused residual on the
same spatial points scaled by `0.55`. The loss, samples and L-BFGS settings
come from `neural/shared_runner.py`; `neural/end_to_end/settings.json` gives
the sweep, the time split and the configurations. The extended L-BFGS plateau
continuation audit is documented in
[neural/baseline_completion/](neural/baseline_completion/README.md). The older
geometric study's hard-jet control remains under `baseline/allen_cahn/`.

## Standard PINN on the jaxpi recipe

`neural/standard_pinn/` is a standard PINN for the same problem. It follows the
open-source recipe of Wang et al., "An Expert's Guide to Training
Physics-informed Neural Networks" (2023), as configured for Allen–Cahn in
[jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi)
(`examples/allen_cahn/configs/default.py`). The shared components are a
PyTorch port in `baseline/standard_pinn/pinn.py`. The network starts from the
static initial field only: there is no outer window and no initial-velocity
scaffold.

| Item | jaxpi `default.py` | Here |
| --- | --- | --- |
| Network | Mlp, 4 × 256, tanh | the same; Mlp and ModifiedMlp both tried |
| Embeddings | periodic (x), random Fourier (dim 256, scale 1) | periodic in x and y (period 2), Fourier dim 256, scale 1 or 2 |
| Weight factorization | mean 0.5, sd 0.1 | the same |
| Loss | initial term + causal residual (32 chunks, tol 1) | the same; initial term on a fixed 128 × 128 grid |
| Loss weights | grad-norm every 1,000 steps, momentum 0.9 | the same |
| Sampling | 4,096 fresh uniform points per step | the same |
| Optimizer | Adam 1e-3 × 0.9^(step/2000), 200k steps | the same |
| Precision | float32 | float32 on one NVIDIA A40; no TF32, no compilation |

Time enters the network as `t/8`. The implementation reproduces jaxpi's 1D
Allen–Cahn benchmark (`baseline/standard_pinn/allen_cahn_1d.py`). After 200k
steps its relative L2 error is `1.63e-3`; the published value is `5.84e-4`.

The configuration was selected by the mean squared residual on 65,536 fresh
uniform points, drawn from a seed used for nothing else. At seed 0 the two Mlp
cells gave residuals of `5.2e-8` (Fourier scale 1) and `1.6e-8` (scale 2).
Scale 2 was selected. The two ModifiedMlp cells were stopped before finishing
and were not used. The reference is read only after the states are frozen,
with the same metrics and the `1e-12` bank as the table above
(`neural/standard_pinn/readout.py`).

| Seed | Relative field error | Band error | Interface time RMS | Fresh-point residual | Training time (A40) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00175% | 0.00666% | 9.6e-6 | 1.60e-8 | 1.15 h |
| 1 | 0.00172% | 0.00655% | 1.5e-5 | 1.52e-8 | 0.74 h |
| 2 | 0.00164% | 0.00534% | 7.8e-6 | 1.49e-8 | 1.40 h |

- **Median and range:** the median relative field error is `0.00172%`, with a
  range of `0.00164–0.00175%`.
- **Size and cost:** the network has 265,090 parameters. Each run used one
  A40 for 200k steps at 40–75 steps/s. The card was about 60% busy, and the
  run peaked at 0.61 GB.
- **Total GPU time:** about 6 GPU hours, covering the three runs, the
  scale-1 cell (1.24 h) and the stopped cells.

Files and their contents:

- `neural/standard_pinn/states/seedN/` holds each frozen state (`state.pt`)
  with its record (`result.json`, `history.jsonl`).
- `neural/standard_pinn/expected.json` holds the readout.
- `neural/standard_pinn/sweep/` holds the seed-0 readout of both Mlp cells.

To repeat or read out a run:

```bash
uv run python experiments/allen_cahn/neural/standard_pinn/train.py \
  --arch mlp --fourier-scale 2 --seed 0 --out /tmp/ac2d-seed0
uv run python experiments/allen_cahn/neural/standard_pinn/readout.py \
  --reference references/allen-cahn/etdrk4-n384.npz \
  --runs experiments/allen_cahn/neural/standard_pinn/states/seed0 \
  experiments/allen_cahn/neural/standard_pinn/states/seed1 \
  experiments/allen_cahn/neural/standard_pinn/states/seed2 --output /tmp/ac2d-pinn.json
```
