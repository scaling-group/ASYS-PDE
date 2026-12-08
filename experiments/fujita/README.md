# Transient radial Fujita field

The selected formulas approximate the five-dimensional radial equation
`u_t = u_rr + 4 u_r/r + u^3` with initial data `5 cos(pi r/10)` and a zero
boundary value at `r=5`. Their initial time compatibility and boundary response
are encoded in the representation. `selected/L/` uses the spatially local
reaction-clock response; `selected/U/` uses the uniform response. Both include
the original model, configuration, 14 fitted coefficients and fitting definitions.

`response_swap/` supplies the shared initial state and the two fitted states.
The readout applies each raw state to both response definitions without refitting.
This isolates the response formula's effect from coefficient adjustment:

| Coefficients | Local response | Uniform response |
| --- | ---: | ---: |
| Initial | 0.07975% | 0.29691% |
| Local fit | 0.08793% | 0.29170% |
| Uniform fit | 3.99072% | 3.99071% |

These are relative full-trajectory field errors. The selected fits were chosen
by their training objectives; the reference error is an assessment of those
states and does not select a replacement.

Each response-swap row also reports the normalized equation MSEs on the
original 512 uniform and 208 core fitting
points (seeds 107014 and 107015), and on an independent sample:
8,192 uniform and 8,704 core points, including 512 at the origin (seeds
2026110596 and 2026110597). The residual is
`rho = (u_t - d - u^3)/max(|u_t| + |d| + |u^3|, 1e-12)`, with
`d = u_rr + 4 u_r/r` and its regular origin limit. Each objective is the uniform
mean of `rho^2` plus `0.2` times its core mean. Sampling seeds, diagnostic
values and source provenance are recorded in `response_swap/expected.json`.

From the repository root:

```bash
scripts/prepare_references.sh fujita
uv run python experiments/fujita/evaluate.py \
  --reference references/fujita/fujita-forward.npz --output /tmp/fujita.json
```

Use `--cases selected`, `--cases response-swap` or `--cases standard-pinn` for
a subset; `standard-pinn` scores the record described at the end. Assessment
integrates with `dr dt` on the original 3,549-radius, 289-time grid. The
secondary core metric integrates the same energy densities over
`0 <= r <= 0.5`, including the last partial cell. `expected.json` and
`response_swap/expected.json` retain the saved readouts; the `standard_pinn`
rows also give the residual objectives.

## The paper's PINN baseline

`neural/strong/` is the manuscript's Fujita PINN baseline: the PINN with causal
training in the accuracy comparison and the PINN run table. Each run had four
hours, the elapsed time of the ASYS search, for both tuning and final fits. The
network multiplies the supplied concentrating ansatz by a neural exponential
correction whose output layer starts at zero, so every fit begins from that
ansatz. Fits minimize the normalized equation objective, starting from 4,096
uniform and 1,664 core points (128 at the origin), in float64. The training
uses standard tools for time-dependent PINNs:

- **Network.** A modified MLP with fixed random Fourier features (scale 1). Its
  inputs are either `z=(r/5)^2` and log time, or those plus the similarity
  variable `log(1+r^2/(T_c-t))`.
- **Time ordering.** Either causal weights over 32 time bins, or 8 growing time
  windows during Adam.
- **Adaptive points.** Residual-based adaptive refinement (RAR-D) adds points
  16 times, growing the training set from 5,760 to 8,640.
- **Loss weights.** The uniform and core weights are set from the gradient
  norms of the two terms.
- **Optimizer.** Adam (cosine learning rate `1e-3` to `1e-4`) for two-thirds of
  the fit, then L-BFGS.

Each fit returns its state with the lowest equation loss on fresh validation
points (8,192 uniform and 8,704 core points per run, including 512 at the
origin), which are used only for selection. A 1.5-hour sweep fits eight
configurations: two time orderings, two input sets, and networks of four layers
of 32 or 64 units. Eight new seeds of the configuration with the lowest
validation loss then run for the remaining time. The run returns the fit with
the lowest validation loss. `audit.py` refuses to open the reference bank in
every fitting and selection process.

| Run | Selected configuration | Fitted scalars | Field error (%) | Final-time error (%) | Wall time (h) | CPU hours |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | causal, `z` and time, 4×32 | 6,371 | 4.014 | 20.84 | 3.98 | 31.6 |
| 2 | causal, `z` and time, 4×64 | 25,027 | 5.756 | 23.62 | 3.98 | 31.6 |
| 3 | causal, `z` and time, 4×64 | 25,027 | 6.586 | 24.00 | 3.98 | 31.6 |

The medians are `5.756%` over the trajectory and `23.62%` at the final time.
The errors use the same `dr dt` readout as the formulas. CPU hours sum the eight
concurrent one-thread fits.

```bash
uv run python experiments/fujita/neural/strong/score.py \
  --reference references/fujita/fujita-forward.npz \
  --runs experiments/fujita/neural/strong/states/run1 experiments/fujita/neural/strong/states/run2 \
         experiments/fujita/neural/strong/states/run3 \
  --output /tmp/fujita-strong.json
```

`neural/strong/expected.json` gives the saved readout, including the residual
objectives, and each run's wall and CPU time. Each `states/runN/` holds the
driver's record and the frozen state. The full-CPU completion replay and
recipe-cap audit of the 24 finalists are documented in
[neural/baseline_completion/](neural/baseline_completion/README.md). To repeat
a four-hour run with eight concurrent processes, use a fresh output directory:

```bash
uv run python experiments/fujita/neural/strong/driver.py --run 1 --out /tmp/fujita-strong-run1
```

The settings and seeds are in `neural/strong/config.json`, and the constants
are in `neural/strong/fit.py`.

Methods:

| Tool | Source |
| --- | --- |
| Causal weighting in time | S. Wang, S. Sankaran, P. Perdikaris, "Respecting causality for training physics-informed neural networks", CMAME 421 (2024) 116813 |
| Residual-based adaptive refinement with a residual density (RAR-D) | C. Wu, M. Zhu, Q. Tan, Y. Kartha, L. Lu, "A comprehensive study of non-adaptive and residual-based adaptive sampling for physics-informed neural networks", CMAME 403 (2023) 115671 |
| Modified MLP; adaptive loss weights | S. Wang, Y. Teng, P. Perdikaris, "Understanding and mitigating gradient flow pathologies in physics-informed neural networks", SIAM J. Sci. Comput. 43 (2021) A3055–A3081 |
| Gradient-norm form of the loss weights | S. Wang, S. Sankaran, H. Wang, P. Perdikaris, "An expert's guide to training physics-informed neural networks", arXiv:2308.08468 (2023) |
| Random Fourier features | M. Tancik et al., "Fourier features let networks learn high frequency functions in low dimensional domains", NeurIPS 2020; in PINNs: S. Wang, H. Wang, P. Perdikaris, "On the eigenvector bias of Fourier feature networks", CMAME 384 (2021) 113938 |
| Time marching over growing windows | C. L. Wight, J. Zhao, "Solving Allen-Cahn and Cahn-Hilliard equations using the adaptive physics informed neural networks", Commun. Comput. Phys. 29 (2021); R. Mattey, S. Ghosh, "A novel sequential method to train physics informed neural networks for Allen Cahn and Cahn Hilliard equations", CMAME 390 (2022) 114474 |
| Similarity variable `r^2/(T-t)` | Y. Giga, R. V. Kohn, "Asymptotically self-similar blow-up of semilinear heat equations", Comm. Pure Appl. Math. 38 (1985) 297–319 |
| Adam; L-BFGS | D. P. Kingma, J. Ba, ICLR 2015; D. C. Liu, J. Nocedal, Math. Program. 45 (1989) 503–528 |

The windows option follows Wight and Zhao: one network over a growing time
domain. It does not use Mattey and Ghosh's backward-compatibility term. Using
the time weights inside the RAR-D density is this baseline's own combination of
the two methods.

## The same PINN on a GPU, trained to the end of a fixed step schedule

`neural/strong_gpu/` reruns the `neural/strong/` pipeline above on an NVIDIA
A40, to check whether its `5.756%` was limited by the four-hour CPU allowance
(the final CPU fits reached only about 10k–22k Adam steps). The network,
supplied ansatz, normalized objective, dense and core points, causal weights
or windows, RAR-D, gradient-norm weights, validation selection and readout are
unchanged; `strong/` and its record are untouched. What changes:

- **Step schedule instead of wall time.** Each final fit runs 200k Adam steps
  (the jaxpi step count; cosine learning rate `1e-3` to `1e-4`), then at most
  20k L-BFGS steps, stopping after 50 steps that leave the parameters unchanged.
  The 16 RAR-D refreshes sit at equally spaced Adam steps. Validation every
  1,000 steps.
- **float32 on the GPU** for training (readout float64 on CPU, as before).
- **One shared sweep.** The same eight configurations (two time orderings ×
  two input sets × 4×32 / 4×64), each 50k Adam + at most 2,000 L-BFGS steps,
  selected once on run 1's validation points. It picked causal weights, inputs
  `z` and log time, 4×32 — the configuration CPU run 1 picked.
- **Best of 4 per run** (CPU: best of 8). Each run fits four fresh seeds of the
  selected configuration on the full schedule and returns the one with the
  lowest loss on its own validation points.

All twelve final fits shared one A40 (GPU utilization about 92%, under 0.3 GB
each, about 12 Adam steps/s per fit).

| Run | Selected fit | Fitted scalars | Field error (%) | Final-time error (%) | Core error (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `final-01` | 6,371 | 2.459 | 15.37 | 3.41 |
| 2 | `final-04` | 6,371 | 3.413 | 22.61 | 5.45 |
| 3 | `final-03` | 6,371 | 2.144 | 14.93 | 3.28 |
| **median (range)** | | | **2.459 (2.144–3.413)** | **15.37 (14.93–22.61)** | |

- **Against the CPU record:** the medians fall from `5.756%` to `2.459%` over
  the trajectory and from `23.62%` to `15.37%` at the final time. About ten
  times more Adam steps buy a factor of about 2.3.
- **Against ASYS** (`0.0879%`, final `0.702%`): the GPU PINN is still about 28×
  higher over the trajectory and 22× at the final time.
- **Convergence.** In every selected fit the validation loss reaches a noisy
  plateau near `1e-4` from about 150k Adam steps; the selected states come from
  138k–199k steps. L-BFGS then stops within 50–13,000 steps without lowering
  the validation loss, so no selected state comes from L-BFGS. One fit (run 1,
  `final-02`) hit a non-finite loss during L-BFGS; its best earlier state was
  kept and was not selected.
- **Selection.** The validation residual does not rank fits by field error
  well, as on the CPU: among the twelve final fits the field errors span
  1.85–4.60%, and run 2 returned `3.413%` while one of its other fits had
  `2.217%`. `neural/strong_gpu/fits.json` scores every final fit and sweep cell
  after freezing, for reporting only.

**Cost:** 6.0 A40 GPU hours: sweep 1.1 h, then the three runs together on one
card for 4.9 h (about 2 GPU hours per run including its share of the sweep).
Smoke and pilot runs used about 0.2 h more.

`neural/strong_gpu/expected.json` is the readout; `states/runN/` holds each
run's driver record, configuration and frozen state, and `states/sweep/` the
shared sweep's record. From the repository root:

```bash
uv run python experiments/fujita/neural/strong_gpu/score.py \
  --reference references/fujita/fujita-forward.npz \
  --runs experiments/fujita/neural/strong_gpu/states/run{1,2,3} \
  --output /tmp/fujita-strong-gpu.json
# rerun (one GPU): shared sweep, then the three runs
uv run python experiments/fujita/neural/strong_gpu/driver.py --run 1 --sweep-only --out /tmp/fj-sweep
for k in 1 2 3; do
  uv run python experiments/fujita/neural/strong_gpu/driver.py --run $k --sweep-from /tmp/fj-sweep --out /tmp/fj-run$k &
done; wait
```

## Record: standard end-to-end PINN (not reported in the paper)

`neural/standard/` keeps an earlier end-to-end PINN as a record. The manuscript
does not report it; its Fujita PINN is `neural/strong/` above. Each run had the
same four hours for tuning and final fits. The network multiplies the supplied
concentrating ansatz by a neural exponential correction. The output layer
starts at zero, so every fit begins from that ansatz. Fits minimize the
normalized equation objective on 4,096 uniform and 1,664 core points, including
128 at the origin. These points are fixed across fits. A one-hour sweep fits
eight configurations: four tanh networks (four hidden layers of 32, 64 or 128
units, or six of 64), each with Adam for two-thirds or one-fifth of the fit,
followed by L-BFGS. Eight new initializations of the configuration with the
lowest training loss are then fitted for the remaining time. The run returns
the fit with the lowest training loss among completed steps. The reference
field is never used in fitting or selection.

| Run | Field error (%) | Final-time error (%) | Fitted scalars | Wall time (h) | CPU hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.642 | 177.6 | 3,299 | 3.98 | 31.6 |
| 2 | 7.889 | 142.7 | 3,299 | 3.98 | 31.6 |
| 3 | 8.280 | 157.9 | 3,299 | 3.98 | 29.5 |

The median field error is `8.280%`. All three runs selected four hidden layers
of 32 units. Their training objectives were `3.6–5.1e-6`. On the independent
sample above, the same objective was `1.3–1.5e-4`. CPU hours sum the eight
concurrent one-thread fits. Each `neural/standard/states/runN/` holds the
driver's record (`run.json`) and the frozen state (`selected.pt`). Score them
with `evaluate.py --cases standard-pinn` (above).

To repeat a four-hour run with eight concurrent processes, choose a fresh output
directory:

```bash
uv run python experiments/fujita/neural/standard/driver.py --run 1 --out /tmp/fujita-standard-run1
```

`--run` is 1, 2 or 3 and sets the seeds (`neural/standard/config.json`). The
objective, sampling and optimizer settings are in `neural/standard/fit.py`;
`neural/dense_sampling.py` builds the fixed points.

## Standard PINN on the jaxpi recipe

`neural/standard_pinn/` applies the same open-source recipe as the Allen–Cahn
baseline (`../allen_cahn/README.md`; Wang et al. 2023 as configured in
[jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi)) to this problem.
It uses the components in `baseline/standard_pinn/pinn.py`:
- Fourier embedding: dim 256, scale 1.
- Weight factorization.
- 4 × 256 tanh Mlp.
- Causal residual weights: 32 chunks, tol 1.
- Grad-norm loss weights.
- Adam 1e-3 × 0.9^(step/2000).
- 4,096 fresh residual points per step, 200k steps, float32 on one A40.

The inputs are `r/5` and `t/t_f`. Nothing from `neural/strong/` is used: no
supplied concentrating ansatz, no sweep, no best-of-N, no L-BFGS and no core
points.

There are three forms (`--variant`):
- **`std-plain`**: `u = N(r, t)` with soft initial, origin and outer terms, and
  the plain residual.
- **`std-norm`**: as `std-plain`, with the normalized residual `rho` used by the
  other baselines.
- **`free-norm`**: `u = 5 cos(pi r/10) exp[(t/t_f) N((r/5)^2, t/t_f)]`. It holds
  the initial value, the outer zero and the origin symmetry exactly (hard
  constraints; Lagaris, Likas & Fotiadis, IEEE TNN 9 (1998) 987–1000). The loss
  is `rho^2` only. The factor in front is the problem's initial data, not the
  concentrating ansatz of `neural/strong/`.

Two remedies from the literature were then switched on one at a time:
- **Time-marching** (`--windows M`), as in jaxpi's sota configurations and
  Wight & Zhao (above): M equal windows, one warm-started network each.
- **Residual-based adaptive distribution** (`--sampling rad`; Wu et al. 2023,
  above): every 1,000 steps the residual points are redrawn from 4× uniform
  candidates with density `|res|/mean|res| + 1`.

**Selection** used only the in-run quantity: the normalized residual on 8,192
fixed fresh uniform points. The reference was read afterwards by `readout.py`,
in float64, with the `dr dt` metrics above. The readout also reports per-time
errors and `u(0, t)`.

All attempts are listed below, failed ones included. "Full" is the field error
over the trajectory; "final" is the error at `t_f`.

| Stage | Form | Steps | Full (%) | Final (%) | Note |
| --- | --- | ---: | ---: | ---: | --- |
| Probe | std-plain | 50k | 44.6 | 90.4 | |
| Probe | std-norm | 50k | 25.0 | 77.3 | |
| Probe | free-norm | 50k | 16.1 | 64.4 | |
| Round 1 | free-norm + RAD | 50k | 17.0 | 65.2 | 9.4% at 30k |
| Round 1 | std-norm + RAD | 50k | 23.0 | 75.2 | |
| Round 1 | std-norm, 8 windows | 50k | 38.4 | 88.0 | flat after `0.75 t_f` |
| Round 1 | std-norm, 8 windows + RAD | 50k | 44.9 | 90.0 | |
| Round 1 | free-norm, 8 windows | 50k | — | — | diverged (overflow) from 5k |
| Round 1 | free-norm, 8 windows + RAD | 50k | — | — | stopped in window 1 (sampling on overflowed residuals); not re-run after the guard, since the windowed free form diverges anyway |
| Round 2 | free-norm + RAD | 200k | 6.85 | 39.2 | selected by the in-run residual |
| Round 2 | std-norm + RAD | 200k | 19.95 | 71.1 | standard-form row |

The selected configuration (free-norm + RAD, 200k), with its standard-form
counterpart, was then re-run at seeds 1 and 2:

| Form | Seed | Full (%) | Final (%) | Core (%) | `u(0, t_f)` (reference 159.8) | In-run residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| free-norm + RAD | 0 | 6.85 | 39.2 | 10.9 | 73.9 | 6.4e-6 |
| free-norm + RAD | 1 | 13.12 | 58.0 | 20.9 | 43.6 | 2.3e-5 |
| free-norm + RAD | 2 | 12.62 | 57.8 | 20.2 | 43.1 | 1.4e-5 |
| std-norm + RAD | 0 | 19.95 | 71.1 | 31.9 | 25.3 | 8.1e-5 |
| std-norm + RAD | 1 | 19.14 | 69.8 | 30.6 | 26.9 | 9.3e-5 |
| std-norm + RAD | 2 | 20.26 | 71.5 | 32.4 | 25.1 | 1.1e-4 |

- **free-norm + RAD:** the median field error is `12.62%` (range
  `6.85–13.12%`), and the median final-time error is `57.8%`.
- **std-norm + RAD:** the median field error is `19.95%` (range
  `19.14–20.26%`), and the median final-time error is `71.1%`.
- **Comparison:** both are worse than the paper's `neural/strong/` baseline
  (`5.756%` / `23.62%`), which starts from the supplied concentrating ansatz.

Where it fails: the error is in the last tenth of the time interval. These are
the per-time errors of the selected seed-0 state (percent, with `u(0, t)` and
its reference):

| `t/t_f` | 0.25 | 0.5 | 0.75 | 0.9 | 0.95 | 0.98 | 0.99 | 0.995 | 0.999 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Error (%) | 0.0 | 0.1 | 0.3 | 1.0 | 2.1 | 4.7 | 8.2 | 13.2 | 27.3 | 39.2 |
| `u(0, t)` | 5.8 | 7.1 | 9.9 | 15.6 | 21.7 | 32.0 | 41.9 | 52.4 | 68.6 | 73.9 |
| Reference | 5.8 | 7.1 | 9.9 | 15.9 | 22.4 | 34.3 | 47.6 | 64.6 | 112.4 | 159.8 |

The reference peak grows tenfold after `0.9 t_f`, mostly in the last 1% of the
time, while the core narrows to about 0.01 in `r`. There are three reasons the
standard recipe does not follow it:
- Uniform-in-time sampling puts about 1% of the residual points where the
  growth happens. RAD moves points toward large residuals, but not enough to
  resolve the last 0.1%.
- The scale-invariant normalized residual stays small for a peak of the wrong
  height, so a residual that has converged is not an accuracy signal there.
  The independent objective of the readout ranks the two forms the other way
  round.
- Equal time-marching windows put the whole blow-up inside the last window,
  where the soft-constrained form carries the field forward flat.

Within the recipe plus these remedies, a standard PINN does not reach the
final-time peak. That limitation is reported here, and no further tuning was
done.

**Cost:** about 5 A40 GPU hours for the smoke, the probe and rounds 1–3.
- Up to eight fits share one card: about 82 steps/s in aggregate.
- Each 200k-step fit takes about 1 h when packed four to a card.
- float64 is about 3× slower, so fits use float32 and only the readout uses
  float64.

**Files:** `neural/standard_pinn/states/` holds each 200k run's final state
with its record (`result.json`, `history.jsonl`). `readout/` holds the probe and
round 1–3 readouts.

```bash
uv run python experiments/fujita/neural/standard_pinn/train.py \
  --variant free-norm --sampling rad --steps 200000 --seed 0 --out /tmp/fj-free-rad
uv run python experiments/fujita/neural/standard_pinn/readout.py \
  --reference references/fujita/fujita-forward.npz --runs /tmp/fj-free-rad --output /tmp/fj-free-rad.json
# the stored final states
uv run python experiments/fujita/neural/standard_pinn/readout.py \
  --reference references/fujita/fujita-forward.npz \
  --runs experiments/fujita/neural/standard_pinn/states/*-rad-seed* --output /tmp/fj-stored.json
```
