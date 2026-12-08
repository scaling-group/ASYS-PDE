# Real-line gCLM profile and tail

The returned cohort comprises five ASYS constructions and four equation-selected
SIGS/FEX controls at `a=0.25`. The selected H3 construction combines polynomial, fractional-power and rational
shape directions in a compactified coordinate. Its 14 shape coefficients and
fitted exponent describe the normalized profile at `a = 0.25`.

`selected/` contains the original model, configuration, frozen normalization and
state used for the manuscript's H3 profile. Its relative error on 257 logarithmic
radii from `0.001` to `1000` is approximately `2.47e-8%` against the fine integral
reference. Normalization is restored from the saved state; it is not refitted
when assessing the profile.

`cohort/` contains the other four original ASYS models and states, plus the two
selected SIGS and two selected FEX outcomes supplied with the fractional
coordinate. H3 reuses `selected/`. The manifest identifies the selected revision
or terminal for each outcome. Their original coefficients and normalization
are restored directly; evaluating a profile does not recompute its gauge.
The original mathematical source is preserved, and shared reconstruction and
assessment helpers are reused from the release.

`matched_coordinates/` contains the separate four-way comparison: polynomial
and ASYS shape families, each fitted in identity or Gram-conditioned coordinates.
All four hold the exponent at `0.6845136212067134`, start with zero shape
coefficients and complete 20,000 Adam updates. The ASYS Gram result has profile
error `2.23e-8%`; it is a separate fit from H3. `expected.json` records the profile
and analytic two-term tail-balance results for all four arms.

The four original fixed-point banks used for the manuscript are included under
[`assessment_reference/`](assessment_reference/). These are the exact
`profile.npz` files identified by the digests in
[`cohort/manifest.json`](cohort/manifest.json). They are assessment inputs for
the frozen states below, kept outside the search workspaces. Running
`scripts/prepare_references.sh gclm` regenerates the banks from scratch. In a
regeneration check, the new fine bank matched the included one to a relative
L2 difference of about 1.7e-16, with the fitted exponent differing by about
2e-15, but not bit for bit. The LM scorer checks the fine bank's SHA-256, so use
the included banks to reproduce the archived measurements.

From the repository root:

```bash
uv run --extra baseline python experiments/gclm/evaluate.py --reference-root experiments/gclm/assessment_reference --output /tmp/gclm-h3.json
uv run python experiments/gclm/evaluate.py --cohort --reference-root experiments/gclm/assessment_reference --output /tmp/gclm-cohort.json
uv run --extra baseline python experiments/gclm/evaluate.py --matched --reference-root experiments/gclm/assessment_reference --output /tmp/gclm-matched.json
```

The cohort command reports all nine profiles against the coarse, medium, fine
and extended-domain banks, and aggregates equal-weight search-outcome medians.
The primary error is the unweighted relative L2 error on 257 logarithmic radii
from `0.001` to `1000`; physical-radius weighted L2, peak-normalized maximum
error and absolute exponent error are also reported. Profile errors in the
command output are percentages. The original `cohort/expected.json` retains
fraction-valued errors and sampled profiles for independent comparison.

| Method | Outcomes | Fine-bank median profile error (%) |
| --- | ---: | ---: |
| ASYS | 5 | `3.8960768e-5` |
| SIGS | 2 | `0.011917036` |
| FEX | 2 | `0.008509830` |

These are the manuscript's `3.90e-5%`, `0.0119%` and `0.00851%` medians.
Add `--public` to the cohort command to rerun the fixed equation assessor as
well. This evaluates the frozen fields and can take longer; it does not
reselect candidates. `cohort/source.json` records the original artifact hashes,
and the manifest records reference-bank hashes and reused sources.

The H3 and matched tail calculations use the same 80-digit endpoint algebra
through `mpmath` (included in the `baseline` extra). The H3 command returns
`C=1.7537812473`, `D=1.2678023973` and signed balance error `0.0024930385%`,
reproducing the manuscript's approximately `0.0025%` rate agreement.
`selected/expected.json` binds the original published tail coefficients to
this check. The readout also gives `lambda_D`, the amplitude of the limiting
physical-time derivative, and the PDE coefficient `K` in `D=C^2 K`.
The calculation does not estimate tail coefficients by subtracting nearly equal far-field
values. The reference banks are used only after the candidate states are fixed.

To refit any returned ASYS family from its original initialization, choose
`H1` through `H5` and a fresh output directory:

```bash
uv run python experiments/gclm/refit.py --history H3 --output /tmp/gclm-h3-refit
```

This uses the shared support-aware fitter, the original 20,000-update terminal
schedule with its 1,200-second cap, and the recorded initialization seed.
The emitted state includes newly frozen normalization; the released state is
unchanged. New stochastic searches use
`configs/eve/application/asys-gclm-profile`. The SIGS/FEX search commands and
fitting policies are in [baseline/gclm](../../baseline/gclm/README.md); their
`tail_capable` cohort corresponds to the four returned controls here.

To refit a matched arm, choose a fresh output directory:

```bash
ASYS_SEED=2 MATCHED_ARM=asys_gram uv run python experiments/gclm/matched_coordinates/source/asys_eval.py --log /tmp/gclm-refit
```

The other arm names are `poly_identity`, `poly_gram` and `asys_identity`.
The source includes the support-aware fitting objective and fixed assessment
settings. The fit retains the last completed update, checks its support and
freezes its normalization. These numerical controls do not launch agent searches.

## Tail coefficients of Runs 1–5

The manuscript's Runs 1–5 are H1–H5. `cohort_tail.py` reads `C`, `D` and the
tail balance of their saved states from the formulas themselves. For each
source it identifies the constant `b` and the `r^(-alpha)` coefficient `ell`
of the log correction at infinity. These are fixed by the saved coefficients
(H3 uses the 80-digit endpoint algebra above). The amplitudes then follow
from `C = e^b A^(-alpha-1)` and `D = e^b ell A^(-2 alpha-1)`, in 80-digit
arithmetic. Nothing is refitted, and no far-field values are subtracted.

```bash
uv run --extra baseline python experiments/gclm/cohort_tail.py --output /tmp/gclm-tail.json
```

| Run | `beta` | `C` | `D` | `rho-1` | `D/C^2-K` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.684514 | 1.75379 | 1.25399 | -1.09e-2 | -0.00449 |
| 2 | 0.684514 | 1.75378 | 1.27627 | +6.70e-3 | +0.00276 |
| 3 | 0.684514 | 1.75378 | 1.26780 | +2.49e-5 | +1.03e-5 |
| 4 | 0.684514 | 1.75377 | 1.28716 | +1.53e-2 | +0.00631 |
| 5 | 0.684514 | 1.75379 | 1.13289 | -1.06e-1 | -0.0439 |

Here `rho = D/(C^2 K)`. `cohort/tail_expected.json` gives the full values.

## End-to-end PINN baseline

`neural/` holds the three end-to-end PINN runs. Each run had nine hours, the
time limit of one ASYS search, for both tuning and final fits. The network
multiplies the supplied starting envelope with a zero-initialized output, so
training starts from the ASYS starting ansatz. Its input is `1/(1+x^2)` or
`log(1+x^2)`; the fractional coordinate is withheld. Fitting reuses the
objective, quadrature and normalization of the SIGS and FEX adaptations. It
uses 193 collocation sites and 256 quadrature nodes. Fits are compared by the
doubled-resolution validation loss.

A two-hour sweep fits twelve configurations: two inputs, three tanh networks
(16×2, 32×3 and 64×4) and two optimizer schedules. One schedule is Adam then
L-BFGS. The other is Adam, L-BFGS, then Levenberg–Marquardt on the exact
residual Jacobian. The three best sweep fits are continued twice. One
continuation keeps a single network. The other adds a second, Fourier-feature
network trained on the remaining residual. The fit with the lowest validation
loss is returned. The driver, model, fitter and exact far-field expansion are
in [baseline/gclm/pinn](../../baseline/gclm/pinn/). Reference banks are read
only by the readout.

| Run | Returned fit | Fitted scalars | Profile error (%) | Wall time (h) | CPU hours |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | `log(1+x^2)`, 16×2, second network | 1,139 | `1.519e-8` | 5.85 | 30.2 |
| 2 | `log(1+x^2)`, 64×4 | 12,674 | `1.510e-8` | 7.47 | 30.1 |
| 3 | `log(1+x^2)`, 32×3, second network | 6,435 | `1.601e-8` | 8.72 | 38.7 |

The median profile error is `1.519e-8%` (fine bank). A run ends once every fit
has finished or stalled. CPU hours sum its twelve concurrent one-thread fits.
`tail.py` extracts the leading tail amplitude `C` analytically from each
saturated network's weights. Because these fitted networks use `1/(1+x^2)` or
`log(1+x^2)` inputs without the fractional coordinate `v`, they do not embed an
explicit `y^(-2 alpha)` term from which the secondary approach-rate coefficient
`D` can be read directly from the weights.

```bash
uv run python experiments/gclm/neural/score.py \
  --runs experiments/gclm/neural/states/run1 experiments/gclm/neural/states/run2 experiments/gclm/neural/states/run3 \
  --references experiments/gclm/assessment_reference --output /tmp/gclm-pinn.json
```

The output and `neural/expected.json` report errors as fractions. Each
`states/runN/` holds the driver's record (`run.json`) and the returned fit's
frozen state (`selected/`). To repeat a nine-hour run with twelve concurrent
processes, choose a fresh output directory:

```bash
uv run python baseline/gclm/pinn/run_e2e.py --run 1 --out /tmp/gclm-pinn-run1
```

`--run N` sets the seed base `2026111300 + 100 N`. Runs 1, 2 and 3 used
`--run 1`, `--run 2` and `--run 4` (seed bases 2026111400, 2026111500 and
2026111700).

## Supplementary: the jaxpi recipe on gCLM (consistency check)

The paper's gCLM PINN baseline is the end-to-end PINN above. It follows the
standard recipe for this kind of similarity-profile problem (float64,
second-order optimizers including Levenberg–Marquardt, multi-stage networks;
Wang, Lai, Gómez-Serrano & Buckmaster 2025) and is unchanged.

`neural/standard_pinn/` is a supplementary row only. It runs the same jaxpi
recipe used for the Allen–Cahn, Fujita and appendix baselines (Wang et al.
2023, as configured in [jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi);
components in `baseline/standard_pinn/pinn.py`), so that one recipe is seen on
all problems. It is not this problem's standard method: it has no sweep, no
L-BFGS or Levenberg–Marquardt stage, no second network, and a float32 network.

- Network: random Fourier embedding (dim 256, scale 1), random weight
  factorization, 4 × 256 tanh Mlp of `log(1+x^2)/14`, standard output
  initialization; float32 network, float64 quadrature.
- As the end-to-end PINN above, the network multiplies the problem's supplied
  power-law envelope, `h(x) = x exp(-(1+1/beta)/2 log(1+x^2) + N)`, with
  `beta = exp(theta)` trained jointly. This supplied prior is reported as
  such: a plain network cannot carry the algebraic tail the nonlocal integrals
  need.
- Loss: mean relative residual (the shared operators of
  `baseline/gclm/kernel/operators.py`, 256 Gauss–Legendre nodes) plus the
  gauge term `f(0)^2 + (f'(0)-1)^2 + (g(0)-1)^2`, balanced by grad-norm weights
  every 1,000 steps (momentum 0.9). There is no time axis, so no causal
  weights.
- 256 fresh points per step, uniform in `log x` over `[-9, 9]`; Adam `1e-3` ×
  `0.9^(step/2000)`; 200k steps.

The recipe was fixed in advance and run at seeds 0, 1 and 2. The in-run
selection quantities are the relative residual on 2,048 fixed fresh points
with 512 nodes and the gauge defect. The reference banks were read only after
training (`neural/standard_pinn/readout.py`, the canonical export of the
protected frozen profile, the errors of `baseline/gclm/readout.py`).

| Seed | `beta` | Profile error (%) | Physical-radius error (%) | `|beta - beta_ref|` | Fresh-point residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6845171 | `2.36e-3` | `3.04e-3` | `3.5e-6` | `2.2e-11` |
| 1 | 0.6845139 | `2.48e-4` | `3.14e-4` | `2.8e-7` | `1.9e-11` |
| 2 | 0.6845173 | `2.58e-3` | `3.35e-3` | `3.7e-6` | `1.1e-10` |

The median profile error is `0.00236%` (range `0.00025–0.00258%`), the same on
all four banks; each fit has 264,579 parameters. This row measures the
float32, Adam-only recipe, not what a PINN reaches on gCLM: the end-to-end
PINN above reaches `1.519e-8%` with float64 and second-order optimizers.

Why the seeds differ tenfold: all three reach the same residual floor
(fresh-point relative residual `2e-11`–`1e-10`, the float32 level), where the
residual no longer distinguishes exponents within a few `1e-6`. By then the
learning rate has decayed to `2e-7` (step 160k) and `beta` stops moving; its
offset at that point (`4.1e-6`, `4.1e-7`, `3.7e-6` for seeds 0–2) is what each
seed keeps, and the profile error follows it (7–9 times `|beta - beta_ref|` in
all three). The spread is therefore the precision floor of the recipe, not a
difference in training quality, which the in-run residual cannot see.

Cost: three fits packed on one A40 for 4.8 h (card 100% busy), plus a
4-minute smoke: about 5 GPU hours. `neural/standard_pinn/states/seedN/` holds
each frozen state with its record; `neural/standard_pinn/expected.json` holds
the readout.

```bash
uv run python experiments/gclm/neural/standard_pinn/train.py --steps 200000 --seed 0 --out /tmp/gclm-jaxpi-seed0
uv run python experiments/gclm/neural/standard_pinn/readout.py --references experiments/gclm/assessment_reference \
  --runs experiments/gclm/neural/standard_pinn/states/seed0 experiments/gclm/neural/standard_pinn/states/seed1 \
         experiments/gclm/neural/standard_pinn/states/seed2 --output /tmp/gclm-jaxpi.json
```

## Levenberg–Marquardt refits

`lm_refit/` refits twelve saved programs with Levenberg–Marquardt. These are
H1–H5, the four matched-coordinate arms (with `beta` fixed) and the three
[single-session](../single_session/) programs. Each refit starts from the
program's original initialization and runs inside its own evaluator. It keeps
the objective, collocation, quadrature, normalization and readout of the Adam
fit. Only the optimizer changes. `lm_fit.py` replaces the Adam stage with
Levenberg–Marquardt on the exact residual Jacobian
([`jacobian.py`](../../baseline/gclm/pinn/jacobian.py)). A refit stops after
three iterations without an accepted step, within a 1,200-second limit. All
twelve stopped by that rule, after 11–96 seconds. In H2, the two pole
parameters reached their bounds early in the refit. Their Jacobian columns are
exactly zero at the refitted state.

| Program | Adam error (%) | LM error (%) | Adam tail balance (%) | LM tail balance (%) |
| --- | ---: | ---: | ---: | ---: |
| Run 1 (H1) | `1.53e-4` | `1.95e-5` | -1.09 | — |
| Run 2 (H2) | `1.51e-6` | `7.36e-6` | +0.67 | — |
| Run 3 (H3) | `2.47e-8` | `2.10e-8` | +0.0025 | +0.0025 |
| Run 4 (H4) | `3.90e-5` | `2.19e-5` | +1.53 | — |
| Run 5 (H5) | `5.35e-5` | `6.45e-5` | -10.6 | — |
| Polynomial, identity | `7.18e-4` | `2.64e-4` | -11.75 | -11.80 |
| Polynomial, Gram | `2.35e-1` | `2.64e-4` | -14.98 | -11.80 |
| ASYS, identity | `4.81e-4` | `2.14e-8` | +1.49 | +0.0025 |
| ASYS, Gram | `2.23e-8` | `2.14e-8` | +0.0025 | +0.0025 |
| Single session 1 | `7.70e-4` | `7.71e-4` | — | — |
| Single session 2 | `7.83e-4` | `7.71e-4` | — | — |
| Single session 3 | `1.89e-3` | `1.58e-4` | — | — |

Errors use the fine bank and the readout above. The tail balance is
`100[D/(C^2 K)-1]`. The scorer computes it for H3 and the matched arms. The
Adam values of Runs 1, 2, 4 and 5 come from `cohort_tail.py`.
`lm_refit/expected.json` gives every value. Rescore both states of each
program with:

```bash
for p in H1 H2 H3 H4 H5 poly_identity poly_gram asys_identity asys_gram \
         single_session_1 single_session_2 single_session_3; do
  uv run --extra baseline python experiments/gclm/lm_refit/score.py --program $p \
    --lm-run experiments/gclm/lm_refit/states/$p --references experiments/gclm/assessment_reference \
    --output /tmp/gclm-lm/$p.json
done
```

The scorer also reports the residual Jacobian's condition number at each
refitted state. To refit a program into a fresh directory:

```bash
uv run --extra baseline python experiments/gclm/lm_refit/run_program.py --program H3 --out /tmp/gclm-lm-H3
```

## Literature use and agent-driven comparison

- [LITERATURE_USE.md](LITERATURE_USE.md) summarizes the evidence for the
  manuscript's section on literature use in the five gCLM searches.
- [ablation/](ablation/README.md) documents the offline agent-driven comparison
  between ASYS and SIGS/FEX under the same EvE loop.
- [baseline/gclm/completion_audit/](../../baseline/gclm/completion_audit/README.md)
  documents the FEX terminal-completion and budget-sensitivity audit for the
  agent-driven comparison.
