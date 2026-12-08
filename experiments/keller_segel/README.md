# Reshaping a concentrating Keller–Segel density

The five saved fields share the Gaussian initial density
`u(r,0)=9.5 exp(-r²)` and radial mass `4.75`. The Gaussian mixture supplies the
fitted starting point for two separate revisions: reweighting its fitting
residual, or adding squared fourth-degree Laguerre factors to reshape its
components. The shape revision preserves nonnegativity, analytic enclosed mass
and the prescribed second-moment law.

`selected/gaussian/`, `selected/reweighted/` and `selected/laguerre4/` contain
their original model, fitting definitions, configuration and frozen state.
Configurations retain inherited coefficient values where the continuation used
them. The reported relative density errors are approximately `0.041%`,
`0.0063%` and `0.0058%`, respectively, in the norm weighted by `r dr dt`.
The illustrated fourth-degree field was selected by its density error in the
subsequent reference assessment. The equation-based search score ranked the
higher-degree `L4/L8` variant in `selected/laguerre48/` first; its subsequent
density error was `0.00913%`.

`selected/gaussian_continued/` contains the unchanged-family control: it starts
from the fitted Gaussian coefficients and gives the same objective another
300 seconds. The completed fit took 296 steps and 1,761 closures, moved no
coefficient by more than `7.90e-16`, and retained the `0.04095%` density error.
Its constructor differs from the Gaussian source only in the active coefficient
initializer. This control separates additional fitting from the changes in
residual weighting and radial shape. `expected.json` records all five outcomes;
the two added controls include the original field-and-derivative probes.

From the repository root, assess a cumulative-mass reference:

```bash
uv run python experiments/keller_segel/reference.py --output references/ks-192k.npz
uv run python experiments/keller_segel/evaluate.py --reference references/ks-192k.npz --output /tmp/ks.json
```

Reference generation is a large BDF solve: 192,000 radial cells and 77 times on
`[0, 0.86652]`. Use `--cells 96000` and a different output file for the recorded
spatial sensitivity comparison. Density is reconstructed from the native mass
derivative before selecting the common 48,001-node readout grid. This finite
reference comparison does not certify blow-up or a continuum error bound.

`--physics` evaluates the continuous residual on the original 36-time,
1,280-cell monitor, independently of reference data. It can be used alone.
`diagnostics.py` also provides the original independent mass, moment and flux
quadrature for inspecting the saved fields.

The search config `keller-segel-radial-2d` remains a fresh starting point. Its
zero coefficients describe an evolving core–halo field with distinct component
rates, Gaussian initial data and compatible time jets. The fitted continuation
states above belong to the manuscript example, not to every new search.

## Standard PINN on the jaxpi recipe (appendix comparison)

`neural/standard_pinn/` applies the same open-source recipe as the Allen–Cahn
and Fujita baselines (Wang et al. 2023, as configured in
[jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi); components in
`baseline/standard_pinn/pinn.py`):
- Fourier embedding (dim 256), weight factorization, 4 × 256 tanh Mlp.
- Causal residual weights (32 chunks, tol 1) and grad-norm loss weights.
- Adam 1e-3 × 0.9^(step/2000), 4,096 fresh points per step, 200k steps,
  float32 on one A40.

The reference is the 96,000-cell mass bank (`reference.py --cells 96000`),
whereas the explicit ASYS fields above are assessed against the 192,000-cell
bank (`reference.py`). The reference is read only after training, with the
`r dr dt` density metric above (`neural/standard_pinn/readout.py`). All runs
used seed 0; the reported `uc-even` form also ran seeds 1 and 2.

**Formulation.** The baseline fits the unknowns of the parabolic–elliptic
system directly, the default PINN setup (Raissi, Perdikaris & Karniadakis
2019, J. Comput. Phys. 378):

    u_t = Lap u - div(u grad c),  -Lap c = u,  Lap f = f_rr + f_r/r,

The network outputs `(u, c)` of `((r/30)^2, t/T)`. The input is even in `r`, so
the origin symmetry `u_r = c_r = 0` holds exactly (a hard constraint; Lagaris,
Likas & Fotiadis 1998). The loss terms are:
- the residuals `R_u = u_t - Lap u + u_r c_r + u Lap c` and `R_c = Lap c + u`;
- `u(r, 0) = 9.5 exp(-r²)`;
- `u = c = 0` at `r = 30` (the Dirichlet potential, whose gradient is the
  problem's `c_r = -m/r`).

| Run (`--form`) | Space-time density error | Error at `t = 0.11` | Error at `t = 0.41` | Final-time error | In-run residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uc-even` (reported) | 73.9% | 6.9% | 39.4% | 92.1% | 0.036 |
| `uc`, origin term as a loss | 85.9% | 24.8% | 64.4% | 98.1% | 4.3 |

Seeds of the reported form (same configuration, seed only changed):

| `uc-even` seed | Space-time density error | Error at `t = 0.11` | Error at `t = 0.41` | Final-time error | In-run residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 73.9% | 6.9% | 39.4% | 92.1% | 0.036 |
| 1 | 74.5% | 7.3% | 41.0% | 92.4% | 0.043 |
| 2 | 75.4% | 7.6% | 43.1% | 92.8% | 0.047 |
| median (range) | **74.5% (73.9–75.4%)** | 7.3% | 41.0% | **92.4% (92.1–92.8%)** | |

The spread over seeds is under two percentage points: the failure does not
depend on the initialization. Each network has 264,964 parameters.

`uc-even` is the reported result. It matches the initial density, is within
2% up to `t = 0.03`, and then falls steadily behind. The reference origin
density grows about sixtyfold over the interval as the core narrows, while the
PINN's origin value levels off near 22 from `t ≈ 0.4`. At the final time it is
96% low. With the standard recipe and the standard formulation, a PINN does
not follow the concentration. For comparison, the ASYS fields give `0.041%`,
`0.0063%` and `0.0058%`.

The `uc` run keeps the origin symmetry as a soft loss term. That term is met
to round-off within about 3k steps. Its grad-norm weight (the mean gradient
norm over its own) then grows without bound, reaching 2e7 at 3k steps and
9e20 at 50k. The network saturates, and the origin density stays at the
initial value. This is a pathology of the weighting, which the even input
removes. The run is kept as a record.

**Earlier attempts: the cumulative-mass formulation.** The first runs used
the radial cumulative mass `m = integral_0^r u s ds` (Jäger & Luckhaus, Trans.
AMS 329 (1992)). That is the formulation the reference solver and
`problem.py` use, and the equation is local in it:

    m_t = m_rr - m_r/r + m m_r/r,  m(r,0) = 4.75 (1 - exp(-r²)),  m(0,t) = 0,  m(30,t) = 4.75

| Run | Change | Space-time density error | Error at `t = 0` |
| --- | --- | ---: | ---: |
| uniform | none (Fourier scale 1) | 75.8% | 26.8% |
| rad | + RAD (Wu et al. 2023) | 106.2% | 3.0% |
| fs5 | Fourier scale 5 (Wang, Wang & Perdikaris 2021) | 99.5% | 106.6% |
| fs10 | Fourier scale 10 | 98.7% | 8.3% |

Limitation of this formulation: the density `u = m_r/r`, with
`u(0) = m_rr(0)`, takes two derivatives of the fitted `m`, which rises from 0
to 4.75 within `r ≲ 2` on a domain of length 30. Small errors in `m` near the
origin therefore become order-one errors in the density, even at `t = 0`. The
large errors in this table reflect that choice of formulation, not the
network's fit of the equation, so they are not the reported result.

**Cost:** about 5.5 A40 GPU hours for all eight runs.
- Two jobs of two packed fits, at 0.93 h each.
- `uc` alone: 1.8 h.
- `uc-even` alone: 0.7 h.
- `uc-even` seeds 1 and 2, packed on one card: 1.47 h.

`neural/standard_pinn/states/` holds each run's final state and record
(`uc-even-s1`, `uc-even-s2` for the extra seeds);
`neural/standard_pinn/readout/` holds the readouts (`uc-even-seeds12.json`
for seeds 1 and 2).

```bash
uv run python experiments/keller_segel/neural/standard_pinn/train.py --form uc-even --steps 200000 --out /tmp/ks-pinn
uv run python experiments/keller_segel/neural/standard_pinn/readout.py \
  --reference references/ks-96k.npz --runs /tmp/ks-pinn --output /tmp/ks-pinn.json
```
