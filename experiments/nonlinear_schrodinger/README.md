# Periodic NLS and width transfer

The manuscript assesses three prescribed fields: the line core with periodic
boundary radiation (`C+B`), its first nonlinear-defect response (`C+B+P`), and
the next response (`C+B+P+E`). They solve the same representation problem for
the periodic extension of `2 sech(x)` on boxes of half-width `L`.

`model.py` and `config.json` reconstruct those fields with predictor orders
`0`, `1` and `2`. All eight learned deviations remain zero. The constructor
builds the finite analytic quadrature and Gram-conditioned response basis; no
fitted checkpoint or numerical PDE trajectory is needed to construct them.
The supplied helpers preserve the original core, weak periodic compatibility
and response definitions.

From the repository root:

```bash
scripts/prepare_references.sh nls
uv run python experiments/nonlinear_schrodinger/evaluate.py --reference-root references/nls --output /tmp/nls.json
```

The readout uses 1,024 periodic spatial points and 161 stored times on
`[0, pi/2]`, with uniform spatial means and trapezoidal time weights. It reports
full-field error, error relative to the reference's correction to the line
breather, and mass drift. No phase alignment is applied. `expected.json` contains
the saved comparisons and spatial/time reference refinements; its errors are
fractions. Widths `4, 5, 6` were used in construction, and `3.5, 4.5, 7` test
transfer. The pooled result sums error and reference energies over the requested
widths before taking their ratio's square root, with no extra box-length weight.
Across all six widths, the full-field error is approximately `0.530%` for
`C+B` and `0.0250%` for `C+B+P+E`. Use `--widths` and `--orders`
to assess a subset; the output identifies the widths included in each pooled row.

The refined mass comparison uses 4,096 spatial points for `L <= 4.5` and
2,048 for wider boxes, at 321 uniform times. It needs no reference bank:

```bash
uv run python experiments/nonlinear_schrodinger/mass.py --output /tmp/nls-mass.json
```

For temporal sensitivity in the narrowest boxes, add
`--widths 3.5 4 --time-counts 321 641 1281`. At `L=3.5`, the saved predictor and
defect-corrected mass drifts are approximately `2.52` and `0.0777` parts per million.

## Standard PINN on the jaxpi recipe (appendix comparison)

`neural/standard_pinn/` applies the same open-source recipe as the Allen–Cahn,
Fujita and Keller–Segel baselines (Wang et al. 2023, as configured in
[jaxpi](https://github.com/PredictiveIntelligenceLab/jaxpi); components in
`baseline/standard_pinn/pinn.py`) to the setting of Raissi, Perdikaris &
Karniadakis (2019, J. Comput. Phys. 378), whose PINN example is `L = 5`:
- The network outputs `(u, v)`, the real and imaginary parts of `h`, from
  `(x/L, t/T)`. A periodic embedding of `x` (period `2L`) makes periodicity
  exact.
- Fourier embedding (dim 256, scale 1), weight factorization, 4 × 256 tanh
  Mlp (265,092 parameters).
- Loss: the initial condition `2 sech(x)` on 512 fixed points plus the causally
  weighted residual (32 chunks, tol 1) of both parts; grad-norm loss weights.
- Adam 1e-3 × 0.9^(step/2000), 4,096 fresh points per step, 200k steps,
  float32 on one A40, seed 0.

A PINN solves one box at a time, so there is one network per width, each
trained on that width. ASYS builds one constructor and reads it at all six
widths, three of which (`3.5, 4.5, 7`) were not used in construction. The
PINN therefore has no transfer test; every PINN row is an in-sample fit.

The readout (`neural/standard_pinn/readout.py`) uses the reference banks and
the shared metrics above (1,024 points × 161 times, float64), after training
only.

| `L` | PINN full field (%) | PINN correction-relative (%) | PINN mass drift | `C+B` full field (%) | `C+B+P+E` full field (%) | `C+B+P+E` mass drift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.5 | 0.251 | 8.1 | 1.25e-4 | 0.994 | 0.0404 | 6.3e-8 |
| 4 | 0.152 | 8.1 | 9.9e-5 | 0.492 | 0.0284 | 1.5e-7 |
| 4.5 | 0.105 | 9.3 | 1.00e-4 | 0.220 | 0.0194 | 1.7e-7 |
| 5 | 0.076 | 11.1 | 8.6e-5 | 0.113 | 0.0129 | 2.0e-7 |
| 6 | 0.045 | 18.0 | 1.10e-4 | 0.028 | 0.0057 | 1.8e-7 |
| 7 | 0.030 | 31.9 | 9.5e-5 | 0.007 | 0.0024 | 9.9e-8 |
| pooled | **0.148** | **8.3** | | 0.530 | 0.0250 | |

Mass drift is relative (a fraction), from the same 1,024-point readout. Over
all six widths the PINN's full-field error is `0.148%`: below the line core
with boundary radiation (`C+B`, `0.530%`), about six times above the
defect-corrected field (`C+B+P+E`, `0.0250%`). Its correction-relative error
is `8.3%` against `1.40%`. Its mass drift is about `1e-4` at every width,
three orders of magnitude above the corrected fields. At `L = 6, 7` the PINN
is also above `C+B`: its error is a nearly width-independent fraction of the
field, while the reference's correction to the line breather shrinks as the
box widens.

The `L = 3.5, 4` networks are from a second job. In the first, both went NaN
near 110k steps: `|res|` was computed as `sqrt(res_u^2 + res_v^2)`, whose
gradient is NaN at an exactly zero residual. It is now `torch.linalg.norm`,
the same value with a zero gradient there; the other four widths are
unaffected by the change.

**Seeds 1 and 2.** Every width was trained again with seeds 1 and 2, same
configuration (all twelve networks with the `torch.linalg.norm` form; none
went NaN). Field error (%) per width and the pooled error per seed:

| `L` | seed 0 | seed 1 | seed 2 | median | correction-relative median (%) | mass drift median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3.5 | 0.251 | 0.244 | 0.239 | 0.244 | 7.9 | 1.2e-4 |
| 4 | 0.152 | 0.152 | 0.156 | 0.152 | 8.1 | 8.9e-5 |
| 4.5 | 0.105 | 0.112 | 0.104 | 0.105 | 9.3 | 1.0e-4 |
| 5 | 0.076 | 0.077 | 0.079 | 0.077 | 11.3 | 1.1e-4 |
| 6 | 0.045 | 0.043 | 0.043 | 0.043 | 17.1 | 9.5e-5 |
| 7 | 0.030 | 0.035 | 0.048 | 0.035 | 37.7 | 9.5e-5 |
| pooled | 0.148 | 0.147 | 0.145 | **0.147 (0.145–0.148)** | **8.2 (8.2–8.3)** | |

The pooled error moves by less than 0.004 percentage points across seeds, so
the comparison above (below `C+B`, about six times above `C+B+P+E`, mass drift
about `1e-4`) does not depend on the seed. Only `L = 7`, where the error is
smallest, varies visibly (0.030–0.048%).

`neural/standard_pinn/expected.json` is the readout output (errors as
fractions) for seed 0 and `expected-seeds12.json` for seeds 1 and 2.
`states/L<width>/` (seed 0) and `states/L<width>-s1`, `-s2` hold each frozen
state, its training record and its history. From the repository root:

```bash
scripts/prepare_references.sh nls
uv run python experiments/nonlinear_schrodinger/neural/standard_pinn/readout.py --reference-root references/nls \
  --runs experiments/nonlinear_schrodinger/neural/standard_pinn/states/L{3.5,4,4.5,5,6,7} --output /tmp/nls-pinn.json
uv run python experiments/nonlinear_schrodinger/neural/standard_pinn/train.py --width 5 --steps 200000 --out /tmp/nls-pinn-L5
```

Training took 1.4 h per width alone on one A40, and 4.3 h per width with
six packed on one card (seeds 1 and 2: one card each, 4.35 h; about 8.7 A40
GPU hours for the twelve networks).
