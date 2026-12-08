# Literature use in the gCLM searches

This note summarizes the evidence behind the manuscript's section on
literature use in the gCLM searches. It covers the five ASYS searches
reported as Runs 1–5. These are the H1–H5 outcomes in `cohort/` and
`selected/`.

## Searches examined

Each released program was matched by SHA-256 to exactly one program in its
search's records. The matches are the iterations listed in
`cohort/manifest.json`: 16, 16, 10, 19 and 7. The last completed iterations
of the five searches were 16, 17, 13, 19 and 16, a total of 81. All five
searches ran to their nine-hour limit.

## What was supplied

- The task description:
  [`configs/eve/application/asys-gclm-profile/README.md`](../../configs/eve/application/asys-gclm-profile/README.md).
  It states that the "Known mathematical symmetries, Hilbert identities,
  compactification and the leading power envelope with an adjustable beta are
  supplied priors, not discoveries" and "Live primary literature research is
  available; attribute mathematical priors and reused ideas."
- The starting program:
  [`model.py`](../../configs/eve/application/asys-gclm-profile/model.py).
  It defines `x*exp(-power*log1p(x^2) + correction*(s-1))` with
  `s=1/(1+x^2)` and `power=(1+1/beta)/2`. That is
  `(x/r) r^(-alpha) exp(c(s-1))`, with `r=(1+x^2)^(1/2)` and `alpha=1/beta`.
- The initial guidance contained no mathematics. No reference list was
  supplied.

## Records examined

The examination covered 505 files from the five searches:

| Kind | Files |
| --- | ---: |
| Worker session records | 86 (17, 18, 14, 20, 17 per search) |
| Candidate programs (`model.py`) | 91 |
| Strategy notes | 86 |
| Session notes | 80 |
| Final worker responses | 80 |
| Token-usage records | 81 |
| Worker error record | 1 |

All 1,832 command executions in the session records were parsed.

## Search terms

The records were searched for the following terms. None was found:

- `2509.14185`, `unstable singular` and `Discovery of Unstable`;
- the surnames Lai, Buckmaster, Gomez-Serrano, Hou, Cordoba, Lushnikov and
  Elgindi, and `CCF`;
- `PINN`;
- the forms `(1+x**2)**(-`, `-1/(2*beta)` and `decay coordinate`.

## Web use

The workers made nine web calls (four in Run 1 and five in Run 2; one call can
bundle several actions). None was in the first iteration of a search, and none
was in Runs 3–5.

| Search | Iteration | What was fetched |
| --- | --- | --- |
| Run 1 | 3 | DLMF §§18.3 and 18.5 (Jacobi polynomials) |
| Run 1 | 8 | B-spline documentation (SciPy, GSL) |
| Run 2 | 13 | The only literature search (see below) |
| Run 2 | 15–17 | DLMF §§18.3 and 18.9 |

The literature search was for "generalized Constantin Lax Majda self similar
profile Hilbert transform cotangent asymptotic power law". It returned arXiv
1908.09385, 2305.05895, 2603.25104, 2607.19762 and 2609.13220, but not
2509.14185. The worker opened the abstract of 2305.05895 (Huang, Qin, Wang
and Wei), a different gCLM study.

## First-iteration derivations

The first iteration of every search introduced `r^(-1/beta)`, or an
equivalent, as a correction variable. Each gave the same reason. The Hilbert
transform of the leading power `x^(-alpha)` produces a
`cot(pi*alpha/2) x^(-alpha)` term. The nonlinear balance must cancel it, so
the profile needs a relative `x^(-alpha)` correction. The even powers of the
starting program cannot supply it.

## Limits

- The workers' internal reasoning is not recorded, so recall of published
  work from model training cannot be excluded.
- The function `r^(-alpha)` itself was part of the supplied envelope.
- These records cannot show whether the human-written task description was
  influenced by published work.
