# What a coordinator may feed to SIGS/FEX (draft, to be confirmed)

The coordinator's whole output is `solver_config.yaml`. The schema is closed:
`baseline/gclm/coordinated/spec.py` rejects any key or value outside this list
and the run scores the candidate as failed. The workspace guard rejects any
change to a file other than `solver_config.yaml`.

## Fixed for both arms (supplied knowledge, not choosable)

- The equation, the anchor a = 0.25, the gauges and the admissibility rules.
- The supplied envelope h(x) = x (1+x^2)^(-(1+1/beta)/2) exp(C(x)) with a
  fitted exponent beta, and the correction form C(x) = E(s(x)) - E(s(0)),
  where E is the expression the solver finds.
- The terminal fit (20,000 Adam updates, cosine schedule, 1,200 s), the support
  survey, the frozen normalization, the replay check and the public score.
  These are byte-identical to the ASYS evaluator.

## Feedable

| Field | What it controls | Allowed values |
| --- | --- | --- |
| `solver.name` | which symbolic solver runs | `fex` or `sigs` |
| `solver.settings` (FEX) | tree depth; unary and binary operator subsets of the original FEX grammar; controller temperature, exploration, retained fraction, learning rate, batch size; coefficient initial scale | depth 1-3; subsets of {zero, one, identity, square, cube, fourth, exp, sin, cos} and {add, multiply, subtract}; bounded numbers |
| `solver.settings` (SIGS) | slot count; which elementary functions a stored or decoded atom may contain; broad/focused draw counts; CMA population, generations, step size | slots 1-4; subset of {sin, cos, exp, log, sqrt, tanh}; bounded integers |
| `coordinate` | the compactified variable s the solver's expression is written in | expression in q = x^2 and beta; numbers fixed (not fitted); + - * / **, exp, log, log1p, sqrt, tanh, atan; at most 16 syntax nodes; must satisfy s(0) = 1, 0 <= s <= 1, non-increasing in q, s <= 0.1 at x = 1e12, finite q-derivative at 0, for beta in {0.25, ..., 4} |
| `initial_beta` | starting value of the fitted exponent | 0.05-20; from the run's own public results or the starter, never from reference data |
| `seed` | solver random seed | integer |
| `search.coarse_seconds`, `search.pool` | coarse search time and number of retained expressions given a terminal fit | within `budget.json` |
| `notes` | free text kept with the candidate, not read by the solver | at most 4,000 characters |

## Forbidden

- Writing any correction expression, atom, expression tree, action sequence or
  basis function, in any field or file. The coordinate is a fixed map of q and
  beta with no fitted coefficients; it is checked numerically and by grammar.
- Seeding the solver with expressions or fitted states from earlier
  candidates (each search starts cold; only the configuration carries over).
- Changing the envelope, the correction form, the terminal fit, the scorer,
  or the budget.
- Reading reference solutions or other runs. Reference fields are used only
  after the run for the post-hoc error.

## Open points

1. Is a free coordinate expression (with the 16-node cap) acceptable, or
   should the coordinate be restricted to a fixed menu of families? A free
   expression lets the coordinator find coordinates such as
   (1+q)^(-1/(2 beta)) on its own; a menu would have to be written knowing
   that answer.
2. Should the coordinator be allowed to seed a search with an expression that
   the solver itself returned earlier (warm start)? Currently not.
3. Per-candidate search allowance: the pilot uses at most 1,800 s coarse and
   2 terminal fits; the original tail-capable runs used 7,200 s and 4.
