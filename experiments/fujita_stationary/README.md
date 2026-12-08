# Stationary radial Fujita profile

The 38-scalar expression joins a regular positive core to a `1/eta` tail using
a degree-36 Chebyshev correction in a compactified coordinate. Its origin
curvature relation holds for every finite choice of coefficients.

`model.py` and `state_dict.pt` are the original selected source and fitted state.
`coefficients.json` also gives the manuscript's 17-significant-digit table in
the model's two parameter arrays. `source.json` records their provenance.

```bash
uv run python experiments/fujita_stationary/evaluate.py --output /tmp/fujita-profile.json
```

The formula gives origin value `6.63471855955`, origin second derivative
`-57.7479140847`, and leading tail coefficient `1.05689553114`. Assessment
reports the ODE defect separately from the finite-endpoint Robin defect.
Derivatives are computed independently from `forward` on the original
11,001-node residual grid: 10,001 equally spaced nodes on `[0,10]` joined to
1,001 geometric nodes on `[10,350]`. The peak interior ODE defect is about
`4.94e-12`; origin compatibility is checked using the regular radial limit.
Batch and train/eval invariance are checked separately. The reference profile
comparison below uses its own 14,001-node grid.

For an independent reference comparison:

```bash
uv run python experiments/fujita_stationary/reference.py --output references/fujita-stationary
uv run python experiments/fujita_stationary/evaluate.py \
  --reference references/fujita-stationary/observed-positive-branch-1.npz \
  --output /tmp/fujita-profile-reference.json
```

The generator writes both observed positive branches to a fresh output
directory and records their qualification in `qualification.json`. Branch 1
uses the original continuation in the physical coordinate. Branch 2 uses
the archived amplitude-scaled solve, with `x = a eta` and `f(x) = Phi(eta)/a`
for unknown origin amplitude `a`. It starts from the original seed at
`R = 20`, then continues in the scaled coordinate through outer endpoints
1000, 2500, 5000, 11000 and 22000. The final tolerance is `1e-10`, and the
scaled solve allows up to 60,000 mesh nodes. Both profiles are checked by
independent two-sided integration in physical coordinates. The archived
reference runs used NumPy 2.4.3 and SciPy 1.17.1.

The manuscript uses branch 1. Its saved relative profile error is `2.70e-9%`,
comparable to the reference methods' numerical difference.
