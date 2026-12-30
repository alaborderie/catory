# Nested elastic tie study

The measured quantity is the total horizontal reaction on the driven nodes, in N.
The rectangle has length 0.8 m, height H = 0.15 m and gross thickness 0.10 m.
The horizontal bar at H/2 = 0.075 m has area 0.0003 m². The
`uniform_smeared_net` formulation leaves 0.098 m of concrete thickness.
Plane-stress concrete has E = 30 GPa and ν = 0.2. Steel has E = 210 GPa,
yield stress 500 MPa and hardening modulus 2 GPa. Every segment must stay elastic.

Fix horizontal motion along the left edge and vertical motion at the bottom-left
corner. Drive the right edge horizontally by 40 µm only for **y ≥ 2H/3**,
including the endpoint at 0.10 m and extending to 0.15 m. Rows start at zero.

| Mesh | Nodes | T3 | Steel segments | Free DOFs | First driven row | Solvers |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4×3 | 20 | 24 | 8 | 33 | 2 | sparse, dense |
| 12×9 | 130 | 216 | 24 | 245 | 6 | sparse, dense |
| 36×27 | 1036 | 1944 | 72 | 2033 | 18 | sparse only |

## Four controls fixed before measurement

1. **Geometry and nesting.** Use the lower-left to upper-right diagonal throughout
   the standard series and the other diagonal throughout the flipped series.
   The rule `3*j >= 2*ny` fixes the same physical third on each mesh. Odd row
   counts keep the bar midway between grid lines. Exact vertex containment
   gives nine fine T3 per parent. Each steel segment splits into three equal
   pieces whose owners map to its parent T3.
2. **Solver agreement and equilibrium.** Check the maximum scaled dense/sparse
   field difference on the first two levels against 1e-11. Check every solve
   for free residual and horizontal support imbalance relative to reaction
   scale at 1e-11, nodal work and component energies, and W = U R / 2.
   The affine reference force is 25,200 N and its energy is 0.504 J.
3. **Reciprocity and bounds.** The virtual displacement (x/L, −νy/L) gives
   R = (Ec t ∫q dy + Es As q̄)/L, where q is the linear right-edge trace
   on each segment and q̄ is its mid-height value. Compare integrated steel
   strain to q̄. Cauchy–Schwarz gives floors Ec t ∫q² dy/(2L) and
   Es As q̄²/(2L). The affine field gives the total energy ceiling.
   Use 1e-11 times the reference force, U or their product as appropriate.
4. **Galerkin orthogonality.** Compare consecutive levels within each orientation.
   Require positive fine energy and allow an increase of at most 1e-10 × 0.504 J.
   Independently integrate the energy of fine minus parent strains using
   plane stress with engineering shear and the axial steel law. Its sum must
   equal the energy drop within 1e-9 × 0.504 J. Report the square root of
   this sum divided by fine energy, with the division inside the square root.

## Frozen exploratory decision

In each repetition, use only sparse global reactions. For each diagonal set
d1 = |R12 − R4| and d2 = |R36 − R12|, with subscripts denoting horizontal
cell counts. Both series must satisfy **d2 < d1** and **d2 / |R36| ≤ 0.01**.
The absolute difference between the two final reactions divided by the mean
of their magnitudes must also be ≤ 0.01. All conditions must hold together.

A negative result is accepted and reported as stabilization not established.
In the recorded `results.json` campaign (`4×3 -> 12×9 -> 36×27`, both diagonal
orientations), stabilization at the `1 %` threshold is **not established**
(`stabilized_1pct = false`, final relative step `d2 / |R36| ≈ 16.6 %` vs `1 %`).
Keep the levels, thresholds and observable unchanged after measurement.
A pass supplies no continuum error bound, no evidence of local stress
convergence at the boundary-condition transition y = 2H/3, and no experimental
validation.

## Reproduction

From the repository root on Linux, with the solver already built, use distinct
output files for each study sharing the same nonblocking lock.

```sh
python3 reinforced/validation/tie2d_nested/nested.py --dry-run
python3 -m unittest discover -s reinforced/tests -p 'test_tie2d_nested.py'
python3 reinforced/validation/tie2d_nested/nested.py \
  --binary reinforced/build/reinforced --lock /tmp/reinforced-tie2d.lock \
  --min-mem-gib 6 --budget-seconds 90 --repeat 1 --out tie2d_nested.json
```

Dry-run checks only geometry. Unit tests use manufactured data. The measurement
checks Linux MemAvailable excluding swap before every invocation. The wall
budget covers all repetitions together. Timeout or interruption kills the
active solver process group. A refusal, failed audit or resource stop ends
the study with nonzero status and a partial JSON report. A complete report
records the binary name and SHA-256, per-solve diagnostics, transitions and
the decision for each repetition. A negative decision is a completed study.
