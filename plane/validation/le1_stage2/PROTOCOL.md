# Preregistered Stage 2 Protocol — NAFEMS LE1 on `diag_cross` with `E0`

**Date:** 2026-12-31  
**Scope:** Exclusively `plane/validation/le1_stage2/`. The historical study
`plane/validation/le1/` and the diagnostic study `plane/validation/le1_diagnostic/`
remain untouched. The solver sources in `plane/src/`, `fem/` and `thermal/` are not
modified.

## 1. Question

The historical `diag_NE` mesh with the cell-mean extrapolation
`E0 = 1.5 * cell(0) - 0.5 * cell(1)` has observed retrieval order
`-0.04495291047054602` at `n = 512`, outside the preregistered order window
`[1.5, 2.5]`, despite a `+0.06 %` point error against `92.7 MPa`.

The diagnostic study (`plane/validation/le1_diagnostic/`) identified a Galerkin
boundary-layer `O(h)` term on unidirectional diagonals. On the known-field calibration
and validation cases K1, K2 and V1, the only preregistered controlled candidate was
`E4 = diag_cross + E0`: a 4-triangle crossed cell with a cell-center node, keeping the
same two-cell linear extrapolation formula. That candidate was evaluated on LE1 only
up to `n = 64`, where the asymptotic regime is not reached and nothing can be proved.
This stage tests the preregistered candidate on the real `plane` binary in the
asymptotic LE1 ladder.

## 2. Frozen Candidate and Mesh Family

- **Verdict candidate (only one):** `diag_cross` mesh + `E0`.
  - Each structured cell is split into four triangles by a node at the average of its
    four corners. Grid node ordering is identical to `plane/validation/le1/le1.py`:
    `(n + 1)` nodes across and `2 n` around, with `t = j pi / (4 n)` and
    `s = i / n`. Cell-center nodes are interleaved row by row (`j` grid row followed by
    `j` center row) to keep the matrix bandwidth bounded.
  - `E0 = 1.5 * cell(0) - 0.5 * cell(1)`, where `cell(i)` is the unweighted mean of
    `sigma_yy` over the four triangles of cell `(i, 0)` in the row `y = 0`. The
    estimator never uses the published reference value.
- **Levels:** `n = 4, 8, 16, 32, 64, 128, 256, 512` (eight doublings).
- **Material, geometry, supports and loads:** identical to the historical study:
  inner ellipse `(2, 1)` m, outer ellipse `(3.25, 2.75)` m, thickness `0.1` m,
  `E = 210 GPa`, `nu = 0.3`, plane stress, symmetry on both axes, outward pressure
  `10 MPa` on the straight outer edges. Consistent nodal loads are those of
  `plane/validation/le1/le1.py`.
- **Binary and solver path:** the real `plane/build/plane` binary built from the
  pinned sources, invoked through `plane/validation/bending.py` with the default PCG
  path (`cg jacobi`), one solver run per level. The solver output is parsed by
  `bending.read_output`; all physical diagnostics are recomputed independently in
  Python with `le1.evaluate` and the stage-2 estimator override.
- **Resource limits:** lane memory cap `8 GiB` per process, no GPU, fewer than
  `10 million` DOF. Counts and available memory are checked before running
  `n >= 128`. At `n = 512` the cross mesh has 1,050,113 nodes, 2,097,152 elements
  and 2,100,226 DOF (2,099,200 free).

## 3. Criteria (identical to `plane/validation/le1/le1.py`)

All of the following apply to every level and to the fitted study:

1. Every printed and recomputed value is finite; every prescribed displacement is
   printed exactly (`0.0`).
2. Recomputed free-DOF residual `||K u - f|| / ||f|| <= 1e-8`.
3. Applied and reaction resultants against the exact pressure resultant
   `(2.75, 3.25) MN` each `<= 1e-8` relative.
4. Printed reactions agree with recomputed nodal residual, for held and free DOFs,
   each `<= 1e-8` relative; force and moment equilibrium `<= 1e-8` relative.
5. Printed element stresses agree with stresses recomputed from printed
   displacements (`<= 1e-8 * pressure`).
6. Strain energy agrees with half the load work (`<= 1e-8` relative).
7. The extrapolated estimate `sigma_yy_D_Pa` has observed self-convergence order in
   `[1.5, 2.5]` on the three finest meshes `n = 128, 256, 512`:
   `log2((s(256) - s(128)) / (s(512) - s(256)))`, with both differences of the same
   sign (otherwise the order is undefined and the criterion fails). No reference value
   enters this order.
8. The finest estimate (`n = 512`) differs from the published `92.7 MPa` by at most
   `1 %` absolute relative error.

**PASS rule:** every criterion 1–8 holds; otherwise **FAIL**, and the failure is
reported without changing the candidate, mesh, estimator, thresholds or reference.

## 4. Controls and Exploratory Reporting

- **Control:** `diag_NE + E0` is compared from the archived historical
  `plane/validation/le1/replay.json` (and may also be rerun at selected levels for
  confirmation). It has no effect on the stage-2 PASS/FAIL verdict.
- **Exploratory only:** `diag_alt + E0` may be reported with the same fields and
  criteria marked **exploratory**, with no verdict. No post-hoc candidate switch is
  allowed if `diag_cross + E0` fails.

## 5. Independent Cross-Check

Before accepting the stage-2 verdict, `diag_cross` plane results at `n <= 64`
(`n = 4, 8, 16, 32, 64`) are compared with the independent NumPy banded-Cholesky
solver of `plane/validation/le1_diagnostic/` on the same mesh pattern, geometry,
supports and consistent loads. Relative agreement of `E0`, `corner_cell` and strain
energy must be better than `1e-8` at every checked level.

## 6. Reporting

The recorded run is saved as `results.json` with the source file hash, solver binary
hash, environment, per-level recomputed diagnostics, estimate, error, observed order,
energy and residual values, and the derived PASS/FAIL verdict. `README.md` presents
the table (estimate, difference, order, error against `92.7 MPa`, energy, residuals)
and an honest verdict. If the verdict is FAIL, the `O(h) + O(h^2)` fit coefficients
`c1` and `c2` on the three finest levels are reported and the failure is explained;
the candidate is not switched after the run.
