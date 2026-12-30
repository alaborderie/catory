# Preregistered Diagnostic Protocol — NAFEMS LE1 Extrapolation Order Failure

**Scope:** Exclusively `plane/validation/le1_diagnostic/`. The historical benchmark in `plane/validation/le1/` (`le1.py`, `results.json`, `replay.json`, `test_le1.py`, `README.md`), its thresholds, its data, and its `FAIL` verdict (`estimate_order = -0.04495291047054602`) remain strictly untouched.

**Date:** 2026-12-30  
**Status:** Preregistered prior to executing discrimination experiments or estimator selection.

---

## 1. Triage of Existing Evidence (`results.json` and `replay.json`)

Before running any new calculation, the archived 8-level study ($n \in \{4, 8, 16, 32, 64, 128, 256, 512\}$) in `plane/validation/le1/replay.json` and `results.json` already separates three distinct error sources:

1. **Solver error is ruled out:**
   - All physical outputs in `results.json` and `replay.json` agree to `0.000e+00`.
   - At $n = 512$ (1,050,624 free DOFs): `true_relative_residual` $= 5.70 \times 10^{-10}$, `energy_vs_load_work` $= 4.09 \times 10^{-13}$, `stress_vs_displacement_max_over_pressure` $= 1.28 \times 10^{-12}$, global force/moment equilibrium $\le 4.8 \times 10^{-12}$.
   - Strain energy $E(h)$ converges cleanly at second order across the entire ladder: observed self-convergence orders are $1.524, 1.826, 1.946, 1.984, 1.996, 1.999$ (with 3-point fit $E_0 = 608.3736$ J, $c_1 = -0.010$ J, $c_2 = -997.3$ J).
   - The inter-mesh jump $|\Delta_{512}| = |\hat\sigma(512) - \hat\sigma(256)| = 0.0694$ MPa ($7.49 \times 10^{-4}$ relative) is six orders of magnitude larger than the solver residual.

2. **Reference rounding (`92.7 MPa`) does not cause the `-0.04495` order failure:**
   - `add_orders()` in `plane/validation/le1/le1.py` computes `estimate_order` solely from inter-mesh differences $\Delta_k = \hat\sigma(h_k) - \hat\sigma(h_{k-1})$: the published value `92.7 MPa` never enters `estimate_order`.
   - Reference rounding ($\pm 0.05$ MPa, i.e., $[92.65, 92.75]$ MPa) affects only `error_vs_reference`. Three-point asymptotic fits ($n = 128, 256, 512$) of both `extrapolated` ($92.665$ MPa) and `corner_cell` ($92.663$ MPa) converge to $\approx 92.664$ MPa, inside the rounding interval of `92.7 MPa`.

3. **Inter-mesh difference order failure is caused by a residual $O(h)$ term opposing the $O(h^2)$ term:**
   - Fitting $\hat\sigma(h) = \sigma_0 + c_1 h + c_2 h^2$ ($h = 1/n$) on $n \in \{128, 256, 512\}$ gives:
     - `extrapolated`: $\sigma_0 = 92.6646$ MPa, $c_1 = +53.87$ MPa, $c_2 = -3126.8$ MPa (predicted extremum at $n \approx 116$).
     - `corner_cell`: $\sigma_0 = 92.6629$ MPa, $c_1 = -218.44$ MPa, $c_2 = -411.5$ MPa.
   - Because $c_1 > 0$ and $c_2 < 0$ have opposite signs in `extrapolated = 1.5 * cell(0) - 0.5 * cell(1)`, the estimate rises from below, overshoots the limit, peaks near $n = 128$ ($92.895$ MPa), changes sign in $\Delta_k$ between $n = 128$ and $n = 256$ (`order = None`), and then descends slowly at $O(h)$ from above, yielding $\log_2(\Delta_{256}/\Delta_{512}) = -0.04495$.

---

## 2. Hypotheses to Discriminate

Why does `1.5 * cell(0) - 0.5 * cell(1)` retain a first-order bias $c_1 \approx +53.9 / n$ MPa? Three non-exclusive physical/numerical mechanisms are tested:

- **H1 (Boundary recovery / Galerkin boundary-layer bias):** On a free boundary, one-sided nodal equilibrium in P1/T3 Galerkin FEM induces a discrete $O(h)$ stress perturbation in boundary-adjacent cells ($i = 0, 1, \dots$) that decays in cell index $i$ rather than physical coordinate $x$. Linear extrapolation from $i = 0, 1$ cancels the smooth Taylor term $\frac{h}{2}\sigma'(D)$ but fails to cancel (and amplifies) the boundary-layer difference between cell 0 and cell 1.
- **H2 (Diagonal orientation / chirality bias):** Uniform NE diagonals `(i,j)-(i+1,j+1)` break mirror symmetry across $y = 0$ at the element level and give asymmetric triangle areas/orientations at the corner $D$. Flipping to NW diagonals `(i+1,j)-(i,j+1)`, alternating diagonals, or using symmetric 4-triangle crossed cells will alter or eliminate any orientation-driven $O(h)$ term.
- **H3 (Curved geometry / polygonal boundary & trapezoidal cell distortion):** The inner ellipse has sharp curvature ($R = b_1^2/a_1 = 0.5$ m at $D$), so straight chords tilt the free-boundary normal by $O(h)$ and radial cells are trapezoids rather than parallelograms. Comparing straight geometry, circular annulus, and elliptical annulus — and comparing exact nodal interpolants $I_h u$ against Galerkin solutions $u_h$ — separates geometric/interpolation error from Galerkin boundary-layer error.

---

## 3. Independent Verification Solver & Known-Field Benchmarks

All experiments run in lightweight Python + NumPy using an independent banded Cholesky ($LDL^T$/Cholesky) direct solver for plane-stress T3 elements (solving $K u = f$ to $\sim 10^{-15}$ residual, avoiding PCG iteration noise and requiring no heavy build or lock).

**Solver verification gate (must pass before any experiment):**
- Reproduce `plane/validation/le1/replay.json` at $n \in \{4, 8, 16, 32, 64\}$ to $< 10^{-8}$ relative on `sigma_yy_D_Pa`, `sigma_yy_D_corner_cell_Pa`, and `strain_energy_J`.
- Pass constant-strain patch test to $< 10^{-14}$ relative.

### Calibration / Development Set (Known Exact Analytical Fields — Zero LE1 Target Usage)

1. **K1 — Straight Rectangle with Free Edge & Exact Biharmonic Stress:**
   - Domain $[2.0, 3.25] \times [0, 1.5]$ m, $E = 210$ GPa, $\nu = 0.3$, $t = 0.1$ m.
   - Airy stress function $\Phi(x,y) = \frac{1}{2} c_0 (x-2)^2 + \frac{1}{6} c_1 (x-2)^3 + \frac{1}{12} c_2 \big((x-2)^4 - 3(x-2)^2 y^2\big)$ with $c_0 = 90$ MPa, $c_1 = -120$ MPa/m, $c_2 = +80$ MPa/m$^2$.
   - Exact zero body force ($\Delta^2 \Phi = 0$), exact free boundary on $x = 2$ ($\sigma_{xx} = \sigma_{xy} = 0$), exact symmetry $u_y = 0$ on $y = 0$, exact consistent tractions on $x = 3.25$ and $y = 1.5$ (plus $u_x = 0$ at $(3.25, 0)$ to remove rigid-body translation, matching exact $u_x(3.25, 0)$ by shift).
   - Exact $\sigma_{yy}(2, 0) = 90.0$ MPa. Isolates H1 and H2 with zero curvature and rectangular cells.

2. **K2 — Circular Annulus under Outward Pressure (Exact Lamé Problem):**
   - Quarter annulus $r \in [2.0, 3.25]$ m, $E = 210$ GPa, $\nu = 0.3$, $t = 0.1$ m, outward pressure $p = 10$ MPa on $r = 3.25$, free inner arc $r = 2.0$, symmetry $u_x = 0$ on $x = 0$, $u_y = 0$ on $y = 0$.
   - Exact $\sigma_{yy}(2, 0) = p \frac{2 R_2^2}{R_2^2 - R_1^2} = 32.19047619047619$ MPa.
   - Adds curved free boundary, polygonal chord approximation, and trapezoidal cells, while retaining an exact analytical solution.

3. **K3 — Exact LE1 Elliptical Geometry with Exact Manufactured Biharmonic Field (MMS):**
   - Exact LE1 domain (`inner=(2,1)`, `outer=(3.25,2.75)`), symmetry $u_x = 0$ on $x = 0$, $u_y = 0$ on $y = 0$.
   - Even biharmonic Airy stress function $\Phi(x,y) = \frac{1}{2} a_0 x^2 + \frac{1}{12} a_2 (x^4 - 3 x^2 y^2) + \frac{1}{12} b_2 (y^4 - 3 x^2 y^2)$ (zero body force), with exact consistent tractions on both polygonal arcs.
   - Evaluated in two modes:
     - **K3a (Nodal interpolant $I_h u$):** Exact displacement evaluated at mesh nodes; isolates pure geometric/interpolation recovery error.
     - **K3b (Galerkin FEM $u_h$):** Full FEM solve; difference K3b − K3a isolates Galerkin boundary-layer error on the exact LE1 geometry.

### Out-of-Sample Validation Set (Held Out During Estimator Selection)

- **V1 — Held-out Analytical Field (Elliptical Annulus with Non-Polynomial Harmonic/Kirsch-like Exact Field):**
  - Exact Lamé-like / Kirsch-type Airy stress function $\Phi(r, \theta) = \frac{1}{2} p_0 r^2 \ln r$ or $\Phi = A \ln r + B r^2 + C \cos(2\theta)/r^2$ (exact $\Delta^2 \Phi = 0$, even in $x$ and $y$, zero body force, non-polynomial steep $1/r^2$ and $1/r^4$ stress concentration near $D=(2,0)$!) on the **exact LE1 elliptical domain** with exact consistent tractions.
- **V2 — NAFEMS LE1 (`n = 4, 8, 16, 32, 64`):**
  - Evaluated only after estimator design and selection are frozen on K1–K3.

---

## 4. Discrimination Matrix

On K1, K2, K3 (levels $n \in \{4, 8, 16, 32, 64\}$):
1. **Mesh diagonal variants:**
   - `diag_NE`: `(i,j)-(i+1,j+1)` (historical)
   - `diag_NW`: `(i+1,j)-(i,j+1)` (flipped)
   - `diag_alt`: checkerboard alternating diagonals
   - `diag_cross`: symmetric 4-triangle crossed cells (with cell-center node)
2. **Spatial profile of boundary error:**
   - Record cell-mean error $e_i(h) = \bar\sigma_{yy}(i) - \sigma_{yy}^{\text{exact}}(x_i, y_i)$ for $i = 0, 1, 2, 3, 4$ and its scaling $e_i(h) / h$.
   - Compare $I_h u$ (interpolant) vs $u_h$ (Galerkin) to separate interpolation/geometry error from Galerkin boundary layer.

---

## 5. Pre-registered Candidate Estimators

No estimator is tuned to 92.7 MPa or selected after viewing LE1 results. Candidates are chosen from FEM stress-recovery theory:

- **`E0` (Historical baseline):** $1.5\,\bar\sigma_0 - 0.5\,\bar\sigma_1$ on `diag_NE` mesh.
- **`E1` (Boundary-cell-skipped linear extrapolation):** Linear extrapolation from interior cells $i = 1, 2$ to $x_D$ using physical cell-centroid $x$-coordinates.
- **`E2` (Coordinate-aware quadratic cell-stress fit / SPR):** Least-squares quadratic fit of $\sigma_{yy}(x, y) = a_0 + a_1(x - x_D) + a_2(x - x_D)^2 + a_3 y^2$ (respecting $y$-symmetry) over a local patch of cells near $D$ (testing both full patch $i \in \{0,1,2\}$ and interior-shifted patch $i \in \{1,2,3\}$).
- **`E3` (Nodal displacement 2nd-order finite-difference stress recovery at $D$):** Reconstruct $\partial u_x / \partial x$ via 2nd-order one-sided finite difference along $y = 0$ ($i = 0, 1, 2$) and $\partial u_y / \partial y$ via 2nd-order centered-by-symmetry finite difference along $i = 0$ ($j = 0, 1, 2$, using $u_y(x, -y) = -u_y(x, y)$), then apply plane-stress Hooke's law at $D$. (Also tested with exact boundary-tangent/normal coordinates on curved arcs.)
- **`E4` (Symmetric `diag_cross` mesh + `E0` linear extrapolation):** Tests whether restoring element-level symmetry via 4-triangle crossed cells eliminates the $O(h)$ bias without changing the simple 2-cell linear extrapolation formula.

---

## 6. Selection & Acceptance Criteria

1. **Selection on K1–K3 only:** Rank candidates by (a) absence of $O(h)$ bias ($|c_1| \ll |c_2| h$ or observed error order $p_{\text{exact}} \in [1.8, 2.2]$), (b) self-convergence order $p_{\text{self}} \in [1.5, 2.5]$ on $n \in \{16, 32, 64\}$, and (c) monotonicity for $n \ge 16$.
2. **Out-of-sample validation on V1 and V2 (LE1):** Freeze the top candidate(s) and evaluate on V1 (held-out non-polynomial field) and V2 (LE1). Report all candidates transparently, including failures and negative results.
3. **Negative-result commitment:** If no fixed-mesh post-processing estimator (`E1`–`E3`) eliminates the $O(h)$ Galerkin boundary bias on `diag_NE`, record this explicitly as a negative result and report whether mesh symmetrization (`E4`) or Richardson extrapolation is required.
