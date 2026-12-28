# Catory plane

2D linear isotropic elasticity in **plane stress**, 3-node triangles (T3), written in Blood.
Independent of the 1D bar at the repository root. The sparse matrix, solver, rank test
and number handling are in `../fem`, shared with `../solid`; `../workspace.blood` links
the three packages.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`), Clang and Python 3.

```sh
make plane                 # build/plane
make check                 # type check and lint
make test                  # build, then tests/ against build/plane
make example               # steel cantilever
./build/plane MODEL_FILE > results.txt
./build/plane --direct MODEL_FILE > results.txt   # sparse LDLt, see ../fem/DIRECT.md
```

## Model file

One statement per line, fields separated by spaces or tabs, `#` starts a comment.
Statements may come in any order. SI units: m, N, Pa.

| Statement | Meaning |
| --- | --- |
| `thickness t` | once, `t > 0` |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5`; default for every element |
| `material_element id E nu` | optional, once per element; overrides `E` and `nu` for the T3 element `id` |
| `expansion alpha T_ref` | optional, once; `alpha` in 1/K, `T_ref` in the same unit as the temperatures; required by `expansion_element` |
| `expansion_element id alpha` | optional, once per element; overrides `alpha` for the T3 element `id` |
| `plastic sy H` | optional, once; enables small-strain plane-stress von Mises plasticity for every element by default, `sy > 0` Pa, `H >= 0` Pa |
| `plastic_element id sy H` | optional, once per element; overrides `sy` and `H` for the T3 element `id`; requires a `plastic` line |
| `fractions v1 v2 ...` | optional, once; solve the load history at the load/displacement fractions `v_k`, each finite and `>= 0` |
| `node id x y` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3` | ids are 1, 2, 3, ... in file order; either orientation |
| `temperature id T` | nodal temperature, required once for every node when `expansion` is given |
| `fix node x\|y u` | prescribed displacement, once per node and axis |
| `force node x\|y f` | total nodal force in N; repeated lines add up (exact sum, rounded once) |

Element override ids are 1-based and follow the `element` lines; the override
statements may appear in any order, including before the mesh. A duplicate
override or an unknown element id is refused. The global `material` line is
still required; `expansion_element` requires an `expansion` line, and
`plastic_element` requires a `plastic` line. `plastic` without any
`plastic_element` applies the same law to every element. Without `plastic` the
model stays linear elastic. With `plastic`, each element has one accepted
history (three plastic-strain Voigt components and accumulated plastic strain
`p`), kept across fractions. At fraction `v` every nodal force and prescribed
displacement is multiplied by `v`; temperatures and thermal strains keep their
full value at every fraction. Without `fractions` there is one solve at
fraction 1, unchanged from the linear model when `plastic` is absent.

With `expansion`, each element carries the isotropic thermal strain
`alpha_i * (mean(T) - T_ref)`, where `mean(T)` is the average of its three nodal
temperatures and `alpha_i` is its `expansion_element` value or the global
`alpha`. Each T3 element uses its own `E_i`, `nu_i` and `alpha_i` for stiffness,
stress, thermal equivalent forces and reactions. Temperatures and `T_ref` may use K
or degC as long as they share the same unit; only differences enter. Without
`expansion` and `temperature` the model is purely mechanical. Without overrides
the homogeneous model is unchanged.

Distributed loads must be converted to nodal forces by the user. For a uniform
traction on a straight T3 edge, each end node gets `traction * length * t / 2`.
Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Output

Text on stdout, one record per line. `#` lines carry diagnostics and column names.

```
# catory plane: nodes N elements E dofs D
# dofs total D free M
# solver cg jacobi iterations I relative_residual R
# equilibrium sum_fx_N FX sum_fy_N FY sum_mz_Nm MZ
node id x_m y_m ux_m uy_m rx_N ry_N
element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa
```

`free` counts the dofs without a `fix`. `rx`, `ry` are computed physically from
the element stresses and external forces: the sum of each element's internal
nodal force from its constant stress minus the applied nodal force. On an exact
assembly this equals `K u - f` (where `f` is the applied force plus the equivalent
thermal nodal force): the support reaction on a fixed dof, the force residual
(near zero) on a free one. Reactions and resultants therefore do not depend on
the assembled CSR. Stresses are constant per element and corrected for thermal
strain, `sigma = D (epsilon(u) - alpha (T - T_ref) I)`; `szz = sxz = syz = 0`.
`sum_fx`, `sum_fy`, `sum_mz` are the resultants of applied forces and support
reactions, the moment taken about the origin; the thermal equivalent nodal
forces are self-equilibrated per element and do not change them.

Exit status: 0 solved, 2 input or model rejected, 1 the solve, an equilibrium or range
check, or the output failed. Nothing is written to stdout on a rejection or a failed
solve or check. A write error (full disk) can leave partial output, with status 1. A
closed pipe ends the program with SIGPIPE.

With `plastic` or with `fractions`, per-fraction diagnostics go to stderr only, as
`#` comment lines; stdout keeps the same records and byte format for the final
accepted state:

```
# fraction V: iteration K residual_norm R        (nonlinear Newton, each evaluation)
# fraction V: newton iterations N accepted_residual_norm R sum_rx_N FX sum_fy_N FY
# fraction V: newton iterations 0 accepted_residual_norm R sum_rx_N FX sum_fy_N FY
```

Both summary lines end with the reaction resultants `sum_rx_N` and `sum_fy_N`. They
sum the corresponding reaction components over the **driven prescribed dofs**: fixed
dofs whose prescribed value in the model file is non-zero before fraction scaling. The
reactions are computed like the equilibrium line from element stresses and external
forces, so the sum is the net force carried by a displacement-driven support at that
fraction; zero-valued supports and free dofs are excluded, otherwise two opposing
supports would always cancel. For a strip held at `x = 0` and driven at `x = L`, the
summary reports the axial force `sigma_xx A` on the driven edge at every fraction. Both
values are independent of the assembled CSR and are printed for nonlinear and
linear-fraction histories alike.

For a nonlinear final state, the `# solver` line reports the Newton iterations
of the final fraction and its accepted relative residual; `factor_bytes` is from
the last direct correction (0 for CG or an uncorrected fraction). A linear model
without `fractions` prints nothing on stderr, as before. A nonlinear or
fractioned solve failure exits 1 with no stdout and a diagnostic naming the
fraction and Newton iteration.

## Method

- Sparse CSR stiffness assembled for the largest element Young modulus and
  `t = 1`, each element scaled by `E_i / E_ref` and its `nu_i`; the homogeneous
  ratio is 1 and keeps the exact arithmetic. Both triangles are stored
  (`src/element.blood`, `../fem/sparse.blood`). The physical stiffness factor is
  `E_ref t`. The element-material contrast must keep every stiffness entry in the
  normal f64 range; otherwise the run fails with a diagnostic. For mixed
  properties with any free dof, assembly replays every CSR entry sum and refuses
  the run when an element entry, or an accumulated sum, that is significant for
  its local stiffness would be completely swallowed by another contribution,
  because the solved matrix would omit those stiffness terms. Significance is
  judged against the larger of the entry's two product amplitudes and a robust
  local scale: the geometric mean of the two local diagonal entries, itself
  bounded by `(d11 + d33) E_i / E_ref`. A value at most `1e-12` of that scale is
  accepted as geometric rounding noise, so a nearly aligned triangle whose
  coupling is small is not refused; the bound keeps a distorted element from
  hiding a large lost term behind an inflated diagonal. The check covers
  prescribed entries too while any dof is free. With every dof prescribed, the
  displacement field is known and the reactions still come from the element
  stresses.
- With `expansion`, the element-average isotropic thermal strain uses the local
  `alpha_i` and adds the equivalent nodal force
  `E_i t alpha_i (T - T_ref) / (1 - nu_i) * grad(N) * area * size`
  (`src/coupling.blood`), and stresses subtract
  `E_i alpha_i (T - T_ref) / (1 - nu_i)` on `sxx` and `syy`. The thermal strain,
  loads and stresses stay in wide range, so a strain below the f64 range still
  contributes; the solve scales forces and stiffness by one common power of two,
  keeping the mechanical scaling rules below, and the physical reactions and
  equilibrium are then computed from the element stresses and external forces.
  Both PCG and `--direct` use the same load and correction.
- Conjugate gradient with Jacobi preconditioner, restarted from the recomputed residual
  (`../fem/solve.blood`).
- **Physical scales.** Loads and prescribed values are divided by one power of two
  before the solve, and unit conversions use a separate mantissa and exponent
  (`../fem/wide.blood`), so an intermediate such as `E t` may leave the f64 range. A
  result that cannot be held (an infinite value, or a significant one below the normal
  range) is refused, as is a resultant or moment out of range. Data too far apart to
  share one scale (400 decades) are refused too. So is a solve where a stiffness
  coefficient times a displacement underflows in a row too small to absorb the loss.
  Values below `1e-12` of the terms they come from count as noise and may print as zero.
- **Equilibrium check** (`src/equilibrium.blood`, `../fem/balance.blood`). Reactions
  and resultants are summed from element stresses and external applied forces. Each of
  `sum_fx`, `sum_fy`, `sum_mz` must be at most `1e-6` of the sum of its absolute terms,
  plus `1e-12` of a rounding scale that includes the element stress force magnitudes
  and, when free dofs are present, the accepted solver scale `|K||u| + |f|`. Otherwise
  the run fails and prints no result.
- **Support check** (`src/mechanism.blood`, `../fem/rank.blood`), before solving and
  independent of the solver. Triangles sharing an edge form a rigid part, and the
  constraints (fixed dofs, hinges at shared single nodes) must remove all `3 * parts`
  motions. This is a **numerical** rank test in f64, not an exact one: Givens reduction,
  then column-pivoted orthogonalization, with an absolute threshold of `1e-9`. Each part
  is measured in its own frame, coordinates divided by its half-width. By reading the
  code, a restraint whose lever arm is below about that share of the part size counts as
  missing; this boundary is not mapped by a test.
- A triangle is degenerate when `2 area <= 1e-10 * longest_edge^2`, or when its size is
  below the normal f64 range.

### Nonlinear plane-stress plasticity

- **Constitutive kernel** (`src/plasticity.blood`). Small-strain plane-stress
  J2 plasticity with linear isotropic hardening. Stress and strain are Voigt
  `(xx, yy, xy)` with engineering shear; `q = sqrt(sxx^2 + syy^2 - sxx syy + 3 sxy^2)`
  and `f = q - (sy + H p)` where `p` is accumulated plastic strain. The zz
  plastic component is `-(exx_p + eyy_p)`, traceless automatically, so the
  local system closes on `(sxx, syy, sxy, dl)`. Trial states come from the
  accepted history and current element strain; closest-point return mapping
  solves the associated-flow equations
  `sigma = D (eps - eps_p_n - dl m(sigma))`, `q(sigma) = sy + H (p_n + dl)`
  by local Newton on `dl` and `sigma`, capped at 100 iterations with a clean
  failure path. An elastic trial within `4 * machine_eps` of the larger of the
  elastic stress scale and current yield gives `dl = 0` and the elastic tangent.
  `p` never decreases. Each candidate passes `plastic_validate` before the
  accepted history is written back. Candidate history is never mutated by a
  failed iteration.
- **Consistent tangent.** Derived from the converged local closest-point
  linearization. With `A = I + dl D M`, `a = D m`, `M = dm/dsigma`,
  `C = A^{-1} D - (A^{-1} a)(m^T A^{-1} D) / (H + m^T A^{-1} a)`, where the
  flow derivative is `M = G/(2q) - g g^T/(4 q^3)` with
  `g = (2 sxx - syy, 2 syy - sxx, 6 sxy)` and `G = diag-block[[2,-1],[-1,2]]`
  plus `6` in shear. It reduces to the plane-stress `D` on elastic steps and to
  `E H/(E + H)` for uniaxial tension past yield.
- **Global Newton-Raphson.** Each fraction solves
  `u <- u + K_t(u)^{-1} (f_ext(v) - f_int(u))`, with `K_t` assembled from the
  consistent tangents (`E_ref t` scaling as for the linear stiffness) and the
  existing `fem` PCG or `--direct` engine (`CATORY_THREADS` honored by the
  engine). A backtracking line search keeps the free residual decreasing.
  Primary acceptance is per degree of freedom with no magnitude
  classification: every free dof must reach `|r_i| <= max(1e-14 * |r_i
  initial|, 1.5e-13 * terms_i)` on its own initial imbalance and its own
  force terms. No dof is ever short-circuited by a rounding bound: a
  prescribed displacement can create a genuine imbalance far below any
  worst-case bound while its response is exactly computable (found by
  independent review on the 3D solver, same rule here), so the chase always
  runs. When the chase demonstrably stalls — the line search cannot reduce
  the component norm, or the 50-iteration cap is reached — a noise relief
  accepts the state only if every dof still failing the primary rule is
  force-free and at or below the rounding scale of its own strain and
  stress evaluation; a dof with external action, or any dof above its own
  noise, keeps the primary requirement and the run fails honestly. The
  reported residual norm stays per connected
  component, `||r||_c / ||r_initial||_c`, robust against one slowly
  converging dof. The line search tries at most 40 step lengths per
  correction. An unconverged component must reduce its residual norm
  by a fraction of at least `1e-4 * alpha` or reach its rounding scale.
  Unless the whole trial converges, at least one such norm must decrease
  sufficiently or an individual equation must reach a new minimum
  absolute residual for this fraction. The minimum uses accepted iterates
  only. A passing equation scores zero, so it cannot repeatedly claim
  progress by crossing its tolerance. This detects a shear correction
  even if a normal equation crosses the tolerance in the other direction
  at the same time. Components already
  in equilibrium have no vote on the step. All degrees of freedom are
  checked again after each accepted step. This is tighter than the
  linear solver's accepted `1e-8` / target `1e-10`. The
  Newton cap is 50 iterations per fraction. Linear models with `fractions` use
  the existing linear solve at each fraction; the final fraction writes the
  same stdout bytes as a single full-load solve when it ends at 1.
- **Final check.** Stresses, reactions, resultants and moments are recomputed
  from the final accepted element stresses and the fraction-scaled applied
  forces. On unloading, the current displacement can vanish while an
  accepted free residual remains. The nonlinear closure check allows
  each free equation up to the smaller of its actual imbalance and
  `1e-14 * |r_i initial|`, with the same lever arm for moments. Reported
  forces and moments retain the actual imbalance.

### Residuals

Four different numbers are called a residual here:

| Residual | Where | Use |
| --- | --- | --- |
| Updated by the CG recursion | inside one CG pass | stops the pass; it can drift from the true one, hence the restarts |
| Recomputed `||K u - f||` of each component | solver, between passes and at the end | acceptance |
| `relative_residual` in the output | solver | the worst component, recomputed for the printed displacements; a component with a zero initial right-hand side is left out |
| `true_relative_residual` | `validation/bending.py` | one global `||K u - f|| / ||f||` over all free dofs, recomputed in Python from the printed displacements |

Free dofs linked by a non-zero coefficient of `K` form one component. A support shared by
two bodies does not link them, so a lightly loaded body cannot hide behind a heavily
loaded one. Bodies coupled even weakly are one component. The target is `1e-10` of the
component's right-hand side; after the restarts `1e-8` is accepted. Either limit is raised
to `1.5e-14 || |K||u| + |f| ||`, an estimate of what rounding alone produces, which
matters when the right-hand side is only noise (a prescribed rigid motion).

## Limits

- A small residual is not a small error: on ill-conditioned models (slender parts,
  near mechanisms, `nu` close to -1 or 0.5) the error can be much larger.
- Linear triangles are stiff in bending (shear locking is the textbook name). Refine, and
  check convergence. The solver gives no error estimate. One convergence study is below.
- Not detected: overlapping or duplicated elements, non-conforming meshes (hanging
  nodes), duplicate coincident nodes (they stay disconnected, possibly a mechanism).
- The support check refuses meshes with more than 300 rigid parts (dense algebra).
- On the mesh family below, measured CG iterations about double at each uniform
  refinement. No statement is made for other meshes.
- No plane strain, body forces or multiple thicknesses. Material `E` and `nu`
  and thermal `alpha` may vary by T3 element; thickness, `T_ref` and nodal
  temperatures stay global. Thermal expansion is isotropic and constant per
  element (the average of its nodal temperatures).
- Plasticity is plane stress only, small strain, von Mises with linear
  isotropic hardening (`sy > 0`, `H >= 0`; no softening). One constant state is
  stored per T3 element. Load history is driven only by explicit `fractions`;
  there is no arc-length or automatic load stepping. Prescribed-interface
  thinking (contact, cracks, coupling to another mesh) stays out of scope here.
- The mixed-material swallowed-term check only refuses a term that disappears
  completely; a partial loss is not detected. Couplings below `1e-12` of its
  local scale are accepted as geometry noise, including nearly aligned
  triangles; this is not a bound on displacement or stress error.

## Validation: pure bending

`validation/bending.py` writes a model, runs `build/plane` unchanged and checks its
output with code of its own. Standard library only; it needs Linux and GNU
`/usr/bin/time`.

```sh
make plane
python3 -m unittest discover -s validation -v        # the checker itself
python3 validation/bending.py --json validation/results.json
python3 validation/bending.py --ny 512 --repeat 1    # 1,051,650 dofs
python3 validation/bending.py --ny 512 --write model.txt   # model only
```

The exit status is 0 only when every criterion below holds.

### Problem and exact solution

Rectangle `0 <= x <= L`, `-H/2 <= y <= H/2` with `L = 2 m`, `H = 1 m`, `t = 0.01 m`,
`E = 210 GPa`, `nu = 0.3`. Take the stress field

    sxx = E k y,   syy = sxy = 0,   k = 100 MPa / (E H/2)

It satisfies `div sigma = 0` without body force. Plane-stress Hooke's law gives
`exx = k y`, `eyy = -nu k y`, `gxy = 0`. Integrating `du/dx = k y` and
`dv/dy = -nu k y` with `du/dy + dv/dx = 0` gives, up to a rigid motion,

    u = k x y,   v = -k (x^2 + nu y^2) / 2

which is quadratic, so T3 elements cannot represent it.

- Top and bottom are traction free. `x = L` carries the traction `(E k y, 0)` and
  `x = 0` the opposite. Both are integrated in closed form on each edge of height `h`:
  `F_a = t E k h (2 y_a + y_b) / 6`, `F_b = t E k h (y_a + 2 y_b) / 6`, times the sign
  of the outward normal.
- Three dofs remove the rigid motions, at their exact value 0: `u` and `v` at `(0, 0)`,
  `u` at `(0, H/2)`. The exact reactions are zero.
- Moment `M = t E k H^3 / 12`, strain energy `M k L / 2`.

Mesh: `2 ny` by `ny` square cells, each cut into two triangles along the same diagonal,
`ny` even. `h = H / ny`.

### What is measured

- `||u - uh||_L2` and `||sigma - sigma_h||_L2` (Frobenius), integrated over the area on
  each triangle with a 6-point rule exact to degree 4, the degree of the squared
  displacement error. They are integrals, **not RMS values**: the displacement norm is in
  m², the stress norm in Pa m. Relative values divide by the same norm of the exact field.
- Two displacement errors. The **raw** one compares the printed displacements with the
  exact field. The **rigid-removed** one subtracts from that error its L2-best rigid
  motion (two translations and one rotation).
- The residual `||K u - f|| / ||f||` on free dofs, reactions, resultants and strain
  energy, all recomputed from the printed displacements.

Criteria, all required:

- every number the solver prints is finite, and so is every computed metric;
- each prescribed displacement is printed exactly, checked before any projection (the
  rigid-removed error alone would accept a shifted solution);
- observed order between the two finest meshes in `[1.8, 2.2]` for both displacement
  errors and `[0.9, 1.1]` for stress;
- residual, reactions, resultants (over the force on half an end edge, or over `M`), and
  the gap between printed stresses and those recomputed from the displacements at most
  `1e-8`;
- strain energy not above the exact one.

The tests feed wrong solutions to these criteria and require a rejection: a moved node, a
shift of every `u` by `0.001 h²`, NaN and infinities, the nodal interpolant of the exact
field, scaled displacements, stresses or reactions that do not match, a missing
convergence order.

### Results

Measured with `blood build` of the sources listed in `results.json`: `workspace.blood`,
`fem/` and `plane/src/`, with the direct solver and the parallel PCG merged (SHA-256 of
paths, lengths and contents `c8a3b8f5e5c067bf...`; executable `b86fc8ba79ef1163...`).
A test fails when the sources no longer match the recorded hash. Both reports record
`requested_thread_environment`; this field records the requested settings, not the
active thread count. The previous record from before the reaction-resultant stderr
diagnostics is archived as
[`validation/history/results-71d56cd7.json`](validation/history/results-71d56cd7.json);
its physical indicators are identical outside environment, load and timings. Full
data, hardware and versions are in
[`validation/results.json`](validation/results.json) and
[`../perf/pcg/results/bending-integrated-ny512-t4.json`](../perf/pcg/results/bending-integrated-ny512-t4.json).
All criteria pass.

```sh
make -C plane plane
CATORY_THREADS=1 BLOOD_THREADS=1 python3 -I plane/validation/bending.py --ny 8 16 32 64 128 256 --repeat 3 --json plane/validation/results.json
CATORY_THREADS=4 BLOOD_THREADS=4 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json perf/pcg/results/bending-integrated-ny512-t4.json
```

| ny | dofs | raw u error, relative | order | rigid-removed error (m²) | order | stress error, relative | order |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 306 | 5.119e-02 |  | 1.611e-05 |  | 2.278e-01 |  |
| 16 | 1,122 | 1.524e-02 | 1.75 | 4.222e-06 | 1.93 | 1.176e-01 | 0.95 |
| 32 | 4,290 | 4.419e-03 | 1.79 | 1.069e-06 | 1.98 | 5.936e-02 | 0.99 |
| 64 | 16,770 | 1.257e-03 | 1.81 | 2.680e-07 | 2.00 | 2.977e-02 | 0.996 |
| 128 | 66,306 | 3.523e-04 | 1.83 | 6.706e-08 | 2.00 | 1.490e-02 | 0.999 |
| 256 | 263,682 | 9.764e-05 | 1.85 | 1.677e-08 | 2.00 | 7.450e-03 | 1.000 |

**Measured:** between the two finest meshes the orders are 2.00 for the rigid-removed
error, 1.85 for the raw error and 1.00 for stress. The raw order rises at each refinement.

**Inferred:** 2 and 1 are the usual orders expected from linear triangles on a smooth
solution; this study observes them and proves nothing. The raw error differs from the
rigid-removed one by a rigid motion, which the three point supports determine. Why that
part converges more slowly was not investigated.

Over all meshes the largest values are: reaction 1.0e-09 of the half-edge force,
resultant `Fy` 3.1e-10, moment 7.6e-10 of `M`, printed against recomputed stress 4.5e-14
of the peak stress. Every prescribed displacement is exactly zero. Strain energy rises
from 0.9502 to 0.99995 of the exact value.

| dofs | CG iterations | solver residual | global residual (Python) | wall s, median (min to max) | CPU s | peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 306 | 173 | 3.8e-11 | 3.8e-11  | below 0.01 | below 0.01 | 2.6 |
| 1,122 | 369 | 4.6e-11 | 4.6e-11  | below 0.01 | below 0.01 | 3.0 |
| 4,290 | 763 | 5.0e-11 | 5.0e-11  | 0.05 (0.05 to 0.05) | 0.05 | 5.1 |
| 16,770 | 1,545 | 4.9e-11 | 4.9e-11  | 0.42 (0.41 to 0.43) | 0.42 | 13.6 |
| 66,306 | 3,107 | 5.8e-11 | 5.8e-11  | 4.99 (4.60 to 5.31) | 4.98 | 44.3 |
| 263,682 | 6,239 | 1.3e-10 | 1.3e-10  | 41.09 (40.02 to 45.21) | 41.03 | 159.1 |

On the largest mesh the residual is above the `1e-10` target and below the accepted
`1e-8`. GNU time reports hundredths of a second: "below 0.01" means under its resolution,
not zero.

AMD Ryzen 7 3700X 8-Core Processor, 8 cores and 16 logical CPUs, 30 GiB RAM,
Linux 7.0.0-48-generic x86_64, blood 0.0.22 (#22a8a91f, store vintage #97d9c993), Homebrew clang version 23.1.7,
`--opt 2`, Python 3.15.3. The six-level run requested `CATORY_THREADS=1` and
`BLOOD_THREADS=1`, 3 runs per mesh, byte-identical output. Wall time and peak memory
cover the solver process only: reading the model, solving and writing results.

### Limits of this validation

- One smooth, homogeneous, single-material problem on one structured, uniformly
  diagonal mesh family. It says nothing about distorted meshes, singularities, `nu`
  near 0.5, slender parts or mixed-material costs.
- The machine was shared. Load averages over 1, 5 and 15 minutes were
  5.8, 6.4, 8.5 before and 10.6, 7.8, 8.7 after the six-level run,
  and 10.7, 8.9, 8.8 before and 5.1, 7.2, 8.2 after the combined run.
  These timings do not establish a speedup.
- The combined [256 and 512 run](../perf/pcg/results/bending-integrated-ny512-t4.json) requested
  `CATORY_THREADS=4` and `BLOOD_THREADS=4`, one run per mesh. At 263,682 dofs its
  physical indicators agree with the six-level run. At 1,051,650 dofs (1,051,647
  free) it reached a recomputed relative residual of 4.63e-10 in 12,508 iterations,
  with wall time 192.95 s, CPU time 724.76 s and peak RSS 599.3 MiB. The executable
  and source hashes were the same as in the six-level run at that time. The record
  states requested settings only; it does not establish the active thread count.
- The earlier [four-thread regression](validation/bending-ny512-t4.json)
  reached 1,051,647 free dofs with a recomputed relative residual of 4.63e-10.
  The executable had the same SHA-256 as the six-level run at that time. Its source
  hash differed because of a trailing blank line removed after the large run.
  To repeat from the repository root, build plane and run
  `CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json new.json`.

### Earlier figures

After correcting the geometric cancellation check, we repeated the
[six levels](validation/history/results-4618c4cc.json) and the
[large mesh run](validation/history/bending-ny512-t4-4618c4cc.json) once
each. Both thread settings were explicitly set to 1 and 4 respectively.
The largest mesh gave a relative residual of 4.626e-10 in 12,508 iterations.
Its physical indicators agree with the previous large run below. The single
observation of 228.53 s and 589.6 MiB does not establish a performance trend.

The [six-level bending run](validation/history/results-26605580.json) and
[large mesh run](validation/history/bending-ny512-t4-26605580.json) used
the same solver binary after the reaction correction. The commands requested
one thread for three repetitions and four threads for one pass, respectively.
These historical files do not record thread counts. At 263,682 total dofs,
the physical indicators agree across both runs. Compared with the
[earlier six-level run](validation/history/results-f388ada6.json), the
reported reaction gap changed at rounding scale. Timings and peak memory
also changed, with median peak RSS of 158.9 MiB versus 139.4 MiB on that mesh.
Shared-machine observations do not establish a speedup.

The [coupled study](validation/history/thermoelastic-45030fb1.json) records
the corrected reaction balances for the same plane binary. These studies
use a single material and do not measure mixed-material assembly costs.

The [six-level study before thermal expansion](validation/history/results-8b6b6c4e.json)
gave identical physical indicators on all six meshes.

The [previous integrated run](validation/history/results-2451be83.json) predates the
correction for cancellation of multiple forces at one degree of freedom. All six
meshes gave identical physical results after that correction.

The earlier record, on the sequential engine before the direct and parallel solvers
(source SHA-256 `774b48d60f6e28a1...`), is kept in
[`validation/history/results-774b48d6.json`](validation/history/results-774b48d6.json).
Errors and orders agree to the digits shown. It took 764 iterations at 4,290 dofs, and
its wall medians were 7.38 s and 56.66 s at 66,306 and 263,682 dofs under a load
(11.9 to 14.2). The two series do not measure a speed difference.

## Extension

- **Threads:** the PCG kernels only, opt-in with `CATORY_THREADS`
  ([../perf/pcg/README.md](../perf/pcg/README.md)). Assembly is a sequential loop.
- **3D:** done with 4-node tetrahedra in [`../solid`](../solid/README.md), on the same
  `fem` engine.
