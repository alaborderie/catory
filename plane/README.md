# Catory plane

2D linear isotropic elasticity in **plane stress** (default) or **plane strain**, 3-node triangles (T3), written in Blood.
It also provides small-strain plane-stress von Mises plasticity, local
plane-stress Mazars damage, [isotropic or spectral AT2 fracture](AT2.md), a finite-strain plane-stress compressible
neo-Hookean hyperelastic path, and a small-strain nodal unilateral Coulomb
friction contact path against a horizontal rigid plane on the same T3 mesh and
sparse engine. Independent of the 1D bar at the repository root. The sparse matrix, solver,
rank test and number handling are in `../fem`, shared with `../solid`; `../workspace.blood`
links the three packages.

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
| `plane_strain` | optional, once, no arguments. Selects linear plane strain for the entire mesh. |
| `axisymmetric` | optional, once, no arguments. Selects linear axisymmetric T3 elasticity in `(r, z) = (x, y)`; incompatible with `plane_strain`, `thickness` and the nonlinear/contact/thermal options. |
| `thickness t` | once, `t > 0` (omitted with `axisymmetric`) |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5`; default for every element |
| `material_element id E nu` | optional, once per element; overrides `E` and `nu` for the T3 element `id` |
| `hyperelastic` | optional, once, no arguments; enables the finite-strain plane-stress compressible neo-Hookean path; cannot be combined with `plastic` or `expansion` |
| `expansion alpha T_ref` | optional, once; `alpha` in 1/K, `T_ref` in the same unit as the temperatures; required by `expansion_element` |
| `expansion_element id alpha` | optional, once per element; overrides `alpha` for the T3 element `id` |
| `plastic sy H` | optional, once; enables small-strain plane-stress von Mises plasticity for every element by default, `sy > 0` Pa, `H >= 0` Pa |
| `plastic_element id sy H` | optional, once per element; overrides `sy` and `H` for the T3 element `id`; requires a `plastic` line |
| `at2 Gc ell eta` | [Isotropic AT2 fracture](AT2.md), Gc > 0 in J/m², ell > 0 in m, 0 < eta < 1 |
| `at2_spectral Gc ell eta` | [Spectral AT2 fracture](AT2.md), same parameters as `at2`, requires 0 ≤ ν < 0.5 in every element. Choose one AT2 law. |
| `at2_platen NODE UY` | [Frictionless upper stop](AT2.md#unilateral-loading) for spectral AT2. At fraction f, vertical displacement ≤ f UY (m). |
| `at2_stability` | optional, once, no argument; [stability check and branch switch](#spectral-at2-stability-control) for spectral AT2. |
| `at2_crack NODE` | optional fully damaged seed, once per node, requires either AT2 law |
| `mazars K0 AT BT AC BC` | optional, once; enables local plane-stress Mazars damage for every element, `K0 > 0`, `AT, BT, AC, BC >= 0`; `AC` may exceed 1; cannot be combined with `plastic`, `hyperelastic`, `expansion` or `friction` |
| `friction NODE GAP_M MU` | optional, once per node; nodal unilateral Coulomb contact against the horizontal rigid plane at `y = y_node - GAP_M`, `GAP_M >= 0`, `MU >= 0`; enables the friction contact path |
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
`plastic_element` applies the same law to every element. With no nonlinear directive the
mechanical response is linear elastic. With `plastic`, each element has one accepted
history (three plastic-strain Voigt components and accumulated plastic strain
`p`), kept across fractions. At fraction `v` every nodal force and prescribed
displacement is multiplied by `v`; temperatures and thermal strains keep their
full value at every fraction. Without `fractions` there is one solve at
fraction 1.

With `mazars`, each T3 element carries one accepted scalar history
`kappa = max(equivalent strain)` (see the method below) and uses the global
`material` or per-element `material_element` `E` and `nu`. `AT, BT` are the
tension branch parameters and `AC, BC` the compression branch parameters;
`AC > 1` is accepted and damage values are bounded to `[0, 1]`. `fractions`
drives a displacement and/or force history: at fraction `v` every nodal force
and every prescribed displacement is multiplied by `v`; temperatures are
unavailable because `mazars` cannot be combined with `expansion`. Without
`fractions` there is one fraction at `v = 1`. Trial states always start from
the last accepted history; accepted `kappa` and stress are written back only
after a fraction converges, validates and passes the equilibrium check.
`mazars` is incompatible with `plastic`, `hyperelastic`, `expansion` and
`friction`.

With `expansion`, each element carries the isotropic thermal strain
`alpha_i * (mean(T) - T_ref)`, where `mean(T)` is the average of its three nodal
temperatures and `alpha_i` is its `expansion_element` value or the global
`alpha`. Each T3 element uses its own `E_i`, `nu_i` and `alpha_i` for stiffness,
stress, thermal equivalent forces and reactions. Temperatures and `T_ref` may use K
or degC as long as they share the same unit; only differences enter. Without
`expansion` and `temperature` the model is purely mechanical. Without overrides
the homogeneous model is unchanged.

With `hyperelastic`, each T3 element uses the finite-strain total-Lagrangian
compressible neo-Hookean law below, with its own `E` and `nu` (global `material`
or `material_element`). It is refused together with `plastic` or `expansion`;
thermal strains and plastic history are outside this increment. `fractions`
still scales every nodal force and prescribed displacement by `v`; each fraction
starts from the previous accepted displacement, Newton corrects trial states,
and accepted states are committed only after convergence and validation. A
zero-target fraction (all forces and prescribed displacements zero) returns
exactly to the stress-free reference displacement `u = 0`. Without `fractions`
the hyperelastic model is solved in one fraction at `v = 1`.

With `friction`, the model is small-strain plane-stress elasticity on T3 with
one or more nodal candidate contacts. Each `friction NODE GAP_M MU` names a
1-based node, its initial normal clearance `GAP_M` in metres and its Coulomb
coefficient `MU`. The immutable horizontal rigid plane has normal `+y`; the
non-penetration condition at node `i` is `uy_i >= -GAP_M`, the contact plane
lies at `y = y_node - GAP_M`, and the contact reaction on the body is the pair
`(T, N)` with `N >= 0` in `+y` and tangential effort `T` along `x` satisfying
`|T| <= MU N`. If all friction nodes share one horizontal plane at `y = 0`,
set `GAP_M = y_node`. The friction path is refused together with `hyperelastic`,
`plastic` or `expansion`; a friction node may not also carry a `fix` on either
dof, at most 128 friction nodes are accepted, and the structure must still be
restrained independently of the contacts by the ordinary `fix` statements
(the existing support rank check runs before contact). Without `fractions`
there is one friction solve at fraction 1; with `fractions` every nodal force
and prescribed displacement is scaled by `v`, temperatures are unavailable,
and each fraction starts from the previously accepted tangential position and
contact status. Contact state is committed only after the fraction is solved,
validated and equilibrium-checked.

Distributed loads must be converted to nodal forces by the user. For a uniform
traction on a straight T3 edge, each end node gets `traction * length * t / 2`.
Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Linear plane strain

Add a single `plane_strain` line to impose zero total out-of-plane strains
(`ezz = gxz = gyz = 0`). The slice depth `thickness` scales stiffness, reactions
for prescribed displacements and elastic energy. Applied forces are totals for
that depth. Both solvers support per-element material and expansion overrides,
nodal temperatures and linear `fractions`. The final fraction supplies the
reported state. Combining this directive with `plastic`, `plastic_element`,
`hyperelastic`, `mazars`, `at2`, `at2_spectral`, `at2_crack`, `at2_platen` or
`friction` is an input error.

For each element let `eps = alpha * (mean(T) - T_ref)` (zero without expansion),
`mu = E / (2 (1 + nu))`, `K = E / (3 (1 - 2 nu))` and
`lambda = E nu / ((1 + nu) (1 - 2 nu))`. The thermal multiplier for equivalent
nodal forces and normal stresses is `1 / (1 - 2 nu)`. With engineering shear
`gxy`, the stresses, 3D von Mises invariant and elastic energy density are

```
szz = lambda (exx + eyy) - E eps / (1 - 2 nu)
sxx = szz + 2 mu exx      syy = szz + 2 mu eyy      sxy = mu gxy
vm² = ((sxx - syy)² + (syy - szz)² + (szz - sxx)²) / 2 + 3 sxy²
W = K (exx + eyy - 3 eps)² / 2
    + mu (((exx - eyy)² + eyy² + exx²) / 3 + gxy² / 2)
```

The solver sums `W * area * thickness` over the mesh in joules. This equals
half the stress contracted with the elastic strain, including the axial term
`-szz eps` inside that contraction. Even a slice free to expand in both in-plane
directions retains `szz = -E eps` and `W = E eps² / 2` under uniform heating
of a homogeneous material.

### Volumetric locking

As `nu` approaches 0.5, the bulk modulus grows without bound. Linear T3
elements have constant strain and enforce near-zero elastic volume change
separately in every triangle. This can constrain the displacement field too
strongly, making the mesh artificially stiff and underestimating deflections.
A small solver residual cannot detect this error. Check mesh convergence against
an analytical or mixed-formulation reference. For nearly incompressible
materials consider a mixed displacement-pressure element, which this solver
does not provide.

## Linear axisymmetric elasticity

Add a single `axisymmetric` line and omit `thickness`. Coordinates are `(r, z)` =
`(x, y)`; every node must satisfy `r >= 0` and every element must have a strictly
positive centroid radius `r_c` safely above zero. The T3 formulation uses three
interior Gauss points, the isotropic 3D constitutive matrix in
`(eps_rr, eps_zz, eps_tt, gamma_rz)` with `eps_tt = u_r / r`, and integrates
stiffness, loads, reactions and stresses over `2 pi` radians. Nodal forces and
reactions are total ring forces in N. `plane_strain`, `thickness`, `plastic`,
`plastic_element`, `mazars`, `at2`, `at2_spectral`, `at2_crack`, `at2_platen`,
`hyperelastic`, `friction` and `expansion` are refused together with
`axisymmetric`. The only zero-strain motion of an axisymmetric body is a uniform
axial translation, so the support check requires every connected part group to
have at least one fixed `z` dof. The output uses `# hypothesis axisymmetric`,
the node columns `r_m z_m ur_m uz_m rr_N rz_N`, the element header
`# element id srr_Pa szz_Pa stt_Pa srz_Pa von_mises_Pa` (stresses at `r_c`),
and `# equilibrium sum_fr_N ... sum_fz_N ...`; `sum_fz_N` closes to zero while
`sum_fr_N` equals the integrated hoop-stress resultant `integral sigma_tt/r dV`.

## Output

Text on stdout, one record per line. The default format follows. `#` lines carry diagnostics and column names.

```
# catory plane: nodes N elements E dofs D
# dofs total D free M
# solver cg jacobi iterations I relative_residual R
# equilibrium sum_fx_N FX sum_fy_N FY sum_mz_Nm MZ
node id x_m y_m ux_m uy_m rx_N ry_N
element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa
```

With `plane_strain`, two additional lines follow `# equilibrium` and precede the
unchanged node table. The element table includes the axial stress.

```
# hypothesis plane_strain
# energy elastic_J U
# node id x_m y_m ux_m uy_m rx_N ry_N
node id x y ux uy rx ry
# element id sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa
element id sxx syy szz sxy vm
```

`free` counts the dofs without a `fix`. `rx`, `ry` are computed physically from
the element stresses and external forces: the sum of each element's internal
nodal force from its constant stress minus the applied nodal force. On an exact
assembly this equals `K u - f` (where `f` is the applied force plus the equivalent
thermal nodal force): the support reaction on a fixed dof, the force residual
(near zero) on a free one. Reactions and resultants therefore do not depend on
the assembled CSR. In the default plane-stress linear, thermal, plastic and friction paths stresses are constant
per element, corrected for thermal strain, `sigma = D (epsilon(u) - alpha (T - T_ref) I)`,
with `szz = sxz = syz = 0` (the friction path has no thermal strain). In the `hyperelastic` path the same `element` record
prints the **plane-stress Cauchy stress** `(sxx, syy, sxy)` and its von Mises
equivalent; reactions are still computed from the nominal stress `P2` in the
reference configuration, so they remain the physical nodal forces conjugate to
the total-Lagrangian displacement. `sum_fx`, `sum_fy`, `sum_mz` are the resultants
of applied forces and support reactions; for the hyperelastic path the moment is
taken about the origin in the **current** nodal positions `X + u`, which is the
spatial moment equilibrium consistent with symmetric Cauchy stress. The thermal
equivalent nodal forces are self-equilibrated per element and do not change them.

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
# fraction V: hyperelastic energy_J U min_J Jmin max_J Jmax min_thickness Tmin max_thickness Tmax
```

The `hyperelastic` energy line is emitted only by the hyperelastic path, once
per accepted fraction: total stored energy `U` in J (reference volume times the
per-element energy density), and the minimum and maximum three-dimensional
determinant `J` and thickness stretch `t = F_zz` over the elements. With
`mazars`, per-fraction and per-element history is emitted on stderr in a
parseable format keyed by the 1-based fraction `STEP` (which disambiguates
repeated fraction values):

```
# fraction V: mazars step S iteration K residual_norm R
# fraction V: mazars step S element E kappa K damage D eps_eq EE alpha_t AT alpha_c AC d_t DT d_c DC
# fraction V: mazars step S iterations N accepted_residual_norm R sum_rx_N FX sum_fy_N FY
```

The element records report the accepted irreversible scalar history `kappa`,
the combined damage `D` and its tension/compression branches `d_t`, `d_c`,
equivalent strain, and weights `alpha_t`, `alpha_c`. The summary lines end with
the reaction resultants `sum_rx_N` and `sum_fy_N`. They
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

With `friction`, per-step diagnostics go to stderr in an additional parseable
format; the integer `STEP` is 1-based in the `fractions` sequence and
disambiguates repeated fraction values:

```
# fraction V: friction step STEP node ID status open|stick|slip_pos|slip_neg normal_N N tangential_N T clearance_M C slip_M S dissipation_J D clearance_tol_M C_TOL
# fraction V: contact step STEP active_set_iterations K accepted_residual_norm R sum_rx_N FX sum_fy_N FY
# fraction V: friction step STEP active A open O stick S slip P dissipation_J D cumulative_dissipation_J CD max_penetration_M P max_slip_M L
```

`normal_N` is the normal contact reaction `N >= 0` on the body in `+y`,
`tangential_N` is the signed tangential effort `T` in `+x`, `clearance_M` is
`GAP_M + uy`, `slip_M` is the signed tangential increment `ux - ux_previous`
(`0` when open or sticking), and `dissipation_J` is `-T * slip_M` (`0` when
open or sticking). The local acceptance tolerance `clearance_tol_M` bounds
penetration for open nodes and absolute clearance for active nodes at each
fraction. The status labels are `open` (`N = T = 0`), `stick`
(`clearance = 0`, `slip_M = 0`, `|T| <= MU N`), `slip_pos` (positive signed
slip with `T = -MU N`), and `slip_neg` (negative signed slip with `T = +MU N`).
The summary counts split the active contacts into stick and slip and report
the non-decreasing cumulative dissipation. For friction the `# solver` line
reports the final fraction's active-set iteration count and accepted residual
norm (the larger of the final linear residual and normalized contact-condition
residuals); contact forces are external nodal loads in the final equilibrium
and balance checks, so free contact nodes print near-zero `rx, ry` and the
contact `(T, N)` values live in the diagnostics above.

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
- In plane stress with `expansion`, the element-average isotropic thermal strain uses the local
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
- **Supports that share a translation** (linear paths, plane and axisymmetric; only
  along `z` for the latter). A translation common to all the supports of a body along
  an axis strains nothing, but it would inflate the right-hand side and take digits of
  `u` away from the strains. It is the prescribed value nearest zero when all have one
  sign, else zero, rounded toward zero to a multiple of the unit in the last place of
  the largest of them, so that subtracting it from each support is exact. It is taken
  from the supports as written and subtracted before any load fraction, which then
  scales what is left: scaling first would round a small stretch away next to a large
  translation. When it is not zero, the model is solved in place, with it subtracted,
  and its fraction is added back to `ux, uy` only. Stresses, reactions and the solver
  line come from the in-place field, so they are not reproducible from the printed
  displacements, which f64 cannot hold finely enough. When the solve in place fails,
  the model is refused: solved as given, the translation would hide the response of
  any body behind it and could print a zero stress. This also refuses a model whose
  displacement relative to its supports leaves the f64 range, even if the displacement
  itself would not. A shared rigid rotation is not
  removed. Nor is anything removed along an axis where the supports of a body include
  zero or both signs, even from a part that only shares a support with the rest: a unit
  triangle held at `x = 1` with a load of `2^-58` (`E = 2`, `nu = 0`), joined at one
  support to a triangle with a support at `-3`, exits 0 with a zero stress instead of
  `2^-57`. Where it is removed, the result is that of the same model with its
  supports brought back near zero, with the accuracy of that model and no better. The
  accepted residual is relative to the loads of each component of linked free dofs,
  not of a whole body (see "Free dofs linked by" below), equivalent thermal forces
  included, so a stress far below those that the loads, or a fully restrained thermal
  strain, would cause in its component is not certified, with or without a
  translation. The nonlinear paths are unchanged.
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

### Local plane-stress Mazars damage

- **Constitutive kernel** (`src/mazars.blood`). Small-strain isotropic scalar
  damage on plane-stress T3 elements. The undamaged effective stress is
  `sigma_eff = D_e eps` with the plane-stress elasticity matrix `D_e` of the
  element's `E` and `nu`. Plane stress supplies the out-of-plane strain
  `ezz = -nu/(1-nu) (exx + eyy)`, so the three principal strains
  `eps_1, eps_2, eps_3` include `ezz`. The equivalent strain is the Mazars norm
  of their positive parts:
  `eps_eq = sqrt(sum_i <eps_i>_+^2)`.
  The strain calculation accumulates corrections for rounded displacement
  differences, gradient products and sums. Each trial includes the low
  parts of fraction-scaled prescribed displacements in the edge jumps.
  Printed displacements remain rounded to f64. Subtracting them after a
  large common translation can lose strain retained by the solver. If a nontrivial fraction produces
  a nonzero prescribed product below `1e-290` in magnitude or underflows
  to zero, the solver rejects the step. If the estimated roundoff spans
  the damage threshold, a computed zero near the tensile boundary requires
  exact gradient identities and no detected loss in the displacement terms.
  Before computing principal strains, the solver scales the numerator
  and element length together by a power of two. This avoids overflow
  or underflow of the determinant under changes of length scale.
  An unresolved ratio of tensor components can still cause rejection. When damage is active, a positive equivalent strain
  within the rounding scale of the gradient sum is rejected.
  Before updating the history, the solver evaluates both retained
  stiffness fractions at the ends of the estimated strain rounding
  interval. It rejects a relative change above `1e-9` on either branch.
  Very steep laws can therefore be refused even at the exact threshold.
  The single scalar history variable is irreversible,
  `kappa = max(previous kappa, eps_eq)`, stored per element and initialized to
  zero. It never decreases when the load is removed.
- **Damage branches.** For `kappa > K0`, with `K0 > 0` the threshold and
  `A, B >= 0` each branch is the classical form
  `D(kappa) = 1 - (1 - A) K0/kappa - A exp(-B (kappa - K0))`, with
  `D_t(kappa)` using `AT, BT` and `D_c(kappa)` using `AC, BC`; below threshold
  both branches are zero only while the historical maximum stays at or
  below the threshold. Unloading below it can retain damage. The compression parameter `AC` may exceed
  one (`1.34, 2537` is a common set). In that domain the raw formula can become
  slightly negative near `K0` or exceed one at large `kappa`, so each branch is
  clamped to the physical interval `[0, 1]`, all exponentials are evaluated
  without overflow, and non-finite values are rejected with a range
  diagnostic. The solver combines retained stiffness fractions directly to
  avoid cancellation near failure. If terms of opposite sign make the
  retained stiffness numerically unresolved, the step is rejected.
  Reported damage may round to one while
  the remaining stiffness is still positive. A zero retained fraction in
  every active branch gives zero stress and zero secant stiffness.
  Before accepting a step with fully broken triangles, the solver checks
  the supports again on the remaining mesh, even at zero residual. A free
  displacement at a detached node or an unconstrained rigid motion causes
  rejection. Detached nodes with both components prescribed are allowed.
- **Weights and beta = 1.** The effective stress is split in its principal
  basis into positive and negative parts, `sigma_i^+ = <sigma_i>_+` and
  `sigma_i^- = -<-sigma_i>_+` (the out-of-plane principal stress is zero).
  The solver diagonalises the effective stress tensor independently of
  the strain tensor. A small shear can create a compressive principal
  stress proportional to the square of the shear, even at zero transverse
  stress. The normal components are combined before division by the
  element size to preserve exact lateral cancellation. When a principal stress is
  close to zero, the solver estimates how much an uncertain sign could
  change the combined stiffness, even if the computed stress vanished.
  A relative change above `1e-9` causes rejection unless exact gradient
  and stress identities establish a zero determinant. This applies even
  if both branches retain positive stiffness.
  The sign check estimates rounding before cancellation in the strain
  gradients using displacement differences on all three edges. This
  conservative check can reject a small real stiffness on a thin triangle.
  The 3D compliance strains caused by each part are
  `eps_i^t = ((1+nu) sigma_i^+ - nu sum_j sigma_j^+)/E` and
  `eps_i^c = ((1+nu) sigma_i^- - nu sum_j sigma_j^-)/E`. With
  `r_i = <eps_i>_+ / eps_eq`, the weights are
  `alpha_t = sum_i (eps_i^t / eps_eq) r_i` and
  `alpha_c = sum_i (eps_i^c / eps_eq) r_i`; their exact sum is one (because
  `eps_i = eps_i^t + eps_i^c`). They are clipped to `[0, 1]` and normalised to
  sum to one to secure roundoff at the boundaries. At `eps_eq = 0` both weights
  and the current damage are zero while `kappa` is retained. With `beta = 1`
  (the shear exponent fixed to one), `D = alpha_t D_t(kappa) + alpha_c D_c(kappa)`
  and the stress is `sigma = (1 - D) D_e eps`. The printed element stress is
  the damaged in-plane stress and its von Mises equivalent. Both damage
  branches remain zero while `kappa <= K0`. After the threshold has been
  exceeded, unloading to a positive equivalent strain below `K0` can
  retain damage.
- **CLI and load path.** The statement is `mazars K0 AT BT AC BC` (see the
  model table). Every configured `fractions` value scales nodal forces and
  prescribed displacements; without `fractions` one fraction at `v = 1` is
  solved. Each fraction starts with a linear elastic predictor displacement,
  then runs a bounded global secant iteration: evaluate all trial states from
  the last accepted `kappa`, verify the true free residual, assemble the secant
  stiffness `(1 - D) D_e`, solve the correction with the existing PCG or
  `--direct` engine, and backtrack at most 40 step lengths on the free residual
  merit. At most 100 secant corrections are allowed per fraction. Acceptance
  checks every free degree of freedom with the same per-dof relative target
  `1e-14` of its initial imbalance and rounding floor `1.5e-13` of its force
  terms as the other nonlinear paths; after a demonstrated stall, only
  force-free dofs within their own strain/stress rounding scale may be
  accepted. The reported `accepted_residual_norm` is the worst connected
  component residual relative to the larger of its initial residual and its
  force-term norm. Trial states never mutate accepted history; every converged
  candidate passes `mazars_validate` (finiteness, non-decreasing `kappa`,
  physical damage and weight bounds, branch laws, damaged elasticity and
  secant stiffness) before `kappa` is committed. Final stresses, reactions,
  resultants and moment are recomputed from the damaged element stresses and
  the fraction-scaled external forces. A zero target returns `u = 0` while
  preserving `kappa`. Non-convergence, a singular secant system or a failed
  range check exits 1 with empty stdout and a diagnostic naming the fraction
  and iteration. Per-step and per-element history is written to stderr in the
  parseable `mazars step` format above. The example
  `examples/mazars_strip.txt` drives a tension, unloading, zero-load and
  reloading cycle with `./build/plane examples/mazars_strip.txt`.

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
  at the resolution of binary64 by one of two bounds. The first covers
  the evaluation: the dof is force-free and at or below the rounding
  scale of its own strain and stress evaluation. The second covers the
  storage of `u`: the dof is at or below `eps/2 * sum_j |K_ij| |u_j|`,
  with `K` the consistent tangent, `j` over the free dofs and
  `eps = 2^-52`. A displacement is stored to within `eps/2 * |u_j|`, so
  even the correctly rounded solution can carry that residual, and a
  Newton correction below it is rounded away. On fine meshes it exceeds
  the `1.5e-13` force-term floor, and it can exceed the evaluation scale,
  which depends on displacement differences and not on `u` itself. The second
  bound applies only if the residual is also at most `1e-8` of the force
  through the node: the larger, over its two axes, of the summed absolute
  element forces, and never more than the dof's own load when it has one.
  The scale is local, so a large load elsewhere in the body does not excuse
  a weak response that the displacements cannot resolve. It does not
  certify a response `1e-8` times smaller than another force through the
  same node. When every load and prescribed displacement is back to zero,
  the largest force the node held at an accepted fraction counts too,
  because a full unloading leaves nothing else to compare with. A dof above both bounds
  keeps the primary requirement and the run fails. The
  stress noise is `16 eps E/(1-nu) * (sum_i (|gx_i| + |gy_i|))
  * (max_i |u_i - u_0| / size)` with the dimensionless size-scaled T3
  gradients and corner-0 displacement differences, and the nodal force
  noise multiplies it by `thickness * (area / size^2) * size`
  times `(|gx_i| + |gy_i|)` at each corner. It is a roundoff scale in
  newtons, not a material tolerance, invariant under a coherent unit
  change such as m/Pa to mm/MPa with forces unchanged, and independent of
  another dof's load. `judge_free` does not use it: primary acceptance
  stays per dof against its target and force terms. During the line
  search, `step_improves` uses component noise norms as a floor for any
  unconverged component, including components containing loaded dofs,
  but noise alone cannot justify an unchanged iterate. The storage bound
  is used only by `stalled_at_noise`, after a stall, so it does not change
  which steps the line search takes. The reported
  residual norm stays per connected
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

### Nonlinear plane-stress hyperelasticity (finite strain)

- **Energy and law** (`src/hyperelastic.blood`). Compressible neo-Hookean
  hyperelasticity in a total-Lagrangian formulation, written per unit reference
  volume with Lamé parameters
  `mu = E / (2 (1 + nu))` and `lambda = E nu / ((1 + nu)(1 - 2 nu))`:

  ```
  W(F) = mu/2 (F:F - 3) - mu ln J + lambda/2 (ln J)^2,   J = det F > 0
  P(F) = dW/dF = mu F + (lambda ln J - mu) F^{-T}
  ```

  `F` is the three-dimensional deformation gradient. The in-plane block is
  `F2 = I + grad(u)` on each T3 element with reference gradients
  `dN/dX`; the thickness stretch `t = F_zz > 0` is eliminated locally from the
  plane-stress condition `P_zz = 0`:

  ```
  mu t^2 + lambda ln(J2 t) - mu = 0,    J2 = det F2 > 0.
  ```

  The positive stable root (`dP_zz/dt > 0`) is found in `u = ln t` by a
  bracketed Newton/bisection iteration capped at 80 steps and `1e-14` relative
  residual. For `lambda = 0`, `t = 1`; for `lambda < 0` (negative Poisson ratio)
  the solver divides the equation by `mu` and brackets the stable branch
  above the turning point `t^2 = -nu/(1-2 nu)`. It rejects both a positive
  minimum and a minimum whose sign is uncertain at binary64 precision.
  Near the turning point a small residual alone can hide a large error in
  the thickness. The solver also requires a positive slope and checks that
  the absolute residual plus a roundoff estimate (32 machine epsilons
  times the scale of the terms), divided by the slope in `u`, is at most
  `1e-10`. This estimate can exclude a valid root close to the minimum.
  The exact plane-stress energy density is the three-dimensional `W`
  evaluated at `(F2, t(F2))`, i.e. `W2(F2) = W(F2, t(F2))`; its derivative is
  the in-plane nominal stress `P2 = mu F2 + q F2^{-T}`, with
  `q = lambda ln(J2 t) - mu` (at the root `q = -mu t^2`). Every element candidate
  carries its positive thickness stretch, positive `J = J2 t`, and stored energy
  density in J/m^3. Non-finite values, `J <= 0`, or a failed thickness solve fail
  the evaluation; during Newton this rejects the trial and backtracks the line
  search, and a prescribed state with `J <= 0` fails cleanly with status 1 and
  an empty stdout.
  Before forming the displacement gradient, the solver independently
  checks that the two deformed edges retain the reference orientation.
  Reference edge components and displacement differences are divided
  by the same element size. For each resulting component let
  `s = abs(reference) + abs(displacement difference)`. The signed double
  area, oriented as in the reference triangle, must exceed
  `32 eps (s1x s2y + s1y s2x) + min_normal` in these scaled coordinates.
  This conservative check can reject a nearly collapsed positive element
  when the sign is uncertain at binary64 precision.
  The solver also sums the coordinate and displacement differences
  with compensation before scaling each deformed edge. It compares
  the resulting area ratio with `det(I + H)`. A relative discrepancy
  plus estimated area roundoff above `1e-10` rejects the trial, even
  if both determinants are positive. Below that limit the estimate
  contributes to the uncertainty of the auxetic thickness minimum
  and root. This can exclude severely distorted triangles.
  A stable thickness root only gives a local minimum with respect to
  thickness. For negative Poisson ratios the volumetric term can make
  the stored energy negative under biaxial compression. The solver
  reports this signed value. It does not imply global material stability.
  For `x = ln J2`, `y = 2 ln t` and both magnitudes at most 1/8, the
  auxetic calculation combines the quadratic logarithmic terms as
  `mu (x-y)^2/6 + E (x+y/2)^2/[6 (1-2 nu)]` and evaluates the remaining
  exponential series from cubic order. This avoids subtracting two
  large terms as `nu` approaches -1.
  Even after this rearrangement, signed terms can nearly cancel within
  one triangle or across materials. At each converged fraction the solver
  integrates the magnitudes of the separate energy contributions to
  obtain a scale `S`. For `S > 0` it refuses to report a total `U` when
  `abs(U) <= (32 eps / 1e-8) S`. This roundoff screen targets eight
  digits of relative accuracy and is not a rigorous error bound. It can
  reject a genuine zero from cancellation. An unstressed state with
  `S = 0` remains valid.

  A resolved energy can still have a poorly resolved derivative. For
  negative Poisson ratios the solver separately checks the largest
  absolute Cauchy stress component at each trial point. In the small
  increment branch it estimates the rounding scale from the squared
  determinant and thickness increments and their correction terms.
  Outside that branch it uses `mu t^2 / J`. If the stress magnitude
  is at most `32 eps / 1e-8` times this nonzero scale, the trial fails
  with `unresolved auxetic stress cancellation`. This conservative
  check can reject a nearly stress-free compression. It does not bound
  the relative error of an individual component near zero.

  For small strains the solver keeps the displacement gradient separately
  from the identity. With `x = J2 - 1` and `u = ln t`, the energy uses
  `F2:F2 - 2 J2 = (F11 - F22)^2 + (F12 + F21)^2` and evaluates the
  remainders `x - ln(1+x)` and `exp(2u) - 1 - 2u` by series near zero.
  This preserves the quadratic energy even when the shear squared is
  smaller than the spacing of floating-point numbers at one.
  For the displacement gradient `H`, the solver computes
  `J2 - 1 = H11 + H22 + H11 H22 - H12 H21`. It retains the rounding
  errors of both products by Dekker splitting and accumulates the six
  terms with TwoSum. This preserves small strains when the rotation
  is large and the individual terms nearly cancel. The sign check uses
  the same expansion with the constant one added before rounding to
  obtain `J2`. Each component of `H` is a ratio of signed triangle
  determinants. The solver accumulates all six products and their
  rounding residuals before division. The solver selects the
  nearest multiple of a quarter turn `R` to `F2` in Frobenius norm.
  It forms `R^T F2 - I` with the identity shift in the numerators
  before division. This preserves a small shear even when a diagonal
  entry of the original displacement gradient rounds to -1. Energy
  stays invariant. On return to the original frame the solver rotates
  nominal stress on its spatial index and Cauchy stress and the
  material tangent on both spatial indices.
  For near-rigid oblique rotations it also checks the area increment
  `J2 - 1` and the distortion pair `(F11 - F22, F12 + F21)` using
  sums of signed minors before division. This check applies when
  `|J2 - 1| < 0.01` from the edges and all three measures in the
  quarter-turn frame are smaller than `0.01 |F21 - F12|` there.
  If a discrepancy exceeds eight machine epsilons times the largest
  measure, the solver uses the polar decomposition `F2 = R U`.
  It rotates the distortion pair back by `R^T` and recovers the
  mean stretch from `(trace(U)/2)^2 = J2 + ((F11-F22)^2 + (F12+F21)^2)/4`,
  rationalizing the subtraction of one. This avoids assigning strain
  energy to an exact 3-4-5 rotation on a triangle of side five.
  Final gradient components still use binary64.
  For a nonzero fraction and a nonzero prescribed displacement or
  applied force, the scaled target must be finite and in the normal
  binary64 range. This conservative check rejects even exactly
  representable subnormal targets. Zero fractions and zero input
  components remain valid. For each triangle edge with both endpoints
  prescribed along the same axis, the solver checks the difference of
  the two rounded targets against the scaled input difference. It sums
  the products and their rounding errors together and rejects a relative
  discrepancy above `1e-10` before Newton. This can exclude large common
  translations that leave too few significant bits for the edge motion.
  The edge check only covers prescribed pairs. Before accepting a
  fraction the solver also estimates the stress error at the converged
  state. For each axis, it computes the range of the three nodal
  scaling errors from compensated pairwise differences, assigning
  zero scaling error to free components. Half that range times the
  sum of absolute shape gradients bounds the gradient perturbation.
  The absolute consistent tangent maps this bound to a first-order
  estimate for each nominal stress component. The solver rejects an
  estimate above `1e-8` times the largest absolute nominal stress.
  This conservative local test can reject a nearly rigid motion. It
  does not estimate errors in the Newton solution itself.
  A nonzero gradient component below the normal range is also rejected.
  Products and sums retain a separate binary exponent through integration
  over the reference volume. A nonzero total that rounds to zero or
  overflows at conversion to binary64 causes the fraction to fail.
  The nominal stress calculation keeps a separate exponent across
  the full range of `J2`, through multiplication by the shear modulus
  and division by `J2`. For example, with `F11 = F22 = 1`,
  `F12 = -F21 = s` and `nu = 0`, the nominal shear stress is
  `mu s^3 / (1 + s^2)` even if the cube alone rounds to zero.
  The products retain the identity and the displacement gradient as
  separate terms. The nominal stress also includes the rounding residual
  of the determinant increment. With `h = s^2 / 2` and `F11 = 1 - h`
  in the same example, `P11 = -mu h^2 / (1 + h)` even when adding
  the identity would round `F11` to one.
  For `z = t^2 - 1` with both `abs(z)` and `abs(J2 - 1)` at most 1/8,
  the solver refines the stresses with one Newton correction to
  `(1 - 2 nu) z + 2 nu ln(J2) + nu ln(1 + z) = 0`. It sums the linear
  terms separately from the quadratic logarithm remainders. This retains
  the stress when the linear Poisson contribution cancels. The correction
  is kept separate from the rounded root in both stress measures.
  When `t^2 < 1/2`, the solver retains `-1` and `t^2` separately in
  both stress measures. This prevents a very small thickness stretch
  from disappearing in `t^2 - 1`. The independent check on `P_zz`
  can still reject extreme thinning because division by `t` amplifies
  the residual of the thickness equation.
  Before assembly, the solver checks the plane-stress identity
  `D(P) = mu (1 + t^3/J) D(F2)` with `D(M) = (M11-M22, M12+M21)`
  and `J = t J2`. It computes both components of `D(F2)` from sums
  of nodal minors before division. A discrepancy above `1e-8` times
  the largest absolute nominal stress rejects the trial. Near
  `nu = -1`, rounding two almost equal diagonal increments to the same
  value can otherwise suppress a substantial stress difference.
  Newton assembly and reaction recovery use the same nominal force
  products. They keep the binary exponent separate through multiplication
  by thickness, area, length and shape gradients, nodal accumulation
  and subtraction of the external load. A nonzero free residual below
  the normal binary64 range stops the solve before convergence testing.
  The final stresses, thickness and reported determinant use binary64.
  The solver rejects a nonzero reduced nominal component
  whose stress magnitude is below 2.5e-316 Pa (insufficient relative
  precision), and a subnormal or zero determinant increment when a
  nonzero quadratic product also enters the subnormal range. Even if
  the reference volume would amplify the result, these cases produce
  a range error and no solution.
- **Cauchy stress and reactions.** The printed element stress is the plane-stress
  Cauchy stress

  ```
  sigma = (1/J) P F^T = (mu F2 F2^T + q I) / J,
  ```

  with `sigma_zz = 0` at the plane-stress root. The solver expands
  `F2 F2^T - t^2 I` in the displacement gradient and sums the products
  with their rounding residuals. The von Mises equivalent uses
  the plane-stress invariant `sqrt(sxx^2 - sxx syy + syy^2 + 3 sxy^2)`. The
  internal nodal force is the total-Lagrangian virtual work
  `f_int = integral_Omega P2 : grad(N) dV_ref`, using both off-diagonal nominal
  components (they are not assumed equal). Reactions, force resultants and the
  spatial moment about the origin in the current configuration `X + u` are
  recomputed from the accepted nominal stresses independently of the assembled
  tangent, with the same wide-range arithmetic and rounding-floor closure test as
  the other paths. The element reference volume for diagnostics is
  `thickness * area_ref`.
- **Consistent condensed tangent.** Differentiating the plane-stress constraint
  gives `dt/dF2 = -A_{33 kL} / A_{3333}`; the in-plane tangent is the Schur
  complement of the thickness degree of freedom from the three-dimensional
  tangent:

  ```
  A_{iJ kL} = mu delta_ik delta_JL - q (F2^{-T})_{iL} (F2^{-T})_{kJ}
              + lambda (F2^{-T})_{iJ} (F2^{-T})_{kL}
  A2_{iJ kL} = A_{iJ kL} - (lambda^2 / (mu t^2 + lambda - q))
                            (F2^{-T})_{iJ} (F2^{-T})_{kL}
  ```

  in the component order `(F11, F12, F21, F22)`. It reduces to the plane-stress
  elastic matrix at `F2 = I, t = 1` and is verified against central finite
  differences of `P2` (and `P2` against finite differences of `W2`) in the Blood
  unit tests. The element tangent is assembled into the existing sparse CSR
  matrix normalized by `E_ref`, scaled by `E_ref t` as in the linear and plastic
  paths, and solved with the existing PCG/Jacobi, sparse LDLᵀ direct solver and
  optional CPU threading (`CATORY_THREADS`); assembly remains sequential.
- **Newton and states.** Each fraction starts from the previous accepted
  displacement, applies the fraction-scaled forces and prescribed values, and
  runs bounded Newton-Raphson: at most 50 corrections per fraction, each solved
  with the consistent tangent, followed by a backtracking line search of at
  most 40 admissible step lengths. Trial states never mutate the accepted
  hyperelastic states; every converged candidate is checked by
  `hyperelastic_validate` (finite state, positive `J` and thickness, `P_zz`
  and the thickness equation within tolerance, finite tangent) before the
  accepted states and output stresses are written. The per-dof residual
  acceptance, component norms, roundoff floors and failure diagnostics follow
  the same design as the small-strain nonlinear solver. Failures exit 1 with no
  stdout and name the fraction and Newton iteration; a zero-target fraction
  returns the reference state `u = 0`, `t = J = 1`, zero stress and zero energy
  exactly, so a hyperelastic load/unload cycle is reversible. The example
  `examples/hyperelastic_strip.txt` drives a 1 m by 0.5 m strip to stretch 1.3
  and back to zero; the tests check it against an independent uniaxial oracle
  (thickness stretch, nominal and Cauchy stress, reactions and stored energy),
  a finite rigid rotation, homogeneous and affine shear, finite-difference
  tangents, small-strain agreement with the linear path, direct/threaded
  agreement and negative cases.

A large change in prescribed displacements can invert an element before
the first Newton correction, even when the final configuration is valid.
For example, stretch a unit square by factors 1.25 and 0.8, then rotate
it by 1.1 radians. With four corner displacements prescribed and the
center free, a single step starts with an inverted triangle. Using
`fractions 0.2 0.4 0.6 0.8 1.0` reaches the solution. For unit thickness,
`E = 100 MPa` and `nu = 0.25`, the stored energy is 4.05 MJ both before
and after rotation.

### Nodal unilateral Coulomb friction (small strain)

- **Model and signs** (`src/contact.blood`). Each declared node is a candidate
  contact against the fixed horizontal plane `y = y_node - GAP_M`, with normal
  `+y`. The non-penetration condition is `g = GAP_M + uy >= 0`, the normal
  reaction is `N >= 0`, and complementarity is `N g = 0`. Tangential Coulomb
  friction is incremental per accepted fraction: with `dx = ux - ux_prev` the
  contact state is open (`T = 0`), sticking (`dx = 0`, `|T| <= MU N`) or sliding
  in the signed direction `sign(dx)` with `T = -MU N sign(dx)`. The incremental
  friction dissipation `-T dx` is non-negative. A sticking node retains
  its previous tangential reference exactly, so roundoff in the solved
  displacement cannot accumulate during unloading. Sliding and open nodes
  update `ux_prev` to the accepted displacement so reclosure starts from
  the latest open position. At fraction zero, all loads and prescribed
  motions vanish. With nonnegative initial gaps the undeformed solution
  is admissible. The active set starts open, including at zero clearance,
  and the usual equilibrium and contact checks still apply. The cumulative
  dissipation is retained. A decreasing fraction can reverse the signed
  slip and flip the friction direction. No elastic tangential compliance,
  non-associated softening, velocity, temperature or normal/tangential
  coupling beyond the structural flexibility is added.
- **Condensation and local active set.** The linear T3 stiffness is condensed
  onto the `2 * nc` contact dofs by solving the existing `fem` PCG or sparse
  LDLt system once for each unit contact force; each fraction also solves its
  base elastic response with the fraction-scaled user loads and prescribed
  values. The local coupled contact problem is solved in contact-force
  unknowns `(T_i, N_i)` by a dense row-scaled partial-pivot solve: open nodes
  impose `T_i = N_i = 0`, stuck nodes impose `ux_i = ux_prev_i` and
  `uy_i = -GAP_M`, and sliding nodes impose `uy_i = -GAP_M` together with
  `T_i = -MU sign(dx) N_i`. Active statuses are updated until all
  non-penetration, `N >= 0`, Coulomb cone, sticking and signed-slip conditions
  hold. A feasible free response starts with all nodes open. For zero
  force on free dofs and supports prescribing a common translation that respects
  every gap, both linear solutions use that exact translation to avoid
  roundoff at lift-off. If statuses still change after 12 solves, a single
  restart predicts open nodes and slip directions from the free displacement
  and the last accepted tangential positions. This heuristic does not
  guarantee convergence. The active-set cap is `64 + 4 * nc` equality solves per fraction; a
  singular local system, non-finite value or cap hit fails cleanly with exit 1
  and names the fraction and active-set iteration, without stdout.
- **Validation and final solve.** After the local active set converges, the
  full structure is solved again with the accepted contact forces added to the
  external nodal forces. The full displacement field, element stresses,
  reactions, force resultants and moment are then checked with the ordinary
  equilibrium code. An independent `contact_validate` pass verifies
  non-penetration, non-negative normal reaction, the Coulomb cone, incremental
  slip sign, non-negative per-node and total dissipation, finite state and
  complementarity in the solved displacement field. Only after all checks pass
  does the fraction commit `ux_prev` and status history and print its
  diagnostics; a failure leaves stdout empty.
- **Scope and limits.** Small-strain isotropic plane-stress scaling only (the
  ordinary `material`/`material_element` E and nu are used); the contact plane
  is fixed, rigid, frictionless-normal or Coulomb-dry, with a single contact
  condition per node and constant initial gap per declaration. It is not
  coupled to finite strain, hyperelasticity, plasticity, thermal expansion,
  damage, dynamics, pressure-dependent friction, contact of element edges,
  self-contact or 3D. The existing support rank check is applied before
  contact, so contacts do not replace the need for `fix` statements to remove
  rigid motions, and a friction node's x or y dof cannot be fixed. Condensation
  costs `2 * nc` linear solves once plus fraction solves and a dense local
  solve; `nc <= 128` is an explicit input bound. Contact conditions and
  diagnostics are checked with relative tolerances `1e-9` (active decisions)
  and `1e-8` (validation). Each candidate has separate normal and tangential
  displacement scales. The normal scale includes the gap and the magnitudes
  of the free and corrected vertical displacements. The tangential scale
  uses the previous, free and corrected horizontal displacements.
  To account for cancellation in the global solves, define
  `S_i(u) = max(|u_i|, sum_j |K_ij u_j| / K_ii)` for the stiffness
  row of each contact direction. The displacement tolerance has a
  floor of `B_i + sum_j R_i(v_j) |F_j|`, where `v_j` is the response
  to a unit contact force and `F_j` is the corresponding force component.
  Each solve contributes `R_i(u) = max(64 eps, r) S_i(u)`, with binary64
  machine epsilon `eps` and that solve's recomputed relative residual `r`.
  During active decisions `B_i` uses the free solution's estimate.
  Validation takes the larger estimate of the free and corrected solutions.
  This accounts for cancellation and iterative solver error near symmetry.
  It cannot guarantee displacement accuracy on ill-conditioned systems.
  The cone
  tolerance scales with the magnitude of the tangential force. Negative
  normal reactions and nonzero open forces fail validation. Nearly
  degenerate geometries and extreme scales may still cause refusal or
  loss of precision. Only
  explicit `fractions` drive history; there is no automatic stepping, and a
  single fraction cannot represent a load path inside that step.
  The tests exercise opening, sticking, signed sliding, unloading and
  reversal with both solvers. See `examples/friction_slide.txt` for a
  prescribed-displacement reversal cycle.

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

## Spectral AT2 stability control

The default spectral AT2 solve accepts any state that is stationary for
mechanics and damage, including a saddle point. The line `at2_stability` adds a
check after each accepted fraction. Without the line, stdout is unchanged.

The check looks for negative curvature of the coupled energy at the converged
state. Damage increments are restricted to be non-negative, and zero where
`d = 1` or where the accepted bound is active with a positive gradient. A power
iteration on the damage Schur complement raises the curvature ratio
`x' Kdu inverse(Kuu) Kud x / (x' Kdd x)` from three fixed seeds, using one
sparse mechanical solve and Gauss-Seidel sweeps on `Kdd` per step. A ratio
above `1 + 1e-6` is a descent direction of the quadratic model.

When it is found, the solver adds that direction to the state, scaled to a
largest damage increment of 1/64, and runs the usual alternation again with
all its checks. The damage of the unstable state becomes the lower bound, so no
node heals below it. The new state is kept only if the elastic plus fracture
energy minus the work of the applied forces drops by more than
`1e-9 max(1, |energy|)` J. It is then searched again, up to 4 switches. The
fraction is refused with `stability control refused` when the alternation fails
after a detection, when the energy does not drop, or when an instability
remains after 4 switches.

The output gains comment records after the `at2_element` records:

```
# at2_stability step outcome switches curvature_ratio potential_J detected_ratio potential_before_J
# at2_stability 1 not_detected 1 0.93 151.7507 1.07 151.7578
```

`outcome` is always `not_detected`. It does not mean the state is stable:

- the power iteration can stall on another mode and miss a negative one;
- the curvature uses the semismooth tangent, which is an average where a
  principal strain or the trace is zero;
- closed `at2_platen` contacts are held closed during the search;
- the switched state is stationary, has lower energy, and the search finds no
  further instability there; it is not proven to be a local minimum or the lowest
  branch;
- the lower bound of a switch is the converged unstable state, as if loading
  had reached it before branching.

A fraction that fails to converge in the first place still fails. The check
runs only on accepted states.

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
- No body forces or multiple thicknesses. Material `E` and `nu`
  and thermal `alpha` may vary by T3 element; thickness, `T_ref` and nodal
  temperatures stay global. Thermal expansion is isotropic and constant per
  element (the average of its nodal temperatures).
- Plasticity is plane stress only, small strain, von Mises with linear
  isotropic hardening (`sy > 0`, `H >= 0`; no softening). One constant state is
  stored per T3 element. Load history is driven only by explicit `fractions`;
  there is no arc-length or automatic load stepping. General interface
  thinking beyond the nodal horizontal-plane friction path above (cracks,
  edge contact, coupling to another mesh) stays out of scope here.
- The mixed-material swallowed-term check only refuses a term that disappears
  completely; a partial loss is not detected. Couplings below `1e-12` of its
  local scale are accepted as geometry noise, including nearly aligned
  triangles; this is not a bound on displacement or stress error.
- Mazars damage is local, small strain, isotropic scalar damage in plane stress
  with one scalar history `kappa` per T3 element and fixed `beta = 1`. It has no
  fracture-energy regularization, nonlocal averaging, crack closure/ unilateral
  stiffness recovery model, plasticity or viscosity. Softening is mesh dependent and
  local snap-back is outside the solver. Load history is driven only by
  explicit `fractions`; there is no arc-length or automatic load stepping.
  The secant iteration is bounded (100 corrections, 40 backtracking attempts per
  correction) and may fail honestly on a force-controlled step past the peak or
  on a step with zero secant stiffness (`D = 1`). Branch damage values are
  clamped to `[0, 1]` even when `AC > 1`. `K0 > 0`, `AT, BT, AC, BC >= 0` are
  required and non-finite inputs are rejected. It is incompatible with
  `plastic`, `hyperelastic`, `expansion` and `friction`, and `material_element`
  overrides `E` and `nu` per element but not the damage parameters.
- Hyperelasticity is plane stress only, isotropic compressible neo-Hookean, with
  one constant state per T3 element. It is not coupled to thermal expansion,
  plasticity, damage, contact or dynamics, has no viscosity or path-dependent
  internal variables, and refuses `J <= 0` or a missing positive stable
  thickness stretch rather than continuing past a lost configuration. It uses
  the same `fractions` driver as the linear and plastic paths (no arc-length or
  automatic load stepping); local Newton is bounded and may fail honestly on a
  step too large or too distorted. The `hyperelastic` example and validation
  cover small and moderately large homogeneous gaps, rigid rotations up to the
  tested angles, shear and cycles; no general buckling, near-incompressible
  (`nu -> 0.5`) or arbitrarily distorted-mesh accuracy bound is claimed, and
  the existing mixed-material CSR assembly check still applies before the
  hyperelastic solve.

## Validation: pure bending

`validation/bending.py` writes a model, runs `build/plane` unchanged and checks its
output with code of its own. Standard library only; it needs Linux and GNU
`/usr/bin/time`.

```sh
make plane
python3 -m unittest discover -s validation -v        # the checker itself
CATORY_THREADS=1 BLOOD_THREADS=1 python3 -I -B validation/bending.py --ny 8 16 32 64 128 256 --repeat 3 --json validation/results.new.json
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

The six-level study was replayed with `blood build` of the sources listed in
`results.json`: `workspace.blood`, `fem/` and `plane/src/`, with the direct solver and
the parallel PCG merged (SHA-256 of paths, lengths and contents `d1bcf8f87b853a37...`;
executable `875fd190350de27b...`). A test fails when the sources no longer match the
recorded hash. Every physical value is bit-identical to the records on sources
`7f408ec4...` ([archived replay](validation/history/results-7f408ec4.json)),
`b0370dd3...` ([archived replay](validation/history/results-b0370dd3.json)),
`ceb88fa8...` ([archived replay](validation/history/results-ceb88fa8.json)),
`bb320ad9...` ([archived replay](validation/history/results-bb320ad9.json)),
`c1ad589c...` ([archived replay](validation/history/results-c1ad589c.json)) and
`a5ae2b19...`, archived as the
[earlier six-level study](validation/history/results-a5ae2b19.json). This replay used Ubuntu
clang 21.1.8 and Python 3.14.4; the earlier ones used Homebrew clang 23.1.7. It ran on a
shared machine, so the tables below keep the timings and memory of the `a5ae2b19...` record.
The combined 256 and 512 run was not replayed: it stays on sources `a5ae2b19...`
(executable `b9d3893672450242...`). Both reports record
`requested_thread_environment`; this field records the requested settings, not the
active thread count. Earlier records on sources `c4380be4a5dc42bb...` are archived
privately; their physical indicators are unchanged. The older records on sources `ab2ec602...` are archived as the
[six-level study](validation/history/results-ab2ec602.json) and the
[combined run](../perf/pcg/results/history/bending-integrated-ny512-t4-ab2ec602.json).
The earlier records on sources `6a928591...` are archived as the
[six-level study](validation/history/results-6a928591.json) and the
[combined run](../perf/pcg/results/history/bending-integrated-ny512-t4-6a928591.json).
Their physical indicators are unchanged. The older records on sources `4be46a69...` remain archived as the
[six-level study](validation/history/results-4be46a69.json) and the
[combined run](../perf/pcg/results/history/bending-integrated-ny512-t4-4be46a69.json);
their physical indicators are unchanged. The records on sources `12a6dd34...` remain
archived as the [six-level study](validation/history/results-12a6dd34.json) and the
[combined run](../perf/pcg/results/history/bending-integrated-ny512-t4-12a6dd34.json).
The still older [six-level study](validation/history/results-7192d8b4.json)
and [combined run](../perf/pcg/results/history/bending-integrated-ny512-t4-7192d8b4.json)
predate the Newton recovery fix.
Full data, hardware and versions are in
[`validation/results.json`](validation/results.json) and
[`../perf/pcg/results/bending-integrated-ny512-t4.json`](../perf/pcg/results/bending-integrated-ny512-t4.json).
All criteria pass.

The commands below write separate `.new.json` reports; compare them with the current records before replacing one.

```sh
make -C plane plane
CATORY_THREADS=1 BLOOD_THREADS=1 python3 -I -B plane/validation/bending.py --ny 8 16 32 64 128 256 --repeat 3 --json plane/validation/results.new.json
CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10 python3 -I -B plane/validation/bending.py --ny 256 512 --repeat 1 --json perf/pcg/results/bending-integrated-ny512-t4.new.json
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
| 306 | 173 | 3.8e-11 | 3.8e-11 | below 0.01 | below 0.01 | 3.2 |
| 1,122 | 369 | 4.6e-11 | 4.6e-11 | below 0.01 | below 0.01 | 3.7 |
| 4,290 | 763 | 5.0e-11 | 5.0e-11 | 0.05 (0.05 to 0.06) | 0.05 | 5.7 |
| 16,770 | 1,545 | 4.9e-11 | 4.9e-11 | 0.42 (0.42 to 0.42) | 0.41 | 14.1 |
| 66,306 | 3,107 | 5.8e-11 | 5.8e-11 | 3.93 (3.84 to 4.00) | 3.93 | 44.9 |
| 263,682 | 6,239 | 1.3e-10 | 1.3e-10 | 34.12 (34.09 to 34.35) | 34.10 | 159.5 |

On the largest mesh the residual is above the `1e-10` target and below the accepted
`1e-8`. GNU time reports hundredths of a second: "below 0.01" means under its resolution,
not zero.

AMD Ryzen 7 3700X 8-Core Processor, 8 cores and 16 logical CPUs, 30 GiB RAM,
Linux 7.0.0-48-generic x86_64, blood 0.0.22 (#22a8a91f, store vintage #97d9c993), Homebrew clang version 23.1.7,
`--opt 2`, Python 3.15.3. The archived six-level run requested `CATORY_THREADS=1` and
`BLOOD_THREADS=1`, 3 runs per mesh, byte-identical output. Wall time and peak memory
cover the solver process only: reading the model, solving and writing results.

### Limits of this validation

- One smooth, homogeneous, single-material problem on one structured, uniformly
  diagonal mesh family. It says nothing about distorted meshes, singularities, `nu`
  near 0.5, slender parts or mixed-material costs.
- The machine was shared. Load averages over 1, 5 and 15 minutes were
  1.0, 0.6, 0.4 before and 1.1, 0.9, 0.5 after the archived six-level run,
  and 1.1, 0.9, 0.5 before and 3.5, 2.6, 1.3 after the combined run.
  These timings do not establish a speedup.
- The combined [256 and 512 run](../perf/pcg/results/bending-integrated-ny512-t4.json) requested
  `CATORY_THREADS=4` and `BLOOD_THREADS=4`, one run per mesh. At 263,682 dofs its
  physical indicators agree with the six-level run. At 1,051,650 dofs (1,051,647
  free) it reached a recomputed relative residual of 4.63e-10 in 12,508 iterations,
  with wall time 175.25 s, CPU time 677.74 s and peak RSS 599.8 MiB. Other Python
  checks ran on the same host during this measurement. It used the same executable
  and sources as the archived six-level run. The requested settings alone do not
  establish the active thread count.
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
