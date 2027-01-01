# Catory solid

3D linear isotropic elasticity (with optional unidirectional linear
thermoelasticity), small-strain von Mises plasticity with linear
isotropic hardening, finite-strain compressible neo-Hookean hyperelasticity,
and small-strain nodal unilateral Coulomb friction against a fixed rigid plane,
4-node tetrahedra (T4), written in Blood.
Sparse matrix, solver and number handling come from `../fem`, shared with `../plane`.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`), Clang and Python 3.

```sh
make solid                 # build/solid
make check                 # type check and lint
make unit                  # Blood constitutive unit tests
make test                  # build, unit tests, then tests/ against build/solid
make example               # steel cantilever, coarse mesh
./build/solid MODEL_FILE > results.txt
./build/solid --direct MODEL_FILE > results.txt   # sparse LDLt, see ../fem/DIRECT.md
./build/solid --plastic-state MODEL_FILE > results.txt
```

Use `--plastic-state` once before the model path, on either side of
`--direct[=MiB]`. It requires a `plastic` statement. Otherwise the command
exits with status 2 and writes only a diagnostic to stderr.

`../workspace.blood` links the `fem`, `plane` and `solid` packages.

## Model file

Same format as `plane`, without `thickness` and with a third coordinate.
One statement per line, fields separated by spaces or tabs, `#` starts a comment.
Statements may come in any order. SI units: m, N, Pa.

| Statement | Meaning |
| --- | --- |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5` |
| `material_element id E nu` | optional, once per element; overrides `E` and `nu` for T4 element `id`; linear elasticity only (with optional `expansion`), incompatible with `plastic`, `hyperelastic` and `friction` |
| `expansion alpha T_ref` | optional, once; enables unidirectional linear thermoelasticity with isotropic thermal strain `alpha * (T - T_ref)` averaged over the four corners of each T4; `alpha` in `1/K`, `T_ref` in the same unit as `temperature`; incompatible with `hyperelastic`, `plastic` and `friction` |
| `expansion_element id alpha` | optional, once per element; overrides `alpha` (in `1/K`) for T4 element `id`; requires an `expansion` line |
| `hyperelastic` | optional, once, no arguments; enables the finite-strain 3D compressible neo-Hookean path; cannot be combined with `plastic`, `expansion` or `friction` |
| `plastic sy H` | optional, once; enables small-strain 3D von Mises plasticity for every element by default, `sy > 0` Pa, `H >= 0` Pa |
| `plastic_element id sy H` | optional, once per element; overrides `sy` and `H` for the T4 element `id`; requires a `plastic` line |
| `friction NODE GAP_M MU` | optional, once per node; nodal unilateral Coulomb contact against the rigid horizontal plane at `z = z_node - GAP_M` with normal `+z` and isotropic disk friction in `(x, y)`, `GAP_M >= 0`, `MU >= 0`; enables the friction contact path |
| `fractions v1 v2 ...` | optional, once; solve the load history at the load/displacement fractions `v_k`, each finite and `>= 0` |
| `node id x y z` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3 n4` | ids are 1, 2, 3, ... in file order; either orientation |
| `fix node x\|y\|z u` | prescribed displacement, once per node and axis |
| `force node x\|y\|z f` | total nodal force in N; repeated lines add up (exact sum, rounded once) |
| `temperature node T` | nodal temperature in the unit of `T_ref`, required once for every node when `expansion` is present; refused without `expansion` |

Element override ids are 1-based and follow the `element` lines; the
`material_element`, `plastic_element` and `expansion_element` statements may
appear in any order, including before the mesh. A duplicate override or an
unknown element id is refused. `plastic_element` requires a `plastic` line.
`material_element` keeps the global `material` for every unassigned element; the
stiffness is factored by the largest element `E`, and a material contrast below
`MIN_SIZE_RATIO` is refused as unrepresentable. `material_element` is accepted
for linear elasticity (with or without `expansion`) and refused with `plastic`,
`hyperelastic` and `friction`. Without `hyperelastic` and `plastic` the model
stays linear elastic and `fractions` still drives the linear solver at each
fraction.
With `plastic`, each element has one accepted history (six plastic-strain Voigt
components and the accumulated plastic strain `p`), kept across fractions. With
`hyperelastic`, each T4 element uses the finite-strain total-Lagrangian
compressible neo-Hookean law below with the global `E` and `nu`; it is refused
together with `plastic` and has no plastic history. At fraction `v` every nodal
force and prescribed displacement is multiplied by `v`; when `expansion` is
active, thermal eigenstrains keep their full value at every fraction. Without
`fractions` there is one solve at fraction 1. Without `material_element`, elastic properties are global; `material_element`
overrides `E` and `nu` per element, `plastic_element` overrides only the yield
stress and hardening modulus, and `expansion_element` overrides only the thermal
expansion coefficient `alpha`.

With `friction`, the model is small-strain isotropic 3D elasticity on T4 with
one or more nodal candidate contacts. Each `friction NODE GAP_M MU` names a
1-based node, its initial normal clearance `GAP_M` in metres and its Coulomb
coefficient `MU`. The immutable rigid plane has normal `+z`; the
non-penetration condition at node `i` is `uz_i >= -GAP_M`, the contact plane
lies at `z = z_node - GAP_M`, and the contact reaction on the body is
`(Tx, Ty, N)` with `N >= 0` in `+z` and tangential force `T = (Tx, Ty)` in the
plane satisfying the isotropic Euclidean Coulomb disk `||T|| <= MU N`. The
incremental friction law is not two independent scalar laws. If all friction
nodes share one horizontal plane at `z = 0`, set `GAP_M = z_node`. The friction
path is refused together with `hyperelastic` and `plastic`; a friction node may
not also carry a `fix` on any of its `x`, `y` or `z` dofs, at most 128 friction
nodes are accepted, and the structure must still be restrained independently
of the contacts by the ordinary `fix` statements (the existing support rank
check runs before contact). Without `fractions` there is one friction solve at
fraction 1; with `fractions` every nodal force and prescribed displacement is
scaled by `v`, and each fraction starts from the previously accepted
tangential position, slip direction and contact status. Contact state is
committed only after the fraction is solved, validated and equilibrium-checked.

Distributed loads must be converted to nodal forces by the user. For a uniform
traction on a triangular face, each of its nodes gets `traction * area / 3`.
Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Output

Text on stdout, one record per line. `#` lines carry diagnostics and column names,
including total and free dofs, iterations, the recomputed relative residual, and
the resultant and moment about the origin of loads plus reactions.

```
node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N
element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa
```

For valid invocations without `--plastic-state`, stdout and stderr remain
byte-for-byte unchanged (the usage line now mentions `--plastic-state`, so a
file literally named `--plastic-state` requires a path prefix such as
`./--plastic-state`).
With the flag, the element header and each element row append seven
dimensionless values from the final accepted state in this order:

```
epxx_p epyy_p epzz_p gxy_p gyz_p gzx_p p
```

The first six are plastic strains in Voigt order with engineering shears
`gxy_p = 2 * epxy_p`, `gyz_p = 2 * epyz_p` and `gzx_p = 2 * epzx_p`.
The accumulated equivalent plastic strain `p >= 0` includes the full load
history, even when reversed loading cancels part of the plastic strain.

`rx`, `ry`, `rz` are `K u - f` on the pure mechanical linear path, and the
internal nodal force from the corrected total stresses minus external loads
when `expansion` is active: the support reaction on a fixed dof, the force
residual (near zero) on a free one. In the linear and plastic paths stresses are
constant per element and are Voigt components `(sxx, syy, szz, sxy, syz, szx)`
with engineering shear strains; `von_mises` is `sqrt(3/2 s:s)` of the deviator.
In the `hyperelastic` path the same `element` record prints the **Cauchy stress**
`(sxx, syy, szz, sxy, syz, szx)` and its von Mises equivalent; reactions are
computed from the nominal stress `P` in the reference configuration, so they
remain the total-Lagrangian nodal forces conjugate to the displacement. For the
hyperelastic path the equilibrium moment is taken about the origin at the
current nodal positions `X + u`, consistent with symmetric Cauchy stress.

With `plastic` or with `fractions`, per-fraction diagnostics go to stderr only, as
`#` comment lines; stdout keeps the same records and byte format for the final
accepted state:

```
# fraction V: iteration K residual_norm R        (nonlinear Newton, each evaluation)
# fraction V: iteration K newton_failure_diag failing_dofs=F loaded_failing_dofs=L above_noise_failing_dofs=A worst_dof=D worst_node=N worst_comp=C abs_r=R allowed=T noise=E external=X terms=S   (plastic Newton failure only; worst_comp is 0/1/2 for x/y/z)
# fraction V: newton iterations N accepted_residual_norm R
# fraction V: newton iterations 0 accepted_residual_norm R   (linear fractions)
```

The `hyperelastic` path emits the iteration lines and appends the reaction
resultants on its Newton summary line, plus one state line per accepted fraction:

```
# fraction V: newton iterations N accepted_residual_norm R sum_rx_N FX sum_ry_N FY sum_rz_N FZ
# fraction V: hyperelastic energy_J U min_J Jmin max_J Jmax
```

`U` is the total stored energy in J (reference volume times the per-element
density) and `Jmin`, `Jmax` are the minimum and maximum three-dimensional
determinants `J = det F` over the elements. The three reaction sums are over the
driven prescribed dofs (fixed dofs whose prescribed value is non-zero before
fraction scaling); zero-valued supports and free dofs are excluded.

With `friction`, per-step diagnostics go to stderr in an additional parseable
format; the integer `STEP` is 1-based in the `fractions` sequence and
disambiguates repeated fraction values:

```
# fraction V: friction step STEP node ID status open|stick|slip normal_N N tangential_x_N TX tangential_y_N TY tangential_N T clearance_M C slip_x_M SX slip_y_M SY slip_M S dissipation_J D clearance_tol_M C_TOL tangential_tol_M T_TOL force_tol_N F_TOL
# fraction V: contact step STEP active_set_iterations K accepted_residual_norm R sum_rx_N RX sum_ry_N RY sum_rz_N RZ
# fraction V: friction step STEP active A open O stick S slip P dissipation_J D cumulative_dissipation_J CD max_penetration_M P max_slip_M L sum_fx_N FX sum_fy_N FY sum_fz_N FZ sum_mx_Nm MX sum_my_Nm MY sum_mz_Nm MZ
```

`normal_N` is the normal contact reaction `N >= 0` on the body in `+z`;
`tangential_x_N`, `tangential_y_N` are the signed tangential contact force
components on the body and `tangential_N` is their Euclidean norm.
`clearance_M` is `GAP_M + uz`, `slip_x_M` and `slip_y_M` are the signed
tangential displacement increments since the last accepted tangential
reference, and `slip_M` is their Euclidean norm. For `stick` and `open` the
slip components are zero; for `slip` they are nonzero and the friction force
opposes them. `dissipation_J` is `-Tx slip_x - Ty slip_y >= 0`. The three
tolerances are the local normal displacement, tangential displacement and
contact force tolerances used by validation for that node. The `contact step`
line reports the active-set iteration count, the larger of the final linear
residual and the normalized contact-condition residual, and the resultant of
the reactions on driven prescribed dofs along `x`, `y`, `z`. The final
`friction step` line reports state counts, increment and cumulative
dissipation, maximum penetration and slip magnitude, and the force and moment
balance resultants over loads and support reactions. The cumulative
dissipation is non-decreasing. For friction the `# solver` line reports the
solver iterations of the final fraction and its accepted relative residual,
and `factor_bytes` comes from the last direct solve (0 for CG). Contact forces
are external nodal loads in the final equilibrium and balance checks, so free
contact nodes print near-zero reactions and the contact `(Tx, Ty, N)` values
live in the diagnostics above. A failure exits 1 with no stdout and names the
fraction and active-set iteration.

For a nonlinear final state the `# solver` line reports the Newton iterations of
the final fraction and its accepted relative residual; `factor_bytes` comes from
the last direct correction (0 for CG or an uncorrected fraction). A linear model
without `fractions` prints nothing on stderr. A nonlinear or fractioned solve
failure exits 1 with no stdout and a diagnostic naming the fraction and Newton
iteration.

Exit status: 0 solved, 2 input or model rejected, 1 the solve, an equilibrium or
range check, or the output failed. Nothing is written to stdout on rejection or
failed solve. A write error (full disk) can leave partial output, with status 1.
A closed pipe ends the program with SIGPIPE.

## Method and diagnostics

- CSR stiffness assembled for `E = 1` with lengths in units of the largest element
  size (rounded to a power of two), then scaled.
- Conjugate gradient with Jacobi preconditioner, the same code and acceptance rule
  as `plane`. Each independent system (free dofs linked by non-zero coefficients)
  is judged on its own residual.
- In the linear path, a translation shared by all the supports of a body strains
  nothing: the model is solved in place, without it, and it is added back to the
  displacements only. `plane/README.md` gives the rule and its limits: a shared rigid
  rotation is not removed, nor is anything along an axis where the supports of a body
  include zero or both signs.
- Supports are checked before solving: tetrahedra sharing a face form a rigid
  part, and the rank of the constraints (fixed dofs, shared nodes between parts)
  must remove all `6 * parts` motions. A refusal names one element of a part
  that can move. Hinges on a single edge or node are detected. The rank is taken
  by column-pivoted orthogonalization with an absolute threshold of `1e-9` on
  coordinates scaled to each part: a support whose lever arm is below about that
  share of the part size counts as missing.
- A solve is refused when a stiffness coefficient times a displacement falls
  below the f64 normal range in a row whose terms are too small to absorb the
  loss (about `1e-292` in the solver's scaled units): its residual or reaction
  would read as zero. Such a model may be solvable after rescaling.
- An element is degenerate when `6 volume <= 1e-10 * longest_edge^3`. An element
  smaller than `1e-100` times the largest one is refused.

### Nodal unilateral Coulomb friction (small strain)

- **Model and signs** (`src/contact.blood`). Each declared node is a candidate
  contact against the fixed horizontal plane `z = z_node - GAP_M`, with normal
  `+z`. The non-penetration condition is `g = GAP_M + uz >= 0`, the normal
  reaction is `N >= 0`, and complementarity is `N g = 0`. Tangential Coulomb
  friction is incremental per accepted fraction and isotropic in the tangent
  plane `(x, y)`: with `delta = (ux - ux_prev, uy - uy_prev)`, the contact
  state is open (`T = 0, N = 0`), sticking (`delta = 0`, `||T|| <= MU N`) or
  sliding in the direction `d = delta / ||delta||` with `T = -MU N d`, using
  the single Euclidean disk inequality `||T|| <= MU N` (never two independent
  scalar laws). The incremental friction dissipation `-T . delta` is
  non-negative. A sticking node retains its previous tangential reference
  exactly, so roundoff in the solved displacement cannot accumulate during
  unloading. Sliding and open nodes update the tangential reference to the
  accepted displacement so reclosure starts from the latest open position. At
  fraction zero, all loads and prescribed motions vanish; with nonnegative
  initial gaps the undeformed solution is admissible. The active set starts
  open, including at zero clearance, and the usual equilibrium and contact
  checks still apply. The cumulative dissipation is retained. A decreasing
  fraction can reverse or rotate the slip direction and flip the friction
  force; there is no elastic tangential compliance, non-associated softening,
  velocity, temperature or normal/tangential coupling beyond the structural
  flexibility.
- **Condensation and local active set.** The linear T4 stiffness is condensed
  onto the `3 * nc` contact dofs `(ux, uy, uz)` by solving the existing `fem`
  PCG or sparse LDLt system once for each unit contact force; each fraction also
  solves its base elastic response with the fraction-scaled user loads and
  prescribed values. The local coupled contact problem is solved in
  contact-force unknowns `(Tx_i, Ty_i, N_i)` by a dense row-scaled
  partial-pivot solve: open nodes impose `Tx_i = Ty_i = N_i = 0`, stuck nodes
  impose `ux_i = ux_prev_i`, `uy_i = uy_prev_i` and `uz_i = -GAP_M`, and
  sliding nodes impose `uz_i = -GAP_M` together with
  `Tx_i = -MU d_x N_i` and `Ty_i = -MU d_y N_i` for the stored unit direction
  `d`. Active statuses and slip directions are updated until all
  non-penetration, `N >= 0`, Euclidean Coulomb disk, sticking and slip-direction
  conditions hold. To turn a slip direction, a local Newton step enforces
  zero slip perpendicular to that direction. It differentiates the normal
  constraint and the two tangential forces with respect to the angle, holding
  other contact forces fixed for this prediction. The update adds at most
  one unit of the perpendicular vector before renormalizing. If the local
  pivot or slope is unsuitable, the predictor uses the measured slip
  direction. Each new equality solve still includes every contact.
  A feasible free response starts with all nodes open. For
  zero force on free dofs and supports prescribing a common translation that
  respects every gap, both linear solutions use that exact translation to
  avoid roundoff at lift-off. If statuses still change after 12 solves, a
  single restart predicts the active set. For one candidate it uses the
  free displacement and last accepted position. For multiple candidates it
  starts from zero forces and takes up to 2048 projected iterations using the full
  flexibility matrix. Each update subtracts the clearance and tangential
  displacement increment divided by the maximum absolute row sum of the
  flexibility matrix, then projects the normal force onto the nonnegative
  half-line and the tangent force onto the corresponding Coulomb disk.
  The projection stops early if every normal and tangential force change
  is within `1e-14` of the larger of the normal force and the unprojected
  tangent force magnitude. Open force columns are eliminated before
  pivoting so open nodes carry exactly zero force.
  Only the statuses and slip directions seed the next equality solve.
  This heuristic does not guarantee convergence. The active-set cap is `64 + 6 * nc` equality
  solves per fraction; a singular local system, non-finite value or cap hit
  fails cleanly with exit 1 and names the fraction and active-set iteration,
  without stdout.
- **Validation and final solve.** After the local active set converges, the
  full structure is solved again with the accepted contact forces added to the
  external nodal forces. The full displacement field, element stresses,
  reactions, force resultants and moment are then checked with the ordinary
  equilibrium code. An independent `contact_validate` pass verifies
  non-penetration, non-negative normal reaction, the Euclidean Coulomb disk,
  opposition of the friction force to the incremental slip direction,
  non-negative per-node and total dissipation, finite state and complementarity
  in the solved displacement field. For very short slips the angle can be
  sensitive to roundoff. The local update accepts a transverse displacement
  within 64 machine epsilons of the tangential displacement scale. If the
  direction from the full solve fails the force check, the local direction
  at the full slip magnitude must agree with the full increment within
  `tangential_tol_M` and pass the same force check. This displacement
  discrepancy enters the reported residual. Only after all checks pass does the
  fraction commit the tangential reference, canonical slip direction, status
  history and diagnostics; a failure leaves stdout empty.
- **Scope and limits.** Small-strain isotropic linear 3D elasticity only (the
  ordinary global `material` E and nu are used); the contact plane is fixed,
  rigid, frictionless-normal or Coulomb-dry, with a single contact condition
  per node and constant initial gap per declaration. It is not coupled to
  finite strain, hyperelasticity, plasticity, thermal expansion, damage,
  dynamics, pressure-dependent friction, contact of element edges or faces,
  self-contact or a moving obstacle. The existing support rank check is applied
  before contact, so contacts do not replace the need for `fix` statements to
  remove rigid motions, and none of a friction node's three dofs can be fixed.
  Condensation costs `3 * nc` linear solves once plus fraction solves and a
  dense local solve of size `3 * nc`; `nc <= 128` is an explicit input bound.
  Contact conditions and diagnostics are checked with relative tolerances
  `1e-9` (active decisions) and `1e-8` (validation). Each candidate has
  separate normal and tangential displacement scales, and the tangential scale
  is the larger of the `x` and `y` direction scales. The normal scale includes
  the gap and the magnitudes of the free and corrected vertical displacements.
  The tangential scale uses the previous, free and corrected horizontal
  displacements. To account for cancellation in the global solves, define
  `S_i(u) = max(|u_i|, sum_j |K_ij u_j| / K_ii)` for the stiffness row of each
  contact direction. The displacement tolerance has a floor of
  `B_i + sum_j R_i(v_j) |F_j|`, where `v_j` is the response to a unit contact
  force and `F_j` is the corresponding force component. Each solve contributes
  `R_i(u) = max(64 eps, r) S_i(u)`, with binary64 machine epsilon `eps` and
  that solve's recomputed relative residual `r`. During active decisions `B_i`
  uses the free solution's estimate. Validation takes the larger estimate of
  the free and corrected solutions. This accounts for cancellation and
  iterative solver error near symmetry. It cannot guarantee displacement
  accuracy on ill-conditioned systems. The cone and force-law tolerance scales
  with the larger of the tangential force magnitude, the normal reaction
  magnitude and `MU N`. Negative normal reactions and nonzero open forces fail
  validation. Nearly degenerate geometries and extreme scales may still cause
  refusal or loss of precision. Only explicit `fractions` drive history; there
  is no automatic stepping, and a single fraction cannot represent a load path
  inside that step. The tests exercise oblique sliding on the disk, sticking,
  unloading, opening and reclosure, slip reversal, rotations about `z`,
  multiple candidates, input refusals and open-contact linear non-regression
  with both PCG and LDLt.

### Nonlinear 3D plasticity

- **Constitutive kernel** (`src/plasticity.blood`). Small-strain 3D J2 plasticity
  with linear isotropic hardening. Stress and strain are Voigt
  `(xx, yy, zz, xy, yz, zx)` with engineering shears; the yield function is
  `f = q - (sy + H p)` where `q = sqrt(3/2 s:s)` from the deviator `s` and `p`
  is accumulated plastic strain. Trial states come from the accepted history and
  current element strain. The associated flow is deviatoric, so the trial
  deviator direction is preserved by the return. With `D` acting on a traceless
  stress as `2 mu`, radial return gives
  `s = (q/q_tr) s_tr`, `sigma = sigma_tr - (3 mu dl/q_tr) s_tr`, and consistency
  `q = q_tr - 3 mu dl = sy + H (p_n + dl)` gives the closed form
  `dl = (q_tr - sy - H p_n)/(3 mu + H)`. A capped scalar local Newton solves the
  same consistency equation from zero and ends on that closed form. An elastic
  trial within `4 * machine_eps` of the larger of the elastic stress scale and
  current yield gives `dl = 0` and the elastic tangent. `p` never decreases.
  Each candidate passes `plastic_validate` before the accepted history is
  written back; candidate history is never mutated by a failed iteration.
- **Consistent tangent.** Derived by the same Schur complement as in `plane`.
  With `A = I + dl D M`, `a = D m`, `M = dm/dsigma`,
  `C = A^{-1} D - (A^{-1} a)(m^T A^{-1} D)/(H + m^T A^{-1} a)`.
  For 3D, `m = g/(2q)` with
  `g = (2 sxx - syy - szz, 2 syy - sxx - szz, 2 szz - sxx - syy, 6 sxy, 6 syz, 6 szx)`
  and `M = G/(2q) - g g^T/(4 q^3)`, where `G` has the 3 by 3 block
  `[[2,-1,-1],[-1,2,-1],[-1,-1,2]]` and `6` on the shear diagonal. It reduces to
  the 3D `D` on elastic steps.
- **Global Newton-Raphson** (`src/nonlinear.blood`). Each fraction solves
  `u <- u + K_t(u)^{-1}(f_ext(v) - f_int(u))`, with `K_t` assembled from the
  consistent tangents and normalized by `E * length` as the linear stiffness is.
  A backtracking line search keeps the free residual decreasing. Primary
  acceptance is per degree of freedom with no magnitude classification:
  every free dof must reach `|r_i| <= max(1e-14 * |r_i initial|,
  1.5e-13 * terms_i)` on its own initial imbalance and its own force terms.
  No dof is ever short-circuited by a rounding bound: a prescribed
  displacement can create a genuine imbalance far below any worst-case
  bound while its response is exactly computable, so the chase always runs.
  When the chase demonstrably stalls — the line search cannot reduce the
  component norm, or the 50-iteration cap is reached — a noise relief
  accepts the state only if every dof still failing the primary rule sits at
  or below the rounding scale of its own strain and stress evaluation
  (`|r_i| <= noise_i`) and, when carrying an external load (`external_i != 0`),
  also satisfies `noise_i <= 1e-8 * |external_i|` (guaranteeing at least 8
  digits of relative equilibrium at the machine floor while rejecting small
  loads near the rounding scale); any dof above its own noise, or any loaded
  dof whose noise exceeds `1e-8 * |external_i|`, keeps the primary
  requirement and the run fails honestly. The
  element stress noise is
  `16 eps * E (1 - nu) / ((1 + nu)(1 - 2 nu)) * sum|g| * (travel / size)` in Pa,
  multiplied by the dimensionless nodal `|g|` share and the element force area
  `(volume / size^3) * size^2` in m^2, so the per-dof floor is a force in N.
  Under uniform coordinate and displacement scaling by `s` at constant `E` it
  scales as `s^2`; converting m/Pa to mm/MPa leaves it unchanged. Omitting the
  size division would leave a Pa*m quantity and scale the floor as `s^3`
  instead (1000 times too large in mm/MPa). The reported residual norm stays
  per connected component, `||r||_c / ||r_initial||_c`, robust against one slowly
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
  checked again after each accepted step. Linear
  models with `fractions` use the existing linear solve at each fraction; the
  final fraction writes the same stdout bytes as a single full-load solve when
  it ends at 1.
- **Final check.** Reactions, resultants and moments are recomputed from the
  final accepted element stresses and the fraction-scaled applied forces. On unloading, the current displacement can vanish while an
  accepted free residual remains. The nonlinear closure check allows
  each free equation up to the smaller of its actual imbalance and
  `1e-14 * |r_i initial|`, with the same lever arm for moments. Reported
  forces and moments retain the actual imbalance.
- **Validation example.** A unit cube of T4 elements in uniaxial displacement
  control, `E = 100 GPa`, `nu = 0`, `sy = 100 MPa`, `H = 25 GPa`, fractions
  `0.5 1.0 0.4 0.0` with `D = 3.5 mm`, follows the exact references
  `sigma_xx = 1.15e8, 1.5e8, -6e7, -1.6e8 Pa` and recovered
  `eps_pxx = 6e-4, 2e-3, 2e-3, 1.6e-3`. Tests also cover `nu = 0.3`, pure shear,
  equibiaxial yield, the roundoff band both ways, consistent-tangent finite
  differences, quadratic Newton order, per-element yield overrides, perfect
  plasticity under force and displacement control, linear fractions, golden
  linear byte identity and every rejected statement.

### Nonlinear 3D hyperelasticity (finite strain)

- **Energy and law** (`src/hyperelastic.blood`). Compressible neo-Hookean
  hyperelasticity in a total-Lagrangian formulation, per unit reference volume,
  with Lamé parameters `mu = E / (2 (1 + nu))` and
  `lambda = E nu / ((1 + nu)(1 - 2 nu))`:

  ```
  W(F) = mu/2 (F:F - 3) - mu ln J + lambda/2 (ln J)^2,   J = det F > 0
  P(F) = dW/dF = mu F + (lambda ln J - mu) F^{-T}
  sigma = P F^T / J
  ```

  Each T4 element has a constant deformation gradient `F = I + H` from its
  displacement differences and reference shape gradients. The determinant
  increment and cofactor are formed from explicit polynomials in `H` (no
  rotation frame is needed for `P`, `sigma` or the tangent), and the identity is
  cancelled algebraically in
  `P = [mu (F J - cofactor(F)) + lambda ln(J) cofactor(F)] / J`.
  The Cauchy stress uses `B - I = H + H^T + H H^T`, and the
  reported von Mises stress is its full 3D invariant. `J <= 0` or a non-finite
  value is refused both during Newton trial evaluation (the trial is rejected
  and the line search backtracks) and by `hyperelastic_validate`; an initially
  prescribed inverted configuration fails cleanly at iteration 0 with no
  stdout.
- **Consistent tangent.** The 9 by 9 material tangent in deformation
  components `(F11, F12, F13, F21, F22, F23, F31, F32, F33)` is

  ```
  A_{iJ kL} = mu delta_ik delta_JL
              - q (F^{-T})_{iL} (F^{-T})_{kJ}
              + lambda (F^{-T})_{iJ} (F^{-T})_{kL},  q = lambda ln J - mu.
  ```

  It reduces to the 3D isotropic elasticity tensor at `F = I`, is verified
  against central finite differences of `P` (and `P` against finite differences
  of `W`) in the Blood unit tests, and is assembled into the existing sparse CSR
  matrix normalized by `E * length`. The internal nodal force is
  `f_int = integral_Omega P : grad(N) dV_ref`; reactions, force resultants and
  the spatial moment at the current positions `X + u` are recomputed from the
  accepted nominal stresses independently of the assembled tangent.
  When a nominal component or its numerator falls below the normal binary64
  range, the force calculation retains a separate exponent before applying
  the reference area. The reported Cauchy components still use binary64.
- **Orientation.** The solver checks the determinant increment formula against
  a direct expansion of the determinant of `F`. Both values must be positive
  and agree within `1e-8` relative to the direct value. The latter must exceed
  `32 eps` times the sum of the six absolute triple products. These checks can
  reject a highly compressed or ill-conditioned positive deformation.
- **Small strains.** The solver forms `X = FF^T - I = H + H^T + H H^T`
  with separate exponents. It retains product and addition residuals in
  an expansion of up to eight terms for each symmetric entry. The Frobenius
  norm of `X` is invariant under superposed rotations. When this norm is at
  most `0.006`, the solver uses the trace of `X - log(I + X)`, which starts
  at quadratic order.
  Its series through degree nine gives the shear energy term after
  multiplication by `mu/2`. Subtracting that trace from `tr(X)` gives
  `2 ln J`. With `||X||_2 <= 0.006`, the omitted terms are bounded
  by `0.006^8 / (10 (1 - 0.006))` times `tr(X^2)`. The symmetric
  Kirchhoff stress `tau = mu X + lambda ln(J) I` gives both `P = tau F^{-T}`
  and `sigma = tau/J`. This retains small quadratic strains induced by
  skew displacement gradients. For fully prescribed motion, elements
  whose displacement gradient bound is at most `1e-3` use the actual force terms
  to check the moment without an extra displacement rounding floor.
- **Energy and objective evaluation.** For larger strains the stored
  energy is evaluated in the polar stretch frame `U = R^T F` found by a bounded Newton polar iteration
  (`R <- (R + R^{-T})/2`, at most 30 iterations, orthogonality check), so a
  large superimposed rigid rotation does not cancel the energy terms. Only
  a symmetric positive definite gradient bypasses the polar iteration.
  The computed stretch is symmetrized to remove skew roundoff before
  evaluating the energy. A nonzero displacement difference times a nonzero
  shape gradient weight, or a nonzero gradient numerator divided by the
  element size, must stay in the normal binary64 range. The solver rejects
  smaller values to avoid losing finite reactions on large elements. Products
  and sums keep a separate binary exponent through integral conversion, and
  `energy_scale` sums the absolute signed contributions; after convergence the
  solver refuses an unresolved cancellation `|U| <= (32 eps / 1e-8) S` (zero
  scale at the stress-free state is accepted). The response is objective under
  finite rotations (`W`, `J` invariant; `P` and `sigma` rotate as tensors),
  which is tested analytically in both Blood and Python.
- **Newton, fractions and validation.** Each fraction starts from the previous
  accepted displacement and scaled forces/prescribed displacements, uses the
  same per-dof residual acceptance, component norms, bounded 50-correction
  Newton, 40-step backtracking line search and noise relief (restricted to
  force-free dofs in the hyperelastic path) as the plastic path,
  and only commits accepted states after every element passes
  `hyperelastic_validate` (finite values, positive `J`, finite energy and
  tangent). A zero-target fraction returns the stress-free reference `u = 0`,
  `J = 1`, zero energy and zero stress exactly. The final state prints the
  Newton iterations and accepted relative residual on the solver line, and the
  energy/determinant diagnostics above.
- **Tests.** Blood tests cover the stress-free reference, the exact 3D
  elasticity tangent at identity, finite-difference energy/stress/tangent,
  objective finite rotation, uniaxial stretch, isochoric stretch, simple shear
  and invalid `J`/material/state rejection. The binary suite adds homogeneous
  rotation and rotated-deformation objectivity, uniaxial stretch with free
  lateral contraction and free-dof equilibrium, simple shear with Cauchy stress
  versus nominal reactions, isochoric stretch, fraction history including a
  zero cycle, asymptotic quadratic Newton convergence, direct/PCG agreement,
  small-strain agreement with the linear path, an extreme-energy underflow
  bound, input/statement conflicts, inversion/zero determinant and range
  refusal. The unit-tetrahedron analytical references are closed forms or
  independent Python formulas.

## Limits

- For an auxetic hyperelastic material (`nu < 0`), the Lamé parameter
  `lambda` is negative. Under uniform compression towards zero volume,
  the negative squared logarithm term dominates and the energy is
  unbounded below. Both the solver and Python return the signed energy.
  A converged state in this regime does not establish material stability
  or physical validity. Avoid this law for severe auxetic compression.

- T4 elements are very stiff in bending (shear locking) and lock as `nu` nears 0.5.
  Refine and check convergence. There is no error estimate or convergence study.
- A small residual is not a small error on ill-conditioned models.
- The nonlinear Newton noise floor is a per-element rounding scale in N, not an error estimate or convergence proof.
  step_improves uses it during line search; final acceptance after stagnation is separate,
  primary rule unchanged: every still-failing free dof must sit at or below its floor
  (`|r_i| <= noise_i`), and in the plastic path a loaded dof also requires
  `noise_i <= 1e-8 * |external_i|` (force-free only in the hyperelastic path). Mixed element sizes
  get separate size-squared contributions summed at shared nodes, so a coarse
  element's floor can dominate a fine neighbour's roundoff at a shared dof.
- Weakly coupled systems are judged together, so a very small load can be lost in
  the residual of a much larger one coupled to it.
- Not detected: overlapping or duplicated elements, hanging nodes, duplicate
  coincident nodes (they stay disconnected, possibly a mechanism).
- The support check refuses meshes with more than 150 rigid parts (dense algebra).
- One thread by default. `CATORY_THREADS` splits the conjugate gradient only, see
  [../perf/pcg/README.md](../perf/pcg/README.md).
- No body forces, pressure loads, multiple elastic materials, mesh
  import or higher-order elements.
- Plasticity is 3D small strain, von Mises with linear isotropic hardening
  (`sy > 0`, `H >= 0`; no softening). One constant state is stored per T4
  element. Load history is driven only by explicit `fractions`; there is no
  arc-length, automatic load stepping or plastic-contact coupling. Elastic `E` and `nu` are global;
  yield stress and hardening may vary by `plastic_element`.
- Hyperelasticity is 3D total-Lagrangian compressible neo-Hookean on T4 with
  global `E` and `nu`, one constant state per element (determinant and stored
  energy), and is refused together with plasticity. It is not coupled to thermal
  expansion, damage, contact or dynamics; load history is driven only by explicit
  `fractions` (no arc-length or automatic stepping). A very large step can invert
  an element before the first Newton correction even when the final configuration
  is admissible, and a step too distorted for the bounded polar energy routine or
  backtracking fails cleanly with status 1. The polar routine is bounded and
  refuses a non-converged or non-orthogonal rotation rather than continuing.
  Cauchy stresses are evaluated in binary64; a normal-stress product below the
  normal f64 range can underflow to zero even while the energy keeps its separate
  exponent (documented limit of this increment). The mixed-material CSR check is
  not applicable to hyperelasticity because `E` and `nu` are global. No general
  buckling, near-incompressible or arbitrarily distorted-mesh accuracy bound is
  claimed; T4 shear locking remains.
- Friction contact is 3D small-strain linear elastic T4 only, with unilateral
  nodal constraints against the fixed rigid plane `z = z_node - GAP_M` (normal
  `+z`) and isotropic Euclidean-disk dry friction in `(x, y)`. At most 128
  candidate nodes are accepted; each fraction costs a bounded local active-set
  solve with cap `64 + 6 * nc` and a dense `3 * nc` system, plus `3 * nc` unit
  condensation solves once. Each fraction requires two global solves, first
  without contact forces and then with the computed nodal forces, including
  during rigid lift-off. The active-set restart heuristic and fixed cap do
  not guarantee convergence on every possible configuration; a cap hit fails
  cleanly with status 1 and no stdout. No elastic tangential compliance,
  non-associated softening, pressure or velocity dependence, moving obstacle,
  edge/face or self-contact, or coupling to hyperelasticity, plasticity,
  thermal expansion, damage or dynamics is provided. Friction is refused
  together with `hyperelastic` and `plastic`. Contact is checked against the
  final solved field and equilibrium, with relative tolerances `1e-9` for
  active decisions and `1e-8` for validation; displacement accuracy is not
  guaranteed on ill-conditioned systems. Only explicit `fractions` drive the
  contact history; there is no automatic stepping. Diagnostics are printed per
  fraction to stderr with signed tangential slip components, tolerances,
  dissipation, reaction resultants and equilibrium balances.
