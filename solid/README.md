# Catory solid

3D linear isotropic elasticity and small-strain von Mises plasticity with linear
isotropic hardening, 4-node tetrahedra (T4), written in Blood.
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
```

`../workspace.blood` links the `fem`, `plane` and `solid` packages.

## Model file

Same format as `plane`, without `thickness` and with a third coordinate.
One statement per line, fields separated by spaces or tabs, `#` starts a comment.
Statements may come in any order. SI units: m, N, Pa.

| Statement | Meaning |
| --- | --- |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5` |
| `plastic sy H` | optional, once; enables small-strain 3D von Mises plasticity for every element by default, `sy > 0` Pa, `H >= 0` Pa |
| `plastic_element id sy H` | optional, once per element; overrides `sy` and `H` for the T4 element `id`; requires a `plastic` line |
| `fractions v1 v2 ...` | optional, once; solve the load history at the load/displacement fractions `v_k`, each finite and `>= 0` |
| `node id x y z` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3 n4` | ids are 1, 2, 3, ... in file order; either orientation |
| `fix node x\|y\|z u` | prescribed displacement, once per node and axis |
| `force node x\|y\|z f` | total nodal force in N; repeated lines add up (exact sum, rounded once) |

Element override ids are 1-based and follow the `element` lines; the
`plastic_element` statements may appear in any order, including before the mesh.
A duplicate override or an unknown element id is refused. `plastic_element`
requires a `plastic` line. Without `plastic` the model stays linear elastic and
`fractions` still drives the linear solver at each fraction. With `plastic`, each
element has one accepted history (six plastic-strain Voigt components and the
accumulated plastic strain `p`), kept across fractions. At fraction `v` every
nodal force and prescribed displacement is multiplied by `v`. Without `fractions`
there is one solve at fraction 1. Elastic properties are global; `plastic_element`
overrides only the yield stress and hardening modulus.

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

`rx`, `ry`, `rz` are `K u - f`: the support reaction on a fixed dof, the force
residual (near zero) on a free one. Stresses are constant per element; they are
Voigt components `(sxx, syy, szz, sxy, syz, szx)` with engineering shear
strains, and `von_mises` is `sqrt(3/2 s:s)` of the deviator.

With `plastic` or with `fractions`, per-fraction diagnostics go to stderr only, as
`#` comment lines; stdout keeps the same records and byte format for the final
accepted state:

```
# fraction V: iteration K residual_norm R        (nonlinear Newton, each evaluation)
# fraction V: newton iterations N accepted_residual_norm R
# fraction V: newton iterations 0 accepted_residual_norm R   (linear fractions)
```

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

## Limits

- T4 elements are very stiff in bending (shear locking) and lock as `nu` nears 0.5.
  Refine and check convergence. There is no error estimate or convergence study.
- A small residual is not a small error on ill-conditioned models.
- Weakly coupled systems are judged together, so a very small load can be lost in
  the residual of a much larger one coupled to it.
- Not detected: overlapping or duplicated elements, hanging nodes, duplicate
  coincident nodes (they stay disconnected, possibly a mechanism).
- The support check refuses meshes with more than 150 rigid parts (dense algebra).
- One thread by default. `CATORY_THREADS` splits the conjugate gradient only, see
  [../perf/pcg/README.md](../perf/pcg/README.md).
- No body forces, pressure loads, thermal loads, multiple elastic materials, mesh
  import or higher-order elements.
- Plasticity is 3D small strain, von Mises with linear isotropic hardening
  (`sy > 0`, `H >= 0`; no softening). One constant state is stored per T4
  element. Load history is driven only by explicit `fractions`; there is no
  arc-length, automatic load stepping or contact. Elastic `E` and `nu` are global;
  yield stress and hardening may vary by `plastic_element`.
