# Isotropic and spectral AT2 fracture in plane stress

From the plane directory, run the prescribed displacement cycle with

```sh
make plane
./build/plane examples/at2_strip.txt > cycle.txt
./build/plane --direct examples/at2_strip.txt > direct.txt
```

The example is a verification problem with synthetic material parameters.
Adding `at2_crack 2` seeds a fully damaged node on the lower edge. This
changes the spatial distribution of damage and the force response.

## Model and energy

Use `at2 Gc ell eta` once. The fracture energy per unit area Gc (J/m²)
and length ell (m) must be positive. The dimensionless residual stiffness
ratio eta lies strictly between zero and one. Use `at2_crack NODE` once
per seed, with a one-based node number. Other nodes start at zero.
Materials can vary by triangle through `material_element`. The AT2 parameters
are global. Plasticity, Mazars damage, expansion, hyperelasticity and
friction cannot be combined with this option.

For strongly auxetic materials, the coupled solver rejects a normal
stiffness block with condition number above 10⁶, i.e. for negative
Poisson ratio ν when (1 − ν)/(1 + ν) > 10⁶. Near −1 the two normal
stress contributions can nearly cancel. The same loss of precision
affects stiffness assembly even when the reported residual is zero.

For each triangle, H is the current undamaged elastic energy density
in plane stress. The nodal field d varies linearly over the triangle.
The two energies integrated over the physical volume are

- elastic energy with density `H [eta + (1 - eta)(1 - d)^2]`
- fracture energy with density `Gc/2 [d²/ell + ell |grad d|²]`

The degradation affects tension and compression equally. This can drive
damage in compressed zones. Residual stiffness transmits some force even
at d = 1. The energy sum excludes external work. A seed contributes
fracture energy from the first equilibrium state.

## Spectral option

Replace the isotropic law line with `at2_spectral Gc ell eta`. Each
material must satisfy 0 ≤ ν < 0.5. The [Python guide](../python/AT2.md)
defines the split of the reduced two-dimensional plane-stress energy.
The elastic density becomes `g psi_plus + psi_minus`. Only `psi_plus`
drives the damage solve. Negative principal strains can coexist with
positive ones, so a compressive load need not imply zero damage.

The spectral solver uses a semismooth Newton iteration at fixed damage
with up to 50 corrections and 40 backtracking trials per correction.
At a zero eigenvalue or trace, the tangent uses the average of both
one-sided derivatives. The relative Newton target is 1e-11. The
coupled state must satisfy the mechanical tolerance 1e-10 and the
projected damage tolerance 1e-9. A failed step aborts the history.
Each free equation uses the magnitudes of its current force terms and
applied load. Only the matching tangent rows contribute a roundoff
allowance for cancellation within a stress component. This includes the effect of
rounding free displacements when strains nearly cancel. When this
allowance determines acceptance, the solver probes the free coordinate
in the direction of the force defect. The additional allowance is capped
at 0.75 times the force change for that floating-point step. This avoids
using compressive stiffness to accept a missing tensile increment at a
branch boundary. Python repeats the directional check with `nextafter`.
A single-coordinate probe can also excite a stiff shear mode that is
absent from a joint translation. Before accepting a state that needs
the allowance, Newton checks the coupled displacement correction.
This includes zero displacement coordinates whose error bound depends
on neighboring nodes. When every corrected coordinate rounds to its
current value or an adjacent float, the solver tries all neighboring
displacements that reduce their own force defects
individually. If they interfere, it retries the best individual change.
The maximum normalized residual must decrease, or stay equal while the
sum of normalized residuals decreases. The stopping tolerance still
applies to the maximum.
If the entire correction rounds away within the Newton tolerance, the
solver also tests a common shift along each free axis using the largest
local floating-point spacing. This preserves relative displacements across
a change of exponent. Python checks the resultant on each connected
group of free nodes along the same axis.

Even a balanced resultant can hide opposite nodal defects. If accepting
a free equation requires the displacement roundoff allowance and the
defect reaches the magnitude of the nonzero applied nodal load, both
the solver and the reader reject the state. This can occur when a
large rigid motion makes a small shear strain unrepresentable.
The check against reconstructed reactions keeps its original tolerance.

The scale of each equation changes with the stress state. The line
search accepts a full Newton step when it reduces the largest absolute
free force defect by more than 90%, even if a shrinking denominator
masks that decrease. At a change of spectral branch a Newton trial
can also be accepted when the residual
work along the correction is still positive, indicating a downhill
direction for the convex fixed-damage energy. The final equilibrium
and damage checks still apply.
At fixed damage, an equilibrium near the floating-point limit may still
change a few coordinates at each iteration. For a full coupled correction,
the solver can retain the current state when both endpoints meet the
Newton target and both force residuals are at most 1e-10 without the
displacement allowance. At the 50-correction limit the solver accepts
only if the force residual without that allowance meets 1e-10 and no
applied load is unresolved. At that cap, or after an ordinary line-search
failure, it may instead recover the best earlier iterate that met both
final mechanical bounds (1e-10) without an unresolved load, after
recomputing that state and its residuals. Range failures and other update
errors are never hidden, and the normal Newton path is unchanged. The
final state is checked after the damage update. If the force balance then
needs the displacement allowance, the coupled correction must have been
checked at the same degradation.

After the cap or an ordinary line-search failure, the solver also runs a
bounded deterministic one-ulp fallback search restricted to maximum-force
equations and their T3 element neighborhoods, excluding prescribed degrees of
freedom. Both directions are tried, and each accepted move recenters the
search. If single-ulp moves reach a local minimum, a bounded pair search over
two distinct one-ulp moves in the same critical neighborhood tries to escape
it. The fallback returns a mechanical state only after a fresh evaluation meets
both original force criteria with no unresolved load. The outer loop checks
damage bounds and convergence separately. Equal primary scores are
ordered by the force residual, fewer tied maximum-force equations, then the
sum of the two residual maxima; a move that only lowers a non-dominant
component is not committed. The total is capped at 512 full evaluations,
including the committed fresh final check, and pair work uses the same
remaining budget. A range error discards only the affected trial.
Exhaustion or lack of improvement leaves the starting state intact and returns
the original mechanical failure. Priority follows the
critical neighborhood, but element traversal, degree-of-freedom numbering and
tied candidates can still affect the path. There is no convergence guarantee.
The 17-way tie test allows either verified success or safe refusal.
The 520-way tie test requires a safe refusal on exhaustion. The fallback does
not change the model, thresholds or accepted history.

The same records are emitted for both laws.

## Unilateral loading

For `at2_spectral`, add one `at2_platen NODE UY` per candidate. UY is a
signed displacement in metres. A flat platen moving down 0.1 mm at full
load uses UY = -0.0001 on each initially touching top node. At fraction f
the admissible gap is `f UY - uy >= 0`. The vertical reaction is
nonpositive and must vanish across a positive gap. There is no tangential
constraint from the platen. The nodes must have no other y displacement or
y force. Permanent supports must prevent rigid motion even if all stops
open. The free count in the header excludes only permanent prescriptions.

The active set starts closed and carries over between alternations and
fractions. For frozen damage, the solver closes the first penetrating
node or, if feasible, releases the first tensile node in input order.
Each change triggers another equilibrium solve. Failure to stabilize in
4 N + 1 solves for N candidates aborts the history. After updating damage
the solver checks the reaction signs again before accepting the fraction.
Open stops report zero y reaction after the free residual check.

Intermediate alternations can encounter a rounding limit in a weakly
loaded equation. After six Newton corrections with platen candidates,
a full correction that changes a displacement may supply a provisional
iterate if both endpoints meet the 1e-11 Newton target with the directional
rounding checks and neither loses an applied nodal load. This lets the
damage iteration proceed without committing a fraction. If the mechanical
iterate was provisional, the updated state must meet the 1e-10 force
bound **without** the displacement allowance before acceptance. The
damage and contact checks apply unchanged.

The candidate list and normals stay fixed. This approximation does not
track a rolling cylinder, sliding across element boundaries or contact
between crack faces. The [triangle checks](tests/test_at2_platen_mechanics.py)
exercise lift and recontact as damage reduces transverse contraction.

## Solution and output

Each fraction scales applied forces and prescribed displacements.
The solver alternates a linear mechanical solve with a scalar
quadratic minimization at fixed displacement. The scalar problem uses
the consistent triangle mass matrix and projected Gauss-Seidel sweeps.
Its lower bound is the previous accepted nodal damage throughout the
fraction. The upper bound is one. Free phase-field boundaries have
zero normal flux.

The isotropic mechanical check reconstructs nodal forces from the degraded element
stresses independently of the assembled stiffness matrix. A rigid rotation
can otherwise hide a small extension in the matrix product. At fixed
damage the solver makes up to three linear corrections with zero prescribed
increments. The final stress check uses the updated damage. The force scale
includes a rounding allowance for cancellation between the two normal
strain terms in the plane-stress law. This allowance vanishes at zero
Poisson ratio, where transverse extension cannot affect the normal stress
in the other direction.

A fraction allows 500 alternations and each scalar solve allows 100000
sweeps. The scalar residual target is 1e-10. Acceptance also requires
a maximum nodal update of 1e-10 or less and mechanical and independently
checked phase residuals at most 1e-9. A numerical range failure or a
failed solve stops the calculation before any history is printed.
Large opposing stiffness contributions can trigger a conservative
precision rejection. A nonzero edge projection that becomes zero or
subnormal when scaled by the triangle size also triggers a range error.
Such a projection can contribute a finite nodal reaction. The scale is
the largest absolute component of all three edges. Area and strain recovery
use the same compensated determinant of the input coordinates. Scaling
after accumulation preserves the area of nearly collinear triangles.
For a nonzero physical shape gradient component the solver requires at
least 1.0001 times the smallest normal binary64 value. This conservative
margin accounts for cancellation in the determinant and rounding in the
two divisions near underflow.

Convergence checks stationarity under the bounds.
They give no guarantee of finding a global energy minimum.

Standard output starts with three record types for each accepted step.
The step and mesh indices start at one. Column names appear in the file.

- `at2_step` gives the fraction, alternation count, linear iterations including corrections and
  scalar sweeps in the last alternation, residuals and elastic, fracture and total energies in J.
- `at2_node` gives d, displacements in m and reactions in N.
- `at2_element` gives the element mean degradation multiplying stiffness.

The usual final node and element tables follow the history. The program
keeps all accepted steps in memory, so storage grows with the product of
the step count and mesh size.

## Checks and limits

For homogeneous uniaxial tension the unconstrained solution is
`d = 2(1-eta)H / (Gc/ell + 2(1-eta)H)`. The cycle tests compare the
running maximum of this value, energies and reactions against both linear
solvers. On the seeded strip they also integrate d² by edge midpoint
quadrature and check twice the elastic energy against reaction work.

For a prescribed straight crack at x = 0 on a strip extending to x = ±4,
with unit width, thickness, Gc and ell and zero driving energy, the exact
profile is `cosh(4-|x|)/cosh(4)`. Its fracture energy is `tanh(4)`.
The scalar tests refine the longitudinal direction from 8 to 64 intervals
per half-strip. Energy errors decrease roughly fourfold per refinement.
The nodal check uses a bound proportional to the longitudinal spacing
because the transverse direction stays coarse. These checks do not
establish mesh convergence of a propagating crack or agreement with
a concrete bending experiment.
