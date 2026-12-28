# Isotropic AT2 fracture in plane stress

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

## Solution and output

Each fraction scales applied forces and prescribed displacements.
The solver alternates a linear mechanical solve with a scalar
quadratic minimization at fixed displacement. The scalar problem uses
the consistent triangle mass matrix and projected Gauss-Seidel sweeps.
Its lower bound is the previous accepted nodal damage throughout the
fraction. The upper bound is one. Free phase-field boundaries have
zero normal flux.

The mechanical check reconstructs nodal forces from the degraded element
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
