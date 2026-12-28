# Local plane-stress Mazars damage (`PlaneModel`, English guide)

The Python package exposes the local plane-stress Mazars damage path of the
Blood `plane` solver on 3-node triangles (T3). Python only validates arguments,
writes the documented text model, runs the binary and reads its stdout and
stderr strictly. All finite-element assembly, the secant solve, the Mazars
constitutive kernel and the accepted per-element history live in the binary.
This is local isotropic scalar damage with `beta = 1`, not a nonlocal or
crack-regularized model and not an experimental validation.

SI units: m, N, Pa; `kappa` and equivalent strain are dimensionless, `damage`
and the two weights are dimensionless. Python mesh indices count from zero and
the fraction step counts from one.

## Construction, materials and composition

```python
import catory

mesh = catory.rectangle(1.0, 0.2, 2, 2)
model = catory.PlaneModel(
    mesh, 1000.0, 0.3, 0.1,
    mazars=(1e-4, 0.5, 2000.0, 1.34, 2537.0),   # K0 AT BT AC BC
    fractions=(0.5, 1.0, 0.35, 0.0, 0.8),
)
model.fix("xmin", ux=0.0)
model.fix(0, uy=0.0)
model.fix("xmax", ux=3e-4)
result = model.solve()                 # or solve(direct=True)
last = result.fraction_history[-1]
element = last.elements[0]
print(last.fraction, last.iterations, last.sum_rx_N)
print(element.kappa, element.damage, element.eps_eq,
      element.alpha_t, element.alpha_c, element.d_t, element.d_c)
```

`mazars` is a 5-tuple `(K0, AT, BT, AC, BC)`: `K0 > 0` and the four branch
parameters are non-negative finite numbers. `AC` may exceed one (for example
`1.34` with `BC = 2537`); branch values are clamped to `[0, 1]`, as described in
[plane/README.md](../plane/README.md). The property `model.mazars` returns the
validated tuple or `None`. `model.mazars = None` removes the law; assigning an
invalid tuple raises `ModelError` and leaves the model unchanged.

`mazars` cannot be combined with `plastic` (including `plastic_elements`,
`plastic_element` and `assign_plastic`), `hyperelastic`, `thermal_expansion`
or `friction`. Every conflicting constructor argument or setter or method call
raises `ModelError` before changing the model. `fractions` is validated as an
ordered iterable of finite non-negative values (sets and strings are refused);
without `fractions` one fraction at `v = 1` is solved. Each fraction scales
nodal forces and prescribed displacements by `v`; temperatures are unavailable
because Mazars cannot be combined with `expansion`.

The damage parameters are global, while `E` and `nu` may vary per T3 element
through `material_element` lines built by `model.assign_material(group,
Material(...))` with a `CellGroup` from the same mesh. Material assignments,
Gmsh boundary groups and `fix`/`clamp`/`force`/`traction` compose exactly as on
the other plane paths. `to_text()` emits the `mazars K0 AT BT AC BC` line,
optional `material_element` lines and `fractions v1 v2 ...`; linear and
plastic model text is unchanged and a conflicting call leaves `to_text()`
unchanged.

## Immutable history and records

`solve()` returns a `MechanicalResult`. For a Mazars model the stdout fields
are the final accepted displacement, damaged plane-stress `stress`, `von_mises`,
`reaction`, `equilibrium`, `iterations`, `residual`, `method` and
`factor_bytes`. The result also carries:

| Result field | Meaning |
| --- | --- |
| `fraction_history` (alias `fractions`) | tuple of frozen `MazarsFractionRecord`, one per accepted fraction in order; repeated fraction values stay separate records |
| `damage` (alias `mazars_damage`) | per-cell final combined damage, 0-based cell order |
| `kappa` (alias `mazars_kappa`) | per-cell final irreversible history, 0-based cell order |
| `mazars_elements` | final `MazarsElementRecord` tuple, empty on other paths |

Each frozen `MazarsFractionRecord` has the fields `fraction`, 1-based `step`,
`iterations` (secant corrections; `0` is valid; aliases `newton_iterations`
and `secant_iterations`), `accepted_residual_norm`, `sum_rx_N`, `sum_fy_N`
and `elements`, a tuple of frozen `MazarsElementRecord` in 0-based cell order.
The reaction sums cover driven prescribed degrees of freedom (non-zero
prescribed value before fraction scaling), not element stresses.

Each frozen `MazarsElementRecord` has `element` (0-based, alias `index`),
`kappa`, `damage`, `eps_eq` (alias `equivalent_strain`), `alpha_t`,
`alpha_c`, `d_t` (alias `damage_t`) and `d_c` (alias `damage_c`).
`kappa = max(previous kappa, eps_eq)` never decreases. Damage depends on the
direction through the tension/compression weights `alpha_t` and `alpha_c` and
is not required to decrease or increase monotonically. At `eps_eq = 0` both
weights and the current damage are zero, while `kappa`, `d_t` and `d_c` retain
the history. A zero-target fraction returns `u = 0`, zero stress, zero weights
and zero damage while preserving `kappa`. All records are frozen dataclasses
and the tuples are immutable; no solve mutates a previous model or history.

## Strict diagnostics, reactions and failures

The solver writes one trace, one line per element and one summary per accepted
fraction to stderr, with the 1-based step disambiguating repeated fractions:

```
# fraction V: mazars step S iteration K residual_norm R
# fraction V: mazars step S element E kappa K damage D eps_eq EE alpha_t AT alpha_c AC d_t DT d_c DC
# fraction V: mazars step S iterations N accepted_residual_norm R sum_rx_N FX sum_fy_N FY
```

Before returning a result, the Python parser checks all of the following and
raises `OutputError` on any violation:

- exact expected fractions and step numbers, consecutive secant traces starting
  at iteration zero, at most 100 iterations, and trace order before the element
  lines and summary;
- every mesh element once per fraction, in 1-based element order, finite
  non-finite-free canonical numbers (no nan/inf, numeric separators or
  non-zero underflow to zero), positive or zero `kappa` and `eps_eq`, and
  physical bounds for weights, damage and branch values;
- `kappa = max(previous kappa, eps_eq)` with non-decreasing history per
  element; when `eps_eq > 0`, `alpha_t + alpha_c = 1`; when `eps_eq = 0`,
  `alpha_t = alpha_c = damage = 0`;
- the branch laws `d_t = D_t(kappa)` and `d_c = D_c(kappa)` from the model
  parameters and `damage = alpha_t d_t + alpha_c d_c`, clamped to `[0, 1]`;
- a zero fraction is exactly stress-free (zero iterations, accepted residual,
  reaction resultants, equivalent strain, weights and damage) and preserves
  `kappa`;
- summary iterations and accepted residual match the last trace; timing lines
  are accepted only between steps; missing, extra, duplicate, reordered,
  blank or malformed lines are refused;
- the final summary iteration count and accepted residual equal the stdout
  `# solver` line; its `sum_rx_N`/`sum_fy_N` equal the sums of final stdout
  support reactions on the driven prescribed dofs (non-zero target before
  scaling); and the stdout equilibrium resultants and moment agree with the
  final scaled loads and reactions.

Model input rejection raises `InputRejected` (status 2); a failed solve,
non-convergence or failed range/equilibrium check raises `SolveFailed`
(status 1) with the solver diagnostic naming the fraction and iteration, and
no stdout result. A non-convergent force-controlled step past the peak is
reported honestly rather than accepted; a closed pipe or timeout raises
`SolverError`.

## Example, JSON and VTU

The example [examples/mazars_strip.py](examples/mazars_strip.py) rebuilds the
strip of `plane/examples/mazars_strip.txt` (`E = 1000 Pa`, `nu = 0.3`,
thickness `0.1 m`, `K0 AT BT AC BC = 1e-4 0.5 2000 1.34 2537`) and solves
fractions `0.5 1.0 0.35 0.0 0.8`: loading, peak, unloading, zero load and
reloading. It writes a JSON curve and a final VTU:

```sh
PYTHONPATH=python python3 python/examples/mazars_strip.py curve.json strip.vtu
python3 mazars_strip.py strip.vtu       # isolated install, JSON defaults
```

The JSON file is a list with one object per fraction containing `fraction`,
`step`, `iterations`, `residual`, `sum_rx_N`, `sum_fy_N` and an `elements`
list. Each element object stores `element`, `kappa`, `damage`, `eps_eq`,
`alpha_t`, `alpha_c`, `d_t` and `d_c`, so the complete immutable per-fraction
and per-element history is available for curves and checks. The VTU file uses
the usual layout (`displacement_m`, `reaction_N`, `stress_Pa`, `von_mises_Pa`)
plus two scalar cell arrays: `damage` and `kappa`, in cell order, for the
final accepted state. Other paths do not emit these arrays.

## Tests and limits

The tests are bounded end-to-end runs of the real binary, including both PCG
and sparse direct (`--direct`) solves:

```sh
PYTHONPATH=python python3 -m unittest python.tests.test_mazars_plane -v
```

They compare independent uniaxial tension/compression and shear oracles
(including the out-of-plane `ezz` contribution and `AC > 1` clamping), check
unloading, zero-load damage zero with retained `kappa`, reloading below the
peak, direction-dependent weights, immutability, material overrides on cell
groups, PCG/direct agreement, the JSON/VTU example, clean non-convergence and
malformed or inconsistent diagnostics, reactions, equilibrium and solver
lines.

Limits: small-strain plane stress on T3 with one local scalar history per
element, fixed `beta = 1`, no regularization or nonlocal averaging, no crack
closure or unilateral stiffness recovery, no plasticity, thermal, contact,
finite-strain or dynamic coupling. Softening is mesh dependent; explicit
`fractions` only, with no automatic stepping or arc-length control. The secant
iteration is bounded (100 corrections, 40 line-search attempts) and may fail
on force-controlled steps past the peak or at zero secant stiffness (`D = 1`).
`AC > 1` branch values are clamped to `[0, 1]`; `material_element` overrides
`E` and `nu` per element but not the damage parameters. See
[plane/README.md](../plane/README.md) for the constitutive equations, solver
tolerances and validation scope.
