# Isotropic and spectral plane-stress AT2 phase field (`PlaneModel`, English guide)

The Python package exposes the small-strain AT2 phase-field path of the Blood
`plane` solver on 3-node triangles (T3). Python only validates arguments,
writes the documented text model, runs the binary and reads its stdout and
stderr strictly. All finite-element assembly, linear solves, the nodal AT2
scalar solve, the alternating minimisation and the accepted history live in
the binary.

The default isotropic path degrades tension and compression equally.
With `at2_spectral=True`, only the positive part of the reduced in-plane
energy drives damage. Both laws retain residual stiffness. Neither
includes contact between crack faces or calibration to beam data.

SI units: m, N, Pa; `Gc` is in J/m2, the internal length in m, `eta` is
dimensionless (`0 < eta < 1`), nodal `damage` is dimensionless in `[0, 1]`,
element `mean_g` is dimensionless in `(0, 1]` and the energies are in J.
Python indices count from zero and the fraction step counts from one.

## Construction, materials and composition

```python
import catory

mesh = catory.rectangle(1.0, 0.2, 2, 2)
model = catory.PlaneModel(
    mesh, 1000.0, 0.3, 0.1,
    at2=(1e-5, 0.1, 1e-4),          # Gc, internal length, eta
    fractions=(0.5, 1.0, 0.35, 0.0, 0.8),
)
model.fix("xmin", ux=0.0)
model.fix(0, uy=0.0)
model.fix("xmax", ux=3e-4)
model.at2_crack("ymin")             # optional initial d = 1 nodes
result = model.solve()              # or solve(direct=True)
last = result.fraction_history[-1]
node = last.nodes[0]
element = last.elements[0]
print(last.fraction, last.alternations, last.elastic_energy_J,
      last.fracture_energy_J, last.total_energy_J)
print(node.damage, node.ux_m, node.uy_m, node.rx_N, node.ry_N)
print(element.mean_g)
```

`at2` is a 3-tuple `(Gc, length, eta)` with `Gc > 0`, `length > 0` and
`0 < eta < 1`, all finite; booleans, strings and sets are refused. The
properties `model.at2` (validated tuple or `None`) and the read-only
`model.at2_gc`, `model.at2_length`, `model.at2_eta` expose it. Assigning
`model.at2 = None` removes the law, unless initial cracks exist or
`at2_spectral` is active; assigning an invalid tuple or a conflicting law
raises `ModelError` and leaves the model unchanged.

`at2_spectral` is a strict boolean keyword argument of `PlaneModel`, default
`False`, also exposed as the read/write property `model.at2_spectral`. It is
`False` on the isotropic path. Setting it to `True` requires an active `at2`
tuple and `0 <= poisson < 0.5` for the global material and for every
`Material` assigned with `assign_material`; an invalid value, missing `at2`,
negative Poisson ratio or `poisson >= 0.5` raises `ModelError` atomically and
leaves the model unchanged. While `at2_spectral` is active, `assign_material`
rejects a material outside `0 <= poisson < 0.5` before changing any cell.
`to_text()` then emits exactly `at2_spectral GC LENGTH ETA` instead of
`at2 GC LENGTH ETA`; initial `at2_crack` lines, fractions, material overrides,
supports and loads compose unchanged, and toggling the option back to `False`
restores the `at2` line with the rest of the model preserved.

In the spectral path the reduced plane-stress energy density
(`lambda2D = E nu / (1 - nu^2)`, `mu = E / (2 (1 + nu))`) is split in two
dimensions from the in-plane strain `[exx, eyy, gamma_xy]` with engineering
shear `gamma_xy = 2 eps_xy`:

```
psi_plus  = lambda2D / 2 <trace eps>_+^2 + mu sum_i <eps_i>_+^2
psi_minus = lambda2D / 2 <trace eps>_-^2 + mu sum_i <eps_i>_-^2
```

where `<x>_+ = max(x, 0)`, `<x>_- = min(x, 0)` and `eps_i` are the two
in-plane eigenvalues, following `plane/src/at2_split.blood`. The returned
energy densities `psi_plus` and `psi_minus` are undegraded; the degraded
elastic energy density is `g psi_plus + psi_minus` and the degraded stress is
`g sigma_plus + sigma_minus`, so `mean_g` only degrades the positive part and
the negative part remains undegraded in energies and forces.

For a strip in uniform axial tension with free transverse edges, the
transverse strain changes as damage grows. With positive axial strain
and negative transverse strain, zero transverse stress requires

```
eyy = -g lambda2D exx / (2 mu + g lambda2D)
```

The traction test solves this equation together with the scalar damage
condition at each fraction, keeping the previous damage as a lower bound.
The elastic relation `eyy = -nu exx` holds at `g = 1`.

`model.at2_cracks` is the sorted tuple of 0-based nodes whose initial damage
is one; `model.at2_crack_nodes` is an alias. Nodes can be declared with the
constructor argument `at2_cracks=` or with `model.at2_crack(where)` (aliases
`add_at2_crack` and `crack`). `where` is a boundary group name (including Gmsh
boundary groups), a 0-based node index or an ordered iterable mixing node
indices and group names. Repeating a node is idempotent; an invalid selection
or a call without `at2` raises `ModelError` without changing the model.
`model.at2_cracks = None` clears the cracks. `to_text()` emits one
law line and one sorted `at2_crack NODE` line per cracked node
(numbered from one), so the binary receives repeated `at2_crack` statements
with initial nodal damage `d = 1`.

`at2` cannot be combined with `mazars`, `plastic` (including
`plastic_elements`, `plastic_element` and `assign_plastic`), `hyperelastic`,
`thermal_expansion` or non-empty `friction`. Every conflicting constructor
argument, setter or method call raises `ModelError` before changing the model.
An empty `frictions={}` composes with `at2`. `fractions` is validated as an
ordered iterable of finite non-negative values (sets and strings are refused);
without `fractions` one fraction at `v = 1` is solved. Each fraction scales
nodal forces and prescribed displacements by `v`; temperatures are unavailable
because `expansion` conflicts with `at2`.

`E` and `nu` may vary per T3 element through `material_element` lines built by
`model.assign_material(group, Material(...))` with a `CellGroup` from the same
mesh. Material assignments, Gmsh groups and `fix`/`clamp`/`force`/`traction`
compose exactly as on the other plane paths. Linear and other model texts are
unchanged when AT2 is inactive.

## Frictionless upper stops

On a spectral AT2 model, `model.at2_platen(node, uy=-0.0001)` sets an
upper bound on the vertical displacement at a zero-based node. Repeat
on the initially touching nodes to prescribe a downward platen travel of
0.1 mm at fraction one. At each fraction f the bound is `f * uy`. Check
`uy_m` and `ry_N` in each history record for the displacement and signed
reaction. A separated node carries zero pressure. A closed node can
transmit compression only. Keep the y component free of other constraints
and loads and provide permanent supports independently of the platen.
See the [active-set algorithm](../plane/AT2.md#unilateral-loading).

## Immutable history and records

`solve()` returns a `MechanicalResult`. For an AT2 model the stdout fields are
the final accepted displacement, degraded plane-stress `stress`, `von_mises`,
`reaction`, `equilibrium`, `iterations`, `residual`, `method` and
`factor_bytes`. The result also carries:

| Result field | Meaning |
| --- | --- |
| `fraction_history` (alias `fractions`) | tuple of frozen `At2FractionRecord`, one per accepted fraction in order; repeated fraction values stay separate records |
| `damage` (alias `at2_damage`) | per-node final nodal damage, 0-based node order |
| `mean_g` (alias `at2_mean_g`) | per-cell final elementary mean degradation, 0-based cell order |
| `at2_nodes` | final `At2NodeRecord` tuple, empty on other paths |
| `at2_elements` | final `At2ElementRecord` tuple, empty on other paths |
| `elastic_energy_J`, `fracture_energy_J`, `total_energy_J` | final energies in J, or `None` on other paths |

Each frozen `At2FractionRecord` has the fields `fraction`, 1-based `step`,
`alternations` (alias `iterations`; alternating mechanical/damage iterations),
`linear_iterations`, `sweeps` (alias `damage_iterations`; projected
Gauss-Seidel sweeps of the last scalar damage solve),
`mechanical_residual` (alias `accepted_residual_norm`), `damage_residual`,
`elastic_energy_J`, `fracture_energy_J`, `total_energy_J` (aliases `elastic_J`,
`fracture_J`, `total_J`), and `nodes`/`elements`, tuples of frozen records in
0-based order. For the isotropic default the degraded elastic energy is `integral g(d) H dA`
over the thickness, where `H = 1/2 sigma : epsilon` uses the undegraded
plane-stress elasticity in traction and compression alike. For the spectral
path it is `integral (g(d) psi_plus + psi_minus) dA` over the thickness with
the undegraded 2D spectral densities above. In both cases the fracture energy
is the AT2 functional `Gc/2 integral (d^2/length + length |grad d|^2) dA`,
integrated over the thickness, and
`total_energy_J = elastic_energy_J + fracture_energy_J`.

Each frozen `At2NodeRecord` has `node` (alias `index`), `damage`, `ux_m`,
`uy_m`, `rx_N`, `ry_N`, and the token-pair properties `displacement_m` and
`reaction_N`. Each frozen `At2ElementRecord` has `element` (alias `index`) and
`mean_g` (alias `degradation`), the exact T3 mean of
`g(d) = eta + (1 - eta) (1 - d)^2` computed from the nodal damage
`mean_g = eta + (1 - eta) * ((r0 + r1 + r2)^2 + r0^2 + r1^2 + r2^2) / 12`
with `r_i = 1 - d_i`. All records are frozen dataclasses and the tuples are
immutable; no solve mutates a previous model or history.

Damage is irreversible: every nodal value is non-decreasing from the initial
state (zero, or one for `at2_crack` nodes) through all fractions, and an
initial crack node stays exactly one. At a zero fraction the displacement and
reactions are zero, the elastic energy is zero and the damage field is retained
with its fracture energy.

## Strict diagnostics, kinematics and failures

The AT2 path writes its history to stdout before the ordinary mechanical state,
with exactly three header lines followed by one `at2_step` line, one
`at2_node` line per mesh node in 1-based order and one `at2_element` line per
mesh element in 1-based order for each accepted fraction:

```
# at2_step id fraction alternations linear_iterations sweeps mechanical_residual damage_residual elastic_J fracture_J total_J
# at2_node step node damage ux_m uy_m rx_N ry_N
# at2_element step element mean_g
at2_step ...
at2_node ...
at2_element ...
# catory plane: nodes ... elements ... dofs ...
...
```

Before returning a result, the Python parser checks all of the following and
raises `OutputError` on any violation:

- complete stdout ending with a newline and exactly one `# catory plane:`
  state header after the AT2 prefix; exact AT2 header lines; no missing, extra,
  duplicate, reordered, blank or malformed line in either section;
- exact expected fractions and consecutive 1-based step ids, 1-based node ids
  and element ids, canonical unsigned 64-bit integers (no leading zeros), and
  positive alternations `1..500` and sweeps `1..100000`;
- finite canonical numbers for every field (no nan/inf, numeric separators or
  non-zero underflow to zero);
- nodal damage bounds `[0, 1]`, exact `damage = 1` on declared initial cracks,
  non-decreasing damage at every other node, and fixed prescribed displacement
  kinematics equal to the scaled targets `value` at `fraction = 1` and
  `value * fraction` otherwise;
- each nodal reaction at every fraction against the internal forces
  recovered from the degraded stresses minus the scaled applied forces.
  The parser also checks the residual on each free component.
  It uses a common integer grid for coordinates and displacements when
  forming strain determinants and combines product exponents before
  converting forces and energies to floating point.
- every element once per fraction with `mean_g` recomputed independently from
  the nodal damage of the same fraction (`0 < mean_g <= 1`);
- non-negative `mechanical_residual` and `damage_residual` at most `1e-9`,
  non-negative energies with `total_energy_J = elastic_energy_J +
  fracture_energy_J`, and independent per-fraction energy oracles recomputed
  from the mesh, material overrides, displacements, nodal damage, thickness and
  AT2 parameters. The oracle computes strain numerators on the common integer
  grid and then applies the 2D spectral split; on the spectral path it checks
  `g psi_plus + psi_minus` and `g sigma_plus + sigma_minus` (with `psi_plus`
  and `psi_minus` undegraded) instead of the isotropic `g H` and `g sigma`.
  Nodes reactions are also checked against `g sigma_plus + sigma_minus`, and a
  spectral material outside `0 <= nu < 0.5` is rejected;
- the final fraction's `linear_iterations` and `mechanical_residual` equal the
  stdout `# solver` line; every final node displacement and reaction equals the
  ordinary stdout node line; the final degraded stresses and von Mises values
  are recomputed from the final displacement and `mean_g` (isotropic `g sigma`
  or spectral `g sigma_plus + sigma_minus`); and the stdout equilibrium
  resultants and moment agree with the final scaled loads and reactions.

Model input rejection raises `InputRejected` (status 2); a failed solve,
non-convergence or failed range/validation check raises `SolveFailed`
(status 1) with the solver diagnostic, and no stdout result. A closed pipe or
timeout raises `SolverError`.

## Example, JSON and VTU

The example [examples/at2_strip.py](examples/at2_strip.py) rebuilds the strip
of `plane/examples/at2_strip.txt` (`E = 1000 Pa`, `nu = 0.3`, thickness
`0.1 m`, `Gc = 1e-5 J/m2`, length `0.1 m`, `eta = 1e-4`) and solves fractions
`0.5 1.0 0.35 0.0 0.8`: loading, peak, partial unloading, zero load and
reloading. It writes a JSON curve and a final VTU:

```sh
PYTHONPATH=python python3 python/examples/at2_strip.py curve.json strip.vtu
python3 at2_strip.py strip.vtu         # isolated install, JSON defaults
```

The JSON file is a list with one object per fraction containing `fraction`,
`step`, `alternations`, `linear_iterations`, `sweeps`, `mechanical_residual`,
`damage_residual`, `elastic_energy_J`, `fracture_energy_J`, `total_energy_J`,
a `nodes` list (one object per node with `node`, `damage`, `ux_m`, `uy_m`,
`rx_N`, `ry_N`) and an `elements` list (one object per cell with `element` and
`mean_g`). The complete immutable per-fraction history is therefore available
for curves and checks. The VTU file uses the usual layout
(`displacement_m`, `reaction_N`, `stress_Pa`, `von_mises_Pa`) plus the nodal
`damage` scalar field in `PointData` and the elementary `mean_g` scalar field
in `CellData`, both for the final accepted state. `kappa` is not emitted and
other paths do not emit `mean_g` or nodal `damage`.

## Tests and limits

The isotropic tests are bounded end-to-end runs of the real binary, including
both PCG and sparse direct (`--direct`) solves:

```sh
PYTHONPATH=python python3 -m unittest python.tests.test_at2_plane -v
```

They compare independent homogeneous tension and compression strip oracles
(including loading, peak, unloading, zero load, reloading, energy decomposition
and irreversibility), a force-driven triangle oracle, crack node selections and
material overrides on cell groups, immutability and aliases, PCG/direct
agreement, the JSON/VTU example, and malformed, truncated or inconsistent
diagnostics (ids, dimensions, kinematics, mean_g, residuals, energy oracles,
final solver/stress/reaction/equilibrium consistency and crack
irreversibility).

The spectral Python tests are in `python/tests/test_at2_spectral.py`:

```sh
PYTHONPATH=python python3 -m unittest python.tests.test_at2_spectral -v
```

Their validation, independent-oracle and synthetic-diagnostics tests need no
solver and check the strict boolean and `at2_spectral` text composition,
`at2_spectral` required with `at2`, `0 <= nu < 0.5` for every material
(including later material assignments and atomic failures), closed-form
tension, compression, shear and rotated states, weak principal compression,
tiny-strain energy retention, a synthetic spectral history replay, and
rejection of isotropic energies/stresses, altered reactions, altered `mean_g`
and truncated or inconsistent output. The `SpectralEndToEnd` class checks PCG and direct
traction cycles, compression, shear, immutable history and VTU export.
At 0.15 mm travel the strip follows the homogeneous solution. At
0.30 mm damage can localize, so the high-load test checks work,
irreversibility and energy against the homogeneous comparison state.

Limits: small-strain plane stress on T3 with one continuous nodal damage field
and degradation `eta + (1 - eta)(1 - d)^2`. The default isotropic path has no
tension/compression split; the optional spectral path splits only the reduced
2D plane-stress energy, not a 3D spectral reduction. There is no crack-face
contact closure, regularization beyond the AT2 length, plasticity, thermal
expansion, friction, finite strain or dynamics coupling. The
alternating minimisation is strictly bounded (500 alternations, 100000
Gauss-Seidel sweeps, `1e-9` accepted residuals) and may fail explicitly on
difficult meshes or conditioning. Only explicit `fractions` are solved, with
no automatic stepping or arc-length control. These strip and triangle checks do not validate structural failure
against experiment. See
[plane/README.md](../plane/README.md) for the Blood AT2 kernel and coupling.
