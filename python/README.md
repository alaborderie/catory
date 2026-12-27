# catory (Python)

Builds plane stress, 3D elasticity and steady conduction models, runs the Catory
Blood solvers on them and exports the results for ParaView. No dependency beyond
Python 3.9+. The package does no finite element computation itself: it writes
the solvers' text model files and reads their text output.

## Install

Build the solvers first (needs Blood and Clang), then install the package.
From the repository root:

```sh
make -C plane plane && make -C solid solid && make -C thermal thermal
python3 -m venv .venv
.venv/bin/pip install ./python
export CATORY_HOME="$PWD"
.venv/bin/python python/examples/thermal_plate.py plate.vtu
```

The wheel contains no binary. Each solver is looked up as: the `binary=` argument
of `solve`, then `$CATORY_PLANE` / `$CATORY_SOLID` / `$CATORY_THERMAL`, then
`$CATORY_HOME/<name>/build/<name>`, then the source tree (editable install, or
`PYTHONPATH=python`). `PATH` and the current directory are not searched.

## Use

See the [French guide to scripting and field exchange](SCENARIOS.md).

```python
import catory

mesh = catory.rectangle(1.0, 0.1, nx=80, ny=8)          # m
model = catory.PlaneModel(mesh, young=210e9, poisson=0.3, thickness=0.01)
model.clamp("xmin")
model.traction("xmax", ty=-1e6)                          # Pa
result = model.solve()
print(min(u[1] for u in result.displacement))           # m
result.write_vtu("beam.vtu")
```

Units are SI. **All Python indices count from 0**; model files and solver
messages count from 1.

### Meshes

| Call | Mesh | Boundary groups |
| --- | --- | --- |
| `rectangle(length, height, nx, ny, origin=(0, 0))` | T3, `2 nx ny` triangles | `xmin xmax ymin ymax` |
| `box(length, width, height, nx, ny, nz, origin=(0, 0, 0))` | T4, `6 nx ny nz` tetrahedra | `xmin xmax ymin ymax zmin zmax` |
| `Mesh(points, cells, boundaries=None)` | your own | your own |

Generated meshes are conforming and positively oriented. Wherever a method takes
`where`, give a group name, a node index or an iterable of node indices, e.g.
`[i for i, (x, y) in enumerate(mesh.points) if x == 0]`.

### Models

| Model | Methods |
| --- | --- |
| `PlaneModel(mesh, young, poisson, thickness)` (plane **stress**) | `fix(where, ux=, uy=)`, `clamp(where)`, `force(node, fx=, fy=)`, `traction(group, tx=, ty=)`, `assign_material(group, material)`, `thermal_expansion(result, alpha=None, reference, unit="K")` |
| `SolidModel(mesh, young, poisson)` | `fix`, `clamp`, `force`, `traction` with `uz=`, `fz=`, `tz=` |
| `ThermalModel(mesh, conductivity, thickness=None, temperature_unit="K")` | `temperature(where, T)`, `flux(group, q)`, `source(q, cells=None)`, `assign_material(group, material)` |

- `force` is in N on one node; `traction` is in Pa on boundary facets and is
  turned into equivalent nodal forces. There is no pressure or body force.
- `flux` is in W/m2 and **positive into the body**. `source` is in W/m3.
  A boundary without condition is adiabatic.
- `thickness` is required for a 2D thermal model and refused in 3D.
- A traction is converted with the thickness the model has when it is written,
  so `model.thickness` may be changed between two solves.
- A call that raises `ModelError` leaves the model unchanged.
- Loads add up. Prescribing the same value twice is allowed (shared corners);
  two different values on one node raise `ModelError`.

`model.to_text()` returns the model file. `model.solve(binary=None, workdir=None,
timeout=None, direct=False)` runs it; with `workdir`, `model.txt` and `results.txt`
stay there.

### Materials and cell groups

`Material` is an immutable, shareable isotropic property set in SI units:
`conductivity` in W/(m K), `young` in Pa, `poisson` dimensionless and `alpha`
in 1/K. Give at least one property. `young` and `poisson` go together, `alpha`
needs them, and values are checked at construction (`k > 0`, `E > 0`,
`-1 < nu < 0.5`, finite numbers). A material with only `conductivity` serves
`ThermalModel`; one with `young` and `poisson` serves `PlaneModel`.

A `CellGroup` is an immutable set of 0-based cell indices tied to one mesh
(`mesh.cell_group(cells)` or `CellGroup(mesh, cells)`). Empty groups, duplicate
indices and out-of-range indices raise `ModelError`. Cells are kept sorted.
The same group and material objects can be reused by several models on the same
`Mesh` object.

`model.assign_material(group, material)` assigns the material to every cell of
the group. The model's global conductivity or material stays mandatory and
serves as the fallback for cells without an assignment. In the model file each
assigned cell gets a 1-based `conductivity_element id k` (thermal) or
`material_element id E nu` (plane). Assigning the same material again to an
overlapping cell is idempotent; assigning a different material to an already
assigned cell raises `ModelError` naming the conflicting cell, and leaves the
model unchanged.

```python
import catory

mesh = catory.rectangle(0.4, 0.2, 2, 2)
low_cells = [i for i, nodes in enumerate(mesh.cells)
             if sum(mesh.points[n][1] for n in nodes) / len(nodes) < 0.1]
lower = mesh.cell_group(low_cells)
upper = mesh.cell_group(i for i in range(len(mesh.cells)) if i not in low_cells)

steel = catory.Material(conductivity=10.0, young=210e9, poisson=0.30, alpha=12e-6)
upper_material = catory.Material(conductivity=30.0, young=70e9, poisson=0.33, alpha=24e-6)

heat = catory.ThermalModel(mesh, conductivity=10.0, thickness=0.01,
                           temperature_unit="degC")
heat.assign_material(lower, steel)
heat.assign_material(upper, upper_material)
heat.temperature("ymin", 100.0)
heat.temperature("ymax", 20.0)
field = heat.solve()          # exact interface 40 degC, flux +6000 W/m2 upward

plane = catory.PlaneModel(mesh, young=210e9, poisson=0.30, thickness=0.01)
plane.assign_material(lower, steel)
plane.assign_material(upper, upper_material)
plane.fix("xmin", ux=0.0)
plane.fix(0, uy=0.0)          # remove vertical rigid translation
plane.thermal_expansion(field, reference=20.0, unit="degC")
response = plane.solve()
print(response.equilibrium)
```

Reuse the same mesh, groups and materials with substituted materials on another
model, for example swapping the two conductivities gives an exact interface at
80 degC. Material assignments are serialized only as local element lines; the
global values stay present.

### Direct solver

`solve(direct=True)` factorizes the matrix (sparse LDLt, factor limited to
512 MiB) instead of iterating; `solve(direct=2048)` sets the limit in MiB. A
factor above the limit raises `SolveFailed`. `result.method` is `"cg"` or
`"ldlt"`, and `result.factor_bytes` is the size of the factor (0 with `"cg"`;
the largest one when `thermal` solves several systems). Peak memory is higher
than the factor. When to use it: [fem/DIRECT.md](../fem/DIRECT.md).

The threads of the conjugate gradient in `plane` and `solid` are chosen with the
`CATORY_THREADS` environment variable, inherited by the solver process (default 1,
see [perf/pcg/README.md](../perf/pcg/README.md)).

### Results and ParaView

| Result field | Unit | VTU array |
| --- | --- | --- |
| `displacement` (node) | m | `displacement_m` |
| `reaction` (node, mechanics) | N | `reaction_N` |
| `stress` (cell): plane `sxx syy sxy`; solid `sxx syy szz sxy syz szx` | Pa | `stress_Pa`, 6 components `XX YY ZZ XY YZ XZ` |
| `von_mises` (cell) | Pa | `von_mises_Pa` |
| `temperature` (node) | K or degC | `temperature_K` or `temperature_degC` |
| `reaction` (node, thermal) | W | `reaction_W` |
| `flux` (cell), `q = -k grad T` | W/m2 | `heat_flux_W_m2` |

Results also carry `iterations`, `residual`, `method`, `factor_bytes`, and `equilibrium` (mechanics) or
`energy` (thermal). `write_vtu(path)` writes an ASCII `.vtu`. To see the deformed
shape in ParaView, apply *Warp By Vector* on `displacement_m`.

For heat totals read `energy`: a nodal `reaction` carries the rounding of the
node's summed load (see the [thermal README](../thermal/README.md)).

`temperature_unit` is only a label: conduction depends on temperature
differences, so nothing is converted.

### Thermal expansion in plane stress

Use the [coupled plate example](examples/thermoelastic.py) to pass a solved
temperature field directly to a T3 mechanical model.

```python
field = heat.solve()
plane.thermal_expansion(field, alpha=12e-6, reference=293.15, unit="K")
response = plane.solve()
```

The two models must have identical ordered points and cells. Supply the
same plate thickness to both models and set the mechanical supports explicitly.
The reference is the stress-free temperature in K (default) or degC. The
transfer converts the field to that unit and copies its values. A later
call replaces the previous field. The expansion coefficient is in 1/K.
The mechanical solve uses the mean temperature of each triangle. Deformation
does not feed back into conduction.

With assigned materials, omit `alpha` (`plane.thermal_expansion(field,
reference=20.0, unit="degC")`) to use each material's `alpha`; every cell must
then be assigned to a material with an `alpha`, otherwise `ModelError` is raised
and the model is unchanged. When `alpha` is given, it is the global fallback
and a material's `alpha` overrides it on its cells. The model file always keeps
the global `expansion` line. `expansion_element id alpha` lines appear only
after `thermal_expansion` has been called; assigning materials alone never
emits them.

## Errors

All derive from `catory.CatoryError`.

| Exception | Cause |
| --- | --- |
| `ModelError` | invalid argument, found before any solver run |
| `BinaryNotFoundError` | solver missing or not executable |
| `InputRejected` | solver exit 2: material, degenerate element, mechanism, no temperature reference, ... |
| `SolveFailed` | solver exit 1: no convergence, values outside the f64 range, ... |
| `SolverError` | base of the two above; also timeout (`returncode` None) or signal |
| `OutputError` | exit 0 but incomplete or unexpected output |

Solver errors keep `returncode`, `stderr` and, when the message names a line of
the model file, `input_line`.

## Limits

The limits of each solver apply ([plane](../plane/README.md),
[solid](../solid/README.md), [thermal](../thermal/README.md)). In particular
first-order elements are stiff in bending and there is no error estimate:
refine and compare. Meshes and results are held in Python lists and passed as
text, which suits small and medium models.

## Tests

The tests run the real binaries against analytical solutions:

```sh
cd python && python3 -m unittest discover -s tests -v
```
