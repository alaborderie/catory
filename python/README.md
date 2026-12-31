# catory (Python)

Builds linear plane strain and plane stress (linear, plastic, local Mazars damage, nodal friction and
finite-strain hyperelastic), 3D elasticity (linear, unidirectional thermoelastic,
von Mises plastic, nodal friction and finite-strain hyperelasticity)
and steady or Backward Euler transient conduction models (with optional Robin convection), exposes the 1D elastic bar (`catory.bar`), reinforced-concrete tie (`catory.reinforced`), uniaxial elastoplastic material
point, bar chain, unilateral contact, plane and 3D nodal Coulomb friction,
finite strain, cohesive fracture and elastic dynamics,
runs the Catory Blood binaries on them and exports finite element results for
ParaView. No dependency beyond Python 3.9+. The Blood wrappers write the
binaries' text model files and read their text output (including T3/T4 static
elasticity and T3/T4 steady/transient heat conduction); the package also ships
pure-Python dense modules covering T6/Q4/Q8/T10/H8 static elasticity and
steady/transient heat conduction, all seven continuum elements (T3, T6, Q4, Q8,
T4, T10, H8) for modal analysis, linear buckling, steady-state harmonic FRF and
transient dynamics with atomic PVD/VTU export, plus 2D/3D frame and truss
statics, modal, buckling, transient dynamics and harmonic FRF, mesh quality
diagnostics for T3/T4 and Q4/H8/T6/Q8/T10, higher-order Gmsh v2.2/v4.1
readers and PVD export, with explicit small-model DOF/node limits
documented below.

## Install

Build the solvers first (needs Blood and Clang), then install the package.
From the repository root:

```sh
make bar && make -C reinforced reinforced
make -C plane plane && make -C solid solid && make -C thermal thermal
make -C plastic plastic          # uniaxial material point and bar chain binary
make -C dynamics dynamics && make -C contact contact
make -C finite_strain finite_strain && make -C damage damage
python3 -m venv .venv
.venv/bin/pip install ./python
export CATORY_HOME="$PWD"
.venv/bin/python python/examples/thermal_plate.py plate.vtu
```

The wheel contains no solver executables. The commands above build all ten,
but you only need to build the solvers your example uses. Catory checks
these settings in order and uses the first one provided.

1. Pass the executable path with `binary=`.
2. Set the solver's environment variable to the executable path.
   The variables are `CATORY_BAR`, `CATORY_REINFORCED`, `CATORY_PLANE`,
   `CATORY_SOLID`, `CATORY_THERMAL`, `CATORY_PLASTIC`, `CATORY_DYNAMICS`,
   `CATORY_CONTACT`, `CATORY_FINITE_STRAIN` and `CATORY_DAMAGE`.
3. Set `CATORY_HOME` to the repository root. Catory uses
   `$CATORY_HOME/<name>/build/<name>` for each solver except `bar`,
   which uses `$CATORY_HOME/build/bar`.
4. With no explicit setting, Catory uses the same paths relative to the
   checkout root only when imported from `python/catory` (for example,
   via an editable install or `PYTHONPATH=python`) and the solver source
   exists at `<name>/src/main.blood` or, for `bar`, `src/main.blood`.

A missing or non-executable file raises `BinaryNotFoundError` without
trying lower-priority settings. Catory also raises this error if it cannot
identify a source checkout during step 4. It never searches `PATH` or the
current directory.

Use `from catory import bar, reinforced` to import the two bar interfaces.
See the [elastic bar](BAR.md), [reinforced concrete](REINFORCED.md) and
[transient heat conduction](TRANSIENT.md) guides for examples.

## Use

See the [French guide to scripting and field exchange](SCENARIOS.md) and the [cohesive interface model](DAMAGE.md).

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
| `catory.polygon.polygon(vertices, *, boundaries=None, refine=0)` | T3 simple 2D polygon ([guide](POLYGON.md)) | `boundary` + user edge groups |
| `catory.polygon.polygon_with_holes(outer, holes=(), *, outer_boundaries=None, hole_boundaries=None, refine=0, max_vertices=4096, max_cells=200_000)` | T3 2D polygon with holes ([perforated plate](examples/polygon_perforated_plate.py)) | `outer_boundaries` + `hole_boundaries` |
| `Mesh(points, cells, boundaries=None)` | your own | your own |

`catory.refine_t3`, `refine_t4`, `refine_q4` and `refine_h8` return uniformly
refined meshes (1-to-4 for T3/Q4, 1-to-8 for T4/H8, up to
`MAX_REFINEMENT_LEVELS = 4` and `MAX_OUTPUT_CELLS = 200_000`); `q4_to_t3` and
`h8_to_t4` produce conforming T3/T4 meshes (with exact area conservation for
Q4 and exact volume conservation for planar-faced H8).
See [ELEMENTS.md](ELEMENTS.md).

Generated meshes are conforming and positively oriented. `Mesh` also rejects
T3/T4 cells folded on the same side of a shared facet (exact determinant sign,
preserving input connectivity and orientation) and retains references to the
immutable, normalized point and cell rows. `PlaneModel`, `SolidModel`,
`ThermalModel` and their result objects bind to that validated geometry at
construction: editing `mesh.points` or `mesh.cells` before creating a model
revalidates the edited domain (including `boundaries`, while requiring
canonical tuple/float/int rows), whereas mutating a mesh after model or result
creation raises `ModelError` (on geometry-dependent assignments and selections,
`to_text`, `solve`—before invoking the solver and before returning results—and
`thermal_expansion`) or `OutputError` (on `write_vtu` and `write_pvd`)
atomically before mutating state or creating/overwriting output files. Pure
model-option setters (`mazars`, `at2`, `hyperelastic`, `fractions`,
`plane_strain`, `transient`) are checked at `to_text`/`solve`. Building a
second model after editing a `Mesh` binds only the new model without altering
earlier models or results; restoring the exact original geometry restores
serialization and export. This is a Python-API guard (no general
self-intersection test, no concurrent-mutation guarantee, and not enforced by
standalone Blood CLI inputs). Wherever a method takes `where`, give a boundary
group name (validated against the mesh facets), a node index or an iterable of
node indices (never a `CellGroup`), e.g.
`[i for i, (x, y) in enumerate(mesh.points) if x == 0]`.

### Gmsh import

`catory.read_gmsh(path)` reads an ASCII Gmsh `.msh` file and returns
`(mesh, cell_groups)`: a `catory.Mesh` with its boundary groups filled, and a
`{name: CellGroup}` dict whose groups are bound to that exact `mesh`, ready for
`assign_material`. Node order is preserved from the file; group facets are
canonicalised to sorted node tuples and sorted for determinism, and cell group
indices are sorted by `CellGroup`.

| File version | Mesh dimension | Cell elements | Boundary facet elements | Cell groups | Boundary groups |
| --- | --- | --- | --- | --- | --- |
| 2.2 or 4.1 | 2D | type 2 triangles | type 1 lines | surface physical groups (dim 2) | curve physical groups (dim 1) |
| 2.2 or 4.1 | 3D | type 4 tetrahedra | type 2 triangles | volume physical groups (dim 3) | surface physical groups (dim 2) |

Group names come from `$PhysicalNames` when present; otherwise the numeric
physical tags are used as names. In format 4.1, element blocks reference entity
tags and `$Entities` supplies their physical tags. Empty cell groups are
dropped, and every boundary facet must match a cell edge or face. A name used
for both a boundary group and a cell group raises `ModelError`.

```python
import catory

mesh, cell_groups = catory.read_gmsh("plate.msh")
model = catory.PlaneModel(mesh, young=200e9, poisson=0.0, thickness=1.0)
model.assign_material(cell_groups["stiff"], catory.Material(young=200e9, poisson=0.0))
model.assign_material(cell_groups["soft"], catory.Material(young=100e9, poisson=0.0))
model.fix("left", ux=0.0)
model.fix(0, uy=0.0)
model.traction("right", tx=100e6)
result = model.solve()
```

Limits: ASCII files only (binary files and the `$MeshFormat` binary flag are
rejected explicitly); linear elements only (type 1 lines, type 2 triangles and
type 4 tetrahedra; other element types raise an explicit unsupported-type
error); no parametric nodes or periodic entities. The supported versions are
2.2 and 4.1; any other version is rejected with the version found. Format 4.1
requires an `$Entities` section, and every node block and element block must
reference a declared `(dimension, tag)` entity (existence check only, without
certifying coordinate membership): physical groups are never dropped silently. Node and element
ids must be unique and positive, the declared 4.1 tag bounds and section counts
are cross-checked against the parsed data, and `$Entities` bounding lists must
carry exactly the tags they declare. A 2D mesh must be planar (constant z);
files whose z varies are rejected instead of being flattened. A physical name,
quoted or from the numeric tag fallback, that matches distinct physical tags at
one dimension is refused instead of silently merging the groups.

For higher-order meshes, `catory.gmsh_elements` provides
`read_gmsh_q4`, `read_gmsh_h8`, `read_gmsh_t6`, `read_gmsh_q8` and
`read_gmsh_t10`, returning a `GmshHigherOrderMesh` (`mesh`, `element_type`,
`cell_groups`, `boundary_node_groups`, `to_dict()`) from ASCII v2.2/v4.1 files.
They map Gmsh element types 3/5/9/16/11 respectively, swap T10 Gmsh nodes 8
and 9 (`m23`/`m13`) into Catory order, compact to nodes used by target cells in
ascending Gmsh id order, and map lower-dimensional physical groups to boundary
node groups. Reads are secure and non-blocking (regular files only, no
final-component symlinks or FIFOs, 64 MiB cap, 18-digit integer tokens, group membership cap
`MAX_GROUP_MEMBERSHIPS = 2_000_000`). Complementary quality diagnostics
`mesh_quality_q4/h8/t6/q8/t10` and `mesh_quality_element` live in
`catory.quality_elements` and report read-only measures, aspect ratios, corner
angles, midnode offsets and certified Jacobian ratios for those five elements
(see [ELEMENTS.md](ELEMENTS.md)).

### Models

| Model | Methods |
| --- | --- |
| `PlaneModel(mesh, young, poisson, thickness, plastic=None, plastic_elements=None, fractions=None, hyperelastic=False, frictions=None, mazars=None, at2=None, at2_cracks=None, *, at2_spectral=False, at2_platens=None, plane_strain=False)` (plane **stress** by default; `plane_strain=True` for linear isotropic plane strain) | `fix(where, ux=, uy=)`, `clamp(where)`, `force(node, fx=, fy=)`, `force_many(loads)`, `traction(group, tx=, ty=)`, `assign_material(group, material)`, `thermal_expansion(result, *, alpha=None, reference, unit="K")`, `plastic_element(cell, (sy, H))`, `assign_plastic(group, (sy, H))`, `friction(where, gap_m=, mu=)`, `mazars` property, `at2_crack(where)` |
| `SolidModel(mesh, young, poisson, fractions=None, hyperelastic=False, frictions=None, plastic=None, plastic_elements=None)` | `fix`, `clamp`, `force`, `force_many`, `traction` with `uz=`, `fz=`, `tz=`, `friction(where, gap_m=, mu=)`, `plastic_element(cell, (sy, H))`, `assign_plastic(group, (sy, H))`, `thermal_expansion(result, *, alpha, reference, unit="K", element_alpha=None)` ([guide](THERMOELASTIC_SOLID.md)) |
| `ThermalModel(mesh, conductivity, thickness=None, temperature_unit="K")` | `temperature(where, T)`, `temperature_many(values)`, `flux(group, q)`, `convection(group, h, ambient)` ([guide](ROBIN.md)), `source(q, cells=None)`, `source_many(values)`, `assign_material(group, material)`, `transient(...)` ([guide](TRANSIENT.md)) |
| `catory.bar` ([guide](BAR.md)) / `catory.reinforced` ([guide](REINFORCED.md)) | Dedicated 1D elastic bar and reinforced-concrete tie wrappers |

- `force` is in N on one node; `force_many(loads)` applies many distinct nodal
  forces (N) on 0-based node indices atomically with a single geometry check
  after consuming `loads`. Pass a mapping `{node: (fx, fy)}` (plane) or
  `{node: (fx, fy, fz)}` (solid), or an ordered iterable of `(node, fx, fy)` /
  `(node, (fx, fy))` in 2D and `(node, fx, fy, fz)` / `(node, (fx, fy, fz))` in
  3D (`None` omits a component; at least one component per entry is required;
  unordered sets are refused). Forces add up in the exact order given and
  produce the same model text as individual `force` calls, including AT2 platen
  restrictions. `traction` is in Pa on boundary facets and is turned into
  equivalent nodal forces. There is no pressure or body force.
- `flux` is in W/m2 and **positive into the body**. `source` is in W/m3.
  `temperature_many(values)` prescribes distinct nodal temperatures (in the
  model's `temperature_unit`, `"K"` or `"degC"`) on 0-based node indices
  atomically from a mapping `{node: T}` or an ordered iterable of `(node, T)`
  pairs (repeating the same value is allowed; conflicting values raise
  `ModelError`). `source_many(values)` adds distinct volumetric heat sources
  (W/m3) on 0-based cell indices atomically from a mapping `{cell: q}` or an
  ordered iterable of `(cell, q)` pairs (multiple entries on the same cell add
  up in the exact order given). Both refuse unordered sets, perform a single
  geometry check after consuming the input, and produce the same model text as
  individual calls.
  A boundary without condition is adiabatic.
- `thickness` is required for a 2D thermal model and refused in 3D.
- A traction is converted with the thickness the model has when it is written,
  so `model.thickness` may be changed between two solves.
- A call that raises `ModelError` leaves the model unchanged.
- Loads add up. Prescribing the same value twice is allowed (shared corners);
  two different values on one node raise `ModelError`.
- `PlaneModel` accepts `plastic=(sy, H)` in Pa (`sy > 0`, `H >= 0`), optional
  per-cell overrides through `plastic_elements={cell: (sy, H)}` (0-based cells),
  `plastic_element(cell, (sy, H))` or `assign_plastic(group, (sy, H))`, and a
  `fractions` sequence of finite non-negative load factors. Overrides require the
  global `plastic` law. `to_text()` emits `plastic`, `plastic_element id sy H`
  and `fractions v1 v2 ...` statements; a linear model without them keeps its
  previous text unchanged.
- `SolidModel.friction(where, gap_m, mu)` declares nodal unilateral Coulomb
  contact against the horizontal rigid plane `z = z_node - GAP_M` (`gap` is
  accepted as a keyword alias of `gap_m`). `where` accepts a boundary group
  name (including Gmsh groups), a 0-based node index or an iterable of node
  indices. `frictions={where: (gap_m, mu)}` or an ordered sequence of
  `(where, gap_m, mu)` / `(where, (gap_m, mu))` entries sets the same
  conditions at construction. It composes with ordered `fractions`; `to_text()`
  emits one sorted `friction NODE GAP_M MU` line per node. It is incompatible
  with `hyperelastic` in both directions, and a friction node cannot also have
  a `fix` on `x`, `y` or `z`; every conflicting call raises `ModelError` and
  leaves the model unchanged. Repeating the same condition is idempotent,
  changing it raises, and at most 128 friction nodes are accepted. See
  [Solid nodal Coulomb friction results](#solid-nodal-coulomb-friction-results).
- `PlaneModel(..., at2=(Gc, length, eta))` selects isotropic AT2 fracture.
  Add `at2_spectral=True` to degrade only the positive part of the 2D strain energy.
  Call `at2_crack(where)` to seed fully damaged nodes. The
  [AT2 guide](AT2.md) describes the immutable step records, energy checks
  and [JSON and VTU example](examples/at2_strip.py).
- `PlaneModel(..., mazars=(K0, AT, BT, AC, BC))` enables local plane-stress
  Mazars damage with `K0 > 0` and `AT, BT, AC, BC >= 0` (`AC > 1` is accepted
  and branch values are clamped to `[0, 1]`). It composes with `fractions`,
  `assign_material` and cell groups; `to_text()` emits `mazars K0 AT BT AC BC`.
  It is incompatible with `plastic` (including overrides), `hyperelastic`,
  `thermal_expansion` and `friction` in both directions; conflicting calls
  raise `ModelError` without changing the model. See
  [Mazars guide](MAZARS.md) and
  [Plane local Mazars damage results](#plane-local-mazars-damage-results).
- `PlaneModel(..., hyperelastic=True)` selects the finite-strain plane-stress
  compressible neo-Hookean T3 path of [plane](../plane/README.md). It is an
  explicit boolean, incompatible with `plastic` (including per-cell overrides)
  and with `thermal_expansion`; every conflicting setter raises `ModelError`
  before changing the model. It composes with `assign_material` and cell
  groups, ordered `fractions` (repeated values included) and the same mesh and
  load methods. `to_text()` adds the `hyperelastic` statement; linear and
  plastic model texts are unchanged.
- `SolidModel(..., hyperelastic=True)` selects the finite-strain 3D
  compressible neo-Hookean T4 path of [solid](../solid/README.md) with global
  `E` and `nu`; the elastic properties are not overridden per element. It
  composes with mesh boundary groups (including Gmsh groups), the same `fix`,
  `clamp`, `force` and `traction` methods, and ordered `fractions` (repeated
  values included). `to_text()` emits `hyperelastic` and
  `fractions v1 v2 ...`; linear `SolidModel` text and results are unchanged.
  `hyperelastic` and `fractions` are validated properties; invalid assignments
  raise `ModelError` and leave the model unchanged. Linear solid models also
  accept ordered `fractions`, returning `SolidFractionRecord` entries.
  See [Solid 3D finite-strain hyperelastic results](#solid-3d-finite-strain-hyperelastic-results).
- `PlaneModel.friction(where, gap_m, mu)` declares nodal unilateral Coulomb
  contact against a horizontal rigid plane (`gap` is accepted as a keyword
  alias of `gap_m`). `where` is a boundary group name (including Gmsh groups),
  a 0-based node index or an iterable of node indices. `frictions={where:
  (gap_m, mu)}` (or an ordered sequence of `(where, gap_m, mu)` entries) sets
  the same conditions at construction. It composes with `assign_material`,
  cell groups and ordered `fractions`; `to_text()` emits one sorted
  `friction NODE GAP_M MU` line per node. It is incompatible with
  `hyperelastic`, `plastic`/`plastic_element`/`assign_plastic` and
  `thermal_expansion`, and a friction node cannot also have a `fix` on x or y;
  every conflicting call raises `ModelError` and leaves the model unchanged.
  Repeating the same condition on a node is idempotent, changing it raises,
  and at most 128 friction nodes are accepted. See
  [Plane nodal Coulomb friction results](#plane-nodal-coulomb-friction-results).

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
`Mesh` object. Each `CellGroup` also records the connectivity of its selected
cells at construction and checks those members against both the current `Mesh`
and the model's or result's bound geometry when reading `group.cells`,
iterating the group, assigning on a model, or exporting (`O(K)` in
the group size `K`). Local vertex permutation of a member cell and reordering
of unrelated cells remain allowed; reordering or replacing a member cell raises
`ModelError` (on `group.cells`, iteration, model assignments or `source`) or
`OutputError` (on VTU/PVD exports) atomically. `CellGroup` checks connectivity, not spatial coordinates:
moving node coordinates does not redefine a coordinate-based selection, so
rebuild spatial groups after moving nodes. Equality compares member
connectivities while `hash` remains stable.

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

### Engineering materials

`catory.materials` provides the immutable isotropic `EngineeringMaterial` and
three keyword-only factories in SI units. `material_from_young_poisson` takes
`young_Pa` (Pa) and `poisson` (dimensionless); `material_from_lame` takes
`lame_lambda_Pa` (Pa) and `shear_modulus_Pa` (Pa); `material_from_bulk_shear`
takes `bulk_modulus_Pa` (Pa) and `shear_modulus_Pa` (Pa). Each returns a frozen
`EngineeringMaterial` with `name`, `young_Pa`, `poisson`, `shear_modulus_Pa`,
`bulk_modulus_Pa`, `lame_lambda_Pa`, `density_kg_m3` (kg/m^3),
`conductivity_W_mK` (W/(m K)), `specific_heat_J_kgK` (J/(kg K)),
`thermal_expansion_1_K` (1/K) and optional `yield_stress_Pa` (Pa). The
factories also accept those optional properties with defaults `"custom"`,
7850 kg/m^3, 50 W/(m K), 460 J/(kg K), 12e-6 1/K and no yield stress.
Conversions are evaluated with exact `Fraction` arithmetic on the binary64
inputs and rounded once at the output boundary. `to_blood_material()` returns
`catory.Material` carrying `young` and `poisson` only.

Poisson's ratio must lie strictly in `(-1 + 1e-9, 0.5 - 1e-9)`;
`lame_lambda_Pa` may be negative or zero (auxetic or `nu = 0`) and
`thermal_expansion_1_K` may be zero. `young_Pa`, `shear_modulus_Pa`,
`bulk_modulus_Pa`, `density_kg_m3`, `conductivity_W_mK`, `specific_heat_J_kgK`
and a given `yield_stress_Pa` must be strictly positive. Names are non-empty
printable strings of at most 128 characters. Inputs must be finite non-bool
numbers; non-zero values must be normal binary64 values of magnitude at most
`sys.float_info.max / 2`. Non-finite values, overflow, non-zero subnormal
underflow, booleans or strings, out-of-range Poisson ratios, and inputs to
`material_from_lame` with `shear_modulus_Pa <= 0`, `lambda + 2 G / 3 <= 0` or
`lambda + G <= 0` are refused with `ModelError`; `material_from_lame` and
`material_from_bulk_shear` also refuse a derived Poisson ratio outside the open
interval. Direct construction of `EngineeringMaterial` validates the elastic
identities among `E`, `nu`, `G`, `K` and `lambda`, and `to_dict()` revalidates
with strict storage types and returns a JSON-serialisable dictionary. It rejects
invalid, inconsistent or non-float fields, but cannot detect a field replaced by
another valid value.

The presets `STEEL_S355`, `ALUMINUM_6061_T6`, `TITANIUM_TI6AL4V`,
`CONCRETE_C30_37`, `COPPER_C11000` and `GLASS_SODA_LIME` are nominal
engineering-handbook values for prototyping, examples and verification only.
They are not code-certified or design values and are not a standard; consult
the governing material or product standard for design.

```python
import catory

steel = catory.STEEL_S355
built = catory.material_from_young_poisson(
    name="check", young_Pa=steel.young_Pa, poisson=steel.poisson)
from_lame = catory.material_from_lame(
    name="check", lame_lambda_Pa=built.lame_lambda_Pa,
    shear_modulus_Pa=built.shear_modulus_Pa)
from_bulk = catory.material_from_bulk_shear(
    name="check", bulk_modulus_Pa=built.bulk_modulus_Pa,
    shear_modulus_Pa=built.shear_modulus_Pa)
print(built.shear_modulus_Pa, built.bulk_modulus_Pa, built.lame_lambda_Pa)
print(from_lame.young_Pa, from_bulk.poisson)
print(steel.to_blood_material())
print(sorted(steel.to_dict()))
```

The [complete pipeline example](examples/complete_pipeline.py) chains these
materials and `sections` with `gmsh_elements` (ASCII v2.2 Q4 import),
`mesh_refine`, `frame2d` and `solve_q8` on one steel cantilever, checking the
frame deflection against Euler-Bernoulli and two Q8 meshes against Timoshenko:

```sh
PYTHONPATH=python python3 python/examples/complete_pipeline.py pipeline.vtu
```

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
| `stress` (cell): plane `sxx syy sxy`; solid `sxx syy szz sxy syz szx` | Pa | `stress_Pa`, 6 components `XX YY ZZ XY YZ XZ` (`ZZ = stress_zz` in plane strain, `0` in plane stress) |
| `stress_zz` (cell, plane strain only) | Pa | `stress_zz_Pa` (and `ZZ` component of `stress_Pa`) |
| `von_mises` (cell) | Pa | `von_mises_Pa` (3D von Mises in plane strain and solid) |
| `damage`, `kappa` (cell, Mazars only) | dimensionless | `damage`, `kappa` |
| `temperature` (node) | K or degC | `temperature_K` or `temperature_degC` |
| `reaction` (node, thermal) | W | `reaction_W` |
| `flux` (cell), `q = -k grad T` | W/m2 | `heat_flux_W_m2` |

Results also carry `iterations`, `residual`, `method`, `factor_bytes`, `hypothesis` (`"plane_stress"` or `"plane_strain"` for `plane`), `elastic_energy_J` (plane strain and AT2), and `equilibrium` (mechanics) or
`energy` (thermal). `write_vtu(path)` writes an ASCII `.vtu` and
`ThermalTransientResult.write_pvd(directory)` writes a PVD series; both verify
the bound mesh geometry and any `cell_groups` before modifying an existing VTU
file or creating the PVD directory, raising `OutputError` on mismatch.
`dataclasses.replace` on the same `Mesh` preserves the original geometry
binding, whereas explicitly constructing a new result on a modified or
different `Mesh` binds to that domain; manually constructed results with
malformed meshes remain constructible with validation deferred to use. Result
dataclasses are not intended for subclassing. To see the deformed shape in
ParaView, apply *Warp By Vector* on `displacement_m`.

### Plane nonlinear plasticity results

Use ordered iterables for load fractions and for each `(sy, H)` pair.
Sets are rejected because reversing two parameters or changing the order
of loading and unloading changes the physical problem. Each plastic
fraction requires a Newton trace beginning at iteration zero, including
fractions that need no corrections.

Each accepted load fraction appears in the immutable tuple
`result.fraction_history` (also `result.fractions`). Plane linear and plastic
models retain the five-field `FractionRecord(fraction, newton_iterations,
accepted_residual_norm, sum_rx_N, sum_fy_N)`. Plane hyperelastic models return
`HyperelasticFractionRecord` with the same first five fields followed by
`energy_J`, `min_J`, `max_J`, `min_thickness` and `max_thickness`.
The reaction sums cover prescribed degrees of freedom with a nonzero target
before fraction scaling, so one solve gives a force-displacement curve.
A linear model without `fractions` has an empty
history; missing, extra, reordered, malformed, non-finite or underflowed
diagnostics raise `OutputError` instead of being filled with zeros. Repeated
fraction values keep one record each, in the requested order.

For a plastic model the result also carries, per cell:

| Field | Layout | Meaning |
| --- | --- | --- |
| `plastic_strain` | `(eps_p_xx, eps_p_yy, eps_p_xy)` tensor shear | recovered as `B u - D^{-1} sigma - thermal strain`, with `eps_p_zz = -(eps_p_xx + eps_p_yy)` |
| `equivalent_plastic_strain` | scalar `p` | `sqrt(2/3 eps_p : eps_p)` over the full 3D tensor (`p = sqrt(2/3 (exx^2 + eyy^2 + ezz^2 + 2 exy^2))`) |
| VTU `plastic_strain` | 6 components `XX YY ZZ XY YZ XZ` | the plastic strain tensor components, including `ZZ = -(XX + YY)` |
| VTU `equivalent_plastic_strain` | scalar | `p` as above |
| VTU `von_mises_Pa` | scalar | stress von Mises, always exported |

`p` is the norm of the net plastic strain tensor. On monotonic proportional paths it
equals the accumulated plastic strain of the constitutive model; after reverse flow it
is smaller than the accumulated value because opposite plastic increments cancel in the
tensor. Elastic results leave `plastic_strain` and `equivalent_plastic_strain` empty
and omit both VTU arrays. The [curve example](examples/plastic_curve.py) builds the
uniaxial strip of `plane/examples/plastic_strip.txt`, solves fractions `0.5 1.0 0.4
0.0` in one run and writes the JSON curve plus the final VTU:

```sh
PYTHONPATH=python python3 python/examples/plastic_curve.py curve.json strip.vtu
```

For heat totals read `energy`: a nodal `reaction` carries the rounding of the
node's summed load (see the [thermal README](../thermal/README.md)).

### Plane finite-strain hyperelastic results

With `hyperelastic=True`, `PlaneModel` runs the plane-stress compressible
neo-Hookean T3 path of [plane](../plane/README.md) (total Lagrangian, local
elimination of the thickness stretch, consistent condensed tangent). The Python
package only writes `hyperelastic`, the material and optional
`material_element` lines, ordered `fractions` and the mesh/loads, then reads
the binary's output and diagnostics. The option is refused together with
`plastic`, `plastic_elements`, `plastic_element`, `assign_plastic` or
`thermal_expansion`; failed assignments leave the model unchanged.

Each accepted fraction in `result.fraction_history` is a `HyperelasticFractionRecord` with the following fields.

| Field | Source in solver stderr | Meaning |
| --- | --- | --- |
| `fraction` | `# fraction V: ...` | fraction value as asked, including repeats |
| `newton_iterations` | `newton iterations N` | Newton corrections for that fraction (`0` is valid) |
| `accepted_residual_norm` | `accepted_residual_norm R` | accepted relative residual |
| `sum_rx_N`, `sum_fy_N` | `sum_rx_N`, `sum_fy_N` | reaction resultants on driven prescribed dofs, N |
| `energy_J` | `hyperelastic energy_J U` | total stored energy in J |
| `min_J`, `max_J` | `min_J`, `max_J` | extrema of the 3D determinant J over elements |
| `min_thickness`, `max_thickness` | `min_thickness`, `max_thickness` | extrema of the thickness stretch F_zz over elements |

The hyperelastic path is nonlinear: every fraction requires a Newton trace from
iteration zero, including fractions that need no correction (such as a repeated
zero target), and the matching `# fraction V: hyperelastic ...` state line right
after its summary. Missing, extra, reordered, duplicated or inconsistent lines,
wrong fraction values, non-finite numbers, numeric separators and non-zero
underflow to zero are refused with `OutputError`; zero tokens (`0e-999`) and the
smallest subnormal are valid output values. A negative stored energy is
accepted only if at least one element uses a negative Poisson ratio, after
material overrides. For this law, biaxial compression can give negative
energy even on the stable thickness branch. If signed energy contributions
nearly cancel, the solver can reject the fraction with
`unresolved stored energy cancellation` (see the [plane guide](../plane/README.md)).
J and thickness must be
positive, and `min <= max` is checked. The final stdout
`result.stress` is the plane-stress **Cauchy** stress `(sxx, syy, sxy)` and
`result.von_mises` its plane-stress invariant; reactions come from the nominal
stress in the reference configuration. `result.plastic_strain` and
`result.equivalent_plastic_strain` are empty and no plastic VTU arrays are
written. `write_vtu` keeps the usual layout: `displacement_m` is the total
displacement from the reference configuration, `reaction_N` the nodal reaction,
`stress_Pa` the six-component plane-stress Cauchy tensor
`(XX, YY, ZZ, XY, YZ, XZ) = (sxx, syy, 0, sxy, 0, 0)`, and `von_mises_Pa` the
scalar equivalent. Per-element J and thickness are not stored by the solver (it
reports only per-fraction extrema), so no such cell arrays are invented.

The [strip cycle example](examples/hyperelastic_strip.py) builds the
1 m x 0.5 m strip of `plane/examples/hyperelastic_strip.txt` (`E = 1000 Pa`,
`nu = 0.3`, thickness `0.1 m`), drives the right edge to `ux = 0.3 m` through
fractions `0.5 1.0 0.5 0.0 1.0` in a single `solve()` call, and writes the
per-fraction JSON curve plus the final loaded VTU:

```sh
PYTHONPATH=python python3 python/examples/hyperelastic_strip.py curve.json strip.vtu
```

Limits: plane stress only, one constant T3 state per element, no thermal
expansion, plasticity, damage, contact or dynamics coupling, no per-element J or
thickness output, and no automatic load stepping. Large rotations or very large
steps may need explicit fractions; the plane README documents the solver limits
and the independently checked isochoric-square and strip-cycle references.

`temperature_unit` is only a label: conduction depends on temperature
differences, so nothing is converted.

### Solid 3D plastic results

For T4 cells with `plastic=(yield_pa, hardening_pa)`, `SolidModel.solve()`
requests `solid --plastic-state`. Each cell supplies its final accepted
`result.plastic_strain` in order `XX YY ZZ XY YZ XZ`. Python halves the
solver's engineering shears `gxy_p gyz_p gzx_p` to obtain tensor shears.
`result.equivalent_plastic_strain` and its read-only alias
`result.accumulated_plastic_strain` expose the solver's cumulative scalar
`p`. Reverse flow can increase this value while the net tensor norm falls.
Unloading can also bring stress below the current yield surface, so stress
alone cannot determine the accumulated strain.

The [cycle example](examples/plastic_solid_cycle.py) writes both fields to
JSON and to the VTU cell arrays `plastic_strain` and `equivalent_plastic_strain`.
When an older binary rejects the flag with its original usage message,
Python retries once without it. The lists remain empty and both exports
omit these fields. For `PlaneModel`, the tensor remains `XX YY XY`,
`equivalent_plastic_strain` retains the net norm described above, and
`accumulated_plastic_strain` is empty.

### Solid 3D finite-strain hyperelastic results

With `hyperelastic=True`, `SolidModel` runs the 3D total-Lagrangian
compressible neo-Hookean T4 path of [solid](../solid/README.md). The Python
package writes the global `material`, the `hyperelastic` statement, ordered
`fractions`, the mesh and the loads, then reads the binary output and strict
per-fraction diagnostics. The option is an explicit boolean; `fractions` is an
ordered iterable of finite non-negative numbers, repeated values included. It
is refused together with `frictions`.
Boundary groups from `box`, a custom `Mesh` or `read_gmsh`, and the `fix`,
`clamp`, `force` and `traction` methods compose exactly as for the linear
solid model. `young` and `poisson` are global; there is no per-element material
override in this path.

Each accepted fraction in `result.fraction_history` is an immutable
`SolidHyperelasticFractionRecord`:

| Field | Source in solver stderr | Meaning |
| --- | --- | --- |
| `fraction` | `# fraction V: ...` | fraction value as asked, including repeats |
| `newton_iterations` | `newton iterations N` | Newton corrections for that fraction (`0` is valid) |
| `accepted_residual_norm` | `accepted_residual_norm R` | accepted relative residual |
| `sum_rx_N`, `sum_ry_N`, `sum_rz_N` | `sum_rx_N`, `sum_ry_N`, `sum_rz_N` | reaction resultants on driven prescribed dofs, N |
| `energy_J` | `hyperelastic energy_J U` | total stored energy in J |
| `min_J`, `max_J` | `min_J`, `max_J` | extrema of the 3D determinant J over elements |

Every hyperelastic fraction requires a Newton trace from iteration zero,
including fractions that need no correction, followed by the summary with its
three reaction resultants and the matching `# fraction V: hyperelastic
energy_J ... min_J ... max_J ...` state line. Missing, extra, reordered,
duplicated or inconsistent lines, wrong fraction values, non-finite numbers,
numeric separators and non-zero underflow to zero are refused with
`OutputError`; zero tokens (`0e-999`) and the smallest subnormal are valid
output values. Energy must be non-negative unless the material has a negative
Poisson ratio. In that case the compressible neo-Hookean energy can become
negative under severe compression. The API preserves this signed value.
See the [material limits](../solid/README.md#limits) before interpreting it.
States require positive determinants and
`min_J <= max_J`; a zero fraction must be exactly stress-free (`energy_J = 0`,
`min_J = max_J = 1`, zero resultants and zero Newton corrections). The final
fraction summary is cross-checked against the solved stdout: its Newton
iteration count and accepted residual must equal the `# solver` line, its
reaction resultants must match the sums of solved reactions on the driven
prescribed dofs, and the `# equilibrium` resultants and moments are checked
against the solved loads, reactions and current nodal positions. Synthetic
linear solid models with `fractions` return immutable
`SolidFractionRecord(fraction, newton_iterations, accepted_residual_norm)`
records and accept only a zero-iteration summary per fraction; a linear model
without `fractions` keeps its empty history and unchanged output.

The final stdout `result.stress` is the 3D **Cauchy** stress
`(sxx, syy, szz, sxy, syz, szx)` and `result.von_mises` its full 3D invariant;
reactions come from the nominal stress in the reference configuration.
`result.plastic_strain` and `result.equivalent_plastic_strain` are empty and no
plastic VTU arrays are written. `write_vtu` keeps the usual layout:
`displacement_m` is the total displacement from the reference configuration,
`reaction_N` the nodal reaction, `stress_Pa` the six-component Cauchy tensor
`(XX, YY, ZZ, XY, YZ, XZ)`, and `von_mises_Pa` the scalar equivalent.
Per-element J and energy are not stored by the solver (it reports only
per-fraction extrema), so no such cell arrays are invented.

The [block cycle example](examples/hyperelastic_block.py) builds a
1 m x 0.5 m x 0.5 m T4 block (`E = 1000 Pa`, `nu = 0.3`), holds the left face
in x, drives the right face to `ux = 0.2 m` through fractions
`0.5 1.0 0.5 0.0 1.0` in one `solve()` call with free lateral contraction, and
writes the per-fraction JSON curve plus the final loaded VTU:

```sh
PYTHONPATH=python python3 python/examples/hyperelastic_block.py curve.json block.vtu
```

With a single `.vtu` argument the default `hyperelastic_block.json` is written
in the working directory; with a single `.json` argument the VTU is written
beside it, matching the other examples and `tools/check_installed.py`.

Limits: T4 total-Lagrangian hyperelasticity with global `E` and `nu`, one
constant state per element, no thermal, plasticity, damage, contact or dynamics
coupling and no automatic load stepping. Per-element J and energy are not
exported, and coarse T4 meshes lock in bending and near incompressibility. The
solid README documents the solver limits and the independently checked
uniaxial and isochoric-rotation references.

### Plane local Mazars damage results

With `mazars=(K0, AT, BT, AC, BC)` (constructor or `model.mazars = ...`),
`PlaneModel` runs the local plane-stress Mazars scalar damage path of
[plane](../plane/README.md) on T3 elements. The parameters are validated in
Python (`K0 > 0`, `AT, BT, AC, BC >= 0`, finite; `AC` may exceed one and each
branch is clamped to `[0, 1]`). The global `E` and `nu` can be overridden per
cell with `material_element` lines through `assign_material` and `CellGroup`
or Gmsh groups; the damage parameters stay global. `to_text()` emits the
`mazars K0 AT BT AC BC` statement alongside `material_element` lines and
ordered `fractions`. `mazars` is incompatible with `plastic` (including
`plastic_elements`, `plastic_element` and `assign_plastic`), `hyperelastic`,
`thermal_expansion` and `friction` in both directions; every conflict raises
`ModelError` before mutating the model. Without `fractions` one fraction at
`v = 1` is solved; explicit fractions scale forces and prescribed
displacements. A zero-target fraction returns `u = 0`, zero stress and zero
current damage while preserving `kappa`.

Each accepted fraction in `result.fraction_history` (also `result.fractions`)
is a frozen `MazarsFractionRecord`:

| Field | Meaning |
| --- | --- |
| `fraction`, `step` | requested fraction value and 1-based step number (repeated values keep separate records) |
| `iterations` | secant corrections of the fraction (`0` valid; aliases `newton_iterations`, `secant_iterations`) |
| `accepted_residual_norm` | accepted relative free residual |
| `sum_rx_N`, `sum_fy_N` | reaction resultants on driven prescribed dofs (non-zero target before scaling), N |
| `elements` | tuple of frozen `MazarsElementRecord`, one per 0-based mesh cell in order |

Each `MazarsElementRecord` carries `element` (0-based, alias `index`), `kappa`,
`damage`, `eps_eq` (alias `equivalent_strain`), `alpha_t`, `alpha_c`, `d_t`
(alias `damage_t`) and `d_c` (alias `damage_c`). `kappa` is the irreversible
history `max(eps_eq)`: it never decreases and is not changed by unloading,
unloading to zero or a zero fraction. At `eps_eq = 0` the tension and
compression weights and the combined `damage` are zero while `kappa`, `d_t`
and `d_c` retain their history. The combined damage is
`alpha_t d_t(kappa) + alpha_c d_c(kappa)` (with `beta = 1`), so it depends on
the stress direction through the weights and is not constrained to be
monotonic in fraction value; the branch values follow the documented clamped
Mazars law. The result exposes the final per-cell fields as `result.damage`
(alias `mazars_damage`), `result.kappa` (alias `mazars_kappa`) and
`result.mazars_elements`. `write_vtu` adds scalar cell arrays `damage` and
`kappa` for a Mazars model; other paths omit them.

The parser is strict. Each fraction requires consecutive `mazars step`
iteration traces starting at iteration zero, all element lines in 1-based
element order, and a summary whose iterations and accepted residual match the
last trace. It checks the irreversible relation
`kappa = max(previous kappa, eps_eq)`, non-negative history and strain,
`[0, 1]` damage/weight/branch bounds, weights summing to one when `eps_eq > 0`
and all weights plus damage zero when `eps_eq = 0`, the branch laws and
combined damage from the model parameters, zero-fraction stress-free history
preservation, and timing only between steps. Missing, extra, duplicate,
reordered, malformed, non-finite, numeric-separator or underflowed tokens,
wrong fraction/step/element ids, decreasing `kappa`, wrong branch or damage
values, or inconsistent traces raise `OutputError`. The final summary
iterations and accepted residual must match the stdout `# solver` line, its
`sum_rx_N`/`sum_fy_N` must match the sums of stdout support reactions on the
driven prescribed dofs, and the stdout equilibrium resultants and moment are
checked against the final fraction-scaled loads and reactions. Solver input
rejection or non-convergence raises `InputRejected` or `SolveFailed` with the
fraction and iteration diagnostic and no stdout result. The full constant
equations, limits and scope are in the [Mazars guide](MAZARS.md) and
[plane/README.md](../plane/README.md).

The [strip cycle example](examples/mazars_strip.py) rebuilds
`plane/examples/mazars_strip.txt` and solves fractions `0.5 1.0 0.35 0.0 0.8`
(tension, peak, unloading, zero load, reloading). It writes the JSON curve with
per-fraction and per-element `kappa`, `damage`, `eps_eq`, weights and branch
damages, plus the final VTU with `damage` and `kappa` cell arrays:

```sh
PYTHONPATH=python python3 python/examples/mazars_strip.py curve.json strip.vtu
python3 mazars_strip.py strip.vtu
```

With one `.vtu` argument the default `mazars_strip.json` is written in the
current directory; with one `.json` argument the VTU is written beside it.
Limits: local small-strain plane-stress scalar damage on T3 with `beta = 1`,
one accepted scalar history per element, no nonlocal or fracture-energy
regularization, no crack closure or unilateral stiffness recovery, no
plasticity, thermal, contact, finite-strain or dynamics coupling. Softening is
mesh dependent and explicit `fractions` are required for a load path; the
bounded secant iteration may fail honestly on force-controlled steps past the
peak or at zero secant stiffness. `material_element` overrides `E` and `nu`
only, not the damage parameters. The Python tests cover PCG/direct oracles for
tension, compression with out-of-plane `ezz` and `AC > 1`, shear weights and
direction, unloading/zero-load/reloading, immutability, material overrides,
the JSON/VTU example, clean non-convergence and strict diagnostics/reactions.

### Plane nodal Coulomb friction results

With `friction(...)` or constructor `frictions=...`, `PlaneModel` runs the
small-strain elastic T3 nodal unilateral Coulomb contact path of
[plane](../plane/README.md). Each declared node contacts the fixed horizontal
rigid plane at `y = y_node - GAP_M` with normal `+y`; `GAP_M >= 0` is the
initial normal clearance in metres and `MU >= 0` is the Coulomb coefficient.
The plane is shared by all nodes only when the declarations use the same
`y_node - GAP_M`. The structure must still be restrained independently of the
contacts by ordinary `fix` statements (the solver support rank check runs
before contact), and a friction node cannot be fixed on x or y.

```python
import catory

mesh = catory.Mesh(
    [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
    [(0, 2, 1)],                       # 0-based nodes and cells
)
model = catory.PlaneModel(
    mesh, 1000.0, 0.0, 1.0,
    fractions=(0.5, 1.0, 0.5, 0.0))
model.clamp(1)
model.clamp(2)
model.friction(0, gap_m=0.2, mu=0.25)
model.force(0, fx=200.0, fy=-400.0)
result = model.solve()
last = result.fraction_history[-1]
node = last.nodes[0]
print(node.status, node.normal_N, node.tangential_N,
      last.cumulative_dissipation_J)
```

`where` accepts a boundary group name, a 0-based node index or an iterable of
indices, so the method composes directly with Gmsh boundary groups and
`assign_material` cell groups:

```python
mesh, groups = catory.read_gmsh("plate.msh")
model = catory.PlaneModel(mesh, 200.0, 0.0, 1.0, fractions=(0.5, 1.0))
model.assign_material(groups["stiff"], catory.Material(young=200.0, poisson=0.0))
model.assign_material(groups["soft"], catory.Material(young=100.0, poisson=0.0))
model.friction("bottom", gap_m=0.0, mu=0.2)
```

`frictions` is also accepted at construction as a mapping `{where: (gap_m,
mu)}` or an ordered sequence of `(where, gap_m, mu)` / `(where, (gap_m, mu))`
entries. `model.frictions` returns a copy of the `{node: (gap_m, mu)}` mapping
and `model.friction_nodes` the sorted 0-based node tuple. `to_text()` emits
`friction NODE GAP_M MU` lines with 1-based solver node ids in ascending node
order, alongside any `material_element` lines and `fractions`. Repeating the
same `(gap_m, mu)` on a node is idempotent; a conflicting value raises
`ModelError` without changing the model. Invalid or non-finite values, negative
gap or friction coefficient, empty or unknown selections, more than 128
friction nodes, and `friction` combined with `hyperelastic`, `plastic`
(including per-cell plastic overrides) or `thermal_expansion` are refused with
`ModelError`, in both directions and before any model mutation. Adding a
`fix` on a friction node's x or y dof, or declaring friction on an already
fixed node, is refused the same way.

Every accepted fraction is an immutable `FrictionFractionRecord` in
`result.fraction_history` (also `result.fractions`). Repeated fraction values
keep one record each in the requested order and `step` is their 1-based
position. Each record carries the contact step and friction summary lines:

| Field | Meaning |
| --- | --- |
| `fraction`, `step` | requested fraction value and 1-based step number |
| `active_set_iterations`, `accepted_residual_norm` | contact active-set count and accepted contact residual norm |
| `sum_rx_N`, `sum_fy_N` | reaction resultants on driven prescribed dofs (non-zero prescribed value before scaling), N; not contact efforts |
| `active`, `open`, `stick`, `slip` | contact status counts; `slip` is the number of sliding nodes, not a distance (`slip_count` is an alias) |
| `dissipation_J` | dissipation increment of this fraction, J (`incremental_dissipation_J` alias) |
| `cumulative_dissipation_J` | non-decreasing cumulative dissipation, J |
| `max_penetration_M`, `max_slip_M` | largest penetration and absolute slip increment over the declared nodes, m |
| `nodes` | tuple of `FrictionNodeRecord` in declared node order |

Each `FrictionNodeRecord` is frozen and names a 0-based mesh `node`:

| Field | Meaning |
| --- | --- |
| `status` | `"open"`, `"stick"`, `"slip_pos"` or `"slip_neg"` |
| `normal_N` | normal contact reaction `N >= 0` on the body in `+y`, N |
| `tangential_N` | signed tangential contact effort `T` in `+x` with `|T| <= MU N`, N |
| `clearance_M` | `GAP_M + uy`, m |
| `slip_M` | signed tangential increment `ux - ux_previous` (zero when open or sticking), m |
| `dissipation_J` | `-T * slip_M >= 0` (zero when open or sticking), J |

Open contacts carry `N = T = 0`; sticking contacts have zero tangential
increment inside the Coulomb cone; positive or negative slip statuses carry the
matching signed increment and `T = -MU N` or `T = +MU N`. The convenience
properties `is_open`, `is_sticking` and `is_sliding` classify a node record.
`result.reaction` and the `sum_rx_N`/`sum_fy_N` fields are **support
reactions**; contact forces are applied as external nodal loads by the solver,
so a free contact node prints a near-zero support reaction while its
`normal_N` and `tangential_N` live only in the per-node diagnostics above.
The final `result.displacement`, `result.stress`, `result.von_mises`,
`result.reaction` and `result.equilibrium` are the ordinary stdout fields of
the final accepted fraction, and `write_vtu` keeps the usual layout; the
per-node contact diagnostics are carried by the immutable history, not by
invented VTU arrays.

The parser is strict: missing, extra, reordered, malformed, non-finite,
numeric-separator or underflowed tokens, wrong fractions, step numbers or node
ids, unknown statuses, wrong counts, node or cumulative dissipation, maximum
penetration or slip, sign or Coulomb-cone violations, penetration or active
separation beyond the solver's local `clearance_tol_M` at any step, a final clearance that
disagrees with the final stdout displacement, or final reaction resultants that
disagree with the final stdout support reactions raise `OutputError`. A
friction model without `fractions` still produces one record at fraction `1.0`.

The [friction cycle example](examples/friction_cycle.py) builds the reference
triangle above and solves fractions `0.125 0.25 0.5 1.0 0.75 0.5 0.375 0.0`
in one run (opening, positive sliding, unloading with sticking, reversal to
negative slip, final opening), writing the per-step JSON curve plus the final
VTU. With one `.vtu` argument the JSON is written to `friction_cycle.json` in
the current directory, so the script also works from an isolated package
install:

```sh
PYTHONPATH=python python3 python/examples/friction_cycle.py curve.json final.vtu
python3 friction_cycle.py final.vtu       # isolated install, JSON defaults
```

Limits: small-strain plane-stress isotropic T3 elasticity only, at most 128
declared contact nodes, one contact condition per node, fixed horizontal rigid
plane, dry incremental Coulomb friction without tangential elastic compliance
or normal/tangential coupling beyond structural flexibility. Contact history is
driven only by explicit `fractions`; there is no automatic stepping, edge or
self-contact, 3D, finite-strain, plasticity or thermal coupling. The existing
support rank check still requires ordinary `fix` statements. The plane README
documents the solver tolerances and limitations; the Python tests check the
8-step rational reference oracle (cumulative dissipation `155/8 = 19.375 J`)
with both solvers, unloading and reversal, repeated fractions, Gmsh groups and
materials, malformed inputs and outputs, and the example's JSON/VTU files.

### Solid nodal Coulomb friction results

With `friction(...)` or constructor `frictions=...`, `SolidModel` runs the
small-strain elastic T4 nodal unilateral Coulomb contact path of
[solid](../solid/README.md). Each declared node contacts the fixed horizontal
rigid plane at `z = z_node - GAP_M` with normal `+z`; `GAP_M >= 0` is the
initial normal clearance in metres and `MU >= 0` is the Coulomb coefficient.
The structure must still be restrained independently of the contacts by
ordinary `fix` statements (the solver support rank check runs before contact),
and a friction node cannot be fixed on any of `x`, `y` or `z`. The option is
refused together with `hyperelastic` in both directions and before any model
mutation.

```python
import catory

mesh = catory.Mesh(
    [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0),
     (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)],
    [(0, 1, 2, 3)],                   # 0-based nodes and cells
)
model = catory.SolidModel(
    mesh, 3000.0, 0.0,
    fractions=(0.125, 0.25, 0.5, 1.0, 0.75, 0.5, 0.375, 0.0))
model.clamp(1)
model.clamp(2)
model.clamp(3)
model.friction(0, gap_m=0.2, mu=0.25)
model.force(0, fx=120.0, fy=160.0, fz=-400.0)
result = model.solve()
last = result.fraction_history[-1]
node = last.nodes[0]
print(node.status, node.normal_N, node.tangential_x_N,
      node.tangential_y_N, last.cumulative_dissipation_J)
```

`where` accepts boundary groups, a 0-based node index or an iterable of
indices, so declarations compose directly with box and Gmsh groups.
`model.frictions` returns a copy of the `{node: (gap_m, mu)}` mapping and
`model.friction_nodes` the sorted 0-based node tuple. `to_text()` emits
`friction NODE GAP_M MU` lines with 1-based solver node ids in ascending node
order, alongside any `fractions`. Repeating the same condition on a node is
idempotent; a conflicting value, negative gap or coefficient, non-finite
number, empty or unknown selection, more than 128 nodes, friction on a fixed
node or `friction` combined with `hyperelastic` raise `ModelError` without
changing the model.

Every accepted fraction is an immutable `SolidFrictionFractionRecord` in
`result.fraction_history` (also `result.fractions`). Repeated fraction values
keep one record each in the requested order and `step` is their 1-based
position. Each record carries the contact step and friction summary lines:

| Field | Meaning |
| --- | --- |
| `fraction`, `step` | requested fraction value and 1-based step number |
| `active_set_iterations`, `accepted_residual_norm` | contact active-set count and accepted contact residual norm |
| `sum_rx_N`, `sum_ry_N`, `sum_rz_N` | reaction resultants on driven prescribed dofs (non-zero prescribed value before scaling), N; not contact efforts |
| `active`, `open`, `stick`, `slip` | contact status counts; `slip` is the number of sliding nodes, not a distance (`slip_count` is an alias) |
| `dissipation_J` | dissipation increment of this fraction, J (`incremental_dissipation_J` alias) |
| `cumulative_dissipation_J` | non-decreasing cumulative dissipation, J |
| `max_penetration_M`, `max_slip_M` | largest penetration and Euclidean slip increment over the declared nodes, m |
| `sum_fx_N`, `sum_fy_N`, `sum_fz_N`, `sum_mx_Nm`, `sum_my_Nm`, `sum_mz_Nm` | force and moment balance resultants of the step about the origin |
| `nodes` | tuple of `SolidFrictionNodeRecord` in declared node order |

Each `SolidFrictionNodeRecord` is frozen and names a 0-based mesh `node`:

| Field | Meaning |
| --- | --- |
| `status` | `"open"`, `"stick"` or `"slip"` |
| `normal_N` | normal contact reaction `N >= 0` on the body in `+z`, N |
| `tangential_x_N`, `tangential_y_N` | signed tangential contact force components on the body, N |
| `tangential_N` | Euclidean norm `hypot(tangential_x_N, tangential_y_N)`, N |
| `clearance_M` | `GAP_M + uz`, m |
| `slip_x_M`, `slip_y_M` | signed tangential displacement increment since the accepted tangential reference, m |
| `slip_M` | Euclidean norm `hypot(slip_x_M, slip_y_M)`, m |
| `dissipation_J` | `-(T . slip) >= 0` (zero when open or sticking), J |
| `clearance_tol_M`, `tangential_tol_M`, `force_tol_N` | local validation tolerances reported by the solver |

Open contacts carry `N = T = 0` and zero slip; sticking contacts have zero
slip inside the Euclidean Coulomb disk `||T|| <= MU N`; sliding contacts obey
the vector law `T = -MU N slip/||slip||` with nonzero slip and non-negative
dissipation. The convenience properties `is_open`, `is_sticking` and
`is_sliding` classify a node record. `result.reaction` and the `sum_rx_N` /
`sum_ry_N` / `sum_rz_N` fields are **support reactions**; contact forces are
applied as external nodal loads by the solver, so a free contact node prints a
near-zero support reaction while its normal and tangential efforts live in the
per-node diagnostics. The final `result.displacement`, `result.stress`,
`result.von_mises`, `result.reaction` and `result.equilibrium` are the ordinary
stdout fields of the final accepted fraction, and `write_vtu` keeps the usual
layout; the per-node contact diagnostics are carried by the immutable history,
not by invented VTU arrays.

The parser is strict: missing, extra, reordered, malformed, non-finite,
numeric-separator or underflowed tokens, wrong fractions, step numbers or node
ids, unknown statuses, Euclidean tangential or slip norm mismatches, a
sticking force outside the Coulomb disk, sliding force not opposing the slip
vector, negative or inconsistent dissipation, wrong counts, node or cumulative
dissipation, maximum penetration or slip, penetration or closed separation
beyond `clearance_tol_M` at any step, a final clearance that disagrees with the
final stdout displacement, final reaction resultants that disagree with the
solved support reactions, final summary force or moment balance fields that
disagree with the solved loads, reactions and applied contact forces, final
`# solver` iterations or residual that disagree with the final contact step,
or equilibrium fields that disagree with the recomputed balance raise
`OutputError`. A friction model without `fractions` still produces one record
at fraction `1.0`. Every intermediate step is checked against the local laws
and totals, not only the last one.

The [3D friction cycle example](examples/friction_solid_cycle.py) builds the
tetrahedron above with an oblique tangential load direction
`(3/5, 4/5)`, solves the 8 fractions in one run (opening, oblique sliding on
the Euclidean disk, unloading with sticking, reversal and final opening) and
writes the per-step JSON curve plus the final VTU. The rational oracle gives
cumulative dissipation `155/8 = 19.375 J`. With one `.vtu` argument the JSON
is written to `friction_solid_cycle.json` in the current directory, so the
script also works from an isolated package install:

```sh
PYTHONPATH=python python3 python/examples/friction_solid_cycle.py curve.json final.vtu
python3 friction_solid_cycle.py final.vtu       # isolated install, JSON defaults
```

Limits: small-strain 3D isotropic linear T4 elasticity only, at most 128
declared contact nodes, one contact condition per node, fixed horizontal rigid
plane `z = z_node - GAP_M`, dry incremental Coulomb friction with the
Euclidean tangent disk and no tangential elastic compliance, and no coupling
to finite strain, hyperelasticity, plasticity, thermal expansion, damage,
dynamics, edge/face or self-contact. Contact history is driven only by explicit
`fractions`; there is no automatic stepping. The existing support rank check
still requires ordinary `fix` statements, and none of a friction node's three
dofs may be fixed. The solid README documents solver tolerances, active-set
bound and limitations.

### Thermal expansion in plane stress

Use the [coupled plate example](examples/thermoelastic.py) to pass a solved
temperature field directly to a T3 mechanical model.

```python
field = heat.solve()
plane.thermal_expansion(field, alpha=12e-6, reference=293.15, unit="K")
response = plane.solve()
```

The two models must have identical ordered points and cells, and both the
source thermal result and the target mechanical model must still match their
bound mesh geometry (otherwise `ModelError` is raised atomically before
modifying the mechanical model). Supply the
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

### Uniaxial elastoplastic point

`PlasticMaterial` wraps the Blood `plastic` point operator (small strain,
linear isotropic hardening). It is a single material point, not a finite element
model: it has no mesh, equilibrium solve or coupling with `PlaneModel` or
`SolidModel`. All constitutive calculations run in the Blood binary; Python only
writes the text model and reads the records.

```python
import catory

material = catory.PlasticMaterial(
    young_pa=210e9,          # E, Pa
    initial_yield_pa=250e6,  # initial yield stress, Pa
    hardening_pa=2e9,        # linear isotropic hardening H >= 0, Pa
)
history = material.history([0.001, 0.002, 0.0015, 0.001])
last = history[-1]
print(last.regime, last.stress_pa / 1e6, last.state.accumulated_plastic_strain)
```

The material is immutable and accepts finite SI values: `young_pa > 0`,
`initial_yield_pa > 0` and `hardening_pa >= 0` (`0` is perfect plasticity).
Values outside the normal f64 range are refused before running the binary.
`material.to_text(strains)` returns the model file text.

`strains` is an iterable of prescribed total axial strains at the end of each
step, dimensionless (m/m). At least one value is required. The initial state is
zero strain, zero stress and zero plastic state; the first increment is the first
strain and each later increment is `strain_n - strain_{n-1}`. Negative strain
and unloading are accepted. `material.history(strains, binary=None, workdir=None,
timeout=None)` runs `plastic MODEL_FILE` and returns an immutable `PlasticHistory`;
with `workdir`, `model.txt` and `results.txt` stay there.

`PlasticHistory` holds the material and a tuple of `PlasticStep`, supports
`len`, iteration, indexing and slicing, and exposes `strains`, `initial_state`,
`final_step` and `final_state`. All values are frozen dataclasses; every call
returns new states and never modifies a previous history.

| Type | Fields |
| --- | --- |
| `PlasticState` | `total_strain`, `plastic_strain` dimensionless; `accumulated_plastic_strain` dimensionless >= 0; `cumulative_dissipation_j_m3` J/m3 |
| `PlasticStep` | `number` (1-based), `strain_increment`, `stress_pa`, `state`, `current_yield_pa`, `consistent_tangent_pa`, `dissipation_increment_j_m3`, `stored_energy_j_m3`, `is_plastic` |
| Step properties | `total_strain`, `plastic_strain`, `accumulated_plastic_strain`, `cumulative_dissipation_j_m3`, `regime` (`"elastic"` or `"plastic"`) |

`PlasticState.initial()` returns the zero state. Stored energy density is
`sigma^2/(2 E) + H alpha^2/2`; step dissipation is `yield_0 * d_alpha` and
cumulative dissipation is `yield_0 * alpha`.

The [cycle example](examples/plastic_cycle.py) prints a loading, unloading and
reverse-loading history; an optional argument writes a one-point VTU snapshot of
the final state:

```sh
PYTHONPATH=python python3 python/examples/plastic_cycle.py cycle.vtu
```

### Nonlinear bar chain

`PlasticChain` wraps `plastic chain MODEL_FILE`, the 1D finite element solver
for elastoplastic bar elements in series. It reuses `PlasticMaterial` for each
element, prescribes the right-end displacement history and returns the global
equilibrium response. The left end is fixed, internal nodes are free and solved
by tridiagonal Newton iterations in the Blood binary; Python only checks inputs,
writes the model file and reads and validates the output. There is no Python
fallback engine.

```python
import catory

steel = catory.PlasticMaterial(200e9, 200e6, 20e9)
strong = catory.PlasticMaterial(200e9, 400e6, 20e9)

bar = catory.PlasticChain([
    catory.ChainElement(length_m=1.0, area_m2=1e-4, material=steel),
    catory.ChainElement(length_m=1.0, area_m2=1e-4, material=strong),
])
history = bar.history([0.0, 0.002, 0.0044, 0.002, -0.0004, -0.0028, 0.0])
last = history[-1]
print(last.force_n, last.nodes[1].displacement_m, last.stored_energy_j)
print(last.elements[0].stress_pa, last.elements[0].state)

# Same geometry with materials substituted: build another immutable chain.
swapped = catory.PlasticChain(
    catory.ChainElement(e.length_m, e.area_m2,
                        strong if e.material == steel else steel)
    for e in bar.elements)
other = swapped.history(history.displacements)
```

Units are SI: `length_m` (m), `area_m2` (m^2), displacements (m), forces and
residual (N), stresses and moduli (Pa), tangent stiffness (N/m), energies and
work (J). `ChainElement` requires positive normal-range length and area, a
finite normal-range volume, and a `PlasticMaterial`. Elements may also be given
as `(length_m, area_m2, material)` triples. `PlasticChain` accepts 1 to 100000
elements, orders them from the fixed end to the right end, deduplicates equal
materials when writing the model file and exposes `elements` and
`node_positions_m`.

`bar.to_text(displacements)` returns the documented model text. At least one
right-end displacement is required; the initial state is zero strain and stress,
and each step applies the total displacement as an absolute target. Negative
displacements, unloading and repeated values are accepted.
`bar.history(displacements, binary=None, workdir=None, timeout=None)` runs
`plastic chain MODEL_FILE`; with `workdir`, `model.txt` and `results.txt` stay
there. `history` is an immutable `ChainHistory` supporting `len`, iteration,
indexing and slicing, with `displacements`, `initial_states` and `final_step`.
All values are frozen dataclasses; every call returns a new history and never
changes a previous one.

| Type | Fields |
| --- | --- |
| `ChainElement` | `length_m`, `area_m2`, `material`; property `volume_m3` |
| `ChainNodeState` | `index` (0-based), `x_m`, `displacement_m` |
| `ChainElementState` | `index` (0-based), `strain`, `stress_pa`, `state` (`PlasticState`), `current_yield_pa`, `consistent_tangent_pa`, `stored_energy_j`, `step_dissipation_j`, `cumulative_dissipation_j`, `force_n`, `is_plastic` |
| `ChainStep` | `number` (1-based), `displacement_m`, `iterations`, `residual_n`, `force_n`, `reaction_left_n`, `tangent_stiffness_n_m`, `stored_energy_j`, `step_dissipation_j`, `cumulative_dissipation_j`, `trapezoid_work_j`, `nodes`, `elements` |
| `ChainHistory` | `chain`, `steps`; properties `displacements`, `initial_states`, `final_step` |

`ChainElementState` also exposes `total_strain`, `plastic_strain`,
`accumulated_plastic_strain`, `cumulative_dissipation_j_m3` (per unit volume)
and `regime`. `reaction_left_n` is the fixed-end reaction, opposite to
`force_n`; free-node equilibrium requires equal element forces. Element stored
energy, step dissipation and cumulative dissipation are integrated over the
element volume in J; `ChainStep.trapezoid_work_j` is the cumulative trapezoidal
integral of force against prescribed displacement. It equals stored plus
cumulative dissipated energy when each step stays on an affine
force-displacement branch.

The binary exit status is `0` on success, `2` on rejected input and `1` on a
computation or output failure. Python raises `InputRejected` or `SolveFailed`
with the `plastic-chain` diagnostic; malformed or inconsistent output with exit
status `0` raises `OutputError`.

The [two-section bar example](examples/plastic_bar.py) runs a reference bar,
then exchanges the materials while keeping the geometry and load history fixed:

```sh
PYTHONPATH=python python3 python/examples/plastic_bar.py
```

## Errors

All derive from `catory.CatoryError`.

| Exception | Cause |
| --- | --- |
| `ModelError` | invalid argument or mesh/group geometry mutation on a model or transfer (found before mutating model state, before invoking the solver, or before returning solver results if the mesh changed mid-call) |
| `BinaryNotFoundError` | solver missing or not executable |
| `InputRejected` | solver exit 2: material, degenerate element, mechanism, no temperature reference, ... |
| `SolveFailed` | solver exit 1: no convergence, values outside the f64 range, ... |
| `SolverError` | base of the two above; also timeout (`returncode` None) or signal |
| `OutputError` | exit 0 with incomplete or inconsistent output (wrong step count or order, non-finite or unexpected values, mismatched echo, invalid regime, equilibrium or energy identities), or mesh/group mismatch detected before VTU/PVD export |

Solver errors keep `returncode`, `stderr` and, when the message names a line of
the model file, `input_line`. `PlasticMaterial` and `PlasticChain` raise the same
errors; malformed `plastic` or `plastic chain` output with exit status 0 raises
`OutputError`.

## Limits

The limits of each solver apply ([plane](../plane/README.md),
[solid](../solid/README.md), [thermal](../thermal/README.md)). The plastic point
is uniaxial small strain with linear isotropic hardening only: no triaxial or
plane stress/strain state, kinematic hardening, softening, rate dependence,
damage, thermal strain or stress-controlled steps. Its history is prescribed
total strain only and it does not feed a nonlinear structural solver. The bar
chain is 1D small strain with linear isotropic hardening only, displacement
control at the right end, no distributed loads or interior nodal forces and at
most 100000 elements. In particular, first-order elements are stiff in bending
and there is no error estimate: refine and compare. Meshes and results are held in Python lists and passed as text, which suits
small and medium models. The mesh-binding guard retains shared references to
immutable point and cell rows (`~8 * (N + C)` bytes on 64-bit Python, `O(N + C)`
per full geometry check with a C-level identity fast path, `O(K)` per
`CellGroup` check, and `O(C + F)` when validating a boundary group of `F`
facets). Frequent individual per-node or per-cell calls on a large model
therefore incur linear geometry checks per call; use `force_many`,
`temperature_many` and `source_many` to apply many distinct nodal or cell
values atomically with a single full geometry check per batch. Result field lists remain mutable,
`CellGroup` tracks connectivity rather than spatial coordinates, explicit
construction of a new result on a modified or different `Mesh` rebinds to the
supplied domain, result dataclasses are not intended for subclassing, and no
guarantee is provided against concurrent in-place mutations from another
thread.

## Longitudinal and continuum dynamics

See the [dynamics guide](DYNAMICS.md) for the 1D Blood dynamic bar (nodal
fields, force histories and restarts) and for the pure-Python 2D/3D continuum
transient solvers (`solve_transient_q4`, `solve_transient_h8`,
`solve_transient_t6`, `solve_transient_q8`, `solve_transient_t10`) with
incremental average-acceleration Newmark integration and atomic PVD/VTU
export. T3/T4 transient dynamics (`solve_transient_2d`, `solve_transient_3d`)
are described in [ELEMENTS.md](ELEMENTS.md). The
[example](examples/dynamic_bar.py) reuses section geometry and elastic moduli
from a `PlasticChain` and supplies densities in kg/m³.

## Dense Python analyses and element guides

Six guides cover the additional Python modules:

- [Modal analysis](MODAL.md): free-vibration analysis of every continuum
  element — 2D T3/Q4/T6/Q8 and 3D T4/H8/T10 — via `solve_modal_2d`,
  `modal_2d_from_model`, `solve_modal_q4`, `solve_modal_t6`, `solve_modal_q8`,
  `solve_modal_3d`, `modal_3d_from_model`, `solve_modal_h8` and
  `solve_modal_t10`, with consistent/HRZ/row-sum mass, mass-normalised modes,
  VTU export for all element types and the 240 free-DOF dense limit. It
  cross-references the structural modal solvers in [STRUCTURES.md](STRUCTURES.md).
- [Linear buckling](BUCKLING.md): linear prebuckling response, geometric
  stiffness `K_g`, positive critical load factors, VTU export and the 240
  free-DOF dense limit for every continuum element — 2D T3/Q4/T6/Q8 and 3D
  T4/H8/T10 — via `solve_buckling_2d`, `solve_buckling_q4`,
  `solve_buckling_t6`, `solve_buckling_q8`, `solve_buckling_3d`,
  `solve_buckling_h8` and `solve_buckling_t10`, with cross-references to
  structural frame/truss buckling.
- [Elements, heat conduction, axisymmetry, quality, transient dynamics and harmonic response](ELEMENTS.md):
  the complete 7-element continuum matrix (T3, T6, Q4, Q8, T4, T10, H8)
  across all six analyses — static elasticity, modal analysis, linear
  buckling, steady/transient thermal conduction, transient dynamics + PVD and
  steady-state harmonic FRF — with `t3_to_t6`, `solve_t6`, `t4_to_t10`,
  `solve_t10`, `box_h8`, `solve_h8`, `rectangle_q4`, `solve_q4`, `q4_to_q8`,
  `solve_q8`, `solve_thermal_q4`, `solve_thermal_h8`, `solve_thermal_t6`,
  `solve_thermal_q8`, `solve_thermal_t10` and their `solve_thermal_transient_*`
  counterparts, `solve_harmonic_q4`/`solve_harmonic_h8`/`solve_harmonic_t6`/
  `solve_harmonic_q8`/`solve_harmonic_t10`, `solve_transient_q4`/
  `solve_transient_h8`/`solve_transient_t6`/`solve_transient_q8`/
  `solve_transient_t10`, exact Jacobian positivity certification and quadrature
  scope by element, dense node/DOF limits, `PlaneModel(..., axisymmetric=True)`,
  `mesh_quality` for T3/T4 meshes, `mesh_quality_q4/h8/t6/q8/t10` and
  `mesh_quality_element` for higher-order meshes, higher-order Gmsh readers
  `read_gmsh_q4/h8/t6/q8/t10`, uniform mesh refinement and conforming
  conversions (`refine_t3`, `refine_t4`, `refine_q4`, `refine_h8`, `q4_to_t3`,
  `h8_to_t4`), and 2D/3D Newmark dynamics with atomic
  ParaView `.pvd`/`.vtu` export (`solve_transient_2d`, `solve_transient_3d`,
  `write_pvd`, `write_vtu`). T3/T4 static elasticity and thermal conduction
  remain the Blood-backed `PlaneModel`/`SolidModel`/`ThermalModel` paths.
- [Structures](STRUCTURES.md): the complete 2D/3D frame and truss suite —
  static (`solve_frame_2d`, `solve_frame_3d`, `solve_truss_2d`,
  `solve_truss_3d`), modal (`solve_frame_modal_2d/3d`,
  `solve_truss_modal_2d/3d`), buckling (`solve_frame_buckling_2d/3d`,
  `solve_truss_buckling_2d/3d`), transient dynamics
  (`solve_frame_dynamics_2d/3d`, `solve_truss_dynamics_2d/3d`) and harmonic FRF
  (`solve_frame_harmonic_2d/3d`, `solve_truss_harmonic_2d/3d`) — plus the
  `catory.sections` cross-section properties library (`CrossSection`,
  `rectangle_section`, `hollow_rectangle_section`, `circle_section`,
  `tube_section`, `i_beam_section`, `t_section`) feeding `FrameMember3D`
  directly.
- [Harmonic response](HARMONIC.md): steady-state FRF of all seven continuum
  elements — 2D T3/Q4/T6/Q8 and 3D T4/H8/T10 — with Rayleigh and structural
  damping, complex loads, exact undamped resonance detection, 120 free-DOF and
  500-frequency limits (`solve_harmonic_2d`, `solve_harmonic_3d`,
  `solve_harmonic_q4`, `solve_harmonic_h8`, `solve_harmonic_t6`,
  `solve_harmonic_q8`, `solve_harmonic_t10`), with cross-references to the
  structural harmonic solvers and the `ui/editor` `harmonic` and `stress` CLI
  subcommands.
- [Stress post-processing](STRESS.md): 2D/3D principal stresses and invariants,
  exact hydrostatic/deviatoric separation, element principal stresses for
  Catory results and area/volume-weighted nodal averaging
  (`principal_stresses_2d`, `principal_stresses_3d`,
  `element_principal_stresses`, `nodal_stress_average`).

The modal, buckling, frame, truss, harmonic, stress, T6/T10/H8, Q4/Q8, thermal
Q4/H8/T6/Q8/T10, quality (`quality_elements.py`), higher-order Gmsh import
(`gmsh_elements.py`), transient and PVD modules use only the Python
standard library and call no Blood binary; axisymmetric elasticity uses the
compiled `plane` binary. Dense limits are 120 free DOFs and 500 frequencies for
harmonic (all seven continuum elements, frames and trusses), 240 for modal and
buckling (all seven continuum elements, frames and trusses), 240 for transient
dynamics (T3/T4 with up to 100000 steps, Q4/H8, frames and trusses up to 2000
steps), 120 free DOFs and up to 2000 steps for quadratic T6/Q8/T10 transient
dynamics, 300 for frame 2D/3D, truss static, static T6/Q4/Q8 and all five
thermal dense solvers (free temperatures/nodes), and 360 for static T10 and H8.
They target validation, prototyping and small or moderate meshes, not
large-scale production replacing the compiled solvers.

## Tests

The tests run the real binaries against analytical solutions, including the two
reference bars and their section permutations:

```sh
cd python && python3 -m unittest discover -s tests -v
```

Set `CATORY_PLASTIC` (or `CATORY_HOME`) so the plastic and chain tests find the
built `plastic` binary; they never skip when a binary is missing.
