# Transient heat conduction

`ThermalModel` uses backward Euler with a consistent capacity matrix on
T3 triangles or T4 tetrahedra. This 0.2 m wall starts at 20 °C, generates
heat throughout its volume and loses heat to air on its right face.

```python
import catory

mesh = catory.rectangle(0.2, 1, 4, 2)
left = mesh.cell_group([i for i, cell in enumerate(mesh.cells)
                        if max(mesh.points[j][0] for j in cell) <= 0.1])
wall = catory.ThermalModel(mesh, 1.5, thickness=0.5, temperature_unit="degC")
wall.heat_capacity(1.2e6)
wall.heat_capacity(2.4e6, group=left)
wall.initial_temperature(20)
wall.source(2000)
wall.convection("xmax", 12, 10)
wall.transient(dt=600, steps=4)

result = wall.solve()  # solve(direct=True) selects LDLt instead of CG
for step in result.steps:
    print(step.time_s, max(step.temperature), step.energy["storage_W"])
```

Use metres, conductivity in W/(m K), volumetric capacity `ρ cp` in J/(m³ K),
source in W/m³ and film coefficient in W/(m² K). Thickness is required in
2D and omitted in 3D. Use one temperature scale throughout, K or degC.

- Set a positive global capacity even when overriding every cell.
  A `CellGroup` must belong to this mesh. Python indices start at zero.
- For a nonuniform initial field, use `initial_temperature(where, T0)` with
  a node index, boundary name or iterable of indices. Cover all nodes,
  including prescribed ones. Conflicting assignments raise `ModelError`.
- Use a positive fixed step in seconds and 1 to 100000 integer steps.
  Properties, loads and boundary data are constant. Halving the time step
  should roughly halve the first-order time error once sufficiently resolved.
  Omit capacity, initial data and `transient` for a steady solve.

`ThermalTransientResult.steps` contains one `ThermalStepResult` per solved
time, starting at `dt_s`. The initial field is excluded. Each step reports
its index, time, nodal temperatures and reactions, element fluxes, solver
diagnostics, energy and optional convection. The history retains all steps
in memory. Its `temperature`, `reaction`, `flux`, `energy` and `convection`
properties refer to the last step.

At each step, in watts,
`source_W + boundary_flux_W + reaction_W - storage_W = imbalance_W ≈ 0`.
Boundary power includes inward flux and convection. Storage is the change
in integrated `ρ cp T` divided by the time step. A fully insulated body
needs no prescribed temperature or convection. Without a source it conserves
internal energy. With uniform capacity, source and initial temperature,
`T(t) = T0 + Q t / (ρ cp)`.

For saved [solver output](../thermal/README.md#transient-conduction), use
`catory.results.read_thermal_transient(mesh, output, temperature_unit, method="cg")`
with the full text and method `"cg"` or `"ldlt"`. Optional `expected_steps`,
`expected_dt` and `expected_convection_facets` check the run against the model.

## ParaView time series

After solving the wall above, export the history. The method returns a
`pathlib.Path` to `series.pvd`. Open that file in ParaView and use the time
controls to step through the solution.

```python
index = result.write_pvd("wall_history", cell_groups={"left": left})
print(index)  # wall_history/series.pvd
```

`result.write_pvd(directory, cell_groups=...)` creates a **new** directory.
Its parent must already exist (`FileNotFoundError` otherwise). An existing
file or directory raises `FileExistsError` and is left untouched. Invalid
histories, fields or cell groups raise `OutputError`. If writing fails, the
exporter tries to remove the files and directory it created.

Each solved step has one VTU file, from `dt_s` through `N * dt_s` seconds
for N steps. There is no frame at time zero. Each frame repeats the mesh,
so disk usage grows with the number of steps times the mesh size.
The collection `series.pvd` is written last and uses relative paths.
Move the whole directory together.

- **PointData** contains `temperature_K` or `temperature_degC` and nodal
  reactions `reaction_W` in watts.
- **CellData** contains `heat_flux_W_m2` in W/m² (XYZ, with z = 0 in 2D).
  Each optional cell group from this mesh adds a separate `UInt8` mask
  `group_<name>` (1 inside, 0 outside). Groups may overlap.
- **FieldData** contains `TimeValue` in seconds and five powers in watts,
  `balance_source_W`, `balance_boundary_flux_W`, `balance_reaction_W`,
  `balance_storage_W` and `balance_imbalance_W`. Only runs with convection
  include `convection_W` and `neumann_flux_W`, both in watts.

Use this export for visualization. Keep the original text output for solver
diagnostics.
