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
