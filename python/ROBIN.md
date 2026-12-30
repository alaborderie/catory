# Robin convection in steady conduction

`ThermalModel.convection(group, h, ambient)` adds a film with incoming heat
flux density `q_in = h * (ambient - T)` in W/m². A cooler fluid removes heat
from the body, so the reported convective power is negative.

```python
import catory

mesh = catory.rectangle(0.2, 0.1, nx=8, ny=4)
wall = catory.ThermalModel(mesh, conductivity=5, thickness=0.01, temperature_unit="degC")
wall.temperature("xmin", 100)
wall.convection("xmax", h=25, ambient=20)
result = wall.solve()
print(result.convection.heat_W, result.energy["reaction_W"])  # about -1 W, +1 W
```

The exposed surface reaches 60 °C. The [full example](examples/robin_convection.py)
compares all nodal temperatures with the analytical profile and writes a VTU file.

## Inputs and limits

- `group` names a nonempty group of exterior T3 edges or T4 triangular faces.
  Each facet must have distinct nodes. In 2D the exposed area is edge length
  times the model thickness, both in metres.
- `h` is a strictly positive constant in W/(m² K). Use the same temperature
  unit for `ambient` and prescribed temperatures. The model labels values
  as `"K"` or `"degC"` without conversion. Zero and negative °C are valid.
  Both arguments must be finite numbers. Subnormal values, booleans and
  strings raise `ModelError`. An invalid call leaves the model unchanged.
- Films add on repeated or overlapping groups. A prescribed `flux` adds to
  the film flux. At prescribed temperatures the film contributes to reactions.
- Each connected component needs a prescribed temperature or a film.
  The solver rejects an unanchored component with `InputRejected`.

## Power balance

`ThermalResult.convection` is `None` without films. Otherwise it is a frozen
`catory.ConvectionResult` with three fields.

| Field | Meaning |
| --- | --- |
| `heat_W` | Net power entering through all films, in W |
| `neumann_flux_W` | Net power entering through prescribed fluxes, in W |
| `facets` | Number of distinct coated edges or faces, counting overlaps once |

`ThermalResult.energy` keeps its four original keys. All powers are in watts.
A positive reaction supplies heat to maintain a prescribed temperature.

```text
boundary_flux_W = neumann_flux_W + heat_W
imbalance_W = source_W + boundary_flux_W + reaction_W
```

The reader accepts legacy output without films. When solving a model it
requires exactly one `# convection` line immediately after `# energy` if
films were requested, and none otherwise. Missing, misplaced or malformed
diagnostics, nonfinite powers, and incorrect facet counts raise `OutputError`.
The reader checks the applicable identities above within output rounding
tolerance. The reported imbalance itself can be nonzero.
