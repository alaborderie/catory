# Python contract for Robin boundaries

## Model

`ThermalModel.convection(self, group, h, ambient)` adds one film to every
facet in a named boundary group. Resolve the group as for `flux`. Require an
existing, nonempty group of exterior edges (2D) or triangular faces (3D).
Validate all facets and both scalar arguments before changing the model.
On failure raise the same exception type as the corresponding model validation
and leave the model and its serialized text unchanged.

Use finite floats, excluding nonzero subnormals. Require `h > 0` in W/(m² K).
Interpret `ambient` in the model's `temperature_unit`, just like prescribed
temperatures. Zero and negative Celsius values are valid. Do not convert an
ambient temperature independently of other temperatures.

After `dimension`, emit one line per facet using one-based node IDs and
Python float repr, omitting the third ID in 2D.

```text
convection n1 n2 {h!r} {ambient!r}
convection n1 n2 n3 {h!r} {ambient!r}
```

Preserve repeated calls and overlaps with `flux` and `temperature`. Each film
adds `h (ambient - T)` to the entering flux density. A film supplies a
temperature reference for its connected component, including models without
any prescribed temperatures.

## Results

Keep `ThermalResult.energy` at exactly four keys, `source_W`,
`boundary_flux_W`, `reaction_W` and `imbalance_W`. Append a defaulted
`convection: ConvectionResult | None = None` field to the result. This preserves
existing constructor calls and code that iterates over the energy mapping.

In `results.read_thermal`, accept one optional record immediately after energy.

```text
# convection heat_W C neumann_flux_W N facets F
```

Expose `heat_W` (net convective power entering the solid), `neumann_flux_W`
(power from prescribed fluxes) and `facets` (distinct convecting facets).
Require finite powers and a positive integer count. Reject duplicate or malformed
records. Absence leaves `convection` as `None`.

Check `boundary_flux_W = N + C` when present. Always check
`source_W + boundary_flux_W + reaction_W = imbalance_W`. Use accurate summation
and allow for rounding of each printed operand, especially after cancellation.
Apply the existing balance tolerance to the reported imbalance. Never add
either component a second time to the energy balance.

## Tests for python/tests/

- Compare serialized 2D and 3D lines, including repeated calls, overlapping
  groups, prescribed temperatures, fluxes and equivalent Celsius/Kelvin walls.
- Verify unchanged state after unknown, empty or invalid groups, a bad final
  facet, nonpositive coefficients, nonnumeric, nonfinite or subnormal inputs.
- Solve a mixed wall and a pure Robin wall with generation. Check analytic
  temperatures, entering signs, zero pure Robin reaction and distinct counts.
  Include disconnected parts with and without a reference on each part.
- Read legacy output and new output with mixed fluxes. Assert the exact energy
  key set and optional field. Cover near cancellation, inconsistent totals,
  duplicate or truncated records, bad labels, nonfinite powers and invalid counts.
