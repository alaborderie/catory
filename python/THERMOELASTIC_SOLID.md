# 3D T4 Linear Thermoelasticity (`SolidModel.thermal_expansion`)

Unidirectional coupling from steady 3D conduction (`ThermalModel`) to small-strain 3D linear isotropic elasticity (`SolidModel`) on the same conforming T4 mesh.

## Model and Binary Contract

Each T4 element receives an isotropic thermal eigenstrain:

$$\varepsilon^{\mathrm{th}}_e = \alpha_e \left(\frac{1}{4}\sum_{i=0}^{3}(T_{n_i} - T_{\mathrm{ref}})\right) \mathbf{I}$$

- Nodal temperature differences $T_{n_i} - T_{\mathrm{ref}}$ are summed exactly before averaging, so the element thermal strain is invariant under all 24 node permutations and immune to cancellation.
- Consistent nodal thermal forces $\mathbf{f}^{\mathrm{th}}_e = \int_{\Omega_e} \mathbf{B}^T \mathbf{D} \varepsilon^{\mathrm{th}}_e \, dV$ use $\sigma^{\mathrm{th}}_e = \frac{E}{1 - 2\nu}\,\varepsilon^{\mathrm{th}}_e$ and are summed exactly per DOF together with external mechanical loads.
- Total element stresses are $\sigma_e = \mathbf{D}(\varepsilon_e - \varepsilon^{\mathrm{th}}_e)$; nodal reactions and global force/moment equilibrium are computed directly from the corrected total stresses and external loads.
- Works with both PCG (default) and sparse LDLᵀ (`direct=True` / `--direct`), with or without `fractions` (mechanical loads and prescribed displacements scale by `fraction`; thermal eigenstrains stay at full value).

## Python API

```python
tmodel = catory.ThermalModel(mesh, conductivity=15.0, temperature_unit="degC")
# ... boundary conditions ...
thermal_res = tmodel.solve()

smodel = catory.SolidModel(mesh, young=200e9, poisson=0.3)
# ... supports and optional mechanical loads ...
smodel.thermal_expansion(
    thermal_res,
    alpha=12e-6,          # global 1/K (or None if element_alpha covers all cells)
    reference=20.0,       # reference temperature in `unit`
    unit="degC",          # "K" (default) or "degC"; converts thermal_res when needed
    element_alpha={1: 6e-6},  # optional per-cell or CellGroup overrides
)
# Additional overrides after thermal_expansion():
# smodel.expansion_element(cell_index, alpha)
# smodel.assign_expansion(cell_group, alpha)
result = smodel.solve(direct=False)
```

## Unsupported Combinations and Atomic Refusals

Thermal expansion in `solid` / `SolidModel` is strictly limited to linear elasticity:

- Combining `expansion` with `plastic` (or `plastic_element`), `hyperelastic`, or `friction` is refused explicitly in both `SolidModel` (atomically, leaving the model unchanged) and the `solid` binary (exit code 2, empty stdout, diagnostic on stderr).
- Mismatched meshes, invalid units (`"K"` / `"degC"` only), missing or duplicate nodal temperatures, duplicate or out-of-range element overrides, and non-finite numbers are refused atomically in `SolidModel` (subnormal non-zero numbers are additionally refused by the `solid` binary with exit code 2).
- Calling `thermal_expansion()` again on the same `SolidModel` replaces the previous thermal configuration and any per-cell overrides.

## Scope and Limits

- Small strains and linear isotropic elasticity only; elastic moduli `(E, nu)` remain global in `solid` (only `alpha` can be overridden per T4 element).
- Unidirectional coupling only (temperature drives mechanics; mechanical deformation does not feed back into conduction).
- Coupled thermo-plasticity, thermo-hyperelasticity, and thermo-contact are out of scope and explicitly refused.
- Example: `python/examples/thermoelastic_solid.py`.
