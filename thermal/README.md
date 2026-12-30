# Catory thermal

Steady and transient isotropic heat conduction with 3-node
triangles (T3, 2D) and 4-node tetrahedra (T4, 3D), written in Blood.
Sparse matrix, solver and number handling come from `../fem`, shared with
`../plane` and `../solid`.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`), Clang and Python 3.

```sh
make thermal               # build/thermal
make check                 # type check and lint
make test                  # build, then tests/ against build/thermal
make example               # examples/plate.txt and examples/bar.txt
./build/thermal MODEL_FILE > results.txt
./build/thermal --direct MODEL_FILE > results.txt   # sparse LDLt, see ../fem/DIRECT.md
```

## Model file

One statement per line, fields separated by spaces or tabs, `#` starts a comment.
`dimension` must come before any `node`, `element`, `flux` or `convection`. Other statements,
including `conductivity_element`, come in any order. SI units. Temperatures may
be in K or degrees C: conduction only depends on differences, and results use
the scale of the input.

| Statement | Meaning |
| --- | --- |
| `dimension 2` or `3` | once |
| `conductivity k` | once, W/(m K), `k > 0`, default for elements without an override |
| `conductivity_element element k` | optional, W/(m K), `k > 0`; replaces the conductivity of that 1-based element; at most once per element, the element must exist |
| `thickness t` | once, m, required in 2D, refused in 3D |
| `node id x y [z]` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3 [n4]` | ids are 1, 2, 3, ... in file order; either orientation |
| `temperature node T` | prescribed temperature, once per node |
| `source element Q` | volume heat generation, W/m^3; repeated lines add up |
| `flux n1 n2 [n3] q` | boundary heat flux, W/m^2, on an edge (2D) or face (3D) |
| `convection n1 n2 [n3] h T_ambient` | Robin boundary condition, film coefficient `h` in W/(m² K), ambient temperature on the same scale as `temperature` |

**Flux sign: a positive `q` enters the body**, a negative one leaves it. `flux`
is accepted only on an edge or face that belongs to exactly one element; repeated
lines add up. An unconstrained boundary without flux or convection is adiabatic.

Use `convection n1 n2 h_W_per_m2K T_ambient` on a 2D edge and
`convection n1 n2 n3 h_W_per_m2K T_ambient` on a 3D triangular face.
The entering heat flux density is `q_in = h (T_ambient - T)`. For example,
`convection 2 3 10 20` cools a 2D edge at 30 °C by 100 W/m².
Each line adds its own contribution, even on a repeated facet with a
different ambient temperature. On a given facet, statement order and node order
do not matter. A prescribed `flux` adds to this exchange. Prescribed nodal
temperatures remain fixed and their reactions include convection.

In steady state each connected part needs a prescribed temperature or at least one convection
facet. Pure Robin problems therefore need no `temperature` lines. The solver
rejects nonpositive `h`, unknown or repeated nodes, nonexistent or interior
facets, and convection conductances outside the f64 range (status 2).

Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Transient conduction

Add these statements to a T3 or T4 model to solve
`cv ∂T/∂t = div(k grad T) + Q`. For example, on a single triangle initially
at 20 °C, the following records request four steps of 15 s each.

```text
capacity 2400000
initial_temperature 1 20
initial_temperature 2 20
initial_temperature 3 20
transient 15 4
```

- `capacity cv` is required once. Use positive volumetric heat capacity
  `ρ cp` in J/(m³ K). Optional `capacity_element id cv` replaces it once per
  existing element. The global value remains required even with overrides.
- Supply `initial_temperature node T0` exactly once per node, including
  prescribed nodes. A fully adiabatic body needs no temperature reference.
- Supply `transient dt_s steps` once with a positive time step in seconds
  and 1 to 100000 integer steps. Capacity and initial data without this
  statement are rejected. Loads and boundary conditions stay constant.

Backward Euler solves `M (T_n - T_previous) / dt + K T_n = F` with the
consistent capacity matrix. On a simplex of dimension d and volume V
(area times thickness in 2D), each off-diagonal entry of M is
`cv V / ((d+1)(d+2))` and each diagonal entry is twice that value.
Time accuracy is first order. Refine the time step to check the error.

After the mesh and DOF summaries, the output starts with
`# transient scheme backward_euler dt DT steps S`. Each step from 1 to S
starts with `# step n time_s t` at `t = n DT`, followed by solver diagnostics,
the energy line below, optional convection diagnostics, nodes and elements.

```text
# energy source_W a boundary_flux_W b reaction_W c storage_W s imbalance_W r
```

Storage is the integral of `cv (T_n - T_previous) / dt` in watts. Reactions
include the capacity term. Positive storage means warming in the aggregate.
At each step `a + b + c - s = r ≈ 0`. An insulated body without sources
conserves internal energy while its temperature can redistribute.
See the [Python example](../python/TRANSIENT.md) for a layered wall.

## Steady-state output

Text on stdout, one record per line. `#` lines carry diagnostics and column names.

```
# solver cg jacobi iterations n relative_residual r
# energy source_W a boundary_flux_W b reaction_W c imbalance_W d
# convection heat_W C neumann_flux_W N facets F
node id x_m y_m [z_m] T reaction_W
element id qx_W_m2 qy_W_m2 [qz_W_m2]
```

The `# convection` line appears immediately after `# energy` only for models
with convection. `heat_W` sums `h A (T_ambient - T_mean)` over all films,
where `T_mean` is the mean nodal temperature and `A` includes thickness in 2D.
`neumann_flux_W` sums the power from `flux` lines. `facets` counts distinct
edges or faces with convection. The four fields of `# energy` are unchanged.
`boundary_flux_W` sums both entering powers before rounding, so adding the
printed values may differ by roundoff. Without convection the output is unchanged.

- `element` lines give the heat flux density vector `q = -k grad T`, using the
  element's local `k`, constant per element, pointing from hot to cold. It is
  not the input sign convention: on a face with outward normal `n`, the entering
  flux is `-q . n`.
- `reaction_W` is `K T - F`: on a prescribed node, the heat the support must
  supply to the body (negative: it removes heat). On a free node it is the
  residual, near zero.
- **Nodal rounding:** the load `F` of a node is its exact sum rounded once to
  f64. Beside opposed fluxes of 1e20 W, a 1 W source on the same node is below
  that rounding: the node's `reaction_W` does not show it, and adding the printed
  nodal reactions does not give the total. Read totals from the `# energy` line,
  which uses the exact loads. On a free node the solver works with the rounded
  load, and heat lost that way shows in `imbalance_W`.
- Energy: `source_W + boundary_flux_W + reaction_W = 0` up to `imbalance_W`,
  the exact sum of all loads (before nodal rounding) and support flows. `source_W + boundary_flux_W
  + reaction_W`, added from the printed values, can differ from it by rounding.
  A run where a free system does not balance within the rounding and solver
  tolerance, or whose balance is not resolved (see Limits), is refused.
- `iterations` is the total over the free systems, `relative_residual` the
  worst of them.
- `parts` in the first line counts the connected parts of the mesh (elements
  sharing a node). Each needs a temperature or convection reference.

Exit status: 0 solved, 2 input or model rejected, 1 solve or output failed.
Nothing is written to stdout on rejection or failed solve. A write error can
leave partial output, with status 1.

## Method

- CSR conductance assembled for each element's local conductivity over the
  largest element conductivity used by the mesh (exactly `k = 1` when uniform),
  with that largest conductivity applied in wide precision; conjugate gradient
  with Jacobi preconditioner from `../fem`, with its acceptance rule per
  independent system and the same local conductances in reactions and balances.
- Each free system (free nodes linked by non-zero conductances) is solved on its
  own, for `T` minus a local temperature reference, with
  its own scale, residual test and heat balance. A large common offset does not
  cost digits, and a huge temperature elsewhere, even across a prescribed node,
  cannot hide a source. Fluxes and reactions are computed from temperature
  differences, so recomputing them from the printed `T` can be less accurate
  than the printed values.
- The heat of each node, `source_W`, `boundary_flux_W`, `reaction_W` and
  `imbalance_W` are exact sums of their terms rounded once: statements that
  cancel do so in any order.
- Sources and fluxes are integrated exactly for constants: each node of the
  element, edge or face receives an equal share.
- Convection uses the consistent boundary matrix. For an edge of length `L`
  and thickness `t`, multiply `[[2,1],[1,2]]` by `h t L / 6`. For a triangular
  face of area `A`, multiply `[[2,1,1],[1,2,1],[1,1,2]]` by `h A / 12`.
  Each facet node receives an equal share of `h A T_ambient` with `A = t L` in 2D.
- An element is degenerate when the determinant of its edge matrix is below
  `1e-10 * longest_edge^dim`.

## Heat balance at high conductivity contrast

For each connected free system, the absolute imbalance must be at most
`1e-6` times the sum of absolute nodal loads, absolute heat flows between
free and prescribed nodes, and absolute convective heat flows. A small algebraic residual alone can hide a lost
temperature drop. For example, two equal layers with conductivities 1 and
1e20 W/(m K) between 0 and 1 °C need an interface temperature indistinguishable
from 1 °C in binary64. The solver rejects the resulting open balance with
status 1. This check cannot detect every local flux error that cancels globally.

## Limits

- Inside one free system, f64 precision is shared: where temperatures differ by
  more than about 16 orders of magnitude, the small ones carry no digits.
- The densities given on one element or face are summed exactly before they are
  converted to watts, so statements that cancel there leave nothing. A face is
  integrated from its nodes in a fixed order, whatever order a `flux` lists them in.
- A source or flux can be rounded away beside much larger heat. Free systems
  with a source or flux are grouped by shared supports, and the net heat of a
  group is summed exactly. A group is refused (status 1):
  - when one statement's nodal share is below about 2e-13 (1000 ulps) of the
    largest nodal load, prescribed-temperature drive or convection drive of the
    group, and either
    the rounding of the shares (4 ulps of their summed magnitudes) or the gap
    between the net heat and the support and convection flows exceeds 1e-6 of
    the net heat. A
    zero net beside such a share is therefore refused unless every share cancels
    exactly on its own element or face;
  - otherwise, when rounding the nodal loads drops more than 1e-6 of a net heat
    that is larger than the rounding of the shares.
- Those tests are estimates, not an error bound. A net heat within the rounding
  of much larger shares, with no tiny share, is not tested, and solver error
  beyond these tests shows only in `imbalance_W`. Check `imbalance_W` when large
  heats nearly cancel. Areas and volumes are rounded, so equal and opposite
  fluxes on two different faces of equal size need not cancel exactly. No
  iterative refinement or extended precision is used to solve the refused cases.
- First-order elements: temperature converges as h^2, flux only as h. There is
  no error estimate.
- Not detected: overlapping elements, hanging nodes (their facets then count as
  boundary), duplicate coincident nodes (they stay disconnected).
- Element conductivities are isotropic and constant per element. Their ratio to
  the largest conductivity used by the mesh must be a normal f64 value, and each
  assembled entry must be representable; an unrepresentable contrast or entry is
  refused (status 2), and an unrepresentable solve result is refused (status 1).
  The global `conductivity` is still required even when every element is overridden.
- By default, thermal uses one thread (`CATORY_THREADS` unset or `1`).
  Set `CATORY_THREADS` to a value from 2 to 4096 to enable parallel PCG.
  `CATORY_PARALLEL_MIN` sets the minimum number of rows in each connected
  component's subsystem for parallel PCG (default 50000). Effective tasks are
  also bounded by the runtime pool width (`BLOOD_THREADS`) and by the number of
  4096-row reduction blocks (a component of 4096 rows or fewer stays on 1 task).
  Results are bit-for-bit identical to the single-threaded results. `--direct`
  stays single-threaded. Both methods reject invalid values of either setting
  before reading the model file, with exit status 2 and empty stdout.
- Set `CATORY_TIMING` to print phase timings in nanoseconds and the maximum
  task count across component solves to stderr (`pcg_ns` and `post_ns` are
  emitted for transient runs only).
- No anisotropy,
  temperature dependent properties, radiation, nodal point sources or
  mesh import.
- No coupling with the mechanical solvers: temperatures do not produce thermal
  strain in `plane` or `solid`.
