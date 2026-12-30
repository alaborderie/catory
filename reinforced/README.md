# Reinforced: uniaxial reinforced-concrete tie (Blood core + Python pilot)

`reinforced` is an autonomous Blood workspace (local `workspace.blood` lists
only `src`) for reinforced-concrete increments: a one-dimensional tie with
perfect bond, common imposed strain, net concrete and steel sections,
tension-damage concrete and elastoplastic steel with linear hardening; an
embedded steel rebar element and multi-T3 steel assembly; and a coupled 2D
T3 concrete membrane + straight embedded steel bar tie (`elastic_concrete_ep_steel`
or `mazars_tension_concrete_ep_steel`).
It adds no external dependency and modifies no shared source, global manifest,
UI, beam study or performance file.

## Equivalent modules already present

No existing module models a reinforced tie: `damage/` is an elastic bar with
one cohesive interface, `plastic/` is a uniaxial steel point and a bar chain,
and `plane/` is a 2D plane-stress T3 solver whose Mazars trial function is
private to that package. Because Blood refuses workspace members outside the
checkout root and the shared manifests must stay untouched, `reinforced/`
carries a compact local implementation. The concrete damage factor is the
existing Mazars tension branch with the same `K0 AT BT` parameters and
`beta = 1`; the steel return mapping is the same linear isotropic hardening
law as `plastic/`. The independent Python tests recompute both laws from their
equations and execute the exact closed-form uniaxial tension case of
`plane/src/mazars_tests.blood` (`E=1000`, `K0=1e-4`, `AT=0.5`, `BT=2000`,
strain `3e-4` then `1e-4`), checking damage and stress to `1e-12`.

## Build, check, run, test

Needs Blood at `~/.local/bin/blood` (`BLOOD=/path/to/blood` overrides) and
Python 3 standard library only.

```sh
make -C reinforced check
make -C reinforced lint
make -C reinforced unit        # Blood dense and sparse direct unit tests (coupled_tests + coupled_sparse_tests)
make -C reinforced test        # builds build/reinforced, unit, then tests/
make -C reinforced example     # examples/cycle.txt
make -C reinforced example-bar # examples/bar_t3.txt
make -C reinforced example-mesh # examples/bar_mesh.txt
make -C reinforced example-tie2d # examples/tie2d_elastic_local.txt
make -C reinforced example-tie2d-mazars # examples/tie2d_mazars_local.txt
make -C reinforced verify-tie2d # 8 steps x 2 laws x 2 net-volume formulations
./reinforced/build/reinforced MODEL_FILE
```

From Python, `reinforced/pilot.py` formats the model, invokes the binary with
a timeout and strictly parses and cross-checks stdout. The original 1D API is
unchanged:

```python
import sys
sys.path.insert(0, "reinforced")
import pilot

concrete = pilot.Concrete(30e9, 1e-4, 0.8, 12000.0)  # Ec, K0, AT, BT
steel = pilot.Steel(210e9, 500e6, 2e9)               # Es, fy, H
section = pilot.Section(0.01, 0.0005)                # Ac, As
result = pilot.solve(concrete, steel, section,
                     [5e-5, 5e-4, 3e-3, 1e-3, 0.0],
                     binary="reinforced/build/reinforced")
last = result.steps[-1]
print(last.force, last.tangent, last.concrete_damage, last.steel_alpha)
```

The same pilot also drives the embedded steel rebar element in a 2D T3
triangle (see below). All SI units are metres, N, Pa; the 6 DOFs are
`u1x u1y u2x u2y u3x u3y`, nodal forces are in N and the row-major 6x6
tangent is in N/m:

```python
triangle = pilot.Triangle(0, 0, 2, 0, 0, 2)             # m
rebar = pilot.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)         # As m^2, P, Q m
bar = pilot.solve_bar(steel, triangle, rebar,
                      [(-1e-4, -5e-5, 3e-3, 0, -1e-4, 1e-4)],
                      binary="reinforced/build/reinforced")
print(bar.steps[-1].strain, bar.steps[-1].axial_force,
      bar.steps[-1].forces, bar.steps[-1].tangent)
```

Exit status is `0` on success, `2` for rejected input and `1` for a computation
or output failure. On any failure stdout is empty and stderr has one
`reinforced:` diagnostic line.

## Input format

One statement per line, blanks or `#` comments ignored, SI units (m, N, Pa),
numbers finite in the normal f64 range. Statements may appear in any order:

```text
concrete Ec_Pa K0 AT BT
steel Es_Pa fy_Pa H_Pa
section Ac_m2 As_m2
strain eps_total
```

- `concrete`: `Ec > 0`, threshold strain `K0 > 0`, `0 <= AT <= 1`, `BT >= 0`.
- `steel`: `Es > 0`, initial yield `fy > 0`, hardening `H >= 0`.
- `section`: net concrete area `Ac > 0` and steel area `As > 0`.
- `strain`: prescribed common total axial strain at the end of each step;
  at least one is required, repeated or decreasing values are accepted.

The 2D embedded rebar element uses a separate statement family in the same
model file (the two families may not be mixed):

```text
steel Es_Pa fy_Pa H_Pa
triangle x1_m y1_m x2_m y2_m x3_m y3_m
bar As_m2 px_m py_m qx_m qy_m
displacement u1x_m u1y_m u2x_m u2y_m u3x_m u3y_m
```

- `triangle`: non-degenerate T3 triangle, either orientation accepted. Its
  normalized shape `|2A| / Lmax^2` must exceed `1e-10` (same threshold as the
  shared T3 solver); repeated or collinear vertices are rejected.
- `bar`: steel area `As > 0` and both endpoints `P`, `Q` inside the closed
  triangle (barycentric coordinates at least `-1e-12`; boundary points are
  accepted). Zero-length or non-finite bars are rejected. At least one
  `displacement` step is required; each has exactly six components.

Wrong counts, unknown keywords, duplicates, missing statements, mixing the
two model families, non-finite values and underflow to zero are rejected with
status `2`. Bar steps whose strain, stress, force or tangent leaves the finite
`f64` range fail with status `1`.

The coupled T3 concrete + embedded rebar tie has its own statement family
(never mixed with the three older families):

```text
concrete_elastic Ec_Pa nu
# or: concrete_mazars Ec_Pa nu K0 AT BT
steel Es_Pa fy_Pa H_Pa
thickness t_m
net_volume local_net_volume            # or uniform_smeared_net
solver experimental_line_search        # optional explicit opt-in, off by default
# or: solver sparse_elastic_direct     # optional sparse LDL^T direct solver for elastic ties (>256 nodes; see validation/tie2d_sparse/README.md and validation/tie2d_nested/README.md)
nodes N
node 0 x_m y_m
node 1 x_m y_m
...
element 0 n1 n2 n3
element 1 n1 n2 n3
...
bar As_m2 px_m py_m qx_m qy_m
segment n1 n2 n3 x1 y1 x2 y2 x3 y3 px_m py_m qx_m qy_m
...                                    # one line per owned segment, P -> Q
fix node x|y
drive node x|y
load u_bar_m
...                                    # one or more load steps
```

`concrete_elastic` accepts a positive `Ec` and `-1 < nu < 0.5`;
`concrete_mazars` accepts a positive `Ec`, `-1 < nu < 0.5`, threshold
`K0 > 0`, `0 <= AT <= 1` and `BT >= 0`. The geometric and steel reference
tie uses `nu = 0`. Exactly one concrete declaration is required; a duplicate
or a mix of the two families is refused. `thickness` must be positive. Every node index `0..N-1` and element index
`0..E-1` appears exactly once. The concrete T3 mesh is validated for
conformity: repeated node triplets are refused regardless of permutation or
orientation, as are duplicate node coordinates, edges shared by more than two
triangles, nodes on or inside a non-adjacent triangle (hanging node/overlap),
and crossing or touching non-adjacent edges; conforming shared edges and
vertices remain accepted. Segments are validated by the existing
`mesh_model` chain rules and their owner triangle must match one declared
element and its global node coordinates. `local_net_volume` subtracts
`As L_seg` from each owning triangle volume and refuses any non-positive
concrete thickness; `uniform_smeared_net` subtracts
`As * total_bar_length / total_area` uniformly and refuses a non-positive
uniform thickness. Each `fix`/`drive` dof may occur once and cannot be both;
at least one dof must remain free. `load` steps are `u_bar_m` values applied
to all `drive` dofs; they are model/loading input, not oracle values.
The optional `solver experimental_line_search` statement (Python
`CoupledTieModel.experimental_line_search=True`) enables an explicitly
unvalidated local backtracking continuation after a complete 50-iteration
Newton failure; it is off by default and emits a provenance warning header
because it may select another equilibrium branch.

## Model, units and hypotheses

Small-strain uniaxial tie, tension positive; stresses and moduli in Pa,
energies per unit volume in J/m^3, areas in m^2, force in N, tangent in N
(dN/deps), strain and damage dimensionless. Perfect bond imposes the same total
strain `eps` on concrete and steel at every step.

Concrete tension Mazars branch (`beta = 1`, scalar history
`kappa = max(previous kappa, eps, 0)`):

```text
keep(kappa) = 1                                      kappa <= K0
keep(kappa) = (1 - AT) K0/kappa + AT exp(-BT (kappa-K0))   kappa > K0
D = 1 - keep in [0, 1]
sigma_c = (1 - D) Ec eps          for every sign of eps
psi_c = 0.5 sigma_c eps
```

Damage only grows on positive loading beyond the previous maximum; unloading,
reloading below that maximum and compression keep `kappa` and `D` unchanged.
There is **no crack closure**: after tensile damage, compression keeps using
the damaged stiffness `(1-D) Ec` and its secant tangent, never restoring
`Ec`. Virgin compression (`kappa = 0`) has `D = 0` and is elastic. For `AT < 1`
under monotone tensile loading (`kappa = eps -> infinity`), the stress tends
to the residual plateau `(1-AT) Ec K0`; with the example parameters
(`Ec=30 GPa`, `K0=1e-4`, `AT=0.8`) this plateau is `0.6 MPa`. Compression is
not asymptotic: at fixed damage it remains linear, `sigma_c = (1-D) Ec eps`.
The algorithmic tangent is `d sigma_c / d eps` on the active branch:

```text
loading:  d sigma_c/d eps = (1-D) Ec - Ec eps [ (1-AT) K0/kappa^2
                                               + AT BT exp(-BT (kappa-K0)) ]
otherwise: d sigma_c/d eps = (1-D) Ec
```

Steel elastoplastic law (`eps_p` plastic strain, `alpha >= 0` accumulated
plastic strain, `yield = fy + H alpha`):

```text
sigma_tr = Es (eps - eps_p)
f_tr = |sigma_tr| - (fy + H alpha)
elastic if f_tr <= roundoff band, else dgamma = f_tr/(Es+H),
eps_p += sign(sigma_tr) dgamma, alpha += dgamma,
sigma_s = sign(sigma_tr)(fy + H alpha), tangent = Es H/(Es+H)
```

Energies and steel dissipation follow the existing uniaxial law:
`psi_s = sigma_s^2/(2 Es) + 0.5 H alpha^2`, cumulative dissipation
`fy alpha`, step dissipation `fy dgamma`. The elastic roundoff band of
`plastic/` (`4 * 2^-52` times the stress scale) prevents spurious plasticity
on exact yield plateaus. After long repeated cycles, accumulated rounding can
still put a repeated plateau a few ulps outside the yield band with a plastic
multiplier below half an ulp of `alpha`. Such a step is accepted as a rounding
plateau (state unchanged, stress projected on the current yield surface,
elastic tangent) only when `0 < multiplier <= 4 * 2^-52 * max(alpha,
|eps_p|, yield/E)`. This guard addresses only the demonstrated rounding case
where `alpha` cannot advance; a positive multiplier outside the bound with
`alpha` unchanged is rejected as an arithmetic inconsistency rather than
accepted. This guard applies to the local steel implementation.

The tie sums the net-section contributions at fixed common strain:

```text
N_c = Ac sigma_c,   N_s = As sigma_s,   N = N_c + N_s
K_t = dN/deps = Ac d sigma_c/d eps + As Es   (or Es H/(Es+H) if steel plastic)
```

Every step is built as an immutable trial (`tie_trial`, concrete and steel
trials) and checked by `tie_validate` (finite range, irreversible history,
branch laws, stress, energies, yield/flow, common strain, force and tangent
sums) before acceptance. `tie_validate` recalls the trial: it re-runs
`concrete_validate` and `steel_validate` on the stored previous state and
strain and recomputes all derived sums, rather than trusting candidate fields;
it is a re-evaluation check, not an independent constitutive oracle (the
independent Python references provide that). The next step starts only from a
validated state.

The local steel implementation in `src/steel.blood` is a deliberate copy of
the `plastic/` law to keep `reinforced/` an isolated workspace without
editing shared manifests. A parent workspace including both packages would be
possible if the global manifest were allowed to change; it is not, so the copy
is kept and its shared-module parity/limit remains a documented review point.

## Embedded steel rebar element in a T3 triangle

`src/bar.blood` adds a rectilinear steel reinforcement bar bonded inside one
2D T3 triangle. It is a steel-only contribution to assemble with a concrete
model; it is not a reinforced-concrete solver.

Small-strain perfect bond: the displacement at any point `X` is the linear
barycentric interpolation `u(X) = sum_i lambda_i(X) u_i` of the triangle
nodes. For bar endpoints `P`, `Q`, `e = (Q - P)/L`, `L = |Q - P| > 0`:

```text
eps = ((u(Q) - u(P)) . e) / L = b . u
b_i = (lambda_i(Q) - lambda_i(P)) e / L      (strain derivative, 1/m)
N   = As sigma_s(eps)                        (axial force, N)
f_i = N L b_i                                (six internal nodal forces, N)
K   = As (d sigma_s / d eps) L b b^T         (symmetric 6x6 tangent, N/m)
U   = As L psi_s                             (bar stored energy, J)
```

`L` multiplies both the nodal forces and the tangent because virtual work is
`N delta(L eps) = f . delta u`: `f_i = N L b_i = N Delta_lambda_i e`, not
`N b_i`. With the review edge-bar case (`As=5e-4`, triangle `(0,0),(2,0),(0,2)`,
bar `(0,0)-(2,0)`, `u2x=2e-3`), `N=105000 N`, `f2x=105000 N` and
`K22=5.25e7 N/m`. The barycentric increments `Delta_lambda_i` are computed
directly from `Q - P` rather than by subtracting two nearly equal endpoint
lambdas, so very short bars retain shape-vector accuracy and rigid rotations
remain objective. `b` sums to zero so rigid translations and infinitesimal
rotations give zero strain; the nodal force system is self-equilibrated (zero
resultant force and moment). The tangent is symmetric and annihilates rigid
modes.

`sigma_s`, `d sigma_s/d eps` and the plastic state are exactly the existing
`steel.blood` elastoplastic law with linear isotropic hardening; each step is
built as a `SteelTrial` and rechecked by `steel_validate`, then
`rebar_validate` recomputes the bonded strain, forces and tangent with
entry-specific physical scales (`L b_i`, `L b_r b_c`) and checks the accepted
state before the next step. The Python pilot also strictly checks the steel,
triangle and bar headers and independently replays the steel return mapping
and history (`sigma = Es (eps - eps_p)`, yield, regime, tangent, plastic
strain, alpha, dissipation and energy) before accepting each step. Loading,
plastic unloading and reloading keep the same accumulated plastic state as
the 1D tie.

Section and non-double-counting hypotheses: `As` is the axial steel area of
one straight bar along `PQ`, with steel volume `As L` inside the T3 of
thickness `t` and volume `A_tri t` (area is printed in the header). The bar
has no transverse, bending, dowel or shear stiffness and no bond-slip degree
of freedom. The concrete T3 is not modelled here. When assembling with a
concrete T3 stiffness, count the steel volume `As L` exactly once: use the
net concrete volume `A_tri t - As L` (equivalently subtract the smeared steel
area fraction `As L / (A_tri t)` from the concrete stiffness or integrate
concrete over `A_tri - As L / t`), and never add `As L` or `As Es` a second
time to the concrete matrix or material area. The bar contributes only its
steel stiffness `K` and axial force `N`; the 6x6 matrix is the consistent
nodal tangent, not a stress stiffness on concrete DOFs. The bar endpoints are
given in the reference (undeformed) triangle. Small deformations are assumed.
If a segment lies on a shared edge, assign it to exactly one adjacent T3
so its force, tangent and volume enter the assembly only once.

Limits: one bar per model, one containing triangle, no bond slip or transfer
length, no confinement or concrete damage in this element, no cyclic
kinematic hardening or fatigue, no dynamics/thermal coupling, and no
structural validation: the tests verify element kinematics, patches,
equilibrium, energy and constitutive consistency, not a reinforced tie,
beam, crack field, anchorage or experimental response. For the 2D mode the
executable writes five `#` headers (identity, steel, triangle, bar geometry
with `length_m`, `area_m2` and the six shape-vector entries `b`, then
columns) and one 60-token line per step: step index, six displacements, axial
strain, steel stress, yield stress, plastic strain, accumulated plastic
strain, steel tangent, dissipation density, stored energy density, regime,
axial force, six nodal force components, and 36 row-major tangent entries
`tangent00`..`tangent55`. Units: lengths m, areas m^2, displacements m,
strain dimensionless, b 1/m, stresses and moduli Pa, forces N, tangent N/m,
stored energy density J/m^3 and total bar energy `As L psi_s` J.
`examples/bar_t3.txt` is a four-step elastic/plastic/unload/reload example.

## Multi-triangle mesh rebar assembly

`solve_bar_mesh` extends the same steel-only rebar contribution to a
rectilinear bar crossing several conforming 2D T3 triangles. The Python pilot
owns mesh/geometry validation and partitioning; the mechanical calculation in
Blood reuses the published single-triangle `rebar_geometry` / `rebar_trial` /
`rebar_validate` element for every segment. It does not add concrete terms or
couple to a concrete mesh.

```python
nodes = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
triangles = [(0, 1, 2), (0, 2, 3)]          # 0-based node indices, any orientation
rebar = pilot.Rebar(0.0005, 0.1, 0.2, 1.8, 0.8)
# Global nodal displacement u = [u0x, u0y, u1x, u1y, ...] per step:
steps = [(0, 0, 1e-3, 0, 1e-3, 0, 0, 0)]
result = pilot.solve_bar_mesh(steel, nodes, triangles, rebar, steps,
                              binary="reinforced/build/reinforced")
step = result.steps[0]
print(result.segments)       # owner triangle, nodes, endpoints, length per segment
print(step.forces)           # sparse COO: ((row, value), ...)
print(step.tangent)          # sparse COO: ((row, col, value), ...)
print(step.segments[0])      # steel history, strain, energy for segment 0
```

The coupled concrete T3 + rebar tie uses the same pilot conventions:

```python
nodes = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
triangles = [(0, 1, 2), (0, 2, 3)]
rebar = pilot.Rebar(3e-4, 0.0, 0.5, 1.0, 0.5)
model = pilot.CoupledTieModel(
    pilot.ElasticConcrete(30e9, 0.0),          # plane-stress Ec, nu
    pilot.Steel(210e9, 500e6, 2e9),
    0.1, "local_net_volume",                   # or "uniform_smeared_net"
    nodes, triangles, rebar,
    fixed=((0, 0), (0, 1), (3, 0)),            # (node, axis 0=x/1=y), u = 0
    driven=((2, 0),),                          # u = current load step
)
result = pilot.solve_coupled_tie(model, [0.0, 1e-4, 2e-4],
                                 binary="reinforced/build/reinforced")
print(result.steps[-1].tangent_condensed, result.steps[-1].residual_max)
```

`partition_bar(nodes, triangles, rebar)` exposes the geometric partition for
inspection and tests. For conforming T3 meshes it:

- refuses duplicate node coordinates, degenerate or repeated triangles, edges
  shared by more than two triangles, a node lying on or inside a triangle it is
  not connected to (hanging node/overlap), and crossing triangle edges;
- parameterizes the bar `P + t (Q - P)` and breaks it at every zero of a
  triangle barycentric coordinate on `(0, 1)`;
- requires every positive sub-interval to be covered; an uncovered interval is
  a gap and is refused;
- requires any sub-interval strictly inside a triangle to have that triangle
  as its unique owner; two strict owners are an ambiguous overlap and are
  refused;
- assigns a sub-interval lying on a shared edge or passing through a shared
  vertex to the adjacent triangle with the smallest element index, so the
  segment has exactly one owner and its length is never counted twice;
- merges adjacent sub-intervals with the same owner and emits segments ordered
  from `P` to `Q`; their lengths sum to `|Q - P|` once.

Blood revalidates the ordered segment chain (`mesh_model`): global node
indices, distinct triangle nodes, non-degenerate segment geometry, endpoints
on the bar line and in `P..Q` order, contiguous endpoint matching, positive
lengths and a total length equal to `|Q - P|`. A missing, reversed, overlapping
or overlong segment is rejected with status `2`.

The mesh model input format (separate from the uniaxial tie and single-triangle
rebar families, which are unchanged) is:

```text
steel Es_Pa fy_Pa H_Pa
nodes N
bar As_m2 px_m py_m qx_m qy_m
segment n1 n2 n3 x1_m y1_m x2_m y2_m x3_m y3_m px_m py_m qx_m qy_m
...                         # one line per owned segment, ordered P -> Q
displacement u0x_m u0y_m ... u_{N-1}x_m u_{N-1}y_m
...                         # one line per step, 2*N components
```

`n1 n2 n3` are 0-based global node indices matching the triangle coordinates
`(x1,y1) (x2,y2) (x3,y3)` in that order. Every displacement step has exactly
`2*N` finite components. Global DOF `2*n` is `u_nx`, `2*n+1` is `u_ny`; limited
to `1..1_000_000` DOFs.

Each segment keeps its own steel elastoplastic state and history across steps
(`steel.blood` law via `bar.blood`). Its bonded strain is
`eps_s = b_s . u_local` from the owning triangle's three nodes, with the same
`b_s`, `L_s`, `As`, force `N_s L_s b_s` and tangent `As dsigma/deps L_s b_s b_s^T`
as the published element. The global sparse force and tangent sum all segment
contributions into global rows/columns, omit exact zeros, and are emitted
sorted (force by row; tangent row-major). They are composable COO entries:
sum the same `(row)` or `(row, col)` keys from other elements to assemble a
global system. Segment lengths, stored energies `As L_s psi_s` and step
dissipations `As L_s dgamma_s fy` are additive.

Mesh output has these headers followed by per-step data:

```text
# reinforced embedded rebar mesh: ...
# steel Es_Pa E fy_Pa fy H_Pa H
# bar As_m2 As length_m Ltotal segment_count S
# nodes N
# segment i n1 n2 n3 x1 y1 x2 y2 x3 y3 px py qx qy length_m b0 .. b5
...                         # S segment headers
# segment_columns seg step length_m strain steel_stress_Pa steel_yield_Pa steel_plastic_strain steel_alpha steel_tangent_Pa steel_dissipation_J_m3 steel_dissipation_step_J_m3 steel_energy_J_m3 steel_regime axial_force_N segment_energy_J
# global_columns global step length_m energy_J dissipation_step_J force_nnz tangent_nnz
# per step, grouped together:
segment seg step length strain stress yield eps_p alpha tangent diss ddiss energy_density regime axial seg_energy
...                         # S lines, seg 0..S-1
global step length energy dissipation_step nnz_force nnz_tangent
force step row value         # nnz_force lines, sorted rows
tangent step row col value   # nnz_tangent lines, sorted row-major
```

`examples/bar_mesh.txt` is a two-triangle elastic/plastic/unload example. The
pilot strictly parses and independently replays the steel law, geometry,
strains, nodal forces, tangent entries, additive segment sums, sparse COO
ordering and per-step totals; tampering with any of these raises `PilotError`.

Limits of the mesh assembly: conforming straight-sided T3 geometry only, one
straight bar per model, small deformations and perfect bond, no concrete
coupling and no structural validation. The steel-only fields still carry no
transverse/bending/dowel stiffness and no bond-slip DOF. Overlapping meshes are
rejected rather than resolved; boundary segments on a shared edge use the
smallest element index as a deterministic ownership convention. The Blood
internal assembler uses a sparse key map but the global displacement input and
output include every step component. The limit is 500,000 nodes, with no
separate cap on the number of steps. Mesh validation is quadratic and runs
outside the subprocess timeout. Use moderate meshes in local coordinates.
Very small or far-translated meshes can fail geometric tolerance checks.
Near a vertex or edge, relative offsets around 1e-13 to 2e-12 can also
trigger a spurious gap rejection even on a conforming mesh.
The Python pilot checks mesh conformity. Direct Blood input assumes that
each repeated global node index refers to the same coordinates across segments.

## Coupled T3 concrete + embedded rebar tie

`solve_coupled_tie` drives the new `coupled` model family. The core is Blood
(`src/coupled.blood`, `src/input.blood`, `src/main.blood`): a small-strain
plane-stress concrete T3 membrane (elastic or Mazars tension damage) with
per-element net thickness plus one straight embedded steel bar partitioned
across the conforming T3 mesh. The steel/bar constitutive work is not
duplicated: each segment is evaluated and validated through the existing
`rebar_trial`/`rebar_validate` and `steel.blood` routines. The concrete
elastic matrix is `D = E/(1-nu^2) [[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]]`; on
the reference patch (`nu = 0`) it reduces to `diag(E, E, E/2)`.

For `concrete_mazars`, `concrete.blood` provides immutable plane trials and
validated steps. The equivalent strain is the Euclidean norm of the positive
parts of the three plane-stress principal strains (including
`ezz = -nu/(1-nu)(exx+eyy)`), the retained stiffness is the same Mazars
tension branch `(1-AT)K0/kappa + AT exp(-BT(kappa-K0))`, and the history is
irreversible. The 2D loading boundary convention is identical in Blood,
pilot, adapter and tests: damage grows only when
`eps_eq > previous kappa + 1e-12 * max(previous kappa, K0)`; otherwise
`kappa` is held and a hold or reload at the same maximum stays on the fixed
damaged secant. Stress is `(1-D) D eps`; a state with no positive principal
strain keeps the damaged secant stiffness (no crack closure). The active loading
tangent is the exact derivative of this stress, written in a split
linear/exponential form that avoids catastrophic cancellation of the
near-cancelling uniaxial softening tangent; unloading uses `(1-D) D`. The
scalar `tangent_Pa` column is the `d sigma_xx / d eps_xx` component and
`secant_Pa` is `(1-D) Ec`. The damage dissipation density increment
`integral 0.5 Ec kappa^2 D'(kappa) dkappa` is cut at `K0`, integrates the
linear branch directly, uses 5-point Gauss-Legendre when `BT*(new-low) <= 1`
(including tiny BT or tiny positive increments) and the closed-form
exponential antiderivative otherwise, so tiny increments stay positive and
small-BT values are not lost to cancellation.

For the reference 4x3 mesh (20 nodes, 24 T3, 8 steel segments, 31 free DOFs),
every load step is solved in Blood by:

1. a general tangent predictor from the previous accepted displacement and
   state: solve `K_ff du_f = -K_fp du_p` for the prescribed increment `du_p`;
   after concrete damage the re-trial at the committed `kappa` and same strain
   is a hold, so the concrete predictor operator is the damaged secant, not
   the active-damage tangent. Newton then uses the full consistent tangent;
2. a pivoted dense Gaussian Newton solve (row-normalized partial pivoting) on
   the real free residual `r_free = f_int_free`, with the consistent tangent
   and no affine field imposed anywhere; negative pivots are accepted, so the
   indefinite tangent on the Mazars step-2 saddle is solved directly;
3. convergence when `max |r_free| <= 1e-12 * max(prescribed force, 1 N)` and
   the last correction is `<= 1e-14 * max(|u_bar|, 1 m)`, followed by two
   polish Newton iterations;
4. immutable trial states during Newton iterations: no steel or concrete
   history is mutated by a trial; after convergence every concrete element is
   re-trialed and passed through `concrete_plane_validate`, every steel segment
   through `rebar_validate`, and both histories are committed only once all
   elements and segments accept. A failed step exits with status `1` and empty
   stdout, so no partial/fictitious accumulation is emitted.

The global consistent tangent is assembled over all `2N` DOFs and condensed on
the imposed `drive` mode by solving the free block with both the right and
left couplings:
`K_cond = t^T K_pp t - (t^T K_pf) K_ff^{-1} (K_fp t)`; the two couplings are
kept distinct because the Mazars damage tangent is not symmetric in general
(they coincide on symmetric elastic and uniaxial cases). The reported real residual is
the maximum absolute total internal force on free DOFs (total and x/y
components), and the nodal lines report displacements, concrete and steel
internal forces and their total at every node. Stored energies and steel
dissipation are sums of accepted element/segment densities times their net
volumes (steel `As L` once, concrete `area * thickness` once). For Mazars the
concrete damage dissipation is the exact threshold-cut integral of the kappa
history, added to the steel dissipation. The output also contains all 24
concrete element states (strain, stress, damage/kappa, tangent, secant,
energy) and all 8 steel segment states/histories. The affine field is never
prescribed by production code; it is checked only by the tests/comparator as
verification of the homogeneous branch.

The adapter `reinforced/tie2d_adapter.py` converts a coupled result into the
comparator payload without reading `reference.json`. Before emitting scalar
concrete/steel states it refuses any non-uniform mechanical state across the 24
T3 elements or 8 segments (element thickness is allowed to differ in
`local_net_volume`; a heterogeneous field is never averaged silently). It
recomputes reactions, real residual and nodal forces from the nodal output,
and computes external work independently by directly integrating `sigma d eps`
along the path, with signed threshold cuts at the concrete damage boundary
(`K0`/history) and at the steel yield thresholds; it does not synthesize work
from `Delta U + Phi`. It independently recomputes concrete dissipation,
checks it against Blood with an absolute tolerance tied to the cumulative
value, and checks `W = U + Phi` at every step, so a falsified dissipation is
rejected. For Mazars the adapter accepts only the validated `nu = 0`
uniaxial affine path (`eyy = gxy = 0`); a non-uniaxial or heterogeneous field
is refused rather than silently averaged. The canonical proof command is:

```sh
python3 -I reinforced/validation/tie2d_coupled/check.py
# PASS law=elastic_concrete_ep_steel formulation=local_net_volume steps=8 ...
# PASS law=elastic_concrete_ep_steel formulation=uniform_smeared_net steps=8 ...
# PASS law=mazars_tension_concrete_ep_steel formulation=local_net_volume steps=8 ...
# PASS law=mazars_tension_concrete_ep_steel formulation=uniform_smeared_net steps=8 ...
```

The comparator is called with `reference=load_reference()` and
`require_right_nodal_reactions_all_steps=True`, without widening tolerances.
`tests/test_tie2d_coupled.py` additionally verifies both formulations over all
eight steps against the canonical reference for elastic and Mazars concrete,
the two distinct right-edge nodal reaction splits, the Mazars step-2 saddle
keeping the homogeneous branch at 44 250 N with its negative tangent,
threshold-cut work integration, parser tamper rejection, input refusals,
direct Blood and pilot rejection of repeated triplets, duplicate coordinates,
hanging/overlapping triangles and acceptance of conforming shared edges,
step-subdivision invariance of accepted plastic states, the examples, and
non-affine elastic/plastic and Mazars/plastic paths against independent Python
dense Newton solvers, plus central finite-difference checks of the condensed
tangent on loading/damage and unloading branches. Mazars regressions cover the
review hold case, canonical hold/reload cycles on both formulations, tiny
positive history increments, small-BT dissipation against composite Gauss
quadrature for `BT = 1e4..1e-8`, direct work integration, detection of a
falsified dissipation field by both adapter and strict parser, the `reg.txt`
and `BRANCH` review regressions against their reference iterations and
reactions, default persistent-cycle diagnostics on `a1/a2/a3` (reload,
`+-1e-8`, subdivided), the `0 -> a1/2` K0-crossing period-2 cycle, explicit
experimental opt-in provenance/success/singular refusal and post-option
failure note, non-affine holds, reversible `0.85a` reload
fields/reaction/energies, reverse plasticity history modification and `+-2%`
neighbours against independent Newton. Two Blood tests in
`src/coupled_tests.blood` exercise the synthetic cycle detector (constant
signature without false cycle, persistent period 2, past period 2) and the
`active_damage` threshold exposed by `concrete_plane_trial`.

Limits: the coupled Mazars branch implements the plane-stress tension damage
branch with `K0 AT BT` and no compression damage (`AC/BC`), no crack closure,
viscosity or nonlocal regularization. The general plane-stress implementation
accepts `-1 < nu < 0.5` and non-affine tests cover `nu = -0.3..0.4`; the
canonical analytical proof, the comparator and the Mazars adapter work
integral remain scoped to `nu = 0`, the affine 4x3 patch and the two prescribed
histories. Two initial-compression non-affine probes at `nu = 0.4` are refused
as singular. The adapter's direct `sigma d eps` work integral covers only the
validated nu=0 uniaxial affine path; other 2D paths are solved in Blood and
checked by independent non-affine tests but are not claimed as structural
work-balance validation. `concrete_plane_validate` re-runs
`concrete_plane_trial` as an acceptance re-evaluation (like the earlier
`concrete_validate`/`tie_validate`), not an independent oracle; the
independent laws live in `pilot.py`, `tie2d_adapter.py`, `validation/` and
tests. The predictor uses the committed `kappa` and is therefore secant for
already damaged concrete until Newton applies the consistent tangent.
Newton reports non-convergence explicitly. In the targeted review sample of
200 random draws per family, canonical local and smeared ties pass all 200
holds, triple holds and reloads; non-affine passes 151/151 holds and triple
holds, 71/151 reloads converge, 49/200 base paths are refused and 80/151
reload paths fail Newton (some base refusals are singular tangents). The default
Newton solver retains its 50-correction budget and tolerances. The successful
regression examples and 32 additional trajectories produced byte-identical
output to the reference binary.

The solver records the active concrete damage and steel plasticity flags,
residuals and correction norms. The concrete flag follows the tangent used
by `concrete_plane_trial`, including the transition across K0. After the
iteration limit, the detector checks periods 2 through 4. It requires
distinct active sets and three repetitions with matching residual and
correction norms within a relative tolerance of `1e-6`. A cycle at the end
of the trace is labelled persistent. An earlier cycle is labelled past.
A constant active set alone does not qualify.

In the sample above, the detector classified all 80 failed reloads as
persistent cycles (78 of period 2, one of period 3 and one of period 4).
Of the 49 failed initial paths, 39 showed persistent period-2 cycles, five
had singular tangents and five reached the iteration limit without a
confirmed cycle. **An unclassified failure does not rule out a cycle.**
Independent traces of two of those five cases showed a period-5 cycle
outside the search range and a period-2 alternation whose residuals had
not stabilized within the detector tolerance.

These refusals do not establish absence of an equilibrium: sparse,
non-exhaustive numerical probes with the `a/2` history found other equilibria
for `a1` (reaction near 47 099 N) and `a2` (near 32 316 N); an `a3` probe was
not recovered. Such probes neither prove uniqueness nor select a preferred
branch. After reverse steel plasticity at `a/2`, the earlier peak state is not
an equilibrium (residuals 29.8, 51.0 and 119 N on `a1..a3`); all 80 refused
reloads have incompatible histories (18.5-132 N) while the 49 compatible
reloads converge. Reversible unloads to `0.85a` reload with the earlier
equilibrium fields, reaction and energies and zero step dissipation.

The optional `solver experimental_line_search` opt-in (also Python
`CoupledTieModel.experimental_line_search=True`) is never automatic. Only
after a complete 50-iteration Newton failure (not an early singular failure)
it runs at most 50 local residual-backtracking corrections (`1..1/64`), then
requires the true residual, undamped Newton step and two polish/acceptance
checks with unchanged laws and tolerances. It emits a provenance warning
header because it may converge to another equilibrium branch; a failed
continuation is named in the final error. In the review probe of 538 default
refusals, the explicit option produced 6 successes (4 on another branch than
64 substeps, 1 identical, 1 refused by 64 substeps) with relative residual
below 7.9e-13 and undamped step below 8e-20; the 80 failed reloads above stay
refused even with the option, and no branch recovery is claimed.

In a separate sample, all 52 failed base paths converged with 200 steps.
Subdivision can select a different equilibrium branch. In one non-affine
case, splitting the initial loading into 16 increments changed the
peak-displacement reaction from 72,956 N to 26,955 N. Convergence alone does
not show that the original branch was recovered. All 71 failed reloads in an
earlier sample still failed with 60 substeps; they were not replayed here and
the earlier peak state is not asserted to be an equilibrium. These refusals
do not establish physical failure, mesh-independent localization or
uniqueness when close branches exist near a fold. The coupled dense direct solver
is capped at 256 nodes. Before pairwise conformity checks it rejects more than
twice as many triangles as nodes, a loose upper bound for a planar mesh.
Geometric tolerances can reject conforming meshes only a few micrometres
across or translated by about 100 km. Use local coordinates. There is one
straight bar with perfect bond, no bond slip, shear-lag, bending/dowel
stiffness, spatial crack field, dynamics or experimental validation.

## Output format

Success writes five `#` header lines and one 20-token record per step:

```text
step STEP strain concrete_damage concrete_stress_Pa concrete_tangent_Pa
     concrete_regime concrete_energy_J_m3 steel_stress_Pa steel_yield_Pa
     steel_plastic_strain steel_alpha steel_tangent_Pa steel_dissipation_J_m3
     steel_energy_J_m3 steel_regime concrete_force_N steel_force_N force_N
     tangent_N
```

`concrete_regime` is `elastic` (loading below K0), `damage` (positive loading
with damage growth) or `secant` (fixed history: unloading, reloading below
maximum, compression or zero strain). `steel_regime` is `elastic` or `plastic`.

## Tests and limits

`tests/test_reinforced.py` keeps the complete 1D suite and adds independent
2D bar checks: translation and infinitesimal-rotation objectivity (including
tiny and far-offset bars), aligned tension equivalence with the 1D steel,
oblique bias and shear projection, length factor `L` with independent
`f2x=105000 N`, `K22=5.25e7 N/m`, two-segment additivity, total energy
`As L psi` finite difference, force/moment equilibrium and virtual work,
elastic and plastic consistent tangents against central finite differences,
unloading with preserved plastic state, boundary endpoints,
geometry/outside/non-finite rejections and pilot tampering (propagated
stress, regime, headers and doubled tangent on a 100 km triangle).

It also checks initial stiffness, additive force and
tangent equilibrium, closed-form Mazars damage (including the exact `plane/`
closed case `E=1000 AT=0.5 BT=2000`), irreversible unloading and reloading
below maximum, virgin compression and compression after cracking without
crack closure, steel hardening, plastic unloading and elastic reloading,
reverse plasticisation of steel, the repeated `[0.0111,-0.026]` cycle
rounding plateau and preserved real failures, active-branch tangents across
concrete and steel thresholds, central finite-difference tangents away from
thresholds, one-step jumps across both thresholds, near-complete damage pilot
stress rounding, coherent stress/energy/force mutations at low strain,
near-complete damage and zero strain, non-physical
parameter/malformed input rejection with empty stdout, missing files and
Python validation. The Python driver enforces a 30 s timeout; all cases are
small (58 tests across the tie, embedded bar, mesh assembly and coupled T3 tie)
and need no heavy calculation.

The steel patch test applies the two eight-step displacement histories from
the [analytical tie reference](validation/tie2d_reference/README.md) to the
24-triangle mesh. It checks all eight steel segments, every nodal force,
the projected tangent, stored energy and dissipation. The affine field is
prescribed here, so this test does not establish coupled equilibrium.

The coupled T3 tests cover both net-volume formulations, the canonical
eight-step comparator history with mandatory right-edge nodal reactions on all
steps, independent work integration at the yield threshold, element/segment
uniformity rejection, real residual and condensed tangent checks, input
tamper/refusal cases, a non-affine elastic/plastic path against an independent
Newton solver and a finite-difference tangent check; see
`validation/tie2d_coupled/README.md` for the standalone reproducible proof.

Limits: no bond slip or shear-lag transfer length, no spatial crack field,
no nonlocal regularization, no compression damage or confinement, no
cyclic steel kinematic hardening or fatigue, no viscosity, dynamics or thermal
coupling, and no experimental validation. The tests cover the uniaxial tie, the steel contribution to one T3, the steel-only assembly of one rebar across conforming T3 triangles and the coupled elastic-or-Mazars-concrete + elastoplastic-steel T3 tie. The coupled Mazars branch is limited to local plane-stress tension damage; validation of a reinforced beam, residual non-affine Newton refusals, localization/mesh convergence or a complete structure remains open.
