# Reinforced: uniaxial reinforced-concrete tie (Blood core + Python pilot)

`reinforced` is an autonomous Blood workspace (local `workspace.blood` lists
only `src`) for the first verifiable reinforced-concrete increment: a
one-dimensional tie with perfect bond, common imposed strain, net concrete and
steel sections, tension-damage concrete and elastoplastic steel with linear
hardening. It adds no external dependency and modifies no shared source,
global manifest, UI, beam study or performance file.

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
make -C reinforced test        # builds build/reinforced, then tests/
make -C reinforced example     # examples/cycle.txt
make -C reinforced example-bar # examples/bar_t3.txt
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
small (25 tests across the tie and embedded bar) and need no heavy calculation.

Limits: no bond slip or shear-lag transfer length, no spatial crack field,
no nonlocal regularization, no compression damage or confinement, no
cyclic steel kinematic hardening or fatigue, no viscosity, dynamics or thermal
coupling, and no experimental validation. The tests cover the uniaxial tie and the steel contribution to one T3.
Validation of a reinforced beam or a complete structure remains open.
