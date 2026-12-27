# Plastic chain: 1D nonlinear bar finite element solver

`plastic chain` solves a one-dimensional small-strain bar made of elements in
series. Elements may have different lengths `L_e`, areas `A_e` and materials
`(E_e, yield_e, H_e)`. The left end is fixed, the right end displacement `D`
is prescribed by a history, and all internal nodal displacements are free and
solved by a global tridiagonal Newton method. The constitutive update is the
existing Blood package operator in `src/constitutive.blood`: this solver calls
`trial_total` during Newton iterations and `validate` only after global convergence.
It does not copy or alter the constitutive law.

## Build, run, test

```sh
make plastic              # build/plastic, entry point for both modes
make check                # Blood check and lint
./build/plastic examples/cycle.txt # unchanged uniaxial point mode
./build/plastic chain examples/chain_cycle.txt
make test-chain           # build, then tests/test_chain.py
make test                 # build, then all tests in tests/
make example-chain        # run examples/chain_cycle.txt
```

Interface: `./build/plastic chain MODEL_FILE`. The point mode
`./build/plastic MODEL_FILE` is unchanged. Exit status is `0` on success, `2`
on rejected input (usage, unreadable or non-UTF-8 file, malformed text, invalid
material, element or displacement), and `1` on a computation or output failure.
No stdout byte is written when any step fails; diagnostics go to stderr with
the `plastic-chain:` prefix.

## Model and sign conventions

Elements are listed from left to right, `e = 0 .. n-1`, and connect nodes
`e` and `e+1`. Node `0` is fixed at `u_0 = 0`, node `n` has `u_n = D`, and
internal nodes are unknown. With `eps_e = (u_{e+1} - u_e) / L_e`, axial stress
`sigma_e` and consistent tangent `E_t,e` come from the `plastic` operator
uniaxial return mapping with linear isotropic hardening. The axial force is
`N_e = A_e sigma_e`, positive in tension. The internal nodal residual is

```text
R_i = N_{i-1} - N_i   for free node i = 1 .. n-1
R_0 = -N_0            left reaction (opposite to applied force)
R_n = N_{n-1}         right force, positive in tension
```

Free-node equilibrium is `R_i = 0`. The reported `force_N` is `N_{n-1}`, the
force applied by the prescribed-displacement actuator, positive in tension.
The reported `reaction_left_N` is `-N_0`, opposite to `force_N`. With no
external nodal force on free nodes, `reaction_left_N + force_N = 0`.

The global tangent for free nodes is the symmetric tridiagonal matrix with
element stiffness `k_e = A_e E_t,e / L_e`, diagonal `k_{i-1} + k_i` at free
node `i`, and off-diagonal `-k_i` between free nodes `i` and `i+1`. It is
solved by a Thomas tridiagonal solve; a zero or non-finite pivot is rejected.
The line search backtracks along the Newton direction until the maximum free
residual decreases, and is capped. Newton stops at 60 iterations, the line
search at 40 halvings. Convergence requires the maximum free residual below
`1e-13` times the larger of the current force scale and the previous accepted
force magnitude; equilibrium is rechecked at `1e-9` after validation.

When a Newton correction changes the constitutive branch of an element,
the next convergence check uses the nodal roundoff bound alone. A residual
small relative to the force at yield can still be large relative to the
new plastic increment. This check gives Newton a chance to use the new
tangent before accepting the step.

A repeated target also accepts the residual of the previous converged step.
This preserves equilibrium when the force scale collapses after unloading.
After a Newton correction, each free node also admits the larger of the two
adjacent element roundoff estimates, each equal to
`8 ε E A max(|u_left|, |u_right|) / L` with binary64 machine epsilon ε.
This accounts for cancellation in the displacement difference during a
small reload. The same local allowance applies to the final check.

At a yield boundary, a plastic trial whose total strain differs from the
previous current-yield boundary by at most
`16 ε min(max_i |u_i| / L_e, n Y_current / E_e)` is re-evaluated at
that boundary. The first estimate allows for loss of precision in nodal
differences. The second caps the allowance at the scale of roundoff
accumulated over n elements at the elastic yield strain. This cap prevents
a long neighbouring section from masking plastic flow in a short section.
This is a numerical convention. Overshoots inside this band cannot be
distinguished reliably from rounding in the tested histories.

Newton starts from the last accepted state. For perfectly plastic sections
the predictor places the displacement increment on the section with lowest
force capacity (area times initial yield stress). If several such sections
share that minimum, the solver rejects plastic flow there because the
distribution of extension is indeterminate. Elastic steps remain admissible.
Cumulative nodal positions must be finite and strictly increasing.
Material trial
states from intermediate Newton iterations are discarded. Only after Newton
converges are the final candidates passed to `validate` and committed to the
history. A failed step leaves the previous history untouched and produces no
output.

## Input format

One statement per line; fields are separated by spaces or tabs; `#` starts a
comment; blank lines and CRLF are accepted; SI units. Numbers are finite f64
values in the normal range: `nan`, `inf`, overflow and non-zero text that
underflows to zero are rejected. Statements may appear in any order; elements
are ordered by their `element` lines.

```text
material NAME E_Pa yield_Pa hardening_Pa
element L_m A_m2 NAME
displacement D_m
```

- `material`: unique `NAME`, `E > 0`, `yield > 0`, `H >= 0`; validated through
  `Material.new`. At least one material is required.
- `element`: `L > 0`, `A > 0`, and a defined material `NAME`. `NAME` may be
  declared after the element line. At least one element and at most 100000
  are accepted.
- `displacement`: total prescribed right-end displacement at the end of a
  step. At least one step is required; repeated values give zero increment.
  The initial state is `D = 0` with zero stress and zero plastic state.

Example (`examples/chain_cycle.txt`):

```text
material left 200e9 200e6 20e9
material right 200e9 400e6 20e9
element 1.0 1e-4 left
element 1.0 1e-4 right
displacement 0.0
displacement 0.002
displacement 0.0044
displacement 0.002
displacement -0.0004
displacement -0.0028
displacement 0.0
```

## Output format

Stdout has `#` header lines then records for each step. All records are
whitespace-separated; node and element indices are 0-based, step indices are
1-based.

Step summary record (12 tokens):

```text
step STEP_IDX D_m ITERATIONS RESIDUAL_N FORCE_N REACTION_LEFT_N TANGENT_N_M STORED_ENERGY_J STEP_DISSIPATION_J CUMULATIVE_DISSIPATION_J TRAPEZOID_WORK_J
```

Node record per step, for all `n+1` nodes (5 tokens):

```text
node STEP_IDX NODE_IDX X_M U_M
```

Element record per step, for all `n` elements (14 tokens):

```text
element STEP_IDX ELEM_IDX STRAIN STRESS_PA EPS_P ALPHA YIELD_PA TANGENT_PA STORED_ENERGY_J STEP_DISSIPATION_J CUMULATIVE_DISSIPATION_J FORCE_N REGIME
```

`REGIME` is `elastic` or `plastic`. Element stored energy, step dissipation
and cumulative dissipation are densities from the constitutive `Step`/`State`
multiplied by the element volume `L_e A_e`; totals on the step line are sums
over elements. `TANGENT_N_M` is the equivalent series stiffness
`1 / sum(1/k_e)`, or `0` when any element tangent is zero. `TRAPEZOID_WORK_J`
is the cumulative trapezoidal integral of `force_N` against `displacement` on
the prescribed history. It matches stored plus cumulative dissipated energy at
every step when each step stays on an affine force-displacement branch, as in
the fine reference cycle.

## Reference checks

`tests/test_chain.py` covers:

- an elastic heterogeneous two-element bar against the closed-form series
  compliance, displacements, element stresses and energies, including negative
  then positive displacement;
- 100 seeded heterogeneous chains with 2 to 8 elements and 10 targets each,
  checked by bisecting the common force and summing extensions for positive
  hardening, including both reactions and the two plastic history variables,
- nanometre reloads of both signs following unloading with and without a hold,
- the two-element reference cycle at `D` in mm `[0, 2, 4.4, 2, -0.4, -2.8, 0]`
  against `u_mid`, force, stored energy, cumulative dissipation, global tangent
  stiffness `1e7` / `5e6/3` N/m, element plastic strain and accumulated plastic
  strain, and the trapezoidal energy balance at each step;
- the extrema-only history `[0, 4.4, -2.8, 0]` mm without trapezoidal
  quadrature across slope changes;
- mesh refinement with each 1 m material segment split into 2 and 3 elements,
  checking all nodes, interface displacement, element states and totals;
- refined meshes up to 32 parts per segment, including the two-section cycle,
  checking elastic reverse-yield boundaries and element/global tangents;
- small physical overshoots on both sides of initial and reverse yield
  boundaries, including a refined mesh, staying elastic below and plastic
  above the threshold;
- time subdivision of the extrema history into four substeps per segment;
- rejected inputs and computed failures with non-zero code, clear diagnostic
  and empty stdout, plus preservation of point mode.

## Constitutive dependency and limits

Each Newton trial uses the total strain computed from the current nodal
displacements. Passing it directly preserves small targets after unloading.
A trial does not advance the committed plastic history.

Limits: 1D small strain, linear isotropic hardening only, no softening,
kinematic hardening, rate effects, thermal strain, damage, contact, large
deformation, distributed loads or interior nodal forces. Displacement control
only at the right end. Linear tridiagonal solve without pivoting is valid for
non-negative element tangents and reports a zero pivot instead of guessing.
