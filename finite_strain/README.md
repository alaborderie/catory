# Finite-strain 1D hyperelastic bar in series

`finite_strain` solves a one-dimensional finite-strain hyperelastic bar made of
elements in series, with heterogeneous reference lengths `L_e`, areas `A_e`
and Young's moduli `E_e`. The left end is fixed, the right displacement is
prescribed by a history, and internal nodal displacements are solved by a
global tridiagonal Newton method. The folder is an autonomous Blood workspace:
its local `workspace.blood` lists only `src`.

## Build, run, test

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path/to/blood`) and
Python 3 (standard library only for the tests).

```sh
make -C finite_strain check        # Blood check and lint
make -C finite_strain finite_strain
make -C finite_strain test         # build, then tests/
make -C finite_strain example      # examples/traction_compression.txt
./finite_strain/build/finite_strain MODEL_FILE
python3 -I finite_strain/examples/python_client.py \
    finite_strain/build/finite_strain finite_strain/examples/heterogeneous_bar.txt
```

Exit status: `0` on success, `2` for rejected input (usage, unreadable or
non-UTF-8 file, malformed text, invalid material, element or displacement), and
`1` on a computation or output failure. No stdout byte is written when any
step fails; diagnostics go to stderr with the `finite_strain:` prefix.

## Model, units and sign conventions

Elements are ordered from left to right, `e = 0 .. n-1`, and connect nodes `e`
and `e+1`. All inputs and outputs use SI units: lengths and displacements in
metres, areas in square metres, Young's moduli and stresses in pascals, forces
in newtons and energies in joules. Element `e` has reference length `L_e [m]`
and reference area `A_e [m^2]`. Node `0` is fixed at `u_0 = 0`, node `n` has
`u_n = D`, and internal nodes are unknown.

The stretch of element `e` is the stretch ratio of its current length to its
reference length:

```text
F_e = (L_e + u_{e+1} - u_e) / L_e = 1 + du_e / L_e = 1 + strain_e > 0
```

The convex hyperelastic law, written per unit reference volume with
`E_e > 0 [Pa]`, is:

```text
W_e(F) = E_e / 4 * (F^2 - 1 - 2 ln F)              [J/m^3]
P_e(F) = dW_e/dF = E_e / 2 * (F - 1/F)             [Pa, nominal stress]
C_e(F) = dP_e/dF = E_e / 2 * (1 + 1/F^2) > 0       [Pa, analytic tangent]
```

`W_e` is strictly convex on `F > 0` because `W'' = C_e > 0`. Its unique
minimum is `W_e(1) = 0` with `P_e(1) = 0`. As `F -> 0+`, `P -> -infinity` and
`W -> +infinity`; as `F -> +infinity`, both grow without bound. `P` is
positive in tension and negative in compression. The nominal stress refers to
the reference area `A_e`, so the element nominal force is `N_e = A_e P_e [N]`
and its stored energy is `U_e = A_e L_e W_e [J]`. The element tangent stiffness
with respect to the nodal displacement difference is `k_e = A_e C_e / L_e
[N/m]`.

In terms of the small strain measure `epsilon = F - 1` (the engineering strain
from the reference configuration), the exact relations are:

```text
P = E/2 * epsilon (2 + epsilon) / (1 + epsilon)
W = E/4 * [epsilon (2 + epsilon) - 2 ln(1 + epsilon)]
```

Expanding around `F = 1` gives:

```text
P = E (epsilon - epsilon^2 / 2 + epsilon^3 / 2 - epsilon^4 / 2 + ...)
C = E (1 - epsilon + 3 epsilon^2 / 2 - 2 epsilon^3 + ...)
W = E (epsilon^2 / 2 - epsilon^3 / 6 + epsilon^4 / 8 - ...)
```

Thus `E` is the small-strain Young's modulus and the model reduces to the
linear elastic bar `N = A E du / L`, `k = A E / L`, `U = A L E
epsilon^2 / 2` as `epsilon -> 0`. The implementation evaluates `P` with the
cancellation-free form in `epsilon` and evaluates `W` with a convergent series
for `|epsilon| <= 0.01`, so the small-strain limit keeps full relative
accuracy. The series product is ordered to avoid intermediate underflow of
`epsilon^2` when the final `E epsilon^2 / 2` energy is representable.

The internal nodal residual is:

```text
R_i = N_{i-1} - N_i   for free node i = 1 .. n-1
R_0 = -N_0            left support reaction (opposite to applied force)
R_n = N_{n-1}         right nominal force, positive in tension
```

Free-node equilibrium is `R_i = 0`, which makes all nominal element forces
equal to a common nominal force `N`. The reported `force_N` is `N_{n-1}`, the
force applied by the prescribed-displacement actuator, positive in tension.
The reported `reaction_left_N` is `-N_0`, opposite to `force_N`. With no
external nodal force on free nodes, global equilibrium gives `reaction_left_N
+ force_N = 0`.

The global tangent for the `n-1` free displacements is the symmetric
tridiagonal matrix with diagonal `k_{i-1} + k_i` at free node `i` and
off-diagonal `-k_i` between adjacent free nodes. It is solved by the Thomas
algorithm; a non-finite or non-positive pivot is rejected. The equivalent
series tangent stiffness of the whole bar is:

```text
dN/dD = 1 / sum_e (L_e / (A_e C_e)) = 1 / sum_e (1 / k_e) > 0
```

## Newton solve and positivity-preserving step search

For each prescribed displacement `D`, the initial guess interpolates the end
displacement linearly over the reference mesh, so every initial stretch is the
uniform value `1 + D / sum_e L_e > 0`. Each Newton iteration assembles the
tridiagonal tangent and solves `K delta = -R` for the free nodes.

The step length starts at `1` unless a positive stretch bound is tighter: for
every element with `dF_e / dalpha < 0`, positivity requires `alpha <
F_e / (-dF_e / dalpha)`. The initial `alpha` is therefore capped at half the
smallest such bound when that bound is at most `1`. Each trial step is
evaluated with a strict `F_e > 0` check for every element; a trial that leaves
the domain or fails to decrease the residual (Armijo factor `1e-4`) is halved,
for at most `60` backtracking halvings. Newton uses a precision-aware
criterion for free node `i`: its binary64 residual rounding band is

```text
b_i = (eps / 2) * [ k_{i-1} (|u_i| + |u_{i-1}|)
                  + k_i (|u_{i+1}| + |u_i|)
                  + |N_{i-1}| + |N_i| ]
```

where `eps` is the f64 machine epsilon. A node has converged when
`|R_i| <= 1e-13 * max_e |N_e| + b_i`; Newton stops after at most `60` accepted
corrections when every free-node residual satisfies that band. The global
`1e-13` force-relative tolerance is never relaxed. The final equilibrium check
requires every free-node residual to satisfy the same precision-aware band, to
remain at most `1e-9` times the largest absolute element force, and the
left/right reaction imbalance to be at most `1e-9` times that force scale.

The model is hyperelastic and rate-independent: the equilibrium at a given
`D` depends only on `D`, not on the loading path or on prior steps. Loading,
unloading and reversed loading therefore show no hysteresis, and returning to
a previous displacement returns the same forces, stretches, energy and
residual. Each step restarts from the target-dependent linear initial guess.

## Limits and rejected inputs

The physical domain requires every stretch to be strictly positive. Since the
total current length is `sum_e L_e + D`, a prescribed displacement must satisfy
`D > -sum_e L_e`; equality and more negative values are rejected as input
because they leave no configuration with all `F_e > 0`. All computed values
must stay finite in binary64; overflow or non-finite values in the stress,
tangent, stiffness, residual, energy or Newton increment fail the computation.
Near total collapse (`1 + D / sum L` close to zero), the nodal-displacement
formulation loses relative precision in `F = 1 + du / L` because `u` is close
to `-X`; values whose stretch cannot be represented positive are rejected.
Parameters or states whose intermediate or final values leave the finite f64
range are rejected rather than returning infinities or NaNs.

Numbers must be finite f64 values in the normal range: `nan`, `inf`, overflow
and non-zero text that underflows to zero are rejected. Invalid names, unknown
materials, missing statements, wrong field counts and non-positive `L`, `A` or
`E` are rejected with a line number. At most `100000` elements are accepted.

## Input format

One statement per line; fields are separated by spaces or tabs; `#` starts a
comment to the end of the line, even when attached to a preceding token; blank
lines and CRLF are accepted; SI units. Statements may appear in any order;
elements are ordered by their `element` lines.

```text
material NAME E_Pa
element L_m A_m2 NAME
displacement D_m
```

- `material`: unique `NAME`, `E > 0`. At least one material is required.
- `element`: `L > 0`, `A > 0`, and a defined material `NAME`. `NAME` may be
  declared after the element line. At least one element is required.
- `displacement`: total prescribed right-end displacement at the end of a
  step, satisfying `D > -sum_e L_e` and finite total current length. At least
  one step is required; repeated values give zero increment. The initial state
  is `D = 0` with `F = 1`, zero stress and zero energy.

## Cold-start contract for a Python API

The executable is a stable black-box target for a future Python API (and for
`examples/python_client.py`). On success stdout has `#` header comment lines
then whitespace-separated records; steps are 1-based, nodes and elements are
0-based. Each step emits one `step` record, then all `n+1` `node` records, then
all `n` `element` records. Every numeric field is a finite decimal f64.

Step record (10 tokens):

```text
step STEP_IDX D_m ITERATIONS RESIDUAL_N FORCE_N REACTION_LEFT_N TANGENT_STIFFNESS_N_M STORED_ENERGY_J TRAPEZOID_WORK_J
```

Node record per step, for all `n+1` nodes (6 tokens):

```text
node STEP_IDX NODE_IDX X_M U_M RESIDUAL_N
```

`RESIDUAL_N` is `-N_0` at the left node, `N_{i-1} - N_i` at a free node, and
`N_{n-1}` at the right node. `X_M` is the cumulative reference position.

Element record per step, for all `n` elements (12 tokens):

```text
element STEP_IDX ELEM_IDX STRETCH STRAIN_F_MINUS_1 NOMINAL_STRESS_PA TANGENT_PA STIFFNESS_N_M FORCE_N CURRENT_LENGTH_M ENERGY_DENSITY_J_M3 ENERGY_J
```

`ITERATIONS` counts accepted Newton corrections (`0` for a single element or a
zero-displacement step). `STORED_ENERGY_J` sums element energies. The
reference area `A_e` and modulus `E_e` are known from the model file, so element
energy `ENERGY_J` also equals `A_e L_e ENERGY_DENSITY_J_M3` and nominal force
`FORCE_N` equals `A_e NOMINAL_STRESS_PA`. `TRAPEZOID_WORK_J` is the cumulative
trapezoidal integral of `FORCE_N` against the prescribed displacement; it is
an output diagnostic, not an exact energy for finite load steps because the
force-displacement curve is nonlinear. The exact hyperelastic balance is
`STORED_ENERGY_J`, which is a state function.

On exit status `2` or `1`, stdout is empty and stderr holds one diagnostic
line prefixed with `finite_strain:`.

## Reference checks

`tests/test_finite_strain.py` covers:

- single-element tension and compression against closed-form `W`, `P`, `C`,
  force, reaction, tangent stiffness, energy and zero free-node residual;
- small-strain limit checks on stress, tangent, energy and heterogeneous
  linear force with first-order convergence as `epsilon -> 0`, plus a
  representable-energy check (`E = 1e200`, `D = 1e-170` gives `5e-141 J`)
  guarding against intermediate underflow;
- heterogeneous chains compared element by element with an independent scalar
  common-force bisection (`F_e = exp(asinh(N / (A_e E_e)))`) and exact nodal
  extensions, including random heterogeneous histories with large stretches
  and compressions and a near-collapse compression case where every stretch
  must stay strictly positive;
- precision-aware Newton convergence and strict per-node residual bands on a
  `10^4` area contrast and a 1000-element uniform chain, without relaxing the
  global `1e-13` force-relative tolerance;
- loading, unloading, reversed loading and repeated targets with no
  hysteresis, plus repeated-state equality of forces, stretches and energies;
- input rejections (malformed text, invalid parameters, unknown or duplicate
  materials, impossible `D <= -sum L`, non-finite and underflowing numbers)
  with exit `2`, empty stdout and a prefix diagnostic, while comments attached
  directly to a field are accepted;
- computed failures (overflowing stretch, stress or energy) with exit `1`,
  empty stdout and a prefix diagnostic;
- output contract consistency: headers, record counts, indices, finite values,
  reaction equilibrium, series tangent stiffness, energy sum, residual field
  and element diagnostics;
- the Python client example parsing the CLI output on both examples.
