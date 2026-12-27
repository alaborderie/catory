# Contact bar: 1D quasi-static unilateral frictionless contact

`contact` solves a linear elastic one-dimensional bar made of sections in
series under a sequence of nodal load steps. The left end is fixed, sections
may have different lengths, areas and Young's moduli in SI units, and any
number of free nodes may carry a rigid unilateral stop with an initial gap.
Equilibrium is solved by an exact active-set method with release; no penalty
stiffness is used. All steps are solved and verified before any stdout byte is
written.

## Build, check, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`) and Python 3
(standard library only for the tests).

```sh
make contact            # build/contact
make check              # Blood type check and lint
make test               # build, then tests/ against build/contact
make example            # examples/closure_cycle.txt
make examples           # run the three example files
./build/contact MODEL_FILE
```

From the repository root, use `make -C contact check test` and
`./contact/build/contact contact/examples/closure_cycle.txt`. The local
`workspace.blood` lists only `src`, so this folder builds on its own and does
not modify the repository-level workspace.

The [two-stop study](validation/README.md) checks closure, release and the
work done over a full loading cycle against a piecewise analytical solution.

## Model and sign conventions

Elements are numbered left to right `e = 0 .. n-1` and connect nodes `e` and
`e+1`; node `0` is fixed at `u_0 = 0`, nodes `1 .. n` are free. All quantities
are in SI units: lengths m, areas m^2, moduli Pa, forces N, displacements m,
stresses Pa, energies and work J.

```text
element axial stiffness     k_e = E_e A_e / L_e
element strain              eps_e = (u_{e+1} - u_e) / L_e
element stress              sigma_e = E_e eps_e
element axial force         N_e = A_e sigma_e = k_e (u_{e+1} - u_e)
```

Positive displacement `u` points to the right (+x). The axial force `N_e` is
positive in tension. A nodal load `f_j` is positive in +x. The internal nodal
force of the assembled chain is

```text
(K u)_j = N_{j-1} - N_j = k_{j-1}(u_j - u_{j-1}) + k_j(u_j - u_{j+1})
```

with `N_{-1} = N_n = 0`, and similarly for node 0,
`(K u)_0 = k_0 (u_0 - u_1) = -N_0`.

A stop is declared at a free node `i` with an initial gap `g_i >= 0`. The rigid
obstacle lies on the +x side at `u_i = g_i`; it is unilateral:

```text
non-penetration           u_i <= g_i
current clearance         c_i = g_i - u_i >= 0
contact multiplier        lambda_i >= 0
force by stop on bar      -lambda_i   (towards -x)
complementarity           lambda_i * c_i = 0
```

Free-node equilibrium is

```text
(K u)_j - f_j + lambda_j = 0,   j = 1 .. n
```

where `lambda_j` is the multiplier of the stop at node `j`, zero if the node
has no stop or its stop is open. The left clamp reaction is the force exerted
by the clamp on the bar in +x:

```text
reaction_left_N = (K u)_0 - f_0 = -N_0 - f_0
```

The global balance is therefore

```text
reaction_left_N + total_load_N - total_contact_force_N = 0
```

with `total_load_N = sum_j f_j` (node 0 included) and
`total_contact_force_N = sum_i lambda_i`. A load applied directly at fixed
node 0 does not deform the bar and is carried to the clamp; it is accepted and
counted in `reaction_left_N` and `total_load_N`.

For each step, the solver solves the strictly convex quadratic problem

```text
minimize 1/2 u^T K u - f^T u    subject to u_0 = 0 and u_i <= g_i
```

for the declared stops. The solution is unique because `K` is symmetric
positive definite for positive element stiffnesses. Since the problem is
linear elastic with fixed rigid gaps, the equilibrium at a step depends only
on the current load vector and gaps, not on the earlier load path. Each step
still reports a release/reopening sequence through its active set result.

## Active-set method and diagnostics

An active set is a subset of stops assumed closed (`u_i = g_i`). For that set,
active nodes are eliminated as Dirichlet values and the remaining free nodes
are split into contiguous blocks between node 0 and active stops. Each block
is a symmetric positive-definite tridiagonal system solved by block Thomas
elimination with positive-pivot checks. Active multipliers are recovered from
`lambda_i = f_i - (K u)_i`.

The equality subproblem is solved, then KKT conditions are checked:

- inactive stops with penetration `u_i - g_i` above the active tolerance are
  added to the active set;
- when no active addition is needed, active stops with `lambda_i < 0` below
  the active tolerance are released;
- the loop stops when no stop violates non-penetration or non-negativity.

No penalty parameter, regularization or arbitrary stiffness is introduced.
The active-set decision tolerance is `1e-11` relative to the local displacement
or force scale. The loop is capped at `64 + 4 * number_of_stops` iterations;
exceeding it is a computation failure (exit status 1), not a silent result.
Negative multipliers within the active tolerance are snapped to zero before
diagnostics and output.

After convergence, the solver independently verifies each step before
recording it:

- **non-penetration**: `c_i >= 0` within `1e-9` of the local gap/displacement
  scale;
- **complementarity**: `|lambda_i c_i|` within `1e-9` of
  `|lambda_i| * max(|g_i|, |u_i|)`;
- **free-node and global equilibrium**: residual within `1e-9` of the local
  force scale plus a small binary64 roundoff allowance from the displacement
  differences;
- **energy identity**: at equilibrium, with active `u_i = g_i`,
  `2 U = load_work_term_J - contact_term_J`, where

```text
U                    = sum_e 1/2 k_e (u_{e+1} - u_e)^2
load_work_term_J     = sum_j f_j u_j
contact_term_J       = sum_i lambda_i u_i
energy_residual_J    = 2 U - load_work_term_J + contact_term_J
```

The energy identity is an algebraic per-step equilibrium check, not a
trapezoidal path-work integral; when contact status changes between steps,
the incremental external work is not equal to the change of stored energy.
The reported `energy_residual_J` must be within `1e-9` of the sum of absolute
energy terms. Any diagnostic verification failure exits 1 with a stderr
message naming the step and failed check, and leaves stdout empty.

## Input format

One statement per line; fields are separated by spaces or tabs; `#` starts a
comment; blank lines and CRLF are accepted; SI units. Numbers are finite f64
values in the normal range: `nan`, `inf`, overflow and non-zero text that
underflows to zero are rejected.

Structural statements (`material`, `element`, `stop`) must appear before the
first `step`; they may be in any order among themselves, and a material may be
declared after an element that names it. Each `step` starts a load step;
subsequent `load` lines belong to it until the next `step`. A step with no
`load` line is a valid zero-load step. All load lines may be omitted for a
zero-load history, as long as at least one `step` line exists.

```text
material NAME E_Pa
element L_m A_m2 NAME
stop NODE_INDEX GAP_m
step
load NODE_INDEX F_N
```

- `material`: unique `NAME`, `E > 0`.
- `element`: one to 100000 lines in left-to-right order, `L > 0`, `A > 0`,
  and a defined material `NAME`. Sections may differ in every property.
- `stop`: optional, zero to one per free node `NODE_INDEX` in `1 .. n`;
  `GAP_m >= 0`; duplicate stops for the same node are rejected. Node 0 is
  fixed and cannot receive a stop. Multiple stops may be declared at distinct
  free nodes.
- `step`: at least one and at most 100000 steps. Each starts a new load step.
- `load`: optional within a step, `NODE_INDEX` in `0 .. n`, finite signed
  force `F_N`; at most one load per node per step (duplicate node loads in the
  same step are rejected). At most 1000000 load lines in a file.

Example (`examples/closure_cycle.txt`):

```text
material steel 200e9
element 1.0 1e-4 steel
stop 1 5e-5
step
load 1 0
step
load 1 500
step
load 1 1500
step
load 1 2000
step
load 1 250
step
load 1 -300
```

## Output format

Stdout carries `#` header lines followed by whitespace-separated records for
every step. Nothing is written to stdout on rejected input or a failed
computation; diagnostics go to stderr prefixed with `contact:`. The complete
output is built only after all steps pass verification, so a failure at any
step leaves stdout empty. Repeated runs are deterministic.

Step summary record (16 tokens, 1-based step index):

```text
step STEP ITERATIONS ACTIVE_STOPS MAX_PENETRATION_M MIN_GAP_M MAX_COMPLEMENTARITY_N_M MAX_EQUILIBRIUM_RESIDUAL_N ENERGY_RESIDUAL_J REACTION_LEFT_N TOTAL_LOAD_N TOTAL_CONTACT_FORCE_N STORED_ENERGY_J LOAD_WORK_TERM_J CONTACT_TERM_J MIN_CONTACT_FORCE_N
```

| Field | Meaning |
| --- | --- |
| `ITERATIONS` | active-set equality solves performed for this step |
| `ACTIVE_STOPS` | number of stops in contact at the returned state |
| `MAX_PENETRATION_M` | `max(0, max_i (u_i - g_i))` |
| `MIN_GAP_M` | smallest signed clearance `g_i - u_i` (0 when no stop exists) |
| `MAX_COMPLEMENTARITY_N_M` | `max_i |lambda_i (g_i - u_i)|` |
| `MAX_EQUILIBRIUM_RESIDUAL_N` | max free-node residual and global force-balance residual |
| `ENERGY_RESIDUAL_J` | `2 U - LOAD_WORK_TERM_J + CONTACT_TERM_J` |
| `REACTION_LEFT_N` | clamp reaction on the bar in +x, `(K u)_0 - f_0` |
| `TOTAL_LOAD_N` | sum of all applied nodal loads |
| `TOTAL_CONTACT_FORCE_N` | sum of `lambda_i` over stops |
| `STORED_ENERGY_J` | sum of element elastic energies `U` |
| `LOAD_WORK_TERM_J` | `sum_j f_j u_j` |
| `CONTACT_TERM_J` | `sum_i lambda_i u_i` |
| `MIN_CONTACT_FORCE_N` | smallest `lambda_i` (0 when no stop exists) |

Node record per step, for every node `0 .. n` (5 tokens, 0-based node):

```text
node STEP NODE X_M U_M
```

Element record per step, for every element `0 .. n-1` (7 tokens, 0-based
element):

```text
element STEP ELEMENT STRAIN STRESS_PA FORCE_N STORED_ENERGY_J
```

Stop record per step, for every declared stop in input order (9 tokens,
0-based stop index):

```text
stop STEP STOP_INDEX NODE GAP_M U_M CLEARANCE_M CONTACT_FORCE_N STATUS
```

`STATUS` is `contact` when the stop is active (`u = gap`, `lambda >= 0`) or
`open` when it is inactive (`lambda = 0`, `clearance >= 0`). `GAP_M` is the
initial gap, `U_M` repeats the node displacement, `CLEARANCE_M = GAP_M - U_M`,
and `CONTACT_FORCE_N` is `lambda` (magnitude of the stop force on the bar in
-x).

Example header and first step (`examples/closure_cycle.txt`):

```text
step 1 1 0 0.0 5e-5 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
node 1 0 0.0 0.0
node 1 1 1.0 0.0
element 1 0 0.0 0.0 0.0 0.0
stop 1 0 1 5e-5 0.0 5e-5 0.0 open
```

## Contract for a future Python API

The text protocol is the intended process boundary for a later Python wrapper;
no Python package integration is added by this lot.

Build once from the repository root with `make -C contact contact`. The wrapper
should write a temporary input file in the format above and run exactly:

```sh
contact/build/contact MODEL_FILE
```

with no other arguments, using the absolute path to the built binary and
capturing stdout and stderr. Success is exit status `0`; status `2` means
rejected input (usage, unreadable/non-UTF-8 file, malformed or invalid model)
and status `1` means a computation or output failure. On any non-zero status,
read no result records and raise an error carrying stderr. On status `0`, parse
only lines that do not start with `#`, split on whitespace, dispatch on
`step`, `node`, `element`, `stop`, require the exact token counts above, and
convert numeric tokens with `int`/`float` (`STATUS` stays a string). Header
comments identify columns for humans; the numeric records are authoritative.
The full history is returned at once; there is no JSON mode, stdin mode or
incremental streaming.

## Limits

- 1D small-strain linear elasticity only; no plasticity, damage, thermal
  strain, dynamics, large deformation, friction, distributed loads or
  continuity of displacement outside the bar nodes.
- Rigid unilateral stops only on the +x side (`u_i <= g_i`) at free nodes;
  no bilateral supports, elastic stops, stop friction, lower-side stops or
  multiple stops on one node. There is no gap/tolerance thickness or contact
  penalty. Gaps are fixed initial values; no contact search or geometry update.
- Each step solves the current elastic contact equilibrium independently from
  the previous step (fixed gaps, linear material). There is no path-dependent
  contact history variable beyond the load steps reported.
- Inputs are finite normal binary64 values with positive `E`, `L`, `A`.
  Element stiffness `k_e = E_e A_e / L_e` must be representable as a normal
  positive f64; unrepresentable products/sums fail with exit status 1. Extreme
  stiffness contrasts or cancellation in displacement differences can lose
  precision; verification uses local relative tolerances and roundoff
  allowances, not exact rational arithmetic.
- Active-set loop cap is `64 + 4 * number_of_stops` equality solves per step;
  a cap hit is an explicit computation failure. At most 100000 elements, one
  stop per free node, 100000 steps and 1000000 load lines are accepted.
- Output energy is the per-step algebraic identity above; it is not an
  incremental work integral across changes of contact status. Reactions are
  reported as clamp force on the bar; contact multipliers are non-negative
  magnitudes of stop force on the bar in -x.
