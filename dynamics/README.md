# Dynamics bar: 1D longitudinal finite element bar

`dynamics` solves the linear elastic longitudinal dynamics of a one-dimensional
bar made of elements in series. Elements may have different lengths `L_e`,
areas `A_e`, Young's moduli `E_e` and densities `rho_e` in SI units. The left
end is fixed, a nodal force history acts at the right end, and optional initial
nodal displacements and velocities start the history. The time integrator is
Newmark average acceleration (`beta = 1/4`, `gamma = 1/2`) with a constant time
step, consistent mass, and a tridiagonal O(n) solver.

## Build, check, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`) and Python 3
(standard library only for the tests).

```sh
make build              # or: make dynamics, builds build/dynamics
make check              # Blood type check and lint
make test               # build, then tests/ against build/dynamics
make example            # examples/bar_forced.txt
make example-free       # examples/bar_free.txt
./build/dynamics MODEL_FILE
```

The local `workspace.blood` lists only `src`, so this folder builds on its own
and does not modify the repository-level workspace. `dynamics/validation/` is
used for the independent modal reference and is not used by the
binary or these tests.

## Model and discrete equations

Elements are numbered left to right `e = 0 .. n-1` and connect nodes `e` and
`e+1`; node `0` is fixed, node `n` carries the right-end force `F(t)`. All
quantities are in SI units: lengths m, areas m^2, moduli Pa, densities kg/m^3,
forces N, times s, displacements m, velocities m/s, accelerations m/s^2,
stresses Pa, energies and work J.

```text
element axial stiffness     k_e = E_e A_e / L_e
element total mass          m_e = rho_e A_e L_e
element stiffness matrix    K_e = k_e [[1, -1], [-1, 1]]
element consistent mass     M_e = (m_e / 6) [[2, 1], [1, 2]]
element strain              eps_e = (u_{e+1} - u_e) / L_e
element stress              sigma_e = E_e eps_e
```

Only free nodes `1 .. n` are unknown; `u_0 = v_0 = a_0 = 0`. Free-node
equilibrium is

```text
M a + K u = f,        f = [0, ..., 0, F]^T at the right node
```

where `M` is the assembled free-free consistent mass, `K` the assembled
stiffness, and all matrices are symmetric tridiagonal. The initial nodal
displacements `u(0)` and velocities `v(0)` come from the input. The initial
acceleration `a(0)` satisfies equilibrium at `t = 0`:

```text
M a(0) = f(0) - K u(0)
```

solved with the same tridiagonal factorization of `M`.

Newmark average acceleration with constant `dt`, `beta = 1/4`, `gamma = 1/2`
advances from `t_k` to `t_{k+1}`:

```text
u_{n+1} = u_n + dt v_n + dt^2 (1/2 - beta) a_n + beta dt^2 a_{n+1}
v_{n+1} = v_n + dt ((1 - gamma) a_n + gamma a_{n+1})
```

For this scheme `1/2 - beta = beta = 1/4`, so the predictor is
`u_pred = u_n + dt v_n + dt^2 a_n / 4` and

```text
(K + M / (beta dt^2)) delta = f_{n+1} - K u_pred
a_{n+1} = delta / (beta dt^2)
u_{n+1} = u_pred + delta
```

Solving directly for the correction preserves acceleration at short time
steps. The initial and predicted internal forces and the equilibrium check
use each element’s displacement difference before scaling by stiffness.
This preserves the contribution of a soft section when an adjacent stiff
section translates without stretching.

The effective matrix is symmetric positive definite and tridiagonal. It is
factored once with a Thomas/Cholesky-style tridiagonal factorization (positive
pivots checked) and each step solves two O(n) sweeps, so a history of `N` steps
costs O(n) setup plus O(N n) work and O(n) solver memory.

Reported quantities at every step, including `t = 0`:

```text
left support reaction   R_left = (M a)_0 + (K u)_0 = (m_0 / 6) a_1 - k_0 u_1
free equilibrium         r_j = (M a)_j + (K u)_j - f_j,  residual = max_j |r_j|
kinetic energy           T = sum_e (m_e / 6) (v_e^2 + v_e v_{e+1} + v_{e+1}^2)
elastic energy           U = sum_e (1/2) k_e (u_{e+1} - u_e)^2
external work            W_0 = 0
                         W_{k+1} = W_k + (1/2)(F_k + F_{k+1})(u_n^{k+1} - u_n^k)
```

`R_left` is the force exerted by the left support on the bar, including the
consistent-mass inertial term of the fixed node; its static limit is `-F`.
Because the row sums of `K` vanish, it also equals total nodal inertia minus
the applied right-end force. `W` is the cumulative trapezoidal integral of the
right-end force against the right-end displacement. For this undamped average
acceleration scheme the discrete energy identity
`W_k = (T_k + U_k) - (T_0 + U_0)` holds up to roundoff. The residual is
checked against `1e-7` times the largest nodal inertia, stiffness and force
magnitude; a larger value is a computation failure.

## Input format

One statement per line, fields separated by spaces or tabs, `#` starts a
comment, blank lines and CRLF are accepted, SI units. Statements may appear in
any order. Numbers are finite f64 values in the normal range: `nan`, `inf`,
overflow, and non-zero text below the normal f64 range (underflow such as
`1e-400`) are rejected.

```text
dt DT_S
element L_m A_m2 E_Pa rho_kg_m3
force F_N
initial_displacement NODE_INDEX U_M
initial_velocity NODE_INDEX V_M_S
```

- `dt`: exactly once, `DT > 0`. The time of step `k` is `k * dt`; the first
  `force` line is at `t = 0`.
- `element`: one to 100000 lines, in left-to-right order, with `L > 0`,
  `A > 0`, `E > 0`, `rho > 0`. Properties may differ between elements.
- `force`: one or more lines, giving the right-end nodal force at successive
  times `0, dt, 2 dt, ...`. At least one force line is required; one line
  produces the `t = 0` state only. Signed tension-positive convention.
- `initial_displacement` and `initial_velocity`: optional, one line per free
  node `NODE_INDEX` in `1 .. n`; unspecified values default to zero. Node `0` is
  fixed and rejected. Duplicate entries for the same node are rejected. There
  is no limit on the order of these lines relative to the mesh.

Example (`examples/bar_forced.txt`):

```text
dt 0.0001
element 1.0 1.0e-4 210e9 7800.0
element 1.2 2.0e-4 70e9 2700.0
force 0.0
force 500.0
force 1000.0
force 500.0
force 0.0
force -250.0
initial_displacement 1 1.0e-6
initial_displacement 2 2.0e-6
initial_velocity 1 0.0
initial_velocity 2 0.01
```

## Output format

Stdout carries `#` comment lines and whitespace-separated records for every
step including `t = 0`. Nothing is written to stdout on rejected input or a
failed computation; diagnostics go to stderr prefixed with `dynamics:`. Output
is built completely before the single stdout write, so a failure at any later
step leaves stdout empty. Repeated runs are deterministic.

Header comments identify the columns:

```text
# columns step time_s force_right_N reaction_left_N residual_max_N kinetic_energy_J elastic_energy_J external_work_J
# columns node step node x_m u_m v_m_s a_m_s2
# columns element step element strain stress_Pa
```

Step records have 9 tokens, step indices are 0-based (`step 0` is `t = 0`):

| Position | Token | Meaning |
| --- | --- | --- |
| 1 | `step` | record keyword |
| 2 | integer | time-step index `k` |
| 3 | `time_s` | time `k dt` |
| 4 | `force_right_N` | applied right-end nodal force |
| 5 | `reaction_left_N` | left support reaction on the bar, inertial term included |
| 6 | `residual_max_N` | maximum absolute free-node equilibrium residual |
| 7 | `kinetic_energy_J` | kinetic energy `T` |
| 8 | `elastic_energy_J` | elastic strain energy `U` |
| 9 | `external_work_J` | cumulative trapezoidal external work `W` |

Node records follow each step line, for all `n + 1` nodes in order (7 tokens):

```text
node STEP_INDEX NODE_INDEX X_M U_M V_M_S A_M_S2
```

```text
node 0 0 0.0 0.0 0.0 0.0
node 0 1 1.0 1e-6 0.0 ...
```

Node `0` is fixed and always reports `x = 0`, `u = v = a = 0`.

Element records follow the node records for all `n` elements in order (5
tokens):

```text
element STEP_INDEX ELEMENT_INDEX STRAIN STRESS_PA
```

`STRAIN` is `(u_{e+1} - u_e) / L_e` and `STRESS_PA = E_e STRAIN`.

Exit status: `0` success, `2` rejected input (usage, unreadable or non-UTF-8
file, malformed text, invalid `dt`, element or initial values), `1` computation
or output failed (non-finite intermediate or result, factorization failure,
equilibrium residual above tolerance, write error). Sample diagnostics:
`dynamics: line 3: dt must be greater than zero`,
`dynamics: step 1: value out of the finite f64 range: element energy`.

### Contract for a future Python API

The text protocol is the intended process boundary for a Python wrapper (the
independent analytical reference is prepared separately under
`dynamics/validation/`). A wrapper should:

1. write a temporary input file in the format above;
2. run `dynamics MODEL_FILE` with no other arguments;
3. read only stdout when the exit status is `0`, and raise an error carrying
   stderr otherwise;
4. parse stdout lines, skipping empty lines and lines starting with `#`,
   splitting each line on whitespace, and dispatch on the first token:
   - `step`: require 9 tokens, convert tokens 2..8 with `int`/`float` into the
     step index and the seven values in the header order above;
   - `node`: require 7 tokens, convert tokens 2..6, keeping `step` and `node`
     indices and the four values `x, u, v, a`;
   - `element`: require 5 tokens, convert tokens 2..4, keeping `step` and
     `element` indices plus `strain` and `stress`.
   The records of each step appear in the order step, all nodes, all elements,
   and step indices and node/element indices are sequential starting at 0.
5. header comments carry orientation metadata (`dt_s`, counts and column names);
   the numeric records are the authoritative results.

There is no JSON mode, stdin mode, incremental streaming or state reload. The
full history is returned at once. The Python tests are independent physical
checks only; the executable is the single calculation engine.

## Limits

- 1D longitudinal small strain, linear elasticity only. No damping, plasticity,
  large deformation, geometric nonlinearity, thermal strain, damage, contact,
  transverse motion, buckling, distributed loads or non-nodal right-end loading.
- Constant time step only; the force history is piecewise nodal at the right end
  with one value per time step including `t = 0`. Time interpolation between
  input force values is not performed by the solver: the Newmark equation uses
  the force at the end of each step, and the trapezoidal work uses the two
  endpoint force and displacement values.
- Consistent mass only; no lumped mass option. Newmark average acceleration
  (`beta = 1/4`, `gamma = 1/2`) only; no other integrator or adaptive step.
- Fixed left end only, no free-free or prescribed right displacement modes.
- Maximum 100000 elements. Output history is buffered in memory before the
  atomic stdout write. Validation tolerance for equilibrium residual is
  relative (`1e-7`). Inputs whose derived stiffness, mass, step factor, time,
  energy, stress or work leave the finite f64 range are rejected.
- `dynamics/validation/` is not part of this executable and no second solver or
  fallback engine exists in this package.
