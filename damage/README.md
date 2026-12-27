# Damage: 1D heterogeneous bar with a mode-I cohesive interface

`damage` solves a one-dimensional small-strain bar made of elastic sections in
series with one cohesive interface at a prescribed position. The left end is
fixed, the right end displacement `D` is prescribed by a history, and the
opening of the interface is solved from the condensed equilibrium of the
elastic bar and the cohesive law. The folder is an autonomous Blood workspace:
its local `workspace.blood` lists only `src`.

## Build, run, test

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path/to/blood`) and
Python 3 (standard library only for the tests).

```sh
make -C damage check        # Blood check and lint
make -C damage damage       # build/damage
make -C damage test         # build, then tests/
make -C damage example      # examples/bar_damage_cycle.txt
./damage/build/damage MODEL_FILE
python3 -I damage/examples/python_client.py \
    damage/build/damage damage/examples/bar_damage_cycle.txt
```

Exit status: `0` on success, `2` for rejected input (usage, unreadable or
non-UTF-8 file, malformed text, invalid material, element, interface, unstable
softening parameters or missing statements), and `1` on a computation or
output failure (including overflow or a failed equilibrium check). No stdout
byte is written when any step fails; diagnostics go to stderr with the
`damage:` prefix.

## Input format

One statement per line; fields are separated by spaces or tabs; `#` starts a
comment to the end of the line, even when attached to a preceding token; blank
lines and CRLF are accepted; SI units. Statements may appear in any order.
Numbers are finite f64 values in the normal range: `nan`, `inf`, overflow and
non-zero text that underflows to zero are rejected.

```text
material NAME E_Pa
element L_m A_m2 NAME
interface X_m A_m2 K_Pa_per_m strength_Pa Gc_J_m2
displacement D_m
```

- `material`: unique `NAME`, `E > 0`. At least one material is required.
- `element`: `L > 0`, `A > 0`, and a defined material `NAME`. At least one
  element is required; at most `100000` are accepted. Elements are listed
  left to right and their lengths sum to the total bar length.
- `interface`: exactly one interface. `X` must satisfy `0 < X < total length`;
  if it lies inside an element, that element is split into two elastic sections
  with the same area and modulus at `X`, and a node is placed there. If `X` lies
  within a small roundoff distance of an existing node, that node is used.
  `A > 0` is the interface area, `K > 0` the initial traction stiffness
  [Pa/m], `strength > 0` the maximum traction [Pa], and `Gc > 0` the fracture
  energy per unit area [J/m^2].
- `displacement`: total prescribed right-end displacement at the end of a step.
  At least one step is required; repeated values are accepted. The initial
  state is `D = 0` with zero opening, zero damage and zero energy.

## Model and sign conventions

Elastic sections `e = 0 .. m-1` have length `L_e [m]`, area `A_e [m^2]` and
Young's modulus `E_e [Pa]`. Their series compliance and stiffness are

```text
C_el = sum_e L_e / (A_e E_e) [m/N],   k_el = 1 / C_el [N/m].
```

The interface is at position `X [m]`. Its opening is `w = u_right - u_left
[m]`, positive in tension; its traction is `t(w) [Pa]`, positive in tension;
its force is `N_int = A t(w) [N]`. The bilinear softening law is defined by

```text
w0 = strength / K [m]             opening at peak traction
wc = 2 Gc / strength [m]          opening at complete rupture
require wc > w0.
```

The traction-opening response with memory of the maximum historical opening
`w_max >= 0` is

```text
w < 0:                    t = K w                        compression, closure
w_max <= w0, w >= 0:      t = K w                        undamaged elastic
w0 < w_max < wc, 0<=w<=w_max:
                          t = K_sec(w_max) w             irreversible secant
w > w_max, w <= w0:       t = K w                        loading to peak
w > w_max, w0 < w < wc:   t = strength (wc-w)/(wc-w0)    softening
w >= wc:                  t = 0                          complete rupture
K_sec(w_max) = strength (wc-w_max) / ((wc-w0) w_max).
```

Damage is `d = 1 - K_sec / K` for `w0 < w_max < wc`, `0` before `w0` and `1`
after `wc`. Unloading and reloading in tension follow the secant from the
origin to the previous maximum opening. Compression closes the interface with
the initial stiffness `K`, preserves `w_max` and damage, and stores recoverable
compression energy. Reopening after compression uses the damaged secant or
zero traction after rupture: tensile strength is never restored. The interface
is the only damage location; no crack propagation or spatial damage field is
introduced.

For total applied displacement `D`, the elastic bar and interface are in
series, so the condensed equilibrium is

```text
D = C_el N + w,    N = N_int(w) = k_el (D - w).
```

The internal free-node residual at the two interface faces is
`N - N_int` and `N_int - N`; internal elastic nodes carry zero residual. The
reported `force_N` is the applied axial force `N`, positive in tension, and
`reaction_left_N = -N`. The reported `tangent_N_m` is the signed condensed
tangent `dN/dD`, which is positive in elastic, unloading and compression
branches, negative on the stable softening branch and zero after complete
rupture.

## Stability and snap-back rejection

The softening branch has constant interface force slope
`k_int = -k_s = -A strength / (wc - w0)`. Under displacement control the
branch is stable only when

```text
C_el k_s < 1,   equivalently k_el > k_s.
```

At equality the condensed tangent is vertical and beyond it the response
snaps back. Inputs with `C_el k_s >= 1` (including a 64-binary64-epsilon
roundoff margin at the equality boundary), or with `wc <= w0`, are rejected
with exit status `2` and a diagnostic naming the failed condition. This is the
only stability condition for the piecewise-linear law; no time stepping or
arc-length control is used.

## Energy and exact work

The elastic bar stores `U_bar = N^2 C_el / 2`; each section stores
`U_e = N^2 L_e / (2 A_e E_e)`. The interface stores the recoverable energy of
its current branch:

```text
w < 0:                  U_int = A K w^2 / 2
w_max <= w0:            U_int = A K w^2 / 2
w0 < w_max < wc:        U_int = A K_sec(w_max) w^2 / 2
w_max >= wc:            U_int = 0
```

Cumulative interface dissipation is the exact piecewise function segmented at
the two law thresholds `w0` and `wc`:

```text
w_max <= w0:            D_cum = 0
w0 < w_max < wc:        D_cum = A Gc (w_max - w0) / (wc - w0)
w_max >= wc:            D_cum = A Gc
```

The exact cumulative external work is `W = U_bar + U_int + D_cum`; it is
updated analytically at every step, including steps that jump across `w0`
and `wc`, rather than by trapezoidal quadrature. `step_dissipation_J` is the
non-negative increment of `D_cum` on the step. At complete rupture the total
fracture work is `A Gc`, and further opening at zero force adds no work.

## Output format

On success stdout has `#` header lines then whitespace-separated records. All
numeric fields are finite decimal f64 values in SI units. Step indices are
1-based; node, section and interface indices are 0-based. Each step emits one
`step` record, all `n+2` `node` records, all `m` `section` records and one
`interface` record. The interface node is duplicated: nodes `k` and `k+1`
share the interface coordinate `X`, with opening `w = u[k+1] - u[k]`.

Step record (15 tokens):

```text
step STEP_IDX D_m ITERATIONS RESIDUAL_N FORCE_N REACTION_LEFT_N OPENING_M DAMAGE TANGENT_N_M STORED_ENERGY_J STEP_DISSIPATION_J CUMULATIVE_DISSIPATION_J EXACT_WORK_J REGIME
```

`ITERATIONS` is the number of bisection iterations used only if the closed-form
branch solution fails its residual check (zero in normal steps). `RESIDUAL_N`
is the maximum absolute free-node residual `|N - N_int|`.

Node record per step, for all `n+2` nodes (6 tokens):

```text
node STEP_IDX NODE_IDX X_M U_M RESIDUAL_N
```

`RESIDUAL_N` is `-N` at the fixed left node, `N` at the prescribed right node,
`N - N_int` and `N_int - N` at the two interface faces, and `0` at other
internal elastic nodes.

Section record per step, for all `m` elastic sections (10 tokens):

```text
section STEP_IDX SECTION_IDX X_LEFT_M X_RIGHT_M STRAIN STRESS_PA FORCE_N STIFFNESS_N_M STORED_ENERGY_J
```

Interface record per step (13 tokens):

```text
interface STEP_IDX X_M OPENING_M TRACTION_PA FORCE_N DAMAGE SECANT_STIFFNESS_N_M TANGENT_N_M STORED_ENERGY_J STEP_DISSIPATION_J CUMULATIVE_DISSIPATION_J REGIME
```

`SECANT_STIFFNESS_N_M` is the tensile secant force stiffness
`A K_sec(w_max)` (zero after rupture), `TANGENT_N_M` is the current interface
force slope `dN_int/dw` (positive in compression/unloading/elastic, negative
on softening, zero after rupture). `REGIME` is `compression`, `elastic`,
`unloading`, `softening` or `rupture`.

On exit status `2` or `1`, stdout is empty and stderr holds one diagnostic
line prefixed with `damage:`.

## Examples and reference checks

- `examples/bar_damage_cycle.txt`: elastic loading, softening, unloading,
  compression closure, reloading and further softening on a two-part bar.
- `examples/bar_rupture.txt`: a displacement jump past peak and complete
  rupture followed by closure.
- `examples/python_client.py`: reference parser of the CLI contract for a
  future Python wrapper.

`tests/test_damage.py` is a black-box Python standard-library suite covering:

- elastic loading against the exact series/interface formulas, including
  section stresses, nodal displacements, reactions, residual and energies;
- softening peak, damage growth, unloading/reloading secant, compression
  closure without damage restoration and reloading after closure;
- jumps of a single step across the peak and across both the peak and rupture
  thresholds, with exact segmented stored energy, dissipation and work;
- complete rupture, zero traction and constant fracture work, then closure;
- heterogeneous sections and an interface inside an element (split geometry)
  against independent closed-form common-force calculations;
- stability refusal at and above `C_el k_s = 1`, invalid `wc <= w0`, malformed
  inputs, non-finite numbers, unreadable/non-UTF-8 files and partial-output
  guarantees;
- output contract consistency (record counts, finite values, node/section
  indices, duplicated interface coordinate, equilibrium and reaction balance);

## Limits

1D small strain, linear elastic sections, one fixed mode-I cohesive interface,
displacement control only at the right end, no distributed loads, no interior
nodal forces, no contact apart from interface closure, no plasticity, no
viscosity, no mixed-mode loading, no spatial crack propagation, no dynamic or
thermal coupling.

## Precision and independent verification

The elastic compliance uses the input lengths and compensated summation.
For a split section the two lengths sum to its prescribed length. Printed
nodal coordinates may lose relative precision for a very short section far
from the origin. During partial damage in tension the equilibrium check
accounts for subtraction in D − w. Its absolute allowance is bounded by
both 2 ε |w| k_el and 10⁻⁹ times the peak force, with ε the binary64 machine
epsilon. Once fully broken in tension the interface takes the entire imposed
extension. See the [independent cyclic study](../benchmarks/cohesive/README.md).
