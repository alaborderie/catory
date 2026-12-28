# Catory plastic: uniaxial constitutive point

The Blood executable supports two modes. This page describes the
uniaxial small-strain material point with linear isotropic hardening.
The [finite element bar](CHAIN.md) uses the same law at each element
and solves for equilibrium along a chain of sections. The Python API
and tests call the compiled Blood executable.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`) and Python 3
(standard library only for the tests).

```sh
make plastic            # build/plastic
make check              # type check and lint
make test               # build, then tests/ against build/plastic
make example            # examples/cycle.txt
./build/plastic MODEL_FILE
```

The local `workspace.blood` lists only `src`, so this folder builds on its own
and does not modify the repository-level workspace.

## Model

Uniaxial small strain with signed stress `sigma` (Pa), total strain
`epsilon` (dimensionless), plastic strain `epsilon_p`, accumulated plastic
strain `alpha >= 0`, and linear isotropic hardening. Material parameters are
Young's modulus `E > 0`, initial yield stress `sigma_y > 0`, and hardening
modulus `H >= 0`; `H = 0` is perfect plasticity.

```text
sigma = E (epsilon - epsilon_p)
yield stress = sigma_y + H alpha
trial stress sigma_tr = E (epsilon_new - epsilon_p_old)
f_tr = |sigma_tr| - (sigma_y + H alpha_old)
```

If `f_tr <= 0` the step is elastic: the trial stress is kept, plastic state and
dissipation do not change, and the consistent tangent is `E`. At `f_tr = 0`
exactly the step is classified elastic.

Floating-point rounding of `E (epsilon - epsilon_p)` and `sigma_y + H alpha`
can put a step that ends exactly on the yield surface a few ulps outside it.
A positive `f_tr` no larger than the roundoff band

```text
4 * 2^-52 * max(E (|epsilon_new| + |epsilon_p_old|), yield_old)
```

is therefore also treated as elastic, with the trial stress clamped to the
current yield surface so a repeated plateau reports the same stress and no
plastic evolution or dissipation. The band covers both roundings and scales
with the strain magnitude, so cancellation on large-strain plateaus does not
create spurious yielding; genuine overshoots above the band remain plastic.
After long repeated cycles, accumulated rounding can still leave the trial
stress a few ulps outside the yield band with a plastic multiplier below half
an ulp of `alpha`. Such a step cannot advance `alpha`; it is accepted as a
rounding plateau (no plastic evolution, stress projected on the current yield
surface, elastic tangent) only when
`0 < multiplier <= 4 * 2^-52 * max(alpha, |eps_p|, yield/E)`. When `alpha`
cannot advance, the multiplier lies within this bound in practice; a
representable overshoot still yields plastically. The tests cover
plateaus at `0.00317` and `0.00121`, the seven-step inverse-yield history and
its coarse cycle, repeated cyclic rounding plateaus with resumed flow at a
relative overshoot of `1e-9`, and small overshoots at ordinary and large
strains.

If `f_tr` exceeds the band the step is plastic with `sign = sigma_tr / |sigma_tr|`:

```text
dgamma = f_tr / (E + H)
epsilon_p = epsilon_p_old + sign dgamma
alpha = alpha_old + dgamma
sigma = sign (sigma_y + H alpha)
tangent = E H / (E + H)        (zero when H = 0)
```

Energies are per unit volume (J/m^3):

```text
step dissipation      = sigma_y dgamma
cumulative dissipation = sigma_y alpha
stored energy         = sigma^2 / (2 E) + 0.5 H alpha^2
```

The plastic work accumulated over a history is
`sigma_y alpha + 0.5 H alpha^2`, split into cumulative dissipation and stored
hardening energy. The tangent is the algorithmic (consistent) tangent of this
return mapping: `E` on elastic steps and `E H / (E + H)` on plastic steps.

## State, trial and validation

The Blood package `plastic` exposes immutable values with private fields and
read accessors:

- `Material.new(E, yield, H)` validates and returns a material.
- `initial_state()` returns zero total strain, plastic strain, `alpha` and
  dissipation.
- `trial(material, previous_state, strain_increment)` computes an immutable
  candidate `Trial` from a strain increment. It rejects invalid material or
  state, non-finite input, and any intermediate value that leaves the finite
  `f64` range.
- `trial_total(material, previous_state, total_strain)` computes the candidate
  from a prescribed total strain directly, so a tiny target is not lost to
  cancellation in `previous.eps + increment`.
- `validate(material, candidate)` independently checks the candidate before
  accepting it: finite range, compatibility with the prescribed strain
  increment, elastic law, yield condition, linear hardening law, plastic flow
  and accumulated plastic strain, initial-yield dissipation accounting,
  stored energy, and the consistent tangent. It returns an immutable `Step` or
  an error.
- `update(material, previous_state, strain_increment)` composes `trial` and
  `validate`. `update_total(material, previous_state, total_strain)` composes
  `trial_total` and `validate`; the command-line reader uses it so each
  `strain` line is applied as an absolute target. Every step returns a new
  state; no previous state is mutated.

Accessors: `Material.young_modulus`, `initial_yield`, `hardening_modulus`;
`State.total_strain`, `plastic_strain`, `accumulated_plastic_strain`,
`cumulative_dissipation`; `Step.updated_state`, `axial_stress`, `current_yield`,
`consistent_tangent`, `step_dissipation`, `stored_energy_density`, `is_plastic`.

## Text input

One statement per line, fields separated by spaces or tabs, `#` starts a
comment, blank lines are ignored. SI units.

```text
material E_Pa yield_Pa hardening_Pa
strain eps_total
```

Rules:

- `material` appears exactly once, before or after the strain lines, with
  `E > 0`, `yield > 0`, `hardening >= 0`.
- Every `strain` gives the prescribed total axial strain at the end of a step,
  dimensionless. The initial state has total strain and stress zero. Each
  `strain` line is applied directly as the step's total strain target, so a
  tiny target after a large strain keeps its own stress. The reported `deps`
  column is still `eps_n - eps_{n-1}` as a floating-point difference. At least
  one `strain` line is required; repeated values give a zero increment.
- Numbers are finite f64 values. `nan`, `inf`, overflow and non-zero text below
  the normal f64 range (underflow such as `1e-400`) are rejected. Unknown
  keywords and wrong field counts are rejected with the line number.

Example (`examples/cycle.txt`):

```text
material 210e9 250e6 2e9
strain 0.001
strain 0.002
strain 0.003
strain 0.001
strain -0.002
strain 0.0
```

## Text output

Stdout carries `#` comment lines and one record per step. Nothing is written to
stdout on rejected input or failed computation; diagnostics go to stderr
prefixed with `plastic:`.

```text
# plastic uniaxial small strain: linear isotropic hardening
# material E_Pa 210000000000.0 yield0_Pa 250000000.0 H_Pa 2000000000.0
# columns step eps_total deps sigma_Pa eps_p alpha yield_Pa tangent_Pa d_dissipation_J_m3 dissipation_J_m3 stored_energy_J_m3 regime
step 1 0.001 0.001 210000000.0 0.0 0.0 250000000.0 210000000000.0 0.0 0.0 105000.0 elastic
```

Each record has 13 whitespace-separated tokens:

| Position | Token | Meaning |
| --- | --- | --- |
| 1 | `step` | record keyword |
| 2 | integer | 1-based step index, same order as `strain` lines |
| 3 | `eps_total` | prescribed total strain |
| 4 | `deps` | total strain increment applied in this step |
| 5 | `sigma_Pa` | axial stress |
| 6 | `eps_p` | signed plastic strain |
| 7 | `alpha` | accumulated plastic strain `>= 0` |
| 8 | `yield_Pa` | current yield stress `yield + H alpha` |
| 9 | `tangent_Pa` | consistent tangent |
| 10 | `d_dissipation_J_m3` | dissipation increment of the step |
| 11 | `dissipation_J_m3` | cumulative dissipation |
| 12 | `stored_energy_J_m3` | stored elastic plus hardening energy |
| 13 | `regime` | `elastic` or `plastic` |

Exit status: `0` success, `2` rejected input (usage, unreadable or non-UTF-8
file, malformed text, invalid material or parameters), `1` computation or
output failed (non-finite result, validation failure, write error). All steps
are computed and validated before the first byte is written, so a failed later
step leaves stdout empty. Repeated runs are deterministic.

### Contract for a future Python API

The text protocol is the intended process boundary for a future Python
wrapper. A wrapper should write a temporary input file in the format above,
run `plastic MODEL_FILE` with no other arguments, read only stdout when the
exit status is `0`, and raise an error carrying stderr otherwise. It can parse
lines that do not start with `#`, split on whitespace, require 13 tokens,
convert tokens 2 to 12 with `int`/`float`, and keep token 13 as the regime.
Header comments carry the material values for orientation but the numeric
records are the authoritative per-step results. There is no JSON mode, stdin
mode or incremental streaming yet; the full history is returned at once.

## Limits

- Single material point, uniaxial small strain, one-dimensional stress state.
  It does not model triaxial stress, plane stress or plane strain directly.
- Linear isotropic hardening only: no kinematic hardening, softening,
  rate dependence, damage, thermal strain or cyclic plasticity beyond the
  linear isotropic law above.
- Prescribed total strain history only; stress-controlled steps and global
  Newton equilibrium are outside point mode. The bar mode solves global
  equilibrium under displacement control. Neither mode is coupled to
  `plane`, `solid` or `thermal`.
- Initial state is zero stress, zero strain, zero plastic strain and zero
  dissipation; no initial residual state or state reloading format is exposed.
- Validation uses a relative tolerance of `1e-9`. When total and plastic
  strains nearly cancel, the elastic-law check also accepts a stress error
  within the propagated roundoff bound described above, capped at one part
  per million of the returned stress. If the elastic strain is too small
  to resolve within this bound, the calculation fails. The yield test
  retains its separate machine-epsilon band. Inputs outside the finite
  f64 range and non-zero inputs below the normal f64 range are refused.
- No fallback engine exists: every result comes from the Blood implementation,
  and the Python tests are an independent analytical checker only.
