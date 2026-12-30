# Transient thermal PCG — Stage 1 & Stage 2 results

## Stage 1 — Historical sequential profile & analytical convergence (private rev `cab52560`)

Measured on AMD Ryzen 7 3700X (8 physical cores, 16 logical CPUs), Linux x86-64,
single thread (`CATORY_THREADS=1 BLOOD_THREADS=1`), 3 repeats per case under
exclusive `/tmp/catory-heavy.lock` with byte-identical stdout across repeats.
`fem/` unchanged from base `f56152dd`. Note on historical provenance: the private
revision `cab52560` is outside the public snapshot history, the raw convergence
JSON recorded `git_dirty = true` due to the untracked multi-mode JSON in the
working tree (while `source_sha256` and `binary_sha256` matched before/after and
across both Stage 1 runs), and `thermal/src/` has since evolved for Stage 2 MT;
replaying `profile_seq.py` from this snapshot therefore produces a new measurement
on the current candidate rather than replaying `cab52560`.

### Analytical convergence (`--modes single`, `t_end = 0.04 s`, replayable via `profile_seq.py`; raw Stage 1 JSON not archived in public snapshot)

- **Spatial order** (fixed `dt = 0.005 s`, 8 steps, compared against continuous-space
  Backward Euler multiplier `(1 + 3 pi^2 alpha dt / L^2)^(-8)` to avoid space/time
  error cancellation):
  - Relative L2 error (`rel_l2_err`): `0.06603` (`n=8`) → `0.02977` (`n=12`) →
    `0.01682` (`n=16`), giving orders **`1.964`** (`8→12`) and **`1.983`** (`12→16`)
    (expected order 2).
  - Unweighted nodal RMS over all `(n+1)^3` nodes (including zero-error boundary
    nodes, biased by `(n/(n+1))^1.5`): orders `1.825` (`8→12`) and `1.882` (`12→16`).
- **Temporal order** (fixed mesh `n = 12`, same physical time `t_end = 0.04 s`,
  `steps = 4, 8, 16`): RMS differences `0.7367 K` (`4 vs 8`) → `0.3970 K` (`8 vs 16`),
  order **`0.892`** (expected order 1).
- True relative residual `<= 4.85e-11`, energy closure `<= 8.55e-12`, flux error
  `<= 1.44e-13`, reaction error `<= 4.11e-14`.

### Sequential profile (`--modes multi`, 8 steps, medians of 3, replayable via `profile_seq.py`; raw Stage 1 JSON not archived in public snapshot)

| `n` | Nodes | Free | `used` | Blocks | T4 | Iters | `assembly` (s) | `solve` (s) | `pcg` (s) | `post` (s) | `write` (s) | `total` (s) | `pcg/solve` | `pcg/total` | Peak RSS (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 729 | 343 | 681 | 1 | 3,072 | 141 | 0.0043 | 0.0122 | 0.0021 | 0.0084 | 0.0068 | 0.0256 | 17.2% | 8.2% | 4,896 |
| 12 | 2,197 | 1,331 | 2,125 | 1 | 10,368 | 209 | 0.0143 | 0.0415 | 0.0089 | 0.0264 | 0.0231 | 0.0862 | 21.3% | 10.2% | 10,664 |
| 16 | 4,913 | 3,375 | 4,817 | 2 | 24,576 | 277 | 0.0338 | 0.1021 | 0.0259 | 0.0614 | 0.0531 | 0.2068 | 25.3% | 12.5% | 22,560 |
| 24 | 15,625 | 12,167 | 15,481 | 4 | 82,944 | 410 | 0.1171 | 0.3704 | 0.1162 | 0.1934 | 0.1828 | 0.7317 | 31.4% | 16.0% | 62,492 |
| 32 | 35,937 | 29,791 | 35,745 | 9 | 196,608 | 543 | 0.2788 | 0.9503 | 0.3487 | 0.4644 | 0.4224 | 1.7937 | **36.8%** | **19.4%** | 146,672 |

### Stage 1 Decision Gate (pre-registered in `PROTOCOL.md`)

| Metric at `n = 32` (`--modes multi`, 1 thread) | Measured median | Gate threshold | Verdict |
|---|---:|---:|---|
| `pcg_ns / solve_ns` | **0.368** (36.8%) | `>= 0.30` | PASS |
| `pcg_ns / total_ns` | **0.194** (19.4%) | `>= 0.15` | PASS |
| `solve_ns` | **0.950 s** | `>= 0.20 s` | PASS |

**Decision:** Gate satisfied → wired existing `fem.plan()` + `std.tasks.PoolTasks`
+ `fem.solve_planned()` into `thermal/src/` (strictly confined to `thermal/`,
zero `fem/` changes).

## Stage 2 — Multi-threaded PCG benchmark (`stage2_mt_r2.json`, `e818f2c1`)

Measured on AMD Ryzen 7 3700X (8 physical cores, 16 logical CPUs), Linux x86-64,
`blood 0.0.22 (#22a8a91f, store vintage #97d9c993)`, `git_dirty = false`,
`source_sha256` covering `workspace.blood`, `fem/*.blood`, `thermal/src/*.blood`
and harness (`54a60dc8…`), `binary_sha256 = 962e0e84…`, 3 repeats per point
under exclusive `/tmp/catory-heavy.lock`.

Every multi-threaded case achieved **`max abs(T_MT - T_seq) = 0.0 K`**
(`<= 1e-10 K`) and **`exact_stdout_match = true`** across all 8 steps, with true
relative residual `<= 4.97e-11` and energy closure `<= 1.18e-12`.

| `n` | `used` / blocks | `CATORY_PARALLEL_MIN` | Threads | Effective tasks | `assembly` (s) | `pcg` (s) | `solve` (s) | `total` med [min..max] (s) | RSS (KiB) | `pcg` speedup | `solve` speedup | `total` speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 24 | 15,481 / 4 | 0 | 1 | 1 | 0.116 | 0.119 | 0.352 | 0.720 [0.718..0.732] | 62,740 | 1.00× | 1.00× | 1.00× |
| 24 | 15,481 / 4 | 0 | 2 | 2 | 0.116 | 0.087 | 0.321 | 0.691 [0.686..0.705] | 62,852 | 1.37× | 1.09× | 1.04× |
| 24 | 15,481 / 4 | 0 | 4 | 4 | 0.116 | 0.089 | 0.326 | 0.694 [0.690..0.698] | 62,860 | 1.33× | 1.08× | 1.04× |
| 24 | 15,481 / 4 | 0 | 8 | 4 | 0.118 | 0.088 | 0.325 | 0.697 [0.696..0.702] | 62,836 | 1.36× | 1.08× | 1.03× |
| 24 | 15,481 / 4 | 0 | 16 | 4 | 0.117 | 0.089 | 0.326 | 0.705 [0.698..0.707] | 62,896 | 1.34× | 1.08× | 1.02× |
| 36 | 50,437 / 13 | 50,000 | 1 | 1 | 0.388 | 0.604 | 1.388 | 2.670 [2.649..2.686] | 208,984 | 1.00× | 1.00× | 1.00× |
| 36 | 50,437 / 13 | 50,000 | 2 | 2 | 0.387 | 0.431 | 1.224 | 2.483 [2.421..2.519] | 208,928 | 1.40× | 1.13× | 1.08× |
| 36 | 50,437 / 13 | 50,000 | 4 | 4 | 0.386 | 0.328 | 1.121 | 2.382 [2.376..2.389] | 209,100 | 1.84× | 1.24× | 1.12× |
| 36 | 50,437 / 13 | 50,000 | 8 | 8 | 0.387 | 0.305 | 1.092 | 2.355 [2.302..2.382] | 209,116 | **1.98×** | **1.27×** | **1.13×** |
| 36 | 50,437 / 13 | 50,000 | 16 | 13 | 0.385 | 0.322 | 1.109 | 2.374 [2.369..2.390] | 209,108 | 1.88× | 1.25× | 1.12× |

Note: `parse`, `assembly`, `post` and `write` remain sequential, so the Amdahl
ceiling from the sequential `pcg_ns` share is about `1.29×`, and measured
end-to-end speedup reaches `1.13×` at `n = 36` (8 physical cores; slight SMT
saturation at 16 threads / 13 tasks) despite **`1.98×`** on `pcg_ns` and
negligible RSS change (`+132 KiB` / `~0.06%` at 8 threads). At `n = 24`, going
beyond 2 tasks brings no additional gain.

### Distinguishing MT agreement from 8-step discretization accuracy (`--modes multi`)

Bit-for-bit agreement between sequential and multi-threaded runs
(`max abs(T_MT - T_seq) = 0.0 K`, `exact_stdout_match = true`) measures solver
determinism, **not** global discretization accuracy against the continuous PDE:

- At `t = 0.04 s` (relative nodal L2 norm normalized by the continuous 3-mode
  solution), Backward Euler at 8 steps (`dt = 0.005 s`) carries **`9.28108 %`**
  temporal discretization error alone.
- Spatial FE error relative to the semi-discrete Backward Euler solution
  decreases from **`0.90311 %`** (`n = 24`) to **`0.40251 %`** (`n = 36`), but
  the cosine between the spatial and temporal error vectors is **`-0.978`**
  (`n = 24`) and **`-0.977`** (`n = 36`). By partial cancellation (law of
  cosines), the apparent total error vs the continuous solution increases from
  **`8.40024 %`** (`n = 24`) to **`8.88812 %`** (`n = 36`) as the mesh is
  refined at fixed `dt = 0.005 s`.
- Analytical temporal error alone drops to **`1.20653 %`** at `64` steps and
  **`0.60500 %`** at `128` steps.

