# 3D Linear Elastic Pure Bending Convergence (T4)

Dedicated spatial convergence validation for `SOLID-LINEAR-T4` on the unmodified `solid` T4 solver.

- **Pre-registered protocol, acceptance criteria, and limits:** [PROTOCOL.md](PROTOCOL.md)
- **Driver & independent verifier:** [bending.py](bending.py)
- **Tests (analytical, quadrature, conformity, negative controls, solver):** [test_bending.py](test_bending.py)
- **Measured results (JSON):** [results.json](results.json)

## Case summary

- Prism $[0, 2] \times [-0.5, 0.5]^2\text{ m}$, $E = 30\text{ GPa}$, $\nu = 0.2$, $k = 10^{-4}\text{ m}^{-1}$.
- Exact quadratic displacement:
  $u = k x y$, $v = \frac{k}{2}(-x^2 - \nu y^2 + \nu z^2)$, $w = -k \nu y z$.
- Exact stress: $\sigma_{xx} = E k y$ (all other components zero), $M_z = -250\,000\text{ N}\cdot\text{m}$, $U = 25\text{ J}$, $\int_\Omega |u|^2\,dV = 1823 / 10^{11}\text{ m}^5$, $\int_\Omega |\sigma|_F^2\,dV = 1.5 \times 10^{12}\text{ Pa}^2\cdot\text{m}^3$.
- Boundary conditions: exact displacement $(u, v, w)$ imposed on all nodes of $x = 0$; exact closed-form P1 consistent traction $(E k y, 0, 0)$ integrated on each actual triangular face of $x = 2$; other faces free.
- Two genuinely non-equivalent conforming 6-tet Kuhn families (`kuhn_xyz` and alternating-parity `kuhn_checker`), five modest levels $m \in \{2, 4, 8, 12, 16\}$ (108 to 27,744 free DOFs), exact 14-point degree-5 tetrahedral volume quadrature, and CG vs sparse LDLt (`--direct`) cross-checks on $m \in \{2, 4, 8\}$ (both with `repeat = 2`, `CATORY_THREADS = 1`).
- Discrete energy balance explicitly accounts for the non-zero reaction work on the non-zero prescribed transverse displacements at $x = 0$: $2 U_h = f^T u_h + r_D^T u_{h,D}$.

This case is distinct from `bending_solid` in `comparisons/cases.py` (which uses a different prism, material, point supports, and nodal/centroid RMS metrics; see [PROTOCOL.md](PROTOCOL.md)).

## Measured results (`passed: true`, zero post-hoc adjustment)

All pre-registered criteria passed on the first run (`24/24` tests in `test_bending.py` OK; `results.json` `passed: true`, `failures: []`).

### Family 1 — `kuhn_xyz` (uniform Kuhn diagonal, CG Jacobi, `CATORY_THREADS=1`, `repeat=2`)

| $m$ | $h$ (m) | T4 elements | Free DOFs | Rel. $L^2(u)$ | Order $u$ | Rel. energy err | Order $E$ | Rel. $L^2(\sigma)$ | Order $\sigma$ | $U_h$ (J) | $W_{\text{react}}$ (J) | Free residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.5000 | 96 | 108 | 4.518e-01 | — | 6.747e-01 | — | 6.830e-01 | — | 14.2177 | 5.987e-01 | 1.74e-11 |
| 4 | 0.2500 | 768 | 600 | 1.824e-01 | 1.308 | 4.219e-01 | 0.677 | 4.347e-01 | 0.652 | 20.6806 | 1.313e-01 | 4.38e-11 |
| 8 | 0.1250 | 6,144 | 3,888 | 5.448e-02 | 1.744 | 2.301e-01 | 0.875 | 2.399e-01 | 0.857 | 23.7039 | 2.731e-02 | 4.69e-11 |
| 12 | 0.0833 | 20,736 | 12,168 | 2.515e-02 | 1.906 | 1.564e-01 | 0.952 | 1.637e-01 | 0.943 | 24.3995 | 1.118e-02 | 4.81e-11 |
| 16 | 0.0625 | 49,152 | 27,744 | 1.435e-02 | **1.951** | 1.182e-01 | **0.974** | 1.238e-01 | **0.970** | 24.6567 | 6.025e-03 | 4.64e-11 |

### Family 2 — `kuhn_checker` (alternating-parity reflected Kuhn, CG Jacobi, `CATORY_THREADS=1`, `repeat=2`)

| $m$ | $h$ (m) | T4 elements | Free DOFs | Rel. $L^2(u)$ | Order $u$ | Rel. energy err | Order $E$ | Rel. $L^2(\sigma)$ | Order $\sigma$ | $U_h$ (J) | $W_{\text{react}}$ (J) | Free residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.5000 | 96 | 108 | 3.950e-01 | — | 6.464e-01 | — | 6.492e-01 | — | 15.6076 | 1.054e+00 | 3.19e-14 |
| 4 | 0.2500 | 768 | 600 | 1.405e-01 | 1.491 | 3.789e-01 | 0.770 | 3.710e-01 | 0.807 | 21.5921 | 1.820e-01 | 4.37e-11 |
| 8 | 0.1250 | 6,144 | 3,888 | 3.927e-02 | 1.839 | 1.997e-01 | 0.924 | 1.940e-01 | 0.936 | 24.0332 | 3.057e-02 | 4.70e-11 |
| 12 | 0.0833 | 20,736 | 12,168 | 1.783e-02 | 1.947 | 1.346e-01 | 0.973 | 1.305e-01 | 0.978 | 24.5583 | 1.124e-02 | 4.37e-11 |
| 16 | 0.0625 | 49,152 | 27,744 | 1.010e-02 | **1.975** | 1.013e-01 | **0.987** | 9.815e-02 | **0.990** | 24.7490 | 5.669e-03 | 4.85e-11 |

### CG vs sparse LDLt (`--direct`) cross-check (`repeat=2`)

| Family | $m$ | LDLt `factor_bytes` | LDLt residual | Rel. $L^2(\Delta u)$ | Rel. energy diff | Max nodal $\Delta u$ | Max $\Delta\sigma / \sigma_{\max}$ | Determinism |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `kuhn_xyz` | 2 | 22,832 | 1.09e-14 | 6.43e-13 | 5.76e-12 | 8.10e-13 | 4.04e-12 | identical |
| `kuhn_xyz` | 4 | 325,952 | 5.50e-14 | 1.37e-12 | 1.36e-11 | 1.55e-12 | 1.63e-11 | identical |
| `kuhn_xyz` | 8 | 6,615,824 | 2.42e-13 | 1.15e-12 | 1.29e-11 | 1.57e-12 | 1.80e-11 | identical |
| `kuhn_checker` | 2 | 27,464 | 1.07e-14 | 2.11e-14 | 1.63e-14 | 1.97e-14 | 1.34e-14 | identical |
| `kuhn_checker` | 4 | 400,352 | 8.12e-14 | 5.20e-13 | 1.12e-11 | 9.20e-13 | 1.08e-11 | identical |
| `kuhn_checker` | 8 | 8,071,720 | 3.54e-13 | 5.37e-13 | 1.08e-11 | 6.92e-13 | 1.21e-11 | identical |

### Summary of physical & algebraic invariants across all runs

- Prescribed displacement error on $x = 0$: `0.0` m everywhere.
- Discrete energy balance $|2 U_h - (W_{\text{ext}} + W_{\text{react}})| / (2 U_h) \le 2.35 \times 10^{-12}$ (with $W_{\text{react}}$ non-zero, up to `1.054 J` at `m = 2` and decaying to `5.67e-3 J` at `m = 16`).
- Global equilibrium: force balance `<= 2.34e-11`, moment balance `<= 5.87e-12` (both recomputed and `# equilibrium` header).
- Printed vs recomputed stresses (with von Mises) and reactions: all `<= 1e-11`.
- Determinism: identical output SHA-256 across repeats on all 16 CG and `--direct` runs.

### Provenance

- Hardware: AMD Ryzen 7 3700X (8 cores / 16 logical CPUs), 30.2 GiB RAM, Linux 7.0.0-48 x86_64 (load average 0.88–0.91).
- Toolchain: `blood 0.0.22 (#22a8a91f, store vintage #97d9c993)`, Homebrew clang 23.1.7, Python 3.15.3.
- `solver_sources_sha256`: `6068b9eba714ce77b5370fbede824253b98049d731f0562cfde68f1a4c00c932` (recorded prior to the 3D thermoelasticity `coupling.blood` addition; the current published `solid` sources hash to `8e992ec5...`, and all 24 tests in `test_bending.py` pass on the current binary)
- `solver_binary_sha256`: `f7a4117be4b6e34ff4550c76c68d0006f16d045b222fba3d02ac2364a0c8d147`
- `script_sha256`: `967338919b86cdd0d8d7ce97d08577dc81442835e8df6c19785f3a1ab48812cd`
- `protocol_sha256`: `2ec040887bb7803590163238b13e743292307e5767aed63a6c3c6f4c16ac71d9`

## Reproducible commands

For a read-only review, inspect `passed`, `failures` and the level metrics in
[the archived report](results.json). The following offline tests check the
analysis and negative controls without building or running the solver.

```sh
python3 -IB solid/validation/bending3d/test_bending.py -v \
  TestAnalyticalReference TestQuadrature TestMeshAndLoads \
  TestSyntheticAndNegativeControls TestVerdictNegativeControls
```

For a single-threaded replay, build the solver and run the full suite,
including solver tests. Use a fresh directory for acquisition. The driver
refuses an existing report by default.

```sh
make -C solid solid
CATORY_THREADS=1 python3 -IB -m unittest discover -s solid/validation/bending3d -v
out=$(mktemp -d) || exit 1
CATORY_THREADS=1 python3 -IB solid/validation/bending3d/bending.py --json "$out/results.json"
```
