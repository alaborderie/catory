# Catory plane

2D linear isotropic elasticity in **plane stress**, 3-node triangles (T3), written in Blood.
Independent of the 1D bar at the repository root. The sparse matrix, solver, rank test
and number handling are in `../fem`, shared with `../solid`; `../workspace.blood` links
the three packages.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`), Clang and Python 3.

```sh
make plane                 # build/plane
make check                 # type check and lint
make test                  # build, then tests/ against build/plane
make example               # steel cantilever
./build/plane MODEL_FILE > results.txt
./build/plane --direct MODEL_FILE > results.txt   # sparse LDLt, see ../fem/DIRECT.md
```

## Model file

One statement per line, fields separated by spaces or tabs, `#` starts a comment.
Statements may come in any order. SI units: m, N, Pa.

| Statement | Meaning |
| --- | --- |
| `thickness t` | once, `t > 0` |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5` |
| `expansion alpha T_ref` | optional, once; `alpha` in 1/K, `T_ref` in the same unit as the temperatures |
| `node id x y` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3` | ids are 1, 2, 3, ... in file order; either orientation |
| `temperature id T` | nodal temperature, required once for every node when `expansion` is given |
| `fix node x\|y u` | prescribed displacement, once per node and axis |
| `force node x\|y f` | total nodal force in N; repeated lines add up (exact sum, rounded once) |

With `expansion`, each element carries the isotropic thermal strain
`alpha * (mean(T) - T_ref)`, where `mean(T)` is the average of its three nodal
temperatures. Temperatures and `T_ref` may use K or degC as long as they share
the same unit; only differences enter. Without `expansion` and `temperature`
the model is purely mechanical, unchanged.

Distributed loads must be converted to nodal forces by the user. For a uniform
traction on a straight T3 edge, each end node gets `traction * length * t / 2`.
Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Output

Text on stdout, one record per line. `#` lines carry diagnostics and column names.

```
# catory plane: nodes N elements E dofs D
# dofs total D free M
# solver cg jacobi iterations I relative_residual R
# equilibrium sum_fx_N FX sum_fy_N FY sum_mz_Nm MZ
node id x_m y_m ux_m uy_m rx_N ry_N
element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa
```

`free` counts the dofs without a `fix`. `rx`, `ry` are `K u - f` (where `f`
is the applied force plus the equivalent thermal nodal force): the support
reaction on a fixed dof, the force residual (near zero) on a free one.
Stresses are constant per element and corrected for the thermal strain,
`sigma = D (epsilon(u) - alpha (T - T_ref) I)`; `szz = sxz = syz = 0`.
`sum_fx`, `sum_fy`, `sum_mz` are the resultants of applied forces and support
reactions, the moment taken about the origin; the thermal equivalent nodal
forces are self-equilibrated per element and do not change them.

Exit status: 0 solved, 2 input or model rejected, 1 the solve, an equilibrium or range
check, or the output failed. Nothing is written to stdout on a rejection or a failed
solve or check. A write error (full disk) can leave partial output, with status 1. A
closed pipe ends the program with SIGPIPE.

## Method

- Sparse CSR stiffness assembled for `E = 1`, `t = 1`, both triangles stored
  (`src/element.blood`, `../fem/sparse.blood`).
- With `expansion`, the element-average isotropic thermal strain adds the
  equivalent nodal force `E t alpha (T - T_ref) / (1 - nu) * grad(N) * area * size`
  (`src/coupling.blood`), and stresses subtract `E alpha (T - T_ref) / (1 - nu)`
  on `sxx` and `syy`. The thermal strain, loads and stresses stay in wide range,
  so a strain below the f64 range still contributes; the solve scales forces and
  stiffness by one common power of two and converts reactions and equilibrium
  back with the physical `E t`, keeping the mechanical scaling rules below.
  Both PCG and `--direct` use the same load and correction.
- Conjugate gradient with Jacobi preconditioner, restarted from the recomputed residual
  (`../fem/solve.blood`).
- **Physical scales.** Loads and prescribed values are divided by one power of two
  before the solve, and unit conversions use a separate mantissa and exponent
  (`../fem/wide.blood`), so an intermediate such as `E t` may leave the f64 range. A
  result that cannot be held (an infinite value, or a significant one below the normal
  range) is refused, as is a resultant or moment out of range. Data too far apart to
  share one scale (400 decades) are refused too. So is a solve where a stiffness
  coefficient times a displacement underflows in a row too small to absorb the loss.
  Values below `1e-12` of the terms they come from count as noise and may print as zero.
- **Equilibrium check** (`src/equilibrium.blood`, `../fem/balance.blood`). Each of
  `sum_fx`, `sum_fy`, `sum_mz` must be at most `1e-6` of the sum of its absolute terms,
  plus `1e-12` of the rounding scale `|K||u| + |f|`. Otherwise the run fails and prints
  no result.
- **Support check** (`src/mechanism.blood`, `../fem/rank.blood`), before solving and
  independent of the solver. Triangles sharing an edge form a rigid part, and the
  constraints (fixed dofs, hinges at shared single nodes) must remove all `3 * parts`
  motions. This is a **numerical** rank test in f64, not an exact one: Givens reduction,
  then column-pivoted orthogonalization, with an absolute threshold of `1e-9`. Each part
  is measured in its own frame, coordinates divided by its half-width. By reading the
  code, a restraint whose lever arm is below about that share of the part size counts as
  missing; this boundary is not mapped by a test.
- A triangle is degenerate when `2 area <= 1e-10 * longest_edge^2`, or when its size is
  below the normal f64 range.

### Residuals

Four different numbers are called a residual here:

| Residual | Where | Use |
| --- | --- | --- |
| Updated by the CG recursion | inside one CG pass | stops the pass; it can drift from the true one, hence the restarts |
| Recomputed `||K u - f||` of each component | solver, between passes and at the end | acceptance |
| `relative_residual` in the output | solver | the worst component, recomputed for the printed displacements; a component with a zero initial right-hand side is left out |
| `true_relative_residual` | `validation/bending.py` | one global `||K u - f|| / ||f||` over all free dofs, recomputed in Python from the printed displacements |

Free dofs linked by a non-zero coefficient of `K` form one component. A support shared by
two bodies does not link them, so a lightly loaded body cannot hide behind a heavily
loaded one. Bodies coupled even weakly are one component. The target is `1e-10` of the
component's right-hand side; after the restarts `1e-8` is accepted. Either limit is raised
to `1.5e-14 || |K||u| + |f| ||`, an estimate of what rounding alone produces, which
matters when the right-hand side is only noise (a prescribed rigid motion).

## Limits

- A small residual is not a small error: on ill-conditioned models (slender parts,
  near mechanisms, `nu` close to -1 or 0.5) the error can be much larger.
- Linear triangles are stiff in bending (shear locking is the textbook name). Refine, and
  check convergence. The solver gives no error estimate. One convergence study is below.
- Not detected: overlapping or duplicated elements, non-conforming meshes (hanging
  nodes), duplicate coincident nodes (they stay disconnected, possibly a mechanism).
- The support check refuses meshes with more than 300 rigid parts (dense algebra).
- On the mesh family below, measured CG iterations about double at each uniform
  refinement. No statement is made for other meshes.
- No plane strain, body forces, multiple materials or thicknesses. Thermal
  expansion is isotropic with one `alpha` and one `T_ref` for all elements,
  constant per element (the average of its nodal temperatures); multi-material
  expansion is not supported.

## Validation: pure bending

`validation/bending.py` writes a model, runs `build/plane` unchanged and checks its
output with code of its own. Standard library only; it needs Linux and GNU
`/usr/bin/time`.

```sh
make plane
python3 -m unittest discover -s validation -v        # the checker itself
python3 validation/bending.py --json validation/results.json
python3 validation/bending.py --ny 512 --repeat 1    # 1,051,650 dofs
python3 validation/bending.py --ny 512 --write model.txt   # model only
```

The exit status is 0 only when every criterion below holds.

### Problem and exact solution

Rectangle `0 <= x <= L`, `-H/2 <= y <= H/2` with `L = 2 m`, `H = 1 m`, `t = 0.01 m`,
`E = 210 GPa`, `nu = 0.3`. Take the stress field

    sxx = E k y,   syy = sxy = 0,   k = 100 MPa / (E H/2)

It satisfies `div sigma = 0` without body force. Plane-stress Hooke's law gives
`exx = k y`, `eyy = -nu k y`, `gxy = 0`. Integrating `du/dx = k y` and
`dv/dy = -nu k y` with `du/dy + dv/dx = 0` gives, up to a rigid motion,

    u = k x y,   v = -k (x^2 + nu y^2) / 2

which is quadratic, so T3 elements cannot represent it.

- Top and bottom are traction free. `x = L` carries the traction `(E k y, 0)` and
  `x = 0` the opposite. Both are integrated in closed form on each edge of height `h`:
  `F_a = t E k h (2 y_a + y_b) / 6`, `F_b = t E k h (y_a + 2 y_b) / 6`, times the sign
  of the outward normal.
- Three dofs remove the rigid motions, at their exact value 0: `u` and `v` at `(0, 0)`,
  `u` at `(0, H/2)`. The exact reactions are zero.
- Moment `M = t E k H^3 / 12`, strain energy `M k L / 2`.

Mesh: `2 ny` by `ny` square cells, each cut into two triangles along the same diagonal,
`ny` even. `h = H / ny`.

### What is measured

- `||u - uh||_L2` and `||sigma - sigma_h||_L2` (Frobenius), integrated over the area on
  each triangle with a 6-point rule exact to degree 4, the degree of the squared
  displacement error. They are integrals, **not RMS values**: the displacement norm is in
  m², the stress norm in Pa m. Relative values divide by the same norm of the exact field.
- Two displacement errors. The **raw** one compares the printed displacements with the
  exact field. The **rigid-removed** one subtracts from that error its L2-best rigid
  motion (two translations and one rotation).
- The residual `||K u - f|| / ||f||` on free dofs, reactions, resultants and strain
  energy, all recomputed from the printed displacements.

Criteria, all required:

- every number the solver prints is finite, and so is every computed metric;
- each prescribed displacement is printed exactly, checked before any projection (the
  rigid-removed error alone would accept a shifted solution);
- observed order between the two finest meshes in `[1.8, 2.2]` for both displacement
  errors and `[0.9, 1.1]` for stress;
- residual, reactions, resultants (over the force on half an end edge, or over `M`), and
  the gap between printed stresses and those recomputed from the displacements at most
  `1e-8`;
- strain energy not above the exact one.

The tests feed wrong solutions to these criteria and require a rejection: a moved node, a
shift of every `u` by `0.001 h²`, NaN and infinities, the nodal interpolant of the exact
field, scaled displacements, stresses or reactions that do not match, a missing
convergence order.

### Results

Measured with `blood build` of the sources listed in `results.json`: `workspace.blood`,
`fem/` and `plane/src/`, with the direct solver and the parallel PCG merged (SHA-256 of
paths, lengths and contents `f388ada6c1c683b8...`). A test fails when the sources no
longer match the recorded hash. These runs use the default PCG on one thread. Full data,
hardware and versions are in [`validation/results.json`](validation/results.json). All
criteria pass.

| ny | dofs | raw u error, relative | order | rigid-removed error (m²) | order | stress error, relative | order |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 306 | 5.119e-02 |  | 1.611e-05 |  | 2.278e-01 |  |
| 16 | 1,122 | 1.524e-02 | 1.75 | 4.222e-06 | 1.93 | 1.176e-01 | 0.95 |
| 32 | 4,290 | 4.419e-03 | 1.79 | 1.069e-06 | 1.98 | 5.936e-02 | 0.99 |
| 64 | 16,770 | 1.257e-03 | 1.81 | 2.680e-07 | 2.00 | 2.977e-02 | 0.996 |
| 128 | 66,306 | 3.523e-04 | 1.83 | 6.706e-08 | 2.00 | 1.490e-02 | 0.999 |
| 256 | 263,682 | 9.764e-05 | 1.85 | 1.677e-08 | 2.00 | 7.450e-03 | 1.000 |

**Measured:** between the two finest meshes the orders are 2.00 for the rigid-removed
error, 1.85 for the raw error and 1.00 for stress. The raw order rises at each refinement.

**Inferred:** 2 and 1 are the usual orders expected from linear triangles on a smooth
solution; this study observes them and proves nothing. The raw error differs from the
rigid-removed one by a rigid motion, which the three point supports determine. Why that
part converges more slowly was not investigated.

Over all meshes the largest values are: reaction 1.0e-09 of the half-edge force,
resultant `Fy` 3.1e-10, moment 7.6e-10 of `M`, printed against recomputed stress 4.5e-14
of the peak stress. Every prescribed displacement is exactly zero. Strain energy rises
from 0.9502 to 0.99995 of the exact value.

| dofs | CG iterations | solver residual | global residual (Python) | wall s, median (min to max) | CPU s | peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 306 | 173 | 3.8e-11 | 3.8e-11  | below 0.01 | below 0.01 | 2.4 |
| 1,122 | 369 | 4.6e-11 | 4.6e-11  | 0.01 (0.01 to 0.01) | below 0.01 | 3.0 |
| 4,290 | 763 | 5.0e-11 | 5.0e-11  | 0.08 (0.07 to 0.10) | 0.08 | 4.9 |
| 16,770 | 1,545 | 4.9e-11 | 4.9e-11  | 0.64 (0.57 to 0.66) | 0.61 | 12.3 |
| 66,306 | 3,107 | 5.8e-11 | 5.8e-11  | 12.74 (12.46 to 13.33) | 12.40 | 38.6 |
| 263,682 | 6,239 | 1.3e-10 | 1.3e-10  | 42.55 (41.81 to 63.82) | 42.37 | 139.4 |

On the largest mesh the residual is above the `1e-10` target and below the accepted
`1e-8`. GNU time reports hundredths of a second: "below 0.01" means under its resolution,
not zero.

AMD Ryzen 7 3700X 8-Core Processor, 8 cores and 16 logical CPUs, 30 GiB RAM,
Linux 7.0.0-48-generic x86_64, blood 0.0.22 (#22a8a91f, store vintage #97d9c993), Homebrew clang version 23.1.7,
`--opt 2`, Python 3.15.3. One solver thread. 3 runs per mesh, byte-identical
output. Wall time and peak memory cover the solver process only: reading the model,
solving and writing results.

### Limits of this validation

- One smooth problem on one structured, uniformly diagonal mesh family, one material.
  It says nothing about distorted meshes, singularities, `nu` near 0.5 or slender parts.
- Timings come from a shared machine with a 1-minute load average of 16.2 before and
  11.9 after, on 16 logical CPUs. They are not a performance benchmark.
- A separate [four-thread regression](validation/bending-ny512-t4.json)
  reached 1,051,647 free dofs with a recomputed relative residual of 4.63e-10.
  The executable has the same SHA-256 as the six-level run. The source hash
  differs because of a trailing blank line removed after the large run.
  To repeat from the repository root, build plane and run
  `CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json new.json`.

### Earlier figures

The [six-level study before thermal expansion](validation/history/results-8b6b6c4e.json)
gave identical physical indicators on all six meshes.

The [previous integrated run](validation/history/results-2451be83.json) predates the
correction for cancellation of multiple forces at one degree of freedom. All six
meshes gave identical physical results after that correction.

The earlier record, on the sequential engine before the direct and parallel solvers
(source SHA-256 `774b48d60f6e28a1...`), is kept in
[`validation/history/results-774b48d6.json`](validation/history/results-774b48d6.json).
Errors and orders agree to the digits shown. It took 764 iterations at 4,290 dofs, and
its wall medians were 7.38 s and 56.66 s at 66,306 and 263,682 dofs under a load
(11.9 to 14.2). The two series do not measure a speed difference.

## Extension

- **Threads:** the PCG kernels only, opt-in with `CATORY_THREADS`
  ([../perf/pcg/README.md](../perf/pcg/README.md)). Assembly is a sequential loop.
- **3D:** done with 4-node tetrahedra in [`../solid`](../solid/README.md), on the same
  `fem` engine.
