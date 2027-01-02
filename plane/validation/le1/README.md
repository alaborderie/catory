# NAFEMS LE1: elliptic membrane, plane stress, T3

`le1.py` writes a model, runs `build/plane` unchanged and checks its output with code of
its own. Python standard library only; Linux and GNU `/usr/bin/time`.

```sh
cd plane
make plane
python3 validation/le1/le1.py                                   # n = 4 ... 256, 3 runs each
python3 validation/le1/le1.py --n 4 8 16 32 64 128 256 512 --repeat 1 \
    --json new-run.json                          # the recorded run, several minutes
python3 -m unittest discover -s validation/le1 -v
python3 validation/le1/le1.py --n 32 --write le1.txt            # model only
```

The exit status is 0 only when every original criterion holds. **The recorded full study
returns 1** because the assumed second order failed. The JSON is still written.

## Problem

Sources: [Caesar Systems, LE1](https://www.caesarsystems.co.uk/NAFEMS_benchmarks/le1.html)
and [ESRD, Standard NAFEMS benchmarks, linear elastic tests, page 5](https://www.esrd.com/wp-content/uploads/dlm_uploads/Benchmarks-Guide-Standard-NAFEMS-Benchmarks-Linear-Elastic-Tests.pdf#page=5).
The mesh, loads and code here are original; no third-party mesh or data is copied.

- Quarter membrane in the first quadrant between two ellipses, semi-axes `(2, 1)` m
  inside and `(3.25, 2.75)` m outside.
- Thickness 0.1 m, `E = 210 GPa`, `nu = 0.3`, plane stress.
- `ux = 0` on `x = 0`, `uy = 0` on `y = 0`.
- Uniform outward pressure of 10 MPa on the outer arc. The inner arc is free.
- Published value: `sigma_yy = 92.7 MPa` at `D = (2, 0)`, rounded.

## Mesh and loads

`n` cells across and `2 n` around. A node is at `s = i/n`, `t = j pi/(4 n)`:

    x = ((1 - s) 2 + s 3.25) cos t,   y = ((1 - s) 1 + s 2.75) sin t

so both arcs and both axes are met exactly at the nodes, and `D` is a node. Each cell is
cut along `(i, j) - (i+1, j+1)`, so two triangles touch `D`. Spacing is uniform in `s` and
`t`: no grading towards `D`.

Each straight outer edge `(dx, dy)`, taken counterclockwise, gives `p t (dy, -dx)/2` to
each of its ends. These are the consistent T3 forces of the pressure on the polygon. Their
resultant is exactly that of the curved arc, `(2.75, 3.25)` MN.

## The value reported at D

T3 stresses are constant per element, so a value at `D` has to be defined. Let `v_i` be
the mean `sigma_yy` of the two triangles of cell `i` in the row on `y = 0`.

    estimate = 1.5 v_0 - 0.5 v_1          (linear extrapolation to the inner arc)

This was chosen before the first run and has not been changed. `v_0` alone, the
"corner cell" value, is reported beside it. By mirror symmetry `sigma_yy` is even in `t`,
so the half cell offset from `y = 0` costs `O(h^2)`.

**Bias (measured):**

- The corner cell is low by 43% at `n = 4` and 0.5% at `n = 512`. It sits half a cell off
  the arc and converges at first order, from below.
- The estimate is low on coarse meshes (-29% at `n = 4`), crosses the published value
  between `n = 32` and `n = 64`, peaks near `n = 128` (+0.21%) and then comes back down.
  It is **not monotone**, and its observed order at `n = 512` is about 0, not 2. Do not
  extrapolate it, and do not read its small error on one mesh as accuracy.

**Inferred, not proved:** the cell mean next to a boundary keeps a first-order error that
the two-point extrapolation does not remove.

## Criteria

- every value is finite and each prescribed displacement is printed exactly;
- recomputed in Python from the printed displacements, all at most `1e-8`: free-dof
  residual `||K u - f||/||f||`; applied and reaction resultants against `(2.75, 3.25)` MN;
  gap to the printed reactions; force and moment equilibrium; gap to the printed
  stresses; strain energy against half the work of the loads;
- the extrapolated estimate has observed order in `[1.5, 2.5]` over the three finest meshes;
- the estimate on the finest mesh is within 1% of 92.7 MPa.

The last two limits were chosen for this study. NAFEMS did not specify them.

**The original order criterion failed.** The estimate is non-monotone. Its order is
undefined at n = 256 and −0.045 at n = 512. The 0.06% agreement at one point does
not establish second-order convergence. After seeing the results we examined the
corner cell instead. Its order of 1.016 is exploratory and cannot reverse this verdict.

The archived measurements were reassessed using the original criterion, without
rerunning the full study. Only the support reactions printed by the solver were
checked individually in that run. The free residual was recomputed from displacements.
New runs also check each printed free component against the recomputed residual.
The regression tests preserve the failed verdict and recompute errors and orders.

The tests require rejection of: a moved node, a shifted solution, scaled stresses, missing
reactions, NaN, a truncated solution, inward pressure, 1% more pressure, the plane-strain
equivalent material, and a two-mesh study. The solver itself must refuse a model missing
either symmetry support.

## Replay on the corrected engine

[The new run](replay.json) repeats all eight levels on the current sources; it is
re-recorded whenever the hashed solver sources change. Every measured physical
quantity is unchanged. The largest gap between a printed free component and its
reconstructed value, divided by the norm of the pressure resultant, is 1.69e-15.
The replay requests one thread (`CATORY_THREADS=1`, `BLOOD_THREADS=1`) and ran on
a shared machine: the wall and CPU times recorded in it are not a performance
measurement. The current replay used Ubuntu clang 21.1.8, Python 3.14.4 and Linux 7.0.0-56.
The replay on sources `a5ae2b19...`, left both variables
unset and is archived as
[`history/le1-replay-a5ae2b19.json`](../history/le1-replay-a5ae2b19.json).
The replay on sources `c1ad589c...`, before the AT2 stability control, is archived as
[`history/le1-replay-c1ad589c.json`](../history/le1-replay-c1ad589c.json). The replay
on sources `bb320ad9...`, before the fused PCG reductions, is archived as
[`history/le1-replay-bb320ad9.json`](../history/le1-replay-bb320ad9.json). The replay
on sources `ceb88fa8...`, before the storage-rounding rule of the J2 solver, is archived as
[`history/le1-replay-ceb88fa8.json`](../history/le1-replay-ceb88fa8.json). The replay
on sources `b0370dd3...`, before the shared translation of the supports was removed, is archived as
[`history/le1-replay-b0370dd3.json`](../history/le1-replay-b0370dd3.json). The replay
on sources `7f408ec4...`, before a translated model that cannot be solved in place was refused, is archived as
[`history/le1-replay-7f408ec4.json`](../history/le1-replay-7f408ec4.json).
The earlier replay on sources `c4380be4...`
is kept privately and is not linked here. The older replay on sources `ab2ec602...` is archived as
[`history/le1-replay-ab2ec602.json`](../history/le1-replay-ab2ec602.json).
The earlier replay on sources `6a928591...` is archived as
[`history/le1-replay-6a928591.json`](../history/le1-replay-6a928591.json). The replay
on sources `4be46a69...` remains archived as
[`history/le1-replay-4be46a69.json`](../history/le1-replay-4be46a69.json). The replay
on sources `12a6dd34...` remains archived as
[`history/le1-replay-12a6dd34.json`](../history/le1-replay-12a6dd34.json).
The final mesh has 1,050,624 free DOFs. The only failed criterion remains the
order of the extrapolated estimate. Reaction residual keys
(`reaction_resultant_error`, `reported_reaction_gap`, `free_reaction_gap`)
measure rounding, not physics: after the single physical reaction conversion of
phase 2 they drift below 1e-12 relative between engine versions, so the test
bounds them by the study's residual limit instead of matching the frozen record
bit for bit. Use the command above to write a separate report without
overwriting either record.

## Historical results

Full data, hardware, versions and source hash: [`results.json`](results.json). The solver
sources are those of commit `f76e8fe`.

| n | dofs | estimate, MPa | error | corner cell, MPa | error | order (corner) | CG iterations | residual (Python) | wall s | CPU s | peak MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 90 | 65.809 | -29.01% | 52.749 | -43.10% |  | 67 | 3.3e-11 | below 0.01 | below 0.01 | 2.4 |
| 8 | 306 | 81.136 | -12.47% | 68.629 | -25.97% |  | 143 | 5.0e-11 | below 0.01 | below 0.01 | 2.4 |
| 16 | 1,122 | 89.012 | -3.98% | 79.419 | -14.33% | 0.56 | 307 | 5.0e-11 | 0.01 | 0.01 | 3.0 |
| 32 | 4,290 | 92.001 | -0.75% | 85.764 | -7.48% | 0.77 | 633 | 5.0e-11 | 0.10 | 0.10 | 4.9 |
| 64 | 16,770 | 92.805 | +0.11% | 89.183 | -3.79% | 0.89 | 1,286 | 5.0e-11 | 0.67 | 0.67 | 12.7 |
| 128 | 66,306 | 92.895 | +0.21% | 90.931 | -1.91% | 0.97 | 2,592 | 6.1e-11 | 6.19 | 6.14 | 38.5 |
| 256 | 263,682 | 92.827 | +0.14% | 91.803 | -0.97% | 1.00 | 5,203 | 1.5e-10 | 52.36 | 52.07 | 142.1 |
| 512 | 1,051,650 | 92.758 | +0.06% | 92.235 | -0.50% | 1.02 | 10,432 | 5.7e-10 | 445.00 | 441.17 | 492.2 |

The Richardson limit of the corner-cell value, `2 v(512) - v(256)`, is 92.666 MPa. It is a
diagnostic that assumes first order, not the reported estimate. It lies within the
rounding of the published value (92.65 to 92.75).

Timings and memory are one run per mesh of the solver process alone (read, solve, write),
default PCG on one thread, on a shared machine with load average 9.0 before and 11.8 after. GNU time resolves
0.01 s. They are not a performance benchmark.

At `n = 256` and `512` the solver residual is above its `1e-10` target and below the `1e-8`
it accepts.

AMD Ryzen 7 3700X, 8 cores and 16 logical CPUs, 30 GiB RAM, Linux 7.0.0-48-generic x86_64,
Python 3.15.3, blood 0.0.22 (#22a8a91f), Homebrew clang 23.1.7, `--opt 2`.

## Limits

- One structured mesh family with uniform spacing. Nothing is claimed for graded,
  unstructured or distorted meshes.
- The arcs are polygons, so the geometry itself is approximated.
- No exact field is available here: the comparison is with one rounded value at one point.
