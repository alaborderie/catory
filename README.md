<img src="assets/icon.svg" width="64" height="64" alt="">

# Catory

Catory is a finite element solver under development in Blood. Its first problem is a uniform elastic bar under axial load, clamped at the left end with a force at the right end. The analytical tip displacement is FL/(EA), where F is the applied force, L the length, E Young’s modulus and A the cross-sectional area.

## Development status

This repository publishes milestones as snapshots, with their tests and benchmarks. There is no tagged release. It has four programs: the uniform 1D bar, 2D plane-stress elasticity with linear triangles ([plane](plane/README.md)), 3D isotropic elasticity with linear tetrahedra ([solid](solid/README.md)) and steady heat conduction with triangles or tetrahedra ([thermal](thermal/README.md)). The last three share the engine in `fem/`. A [Python package](python/README.md) builds models for those three, runs them and exports VTU files. Assembly and solution are sequential everywhere; only the formatting of the bar's output rows can use several threads (see [Threads](#threads)).

Milestones so far: the sequential 1D bar, parallel formatting of its output, then 2D and 3D mechanics, then heat conduction and the Python package. The sections on the bar below, including its measurements, are unchanged records of the first two.

## Build and run

### 1D bar

Needs Blood at `~/.local/bin/blood` (override with `make bar BLOOD=/path/to/blood`) and Clang.

```sh
make bar
./build/bar L_m A_m2 E_Pa F_N n
./examples/steel.sh
```

All arguments are SI decimals, scientific notation accepted. `L`, `A` and `E` must be
positive, `F` is signed (positive pulls), `n` is the element count, from 1 to 1000000.
A non-zero value below the smallest normal `f64` (about 2.23e-308) is rejected, because it
cannot be read with full precision.

Output is one line per node, without header: `index x_m u_m reaction_N`, index from 0.
The last column is `K u - f`: the support reaction at node 0, and the force residual
(zero up to rounding) at the free nodes.

Exit status is 0 on success, 2 for rejected input, 1 when the solve or the output fails
(values outside the `f64` range, or equilibrium not met within `1e-8 |F|`).
A diagnostic goes to stderr. Rejected input and failed solves write nothing to stdout.

If the reader closes the pipe early, as in `./build/bar 1 1 1 1 100000 | head -1`, the
program is ended by SIGPIPE (shell status 141) without a diagnostic. A write error such as
a full device exits 1 with a diagnostic, and stdout may then hold partial data.

## 2D and 3D mechanics

Run from the repository root. `workspace.blood` links the `fem`, `plane` and `solid`
packages. Same requirements as the bar.

```sh
make -C plane plane      # plane/build/plane
make -C solid solid      # solid/build/solid
./plane/build/plane plane/examples/cantilever.txt
./solid/build/solid solid/examples/block.txt
./plane/build/plane MODEL_FILE > results.txt
./solid/build/solid MODEL_FILE > results.txt
```

Model and output formats, method and limits: [plane/README.md](plane/README.md) and
[solid/README.md](solid/README.md). Only the plane solver has a convergence study
([pure bending](plane/README.md#validation-pure-bending)); the solid solver has none.

## Heat conduction

```sh
make -C thermal thermal  # thermal/build/thermal
./thermal/build/thermal thermal/examples/plate.txt
```

Model and output formats, flux sign, method and limits: [thermal/README.md](thermal/README.md).

## Python

Python 3.9+, standard library only. The package runs the solvers built above and writes
`.vtu` files for ParaView. From the repository root, without installing:

```sh
make -C plane plane && make -C solid solid && make -C thermal thermal
PYTHONPATH=python python3 python/examples/plane_cantilever.py beam.vtu
PYTHONPATH=python python3 python/examples/solid_tension.py block.vtu
PYTHONPATH=python python3 python/examples/thermal_plate.py plate.vtu
```

Installation and API: [python/README.md](python/README.md).

## Threads

These settings apply to the 1D bar only.

Formatting the rows is the dominant cost of a large run and can use several threads. It is
output work: the finite element computation is not parallel and does not get faster.
The output bytes are the same for every setting.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CATORY_THREADS` | 4 | 1 to 4096; 1 is sequential. Capped by the Blood pool width (`BLOOD_THREADS`, else the CPUs) |
| `CATORY_PARALLEL_MIN` | 50000 | Outputs with fewer rows stay sequential; 0 to 2^64-1 |
| `BLOOD_THREADS` | CPU count | Width of the Blood thread pool |
| `CATORY_TIMING` | unset | When set, one line of phase times and threads used on stderr |

Invalid values of `CATORY_THREADS` or `CATORY_PARALLEL_MIN` cause exit status 2.
The Blood runtime handles `BLOOD_THREADS` separately. With Blood 0.0.22,
`foo` and `0` did not cause an input error.

### Limits of parallel formatting

- Work is split in blocks of 4096 rows, so a small output uses fewer threads than requested.
- Speedups were measured only on a heavily loaded machine. Gains on small meshes are absent
  or inconclusive. Do not read them as scaling results.
- `make tsan` runs one large case under ThreadSanitizer. It is not a proof of absence of races.

Method, raw results and load are in [perf/README.md](perf/README.md). `perf/bench.py` forces
`CATORY_PARALLEL_MIN=0`, so its figures do not reflect the default threshold.

## Checks

```sh
make check                                        # type check and lint
make bar && python3 -m unittest discover -s tests -v
python3 -m unittest discover -s benchmarks -v
make -C plane check test                          # 2D
make -C solid check test                          # 3D
(cd plane && python3 -m unittest discover -s validation -v)  # bending checker, after the 2D build
make -C thermal check test                        # heat conduction
(cd python && python3 -m unittest discover -s tests -v)  # after the three builds above
make tsan                                         # parallel path under ThreadSanitizer
make clean bar && python3 -I perf/validate_load.py  # loads of +/-1e308 N up to 1e6 elements
```

The tests run the real binaries and compare them with analytical solutions or with values recomputed in Python. Python 3.9+, standard library only. The bending checker also needs Linux and GNU `/usr/bin/time`.

## Measurements

### Historical: serial solver, commit `318f9fc`

These figures predate the parallel formatting. They are not measurements of the current binary.
End to end on `./build/bar`, 27 December 2026: steel bar, `L=2 m`, `A=1e-4 m2`, `E=210 GPa`, `F=1000 N`. Five runs per size after one discarded warm-up.

| Free DOFs | Wall time, median (min to max) | Peak memory | Max `u` error | Max free residual | Reaction error |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 3.0 ms (2.7 to 3.6) | at most 11.4 MiB | 3.7e-15 | 1.4e-13 | 0 |
| 10,000 | 6.3 ms (5.7 to 6.7) | at most 11.4 MiB | 4.0e-14 | 1.4e-12 | 0 |
| 100,000 | 41.6 ms (37.3 to 44.6) | at most 11.4 MiB | 9.5e-15 | 1.4e-11 | 0 |
| 1,000,000 | 759 ms (757 to 863) | 47.7 MiB | 2.5e-12 | 1.4e-10 | 1.1e-16 |

Errors and residuals are normalised, as defined in [benchmarks/README.md](benchmarks/README.md). The raw figures are in [linux-x86_64-318f9fc.json](benchmarks/results/linux-x86_64-318f9fc.json). Its commit id belongs to the private development history; the solver sources and `Makefile` did not change between that commit and the preparation of this text. To reproduce, build the solver sources of that time; `python3 benchmarks/bench.py` on the current tree measures the current binary.

Environment: Linux 7.0.0-48 x86_64, Ryzen 7 3700X (8 cores, 16 threads), 30 GiB, `blood 0.0.22`, clang 23.1.7, Python 3.15.3.

Read these numbers with care:

- The machine was loaded by other processes (load average 11.5 to 14 on 16 threads, not recorded in the JSON). The times are not a reference. An earlier series the same day, before a numerical fix, had a 490 ms median at one million DOFs with one run at 3.6 s. The difference is unexplained: the load was not controlled.
- Times cover the whole process, including text output. Assembly and solution are not separated, and nothing was profiled.
- Below one million DOFs, memory is at the floor of the measuring launcher, so it is an upper bound.
- No convergence order: linear elements are exact at the nodes here, so the errors are rounding only.

### Parallel output formatting, 27 December 2026

One million elements, rows to `/dev/null`, median of 15 rounds, loaded machine (load average
28.94 to 32.77 on 16 logical CPUs): 413 ms with 1 thread, 282 ms with 4, 219 ms with 16. The
sequential finite element part stays near 90 ms at every thread count. See
[perf/README.md](perf/README.md).

## Limitations

- Linear elasticity only. Meshes are written by hand or by a script in the text format of each program; no mesher and no mesh import.
- 2D mechanics is plane stress only; no body forces or thermal loads in 2D or 3D. See each README.
- Heat conduction is steady and isotropic, with one material, and is not coupled to the mechanics.

The points below concern the 1D bar.

- Uniform 1D bar, one end load. No mesh input.
- The element stiffness `E*A*n/L` must be a normal `f64`, and with `n > 1` twice that value too, even if `u` itself would be representable.
- Assembly and solution are sequential. No speedup of the finite element computation exists.
- Measured on Linux only. macOS and Apple Silicon are untested.

## Multicore performance

The one-thread run is the reference for correctness and timing. Multithreading on CPU is a
design requirement; today it covers output formatting only. For parallel assembly and
solution we will report wall time, peak memory, speedup and numerical error across thread
counts on the same hardware, with the two phases measured separately.

## Roadmap

General meshing and mesh import; the Python package only generates rectangles and boxes. One million degrees of freedom is a benchmark target: the 1D bar above reaches that size, which says nothing about sparse 2D or 3D problems; no published run solves a 2D or 3D model of that size.
