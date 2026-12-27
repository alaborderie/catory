<img src="assets/icon.svg" width="64" height="64" alt="">

# Catory

Catory is a finite element solver under development in Blood. Its first problem is a uniform elastic bar under axial load, clamped at the left end with a force at the right end. The analytical tip displacement is FL/(EA), where F is the applied force, L the length, E Young’s modulus and A the cross-sectional area.

## Development status

This repository publishes milestones as snapshots, with their tests and benchmarks. There is no tagged release. It handles only the uniform 1D bar. Assembly, solution and the equilibrium check are sequential; only the formatting of the output rows can use several threads (see [Threads](#threads)).

## Build and run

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

## Threads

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
make tsan                                         # parallel path under ThreadSanitizer
make clean bar && python3 -I perf/validate_load.py  # loads of +/-1e308 N up to 1e6 elements
```

The tests compare the real binary with the analytical solution. Python 3.9+, standard library only.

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

- Uniform 1D bar, linear elasticity, one end load. No mesh input.
- The element stiffness `E*A*n/L` must be a normal `f64`, and with `n > 1` twice that value too, even if `u` itself would be representable.
- Assembly and solution are sequential. No speedup of the finite element computation exists.
- Measured on Linux only. macOS and Apple Silicon are untested.

## Multicore performance

The one-thread run is the reference for correctness and timing. Multithreading on CPU is a
design requirement; today it covers output formatting only. For parallel assembly and
solution we will report wall time, peak memory, speedup and numerical error across thread
counts on the same hardware, with the two phases measured separately.

## Roadmap

Sparse systems, 2D and 3D mechanics, heat transfer and a Python interface. One million degrees of freedom is a benchmark target: the 1D bar above reaches that size, which says nothing yet about sparse 2D or 3D problems.
