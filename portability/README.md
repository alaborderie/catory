# Portability bench: Linux and macOS

One command builds the four Catory programs with your Blood compiler, solves one
analytical case with each, checks every run and writes a report.

**Status: run on Linux x86-64 only. It has never run on macOS or Apple Silicon.** The
macOS code paths (RSS units, Rosetta detection, `sysctl` hardware data, Mach-O headers)
are unit tested with simulated answers, not on a Mac.

## Requirements

| | Linux | macOS on Apple Silicon |
| --- | --- | --- |
| Python | 3.9+, standard library only | same |
| Blood | 0.0.22 is the version used here | same |
| C toolchain | Clang 16+ and `make` | Xcode Command Line Tools: `xcode-select --install` |
| System | x86-64 with glibc (see Limits for arm64) | macOS 15+, the minimum Blood states |

Git is optional; without it the report has no commit id, only a hash of the sources.

Blood is installed from <https://github.com/anomalyco/blood>; follow its instructions.
The bench looks for the compiler in `$BLOOD`, `~/.local/bin/blood`, `~/.blood/bin/blood`,
then `PATH`, and for Clang in `$BLOOD_CC`, then `PATH`.

## Run

From the repository root:

```sh
python3 -I portability/run.py --out my-report.json
python3 -m unittest discover -s portability -v     # tests of the bench itself
```

| Option | Meaning |
| --- | --- |
| `--out FILE` | JSON report. The file must not exist, so an old report cannot pass for a new one |
| `--repeat N` | measured runs per case, default 5, after one discarded warm-up |
| `--only NAME` | `bar`, `plane`, `solid` or `thermal`, repeatable; the report is marked partial |
| `--timeout S` | limit per solver run, default 300 s |

| Exit status | Meaning |
| ---: | --- |
| 0 | every selected case built, ran and passed verification |
| 1 | a build, a run or a check failed; the case has a reason and no timing |
| 2 | bad usage |
| 3 | a dependency is missing or the system is not supported; nothing is built or written |

The bench rebuilds through the existing `make` targets and deletes each binary first, so
it measures what it has just compiled. It writes only to the `build/` directories, a
temporary directory, `--out`, and Blood's and Python's own caches.

## Cases and checks

| Program | Case | Size (DOFs) |
| --- | --- | ---: |
| `bar` | steel bar, end load, `u = F x / (E A)` | 1,000,001 |
| `plane` | uniaxial tension of a 2 m x 1 m plate, T3 | 16,770 |
| `solid` | uniaxial tension of a 2 m x 1 m x 1 m block, T4 | 28,611 |
| `thermal` | 1D conduction in a 3D block, imposed flux, T4 | 30,625 |

The exact solution of each case is linear, which these elements represent exactly. Every
run, warm-up included, must pass:

- exit status 0;
- exactly one record per node and element, in order, finite, at the coordinates sent;
- displacement or temperature, stress or flux, free residual, each support reaction or heat flow,
  and overall balance within `1e-6`, normalised (`1e-8` for the bar, the bound of
  [`../benchmarks`](../benchmarks/README.md), whose checker is reused).

Expected values are computed from the formulas, not from the solver's `#` diagnostic
lines. This is a correctness check of each build on a machine. It is **not** a
convergence study, and it says nothing about hard problems (bending, distortion,
`nu` near 0.5).

## What the report contains

- **`wall_s`**: the whole solver process, from spawn to exit: start, reading the model,
  assembly, solution and writing text. Phases are not separated.
- **`user_s`, `sys_s`**: CPU time of that process, over all its threads.
- **`rss_bytes`**: peak resident memory of that one process, from `wait4`. `ru_maxrss` is
  in KiB on Linux and in bytes on macOS; both are converted to bytes. A small process
  cannot be told apart from the Python launcher that starts it: when the value is at
  that floor, `rss_is_upper_bound` is true.
- **`system`, `binary`**: machine, and the architectures read from the binary's header.
  `execution` is `native`, `translated` or `unknown`. Universal binaries are marked `unknown`
  because the header alone cannot identify the slice that ran. On macOS the hardware comes from
  `hw.optional.arm64` and `sysctl.proc_translated`, so an x86-64 build under Rosetta 2
  is marked `translated`. Do not publish translated timings as Apple Silicon results.
- **`versions`**: commit, hash of the solver sources and of the script, Blood, Clang,
  Python. Binary hashes and sizes are under each case.
- **`solver_environment`**: numeric values of `CATORY_THREADS`, `CATORY_PARALLEL_MIN` and
  `BLOOD_THREADS`. For `BLOOD_CC`, `CATORY_TIMING` and nonnumeric settings only the
  presence of the setting is recorded. Other environment variables are omitted.
- **`load_average`** before and after.

Directories and the host name are removed from the report. Read it before publishing.

## Threads

The solver inherits the environment. The bar uses parallel text output by default.
Plane and solid use one PCG task by default. Both test meshes are below the default
50,000 DOF threshold. To exercise parallel PCG on them, run

```sh
CATORY_THREADS=2 BLOOD_THREADS=2 CATORY_PARALLEL_MIN=0 python3 -I portability/run.py --only plane --only solid --out parallel.json
```

Assembly and thermal solves remain sequential. Each repetition is checked independently.
The report flags differences in the measured outputs with `outputs_identical: false`.

## Integrated solver check on Linux

[The integrated solver report](results/linux-x86_64-integrated.json) covers all four
programs on Linux x86-64. Each program produced identical output in both measured
runs after warm-up. The largest individual support error across the plate, block
and heat cases was 2.79e-13 relative to the applied load or heat flow.
These short runs check correctness on a shared machine. To repeat the check, run

```sh
python3 -I portability/run.py --repeat 2 --out integrated.json
```

## Historical Linux run

This run predates parallel PCG integration and the checks on individual support reactions.
It used the earlier global balance check. Rerun the four-program command in the Run section
for results under the stricter checks.

[`results/linux-x86_64.json`](results/linux-x86_64.json): Ryzen 7 3700X (8 cores, 16
logical CPUs), 30 GiB, Linux 7.0.0-48 x86-64, glibc 2.43, `blood 0.0.22`, Clang 23.1.7,
Python 3.15.3, native. All four cases verified. Medians of 5 runs:

| Program | DOFs | Wall s (min to max) | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| `bar` | 1,000,001 | 0.35 (0.25 to 0.64) | 50.7 |
| `plane` | 16,770 | 1.01 (0.81 to 1.11) | 12.1 |
| `solid` | 28,611 | 1.92 (1.67 to 2.19) | 41.8 |
| `thermal` | 30,625 | 1.44 (1.15 to 1.57) | 63.2 |

**These times are not a performance reference.** The machine was shared and loaded
(1-minute load average 8.8 before and 15.2 after, on 16 logical CPUs), nothing was
pinned or profiled, and wall time exceeds CPU time in the three finite element cases.
Do not compare them with a run on another machine to rank the machines.

## Limits

- No macOS measurement exists.
- Linux emulation of a whole userland (a container for another architecture, for
  instance) is not detected: `native` there only means that the binary matches the
  machine the system reports.
- Linux arm64 is accepted by the script and untested.
- Windows is not supported.
- Python 3.9 is the stated minimum; this run used 3.15.
