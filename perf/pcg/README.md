# Parallel conjugate gradient

The sparse solve of `plane` and `solid` can run its kernels on several threads. **It is off by
default.** Set `CATORY_THREADS` to opt in.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `CATORY_THREADS` | 1 | requested tasks per kernel, 1 to 4096 |
| `CATORY_PARALLEL_MIN` | 50000 | below this many dofs the solve stays on one thread |
| `CATORY_TIMING` | unset | when set, one `timing ...` line of phases on stderr |

The tasks actually used (`tasks=` in the timing line) are the request, bounded by the number
of 4096-row blocks and by the pool width (`BLOOD_THREADS`, else the CPU count).

`fem.solve` keeps its signature, takes no new effect and runs on one thread. `plane` and
`solid` call `fem.solve_planned`.

## What is split

Matrix-vector product and the three vector updates. The product and the updates of `r` and `p`
go by whole blocks of 4096 rows, so they can start fewer tasks than requested: three for
18,422 rows and four requested tasks. The update of `x` has no reduction and is cut evenly by
rows. The other three passes also take the reductions that read what they write: `p . q` with
the product, `r . D r` and `max |r|` with the update of `r`, and the scaled squares with the
update of `p`. Reductions are summed over those blocks and the block sums are added in order.
So the output is the same, byte for byte, for every thread count. Assembly, the residual
checks, stresses and text output stay sequential.

The sections below were measured before the reductions were folded into these passes.

Two different comparisons:

- **Between task counts** of this engine, the output is identical, byte for byte.
- **Against the witness** (the sequential engine before this change), systems over 4096 dofs
  differ in rounding because of the block sums, and so can the iteration count: 763 against 764
  for the witness at 4,290 dofs, 12,508 against 12,551 at 1,051,650, equal at the five other
  sizes measured (9,506 to 263,682).

Displacements differ by at most 1.1e-11 of their largest value and stresses by 3.9e-9 at
1,051,650 dofs. See `largest_gap_to_witness` in the result files. In `threshold.json` and `ny256.json`
the reaction gap is relative to the largest reaction, which is rounding noise in pure bending, so
it says nothing. `ny512.json` divides by the applied load instead, as the script now does.

## Profile

`perf` is not available on this machine (`perf_event_paranoid=4`), so temporary timers were
put around the kernels of the previous engine. ny=128 (66,306 dofs, 3107 iterations), one run,
load 16, 8.7 s wall:

| Kernel | s |
| --- | ---: |
| matrix-vector product | 6.23 |
| scaled norm | 1.16 |
| dot products | 0.62 |
| vector updates | 0.35 |

Assembly was about 0.06 s of the whole run.

## Measurements

27 December 2026, Ryzen 7 3700X (8 cores, 16 logical CPUs), Linux 7.0.0-48, `blood 0.0.22
(#22a8a91f)`, `--opt 2`. **The machine was loaded by other work the whole time**: one-minute
load 15 to 28 on 16 CPUs. These numbers do not measure scaling on an idle machine. Versions,
hashes, load and samples are in `results/`. The `witness` is the earlier sequential engine.
The public snapshot `a7a374a1475f570667dd0ff5ee97be912d968e2d` has the same
`fem`, `plane/src` and `solid/src` sources as the witness. Rebuilding it here reproduced
the witness binary hash recorded in `results/ny512.json`.

These historical measurements predate integration of the direct solver and its solver selection
code. The integrated engine has since been measured on the same bending case; the current report
is `results/bending-integrated-ny512-t4.json`, below, and earlier integrated runs are archived in
`results/history/`. Use the binary and source hashes in each benchmark report to distinguish builds
when comparing results.

### 263,682 dofs (ny=256), 3 shuffled rounds, `results/ny256.json`

| threads | tasks | solve s | wall s median [min, max] | speedup | CPU s | peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 77.4 | 78.4 [72.3, 80.5] | 1.00 | 69 | 139 |
| 2 | 2 | 79.6 | 81.3 [81.1, 105.6] | 0.97 | 83 | 139 |
| 4 | 4 | 99.5 | 102.2 [94.5, 129.7] | 0.77 | 98 | 135 |
| 8 | 8 | 51.3 | 52.6 [47.4, 84.2] | 1.49 | 142 | 136 |
| 16 | 12* | 61.9 | 63.2 [52.3, 116.0] | 1.24 | 145 | 136 |
| witness | | | 68.6 [60.6, 84.4] | 1.14 | 67 | 139 |

`*` 16 requested, 12 reported: the pool width was below 16 during those runs. At the end of the
session `user.slice` had a CPU quota of 9.92 CPUs, which lowers the default width to 10. When it
started is unknown, so it may have limited the other runs as well. The timing line is the
authority for the tasks used.

4 threads lost time here and 8 gained, with ranges that overlap. The load rose from 17 to 28
during the study. Threads also cost CPU: 8 used twice the CPU time of 1. This is why the
default is 1.

The 1-thread median is above the witness median with overlapping ranges, and the CPU times
are close (69 and 67 s). On ny=128, 9 rounds, both medians were 7.79 s.

### Small systems, 9 rounds, `results/threshold.json`

Speedup of the wall median against 1 thread, threshold disabled.

| dofs | 2 | 4 | 8 |
| ---: | ---: | ---: | ---: |
| 4,290 | 0.91 | 0.91 | 1.00 |
| 9,506 | 0.90 | 0.82 | 0.78 |
| 16,770 | 0.96 | 0.91 | 0.56 |
| 37,442 | 1.13 | 0.95 | 1.12 |
| 66,306 | 1.23 | 1.39 | 1.48 |

No gain up to 16,770 dofs, nothing clear at 37,442. The threshold is 50,000.

### 1,051,650 dofs (ny=512, 1,051,647 free), one run each

`results/ny512.json`, load 11 to 17:

| threads | assembly s | solve s | wall s | speedup | CPU s | peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.51 | 664.9 | 670.0 | 1.00 | 566 | 490 |
| 8 | 1.44 | 455.8 | 461.2 | 1.45 | 1014 | 490 |
| witness | | | 685.6 | 0.98 | 538 | 489 |

One run each on a loaded machine: read it as a completed and verified case, not as a precise
speedup. 1 and 8 threads gave the same bytes. The true relative residual, recomputed by
`bending.py`, is 4.6e-10 (accepted up to 1e-8).

The unchanged checker also passed on ny 256 and 512 with 8 threads
(`results/bending-ny512-t8.json`): observed orders 1.87 in u, 2.00 in the strain part of u and
1.00 in stress, 8 threads, 490 s wall and 490 MiB at ny=512.

### Integrated engine, 1,051,650 dofs (ny=512), four requested threads, one shared run

`results/bending-integrated-ny512-t4.json` records the current one-shot Linux execution of the
integrated engine on ny 256 and 512, with `CATORY_THREADS=4`, `BLOOD_THREADS=4`, `nice -n 10` and
`--repeat 1`. The report records the requested environment only, not the active task count. It is a
single shared run on a loaded machine (one-minute load 1.1 before and 3.5 after), so it does not
measure scaling or speedup.

| ny | free dofs | iterations | wall s | CPU s | peak RSS MiB | true relative residual | L2 u relative | L2 stress relative |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 263,679 | 6,239 | 23.05 | 86.47 | 159.6 | 1.28e-10 | 9.76e-5 | 7.45e-3 |
| 512 | 1,051,647 | 12,508 | 175.25 | 677.74 | 599.8 | 4.63e-10 | 2.68e-5 | 3.73e-3 |

Both levels pass the independent checker (`passed: true`, empty `failures`). At ny=512 the energy
ratio is 0.999986840375002 and the observed orders are 1.87 in u, 2.00 in the strain part of u and
1.00 in stress. The physical metrics and energy match the historical eight-requested-thread run in
`results/bending-ny512-t8.json` exactly; only times, memory and the reported reaction gap differ.
That historical report predates integration and does not record its requested environment. The two
runs are not a speedup comparison: the engines, source hashes and machine loads differ, and each run
is a single sample. Together with the four other refreshed linear plane reports (six-level bending,
LE1, bilayer and thermoelastic), these five reports document elastic non-regression on the current
sources after the J2 correction; they do not validate the J2 plasticity implementation.

The report's source list covers `workspace.blood`, `fem/*.blood` and `plane/src/*.blood` (including
`fem/direct.blood`), and `environment/solver_sources_sha256` (`a5ae2b19745a2a3b...`) equals the hash of those
published files at the measured revision. Its binary hash is `b9d3893672450242...`. Earlier
records on sources `c4380be4...` (binary `505ba9a6...`) are kept privately; their physical
metrics and energy are unchanged. Earlier integrated runs archived in `results/history/` are:
[`bending-integrated-ny512-t4-ab2ec602.json`](results/history/bending-integrated-ny512-t4-ab2ec602.json)
(sources `ab2ec602...`, binary `3adcf122...`, 23.15 s and 182.20 s wall, loads 1.4 and 4.8);
[`bending-integrated-ny512-t4-6a928591.json`](results/history/bending-integrated-ny512-t4-6a928591.json)
(sources `6a928591...`, binary `084ca858...`, 25.64 s and 189.50 s wall, loads 1.9 and 4.8);
[`bending-integrated-ny512-t4-4be46a69.json`](results/history/bending-integrated-ny512-t4-4be46a69.json)
(sources `4be46a69...`, binary `8335398a...`, 23.96 s and 179.07 s wall, loads 3.9 and 3.8);
and
[`bending-integrated-ny512-t4-12a6dd34.json`](results/history/bending-integrated-ny512-t4-12a6dd34.json)
(sources `12a6dd34...`, binary `fcf858a4...`, 25.55 s and 204.89 s wall, loads 5.2 and 5.8).
The earlier historical integrated run is archived as
[`results/history/bending-integrated-ny512-t4-950ad966.json`](results/history/bending-integrated-ny512-t4-950ad966.json):
its 38.39 s and 273.34 s wall times, one-minute loads 12.4 before and 15.3 after, and binary hash
`d0df2bc5...` belong to that archived build (sources `950ad966...`), not to the current report. No
gain is claimed from comparing them: builds, source hashes, loads and single samples differ.

The refreshed `bending-integrated-ny512-t4.json` report (sources `a5ae2b19...`, binary
`b9d38936...`, `175.25 s` wall at `ny=512`) coincided with short off-solver Python checks on the
same host; numerical outputs are unchanged, timings are indicative and non-isolated only, and no
speedup is claimed.

## Reproduce

```sh
# integrated engine, one shared run, four requested threads (as measured)
make -C plane plane
CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10 python3 -I -B plane/validation/bending.py --ny 256 512 --repeat 1 --json perf/pcg/results/bending-integrated-ny512-t4.new.json
# historical benchmarks
make -C plane plane && make -C solid solid
python3 -m unittest discover -s perf/pcg
git worktree add /tmp/catory-witness a7a374a1475f570667dd0ff5ee97be912d968e2d
make -C /tmp/catory-witness/plane plane
W=/tmp/catory-witness/plane/build/plane
python3 -I perf/pcg/bench.py --ny 32 48 64 96 128 --threads 1 2 4 8 --rounds 9 --witness $W --out new-threshold.json
python3 -I perf/pcg/bench.py --ny 256 --rounds 3 --witness $W --out new-ny256.json
CATORY_THREADS=8 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json new-bending.json
python3 -I perf/pcg/bench.py --ny 512 --threads 1 8 --rounds 1 --witness $W --out new-ny512.json
```

Data race check (ThreadSanitizer, run on 9,362 plane and 10,125 solid dofs with 16 requested
threads, 3 tasks, no report):

```sh
cd plane/src && blood build plane.main --opt 2 --tsan -o ../build/plane-tsan
TSAN_OPTIONS=halt_on_error=1 CATORY_THREADS=16 CATORY_PARALLEL_MIN=0 ../build/plane-tsan MODEL >/dev/null
```
