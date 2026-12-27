# Multithreaded CPU: first kernel

Measured on 27 December 2026. Linux 7.0.0-48 x86_64, Ryzen 7 3700X (8 cores, 16 logical
CPUs), 30 GiB, `blood 0.0.22 (#22a8a91f)`, `--opt 2`.
Engine: the parallel output merged with the large-load fix, commit `f269fe0`. The commit ids
here and in `results/` belong to the private development history; identify builds by the binary
hashes in the JSON files. The speedups are for text output, not for the finite element
computation.

**The machine was loaded by other work throughout** (one-minute load average 12.20 to 32.77 across all samples on 16 logical CPUs).
Spreads are wide and the speedups are what a busy machine gives. They do not measure
scaling on an idle one. Rerun before quoting them.

## Requested and effective threads

`CATORY_THREADS` is the **requested** count. The **effective** count is the `threads=`
value of the timing line: the most blocks of 4096 rows formatted at once, which is the
request bounded by the number of blocks and by the pool width. It is not a count of OS
threads. At 1,000 elements a request for 16 is effectively 1, at 10,000 it is 3, at
20,000 it is 5 and at 49,999 it is 13.

## What the bench imposes

`perf/bench.py` sets `CATORY_PARALLEL_MIN=0` and `CATORY_TIMING=1` for every run of the current
binary, overriding your environment. Every table below that comes from it, including the small
cases, therefore ran with the 50,000-row threshold disabled.

CPU time and peak RSS come from GNU time. Without it the bench reports wall and phase times
only and leaves those two columns empty. The recorded results were produced with GNU time, by
the script whose hash is in each file; the script has changed since.

## Profile and choice

Sequential binary at `271c1e3`, one million elements, rows to `/dev/null`, phase timers
added temporarily (three runs, load 13):

| Phase | ms | Parallel candidate |
| --- | ---: | --- |
| Format rows as text | about 255 | yes, each row depends on its node only |
| Tridiagonal solve | about 42 | no, each step needs the previous one |
| Assembly | about 22 | possible, small gain at best |
| Residual check | about 7 | possible, small gain at best |

The kernel is therefore row formatting (`src/output.blood`). It is output cost, not
assembly or solving, and nothing here speeds up the mechanics.

`blood profile --sample` could not run (`kernel.perf_event_paranoid=4`, no root), hence
the timers. They stay in the program behind `CATORY_TIMING`.

## Design

- Blood primitives used: `std.tasks.PoolTasks` (OS threads), `std.tasks.for_n_bounded`
  (bounded fan-out, results in index order), `std.tasks.Tasks.width()`.
  `par_for_chunks_mut` and `par_map_dynamic` were not needed.
- No shared writes: a task reads `x`, `u`, `reaction` and fills its own buffer. The calling
  thread writes the buffers in node order.
- At most `threads` blocks of 4096 rows exist at once, so memory does not grow with `n`.
- `CATORY_THREADS=1` is the sequential reference. It creates no thread.
- Proof: `tests/test_parallel.py` compares the bytes across thread counts and block
  boundaries. `perf/validate_load.py` does the same for loads of ±1e308 N up to one
  million elements and checks them against the exact solution. `make tsan` reported no
  race (200,000 elements, 16 threads; the ±1e308 load was run under it too).

## One million elements

`fem` is assembly + solve + residual check. It is **sequential at every thread count**.
`format` is the only parallel part. `wall` is the median of the whole process seen from
outside, speedup is against 1 thread. `base` is the build of `1f942cb` (no parallel
output; its `src` and `Makefile` are those of the public snapshot
`958709affccf0e8d10da3d07ba6b2042c28cb1bb`). RSS is the peak from `/usr/bin/time`. 15 rounds in shuffled order, ms.

Rows to `/dev/null`:

| requested | effective | fem (seq) | format | write | wall [min, max] | speedup | RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 91 | 305 | 1 | 413 [378, 506] | 1.00 | 48 |
| 2 | 2 | 95 | 228 | 1 | 345 [293, 497] | 1.20 | 50 |
| 4 | 4 | 99 | 140 | 1 | 282 [230, 597] | 1.47 | 51 |
| 8 | 8 | 94 | 129 | 0 | 250 [189, 303] | 1.65 | 54 |
| 16 | 16 | 95 | 105 | 0 | 219 [193, 287] | 1.89 | 61 |
| base | | | | | 421 [383, 533] | 0.98 | 48 |

Rows to a new file in a temporary directory (ext4 on NVMe, page cache, no fsync):

| requested | effective | fem (seq) | format | write | wall [min, max] | speedup | RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 82 | 277 | 39 | 414 [381, 927] | 1.00 | 48 |
| 2 | 2 | 82 | 179 | 40 | 314 [290, 465] | 1.32 | 49 |
| 4 | 4 | 82 | 103 | 40 | 252 [226, 329] | 1.64 | 50 |
| 8 | 8 | 83 | 84 | 42 | 227 [186, 683] | 1.82 | 54 |
| 16 | 16 | 83 | 74 | 42 | 220 [186, 395] | 1.88 | 61 |
| base | | | | | 420 [380, 616] | 0.98 | 48 |

What limits it: `fem` (about 90 ms) and writing stay serial, so even free formatting
could not take one million elements much below 100 to 130 ms.

## Other sizes

- Up to 10,000 elements: no gain visible. Process start dominates and ranges overlap.
- 20,000: inconclusive. Speedups against 1 thread range from 0.50 to 1.32 between runs.
- 100,000: 1.5 to 1.6 to a file (4 to 16 effective). To `/dev/null` the 15 rounds are
  too noisy to tell (ranges 26 to 163 ms).

## Small cases and the threshold

61 rounds to `/dev/null`, median wall in ms. Requested 8 is effectively 5 at 20,000.

| elements | 1 thread | 4 threads | 8 threads |
| ---: | ---: | ---: | ---: |
| 20,000 | 12.5 | 10.2 | 9.5 |
| 50,000 | 21.5 | 15.0 | 15.0 |
| 100,000 | 44.7 | 33.0 | 28.3 |
| 200,000 | 77.3 | 49.1 | 49.8 |
| 500,000 | 196 | 133 | 109 |

Defaults stay: parallel from 50,000 rows, 4 threads. This run shows a gain already at
20,000, but other runs on the same machine lost time there, so the threshold was not
lowered. Set `CATORY_THREADS=8` or `16` to try more on large meshes.

## Cost on the sequential path

With default settings, rows to `/dev/null`, 300 alternated runs each (not saved), the new
binary was slower than `1f942cb` by a median paired 0.04 to 0.1 ms at 1,000 elements and
0.3 ms at 10,000. The binary is also larger.

`perf/bench.py` sets `CATORY_TIMING=1` for the new binary only (base has no timing). In a
second alternated run this alone added about 1 ms of process time. So **`base` rows are
biased by about 1 ms in the base's favour**: visible at small sizes, as in
`base-small.json` (3.4 against 2.4 ms at 1,000, 7.4 against 6.1 ms at 10,000), and
negligible at one million. Comparisons between thread counts all carry it equally.

## Reproduce

Run from a clean checkout. The script never takes a path for the rows, and `--out`
refuses to replace a file, so use a new name.

```sh
make bar
python3 -I perf/validate_load.py
python3 -I perf/bench.py --rounds 15 --out perf/results/new-devnull.json
python3 -I perf/bench.py --rounds 15 --sink file --out perf/results/new-file.json
python3 -I perf/bench.py --sizes 20000 50000 100000 200000 500000 --threads 1 4 8 --rounds 61
python3 -I perf/bench.py --sizes 1000 10000 20000 --threads 1 --rounds 200 --base /path/to/base/bar
python3 benchmarks/bench.py --output perf/results/new-end-to-end.json
```

The default sizes are 1,000 to 1,000,000 and the default requests 1, 2, 4, 8 and the CPU
count. For `base`, pass another build with `--base /path/to/bar --base-label <name>`. The recorded
base is the last sequential engine, `1f942cb` of the private history. Its sources and Makefile
are available in [public snapshot 958709a](https://github.com/alaborderie/catory/tree/958709affccf0e8d10da3d07ba6b2042c28cb1bb). Raw samples, load per run, commit and binary
hashes are in `results/`. `end-to-end.json` is `benchmarks/bench.py`: default settings,
output to a temporary file, and every row checked against the analytic solution.

## For 2D

- Assembly: give each task its own rows (node-wise gather), or colour the elements. Never
  let two tasks add into the same entry.
- Solver: the 1D elimination does not carry over. Start with a sparse iterative solver,
  where matrix-vector products and vector updates split by rows. Sum dot products over
  fixed-size blocks, then add the block sums in order, so results do not depend on the
  thread count.
- Keep a sequential reference and a threshold for each kernel. Measure the cost of a
  fan-out inside an iteration loop before choosing a grain. None of this is measured yet.
- Output: large 2D results will want a binary or visualisation format; decide that before
  optimising text further.
