# Benchmark of the 1D bar

Measures the real `./build/bar`, Linux and macOS, Python 3.9+ standard library only.

```sh
make bar
python3 benchmarks/bench.py                      # 1e3, 1e4, 1e5, 1e6 free DOFs, 5 runs each
python3 benchmarks/bench.py --sizes 1000 5000 --repetitions 10 --output /tmp/r.json
python3 -m unittest discover -s benchmarks -v    # verifier and measurement, no solver needed
```

The case is a steel bar, `L=2 m, A=1e-4 m2, E=210 GPa, F=1000 N`. `n` elements give
`n` free DOFs (`n+1` nodes, one clamped). Results go to
`benchmarks/results/<os>-<arch>-<commit>.json` with the machine, OS, versions, commit,
binary hash and commands. A path outside the repository is recorded as
`<external>/name`, and `meta.commit` describes this repository, not another `--binary`:
identify that one by its hash. Each size has one discarded warm-up run. A failed run or check
writes no result file.

## What is measured

| Field | Meaning |
| --- | --- |
| `wall_s` | From spawn to exit of one `bar` process: start, parsing, assembly, solve, the engine's own equilibrium check, text formatting and writing to a temporary file. **Not the solver alone**: nothing here isolates it. |
| `user_s`, `sys_s` | CPU time of that process. |
| `validation_s` | Time of this script to read and check the output. Not part of `wall_s`. |
| `rss_bytes` | Peak resident set of that process from `wait4`, converted to bytes (`ru_maxrss` is KiB on Linux, bytes on macOS). |
| `rss_floor_bytes` | Same figure for `true`. On Linux a child inherits the peak of the small launcher that spawns it, so it cannot read lower than this. `rss_is_upper_bound_only` marks sizes within 20 % of the floor: read them as "at most". |
| `max_u_error` | `max abs(u_i - F x_i / (E A)) / abs(F L / (E A))`, `x_i = i L / n`. |
| `max_x_error` | `max abs(x_i - i L / n) / L`. |
| `max_free_residual` | `max abs(r_i) / abs(F)` over free nodes, `r` as printed by `bar`. |
| `max_free_residual_from_u` | The same residual recomputed from the printed displacements. |
| `reaction_N`, `reaction_error` | Printed reaction at node 0, and `abs(r_0 + F) / abs(F)`. |

A run is rejected if a row is missing or malformed, or if a normalised error exceeds `1e-8`.

The exact displacement is linear in `x`, so two-node elements reproduce it at the nodes
for any `n`. The errors above are floating-point rounding, not discretisation error:
they tend to grow with `n`, and no convergence order can be derived from them.

Times and memory depend on the machine and its load; compare results only with their
`meta` block. No Apple Silicon run has been made yet.
