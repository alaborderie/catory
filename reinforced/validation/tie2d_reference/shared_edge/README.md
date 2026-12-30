# Shared-edge T3 tie

This benchmark checks whether a horizontal bar on an interior mesh edge
contributes exactly once. The 0.8 m by 0.15 m tie has two columns, six
rows, 21 nodes and 24 constant-strain triangles. Each rectangle is split
along the same diagonal, with both diagonal orientations tested. The
0.0003 m² bar follows nodes 9–10–11 at y = 0.075 m. Concrete uses the
uniform smeared net volume and thickness 0.1 m.

The left edge is fixed in x and node 0 is fixed in y. A 40 µm horizontal
displacement drives either all seven right-edge nodes or only the top
three. The full drive supplies an affine check. The partial drive
distinguishes the diagonals through the reaction and local response.

Each interval has two incident triangles. The generator selects the first
in element number order. Forward numbering picks the lower strip. Reversing
the entire triangle list before numbering picks the upper strip. For each
drive and diagonal, the harness compares dense and sparse results for
each numbering and compares both numberings for each solver.

## Reference and acceptance

`reference.py` solves the discrete system with exact rational arithmetic.
Only `solve_case(1, flip, full)` supplies acceptance values. Counts 0 and
2 are mathematical witnesses for omitted and doubled bar contributions.
They serve only to test discrimination. They do not specify valid Blood
inputs or authorize either mutation. The measured reaction must lie
outside both witness tolerance bands. For partial drive it must also be
strictly closer to the correct diagonal's reaction.

The frozen tolerances multiply the scales below. The same observable
tolerances apply to comparisons between solver and numbering variants.

| Quantity | Factor | Scale |
| --- | ---: | --- |
| Driven reaction and each driven nodal x force in increasing y | 1e-10 | 25,200 N |
| Each interval extension from nodal motion and steel length times strain | 1e-10 | 40 µm |
| Stored energy, component sum and half the nodal displacement-force product | 1e-10 | 0.504 J |
| Fixed and prescribed displacement errors | 1e-14 | 40 µm |
| Largest absolute free nodal force component | 1e-11 | larger of absolute driven reaction and 1 N |
| Support balance | 1e-11 | 25,200 N |
| Net forces and moment about the origin | 1e-10 | 25,200 N or 25,200 N·m |

Both steel intervals must remain elastic and dissipation must be zero.
The parser checks row counts, indices, finite values and sparse solver
provenance. Each solved run must exit 0. After the 16 solves, each solver
must refuse three inputs with exit 2, empty stdout and nonempty stderr.

* `omission_gap` leaves the second half of the bar uncovered.
* `double_count_shared_edge` assigns both incident triangles to the first half.
* `undeclared_owner` names the undeclared non-degenerate triangle 9, 10, 12.

Exit 1 fails either expectation. Stop immediately on any disagreement,
preserve the partial report and investigate without a workaround.

## Reproduction

From the repository root on Linux, with the approved binary already built,
run the offline tests and then the matrix.

```sh
bench=reinforced/validation/tie2d_reference/shared_edge
python3 -B -m unittest discover -s "$bench" -p 'test_*.py' &&
python3 -B "$bench/harness.py" \
  --binary reinforced/build/reinforced \
  --lock /tmp/tie2d_shared_edge.lock \
  --min-mem-gib 4 --budget-seconds 45 \
  --raw-dir /tmp/tie2d_shared_edge_raw \
  --out /tmp/tie2d_shared_edge_raw/results.json
```

The tests manufacture stdout from the reference and never launch Blood.
The optional lock uses nonblocking exclusive flock. The memory gate reads
MemAvailable from /proc/meminfo and excludes swap. One deadline covers the
matrix. A timeout or interrupt during communication kills the process group.

Use a fresh directory outside the repository for `--raw-dir`. Each captured
stdout is saved byte for byte, including empty refusal files. The JSON
report records each filename and SHA-256, the binary's repository-relative
name (basename for an external binary), its SHA-256 and per-case outcomes.
Without `--out`, results.json goes in the raw directory or the working
directory if raw capture is disabled. A failed audit leaves completed
records and the failing case in the report.

This fixed mesh checks discrete assembly and ownership. It covers no fan
mesh, spatial convergence study or experimental validation.
