# Lot 7: Nested 1-to-4 Red Refinement of the Linear-Elastic Fan Mesh

Pre-registered verification protocol for a single global 1-to-4 red refinement of the frozen Lot 6 linear-elastic coupled 2D reinforced concrete tie fan mesh (`reinforced/validation/tie2d_reference/fan/data/fan.json`, SHA-256 `15d0296dc4e5eb85533cafc257c609f579e03d3b034063ea61ce1932029ba7d8`).

## Scope and frozen model

- **Geometry**: global 1-to-4 red refinement on exact integer coordinates with grid unit `1/81920 m` (`X = 65536`, `Y = 12288`, `0.8 m x 0.15 m`), preserving the `2307` coarse nodes `0..2306` and inserting shared edge midpoints `(a,b), (b,c), (c,a)` in order.
- **Refined mesh counts**: `9032` nodes, `17676` T3 isosceles right triangles, `142` shared-edge steel bar segments along `y = 0.075 m` (`143` bar nodes), `17993` free DOFs (`25` fixed `x`, `1` fixed `y`, `45` driven `x` on `x = 0.8 m, y >= 0.10 m`).
- **Model (identical to Lots 2–6)**: linear-elastic plane-stress concrete (`Ec = 30 GPa`, `nu = 0.2`, `thickness = 0.1 m`, `net_volume uniform_smeared_net`, `t_net = 0.098 m`), embedded steel bar (`Es = 210 GPa`, `fy = 500 MPa`, `Hs = 2 GPa`, `As = 3e-4 m^2`), imposed right-edge displacement `U = 4e-5 m` on `y >= 2H/3`.
- **Solver**: existing Blood binary `reinforced/build/reinforced` (SHA-256 `e1b8d784180af538cc2ea570533b75bba30a09fd761baeecd3eb14d7008f94c2`, zero rebuild) with `solver sparse_elastic_direct` and unchanged `64 MiB` LDLt factor cap. No trial or witness displacement field is ever passed to the Blood solver.
- **Provenance reuse**: Lot 6 (`../fan/results.json`, SHA-256 `bafb81fd...`, enclosure `[14701.740163, 14701.740164] N`) and Lot 4 (`../linear_bounds/results.json`, SHA-256 `4dae4238...`, bracket `[14605.65, 14665.05] N`) are verified by SHA-256 without re-running them.

## Frozen acceptance criteria

1. **Geometry & nesting**: exact 1-to-4 red refinement, positive determinants, isosceles right triangles, closed CCW boundary, contiguous `142`-segment shared-edge bar, `9032 <= 100000` (`COUPLED_SPARSE_MAX_NODES`).
2. **Pre-solve energy witness** (optional `--lot6-raw-stdout`, SHA-256 `867398978527185a...`): exact rational prolongation + one free non-bar gradient step verified both via quadratic form and independently via orthogonal-legs energy sum (`<= 14668.460957 N`, gain `>= 33.279206 N` below Lot 6 lower bound).
3. **Mechanical & direct reaction audit**:
   - Direct nodal-force sums match global `reaction_driven_x`, `reaction_fixed_x`, `reaction_fixed_y` within `1e-10 * 25200 N`.
   - Printed relative free residual `<= 1e-11`, support balance `<= 1e-11 * 25200 N`, global `sum_fx`, `sum_fy`, `sum_mz` within `1e-10` scales, work-energy mismatch `<= 1e-10 * 0.504 J`, zero damage/dissipation, all `142` steel segments strictly `elastic` (`< 500 MPa`).
4. **Exact rational algebraic enclosure**: `[Q - B, Q]` computed from raw printed displacements using certified BFS triangle-path weights over all `17993` free DOFs; Blood reported reaction compatible within `1 mN` tolerance (gap `blood_minus_Q_N` recorded explicitly).
5. **Nested gain & Lot 4 1% decision**: strict decrease below Lot 6 lower bound (`hi_refined < 14701.740163 N`), `lo_refined <= witness_upper_N` when witness is supplied, and two-interval 1% decision against Lot 4 `[14605.65, 14665.05] N` (any `conformity == "contradiction"` aborts immediately).
6. **Negative refusal controls (4/4)**: `dense_cap` (exit 2), `factor_limit_1kib` (exit 1, also records actual Blood LDLt factor byte size vs `64 MiB`), `omission_gap` (exit 2), `double_count` (exit 2), all with empty stdout and nonempty stderr.

## Reproduction commands

### Offline checks without external files

Run these commands from the repository root in separate processes.
The dry run checks geometry and provenance without reconstructing the
optional energy witness from the original coarse run.
Even in `--dry-run`, the harness rejects `--out` paths that point to the
archived `results.json` files for Lots 4, 6 and 7 or to these frozen inputs
under `tie2d_reference/` — `fan/data/fan.json`, `shared_edge/results.json`
and `reference.json`.

```bash
fan=reinforced/validation/tie2d_reference/fan_refined
python3 -I -B -m unittest discover -s "$fan" -v &&
python3 -I -B "$fan/harness.py" --dry-run
```

### Historical protocol with archived coarse output

The original raw stdout is not distributed. The commands below require
the exact original file. A new measurement cannot replace that input.
The solve also requires separate authorization, the approved Linux binary
and the exclusive lock. Use a fresh external directory for new results.

### Stage 1 (offline Python only, zero Blood calls)

```bash
timeout --foreground 180s python3 -B -m unittest discover \
  -s reinforced/validation/tie2d_reference/fan_refined -p "test_*.py" -v </dev/null

timeout --foreground 90s python3 -B \
  reinforced/validation/tie2d_reference/fan_refined/harness.py \
  --dry-run --lot6-raw-stdout /path/to/fan_sparse_elastic_direct.stdout </dev/null
```

### Stage 2 (single authorized sparse Blood solve + 4 refusals under exclusive lock)

```bash
RAW_DIR="$(mktemp -d /tmp/tie2d-fan-refined-raw-XXXXXX)" || exit 1
timeout --foreground 100s python3 -B \
  reinforced/validation/tie2d_reference/fan_refined/harness.py \
  --solve \
  --binary reinforced/build/reinforced \
  --lot6-raw-stdout /path/to/fan_sparse_elastic_direct.stdout \
  --lock /tmp/catory-heavy.lock \
  --min-mem-gib 6.0 \
  --budget-seconds 90 \
  --raw-dir "$RAW_DIR" \
  --out "$RAW_DIR/replay.json" </dev/null
```

## Explicit limits

- This study compares two nested linear-elastic meshes (`Lot 6` and its 1-to-4 red refinement `Lot 7`). It is **not** an independent mesh family and makes **no** claim of asymptotic convergence order.
- No experimental validation, no Mazars concrete damage, no continuum steel yielding, no GPU, and no 10M DOF claim.
