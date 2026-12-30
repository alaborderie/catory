# Lot 6 — Coupled 2D linear tie on the frozen fan mesh

Frozen pre-measurement protocol for qualifying the linear-elastic, non-affine
partial-drive 2D coupled reinforced concrete tie on the `fan.json` isosceles
right-triangle mesh against the [Lot 4](../linear_bounds/README.md) continuum bracket
`[14 605.65, 14 665.05] N` at the 1% accuracy target.

## Frozen candidate & model

- **Frozen mesh**: `data/fan.json`
  (`SHA-256 = 15d0296dc4e5eb85533cafc257c609f579e03d3b034063ea61ce1932029ba7d8`)
- **Counts**: `2 307` nodes (`X = 32768`, `Y = 6144`, grid unit `1/40960 m`),
  `4 419` CCW 45°-45°-90° triangles, `71` unique shared-edge steel intervals
  along `y = 0.075 m` (`smallest owning triangle index`), `14` fixed DOFs
  (`x = 0` `ux`, corner `(0, 0)` `uy`), `23` driven DOFs (`x = 0.8`,
  `y >= 0.10 m`, `ux = 40 µm`), `4 577` free DOFs.
- **Formulation**: `concrete_elastic 30e9 0.2`, `steel 210e9 500e6 2e9`,
  `thickness 0.1`, `net_volume uniform_smeared_net` (`t_net = 0.098 m`),
  `solver sparse_elastic_direct` (default `64 MiB` factor limit unchanged).
- **No trial field to solver**: `ux, uy` stored in `fan.json` are NEVER passed
  to the Blood solver; they are used only in offline analytical tests.

## Frozen verification & decision criteria

1. **Geometric certificate (`geometry_cert.py`)**: verifies SHA-256, node/triangle
   counts, positive determinants, exact total area `0.12 m²`, edge cancellation
   and CCW rectangle boundary winding, 71 shared-edge bar segments with unique
   owners, and 4 577 free DOFs.
2. **Exact rational post-evaluation & path error bound (`exact_eval.py`)**:
   from raw printed Blood displacements `(ux, uy)` (verifying exact supports and
   exact/binary64 drive), assembles exact rational `f = K z` and `Q = zᵀKz / U`,
   computes BFS triangle-path weights `C_p` (exact integer square certification,
   4 577 free DOFs), and forms the certified discrete reaction enclosure
   `[Q − B, Q]` with `B = (Σ C_p |r_p|)² / U`.
3. **Lot 4 two-interval 1% decision protocol**: compares `[Q − B, Q]` (and
   separately the reported Blood reaction) against `[14 605.65, 14 665.05] N`:
   - Conformity (`P >= R >= L`): `hi < L` → `contradiction` (overrides 1%
     proximity); `lo < L <= hi` → `undecided`; `lo >= L` → `pass`.
   - 1% accuracy: `100·lo >= 99·H` and `100·hi <= 101·L` → `pass`;
     `100·hi < 99·L` or `100·lo > 101·H` → `fail`; else `undecided`.
4. **Negative refusal witnesses**: `dense_cap` (exit 2), `factor_limit_1kib`
   (exit 1), `omission_gap` (exit 2), `double_count` (exit 2) — empty stdout,
   non-empty stderr. Stop immediately on any refusal or disagreement without
   retry.

## Offline checks and historical run

### Stage 1 (offline Python only — zero Blood execution)

```sh
fan=reinforced/validation/tie2d_reference/fan
python3 -B -m unittest discover -s "$fan" -p 'test_*.py' -v &&
python3 -B "$fan/harness.py" --dry-run
```

### Historical run (separate authorization required)

The original run used a specific Linux binary and an exclusive lock.
Only the offline checks above are required for checking the archive.
The refined study requires the exact bytes of the archived `results.json`.
Even in `--dry-run`, the harness rejects `--out` paths that point to the
archived `results.json` files for Lots 4, 6 and 7 or to these frozen inputs
under `tie2d_reference/` — `fan/data/fan.json`, `shared_edge/results.json`
and `reference.json`.
Use a fresh external directory. Do not retry failed checks.

```sh
fan=reinforced/validation/tie2d_reference/fan
raw=$(mktemp -d /tmp/tie2d-fan-raw-XXXXXX) || exit 1
python3 -B "$fan/harness.py" --solve \
  --binary reinforced/build/reinforced \
  --lock /tmp/catory-heavy.lock \
  --min-mem-gib 6.0 --budget-seconds 60 \
  --raw-dir "$raw" \
  --out "$raw/replay.json"
```

## Explicit limits

- Single fixed linear-elastic fan mesh (`4 577` free DOFs); no asymptotic
  convergence claim, no continuum stress concentration or plasticity claim, no
  experimental validation, no GPU or 10M DOF claim.
- Raw stdout files are preserved outside the repository (`--raw-dir`) with
  SHA-256 recorded in `results.json`.
