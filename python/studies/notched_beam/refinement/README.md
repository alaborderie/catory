# Ep121 load-step refinement study

Independent scientific lot on base `69bc7ea`. This directory owns only new
files; the solver, the parent study and the calibration/transfer scripts are
unchanged. It reuses the Ep121 direct proof recorded after `ba421d3` and
quantifies the effect of the load-step grid on the force drop and on the
work/energy balance at the last step.

## Frozen protocol and input checks

All runs use the same protocol as the recorded direct control:

- specimen `Ep121`, same mesh (`h = 10 mm`, 3,240 nodes, 6,180 triangles);
- spectral AT2, `Gc = 9.51638246386917 J/m2`, `ell = 10 mm`, `eta = 1e-5`;
- unilateral loading, aligned 20 mm platen, final travel
  `3.084863443309796e-5 m`;
- direct solver, same Newton acceptance criteria, mechanical residual
  `<= 1e-10` and damage residual `<= 1e-9`.

The direct solver was rebuilt clean from `69bc7ea` with
`make -C plane clean plane`:

- binary SHA-256 `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`;
- identical to the binary used for the `ba421d3` direct proof;
- `blood 0.0.22 (#22a8a91f)`.

The calibration of Ep134 and the Ep235/Ep121 transfer were not rerun or
modified. The parameters above are taken unchanged from that earlier lot.

The aggregate script validates every input case instead of relying on a
label. It rejects a changed final travel or doubled course, a truncated
history, `spectral=False`, another mesh (points and cells are hashed) or
another thickness/geometry, modified AT2 parameters, a wrong fraction grid
for the named case, a falsified trapezoidal work or signed `work_gap_J`,
and residual values above the frozen criteria. It recomputes the signed gap
`work_trapezoid_J - elastic_J - fracture_J` and checks its consistency.

## Cases and reproducible commands

The baseline is the 20 equal-step direct proof. Custom fractions are inserted
inside the 0.90--1.00 drop zone while keeping the fractions 0.90, 0.95 and
1.00 of the baseline. The script also contains a 40-step uniform fallback,
which was not needed and was not run.

The historical proofs are kept outside the repository with the `ba421d3`
control (`Ep121-direct.json`, its command record) and the refined 28-step
run (`refined-0.01.json`). The commands below are reconstructed reproducible
forms, not byte-identical copies of the historical invocations: placeholder
paths replace the local archive, work directory and binary path. The
original archive is acquired and verified outside the repository before any
calculation; no download happens in these commands.

For a read-only review, inspect [the archived aggregate](results.json).
For a solver replay from the repository root, replace `ARCHIVE.zip` and
`BASELINE.json` with the verified archive and the preserved 20-step proof.
Choose **one** of the two commands below. Each creates a fresh directory
outside the repository for the simulation and comparison files.

Run the refined case with a shared heavy lock, memory/file bounds and a
generous outer timeout. The per-solve timeout remains the frozen `1500 s`.

```sh
work=$(mktemp -d /tmp/catory-step.XXXXXXXX) || exit 1
export work
flock /tmp/catory-heavy.lock bash -c 'ulimit -c 0 -f 65536 -v 1048576;
  timeout -k 5 3600 env PYTHONPATH=python python3 -I \
  python/studies/notched_beam/refinement/step_refinement.py run \
    --archive ARCHIVE.zip --binary plane/build/plane --out-dir "$work" \
    --baseline BASELINE.json --cases refined-0.01 --timeout 1500'
```

The direct invocation it reconstructs, with the same frozen solver protocol,
is:

```sh
work=$(mktemp -d /tmp/catory-step.XXXXXXXX) || exit 1
export work
flock /tmp/catory-heavy.lock bash -c 'ulimit -c 0 -f 65536 -v 1048576;
  timeout -k 3 1580 env PYTHONPATH=python python3 \
  python/studies/notched_beam/bending_path.py ARCHIVE.zip "$work/refined-0.01.json" \
    --comparison "$work/refined-0.01-cmp.json" --specimen Ep121 \
    --unilateral --align-pad --gc 9.51638246386917 \
    --travel 3.084863443309796e-05 --steps 20 \
    --extra-fractions .91 .92 .93 .94 .96 .97 .98 .99 \
    --timeout 1500 --binary plane/build/plane'
```

To recompute the aggregate without a solve, replace `BASELINE.json` and
`REFINED.json` with the two preserved proofs. After a replay, the new
refined proof is `$work/refined-0.01.json`. The aggregate contains only
simulated scalars and protocol metadata.

```sh
out=$(mktemp -d) || exit 1
python3 -I python/studies/notched_beam/refinement/step_refinement.py summarize \
  --case baseline=BASELINE.json \
  --case refined-0.01=REFINED.json \
  --output "$out/results.json"
```

## Measured quantities

For each case the report records force and CMOD at the peak, at common
fractions 0.5, 0.75, 0.90, 0.95 and 1.00, and at the final step; elastic,
fracture and trapezoidal work energies; the work gap relative to stored
energy (`gap / (elastic_J + fracture_J)`) and relative to trapezoidal work
(`gap / work_trapezoid_J`); the largest force drops with their brackets;
and common-interval diagnostics split at 0.95. It also checks damage
irreversibility node by node, recomputes trapezoidal work, the AT2 fracture
integral and the half-force times travel elastic energy from the raw fields,
and reports the maximum mechanical/damage residuals and force imbalance.

The study separates load-step sensitivity from mesh convergence: all runs
share one mesh. No mesh refinement is performed here, no convergence order
is fitted, and no closed energy balance is claimed.

## Results

Custom fractions were accepted. The refined run completed all 28 steps
(20 baseline fractions plus `.91`, `.92`, `.93`, `.94`, `.96`, `.97`, `.98`,
`.99`) with the rebuilt direct solver. Aggregates are recorded in
`results.json`.

| Quantity | 20 equal steps (baseline) | 28 steps, refined 0.90--1.00 | Change |
| --- | ---: | ---: | ---: |
| Sampled peak force (N) | 2,445.563 at 0.90 | 2,447.103 at 0.91 | +1.540 (+0.063 %) |
| Main force drop bracket | 0.90 to 0.95 | 0.92 to 0.93 | better localized |
| Main drop (N) | 1,158.762 | 1,129.906 | -28.856 |
| Relative main drop | 47.38 % | 46.33 % | -1.05 pp |
| Second drop 0.95 to 0.96 (N) | not sampled | 152.494 (11.84 %) | revealed by grid |
| Force at fraction 0.95 (N) | 1,286.801 | 1,287.999 | +1.198 (+0.093 %) |
| Force at final step (N) | 1,117.715 | 1,117.864 | +0.149 (+0.013 %) |
| CMOD at final step (µm) | 41.489 | 41.490 | +0.0008 |
| Elastic energy at final step (mJ) | 17.240 | 17.242 | +0.0023 |
| Fracture energy at final step (mJ) | 22.742 | 22.754 | +0.0121 |
| Trapezoidal work at final step (mJ) | 41.958 | 41.879 | -0.0786 |
| Work gap at final step (mJ) | 1.976 | 1.883 | -0.0930 |
| Final gap / stored energy | 4.942 % | 4.708 % | -0.234 pp |
| Final gap / trapezoidal work | 4.709 % | 4.496 % | -0.213 pp |

The main drop is localized inside 0.92--0.93 by the refined grid; it is the
same main drop, better localized rather than displaced. The refined grid
also reveals a secondary drop of 152.494 N (11.84 % of the preceding force)
between 0.95 and 0.96.

The balance diagnostics depend on the interval and denominator:

- At the common fraction 0.95, the work gap is 1.854313 mJ in the baseline
  and 1.852265 mJ in the refined run (difference -0.002048 mJ).
- Immediately after the main drop (first post-drop sample in each grid:
  baseline at 0.95, refined at 0.93), the gap is 1.854313 mJ versus
  1.852785 mJ (difference -0.001528 mJ).
- The maximum relative gap over the path is 4.941949 % in the baseline (at
  fraction 1.00) versus 4.946256 % in the refined run (at fraction 0.93)
  when divided by stored energy `elastic_J + fracture_J`. Divided by
  trapezoidal work it is 4.709222 % versus 4.713132 %.
- On the common interval 0.95--1.00, the baseline gap increases by
  0.121562 mJ while the refined gap increases by 0.030656 mJ. That
  difference, 0.090906 mJ, is 97.80 % of the final gap difference
  (0.092954 mJ).

Thus the grid comparison changes the final gap by about 0.21--0.23
percentage points and leaves the balance open near 4.5--4.7 %; about 98 %
of that difference between the two grids is accumulated after 0.95. These
are comparisons between two load-step grids on one mesh, not a causal
attribution and not a claim of convergence or a closed energy balance.

For both runs, damage is nondecreasing node by node, the unilateral platen
carries no tension, maximum mechanical residuals stay below `1e-10`,
maximum damage residuals below `1e-9`, and the largest force imbalance is
below `6e-11 N`. Independent recomputation from the fields matches
trapezoidal work to zero, fracture energy to `<1e-16 J`, signed gaps to
`<1e-15 J`, and half-force times travel elastic energy to `<2e-12 J`.

These two load-step grids share one mesh (`h = 10 mm`), one specimen and
one set of frozen parameters. They do not establish convergence in load
step or in mesh. Mesh convergence and the physical interpretation of the
post-peak branch remain open.

## Tests

The unit tests use synthetic data, cover protocol/grid/mesh/gap mutations,
and require only the Python standard library:

```sh
timeout 60s bash -c 'ulimit -c 0; ulimit -v 1048576;
  python3 -I -m unittest discover \
  -s python/studies/notched_beam/refinement -p "test_*.py" -v'
```

The same rejection checks were also run against the preserved real baseline
and refined JSON proofs; that log stays outside the repository.
