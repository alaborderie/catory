# 3D traction at one million free dofs

`solid` solved a connected T4 cube under a surface load with **1,014,300 free dofs** with the
parallel conjugate gradient, and an independent checker accepted the output.

## Case

Cube of side 1 m, `E = 210 GPa`, `nu = 0.3`, `n` cells per side, six tetrahedra per cell.
Interior nodes are moved at random by up to 0.1 cell on each coordinate (fixed seed), so the
mesh is not a regular stencil. Traction of 100 MPa on the face x=L, as consistent nodal
forces. Symmetry planes hold ux at x=0, uy at y=0 and uz at z=0, all at zero. No displacement
is imposed to a non-zero value, so the whole response comes from the load.

Exact solution: `u = sigma/E (x, -nu y, -nu z)`, `sxx = sigma`, the other stresses zero, and a
support reaction of -100 MN on x=0.

`n = 69` is the largest mesh of this kind that `solid` reads: 1,971,054 elements, limit 2,000,000.

## Run

```sh
make -C solid solid
python3 -m unittest discover -s solid/validation/scale3d     # 22 tests, seconds
python3 -I solid/validation/scale3d/bench.py --out new.json  # current sources, including a ZIP without Git
```

One mesh by hand:

```sh
cd solid/validation/scale3d
python3 -I tension.py generate 69 /var/tmp/m.txt
CATORY_THREADS=8 CATORY_TIMING=1 ../../build/solid /var/tmp/m.txt > /var/tmp/o.txt
python3 -I tension.py verify /var/tmp/m.txt /var/tmp/o.txt
```

The ladder needs Linux, `systemd-run --user`, GNU time, and at `n = 69` about 1.4 GiB of memory
for the solver and 500 MB of temporary disk. It predicts memory, time and disk from the previous
mesh and stops if less than twice the predicted memory plus 2 GiB is available. Each process has
a hard memory cap without swap.

The first mesh of a run has no prediction and a 1 GiB cap, so `--cells 69` alone does not fit.
Run it after smaller meshes. `bench.py` refuses to overwrite an existing `--out` file.

The command above measures the current build. To reproduce the engine and checker
used for `ladder-797eff4.json`, use the [3faf77e snapshot](https://github.com/alaborderie/catory/tree/3faf77efce4afc03f634ad7bb40cd5ea1dff1643).
In a full Git checkout at that snapshot, append `--engine-commit 797eff4` to check the
historical engine. This check is expected to fail on later versions that changed the
summation of nodal loads.

With `--engine-commit`, the run is refused unless Git shows that the engine files
(`fem`, `solid/src`, `solid/Makefile`, `workspace.blood`) are exactly those of that revision.
Without a Git checkout, `commit` and `solver_sources_modified` are `null`, which means unknown.
`engine_sources_sha256` identifies the engine files in both cases. It does not prove that
`--binary` was built from them; build it with `make` just before the run.

## What the checker checks

`tension.py verify` reads only the model and the output, line by line, and shares no code with
the solver. It refuses any line it does not expect in either file, any number that is not
finite, and element ids out of order. It compares the von Mises stress, the declared residual,
degree-of-freedom counts and resultants with its own values. Iteration counts are reported
by the solver and cannot be reconstructed from the final fields.
It keeps values per node and none per element, so its memory is bounded by the node
count (69 MiB at one million dofs). It rebuilds the internal forces `K u` element by element from
the printed displacements, and rejects the run if any of these fails:

| Figure | Limit | At n = 69 |
| --- | ---: | ---: |
| `||K u - f|| / ||f||` on free dofs | 1e-8 | 5.0e-11 |
| largest displacement error / largest exact | 1e-6 | 9.3e-12 |
| relative Euclidean norm of nodal displacement errors | reported | 6.4e-12 |
| largest stress error / sigma | 1e-5 | 4.1e-11 |
| printed stress (with von Mises) against stress of printed u | 1e-7 | 3.7e-14 |
| printed reaction against `K u - f` | 1e-7 | 2.2e-13 |
| support reaction against the traction, per node | 1e-5 | 3.8e-11 |
| resultant of loads and reactions / (sigma L²) | 1e-7 | 6.0e-12 |
| their moment / (sigma L³) | 1e-7 | 3.9e-12 |

The JSON key `displacement_l2`, kept for compatibility, is the Euclidean norm of the nodal
displacement errors divided by that of the exact nodal displacements. It is not integrated over
element volumes, so it is not the continuous L2 norm.

The residual the solver declares must be at most 1e-8 and within 1 % (plus 1e-12) of the
recomputed one. The cube side and the material must be those of the case.

It also requires a connected mesh, every node used, supports exactly on the three symmetry
planes at zero, a non-zero load equal to the traction integral, volumes summing to L³, and dof
counts equal to the solver's. The tests show that it rejects a changed displacement, reaction,
stress or support value, truncated or extra output, an imposed non-zero displacement, an extra
support, a zero load and a wrong load. They also check that the solver refuses a missing support.

## Measurements

Two files, same format:

- [results/ladder.json](results/ladder.json), the historical run, unchanged. Its `source.commit`
  is from before publication and it was checked by the earlier, weaker checker.
- [results/ladder-797eff4.json](results/ladder-797eff4.json), run again with this checker on the
  engine of public commit `797eff4`. It adds `declared_residual` to the figures, and
  `engine_matches_commit` and `engine_sources_sha256` to the source. Its checker hash refers
  to `tension.py` in public commit `3faf77e`. Only the module documentation has since changed.

### Run on the engine of 797eff4

Same machine and tools, one run per line, one-minute load 10 to 16. The binary, the models and
the outputs have the same SHA-256 as in the historical run, at all six sizes.
The checker's figures are equal too, except `stress_exact` at n = 24, 32 and 48, which now
includes von Mises (at most 8.2e-11).

| n | free dofs | tasks | solve s | solver total s | CPU s | solver peak MiB | check s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 345,744 | 8 | 14.8 | 20.4 | 85 | 511 | 57 |
| 48 | 345,744 | 1 | 34.3 | 39.2 | 39 | 511 | |
| 69 | 1,014,300 | 8 | 75.6 | 92.0 | 502 | 1407 | 166 |
| 69 | 1,014,300 | 1 | 138.8 | 154.9 | 155 | 1407 | |

The times differ from the historical ones with identical work, so they reflect the machine's
load and are not a speed change of the solver.

### Historical run

27 December 2026, Ryzen 7 3700X (8 cores, 16 logical CPUs), 30.2 GiB, Linux 7.0.0-48,
`blood 0.0.22 (#22a8a91f)`, `--opt 2`, clang 23.1.7, Python 3.15.3. Raw data, hashes and every
figure for every size are in [results/ladder.json](results/ladder.json).

**The machine was loaded by other work** (one-minute load 9 to 18). One run per line. Runs are
at nice 10.

| n | free dofs | iterations | tasks | solve s | solver total s | CPU s | solver peak MiB | check s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,944 | 172 | 1 | 0.02 | 0.05 | 0.04 | 5 | 0.3 |
| 16 | 13,872 | 348 | 1 | 0.35 | 0.51 | 0.50 | 22 | 1.7 |
| 24 | 45,000 | 521 | 1 | 2.36 | 3.00 | 3.0 | 68 | 5.5 |
| 32 | 104,544 | 662 | 8 | 4.28 | 5.81 | 21 | 190 | 13 |
| 48 | 345,744 | 947 | 8 | 24.9 | 31.2 | 80 | 511 | 62 |
| 48 | 345,744 | 947 | 1 | 53.1 | 59.7 | 44 | 511 | |
| 69 | 1,014,300 | 1358 | 8 | 111.0 | 131.3 | 336 | 1407 | 129 |
| 69 | 1,014,300 | 1358 | 1 | 142.4 | 160.5 | 156 | 1406 | |

Below 50,000 dofs the solver stays on one thread. The outputs on 8 and 1 threads are identical
byte for byte at n = 48 and 69.

Before `n = 69` the ladder predicted 1519 MiB, 255 s for the solver and 185 s for the check. It
measured 1407 MiB, 131 s and 129 s.

## Limits

- The exact solution is linear, which T4 represents exactly. This is a patch test at scale: it
  checks assembly, supports, loads, solve, reactions and stresses. It says nothing about
  discretisation error or its convergence.
- A cube in traction is well conditioned (about 20 n iterations). A slender or bent solid needs
  many more, and these times do not carry over.
- The times are not a thread speedup study. The load changed between the runs (historical
  n = 69: 16.6 for 8 threads, 9.3 for 1), and 8 threads used two to three times the CPU time.
- One machine, one material, one mesh family. The direct solver (`--direct`) was not run.
