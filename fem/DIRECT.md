# Direct sparse solver

`plane`, `solid` and `thermal` solve with a Jacobi-preconditioned conjugate
gradient by default. `--direct` factorizes the matrix instead.

```sh
./plane/build/plane MODEL_FILE                  # conjugate gradient
./plane/build/plane --direct MODEL_FILE         # LDLt, factor limited to 512 MiB
./solid/build/solid --direct=2048 MODEL_FILE    # LDLt, factor limited to 2048 MiB
```

The `# solver` line of the output becomes

```
# solver ldlt rcm iterations n relative_residual r factor_bytes b
```

From Python: `model.solve(direct=True)` or `model.solve(direct=2048)`; the
result carries `method` and `factor_bytes`.

The direct method runs on one thread and does not use `CATORY_THREADS`
(`perf/pcg/`), which only splits the conjugate gradient. An invalid
`CATORY_THREADS` or `CATORY_PARALLEL_MIN` is still refused by `plane` and `solid`.

## Method

`direct.blood` factorizes `K = L D Lt` on the free degrees of freedom, without
pivoting (K is symmetric positive definite once the supports hold the model).
The unknowns are renumbered by reverse Cuthill-McKee, and each row is stored from
its first non-zero column to the diagonal (skyline). Nothing dense is built.

Scaling, residual test, restarts, output conversion and equilibrium checks are
those of the default solver. `iterations` counts forward and back substitutions:
more than one means the first residual was not accepted and was refined.

## Memory limit

`factor_bytes` is 8 bytes per value inside the profile plus 24 bytes per free
degree of freedom and 8 bytes for the final row offset. It is computed before the values are allocated, and a factor
above the limit ends the run with status 1 and no output. The limit does not
cover the model, the sparse matrix or the ordering, so peak memory is higher.
`thermal` factorizes its independent systems one after another: the limit applies
to each, and `factor_bytes` reports the largest.

The profile grows with the cross-section of the mesh. It stays small on slender
or 2D meshes and grows fast on compact 3D ones.

## Refusals

A pivot at or below `1e-12` times its diagonal coefficient, or not finite, ends
the run: the matrix is singular or too ill-conditioned for this factorization.
The support and temperature-reference checks of each solver still run first and
report mechanisms and floating parts with their own messages. A very slender
structure can be refused here although the conjugate gradient accepts it.

## Tests

```sh
make -C fem check   # type check and lint
make -C fem test    # direct_tests.blood, then tests/ on the three built binaries
```

## Comparison with the conjugate gradient

`make -C fem bench` (or `python3 -I bench_direct.py` in `fem/`, on built
binaries) needs GNU time. Time and peak resident memory cover the whole process.
The difference is the largest gap between the two displacement or temperature
fields, relative to the largest absolute PCG value. If PCG fails, the difference is marked `N/A`.

These figures predate the merge with the parallel PCG and were not re-measured.
One run of 27 December 2026 on a Ryzen 7 3700X (8 cores, 16 logical CPUs) already loaded by other work
(load average 20 to 27), median of 3, single-threaded solver. Times moved by up
to a factor of two between two such runs: read the orders of magnitude, and rerun
on an idle machine before quoting a ratio.

| case | dofs | method | time s | peak RSS MiB | factor MiB | iterations | residual | max rel. diff. |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| plane 2D 200x20 | 8442 | PCG | 0.50 | 7 |  | 1532 | 2.8e-09 |  |
| plane 2D 200x20 | 8442 | LDLt | 0.04 | 10 | 2.9 | 1 | 5.7e-10 | 7.6e-11 |
| plane 2D 200x200 | 80802 | PCG | 9.14 | 52 |  | 2461 | 9.7e-11 |  |
| plane 2D 200x200 | 80802 | LDLt | 3.95 | 217 | 167.3 | 1 | 2.9e-11 | 2.0e-12 |
| plane 2D 800x40 | 65682 | PCG | 32.97 | 37 |  | 8385 | 1.8e-07 |  |
| plane 2D 800x40 | 65682 | LDLt | 0.90 | 79 | 42.6 | 1 | 2.6e-08 | 1.1e-08 |
| solid 3D 80x4x4 | 6075 | PCG | 1.07 | 9 |  | 1817 | 3.2e-09 |  |
| solid 3D 80x4x4 | 6075 | LDLt | 0.13 | 12 | 3.6 | 1 | 8.1e-10 | 2.5e-10 |
| solid 3D 20x20x20 | 27783 | PCG | 2.64 | 44 |  | 504 | 4.8e-11 |  |
| solid 3D 20x20x20 | 27783 | LDLt | 23.30 | 233 | 190.2 | 1 | 2.0e-12 | 2.2e-12 |
| thermal 2D 300x300 | 90601 | PCG | 7.49 | 91 |  | 1315 | 2.5e-10 |  |
| thermal 2D 300x300 | 90601 | LDLt | 6.03 | 230 | 141.1 | 1 | 9.0e-11 | 3.2e-12 |
| thermal 3D 30x30x30 | 29791 | PCG | 1.58 | 83 |  | 214 | 4.7e-11 |  |
| thermal 3D 30x30x30 | 29791 | LDLt | 6.85 | 198 | 116.1 | 1 | 2.5e-12 | 1.4e-12 |

Use `--direct` for slender 2D and 3D parts, where the conjugate gradient needs
thousands of iterations. Keep the default on compact 3D meshes. Residuals above
`1e-8` in the slender 2D case are accepted by both methods as rounding noise.
