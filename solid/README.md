# Catory solid

3D linear isotropic elasticity, 4-node tetrahedra (T4), written in Blood.
Sparse matrix, solver and number handling come from `../fem`, shared with `../plane`.

## Build, test, run

Needs Blood at `~/.local/bin/blood` (override with `BLOOD=/path`), Clang and Python 3.

```sh
make solid                 # build/solid
make check                 # type check and lint
make test                  # build, then tests/ against build/solid
make example               # steel cantilever, coarse mesh
./build/solid MODEL_FILE > results.txt
./build/solid --direct MODEL_FILE > results.txt   # sparse LDLt, see ../fem/DIRECT.md
```

`../workspace.blood` links the `fem`, `plane` and `solid` packages.

## Model file

Same format as `plane`, without `thickness` and with a third coordinate.
One statement per line, fields separated by spaces or tabs, `#` starts a comment.
Statements may come in any order. SI units: m, N, Pa.

| Statement | Meaning |
| --- | --- |
| `material E nu` | once, `E > 0`, `-1 < nu < 0.5` |
| `node id x y z` | ids are 1, 2, 3, ... in file order |
| `element id n1 n2 n3 n4` | ids are 1, 2, 3, ... in file order; either orientation |
| `fix node x\|y\|z u` | prescribed displacement, once per node and axis |
| `force node x\|y\|z f` | total nodal force in N; repeated lines add up (exact sum, rounded once) |

Distributed loads must be converted to nodal forces by the user. For a uniform
traction on a triangular face, each of its nodes gets `traction * area / 3`.
Numbers must be finite; non-zero values below about 2.23e-308 are rejected.
Limits: 1,000,000 nodes and 2,000,000 elements.

## Output

Text on stdout, one record per line. `#` lines carry diagnostics and column names,
including total and free dofs, iterations, the recomputed relative residual, and
the resultant and moment about the origin of loads plus reactions.

```
node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N
element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa
```

`rx`, `ry`, `rz` are `K u - f`: the support reaction on a fixed dof, the force
residual (near zero) on a free one. Stresses are constant per element.

Exit status: 0 solved, 2 input or model rejected, 1 solve or output failed.
Nothing is written to stdout on rejection or failed solve. A write error (full disk)
can leave partial output, with status 1.

## Method and diagnostics

- CSR stiffness assembled for `E = 1` with lengths in units of the largest element
  size (rounded to a power of two), then scaled.
- Conjugate gradient with Jacobi preconditioner, the same code and acceptance rule
  as `plane`. Each independent system (free dofs linked by non-zero coefficients)
  is judged on its own residual.
- Supports are checked before solving: tetrahedra sharing a face form a rigid
  part, and the rank of the constraints (fixed dofs, shared nodes between parts)
  must remove all `6 * parts` motions. A refusal names one element of a part
  that can move. Hinges on a single edge or node are detected. The rank is taken
  by column-pivoted orthogonalization with an absolute threshold of `1e-9` on
  coordinates scaled to each part: a support whose lever arm is below about that
  share of the part size counts as missing.
- A solve is refused when a stiffness coefficient times a displacement falls
  below the f64 normal range in a row whose terms are too small to absorb the
  loss (about `1e-292` in the solver's scaled units): its residual or reaction
  would read as zero. Such a model may be solvable after rescaling.
- An element is degenerate when `6 volume <= 1e-10 * longest_edge^3`. An element
  smaller than `1e-100` times the largest one is refused.

## Limits

- T4 elements are very stiff in bending (shear locking) and lock as `nu` nears 0.5.
  Refine and check convergence. There is no error estimate or convergence study.
- A small residual is not a small error on ill-conditioned models.
- Weakly coupled systems are judged together, so a very small load can be lost in
  the residual of a much larger one coupled to it.
- Not detected: overlapping or duplicated elements, hanging nodes, duplicate
  coincident nodes (they stay disconnected, possibly a mechanism).
- The support check refuses meshes with more than 150 rigid parts (dense algebra).
- One thread by default. `CATORY_THREADS` splits the conjugate gradient only, see
  [../perf/pcg/README.md](../perf/pcg/README.md).
- No body forces, pressure loads, thermal loads, multiple materials, mesh import
  or higher-order elements.
