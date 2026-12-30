# Coupled T3 tie — sparse elastic verification

This checks the raw reinforced CLI against an exact elastic patch and the existing
dense solution on their common domain. The test module owns the model writer,
parser and mechanical checks. The measurement script imports these helpers
directly and needs only the repository, Python 3.10+ standard library and a built
binary.

## Opt in

Place exactly one solver line after `net_volume` and before `nodes`. Choose one
of the following forms.

```text
solver sparse_elastic_direct
solver sparse_elastic_direct 64
solver sparse_elastic_direct 1024KiB
```

The default factor budget is 64 MiB. A bare integer specifies 1–4096 MiB.
An integer followed immediately by `KiB` specifies 1–4194304 KiB. The solver
checks the required skyline factor storage against the budget before allocating
the factor. This budget does not cap total process RSS. The 32×9 witness with
`1KiB` exercises the refusal. Successful sparse output includes
`# solver sparse_elastic_direct:`. Omitting the line selects dense and retains
the 256-node cap.

The free stiffness block must be symmetric positive definite. The sparse path
uses single-threaded skyline LDLᵀ for plane-stress elastic concrete
and bonded elastic steel. To preserve the isolated `reinforced/` workspace,
`reinforced/src/sparse_ldlt.blood` contains self-contained CSR and RCM skyline
LDLᵀ routines adapted from `fem/sparse.blood` and `fem/direct.blood`.
Invalid options, repeated solver lines, combining
with `experimental_line_search`, Mazars damage input, duplicate coordinates
and nonconforming meshes are input errors (exit 2). Mechanisms, insufficient
factor budget and steel yielding are solve refusals (exit 1). The yield case
imposes 0.003 m, giving strain 0.00375 above 500 MPa / 210 GPa. Refusals must
emit a diagnostic on stderr and leave stdout empty.

## Witnesses

The 0.8 × 0.15 m panel is 0.10 m thick. The horizontal bar has area
0.0003 m² and crosses each cell in two T3 segments. The bar is strictly
inside a mesh strip at both tested heights. Left-edge x and bottom-left y
are fixed. Full drive prescribes x on the right edge.

* The 4×3 mesh has 20 nodes and 24 triangles. Both solvers run local and
  uniform net volume at mid-height with ν = 0, uniform eccentric loading
  with ν = 0.2, and partial drive. The unit test also reverses and reloads
  the local tie through 0, 20, 40, −20 and 40 μm.
* The 32×9 mesh has 330 nodes, 576 triangles, 64 segments and 660 DOFs.
  Sparse runs cover local, eccentric and partial drive. The unit test also
  reverses the local mesh diagonals and checks the dense cap.
* For 40 μm extension, strain is 1/20000. With moduli 30 and 210 GPa the
  concrete and steel forces are 22050 and 3150 N. The total is 25200 N,
  the condensed stiffness is 630000000 N/m and the energies are 0.441 and
  0.063 J (0.504 J total). Exact rational edge integration removes concrete
  at the bar interpolation weights for local volume and across all edge
  tributaries for uniform volume. The distributions differ. At 5H/12 the
  uniform case gives −Σ(y−H/2)Fx = +315/8 N·m on the right.
* Partial drive uses uniform net volume, ν = 0.2 and a centered bar. Only
  the upper half of the right edge is driven. Checks require varying steel
  strain, balanced forces and moment over all nodes, and ½uᵀf = Uc + Us.

## Run after P6 GO

From the repository root with the updated executable already built, run
these commands sequentially on Linux.

```sh
REINFORCED_BINARY="$PWD/reinforced/build/reinforced" python3 -I -B reinforced/tests/test_tie2d_coupled_sparse.py -v
python3 -I -B reinforced/validation/tie2d_sparse/measure.py \
  --binary "$PWD/reinforced/build/reinforced" --lock /tmp/catory-heavy.lock \
  --min-mem-gib 6 --repeat 3 --out /tmp/tie2d_sparse.json
```

Only the harness takes the optional nonblocking exclusive lock and checks
Linux MemAvailable (excluding swap) before the suite and each invocation.
A busy lock or insufficient available memory stops the run immediately.
The harness checks every repetition, including dense-cap, factor-limit,
Mazars and yield refusals. It times single-load processes including startup,
output capture and the timing wrapper. JSON gives minimum, median and maximum
wall milliseconds and peak RSS in KiB from GNU time. Without /usr/bin/time,
RUSAGE_CHILDREN gives a cumulative child high-water mark that may include
earlier cases. Mechanics and small-mesh comparisons use the final repetition.

Quantities use SI units. Concrete and steel resultants sum the entire right
edge. The residual is recomputed from nodal component sums on free DOFs and
divided by the largest absolute prescribed group reaction or 1 N, whichever
is larger. The limit is 1e−11. Global moment uses the origin. Comparisons
report the worst absolute difference with its field and the worst scaled
difference (limit 1e−11). Near zero, displacement, force, stress and strain
components use characteristic patch magnitudes. Partial-drive comparisons also
use dense field peaks for nodal displacements and forces, concrete and steel
energy densities and energies, and steel strain, stress and axial force.
Solver iteration and predictor
metadata are excluded.

This is numerical verification of an elastic slice only. Steel plasticity
and Mazars damage are explicitly refused. No experimental validation,
parallel scaling or capability above 10 million DOFs is claimed. The largest
witness here has 660 DOFs.

## Recorded evidence and interpretation limits

* Recorded benchmark report: `reinforced/validation/tie2d_sparse/results.json`
  (built binary `reinforced/build/reinforced`, SHA-256
  `e1b8d784180af538cc2ea570533b75bba30a09fd761baeecd3eb14d7008f94c2`).
* **Non-affine partial-drive boundary geometry:** the first driven right-edge
  node lies at `y/H = 2/3` on `4×3` and at `y/H = 5/9` on `32×9`. The
  corresponding driven reactions (`22481.725 N` vs `21103.190 N`) therefore
  belong to different boundary-condition geometries and do **not** constitute
  a spatial convergence study.
* **Support vs internal force balance:** `sum_fx`, `sum_fy` and `sum_mz` sum
  internal nodal forces over all nodes (near zero by construction). The
  meaningful support-reaction balance is `fixed_x + driven_x`, whose worst
  recorded magnitude is `−2.17e−9 N` (`8.6e−14` relative on `32×9` local).
* **Recommended next-lot check (not run in this slice):** Maxwell-Betti
  virtual-work verification on the non-affine partial-drive nodal outputs
  (`R = [Ec*(T − As/H)*∫ ux(L, y) dy + Es*As*ux(L, H/2)] / L` and
  `Σ L_s * ε_s = ux(L, H/2)`).
