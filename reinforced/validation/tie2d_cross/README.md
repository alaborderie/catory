# Lot 3 · Crossed grids for the elastic 2D tie

The response is the horizontal reaction in N on the driven part of the right
edge. Each diagonal orientation (standard and flipped) has its own four cells.

| Cell | nx × ny | First driven row | Nodes | T3 | Steel pieces | DOFs | Free | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A | 12 × 9 | 6 | 130 | 216 | 24 | 260 | 245 | Lot 2 |
| B | 36 × 9 | 6 | 370 | 648 | 72 | 740 | 725 | sparse |
| C | 12 × 27 | 18 | 364 | 648 | 24 | 728 | 689 | sparse |
| D | 36 × 27 | 18 | 1036 | 1944 | 72 | 2072 | 2033 | Lot 2 |

The domain has length 0.8 m, height 0.15 m and gross thickness 0.10 m.
The centered horizontal bar has area 0.0003 m². Uniform concrete area removal
(`uniform_smeared_net`) leaves thickness 0.098 m. Concrete is plane stress
with E = 30 GPa and ν = 0.2. Steel has E = 210 GPa, yield stress 500 MPa
and hardening modulus 2 GPa. Every segment must remain elastic.
Set ux = 0 on the left and uy = 0 at the bottom left. Prescribe ux = 40 µm
on the right where 3j ≥ 2ny, including y = 2H/3.

## Evidence and execution

Lot 2 must be complete, with dry_run false, exactly three runs, the expected
binary name and a SHA-256 matching the readable executable. A mismatch suspends
measurement. There is no automatic requalification. Both reused levels must
match the table. For each orientation and level, the three sparse records must
agree exactly on driven_x, fixed_x, right_mz and the concrete, steel and total
energies. The report retains these values, each repetition's residuals, and
SHA-256 digests of the binary and the original JSON bytes.

In the recorded `results.json` campaign (three repetitions per orientation),
both diagonal orientations classify descriptively as **`X_dominant`** on these
four grids (`X/|Y| = 6.72` standard, `7.76` flipped).

For a read-only review, inspect the reactions and factorial comparisons in
[the archived report](results.json). From the repository root, run the unit
tests below without any solver binary. Because the archived Lot 2 report is
present in the repository, `--dry-run` also checks the matching `reinforced`
executable by default; pass `--lot2-results` to a nonexistent path to run the
geometry and exact-bending dry run without provenance checking.

```sh
python3 -m unittest discover -s reinforced/tests -p 'test_tie2d_cross.py'
python3 reinforced/validation/tie2d_cross/cross.py --dry-run --binary reinforced/build/reinforced
python3 reinforced/validation/tie2d_cross/cross.py --dry-run --lot2-results /nonexistent/lot2.json
```

For a replay, supply the Lot 2 results and matching executable. Use a fresh
directory because even a failed measurement can write a partial report.

```sh
out=$(mktemp -d) || exit 1
python3 reinforced/validation/tie2d_cross/cross.py \
  --binary reinforced/build/reinforced \
  --lot2-results reinforced/validation/tie2d_nested/results.json \
  --lock /tmp/reinforced-tie2d.lock --min-mem-gib 6 \
  --budget-seconds 35 --repeat 3 \
  --out "$out/results.json"
```

Dry run checks geometry and exact bending in both orientations and checks
provenance when the Lot 2 file exists. It launches zero solves. Measurements
require Lot 2. The optional lock is exclusive and nonblocking. Output is opened
before measurement. Each repetition runs only B and C in both orientations
(12 sparse solves total by default). The common solver wrapper checks Linux
MemAvailable excluding swap before every launch and uses the remaining shared
wall budget as the timeout. On interruption or timeout it kills the solver
process group. The first failure ends the study. A partial report records
completed work and the error once the output is open. Only a complete report
is evidence for the factorial comparison.

## Checks on every new solution

The Lot 2 checks cover the partial drive, equilibrium, free residual, energy,
work, Betti reciprocity, bar elongation and energy bounds. The additional
section audit reconstructs each T3 engineering strain from horizontal and
vertical nodal differences and evaluates the plane-stress law. Triangle k has
its horizontal edge at j+k. Its vertical edge is at i+r where r = 1−k on
standard grids and r = k on flipped grids. Steel pieces run left to right,
so the owner in the middle row supplies strain exx to piece 2i+r.

In each column, integrate with concrete weight t dy/2 per triangle and steel
weight As/2 per piece. Axial force N sums weighted xx stresses. Shear V sums
weighted concrete xy stresses. For M use the virtual rotation about the
column midpoint. Multiply each axial term by H/2−(j+k)dy and each concrete
shear term by dx(1/2−r), the P1 virtual shear contribution after integration.
Compare N, V and M with the driven reaction, zero and the driven nodal moment
Σ(H/2−j dy)fx respectively. The tolerance is 10⁻¹¹ after scaling by 25,200 N
or 20,160 N m. Field scales are 5×10⁻⁵ for strain and the corresponding
modulus times that strain for stress. The report stores maxima over all checks
of each kind.

Split driven nodal fx into positive sum P and negative magnitude Q. Check
P−Q = R and report driven and free right-edge moments separately. The driven
lever arms range from −0.075 to −0.025 m. Thus with j₀ = 2ny/3 and
ε = 0.075 j₀ free_residual + 10⁻⁸ N m, require
Q ≥ (0.025 R + right_mz − ε)/0.05 within 10⁻⁸ N. The full moment uses the
sum of material forces, independently of the printed total used for P and Q.

## Pure bending interpolation

For z = y−H/2, interpolate ux = xz/L and
uy = −(x² + ν(z²−H²/4))/(2L) at the mesh nodes. With Kc = Ec t H,
Ks = Es As and D = Kc H²/12, integrate the quadratic form using strains
multiplied by L and weights averaged along the length. Exact rational
arithmetic checks zero axial resultant and

```
D_h − D = Kc [dy²/6 + ν² dy²/(4(1−ν²)) + dx²/(8(1+ν))] + Ks dy²/4
```

Both orientations must agree exactly. The excess ratio is (D_h−D)/D and
the shear share is the dx² term including Kc divided by D_h−D. This prescribed
mode describes interpolation alone. It cannot establish locking or explain
the measured reaction change.

## Frozen descriptive criteria

Use each orientation's reactions in N separately in each repetition.

```
ab = A−B    cd = C−D    ac = A−C    bd = B−D    ad = A−D
X = (ab+cd)/2     Y = (ac+bd)/2     I = A−B−C+D
```

Check |X+Y−ad| ≤ 10⁻¹¹ max(|ad|, 1 N). X measures longitudinal variation
and Y vertical variation. For X_dominant both orientations must have X > 0,
X ≥ 2|Y|, ab > 0, cd > 0 and |I| ≤ 0.25|ad|. For Y_dominant both must have
Y > 0, Y ≥ 2|X|, ac > 0, bd > 0 and the same interaction bound. All other
outcomes are mixed_or_indeterminate.

Refining one coordinate can cut across old diagonals. T3 space inclusion
is unproven on A→B, A→C, B→D and C→D, so these edges receive neither
Galerkin orthogonality checks nor energy monotonicity checks. The classification
is descriptive only. It establishes no physical causality, convergence rate,
continuum error bound or experimental validation.
