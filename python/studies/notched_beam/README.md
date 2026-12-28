# Notched beam in three-point bending

This first check uses the geometry of Ep134 and the mean elastic
properties in the [experimental archive](https://doi.org/10.5281/zenodo.24785838)
associated with [Grégoire, Rojas-Solano and Pijaudier-Cabot (2013)](https://doi.org/10.1002/nag.2180).
See the archive README, sections 3–5 and table B.1. Download the original
ZIP and build the plane solver. From the repository root run

```sh
study=python/studies/notched_beam
python3 "$study/extract.py" zenodo.24785838.zip Ep134 > Ep134.json
PYTHONPATH=python python3 "$study/elastic.py" Ep134.json --h .02 .01 .005 .0025 .00125
PYTHONPATH=python python3 "$study/elastic.py" Ep134.json --direct
```

The extractor checks the ZIP fingerprint and converts kN and mm to N
and m. It retains the acquisition order, initial readings and small
reversals in crack mouth opening displacement (CMOD). Loads are
uncorrected for self-weight. Machine travel is distinct from laser
deflection, which the archive does not supply. Ep134 is reserved for
calibration, Ep235 for a same-size check and Ep121 for size transfer.
The measured peaks were inspected before choosing these roles.

## Elastic verification

The plane-stress model uses E = 37 GPa and Poisson ratio 0.21.
Ep134 has a nominal length of 350 mm, depth 101 mm, thickness 50.2 mm,
span 250 mm and notch depth 50.7 mm. A 2 mm wide rectangular void
represents the moulded notch. The symmetric T3 mesh passes through
Gmsh ASCII 2.2 before each solve. The left support is pinned and the
right support restrains only vertical motion. A central downward point
force of 100 N is a numerical probe. Gravity is omitted.

The computed opening is the difference of the horizontal displacements
at the two bottom corners of the notch. An independent load case pulls
the lips apart with two opposing unit forces. By reciprocity, the
downward displacement under the loading point in that case, multiplied
by 100, equals the opening in the primary case.

| Maximum edge (mm) | Triangles | Opening (µm), PCG |
| ---: | ---: | ---: |
| 20 | 432 | 0.85774 |
| 10 | 1696 | 1.02107 |
| 5 | 6180 | 1.10441 |
| 2.5 | 23316 | 1.14620 |
| 1.25 | 91536 | 1.16629 |

The last refinement increases opening by about 1.75%. Point loads and
supports create local stress singularities. The travel at the loaded
node is mesh dependent. These computations check equilibrium, symmetry
and reciprocity only. They do not predict the peak load or validate
fracture propagation.

## Loading footprint sensitivity

Run `PYTHONPATH=python python3 "$study/footprint.py" Ep134.json` with
the same files. Append `--pcg` to repeat with the iterative solver.
The isotropic AT2 parameters are illustrative (100 J/m², 10 mm,
residual stiffness ratio 0.00001). The top nodes inside the specified
width move down together by 10 µm in five increments. Horizontal motion
is free there. This is a prescribed displacement, without unilateral
contact. The output includes any tensile reaction on the driven nodes,
the work by trapezoidal integration and both energy terms.

| Requested width (mm) | Driven span (mm) | Force (N) | Maximum damage on driven nodes | Maximum damage on notch crown |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 966.20 | 0.010607 | 0.006648 |
| 20 | 15.78 | 1023.04 | 0.007461 | 0.007328 |
| 40 | 29.56 | 1071.36 | 0.006667 | 0.007602 |

These values are for Ep134 geometry at h = 10 mm. The distance between
the outermost driven nodes depends on the mesh. The maximum moves from
the top to the notch crown in the widest case. Neither the fixture width
nor the fracture parameters were identified from experimental data.
This sensitivity study does not demonstrate crack propagation.

## Spectral comparison

Append `--spectral` to the footprint command, with the same mesh,
parameters and five increments. Both linear solvers give the following
rounded values at 10 µm travel.

| Driven span (mm) | Force (N) | Maximum damage on driven nodes | Maximum damage on notch crown |
| ---: | ---: | ---: | ---: |
| 0 | 970.91 | 0.000223 | 0.006440 |
| 15.78 | 1027.17 | 0.000162 | 0.007109 |
| 29.56 | 1075.63 | 0.000249 | 0.007390 |

The maximum occurs at the notch crown in all three cases. Across the
15 states, trapezoidal work differs from the sum of elastic and fracture
energies by less than 0.008% of that sum. This comparison concerns early
damage only. It does not identify a physical roller width or a peak load.

## Exploratory path beyond the sampled maximum

Run from the repository root with the original archive cited above.
The example writes simulation fields, a self-contained HTML animation
and a separate comparison file containing interpolated experimental
values. Keep that comparison file local.

```sh
study=python/studies/notched_beam
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip ep134.json \
  --html ep134.html --comparison ep134-comparison.json
```

The default path uses the direct solver, the spectral split, h = 10 mm,
the same illustrative fracture parameters and a requested width of 20 mm
(actual driven span 15.78 mm). All 20 steps prescribe equal increments
of 5 µm down to a final travel of 100 µm. In the animation, select Play
to replay the history from the beginning. Colour denotes mean nodal
damage on each undeformed triangle. A value of one at a node does not
by itself establish an open crack.

The highest sampled force was 5,604 N at a CMOD of 73.55 µm. The raw
Ep134 maximum was 1,713 N at 49.70 µm. The predicted maximum is 3.27
times the experimental maximum. Ep134 is reserved for calibration.
No parameters were fitted in this run.

For each of 101 equally spaced openings from 5.22 to 154.43 µm, the
comparison uses the first increasing segment crossing that opening in
each series. Linear interpolation preserves acquisition order and
excludes extrapolation. Simulated minus recorded force has mean +1,692 N
and root mean square 2,177 N. These metrics cover only the common
interval. The imposed travel is not compared with machine travel.

At 70 µm travel the force was 5,486 N. At 75 µm it fell to 2,289 N.
The largest vertical imbalance was below 3.2e-8 N. However, the gap
between trapezoidal work and the sum of elastic and fracture energies
reached 8.22% of that sum. The imposed pad displacement can pull
upwards on parts of the beam. The sum of those tensile reactions reached
1,454 N at the last step. This boundary condition cannot represent a
roller losing contact. These discrepancies preclude a claim of
validated fracture. Loading contact, step sensitivity and mesh
convergence remain open.

Repeating the default path with `--pcg` changed the force by less than
9e-13 in relative terms and the nodal damage by less than 9e-13 in
absolute terms across all steps. Agreement between solvers does not
resolve the physical discrepancies above. A coarser exploratory run
(h = 20 mm, ten steps to 100 µm) failed the mechanical convergence
check at 50 µm. No partial history was accepted from that run.

### Slow numerical regression

After building the plane solver, run both methods without downloading
the experimental archive. Allow several minutes for this separate test.

```sh
PYTHONPATH=python python3 python/studies/notched_beam/check_transition.py
```

This replays all 20 increments using the dimensions above. It checks
irreversibility and vertical balance, integrates the fracture energy
from the nodal fields, and checks elastic energy against half the
force times travel. The regression records the load drop, tensile pad
reaction and work gap at 75 µm to catch changes in the numerical path.
Reproducing the gap does not establish energy conservation at the jump.
