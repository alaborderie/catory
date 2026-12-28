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
