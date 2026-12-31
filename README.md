<img src="assets/icon.svg" width="64" height="64" alt="">

# Catory

Catory is a finite element solver written in Blood for linear elasticity, steady
and transient heat conduction, small-strain elastoplasticity, longitudinal vibrations and
frictionless contact in bars. It also handles nodal Coulomb contact in 2D and 3D,
finite-strain hyperelasticity in bars, plane-stress triangles and tetrahedra,
local Mazars damage and AT2 fracture in plane stress, and irreversible damage
at a prescribed cohesive interface.
The [scientific article in French](article/catory.html) presents the
equations, validation results and limitations. Download the HTML and open it locally
to view its figures and tables offline.

The reinforced tie example includes a [crossed-grid study](reinforced/validation/tie2d_cross/README.md),
[analytical bounds](reinforced/validation/tie2d_reference/linear_bounds/README.md) and a
[shared-edge witness](reinforced/validation/tie2d_reference/shared_edge/README.md).
Both reported 36 × 27 reactions exceed the linear upper bound by over 11%.
Under the same partial displacement, the [fan mesh](reinforced/validation/tie2d_reference/fan/README.md)
and its [nested refinement](reinforced/validation/tie2d_reference/fan_refined/README.md)
gave reactions of 14,701.74 N and 14,659.37 N. Both satisfy the 1% criterion
against the analytical bounds. Two meshes do not establish a convergence order.
The archived reports include the numerical checks. Offline tests can run
without the original solver output, but the raw displacements used for the
reported enclosures are not distributed.
These checks address numerical accuracy for a perfectly bonded elastic model.

## Development status

This repository publishes tested snapshots. There is no tagged release.

| Program | Model |
| --- | --- |
| [bar](#1d-bar) | Uniform elastic bar clamped at one end |
| [plane](plane/README.md) | Plane stress and linear plane strain with linear triangles, von Mises plasticity, local Mazars damage, isotropic or spectral AT2 fracture, neo-Hookean hyperelasticity or dry friction |
| [solid](solid/README.md) | 3D tetrahedra with linear elasticity (including 3D cantilever bending validation), unidirectional thermoelasticity, von Mises plasticity, neo-Hookean hyperelasticity or dry friction |
| [thermal](thermal/README.md) | Steady and Backward Euler transient conduction with triangles or tetrahedra and optional Robin convection |
| [plastic](plastic/README.md) | Uniaxial small-strain elastoplastic point with linear isotropic hardening |
| [dynamics](dynamics/README.md) | Linear elastic bar with consistent mass and average-acceleration Newmark integration |
| [plastic chain](plastic/CHAIN.md) | Displacement-controlled elastoplastic bar with heterogeneous sections |
| [finite strain](finite_strain/README.md) | Hyperelastic bar under prescribed end displacement |
| [damage](damage/README.md) | Mode-I opening, unloading, rupture and closure at one fixed interface |
| [contact](contact/README.md) | Elastic bar with rigid unilateral stops under nodal loads |

The [Python package](python/README.md) runs Blood models and exports results
for visualization. The plane, solid and thermal programs share the sparse engine
in `fem/` and support conjugate gradients and direct factorization. Assembly is
sequential. The mechanical PCG kernels can use several threads on request.
The elastic bar has separate parallel output formatting. The elastoplastic
bar solves a tridiagonal system at each Newton iteration.

The plane and solid programs support von Mises plasticity with linear
isotropic hardening. The [Python strip example](python/examples/plastic_curve.py)
runs a plane-stress loading and unloading cycle and writes the reaction history
and final plastic strain field, and the [3D plastic cycle example](python/examples/plastic_solid_cycle.py)
runs uniaxial 3D T4 tension-unloading cycles through `SolidModel`.
Unidirectional 3D thermoelasticity couples `ThermalModel` to `SolidModel`
([3D thermoelastic example](python/examples/thermoelastic_solid.py)), `ThermalModel`
supports native 2D/3D Robin convection ([Robin example](python/examples/robin_convection.py))
and Backward Euler transient conduction ([transient guide](python/TRANSIENT.md)),
`PlaneModel(..., plane_strain=True)` enables linear isotropic plane strain (`εzz = 0`),
`catory.polygon` triangulates simple 2D polygons ([L-bracket example](python/examples/polygon_l_bracket.py))
and perforated plates (`polygon_with_holes`, [perforated plate example](python/examples/polygon_perforated_plate.py)),
and dedicated sub-modules expose the 1D elastic bar ([bar guide](python/BAR.md))
and reinforced-concrete tie ([reinforced guide](python/REINFORCED.md)).
Linear mechanical, steady thermal and transient thermal Python outputs also run
model-aware physical balance checks on read.
The [plane guide](plane/README.md) and [solid guide](solid/README.md) describe
the nonlinear checks and limitations.

The [AT2 strip](python/examples/at2_strip.py) records nodal damage,
reactions and energies at each load step. The [AT2 guide](python/AT2.md)
shows how to seed a crack and export the final field. The isotropic law
degrades both tension and compression. The spectral option degrades
only the positive part of the strain energy.

The [notched beam study](python/studies/notched_beam/README.md) compares
both laws in three-point bending using the geometry of specimen Ep134.
At 10 µm of imposed travel, the spectral model places the highest damage
at the notch crown for all three loading widths. An extended run to
100 µm exports an offline damage animation and compares force against
crack mouth opening displacement. With illustrative parameters, the
sampled maximum force is 3.27 times the measured maximum. With `--unilateral`,
the centre of the loading pad can lift clear of the beam. This removes
tensile reactions after the peak. The peak discrepancy, work gap and
mesh sensitivity remain.

A separate single-peak calibration fits **Ep134 only**, without blind
validation; Ep235 and Ep121 keep frozen parameters as controls. On Ep235
the predicted peak exceeds the measured peak by 8.35%. The historical
Newton failure of Ep121 at 95% of the course is retained, while the
complete 20-step control now finishes direct and PCG: its sampled peak
is 13.77% below the measured maximum, which lies beyond the common CMOD
comparison domain, so the reported RMS discrepancy covers only that
common interval. Both solvers agree on global force and energy but select
mirror-related local damage branches after the drop. A load-step refinement
reveals a second drop and shows that 97.8% of the change in final energy
gap accumulates after fraction 0.95 on the last common interval; neither
study establishes convergence or experimental validation. See the
[offline audit kit](python/studies/notched_beam/external/README.md) and
[refinement results](python/studies/notched_beam/refinement/README.md).

The [Ep121 spatial study](python/studies/notched_beam/mesh_refinement/README.md)
preserves four historical meshes and the two earlier refusals at 8 mm.
A separate [8 mm direct run](python/studies/notched_beam/mesh_refinement/h8_direct.json)
completed all 20 steps after the solver changed how it ranks roundoff
corrections. Its sampled peak was 2,398.39 N, 1.93% below the 10 mm result.
The sharp drop between 90% and 95% of the prescribed travel remains
unresolved. These non-nested meshes do not establish spatial convergence.

The [Ep121 h8 load-step refinement study](python/studies/notched_beam/h8_refinement/README.md)
records the `bisect-1` localization-only run; the separate
[bisect-2 notice](python/studies/notched_beam/h8_refinement/BISECT2_NOTICE.md)
records the `bisect-2` localization-only run. The
[bisect-3 refusal notice](python/studies/notched_beam/h8_refinement/BISECT3_REFUSAL_NOTICE.md)
distinguishes the single refused `bisect-3` attempt (no accepted step or
success proof) from those accepted runs, and the compact
[bisect-1 proof](python/studies/notched_beam/h8_refinement/bisect1_proof.json),
[bisect-2 proof](python/studies/notched_beam/h8_refinement/bisect2_proof.json) and
[bisect-3 refusal record](python/studies/notched_beam/h8_refinement/bisect3_refusal.json)
accompany them.
The frozen global verdict already fails at `baseline -> bisect-1`, the last
accepted drop interval stays at 0.0125 above the 0.00625 target, and the single
`bisect-3` attempt was refused with no accepted step and no relaunch. These are
localization observations only: no stability, convergence, spatial convergence
or experimental validation is claimed. Provenance commits cited there (such as
`029fb5f`, `44bd53b` and `f7ee418…`) belong to the private development history,
not to public snapshots, and are not linked here; the raw proofs need private
run artifacts absent from this archive, while the offline tests use synthetic
fixtures and pinned hashes.

The [interfaces and prototypes](#interfaces-and-prototypes) below are local
tools around these solvers.

The [Mazars strip](python/examples/mazars_strip.py) loads, unloads and
reloads a plane-stress mesh. Its JSON history records the maximum equivalent
strain and the current damage separately for each triangle. The final VTU
contains both fields. The [model guide](python/MAZARS.md) describes the
tension and compression branches. Local softening depends on mesh size.
These checks do not establish crack propagation or experimental agreement.

The [friction cycle](python/examples/friction_cycle.py) follows a node
through opening, sliding, sticking and reversal against a rigid horizontal
plane. The JSON history separates contact forces from support reactions.
The VTU file shows the final unloaded state. This path uses small-strain
elastic triangles and requires supports that stabilize the structure
even when every contact is open.

The [3D friction example](solid/examples/friction_oblique.txt) fixes an
inclined face of a tetrahedron. Its free vertex touches a horizontal plane.
The slip direction changes during loading because the stiffness differs
along the two tangent axes. The solver checks the combined tangential
force against the Coulomb disk at each step. The [Python cycle](python/examples/friction_solid_cycle.py)
uses a horizontal fixed face and exports both tangential components, the
normal force and cumulative dissipation to JSON.

The [hyperelastic block](python/examples/hyperelastic_block.py) stretches
a tetrahedral mesh, releases it and reloads it. The JSON history reports
the reaction on the driven face, stored energy and volume ratios. The
VTU file contains the final displacements and Cauchy stresses.

The [hyperelastic strip](python/examples/hyperelastic_strip.py) stretches a
plane specimen by 30%, unloads it to the reference state and reloads it.
One solve writes the reaction and stored energy history to JSON and the
final displacement and Cauchy stress fields to VTU. This reversible model
excludes plasticity, thermal expansion and contact.

The plane and solid solvers preserve small forces during cancellation. Earlier
versions could lose the 1 N remainder when adding 10¹⁶ N, 1 N and −10¹⁶ N at the
same degree of freedom. Recheck older models with strongly cancelling nodal loads.

On the [NAFEMS LE1 elliptic membrane](plane/validation/le1/README.md), the finest
mesh gave 92.758 MPa against the rounded reference of 92.7 MPa. The extrapolated
estimate failed the original second-order convergence criterion. The archived and
repeated studies both retain this negative verdict.

## Build and run

For a read-only review, open the archived reports linked from each study.
The examples below replay calculations from the repository root. Tests
can also run solvers. Commands recorded in report metadata describe the
original runs and may name the archived files as outputs.

### Reproduce a fracture cycle

```sh
make -C damage check test
damage/build/damage damage/examples/bar_rupture.txt
out=$(mktemp -d) || exit 1
python3 -I benchmarks/cohesive/measure.py --json "$out/cohesive.json"
```

The [cyclic study](benchmarks/cohesive/README.md) checks the opening,
force and energy balance at each displacement. All ten loading paths reach
complete separation and dissipate 0.5 J for the chosen area and fracture
energy. The interface location is prescribed. Crack propagation and unstable
snap-back are outside the model.

### Run a coupled calculation

```sh
make -C thermal thermal && make -C plane plane
out=$(mktemp -d) || exit 1
PYTHONPATH=python python3 python/examples/thermoelastic.py "$out/plate.vtu"
```

The [plate example](python/examples/thermoelastic.py) transfers nodal temperatures
to a plane-stress model on the same mesh. Heating from 20 to 70 °C with both
ends held in the axial direction produces 126 MPa of compression and 0.156 mm
of transverse expansion. See the [validation](plane/validation/thermoelastic/README.md)
and [French scripting guide](python/SCENARIOS.md).

The [bilayer example](python/examples/bilayer.py) solves a two-layer thermoelastic
plate with materials assigned per cell, then repeats the same mesh, cell groups and
scenario with the two materials swapped. The [validation notice](plane/validation/bilayer/README.md)
records the analytical reference, convergence on four meshes, the interface stress jump,
the absolute thermal balance, limits and negative checks; the generated French article has
a [bilayer section](article/catory.html#bicouche). Reproduce it from the repository root with:

```sh
make -C plane plane && make -C thermal thermal
out=$(mktemp -d) || exit 1
python3 -I plane/validation/bilayer/measure.py --json "$out/bilayer.json"
python3 -m unittest discover -s plane/validation/bilayer -v
PYTHONPATH=python python3 python/examples/bilayer.py "$out/bilayer.vtu"
```

### Yield, unload and reverse a 2D strip

```sh
make -C plane plane
./plane/build/plane plane/examples/plastic_strip.txt
```

The [strip example](plane/examples/plastic_strip.txt) pulls a 1 m square
plane-stress strip to ux = 3.5 mm, unloads to 1.4 mm and drives the edge back
to zero. Von Mises plasticity with linear isotropic hardening: E = 100 GPa,
ν = 0, sy = 100 MPa, H = 25 GPa. The `fractions` line scales every nodal
force and prescribed displacement; the printed records describe the final
accepted state, and the per-fraction Newton diagnostics go to stderr. The
field is affine, so the exact uniaxial references are mesh-independent:

| `fractions` line | final σxx | recovered εpxx |
| --- | ---: | ---: |
| `0.5` | 1.15e8 Pa | 6e-4 |
| `1.0` | 1.5e8 Pa | 2e-3 |
| `1.0 0.4` | −6e7 Pa | 2e-3 |
| `0.5 1.0 0.4 0.0` (committed) | −1.6e8 Pa | 1.6e-3 |

The committed history crosses the reverse yield surface on the way back to
zero and leaves `uy = -0.0008 y`. The plastic strain itself is not printed;
recover it as ε − σ/E. Model statements, method and limits:
[plane/README.md](plane/README.md); the analytic checks live in
`plane/tests/test_plane.py` under `make -C plane check test`.

The [plastic cycle example](python/examples/plastic_cycle.py) drives the Blood `plastic`
point material through the Python API `catory.PlasticMaterial.history(strains)`. It is a
single material point, not a finite element model or a global plastic FE solver. The
[validation notice](plastic/validation/README.md) records eight cases, exact rational work
references split at yield thresholds, the stored and dissipated balance, null and positive
hardening, tangent, normalized errors, limits and negative checks; the generated French
article has a [plastic point section](article/catory.html#plastique).
Inspect the [archived point report](plastic/validation/results.json) for the
original verdict. The replay below writes a separate report and final state.

```sh
make -C plastic plastic
out=$(mktemp -d) || exit 1
python3 -I plastic/validation/measure.py --json "$out/results.json"
python3 -m unittest discover -s plastic/validation -v
PYTHONPATH=python python3 python/examples/plastic_cycle.py "$out/cycle.vtu"
```

### Load, unload and reverse an elastoplastic bar

The [two-section bar](plastic/examples/chain_cycle.txt) has a fixed left end.
The prescribed right displacement reaches 4.4 mm, reverses to −2.8 mm and
returns to zero. The [chain solver](plastic/CHAIN.md) finds the displacement
of the interface and the reactions at both ends.

```sh
make -C plastic check test
plastic/build/plastic chain plastic/examples/chain_cycle.txt
```

At 4.4 mm the force is 24 kN. At the end of the cycle the force vanishes,
but 16 J remain stored and 80 J have dissipated. The 96 J of external work
computed by the trapezoidal rule is exact for this history because it
includes each change of slope. For other histories, refine the increments
before using this quadrature to check the energy balance.

The [chain study](plastic/chain_validation/README.md) compares both loading
cycles with exact work integrals and checks the same sections subdivided into
up to 256 elements. The [Python example](python/examples/plastic_bar.py)
also exchanges the two materials while keeping the geometry fixed.

### Run a dynamic bar and restart it

The [dynamic example](python/examples/dynamic_bar.py) reuses the geometry
and Young’s moduli of a plastic chain. Supply the densities separately.
The elastic vibration model cannot carry over plastic strain or residual
stress. The [Python guide](python/DYNAMICS.md) shows how to restart a
dynamic history from a saved displacement and velocity field.

```sh
make -C dynamics check test
out=$(mktemp -d) || exit 1
PYTHONPATH=python python3 python/examples/dynamic_bar.py "$out/vibration.vtu"
python3 -I -m unittest discover -s dynamics/validation -v
```

The [modal study](dynamics/validation/README.md) checks mesh and time
dispersion independently for the fundamental mode of a fixed-free bar.

### Check the four linear programs in the portability suite

Run `python3 -I portability/run.py --out my-report.json` with a new output file.
The [portability bench](portability/README.md) builds the programs, checks their
results against analytical solutions and records timing and peak memory.
The four cases passed on Linux x86-64. Published measurements cover Linux only.

### Compare Catory and Cast3M on Apple Silicon

The [Mac Studio instructions in French](comparisons/scale3d/README.md) cover
the T4 traction cube with 1,014,300 free degrees of freedom. The kit requires
a separate native Cast3M installation. Native timings are still pending.

### 1D bar

Needs Blood at `~/.local/bin/blood` (override with `make bar BLOOD=/path/to/blood`) and Clang.

```sh
make bar
./build/bar L_m A_m2 E_Pa F_N n
./examples/steel.sh
```

All arguments are SI decimals, scientific notation accepted. `L`, `A` and `E` must be
positive, `F` is signed (positive pulls), `n` is the element count, from 1 to 1000000.
A non-zero value below the smallest normal `f64` (about 2.23e-308) is rejected, because it
cannot be read with full precision.

Output is one line per node, without header: `index x_m u_m reaction_N`, index from 0.
The last column is `K u - f`: the support reaction at node 0, and the force residual
(zero up to rounding) at the free nodes.

Exit status is 0 on success, 2 for rejected input, 1 when the solve or the output fails
(values outside the `f64` range, or equilibrium not met within `1e-8 |F|`).
A diagnostic goes to stderr. Rejected input and failed solves write nothing to stdout.

If the reader closes the pipe early, as in `./build/bar 1 1 1 1 100000 | head -1`, the
program is ended by SIGPIPE (shell status 141) without a diagnostic. A write error such as
a full device exits 1 with a diagnostic, and stdout may then hold partial data.

## 2D and 3D mechanics

Run from the repository root. `workspace.blood` links the `fem`, `plane` and `solid`
packages. Same requirements as the bar.

```sh
make -C plane plane      # plane/build/plane
make -C solid solid      # solid/build/solid
./plane/build/plane plane/examples/cantilever.txt
./solid/build/solid solid/examples/block.txt
out=$(mktemp -d) || exit 1
./plane/build/plane MODEL_FILE > "$out/plane.txt"
./solid/build/solid MODEL_FILE > "$out/solid.txt"
```

Model and output formats, method and limits: [plane/README.md](plane/README.md) and
[solid/README.md](solid/README.md). Only the plane solver has a convergence study
([pure bending](plane/README.md#validation-pure-bending)); the solid solver has none.

## Heat conduction

```sh
make -C thermal thermal  # thermal/build/thermal
./thermal/build/thermal thermal/examples/plate.txt
```

Model and output formats, flux sign, method and limits: [thermal/README.md](thermal/README.md).

## Python

Python 3.9+, standard library only. The package runs the solvers built above and writes
`.vtu` files for ParaView. From the repository root, without installing:

```sh
make -C plane plane && make -C solid solid && make -C thermal thermal && make -C plastic plastic
make -C dynamics dynamics
out=$(mktemp -d) || exit 1
PYTHONPATH=python python3 python/examples/plastic_bar.py "$out/chain.vtu"
PYTHONPATH=python python3 python/examples/dynamic_bar.py "$out/vibration.vtu"
PYTHONPATH=python python3 python/examples/plane_cantilever.py "$out/beam.vtu"
PYTHONPATH=python python3 python/examples/solid_tension.py "$out/block.vtu"
PYTHONPATH=python python3 python/examples/thermal_plate.py "$out/plate.vtu"
PYTHONPATH=python python3 python/examples/plastic_cycle.py "$out/cycle.vtu"
PYTHONPATH=python python3 python/examples/plastic_curve.py "$out/curve.json" "$out/strip.vtu"
PYTHONPATH=python python3 python/examples/at2_strip.py "$out/at2.json" "$out/at2.vtu"
PYTHONPATH=python python3 python/examples/mazars_strip.py "$out/mazars.json" "$out/mazars.vtu"
PYTHONPATH=python python3 python/examples/friction_cycle.py "$out/friction.json" "$out/friction.vtu"
PYTHONPATH=python python3 python/examples/friction_solid_cycle.py "$out/solid-contact.json" "$out/solid-contact.vtu"
PYTHONPATH=python python3 python/examples/hyperelastic_strip.py "$out/stretch.json" "$out/stretch.vtu"
PYTHONPATH=python python3 python/examples/hyperelastic_block.py "$out/block.json" "$out/stretch3d.vtu"
PYTHONPATH=python python3 python/examples/gmsh_plate.py "$out/imported.vtu"
PYTHONPATH=python python3 python/examples/complete_pipeline.py "$out/pipeline.vtu"
```

The Python package also provides immutable isotropic engineering materials in
`catory.materials` (`EngineeringMaterial`, `material_from_young_poisson`,
`material_from_lame`, `material_from_bulk_shear`, and nominal presets such as
`STEEL_S355` that are typical handbook values, not a standard or design
values); the [Python guide](python/README.md#engineering-materials) gives
units, refused inputs and the [end-to-end cantilever example](python/examples/complete_pipeline.py).

Meshes can also come from ASCII Gmsh `.msh` files, versions 2.2 and 4.1,
with physical groups mapped to boundary groups and cell groups; linear T3/T4
meshes use `read_gmsh` and higher-order Q4/H8/T6/Q8/T10 meshes use
`read_gmsh_q4`, `read_gmsh_h8`, `read_gmsh_t6`, `read_gmsh_q8` and
`read_gmsh_t10` (Gmsh types 3/5/9/16/11, with T10 nodes 8/9 swapped); see
[python/README.md](python/README.md).

Installation and API: [python/README.md](python/README.md).

### Dense Python solvers and element guides

The package ships standard-library dense Python solvers that need no Blood
binary alongside the Blood-backed T3/T4 static and thermal wrappers (`plane`,
`solid`, `thermal`). Together they cover all seven continuum elements (T3, T6,
Q4, Q8, T4, T10, H8) across all six analyses — static elasticity, modal
analysis, linear buckling, steady/transient heat conduction, transient dynamics
+ PVD and steady-state harmonic FRF (pure Python for T6/Q4/Q8/T10/H8 static and
thermal, and for all seven elements in modal analysis, linear buckling,
harmonic FRF and transient dynamics), plus complete pure-Python 2D/3D frame and
truss suites:

| Guide | Solver families | Dense limits |
| --- | --- | --- |
| [Elements and heat conduction](python/ELEMENTS.md) | Static T6/Q4/Q8/T10/H8; continuum T3/T4 static through `PlaneModel`/`SolidModel`; thermal Q4/H8/T6/Q8/T10 steady and transient; 7-element Jacobian certification and quadrature scope; axisymmetry, mesh quality (`mesh_quality` T3/T4 and `quality_elements` Q4/H8/T6/Q8/T10), uniform mesh refinement and conforming conversions (`refine_t3`, `refine_t4`, `refine_q4`, `refine_h8`, `q4_to_t3`, `h8_to_t4`), Gmsh v2.2/v4.1 linear and higher-order readers (`read_gmsh`, `read_gmsh_*`), T3/T4 transient dynamics and PVD/VTU export; harmonic and transient summaries for all seven continuum elements | 120 free DOFs and 500 frequencies for harmonic (all seven continuum elements); 300 free DOFs for static T6/Q4/Q8 and all five thermal solvers (free temperatures/nodes, up to 2000 transient steps); 360 for static T10/H8; 240 for T3/T4 transient dynamics (up to 100000 steps) and Q4/H8 (up to 2000 steps); 120 free DOFs for T6/Q8/T10 transient dynamics (up to 2000 steps) |
| [Dynamics](python/DYNAMICS.md) | 1D Blood dynamic bar plus continuum Q4/H8/T6/Q8/T10 transient Newmark dynamics (`solve_transient_q4`, `solve_transient_h8`, `solve_transient_t6`, `solve_transient_q8`, `solve_transient_t10`) with atomic `.pvd`/`.vtu` export | Q4/H8 240 free DOFs; T6/Q8/T10 120 free DOFs; 1..2000 time steps |
| [Modal analysis](python/MODAL.md) | `solve_modal_2d`, `solve_modal_q4`, `solve_modal_t6`, `solve_modal_q8`, `solve_modal_3d`, `solve_modal_h8`, `solve_modal_t10`; cross-reference to frame/truss modal | 240 free DOFs |
| [Linear buckling](python/BUCKLING.md) | `solve_buckling_2d`, `solve_buckling_q4`, `solve_buckling_t6`, `solve_buckling_q8`, `solve_buckling_3d`, `solve_buckling_h8`, `solve_buckling_t10`; cross-reference to frame/truss buckling | 240 free DOFs |
| [Structures](python/STRUCTURES.md) | 2D/3D Euler-Bernoulli frames and pin-jointed trusses: static, modal, buckling, transient Newmark dynamics and harmonic FRF; cross-section properties library (`catory.sections`: `CrossSection`, `rectangle_section`, `hollow_rectangle_section`, `circle_section`, `tube_section`, `i_beam_section`, `t_section`) | 300 free DOFs static; 240 modal, buckling and transient dynamics (up to 2000 steps); 120 harmonic (up to 500 frequencies) |
| [Harmonic response](python/HARMONIC.md) | Continuum FRF for all seven elements (`solve_harmonic_2d`, `solve_harmonic_3d`, `solve_harmonic_q4`, `solve_harmonic_h8`, `solve_harmonic_t6`, `solve_harmonic_q8`, `solve_harmonic_t10`), cross-reference to frame/truss harmonic, and `ui/editor` `harmonic`/`stress` CLI subcommands | 120 free DOFs, 500 frequencies |
| [Stress post-processing](python/STRESS.md) | Principal stresses, invariants, element stresses and area/volume-weighted nodal averaging | — |

## Solvers

| Option | Programs | Default |
| --- | --- | --- |
| Jacobi-preconditioned conjugate gradient (PCG) | `plane`, `solid`, `thermal` | yes, on one thread |
| `--direct[=MiB]`: sparse LDLt, single-threaded ([fem/DIRECT.md](fem/DIRECT.md)) | `plane`, `solid`, `thermal` | no |
| `CATORY_THREADS`: threads of the PCG ([perf/pcg/README.md](perf/pcg/README.md)) | `plane`, `solid` | 1 |

```sh
./plane/build/plane --direct plane/examples/cantilever.txt
CATORY_THREADS=8 ./solid/build/solid MODEL_FILE
```

From Python, `model.solve(direct=True)` or `direct=MiB`; results carry `method` and
`factor_bytes`.

Parallel computation here means the PCG kernels (matrix-vector product, vector updates,
reductions). It gives the same output bytes at every thread count. Systems under 50,000
dofs stay on one thread. It is distinct from the output formatting threads below.

## Interfaces and prototypes

These are local prototypes. What their guides report was observed on Linux,
mostly on small examples. It is not a validation, a scaling study or a claim
that 10 million degrees of freedom can be solved. Each guide gives the full
prerequisites, commands and limits; the guides under `ui/` and `perf/` are in
French.

| Guide | Content | Main prerequisites beyond Python 3 and Blood |
| --- | --- | --- |
| [Web interface](ui/README.md) | Two plane-stress strip examples on a loopback server | Built `plane`; Node 22+ and Chrome or Chromium for the browser test only |
| [Native application](ui/native/README.md) | The same two examples in a GPU-rendered window | Clang 19+, Vulkan driver and system libraries, network for setup |
| [Text bridge](ui/bridge/README.md) | Solver results as a text file, read by the native application and the offline rendering | Built `plane` |
| [GLB export](ui/glb/README.md) | Three solved states of a small 3D bar as glTF binaries | Built `solid` |
| [Offline rendering](ui/bloodshot/README.md) | Stills and film from computed states | Linux x86_64, Vulkan GPU, FFmpeg, network for setup |

The [phase 5 profile](perf/phase5/README.md) times the linear bending case up to
66,306 degrees of freedom. Eight separate studies cover the matrix-vector product,
the conjugate gradient or its stencil prototype on that structured mesh. They are
not part of the `plane` solver.

| Guide | Content | Main limit |
| --- | --- | --- |
| [Matrix-free operator](perf/phase5/operator/README.md) | `Kx` without a stored matrix, on one thread | Product only, no solve |
| [Matrix-free PCG](perf/phase5/pcg/README.md) | Jacobi-preconditioned solve on one thread | The bending case only, `ny <= 128` |
| [Distributed operator](perf/phase5/distributed/README.md) | `Kx` split between local processes with halo exchange | One host, no distributed solve |
| [Vulkan operator](perf/phase5/gpu/README.md) | FP64 `Kx` on a GPU | Accepts only the PCI id `1002:73bf`; product only |
| [Hybrid PCG](perf/phase5/gpu_pcg/README.md) | Vulkan FP64 projected product with CPU Jacobi PCG | [CPU and hybrid comparison](perf/phase5/gpu_pcg/COMPARISON.md) at `ny = 8` and `16`, one trial each, no demonstrated speedup |
| [Precision study](perf/phase5/precision/README.md) | Paired displacement accumulation compared with the five-vector stencil | Paired trials through `ny = 768`. A [single diagnostic](perf/phase5/precision/PROTOCOLE_1024.md) at `ny = 1024` took 26,187 iterations. No demonstrated speedup. |
| [Isolated stencil scale](perf/phase5/scale/README.md) | Matrix-free stencil PCG, one Blood thread, single sequential trials on the bending case up to `ny = 1024` | 4,200,450 total DOFs and 4,200,447 free at `ny = 1024`; no full nodal oracle or determinism proof; PAUSE before 10 million DOFs; not the integrated engine |
| [Parallel stencil prototype](perf/phase5/parallel/README.md) | Parallel variant of the same stencil PCG prototype, one to 16 threads | Complete campaigns through `ny = 256` with one trial per configuration at that level. The new cap is `ny = 512`. Reported gains apply only within this prototype series through `ny = 256`. |

The isolated stencil trials are all sequential one-thread runs; the parallel
prototype is a separate code path. The [partial trial at `ny = 512`](perf/phase5/parallel/results/ny512-parallel-traced.json)
stopped at two threads. The true residual passed, but the `left_bottom` displacement
differed from the reference by more than the allowed tolerance. No speedup can be
inferred at this level.
A [single regression run](perf/phase5/parallel/results/ny128-regression-512-cap.json)
at `ny = 128` reproduced the six archived output hashes. This single run
cannot establish repeatability. Both prototypes run separately from the
sparse PCG in `plane`. The sequential `ny = 1024` measurement triggered the explicit
PAUSE gate before any 10-million-DOF trial. Parallel gains are reported only
within their own prototype series; no speedup is deduced between the sequential
trials, the parallel prototype and the integrated engine. The
[article](article/catory.html) reports the same measurements with their limits.

The [reinforced concrete tie](reinforced/README.md) includes a uniaxial model
with Mazars tension damage and a [coupled 2D test](reinforced/validation/tie2d_coupled/README.md).
The 2D solver couples elastic or Mazars tension-damage concrete triangles
to a perfectly bonded elastoplastic steel bar. The reference tie has 31 free
degrees of freedom and eight load steps. At zero Poisson ratio, both concrete
laws match their analytical histories with either local or uniform steel
volume subtraction. Newton can fail on non-affine reloads even when an
equilibrium exists. Experimental validation remains open.

The [reinforced tie spatial verification](reinforced/validation/tie2d_nonaffine/README.md)
and its [results notice](reinforced/validation/tie2d_nonaffine/RESULTATS.md)
with [compact proof](reinforced/validation/tie2d_nonaffine/PROOF.json) report
six elastic numerical cases on three nested meshes: a spatially non-affine
trapezoid and an affine rectangular control. Equilibrium, work and energy
balance, nested-mesh Galerkin identity and the affine control pass; the
trapezoid non-affinity measures strain heterogeneity and is not a solver error.
Concrete is linear elastic and steel stays below yield, so plasticity is not
exercised. There is no convergence order and no experimental or structural
validation. The provenance commits `8442108` and `af585a6` are private
development references without public links, and verifying the stored proof
against the full private report requires that unpublished report.

## Three-dimensional traction at scale

The [T4 traction benchmark](solid/validation/scale3d/README.md) reaches 1,014,300 free
degrees of freedom on a connected cube. The checker recomputed a relative residual
of 5.0e-11 from the displacements. The output was identical at one and eight tasks.
Linear tetrahedra can represent this affine solution exactly. For a case with
substantial discretisation error, see the bending comparison below.

## Comparisons

[comparisons/README.md](comparisons/README.md): `plane`, `solid` and `thermal` against closed
forms, a small independent solve in Python and Cast3M 26.0 run as a black box on the same 14
meshes. Catory and Cast3M fields differ by at most 4.7e-11 in relative terms. That agreement
is about the discrete problem, not its accuracy: coarse tetrahedra in bending are 46 % off in
stress in both. Only numerical syntheses are published; Cast3M is optional and needed only to
regenerate its outputs.

## Output formatting threads

These settings apply to the 1D bar only.

Formatting the rows is the dominant cost of a large run and can use several threads. It is
output work: the finite element computation of the bar is not parallel and does not get faster.
The output bytes are the same for every setting.

| Variable | Default | Meaning |
| --- | --- | --- |
| `CATORY_THREADS` | 4 | 1 to 4096; 1 is sequential. Capped by the Blood pool width (`BLOOD_THREADS`, else the CPUs) |
| `CATORY_PARALLEL_MIN` | 50000 | Outputs with fewer rows stay sequential; 0 to 2^64-1 |
| `BLOOD_THREADS` | CPU count | Width of the Blood thread pool |
| `CATORY_TIMING` | unset | When set, one line of phase times and threads used on stderr |

Invalid values of `CATORY_THREADS` or `CATORY_PARALLEL_MIN` cause exit status 2.
The Blood runtime handles `BLOOD_THREADS` separately. With Blood 0.0.22,
`foo` and `0` did not cause an input error.

### Limits of parallel formatting

- Work is split in blocks of 4096 rows, so a small output uses fewer threads than requested.
- Speedups were measured only on a heavily loaded machine. Gains on small meshes are absent
  or inconclusive. Do not read them as scaling results.
- `make tsan` runs one large case under ThreadSanitizer. It is not a proof of absence of races.

Method, raw results and load are in [perf/README.md](perf/README.md). `perf/bench.py` forces
`CATORY_PARALLEL_MIN=0`, so its figures do not reflect the default threshold.

## Checks

```sh
make check                                        # type check and lint
make bar && python3 -m unittest discover -s tests -v
python3 -m unittest discover -s benchmarks -v
make -C plane check test                          # 2D
make -C solid check test                          # 3D
(cd plane && python3 -m unittest discover -s validation -v)  # bending checker, after the 2D build
make -C thermal check test                        # heat conduction
make -C plastic check test
make -C dynamics check test
python3 -I -m unittest discover -s dynamics/validation -v
python3 -I -m unittest discover -s plastic/chain_validation -v
(cd python && python3 -m unittest discover -s tests -v)
make -C fem check test                            # direct solver
python3 -m unittest discover -s perf/pcg -v       # parallel PCG, after the plane and solid builds
(cd comparisons && python3 -m unittest -v)        # needs NumPy and GNU time, not Cast3M
python3 -m unittest discover -s plane/validation/thermoelastic -v
python3 -m unittest discover -s plane/validation/bilayer -v
python3 -m unittest discover -s plane/validation/le1 -v
python3 -m unittest discover -s solid/validation/scale3d -v
python3 -m unittest discover -s plastic/validation -v
python3 -m unittest discover -s portability -v
python3 -m unittest discover -s article -v
python3 -I article/build.py --check
make tsan                                         # parallel formatting under ThreadSanitizer
make clean bar && python3 -I perf/validate_load.py  # loads of +/-1e308 N up to 1e6 elements
```

The tests run the real binaries and compare them with analytical solutions or with values recomputed in Python. Python 3.9+, standard library only, except the comparisons (NumPy). The bending checker also needs Linux and GNU `/usr/bin/time`.

## Measurements

### Reference results of the 2D and 3D solvers, 27 December 2026

All on one Ryzen 7 3700X (8 cores, 16 logical CPUs, 30 GiB), Linux, Blood 0.0.22, **loaded
by other work**. They are witnesses that the cases run and verify, not scaling figures.

**Pure bending, six meshes up to 263,682 dofs.** Observed orders between the two finest:
2.00 (error without rigid motion), 1.85 (raw error), 1.00 (stress). Recomputed on the
current sources: [plane/validation/results.json](plane/validation/results.json), details in
[plane/README.md](plane/README.md#validation-pure-bending).

**One million degrees of freedom** (1,051,650 dofs, 1,051,647 free, `plane`), one run each,
load 11 to 17:

| PCG | solve s | wall s | CPU s | peak RSS MiB | iterations | true relative residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 thread | 664.9 | 670.0 | 566 | 490 | 12,508 | 4.6e-10 |
| 8 threads | 455.8 | 461.2 | 1014 | 490 | 12,508 | 4.6e-10 |
| sequential witness (previous engine) | | 685.6 | 538 | 489 | 12,551 | 4.7e-10 |

Provenance: these runs were made on the parallel PCG branch (private commit `adcf28e`),
**before** it was merged with the direct solver. They were not re-measured on the current
sources. Data: [perf/pcg/results/ny512.json](perf/pcg/results/ny512.json), with source and
binary hashes. Commands, with a public witness build:
[perf/pcg/README.md](perf/pcg/README.md#reproduce). Eight threads cost about twice the CPU
time, and 4 threads were slower than 1 at 263,682 dofs.

**Direct against PCG** (one loaded run, [fem/DIRECT.md](fem/DIRECT.md)): LDLt was far
faster on slender 2D and 3D meshes and slower on compact 3D ones.

### Historical: serial solver, commit `318f9fc`

These figures predate the parallel formatting. They are not measurements of the current binary.
End to end on `./build/bar`, 27 December 2026: steel bar, `L=2 m`, `A=1e-4 m2`, `E=210 GPa`, `F=1000 N`. Five runs per size after one discarded warm-up.

| Free DOFs | Wall time, median (min to max) | Peak memory | Max `u` error | Max free residual | Reaction error |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 3.0 ms (2.7 to 3.6) | at most 11.4 MiB | 3.7e-15 | 1.4e-13 | 0 |
| 10,000 | 6.3 ms (5.7 to 6.7) | at most 11.4 MiB | 4.0e-14 | 1.4e-12 | 0 |
| 100,000 | 41.6 ms (37.3 to 44.6) | at most 11.4 MiB | 9.5e-15 | 1.4e-11 | 0 |
| 1,000,000 | 759 ms (757 to 863) | 47.7 MiB | 2.5e-12 | 1.4e-10 | 1.1e-16 |

Errors and residuals are normalised, as defined in [benchmarks/README.md](benchmarks/README.md). The raw figures are in [linux-x86_64-318f9fc.json](benchmarks/results/linux-x86_64-318f9fc.json). Its commit id belongs to the private development history; the solver sources and `Makefile` did not change between that commit and the preparation of this text. The public snapshot `958709affccf0e8d10da3d07ba6b2042c28cb1bb` holds the same solver sources and `Makefile`. To reproduce the historical run, build there. On the current tree the following command measures the current binary. Specify a fresh output because the default filename depends on the platform and commit and can match an archived report.

```sh
out=$(mktemp -d) || exit 1
python3 benchmarks/bench.py --output "$out/bar.json"
```

Environment: Linux 7.0.0-48 x86_64, Ryzen 7 3700X (8 cores, 16 threads), 30 GiB, `blood 0.0.22`, clang 23.1.7, Python 3.15.3.

Read these numbers with care:

- The machine was loaded by other processes (load average 11.5 to 14 on 16 threads, not recorded in the JSON). The times are not a reference. An earlier series the same day, before a numerical fix, had a 490 ms median at one million DOFs with one run at 3.6 s. The difference is unexplained: the load was not controlled.
- Times cover the whole process, including text output. Assembly and solution are not separated, and nothing was profiled.
- Below one million DOFs, memory is at the floor of the measuring launcher, so it is an upper bound.
- No convergence order: linear elements are exact at the nodes here, so the errors are rounding only.

### Parallel output formatting, 27 December 2026

One million elements, rows to `/dev/null`, median of 15 rounds, loaded machine (load average
28.94 to 32.77 on 16 logical CPUs): 413 ms with 1 thread, 282 ms with 4, 219 ms with 16. The
sequential finite element part stays near 90 ms at every thread count. See
[perf/README.md](perf/README.md).

## Limitations

- The Python mesh generators cover rectangles, boxes, simple 2D polygons (`catory.polygon.polygon`) and perforated 2D polygons with holes (`catory.polygon.polygon_with_holes`). Other custom meshes require explicit points and connectivity or Gmsh import.
- Mechanics: 2D plane stress and 3D tetrahedra support small-strain von Mises
  elastoplasticity with linear isotropic hardening (`plastic` statements, load
  control by `fractions`, exposed through `PlaneModel` and `SolidModel`).
  Unidirectional thermal strain is available for plane stress on T3 elements
  (with isotropic mechanical materials assigned per cell or globally) and for
  linear 3D T4 elasticity (global `E`, `nu`, optional per-element `alpha`).
  There is no deformation feedback into conduction.
- Conduction is isotropic (steady with optional Robin convection, or Backward Euler transient with consistent heat capacity). The thermal text format accepts a conductivity (and heat capacity in transient mode) per element.
- Assembly, checks, stresses and text output are sequential. The direct solver is
  single-threaded, its skyline storage grows fast on compact 3D meshes, and its memory limit
  does not cover the model or the sparse matrix. `thermal` has no parallel solve.
- Million-dof tests cover [2D bending](plane/validation/bending-multi-ny512-t4.json) and
  [3D traction](solid/validation/scale3d/README.md) on a shared Linux machine.
  Neither test exercises thermal coupling. The isolated matrix-free prototype
  reached 4,200,450 total DOFs, of which 4,200,447 free, at `ny = 1024` on one
  thread in a single trial and stopped at PAUSE before 10 million DOFs; that
  prototype is not the integrated `plane` engine.

The points below concern the 1D bar.

- Uniform 1D bar, one end load. No mesh input.
- The element stiffness `E*A*n/L` must be a normal `f64`, and with `n > 1` twice that value too, even if `u` itself would be representable.
- Assembly and solution of the bar are sequential.
- Measured on Linux only. No Mac measurement is included.

## Multicore performance

The one-thread run is the reference for correctness and timing. Multithreading on CPU is a
design requirement; today it covers the conjugate gradient of `plane` and `solid`
(computation) and the bar's output formatting (not computation). Assembly is not parallel.
Measurements report wall time, peak memory, speedup and numerical error across thread
counts on the same hardware, with the phases measured separately.

## Roadmap

General 3D meshing and higher-order mesh import; sizes beyond one million degrees of freedom, 3D included, parallel assembly, and measurements on an idle machine and on macOS are next.
