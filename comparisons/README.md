# Catory against closed forms, an independent solve and Cast3M

Two records: closed forms and a Python oracle (`run.py`, `results.json`), then Cast3M 26.0 as a
black box (`cast3m.py`, `cast3m_results.json`, [section below](#cast3m-260-black-box)).

Four cases, run on the `plane`, `solid` and `thermal` binaries built by `blood build`.
Each result is compared with a closed-form solution and with a second solve written
in Python. These are comparisons of **fields**. Nothing here ranks languages or solver
speed; times and memory are recorded for the Catory binaries only.

```sh
(cd comparisons && /usr/bin/python3 -B -m unittest -v)  # self-contained tests, no Cast3M
/usr/bin/python3 -B comparisons/run.py                  # build, run, compare, rewrite results.json
```

Linux, GNU `/usr/bin/time`, Clang, Blood (`BLOOD=/path` to override) and a Python with
NumPy. No network and no other package. The exit status is 0 only when every criterion
below holds. The tests build the binaries themselves and use synthetic data only.

Only numbers computed by this project are published. Cast3M output files (CSV, `run.json`)
and logs are not.

## Cases

SI units. `T3`/`T4` are linear triangles and tetrahedra. Temperatures in degrees C.

| Case | Problem | Data | Closed form |
| --- | --- | --- | --- |
| `lame_plane` | thick cylinder under internal pressure, plane stress, quarter model | a 0.1 m, b 0.2 m, t 0.01 m, p 100 MPa, E 210 GPa, nu 0.3 | `u_r = p a² ((1-nu) r + (1+nu) b²/r) / (E (b²-a²))`; `s_r, s_t = p a² (1 ∓ b²/r²) / (b²-a²)` |
| `bending_solid` | pure bending of a prism, 3D | L 1 m, H = B = 0.5 m, peak stress 100 MPa | `sxx = E k y`; `u = k x y`, `v = -k (x² + nu (y² - z²))/2`, `w = -nu k y z` |
| `annulus_thermal2d` | radial conduction, quarter annulus | a 0.1 m, b 0.2 m, t 0.01 m, k 15 W/(m K), 100 and 20 °C | `T = Ta + (Tb - Ta) ln(r/a) / ln(b/a)` |
| `slab_thermal3d` | slab with source and entering flux | L 0.1 m, section 0.05 m square, k 15, T0 20 °C, Q 1 MW/m³, q 50 kW/m² | `T = T0 + (q + Q L) x/k - Q x²/(2k)` |

The pressure is applied to the straight edges of the polygonal inner boundary, so
`lame_plane` includes a geometric discretisation error.

## Reference status

The thick-cylinder solution is the classical one attributed to G. Lamé (*Leçons sur la
théorie mathématique de l'élasticité des corps solides*, 1852). The other three are
textbook solutions. **No bibliographic source was opened**: the work was done offline,
so no page or equation number is given and the attribution is unchecked. What is checked
is the mathematics: the tests verify by central differences that each field satisfies its
balance law and constitutive law. Boundary conditions are not tested separately; the
mesh convergence against the closed form covers them indirectly. No published numerical
benchmark (NAFEMS or other) is reproduced, as none was available locally.

## Independent solver

`oracle.py` is a **test oracle**, not a product: dense assembly in NumPy, shape gradients
from the inverse of each element's `[1 x y (z)]` matrix, solved by LAPACK LU. It does not
use the Catory Python package, the conjugate gradient or any Blood source. It was written
for this comparison by the same author as the comparison, from the same textbook element
formulation: it can expose an implementation error, not an error in the choice of method,
and it is not a third-party finite element code. It reads the same Python model data as
the model-file writer.

Availability on the machine used: SciPy, CalculiX, Elmer, FreeFEM, Code_Aster and FEniCS
were not found. NumPy and LAPACK were.

## Criteria and definitions

- `against_oracle`: largest absolute gap over the largest magnitude, for nodal values,
  element stresses or heat fluxes. For reactions, the largest gap on prescribed dofs over the
  largest of those reactions and of the applied nodal forces (not of the loads that come from
  sources and fluxes). At most `1e-7`.
- `residual_independent`: `||K u - f||` on free dofs over `||f - K u_D||`, with the
  oracle's `K`, `f` and the printed `u`. At most `1e-8`.
- `against_analytic`: relative RMS error of nodal values (`primary`), and of element
  values against the exact field at the centroid, weighted by element size
  (`secondary`). Neither is an L2 norm of the finite element field. Both must decrease
  at each refinement; the order between the two finest meshes must reach 1.5 and 0.8.
- `support_heat`: heat through one prescribed boundary against its exact value
  (reported, no threshold).
- `wall_s`: median, min and max over 5 runs of the whole process, including the GNU
  `time` launcher, reading the model and writing the text output. `peak_rss_KiB`: largest
  maximum resident set of the runs.

## Results

Full data, versions, commands and hashes: [results.json](results.json). Finest mesh of
each case:

| Case | dofs | primary error | order | secondary error | order | gap to oracle | residual | wall s | peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lame_plane` | 4,290 | 5.30e-04 | 2.01 | 2.34e-02 | 0.99 | 1.5e-11 | 4.8e-11 | 0.18 | 5.0 |
| `bending_solid` | 7,623 | 4.56e-02 | 1.72 | 2.24e-01 | 0.88 | 1.7e-10 | 4.8e-11 | 0.52 | 13.0 |
| `annulus_thermal2d` | 2,145 | 6.94e-06 | 1.97 | 5.60e-03 | 1.00 | 4.6e-11 | 9.7e-12 | 0.02 | 4.3 |
| `slab_thermal3d` | 1,377 | 2.36e-04 | 2.18 | 1.22e-02 | 0.98 | 7.8e-12 | 3.5e-11 | 0.04 | 5.5 |

AMD Ryzen 7 3700X 8-Core Processor, 16 logical CPUs, Linux 7.0.0-48-generic x86_64, blood 0.0.22 (#22a8a91f, store vintage #97d9c993), `--opt 2`,
Homebrew clang version 23.1.7, Python 3.14.4, NumPy 2.3.5, LAPACK 3.12.1.
The 1-minute load average was 17.1 before and 11.4 after, one series: **times are not a
benchmark**.

Measured on 27 December 2026 on the solver sources whose `sources_sha256` starts with
`90985f1e` (parallel conjugate gradient and sparse direct solver integrated; these runs use
the default one-thread conjugate gradient). The binaries are built locally, since the
repository publishes no binary.

Earlier records are kept unchanged in `history/`:
[results-fb24910d.json](history/results-fb24910d.json) (sources of the public snapshot
[a7a374a](https://github.com/alaborderie/catory/commit/a7a374a1475f570667dd0ff5ee97be912d968e2d))
and [cast3m_results-03da5c62.json](history/cast3m_results-03da5c62.json). The latter digest
included three local Python bytecode files under `fem/`. Excluding them reproduces
`90985f1e` with the same solver sources. The current digest covers `workspace.blood`
and files under `fem/`, `plane/src/`, `solid/src/` and `thermal/src/`, excluding
`.blood/`, `__pycache__/` and `.pyc` files.

## Limits

- One material and one mesh family per case, structured meshes only. Nothing about
  distorted meshes, singularities, `nu` near 0.5 or large models. The largest model has
  7,623 dofs because the oracle is dense (several GiB of memory at twice that size).
- **`bending_solid` passing its criteria does not make it accurate.** Linear tetrahedra lock
  in bending: the finest mesh, `10`, still has a 4.56 % displacement error and a **22.36 %
  stress error**. Meshes `2, 4, 8` alone gave a stress order of 0.76, below the 0.8
  criterion; it passes only since the mesh `10` was added. The criterion was not changed.
  `/usr/bin/python3 -B comparisons/run.py --bending 12 16 20` continues the refinement with
  Catory and the closed form only (no dense oracle) and leaves `results.json` untouched.
  Measured with it: stress error 18.92, 14.43 and 11.64 % and displacement error 3.31, 1.98
  and 1.33 % for the meshes `12, 16, 20`.
- Catory and the oracle agreeing shows that they solve the same discrete problem. Only
  the closed forms say anything about the accuracy of that problem.

## Cast3M 26.0, black box

```sh
# Optional: needs a Cast3M installation of your own. Writes comparisons/cast3m_data/.
CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run
# All 14 meshes against the stored outputs. Writes no result.
/usr/bin/python3 -B comparisons/cast3m.py verify [--data DIR]
# The same, then rewrite cast3m_results.json.
/usr/bin/python3 -B comparisons/cast3m.py compare [--data DIR]
```

The launcher is called as `$CAST3M case.dgibi` and must print the Cast3M output on standard
output. `run.json` records its file name and `CAST3M_PLATFORM` if set; nothing is assumed
otherwise. The launcher and platform stay local. The synthesis retains only the numeric
Cast3M version string (such as `2026.0`), exit status, error level and input digest from
each `run.json`. A missing or malformed version invalidates the run.
`verify` and `compare` need Blood and NumPy, not Cast3M. With any of the 56 files
missing they compare nothing, write nothing and exit 2; a failed criterion exits 1.

**Setup of the published numbers.** The stored Cast3M outputs were produced once, with
Cast3M 2026.0 for macOS arm64 in a local, disposable QEMU guest without network, through a
`cast3m-mac-arm64` launcher. The launcher disables networking and uses a temporary disk
snapshot. Its QEMU binary reported version 10.2.1 when checked after the runs. No native Mac
timing or speed comparison is available. Cast3M was not rerun when Catory's results were
recomputed: `data_sha256` in the JSON identifies the outputs compared. The machine in
`catory_environment` is the one that ran Catory. Cast3M is used only through its command
line: the Gibiane programs are generated by `cast3m.py`, written for this comparison, and no
CEA source, other project or guest content was read. Raw logs are not kept.

**Same discrete problem.** Cast3M gets the nodes, triangles or tetrahedra, material, imposed
values and nodal loads of the model; its printed coordinates and element centroids must equal
the model's. Units are SI (m, Pa, N, W, degrees C). Conventions that differ:

- Loads from pressure, traction, heat source and heat flux are turned into nodal values in
  Python (`cases.py`, `oracle.py`). Cast3M's own load operators are **not** tested.
- Plane conduction in Cast3M runs per metre of depth; its reactions are multiplied by the
  thickness. Its `GRAD` gives the temperature gradient, and the flux is `-k grad T`.
- Cast3M writes reactions on prescribed dofs only. Element values are those of point 1, the
  elements being linear.

**Added cases.** `bar_tension`: 1 m by 0.1 m bar, 100 MPa, distorted T3 mesh. `patch_t3`:
distorted unit square with a linear displacement imposed on its boundary. A linear triangle
represents both exact fields, so both programs must match them within `1e-8`.

**Results.** Gaps are relative, as `against_oracle` above, with Cast3M as the reference; all
pass `1e-7`. Errors are those of Cast3M against the closed form (nodal, element).

| Case | level | elements | nodal gap | element gap | reaction gap | nodal error | element error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bar_tension` | 2 | 32 | 8.1e-13 | 1.5e-11 | 1.5e-11 | 9.93e-15 | 6.36e-15 |
| `bar_tension` | 4 | 128 | 1.9e-12 | 1.1e-11 | 1.1e-11 | 6.84e-13 | 4.95e-14 |
| `patch_t3` | 4 | 32 | 1.1e-14 | 4.6e-13 | 1.5e-13 | 2.37e-15 | 1.29e-15 |
| `lame_plane` | 8 | 256 | 2.6e-12 | 1.0e-11 | 9.0e-12 | 8.53e-03 | 9.15e-02 |
| `lame_plane` | 16 | 1024 | 2.8e-12 | 1.6e-11 | 1.1e-11 | 2.13e-03 | 4.66e-02 |
| `lame_plane` | 32 | 4096 | 2.5e-12 | 1.5e-11 | 1.1e-11 | 5.30e-04 | 2.34e-02 |
| `bending_solid` | 2 | 96 | 2.8e-12 | 2.0e-11 | 8.0e-12 | 4.47e-01 | 6.46e-01 |
| `bending_solid` | 4 | 768 | 1.8e-12 | 1.8e-11 | 2.5e-11 | 2.00e-01 | 4.62e-01 |
| `annulus_thermal2d` | 8 | 256 | 8.9e-14 | 1.5e-12 | 8.2e-13 | 1.04e-04 | 2.24e-02 |
| `annulus_thermal2d` | 16 | 1024 | 6.5e-13 | 2.4e-11 | 1.3e-11 | 2.71e-05 | 1.12e-02 |
| `annulus_thermal2d` | 32 | 4096 | 8.4e-13 | 4.6e-11 | 2.6e-11 | 6.94e-06 | 5.60e-03 |
| `slab_thermal3d` | 2 | 96 | 4.4e-13 | 1.8e-12 | 5.5e-13 | 4.57e-03 | 4.67e-02 |
| `slab_thermal3d` | 4 | 768 | 4.7e-13 | 2.7e-12 | 8.7e-13 | 1.07e-03 | 2.41e-02 |
| `slab_thermal3d` | 8 | 6144 | 1.5e-12 | 7.8e-12 | 5.3e-12 | 2.36e-04 | 1.22e-02 |

Both solvers agree within the stated tolerance on these meshes. Mesh error remains large: on `bending_solid` level 4 both are 20 % off in displacement and 46 % in stress.

**Not run.** `bending_solid` level 8 (6,144 tetrahedra) stopped at the launcher's 600 s limit,
and level 10 was not tried. Before the program merged objects in blocks of 32, the 4,096
triangle and 6,144 tetrahedron inputs ended with exit status 137 in the 1 GB guest.

**Data.** `cast3m_data/<case>/<level>/` holds `nodes.csv`, `elements.csv`, `reactions.csv` and
`run.json` (Cast3M version, exit status, error level, hash of the generated input). It is not
published: without your own Cast3M run, `verify` fails and the published synthesis,
[cast3m_results.json](cast3m_results.json), cannot be re-derived. `verify` refuses data whose
hash differs from today's generator. The reader rejects an abnormal end, any `ERREUR`, and
missing, duplicate, non-finite or misplaced values; `test_cast3m.py` checks this, the
verification command and the published syntheses without Cast3M.

## Another solver

1. `/usr/bin/python3 -B comparisons/run.py --export DIR` writes
   `DIR/<case>/<level>/model.txt`: nodes, connectivity, prescribed values, nodal forces,
   sources and fluxes, ids from 1, SI units. Format: the solver READMEs.
2. Enter exactly that mesh, without remeshing, with linear elements, plane stress for
   `lame_plane`, the thickness of the file and the same numbering.
3. Write beside each model `nodes.csv` (header, then `id,ux,uy[,uz]` in m or `id,T`) and
   `elements.csv` (`id,sxx,syy,sxy` in Pa for 2D; `id,sxx,syy,szz,sxy,syz,szx` for 3D;
   `id,qx,qy[,qz]` in W/m² with `q = -k grad T`).
4. `/usr/bin/python3 -B comparisons/run.py --external DIR` prints the field gaps and errors.
   No threshold is applied. Record the version, element type and options.
