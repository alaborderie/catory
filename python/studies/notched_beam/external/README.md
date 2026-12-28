# External scientific validation kit: notched beam

This folder is an offline, reproducible kit for an external checker to audit
the three-point bending study of `python/studies/notched_beam/`. It is
prepared without being sent. It performs no network access, no compilation,
no solver run and no redistribution of the experimental archive. The kit
contains no experimental samples and no precomputed scientific results.
Every number used by its tests is a synthetic fixture. No external
validation has been acquired: the kit has not been sent, no external checker
has run it, and passing the synthetic tests validates only the kit. In the
current study the complete 20-step Ep121 control solves with the recovered
spectral Newton state machinery; the kit still supports and tests both
failed-control and completed-control records.

The parent [study guide](../README.md) defines the physical model and the
existing commands. This kit authenticates locally extracted records,
recomputes the Ep134 calibration, audits histories and energy balances, and
verifies calibration reports against real records and histories. The
original archive must be obtained separately by the external checker from
<https://doi.org/10.5281/zenodo.24785838>.

## 1. Specimen roles and authentication

| Specimen | Role in the study | Category | Use in the fit |
| --- | --- | --- | --- |
| Ep134 | calibration | calibration | only specimen allowed to fit the scalar |
| Ep235 | same-size control | control | frozen parameters, never fitted |
| Ep121 | size-transfer control | control | frozen parameters, never fitted |

All three measured peaks had already been inspected before this role
assignment. These are non-blind exploratory checks, not a blind validation.
A control may fail explicitly; a failed control has no peak or discrepancy
metrics and does not erase completed calculations on other specimens. The
previous build failed the complete Ep121 control at fraction 0.95 (Newton
limit); the current build completes it for both direct and PCG without
relaxing tolerances or thresholds. The historical failure fixture is kept
in the synthetic tests, and the 18-step partial Ep121 run remains a distinct
partial record.

`extract.py` checks the official archive SHA-256 (`842e7d8e…`). In addition,
the kit stores only SHA-256 fingerprints of the canonical SI fields of each
extracted record, not the data. A record with changed samples (for example
doubled Ep134 forces), geometry, role, count, source, member or fingerprint
is refused even without the archive. With `--archive` the kit also calls
`extract` on the pinned ZIP and requires exact agreement with the record.

Units are SI throughout: N, m, s, J, J/m² and m for `Gc` and internal length.
The extractor converts kN and mm without sign, tare or self-weight
correction. Initial readings and small CMOD reversals are kept in
acquisition order. Machine travel is not beam deflection; laser deflection
is not available.

## 2. Lightweight automated checks (no solver, no archive)

From the repository root, bounded to 60 s:

```sh
timeout 60s bash -c 'ulimit -c 0; ulimit -v 1048576; ulimit -f 4096;
  python3 -I -m unittest discover -s python/studies/notched_beam/external \
  -p "test_*.py" -v'
```

The 21 synthetic tests cover record authentication, roles, exact reference
protocol, deterministic mesh reconstruction and platen placement, controls
matched to the recomputed Ep134 calibration, reference and control energy
gap criteria, declared solver residual bounds, energy identities and
elastic half-force-times-travel, damage irreversibility, unilateral platen
complementarity, malformed points, accounting for the partial Ep121 run,
completed-control reports, historical failed-control fixtures, report
limitations in success and failure with and without a short case, report
verification against records/histories, refusal of tampered
metrics/peaks/parameters/failed-control fields, omitted interpolated
series, and exit codes 0/1/2. Passing them validates only the kit, not a
physical result.

## 3. Producing local artifacts

The external checker obtains `zenodo.24785838.zip` locally, runs `extract.py`
for all three specimens, builds the `plane` solver cleanly, and runs the
existing study commands. Keep raw extracted records, simulation fields and
comparison files **local**; do not commit or redistribute the archive or
extracted samples. The current study reproduction built commit
`ba421d3436cfcd2541d3f28d42e6e649d7deff66` (source blob
`fb7b84feaa97766cc35b66deb4aa60fb70bef9e5`, source SHA-256
`fa76996d8145acd2abbba308eda4f50bf68689d24ed84a1c477405e463aee881`) with
a clean `plane/build`; the rebuilt binary SHA-256 is
`fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`.

```sh
study=python/studies/notched_beam
make -C plane clean && make -C plane plane
for specimen in Ep134 Ep235 Ep121; do
  python3 -I "$study/extract.py" zenodo.24785838.zip "$specimen" \
    > "/tmp/$specimen.json"
done
PYTHONPATH=python python3 "$study/peak_fit.py" zenodo.24785838.zip \
  --timeout 1800 > /tmp/fit.json
```

With the current recovered solver `peak_fit.py` exits 0 and `/tmp/fit.json`
contains the three solved cases: Ep134 calibration, Ep235 same-size control
and Ep121 size-transfer control, all with method direct. With the historical
failed-control build it exited 1 and contained no Ep121 metrics. Keep this
report local until audited, then return only the audit report. For the
second solver on the large specimen, add `--pcg-large` to the same command;
the full 20-step Ep121 direct and PCG histories agree on global forces and
energies to roundoff and differ by selecting mirror-related local damage
branches after the jump.

The exact Ep134 reference is generated with the default protocol
`h = 0.01 m`, `Gc = 100 J/m²`, `ell = 0.01 m`, `eta = 1e-5`, aligned
`0.02 m` unilateral platen and 20 uniform increments of 5 µm to 100 µm:

```sh
study=python/studies/notched_beam
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip \
  /tmp/ep134-reference.json --unilateral --align-pad
```

The fitted/control histories use the parameters printed by the existing
`peak_fit.py` run (`Gc` and final travel), the same `--unilateral
--align-pad` options and 20 steps. Ep121 full now completes all 20 steps:

```sh
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip \
  /tmp/Ep134-case.json --unilateral --align-pad --gc 9.51638246386917 \
  --travel 3.084863443309796e-5 --steps 20
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip \
  /tmp/Ep235-case.json --specimen Ep235 --unilateral --align-pad \
  --gc 9.51638246386917 --travel 3.084863443309796e-5 --steps 20
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip \
  /tmp/Ep121-case.json --specimen Ep121 --unilateral --align-pad \
  --gc 9.51638246386917 --travel 3.084863443309796e-5 --steps 20 \
  --timeout 1800
```

The separate Ep121 short run uses 18 increments of the same nominal step
(90 % of fitted travel). It is a partial history and **cannot replace the
complete 20-step control**:

```sh
PYTHONPATH=python python3 "$study/bending_path.py" zenodo.24785838.zip \
  /tmp/Ep121-short.json --specimen Ep121 --unilateral --align-pad \
  --gc 9.51638246386917 --travel 2.7763770989788168e-5 --steps 18 \
  --timeout 900
```

Appending `--comparison FILE` writes local comparison JSON containing
interpolated experimental series. Such files, extracted `*.json` records and
simulation cases with nodal fields **stay local** and must not be shared.
Audit reports omit interpolated experimental and simulated series; they keep
only domains, grid metadata, aggregate metrics and peaks for local review
before returning them.

## 4. Audit commands

```sh
study=python/studies/notched_beam
A="$study/external/audit.py"

# Records were extracted locally above; authenticate each one
# (optional archive cross-check; omit --archive to use pinned fingerprints)
python3 -I "$A" record /tmp/Ep134.json --archive zenodo.24785838.zip
python3 -I "$A" record /tmp/Ep235.json --archive zenodo.24785838.zip
python3 -I "$A" record /tmp/Ep121.json --archive zenodo.24785838.zip

# Reference audit: exact h=.01, Gc=100, aligned unilateral platen, 20 steps
python3 -I "$A" reference /tmp/Ep134.json /tmp/ep134-reference.json \
  --archive zenodo.24785838.zip

# Recompute calibration parameters from Ep134 record and reference
python3 -I "$A" fit /tmp/Ep134.json /tmp/ep134-reference.json

# Full calibration/control histories must match the recomputed parameters
python3 -I "$A" history /tmp/Ep134.json /tmp/Ep134-case.json \
  --reference /tmp/ep134-reference.json
python3 -I "$A" history /tmp/Ep235.json /tmp/Ep235-case.json \
  --reference /tmp/ep134-reference.json --calibration /tmp/Ep134.json
python3 -I "$A" history /tmp/Ep121.json /tmp/Ep121-case.json \
  --reference /tmp/ep134-reference.json --calibration /tmp/Ep134.json \
  --archive zenodo.24785838.zip
python3 -I "$A" history /tmp/Ep121.json /tmp/Ep121-short.json \
  --reference /tmp/ep134-reference.json --calibration /tmp/Ep134.json \
  --archive zenodo.24785838.zip

# Verify the complete calibration report against records and histories
python3 -I "$A" fit-report /tmp/fit.json \
  --reference /tmp/ep134-reference.json \
  --record Ep134=/tmp/Ep134.json --record Ep235=/tmp/Ep235.json \
  --record Ep121=/tmp/Ep121.json \
  --case Ep134=/tmp/Ep134-case.json --case Ep235=/tmp/Ep235-case.json \
  --case Ep121=/tmp/Ep121-case.json \
  --short-case /tmp/Ep121-short.json --archive zenodo.24785838.zip
```

`fit-report` requires all three authenticated records, the Ep134 reference
and the history of every solved case. The commands `fit`, `history` and
`fit-report` first require `audit_reference(... )["passed"]` to be true,
including the mesh, residual and relative energy-gap criteria, and refuse a
reference that fails the reference audit. `fit` and `fit-report` expose the
reference gap maxima, criteria and checks in their JSON reports.
`fit-report` then recomputes the Ep134 scaling and each solved case with
`peak_fit.summarize`, then refuses any discrepancy in parameters, `Gc`,
final travel, uniform grid, peaks, common domain, RMS/bias/maximum residual,
peak position or relative peak error. `peak_at_boundary` is recalculated
from the full-history force maximum, never trusted from the case or report
flag; an inconsistent flag is refused, including when case and report are
falsified together. A short Ep121 run is reported separately under
`short_control`; it never becomes or substitutes for a complete control.
When all three cases are solved, the complete `fit-report` exits 0 with
`all_cases_solved: true` and an empty `failed_controls`, while a supplied
short run stays under `short_control` with `complete_control: false` and
`cannot_replace_full_control: true`. Failure declarations remain unverified
(`declared_failures_unverified: true`): the audit reports a declared failed
control as incomplete, not as a proven failed run. The static limitation
text is neutral in both outcomes: it distinguishes completed or explicitly
failed controls from an optional partial short case, and states that no
audit establishes fracture validation. The structured fields
(`all_cases_solved`, `failed_controls`, `short_control`) report the actual
outcome.

`history` requires the reference and, for a control, the Ep134 calibration
record. It recomputes the fitted `Gc` and final travel and refuses a control
that uses other values, a different mesh size, width, bilateral loading,
step count or non-uniform travel grid. The partial Ep121 run is marked
`run_scope: Ep121_short_partial`, `complete_control: false` and
`cannot_replace_full_control: true`; the complete 20-step control is marked
as full. A record or case that is not a JSON object is refused with exit
code 2, without traceback.

### Exit codes

- `0`: valid audit and all automated checks pass (for `fit-report`, all
  three cases are solved).
- `1`: valid input, JSON report on stdout, but a history check failed, or
  `fit-report` has an explicitly failed control (`all_cases_solved: false`,
  `failed_controls` listed). A short Ep121 run does not remove that failure
  and cannot replace the full control.
- `2`: refused input (invalid JSON, missing field, malformed or empty point,
  non-finite value, wrong specimen/role/geometry/fingerprint, tampered
  samples, wrong calibration `Gc`/travel/grid/reference protocol, failed
  control carrying metrics, missing required history, no common domain).
  Diagnostic on stderr, stdout empty, nothing partial emitted.

## 5. Force-CMOD grid, common domain and peaks

The audit reuses `../comparison.py` unchanged. Only `force_N` versus
`cmod_m` is compared. For each series, only the first strictly increasing
CMOD segment crossing a target is interpolated linearly in acquisition
order, without sorting, smoothing, correction or extrapolation. The grid is
101 uniform inclusive points on the single contiguous intersection of the
increasing-crossing CMOD intervals. Residuals are simulated minus
experimental; bias is their mean, RMS their root mean square, and maximum the
largest absolute residual.

Peaks are **full-series maxima** from the observed record and simulated
history, with first occurrence on a tie. `observed_peak_in_domain` locates
the observed peak relative to the common domain. The interpolated bias, RMS
and maximum residuals cover only that common domain: for Ep134 and the
complete Ep121 control the observed peak lies above the common domain
(`outside_above`), yet the full-series relative peak error is still reported
because the simulated peak is interior. It is therefore incorrect to present
the RMS as covering the observed peak. For a simulated peak on a boundary
(for example the short Ep121 run), `peak_at_boundary` is true and no relative
peak error is reported. This audit never extrapolates or allows a short
history to claim an experimental peak inside a restricted domain.

## 6. Energy balance and equilibrium

For each simulated history step the audit independently checks:

- strictly increasing positive travel on the uniform protocol grid;
- vertical force balance `left_N + right_N - force_N` (absolute 1e-5 N or
  relative 1e-9), plus agreement with declared `force_imbalance_N`;
- damage in `[0, 1]` and non-decreasing per node across steps;
- trapezoidal work recurrence from the load path and `force_N`;
- fracture energy recomputed from the nodal damage field with the T3 AT2
  surface functional and edge-midpoint quadrature using the case mesh,
  thickness, `Gc` and internal length;
- elastic energy against `force_N * travel_m / 2` (relative tolerance 1e-8);
  the observed relative deviations on the study histories are around 1e-11;
- unilateral platen complementarity: non-negative non-tensile pressures and
  gaps, pressure sum equal to force, and no positive pressure with a gap;
- identity `work_gap_J = work_trapezoid_J - elastic_J - fracture_J`;
- declared accepted relative solver residuals, with separate inclusive
  bounds from `plane/src/at2_spectral.blood`: `mechanical_residual <=
  1e-10` and `damage_residual <= 1e-9`, both finite and non-negative. Real
  protocol histories stay below `9.61e-11` mechanically and `9.98e-11` in
  damage; the intermediate `1.0936e-10` (the historical failed-build Ep121
  mechanical residual at fraction 0.95) is rejected mechanically but
  accepted as damage, and `1e9` is rejected in both fields;
- relative energy gap `r = |work - elastic - fracture| / (elastic +
  fracture)`: empirical thresholds specific to these protocol histories,
  `r <= 0.1 %` before the first full-series force peak and `r <= 5 %`
  globally. The smooth pre-peak protocol histories stay below `0.07 %`,
  while the discrete trapezoidal discrepancy around the damage jump is
  about `3.27 %` for Ep134/Ep235 and `4.94 %` for the complete Ep121 control
  (steps 19 and 20: `4.85 %` and `4.94 %`, close to the unchanged 5 %
  global bound). These thresholds do **not** guarantee detection of
  every coherent load rescaling: a `+2 %` load (`1.02x`) with recomputed gap
  passes and can bias `Gc` by about `-3.88 %` (`1 / 1.02² - 1`); `1.1x` is
  refused with about `0.65 %` before peak and `11 %` globally. The criteria,
  empirical scope and observed maxima are reported by `history`, `fit` and
  `fit-report`; `fit` and `fit-report` refuse before use any reference that
  fails them.

The mesh is reconstructed deterministically from the protocol geometry,
`h = 0.01 m` and aligned `0.02 m` platen width with the existing
`mesh_writer`, independently of the solver. Points, cells, notch, area and
platen node indices must match exactly; doubled coordinates, a one-cell mesh
or a platen placed on bottom nodes are refused even if energies are
recomputed consistently. The report lists mesh node/cell counts and
confirms the reconstruction match.

The report gives the largest absolute gap and its relative ratio, before
peak and globally. A nonzero gap is reported, not hidden or forced to zero:
near the load drop the model is not claimed to conserve energy, and no
convergence or fracture-validation claim follows.

The opening `cmod_m` is read from the simulation history and used by the
comparison; nodal displacements are not stored in the case JSON, so the kit
cannot independently recompute or certify the opening field. Similarly,
Young modulus `37 GPa` and Poisson ratio `0.21` are fixed inside the solver
model and are not stored in the history JSON, so they are not independently
checked. Declared solver residuals, solver method and convergence failures
are declarative fields: the kit checks their schema and bounds, but cannot
prove that a solver actually ran, converged or failed without rerunning it.
A control declared failed is therefore reported explicitly with exit code 1
and no metrics, never as a pass. These limits are explicit in reports and
missing required fields are refused rather than skipped.

## 7. Scope and further limits

- The single scalar fit is on Ep134 only and depends on mesh, load grid,
  boundary conditions and assumed internal length. The effective `Gc` is
  not an independent measurement of fracture energy.
- The previous build's 20-step Ep121 control failure (Newton limit at
  fraction 0.95) remains a historical failed-control fixture reported with
  exit code 1 and no invented metrics. With the current recovered solver
  both direct and PCG complete the 20-step control: the audit accepts it
  with exit code 0, `all_cases_solved: true`, and the same frozen parameters
  and thresholds, while the energy gap stays close to the 5 % bound at
  steps 19 and 20. The 18-step 90 % travel run is still partial, is labelled
  as such and cannot replace the complete control.
- The complete Ep121 control shows that the model underpredicts the
  measured peak (2,445.56 N vs 2,836.06 N) and leaves the load drop
  unresolved; direct and PCG global responses agree but their localized
  damage fields select mirror-related branches. The localized side is not
  predicted. Machine travel, laser deflection, crack propagation and
  post-peak validation are outside this kit. The homogeneous plane-stress
  model and aligned unilateral platen do not explain every observed opening
  shift; no physical conclusion follows from a single audit pass.
- An external checker should return only the JSON reports produced by the
  audit commands, with exact commands and environment, after local review.
  Raw archive data, extracted sample rows, nodal simulation cases and local
  comparison files with interpolated experimental series must remain local.
