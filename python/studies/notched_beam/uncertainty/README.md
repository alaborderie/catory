# Offline quantitative confrontation: Ep121 and Ep235 controls

This folder contains a reproducible, solver-free re-analysis of preserved
Catory notched-beam outputs against locally extracted experimental records.
It keeps the Ep134 calibration separate. It does not run a solver, compile,
download, use a VM or modify the parent study. The committed
[`results.json`](results.json) is a cleaned aggregate: it contains no
experimental samples, interpolated series, individual specimen curves,
nodal damage fields or simulated point/cell arrays.

The specimen roles are **non-blind**: all three measured peaks were known
when roles were assigned. Ep134 is calibration only, Ep235 is a same-size
control and Ep121 is a size-transfer control. No parameter is fitted to
Ep235 or Ep121, and no control result enters the Ep134 fit.

## Reproducible script and preserved inputs

`confrontation.py` verifies the archive fingerprint with `extract.py`,
recomputes the Ep134 peak scaling from the preserved `Gc = 100 J/m2`
reference, checks it against the preserved `peak_fit.py` report, reads the
verified archive's individual half-notched/fifth-notched/un-notched records
to recompute the 12 experimental group dispersions, validates every supplied
control history and solver fingerprint against the frozen calibration
parameters, and writes only aggregates. Raw inputs stay outside the
repository.

For a read-only review, inspect the controls and diagnostics in
[`results.json`](results.json). To replay the calculations offline, run
from the repository root with the input variables set to the verified
archive and preserved Catory outputs. The manifest and h8 history are
inputs. The new aggregate goes to a fresh temporary directory.

```sh
study=python/studies/notched_beam
out=$(mktemp -d) || exit 1
python3 -I "$study/uncertainty/confrontation.py" \
  --archive "$ARCHIVE" \
  --reference "$EP134_REFERENCE" \
  --fit "$FIT_REPORT" \
  --calibration-case "$EP134_CASE" \
  --case Ep235-h10-direct="$EP235_CASE" \
  --case Ep121-h10-direct="$EP121_DIRECT" \
  --case Ep121-h10-pcg="$EP121_PCG" \
  --case Ep121-h20-direct="$EP121_H20" \
  --case Ep121-h15-direct="$EP121_H15" \
  --case Ep121-h12p5-direct="$EP121_H125" \
  --case Ep121-h8-direct="$study/mesh_refinement/h8_direct.json" \
  --case Ep121-h10-refined28-direct="$EP121_REFINED28" \
  --provenance "$study/uncertainty/provenance.json" \
  --output "$out/results.json"
```
The committed portable [`provenance.json`](provenance.json) manifest maps every
labelled input file to its SHA-256 and verified Catory solver binary SHA-256
(10 preserved external outputs plus the committed h8 file); it contains
logical roles only and no local paths. The script verifies each supplied
file's SHA-256 against the manifest and takes the solver fingerprint from the
manifest, not from a command-line declaration. `results.json` records the
manifest SHA-256, all input SHA-256 values, record fingerprints, archive
SHA-256 and full solver fingerprints in `inputs` and `solver_fingerprints`.
The h8 input is the committed per-step aggregate
`../mesh_refinement/h8_direct.json`; its internal solver and input SHA-256
are cross-checked against the manifest, travel is reconstructed as fraction
times final travel, and its nodal fields are absent. The other cases are full
preserved simulation JSON files. The original archive and extracted samples
are never copied here.

### Missing dependencies for a third-party replay

A third party has the public experimental archive cited by DOI
<https://doi.org/10.5281/zenodo.24785838> (pinned SHA-256
`842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859`), the
committed `h8_direct.json` and the portable `provenance.json` manifest, but
the other **10 preserved Catory full outputs are not in this repository**:
the Ep134 reference (`Gc = 100`), the `peak_fit.py` report, the Ep134 fitted
case, the Ep235 h=10 case, the Ep121 h=10 direct and PCG cases, the Ep121
spatial h=20, h=15 and h=12.5 cases, and the Ep121 28-step refined case.
Raw-mode `confrontation.py` and any new resolution still require those 10
files (or new solver output); `provenance.json` binds each raw file and the
committed h8 file to its SHA-256 and declared solver binary SHA-256, and
refuses a missing key, mismatched file SHA-256, malformed manifest or h8
internal input/solver SHA disagreement. The solver-binary link for the ten
external files is **declarative** (their JSON does not embed the solver
SHA-256), corroborated by the preserved metadata, preflight and refinement
records that agree on `fcf858a4...1a4b`; only the committed h8 aggregate
embeds its own solver and input SHA-256. No legal or licence conclusion is
asserted for the archive.

The separate [`replay/`](replay/README.md) lot exports whitelisted minimal
Catory scalar histories so that a third party can replay the offline
indicators with only the archive and repository, without the ten external
files or a solver run. Raw mode remains available and unchanged when the
ten full outputs are supplied.

### Export of minimal Catory numeric histories (separate replay lot)

The 10 external outputs are the 2.8 KB fit report plus nine full simulation
JSON files of 0.50 to 2.35 MB each (about 9.9 MB together), mostly containing
points, cells and nodal damage arrays that this study never reads. The
separate `replay/` lot now commits a whitelisted minimal extract
(`replay/minimal_histories.json`, about 0.10 MB) with metadata and the 15
scalar history fields used by validation/diagnostics. It contains no
experimental curve or sample, nodal field or private path; the Ep134
observed peak is not stored and is reconstructed from the verified archive
at replay. `geometry_m` derives from the archive and the Ep134 calibration
parameters derive from the archived Ep134 peak, so the extract is not
independent of the experiments. The generator reproduces the extract byte
for byte from the verified raw outputs; `replay.py` verifies proofs and
recomputes the indicators through the unchanged parent validation and
formulas. This is an offline indicator replay, not a new mechanical
resolution.

## Explicit criteria, roles and thresholds

- **Common-domain error:** compare force versus CMOD only on the intersection
  of the first strictly increasing CMOD intervals of both series, using
  linear interpolation on a uniform inclusive grid of 101 points. No sorting,
  smoothing, sign correction or extrapolation is applied; initial readings
  and CMOD reversals are kept. Bias is the mean simulated minus experimental
  residual, RMS is its root-mean-square over 101 points, and maximum absolute
  residual is reported separately.
- **Peaks:** sample maximum force, first occurrence on tie. A maximum at the
  first or last sample is flagged as a boundary value (lower bound at the
  final sample), and its interior relative peak error is `null`.
- **Inherited protocol diagnostics:** pre-peak absolute relative energy gap
  `<= 0.1 %`, global absolute relative energy gap `<= 5 %`, mechanical
  residual `<= 1e-10`, damage residual `<= 1e-9`, and the parent study's
  force-balance and unilateral-pad tolerances. They are reported as
  diagnostic flags; failing one does not alter or discard the case numbers.
- **No predictive accuracy cutoff:** no predictive accuracy pass/fail
  threshold is applied. Peak and common-domain discrepancies are reported
  directly; only the inherited protocol diagnostics are flagged.
- **Experimental group dispersion criteria:** the 12 configuration-by-size
  groups are the correspondence table in archive README section 3. Within
  each group, the raw observed peak force and peak CMOD are taken as the
  maximum in acquisition order (first occurrence on tie), with no self-weight,
  sign, tare or smoothing correction. The sample standard deviation is
  `sqrt(sum((x - mean)^2) / (n - 1))` (denominator `n-1`) and the coefficient
  of variation is `sample_standard_deviation / mean`. Units are N and m
  (`um` in the table below for display). Groups are never pooled; `n` is 2 to
  5. Members share nominal configuration and size index but can differ in
  batch, measured dimensions, age and loading rate as documented in the
  archive. This is between-specimen scatter, not same-specimen repeatability
  and not instrumental uncertainty. For the four n=2 groups, the reported
  minimum and maximum are necessarily the two individual specimen peak force
  and peak CMOD values; for n>2 groups they are the two extreme individual
  values. No individual curves are published and the dispersion block stores
  only unlabelled envelopes and group aggregates (count, min/max, mean,
  sample standard deviation, CV) with no explicit specimen-to-value table.
  However, target specimens Ep134 and Ep235 form the n=2 half-notched n=3
  group, and their nominal peaks appear in the calibration/control sections
  below, so those two values are identifiable from `results.json` as the
  group minimum and maximum.
- **Repeatability definition:** distinct runs with identical specimen, role,
  mesh, load-step fraction grid, AT2 parameters, geometry, platen width,
  final travel, linear solver method and solver binary SHA-256.
- **Experimental uncertainty:** requires documented replicate acquisitions of
  the same specimen or measurement uncertainty; group dispersion and
  numerical sensitivity are not substituted.
- **Instrumental uncertainty:** the archive documents no instrument
  calibration, resolution or measurement uncertainty; no value is estimated
  or inferred from group scatter.

## Calibration Ep134, reported separately

The Ep134 peak alone gives `scale = 0.3084863443`,
`Gc = 9.51638246386917 J/m2` and final travel `30.84863443 um`; this matches
the preserved fit report exactly. All preserved fit, reference and Ep121
h=10/spatial/refinement runs use solver binary
`fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`. On the
fitted Ep134 case the predicted peak equals the imposed measured peak
(`1712.59 N`) by construction, so it is not independent validation. Its
predicted peak opening is `22.99 um` versus `49.70 um` measured; the common
CMOD domain ends at `48.35 um` (measured peak outside above), with
common-domain RMS `769.81 N`. Calibration metrics appear only in
`calibration_ep134`. Its archive group (half-notched n=3) has only two
specimens; its dispersion is descriptive and Ep134 is not an independent
control.

## Controls: peaks, CMOD coverage and common-domain error

All values below are computed from the archive and preserved outputs; RMS
and bias cover only the common increasing-crossing CMOD domain.

| Control case | Predicted peak (N) | Observed peak (N) | Peak error | Predicted / observed peak CMOD (um) | Common CMOD (um) | Peak in common? | Bias / RMS / max residual (N) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Ep235 h=10 mm, direct | 1709.18 | 1577.41 | +8.353 % | 22.99 / 35.74 | 1.63 to 48.35 | interior | -329.10 / 681.81 / 1162.74 |
| Ep121 h=10 mm, direct | 2445.56 | 2836.06 | -13.769 % | 30.14 / 58.67 | 1.56 to 41.49 | outside above | +40.32 / 537.37 / 1411.45 |
| Ep121 h=10 mm, PCG | 2445.56 | 2836.06 | -13.769 % | 30.14 / 58.67 | 1.56 to 41.49 | outside above | +40.32 / 537.37 / 1411.45 |

For Ep235 the measured peak lies inside the common domain; the common upper
end is 1.353 times its peak opening. Its predicted peak is almost exactly
the Ep134 measured peak scaled by the measured thickness ratio:
`1712.59 x 50.1 / 50.2 = 1709.178 N`, matching the model's `1709.178 N` to
roundoff. The homogeneous model scales reactions with thickness, so the
`+8.353 %` control difference largely reflects the measured Ep134/Ep235 peak
difference at nearly identical thickness rather than an independent
constitutive prediction.

For Ep121 the measured peak at `58.67 um` lies `17.18 um` **above** the
common domain, whose upper end `41.49 um` reaches only `70.72 %` of that peak
opening. The Ep121 RMS and bias therefore do not cover the measured peak and
no extrapolation is made. Experimental CMOD reversals are 9 (Ep235) and 44
(Ep121); simulated paths have none. Both baseline controls meet all inherited
protocol diagnostic flags.

## Experimental dispersion of comparable sister-specimen groups

The 12 archive configuration-by-size groups give the following raw peak
dispersion (`n` specimens; values N except CMOD in `um`):

| Group | n | Peak force min-max (N) | Mean (N) | Sample sd (N) | CV | Peak CMOD min-max (um) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Half-notched n=1 | 3 | 4496.17-5970.80 | 5188.67 | 741.39 | 14.29 % | 78.40-99.48 |
| Fifth-notched n=1 | 3 | 12612.61-14931.42 | 14044.03 | 1251.48 | 8.91 % | 57.89-73.74 |
| Un-notched n=1 | 2 | 24424.17-26028.59 | 25226.38 | 1134.50 | 4.50 % | 50.44-52.57 |
| Half-notched n=2 | 5 | 2741.55-3287.87 | 3007.02 | 241.15 | 8.02 % | 57.24-66.53 |
| Fifth-notched n=2 | 3 | 7306.48-8346.60 | 7778.73 | 526.61 | 6.77 % | 27.92-42.03 |
| Un-notched n=2 | 3 | 13662.53-15718.87 | 14464.47 | 1100.30 | 7.61 % | 30.29-32.34 |
| Half-notched n=3 | 2 | 1577.41-1712.59 | 1645.00 | 95.59 | 5.81 % | 35.74-49.70 |
| Fifth-notched n=3 | 3 | 4282.41-4731.16 | 4519.00 | 225.37 | 4.99 % | 24.07-29.52 |
| Un-notched n=3 | 3 | 7618.58-8771.29 | 8129.61 | 587.35 | 7.22 % | 16.61-21.22 |
| Half-notched n=4 | 3 | 941.92-1114.32 | 1000.24 | 98.80 | 9.88 % | 17.35-21.25 |
| Fifth-notched n=4 | 2 | 2373.62-2656.19 | 2514.90 | 199.81 | 7.94 % | 21.28-26.32 |
| Un-notched n=4 | 2 | 4280.16-5212.80 | 4746.48 | 659.48 | 13.89 % | 12.39-14.24 |

Ep121 belongs to the half-notched n=2 group of five sister specimens:
raw peaks `2741.55` to `3287.87 N`, mean `3007.02 N`, sample standard
deviation `241.15 N` (`8.02 %`). Ep235 belongs to the half-notched n=3 group
of only two specimens (`Ep134` and `Ep235`): `1577.41` to `1712.59 N`, mean
`1645.00 N`, sample standard deviation `95.59 N`; with `n = 2` and one
member being the calibration specimen this is a minimal descriptive range.
`results.json` stores all force and CMOD group statistics in SI units and
identifies only the group keys for Ep134, Ep235 and Ep121. No individual
curves or explicit specimen-to-value table is copied. For the four n=2
groups the min/max envelopes are the two individual specimen values by
definition; in particular Ep134 and Ep235 are the two members of
half-notched n=3 and their nominal peaks (`1712.59` and `1577.41 N`) are
also reported in the calibration/control sections, so that pair is
identifiable from the report even though the dispersion block itself stores
only unlabelled envelopes.

These envelopes and standard deviations are **between-specimen dispersion**
for the archive's nominal groups. They include batch, measured-dimension,
age and loading-rate differences, use uncorrected raw force maxima, and have
small `n` (2-5); they are neither same-specimen repeatability nor
instrumental measurement uncertainty, and no confidence interval is claimed.

## Numerical sensitivity, distinct from repetition and uncertainty

- **Solver method (Ep121 h=10 mm, same grid):** PCG minus direct gives a peak
  force difference of `1.82e-12 N` (relative `7.44e-16`), final force
  difference `-3.16e-11 N`, and common-domain RMS difference
  `1.60e-10 N`. Both use solver fingerprint `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`. This is numerical solver-method sensitivity, not a
  repeat.
- **Same-solver spatial mesh size (Ep121 direct, 20 equal load steps, all
  with solver fingerprint `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`):**

  | h (mm) | Predicted peak (N) | Peak error | Common CMOD upper (um) | Common RMS (N) | Inherited diagnostics | Note |
  | ---: | ---: | ---: | ---: | ---: | --- | --- |
  | 20 | 2819.31 | boundary lower bound | 34.00 | 516.23 | pass | sampled max at final step |
  | 15 | 2670.89 | -5.824 % | 41.84 | 532.37 | global energy gap 8.60 % flag | |
  | 12.5 | 2515.17 | -11.315 % | 41.31 | 546.38 | global energy gap 5.05 % flag | |
  | 10 | 2445.56 | -13.769 % | 41.49 | 537.37 | pass | baseline |

  Over these four same-solver levels the predicted peak range is `373.75 N`
  (`15.28 %` of the h=10 mm peak); over the three interior-peak levels
  (h=15, 12.5, 10 mm) it is `225.33 N` (`9.21 %` of the h=10 mm peak).
  Only the h=10 mm interior level meets all inherited diagnostics, so no
  multi-level diagnostic-pass range is reported. This quantifies spatial
  discretization sensitivity only: no convergence order, convergence claim
  or physical fracture validation follows.
- **Isolated h=8 mm case (mixed mesh and solver change):** the 8 mm history
  comes from a separate direct run with solver binary
  `505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38` and
  input SHA-256
  `3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72`, whereas
  every baseline/spatial case above uses
  `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`. Its
  sampled peak is `2398.39 N` (`-15.432 %` versus measured; peak CMOD
  `30.17 um`; common CMOD upper `41.57 um`; common RMS `543.75 N`; inherited
  diagnostics pass). Relative to h=10 mm it differs by `-47.17 N`
  (`-1.93 %`; common RMS `+6.39 N`), which mixes mesh and solver-binary
  changes. It is **excluded** from the same-solver spatial mesh table and
  ranges, isolated in `numerical_sensitivity.changed_solver_isolated`, and
  is a single run without repeatability.
- **Load-step grid (Ep121 h=10 mm, direct, same solver fingerprint):** the
  28-step refined drop-zone grid minus the 20-step baseline changes the peak
  force by `+1.540 N` (`+0.063 %`), peak CMOD by `+0.464 um`, final force by
  `+0.149 N` and common-domain RMS by `+19.83 N`. This is load-step
  sensitivity on one mesh, not repeatability or convergence.

## Dispersion, repeatability and instrumental uncertainty

| Quantity | Status in this study | Scope |
| --- | --- | --- |
| Between-specimen dispersion | computed for all 12 archive groups | envelope, mean, sample sd (`n-1`), CV of raw peak force/CMOD among sister specimens; includes batch/geometry/rate scatter; not same-specimen repeatability or instrument uncertainty |
| Same-specimen repeatability | unavailable | no repeated acquisition of one specimen and no distinct repeated simulation with identical config/solver fingerprint |
| Instrumental uncertainty | unavailable | archive documents no calibration, resolution or measurement uncertainty; no value invented |
| Numerical sensitivity | quantified separately | direct/PCG method, same-solver mesh levels, isolated h8 mixed mesh+solver case, load-step grid |

`repeatability.comparable_repetitions_available` is `false`: the supplied
outputs document no distinct repeated runs with an identical configuration
and solver fingerprint. Direct/PCG, mesh levels, load-step grids, different
solver fingerprints and different specimens are explicitly not repetitions;
no simulation dispersion value is fabricated. `experimental_uncertainty` and
`instrumental_uncertainty` are both `available = false` and `estimated =
false` with the distinct reasons above.

## Limitations

- Offline re-analysis of preserved Catory outputs and the verified local
  archive only; no solver, compilation, VM, network or heavy run.
- All measured peaks were known when roles were assigned; controls are
  non-blind. No blind validation is claimed.
- The h=8 mm case is a single separate direct run after a solver change; its
  input here is the 20-row per-step aggregate without nodal fields. It is
  isolated from same-solver spatial metrics and is not a repeatability or
  convergence proof.
- Post-peak localization is not unique in the parent study (direct and PCG
  can select mirror-related local damage branches); only scalar aggregates
  are compared here.
- Common-domain metrics never extend beyond the common increasing-crossing
  CMOD interval, and the Ep121 measured peak lies outside that interval.
- Experimental group dispersion uses uncorrected raw peaks with 2-5 specimens
  per archive group and within-group batch/dimension/rate variation; it is
  descriptive scatter, not repeatability or instrumental uncertainty.
- No extrapolation, no parameter refit on controls; only the inherited
  protocol diagnostics are evaluated as flags and no predictive accuracy
  cutoff is applied.

## Tests

Fifteen light synthetic tests and mutation checks require only the standard
library, no archive, no solver and no raw experimental data. They cover
synthetic report generation and cleaning, full linear recalculation of peak,
bias sign and RMS denominator, direct pre-peak energy-gap calculation,
equilibrium and tensile-pad diagnostics including the h8 aggregate flags,
disjoint-domain refusal, calibration isolation and protocol/fingerprint
mutations (Ep134 as control, fit parameters, record role/geometry/time,
frozen AT2/geometry/travel/solver, energy/gap identities, non-finite forces,
irreversibility, duplicate labels, calibration peak mismatch, missing/
invalid solver SHA-256, h8 wrong level), recomputation of all 12
experimental group dispersions with sample `n-1` standard deviation and
rejection of leaking/malformed groups, recomputed interior-peak mesh range
excluding boundary h20, repeatability grouping versus solver/mesh/load-step
sensitivity and h8 solver isolation, real h8 aggregate mutations, portable
provenance manifest/hash/binary binding and tamper rejection including CLI
refusal of a falsified h8 manifest `input_sha256` (and acceptance after
repair), committed `results.json` values/cleanliness, and invalid CLI
refusal.

```sh
timeout 60s bash -c 'ulimit -c 0; ulimit -v 1048576;
  python3 -I -m unittest discover \
  -s python/studies/notched_beam/uncertainty -p "test_*.py" -v'
```
