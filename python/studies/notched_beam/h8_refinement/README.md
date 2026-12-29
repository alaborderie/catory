# Ep121 h8 nested load-step refinement pilot

Two nested localization-only runs have been executed and consigned offline:
`bisect-1` (21 steps, added fraction 0.925) and `bisect-2` (23 steps); the
`bisect-2` execution, compact proof, provenance and bisect-3 plan are recorded
in `BISECT2_NOTICE.md`. `bisect-3` was attempted once and refused: solver exit
code 1, empty simulation stdout, no accepted simulation, no success proof and
no relaunch; the incident is recorded in `BISECT3_REFUSAL_NOTICE.md` and the
frozen plan is preserved historically in `bisect3_plan.json`. This directory
owns only its own files; the solver,
shared engine, `../mesh_refinement/`, `../refinement/` and published proofs
are unchanged. Thresholds and protocol remain frozen exactly as recorded in
`plan.json`.

## Accepted baseline and exact per-level input identity

The accepted baseline is `../mesh_refinement/h8_direct.json`: h = 8 mm,
4,755 nodes, 9,144 triangles, direct solver, 20 equal steps, final travel
`3.084863443309796e-5 m`. File SHA-256
`4d5e7afd39d10f5a2a0f903e723c298b92332c71c4ea70ccd881d968e76aac08`,
canonical JSON SHA-256
`f49c4ff6f98eff094b2cab80f1abee06c8a593943cdc5babac9a453139e42776`.
The committed baseline is re-read offline; `parse_raw_case` on the
preserved raw h8 plane output reproduces peak 2,398.3916386316478 N, final
1,081.2036929780506 N and maximum gap ratio 4.5254075886902875 %.

No private path or model file is required. `generate_model(level=...)` uses
the same `elastic.beam` / `PlaneModel.to_text()` path as `footprint.probe`,
applies the seven platen constraints, and asserts the frozen input SHA-256:

| Level | Steps | Input SHA-256 |
| --- | ---: | --- |
| baseline | 20 | `3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72` |
| bisect-1 | 21 | `23e4ee2c520306390771ff975505de0b4df5f279e7e2585becfad447c8ffcadf` |
| bisect-2 | 23 | `09010e74bdabcd0125a098aae42b30b4a81e6afb39fa23c2637adce441fe232e` |
| bisect-3 | 27 | `e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af` |

The offline test captures the exact text passed to `catory.engine.run_captured`
from `footprint.probe` with a mock and checks byte equality with
`generate_model(level=...)`. At run time the supervisor writes durable
`model.txt`, verifies its SHA under the lock, and passes that file as standard
input to `plane --direct /dev/stdin`. Solver binary SHA-256
`505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38`,
baseline stdout SHA-256
`e5b0647238108667231c183a9551b7f848be3a17de06b16231779bdaa02b3d0d`.

## Partial consignation of the single bisect-1 run

The single accepted run was prepared on commit `029fb5f` (clean worktree) with
`--levels bisect-1 --timeout 7200`, archive SHA-256
`842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859` and the
binary above, under minimal `env -i PATH HOME LANG`, `python3 -I -B`, internal
non-blocking lock, 4 GiB host/all-ancestor preflight and `RLIMIT_AS` 4 GiB.
`run.json` reports status `accepted`, code 0, stderr empty, group reaped,
3,184.30 s and peak RSS 39,128 Kio, effective virtual limit 4 GiB; the lock was
released and no worktree file changed. The run recorded input SHAs
`23e4ee2c…8ffcadf`, raw stdout SHA `96f3d994…caeb32` and simulation SHA
`79aac941…8cdad154`. **Provenance caveat:** `run.json` has no pilot commit
field and does not record `029fb5f`; a separate external attestation is
implemented (`h8_refinement.py attest`) and was specified in the historical
`bisect2_plan.json`; the adapted `plan_attestation.py` command supports the
historical `bisect3_plan.json` schema, but that plan was subsequently attempted
once and refused (no relaunch is authorized; see
`BISECT3_REFUSAL_NOTICE.md`).

Offline checks from the durable raw outputs (see `bisect1_proof.json` and the
offline comparator below):

- **Prefix up to 0.90 succeeds**: 18 common fractions (0.05..0.90) are exactly
  identical to baseline on force, CMOD, elastic, fracture, trapezoidal work
  and signed gap (zero differences, zero violations). The summary global
  verdict flag is false because all four levels are required and bisect-3 has
  no accepted level after its single refused attempt; the frozen pair failure
  is a distinct finding that remains in force.
- **Local fields, direct vs x -> -x mirror**: node and element bijections are
  controlled (4,755 nodes, 9,144 triangles, bijective involution, reversed
  orientation; mesh hashes match). The first 18 common direct steps are
  identical. The common fractions after the drop are only 0.95 and 1.00
  (0.925 is candidate-only and is never a common-fraction difference):
  direct damage max 0.2079456401 (at 1.00; 0.2036550466 at 0.95) versus
  0.0003489492 after mirror (at 0.95 and 1.00). Element `mean_g` max direct
  0.0998079278 versus 0.0003423305 mirrored. Forces and energies stay close:
  max common-fraction force difference 0.010298609 N, final force +0.007730539 N,
  max elastic 1.509066e-7 J, max fracture 1.487110e-7 J. The raw mirrored `ux`
  max is 4.2360107e-5 m at 1.00 (3.9257617e-5 at 0.95): reflection maps the
  fixed-x left support (node 18) of the reference to the candidate's free-x
  right support (node 109), creating a rigid x translation at the
  left-support reference (max abs
  4.2359938e-5 m, reference left-support ux 0). After removing that support
  translation the mirrored `ux` residual is at most 7.0677257e-10 m (0.95;
  3.9955645e-10 at 1.00); raw values stay reported alongside the adjustment.
  Displacement/reaction direct and mirrored fields are all recorded without
  claiming nodal branch uniqueness.
- **Sampled drop and balance**: dominant drop is 0.90 -> 0.925 with amplitude
  1,142.4908626 N, 47.6357 % of preceding force (baseline 48.6111 %). Final
  signed gap is +1.322547518 mJ = 3.345966 % of stored E+D or 3.237636 % of
  trapezoidal W; maximum path gap is 3.470278 % at 0.925, pre-peak 0.051703 %.
  Relative to baseline, final work changes by -0.43151512 mJ while stored
  energy changes by only +0.00006417 mJ (99.985 % of the gap change is work,
  so the balance variation is mainly trapezoidal quadrature).
- **Definitive global frozen-criteria failure for pair reference -> bisect-1**:
  the drop bracket is nested, amplitude stability passes (2.006464 % < 5 %)
  but amplitude convergence fails (2.006464 % > 1 %); `work_trapezoid_J`
  passes stability (1.092580 % < 5 %) but fails convergence (1.092580 % > 1 %);
  `work_gap_J` fails both (max relative 25.235959 % > 5 % with 2 violations,
  and > 1 %). Other force/CMOD/elastic/fracture stability metrics pass. With
  `bisect-3` refused and absent (no accepted level or proof), and the first
  pair failed, localization/stability/convergence/global verdicts are false.
  The first-pair global failure is frozen: the later 23-step
  `bisect-2` run (`BISECT2_NOTICE.md`) cannot repair it. No stability,
  convergence, spatial convergence or experimental validation is claimed; no
  threshold or protocol was changed.

## Nested plan and fixed diagnostic criteria

Only the load-step grid changes inside 0.90--0.95; levels are strict nested
supersets keeping all 20 baseline fractions: `baseline` 20; `bisect-1` adds
0.925; `bisect-2` adds 0.9125, 0.9375 (plus 0.925); `bisect-3` adds 0.90625,
0.91875, 0.93125, 0.94375. `plan.json` remains the unchanged source of the
frozen plan and thresholds:

- Physical thresholds unchanged: mechanical residual `1e-10`, damage residual
  `1e-9`, coherence tolerances and 0.1 % pre-peak / 5 % global empirical
  energy-gap diagnostics; refined cases reuse `mesh_refinement.validate_case`.
- **Dominant drop**: largest positive consecutive force drop over the whole
  path. Detection floor `1e-3 N + 1e-9` scale; quasi-ties within
  `1e-3 N + 1e-6 * drop` are ambiguous and fail; absent drops fail; zero
  denominators give `None`; width is named `grid_resolution`.
- **Localization**: all four levels present with unambiguous dominant drops
  inside `[0.90, 0.95]`, and bisect-3 grid resolution <= 0.00625. A drop
  outside the window fails even if a tiny drop exists inside.
- **Prefix agreement up to 0.90**: strict floors `1e-6 N`, `1e-12 m`, `1e-9 J`,
  relative `1e-9`, because the load sequence is identical.
- **Stability**: each of 0->1, 1->2, 2->3 needs nested drop brackets, amplitude
  within 5 % (absolute `1e-3 N`), and all common-fraction force/CMOD/energies
  within diagnostic floors `1e-3 N`, `1e-9 m`, `1e-6 J`, relative 5 %, plus
  prefix agreement. **Convergence** uses the same diagnostic floors with 1 %
  relative tolerance and non-increasing normalised change per metric across
  all three pairs (tie allowance `1e-6`). Strict prefix floors apply only to
  prefix; wide diagnostic floors apply to stability and convergence.
- **Final summary and global verdict**: the final summary must include all
  four required levels (`baseline`, `bisect-1`, `bisect-2`, `bisect-3`); the
  global verdict requires all four levels present together with prefix
  agreement, localization, stability and convergence. With `bisect-3`
  attempted once and refused, therefore absent as an accepted level, the
  summary remains incomplete and the global verdict is false, while the frozen
  first-pair failure cannot be repaired by bisect-2 or a bisect-3 relaunch
  (none is authorized). It is a diagnostic on the frozen plan only. Both
  earlier h8 refusals remain preserved as refused histories.

## Offline commands (no solver, no build, no real lock)

```sh
python3 -I python/studies/notched_beam/h8_refinement/h8_refinement.py \
  plan --output python/studies/notched_beam/h8_refinement/plan.json
python3 -I python/studies/notched_beam/h8_refinement/h8_refinement.py \
  verify-input --level bisect-1
python3 -I -B python/studies/notched_beam/h8_refinement/field_comparison.py \
  compare --reference REFERENCE_RAW_STDOUT --candidate CANDIDATE_RAW_STDOUT \
  --output FIELDS_COMPARISON.json
python3 -I -B python/studies/notched_beam/h8_refinement/field_comparison.py \
  record --summary SUMMARY.json --run RUN.json --simulation SIMULATION.json \
  --reference-raw REFERENCE_RAW_STDOUT --candidate-raw CANDIDATE_RAW_STDOUT \
  --output python/studies/notched_beam/h8_refinement/bisect1_proof.json
timeout 120s bash -c 'ulimit -c 0; ulimit -v 1048576;
  python3 -I -m unittest discover \
  -s python/studies/notched_beam/h8_refinement -p "test_*.py" -v'
```

`bisect1_proof.json` is aggregate-only, contains no raw arrays or private
paths, and is recomputable from the existing read-only run artifacts with the
`record` command. The comparator strictly parses `at2_step/at2_node/at2_element`
records, builds the frozen mesh, checks coordinate/element bijections and
orientation, compares direct and mirrored local fields at every common
fraction (including raw and support-translation-removed `ux`), and has
negative mutation tests. The light tests scoped to bisect-1 require no solver,
build, shared lock or private file. The discovery command above runs all `test_*.py` modules in this directory, including tests for later refinements.

## Bisect-2 execution (23 steps) and single refused bisect-3 attempt

`bisect-2` has been executed once as a 23-step localization-only run under the
historical `bisect2_plan.json` (new fractions 0.9125/0.9375 beyond bisect-1,
frozen input SHA-256
`09010e74bdabcd0125a098aae42b30b4a81e6afb39fa23c2637adce441fe232e`); the
accepted run, compact proof (`bisect2_proof.json`), provenance and limits are
recorded in `BISECT2_NOTICE.md`. `bisect2_plan.json` is preserved unchanged as
the executed and superseded historical launch document (do not relaunch); its
schema protections remain supported for compatibility. `bisect-2` reached max
window grid resolution 0.0125 > target 0.00625; because `bisect-3` was refused
and no relaunch is authorized, that 0.00625 target remains unmet. The pair
reference -> bisect-1 decisive failure is frozen, so no stability, convergence,
spatial or validation claim follows.

`bisect3_plan.json` is preserved unchanged as the historical frozen plan for
`bisect-3`: 27 steps, new fractions 0.90625, 0.91875, 0.93125, 0.94375 beyond
bisect-2, frozen input SHA-256
`e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af`, target
window grid resolution 0.00625, same archive/binary/plan hashes,
`--timeout 7200`, 4 GiB host/all-ancestor memory minimum under the
non-blocking internal lock, `RLIMIT_AS` 4 GiB, fresh private work directory,
minimal `env -i PATH HOME LANG`, `python3 -I -B`, and durable
model/stdout/stderr/simulation/run evidence. It is historical only and must not
be relaunched.

`bisect-3` was attempted once on commit
`f7ee418ee4b1df643881b89224a44e43bd04569e` and refused; the incident and its
compact refusal record are in `BISECT3_REFUSAL_NOTICE.md` and
`bisect3_refusal.json`. The solver process ended with code 1 (distinct from the
pilot refusal code 2), `stdout.txt` is empty (0 bytes), no `simulation.json`
or accepted step exists, and stderr reports fixed-damage Newton
non-convergence at fraction 1.0, iteration 50. The 26 earlier fractions are
inferred only from the code path, not from verifiable output. No success proof
is produced and no relaunch or retry is authorized. The last accepted interval
therefore remains `bisect-2` 0.9125 -> 0.925 (drop 1,134.4620748 N, 47.4557 %),
with window width 0.0125 > 0.00625: the 0.00625 target is not reached and no
localization at 0.00625 is inferred. The frozen global failure from the first
pair, and the `bisect-1 -> bisect-2` `work_gap_J` failure, stand; no stability,
convergence, spatial or validation claim follows.

`plan_attestation.py` provides the adapted external attestation command without
modifying the measured `h8_refinement.py` pilot. It supports both historical
`h8_bisect2_localization_plan_v1` and the historical
`h8_bisect3_localization_plan_v1` schema, writing exclusive
`<WORK_DIR>.attestation.json` outside the fresh work directory
(`O_CREAT|O_EXCL`, never inside the fresh directory). The accountable operator
is explicitly supplied via `--operator` (non-empty, never inferred); refusal
protections include existing work/attestation paths, dirty Git worktree,
changed thresholds, cleared localization-only no-claim flag, unknown schema,
and mismatched level/input/archive/binary/frozen-plan/baseline SHA. The
existing `run.json` does not record the pilot commit; the external attestation
records it before launch. This support is kept for historical compatibility
only: the single `bisect-3` attempt was refused and no relaunch is authorized.

## Historical offline attestation support (no solve, no relaunch)

The command below documents the attestation interface for the historical frozen
`bisect3_plan.json`; it must not be used to launch a new `bisect-3` attempt.

```sh
python3 -I -B python/studies/notched_beam/h8_refinement/plan_attestation.py attest \
  --work-dir NEW_FRESH_PRIVATE_WORK_DIR \
  --launch-plan python/studies/notched_beam/h8_refinement/bisect3_plan.json \
  --operator OPERATOR --archive ARCHIVE.zip --binary PLANE_BINARY
```

This creates `NEW_FRESH_PRIVATE_WORK_DIR.attestation.json` outside the fresh
directory; it never creates the work directory, launches nothing, and refuses
any existing work or attestation path, a dirty Git worktree, changed thresholds
or any hash mismatch. It records the current Git HEAD in `pilot_commit` without
comparing it to an expected commit, so the operator must verify HEAD and the
SHAs just before the run. The operator field names the accountable human or
agent explicitly; it is required and never read from the environment. The
historical `h8_refinement.py attest` command remains available for the
bisect-2 schema; `plan_attestation.py` supports both schemas with the same
protections.

## Future execution semantics

`run` accepts exactly one unique level and a fresh work directory; existing
directories are refused untouched. It extracts Ep121 archive geometry, checks
binary SHA, regenerates and hashes the per-level input, writes durable
`model.txt`, creates the leaf directory atomically, acquires the exclusive
lock `/tmp/catory-heavy.lock` locally and non-blockingly, rechecks hashes and
strict host plus every cgroup v2 ancestor headroom (4 GiB minimum, swap
excluded) under that lock, then launches the solver binary directly as
`BINARY --direct /dev/stdin` with exact `model.txt` bytes as stdin and the
locked descriptor inherited by the child. Solver address space is capped by
`RLIMIT_AS` (4 GiB, or inherited hard limit if lower). Raw stdout/stderr are
durable files; `simulation.json` is parsed from raw stdout with the existing
catory reader. On success, failure, timeout or SIGINT/SIGTERM/SIGHUP the
supervisor kills, waits and reaps the whole process group before releasing
the lock, and always writes `run.json` with command, hashes, exit code,
duration, peak RSS, virtual limit, signal and group-reaped status. Raw fields
stay in the work directory outside the repository.

```sh
python3 -I python/studies/notched_beam/h8_refinement/h8_refinement.py run \
  --archive ARCHIVE.zip --binary plane/build/plane --work-dir NEW_WORK_DIR \
  --levels bisect-1
python3 -I python/studies/notched_beam/h8_refinement/h8_refinement.py summarize \
  --case baseline=python/studies/notched_beam/mesh_refinement/h8_direct.json \
  --case bisect-1=BISECT1_SIMULATION.json \
  --case bisect-2=BISECT2_SIMULATION.json \
  --case bisect-3=BISECT3_SIMULATION.json --output REPORT.json
```

No `bisect-3` simulation exists to supply for the last case: the single attempt
was refused and no success proof is claimed.

The final summary requires all four levels (`baseline`, `bisect-1`, `bisect-2`,
`bisect-3`); with `bisect-3` refused and absent (no accepted simulation or
proof), the summary is incomplete and the global verdict stays false. Run each level in a separate command and
fresh work directory. No `results.json` exists in this lot; the archived Ep121
zip itself has not been exercised by offline tests. Even a future successful
level would not by itself prove load-step or spatial convergence or
experimental validation.
