# Bisect-2 separate notice: localization-only closure

This notice is separate from the integrated `README.md` on main and leaves
that README, the frozen `plan.json`/thresholds and the existing
`bisect1_proof.json` untouched. `bisect2_plan.json` is preserved unchanged as
the historical prepared plan; it is now **executed and superseded** as a
launch document (do not relaunch it). Its schema and protections remain
supported for compatibility. Chronologically, `bisect3_plan.json` was the next
separate launch plan prepared in the initial plan; it was later attempted once
and refused, with no usable output and no relaunch, as recorded in
`BISECT3_REFUSAL_NOTICE.md`.

## Compact reproducible proof

`bisect2_proof.json` is aggregate-only (no raw fields, no private paths) and
is produced offline from the read-only bisect-1/bisect-2 artifacts with:

```sh
python3 -I -B python/studies/notched_beam/h8_refinement/field_comparison.py \
  record-bisect2 --summary SUMMARY.json --run RUN.json \
  --simulation SIMULATION.json --attestation WORK.attestation.json \
  --reference-raw REFERENCE_RAW_STDOUT --bisect1-raw BISECT1_RAW_STDOUT \
  --candidate-raw BISECT2_RAW_STDOUT \
  --bisect1-simulation BISECT1_SIMULATION.json \
  --bisect1-proof python/studies/notched_beam/h8_refinement/bisect1_proof.json \
  --output python/studies/notched_beam/h8_refinement/bisect2_proof.json
```

The proof recomposes the successive pairs with all three available levels
(`baseline`, `bisect-1`, `bisect-2`) because the single-level `summary.json`
omits `bisect-1`; the third pair `bisect-2 -> bisect-3` is explicitly missing.
The run is accepted code 0, 23 steps, stderr empty, group reaped, 3,421.23 s,
peak RSS 39,976 Kio, `RLIMIT_AS` 4 GiB. Provenance links to the external
attestation indirectly through its SHA-256 and selected attestation fields
only; no attestation path or body is copied. `run.json` itself still has no
pilot commit field, while the external attestation records commit `44bd53b`.

## Direct and mirror local-field comparisons at common fractions

Both comparisons control coordinate and element bijections (4,755 nodes,
9,144 triangles) and keep the raw and support-translation-removed `ux` values.

- **Bisect-2 vs reference**: 20 common fractions (post-drop common only 0.95
  and 1.00; bisect-2-only 0.9125, 0.925, 0.9375). Prefix ≤0.90 is exact on 18
  fractions. Damage max direct 0.2079474889 at 1.00; mirrored max
  0.0088342112 at 0.95. `mean_g` max direct 0.1001303100, mirrored
  0.0116075281. Max force common-fraction difference 0.1228346654 N.
- **Bisect-2 vs bisect-1**: 21 common fractions (post-drop common 0.925, 0.95,
  1.00; bisect-2-only 0.9125, 0.9375). Prefix ≤0.90 is exact on 18 fractions.
  Damage max direct 0.0088342112 at 0.925, mirrored max 0.2079414491 at 1.00.
  Thus the maximum 0.00883 damage difference is **against bisect-1 direct and
  against reference mirrored**; the opposite orientations remain ~0.208.
  `mean_g` max direct 0.0116075281, mirrored 0.1001198646. Max force
  common-fraction difference 0.2096964786 N.

The mirror-close comparison therefore broadens the nodal localization spread
relative to bisect-1's ~3.5e-4 mirror residual, without establishing a unique
nodal branch or convergence.

## Work balance, gaps and refusal to extrapolate

Bisect-2 dominant sampled drop is 0.9125 -> 0.925: 1,134.4620748 N (47.4557 %
of preceding force), grid resolution 0.0125 > target 0.00625, inside the
window and unambiguous. Peak sampled force is 2,398.3916 N at 0.90; final force
is 1,081.3055 N. Final signed gap is +1.532735173 mJ = 3.877037 % of stored
E+D (3.732333 % of trapezoidal W); maximum path gap is 4.042486 % at 0.925,
pre-peak 0.051703 %. Residuals and irreversibility remain within frozen
bounds.

Relative to bisect-1, final work increases by +0.217241095 mJ while stored
E+D increases by +0.007053440 mJ, so the gap increases by +0.210187655 mJ.
The pair `bisect-1 -> bisect-2` has nested drop bracket and passes force, CMOD,
elastic, fracture and amplitude metrics, but fails frozen stability for
`work_gap_J` (max relative 14.169590 % > 5 %, 3 violations) and fails frozen
convergence for `work_gap_J` (> 1 %). Relative pair gap error falls from
25.235959 % (baseline -> bisect-1) to 14.169590 % (bisect-1 -> bisect-2) while
the absolute final gap rises from +1.322548 to +1.532735 mJ (3.346 % -> 3.877 %
of stored energy). This is **non-monotone** and gives no basis to extrapolate
the gap to zero.

## Definitive global failure and localization-only status

The frozen global criteria failed definitively at the **first pair**
`baseline -> bisect-1` (`work_gap_J` 25.236 % > 5 %; convergence failures for
amplitude 2.006 % > 1 %, `work_trapezoid_J` 1.093 % > 1 % and `work_gap_J`
25.236 % > 1 %). Bisect-2 cannot repair that verdict. With `bisect-3` absent,
the global verdict remains false: prefix succeeds, but localization, stability,
convergence and global pass are false. Bisect-2 is reported as localization
observation only; no stability, convergence, spatial convergence or
experimental validation is claimed. No threshold or protocol was modified.

## Bisect-3 plan and adapted external attestation

`bisect3_plan.json` is separate: in the initial plan chronology it was prepared
as the next launch plan, and it was later attempted once and refused, with no
usable output and no relaunch (`BISECT3_REFUSAL_NOTICE.md`). It defines level
`bisect-3`, 27 steps,
new fractions 0.90625, 0.91875, 0.93125, 0.94375 beyond bisect-2, frozen input
SHA-256 `e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af`,
expected max window grid resolution 0.00625, same archive/binary/plan hashes,
7200 s timeout, 4 GiB memory/RLIMIT_AS, single run, stop at first refusal. It is
also localization-only: even at the finest grid the frozen global failure from
the first pair stands and no convergence/validation is inferred.

`plan_attestation.py` provides the adapted external attestation command
without modifying the measured `h8_refinement.py` pilot. It supports both
historical `h8_bisect2_localization_plan_v1` and new
`h8_bisect3_localization_plan_v1` schemas, writing exclusive
`<WORK_DIR>.attestation.json` outside the fresh work directory and preserving
the level-2 protections: explicit non-empty operator, fresh work and absent
external attestation, exact clean Git root/HEAD, frozen-plan SHA, unchanged
thresholds, localization-only no-claim flag, matching level/schema/input/
archive/binary/baseline SHA and exclusive `O_CREAT|O_EXCL` creation. Offline
tests cover both schemas, compatibility, and only these refusal cases: existing
work directory, existing external attestation path, blank operator, requested
level differing from the plan schema, changed thresholds flag, cleared
localization-only no-claim flag, unknown schema, archive/binary/frozen-plan
SHA mismatch, missing archive and dirty Git worktree; no solver or real
attestation was executed.
