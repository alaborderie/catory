# Stage 2 — NAFEMS LE1 with `diag_cross` and `E0`

This directory records the preregistered stage-2 test of candidate `E4`:
the four-triangle crossed mesh (`diag_cross`) with the historical two-cell linear
extrapolation `E0 = 1.5 * cell(0) - 0.5 * cell(1)`. The protocol (`PROTOCOL.md`)
was committed before any run at `n >= 128`; the dated input-ceiling addendum
(`PROTOCOL_ADDENDUM.md`) was committed separately, after the original protocol
and before the `n = 512` value was observed. `plane/validation/le1/` and
`plane/validation/le1_diagnostic/` are untouched, and no file in `plane/src/` was modified.

`stage2.py` imports the historical mesh coordinates, loads, supports, evaluation,
observable-order and verdict logic from `plane/validation/le1/le1.py`, and the
solver runner/output parser from `plane/validation/bending.py`. Only the crossed-cell
connectivity and the four-triangle cell-mean estimator are added. The estimator never
uses the published `92.7 MPa` reference; that value enters only the final error check.

## Input ceiling and the two binary records

The stock `plane` binary documents input limits of `1,000,000` nodes and
`2,000,000` elements. The preregistered `diag_cross` mesh at `n = 512` has
`1,050,113` nodes, `2,097,152` elements and `2,100,226` DOF, so the stock binary
refuses it before solving:

    plane: line 1000003: more than 1000000 nodes   (exit code 2)

An auxiliary binary was therefore built in a temporary directory from the same
sources with exactly two constants changed in `plane/src/input.blood`:

```diff
-const MAX_NODES: u64 = 1000000
+const MAX_NODES: u64 = 1200000
-const MAX_ELEMENTS: u64 = 2000000
+const MAX_ELEMENTS: u64 = 2400000
```

Hashes recorded in `results.json`:

- Stock sources: `c1ad589c14485d5a0fcdbdc6880ef725020946e81d7afe4b8739e99348ca7488`
- Stock binary: `5167b37eee98b530bca80df88c54a505e32029b1523bbed84ae983f5b0ee58b3`
- Patched sources: `deb52b7d95ad39da40ff53f8349b5841894b0d7aad65647a00252c9f3fd6727e`
- Patched `input.blood`: `b7ad093cfe1c57aca4f32b009e627044d102e9a8d9e972fd4e8f92d4335d75b7`
- Raised-ceiling binary: `bc4e32bc81977c98ffd7f583d44ac21f0cd1793a86b90c1410861d4594c7f839`

`rebuild_raised.py` rebuilds the raised-ceiling binary in a temporary directory,
verifies the exact two-line patch, checks the recorded hashes and, with
`--binary-out`, writes an adjacent `.provenance.json` sidecar containing the
source hash, binary hash and exact patch. `stage2.py` classifies a binary by a
tiny behavior probe declaring node `1,000,001`: a ceiling refusal means stock
(any adjacent sidecar is refused), while passing the ceiling means raised and
requires a valid matching sidecar whose `binary_kind` agrees with the probe,
whatever the binary path. An unknown binary without a valid sidecar is refused.
`stage2.py` returns `PASS` only for the exact preregistered ladder `n = 4..512`
with a passing `n = 4..64` independent-solver cross-check; otherwise it reports
`INCOMPLETE` and exits nonzero. The stock and raised binaries produce identical
physical values at every common level (`n = 4..256`, maximum relative
difference recorded as `0.0`). Per-level `solver_binary_kind` and
`solver_binary_sha256` are recorded in `results.json`.

## Verdict 1 — stock binary (levels 4..256): **NOT PASS (incomplete)**

The stock binary cannot run the preregistered `n = 512` level, so the criterion on
the three finest meshes (`128, 256, 512`) cannot be evaluated. This record is
explicitly **not a PASS**; the last available level `n = 256` alone is not the
preregistered verdict. The stock `n = 512` attempt fails with exit code 2 and
`plane: line 1000003: more than 1000000 nodes`.

| n | DOFs | estimate, MPa | Δ vs previous, MPa | order at n | error vs 92.7 MPa | energy, J | true residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 154 | 69.076931 |  |  | -25.4834% | 584.446083 | 3.28e-11 |
| 8 | 562 | 82.020967 | +12.944035 |  | -11.5200% | 601.707198 | 3.59e-11 |
| 16 | 2,146 | 88.654312 | +6.633345 | 0.9645 | -4.3643% | 606.648329 | 4.43e-11 |
| 32 | 8,386 | 91.360282 | +2.705971 | 1.2936 | -1.4452% | 607.938154 | 4.71e-11 |
| 64 | 33,154 | 92.280675 | +0.920393 | 1.5558 | -0.4523% | 608.264469 | 5.19e-11 |
| 128 | 131,842 | 92.555665 | +0.274989 | 1.7429 | -0.1557% | 608.346298 | 7.61e-11 |
| 256 | 525,826 | 92.631414 | +0.075750 | 1.8601 | -0.0740% | 608.366771 | 2.42e-10 |
| 512 | — | **not run (stock binary refuses >1,000,000 nodes)** |  | missing |  |  |  |

All recomputed residual, reaction, equilibrium, stress-consistency and energy checks on
the available levels are at most `2.43e-10`, below `1e-8`.

## Verdict 2 — raised-ceiling binary (levels 4..512): **PASS**

On the complete preregistered ladder, `diag_cross + E0` gives observed order
**1.9267** at `n = 512` (inside `[1.5, 2.5]`) and error **-0.0525 %** against
`92.7 MPa` (inside `±1 %`). Every recomputed residual, reaction, equilibrium,
stress-consistency and energy check is at most `9.48e-10`, below `1e-8`.

| n | DOFs | estimate, MPa | Δ vs previous, MPa | order at n | error vs 92.7 MPa | energy, J | true residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 154 | 69.076931 |  |  | -25.4834% | 584.446083 | 3.28e-11 |
| 8 | 562 | 82.020967 | +12.944035 |  | -11.5200% | 601.707198 | 3.59e-11 |
| 16 | 2,146 | 88.654312 | +6.633345 | 0.9645 | -4.3643% | 606.648329 | 4.43e-11 |
| 32 | 8,386 | 91.360282 | +2.705971 | 1.2936 | -1.4452% | 607.938154 | 4.71e-11 |
| 64 | 33,154 | 92.280675 | +0.920393 | 1.5558 | -0.4523% | 608.264469 | 5.19e-11 |
| 128 | 131,842 | 92.555665 | +0.274989 | 1.7429 | -0.1557% | 608.346298 | 7.61e-11 |
| 256 | 525,826 | 92.631414 | +0.075750 | 1.8601 | -0.0740% | 608.366771 | 2.42e-10 |
| 512 | 2,100,226 | 92.651338 | +0.019924 | 1.9267 | -0.0525% | 608.371890 | 9.48e-10 |

Descriptive three-point fit on `n = 128, 256, 512`:
`sigma_0 = 92.659294 MPa`, `c1 = -1.010090 MPa`, `c2 = -1568.580096 MPa`.
Compared with the historical `diag_NE` fit `c1 = +53.87 MPa`, the crossed-cell
mesh suppresses the `O(h)` bias by roughly a factor of `53`. No candidate switch
was made after the run.

## Independent solver cross-check and control

`diag_cross` plane results at `n = 4..64` agree with the independent NumPy banded
Cholesky solver of `plane/validation/le1_diagnostic/` to better than `1.2e-11`
relative (required `< 1e-8`):

| n | rel diff E0 | rel diff corner | rel diff energy | max relative |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 7.26e-13 | 1.46e-13 | 1.51e-13 | 7.26e-13 |
| 8 | 5.51e-13 | 9.36e-13 | 1.19e-13 | 9.36e-13 |
| 16 | 8.90e-12 | 8.60e-12 | 2.36e-13 | 8.90e-12 |
| 32 | 1.19e-11 | 1.14e-11 | 4.02e-13 | 1.19e-11 |
| 64 | 1.12e-11 | 1.09e-11 | 1.55e-12 | 1.12e-11 |

Control from the archived historical `diag_NE + E0` record
(`plane/validation/le1/replay.json`): `n = 512` estimate `92.757843 MPa`,
error `+0.0624 %`, observed order **-0.04495** — failure of the same order
criterion that `diag_cross + E0` now meets.

## Reproduce

For the recorded build, use [revision 993a1168](https://github.com/alaborderie/catory/commit/993a11687fe7022deb4f851d8c4d34f0d6bb426b)
and the toolchain recorded in `results.json`. The first command checks those
hashes by default. On newer solver sources, add `--no-check-results` to that
command to build a new binary with its own provenance. The tests check the
published record's digest separately and verify the new binary and its sidecar
against the current sources. The archived verdict applies to the recorded build.

```sh
python3 plane/validation/le1_stage2/rebuild_raised.py --binary-out /tmp/plane_raised
python3 plane/validation/le1_stage2/stage2.py \
    --n 4 8 16 32 64 128 256 --crosscheck --json stock-up256.json
python3 plane/validation/le1_stage2/stage2.py --binary /tmp/plane_raised \
    --n 4 8 16 32 64 128 256 512 --crosscheck --json raised-full.json
python3 -m unittest discover -s plane/validation/le1_stage2 -v
```

`results.json` stores the two ladders and their separate verdicts; the raised
`n = 512` level may also be obtained separately and combined with the raised
`n <= 256` ladder because the solver outputs are deterministic. The recorded run
stayed below the `8 GiB` lane cap: solver peak RSS `1,136.0 MiB` at `n = 512`;
the Python lane peak was `1,445.8 MiB`.
