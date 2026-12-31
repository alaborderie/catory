# Protocol Addendum — Raised Input-Ceiling Auxiliary Binary

**Date:** 2026-12-31  
**Applies to:** `plane/validation/le1_stage2/PROTOCOL.md`, which was committed
before any run at `n >= 128`; this dated addendum was committed separately after
the original protocol and before the `n = 512` value was observed.

## 1. Deviation forced by the documented input ceiling

During execution, the stock `plane` binary refused the preregistered `diag_cross`
mesh at `n = 512` with exit code 2:

    plane: line 1000003: more than 1000000 nodes

`plane/README.md` documents hard input limits of `1,000,000` nodes and
`2,000,000` elements. The preregistered crossed mesh at `n = 512` has
`1,050,113` nodes and `2,097,152` elements, so the level cannot be constructed
for the stock binary without changing the mesh, which is forbidden. This
ceiling was encountered before observing any `n = 512` estimate; the decision
below was made before inspecting that value.

## 2. Auxiliary binary, exact patch and reproducibility

An auxiliary build is made in a temporary directory from copies of
`workspace.blood`, `fem/`, `plane/src/`, `solid/src/` and `thermal/src/`. Only
`plane/src/input.blood` is patched, on exactly two lines:

    const MAX_NODES: u64 = 1000000     ->  const MAX_NODES: u64 = 1200000
    const MAX_ELEMENTS: u64 = 2000000  ->  const MAX_ELEMENTS: u64 = 2400000

All other source bytes are identical to the repository tree, and `plane/src/`
in the repository is not modified. `rebuild_raised.py` in this directory
rebuilds the auxiliary binary in a temporary directory, verifies the exact
two-line patch, and reports the patched source hash and built binary hash. When
given `--binary-out`, it also writes an adjacent `.provenance.json` sidecar
(source hash, binary hash, patched input hash, stock source hash and exact
patch). `stage2.py` probes binary behavior with a tiny input declaring node
`1,000,001`: a ceiling refusal identifies the stock behavior (any adjacent
sidecar is refused); passing the ceiling identifies raised behavior and
requires a valid matching sidecar whose `binary_kind` agrees with the probe,
whatever the binary path. An unknown binary without a valid sidecar is refused.

The candidate, mesh pattern, estimator, geometry, loads, supports, levels,
criteria, thresholds, reference value and solver algorithm are unchanged.

## 3. Two separate verdicts

1. **Stock binary:** the ladder stops at `n = 256` because `n = 512` is refused
   at the documented input ceiling. The preregistered final level is missing,
   so this record is explicitly **NOT PASS** (incomplete), with its own
   levels, failures and hashes.
2. **Raised-ceiling binary:** the complete ladder `n = 4, 8, 16, 32, 64, 128,
   256, 512` is evaluated under the same preregistered criteria and reported
   with its own verdict, patch, source hash, binary hash and per-level binary
   provenance.

Both records are kept separate in `results.json` and `README.md`; the stock
record is never presented as a PASS, and the raised-ceiling record is clearly
labelled as an auxiliary build rather than the stock binary.
