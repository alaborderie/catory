# Minimal-history replay of the offline confrontation indicators

This is a distinct, self-contained replay lot: it adds only files in
`python/studies/notched_beam/uncertainty/replay/` and leaves the code,
results and provenance of the reviewed confrontation base (`a1fcb7d`)
unchanged (documentation is not covered by that guarantee).  It replays the
**offline indicator calculation**—it is not a new finite-element solve and
does not regenerate any mechanical history.

A third party with only the original public experimental archive, this
repository and the committed whitelisted file
[`minimal_histories.json`](minimal_histories.json) can recompute the full
report and check its identity with
[`../results.json`](../results.json):

```sh
python3 -I python/studies/notched_beam/uncertainty/replay/replay.py \
  --archive /path/to/zenodo.24785838.zip
```

The archive must match its pinned SHA-256
`842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859`.
No private raw Catory output file is read by `replay.py`.  The committed
`minimal_histories.json` replaces the ten external preserved outputs for
this offline replay; the committed `../../mesh_refinement/h8_direct.json`
file is the eleventh, already-public provenance input.

## Whitelist and file contents

`minimal_histories.json` is compact JSON (106,399 bytes, SHA-256
`840fc43072393531be40e2be76043dd48d0e3c8f85e16fbf8d1abacc1bf18544`,
pinned as `MINIMAL_SHA256` in `replay.py`).  It contains **only** whitelisted
Catory simulation metadata and scalar history values; it contains no
experimental curve or sample, point/cell array, nodal damage field or local
path.  The Ep134 observed peak is not stored and is reconstructed from the
archive at replay; `scale`, `Gc` and `predicted_peak_N` remain derived from
that archived Ep134 peak, `geometry_m` derives from the archive, and the
extract is **not independent of the experiments**.

- for each full case payload, the whitelisted top-level fields are
  `specimen`, `role`, the six `geometry_m` fields, `h_m`, `spectral`, `at2`,
  `method`, `requested_width_m`, `bilateral_loading` and `history`;
- every history row keeps exactly `confrontation.FULL_HISTORY_FIELDS`:
  `force_N`, `cmod_m`, `travel_m`, `left_N`, `right_N`, `tensile_pad_N`,
  `max_damage`, `pad_gap_m`, `work_trapezoid_J`, `elastic_J`, `fracture_J`,
  `work_gap_J`, `mechanical_residual`, `damage_residual`,
  `force_imbalance_N`;
- the fit-report payload is whitelisted and excludes `fit.json` as-is: it
  keeps only `archive_sha256`, the three calibration parameter fields and
  the single Ep134 calibration case fields `specimen`, `role`, `solved`,
  `predicted_peak_N`.  `observed_peak_N` is **refused** if present in the
  minimal extract and is reconstructed from the verified archive at replay;
  the observed-versus-archive comparison is therefore not independent at
  replay, while the predicted/observed controls and parameters remain, and
  calibration makes the measured peak deducible.  Observed CMOD,
  `metrics`/bias/RMS and the Ep235/Ep121 fit cases are excluded.  `scale`,
  `Gc` and `predicted_peak_N` remain derived from the archived Ep134 peak;
  there is no experimental curve in the extract;
- each of the ten entry records carries `provenance_key`, `kind`, `role`,
  `source_file_sha256`, `solver_sha256`, `source_format`,
  `payload_sha256` (SHA-256 of canonical compact JSON of the payload) and
  the payload; `linked_committed_h8` records the provenance link for the
  committed h8 aggregate.

The bundle schema is
`catory-notched-beam-uncertainty-minimal-histories-3`.  It records
`provenance_manifest_sha256`
(`05200b69c4f1bad519f108aa49d4ed8e7449165a4aa092129221678aa4823dd0`) and
`archive_sha256`, linking every one of the ten external entries to its
`../provenance.json` record (original raw-file SHA-256 and declared solver
binary SHA-256) plus the committed `Ep121-h8-direct` link.  Because a
whitelisted extract has a different SHA-256 from its raw source, the proof
chain records three things: the raw file SHA-256 (`source_file_sha256`), the
per-entry extract payload SHA-256 (`payload_sha256`), and the whole minimal
file SHA-256 pinned as `MINIMAL_SHA256` in `replay.py`.  It also embeds an
`extractor` block naming the replayable `generate_minimal.py` extractor and
its script SHA-256, plus the field names carrying the raw and extract
digests.  Thus the
minimal file does not replace provenance; it is bound to it, and `replay.py`
verifies the extractor metadata against the committed generator.
`results.json` in turn stores the same provenance manifest SHA-256.

## Reuse of existing calculations; no parent patch required

`replay.py` imports the unchanged parent `../confrontation.py` and calls its
`extract`, `archive_group_dispersion`, `load_provenance`,
`verify_input_provenance` and `build_report` functions.  It does not copy
the metric, dispersion, validation or comparison formulas.  Minimal cases
have exactly the fields required by the parent `_validate_full_case` /
`_validate_reference` / `_validate_fit_report` / `_validate_full_history`
validators, so raw-mode validation (energy identities, monotonic travel and
damage, finite values, frozen protocol, residual/contact flags) runs
unchanged and is not weakened.  The h8 path and its internal solver/input
fingerprints remain validated by the parent h8 validator.

No parent-code adaptation is required and no private parent patch is
prepared.  The existing `confrontation.py` accepts the whitelisted case
payloads directly; modifying it would risk the reviewed raw mode without
benefit.

## Replay checks

`replay.py` verifies, before computing:

1. the committed `provenance.json` SHA-256 against `results.json`, and the
   archive/input/solver hash links between provenance and results;
2. the minimal file SHA-256 against `MINIMAL_SHA256`, its exact schema,
   fields, ten entry keys and committed-h8 link;
3. each entry's `source_file_sha256` and `solver_sha256` against
   `provenance.json`, its `payload_sha256` against canonical payload JSON,
   whitelisted payload shapes (including explicit refusal of any
   `observed_peak_N` field in the minimal extract) and the embedded extractor
   script SHA-256;
4. case-specific metadata against `results.json` (specimen, method, h level,
   step count, reference Gc and calibrated Gc), so swapping payloads or
   provenance fields is refused;
5. the committed h8 file SHA-256 and the public archive SHA-256.

It reconstructs `observed_peak_N` from the verified archive record through
the parent `_validate_reference` and `_recompute_calibration`, then rebuilds
the report through the parent and requires exact equality with every field
of `../results.json`; any corruption, permutation or mismatch exits with
code 2 and a diagnostic.  The command was run from the verified archive and
committed files with result `report_identical_to_results_json: true`,
recomputed report canonical SHA-256
`929cc15dd8ae44b602171d56eaab3ccbd5af37ffda51d5d98fcd14fbab5446e7`,
and results-file SHA-256
`a1ce2868e040ca1265cd5e661c5d9cc5bb1bdaf0326c7c85c17e1e425155314a`.

### Replay versus a new resolution

| Operation | Inputs | What it establishes |
| --- | --- | --- |
| This replay (`replay.py`) | public archive + repo + minimal scalar histories | exact offline recomputation of indicators/aggregates from recorded Catory scalar histories; no solver run |
| New resolution (`../confrontation.py` or parent solver commands) | verified archive + ten preserved full outputs (or a new solver build/run producing new histories) | new mechanical/path resolution and new indicators; outside this replay |

## Generator

`generate_minimal.py` produced `minimal_histories.json` from the ten
verified preserved external outputs.  It accepts logical provenance keys
only and verifies each input SHA-256 against `../provenance.json` before
whitelisting:

```sh
python3 -I python/studies/notched_beam/uncertainty/replay/generate_minimal.py \
  --provenance python/studies/notched_beam/uncertainty/provenance.json \
  --input Ep134-reference=... --input fit-report=... \
  --input Ep134-calibration=... --input Ep235-h10-direct=... \
  --input Ep121-h10-direct=... --input Ep121-h10-pcg=... \
  --input Ep121-h20-direct=... --input Ep121-h15-direct=... \
  --input Ep121-h12p5-direct=... \
  --input Ep121-h10-refined28-direct=... \
  --output python/studies/notched_beam/uncertainty/replay/minimal_histories.json
```

Re-running the generator on the verified original outputs reproduced the
committed file byte for byte (same SHA-256 above).  The generator refuses a
missing/extra provenance key, source SHA mismatch, missing required
whitelist field, malformed fit report or duplicate Ep134 case.

## Provenance limits and declaration

- The ten external full simulation JSON files do not embed their solver
  binary SHA-256; the provenance manifest link from each of those files to
  `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b` is
  **declarative**, corroborated by the preserved `metadata.txt`,
  `preflight.json` and refinement README records.  It does not
  cryptographically prove which binary produced those ten files.  Only the
  committed h8 aggregate embeds its own solver and input SHA-256
  (`505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38` and
  `3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72`),
  which replay cross-checks.
- The experimental archive is referenced by its public DOI
  <https://doi.org/10.5281/zenodo.24785838> and pinned SHA-256; this offline
  lot makes no legal or licence assertion about it and made no network
  request.  It uses only the local verified archive copy.
- This lot prepares an indicator replay, not a new mechanical solve.

## Tests

Three light offline tests require no archive, no solver and no private
outputs (bounded 60 s / 1 GiB):

```sh
timeout 60s bash -c 'ulimit -c 0; ulimit -v 1048576;
  python3 -I -B -m unittest discover \
  -s python/studies/notched_beam/uncertainty/replay -p "test_*.py" -v'
```

They cover committed minimal-file hashes/cleanliness/provenance links and
extractor SHA-256, fit-report whitelist excluding observed CMOD/metrics/
bias/RMS/`observed_peak_N`, explicit refusal of an extract containing
`observed_peak_N`, refusal of byte corruption/truncation/missing files and
semantic permutations (payload swaps across h levels, methods, specimens,
reference/calibration, provenance fields, extractor metadata, missing entry,
extra field, payload/source/solver hash tampering), generator whitelist
construction and source-hash/missing-input refusal.  The archive-backed
identity replay above is verified by the command output rather than
requiring the public ZIP inside the lightweight unit suite.
