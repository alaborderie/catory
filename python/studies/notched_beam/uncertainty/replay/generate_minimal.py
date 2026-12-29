"""Generate whitelisted minimal Catory scalar histories for offline replay.

This generator reads the ten preserved external Catory outputs whose exact
SHA-256 values are fixed by ``../provenance.json``, verifies each source file
against that manifest, and keeps only the whitelisted scalar metadata and
history fields needed by the unchanged parent ``confrontation.py`` builder.
It copies no experimental curve or sample, no nodal points/cells/damage
arrays and no local paths into the output.  ``geometry_m`` comes from the
archive and the Ep134 calibration parameters come from the archived Ep134
peak, so this extract is not independent of the experiments.  The fit-report
payload is whitelisted to the archive fingerprint, three calibration
parameters and the single Ep134 calibration case fields
``specimen``/``role``/``solved``/``predicted_peak_N``; the experimental
observed peak is not stored in the extract and is reconstructed from the
verified archive at replay, while ``scale``, ``Gc`` and ``predicted_peak_N``
remain derived from that archived Ep134 peak.  Observed CMOD, bias, RMS,
metrics and the Ep235/Ep121 fit cases are excluded.  The committed
``minimal_histories.json`` is compact JSON; its whole-file SHA-256 is pinned
in ``replay.py``, each entry carries its extraction payload SHA-256 next to
its raw source SHA-256, and the generator script hash is embedded so the
replayable extractor is identified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNCERTAINTY = HERE.parent
if str(UNCERTAINTY) not in sys.path:
    sys.path.insert(0, str(UNCERTAINTY))

import confrontation as parent  # noqa: E402

SCHEMA = "catory-notched-beam-uncertainty-minimal-histories-3"
SOURCE_FORMAT = "minimal_whitelist_v1"
NOTE = (
    "Minimal Catory scalar-history extract, whitelisted from the ten "
    "preserved external outputs bound by provenance.json; no experimental "
    "curve or sample, nodal fields or private paths. The Ep134 observed peak "
    "is not stored and is reconstructed from the archive at replay; geometry "
    "and Ep134 calibration derive from the archive/Ep134 peak, so this "
    "extract is not independent of the experiments."
)
CASE_TOP_FIELDS = (
    "specimen", "role", "geometry_m", "h_m", "spectral", "at2", "method",
    "requested_width_m", "bilateral_loading",
)
FIT_PARAMETER_FIELDS = ("scale", "gc_J_m2", "travel_m")
FIT_CASE_FIELDS = (
    "specimen", "role", "solved", "predicted_peak_N",
)
H8_LINK_FIELDS = (
    "provenance_key", "kind", "sha256", "solver_sha256", "input_sha256",
)
EXTRACTOR_FIELDS = (
    "script", "script_sha256", "raw_source_sha256_field",
    "extract_payload_sha256_field", "whole_extract_sha256_pinned_in",
    "replayable",
)
ENTRY_FIELDS = (
    "provenance_key", "kind", "role", "source_file_sha256",
    "solver_sha256", "source_format", "payload", "payload_sha256",
)


def canonical_json(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def payload_sha256(payload):
    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")).hexdigest()


def minimal_case(data, label):
    """Return a whitelisted full-case payload accepted by the parent."""
    if not isinstance(data, dict):
        raise ValueError(f"{label}: source case must be a JSON object")
    for field in CASE_TOP_FIELDS:
        if field not in data:
            raise ValueError(f"{label}: source case missing {field}")
    geometry = data["geometry_m"]
    if not isinstance(geometry, dict):
        raise ValueError(f"{label}: geometry_m must be a dict")
    for field in parent.GEOMETRY_FIELDS:
        if field not in geometry:
            raise ValueError(f"{label}: geometry_m missing {field}")
    at2 = data["at2"]
    if not isinstance(at2, (list, tuple)) or len(at2) != 3:
        raise ValueError(f"{label}: at2 must contain three values")
    history = data.get("history")
    if not isinstance(history, (list, tuple)) or len(history) < 2:
        raise ValueError(f"{label}: source history must have at least 2 rows")
    rows = []
    for index, row in enumerate(history):
        if not isinstance(row, dict):
            raise ValueError(f"{label}: history[{index}] must be a dict")
        for field in parent.FULL_HISTORY_FIELDS:
            if field not in row:
                raise ValueError(
                    f"{label}: history[{index}] missing {field}")
        kept = {}
        for field in parent.FULL_HISTORY_FIELDS:
            value = row[field]
            if field == "pad_gap_m" and isinstance(value, (list, tuple)):
                value = list(value)
            kept[field] = value
        rows.append(kept)
    return {
        "specimen": data["specimen"],
        "role": data["role"],
        "geometry_m": {
            field: geometry[field] for field in parent.GEOMETRY_FIELDS},
        "h_m": data["h_m"],
        "spectral": data["spectral"],
        "at2": list(at2),
        "method": data["method"],
        "requested_width_m": data["requested_width_m"],
        "bilateral_loading": data["bilateral_loading"],
        "history": rows,
    }


def minimal_fit_report(data, label):
    """Return only the calibration case fields read by the parent."""
    if not isinstance(data, dict):
        raise ValueError(f"{label}: fit report must be a JSON object")
    if data.get("archive_sha256") != parent.SHA256:
        raise ValueError(f"{label}: fit report archive_sha256 mismatch")
    parameters = data.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError(f"{label}: fit report parameters must be a dict")
    for field in FIT_PARAMETER_FIELDS:
        if field not in parameters:
            raise ValueError(f"{label}: fit parameters missing {field}")
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{label}: fit report cases must be a list")
    calibration_cases = [
        case for case in cases
        if isinstance(case, dict) and case.get("specimen") == "Ep134"]
    if len(calibration_cases) != 1:
        raise ValueError(f"{label}: fit report needs one Ep134 case")
    case = calibration_cases[0]
    for field in FIT_CASE_FIELDS:
        if field not in case:
            raise ValueError(f"{label}: Ep134 case missing {field}")
    return {
        "archive_sha256": data["archive_sha256"],
        "parameters": {
            field: parameters[field] for field in FIT_PARAMETER_FIELDS},
        "cases": [{
            field: case[field] for field in FIT_CASE_FIELDS}],
    }


def minimal_payload(key, data):
    if key == "fit-report":
        return minimal_fit_report(data, key)
    return minimal_case(data, key)


def build_bundle(provenance_document, provenance_path, input_paths):
    manifest = parent.validate_provenance_manifest(provenance_document)
    if set(input_paths) != set(parent.PROVENANCE_EXTERNAL_KEYS):
        raise ValueError(
            "generator requires exactly the ten external provenance keys")
    entries = {}
    for key in parent.PROVENANCE_EXTERNAL_KEYS:
        path = Path(input_paths[key])
        entry = parent.verify_input_provenance(manifest, key, path)
        if entry["kind"] != "preserved_external":
            raise ValueError(f"{key}: unexpected provenance kind")
        try:
            source = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{key}: cannot read source JSON") from exc
        payload = minimal_payload(key, source)
        entries[key] = {
            "provenance_key": key,
            "kind": entry["kind"],
            "role": entry["role"],
            "source_file_sha256": entry["sha256"],
            "solver_sha256": entry["solver_sha256"],
            "source_format": SOURCE_FORMAT,
            "payload": payload,
            "payload_sha256": payload_sha256(payload),
        }
    h8 = manifest["inputs"]["Ep121-h8-direct"]
    linked_h8 = {
        "provenance_key": "Ep121-h8-direct",
        "kind": h8["kind"],
        "sha256": h8["sha256"],
        "solver_sha256": h8["solver_sha256"],
        "input_sha256": h8["input_sha256"],
    }
    extractor = {
        "script": "generate_minimal.py",
        "script_sha256": parent._sha256_file(Path(__file__)),
        "raw_source_sha256_field": "source_file_sha256",
        "extract_payload_sha256_field": "payload_sha256",
        "whole_extract_sha256_pinned_in": "replay.py:MINIMAL_SHA256",
        "replayable": True,
    }
    return {
        "schema": SCHEMA,
        "note": NOTE,
        "provenance_manifest_sha256": parent._sha256_file(provenance_path),
        "archive_sha256": parent.SHA256,
        "entries": entries,
        "linked_committed_h8": linked_h8,
        "extractor": extractor,
    }


def encode_bundle(bundle):
    return canonical_json(bundle) + "\n"


def _parse_inputs(items):
    paths = {}
    for item in items:
        if "=" not in item:
            raise ValueError("--input must be KEY=PATH")
        key, path = item.split("=", 1)
        if not key or not path or key in paths:
            raise ValueError("--input must be unique KEY=PATH")
        paths[key] = Path(path)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", type=Path,
                        default=HERE.parent / "provenance.json")
    parser.add_argument("--input", action="append", default=[],
                        metavar="KEY=PATH")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = parent.load_provenance(args.provenance)
        bundle = build_bundle(
            manifest, args.provenance, _parse_inputs(args.input))
        encoded = encode_bundle(bundle)
        args.output.write_text(encoded)
        summary = {
            "schema": SCHEMA,
            "entries": len(bundle["entries"]),
            "minimal_sha256": hashlib.sha256(
                encoded.encode("utf-8")).hexdigest(),
            "provenance_manifest_sha256":
                bundle["provenance_manifest_sha256"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"generate-minimal: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
