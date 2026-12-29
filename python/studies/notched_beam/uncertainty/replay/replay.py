"""Replay offline confrontation indicators from minimal Catory histories.

This is an offline indicator replay, not a new finite-element solve.  It needs
only the original public experimental archive ZIP, the repository
``results.json``/``provenance.json`` and the committed whitelisted scalar
histories (no experimental curves) in ``minimal_histories.json`` (plus the committed h8 aggregate).
It verifies all hashes and provenance links, reconstructs the Ep134 observed
peak from the verified archive (the minimal extract does not store it),
rebuilds the report through the unchanged parent
``confrontation.build_report`` (same validation and formulas as raw mode),
and requires exact identity with the committed ``results.json``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNCERTAINTY = HERE.parent
STUDY = UNCERTAINTY.parent
if str(UNCERTAINTY) not in sys.path:
    sys.path.insert(0, str(UNCERTAINTY))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import confrontation as parent  # noqa: E402
import generate_minimal as generator  # noqa: E402

MINIMAL_SHA256 = (
    "840fc43072393531be40e2be76043dd48d0e3c8f85e16fbf8d1abacc1bf18544")
MINIMAL_PATH = HERE / "minimal_histories.json"
PROVENANCE_PATH = UNCERTAINTY / "provenance.json"
RESULTS_PATH = UNCERTAINTY / "results.json"
H8_PATH = STUDY / "mesh_refinement" / "h8_direct.json"
RESULTS_SCHEMA = "catory-notched-beam-uncertainty-confrontation-2"
TOP_LEVEL_FIELDS = (
    "schema", "note", "provenance_manifest_sha256", "archive_sha256",
    "entries", "linked_committed_h8", "extractor",
)


def _canonical_sha256(value):
    return hashlib.sha256(
        generator.canonical_json(value).encode("utf-8")).hexdigest()


def load_json(path, label):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} JSON: {path}") from exc


def load_minimal(path=MINIMAL_PATH, expected_sha256=MINIMAL_SHA256):
    path = Path(path)
    try:
        actual = parent._sha256_file(path)
    except OSError as exc:
        raise ValueError(f"cannot read minimal histories: {path}") from exc
    if actual != expected_sha256:
        raise ValueError(
            "minimal histories SHA-256 differs from committed fingerprint")
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read minimal histories JSON: {path}") from exc


def _validate_provenance_results(provenance_path, results_path):
    provenance_path = Path(provenance_path)
    results_path = Path(results_path)
    manifest = parent.load_provenance(provenance_path)
    results = load_json(results_path, "committed results")
    if results.get("schema") != RESULTS_SCHEMA:
        raise ValueError("committed results schema mismatch")
    manifest_sha = parent._sha256_file(provenance_path)
    if results.get("inputs", {}).get("provenance_manifest_sha256") != manifest_sha:
        raise ValueError(
            "provenance manifest SHA-256 differs from results.json")
    if results["inputs"]["archive"]["sha256"] != parent.SHA256:
        raise ValueError("results archive SHA-256 differs from pinned archive")
    inputs = manifest["inputs"]
    if results["inputs"]["reference_sha256"] != inputs["Ep134-reference"]["sha256"]:
        raise ValueError("reference SHA-256 link mismatch")
    if results["inputs"]["fit_report_sha256"] != inputs["fit-report"]["sha256"]:
        raise ValueError("fit-report SHA-256 link mismatch")
    if (results["inputs"]["calibration_case_sha256"]
            != inputs["Ep134-calibration"]["sha256"]):
        raise ValueError("calibration case SHA-256 link mismatch")
    for label, case in results["inputs"]["control_cases"].items():
        if label not in inputs:
            raise ValueError(f"results control absent from provenance: {label}")
        if case["sha256"] != inputs[label]["sha256"]:
            raise ValueError(f"{label}: input SHA-256 link mismatch")
        if case["solver_sha256"] != inputs[label]["solver_sha256"]:
            raise ValueError(f"{label}: solver SHA-256 link mismatch")
        if results["solver_fingerprints"].get(label) != inputs[label]["solver_sha256"]:
            raise ValueError(f"{label}: solver fingerprint link mismatch")
    for label in ("Ep134-reference", "fit-report", "Ep134-calibration"):
        if (results["solver_fingerprints"].get(label)
                != inputs[label]["solver_sha256"]):
            raise ValueError(f"{label}: solver fingerprint link mismatch")
    return manifest, results


def _contains_key(value, target):
    if isinstance(value, dict):
        if target in value:
            return True
        return any(_contains_key(item, target) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, target) for item in value)
    return False


def _validate_payload_structure(key, payload, manifest, results):
    provenance = manifest["inputs"][key]
    if not isinstance(payload, dict):
        raise ValueError(f"{key}: minimal payload must be a dict")
    if key == "fit-report":
        if _contains_key(payload, "observed_peak_N"):
            raise ValueError(
                "fit-report: observed_peak_N must not appear in the minimal "
                "extract; it is reconstructed from the archive at replay")
        if set(payload) != {"archive_sha256", "parameters", "cases"}:
            raise ValueError("fit-report: unexpected minimal fields")
        if payload["archive_sha256"] != parent.SHA256:
            raise ValueError("fit-report: archive SHA-256 mismatch")
        if (not isinstance(payload["parameters"], dict)
                or set(payload["parameters"])
                != set(generator.FIT_PARAMETER_FIELDS)):
            raise ValueError("fit-report: unexpected parameter fields")
        cases = payload["cases"]
        if not isinstance(cases, list) or len(cases) != 1:
            raise ValueError("fit-report: expected one calibration case")
        case = cases[0]
        if (not isinstance(case, dict)
                or set(case) != set(generator.FIT_CASE_FIELDS)):
            raise ValueError("fit-report: unexpected case fields")
        if case["specimen"] != "Ep134" or case["role"] != "calibration":
            raise ValueError("fit-report: case is not Ep134 calibration")
        return
    expected = set(generator.CASE_TOP_FIELDS) | {"history"}
    if set(payload) != expected:
        raise ValueError(f"{key}: unexpected minimal case fields")
    if (not isinstance(payload["geometry_m"], dict)
            or set(payload["geometry_m"]) != set(parent.GEOMETRY_FIELDS)):
        raise ValueError(f"{key}: geometry fields do not match whitelist")
    if (not isinstance(payload["at2"], list) or len(payload["at2"]) != 3):
        raise ValueError(f"{key}: at2 must contain three values")
    history = payload["history"]
    if not isinstance(history, list) or len(history) < 2:
        raise ValueError(f"{key}: history must contain at least two rows")
    for index, row in enumerate(history):
        if (not isinstance(row, dict)
                or set(row) != set(parent.FULL_HISTORY_FIELDS)):
            raise ValueError(
                f"{key}: history[{index}] fields do not match whitelist")
    if key in results["inputs"]["control_cases"]:
        expected_case = results["inputs"]["control_cases"][key]
        if payload["specimen"] != expected_case["specimen"]:
            raise ValueError(f"{key}: specimen differs from committed role")
        if payload["method"] != expected_case["method"]:
            raise ValueError(f"{key}: method differs from committed role")
        if payload["h_m"] != expected_case["h_m"]:
            raise ValueError(f"{key}: h_m differs from committed level")
        if len(history) != expected_case["n_steps"]:
            raise ValueError(f"{key}: step count differs from committed case")
        if payload["role"] != parent.EXPECTED_ROLES[payload["specimen"]]:
            raise ValueError(f"{key}: specimen role mismatch")
        if key == "Ep121-h10-refined28-direct":
            if len(history) != 28:
                raise ValueError("refined case must have 28 steps")
    elif key == "Ep134-reference":
        if (payload["specimen"] != "Ep134"
                or payload["role"] != "calibration"
                or payload["method"] != "direct"
                or payload["at2"][0] != parent.REFERENCE_GC_J_M2):
            raise ValueError("Ep134-reference: protocol metadata mismatch")
    elif key == "Ep134-calibration":
        if (payload["specimen"] != "Ep134"
                or payload["role"] != "calibration"
                or payload["method"] != "direct"):
            raise ValueError("Ep134-calibration: protocol metadata mismatch")
        gc = results["calibration_ep134"][
            "parameters_recomputed_from_ep134_peak_only"]["gc_J_m2"]
        if payload["at2"][0] != gc:
            raise ValueError("Ep134-calibration: Gc differs from calibration")
    else:
        raise ValueError(f"{key}: unclassified provenance input")


def validate_minimal_bundle(bundle, manifest, results):
    if not isinstance(bundle, dict):
        raise ValueError("minimal histories must be a JSON object")
    if set(bundle) != set(TOP_LEVEL_FIELDS):
        raise ValueError("minimal histories top-level fields mismatch")
    if bundle["schema"] != generator.SCHEMA:
        raise ValueError("minimal histories schema mismatch")
    if not isinstance(bundle["note"], str) or not bundle["note"]:
        raise ValueError("minimal histories note missing")
    if bundle["archive_sha256"] != parent.SHA256:
        raise ValueError("minimal histories archive SHA-256 mismatch")
    if (bundle["provenance_manifest_sha256"]
            != results["inputs"]["provenance_manifest_sha256"]):
        raise ValueError(
            "minimal histories provenance manifest SHA-256 mismatch")
    extractor = bundle["extractor"]
    if (not isinstance(extractor, dict)
            or set(extractor) != set(generator.EXTRACTOR_FIELDS)):
        raise ValueError("extractor metadata fields mismatch")
    expected_extractor = {
        "script": "generate_minimal.py",
        "script_sha256": parent._sha256_file(Path(generator.__file__)),
        "raw_source_sha256_field": "source_file_sha256",
        "extract_payload_sha256_field": "payload_sha256",
        "whole_extract_sha256_pinned_in": "replay.py:MINIMAL_SHA256",
        "replayable": True,
    }
    if extractor != expected_extractor:
        raise ValueError("extractor metadata differs from replayable extractor")
    inputs = manifest["inputs"]
    h8 = bundle["linked_committed_h8"]
    if (not isinstance(h8, dict)
            or set(h8) != set(generator.H8_LINK_FIELDS)):
        raise ValueError("linked h8 metadata fields mismatch")
    expected_h8 = {
        "provenance_key": "Ep121-h8-direct",
        "kind": inputs["Ep121-h8-direct"]["kind"],
        "sha256": inputs["Ep121-h8-direct"]["sha256"],
        "solver_sha256": inputs["Ep121-h8-direct"]["solver_sha256"],
        "input_sha256": inputs["Ep121-h8-direct"]["input_sha256"],
    }
    if h8 != expected_h8:
        raise ValueError("linked h8 metadata differs from provenance")
    entries = bundle["entries"]
    if not isinstance(entries, dict):
        raise ValueError("minimal entries must be a dict")
    if set(entries) != set(parent.PROVENANCE_EXTERNAL_KEYS):
        raise ValueError("minimal entries keys differ from external provenance keys")
    for key in parent.PROVENANCE_EXTERNAL_KEYS:
        entry = entries[key]
        if not isinstance(entry, dict):
            raise ValueError(f"{key}: minimal entry must be a dict")
        if set(entry) != set(generator.ENTRY_FIELDS):
            raise ValueError(f"{key}: minimal entry fields mismatch")
        provenance = inputs[key]
        if entry["provenance_key"] != key:
            raise ValueError(f"{key}: provenance key mismatch")
        if entry["kind"] != "preserved_external" or entry["kind"] != provenance["kind"]:
            raise ValueError(f"{key}: provenance kind mismatch")
        if entry["role"] != provenance["role"]:
            raise ValueError(f"{key}: provenance role mismatch")
        if entry["source_file_sha256"] != provenance["sha256"]:
            raise ValueError(f"{key}: source file SHA-256 link mismatch")
        if entry["solver_sha256"] != provenance["solver_sha256"]:
            raise ValueError(f"{key}: solver SHA-256 link mismatch")
        if entry["source_format"] != generator.SOURCE_FORMAT:
            raise ValueError(f"{key}: source format mismatch")
        parent._require_sha256(entry["payload_sha256"],
                               f"{key}.payload_sha256")
        if entry["payload_sha256"] != generator.payload_sha256(entry["payload"]):
            raise ValueError(f"{key}: payload SHA-256 mismatch")
        _validate_payload_structure(key, entry["payload"], manifest, results)
    return True


def _first_difference(first, second, path="$"):
    if type(first) is not type(second):
        return f"{path}: type {type(first).__name__} != {type(second).__name__}"
    if isinstance(first, dict):
        if set(first) != set(second):
            return f"{path}: keys differ"
        for key in first:
            diff = _first_difference(first[key], second[key],
                                     f"{path}.{key}")
            if diff is not None:
                return diff
        return None
    if isinstance(first, list):
        if len(first) != len(second):
            return f"{path}: length differs"
        for index, (left, right) in enumerate(zip(first, second)):
            diff = _first_difference(left, right, f"{path}[{index}]")
            if diff is not None:
                return diff
        return None
    if first != second:
        return f"{path}: recomputed differs from committed results"
    return None


def replay_report(archive_path, minimal_path=MINIMAL_PATH,
                  provenance_path=PROVENANCE_PATH,
                  results_path=RESULTS_PATH,
                  expected_minimal_sha256=MINIMAL_SHA256):
    manifest, results = _validate_provenance_results(
        provenance_path, results_path)
    bundle = load_minimal(minimal_path, expected_minimal_sha256)
    validate_minimal_bundle(bundle, manifest, results)
    h8_entry = manifest["inputs"]["Ep121-h8-direct"]
    h8_path = Path(H8_PATH)
    if parent._sha256_file(h8_path) != h8_entry["sha256"]:
        raise ValueError("committed h8 file SHA-256 differs from provenance")
    h8_data = load_json(h8_path, "committed h8 aggregate")
    archive = Path(archive_path)
    if parent._sha256_file(archive) != parent.SHA256:
        raise ValueError("experimental archive SHA-256 mismatch")
    records = {
        specimen: parent.extract(archive, specimen)
        for specimen in parent.SPECIMENS
    }
    dispersion = parent.archive_group_dispersion(archive)
    entries = bundle["entries"]
    reference = entries["Ep134-reference"]["payload"]
    reference_history = parent._validate_reference(reference, records["Ep134"])
    calibration = parent._recompute_calibration(
        records["Ep134"], reference_history)
    fit = copy.deepcopy(entries["fit-report"]["payload"])
    fit["cases"][0]["observed_peak_N"] = calibration["measured_peak_N"]
    calibration_case = {
        "data": entries["Ep134-calibration"]["payload"],
        "sha256": entries["Ep134-calibration"]["source_file_sha256"],
    }
    controls = []
    for label in results["inputs"]["control_cases"]:
        if label == "Ep121-h8-direct":
            controls.append({
                "label": label,
                "data": h8_data,
                "sha256": h8_entry["sha256"],
                "solver_sha256": h8_entry["solver_sha256"],
            })
        else:
            entry = entries[label]
            controls.append({
                "label": label,
                "data": entry["payload"],
                "sha256": entry["source_file_sha256"],
                "solver_sha256": entry["solver_sha256"],
            })
    hashes = {
        "provenance_manifest_sha256":
            results["inputs"]["provenance_manifest_sha256"],
        "reference_sha256": entries["Ep134-reference"]["source_file_sha256"],
        "fit_report_sha256": entries["fit-report"]["source_file_sha256"],
        "calibration_case_sha256":
            entries["Ep134-calibration"]["source_file_sha256"],
        "reference_solver_sha256":
            entries["Ep134-reference"]["solver_sha256"],
        "fit_report_solver_sha256":
            entries["fit-report"]["solver_sha256"],
        "calibration_case_solver_sha256":
            entries["Ep134-calibration"]["solver_sha256"],
    }
    recomputed = parent.build_report(
        records=records,
        reference=reference,
        fit_report=fit,
        controls=controls,
        calibration_case=calibration_case,
        hashes=hashes,
        experimental_dispersion=dispersion,
    )
    difference = _first_difference(recomputed, results)
    if difference is not None:
        raise ValueError(f"recomputed indicators differ from results.json: "
                         f"{difference}")
    return recomputed, results, bundle


def replay(archive_path, **kwargs):
    recomputed, results, bundle = replay_report(archive_path, **kwargs)
    summary = {
        "mode": "offline_indicator_replay_not_new_solve",
        "report_identical_to_results_json": True,
        "minimal_sha256": kwargs.get(
            "expected_minimal_sha256", MINIMAL_SHA256),
        "provenance_manifest_sha256":
            results["inputs"]["provenance_manifest_sha256"],
        "archive_sha256": parent.SHA256,
        "results_file_sha256": parent._sha256_file(
            kwargs.get("results_path", RESULTS_PATH)),
        "recomputed_report_canonical_sha256": _canonical_sha256(recomputed),
        "controls": {
            label: {
                "predicted_peak_N": summary["predicted_peak_N"],
                "relative_peak_error": summary["relative_peak_error"],
                "rms_N": summary["common_domain_metrics"]["rms_N"],
            }
            for label, summary in recomputed["controls"].items()
        },
    }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="original verified Zenodo archive ZIP")
    parser.add_argument("--minimal", type=Path, default=MINIMAL_PATH)
    parser.add_argument("--provenance", type=Path, default=PROVENANCE_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    args = parser.parse_args(argv)
    try:
        summary = replay(
            args.archive, minimal_path=args.minimal,
            provenance_path=args.provenance, results_path=args.results)
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"replay: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
