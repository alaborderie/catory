#!/usr/bin/env python3
"""Explicit PAUSE gate between the ny=1024 trial and any 10M step.

This gate only evaluates already-produced JSON reports.  It never launches a
solver, never allocates solver vectors, and never authorizes a 10M run: even
without a triggered PAUSE criterion the decision remains manual review only.
Physical solver thresholds (PCG_TARGET=5e-11, PCG_ACCEPT=1e-10) are untouched;
the PAUSE limits below are separate review criteria.

    python3 -I perf/phase5/scale/pause_gate.py \
      --candidate perf/phase5/scale/results/ny1024-trial-traced.json \
      --baseline perf/phase5/scale/results/ny768-trial-traced.json \
      --out perf/phase5/scale/results/ny1024-pause-gate.json

The gate is fail-closed: missing, malformed, non-finite, refused preflight or
failed validation fields trigger a PAUSE criterion instead of being ignored.
Exit status: 0 only when both reports are structurally valid and no PAUSE
criterion triggers (still manual review only); 1 when PAUSE is required; 2 when
an input file cannot be read as a bounded JSON object (a refusal is also a
PAUSE, never an authorization).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

CANDIDATE_NY = 1024
BASELINE_NY = 768

PAUSE_TRUE_RESIDUAL = 8e-11
PAUSE_EXCESS_RESIDUAL = 5e-11
PAUSE_MAX_PASSES = 3
PAUSE_MAX_ITERATIONS = 30000
PAUSE_MAX_TIME_S = 3200.0
PAUSE_MAX_RSS_MIB = 250.0
PAUSE_MAX_RSS_KIB = 256000
PAUSE_REACTION_BAND = 0.20
MAX_SAFE_INT = (1 << 63) - 1

REPORT_READ_LIMIT_BYTES = 4 * 1024 * 1024
REACTION_KEYS = ("rx_middle_N", "ry_middle_N", "rx_top_N")
BALANCE_KEYS = ("total_fx_N", "total_fy_N", "total_mz_Nm")
WITNESS_KEYS = ("left_mid", "right_mid", "left_bottom", "right_top", "center")
REQUIRED_SCHEMA = "catory-phase5-scale-v1"
PCG_SOURCE_SHA256 = "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"

PAUSE_LABELS = {
    "true_residual_above_8e-11": "vrai résidu > 8e-11",
    "true_recursive_excess_above_5e-11": "sqrt(max(0, vrai²-récursif²)) > 5e-11",
    "more_than_3_passes": "plus de 3 passes",
    "stagnation": "stagnation",
    "iterations_above_30000": "plus de 30 000 itérations",
    "time_above_3200_s": "temps > 3 200 s",
    "rss_above_250_MiB": "RSS pic > 250 Mio",
    "normalized_reaction_outside_20pct_vs_ny768": "réactions normalisées /ny² hors ±20 % vs ny768",
    "preflight_refused": "préflight refusé ou absent",
    "check_failed": "contrôle en échec ou rapport invalide",
}


class GateInputError(ValueError):
    """The candidate or baseline file cannot be read as a bounded JSON object."""


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(number)


def _is_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -MAX_SAFE_INT <= value <= MAX_SAFE_INT
    )


def _is_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    if any(character not in "0123456789abcdefABCDEF" for character in value):
        return False
    return any(character != "0" for character in value)


def _rss_consistent(sample):
    kib = sample.get("peak_rss_kib")
    mib = sample.get("peak_rss_MiB")
    if not _is_int(kib) or kib < 0 or not _finite_number(mib) or float(mib) < 0.0:
        return False
    return abs(float(mib) - round(kib / 1024.0, 1)) <= 1e-9


def _is_nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def _close(left, right):
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-18)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_report(path):
    path = Path(path)
    try:
        with open(path, "rb") as stream:
            data = stream.read(REPORT_READ_LIMIT_BYTES + 1)
    except OSError as error:
        raise GateInputError(f"cannot read report {path}: {error}") from error
    if len(data) > REPORT_READ_LIMIT_BYTES:
        raise GateInputError(f"report {path} exceeds bounded size")
    try:
        report = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as error:
        raise GateInputError(f"malformed JSON in {path}: {error}") from error
    if not isinstance(report, dict):
        raise GateInputError(f"report {path} is not a JSON object")
    return report, _sha256_bytes(data), len(data)


def load_report(path):
    return _read_report(path)[0]


def expected_counts(ny):
    nx = 2 * ny
    nodes = (nx + 1) * (ny + 1)
    elements = 2 * nx * ny
    dofs = 2 * nodes
    return {
        "ny": ny,
        "nx": nx,
        "nodes": nodes,
        "elements": elements,
        "dofs": dofs,
        "free_dofs": dofs - 3,
    }


def _view(report):
    if not isinstance(report, dict):
        return {}
    if report.get("kind") == "compare-with-pcg" and isinstance(report.get("scale"), dict):
        merged = dict(report)
        merged.update(report["scale"])
        return merged
    return report


def _last_sample(report):
    samples = report.get("samples")
    if isinstance(samples, list) and samples and all(isinstance(s, dict) for s in samples):
        return samples
    return []


def _report_passes(report):
    if not isinstance(report, dict):
        return None
    passes = report.get("passes_last")
    if isinstance(passes, list) and passes and all(isinstance(p, dict) for p in passes):
        return passes
    samples = _last_sample(report)
    if samples:
        passes = samples[-1].get("passes")
        if isinstance(passes, list) and passes and all(isinstance(p, dict) for p in passes):
            return passes
    return None


def _issue(issues, label, message):
    issues.append(f"{label}: {message}")


def _validate_geometry(obj, expected, label, issues, keys):
    if not isinstance(obj, dict):
        _issue(issues, label, "not an object")
        return False
    ok = True
    for actual_key, expected_key in keys:
        value = obj.get(actual_key)
        if not _is_int(value) or value != expected[expected_key]:
            _issue(issues, label, f"{actual_key} invalid for ny={expected['ny']}")
            ok = False
    return ok


CASE_GEOMETRY_KEYS = (
    ("ny", "ny"),
    ("nx", "nx"),
    ("nodes", "nodes"),
    ("elements", "elements"),
    ("dofs", "dofs"),
    ("free_dofs", "free_dofs"),
)
SAMPLE_GEOMETRY_KEYS = (
    ("ny", "ny"),
    ("nodes", "nodes"),
    ("elements", "elements"),
    ("dofs", "dofs"),
    ("free", "free_dofs"),
)
HEADER_GEOMETRY_KEYS = (
    ("ny", "ny"),
    ("nodes", "nodes"),
    ("elements", "elements"),
    ("dofs", "dofs"),
    ("free", "free_dofs"),
)


def _validate_provenance(report, label, issues):
    value = report.get("provenance")
    if not isinstance(value, dict):
        _issue(issues, label, "missing provenance object")
        return
    for key in ("generated_source_sha256", "scale_binary_sha256",
                "blood_version", "source_generation"):
        if key == "generated_source_sha256" or key == "scale_binary_sha256":
            if not _is_sha256(value.get(key)):
                _issue(issues, label, f"provenance.{key} missing, zero or invalid")
        elif not _is_nonempty_text(value.get(key)):
            _issue(issues, label, f"provenance.{key} missing or invalid")
    if value.get("git_head") is not None and not isinstance(value.get("git_head"), str):
        _issue(issues, label, "provenance.git_head invalid")
    if value.get("pcg_source_sha256") != PCG_SOURCE_SHA256:
        _issue(issues, label, "provenance.pcg_source_sha256 mismatch")
    if value.get("pcg_source_expected_sha256") != PCG_SOURCE_SHA256:
        _issue(issues, label, "provenance.pcg_source_expected_sha256 mismatch")
    if value.get("pcg_source_unchanged") is not True:
        _issue(issues, label, "provenance.pcg_source_unchanged is not true")
    harness = value.get("harness_files_sha256")
    if not isinstance(harness, dict) or not harness or not all(
            isinstance(k, str) and _is_sha256(v) for k, v in harness.items()):
        _issue(issues, label, "provenance.harness_files_sha256 missing, zero or invalid")


def _validate_preflight(value, label, issues):
    if not isinstance(value, dict):
        _issue(issues, label, "missing or not an object")
        return False
    ok = True
    if value.get("refused") is True or value.get("preflight_refused") is True:
        _issue(issues, label, "refused")
        ok = False
    if value.get("error") or value.get("failures"):
        _issue(issues, label, "error or failures present")
        ok = False
    if value.get("margin_ok") is not True:
        _issue(issues, label, "margin_ok is not true")
        ok = False
    if value.get("swap_excluded") is not True:
        _issue(issues, label, "swap_excluded is not true")
        ok = False
    for key in ("effective_available_bytes", "required_bytes", "margin_bytes"):
        number = value.get(key)
        if not _finite_number(number) or float(number) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
    return ok


def _preflight_ok(report, key):
    if not isinstance(report, dict):
        return False
    issues = []
    return _validate_preflight(report.get(key), key, issues)


def _validate_validation(value, label, issues):
    if not isinstance(value, dict):
        _issue(issues, label, "missing, null or not an object")
        return False
    ok = True
    if value.get("passed") is not True:
        _issue(issues, label, "passed is not true")
        ok = False
    failures = value.get("failures")
    if not isinstance(failures, list) or failures:
        _issue(issues, label, "failures missing or non-empty")
        ok = False
    checks = value.get("checks")
    if not isinstance(checks, dict) or not checks:
        _issue(issues, label, "checks missing or empty")
        ok = False
    elif any(item is not True for item in checks.values()):
        _issue(issues, label, "at least one check is not true")
        ok = False
    if value.get("error"):
        _issue(issues, label, "error present")
        ok = False
    return ok


def _validate_passes(passes, label, issues):
    if not isinstance(passes, list) or not passes:
        _issue(issues, label, "missing or empty pass trace")
        return None
    summary = {"count": len(passes), "statuses": [], "stagnation": False,
               "more_than_3": len(passes) > PAUSE_MAX_PASSES, "non_improving": False}
    previous_best = None
    previous_total = 0
    for position, entry in enumerate(passes):
        prefix = f"{label}[{position}]"
        if not isinstance(entry, dict):
            _issue(issues, prefix, "not an object")
            summary["statuses"].append(None)
            continue
        status = entry.get("status")
        summary["statuses"].append(status if isinstance(status, str) else None)
        if not _is_int(entry.get("index")) or entry.get("index") != position + 1:
            _issue(issues, prefix, "index is not sequential")
        pass_iterations = entry.get("pass_iterations")
        total_iterations = entry.get("total_iterations")
        if not _is_int(pass_iterations) or pass_iterations < 0:
            _issue(issues, prefix, "pass_iterations invalid")
            pass_iterations = None
        if not _is_int(total_iterations) or total_iterations < 0:
            _issue(issues, prefix, "total_iterations invalid")
            total_iterations = None
        if pass_iterations is not None and total_iterations is not None:
            if total_iterations != previous_total + pass_iterations:
                _issue(issues, prefix, "total_iterations is not cumulative")
            previous_total = total_iterations
        reported = entry.get("reported_relative_residual")
        true_value = entry.get("true_relative_residual")
        best = entry.get("best_true_relative_residual")
        for name, number in (("reported_relative_residual", reported),
                             ("true_relative_residual", true_value),
                             ("best_true_relative_residual", best)):
            if not _finite_number(number) or float(number) < 0.0:
                _issue(issues, prefix, f"{name} missing or invalid")
        if not isinstance(status, str) or status not in (
                "restart", "accept", "not_converged", "stagnated"):
            _issue(issues, prefix, "status missing or unknown")
            continue
        if status == "stagnated":
            summary["stagnation"] = True
        if (position + 1 < len(passes)) and status != "restart":
            _issue(issues, prefix, "non-final pass is not restart")
        if _finite_number(true_value) and _finite_number(best) and float(best) >= 0.0:
            if previous_best is None:
                if not _close(best, true_value):
                    _issue(issues, prefix, "best differs from first true residual")
            else:
                if float(best) >= float(previous_best):
                    summary["stagnation"] = True
                    summary["non_improving"] = True
                expected_best = min(float(previous_best), float(true_value))
                if not _close(best, expected_best):
                    _issue(issues, prefix, "best is inconsistent with true residual")
            previous_best = float(best)
    last = passes[-1]
    if isinstance(last, dict):
        last_status = last.get("status")
        if last_status != "accept":
            _issue(issues, label, f"last pass status is {last_status!r}, not 'accept'")
    else:
        _issue(issues, label, "last pass is not an object")
    return summary


def _validate_parsed(parsed, expected, label, issues):
    if not isinstance(parsed, dict):
        _issue(issues, label, "missing or not an object")
        return
    header = parsed.get("header")
    if not isinstance(header, dict):
        _issue(issues, f"{label}.header", "missing or not an object")
    else:
        if header.get("mode") != "stencil":
            _issue(issues, f"{label}.header", "mode is not stencil")
        _validate_geometry(header, expected, f"{label}.header", issues,
                           HEADER_GEOMETRY_KEYS)
    if not _is_int(parsed.get("iterations")) or parsed.get("iterations") < 0:
        _issue(issues, label, "iterations missing or invalid")
    for key in ("reported_relative_residual", "true_relative_residual"):
        value = parsed.get(key)
        if not _finite_number(value) or float(value) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
    for key in ("external_work_J", "strain_energy_J", "strain_energy_over_exact"):
        if not _finite_number(parsed.get(key)):
            _issue(issues, label, f"{key} missing or invalid")
    reaction = parsed.get("reaction")
    if not isinstance(reaction, dict):
        _issue(issues, label, "reaction missing or not an object")
    else:
        for key in REACTION_KEYS:
            if not _finite_number(reaction.get(key)):
                _issue(issues, f"{label}.reaction", f"{key} missing or invalid")
    balance = parsed.get("balance")
    if not isinstance(balance, dict):
        _issue(issues, label, "balance missing or not an object")
    else:
        for key in BALANCE_KEYS:
            if not _finite_number(balance.get(key)):
                _issue(issues, f"{label}.balance", f"{key} missing or invalid")
    witnesses = parsed.get("witnesses")
    if not isinstance(witnesses, dict):
        _issue(issues, label, "witnesses missing or not an object")
    else:
        for key in WITNESS_KEYS:
            item = witnesses.get(key)
            if not isinstance(item, dict):
                _issue(issues, f"{label}.witnesses", f"{key} missing or not an object")
                continue
            for axis in ("ux_m", "uy_m"):
                if not _finite_number(item.get(axis)):
                    _issue(issues, f"{label}.witnesses.{key}",
                           f"{axis} missing or invalid")


def _validate_sample(sample, expected, label, issues):
    if not isinstance(sample, dict):
        _issue(issues, label, "not an object")
        return
    if sample.get("mode") != "stencil":
        _issue(issues, label, "mode is not stencil")
    _validate_geometry(sample, expected, label, issues, SAMPLE_GEOMETRY_KEYS)
    for key in ("wall_s", "solve_ns", "guarded_monotonic_s"):
        value = sample.get(key)
        if not _finite_number(value) or float(value) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
    for key in ("reported_relative_residual", "true_relative_residual"):
        value = sample.get(key)
        if not _finite_number(value) or float(value) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
    if not _is_int(sample.get("iterations")) or sample.get("iterations") < 0:
        _issue(issues, label, "iterations missing or invalid")
    if not _finite_number(sample.get("peak_rss_MiB")) or float(sample["peak_rss_MiB"]) < 0.0:
        _issue(issues, label, "peak_rss_MiB missing or invalid")
    if not _is_int(sample.get("peak_rss_kib")) or sample.get("peak_rss_kib") < 0:
        _issue(issues, label, "peak_rss_kib missing or invalid")
    elif not _rss_consistent(sample):
        _issue(issues, label, "peak_rss_MiB contradicts rounded peak_rss_kib")
    if not _is_sha256(sample.get("output_sha256")):
        _issue(issues, label, "output_sha256 missing, zero or invalid")
    _validate_passes(sample.get("passes"), f"{label}.passes", issues)
    if "validation" in sample:
        _validate_validation(sample.get("validation"), f"{label}.validation", issues)


def _validate_report(report, expected_ny, role, issues):
    expected = expected_counts(expected_ny)
    if not isinstance(report, dict):
        _issue(issues, role, "not a JSON object")
        return None
    if report.get("schema") != REQUIRED_SCHEMA:
        _issue(issues, role, "schema missing or unexpected")
    kind = report.get("kind")
    if role == "candidate":
        if kind != "trial":
            _issue(issues, role, "candidate kind is not trial")
    elif kind not in ("trial", "compare-with-pcg"):
        _issue(issues, role, "baseline kind invalid")
    case = report.get("case")
    if not isinstance(case, dict):
        _issue(issues, role, "case missing or not an object")
    else:
        if not _is_nonempty_text(case.get("name")):
            _issue(issues, role, "case.name missing or invalid")
        if not _is_nonempty_text(case.get("target")):
            _issue(issues, role, "case.target missing or invalid")
        if not _is_nonempty_text(case.get("accept")):
            _issue(issues, role, "case.accept missing or invalid")
        if not _is_int(case.get("rounds")) or case.get("rounds") < 1:
            _issue(issues, role, "case.rounds missing or invalid")
        _validate_geometry(case, expected, f"{role}.case", issues, CASE_GEOMETRY_KEYS)
    _validate_provenance(report, role, issues)
    view = _view(report)
    for key in ("preflight", "build_preflight"):
        _validate_preflight(report.get(key), f"{role}.{key}", issues)
    samples = view.get("samples")
    if not isinstance(samples, list) or not samples:
        _issue(issues, role, "samples missing or empty")
        samples = []
    else:
        if role == "candidate" and len(samples) != 1:
            _issue(issues, role, "candidate must contain exactly one ny=1024 sample")
        for index, sample in enumerate(samples):
            _validate_sample(sample, expected, f"{role}.samples[{index}]", issues)
    if not isinstance(view.get("passes_last"), list) or not view.get("passes_last"):
        _issue(issues, role, "passes_last missing or empty")
    pass_summary = _validate_passes(view.get("passes_last"),
                                    f"{role}.passes_last", issues)
    if samples and isinstance(samples[-1], dict):
        last_passes = samples[-1].get("passes")
        if isinstance(last_passes, list) and isinstance(view.get("passes_last"), list):
            if last_passes != view.get("passes_last"):
                _issue(issues, role, "passes_last contradicts last sample passes")
    _validate_parsed(view.get("parsed_last"), expected,
                     f"{role}.parsed_last", issues)
    _validate_validation(view.get("validation_last"),
                         f"{role}.validation_last", issues)
    if view.get("passed") is not True:
        _issue(issues, role, "passed is not true")
    failures = view.get("failures")
    if not isinstance(failures, list) or failures:
        _issue(issues, role, "failures missing or non-empty")
    for key in ("error", "refused", "preflight_refused"):
        if view.get(key):
            _issue(issues, role, f"{key} present")
    if view.get("determinism_stdout_sha_equal") is not True:
        _issue(issues, role, "determinism_stdout_sha_equal is not true")
    if samples:
        hashes = [sample.get("output_sha256") for sample in samples
                  if isinstance(sample, dict)]
        if not hashes or not all(_is_nonempty_text(item) for item in hashes) \
                or len(set(hashes)) != 1:
            _issue(issues, role, "sample output_sha256 values missing or non-deterministic")
    hard_guard = view.get("hard_guard")
    if not isinstance(hard_guard, dict):
        _issue(issues, role, "hard_guard missing or not an object")
    else:
        if not _finite_number(hard_guard.get("timeout_s")) \
                or float(hard_guard["timeout_s"]) <= 0.0:
            _issue(issues, role, "hard_guard.timeout_s missing or invalid")
        if not _is_int(hard_guard.get("address_space_limit_bytes")) \
                or hard_guard["address_space_limit_bytes"] <= 0:
            _issue(issues, role, "hard_guard.address_space_limit_bytes invalid")
    # Cross-field consistency: parsed_last must agree with the last sample and
    # the last pass; no sample value may mask an invalid parsed value.
    if isinstance(view.get("parsed_last"), dict) and samples \
            and isinstance(samples[-1], dict):
        parsed = view["parsed_last"]
        sample = samples[-1]
        if _is_int(parsed.get("iterations")) and _is_int(sample.get("iterations")):
            if parsed["iterations"] != sample["iterations"]:
                _issue(issues, role, "parsed_last iterations contradict last sample")
        for key in ("true_relative_residual", "reported_relative_residual"):
            if _finite_number(parsed.get(key)) and _finite_number(sample.get(key)):
                if not _close(parsed[key], sample[key]):
                    _issue(issues, role, f"parsed_last {key} contradicts last sample")
        if isinstance(view.get("passes_last"), list) and view["passes_last"] \
                and isinstance(view["passes_last"][-1], dict):
            last_pass = view["passes_last"][-1]
            if _is_int(parsed.get("iterations")) \
                    and _is_int(last_pass.get("total_iterations")):
                if parsed["iterations"] != last_pass["total_iterations"]:
                    _issue(issues, role, "parsed_last iterations contradict last pass")
            for key in ("true_relative_residual", "reported_relative_residual"):
                if _finite_number(parsed.get(key)) and _finite_number(last_pass.get(key)):
                    if not _close(parsed[key], last_pass[key]):
                        _issue(issues, role, f"parsed_last {key} contradicts last pass")
    return pass_summary


def _controls_failed(report):
    report = _view(report)
    if report.get("passed") is not True:
        return True
    failures = report.get("failures")
    if not isinstance(failures, list) or failures:
        return True
    if report.get("error") or report.get("refused") or report.get("preflight_refused"):
        return True
    if not _validate_validation(report.get("validation_last"), "validation", []):
        return True
    if report.get("determinism_stdout_sha_equal") is not True:
        return True
    samples = _last_sample(report)
    if not samples:
        return True
    for sample in samples:
        if sample.get("returncode") not in (None, 0):
            return True
        validation = sample.get("validation")
        if validation is not None:
            if not _validate_validation(validation, "sample validation", []):
                return True
    return False


def _criterion_values(report):
    report = _view(report)
    parsed = report.get("parsed_last")
    if not isinstance(parsed, dict):
        return None
    samples = _last_sample(report)
    sample = samples[-1] if samples else {}

    true_value = parsed.get("true_relative_residual")
    reported_value = parsed.get("reported_relative_residual")
    iterations = parsed.get("iterations")
    observe = {
        "true_relative_residual": (
            true_value
            if _finite_number(true_value) and float(true_value) >= 0.0
            else None
        ),
        "recursive_relative_residual": (
            reported_value
            if _finite_number(reported_value) and float(reported_value) >= 0.0
            else None
        ),
        "iterations": iterations if _is_int(iterations) else None,
        "time_s": None,
        "guarded_monotonic_s": None,
        "peak_rss_kib": None,
        "reaction": parsed.get("reaction"),
    }
    times = []
    guarded_times = []
    rss_values = []
    wall_present = False
    for item in samples or [sample]:
        if not isinstance(item, dict):
            continue
        if _finite_number(item.get("wall_s")):
            wall_present = True
            times.append(float(item["wall_s"]))
        if _finite_number(item.get("solve_ns")):
            times.append(float(item["solve_ns"]) / 1e9)
        if _finite_number(item.get("guarded_monotonic_s")):
            guarded = float(item["guarded_monotonic_s"])
            guarded_times.append(guarded)
            times.append(guarded)
        if _is_int(item.get("peak_rss_kib")) and item["peak_rss_kib"] >= 0:
            rss_values.append(int(item["peak_rss_kib"]))
    if times and wall_present:
        observe["time_s"] = max(times)
    if guarded_times:
        observe["guarded_monotonic_s"] = max(guarded_times)
    if rss_values:
        observe["peak_rss_kib"] = max(rss_values)
    return observe

def evaluate_gate(candidate, baseline):
    """Evaluate PAUSE criteria.  Never sets any 10M authorization flag."""
    triggers = []
    details = {}

    candidate_view = _view(candidate)
    baseline_view = _view(baseline)
    candidate_ny = (candidate.get("case") or {}).get("ny") \
        if isinstance(candidate, dict) and isinstance(candidate.get("case"), dict) else None
    baseline_ny = (baseline.get("case") or {}).get("ny") \
        if isinstance(baseline, dict) and isinstance(baseline.get("case"), dict) else None
    identity_ok = (
        _is_int(candidate_ny) and candidate_ny == CANDIDATE_NY
        and _is_int(baseline_ny) and baseline_ny == BASELINE_NY
        and isinstance(candidate, dict) and candidate.get("kind") == "trial"
        and isinstance(baseline, dict)
        and baseline.get("kind") in ("trial", "compare-with-pcg")
    )
    details["report_identity"] = {
        "candidate_ny": candidate_ny if _is_int(candidate_ny) else None,
        "baseline_ny": baseline_ny if _is_int(baseline_ny) else None,
        "expected_candidate_ny": CANDIDATE_NY,
        "expected_baseline_ny": BASELINE_NY,
        "ok": identity_ok,
    }
    if not identity_ok:
        triggers.append("check_failed")

    candidate_issues = []
    baseline_issues = []
    candidate_passes = _validate_report(candidate, CANDIDATE_NY, "candidate",
                                        candidate_issues)
    baseline_passes = _validate_report(baseline, BASELINE_NY, "baseline",
                                       baseline_issues)
    details["candidate_schema"] = {
        "ok": not candidate_issues,
        "issue_count": len(candidate_issues),
        "issues": candidate_issues[:25],
    }
    details["baseline_schema"] = {
        "ok": not baseline_issues,
        "issue_count": len(baseline_issues),
        "issues": baseline_issues[:25],
    }
    if candidate_issues or baseline_issues:
        triggers.append("check_failed")
    if baseline_passes and baseline_passes.get("stagnation"):
        triggers.append("stagnation")
    details["baseline_passes"] = {
        "count": baseline_passes.get("count") if baseline_passes else None,
        "stagnation": bool(baseline_passes and baseline_passes.get("stagnation")),
        "non_improving": bool(
            baseline_passes and baseline_passes.get("non_improving")
        ),
    }

    observed = _criterion_values(candidate)
    baseline_observed = _criterion_values(baseline)

    controls_failed = _controls_failed(candidate)
    baseline_controls_failed = _controls_failed(baseline)
    details["controls_failed"] = controls_failed
    details["baseline_controls_failed"] = baseline_controls_failed
    if controls_failed or baseline_controls_failed:
        triggers.append("check_failed")

    preflight_ok = _preflight_ok(candidate, "preflight")
    build_preflight_ok = _preflight_ok(candidate, "build_preflight")
    baseline_preflight_ok = _preflight_ok(baseline, "preflight")
    baseline_build_preflight_ok = _preflight_ok(baseline, "build_preflight")
    details["preflight_refused"] = not (
        preflight_ok and build_preflight_ok
        and baseline_preflight_ok and baseline_build_preflight_ok
    )
    details["preflight_present_ok"] = preflight_ok
    details["build_preflight_present_ok"] = build_preflight_ok
    details["baseline_preflight_present_ok"] = baseline_preflight_ok
    details["baseline_build_preflight_present_ok"] = baseline_build_preflight_ok
    if details["preflight_refused"]:
        triggers.append("preflight_refused")

    if observed is None or observed["true_relative_residual"] is None \
            or observed["recursive_relative_residual"] is None:
        triggers.append("check_failed")
        details["residual"] = {
            "triggered": True,
            "reason": "missing, negative or non-finite residual",
        }
        true_value = None
        recursive_value = None
        excess = None
    else:
        true_value = observed["true_relative_residual"]
        recursive_value = observed["recursive_relative_residual"]
        if true_value <= recursive_value:
            excess = 0.0
        else:
            scale = max(true_value, recursive_value)
            if scale == 0.0:
                excess = 0.0
            else:
                true_ratio = true_value / scale
                recursive_ratio = recursive_value / scale
                excess = scale * math.sqrt(max(
                    0.0,
                    true_ratio * true_ratio - recursive_ratio * recursive_ratio,
                ))
        true_triggered = true_value > PAUSE_TRUE_RESIDUAL
        excess_triggered = excess > PAUSE_EXCESS_RESIDUAL
        details["residual"] = {
            "true_relative_residual": true_value,
            "recursive_relative_residual": recursive_value,
            "excess_over_recursive": excess,
            "pause_true_residual": PAUSE_TRUE_RESIDUAL,
            "pause_excess_residual": PAUSE_EXCESS_RESIDUAL,
            "true_above_limit": true_triggered,
            "excess_above_limit": excess_triggered,
        }
        if true_triggered:
            triggers.append("true_residual_above_8e-11")
        if excess_triggered:
            triggers.append("true_recursive_excess_above_5e-11")

    passes = _report_passes(candidate)
    if passes is None:
        triggers.append("check_failed")
        details["passes"] = {"triggered": True, "reason": "missing or empty pass trace"}
    else:
        summary = candidate_passes or {
            "count": len(passes),
            "statuses": [entry.get("status") for entry in passes],
            "stagnation": any(
                entry.get("status") == "stagnated"
                or (isinstance(entry.get("status"), str)
                    and "stagnat" in entry.get("status"))
                for entry in passes
            ),
            "more_than_3": len(passes) > PAUSE_MAX_PASSES,
        }
        details["passes"] = {
            "count": summary["count"],
            "statuses": summary["statuses"],
            "max_allowed": PAUSE_MAX_PASSES,
            "more_than_3_passes": summary["more_than_3"],
            "stagnation": summary["stagnation"],
            "non_improving": summary.get("non_improving", False),
        }
        if summary["more_than_3"]:
            triggers.append("more_than_3_passes")
        if summary["stagnation"]:
            triggers.append("stagnation")

    iterations = observed["iterations"] if observed else None
    iter_triggered = iterations is None or iterations > PAUSE_MAX_ITERATIONS
    details["iterations"] = {
        "value": iterations,
        "pause_above": PAUSE_MAX_ITERATIONS,
        "triggered": iter_triggered,
    }
    if iterations is None:
        triggers.append("check_failed")
    elif iter_triggered:
        triggers.append("iterations_above_30000")

    time_s = observed["time_s"] if observed else None
    time_triggered = time_s is None or time_s > PAUSE_MAX_TIME_S
    details["time"] = {
        "max_wall_solve_or_guarded_s": time_s,
        "guarded_monotonic_s": observed["guarded_monotonic_s"] if observed else None,
        "pause_above_s": PAUSE_MAX_TIME_S,
        "triggered": time_triggered,
    }
    if time_s is None:
        triggers.append("check_failed")
    elif time_triggered:
        triggers.append("time_above_3200_s")

    rss_kib = observed["peak_rss_kib"] if observed else None
    rss_triggered = rss_kib is None or rss_kib > PAUSE_MAX_RSS_KIB
    details["rss"] = {
        "peak_rss_kib": rss_kib,
        "peak_rss_MiB": round(rss_kib / 1024.0, 1) if rss_kib is not None else None,
        "pause_above_kib": PAUSE_MAX_RSS_KIB,
        "pause_above_MiB": PAUSE_MAX_RSS_MIB,
        "triggered": rss_triggered,
    }
    if rss_kib is None:
        triggers.append("check_failed")
    elif rss_triggered:
        triggers.append("rss_above_250_MiB")

    reaction_result = {}
    reaction_triggered = False
    cand_reaction = observed["reaction"] if observed else None
    base_reaction = baseline_observed["reaction"] if baseline_observed else None
    if not isinstance(cand_reaction, dict) or not isinstance(base_reaction, dict):
        reaction_triggered = True
        triggers.append("check_failed")
        reaction_result["reason"] = "missing reaction values"
    else:
        for key in REACTION_KEYS:
            cand = cand_reaction.get(key)
            base = base_reaction.get(key)
            if not _finite_number(cand) or not _finite_number(base) or float(base) == 0.0:
                reaction_triggered = True
                reaction_result[key] = {
                    "triggered": True,
                    "reason": "missing, non-finite, enormous or zero baseline",
                }
                continue
            cand_norm = float(cand) / (CANDIDATE_NY * CANDIDATE_NY)
            base_norm = float(base) / (BASELINE_NY * BASELINE_NY)
            if base_norm == 0.0 or not math.isfinite(cand_norm) \
                    or not math.isfinite(base_norm):
                reaction_triggered = True
                reaction_result[key] = {
                    "triggered": True,
                    "reason": "non-finite or underflowed normalized reaction",
                }
                continue
            ratio = cand_norm / base_norm
            if not math.isfinite(ratio):
                reaction_triggered = True
                reaction_result[key] = {
                    "triggered": True,
                    "reason": "non-finite reaction ratio",
                }
                continue
            outside = ratio < (1.0 - PAUSE_REACTION_BAND) or ratio > (1.0 + PAUSE_REACTION_BAND)
            if outside:
                reaction_triggered = True
            reaction_result[key] = {
                "candidate_normalized": cand_norm,
                "baseline_normalized": base_norm,
                "ratio_vs_ny768": ratio,
                "allowed_low": 1.0 - PAUSE_REACTION_BAND,
                "allowed_high": 1.0 + PAUSE_REACTION_BAND,
                "triggered": outside,
            }
    details["reactions"] = {
        "candidate_over_ny_squared": True,
        "baseline_over_ny_squared": True,
        "band": PAUSE_REACTION_BAND,
        "triggered": reaction_triggered,
        "keys": reaction_result,
    }
    if reaction_triggered:
        triggers.append("normalized_reaction_outside_20pct_vs_ny768")

    # Deduplicate while preserving a deterministic order.
    ordered = []
    for name in PAUSE_LABELS:
        if name in triggers:
            ordered.append(name)
    pause_required = bool(ordered)
    return {
        "schema": "catory-phase5-scale-pause-v1",
        "kind": "pause-gate-before-10M",
        "candidate_ny": CANDIDATE_NY,
        "baseline_ny": BASELINE_NY,
        "pause_thresholds": {
            "true_relative_residual_gt": PAUSE_TRUE_RESIDUAL,
            "true_recursive_excess_gt": PAUSE_EXCESS_RESIDUAL,
            "passes_gt": PAUSE_MAX_PASSES,
            "stagnation": True,
            "iterations_gt": PAUSE_MAX_ITERATIONS,
            "time_s_gt": PAUSE_MAX_TIME_S,
            "peak_rss_MiB_gt": PAUSE_MAX_RSS_MIB,
            "peak_rss_kib_gt": PAUSE_MAX_RSS_KIB,
            "normalized_reaction_band_vs_ny768": PAUSE_REACTION_BAND,
            "preflight_refused": True,
            "any_check_failed": True,
        },
        "criteria": details,
        "pause_required": pause_required,
        "triggers": ordered,
        "trigger_labels": [PAUSE_LABELS[name] for name in ordered],
        "decision": "PAUSE" if pause_required else "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY",
        "authorizes_10m": False,
        "automatic_10m_authorization": False,
        "note": (
            "Aucune autorisation automatique de l'essai 10M. Même sans critère "
            "de PAUSE déclenché, la décision reste une revue humaine explicite."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        candidate, candidate_sha, candidate_bytes = _read_report(args.candidate)
        baseline, baseline_sha, baseline_bytes = _read_report(args.baseline)
    except GateInputError as error:
        message = str(error).encode("ascii", "backslashreplace").decode("ascii")
        print(f"pause_gate: {message}", file=sys.stderr)
        return 2
    result = evaluate_gate(candidate, baseline)
    script_path = Path(__file__).resolve()
    result["inputs"] = {
        "candidate": str(args.candidate),
        "baseline": str(args.baseline),
        "candidate_sha256": candidate_sha,
        "baseline_sha256": baseline_sha,
        "candidate_bytes": candidate_bytes,
        "baseline_bytes": baseline_bytes,
        "pause_gate_sha256": _sha256_file(script_path),
    }
    text = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    if args.out is not None:
        if args.out.exists():
            parser.error(f"refusing to overwrite existing report {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 1 if result["pause_required"] else 0


if __name__ == "__main__":
    sys.exit(main())
