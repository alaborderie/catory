#!/usr/bin/env python3
"""Pure diagnostic for a future six-vector prototype at ny=1024.

This module evaluates one already-produced prototype block (the value returned
by ``bench_precision.prototype_report_block(run)``) against the archived
five-vector scale witness report
``perf/phase5/scale/results/ny1024-trial-traced.json``.  The witness is never
replayed: its archived JSON is the only reference.  No solver, compiler,
subprocess, network, or file write is performed by the evaluator.

The evaluator is fail-closed: missing, malformed, contradictory, or non-finite
fields are reported as failures without raising, and the emitted JSON never
contains NaN or Infinity.  Every result carries ``authorizes_10m = false``;
the diagnostic is a bounded preparation only and never authorizes the 10M
trial.  The historical scale PAUSE criteria live in ``scale/pause_gate.py``
and are deliberately left untouched.

Explicit Python API:

    from diagnostic_1024 import evaluate_diagnostic
    result = evaluate_diagnostic(witness_report_dict, prototype_block)

Command line (read-only, JSON on stdout):

    python3 -I perf/phase5/precision/diagnostic_1024.py \
      --witness perf/phase5/scale/results/ny1024-trial-traced.json \
      --prototype-block prototype-block.json

The archived witness SHA-256 is mandatory and hard-coded.  The optional
``--require-sha256`` flag is only an assertion: it must equal the archived
SHA-256 and can never replace it.  The witness bytes are read once, verified
against the archived SHA-256, and only then decoded as JSON.  The pure API
also pins the exact archived witness content through a frozen canonical JSON
SHA-256.  ``--prototype-block -`` reads the prototype block JSON from stdin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

NY = 1024
NX = 2048
NODES = 2_100_225
ELEMENTS = 4_194_304
DOFS = 4_200_450
FREE_DOFS = 4_200_447
EXPECTED_COUNTS = {
    "ny": NY,
    "nx": NX,
    "nodes": NODES,
    "elements": ELEMENTS,
    "dofs": DOFS,
    "free_dofs": FREE_DOFS,
}

TRACTION = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4.0
LENGTH = bending.LENGTH
# Same operation and unit as the harness: abs(total_mz_Nm) / bending.MOMENT.
MOMENT_SCALE = bending.MOMENT
PCG_ACCEPT = 1e-10
MAX_TRUE_RESIDUAL = 1e-10
PAUSE_TRUE_RESIDUAL = 8e-11
PAUSE_MAX_RSS_KIB = 256_000
PAUSE_MAX_TIME_S = 3200.0
ANALYTIC_TOLERANCE = 5e-3
MAX_NORMALIZED_RESIDUAL = 1e-8
EXPECTED_PASS_ITERATIONS = 26_187

# Historical witness identity and shape used by the diagnostic protocol.
HISTORICAL_WITNESS_SHA256 = (
    "a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10"
)
# Frozen SHA-256 of the canonical JSON of the archived witness object:
# json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
#            allow_nan=False).encode("utf-8").
WITNESS_CANONICAL_SHA256 = (
    "f0e3b3d3bd0a5bb466da2af706ca5661cac3c77d2cd33cf2dde63c7f25057cc1"
)
PCG_SOURCE_SHA256 = (
    "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"
)
WITNESS_VECTOR_COUNT = 5
PROTOTYPE_VECTOR_COUNT = 6
HARD_ADDRESS_MIN_BYTES = 256 * 1024 * 1024
# Preflight formulas mirrored from precision_preflight.py (six-vector p5prec)
# and scale/scale_preflight.py (archived five-vector witness report):
#   estimate = BASE_BYTES + VECTOR_COUNT * 8 * dofs
#   required = ceil(estimate * SAFETY_FACTOR) + RESERVE_BYTES
# Build preflight uses BUILD_ESTIMATE_BYTES as estimate with the same factor
# and reserve.  These exact values are checked on the future prototype block
# and on the archived witness report.
BASE_BYTES = 32 * 1024 * 1024
SAFETY_FACTOR = 2
RESERVE_BYTES = 1024 * 1024 * 1024
BUILD_ESTIMATE_BYTES = 64 * 1024 * 1024
ALLOCATED_VECTOR_BYTES = PROTOTYPE_VECTOR_COUNT * 8 * DOFS
WITNESS_ALLOCATED_VECTOR_BYTES = WITNESS_VECTOR_COUNT * 8 * DOFS
EXPECTED_ESTIMATE_BYTES = BASE_BYTES + ALLOCATED_VECTOR_BYTES
EXPECTED_REQUIRED_BYTES = (
    int(math.ceil(EXPECTED_ESTIMATE_BYTES * SAFETY_FACTOR)) + RESERVE_BYTES
)
WITNESS_EXPECTED_ESTIMATE_BYTES = BASE_BYTES + WITNESS_ALLOCATED_VECTOR_BYTES
WITNESS_EXPECTED_REQUIRED_BYTES = (
    int(math.ceil(WITNESS_EXPECTED_ESTIMATE_BYTES * SAFETY_FACTOR))
    + RESERVE_BYTES
)
BUILD_EXPECTED_REQUIRED_BYTES = (
    int(math.ceil(BUILD_ESTIMATE_BYTES * SAFETY_FACTOR)) + RESERVE_BYTES
)
# Planned hard guard for the future ny=1024 prototype integration (unchanged
# harness now; these exact values are checked on the future report).
EXPECTED_RLIMIT_AS_BYTES = max(
    HARD_ADDRESS_MIN_BYTES,
    4 * ALLOCATED_VECTOR_BYTES + HARD_ADDRESS_MIN_BYTES,
)
EXPECTED_WITNESS_RLIMIT_AS_BYTES = max(
    HARD_ADDRESS_MIN_BYTES,
    4 * WITNESS_ALLOCATED_VECTOR_BYTES + HARD_ADDRESS_MIN_BYTES,
)
EXPECTED_TIMEOUT_S = 9918.674

REACTION_KEYS = ("rx_middle_N", "ry_middle_N", "rx_top_N")
BALANCE_KEYS = ("total_fx_N", "total_fy_N", "total_mz_Nm")
WITNESS_KEYS = ("left_mid", "right_mid", "left_bottom", "right_top", "center")

WITNESS_REQUIRED_CHECKS = frozenset({
    "iterations_positive",
    "reported_residual_within_accept",
    "true_residual_within_accept",
    "support_reaction_middle_x",
    "support_reaction_middle_y",
    "support_reaction_top_x",
    "balance_fx",
    "balance_fy",
    "balance_mz",
    "work_positive",
    "energy_positive",
    "work_equals_twice_energy",
    "energy_not_above_exact",
    "energy_ratio_matches_values",
    "energy_ratio_reasonable",
    "fixed_witness_middle_exact_zero",
    "witness_matches_analytic",
})
PROTOTYPE_REQUIRED_CHECKS = frozenset({
    "iterations_positive",
    "reported_residual_within_accept",
    "paired_residual_within_accept",
    "rounded_residual_within_accept",
    "residual_difference_finite_nonnegative",
    "support_reaction_middle_x",
    "support_reaction_middle_y",
    "support_reaction_top_x",
    "balance_fx",
    "balance_fy",
    "balance_mz",
    "work_positive",
    "energy_positive",
    "work_equals_twice_energy",
    "energy_not_above_exact",
    "energy_ratio_matches_values",
    "energy_ratio_reasonable",
    "fixed_witness_middle_exact_zero",
    "witness_analytic_within_tolerance",
})

PAUSE_LABELS = {
    "true_residual_above_8e-11": "vrai résidu (apparié ou arrondi) > 8e-11",
    "not_single_accept_pass_at_26187_iterations":
        "pas exactement une passe accept à 26 187 itérations",
    "recursive_residual_not_witness_pass1":
        "résidu récursif différent du témoin passe 1",
    "rss_above_256000_kib": "RSS pic > 256 000 Kio",
    "time_above_3200_s": "temps > 3 200 s",
}

REPORT_READ_LIMIT_BYTES = 4 * 1024 * 1024
MAX_SAFE_INT = (1 << 63) - 1


class DiagnosticInputError(ValueError):
    """A report file cannot be read as a bounded JSON object."""


def _is_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -MAX_SAFE_INT <= value <= MAX_SAFE_INT
    )


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(number)


def _finite_or_none(value):
    if not _finite_number(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _is_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    if any(character not in "0123456789abcdefABCDEF" for character in value):
        return False
    return any(character != "0" for character in value)


def _is_nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def canonical_json_sha256(value):
    """SHA-256 of canonical JSON, or None if value is not canonicalisable."""
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iclose(left, right, rel_tol=1e-9, abs_tol=1e-18):
    return (
        _finite_number(left)
        and _finite_number(right)
        and math.isclose(float(left), float(right),
                         rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _exact_number(left, right):
    return (
        _finite_number(left)
        and _finite_number(right)
        and float(left) == float(right)
    )


def _issue(issues, label, message):
    issues.append(f"{label}: {message}")


def _rss_consistent(sample):
    kib = sample.get("peak_rss_kib")
    mib = sample.get("peak_rss_MiB")
    if not _is_int(kib) or kib < 0 or not _finite_number(mib) or float(mib) < 0.0:
        return False
    return abs(float(mib) - round(kib / 1024.0, 1)) <= 1e-9


def _expected_node(name):
    stride = NX + 1
    return {
        "left_mid": (NY // 2) * stride,
        "right_mid": (NY // 2) * stride + NX,
        "left_bottom": 0,
        "right_top": NY * stride + NX,
        "center": (NY // 2) * stride + NX // 2,
    }[name]


def _expected_coords(name):
    row, col = {
        "left_mid": (NY // 2, 0),
        "right_mid": (NY // 2, NX),
        "left_bottom": (0, 0),
        "right_top": (NY, NX),
        "center": (NY // 2, NX // 2),
    }[name]
    x = LENGTH * col / NX
    y = bending.HEIGHT * (row / NY - 0.5)
    return x, y


def expected_counts_row():
    return dict(EXPECTED_COUNTS)


def _validate_geometry(obj, label, issues, keys):
    if not isinstance(obj, dict):
        _issue(issues, label, "not an object")
        return False
    ok = True
    for actual_key, expected_key in keys:
        value = obj.get(actual_key)
        if not _is_int(value) or value != EXPECTED_COUNTS[expected_key]:
            _issue(issues, label, f"{actual_key} invalid for ny=1024")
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
HEADER_GEOMETRY_KEYS = (
    ("ny", "ny"),
    ("nodes", "nodes"),
    ("elements", "elements"),
    ("dofs", "dofs"),
    ("free", "free_dofs"),
)
SAMPLE_GEOMETRY_KEYS = (
    ("ny", "ny"),
    ("nodes", "nodes"),
    ("elements", "elements"),
    ("dofs", "dofs"),
    ("free", "free_dofs"),
)


def _validate_validation(value, label, issues, required_checks):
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
    else:
        for name in sorted(required_checks):
            if checks.get(name) is not True:
                _issue(issues, label, f"required check {name!r} missing or not true")
                ok = False
        for name, item in checks.items():
            if item is not True:
                _issue(issues, label, f"check {name!r} is not strictly true")
                ok = False
    for key in ("error", "refused", "preflight_refused"):
        if value.get(key):
            _issue(issues, label, f"{key} present")
            ok = False
    return ok


def _validate_preflight(value, label, issues, *, expected_required_bytes,
                        expected_estimate_bytes, expected_allocated_bytes=None):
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
    effective = value.get("effective_available_bytes")
    required = value.get("required_bytes")
    margin = value.get("margin_bytes")
    numbers_ok = True
    for key, number in (("effective_available_bytes", effective),
                        ("required_bytes", required),
                        ("margin_bytes", margin)):
        if not _is_int(number) or number < 0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
            numbers_ok = False
    if numbers_ok:
        if required <= 0:
            _issue(issues, label, "required_bytes must be positive")
            ok = False
        if required != expected_required_bytes:
            _issue(issues, label,
                   f"required_bytes must be {expected_required_bytes}")
            ok = False
        computed_margin = effective - required
        if computed_margin < 0:
            _issue(issues, label,
                   "effective_available_bytes is below required_bytes")
            ok = False
        if margin != computed_margin:
            _issue(issues, label,
                   "margin_bytes inconsistent with effective - required")
            ok = False
    estimate = value.get("estimated_peak_bytes")
    if not _is_int(estimate) or estimate != expected_estimate_bytes:
        _issue(issues, label,
               f"estimated_peak_bytes must be {expected_estimate_bytes}")
        ok = False
    if not _is_int(value.get("safety_factor")) \
            or value.get("safety_factor") != SAFETY_FACTOR:
        _issue(issues, label, f"safety_factor must be {SAFETY_FACTOR}")
        ok = False
    if not _is_int(value.get("reserve_bytes")) \
            or value.get("reserve_bytes") != RESERVE_BYTES:
        _issue(issues, label, f"reserve_bytes must be {RESERVE_BYTES}")
        ok = False
    if expected_allocated_bytes is not None:
        allocated = value.get("allocated_vector_bytes")
        if not _is_int(allocated) or allocated != expected_allocated_bytes:
            _issue(issues, label,
                   f"allocated_vector_bytes must be {expected_allocated_bytes}")
            ok = False
    return ok


def _validate_hard_guard(value, label, issues, *,
                         address_limit_bytes, timeout_s,
                         required_vector_count=None,
                         expected_allocated_bytes=None,
                         expected_required_bytes=None,
                         expected_estimate_bytes=None):
    if not isinstance(value, dict):
        _issue(issues, label, "missing or not an object")
        return False
    ok = True
    address = value.get("address_space_limit_bytes")
    if not _is_int(address) or address != address_limit_bytes:
        _issue(issues, label,
               f"address_space_limit_bytes must be {address_limit_bytes}")
        ok = False
    timeout = value.get("timeout_s")
    if not _finite_number(timeout) or float(timeout) != timeout_s:
        _issue(issues, label, f"timeout_s must be {timeout_s}")
        ok = False
    if required_vector_count is not None:
        vectors = value.get("vector_count")
        if not _is_int(vectors) or vectors != required_vector_count:
            _issue(issues, label,
                   f"vector_count must be {required_vector_count}")
            ok = False
    if expected_allocated_bytes is not None:
        allocated = value.get("allocated_vector_bytes")
        if not _is_int(allocated) or allocated != expected_allocated_bytes:
            _issue(issues, label,
                   f"allocated_vector_bytes must be {expected_allocated_bytes}")
            ok = False
    if expected_required_bytes is not None:
        required = value.get("required_bytes")
        if not _is_int(required) or required != expected_required_bytes:
            _issue(issues, label,
                   f"required_bytes must be {expected_required_bytes}")
            ok = False
    if expected_estimate_bytes is not None:
        estimate = value.get("estimated_peak_bytes")
        if not _is_int(estimate) or estimate != expected_estimate_bytes:
            _issue(issues, label,
                   f"estimated_peak_bytes must be {expected_estimate_bytes}")
            ok = False
    return ok


def _validate_witnesses(parsed, label, issues):
    witnesses = parsed.get("witnesses") if isinstance(parsed, dict) else None
    if not isinstance(witnesses, dict):
        _issue(issues, label, "witnesses missing or not an object")
        return False
    ok = True
    if set(witnesses) != set(WITNESS_KEYS):
        _issue(issues, label, "witness point names missing or unexpected")
        ok = False
    for name in WITNESS_KEYS:
        item = witnesses.get(name)
        if not isinstance(item, dict):
            _issue(issues, f"{label}.{name}", "missing or not an object")
            ok = False
            continue
        node = item.get("node")
        if not _is_int(node) or node != _expected_node(name):
            _issue(issues, f"{label}.{name}", "node invalid for ny=1024")
            ok = False
        ex, ey = _expected_coords(name)
        for axis, expected in (("x_m", ex), ("y_m", ey)):
            value = item.get(axis)
            if not _finite_number(value) or abs(float(value) - expected) > 1e-12:
                _issue(issues, f"{label}.{name}", f"{axis} disagrees with mesh")
                ok = False
        for axis in ("ux_m", "uy_m"):
            value = item.get(axis)
            if not _finite_number(value):
                _issue(issues, f"{label}.{name}", f"{axis} missing or non-finite")
                ok = False
    return ok


def _validate_parsed_common(parsed, label, issues, *, mode, truth_keys,
                            require_residual_difference=True):
    if not isinstance(parsed, dict):
        _issue(issues, label, "missing or not an object")
        return False
    ok = True
    header = parsed.get("header")
    if not isinstance(header, dict):
        _issue(issues, f"{label}.header", "missing or not an object")
        ok = False
    else:
        if header.get("mode") != mode:
            _issue(issues, f"{label}.header", f"mode is not {mode}")
            ok = False
        if not _validate_geometry(header, f"{label}.header", issues,
                                  HEADER_GEOMETRY_KEYS):
            ok = False
    iterations = parsed.get("iterations")
    if not _is_int(iterations) or iterations < 1:
        _issue(issues, label, "iterations missing or invalid")
        ok = False
    keys_to_check = ["reported_relative_residual", *truth_keys]
    if require_residual_difference:
        keys_to_check.append("residual_difference_relative")
    for key in keys_to_check:
        value = parsed.get(key)
        if not _finite_number(value) or float(value) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
    for key in ("external_work_J", "strain_energy_J", "strain_energy_over_exact"):
        value = parsed.get(key)
        if not _finite_number(value) or float(value) <= 0.0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
    reaction = parsed.get("reaction")
    if not isinstance(reaction, dict):
        _issue(issues, label, "reaction missing or not an object")
        ok = False
    else:
        for key in REACTION_KEYS:
            if not _finite_number(reaction.get(key)):
                _issue(issues, f"{label}.reaction", f"{key} missing or invalid")
                ok = False
    balance = parsed.get("balance")
    if not isinstance(balance, dict):
        _issue(issues, label, "balance missing or not an object")
        ok = False
    else:
        for key in BALANCE_KEYS:
            if not _finite_number(balance.get(key)):
                _issue(issues, f"{label}.balance", f"{key} missing or invalid")
                ok = False
    if not _validate_witnesses(parsed, f"{label}.witnesses", issues):
        ok = False
    return ok


def _validate_timing_sample(sample, label, issues):
    ok = True
    for key in ("wall_s", "guarded_monotonic_s"):
        value = sample.get(key)
        if not _finite_number(value) or float(value) < 0.0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
    for key in ("setup_ns", "assembly_ns", "solve_ns", "residual_ns",
                "write_ns", "total_ns"):
        value = sample.get(key)
        if not _is_int(value) or value < 0:
            _issue(issues, label, f"{key} missing or invalid")
            ok = False
    if all(_is_int(sample.get(key)) and sample.get(key) >= 0 for key in
           ("setup_ns", "assembly_ns", "solve_ns", "residual_ns",
            "write_ns", "total_ns")):
        phases = sum(sample[key] for key in
                     ("setup_ns", "assembly_ns", "solve_ns",
                      "residual_ns", "write_ns"))
        if phases > sample["total_ns"]:
            _issue(issues, label, "phase times exceed total_ns")
            ok = False
    if not _is_int(sample.get("peak_rss_kib")) or sample["peak_rss_kib"] < 0:
        _issue(issues, label, "peak_rss_kib missing or invalid")
        ok = False
    if not _finite_number(sample.get("peak_rss_MiB")) \
            or float(sample["peak_rss_MiB"]) < 0.0:
        _issue(issues, label, "peak_rss_MiB missing or invalid")
        ok = False
    if not _rss_consistent(sample):
        _issue(issues, label, "peak_rss_MiB contradicts rounded peak_rss_kib")
        ok = False
    if not _is_sha256(sample.get("output_sha256")):
        _issue(issues, label, "output_sha256 missing, zero or invalid")
        ok = False
    return ok


def _validate_prototype_passes(passes, label, issues):
    if not isinstance(passes, list) or not passes:
        _issue(issues, label, "missing or empty pass trace")
        return False
    ok = True
    previous_total = 0
    previous_best = None
    for position, entry in enumerate(passes):
        prefix = f"{label}[{position}]"
        if not isinstance(entry, dict):
            _issue(issues, prefix, "not an object")
            ok = False
            continue
        if not _is_int(entry.get("index")) or entry.get("index") != position + 1:
            _issue(issues, prefix, "index is not sequential")
            ok = False
        pass_iterations = entry.get("pass_iterations")
        total_iterations = entry.get("total_iterations")
        if not _is_int(pass_iterations) or pass_iterations < 1:
            _issue(issues, prefix, "pass_iterations invalid")
            ok = False
        if not _is_int(total_iterations) or total_iterations < 0:
            _issue(issues, prefix, "total_iterations invalid")
            ok = False
        if _is_int(pass_iterations) and _is_int(total_iterations):
            if total_iterations != previous_total + pass_iterations:
                _issue(issues, prefix, "total_iterations is not cumulative")
                ok = False
            previous_total = total_iterations
        values = {}
        for key in ("reported_relative_residual",
                    "true_relative_residual_paired",
                    "true_relative_residual_rounded",
                    "residual_difference_relative",
                    "best_true_relative_residual"):
            value = entry.get(key)
            if not _finite_number(value) or float(value) < 0.0:
                _issue(issues, prefix, f"{key} missing or invalid")
                ok = False
            else:
                values[key] = float(value)
        status = entry.get("status")
        if status not in ("restart", "accept", "not_converged", "stagnated"):
            _issue(issues, prefix, "status missing or unknown")
            ok = False
        elif position + 1 < len(passes) and status != "restart":
            _issue(issues, prefix, "non-final pass is not restart")
            ok = False
        last = position + 1 == len(passes)
        if last and status != "accept":
            _issue(issues, prefix, "final pass status is not accept")
            ok = False
        paired = values.get("true_relative_residual_paired")
        best = values.get("best_true_relative_residual")
        if paired is not None and best is not None:
            if previous_best is None:
                if not _exact_number(best, paired):
                    _issue(issues, prefix,
                           "best differs from first paired residual")
                    ok = False
            else:
                expected_best = min(previous_best, paired)
                if not _exact_number(best, expected_best):
                    _issue(issues, prefix,
                           "best is inconsistent with paired residual")
                    ok = False
            previous_best = best
    return ok


def _validate_witness_passes(passes, label, issues):
    if not isinstance(passes, list) or not passes:
        _issue(issues, label, "missing or empty pass trace")
        return False
    ok = True
    previous_total = 0
    previous_best = None
    for position, entry in enumerate(passes):
        prefix = f"{label}[{position}]"
        if not isinstance(entry, dict):
            _issue(issues, prefix, "not an object")
            ok = False
            continue
        if not _is_int(entry.get("index")) or entry.get("index") != position + 1:
            _issue(issues, prefix, "index is not sequential")
            ok = False
        pass_iterations = entry.get("pass_iterations")
        total_iterations = entry.get("total_iterations")
        if not _is_int(pass_iterations) or pass_iterations < 1:
            _issue(issues, prefix, "pass_iterations invalid")
            ok = False
        if not _is_int(total_iterations) or total_iterations < 0:
            _issue(issues, prefix, "total_iterations invalid")
            ok = False
        if _is_int(pass_iterations) and _is_int(total_iterations):
            if total_iterations != previous_total + pass_iterations:
                _issue(issues, prefix, "total_iterations is not cumulative")
                ok = False
            previous_total = total_iterations
        values = {}
        for key in ("reported_relative_residual",
                    "true_relative_residual",
                    "best_true_relative_residual"):
            value = entry.get(key)
            if not _finite_number(value) or float(value) < 0.0:
                _issue(issues, prefix, f"{key} missing or invalid")
                ok = False
            else:
                values[key] = float(value)
        status = entry.get("status")
        if status not in ("restart", "accept", "not_converged", "stagnated"):
            _issue(issues, prefix, "status missing or unknown")
            ok = False
        elif position + 1 < len(passes) and status != "restart":
            _issue(issues, prefix, "non-final pass is not restart")
            ok = False
        if position + 1 == len(passes) and status != "accept":
            _issue(issues, prefix, "final pass status is not accept")
            ok = False
        true_value = values.get("true_relative_residual")
        best = values.get("best_true_relative_residual")
        if true_value is not None and best is not None:
            if previous_best is None:
                if not _exact_number(best, true_value):
                    _issue(issues, prefix,
                           "best differs from first true residual")
                    ok = False
            else:
                expected_best = min(previous_best, true_value)
                if not _exact_number(best, expected_best):
                    _issue(issues, prefix,
                           "best is inconsistent with true residual")
                    ok = False
            previous_best = best
    if len(passes) and isinstance(passes[0], dict):
        if not _is_int(passes[0].get("pass_iterations")) \
                or passes[0]["pass_iterations"] != EXPECTED_PASS_ITERATIONS:
            _issue(issues, label,
                   f"pass 1 iterations must be {EXPECTED_PASS_ITERATIONS}")
            ok = False
    return ok


def _validate_provenance(report, label, issues):
    value = report.get("provenance")
    if not isinstance(value, dict):
        _issue(issues, label, "missing provenance object")
        return
    for key in ("generated_source_sha256", "scale_binary_sha256"):
        if not _is_sha256(value.get(key)):
            _issue(issues, label, f"provenance.{key} missing, zero or invalid")
    for key in ("blood_version", "source_generation"):
        if not _is_nonempty_text(value.get(key)):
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


def _validate_witness_report(report, issues):
    facts = {
        "parsed": {},
        "sample": {},
        "passes": [],
        "first_pass_recursive": None,
        "final_iterations": None,
        "validation": {},
    }
    label = "witness"
    if not isinstance(report, dict):
        _issue(issues, label, "not a JSON object")
        return facts
    if canonical_json_sha256(report) != WITNESS_CANONICAL_SHA256:
        _issue(issues, label,
               "canonical JSON content does not match archived witness")
    if report.get("schema") != "catory-phase5-scale-v1":
        _issue(issues, label, "schema missing or unexpected")
    if report.get("kind") != "trial":
        _issue(issues, label, "kind is not trial")
    case = report.get("case")
    if not isinstance(case, dict):
        _issue(issues, label, "case missing or not an object")
    else:
        if not _is_nonempty_text(case.get("name")):
            _issue(issues, label, "case.name missing or invalid")
        if not _is_nonempty_text(case.get("target")):
            _issue(issues, label, "case.target missing or invalid")
        if not _is_nonempty_text(case.get("accept")):
            _issue(issues, label, "case.accept missing or invalid")
        if not _is_int(case.get("rounds")) or case.get("rounds") < 1:
            _issue(issues, label, "case.rounds missing or invalid")
        if not _finite_number(case.get("witness_analytic_tolerance")) \
                or float(case["witness_analytic_tolerance"]) != ANALYTIC_TOLERANCE:
            _issue(issues, label,
                   f"case.witness_analytic_tolerance must be {ANALYTIC_TOLERANCE}")
        _validate_geometry(case, "witness.case", issues, CASE_GEOMETRY_KEYS)
    _validate_provenance(report, label, issues)
    _validate_preflight(
        report.get("preflight"), "witness.preflight", issues,
        expected_required_bytes=WITNESS_EXPECTED_REQUIRED_BYTES,
        expected_estimate_bytes=WITNESS_EXPECTED_ESTIMATE_BYTES,
        expected_allocated_bytes=WITNESS_ALLOCATED_VECTOR_BYTES,
    )
    _validate_preflight(
        report.get("build_preflight"), "witness.build_preflight", issues,
        expected_required_bytes=BUILD_EXPECTED_REQUIRED_BYTES,
        expected_estimate_bytes=BUILD_ESTIMATE_BYTES,
    )
    hard_guard = report.get("hard_guard")
    _validate_hard_guard(
        hard_guard, "witness.hard_guard", issues,
        address_limit_bytes=EXPECTED_WITNESS_RLIMIT_AS_BYTES,
        timeout_s=EXPECTED_TIMEOUT_S,
        expected_allocated_bytes=WITNESS_ALLOCATED_VECTOR_BYTES,
    )
    samples = report.get("samples")
    sample = {}
    if not isinstance(samples, list) or len(samples) != 1 \
            or not isinstance(samples[0], dict):
        _issue(issues, label, "samples must contain exactly one sample object")
    else:
        sample = samples[0]
        facts["sample"] = sample
        if sample.get("mode") != "stencil":
            _issue(issues, label, "sample mode is not stencil")
        _validate_geometry(sample, "witness.samples[0]", issues,
                           SAMPLE_GEOMETRY_KEYS)
        _validate_timing_sample(sample, "witness.samples[0]", issues)
        if _is_int(sample.get("address_space_limit_bytes")):
            if sample["address_space_limit_bytes"] != EXPECTED_WITNESS_RLIMIT_AS_BYTES:
                _issue(issues, label,
                       "sample.address_space_limit_bytes unexpected")
        else:
            _issue(issues, label, "sample.address_space_limit_bytes missing or invalid")
        if not _finite_number(sample.get("timeout_s")) \
                or float(sample["timeout_s"]) != EXPECTED_TIMEOUT_S:
            _issue(issues, label, "sample.timeout_s unexpected")
        _validate_hard_guard(
            sample.get("hard_guard"), "witness.samples[0].hard_guard", issues,
            address_limit_bytes=EXPECTED_WITNESS_RLIMIT_AS_BYTES,
            timeout_s=EXPECTED_TIMEOUT_S,
            expected_allocated_bytes=WITNESS_ALLOCATED_VECTOR_BYTES,
        )
        for key in ("reported_relative_residual", "true_relative_residual"):
            value = sample.get(key)
            if not _finite_number(value) or float(value) < 0.0:
                _issue(issues, label, f"sample.{key} missing or invalid")
        if not _is_int(sample.get("iterations")) or sample["iterations"] < 1:
            _issue(issues, label, "sample.iterations missing or invalid")
        _validate_witness_passes(sample.get("passes"),
                                 "witness.samples[0].passes", issues)
    passes = report.get("passes_last")
    if _validate_witness_passes(passes, "witness.passes_last", issues):
        facts["passes"] = passes
        first = passes[0]
        facts["first_pass_recursive"] = first.get("reported_relative_residual")
    elif isinstance(passes, list):
        facts["passes"] = passes
        if passes and isinstance(passes[0], dict):
            facts["first_pass_recursive"] = passes[0].get(
                "reported_relative_residual")
    if isinstance(passes, list) and isinstance(sample.get("passes"), list) \
            and passes != sample["passes"]:
        _issue(issues, label,
               "passes_last contradicts samples[0].passes")
    parsed = report.get("parsed_last")
    if _validate_parsed_common(parsed, "witness.parsed_last", issues,
                               mode="stencil",
                               truth_keys=("true_relative_residual",),
                               require_residual_difference=False):
        facts["parsed"] = parsed
        facts["final_iterations"] = parsed.get("iterations")
    elif isinstance(parsed, dict):
        facts["parsed"] = parsed
        facts["final_iterations"] = parsed.get("iterations")
    validation = report.get("validation_last")
    facts["validation"] = validation if isinstance(validation, dict) else {}
    _validate_validation(validation, "witness.validation_last", issues,
                         WITNESS_REQUIRED_CHECKS)
    if isinstance(parsed, dict):
        analytic = analytic_point_gaps(parsed)
        reported_gap = validation.get("witness_analytic_max_relative_gap") \
            if isinstance(validation, dict) else None
        if not analytic["finite"] or analytic["max_relative_gap"] is None:
            _issue(issues, label, "witness analytic gap non-finite")
        elif analytic["max_relative_gap"] > ANALYTIC_TOLERANCE:
            _issue(issues, label, "witness analytic gap above 5e-3")
        if not _finite_number(reported_gap) \
                or not _iclose(reported_gap, analytic["max_relative_gap"]):
            _issue(issues, label,
                   "validation witness_analytic_max_relative_gap inconsistent")
        if _is_int(parsed.get("iterations")):
            _validate_cross_fields(
                parsed, sample, facts["passes"], issues, label,
                residual_keys=("reported_relative_residual",
                               "true_relative_residual"),
            )
    if report.get("passed") is not True:
        _issue(issues, label, "passed is not true")
    failures = report.get("failures")
    if not isinstance(failures, list) or failures:
        _issue(issues, label, "failures missing or non-empty")
    for key in ("error", "refused", "preflight_refused"):
        if report.get(key):
            _issue(issues, label, f"{key} present")
    if report.get("determinism_stdout_sha_equal") is not True:
        _issue(issues, label, "determinism_stdout_sha_equal is not true")
    preflight = report.get("preflight")
    if isinstance(preflight, dict):
        if "allocated_vector_bytes" in preflight:
            allocated = preflight.get("allocated_vector_bytes")
            if not _is_int(allocated) \
                    or allocated != WITNESS_ALLOCATED_VECTOR_BYTES:
                _issue(issues, label,
                       "preflight.allocated_vector_bytes unexpected for five vectors")
    return facts


def _validate_prototype_block(block, issues):
    facts = {
        "parsed": {},
        "sample": {},
        "passes": [],
        "validation": {},
    }
    label = "prototype"
    if not isinstance(block, dict):
        _issue(issues, label, "not an object")
        return facts
    if block.get("completed") is not True:
        _issue(issues, label, "completed is not true")
    for key in ("not_run",):
        if block.get(key):
            _issue(issues, label, f"{key} present")
    for key in ("failure_kind", "post_run_failure_kind",
                "post_run_error", "error"):
        if block.get(key):
            _issue(issues, label, f"{key} present")
    if "interrupted_signal" in block:
        _issue(issues, label, "interrupted_signal present")
    _validate_preflight(
        block.get("preflight"), "prototype.preflight", issues,
        expected_required_bytes=EXPECTED_REQUIRED_BYTES,
        expected_estimate_bytes=EXPECTED_ESTIMATE_BYTES,
        expected_allocated_bytes=ALLOCATED_VECTOR_BYTES,
    )
    _validate_preflight(
        block.get("build_preflight"), "prototype.build_preflight", issues,
        expected_required_bytes=BUILD_EXPECTED_REQUIRED_BYTES,
        expected_estimate_bytes=BUILD_ESTIMATE_BYTES,
    )
    sample = block.get("sample")
    if not isinstance(sample, dict):
        _issue(issues, label, "sample missing or not an object")
        sample = {}
    else:
        facts["sample"] = sample
        if sample.get("mode") != "pair":
            _issue(issues, label, "sample mode is not pair")
        _validate_geometry(sample, "prototype.sample", issues,
                           SAMPLE_GEOMETRY_KEYS)
        _validate_timing_sample(sample, "prototype.sample", issues)
        # A non-26187 iteration count is a PAUSE criterion, not a failure by
        # itself; only a missing or non-positive count is structurally invalid.
        if not _is_int(sample.get("iterations")) or sample["iterations"] < 1:
            _issue(issues, label, "sample.iterations missing or invalid")
        for key in ("reported_relative_residual",
                    "true_relative_residual_paired",
                    "true_relative_residual_rounded",
                    "residual_difference_relative"):
            value = sample.get(key)
            if not _finite_number(value) or float(value) < 0.0:
                _issue(issues, label, f"sample.{key} missing or invalid")
        if not _is_int(sample.get("address_space_limit_bytes")):
            _issue(issues, label,
                   "sample.address_space_limit_bytes missing or invalid")
        elif sample["address_space_limit_bytes"] != EXPECTED_RLIMIT_AS_BYTES:
            _issue(issues, label,
                   f"sample.address_space_limit_bytes must be {EXPECTED_RLIMIT_AS_BYTES}")
        if not _finite_number(sample.get("timeout_s")):
            _issue(issues, label, "sample.timeout_s missing or invalid")
        elif float(sample["timeout_s"]) != EXPECTED_TIMEOUT_S:
            _issue(issues, label, f"sample.timeout_s must be {EXPECTED_TIMEOUT_S}")
        _validate_hard_guard(
            sample.get("hard_guard"), "prototype.sample.hard_guard", issues,
            address_limit_bytes=EXPECTED_RLIMIT_AS_BYTES,
            timeout_s=EXPECTED_TIMEOUT_S,
            required_vector_count=PROTOTYPE_VECTOR_COUNT,
            expected_allocated_bytes=ALLOCATED_VECTOR_BYTES,
            expected_required_bytes=EXPECTED_REQUIRED_BYTES,
            expected_estimate_bytes=EXPECTED_ESTIMATE_BYTES,
        )
        sample_passes = sample.get("passes")
        if not isinstance(sample_passes, list):
            _issue(issues, label, "sample.passes missing or not a list")
        else:
            _validate_prototype_passes(sample_passes,
                                       "prototype.sample.passes", issues)
    passes = block.get("passes_last")
    _validate_prototype_passes(passes, "prototype.passes_last", issues)
    if isinstance(passes, list):
        facts["passes"] = passes
    if isinstance(passes, list) and isinstance(sample.get("passes"), list) \
            and passes != sample["passes"]:
        _issue(issues, label,
               "passes_last contradicts sample.passes")
    parsed = block.get("parsed_last")
    parsed_ok = _validate_parsed_common(
        parsed, "prototype.parsed_last", issues, mode="pair",
        truth_keys=("true_relative_residual_paired",
                    "true_relative_residual_rounded"),
    )
    if isinstance(parsed, dict):
        facts["parsed"] = parsed
    validation = block.get("validation_last")
    facts["validation"] = validation if isinstance(validation, dict) else {}
    _validate_validation(validation, "prototype.validation_last", issues,
                         PROTOTYPE_REQUIRED_CHECKS)
    if parsed_ok:
        _validate_prototype_validation_details(parsed, validation, facts,
                                               issues)
        if _is_int(parsed.get("iterations")):
            _validate_cross_fields(
                parsed, sample, facts["passes"], issues, label,
                residual_keys=("reported_relative_residual",
                               "true_relative_residual_paired",
                               "true_relative_residual_rounded",
                               "residual_difference_relative"),
            )
    return facts


def _validate_cross_fields(parsed, sample, passes, issues, label, *,
                           residual_keys):
    iterations = parsed.get("iterations")
    if isinstance(sample, dict) and _is_int(sample.get("iterations")):
        if iterations != sample["iterations"]:
            _issue(issues, label,
                   "parsed_last iterations contradict sample")
    for key in residual_keys:
        if isinstance(sample, dict) and _finite_number(sample.get(key)) \
                and _finite_number(parsed.get(key)):
            if not _exact_number(parsed[key], sample[key]):
                _issue(issues, label,
                       f"parsed_last {key} contradicts sample")
    if isinstance(passes, list) and passes and isinstance(passes[-1], dict):
        last_pass = passes[-1]
        if _is_int(last_pass.get("total_iterations")):
            if iterations != last_pass["total_iterations"]:
                _issue(issues, label,
                       "parsed_last iterations contradict last pass")
        for key in residual_keys:
            if _finite_number(last_pass.get(key)) \
                    and _finite_number(parsed.get(key)):
                if not _exact_number(parsed[key], last_pass[key]):
                    _issue(issues, label,
                           f"parsed_last {key} contradicts last pass")


def _validate_prototype_validation_details(parsed, validation, facts, issues):
    label = "prototype.validation_last"
    if not isinstance(validation, dict):
        return
    analytic = analytic_point_gaps(parsed)
    reported_gap = validation.get("witness_analytic_max_relative_gap")
    if not analytic["finite"] or analytic["max_relative_gap"] is None:
        _issue(issues, label, "recomputed analytic gap is non-finite")
    else:
        if not _finite_number(reported_gap) \
                or not _iclose(reported_gap, analytic["max_relative_gap"]):
            _issue(issues, label,
                   "witness_analytic_max_relative_gap inconsistent")
        if analytic["max_relative_gap"] > ANALYTIC_TOLERANCE:
            _issue(issues, label, "recomputed analytic gap above 5e-3")
    if validation.get("witness_analytic_finite") is not True:
        _issue(issues, label, "witness_analytic_finite is not true")
    if validation.get("witness_analytic_required_for_acceptance") is not True:
        _issue(issues, label,
               "witness_analytic_required_for_acceptance is not true")
    detail = validation.get("witness_analytic")
    if not isinstance(detail, dict):
        _issue(issues, label, "witness_analytic object missing")
    else:
        if detail.get("finite") is not True:
            _issue(issues, label, "witness_analytic.finite is not true")
        if detail.get("required_for_acceptance") is not True:
            _issue(issues, label,
                   "witness_analytic.required_for_acceptance is not true")
        if detail.get("tolerance_enforced") is not True:
            _issue(issues, label,
                   "witness_analytic.tolerance_enforced is not true")
        if detail.get("within_tolerance") is not True:
            _issue(issues, label,
                   "witness_analytic.within_tolerance is not true")
        if detail.get("status") != "within_tolerance":
            _issue(issues, label,
                   "witness_analytic.status is not within_tolerance")
        if detail.get("criterion") != "required_acceptance_finite_relative_gap":
            _issue(issues, label, "witness_analytic.criterion unexpected")
        tolerance = detail.get("tolerance")
        if not _finite_number(tolerance) \
                or float(tolerance) != ANALYTIC_TOLERANCE:
            _issue(issues, label, "witness_analytic.tolerance unexpected")
        max_gap = detail.get("max_relative_gap")
        if not analytic["finite"] or analytic["max_relative_gap"] is None:
            pass
        elif not _finite_number(max_gap) \
                or not _iclose(max_gap, analytic["max_relative_gap"]):
            _issue(issues, label, "witness_analytic.max_relative_gap inconsistent")
        points = detail.get("points")
        if not isinstance(points, dict) or set(points) != set(WITNESS_KEYS):
            _issue(issues, label, "witness_analytic.points missing or unexpected")
        else:
            for name in WITNESS_KEYS:
                row = points.get(name)
                expected = analytic["points"].get(name)
                if not isinstance(row, dict):
                    _issue(issues, label, f"witness_analytic.points.{name} invalid")
                    continue
                gap = row.get("relative_gap")
                if not _finite_number(gap):
                    _issue(issues, label,
                           f"witness_analytic.points.{name}.relative_gap invalid")
                elif expected is not None and expected.get("relative_gap") is not None:
                    if not _iclose(gap, expected["relative_gap"]):
                        _issue(issues, label,
                               f"witness_analytic.points.{name}.relative_gap inconsistent")
    paired = parsed.get("true_relative_residual_paired")
    rounded = parsed.get("true_relative_residual_rounded")
    ratio = validation.get("paired_over_rounded_ratio")
    if _finite_number(paired) and _finite_number(rounded):
        if float(rounded) > 0.0:
            expected_ratio = float(paired) / float(rounded)
            if not _finite_number(ratio) \
                    or not _iclose(ratio, expected_ratio, rel_tol=1e-12):
                _issue(issues, label, "paired_over_rounded_ratio inconsistent")
        elif ratio is not None:
            _issue(issues, label, "paired_over_rounded_ratio should be null")
        indicator = validation.get("sqrt_square_difference_indicator")
        expected_indicator = math.sqrt(
            abs(float(rounded) * float(rounded)
                - float(paired) * float(paired)))
        if not _finite_number(indicator) \
                or not _iclose(indicator, expected_indicator, rel_tol=1e-12):
            _issue(issues, label,
                   "sqrt_square_difference_indicator inconsistent")


def analytic_point_gaps(parsed):
    """Recompute the five analytic relative gaps from parsed witnesses."""
    empty = {
        "finite": False,
        "max_relative_gap": None,
        "within_tolerance": False,
        "points": {},
    }
    if not isinstance(parsed, dict):
        return empty
    witnesses = parsed.get("witnesses")
    if not isinstance(witnesses, dict):
        return empty
    rows_cols = {
        "left_mid": (NY // 2, 0),
        "right_mid": (NY // 2, NX),
        "left_bottom": (0, 0),
        "right_top": (NY, NX),
        "center": (NY // 2, NX // 2),
    }
    points = {}
    worst = 0.0
    finite = True
    for name, (row, col) in rows_cols.items():
        item = witnesses.get(name)
        if not isinstance(item, dict):
            return empty
        ux_value = item.get("ux_m")
        uy_value = item.get("uy_m")
        if not _finite_number(ux_value) or not _finite_number(uy_value):
            return empty
        x = LENGTH * col / NX
        y = bending.HEIGHT * (row / NY - 0.5)
        ux, uy = bending.exact_u(x, y)
        scale = max(abs(ux), abs(uy), 1e-12)
        gap_x = abs(float(ux_value) - ux) / scale
        gap_y = abs(float(uy_value) - uy) / scale
        gap = max(gap_x, gap_y)
        point_finite = (math.isfinite(gap_x) and math.isfinite(gap_y)
                        and math.isfinite(gap))
        if not point_finite:
            finite = False
        else:
            worst = max(worst, gap)
        points[name] = {
            "analytic_ux_m": _finite_or_none(ux),
            "analytic_uy_m": _finite_or_none(uy),
            "gap_ux": _finite_or_none(gap_x),
            "gap_uy": _finite_or_none(gap_y),
            "relative_gap": _finite_or_none(gap),
        }
    finite = finite and math.isfinite(worst)
    max_gap = worst if finite else None
    within = finite and 0.0 <= worst <= ANALYTIC_TOLERANCE
    return {
        "finite": finite,
        "max_relative_gap": max_gap,
        "within_tolerance": within,
        "points": points,
    }


def normalized_balance_reactions(parsed):
    """Normalize reactions and balances exactly as the harness does.

    Forces use TRACTION and the moment uses bending.MOMENT, with the same
    ``abs(value) / scale`` operation and units as bench_precision.
    """
    empty = {
        "values": {},
        "max_reaction_over_traction": None,
        "max_balance_force_over_traction": None,
        "max_balance_moment_over_moment": None,
        "max_normalized": None,
        "all_finite": False,
        "within_limit": False,
    }
    if not isinstance(parsed, dict):
        return empty
    reaction = parsed.get("reaction")
    balance = parsed.get("balance")
    if not isinstance(reaction, dict) or not isinstance(balance, dict):
        return empty
    values = {}
    finite = True
    for key in REACTION_KEYS:
        value = reaction.get(key)
        if not _finite_number(value):
            return empty
        normalized = abs(float(value)) / TRACTION
        if not math.isfinite(normalized):
            finite = False
        values[f"reaction.{key}"] = _finite_or_none(normalized)
    for key in ("total_fx_N", "total_fy_N"):
        value = balance.get(key)
        if not _finite_number(value):
            return empty
        normalized = abs(float(value)) / TRACTION
        if not math.isfinite(normalized):
            finite = False
        values[f"balance.{key}"] = _finite_or_none(normalized)
    moment = balance.get("total_mz_Nm")
    if not _finite_number(moment):
        return empty
    moment_normalized = abs(float(moment)) / MOMENT_SCALE
    if not math.isfinite(moment_normalized):
        finite = False
    values["balance.total_mz_Nm"] = _finite_or_none(moment_normalized)
    if not finite:
        return empty
    reaction_values = [values[f"reaction.{key}"] for key in REACTION_KEYS]
    force_values = [values[f"balance.{key}"] for key in ("total_fx_N", "total_fy_N")]
    max_reaction = max(reaction_values)
    max_force = max(force_values)
    max_moment = values["balance.total_mz_Nm"]
    max_all = max(max_reaction, max_force, max_moment)
    return {
        "values": values,
        "max_reaction_over_traction": max_reaction,
        "max_balance_force_over_traction": max_force,
        "max_balance_moment_over_moment": max_moment,
        "max_normalized": max_all,
        "all_finite": True,
        "within_limit": max_all <= MAX_NORMALIZED_RESIDUAL,
    }


def _energy_issues(parsed, label, issues):
    if not isinstance(parsed, dict):
        return
    work = parsed.get("external_work_J")
    energy = parsed.get("strain_energy_J")
    ratio = parsed.get("strain_energy_over_exact")
    for key, value in (("external_work_J", work),
                       ("strain_energy_J", energy),
                       ("strain_energy_over_exact", ratio)):
        if not _finite_number(value) or float(value) <= 0.0:
            _issue(issues, label, f"{key} missing or non-positive")
            return
    work = float(work)
    energy = float(energy)
    ratio = float(ratio)
    if abs(work - 2.0 * energy) / work > 1e-8:
        _issue(issues, label, "work does not equal twice strain energy")
    if not (0.0 < ratio <= 1.0 + MAX_NORMALIZED_RESIDUAL):
        _issue(issues, label, "energy ratio outside (0, 1+1e-8]")
    expected_ratio = energy / bending.ENERGY
    if abs(ratio - expected_ratio) / max(abs(ratio), 1e-300) > 1e-12:
        _issue(issues, label, "energy ratio inconsistent with energy value")
    if ratio < 0.99:
        _issue(issues, label, "energy ratio below 0.99")


def _compare_points(witness_parsed, prototype_parsed, issues):
    result = {
        "informative": True,
        "ok": True,
        "points": {},
        "max_relative_gap": None,
        "issues": issues,
    }
    witness_points = (witness_parsed.get("witnesses")
                      if isinstance(witness_parsed, dict) else None)
    proto_points = (prototype_parsed.get("witnesses")
                    if isinstance(prototype_parsed, dict) else None)
    if not isinstance(witness_points, dict) or not isinstance(proto_points, dict):
        _issue(issues, "points_vs_witness", "missing witness point object")
        result["ok"] = False
        return result
    worst = 0.0
    finite = True
    for name in WITNESS_KEYS:
        w_item = witness_points.get(name)
        p_item = proto_points.get(name)
        if not isinstance(w_item, dict) or not isinstance(p_item, dict):
            _issue(issues, "points_vs_witness", f"{name} missing")
            result["ok"] = False
            continue
        w_ux, w_uy = w_item.get("ux_m"), w_item.get("uy_m")
        p_ux, p_uy = p_item.get("ux_m"), p_item.get("uy_m")
        if not all(_finite_number(value)
                   for value in (w_ux, w_uy, p_ux, p_uy)):
            _issue(issues, "points_vs_witness", f"{name} non-finite displacement")
            result["ok"] = False
            continue
        dux = float(p_ux) - float(w_ux)
        duy = float(p_uy) - float(w_uy)
        scale = max(abs(float(w_ux)), abs(float(w_uy)), 1e-30)
        abs_max = max(abs(dux), abs(duy))
        gap = abs_max / scale
        if not (math.isfinite(abs_max) and math.isfinite(gap)):
            _issue(issues, "points_vs_witness", f"{name} non-finite gap")
            result["ok"] = False
            finite = False
            result["points"][name] = {
                "abs_max": None, "relative": None,
            }
            continue
        worst = max(worst, gap)
        result["points"][name] = {
            "abs_max": abs_max,
            "relative": gap,
        }
    if result["ok"]:
        result["max_relative_gap"] = worst if finite else None
    if issues:
        result["ok"] = False
    return result


def _time_values(sample):
    values = {}
    if isinstance(sample, dict):
        wall = sample.get("wall_s")
        if _finite_number(wall) and float(wall) >= 0.0:
            values["wall_s"] = float(wall)
        guarded = sample.get("guarded_monotonic_s")
        if _finite_number(guarded) and float(guarded) >= 0.0:
            values["guarded_monotonic_s"] = float(guarded)
        solve_ns = sample.get("solve_ns")
        if _finite_number(solve_ns) and float(solve_ns) >= 0.0:
            values["solve_ns_over_1e9"] = float(solve_ns) / 1e9
        total_ns = sample.get("total_ns")
        if _finite_number(total_ns) and float(total_ns) >= 0.0:
            values["total_ns_over_1e9"] = float(total_ns) / 1e9
    return values


def evaluate_diagnostic(witness_report, prototype_block):
    """Evaluate a prototype block against the archived ny=1024 witness.

    Pure function: no I/O, no solver, no file writes, no global mutation.
    Returns a JSON-serialisable dict containing no NaN/Infinity and always
    ``authorizes_10m = False``.
    """
    witness_issues = []
    witness_facts = _validate_witness_report(witness_report, witness_issues)
    prototype_issues = []
    prototype_facts = _validate_prototype_block(prototype_block,
                                                prototype_issues)

    witness_parsed = witness_facts.get("parsed") or {}
    proto_parsed = prototype_facts.get("parsed") or {}
    proto_sample = prototype_facts.get("sample") or {}
    proto_passes = prototype_facts.get("passes") or []

    # Independent acceptance checks (not trusting validation flags alone).
    acceptance_issues = []
    for label, parsed, truth_keys in (
        ("witness", witness_parsed, ("true_relative_residual",)),
        ("prototype", proto_parsed,
         ("true_relative_residual_paired", "true_relative_residual_rounded")),
    ):
        if not isinstance(parsed, dict) or not parsed:
            continue
        reported = parsed.get("reported_relative_residual")
        if _finite_number(reported):
            if not 0.0 <= float(reported) <= MAX_TRUE_RESIDUAL:
                _issue(acceptance_issues, label,
                       f"reported residual {float(reported)!r} above 1e-10")
        else:
            _issue(acceptance_issues, label, "reported residual non-finite")
        for key in truth_keys:
            value = parsed.get(key)
            if not _finite_number(value):
                _issue(acceptance_issues, label, f"{key} non-finite")
            elif not 0.0 <= float(value) <= MAX_TRUE_RESIDUAL:
                _issue(acceptance_issues, label,
                       f"{key} {float(value)!r} above 1e-10")
        if label == "prototype" or "residual_difference_relative" in parsed:
            difference = parsed.get("residual_difference_relative")
            if not _finite_number(difference) or float(difference) < 0.0:
                _issue(acceptance_issues, label,
                       "residual_difference_relative invalid")
        points = parsed.get("witnesses")
        if isinstance(points, dict):
            left_mid = points.get("left_mid")
            if not isinstance(left_mid, dict) \
                    or left_mid.get("ux_m") != 0.0 \
                    or left_mid.get("uy_m") != 0.0:
                _issue(acceptance_issues, label,
                       "fixed left_mid witness is not exact zero")
        _energy_issues(parsed, label, acceptance_issues)

    residue = proto_parsed.get("reported_relative_residual") \
        if isinstance(proto_parsed, dict) else None
    paired = proto_parsed.get("true_relative_residual_paired") \
        if isinstance(proto_parsed, dict) else None
    rounded = proto_parsed.get("true_relative_residual_rounded") \
        if isinstance(proto_parsed, dict) else None
    difference = proto_parsed.get("residual_difference_relative") \
        if isinstance(proto_parsed, dict) else None
    residual_criteria = {
        "prototype_reported_recursive": _finite_or_none(residue),
        "prototype_true_paired": _finite_or_none(paired),
        "prototype_true_rounded": _finite_or_none(rounded),
        "prototype_residual_difference_relative": _finite_or_none(difference),
        "accept_limit": MAX_TRUE_RESIDUAL,
        "reported_within_accept": (
            _finite_number(residue)
            and 0.0 <= float(residue) <= MAX_TRUE_RESIDUAL),
        "paired_within_accept": (
            _finite_number(paired)
            and 0.0 <= float(paired) <= MAX_TRUE_RESIDUAL),
        "rounded_within_accept": (
            _finite_number(rounded)
            and 0.0 <= float(rounded) <= MAX_TRUE_RESIDUAL),
        "difference_finite_nonnegative": (
            _finite_number(difference) and float(difference) >= 0.0),
    }

    analytic_issues = []
    witness_analytic = analytic_point_gaps(witness_parsed)
    proto_analytic = analytic_point_gaps(proto_parsed)
    for label, analytic in (("witness", witness_analytic),
                            ("prototype", proto_analytic)):
        if not analytic["finite"] or analytic["max_relative_gap"] is None:
            _issue(analytic_issues, label, "analytic gap non-finite")
        elif analytic["max_relative_gap"] > ANALYTIC_TOLERANCE:
            _issue(analytic_issues, label,
                   f"analytic gap {analytic['max_relative_gap']!r} above 5e-3")
    analytic_criteria = {
        "ok": not analytic_issues,
        "tolerance": ANALYTIC_TOLERANCE,
        "witness": {
            "finite": witness_analytic["finite"],
            "max_relative_gap": _finite_or_none(
                witness_analytic["max_relative_gap"]),
            "within_tolerance": witness_analytic["within_tolerance"],
        },
        "prototype": {
            "finite": proto_analytic["finite"],
            "max_relative_gap": _finite_or_none(
                proto_analytic["max_relative_gap"]),
            "within_tolerance": proto_analytic["within_tolerance"],
            "points": proto_analytic["points"],
        },
        "issues": analytic_issues,
    }

    balance_issues = []
    witness_norm = normalized_balance_reactions(witness_parsed)
    proto_norm = normalized_balance_reactions(proto_parsed)
    for label, item in (("witness", witness_norm),
                        ("prototype", proto_norm)):
        if not item["all_finite"] or item["max_normalized"] is None:
            _issue(balance_issues, label,
                   "normalized balance or reaction non-finite/missing")
        elif item["max_normalized"] > MAX_NORMALIZED_RESIDUAL:
            _issue(balance_issues, label,
                   f"normalized balance/reaction {item['max_normalized']!r} "
                   "above 1e-8")
    balance_criteria = {
        "ok": not balance_issues,
        "limit": MAX_NORMALIZED_RESIDUAL,
        "traction_N": TRACTION,
        "length_m": LENGTH,
        "moment_scale_Nm": MOMENT_SCALE,
        "witness": witness_norm,
        "prototype": proto_norm,
        "issues": balance_issues,
    }

    points_issues = []
    points_criteria = _compare_points(witness_parsed, proto_parsed,
                                      points_issues)
    points_criteria["issues"] = points_issues
    points_criteria["ok"] = not points_issues

    witness_iterations = witness_facts.get("final_iterations")
    proto_iterations = proto_parsed.get("iterations") \
        if isinstance(proto_parsed, dict) else None
    witness_passes = witness_facts.get("passes") or []
    remaining_passes = []
    for entry in witness_passes[1:]:
        if isinstance(entry, dict) and _is_int(entry.get("pass_iterations")):
            remaining_passes.append(entry["pass_iterations"])
    additional = None
    if _is_int(witness_iterations) and _is_int(proto_iterations):
        additional = witness_iterations - proto_iterations
    iteration_criteria = {
        "informative": True,
        "prototype_iterations": proto_iterations if _is_int(proto_iterations) else None,
        "witness_final_iterations": (
            witness_iterations if _is_int(witness_iterations) else None),
        "additional_iterations_witness_minus_prototype": additional,
        "witness_pass1_iterations": (
            witness_passes[0].get("pass_iterations")
            if witness_passes and isinstance(witness_passes[0], dict)
            and _is_int(witness_passes[0].get("pass_iterations")) else None),
        "witness_remaining_passes_iterations": remaining_passes,
        "witness_remaining_iterations_sum": (
            sum(remaining_passes) if remaining_passes else None),
    }

    # Diagnostic PAUSE criteria (separate from acceptance and from the
    # historical scale pause_gate criteria, which are left untouched).
    pause_triggers = []
    paired_value = _finite_or_none(paired)
    rounded_value = _finite_or_none(rounded)
    paired_above = paired_value is not None and paired_value > PAUSE_TRUE_RESIDUAL
    rounded_above = rounded_value is not None and rounded_value > PAUSE_TRUE_RESIDUAL
    if paired_above or rounded_above:
        pause_triggers.append("true_residual_above_8e-11")

    pass_entry = (proto_passes[0]
                  if isinstance(proto_passes, list) and len(proto_passes) == 1
                  and isinstance(proto_passes[0], dict) else None)
    single_accept = (
        pass_entry is not None
        and len(proto_passes) == 1
        and pass_entry.get("status") == "accept"
        and pass_entry.get("index") == 1
        and pass_entry.get("pass_iterations") == EXPECTED_PASS_ITERATIONS
        and pass_entry.get("total_iterations") == EXPECTED_PASS_ITERATIONS
        and proto_parsed.get("iterations") == EXPECTED_PASS_ITERATIONS
        and proto_sample.get("iterations") == EXPECTED_PASS_ITERATIONS
    )
    if not single_accept:
        pause_triggers.append("not_single_accept_pass_at_26187_iterations")

    witness_pass1_recursive = witness_facts.get("first_pass_recursive")
    if pass_entry is not None:
        proto_recursive = pass_entry.get("reported_relative_residual")
    else:
        proto_recursive = proto_parsed.get("reported_relative_residual") \
            if isinstance(proto_parsed, dict) else None
    recursive_same = (
        _finite_number(proto_recursive)
        and _finite_number(witness_pass1_recursive)
        and float(proto_recursive) == float(witness_pass1_recursive)
    )
    if not recursive_same:
        pause_triggers.append("recursive_residual_not_witness_pass1")

    rss_kib = proto_sample.get("peak_rss_kib") \
        if isinstance(proto_sample, dict) else None
    rss_value = int(rss_kib) if _is_int(rss_kib) and rss_kib >= 0 else None
    rss_triggered = rss_value is not None and rss_value > PAUSE_MAX_RSS_KIB
    if rss_triggered:
        pause_triggers.append("rss_above_256000_kib")

    times = _time_values(proto_sample)
    time_value = max(times.values()) if times else None
    time_triggered = time_value is not None and time_value > PAUSE_MAX_TIME_S
    if time_triggered:
        pause_triggers.append("time_above_3200_s")

    ordered_triggers = [name for name in PAUSE_LABELS
                        if name in pause_triggers]

    failures = list(dict.fromkeys(
        witness_issues + prototype_issues + acceptance_issues
        + analytic_issues + balance_issues + points_issues
    ))
    passed = not failures
    if failures:
        decision = "FAILED"
    elif ordered_triggers:
        decision = "PAUSE"
    else:
        decision = "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY"
    pause_required = bool(failures) or bool(ordered_triggers)

    return {
        "schema": "catory-phase5-precision-diagnostic-1024-v1",
        "kind": "prototype-only-vs-archived-scale-witness-diagnostic",
        "authorizes_10m": False,
        "automatic_10m_authorization": False,
        "note": (
            "Diagnostic borné sans calcul ; aucune autorisation automatique "
            "de l'essai 10M. Toute sortie conserve authorizes_10m=false."
        ),
        "planned_guard": {
            "address_space_limit_bytes": EXPECTED_RLIMIT_AS_BYTES,
            "timeout_s": EXPECTED_TIMEOUT_S,
            "vector_count": PROTOTYPE_VECTOR_COUNT,
            "allocated_vector_bytes": ALLOCATED_VECTOR_BYTES,
            "witness_address_space_limit_bytes":
                EXPECTED_WITNESS_RLIMIT_AS_BYTES,
            "note": (
                "Valeurs prévues pour l'intégration ultérieure ny=1024 ; "
                "aucun harnais ni plafond existant n'est modifié ici."
            ),
        },
        "thresholds": {
            "accept_true_residual_le": MAX_TRUE_RESIDUAL,
            "pause_true_residual_gt": PAUSE_TRUE_RESIDUAL,
            "required_single_accept_pass_iterations":
                EXPECTED_PASS_ITERATIONS,
            "analytic_tolerance_le": ANALYTIC_TOLERANCE,
            "normalized_balance_reaction_le": MAX_NORMALIZED_RESIDUAL,
            "pause_peak_rss_kib_gt": PAUSE_MAX_RSS_KIB,
            "pause_time_s_gt": PAUSE_MAX_TIME_S,
        },
        "criteria": {
            "witness_archived": {
                "ok": not witness_issues,
                "issue_count": len(witness_issues),
                "issues": witness_issues[:50],
            },
            "prototype_block": {
                "ok": not prototype_issues,
                "issue_count": len(prototype_issues),
                "issues": prototype_issues[:50],
            },
            "acceptance": {
                "ok": not acceptance_issues,
                "issue_count": len(acceptance_issues),
                "issues": acceptance_issues[:50],
                "residuals": residual_criteria,
            },
            "analytic": analytic_criteria,
            "balance_and_reactions": balance_criteria,
            "points_vs_witness": points_criteria,
            "iterations_vs_witness": iteration_criteria,
            "diagnostic_pause": {
                "true_residual_paired_above_8e-11": paired_above,
                "true_residual_rounded_above_8e-11": rounded_above,
                "single_accept_pass_at_26187": single_accept,
                "recursive_matches_witness_pass1": recursive_same,
                "prototype_recursive_residual": _finite_or_none(
                    proto_recursive),
                "witness_pass1_recursive_residual": _finite_or_none(
                    witness_pass1_recursive),
                "peak_rss_kib": rss_value,
                "rss_above_256000_kib": rss_triggered,
                "time_values_s": times,
                "max_time_s": _finite_or_none(time_value),
                "time_above_3200_s": time_triggered,
            },
        },
        "passed": passed,
        "failures": failures,
        "pause_triggers": ordered_triggers,
        "triggers": ordered_triggers,
        "trigger_labels": [PAUSE_LABELS[name] for name in ordered_triggers],
        "pause_required": pause_required,
        "decision": decision,
    }


def _read_bounded_bytes(path):
    path = Path(path)
    try:
        with open(path, "rb") as stream:
            data = stream.read(REPORT_READ_LIMIT_BYTES + 1)
    except OSError as error:
        raise DiagnosticInputError(f"cannot read {path}: {error}") from error
    if len(data) > REPORT_READ_LIMIT_BYTES:
        raise DiagnosticInputError(f"{path} exceeds bounded size")
    return data


def _read_stdin_bytes():
    data = sys.stdin.buffer.read(REPORT_READ_LIMIT_BYTES + 1)
    if len(data) > REPORT_READ_LIMIT_BYTES:
        raise DiagnosticInputError("stdin prototype block exceeds bounded size")
    return data


def _decode_json_object(data, label):
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError,
            RecursionError) as error:
        raise DiagnosticInputError(f"malformed JSON in {label}: {error}") from error
    if not isinstance(value, dict):
        raise DiagnosticInputError(f"{label} is not a JSON object")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--prototype-block", required=True)
    parser.add_argument("--require-sha256")
    args = parser.parse_args(argv)
    try:
        if args.require_sha256 is not None \
                and args.require_sha256 != HISTORICAL_WITNESS_SHA256:
            raise DiagnosticInputError(
                "--require-sha256 must equal archived witness SHA-256 "
                f"{HISTORICAL_WITNESS_SHA256}")
        # Read the witness bytes once, verify the archived bytes, then decode.
        witness_data = _read_bounded_bytes(args.witness)
        witness_sha = hashlib.sha256(witness_data).hexdigest()
        if witness_sha != HISTORICAL_WITNESS_SHA256:
            raise DiagnosticInputError(
                "witness SHA-256 mismatch with archived witness "
                f"{HISTORICAL_WITNESS_SHA256}")
        witness = _decode_json_object(witness_data, str(args.witness))
        if args.prototype_block == "-":
            prototype_data = _read_stdin_bytes()
            prototype = _decode_json_object(prototype_data,
                                            "stdin prototype block")
        else:
            prototype_data = _read_bounded_bytes(args.prototype_block)
            prototype = _decode_json_object(prototype_data,
                                            str(args.prototype_block))
    except DiagnosticInputError as error:
        message = str(error).encode("ascii", "backslashreplace").decode("ascii")
        print(f"diagnostic_1024: {message}", file=sys.stderr)
        return 2
    result = evaluate_diagnostic(witness, prototype)
    result["inputs"] = {
        "witness_sha256": witness_sha,
        "witness_bytes": len(witness_data),
        "prototype_sha256": hashlib.sha256(prototype_data).hexdigest(),
        "prototype_bytes": len(prototype_data),
        "required_witness_sha256": HISTORICAL_WITNESS_SHA256,
    }
    text = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    sys.stdout.write(text)
    return 0 if result["decision"] == "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY" else 1


if __name__ == "__main__":
    sys.exit(main())
