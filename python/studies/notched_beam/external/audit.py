"""Lightweight offline audit kit for the notched-beam external validation.

The kit never downloads the experimental archive, never starts a solver and
never redistributes experimental samples.  It reuses the study modules
(``extract.py``, ``comparison.py`` and ``peak_fit``) to authenticate local SI
records, audit simulated histories and verify calibration reports.

Units are SI throughout: N, m, s, J, J/m^2 and m for Gc and internal length.
Inputs that do not satisfy the schema, specimen roles, pinned archive
fingerprint or calibration protocol are refused with exit code 2 and a
diagnostic on stderr.  A valid audit whose numerical checks fail, or a
verified calibration report with an explicitly failed control, returns exit
code 1 with a JSON report on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
PYTHON_ROOT = STUDY.parent.parent
for _path in (STUDY, PYTHON_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from comparison import (  # noqa: E402
    GRID_POINTS,
    ROLE_CATEGORIES,
    _validate_history,
    _validate_record,
    compare,
)
from extract import SHA256, SPECIMENS, extract  # noqa: E402
from peak_fit import fit as fit_peak, summarize  # noqa: E402
import catory  # noqa: E402
from mesh_writer import write_mesh  # noqa: E402

GEOMETRY_FIELDS = (
    "length", "height", "span", "thickness", "notch_width", "notch_depth")
EXPECTED_ORDER = (
    ("Ep134", "calibration"),
    ("Ep235", "same_size_check"),
    ("Ep121", "size_transfer_check"),
)
SOLVED_REQUIRED_FIELDS = (
    "predicted_peak_N", "observed_peak_N", "observed_cmod_at_peak_m",
    "predicted_cmod_at_peak_m", "common_cmod_m",
    "observed_peak_in_domain", "peak_at_boundary", "metrics",
)
FAILED_ALLOWED_FIELDS = {
    "specimen", "role", "method", "solved", "failure",
}
DOMAIN_POSITIONS = {
    "interior", "lower_boundary", "upper_boundary",
    "outside_below", "outside_above",
}

# Protocol of the external reference and of the fitted load path.
PROTOCOL_H_M = 0.01
PROTOCOL_WIDTH_M = 0.02
PROTOCOL_STEPS = 20
REFERENCE_GC_J_M2 = 100.0
REFERENCE_TRAVEL_M = 1e-4
PROTOCOL_ELL_M = 0.01
PROTOCOL_ETA = 1e-5
PROTOCOL_PAD_N = 1e-9
PROTOCOL_GAP_M = 1e-12

FORCE_BALANCE_ABS_TOL_N = 1e-5
FORCE_BALANCE_REL_TOL = 1e-9
WORK_ABS_TOL_J = 1e-9
ENERGY_IDENTITY_ABS_TOL_J = 1e-9
FRACTURE_ABS_TOL_J = 1e-9
ENERGY_REL_TOL = 1e-9
DAMAGE_TOL = 1e-12
ELASTIC_REL_TOL = 1e-8
ELASTIC_ABS_TOL_J = 1e-12
# Accepted relative residual tolerances from plane/src/at2_spectral.blood:
# final mechanical residual <= 1e-10, independently recomputed damage KKT
# residual <= 1e-9.
MECHANICAL_RESIDUAL_TOL = 1e-10
DAMAGE_RESIDUAL_TOL = 1e-9
# Relative energy residual r_i = |work - elastic - fracture| /
# (elastic + fracture).  Before the sampled peak the response is smooth and
# the protocol histories stay below 0.07 %; on 20-step histories the known
# discrete trapezoidal discrepancy after the localization jump reaches about
# 3.3 % for Ep134/Ep235 and 4.94 % for Ep121.  These are
# empirical thresholds specific to these histories, not a universal scaling
# detector: a +2 % load (x1.02) passes and can bias Gc by about -3.88 %
# (1/1.02^2 - 1), while x1.1 is refused with about 0.65 % before peak and
# ~11 % globally.
PRE_PEAK_GAP_RATIO_MAX = 1e-3
GLOBAL_GAP_RATIO_MAX = 5e-2

# SHA-256 of the canonical SI fields produced by extract.extract() from the
# pinned Zenodo archive (specimen, role, archive_sha256, geometry_m, columns
# and samples).  These are integrity fingerprints, not redistributed data.
RECORD_DIGESTS = {
    "Ep134": "c5a6f1846ad5b9693584eff5403e1d3da4964a9277b2c7c3eee3421f9dc9a6ac",
    "Ep235": "9aae4f1113a0c3035dbaccb8828910c00eaac33eae106cb8b962e9851800eceb",
    "Ep121": "515cdefe2a9b3b52dc3562d2d41237836a01721fd6c8e7f24bc1625c402fc5fc",
}

SI_UNITS = {
    "force": "N",
    "travel": "m",
    "cmod": "m",
    "time": "s",
    "geometry": "m",
    "energy": "J",
    "gap": "J",
    "fracture_energy": "J/m^2",
    "internal_length": "m",
    "damage": "1",
    "gap_ratio": "1",
    "residual": "N",
    "bias": "N",
    "rms": "N",
}


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _close(first, second, abs_tol, rel_tol=0.0):
    scale = max(abs(first), abs(second))
    return abs(first - second) <= max(abs_tol, rel_tol * scale)


def _same_measure(first, second):
    return _close(first, second, 1e-12, 1e-9)


def _energy_tolerance(*values):
    scale = max((abs(value) for value in values), default=0.0)
    return max(ENERGY_IDENTITY_ABS_TOL_J, ENERGY_REL_TOL * max(1.0, scale))


_MESH_CACHE = {}


def expected_mesh(geometry, h, platen_width):
    """Deterministically reconstruct the protocol T3 mesh without a solver."""
    if not isinstance(geometry, dict):
        raise ValueError("geometry must be a dict for mesh reconstruction")
    values = []
    for key in ("length", "height", "span", "notch_width", "notch_depth"):
        if key not in geometry:
            raise ValueError(f"geometry missing field for mesh: {key}")
        values.append(_finite(geometry[key], f"geometry[{key}]"))
    h_value = _finite(h, "h")
    width = _finite(platen_width, "platen_width")
    key = (tuple(values), h_value, width)
    if key not in _MESH_CACHE:
        length, height, span, notch_width, notch_depth = values
        try:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "beam.msh"
                write_mesh(
                    path, h=h_value, length=length, height=height, span=span,
                    notch_width=notch_width, notch_depth=notch_depth,
                    platen_width=width)
                mesh, _ = catory.read_gmsh(path)
        except Exception as exc:
            raise ValueError(
                "cannot reconstruct deterministic protocol mesh") from exc
        points = [list(point) for point in mesh.points]
        cells = [list(cell) for cell in mesh.cells]
        _MESH_CACHE[key] = (points, cells)
    points, cells = _MESH_CACHE[key]
    return [list(point) for point in points], [list(cell) for cell in cells]


def _expected_figures(specimen):
    role, length, height, span, thickness, depth, count = SPECIMENS[specimen]
    geometry = {
        "length": length / 1000.0,
        "height": height / 1000.0,
        "span": span / 1000.0,
        "thickness": thickness / 1000.0,
        "notch_width": 0.002,
        "notch_depth": depth / 1000.0,
    }
    return role, geometry, count


def record_digest(record):
    """Canonical SHA-256 fingerprint of the extracted SI record fields."""
    key = {
        name: record[name] for name in (
            "source", "archive_sha256", "member", "specimen", "role",
            "self_weight_corrected", "geometry_m", "nominal_dimensions",
            "columns", "samples")
    }
    raw = json.dumps(
        key, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_record(record, *, archive=None, digests=None):
    """Authenticate one extracted SI record against the pinned archive."""
    metadata, force, travel, cmod, time = _validate_record(record)
    specimen = metadata["specimen"]
    if specimen not in SPECIMENS:
        raise ValueError(f"unsupported specimen: {specimen!r}")
    expected_role, expected_geometry, expected_count = _expected_figures(
        specimen)
    if metadata["role"] != expected_role:
        raise ValueError(
            f"specimen {specimen} must have role {expected_role!r}, "
            f"got {metadata['role']!r}")
    if metadata["archive_sha256"] != SHA256:
        raise ValueError("record archive_sha256 does not match the "
                         "published Zenodo archive fingerprint")
    for key in GEOMETRY_FIELDS:
        actual = metadata["geometry_m"][key]
        expected = expected_geometry[key]
        if not _close(actual, expected, 0.0, 1e-12):
            raise ValueError(
                f"geometry {key} of {specimen} does not match the "
                "extracted geometry")
    if len(record["samples"]) != expected_count:
        raise ValueError(
            f"specimen {specimen} must contain {expected_count} "
            "acquisitions")
    digest = record_digest(record)
    expected_digests = RECORD_DIGESTS if digests is None else digests
    expected_digest = expected_digests.get(specimen)
    if expected_digest is None or digest != expected_digest:
        raise ValueError(
            "record samples do not match the pinned extract fingerprint")
    if archive is not None:
        try:
            extracted = extract(Path(archive), specimen)
        except Exception as exc:
            raise ValueError(
                "cannot authenticate record from the pinned archive") from exc
        if (record_digest(extracted) != expected_digest
                or record_digest(extracted) != digest):
            raise ValueError(
                "record differs from extract on the pinned archive")
    category, _ = ROLE_CATEGORIES[expected_role]
    return {
        "specimen": specimen,
        "role": expected_role,
        "role_category": category,
        "source": metadata["source"],
        "archive_sha256": SHA256,
        "record_sha256": digest,
        "member": metadata["member"],
        "self_weight_corrected": False,
        "nominal_dimensions": list(metadata["nominal_dimensions"]),
        "columns": list(metadata["columns"]),
        "geometry_m": expected_geometry,
        "sample_count": expected_count,
        "units": dict(SI_UNITS),
    }


def _validate_point_list(points):
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("points must be a non-empty list")
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            raise ValueError(
                f"point {index} must contain two finite coordinates")
        _finite(point[0], f"point {index} x")
        _finite(point[1], f"point {index} y")


def _validate_cells(cells, node_count):
    if not isinstance(cells, (list, tuple)) or not cells:
        raise ValueError("cells must be a non-empty list")
    for cell_index, cell in enumerate(cells):
        if (not isinstance(cell, (list, tuple)) or len(cell) != 3
                or any(isinstance(i, bool) or not isinstance(i, int)
                       for i in cell)):
            raise ValueError(f"cell {cell_index} must contain three indices")
        if len(set(cell)) != 3 or not all(
                0 <= i < node_count for i in cell):
            raise ValueError(f"cell {cell_index} has invalid node indices")


def _validate_damage(damage, node_count, previous, label):
    if not isinstance(damage, (list, tuple)):
        raise ValueError(f"{label} must be a list of nodal values")
    if len(damage) != node_count:
        raise ValueError(f"{label} length does not match mesh points")
    current = []
    valid = True
    for index, value in enumerate(damage):
        number = _finite(value, f"{label}[{index}]")
        if number < 0.0 or number > 1.0:
            valid = False
        if number + DAMAGE_TOL < previous[index]:
            valid = False
        current.append(number)
    return current, valid


def fracture_energy(case, damage):
    """T3 AT2 surface energy with edge-midpoint quadrature, SI units."""
    at2 = case.get("at2")
    if not isinstance(at2, (list, tuple)) or len(at2) != 3:
        raise ValueError("at2 must contain [Gc, ell, eta]")
    gc = _finite(at2[0], "at2[0]")
    ell = _finite(at2[1], "at2[1]")
    eta = _finite(at2[2], "at2[2]")
    if gc <= 0.0 or ell <= 0.0 or eta <= 0.0:
        raise ValueError("at2 parameters must be finite and positive")
    geometry = case.get("geometry_m")
    if not isinstance(geometry, dict):
        raise ValueError("geometry_m must be a dict")
    thickness = _finite(geometry.get("thickness"), "geometry_m[thickness]")
    if thickness <= 0.0:
        raise ValueError("geometry_m[thickness] must be positive")
    points = case.get("points")
    cells = case.get("cells")
    _validate_point_list(points)
    _validate_cells(cells, len(points))
    if len(damage) != len(points):
        raise ValueError("damage length does not match mesh points")
    if not any(damage):
        return 0.0
    terms = []
    for cell_index, cell in enumerate(cells):
        a, b, c = cell
        if damage[a] == 0.0 and damage[b] == 0.0 and damage[c] == 0.0:
            continue
        px, py = float(points[a][0]), float(points[a][1])
        qx, qy = float(points[b][0]), float(points[b][1])
        rx, ry = float(points[c][0]), float(points[c][1])
        bx, by = qx - px, qy - py
        cx, cy = rx - px, ry - py
        det = bx * cy - by * cx
        if det == 0.0 or not math.isfinite(det):
            raise ValueError(f"cell {cell_index} is degenerate")
        da, db, dc = damage[a], damage[b], damage[c]
        dx = ((db - da) * cy - (dc - da) * by) / det
        dy = ((dc - da) * bx - (db - da) * cx) / det
        mean_square = ((da + db) ** 2 + (db + dc) ** 2
                       + (dc + da) ** 2) / 12.0
        terms.append(
            abs(det) / 2.0 * (mean_square / ell + ell * (dx * dx + dy * dy)))
    result = math.fsum(terms) * thickness * gc / 2.0
    if not math.isfinite(result):
        raise ValueError("integrated fracture energy is not finite")
    return result


def _visible_energy_balance(report):
    balance = report["energy_balance"]
    return {
        "max_abs_gap_J": balance["max_abs_gap_J"],
        "max_gap_ratio": balance["max_gap_ratio"],
        "max_pre_peak_gap_ratio": balance["max_pre_peak_gap_ratio"],
        "pre_peak_steps": balance["pre_peak_steps"],
        "criteria": balance["criteria"],
        "checks": {
            name: report["checks"][name] for name in (
                "energy_gap_before_peak", "energy_gap_global")
        },
    }


def _require_reference_passed(reference_report):
    if not reference_report["passed"]:
        failed = [
            name for name, value in reference_report["checks"].items()
            if not value["ok"]]
        raise ValueError(
            f"Ep134 reference failed audit checks: {failed}")


def fit_case(record, reference, *, archive=None, digests=None):
    """Recompute the Ep134-only one-parameter scaling without a solver."""
    reference_report = audit_reference(
        record, reference, archive=archive, digests=digests)
    _require_reference_passed(reference_report)
    record_summary = validate_record(record, digests=digests)
    if record_summary["specimen"] != "Ep134":
        raise ValueError("the peak fit is restricted to Ep134")
    protocol = _validate_reference_protocol(reference, record_summary)
    parameters = _fit_parameters(record, reference)
    return {
        "specimen": "Ep134",
        "role": "calibration",
        "role_category": "calibration",
        "archive_sha256": record_summary["archive_sha256"],
        "parameters": parameters,
        "reference_protocol": protocol,
        "reference_checks": reference_report["checks"],
        "reference_energy_balance": _visible_energy_balance(
            reference_report),
        "units": {
            "scale": "1",
            "gc_J_m2": "J/m^2",
            "travel_m": "m",
        },
        "scaling": {
            "reference_gc_J_m2": REFERENCE_GC_J_M2,
            "reference_travel_m": REFERENCE_TRAVEL_M,
            "gc_scales_as_scale_squared": True,
            "travel_scales_as_scale": True,
            "fit_uses_only_Ep134_measured_peak": True,
        },
        "limitations": [
            "Ep134 is the calibration specimen; Ep235 and Ep121 are never "
            "used to fit parameters.",
            "All measured peaks were inspected before assigning roles; this "
            "is not a blind validation.",
            "The effective Gc depends on mesh, load grid, boundary "
            "conditions and assumed internal length.",
        ],
    }


def _fit_parameters(record, reference):
    try:
        parameters = fit_peak(record, reference)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError(f"invalid calibration fit: {exc}") from exc
    if not isinstance(parameters, dict):
        raise ValueError("calibration fit did not return parameters")
    for key in ("scale", "gc_J_m2", "travel_m"):
        value = _finite(parameters.get(key), f"parameters[{key}]")
        if value <= 0.0:
            raise ValueError(f"parameter {key} must be positive")
    return parameters


def _check_case_protocol(case, record_summary, *, expected_gc, expected_travel,
                          allow_short, reference_mode=False):
    if not isinstance(case, dict):
        raise ValueError("simulation case must be a dict")
    required = (
        "specimen", "role", "geometry_m", "at2", "spectral",
        "bilateral_loading", "requested_width_m", "driven_span_m",
        "driven_nodes", "platen_nodes", "points", "cells", "history",
        "method", "h_m", "peak_at_boundary",
    )
    for field in required:
        if field not in case:
            raise ValueError(f"simulation case missing field: {field}")
    if case["specimen"] != record_summary["specimen"]:
        raise ValueError("simulation specimen does not match record specimen")
    if case["role"] != record_summary["role"]:
        raise ValueError("simulation role does not match record role")
    geometry = case["geometry_m"]
    if not isinstance(geometry, dict):
        raise ValueError("simulation geometry_m must be a dict")
    for key in GEOMETRY_FIELDS:
        if key not in geometry:
            raise ValueError(f"simulation geometry_m missing field: {key}")
        actual = _finite(geometry[key], f"geometry_m[{key}]")
        if not _close(actual, record_summary["geometry_m"][key],
                      0.0, 1e-12):
            raise ValueError(
                "simulation geometry does not match the extracted record")
    h_value = _finite(case["h_m"], "h_m")
    if not _close(h_value, PROTOCOL_H_M, 0.0, 1e-12):
        raise ValueError(
            f"simulation mesh size h_m must be {PROTOCOL_H_M}")
    if case["spectral"] is not True:
        raise ValueError("simulation must use the spectral AT2 model")
    if case["bilateral_loading"] is not False:
        raise ValueError(
            "simulation must use the unilateral aligned platen")
    requested = _finite(case["requested_width_m"], "requested_width_m")
    span = _finite(case["driven_span_m"], "driven_span_m")
    if not (_close(requested, PROTOCOL_WIDTH_M, 0.0, 1e-12)
            and _close(span, PROTOCOL_WIDTH_M, 0.0, 1e-12)
            and _close(requested, span, 0.0, 1e-12)):
        raise ValueError(
            f"platen must be aligned at the {PROTOCOL_WIDTH_M} m width")
    method = case["method"]
    if method not in ("direct", "pcg"):
        raise ValueError("simulation method must be 'direct' or 'pcg'")
    at2 = case["at2"]
    if not isinstance(at2, (list, tuple)) or len(at2) != 3:
        raise ValueError("at2 must contain [Gc, ell, eta]")
    gc = _finite(at2[0], "at2[0]")
    ell = _finite(at2[1], "at2[1]")
    eta = _finite(at2[2], "at2[2]")
    if not _close(gc, expected_gc, 0.0, 1e-12):
        raise ValueError(
            f"at2 Gc {gc!r} does not match the Ep134 calibration value "
            f"{expected_gc!r}")
    if not (_close(ell, PROTOCOL_ELL_M, 0.0, 1e-12)
            and _close(eta, PROTOCOL_ETA, 0.0, 1e-12)):
        raise ValueError("at2 ell or eta does not match the fixed protocol")
    points = case["points"]
    _validate_point_list(points)
    _validate_cells(case["cells"], len(points))
    expected_points, expected_cells = expected_mesh(
        record_summary["geometry_m"], h_value, requested)
    if len(points) != len(expected_points) or any(
            tuple(float(value) for value in point) != tuple(expected)
            for point, expected in zip(points, expected_points)):
        raise ValueError(
            "mesh points do not match deterministic reconstruction from "
            "protocol geometry")
    if len(case["cells"]) != len(expected_cells) or any(
            tuple(cell) != tuple(expected)
            for cell, expected in zip(case["cells"], expected_cells)):
        raise ValueError(
            "mesh cells do not match deterministic reconstruction from "
            "protocol geometry")
    height = record_summary["geometry_m"]["height"]
    expected_platen = [
        i for i, (x, y) in enumerate(expected_points)
        if y == height and abs(x) <= requested / 2.0]
    platen = case["platen_nodes"]
    if (not isinstance(platen, (list, tuple)) or not platen
            or any(isinstance(i, bool) or not isinstance(i, int)
                   for i in platen)
            or len(set(platen)) != len(platen)
            or not all(0 <= i < len(points) for i in platen)):
        raise ValueError("platen_nodes must be non-empty unique mesh indices")
    if list(platen) != expected_platen:
        raise ValueError(
            "platen_nodes do not match deterministic aligned platen nodes")
    driven = case["driven_nodes"]
    if isinstance(driven, bool) or driven != len(platen):
        raise ValueError("driven_nodes must match platen_nodes")
    history = case["history"]
    if not isinstance(history, (list, tuple)) or len(history) < 2:
        raise ValueError("history must contain at least two points")
    forced, _, _ = _validate_history(history)
    flag = case["peak_at_boundary"]
    if not isinstance(flag, bool):
        raise ValueError("peak_at_boundary must be a boolean")
    peak_index = max(range(len(forced)), key=lambda i: forced[i])
    computed_boundary = peak_index in (0, len(forced) - 1)
    if flag is not computed_boundary:
        raise ValueError(
            "peak_at_boundary does not match the full-series history peak")
    count = len(history)
    if count > PROTOCOL_STEPS:
        raise ValueError(
            f"history cannot exceed {PROTOCOL_STEPS} protocol steps")
    if count != PROTOCOL_STEPS and not allow_short:
        raise ValueError(
            f"complete history requires {PROTOCOL_STEPS} steps")
    nominal = expected_travel / PROTOCOL_STEPS
    unilateral_ok = True
    for index, row in enumerate(history):
        label = f"history[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be a dict")
        travel = _finite(row.get("travel_m"), f"{label} travel_m")
        expected_position = (index + 1) * nominal
        if not _close(travel, expected_position, 1e-15, 1e-9):
            raise ValueError(
                f"{label} travel_m does not match the uniform protocol grid")
        for field in ("pad_gap_m", "pad_compression_N", "tensile_pad_N"):
            if field not in row:
                raise ValueError(f"{label} missing field: {field}")
        gaps = row["pad_gap_m"]
        pressures = row["pad_compression_N"]
        if (not isinstance(gaps, (list, tuple)) or not isinstance(
                pressures, (list, tuple))
                or len(gaps) != len(platen)
                or len(pressures) != len(platen)):
            raise ValueError(
                f"{label} platen arrays must match platen_nodes length")
        force = _finite(row["force_N"], f"{label} force_N")
        tensile = _finite(row["tensile_pad_N"], f"{label} tensile_pad_N")
        force_tol = max(
            FORCE_BALANCE_ABS_TOL_N,
            FORCE_BALANCE_REL_TOL * max(1.0, abs(force)))
        if tensile < 0.0 or tensile > force_tol:
            unilateral_ok = False
        pressure_sum = []
        for value in pressures:
            pressure = _finite(value, f"{label} pad_compression_N")
            if pressure < 0.0:
                raise ValueError(
                    f"{label} pad compression must be non-negative")
            pressure_sum.append(pressure)
        gap_values = []
        for value in gaps:
            gap = _finite(value, f"{label} pad_gap_m")
            if gap < 0.0:
                raise ValueError(f"{label} pad gap must be non-negative")
            gap_values.append(gap)
        if abs(math.fsum(pressure_sum) - force) > force_tol:
            unilateral_ok = False
        for pressure, gap in zip(pressure_sum, gap_values):
            if pressure > force_tol and gap > PROTOCOL_GAP_M:
                unilateral_ok = False
            if gap > PROTOCOL_GAP_M and pressure > force_tol:
                unilateral_ok = False
    complete = count == PROTOCOL_STEPS
    if reference_mode:
        scope = "reference_protocol"
    elif record_summary["specimen"] == "Ep121" and not complete:
        scope = "Ep121_short_partial"
    elif not complete:
        scope = "short_partial"
    else:
        scope = "full"
    return {
        "h_m": PROTOCOL_H_M,
        "spectral": True,
        "bilateral_loading": False,
        "requested_width_m": PROTOCOL_WIDTH_M,
        "driven_span_m": PROTOCOL_WIDTH_M,
        "platen_nodes_count": len(platen),
        "mesh_nodes": len(points),
        "mesh_cells": len(case["cells"]),
        "mesh_matches_reconstruction": True,
        "at2": [gc, ell, eta],
        "expected_gc_J_m2": expected_gc,
        "expected_final_travel_m": expected_travel,
        "peak_index": peak_index,
        "peak_at_boundary": computed_boundary,
        "steps": count,
        "nominal_increment_m": nominal,
        "final_travel_m": count * nominal,
        "complete_control": complete,
        "short_run": not complete,
        "run_scope": scope,
        "cannot_replace_full_control": not complete,
        "unilateral_ok": unilateral_ok,
        "unilateral_tolerances": {
            "force_N": FORCE_BALANCE_ABS_TOL_N,
            "pressure_N": FORCE_BALANCE_ABS_TOL_N,
            "gap_m": PROTOCOL_GAP_M,
            "tensile_pad_N": FORCE_BALANCE_ABS_TOL_N,
        },
    }


def _validate_reference_protocol(reference, ep134_summary):
    if ep134_summary["specimen"] != "Ep134":
        raise ValueError("the reference protocol is restricted to Ep134")
    info = _check_case_protocol(
        reference, ep134_summary, expected_gc=REFERENCE_GC_J_M2,
        expected_travel=REFERENCE_TRAVEL_M, allow_short=False,
        reference_mode=True)
    return info


def _comparison_summary(comparison):
    """Strip interpolated experimental and simulated series from outputs."""
    return {
        "specimen": comparison["specimen"],
        "role": comparison["role"],
        "role_category": comparison["role_category"],
        "role_note": comparison["role_note"],
        "record_metadata": comparison["record_metadata"],
        "units": comparison["units"],
        "method": comparison["method"],
        "series_coverage_cmod_m": comparison["series_coverage_cmod_m"],
        "series": comparison["series"],
        "domain": comparison["domain"],
        "grid": {
            "points": comparison["grid"]["points"],
            "evaluated_points": comparison["grid"]["evaluated_points"],
            "step_m": comparison["grid"]["step_m"],
        },
        "metrics": comparison["metrics"],
        "peaks": comparison["peaks"],
        "limitations": comparison["limitations"],
        "interpolated_series_omitted": True,
    }


def audit_history(case, record, *, reference=None, calibration_record=None,
                  reference_mode=False, archive=None, digests=None,
                  _reference_verified=False):
    """Audit one simulated history against a record and Ep134 calibration."""
    record_summary = validate_record(record, archive=archive, digests=digests)
    if reference_mode:
        if reference is None:
            reference = case
        protocol = _validate_reference_protocol(reference, record_summary)
        expected_gc = REFERENCE_GC_J_M2
        expected_travel = REFERENCE_TRAVEL_M
        calibration_info = {
            "mode": "reference_protocol",
            "specimen": "Ep134",
            "parameters": {
                "scale": 1.0,
                "gc_J_m2": REFERENCE_GC_J_M2,
                "travel_m": REFERENCE_TRAVEL_M,
            },
        }
    else:
        if reference is None:
            raise ValueError(
                "history audit requires the Ep134 calibration reference case")
        if calibration_record is None:
            if record_summary["specimen"] != "Ep134":
                raise ValueError(
                    "control history requires the Ep134 calibration record")
            calibration_record = record
        if not _reference_verified:
            reference_report = audit_reference(
                calibration_record, reference, archive=archive,
                digests=digests)
            _require_reference_passed(reference_report)
        cal_summary = validate_record(
            calibration_record, digests=digests)
        if cal_summary["specimen"] != "Ep134":
            raise ValueError("calibration record must be Ep134")
        _validate_reference_protocol(reference, cal_summary)
        parameters = _fit_parameters(calibration_record, reference)
        expected_gc = parameters["gc_J_m2"]
        expected_travel = parameters["travel_m"]
        calibration_info = {
            "mode": "Ep134_recomputed",
            "specimen": "Ep134",
            "parameters": parameters,
        }
    protocol = _check_case_protocol(
        case, record_summary, expected_gc=expected_gc,
        expected_travel=expected_travel,
        allow_short=(record_summary["specimen"] == "Ep121"),
        reference_mode=reference_mode)
    history = case["history"]
    forced, cmod, travel = _validate_history(history)
    node_count = len(case["points"])
    previous_damage = [0.0] * node_count
    previous_travel = 0.0
    previous_force = 0.0
    work = 0.0
    max_force_imbalance = 0.0
    max_declared_imbalance_error = 0.0
    max_work_error = 0.0
    max_fracture_error = 0.0
    max_gap_identity_error = 0.0
    max_elastic_error = 0.0
    max_elastic_relative = 0.0
    max_abs_gap = 0.0
    max_gap_ratio = 0.0
    max_pre_peak_gap_ratio = 0.0
    pre_peak_steps = 0
    gap_ratio_defined = False
    force_balance_ok = True
    declared_imbalance_ok = True
    work_ok = True
    fracture_ok = True
    gap_identity_ok = True
    damage_ok = True
    elastic_ok = True
    residual_ok = True
    max_mechanical_residual = 0.0
    max_damage_residual = 0.0
    peak_index = protocol["peak_index"]
    gaps = []

    for index, row in enumerate(history):
        label = f"history[{index}]"
        for field in ("left_N", "right_N", "work_trapezoid_J",
                      "elastic_J", "fracture_J", "work_gap_J", "damage",
                      "mechanical_residual", "damage_residual"):
            if field not in row:
                raise ValueError(f"{label} missing field: {field}")
        left = _finite(row["left_N"], f"{label} left_N")
        right = _finite(row["right_N"], f"{label} right_N")
        force = forced[index]
        current_travel = travel[index]
        if current_travel <= previous_travel:
            raise ValueError("history travel_m must increase strictly")
        elastic = _finite(row["elastic_J"], f"{label} elastic_J")
        fracture_declared = _finite(
            row["fracture_J"], f"{label} fracture_J")
        work_declared = _finite(
            row["work_trapezoid_J"], f"{label} work_trapezoid_J")
        gap_declared = _finite(row["work_gap_J"], f"{label} work_gap_J")
        mechanical_residual = _finite(
            row["mechanical_residual"], f"{label} mechanical_residual")
        damage_residual = _finite(
            row["damage_residual"], f"{label} damage_residual")
        if elastic < 0.0 or fracture_declared < 0.0 or work_declared < 0.0:
            raise ValueError(f"{label} energies must be non-negative")
        if (mechanical_residual < 0.0
                or mechanical_residual > MECHANICAL_RESIDUAL_TOL
                or damage_residual < 0.0
                or damage_residual > DAMAGE_RESIDUAL_TOL):
            residual_ok = False
        max_mechanical_residual = max(
            max_mechanical_residual, mechanical_residual)
        max_damage_residual = max(max_damage_residual, damage_residual)

        imbalance = math.fsum((left, right, -force))
        imbalance_tol = max(
            FORCE_BALANCE_ABS_TOL_N,
            FORCE_BALANCE_REL_TOL * max(abs(left), abs(right), abs(force)))
        max_force_imbalance = max(max_force_imbalance, abs(imbalance))
        if abs(imbalance) > imbalance_tol:
            force_balance_ok = False
        if "force_imbalance_N" in row:
            declared = _finite(
                row["force_imbalance_N"], f"{label} force_imbalance_N")
            discrepancy = abs(declared - imbalance)
            max_declared_imbalance_error = max(
                max_declared_imbalance_error, discrepancy)
            if discrepancy > imbalance_tol:
                declared_imbalance_ok = False

        damage, damage_step_ok = _validate_damage(
            row["damage"], node_count, previous_damage, f"{label} damage")
        damage_ok = damage_ok and damage_step_ok
        previous_damage = damage

        work += ((current_travel - previous_travel)
                 * (force + previous_force) / 2.0)
        work_error = abs(work_declared - work)
        max_work_error = max(max_work_error, work_error)
        if not _close(work_declared, work,
                      _energy_tolerance(work_declared, work)):
            work_ok = False

        if damage_step_ok:
            fracture = fracture_energy(case, damage)
        else:
            fracture = fracture_energy(
                case, [min(1.0, max(0.0, d)) for d in damage])
        fracture_error = abs(fracture_declared - fracture)
        max_fracture_error = max(max_fracture_error, fracture_error)
        if not _close(fracture_declared, fracture,
                      _energy_tolerance(fracture_declared, fracture)):
            fracture_ok = False

        expected_elastic = force * current_travel / 2.0
        elastic_error = abs(elastic - expected_elastic)
        max_elastic_error = max(max_elastic_error, elastic_error)
        relative = (elastic_error / abs(expected_elastic)
                    if expected_elastic != 0.0 else elastic_error)
        max_elastic_relative = max(max_elastic_relative, relative)
        if elastic_error > max(
                ELASTIC_ABS_TOL_J, ELASTIC_REL_TOL * abs(expected_elastic)):
            elastic_ok = False

        computed_gap = math.fsum((work, -elastic, -fracture))
        gap_error = abs(gap_declared - computed_gap)
        max_gap_identity_error = max(max_gap_identity_error, gap_error)
        if not _close(gap_declared, computed_gap,
                      _energy_tolerance(work, elastic, fracture)):
            gap_identity_ok = False
        max_abs_gap = max(max_abs_gap, abs(computed_gap))
        stored = elastic + fracture
        ratio = (abs(computed_gap) / stored if stored > 0.0
                 else (0.0 if computed_gap == 0.0 else math.inf))
        if not math.isfinite(ratio):
            raise ValueError(f"{label} stored energy is not positive")
        max_gap_ratio = max(max_gap_ratio, ratio)
        gap_ratio_defined = True
        if index < peak_index:
            pre_peak_steps += 1
            max_pre_peak_gap_ratio = max(max_pre_peak_gap_ratio, ratio)
        gaps.append({
            "step": index + 1,
            "stored_J": stored,
            "gap_J": computed_gap,
            "gap_ratio": (abs(computed_gap) / stored
                          if stored > 0.0 else None),
        })
        if not all(math.isfinite(value) for value in (
                work, fracture, computed_gap, stored)):
            raise ValueError(f"{label} energy values are not finite")
        previous_travel = current_travel
        previous_force = force

    comparison = compare(record, history)
    pre_peak_ok = max_pre_peak_gap_ratio <= PRE_PEAK_GAP_RATIO_MAX
    global_gap_ok = max_gap_ratio <= GLOBAL_GAP_RATIO_MAX
    energy_criteria = {
        "relative_gap_definition":
            "|work_trapezoid_J - elastic_J - fracture_J| / "
            "(elastic_J + fracture_J)",
        "before_peak_max": PRE_PEAK_GAP_RATIO_MAX,
        "global_max": GLOBAL_GAP_RATIO_MAX,
        "before_peak_scope":
            "steps strictly before the first full-series force maximum",
        "basis":
            "empirical thresholds specific to these protocol histories: "
            "observed pre-peak relative gap below 0.07 %; on 20-step "
            "histories the global discrepancy near the damage jump is about "
            "3.3 % for Ep134/Ep235 and 4.94 % for Ep121, relative to the "
            "elastic plus fracture energy; a +2 % load (x1.02) can pass "
            "and bias Gc by about -3.88 % (1/1.02^2 - 1), while x1.1 is "
            "refused with about 0.65 % before peak; they do not guarantee "
            "detection of every load rescaling",
        "empirical": True,
        "guarantees_all_scaling_detection": False,
    }
    checks = {
        "force_balance": {
            "ok": force_balance_ok,
            "max_abs_imbalance_N": max_force_imbalance,
            "absolute_tolerance_N": FORCE_BALANCE_ABS_TOL_N,
            "relative_tolerance": FORCE_BALANCE_REL_TOL,
        },
        "declared_force_imbalance": {
            "ok": declared_imbalance_ok,
            "max_abs_discrepancy_N": max_declared_imbalance_error,
        },
        "damage_bounds_and_irreversibility": {
            "ok": damage_ok,
            "tolerance": DAMAGE_TOL,
        },
        "trapezoidal_work_recurrence": {
            "ok": work_ok,
            "max_abs_error_J": max_work_error,
        },
        "fracture_energy_quadrature": {
            "ok": fracture_ok,
            "max_abs_error_J": max_fracture_error,
        },
        "elastic_energy_half_force_travel": {
            "ok": elastic_ok,
            "max_abs_error_J": max_elastic_error,
            "max_relative_error": max_elastic_relative,
            "absolute_tolerance_J": ELASTIC_ABS_TOL_J,
            "relative_tolerance": ELASTIC_REL_TOL,
        },
        "work_gap_identity": {
            "ok": gap_identity_ok,
            "max_abs_error_J": max_gap_identity_error,
        },
        "unilateral_platen": {
            "ok": protocol["unilateral_ok"],
            "tolerances": protocol["unilateral_tolerances"],
        },
        "energy_gap_before_peak": {
            "ok": pre_peak_ok,
            "max_relative_gap": max_pre_peak_gap_ratio,
            "criterion_max": PRE_PEAK_GAP_RATIO_MAX,
            "steps": pre_peak_steps,
        },
        "energy_gap_global": {
            "ok": global_gap_ok,
            "max_relative_gap": max_gap_ratio,
            "criterion_max": GLOBAL_GAP_RATIO_MAX,
        },
        "declared_solver_residuals": {
            "ok": residual_ok,
            "max_mechanical_residual": max_mechanical_residual,
            "max_damage_residual": max_damage_residual,
            "mechanical_tolerance": MECHANICAL_RESIDUAL_TOL,
            "damage_tolerance": DAMAGE_RESIDUAL_TOL,
            "definition":
                "declared accepted relative residuals; mechanical <= 1e-10 "
                "and damage KKT <= 1e-9 per plane/src/at2_spectral.blood; "
                "not independently recomputed by this offline kit",
        },
    }
    passed = all(item["ok"] for item in checks.values())
    limitations = [
        "Only force_N versus cmod_m on the common increasing-crossing "
        "CMOD domain is compared; nothing is extrapolated outside it.",
        "Full interpolated experimental and simulated series stay in local "
        "comparison files and are omitted from this shareable report.",
        "Peak values are full-series maxima. Relative peak error compares "
        "those maxima when the simulated peak is interior, even if the "
        "observed peak lies outside the common domain used by the "
        "interpolated residual metrics.",
        "A short history restricts the common domain and cannot validate "
        "the experimental peak or post-peak response.",
        "The stored cmod_m and nodal damage fields are audited for schema, "
        "energy quadrature and comparison; nodal displacements are not "
        "stored, so the opening cannot be independently recomputed here.",
        "The work-minus-energy gap is reported with explicit relative "
        "criteria before the peak (max 0.1 %) and globally (max 5 %); the "
        "model is not claimed to conserve energy exactly near the load drop.",
        "Declared solver residuals, convergence failures and solver method "
        "are declarative fields checked for bounds/schema only; the offline "
        "kit does not rerun the solver and cannot prove an actual failure.",
        "Young modulus 37 GPa and Poisson ratio 0.21 are fixed by the study "
        "solver model and are not stored in the history JSON, so they are "
        "not independently checked here; the opening cmod_m likewise "
        "cannot be recomputed without nodal displacements.",
        "Roles are non-blind: Ep134 is calibration, Ep235 and Ep121 are "
        "controls and must not be used to fit parameters.",
    ]
    if protocol["short_run"]:
        limitations.append(
            "This short Ep121 run is partial and cannot replace a complete "
            "control; it cannot support a peak or transfer claim.")
    report = {
        "specimen": record_summary["specimen"],
        "role": record_summary["role"],
        "role_category": record_summary["role_category"],
        "archive_sha256": record_summary["archive_sha256"],
        "record_sha256": record_summary["record_sha256"],
        "self_weight_corrected": False,
        "units": dict(SI_UNITS),
        "calibration": calibration_info,
        "protocol": protocol,
        "run_scope": protocol["run_scope"],
        "complete_control": protocol["complete_control"],
        "short_run": protocol["short_run"],
        "cannot_replace_full_control": protocol[
            "cannot_replace_full_control"],
        "checks": checks,
        "passed": passed,
        "comparison": _comparison_summary(comparison),
        "energy_balance": {
            "steps": len(history),
            "max_abs_gap_J": max_abs_gap,
            "max_gap_ratio": max_gap_ratio if gap_ratio_defined else None,
            "max_pre_peak_gap_ratio": max_pre_peak_gap_ratio,
            "pre_peak_steps": pre_peak_steps,
            "criteria": energy_criteria,
            "work_gap_identity": "work - elastic - fracture",
            "fracture_integral": "T3 AT2 surface functional with "
                                 "edge-midpoint quadrature",
            "gap_is_reported_not_forced_to_zero": True,
            "gap_ratio_defined_only_when_stored_energy_positive": True,
            "steps_detail": gaps,
        },
        "limitations": limitations,
    }
    return report


def audit_reference(record, reference, *, archive=None, digests=None):
    """Audit the exact Ep134 reference case (h=.01, Gc=100, 100 um)."""
    summary = validate_record(record, archive=archive, digests=digests)
    if summary["specimen"] != "Ep134":
        raise ValueError("the reference protocol is restricted to Ep134")
    return audit_history(
        reference, record, reference=reference,
        calibration_record=record, reference_mode=True,
        archive=None, digests=digests)


def _validate_solution_summary(case, expected_specimen, expected_role):
    if not isinstance(case, dict):
        raise ValueError(f"case for {expected_specimen} must be a dict")
    if case.get("specimen") != expected_specimen:
        raise ValueError(
            f"expected case {expected_specimen}, got {case.get('specimen')!r}")
    if case.get("role") != expected_role:
        raise ValueError(
            f"specimen {expected_specimen} must have role {expected_role!r}")
    method = case.get("method")
    if method not in ("direct", "pcg"):
        raise ValueError(f"invalid method for {expected_specimen}")
    solved = case.get("solved")
    if not isinstance(solved, bool):
        raise ValueError(f"solved must be a boolean for {expected_specimen}")
    if not solved:
        if expected_specimen == "Ep134":
            raise ValueError("the Ep134 calibration must be solved")
        failure = case.get("failure")
        if not isinstance(failure, str) or not failure.strip():
            raise ValueError(
                f"failed control {expected_specimen} must state a failure")
        extra = set(case) - FAILED_ALLOWED_FIELDS
        if extra:
            raise ValueError(
                f"failed control {expected_specimen} must not report extra "
                f"fields: {sorted(extra)}")
        return {
            "specimen": expected_specimen,
            "role": expected_role,
            "role_category": "control",
            "method": method,
            "solved": False,
            "failure": failure,
        }
    for field in SOLVED_REQUIRED_FIELDS:
        if field not in case:
            raise ValueError(
                f"solved case {expected_specimen} missing field: {field}")
    predicted = _finite(
        case["predicted_peak_N"], f"{expected_specimen} predicted_peak_N")
    observed = _finite(
        case["observed_peak_N"], f"{expected_specimen} observed_peak_N")
    predicted_cmod = _finite(
        case["predicted_cmod_at_peak_m"],
        f"{expected_specimen} predicted_cmod_at_peak_m")
    observed_cmod = _finite(
        case["observed_cmod_at_peak_m"],
        f"{expected_specimen} observed_cmod_at_peak_m")
    if predicted <= 0.0 or observed <= 0.0:
        raise ValueError(f"{expected_specimen} peak forces must be positive")
    common = case["common_cmod_m"]
    if not isinstance(common, dict) or any(
            key not in common for key in ("minimum", "maximum", "width")):
        raise ValueError(f"{expected_specimen} common_cmod_m is malformed")
    low = _finite(common["minimum"], "common_cmod_m[minimum]")
    high = _finite(common["maximum"], "common_cmod_m[maximum]")
    width = _finite(common["width"], "common_cmod_m[width]")
    if not high > low or not _close(width, high - low, 0.0, 1e-12):
        raise ValueError(f"{expected_specimen} common domain is invalid")
    position = case["observed_peak_in_domain"]
    if position not in DOMAIN_POSITIONS:
        raise ValueError(
            f"{expected_specimen} invalid observed_peak_in_domain")
    if observed_cmod < low:
        expected_position = "outside_below"
    elif observed_cmod > high:
        expected_position = "outside_above"
    elif observed_cmod == low:
        expected_position = "lower_boundary"
    elif observed_cmod == high:
        expected_position = "upper_boundary"
    else:
        expected_position = "interior"
    if position != expected_position:
        raise ValueError(
            f"{expected_specimen} observed_peak_in_domain is inconsistent "
            "with the observed peak CMOD and common domain")
    boundary = case["peak_at_boundary"]
    if not isinstance(boundary, bool):
        raise ValueError(f"{expected_specimen} peak_at_boundary must be bool")
    metrics = case["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError(f"{expected_specimen} metrics must be a dict")
    for field in ("bias_N", "rms_N", "maximum_absolute_residual_N",
                  "evaluated_points"):
        if field not in metrics:
            raise ValueError(
                f"{expected_specimen} metrics missing field: {field}")
    bias = _finite(metrics["bias_N"], f"{expected_specimen} bias_N")
    rms = _finite(metrics["rms_N"], f"{expected_specimen} rms_N")
    maximum = _finite(
        metrics["maximum_absolute_residual_N"],
        f"{expected_specimen} maximum_absolute_residual_N")
    points = metrics["evaluated_points"]
    if isinstance(points, bool) or points != GRID_POINTS:
        raise ValueError(
            f"{expected_specimen} metrics must cover {GRID_POINTS} points")
    if rms < 0.0 or maximum < 0.0 or maximum + 1e-12 < abs(bias):
        raise ValueError(f"{expected_specimen} residual metrics inconsistent")
    if rms > maximum + max(1e-12, 1e-12 * max(1.0, maximum)):
        raise ValueError(
            f"{expected_specimen} RMS exceeds maximum absolute residual")
    out = {
        "specimen": expected_specimen,
        "role": expected_role,
        "role_category": ROLE_CATEGORIES[expected_role][0],
        "method": method,
        "solved": True,
        "predicted_peak_N": predicted,
        "observed_peak_N": observed,
        "observed_cmod_at_peak_m": observed_cmod,
        "predicted_cmod_at_peak_m": predicted_cmod,
        "common_cmod_m": {"minimum": low, "maximum": high, "width": width},
        "observed_peak_in_domain": position,
        "peak_at_boundary": boundary,
        "metrics": {
            "evaluated_points": GRID_POINTS,
            "bias_N": bias,
            "rms_N": rms,
            "maximum_absolute_residual_N": maximum,
        },
    }
    if boundary:
        if "relative_peak_error" in case:
            raise ValueError(
                "relative_peak_error must be absent when the peak is on "
                "the boundary")
    else:
        if "relative_peak_error" not in case:
            raise ValueError(
                f"{expected_specimen} interior peak requires "
                "relative_peak_error")
        error = _finite(
            case["relative_peak_error"],
            f"{expected_specimen} relative_peak_error")
        out["relative_peak_error"] = error
    return out


def _check_recomputed_case(reported, recomputed, specimen):
    for field in ("predicted_peak_N", "observed_peak_N",
                  "observed_cmod_at_peak_m", "predicted_cmod_at_peak_m"):
        if field not in recomputed:
            raise ValueError(
                f"recomputed {specimen} case missing {field}")
        if not _same_measure(float(reported[field]),
                             float(recomputed[field])):
            raise ValueError(
                f"{specimen} report {field} does not match recomputation "
                "from the record and history")
    for field in ("minimum", "maximum", "width"):
        if not _same_measure(float(reported["common_cmod_m"][field]),
                             float(recomputed["common_cmod_m"][field])):
            raise ValueError(
                f"{specimen} report common_cmod_m[{field}] does not match "
                "recomputation")
    if reported["observed_peak_in_domain"] != recomputed[
            "observed_peak_in_domain"]:
        raise ValueError(
            f"{specimen} report observed_peak_in_domain does not match "
            "recomputation")
    if reported["peak_at_boundary"] != recomputed["peak_at_boundary"]:
        raise ValueError(
            f"{specimen} report peak_at_boundary does not match "
            "recomputation")
    for field in ("bias_N", "rms_N", "maximum_absolute_residual_N"):
        if not _same_measure(float(reported["metrics"][field]),
                             float(recomputed["metrics"][field])):
            raise ValueError(
                f"{specimen} report metrics[{field}] does not match "
                "recomputation")
    if reported["metrics"]["evaluated_points"] != recomputed[
            "metrics"]["evaluated_points"]:
        raise ValueError(
            f"{specimen} report evaluated_points does not match "
            "recomputation")
    has_reported = "relative_peak_error" in reported
    has_recomputed = "relative_peak_error" in recomputed
    if has_reported != has_recomputed:
        raise ValueError(
            f"{specimen} report relative_peak_error presence does not "
            "match recomputation")
    if has_reported and not _same_measure(
            float(reported["relative_peak_error"]),
            float(recomputed["relative_peak_error"])):
        raise ValueError(
            f"{specimen} report relative_peak_error does not match "
            "recomputation")


def audit_fit_report(report, *, records, reference, cases=None,
                     short_case=None, archive=None, digests=None):
    """Verify a peak_fit report against authenticated records and histories."""
    if not isinstance(report, dict):
        raise ValueError("fit report must be a dict")
    for field in ("archive_sha256", "parameters", "cases"):
        if field not in report:
            raise ValueError(f"fit report missing field: {field}")
    if report["archive_sha256"] != SHA256:
        raise ValueError("fit report archive_sha256 does not match the "
                         "published Zenodo archive fingerprint")
    if not isinstance(records, dict) or set(records) != {
            "Ep134", "Ep235", "Ep121"}:
        raise ValueError(
            "records must provide authenticated Ep134, Ep235 and Ep121")
    record_summaries = {}
    for specimen in ("Ep134", "Ep235", "Ep121"):
        summary = validate_record(
            records[specimen], archive=archive, digests=digests)
        if summary["specimen"] != specimen:
            raise ValueError(
                f"record under {specimen} has a different specimen")
        record_summaries[specimen] = summary
    reference_report = audit_reference(
        records["Ep134"], reference, digests=digests)
    _require_reference_passed(reference_report)
    protocol = reference_report["protocol"]
    recomputed_parameters = _fit_parameters(records["Ep134"], reference)
    parameters = report["parameters"]
    if not isinstance(parameters, dict):
        raise ValueError("fit report parameters must be a dict")
    for key in ("scale", "gc_J_m2", "travel_m"):
        if key not in parameters:
            raise ValueError(f"fit report parameters missing {key}")
        value = _finite(parameters[key], f"parameters[{key}]")
        if value <= 0.0:
            raise ValueError("fit parameters must be finite and positive")
        if not _same_measure(value, recomputed_parameters[key]):
            raise ValueError(
                f"report parameter {key} does not match the recomputation "
                "from Ep134")
    report_cases = report["cases"]
    if not isinstance(report_cases, list) or len(report_cases) != len(
            EXPECTED_ORDER):
        raise ValueError(
            "fit report must contain exactly Ep134, Ep235 and Ep121")
    actual_order = [
        (item.get("specimen"), item.get("role")) if isinstance(item, dict)
        else (None, None) for item in report_cases]
    if actual_order != list(EXPECTED_ORDER):
        raise ValueError(
            "fit report cases must be Ep134 calibration, Ep235 same-size "
            "control and Ep121 size-transfer control")
    cases = {} if cases is None else cases
    if not isinstance(cases, dict):
        raise ValueError("cases must map specimen names to histories")
    unknown = set(cases) - {"Ep134", "Ep235", "Ep121"}
    if unknown:
        raise ValueError(f"unknown case specimens: {sorted(unknown)}")
    summaries = []
    all_solved = True
    failed = []
    for item, (specimen, role) in zip(report_cases, EXPECTED_ORDER):
        summary = _validate_solution_summary(item, specimen, role)
        if summary["solved"]:
            if specimen not in cases:
                raise ValueError(
                    f"solved case {specimen} requires its history JSON")
            history_case = cases[specimen]
            history_report = audit_history(
                history_case, records[specimen], reference=reference,
                calibration_record=records["Ep134"],
                archive=None, digests=digests, _reference_verified=True)
            if not history_report["passed"]:
                failed_checks = [
                    name for name, value in history_report["checks"].items()
                    if not value["ok"]]
                raise ValueError(
                    f"{specimen} history failed audit checks: "
                    f"{failed_checks}")
            if history_report["short_run"]:
                raise ValueError(
                    f"{specimen} short history cannot be a solved control")
            recomputed_case = dict(history_case)
            recomputed_case["peak_at_boundary"] = history_report[
                "protocol"]["peak_at_boundary"]
            recomputed = summarize(records[specimen], recomputed_case)
            _check_recomputed_case(summary, recomputed, specimen)
            summary = dict(summary)
            summary["history_run_scope"] = history_report["run_scope"]
            summary["energy_balance_max_gap_ratio"] = history_report[
                "energy_balance"]["max_gap_ratio"]
            summary["energy_balance_max_pre_peak_gap_ratio"] = (
                history_report["energy_balance"]["max_pre_peak_gap_ratio"])
            summary["energy_balance_criteria"] = history_report[
                "energy_balance"]["criteria"]
            summary["energy_balance_checks"] = {
                name: history_report["checks"][name] for name in (
                    "energy_gap_before_peak", "energy_gap_global")}
            summary["declared_solver_residuals"] = history_report["checks"][
                "declared_solver_residuals"]
        else:
            if specimen in cases:
                raise ValueError(
                    f"failed control {specimen} must not have a full "
                    "history; the short Ep121 run is audited separately")
            all_solved = False
            failed.append(specimen)
        summaries.append(summary)
    short_control = None
    if short_case is not None:
        if (not isinstance(short_case, dict)
                or short_case.get("specimen") != "Ep121"):
            raise ValueError("short_case must be an Ep121 run")
        short_report = audit_history(
            short_case, records["Ep121"], reference=reference,
            calibration_record=records["Ep134"], archive=None,
            digests=digests, _reference_verified=True)
        if not short_report["short_run"]:
            raise ValueError("short_case must be a short partial Ep121 run")
        if not short_report["passed"]:
            failed_checks = [
                name for name, value in short_report["checks"].items()
                if not value["ok"]]
            raise ValueError(
                f"short Ep121 history failed audit checks: {failed_checks}")
        short_control = {
            "specimen": "Ep121",
            "run_scope": short_report["run_scope"],
            "complete_control": False,
            "short_run": True,
            "cannot_replace_full_control": True,
            "steps": short_report["protocol"]["steps"],
            "final_travel_m": short_report["protocol"]["final_travel_m"],
            "passed": short_report["passed"],
            "comparison_metrics": short_report["comparison"]["metrics"],
            "comparison_domain": short_report["comparison"]["domain"],
            "energy_balance_max_gap_ratio": short_report[
                "energy_balance"]["max_gap_ratio"],
            "energy_balance_max_pre_peak_gap_ratio": short_report[
                "energy_balance"]["max_pre_peak_gap_ratio"],
            "energy_balance_criteria": short_report[
                "energy_balance"]["criteria"],
            "energy_balance_checks": {
                name: short_report["checks"][name] for name in (
                    "energy_gap_before_peak", "energy_gap_global")},
            "limitations": short_report["limitations"],
        }
    return {
        "archive_sha256": SHA256,
        "record_sha256": {
            specimen: record_summaries[specimen]["record_sha256"]
            for specimen in ("Ep134", "Ep235", "Ep121")
        },
        "parameters": {
            "scale": recomputed_parameters["scale"],
            "gc_J_m2": recomputed_parameters["gc_J_m2"],
            "travel_m": recomputed_parameters["travel_m"],
        },
        "recomputed_parameters": recomputed_parameters,
        "reference_protocol": protocol,
        "reference_checks": reference_report["checks"],
        "reference_energy_balance": _visible_energy_balance(
            reference_report),
        "cases": summaries,
        "short_control": short_control,
        "all_cases_solved": all_solved,
        "failed_controls": failed,
        "declared_failures_unverified": True,
        "audit_valid": True,
        "units": {
            "scale": "1",
            "gc_J_m2": "J/m^2",
            "travel_m": "m",
            "force": "N",
            "cmod": "m",
            "residual": "N",
        },
        "roles": {
            "calibration": ["Ep134"],
            "controls": ["Ep235", "Ep121"],
        },
        "limitations": [
            "Only Ep134 may support parameter fitting; Ep235 and Ep121 "
            "use the same frozen parameters as non-blind controls.",
            "Parameters, control Gc and final travel are verified against "
            "the Ep134 calibration recomputed from the pinned records.",
            "Controls are reported as completed or explicitly failed; a "
            "failed control has no peak or discrepancy metrics and does "
            "not erase completed calculations on other specimens.",
            "An optional short Ep121 case is partial and kept separate; it "
            "never replaces a complete control and supports no peak or "
            "transfer claim.",
            "Residual metrics are interpolated only on the common "
            "increasing-crossing CMOD domain. Peaks are full-series maxima; "
            "an observed Ep134 peak may lie outside the common domain while "
            "its relative peak error still compares full-series maxima.",
            "This audit does not establish fracture validation, mesh "
            "convergence or a physical fracture energy.",
        ],
    }


def _load_json(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("cannot read input JSON") from exc
    try:
        return json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid JSON input") from exc


def _pairs(items, label, allowed):
    result = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"{label} values must be SPECIMEN=PATH")
        specimen, path = item.split("=", 1)
        if specimen not in allowed or not path:
            raise ValueError(f"invalid {label} entry: {item!r}")
        if specimen in result:
            raise ValueError(f"duplicate {label} for {specimen}")
        result[specimen] = Path(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    record_parser = sub.add_parser("record")
    record_parser.add_argument("record", type=Path)
    record_parser.add_argument("--archive", type=Path)

    reference_parser = sub.add_parser("reference")
    reference_parser.add_argument("record", type=Path)
    reference_parser.add_argument("reference", type=Path)
    reference_parser.add_argument("--archive", type=Path)

    history_parser = sub.add_parser("history")
    history_parser.add_argument("record", type=Path)
    history_parser.add_argument("case", type=Path)
    history_parser.add_argument("--reference", type=Path, required=True)
    history_parser.add_argument("--calibration", type=Path)
    history_parser.add_argument("--archive", type=Path)

    fit_report_parser = sub.add_parser("fit-report")
    fit_report_parser.add_argument("report", type=Path)
    fit_report_parser.add_argument("--reference", type=Path, required=True)
    fit_report_parser.add_argument("--record", action="append", default=[])
    fit_report_parser.add_argument("--case", action="append", default=[])
    fit_report_parser.add_argument("--short-case", type=Path)
    fit_report_parser.add_argument("--archive", type=Path)

    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("record", type=Path)
    fit_parser.add_argument("reference", type=Path)
    fit_parser.add_argument("--archive", type=Path)

    args = parser.parse_args(argv)
    specimens = {"Ep134", "Ep235", "Ep121"}
    try:
        if args.command == "record":
            report = validate_record(
                _load_json(args.record), archive=args.archive)
            status = 0
        elif args.command == "reference":
            report = audit_reference(
                _load_json(args.record), _load_json(args.reference),
                archive=args.archive)
            status = 0 if report["passed"] else 1
        elif args.command == "history":
            record = _load_json(args.record)
            calibration = (_load_json(args.calibration)
                           if args.calibration is not None else None)
            report = audit_history(
                _load_json(args.case), record,
                reference=_load_json(args.reference),
                calibration_record=calibration, archive=args.archive)
            status = 0 if report["passed"] else 1
        elif args.command == "fit-report":
            record_paths = _pairs(args.record, "--record", specimens)
            case_paths = _pairs(args.case, "--case", specimens)
            records = {
                specimen: _load_json(path)
                for specimen, path in record_paths.items()}
            cases = {
                specimen: _load_json(path)
                for specimen, path in case_paths.items()}
            short_case = (_load_json(args.short_case)
                          if args.short_case is not None else None)
            report = audit_fit_report(
                _load_json(args.report), records=records,
                reference=_load_json(args.reference), cases=cases,
                short_case=short_case, archive=args.archive)
            status = 0 if report["all_cases_solved"] else 1
        else:
            report = fit_case(
                _load_json(args.record), _load_json(args.reference),
                archive=args.archive)
            status = 0
    except (ValueError, KeyError, TypeError, OverflowError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
