"""Reproducible force-CMOD comparison for the notched-beam study.

The experimental record is the SI dictionary produced by ``extract.py``.
The simulated history is the list of state dictionaries produced by
``footprint.probe``.  Only ``force_N`` and ``cmod_m`` are compared.  The
acquisition order, initial readings and small CMOD reversals are kept as
supplied: nothing is sorted, smoothed or corrected.
"""

import math

GRID_POINTS = 101
EXPECTED_COLUMNS = ("force_N", "machine_travel_m", "cmod_m", "time_s")
HISTORY_FIELDS = ("force_N", "cmod_m", "travel_m")
GEOMETRY_FIELDS = (
    "length", "height", "span", "thickness", "notch_width", "notch_depth")
ROLE_CATEGORIES = {
    "calibration": (
        "calibration",
        "Calibration specimen; it may support parameter fitting."),
    "same_size_check": (
        "control",
        "Control specimen of comparable size; it must not be used to fit "
        "parameters."),
    "size_transfer_check": (
        "control",
        "Size-transfer control specimen; it must not be used to fit "
        "parameters."),
}


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc


def _validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    required = (
        "source", "archive_sha256", "member", "specimen", "role",
        "self_weight_corrected", "geometry_m", "nominal_dimensions",
        "columns", "samples")
    for field in required:
        if field not in record:
            raise ValueError(f"record missing field: {field}")
    for field in ("source", "archive_sha256", "member", "specimen"):
        value = record[field]
        if not isinstance(value, str) or not value:
            raise ValueError(f"record {field} must be a non-empty string")
    role = record["role"]
    if role not in ROLE_CATEGORIES:
        raise ValueError(f"unsupported record role: {role!r}")
    if record["self_weight_corrected"] is not False:
        raise ValueError(
            "record forces must be uncorrected "
            "(self_weight_corrected must be False)")
    geometry = record["geometry_m"]
    if not isinstance(geometry, dict):
        raise ValueError("record geometry_m must be a dict")
    geometry_copy = {}
    for key in GEOMETRY_FIELDS:
        if key not in geometry:
            raise ValueError(f"geometry_m missing field: {key}")
    for key, value in geometry.items():
        if not isinstance(key, str) or not key:
            raise ValueError("geometry_m keys must be non-empty strings")
        number = _finite_number(value, f"geometry_m[{key}]")
        if number <= 0.0:
            raise ValueError(f"geometry_m[{key}] must be positive")
        geometry_copy[key] = number
    nominal = record["nominal_dimensions"]
    if (not isinstance(nominal, (list, tuple))
            or not all(isinstance(item, str) and item for item in nominal)):
        raise ValueError(
            "record nominal_dimensions must be a list of non-empty strings")
    columns = record["columns"]
    if (not isinstance(columns, (list, tuple))
            or list(columns) != list(EXPECTED_COLUMNS)):
        raise ValueError(
            "record columns must be " + ", ".join(EXPECTED_COLUMNS))
    samples = record["samples"]
    if not isinstance(samples, (list, tuple)) or len(samples) < 2:
        raise ValueError("record samples must contain at least two rows")
    force, travel, cmod, time = [], [], [], []
    previous_time = None
    for index, row in enumerate(samples):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(
                f"record sample {index} must have four values")
        f_value = _finite_number(row[0], f"record sample {index} force_N")
        t_value = _finite_number(
            row[1], f"record sample {index} machine_travel_m")
        c_value = _finite_number(row[2], f"record sample {index} cmod_m")
        s_value = _finite_number(row[3], f"record sample {index} time_s")
        if previous_time is not None and s_value <= previous_time:
            raise ValueError(
                f"record sample time_s must increase strictly at index {index}")
        previous_time = s_value
        force.append(f_value)
        travel.append(t_value)
        cmod.append(c_value)
        time.append(s_value)
    metadata = {
        "source": record["source"],
        "archive_sha256": record["archive_sha256"],
        "member": record["member"],
        "specimen": record["specimen"],
        "role": role,
        "self_weight_corrected": False,
        "geometry_m": geometry_copy,
        "nominal_dimensions": list(nominal),
        "columns": list(EXPECTED_COLUMNS),
    }
    return metadata, force, travel, cmod, time


def _validate_history(history):
    if not isinstance(history, (list, tuple)):
        raise ValueError("history must be a list of dicts")
    if len(history) < 2:
        raise ValueError("history must contain at least two points")
    force, cmod, travel = [], [], []
    for index, step in enumerate(history):
        if not isinstance(step, dict):
            raise ValueError(f"history[{index}] must be a dict")
        for field in HISTORY_FIELDS:
            if field not in step:
                raise ValueError(
                    f"history[{index}] missing field: {field}")
        force.append(_finite_number(
            step["force_N"], f"history[{index}] force_N"))
        cmod.append(_finite_number(
            step["cmod_m"], f"history[{index}] cmod_m"))
        travel.append(_finite_number(
            step["travel_m"], f"history[{index}] travel_m"))
    return force, cmod, travel


def _increasing_segments(cmod, force, label):
    segments = []
    decreases = 0
    flat = 0
    for index in range(len(cmod) - 1):
        left, right = cmod[index], cmod[index + 1]
        if right < left:
            decreases += 1
        elif right == left:
            flat += 1
        else:
            segments.append(
                (index, left, right, force[index], force[index + 1]))
    if not segments:
        raise ValueError(
            f"{label} CMOD series has no strictly increasing segment")
    return segments, decreases, flat


def _merge_intervals(intervals):
    merged = []
    for low, high in sorted(intervals):
        if not merged or low > merged[-1][1]:
            merged.append([low, high])
        elif high > merged[-1][1]:
            merged[-1][1] = high
    return [(low, high) for low, high in merged]


def _intersect_intervals(first, second):
    result = []
    i = j = 0
    while i < len(first) and j < len(second):
        low = max(first[i][0], second[j][0])
        high = min(first[i][1], second[j][1])
        if low <= high:
            result.append([low, high])
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return _merge_intervals(result)


def _first_crossing(segments, target, label):
    for _, low, high, force_low, force_high in segments:
        if low <= target <= high:
            if target == low:
                return force_low
            if target == high:
                return force_high
            fraction = (target - low) / (high - low)
            value = math.fsum(((1.0 - fraction) * force_low,
                               fraction * force_high))
            if not math.isfinite(value):
                raise ValueError(
                    f"{label} interpolation is not representable at CMOD "
                    f"{target!r}")
            return value
    raise ValueError(
        f"{label} first increasing crossing is undefined at CMOD {target!r}")


def _peak(force, cmod, low, high):
    best = 0
    for index in range(1, len(force)):
        if force[index] > force[best]:
            best = index
    if best == 0:
        position, boundary_end = "boundary", "start"
    elif best == len(force) - 1:
        position, boundary_end = "boundary", "end"
    else:
        position, boundary_end = "interior", None
    cmod_peak = cmod[best]
    if cmod_peak < low:
        domain_position = "outside_below"
    elif cmod_peak > high:
        domain_position = "outside_above"
    elif cmod_peak == low:
        domain_position = "lower_boundary"
    elif cmod_peak == high:
        domain_position = "upper_boundary"
    else:
        domain_position = "interior"
    peak = {
        "force_N": force[best],
        "cmod_m": cmod_peak,
        "index": best,
        "position": position,
        "boundary_end": boundary_end,
        "position_in_common_domain": domain_position,
    }
    return peak


def compare(record, history):
    """Compare an extracted SI record with a footprint history.

    Returns a JSON-serializable dictionary.  Forces are compared on a fixed
    regular CMOD grid restricted to the common domain where both series
    admit a first strictly increasing crossing, using linear interpolation
    without extrapolation.
    """
    metadata, exp_force, exp_travel, exp_cmod, exp_time = (
        _validate_record(record))
    sim_force, sim_cmod, sim_travel = _validate_history(history)

    exp_segments, exp_decreases, exp_flat = _increasing_segments(
        exp_cmod, exp_force, "experimental")
    sim_segments, sim_decreases, sim_flat = _increasing_segments(
        sim_cmod, sim_force, "simulated")

    exp_intervals = _merge_intervals(
        [(low, high) for _, low, high, _, _ in exp_segments])
    sim_intervals = _merge_intervals(
        [(low, high) for _, low, high, _, _ in sim_segments])
    common = _intersect_intervals(exp_intervals, sim_intervals)
    if not common:
        raise ValueError(
            "experimental and simulated series have no common "
            "increasing-crossing CMOD domain")
    if len(common) != 1:
        raise ValueError(
            "common increasing-crossing CMOD domain is not contiguous")
    low, high = common[0]
    if not high > low:
        raise ValueError(
            "common increasing-crossing CMOD domain is empty or degenerate")

    step = (high - low) / (GRID_POINTS - 1)
    grid = []
    for index in range(GRID_POINTS):
        if index == 0:
            value = low
        elif index == GRID_POINTS - 1:
            value = high
        else:
            value = low + (high - low) * index / (GRID_POINTS - 1)
        grid.append(value)

    exp_grid = [
        _first_crossing(exp_segments, value, "experimental")
        for value in grid]
    sim_grid = [
        _first_crossing(sim_segments, value, "simulated")
        for value in grid]
    residuals = [
        simulated - experimental
        for simulated, experimental in zip(sim_grid, exp_grid)]
    try:
        bias = math.fsum(residuals) / GRID_POINTS
    except OverflowError as exc:
        raise ValueError("residual bias is not representable") from exc
    rms = math.hypot(*residuals) / math.sqrt(GRID_POINTS)
    maximum = max(abs(value) for value in residuals)
    if not all(math.isfinite(value) for value in (bias, rms, maximum)):
        raise ValueError("residual metrics are not representable")

    exp_peak = _peak(exp_force, exp_cmod, low, high)
    exp_peak.update({
        "machine_travel_m": exp_travel[exp_peak["index"]],
        "time_s": exp_time[exp_peak["index"]],
        "selection": "maximum force_N; first occurrence on tie",
    })
    sim_peak = _peak(sim_force, sim_cmod, low, high)
    sim_peak.update({
        "travel_m": sim_travel[sim_peak["index"]],
        "selection": "maximum force_N; first occurrence on tie",
    })

    role = metadata["role"]
    category, role_note = ROLE_CATEGORIES[role]
    limitations = [
        "Only force_N versus cmod_m on the common increasing-crossing "
        "CMOD domain is compared; nothing is extrapolated outside it.",
        "A short or partial simulated history restricts the common domain "
        "and cannot validate the experimental peak, post-peak response or "
        "fracture propagation.",
        "Experimental forces are uncorrected for self-weight; initial "
        "readings are retained and machine travel is not beam deflection.",
        "Acquisition order and small CMOD reversals are preserved without "
        "sorting, smoothing or correction; interpolation uses the first "
        "strictly increasing crossing, so later branches are ignored.",
        "Roles follow the extractor metadata: only a calibration specimen "
        "may support parameter fitting, while control specimens are "
        "non-blind checks.",
        "This comparison does not conclude fracture validation or identify "
        "model parameters.",
    ]
    return {
        "specimen": metadata["specimen"],
        "role": role,
        "role_category": category,
        "role_note": role_note,
        "record_metadata": metadata,
        "units": {
            "force": "N",
            "cmod": "m",
            "travel": "m",
            "time": "s",
            "residual": "N",
            "bias": "N",
            "rms": "N",
            "geometry": "m",
        },
        "method": {
            "name": "first-increasing-crossing linear interpolation on a "
                    "common uniform CMOD grid",
            "experimental_columns_used": ["force_N", "cmod_m"],
            "simulated_fields_used": ["force_N", "cmod_m"],
            "ignored_history_fields": "all fields other than force_N, "
                                      "cmod_m and travel_m",
            "acquisition_order_preserved": True,
            "sorting_applied": False,
            "smoothing_applied": False,
            "corrections_applied": [],
            "crossing_rule": "For each target CMOD, use the first strictly "
                             "increasing CMOD segment in acquisition order "
                             "that brackets the target and interpolate "
                             "force linearly inside that segment.",
            "extrapolation": False,
            "domain_rule": "Intersection of the CMOD intervals covered by "
                           "strictly increasing segments of both series.",
            "grid": {
                "type": "uniform inclusive",
                "points": GRID_POINTS,
                "formula": "min + i * (max - min) / (points - 1); "
                           "endpoints exact",
            },
            "residual_definition": "simulated force_N minus experimental "
                                   "force_N at each grid CMOD",
            "aggregation": "bias is the arithmetic mean of residuals; rms "
                           "is the square root of the mean squared residual; "
                           "maximum_absolute_residual is the largest "
                           "absolute residual",
            "peak_tie_rule": "first occurrence in acquisition order",
            "indexing": "zero-based sample index in acquisition order",
        },
        "series_coverage_cmod_m": {
            "experimental": [[a, b] for a, b in exp_intervals],
            "simulated": [[a, b] for a, b in sim_intervals],
            "common": [[low, high]],
        },
        "series": {
            "experimental": {
                "sample_count": len(exp_force),
                "columns": list(EXPECTED_COLUMNS),
                "cmod_decreases": exp_decreases,
                "cmod_flat_steps": exp_flat,
            },
            "simulated": {
                "sample_count": len(sim_force),
                "required_fields": list(HISTORY_FIELDS),
                "compared_fields": ["force_N", "cmod_m"],
                "cmod_decreases": sim_decreases,
                "cmod_flat_steps": sim_flat,
            },
        },
        "domain": {
            "cmod_m": {
                "minimum": low,
                "maximum": high,
                "width": high - low,
            },
            "scope": "common to experimental and simulated "
                     "first-increasing-crossing coverage only",
        },
        "grid": {
            "points": GRID_POINTS,
            "evaluated_points": len(grid),
            "cmod_m": grid,
            "step_m": step,
            "force_experimental_N": exp_grid,
            "force_simulated_N": sim_grid,
            "residual_simulated_minus_experimental_N": residuals,
        },
        "metrics": {
            "evaluated_points": len(grid),
            "residual_definition": "simulated minus experimental",
            "bias_N": bias,
            "rms_N": rms,
            "maximum_absolute_residual_N": maximum,
            "units": "N",
        },
        "peaks": {
            "experimental": exp_peak,
            "simulated": sim_peak,
        },
        "limitations": limitations,
    }
