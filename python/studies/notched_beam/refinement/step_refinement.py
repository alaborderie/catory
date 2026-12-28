"""Measure the sensitivity of the Ep121 path to the load-step grid.

Only simulated aggregates are written to the report.  The input simulation
JSON files contain nodal fields and stay outside the repository.

Frozen protocol (same as the Ep121 direct control at ba421d3):
    specimen Ep121, h = 10 mm, aligned unilateral platen of 20 mm,
    spectral AT2, Gc = 9.51638246386917 J/m2, ell = 10 mm,
    eta = 1e-5, final travel = 3.084863443309796e-5 m, direct solver.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

SPECIMEN = "Ep121"
H_M = 0.01
WIDTH_M = 0.02
GC = 9.51638246386917
ELL = 0.01
ETA = 1e-5
TRAVEL_M = 3.084863443309796e-5
BASE_STEPS = 20
CHECK_FRACTIONS = (0.5, 0.75, 0.9, 0.95, 1.0)
REQUIRED_ROW = (
    "travel_m", "force_N", "cmod_m", "work_trapezoid_J", "elastic_J",
    "fracture_J", "work_gap_J", "damage", "mechanical_residual",
    "damage_residual", "force_imbalance_N", "tensile_pad_N",
)

# Extra fractions strictly inside the 0.90--1.00 drop zone.  The base
# 20-step fractions 0.90, 0.95 and 1.00 are preserved.
REFINED_EXTRA = tuple(round(0.90 + 0.01 * i, 2) for i in range(1, 10)
                      if round(0.90 + 0.01 * i, 2) != 0.95)
BASE_FRACTIONS = tuple(i / BASE_STEPS for i in range(1, BASE_STEPS + 1))
REFINED_FRACTIONS = tuple(sorted(set(BASE_FRACTIONS).union(REFINED_EXTRA)))
UNIFORM_40_FRACTIONS = tuple(i / 40 for i in range(1, 41))
EXPECTED_GRIDS = {
    "baseline": BASE_FRACTIONS,
    "refined-0.01": REFINED_FRACTIONS,
    "uniform-40": UNIFORM_40_FRACTIONS,
}
ALLOWED_GRIDS = tuple(EXPECTED_GRIDS.values())
EXPECTED_GEOMETRY = {
    "length": 0.7, "height": 0.2011, "span": 0.5,
    "thickness": 0.0531, "notch_width": 0.002, "notch_depth": 0.0996,
}
EXPECTED_MESH_SHA256 = {
    "points": "65ad5dec4cba50c5f37b128b3f3aa26e1ff541331e53fba3544906d35170e72b",
    "cells": "0c34a7aeff41576121acf91db24dc3411dcb83216d9ffdb9271ce4592a81a378",
}
EXPECTED_DRIVEN_NODES = 7
EXPECTED_DRIVEN_SPAN_M = 0.02
EXPECTED_PLATEN_NODES = [3184, 3185, 3186, 3187, 3188, 3189, 3190]
MECHANICAL_TOLERANCE = 1e-10
DAMAGE_TOLERANCE = 1e-9


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _mesh_sha256(values):
    raw = json.dumps(values, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _matches_grid(fractions, expected):
    return (len(fractions) == len(expected)
            and all(abs(a - b) <= 1e-12 for a, b in zip(fractions, expected)))


def validate_case(case, *, name="case", expected_fractions=None):
    if not isinstance(case, dict):
        raise ValueError(f"{name}: case must be an object")
    for key in ("history", "geometry_m", "at2"):
        if key not in case:
            raise ValueError(f"{name}: missing {key}")
    if case.get("specimen") != SPECIMEN:
        raise ValueError(f"{name}: specimen must be {SPECIMEN}")
    if case.get("method") != "direct":
        raise ValueError(f"{name}: only the direct solver is accepted")
    if case.get("spectral") is not True:
        raise ValueError(f"{name}: spectral AT2 must be enabled")
    if case.get("bilateral_loading") is not False:
        raise ValueError(f"{name}: loading must be unilateral")
    if _number(case.get("h_m"), f"{name}.h_m") != H_M:
        raise ValueError(f"{name}: mesh size changed")
    if _number(case.get("requested_width_m"), f"{name}.requested_width_m") != WIDTH_M:
        raise ValueError(f"{name}: platen width changed")
    if case.get("driven_nodes") != EXPECTED_DRIVEN_NODES:
        raise ValueError(f"{name}: driven node count changed")
    if _number(case.get("driven_span_m"), f"{name}.driven_span_m") != EXPECTED_DRIVEN_SPAN_M:
        raise ValueError(f"{name}: driven span changed")
    if case.get("platen_nodes") != EXPECTED_PLATEN_NODES:
        raise ValueError(f"{name}: platen nodes changed")
    at2 = case["at2"]
    if (not isinstance(at2, list) or len(at2) != 3
            or _number(at2[0], f"{name}.at2[0]") != GC
            or _number(at2[1], f"{name}.at2[1]") != ELL
            or _number(at2[2], f"{name}.at2[2]") != ETA):
        raise ValueError(f"{name}: AT2 parameters changed")
    geometry = case["geometry_m"]
    if not isinstance(geometry, dict):
        raise ValueError(f"{name}: geometry_m must be an object")
    if set(geometry) != set(EXPECTED_GEOMETRY):
        raise ValueError(f"{name}: geometry fields changed")
    for key, expected in EXPECTED_GEOMETRY.items():
        if _number(geometry[key], f"{name}.geometry_m.{key}") != expected:
            raise ValueError(f"{name}: geometry or thickness changed")
    rows = case["history"]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name}: history must be nonempty")
    fractions = row_fraction_values(rows)
    if fractions is None:
        raise ValueError(f"{name}: invalid fractions")
    if expected_fractions is None:
        if not any(_matches_grid(fractions, grid) for grid in ALLOWED_GRIDS):
            raise ValueError(f"{name}: fraction grid does not match the protocol")
    elif not _matches_grid(fractions, expected_fractions):
        raise ValueError(f"{name}: fraction grid does not match {name}")
    final_travel = _number(rows[-1]["travel_m"], f"{name}.final_travel")
    if not math.isclose(final_travel, TRAVEL_M, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{name}: final travel changed")
    for fraction, row in zip(fractions, rows):
        if not math.isclose(row["travel_m"], fraction * final_travel,
                            rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"{name}: travel is inconsistent with fractions")
    points, cells = case.get("points"), case.get("cells")
    if not isinstance(points, list) or not isinstance(cells, list) or not cells:
        raise ValueError(f"{name}: missing mesh for fracture check")
    for index, point in enumerate(points):
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError(f"{name}: invalid point {index}")
        for k, value in enumerate(point):
            _number(value, f"{name}.points[{index}][{k}]")
    for index, cell in enumerate(cells):
        if (not isinstance(cell, list) or len(cell) != 3
                or any(not isinstance(i, int) or isinstance(i, bool)
                       or not 0 <= i < len(points) for i in cell)
                or len(set(cell)) != 3):
            raise ValueError(f"{name}: invalid cell {index}")
    if _mesh_sha256(points) != EXPECTED_MESH_SHA256["points"]:
        raise ValueError(f"{name}: mesh points changed")
    if _mesh_sha256(cells) != EXPECTED_MESH_SHA256["cells"]:
        raise ValueError(f"{name}: mesh cells changed")
    n_nodes = len(points)
    previous_travel = -math.inf
    previous_force = 0.0
    previous_damage = None
    recomputed_work = 0.0
    for k, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{name}: row {k} must be an object")
        for field in REQUIRED_ROW:
            if field not in row:
                raise ValueError(f"{name}: row {k} missing {field}")
        travel = _number(row["travel_m"], f"{name}.row[{k}].travel_m")
        if travel <= previous_travel:
            raise ValueError(f"{name}: travel must increase")
        previous_travel = travel
        for field in ("force_N", "cmod_m", "work_trapezoid_J", "elastic_J",
                      "fracture_J", "work_gap_J", "force_imbalance_N",
                      "tensile_pad_N"):
            _number(row[field], f"{name}.row[{k}].{field}")
        for field, bound in (
                ("mechanical_residual", MECHANICAL_TOLERANCE),
                ("damage_residual", DAMAGE_TOLERANCE)):
            value = _number(row[field], f"{name}.row[{k}].{field}")
            if value < 0:
                raise ValueError(f"{name}: row {k} has a negative residual")
            if value > bound:
                raise ValueError(f"{name}: row {k} exceeds the frozen residual criterion")
        if (row["work_trapezoid_J"] < 0 or row["elastic_J"] < 0
                or row["fracture_J"] < 0):
            raise ValueError(f"{name}: row {k} has a negative energy")
        recomputed_work += ((travel - (rows[k - 1]["travel_m"] if k else 0.0))
                            * (row["force_N"] + previous_force) / 2.0)
        previous_force = row["force_N"]
        if not math.isclose(row["work_trapezoid_J"], recomputed_work,
                            rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{name}: row {k} trapezoidal work is inconsistent")
        recomputed_gap = (row["work_trapezoid_J"] - row["elastic_J"]
                          - row["fracture_J"])
        if not math.isclose(row["work_gap_J"], recomputed_gap,
                            rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"{name}: row {k} signed work gap is inconsistent")
        damage = row["damage"]
        if not isinstance(damage, list) or len(damage) != n_nodes:
            raise ValueError(f"{name}: row {k} damage has wrong length")
        if previous_damage is not None and len(previous_damage) != n_nodes:
            raise ValueError(f"{name}: damage length changed")
        for i, value in enumerate(damage):
            value = _number(value, f"{name}.row[{k}].damage[{i}]")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}: damage outside [0, 1]")
        previous_damage = damage
    return case


def row_fraction_values(rows):
    final = _number(rows[-1]["travel_m"], "final travel")
    if final <= 0:
        return None
    fractions = []
    for row in rows:
        travel = _number(row["travel_m"], "travel")
        if not 0 < travel <= final:
            return None
        fractions.append(travel / final)
    if any(not b > a for a, b in zip(fractions, fractions[1:])):
        return None
    return fractions


def fracture_energy(case, damage):
    """Integrate the T3 AT2 surface functional with edge-midpoint quadrature."""
    gc, ell, _ = case["at2"]
    points = case["points"]
    thickness = case["geometry_m"]["thickness"]
    terms = []
    for a, b, c in case["cells"]:
        x, y = points[a]
        bx, by = points[b][0] - x, points[b][1] - y
        cx, cy = points[c][0] - x, points[c][1] - y
        det = bx * cy - by * cx
        if det == 0:
            raise ValueError("degenerate triangle in mesh")
        da, db, dc = damage[a], damage[b], damage[c]
        dx = ((db - da) * cy - (dc - da) * by) / det
        dy = ((dc - da) * bx - (db - da) * cx) / det
        mean_square = ((da + db) ** 2 + (db + dc) ** 2
                       + (dc + da) ** 2) / 12.0
        terms.append(abs(det) / 2.0
                     * (mean_square / ell + ell * (dx * dx + dy * dy)))
    return math.fsum(terms) * thickness * gc / 2.0


def trapezoidal_work(rows):
    work = 0.0
    previous_travel = 0.0
    previous_force = 0.0
    for row in rows:
        travel = row["travel_m"]
        force = row["force_N"]
        work += (travel - previous_travel) * (force + previous_force) / 2.0
        previous_travel, previous_force = travel, force
    return work


def irreversibility(rows):
    decreases = 0
    maximum_decrease = 0.0
    for previous, current in zip(rows, rows[1:]):
        for old, new in zip(previous["damage"], current["damage"]):
            if new < old:
                decreases += 1
                maximum_decrease = max(maximum_decrease, old - new)
    return dict(damage_non_decreasing=decreases == 0,
                damage_decrease_count=decreases,
                max_damage_decrease=maximum_decrease)


def _gap_ratios(row):
    stored = row["elastic_J"] + row["fracture_J"]
    work = row["work_trapezoid_J"]
    return (row["work_gap_J"] / stored if stored != 0 else math.nan,
            row["work_gap_J"] / work if work != 0 else math.nan)


def _matching_row(rows, fractions, target, tolerance=1e-9):
    best = None
    for row, fraction in zip(rows, fractions):
        error = abs(fraction - target)
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, row, fraction)
    return None if best is None else (best[1], best[2])


def _state(row):
    gap_rel_stored, gap_rel_work = _gap_ratios(row)
    return dict(
        force_N=row["force_N"], cmod_m=row["cmod_m"],
        elastic_J=row["elastic_J"], fracture_J=row["fracture_J"],
        work_trapezoid_J=row["work_trapezoid_J"], work_gap_J=row["work_gap_J"],
        gap_rel_stored=gap_rel_stored, gap_rel_work=gap_rel_work)


def summarize(case):
    validate_case(case)
    rows = case["history"]
    fractions = row_fraction_values(rows)
    final = rows[-1]
    peak_index = max(range(len(rows)), key=lambda i: rows[i]["force_N"])
    peak_row = rows[peak_index]
    peak_fraction = fractions[peak_index]

    jump = None
    for i in range(len(rows) - 1, 0, -1):
        if fractions[i] < 0.9 - 1e-9:
            break
        before, after = rows[i - 1], rows[i]
        drop = before["force_N"] - after["force_N"]
        if jump is None or drop > jump["drop_N"]:
            jump = dict(
                before_fraction=fractions[i - 1],
                after_fraction=fractions[i],
                before_force_N=before["force_N"],
                after_force_N=after["force_N"],
                drop_N=drop,
                relative_drop=drop / before["force_N"] if before["force_N"] else None)

    drops = []
    for i in range(1, len(rows)):
        drop = rows[i - 1]["force_N"] - rows[i]["force_N"]
        if drop > 0:
            drops.append(dict(
                before_fraction=fractions[i - 1],
                after_fraction=fractions[i],
                before_force_N=rows[i - 1]["force_N"],
                after_force_N=rows[i]["force_N"],
                drop_N=drop,
                relative_drop=(drop / rows[i - 1]["force_N"]
                               if rows[i - 1]["force_N"] else None)))
    drops.sort(key=lambda item: item["drop_N"], reverse=True)
    stored_entries = []
    work_entries = []
    for row, fraction in zip(rows, fractions):
        stored = row["elastic_J"] + row["fracture_J"]
        if stored > 0:
            stored_entries.append((row["work_gap_J"] / stored, fraction))
        if row["work_trapezoid_J"] > 0:
            work_entries.append(
                (row["work_gap_J"] / row["work_trapezoid_J"], fraction))
    max_stored = max(stored_entries, key=lambda item: item[0])
    max_work = max(work_entries, key=lambda item: item[0])
    max_fracture_discrepancy = 0.0
    max_elastic_discrepancy = 0.0
    max_gap_discrepancy = 0.0
    for row in rows:
        recomputed = fracture_energy(case, row["damage"])
        max_fracture_discrepancy = max(
            max_fracture_discrepancy, abs(recomputed - row["fracture_J"]))
        elastic_reference = 0.5 * row["force_N"] * row["travel_m"]
        max_elastic_discrepancy = max(
            max_elastic_discrepancy,
            abs(elastic_reference - row["elastic_J"]))
        recomputed_gap = (row["work_trapezoid_J"] - row["elastic_J"]
                          - row["fracture_J"])
        max_gap_discrepancy = max(
            max_gap_discrepancy, abs(recomputed_gap - row["work_gap_J"]))
    recomputed_work = trapezoidal_work(rows)
    gap_rel_stored, gap_rel_work = _gap_ratios(final)
    checkpoints = {}
    for target in CHECK_FRACTIONS:
        match = _matching_row(rows, fractions, target)
        if match is not None:
            row, fraction = match
            checkpoints[f"{target:g}"] = dict(fraction=fraction, **_state(row))
    final_recomputed_gap = (final["work_trapezoid_J"] - final["elastic_J"]
                            - final["fracture_J"])
    return dict(
        n_steps=len(rows),
        fractions=[round(f, 12) for f in fractions],
        peak=dict(
            sample=peak_index + 1, fraction=peak_fraction,
            force_N=peak_row["force_N"], travel_m=peak_row["travel_m"],
            cmod_m=peak_row["cmod_m"],
            at_boundary=peak_index in (0, len(rows) - 1)),
        final=dict(
            fraction=1.0, force_N=final["force_N"], cmod_m=final["cmod_m"],
            elastic_J=final["elastic_J"], fracture_J=final["fracture_J"],
            work_trapezoid_J=final["work_trapezoid_J"],
            work_gap_J=final["work_gap_J"],
            gap_rel_stored=gap_rel_stored, gap_rel_work=gap_rel_work),
        jump=jump,
        force_drops=drops[:3],
        checkpoints=checkpoints,
        energy=dict(
            recomputed_work_trapezoid_J=recomputed_work,
            max_work_trapezoid_discrepancy_J=abs(
                recomputed_work - final["work_trapezoid_J"]),
            final_signed_gap_from_fields_J=final_recomputed_gap,
            max_signed_gap_recomputation_discrepancy_J=max_gap_discrepancy,
            max_fracture_recomputation_discrepancy_J=max_fracture_discrepancy,
            max_elastic_half_force_travel_discrepancy_J=max_elastic_discrepancy,
            max_gap_rel_stored=max_stored[0],
            max_gap_rel_stored_fraction=max_stored[1],
            max_gap_rel_work=max_work[0],
            max_gap_rel_work_fraction=max_work[1],
            gap_relative_denominator=(
                "stored: work_gap_J / (elastic_J + fracture_J); "
                "work: work_gap_J / work_trapezoid_J")),
        residuals=dict(
            max_mechanical_residual=max(r["mechanical_residual"] for r in rows),
            max_damage_residual=max(r["damage_residual"] for r in rows),
            max_abs_force_imbalance_N=max(
                abs(r["force_imbalance_N"]) for r in rows),
            max_tensile_pad_N=max(r["tensile_pad_N"] for r in rows)),
        irreversibility=irreversibility(rows),
        final_max_damage=max(final["damage"]))


def compare_to_baseline(baseline_summary, baseline_case, case_summary, case):
    """Differences at common fractions, plus peak and final-gap differences."""
    label = "baseline"
    base_rows = baseline_case["history"]
    base_fractions = row_fraction_values(base_rows)
    rows = case["history"]
    fractions = row_fraction_values(rows)
    overrides = {}
    for target in CHECK_FRACTIONS:
        base_match = _matching_row(base_rows, base_fractions, target)
        case_match = _matching_row(rows, fractions, target)
        if base_match is None or case_match is None:
            continue
        base_row, _ = base_match
        case_row, _ = case_match
        base_state = _state(base_row)
        case_state = _state(case_row)
        override = {}
        for key in ("force_N", "cmod_m", "elastic_J", "fracture_J",
                    "work_trapezoid_J", "work_gap_J"):
            override[key] = case_state[key] - base_state[key]
        override["force_rel"] = (
            override["force_N"] / base_state["force_N"]
            if base_state["force_N"] else None)
        override["cmod_rel"] = (
            override["cmod_m"] / base_state["cmod_m"]
            if base_state["cmod_m"] else None)
        override["gap_rel_stored"] = (
            case_state["gap_rel_stored"] - base_state["gap_rel_stored"])
        override["gap_rel_work"] = (
            case_state["gap_rel_work"] - base_state["gap_rel_work"])
        overrides[f"{target:g}"] = override
    base_peak = baseline_summary["peak"]
    peak = case_summary["peak"]
    base_final = baseline_summary["final"]
    final = case_summary["final"]
    base_95, base_95_frac = _matching_row(base_rows, base_fractions, 0.95)
    case_95, case_95_frac = _matching_row(rows, fractions, 0.95)
    base_95_state, case_95_state = _state(base_95), _state(case_95)
    base_jump_after = baseline_summary["jump"]
    case_jump_after = case_summary["jump"]
    after_main_jump = None
    if base_jump_after is not None and case_jump_after is not None:
        base_post, base_post_frac = _matching_row(
            base_rows, base_fractions, base_jump_after["after_fraction"])
        case_post, case_post_frac = _matching_row(
            rows, fractions, case_jump_after["after_fraction"])
        if base_post is not None and case_post is not None:
            base_post_state, case_post_state = _state(base_post), _state(case_post)
            after_main_jump = dict(
                baseline=dict(fraction=base_post_frac, **base_post_state),
                case=dict(fraction=case_post_frac, **case_post_state),
                gap_difference_case_minus_baseline_J=(
                    case_post_state["work_gap_J"]
                    - base_post_state["work_gap_J"]),
                force_difference_case_minus_baseline_N=(
                    case_post_state["force_N"]
                    - base_post_state["force_N"]),
                max_gap_rel_stored_baseline=(
                    baseline_summary["energy"]["max_gap_rel_stored"]),
                max_gap_rel_stored_case=(
                    case_summary["energy"]["max_gap_rel_stored"]),
                max_gap_rel_work_baseline=(
                    baseline_summary["energy"]["max_gap_rel_work"]),
                max_gap_rel_work_case=(
                    case_summary["energy"]["max_gap_rel_work"]),
            )
    base_final_gap = base_final["work_gap_J"]
    case_final_gap = final["work_gap_J"]
    base_inc = base_final_gap - base_95_state["work_gap_J"]
    case_inc = case_final_gap - case_95_state["work_gap_J"]
    final_gap_difference = case_final_gap - base_final_gap
    share = None
    if base_final_gap != case_final_gap:
        share = (base_inc - case_inc) / (base_final_gap - case_final_gap)
    return dict(
        label=f"case minus {label}",
        common_fractions=overrides,
        peak=dict(
            force_difference_N=peak["force_N"] - base_peak["force_N"],
            force_relative=(peak["force_N"] / base_peak["force_N"] - 1.0
                            if base_peak["force_N"] else None),
            travel_difference_m=peak["travel_m"] - base_peak["travel_m"],
            fraction_baseline=base_peak["fraction"],
            fraction_case=peak["fraction"]),
        final=dict(
            force_difference_N=final["force_N"] - base_final["force_N"],
            cmod_difference_m=final["cmod_m"] - base_final["cmod_m"],
            elastic_difference_J=final["elastic_J"] - base_final["elastic_J"],
            fracture_difference_J=final["fracture_J"] - base_final["fracture_J"],
            work_difference_J=(final["work_trapezoid_J"]
                               - base_final["work_trapezoid_J"]),
            work_gap_difference_J=final_gap_difference,
            gap_rel_stored=(final["gap_rel_stored"]
                            - base_final["gap_rel_stored"]),
            gap_rel_work=(final["gap_rel_work"]
                          - base_final["gap_rel_work"])),
        jump=case_summary["jump"],
        force_drops=case_summary["force_drops"],
        common_intervals=dict(
            up_to_0_95=dict(
                baseline_fraction=base_95_frac,
                case_fraction=case_95_frac,
                baseline=base_95_state,
                case=case_95_state,
                force_difference_case_minus_baseline_N=(
                    case_95_state["force_N"] - base_95_state["force_N"]),
                gap_difference_case_minus_baseline_J=(
                    case_95_state["work_gap_J"]
                    - base_95_state["work_gap_J"]),
            ),
            after_main_jump=after_main_jump,
            interval_0_95_to_1_00=dict(
                baseline_gap_increment_J=base_inc,
                case_gap_increment_J=case_inc,
                increment_difference_case_minus_baseline_J=case_inc - base_inc,
                final_gap_difference_case_minus_baseline_J=final_gap_difference,
                share_of_final_gap_difference=share,
            )))


def build_report(cases, metadata=None):
    if "baseline" not in cases:
        raise ValueError("a baseline case is required")
    validated = {
        name: validate_case(
            case, name=name, expected_fractions=EXPECTED_GRIDS.get(name))
        for name, case in cases.items()}
    summaries = {name: summarize(case) for name, case in validated.items()}
    comparisons = {
        name: compare_to_baseline(summaries["baseline"],
                                  validated["baseline"],
                                  summaries[name], case)
        for name, case in validated.items() if name != "baseline"}
    report = dict(
        specimen=SPECIMEN,
        simulated_aggregates_only=True,
        protocol=dict(
            mesh_h_m=H_M, requested_width_m=WIDTH_M, gc_J_m2=GC,
            ell_m=ELL, eta=ETA, final_travel_m=TRAVEL_M,
            baseline_steps=BASE_STEPS, specimen=SPECIMEN,
            unilateral=True, align_pad=True, solver="direct"),
        cases=summaries,
        comparisons_vs_baseline=comparisons,
        limitations=[
            "All cases share the same mesh and specimen; this is a load-step "
            "sensitivity check, not a mesh convergence study.",
            "No convergence threshold or closed energy balance is claimed.",
            "The report contains simulated aggregates only; raw fields and "
            "experimental records remain outside the repository.",
        ])
    if metadata:
        report["metadata"] = metadata
    return report


def _run_command(archive, binary, output, comparison, *, steps, extra, timeout):
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent.parent / "bending_path.py"),
        str(archive), str(output),
        "--comparison", str(comparison),
        "--specimen", SPECIMEN,
        "--unilateral", "--align-pad",
        "--gc", repr(GC), "--travel", repr(TRAVEL_M),
        "--steps", str(steps),
        "--timeout", repr(float(timeout)),
        "--binary", str(binary),
    ]
    if extra:
        command.extend(["--extra-fractions", *[repr(float(x)) for x in extra]])
    return command


def run_cases(args):
    archive = args.archive.resolve()
    binary = args.binary.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    definitions = {
        "uniform-40": (40, ()),
        "refined-0.01": (BASE_STEPS, REFINED_EXTRA),
    }
    if args.cases:
        unknown = set(args.cases) - set(definitions)
        if unknown:
            raise SystemExit(f"unknown case(s): {sorted(unknown)}")
        selected = list(args.cases)
    else:
        selected = list(definitions)
    results = {}
    import os
    env = dict(os.environ, PYTHONPATH="python")
    for name in selected:
        steps, extra = definitions[name]
        output = out_dir / f"{name}.json"
        comparison = out_dir / f"{name}-cmp.json"
        command = _run_command(archive, binary, output, comparison,
                               steps=steps, extra=extra, timeout=args.timeout)
        if args.dry_run:
            print(" ".join(command))
            continue
        completed = subprocess.run(command, env=env, check=False)
        if completed.returncode != 0 or not output.exists():
            raise SystemExit(
                f"{name} failed with status {completed.returncode}; "
                "no partial history was accepted")
        results[name] = json.loads(output.read_text(encoding="utf-8"))
    if args.baseline:
        results["baseline"] = json.loads(
            args.baseline.read_text(encoding="utf-8"))
    if not args.dry_run and args.baseline:
        print(json.dumps(build_report(results), allow_nan=False, indent=2))


def summarize_main(args):
    cases = {}
    for item in args.case:
        if "=" not in item:
            raise SystemExit("--case expects name=path")
        name, path = item.split("=", 1)
        if not name or name in cases:
            raise SystemExit(f"invalid or duplicate case name: {name!r}")
        cases[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    report = build_report(cases)
    text = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the frozen Ep121 protocol cases")
    run.add_argument("--archive", type=Path, required=True)
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--baseline", type=Path,
                     help="existing baseline simulation JSON")
    run.add_argument("--cases", nargs="+", choices=("uniform-40", "refined-0.01"))
    run.add_argument("--timeout", type=float, default=1500.0)
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=run_cases)

    summarize = sub.add_parser("summarize", help="write aggregate comparison JSON")
    summarize.add_argument("--case", action="append", required=True,
                           help="name=path to a simulation JSON")
    summarize.add_argument("--output", type=Path)
    summarize.set_defaults(func=summarize_main)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
