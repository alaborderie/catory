"""Nested load-step refinement pilot for Ep121 h = 8 mm; prepared, not measured.

The nested grid and diagnostic thresholds are frozen in plan.json.  The
committed h8_direct.json baseline is pinned by file and canonical SHA-256.
No private path/model file or solver is needed: generate_model reproduces
the exact Blood input SHA-256.  Future runs are one level per launch with a
fresh directory, a non-blocking exclusive lock passed to the compute child,
strict host/all-cgroup memory preflight, and preserved evidence.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import resource
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY_DIR = HERE.parent
PYTHON_DIR = HERE.parents[2]
REPO_ROOT = HERE.parents[3]
for _path in (
        HERE,
        STUDY_DIR,
        PYTHON_DIR,
        STUDY_DIR / "mesh_refinement",
        STUDY_DIR / "refinement",
        REPO_ROOT / "perf" / "phase5" / "scale"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import mesh_refinement as spatial  # noqa: E402
import scale_preflight as memory_guard  # noqa: E402
import step_refinement as temporal  # noqa: E402

SPECIMEN = spatial.SPECIMEN
GEOMETRY = dict(spatial.GEOMETRY)
GC = spatial.GC
ELL = spatial.ELL
ETA = spatial.ETA
TRAVEL_M = spatial.TRAVEL_M
WIDTH_M = spatial.WIDTH_M
STEPS = spatial.STEPS
BASE_FRACTIONS = tuple(spatial.FRACTIONS)
H8_LEVEL = "h-0.008"
H8_M = spatial.LEVELS[H8_LEVEL]
H8_MESH = spatial.EXPECTED_MESHES[H8_LEVEL]
H8_DIRECT_PATH = STUDY_DIR / "mesh_refinement" / "h8_direct.json"
H8_DIRECT_SHA256 = (
    "4d5e7afd39d10f5a2a0f903e723c298b92332c71c4ea70ccd881d968e76aac08")
H8_DIRECT_CANONICAL_SHA256 = (
    "f49c4ff6f98eff094b2cab80f1abee06c8a593943cdc5babac9a453139e42776")
MODEL_SHA256 = (
    "3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72")
LEVEL_INPUT_SHA256 = {
    "baseline": MODEL_SHA256,
    "bisect-1": "23e4ee2c520306390771ff975505de0b4df5f279e7e2585becfad447c8ffcadf",
    "bisect-2": "09010e74bdabcd0125a098aae42b30b4a81e6afb39fa23c2637adce441fe232e",
    "bisect-3": "e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af"}
H8_SOLVER_SHA256 = (
    "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38")
H8_STDOUT_SHA256 = (
    "e5b0647238108667231c183a9551b7f848be3a17de06b16231779bdaa02b3d0d")
H8_SOLVER_DESCRIPTION = "plane --direct"
REFERENCE_COMMIT = spatial.REFERENCE_COMMIT
HISTORICAL_BINARY_SHA256 = spatial.HISTORICAL_BINARY_SHA256

# Physical protocol thresholds remain unchanged.
MECHANICAL_TOLERANCE = spatial.MECHANICAL_TOLERANCE
DAMAGE_TOLERANCE = spatial.DAMAGE_TOLERANCE
FORCE_BALANCE_ABS_TOL_N = spatial.FORCE_BALANCE_ABS_TOL_N
FORCE_BALANCE_REL_TOL = spatial.FORCE_BALANCE_REL_TOL
ENERGY_ABS_TOL_J = spatial.ENERGY_ABS_TOL_J
ENERGY_REL_TOL = spatial.ENERGY_REL_TOL
ELASTIC_ABS_TOL_J = spatial.ELASTIC_ABS_TOL_J
ELASTIC_REL_TOL = spatial.ELASTIC_REL_TOL
PRE_PEAK_GAP_RATIO_MAX = spatial.PRE_PEAK_GAP_RATIO_MAX
GLOBAL_GAP_RATIO_MAX = spatial.GLOBAL_GAP_RATIO_MAX
CHECK_FRACTIONS = (0.5, 0.75, 0.9, 0.95, 1.0)
SCALAR_FIELDS = (
    "force_N", "cmod_m", "elastic_J", "fracture_J",
    "work_trapezoid_J", "work_gap_J",
)
ENERGY_FIELDS = ("elastic_J", "fracture_J", "work_trapezoid_J", "work_gap_J")

# Frozen plan: nested bisection inside 0.90--0.95 only.
WINDOW_LOW = 0.90
WINDOW_HIGH = 0.95
REFINEMENT_DEPTH = 3
TARGET_GRID_RESOLUTION = 0.00625
LOCK_PATH = Path("/tmp/catory-heavy.lock")
DEFAULT_SOLVE_TIMEOUT_S = 86400.0
CHILD_TIMEOUT_MARGIN_S = 120.0
MEMORY_ESTIMATE_BYTES = 256 * 1024 * 1024
MEMORY_SAFETY_FACTOR = 2
MEMORY_RESERVE_BYTES = 1024 * 1024 * 1024
MEMORY_MINIMUM_REQUIRED_BYTES = 4 * 1024 * 1024 * 1024
MEMORY_REQUIRED_BYTES = max(
    MEMORY_MINIMUM_REQUIRED_BYTES,
    int(math.ceil(MEMORY_ESTIMATE_BYTES * MEMORY_SAFETY_FACTOR))
    + MEMORY_RESERVE_BYTES)
SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES = 4 * 1024 * 1024 * 1024
PYTHON_REPLAY_MEASURED_MIB = 170
SOLVER_PEAK_MEASURED_KIB = 38360

# Diagnostic comparison thresholds fixed before measurement.  Absolute
# floors are reporting sensitivities (1 mN, 1 nm, 1 uJ); relative tolerances
# are dimensionless.  Prefix agreement uses the existing coherence scales
# because up to 0.90 the sequence of load steps is identical to baseline.
DIAGNOSTIC_ABS = {
    "force_N": 1e-3,
    "cmod_m": 1e-9,
    "energy_J": 1e-6,
}
STABILITY_REL = 5e-2
CONVERGENCE_REL = 1e-2
PREFIX_ABS = {
    "force_N": 1e-6,
    "cmod_m": 1e-12,
    "energy_J": 1e-9,
}
PREFIX_REL = 1e-9
DROP_DETECTION_ABS_N = 1e-3
DROP_DETECTION_REL = 1e-9
DROP_TIE_ABS_N = 1e-3
DROP_TIE_REL = 1e-6
MONOTONIC_TIE_REL = 1e-6

EXPECTED_MATERIAL = [37000000000.0, 0.21]
HISTORICAL_REFUSALS = (
    {
        "label": "h8_direct_initial_attempt",
        "fraction": 0.95,
        "iteration": 38,
        "newton": 50,
        "fixed_damage_newton_residual": 1.61e-10,
        "accepted_history": False,
        "source": "mesh_refinement/README.md",
    },
    {
        "label": "h8_full_load_refusal_d1ddcd1",
        "fraction": 1.0,
        "iteration": 60,
        "newton": 50,
        "residual": 2.2905756678755175e-10,
        "input_sha256": MODEL_SHA256,
        "solver_sha256": (
            "3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab"),
        "accepted_history": False,
        "source": "mesh_refinement/README.md",
    },
)
BASELINE_PUBLISHED = {
    "peak_force_N": 2445.5628289103815,
    "peak_fraction": 0.9,
    "final_force_N": 1117.714816798865,
}

def _number(value, label):
    return spatial._number(value, label)

def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _canonical_json_sha256(value):
    raw = json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return _sha256_bytes(raw)

def _bisect_grid(depth):
    points = set(BASE_FRACTIONS)
    for _ in range(depth):
        inside = sorted(
            point for point in points
            if WINDOW_LOW - 1e-12 <= point <= WINDOW_HIGH + 1e-12)
        for left, right in zip(inside, inside[1:]):
            points.add(round((left + right) / 2.0, 12))
    return tuple(sorted(points))

NESTED_GRIDS = {
    "baseline": BASE_FRACTIONS,
    **{f"bisect-{depth}": _bisect_grid(depth)
       for depth in range(1, REFINEMENT_DEPTH + 1)},
}
NESTED_ORDER = tuple(NESTED_GRIDS)
RUNNABLE_LEVELS = tuple(name for name in NESTED_ORDER if name != "baseline")
EXTRA_FRACTIONS = {
    name: tuple(frac for frac in grid
                if not any(abs(frac - base) <= 1e-12
                           for base in BASE_FRACTIONS))
    for name, grid in NESTED_GRIDS.items()}

def _window_intervals(grid):
    inside = sorted(
        frac for frac in grid
        if WINDOW_LOW - 1e-12 <= frac <= WINDOW_HIGH + 1e-12)
    return list(zip(inside, inside[1:]))

def _check_plan_geometry():
    for name, grid in NESTED_GRIDS.items():
        if not spatial._matches_grid(grid, tuple(sorted(grid))):
            raise ValueError(f"{name}: grid is not sorted")
        for base in BASE_FRACTIONS:
            if not any(abs(frac - base) <= 1e-12 for frac in grid):
                raise ValueError(f"{name}: baseline fraction {base} missing")
        for extra in EXTRA_FRACTIONS[name]:
            if not WINDOW_LOW + 1e-12 < extra < WINDOW_HIGH - 1e-12:
                raise ValueError(f"{name}: extra fraction outside jump window")
    for previous_name, next_name in zip(NESTED_ORDER, NESTED_ORDER[1:]):
        previous, following = NESTED_GRIDS[previous_name], NESTED_GRIDS[next_name]
        if not all(any(abs(old - frac) <= 1e-12 for frac in following)
                   for old in previous):
            raise ValueError("nested grids are not supersets")
        if len(following) <= len(previous):
            raise ValueError("nested levels must strictly add fractions")

_check_plan_geometry()

def criteria_manifest():
    return {
        "fixed_before_measurement": True,
        "physical_protocol_unchanged": {
            "mechanical_residual_max": MECHANICAL_TOLERANCE,
            "damage_residual_max": DAMAGE_TOLERANCE,
            "force_balance_abs_N": FORCE_BALANCE_ABS_TOL_N,
            "force_balance_rel": FORCE_BALANCE_REL_TOL,
            "energy_abs_J": ENERGY_ABS_TOL_J,
            "energy_rel": ENERGY_REL_TOL,
            "elastic_abs_J": ELASTIC_ABS_TOL_J,
            "elastic_rel": ELASTIC_REL_TOL,
            "prepeak_gap_max": PRE_PEAK_GAP_RATIO_MAX,
            "global_gap_max": GLOBAL_GAP_RATIO_MAX},
        "identity": {
            "specimen": SPECIMEN, "h_m": H8_M, "model_sha256": MODEL_SHA256,
            "level_input_sha256": dict(LEVEL_INPUT_SHA256),
            "solver_sha256": H8_SOLVER_SHA256,
            "baseline_stdout_sha256": H8_STDOUT_SHA256,
            "baseline_file_sha256": H8_DIRECT_SHA256,
            "baseline_canonical_sha256": H8_DIRECT_CANONICAL_SHA256,
            "mesh_points_sha256": H8_MESH["points_sha256"],
            "mesh_cells_sha256": H8_MESH["cells_sha256"],
            "nodes": H8_MESH["nodes"], "triangles": H8_MESH["triangles"],
            "platen_nodes": list(H8_MESH["platen_nodes"])},
        "diagnostic_comparison": {
            "units": {"force_N": "N", "cmod_m": "m", "energies_J": "J",
                      "fractions_grid_resolution": "dimensionless fraction"},
            "absolute_sensitivities": dict(DIAGNOSTIC_ABS),
            "relative_tolerances": {"stability": STABILITY_REL,
                                    "convergence": CONVERGENCE_REL},
            "prefix_agreement_up_to_0_90": {
                "fractions": "all common fractions <= 0.90",
                "force_N_abs": PREFIX_ABS["force_N"],
                "cmod_m_abs": PREFIX_ABS["cmod_m"],
                "energy_J_abs": PREFIX_ABS["energy_J"],
                "relative": PREFIX_REL,
                "reason": "same load-step sequence up to 0.90; differences "
                          "can only be solver roundoff or non-determinism"},
            "dominant_drop": {
                "definition": "largest positive consecutive force drop over "
                              "the whole path, not only inside the window; "
                              "ties keep earliest",
                "detection_abs_N": DROP_DETECTION_ABS_N,
                "detection_rel": DROP_DETECTION_REL,
                "quasi_tie_abs_N": DROP_TIE_ABS_N,
                "quasi_tie_rel": DROP_TIE_REL,
                "absent_drop_rule": "absent drop fails localization, "
                                    "stability and convergence",
                "inside_window": [WINDOW_LOW, WINDOW_HIGH],
                "target_grid_resolution": TARGET_GRID_RESOLUTION},
            "localization": {"rule": "all four levels have a present, "
                "unambiguous dominant drop inside [0.90, 0.95] and the "
                "finest grid resolution is at most target_grid_resolution"},
            "stability": {"rule": "each of 0->1, 1->2, 2->3 has nested drop "
                "brackets, drop amplitude and all common-fraction force/CMOD/"
                "energies within stability tolerance; prefix agreement <=0.90"},
            "convergence": {
                "rule": "all three successive pairs satisfy stricter "
                        "convergence tolerance, bracket nesting, amplitude, "
                        "prefix agreement, and every normalised change per "
                        "metric does not increase across 0->1->2->3",
                "monotonic_tie_rel": MONOTONIC_TIE_REL,
                "not_general_proof": "a passing diagnostic does not prove "
                                     "load-step or spatial convergence"},
            "rationale": "thresholds are fixed before results; SI absolute "
                         "floors are reporting sensitivities (1 mN, 1 nm, "
                         "1 uJ), relative tolerances are dimensionless (5% "
                         "stability aligned with the existing energy "
                         "diagnostic, 1% convergence); comparisons use "
                         "max(|a|,|b|) with zero-safe floors"},
        "not_claimed": ["no general load-step convergence order or proof",
                        "no spatial convergence claim",
                        "no closed energy balance",
                        "no experimental validation",
                        "no repeatability estimate"]}

def build_plan():
    levels = []
    for name in NESTED_ORDER:
        grid = NESTED_GRIDS[name]
        intervals = _window_intervals(grid)
        widths = [round(right - left, 12) for left, right in intervals]
        levels.append({
            "level": name,
            "depth": 0 if name == "baseline" else int(name.split("-")[1]),
            "steps": len(grid),
            "extra_fractions": list(EXTRA_FRACTIONS[name]),
            "fractions": [round(frac, 12) for frac in grid],
            "window_intervals": [[round(a, 12), round(b, 12)]
                                 for a, b in intervals],
            "max_window_grid_resolution": max(widths, default=None)})
    return {
        "study": "Ep121 h8 nested load-step refinement pilot",
        "status": "frozen_plan_no_measurement",
        "refinement_axis": "load_step_nested_h8",
        "model_identity": {
            "specimen": SPECIMEN, "level": H8_LEVEL, "h_m": H8_M,
            "model_sha256": MODEL_SHA256,
            "level_input_sha256": dict(LEVEL_INPUT_SHA256),
            "solver_sha256": H8_SOLVER_SHA256,
            "baseline_stdout_sha256": H8_STDOUT_SHA256,
            "baseline_file_sha256": H8_DIRECT_SHA256,
            "baseline_canonical_sha256": H8_DIRECT_CANONICAL_SHA256,
            "nodes": H8_MESH["nodes"], "triangles": H8_MESH["triangles"],
            "points_sha256": H8_MESH["points_sha256"],
            "cells_sha256": H8_MESH["cells_sha256"],
            "max_edge_m": H8_MESH["max_edge_m"],
            "driven_nodes": H8_MESH["driven_nodes"],
            "driven_span_m": H8_MESH["driven_span_m"],
            "platen_nodes": list(H8_MESH["platen_nodes"]),
            "geometry_m": dict(GEOMETRY),
            "thickness_m": GEOMETRY["thickness"],
            "material_E_Pa_nu": list(EXPECTED_MATERIAL),
            "at2": [GC, ELL, ETA]},
        "protocol": {
            "specimen": SPECIMEN, "geometry_m": dict(GEOMETRY),
            "gc_J_m2": GC, "ell_m": ELL, "eta": ETA,
            "final_travel_m": TRAVEL_M, "requested_width_m": WIDTH_M,
            "baseline_steps": STEPS,
            "baseline_fractions": list(BASE_FRACTIONS),
            "unilateral": True, "align_pad": True, "solver": "direct",
            "mechanical_tolerance": MECHANICAL_TOLERANCE,
            "damage_tolerance": DAMAGE_TOLERANCE,
            "jump_window": [WINDOW_LOW, WINDOW_HIGH],
            "timeout_s": DEFAULT_SOLVE_TIMEOUT_S,
            "reference_commit": REFERENCE_COMMIT,
            "historical_binary_sha256": HISTORICAL_BINARY_SHA256},
        "nested_levels": levels, "criteria": criteria_manifest(),
        "historical_refusals_preserved": list(HISTORICAL_REFUSALS),
        "limitations": list(_limitations())}

def _limitations():
    return [
        "All cases share one h = 8 mm mesh; this is not a spatial study.",
        "Only the load grid changes inside 0.90--0.95; parameters stay frozen.",
        "The accepted baseline is one direct run; earlier refusals stay refused.",
        "Dominant drop is searched over the whole path; outside window fails.",
        "Diagnostic thresholds are fixed before measurement and never relaxed.",
        "No general convergence proof, closed balance, repeatability or "
        "experimental validation is claimed.",
        "Raw fields stay outside the repository; no private paths are stored."]

def generate_model(geometry=None, level="baseline"):
    """Build the exact Blood input model for a level without running solver."""
    if level not in NESTED_GRIDS:
        raise ValueError(f"unknown level {level!r}")
    from elastic import beam
    geom = dict(GEOMETRY if geometry is None else geometry)
    if geom != GEOMETRY:
        raise ValueError("geometry differs from the frozen Ep121 h8 protocol")
    grid = NESTED_GRIDS[level]
    model, _, _, _, _ = beam(
        geom, H8_M, at2=(GC, ELL, ETA), fractions=grid, spectral=True,
        platen_width=WIDTH_M)
    points = model.mesh.points
    pad = [i for i, (x, y) in enumerate(points)
           if y == geom["height"] and abs(x) <= WIDTH_M / 2.0]
    if pad != H8_MESH["platen_nodes"]:
        raise ValueError("generated platen nodes differ from frozen h8 mesh")
    for index in pad:
        model.at2_platen(index, uy=-TRAVEL_M)
    text = model.to_text()
    digest = _sha256_bytes(text.encode("utf-8"))
    if digest != LEVEL_INPUT_SHA256[level]:
        raise ValueError(
            f"generated {level} model SHA-256 differs from frozen input hash")
    return {
        "level": level, "text": text, "sha256": digest,
        "fractions": [round(frac, 12) for frac in grid],
        "geometry_m": geom, "nodes": len(points),
        "triangles": len(model.mesh.cells), "platen_nodes": pad,
        "points_sha256": spatial._mesh_sha256(
            [list(point) for point in points]),
        "cells_sha256": spatial._mesh_sha256(
            [list(cell) for cell in model.mesh.cells])}


def _require_baseline_dict(data):
    if not isinstance(data, dict):
        raise ValueError("h8_direct baseline must be an object")
    required = (
        "level", "solver", "solver_sha256", "input_sha256", "stdout_sha256",
        "fractions", "fractions_exact_frozen_grid", "final_travel_m",
        "mechanical_tolerance", "damage_tolerance", "per_step", "peak",
        "final", "acceptance", "residuals", "energy", "max_damage",
        "final_damage_max", "irreversible_node_by_node",
        "max_mechanical_residual", "max_damage_residual",
        "max_abs_force_imbalance_N", "max_tensile_pad_N", "min_pad_gap_m",
        "max_negative_damage_change",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"h8_direct missing {key}")
    if _canonical_json_sha256(data) != H8_DIRECT_CANONICAL_SHA256:
        raise ValueError("h8_direct canonical JSON SHA-256 changed")
    if data["level"] != H8_LEVEL or data["solver"] != H8_SOLVER_DESCRIPTION:
        raise ValueError("h8_direct level or solver changed")
    if data["solver_sha256"] != H8_SOLVER_SHA256:
        raise ValueError("h8_direct solver SHA-256 changed")
    if data["input_sha256"] != MODEL_SHA256:
        raise ValueError("h8_direct input SHA-256 changed")
    if data["stdout_sha256"] != H8_STDOUT_SHA256:
        raise ValueError("h8_direct stdout SHA-256 changed")
    if not spatial._matches_grid(data["fractions"], BASE_FRACTIONS):
        raise ValueError("h8_direct fractions changed")
    rows = data["per_step"]
    if not isinstance(rows, list) or len(rows) != STEPS:
        raise ValueError("h8_direct must contain exactly 20 steps")
    if any(row.get("fraction") != BASE_FRACTIONS[i]
           for i, row in enumerate(rows)):
        raise ValueError("h8_direct per-step fractions changed")
    if data["mechanical_tolerance"] != MECHANICAL_TOLERANCE:
        raise ValueError("h8_direct mechanical tolerance changed")
    if data["damage_tolerance"] != DAMAGE_TOLERANCE:
        raise ValueError("h8_direct damage tolerance changed")
    if data["max_mechanical_residual"] > MECHANICAL_TOLERANCE:
        raise ValueError("h8_direct exceeds mechanical residual criterion")
    if data["max_damage_residual"] > DAMAGE_TOLERANCE:
        raise ValueError("h8_direct exceeds damage residual criterion")
    return data

def validate_h8_direct(data):
    return _require_baseline_dict(data)

def load_h8_direct(path=H8_DIRECT_PATH):
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read h8_direct baseline: {path}") from error
    if _sha256_bytes(raw) != H8_DIRECT_SHA256:
        raise ValueError("h8_direct.json file SHA-256 changed")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("h8_direct.json is not valid JSON") from error
    return _require_baseline_dict(data)

def validate_refined_case(case, *, name="case", level=None):
    """Reuse the published spatial validator with the level's nested grid."""
    if level is None:
        level = name
    if level not in NESTED_GRIDS:
        raise ValueError(f"{name}: unknown level {level!r}")
    grid = NESTED_GRIDS[level]
    old_steps, old_fractions = spatial.STEPS, spatial.FRACTIONS
    spatial.STEPS = len(grid)
    spatial.FRACTIONS = tuple(grid)
    try:
        validated = spatial.validate_case(case, name=name, level=H8_LEVEL)
    finally:
        spatial.STEPS = old_steps
        spatial.FRACTIONS = old_fractions
    result = dict(validated)
    result["logical_level"] = level
    return result

def parse_raw_case(level, stdout_text, stderr_text=""):
    """Rebuild the simulation case from durable raw plane stdout without solving."""
    if level not in NESTED_GRIDS:
        raise ValueError(f"unknown level {level!r}")
    from elastic import beam
    grid = tuple(NESTED_GRIDS[level])
    model, left, right, top, (lip_a, lip_b) = beam(
        GEOMETRY, H8_M, at2=(GC, ELL, ETA), fractions=grid, spectral=True,
        platen_width=WIDTH_M)
    points = [list(point) for point in model.mesh.points]
    cells = [list(cell) for cell in model.mesh.cells]
    pad = [i for i, (x, y) in enumerate(points)
           if y == GEOMETRY["height"] and abs(x) <= WIDTH_M / 2.0]
    if pad != H8_MESH["platen_nodes"]:
        raise ValueError("parsed platen nodes differ from frozen h8 mesh")
    for index in pad:
        model.at2_platen(index, uy=-TRAVEL_M)
    digest = _sha256_bytes(model.to_text().encode("utf-8"))
    if digest != LEVEL_INPUT_SHA256[level]:
        raise ValueError("parsed model SHA-256 differs from frozen level input")
    result = model._read(stdout_text, "ldlt", stderr=stderr_text)
    crown = [i for i, (x, y) in enumerate(points)
             if y == GEOMETRY["notch_depth"]
             and abs(x) <= GEOMETRY["notch_width"] / 2.0]
    if len(result.fraction_history) != len(grid):
        raise ValueError("parsed fraction count differs from frozen grid")
    history = []
    work = last_force = last_travel = 0.0
    for step in result.fraction_history:
        nodes = step.nodes
        if len(nodes) != len(points):
            raise ValueError("parsed node count differs from frozen mesh")
        force = -math.fsum(nodes[i].ry_N for i in pad)
        current = TRAVEL_M * step.fraction
        work += (current - last_travel) * (force + last_force) / 2.0
        last_force, last_travel = force, current
        worst = max(range(len(nodes)), key=lambda i: nodes[i].damage)
        history.append({
            "travel_m": current, "force_N": force,
            "cmod_m": nodes[lip_b].ux_m - nodes[lip_a].ux_m,
            "left_N": nodes[left].ry_N, "right_N": nodes[right].ry_N,
            "tensile_pad_N": math.fsum(
                max(0.0, nodes[i].ry_N) for i in pad),
            "max_damage": nodes[worst].damage,
            "maximum_at_m": points[worst],
            "crown_damage": max(nodes[i].damage for i in crown),
            "pad_damage": max(nodes[i].damage for i in pad),
            "support_damage": max(nodes[left].damage, nodes[right].damage),
            "work_trapezoid_J": work,
            "elastic_J": step.elastic_energy_J,
            "fracture_J": step.fracture_energy_J,
            "work_gap_J": math.fsum(
                (work, -step.elastic_energy_J, -step.fracture_energy_J)),
            "force_imbalance_N": math.fsum(
                (nodes[left].ry_N, nodes[right].ry_N, -force)),
            "pad_gap_m": [-current - nodes[i].uy_m for i in pad],
            "pad_compression_N": [-nodes[i].ry_N for i in pad],
            "damage": [node.damage for node in nodes],
            "alternations": step.alternations,
            "mechanical_residual": step.mechanical_residual,
            "damage_residual": step.damage_residual,
        })
    return {
        "specimen": SPECIMEN, "geometry_m": dict(GEOMETRY), "h_m": H8_M,
        "spectral": True, "at2": [GC, ELL, ETA], "method": "direct",
        "bilateral_loading": False, "requested_width_m": WIDTH_M,
        "driven_nodes": len(pad),
        "driven_span_m": 2.0 * max(abs(points[i][0]) for i in pad),
        "platen_nodes": pad, "points": points, "cells": cells,
        "history": history, "level": level, "illustrative": True}


def row_fraction_values(rows):
    if not isinstance(rows, list) or not rows:
        return None
    final = _number(rows[-1]["travel_m"], "final travel")
    if final <= 0:
        return None
    fractions = []
    for row in rows:
        if not isinstance(row, dict) or "travel_m" not in row:
            return None
        travel = _number(row["travel_m"], "travel")
        if not 0 < travel <= final:
            return None
        fractions.append(travel / final)
    if any(not b > a for a, b in zip(fractions, fractions[1:])):
        return None
    return fractions

def _safe_ratio(numerator, denominator, floor=0.0):
    if abs(denominator) <= floor:
        return None
    return numerator / denominator

def _matching_row(rows, fractions, target, tolerance=1e-12):
    best = None
    for row, fraction in zip(rows, fractions):
        error = abs(fraction - target)
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, row, fraction)
    return None if best is None else (best[1], best[2])

def dominant_drop(rows, fractions):
    candidates = []
    for index in range(1, len(rows)):
        before, after = rows[index - 1], rows[index]
        drop = before["force_N"] - after["force_N"]
        scale = max(abs(before["force_N"]), abs(after["force_N"]))
        if drop > max(DROP_DETECTION_ABS_N, DROP_DETECTION_REL * scale):
            candidates.append((index, before, after, drop))
    base = {"status": "absent", "present": False, "ambiguous": False,
            "before_fraction": None, "after_fraction": None,
            "before_force_N": None, "after_force_N": None, "drop_N": None,
            "relative_drop": None, "grid_resolution": None,
            "inside_window": False, "grid_resolution_within_target": False,
            "candidate_count": len(candidates), "quasi_tie_count": 0}
    if not candidates:
        return base
    best = max(candidates, key=lambda item: item[3])
    tie_tolerance = max(DROP_TIE_ABS_N, DROP_TIE_REL * abs(best[3]))
    tied = [item for item in candidates if item[0] != best[0]
            and abs(item[3] - best[3]) <= tie_tolerance]
    left, right = fractions[best[0] - 1], fractions[best[0]]
    resolution = round(right - left, 12)
    inside = left >= WINDOW_LOW - 1e-12 and right <= WINDOW_HIGH + 1e-12
    return {
        "status": "present", "present": True, "ambiguous": bool(tied),
        "before_fraction": round(left, 12), "after_fraction": round(right, 12),
        "before_force_N": best[1]["force_N"],
        "after_force_N": best[2]["force_N"], "drop_N": best[3],
        "relative_drop": _safe_ratio(best[3], best[1]["force_N"],
                                     DROP_DETECTION_ABS_N),
        "grid_resolution": resolution, "inside_window": inside,
        "grid_resolution_within_target": bool(
            inside and resolution <= TARGET_GRID_RESOLUTION + 1e-12),
        "candidate_count": len(candidates), "quasi_tie_count": len(tied)}

def _state_from_row(row, fraction):
    stored = row["elastic_J"] + row["fracture_J"]
    work = row["work_trapezoid_J"]
    gap = row["work_gap_J"]
    return {
        "fraction": fraction,
        "force_N": row["force_N"],
        "cmod_m": row["cmod_m"],
        "elastic_J": row["elastic_J"],
        "fracture_J": row["fracture_J"],
        "work_trapezoid_J": work,
        "work_gap_J": gap,
        "gap_rel_stored": _safe_ratio(gap, stored),
        "gap_rel_work": _safe_ratio(gap, work),
    }

def _window_profile(rows, fractions):
    profile = []
    for row, fraction in zip(rows, fractions):
        if WINDOW_LOW - 1e-12 <= fraction <= WINDOW_HIGH + 1e-12:
            item = _state_from_row(row, round(fraction, 12))
            item["mechanical_residual"] = row.get("mechanical_residual")
            item["damage_residual"] = row.get("damage_residual")
            item["max_damage"] = row.get("max_damage")
            profile.append(item)
    return profile

def _energy_and_acceptance(rows, fractions, peak_index, case=None):
    max_fracture = None if case is None else 0.0
    max_elastic = max_gap = 0.0
    stored_entries, work_entries = [], []
    previous_travel = previous_force = recomputed_work = 0.0
    for row, fraction in zip(rows, fractions):
        travel = row.get("travel_m", fraction * TRAVEL_M)
        recomputed_work += (
            (travel - previous_travel) * (row["force_N"] + previous_force) / 2.0)
        previous_travel, previous_force = travel, row["force_N"]
        stored = row["elastic_J"] + row["fracture_J"]
        if stored != 0:
            signed = row["work_gap_J"] / stored
            stored_entries.append((abs(signed), signed, fraction))
        work = row["work_trapezoid_J"]
        if work != 0:
            signed_work = row["work_gap_J"] / work
            work_entries.append((abs(signed_work), signed_work, fraction))
        max_elastic = max(max_elastic, abs(
            0.5 * row["force_N"] * travel - row["elastic_J"]))
        max_gap = max(max_gap, abs(row["work_trapezoid_J"] - row["elastic_J"]
                                   - row["fracture_J"] - row["work_gap_J"]))
        if case is not None:
            max_fracture = max(max_fracture, abs(
                spatial.fracture_energy(case, row["damage"])
                - row["fracture_J"]))
    if not stored_entries or not work_entries:
        raise ValueError("non-positive energies prevent gap ratios")
    max_stored = max(stored_entries, key=lambda item: item[0])
    max_work = max(work_entries, key=lambda item: item[0])
    max_prepeak = max((entry for entry in stored_entries
                       if entry[2] <= fractions[peak_index] + 1e-12),
                      key=lambda item: item[0])
    energy = {
        "recomputed_work_trapezoid_J": recomputed_work,
        "max_work_trapezoid_discrepancy_J": abs(
            recomputed_work - rows[-1]["work_trapezoid_J"]),
        "max_fracture_recomputation_discrepancy_J": max_fracture,
        "max_elastic_half_force_travel_discrepancy_J": max_elastic,
        "max_signed_gap_recomputation_discrepancy_J": max_gap,
        "max_gap_rel_stored": max_stored[0],
        "max_gap_rel_stored_signed": max_stored[1],
        "max_gap_rel_stored_fraction": max_stored[2],
        "max_gap_rel_work": max_work[0],
        "max_gap_rel_work_signed": max_work[1],
        "max_gap_rel_work_fraction": max_work[2],
        "raw_damage_fields_available": case is not None,
        "max_relative_definition": "absolute relative gap; signed value and "
                                   "fraction at maximum",
        "gap_relative_denominator": "stored: gap/(elastic+fracture); "
                                    "work: gap/trapezoidal_work"}
    acceptance = {
        "peak_at_boundary": peak_index in (0, len(rows) - 1),
        "max_gap_rel_stored_over_path": max_stored[0],
        "max_gap_rel_stored_signed_at_max": max_stored[1],
        "max_gap_rel_stored_fraction": max_stored[2],
        "global_gap_within_5pct": max_stored[0] <= GLOBAL_GAP_RATIO_MAX,
        "max_gap_rel_stored_before_or_at_peak": max_prepeak[0],
        "max_gap_rel_stored_before_or_at_peak_signed": max_prepeak[1],
        "max_gap_rel_stored_before_or_at_peak_fraction": max_prepeak[2],
        "prepeak_gap_within_0_1pct": (
            max_prepeak[0] <= PRE_PEAK_GAP_RATIO_MAX)}
    return energy, acceptance

def _summarize_core(rows, fractions, *, case=None):
    peak_index = max(range(len(rows)), key=lambda i: rows[i]["force_N"])
    peak_row, final = rows[peak_index], rows[-1]
    energy, acceptance = _energy_and_acceptance(
        rows, fractions, peak_index, case=case)
    checkpoints = {}
    for target in CHECK_FRACTIONS:
        match = _matching_row(rows, fractions, target)
        if match is not None:
            row, fraction = match
            checkpoints[f"{target:g}"] = _state_from_row(row, fraction)
    return {
        "n_steps": len(rows),
        "fractions": [round(frac, 12) for frac in fractions],
        "peak": {
            "sample": peak_index + 1,
            "fraction": fractions[peak_index],
            "force_N": peak_row["force_N"],
            "travel_m": peak_row.get("travel_m", fractions[peak_index] * TRAVEL_M),
            "cmod_m": peak_row["cmod_m"],
            "at_boundary": peak_index in (0, len(rows) - 1),
            "max_damage": peak_row.get("max_damage"),
        },
        "final": {
            **_state_from_row(final, 1.0),
            "max_damage": final.get("max_damage"),
        },
        "dominant_drop": dominant_drop(rows, fractions),
        "checkpoints": checkpoints,
        "window_profile": _window_profile(rows, fractions),
        "energy": energy,
        "acceptance": acceptance,
    }

def summarize_h8_direct(data):
    _require_baseline_dict(data)
    rows = [dict(row, travel_m=row["fraction"] * TRAVEL_M)
            for row in data["per_step"]]
    fractions = [row["fraction"] for row in rows]
    summary = _summarize_core(rows, fractions)
    summary.update({
        "level": H8_LEVEL, "source": "h8_direct.json", "h_m": H8_M,
        "nodes": H8_MESH["nodes"], "triangles": H8_MESH["triangles"],
        "residuals": {
            "max_mechanical_residual": data["max_mechanical_residual"],
            "max_damage_residual": data["max_damage_residual"],
            "max_abs_force_imbalance_N": data["max_abs_force_imbalance_N"],
            "max_tensile_pad_N": data["max_tensile_pad_N"],
            "min_pad_gap_m": data["min_pad_gap_m"]},
        "irreversibility": {
            "damage_non_decreasing": data["irreversible_node_by_node"],
            "damage_decrease_count": 0,
            "max_damage_decrease": data["max_negative_damage_change"],
            "raw_damage_fields_available": False},
        "max_damage": data["max_damage"],
        "final_max_damage": data["final_damage_max"]})
    return summary

def summarize_refined_case(validated):
    case = validated["case"]
    rows = case["history"]
    fractions = row_fraction_values(rows)
    summary = _summarize_core(rows, fractions, case=case)
    max_damage = [row.get("max_damage", max(row["damage"])) for row in rows]
    summary["peak"]["max_damage"] = max_damage[summary["peak"]["sample"] - 1]
    summary["final"]["max_damage"] = max_damage[-1]
    summary.update({
        "level": validated["logical_level"], "h_m": validated["h_m"],
        "nodes": validated["mesh"]["nodes"],
        "triangles": validated["mesh"]["triangles"],
        "residuals": {
            "max_mechanical_residual": max(
                row["mechanical_residual"] for row in rows),
            "max_damage_residual": max(
                row["damage_residual"] for row in rows),
            "max_abs_force_imbalance_N": max(
                abs(row["force_imbalance_N"]) for row in rows),
            "max_tensile_pad_N": max(row["tensile_pad_N"] for row in rows),
            "min_pad_gap_m": min(
                (gap for row in rows for gap in row.get("pad_gap_m", [])),
                default=None)},
        "irreversibility": temporal.irreversibility(rows),
        "max_damage": max(max(row["damage"]) for row in rows),
        "final_max_damage": max(rows[-1]["damage"])})
    return summary

def _abs_floor(field):
    return DIAGNOSTIC_ABS["force_N"] if field == "force_N" else (
        DIAGNOSTIC_ABS["cmod_m"] if field == "cmod_m"
        else DIAGNOSTIC_ABS["energy_J"])

def _prefix_floor(field):
    return PREFIX_ABS["force_N"] if field == "force_N" else (
        PREFIX_ABS["cmod_m"] if field == "cmod_m" else PREFIX_ABS["energy_J"])

def _within(first, second, abs_tol, rel_tol):
    scale = max(abs(first), abs(second))
    return abs(first - second) <= abs_tol + rel_tol * scale

def _compare_common(prev_rows, prev_fractions, next_rows, next_fractions,
                    *, abs_floor, rel_tol, max_fraction=None):
    common_targets = [
        fraction for fraction in prev_fractions
        if max_fraction is None or fraction <= max_fraction + 1e-12]
    result = {}
    all_pass = True
    for field in SCALAR_FIELDS:
        floor = _prefix_floor(field) if abs_floor is None else _abs_floor(field)
        max_abs = 0.0
        max_norm = 0.0
        max_rel = None
        violations = 0
        samples = 0
        for target in common_targets:
            prev_match = _matching_row(
                prev_rows, prev_fractions, target, tolerance=1e-12)
            next_match = _matching_row(
                next_rows, next_fractions, target, tolerance=1e-12)
            if prev_match is None or next_match is None:
                all_pass = False
                violations += 1
                continue
            first = prev_match[0][field]
            second = next_match[0][field]
            difference = abs(first - second)
            scale = max(abs(first), abs(second))
            normalized = difference / max(scale, floor)
            relative = _safe_ratio(difference, scale)
            max_abs = max(max_abs, difference)
            max_norm = max(max_norm, normalized)
            if relative is not None:
                max_rel = relative if max_rel is None else max(max_rel, relative)
            samples += 1
            tolerance = (PREFIX_REL if abs_floor is None else rel_tol)
            if difference > floor + tolerance * scale:
                violations += 1
                all_pass = False
        result[field] = {
            "samples": samples,
            "max_abs_difference": max_abs,
            "max_relative_difference": max_rel,
            "max_normalised_change": max_norm,
            "violations": violations,
            "pass": violations == 0 and samples == len(common_targets),
        }
    return result, all_pass

def compare_to_baseline(baseline_summary, baseline_rows, refined_summary,
                        refined_rows):
    base_fractions = [row["fraction"] for row in baseline_rows]
    fractions = row_fraction_values(refined_rows)
    prefix_metrics, prefix_pass = _compare_common(
        baseline_rows, base_fractions, refined_rows, fractions,
        abs_floor=None, rel_tol=PREFIX_REL, max_fraction=WINDOW_LOW)
    common = {}
    for target in BASE_FRACTIONS:
        base_match = _matching_row(baseline_rows, base_fractions, target)
        case_match = _matching_row(refined_rows, fractions, target)
        if base_match is None or case_match is None:
            continue
        base_state = _state_from_row(base_match[0], base_match[1])
        state = _state_from_row(case_match[0], case_match[1])
        entry = {field: state[field] - base_state[field]
                 for field in SCALAR_FIELDS}
        entry["force_rel"] = _safe_ratio(
            entry["force_N"], base_state["force_N"])
        entry["cmod_rel"] = _safe_ratio(
            entry["cmod_m"], base_state["cmod_m"])
        for key in ("gap_rel_stored", "gap_rel_work"):
            entry[key] = (None if state[key] is None
                          or base_state[key] is None
                          else state[key] - base_state[key])
        common[f"{target:g}"] = entry
    base_peak, peak = baseline_summary["peak"], refined_summary["peak"]
    base_final, final = baseline_summary["final"], refined_summary["final"]
    final_diff = {field: final[field] - base_final[field]
                  for field in SCALAR_FIELDS}
    for key in ("gap_rel_stored", "gap_rel_work"):
        final_diff[key] = (None if final[key] is None or base_final[key] is None
                           else final[key] - base_final[key])
    expected = NESTED_GRIDS[refined_summary["level"]]
    return {
        "level": refined_summary["level"],
        "label": "refined minus baseline h8",
        "nested_superset": all(
            any(abs(frac - base_frac) <= 1e-12 for frac in fractions)
            for base_frac in BASE_FRACTIONS),
        "grid_matches_plan": spatial._matches_grid(fractions, expected),
        "fractions_added": [
            round(frac, 12) for frac in fractions
            if not any(abs(frac - base_frac) <= 1e-12
                       for base_frac in BASE_FRACTIONS)],
        "baseline_prefix_up_to_0_90": {
            "fractions": [round(frac, 12) for frac in base_fractions
                          if frac <= WINDOW_LOW + 1e-12],
            "metrics": prefix_metrics, "pass": prefix_pass},
        "common_fractions": common,
        "peak": {
            "force_difference_N": peak["force_N"] - base_peak["force_N"],
            "force_relative": _safe_ratio(
                peak["force_N"] - base_peak["force_N"], base_peak["force_N"]),
            "fraction_baseline": base_peak["fraction"],
            "fraction_case": peak["fraction"]},
        "final": final_diff,
        "dominant_drop": {"baseline": baseline_summary["dominant_drop"],
                          "refined": refined_summary["dominant_drop"]}}

def compare_successive(prev_summary, prev_rows, next_summary, next_rows):
    prev_fractions = row_fraction_values(prev_rows)
    next_fractions = row_fraction_values(next_rows)
    stability_metrics, stability_common = _compare_common(
        prev_rows, prev_fractions, next_rows, next_fractions,
        abs_floor=True, rel_tol=STABILITY_REL)
    convergence_metrics, convergence_common = _compare_common(
        prev_rows, prev_fractions, next_rows, next_fractions,
        abs_floor=True, rel_tol=CONVERGENCE_REL)
    prev_drop = prev_summary["dominant_drop"]
    next_drop = next_summary["dominant_drop"]
    both_present = prev_drop["present"] and next_drop["present"]
    bracket_nested = bool(
        both_present
        and next_drop["before_fraction"] >= prev_drop["before_fraction"] - 1e-12
        and next_drop["after_fraction"] <= prev_drop["after_fraction"] + 1e-12)
    if both_present:
        difference = abs(next_drop["drop_N"] - prev_drop["drop_N"])
        scale = max(abs(prev_drop["drop_N"]), abs(next_drop["drop_N"]))
        normalised = difference / max(scale, DROP_DETECTION_ABS_N)
        relative = _safe_ratio(difference, scale)
        amp_stability = _within(next_drop["drop_N"], prev_drop["drop_N"],
                                DROP_DETECTION_ABS_N, STABILITY_REL)
        amp_convergence = _within(next_drop["drop_N"], prev_drop["drop_N"],
                                  DROP_DETECTION_ABS_N, CONVERGENCE_REL)
    else:
        difference = normalised = relative = None
        amp_stability = amp_convergence = False
    normalized = {
        field: stability_metrics[field]["max_normalised_change"]
        for field in SCALAR_FIELDS}
    normalized["dominant_drop"] = normalised
    return {
        "previous_level": prev_summary["level"],
        "next_level": next_summary["level"],
        "both_drops_present": both_present, "bracket_nested": bracket_nested,
        "previous_bracket": [prev_drop["before_fraction"],
                             prev_drop["after_fraction"]],
        "next_bracket": [next_drop["before_fraction"],
                         next_drop["after_fraction"]],
        "amplitude": {
            "previous_drop_N": prev_drop["drop_N"],
            "next_drop_N": next_drop["drop_N"],
            "abs_difference_N": difference, "relative_difference": relative,
            "normalised_change": normalised,
            "stability_pass": amp_stability,
            "convergence_pass": amp_convergence},
        "common_fraction_stability": {
            "relative_tolerance": STABILITY_REL,
            "metrics": stability_metrics, "pass": stability_common},
        "common_fraction_convergence": {
            "relative_tolerance": CONVERGENCE_REL,
            "metrics": convergence_metrics, "pass": convergence_common},
        "normalised_changes": normalized,
        "stability_pass": bool(
            both_present and bracket_nested and amp_stability
            and stability_common
            and all(item["pass"] for item in stability_metrics.values())),
        "convergence_pass": bool(
            both_present and bracket_nested and amp_convergence
            and convergence_common
            and all(item["pass"] for item in convergence_metrics.values()))}

def _non_increasing(previous, current):
    if previous is None or current is None:
        return False
    tolerance = max(
        MONOTONIC_TIE_REL * max(abs(previous), abs(current)), 1e-12)
    return current <= previous + tolerance

def _evaluate_verdict(summaries, successive, prefix):
    present_all = all(name in summaries for name in NESTED_ORDER)
    prefix_pass_all = bool(
        present_all and len(prefix) == len(RUNNABLE_LEVELS)
        and all(item.get("pass") for item in prefix.values()))
    levels = {}
    for name in NESTED_ORDER:
        if name not in summaries:
            levels[name] = {"present": False}
            continue
        drop = summaries[name]["dominant_drop"]
        levels[name] = {
            "present": True, "dominant_drop_status": drop["status"],
            "dominant_drop_present": drop["present"],
            "dominant_drop_ambiguous": drop["ambiguous"],
            "inside_window": drop["inside_window"],
            "grid_resolution": drop["grid_resolution"],
            "grid_resolution_within_target": drop["grid_resolution_within_target"]}
    localization = bool(
        present_all and all(
            item.get("present") and item.get("dominant_drop_present")
            and not item.get("dominant_drop_ambiguous")
            and item.get("inside_window") for item in levels.values())
        and levels["bisect-3"]["grid_resolution"] is not None
        and levels["bisect-3"]["grid_resolution"]
        <= TARGET_GRID_RESOLUTION + 1e-12)
    stability = bool(
        present_all and prefix_pass_all
        and all(item.get("stability_pass") for item in successive.values()))
    monotonic = {}
    for metric in (*SCALAR_FIELDS, "dominant_drop"):
        values = [None if successive[key].get("normalised_changes") is None
                  else successive[key]["normalised_changes"].get(metric)
                  for key in successive]
        checks = [_non_increasing(values[i], values[i + 1])
                  for i in range(len(values) - 1)]
        monotonic[metric] = {
            "values": values, "pair_checks": checks,
            "non_increasing": bool(
                all(checks) and all(v is not None for v in values)
                and len(values) == len(RUNNABLE_LEVELS))}
    convergence = bool(
        present_all and prefix_pass_all
        and all(item.get("convergence_pass") for item in successive.values())
        and all(item["non_increasing"] for item in monotonic.values()))
    verdict = {
        "all_four_levels_present": present_all,
        "prefix_agreement_up_to_0_90_pass": prefix_pass_all,
        "localization_pass": localization, "stability_pass": stability,
        "convergence_pass": convergence,
        "global_pass": bool(present_all and prefix_pass_all and localization
                            and stability and convergence),
        "note": "diagnostic verdict on the frozen nested plan only; never a "
                "general convergence or experimental validation proof"}
    return {"levels": levels, "baseline_prefix_up_to_0_90": prefix,
            "monotonic": monotonic, "verdict": verdict}

def _build_report_cases(cases):
    if not isinstance(cases, dict) or "baseline" not in cases:
        raise ValueError("a baseline case (h8_direct.json) is required")
    baseline_data = _require_baseline_dict(cases["baseline"])
    baseline_summary = summarize_h8_direct(baseline_data)
    baseline_rows = [
        dict(row, travel_m=row["fraction"] * TRAVEL_M)
        for row in baseline_data["per_step"]]
    summaries = {"baseline": baseline_summary}
    rows_by_level = {"baseline": baseline_rows}
    comparisons = {}
    for name, case in cases.items():
        if name == "baseline":
            continue
        if name not in RUNNABLE_LEVELS:
            raise ValueError(f"unknown refined level {name!r}")
        validated = validate_refined_case(case, name=name, level=name)
        summary = summarize_refined_case(validated)
        summaries[name] = summary
        rows_by_level[name] = case["history"]
        comparisons[name] = compare_to_baseline(
            baseline_summary, baseline_rows, summary, case["history"])
        if not comparisons[name]["nested_superset"]:
            raise ValueError(f"{name}: refined grid is not a nested superset")
        if not comparisons[name]["grid_matches_plan"]:
            raise ValueError(f"{name}: refined grid does not match frozen plan")
    successive = {}
    for previous, following in zip(NESTED_ORDER, NESTED_ORDER[1:]):
        key = f"{previous}->{following}"
        if previous in summaries and following in summaries:
            successive[key] = compare_successive(
                summaries[previous], rows_by_level[previous],
                summaries[following], rows_by_level[following])
        else:
            successive[key] = {
                "previous_level": previous, "next_level": following,
                "status": "missing_level", "stability_pass": False,
                "convergence_pass": False, "bracket_nested": False,
                "both_drops_present": False, "normalised_changes": None,
                "amplitude": {"stability_pass": False,
                              "convergence_pass": False}}
    prefix = {name: comparisons[name]["baseline_prefix_up_to_0_90"]
              for name in RUNNABLE_LEVELS if name in comparisons}
    evaluation = _evaluate_verdict(summaries, successive, prefix)
    plan = build_plan()
    return {
        "specimen": SPECIMEN, "simulated_aggregates_only": True,
        "refinement_axis": "load_step_nested_h8",
        "measurement_status": (
            "reported_cases" if comparisons else "baseline_only_plan"),
        "protocol": dict(
            plan["protocol"], geometry_m=dict(GEOMETRY),
            coherence_tolerances=criteria_manifest()[
                "physical_protocol_unchanged"],
            scientific_energy_criteria={
                "prepeak_gap_max": PRE_PEAK_GAP_RATIO_MAX,
                "global_gap_max": GLOBAL_GAP_RATIO_MAX},
            jump_window=[WINDOW_LOW, WINDOW_HIGH],
            target_grid_resolution=TARGET_GRID_RESOLUTION,
            nested_levels={item["level"]: list(item["fractions"])
                           for item in plan["nested_levels"]},
            model_identity=dict(plan["model_identity"])),
        "criteria": plan["criteria"],
        "historical_refusals_preserved": list(HISTORICAL_REFUSALS),
        "cases": summaries, "comparisons_vs_baseline": comparisons,
        "successive_comparisons": successive, "evaluations": evaluation,
        "verdict": evaluation["verdict"],
        "limitations": list(_limitations())}

def build_report(cases):
    return _build_report_cases(cases)

def _level_command(archive, binary, output, comparison, *, level, timeout):
    if level not in RUNNABLE_LEVELS:
        raise ValueError(f"unknown refined level {level!r}")
    command = [
        sys.executable,
        str(STUDY_DIR / "bending_path.py"),
        str(archive), str(output),
        "--comparison", str(comparison),
        "--specimen", SPECIMEN,
        "--unilateral", "--align-pad",
        "--gc", repr(GC), "--travel", repr(TRAVEL_M),
        "--steps", str(STEPS), "--h", repr(H8_M),
        "--timeout", repr(float(timeout)),
        "--binary", str(binary),
    ]
    extra = EXTRA_FRACTIONS[level]
    if extra:
        command.extend(
            ["--extra-fractions", *[repr(float(frac)) for frac in extra]])
    return command

def _check_work_dir(path):
    resolved = Path(path).resolve()
    root = REPO_ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise ValueError(
            "work directory must be outside the repository; raw simulation "
            "fields are not committed")
    return resolved

class LockBusy(RuntimeError):
    """The non-blocking exclusive heavy lock is already held."""

class RunRefused(RuntimeError):
    """First refusal or failure in a one-level launch."""

class NonBlockingLock:
    """Locally acquired exclusive flock, never inferred from an fd."""

    def __init__(self, path=LOCK_PATH):
        self.path = Path(path)
        self.fd = None

    def acquire(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            os.close(fd)
            raise LockBusy(
                f"heavy lock {self.path} is already held") from error
        self.fd = fd
        return fd

    def release(self):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None

def preflight_memory(*, meminfo_text=None, proc_cgroup_text=None,
                     cgroup_root=Path("/sys/fs/cgroup")):
    try:
        if meminfo_text is None:
            meminfo_text = Path("/proc/meminfo").read_text()
        if proc_cgroup_text is None:
            proc_cgroup_text = Path("/proc/self/cgroup").read_text()
    except OSError as error:
        raise memory_guard.PreflightError("cannot read host memory data") from error
    host_total, host_available = memory_guard.parse_meminfo(meminfo_text)
    cgroup = memory_guard.read_cgroup_memory(
        cgroup_root, memory_guard.parse_proc_cgroup(proc_cgroup_text))
    values = [host_available]
    if cgroup["effective_headroom_bytes"] is not None:
        values.append(cgroup["effective_headroom_bytes"])
    effective = min(values)
    if effective < MEMORY_REQUIRED_BYTES:
        raise memory_guard.PreflightError(
            "memory preflight refused: required "
            f"{MEMORY_REQUIRED_BYTES} bytes, available {effective} bytes")
    return {
        "host": {"memtotal_bytes": host_total,
                 "memavailable_bytes": host_available},
        "cgroup": cgroup, "cgroup_ancestors_checked": len(cgroup["levels"]),
        "effective_available_bytes": effective, "swap_excluded": True,
        "estimated_peak_bytes": MEMORY_ESTIMATE_BYTES,
        "safety_factor": MEMORY_SAFETY_FACTOR,
        "reserve_bytes": MEMORY_RESERVE_BYTES,
        "required_bytes": MEMORY_REQUIRED_BYTES,
        "minimum_required_bytes": MEMORY_MINIMUM_REQUIRED_BYTES,
        "required_rule": "max(4 GiB minimum, estimate*safety + reserve)",
        "host_margin_bytes": host_available - MEMORY_REQUIRED_BYTES,
        "margin_bytes": effective - MEMORY_REQUIRED_BYTES, "margin_ok": True,
        "estimate_measurements": {
            "python_replay_MiB": PYTHON_REPLAY_MEASURED_MIB,
            "solver_peak_KiB": SOLVER_PEAK_MEASURED_KIB,
            "basis": "host and every cgroup ancestor must each leave at least "
                     "4 GiB headroom; estimate covers measured Python replay "
                     "(~170 MiB) plus historical h8 solver peak 38360 KiB, "
                     "rounded to 256 MiB x2 + 1 GiB reserve; swap excluded"},
        "lock": {"path": str(LOCK_PATH),
                 "mode": "exclusive_nonblocking_passed_to_compute_child"}}

def preflight_static(archive, binary, *, baseline=H8_DIRECT_PATH,
                     work_dir=None, level="baseline"):
    from extract import extract
    if level not in NESTED_GRIDS:
        raise ValueError(f"unknown level {level!r}")
    archive, binary, baseline = (
        Path(archive).resolve(), Path(binary).resolve(), Path(baseline).resolve())
    if not archive.is_file():
        raise ValueError(f"archive not found: {archive}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"solver binary is not executable: {binary}")
    if work_dir is not None:
        _check_work_dir(work_dir)
    record = extract(archive, SPECIMEN)
    if record["geometry_m"] != GEOMETRY:
        raise ValueError("archive Ep121 geometry differs from frozen protocol")
    model = generate_model(record["geometry_m"], level=level)
    if model["points_sha256"] != H8_MESH["points_sha256"]:
        raise ValueError("generated mesh points differ from frozen h8 mesh")
    if model["cells_sha256"] != H8_MESH["cells_sha256"]:
        raise ValueError("generated mesh cells differ from frozen h8 mesh")
    binary_sha = _sha256_file(binary)
    if binary_sha != H8_SOLVER_SHA256:
        raise ValueError("solver binary SHA-256 does not match frozen h8 control")
    load_h8_direct(baseline)
    return {
        "archive": str(archive), "archive_sha256": record.get("archive_sha256"),
        "binary": str(binary), "binary_sha256": binary_sha,
        "level": level, "input_sha256": model["sha256"],
        "input_model_matches_frozen_sha": (
            model["sha256"] == LEVEL_INPUT_SHA256[level]),
        "level_input_sha256": dict(LEVEL_INPUT_SHA256),
        "model": {key: model[key] for key in (
            "sha256", "nodes", "triangles", "platen_nodes",
            "points_sha256", "cells_sha256")},
        "baseline_file_sha256": H8_DIRECT_SHA256,
        "baseline_canonical_sha256": H8_DIRECT_CANONICAL_SHA256,
        "lock": str(LOCK_PATH)}


def _new_evidence(command, level, output_path):
    return {
        "level": level, "status": "initialized", "error": None,
        "command": [str(part) for part in command],
        "command_line": shlex.join(str(part) for part in command),
        "input_file": "model.txt", "input_sha256": None,
        "binary_sha256": None,
        "output_file": None if output_path is None else Path(output_path).name,
        "output_sha256": None, "stdout_file": "stdout.txt",
        "stderr_file": "stderr.txt", "stdout_sha256": None,
        "stderr_sha256": None, "returncode": None, "timed_out": False,
        "interrupted_signal": None, "group_reaped": None,
        "duration_s": None, "peak_rss_kib": None, "lock": None,
        "virtual_memory_limit_bytes": None, "preflight": None,
        "validation": None, "simulation_file": "simulation.json",
        "simulation_sha256": None}

def _write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, allow_nan=False, indent=2) + "\n",
        encoding="utf-8")
    os.replace(temporary, path)

def _write_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)

def _save_evidence(out_dir, evidence):
    out_dir = Path(out_dir)
    for prefix in ("stdout", "stderr"):
        path = out_dir / evidence[f"{prefix}_file"]
        evidence[f"{prefix}_sha256"] = (
            _sha256_file(path) if path.is_file() else None)
    _write_json_atomic(out_dir / "run.json", evidence)

def _create_fresh_dir(path):
    path = Path(path)
    if os.path.lexists(path):
        raise RunRefused(
            f"fresh output directory required; {path} already exists")
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RunRefused(
            f"fresh output directory required; {path} already exists") from error
    return path

def _rss_monitor(pgid, stop, holder):
    peak = 0
    while not stop.is_set():
        total = 0
        try:
            entries = list(Path("/proc").iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                after = stat.rsplit(")", 1)[1].split()
                if int(after[2]) != pgid:
                    continue
                status = (entry / "status").read_text()
                for line in status.splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
                        break
            except (OSError, ValueError, IndexError):
                continue
        peak = max(peak, total)
        stop.wait(0.02)
    holder["peak_rss_kib"] = peak

def _child_env():
    return dict(os.environ, PYTHONPATH=str(PYTHON_DIR))

def _solver_command(binary):
    return [str(Path(binary)), "--direct", "/dev/stdin"]

class LaunchInterrupted(Exception):
    def __init__(self, signum):
        super().__init__(f"supervisor interrupted by signal {signum}")
        self.signum = signum

def _kill_process_group(pgid, sig=signal.SIGKILL):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass

def _wait_group_gone(pgid, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False

def _effective_virtual_memory_limit(limit):
    if limit is None:
        return None
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    target = int(limit)
    if hard != resource.RLIM_INFINITY:
        target = min(target, int(hard))
    return target

def _set_virtual_memory_limit(limit):
    target = _effective_virtual_memory_limit(limit)
    if target is not None:
        resource.setrlimit(resource.RLIMIT_AS, (target, target))

def _execute_in_dir(command, out_dir, *, lock_path=LOCK_PATH,
                    hard_timeout=300.0, env=None, level=None,
                    output_path=None, stdin_path=None,
                    virtual_memory_limit_bytes=SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES,
                    evidence=None, preflight_callback=None):
    out_dir = Path(out_dir)
    evidence = evidence or _new_evidence(command, level, output_path)
    effective_limit = _effective_virtual_memory_limit(virtual_memory_limit_bytes)
    evidence["virtual_memory_limit_bytes"] = virtual_memory_limit_bytes
    evidence["virtual_memory_limit_effective_bytes"] = effective_limit
    stdout_path = out_dir / evidence["stdout_file"]
    stderr_path = out_dir / evidence["stderr_file"]
    for path in (stdout_path, stderr_path):
        if not path.exists():
            path.write_bytes(b"")
    lock = NonBlockingLock(lock_path)
    previous_handlers = {}
    try:
        try:
            lock.acquire()
        except LockBusy as error:
            evidence["status"] = "refused_lock_busy"
            evidence["error"] = str(error)
            evidence["lock"] = {"path": str(lock_path),
                                "mode": "exclusive_nonblocking",
                                "acquired": False}
            _save_evidence(out_dir, evidence)
            raise RunRefused(str(error)) from error
        evidence["lock"] = {"path": str(lock_path),
                            "mode": "exclusive_nonblocking",
                            "acquired": True,
                            "fd_passed_to_compute_child": True}
        if preflight_callback is not None:
            try:
                evidence["preflight"] = preflight_callback()
            except Exception as error:
                evidence["status"] = "refused_preflight"
                evidence["error"] = f"{type(error).__name__}: {error}"
                _save_evidence(out_dir, evidence)
                raise RunRefused(evidence["error"]) from error
        stdin_handle = (open(stdin_path, "rb")
                        if stdin_path is not None else subprocess.DEVNULL)
        stdout_handle = open(stdout_path, "wb")
        stderr_handle = open(stderr_path, "wb")
        preexec = (None if effective_limit is None else
                   (lambda: _set_virtual_memory_limit(effective_limit)))
        try:
            process = subprocess.Popen(
                [str(part) for part in command], stdin=stdin_handle,
                stdout=stdout_handle, stderr=stderr_handle,
                pass_fds=(lock.fd,), start_new_session=True,
                env=env if env is not None else _child_env(),
                preexec_fn=preexec)
        finally:
            for handle in (stdin_handle, stdout_handle, stderr_handle):
                if handle is not subprocess.DEVNULL:
                    handle.close()
        holder = {"peak_rss_kib": 0}
        stop = threading.Event()
        monitor = threading.Thread(
            target=_rss_monitor, args=(process.pid, stop, holder), daemon=True)
        monitor.start()
        start = time.monotonic()
        deadline = start + hard_timeout

        def handler(signum, frame):
            raise LaunchInterrupted(signum)

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, handler)
        returncode = None
        timed_out = False
        interrupted = None
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    returncode = process.wait(timeout=min(0.05, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        except (LaunchInterrupted, KeyboardInterrupt) as error:
            interrupted = getattr(error, "signum", signal.SIGINT)
        finally:
            for sig, old_handler in previous_handlers.items():
                signal.signal(sig, old_handler)
            previous_handlers.clear()
        if returncode is None:
            _kill_process_group(process.pid)
            try:
                returncode = process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                returncode = process.poll()
        _kill_process_group(process.pid)
        group_reaped = _wait_group_gone(process.pid)
        stop.set()
        monitor.join(timeout=1.0)
        evidence["group_reaped"] = group_reaped
        evidence["timed_out"] = timed_out
        evidence["returncode"] = returncode
        evidence["duration_s"] = time.monotonic() - start
        evidence["peak_rss_kib"] = holder["peak_rss_kib"]
        if interrupted is not None:
            evidence["interrupted_signal"] = signal.Signals(interrupted).name
            evidence["status"] = "interrupted"
            evidence["error"] = f"supervisor interrupted by {signal.Signals(interrupted).name}"
        elif timed_out:
            evidence["status"] = "timeout"
            evidence["error"] = f"compute timeout after {hard_timeout} s"
        elif returncode != 0:
            evidence["status"] = "solver_failed"
            evidence["error"] = f"compute process ended with code {returncode}"
        else:
            evidence["status"] = "process_ok"
        if output_path is not None and Path(output_path).is_file():
            evidence["output_sha256"] = _sha256_file(output_path)
        _save_evidence(out_dir, evidence)
        if interrupted is not None or timed_out or returncode != 0:
            raise RunRefused(evidence["error"])
        return evidence
    finally:
        for sig, old_handler in previous_handlers.items():
            signal.signal(sig, old_handler)
        lock.release()

def execute_locked_command(command, out_dir, *, lock_path=LOCK_PATH,
                           hard_timeout=300.0, env=None, level=None,
                           output_path=None, stdin_path=None,
                           virtual_memory_limit_bytes=SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES,
                           preflight_callback=None):
    """Generic evidence-preserving locked child execution (testable)."""
    out = _create_fresh_dir(out_dir)
    evidence = _new_evidence(command, level, output_path)
    return _execute_in_dir(
        command, out, lock_path=lock_path, hard_timeout=hard_timeout,
        env=env, level=level, output_path=output_path,
        stdin_path=stdin_path,
        virtual_memory_limit_bytes=virtual_memory_limit_bytes,
        evidence=evidence, preflight_callback=preflight_callback)

def run_cases(archive, binary, work_dir, levels, *,
              baseline=H8_DIRECT_PATH, timeout=None, lock_path=LOCK_PATH,
              memory_check=None):
    selected = list(levels) if isinstance(levels, (list, tuple)) else [levels]
    if len(selected) != 1 or len(set(selected)) != 1:
        raise RunRefused("exactly one unique level per launch is required")
    level = selected[0]
    if level not in RUNNABLE_LEVELS:
        raise RunRefused(f"unknown or frozen level: {level!r}")
    timeout = DEFAULT_SOLVE_TIMEOUT_S if timeout is None else float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise RunRefused("timeout must be finite and positive")
    out_dir = _create_fresh_dir(_check_work_dir(work_dir))
    stdout_path = out_dir / "stdout.txt"
    command = _solver_command(Path(binary).resolve())
    evidence = _new_evidence(command, level, stdout_path)
    evidence["timeout_requested_s"] = timeout
    evidence["hard_timeout_s"] = timeout + CHILD_TIMEOUT_MARGIN_S
    for path in (stdout_path, out_dir / "stderr.txt"):
        path.write_bytes(b"")
    try:
        static = preflight_static(
            archive, binary, baseline=baseline, work_dir=out_dir, level=level)
        model = generate_model(level=level)
        if model["sha256"] != static["input_sha256"]:
            raise ValueError("regenerated model SHA-256 changed")
        if model["sha256"] != LEVEL_INPUT_SHA256[level]:
            raise ValueError("model SHA-256 differs from frozen level input")
        _write_bytes(out_dir / "model.txt", model["text"].encode("utf-8"))
        evidence["input_sha256"] = model["sha256"]
        evidence["binary_sha256"] = static["binary_sha256"]
        evidence["preflight"] = {"static_before_lock": static}
    except Exception as error:
        evidence["status"] = "refused_preflight"
        evidence["error"] = f"{type(error).__name__}: {error}"
        _save_evidence(out_dir, evidence)
        raise RunRefused(evidence["error"]) from error

    def locked_preflight():
        again = preflight_static(
            archive, binary, baseline=baseline, work_dir=out_dir, level=level)
        if again["binary_sha256"] != evidence["binary_sha256"]:
            raise ValueError("binary SHA-256 changed before launch")
        if again["input_sha256"] != evidence["input_sha256"]:
            raise ValueError("input SHA-256 changed before launch")
        model_sha = _sha256_file(out_dir / "model.txt")
        if model_sha != LEVEL_INPUT_SHA256[level]:
            raise ValueError("durable model.txt SHA-256 changed before launch")
        return {"static_under_lock": again, "model_file_sha256": model_sha,
                "memory": (memory_check or preflight_memory)()}

    try:
        evidence = _execute_in_dir(
            command, out_dir, lock_path=lock_path,
            hard_timeout=timeout + CHILD_TIMEOUT_MARGIN_S,
            env=_child_env(), level=level, output_path=stdout_path,
            stdin_path=out_dir / "model.txt", evidence=evidence,
            preflight_callback=locked_preflight)
        try:
            stdout_text = stdout_path.read_bytes().decode("utf-8")
            stderr_text = (out_dir / "stderr.txt").read_bytes().decode(
                "utf-8", errors="replace")
            case = parse_raw_case(level, stdout_text, stderr_text)
            summary = summarize_refined_case(
                validate_refined_case(case, name=level, level=level))
            derived = json.dumps(
                case, allow_nan=False, separators=(",", ":")).encode("utf-8")
            _write_bytes(out_dir / "simulation.json", derived)
            evidence["simulation_sha256"] = _sha256_bytes(derived)
        except Exception as error:
            evidence["status"] = "validation_refused"
            evidence["error"] = f"{type(error).__name__}: {error}"
            _save_evidence(out_dir, evidence)
            raise RunRefused(evidence["error"]) from error
        evidence["status"] = "accepted"
        evidence["validation"] = {
            "accepted": True, "n_steps": summary["n_steps"],
            "dominant_drop": summary["dominant_drop"],
            "peak_force_N": summary["peak"]["force_N"],
            "final_force_N": summary["final"]["force_N"]}
        _save_evidence(out_dir, evidence)
        return evidence
    except RunRefused:
        raise
    except Exception as error:
        evidence["status"] = "internal_error"
        evidence["error"] = f"{type(error).__name__}: {error}"
        _save_evidence(out_dir, evidence)
        raise

def _git_head_and_clean(repo_root):
    root = Path(repo_root).resolve()

    def run_git(arguments):
        try:
            completed = subprocess.run(
                ["git", "-C", str(root), *arguments],
                capture_output=True, text=True, check=False)
        except OSError as error:
            raise ValueError("git is unavailable") from error
        if completed.returncode != 0:
            raise ValueError(
                f"git {' '.join(arguments)} failed: {completed.stderr.strip()}")
        return completed.stdout.strip()

    toplevel = run_git(["rev-parse", "--show-toplevel"])
    if Path(toplevel).resolve() != root:
        raise ValueError("repo root is not the git worktree root")
    head = run_git(["rev-parse", "--verify", "HEAD"])
    if (len(head) not in (40, 64)
            or any(char not in "0123456789abcdef" for char in head)):
        raise ValueError("invalid git HEAD")
    if run_git(["status", "--porcelain", "--untracked-files=all"]):
        raise ValueError("git worktree is not clean")
    return head


def attest_launch(work_dir, *, operator, level="bisect-2", archive,
                  binary, repo_root=REPO_ROOT,
                  pilot_source=HERE / "h8_refinement.py",
                  frozen_plan=HERE / "plan.json",
                  launch_plan=HERE / "bisect2_plan.json", now=None):
    """Write an exclusive external attestation beside a fresh work dir; no solve."""
    if not isinstance(operator, str) or not operator.strip():
        raise RunRefused("--operator must be a non-empty accountable operator name")
    operator = operator.strip()
    if level not in RUNNABLE_LEVELS:
        raise RunRefused(f"unknown level {level!r}")
    work = _check_work_dir(work_dir)
    if os.path.lexists(work):
        raise RunRefused(f"fresh work directory required; {work} already exists")
    attestation_path = Path(str(work) + ".attestation.json")
    if os.path.lexists(attestation_path):
        raise RunRefused("external attestation path already exists")
    launch_plan = Path(launch_plan)
    plan_bytes = launch_plan.read_bytes()
    try:
        plan_data = json.loads(plan_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RunRefused("launch plan is not valid JSON") from error
    if plan_data.get("schema") != "h8_bisect2_localization_plan_v1":
        raise RunRefused("unexpected launch plan schema")
    if plan_data.get("level") != level:
        raise RunRefused("launch plan level differs from requested level")
    if plan_data.get("status") != "prepared_not_launched":
        raise RunRefused("launch plan status is not prepared_not_launched")
    frozen_protocol = plan_data.get("frozen_protocol")
    if not isinstance(frozen_protocol, dict) or frozen_protocol.get(
            "thresholds_modified") is not False:
        raise RunRefused("launch plan does not preserve frozen thresholds")
    frozen_plan = Path(frozen_plan)
    frozen_bytes = frozen_plan.read_bytes()
    frozen_sha = _sha256_bytes(frozen_bytes)
    if frozen_protocol.get("plan_sha256") != frozen_sha:
        raise RunRefused("frozen plan SHA-256 does not match plan reference")
    input_sha = plan_data.get("input_sha256")
    if input_sha != LEVEL_INPUT_SHA256[level]:
        raise RunRefused("launch plan input SHA-256 differs from frozen level")
    baseline_data = load_h8_direct()
    del baseline_data
    baseline_plan = plan_data.get("baseline")
    if (not isinstance(baseline_plan, dict)
            or baseline_plan.get("file_sha256") != H8_DIRECT_SHA256
            or baseline_plan.get("canonical_sha256") != H8_DIRECT_CANONICAL_SHA256):
        raise RunRefused("launch plan baseline identity differs from frozen baseline")
    pilot_source = Path(pilot_source)
    if not pilot_source.is_file():
        raise RunRefused("pilot source file is missing")
    pilot_source_sha = _sha256_file(pilot_source)
    archive = Path(archive)
    binary = Path(binary)
    if not archive.is_file():
        raise RunRefused(f"archive not found: {archive}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RunRefused(f"solver binary is not executable: {binary}")
    archive_sha = _sha256_file(archive)
    if archive_sha != plan_data.get("archive", {}).get("sha256"):
        raise RunRefused("archive SHA-256 does not match launch plan")
    binary_sha = _sha256_file(binary)
    if binary_sha != plan_data.get("binary", {}).get("sha256"):
        raise RunRefused("binary SHA-256 does not match launch plan")
    head = _git_head_and_clean(repo_root)
    model = generate_model(level=level)
    if model["sha256"] != input_sha:
        raise RunRefused("generated model input SHA-256 differs from launch plan")
    timeout = _number(
        plan_data.get("launch", {}).get("timeout_requested_s"),
        "launch.timeout_requested_s")
    if timeout <= 0:
        raise RunRefused("launch timeout must be positive")
    launch_plan_sha = _sha256_bytes(plan_bytes)
    attested_at = (now or datetime.now(timezone.utc)).isoformat().replace(
        "+00:00", "Z")
    command = ["python3", "-I", "-B", str(pilot_source), "run",
               "--archive", str(archive), "--binary", str(binary),
               "--work-dir", str(work), "--levels", level,
               "--timeout", str(timeout)]
    attestation = {
        "schema": "h8_launch_attestation_v1",
        "operator": operator,
        "attested_at_utc": attested_at,
        "pilot_commit": head,
        "git_worktree_clean": True,
        "level": level,
        "pilot_source_sha256": pilot_source_sha,
        "frozen_plan_sha256": frozen_sha,
        "launch_plan_sha256": launch_plan_sha,
        "archive_sha256": archive_sha,
        "binary_sha256": binary_sha,
        "input_sha256": input_sha,
        "model_sha256": model["sha256"],
        "baseline_file_sha256": H8_DIRECT_SHA256,
        "baseline_canonical_sha256": H8_DIRECT_CANONICAL_SHA256,
        "work_dir": str(work),
        "work_dir_absent_at_attestation": True,
        "attestation_path": str(attestation_path),
        "attestation_external_to_fresh_work_dir": True,
        "fresh_work_directory_required": True,
        "command": command,
        "timeout_requested_s": timeout}
    try:
        fd = os.open(str(attestation_path),
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise RunRefused("external attestation path already exists") from error
    except OSError as error:
        raise RunRefused(
            f"cannot create external attestation: {error}") from error
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(attestation, stream, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return attestation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan_parser = sub.add_parser(
        "plan", help="write frozen nested plan and pre-measurement criteria")
    plan_parser.add_argument("--output", type=Path)
    verify_parser = sub.add_parser(
        "verify-input", help="regenerate model input and assert frozen SHA")
    verify_parser.add_argument("--output", type=Path)
    verify_parser.add_argument("--level", choices=NESTED_ORDER,
                               default="baseline")
    pre_parser = sub.add_parser(
        "preflight", help="static identity and strict cgroup memory preflight")
    pre_parser.add_argument("--archive", type=Path, required=True)
    pre_parser.add_argument("--binary", type=Path, required=True)
    pre_parser.add_argument("--work-dir", type=Path)
    pre_parser.add_argument("--baseline", type=Path, default=H8_DIRECT_PATH)
    pre_parser.add_argument("--level", choices=NESTED_ORDER,
                            default="baseline")
    run_parser = sub.add_parser(
        "run", help="future one-level locked run with preserved evidence")
    run_parser.add_argument("--archive", type=Path, required=True)
    run_parser.add_argument("--binary", type=Path, required=True)
    run_parser.add_argument("--work-dir", type=Path, required=True)
    run_parser.add_argument("--levels", nargs="+", required=True,
                            choices=RUNNABLE_LEVELS)
    run_parser.add_argument("--baseline", type=Path, default=H8_DIRECT_PATH)
    run_parser.add_argument("--timeout", type=float, default=None)
    attest_parser = sub.add_parser(
        "attest", help="write exclusive external launch attestation; no solve")
    attest_parser.add_argument("--work-dir", type=Path, required=True)
    attest_parser.add_argument("--operator", required=True)
    attest_parser.add_argument("--level", choices=RUNNABLE_LEVELS,
                               default="bisect-2")
    attest_parser.add_argument("--archive", type=Path, required=True)
    attest_parser.add_argument("--binary", type=Path, required=True)
    attest_parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    attest_parser.add_argument("--pilot-source", type=Path,
                               default=HERE / "h8_refinement.py")
    attest_parser.add_argument("--frozen-plan", type=Path,
                               default=HERE / "plan.json")
    attest_parser.add_argument("--launch-plan", type=Path,
                               default=HERE / "bisect2_plan.json")
    summary_parser = sub.add_parser(
        "summarize", help="write aggregate nested comparison JSON")
    summary_parser.add_argument(
        "--case", action="append", required=True,
        help="name=path to h8_direct.json (baseline) or raw refined JSON")
    summary_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            text = json.dumps(build_plan(), allow_nan=False, indent=2) + "\n"
            if args.output:
                args.output.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
        elif args.command == "verify-input":
            model = generate_model(level=args.level)
            info = {
                "level": args.level, "sha256": model["sha256"],
                "matches_frozen_sha256": (
                    model["sha256"] == LEVEL_INPUT_SHA256[args.level]),
                "level_input_sha256": dict(LEVEL_INPUT_SHA256),
                "nodes": model["nodes"], "triangles": model["triangles"],
                "platen_nodes": model["platen_nodes"],
                "points_sha256": model["points_sha256"],
                "cells_sha256": model["cells_sha256"]}
            if args.output:
                _write_bytes(args.output, model["text"].encode("utf-8"))
            sys.stdout.write(json.dumps(info, allow_nan=False, indent=2) + "\n")
        elif args.command == "preflight":
            print(json.dumps({
                "static": preflight_static(
                    args.archive, args.binary, baseline=args.baseline,
                    work_dir=args.work_dir, level=args.level),
                "memory_preflight": preflight_memory()},
                allow_nan=False, indent=2))
        elif args.command == "attest":
            print(json.dumps(attest_launch(
                args.work_dir, operator=args.operator, level=args.level,
                archive=args.archive, binary=args.binary,
                repo_root=args.repo_root, pilot_source=args.pilot_source,
                frozen_plan=args.frozen_plan, launch_plan=args.launch_plan),
                allow_nan=False, indent=2))
        elif args.command == "run":
            print(json.dumps(run_cases(
                args.archive, args.binary, args.work_dir, args.levels,
                baseline=args.baseline, timeout=args.timeout),
                allow_nan=False, indent=2))
        elif args.command == "summarize":
            cases = {}
            for item in args.case:
                if "=" not in item:
                    raise SystemExit("--case expects name=path")
                name, path = item.split("=", 1)
                if not name or name in cases:
                    raise SystemExit(f"invalid or duplicate case name: {name!r}")
                cases[name] = (load_h8_direct(path) if name == "baseline"
                               else json.loads(Path(path).read_text("utf-8")))
            report = build_report(cases)
            text = json.dumps(report, allow_nan=False, indent=2) + "\n"
            if args.output:
                args.output.write_text(text, encoding="utf-8")
            else:
                sys.stdout.write(text)
    except (ValueError, OSError, RunRefused,
            memory_guard.PreflightError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    sys.exit(main())
