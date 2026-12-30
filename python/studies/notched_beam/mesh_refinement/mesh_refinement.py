"""Spatial mesh-refinement protocol for the published Ep121 control.

Only simulated aggregates are written inside the repository.  Raw simulation
JSON files contain nodal fields and stay in a work directory outside the
repository.

Frozen protocol (identical to the published Ep121 direct control):
    specimen Ep121, aligned unilateral platen of 20 mm,
    spectral AT2, Gc = 9.51638246386917 J/m2, ell = 10 mm, eta = 1e-5,
    final travel = 3.084863443309796e-5 m, 20 equal load increments,
    direct solver, mechanical residual <= 1e-10 and damage residual <= 1e-9.

Only the maximum triangle edge ``h`` changes between spatial levels.  The
load-step grid is frozen: this study is distinct from ``../refinement/``,
which varies the load-step grid on the single h = 10 mm mesh.
"""

import argparse
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
STUDY_DIR = HERE.parent
PYTHON_DIR = HERE.parents[2]
REPO_ROOT = HERE.parents[3]
for _path in (STUDY_DIR, PYTHON_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SPECIMEN = "Ep121"
GEOMETRY = {
    "length": 0.7, "height": 0.2011, "span": 0.5,
    "thickness": 0.0531, "notch_width": 0.002, "notch_depth": 0.0996,
}
GC = 9.51638246386917
ELL = 0.01
ETA = 1e-5
TRAVEL_M = 3.084863443309796e-5
WIDTH_M = 0.02
STEPS = 20
FRACTIONS = tuple(i / STEPS for i in range(1, STEPS + 1))
MECHANICAL_TOLERANCE = 1e-10
DAMAGE_TOLERANCE = 1e-9
# Coherence bounds taken from the existing offline external audit kit:
# force balance absolute/relative 1e-5 N / 1e-9, energy identity absolute and
# relative 1e-9 J / 1e-9, and elastic half-force-travel absolute/relative
# 1e-12 J / 1e-8.  These reject inconsistent fields; they are distinct from
# the empirical scientific energy-gap criteria (0.1 % pre-peak, 5 % global).
FORCE_BALANCE_ABS_TOL_N = 1e-5
FORCE_BALANCE_REL_TOL = 1e-9
ENERGY_ABS_TOL_J = 1e-9
ENERGY_REL_TOL = 1e-9
ELASTIC_ABS_TOL_J = 1e-12
ELASTIC_REL_TOL = 1e-8
PRE_PEAK_GAP_RATIO_MAX = 1e-3
GLOBAL_GAP_RATIO_MAX = 5e-2
REFERENCE_COMMIT = "ba421d3436cfcd2541d3f28d42e6e649d7deff66"
HISTORICAL_BINARY_SHA256 = (
    "fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b")
CHECK_FRACTIONS = (0.5, 0.75, 0.9, 0.95, 1.0)
REQUIRED_ROW = (
    "travel_m", "force_N", "cmod_m", "left_N", "right_N",
    "work_trapezoid_J", "elastic_J", "fracture_J", "work_gap_J", "damage",
    "mechanical_residual", "damage_residual", "force_imbalance_N",
    "tensile_pad_N",
)

LEVELS = {
    "h-0.020": 0.02,
    "h-0.015": 0.015,
    "h-0.0125": 0.0125,
    "baseline": 0.01,
    "h-0.008": 0.008,
}
RECOMMENDED_TIMEOUT_S = {
    "h-0.020": 600.0,
    "h-0.015": 900.0,
    "h-0.0125": 1200.0,
    "baseline": 1500.0,
    "h-0.008": 1500.0,
}
BASELINE_LEVEL = "baseline"
H_BY_LEVEL = dict(LEVELS)
LEVEL_BY_H = {h: name for name, h in LEVELS.items()}

EXPECTED_MESHES = {
    "h-0.020": {
        "h_m": 0.02, "nodes": 927, "triangles": 1696,
        "driven_nodes": 5, "driven_span_m": 0.02,
        "max_edge_m": 0.01898105936789381,
        "points_sha256": "0617a059e6b108d7b820421c6fac1bc52e1782d9b4fc60233bb6cb1e79349537",
        "cells_sha256": "35d07d5e5d6d88f882b042fa318cef6b57db8b48e7073b8b80c0eda654a5b6a4",
        "platen_nodes": [897, 898, 899, 900, 901],
    },
    "h-0.015": {
        "h_m": 0.015, "nodes": 1481, "triangles": 2760,
        "driven_nodes": 5, "driven_span_m": 0.02,
        "max_edge_m": 0.014557032255605475,
        "points_sha256": "38eaa5ac5c578e62941a270b3b067123dcedb4d36cf65c8a341f3b7b66dc340a",
        "cells_sha256": "d8ccf2fd19b147f781d12ebb2f4c3ad71b827282038aee0a391444a369bfd67a",
        "platen_nodes": [1443, 1444, 1445, 1446, 1447],
    },
    "h-0.0125": {
        "h_m": 0.0125, "nodes": 2163, "triangles": 4080,
        "driven_nodes": 7, "driven_span_m": 0.02,
        "max_edge_m": 0.012042125665051036,
        "points_sha256": "a6f54318e0dd5ecd173e53d7d8be2ace67a35eb7f19272a90948e7bf7f0c7eea",
        "cells_sha256": "cc46131caf4c7b6c7dd14867fb0ef4a6d54fffa80279e1335d5024ef6634b23c",
        "platen_nodes": [2116, 2117, 2118, 2119, 2120, 2121, 2122],
    },
    "baseline": {
        "h_m": 0.01, "nodes": 3240, "triangles": 6180,
        "driven_nodes": 7, "driven_span_m": 0.02,
        "max_edge_m": 0.009778280390598117,
        "points_sha256": "65ad5dec4cba50c5f37b128b3f3aa26e1ff541331e53fba3544906d35170e72b",
        "cells_sha256": "0c34a7aeff41576121acf91db24dc3411dcb83216d9ffdb9271ce4592a81a378",
        "platen_nodes": [3184, 3185, 3186, 3187, 3188, 3189, 3190],
    },
    "h-0.008": {
        "h_m": 0.008, "nodes": 4755, "triangles": 9144,
        "driven_nodes": 7, "driven_span_m": 0.02,
        "max_edge_m": 0.007934043227841444,
        "points_sha256": "891164e549f09f68c5818ccd657bb422c94dfc741da7e603b9d45fa11a70f41e",
        "cells_sha256": "9c8fefe0463447dfbda8405cf091852f15b36545ff56073f476e5f934084a482",
        "platen_nodes": [4687, 4688, 4689, 4690, 4691, 4692, 4693],
    },
}


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _force_tolerance(*forces):
    scale = max((abs(value) for value in forces), default=0.0)
    return max(FORCE_BALANCE_ABS_TOL_N,
               FORCE_BALANCE_REL_TOL * max(1.0, scale))


def _energy_tolerance(*values):
    scale = max((abs(value) for value in values), default=0.0)
    return max(ENERGY_ABS_TOL_J, ENERGY_REL_TOL * max(1.0, scale))


def _mesh_sha256(values):
    raw = json.dumps(values, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _level_for_h(h):
    for name, value in LEVELS.items():
        if value == h:
            return name
    raise ValueError(f"h={h!r} is not one of the frozen spatial levels")


def _platen_nodes(points):
    height = GEOMETRY["height"]
    limit = WIDTH_M / 2.0
    return [i for i, (x, y) in enumerate(points)
            if abs(y - height) <= 1e-12 and abs(x) <= limit + 1e-12]


def _check_mesh(points, cells, h, *, expected=None):
    """Assert geometric comparability and size of a generated level."""
    expected = expected or EXPECTED_MESHES[_level_for_h(h)]
    if not isinstance(points, list) or not isinstance(cells, list) or not cells:
        raise ValueError("mesh must contain points and triangles")
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"invalid point {index}")
        for k, value in enumerate(point):
            _number(value, f"points[{index}][{k}]")
    for index, cell in enumerate(cells):
        if (not isinstance(cell, (list, tuple)) or len(cell) != 3
                or any(not isinstance(i, int) or isinstance(i, bool)
                       or not 0 <= i < len(points) for i in cell)
                or len(set(cell)) != 3):
            raise ValueError(f"invalid cell {index}")

    g = GEOMETRY
    half_length = g["length"] / 2.0
    half_span = g["span"] / 2.0
    half_width = g["notch_width"] / 2.0
    height = g["height"]
    depth = g["notch_depth"]
    tolerance = 1e-10
    point_set = {(round(x, 12), round(y, 12)) for x, y in points}

    for landmark in (
            (-half_length, 0.0), (half_length, 0.0),
            (-half_length, height), (half_length, height),
            (-half_span, 0.0), (half_span, 0.0),
            (-half_width, 0.0), (half_width, 0.0),
            (-half_width, depth), (half_width, depth),
            (-WIDTH_M / 2.0, height), (WIDTH_M / 2.0, height)):
        key = (round(landmark[0], 12), round(landmark[1], 12))
        if key not in point_set:
            raise ValueError(f"missing geometric landmark {landmark}")
    for x, y in points:
        if abs(x) < half_width - tolerance and -tolerance <= y < depth - tolerance:
            raise ValueError("mesh node lies inside the open notch")
        if (round(-x, 12), round(y, 12)) not in point_set:
            raise ValueError("mesh is not symmetric across x = 0")

    area = 0.0
    max_edge = 0.0
    for a, b, c in cells:
        ax, ay = points[a]
        bx, by = points[b]
        cx, cy = points[c]
        det = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if not det > 0.0:
            raise ValueError("triangle is not counter-clockwise")
        area += det / 2.0
        centroid_x, centroid_y = (ax + bx + cx) / 3.0, (ay + by + cy) / 3.0
        if abs(centroid_x) < half_width and centroid_y < depth:
            raise ValueError("triangle centroid lies inside the notch")
        for u, v in ((a, b), (b, c), (c, a)):
            ux, uy = points[u]
            vx, vy = points[v]
            max_edge = max(max_edge, math.hypot(vx - ux, vy - uy))
    if max_edge > h + 1e-12:
        raise ValueError(f"triangle edge {max_edge} exceeds h={h}")
    expected_area = g["length"] * height - g["notch_width"] * depth
    if not math.isclose(area, expected_area, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("mesh area does not match the physical concrete area")

    driven = _platen_nodes(points)
    if len(driven) != expected["driven_nodes"]:
        raise ValueError(
            f"driven node count {len(driven)} != {expected['driven_nodes']}")
    driven_span = 2.0 * max(abs(points[i][0]) for i in driven)
    if not math.isclose(driven_span, WIDTH_M, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("outer platen columns do not span the requested width")
    if len(points) != expected["nodes"] or len(cells) != expected["triangles"]:
        raise ValueError("mesh node or triangle count changed")
    if _mesh_sha256([list(p) for p in points]) != expected["points_sha256"]:
        raise ValueError("mesh points changed")
    if _mesh_sha256([list(c) for c in cells]) != expected["cells_sha256"]:
        raise ValueError("mesh cells changed")
    if expected["platen_nodes"] is not None and driven != expected["platen_nodes"]:
        raise ValueError("platen node indices changed")
    return dict(
        h_m=h, nodes=len(points), triangles=len(cells),
        max_edge_m=max_edge, area_m2=area, driven_nodes=len(driven),
        driven_span_m=driven_span, platen_nodes=driven,
        points_sha256=expected["points_sha256"],
        cells_sha256=expected["cells_sha256"],
    )


def mesh_manifest(work_dir, levels=None):
    """Generate every selected level and assert its comparability."""
    import catory
    from mesh_writer import write_mesh

    selected = list(levels) if levels else list(LEVELS)
    unknown = set(selected) - set(LEVELS)
    if unknown:
        raise ValueError(f"unknown level(s): {sorted(unknown)}")
    work_root = Path(work_dir).resolve()
    mesh_dir = work_root / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    mesh_dims = {k: v for k, v in GEOMETRY.items() if k != "thickness"}
    for name in selected:
        h = LEVELS[name]
        path = mesh_dir / f"{name}.msh"
        write_mesh(path, platen_width=WIDTH_M, h=h, **mesh_dims)
        mesh, _ = catory.read_gmsh(path)
        points = [list(p) for p in mesh.points]
        cells = [list(c) for c in mesh.cells]
        metadata = _check_mesh(points, cells, h)
        metadata["file"] = str(path.relative_to(work_root))
        metadata["bytes"] = path.stat().st_size
        result[name] = metadata
    # All levels must describe the same physical problem and load grid.
    for name, metadata in result.items():
        if metadata["h_m"] != LEVELS[name]:
            raise ValueError("level h mismatch")
        if metadata["driven_span_m"] != WIDTH_M:
            raise ValueError("driven span differs between levels")
    return dict(
        specimen=SPECIMEN, geometry_m=dict(GEOMETRY),
        shared_protocol=dict(
            gc_J_m2=GC, ell_m=ELL, eta=ETA, final_travel_m=TRAVEL_M,
            requested_width_m=WIDTH_M, steps=STEPS,
            fractions=list(FRACTIONS), unilateral=True, align_pad=True,
            solver="direct"),
        levels=result)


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


def _matches_grid(fractions, expected):
    return (len(fractions) == len(expected)
            and all(abs(a - b) <= 1e-12 for a, b in zip(fractions, expected)))


def validate_case(case, *, name, level):
    if level not in LEVELS:
        raise ValueError(f"{name}: unknown level {level!r}")
    h = LEVELS[level]
    if not isinstance(case, dict):
        raise ValueError(f"{name}: case must be an object")
    for key in ("history", "geometry_m", "at2", "points", "cells"):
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
    if _number(case.get("h_m"), f"{name}.h_m") != h:
        raise ValueError(f"{name}: h does not match the level {level}")
    if _number(case.get("requested_width_m"), f"{name}.requested_width_m") != WIDTH_M:
        raise ValueError(f"{name}: platen width changed")
    at2 = case["at2"]
    if (not isinstance(at2, list) or len(at2) != 3
            or _number(at2[0], f"{name}.at2[0]") != GC
            or _number(at2[1], f"{name}.at2[1]") != ELL
            or _number(at2[2], f"{name}.at2[2]") != ETA):
        raise ValueError(f"{name}: AT2 parameters changed")
    geometry = case["geometry_m"]
    if not isinstance(geometry, dict) or set(geometry) != set(GEOMETRY):
        raise ValueError(f"{name}: geometry fields changed")
    for key, expected in GEOMETRY.items():
        if _number(geometry[key], f"{name}.geometry_m.{key}") != expected:
            raise ValueError(f"{name}: geometry or thickness changed")

    points, cells = case["points"], case["cells"]
    mesh_meta = _check_mesh(points, cells, h)
    driven = _platen_nodes(points)
    if case.get("driven_nodes") != len(driven):
        raise ValueError(f"{name}: driven node count does not match the mesh")
    if case.get("platen_nodes") != driven:
        raise ValueError(f"{name}: platen nodes do not match the mesh")
    driven_span = 2.0 * max(abs(points[i][0]) for i in driven)
    if not math.isclose(
            _number(case.get("driven_span_m"), f"{name}.driven_span_m"),
            driven_span, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{name}: driven span does not match the mesh")

    rows = case["history"]
    if not isinstance(rows, list) or len(rows) != STEPS:
        raise ValueError(f"{name}: history must contain exactly {STEPS} rows")
    fractions = row_fraction_values(rows)
    if fractions is None or not _matches_grid(fractions, FRACTIONS):
        raise ValueError(f"{name}: the frozen 20-step fraction grid changed")
    final_travel = _number(rows[-1]["travel_m"], f"{name}.final_travel")
    if not math.isclose(final_travel, TRAVEL_M, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{name}: final travel changed")
    n_nodes = len(points)
    previous_damage = None
    previous_travel = -math.inf
    previous_force = 0.0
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
        if not math.isclose(travel, fractions[k] * final_travel,
                            rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"{name}: travel is inconsistent with fractions")
        for field in ("force_N", "cmod_m", "left_N", "right_N",
                      "work_trapezoid_J", "elastic_J", "fracture_J",
                      "work_gap_J", "force_imbalance_N", "tensile_pad_N"):
            _number(row[field], f"{name}.row[{k}].{field}")
        for field, bound in (
                ("mechanical_residual", MECHANICAL_TOLERANCE),
                ("damage_residual", DAMAGE_TOLERANCE)):
            value = _number(row[field], f"{name}.row[{k}].{field}")
            if value < 0 or value > bound:
                raise ValueError(f"{name}: row {k} exceeds the frozen residual criterion")
        if (row["work_trapezoid_J"] < 0 or row["elastic_J"] < 0
                or row["fracture_J"] < 0):
            raise ValueError(f"{name}: row {k} has a negative energy")
        force = row["force_N"]
        force_tol = _force_tolerance(force)
        if row["tensile_pad_N"] < 0 or row["tensile_pad_N"] > force_tol:
            raise ValueError(
                f"{name}: row {k} tensile pad reaction violates the "
                "unilateral tolerance")
        left, right = row["left_N"], row["right_N"]
        imbalance = math.fsum((left, right, -force))
        imbalance_tol = _force_tolerance(left, right, force)
        if abs(imbalance) > imbalance_tol:
            raise ValueError(
                f"{name}: row {k} force balance exceeds the tolerance")
        if abs(row["force_imbalance_N"] - imbalance) > imbalance_tol:
            raise ValueError(
                f"{name}: row {k} declared force imbalance is inconsistent")
        recomputed_work += ((travel - (rows[k - 1]["travel_m"] if k else 0.0))
                            * (force + previous_force) / 2.0)
        previous_force = force
        if abs(row["work_trapezoid_J"] - recomputed_work) > _energy_tolerance(
                row["work_trapezoid_J"], recomputed_work):
            raise ValueError(f"{name}: row {k} trapezoidal work is inconsistent")
        expected_elastic = 0.5 * force * travel
        if abs(row["elastic_J"] - expected_elastic) > max(
                ELASTIC_ABS_TOL_J, ELASTIC_REL_TOL * abs(expected_elastic)):
            raise ValueError(
                f"{name}: row {k} elastic energy is inconsistent with "
                "force and travel")
        recomputed_gap = math.fsum((row["work_trapezoid_J"], -row["elastic_J"],
                                    -row["fracture_J"]))
        if abs(row["work_gap_J"] - recomputed_gap) > _energy_tolerance(
                row["work_gap_J"], row["work_trapezoid_J"], row["elastic_J"],
                row["fracture_J"]):
            raise ValueError(f"{name}: row {k} signed work gap is inconsistent")
        damage = row["damage"]
        if not isinstance(damage, list) or len(damage) != n_nodes:
            raise ValueError(f"{name}: row {k} damage has wrong length")
        for value in damage:
            value = _number(value, f"{name}.row[{k}].damage")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}: damage outside [0, 1]")
        if previous_damage is not None:
            for old, new in zip(previous_damage, damage):
                if new < old:
                    raise ValueError(f"{name}: damage is not irreversible")
        previous_damage = damage
        computed_fracture = fracture_energy(case, damage)
        if abs(row["fracture_J"] - computed_fracture) > _energy_tolerance(
                row["fracture_J"], computed_fracture):
            raise ValueError(
                f"{name}: row {k} fracture energy is inconsistent with damage")
    return dict(level=level, h_m=h, mesh=mesh_meta, case=case)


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


def _state(row):
    stored = row["elastic_J"] + row["fracture_J"]
    work = row["work_trapezoid_J"]
    return dict(
        force_N=row["force_N"], cmod_m=row["cmod_m"],
        elastic_J=row["elastic_J"], fracture_J=row["fracture_J"],
        work_trapezoid_J=work, work_gap_J=row["work_gap_J"],
        gap_rel_stored=row["work_gap_J"] / stored if stored else math.nan,
        gap_rel_work=row["work_gap_J"] / work if work else math.nan,
        max_damage=row.get("max_damage"),
        crown_damage=row.get("crown_damage"))


def summarize(validated):
    case = validated["case"]
    rows = case["history"]
    fractions = row_fraction_values(rows)
    final = rows[-1]
    peak_index = max(range(len(rows)), key=lambda i: rows[i]["force_N"])
    peak_row = rows[peak_index]
    stored_entries, work_entries = [], []
    max_fracture_discrepancy = 0.0
    max_elastic_discrepancy = 0.0
    max_gap_discrepancy = 0.0
    for row, fraction in zip(rows, fractions):
        stored = row["elastic_J"] + row["fracture_J"]
        if stored > 0:
            signed = row["work_gap_J"] / stored
            stored_entries.append((abs(signed), signed, fraction))
        if row["work_trapezoid_J"] > 0:
            signed_work = row["work_gap_J"] / row["work_trapezoid_J"]
            work_entries.append((abs(signed_work), signed_work, fraction))
        recomputed = fracture_energy(case, row["damage"])
        max_fracture_discrepancy = max(
            max_fracture_discrepancy, abs(recomputed - row["fracture_J"]))
        max_elastic_discrepancy = max(
            max_elastic_discrepancy,
            abs(0.5 * row["force_N"] * row["travel_m"] - row["elastic_J"]))
        max_gap_discrepancy = max(
            max_gap_discrepancy,
            abs((row["work_trapezoid_J"] - row["elastic_J"]
                 - row["fracture_J"]) - row["work_gap_J"]))
    max_stored = max(stored_entries, key=lambda item: item[0])
    max_work = max(work_entries, key=lambda item: item[0])
    recomputed_work = trapezoidal_work(rows)
    max_damage = max(max(row["damage"]) for row in rows)
    checkpoints = {}
    for target in CHECK_FRACTIONS:
        for row, fraction in zip(rows, fractions):
            if abs(fraction - target) <= 1e-12:
                checkpoints[f"{target:g}"] = dict(
                    fraction=fraction, **_state(row))
                break
    pad_gaps = [gap for row in rows for gap in row.get("pad_gap_m", [])]
    prepeak = []
    for fraction_index, row in enumerate(rows[:peak_index + 1]):
        stored = row["elastic_J"] + row["fracture_J"]
        if stored > 0:
            signed = row["work_gap_J"] / stored
            prepeak.append((abs(signed), signed, fractions[fraction_index]))
    max_prepeak_gap = max(prepeak, key=lambda item: item[0]) if prepeak else None
    return dict(
        level=validated["level"], h_m=validated["h_m"],
        nodes=validated["mesh"]["nodes"],
        triangles=validated["mesh"]["triangles"],
        max_edge_m=validated["mesh"]["max_edge_m"],
        driven_nodes=validated["mesh"]["driven_nodes"],
        driven_span_m=validated["mesh"]["driven_span_m"],
        n_steps=len(rows),
        fractions=[round(f, 12) for f in fractions],
        peak=dict(
            sample=peak_index + 1, fraction=fractions[peak_index],
            force_N=peak_row["force_N"], travel_m=peak_row["travel_m"],
            cmod_m=peak_row["cmod_m"],
            at_boundary=peak_index in (0, len(rows) - 1),
            max_damage=peak_row.get("max_damage"),
            crown_damage=peak_row.get("crown_damage")),
        final=dict(fraction=1.0, **_state(final)),
        checkpoints=checkpoints,
        max_damage=max_damage,
        energy=dict(
            recomputed_work_trapezoid_J=recomputed_work,
            max_work_trapezoid_discrepancy_J=abs(
                recomputed_work - final["work_trapezoid_J"]),
            max_fracture_recomputation_discrepancy_J=max_fracture_discrepancy,
            max_elastic_half_force_travel_discrepancy_J=max_elastic_discrepancy,
            max_signed_gap_recomputation_discrepancy_J=max_gap_discrepancy,
            max_gap_rel_stored=max_stored[0],
            max_gap_rel_stored_signed=max_stored[1],
            max_gap_rel_stored_fraction=max_stored[2],
            max_gap_rel_work=max_work[0],
            max_gap_rel_work_signed=max_work[1],
            max_gap_rel_work_fraction=max_work[2],
            max_relative_definition=(
                "maximum absolute relative gap; signed value and fraction "
                "at that maximum are reported separately"),
            gap_relative_denominator=(
                "stored: work_gap_J / (elastic_J + fracture_J); "
                "work: work_gap_J / work_trapezoid_J")),
        residuals=dict(
            max_mechanical_residual=max(r["mechanical_residual"] for r in rows),
            max_damage_residual=max(r["damage_residual"] for r in rows),
            max_abs_force_imbalance_N=max(
                abs(r["force_imbalance_N"]) for r in rows),
            max_tensile_pad_N=max(r["tensile_pad_N"] for r in rows),
            min_pad_gap_m=min(pad_gaps) if pad_gaps else None),
        acceptance=dict(
            peak_at_boundary=peak_index in (0, len(rows) - 1),
            max_gap_rel_stored_over_path=max_stored[0],
            max_gap_rel_stored_signed_at_max=max_stored[1],
            max_gap_rel_stored_fraction=max_stored[2],
            global_gap_within_5pct=(
                max_stored[0] <= GLOBAL_GAP_RATIO_MAX),
            max_gap_rel_stored_before_or_at_peak=(
                max_prepeak_gap[0] if max_prepeak_gap is not None else None),
            max_gap_rel_stored_before_or_at_peak_signed=(
                max_prepeak_gap[1] if max_prepeak_gap is not None else None),
            max_gap_rel_stored_before_or_at_peak_fraction=(
                max_prepeak_gap[2] if max_prepeak_gap is not None else None),
            prepeak_gap_within_0_1pct=(
                max_prepeak_gap is None
                or max_prepeak_gap[0] <= PRE_PEAK_GAP_RATIO_MAX)),
    )


def compare_to_baseline(base_summary, base_validated, summary, validated):
    base_rows = base_validated["case"]["history"]
    rows = validated["case"]["history"]
    overrides = {}
    for target in CHECK_FRACTIONS:
        base_row = next(r for r, f in zip(base_rows, row_fraction_values(base_rows))
                        if abs(f - target) <= 1e-12)
        row = next(r for r, f in zip(rows, row_fraction_values(rows))
                   if abs(f - target) <= 1e-12)
        base_state, state = _state(base_row), _state(row)
        override = {}
        for key in ("force_N", "cmod_m", "elastic_J", "fracture_J",
                    "work_trapezoid_J", "work_gap_J"):
            override[key] = state[key] - base_state[key]
        override["force_rel"] = (
            override["force_N"] / base_state["force_N"]
            if base_state["force_N"] else None)
        override["cmod_rel"] = (
            override["cmod_m"] / base_state["cmod_m"]
            if base_state["cmod_m"] else None)
        override["gap_rel_stored"] = (
            state["gap_rel_stored"] - base_state["gap_rel_stored"])
        override["gap_rel_work"] = (
            state["gap_rel_work"] - base_state["gap_rel_work"])
        overrides[f"{target:g}"] = override
    base_peak, peak = base_summary["peak"], summary["peak"]
    base_final, final = base_summary["final"], summary["final"]
    return dict(
        level=summary["level"], h_m=summary["h_m"], label="level minus baseline",
        common_fractions=overrides,
        peak=dict(
            force_difference_N=peak["force_N"] - base_peak["force_N"],
            force_relative=(peak["force_N"] / base_peak["force_N"] - 1.0
                            if base_peak["force_N"] else None),
            travel_difference_m=peak["travel_m"] - base_peak["travel_m"],
            cmod_difference_m=peak["cmod_m"] - base_peak["cmod_m"],
            fraction_baseline=base_peak["fraction"],
            fraction_case=peak["fraction"],
            max_damage_difference=(
                peak["max_damage"] - base_peak["max_damage"]
                if peak["max_damage"] is not None
                and base_peak["max_damage"] is not None else None)),
        final=dict(
            force_difference_N=final["force_N"] - base_final["force_N"],
            cmod_difference_m=final["cmod_m"] - base_final["cmod_m"],
            elastic_difference_J=final["elastic_J"] - base_final["elastic_J"],
            fracture_difference_J=final["fracture_J"] - base_final["fracture_J"],
            work_difference_J=(final["work_trapezoid_J"]
                               - base_final["work_trapezoid_J"]),
            work_gap_difference_J=final["work_gap_J"] - base_final["work_gap_J"],
            gap_rel_stored=final["gap_rel_stored"] - base_final["gap_rel_stored"],
            gap_rel_work=final["gap_rel_work"] - base_final["gap_rel_work"],
            max_damage_difference=(
                summary["max_damage"] - base_summary["max_damage"])),
    )


def build_report(cases):
    if BASELINE_LEVEL not in cases:
        raise ValueError("a baseline case (h = 10 mm) is required")
    validated = {name: validate_case(case, name=name, level=name)
                 for name, case in cases.items()}
    summaries = {name: summarize(case) for name, case in validated.items()}
    comparisons = {
        name: compare_to_baseline(
            summaries[BASELINE_LEVEL], validated[BASELINE_LEVEL],
            summaries[name], case)
        for name, case in validated.items() if name != BASELINE_LEVEL}
    return dict(
        specimen=SPECIMEN,
        simulated_aggregates_only=True,
        refinement_axis="spatial_mesh_h",
        protocol=dict(
            geometry_m=dict(GEOMETRY), gc_J_m2=GC, ell_m=ELL, eta=ETA,
            final_travel_m=TRAVEL_M, requested_width_m=WIDTH_M,
            steps=STEPS, fractions=list(FRACTIONS), unilateral=True,
            align_pad=True, solver="direct",
            mechanical_tolerance=MECHANICAL_TOLERANCE,
            damage_tolerance=DAMAGE_TOLERANCE,
            coherence_tolerances=dict(
                force_balance_abs_N=FORCE_BALANCE_ABS_TOL_N,
                force_balance_rel=FORCE_BALANCE_REL_TOL,
                energy_abs_J=ENERGY_ABS_TOL_J,
                energy_rel=ENERGY_REL_TOL,
                elastic_abs_J=ELASTIC_ABS_TOL_J,
                elastic_rel=ELASTIC_REL_TOL),
            scientific_energy_criteria=dict(
                prepeak_gap_max=PRE_PEAK_GAP_RATIO_MAX,
                global_gap_max=GLOBAL_GAP_RATIO_MAX,
                definition="absolute relative gap; diagnostic only, distinct "
                           "from coherence rejection"),
            reference_commit=REFERENCE_COMMIT,
            historical_binary_sha256=HISTORICAL_BINARY_SHA256,
            levels={name: LEVELS[name] for name in validated}),
        cases=summaries,
        comparisons_vs_baseline=comparisons,
        limitations=[
            "Only the mesh size h changes; the 20-step load grid, geometry, "
            "notch, supports, unilateral platen, Gc, ell, eta, travel and "
            "tolerances are frozen and asserted.",
            "This is distinct from ../refinement/, which refines the load "
            "step grid on the single h = 10 mm mesh.",
            "Meshes are independently generated and not nested; the number "
            "of platen candidate nodes changes with h while the 20 mm span "
            "is held by aligned columns.",
            "ell = 10 mm is fixed while h varies, so h/ell changes and the "
            "localized damage band is resolved differently.",
            "Scalar damage summaries can be compared; nodal damage fields "
            "live on different meshes and are not compared node by node.",
            "At h = 20 mm the sampled peak is at the final boundary: it is "
            "only a lower bound, not an interior peak.",
            "Post-peak localization is not unique: the published direct/PCG "
            "comparison shows mirror-related damage branches around the "
            "notch crown. The direct branch is used for every level and "
            "post-peak nodal fields are not claimed unique.",
            "The reference direct control follows ba421d3 with historical "
            f"binary SHA-256 {HISTORICAL_BINARY_SHA256}; the solver was not "
            "rebuilt or rerun for the regenerate-only synthesis.",
            "Consistency defects (force balance, unilateral traction, "
            "recomputed fracture/elastic energies) are rejected separately "
            "from the scientific 5% global / 0.1% pre-peak gap criteria.",
            "No convergence order, mesh-convergence claim or closed energy "
            "balance is claimed.",
        ])


def _run_command(archive, binary, output, comparison, *, h, timeout):
    return [
        sys.executable,
        str(STUDY_DIR / "bending_path.py"),
        str(archive), str(output),
        "--comparison", str(comparison),
        "--specimen", SPECIMEN,
        "--unilateral", "--align-pad",
        "--gc", repr(GC), "--travel", repr(TRAVEL_M),
        "--steps", str(STEPS), "--h", repr(h),
        "--timeout", repr(float(timeout)),
        "--binary", str(binary),
        "--require-study-lock",
    ]


DEFAULT_LOCK_PATH = Path("/tmp/catory-heavy.lock")


class _LockState(Enum):
    NO_MATCH = auto()
    OPEN_UNLOCKED = auto()
    EXCLUSIVE = auto()


def _live_parent_pid(pid: int) -> int:
    """Return the parent PID after verifying that pid is live."""
    # comm can contain spaces, closing parentheses and non-UTF-8 bytes.
    record = Path(f"/proc/{pid}/stat").read_bytes()
    _, separator, tail = record.rpartition(b") ")
    fields = tail.split()
    if (not record.startswith(f"{pid} (".encode()) or not separator
            or len(fields) < 2 or not fields[1].isdigit()
            or len(fields[0]) != 1 or fields[0] not in b"RSDTtWPIK"):
        raise ValueError(f"invalid or dead process {pid}")
    return int(fields[1])


def _live_ancestors() -> Set[int]:
    pid = os.getpid()
    seen = set()
    while pid > 0 and pid not in seen:
        seen.add(pid)
        try:
            pid = _live_parent_pid(pid)
        except ValueError as exc:
            raise RuntimeError(f"cannot verify live ancestor {pid}") from exc
    return seen


def _check_lock_owner(owner: int) -> None:
    if owner not in _live_ancestors():
        raise RuntimeError(f"flock owner {owner} is not self or a live ancestor")


def _check_proc_locks(records: str, target: os.stat_result, lock_path: Path) -> None:
    identity = os.major(target.st_dev), os.minor(target.st_dev), target.st_ino
    ancestors = None
    for line in records.splitlines():
        fields = line.split()
        # Waiters have '->' in place of the lock type.
        if len(fields) < 6 or fields[1] != "FLOCK":
            continue
        major, minor, inode = fields[5].split(":")
        if (int(major, 16), int(minor, 16), int(inode)) != identity:
            continue
        if ancestors is None:
            ancestors = _live_ancestors()
        owner = int(fields[4])
        if owner in ancestors:
            raise RuntimeError(
                f"self or ancestor {owner} holds a {fields[3].lower()} flock on "
                f"{lock_path} without an inherited descriptor; "
                "wrapping with flock would deadlock")
        # An ancestor may still hold the open file after the acquirer exits.
        try:
            _live_parent_pid(owner)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"ambiguous flock on {lock_path}: cannot verify that acquirer "
                f"pid {owner} is live; cannot rule out ancestor deadlock") from exc


def _inspect_fdinfo(info: str, target: os.stat_result) -> _LockState:
    state = _LockState.OPEN_UNLOCKED
    for line in info.splitlines():
        if not line.lstrip().startswith("lock:"):
            continue
        match = re.fullmatch(
            r"lock:\s+[0-9]+:\s+FLOCK\s+ADVISORY\s+(READ|WRITE)\s+"
            r"([0-9]+)\s+([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9]+)\s+0\s+EOF",
            line.rstrip())
        if not match or state is _LockState.EXCLUSIVE:
            raise RuntimeError(f"ambiguous lock record: {line}")
        mode, owner, major, minor, inode = match.groups()
        if (int(major, 16), int(minor, 16), int(inode, 10)) != (
                os.major(target.st_dev), os.minor(target.st_dev), target.st_ino):
            raise RuntimeError(f"lock identity mismatch: {line}")
        if mode == "READ":
            raise RuntimeError("shared flock cannot protect a heavy calculation")
        _check_lock_owner(int(owner))
        state = _LockState.EXCLUSIVE
    return state


def _inspect_lock(lock_path: Path) -> Tuple[_LockState, Optional[int]]:
    if sys.platform != "linux":
        raise RuntimeError("heavy calculations require Linux procfs lock inspection")
    fdinfo = Path("/proc/self/fdinfo")
    # Check both directories even when the lock file has not been created.
    os.listdir(fdinfo)
    entries = os.listdir("/proc/self/fd")
    locks = Path("/proc/locks")
    try:
        target = os.stat(lock_path)
    except FileNotFoundError:
        if lock_path.is_symlink():
            raise RuntimeError(f"broken lock symlink: {lock_path}")
        locks.read_text(encoding="ascii")
        return _LockState.NO_MATCH, None
    if not stat.S_ISREG(target.st_mode):
        raise RuntimeError(f"lock path is not a regular file: {lock_path}")

    state = _LockState.NO_MATCH
    exclusive_fd = None
    for entry in entries:
        fd = int(entry)
        try:
            opened = os.fstat(fd)
        except OSError as exc:
            if exc.errno == errno.EBADF:  # listdir's own descriptor has closed
                continue
            raise
        if not os.path.samestat(opened, target):
            continue
        try:
            info = (fdinfo / entry).read_text(encoding="ascii")
        except FileNotFoundError:
            try:
                os.fstat(fd)
            except OSError as exc:
                if exc.errno == errno.EBADF:
                    continue
                raise
            raise
        current = _inspect_fdinfo(info, target)
        if state is not _LockState.EXCLUSIVE:
            state = current
        if current is _LockState.EXCLUSIVE and (exclusive_fd is None or exclusive_fd < 3):
            exclusive_fd = fd
    if exclusive_fd is None:
        _check_proc_locks(locks.read_text(encoding="ascii"), target, lock_path)
    elif exclusive_fd < 3:
        raise RuntimeError("inherited exclusive flock on standard descriptor (0-2) is not supported")
    if not os.path.samestat(target, os.stat(lock_path)):
        raise RuntimeError(f"lock file changed during inspection: {lock_path}")
    return state, exclusive_fd


def _checked_lock(lock_path: Path) -> Tuple[_LockState, Optional[int]]:
    try:
        return _inspect_lock(lock_path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot inspect Linux procfs or lock {lock_path}: {exc}") from exc


def _lock_held_by_ancestor(lock_path: Path = DEFAULT_LOCK_PATH) -> bool:
    return _checked_lock(lock_path)[0] is _LockState.EXCLUSIVE


def _locked_launch(
        command, lock_path: Path = DEFAULT_LOCK_PATH,
) -> Tuple[List[str], Tuple[int, ...]]:
    state, fd = _checked_lock(lock_path)
    if state is _LockState.EXCLUSIVE:
        if fd is None or fd < 3:
            raise RuntimeError("exclusive flock requires a dedicated descriptor (>= 3)")
        return list(command), (fd,)
    return ["flock", str(lock_path), *command], ()


def _locked_command(command, lock_path: Path = DEFAULT_LOCK_PATH) -> List[str]:
    return _locked_launch(command, lock_path)[0]


def _check_work_dir(path):
    resolved = Path(path).resolve()
    root = REPO_ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise ValueError(
            "work directory must be outside the repository; raw simulation "
            "fields are not committed")
    return resolved


def preflight(archive, binary, work_dir, baseline=None, levels=None):
    from extract import extract

    archive = Path(archive).resolve()
    binary = Path(binary).resolve()
    if not archive.is_file():
        raise ValueError(f"archive not found: {archive}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"solver binary is not executable: {binary}")
    if shutil.which("flock") is None:
        raise ValueError("flock is required for heavy calculations")
    work = _check_work_dir(work_dir)
    record = extract(archive, SPECIMEN)
    if record["geometry_m"] != GEOMETRY:
        raise ValueError("archive Ep121 geometry differs from the frozen protocol")
    binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    baseline_info = None
    if baseline is not None:
        baseline_info = validate_case(
            json.loads(Path(baseline).read_text(encoding="utf-8")),
            name=BASELINE_LEVEL, level=BASELINE_LEVEL)
    selected = list(levels) if levels else list(LEVELS)
    manifest = mesh_manifest(work, selected)
    return dict(
        archive=str(archive),
        archive_sha256=record.get("archive_sha256"),
        binary=str(binary), binary_sha256=binary_sha,
        work_dir=str(work),
        lock=str(DEFAULT_LOCK_PATH),
        baseline_validated=baseline_info is not None,
        selected_levels=selected,
        meshes={name: {k: v for k, v in item.items() if k != "file"}
                for name, item in manifest["levels"].items()},
        recommended_timeouts_s={
            name: RECOMMENDED_TIMEOUT_S[name] for name in selected},
        planned_commands={
            name: _run_command(
                archive, binary, work / f"{name}.json",
                work / f"{name}-cmp.json", h=LEVELS[name],
                timeout=RECOMMENDED_TIMEOUT_S[name])
            for name in selected},
    )


def run_cases(archive, binary, work_dir, levels, *, timeout=None,
              dry_run=False):
    work = _check_work_dir(work_dir)
    preflight(archive, binary, work, levels=levels)
    results = {}
    env = dict(os.environ, PYTHONPATH="python")
    for name in levels:
        h = LEVELS[name]
        level_timeout = (RECOMMENDED_TIMEOUT_S[name]
                         if timeout is None else timeout)
        output = work / f"{name}.json"
        comparison = work / f"{name}-cmp.json"
        command, pass_fds = _locked_launch(_run_command(
            archive, binary, output, comparison, h=h, timeout=level_timeout))
        if dry_run:
            print(" ".join(command))
            continue
        # After exec, bending_path.py --require-study-lock rechecks the exclusive
        # lock and forwards its fd via footprint.probe to model.solve(pass_fds=...).
        completed = subprocess.run(command, env=env, check=False, pass_fds=pass_fds)
        if completed.returncode != 0 or not output.exists():
            raise SystemExit(
                f"{name} failed with status {completed.returncode}; "
                "no partial history was accepted")
        results[name] = validate_case(
            json.loads(output.read_text(encoding="utf-8")),
            name=name, level=name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preflight", help="check inputs and mesh levels")
    pre.add_argument("--archive", type=Path, required=True)
    pre.add_argument("--binary", type=Path, required=True)
    pre.add_argument("--work-dir", type=Path, required=True)
    pre.add_argument("--baseline", type=Path)
    pre.add_argument("--levels", nargs="+", choices=tuple(LEVELS))

    meshes = sub.add_parser("meshes", help="generate and assert level meshes")
    meshes.add_argument("--work-dir", type=Path, required=True)
    meshes.add_argument("--levels", nargs="+", choices=tuple(LEVELS))
    meshes.add_argument("--output", type=Path)

    run = sub.add_parser("run", help="run selected levels under the heavy lock")
    run.add_argument("--archive", type=Path, required=True)
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--work-dir", type=Path, required=True)
    run.add_argument("--levels", nargs="+", choices=tuple(LEVELS), required=True)
    run.add_argument("--timeout", type=float, default=None,
                     help="per-solve timeout in s; default depends on level")
    run.add_argument("--dry-run", action="store_true")

    summary = sub.add_parser("summarize", help="write aggregate comparison JSON")
    summary.add_argument("--case", action="append", required=True,
                         help="name=path; name is a frozen level label")
    summary.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.command == "preflight":
        report = preflight(args.archive, args.binary, args.work_dir,
                           args.baseline, args.levels)
        print(json.dumps(report, allow_nan=False, indent=2))
    elif args.command == "meshes":
        manifest = mesh_manifest(args.work_dir, args.levels)
        text = json.dumps(manifest, allow_nan=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    elif args.command == "run":
        results = run_cases(
            args.archive, args.binary, args.work_dir, args.levels,
            timeout=args.timeout, dry_run=args.dry_run)
        if not args.dry_run:
            print(json.dumps({
                name: summarize(item) for name, item in results.items()},
                allow_nan=False, indent=2))
    elif args.command == "summarize":
        cases = {}
        for item in args.case:
            if "=" not in item:
                raise SystemExit("--case expects name=path")
            name, path = item.split("=", 1)
            if not name or name in cases:
                raise SystemExit(f"invalid or duplicate case name: {name!r}")
            if name not in LEVELS:
                raise SystemExit(f"unknown level name: {name!r}")
            cases[name] = json.loads(Path(path).read_text(encoding="utf-8"))
        report = build_report(cases)
        text = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)


if __name__ == "__main__":
    main()
