#!/usr/bin/env python3
"""Offline pilot for spatial verification of the coupled T3 reinforced tie.

The model is a non-affine trapezoidal tie (x in [0, 0.8] m, centred width
0.16 -> 0.10 m) plus a parallel rectangular affine control (same width 0.16 m).
Three nested T3 meshes are generated from a 6x2 cell grid with a fixed
diagonal and two midpoint subdivisions (21, 65, 225 nodes; T <= 2N).

No solver is run by the default dry-run path and none is run by the offline
tests, which use synthetic payloads and a fake executable.  A future explicit
--execute invocation depends on the heavy lock and memory preflight guards
from the adjacent `reinforced/validation/tie2d_refinement/preflight.py`
(integrated on main in `af585a6`); this
module never copies or bypasses those guards.

Scope: verification of elastic consistency on three nested meshes.  The
reference is limited to equilibrium, energy identity on the common partition
and the rectangular affine patch.  It is neither a convergence-order proof nor
an experimental or structural validation; stress concentrations at the two
bar ends and at the sloping boundaries are a documented limitation.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

HERE = Path(__file__).resolve().parent
REINFORCED = HERE.parents[1]
REPO_ROOT = HERE.parents[2]
if str(REINFORCED) not in sys.path:
    sys.path.insert(0, str(REINFORCED))
import pilot  # noqa: E402

SCHEMA_VERSION = 1
GUARD_COMMIT = "af585a6"
GUARD_RELATIVE_PATH = "reinforced/validation/tie2d_refinement/preflight.py"
GUARD_PATH = REPO_ROOT / GUARD_RELATIVE_PATH
# SHA-256 of the adjacent preflight.py integrated on main in af585a6
GUARD_PREFLIGHT_SHA256 = (
    "a0af5e69a4736e632adcfdc0073e8cb145adc7e6631c8257e7aba3e5251da38f"
)
SIGNAL_GRACE_S = 0.2
CHILD_REAP_TIMEOUT_S = 5.0
POLL_INTERVAL_S = 0.02
DRAIN_TIMEOUT_S = 2.0

# Frozen model definition (SI units).
L = 0.80
WIDTH_LEFT = 0.16
WIDTH_RIGHT = 0.10
RECT_WIDTH = WIDTH_LEFT
HEIGHT_REF_LEFT = WIDTH_LEFT / 2.0
THICKNESS = 0.10
BAR_Y = 0.00317
AS = 3.0e-4
EC = 30.0e9
NU = 0.2
ES = 210.0e9
FY = 500.0e6
HARDENING = 2.0e9
RIGHT_DISP = 40.0e-6
LOADS = (0.0, RIGHT_DISP)
FORMULATION = "uniform_smeared_net"
INITIAL_NX = 6
INITIAL_NY = 2
LEVELS = (0, 1, 2)
DOMAINS = ("trapezoid", "rectangle")
EXPECTED_COUNTS = {
    0: (21, 24, 12, 35),
    1: (65, 96, 24, 119),
    2: (225, 384, 48, 431),
}

# Frozen criteria, fixed before any real solver measurement.
DISP_REL = 1e-12
DISP_ABS_M = 1e-14                 # Blood COUPLED_STEP_REL * max(|u_bar|, 1 m)
STRAIN_REL = 1e-9
STRAIN_ABS = 1e-12
STRESS_REL = 1e-9
STRESS_ABS_PA = 1e-6
FORCE_REL = 1e-9
FORCE_ABS_N = 1e-8
ENERGY_REL = 1e-9
ENERGY_ABS_J = 1e-12
ENERGY_DENSITY_ABS_J_M3 = 1e-9
WORK_REL = 1e-8
WORK_ABS_J = 1e-9
RESIDUAL_REL_TO_REACTION = 1e-10
RESIDUAL_ABS_N = 1e-8
COHERENCE_REL = 1e-8
COHERENCE_ABS = 1e-8
GLOBAL_BALANCE_REL = 1e-9
MOMENT_REL = 1e-9
STATE_ABS = 1e-12
PARTITION_LENGTH_REL = 1e-12
MESH_AREA_ABS_M2 = 1e-12
THICKNESS_REL = 1e-12
VOLUME_REL = 1e-12
BAR_CLEARANCE_MIN_M = 1e-9
NONAFFINITY_MIN = 1e-4
AFFINE_NONAFFINITY_MAX = 1e-7
AFFINE_DISP_REL = 1e-12
AFFINE_DISP_ABS_M = 1e-14
AFFINE_REACTION_REL = 1e-8
AFFINE_REACTION_ABS_N = 1e-4
AFFINE_ENERGY_REL = 1e-8
AFFINE_ENERGY_ABS_J = 1e-9
ENERGY_MONOTONE_TOL_REL = 1e-9
ENERGY_MONOTONE_TOL_ABS_J = 1e-9
ENERGY_DECREASE_MIN_J = 1e-8
ENERGY_IDENTITY_ABS_J = 1e-9
ENERGY_IDENTITY_REL = 1e-6

# Mirrors the guard budget constants for dry-run reporting only.  Execution
# calls the shared guard module through an explicit dependency.
GUARD_BASE_BYTES = 64 * 1024 * 1024
GUARD_DENSE_BYTES_PER_DOF_SQUARED = 32
GUARD_ELEMENT_BYTES = 256
GUARD_PARSER_RECORD_BYTES = 2048
GUARD_SAFETY_FACTOR = 2
GUARD_RESERVE_BYTES = 256 * 1024 * 1024
GUARD_MIN_AVAILABLE_BYTES = 4 * 1024 * 1024 * 1024

CRITERIA = {
    "displacement_rel": DISP_REL,
    "displacement_abs_m": DISP_ABS_M,
    "strain_rel": STRAIN_REL,
    "strain_abs": STRAIN_ABS,
    "stress_rel": STRESS_REL,
    "stress_abs_Pa": STRESS_ABS_PA,
    "force_rel": FORCE_REL,
    "force_abs_N": FORCE_ABS_N,
    "energy_rel": ENERGY_REL,
    "energy_abs_J": ENERGY_ABS_J,
    "energy_density_abs_J_m3": ENERGY_DENSITY_ABS_J_M3,
    "work_rel": WORK_REL,
    "work_abs_J": WORK_ABS_J,
    "residual_rel_to_reaction": RESIDUAL_REL_TO_REACTION,
    "residual_abs_N": RESIDUAL_ABS_N,
    "coherence_rel": COHERENCE_REL,
    "coherence_abs": COHERENCE_ABS,
    "global_balance_rel": GLOBAL_BALANCE_REL,
    "moment_rel": MOMENT_REL,
    "state_abs": STATE_ABS,
    "partition_length_rel": PARTITION_LENGTH_REL,
    "mesh_area_abs_m2": MESH_AREA_ABS_M2,
    "thickness_rel": THICKNESS_REL,
    "volume_rel": VOLUME_REL,
    "bar_clearance_min_m": BAR_CLEARANCE_MIN_M,
    "nonaffinity_min": NONAFFINITY_MIN,
    "affine_nonaffinity_max": AFFINE_NONAFFINITY_MAX,
    "affine_disp_rel": AFFINE_DISP_REL,
    "affine_disp_abs_m": AFFINE_DISP_ABS_M,
    "affine_reaction_rel": AFFINE_REACTION_REL,
    "affine_reaction_abs_N": AFFINE_REACTION_ABS_N,
    "affine_energy_rel": AFFINE_ENERGY_REL,
    "affine_energy_abs_J": AFFINE_ENERGY_ABS_J,
    "energy_monotone_tol_rel": ENERGY_MONOTONE_TOL_REL,
    "energy_monotone_tol_abs_J": ENERGY_MONOTONE_TOL_ABS_J,
    "energy_decrease_min_J": ENERGY_DECREASE_MIN_J,
    "energy_identity_abs_J": ENERGY_IDENTITY_ABS_J,
    "energy_identity_rel": ENERGY_IDENTITY_REL,
    "combined_tolerance": "abs(got-want) <= max(abs_tol, rel_tol*abs(want))",
    "blood_max_nodes": 256,
    "levels": list(LEVELS),
    "loads_m": list(LOADS),
    "formulation": FORMULATION,
    "bar_y_m": BAR_Y,
    "right_disp_m": RIGHT_DISP,
}


class EvaluationError(ValueError):
    """Payload structure violated before constitutive comparisons."""


class RunError(RuntimeError):
    """Solver invocation/output failure with raw evidence preserved."""

    def __init__(self, message, *, returncode=None, stdout="", stderr="",
                 timed_out=False, signum=None, additional_signals=(),
                 stdout_sha256=None, stderr_sha256=None, input_sha256=None,
                 input_size_bytes=None):
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.timed_out = bool(timed_out)
        self.signum = signum
        self.additional_signals = list(additional_signals)
        self.stdout_sha256 = stdout_sha256
        self.stderr_sha256 = stderr_sha256
        self.input_sha256 = input_sha256
        self.input_size_bytes = input_size_bytes


class ProcessGroupSurvivalError(RunError):
    """A private child process group survived cleanup; lock must stay held."""


class DependencyError(RuntimeError):
    """Shared execution guard module is missing or malformed."""


class Recorder:
    def __init__(self):
        self.failures = []
        self.max_ratios = {}

    def require(self, category, field, condition, message, *, step=None,
                ratio=None, actual=None, expected=None, tol=None):
        if ratio is not None and math.isfinite(ratio):
            key = f"{category}:{field}"
            self.max_ratios[key] = max(self.max_ratios.get(key, 0.0), ratio)
        if condition:
            return True
        record = {
            "category": category,
            "step": step,
            "field": field,
            "message": message,
        }
        if actual is not None:
            record["actual"] = actual
        if expected is not None:
            record["expected"] = expected
        if tol is not None:
            record["tolerance"] = tol
        if ratio is not None:
            record["ratio"] = ratio
        self.failures.append(record)
        return False

    def close(self, category, field, got, want, rel_tol, abs_tol, *,
              step=None):
        tol = max(abs_tol, rel_tol * abs(want))
        if not (isinstance(got, (int, float)) and not isinstance(got, bool)
                and math.isfinite(got)):
            return self.require(
                category, field, False,
                f"non-finite or invalid value {got!r}",
                step=step, actual=repr(got), expected=want, tol=tol,
            )
        error = abs(got - want)
        ratio = error / tol if tol > 0.0 else (0.0 if error == 0.0 else math.inf)
        return self.require(
            category, field, error <= tol,
            f"{got:.17g} differs from {want:.17g} by {error:.3e} > {tol:.3e}",
            step=step, ratio=ratio, actual=got, expected=want, tol=tol,
        )

    def merge(self, report):
        for failure in report.get("failures", []):
            self.failures.append(dict(failure))
        for key, value in report.get("max_ratios", {}).items():
            self.max_ratios[key] = max(self.max_ratios.get(key, 0.0), value)


@dataclass(frozen=True)
class Mesh:
    domain: str
    level: int
    nodes: tuple[tuple[float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]


def _check_domain(domain):
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")


def _width(domain, x):
    if domain == "rectangle":
        return RECT_WIDTH
    return WIDTH_LEFT + (WIDTH_RIGHT - WIDTH_LEFT) * (x / L)


def _initial_mesh(domain):
    _check_domain(domain)
    nx, ny = INITIAL_NX, INITIAL_NY
    nodes = []
    for iy in range(ny + 1):
        v = iy / ny
        for ix in range(nx + 1):
            r = ix / nx
            x = L * r
            w = (RECT_WIDTH if domain == "rectangle"
                 else WIDTH_LEFT + (WIDTH_RIGHT - WIDTH_LEFT) * r)
            nodes.append((x, (v - 0.5) * w))
    triangles = []
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            n00 = iy * stride + ix
            n10 = n00 + 1
            n01 = n00 + stride
            n11 = n01 + 1
            # Fixed diagonal n00--n11 in every cell.
            triangles.append((n00, n10, n11))
            triangles.append((n00, n11, n01))
    return Mesh(domain, 0, tuple(nodes), tuple(triangles))


def _refine_mesh(mesh):
    nodes = list(mesh.nodes)
    midpoint = {}

    def mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in midpoint:
            midpoint[key] = len(nodes)
            ax, ay = nodes[a]
            bx, by = nodes[b]
            nodes.append(((ax + bx) * 0.5, (ay + by) * 0.5))
        return midpoint[key]

    triangles = []
    for a, b, c in mesh.triangles:
        ab = mid(a, b)
        bc = mid(b, c)
        ca = mid(c, a)
        triangles.extend((
            (a, ab, ca),
            (b, bc, ab),
            (c, ca, bc),
            (ab, bc, ca),
        ))
    return Mesh(mesh.domain, mesh.level + 1, tuple(nodes), tuple(triangles))


@lru_cache(maxsize=None)
def get_meshes(domain):
    _check_domain(domain)
    levels = [_initial_mesh(domain)]
    for _ in range(2):
        levels.append(_refine_mesh(levels[-1]))
    return tuple(levels)


def _triangle_geometry(nodes, conn):
    i0, i1, i2 = conn
    x0, y0 = nodes[i0]
    x1, y1 = nodes[i1]
    x2, y2 = nodes[i2]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = abs(det) * 0.5
    if det == 0.0 or not math.isfinite(det):
        raise ValueError("degenerate triangle")
    gx = ((y1 - y2) / det, (y2 - y0) / det, (y0 - y1) / det)
    gy = ((x2 - x1) / det, (x0 - x2) / det, (x1 - x0) / det)
    return gx, gy, area, det


def _plane_stress_matrix():
    d11 = EC / (1.0 - NU * NU)
    d12 = NU * d11
    d33 = 0.5 * EC / (1.0 + NU)
    return d11, d12, d33


def _domain_area(domain):
    _check_domain(domain)
    if domain == "rectangle":
        return L * RECT_WIDTH
    return L * (WIDTH_LEFT + WIDTH_RIGHT) * 0.5


def _domain_polygon(domain):
    _check_domain(domain)
    if domain == "rectangle":
        hw = RECT_WIDTH * 0.5
        return ((0.0, -hw), (L, -hw), (L, hw), (0.0, hw))
    return (
        (0.0, -WIDTH_LEFT * 0.5),
        (L, -WIDTH_RIGHT * 0.5),
        (L, WIDTH_RIGHT * 0.5),
        (0.0, WIDTH_LEFT * 0.5),
    )


def _polygon_is_convex_ccw(points):
    if len(points) < 3:
        return False
    sign = None
    for i in range(len(points)):
        ax, ay = points[i]
        bx, by = points[(i + 1) % len(points)]
        cx, cy = points[(i + 2) % len(points)]
        cross = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
        if cross == 0.0:
            return False
        current = 1 if cross > 0.0 else -1
        if sign is None:
            sign = current
        elif current != sign:
            return False
    return sign == 1


def boundary_conditions(mesh):
    tol = 1e-12 * max(1.0, L)
    left = tuple(
        i for i, (x, y) in enumerate(mesh.nodes) if abs(x) <= tol
    )
    right = tuple(
        i for i, (x, y) in enumerate(mesh.nodes) if abs(x - L) <= tol
    )
    if not left or not right:
        raise ValueError("mesh lacks a left or right boundary node")
    bottom_left = min(left, key=lambda i: (mesh.nodes[i][1], i))
    fixed = tuple((i, 0) for i in left) + ((bottom_left, 1),)
    driven = tuple((i, 0) for i in right)
    return fixed, driven, left, right, bottom_left


def _rebar():
    return pilot.Rebar(AS, 0.0, BAR_Y, L, BAR_Y)


@lru_cache(maxsize=None)
def get_segments(domain, level):
    meshes = get_meshes(domain)
    if level not in LEVELS:
        raise ValueError("unknown mesh level")
    mesh = meshes[level]
    return pilot.partition_bar(mesh.nodes, mesh.triangles, _rebar())


@lru_cache(maxsize=None)
def get_model_bundle(domain, level):
    if level not in LEVELS:
        raise ValueError("unknown mesh level")
    mesh = get_meshes(domain)[level]
    fixed, driven, left, right, bottom_left = boundary_conditions(mesh)
    model = pilot.CoupledTieModel(
        pilot.ElasticConcrete(EC, NU),
        pilot.Steel(ES, FY, HARDENING),
        THICKNESS,
        FORMULATION,
        mesh.nodes,
        mesh.triangles,
        _rebar(),
        fixed,
        driven,
    )
    return model, mesh, fixed, driven


def _uniform_thickness(mesh):
    total_area = math.fsum(
        _triangle_geometry(mesh.nodes, conn)[2] for conn in mesh.triangles
    )
    return THICKNESS - AS * L / total_area, total_area


def geometry_report(domain, level, mesh=None):
    _check_domain(domain)
    recorder = Recorder()
    if level not in LEVELS:
        recorder.require("geometry", "level", False, f"unknown level {level!r}")
        return {"passed": False, "failures": recorder.failures,
                "max_ratios": recorder.max_ratios, "details": {}}
    if mesh is None:
        mesh = get_meshes(domain)[level]
    recorder.require(
        "geometry", "domain_match", mesh.domain == domain,
        f"mesh domain {mesh.domain!r} != {domain!r}",
    )
    nodes, triangles = mesh.nodes, mesh.triangles
    expected_nodes, expected_triangles, expected_segments, expected_free = (
        EXPECTED_COUNTS[level]
    )
    recorder.require(
        "geometry", "node_count", len(nodes) == expected_nodes,
        f"node count {len(nodes)} != {expected_nodes}",
    )
    recorder.require(
        "geometry", "triangle_count", len(triangles) == expected_triangles,
        f"triangle count {len(triangles)} != {expected_triangles}",
    )
    recorder.require(
        "geometry", "elements_le_twice_nodes",
        len(triangles) <= 2 * len(nodes),
        f"{len(triangles)} triangles > 2*{len(nodes)} nodes",
    )
    polygon = _domain_polygon(domain)
    recorder.require(
        "geometry", "convex_polygon_ccw", _polygon_is_convex_ccw(polygon),
        f"{domain} boundary polygon is not strictly convex counter-clockwise",
    )
    analytic_area = _domain_area(domain)
    area_sum = 0.0
    min_orientation = math.inf
    max_out_of_domain = 0.0
    for ti, conn in enumerate(triangles):
        if len(conn) != 3 or len(set(conn)) != 3:
            recorder.require("geometry", f"triangle_{ti}_vertices", False,
                             "triangle does not have three distinct nodes")
            continue
        if any(not 0 <= idx < len(nodes) for idx in conn):
            recorder.require("geometry", f"triangle_{ti}_range", False,
                             "triangle node index out of range")
            continue
        try:
            _gx, _gy, area, det = _triangle_geometry(nodes, conn)
        except ValueError as error:
            recorder.require("geometry", f"triangle_{ti}_geometry", False,
                             str(error))
            continue
        min_orientation = min(min_orientation, det)
        area_sum += area
    recorder.require(
        "geometry", "positive_ccw_triangles", min_orientation > 0.0,
        "mesh contains a clockwise or degenerate triangle",
    )
    recorder.close("geometry", "mesh_area_m2", area_sum, analytic_area,
                   1e-12, MESH_AREA_ABS_M2)
    for ni, (x, y) in enumerate(nodes):
        if not (math.isfinite(x) and math.isfinite(y)):
            recorder.require("geometry", f"node_{ni}_finite", False,
                             "non-finite node coordinate")
            continue
        if domain == "rectangle":
            w = RECT_WIDTH
        else:
            w = WIDTH_LEFT + (WIDTH_RIGHT - WIDTH_LEFT) * (x / L)
        outside = max(
            abs(x - L * 0.5) - L * 0.5,
            abs(y) - 0.5 * w,
            -x,
            x - L,
        )
        max_out_of_domain = max(max_out_of_domain, outside)
    recorder.require(
        "geometry", "nodes_inside_domain", max_out_of_domain <= 1e-12,
        f"node outside {domain} by {max_out_of_domain:.3e} m",
    )
    # Duplicate coordinates.
    min_node_distance = math.inf
    for i in range(len(nodes)):
        xi, yi = nodes[i]
        for j in range(i + 1, len(nodes)):
            xj, yj = nodes[j]
            d = math.hypot(xi - xj, yi - yj)
            if d < min_node_distance:
                min_node_distance = d
    recorder.require(
        "geometry", "distinct_nodes", min_node_distance > 1e-12,
        f"duplicate/coincident nodes: min distance {min_node_distance:.3e}",
    )
    # Bar clearance from every vertex and inside both end cross-sections.
    clearance = min(abs(y - BAR_Y) for _x, y in nodes)
    recorder.require(
        "geometry", "bar_clear_of_vertices", clearance > BAR_CLEARANCE_MIN_M,
        f"bar is only {clearance:.3e} m from a vertex",
    )
    for label, x in (("left", 0.0), ("right", L)):
        boundary_width = (RECT_WIDTH if domain == "rectangle"
                          else _width(domain, x))
        recorder.require(
            "geometry", f"bar_inside_{label}_section",
            abs(BAR_Y) < 0.5 * boundary_width,
            "bar endpoint lies outside the end cross-section",
        )
    # Nesting: level l nodes/triangles refine level l-1 by factor four.
    if level > 0:
        coarse = get_meshes(domain)[level - 1]
        recorder.require(
            "geometry", "coarse_nodes_preserved",
            nodes[:len(coarse.nodes)] == coarse.nodes,
            "refined mesh does not preserve coarse nodes as prefix",
        )
        recorder.require(
            "geometry", "four_children_per_parent",
            len(triangles) == 4 * len(coarse.triangles),
            "midpoint refinement does not produce four children per triangle",
        )
        max_child_area_error = 0.0
        min_child_bary = 1e9
        for p, parent in enumerate(coarse.triangles):
            parent_area = _triangle_geometry(coarse.nodes, parent)[2]
            child_area = 0.0
            for child in triangles[4 * p:4 * p + 4]:
                child_area += _triangle_geometry(nodes, child)[2]
            max_child_area_error = max(
                max_child_area_error, abs(child_area - parent_area)
            )
            for child in triangles[4 * p:4 * p + 4]:
                for idx in child:
                    x, y = nodes[idx]
                    bary = _barycentric(coarse.nodes, parent, x, y)
                    min_child_bary = min(min_child_bary, min(bary))
        recorder.require(
            "geometry", "child_areas_sum_to_parent",
            max_child_area_error <= 1e-12 * analytic_area,
            f"child area sum error {max_child_area_error:.3e}",
        )
        recorder.require(
            "geometry", "children_inside_parent",
            min_child_bary >= -1e-9,
            f"fine node outside parent by {-min_child_bary:.3e}",
        )
    fixed, driven, left, right, bottom_left = boundary_conditions(mesh)
    free_dofs = 2 * len(nodes) - len(fixed) - len(driven)
    recorder.require(
        "geometry", "free_dof_count", free_dofs == expected_free,
        f"free dof count {free_dofs} != {expected_free}",
    )
    details = {
        "domain": domain,
        "level": level,
        "nodes": len(nodes),
        "triangles": len(triangles),
        "free_dofs": free_dofs,
        "area_m2": area_sum,
        "bar_min_vertex_clearance_m": clearance,
        "min_node_distance_m": min_node_distance,
        "left_nodes": len(left),
        "right_nodes": len(right),
        "bottom_left_node": bottom_left,
        "fixed_dofs": len(fixed),
        "driven_dofs": len(driven),
    }
    return {
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "max_ratios": recorder.max_ratios,
        "details": details,
    }


def _barycentric(nodes, conn, x, y):
    i0, i1, i2 = conn
    x0, y0 = nodes[i0]
    x1, y1 = nodes[i1]
    x2, y2 = nodes[i2]
    det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    l1 = ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)) / det
    l2 = ((x2 - x) * (y0 - y) - (x0 - x) * (y2 - y)) / det
    l3 = 1.0 - l1 - l2
    return l1, l2, l3


def partition_report(domain, level, segments=None):
    recorder = Recorder()
    mesh = get_meshes(domain)[level]
    if segments is None:
        segments = get_segments(domain, level)
    segments = tuple(segments)
    triangles = mesh.triangles
    expected_segments = EXPECTED_COUNTS[level][2]
    recorder.require(
        "partition", "segment_count", len(segments) == expected_segments,
        f"segment count {len(segments)} != {expected_segments}",
    )
    recorder.require(
        "partition", "nonempty", len(segments) > 0,
        "bar partition produced no segment",
    )
    if not segments:
        return {
            "passed": False,
            "failures": recorder.failures,
            "max_ratios": recorder.max_ratios,
            "details": {"segments": 0},
        }
    triangle_index = {tuple(sorted(tri)): i for i, tri in enumerate(triangles)}
    total = 0.0
    previous_x = 0.0
    owners = []
    min_length = math.inf
    max_length = 0.0
    max_y_error = 0.0
    max_endpoint_outside = 0.0
    for s, seg in enumerate(segments):
        px, py, qx, qy = seg.px, seg.py, seg.qx, seg.qy
        length = seg.length
        if not all(math.isfinite(v) for v in (px, py, qx, qy, length)):
            recorder.require("partition", f"segment_{s}_finite", False,
                             "non-finite segment geometry")
            continue
        recorder.require(
            "partition", f"segment_{s}_positive",
            length > 0.0 and qx > px,
            "segment is not a positive rightward piece",
        )
        recorder.require(
            "partition", f"segment_{s}_start",
            abs(px - previous_x) <= 1e-12,
            f"gap/overlap at segment {s}: starts at {px:.17g}, "
            f"previous end {previous_x:.17g}",
        )
        previous_x = qx
        recorded_length = math.hypot(qx - px, qy - py)
        recorder.close("partition", f"segment_{s}_length", length,
                       recorded_length, PARTITION_LENGTH_REL,
                       PARTITION_LENGTH_REL * L)
        total += length
        min_length = min(min_length, length)
        max_length = max(max_length, length)
        max_y_error = max(max_y_error, abs(py - BAR_Y), abs(qy - BAR_Y))
        key = tuple(sorted(seg.nodes))
        owner = triangle_index.get(key)
        recorder.require(
            "partition", f"segment_{s}_owner",
            owner is not None,
            "segment owner triangle is not in the mesh",
        )
        if owner is None:
            continue
        owners.append(owner)
        for label, (x, y) in (("p", (px, py)), ("q", (qx, qy))):
            bary = _barycentric(mesh.nodes, triangles[owner], x, y)
            max_endpoint_outside = max(max_endpoint_outside, -min(bary))
            recorder.require(
                "partition", f"segment_{s}_{label}_inside",
                min(bary) >= -1e-9,
                f"segment endpoint {label} outside owner triangle",
            )
        for t in (0.25, 0.5, 0.75):
            x = px + t * (qx - px)
            y = py + t * (qy - py)
            bary = _barycentric(mesh.nodes, triangles[owner], x, y)
            recorder.require(
                "partition", f"segment_{s}_mid_inside",
                min(bary) >= -1e-9,
                "segment interior leaves owner triangle",
            )
    recorder.require(
        "partition", "starts_at_left_edge", abs(segments[0].px) <= 1e-12,
        "partition does not start at x=0",
    )
    recorder.require(
        "partition", "ends_at_right_edge",
        abs(segments[-1].qx - L) <= 1e-12,
        "partition does not end at x=L",
    )
    recorder.close("partition", "total_length_m", total, L,
                   PARTITION_LENGTH_REL, 1e-12)
    recorder.require(
        "partition", "endpoints_on_bar_y", max_y_error <= 1e-12,
        f"segment endpoint y error {max_y_error:.3e} m",
    )
    recorder.require(
        "partition", "owners_valid_inside", max_endpoint_outside <= 1e-9,
        f"segment loses owner containment by {max_endpoint_outside:.3e}",
    )
    details = {
        "segments": len(segments),
        "total_length_m": total,
        "min_length_m": min_length,
        "max_length_m": max_length,
        "owners": len(owners),
        "max_endpoint_outside": max_endpoint_outside,
    }
    return {
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "max_ratios": recorder.max_ratios,
        "details": details,
    }


def formulation_report(domain, level):
    recorder = Recorder()
    mesh = get_meshes(domain)[level]
    t_net, total_area = _uniform_thickness(mesh)
    recorder.require(
        "formulation", "uniform_thickness_positive",
        math.isfinite(t_net) and t_net > 0.0,
        f"net thickness {t_net!r} is not positive and finite",
    )
    gross_volume = THICKNESS * total_area
    concrete_volume = t_net * total_area
    steel_volume = AS * L
    recorder.close("formulation", "volume_conservation",
                   concrete_volume + steel_volume, gross_volume,
                   VOLUME_REL, 1e-15)
    details = {
        "formulation": FORMULATION,
        "uniform_thickness_m": t_net,
        "total_area_m2": total_area,
        "concrete_volume_m3": concrete_volume,
        "steel_volume_m3": steel_volume,
        "gross_volume_m3": gross_volume,
    }
    return {
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "max_ratios": recorder.max_ratios,
        "details": details,
    }


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise EvaluationError(f"{label} must be finite")
    return result


def _strict_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationError(f"{label} must be an integer")
    return value


def _require_mapping(value, label):
    if not isinstance(value, dict):
        raise EvaluationError(f"{label} must be an object")
    return value


def _require_sequence(value, label):
    if not isinstance(value, (list, tuple)):
        raise EvaluationError(f"{label} must be a list")
    return list(value)


def _require_keys(mapping, keys, label):
    for key in keys:
        if key not in mapping:
            raise EvaluationError(f"{label} is missing field {key!r}")
    return mapping


CONCRETE_KEYS = (
    "element", "area_m2", "thickness_m", "volume_m3", "exx", "eyy", "gxy",
    "sxx_Pa", "syy_Pa", "sxy_Pa", "damage", "kappa", "tangent_Pa",
    "secant_Pa", "energy_density_J_m3", "stored_energy_J",
)
STEEL_KEYS = (
    "segment", "length_m", "strain", "steel_stress_Pa", "steel_yield_Pa",
    "steel_plastic_strain", "steel_alpha", "steel_tangent_Pa",
    "steel_dissipation_J_m3", "steel_dissipation_step_J_m3",
    "steel_energy_J_m3", "steel_regime", "axial_force_N",
    "segment_energy_J", "segment_dissipation_step_J",
)
NODE_KEYS = (
    "node", "ux_m", "uy_m", "fx_concrete_N", "fy_concrete_N", "fx_steel_N",
    "fy_steel_N", "fx_total_N", "fy_total_N",
)
GLOBAL_KEYS = (
    "step", "u_bar_m", "free_dofs", "newton_iterations", "predictor_used",
    "residual_max_N", "residual_x_N", "residual_y_N",
    "tangent_condensed_N_per_m", "energy_concrete_J", "energy_steel_J",
    "energy_total_J", "dissipation_concrete_step_J",
    "dissipation_concrete_cum_J", "dissipation_steel_step_J",
    "dissipation_steel_cum_J", "dissipation_total_step_J",
    "dissipation_total_cum_J", "reaction_fixed_x_N", "reaction_driven_x_N",
    "reaction_fixed_y_N", "reaction_driven_y_N", "volume_concrete_m3",
    "volume_steel_m3",
)


def _raw_number(text, label):
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"malformed raw Blood number for {label}: {text!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"non-finite raw Blood number for {label}: {text!r}")
    return value


def _raw_index(text, label, *, minimum=0, maximum=None):
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError(f"malformed raw Blood index for {label}: {text!r}") from error
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"raw Blood index for {label} out of range: {value}")
    return value


def parse_raw_coupled_stdout(stdout, step_count, element_count,
                             segment_count, node_count):
    """Parse every raw coupled data field before pilot.py rewrites any of it."""
    data = [line for line in stdout.splitlines() if not line.startswith("#")]
    pos = 0
    steps = []
    for step_index in range(step_count):
        concrete = []
        for element in range(element_count):
            if pos >= len(data):
                raise ValueError(
                    f"raw Blood output missing concrete element {element} "
                    f"at step {step_index}"
                )
            fields = data[pos].split()
            pos += 1
            if len(fields) != 18 or fields[0] != "concrete":
                raise ValueError(
                    f"malformed raw concrete line at step {step_index}"
                )
            line_step = _raw_index(fields[1], "concrete step")
            line_element = _raw_index(fields[2], "concrete element")
            if line_step != step_index or line_element != element:
                raise ValueError("raw concrete step/element index mismatch")
            values = [
                _raw_number(fields[3 + k], f"concrete value {k}")
                for k in range(15)
            ]
            concrete.append({
                "element": element,
                "area_m2": values[0],
                "thickness_m": values[1],
                "volume_m3": values[2],
                "exx": values[3],
                "eyy": values[4],
                "gxy": values[5],
                "sxx_Pa": values[6],
                "syy_Pa": values[7],
                "sxy_Pa": values[8],
                "damage": values[9],
                "kappa": values[10],
                "tangent_Pa": values[11],
                "secant_Pa": values[12],
                "energy_density_J_m3": values[13],
                "stored_energy_J": values[14],
            })
        steel = []
        for segment in range(segment_count):
            if pos >= len(data):
                raise ValueError(
                    f"raw Blood output missing steel segment {segment} "
                    f"at step {step_index}"
                )
            fields = data[pos].split()
            pos += 1
            if len(fields) != 17 or fields[0] != "steel":
                raise ValueError(
                    f"malformed raw steel line at step {step_index}"
                )
            line_step = _raw_index(fields[1], "steel step")
            line_segment = _raw_index(fields[2], "steel segment")
            if line_step != step_index or line_segment != segment:
                raise ValueError("raw steel step/segment index mismatch")
            regime = fields[13]
            if regime not in ("elastic", "plastic"):
                raise ValueError("raw steel regime is invalid")
            numeric = [
                _raw_number(fields[3 + k], f"steel value {k}")
                for k in range(10)
            ]
            steel.append({
                "segment": segment,
                "length_m": numeric[0],
                "strain": numeric[1],
                "steel_stress_Pa": numeric[2],
                "steel_yield_Pa": numeric[3],
                "steel_plastic_strain": numeric[4],
                "steel_alpha": numeric[5],
                "steel_tangent_Pa": numeric[6],
                "steel_dissipation_J_m3": numeric[7],
                "steel_dissipation_step_J_m3": numeric[8],
                "steel_energy_J_m3": numeric[9],
                "steel_regime": regime,
                "axial_force_N": _raw_number(fields[14], "steel axial"),
                "segment_energy_J": _raw_number(fields[15], "steel energy"),
                "segment_dissipation_step_J": _raw_number(
                    fields[16], "steel segment dissipation"
                ),
            })
        nodes = []
        for node in range(node_count):
            if pos >= len(data):
                raise ValueError(
                    f"raw Blood output missing node {node} at step {step_index}"
                )
            fields = data[pos].split()
            pos += 1
            if len(fields) != 11 or fields[0] != "node":
                raise ValueError(f"malformed raw node line at step {step_index}")
            line_step = _raw_index(fields[1], "node step")
            line_node = _raw_index(fields[2], "node index")
            if line_step != step_index or line_node != node:
                raise ValueError("raw node step/index mismatch")
            values = [
                _raw_number(fields[3 + k], f"node value {k}")
                for k in range(8)
            ]
            nodes.append({
                "node": node,
                "ux_m": values[0],
                "uy_m": values[1],
                "fx_concrete_N": values[2],
                "fy_concrete_N": values[3],
                "fx_steel_N": values[4],
                "fy_steel_N": values[5],
                "fx_total_N": values[6],
                "fy_total_N": values[7],
            })
        if pos >= len(data):
            raise ValueError(
                f"raw Blood output missing global line at step {step_index}"
            )
        fields = data[pos].split()
        pos += 1
        if len(fields) != 25 or fields[0] != "global":
            raise ValueError(f"malformed raw global line at step {step_index}")
        line_step = _raw_index(fields[1], "global step")
        if line_step != step_index:
            raise ValueError("raw global step mismatch")
        free_dofs = _raw_index(fields[3], "free_dofs")
        iterations = _raw_index(fields[4], "newton_iterations")
        predictor = _raw_index(fields[5], "predictor_used", maximum=1)
        labels = (
            "u_bar", "free_dofs", "newton_iterations", "predictor_used",
            "residual_max", "residual_x", "residual_y", "tangent_condensed",
            "energy_concrete", "energy_steel", "energy_total",
            "dissipation_concrete_step", "dissipation_concrete_cum",
            "dissipation_steel_step", "dissipation_steel_cum",
            "dissipation_total_step", "dissipation_total_cum",
            "reaction_fixed_x", "reaction_driven_x", "reaction_fixed_y",
            "reaction_driven_y", "volume_concrete", "volume_steel",
        )
        raw_global = {
            label: _raw_number(fields[2 + k], f"global {label}")
            for k, label in enumerate(labels)
        }
        steps.append({
            "step": step_index,
            "u_bar_m": raw_global["u_bar"],
            "free_dofs": free_dofs,
            "newton_iterations": iterations,
            "predictor_used": bool(predictor),
            "residual_max_N": raw_global["residual_max"],
            "residual_x_N": raw_global["residual_x"],
            "residual_y_N": raw_global["residual_y"],
            "tangent_condensed_N_per_m": raw_global["tangent_condensed"],
            "energy_concrete_J": raw_global["energy_concrete"],
            "energy_steel_J": raw_global["energy_steel"],
            "energy_total_J": raw_global["energy_total"],
            "dissipation_concrete_step_J":
                raw_global["dissipation_concrete_step"],
            "dissipation_concrete_cum_J":
                raw_global["dissipation_concrete_cum"],
            "dissipation_steel_step_J":
                raw_global["dissipation_steel_step"],
            "dissipation_steel_cum_J":
                raw_global["dissipation_steel_cum"],
            "dissipation_total_step_J":
                raw_global["dissipation_total_step"],
            "dissipation_total_cum_J":
                raw_global["dissipation_total_cum"],
            "reaction_fixed_x_N": raw_global["reaction_fixed_x"],
            "reaction_driven_x_N": raw_global["reaction_driven_x"],
            "reaction_fixed_y_N": raw_global["reaction_fixed_y"],
            "reaction_driven_y_N": raw_global["reaction_driven_y"],
            "volume_concrete_m3": raw_global["volume_concrete"],
            "volume_steel_m3": raw_global["volume_steel"],
            "concrete": concrete,
            "steel": steel,
            "nodes": nodes,
        })
    if pos != len(data):
        raise ValueError("unexpected extra raw Blood data lines")
    return {"steps": steps}


def _validate_payload_shape(payload, domain, level):
    mesh = get_meshes(domain)[level]
    n_nodes = len(mesh.nodes)
    n_tris = len(mesh.triangles)
    n_segs = len(get_segments(domain, level))
    free_expected = EXPECTED_COUNTS[level][3]
    root = _require_mapping(payload, "payload")
    steps_raw = _require_sequence(root.get("steps"), "steps")
    if len(steps_raw) != len(LOADS):
        raise EvaluationError(
            f"expected {len(LOADS)} load steps, got {len(steps_raw)}"
        )
    steps = []
    for expected_step, raw in enumerate(steps_raw):
        step = _require_mapping(raw, f"steps[{expected_step}]")
        _require_keys(step, GLOBAL_KEYS, f"steps[{expected_step}]")
        index = _strict_int(step["step"], "step index")
        if index != expected_step:
            raise EvaluationError(f"step index {index} != {expected_step}")
        _strict_int(step["free_dofs"], "free_dofs")
        iterations = _strict_int(step["newton_iterations"],
                                 "newton_iterations")
        if iterations < 0:
            raise EvaluationError("newton_iterations must be non-negative")
        if not isinstance(step["predictor_used"], bool):
            raise EvaluationError("predictor_used must be a boolean")
        global_values = {
            key: _finite_number(step[key], f"step {index} {key}")
            for key in GLOBAL_KEYS
            if key not in ("step", "free_dofs", "newton_iterations",
                           "predictor_used")
        }
        if step["free_dofs"] != free_expected:
            raise EvaluationError(
                f"step {index}: free_dofs {step['free_dofs']} != {free_expected}"
            )
        concrete_raw = _require_sequence(step.get("concrete"), "concrete")
        if len(concrete_raw) != n_tris:
            raise EvaluationError(
                f"step {index}: expected {n_tris} concrete rows, "
                f"got {len(concrete_raw)}"
            )
        concrete = []
        for expected_e, row_raw in enumerate(concrete_raw):
            row = _require_mapping(row_raw, f"concrete[{expected_e}]")
            _require_keys(row, CONCRETE_KEYS, f"concrete[{expected_e}]")
            element = _strict_int(row["element"], "element index")
            if element != expected_e:
                raise EvaluationError(
                    f"step {index}: concrete element {element} != {expected_e}"
                )
            values = {
                key: _finite_number(row[key], f"concrete[{element}].{key}")
                for key in CONCRETE_KEYS if key != "element"
            }
            concrete.append({"element": element, **values})
        steel_raw = _require_sequence(step.get("steel"), "steel")
        if len(steel_raw) != n_segs:
            raise EvaluationError(
                f"step {index}: expected {n_segs} steel rows, "
                f"got {len(steel_raw)}"
            )
        steel = []
        for expected_s, row_raw in enumerate(steel_raw):
            row = _require_mapping(row_raw, f"steel[{expected_s}]")
            _require_keys(row, STEEL_KEYS, f"steel[{expected_s}]")
            segment = _strict_int(row["segment"], "segment index")
            if segment != expected_s:
                raise EvaluationError(
                    f"step {index}: steel segment {segment} != {expected_s}"
                )
            if not isinstance(row["steel_regime"], str):
                raise EvaluationError("steel_regime must be a string")
            values = {
                key: _finite_number(row[key], f"steel[{segment}].{key}")
                for key in STEEL_KEYS
                if key not in ("segment", "steel_regime")
            }
            steel.append({
                "segment": segment, "steel_regime": row["steel_regime"],
                **values,
            })
        nodes_raw = _require_sequence(step.get("nodes"), "nodes")
        if len(nodes_raw) != n_nodes:
            raise EvaluationError(
                f"step {index}: expected {n_nodes} node rows, "
                f"got {len(nodes_raw)}"
            )
        nodes = []
        for expected_n, row_raw in enumerate(nodes_raw):
            row = _require_mapping(row_raw, f"nodes[{expected_n}]")
            _require_keys(row, NODE_KEYS, f"nodes[{expected_n}]")
            node = _strict_int(row["node"], "node index")
            if node != expected_n:
                raise EvaluationError(
                    f"step {index}: node {node} != {expected_n}"
                )
            values = {
                key: _finite_number(row[key], f"node[{node}].{key}")
                for key in NODE_KEYS if key != "node"
            }
            nodes.append({"node": node, **values})
        steps.append({
            "index": index,
            "global": global_values,
            "concrete": concrete,
            "steel": steel,
            "nodes": nodes,
        })
    return steps




def _recompute_fields(mesh, segments, u):
    """Independent elastic T3 + embedded horizontal bar fields from u."""
    t_net, _total_area = _uniform_thickness(mesh)
    areas = []
    gxs = []
    gys = []
    for conn in mesh.triangles:
        gx, gy, area, _det = _triangle_geometry(mesh.nodes, conn)
        gxs.append(gx)
        gys.append(gy)
        areas.append(area)
    n_nodes = len(mesh.nodes)
    ux = u[0::2]
    uy = u[1::2]
    d11, d12, d33 = _plane_stress_matrix()
    concrete = []
    fc = [[0.0, 0.0] for _ in range(n_nodes)]
    for e, conn in enumerate(mesh.triangles):
        gx, gy = gxs[e], gys[e]
        exx = math.fsum(gx[k] * ux[conn[k]] for k in range(3))
        eyy = math.fsum(gy[k] * uy[conn[k]] for k in range(3))
        gxy = math.fsum(
            gy[k] * ux[conn[k]] + gx[k] * uy[conn[k]] for k in range(3)
        )
        sxx = d11 * exx + d12 * eyy
        syy = d12 * exx + d11 * eyy
        sxy = d33 * gxy
        edens = 0.5 * (sxx * exx + syy * eyy + sxy * gxy)
        volume = areas[e] * t_net
        concrete.append({
            "element": e, "area_m2": areas[e], "exx": exx, "eyy": eyy,
            "gxy": gxy, "sxx_Pa": sxx, "syy_Pa": syy, "sxy_Pa": sxy,
            "energy_density_J_m3": edens,
        })
        for k in range(3):
            n = conn[k]
            fc[n][0] += volume * (gx[k] * sxx + gy[k] * sxy)
            fc[n][1] += volume * (gy[k] * syy + gx[k] * sxy)
    owners = _segment_owner_for(mesh, segments)
    steel = []
    fs = [[0.0, 0.0] for _ in range(n_nodes)]
    for s, seg in enumerate(segments):
        owner = owners[s]
        conn = mesh.triangles[owner]
        gx = gxs[owner]
        exx = concrete[owner]["exx"]
        stress = ES * exx
        axial = AS * stress
        energy_density = 0.5 * stress * exx
        steel.append({
            "segment": s, "length_m": seg.length, "strain": exx,
            "steel_stress_Pa": stress, "steel_yield_Pa": FY,
            "steel_plastic_strain": 0.0, "steel_alpha": 0.0,
            "steel_tangent_Pa": ES,
            "steel_dissipation_J_m3": 0.0,
            "steel_dissipation_step_J_m3": 0.0,
            "steel_energy_J_m3": energy_density,
            "steel_regime": "elastic", "axial_force_N": axial,
            "segment_energy_J": AS * seg.length * energy_density,
            "segment_dissipation_step_J": 0.0,
        })
        for k in range(3):
            n = conn[k]
            fs[n][0] += axial * seg.length * gx[k]
    for e, row in enumerate(concrete):
        row["thickness_m"] = t_net
        row["volume_m3"] = row["area_m2"] * t_net
        row["stored_energy_J"] = row["volume_m3"] * row["energy_density_J_m3"]
    total = [[fc[n][0] + fs[n][0], fc[n][1] + fs[n][1]]
             for n in range(n_nodes)]
    return concrete, steel, fc, fs, total, gxs, gys, areas


def _free_dof_indices(mesh):
    fixed, driven, _left, _right, _bl = boundary_conditions(mesh)
    prescribed = {2 * n + axis for n, axis in fixed}
    prescribed |= {2 * n + axis for n, axis in driven}
    return [i for i in range(2 * len(mesh.nodes)) if i not in prescribed]


def _residual_components(mesh, total_forces, labels=None):
    free = _free_dof_indices(mesh)
    flat = []
    for n, (fx, fy) in enumerate(total_forces):
        flat.extend((fx, fy))
    rx = max((abs(flat[i]) for i in free if i % 2 == 0), default=0.0)
    ry = max((abs(flat[i]) for i in free if i % 2 == 1), default=0.0)
    return max(rx, ry), rx, ry


def _nonaffinity_metric(mesh, strains):
    """Relative energy-norm deviation of element strains from area mean."""
    d11, d12, d33 = _plane_stress_matrix()
    total_area = 0.0
    sums = [0.0, 0.0, 0.0]
    for (conn, strain) in zip(mesh.triangles, strains):
        area = _triangle_geometry(mesh.nodes, conn)[2]
        total_area += area
        for k in range(3):
            sums[k] += area * strain[k]
    mean = [v / total_area for v in sums]
    total_energy = 0.0
    dev_energy = 0.0
    for (conn, strain) in zip(mesh.triangles, strains):
        area = _triangle_geometry(mesh.nodes, conn)[2]
        exx, eyy, gxy = strain
        dev = (exx - mean[0], eyy - mean[1], gxy - mean[2])
        total_energy += area * (
            d11 * exx * exx + 2.0 * d12 * exx * eyy
            + d11 * eyy * eyy + d33 * gxy * gxy
        )
        dev_energy += area * (
            d11 * dev[0] * dev[0] + 2.0 * d12 * dev[0] * dev[1]
            + d11 * dev[1] * dev[1] + d33 * dev[2] * dev[2]
        )
    if not total_energy > 0.0:
        return 0.0, mean
    return math.sqrt(max(dev_energy, 0.0) / total_energy), mean


def _element_strains_from_displacements(mesh, u):
    strains = []
    for conn in mesh.triangles:
        gx, gy, _area, _det = _triangle_geometry(mesh.nodes, conn)
        ux = [u[2 * n] for n in conn]
        uy = [u[2 * n + 1] for n in conn]
        exx = math.fsum(gx[k] * ux[k] for k in range(3))
        eyy = math.fsum(gy[k] * uy[k] for k in range(3))
        gxy = math.fsum(gy[k] * ux[k] + gx[k] * uy[k] for k in range(3))
        strains.append((exx, eyy, gxy))
    return strains


def evaluate_case(domain, level, payload):
    _check_domain(domain)
    recorder = Recorder()
    mesh = get_meshes(domain)[level]
    # Static geometry, partition and formulation checks.
    geo = geometry_report(domain, level)
    part = partition_report(domain, level)
    form = formulation_report(domain, level)
    recorder.merge(geo)
    recorder.merge(part)
    recorder.merge(form)
    try:
        steps = _validate_payload_shape(payload, domain, level)
    except EvaluationError as error:
        recorder.require("schema", "payload", False, str(error))
        return {
            "key": case_key(domain, level),
            "domain": domain,
            "level": level,
            "passed": False,
            "failures": recorder.failures,
            "max_ratios": recorder.max_ratios,
            "stored_energy_J": None,
            "nonaffinity": None,
        }
    segments = get_segments(domain, level)
    fixed, driven, left, right, bottom_left = boundary_conditions(mesh)
    fixed_x = tuple(n for n, axis in fixed if axis == 0)
    fixed_y = tuple(n for n, axis in fixed if axis == 1)
    driven_x = tuple(n for n, axis in driven)
    free = _free_dof_indices(mesh)
    d11, d12, d33 = _plane_stress_matrix()
    t_net, total_area = _uniform_thickness(mesh)
    concrete_volume_exact = total_area * t_net
    steel_volume_exact = AS * L
    y_bottom = mesh.nodes[bottom_left][1]
    previous_work_force = None
    previous_u_bar = None
    cumulative_work = 0.0
    stored_energies = []
    for step in steps:
        index = step["index"]
        glob = step["global"]
        target = LOADS[index]
        recorder.close("equilibrium", "u_bar_m", glob["u_bar_m"], target,
                       DISP_REL, DISP_ABS_M, step=index)
        nodes = step["nodes"]
        concrete = step["concrete"]
        steel = step["steel"]
        u = [0.0] * (2 * len(nodes))
        for n, row in enumerate(nodes):
            u[2 * n] = row["ux_m"]
            u[2 * n + 1] = row["uy_m"]
        recalc_concrete, recalc_steel, fc, fs, total, gxs, gys, areas = (
            _recompute_fields(mesh, segments, u)
        )
        # Concrete fields.
        concrete_energy = 0.0
        concrete_volume = 0.0
        for e, row in enumerate(concrete):
            ref = recalc_concrete[e]
            recorder.close("coherence", "concrete.area", row["area_m2"],
                           areas[e], COHERENCE_REL, 1e-12, step=index)
            recorder.close("formulation", "concrete.thickness",
                           row["thickness_m"], t_net, THICKNESS_REL,
                           1e-15, step=index)
            volume_ref = areas[e] * t_net
            recorder.close("formulation", "concrete.volume",
                           row["volume_m3"], volume_ref, VOLUME_REL,
                           1e-15, step=index)
            for key in ("exx", "eyy", "gxy"):
                recorder.close("coherence", f"concrete.{key}", row[key],
                               ref[key], STRAIN_REL, STRAIN_ABS, step=index)
            for key in ("sxx_Pa", "syy_Pa", "sxy_Pa"):
                recorder.close("force", f"concrete.{key}", row[key],
                               ref[key], STRESS_REL, STRESS_ABS_PA,
                               step=index)
            recorder.close("energy", "concrete.energy_density",
                           row["energy_density_J_m3"],
                           ref["energy_density_J_m3"], ENERGY_REL,
                           ENERGY_DENSITY_ABS_J_M3, step=index)
            stored_ref = ref["energy_density_J_m3"] * volume_ref
            recorder.close("energy", "concrete.stored_energy",
                           row["stored_energy_J"], stored_ref, ENERGY_REL,
                           ENERGY_ABS_J, step=index)
            concrete_energy += stored_ref
            concrete_volume += volume_ref
            recorder.close("plasticity", "concrete.damage", row["damage"],
                           0.0, 0.0, STATE_ABS, step=index)
            recorder.close("plasticity", "concrete.kappa", row["kappa"],
                           0.0, 0.0, STATE_ABS, step=index)
            recorder.close("force", "concrete.tangent", row["tangent_Pa"],
                           EC, 1e-12, 1e-6, step=index)
            recorder.close("force", "concrete.secant", row["secant_Pa"],
                           EC, 1e-12, 1e-6, step=index)
        # Steel fields and absence of plasticity.
        steel_energy = 0.0
        steel_volume = 0.0
        max_abs_steel_strain = 0.0
        for s, row in enumerate(steel):
            ref = recalc_steel[s]
            recorder.close("coherence", "steel.length", row["length_m"],
                           segments[s].length, PARTITION_LENGTH_REL,
                           PARTITION_LENGTH_REL * L, step=index)
            recorder.close("coherence", "steel.strain", row["strain"],
                           ref["strain"], STRAIN_REL, STRAIN_ABS, step=index)
            recorder.close("force", "steel.stress", row["steel_stress_Pa"],
                           ref["steel_stress_Pa"], STRESS_REL,
                           STRESS_ABS_PA, step=index)
            recorder.close("force", "steel.yield", row["steel_yield_Pa"],
                           FY, 1e-12, 1e-6, step=index)
            recorder.close("force", "steel.axial", row["axial_force_N"],
                           ref["axial_force_N"], FORCE_REL, FORCE_ABS_N,
                           step=index)
            recorder.close("force", "steel.tangent", row["steel_tangent_Pa"],
                           ES, 1e-12, 1e-6, step=index)
            recorder.close("energy", "steel.energy_density",
                           row["steel_energy_J_m3"],
                           ref["steel_energy_J_m3"], ENERGY_REL,
                           ENERGY_DENSITY_ABS_J_M3, step=index)
            recorder.close("energy", "steel.segment_energy",
                           row["segment_energy_J"],
                           ref["segment_energy_J"], ENERGY_REL,
                           ENERGY_ABS_J, step=index)
            recorder.close("plasticity", "steel.dissipation_density",
                           row["steel_dissipation_J_m3"], 0.0, 0.0,
                           ENERGY_DENSITY_ABS_J_M3, step=index)
            recorder.close("plasticity", "steel.dissipation_step_density",
                           row["steel_dissipation_step_J_m3"], 0.0, 0.0,
                           ENERGY_DENSITY_ABS_J_M3, step=index)
            recorder.close("plasticity", "steel.segment_dissipation_step",
                           row["segment_dissipation_step_J"], 0.0, 0.0,
                           ENERGY_ABS_J, step=index)
            recorder.require(
                "plasticity", f"steel[{s}].regime",
                row["steel_regime"] == "elastic",
                f"steel segment {s} regime is {row['steel_regime']!r}",
                step=index,
            )
            for key in ("steel_plastic_strain", "steel_alpha"):
                recorder.close("plasticity", f"steel.{key}", row[key],
                               0.0, 0.0, STATE_ABS, step=index)
            max_abs_steel_strain = max(
                max_abs_steel_strain, abs(ref["strain"])
            )
            steel_energy += ref["segment_energy_J"]
            steel_volume += AS * segments[s].length
        recorder.require(
            "plasticity", "steel.strain_below_yield",
            max_abs_steel_strain < FY / ES,
            f"max |steel strain| {max_abs_steel_strain:.3e} >= fy/Es "
            f"{FY / ES:.3e}",
            step=index, ratio=max_abs_steel_strain / (FY / ES),
        )
        # Nodal forces, equilibrium, reactions and reactions consistency.
        for n, row in enumerate(nodes):
            recorder.close("force", "node.fx_concrete",
                           row["fx_concrete_N"], fc[n][0],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close("force", "node.fy_concrete",
                           row["fy_concrete_N"], fc[n][1],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close("force", "node.fx_steel",
                           row["fx_steel_N"], fs[n][0],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close("force", "node.fy_steel",
                           row["fy_steel_N"], fs[n][1],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close("force", "node.fx_total",
                           row["fx_total_N"], total[n][0],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close("force", "node.fy_total",
                           row["fy_total_N"], total[n][1],
                           FORCE_REL, FORCE_ABS_N, step=index)
            recorder.close(
                "coherence", "node.total_sum_x", row["fx_total_N"],
                row["fx_concrete_N"] + row["fx_steel_N"],
                COHERENCE_REL, COHERENCE_ABS, step=index,
            )
            recorder.close(
                "coherence", "node.total_sum_y", row["fy_total_N"],
                row["fy_concrete_N"] + row["fy_steel_N"],
                COHERENCE_REL, COHERENCE_ABS, step=index,
            )
        residual, residual_x, residual_y = _residual_components(
            mesh, total
        )
        raw_total = [
            (row["fx_total_N"], row["fy_total_N"]) for row in nodes
        ]
        raw_residual, raw_residual_x, raw_residual_y = _residual_components(
            mesh, raw_total
        )
        reaction_driven_ref = math.fsum(
            total[n][0] for n in driven_x
        )
        reaction_fixed_ref = math.fsum(total[n][0] for n in fixed_x)
        reaction_fixed_y_ref = math.fsum(total[n][1] for n in fixed_y)
        reaction_driven_y_ref = 0.0
        raw_reaction_driven_ref = math.fsum(
            raw_total[n][0] for n in driven_x
        )
        raw_reaction_fixed_ref = math.fsum(
            raw_total[n][0] for n in fixed_x
        )
        raw_reaction_fixed_y_ref = math.fsum(
            raw_total[n][1] for n in fixed_y
        )
        reaction_scale = max(abs(reaction_driven_ref),
                             abs(reaction_fixed_ref),
                             abs(raw_reaction_driven_ref), 1.0)
        residual_limit = max(RESIDUAL_ABS_N,
                             RESIDUAL_REL_TO_REACTION * reaction_scale)
        recorder.require(
            "equilibrium", "free_residual_bound", residual <= residual_limit,
            f"recomputed free residual {residual:.3e} > {residual_limit:.3e}",
            step=index, ratio=residual / residual_limit if residual_limit else math.inf,
            actual=residual, expected=0.0, tol=residual_limit,
        )
        recorder.require(
            "equilibrium", "raw_free_residual_bound",
            raw_residual <= residual_limit,
            f"raw free residual {raw_residual:.3e} > {residual_limit:.3e}",
            step=index,
            ratio=raw_residual / residual_limit if residual_limit else math.inf,
            actual=raw_residual, expected=0.0, tol=residual_limit,
        )
        recorder.close("equilibrium", "reported_residual_max",
                       glob["residual_max_N"], residual, COHERENCE_REL,
                       COHERENCE_ABS, step=index)
        recorder.close("equilibrium", "reported_residual_max_raw",
                       glob["residual_max_N"], raw_residual, COHERENCE_REL,
                       COHERENCE_ABS, step=index)
        recorder.close("equilibrium", "reported_residual_x",
                       glob["residual_x_N"], residual_x, COHERENCE_REL,
                       COHERENCE_ABS, step=index)
        recorder.close("equilibrium", "reported_residual_y",
                       glob["residual_y_N"], residual_y, COHERENCE_REL,
                       COHERENCE_ABS, step=index)
        for label, got, want, raw_want in (
            ("reaction_fixed_x", glob["reaction_fixed_x_N"],
             reaction_fixed_ref, raw_reaction_fixed_ref),
            ("reaction_driven_x", glob["reaction_driven_x_N"],
             reaction_driven_ref, raw_reaction_driven_ref),
            ("reaction_fixed_y", glob["reaction_fixed_y_N"],
             reaction_fixed_y_ref, raw_reaction_fixed_y_ref),
            ("reaction_driven_y", glob["reaction_driven_y_N"],
             reaction_driven_y_ref, 0.0),
        ):
            recorder.close("equilibrium", label, got, want, FORCE_REL,
                           FORCE_ABS_N, step=index)
            recorder.close("equilibrium", f"{label}_raw", got, raw_want,
                           FORCE_REL, FORCE_ABS_N, step=index)
        force_balance_tol = max(FORCE_ABS_N,
                                GLOBAL_BALANCE_REL * reaction_scale)
        sum_x = math.fsum(total[n][0] for n in range(len(nodes)))
        sum_y = math.fsum(total[n][1] for n in range(len(nodes)))
        raw_sum_x = math.fsum(raw_total[n][0] for n in range(len(nodes)))
        raw_sum_y = math.fsum(raw_total[n][1] for n in range(len(nodes)))
        moment = math.fsum(
            mesh.nodes[n][0] * total[n][1]
            - mesh.nodes[n][1] * total[n][0]
            for n in range(len(nodes))
        )
        raw_moment = math.fsum(
            mesh.nodes[n][0] * raw_total[n][1]
            - mesh.nodes[n][1] * raw_total[n][0]
            for n in range(len(nodes))
        )
        for label, value in (
            ("global_force_balance_x", sum_x),
            ("raw_global_force_balance_x", raw_sum_x),
            ("global_force_balance_y", sum_y),
            ("raw_global_force_balance_y", raw_sum_y),
        ):
            recorder.require(
                "equilibrium", label,
                abs(value) <= force_balance_tol,
                f"sum {value:.3e} exceeds {force_balance_tol:.3e}",
                step=index,
                ratio=abs(value) / force_balance_tol,
            )
        moment_tol = max(FORCE_ABS_N * L,
                         MOMENT_REL * reaction_scale * L)
        for label, value in (
            ("global_moment_balance", moment),
            ("raw_global_moment_balance", raw_moment),
        ):
            recorder.require(
                "equilibrium", label,
                abs(value) <= moment_tol,
                f"moment {value:.3e} exceeds {moment_tol:.3e}",
                step=index, ratio=abs(value) / moment_tol,
            )
        recorder.close(
            "equilibrium", "reaction_y_free_of_vertical_load",
            glob["reaction_fixed_y_N"], 0.0, 0.0, force_balance_tol,
            step=index,
        )
        # Energies and work.
        total_energy_ref = concrete_energy + steel_energy
        recorder.close("energy", "concrete_energy_sum",
                       glob["energy_concrete_J"], concrete_energy,
                       ENERGY_REL, ENERGY_ABS_J, step=index)
        recorder.close("energy", "steel_energy_sum",
                       glob["energy_steel_J"], steel_energy,
                       ENERGY_REL, ENERGY_ABS_J, step=index)
        recorder.close("energy", "total_energy_sum",
                       glob["energy_total_J"], total_energy_ref,
                       ENERGY_REL, ENERGY_ABS_J, step=index)
        recorder.close("energy", "concrete_volume", glob["volume_concrete_m3"],
                       concrete_volume_exact, VOLUME_REL, 1e-15, step=index)
        recorder.close("energy", "steel_volume", glob["volume_steel_m3"],
                       steel_volume_exact, VOLUME_REL, 1e-15, step=index)
        for key in (
            "dissipation_concrete_step_J", "dissipation_concrete_cum_J",
            "dissipation_steel_step_J", "dissipation_steel_cum_J",
            "dissipation_total_step_J", "dissipation_total_cum_J",
        ):
            recorder.close("plasticity", key, glob[key], 0.0, 0.0,
                           ENERGY_ABS_J, step=index)
        driven_force = raw_reaction_driven_ref
        if previous_u_bar is None:
            step_work = 0.5 * (0.0 + driven_force) * (
                glob["u_bar_m"] - 0.0
            )
        else:
            step_work = 0.5 * (previous_work_force + driven_force) * (
                glob["u_bar_m"] - previous_u_bar
            )
        cumulative_work += step_work
        recorder.close("work", "work_equals_stored_energy",
                       cumulative_work, total_energy_ref, WORK_REL,
                       WORK_ABS_J, step=index)
        recorder.close("work", "work_equals_stored_energy_raw",
                       cumulative_work, glob["energy_total_J"], WORK_REL,
                       WORK_ABS_J, step=index)
        previous_work_force = driven_force
        previous_u_bar = glob["u_bar_m"]
        stored_energies.append(glob["energy_total_J"])
        # Rectangular affine patch control or trapezoid non-affinity.
        if domain == "rectangle":
            eps = target / L
            for n, row in enumerate(nodes):
                x, y = mesh.nodes[n]
                want_ux = eps * x
                want_uy = -NU * eps * (y - y_bottom)
                recorder.close("affine", "ux", row["ux_m"], want_ux,
                               AFFINE_DISP_REL, AFFINE_DISP_ABS_M, step=index)
                recorder.close("affine", "uy", row["uy_m"], want_uy,
                               AFFINE_DISP_REL, AFFINE_DISP_ABS_M, step=index)
            for e, row in enumerate(concrete):
                recorder.close("affine", "concrete.exx", row["exx"], eps,
                               AFFINE_DISP_REL, STRAIN_ABS, step=index)
                recorder.close("affine", "concrete.eyy", row["eyy"],
                               -NU * eps, AFFINE_DISP_REL, STRAIN_ABS,
                               step=index)
                recorder.close("affine", "concrete.gxy", row["gxy"], 0.0,
                               AFFINE_DISP_REL, STRAIN_ABS, step=index)
                recorder.close("affine", "concrete.sxx", row["sxx_Pa"],
                               EC * eps, STRESS_REL, STRESS_ABS_PA,
                               step=index)
                recorder.close("affine", "concrete.syy", row["syy_Pa"], 0.0,
                               STRESS_REL, STRESS_ABS_PA, step=index)
                recorder.close("affine", "concrete.sxy", row["sxy_Pa"], 0.0,
                               STRESS_REL, STRESS_ABS_PA, step=index)
            for s, row in enumerate(steel):
                recorder.close("affine", "steel.strain", row["strain"], eps,
                               STRAIN_REL, STRAIN_ABS, step=index)
                recorder.close("affine", "steel.stress",
                               row["steel_stress_Pa"], ES * eps,
                               STRESS_REL, STRESS_ABS_PA, step=index)
            reaction_exact = (
                EC * eps * concrete_volume_exact / L + ES * eps * AS
            )
            recorder.close("affine", "reaction_driven_x",
                           glob["reaction_driven_x_N"], reaction_exact,
                           AFFINE_REACTION_REL, AFFINE_REACTION_ABS_N,
                           step=index)
            recorder.close("affine", "reaction_fixed_x",
                           glob["reaction_fixed_x_N"], -reaction_exact,
                           AFFINE_REACTION_REL, AFFINE_REACTION_ABS_N,
                           step=index)
            energy_exact = 0.5 * (
                EC * concrete_volume_exact + ES * steel_volume_exact
            ) * eps * eps
            recorder.close("affine", "stored_energy", total_energy_ref,
                           energy_exact, AFFINE_ENERGY_REL,
                           AFFINE_ENERGY_ABS_J, step=index)
            recorder.close("affine", "stored_energy_raw",
                           glob["energy_total_J"], energy_exact,
                           AFFINE_ENERGY_REL, AFFINE_ENERGY_ABS_J, step=index)
        strains = _element_strains_from_displacements(mesh, u)
        metric, mean_strain = _nonaffinity_metric(mesh, strains)
        if target != 0.0:
            if domain == "rectangle":
                recorder.require(
                    "affine", "nonaffinity_metric",
                    metric <= AFFINE_NONAFFINITY_MAX,
                    f"rectangular control non-affinity {metric:.3e} > "
                    f"{AFFINE_NONAFFINITY_MAX:.3e}",
                    step=index, ratio=metric / AFFINE_NONAFFINITY_MAX,
                )
            else:
                recorder.require(
                    "nonaffinity", "metric_above_floor",
                    metric >= NONAFFINITY_MIN,
                    f"trapezoid strain field is affine to {metric:.3e} < "
                    f"{NONAFFINITY_MIN:.3e}",
                    step=index,
                    ratio=(NONAFFINITY_MIN / metric
                           if metric > 0 else math.inf),
                )
    final_u = []
    for row in steps[-1]["nodes"]:
        final_u.extend((row["ux_m"], row["uy_m"]))
    report = {
        "key": case_key(domain, level),
        "domain": domain,
        "level": level,
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "max_ratios": recorder.max_ratios,
        "stored_energy_J": stored_energies[-1],
        "stored_energy_by_step_J": stored_energies,
        "final_displacements": final_u,
        "nonaffinity": metric,
        "geometry": geo["details"],
        "partition": part["details"],
        "formulation": form["details"],
    }
    return report


def case_key(domain, level):
    return f"{domain}|L{level}"


def _bar_breakpoints(segments):
    points = [0.0, L]
    for seg in segments:
        points.extend((seg.px, seg.qx))
    points.sort()
    merged = []
    tol = 1e-12 * L
    for value in points:
        if not merged or value - merged[-1] > tol:
            merged.append(value)
    if abs(merged[0]) > tol or abs(merged[-1] - L) > tol:
        raise ValueError("bar breakpoints do not span [0, L]")
    merged[0] = 0.0
    merged[-1] = L
    return merged


def _segment_owner_for(mesh, segments):
    index = {tuple(sorted(tri)): i for i, tri in enumerate(mesh.triangles)}
    return tuple(index[tuple(sorted(seg.nodes))] for seg in segments)


def _energy_identity_pair(domain, coarse_level, fine_level, reports):
    mesh_c = get_meshes(domain)[coarse_level]
    mesh_f = get_meshes(domain)[fine_level]
    report_c = reports[(domain, coarse_level)]
    report_f = reports[(domain, fine_level)]
    u_c = report_c["final_displacements"]
    u_f = report_f["final_displacements"]
    strains_c = _element_strains_from_displacements(mesh_c, u_c)
    strains_f = _element_strains_from_displacements(mesh_f, u_f)
    t_net, _ = _uniform_thickness(mesh_f)
    d11, d12, d33 = _plane_stress_matrix()
    factor = 4 ** (fine_level - coarse_level)
    if len(mesh_f.triangles) != factor * len(mesh_c.triangles):
        raise ValueError("meshes are not nested by factor four")
    concrete_integral = 0.0
    for tf, conn in enumerate(mesh_f.triangles):
        tc = tf // factor
        ec = strains_c[tc]
        ef = strains_f[tf]
        de = (ef[0] - ec[0], ef[1] - ec[1], ef[2] - ec[2])
        energy_density = (
            d11 * de[0] * de[0] + 2.0 * d12 * de[0] * de[1]
            + d11 * de[1] * de[1] + d33 * de[2] * de[2]
        )
        area = _triangle_geometry(mesh_f.nodes, conn)[2]
        concrete_integral += energy_density * area * t_net
    segs_c = get_segments(domain, coarse_level)
    segs_f = get_segments(domain, fine_level)
    owners_c = _segment_owner_for(mesh_c, segs_c)
    owners_f = _segment_owner_for(mesh_f, segs_f)
    breaks_c = _bar_breakpoints(segs_c)
    breaks_f = _bar_breakpoints(segs_f)
    all_breaks = []
    for value in sorted(breaks_c + breaks_f):
        if not all_breaks or value - all_breaks[-1] > 1e-12 * L:
            all_breaks.append(value)
    all_breaks[0] = 0.0
    all_breaks[-1] = L

    def owner_at(segs, owners, x):
        for s, seg in enumerate(segs):
            if seg.px - 1e-12 <= x <= seg.qx + 1e-12:
                return owners[s]
        raise ValueError(f"bar x={x} not covered")

    steel_integral = 0.0
    for a, b in zip(all_breaks, all_breaks[1:]):
        if b - a <= 1e-14 * L:
            continue
        xm = 0.5 * (a + b)
        oc = owner_at(segs_c, owners_c, xm)
        of = owner_at(segs_f, owners_f, xm)
        de = strains_f[of][0] - strains_c[oc][0]
        steel_integral += ES * AS * de * de * (b - a)
    total_integral = concrete_integral + steel_integral
    q_value = 2.0 * (
        report_c["stored_energy_J"] - report_f["stored_energy_J"]
    )
    return {
        "coarse_level": coarse_level,
        "fine_level": fine_level,
        "Q_J": q_value,
        "I_concrete_J": concrete_integral,
        "I_steel_J": steel_integral,
        "I_total_J": total_integral,
        "difference_J": q_value - total_integral,
    }


def evaluate_study(case_reports):
    recorder = Recorder()
    reports = {}
    for report in case_reports:
        if isinstance(report, dict) and "domain" in report and "level" in report:
            reports[(report["domain"], report["level"])] = report
    details = {"domains": {}, "pairs": {}}
    for domain in DOMAINS:
        domain_details = {}
        for level in LEVELS:
            report = reports.get((domain, level))
            if report is None:
                recorder.require(
                    "study", f"{domain}|L{level}_present", False,
                    f"missing case report for {domain} level {level}",
                )
                continue
            if not report.get("passed"):
                recorder.require(
                    "study", f"{domain}|L{level}_case_passed", False,
                    f"case {domain}|L{level} did not pass",
                )
            if report.get("stored_energy_J") is None:
                recorder.require(
                    "study", f"{domain}|L{level}_energy", False,
                    f"case {domain}|L{level} lacks stored energy",
                )
        if not all((domain, level) in reports for level in LEVELS):
            continue
        if any(reports[(domain, level)].get("stored_energy_J") is None
               for level in LEVELS):
            continue
        energies = [reports[(domain, level)]["stored_energy_J"]
                    for level in LEVELS]
        domain_details["stored_energy_J"] = energies
        if domain == "trapezoid":
            for coarse, fine in ((0, 1), (1, 2)):
                tol = max(
                    ENERGY_MONOTONE_TOL_ABS_J,
                    ENERGY_MONOTONE_TOL_REL * abs(energies[coarse]),
                )
                recorder.require(
                    "study", f"trapezoid.L{fine}_le_L{coarse}",
                    energies[fine] <= energies[coarse] + tol,
                    f"stored energy increased from L{coarse} "
                    f"({energies[coarse]:.12g}) to L{fine} "
                    f"({energies[fine]:.12g}) beyond {tol:.3e}",
                )
            total_decrease = energies[0] - energies[2]
            recorder.require(
                "study", "trapezoid.energy_decrease_positive",
                total_decrease >= ENERGY_DECREASE_MIN_J,
                f"total energy decrease {total_decrease:.3e} < "
                f"{ENERGY_DECREASE_MIN_J:.3e}",
            )
            domain_details["total_energy_decrease_J"] = total_decrease
        else:
            for level in (1, 2):
                recorder.close(
                    "study", f"rectangle.L{level}_energy_equals_L0",
                    energies[level], energies[0], AFFINE_ENERGY_REL,
                    AFFINE_ENERGY_ABS_J,
                )
        for coarse, fine in ((0, 1), (1, 2), (0, 2)):
            if not (
                reports[(domain, coarse)].get("final_displacements")
                and reports[(domain, fine)].get("final_displacements")
            ):
                recorder.require(
                    "study", f"{domain}.identity.L{coarse}_L{fine}", False,
                    "missing final displacements for energy identity",
                )
                continue
            pair = _energy_identity_pair(domain, coarse, fine, reports)
            details["pairs"][f"{domain}|L{coarse}-L{fine}"] = pair
            tol = max(
                ENERGY_IDENTITY_ABS_J,
                ENERGY_IDENTITY_REL * max(
                    abs(pair["Q_J"]), abs(pair["I_total_J"])
                ),
            )
            error = abs(pair["difference_J"])
            recorder.require(
                "study", f"{domain}.identity.L{coarse}-L{fine}",
                error <= tol,
                f"2(E_c-E_f)={pair['Q_J']:.12g} differs from independent "
                f"integral {pair['I_total_J']:.12g} by {error:.3e} > "
                f"{tol:.3e}",
                ratio=error / tol if tol > 0 else math.inf,
                actual=pair["Q_J"], expected=pair["I_total_J"], tol=tol,
            )
            if domain == "trapezoid":
                recorder.require(
                    "study", f"trapezoid.identity.L{coarse}-L{fine}_positive",
                    pair["I_total_J"] >= -tol and pair["Q_J"] >= -tol,
                    "energy difference integral is negative beyond tolerance",
                )
        details["domains"][domain] = domain_details
    return {
        "passed": not recorder.failures,
        "failures": recorder.failures,
        "max_ratios": recorder.max_ratios,
        "details": details,
    }


_ACTIVE_SIGNAL_STATE = None
_STRANDED_LOCKS = []
_ACTIVE_LOCK_FD = None


class SignalState:
    """Campaign-wide SIGINT/SIGTERM/SIGHUP recorder; handlers never raise."""

    def __init__(self):
        self.signals = []
        self.first_signum = None
        self.second_signals = []
        self._old_handlers = {}
        self._previous = None

    def handle(self, signum, frame=None):
        self.signals.append(signum)
        if self.first_signum is None:
            self.first_signum = signum
        else:
            self.second_signals.append(signum)

    def __enter__(self):
        global _ACTIVE_SIGNAL_STATE
        self._previous = _ACTIVE_SIGNAL_STATE
        _ACTIVE_SIGNAL_STATE = self
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                self._old_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self.handle)
            except (ValueError, OSError):
                self._old_handlers.pop(signum, None)
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE_SIGNAL_STATE
        for signum, old_handler in self._old_handlers.items():
            try:
                signal.signal(signum, old_handler)
            except (ValueError, OSError):
                pass
        self._old_handlers = {}
        _ACTIVE_SIGNAL_STATE = self._previous
        return False


@contextlib.contextmanager
def _signal_scope():
    if _ACTIVE_SIGNAL_STATE is not None:
        yield _ACTIVE_SIGNAL_STATE
        return
    state = SignalState()
    with state:
        yield state


def _text_output(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _signal_numbers():
    return tuple(
        value for value in (
            getattr(signal, "SIGINT", None),
            getattr(signal, "SIGTERM", None),
            getattr(signal, "SIGHUP", None),
        ) if value is not None
    )


def _blocked_launch_signals():
    numbers = _signal_numbers()
    if not numbers:
        return ()
    try:
        current_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    except (AttributeError, OSError):
        return ()
    return tuple(signum for signum in numbers if signum in current_mask)


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _killpg_if_present(pgid, signum):
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        pass


def _reap_leader(proc):
    try:
        proc.wait(timeout=CHILD_REAP_TIMEOUT_S)
        return
    except subprocess.TimeoutExpired:
        pass
    _killpg_if_present(proc.pid, signal.SIGKILL)
    try:
        proc.kill()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=CHILD_REAP_TIMEOUT_S)
    except subprocess.TimeoutExpired as error:
        raise ProcessGroupSurvivalError(
            f"child leader {proc.pid} not reapable after SIGKILL"
        ) from error


def _kill_remaining_group(proc):
    pgid = proc.pid
    # Signal only while the group is observed alive; after reaping the leader
    # a vanished group must not receive another killpg (PID/PGID reuse).
    if _group_alive(pgid):
        _killpg_if_present(pgid, signal.SIGKILL)
    _reap_leader(proc)
    deadline = time.monotonic() + CHILD_REAP_TIMEOUT_S
    while _group_alive(pgid) and time.monotonic() < deadline:
        _killpg_if_present(pgid, signal.SIGKILL)
        time.sleep(POLL_INTERVAL_S)
    if _group_alive(pgid):
        raise ProcessGroupSurvivalError(
            f"child process group {pgid} survived SIGKILL cleanup"
        )


def _pump_events(selector, out_chunks, err_chunks, wait_timeout):
    if not selector.get_map():
        if wait_timeout > 0.0:
            time.sleep(min(wait_timeout, POLL_INTERVAL_S))
        return
    try:
        events = selector.select(timeout=max(0.0, wait_timeout))
    except OSError:
        return
    for key, _mask in events:
        stream = key.fileobj
        try:
            data = os.read(stream.fileno(), 65536)
        except (BlockingIOError, InterruptedError):
            continue
        except (OSError, ValueError):
            data = b""
        if not data:
            try:
                selector.unregister(stream)
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        else:
            if key.data == "stdout":
                out_chunks.append(data)
            else:
                err_chunks.append(data)


def _finalize_pipes(selector, out_chunks, err_chunks, timeout=DRAIN_TIMEOUT_S):
    deadline = time.monotonic() + timeout
    while selector.get_map() and time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        _pump_events(
            selector, out_chunks, err_chunks,
            min(POLL_INTERVAL_S, max(0.0, remaining)),
        )
    for key in list(selector.get_map().values()):
        stream = key.fileobj
        try:
            selector.unregister(stream)
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass


def _evidence_from_chunks(proc, out_chunks, err_chunks, *, timed_out=False,
                          signum=None, additional_signals=()):
    out_bytes = b"".join(out_chunks)
    err_bytes = b"".join(err_chunks)
    return {
        "returncode": None if proc is None else proc.returncode,
        "stdout": out_bytes.decode("utf-8", "replace"),
        "stderr": err_bytes.decode("utf-8", "replace"),
        "stdout_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "stderr_sha256": hashlib.sha256(err_bytes).hexdigest(),
        "timed_out": bool(timed_out),
        "signum": signum,
        "additional_signals": list(additional_signals),
    }


def _run_error_kwargs(evidence):
    return {
        "returncode": evidence["returncode"],
        "stdout": evidence["stdout"],
        "stderr": evidence["stderr"],
        "timed_out": evidence["timed_out"],
        "signum": evidence["signum"],
        "additional_signals": evidence["additional_signals"],
        "stdout_sha256": evidence["stdout_sha256"],
        "stderr_sha256": evidence["stderr_sha256"],
    }


def _terminate_and_drain(proc, selector, out_chunks, err_chunks, *,
                         polite_first, evidence_fn):
    pgid = proc.pid
    try:
        if polite_first:
            _killpg_if_present(pgid, signal.SIGTERM)
            grace_deadline = time.monotonic() + SIGNAL_GRACE_S
            while time.monotonic() < grace_deadline:
                remaining = grace_deadline - time.monotonic()
                _pump_events(
                    selector, out_chunks, err_chunks,
                    min(POLL_INTERVAL_S, max(0.0, remaining)),
                )
                if proc.poll() is not None and not selector.get_map():
                    break
        if _group_alive(pgid):
            _killpg_if_present(pgid, signal.SIGKILL)
        _reap_leader(proc)
        _finalize_pipes(selector, out_chunks, err_chunks)
        _kill_remaining_group(proc)
    except ProcessGroupSurvivalError as error:
        _finalize_pipes(selector, out_chunks, err_chunks)
        raise ProcessGroupSurvivalError(
            str(error), **evidence_fn()
        ) from error


def _run_process_group(command, timeout, signal_state, *, pass_fds=()):
    proc = None
    selector = selectors.DefaultSelector()
    out_chunks = []
    err_chunks = []
    cleanup_done = False

    def evidence(timed_out=False, signum=None, additional_signals=()):
        return _evidence_from_chunks(
            proc, out_chunks, err_chunks, timed_out=timed_out,
            signum=signum, additional_signals=additional_signals,
        )

    try:
        if signal_state.first_signum is not None:
            ev = evidence(
                signum=signal_state.first_signum,
                additional_signals=signal_state.second_signals,
            )
            raise RunError(
                f"signal {signal_state.first_signum} received before launch",
                **_run_error_kwargs(ev),
            )
        blocked = _blocked_launch_signals()
        if blocked:
            raise RunError(
                "inherited signal mask blocks launch signals "
                f"{list(blocked)}; refusing to launch",
                **_run_error_kwargs(evidence()),
            )
        # Handlers installed by SignalState only record signals, so no signal
        # masking is needed around Popen; the child inherits an unblocked
        # SIGTERM/SIGINT/SIGHUP mask and can receive TERM before escalation.
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            pass_fds=tuple(pass_fds),
        )
        try:
            os.set_blocking(proc.stdout.fileno(), False)
            os.set_blocking(proc.stderr.fileno(), False)
        except (AttributeError, OSError):
            pass
        selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
        start = time.monotonic()
        outcome = None
        while True:
            if signal_state.first_signum is not None:
                outcome = "signal"
                break
            now = time.monotonic()
            if timeout is not None and now - start >= timeout:
                outcome = "timeout"
                break
            wait = POLL_INTERVAL_S
            if timeout is not None:
                wait = min(wait, max(0.0, timeout - (now - start)))
            _pump_events(selector, out_chunks, err_chunks, wait)
            if signal_state.first_signum is not None:
                outcome = "signal"
                break
            if proc.poll() is not None:
                break
        if outcome is not None:
            timed_out = outcome == "timeout"
            try:
                _terminate_and_drain(
                    proc, selector, out_chunks, err_chunks,
                    polite_first=True,
                    evidence_fn=lambda: evidence(
                        timed_out=timed_out,
                        signum=signal_state.first_signum,
                        additional_signals=signal_state.second_signals,
                    ),
                )
            except ProcessGroupSurvivalError:
                raise
            cleanup_done = True
            ev = evidence(
                timed_out=timed_out,
                signum=signal_state.first_signum,
                additional_signals=signal_state.second_signals,
            )
            if timed_out:
                message = f"reinforced executable exceeded timeout {timeout} s"
            else:
                message = (
                    "reinforced executable interrupted by signal "
                    f"{signal_state.first_signum}"
                )
            if ev["signum"] is not None and timed_out:
                message += f" (signal {ev['signum']})"
            raise RunError(message, **_run_error_kwargs(ev))
        try:
            _kill_remaining_group(proc)
        except ProcessGroupSurvivalError as error:
            _finalize_pipes(selector, out_chunks, err_chunks)
            ev = evidence()
            raise ProcessGroupSurvivalError(
                str(error), **{**_run_error_kwargs(ev)}
            ) from error
        _finalize_pipes(selector, out_chunks, err_chunks)
        cleanup_done = True
        if signal_state.first_signum is not None:
            ev = evidence(
                signum=signal_state.first_signum,
                additional_signals=signal_state.second_signals,
            )
            raise RunError(
                f"reinforced executable finished after signal "
                f"{signal_state.first_signum}",
                **_run_error_kwargs(ev),
            )
        ev = evidence()
        return (
            ev["returncode"], ev["stdout"], ev["stderr"],
            ev["stdout_sha256"], ev["stderr_sha256"],
        )
    except BaseException as error:
        if (
            proc is not None
            and not cleanup_done
            and not isinstance(error, ProcessGroupSurvivalError)
        ):
            try:
                _terminate_and_drain(
                    proc, selector, out_chunks, err_chunks,
                    polite_first=True,
                    evidence_fn=lambda: evidence(
                        signum=signal_state.first_signum,
                        additional_signals=signal_state.second_signals,
                    ),
                )
            except ProcessGroupSurvivalError as survival:
                raise survival from error
        raise
    finally:
        try:
            selector.close()
        except Exception:
            pass
        if proc is not None:
            for stream in (proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_binary(binary, expected_sha256, expected_size):
    binary = Path(binary)
    if not binary.is_file():
        raise RunError(f"reinforced binary not found: {binary}")
    data = binary.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise RunError(
            f"binary SHA-256 changed under lock: {actual_sha} != "
            f"{expected_sha256}"
        )
    if expected_size is not None and len(data) != expected_size:
        raise RunError(
            f"binary size changed under lock: {len(data)} != {expected_size}"
        )


def run_solver_raw(model, loads, binary, timeout, *, preflight_check=None,
                   expected_binary_sha256=None, expected_binary_size=None,
                   lock_fd=None):
    load_tuple = tuple(float(x) for x in loads)
    segments = pilot.partition_bar(
        model.nodes, model.triangles, model.rebar
    )
    # Preparation (model text and input file) happens before the blocking
    # preflight, which is called immediately before Popen.
    text = pilot.format_coupled_model(model, load_tuple)
    input_bytes = text.encode("utf-8")
    input_sha = hashlib.sha256(input_bytes).hexdigest()
    input_size = len(input_bytes)
    binary = Path(binary)
    _verify_binary(binary, expected_binary_sha256, expected_binary_size)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout must be positive and finite")

    def attach_input_evidence(error):
        for name, value in (
            ("input_sha256", input_sha),
            ("input_size_bytes", input_size),
        ):
            try:
                setattr(error, name, value)
            except Exception:
                pass

    with _signal_scope() as signal_state:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt", delete=True
        ) as handle:
            handle.write(text)
            handle.flush()
            blocked = _blocked_launch_signals()
            if blocked:
                raise RunError(
                    "inherited signal mask blocks launch signals "
                    f"{list(blocked)}; refusing to launch",
                    stdout="", stderr="",
                    stdout_sha256=hashlib.sha256(b"").hexdigest(),
                    stderr_sha256=hashlib.sha256(b"").hexdigest(),
                    input_sha256=input_sha,
                    input_size_bytes=input_size,
                )
            if preflight_check is not None:
                try:
                    preflight_check()
                except BaseException as error:
                    attach_input_evidence(error)
                    raise
            if signal_state.first_signum is not None:
                empty_sha = hashlib.sha256(b"").hexdigest()
                raise RunError(
                    f"signal {signal_state.first_signum} received before "
                    "solver launch",
                    signum=signal_state.first_signum,
                    additional_signals=list(signal_state.second_signals),
                    stdout="", stderr="",
                    stdout_sha256=empty_sha, stderr_sha256=empty_sha,
                    input_sha256=input_sha,
                    input_size_bytes=input_size,
                )
            effective_lock_fd = lock_fd
            if effective_lock_fd is None:
                effective_lock_fd = _ACTIVE_LOCK_FD
            pass_fds = (
                (effective_lock_fd,)
                if isinstance(effective_lock_fd, int)
                and effective_lock_fd >= 0 else ()
            )
            try:
                (returncode, stdout, stderr, stdout_sha256,
                 stderr_sha256) = _run_process_group(
                    [str(binary), handle.name], timeout, signal_state,
                    pass_fds=pass_fds,
                )
            except RunError as error:
                attach_input_evidence(error)
                raise
    if returncode == 2:
        raise RunError(
            f"input rejected: {stderr.strip()}",
            returncode=2, stdout=stdout, stderr=stderr,
            stdout_sha256=stdout_sha256, stderr_sha256=stderr_sha256,
            input_sha256=input_sha, input_size_bytes=input_size,
        )
    if returncode != 0:
        raise RunError(
            f"exit status {returncode}: {stderr.strip()}",
            returncode=returncode, stdout=stdout, stderr=stderr,
            stdout_sha256=stdout_sha256, stderr_sha256=stderr_sha256,
            input_sha256=input_sha, input_size_bytes=input_size,
        )
    if stderr:
        raise RunError(
            f"unexpected stderr on success: {stderr!r}",
            returncode=returncode, stdout=stdout, stderr=stderr,
            stdout_sha256=stdout_sha256, stderr_sha256=stderr_sha256,
            input_sha256=input_sha, input_size_bytes=input_size,
        )
    try:
        # Structural validation of the Blood format via pilot, but all strict
        # numerical criteria are evaluated from raw stdout fields below.
        pilot._parse_coupled_output(stdout, model, load_tuple, segments)
        payload = parse_raw_coupled_stdout(
            stdout, len(load_tuple), len(model.triangles), len(segments),
            len(model.nodes),
        )
    except Exception as error:
        raise RunError(
            f"{type(error).__name__}: {error}",
            returncode=returncode, stdout=stdout, stderr=stderr,
            stdout_sha256=stdout_sha256, stderr_sha256=stderr_sha256,
            input_sha256=input_sha, input_size_bytes=input_size,
        ) from error
    return payload, {
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_sha256": stdout_sha256,
        "stderr_sha256": stderr_sha256,
        "input_sha256": input_sha,
        "input_size_bytes": input_size,
    }


def run_case(case, binary, timeout, *, preflight_check=None,
             expected_binary_sha256=None, expected_binary_size=None,
             lock_fd=None):
    domain = case["domain"]
    level = case["level"]
    model, _mesh, _fixed, _driven = get_model_bundle(domain, level)
    payload, run_info = run_solver_raw(
        model, LOADS, binary, timeout,
        preflight_check=preflight_check,
        expected_binary_sha256=expected_binary_sha256,
        expected_binary_size=expected_binary_size,
        lock_fd=lock_fd,
    )
    try:
        report = evaluate_case(domain, level, payload)
    except Exception as error:
        wrapped = EvaluationError(
            f"post-solver evaluation failed: {type(error).__name__}: {error}"
        )
        for name, value in (
            ("returncode", run_info["returncode"]),
            ("stdout", run_info["stdout"]),
            ("stderr", run_info["stderr"]),
            ("stdout_sha256", run_info["stdout_sha256"]),
            ("stderr_sha256", run_info["stderr_sha256"]),
            ("input_sha256", run_info["input_sha256"]),
            ("input_size_bytes", run_info["input_size_bytes"]),
        ):
            setattr(wrapped, name, value)
        raise wrapped from error
    report["solver_returncode"] = run_info["returncode"]
    report["stdout"] = run_info["stdout"]
    report["stderr"] = run_info["stderr"]
    report["stdout_sha256"] = run_info["stdout_sha256"]
    report["stderr_sha256"] = run_info["stderr_sha256"]
    report["input_sha256"] = run_info["input_sha256"]
    report["input_size_bytes"] = run_info["input_size_bytes"]
    report["model_input_sha256"] = run_info["input_sha256"]
    report["model_input_size_bytes"] = run_info["input_size_bytes"]
    report["solver_evidence"] = {
        "returncode": run_info["returncode"],
        "stdout": run_info["stdout"],
        "stderr": run_info["stderr"],
        "stdout_sha256": run_info["stdout_sha256"],
        "stderr_sha256": run_info["stderr_sha256"],
    }
    return report


def _local_memory_budget(max_free_dofs, max_elements, max_output_records):
    dofs = max_free_dofs + 64
    estimate = (
        GUARD_BASE_BYTES
        + GUARD_DENSE_BYTES_PER_DOF_SQUARED * dofs * dofs
        + GUARD_ELEMENT_BYTES * max_elements
        + GUARD_PARSER_RECORD_BYTES * max_output_records
    )
    required = int(math.ceil(estimate * GUARD_SAFETY_FACTOR)) + GUARD_RESERVE_BYTES
    return {
        "max_free_dofs": max_free_dofs,
        "max_elements": max_elements,
        "max_output_records": max_output_records,
        "counted_total_dofs": dofs,
        "estimated_peak_bytes": estimate,
        "required_bytes": required,
        "required_MiB": required / (1024 ** 2),
        "basis": (
            "mirrors shared preflight.estimate_required_bytes (main "
            "af585a6): base + two "
            "dense dof*dof f64 matrices + per-element allowance + parser "
            "record allowance, doubled plus reserve; conservative upper bound, "
            "not a measured Blood peak"
        ),
        "source": (
            f"{GUARD_COMMIT}:{GUARD_RELATIVE_PATH} "
            "estimate_required_bytes (called through future dependency)"
        ),
    }


def build_plan():
    cases = []
    for domain in DOMAINS:
        for level in LEVELS:
            mesh = get_meshes(domain)[level]
            n_nodes, n_triangles, n_segments, free_dofs = EXPECTED_COUNTS[level]
            t_net, area = _uniform_thickness(mesh)
            geo = geometry_report(domain, level)
            part = partition_report(domain, level)
            form = formulation_report(domain, level)
            cases.append({
                "key": case_key(domain, level),
                "domain": domain,
                "level": level,
                "mesh": {
                    "nodes": n_nodes,
                    "triangles": n_triangles,
                    "steel_segments": n_segments,
                    "free_dofs": free_dofs,
                    "area_m2": area,
                    "uniform_thickness_m": t_net,
                },
                "model": {
                    "concrete": {"Ec_Pa": EC, "nu": NU},
                    "steel": {"Es_Pa": ES, "fy_Pa": FY, "H_Pa": HARDENING},
                    "thickness_m": THICKNESS,
                    "formulation": FORMULATION,
                    "bar_As_m2": AS,
                    "bar_y_m": BAR_Y,
                    "bar_endpoints_m": [[0.0, BAR_Y], [L, BAR_Y]],
                    "loads_m": list(LOADS),
                },
                "precheck": {
                    "geometry_passed": geo["passed"],
                    "partition_passed": part["passed"],
                    "formulation_passed": form["passed"],
                },
            })
    max_output_records = len(LOADS) * max(
        n + t + s for n, t, s, _ in EXPECTED_COUNTS.values()
    )
    max_free = max(v[3] for v in EXPECTED_COUNTS.values())
    max_elements = max(v[1] for v in EXPECTED_COUNTS.values())
    budget = _local_memory_budget(max_free, max_elements, max_output_records)
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": (
            "offline spatial verification of elastic coupled T3 tie: "
            "non-affine trapezoid and rectangular affine control; "
            "no convergence-order proof and no experimental validation"
        ),
        "criteria": dict(CRITERIA),
        "cases": cases,
        "memory_budget": budget,
        "minimum_available_bytes": GUARD_MIN_AVAILABLE_BYTES,
        "preflight_dependency": {
            "commit": GUARD_COMMIT,
            "path": GUARD_RELATIVE_PATH,
            "required_at_execution": True,
            "shared_guards": [
                "HeavyLock", "PreflightError", "preflight_memory",
                "estimate_required_bytes", "LOCK_PATH",
                "MIN_AVAILABLE_BYTES",
            ],
            "note": (
                "future --execute loads the guard module from the sibling "
                "tie2d_refinement directory; no guard code is copied here and "
                "the dry-run does not access the lock"
            ),
        },
        "limitations": [
            "elastic concrete and steel only; no plasticity/damage expected",
            "stress concentrations at both bar ends and sloping boundaries",
            "no convergence-order proof",
            "no experimental or structural validation",
        ],
    }


def _load_guards():
    if not GUARD_PATH.is_file():
        raise DependencyError(
            "execution guards are missing: expected "
            f"{GUARD_RELATIVE_PATH} from commit {GUARD_COMMIT} "
            f"(expected SHA-256 {GUARD_PREFLIGHT_SHA256}; shared dependency, "
            "no local copy)"
        )
    data = GUARD_PATH.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != GUARD_PREFLIGHT_SHA256:
        raise DependencyError(
            f"guard module {GUARD_RELATIVE_PATH} SHA-256 mismatch: "
            f"{actual_sha} != {GUARD_PREFLIGHT_SHA256} "
            f"(expected commit {GUARD_COMMIT})"
        )
    spec = importlib.util.spec_from_file_location(
        "catory_tie2d_nonaffine_shared_preflight", GUARD_PATH
    )
    if spec is None or spec.loader is None:
        raise DependencyError(f"cannot load guard module {GUARD_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in (
        "HeavyLock", "PreflightError", "preflight_memory",
        "estimate_required_bytes", "LOCK_PATH", "MIN_AVAILABLE_BYTES",
    ):
        if not hasattr(module, name):
            raise DependencyError(
                f"guard module {GUARD_RELATIVE_PATH} lacks {name}"
            )
    module._loaded_sha256 = actual_sha
    return module


def _git_state():
    state = {
        "commit": "unknown",
        "branch": None,
        "dirty": None,
        "status_entries": None,
        "status_porcelain_sha256": None,
    }

    def run_git(args):
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
            timeout=5.0, check=False,
        )

    try:
        commit = run_git(["rev-parse", "HEAD"])
        if commit.returncode == 0:
            value = commit.stdout.strip()
            if len(value) == 40:
                state["commit"] = value
        branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        if branch.returncode == 0:
            state["branch"] = branch.stdout.strip() or None
        status = run_git(["status", "--porcelain=v1", "--untracked-files=all"])
        if status.returncode == 0:
            text = status.stdout
            state["dirty"] = bool(text.strip())
            state["status_entries"] = len(text.splitlines())
            state["status_porcelain_sha256"] = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return state


def _binary_metadata(binary):
    data = Path(binary).read_bytes()
    return {
        "binary_sha256": hashlib.sha256(data).hexdigest(),
        "binary_size_bytes": len(data),
    }


def _environment_metadata():
    git_state = _git_state()
    return {
        "git_commit": git_state["commit"],
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
    }


def _provenance():
    pilot_path = Path(pilot.__file__).resolve()
    nonaffine_path = Path(__file__).resolve()
    try:
        pilot_label = str(pilot_path.relative_to(REPO_ROOT))
    except ValueError:
        pilot_label = str(pilot_path)
    try:
        nonaffine_label = str(nonaffine_path.relative_to(REPO_ROOT))
    except ValueError:
        nonaffine_label = str(nonaffine_path)
    return {
        "pilot_sha256": _file_sha256(pilot_path),
        "pilot_path": pilot_label,
        "nonaffine_sha256": _file_sha256(nonaffine_path),
        "nonaffine_path": nonaffine_label,
        "git_state": _git_state(),
        "preflight_commit": GUARD_COMMIT,
        "preflight_path": GUARD_RELATIVE_PATH,
        "preflight_expected_sha256": GUARD_PREFLIGHT_SHA256,
    }


class BinaryProvenanceError(RuntimeError):
    """Binary changed between provenance check and case launch."""


def _write_report_atomic(path, report):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".tmp.", delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(json.dumps(report, indent=2, sort_keys=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _reserve_output(out_path, error_type):
    out_path = Path(out_path)
    if not out_path.parent.is_dir():
        raise error_type(f"output directory does not exist: {out_path.parent}")
    try:
        descriptor = os.open(
            str(out_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
        )
    except FileExistsError as error:
        raise error_type(
            f"refusing duplicate output, file already exists: {out_path}"
        ) from error
    except OSError as error:
        raise error_type(f"cannot reserve output file {out_path}: {error}") from error
    os.close(descriptor)


def _failed_case(case, category, message, details=None):
    failure = {
        "category": category,
        "step": None,
        "field": "case",
        "message": message,
    }
    if details:
        failure.update(details)
    case_report = {
        "key": case["key"],
        "domain": case["domain"],
        "level": case["level"],
        "passed": False,
        "failures": [failure],
        "max_ratios": {},
        "stored_energy_J": None,
        "final_displacements": None,
    }
    if details:
        for attribute in (
            "returncode", "stdout", "stderr", "timed_out", "signum",
            "additional_signals", "stdout_sha256", "stderr_sha256",
            "input_sha256", "input_size_bytes",
        ):
            if attribute in details:
                case_report[attribute] = details[attribute]
        if "input_sha256" in details:
            case_report["model_input_sha256"] = details["input_sha256"]
        if "input_size_bytes" in details:
            case_report["model_input_size_bytes"] = details["input_size_bytes"]
        if "stdout" in details:
            case_report["solver_evidence"] = {
                "returncode": details.get("returncode"),
                "stdout": details.get("stdout", ""),
                "stderr": details.get("stderr", ""),
                "stdout_sha256": details.get("stdout_sha256"),
                "stderr_sha256": details.get("stderr_sha256"),
            }
    return case_report


def _accepts_keyword(function, name):
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == name
        or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _lock_fd(lock):
    stream = getattr(lock, "_stream", None)
    if stream is None:
        stream = getattr(lock, "stream", None)
    if stream is not None and not getattr(stream, "closed", False):
        try:
            descriptor = stream.fileno()
            if isinstance(descriptor, int) and descriptor >= 0:
                return descriptor
        except (AttributeError, OSError, ValueError):
            pass
    fileno = getattr(lock, "fileno", None)
    if callable(fileno):
        try:
            descriptor = int(fileno())
            if descriptor >= 0:
                return descriptor
        except (OSError, TypeError, ValueError):
            pass
    return None


def _close_lock_parent_fd(lock):
    """Close parent's lock fd without LOCK_UN on the shared description."""
    stream = getattr(lock, "_stream", None)
    if stream is None:
        stream = getattr(lock, "stream", None)
    if stream is not None:
        try:
            stream.close()
        finally:
            for attribute in ("_stream", "stream"):
                try:
                    if hasattr(lock, attribute):
                        setattr(lock, attribute, None)
                except Exception:
                    pass
        return
    close = getattr(lock, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass
        return
    exit_method = getattr(lock, "__exit__", None)
    if callable(exit_method):
        try:
            exit_method(None, None, None)
        except Exception:
            pass


def execute_plan(plan, binary, timeout, out_path=None, *, guards=None,
                 runner=None, lock_path=None, preflight_fn=None):
    if guards is None:
        guards = _load_guards()
    error_type = guards.PreflightError
    if out_path is None:
        raise error_type(
            "--out is required with --execute for atomic exclusive reservation"
        )
    out_path = Path(out_path)
    if not out_path.parent.is_dir():
        raise error_type(f"output directory does not exist: {out_path.parent}")
    if out_path.exists():
        raise error_type(
            f"refusing duplicate output, file already exists: {out_path}"
        )
    binary = Path(binary)
    if not binary.is_file():
        raise error_type(f"solver binary not found: {binary}")
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise error_type("timeout must be positive and finite")
    case_keys = [case["key"] for case in plan["cases"]]
    if len(case_keys) != len(set(case_keys)):
        raise error_type("plan contains duplicate case keys")
    if preflight_fn is None:
        preflight_fn = guards.preflight_memory
    if lock_path is None:
        lock_path = guards.LOCK_PATH
    if not hasattr(guards, "estimate_required_bytes"):
        raise DependencyError(
            "guard module lacks estimate_required_bytes (explicit shared "
            f"dependency {GUARD_COMMIT}:{GUARD_RELATIVE_PATH})"
        )
    plan_budget = plan["memory_budget"]
    guard_budget = guards.estimate_required_bytes(
        plan_budget["max_free_dofs"],
        plan_budget["max_elements"],
        plan_budget["max_output_records"],
    )
    if (
        not isinstance(guard_budget, dict)
        or isinstance(guard_budget.get("required_bytes"), bool)
        or not isinstance(guard_budget.get("required_bytes"), int)
        or guard_budget["required_bytes"] <= 0
    ):
        raise DependencyError(
            "guard estimate_required_bytes returned an invalid budget"
        )
    required_bytes = guard_budget["required_bytes"]
    prelock_meta = _binary_metadata(binary)
    details_attributes = (
        "returncode", "stdout", "stderr", "timed_out", "signum",
        "additional_signals", "stdout_sha256", "stderr_sha256",
        "input_sha256", "input_size_bytes", "model_input_sha256",
        "model_input_size_bytes",
    )

    def exception_details(error):
        details = {}
        for attribute in details_attributes:
            if hasattr(error, attribute):
                details[attribute] = getattr(error, attribute)
        return details

    def category_for(error):
        if isinstance(error, ProcessGroupSurvivalError):
            return "cleanup"
        if isinstance(error, BinaryProvenanceError):
            return "provenance"
        if isinstance(error, guards.PreflightError):
            return "preflight"
        if isinstance(error, EvaluationError):
            return "validation"
        if isinstance(error, RunError) and getattr(error, "timed_out", False):
            return "timeout"
        if getattr(error, "signum", None) is not None:
            return "signal"
        if isinstance(error, RunError):
            return "solver"
        return "solver"

    with SignalState() as signal_state:
        global _ACTIVE_LOCK_FD
        lock = guards.HeavyLock(lock_path)
        acquired = False
        release_lock = True
        previous_lock_fd = _ACTIVE_LOCK_FD
        try:
            lock.__enter__()
            acquired = True
            lock_fd = _lock_fd(lock)
            previous_lock_fd = _ACTIVE_LOCK_FD
            _ACTIVE_LOCK_FD = lock_fd
            lock_meta = _binary_metadata(binary)
            if lock_meta != prelock_meta:
                raise error_type(
                    "binary provenance changed while acquiring the heavy lock"
                )
            _reserve_output(out_path, error_type)
            provenance = _provenance()
            provenance["preflight_loaded_sha256"] = getattr(
                guards, "_loaded_sha256", None
            )
            report = {
                "schema_version": SCHEMA_VERSION,
                "scope": plan["scope"],
                "binary": str(binary),
                **lock_meta,
                "binary_prelock_sha256": prelock_meta["binary_sha256"],
                "binary_verified_under_lock": True,
                "provenance": provenance,
                "memory_budget": guard_budget,
                "plan_memory_budget": plan_budget,
                "criteria": plan["criteria"],
                "complete": False,
                "passed": False,
                "preflights": [],
                "cases": [],
            }
            _write_report_atomic(out_path, report)
            for case in plan["cases"]:
                if signal_state.first_signum is not None:
                    case_report = _failed_case(
                        case, "signal",
                        f"signal {signal_state.first_signum} received "
                        "outside solver",
                        {
                            "signum": signal_state.first_signum,
                            "additional_signals": list(
                                signal_state.second_signals
                            ),
                        },
                    )
                    report["cases"].append(case_report)
                    report["stopped"] = {
                        "reason": "signal",
                        "signum": signal_state.first_signum,
                        "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    return report
                current_meta = _binary_metadata(binary)
                if current_meta != lock_meta:
                    case_report = _failed_case(
                        case, "provenance",
                        "binary provenance changed under lock before case",
                        {"binary_sha256": current_meta["binary_sha256"]},
                    )
                    report["cases"].append(case_report)
                    report["stopped"] = {
                        "reason": "provenance", "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    return report
                preflight_holder = {}

                def guard_check():
                    check_meta = _binary_metadata(binary)
                    if check_meta != lock_meta:
                        raise BinaryProvenanceError(
                            "binary provenance changed immediately before "
                            f"launch: {check_meta['binary_sha256']} != "
                            f"{lock_meta['binary_sha256']}"
                        )
                    result = preflight_fn(
                        required_bytes,
                        min_available_bytes=guards.MIN_AVAILABLE_BYTES,
                    )
                    preflight_holder["report"] = result
                    return result

                try:
                    if runner is None:
                        case_report = run_case(
                            case, binary, timeout,
                            preflight_check=guard_check,
                            expected_binary_sha256=lock_meta["binary_sha256"],
                            expected_binary_size=lock_meta["binary_size_bytes"],
                            lock_fd=lock_fd,
                        )
                    elif _accepts_keyword(runner, "preflight_check"):
                        runner_kwargs = {
                            "preflight_check": guard_check,
                            "expected_binary_sha256":
                                lock_meta["binary_sha256"],
                            "expected_binary_size":
                                lock_meta["binary_size_bytes"],
                        }
                        if _accepts_keyword(runner, "lock_fd"):
                            runner_kwargs["lock_fd"] = lock_fd
                        case_report = runner(
                            case, binary, timeout, **runner_kwargs
                        )
                    else:
                        guard_check()
                        if signal_state.first_signum is not None:
                            raise RunError(
                                f"signal {signal_state.first_signum} "
                                "received outside solver",
                                signum=signal_state.first_signum,
                                additional_signals=list(
                                    signal_state.second_signals
                                ),
                            )
                        case_report = runner(case, binary, timeout)
                except ProcessGroupSurvivalError as error:
                    release_lock = False
                    _STRANDED_LOCKS.append(lock)
                    if "report" in preflight_holder:
                        report["preflights"].append({
                            "key": case["key"],
                            "report": preflight_holder["report"],
                        })
                    case_report = _failed_case(
                        case, "cleanup",
                        f"{type(error).__name__}: {error}",
                        exception_details(error),
                    )
                    report["cases"].append(case_report)
                    report["stopped"] = {
                        "reason": "cleanup", "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    raise
                except Exception as error:
                    category = category_for(error)
                    if "report" in preflight_holder:
                        report["preflights"].append({
                            "key": case["key"],
                            "report": preflight_holder["report"],
                        })
                    elif category == "preflight":
                        report["preflights"].append({
                            "key": case["key"],
                            "error": f"{type(error).__name__}: {error}",
                        })
                    details = exception_details(error)
                    if signal_state.first_signum is not None:
                        details.setdefault(
                            "signum", signal_state.first_signum
                        )
                        details.setdefault(
                            "additional_signals",
                            list(signal_state.second_signals),
                        )
                    case_report = _failed_case(
                        case, category,
                        f"{type(error).__name__}: {error}", details,
                    )
                    report["cases"].append(case_report)
                    report["stopped"] = {
                        "reason": category, "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    return report
                if "report" in preflight_holder:
                    report["preflights"].append({
                        "key": case["key"],
                        "report": preflight_holder["report"],
                    })
                if signal_state.first_signum is not None:
                    details = {
                        "signum": signal_state.first_signum,
                        "additional_signals": list(
                            signal_state.second_signals
                        ),
                    }
                    if isinstance(case_report, dict):
                        for attribute in details_attributes:
                            if attribute in case_report:
                                details[attribute] = case_report[attribute]
                        if "solver_returncode" in case_report:
                            details.setdefault(
                                "returncode", case_report["solver_returncode"]
                            )
                    failed_case = _failed_case(
                        case, "signal",
                        f"signal {signal_state.first_signum} received "
                        "outside solver",
                        details,
                    )
                    report["cases"].append(failed_case)
                    report["stopped"] = {
                        "reason": "signal",
                        "signum": signal_state.first_signum,
                        "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    return report
                report["cases"].append(case_report)
                if case_report.get("passed") is not True:
                    report["stopped"] = {
                        "reason": "criterion", "case": case["key"],
                    }
                    report["complete"] = False
                    report["passed"] = False
                    _write_report_atomic(out_path, report)
                    return report
                _write_report_atomic(out_path, report)
            if signal_state.first_signum is not None:
                report["stopped"] = {
                    "reason": "signal",
                    "signum": signal_state.first_signum,
                }
                report["complete"] = False
                report["passed"] = False
                _write_report_atomic(out_path, report)
                return report
            study = evaluate_study(report["cases"])
            report["study"] = study
            if signal_state.first_signum is not None:
                report["stopped"] = {
                    "reason": "signal",
                    "signum": signal_state.first_signum,
                }
                report["complete"] = False
                report["passed"] = False
                _write_report_atomic(out_path, report)
                return report
            report["complete"] = True
            report["passed"] = (
                all(case.get("passed") is True for case in report["cases"])
                and study.get("passed") is True
            )
            _write_report_atomic(out_path, report)
            return report
        finally:
            _ACTIVE_LOCK_FD = previous_lock_fd
            if acquired and release_lock:
                _close_lock_parent_fd(lock)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--execute", action="store_true",
        help="run the existing Blood solver under shared lock+preflight",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the frozen plan only (default without --execute)",
    )
    parser.add_argument(
        "--binary", default=str(REINFORCED / "build" / "reinforced")
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    if args.execute and args.dry_run:
        parser.error("--execute and --dry-run are mutually exclusive")
    if args.execute and not args.out:
        parser.error("--out is required with --execute (exclusive reservation)")
    plan = build_plan()
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=False))
        return 0
    try:
        report = execute_plan(plan, args.binary, args.timeout, args.out)
    except (DependencyError, RuntimeError) as error:
        print(f"tie2d_nonaffine: {error}", file=sys.stderr)
        return 2
    for case in report["cases"]:
        status = "PASS" if case.get("passed") else "FAIL"
        print(
            f"{status} {case.get('key')} "
            f"failures={len(case.get('failures', []))} "
            f"max_ratios={case.get('max_ratios')}"
        )
    study = report.get("study", {})
    print(
        f"complete={str(report.get('complete')).lower()} "
        f"passed={str(report.get('passed')).lower()} "
        f"study_failures={len(study.get('failures', []))}"
    )
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
