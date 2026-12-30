#!/usr/bin/env python3
"""3D linear elastic pure bending convergence study for T4 tetrahedra.

Standard library only. The `solid` solver is run as a black box.

    python3 -I solid/validation/bending3d/bending.py --json results.json
    python3 -I solid/validation/bending3d/bending.py --write model.txt --m 4 --orientation kuhn_xyz
    python3 -I solid/validation/bending3d/bending.py --verify model.txt output.txt
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLID_ROOT = HERE.parents[1]
REPOSITORY = HERE.parents[2]
SOURCES = ("workspace.blood", "fem/*.blood", "solid/src/*.blood", "solid/Makefile")

# Physical parameters (pre-registered in PROTOCOL.md)
LENGTH = 2.0        # m, x in [0, 2]
HEIGHT = 1.0        # m, y in [-0.5, 0.5]
WIDTH = 1.0         # m, z in [-0.5, 0.5]
VOLUME = LENGTH * HEIGHT * WIDTH  # 2.0 m^3
YOUNG = 30e9        # Pa
POISSON = 0.2       # -
CURVATURE = 1e-4    # 1/m
SIGMA_MAX = YOUNG * CURVATURE * (HEIGHT / 2.0)  # 1.5e6 Pa
MOMENT_Z = -YOUNG * CURVATURE * WIDTH * (HEIGHT ** 3) / 12.0  # -250000.0 N m
FORCE_SCALE = abs(MOMENT_Z) / HEIGHT  # 250000.0 N
EXACT_ENERGY = 25.0                   # J
EXACT_U_L2_SQ = 1823.0 / 1e11         # m^5
EXACT_SIGMA_L2_SQ = 1.5e12            # Pa^2 m^3

ORIENTATIONS = ("kuhn_xyz", "kuhn_checker")
DEFAULT_LEVELS = (2, 4, 8, 12, 16)
DEFAULT_DIRECT_LEVELS = (2, 4, 8)
DEFAULT_REPEAT = 2
DEFAULT_THREADS = 1

# Pre-registered acceptance criteria (frozen before acquisition)
ORDER_U_RANGE = (1.80, 2.20)
ORDER_ENERGY_RANGE = (0.90, 1.10)
ORDER_STRESS_RANGE = (0.90, 1.10)

LIMITS = {
    "free_residual": 1e-8,
    "declared_residual": 1e-8,
    "stress_recomputed": 1e-7,
    "reaction_recomputed": 1e-7,
    "force_balance": 1e-7,
    "moment_balance": 1e-7,
    "discrete_energy_balance": 1e-7,
    "volume": 1e-12,
    "boundary_area": 1e-12,
    "load_consistency": 1e-10,
    "load_resultant": 1e-12,
    "load_moment": 1e-12,
    "quadrature_exactness": 1e-12,
    "direct_vs_cg": 1e-7,
}


# 14-point degree-5 positive-weight symmetric tetrahedral quadrature rule.
# Weights sum to 1.0 (multiply by element volume). Exact for all polynomials
# of degree <= 5, hence exact for degree-4 |u_h - u|^2 and degree-2 energy/stress.
def _build_tet_quadrature():
    a1, w1 = 0.09273525031089123, 0.07349304311636194
    a2, w2 = 0.31088591926330061, 0.11268792571801585
    c3, w3 = 0.04550370412564965, 0.04254602077708147
    d3 = 0.5 - c3
    pts = []
    for a, w in ((a1, w1), (a2, w2)):
        b = 1.0 - 3.0 * a
        pts.extend([
            ((b, a, a, a), w),
            ((a, b, a, a), w),
            ((a, a, b, a), w),
            ((a, a, a, b), w),
        ])
    for perm in (
        (c3, c3, d3, d3),
        (c3, d3, c3, d3),
        (c3, d3, d3, c3),
        (d3, c3, c3, d3),
        (d3, c3, d3, c3),
        (d3, d3, c3, c3),
    ):
        pts.append((perm, w3))
    return tuple(pts)


TET_QUADRATURE = _build_tet_quadrature()

NODE_COLUMNS = "# node id x_m y_m z_m ux_m uy_m uz_m rx_N ry_N rz_N"
ELEMENT_COLUMNS = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa"
RESULTANTS = ("sum_fx_N", "sum_fy_N", "sum_fz_N", "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm")
THREAD_VARIABLES = ("CATORY_THREADS", "BLOOD_THREADS")
MAX_THREADS = 4096

# 6 permutations of axes (0, 1, 2)
_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


class Rejected(Exception):
    """Raised when a model, solver output, or verification check is invalid."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def exact_u(x, y, z):
    """Exact displacement field (u, v, w) in metres."""
    return (
        CURVATURE * x * y,
        0.5 * CURVATURE * (-x * x - POISSON * y * y + POISSON * z * z),
        -CURVATURE * POISSON * y * z,
    )


def exact_strain(x, y, z):
    """Exact engineering strain (exx, eyy, ezz, gxy, gyz, gzx)."""
    exx = CURVATURE * y
    et = -POISSON * exx
    return (exx, et, et, 0.0, 0.0, 0.0)


def exact_stress(x, y, z):
    """Exact Voigt stress (sxx, syy, szz, sxy, syz, szx) in Pa."""
    return (YOUNG * CURVATURE * y, 0.0, 0.0, 0.0, 0.0, 0.0)


def von_mises(sxx, syy, szz, sxy, syz, szx):
    return math.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy * sxy + syz * syz + szx * szx)
    )


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def check_m(m):
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError(f"m must be a positive integer, got {m!r}")


def check_orientation(orientation):
    if orientation not in ORIENTATIONS:
        raise ValueError(f"unknown orientation {orientation!r}, expected one of {ORIENTATIONS}")


def counts(m):
    check_m(m)
    nx, ny, nz = 2 * m, m, m
    nodes = (nx + 1) * (ny + 1) * (nz + 1)
    elements = 6 * nx * ny * nz
    fixed_nodes = (ny + 1) * (nz + 1)
    total_dofs = 3 * nodes
    free_dofs = total_dofs - 3 * fixed_nodes
    return {
        "m": m,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "h_m": HEIGHT / m,
        "nodes": nodes,
        "elements": elements,
        "dofs": total_dofs,
        "free_dofs": free_dofs,
    }


class Mesh:
    """Structured prism [0, 2] x [-0.5, 0.5]^2 with 6 Kuhn T4 per cube cell.

    Orientations:
    - `kuhn_xyz`: uniform main diagonal (0,0,0) -> (1,1,1) in every cell.
    - `kuhn_checker`: alternating-parity reflected Kuhn decomposition (cells
      reflected along each axis whose cell index is odd), strictly conforming
      and topologically non-equivalent to `kuhn_xyz`.
    """

    def __init__(self, m, orientation="kuhn_xyz"):
        check_m(m)
        check_orientation(orientation)
        self.m = m
        self.orientation = orientation
        self.nx, self.ny, self.nz = 2 * m, m, m
        self.h = HEIGHT / m
        nx, ny, nz = self.nx, self.ny, self.nz

        self.nodes = []
        for k in range(nz + 1):
            z = WIDTH * (k / nz - 0.5)
            for j in range(ny + 1):
                y = HEIGHT * (j / ny - 0.5)
                for i in range(nx + 1):
                    x = LENGTH * (i / nx)
                    self.nodes.append((x, y, z))

        sx = 1
        sy = nx + 1
        sz = (nx + 1) * (ny + 1)
        self.elements = []
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    if orientation == "kuhn_xyz":
                        px = py = pz = 0
                    else:
                        px, py, pz = i & 1, j & 1, k & 1
                    start = (i + px) * sx + (j + py) * sy + (k + pz) * sz
                    steps = ((1 - 2 * px) * sx, (1 - 2 * py) * sy, (1 - 2 * pz) * sz)
                    for a, b, c in _PERMS:
                        v0 = start
                        v1 = v0 + steps[a]
                        v2 = v1 + steps[b]
                        v3 = v2 + steps[c]
                        # Ensure positive signed orientation det > 0
                        p0, p1, p2, p3 = (self.nodes[idx] for idx in (v0, v1, v2, v3))
                        e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
                        e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
                        e3 = (p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2])
                        c23 = cross(e2, e3)
                        det = e1[0] * c23[0] + e1[1] * c23[1] + e1[2] * c23[2]
                        if det < 0.0:
                            v2, v3 = v3, v2
                        self.elements.append((v0, v1, v2, v3))

    def node_index(self, i, j, k):
        return i + (self.nx + 1) * (j + (self.ny + 1) * k)


def supports(mesh):
    """Exact displacement field imposed on all 3 DOFs of every node at x = 0."""
    fixed = {}
    for idx, (x, y, z) in enumerate(mesh.nodes):
        if x == 0.0:
            ux, uy, uz = exact_u(x, y, z)
            fixed[(idx, 0)] = ux
            fixed[(idx, 1)] = uy
            fixed[(idx, 2)] = uz
    return fixed


def boundary_faces_at_x_end(nodes, elements, x_target=LENGTH):
    """Extract unique triangular faces lying on x == x_target from T4 elements."""
    faces = []
    seen = set()
    for tet in elements:
        on = [idx for idx in tet if nodes[idx][0] == x_target]
        if len(on) == 3:
            key = tuple(sorted(on))
            if key not in seen:
                seen.add(key)
                faces.append(key)
    return faces


def consistent_loads_from_mesh(nodes, elements):
    """Exact closed-form consistent P1 nodal forces for t = (E k y, 0, 0) on x = L.

    On a triangle T = (p0, p1, p2) of area A, the integral of N_a * (E k y)
    is (A / 12) * E * k * (y_a + y_0 + y_1 + y_2).
    Returns (forces_dict, total_area).
    """
    faces = boundary_faces_at_x_end(nodes, elements, LENGTH)
    forces = {}
    areas = []
    for a, b, c in faces:
        pa, pb, pc = nodes[a], nodes[b], nodes[c]
        area = 0.5 * abs((pb[1] - pa[1]) * (pc[2] - pa[2]) - (pc[1] - pa[1]) * (pb[2] - pa[2]))
        areas.append(area)
        ys = (pa[1], pb[1], pc[1])
        ysum = ys[0] + ys[1] + ys[2]
        factor = (area / 12.0) * YOUNG * CURVATURE
        for idx, yi in zip((a, b, c), ys):
            forces[(idx, 0)] = forces.get((idx, 0), 0.0) + factor * (yi + ysum)
    return forces, math.fsum(areas)


def write_model(mesh, out):
    """Write a Catory `solid` model file."""
    out.write(f"material {YOUNG!r} {POISSON!r}\n")
    for idx, (x, y, z) in enumerate(mesh.nodes, 1):
        out.write(f"node {idx} {x!r} {y!r} {z!r}\n")
    for idx, (n1, n2, n3, n4) in enumerate(mesh.elements, 1):
        out.write(f"element {idx} {n1 + 1} {n2 + 1} {n3 + 1} {n4 + 1}\n")
    for (node, axis), value in sorted(supports(mesh).items()):
        out.write(f"fix {node + 1} {'xyz'[axis]} {value!r}\n")
    loads, _ = consistent_loads_from_mesh(mesh.nodes, mesh.elements)
    for (node, axis), value in sorted(loads.items()):
        if value != 0.0:
            out.write(f"force {node + 1} {'xyz'[axis]} {value!r}\n")


def number(text):
    require(text.isascii() and "_" not in text, f"not a number: {text!r}")
    try:
        value = float(text)
    except ValueError as exc:
        raise Rejected(f"invalid number: {text!r}") from exc
    require(math.isfinite(value), f"non-finite value: {text!r}")
    return value


def whole(text):
    require(text.isascii() and text.isdigit(), f"not a whole number: {text!r}")
    return int(text)


def index_1based(text, count, what):
    value = whole(text)
    require(1 <= value <= count, f"{what} {text} out of range 1..{count}")
    return value - 1


def read_header(lines_iter):
    """Parse and strictly validate the five header comment lines of `solid`."""
    lines = [next(lines_iter, "").split() for _ in range(5)]
    title, dofs, solver, equilibrium, columns = lines
    require(
        len(title) == 9
        and title[:4] == ["#", "catory", "solid:", "nodes"]
        and title[5] == "elements"
        and title[7] == "dofs",
        "malformed title line in solver output",
    )
    require(
        len(dofs) == 6 and dofs[:3] == ["#", "dofs", "total"] and dofs[4] == "free",
        "malformed dof line in solver output",
    )
    methods = {("cg", "jacobi"): 8, ("ldlt", "rcm"): 10}
    require(
        solver[:2] == ["#", "solver"]
        and len(solver) == methods.get(tuple(solver[2:4]))
        and solver[4] == "iterations"
        and solver[6] == "relative_residual",
        "malformed solver line in solver output",
    )
    iterations = whole(solver[5])
    declared_residual = number(solver[7])
    require(declared_residual >= 0.0, f"negative declared residual {declared_residual!r}")
    factor_bytes = 0
    if solver[2] == "ldlt":
        require(solver[8] == "factor_bytes", "missing factor_bytes in ldlt solver line")
        factor_bytes = whole(solver[9])
        require(factor_bytes > 0, "non-positive factor_bytes in ldlt solver line")
    require(
        len(equilibrium) == 14
        and equilibrium[:2] == ["#", "equilibrium"]
        and tuple(equilibrium[2::2]) == RESULTANTS,
        "malformed equilibrium line in solver output",
    )
    require(columns == NODE_COLUMNS.split(), "malformed node column header in solver output")
    return {
        "nodes": whole(title[4]),
        "elements": whole(title[6]),
        "dofs": whole(title[8]),
        "total": whole(dofs[3]),
        "free": whole(dofs[5]),
        "method": f"{solver[2]} {solver[3]}",
        "iterations": iterations,
        "declared_residual": declared_residual,
        "factor_bytes": factor_bytes,
        "declared_resultants": [number(v) for v in equilibrium[3::2]],
    }


def read_output(lines):
    """Parse complete `solid` stdout; returns (header, xyz, u, reaction, stress)."""
    it = iter(lines)
    header = read_header(it)
    xyz, u, reaction = [], [], []
    for line in it:
        f = line.split()
        if f == ELEMENT_COLUMNS.split():
            break
        require(
            len(f) == 11 and f[0] == "node" and f[1] == str(len(xyz) + 1),
            f"malformed or out-of-order node line: {line.rstrip()!r}",
        )
        vals = [number(v) for v in f[2:]]
        xyz.append((vals[0], vals[1], vals[2]))
        u.extend(vals[3:6])
        reaction.extend(vals[6:9])
    else:
        raise Rejected("element column header missing in solver output")

    stress = []
    for line in it:
        f = line.split()
        require(
            len(f) == 9 and f[0] == "element" and f[1] == str(len(stress) + 1),
            f"malformed or out-of-order element line: {line.rstrip()!r}",
        )
        vals = [number(v) for v in f[2:]]
        stress.append(tuple(vals))  # (sxx, syy, szz, sxy, syz, szx, von_mises)

    require(len(xyz) == header["nodes"], "node count mismatch with header")
    require(len(stress) == header["elements"], "element count mismatch with header")
    require(header["dofs"] == 3 * len(xyz) and header["total"] == 3 * len(xyz), "dof count mismatch")
    return header, xyz, u, reaction, stress


def read_model(lines):
    """Parse a `solid` model file strictly."""
    material = None
    nodes = []
    elements = []
    fixed = {}
    forces = {}
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        f = line.split()
        arity = {"material": 3, "node": 5, "element": 6, "fix": 4, "force": 4}.get(f[0])
        require(arity is not None, f"unknown model statement {f[0]!r}")
        require(len(f) == arity, f"malformed {f[0]} line in model")
        if f[0] == "material":
            require(material is None, "duplicate material statement")
            material = (number(f[1]), number(f[2]))
        elif f[0] == "node":
            require(f[1] == str(len(nodes) + 1), "node ids must be 1..n in order")
            nodes.append((number(f[2]), number(f[3]), number(f[4])))
        elif f[0] == "element":
            require(f[1] == str(len(elements) + 1), "element ids must be 1..m in order")
            n_count = len(nodes)
            elements.append(tuple(index_1based(v, n_count, "node") for v in f[2:6]))
        elif f[0] == "fix":
            require(f[2] in ("x", "y", "z"), f"invalid fix axis {f[2]!r}")
            node_i = index_1based(f[1], len(nodes), "node")
            axis = "xyz".index(f[2])
            require((node_i, axis) not in fixed, "duplicate fix on same dof")
            fixed[(node_i, axis)] = number(f[3])
        elif f[0] == "force":
            require(f[2] in ("x", "y", "z"), f"invalid force axis {f[2]!r}")
            node_i = index_1based(f[1], len(nodes), "node")
            axis = "xyz".index(f[2])
            forces[(node_i, axis)] = forces.get((node_i, axis), 0.0) + number(f[3])
    require(material is not None, "missing material statement")
    require(len(nodes) > 0 and len(elements) > 0, "empty mesh in model")
    return material, nodes, elements, fixed, forces


def verify_solution(material, nodes, elements, fixed, forces, header, xyz, u, reaction, stress):
    """Independent verification of model, solution, exact volume errors, equilibrium and energy balance.

    Raises Rejected if structural/format/model invariants fail. Returns a dict of all
    measured quantities (checkable against LIMITS via `check_level_metrics`).
    """
    require(material == (YOUNG, POISSON), f"unexpected material {material!r}")
    require(len(nodes) == len(xyz), "model and output node counts differ")
    require(len(elements) == len(stress), "model and output element counts differ")
    require(len(u) == 3 * len(nodes) and len(reaction) == 3 * len(nodes), "vector size mismatch")
    for idx, (pm, po) in enumerate(zip(nodes, xyz)):
        require(pm == po, f"output coordinates differ from model at node {idx + 1}")

    xs = [p[0] for p in nodes]
    ys = [p[1] for p in nodes]
    zs = [p[2] for p in nodes]
    require(
        min(xs) == 0.0 and max(xs) == LENGTH
        and min(ys) == -HEIGHT / 2.0 and max(ys) == HEIGHT / 2.0
        and min(zs) == -WIDTH / 2.0 and max(zs) == WIDTH / 2.0,
        "mesh domain does not match [0, 2] x [-0.5, 0.5]^2",
    )

    # Verify Dirichlet supports are exactly all 3 DOFs on x == 0 at exact_u
    expected_fixed = {}
    for idx, (x, y, z) in enumerate(nodes):
        if x == 0.0:
            ex = exact_u(x, y, z)
            for axis in range(3):
                expected_fixed[(idx, axis)] = ex[axis]
    require(set(fixed.keys()) == set(expected_fixed.keys()), "supports do not match x=0 face")
    for key, exp_val in expected_fixed.items():
        require(
            abs(fixed[key] - exp_val) <= 1e-15 * max(1.0, abs(exp_val)),
            f"support value mismatch at {key}",
        )
    require(header["free"] == 3 * len(nodes) - len(fixed), "solver free dof count mismatch")

    # Verify consistent P1 traction loads on x == LENGTH
    expected_forces, face_area = consistent_loads_from_mesh(nodes, elements)
    area_err_rel = abs(face_area - HEIGHT * WIDTH) / (HEIGHT * WIDTH)
    require(area_err_rel <= LIMITS["boundary_area"], f"x=L face area error {area_err_rel:.3e}")

    all_force_keys = set(forces.keys()) | set(expected_forces.keys())
    load_consistency_max = 0.0
    for key in all_force_keys:
        load_consistency_max = max(
            load_consistency_max, abs(forces.get(key, 0.0) - expected_forces.get(key, 0.0))
        )
    load_consistency_rel = load_consistency_max / FORCE_SCALE
    require(
        load_consistency_rel <= LIMITS["load_consistency"],
        f"model loads differ from exact P1 consistent traction: {load_consistency_rel:.3e}",
    )

    # Check load resultant and moment on x == LENGTH
    f_vec = [0.0] * (3 * len(nodes))
    for (node_i, axis), val in forces.items():
        f_vec[3 * node_i + axis] = val
    load_fx = math.fsum(f_vec[0::3])
    load_fy = math.fsum(f_vec[1::3])
    load_fz = math.fsum(f_vec[2::3])
    load_resultant_rel = max(abs(load_fx), abs(load_fy), abs(load_fz)) / FORCE_SCALE
    load_mx = math.fsum(
        nodes[i][1] * f_vec[3 * i + 2] - nodes[i][2] * f_vec[3 * i + 1] for i in range(len(nodes))
    )
    load_my = math.fsum(
        nodes[i][2] * f_vec[3 * i + 0] - nodes[i][0] * f_vec[3 * i + 2] for i in range(len(nodes))
    )
    load_mz = math.fsum(
        nodes[i][0] * f_vec[3 * i + 1] - nodes[i][1] * f_vec[3 * i + 0] for i in range(len(nodes))
    )
    load_moment_rel = max(abs(load_mx), abs(load_my), abs(load_mz - MOMENT_Z)) / abs(MOMENT_Z)

    # Build lifting vector g (prescribed values on D, 0 on F)
    g_vec = [0.0] * (3 * len(nodes))
    fixed_mask = bytearray(3 * len(nodes))
    prescribed_u_error_max = 0.0
    for (node_i, axis), val in fixed.items():
        dof = 3 * node_i + axis
        fixed_mask[dof] = 1
        g_vec[dof] = val
        prescribed_u_error_max = max(prescribed_u_error_max, abs(u[dof] - val))

    # Elastic constants
    shear = YOUNG / (2.0 * (1.0 + POISSON))
    lame = YOUNG * POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON))

    internal = [0.0] * (3 * len(nodes))
    kg = [0.0] * (3 * len(nodes))
    used_nodes = bytearray(len(nodes))
    volumes = []
    elem_energies = []
    err_u2_terms = []
    norm_u2_terms = []
    err_e2_terms = []
    norm_e2_terms = []
    err_s2_terms = []
    norm_s2_terms = []
    stress_recomp_max = 0.0

    for tet, given_s in zip(elements, stress):
        for c in tet:
            used_nodes[c] = 1
        p = [nodes[c] for c in tet]
        e1 = (p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2])
        e2 = (p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2])
        e3 = (p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2])
        n1 = cross(e2, e3)
        n2 = cross(e3, e1)
        n3 = cross(e1, e2)
        det = e1[0] * n1[0] + e1[1] * n1[1] + e1[2] * n1[2]
        require(det > 0.0, f"non-positive tetrahedron volume (det={det:.3e})")
        vol = det / 6.0
        volumes.append(vol)

        g1 = (n1[0] / det, n1[1] / det, n1[2] / det)
        g2 = (n2[0] / det, n2[1] / det, n2[2] / det)
        g3 = (n3[0] / det, n3[1] / det, n3[2] / det)
        g0 = (-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2]))
        grads = (g0, g1, g2, g3)

        # Strain & stress of u_h
        du_dx = [[0.0, 0.0, 0.0] for _ in range(3)]
        dg_dx = [[0.0, 0.0, 0.0] for _ in range(3)]
        u_loc = [(u[3 * c], u[3 * c + 1], u[3 * c + 2]) for c in tet]
        g_loc = [(g_vec[3 * c], g_vec[3 * c + 1], g_vec[3 * c + 2]) for c in tet]
        for grad, ul, gl in zip(grads, u_loc, g_loc):
            for a in range(3):
                ua = ul[a]
                ga = gl[a]
                du_dx[a][0] += ua * grad[0]
                du_dx[a][1] += ua * grad[1]
                du_dx[a][2] += ua * grad[2]
                if ga != 0.0:
                    dg_dx[a][0] += ga * grad[0]
                    dg_dx[a][1] += ga * grad[1]
                    dg_dx[a][2] += ga * grad[2]

        exx, eyy, ezz = du_dx[0][0], du_dx[1][1], du_dx[2][2]
        gxy = du_dx[0][1] + du_dx[1][0]
        gyz = du_dx[1][2] + du_dx[2][1]
        gzx = du_dx[2][0] + du_dx[0][2]
        tr = lame * (exx + eyy + ezz)
        sxx = tr + 2.0 * shear * exx
        syy = tr + 2.0 * shear * eyy
        szz = tr + 2.0 * shear * ezz
        sxy = shear * gxy
        syz = shear * gyz
        szx = shear * gzx
        vm = von_mises(sxx, syy, szz, sxy, syz, szx)

        for got_v, own_v in zip(given_s, (sxx, syy, szz, sxy, syz, szx, vm)):
            stress_recomp_max = max(stress_recomp_max, abs(got_v - own_v))

        tensor_u = ((sxx, sxy, szx), (sxy, syy, syz), (szx, syz, szz))
        # Assemble K u_h
        for c, grad in zip(tet, grads):
            base = 3 * c
            for a in range(3):
                row = tensor_u[a]
                internal[base + a] += vol * (row[0] * grad[0] + row[1] * grad[1] + row[2] * grad[2])

        # Assemble K g (for free-system RHS b_F = (f - K g)_F)
        g_exx, g_eyy, g_ezz = dg_dx[0][0], dg_dx[1][1], dg_dx[2][2]
        g_gxy = dg_dx[0][1] + dg_dx[1][0]
        g_gyz = dg_dx[1][2] + dg_dx[2][1]
        g_gzx = dg_dx[2][0] + dg_dx[0][2]
        if g_exx or g_eyy or g_ezz or g_gxy or g_gyz or g_gzx:
            g_tr = lame * (g_exx + g_eyy + g_ezz)
            gsxx = g_tr + 2.0 * shear * g_exx
            gsyy = g_tr + 2.0 * shear * g_eyy
            gszz = g_tr + 2.0 * shear * g_ezz
            gsxy = shear * g_gxy
            gsyz = shear * g_gyz
            gszx = shear * g_gzx
            tensor_g = ((gsxx, gsxy, gszx), (gsxy, gsyy, gsyz), (gszx, gsyz, gszz))
            for c, grad in zip(tet, grads):
                base = 3 * c
                for a in range(3):
                    row = tensor_g[a]
                    kg[base + a] += vol * (row[0] * grad[0] + row[1] * grad[1] + row[2] * grad[2])

        # Discrete element strain energy 0.5 * vol * sigma_h : eps_h
        elem_energies.append(
            0.5 * vol * (sxx * exx + syy * eyy + szz * ezz + sxy * gxy + syz * gyz + szx * gzx)
        )

        # Exact volume integration via 14-point degree-5 quadrature
        eu2 = nu2 = ee2 = ne2 = es2 = ns2 = 0.0
        gs0, gs1, gs2, gs3, gs4, gs5 = given_s[:6]
        for (l0, l1, l2, l3), wq in TET_QUADRATURE:
            w = wq * vol
            x = l0 * p[0][0] + l1 * p[1][0] + l2 * p[2][0] + l3 * p[3][0]
            y = l0 * p[0][1] + l1 * p[1][1] + l2 * p[2][1] + l3 * p[3][1]
            z = l0 * p[0][2] + l1 * p[1][2] + l2 * p[2][2] + l3 * p[3][2]

            ux_h = l0 * u_loc[0][0] + l1 * u_loc[1][0] + l2 * u_loc[2][0] + l3 * u_loc[3][0]
            uy_h = l0 * u_loc[0][1] + l1 * u_loc[1][1] + l2 * u_loc[2][1] + l3 * u_loc[3][1]
            uz_h = l0 * u_loc[0][2] + l1 * u_loc[1][2] + l2 * u_loc[2][2] + l3 * u_loc[3][2]
            ex_u, ex_v, ex_w = exact_u(x, y, z)
            du, dv, dw = ux_h - ex_u, uy_h - ex_v, uz_h - ex_w
            eu2 += w * (du * du + dv * dv + dw * dw)
            nu2 += w * (ex_u * ex_u + ex_v * ex_v + ex_w * ex_w)

            esxx = YOUNG * CURVATURE * y
            eexx = CURVATURE * y
            eeyy = -POISSON * eexx
            eezz = eeyy

            # Stress L2 error (Frobenius norm on printed stress)
            ds0 = gs0 - esxx
            es2 += w * (
                ds0 * ds0 + gs1 * gs1 + gs2 * gs2 + 2.0 * (gs3 * gs3 + gs4 * gs4 + gs5 * gs5)
            )
            ns2 += w * (esxx * esxx)

            # Energy norm of error: 0.5 * (sigma_h - sigma) : (eps_h - eps)
            d_sxx = sxx - esxx
            d_exx = exx - eexx
            d_eyy = eyy - eeyy
            d_ezz = ezz - eezz
            ee2 += 0.5 * w * (
                d_sxx * d_exx + syy * d_eyy + szz * d_ezz + sxy * gxy + syz * gyz + szx * gzx
            )
            ne2 += 0.5 * w * (esxx * eexx)

        err_u2_terms.append(eu2)
        norm_u2_terms.append(nu2)
        err_e2_terms.append(ee2)
        norm_e2_terms.append(ne2)
        err_s2_terms.append(es2)
        norm_s2_terms.append(ns2)

    require(all(used_nodes), "model contains unused nodes")
    total_volume = math.fsum(volumes)
    volume_error_rel = abs(total_volume - VOLUME) / VOLUME
    require(volume_error_rel <= LIMITS["volume"], f"total volume error {volume_error_rel:.3e}")

    err_u2 = math.fsum(err_u2_terms)
    norm_u2 = math.fsum(norm_u2_terms)
    err_e2 = math.fsum(err_e2_terms)
    norm_e2 = math.fsum(norm_e2_terms)
    err_s2 = math.fsum(err_s2_terms)
    norm_s2 = math.fsum(norm_s2_terms)

    # Verify quadrature reproduces exact closed-form integrals
    quad_u_err = abs(norm_u2 - EXACT_U_L2_SQ) / EXACT_U_L2_SQ
    quad_s_err = abs(norm_s2 - EXACT_SIGMA_L2_SQ) / EXACT_SIGMA_L2_SQ
    quad_e_err = abs(norm_e2 - EXACT_ENERGY) / EXACT_ENERGY
    require(
        max(quad_u_err, quad_s_err, quad_e_err) <= LIMITS["quadrature_exactness"],
        f"quadrature exactness failed: u={quad_u_err:.3e}, s={quad_s_err:.3e}, e={quad_e_err:.3e}",
    )

    # Free-DOF algebraic residual: ||(K u - f)_F||_2 / ||(f - K g)_F||_2
    res_free_sq = []
    rhs_free_sq = []
    f_free_sq = []
    recomp_reaction = [internal[d] - f_vec[d] for d in range(3 * len(nodes))]
    reaction_recomp_max = 0.0
    for d in range(3 * len(nodes)):
        reaction_recomp_max = max(reaction_recomp_max, abs(reaction[d] - recomp_reaction[d]))
        if not fixed_mask[d]:
            r_d = recomp_reaction[d]
            b_d = f_vec[d] - kg[d]
            res_free_sq.append(r_d * r_d)
            rhs_free_sq.append(b_d * b_d)
            f_free_sq.append(f_vec[d] * f_vec[d])

    res_norm = math.sqrt(math.fsum(res_free_sq))
    rhs_norm = math.sqrt(math.fsum(rhs_free_sq))
    f_norm = math.sqrt(math.fsum(f_free_sq))
    require(rhs_norm > 0.0 and f_norm > 0.0, "zero free-DOF right-hand side")
    true_res_rhs = res_norm / rhs_norm
    true_res_f = res_norm / f_norm

    declared_res = header["declared_residual"]
    declared_res_gap = abs(declared_res - true_res_rhs)
    declared_res_consistent = declared_res_gap <= 0.01 * true_res_rhs + 1e-12

    # Global force and moment equilibrium of loads + support reactions (on fixed DOFs)
    total_nodal = list(f_vec)
    for d in range(3 * len(nodes)):
        if fixed_mask[d]:
            total_nodal[d] += recomp_reaction[d]
    sum_fx = math.fsum(total_nodal[0::3])
    sum_fy = math.fsum(total_nodal[1::3])
    sum_fz = math.fsum(total_nodal[2::3])
    sum_mx = math.fsum(
        nodes[i][1] * total_nodal[3 * i + 2] - nodes[i][2] * total_nodal[3 * i + 1]
        for i in range(len(nodes))
    )
    sum_my = math.fsum(
        nodes[i][2] * total_nodal[3 * i + 0] - nodes[i][0] * total_nodal[3 * i + 2]
        for i in range(len(nodes))
    )
    sum_mz = math.fsum(
        nodes[i][0] * total_nodal[3 * i + 1] - nodes[i][1] * total_nodal[3 * i + 0]
        for i in range(len(nodes))
    )
    force_balance_rel = max(abs(sum_fx), abs(sum_fy), abs(sum_fz)) / FORCE_SCALE
    moment_balance_rel = max(abs(sum_mx), abs(sum_my), abs(sum_mz)) / abs(MOMENT_Z)

    # Check solver's printed `# equilibrium` header resultants against 0 and recomputed values
    decl_res_vec = header["declared_resultants"]
    recomp_res_vec = [sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz]
    declared_force_balance_rel = max(abs(v) for v in decl_res_vec[:3]) / FORCE_SCALE
    declared_moment_balance_rel = max(abs(v) for v in decl_res_vec[3:]) / abs(MOMENT_Z)
    declared_force_gap_rel = (
        max(abs(a - b) for a, b in zip(decl_res_vec[:3], recomp_res_vec[:3])) / FORCE_SCALE
    )
    declared_moment_gap_rel = (
        max(abs(a - b) for a, b in zip(decl_res_vec[3:], recomp_res_vec[3:])) / abs(MOMENT_Z)
    )

    # Discrete energy balance including reaction work on prescribed displacements:
    # 2 * U_h = f^T u_h + r_D^T u_h
    strain_energy_h = math.fsum(elem_energies)
    work_ext = math.fsum(f_vec[d] * u[d] for d in range(3 * len(nodes)))
    work_react = math.fsum(
        recomp_reaction[d] * u[d] for d in range(3 * len(nodes)) if fixed_mask[d]
    )
    work_total = work_ext + work_react
    require(strain_energy_h > 0.0, "non-positive discrete strain energy")
    discrete_energy_balance_rel = abs(2.0 * strain_energy_h - work_total) / (2.0 * strain_energy_h)

    l2_u = math.sqrt(max(0.0, err_u2))
    l2_u_rel = math.sqrt(max(0.0, err_u2) / norm_u2)
    energy_err = math.sqrt(max(0.0, err_e2))
    energy_err_rel = math.sqrt(max(0.0, err_e2) / norm_e2)
    l2_stress = math.sqrt(max(0.0, err_s2))
    l2_stress_rel = math.sqrt(max(0.0, err_s2) / norm_s2)

    return {
        "nodes": len(nodes),
        "elements": len(elements),
        "dofs": 3 * len(nodes),
        "free_dofs": header["free"],
        "solver_method": header["method"],
        "solver_iterations": header["iterations"],
        "solver_factor_bytes": header["factor_bytes"],
        "solver_reported_residual": declared_res,
        "true_relative_residual_rhs": true_res_rhs,
        "true_relative_residual_f": true_res_f,
        "declared_residual_gap": declared_res_gap,
        "declared_residual_consistent": declared_res_consistent,
        "prescribed_u_error_max_m": prescribed_u_error_max,
        "l2_u_m2p5": l2_u,
        "l2_u_relative": l2_u_rel,
        "energy_error_sqrtJ": energy_err,
        "energy_error_relative": energy_err_rel,
        "l2_stress_Pa_m1p5": l2_stress,
        "l2_stress_relative": l2_stress_rel,
        "strain_energy_J": strain_energy_h,
        "strain_energy_over_exact": strain_energy_h / EXACT_ENERGY,
        "work_external_J": work_ext,
        "work_reaction_J": work_react,
        "discrete_energy_balance_rel": discrete_energy_balance_rel,
        "stress_vs_displacement_max_rel": stress_recomp_max / SIGMA_MAX,
        "reaction_vs_internal_max_rel": reaction_recomp_max / FORCE_SCALE,
        "force_balance_rel": force_balance_rel,
        "moment_balance_rel": moment_balance_rel,
        "declared_force_balance_rel": declared_force_balance_rel,
        "declared_moment_balance_rel": declared_moment_balance_rel,
        "declared_force_gap_rel": declared_force_gap_rel,
        "declared_moment_gap_rel": declared_moment_gap_rel,
        "volume_error_rel": volume_error_rel,
        "boundary_area_error_rel": area_err_rel,
        "load_consistency_rel": load_consistency_rel,
        "load_resultant_rel": load_resultant_rel,
        "load_moment_rel": load_moment_rel,
    }


def verify_files(model_path, output_path):
    """Standalone verification of a model file and its solver output file."""
    with open(model_path) as mf:
        material, nodes, elements, fixed, forces = read_model(mf)
    with open(output_path) as of:
        header, xyz, u, reaction, stress = read_output(of)
    return verify_solution(material, nodes, elements, fixed, forces, header, xyz, u, reaction, stress)


def compare_solutions(nodes, elements, u_cg, stress_cg, u_direct, stress_direct):
    """Compare CG and direct (--direct) solutions on the same mesh."""
    require(len(u_cg) == len(u_direct) == 3 * len(nodes), "displacement size mismatch")
    require(len(stress_cg) == len(stress_direct) == len(elements), "stress size mismatch")

    shear = YOUNG / (2.0 * (1.0 + POISSON))
    lame = YOUNG * POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON))

    max_u_direct = max(abs(v) for v in u_direct)
    require(max_u_direct > 0.0, "zero direct displacement")
    max_du_nodal = max(abs(a - b) for a, b in zip(u_cg, u_direct))
    max_ds = max(
        abs(a - b)
        for sa, sb in zip(stress_cg, stress_direct)
        for a, b in zip(sa, sb)
    )

    du2_terms = []
    ud2_terms = []
    de2_terms = []
    ed2_terms = []
    for tet in elements:
        p = [nodes[c] for c in tet]
        e1 = (p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2])
        e2 = (p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2])
        e3 = (p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2])
        n1 = cross(e2, e3)
        n2 = cross(e3, e1)
        n3 = cross(e1, e2)
        det = e1[0] * n1[0] + e1[1] * n1[1] + e1[2] * n1[2]
        require(det > 0.0, "non-positive tetrahedron volume in comparison")
        vol = det / 6.0
        g1 = (n1[0] / det, n1[1] / det, n1[2] / det)
        g2 = (n2[0] / det, n2[1] / det, n2[2] / det)
        g3 = (n3[0] / det, n3[1] / det, n3[2] / det)
        g0 = (-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2]))
        grads = (g0, g1, g2, g3)

        du_loc = [
            (
                u_cg[3 * c] - u_direct[3 * c],
                u_cg[3 * c + 1] - u_direct[3 * c + 1],
                u_cg[3 * c + 2] - u_direct[3 * c + 2],
            )
            for c in tet
        ]
        ud_loc = [(u_direct[3 * c], u_direct[3 * c + 1], u_direct[3 * c + 2]) for c in tet]

        # Exact L2 integral of linear field squared on tet:
        # int_T |v|^2 dV = (vol / 10) * (sum_i |v_i|^2 + sum_{i<j} v_i . v_j)
        def lin_l2_sq(loc):
            s_diag = sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] for v in loc)
            s_cross = 0.0
            for i in range(4):
                for j in range(i + 1, 4):
                    s_cross += loc[i][0] * loc[j][0] + loc[i][1] * loc[j][1] + loc[i][2] * loc[j][2]
            return (vol / 10.0) * (s_diag + s_cross)

        du2_terms.append(lin_l2_sq(du_loc))
        ud2_terms.append(lin_l2_sq(ud_loc))

        def elem_energy_2(loc):
            d = [[0.0, 0.0, 0.0] for _ in range(3)]
            for grad, vl in zip(grads, loc):
                for a in range(3):
                    va = vl[a]
                    d[a][0] += va * grad[0]
                    d[a][1] += va * grad[1]
                    d[a][2] += va * grad[2]
            exx, eyy, ezz = d[0][0], d[1][1], d[2][2]
            gxy = d[0][1] + d[1][0]
            gyz = d[1][2] + d[2][1]
            gzx = d[2][0] + d[0][2]
            tr = lame * (exx + eyy + ezz)
            sxx, syy, szz = tr + 2.0 * shear * exx, tr + 2.0 * shear * eyy, tr + 2.0 * shear * ezz
            sxy, syz, szx = shear * gxy, shear * gyz, shear * gzx
            return 0.5 * vol * (sxx * exx + syy * eyy + szz * ezz + sxy * gxy + syz * gyz + szx * gzx)

        de2_terms.append(elem_energy_2(du_loc))
        ed2_terms.append(elem_energy_2(ud_loc))

    return {
        "l2_u_diff_rel": math.sqrt(max(0.0, math.fsum(du2_terms)) / math.fsum(ud2_terms)),
        "energy_diff_rel": math.sqrt(max(0.0, math.fsum(de2_terms)) / math.fsum(ed2_terms)),
        "max_nodal_u_diff_rel": max_du_nodal / max_u_direct,
        "max_stress_diff_rel": max_ds / SIGMA_MAX,
    }


def add_orders(levels):
    """Compute pairwise observed convergence orders between consecutive levels."""
    for coarse, fine in zip(levels, levels[1:]):
        ratio = math.log(coarse["h_m"] / fine["h_m"])
        for order_key, metric_key in (
            ("order_l2_u", "l2_u_relative"),
            ("order_energy", "energy_error_relative"),
            ("order_l2_stress", "l2_stress_relative"),
        ):
            if coarse[metric_key] <= 0.0 or fine[metric_key] <= 0.0:
                fine[order_key] = float("nan")
            else:
                fine[order_key] = math.log(coarse[metric_key] / fine[metric_key]) / ratio


def check_level_metrics(level, label=""):
    """Check one measured level against pre-registered per-level limits."""
    failures = []
    prefix = f"{label}: " if label else ""
    for key, val in level.items():
        if isinstance(val, float) and not math.isfinite(val):
            failures.append(f"{prefix}{key} is not finite")
    if level["prescribed_u_error_max_m"] != 0.0:
        failures.append(f"{prefix}prescribed_u_error_max_m = {level['prescribed_u_error_max_m']:.3e}")
    if level.get("declared_residual_consistent") is not True:
        failures.append(
            f"{prefix}declared residual {level.get('solver_reported_residual')} "
            f"inconsistent with recomputed {level.get('true_relative_residual_rhs')}"
        )
    checks = (
        ("true_relative_residual_rhs", LIMITS["free_residual"]),
        ("solver_reported_residual", LIMITS["declared_residual"]),
        ("stress_vs_displacement_max_rel", LIMITS["stress_recomputed"]),
        ("reaction_vs_internal_max_rel", LIMITS["reaction_recomputed"]),
        ("force_balance_rel", LIMITS["force_balance"]),
        ("moment_balance_rel", LIMITS["moment_balance"]),
        ("declared_force_balance_rel", LIMITS["force_balance"]),
        ("declared_moment_balance_rel", LIMITS["moment_balance"]),
        ("declared_force_gap_rel", LIMITS["force_balance"]),
        ("declared_moment_gap_rel", LIMITS["moment_balance"]),
        ("discrete_energy_balance_rel", LIMITS["discrete_energy_balance"]),
        ("volume_error_rel", LIMITS["volume"]),
        ("boundary_area_error_rel", LIMITS["boundary_area"]),
        ("load_consistency_rel", LIMITS["load_consistency"]),
        ("load_resultant_rel", LIMITS["load_resultant"]),
        ("load_moment_rel", LIMITS["load_moment"]),
    )
    for key, limit in checks:
        val = level.get(key)
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val <= limit):
            failures.append(f"{prefix}{key} = {val} exceeds {limit:.1e}")
    if "identical_output_across_runs" in level and level["identical_output_across_runs"] is not True:
        failures.append(
            f"{prefix}determinism not established (identical_output_across_runs={level['identical_output_across_runs']!r})"
        )
    return failures


def verdict(orientations_data, direct_comparisons, repeat=DEFAULT_REPEAT, threads=DEFAULT_THREADS):
    """Evaluate the full study against all pre-registered criteria. Returns list of failures."""
    failures = []
    if repeat < DEFAULT_REPEAT:
        failures.append(f"non-compliant repeat={repeat}, protocol requires >= {DEFAULT_REPEAT}")
    if threads != DEFAULT_THREADS:
        failures.append(f"non-compliant threads={threads}, protocol requires {DEFAULT_THREADS}")

    for orient in ORIENTATIONS:
        if orient not in orientations_data:
            failures.append(f"missing orientation {orient}")
            continue
        levels = orientations_data[orient]
        got_ms = [lvl.get("m") for lvl in levels]
        if got_ms != list(DEFAULT_LEVELS):
            failures.append(
                f"{orient}: levels {got_ms} do not match pre-registered {list(DEFAULT_LEVELS)}"
            )
            continue
        for level in levels:
            label = f"{orient} m={level.get('m')}"
            if level.get("solver_method") != "cg jacobi":
                failures.append(
                    f"{label}: expected solver_method 'cg jacobi', got {level.get('solver_method')!r}"
                )
            if level.get("identical_output_across_runs") is not True:
                failures.append(
                    f"{label}: missing or failed determinism check (identical_output_across_runs={level.get('identical_output_across_runs')!r})"
                )
            failures.extend(check_level_metrics(level, label=label))
        # Strict monotonicity of errors
        for coarse, fine in zip(levels, levels[1:]):
            for metric in ("l2_u_relative", "energy_error_relative", "l2_stress_relative"):
                if not (fine[metric] < coarse[metric]):
                    failures.append(
                        f"{orient} m={coarse['m']}->{fine['m']}: {metric} did not decrease "
                        f"({coarse[metric]:.3e} -> {fine[metric]:.3e})"
                    )
        # Pre-registered order windows on finest pair (12 -> 16)
        finest = levels[-1]
        for order_key, (lo, hi) in (
            ("order_l2_u", ORDER_U_RANGE),
            ("order_energy", ORDER_ENERGY_RANGE),
            ("order_l2_stress", ORDER_STRESS_RANGE),
        ):
            val = finest.get(order_key)
            if not (isinstance(val, float) and math.isfinite(val) and lo <= val <= hi):
                failures.append(f"{orient}: {order_key} = {val}, expected [{lo}, {hi}]")

    # Direct vs CG comparisons (exact pre-registered direct levels for both orientations)
    seen_direct = {orient: [] for orient in ORIENTATIONS}
    for entry in direct_comparisons:
        orient = entry.get("orientation")
        m_val = entry.get("m")
        label = f"direct_vs_cg {orient} m={m_val}"
        if orient in seen_direct:
            seen_direct[orient].append(m_val)
        else:
            failures.append(f"{label}: unknown orientation")
        dm = entry.get("direct_metrics", {})
        if dm.get("solver_method") != "ldlt rcm":
            failures.append(
                f"{label}: expected direct solver_method 'ldlt rcm', got {dm.get('solver_method')!r}"
            )
        if not (isinstance(dm.get("solver_factor_bytes"), int) and dm.get("solver_factor_bytes") > 0):
            failures.append(f"{label}: missing or non-positive solver_factor_bytes")
        if dm.get("identical_output_across_runs") is not True:
            failures.append(
                f"{label} (direct): missing or failed determinism check (identical_output_across_runs={dm.get('identical_output_across_runs')!r})"
            )
        failures.extend(check_level_metrics(dm, label=f"{label} (direct)"))
        diff = entry.get("diff", {})
        for key in ("l2_u_diff_rel", "energy_diff_rel", "max_nodal_u_diff_rel", "max_stress_diff_rel"):
            val = diff.get(key)
            if not (isinstance(val, float) and math.isfinite(val) and val <= LIMITS["direct_vs_cg"]):
                failures.append(f"{label}: {key} = {val} exceeds {LIMITS['direct_vs_cg']:.1e}")

    for orient in ORIENTATIONS:
        if sorted(seen_direct[orient]) != list(DEFAULT_DIRECT_LEVELS):
            failures.append(
                f"direct_vs_cg {orient}: levels {seen_direct[orient]} do not match pre-registered {list(DEFAULT_DIRECT_LEVELS)}"
            )

    return failures


def run_solver(binary, model, folder, direct=False, threads=1):
    """Run `solid` as a black box. Uses GNU time if available."""
    out = folder / ("out_direct.txt" if direct else "out_cg.txt")
    stats = folder / "time.txt"
    cmd = [str(binary)]
    if direct:
        cmd.append("--direct")
    cmd.append(str(model))
    env = dict(os.environ)
    env["CATORY_THREADS"] = str(threads)

    gnu_time = shutil.which("/usr/bin/time")
    if gnu_time:
        full_cmd = [gnu_time, "-f", "%e %U %S %M", "-o", str(stats), *cmd]
    else:
        full_cmd = cmd

    t0 = time.monotonic()
    with open(out, "w") as stdout:
        done = subprocess.run(full_cmd, stdout=stdout, stderr=subprocess.PIPE, text=True, env=env)
    elapsed = time.monotonic() - t0
    if done.returncode != 0:
        raise RuntimeError(f"solver exit {done.returncode}: {done.stderr.strip()}")
    if gnu_time:
        wall, user, system, rss = stats.read_text().split()
        cost = {
            "wall_s": float(wall),
            "cpu_s": round(float(user) + float(system), 3),
            "peak_rss_MiB": round(int(rss) / 1024.0, 1),
        }
    else:
        cost = {"wall_s": round(elapsed, 3), "cpu_s": None, "peak_rss_MiB": None}
    return out, cost


def measure_level(binary, m, orientation, repeat, direct=False, threads=1):
    mesh = Mesh(m, orientation=orientation)
    with tempfile.TemporaryDirectory(prefix="bending3d_") as tmp:
        folder = Path(tmp)
        model_path = folder / "model.txt"
        with open(model_path, "w") as mf:
            write_model(mesh, mf)
        model_bytes = model_path.stat().st_size
        model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

        runs = []
        digests = set()
        out_path = None
        for _ in range(repeat):
            out_path, cost = run_solver(binary, model_path, folder, direct=direct, threads=threads)
            runs.append(cost)
            digests.add(hashlib.sha256(out_path.read_bytes()).hexdigest())

        with open(model_path) as mf:
            material, nodes, elements, fixed, forces = read_model(mf)
        with open(out_path) as of:
            header, xyz, u, reaction, stress = read_output(of)
        metrics = verify_solution(
            material, nodes, elements, fixed, forces, header, xyz, u, reaction, stress
        )

    identical = (len(digests) == 1) if repeat >= 2 else None
    level = {
        **counts(m),
        "orientation": orientation,
        **metrics,
        "identical_output_across_runs": identical,
        "model_bytes": model_bytes,
        "model_sha256": model_sha,
        "output_sha256": next(iter(digests)) if len(digests) == 1 else None,
    }
    for key in ("wall_s", "cpu_s", "peak_rss_MiB"):
        vals = [r[key] for r in runs if r[key] is not None]
        if vals:
            vals.sort()
            level[key] = {"median": vals[len(vals) // 2], "min": vals[0], "max": vals[-1]}
        else:
            level[key] = None
    return level, nodes, elements, u, stress


def first_line(command):
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


def proc_field(path, name):
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(name):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def source_files():
    files = []
    for pattern in SOURCES:
        found = sorted(
            p.relative_to(REPOSITORY).as_posix()
            for p in REPOSITORY.glob(pattern)
            if p.is_file()
        )
        if not found:
            raise RuntimeError(f"no solver source matches {pattern}")
        files.extend(found)
    return files


def sources_sha256():
    digest = hashlib.sha256()
    for name in source_files():
        content = (REPOSITORY / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def requested_thread_environment(environ=None):
    environ = os.environ if environ is None else environ
    result = {}
    for name in THREAD_VARIABLES:
        text = environ.get(name)
        if text is None:
            result[name] = None
            continue
        match = re.fullmatch(r"[+]?0*([1-9][0-9]{0,3})", text)
        result[name] = int(match[1]) if match and int(match[1]) <= MAX_THREADS else "invalid"
    return result


def environment(binary):
    cores = set()
    try:
        package = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "physical id":
                package = value.strip()
            elif key.strip() == "core id":
                cores.add((package, value.strip()))
    except OSError:
        pass
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    proto_path = HERE / "PROTOCOL.md"
    return {
        "cpu": proc_field("/proc/cpuinfo", "model name"),
        "physical_cores": len(cores) or None,
        "logical_cpus": os.cpu_count(),
        "memory_total": proc_field("/proc/meminfo", "MemTotal"),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "blood": first_line([blood, "--version"]),
        "clang": first_line(["clang", "--version"]),
        "solver_sources": source_files(),
        "solver_sources_sha256": sources_sha256(),
        "solver_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol_sha256": (
            hashlib.sha256(proto_path.read_bytes()).hexdigest() if proto_path.is_file() else None
        ),
        "requested_thread_environment": requested_thread_environment(os.environ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=list(DEFAULT_LEVELS),
        help="mesh refinement levels m (nx=2m, ny=nz=m)",
    )
    parser.add_argument(
        "--direct-levels",
        type=int,
        nargs="+",
        default=list(DEFAULT_DIRECT_LEVELS),
        help="small levels m for CG vs --direct cross-check",
    )
    parser.add_argument(
        "--orientations",
        choices=ORIENTATIONS,
        nargs="+",
        default=list(ORIENTATIONS),
        help="diagonal orientations to run",
    )
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT, help="runs per mesh for determinism/timing")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CATORY_THREADS for solver runs")
    parser.add_argument("--binary", type=Path, default=SOLID_ROOT / "build" / "solid")
    parser.add_argument("--json", type=Path, help="write full JSON report to this path (refuses overwrite unless --overwrite)")
    parser.add_argument("--overwrite", action="store_true", help="allow overwriting an existing --json file")
    parser.add_argument("--write", type=Path, help="write a single model file and stop")
    parser.add_argument("--m", type=int, default=4, help="level m for --write")
    parser.add_argument(
        "--orientation",
        choices=ORIENTATIONS,
        default="kuhn_xyz",
        help="diagonal orientation for --write",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        nargs=2,
        metavar=("MODEL", "OUTPUT"),
        help="verify one model/output pair and print metrics JSON",
    )
    args = parser.parse_args(argv)

    if args.verify:
        metrics = verify_files(args.verify[0], args.verify[1])
        failures = check_level_metrics(metrics, label="verify")
        payload = {"metrics": metrics, "failures": failures, "passed": not failures}
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0 if not failures else 1

    if args.write:
        check_m(args.m)
        mesh = Mesh(args.m, orientation=args.orientation)
        with open(args.write, "w") as out:
            write_model(mesh, out)
        print(json.dumps({**counts(args.m), "orientation": args.orientation}, allow_nan=False), file=sys.stderr)
        return 0

    for m in args.levels:
        check_m(m)
    if sorted(set(args.levels)) != args.levels:
        parser.error("--levels must be strictly increasing")
    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if args.threads < 1 or args.threads > MAX_THREADS:
        parser.error(f"--threads must be in 1..{MAX_THREADS}")
    if args.json and args.json.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing report {args.json} (pass --overwrite)")

    binary = args.binary.resolve()
    if not binary.is_file():
        raise SystemExit(f"solver binary not found: {binary}")

    load_before = os.getloadavg()
    orientations_data = {}
    direct_comparisons = []

    for orient in args.orientations:
        levels_out = []
        cg_cache = {}
        for m in args.levels:
            level, nodes, elements, u_cg, stress_cg = measure_level(
                binary, m, orient, args.repeat, direct=False, threads=args.threads
            )
            levels_out.append(level)
            add_orders(levels_out)
            if m in args.direct_levels:
                cg_cache[m] = (nodes, elements, u_cg, stress_cg)
            print(
                f"{orient} m={m:2d} free_dofs={level['free_dofs']:6d} "
                f"l2_u={level['l2_u_relative']:.3e} "
                f"energy={level['energy_error_relative']:.3e} "
                f"l2_s={level['l2_stress_relative']:.3e} "
                f"res={level['true_relative_residual_rhs']:.2e}",
                file=sys.stderr,
                flush=True,
            )
        orientations_data[orient] = levels_out

        for m in args.direct_levels:
            if m not in cg_cache:
                _, nodes, elements, u_cg, stress_cg = measure_level(
                    binary, m, orient, args.repeat, direct=False, threads=args.threads
                )
            else:
                nodes, elements, u_cg, stress_cg = cg_cache[m]
            direct_level, _, _, u_direct, stress_direct = measure_level(
                binary, m, orient, args.repeat, direct=True, threads=args.threads
            )
            diff = compare_solutions(nodes, elements, u_cg, stress_cg, u_direct, stress_direct)
            direct_comparisons.append(
                {
                    "orientation": orient,
                    "m": m,
                    "direct_metrics": direct_level,
                    "diff": diff,
                }
            )
            print(
                f"{orient} m={m:2d} CG vs --direct: "
                f"l2_u={diff['l2_u_diff_rel']:.2e} "
                f"energy={diff['energy_diff_rel']:.2e} "
                f"max_u={diff['max_nodal_u_diff_rel']:.2e} "
                f"max_s={diff['max_stress_diff_rel']:.2e}",
                file=sys.stderr,
                flush=True,
            )

    failures = verdict(
        orientations_data, direct_comparisons, repeat=args.repeat, threads=args.threads
    )
    report = {
        "case": {
            "gap": "SOLID-LINEAR-T4",
            "name": "3D linear elastic pure bending convergence, T4",
            "length_m": LENGTH,
            "height_m": HEIGHT,
            "width_m": WIDTH,
            "volume_m3": VOLUME,
            "young_Pa": YOUNG,
            "poisson": POISSON,
            "curvature_per_m": CURVATURE,
            "sigma_max_Pa": SIGMA_MAX,
            "moment_z_Nm": MOMENT_Z,
            "exact_strain_energy_J": EXACT_ENERGY,
            "exact_u_l2_sq_m5": EXACT_U_L2_SQ,
            "exact_sigma_l2_sq_Pa2_m3": EXACT_SIGMA_L2_SQ,
            "quadrature": "14-point degree-5 positive-weight symmetric tetrahedral rule",
        },
        "criteria": {
            "orientations": list(ORIENTATIONS),
            "levels": list(DEFAULT_LEVELS),
            "direct_levels": list(DEFAULT_DIRECT_LEVELS),
            "repeat_min": DEFAULT_REPEAT,
            "threads": DEFAULT_THREADS,
            "order_l2_u": list(ORDER_U_RANGE),
            "order_energy": list(ORDER_ENERGY_RANGE),
            "order_l2_stress": list(ORDER_STRESS_RANGE),
            "limits": LIMITS,
        },
        "environment": environment(binary),
        "threads": args.threads,
        "repeat": args.repeat,
        "load_average_before_after": [
            [round(v, 2) for v in load_before],
            [round(v, 2) for v in os.getloadavg()],
        ],
        "orientations": orientations_data,
        "direct_vs_cg": direct_comparisons,
        "failures": failures,
        "passed": not failures,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    print(text, end="")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
