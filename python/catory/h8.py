"""Linear 8-node hexahedral (H8) 3D elasticity, pure Python.

This module provides a self-contained linear elastic finite element solver for
three-dimensional structured and unstructured H8 meshes in the standard VTK
``VTK_HEXAHEDRON = 12`` node ordering.  The formulation is isoparametric with
trilinear shape functions on the reference cube ``[-1, 1]^3`` and 2x2x2 Gauss
integration (weights equal to 1, sum equal to 8).  Assembly, scaled Cholesky
factorisation and centroid stress recovery use only the Python standard
library and never modify the input mesh.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
from pathlib import Path
import xml.etree.ElementTree as ET

from . import _check
from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 360
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_GAUSS_COORD = 1.0 / math.sqrt(3.0)

# VTK_HEXAHEDRON = 12 node ordering in natural coordinates (xi, eta, zeta).
_SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

# 2x2x2 Gauss quadrature on [-1, 1]^3; each weight is 1.0 (sum = 8).
_GAUSS_POINTS = tuple(
    (sx * _GAUSS_COORD, sy * _GAUSS_COORD, sz * _GAUSS_COORD)
    for sx in (-1.0, 1.0)
    for sy in (-1.0, 1.0)
    for sz in (-1.0, 1.0)
)

# 8 corners, centroid, and the 8 Gauss points.
_JACOBIAN_CHECK_POINTS = _SIGNS + ((0.0, 0.0, 0.0),) + _GAUSS_POINTS


@dataclass(frozen=True)
class MeshH8:
    """Conforming 8-node hexahedral mesh using VTK_HEXAHEDRON order.

    Each cell is ``(n0, n1, n2, n3, n4, n5, n6, n7)`` with the bottom face
    ``(n0, n1, n2, n3)`` at local ``zeta = -1`` listed counter-clockwise seen
    from above and the top face ``(n4, n5, n6, n7)`` at ``zeta = +1`` directly
    above it (VTK cell type 12).
    """

    points: tuple[tuple[float, float, float], ...]
    cells: tuple[tuple[int, int, int, int, int, int, int, int], ...]


@dataclass(frozen=True)
class H8Result:
    """Result of a static linear elastic H8 analysis."""

    displacements: tuple[tuple[float, float, float], ...]
    reactions: tuple[tuple[float, float, float], ...]
    element_stresses_Pa: tuple[
        tuple[float, float, float, float, float, float, float], ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    relative_residual: float
    sum_fx_N: float
    sum_fy_N: float
    sum_fz_N: float
    sum_mx_Nm: float
    sum_my_Nm: float
    sum_mz_Nm: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "displacements": [list(row) for row in self.displacements],
            "reactions": [list(row) for row in self.reactions],
            "element_stresses_Pa": [
                list(row) for row in self.element_stresses_Pa],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "relative_residual": self.relative_residual,
            "sum_fx_N": self.sum_fx_N,
            "sum_fy_N": self.sum_fy_N,
            "sum_fz_N": self.sum_fz_N,
            "sum_mx_Nm": self.sum_mx_Nm,
            "sum_my_Nm": self.sum_my_Nm,
            "sum_mz_Nm": self.sum_mz_Nm,
        }

    def write_vtu(self, mesh, path):
        """Write displacements, reactions and centroid stresses as VTK XML.

        Cells use VTK type 12 (VTK_HEXAHEDRON).  Symbolic links on the target
        path or any of its parent directories are refused explicitly.
        """
        if not isinstance(mesh, MeshH8):
            raise ModelError("mesh must be a catory.MeshH8")
        points, cells = _validate_mesh_h8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the H8 result")
        if (len(self.displacements) != self.n_nodes
                or len(self.reactions) != self.n_nodes
                or len(self.element_stresses_Pa) != self.n_elements):
            raise ModelError("H8 result arrays do not match its mesh counts")
        target = Path(path)
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")

        point_data = [
            ("displacement_m", list(self.displacements), ("X", "Y", "Z")),
            ("reaction_N", list(self.reactions), ("X", "Y", "Z")),
        ]
        cell_data = [
            ("stress_Pa",
             [row[:6] for row in self.element_stresses_Pa],
             ("XX", "YY", "ZZ", "XY", "YZ", "ZX")),
            ("von_mises_Pa",
             [(row[6],) for row in self.element_stresses_Pa],
             None),
        ]

        root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                          byte_order="LittleEndian")
        grid = ET.SubElement(root, "UnstructuredGrid")
        piece = ET.SubElement(
            grid, "Piece", NumberOfPoints=str(len(points)),
            NumberOfCells=str(len(cells)))
        for tag, arrays in (("PointData", point_data), ("CellData", cell_data)):
            parent = ET.SubElement(piece, tag)
            for name, rows, components in arrays:
                width = len(rows[0]) if rows else 0
                attributes = {"type": "Float64", "Name": name, "format": "ascii"}
                if width > 1:
                    attributes["NumberOfComponents"] = str(width)
                    for i, component in enumerate(components or ()):
                        attributes[f"ComponentName{i}"] = component
                array = ET.SubElement(parent, "DataArray", attributes)
                array.text = "\n" + "\n".join(
                    " ".join(map(repr, row)) for row in rows) + "\n"
        points_array = ET.SubElement(
            ET.SubElement(piece, "Points"), "DataArray",
            {"type": "Float64", "Name": "points",
             "NumberOfComponents": "3", "format": "ascii"})
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} {z!r}" for x, y, z in points) + "\n"
        cell_arrays = ET.SubElement(piece, "Cells")
        connectivity = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "Int64", "Name": "connectivity", "format": "ascii"})
        connectivity.text = "\n" + "\n".join(
            " ".join(map(str, cell)) for cell in cells) + "\n"
        offsets = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "Int64", "Name": "offsets", "format": "ascii"})
        offsets.text = "\n" + "\n".join(
            str(8 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(12) for _ in cells) + "\n"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _positive_int(value, name):
    try:
        if isinstance(value, (str, bytes, bool)):
            raise TypeError
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if result < 1:
        raise ModelError(f"{name} must be at least 1")
    if result > 1_000_000:
        raise ModelError(f"{name} is too large for a structured H8 mesh")
    return result


def box_h8(lx: float, ly: float, lz: float, nx: int, ny: int, nz: int) -> MeshH8:
    """Build a structured H8 mesh on ``[0, lx] x [0, ly] x [0, lz]``.

    Points are ordered with x fastest, then y, then z.  Each cell follows the
    VTK_HEXAHEDRON = 12 convention with a counter-clockwise bottom face seen
    from above and the matching top face directly above it.
    """
    lx = _check.number(lx, "lx")
    ly = _check.number(ly, "ly")
    lz = _check.number(lz, "lz")
    if not lx > 0.0:
        raise ModelError(f"lx must be greater than zero, got {lx!r}")
    if not ly > 0.0:
        raise ModelError(f"ly must be greater than zero, got {ly!r}")
    if not lz > 0.0:
        raise ModelError(f"lz must be greater than zero, got {lz!r}")
    nx = _positive_int(nx, "nx")
    ny = _positive_int(ny, "ny")
    nz = _positive_int(nz, "nz")

    sx = nx + 1
    sy = ny + 1
    sz = nz + 1
    points = []
    for k in range(sz):
        z = lz * (k / nz)
        for j in range(sy):
            y = ly * (j / ny)
            for i in range(sx):
                x = lx * (i / nx)
                points.append((x, y, z))

    def node(i, j, k):
        return k * (sx * sy) + j * sx + i

    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                cells.append((
                    node(i, j, k),
                    node(i + 1, j, k),
                    node(i + 1, j + 1, k),
                    node(i, j + 1, k),
                    node(i, j, k + 1),
                    node(i + 1, j, k + 1),
                    node(i + 1, j + 1, k + 1),
                    node(i, j + 1, k + 1),
                ))
    return MeshH8(points=tuple(points), cells=tuple(cells))


def _validate_mesh_h8(mesh):
    if not isinstance(mesh, MeshH8):
        raise ModelError("mesh must be a catory.MeshH8")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid MeshH8 storage, rebuild the mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no element")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("H8 points must be (x, y, z) triples")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        z = _check.number(point[2], "coordinate")
        points.append((x, y, z))
    cells = []
    n_points = len(points)
    seen = set()
    for index, cell in enumerate(raw_cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 8:
            raise ModelError(
                f"element {index} must be an 8-node hexahedron")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 8:
            raise ModelError(f"duplicate node in element {index}")
        key = tuple(sorted(nodes))
        if key in seen:
            raise ModelError(f"duplicate element {index}")
        seen.add(key)
        cells.append(nodes)
    return points, cells


def _natural_derivatives(xi, eta, zeta):
    dxi = []
    deta = []
    dzeta = []
    for sx, sy, sz in _SIGNS:
        dxi.append(0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta))
        deta.append(0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta))
        dzeta.append(0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta))
    return dxi, deta, dzeta


def _reference_gradients(points, cell, xi, eta, zeta, element_index):
    dxi, deta, dzeta = _natural_derivatives(xi, eta, zeta)
    xs = [points[node][0] for node in cell]
    ys = [points[node][1] for node in cell]
    zs = [points[node][2] for node in cell]
    try:
        dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(8))
        dx_deta = math.fsum(deta[k] * xs[k] for k in range(8))
        dx_dzeta = math.fsum(dzeta[k] * xs[k] for k in range(8))
        dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(8))
        dy_deta = math.fsum(deta[k] * ys[k] for k in range(8))
        dy_dzeta = math.fsum(dzeta[k] * ys[k] for k in range(8))
        dz_dxi = math.fsum(dxi[k] * zs[k] for k in range(8))
        dz_deta = math.fsum(deta[k] * zs[k] for k in range(8))
        dz_dzeta = math.fsum(dzeta[k] * zs[k] for k in range(8))
    except (ValueError, OverflowError):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian") from None
    jacobian = (
        (dx_dxi, dx_deta, dx_dzeta),
        (dy_dxi, dy_deta, dy_dzeta),
        (dz_dxi, dz_deta, dz_dzeta),
    )
    if not all(math.isfinite(value) for row in jacobian for value in row):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian")
    a, b, c = jacobian[0]
    d, e, f = jacobian[1]
    g, h, i = jacobian[2]
    det = (a * (e * i - f * h)
           - b * (d * i - f * g)
           + c * (d * h - e * g))
    if not math.isfinite(det) or det <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det!r} (degenerate, inverted or concave "
            "H8 hexahedron)")
    inv = 1.0 / det
    inv00 = (e * i - f * h) * inv
    inv01 = (c * h - b * i) * inv
    inv02 = (b * f - c * e) * inv
    inv10 = (f * g - d * i) * inv
    inv11 = (a * i - c * g) * inv
    inv12 = (c * d - a * f) * inv
    inv20 = (d * h - e * g) * inv
    inv21 = (b * g - a * h) * inv
    inv22 = (a * e - b * d) * inv
    if not all(math.isfinite(value) for value in (
            inv00, inv01, inv02, inv10, inv11, inv12,
            inv20, inv21, inv22)):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian inverse")
    dndx = tuple(
        inv00 * dxi[k] + inv10 * deta[k] + inv20 * dzeta[k]
        for k in range(8))
    dndy = tuple(
        inv01 * dxi[k] + inv11 * deta[k] + inv21 * dzeta[k]
        for k in range(8))
    dndz = tuple(
        inv02 * dxi[k] + inv12 * deta[k] + inv22 * dzeta[k]
        for k in range(8))
    if not all(math.isfinite(value) for value in dndx + dndy + dndz):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx, dndy, dndz, det


def _elastic_constants(young, poisson):
    try:
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        c11 = factor * (1.0 - poisson)
        c12 = factor * poisson
        c44 = young / (2.0 * (1.0 + poisson))
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range") from None
    if not all(math.isfinite(value) for value in (c11, c12, c44)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    return c11, c12, c44


def _element_stiffness(points, cell, c11, c12, c44, element_index):
    for xi, eta, zeta in _JACOBIAN_CHECK_POINTS:
        _reference_gradients(points, cell, xi, eta, zeta, element_index)
    stiffness = [[0.0] * 24 for _ in range(24)]
    for xi, eta, zeta in _GAUSS_POINTS:
        dndx, dndy, dndz, det = _reference_gradients(
            points, cell, xi, eta, zeta, element_index)
        b = [[0.0] * 24 for _ in range(6)]
        for k in range(8):
            bxx = 3 * k
            byy = 3 * k + 1
            bzz = 3 * k + 2
            dx = dndx[k]
            dy = dndy[k]
            dz = dndz[k]
            b[0][bxx] = dx
            b[1][byy] = dy
            b[2][bzz] = dz
            b[3][bxx] = dy
            b[3][byy] = dx
            b[4][byy] = dz
            b[4][bzz] = dy
            b[5][bxx] = dz
            b[5][bzz] = dx
        db = [[0.0] * 24 for _ in range(6)]
        for j in range(24):
            b0 = b[0][j]
            b1 = b[1][j]
            b2 = b[2][j]
            db[0][j] = c11 * b0 + c12 * (b1 + b2)
            db[1][j] = c11 * b1 + c12 * (b0 + b2)
            db[2][j] = c11 * b2 + c12 * (b0 + b1)
            db[3][j] = c44 * b[3][j]
            db[4][j] = c44 * b[4][j]
            db[5][j] = c44 * b[5][j]
        scale = det  # Gauss weight is 1.0.
        for i in range(24):
            row = stiffness[i]
            b0, b1, b2, b3, b4, b5 = (b[r][i] for r in range(6))
            if b0 == 0.0 and b1 == 0.0 and b2 == 0.0 and b3 == 0.0 \
                    and b4 == 0.0 and b5 == 0.0:
                continue
            for j in range(24):
                row[j] += scale * (
                    b0 * db[0][j] + b1 * db[1][j] + b2 * db[2][j]
                    + b3 * db[3][j] + b4 * db[4][j] + b5 * db[5][j])
    if not all(math.isfinite(value) for row in stiffness for value in row):
        raise ModelError(
            f"element {element_index} stiffness contains a non-finite entry")
    return stiffness


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y", "z"):
            raise ModelError("axis must be 'x', 'y', 'z', 0, 1 or 2")
        return ("x", "y", "z").index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 'z', 0, 1 or 2 "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y', 'z', 0, 1 or 2 "
            f"({type(raw_axis).__name__})") from None
    if axis not in (0, 1, 2):
        raise ModelError("axis must be 'x', 'y', 'z', 0, 1 or 2")
    return axis


def _dof_from_entry(entry, n_nodes, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _check.index(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis)
    return (node, axis)


def _fixed_dofs_from(fixed_dofs, n_nodes):
    """Normalise prescribed displacements from a mapping or a sequence."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping of (node, axis) to displacement "
            "or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            dof = _dof_from_entry(key, n_nodes, "fixed_dofs")
            prescribed = _check.number(value, "fixed displacement")
            entries.append((dof, prescribed))
    else:
        try:
            items = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping of (node, axis) to displacement "
                "or an iterable of (node, axis) pairs") from None
        entries = [(_dof_from_entry(item, n_nodes, "fixed_dofs"), 0.0)
                   for item in items]
    fixed = {}
    for dof, value in entries:
        fixed[dof] = value
    return fixed


def _nodal_forces(raw_forces, n_nodes):
    if raw_forces is None:
        return [0.0] * (3 * n_nodes)
    if (isinstance(raw_forces, (str, bytes, bytearray))
            or not isinstance(raw_forces, Mapping)):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values "
            "or None")
    terms = {}
    for key, value in raw_forces.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        force = _check.number(value, "nodal_forces")
        terms.setdefault(dof, []).append(force)
    forces = [0.0] * (3 * n_nodes)
    for (node, axis), values in terms.items():
        try:
            total = math.fsum(values)
        except (OverflowError, ValueError):
            raise ModelError(
                "summed nodal force outside the finite floating-point range") from None
        if not math.isfinite(total):
            raise ModelError(
                "summed nodal force outside the finite floating-point range")
        forces[3 * node + axis] = total
    return forces


def _cholesky(matrix, label):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = matrix[i]
        lower_i = lower[i]
        for j in range(i + 1):
            lower_j = lower[j]
            value = row_i[j]
            for k in range(j):
                value -= lower_i[k] * lower_j[k]
            if i == j:
                if not math.isfinite(value) or not value > 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot {value!r} at DOF {i}); a mechanism or "
                        "unconstrained rigid-body mode is present, check fixed_dofs")
                lower_i[j] = math.sqrt(value)
            else:
                lower_i[j] = value / lower_j[j]
    return lower


def _solve_lower(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        row = lower[i]
        value = vector[i]
        for k in range(i):
            value -= row[k] * result[k]
        result[i] = value / row[i]
    return result


def _solve_upper_transpose(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, n):
            value -= lower[k][i] * result[k]
        result[i] = value / lower[i][i]
    return result


def _solve_cholesky(lower, vector):
    return _solve_upper_transpose(lower, _solve_lower(lower, vector))


def _matvec(matrix, vector):
    out = []
    for row in matrix:
        try:
            value = math.fsum(a * b for a, b in zip(row, vector))
        except (ValueError, OverflowError):
            raise SolveFailed("matrix-vector product overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed("matrix-vector product is not finite")
        out.append(value)
    return out


def _norm(vector):
    if not vector:
        return 0.0
    return math.hypot(*vector)


def _scaled_relative_residual(ku, rhs):
    max_ku = max((abs(v) for v in ku), default=0.0)
    max_rhs = max((abs(v) for v in rhs), default=0.0)
    if not math.isfinite(max_ku) or not math.isfinite(max_rhs):
        return math.inf
    s = max(max_ku, max_rhs)
    if s == 0.0:
        return 0.0
    ku_s = [v / s for v in ku]
    rhs_s = [v / s for v in rhs]
    denom = _norm(ku_s) + _norm(rhs_s)
    if denom == 0.0 or not math.isfinite(denom):
        return math.inf
    return _norm([a - b for a, b in zip(ku_s, rhs_s)]) / denom


def _check_rigid_body_constraints(points, cells, fixed):
    """Verify every connected component suppresses all 6 3D rigid-body modes."""
    n_nodes = len(points)
    adj = [set() for _ in range(n_nodes)]
    for cell in cells:
        for a in cell:
            for b in cell:
                if a != b:
                    adj[a].add(b)
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start] or not adj[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adj[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        cx = math.fsum(points[n][0] for n in component) / len(component)
        cy = math.fsum(points[n][1] for n in component) / len(component)
        cz = math.fsum(points[n][2] for n in component) / len(component)
        scale = max(
            max(abs(points[n][0] - cx), abs(points[n][1] - cy),
                abs(points[n][2] - cz))
            for n in component)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError(
                "connected component has degenerate coordinates")
        rows = []
        for node in component:
            dx = (points[node][0] - cx) / scale
            dy = (points[node][1] - cy) / scale
            dz = (points[node][2] - cz) / scale
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, 0.0, 0.0, dz, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, 0.0, -dz, 0.0, dx])
            if (node, 2) in fixed:
                rows.append([0.0, 0.0, 1.0, dy, -dx, 0.0])
        if len(rows) < 6:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(6):
            pivot_row = max(range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= 1e-10:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_p = 1.0 / pivot
            prow = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_p
                if factor != 0.0:
                    for c in range(col, 6):
                        rows[r][c] -= factor * prow[c]
            rank += 1
            if rank == 6:
                break
        if rank < 6:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


def _von_mises(sxx, syy, szz, sxy, syz, szx):
    scale = max(abs(sxx), abs(syy), abs(szz),
                abs(sxy), abs(syz), abs(szx))
    if not math.isfinite(scale):
        return math.inf
    if scale == 0.0:
        return 0.0
    a = sxx / scale
    b = syy / scale
    c = szz / scale
    txy = sxy / scale
    tyz = syz / scale
    tzx = szx / scale
    return scale * math.sqrt(
        0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2)
        + 3.0 * (txy * txy + tyz * tyz + tzx * tzx))


def solve_h8(
        mesh: MeshH8,
        *,
        young_Pa: float,
        poisson: float,
        fixed_dofs=(),
        nodal_forces=None,
) -> H8Result:
    """Solve a 3D linear elastic H8 problem.

    Prescribed displacements with non-zero values are supported through a
    mapping ``fixed_dofs={(node, axis): value}``; a plain iterable of
    ``(node, axis)`` pairs imposes homogeneous supports.  The dense scaled
    Cholesky solver accepts at most 360 free DOFs.
    """
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError(f"young_Pa must be greater than zero, got {young!r}")
    nu = _check.number(poisson, "poisson")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            f"poisson is too close to the singular limits -1 or 0.5, got {nu!r}")
    c11, c12, c44 = _elastic_constants(young, nu)

    points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)
    external = _nodal_forces(nodal_forces, n_nodes)

    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("static H8 analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python H8 solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    rhs = [0.0] * n_free
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            index = free_map[3 * node + axis]
            if index >= 0:
                rhs[index] = external[3 * node + axis]

    elements = []
    for element_index, cell in enumerate(cells):
        ke = _element_stiffness(
            points, cell, c11, c12, c44, element_index)
        elements.append((cell, ke))
        local_dofs = []
        for node in cell:
            local_dofs.append(3 * node)
            local_dofs.append(3 * node + 1)
            local_dofs.append(3 * node + 2)
        local_free = [free_map[dof] for dof in local_dofs]
        for i in range(24):
            gi = local_free[i]
            if gi < 0:
                continue
            row = stiffness[gi]
            ke_i = ke[i]
            for j in range(24):
                gj = local_free[j]
                if gj >= 0:
                    row[gj] += ke_i[j]
                else:
                    prescribed = fixed[(local_dofs[j] // 3,
                                       local_dofs[j] % 3)]
                    if prescribed != 0.0:
                        rhs[gi] -= ke_i[j] * prescribed

    if (not all(math.isfinite(value) for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise ModelError(
            "assembled stiffness matrix or load vector has a non-finite entry")

    _check_rigid_body_constraints(points, cells, fixed)
    k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    stiffness_scaled = [[value / k_scale for value in row] for row in stiffness]
    lower_scaled = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
    if min(lower_scaled[i][i] * lower_scaled[i][i]
           for i in range(n_free)) <= 1e-14:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    rhs_scaled = [value / k_scale for value in rhs]
    u_free = _solve_cholesky(lower_scaled, rhs_scaled)
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    def free_relative_residual(solution):
        ku = _matvec(stiffness, solution)
        residual_block = [b - a for a, b in zip(ku, rhs)]
        value = _scaled_relative_residual(ku, rhs)
        return value, ku, residual_block

    relative_residual, k_u, residual_vector = free_relative_residual(u_free)
    if (math.isfinite(relative_residual) and 1e-13 < relative_residual <= 0.1
            and all(math.isfinite(value) for value in u_free)):
        scaled_residual = [value / k_scale for value in residual_vector]
        correction = _solve_cholesky(lower_scaled, scaled_residual)
        candidate = [u + d for u, d in zip(u_free, correction)]
        if all(math.isfinite(value) for value in candidate):
            refined_residual, refined_ku, refined_vector = free_relative_residual(
                candidate)
            if (math.isfinite(refined_residual)
                    and refined_residual < relative_residual):
                u_free = candidate
                relative_residual = refined_residual
                k_u = refined_ku
                residual_vector = refined_vector
    if not math.isfinite(relative_residual) or relative_residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"relative residual {relative_residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    full_u = [0.0] * (3 * n_nodes)
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            dof = 3 * node + axis
            index = free_map[dof]
            if index >= 0:
                full_u[dof] = u_free[index]
            else:
                full_u[dof] = fixed[(node, axis)]

    internal = [0.0] * (3 * n_nodes)
    for cell, ke in elements:
        local_u = [full_u[3 * node + axis]
                   for node in cell for axis in (0, 1, 2)]
        local_force = _matvec(ke, local_u)
        for k, node in enumerate(cell):
            internal[3 * node] += local_force[3 * k]
            internal[3 * node + 1] += local_force[3 * k + 1]
            internal[3 * node + 2] += local_force[3 * k + 2]

    displacements = []
    reactions = []
    for node in range(n_nodes):
        ux, uy, uz = (full_u[3 * node], full_u[3 * node + 1],
                      full_u[3 * node + 2])
        rx = internal[3 * node] - external[3 * node]
        ry = internal[3 * node + 1] - external[3 * node + 1]
        rz = internal[3 * node + 2] - external[3 * node + 2]
        if not all(math.isfinite(value)
                   for value in (ux, uy, uz, rx, ry, rz)):
            raise SolveFailed("non-finite nodal displacement or reaction")
        displacements.append((ux, uy, uz))
        reactions.append((rx, ry, rz))

    element_stresses = []
    for element_index, (cell, _) in enumerate(elements):
        dndx, dndy, dndz, _ = _reference_gradients(
            points, cell, 0.0, 0.0, 0.0, element_index)
        ux = [full_u[3 * node] for node in cell]
        uy = [full_u[3 * node + 1] for node in cell]
        uz = [full_u[3 * node + 2] for node in cell]
        try:
            exx = math.fsum(dndx[k] * ux[k] for k in range(8))
            eyy = math.fsum(dndy[k] * uy[k] for k in range(8))
            ezz = math.fsum(dndz[k] * uz[k] for k in range(8))
            gamma_xy = math.fsum(
                dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(8))
            gamma_yz = math.fsum(
                dndz[k] * uy[k] + dndy[k] * uz[k] for k in range(8))
            gamma_zx = math.fsum(
                dndx[k] * uz[k] + dndz[k] * ux[k] for k in range(8))
        except (OverflowError, ValueError):
            raise SolveFailed("element strain calculation overflowed f64") from None
        sxx = c11 * exx + c12 * (eyy + ezz)
        syy = c11 * eyy + c12 * (exx + ezz)
        szz = c11 * ezz + c12 * (exx + eyy)
        sxy = c44 * gamma_xy
        syz = c44 * gamma_yz
        szx = c44 * gamma_zx
        von_mises = _von_mises(sxx, syy, szz, sxy, syz, szx)
        if not all(math.isfinite(value)
                   for value in (sxx, syy, szz, sxy, syz, szx, von_mises)):
            raise SolveFailed("non-finite element stress")
        element_stresses.append(
            (sxx, syy, szz, sxy, syz, szx, von_mises))

    fx_terms = []
    fy_terms = []
    fz_terms = []
    mx_terms = []
    my_terms = []
    mz_terms = []
    try:
        for node, (x, y, z) in enumerate(points):
            fx = internal[3 * node]
            fy = internal[3 * node + 1]
            fz = internal[3 * node + 2]
            fx_terms.append(fx)
            fy_terms.append(fy)
            fz_terms.append(fz)
            mx_terms.append(y * fz - z * fy)
            my_terms.append(z * fx - x * fz)
            mz_terms.append(x * fy - y * fx)
        sum_fx = math.fsum(fx_terms)
        sum_fy = math.fsum(fy_terms)
        sum_fz = math.fsum(fz_terms)
        sum_mx = math.fsum(mx_terms)
        sum_my = math.fsum(my_terms)
        sum_mz = math.fsum(mz_terms)
        force_scale = math.fsum(
            abs(internal[3 * node])
            + abs(internal[3 * node + 1])
            + abs(internal[3 * node + 2])
            for node in range(n_nodes))
        moment_scale = math.fsum(
            abs(y * fz) + abs(z * fy)
            + abs(z * fx) + abs(x * fz)
            + abs(x * fy) + abs(y * fx)
            for (x, y, z), fx, fy, fz in (
                (points[node], internal[3 * node],
                 internal[3 * node + 1], internal[3 * node + 2])
                for node in range(n_nodes)))
        char_length = max(
            (max(abs(x), abs(y), abs(z)) for x, y, z in points),
            default=1.0)
        moment_scale = max(moment_scale, force_scale * char_length)
    except (OverflowError, ValueError):
        raise SolveFailed(
            "global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value) for value in (
            sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz,
            force_scale, moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    force_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
    moment_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)
    if (abs(sum_fx) > force_tolerance
            or abs(sum_fy) > force_tolerance
            or abs(sum_fz) > force_tolerance
            or abs(sum_mx) > moment_tolerance
            or abs(sum_my) > moment_tolerance
            or abs(sum_mz) > moment_tolerance):
        raise SolveFailed("global equilibrium check failed")

    return H8Result(
        displacements=tuple(displacements),
        reactions=tuple(reactions),
        element_stresses_Pa=tuple(element_stresses),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        relative_residual=relative_residual,
        sum_fx_N=sum_fx,
        sum_fy_N=sum_fy,
        sum_fz_N=sum_fz,
        sum_mx_Nm=sum_mx,
        sum_my_Nm=sum_my,
        sum_mz_Nm=sum_mz,
    )
