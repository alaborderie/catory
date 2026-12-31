"""Quadratic 10-node tetrahedron (T10) linear elasticity solver.

The module is a pure-standard-library dense solver for small three-dimensional
quadratic tetrahedral meshes.  It implements the exact isoparametric T10
formulation (VTK_QUADRATIC_TETRA = 24) integrated with the four-point interior
Hammer-Stroud rule that is exact for quadratic polynomials.  The stiffness is
assembled directly into the free degrees of freedom, solved by Cholesky
factorisation (including support for non-zero prescribed displacements), and
verified a posteriori for residual and global six-component equilibrium.

Like the other dense Python solvers, the implementation is deliberately
limited to 360 free degrees of freedom and never modifies the input mesh,
constraints or force mappings.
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
from .mesh import Mesh

DENSE_DOF_LIMIT = 360
VTK_QUADRATIC_TETRA = 24

_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_AXIS_NAMES = {"x": 0, "y": 1, "z": 2}
_EDGE_PAIRS = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_DL_DXI = (-1.0, 1.0, 0.0, 0.0)
_DL_DETA = (-1.0, 0.0, 1.0, 0.0)
_DL_DZETA = (-1.0, 0.0, 0.0, 1.0)

_SQRT5 = math.sqrt(5.0)
_A = (5.0 + 3.0 * _SQRT5) / 20.0
_B = (5.0 - _SQRT5) / 20.0
# Barycentric coordinates (L0, L1, L2, L3), weight 1/24 each.
_GAUSS_POINTS = (
    ((_A, _B, _B, _B), 1.0 / 24.0),
    ((_B, _A, _B, _B), 1.0 / 24.0),
    ((_B, _B, _A, _B), 1.0 / 24.0),
    ((_B, _B, _B, _A), 1.0 / 24.0),
)
_CENTROID = (0.25, 0.25, 0.25, 0.25)


@dataclass(frozen=True)
class MeshT10:
    """Conforming 3D quadratic tetrahedral mesh.

    `cells` follow the VTK_QUADRATIC_TETRA convention:
    `(n0, n1, n2, n3, m01, m12, m20, m03, m13, m23)` where each `m_ij`
    labels the midpoint of the edge `(n_i, n_j)`.
    """

    points: tuple[tuple[float, float, float], ...]
    cells: tuple[
        tuple[int, int, int, int, int, int, int, int, int, int], ...
    ]


@dataclass(frozen=True)
class T10Result:
    """Result of a linear elastic T10 solve."""

    displacements: tuple[tuple[float, float, float], ...]
    reactions: tuple[tuple[float, float, float], ...]
    element_stresses_Pa: tuple[
        tuple[float, float, float, float, float, float, float], ...
    ]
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
        """Writes the quadratic grid and solution as VTK XML ASCII."""
        if not isinstance(mesh, MeshT10):
            raise ModelError("mesh must be a catory.t10.MeshT10")
        points, cells = _validate_t10_mesh(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the T10 result")
        if (len(self.displacements) != self.n_nodes
                or len(self.reactions) != self.n_nodes
                or len(self.element_stresses_Pa) != self.n_elements):
            raise ModelError("result field length does not match the mesh")
        for name, rows, width in (
                ("displacements", self.displacements, 3),
                ("reactions", self.reactions, 3),
                ("element_stresses_Pa", self.element_stresses_Pa, 7)):
            for row in rows:
                if not isinstance(row, (tuple, list)) or len(row) != width:
                    raise ModelError(f"invalid {name} row")
                if any(not _finite(value) for value in row):
                    raise ModelError(f"non-finite {name} value")
        for name in ("relative_residual", "sum_fx_N", "sum_fy_N",
                     "sum_fz_N", "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            if not _finite(getattr(self, name)):
                raise ModelError(f"non-finite {name}")
        target = Path(path)
        if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")

        root = ET.Element(
            "VTKFile", type="UnstructuredGrid", version="0.1",
            byte_order="LittleEndian")
        grid = ET.SubElement(root, "UnstructuredGrid")
        fields = ET.SubElement(grid, "FieldData")
        for name, value in (
                ("n_nodes", float(self.n_nodes)),
                ("n_elements", float(self.n_elements)),
                ("n_free_dofs", float(self.n_free_dofs)),
                ("relative_residual", self.relative_residual),
                ("sum_fx_N", self.sum_fx_N),
                ("sum_fy_N", self.sum_fy_N),
                ("sum_fz_N", self.sum_fz_N),
                ("sum_mx_Nm", self.sum_mx_Nm),
                ("sum_my_Nm", self.sum_my_Nm),
                ("sum_mz_Nm", self.sum_mz_Nm)):
            array = ET.SubElement(
                fields, "DataArray", type="Float64", Name=name,
                NumberOfTuples="1", format="ascii")
            array.text = repr(float(value))
        piece = ET.SubElement(
            grid, "Piece", NumberOfPoints=str(self.n_nodes),
            NumberOfCells=str(self.n_elements))
        point_data = ET.SubElement(piece, "PointData")
        _array(point_data, "Float64", "displacement_m", self.displacements,
               ("X", "Y", "Z"))
        _array(point_data, "Float64", "reaction_N", self.reactions,
               ("X", "Y", "Z"))
        cell_data = ET.SubElement(piece, "CellData")
        _array(cell_data, "Float64", "stress_Pa",
               [row[:6] for row in self.element_stresses_Pa],
               ("XX", "YY", "ZZ", "XY", "YZ", "XZ"))
        _array(cell_data, "Float64", "von_mises_Pa",
               [(row[6],) for row in self.element_stresses_Pa])
        _array(ET.SubElement(piece, "Points"), "Float64", "points", points)
        cell_arrays = ET.SubElement(piece, "Cells")
        _array(cell_arrays, "Int64", "connectivity", cells)
        _array(cell_arrays, "Int64", "offsets",
               [(10 * (index + 1),) for index in range(len(cells))])
        _array(cell_arrays, "UInt8", "types",
               [(VTK_QUADRATIC_TETRA,)] * len(cells))
        ET.ElementTree(root).write(target, encoding="utf-8", xml_declaration=True)


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _array(parent, kind, name, rows, components=None):
    width = len(rows[0]) if rows else 0
    attributes = {"type": kind, "Name": name, "format": "ascii"}
    if width > 1 and name != "connectivity":
        attributes["NumberOfComponents"] = str(width)
        for index, component in enumerate(components or ()):
            attributes[f"ComponentName{index}"] = component
    data = ET.SubElement(parent, "DataArray", attributes)
    data.text = (
        "\n" + "\n".join(" ".join(map(repr, row)) for row in rows) + "\n")


def _node_index(raw, count, name):
    if isinstance(raw, bool):
        raise ModelError(f"{name} node index must be an integer (bool)")
    try:
        index = operator.index(raw)
    except TypeError:
        raise ModelError(
            f"{name} node index must be an integer ({type(raw).__name__})"
        ) from None
    if not 0 <= index < count:
        raise ModelError(
            f"{name} node index is out of range 0..{count - 1}")
    return int(index)


def _axis_index(raw, name):
    if isinstance(raw, str):
        if raw in _AXIS_NAMES:
            return _AXIS_NAMES[raw]
        raise ModelError(f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2")
    if isinstance(raw, bool):
        raise ModelError(f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2 (bool)")
    try:
        axis = operator.index(raw)
    except TypeError:
        raise ModelError(
            f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2 "
            f"({type(raw).__name__})") from None
    if axis not in (0, 1, 2):
        raise ModelError(f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2")
    return int(axis)


def _dof_key(entry, n_nodes, name):
    if (isinstance(entry, (str, bytes, bytearray))
            or not isinstance(entry, (tuple, list)) or len(entry) != 2):
        raise ModelError(f"{name} entries must be (node, axis) pairs")
    raw_node, raw_axis = entry
    return (_node_index(raw_node, n_nodes, name),
            _axis_index(raw_axis, name))


def _validate_t4_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 3:
        raise ModelError("t4_to_t10 requires a 3D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("t4_to_t10 requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("t4_to_t10 requires 3D points")
        clean_points.append((
            _check.number(point[0], "coordinate"),
            _check.number(point[1], "coordinate"),
            _check.number(point[2], "coordinate"),
        ))
    clean_cells = []
    count = len(clean_points)
    for index, cell in enumerate(cells):
        if (isinstance(cell, (str, bytes, bytearray))
                or not isinstance(cell, (tuple, list)) or len(cell) != 4):
            raise ModelError(
                f"element {index} must be a tetrahedron with 4 nodes")
        nodes = tuple(_node_index(node, count, "element") for node in cell)
        if len(set(nodes)) != 4:
            raise ModelError(f"duplicate node in element {index}")
        p0, p1, p2, p3 = (clean_points[n] for n in nodes)
        ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx, cy, cz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
        det6 = (ax * (by * cz - bz * cy)
                - ay * (bx * cz - bz * cx)
                + az * (bx * cy - by * cx))
        if not math.isfinite(det6) or det6 == 0.0:
            raise ModelError(
                f"element {index} has zero or non-finite volume (coplanar vertices)")
        clean_cells.append(nodes)
    return clean_points, clean_cells


def t4_to_t10(mesh: Mesh) -> MeshT10:
    """Promotes a 3D T4 mesh to a conforming T10 mesh.

    Original vertices keep their indices and every shared T4 edge gets one
    deterministic midpoint node, created in first-encounter order.
    """
    original_points, cells = _validate_t4_mesh(mesh)
    points = list(original_points)
    midpoints = {}
    promoted = []
    for cell in cells:
        column = list(cell)
        for i, j in _EDGE_PAIRS:
            first, second = cell[i], cell[j]
            key = (first, second) if first < second else (second, first)
            index = midpoints.get(key)
            if index is None:
                p, q = points[first], points[second]
                try:
                    midpoint = (
                        0.5 * p[0] + 0.5 * q[0],
                        0.5 * p[1] + 0.5 * q[1],
                        0.5 * p[2] + 0.5 * q[2],
                    )
                except OverflowError:
                    raise ModelError(
                        "edge midpoint is outside the finite range") from None
                if any(not math.isfinite(value) for value in midpoint):
                    raise ModelError(
                        "edge midpoint is outside the finite range")
                index = len(points)
                points.append(midpoint)
                midpoints[key] = index
            column.append(index)
        promoted.append(tuple(column))
    return MeshT10(points=tuple(points), cells=tuple(promoted))


def _validate_t10_mesh(mesh):
    if not isinstance(mesh, MeshT10):
        raise ModelError("mesh must be a catory.t10.MeshT10")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the MeshT10") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("T10 analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("T10 analysis requires 3D points")
        clean_points.append((
            _check.number(point[0], "coordinate"),
            _check.number(point[1], "coordinate"),
            _check.number(point[2], "coordinate"),
        ))
    count = len(clean_points)
    clean_cells = []
    for index, cell in enumerate(cells):
        if (isinstance(cell, (str, bytes, bytearray))
                or not isinstance(cell, (tuple, list)) or len(cell) != 10):
            raise ModelError(
                f"element {index} must be a quadratic tetrahedron with 10 nodes")
        nodes = tuple(_node_index(node, count, "element") for node in cell)
        if len(set(nodes)) != 10:
            raise ModelError(f"duplicate node in element {index}")
        clean_cells.append(nodes)
    return clean_points, clean_cells


def _fixed_displacements(fixed_dofs, n_nodes):
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    fixed = {}
    if isinstance(fixed_dofs, Mapping):
        for key, value in fixed_dofs.items():
            node, axis = _dof_key(key, n_nodes, "fixed_dofs")
            fixed[(node, axis)] = _check.number(
                value, "fixed displacement")
        return fixed
    try:
        entries = list(fixed_dofs)
    except TypeError:
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of "
            "(node, axis) pairs") from None
    for entry in entries:
        node, axis = _dof_key(entry, n_nodes, "fixed_dofs")
        fixed[(node, axis)] = 0.0
    return fixed


def _nodal_forces(nodal_forces, n_nodes):
    forces = [0.0] * (3 * n_nodes)
    if nodal_forces is None:
        return forces
    if not isinstance(nodal_forces, Mapping):
        raise ModelError("nodal_forces must be a mapping or None")
    for key, value in nodal_forces.items():
        node, axis = _dof_key(key, n_nodes, "nodal_forces")
        forces[3 * node + axis] = _check.number(value, "nodal force")
    return forces


def _shape_functions(L0, L1, L2, L3):
    L = (L0, L1, L2, L3)
    values = [0.0] * 10
    dxi = [0.0] * 10
    deta = [0.0] * 10
    dzeta = [0.0] * 10
    for index in range(4):
        value = L[index]
        values[index] = value * (2.0 * value - 1.0)
        derivative = 4.0 * value - 1.0
        dxi[index] = derivative * _DL_DXI[index]
        deta[index] = derivative * _DL_DETA[index]
        dzeta[index] = derivative * _DL_DZETA[index]
    for offset, (i, j) in enumerate(_EDGE_PAIRS):
        node = 4 + offset
        li, lj = L[i], L[j]
        values[node] = 4.0 * li * lj
        dxi[node] = 4.0 * (lj * _DL_DXI[i] + li * _DL_DXI[j])
        deta[node] = 4.0 * (lj * _DL_DETA[i] + li * _DL_DETA[j])
        dzeta[node] = 4.0 * (lj * _DL_DZETA[i] + li * _DL_DZETA[j])
    return (tuple(values), tuple(dxi), tuple(deta), tuple(dzeta))


def _element_transform(coords, barycentric, index):
    _, dxi, deta, dzeta = _shape_functions(*barycentric)
    try:
        j00 = math.fsum(dxi[a] * coords[a][0] for a in range(10))
        j01 = math.fsum(deta[a] * coords[a][0] for a in range(10))
        j02 = math.fsum(dzeta[a] * coords[a][0] for a in range(10))
        j10 = math.fsum(dxi[a] * coords[a][1] for a in range(10))
        j11 = math.fsum(deta[a] * coords[a][1] for a in range(10))
        j12 = math.fsum(dzeta[a] * coords[a][1] for a in range(10))
        j20 = math.fsum(dxi[a] * coords[a][2] for a in range(10))
        j21 = math.fsum(deta[a] * coords[a][2] for a in range(10))
        j22 = math.fsum(dzeta[a] * coords[a][2] for a in range(10))
    except (OverflowError, ValueError):
        raise ModelError(
            f"element {index} has a non-finite Jacobian") from None
    if not all(math.isfinite(value) for value in (
            j00, j01, j02, j10, j11, j12, j20, j21, j22)):
        raise ModelError(f"element {index} has a non-finite Jacobian")
    det = (j00 * (j11 * j22 - j12 * j21)
           - j01 * (j10 * j22 - j12 * j20)
           + j02 * (j10 * j21 - j11 * j20))
    if not math.isfinite(det):
        raise ModelError(f"element {index} has a non-finite Jacobian")
    if not det > 0.0:
        raise ModelError(
            f"element {index} has a non-positive or degenerate Jacobian "
            f"determinant")
    try:
        inv00 = (j11 * j22 - j12 * j21) / det
        inv01 = (j02 * j21 - j01 * j22) / det
        inv02 = (j01 * j12 - j02 * j11) / det
        inv10 = (j12 * j20 - j10 * j22) / det
        inv11 = (j00 * j22 - j02 * j20) / det
        inv12 = (j02 * j10 - j00 * j12) / det
        inv20 = (j10 * j21 - j11 * j20) / det
        inv21 = (j01 * j20 - j00 * j21) / det
        inv22 = (j00 * j11 - j01 * j10) / det
    except OverflowError:
        raise ModelError(
            f"element {index} has a non-finite Jacobian inverse") from None
    inverse = ((inv00, inv01, inv02),
               (inv10, inv11, inv12),
               (inv20, inv21, inv22))
    if not all(math.isfinite(value) for row in inverse for value in row):
        raise ModelError(
            f"element {index} has a non-finite Jacobian inverse")
    gradients = []
    for a in range(10):
        q0, q1, q2 = dxi[a], deta[a], dzeta[a]
        # g = J^{-T} q: g_c = sum_a J^{-1}_{a,c} q_a.
        gx = inverse[0][0] * q0 + inverse[1][0] * q1 + inverse[2][0] * q2
        gy = inverse[0][1] * q0 + inverse[1][1] * q1 + inverse[2][1] * q2
        gz = inverse[0][2] * q0 + inverse[1][2] * q1 + inverse[2][2] * q2
        if not all(math.isfinite(value) for value in (gx, gy, gz)):
            raise ModelError(
                f"element {index} has non-finite shape-function gradients")
        gradients.append((gx, gy, gz))
    return det, tuple(gradients)


_JACOBIAN_CHECK_BARYCENTRIC = (
    (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0, 0.0), (0.0, 0.5, 0.5, 0.0), (0.5, 0.0, 0.5, 0.0),
    (0.5, 0.0, 0.0, 0.5), (0.0, 0.5, 0.0, 0.5), (0.0, 0.0, 0.5, 0.5),
    (0.25, 0.25, 0.25, 0.25),
)


def _element_stiffness(points, nodes, index, lam, mu):
    coords = tuple(points[node] for node in nodes)
    for barycentric in _JACOBIAN_CHECK_BARYCENTRIC:
        _element_transform(coords, barycentric, index)
    stiffness = [[0.0] * 30 for _ in range(30)]
    for barycentric, weight in _GAUSS_POINTS:
        det, gradients = _element_transform(coords, barycentric, index)
        factor = weight * det
        if not math.isfinite(factor) or not factor > 0.0:
            raise ModelError(
                f"element {index} has a non-finite integration weight")
        dots = [[0.0] * 10 for _ in range(10)]
        for a in range(10):
            ga = gradients[a]
            for b in range(a, 10):
                gb = gradients[b]
                value = ga[0] * gb[0] + ga[1] * gb[1] + ga[2] * gb[2]
                if not math.isfinite(value):
                    raise ModelError(
                        f"element {index} stiffness is outside the finite range")
                dots[a][b] = value
                dots[b][a] = value
        for a in range(10):
            ga = gradients[a]
            for b in range(10):
                gb = gradients[b]
                dot = dots[a][b]
                for axis_a in range(3):
                    row = stiffness[3 * a + axis_a]
                    for axis_b in range(3):
                        value = (lam * ga[axis_a] * gb[axis_b]
                                 + mu * ga[axis_b] * gb[axis_a])
                        if axis_a == axis_b:
                            value += mu * dot
                        contribution = factor * value
                        if not math.isfinite(contribution):
                            raise ModelError(
                                f"element {index} stiffness is outside the "
                                "finite range")
                        row[3 * b + axis_b] += contribution
    for row in stiffness:
        if any(not math.isfinite(value) for value in row):
            raise ModelError(
                f"element {index} stiffness is outside the finite range")
    for i in range(30):
        for j in range(i + 1, 30):
            value = 0.5 * (stiffness[i][j] + stiffness[j][i])
            stiffness[i][j] = value
            stiffness[j][i] = value
    return stiffness


def _elastic_constants(young, poisson):
    try:
        lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        mu = young / (2.0 * (1.0 + poisson))
        c11 = lam + 2.0 * mu
    except OverflowError:
        raise ModelError("elastic constants are outside the finite f64 range") from None
    if not all(math.isfinite(value) for value in (lam, mu, c11)):
        raise ModelError("elastic constants are outside the finite f64 range")
    return lam, mu, c11


def _cholesky(matrix, label):
    n = len(matrix)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li = L[i]
        row_i = matrix[i]
        for j in range(i + 1):
            Lj = L[j]
            s = row_i[j]
            for k in range(j):
                s -= Li[k] * Lj[k]
            if i == j:
                if not math.isfinite(s) or not s > 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); a mechanism or unconstrained "
                        "rigid-body mode is present, check fixed_dofs")
                Li[j] = math.sqrt(s)
            else:
                Li[j] = s / Lj[j]
    return L


def _solve_lower(L, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        s = vector[i]
        Li = L[i]
        for k in range(i):
            s -= Li[k] * result[k]
        result[i] = s / Li[i]
    return result


def _solve_upper_transpose(L, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = vector[i]
        for k in range(i + 1, n):
            s -= L[k][i] * result[k]
        result[i] = s / L[i][i]
    return result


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


def _dot(a, b):
    try:
        value = math.fsum(x * y for x, y in zip(a, b))
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


def _dot_accurate(a, b):
    """Compensated dot product used for nodal internal-force resultants."""
    splitter = 134217729.0  # 2**27 + 1 (Dekker split)
    terms = []
    for x, y in zip(a, b):
        try:
            product = x * y
        except OverflowError:
            raise SolveFailed("dot product overflowed f64") from None
        if not math.isfinite(product):
            raise SolveFailed("dot product is not finite")
        if abs(x) > 1.0e290 or abs(y) > 1.0e290:
            terms.append(product)
            continue
        try:
            cx = splitter * x
            x_hi = cx - (cx - x)
            x_lo = x - x_hi
            cy = splitter * y
            y_hi = cy - (cy - y)
            y_lo = y - y_hi
            error = ((x_hi * y_hi - product)
                     + x_hi * y_lo + x_lo * y_hi) + x_lo * y_lo
        except OverflowError:
            raise SolveFailed("dot product overflowed f64") from None
        if not math.isfinite(error):
            raise SolveFailed("dot product is not finite")
        terms.append(product)
        terms.append(error)
    try:
        value = math.fsum(terms)
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


def _norm(vector):
    try:
        value = math.hypot(*vector)
    except (ValueError, OverflowError):
        raise SolveFailed("vector norm overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("vector norm is not finite")
    return value


def solve_t10(
        mesh,
        *,
        young_Pa,
        poisson,
        fixed_dofs=(),
        nodal_forces=None,
):
    """Solves 3D linear elasticity on a T10 mesh.

    Returns an immutable `T10Result`.  Invalid meshes, materials, constraints
    or mechanisms raise `ModelError`; non-finite/overflowing post-processing
    or a failed residual/equilibrium check raises `SolveFailed`.
    """
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _check.number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")

    points, cells = _validate_t10_mesh(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_displacements(fixed_dofs, n_nodes)
    forces = _nodal_forces(nodal_forces, n_nodes)

    free_map = [-1] * (3 * n_nodes)
    prescribed = [0.0] * (3 * n_nodes)
    fixed_mask = [False] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in range(3):
            dof = 3 * node + axis
            if (node, axis) in fixed:
                fixed_mask[dof] = True
                prescribed[dof] = fixed[(node, axis)]
            else:
                free_map[dof] = n_free
                n_free += 1
    if n_free == 0:
        raise ModelError("T10 analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python T10 solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    lam, mu, c11 = _elastic_constants(young, nu)

    K = [[0.0] * n_free for _ in range(n_free)]
    rhs_adjust = [0.0] * n_free
    for element_index, nodes in enumerate(cells):
        stiffness = _element_stiffness(
            points, nodes, element_index, lam, mu)
        global_dofs = []
        for node in nodes:
            base = 3 * node
            global_dofs.extend((base, base + 1, base + 2))
        local_free = [free_map[dof] for dof in global_dofs]
        for local_i in range(30):
            gi = local_free[local_i]
            if gi < 0:
                continue
            row = stiffness[local_i]
            Krow = K[gi]
            for local_j in range(30):
                gj = local_free[local_j]
                if gj >= 0:
                    Krow[gj] += row[local_j]
                else:
                    prescribed_value = prescribed[global_dofs[local_j]]
                    if prescribed_value != 0.0:
                        rhs_adjust[gi] -= row[local_j] * prescribed_value

    f_free = [0.0] * n_free
    for dof in range(3 * n_nodes):
        gi = free_map[dof]
        if gi >= 0:
            f_free[gi] = forces[dof]
    rhs = [f_free[i] + rhs_adjust[i] for i in range(n_free)]
    if any(not math.isfinite(value) for value in rhs):
        raise SolveFailed("right-hand side is not finite")

    k_scale = max(abs(K[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    K_scaled = [[value / k_scale for value in row] for row in K]
    L = _cholesky(K_scaled, "stiffness matrix K_ff")
    if min(L[i][i] * L[i][i] for i in range(n_free)) <= 1e-12:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    try:
        u_free = _solve_upper_transpose(
            L, _solve_lower(
                L, [rhs[i] / k_scale for i in range(n_free)]))
    except (OverflowError, ValueError, ZeroDivisionError):
        raise SolveFailed("Cholesky back-substitution overflowed f64") from None
    if any(not math.isfinite(value) for value in u_free):
        raise SolveFailed("displacement solution is not finite")

    k_matrix_scale = max(abs(value) for row in K for value in row)

    def residual_measure(vector):
        Ku = _matvec(K, vector)
        residual = [rhs[i] - Ku[i] for i in range(n_free)]
        if (any(not math.isfinite(v) for v in residual)
                or any(not math.isfinite(v) for v in Ku)
                or any(not math.isfinite(v) for v in rhs)):
            raise SolveFailed("non-finite residual vector")
        max_r = max((abs(v) for v in residual), default=0.0)
        max_ku = max((abs(v) for v in Ku), default=0.0)
        max_rhs = max((abs(v) for v in rhs), default=0.0)
        max_v = max((abs(v) for v in vector), default=0.0)
        if max_r == 0.0 and max_ku == 0.0 and max_rhs == 0.0:
            return residual, 0.0, 0.0
        exp_r = math.frexp(max_r)[1] if max_r > 0.0 else -10**9
        exp_ku = math.frexp(max_ku)[1] if max_ku > 0.0 else -10**9
        exp_rhs = math.frexp(max_rhs)[1] if max_rhs > 0.0 else -10**9
        if k_matrix_scale > 0.0 and max_v > 0.0:
            km, ke = math.frexp(k_matrix_scale)
            exp_kv = ke + math.frexp(max_v)[1]
        else:
            km, ke = 0.0, 0
            exp_kv = -10**9
        shift = max(exp_r, exp_ku, exp_rhs, exp_kv) + int(math.ceil(math.log2(max(1, n_free)))) + 3
        r_s = [0.0 if v == 0.0 else math.ldexp(v, -shift) for v in residual]
        ku_s = [0.0 if v == 0.0 else math.ldexp(v, -shift) for v in Ku]
        rhs_s = [0.0 if v == 0.0 else math.ldexp(v, -shift) for v in rhs]
        if k_matrix_scale > 0.0 and max_v > 0.0:
            kv_s = []
            for v in vector:
                if v == 0.0:
                    kv_s.append(0.0)
                else:
                    vm, ve = math.frexp(v)
                    kv_s.append(math.ldexp(km * vm, ke + ve - shift))
            matrix_term_s = _norm(kv_s)
        else:
            matrix_term_s = 0.0
        residual_norm_s = _norm(r_s)
        denominator_s = _norm(rhs_s) + _norm(ku_s) + matrix_term_s
        if not math.isfinite(denominator_s) or not math.isfinite(residual_norm_s):
            return residual, math.inf, math.inf
        if denominator_s > 0.0:
            relative = residual_norm_s / denominator_s
        elif residual_norm_s == 0.0:
            relative = 0.0
        else:
            relative = math.inf
        residual_norm = _norm(residual)
        return residual, residual_norm, relative

    residual_vector, residual_norm, relative = residual_measure(u_free)
    # One or two steps of iterative refinement absorb the Cholesky roundoff
    # without changing the direct factorisation.
    for _ in range(3):
        if residual_norm == 0.0:
            break
        try:
            correction = _solve_upper_transpose(
                L, _solve_lower(
                    L, [residual_vector[i] / k_scale
                        for i in range(n_free)]))
        except (OverflowError, ValueError, ZeroDivisionError):
            break
        if any(not math.isfinite(value) for value in correction):
            break
        candidate = [u_free[i] + correction[i] for i in range(n_free)]
        candidate_residual, candidate_norm, candidate_relative = (
            residual_measure(candidate))
        if candidate_relative < relative:
            u_free = candidate
            residual_vector = candidate_residual
            residual_norm = candidate_norm
            relative = candidate_relative
        else:
            break
    if not math.isfinite(relative) or relative > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"relative residual {relative!r} exceeds {_RESIDUAL_LIMIT}")

    full_displacements = [0.0] * (3 * n_nodes)
    for dof in range(3 * n_nodes):
        gi = free_map[dof]
        full_displacements[dof] = (
            u_free[gi] if gi >= 0 else prescribed[dof])

    internal = [0.0] * (3 * n_nodes)
    stresses = []
    for element_index, nodes in enumerate(cells):
        stiffness = _element_stiffness(
            points, nodes, element_index, lam, mu)
        global_dofs = []
        local_u = []
        for node in nodes:
            base = 3 * node
            for axis in range(3):
                dof = base + axis
                global_dofs.append(dof)
                local_u.append(full_displacements[dof])
        for local_i in range(30):
            value = _dot_accurate(stiffness[local_i], local_u)
            internal[global_dofs[local_i]] += value
        coords = tuple(points[node] for node in nodes)
        _, gradients = _element_transform(coords, _CENTROID, element_index)
        exx = eyy = ezz = 0.0
        gamma_xy = gamma_yz = gamma_zx = 0.0
        for local_node in range(10):
            gx, gy, gz = gradients[local_node]
            ux = local_u[3 * local_node]
            uy = local_u[3 * local_node + 1]
            uz = local_u[3 * local_node + 2]
            exx += gx * ux
            eyy += gy * uy
            ezz += gz * uz
            gamma_xy += gy * ux + gx * uy
            gamma_yz += gz * uy + gy * uz
            gamma_zx += gx * uz + gz * ux
        sxx = c11 * exx + lam * (eyy + ezz)
        syy = c11 * eyy + lam * (exx + ezz)
        szz = c11 * ezz + lam * (exx + eyy)
        sxy = mu * gamma_xy
        syz = mu * gamma_yz
        szx = mu * gamma_zx
        if not all(math.isfinite(value) for value in (
                sxx, syy, szz, sxy, syz, szx)):
            raise SolveFailed(
                f"element {element_index} stress is not finite")
        try:
            von_mises = math.sqrt(0.5) * math.hypot(
                sxx - syy, syy - szz, szz - sxx,
                math.sqrt(6.0) * sxy, math.sqrt(6.0) * syz,
                math.sqrt(6.0) * szx)
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"element {element_index} von Mises stress overflowed") from None
        if not math.isfinite(von_mises):
            raise SolveFailed(
                f"element {element_index} von Mises stress is not finite")
        stresses.append((sxx, syy, szz, sxy, syz, szx, von_mises))
    if any(not math.isfinite(value) for value in internal):
        raise SolveFailed("internal nodal force is not finite")

    reactions = [internal[dof] - forces[dof] for dof in range(3 * n_nodes)]
    if any(not math.isfinite(value) for value in reactions):
        raise SolveFailed("nodal reaction is not finite")

    # Global resultants of applied loads plus support reactions on fixed DOFs.
    resultant = [
        internal[dof] if fixed_mask[dof] else forces[dof]
        for dof in range(3 * n_nodes)
    ]
    try:
        sum_fx = math.fsum(resultant[0::3])
        sum_fy = math.fsum(resultant[1::3])
        sum_fz = math.fsum(resultant[2::3])
        mx_terms = []
        my_terms = []
        mz_terms = []
        for node, (x, y, z) in enumerate(points):
            px = resultant[3 * node]
            py = resultant[3 * node + 1]
            pz = resultant[3 * node + 2]
            mx_terms.append(y * pz - z * py)
            my_terms.append(z * px - x * pz)
            mz_terms.append(x * py - y * px)
        sum_mx = math.fsum(mx_terms)
        sum_my = math.fsum(my_terms)
        sum_mz = math.fsum(mz_terms)
    except (OverflowError, ValueError):
        raise SolveFailed("global equilibrium resultant overflowed f64") from None
    sums = (sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz)
    if any(not math.isfinite(value) for value in sums):
        raise SolveFailed("global equilibrium resultant is not finite")
    try:
        force_scale = math.fsum(abs(value) for value in resultant)
        moment_scale = math.fsum(
            abs(value) for value in mx_terms + my_terms + mz_terms)
    except (OverflowError, ValueError):
        raise SolveFailed("global equilibrium scale overflowed f64") from None
    if not (math.isfinite(force_scale) and math.isfinite(moment_scale)):
        raise SolveFailed("global equilibrium scale is not finite")
    force_result = max(abs(sum_fx), abs(sum_fy), abs(sum_fz))
    moment_result = max(abs(sum_mx), abs(sum_my), abs(sum_mz))
    if force_scale > 0.0:
        if force_result > _EQUILIBRIUM_LIMIT * force_scale:
            raise SolveFailed("global force equilibrium check failed")
    elif force_result > 0.0:
        raise SolveFailed("global force equilibrium check failed")
    if moment_scale > 0.0:
        if moment_result > _EQUILIBRIUM_LIMIT * moment_scale:
            raise SolveFailed("global moment equilibrium check failed")
    elif moment_result > 0.0:
        raise SolveFailed("global moment equilibrium check failed")

    displacement_rows = tuple(
        (full_displacements[3 * node],
         full_displacements[3 * node + 1],
         full_displacements[3 * node + 2])
        for node in range(n_nodes))
    reaction_rows = tuple(
        (reactions[3 * node],
         reactions[3 * node + 1],
         reactions[3 * node + 2])
        for node in range(n_nodes))
    return T10Result(
        displacements=displacement_rows,
        reactions=reaction_rows,
        element_stresses_Pa=tuple(stresses),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        relative_residual=relative,
        sum_fx_N=sum_fx,
        sum_fy_N=sum_fy,
        sum_fz_N=sum_fz,
        sum_mx_Nm=sum_mx,
        sum_my_Nm=sum_my,
        sum_mz_Nm=sum_mz,
    )
