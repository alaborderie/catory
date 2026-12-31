"""Quadratic 6-node triangle (T6) plane elasticity, pure Python.

This module provides a self-contained linear elastic finite element solver for
two-dimensional T6 meshes in plane stress or plane strain.  The formulation is
isoparametric with the standard quadratic shape functions on the reference
triangle and 3-point Hammer quadrature (exact for degree-2 polynomials, hence
exact for the straight-sided T6 stiffness integrand).  Assembly, Cholesky
factorisation and nodal stress recovery use only the Python standard library
and never modify the input mesh.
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

DENSE_DOF_LIMIT = 300
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8

# Degree-2 Hammer quadrature on the reference triangle (weights sum to 1/2).
_GAUSS_POINTS = (
    (1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0),
)
_GAUSS_WEIGHT = 1.0 / 6.0


@dataclass(frozen=True)
class MeshT6:
    """Conforming quadratic triangle mesh using VTK_QUADRATIC_TRIANGLE order.

    Each cell is ``(n0, n1, n2, m01, m12, m20)`` where ``m01`` is the midpoint
    node of edge ``(n0, n1)``, ``m12`` of ``(n1, n2)`` and ``m20`` of
    ``(n2, n0)`` (VTK cell type 22).
    """

    points: tuple[tuple[float, float], ...]
    cells: tuple[tuple[int, int, int, int, int, int], ...]


@dataclass(frozen=True)
class T6Result:
    """Result of a static linear elastic T6 analysis."""

    displacements: tuple[tuple[float, float], ...]
    reactions: tuple[tuple[float, float], ...]
    element_stresses_Pa: tuple[tuple[float, float, float, float], ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    plane_strain: bool
    relative_residual: float
    sum_fx_N: float
    sum_fy_N: float
    sum_mz_Nm: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        if self.plane_strain is not True and self.plane_strain is not False:
            raise ModelError("plane_strain must be True or False")
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 10**9:
                raise ModelError(
                    f"{name} must be a non-negative integer no larger than "
                    "10**9")
        for name in ("relative_residual", "sum_fx_N", "sum_fy_N",
                     "sum_mz_Nm"):
            value = getattr(self, name)
            try:
                finite = (not isinstance(value, bool)
                          and math.isfinite(float(value)))
            except (OverflowError, ValueError, TypeError):
                finite = False
            if not finite:
                raise ModelError(f"non-finite {name} in T6 result")
        return {
            "displacements": [list(row) for row in self.displacements],
            "reactions": [list(row) for row in self.reactions],
            "element_stresses_Pa": [list(row) for row in self.element_stresses_Pa],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "plane_strain": self.plane_strain,
            "relative_residual": self.relative_residual,
            "sum_fx_N": self.sum_fx_N,
            "sum_fy_N": self.sum_fy_N,
            "sum_mz_Nm": self.sum_mz_Nm,
        }

    def write_vtu(self, mesh, path):
        """Write displacements, reactions and centroid stresses as VTK XML.

        Cells use VTK type 22 (VTK_QUADRATIC_TRIANGLE).  Symbolic links on the
        target path or any of its parent directories are refused explicitly.
        """
        if not isinstance(mesh, MeshT6):
            raise ModelError("mesh must be a catory.MeshT6")
        points, cells = _validate_mesh_t6(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the T6 result")
        if (len(self.displacements) != self.n_nodes
                or len(self.reactions) != self.n_nodes
                or len(self.element_stresses_Pa) != self.n_elements):
            raise ModelError("T6 result arrays do not match its mesh counts")
        target = Path(path)
        if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")

        point_data = [
            ("displacement_m",
             [(ux, uy, 0.0) for ux, uy in self.displacements],
             ("X", "Y", "Z")),
            ("reaction_N",
             [(rx, ry, 0.0) for rx, ry in self.reactions],
             ("X", "Y", "Z")),
        ]
        cell_data = [
            ("stress_Pa",
             [(sxx, syy, sxy) for sxx, syy, sxy, _ in self.element_stresses_Pa],
             ("XX", "YY", "XY")),
            ("von_mises_Pa",
             [(vm,) for _, _, _, vm in self.element_stresses_Pa],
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
            f"{x!r} {y!r} 0.0" for x, y in points) + "\n"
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
            str(6 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(22) for _ in cells) + "\n"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _validate_mesh_t6(mesh):
    if not isinstance(mesh, MeshT6):
        raise ModelError("mesh must be a catory.MeshT6")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid MeshT6 storage, rebuild the mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no element")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("T6 points must be (x, y) pairs")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        points.append((x, y))
    cells = []
    n_points = len(points)
    seen = set()
    for index, cell in enumerate(raw_cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 6:
            raise ModelError(
                f"element {index} must be a 6-node quadratic triangle")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 6:
            raise ModelError(f"duplicate node in element {index}")
        key = tuple(sorted(nodes))
        if key in seen:
            raise ModelError(f"duplicate element {index}")
        seen.add(key)
        cells.append(nodes)
    return points, cells


def t3_to_t6(mesh: Mesh) -> MeshT6:
    """Promote a 2D T3 mesh to a conforming T6 mesh.

    Original vertices keep indices ``0..n_t3-1``.  Each distinct edge gets one
    midpoint node, created deterministically while walking the cells and their
    ``(n0, n1), (n1, n2), (n2, n0)`` edges in order.  Shared edges reuse the
    same midpoint node.
    """
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 2:
        raise ModelError("t3_to_t6 requires a 2D T3 mesh")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid mesh storage, rebuild the Mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no cell")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("t3_to_t6 requires 2D points")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        points.append((x, y))
    triangles = []
    n_points = len(points)
    for index, cell in enumerate(raw_cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 3:
            raise ModelError(f"element {index} must be a triangle")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 3:
            raise ModelError(f"duplicate node in element {index}")
        (x0, y0), (x1, y1), (x2, y2) = (points[n] for n in nodes)
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if not math.isfinite(area2) or area2 == 0.0:
            raise ModelError(
                f"element {index} has zero or non-finite area (collinear vertices)")
        triangles.append(nodes)

    midpoint_index = {}
    cells = []
    for n0, n1, n2 in triangles:
        mids = []
        for a, b in ((n0, n1), (n1, n2), (n2, n0)):
            key = (a, b) if a < b else (b, a)
            index = midpoint_index.get(key)
            if index is None:
                (x0, y0), (x1, y1) = points[a], points[b]
                mx = (x0 + x1) / 2.0
                my = (y0 + y1) / 2.0
                if not (math.isfinite(mx) and math.isfinite(my)):
                    mx = 0.5 * x0 + 0.5 * x1
                    my = 0.5 * y0 + 0.5 * y1
                if not (math.isfinite(mx) and math.isfinite(my)):
                    raise ModelError(
                        "edge midpoint outside the finite floating-point range")
                index = len(points)
                points.append((mx, my))
                midpoint_index[key] = index
            mids.append(index)
        cells.append((n0, n1, n2, mids[0], mids[1], mids[2]))
    return MeshT6(points=tuple(points), cells=tuple(cells))


def _shape_derivatives(xi, eta):
    l0 = 1.0 - xi - eta
    l1 = xi
    l2 = eta
    shape = (
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
    )
    dxi = (
        1.0 - 4.0 * l0,
        4.0 * l1 - 1.0,
        0.0,
        4.0 * (l0 - l1),
        4.0 * l2,
        -4.0 * l2,
    )
    deta = (
        1.0 - 4.0 * l0,
        0.0,
        4.0 * l2 - 1.0,
        -4.0 * l1,
        4.0 * l1,
        4.0 * (l0 - l2),
    )
    return shape, dxi, deta


def _reference_gradients(points, cell, xi, eta, element_index):
    _, dxi, deta = _shape_derivatives(xi, eta)
    xs = [points[node][0] for node in cell]
    ys = [points[node][1] for node in cell]
    dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(6))
    dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(6))
    dx_deta = math.fsum(deta[k] * xs[k] for k in range(6))
    dy_deta = math.fsum(deta[k] * ys[k] for k in range(6))
    det = dx_dxi * dy_deta - dy_dxi * dx_deta
    if not math.isfinite(det) or det <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det!r} (degenerate or inverted T6 triangle)")
    if not all(math.isfinite(v) for v in
               (dx_dxi, dy_dxi, dx_deta, dy_deta)):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian")
    inv = 1.0 / det
    dndx = tuple(
        (dy_deta * dxi[k] - dy_dxi * deta[k]) * inv for k in range(6))
    dndy = tuple(
        (-dx_deta * dxi[k] + dx_dxi * deta[k]) * inv for k in range(6))
    if not all(math.isfinite(v) for v in dndx + dndy):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx, dndy, det


def _elastic_matrix(young, poisson, plane_strain):
    if plane_strain:
        denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
    else:
        denominator = 1.0 - poisson * poisson
    try:
        factor = young / denominator
        if plane_strain:
            c11 = factor * (1.0 - poisson)
            c12 = factor * poisson
            c33 = factor * 0.5 * (1.0 - 2.0 * poisson)
        else:
            c11 = factor
            c12 = factor * poisson
            c33 = factor * 0.5 * (1.0 - poisson)
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range") from None
    if not all(math.isfinite(v) for v in (c11, c12, c33)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    return c11, c12, c33


_JACOBIAN_CHECK_POINTS = (
    (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
    (0.5, 0.0), (0.5, 0.5), (0.0, 0.5),
    (1.0 / 3.0, 1.0 / 3.0),
)


def _element_stiffness(points, cell, c11, c12, c33, thickness, element_index):
    for xi, eta in _JACOBIAN_CHECK_POINTS:
        _reference_gradients(points, cell, xi, eta, element_index)
    stiffness = [[0.0] * 12 for _ in range(12)]
    for xi, eta in _GAUSS_POINTS:
        dndx, dndy, det = _reference_gradients(
            points, cell, xi, eta, element_index)
        bxx = [0.0] * 12
        byy = [0.0] * 12
        bxy = [0.0] * 12
        for k in range(6):
            bxx[2 * k] = dndx[k]
            byy[2 * k + 1] = dndy[k]
            bxy[2 * k] = dndy[k]
            bxy[2 * k + 1] = dndx[k]
        dbxx = [c11 * bxx[j] + c12 * byy[j] for j in range(12)]
        dbyy = [c12 * bxx[j] + c11 * byy[j] for j in range(12)]
        dbxy = [c33 * bxy[j] for j in range(12)]
        scale = thickness * _GAUSS_WEIGHT * det
        for i in range(12):
            row = stiffness[i]
            b0, b1, b2 = bxx[i], byy[i], bxy[i]
            for j in range(12):
                row[j] += scale * (
                    b0 * dbxx[j] + b1 * dbyy[j] + b2 * dbxy[j])
    if not all(math.isfinite(value) for row in stiffness for value in row):
        raise ModelError(
            f"element {element_index} stiffness contains a non-finite entry")
    return stiffness


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y"):
            raise ModelError("axis must be 'x' or 'y'")
        return 0 if raw_axis == "x" else 1
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})") from None
    if axis not in (0, 1):
        raise ModelError("axis must be 'x', 'y', 0 or 1")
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
        return [0.0] * (2 * n_nodes)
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
    forces = [0.0] * (2 * n_nodes)
    for (node, axis), values in terms.items():
        try:
            total = math.fsum(values)
        except OverflowError:
            raise ModelError(
                "summed nodal force outside the finite floating-point range") from None
        if not math.isfinite(total):
            raise ModelError(
                "summed nodal force outside the finite floating-point range")
        forces[2 * node + axis] = total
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
    norm_ku = _norm(ku)
    norm_rhs = _norm(rhs)
    if not math.isfinite(norm_ku) or not math.isfinite(norm_rhs):
        return math.inf
    s = max(norm_ku, norm_rhs)
    if s == 0.0:
        return 0.0
    inv = 0.5 / s
    ku_s = [v * inv for v in ku]
    rhs_s = [v * inv for v in rhs]
    denom = _norm(ku_s) + _norm(rhs_s)
    if denom == 0.0 or not math.isfinite(denom):
        return math.inf
    return _norm([a - b for a, b in zip(ku_s, rhs_s)]) / denom


def _von_mises(sxx, syy, szz, sxy):
    scale = max(abs(sxx), abs(syy), abs(szz), abs(sxy))
    if not math.isfinite(scale):
        return math.inf
    if scale == 0.0:
        return 0.0
    a = sxx / scale
    b = syy / scale
    c = szz / scale
    t = sxy / scale
    return scale * math.sqrt(
        0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3.0 * t * t)


def solve_t6(
        mesh: MeshT6,
        *,
        young_Pa: float,
        poisson: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs=(),
        nodal_forces=None,
) -> T6Result:
    """Solve a 2D linear elastic T6 problem (plane stress or plane strain).

    Prescribed displacements with non-zero values are supported through a
    mapping ``fixed_dofs={(node, axis): value}``; a plain iterable of
    ``(node, axis)`` pairs imposes homogeneous supports.  The dense Cholesky
    solver accepts at most 300 free DOFs.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False ({type(plane_strain).__name__})")
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError(f"young_Pa must be greater than zero, got {young!r}")
    nu = _check.number(poisson, "poisson")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            f"poisson is too close to the singular limits -1 or 0.5, got {nu!r}")
    thickness = _check.number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError(
            f"thickness_m must be greater than zero, got {thickness!r}")
    c11, c12, c33 = _elastic_matrix(young, nu, plane_strain)

    points, cells = _validate_mesh_t6(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)
    external = _nodal_forces(nodal_forces, n_nodes)

    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("static T6 analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python T6 solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    rhs = [0.0] * n_free
    for node in range(n_nodes):
        for axis in (0, 1):
            index = free_map[2 * node + axis]
            if index >= 0:
                rhs[index] = external[2 * node + axis]

    elements = []
    for element_index, cell in enumerate(cells):
        ke = _element_stiffness(
            points, cell, c11, c12, c33, thickness, element_index)
        elements.append((cell, ke))
        local_dofs = []
        for node in cell:
            local_dofs.append(2 * node)
            local_dofs.append(2 * node + 1)
        local_free = [free_map[dof] for dof in local_dofs]
        for i in range(12):
            gi = local_free[i]
            if gi < 0:
                continue
            row = stiffness[gi]
            ke_i = ke[i]
            for j in range(12):
                gj = local_free[j]
                if gj >= 0:
                    row[gj] += ke_i[j]
                else:
                    prescribed = fixed[(local_dofs[j] // 2, local_dofs[j] % 2)]
                    if prescribed != 0.0:
                        rhs[gi] -= ke_i[j] * prescribed

    if (not all(math.isfinite(value) for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise ModelError(
            "assembled stiffness matrix or load vector has a non-finite entry")

    k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    stiffness_scaled = [[value / k_scale for value in row] for row in stiffness]
    lower_scaled = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
    if min(lower_scaled[i][i] * lower_scaled[i][i] for i in range(n_free)) <= 1e-14:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    sqrt_scale = math.sqrt(k_scale)
    lower = [[value * sqrt_scale for value in row] for row in lower_scaled]
    u_free = _solve_cholesky(lower, rhs)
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
        correction = _solve_cholesky(lower, residual_vector)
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

    full_u = [0.0] * (2 * n_nodes)
    for node in range(n_nodes):
        for axis in (0, 1):
            dof = 2 * node + axis
            index = free_map[dof]
            if index >= 0:
                full_u[dof] = u_free[index]
            else:
                full_u[dof] = fixed[(node, axis)]

    internal = [0.0] * (2 * n_nodes)
    for cell, ke in elements:
        local_u = [full_u[2 * node + axis]
                   for node in cell for axis in (0, 1)]
        local_force = _matvec(ke, local_u)
        for k, node in enumerate(cell):
            internal[2 * node] += local_force[2 * k]
            internal[2 * node + 1] += local_force[2 * k + 1]

    displacements = []
    reactions = []
    for node in range(n_nodes):
        ux, uy = full_u[2 * node], full_u[2 * node + 1]
        rx = internal[2 * node] - external[2 * node]
        ry = internal[2 * node + 1] - external[2 * node + 1]
        if not all(math.isfinite(value) for value in (ux, uy, rx, ry)):
            raise SolveFailed("non-finite nodal displacement or reaction")
        displacements.append((ux, uy))
        reactions.append((rx, ry))

    element_stresses = []
    for element_index, (cell, _) in enumerate(elements):
        dndx, dndy, _ = _reference_gradients(
            points, cell, 1.0 / 3.0, 1.0 / 3.0, element_index)
        ux = [full_u[2 * node] for node in cell]
        uy = [full_u[2 * node + 1] for node in cell]
        exx = math.fsum(dndx[k] * ux[k] for k in range(6))
        eyy = math.fsum(dndy[k] * uy[k] for k in range(6))
        gamma_xy = math.fsum(
            dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(6))
        sxx = c11 * exx + c12 * eyy
        syy = c12 * exx + c11 * eyy
        sxy = c33 * gamma_xy
        if plane_strain:
            szz = nu * (sxx + syy)
        else:
            szz = 0.0
        von_mises = _von_mises(sxx, syy, szz, sxy)
        if not all(math.isfinite(value)
                   for value in (sxx, syy, sxy, von_mises)):
            raise SolveFailed("non-finite element stress")
        element_stresses.append((sxx, syy, sxy, von_mises))

    fx_terms = []
    fy_terms = []
    moment_terms = []
    for node, (x, y) in enumerate(points):
        fx = internal[2 * node]
        fy = internal[2 * node + 1]
        fx_terms.append(fx)
        fy_terms.append(fy)
        moment_terms.append(x * fy - y * fx)
    try:
        sum_fx = math.fsum(fx_terms)
        sum_fy = math.fsum(fy_terms)
        sum_mz = math.fsum(moment_terms)
        force_scale = math.fsum(
            abs(internal[2 * node]) + abs(internal[2 * node + 1])
            for node in range(n_nodes))
        moment_scale = math.fsum(
            abs(points[node][0] * internal[2 * node + 1])
            + abs(points[node][1] * internal[2 * node])
            for node in range(n_nodes))
        char_length = max((max(abs(x), abs(y)) for x, y in points), default=1.0)
        moment_scale = max(moment_scale, force_scale * char_length)
    except (OverflowError, ValueError):
        raise SolveFailed("global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value)
               for value in (sum_fx, sum_fy, sum_mz, force_scale, moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    if (abs(sum_fx) > _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
            or abs(sum_fy) > _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
            or abs(sum_mz) > _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)):
        raise SolveFailed("global equilibrium check failed")

    return T6Result(
        displacements=tuple(displacements),
        reactions=tuple(reactions),
        element_stresses_Pa=tuple(element_stresses),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        plane_strain=plane_strain,
        relative_residual=relative_residual,
        sum_fx_N=sum_fx,
        sum_fy_N=sum_fy,
        sum_mz_Nm=sum_mz,
    )
