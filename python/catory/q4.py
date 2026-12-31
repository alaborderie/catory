"""Bilinear 4-node quadrilateral (Q4) plane elasticity, pure Python.

This module provides a self-contained linear elastic finite element solver for
two-dimensional quadrilateral meshes in the standard VTK ``VTK_QUAD = 9`` node
ordering (counter-clockwise vertices).  The formulation is isoparametric with
bilinear shape functions on the reference square ``[-1, 1]^2`` and exact 2x2
Gauss quadrature (weights equal to 1).  Assembly, scaled Cholesky
factorisation, one iterative refinement pass and centroid stress recovery use
only the Python standard library and never modify the input mesh.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from . import _check
from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 300
VTK_QUAD = 9
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_GAUSS_COORD = 1.0 / math.sqrt(3.0)
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

# VTK_QUAD = 9 node ordering on the reference square [-1, 1]^2.
_SIGNS = (
    (-1.0, -1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
)

# 2x2 Gauss-Legendre quadrature on [-1, 1]^2, each weight is 1.0.
_GAUSS_POINTS = tuple(
    (sx * _GAUSS_COORD, sy * _GAUSS_COORD)
    for sx in (-1.0, 1.0)
    for sy in (-1.0, 1.0)
)

# Four corners, centroid and the four Gauss points.
_JACOBIAN_CHECK_POINTS = _SIGNS + ((0.0, 0.0),) + _GAUSS_POINTS


@dataclass(frozen=True)
class MeshQ4:
    """Conforming bilinear quadrilateral mesh using VTK_QUAD order.

    Each cell is ``(n0, n1, n2, n3)`` listed counter-clockwise (VTK cell
    type 9).
    """

    points: tuple[tuple[float, float], ...]
    cells: tuple[tuple[int, int, int, int], ...]


@dataclass(frozen=True)
class Q4Result:
    """Result of a static linear elastic Q4 analysis."""

    displacements: tuple[tuple[float, float], ...]
    reactions: tuple[tuple[float, float], ...]
    element_stresses_Pa: tuple[tuple[float, float, float, float], ...]
    relative_residual: float
    equilibrium_N: float
    moment_equilibrium_N_m: float
    plane_strain: bool
    thickness_m: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_result_arrays(self)
        return {
            "displacements": [list(row) for row in self.displacements],
            "reactions": [list(row) for row in self.reactions],
            "element_stresses_Pa": [
                list(row) for row in self.element_stresses_Pa],
            "relative_residual": self.relative_residual,
            "equilibrium_N": self.equilibrium_N,
            "moment_equilibrium_N_m": self.moment_equilibrium_N_m,
            "plane_strain": self.plane_strain,
            "thickness_m": self.thickness_m,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }

    def write_vtu(self, mesh, path):
        """Write displacements, reactions and centroid stresses as VTK XML.

        Cells use VTK type 9 (VTK_QUAD).  Symbolic links on the target path
        or any of its parent directories, as well as the shared heavy lock
        target ``/tmp/catory-heavy.lock``, are refused explicitly.
        """
        if not isinstance(mesh, MeshQ4):
            raise ModelError("mesh must be a catory.MeshQ4")
        points, cells = _validate_mesh_q4(mesh)
        _validate_result_arrays(self)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the Q4 result")
        if (len(self.displacements) != self.n_nodes
                or len(self.reactions) != self.n_nodes
                or len(self.element_stresses_Pa) != self.n_elements):
            raise ModelError("Q4 result arrays do not match its mesh counts")
        try:
            target = Path(path)
        except TypeError:
            raise ModelError("path must be a filesystem path") from None
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")
        normalized = Path(os.path.abspath(os.fspath(target)))
        lock = Path(os.path.abspath(os.fspath(_HEAVY_LOCK)))
        if normalized == lock or lock in normalized.parents:
            raise ModelError(
                "refusing to write VTU over the heavy lock "
                "/tmp/catory-heavy.lock")
        try:
            if (lock.exists() and target.exists()
                    and os.path.samefile(target, lock)):
                raise ModelError(
                    "refusing to write VTU over the heavy lock "
                    "/tmp/catory-heavy.lock")
        except OSError:
            pass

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
             [(sxx, syy, sxy) for sxx, syy, sxy, _ in
              self.element_stresses_Pa],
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
                attributes = {"type": "Float64", "Name": name,
                              "format": "ascii"}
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
            str(4 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUAD) for _ in cells) + "\n"
        ET.ElementTree(root).write(target, encoding="utf-8",
                                   xml_declaration=True)


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _validate_result_arrays(result):
    if result.plane_strain is not True and result.plane_strain is not False:
        raise ModelError("plane_strain must be True or False")
    if type(result.n_nodes) is not int or result.n_nodes < 0:
        raise ModelError("n_nodes must be a non-negative integer")
    if type(result.n_elements) is not int or result.n_elements < 0:
        raise ModelError("n_elements must be a non-negative integer")
    if type(result.n_free_dofs) is not int or result.n_free_dofs < 0:
        raise ModelError("n_free_dofs must be a non-negative integer")
    for name in ("relative_residual", "equilibrium_N",
                 "moment_equilibrium_N_m", "thickness_m"):
        if not _finite(getattr(result, name)):
            raise ModelError(f"non-finite {name} in Q4 result")
    if not result.thickness_m > 0.0:
        raise ModelError("thickness_m must be greater than zero in Q4 result")
    for name, rows, width in (
            ("displacements", result.displacements, 2),
            ("reactions", result.reactions, 2),
            ("element_stresses_Pa", result.element_stresses_Pa, 4)):
        if not isinstance(rows, (tuple, list)):
            raise ModelError(f"invalid {name} storage")
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != width:
                raise ModelError(f"invalid {name} row")
            if any(not _finite(value) for value in row):
                raise ModelError(f"non-finite {name} value")
    if len(result.displacements) != result.n_nodes:
        raise ModelError("displacements length does not match n_nodes")
    if len(result.reactions) != result.n_nodes:
        raise ModelError("reactions length does not match n_nodes")
    if len(result.element_stresses_Pa) != result.n_elements:
        raise ModelError("element_stresses_Pa length does not match n_elements")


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
        raise ModelError(f"{name} is too large for a structured Q4 mesh")
    return result


def rectangle_q4(lx: float, ly: float, nx: int, ny: int) -> MeshQ4:
    """Build a structured Q4 mesh on ``[0, lx] x [0, ly]``.

    Points are ordered with x fastest then y.  Each cell follows the
    VTK_QUAD = 9 convention with counter-clockwise vertices.
    """
    lx = _check.number(lx, "lx")
    ly = _check.number(ly, "ly")
    if not lx > 0.0:
        raise ModelError("lx must be greater than zero")
    if not ly > 0.0:
        raise ModelError("ly must be greater than zero")
    nx = _positive_int(nx, "nx")
    ny = _positive_int(ny, "ny")

    sx = nx + 1
    points = []
    for j in range(ny + 1):
        y = ly * (j / ny)
        for i in range(sx):
            x = lx * (i / nx)
            points.append((x, y))

    def node(i, j):
        return j * sx + i

    cells = []
    for j in range(ny):
        for i in range(nx):
            cells.append((
                node(i, j),
                node(i + 1, j),
                node(i + 1, j + 1),
                node(i, j + 1),
            ))
    return MeshQ4(points=tuple(points), cells=tuple(cells))


def _validate_mesh_q4(mesh):
    if not isinstance(mesh, MeshQ4):
        raise ModelError("mesh must be a catory.MeshQ4")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid MeshQ4 storage, rebuild the mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no element")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("Q4 points must be (x, y) pairs")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        points.append((x, y))
    cells = []
    n_points = len(points)
    seen = set()
    for index, cell in enumerate(raw_cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 4:
            raise ModelError(
                f"element {index} must be a 4-node quadrilateral")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 4:
            raise ModelError(f"duplicate node in element {index}")
        key = tuple(sorted(nodes))
        if key in seen:
            raise ModelError(f"duplicate element {index}")
        seen.add(key)
        cells.append(nodes)
    return points, cells


def _natural_derivatives(xi, eta):
    dxi = []
    deta = []
    for sx, sy in _SIGNS:
        dxi.append(0.25 * sx * (1.0 + sy * eta))
        deta.append(0.25 * sy * (1.0 + sx * xi))
    return dxi, deta


def _reference_gradients_scaled(points, cell, xi, eta, element_index):
    """Recentered, length-scaled Q4 shape gradients and Jacobian determinant."""
    dxi, deta = _natural_derivatives(xi, eta)
    x0, y0 = points[cell[0]]
    dxs = [points[node][0] - x0 for node in cell]
    dys = [points[node][1] - y0 for node in cell]
    if not all(math.isfinite(v) for v in dxs + dys):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates")
    length_scale = max(max(abs(v) for v in dxs), max(abs(v) for v in dys))
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ModelError(
            f"element {element_index} is degenerate (zero characteristic length)")
    xs = [v / length_scale for v in dxs]
    ys = [v / length_scale for v in dys]
    try:
        dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(4))
        dx_deta = math.fsum(deta[k] * xs[k] for k in range(4))
        dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(4))
        dy_deta = math.fsum(deta[k] * ys[k] for k in range(4))
    except (ValueError, OverflowError):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian") from None
    if not all(math.isfinite(value) for value in
               (dx_dxi, dx_deta, dy_dxi, dy_deta)):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian")
    det_hat = dx_dxi * dy_deta - dy_dxi * dx_deta
    if not math.isfinite(det_hat) or det_hat <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det_hat!r} "
            "(degenerate, inverted or concave Q4 quadrilateral)")
    inv = 1.0 / det_hat
    try:
        dndx_hat = tuple(math.fsum((
            dy_deta * dxi[k], -dy_dxi * deta[k])) * inv for k in range(4))
        dndy_hat = tuple(math.fsum((
            -dx_deta * dxi[k], dx_dxi * deta[k])) * inv for k in range(4))
    except (ValueError, OverflowError):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients") from None
    if not all(math.isfinite(value) for value in dndx_hat + dndy_hat):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx_hat, dndy_hat, det_hat, length_scale


def _reference_gradients(points, cell, xi, eta, element_index):
    dndx_hat, dndy_hat, det_hat, length_scale = _reference_gradients_scaled(
        points, cell, xi, eta, element_index)
    try:
        dndx = tuple(v / length_scale for v in dndx_hat)
        dndy = tuple(v / length_scale for v in dndy_hat)
        det = det_hat * (length_scale * length_scale)
    except OverflowError:
        raise ModelError(
            f"element {element_index} has non-finite shape gradients") from None
    if not all(math.isfinite(value) for value in dndx + dndy):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx, dndy, det


def _elastic_matrix_unit(poisson, plane_strain):
    """Dimensionless constitutive entries (E = 1) so small E never underflows."""
    if plane_strain:
        denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
    else:
        denominator = 1.0 - poisson * poisson
    try:
        factor = 1.0 / denominator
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
    if not all(math.isfinite(value) for value in (c11, c12, c33)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    return c11, c12, c33


def _elastic_matrix(young, poisson, plane_strain):
    c11_u, c12_u, c33_u = _elastic_matrix_unit(poisson, plane_strain)
    try:
        c11 = young * c11_u
        c12 = young * c12_u
        c33 = young * c33_u
    except OverflowError:
        raise ModelError(
            "elastic stiffness coefficients outside the finite range") from None
    if not all(math.isfinite(value) for value in (c11, c12, c33)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    return c11, c12, c33


def _element_stiffness(points, cell, c11, c12, c33, thickness, element_index,
                       *, young=1.0):
    for xi, eta in _JACOBIAN_CHECK_POINTS:
        _reference_gradients_scaled(points, cell, xi, eta, element_index)
    d_scale = max(abs(c11), abs(c12), abs(c33))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise SolveFailed(
            f"element {element_index} has degenerate constitutive matrix")
    c11_n = c11 / d_scale
    c12_n = c12 / d_scale
    c33_n = c33 / d_scale
    tm, te = math.frexp(thickness)
    ym, ye = math.frexp(young)
    dm, de = math.frexp(d_scale)
    scale_m = tm * ym * dm
    scale_e = te + ye + de
    gauss_data = []
    for xi, eta in _GAUSS_POINTS:
        # Length scale cancels analytically in B^T D B * det(J) in 2D.
        dndx_hat, dndy_hat, det_hat, _ = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        bxx = [0.0] * 8
        byy = [0.0] * 8
        bxy = [0.0] * 8
        for k in range(4):
            bxx[2 * k] = dndx_hat[k]
            byy[2 * k + 1] = dndy_hat[k]
            bxy[2 * k] = dndy_hat[k]
            bxy[2 * k + 1] = dndx_hat[k]
        gauss_data.append((bxx, byy, bxy, det_hat))
    stiffness = [[0.0] * 8 for _ in range(8)]
    try:
        for i in range(8):
            for j in range(8):
                terms = []
                for bxx, byy, bxy, det_hat in gauss_data:
                    dbxx = math.fsum((c11_n * bxx[j], c12_n * byy[j]))
                    dbyy = math.fsum((c12_n * bxx[j], c11_n * byy[j]))
                    dbxy = c33_n * bxy[j]
                    integrand = math.fsum((
                        bxx[i] * dbxx,
                        byy[i] * dbyy,
                        bxy[i] * dbxy,
                    ))
                    terms.append(det_hat * integrand)
                unit_entry = math.fsum(terms)
                if unit_entry == 0.0:
                    stiffness[i][j] = 0.0
                else:
                    um, ue = math.frexp(unit_entry)
                    stiffness[i][j] = math.ldexp(um * scale_m, ue + scale_e)
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"element {element_index} stiffness calculation overflowed f64"
        ) from None
    if not all(math.isfinite(value)
               for row in stiffness for value in row):
        raise SolveFailed(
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
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})"
        ) from None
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
        except (OverflowError, ValueError):
            raise ModelError(
                "summed nodal force outside the finite floating-point range"
            ) from None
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
                        "unconstrained rigid-body mode is present, "
                        "check fixed_dofs")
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
    if (any(not math.isfinite(value) for value in ku)
            or any(not math.isfinite(value) for value in rhs)):
        return math.inf
    max_ku = max((abs(value) for value in ku), default=0.0)
    max_rhs = max((abs(value) for value in rhs), default=0.0)
    s = max(max_ku, max_rhs)
    if s == 0.0:
        return 0.0
    if not math.isfinite(s):
        return math.inf
    ku_s = [value / s for value in ku]
    rhs_s = [value / s for value in rhs]
    denom = _norm(ku_s) + _norm(rhs_s)
    if denom == 0.0 or not math.isfinite(denom):
        return math.inf
    diff_norm = _norm([a - b for a, b in zip(ku_s, rhs_s)])
    if not math.isfinite(diff_norm):
        return math.inf
    return diff_norm / denom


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


def _check_rigid_body_constraints(points, cells, fixed):
    """Verify every connected component suppresses all 3 2D rigid-body modes."""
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
        try:
            cx = math.fsum(points[n][0] for n in component) / len(component)
            cy = math.fsum(points[n][1] for n in component) / len(component)
        except (OverflowError, ValueError):
            raise ModelError(
                "connected component has non-finite centroid coordinates"
            ) from None
        scale = max(
            max(abs(points[n][0] - cx), abs(points[n][1] - cy))
            for n in component)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError(
                "connected component has degenerate coordinates")
        rows = []
        for node in component:
            dx = (points[node][0] - cx) / scale
            dy = (points[node][1] - cy) / scale
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, dx])
        if len(rows) < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(3):
            pivot_row = max(
                range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= 1e-10:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_p = 1.0 / pivot
            prow = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_p
                if factor != 0.0:
                    for c in range(col, 3):
                        rows[r][c] -= factor * prow[c]
            rank += 1
            if rank == 3:
                break
        if rank < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


def solve_q4(
        mesh: MeshQ4,
        *,
        young_Pa: float,
        poisson: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs=(),
        nodal_forces=None,
) -> Q4Result:
    """Solve a 2D linear elastic Q4 problem (plane stress or plane strain).

    Prescribed displacements with non-zero values are supported through a
    mapping ``fixed_dofs={(node, axis): value}``; a plain iterable of
    ``(node, axis)`` pairs imposes homogeneous supports.  The dense scaled
    Cholesky solver accepts at most 300 free DOFs.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False ({type(plane_strain).__name__})")
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _check.number(poisson, "poisson")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")
    thickness = _check.number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    c11_u, c12_u, c33_u = _elastic_matrix_unit(nu, plane_strain)

    points, cells = _validate_mesh_q4(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)
    external = _nodal_forces(nodal_forces, n_nodes)
    _minimum_normal = sys.float_info.min
    if any(value != 0.0 and abs(value) < _minimum_normal
           for value in external):
        raise SolveFailed(
            "nodal force is subnormal and cannot be resolved accurately")
    if any(value != 0.0 and abs(value) < _minimum_normal
           for value in fixed.values()):
        raise SolveFailed(
            "prescribed displacement is subnormal and cannot be resolved "
            "accurately")

    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("static Q4 analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python Q4 solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    k_terms = [[None] * n_free for _ in range(n_free)]
    rhs_terms = [None] * n_free
    for node in range(n_nodes):
        for axis in (0, 1):
            index = free_map[2 * node + axis]
            if index >= 0:
                rhs_terms[index] = [external[2 * node + axis]]

    elements = []
    for element_index, cell in enumerate(cells):
        ke = _element_stiffness(
            points, cell, c11_u, c12_u, c33_u, thickness, element_index,
            young=young)
        elements.append((cell, ke))
        local_dofs = []
        for node in cell:
            local_dofs.append(2 * node)
            local_dofs.append(2 * node + 1)
        local_free = [free_map[dof] for dof in local_dofs]
        for i in range(8):
            gi = local_free[i]
            if gi < 0:
                continue
            row_terms = k_terms[gi]
            ke_i = ke[i]
            for j in range(8):
                gj = local_free[j]
                if gj >= 0:
                    bucket = row_terms[gj]
                    if bucket is None:
                        row_terms[gj] = [ke_i[j]]
                    else:
                        bucket.append(ke_i[j])
                else:
                    prescribed = fixed[(local_dofs[j] // 2,
                                        local_dofs[j] % 2)]
                    if prescribed != 0.0:
                        rhs_terms[gi].append(-ke_i[j] * prescribed)

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    rhs = [0.0] * n_free
    try:
        for i in range(n_free):
            row_terms = k_terms[i]
            row = stiffness[i]
            for j in range(n_free):
                bucket = row_terms[j]
                if bucket is not None:
                    row[j] = math.fsum(bucket)
            rhs[i] = math.fsum(rhs_terms[i])
    except (OverflowError, ValueError):
        raise SolveFailed(
            "stiffness matrix assembly overflowed f64") from None
    if (not all(math.isfinite(value) for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise SolveFailed(
            "assembled stiffness matrix or load vector is not finite")

    _check_rigid_body_constraints(points, cells, fixed)
    k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < sys.float_info.min:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal and cannot be resolved "
            "accurately")
    try:
        stiffness_scaled = [
            [value / k_scale for value in row] for row in stiffness]
        rhs_scaled = [value / k_scale for value in rhs]
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed("stiffness scaling overflowed f64") from None
    if not all(math.isfinite(value)
               for row in stiffness_scaled for value in row):
        raise SolveFailed("scaled stiffness matrix is not finite")
    for i in range(n_free):
        if (stiffness[i][i] != 0.0
                and abs(stiffness_scaled[i][i]) < sys.float_info.min):
            raise SolveFailed(
                "scaled stiffness matrix diagonal underflowed to subnormal "
                "precision")
    if not all(math.isfinite(value) for value in rhs_scaled):
        raise SolveFailed("scaled load vector is not finite")
    lower_scaled = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
    if min(lower_scaled[i][i] * lower_scaled[i][i]
           for i in range(n_free)) <= 1e-14:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    u_free = _solve_cholesky(lower_scaled, rhs_scaled)
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    def free_relative_residual(solution):
        ku = _matvec(stiffness, solution)
        try:
            residual_block = [
                math.fsum((b, -a)) for a, b in zip(ku, rhs)]
        except (OverflowError, ValueError):
            raise SolveFailed("residual computation overflowed f64") from None
        if not all(math.isfinite(value) for value in residual_block):
            raise SolveFailed("non-finite residual")
        value = _scaled_relative_residual(ku, rhs)
        return value, ku, residual_block

    relative_residual, k_u, residual_vector = free_relative_residual(u_free)
    if (math.isfinite(relative_residual)
            and 1e-13 < relative_residual <= 0.1
            and all(math.isfinite(value) for value in u_free)):
        try:
            scaled_residual = [value / k_scale for value in residual_vector]
        except (OverflowError, ZeroDivisionError):
            scaled_residual = None
        if (scaled_residual is not None
                and all(math.isfinite(value) for value in scaled_residual)):
            correction = _solve_cholesky(lower_scaled, scaled_residual)
            candidate = [u + d for u, d in zip(u_free, correction)]
            if all(math.isfinite(value) for value in candidate):
                (refined_residual, refined_ku,
                 refined_vector) = free_relative_residual(candidate)
                if (math.isfinite(refined_residual)
                        and refined_residual < relative_residual):
                    u_free = candidate
                    relative_residual = refined_residual
                    k_u = refined_ku
                    residual_vector = refined_vector
    if (not math.isfinite(relative_residual)
            or relative_residual > _RESIDUAL_LIMIT):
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

    internal_terms = [[] for _ in range(2 * n_nodes)]
    for cell, ke in elements:
        local_u = [full_u[2 * node + axis]
                   for node in cell for axis in (0, 1)]
        local_force = _matvec(ke, local_u)
        for k, node in enumerate(cell):
            internal_terms[2 * node].append(local_force[2 * k])
            internal_terms[2 * node + 1].append(local_force[2 * k + 1])
    try:
        internal = [math.fsum(terms) for terms in internal_terms]
    except (OverflowError, ValueError):
        raise SolveFailed(
            "internal force assembly overflowed f64") from None
    if not all(math.isfinite(value) for value in internal):
        raise SolveFailed("non-finite internal nodal force")

    displacements = []
    reactions = []
    for node in range(n_nodes):
        ux, uy = full_u[2 * node], full_u[2 * node + 1]
        try:
            rx = math.fsum((internal[2 * node], -external[2 * node]))
            ry = math.fsum((internal[2 * node + 1], -external[2 * node + 1]))
        except (OverflowError, ValueError):
            raise SolveFailed("reaction computation overflowed f64") from None
        if not all(math.isfinite(value) for value in (ux, uy, rx, ry)):
            raise SolveFailed("non-finite nodal displacement or reaction")
        displacements.append((ux, uy))
        reactions.append((rx, ry))

    element_stresses = []
    for element_index, (cell, _) in enumerate(elements):
        dndx, dndy, _ = _reference_gradients(
            points, cell, 0.0, 0.0, element_index)
        ux = [full_u[2 * node] for node in cell]
        uy = [full_u[2 * node + 1] for node in cell]
        try:
            exx = math.fsum(dndx[k] * ux[k] for k in range(4))
            eyy = math.fsum(dndy[k] * uy[k] for k in range(4))
            gamma_xy = math.fsum(
                dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(4))
        except (OverflowError, ValueError):
            raise SolveFailed(
                "element strain calculation overflowed f64") from None
        try:
            sxx = young * math.fsum((c11_u * exx, c12_u * eyy))
            syy = young * math.fsum((c12_u * exx, c11_u * eyy))
            sxy = young * (c33_u * gamma_xy)
            if plane_strain:
                szz = nu * math.fsum((sxx, syy))
            else:
                szz = 0.0
        except (OverflowError, ValueError):
            raise SolveFailed(
                "element stress calculation overflowed f64") from None
        if not all(math.isfinite(value)
                   for value in (sxx, syy, sxy, szz)):
            raise SolveFailed("non-finite element stress")
        von_mises = _von_mises(sxx, syy, szz, sxy)
        if not math.isfinite(von_mises):
            raise SolveFailed("non-finite element von Mises stress")
        element_stresses.append((sxx, syy, sxy, von_mises))

    try:
        fx_terms = []
        fy_terms = []
        mz_terms = []
        force_terms = []
        moment_terms = []
        for node, (x, y) in enumerate(points):
            fx = internal[2 * node]
            fy = internal[2 * node + 1]
            fx_terms.append(fx)
            fy_terms.append(fy)
            mz_terms.append(math.fsum((x * fy, -(y * fx))))
            force_terms.append(math.fsum((abs(fx), abs(fy))))
            moment_terms.append(math.fsum((abs(x * fy), abs(y * fx))))
        sum_fx = math.fsum(fx_terms)
        sum_fy = math.fsum(fy_terms)
        sum_mz = math.fsum(mz_terms)
        force_scale = math.fsum(force_terms)
        moment_scale = math.fsum(moment_terms)
        char_length = max(
            (max(abs(x), abs(y)) for x, y in points), default=1.0)
        moment_scale = max(moment_scale, force_scale * char_length)
    except (OverflowError, ValueError):
        raise SolveFailed(
            "global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value) for value in (
            sum_fx, sum_fy, sum_mz, force_scale, moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    force_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
    moment_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)
    if (abs(sum_fx) > force_tolerance
            or abs(sum_fy) > force_tolerance
            or abs(sum_mz) > moment_tolerance):
        raise SolveFailed("global equilibrium check failed")

    return Q4Result(
        displacements=tuple(displacements),
        reactions=tuple(reactions),
        element_stresses_Pa=tuple(element_stresses),
        relative_residual=relative_residual,
        equilibrium_N=max(abs(sum_fx), abs(sum_fy)),
        moment_equilibrium_N_m=abs(sum_mz),
        plane_strain=plane_strain,
        thickness_m=thickness,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )
