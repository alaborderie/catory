"""Quadratic 8-node serendipity quadrilateral (Q8) plane elasticity, pure Python.

This module provides a self-contained linear elastic finite element solver for
two-dimensional Q8 meshes in the standard VTK ``VTK_QUADRATIC_QUAD = 23`` node
ordering: the four counter-clockwise vertices followed by the four edge
midpoints ``(m01, m12, m23, m30)``.  The formulation is isoparametric with the
exact serendipity quadratic shape functions on the reference square
``[-1, 1]^2`` and 3x3 Gauss-Legendre quadrature.  Assembly, scaled Cholesky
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
from .q4 import MeshQ4, _validate_mesh_q4

DENSE_DOF_LIMIT = 300
VTK_QUADRATIC_QUAD = 23
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

# VTK_QUADRATIC_QUAD = 23 vertices on the reference square [-1, 1]^2.
_VERTEX_SIGNS = (
    (-1.0, -1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
)

# Edge midpoint reference positions in VTK order: m01, m12, m23, m30.
_HORIZONTAL_MIDS = ((4, -1.0), (6, 1.0))
_VERTICAL_MIDS = ((5, 1.0), (7, -1.0))
_EDGE_MIDPOINT_REFERENCE = (
    (0.0, -1.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
)

# 3x3 Gauss-Legendre quadrature on [-1, 1]^2 (exact through degree 5).
_GAUSS_COORD = math.sqrt(3.0 / 5.0)
_GAUSS_1D = (
    (-_GAUSS_COORD, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (_GAUSS_COORD, 5.0 / 9.0),
)
_GAUSS_QUADRATURE = tuple(
    (xi, eta, wxi * weta)
    for xi, wxi in _GAUSS_1D
    for eta, weta in _GAUSS_1D
)
_GAUSS_POINTS = tuple((xi, eta) for xi, eta, _ in _GAUSS_QUADRATURE)

# All four vertices, the four edge midpoints, the centroid and the 9 Gauss
# points are checked for a strictly positive Jacobian determinant.
_JACOBIAN_CHECK_POINTS = (
    _VERTEX_SIGNS
    + _EDGE_MIDPOINT_REFERENCE
    + ((0.0, 0.0),)
    + _GAUSS_POINTS
)

# Q4 reference check points used while promoting a Q4 mesh to Q8.
_Q4_GAUSS_COORD = 1.0 / math.sqrt(3.0)
_Q4_CHECK_POINTS = (
    _VERTEX_SIGNS
    + ((0.0, 0.0),)
    + tuple(
        (sx * _Q4_GAUSS_COORD, sy * _Q4_GAUSS_COORD)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    )
)


def _sum(terms, message):
    """Protected ``math.fsum`` converting numeric failures to ``SolveFailed``."""
    try:
        return math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(message) from None


@dataclass(frozen=True)
class MeshQ8:
    """Conforming quadratic serendipity quadrilateral mesh (VTK type 23).

    Each cell is ``(n0, n1, n2, n3, m01, m12, m23, m30)`` where the four
    vertices are listed counter-clockwise and ``mij`` is the midpoint node of
    edge ``(ni, nj)``.
    """

    points: tuple[tuple[float, float], ...]
    cells: tuple[
        tuple[int, int, int, int, int, int, int, int], ...
    ]


@dataclass(frozen=True)
class Q8Result:
    """Result of a static linear elastic Q8 analysis."""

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

        Cells use VTK type 23 (VTK_QUADRATIC_QUAD).  Symbolic links on the
        target path or any of its parent directories, as well as the shared
        heavy lock target ``/tmp/catory-heavy.lock``, are refused explicitly.
        """
        if not isinstance(mesh, MeshQ8):
            raise ModelError("mesh must be a catory.MeshQ8")
        points, cells = _validate_mesh_q8(mesh)
        _validate_result_arrays(self)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the Q8 result")
        if (len(self.displacements) != self.n_nodes
                or len(self.reactions) != self.n_nodes
                or len(self.element_stresses_Pa) != self.n_elements):
            raise ModelError("Q8 result arrays do not match its mesh counts")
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
            str(8 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUADRATIC_QUAD) for _ in cells) + "\n"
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
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        value = getattr(result, name)
        if type(value) is not int or not 0 <= value <= 10 ** 9:
            raise ModelError(
                f"{name} must be a non-negative integer no larger than 10**9")
    for name in ("relative_residual", "equilibrium_N",
                 "moment_equilibrium_N_m", "thickness_m"):
        if not _finite(getattr(result, name)):
            raise ModelError(f"non-finite {name} in Q8 result")
    if not result.thickness_m > 0.0:
        raise ModelError("thickness_m must be greater than zero in Q8 result")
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


def _validate_mesh_q8(mesh):
    if not isinstance(mesh, MeshQ8):
        raise ModelError("mesh must be a catory.MeshQ8")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid MeshQ8 storage, rebuild the mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no element")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("Q8 points must be (x, y) pairs")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        points.append((x, y))
    cells = []
    n_points = len(points)
    seen = set()
    for index, cell in enumerate(raw_cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 8:
            raise ModelError(
                f"element {index} must be an 8-node quadratic quadrilateral")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 8:
            raise ModelError(f"duplicate node in element {index}")
        key = tuple(sorted(nodes))
        if key in seen:
            raise ModelError(f"duplicate element {index}")
        seen.add(key)
        cells.append(nodes)
    return points, cells


def _q4_geometry_check(points, cell, element_index):
    """Refuse degenerate, concave or inverted Q4 elements before promotion."""
    x0, y0 = points[cell[0]]
    try:
        dxs = [points[node][0] - x0 for node in cell]
        dys = [points[node][1] - y0 for node in cell]
    except (OverflowError, TypeError):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates") from None
    if not all(math.isfinite(value) for value in dxs + dys):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates")
    length_scale = max(
        max(abs(value) for value in dxs),
        max(abs(value) for value in dys))
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    xs = [value / length_scale for value in dxs]
    ys = [value / length_scale for value in dys]
    for xi, eta in _Q4_CHECK_POINTS:
        dxi = []
        deta = []
        for sx, sy in _VERTEX_SIGNS:
            dxi.append(0.25 * sx * (1.0 + sy * eta))
            deta.append(0.25 * sy * (1.0 + sx * xi))
        dx_dxi = _sum(
            (dxi[k] * xs[k] for k in range(4)),
            f"element {element_index} Q4 Jacobian computation overflowed")
        dx_deta = _sum(
            (deta[k] * xs[k] for k in range(4)),
            f"element {element_index} Q4 Jacobian computation overflowed")
        dy_dxi = _sum(
            (dxi[k] * ys[k] for k in range(4)),
            f"element {element_index} Q4 Jacobian computation overflowed")
        dy_deta = _sum(
            (deta[k] * ys[k] for k in range(4)),
            f"element {element_index} Q4 Jacobian computation overflowed")
        det_hat = _sum(
            (dx_dxi * dy_deta, -(dy_dxi * dx_deta)),
            f"element {element_index} Q4 Jacobian computation overflowed")
        if not math.isfinite(det_hat) or det_hat <= 0.0:
            raise ModelError(
                f"element {element_index} has non-positive or non-finite "
                f"Jacobian determinant {det_hat!r} "
                "(degenerate, inverted or concave Q4 quadrilateral)")


def q4_to_q8(mesh: MeshQ4) -> MeshQ8:
    """Promote a conforming Q4 mesh to a conforming Q8 mesh.

    Original vertices keep indices ``0..n_q4-1``.  Each distinct undirected
    edge receives one midpoint node, created deterministically while walking
    the cells and their ``(n0, n1), (n1, n2), (n2, n3), (n3, n0)`` edges in
    order.  Shared edges reuse the same midpoint node.  The input mesh is never
    modified and every Q4 element is checked for a strictly positive Jacobian
    before promotion.
    """
    if not isinstance(mesh, MeshQ4):
        raise ModelError("mesh must be a catory.MeshQ4")
    points, cells4 = _validate_mesh_q4(mesh)
    for index, cell in enumerate(cells4):
        _q4_geometry_check(points, cell, index)

    midpoint_index = {}
    promoted_points = list(points)
    cells = []
    for n0, n1, n2, n3 in cells4:
        mids = []
        for a, b in ((n0, n1), (n1, n2), (n2, n3), (n3, n0)):
            key = (a, b) if a < b else (b, a)
            index = midpoint_index.get(key)
            if index is None:
                x0, y0 = promoted_points[a]
                x1, y1 = promoted_points[b]
                mx = (x0 + x1) / 2.0
                my = (y0 + y1) / 2.0
                if not (math.isfinite(mx) and math.isfinite(my)):
                    mx = 0.5 * x0 + 0.5 * x1
                    my = 0.5 * y0 + 0.5 * y1
                if not (math.isfinite(mx) and math.isfinite(my)):
                    raise ModelError(
                        "edge midpoint outside the finite floating-point range")
                index = len(promoted_points)
                promoted_points.append((mx, my))
                midpoint_index[key] = index
            mids.append(index)
        cells.append((n0, n1, n2, n3, mids[0], mids[1], mids[2], mids[3]))
    return MeshQ8(points=tuple(promoted_points), cells=tuple(cells))


def _natural_derivatives(xi, eta):
    dxi = [0.0] * 8
    deta = [0.0] * 8
    for k, (sx, sy) in enumerate(_VERTEX_SIGNS):
        dxi[k] = 0.25 * sx * (1.0 + sy * eta) * (2.0 * sx * xi + sy * eta)
        deta[k] = 0.25 * sy * (1.0 + sx * xi) * (sx * xi + 2.0 * sy * eta)
    for k, sy in _HORIZONTAL_MIDS:
        dxi[k] = -xi * (1.0 + sy * eta)
        deta[k] = 0.5 * sy * (1.0 - xi * xi)
    for k, sx in _VERTICAL_MIDS:
        dxi[k] = 0.5 * sx * (1.0 - eta * eta)
        deta[k] = -eta * (1.0 + sx * xi)
    return dxi, deta


def _reference_gradients_scaled(points, cell, xi, eta, element_index):
    """Recentered, length-scaled Q8 shape gradients and Jacobian determinant."""
    dxi, deta = _natural_derivatives(xi, eta)
    x0, y0 = points[cell[0]]
    try:
        dxs = [points[node][0] - x0 for node in cell]
        dys = [points[node][1] - y0 for node in cell]
    except (OverflowError, TypeError):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates") from None
    if not all(math.isfinite(value) for value in dxs + dys):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates")
    length_scale = max(
        max(abs(value) for value in dxs),
        max(abs(value) for value in dys))
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    xs = [value / length_scale for value in dxs]
    ys = [value / length_scale for value in dys]
    message = f"element {element_index} has a non-finite Jacobian"
    dx_dxi = _sum((dxi[k] * xs[k] for k in range(8)), message)
    dx_deta = _sum((deta[k] * xs[k] for k in range(8)), message)
    dy_dxi = _sum((dxi[k] * ys[k] for k in range(8)), message)
    dy_deta = _sum((deta[k] * ys[k] for k in range(8)), message)
    if not all(math.isfinite(value) for value in
               (dx_dxi, dx_deta, dy_dxi, dy_deta)):
        raise ModelError(message)
    det_hat = _sum(
        (dx_dxi * dy_deta, -(dy_dxi * dx_deta)),
        f"element {element_index} has a non-finite Jacobian")
    if not math.isfinite(det_hat) or det_hat <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det_hat!r} "
            "(degenerate, inverted or concave Q8 quadrilateral)")
    try:
        inv = 1.0 / det_hat
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            f"element {element_index} has a singular Jacobian") from None
    if not math.isfinite(inv):
        raise ModelError(
            f"element {element_index} has a non-finite inverse Jacobian")
    try:
        dndx_hat = tuple(
            _sum((dy_deta * dxi[k], -(dy_dxi * deta[k])),
                 f"element {element_index} has non-finite shape gradients")
            * inv
            for k in range(8))
        dndy_hat = tuple(
            _sum((-(dx_deta * dxi[k]), dx_dxi * deta[k]),
                 f"element {element_index} has non-finite shape gradients")
            * inv
            for k in range(8))
    except OverflowError:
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
        dndx = tuple(value / length_scale for value in dndx_hat)
        dndy = tuple(value / length_scale for value in dndy_hat)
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


_BERNSTEIN_SAMPLE_COORDS = (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0)
# Exact inverse of the 4x4 cubic Bernstein Vandermonde matrix at u = 0, 1/3, 2/3, 1.
_BERNSTEIN_INV = (
    (1.0, 0.0, 0.0, 0.0),
    (-5.0 / 6.0, 3.0, -1.5, 1.0 / 3.0),
    (1.0 / 3.0, -1.5, 3.0, -5.0 / 6.0),
    (0.0, 0.0, 0.0, 1.0),
)
_BERNSTEIN_MAX_DEPTH = 16
_BERNSTEIN_MAX_PATCHES = 4096


def _de_casteljau_split_1d(c0, c1, c2, c3):
    q0 = 0.5 * (c0 + c1)
    q1 = 0.5 * (c1 + c2)
    q2 = 0.5 * (c2 + c3)
    r0 = 0.5 * (q0 + q1)
    r1 = 0.5 * (q1 + q2)
    s0 = 0.5 * (r0 + r1)
    return (c0, q0, r0, s0), (s0, r1, q2, c3)


def _de_casteljau_subdivide_2d(patch):
    left_rows = []
    right_rows = []
    for row in patch:
        left, right = _de_casteljau_split_1d(*row)
        left_rows.append(left)
        right_rows.append(right)
    out = []
    for half in (left_rows, right_rows):
        bot_cols = []
        top_cols = []
        for j in range(4):
            bot, top = _de_casteljau_split_1d(
                half[0][j], half[1][j], half[2][j], half[3][j])
            bot_cols.append(bot)
            top_cols.append(top)
        for cols in (bot_cols, top_cols):
            out.append(tuple(
                tuple(cols[j][i] for j in range(4)) for i in range(4)))
    return out


def _certify_q8_jacobian_positive(points, cell, element_index):
    """Certify det J(xi, eta) > 0 everywhere on [-1, 1]^2 via bicubic Bernstein bounds.

    For a Q8 serendipity quad, det J_hat(xi, eta) is a polynomial of degree at
    most 3 in xi and at most 3 in eta.  Converting it to the 4x4 bicubic
    Bernstein-Bezier basis on [0, 1]^2 and applying adaptive de Casteljau
    subdivision certifies strict positivity over the entire closed square.
    """
    values = [[0.0] * 4 for _ in range(4)]
    for r, xi in enumerate(_BERNSTEIN_SAMPLE_COORDS):
        for s, eta in enumerate(_BERNSTEIN_SAMPLE_COORDS):
            _dx, _dy, det_hat, _ = _reference_gradients_scaled(
                points, cell, xi, eta, element_index)
            values[r][s] = det_hat
    # B = M^{-1} * V * (M^{-1})^T
    temp = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        inv_i = _BERNSTEIN_INV[i]
        for s in range(4):
            temp[i][s] = math.fsum(inv_i[r] * values[r][s] for r in range(4))
    bernstein = tuple(
        tuple(
            math.fsum(temp[i][s] * _BERNSTEIN_INV[j][s] for s in range(4))
            for j in range(4))
        for i in range(4))
    if not all(math.isfinite(val) for row in bernstein for val in row):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian")
    max_det = max(val for row in values for val in row)
    min_allowed = 1e-12 * max_det
    if min(val for row in bernstein for val in row) > min_allowed:
        return
    stack = [(bernstein, 0)]
    visited = 0
    while stack:
        patch, depth = stack.pop()
        visited += 1
        corners = (patch[0][0], patch[3][0], patch[0][3], patch[3][3])
        if any(not math.isfinite(c) or c <= min_allowed for c in corners):
            raise ModelError(
                f"element {element_index} has non-positive or singular Jacobian "
                "determinant inside [-1, 1]^2 (degenerate or locally inverted Q8 quad)")
        if min(val for row in patch for val in row) > min_allowed:
            continue
        if depth >= _BERNSTEIN_MAX_DEPTH or visited >= _BERNSTEIN_MAX_PATCHES:
            raise ModelError(
                f"element {element_index} Jacobian determinant could not be "
                "certified strictly positive everywhere on [-1, 1]^2 "
                "(degenerate or locally inverted Q8 quad)")
        for child in _de_casteljau_subdivide_2d(patch):
            stack.append((child, depth + 1))


def _element_stiffness(points, cell, c11, c12, c33, thickness, element_index,
                       *, young=1.0):
    _certify_q8_jacobian_positive(points, cell, element_index)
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
    for xi, eta, weight in _GAUSS_QUADRATURE:
        # Length scale cancels analytically in B^T D B * det(J) in 2D.
        dndx_hat, dndy_hat, det_hat, _ = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        bxx = [0.0] * 16
        byy = [0.0] * 16
        bxy = [0.0] * 16
        for k in range(8):
            bxx[2 * k] = dndx_hat[k]
            byy[2 * k + 1] = dndy_hat[k]
            bxy[2 * k] = dndy_hat[k]
            bxy[2 * k + 1] = dndx_hat[k]
        gauss_data.append((bxx, byy, bxy, det_hat, weight))
    stiffness = [[0.0] * 16 for _ in range(16)]
    try:
        for i in range(16):
            for j in range(16):
                terms = []
                for bxx, byy, bxy, det_hat, weight in gauss_data:
                    dbxx = _sum(
                        (c11_n * bxx[j], c12_n * byy[j]),
                        f"element {element_index} stiffness calculation "
                        "overflowed f64")
                    dbyy = _sum(
                        (c12_n * bxx[j], c11_n * byy[j]),
                        f"element {element_index} stiffness calculation "
                        "overflowed f64")
                    dbxy = c33_n * bxy[j]
                    integrand = _sum(
                        (bxx[i] * dbxx, byy[i] * dbyy, bxy[i] * dbxy),
                        f"element {element_index} stiffness calculation "
                        "overflowed f64")
                    terms.append(weight * det_hat * integrand)
                unit_entry = _sum(
                    terms,
                    f"element {element_index} stiffness calculation "
                    "overflowed f64")
                if not math.isfinite(unit_entry):
                    raise SolveFailed(
                        f"element {element_index} stiffness contains a "
                        "non-finite entry")
                if unit_entry == 0.0:
                    stiffness[i][j] = 0.0
                else:
                    um, ue = math.frexp(unit_entry)
                    stiffness[i][j] = math.ldexp(
                        um * scale_m, ue + scale_e)
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"element {element_index} stiffness calculation overflowed f64"
        ) from None
    if not all(math.isfinite(value)
               for row in stiffness for value in row):
        raise SolveFailed(
            f"element {element_index} stiffness contains a non-finite entry")
    max_entry = max(abs(value) for row in stiffness for value in row)
    if max_entry < sys.float_info.min * 1e6:
        raise SolveFailed(
            f"element {element_index} stiffness underflowed into subnormal f64 range")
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
        total = _sum(
            values,
            "summed nodal force outside the finite floating-point range")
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
        value = _sum(
            (a * b for a, b in zip(row, vector)),
            "matrix-vector product overflowed f64")
        if not math.isfinite(value):
            raise SolveFailed("matrix-vector product is not finite")
        out.append(value)
    return out


def _norm(vector):
    if not vector:
        return 0.0
    try:
        return math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf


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
        cx = _sum(
            (points[n][0] for n in component),
            "connected component has non-finite centroid coordinates"
        ) / len(component)
        cy = _sum(
            (points[n][1] for n in component),
            "connected component has non-finite centroid coordinates"
        ) / len(component)
        if not (math.isfinite(cx) and math.isfinite(cy)):
            raise ModelError(
                "connected component has non-finite centroid coordinates")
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


def solve_q8(
        mesh: MeshQ8,
        *,
        young_Pa: float,
        poisson: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs=(),
        nodal_forces=None,
) -> Q8Result:
    """Solve a 2D linear elastic Q8 problem (plane stress or plane strain).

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

    points, cells = _validate_mesh_q8(mesh)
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
        raise ModelError("static Q8 analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python Q8 solver "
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
        for i in range(16):
            gi = local_free[i]
            if gi < 0:
                continue
            row_terms = k_terms[gi]
            ke_i = ke[i]
            for j in range(16):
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
    for i in range(n_free):
        row_terms = k_terms[i]
        row = stiffness[i]
        for j in range(n_free):
            bucket = row_terms[j]
            if bucket is not None:
                row[j] = _sum(bucket, "stiffness matrix assembly overflowed f64")
        rhs[i] = _sum(rhs_terms[i], "load vector assembly overflowed f64")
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
        for j in range(n_free):
            if (stiffness[i][j] != 0.0
                    and abs(stiffness_scaled[i][j]) < sys.float_info.min):
                raise SolveFailed(
                    "scaled stiffness matrix entry underflowed to subnormal "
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
        residual_block = [
            _sum((b, -a), "residual computation overflowed f64")
            for a, b in zip(ku, rhs)]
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
    internal = [
        _sum(terms, "internal force assembly overflowed f64")
        for terms in internal_terms]
    if not all(math.isfinite(value) for value in internal):
        raise SolveFailed("non-finite internal nodal force")

    displacements = []
    reactions = []
    for node in range(n_nodes):
        ux, uy = full_u[2 * node], full_u[2 * node + 1]
        rx = _sum(
            (internal[2 * node], -external[2 * node]),
            "reaction computation overflowed f64")
        ry = _sum(
            (internal[2 * node + 1], -external[2 * node + 1]),
            "reaction computation overflowed f64")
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
        exx = _sum(
            (dndx[k] * ux[k] for k in range(8)),
            "element strain calculation overflowed f64")
        eyy = _sum(
            (dndy[k] * uy[k] for k in range(8)),
            "element strain calculation overflowed f64")
        gamma_xy = _sum(
            (term for k in range(8)
             for term in (dndy[k] * ux[k], dndx[k] * uy[k])),
            "element strain calculation overflowed f64")
        sxx = young * _sum(
            (c11_u * exx, c12_u * eyy),
            "element stress calculation overflowed f64")
        syy = young * _sum(
            (c12_u * exx, c11_u * eyy),
            "element stress calculation overflowed f64")
        sxy = young * (c33_u * gamma_xy)
        if plane_strain:
            szz = nu * _sum(
                (sxx, syy),
                "element stress calculation overflowed f64")
        else:
            szz = 0.0
        if not all(math.isfinite(value)
                   for value in (sxx, syy, sxy, szz)):
            raise SolveFailed("non-finite element stress")
        von_mises = _von_mises(sxx, syy, szz, sxy)
        if not math.isfinite(von_mises):
            raise SolveFailed("non-finite element von Mises stress")
        element_stresses.append((sxx, syy, sxy, von_mises))

    x0, y0 = points[0]
    fx_terms = []
    fy_terms = []
    mz_terms = []
    force_terms = []
    moment_terms = []
    char_length = 0.0
    for node, (x, y) in enumerate(points):
        arm_x = x - x0
        arm_y = y - y0
        if not math.isfinite(arm_x) or not math.isfinite(arm_y):
            raise SolveFailed("recentered moment arm overflowed f64")
        local_span = max(abs(arm_x), abs(arm_y))
        if local_span > char_length:
            char_length = local_span
        fx = internal[2 * node]
        fy = internal[2 * node + 1]
        fx_terms.append(fx)
        fy_terms.append(fy)
        mz_terms.append(_sum(
            (arm_x * fy, -(arm_y * fx)),
            "global equilibrium sum outside floating-point range"))
        force_terms.append(_sum(
            (abs(fx), abs(fy)),
            "global equilibrium sum outside floating-point range"))
        moment_terms.append(_sum(
            (abs(arm_x * fy), abs(arm_y * fx)),
            "global equilibrium sum outside floating-point range"))
    sum_fx = _sum(fx_terms, "global equilibrium sum outside floating-point range")
    sum_fy = _sum(fy_terms, "global equilibrium sum outside floating-point range")
    sum_mz = _sum(mz_terms, "global equilibrium sum outside floating-point range")
    force_scale = _sum(
        force_terms, "global equilibrium sum outside floating-point range")
    moment_scale = _sum(
        moment_terms, "global equilibrium sum outside floating-point range")
    if char_length == 0.0:
        char_length = 1.0
    try:
        moment_scale = max(moment_scale, force_scale * char_length)
    except OverflowError:
        raise SolveFailed(
            "global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value) for value in (
            sum_fx, sum_fy, sum_mz, force_scale, moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    force_tolerance = _EQUILIBRIUM_LIMIT * force_scale if force_scale > 0.0 else 0.0
    moment_tolerance = _EQUILIBRIUM_LIMIT * moment_scale if moment_scale > 0.0 else 0.0
    if (abs(sum_fx) > force_tolerance
            or abs(sum_fy) > force_tolerance
            or abs(sum_mz) > moment_tolerance):
        raise SolveFailed("global equilibrium check failed")

    return Q8Result(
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
