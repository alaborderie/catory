"""Linear 2D buckling of linear elastic T3 plane meshes.

The module is a pure-standard-library dense solver for small and moderate
two-dimensional meshes.  It performs the linear prebuckling analysis of the
exact T3 stiffness matrix (plane stress or plane strain), assembles the exact
constant-stress geometric stiffness matrix from the element stresses, and
solves the symmetric generalised eigenproblem

    (K_ff + lambda K_g_ff) phi = 0

through the Cholesky transformation K_ff = L L^T.  With mu = 1 / lambda the
problem becomes the standard symmetric eigenproblem

    (-L^-1 K_g_ff L^-T) y = mu y,

diagonalised by cyclic Jacobi rotations and back-transformed with
phi = L^-T y.  Positive load factors (compression in the direction of the
applied loading) correspond to positive mu; modes are sorted by increasing
lambda.  The dense solver is deliberately limited to 240 free DOFs and the
mesh is never modified.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import operator

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 240
_STATIC_RESIDUAL_LIMIT = 1e-10
_BUCKLING_RESIDUAL_LIMIT = 1e-10


@dataclass(frozen=True)
class BucklingMode2D:
    """One buckling mode normalised to max(|phi|) = 1."""

    mode_index: int
    load_factor: float
    displacements: tuple[tuple[float, float], ...]
    max_displacement_m: float
    relative_residual: float

    def to_dict(self):
        return {
            "mode_index": self.mode_index,
            "load_factor": self.load_factor,
            "displacements": [list(row) for row in self.displacements],
            "max_displacement_m": self.max_displacement_m,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class BucklingResult2D:
    """Result of a linear 2D buckling analysis."""

    modes: tuple[BucklingMode2D, ...]
    prebuckling_displacements: tuple[tuple[float, float], ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    plane_strain: bool

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "modes": [mode.to_dict() for mode in self.modes],
            "prebuckling_displacements": [
                list(row) for row in self.prebuckling_displacements
            ],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "plane_strain": self.plane_strain,
        }

    def write_vtu(self, mesh, path, mode_index=1, *, cell_groups=None):
        """Writes one buckling mode as a VTK XML unstructured grid."""
        from pathlib import Path
        from . import results
        if not isinstance(mesh, Mesh):
            raise ModelError("mesh must be a catory.Mesh")
        if type(mesh.dim) is not int or mesh.dim != 2:
            raise ModelError("buckling VTU export needs a 2D mesh")
        if len(mesh.points) != self.n_nodes or len(mesh.cells) != self.n_elements:
            raise ModelError("mesh size does not match the buckling result")
        if isinstance(mode_index, bool):
            raise ModelError(
                f"mode_index must be an integer ({type(mode_index).__name__})")
        try:
            index = operator.index(mode_index)
        except TypeError:
            raise ModelError(
                f"mode_index must be an integer ({type(mode_index).__name__})"
            ) from None
        if not 1 <= index <= len(self.modes):
            raise ModelError(
                f"mode_index is out of range 1..{len(self.modes)}")
        try:
            target = Path(path)
        except TypeError:
            raise ModelError(
                f"path must be a filesystem path ({type(path).__name__})"
            ) from None
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")
        mode = self.modes[index - 1]
        rows = [(ux, uy, 0.0) for ux, uy in mode.displacements]
        results._write_vtu(
            path, mesh,
            [("mode_displacement_m", rows, ("X", "Y", "Z"))],
            [],
            cell_groups=cell_groups,
            field_data={
                "mode_index": float(mode.mode_index),
                "load_factor": mode.load_factor,
                "max_displacement_m": mode.max_displacement_m,
                "relative_residual": mode.relative_residual,
            },
        )


def _validate_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 2:
        raise ModelError("buckling 2D analysis requires a 2D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("buckling analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("buckling 2D analysis requires 2D points")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        clean_points.append((x, y))
    clean_cells = []
    n_points = len(clean_points)
    for index, cell in enumerate(cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 3:
            raise ModelError(
                f"element {index} must be a triangle ({type(cell).__name__})")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 3:
            raise ModelError(f"duplicate node in element {index}")
        (x1, y1), (x2, y2), (x3, y3) = (
            clean_points[nodes[0]], clean_points[nodes[1]], clean_points[nodes[2]])
        area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if not math.isfinite(area) or area <= 0.0:
            raise ModelError(
                f"element {index} has non-positive or degenerate area")
        clean_cells.append(nodes)
    return clean_points, clean_cells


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
            f"{label} entries must be (node, axis) pairs ({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _check.index(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis)
    return (node, axis)


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes):
    """Normalises mappings or sequences of homogeneous `(node, axis)` constraints."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "buckling analysis requires homogeneous fixed displacements "
                    f"(value 0), got {number!r}")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of (node, axis) pairs"
            ) from None
    fixed = set()
    for entry in entries:
        fixed.add(_dof_from_entry(entry, n_nodes, "fixed_dofs"))
    return fixed


def _force_vector(raw, n_nodes, free_map, n_free):
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Mapping):
        raise ModelError("nodal_forces must be a mapping of (node, axis) to values")
    if len(raw) == 0:
        raise ModelError("nodal_forces must not be empty")
    forces = [0.0] * n_free
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        number = _check.number(value, "nodal_forces")
        index = free_map[dof[0] * 2 + dof[1]]
        if index >= 0:
            forces[index] += number
    for value in forces:
        if not math.isfinite(value):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry")
    if not any(value != 0.0 for value in forces):
        raise ModelError(
            "nodal_forces is zero on all free degrees of freedom")
    return forces


def _cholesky(matrix, label):
    n = len(matrix)
    L = [[0.0] * n for _ in range(n)]
    max_diag = max((abs(matrix[i][i]) for i in range(n)), default=0.0)
    for i in range(n):
        Li = L[i]
        row_i = matrix[i]
        for j in range(i + 1):
            Lj = L[j]
            s = row_i[j]
            for k in range(j):
                s -= Li[k] * Lj[k]
            if i == j:
                if (not math.isfinite(s) or not s > 0.0
                        or (max_diag > 0.0 and s <= 1e-14 * max_diag)):
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); a mechanism or unconstrained "
                        "rigid-body mode is present, check fixed_dofs")
                Li[j] = math.sqrt(s)
            else:
                Li[j] = s / Lj[j]
    return L


def _solve_lower_columns(L, B):
    n = len(L)
    X = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = list(B[i])
        Li = L[i]
        for k in range(i):
            factor = Li[k]
            if factor == 0.0:
                continue
            Xk = X[k]
            for col in range(n):
                row[col] -= factor * Xk[col]
        inv = 1.0 / Li[i]
        for col in range(n):
            row[col] *= inv
        X[i] = row
    return X


def _solve_lower_vector(L, b):
    n = len(b)
    x = [0.0] * n
    for i in range(n):
        s = b[i]
        Li = L[i]
        for k in range(i):
            s -= Li[k] * x[k]
        x[i] = s / Li[i]
    return x


def _solve_upper_transpose(L, b):
    n = len(b)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= L[k][i] * x[k]
        x[i] = s / L[i][i]
    return x


def _solve(L, b):
    return _solve_upper_transpose(L, _solve_lower_vector(L, b))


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


def _norm(vector):
    if not vector:
        return 0.0
    return math.hypot(*vector)


def _jacobi_eigen(A, tol):
    n = len(A)
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    scale = max((abs(value) for row in A for value in row), default=0.0)
    if scale == 0.0:
        return [0.0] * n, V
    threshold = max(tol, 1e-15) * scale
    max_sweeps = 100
    for _sweep in range(max_sweeps):
        for p in range(n - 1):
            Ap = A[p]
            for q in range(p + 1, n):
                apq = Ap[q]
                if apq == 0.0:
                    continue
                app = Ap[p]
                aqq = A[q][q]
                delta = aqq - app
                two = 2.0 * apq
                disc = math.hypot(delta, two)
                denom = delta + math.copysign(disc, delta) if delta != 0.0 else disc
                t = two / denom
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                h = t * apq
                Ap[p] = app - h
                A[q][q] = aqq + h
                Ap[q] = 0.0
                A[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    Ak = A[k]
                    akp = Ak[p]
                    akq = Ak[q]
                    new_p = c * akp - s * akq
                    new_q = s * akp + c * akq
                    Ak[p] = new_p
                    Ak[q] = new_q
                    A[p][k] = new_p
                    A[q][k] = new_q
                for row in V:
                    vp = row[p]
                    vq = row[q]
                    row[p] = c * vp - s * vq
                    row[q] = s * vp + c * vq
        off_max = 0.0
        for i in range(n - 1):
            Ai = A[i]
            for j in range(i + 1, n):
                value = abs(Ai[j])
                if value > off_max:
                    off_max = value
        if off_max <= threshold:
            return [A[i][i] for i in range(n)], V
    raise SolveFailed(
        "cyclic Jacobi eigensolver did not converge within 100 sweeps")


def _element_geometry(points, cell):
    (x1, y1), (x2, y2), (x3, y3) = (points[n] for n in cell)
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * area2
    inv = 1.0 / area2
    b = (
        (y2 - y3) * inv,
        (y3 - y1) * inv,
        (y1 - y2) * inv,
    )
    c = (
        (x3 - x2) * inv,
        (x1 - x3) * inv,
        (x2 - x1) * inv,
    )
    return area, b, c


def _elastic_matrix(young, poisson, plane_strain):
    if plane_strain:
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        return (
            factor * (1.0 - poisson),
            factor * poisson,
            factor * 0.5 * (1.0 - 2.0 * poisson),
        )
    factor = young / (1.0 - poisson * poisson)
    return (
        factor,
        factor * poisson,
        factor * 0.5 * (1.0 - poisson),
    )


def _element_stiffness(area, b, c, thickness, c11, c12, c33):
    # B is 3x6: rows xx, yy, xy; columns ux0, uy0, ux1, uy1, ux2, uy2.
    B = (
        (b[0], 0.0, b[1], 0.0, b[2], 0.0),
        (0.0, c[0], 0.0, c[1], 0.0, c[2]),
        (c[0], b[0], c[1], b[1], c[2], b[2]),
    )
    DB = [[0.0] * 6 for _ in range(3)]
    for j in range(6):
        b0, b1, b2 = B[0][j], B[1][j], B[2][j]
        DB[0][j] = c11 * b0 + c12 * b1
        DB[1][j] = c12 * b0 + c11 * b1
        DB[2][j] = c33 * b2
    scale = thickness * area
    Ke = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        b0, b1, b2 = B[0][i], B[1][i], B[2][i]
        row = Ke[i]
        for j in range(6):
            row[j] = scale * (b0 * DB[0][j] + b1 * DB[1][j] + b2 * DB[2][j])
    return Ke


def _symmetrise(matrix):
    n = len(matrix)
    return [[0.5 * (matrix[i][j] + matrix[j][i]) for j in range(n)]
            for i in range(n)]


def _all_finite(matrix):
    return all(math.isfinite(value) for row in matrix for value in row)


def _solve_dense(matrix, rhs):
    """Dense LU solve with partial pivoting; returns None when singular."""
    n = len(rhs)
    A = [list(row) for row in matrix]
    b = list(rhs)
    for col in range(n):
        pivot = col
        best = abs(A[col][col])
        for row_index in range(col + 1, n):
            value = abs(A[row_index][col])
            if value > best:
                best = value
                pivot = row_index
        if not math.isfinite(best) or best <= 1e-300:
            return None
        if pivot != col:
            A[col], A[pivot] = A[pivot], A[col]
            b[col], b[pivot] = b[pivot], b[col]
        pivot_row = A[col]
        pivot_value = pivot_row[col]
        for row_index in range(col + 1, n):
            row = A[row_index]
            factor = row[col] / pivot_value
            if factor == 0.0:
                continue
            row[col] = 0.0
            for k in range(col + 1, n):
                row[k] -= factor * pivot_row[k]
            b[row_index] -= factor * b[col]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        row = A[i]
        value = b[i]
        for j in range(i + 1, n):
            value -= row[j] * x[j]
        if row[i] == 0.0:
            return None
        x[i] = value / row[i]
    if not all(math.isfinite(value) for value in x):
        return None
    return x


def _scaled_relative_residual(vec_a, scale_b, vec_b):
    norm_a = _norm(vec_a)
    norm_b = _norm(vec_b)
    if not math.isfinite(norm_a) or not math.isfinite(norm_b):
        return math.inf
    term_b = abs(scale_b) * norm_b
    if not math.isfinite(term_b):
        s = max(norm_a, abs(scale_b), norm_b)
        if not math.isfinite(s) or s == 0.0:
            return math.inf
        inv = 0.5 / s
        a_s = [v * inv for v in vec_a]
        b_s = [(scale_b * inv) * v for v in vec_b]
        denom = _norm(a_s) + _norm(b_s)
        if denom == 0.0 or not math.isfinite(denom):
            return math.inf
        return _norm([x + y for x, y in zip(a_s, b_s)]) / denom
    s = max(norm_a, term_b)
    if s == 0.0:
        return 0.0
    inv = 0.5 / s
    a_s = [v * inv for v in vec_a]
    b_s = [v * (scale_b * inv) for v in vec_b]
    denom = _norm(a_s) + _norm(b_s)
    if denom == 0.0 or not math.isfinite(denom):
        return math.inf
    return _norm([x + y for x, y in zip(a_s, b_s)]) / denom


def _mode_residual(phi, lam, K, Kg):
    Kphi = _matvec(K, phi)
    Kgphi = _matvec(Kg, phi)
    return _scaled_relative_residual(Kphi, lam, Kgphi)


def _rayleigh_load_factor(phi, lam, K, Kg):
    """Rayleigh quotient -phi^T K phi / (phi^T K_g phi) when well defined."""
    Kphi = _matvec(K, phi)
    Kgphi = _matvec(Kg, phi)
    numerator = _dot(phi, Kphi)
    denominator = _dot(phi, Kgphi)
    if denominator == 0.0:
        return lam
    candidate = -numerator / denominator
    if math.isfinite(candidate) and candidate > 0.0:
        return candidate
    return lam


def _full_vector(values, free_map, n_nodes):
    rows = []
    for node in range(n_nodes):
        ux_index = free_map[2 * node]
        uy_index = free_map[2 * node + 1]
        ux = values[ux_index] if ux_index >= 0 else 0.0
        uy = values[uy_index] if uy_index >= 0 else 0.0
        rows.append((ux, uy))
    return tuple(rows)


def solve_buckling_2d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        nodal_forces: Mapping[tuple[int, str], float],
        n_modes: int = 4,
        tol: float = 1e-12,
) -> BucklingResult2D:
    """Solves the linear 2D T3 buckling eigenproblem.

    The prebuckling state is the linear elastic response to `nodal_forces`;
    the geometric stiffness is assembled from its constant element stresses.
    Returns the first `n_modes` positive load factors (compression in the
    direction of the applied loading) sorted by increasing load factor.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False ({type(plane_strain).__name__})")
    if isinstance(n_modes, bool):
        raise ModelError(
            f"n_modes must be a positive integer ({type(n_modes).__name__})")
    try:
        n_modes = operator.index(n_modes)
    except TypeError:
        raise ModelError(
            f"n_modes must be a positive integer ({type(n_modes).__name__})") from None
    if n_modes < 1:
        raise ModelError("n_modes must be at least 1")
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError(f"young_Pa must be greater than zero, got {young!r}")
    nu = _check.number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError(
            f"poisson must satisfy -1 < poisson < 0.5, got {nu!r}")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            f"poisson is too close to the singular limits -1 or 0.5, got {nu!r}")
    thickness = _check.number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError(
            f"thickness_m must be greater than zero, got {thickness!r}")
    tol = _check.number(tol, "tol")
    if not tol > 0.0:
        raise ModelError(f"tol must be greater than zero, got {tol!r}")
    if tol > 1.0:
        raise ModelError(f"tol must not exceed 1, got {tol!r}")

    points, cells = _validate_mesh(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes)
    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("buckling analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python buckling "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    forces = _force_vector(nodal_forces, n_nodes, free_map, n_free)
    c11, c12, c33 = _elastic_matrix(young, nu, plane_strain)

    geometry = []
    for cell in cells:
        geometry.append(_element_geometry(points, cell))

    # Step 1: linear prebuckling stiffness K_ff.
    K = [[0.0] * n_free for _ in range(n_free)]
    for cell, (area, b, c) in zip(cells, geometry):
        Ke = _element_stiffness(area, b, c, thickness, c11, c12, c33)
        local_free = []
        for node in cell:
            local_free.append(free_map[2 * node])
            local_free.append(free_map[2 * node + 1])
        for i in range(6):
            gi = local_free[i]
            if gi < 0:
                continue
            Ki = K[gi]
            Kei = Ke[i]
            for j in range(6):
                gj = local_free[j]
                if gj < 0:
                    continue
                Ki[gj] += Kei[j]
    K = _symmetrise(K)
    if not _all_finite(K):
        raise ModelError("assembled stiffness matrix K_ff has a non-finite entry")

    L = _cholesky(K, "stiffness matrix K_ff")
    u0 = _solve(L, forces)
    if not all(math.isfinite(value) for value in u0):
        raise SolveFailed("prebuckling displacement solution is not finite")
    Ku = _matvec(K, u0)
    static_residual = _scaled_relative_residual(Ku, -1.0, forces)
    if (not math.isfinite(static_residual)
            or static_residual > _STATIC_RESIDUAL_LIMIT):
        raise SolveFailed(
            f"prebuckling relative residual {static_residual!r} exceeds "
            f"{_STATIC_RESIDUAL_LIMIT}")

    # Step 2: constant element stresses and exact geometric stiffness K_g_ff.
    Kg = [[0.0] * n_free for _ in range(n_free)]
    for cell, (area, b, c) in zip(cells, geometry):
        local_ux = []
        local_uy = []
        for node in cell:
            ix = free_map[2 * node]
            iy = free_map[2 * node + 1]
            local_ux.append(u0[ix] if ix >= 0 else 0.0)
            local_uy.append(u0[iy] if iy >= 0 else 0.0)
        exx = math.fsum(b[i] * local_ux[i] for i in range(3))
        eyy = math.fsum(c[i] * local_uy[i] for i in range(3))
        gxy = math.fsum(c[i] * local_ux[i] + b[i] * local_uy[i]
                        for i in range(3))
        sxx = c11 * exx + c12 * eyy
        syy = c12 * exx + c11 * eyy
        sxy = c33 * gxy
        if not all(math.isfinite(value) for value in (sxx, syy, sxy)):
            raise SolveFailed("element stress is not finite")
        scale = thickness * area
        local_free = []
        for node in cell:
            local_free.append(free_map[2 * node])
            local_free.append(free_map[2 * node + 1])
        for i in range(3):
            gi_x = local_free[2 * i]
            gi_y = local_free[2 * i + 1]
            bi, ci = b[i], c[i]
            for j in range(3):
                gj_x = local_free[2 * j]
                gj_y = local_free[2 * j + 1]
                bj, cj = b[j], c[j]
                value = scale * (
                    sxx * bi * bj
                    + sxy * (bi * cj + ci * bj)
                    + syy * ci * cj
                )
                if gi_x >= 0 and gj_x >= 0:
                    Kg[gi_x][gj_x] += value
                if gi_y >= 0 and gj_y >= 0:
                    Kg[gi_y][gj_y] += value
    Kg = _symmetrise(Kg)
    if not _all_finite(Kg):
        raise ModelError(
            "assembled geometric stiffness matrix K_g_ff has a non-finite entry")

    # Step 3: standard symmetric eigenproblem A y = mu y with
    # A = -L^-1 K_g_ff L^-T and mu = 1 / lambda.
    C = _solve_lower_columns(L, Kg)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    A = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(A):
        raise SolveFailed("transformed buckling operator has a non-finite entry")

    raw_eigenvalues, V = _jacobi_eigen(A, tol)
    max_abs = max((abs(value) for value in raw_eigenvalues), default=0.0)
    if max_abs > 0.0:
        positive_threshold = 1e-12 * max_abs
        positive = [idx for idx in range(n_free)
                    if raw_eigenvalues[idx] > positive_threshold]
    else:
        positive = []
    positive.sort(key=lambda idx: (-raw_eigenvalues[idx], idx))
    if len(positive) < n_modes:
        raise ModelError(
            "fewer than n_modes positive buckling modes exist")
    chosen = positive[:n_modes]

    modes = []
    for mode_number, idx in enumerate(chosen, 1):
        mu = raw_eigenvalues[idx]
        if not math.isfinite(mu) or mu <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        lam = 1.0 / mu
        if not math.isfinite(lam) or lam <= 0.0:
            raise SolveFailed(
                f"invalid load factor for mode {mode_number}")
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L, y)
        lam = _rayleigh_load_factor(phi, lam, K, Kg)
        residual = _mode_residual(phi, lam, K, Kg)
        # Bordered Newton refinement against the exact assembled matrices.
        # The Cholesky transformation carries a roundoff floor that grows
        # with the stiffness condition number; one or two bordered corrections
        # recover the residual to machine precision without changing the mode.
        for _ in range(3):
            if not math.isfinite(residual) or residual <= 1e-13:
                break
            Kphi = _matvec(K, phi)
            Kgphi = _matvec(Kg, phi)
            residual_vector = [a + lam * b for a, b in zip(Kphi, Kgphi)]
            anchor = 0
            anchor_value = abs(phi[0])
            for i in range(1, n_free):
                value = abs(phi[i])
                if value > anchor_value:
                    anchor_value = value
                    anchor = i
            bordered = []
            for i in range(n_free):
                Ki = K[i]
                Kgi = Kg[i]
                bordered.append(
                    [Ki[j] + lam * Kgi[j] for j in range(n_free)]
                    + [Kgphi[i]])
            bordered.append(
                [1.0 if j == anchor else 0.0 for j in range(n_free)] + [0.0])
            rhs = [-value for value in residual_vector] + [0.0]
            correction = _solve_dense(bordered, rhs)
            if correction is None:
                break
            candidate_phi = [phi[i] + correction[i] for i in range(n_free)]
            candidate_lam = lam + correction[n_free]
            if not math.isfinite(candidate_lam) or candidate_lam <= 0.0:
                break
            candidate_residual = _mode_residual(
                candidate_phi, candidate_lam, K, Kg)
            if (not math.isfinite(candidate_residual)
                    or candidate_residual >= residual):
                break
            phi = candidate_phi
            lam = candidate_lam
            residual = candidate_residual
        if not math.isfinite(residual) or residual > _BUCKLING_RESIDUAL_LIMIT:
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")
        max_component = max((abs(value) for value in phi), default=0.0)
        if not math.isfinite(max_component) or max_component <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} has an invalid maximum component")
        scale = 1.0 / max_component
        phi = [value * scale for value in phi]
        biggest = 0
        best = abs(phi[0])
        for i in range(1, n_free):
            value = abs(phi[i])
            if value > best:
                best = value
                biggest = i
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        residual = _mode_residual(phi, lam, K, Kg)
        if not math.isfinite(residual) or residual > _BUCKLING_RESIDUAL_LIMIT:
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")
        full = _full_vector(phi, free_map, n_nodes)
        max_displacement = max(
            (math.hypot(ux, uy) for ux, uy in full), default=0.0)
        modes.append(BucklingMode2D(
            mode_index=mode_number,
            load_factor=lam,
            displacements=full,
            max_displacement_m=max_displacement,
            relative_residual=residual,
        ))

    return BucklingResult2D(
        modes=tuple(modes),
        prebuckling_displacements=_full_vector(u0, free_map, n_nodes),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        plane_strain=plane_strain,
    )
