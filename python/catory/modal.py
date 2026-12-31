"""Free-vibration modal analysis of linear elastic T3 plane meshes.

The module is a pure-standard-library dense eigensolver for small and
moderate two-dimensional meshes. It assembles the exact T3 stiffness matrix
(plane stress or plane strain) and either a consistent or a lumped mass
matrix, reduces to the free degrees of freedom, then solves the symmetric
generalised eigenproblem

    K_ff phi = omega^2 M_ff phi

through a Cholesky transformation M_ff = L L^T, cyclic Jacobi
diagonalisation of A = L^-1 K_ff L^-T, and back-transformation
phi = L^-T y.  The dense solver is deliberately limited to 240 free DOFs:
beyond that size a sparse solver is required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import operator
import sys

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 240
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10


@dataclass(frozen=True)
class ModeShape:
    """One mass-normalised free-vibration mode."""

    mode_index: int
    frequency_hz: float
    omega_rad_s: float
    eigenvalue: float
    displacements: tuple[tuple[float, float], ...]
    max_displacement_m: float
    modal_mass_kg: float
    relative_residual: float

    def to_dict(self):
        return {
            "mode_index": self.mode_index,
            "frequency_hz": self.frequency_hz,
            "omega_rad_s": self.omega_rad_s,
            "eigenvalue": self.eigenvalue,
            "displacements": [list(row) for row in self.displacements],
            "max_displacement_m": self.max_displacement_m,
            "modal_mass_kg": self.modal_mass_kg,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class ModalResult:
    """Result of a 2D free-vibration analysis."""

    modes: tuple[ModeShape, ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    plane_strain: bool
    mass_formulation: str
    total_mass_kg: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "modes": [mode.to_dict() for mode in self.modes],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "plane_strain": self.plane_strain,
            "mass_formulation": self.mass_formulation,
            "total_mass_kg": self.total_mass_kg,
        }

    def write_vtu(self, mesh, path, mode_index=1, *, cell_groups=None):
        """Writes one mode shape as a VTK XML unstructured grid."""
        from pathlib import Path
        from . import results
        if not isinstance(mesh, Mesh):
            raise ModelError("mesh must be a catory.Mesh")
        if mesh.dim != 2:
            raise ModelError("modal VTU export needs a 2D mesh")
        if len(mesh.points) != self.n_nodes or len(mesh.cells) != self.n_elements:
            raise ModelError("mesh size does not match the modal result")
        if isinstance(mode_index, bool):
            raise ModelError(f"mode_index must be an integer ({type(mode_index).__name__})")
        try:
            index = operator.index(mode_index)
        except TypeError:
            raise ModelError(
                f"mode_index must be an integer ({type(mode_index).__name__})") from None
        if not 1 <= index <= len(self.modes):
            raise ModelError(
                f"mode_index is out of range 1..{len(self.modes)}")
        target = Path(path)
        if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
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
                "frequency_hz": mode.frequency_hz,
                "omega_rad_s": mode.omega_rad_s,
                "eigenvalue": mode.eigenvalue,
            },
        )


def _validate_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 2:
        raise ModelError("modal 2D analysis requires a 2D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("modal analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("modal 2D analysis requires 2D points")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        clean_points.append((x, y))
    clean_cells = []
    n_points = len(clean_points)
    for index, cell in enumerate(cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 3:
            raise ModelError(
                f"element {index} must be a triangle, got {cell!r}")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 3:
            raise ModelError(f"duplicate node in element {index}")
        (x1, y1), (x2, y2), (x3, y3) = (
            clean_points[nodes[0]], clean_points[nodes[1]], clean_points[nodes[2]])
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = 0.5 * area2
        if not math.isfinite(area) or area <= 0.0:
            raise ModelError(
                f"element {index} has non-positive or degenerate area {area!r}")
        clean_cells.append(nodes)
    return clean_points, clean_cells


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes):
    """Normalise mappings or sequences of `(node, axis)` constraints."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError("fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "modal analysis requires homogeneous fixed displacements (value 0), "
                    f"got {number!r}")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of (node, axis) pairs") from None
    fixed = {}
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError(f"invalid fixed_dofs entry {entry!r}")
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ModelError(
                f"fixed_dofs entries must be (node, axis) pairs, got {entry!r}")
        raw_node, raw_axis = entry
        node = _check.index(raw_node, n_nodes, "node")
        if isinstance(raw_axis, str):
            if raw_axis not in ("x", "y"):
                raise ModelError(
                    f"fixed_dofs axis must be 'x' or 'y', got {raw_axis!r}")
            axis = 0 if raw_axis == "x" else 1
        else:
            if isinstance(raw_axis, bool):
                raise ModelError(
                    f"fixed_dofs axis must be 'x', 'y', 0 or 1, got {raw_axis!r}")
            try:
                axis = operator.index(raw_axis)
            except TypeError:
                raise ModelError(
                    f"fixed_dofs axis must be 'x', 'y', 0 or 1, got {raw_axis!r}") from None
            if axis not in (0, 1):
                raise ModelError(
                    f"fixed_dofs axis must be 'x', 'y', 0 or 1, got {raw_axis!r}")
        fixed[(node, axis)] = 0.0
    return fixed


def _element_stiffness(points, cell, young, poisson, thickness, plane_strain):
    (x1, y1), (x2, y2), (x3, y3) = (points[n] for n in cell)
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * area2
    b = (y2 - y3, y3 - y1, y1 - y2)
    c = (x3 - x2, x1 - x3, x2 - x1)
    inv = 1.0 / area2
    # B is 3x6: rows xx, yy, xy; columns ux1, uy1, ux2, uy2, ux3, uy3.
    B = (
        (b[0] * inv, 0.0, b[1] * inv, 0.0, b[2] * inv, 0.0),
        (0.0, c[0] * inv, 0.0, c[1] * inv, 0.0, c[2] * inv),
        (c[0] * inv, b[0] * inv, c[1] * inv, b[1] * inv,
         c[2] * inv, b[2] * inv),
    )
    if plane_strain:
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        c11 = factor * (1.0 - poisson)
        c12 = factor * poisson
        c33 = factor * 0.5 * (1.0 - 2.0 * poisson)
    else:
        factor = young / (1.0 - poisson * poisson)
        c11 = factor
        c12 = factor * poisson
        c33 = factor * 0.5 * (1.0 - poisson)
    # D * B (3x6)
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


def _assemble(points, cells, young, poisson, density, thickness, plane_strain,
              mass_formulation, free_map, n_free):
    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    total_area_terms = []
    for cell in cells:
        (x1, y1), (x2, y2), (x3, y3) = (points[n] for n in cell)
        area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        total_area_terms.append(area)
        Ke = _element_stiffness(
            points, cell, young, poisson, thickness, plane_strain)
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
        mass = density * thickness * area
        if mass_formulation == "consistent":
            for a in range(3):
                for b in range(3):
                    factor = mass * (2.0 if a == b else 1.0) / 12.0
                    for axis in (0, 1):
                        gi = local_free[2 * a + axis]
                        if gi < 0:
                            continue
                        gj = local_free[2 * b + axis]
                        if gj < 0:
                            continue
                        M[gi][gj] += factor
        else:  # lumped
            factor = mass / 3.0
            for i in range(6):
                gi = local_free[i]
                if gi >= 0:
                    M[gi][gi] += factor
    try:
        total_area = math.fsum(total_area_terms)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range"
        ) from None
    total_mass = density * thickness * total_area
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError("total_mass_kg is outside the finite positive f64 range")
    return K, M, total_mass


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
                        f"(pivot {s!r} at DOF {i}); a mechanism or unconstrained "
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


def _jacobi_eigen(A, tol):
    n = len(A)
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    max_sweeps = 100
    for _sweep in range(max_sweeps):
        min_diag = min(abs(A[i][i]) for i in range(n))
        threshold = tol * max(min_diag, 1e-300)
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
    return math.hypot(*vector)


def _dot(a, b):
    try:
        value = math.fsum(x * y for x, y in zip(a, b))
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


def solve_modal_2d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
) -> ModalResult:
    """Solves the free-vibration eigenproblem of a linear elastic T3 mesh.

    Returns the first `n_modes` mass-normalised modes sorted by increasing
    frequency. All parameters are validated eagerly; mechanisms, non-positive
    or degenerate elements, invalid material parameters and meshes above 240
    free DOFs raise ModelError.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False ({type(plane_strain).__name__})")
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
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
    density = _check.number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError(
            f"density_kg_m3 must be greater than zero, got {density!r}")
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
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python modal solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")
    if n_free == 0:
        raise ModelError("modal analysis needs at least one free DOF")

    K, M, total_mass = _assemble(
        points, cells, young, nu, density, thickness, plane_strain,
        mass_formulation, free_map, n_free)

    k_scale = max(abs(K[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    K_scaled = [[value / k_scale for value in row] for row in K]
    L_stiff = _cholesky(K_scaled, "stiffness matrix K_ff")
    if min(L_stiff[i][i] * L_stiff[i][i] for i in range(n_free)) <= 1e-12:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")

    L_mass = _cholesky(M, "mass matrix M_ff")
    # A = L^-1 K L^-T, computed as Y = L^-1 (L^-1 K)^T.
    C = _solve_lower_columns(L_mass, K)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L_mass, CT)
    A = [[0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]

    raw_eigenvalues, V = _jacobi_eigen(A, tol)
    order = sorted(range(n_free), key=lambda idx: (raw_eigenvalues[idx], idx))
    eigenvalues = [raw_eigenvalues[idx] for idx in order]
    max_eig = max(eigenvalues)
    smallest = eigenvalues[0]
    if not math.isfinite(smallest) or smallest <= 0.0:
        raise ModelError(
            "stiffness matrix has a non-positive eigenvalue; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if max_eig > 0.0 and smallest <= 1e-12 * max_eig:
        raise ModelError(
            "stiffness matrix is numerically semi-definite (near-zero "
            f"eigenvalue {smallest!r}); a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")

    chosen = order[:n_modes]
    free_displacements = []
    eigenvalue_list = []
    residuals = []
    for position, idx in enumerate(chosen, 1):
        lam = raw_eigenvalues[idx]
        if not math.isfinite(lam) or lam <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive eigenvalue; "
                "check for a mechanism")
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L_mass, y)
        Mphi = _matvec(M, phi)
        mu = _dot(phi, Mphi)
        if not math.isfinite(mu) or not mu > 0.0:
            raise SolveFailed(f"invalid modal mass {mu!r} for mode {position}")
        scale = 1.0 / math.sqrt(mu)
        phi = [value * scale for value in phi]
        Kphi = _matvec(K, phi)
        Mphi = _matvec(M, phi)
        lam = _dot(phi, Kphi)
        denom = _norm(Kphi) + lam * _norm(Mphi)
        residual = _norm([a - lam * b for a, b in zip(Kphi, Mphi)]) / denom
        # Up to two spectral refinement steps in the transformed coordinates
        # remove the roundoff left by the Cholesky triangular solves when the
        # eigenvalue spectrum spans many decades.
        for _ in range(2):
            if math.isfinite(residual) and residual <= 1e-12:
                break
            residual_vector = [a - lam * b for a, b in zip(Kphi, Mphi)]
            z = _solve_lower_vector(L_mass, residual_vector)
            correction = [0.0] * n_free
            scale_eig = max(abs(lam), 1e-300)
            for k in range(n_free):
                if k == idx:
                    continue
                difference = raw_eigenvalues[k] - lam
                if abs(difference) <= 1e-12 * scale_eig:
                    continue
                column = [V[i][k] for i in range(n_free)]
                coefficient = -_dot(column, z) / difference
                if coefficient != 0.0:
                    for i in range(n_free):
                        correction[i] += coefficient * column[i]
            for i in range(n_free):
                y[i] += correction[i]
            phi = _solve_upper_transpose(L_mass, y)
            Mphi = _matvec(M, phi)
            mu = _dot(phi, Mphi)
            if not math.isfinite(mu) or not mu > 0.0:
                raise SolveFailed(f"invalid modal mass {mu!r} for mode {position}")
            scale = 1.0 / math.sqrt(mu)
            phi = [value * scale for value in phi]
            Kphi = _matvec(K, phi)
            Mphi = _matvec(M, phi)
            lam = _dot(phi, Kphi)
            denom = _norm(Kphi) + lam * _norm(Mphi)
            residual = _norm([a - lam * b for a, b in zip(Kphi, Mphi)]) / denom
        if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"mode {position} relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")
        # Deterministic sign: the largest-magnitude component is positive.
        biggest = 0
        best = abs(phi[0])
        for i in range(1, n_free):
            value = abs(phi[i])
            if value > best:
                best = value
                biggest = i
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        free_displacements.append(phi)
        eigenvalue_list.append(lam)
        residuals.append(residual)

    # Pairwise M-orthogonality check on the final normalised vectors.
    for i in range(n_modes):
        Mphi_i = _matvec(M, free_displacements[i])
        for j in range(i, n_modes):
            value = _dot(free_displacements[j], Mphi_i)
            target = 1.0 if i == j else 0.0
            if abs(value - target) > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} are not M-orthonormal "
                    f"(inner product {value!r})")

    modes = []
    for mode_number, (lam, phi, residual) in enumerate(
            zip(eigenvalue_list, free_displacements, residuals), 1):
        omega = math.sqrt(lam)
        frequency = omega / (2.0 * math.pi)
        full = []
        max_disp = 0.0
        for node in range(n_nodes):
            ux_index = free_map[2 * node]
            uy_index = free_map[2 * node + 1]
            ux = phi[ux_index] if ux_index >= 0 else 0.0
            uy = phi[uy_index] if uy_index >= 0 else 0.0
            full.append((ux, uy))
            magnitude = math.hypot(ux, uy)
            if magnitude > max_disp:
                max_disp = magnitude
        modes.append(ModeShape(
            mode_index=mode_number,
            frequency_hz=frequency,
            omega_rad_s=omega,
            eigenvalue=lam,
            displacements=tuple(full),
            max_displacement_m=max_disp,
            modal_mass_kg=1.0,
            relative_residual=residual,
        ))

    return ModalResult(
        modes=tuple(modes),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        plane_strain=plane_strain,
        mass_formulation=mass_formulation,
        total_mass_kg=total_mass,
    )


def modal_2d_from_model(
        model,
        *,
        density_kg_m3: float,
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
) -> ModalResult:
    """Runs a 2D modal analysis from a linear elastic `PlaneModel`."""
    from .models import PlaneModel
    if not isinstance(model, PlaneModel):
        raise ModelError("modal_2d_from_model needs a catory.PlaneModel")
    model._require_geometry()
    if getattr(model, "axisymmetric", False):
        raise ModelError(
            "modal_2d_from_model does not support axisymmetric PlaneModel")
    if (model._hyperelastic or model._plastic is not None
            or model._plastic_elements or model._mazars is not None
            or model._at2 is not None or model._frictions
            or getattr(model, "_thermal", None) is not None):
        raise ModelError(
            "modal analysis requires a linear elastic PlaneModel without "
            "plasticity, damage, hyperelasticity, friction or thermal expansion")
    if model._materials:
        raise ModelError(
            "modal_2d_from_model requires a uniform material; per-cell "
            "material overrides are not supported")
    fixed = []
    for (node, axis), value in model._fixed.items():
        if value != 0.0:
            raise ModelError(
                "modal analysis requires homogeneous fixed displacements (value 0), "
                f"got {value!r} for node {node} axis {'xy'[axis]!r}")
        fixed.append((node, "xy"[axis]))
    return solve_modal_2d(
        model.mesh,
        young_Pa=model.young,
        poisson=model.poisson,
        density_kg_m3=density_kg_m3,
        thickness_m=model.thickness,
        plane_strain=model.plane_strain,
        fixed_dofs=fixed,
        n_modes=n_modes,
        mass_formulation=mass_formulation,
        tol=tol,
    )
