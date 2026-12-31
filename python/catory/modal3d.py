"""Free-vibration modal analysis of linear elastic T4 solid meshes.

The module is a pure-standard-library dense eigensolver for small and
moderate three-dimensional meshes. It assembles the exact T4 stiffness matrix
from the 3D isotropic Hooke law and either a consistent or a lumped mass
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
from pathlib import Path

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 240
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10


@dataclass(frozen=True)
class ModeShape3D:
    """One mass-normalised 3D free-vibration mode."""

    mode_index: int
    frequency_hz: float
    omega_rad_s: float
    eigenvalue: float
    displacements: tuple[tuple[float, float, float], ...]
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
class ModalResult3D:
    """Result of a 3D free-vibration analysis."""

    modes: tuple[ModeShape3D, ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    total_mass_kg: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "modes": [mode.to_dict() for mode in self.modes],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "total_mass_kg": self.total_mass_kg,
        }

    def write_vtu(self, mesh, path, mode_index=1, *, cell_groups=None):
        """Writes one mode shape as a VTK XML unstructured grid."""
        from . import results
        if not isinstance(mesh, Mesh):
            raise ModelError("mesh must be a catory.Mesh")
        if type(mesh.dim) is not int or mesh.dim != 3:
            raise ModelError("modal 3D VTU export needs a 3D mesh")
        if len(mesh.points) != self.n_nodes or len(mesh.cells) != self.n_elements:
            raise ModelError("mesh size does not match the modal result")
        if isinstance(mode_index, bool):
            raise ModelError(
                f"mode_index must be an integer ({type(mode_index).__name__})")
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
        results._write_vtu(
            path, mesh,
            [("mode_displacement_m", mode.displacements, ("X", "Y", "Z"))],
            [],
            cell_groups=cell_groups,
            field_data={
                "mode_index": float(mode.mode_index),
                "frequency_hz": mode.frequency_hz,
                "omega_rad_s": mode.omega_rad_s,
                "eigenvalue": mode.eigenvalue,
            },
        )


def _index_value(value, count, name):
    """A 0-based index below `count`, without formatting the raw value."""
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if not 0 <= result < count:
        raise ModelError(f"{name} index is out of range 0..{count - 1}")
    return int(result)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _tetrahedron_geometry(points, nodes, index):
    """Returns normalised shape gradients, volume and stiffness scale.

    The geometry is built from edges divided by the largest edge component,
    as in the Blood solid solver, so extreme coordinates do not overflow in
    the intermediate cross products.  Either vertex orientation is accepted.
    """
    first = points[nodes[0]]
    edges = []
    for other in nodes[1:]:
        point = points[other]
        edge = (point[0] - first[0], point[1] - first[1],
                point[2] - first[2])
        if not all(math.isfinite(value) for value in edge):
            raise ModelError(
                f"element {index} has a non-finite edge vector or volume")
        edges.append(edge)
    size = max(abs(value) for edge in edges for value in edge)
    if not math.isfinite(size) or not size > 0.0:
        raise ModelError(
            f"element {index} has non-positive or non-finite volume")
    e0, e1, e2 = (
        tuple(value / size for value in edge) for edge in edges)
    faces = (
        _cross(e1, e2),
        _cross(e2, e0),
        _cross(e0, e1),
    )
    six = math.fsum(e0[a] * faces[0][a] for a in range(3))
    if not math.isfinite(six) or six == 0.0:
        raise ModelError(
            f"element {index} has non-positive or degenerate volume")
    vol_norm = abs(six) / 6.0
    volume = vol_norm * size * size * size
    if not math.isfinite(volume) or not volume > 0.0:
        raise ModelError(
            f"element {index} has non-positive or non-finite volume")
    gradients = [[0.0, 0.0, 0.0] for _ in range(4)]
    for i in range(3):
        for axis in range(3):
            value = faces[i][axis] / six
            if not math.isfinite(value):
                raise ModelError(
                    f"element {index} has non-finite shape gradients or volume")
            gradients[i + 1][axis] = value
            gradients[0][axis] -= value
    for row in gradients:
        if not all(math.isfinite(value) for value in row):
            raise ModelError(
                f"element {index} has non-finite shape gradients or volume")
    stiffness_scale = vol_norm * size
    if not math.isfinite(stiffness_scale) or not stiffness_scale > 0.0:
        raise ModelError(
            f"element {index} has non-finite stiffness scale or volume")
    return tuple(tuple(row) for row in gradients), volume, stiffness_scale


def _validate_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 3:
        raise ModelError("modal 3D analysis requires a 3D mesh")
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
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("modal 3D analysis requires 3D points")
        clean_points.append((
            _check.number(point[0], "coordinate"),
            _check.number(point[1], "coordinate"),
            _check.number(point[2], "coordinate"),
        ))
    n_points = len(clean_points)
    clean_cells = []
    geometry = []
    for index, cell in enumerate(cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 4:
            raise ModelError(
                f"element {index} must be a tetrahedron "
                f"({type(cell).__name__})")
        nodes = tuple(_index_value(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 4:
            raise ModelError(f"duplicate node in element {index}")
        g, volume, scale = _tetrahedron_geometry(clean_points, nodes, index)
        clean_cells.append(nodes)
        geometry.append((nodes, g, volume, scale))
    return clean_points, clean_cells, geometry


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes):
    """Normalise mappings or sequences of `(node, axis)` constraints."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "modal analysis requires homogeneous fixed displacements "
                    "(value 0)")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
    fixed = {}
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError("invalid fixed_dofs entry")
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ModelError(
                "fixed_dofs entries must be (node, axis) pairs")
        raw_node, raw_axis = entry
        node = _index_value(raw_node, n_nodes, "node")
        if isinstance(raw_axis, str):
            if raw_axis not in ("x", "y", "z"):
                raise ModelError(
                    "fixed_dofs axis must be 'x', 'y', 'z', 0, 1 or 2")
            axis = "xyz".index(raw_axis)
        else:
            if isinstance(raw_axis, bool):
                raise ModelError(
                    "fixed_dofs axis must be 'x', 'y', 'z', 0, 1 or 2")
            try:
                axis = operator.index(raw_axis)
            except TypeError:
                raise ModelError(
                    "fixed_dofs axis must be 'x', 'y', 'z', 0, 1 or 2") from None
            if axis not in (0, 1, 2):
                raise ModelError(
                    "fixed_dofs axis must be 'x', 'y', 'z', 0, 1 or 2")
        fixed[(node, int(axis))] = 0.0
    return fixed


def _assemble(geometry, young, poisson, density, mass_formulation,
              free_map, n_free):
    total_volume_terms = [item[2] for item in geometry]
    try:
        total_volume = math.fsum(total_volume_terms)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range"
        ) from None
    total_mass = density * total_volume
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")

    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    if not (math.isfinite(lam) and math.isfinite(mu)):
        raise ModelError(
            "elastic constants are outside the finite f64 range")

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for nodes, gradients, volume, scale in geometry:
        local_free = []
        for node in nodes:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        # Element stiffness: K_e = V B^T D B in the compact node form
        # V * (lambda g_i[a] g_j[b] + mu g_i[b] g_j[a]
        #      + delta_ab mu (g_i . g_j)).
        dots = [[math.fsum(gradients[a][k] * gradients[b][k]
                           for k in range(3))
                 for b in range(4)] for a in range(4)]
        for i in range(12):
            gi_index = local_free[i]
            if gi_index < 0:
                continue
            node_i = i // 3
            axis_i = i % 3
            gi = gradients[node_i]
            Ki = K[gi_index]
            for j in range(12):
                gj_index = local_free[j]
                if gj_index < 0:
                    continue
                node_j = j // 3
                axis_j = j % 3
                gj = gradients[node_j]
                value = lam * gi[axis_i] * gj[axis_j]
                value += mu * gi[axis_j] * gj[axis_i]
                if axis_i == axis_j:
                    value += mu * dots[node_i][node_j]
                Ki[gj_index] += scale * value

        mass = density * volume
        if not math.isfinite(mass) or not mass > 0.0:
            raise ModelError(
                "total_mass_kg is outside the finite positive f64 range")
        if mass_formulation == "consistent":
            for a in range(4):
                for b in range(4):
                    factor = mass * (2.0 if a == b else 1.0) / 20.0
                    for axis in range(3):
                        gi_index = local_free[3 * a + axis]
                        gj_index = local_free[3 * b + axis]
                        if gi_index >= 0 and gj_index >= 0:
                            M[gi_index][gj_index] += factor
        else:  # lumped
            factor = mass / 4.0
            for i in range(12):
                gi_index = local_free[i]
                if gi_index >= 0:
                    M[gi_index][gi_index] += factor
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise ModelError(
                    f"assembled {label} has non-finite entries")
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
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def _norm(vector):
    return math.hypot(*vector)


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _mode_residual(K, M, phi, lam):
    Kphi = _matvec(K, phi)
    Mphi = _matvec(M, phi)
    residual_vector = [a - lam * b for a, b in zip(Kphi, Mphi)]
    residual = _norm(residual_vector)
    denom = _norm(Kphi) + abs(lam) * _norm(Mphi)
    if not math.isfinite(denom) or not denom > 0.0:
        return math.nan, Kphi, Mphi, residual_vector
    return residual / denom, Kphi, Mphi, residual_vector


def solve_modal_3d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
) -> ModalResult3D:
    """Solves the free-vibration eigenproblem of a linear elastic T4 mesh.

    Returns the first `n_modes` mass-normalised modes sorted by increasing
    frequency. All parameters are validated eagerly; mechanisms, non-positive
    or degenerate elements, invalid material parameters and meshes above 240
    free DOFs raise ModelError.
    """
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
        raise ModelError("young_Pa must be greater than zero")
    nu = _check.number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")
    density = _check.number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    tol = _check.number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")

    points, cells, geometry = _validate_mesh(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes)
    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python modal solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_free == 0:
        raise ModelError("modal analysis needs at least one free DOF")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    K, M, total_mass = _assemble(
        geometry, young, nu, density, mass_formulation, free_map, n_free)

    # Check strict positive-definiteness of K_ff independently of user `tol`
    # and scale `E`, so rigid-body modes/mechanisms always raise ModelError.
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
    if not math.isfinite(max_eig) or not math.isfinite(smallest):
        raise SolveFailed("the eigensolver produced a non-finite eigenvalue")
    if smallest <= 0.0:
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
            raise SolveFailed(f"invalid modal mass for mode {position}")
        scale = 1.0 / math.sqrt(mu)
        phi = [value * scale for value in phi]
        residual, Kphi, Mphi, residual_vector = _mode_residual(K, M, phi, lam)
        # Up to two spectral refinement steps in the transformed coordinates
        # remove the roundoff left by the Cholesky triangular solves when the
        # eigenvalue spectrum spans many decades.
        for _ in range(2):
            if math.isfinite(residual) and residual <= 1e-12:
                break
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
                raise SolveFailed(f"invalid modal mass for mode {position}")
            scale = 1.0 / math.sqrt(mu)
            phi = [value * scale for value in phi]
            residual, Kphi, Mphi, residual_vector = _mode_residual(
                K, M, phi, lam)
        if not (math.isfinite(residual) and residual <= _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {position} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        free_displacements.append(phi)
        eigenvalue_list.append(lam)
        residuals.append(residual)

    # Final M-orthonormalisation and strict verification on the retained modes.
    for i in range(n_modes):
        phi = free_displacements[i]
        for _pass in range(2):
            for j in range(i):
                Mphi_j = _matvec(M, free_displacements[j])
                coefficient = _dot(phi, Mphi_j)
                if coefficient != 0.0:
                    phi = [a - coefficient * b
                           for a, b in zip(phi, free_displacements[j])]
        Mphi = _matvec(M, phi)
        mu = _dot(phi, Mphi)
        if not math.isfinite(mu) or not mu > 0.0:
            raise SolveFailed(f"invalid modal mass for mode {i + 1}")
        scale = 1.0 / math.sqrt(mu)
        phi = [value * scale for value in phi]
        lam = _dot(phi, _matvec(K, phi))
        if not math.isfinite(lam) or lam <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive eigenvalue; "
                "check for a mechanism")
        residual, Kphi, Mphi, residual_vector = _mode_residual(K, M, phi, lam)
        if not (math.isfinite(residual) and residual <= _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {i + 1} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        # Deterministic sign: the largest-magnitude component is positive.
        biggest = 0
        best = abs(phi[0])
        for index in range(1, n_free):
            value = abs(phi[index])
            if value > best:
                best = value
                biggest = index
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        free_displacements[i] = phi
        eigenvalue_list[i] = lam
        residuals[i] = residual

    # Pairwise M-orthogonality check on the final normalised vectors.
    for i in range(n_modes):
        Mphi_i = _matvec(M, free_displacements[i])
        for j in range(i, n_modes):
            value = _dot(free_displacements[j], Mphi_i)
            target = 1.0 if i == j else 0.0
            if not (math.isfinite(value)
                    and abs(value - target) <= _ORTHOGONALITY_LIMIT):
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} are not M-orthonormal "
                    f"(inner product {value!r})")

    # Keep modes sorted after any roundoff-level eigenvalue update.
    order_modes = sorted(
        range(n_modes), key=lambda k: (eigenvalue_list[k], k))
    free_displacements = [free_displacements[k] for k in order_modes]
    eigenvalue_list = [eigenvalue_list[k] for k in order_modes]
    residuals = [residuals[k] for k in order_modes]

    modes = []
    for mode_number, (lam, phi, residual) in enumerate(
            zip(eigenvalue_list, free_displacements, residuals), 1):
        omega = math.sqrt(lam)
        frequency = omega / (2.0 * math.pi)
        if not (math.isfinite(omega) and math.isfinite(frequency)):
            raise SolveFailed("mode frequency is not finite")
        full = []
        max_disp = 0.0
        for node in range(n_nodes):
            base = 3 * node
            ux_index = free_map[base]
            uy_index = free_map[base + 1]
            uz_index = free_map[base + 2]
            ux = phi[ux_index] if ux_index >= 0 else 0.0
            uy = phi[uy_index] if uy_index >= 0 else 0.0
            uz = phi[uz_index] if uz_index >= 0 else 0.0
            full.append((ux, uy, uz))
            magnitude = math.hypot(ux, uy, uz)
            if magnitude > max_disp:
                max_disp = magnitude
        modes.append(ModeShape3D(
            mode_index=mode_number,
            frequency_hz=frequency,
            omega_rad_s=omega,
            eigenvalue=lam,
            displacements=tuple(full),
            max_displacement_m=max_disp,
            modal_mass_kg=1.0,
            relative_residual=residual,
        ))

    return ModalResult3D(
        modes=tuple(modes),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        total_mass_kg=total_mass,
    )


def modal_3d_from_model(
        model,
        *,
        density_kg_m3: float,
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
) -> ModalResult3D:
    """Runs a 3D modal analysis from a linear elastic `SolidModel`."""
    from .models import SolidModel
    if not isinstance(model, SolidModel):
        raise ModelError("modal_3d_from_model needs a catory.SolidModel")
    model._require_geometry()
    if (model._hyperelastic or model._plastic is not None
            or model._plastic_elements
            or model._frictions
            or model._thermal is not None):
        raise ModelError(
            "modal analysis requires a linear elastic SolidModel without "
            "plasticity, hyperelasticity, friction or thermal expansion")
    if model._materials:
        raise ModelError(
            "modal_3d_from_model requires a uniform material; per-cell "
            "material overrides are not supported")
    fixed = []
    for (node, axis), value in model._fixed.items():
        if value != 0.0:
            raise ModelError(
                "modal analysis requires homogeneous fixed displacements "
                "(value 0)")
        fixed.append((node, "xyz"[axis]))
    return solve_modal_3d(
        model.mesh,
        young_Pa=model.young,
        poisson=model.poisson,
        density_kg_m3=density_kg_m3,
        fixed_dofs=fixed,
        n_modes=n_modes,
        mass_formulation=mass_formulation,
        tol=tol,
    )
