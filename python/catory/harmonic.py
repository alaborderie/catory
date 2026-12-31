"""Steady-state harmonic response (FRF) of linear elastic T3/T4 meshes.

The module is a pure-standard-library dense complex solver for small and
moderate two- and three-dimensional meshes.  It assembles the exact T3 or T4
stiffness matrix and either a consistent or a lumped mass matrix, reduces to
the free degrees of freedom, and solves at each excitation frequency

    (K - omega^2 M + i (omega C + eta K)) U(omega) = F

with Rayleigh damping ``C = alpha M + beta K`` and structural (hysteretic)
damping ``eta K``.  The complex dynamic matrix is pre-normalised by its
largest entry magnitude, factorised by Gaussian elimination with partial
pivoting, refined once, and checked against a strict relative residual limit.
The dense solver is deliberately limited to 120 free DOFs and 500 frequencies:
beyond those sizes a sparse or frequency-sweep solver is required.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import operator

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 120
_MAX_FREQUENCIES = 500
_RESIDUAL_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-13


@dataclass(frozen=True)
class HarmonicStep:
    """Complex displacement field at one excitation frequency."""

    frequency_Hz: float
    omega_rad_s: float
    displacements_real: tuple[tuple[float, ...], ...]
    displacements_imag: tuple[tuple[float, ...], ...]
    max_amplitude_m: float
    relative_residual: float

    @property
    def amplitudes_m(self):
        """Per-node displacement amplitude ``sqrt(sum |u_i|^2)`` in metres."""
        return tuple(
            math.hypot(*real, *imag)
            for real, imag in zip(
                self.displacements_real, self.displacements_imag)
        )

    def to_dict(self):
        return {
            "frequency_Hz": self.frequency_Hz,
            "omega_rad_s": self.omega_rad_s,
            "displacements_real": [
                list(row) for row in self.displacements_real],
            "displacements_imag": [
                list(row) for row in self.displacements_imag],
            "amplitudes_m": list(self.amplitudes_m),
            "max_amplitude_m": self.max_amplitude_m,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class HarmonicResult:
    """Result of a 2D or 3D steady-state harmonic response analysis."""

    dim: int
    steps: tuple[HarmonicStep, ...]
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    rayleigh_alpha: float
    rayleigh_beta: float
    structural_damping: float
    total_mass_kg: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "dim": self.dim,
            "steps": [step.to_dict() for step in self.steps],
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "rayleigh_alpha": self.rayleigh_alpha,
            "rayleigh_beta": self.rayleigh_beta,
            "structural_damping": self.structural_damping,
            "total_mass_kg": self.total_mass_kg,
        }


def _validate_common(
        young_Pa, poisson, density_kg_m3, mass_formulation,
        rayleigh_alpha, rayleigh_beta, structural_damping):
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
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
    alpha = _check.number(rayleigh_alpha, "rayleigh_alpha")
    if not alpha >= 0.0:
        raise ModelError(
            "rayleigh_alpha must be greater than or equal to zero, "
            f"got {alpha!r}")
    beta = _check.number(rayleigh_beta, "rayleigh_beta")
    if not beta >= 0.0:
        raise ModelError(
            "rayleigh_beta must be greater than or equal to zero, "
            f"got {beta!r}")
    eta = _check.number(structural_damping, "structural_damping")
    if not eta >= 0.0:
        raise ModelError(
            "structural_damping must be greater than or equal to zero, "
            f"got {eta!r}")
    return young, nu, density, alpha, beta, eta


def _validate_frequencies(frequencies_Hz):
    if isinstance(frequencies_Hz, (str, bytes, bytearray)):
        raise ModelError(
            "frequencies_Hz must be an iterable of non-negative frequencies")
    try:
        raw = list(frequencies_Hz)
    except TypeError:
        raise ModelError(
            "frequencies_Hz must be an iterable of non-negative frequencies"
        ) from None
    if not 1 <= len(raw) <= _MAX_FREQUENCIES:
        raise ModelError(
            "frequencies_Hz must contain between 1 and "
            f"{_MAX_FREQUENCIES} frequencies, got {len(raw)}")
    parsed = []
    for value in raw:
        frequency = _check.number(value, "frequencies_Hz")
        if not frequency >= 0.0:
            raise ModelError(
                "frequencies_Hz values must be greater than or equal to zero")
        omega = 2.0 * math.pi * frequency
        if not math.isfinite(omega):
            raise ModelError(
                "frequencies_Hz is outside the finite angular-frequency range")
        try:
            omega2 = omega * omega
        except OverflowError:
            omega2 = math.inf
        if not math.isfinite(omega2):
            raise ModelError(
                "frequencies_Hz is outside the finite dynamic range")
        parsed.append((frequency, omega, omega2))
    return parsed


def _axis_index(raw_axis, dim, label):
    axes = "xyz"[:dim]
    if isinstance(raw_axis, str):
        if raw_axis not in tuple(axes):
            raise ModelError(
                f"{label} axis must be one of {axes!r} or 0..{dim - 1}")
        return axes.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"{label} axis must be an integer or coordinate name "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"{label} axis must be an integer or coordinate name "
            f"({type(raw_axis).__name__})") from None
    if axis not in range(dim):
        raise ModelError(
            f"{label} axis must be one of {axes!r} or 0..{dim - 1}")
    return int(axis)


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(
            f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _check.index(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis, dim, label)
    return (node, axis)


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes, dim):
    """Normalise mappings or sequences of homogeneous ``(node, axis)`` pairs."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "harmonic analysis requires homogeneous fixed "
                    "displacements (value 0), "
                    f"got {number!r}")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
    fixed = set()
    for entry in entries:
        fixed.add(_dof_from_entry(entry, n_nodes, dim, "fixed_dofs"))
    return fixed


def _force_vector(raw, n_nodes, dim, free_map, n_free, label):
    if not isinstance(raw, Mapping):
        raise ModelError(
            f"{label} must be a mapping of (node, axis) to force values")
    vector = [0.0] * n_free
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, label)
        number = _check.number(value, label)
        index = free_map[dim * node + axis]
        if index >= 0:
            vector[index] += number
            if not math.isfinite(vector[index]):
                raise ModelError(
                    f"{label} values overflow the finite range")
    return vector


def _validate_mesh_2d(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 2:
        raise ModelError("harmonic 2D analysis requires a 2D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("harmonic analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("harmonic 2D analysis requires 2D points")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        clean_points.append((x, y))
    clean_cells = []
    geometry = []
    n_points = len(clean_points)
    for index, cell in enumerate(cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 3:
            raise ModelError(
                f"element {index} must be a triangle "
                f"({type(cell).__name__})")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != 3:
            raise ModelError(f"duplicate node in element {index}")
        (x1, y1), (x2, y2), (x3, y3) = (
            clean_points[nodes[0]], clean_points[nodes[1]],
            clean_points[nodes[2]])
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = 0.5 * area2
        if not math.isfinite(area) or area <= 0.0:
            raise ModelError(
                f"element {index} has non-positive or degenerate area "
                f"({type(area).__name__})")
        clean_cells.append(nodes)
        geometry.append((nodes, area))
    return clean_points, clean_cells, geometry


def _element_stiffness_2d(
        points, cell, young, poisson, thickness, plane_strain):
    (x1, y1), (x2, y2), (x3, y3) = (points[n] for n in cell)
    area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * area2
    b = (y2 - y3, y3 - y1, y1 - y2)
    c = (x3 - x2, x1 - x3, x2 - x1)
    inv = 1.0 / area2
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
            row[j] = scale * (b0 * DB[0][j] + b1 * DB[1][j]
                              + b2 * DB[2][j])
    return Ke


def _assemble_2d(
        points, geometry, young, poisson, density, thickness,
        plane_strain, mass_formulation, free_map, n_free):
    try:
        total_area = math.fsum(area for _nodes, area in geometry)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range"
        ) from None
    try:
        total_mass = density * thickness * total_area
    except OverflowError:
        total_mass = math.inf
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for nodes, area in geometry:
        Ke = _element_stiffness_2d(
            points, nodes, young, poisson, thickness, plane_strain)
        local_free = []
        for node in nodes:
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
        if not math.isfinite(mass) or not mass > 0.0:
            raise ModelError(
                "total_mass_kg is outside the finite positive f64 range")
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
        else:
            factor = mass / 3.0
            for i in range(6):
                gi = local_free[i]
                if gi >= 0:
                    M[gi][gi] += factor
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise ModelError(
                    f"assembled {label} has non-finite entries")
    return K, M, total_mass


def _index_value(value, count, name):
    """A 0-based index below ``count``, without formatting the raw value."""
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


def _validate_mesh_3d(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 3:
        raise ModelError("harmonic 3D analysis requires a 3D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("harmonic analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("harmonic 3D analysis requires 3D points")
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
        gradients, volume, scale = _tetrahedron_geometry(
            clean_points, nodes, index)
        clean_cells.append(nodes)
        geometry.append((nodes, gradients, volume, scale))
    return clean_points, clean_cells, geometry


def _assemble_3d(
        geometry, young, poisson, density, mass_formulation, free_map, n_free):
    try:
        total_volume = math.fsum(
            item[2] for item in geometry)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range"
        ) from None
    try:
        total_mass = density * total_volume
    except OverflowError:
        total_mass = math.inf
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
        else:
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
                        f"(pivot {s!r} at DOF {i}); a mechanism or "
                        "unconstrained rigid-body mode is present, "
                        "check fixed_dofs")
                Li[j] = math.sqrt(s)
            else:
                Li[j] = s / Lj[j]
    return L


def _check_stiffness_positive_definite(K):
    n = len(K)
    k_scale = max(abs(K[i][i]) for i in range(n))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_scaled = [[value / k_scale for value in row] for row in K]
    L_stiff = _cholesky(K_scaled, "stiffness matrix K_ff")
    if min(L_stiff[i][i] * L_stiff[i][i] for i in range(n)) <= 1e-12:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")


def _matvec_complex(matrix, vector, frequency):
    out = []
    for row in matrix:
        try:
            real = math.fsum(
                a.real * b.real - a.imag * b.imag
                for a, b in zip(row, vector))
            imag = math.fsum(
                a.real * b.imag + a.imag * b.real
                for a, b in zip(row, vector))
        except (ValueError, OverflowError):
            raise SolveFailed(
                "dynamic matrix-vector product overflowed at frequency "
                f"{frequency!r}") from None
        value = complex(real, imag)
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "dynamic matrix-vector product is not finite at frequency "
                f"{frequency!r}")
        out.append(value)
    return out


def _cabs(value, frequency):
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise SolveFailed(
            f"non-finite complex value at frequency {frequency!r}")
    mag = math.hypot(value.real, value.imag)
    if not math.isfinite(mag):
        raise SolveFailed(
            f"complex magnitude overflowed at frequency {frequency!r}")
    return mag


def _mul_omega2_m(omega, m_val, frequency):
    if omega == 0.0 or m_val == 0.0:
        return 0.0
    om, oe = math.frexp(omega)
    mm, me = math.frexp(m_val)
    try:
        out = math.ldexp(om * om * mm, 2 * oe + me)
    except OverflowError:
        raise ModelError(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}") from None
    if not math.isfinite(out):
        raise ModelError(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}")
    return out


def _lu_factor_normalized(matrix, frequency):
    n = len(matrix)
    lu = [list(row) for row in matrix]
    piv = list(range(n))
    for k in range(n):
        pivot_row = k
        best = _cabs(lu[k][k], frequency)
        for i in range(k + 1, n):
            magnitude = _cabs(lu[i][k], frequency)
            if magnitude > best:
                best = magnitude
                pivot_row = i
        if not math.isfinite(best) or best <= _PIVOT_LIMIT:
            raise SolveFailed(
                "dynamic matrix is singular at frequency "
                f"{frequency!r} (pivot magnitude {best:.3e})")
        if pivot_row != k:
            lu[k], lu[pivot_row] = lu[pivot_row], lu[k]
            piv[k], piv[pivot_row] = piv[pivot_row], piv[k]
        pivot = lu[k][k]
        row_k = lu[k]
        for i in range(k + 1, n):
            row_i = lu[i]
            factor = row_i[k] / pivot
            row_i[k] = factor
            if factor != 0j:
                for j in range(k + 1, n):
                    row_i[j] -= factor * row_k[j]
    return lu, piv


def _lu_solve(lu, piv, rhs, frequency):
    n = len(rhs)
    y = [0j] * n
    for i in range(n):
        value = rhs[piv[i]]
        row = lu[i]
        for k in range(i):
            value -= row[k] * y[k]
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "forward substitution overflowed at frequency "
                f"{frequency!r}")
        y[i] = value
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        value = y[i]
        row = lu[i]
        for k in range(i + 1, n):
            value -= row[k] * x[k]
        pivot = row[i]
        if pivot == 0j:
            raise SolveFailed(
                "dynamic matrix is singular at frequency "
                f"{frequency!r}")
        value /= pivot
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "back substitution overflowed at frequency "
                f"{frequency!r}")
        x[i] = value
    return x


def _relative_residual(matrix, vector, rhs, frequency):
    product = _matvec_complex(matrix, vector, frequency)
    scale = 0.0
    for value in product:
        magnitude = _cabs(value, frequency)
        if magnitude > scale:
            scale = magnitude
    for value in rhs:
        magnitude = _cabs(value, frequency)
        if magnitude > scale:
            scale = magnitude
    if scale == 0.0:
        return 0.0
    residual = [a - b for a, b in zip(product, rhs)]
    numerator = math.hypot(*(_cabs(value, frequency) / scale for value in residual))
    product_norm = math.hypot(*(_cabs(value, frequency) / scale for value in product))
    rhs_norm = math.hypot(*(_cabs(value, frequency) / scale for value in rhs))
    denominator = product_norm + rhs_norm
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _rescale_complex(value, ratio_m, ratio_e, frequency):
    def _scale_part(part):
        if part == 0.0:
            return 0.0
        pm, pe = math.frexp(part)
        try:
            out = math.ldexp(pm * ratio_m, pe + ratio_e)
        except OverflowError:
            raise SolveFailed(
                f"solution overflowed f64 at frequency {frequency!r}"
            ) from None
        if not math.isfinite(out):
            raise SolveFailed(
                f"solution overflowed f64 at frequency {frequency!r}")
        if out == 0.0:
            raise SolveFailed(
                f"non-zero solution underflowed f64 at frequency {frequency!r}")
        return out

    return complex(_scale_part(value.real), _scale_part(value.imag))


def _solve_dynamic(D, F, ref_scale, frequency):
    n = len(D)
    scale = ref_scale
    for row in D:
        for value in row:
            magnitude = _cabs(value, frequency)
            if magnitude > scale:
                scale = magnitude
    if not math.isfinite(scale) or not scale > 0.0:
        raise SolveFailed(
            "dynamic matrix is degenerate at frequency "
            f"{frequency!r}")
    matrix = [[value / scale for value in row] for row in D]
    lu, piv = _lu_factor_normalized(matrix, frequency)

    rhs_scale = 0.0
    for value in F:
        magnitude = _cabs(value, frequency)
        if magnitude > rhs_scale:
            rhs_scale = magnitude
    if rhs_scale == 0.0:
        return [0j] * n, 0.0

    rhs_unit = [value / rhs_scale for value in F]
    u_hat = _lu_solve(lu, piv, rhs_unit, frequency)
    # One iterative-refinement pass using the retained factorisation.
    product = _matvec_complex(matrix, u_hat, frequency)
    correction_rhs = [a - b for a, b in zip(rhs_unit, product)]
    correction = _lu_solve(lu, piv, correction_rhs, frequency)
    u_hat = [a + b for a, b in zip(u_hat, correction)]
    if not all(
            math.isfinite(value.real) and math.isfinite(value.imag)
            for value in u_hat):
        raise SolveFailed(
            "refined solution is not finite at frequency "
            f"{frequency!r}")
    rm, re = math.frexp(rhs_scale)
    sm, se = math.frexp(scale)
    ratio_m = rm / sm
    ratio_e = re - se
    solution = [_rescale_complex(v, ratio_m, ratio_e, frequency) for v in u_hat]
    residual = _relative_residual(D, solution, F, frequency)
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"frequency {frequency!r} relative residual {residual!r} "
            f"exceeds {_RESIDUAL_LIMIT}")
    return solution, residual


def _solve_frequency(
        K, M, force_real, force_imag, frequency, omega, omega2,
        alpha, beta, eta, free_map, n_nodes, dim):
    n_free = len(K)
    F = [complex(force_real[i], force_imag[i]) for i in range(n_free)]
    ref_scale = 0.0
    if omega == 0.0:
        D = []
        for i in range(n_free):
            row = []
            for j in range(n_free):
                kij = K[i][j]
                if abs(kij) > ref_scale:
                    ref_scale = abs(kij)
                row.append(complex(kij, 0.0))
            D.append(row)
    else:
        try:
            mass_imag = omega * alpha
            stiffness_imag = omega * beta + eta
        except OverflowError:
            raise ModelError(
                f"damping terms are outside the finite range at "
                f"frequency {frequency!r}") from None
        if not (math.isfinite(mass_imag)
                and math.isfinite(stiffness_imag)):
            raise ModelError(
                f"damping terms are outside the finite range at "
                f"frequency {frequency!r}")
        D = []
        for i in range(n_free):
            Ki = K[i]
            Mi = M[i]
            row = []
            for j in range(n_free):
                kij = Ki[j]
                mij = Mi[j]
                w2m = _mul_omega2_m(omega, mij, frequency)
                try:
                    real = kij - w2m
                    imag = mass_imag * mij + stiffness_imag * kij
                except OverflowError:
                    raise ModelError(
                        f"dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}") from None
                if not (math.isfinite(real) and math.isfinite(imag)):
                    raise ModelError(
                        f"dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}")
                entry_ref = max(abs(kij), abs(w2m), abs(imag))
                if entry_ref > ref_scale:
                    ref_scale = entry_ref
                row.append(complex(real, imag))
            D.append(row)
    solution, residual = _solve_dynamic(D, F, ref_scale, frequency)
    full_real = []
    full_imag = []
    amplitudes = []
    for node in range(n_nodes):
        base = dim * node
        real_row = []
        imag_row = []
        for axis in range(dim):
            index = free_map[base + axis]
            if index >= 0:
                value = solution[index]
                real_row.append(float(value.real))
                imag_row.append(float(value.imag))
            else:
                real_row.append(0.0)
                imag_row.append(0.0)
        amplitude = math.hypot(*real_row, *imag_row)
        if not math.isfinite(amplitude):
            raise SolveFailed(
                "displacement amplitude is not finite at frequency "
                f"{frequency!r}")
        full_real.append(tuple(real_row))
        full_imag.append(tuple(imag_row))
        amplitudes.append(amplitude)
    return HarmonicStep(
        frequency_Hz=float(frequency),
        omega_rad_s=float(omega),
        displacements_real=tuple(full_real),
        displacements_imag=tuple(full_imag),
        max_amplitude_m=max(amplitudes) if amplitudes else 0.0,
        relative_residual=float(residual),
    )


def solve_harmonic_2d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        nodal_forces_real: Mapping[tuple[int, str], float],
        nodal_forces_imag: Mapping[tuple[int, str], float] | None = None,
        frequencies_Hz: Sequence[float],
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        structural_damping: float = 0.0,
) -> HarmonicResult:
    """Solves the 2D T3 steady-state harmonic response.

    Parameters are validated eagerly.  Mechanisms, invalid material values,
    non-positive elements and meshes above 120 free DOFs raise ``ModelError``;
    singular dynamic matrices and unattained residuals raise ``SolveFailed``.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            "plane_strain must be True or False "
            f"({type(plane_strain).__name__})")
    young, nu, density, alpha, beta, eta = _validate_common(
        young_Pa, poisson, density_kg_m3, mass_formulation,
        rayleigh_alpha, rayleigh_beta, structural_damping)
    thickness = _check.number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError(
            f"thickness_m must be greater than zero, got {thickness!r}")
    frequencies = _validate_frequencies(frequencies_Hz)
    points, cells, geometry = _validate_mesh_2d(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes, 2)
    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("harmonic analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python harmonic "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    force_real = _force_vector(
        nodal_forces_real, n_nodes, 2, free_map, n_free,
        "nodal_forces_real")
    if nodal_forces_imag is None:
        force_imag = [0.0] * n_free
    else:
        force_imag = _force_vector(
            nodal_forces_imag, n_nodes, 2, free_map, n_free,
            "nodal_forces_imag")
    K, M, total_mass = _assemble_2d(
        points, geometry, young, nu, density, thickness,
        plane_strain, mass_formulation, free_map, n_free)
    _check_stiffness_positive_definite(K)
    steps = []
    for frequency, omega, omega2 in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega, omega2,
            alpha, beta, eta, free_map, n_nodes, 2))
    return HarmonicResult(
        dim=2,
        steps=tuple(steps),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
    )


def solve_harmonic_3d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        nodal_forces_real: Mapping[tuple[int, str], float],
        nodal_forces_imag: Mapping[tuple[int, str], float] | None = None,
        frequencies_Hz: Sequence[float],
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        structural_damping: float = 0.0,
) -> HarmonicResult:
    """Solves the 3D T4 steady-state harmonic response.

    Parameters are validated eagerly.  Mechanisms, invalid material values,
    non-positive elements and meshes above 120 free DOFs raise ``ModelError``;
    singular dynamic matrices and unattained residuals raise ``SolveFailed``.
    """
    young, nu, density, alpha, beta, eta = _validate_common(
        young_Pa, poisson, density_kg_m3, mass_formulation,
        rayleigh_alpha, rayleigh_beta, structural_damping)
    frequencies = _validate_frequencies(frequencies_Hz)
    points, cells, geometry = _validate_mesh_3d(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes, 3)
    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("harmonic analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python harmonic "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    force_real = _force_vector(
        nodal_forces_real, n_nodes, 3, free_map, n_free,
        "nodal_forces_real")
    if nodal_forces_imag is None:
        force_imag = [0.0] * n_free
    else:
        force_imag = _force_vector(
            nodal_forces_imag, n_nodes, 3, free_map, n_free,
            "nodal_forces_imag")
    K, M, total_mass = _assemble_3d(
        geometry, young, nu, density, mass_formulation, free_map, n_free)
    _check_stiffness_positive_definite(K)
    steps = []
    for frequency, omega, omega2 in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega, omega2,
            alpha, beta, eta, free_map, n_nodes, 3))
    return HarmonicResult(
        dim=3,
        steps=tuple(steps),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
    )
