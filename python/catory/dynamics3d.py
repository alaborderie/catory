"""Transient 3D linear elastodynamics of T4 meshes with Newmark-beta.

The module is a pure-standard-library dense solver for small and moderate
three-dimensional finite-element meshes. It assembles exact linear T4
tetrahedron stiffness matrices (isotropic Hooke law) and either consistent or
lumped mass matrices, reduces to the free degrees of freedom, and integrates
the semi-discrete equations

    M_ff a + C_ff v + K_ff u = f(t)

with the implicit Newmark-beta scheme. Rayleight damping is C_ff = alpha M_ff +
beta K_ff. The initial acceleration is obtained from the exact initial
equilibrium M_ff a_0 = f_0 - C_ff v_0 - K_ff u_0, and the effective stiffness
K_eff = K_ff + (gamma/(beta dt)) C_ff + (1/(beta dt^2)) M_ff is factorised by
Cholesky once for the whole history. Every step is checked a posteriori for its
relative dynamic residual (<= 1e-10) and finite energies.

Like the 2D modal solver, the dense implementation is limited to 240 free
degrees of freedom and never modifies the input mesh, constraints or fields.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import operator

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 240
_MAX_STEPS = 100000
_RESIDUAL_LIMIT = 1e-10
_AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class DynamicStep3D:
    """Immutable nodal state and energies at one time step, including step 0."""

    step: int
    time_s: float
    displacements: tuple[tuple[float, float, float], ...]
    velocities: tuple[tuple[float, float, float], ...]
    accelerations: tuple[tuple[float, float, float], ...]
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    max_displacement_m: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "step": self.step,
            "time_s": self.time_s,
            "displacements": [list(row) for row in self.displacements],
            "velocities": [list(row) for row in self.velocities],
            "accelerations": [list(row) for row in self.accelerations],
            "kinetic_energy_J": self.kinetic_energy_J,
            "strain_energy_J": self.strain_energy_J,
            "total_energy_J": self.total_energy_J,
            "max_displacement_m": self.max_displacement_m,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class TransientResult3D:
    """Result of a 3D linear transient Newmark-beta analysis."""

    steps: tuple[DynamicStep3D, ...]
    dt_s: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    rayleigh_alpha: float
    rayleigh_beta: float
    total_mass_kg: float
    _mesh_fingerprint: str = field(default="", repr=False, compare=False)

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "steps": [step.to_dict() for step in self.steps],
            "dt_s": self.dt_s,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "rayleigh_alpha": self.rayleigh_alpha,
            "rayleigh_beta": self.rayleigh_beta,
            "total_mass_kg": self.total_mass_kg,
        }

    def write_pvd(self, mesh, path, *, cell_groups=None):
        """Write one VTU frame per step and a ParaView PVD collection.

        The collection is written atomically at `path`; frames are written
        beside it with deterministic per-step names. Symbolic links and the
        shared `/tmp/catory-heavy.lock` target are refused.
        """
        from . import results
        return results._write_dynamics_pvd(
            self, mesh, path, dim=3, cell_groups=cell_groups)


def _node_index(raw, count, name):
    try:
        if isinstance(raw, bool):
            raise TypeError
        index = operator.index(raw)
    except TypeError:
        raise ModelError(
            f"{name} node index must be an integer ({type(raw).__name__})"
        ) from None
    if not 0 <= index < count:
        raise ModelError(f"{name} node index is out of range 0..{count - 1}")
    return index


def _axis_index(raw, name):
    if isinstance(raw, bool):
        raise ModelError(f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2 (bool)")
    if isinstance(raw, str):
        if raw in _AXIS_NAMES:
            return _AXIS_NAMES[raw]
        raise ModelError(
            f"{name} axis must be 'x', 'y' or 'z', got {raw!r}")
    try:
        axis = operator.index(raw)
    except TypeError:
        raise ModelError(
            f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2 "
            f"({type(raw).__name__})") from None
    if axis not in (0, 1, 2):
        raise ModelError(f"{name} axis must be 'x', 'y', 'z', 0, 1 or 2")
    return axis


def _dof_key(entry, n_nodes, name):
    if (isinstance(entry, (str, bytes, bytearray))
            or not isinstance(entry, (tuple, list)) or len(entry) != 2):
        raise ModelError(f"{name} entries must be (node, axis) pairs")
    raw_node, raw_axis = entry
    return _node_index(raw_node, n_nodes, name), _axis_index(raw_axis, name)


def _fixed_dofs(fixed_dofs, n_nodes):
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    fixed = set()
    if isinstance(fixed_dofs, Mapping):
        for key, value in fixed_dofs.items():
            node, axis = _dof_key(key, n_nodes, "fixed_dofs")
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "transient analysis requires homogeneous fixed "
                    "displacements (value 0)")
            fixed.add((node, axis))
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
        for entry in entries:
            node, axis = _dof_key(entry, n_nodes, "fixed_dofs")
            fixed.add((node, axis))
    return fixed


def _initial_field(field, n_nodes, fixed, name):
    values = [0.0] * (3 * n_nodes)
    if field is None:
        return values
    if not isinstance(field, Mapping):
        raise ModelError(f"{name} must be a mapping or None")
    for key, value in field.items():
        node, axis = _dof_key(key, n_nodes, name)
        number = _check.number(value, f"{name} value")
        if (node, axis) in fixed and number != 0.0:
            raise ModelError(f"{name} must be zero on fixed DOFs")
        values[3 * node + axis] = number
    return values


def _force_vector(mapping, n_nodes, free_map, n_free):
    if not isinstance(mapping, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping or return a mapping at each time")
    vector = [0.0] * n_free
    for key, value in mapping.items():
        node, axis = _dof_key(key, n_nodes, "nodal_forces")
        number = _check.number(value, "nodal force")
        free_index = free_map[3 * node + axis]
        if free_index >= 0:
            vector[free_index] = number
    return vector


def _n_steps(value):
    if isinstance(value, bool):
        raise ModelError("n_steps must be a positive integer (bool)")
    try:
        steps = operator.index(value)
    except TypeError:
        raise ModelError(
            f"n_steps must be a positive integer ({type(value).__name__})"
        ) from None
    if steps < 1:
        raise ModelError("n_steps must be at least 1")
    if steps > _MAX_STEPS:
        raise ModelError(
            f"n_steps exceeds the supported limit of {_MAX_STEPS}")
    return steps


def _validate_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 3:
        raise ModelError("transient 3D analysis requires a 3D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("transient analysis requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 3:
            raise ModelError("transient 3D analysis requires 3D points")
        x = _check.number(point[0], "coordinate")
        y = _check.number(point[1], "coordinate")
        z = _check.number(point[2], "coordinate")
        clean_points.append((x, y, z))
    clean_cells = []
    determinants = []
    volumes = []
    n_points = len(clean_points)
    for index, cell in enumerate(cells):
        if not isinstance(cell, (tuple, list)) or len(cell) != 4:
            raise ModelError(
                f"element {index} must be a tetrahedron with 4 nodes")
        nodes = tuple(
            _node_index(node, n_points, "element") for node in cell)
        if len(set(nodes)) != 4:
            raise ModelError(f"duplicate node in element {index}")
        p0, p1, p2, p3 = (clean_points[node] for node in nodes)
        try:
            e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            e3 = (p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2])
            det = (
                e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
                - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
                + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])
            )
            volume = det / 6.0
        except OverflowError:
            raise ModelError(
                f"element {index} has non-finite volume") from None
        if not math.isfinite(volume) or volume <= 0.0:
            raise ModelError(
                f"element {index} has non-positive or degenerate volume")
        clean_cells.append(nodes)
        determinants.append(det)
        volumes.append(volume)
    return clean_points, clean_cells, determinants, volumes


def _element_matrices(points, nodes, det, volume, young, lam, mu, density,
                      mass_formulation):
    p0, p1, p2, p3 = (points[node] for node in nodes)
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    e3 = (p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2])
    # J has the edge vectors as columns: J = [[e1, e2, e3]].
    a, b, c = e1[0], e2[0], e3[0]
    d, e, f = e1[1], e2[1], e3[1]
    g, h, i = e1[2], e2[2], e3[2]
    inv_det = 1.0 / det
    r0 = ((e * i - f * h) * inv_det,
          (c * h - b * i) * inv_det,
          (b * f - c * e) * inv_det)
    r1 = ((f * g - d * i) * inv_det,
          (a * i - c * g) * inv_det,
          (c * d - a * f) * inv_det)
    r2 = ((d * h - e * g) * inv_det,
          (b * g - a * h) * inv_det,
          (a * e - b * d) * inv_det)
    gradients = (
        (-(r0[0] + r1[0] + r2[0]),
         -(r0[1] + r1[1] + r2[1]),
         -(r0[2] + r1[2] + r2[2])),
        r0, r1, r2,
    )
    for gradient in gradients:
        if not all(math.isfinite(value) for value in gradient):
            raise ModelError(
                "element shape-function gradient is outside the finite range")

    c11 = lam + 2.0 * mu
    c12 = lam
    if not all(math.isfinite(value) for value in (c11, c12, mu)):
        raise ModelError("elastic constants are outside the finite range")
    D = (
        (c11, c12, c12, 0.0, 0.0, 0.0),
        (c12, c11, c12, 0.0, 0.0, 0.0),
        (c12, c12, c11, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, mu, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, mu, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, mu),
    )
    B = [[0.0] * 12 for _ in range(6)]
    for local_node, (gx, gy, gz) in enumerate(gradients):
        col = 3 * local_node
        B[0][col] = gx
        B[1][col + 1] = gy
        B[2][col + 2] = gz
        B[3][col] = gy
        B[3][col + 1] = gx
        B[4][col + 1] = gz
        B[4][col + 2] = gy
        B[5][col] = gz
        B[5][col + 2] = gx
    DB = [[0.0] * 12 for _ in range(6)]
    for row in range(6):
        Drow = D[row]
        for col in range(12):
            total = 0.0
            for k in range(6):
                total += Drow[k] * B[k][col]
            DB[row][col] = total
    Ke = [[0.0] * 12 for _ in range(12)]
    for row in range(12):
        for col in range(row, 12):
            total = 0.0
            for k in range(6):
                total += B[k][row] * DB[k][col]
            value = volume * total
            if not math.isfinite(value):
                raise ModelError(
                    "element stiffness is outside the finite range")
            Ke[row][col] = value
            Ke[col][row] = value

    try:
        mass = density * volume
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(mass) or not mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    Me = [[0.0] * 12 for _ in range(12)]
    if mass_formulation == "consistent":
        for a in range(4):
            for b in range(4):
                factor = mass * (2.0 if a == b else 1.0) / 20.0
                for axis in range(3):
                    Me[3 * a + axis][3 * b + axis] = factor
    else:
        factor = mass / 4.0
        for index in range(12):
            Me[index][index] = factor
    return Ke, Me


def _assemble(points, cells, determinants, volumes, young, poisson, density,
              mass_formulation, free_map, n_free):
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    if not all(math.isfinite(value) for value in (lam, mu)):
        raise ModelError("elastic constants are outside the finite range")
    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for nodes, det, volume in zip(cells, determinants, volumes):
        Ke, Me = _element_matrices(
            points, nodes, det, volume, young, lam, mu, density,
            mass_formulation)
        local_free = []
        for node in nodes:
            for axis in range(3):
                local_free.append(free_map[3 * node + axis])
        for local_i in range(12):
            gi = local_free[local_i]
            if gi < 0:
                continue
            Ki = K[gi]
            Mi = M[gi]
            Kei = Ke[local_i]
            Mei = Me[local_i]
            for local_j in range(12):
                gj = local_free[local_j]
                if gj < 0:
                    continue
                Ki[gj] += Kei[local_j]
                Mi[gj] += Mei[local_j]
    try:
        total_volume = math.fsum(volumes)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    try:
        total_mass = density * total_volume
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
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
                        "unconstrained rigid-body mode is present, check "
                        "fixed_dofs")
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


def _solve_cholesky(L, vector):
    return _solve_upper_transpose(L, _solve_lower(L, vector))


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
    return math.hypot(*vector)


def _full_field(free_values, free_map, n_nodes):
    rows = []
    for node in range(n_nodes):
        row = []
        for axis in range(3):
            index = free_map[3 * node + axis]
            row.append(free_values[index] if index >= 0 else 0.0)
        rows.append(tuple(row))
    return tuple(rows)


def solve_transient_3d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        dt_s: float,
        n_steps: int,
        initial_displacements: Mapping[tuple[int, str], float] | None = None,
        initial_velocities: Mapping[tuple[int, str], float] | None = None,
        nodal_forces: Mapping[tuple[int, str], float] | Callable[
            [float], Mapping[tuple[int, str], float]] | None = None,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        beta: float = 0.25,
        gamma: float = 0.5,
) -> TransientResult3D:
    """Solves 3D linear elastodynamics on a T4 mesh with Newmark-beta.

    Returns an immutable `TransientResult3D` whose `steps` include step 0 at
    `t = 0` (`len(steps) == n_steps + 1`). All parameters and the mesh are
    validated eagerly; invalid models raise `ModelError`, while failed
    a posteriori residual or finite-energy checks raise `SolveFailed`.
    """
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError("mass_formulation must be 'consistent' or 'lumped'")
    n_steps = _n_steps(n_steps)
    dt = _check.number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError(f"dt_s must be greater than zero, got {dt!r}")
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
    if alpha < 0.0:
        raise ModelError(
            f"rayleigh_alpha must be non-negative, got {alpha!r}")
    rayleigh_k = _check.number(rayleigh_beta, "rayleigh_beta")
    if rayleigh_k < 0.0:
        raise ModelError(
            f"rayleigh_beta must be non-negative, got {rayleigh_k!r}")
    beta_value = _check.number(beta, "beta")
    if not beta_value > 0.0:
        raise ModelError(f"beta must be greater than zero, got {beta_value!r}")
    gamma_value = _check.number(gamma, "gamma")
    if gamma_value < 0.5:
        raise ModelError(
            f"gamma must be at least 0.5, got {gamma_value!r}")

    points, cells, determinants, volumes = _validate_mesh(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs(fixed_dofs, n_nodes)
    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in range(3):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("transient analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python transient "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")

    initial_u_full = _initial_field(
        initial_displacements, n_nodes, fixed, "initial_displacements")
    initial_v_full = _initial_field(
        initial_velocities, n_nodes, fixed, "initial_velocities")
    u = [0.0] * n_free
    v = [0.0] * n_free
    for node in range(n_nodes):
        for axis in range(3):
            free_index = free_map[3 * node + axis]
            if free_index >= 0:
                full_index = 3 * node + axis
                u[free_index] = initial_u_full[full_index]
                v[free_index] = initial_v_full[full_index]

    if nodal_forces is None:
        force_source = None
    elif isinstance(nodal_forces, Mapping):
        force_source = nodal_forces
    elif callable(nodal_forces):
        force_source = nodal_forces
    else:
        raise ModelError(
            "nodal_forces must be a mapping, a callable or None")

    def forces_at(time):
        if force_source is None:
            return [0.0] * n_free
        mapping = force_source(time) if callable(force_source) else force_source
        return _force_vector(mapping, n_nodes, free_map, n_free)

    K, M, total_mass = _assemble(
        points, cells, determinants, volumes, young, nu, density,
        mass_formulation, free_map, n_free)
    C = [[alpha * M[i][j] + rayleigh_k * K[i][j]
          for j in range(n_free)] for i in range(n_free)]

    L_mass = _cholesky(M, "mass matrix M_ff")
    f = forces_at(0.0)
    Ku0 = _matvec(K, u)
    Cv0 = _matvec(C, v)
    rhs0 = [f[i] - Cv0[i] - Ku0[i] for i in range(n_free)]
    a = _solve_cholesky(L_mass, rhs0)

    dt2 = dt * dt
    if not math.isfinite(dt2):
        raise ModelError("dt_s is outside the finite time-step range")
    if not math.isfinite(n_steps * dt):
        raise ModelError("n_steps * dt_s is outside the finite time range")
    beta_dt = beta_value * dt
    beta_dt2 = beta_value * dt2
    if not (beta_dt > 0.0 and beta_dt2 > 0.0
            and math.isfinite(beta_dt) and math.isfinite(beta_dt2)):
        raise ModelError(
            "Newmark effective coefficients are outside the finite range")
    c_mass = 1.0 / beta_dt2
    c_damp = gamma_value / beta_dt
    if not all(math.isfinite(value) for value in (c_mass, c_damp)):
        raise ModelError(
            "Newmark effective coefficients are outside the finite range")
    K_eff = [[
        K[i][j] + c_damp * C[i][j] + c_mass * M[i][j]
        for j in range(n_free)] for i in range(n_free)]
    if any(not math.isfinite(value) for row in K_eff for value in row):
        raise ModelError(
            "Newmark effective stiffness is outside the finite range")
    L_eff = _cholesky(K_eff, "effective stiffness K_eff")

    def make_step(index, time, u_free, v_free, a_free, f_vector):
        try:
            Ma = _matvec(M, a_free)
            Cv = _matvec(C, v_free)
            Ku = _matvec(K, u_free)
            residual = [
                f_vector[i] - Ma[i] - Cv[i] - Ku[i]
                for i in range(n_free)]
            residual_norm = _norm(residual)
            scale = (_norm(f_vector) + _norm(Ma)
                     + _norm(Cv) + _norm(Ku))
            if scale > 0.0:
                relative = residual_norm / scale
            elif residual_norm == 0.0:
                relative = 0.0
            else:
                relative = math.inf
            if not math.isfinite(relative) or relative > _RESIDUAL_LIMIT:
                raise SolveFailed(
                    f"step {index} relative dynamic residual {relative!r} "
                    f"exceeds {_RESIDUAL_LIMIT}")
            Mv = _matvec(M, v_free)
            kinetic = 0.5 * _dot(v_free, Mv)
            strain = 0.5 * _dot(u_free, Ku)
            total = kinetic + strain
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"step {index} produced a non-finite energy or residual"
            ) from None
        if not all(math.isfinite(value)
                   for value in (kinetic, strain, total, relative)):
            raise SolveFailed(
                f"step {index} produced a non-finite energy or residual")
        displacements = _full_field(u_free, free_map, n_nodes)
        velocities = _full_field(v_free, free_map, n_nodes)
        accelerations = _full_field(a_free, free_map, n_nodes)
        max_displacement = 0.0
        for row in displacements:
            magnitude = math.hypot(row[0], row[1], row[2])
            if magnitude > max_displacement:
                max_displacement = magnitude
        return DynamicStep3D(
            step=index,
            time_s=time,
            displacements=displacements,
            velocities=velocities,
            accelerations=accelerations,
            kinetic_energy_J=kinetic,
            strain_energy_J=strain,
            total_energy_J=total,
            max_displacement_m=max_displacement,
            relative_residual=relative,
        )

    steps = [make_step(0, 0.0, u, v, a, f)]
    for index in range(1, n_steps + 1):
        u_pred = [
            u[i] + dt * v[i] + dt2 * (0.5 - beta_value) * a[i]
            for i in range(n_free)]
        v_pred = [
            v[i] + dt * (1.0 - gamma_value) * a[i]
            for i in range(n_free)]
        time = index * dt
        f = forces_at(time)
        Mu_pred = _matvec(M, u_pred)
        Cu_pred = _matvec(C, u_pred)
        Cv_pred = _matvec(C, v_pred)
        rhs = [
            f[i] + c_mass * Mu_pred[i]
            + c_damp * Cu_pred[i] - Cv_pred[i]
            for i in range(n_free)]
        u_new = _solve_cholesky(L_eff, rhs)
        delta = [u_new[i] - u_pred[i] for i in range(n_free)]
        a_new = [c_mass * value for value in delta]
        v_new = [v_pred[i] + c_damp * delta[i]
                 for i in range(n_free)]
        steps.append(make_step(index, time, u_new, v_new, a_new, f))
        u, v, a = u_new, v_new, a_new

    from . import results as _results
    return TransientResult3D(
        steps=tuple(steps),
        dt_s=dt,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=rayleigh_k,
        total_mass_kg=total_mass,
        _mesh_fingerprint=_results._mesh_geometry_fingerprint(mesh),
    )
