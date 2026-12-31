"""Transient dynamics of linear elastic T3 plane meshes.

The module is a pure-standard-library dense implicit Newmark-beta solver for
small and moderate two-dimensional meshes.  It assembles the exact T3
stiffness matrix (plane stress or plane strain) and either a consistent or a
lumped mass matrix, reduces to the free degrees of freedom, and advances the
semi-discrete equations of motion

    M a + C v + K u = f(t),       C = alpha M + beta K

with the average-acceleration Newmark scheme (beta=0.25, gamma=0.5 by
default).  The initial acceleration is obtained from the exact dynamic
equilibrium at t = 0, then the effective tangent

    K_eff = K + (gamma/(beta dt)) C + (1/(beta dt^2)) M

is factorised once by Cholesky and reused at every constant-step iteration.
The dense solver is deliberately limited to 240 free DOFs: beyond that size a
sparse solver is required.  The mesh is read-only; supports are homogeneous
(zero prescribed displacement), so any non-zero prescribed value is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import operator
import sys

from . import _check
from .errors import ModelError, SolveFailed
from .mesh import Mesh

DENSE_DOF_LIMIT = 240
_RESIDUAL_LIMIT = 1e-10


@dataclass(frozen=True)
class DynamicStep2D:
    """Immutable state of one time step, including step 0 at ``t = 0``.

    ``displacements``, ``velocities`` and ``accelerations`` hold all mesh
    nodes in order as ``(ux, uy)`` pairs.  Energies are in J, displacements in
    m and ``relative_residual`` is the normalised dynamic equilibrium residual
    at the step.
    """

    step: int
    time_s: float
    displacements: tuple[tuple[float, float], ...]
    velocities: tuple[tuple[float, float], ...]
    accelerations: tuple[tuple[float, float], ...]
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    max_displacement_m: float
    relative_residual: float

    def to_dict(self):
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
class TransientResult2D:
    """Result of a 2D transient dynamic analysis."""

    steps: tuple[DynamicStep2D, ...]
    dt_s: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    plane_strain: bool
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
            "plane_strain": self.plane_strain,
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
            self, mesh, path, dim=2, cell_groups=cell_groups)


def _validate_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != 2:
        raise ModelError("transient 2D dynamics requires a 2D mesh")
    try:
        points = tuple(mesh.points)
        cells = tuple(mesh.cells)
    except TypeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if not points:
        raise ModelError("the mesh has no point")
    if not cells:
        raise ModelError("transient dynamics requires at least one element")
    clean_points = []
    for point in points:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("transient 2D dynamics requires 2D points")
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


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y"):
            raise ModelError(
                f"axis must be 'x' or 'y', got {raw_axis!r}")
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
        raise ModelError(
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})")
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
                    "transient dynamics requires homogeneous fixed displacements "
                    f"(value 0), got {number!r}")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of (node, axis) pairs") from None
    fixed = {}
    for entry in entries:
        fixed[_dof_from_entry(entry, n_nodes, "fixed_dofs")] = 0.0
    return fixed


def _field_mapping(values, n_nodes, fixed, label, *, reject_nonzero_fixed):
    """Normalises a `(node, axis) -> float` mapping of nodal field values."""
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Mapping):
        raise ModelError(f"{label} must be a mapping of (node, axis) to values")
    parsed = {}
    for key, value in values.items():
        dof = _dof_from_entry(key, n_nodes, label)
        number = _check.number(value, label)
        if reject_nonzero_fixed and dof in fixed and number != 0.0:
            raise ModelError(
                f"{label} on fixed DOF node {dof[0]} axis {'xy'[dof[1]]!r} "
                f"must be zero, got {number!r}")
        parsed[dof] = number
    return parsed


def _force_vector(raw, n_nodes, free_map, n_free):
    if not isinstance(raw, Mapping):
        raise ModelError("nodal_forces callable must return a mapping")
    forces = [0.0] * n_free
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        number = _check.number(value, "nodal_forces")
        index = free_map[dof[0] * 2 + dof[1]]
        if index >= 0:
            forces[index] += number
    return forces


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
                        f"(pivot {s!r} at DOF {i}); check the mesh and "
                        "fixed_dofs")
                Li[j] = math.sqrt(s)
            else:
                Li[j] = s / Lj[j]
    return L


def _solve_lower(L, b):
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
    return _solve_upper_transpose(L, _solve_lower(L, b))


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


def _relative_residual(ma, cv, ku, f):
    residual = [a + b + c - d for a, b, c, d in zip(ma, cv, ku, f)]
    numerator = _norm(residual)
    denominator = _norm(ma) + _norm(cv) + _norm(ku) + _norm(f)
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _full_vectors(values, free_map, n_nodes):
    rows = []
    for node in range(n_nodes):
        ux_index = free_map[2 * node]
        uy_index = free_map[2 * node + 1]
        ux = values[ux_index] if ux_index >= 0 else 0.0
        uy = values[uy_index] if uy_index >= 0 else 0.0
        rows.append((ux, uy))
    return tuple(rows)


def _make_step(step_index, time_s, u, v, a, f, K, M, C, free_map, n_nodes):
    ma = _matvec(M, a)
    mv = _matvec(M, v)
    cv = _matvec(C, v)
    ku = _matvec(K, u)
    residual = _relative_residual(ma, cv, ku, f)
    kinetic = 0.5 * _dot(v, mv)
    strain = 0.5 * _dot(u, ku)
    total = kinetic + strain
    if not all(math.isfinite(value) for value in
               (kinetic, strain, total, residual)):
        raise SolveFailed(
            f"step {step_index}: non-finite energy or residual")
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"step {step_index}: relative dynamic residual {residual!r} "
            f"exceeds {_RESIDUAL_LIMIT}")
    displacements = _full_vectors(u, free_map, n_nodes)
    max_displacement = max(
        (math.hypot(ux, uy) for ux, uy in displacements), default=0.0)
    return DynamicStep2D(
        step=step_index,
        time_s=time_s,
        displacements=displacements,
        velocities=_full_vectors(v, free_map, n_nodes),
        accelerations=_full_vectors(a, free_map, n_nodes),
        kinetic_energy_J=kinetic,
        strain_energy_J=strain,
        total_energy_J=total,
        max_displacement_m=max_displacement,
        relative_residual=residual,
    )


def solve_transient_2d(
        mesh: Mesh,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
        dt_s: float,
        n_steps: int,
        initial_displacements: Mapping[tuple[int, str], float] | None = None,
        initial_velocities: Mapping[tuple[int, str], float] | None = None,
        nodal_forces: Mapping[tuple[int, str], float] | Callable[[float], Mapping[tuple[int, str], float]] | None = None,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        beta: float = 0.25,
        gamma: float = 0.5,
) -> TransientResult2D:
    """Solves the 2D T3 transient Newmark-beta problem.

    The returned history contains step 0 at ``t = 0`` (the exact initial
    acceleration state) followed by ``n_steps`` solutions, so ``len(steps)``
    is ``n_steps + 1``.  Supports are homogeneous: any non-zero prescribed
    value in ``fixed_dofs`` is rejected.  Meshes above 240 free DOFs are
    refused.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False ({type(plane_strain).__name__})")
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
    thickness = _check.number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError(
            f"thickness_m must be greater than zero, got {thickness!r}")
    dt = _check.number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError(f"dt_s must be greater than zero, got {dt!r}")
    if isinstance(n_steps, bool):
        raise ModelError(
            f"n_steps must be a positive integer ({type(n_steps).__name__})")
    try:
        n_steps = operator.index(n_steps)
    except TypeError:
        raise ModelError(
            f"n_steps must be a positive integer ({type(n_steps).__name__})") from None
    if n_steps < 1 or n_steps > 100_000:
        raise ModelError("n_steps must be between 1 and 100000")
    alpha = _check.number(rayleigh_alpha, "rayleigh_alpha")
    if not alpha >= 0.0:
        raise ModelError(
            f"rayleigh_alpha must be greater than or equal to zero, got {alpha!r}")
    beta_damp = _check.number(rayleigh_beta, "rayleigh_beta")
    if not beta_damp >= 0.0:
        raise ModelError(
            f"rayleigh_beta must be greater than or equal to zero, got {beta_damp!r}")
    beta_newmark = _check.number(beta, "beta")
    if not beta_newmark > 0.0:
        raise ModelError(f"beta must be greater than zero, got {beta_newmark!r}")
    gamma_newmark = _check.number(gamma, "gamma")
    if not gamma_newmark >= 0.5:
        raise ModelError(f"gamma must be greater than or equal to 0.5, got {gamma_newmark!r}")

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
        raise ModelError("transient dynamics needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python transient "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")

    initial_u = {}
    if initial_displacements is not None:
        initial_u = _field_mapping(
            initial_displacements, n_nodes, fixed, "initial_displacements",
            reject_nonzero_fixed=True)
    initial_v = {}
    if initial_velocities is not None:
        initial_v = _field_mapping(
            initial_velocities, n_nodes, fixed, "initial_velocities",
            reject_nonzero_fixed=True)

    if nodal_forces is None:
        def load_at(_time):
            return [0.0] * n_free
    elif callable(nodal_forces):
        def load_at(time):
            return _force_vector(
                nodal_forces(time), n_nodes, free_map, n_free)
    elif isinstance(nodal_forces, Mapping):
        constant = _force_vector(nodal_forces, n_nodes, free_map, n_free)
        def load_at(_time):
            return list(constant)
    else:
        raise ModelError(
            "nodal_forces must be a mapping, a callable or None")

    # A degenerate time step can underflow dt^2 or overflow the Newmark
    # coefficients; reject it before assembling the effective matrix.
    dt2 = dt * dt
    if not math.isfinite(dt2) or dt2 <= 0.0:
        raise ModelError(f"dt_s is outside the stable floating-point range: {dt!r}")
    try:
        m_eff = 1.0 / (beta_newmark * dt2)
        c_eff = gamma_newmark / (beta_newmark * dt)
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            f"dt_s is outside the stable floating-point range: {dt!r}") from None
    if not (math.isfinite(m_eff) and m_eff > 0.0
            and math.isfinite(c_eff) and c_eff >= 0.0):
        raise ModelError(f"dt_s is outside the stable floating-point range: {dt!r}")

    K, M, total_mass = _assemble(
        points, cells, young, nu, density, thickness, plane_strain,
        mass_formulation, free_map, n_free)
    C = [[alpha * M[i][j] + beta_damp * K[i][j] for j in range(n_free)]
         for i in range(n_free)]
    if not all(math.isfinite(value)
               for matrix in (K, M, C) for row in matrix for value in row):
        raise ModelError(
            "assembled stiffness, mass or damping matrix has a non-finite entry")

    L_mass = _cholesky(M, "mass matrix M_ff")
    K_eff = [[K[i][j] + c_eff * C[i][j] + m_eff * M[i][j]
              for j in range(n_free)] for i in range(n_free)]
    L_eff = _cholesky(K_eff, "effective stiffness matrix K_eff")

    u = [initial_u.get((node, axis), 0.0)
         for node in range(n_nodes) for axis in (0, 1)
         if free_map[2 * node + axis] >= 0]
    v = [initial_v.get((node, axis), 0.0)
         for node in range(n_nodes) for axis in (0, 1)
         if free_map[2 * node + axis] >= 0]
    f0 = load_at(0.0)
    ku0 = _matvec(K, u)
    cv0 = _matvec(C, v)
    a = _solve(L_mass, [f0[i] - cv0[i] - ku0[i] for i in range(n_free)])

    steps = [
        _make_step(0, 0.0, u, v, a, f0, K, M, C, free_map, n_nodes)
    ]
    for step_index in range(1, n_steps + 1):
        time_s = step_index * dt
        u_tilde = [u[i] + dt * v[i] + dt2 * (0.5 - beta_newmark) * a[i]
                   for i in range(n_free)]
        v_tilde = [v[i] + dt * (1.0 - gamma_newmark) * a[i]
                   for i in range(n_free)]
        f = load_at(time_s)
        m_ut = _matvec(M, u_tilde)
        c_argument = [c_eff * u_tilde[i] - v_tilde[i] for i in range(n_free)]
        c_term = _matvec(C, c_argument)
        rhs = [f[i] + m_eff * m_ut[i] + c_term[i] for i in range(n_free)]
        u_new = _solve(L_eff, rhs)
        a_new = [(u_new[i] - u_tilde[i]) * m_eff for i in range(n_free)]
        v_new = [v_tilde[i] + gamma_newmark * dt * a_new[i]
                 for i in range(n_free)]
        step = _make_step(
            step_index, time_s, u_new, v_new, a_new, f,
            K, M, C, free_map, n_nodes)
        steps.append(step)
        u, v, a = u_new, v_new, a_new

    from . import results as _results
    return TransientResult2D(
        steps=tuple(steps),
        dt_s=dt,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        plane_strain=plane_strain,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=beta_damp,
        total_mass_kg=total_mass,
        _mesh_fingerprint=_results._mesh_geometry_fingerprint(mesh),
    )
