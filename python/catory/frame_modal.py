"""Free-vibration modal analysis of 2D Euler-Bernoulli frames.

The module is a pure-standard-library dense eigensolver for small and
moderate two-dimensional frame and beam-column models with three degrees of
freedom per node ``(ux, uy, rz)``.  Each straight prismatic member has six
local degrees of freedom ``(u_i, v_i, theta_i, u_j, v_j, theta_j)``.  The
exact Euler-Bernoulli local stiffness matrix (axial ``EA/L`` and bending
terms built from ``EI``) and an exact local mass matrix are transformed to
global coordinates with ``T^T K_loc T`` and ``T^T M_loc T``.

Mass formulations
-----------------
``consistent`` uses the exact 6x6 Euler-Bernoulli consistent mass matrix.
With ``m_el = rho A L`` (evaluated through ``frexp``/``ldexp`` so neither
``rho A`` nor ``L`` has to be formed separately), the local mass matrix is

* axial ``(u_i, u_j)``: ``(m_el / 6) [[2, 1], [1, 2]]``;
* bending ``(v_i, theta_i, v_j, theta_j)``:
  ``(m_el / 420) [[156, 22L, 54, -13L],
                  [22L, 4L^2, 13L, -3L^2],
                  [54, 13L, 156, -22L],
                  [-13L, -3L^2, -22L, 4L^2]]``.

``lumped`` places ``m_el / 2`` on each translational local DOF
``u_i, v_i, u_j, v_j`` and a strictly positive rotary inertia
``m_el L^2 / 420`` on each rotation ``theta_i, theta_j`` (the HRZ
rotational term scaled by the beam rotary inertia coefficient).  Keeping
the rotational terms positive makes the free mass matrix ``M_ff`` strictly
positive definite even when every translational DOF is constrained.

Numerical method
----------------
After validating every connected component against the three 2D rigid-body
modes, ``K_ff / k_scale`` is factored by a normalized Cholesky to detect
mechanisms independently of ``E`` and of the user tolerance.  The
generalized eigenproblem ``K_ff phi = omega^2 M_ff phi`` is reduced through
the Cholesky factor of ``M_ff / m_scale`` and diagonalized with cyclic
Jacobi.  Jacobi always uses ``min(tol, 1e-12)`` so the spectral ordering is
insensitive to a loose user tolerance.  Every retained mode is
mass-normalised (``phi^T M phi = 1``), corrected against the transformed
residual, re-orthogonalised, checked for both the relative residual and
M-orthonormality below ``1e-10``, and given a deterministic sign.  The dense
solver is deliberately limited to 240 free DOFs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import sys
import operator

from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 240
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-14
_RANK_LIMIT = 1e-12
_AXES = ("x", "y", "rz")


def _number(value, name):
    """Finite float, without formatting arbitrarily large inputs."""
    if isinstance(value, (str, bytes, bytearray, bool)):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _positive(value, name):
    result = _number(value, name)
    if not result > 0.0:
        raise ModelError(f"{name} must be greater than zero")
    return result


def _integer(value, name):
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if result < 0:
        raise ModelError(f"{name} must be non-negative")
    if result > (1 << 63) - 1:
        raise ModelError(f"{name} is too large")
    return result


def _finite_json_number(value, name):
    """Validate a finite JSON-compatible number without echoing huge input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ModelError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _fsum(terms, label):
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


@dataclass(frozen=True)
class FrameModalMember2D:
    """One 2D Euler-Bernoulli frame member used in modal analysis."""

    node_i: int
    node_j: int
    young_Pa: float
    area_m2: float
    inertia_m4: float
    density_kg_m3: float

    def __post_init__(self):
        object.__setattr__(self, "node_i", _integer(self.node_i, "node_i"))
        object.__setattr__(self, "node_j", _integer(self.node_j, "node_j"))
        object.__setattr__(
            self, "young_Pa", _positive(self.young_Pa, "young_Pa"))
        object.__setattr__(
            self, "area_m2", _positive(self.area_m2, "area_m2"))
        object.__setattr__(
            self, "inertia_m4", _positive(self.inertia_m4, "inertia_m4"))
        object.__setattr__(
            self, "density_kg_m3",
            _positive(self.density_kg_m3, "density_kg_m3"))

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _finite_json_number(self.node_i, "node_i")
        _finite_json_number(self.node_j, "node_j")
        _finite_json_number(self.young_Pa, "young_Pa")
        _finite_json_number(self.area_m2, "area_m2")
        _finite_json_number(self.inertia_m4, "inertia_m4")
        _finite_json_number(self.density_kg_m3, "density_kg_m3")
        return {
            "node_i": self.node_i,
            "node_j": self.node_j,
            "young_Pa": self.young_Pa,
            "area_m2": self.area_m2,
            "inertia_m4": self.inertia_m4,
            "density_kg_m3": self.density_kg_m3,
        }


@dataclass(frozen=True)
class FrameMode2D:
    """One mass-normalised 2D free-vibration mode.

    ``displacements`` is a tuple of ``(ux, uy, rz)`` triples, one per node.
    The vector is normalised so that ``phi^T M phi = 1`` and its sign is
    fixed by making the largest-magnitude free component positive.
    """

    mode_index: int
    frequency_hz: float
    omega_rad_s: float
    displacements: tuple
    max_amplitude_m: float
    relative_residual: float

    @property
    def frequency_Hz(self) -> float:
        """Natural frequency in Hz (alias of ``frequency_hz`` matching 3D API)."""
        return self.frequency_hz

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        if (isinstance(self.mode_index, bool)
                or not isinstance(self.mode_index, int)
                or self.mode_index < 1
                or self.mode_index > 10**9):
            raise ModelError("mode_index must be a positive integer")
        frequency = _finite_json_number(self.frequency_hz, "frequency_hz")
        omega = _finite_json_number(self.omega_rad_s, "omega_rad_s")
        amplitude = _finite_json_number(
            self.max_amplitude_m, "max_amplitude_m")
        residual = _finite_json_number(
            self.relative_residual, "relative_residual")
        if frequency < 0.0 or omega < 0.0 or amplitude < 0.0 or residual < 0.0:
            raise ModelError("mode result quantities must be non-negative")
        try:
            rows = tuple(self.displacements)
        except TypeError:
            raise ModelError("invalid mode displacement storage") from None
        clean = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ModelError("mode displacement rows must have 3 components")
            clean.append(tuple(
                _finite_json_number(value, "displacement") for value in row))
        return {
            "mode_index": self.mode_index,
            "frequency_hz": self.frequency_hz,
            "omega_rad_s": self.omega_rad_s,
            "displacements": [list(row) for row in clean],
            "max_amplitude_m": self.max_amplitude_m,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class FrameModalResult2D:
    """Result of a 2D Euler-Bernoulli frame modal analysis."""

    modes: tuple
    mass_formulation: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    total_mass_kg: float
    max_m_orthogonality_error: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        if not isinstance(self.mass_formulation, str) or (
                self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 0 or value > 10**9):
                raise ModelError(f"{name} must be a non-negative integer")
        total_mass = _finite_json_number(self.total_mass_kg, "total_mass_kg")
        if total_mass <= 0.0:
            raise ModelError("total_mass_kg must be greater than zero")
        orthogonality = _finite_json_number(
            self.max_m_orthogonality_error, "max_m_orthogonality_error")
        if orthogonality < 0.0:
            raise ModelError("max_m_orthogonality_error must be non-negative")
        try:
            modes = tuple(self.modes)
        except TypeError:
            raise ModelError("invalid modes storage") from None
        if not modes:
            raise ModelError("modes must not be empty")
        payload_modes = []
        for mode in modes:
            if not isinstance(mode, FrameMode2D):
                raise ModelError("modes must contain FrameMode2D values")
            payload = mode.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise ModelError(
                    "mode displacement count does not match n_nodes")
            payload_modes.append(payload)
        return {
            "modes": payload_modes,
            "mass_formulation": self.mass_formulation,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "total_mass_kg": self.total_mass_kg,
            "max_m_orthogonality_error": self.max_m_orthogonality_error,
        }


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in _AXES:
            raise ModelError("axis must be 'x', 'y', 'rz', 0, 1 or 2")
        return _AXES.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 'rz', 0, 1 or 2 "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y', 'rz', 0, 1 or 2 "
            f"({type(raw_axis).__name__})") from None
    if axis not in (0, 1, 2):
        raise ModelError("axis must be 'x', 'y', 'rz', 0, 1 or 2")
    return axis


def _node_in_range(value, n_nodes, name):
    node = _integer(value, name)
    if node >= n_nodes:
        raise ModelError(f"{name} index is out of range 0..{n_nodes - 1}")
    return node


def _fixed_dofs_from(raw, n_nodes):
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        entries = []
        for key, value in raw.items():
            prescribed = _number(value, "fixed displacement")
            if prescribed != 0.0:
                raise ModelError(
                    "modal analysis requires homogeneous fixed displacements "
                    "(value 0)")
            entries.append(key)
    else:
        try:
            entries = list(raw)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
    fixed = set()
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError("invalid fixed_dofs entry")
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ModelError("fixed_dofs entries must be (node, axis) pairs")
        raw_node, raw_axis = entry
        node = _node_in_range(raw_node, n_nodes, "node")
        axis = _axis_index(raw_axis)
        fixed.add((node, axis))
    return fixed


def _validate_nodes(nodes):
    if isinstance(nodes, (str, bytes, bytearray)):
        raise ModelError("nodes must be a sequence of (x, y) pairs")
    try:
        raw_nodes = list(nodes)
    except TypeError:
        raise ModelError("nodes must be a sequence of (x, y) pairs") from None
    if not raw_nodes:
        raise ModelError("the frame has no node")
    points = []
    for point in raw_nodes:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("nodes must be (x, y) pairs")
        points.append((
            _number(point[0], "coordinate"),
            _number(point[1], "coordinate"),
        ))
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of FrameModalMember2D")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError(
            "members must be a sequence of FrameModalMember2D") from None
    if not raw_members:
        raise ModelError("the frame requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, FrameModalMember2D):
            raise ModelError(
                f"member {index} must be a FrameModalMember2D "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.node_i, n_nodes, "node_i")
        node_j = _node_in_range(member.node_j, n_nodes, "node_j")
        _positive(member.young_Pa, "young_Pa")
        _positive(member.area_m2, "area_m2")
        _positive(member.inertia_m4, "inertia_m4")
        _positive(member.density_kg_m3, "density_kg_m3")
        clean.append((index, member, node_i, node_j))
    return clean


def _element_geometry(points, node_i, node_j, element_index):
    x_i, y_i = points[node_i]
    x_j, y_j = points[node_j]
    dx = x_j - x_i
    dy = y_j - y_i
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    length = math.hypot(dx, dy)
    if not math.isfinite(length):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    if not length > 0.0:
        raise ModelError(
            f"element {element_index} has zero length (coincident nodes)")
    c = dx / length
    s = dy / length
    if not math.isfinite(c) or not math.isfinite(s):
        raise ModelError(
            f"element {element_index} direction is not finite")
    return length, c, s


def _scaled_stiffness_term(coeff, young, prop, length, power):
    cm, ce = math.frexp(coeff)
    ym, ye = math.frexp(young)
    pm, pe = math.frexp(prop)
    lm, le = math.frexp(length)
    mantissa = (cm * ym * pm) / (lm ** power)
    exponent = ce + ye + pe - power * le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("element stiffness coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < sys.float_info.min * 1e6:
        raise SolveFailed(
            "element stiffness coefficient underflowed or overflowed f64")
    return out


def _local_stiffness(member, length):
    axial = _scaled_stiffness_term(
        1.0, member.young_Pa, member.area_m2, length, 1)
    k12 = _scaled_stiffness_term(
        12.0, member.young_Pa, member.inertia_m4, length, 3)
    k6 = _scaled_stiffness_term(
        6.0, member.young_Pa, member.inertia_m4, length, 2)
    k4 = _scaled_stiffness_term(
        4.0, member.young_Pa, member.inertia_m4, length, 1)
    k2 = _scaled_stiffness_term(
        2.0, member.young_Pa, member.inertia_m4, length, 1)
    K = [[0.0] * 6 for _ in range(6)]
    # Axial terms.
    K[0][0] = axial
    K[0][3] = -axial
    K[3][0] = -axial
    K[3][3] = axial
    # Bending terms for (v_i, theta_i, v_j, theta_j).
    K[1][1] = k12
    K[1][2] = k6
    K[1][4] = -k12
    K[1][5] = k6
    K[2][1] = k6
    K[2][2] = k4
    K[2][4] = -k6
    K[2][5] = k2
    K[4][1] = -k12
    K[4][2] = -k6
    K[4][4] = k12
    K[4][5] = -k6
    K[5][1] = k6
    K[5][2] = k2
    K[5][4] = -k6
    K[5][5] = k4
    return K


def _element_mass(density, area, length):
    """``m_el = rho A L`` through frexp/ldexp, refusing under/overflow."""
    dm, de = math.frexp(density)
    am, ae = math.frexp(area)
    lm, le = math.frexp(length)
    mantissa = dm * am * lm
    exponent = de + ae + le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("element mass coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < sys.float_info.min * 1e6:
        raise SolveFailed(
            "element mass coefficient underflowed or overflowed f64")
    return out


def _scaled_mass_factor(mass_el, length, length_power, coefficient,
                        divisor):
    """``mass_el * coefficient * length**length_power / divisor`` safely."""
    mm, me = math.frexp(mass_el)
    cm, ce = math.frexp(coefficient)
    lm, le = math.frexp(length)
    dm, de = math.frexp(divisor)
    mantissa = (mm * cm * (lm ** length_power)) / dm
    exponent = me + ce + length_power * le - de
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("element mass coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < sys.float_info.min * 1e6:
        raise SolveFailed(
            "element mass coefficient underflowed or overflowed f64")
    return out


def _local_mass(member, length, mass_el, mass_formulation):
    M = [[0.0] * 6 for _ in range(6)]
    if mass_formulation == "consistent":
        m2 = _scaled_mass_factor(mass_el, length, 0, 2, 6)
        m1 = _scaled_mass_factor(mass_el, length, 0, 1, 6)
        M[0][0] = m2
        M[0][3] = m1
        M[3][0] = m1
        M[3][3] = m2
        m156 = _scaled_mass_factor(mass_el, length, 0, 156, 420)
        m22l = _scaled_mass_factor(mass_el, length, 1, 22, 420)
        m54 = _scaled_mass_factor(mass_el, length, 0, 54, 420)
        m13l = _scaled_mass_factor(mass_el, length, 1, 13, 420)
        m4l2 = _scaled_mass_factor(mass_el, length, 2, 4, 420)
        m3l2 = _scaled_mass_factor(mass_el, length, 2, 3, 420)
        M[1][1] = m156
        M[1][2] = m22l
        M[1][4] = m54
        M[1][5] = -m13l
        M[2][1] = m22l
        M[2][2] = m4l2
        M[2][4] = m13l
        M[2][5] = -m3l2
        M[4][1] = m54
        M[4][2] = m13l
        M[4][4] = m156
        M[4][5] = -m22l
        M[5][1] = -m13l
        M[5][2] = -m3l2
        M[5][4] = -m22l
        M[5][5] = m4l2
        return M
    # Lumped mass: translational masses plus positive HRZ-type rotary
    # inertia m_el * L^2 / 420 so that M_ff stays strictly SPD.
    half = _scaled_mass_factor(mass_el, length, 0, 1, 2)
    rotary = _scaled_mass_factor(mass_el, length, 2, 1, 420)
    for index in (0, 1, 3, 4):
        M[index][index] = half
    for index in (2, 5):
        M[index][index] = rotary
    return M


def _transformation(c, s):
    return [
        [c, s, 0.0, 0.0, 0.0, 0.0],
        [-s, c, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c, s, 0.0],
        [0.0, 0.0, 0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]


def _transpose(matrix):
    return [[matrix[j][i] for j in range(len(matrix))]
            for i in range(len(matrix[0]))]


def _matvec(matrix, vector, label):
    out = []
    for row in matrix:
        out.append(_fsum((a * b for a, b in zip(row, vector)), label))
    return out


def _matmul(A, B, label):
    rows = len(A)
    inner = len(A[0])
    cols = len(B[0])
    result = []
    for i in range(rows):
        row = []
        Ai = A[i]
        for j in range(cols):
            row.append(_fsum(
                (Ai[k] * B[k][j] for k in range(inner)), label))
        result.append(row)
    return result


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = _fsum((0.5 * matrix[i][j], 0.5 * matrix[j][i]), label)
            result[i][j] = value
            result[j][i] = value
    return result


def _connected_components(n_nodes, adjacency):
    visited = [False] * n_nodes
    components = []
    for start in range(n_nodes):
        if not adjacency[start]:
            raise ModelError(
                f"node {start} is isolated (not attached to any member)")
        if visited[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        components.append(component)
    return components


def _check_rigid_body_constraints(points, components, fixed):
    """Every connected component must suppress the 3 2D rigid-body modes."""
    for component in components:
        base_x, base_y = points[component[0]]
        offsets = []
        scale = 0.0
        for node in component:
            dx = points[node][0] - base_x
            dy = points[node][1] - base_y
            if not math.isfinite(dx) or not math.isfinite(dy):
                raise SolveFailed(
                    "connected component coordinate normalization failed")
            offsets.append((dx, dy))
            if abs(dx) > scale:
                scale = abs(dx)
            if abs(dy) > scale:
                scale = abs(dy)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("connected component has degenerate coordinates")
        count = len(component)
        inv_count = 1.0 / count
        normalized = [(dx / scale, dy / scale) for dx, dy in offsets]
        mean_x = _fsum(
            (nx * inv_count for nx, _ in normalized), "component centroid")
        mean_y = _fsum(
            (ny * inv_count for _, ny in normalized), "component centroid")
        rows = []
        for node, (nx, ny) in zip(component, normalized):
            dx = nx - mean_x
            dy = ny - mean_y
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, dx])
            if (node, 2) in fixed:
                rows.append([0.0, 0.0, 1.0])
        if len(rows) < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(3):
            if rank >= n_rows:
                break
            pivot_row = max(
                range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= _RANK_LIMIT:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_pivot = 1.0 / pivot
            pivot_values = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_pivot
                if factor == 0.0:
                    continue
                target = rows[r]
                for c in range(col, 3):
                    target[c] -= factor * pivot_values[c]
            rank += 1
            if rank == 3:
                break
        if rank < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


def _cholesky(matrix, label, pivot_limit=0.0):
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
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
            if i == j:
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
                if not value > 0.0 or value <= pivot_limit:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); a mechanism or unconstrained "
                        "rigid-body mode is present, check fixed_dofs")
                lower_i[j] = math.sqrt(value)
            else:
                divisor = lower_j[j]
                if divisor == 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(zero pivot at DOF {j})")
                lower_i[j] = value / divisor
                if not math.isfinite(lower_i[j]):
                    raise SolveFailed(f"{label} factorization overflowed f64")
    return lower


def _solve_lower_columns(lower, matrix):
    n = len(lower)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = list(matrix[i])
        lower_i = lower[i]
        for k in range(i):
            factor = lower_i[k]
            if factor == 0.0:
                continue
            solved_k = result[k]
            for col in range(n):
                row[col] -= factor * solved_k[col]
                if not math.isfinite(row[col]):
                    raise SolveFailed("forward substitution overflowed f64")
        inv = 1.0 / lower_i[i]
        for col in range(n):
            row[col] *= inv
            if not math.isfinite(row[col]):
                raise SolveFailed("forward substitution overflowed f64")
        result[i] = row
    return result


def _solve_lower_vector(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        row = lower[i]
        value = vector[i]
        for k in range(i):
            value -= row[k] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("forward substitution overflowed f64")
        result[i] = value / row[i]
        if not math.isfinite(result[i]):
            raise SolveFailed("forward substitution produced a non-finite value")
    return result


def _solve_upper_transpose(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, n):
            value -= lower[k][i] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("back substitution overflowed f64")
        result[i] = value / lower[i][i]
        if not math.isfinite(result[i]):
            raise SolveFailed("back substitution produced a non-finite value")
    return result


def _jacobi_eigen(A, tol):
    n = len(A)
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    diagonal_scale = max(abs(A[i][i]) for i in range(n))
    if not math.isfinite(diagonal_scale) or diagonal_scale <= 0.0:
        raise SolveFailed("transformed stiffness matrix has invalid scale")
    threshold = tol * max(diagonal_scale, 1e-300)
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
                if not math.isfinite(disc) or disc == 0.0:
                    raise SolveFailed("Jacobi rotation is not finite")
                if delta != 0.0:
                    denom = delta + math.copysign(disc, delta)
                else:
                    denom = disc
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


def _dot(a, b, label):
    return _fsum((x * y for x, y in zip(a, b)), label)


def _mode_relative_residual(kphi, omega2_mphi):
    """||K phi - omega^2 M phi|| / (||K phi|| + ||omega^2 M phi||).

    Both vectors are first scaled directly by
    ``s = max(max(|K phi|), max(|omega^2 M phi|))`` and measured with
    ``math.hypot`` so arbitrary finite scales stay accurate.
    """
    max_k = max((abs(value) for value in kphi), default=0.0)
    max_m = max((abs(value) for value in omega2_mphi), default=0.0)
    scale = max(max_k, max_m)
    if not math.isfinite(scale) or scale <= 0.0:
        return math.inf
    k_scaled = [value / scale for value in kphi]
    m_scaled = [value / scale for value in omega2_mphi]
    try:
        numerator = math.hypot(
            *(a - b for a, b in zip(k_scaled, m_scaled)))
        denominator = math.hypot(*k_scaled) + math.hypot(*m_scaled)
    except (OverflowError, ValueError):
        return math.inf
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator == 0.0):
        return math.inf
    return numerator / denominator


def _physical_eigenvalue(mu, k_scale, m_scale):
    mm, me = math.frexp(mu)
    km, ke = math.frexp(k_scale)
    dm, de = math.frexp(m_scale)
    try:
        value = math.ldexp(mm * km / dm, me + ke - de)
    except OverflowError:
        raise SolveFailed("mode eigenvalue overflowed f64") from None
    if not math.isfinite(value) or value <= 0.0:
        raise SolveFailed(
            "mode eigenvalue underflowed or is not positive")
    return value


def solve_frame_modal_2d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
) -> FrameModalResult2D:
    """Solve the free-vibration eigenproblem of a 2D Euler-Bernoulli frame.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember2D`.  ``fixed_dofs``
    accepts a mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"rz"`` (or ``0, 1,
    2``).  The first ``n_modes`` mass-normalised modes are returned sorted
    by increasing frequency.  At most :data:`DENSE_DOF_LIMIT` free DOFs are
    accepted.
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
            f"n_modes must be a positive integer ({type(n_modes).__name__})"
        ) from None
    if n_modes < 1:
        raise ModelError("n_modes must be at least 1")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")

    points = _validate_nodes(nodes)
    n_nodes = len(points)
    clean_members = _validate_members(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)

    adjacency = [set() for _ in range(n_nodes)]
    records = []
    for index, member, node_i, node_j in clean_members:
        if node_i == node_j:
            raise ModelError(
                f"element {index} has zero length (coincident nodes)")
        length, c, s = _element_geometry(points, node_i, node_j, index)
        adjacency[node_i].add(node_j)
        adjacency[node_j].add(node_i)
        records.append({
            "index": index,
            "member": member,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "c": c,
            "s": s,
            "dofs": [
                3 * node_i, 3 * node_i + 1, 3 * node_i + 2,
                3 * node_j, 3 * node_j + 1, 3 * node_j + 2,
            ],
        })

    components = _connected_components(n_nodes, adjacency)

    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("modal analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python modal solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    _check_rigid_body_constraints(points, components, fixed)

    # Element masses and the exact total mass are validated before the mass
    # matrices are assembled so an overflowing total is always reported as
    # a total_mass_kg refusal.
    mass_terms = []
    for record in records:
        member = record["member"]
        mass_el = _element_mass(
            member.density_kg_m3, member.area_m2, record["length"])
        record["mass_el"] = mass_el
        mass_terms.append(mass_el)
    try:
        total_mass = math.fsum(mass_terms)
    except (OverflowError, ValueError):
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")

    stiffness_terms = [{} for _ in range(n_free)]
    mass_buckets = [{} for _ in range(n_free)]

    def add_term(buckets, row, column, value):
        bucket = buckets[row].get(column)
        if bucket is None:
            buckets[row][column] = [value]
        else:
            bucket.append(value)

    for record in records:
        member = record["member"]
        length = record["length"]
        c = record["c"]
        s = record["s"]
        T = _transformation(c, s)
        Tt = _transpose(T)
        K_local = _local_stiffness(member, length)
        M_local = _local_mass(
            member, length, record["mass_el"], mass_formulation)
        K_global = _matmul(
            Tt, _matmul(K_local, T, "element stiffness transformation"),
            "element stiffness transformation")
        M_global = _matmul(
            Tt, _matmul(M_local, T, "element mass transformation"),
            "element mass transformation")
        local_free = [free_map[dof] for dof in record["dofs"]]
        for i in range(6):
            gi = local_free[i]
            if gi < 0:
                continue
            K_row = K_global[i]
            M_row = M_global[i]
            for j in range(6):
                gj = local_free[j]
                if gj < 0:
                    continue
                add_term(stiffness_terms, gi, gj, K_row[j])
                add_term(mass_buckets, gi, gj, M_row[j])

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for row in range(n_free):
        for column, terms in stiffness_terms[row].items():
            K[row][column] = _fsum(terms, "assembled free stiffness")
        for column, terms in mass_buckets[row].items():
            M[row][column] = _fsum(terms, "assembled free mass")
    K = _symmetrise(K, "stiffness symmetrisation")
    M = _symmetrise(M, "mass symmetrisation")
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise SolveFailed(f"assembled {label} has non-finite entries")

    # Mechanism detection independent of E and user tol: normalized
    # Cholesky factorization of K_ff / k_scale.
    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not all(math.isfinite(value)
               for row in K_scaled for value in row):
        raise SolveFailed("normalized stiffness matrix is not finite")
    _cholesky(K_scaled, "stiffness matrix K_ff", _PIVOT_LIMIT)

    m_scale = max((abs(M[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    M_scaled = [[value / m_scale for value in row] for row in M]
    if not all(math.isfinite(value)
               for row in M_scaled for value in row):
        raise SolveFailed("normalized mass matrix is not finite")
    L_mass = _cholesky(M_scaled, "mass matrix M_ff")

    # A = L^-1 K_s L^-T with M_s = L L^T.
    C = _solve_lower_columns(L_mass, K_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L_mass, CT)
    A = [[0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not all(math.isfinite(value) for row in A for value in row):
        raise SolveFailed("transformed eigenmatrix has non-finite entries")
    A_original = [list(row) for row in A]

    tol_effective = min(tol, 1e-12)
    raw_eigenvalues, V = _jacobi_eigen(A, tol_effective)
    order = sorted(
        range(n_free), key=lambda idx: (raw_eigenvalues[idx], idx))
    smallest = raw_eigenvalues[order[0]]
    largest = raw_eigenvalues[order[-1]]
    if not math.isfinite(smallest) or not math.isfinite(largest):
        raise SolveFailed("the eigensolver produced a non-finite eigenvalue")
    if smallest <= 0.0:
        raise ModelError(
            "stiffness matrix has a non-positive eigenvalue; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")

    chosen = order[:n_modes]

    def scaled_mode_state(y, mu_value):
        phi = _solve_upper_transpose(L_mass, y)
        M_phi = _matvec(M_scaled, phi, "scaled mass product")
        modal_mass = _dot(phi, M_phi, "scaled modal mass")
        if not math.isfinite(modal_mass) or not modal_mass > 0.0:
            raise SolveFailed("invalid scaled modal mass")
        factor = 1.0 / math.sqrt(modal_mass)
        phi = [value * factor for value in phi]
        M_phi = [value * factor for value in M_phi]
        K_phi = _matvec(K_scaled, phi, "scaled stiffness product")
        omega2_m = [mu_value * value for value in M_phi]
        if any(not math.isfinite(value) for value in omega2_m):
            raise SolveFailed("scaled eigenvalue product is not finite")
        residual = _mode_relative_residual(K_phi, omega2_m)
        return phi, residual, M_phi

    modes_scaled = []
    scaled_eigenvalues = []
    scaled_residuals = []
    for position, idx in enumerate(chosen, 1):
        mu = raw_eigenvalues[idx]
        if not math.isfinite(mu) or mu <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive "
                "eigenvalue; check for a mechanism")
        y = [V[i][idx] for i in range(n_free)]
        norm_y = math.hypot(*y)
        if not math.isfinite(norm_y) or not norm_y > 0.0:
            raise SolveFailed(f"invalid eigenvector for mode {position}")
        y = [value / norm_y for value in y]
        phi, residual, _ = scaled_mode_state(y, mu)
        # Up to two transformed-coordinate refinement steps remove the
        # roundoff left by the Jacobi tolerance and triangular solves.
        for _ in range(2):
            if math.isfinite(residual) and residual <= 1e-12:
                break
            Ay = _matvec(A_original, y, "transformed stiffness product")
            r = [a - mu * b for a, b in zip(Ay, y)]
            correction = [0.0] * n_free
            scale_eig = max(abs(mu), 1e-300)
            changed = False
            for k in range(n_free):
                if k == idx:
                    continue
                difference = raw_eigenvalues[k] - mu
                if abs(difference) <= 1e-12 * scale_eig:
                    continue
                column = [V[i][k] for i in range(n_free)]
                coefficient = -_dot(column, r, "mode refinement") / difference
                if not math.isfinite(coefficient):
                    raise SolveFailed("mode refinement coefficient is not finite")
                if coefficient != 0.0:
                    for i in range(n_free):
                        correction[i] += coefficient * column[i]
                    changed = True
            if not changed:
                break
            y_new = [a + b for a, b in zip(y, correction)]
            if any(not math.isfinite(value) for value in y_new):
                raise SolveFailed("mode refinement produced a non-finite vector")
            norm_y = math.hypot(*y_new)
            if not math.isfinite(norm_y) or not norm_y > 0.0:
                raise SolveFailed("mode refinement lost the eigenvector norm")
            y = [value / norm_y for value in y_new]
            Ay_new = _matvec(A_original, y, "transformed stiffness product")
            mu = _dot(y, Ay_new, "Rayleigh quotient")
            if not math.isfinite(mu) or mu <= 0.0:
                raise ModelError(
                    "generalised eigenproblem produced a non-positive "
                    "eigenvalue; check for a mechanism")
            phi, residual, _ = scaled_mode_state(y, mu)
        if not (math.isfinite(residual) and residual <= _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {position} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        modes_scaled.append(phi)
        scaled_eigenvalues.append(mu)
        scaled_residuals.append(residual)

    # Final M-orthonormalisation and strict verification on the retained
    # modes using the physical matrices for the reported residual and
    # orthogonality error.
    inv_sqrt_m = 1.0 / math.sqrt(m_scale)
    free_physical = []
    physical_eigenvalues = []
    physical_residuals = []
    for i in range(n_modes):
        phi = list(modes_scaled[i])
        for _pass in range(2):
            for j in range(i):
                M_phi_j = _matvec(M_scaled, modes_scaled[j], "mass product")
                coefficient = _dot(phi, M_phi_j, "M-orthogonalisation")
                if coefficient != 0.0:
                    phi = [
                        a - coefficient * b
                        for a, b in zip(phi, modes_scaled[j])
                    ]
        M_phi = _matvec(M_scaled, phi, "mass product")
        modal_mass = _dot(phi, M_phi, "modal mass")
        if not math.isfinite(modal_mass) or not modal_mass > 0.0:
            raise SolveFailed(f"invalid modal mass for mode {i + 1}")
        factor = 1.0 / math.sqrt(modal_mass)
        phi = [value * factor for value in phi]
        K_phi = _matvec(K_scaled, phi, "stiffness product")
        mu = _dot(phi, K_phi, "Rayleigh quotient")
        if not math.isfinite(mu) or mu <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive "
                "eigenvalue; check for a mechanism")
        lam = _physical_eigenvalue(mu, k_scale, m_scale)
        phi_phys = [value * inv_sqrt_m for value in phi]
        K_phi_phys = _matvec(K, phi_phys, "physical stiffness product")
        M_phi_phys = _matvec(M, phi_phys, "physical mass product")
        omega2_M_phi = [lam * value for value in M_phi_phys]
        if any(not math.isfinite(value) for value in omega2_M_phi):
            raise SolveFailed("physical eigenvalue product is not finite")
        residual = _mode_relative_residual(K_phi_phys, omega2_M_phi)
        if not (math.isfinite(residual) and residual <= _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {i + 1} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        # Deterministic sign: the largest-magnitude free component is
        # positive (fixed components are identically zero).
        biggest = 0
        best = abs(phi[0])
        for index in range(1, n_free):
            value = abs(phi[index])
            if value > best:
                best = value
                biggest = index
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
            phi_phys = [-value for value in phi_phys]
        modes_scaled[i] = phi
        free_physical.append(phi_phys)
        physical_eigenvalues.append(lam)
        physical_residuals.append(residual)

    scaled_mass_products = [
        _matvec(M_scaled, phi, "mass product") for phi in modes_scaled]
    max_orthogonality_error = 0.0
    for i in range(n_modes):
        for j in range(n_modes):
            value = _dot(
                modes_scaled[j], scaled_mass_products[i], "M-orthonormality")
            target = 1.0 if i == j else 0.0
            error = abs(value - target)
            if not math.isfinite(error) or error > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} are not M-orthonormal "
                    f"(inner product {value!r})")
            if error > max_orthogonality_error:
                max_orthogonality_error = error

    # Keep modes sorted after any roundoff-level eigenvalue update.
    sorted_indices = sorted(
        range(n_modes),
        key=lambda k: (physical_eigenvalues[k], k))
    free_physical = [free_physical[k] for k in sorted_indices]
    physical_eigenvalues = [physical_eigenvalues[k] for k in sorted_indices]
    physical_residuals = [physical_residuals[k] for k in sorted_indices]

    modes = []
    for mode_number, (lam, phi_phys, residual) in enumerate(
            zip(physical_eigenvalues, free_physical, physical_residuals),
            1):
        omega = math.sqrt(lam)
        frequency = omega / (2.0 * math.pi)
        if not (math.isfinite(omega) and math.isfinite(frequency)):
            raise SolveFailed("mode frequency is not finite")
        full = []
        max_amplitude = 0.0
        for node in range(n_nodes):
            values = []
            for axis in (0, 1, 2):
                dof = 3 * node + axis
                free_index = free_map[dof]
                if free_index >= 0:
                    value = phi_phys[free_index]
                else:
                    value = 0.0
                if not math.isfinite(value):
                    raise SolveFailed("non-finite mode displacement")
                values.append(value)
            row = (values[0], values[1], values[2])
            full.append(row)
            magnitude = math.hypot(values[0], values[1], values[2])
            if not math.isfinite(magnitude):
                raise SolveFailed("mode amplitude is not finite")
            if magnitude > max_amplitude:
                max_amplitude = magnitude
        modes.append(FrameMode2D(
            mode_index=mode_number,
            frequency_hz=frequency,
            omega_rad_s=omega,
            displacements=tuple(full),
            max_amplitude_m=max_amplitude,
            relative_residual=residual,
        ))

    return FrameModalResult2D(
        modes=tuple(modes),
        mass_formulation=mass_formulation,
        n_nodes=n_nodes,
        n_elements=len(records),
        n_free_dofs=n_free,
        total_mass_kg=total_mass,
        max_m_orthogonality_error=max_orthogonality_error,
    )
