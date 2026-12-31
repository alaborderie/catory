"""Linear static 2D Euler-Bernoulli frame analysis, pure Python.

The module solves small and moderate two-dimensional frame and beam-column
models with three degrees of freedom per node ``(ux, uy, rz)`` and six degrees
of freedom per bar-beam element.  Each member carries its exact Euler-
Bernoulli local stiffness matrix (axial ``EA/L`` and bending terms built from
``12EI/L^3``, ``6EI/L^2``, ``4EI/L`` and ``2EI/L``), transformed to global
coordinates with ``T^T K_loc T``.  Constant distributed axial ``q_t`` and
transverse ``q_n`` loads are converted to the exact consistent nodal loads
(``q_t L / 2`` axially and ``q_n L / 2`` plus ``-/+ q_n L^2 / 12`` moments
transversely).

Displacements are solved with a normalized dense Cholesky factorization of
``K_ff / k_scale``, one iterative-refinement pass, and a check of the three
2D rigid-body modes on every connected component.  Internal end forces are
``f_int_loc = K_loc u_loc - f_eq_loc`` so they include the exact fixed-end
forces of distributed loads.  The solver is deliberately limited to 300 free
degrees of freedom and never modifies its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator

from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 300
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_RANK_LIMIT = 1e-10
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


def _fsum(terms, label):
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _hypot(values, label):
    if not values:
        return 0.0
    try:
        value = math.hypot(*values)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} norm overflowed") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} norm is not finite")
    return value


def _finite_result(value, label):
    result = _number(value, label)
    return result


@dataclass(frozen=True)
class FrameMember2D:
    """One 2D Euler-Bernoulli member from ``node_i`` to ``node_j``.

    ``distributed_t_N_m`` is the uniform distributed axial load along the
    local axis ``i -> j`` and ``distributed_n_N_m`` is the uniform distributed
    transverse load normal to the left of ``i -> j``.  Both are in N/m and
    positive along their local axes.
    """

    node_i: int
    node_j: int
    young_Pa: float
    area_m2: float
    inertia_m4: float
    distributed_t_N_m: float = 0.0
    distributed_n_N_m: float = 0.0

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
            self, "distributed_t_N_m",
            _number(self.distributed_t_N_m, "distributed_t_N_m"))
        object.__setattr__(
            self, "distributed_n_N_m",
            _number(self.distributed_n_N_m, "distributed_n_N_m"))

    def to_dict(self):
        return {
            "node_i": self.node_i,
            "node_j": self.node_j,
            "young_Pa": self.young_Pa,
            "area_m2": self.area_m2,
            "inertia_m4": self.inertia_m4,
            "distributed_t_N_m": self.distributed_t_N_m,
            "distributed_n_N_m": self.distributed_n_N_m,
        }


@dataclass(frozen=True)
class FrameElementResult2D:
    """Exact local end forces of one frame element.

    The six forces follow ``f_int_loc = K_loc u_loc - f_eq_loc`` in the local
    axes of ``node_i -> node_j``: at ``i`` and ``j``, axial force ``N``,
    transverse shear ``V`` and bending moment ``M``.
    """

    element: int
    length_m: float
    axial_i_N: float
    shear_i_N: float
    moment_i_N_m: float
    axial_j_N: float
    shear_j_N: float
    moment_j_N_m: float

    def __post_init__(self):
        element = _integer(self.element, "element")
        length = _positive(self.length_m, "length_m")
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "length_m", length)
        for name in ("axial_i_N", "shear_i_N", "moment_i_N_m",
                     "axial_j_N", "shear_j_N", "moment_j_N_m"):
            object.__setattr__(
                self, name, _finite_result(getattr(self, name), name))

    def to_dict(self):
        return {
            "element": self.element,
            "length_m": self.length_m,
            "axial_i_N": self.axial_i_N,
            "shear_i_N": self.shear_i_N,
            "moment_i_N_m": self.moment_i_N_m,
            "axial_j_N": self.axial_j_N,
            "shear_j_N": self.shear_j_N,
            "moment_j_N_m": self.moment_j_N_m,
        }


@dataclass(frozen=True)
class FrameResult2D:
    """Result of a linear static 2D frame analysis."""

    displacements: tuple
    reactions: tuple
    element_forces: tuple
    relative_residual: float
    equilibrium_N: float
    moment_equilibrium_N_m: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def __post_init__(self):
        displacements = tuple(
            tuple(_finite_result(value, "displacement") for value in row)
            for row in self.displacements)
        reactions = tuple(
            tuple(_finite_result(value, "reaction") for value in row)
            for row in self.reactions)
        for row in displacements:
            if len(row) != 3:
                raise ModelError("displacement rows must have 3 components")
        for row in reactions:
            if len(row) != 3:
                raise ModelError("reaction rows must have 3 components")
        element_forces = tuple(self.element_forces)
        for force in element_forces:
            if not isinstance(force, FrameElementResult2D):
                raise ModelError("element_forces must contain FrameElementResult2D")
        residual = _number(self.relative_residual, "relative_residual")
        equilibrium = _number(self.equilibrium_N, "equilibrium_N")
        moment = _number(
            self.moment_equilibrium_N_m, "moment_equilibrium_N_m")
        if residual < 0.0 or equilibrium < 0.0 or moment < 0.0:
            raise ModelError("result residual quantities must be non-negative")
        n_nodes = _integer(self.n_nodes, "n_nodes")
        n_elements = _integer(self.n_elements, "n_elements")
        n_free_dofs = _integer(self.n_free_dofs, "n_free_dofs")
        object.__setattr__(self, "displacements", displacements)
        object.__setattr__(self, "reactions", reactions)
        object.__setattr__(self, "element_forces", element_forces)
        object.__setattr__(self, "relative_residual", residual)
        object.__setattr__(self, "equilibrium_N", equilibrium)
        object.__setattr__(self, "moment_equilibrium_N_m", moment)
        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "n_elements", n_elements)
        object.__setattr__(self, "n_free_dofs", n_free_dofs)

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "displacements": [list(row) for row in self.displacements],
            "reactions": [list(row) for row in self.reactions],
            "element_forces": [
                force.to_dict() for force in self.element_forces],
            "relative_residual": self.relative_residual,
            "equilibrium_N": self.equilibrium_N,
            "moment_equilibrium_N_m": self.moment_equilibrium_N_m,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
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


def _dof_from_entry(entry, n_nodes, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs")
    raw_node, raw_axis = entry
    node = _node_in_range(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis)
    return (node, axis)


def _fixed_dofs_from(raw, n_nodes):
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        fixed = {}
        for key, value in raw.items():
            dof = _dof_from_entry(key, n_nodes, "fixed_dofs")
            prescribed = _number(value, "fixed_dofs")
            if dof in fixed:
                if fixed[dof] != prescribed:
                    raise ModelError(
                        "conflicting prescribed values for the same DOF")
            else:
                fixed[dof] = prescribed
        return fixed
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs"
        ) from None
    fixed = {}
    for entry in entries:
        dof = _dof_from_entry(entry, n_nodes, "fixed_dofs")
        fixed[dof] = 0.0
    return fixed


def _nodal_forces_from(raw, n_nodes):
    n_total = 3 * n_nodes
    terms = [[] for _ in range(n_total)]
    if raw is None:
        return [0.0] * n_total
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Mapping):
        raise ModelError("nodal_forces must be a mapping of (node, axis) to values")
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        force = _number(value, "nodal_forces")
        terms[3 * dof[0] + dof[1]].append(force)
    return [
        _fsum(values, "summed nodal force") if values else 0.0
        for values in terms
    ]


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
        x = _number(point[0], "coordinate")
        y = _number(point[1], "coordinate")
        points.append((x, y))
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of FrameMember2D")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError(
            "members must be a sequence of FrameMember2D") from None
    if not raw_members:
        raise ModelError("the frame requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, FrameMember2D):
            raise ModelError(
                f"member {index} must be a FrameMember2D "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.node_i, n_nodes, "node_i")
        node_j = _node_in_range(member.node_j, n_nodes, "node_j")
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
    if not math.isfinite(out) or out == 0.0:
        raise SolveFailed(
            "element stiffness coefficient underflowed or overflowed f64")
    return out


def _local_stiffness(member, length):
    axial = _scaled_stiffness_term(1.0, member.young_Pa, member.area_m2, length, 1)
    k12 = _scaled_stiffness_term(12.0, member.young_Pa, member.inertia_m4, length, 3)
    k6 = _scaled_stiffness_term(6.0, member.young_Pa, member.inertia_m4, length, 2)
    k4 = _scaled_stiffness_term(4.0, member.young_Pa, member.inertia_m4, length, 1)
    k2 = _scaled_stiffness_term(2.0, member.young_Pa, member.inertia_m4, length, 1)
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


def _scaled_load_term(q, length, power, divisor):
    if q == 0.0:
        return 0.0
    qm, qe = math.frexp(q)
    lm, le = math.frexp(length)
    dm, de = math.frexp(divisor)
    mantissa = (qm * (lm ** power)) / dm
    exponent = qe + power * le - de
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("distributed load resultant overflowed f64") from None
    if not math.isfinite(out) or out == 0.0:
        raise SolveFailed(
            "distributed load equivalent term underflowed or overflowed f64")
    return out


def _equivalent_local_load(member, length):
    qt = member.distributed_t_N_m
    qn = member.distributed_n_N_m
    ft = _scaled_load_term(qt, length, 1, 2.0)
    fn = _scaled_load_term(qn, length, 1, 2.0)
    mn = _scaled_load_term(qn, length, 2, 12.0)
    return [ft, fn, mn, ft, fn, -mn]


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
        value = _fsum(
            (a * b for a, b in zip(row, vector)), label)
        out.append(value)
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
            value = _fsum(
                (Ai[k] * B[k][j] for k in range(inner)), label)
            row.append(value)
        result.append(row)
    return result


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = _fsum(
                (0.5 * matrix[i][j], 0.5 * matrix[j][i]), label)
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
        count = len(component)
        coordinate_scale = max(
            (max(abs(points[node][0]), abs(points[node][1]))
             for node in component), default=1.0)
        coordinate_scale = max(coordinate_scale, 1.0)
        cx = coordinate_scale * (
            _fsum((points[node][0] / coordinate_scale
                   for node in component), "component centroid") / count)
        cy = coordinate_scale * (
            _fsum((points[node][1] / coordinate_scale
                   for node in component), "component centroid") / count)
        if not math.isfinite(cx) or not math.isfinite(cy):
            raise SolveFailed("component centroid is not finite")
        scale = 0.0
        for node in component:
            dx = abs(points[node][0] - cx)
            dy = abs(points[node][1] - cy)
            if not math.isfinite(dx) or not math.isfinite(dy):
                raise SolveFailed("component coordinate normalization failed")
            if dx > scale:
                scale = dx
            if dy > scale:
                scale = dy
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("connected component has degenerate coordinates")
        rows = []
        for node in component:
            dx = (points[node][0] - cx) / scale
            dy = (points[node][1] - cy) / scale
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
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
            if i == j:
                if (not math.isfinite(value) or not value > 0.0
                        or value <= _PIVOT_LIMIT):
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


def _solve_lower(lower, vector):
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


def _solve_cholesky(lower, vector):
    return _solve_upper_transpose(lower, _solve_lower(lower, vector))


def _scaled_relative_residual(ku, rhs):
    max_ku = max((abs(value) for value in ku), default=0.0)
    max_rhs = max((abs(value) for value in rhs), default=0.0)
    if not math.isfinite(max_ku) or not math.isfinite(max_rhs):
        return math.inf
    scale = max(max_ku, max_rhs)
    if scale == 0.0:
        return 0.0
    ku_scaled = [value / scale for value in ku]
    rhs_scaled = [value / scale for value in rhs]
    try:
        numerator = math.hypot(
            *(a - b for a, b in zip(ku_scaled, rhs_scaled)))
        denominator = math.hypot(*ku_scaled) + math.hypot(*rhs_scaled)
    except (OverflowError, ValueError):
        return math.inf
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator == 0.0):
        return math.inf
    return numerator / denominator


def solve_frame_2d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        nodal_forces=None,
) -> FrameResult2D:
    """Solve a linear static 2D Euler-Bernoulli frame.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameMember2D`.  ``fixed_dofs`` accepts
    either a mapping ``{(node, axis): value}`` for supports and non-zero
    prescribed displacements, or an iterable of ``(node, axis)`` pairs for
    homogeneous supports.  Axes are ``"x"``, ``"y"``, ``"rz"`` (or ``0, 1,
    2``).  ``nodal_forces`` maps ``(node, axis)`` to a global force in N or a
    moment in N.m.  At most :data:`DENSE_DOF_LIMIT` free DOFs are accepted.
    """
    points = _validate_nodes(nodes)
    n_nodes = len(points)
    clean_members = _validate_members(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)
    nodal_forces_full = _nodal_forces_from(nodal_forces, n_nodes)

    adjacency = [set() for _ in range(n_nodes)]
    element_records = []
    for index, member, node_i, node_j in clean_members:
        length, c, s = _element_geometry(
            points, node_i, node_j, index)
        if node_i == node_j:
            raise ModelError(
                f"element {index} has zero length (coincident nodes)")
        adjacency[node_i].add(node_j)
        adjacency[node_j].add(node_i)
        T = _transformation(c, s)
        Tt = _transpose(T)
        K_local = _local_stiffness(member, length)
        f_eq_local = _equivalent_local_load(member, length)
        K_global = _matmul(
            Tt, _matmul(K_local, T, "element stiffness transformation"),
            "element stiffness transformation")
        f_eq_global = _matvec(
            Tt, f_eq_local, "element equivalent load transformation")
        element_records.append({
            "index": index,
            "member": member,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "c": c,
            "s": s,
            "T": T,
            "Tt": Tt,
            "K_local": K_local,
            "f_eq_local": f_eq_local,
            "K_global": K_global,
            "f_eq_global": f_eq_global,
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
        raise ModelError("static frame analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python frame solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    _check_rigid_body_constraints(points, components, fixed)

    # External load vector: nodal forces plus consistent distributed loads.
    external_terms = [[nodal_forces_full[dof]]
                      for dof in range(3 * n_nodes)]
    for record in element_records:
        dofs = record["dofs"]
        for local, global_dof in enumerate(dofs):
            external_terms[global_dof].append(
                record["f_eq_global"][local])
    external = [
        _fsum(values, "assembled external load") if values else 0.0
        for values in external_terms
    ]

    # Free stiffness matrix and right-hand side with prescribed moves.
    stiffness_terms = [{} for _ in range(n_free)]
    rhs_terms = [[] for _ in range(n_free)]

    def add_stiffness(row, column, value):
        bucket = stiffness_terms[row].get(column)
        if bucket is None:
            stiffness_terms[row][column] = [value]
        else:
            bucket.append(value)

    for record in element_records:
        dofs = record["dofs"]
        local_free = [free_map[dof] for dof in dofs]
        K_global = record["K_global"]
        for i in range(6):
            gi = local_free[i]
            if gi < 0:
                continue
            row_values = K_global[i]
            for j in range(6):
                gj = local_free[j]
                value = row_values[j]
                if gj >= 0:
                    add_stiffness(gi, gj, value)
                else:
                    dof = dofs[j]
                    prescribed = fixed[(dof // 3, dof % 3)]
                    if prescribed != 0.0:
                        rhs_terms[gi].append(-value * prescribed)

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    for row in range(n_free):
        for column, terms in stiffness_terms[row].items():
            stiffness[row][column] = _fsum(
                terms, "assembled free stiffness")
    stiffness = _symmetrise(stiffness, "stiffness symmetrisation")

    rhs = []
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            index = free_map[3 * node + axis]
            if index < 0:
                continue
            terms = [external[3 * node + axis]]
            terms.extend(rhs_terms[index])
            rhs.append((index, _fsum(terms, "free right-hand side")))
    rhs_ordered = [0.0] * n_free
    for index, value in rhs:
        rhs_ordered[index] = value
    rhs = rhs_ordered

    if (not all(math.isfinite(value)
                for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise SolveFailed(
            "assembled stiffness matrix or load vector has a non-finite entry")

    k_scale = max((abs(stiffness[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    stiffness_scaled = [
        [value / k_scale for value in row] for row in stiffness]
    if not all(math.isfinite(value)
               for row in stiffness_scaled for value in row):
        raise SolveFailed("normalized stiffness matrix is not finite")
    lower_scaled = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
    rhs_scaled = [value / k_scale for value in rhs]
    if not all(math.isfinite(value) for value in rhs_scaled):
        raise SolveFailed("scaled right-hand side is not finite")

    u_free = _solve_cholesky(lower_scaled, rhs_scaled)
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    # One iterative-refinement pass against the unscaled system.
    k_u = _matvec(stiffness, u_free, "free stiffness product")
    residual_vector = [
        _fsum((rhs_i, -ku_i), "iterative refinement residual")
        for rhs_i, ku_i in zip(rhs, k_u)
    ]
    correction_scaled = [
        value / k_scale for value in residual_vector]
    if not all(math.isfinite(value) for value in correction_scaled):
        raise SolveFailed("scaled refinement residual is not finite")
    correction = _solve_cholesky(lower_scaled, correction_scaled)
    u_free = [
        _fsum((u, d), "iterative refinement update")
        for u, d in zip(u_free, correction)
    ]
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite refined displacement solution")

    k_u = _matvec(stiffness, u_free, "free stiffness product")
    relative_residual = _scaled_relative_residual(k_u, rhs)
    if (not math.isfinite(relative_residual)
            or relative_residual > _RESIDUAL_LIMIT):
        raise SolveFailed(
            f"relative residual {relative_residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")

    full_u = [0.0] * (3 * n_nodes)
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            dof = 3 * node + axis
            index = free_map[dof]
            if index >= 0:
                full_u[dof] = u_free[index]
            else:
                full_u[dof] = fixed[(node, axis)]
    if not all(math.isfinite(value) for value in full_u):
        raise SolveFailed("non-finite nodal displacement")

    internal_terms = [[] for _ in range(3 * n_nodes)]
    element_results = []
    for record in element_records:
        dofs = record["dofs"]
        T = record["T"]
        Tt = record["Tt"]
        u_global = [full_u[dof] for dof in dofs]
        u_local = _matvec(T, u_global, "local element displacement")
        k_local_u = _matvec(
            record["K_local"], u_local, "local element stiffness product")
        f_int_local = [
            _fsum((k_local_u[k], -record["f_eq_local"][k]),
                  "element internal end force")
            for k in range(6)
        ]
        if not all(math.isfinite(value) for value in f_int_local):
            raise SolveFailed("non-finite element internal force")
        element_results.append(FrameElementResult2D(
            element=record["index"],
            length_m=record["length"],
            axial_i_N=f_int_local[0],
            shear_i_N=f_int_local[1],
            moment_i_N_m=f_int_local[2],
            axial_j_N=f_int_local[3],
            shear_j_N=f_int_local[4],
            moment_j_N_m=f_int_local[5],
        ))
        f_int_global = _matvec(
            Tt, f_int_local, "global element internal force")
        for local, global_dof in enumerate(dofs):
            internal_terms[global_dof].append(f_int_global[local])

    internal = [
        _fsum(values, "assembled internal nodal force") if values else 0.0
        for values in internal_terms
    ]

    reactions = []
    for node in range(n_nodes):
        row = []
        for axis in (0, 1, 2):
            dof = 3 * node + axis
            if (node, axis) in fixed:
                value = _fsum(
                    (internal[dof], -nodal_forces_full[dof]),
                    "support reaction")
            else:
                value = 0.0
            row.append(value)
        reactions.append(tuple(row))
    reactions = tuple(reactions)

    displacements = tuple(
        (full_u[3 * node], full_u[3 * node + 1], full_u[3 * node + 2])
        for node in range(n_nodes)
    )

    # Global equilibrium: nodal loads + integrated distributed loads +
    # support reactions = 0 in Fx, Fy and Mz about the origin.
    equilibrium_terms = {"fx": [], "fy": [], "mz": []}
    x0, y0 = points[0]
    force_scale_terms = []
    moment_scale_terms = []
    for node, (x, y) in enumerate(points):
        arm_x = x - x0
        arm_y = y - y0
        if not math.isfinite(arm_x) or not math.isfinite(arm_y):
            raise SolveFailed("recentered moment arm overflowed f64")
        fx = nodal_forces_full[3 * node]
        fy = nodal_forces_full[3 * node + 1]
        mz = nodal_forces_full[3 * node + 2]
        rx, ry, rz = reactions[node]
        equilibrium_terms["fx"].extend((fx, rx))
        equilibrium_terms["fy"].extend((fy, ry))
        nodal_moment = _fsum(
            (arm_x * fy, -arm_y * fx, mz), "nodal load moment about reference")
        reaction_moment = _fsum(
            (arm_x * ry, -arm_y * rx, rz), "reaction moment about reference")
        equilibrium_terms["mz"].extend((nodal_moment, reaction_moment))
        force_scale_terms.extend((abs(fx), abs(fy), abs(rx), abs(ry)))
        moment_scale_terms.extend(
            (abs(arm_x * fy), abs(arm_y * fx), abs(mz),
             abs(arm_x * ry), abs(arm_y * rx), abs(rz)))
    for record in element_records:
        member = record["member"]
        x_i, y_i = points[record["node_i"]]
        x_j, y_j = points[record["node_j"]]
        dx_el = x_j - x_i
        dy_el = y_j - y_i
        midpoint_x = _fsum((x_i - x0, 0.5 * dx_el), "element midpoint")
        midpoint_y = _fsum((y_i - y0, 0.5 * dy_el), "element midpoint")
        length = record["length"]
        c = record["c"]
        s = record["s"]
        qt = member.distributed_t_N_m
        qn = member.distributed_n_N_m
        fx_dist = _fsum(
            (length * c * qt, -length * s * qn),
            "distributed load resultant Fx")
        fy_dist = _fsum(
            (length * s * qt, length * c * qn),
            "distributed load resultant Fy")
        mz_dist = _fsum(
            (midpoint_x * fy_dist, -midpoint_y * fx_dist),
            "distributed load moment about reference")
        equilibrium_terms["fx"].append(fx_dist)
        equilibrium_terms["fy"].append(fy_dist)
        equilibrium_terms["mz"].append(mz_dist)
        force_scale_terms.extend((abs(fx_dist), abs(fy_dist)))
        moment_scale_terms.extend(
            (abs(midpoint_x * fy_dist), abs(midpoint_y * fx_dist)))

    sum_fx = _fsum(equilibrium_terms["fx"], "global Fx equilibrium")
    sum_fy = _fsum(equilibrium_terms["fy"], "global Fy equilibrium")
    sum_mz = _fsum(equilibrium_terms["mz"], "global Mz equilibrium")
    force_scale = _fsum(force_scale_terms, "global force scale")
    moment_scale = _fsum(moment_scale_terms, "global moment scale")
    force_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
    moment_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)
    equilibrium_N = _hypot((sum_fx, sum_fy), "global force equilibrium")
    moment_equilibrium = abs(sum_mz)
    if (abs(sum_fx) > force_tolerance
            or abs(sum_fy) > force_tolerance
            or moment_equilibrium > moment_tolerance):
        raise SolveFailed("global equilibrium check failed")

    return FrameResult2D(
        displacements=displacements,
        reactions=reactions,
        element_forces=tuple(element_results),
        relative_residual=relative_residual,
        equilibrium_N=equilibrium_N,
        moment_equilibrium_N_m=moment_equilibrium,
        n_nodes=n_nodes,
        n_elements=len(element_records),
        n_free_dofs=n_free,
    )
