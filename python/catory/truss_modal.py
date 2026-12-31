"""Free-vibration modal analysis of 2D and 3D pin-jointed trusses, pure Python.

The module solves small and moderate two-dimensional trusses with two
degrees of freedom per node ``(ux, uy)`` and three-dimensional trusses with
three degrees of freedom per node ``(ux, uy, uz)``.  Every member is a
straight pin-jointed bar with axial stiffness ``EA / L`` and mass per unit
length ``rho A``.  Element stiffness matrices are the exact rank-one axial
terms ``k_e * (e outer_plus e)`` with direct differences between node
coordinates, so translating a model by ``2**52`` leaves every member length
and direction unchanged.

Mass formulations
-----------------
With ``m_el = rho A L`` evaluated through ``frexp``/``ldexp`` so neither
``rho A`` nor ``L`` is formed separately:

``consistent`` uses the exact two-node linear consistent mass matrix, with
the mass present in every coordinate direction::

    (m_el / 6) * [[2 I_d, I_d], [I_d, 2 I_d]]

where ``I_d`` is the ``d`` by ``d`` identity and ``d`` is 2 or 3.

``lumped`` uses a strictly positive diagonal mass matrix::

    (m_el / 2) * I_{2d}

Kinematic determinacy
---------------------
Mechanisms are refused independently of ``E``, ``A`` and the user tolerance
by a rank test of the free compatibility matrix ``B_free`` mapping free
nodal displacements to member axial elongations.  Any rigid-body mode or
infinitesimal mechanism makes ``B_free`` rank deficient and raises
:class:`ModelError`.

Numerical method
----------------
The generalised eigenproblem ``K_ff phi = omega^2 M_ff phi`` is reduced
through the Cholesky factor of ``M_ff / m_scale`` and diagonalised with
cyclic Jacobi using the relative convergence threshold ``min(tol, 1e-12)``.
Angular frequencies are computed directly from the frexp mantissa/exponent
pair with ``divmod(exponent, 2)`` so no underflow occurs before the square
root.  Every retained mode is mass-normalised (``phi^T M phi = 1``),
refined, re-orthogonalised against the M inner product, verified below
``1e-10`` for both relative residual and M-orthonormality, and given a
deterministic sign.  The dense solver is deliberately limited to 240 free
DOFs and never modifies its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 240
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_RANK_LIMIT = 1e-10
_JSON_COUNTER_LIMIT = 10**9
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_MIN_NORMAL = sys.float_info.min
_AXES = {2: ("x", "y"), 3: ("x", "y", "z")}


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


def _json_counter(value, name, *, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > _JSON_COUNTER_LIMIT):
        raise ModelError(f"{name} must be an integer in range")
    return value


def _fsum(terms, label):
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


@dataclass(frozen=True)
class TrussModalMember:
    """One straight pin-jointed bar used in modal analysis.

    ``n0`` and ``n1`` are consecutive node indices; ``young_Pa``,
    ``area_m2`` and ``density_kg_m3`` are strictly positive finite values.
    """

    n0: int
    n1: int
    young_Pa: float
    area_m2: float
    density_kg_m3: float

    def __post_init__(self):
        object.__setattr__(self, "n0", _integer(self.n0, "n0"))
        object.__setattr__(self, "n1", _integer(self.n1, "n1"))
        object.__setattr__(
            self, "young_Pa", _positive(self.young_Pa, "young_Pa"))
        object.__setattr__(
            self, "area_m2", _positive(self.area_m2, "area_m2"))
        object.__setattr__(
            self, "density_kg_m3",
            _positive(self.density_kg_m3, "density_kg_m3"))

    # Compatibility aliases with the naming used by truss.py.
    @property
    def node_i(self):
        return self.n0

    @property
    def node_j(self):
        return self.n1

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        for name in (
                "n0", "n1", "young_Pa", "area_m2", "density_kg_m3"):
            _finite_json_number(getattr(self, name), name)
        return {
            "n0": self.n0,
            "n1": self.n1,
            "young_Pa": self.young_Pa,
            "area_m2": self.area_m2,
            "density_kg_m3": self.density_kg_m3,
        }


@dataclass(frozen=True)
class TrussMode:
    """One mass-normalised free-vibration mode of a truss.

    ``displacements`` is a tuple of per-node tuples with two components in
    2D and three in 3D.  The vector is normalised so that ``phi^T M phi = 1``
    and its sign is fixed by making the largest-magnitude free component
    positive.
    """

    mode_index: int
    frequency_Hz: float
    angular_frequency_rad_s: float
    period_s: float
    generalized_mass_kg: float
    generalized_stiffness_N_m: float
    relative_residual: float
    displacements: tuple

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _json_counter(self.mode_index, "mode_index", minimum=1)
        frequency = _finite_json_number(self.frequency_Hz, "frequency_Hz")
        omega = _finite_json_number(
            self.angular_frequency_rad_s, "angular_frequency_rad_s")
        period = _finite_json_number(self.period_s, "period_s")
        mass = _finite_json_number(
            self.generalized_mass_kg, "generalized_mass_kg")
        stiffness = _finite_json_number(
            self.generalized_stiffness_N_m, "generalized_stiffness_N_m")
        residual = _finite_json_number(
            self.relative_residual, "relative_residual")
        if frequency <= 0.0 or omega <= 0.0 or period <= 0.0:
            raise ModelError("mode frequency and period must be positive")
        if mass <= 0.0:
            raise ModelError("mode generalized mass must be positive")
        if stiffness < 0.0:
            raise ModelError(
                "mode generalized stiffness must be non-negative")
        if residual < 0.0:
            raise ModelError("relative_residual must be non-negative")
        try:
            rows = tuple(self.displacements)
        except TypeError:
            raise ModelError("invalid mode displacement storage") from None
        if not rows:
            raise ModelError("mode displacements must not be empty")
        width = None
        clean = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) not in (2, 3):
                raise ModelError(
                    "mode displacement rows must have 2 or 3 components")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ModelError(
                    "mode displacement rows must all have the same length")
            clean.append(tuple(
                _finite_json_number(value, "displacement") for value in row))
        return {
            "mode_index": self.mode_index,
            "frequency_Hz": self.frequency_Hz,
            "angular_frequency_rad_s": self.angular_frequency_rad_s,
            "period_s": self.period_s,
            "generalized_mass_kg": self.generalized_mass_kg,
            "generalized_stiffness_N_m": self.generalized_stiffness_N_m,
            "relative_residual": self.relative_residual,
            "displacements": [list(row) for row in clean],
        }


@dataclass(frozen=True)
class TrussModalResult:
    """Result of a 2D or 3D pin-jointed truss modal analysis."""

    dimension: int
    modes: tuple
    total_mass_kg: float
    mass_formulation: str
    n_nodes: int
    n_members: int
    n_free_dofs: int
    n_requested_modes: int
    max_relative_residual: float
    max_orthogonality_error: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        dimension = self.dimension
        if (isinstance(dimension, bool) or not isinstance(dimension, int)
                or dimension not in (2, 3)):
            raise ModelError("dimension must be 2 or 3")
        if not isinstance(self.mass_formulation, str) or (
                self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        _json_counter(self.n_nodes, "n_nodes")
        _json_counter(self.n_members, "n_members")
        _json_counter(self.n_free_dofs, "n_free_dofs")
        _json_counter(
            self.n_requested_modes, "n_requested_modes", minimum=1)
        total_mass = _finite_json_number(self.total_mass_kg, "total_mass_kg")
        if total_mass <= 0.0:
            raise ModelError("total_mass_kg must be greater than zero")
        max_residual = _finite_json_number(
            self.max_relative_residual, "max_relative_residual")
        orthogonality = _finite_json_number(
            self.max_orthogonality_error, "max_orthogonality_error")
        if max_residual < 0.0 or orthogonality < 0.0:
            raise ModelError(
                "residual and orthogonality errors must be non-negative")
        try:
            modes = tuple(self.modes)
        except TypeError:
            raise ModelError("invalid modes storage") from None
        if not modes:
            raise ModelError("modes must not be empty")
        payload_modes = []
        for mode in modes:
            if not isinstance(mode, TrussMode):
                raise ModelError("modes must contain TrussMode values")
            payload = mode.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise ModelError(
                    "mode displacement count does not match n_nodes")
            for row in payload["displacements"]:
                if len(row) != dimension:
                    raise ModelError(
                        f"mode displacement rows must have {dimension} "
                        "components")
            payload_modes.append(payload)
        return {
            "dimension": dimension,
            "modes": payload_modes,
            "total_mass_kg": self.total_mass_kg,
            "mass_formulation": self.mass_formulation,
            "n_nodes": self.n_nodes,
            "n_members": self.n_members,
            "n_free_dofs": self.n_free_dofs,
            "n_requested_modes": self.n_requested_modes,
            "max_relative_residual": self.max_relative_residual,
            "max_orthogonality_error": self.max_orthogonality_error,
        }


def _axes(dim):
    return _AXES[dim]


def _axis_index(raw_axis, dim):
    axes = _axes(dim)
    names = ", ".join(repr(name) for name in axes)
    expected = f"{names} or 0..{dim - 1}"
    if isinstance(raw_axis, str):
        if raw_axis not in axes:
            raise ModelError(f"axis must be {expected}")
        return axes.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be {expected} ({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be {expected} ({type(raw_axis).__name__})") from None
    if not 0 <= axis < dim:
        raise ModelError(f"axis must be {expected}")
    return axis


def _node_in_range(value, n_nodes, name):
    node = _integer(value, name)
    if node >= n_nodes:
        raise ModelError(f"{name} index is out of range 0..{n_nodes - 1}")
    return node


def _fixed_dofs_from(raw, n_nodes, dim):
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
        axis = _axis_index(raw_axis, dim)
        fixed.add((node, axis))
    return fixed


def _validate_nodes(nodes, dim):
    if dim == 2:
        message = "nodes must be a sequence of (x, y) pairs"
    else:
        message = "nodes must be a sequence of (x, y, z) triples"
    if isinstance(nodes, (str, bytes, bytearray)):
        raise ModelError(message)
    try:
        raw_nodes = list(nodes)
    except TypeError:
        raise ModelError(message) from None
    if not raw_nodes:
        raise ModelError("the truss has no node")
    points = []
    for index, point in enumerate(raw_nodes):
        if (isinstance(point, (str, bytes, bytearray))
                or not isinstance(point, (tuple, list)) or len(point) != dim):
            raise ModelError(
                "nodes must be (x, y) pairs" if dim == 2
                else "nodes must be (x, y, z) triples")
        points.append(tuple(
            _number(point[axis], "coordinate") for axis in range(dim)))
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of TrussModalMember")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError(
            "members must be a sequence of TrussModalMember") from None
    if not raw_members:
        raise ModelError("the truss requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, TrussModalMember):
            raise ModelError(
                f"member {index} must be a TrussModalMember "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.n0, n_nodes, "n0")
        node_j = _node_in_range(member.n1, n_nodes, "n1")
        if node_i == node_j:
            raise ModelError(
                f"member {index} has zero length (coincident nodes)")
        _positive(member.young_Pa, "young_Pa")
        _positive(member.area_m2, "area_m2")
        _positive(member.density_kg_m3, "density_kg_m3")
        clean.append((index, member, node_i, node_j))
    return clean


def _element_geometry(points, node_i, node_j, index, dim):
    point_i = points[node_i]
    point_j = points[node_j]
    differences = [point_j[axis] - point_i[axis] for axis in range(dim)]
    if not all(math.isfinite(value) for value in differences):
        raise ModelError(
            f"member {index} length overflows floating point")
    try:
        length = math.hypot(*differences)
    except (OverflowError, ValueError):
        raise ModelError(
            f"member {index} length overflows floating point") from None
    if not math.isfinite(length):
        raise ModelError(
            f"member {index} length overflows floating point")
    if not length > 0.0:
        raise ModelError(
            f"member {index} has zero length (coincident nodes)")
    if length < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"member {index} length is subnormal and cannot define an "
            "accurate unit direction")
    direction = tuple(value / length for value in differences)
    if not all(math.isfinite(value) for value in direction):
        raise ModelError(f"member {index} direction is not finite")
    return length, direction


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


def _scaled_stiffness(young, area, length, index):
    """``E A / L`` through frexp/ldexp, refusing subnormal or overflow."""
    ym, ye = math.frexp(young)
    am, ae = math.frexp(area)
    lm, le = math.frexp(length)
    mantissa = (ym * am) / lm
    exponent = ye + ae - le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"member {index} axial stiffness overflowed f64") from None
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"member {index} axial stiffness underflowed or overflowed f64")
    return out


def _element_mass(density, area, length, index):
    """``m_el = rho A L`` through frexp/ldexp, refusing subnormal/overflow."""
    dm, de = math.frexp(density)
    am, ae = math.frexp(area)
    lm, le = math.frexp(length)
    mantissa = dm * am * lm
    exponent = de + ae + le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"member {index} mass coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"member {index} mass coefficient underflowed or overflowed f64")
    return out


def _element_matrices(direction, dim, stiffness, mass_el, formulation):
    """Exact global 2d x 2d axial stiffness and mass of one truss member."""
    n = 2 * dim
    K = [[0.0] * n for _ in range(n)]
    M = [[0.0] * n for _ in range(n)]
    for p in range(n):
        ep = direction[p % dim]
        for q in range(n):
            eq = direction[q % dim]
            sign = 1.0 if (p < dim) == (q < dim) else -1.0
            K[p][q] = sign * stiffness * ep * eq
    if formulation == "consistent":
        c = mass_el / 6.0
        for p in range(n):
            axis_p = p % dim
            for q in range(n):
                if q % dim != axis_p:
                    continue
                same_node = (p < dim) == (q < dim)
                M[p][q] = c * (2.0 if same_node else 1.0)
    else:
        c = mass_el / 2.0
        for p in range(n):
            M[p][p] = c
    return K, M


def _matvec(matrix, vector, label):
    out = []
    for row in matrix:
        out.append(_fsum((a * b for a, b in zip(row, vector)), label))
    return out


def _dot(a, b, label):
    return _fsum((x * y for x, y in zip(a, b)), label)


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = _fsum((0.5 * matrix[i][j], 0.5 * matrix[j][i]), label)
            result[i][j] = value
            result[j][i] = value
    return result


def _check_kinematic_compatibility(records, free_map, n_free, dim):
    """Rank test of B_free independent of E, A and the user tolerance."""
    if len(records) < n_free:
        raise ModelError(
            "truss is kinematically indeterminate (mechanism): "
            f"{len(records)} members for {n_free} free DOFs")
    compat = []
    for record in records:
        row = [0.0] * n_free
        node_i = record["node_i"]
        node_j = record["node_j"]
        direction = record["direction"]
        for axis in range(dim):
            gi = free_map[dim * node_i + axis]
            gj = free_map[dim * node_j + axis]
            if gi >= 0:
                row[gi] -= direction[axis]
            if gj >= 0:
                row[gj] += direction[axis]
        compat.append(row)
    n_rows = len(compat)
    rank = 0
    for col in range(n_free):
        pivot_row = max(range(rank, n_rows), key=lambda r: abs(compat[r][col]))
        pivot = compat[pivot_row][col]
        if abs(pivot) <= _RANK_LIMIT:
            raise ModelError(
                "truss has an unconstrained mechanism or rigid-body mode, "
                "check fixed_dofs and member geometry")
        compat[rank], compat[pivot_row] = compat[pivot_row], compat[rank]
        inv_p = 1.0 / pivot
        prow = compat[rank]
        for r in range(rank + 1, n_rows):
            factor = compat[r][col] * inv_p
            if factor != 0.0:
                rrow = compat[r]
                for c in range(col, n_free):
                    rrow[c] -= factor * prow[c]
        rank += 1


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
            raise SolveFailed(
                "back substitution produced a non-finite value")
    return result


def _jacobi_eigen(A, tol, max_sweeps):
    n = len(A)
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    diagonal_scale = max(abs(A[i][i]) for i in range(n))
    if not math.isfinite(diagonal_scale) or diagonal_scale <= 0.0:
        raise SolveFailed("transformed stiffness matrix has invalid scale")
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
        converged = True
        for i in range(n - 1):
            Ai = A[i]
            diagonal_i = abs(Ai[i])
            for j in range(i + 1, n):
                value = abs(Ai[j])
                if value == 0.0:
                    continue
                diagonal_j = abs(A[j][j])
                scale = math.sqrt(diagonal_i) * math.sqrt(diagonal_j)
                if scale == 0.0 or value > tol * scale:
                    converged = False
                    break
            if not converged:
                break
        if converged:
            return [A[i][i] for i in range(n)], V
    raise SolveFailed(
        "cyclic Jacobi eigensolver did not converge within "
        f"{max_sweeps} sweeps")


def _mode_relative_residual(kphi, omega2_mphi):
    """``||K phi - omega^2 M phi|| / (||K phi|| + ||omega^2 M phi||)``.

    Both vectors are scaled by their common largest magnitude before the
    ``math.hypot`` norm so arbitrary finite scales stay accurate.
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


_scaled_relative_residual = _mode_relative_residual


def _physical_omega(mu, k_scale, m_scale):
    """Compute ``sqrt(mu * k_scale / m_scale)`` without underflow loss."""
    mm, me = math.frexp(mu)
    km, ke = math.frexp(k_scale)
    dm, de = math.frexp(m_scale)
    mantissa = (mm * km) / dm
    exponent = me + ke - de
    half_exponent, parity = divmod(exponent, 2)
    try:
        factor = math.sqrt(mantissa * (2.0 if parity else 1.0))
        omega = math.ldexp(factor, half_exponent)
    except OverflowError:
        raise SolveFailed("mode angular frequency overflowed f64") from None
    if not math.isfinite(omega) or omega <= 0.0:
        raise SolveFailed(
            "mode angular frequency underflowed or is not positive")
    return omega


def _solve_truss_modal(
        nodes,
        members,
        fixed_dofs,
        *,
        n_modes,
        mass_formulation,
        tol,
        max_sweeps,
        dim):
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
    if isinstance(n_modes, bool):
        raise ModelError(
            f"n_modes must be a positive integer ({type(n_modes).__name__})")
    try:
        n_modes_value = operator.index(n_modes)
    except TypeError:
        raise ModelError(
            f"n_modes must be a positive integer ({type(n_modes).__name__})"
        ) from None
    if n_modes_value < 1:
        raise ModelError("n_modes must be at least 1")
    if n_modes_value > _JSON_COUNTER_LIMIT:
        raise ModelError("n_modes is too large")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")
    max_sweeps_value = _integer(max_sweeps, "max_sweeps")
    if max_sweeps_value < 1:
        raise ModelError("max_sweeps must be at least 1")
    if max_sweeps_value > 100000:
        raise ModelError("max_sweeps is too large")

    points = _validate_nodes(nodes, dim)
    n_nodes = len(points)
    clean_members = _validate_members(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, dim)

    adjacency = [set() for _ in range(n_nodes)]
    records = []
    for index, member, node_i, node_j in clean_members:
        length, direction = _element_geometry(
            points, node_i, node_j, index, dim)
        adjacency[node_i].add(node_j)
        adjacency[node_j].add(node_i)
        dofs = [dim * node_i + axis for axis in range(dim)]
        dofs.extend(dim * node_j + axis for axis in range(dim))
        records.append({
            "index": index,
            "member": member,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "direction": direction,
            "dofs": dofs,
        })

    _connected_components(n_nodes, adjacency)

    free_map = [-1] * (dim * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dim):
            if (node, axis) in fixed:
                continue
            free_map[dim * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("modal analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python modal solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes_value > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    # Reject mechanisms independently of E, A and tol before touching the
    # stiffness and mass coefficients (so subnormal coefficients cannot mask
    # a kinematic mechanism refusal).
    _check_kinematic_compatibility(records, free_map, n_free, dim)

    # Element stiffnesses and masses, then the exact total mass.
    mass_terms = []
    for record in records:
        index = record["index"]
        member = record["member"]
        length = record["length"]
        stiffness = _scaled_stiffness(
            member.young_Pa, member.area_m2, length, index)
        mass_el = _element_mass(
            member.density_kg_m3, member.area_m2, length, index)
        record["stiffness"] = stiffness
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
        direction = record["direction"]
        K_e, M_e = _element_matrices(
            direction, dim, record["stiffness"], record["mass_el"],
            mass_formulation)
        local_free = [free_map[dof] for dof in record["dofs"]]
        for i in range(2 * dim):
            gi = local_free[i]
            if gi < 0:
                continue
            K_row = K_e[i]
            M_row = M_e[i]
            for j in range(2 * dim):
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

    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "assembled stiffness matrix K_ff is subnormal and cannot be "
            "resolved accurately")
    for i in range(n_free):
        if K[i][i] != 0.0 and abs(K[i][i]) < _SUBNORMAL_FLOOR:
            raise SolveFailed(
                "assembled stiffness matrix diagonal underflowed to "
                "subnormal precision")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not all(math.isfinite(value)
               for row in K_scaled for value in row):
        raise SolveFailed("normalised stiffness matrix is not finite")
    for i in range(n_free):
        if K[i][i] != 0.0 and abs(K_scaled[i][i]) < _MIN_NORMAL:
            raise SolveFailed(
                "normalised stiffness matrix diagonal underflowed to "
                "subnormal precision")

    m_scale = max((abs(M[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    if m_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "assembled mass matrix M_ff is subnormal and cannot be "
            "resolved accurately")
    for i in range(n_free):
        if M[i][i] != 0.0 and abs(M[i][i]) < _SUBNORMAL_FLOOR:
            raise SolveFailed(
                "assembled mass matrix diagonal underflowed to "
                "subnormal precision")
    M_scaled = [[value / m_scale for value in row] for row in M]
    if not all(math.isfinite(value)
               for row in M_scaled for value in row):
        raise SolveFailed("normalised mass matrix is not finite")
    for i in range(n_free):
        if M[i][i] != 0.0 and abs(M_scaled[i][i]) < _MIN_NORMAL:
            raise SolveFailed(
                "normalised mass matrix diagonal underflowed to "
                "subnormal precision")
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
    raw_eigenvalues, V = _jacobi_eigen(A, tol_effective, max_sweeps_value)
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

    chosen = order[:n_modes_value]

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
            scale_eig = abs(mu)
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
                    raise SolveFailed(
                        "mode refinement coefficient is not finite")
                if coefficient != 0.0:
                    for i in range(n_free):
                        correction[i] += coefficient * column[i]
                    changed = True
            if not changed:
                break
            y_new = [a + b for a, b in zip(y, correction)]
            if any(not math.isfinite(value) for value in y_new):
                raise SolveFailed(
                    "mode refinement produced a non-finite vector")
            norm_y = math.hypot(*y_new)
            if not math.isfinite(norm_y) or not norm_y > 0.0:
                raise SolveFailed(
                    "mode refinement lost the eigenvector norm")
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
    # modes using the scaled free matrices.
    inv_sqrt_m = 1.0 / math.sqrt(m_scale)
    free_physical = []
    physical_omegas = []
    physical_residuals = []
    generalized_masses = []
    for i in range(n_modes_value):
        phi = list(modes_scaled[i])
        for _pass in range(2):
            for j in range(i):
                M_phi_j = _matvec(
                    M_scaled, modes_scaled[j], "mass product")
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
        M_phi = [value * factor for value in M_phi]
        modal_mass_final = _dot(phi, M_phi, "modal mass")
        if not math.isfinite(modal_mass_final) or not modal_mass_final > 0.0:
            raise SolveFailed(f"invalid modal mass for mode {i + 1}")
        K_phi = _matvec(K_scaled, phi, "stiffness product")
        mu = _dot(phi, K_phi, "Rayleigh quotient")
        if not math.isfinite(mu) or mu <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive "
                "eigenvalue; check for a mechanism")
        omega2_M_phi = [mu * value for value in M_phi]
        if any(not math.isfinite(value) for value in omega2_M_phi):
            raise SolveFailed("scaled eigenvalue product is not finite")
        residual = _mode_relative_residual(K_phi, omega2_M_phi)
        if not (math.isfinite(residual) and residual <= _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {i + 1} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        omega = _physical_omega(mu, k_scale, m_scale)
        # Deterministic sign: the largest-magnitude free component is
        # positive (fixed components are identically zero).
        biggest = 0
        best = abs(phi[0])
        for position in range(1, n_free):
            value = abs(phi[position])
            if value > best:
                best = value
                biggest = position
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        phi_phys = [value * inv_sqrt_m for value in phi]
        if not all(math.isfinite(value) for value in phi_phys):
            raise SolveFailed("non-finite mode displacement")
        modes_scaled[i] = phi
        free_physical.append(phi_phys)
        physical_omegas.append(omega)
        physical_residuals.append(residual)
        generalized_masses.append(modal_mass_final)

    scaled_mass_products = [
        _matvec(M_scaled, phi, "mass product") for phi in modes_scaled]
    max_orthogonality_error = 0.0
    for i in range(n_modes_value):
        for j in range(n_modes_value):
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

    # Keep modes sorted after any roundoff-level frequency update.
    sorted_indices = sorted(
        range(n_modes_value), key=lambda k: (physical_omegas[k], k))
    free_physical = [free_physical[k] for k in sorted_indices]
    physical_omegas = [physical_omegas[k] for k in sorted_indices]
    physical_residuals = [physical_residuals[k] for k in sorted_indices]
    generalized_masses = [generalized_masses[k] for k in sorted_indices]

    modes = []
    for mode_number, (omega, phi_phys, residual, modal_mass) in enumerate(
            zip(physical_omegas, free_physical, physical_residuals,
                generalized_masses), 1):
        frequency = omega / (2.0 * math.pi)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise SolveFailed("mode frequency is not finite or positive")
        period = 1.0 / frequency
        if not (math.isfinite(period) and period > 0.0):
            raise SolveFailed("mode period is not finite or positive")
        try:
            stiffness = omega * omega * modal_mass
        except OverflowError:
            raise SolveFailed(
                "mode generalized stiffness overflowed f64") from None
        if not (math.isfinite(stiffness) and stiffness >= 0.0):
            raise SolveFailed(
                "mode generalized stiffness is not finite or non-negative")
        full = []
        for node in range(n_nodes):
            values = []
            for axis in range(dim):
                dof = dim * node + axis
                free_index = free_map[dof]
                if free_index >= 0:
                    value = phi_phys[free_index]
                else:
                    value = 0.0
                if not math.isfinite(value):
                    raise SolveFailed("non-finite mode displacement")
                values.append(value)
            full.append(tuple(values))
        modes.append(TrussMode(
            mode_index=mode_number,
            frequency_Hz=frequency,
            angular_frequency_rad_s=omega,
            period_s=period,
            generalized_mass_kg=modal_mass,
            generalized_stiffness_N_m=stiffness,
            relative_residual=residual,
            displacements=tuple(full),
        ))

    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    return TrussModalResult(
        dimension=dim,
        modes=tuple(modes),
        total_mass_kg=total_mass,
        mass_formulation=mass_formulation,
        n_nodes=n_nodes,
        n_members=len(records),
        n_free_dofs=n_free,
        n_requested_modes=n_modes_value,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )


def solve_truss_modal_2d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
        max_sweeps: int = 60,
) -> TrussModalResult:
    """Solve the free-vibration eigenproblem of a 2D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`TrussModalMember`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"`` or integers ``0, 1``.
    The first ``n_modes`` mass-normalised modes are returned sorted by
    increasing frequency.  At most :data:`DENSE_DOF_LIMIT` free DOFs are
    accepted.
    """
    return _solve_truss_modal(
        nodes,
        members,
        fixed_dofs,
        n_modes=n_modes,
        mass_formulation=mass_formulation,
        tol=tol,
        max_sweeps=max_sweeps,
        dim=2,
    )


def solve_truss_modal_3d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
        max_sweeps: int = 60,
) -> TrussModalResult:
    """Solve the free-vibration eigenproblem of a 3D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`TrussModalMember`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"z"`` or integers
    ``0, 1, 2``.  The first ``n_modes`` mass-normalised modes are returned
    sorted by increasing frequency.  At most :data:`DENSE_DOF_LIMIT` free
    DOFs are accepted.
    """
    return _solve_truss_modal(
        nodes,
        members,
        fixed_dofs,
        n_modes=n_modes,
        mass_formulation=mass_formulation,
        tol=tol,
        max_sweeps=max_sweeps,
        dim=3,
    )
