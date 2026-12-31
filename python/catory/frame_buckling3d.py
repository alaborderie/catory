"""Linear buckling of three-dimensional Euler-Bernoulli frames, pure Python.

The module analyses small and moderate three-dimensional rigid-jointed frames
built from straight prismatic members.  Every node has six global degrees of
freedom ``(ux, uy, uz, rx, ry, rz)`` and every member twelve local degrees of
freedom ordered as in :mod:`catory.frame3d`::

    (u_i, v_i, w_i, rx_i, ry_i, rz_i, u_j, v_j, w_j, rx_j, ry_j, rz_j)

Members reuse :class:`catory.frame3d.FrameMember3D` and the linear static
prebuckling state is obtained with :func:`catory.frame3d.solve_frame_3d` using
homogeneous zero supports only.  The reference axial force is extracted from
the local end force components::

    n_i = -forces_i[0],    n_j = forces_j[0]

which is positive in tension and negative in compression.

Element formulation
-------------------
The exact consistent Euler-Bernoulli geometric stiffness is assembled in the
two local bending planes:

* local ``(x, y)`` plane on ``(v_i, rz_i, v_j, rz_j)`` with ``dv/dx = +rz``;
* local ``(x, z)`` plane on ``(w_i, ry_i, w_j, ry_j)`` with ``dw/dx = -ry``,
  so the displacement-rotation coupling signs are conjugated by
  ``diag(1, -1, 1, -1)`` exactly as in the elastic stiffness of
  :mod:`catory.frame3d`.

A uniform distributed axial load produces a linearly varying axial force
``N(xi) = N_avg + N_delta * (xi - 0.5)`` along the member.  Both the constant
and linear parts are integrated rationally and exactly using the templates of
:mod:`catory.frame_buckling`, which keeps the formulation strictly invariant
under member orientation reversal.  Each local 12x12 geometric matrix is
transformed with ``T^T K_g_loc T`` and assembled on the free degrees of
freedom.  With compression ``N < 0`` the assembled matrix is negative
semi-definite, so the generalised problem
``(K_ff + lambda K_g_ff) phi = 0`` has positive load factors ``lambda > 0``.

Numerical method
----------------
The solver is hardened in the same way as the 2D frame buckling module.
Local frames use direct edge differences and Gram-Schmidt orthonormalisation
(as in :mod:`catory.frame3d`, invariant under a ``2**52`` translation).
Scaled load-factor combinations use ``frexp``/``ldexp`` and refuse subnormal
or overflowing stiffness matrices.  ``K_ff / k_scale`` is factored by a
normalised Cholesky, giving a 3D rigid-body rank check independent of ``E``
and of ``tol``.  With ``g_scale = max |K_g_ff|`` the symmetric standard
problem is::

    B y = mu y,    B = -L^-1 (K_g_ff / g_scale) L^-T

diagonalised by cyclic Jacobi rotations whose tolerance is capped at
``min(tol, 1e-12)``.  Positive eigenvalues above ``1e-12 * max |mu|``
(independent of the user tolerance) give
``lambda = (k_scale / g_scale) / mu`` sorted by increasing ``lambda``.  Every
mode is refined and verified against the unscaled matrices with a relative
residual ``<= 1e-10``, normalised so ``max(|phi|) = 1`` with a deterministic
sign, and checked for K-orthogonality.

The dense solver is limited to :data:`DENSE_DOF_LIMIT` free degrees of
freedom, accepts only homogeneous zero supports, rejects absent loads and
non-finite or oversized inputs without echoing huge values, and never
modifies its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .frame3d import (
    FrameMember3D,
    FrameResult3D,
    _transform_stiffness,
    _validate_members,
    _validate_nodes,
    solve_frame_3d,
)

DENSE_DOF_LIMIT = 240
_STATIC_RESIDUAL_LIMIT = 1e-10
_BUCKLING_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_MAX_COUNTER = 10**9
_AXES = ("x", "y", "z", "rx", "ry", "rz")
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6

# Coefficient template (numerator, denominator, power of L) of the 4x4
# consistent Euler-Bernoulli geometric stiffness matrix on
# (v_i, theta_i, v_j, theta_j): entry = N * (num / den) * L**power.
_GEOMETRIC_TEMPLATE = (
    ((36, 30, -1), (3, 30, 0), (-36, 30, -1), (3, 30, 0)),
    ((3, 30, 0), (4, 30, 1), (-3, 30, 0), (-1, 30, 1)),
    ((-36, 30, -1), (-3, 30, 0), (36, 30, -1), (-3, 30, 0)),
    ((3, 30, 0), (-1, 30, 1), (-3, 30, 0), (4, 30, 1)),
)

# Exact rational integral of (xi - 0.5) * h'_a(xi) * h'_b(xi) on [0, 1]
# for linearly varying axial force N(xi) = N_avg + delta_N * (xi - 0.5).
_GEOMETRIC_LINEAR_TEMPLATE = (
    ((0, 1, -1), (1, 20, 0), (0, 1, -1), (-1, 20, 0)),
    ((1, 20, 0), (-1, 30, 1), (-1, 20, 0), (0, 1, 1)),
    ((0, 1, -1), (-1, 20, 0), (0, 1, -1), (1, 20, 0)),
    ((-1, 20, 0), (0, 1, 1), (1, 20, 0), (1, 30, 1)),
)

_BENDING_XY = (1, 5, 7, 11)
_BENDING_XZ = (2, 4, 8, 10)
_XZ_SLOPE_SIGNS = (1.0, -1.0, 1.0, -1.0)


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


def _non_negative(value, name):
    result = _number(value, name)
    if result < 0.0:
        raise ModelError(f"{name} must be non-negative")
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
    if result > _MAX_COUNTER:
        raise ModelError(f"{name} is too large")
    return int(result)


def _positive_integer(value, name):
    result = _integer(value, name)
    if result < 1:
        raise ModelError(f"{name} must be at least 1")
    return result


def _fsum(terms, label):
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in _AXES:
            raise ModelError(
                "axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' or 0..5")
        return _AXES.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be an integer 0..5 ({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be an integer 0..5 ({type(raw_axis).__name__})"
        ) from None
    if axis not in (0, 1, 2, 3, 4, 5):
        raise ModelError(
            "axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' or 0..5")
    return int(axis)


def _node_index(raw_node, n_nodes):
    if isinstance(raw_node, bool):
        raise ModelError(
            f"node index must be an integer ({type(raw_node).__name__})")
    try:
        node = operator.index(raw_node)
    except TypeError:
        raise ModelError(
            f"node index must be an integer ({type(raw_node).__name__})"
        ) from None
    if node < 0 or node >= n_nodes:
        raise ModelError(f"node index is out of range 0..{n_nodes - 1}")
    return int(node)


def _dof_from_entry(entry, n_nodes, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    return (_node_index(raw_node, n_nodes), _axis_index(raw_axis))


def _fixed_dofs_from(raw, n_nodes):
    """Normalise mapping/sequence supports, requiring homogeneous zeros."""
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    fixed = []
    seen = set()
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            dof = _dof_from_entry(key, n_nodes, "fixed_dofs")
            number = _number(value, "fixed_dofs")
            if number != 0.0:
                raise ModelError(
                    "buckling analysis requires homogeneous zero fixed_dofs")
            if dof not in seen:
                seen.add(dof)
                fixed.append(dof)
        return fixed
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs"
        ) from None
    for entry in entries:
        dof = _dof_from_entry(entry, n_nodes, "fixed_dofs")
        if dof not in seen:
            seen.add(dof)
            fixed.append(dof)
    return fixed


def _nodal_forces_full(raw, n_nodes):
    """Validate nodal forces and return the assembled full DOF vector."""
    n_total = 6 * n_nodes
    terms = [[] for _ in range(n_total)]
    if raw is None:
        return [0.0] * n_total
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to values")
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        force = _number(value, "nodal_forces")
        terms[6 * dof[0] + dof[1]].append(force)
    forces = []
    for values in terms:
        if not values:
            forces.append(0.0)
            continue
        try:
            total = math.fsum(values)
        except (OverflowError, ValueError):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry") from None
        if not math.isfinite(total):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry")
        forces.append(total)
    return forces


def _validate_mode(mode):
    index = _positive_integer(mode.mode_index, "mode_index")
    load_factor = _positive(mode.load_factor, "load_factor")
    residual = _non_negative(mode.relative_residual, "relative_residual")
    try:
        rows = tuple(mode.displacements)
    except TypeError:
        raise ModelError("invalid mode displacement storage") from None
    clean = []
    for row in rows:
        if (isinstance(row, (str, bytes, bytearray))
                or not isinstance(row, (tuple, list)) or len(row) != 6):
            raise ModelError("mode displacement rows must have 6 components")
        clean.append(tuple(
            _finite_json_number(value, "displacement") for value in row))
    return index, load_factor, residual, tuple(clean)


@dataclass(frozen=True)
class FrameBucklingMode3D:
    """One 3D frame buckling mode.

    ``displacements`` holds one ``(ux, uy, uz, rx, ry, rz)`` tuple per node.
    The free mode vector is normalised so ``max(|phi|) = 1`` with a
    deterministic sign: the first global DOF in node order attaining the
    maximum absolute value is positive.
    """

    mode_index: int
    load_factor: float
    relative_residual: float
    displacements: tuple

    def __post_init__(self):
        index, load_factor, residual, rows = _validate_mode(self)
        object.__setattr__(self, "mode_index", index)
        object.__setattr__(self, "load_factor", load_factor)
        object.__setattr__(self, "relative_residual", residual)
        object.__setattr__(self, "displacements", rows)

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        index, load_factor, residual, rows = _validate_mode(self)
        return {
            "mode_index": index,
            "load_factor": load_factor,
            "relative_residual": residual,
            "displacements": [list(row) for row in rows],
        }


def _validate_result(result):
    try:
        modes = tuple(result.modes)
    except TypeError:
        raise ModelError("invalid modes storage") from None
    for mode in modes:
        if not isinstance(mode, FrameBucklingMode3D):
            raise ModelError("modes must contain FrameBucklingMode3D")
        mode.to_dict()
    if not isinstance(result.prebuckling, FrameResult3D):
        raise ModelError("prebuckling must be a FrameResult3D")
    # Validate the nested prebuckling arrays and cap all nested JSON integers.
    prebuckling_dict = result.prebuckling.to_dict()
    stack = [prebuckling_dict]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
        elif type(current) is int:
            if abs(current) > _MAX_COUNTER:
                raise ModelError(
                    "prebuckling JSON integer exceeds the counter bound")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        value = getattr(result.prebuckling, name)
        if (type(value) is not int or value < 0 or value > _MAX_COUNTER):
            raise ModelError(f"prebuckling {name} must be a valid counter")
    n_nodes = _integer(result.n_nodes, "n_nodes")
    n_members = _integer(result.n_members, "n_members")
    n_free_dofs = _integer(result.n_free_dofs, "n_free_dofs")
    n_requested_modes = _integer(
        result.n_requested_modes, "n_requested_modes")
    max_residual = _non_negative(
        result.max_relative_residual, "max_relative_residual")
    max_orthogonality = _non_negative(
        result.max_orthogonality_error, "max_orthogonality_error")
    return (
        modes, n_nodes, n_members, n_free_dofs, n_requested_modes,
        max_residual, max_orthogonality,
    )


@dataclass(frozen=True)
class FrameBucklingResult3D:
    """Result of a linear buckling analysis of a 3D Euler-Bernoulli frame."""

    modes: tuple
    prebuckling: FrameResult3D
    n_nodes: int
    n_members: int
    n_free_dofs: int
    n_requested_modes: int
    max_relative_residual: float
    max_orthogonality_error: float

    def __post_init__(self):
        (modes, n_nodes, n_members, n_free_dofs, n_requested_modes,
         max_residual, max_orthogonality) = _validate_result(self)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "n_members", n_members)
        object.__setattr__(self, "n_free_dofs", n_free_dofs)
        object.__setattr__(self, "n_requested_modes", n_requested_modes)
        object.__setattr__(self, "max_relative_residual", max_residual)
        object.__setattr__(self, "max_orthogonality_error", max_orthogonality)

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        (modes, n_nodes, n_members, n_free_dofs, n_requested_modes,
         max_residual, max_orthogonality) = _validate_result(self)
        payload_prebuckling = self.prebuckling.to_dict()
        return {
            "modes": [mode.to_dict() for mode in modes],
            "prebuckling": payload_prebuckling,
            "n_nodes": n_nodes,
            "n_members": n_members,
            "n_free_dofs": n_free_dofs,
            "n_requested_modes": n_requested_modes,
            "max_relative_residual": max_residual,
            "max_orthogonality_error": max_orthogonality,
        }


def _geometric_term(numerator, denominator, axial, length, power):
    """Compute ``axial * (numerator / denominator) * length**power``."""
    if axial == 0.0 or numerator == 0:
        return 0.0
    nm, ne = math.frexp(float(numerator))
    dm, de = math.frexp(float(denominator))
    am, ae = math.frexp(axial)
    lm, le = math.frexp(length)
    mantissa = (nm * am * (lm ** power)) / dm
    exponent = ne + ae + power * le - de
    try:
        value = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            "element geometric stiffness coefficient overflowed f64") from None
    if not math.isfinite(value) or abs(value) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "element geometric stiffness coefficient underflowed or "
            "overflowed f64")
    return value


def _local_geometric_stiffness(axial_avg, length, axial_delta=0.0):
    """Exact consistent 12x12 Euler-Bernoulli geometric stiffness.

    Supports a constant axial force and linearly varying axial force
    ``N(xi) = axial_avg + axial_delta * (xi - 0.5)`` arising from uniform
    distributed axial loads, keeping the formulation strictly invariant under
    member orientation reversal.  The local ``(x, z)`` bending plane uses
    ``dw/dx = -ry`` so its displacement-rotation coupling signs are conjugated
    with respect to the ``(x, y)`` plane.
    """
    matrix = [[0.0] * 12 for _ in range(12)]
    for i in range(4):
        for j in range(4):
            num_c, den_c, pow_c = _GEOMETRIC_TEMPLATE[i][j]
            const_term = _geometric_term(
                num_c, den_c, axial_avg, length, pow_c)
            if axial_delta != 0.0:
                num_l, den_l, pow_l = _GEOMETRIC_LINEAR_TEMPLATE[i][j]
                lin_term = _geometric_term(
                    num_l, den_l, axial_delta, length, pow_l)
                entry = _fsum(
                    (const_term, lin_term), "geometric stiffness entry")
            else:
                entry = const_term
            matrix[_BENDING_XY[i]][_BENDING_XY[j]] = entry
            matrix[_BENDING_XZ[i]][_BENDING_XZ[j]] = (
                entry * _XZ_SLOPE_SIGNS[i] * _XZ_SLOPE_SIGNS[j])
    return matrix


def _symmetrise(matrix, label):
    n = len(matrix)
    for i in range(n):
        for j in range(i):
            average = 0.5 * (matrix[i][j] + matrix[j][i])
            if not math.isfinite(average):
                raise SolveFailed(f"{label} overflowed f64")
            matrix[i][j] = average
            matrix[j][i] = average
    return matrix


def _assemble(n_free, records, key, label):
    terms = [{} for _ in range(n_free)]

    def add(row, column, value):
        bucket = terms[row].get(column)
        if bucket is None:
            terms[row][column] = [value]
        else:
            bucket.append(value)

    for record in records:
        matrix = record[key]
        free = record["free"]
        for i in range(12):
            gi = free[i]
            if gi < 0:
                continue
            row = matrix[i]
            for j in range(12):
                gj = free[j]
                if gj >= 0:
                    add(gi, gj, row[j])
    assembled = [[0.0] * n_free for _ in range(n_free)]
    for i in range(n_free):
        for j, bucket in terms[i].items():
            assembled[i][j] = _fsum(bucket, label)
    return _symmetrise(assembled, label + " symmetrisation")


def _all_finite(matrix):
    return all(math.isfinite(value) for row in matrix for value in row)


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
            previous = result[k]
            for column in range(n):
                row[column] -= factor * previous[column]
                if not math.isfinite(row[column]):
                    raise SolveFailed("forward substitution overflowed f64")
        divisor = lower_i[i]
        if divisor == 0.0:
            raise SolveFailed("forward substitution encountered a zero pivot")
        for column in range(n):
            row[column] /= divisor
            if not math.isfinite(row[column]):
                raise SolveFailed("forward substitution overflowed f64")
        result[i] = row
    return result


def _solve_lower_vector(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        value = vector[i]
        lower_i = lower[i]
        for k in range(i):
            value -= lower_i[k] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("forward substitution overflowed f64")
        divisor = lower_i[i]
        if divisor == 0.0:
            raise SolveFailed("forward substitution encountered a zero pivot")
        result[i] = value / divisor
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
        divisor = lower[i][i]
        if divisor == 0.0:
            raise SolveFailed("back substitution encountered a zero pivot")
        result[i] = value / divisor
        if not math.isfinite(result[i]):
            raise SolveFailed("back substitution produced a non-finite value")
    return result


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
    try:
        value = math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf
    return value


def _jacobi_eigen(matrix, tol, max_sweeps=60):
    """Cyclic Jacobi diagonalisation with tolerance capped at 1e-12."""
    max_sweeps = _positive_integer(max_sweeps, "max_sweeps")
    n = len(matrix)
    A = [list(row) for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    scale = max((abs(value) for row in A for value in row), default=0.0)
    if scale == 0.0:
        return [0.0] * n, V
    effective_tol = min(tol, 1e-12)
    threshold = max(effective_tol, 1e-15) * scale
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
                denom = (delta + math.copysign(disc, delta)
                         if delta != 0.0 else disc)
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
        f"cyclic Jacobi eigensolver did not converge within "
        f"{max_sweeps} sweeps")


def _scaled_relative_residual(vec_a, scale_b, vec_b):
    """Relative residual ``||a + scale_b * b|| / (||a|| + ||scale_b * b||)``.

    The vectors are normalised directly by ``s = max(|a_i|, |scale_b * b_i|)``
    and measured with ``math.hypot``; no half-scaling is applied.
    """
    if not math.isfinite(scale_b):
        return math.inf
    if not all(math.isfinite(value) for value in vec_a):
        return math.inf
    scaled_b = []
    for value in vec_b:
        product = scale_b * value
        if not math.isfinite(product):
            return math.inf
        scaled_b.append(product)
    max_a = max((abs(value) for value in vec_a), default=0.0)
    max_b = max((abs(value) for value in scaled_b), default=0.0)
    s = max(max_a, max_b)
    if not math.isfinite(s):
        return math.inf
    if s == 0.0:
        return 0.0
    a_normed = [value / s for value in vec_a]
    b_normed = [value / s for value in scaled_b]
    try:
        numerator = math.hypot(
            *(a + b for a, b in zip(a_normed, b_normed)))
        denominator = math.hypot(*a_normed) + math.hypot(*b_normed)
    except (OverflowError, ValueError):
        return math.inf
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator == 0.0):
        return math.inf
    return numerator / denominator


def _mode_residual(phi, lam, K, Kg):
    Kphi = _matvec(K, phi)
    Kgphi = _matvec(Kg, phi)
    return _scaled_relative_residual(Kphi, lam, Kgphi)


def _rayleigh_load_factor(phi, lam, K, Kg):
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
                if not math.isfinite(row[k]):
                    return None
            b[row_index] -= factor * b[col]
            if not math.isfinite(b[row_index]):
                return None
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        row = A[i]
        value = b[i]
        for j in range(i + 1, n):
            value -= row[j] * x[j]
        if row[i] == 0.0 or not math.isfinite(value):
            return None
        x[i] = value / row[i]
    if not all(math.isfinite(value) for value in x):
        return None
    return x


def _refine_mode(phi, lam, K, Kg):
    """Rayleigh quotient and bordered Newton refinement against K, Kg."""
    n = len(phi)
    lam = _rayleigh_load_factor(phi, lam, K, Kg)
    residual = _mode_residual(phi, lam, K, Kg)
    for _ in range(3):
        if not math.isfinite(residual) or residual <= 1e-13:
            break
        Kphi = _matvec(K, phi)
        Kgphi = _matvec(Kg, phi)
        residual_vector = [a + lam * b for a, b in zip(Kphi, Kgphi)]
        if not all(math.isfinite(value) for value in residual_vector):
            break
        anchor = 0
        anchor_value = abs(phi[0])
        for i in range(1, n):
            value = abs(phi[i])
            if value > anchor_value:
                anchor_value = value
                anchor = i
        bordered = []
        for i in range(n):
            Ki = K[i]
            Kgi = Kg[i]
            row = [Ki[j] + lam * Kgi[j] for j in range(n)] + [Kgphi[i]]
            if not all(math.isfinite(value) for value in row):
                bordered = None
                break
            bordered.append(row)
        if bordered is None:
            break
        bordered.append(
            [1.0 if j == anchor else 0.0 for j in range(n)] + [0.0])
        rhs = [-value for value in residual_vector] + [0.0]
        correction = _solve_dense(bordered, rhs)
        if correction is None:
            break
        candidate_phi = [phi[i] + correction[i] for i in range(n)]
        candidate_lam = lam + correction[n]
        if (not math.isfinite(candidate_lam) or candidate_lam <= 0.0
                or not all(math.isfinite(value) for value in candidate_phi)):
            break
        try:
            candidate_residual = _mode_residual(
                candidate_phi, candidate_lam, K, Kg)
        except SolveFailed:
            break
        if (not math.isfinite(candidate_residual)
                or candidate_residual >= residual):
            break
        phi = candidate_phi
        lam = candidate_lam
        residual = candidate_residual
    return phi, lam, residual


def _scaled_load_factor(k_scale, g_scale, mu, mode_number):
    km, ke = math.frexp(k_scale)
    gm, ge = math.frexp(g_scale)
    mm, me = math.frexp(mu)
    mantissa = (km / gm) / mm
    exponent = ke - ge - me
    try:
        lam = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"load factor overflowed f64 for mode {mode_number}") from None
    if not math.isfinite(lam) or lam <= 0.0:
        raise SolveFailed(f"invalid load factor for mode {mode_number}")
    return lam


def _member_sequence(raw_members):
    if isinstance(raw_members, (str, bytes, bytearray)):
        raise ModelError(
            f"members must be an iterable of FrameMember3D "
            f"({type(raw_members).__name__})")
    try:
        return list(raw_members)
    except TypeError:
        raise ModelError(
            f"members must be an iterable of FrameMember3D "
            f"({type(raw_members).__name__})") from None


def solve_frame_buckling_3d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        nodal_forces=None,
        n_modes=4,
        tol=1e-10,
        max_sweeps=60) -> FrameBucklingResult3D:
    """Solve the linear buckling eigenproblem of a 3D Euler-Bernoulli frame.

    ``nodes`` is an iterable of 3D coordinates in metres and ``members`` an
    iterable of :class:`FrameMember3D`.  ``fixed_dofs`` accepts either a
    mapping ``{(node, axis): 0.0}`` or an iterable of ``(node, axis)`` pairs;
    only homogeneous zero supports are allowed.  ``nodal_forces`` maps
    ``(node, axis)`` to a global force in N or a moment in N.m; uniform local
    distributed loads are carried by the members themselves.  Returns the
    first ``n_modes`` positive load factors sorted by increasing value.
    """
    n_modes = _positive_integer(n_modes, "n_modes")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")
    max_sweeps = _positive_integer(max_sweeps, "max_sweeps")

    points = _validate_nodes(nodes)
    n_nodes = len(points)
    member_items = _member_sequence(members)
    clean_records = _validate_members(member_items, points)
    fixed_pairs = _fixed_dofs_from(fixed_dofs, n_nodes)
    forces_full = _nodal_forces_full(nodal_forces, n_nodes)

    free_map = [-1] * (6 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in range(6):
            if (node, axis) in fixed_pairs:
                continue
            free_map[6 * node + axis] = n_free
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

    has_free_force = any(
        forces_full[6 * node + axis] != 0.0
        for node in range(n_nodes)
        for axis in range(6)
        if free_map[6 * node + axis] >= 0)
    has_distributed = any(
        member.distributed_x_N_m != 0.0
        or member.distributed_y_N_m != 0.0
        or member.distributed_z_N_m != 0.0
        for member in member_items)
    if not has_free_force and not has_distributed:
        raise ModelError(
            "the frame has no external load: nodal_forces are zero on all "
            "free degrees of freedom and distributed loads are zero")

    records = []
    for record in clean_records:
        index = record["index"]
        node_i = record["node_i"]
        node_j = record["node_j"]
        k_local_max = max(
            abs(value) for row in record["K_loc"] for value in row)
        k_global_max = max(
            abs(value) for row in record["K_glob"] for value in row)
        if (not math.isfinite(k_local_max) or not math.isfinite(k_global_max)
                or k_local_max < _SUBNORMAL_FLOOR
                or k_global_max < _SUBNORMAL_FLOOR):
            raise SolveFailed(
                f"member {index} stiffness underflowed into the subnormal "
                "f64 range")
        dofs = [
            6 * node_i + axis for axis in range(6)
        ] + [6 * node_j + axis for axis in range(6)]
        record["dofs"] = dofs
        record["free"] = [free_map[dof] for dof in dofs]
        records.append(record)

    # Step 1: linear static prebuckling state with homogeneous zero supports.
    nodal_map = {
        (node, axis): forces_full[6 * node + axis]
        for node in range(n_nodes)
        for axis in range(6)
        if forces_full[6 * node + axis] != 0.0
    }
    static = solve_frame_3d(
        points, member_items,
        fixed_dofs=[(node, axis) for node, axis in fixed_pairs],
        nodal_forces=nodal_map if nodal_map else None)
    static_residual = static.relative_residual
    if not math.isfinite(static_residual):
        raise SolveFailed("prebuckling relative residual is not finite")
    if static_residual > _STATIC_RESIDUAL_LIMIT:
        raise SolveFailed(
            f"prebuckling relative residual exceeds "
            f"{_STATIC_RESIDUAL_LIMIT}")
    if len(static.element_forces) != len(records):
        raise SolveFailed("static element force count mismatch")

    # Step 2: exact 12x12 geometric stiffness per member (linear N(xi)).
    for record, element in zip(records, static.element_forces):
        forces_i = element.forces_i
        forces_j = element.forces_j
        n_i = -forces_i[0]
        n_j = forces_j[0]
        if not (math.isfinite(n_i) and math.isfinite(n_j)):
            raise SolveFailed("element axial force is not finite")
        n_avg = _fsum((0.5 * n_i, 0.5 * n_j), "average element axial force")
        n_delta = _fsum((n_j, -n_i), "element axial force variation")
        if abs(n_delta) <= 1e-13 * max(abs(n_i), abs(n_j)):
            n_delta = 0.0
            n_avg = n_j
        length = record["length"]
        Kg_local = _local_geometric_stiffness(n_avg, length, n_delta)
        Kg_global = _transform_stiffness(Kg_local, record["R"], record["index"])
        if not _all_finite(Kg_local) or not _all_finite(Kg_global):
            raise SolveFailed(
                "element geometric stiffness matrix is not finite")
        kg_local_max = max(
            abs(value) for row in Kg_local for value in row)
        kg_global_max = max(
            abs(value) for row in Kg_global for value in row)
        if (kg_local_max > 0.0 and kg_local_max < _SUBNORMAL_FLOOR) or (
                kg_global_max > 0.0 and kg_global_max < _SUBNORMAL_FLOOR):
            raise SolveFailed(
                "element geometric stiffness underflowed into the subnormal "
                "f64 range")
        record["Kg_local"] = Kg_local
        record["Kg_global"] = Kg_global

    K = _assemble(n_free, records, "K_glob", "assembled free stiffness")
    if not _all_finite(K):
        raise SolveFailed(
            "assembled stiffness matrix K_ff has a non-finite entry")
    Kg = _assemble(
        n_free, records, "Kg_global",
        "assembled free geometric stiffness")
    if not _all_finite(Kg):
        raise SolveFailed(
            "assembled geometric stiffness matrix K_g_ff has a non-finite "
            "entry")

    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal and cannot be resolved "
            "accurately")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not all(math.isfinite(value) for row in K_scaled for value in row):
        raise SolveFailed("normalized stiffness matrix is not finite")
    for i in range(n_free):
        if K[i][i] != 0.0 and abs(K_scaled[i][i]) < sys.float_info.min:
            raise SolveFailed(
                "normalized stiffness matrix diagonal underflowed to "
                "subnormal precision")
    L = _cholesky(K_scaled, "stiffness matrix K_ff")

    g_scale = max((abs(value) for row in Kg for value in row), default=0.0)
    if not math.isfinite(g_scale):
        raise SolveFailed(
            "assembled geometric stiffness matrix K_g_ff has a non-finite "
            "entry")
    if g_scale == 0.0:
        raise ModelError("no positive buckling mode")
    if g_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is subnormal and cannot be "
            "resolved accurately")

    # Step 3: B = -L^-1 (K_g_ff / g_scale) L^-T, eigenproblem B y = mu y.
    Kg_scaled = [[value / g_scale for value in row] for row in Kg]
    if not all(math.isfinite(value) for row in Kg_scaled for value in row):
        raise SolveFailed("normalized geometric stiffness matrix is not finite")
    for i in range(n_free):
        if Kg[i][i] != 0.0 and abs(Kg_scaled[i][i]) < sys.float_info.min:
            raise SolveFailed(
                "normalized geometric stiffness matrix diagonal underflowed "
                "to subnormal precision")
    C = _solve_lower_columns(L, Kg_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    B = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(B):
        raise SolveFailed("transformed buckling operator has a non-finite entry")

    raw_eigenvalues, V = _jacobi_eigen(B, tol, max_sweeps=max_sweeps)
    max_abs = max((abs(value) for value in raw_eigenvalues), default=0.0)
    if not math.isfinite(max_abs):
        raise SolveFailed("buckling eigenvalues are not finite")
    if max_abs > 0.0:
        positive_threshold = 1e-12 * max_abs
        positive = [idx for idx in range(n_free)
                    if raw_eigenvalues[idx] > positive_threshold]
    else:
        positive = []
    # Increasing lambda = (k_scale / g_scale) / mu means decreasing mu.
    positive.sort(key=lambda idx: (-raw_eigenvalues[idx], idx))
    if not positive:
        raise ModelError("no positive buckling mode")
    if len(positive) < n_modes:
        raise ModelError(
            f"fewer than n_modes positive buckling modes exist "
            f"({len(positive)} positive modes for n_modes={n_modes})")
    chosen = positive[:n_modes]

    modes = []
    free_vectors = []
    for mode_number, idx in enumerate(chosen, 1):
        mu = raw_eigenvalues[idx]
        if not math.isfinite(mu) or mu <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        lam = _scaled_load_factor(k_scale, g_scale, mu, mode_number)
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L, y)
        phi, lam, residual = _refine_mode(phi, lam, K, Kg)
        if (not math.isfinite(residual)
                or residual > _BUCKLING_RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")

        # Normalise max(|phi|) = 1 over all free components and fix a
        # deterministic sign: first free DOF attaining the max is positive.
        max_component = max((abs(value) for value in phi), default=0.0)
        if not math.isfinite(max_component) or max_component <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} has an invalid maximum component")
        phi = [value / max_component for value in phi]
        if not all(math.isfinite(value) for value in phi):
            raise SolveFailed(
                f"mode {mode_number} normalization overflowed f64")
        biggest = 0
        best = abs(phi[0])
        for index in range(1, n_free):
            value = abs(phi[index])
            if value > best:
                best = value
                biggest = index
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        residual = _mode_residual(phi, lam, K, Kg)
        if (not math.isfinite(residual)
                or residual > _BUCKLING_RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")
        free_vectors.append(phi)

        full = []
        for node in range(n_nodes):
            row = []
            for axis in range(6):
                index = free_map[6 * node + axis]
                row.append(phi[index] if index >= 0 else 0.0)
            full.append(tuple(row))
        full = tuple(full)
        if not all(math.isfinite(value) for row in full for value in row):
            raise SolveFailed(
                f"mode {mode_number} displacement is not finite")
        modes.append(FrameBucklingMode3D(
            mode_index=mode_number,
            load_factor=lam,
            relative_residual=residual,
            displacements=full,
        ))

    # K-orthogonality error of distinct modes.
    K_products = [_matvec(K, phi) for phi in free_vectors]
    quadratic = [_dot(phi, product)
                 for phi, product in zip(free_vectors, K_products)]
    for mode_number, value in enumerate(quadratic, 1):
        if not math.isfinite(value) or value <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} is not positive definite in energy")
    max_orthogonality_error = 0.0
    for i in range(len(free_vectors)):
        for j in range(i + 1, len(free_vectors)):
            cross = _dot(free_vectors[j], K_products[i])
            denominator = math.sqrt(quadratic[i]) * math.sqrt(quadratic[j])
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise SolveFailed(
                    "K-orthogonality denominator is invalid")
            error = abs(cross) / denominator
            if not math.isfinite(error):
                raise SolveFailed("K-orthogonality error is not finite")
            if error > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    f"mode K-orthogonality error {error!r} exceeds "
                    f"{_ORTHOGONALITY_LIMIT}")
            if error > max_orthogonality_error:
                max_orthogonality_error = error

    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    if (not math.isfinite(max_relative_residual)
            or max_relative_residual > _BUCKLING_RESIDUAL_LIMIT):
        raise SolveFailed(
            f"max relative residual {max_relative_residual!r} exceeds "
            f"{_BUCKLING_RESIDUAL_LIMIT}")
    return FrameBucklingResult3D(
        modes=tuple(modes),
        prebuckling=static,
        n_nodes=n_nodes,
        n_members=len(records),
        n_free_dofs=n_free,
        n_requested_modes=n_modes,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )
