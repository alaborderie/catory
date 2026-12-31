"""Linear buckling of 2D and 3D pin-jointed trusses, pure Python.

The module analyses small and moderate two-dimensional trusses with two
degrees of freedom per node ``(ux, uy)`` and three-dimensional trusses with
three degrees of freedom per node ``(ux, uy, uz)``.  Every member is a
straight pin-jointed bar with axial stiffness ``EA / L``.  Member geometry is
built from direct coordinate differences, so translating a model by ``2**52``
leaves every member length and direction unchanged.

Prebuckling and geometric stiffness
-----------------------------------
The linear static prebuckling state is obtained with
:func:`catory.truss.solve_truss_2d` or :func:`catory.truss.solve_truss_3d`
using homogeneous zero supports only.  Each element axial force ``N`` is
positive in tension and negative in compression.  For a bar of length ``L``
with unit direction ``u``, the exact transverse geometric stiffness is::

    K_g,e = (N / L) * [[P, -P], [-P, P]],    P = I_d - u u^T

where ``P`` is the orthogonal projector onto the plane normal to the bar.
With compression ``N < 0`` the assembled matrix is negative semi-definite,
so the generalised problem ``(K_ff + lambda K_g_ff) phi = 0`` has positive
load factors ``lambda > 0``.

Numerical method
----------------
The solver is hardened in the same way as the truss modal module.  Member
lengths, directions, ``EA / L`` and ``N / L`` use direct differences and
``frexp``/``ldexp`` combinations, refusing subnormal or overflowing
coefficients.  A rank test of the free compatibility matrix ``B_free``
refuses mechanisms independently of ``E``, ``A`` and ``tol``.  ``K_ff /
k_scale`` is factored by a normalised Cholesky; with ``g_scale = max |K_g|``
the symmetric standard problem is::

    B y = mu y,    B = -L^-1 (K_g_ff / g_scale) L^-T

diagonalised by cyclic Jacobi rotations whose tolerance is capped at
``min(tol, 1e-12)``.  Positive eigenvalues above ``1e-12 * max |mu|``
(independent of the user tolerance) give
``lambda = (k_scale / g_scale) / mu`` sorted by increasing ``lambda``.
Every mode is refined and verified against the unscaled matrices with a
relative residual ``<= 1e-10``, normalised so ``max(|phi|) = 1`` with a
deterministic sign, and checked for K-orthogonality.

The dense solver is limited to :data:`DENSE_DOF_LIMIT` free degrees of
freedom, accepts only homogeneous zero supports, rejects absent loads and
pure tension, and never modifies its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .truss import TrussMember, TrussResult, solve_truss_2d, solve_truss_3d

DENSE_DOF_LIMIT = 240
_STATIC_RESIDUAL_LIMIT = 1e-10
_BUCKLING_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-8
_RANK_LIMIT = 1e-10
_MAX_COUNTER = 10**9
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


def _axis_index(raw_axis, dim):
    axes = _AXES[dim]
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


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    return (_node_index(raw_node, n_nodes), _axis_index(raw_axis, dim))


def _fixed_dofs_from(raw, n_nodes, dim):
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
            dof = _dof_from_entry(key, n_nodes, dim, "fixed_dofs")
            if isinstance(value, (str, bytes, bytearray, bool)):
                raise ModelError(
                    "fixed_dofs values must be zero "
                    f"({type(value).__name__})")
            try:
                is_zero = (value == 0)
            except (TypeError, ValueError):
                is_zero = False
            if not is_zero:
                raise ModelError(
                    "buckling analysis requires homogeneous zero fixed_dofs")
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
        dof = _dof_from_entry(entry, n_nodes, dim, "fixed_dofs")
        if dof not in seen:
            seen.add(dof)
            fixed.append(dof)
    return fixed


def _nodal_forces_full(raw, n_nodes, dim):
    """Validate nodal forces and return the assembled full DOF vector."""
    n_total = dim * n_nodes
    terms = [[] for _ in range(n_total)]
    if raw is None:
        return [0.0] * n_total
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to values")
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, "nodal_forces")
        force = _number(value, "nodal_forces")
        terms[dim * node + axis].append(force)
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
    for point in raw_nodes:
        if (isinstance(point, (str, bytes, bytearray))
                or not isinstance(point, (tuple, list)) or len(point) != dim):
            raise ModelError(message)
        points.append(tuple(
            _number(point[axis], "coordinate") for axis in range(dim)))
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of TrussMember")
    try:
        items = list(members)
    except TypeError:
        raise ModelError("members must be a sequence of TrussMember") from None
    if not items:
        raise ModelError("the truss requires at least one member")
    clean = []
    for index, member in enumerate(items):
        if not isinstance(member, TrussMember):
            raise ModelError(
                f"member {index} must be a TrussMember "
                f"({type(member).__name__})")
        node_i = _node_index(member.node_i, n_nodes)
        node_j = _node_index(member.node_j, n_nodes)
        if node_i == node_j:
            raise ModelError(
                f"member {index} has zero length (coincident nodes)")
        _positive(member.young_Pa, "young_Pa")
        _positive(member.area_m2, "area_m2")
        _number(member.thermal_strain, "thermal_strain")
        clean.append((index, member, node_i, node_j))
    return items, clean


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


def _axial_over_length(axial, length, index):
    """``N / L`` through frexp/ldexp, refusing subnormal or overflow."""
    if axial == 0.0:
        return 0.0
    nm, ne = math.frexp(axial)
    lm, le = math.frexp(length)
    mantissa = nm / lm
    exponent = ne - le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"member {index} axial force per length overflowed f64"
        ) from None
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"member {index} axial force per length underflowed or "
            "overflowed f64")
    return out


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


def _projector(direction, dim):
    """Symmetric orthogonal projector ``P = I - u u^T`` normal to a bar."""
    P = [[0.0] * dim for _ in range(dim)]
    for a in range(dim):
        for b in range(dim):
            if a == b:
                P[a][b] = math.fsum(
                    direction[c] * direction[c]
                    for c in range(dim) if c != a)
            else:
                P[a][b] = -direction[a] * direction[b]
    return P


def _element_stiffness(direction, dim, stiffness, index):
    n = 2 * dim
    matrix = [[0.0] * n for _ in range(n)]
    for p in range(n):
        ep = direction[p % dim]
        for q in range(n):
            eq = direction[q % dim]
            if ep == 0.0 or eq == 0.0:
                value = 0.0
            else:
                sign = 1.0 if (p < dim) == (q < dim) else -1.0
                value = sign * stiffness * ep * eq
                if not math.isfinite(value):
                    raise SolveFailed(
                        f"member {index} stiffness entry overflowed f64")
                if value == 0.0 or abs(value) < _SUBNORMAL_FLOOR:
                    raise SolveFailed(
                        f"member {index} projected stiffness underflowed "
                        "into the subnormal f64 range")
            matrix[p][q] = value
    return matrix


def _element_geometric(direction, dim, coefficient, index):
    n = 2 * dim
    P = _projector(direction, dim)
    matrix = [[0.0] * n for _ in range(n)]
    for p in range(n):
        a = p % dim
        for q in range(n):
            b = q % dim
            projected = P[a][b]
            if coefficient == 0.0 or projected == 0.0:
                value = 0.0
            else:
                sign = 1.0 if (p < dim) == (q < dim) else -1.0
                value = sign * coefficient * projected
                if not math.isfinite(value):
                    raise SolveFailed(
                        f"member {index} geometric stiffness entry "
                        "overflowed f64")
                if value == 0.0 or abs(value) < _SUBNORMAL_FLOOR:
                    raise SolveFailed(
                        f"member {index} projected geometric stiffness "
                        "underflowed into the subnormal f64 range")
            matrix[p][q] = value
    return matrix


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = _fsum(
                (0.5 * matrix[i][j], 0.5 * matrix[j][i]), label)
            result[i][j] = value
            result[j][i] = value
    return result


def _assemble(n_free, records, key, label, dim):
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
        for i in range(2 * dim):
            gi = free[i]
            if gi < 0:
                continue
            row = matrix[i]
            for j in range(2 * dim):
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


def _check_assembled_matrix(matrix, label):
    if not _all_finite(matrix):
        raise SolveFailed(f"assembled {label} has a non-finite entry")
    for row in matrix:
        for value in row:
            if value != 0.0 and abs(value) < _SUBNORMAL_FLOOR:
                raise SolveFailed(
                    f"assembled {label} underflowed into the subnormal "
                    "f64 range")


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
            raise SolveFailed(
                "back substitution produced a non-finite value")
    return result


def _matvec(matrix, vector, label="matrix-vector product"):
    out = []
    for row in matrix:
        out.append(_fsum((a * b for a, b in zip(row, vector)), label))
    return out


def _dot(a, b, label="dot product"):
    return _fsum((x * y for x, y in zip(a, b)), label)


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
    Kphi = _matvec(K, phi, "free stiffness product")
    Kgphi = _matvec(Kg, phi, "free geometric stiffness product")
    return _scaled_relative_residual(Kphi, lam, Kgphi)


def _rayleigh_load_factor(phi, lam, K, Kg):
    Kphi = _matvec(K, phi, "free stiffness product")
    Kgphi = _matvec(Kg, phi, "free geometric stiffness product")
    numerator = _dot(phi, Kphi, "stiffness energy")
    denominator = _dot(phi, Kgphi, "geometric energy")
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
        Kphi = _matvec(K, phi, "free stiffness product")
        Kgphi = _matvec(Kg, phi, "free geometric stiffness product")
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
    if (not math.isfinite(lam) or lam <= 0.0
            or lam < _SUBNORMAL_FLOOR):
        raise SolveFailed(f"invalid load factor for mode {mode_number}")
    return lam


def _validate_mode(mode):
    index = _positive_integer(mode.mode_index, "mode_index")
    load_factor = _positive(mode.load_factor, "load_factor")
    residual = _non_negative(mode.relative_residual, "relative_residual")
    try:
        rows = tuple(mode.displacements)
    except TypeError:
        raise ModelError("invalid mode displacement storage") from None
    if not rows:
        raise ModelError("mode displacements must not be empty")
    width = None
    clean = []
    for row in rows:
        if (isinstance(row, (str, bytes, bytearray))
                or not isinstance(row, (tuple, list))
                or len(row) not in (2, 3)):
            raise ModelError(
                "mode displacement rows must have 2 or 3 components")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ModelError(
                "mode displacement rows must all have the same length")
        clean.append(tuple(
            _finite_json_number(value, "displacement") for value in row))
    return index, load_factor, residual, tuple(clean)


@dataclass(frozen=True)
class TrussBucklingMode:
    """One global buckling mode of a pin-jointed truss.

    ``displacements`` holds one ``(ux, uy)`` tuple per node in 2D or one
    ``(ux, uy, uz)`` tuple per node in 3D.  The free mode vector is normalised
    so ``max(|phi|) = 1`` with a deterministic sign: the first global DOF in
    node order attaining the maximum absolute value is positive.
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


def _validate_nested_json(payload):
    """Validate nested prebuckling JSON values and cap every integer."""
    stack = [payload]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if not isinstance(key, str):
                    raise ModelError("JSON keys must be strings")
                stack.append(value)
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
        elif type(current) is int:
            if abs(current) > _MAX_COUNTER:
                raise ModelError(
                    "prebuckling JSON integer exceeds the counter bound")
        elif type(current) is float:
            if not math.isfinite(current):
                raise ModelError("prebuckling JSON number must be finite")
        elif current is None or isinstance(current, (str, bool)):
            continue
        else:
            raise ModelError("prebuckling JSON contains an unsupported value")


def _validate_result(result):
    try:
        modes = tuple(result.modes)
    except TypeError:
        raise ModelError("invalid modes storage") from None
    if not modes:
        raise ModelError("modes must not be empty")
    dimension = result.dimension
    if (isinstance(dimension, bool) or not isinstance(dimension, int)
            or dimension not in (2, 3)):
        raise ModelError("dimension must be 2 or 3")
    if not isinstance(result.prebuckling, TrussResult):
        raise ModelError("prebuckling must be a TrussResult")
    if result.prebuckling.dim != dimension:
        raise ModelError(
            "prebuckling dimension does not match result dimension")
    try:
        prebuckling_payload = result.prebuckling.to_dict()
    except ModelError:
        raise
    except Exception:
        raise ModelError("invalid prebuckling storage") from None
    _validate_nested_json(prebuckling_payload)
    n_nodes = _integer(result.n_nodes, "n_nodes")
    n_members = _integer(result.n_members, "n_members")
    n_free_dofs = _integer(result.n_free_dofs, "n_free_dofs")
    n_requested_modes = _positive_integer(
        result.n_requested_modes, "n_requested_modes")
    max_residual = _non_negative(
        result.max_relative_residual, "max_relative_residual")
    max_orthogonality = _non_negative(
        result.max_orthogonality_error, "max_orthogonality_error")
    clean_modes = []
    for mode in modes:
        if not isinstance(mode, TrussBucklingMode):
            raise ModelError("modes must contain TrussBucklingMode")
        payload = mode.to_dict()
        rows = payload["displacements"]
        if len(rows) != n_nodes:
            raise ModelError(
                "mode displacement count does not match n_nodes")
        for row in rows:
            if len(row) != dimension:
                raise ModelError(
                    f"mode displacement rows must have {dimension} "
                    "components")
        clean_modes.append(mode)
    return (
        dimension, tuple(clean_modes), n_nodes, n_members, n_free_dofs,
        n_requested_modes, max_residual, max_orthogonality,
    )


@dataclass(frozen=True)
class TrussBucklingResult:
    """Result of a linear buckling analysis of a pin-jointed truss."""

    dimension: int
    modes: tuple
    prebuckling: TrussResult
    n_nodes: int
    n_members: int
    n_free_dofs: int
    n_requested_modes: int
    max_relative_residual: float
    max_orthogonality_error: float

    def __post_init__(self):
        (dimension, modes, n_nodes, n_members, n_free_dofs,
         n_requested_modes, max_residual,
         max_orthogonality) = _validate_result(self)
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "n_nodes", n_nodes)
        object.__setattr__(self, "n_members", n_members)
        object.__setattr__(self, "n_free_dofs", n_free_dofs)
        object.__setattr__(
            self, "n_requested_modes", n_requested_modes)
        object.__setattr__(
            self, "max_relative_residual", max_residual)
        object.__setattr__(
            self, "max_orthogonality_error", max_orthogonality)

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        (dimension, modes, n_nodes, n_members, n_free_dofs,
         n_requested_modes, max_residual,
         max_orthogonality) = _validate_result(self)
        prebuckling_payload = self.prebuckling.to_dict()
        _validate_nested_json(prebuckling_payload)
        return {
            "dimension": dimension,
            "modes": [mode.to_dict() for mode in modes],
            "prebuckling": prebuckling_payload,
            "n_nodes": n_nodes,
            "n_members": n_members,
            "n_free_dofs": n_free_dofs,
            "n_requested_modes": n_requested_modes,
            "max_relative_residual": max_residual,
            "max_orthogonality_error": max_orthogonality,
        }


def _solve_truss_buckling(
        nodes,
        members,
        fixed_dofs,
        *,
        nodal_forces,
        n_modes,
        tol,
        max_sweeps,
        dim):
    n_modes = _positive_integer(n_modes, "n_modes")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")
    max_sweeps = _positive_integer(max_sweeps, "max_sweeps")
    if max_sweeps > 100000:
        raise ModelError("max_sweeps is too large")

    points = _validate_nodes(nodes, dim)
    n_nodes = len(points)
    member_items, clean_members = _validate_members(members, n_nodes)
    fixed_pairs = _fixed_dofs_from(fixed_dofs, n_nodes, dim)
    fixed_set = set(fixed_pairs)
    forces_full = _nodal_forces_full(nodal_forces, n_nodes, dim)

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
            if (node, axis) in fixed_set:
                continue
            free_map[dim * node + axis] = n_free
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
        forces_full[dim * node + axis] != 0.0
        for node in range(n_nodes)
        for axis in range(dim)
        if free_map[dim * node + axis] >= 0)
    has_thermal = any(
        member.thermal_strain != 0.0 for member in member_items)
    if not has_free_force and not has_thermal:
        raise ModelError(
            "the truss has no external load: nodal_forces are zero on all "
            "free degrees of freedom and thermal strains are zero")

    # Reject mechanisms independently of E, A and tol before touching the
    # stiffness coefficients (so subnormal coefficients cannot mask a
    # kinematic mechanism refusal).
    _check_kinematic_compatibility(records, free_map, n_free, dim)

    for record in records:
        record["free"] = [free_map[dof] for dof in record["dofs"]]
        record["stiffness"] = _scaled_stiffness(
            record["member"].young_Pa, record["member"].area_m2,
            record["length"], record["index"])
        record["K_e"] = _element_stiffness(
            record["direction"], dim, record["stiffness"], record["index"])

    # Elastic stiffness eigenvalues and Cholesky factor depend only on the
    # geometry and material, so they are checked before the static solve. This
    # guarantees subnormal K_scaled is reported as SolveFailed rather than a
    # mechanism-style Cholesky refusal inside the prebuckling solver.
    K = _assemble(n_free, records, "K_e", "assembled free stiffness", dim)
    _check_assembled_matrix(K, "stiffness matrix K_ff")

    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or k_scale <= 0.0:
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
                "assembled stiffness matrix K_ff diagonal underflowed to "
                "subnormal precision")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not _all_finite(K_scaled):
        raise SolveFailed("normalized stiffness matrix is not finite")
    for i in range(n_free):
        for j in range(n_free):
            if (K[i][j] != 0.0
                    and abs(K_scaled[i][j]) < _MIN_NORMAL):
                raise SolveFailed(
                    "normalized stiffness matrix entry underflowed to "
                    "subnormal precision")
    L = _cholesky(K_scaled, "stiffness matrix K_ff")

    # Step 1: linear static prebuckling state with homogeneous zero supports.
    nodal_map = {}
    for dof, value in enumerate(forces_full):
        if value != 0.0:
            nodal_map[(dof // dim, dof % dim)] = value
    if dim == 2:
        static = solve_truss_2d(
            points, member_items,
            fixed_dofs=fixed_pairs,
            nodal_forces=nodal_map if nodal_map else None)
    else:
        static = solve_truss_3d(
            points, member_items,
            fixed_dofs=fixed_pairs,
            nodal_forces=nodal_map if nodal_map else None)
    static_residual = static.relative_residual
    if not math.isfinite(static_residual):
        raise SolveFailed("prebuckling relative residual is not finite")
    if static_residual > _STATIC_RESIDUAL_LIMIT:
        raise SolveFailed(
            "prebuckling relative residual exceeds the residual limit")
    if len(static.element_forces) != len(records):
        raise SolveFailed("static element force count mismatch")

    # Step 2: exact transverse geometric stiffness per member.
    for record, element in zip(records, static.element_forces):
        if element.element != record["index"]:
            raise SolveFailed("static element force ordering mismatch")
        axial = element.axial_force_N
        if not math.isfinite(axial):
            raise SolveFailed("element axial force is not finite")
        coefficient = _axial_over_length(
            axial, record["length"], record["index"])
        record["axial_force"] = axial
        record["Kg_e"] = _element_geometric(
            record["direction"], dim, coefficient, record["index"])

    Kg = _assemble(
        n_free, records, "Kg_e",
        "assembled free geometric stiffness", dim)
    _check_assembled_matrix(
        Kg, "geometric stiffness matrix K_g_ff")

    g_scale = max(
        (abs(value) for row in Kg for value in row), default=0.0)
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
    for i in range(n_free):
        if Kg[i][i] != 0.0 and abs(Kg[i][i]) < _SUBNORMAL_FLOOR:
            raise SolveFailed(
                "assembled geometric stiffness matrix K_g_ff diagonal "
                "underflowed to subnormal precision")
    Kg_scaled = [[value / g_scale for value in row] for row in Kg]
    if not _all_finite(Kg_scaled):
        raise SolveFailed(
            "normalized geometric stiffness matrix is not finite")
    for i in range(n_free):
        for j in range(n_free):
            if (Kg[i][j] != 0.0
                    and abs(Kg_scaled[i][j]) < _MIN_NORMAL):
                raise SolveFailed(
                    "normalized geometric stiffness matrix entry "
                    "underflowed to subnormal precision")

    # Step 3: B = -L^-1 (K_g_ff / g_scale) L^-T, eigenproblem B y = mu y.
    C = _solve_lower_columns(L, Kg_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    B = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(B):
        raise SolveFailed(
            "transformed buckling operator has a non-finite entry")

    raw_eigenvalues, V = _jacobi_eigen(
        B, tol, max_sweeps=max_sweeps)
    max_abs = max(
        (abs(value) for value in raw_eigenvalues), default=0.0)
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
                f"mode {mode_number} relative residual exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")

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
        for position in range(1, n_free):
            value = abs(phi[position])
            if value > best:
                best = value
                biggest = position
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        residual = _mode_residual(phi, lam, K, Kg)
        if (not math.isfinite(residual)
                or residual > _BUCKLING_RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual exceeds "
                f"{_BUCKLING_RESIDUAL_LIMIT}")
        free_vectors.append(phi)

        full = []
        for node in range(n_nodes):
            row = []
            for axis in range(dim):
                free_index = free_map[dim * node + axis]
                row.append(phi[free_index] if free_index >= 0 else 0.0)
            full.append(tuple(row))
        full = tuple(full)
        if not all(math.isfinite(value) for row in full for value in row):
            raise SolveFailed(
                f"mode {mode_number} displacement is not finite")
        modes.append(TrussBucklingMode(
            mode_index=mode_number,
            load_factor=lam,
            relative_residual=residual,
            displacements=full,
        ))

    # Re-sort after iterative refinement so load factors stay non-decreasing.
    paired = sorted(
        enumerate(zip(modes, free_vectors)),
        key=lambda item: (item[1][0].load_factor, item[0]))
    modes = [
        TrussBucklingMode(
            mode_index=new_index,
            load_factor=mode.load_factor,
            relative_residual=mode.relative_residual,
            displacements=mode.displacements,
        )
        for new_index, (_, (mode, _)) in enumerate(paired, 1)
    ]
    free_vectors = [vec for _, (_, vec) in paired]

    # K-orthogonality error of distinct modes.
    K_products = [
        _matvec(K, phi, "free stiffness product") for phi in free_vectors]
    quadratic = [
        _dot(phi, product, "stiffness energy")
        for phi, product in zip(free_vectors, K_products)]
    for mode_number, value in enumerate(quadratic, 1):
        if not math.isfinite(value) or value <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} is not positive definite in energy")
    max_orthogonality_error = 0.0
    for i in range(len(free_vectors)):
        for j in range(i + 1, len(free_vectors)):
            cross = _dot(
                free_vectors[j], K_products[i], "K-orthogonality")
            denominator = math.sqrt(quadratic[i]) * math.sqrt(quadratic[j])
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise SolveFailed(
                    "K-orthogonality denominator is invalid")
            error = abs(cross) / denominator
            if not math.isfinite(error):
                raise SolveFailed("K-orthogonality error is not finite")
            if error > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    "mode K-orthogonality error exceeds the limit")
            if error > max_orthogonality_error:
                max_orthogonality_error = error

    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    if (not math.isfinite(max_relative_residual)
            or max_relative_residual > _BUCKLING_RESIDUAL_LIMIT):
        raise SolveFailed(
            "max relative residual exceeds the residual limit")
    return TrussBucklingResult(
        dimension=dim,
        modes=tuple(modes),
        prebuckling=static,
        n_nodes=n_nodes,
        n_members=len(records),
        n_free_dofs=n_free,
        n_requested_modes=n_modes,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )


def solve_truss_buckling_2d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        nodal_forces=None,
        n_modes=4,
        tol=1e-10,
        max_sweeps=60) -> TrussBucklingResult:
    """Solve the linear buckling eigenproblem of a 2D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`catory.truss.TrussMember`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"`` or integers ``0, 1``.
    Returns the first ``n_modes`` positive load factors sorted by increasing
    value.  At most :data:`DENSE_DOF_LIMIT` free DOFs are accepted.
    """
    return _solve_truss_buckling(
        nodes,
        members,
        fixed_dofs,
        nodal_forces=nodal_forces,
        n_modes=n_modes,
        tol=tol,
        max_sweeps=max_sweeps,
        dim=2,
    )


def solve_truss_buckling_3d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        nodal_forces=None,
        n_modes=4,
        tol=1e-10,
        max_sweeps=60) -> TrussBucklingResult:
    """Solve the linear buckling eigenproblem of a 3D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`catory.truss.TrussMember`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"z"`` or integers
    ``0, 1, 2``.  Returns the first ``n_modes`` positive load factors sorted
    by increasing value.  At most :data:`DENSE_DOF_LIMIT` free DOFs are
    accepted.
    """
    return _solve_truss_buckling(
        nodes,
        members,
        fixed_dofs,
        nodal_forces=nodal_forces,
        n_modes=n_modes,
        tol=tol,
        max_sweeps=max_sweeps,
        dim=3,
    )
