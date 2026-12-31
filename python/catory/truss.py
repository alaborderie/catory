"""Linear static 2D and 3D pin-jointed truss analysis, pure Python.

The module solves small and moderate two-dimensional trusses with two
degrees of freedom per node ``(ux, uy)`` and three-dimensional trusses with
three degrees of freedom per node ``(ux, uy, uz)``.  Each member is a straight
bar with a single axial stiffness ``EA/L`` and optional free thermal strain
``thermal_strain = alpha * delta_T``.  Element stiffness matrices are the
exact rank-one axial terms ``k * (e outer_plus e)`` with direct differences
between node coordinates, so translating a model by ``2**52`` leaves every
member length and direction unchanged.

The axial stiffness and the thermal equivalent load are assembled with
``math.frexp``/``math.ldexp`` to avoid intermediate underflow of ``E * A``.
Displacements are solved with a normalized dense Cholesky factorization of
``K_ff / k_scale``, one iterative-refinement pass, and a scaled residual check.
Internal axial forces follow ``E A (epsilon - thermal_strain)``, positive in
tension.  The solver is limited to :data:`DENSE_DOF_LIMIT` free degrees of
freedom and never modifies its inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 300
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_MIN_NORMAL = sys.float_info.min
_AXES_2D = ("x", "y")
_AXES_3D = ("x", "y", "z")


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
    values = tuple(values)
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
    return _number(value, label)


@dataclass(frozen=True)
class TrussMember:
    """One straight pin-jointed bar from ``node_i`` to ``node_j``.

    ``thermal_strain`` is the free axial strain ``alpha * delta_T``; the
    mechanical axial strain is the total axial strain minus this value.
    """

    node_i: int
    node_j: int
    young_Pa: float
    area_m2: float
    thermal_strain: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "node_i", _integer(self.node_i, "node_i"))
        object.__setattr__(self, "node_j", _integer(self.node_j, "node_j"))
        object.__setattr__(
            self, "young_Pa", _positive(self.young_Pa, "young_Pa"))
        object.__setattr__(
            self, "area_m2", _positive(self.area_m2, "area_m2"))
        object.__setattr__(
            self, "thermal_strain", _number(self.thermal_strain, "thermal_strain"))

    def to_dict(self):
        return {
            "node_i": self.node_i,
            "node_j": self.node_j,
            "young_Pa": self.young_Pa,
            "area_m2": self.area_m2,
            "thermal_strain": self.thermal_strain,
        }


@dataclass(frozen=True)
class TrussElementResult:
    """Exact axial state of one truss element.

    ``axial_strain`` is the total geometric axial strain and
    ``axial_force_N = E A (axial_strain - thermal_strain)`` is positive in
    tension.
    """

    element: int
    length_m: float
    axial_force_N: float
    axial_stress_Pa: float
    axial_strain: float

    def __post_init__(self):
        object.__setattr__(self, "element", _integer(self.element, "element"))
        object.__setattr__(self, "length_m", _positive(self.length_m, "length_m"))
        for name in ("axial_force_N", "axial_stress_Pa", "axial_strain"):
            object.__setattr__(
                self, name, _finite_result(getattr(self, name), name))

    def to_dict(self):
        return {
            "element": self.element,
            "length_m": self.length_m,
            "axial_force_N": self.axial_force_N,
            "axial_stress_Pa": self.axial_stress_Pa,
            "axial_strain": self.axial_strain,
        }


@dataclass(frozen=True)
class TrussResult:
    """Result of a linear static 2D or 3D pin-jointed truss analysis."""

    dim: int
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
        dim = _integer(self.dim, "dim")
        if dim not in (2, 3):
            raise ModelError("dim must be 2 or 3")
        if isinstance(self.displacements, (str, bytes, bytearray)):
            raise ModelError("displacements must be a sequence of rows")
        if isinstance(self.reactions, (str, bytes, bytearray)):
            raise ModelError("reactions must be a sequence of rows")
        try:
            raw_displacements = tuple(self.displacements)
            raw_reactions = tuple(self.reactions)
        except TypeError:
            raise ModelError(
                "displacements and reactions must be sequences of rows") from None
        displacements = tuple(
            tuple(_finite_result(value, "displacement") for value in row)
            for row in raw_displacements)
        reactions = tuple(
            tuple(_finite_result(value, "reaction") for value in row)
            for row in raw_reactions)
        for row in displacements:
            if len(row) != dim:
                raise ModelError(
                    f"displacement rows must have {dim} components")
        for row in reactions:
            if len(row) != dim:
                raise ModelError(f"reaction rows must have {dim} components")
        if isinstance(self.element_forces, (str, bytes, bytearray)):
            raise ModelError("element_forces must be a sequence")
        try:
            element_forces = tuple(self.element_forces)
        except TypeError:
            raise ModelError("element_forces must be a sequence") from None
        for force in element_forces:
            if not isinstance(force, TrussElementResult):
                raise ModelError(
                    "element_forces must contain TrussElementResult")
        residual = _number(self.relative_residual, "relative_residual")
        equilibrium = _number(self.equilibrium_N, "equilibrium_N")
        moment = _number(
            self.moment_equilibrium_N_m, "moment_equilibrium_N_m")
        if residual < 0.0 or equilibrium < 0.0 or moment < 0.0:
            raise ModelError("result residual quantities must be non-negative")
        n_nodes = _integer(self.n_nodes, "n_nodes")
        n_elements = _integer(self.n_elements, "n_elements")
        n_free_dofs = _integer(self.n_free_dofs, "n_free_dofs")
        object.__setattr__(self, "dim", dim)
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
            "dim": self.dim,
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


def _axes(dim):
    return _AXES_2D if dim == 2 else _AXES_3D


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


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(f"{label} entries must be (node, axis) pairs")
    raw_node, raw_axis = entry
    node = _node_in_range(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis, dim)
    return (node, axis)


def _fixed_dofs_from(raw, n_nodes, dim):
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        fixed = {}
        for key, value in raw.items():
            dof = _dof_from_entry(key, n_nodes, dim, "fixed_dofs")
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
        dof = _dof_from_entry(entry, n_nodes, dim, "fixed_dofs")
        fixed[dof] = 0.0
    return fixed


def _nodal_forces_from(raw, n_nodes, dim):
    n_total = dim * n_nodes
    terms = [[] for _ in range(n_total)]
    if raw is None:
        return [0.0] * n_total
    if (isinstance(raw, (str, bytes, bytearray))
            or not isinstance(raw, Mapping)):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to values")
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, "nodal_forces")
        force = _number(value, "nodal_forces")
        terms[dim * node + axis].append(force)
    return [
        _fsum(values, "summed nodal force") if values else 0.0
        for values in terms
    ]


def _check_normal_values(fixed, nodal_forces):
    if any(value != 0.0 and abs(value) < _MIN_NORMAL
           for value in nodal_forces):
        raise SolveFailed(
            "nodal force is subnormal and cannot be resolved accurately")
    if any(value != 0.0 and abs(value) < _MIN_NORMAL
           for value in fixed.values()):
        raise SolveFailed(
            "prescribed displacement is subnormal and cannot be resolved "
            "accurately")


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
        if not isinstance(point, (tuple, list)) or len(point) != dim:
            raise ModelError(
                "nodes must be (x, y) pairs" if dim == 2
                else "nodes must be (x, y, z) triples")
        coordinates = tuple(
            _number(point[axis], "coordinate") for axis in range(dim))
        points.append(coordinates)
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of TrussMember")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError("members must be a sequence of TrussMember") from None
    if not raw_members:
        raise ModelError("the truss requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, TrussMember):
            raise ModelError(
                f"member {index} must be a TrussMember "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.node_i, n_nodes, "node_i")
        node_j = _node_in_range(member.node_j, n_nodes, "node_j")
        clean.append((index, member, node_i, node_j))
    return clean


def _element_geometry(points, node_i, node_j, element_index, dim):
    point_i = points[node_i]
    point_j = points[node_j]
    differences = [point_j[axis] - point_i[axis] for axis in range(dim)]
    if not all(math.isfinite(value) for value in differences):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    try:
        length = math.hypot(*differences)
    except (OverflowError, ValueError):
        raise ModelError(
            f"element {element_index} length overflows floating point") from None
    if not math.isfinite(length):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    if not length > 0.0:
        raise ModelError(
            f"element {element_index} has zero length (coincident nodes)")
    direction = tuple(value / length for value in differences)
    if not all(math.isfinite(value) for value in direction):
        raise ModelError(
            f"element {element_index} direction is not finite")
    return length, direction


def _scaled_stiffness(young, area, length, element_index):
    ym, ye = math.frexp(young)
    am, ae = math.frexp(area)
    lm, le = math.frexp(length)
    mantissa = (ym * am) / lm
    exponent = ye + ae - le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"element {element_index} axial stiffness overflowed f64") from None
    if not math.isfinite(out) or abs(out) < _MIN_NORMAL:
        raise SolveFailed(
            f"element {element_index} axial stiffness underflowed or "
            "overflowed f64")
    return out


def _thermal_force(young, area, strain, element_index):
    if strain == 0.0:
        return 0.0
    ym, ye = math.frexp(young)
    am, ae = math.frexp(area)
    sm, se = math.frexp(strain)
    mantissa = ym * am * sm
    exponent = ye + ae + se
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"element {element_index} thermal equivalent force overflowed f64"
        ) from None
    if not math.isfinite(out) or abs(out) < _MIN_NORMAL:
        raise SolveFailed(
            f"element {element_index} thermal equivalent force underflowed "
            "or overflowed f64")
    return out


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


def _matvec(matrix, vector, label):
    out = []
    for row in matrix:
        value = _fsum((a * b for a, b in zip(row, vector)), label)
        out.append(value)
    return out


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
    if (any(not math.isfinite(value) for value in ku)
            or any(not math.isfinite(value) for value in rhs)):
        return math.inf
    max_ku = max((abs(value) for value in ku), default=0.0)
    max_rhs = max((abs(value) for value in rhs), default=0.0)
    s = max(max_ku, max_rhs)
    if s == 0.0:
        return 0.0
    if not math.isfinite(s):
        return math.inf
    ku_scaled = [value / s for value in ku]
    rhs_scaled = [value / s for value in rhs]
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


def _moment_contributions(arm, force, dim, label):
    if dim == 2:
        ax, ay = arm
        fx, fy = force
        mz = _fsum((ax * fy, -ay * fx), label)
        return (mz,), (abs(ax * fy), abs(ay * fx))
    ax, ay, az = arm
    fx, fy, fz = force
    mx = _fsum((ay * fz, -az * fy), label)
    my = _fsum((az * fx, -ax * fz), label)
    mz = _fsum((ax * fy, -ay * fx), label)
    scale = (
        abs(ay * fz), abs(az * fy),
        abs(az * fx), abs(ax * fz),
        abs(ax * fy), abs(ay * fx),
    )
    return (mx, my, mz), scale


def _solve_truss(nodes, members, fixed_dofs, nodal_forces, dim):
    points = _validate_nodes(nodes, dim)
    n_nodes = len(points)
    clean_members = _validate_members(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, dim)
    nodal_forces_full = _nodal_forces_from(nodal_forces, n_nodes, dim)
    _check_normal_values(fixed, nodal_forces_full)

    adjacency = [set() for _ in range(n_nodes)]
    element_records = []
    for index, member, node_i, node_j in clean_members:
        length, direction = _element_geometry(
            points, node_i, node_j, index, dim)
        adjacency[node_i].add(node_j)
        adjacency[node_j].add(node_i)
        stiffness = _scaled_stiffness(
            member.young_Pa, member.area_m2, length, index)
        thermal = _thermal_force(
            member.young_Pa, member.area_m2, member.thermal_strain, index)
        dofs = [dim * node_i + axis for axis in range(dim)]
        dofs.extend(dim * node_j + axis for axis in range(dim))
        element_records.append({
            "index": index,
            "member": member,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "direction": direction,
            "stiffness": stiffness,
            "thermal_force": thermal,
            "dofs": dofs,
        })

    _connected_components(n_nodes, adjacency)

    n_total = dim * n_nodes
    free_map = [-1] * n_total
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dim):
            if (node, axis) in fixed:
                continue
            free_map[dim * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("static truss analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python truss solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    external_terms = [[nodal_forces_full[dof]] for dof in range(n_total)]
    for record in element_records:
        thermal = record["thermal_force"]
        if thermal == 0.0:
            continue
        direction = record["direction"]
        node_i = record["node_i"]
        node_j = record["node_j"]
        for axis in range(dim):
            component = thermal * direction[axis]
            external_terms[dim * node_i + axis].append(-component)
            external_terms[dim * node_j + axis].append(component)
    external = [
        _fsum(values, "assembled external load") if values else 0.0
        for values in external_terms
    ]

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
        direction = record["direction"]
        stiffness = record["stiffness"]
        for p in range(2 * dim):
            gi = local_free[p]
            if gi < 0:
                continue
            ep = direction[p % dim]
            for q in range(2 * dim):
                gj = local_free[q]
                eq = direction[q % dim]
                sign = 1.0 if (p < dim) == (q < dim) else -1.0
                value = sign * stiffness * ep * eq
                if gj >= 0:
                    add_stiffness(gi, gj, value)
                else:
                    dof = dofs[q]
                    prescribed = fixed[(dof // dim, dof % dim)]
                    if prescribed != 0.0:
                        rhs_terms[gi].append(-value * prescribed)

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    for row in range(n_free):
        for column, terms in stiffness_terms[row].items():
            stiffness[row][column] = _fsum(
                terms, "assembled free stiffness")
    stiffness = _symmetrise(stiffness, "stiffness symmetrisation")

    rhs = [0.0] * n_free
    for node in range(n_nodes):
        for axis in range(dim):
            index = free_map[dim * node + axis]
            if index < 0:
                continue
            terms = [external[dim * node + axis]]
            terms.extend(rhs_terms[index])
            rhs[index] = _fsum(terms, "free right-hand side")

    if (not all(math.isfinite(value)
                for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise SolveFailed(
            "assembled stiffness matrix or load vector has a non-finite entry")

    # Check kinematic compatibility matrix B_free rank independently of E, A.
    if len(element_records) < n_free:
        raise ModelError(
            "truss is kinematically indeterminate (mechanism): "
            f"{len(element_records)} members for {n_free} free DOFs")
    compat = []
    for record in element_records:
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
        if abs(pivot) <= 1e-10:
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

    k_scale = max((abs(stiffness[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "truss stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    stiffness_scaled = [
        [value / k_scale for value in row] for row in stiffness]
    if not all(math.isfinite(value)
               for row in stiffness_scaled for value in row):
        raise SolveFailed("normalized stiffness matrix is not finite")
    lower_scaled = _cholesky(stiffness_scaled, "truss stiffness matrix K_ff")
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

    full_u = [0.0] * n_total
    for node in range(n_nodes):
        for axis in range(dim):
            dof = dim * node + axis
            index = free_map[dof]
            if index >= 0:
                full_u[dof] = u_free[index]
            else:
                full_u[dof] = fixed[(node, axis)]
    if not all(math.isfinite(value) for value in full_u):
        raise SolveFailed("non-finite nodal displacement")

    internal_terms = [[] for _ in range(n_total)]
    element_results = []
    element_force_scales = []
    for record in element_records:
        node_i = record["node_i"]
        node_j = record["node_j"]
        direction = record["direction"]
        length = record["length"]
        stiffness = record["stiffness"]
        thermal = record["thermal_force"]
        delta = _fsum(
            ((full_u[dim * node_j + axis] - full_u[dim * node_i + axis])
             * direction[axis]
             for axis in range(dim)),
            "element axial elongation")
        strain = delta / length
        if not math.isfinite(strain):
            raise SolveFailed("element axial strain is not finite")
        net_strain = _fsum(
            (strain, -record["member"].thermal_strain),
            "element net axial strain")
        stress = record["member"].young_Pa * net_strain
        if not math.isfinite(stress):
            raise SolveFailed("element axial stress is not finite")
        if (abs(net_strain) > 1e-12 * max(abs(strain), abs(record["member"].thermal_strain), 0.0)
                and stress == 0.0):
            raise SolveFailed("non-zero element axial stress underflowed f64")
        elastic_force = stiffness * delta
        if not math.isfinite(elastic_force):
            raise SolveFailed("element elastic force is not finite")
        axial_force = _fsum(
            (elastic_force, -thermal), "element axial force")
        if (abs(net_strain) > 1e-12 * max(abs(strain), abs(record["member"].thermal_strain), 0.0)
                and axial_force == 0.0):
            raise SolveFailed("non-zero element axial force underflowed f64")
        element_force_scales.append((node_i, node_j, max(abs(elastic_force), abs(thermal))))
        element_results.append(TrussElementResult(
            element=record["index"],
            length_m=length,
            axial_force_N=axial_force,
            axial_stress_Pa=stress,
            axial_strain=strain,
        ))
        for axis in range(dim):
            internal_terms[dim * node_i + axis].append(
                -axial_force * direction[axis])
            internal_terms[dim * node_j + axis].append(
                axial_force * direction[axis])

    internal = [
        _fsum(values, "assembled internal nodal force") if values else 0.0
        for values in internal_terms
    ]

    reactions = []
    for node in range(n_nodes):
        row = []
        for axis in range(dim):
            dof = dim * node + axis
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
        tuple(full_u[dim * node + axis] for axis in range(dim))
        for node in range(n_nodes)
    )

    # Global equilibrium about points[0]: nodal loads plus reactions.
    force_terms = [[] for _ in range(dim)]
    moment_terms = [[] for _ in range(1 if dim == 2 else 3)]
    force_scale_terms = []
    moment_scale_terms = []
    reference = points[0]
    for node, point in enumerate(points):
        arm = tuple(point[axis] - reference[axis] for axis in range(dim))
        if not all(math.isfinite(value) for value in arm):
            raise SolveFailed("recentered moment arm overflowed f64")
        nodal_force = tuple(
            nodal_forces_full[dim * node + axis] for axis in range(dim))
        reaction = reactions[node]
        for axis in range(dim):
            force_terms[axis].extend((nodal_force[axis], reaction[axis]))
            force_scale_terms.extend(
                (abs(nodal_force[axis]), abs(reaction[axis])))
        nodal_moments, nodal_scale = _moment_contributions(
            arm, nodal_force, dim, "nodal load moment about reference")
        reaction_moments, reaction_scale = _moment_contributions(
            arm, reaction, dim, "reaction moment about reference")
        for component in range(len(moment_terms)):
            moment_terms[component].extend(
                (nodal_moments[component], reaction_moments[component]))
        moment_scale_terms.extend(nodal_scale)
        moment_scale_terms.extend(reaction_scale)
    for node_i, node_j, elem_scale in element_force_scales:
        if elem_scale > 0.0:
            force_scale_terms.append(elem_scale)
            for node in (node_i, node_j):
                arm = tuple(points[node][axis] - reference[axis] for axis in range(dim))
                arm_max = max((abs(v) for v in arm), default=0.0)
                if arm_max > 0.0:
                    moment_scale_terms.append(arm_max * elem_scale)

    force_labels = ("Fx", "Fy", "Fz")[:dim]
    moment_labels = ("Mz",) if dim == 2 else ("Mx", "My", "Mz")
    force_sums = [
        _fsum(force_terms[axis], f"global {force_labels[axis]} equilibrium")
        for axis in range(dim)
    ]
    moment_sums = [
        _fsum(moment_terms[component],
              f"global {moment_labels[component]} equilibrium")
        for component in range(len(moment_terms))
    ]
    force_scale = _fsum(force_scale_terms, "global force scale")
    moment_scale = _fsum(moment_scale_terms, "global moment scale")
    force_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
    moment_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)
    if (any(abs(value) > force_tolerance for value in force_sums)
            or any(abs(value) > moment_tolerance for value in moment_sums)):
        raise SolveFailed("global equilibrium check failed")
    equilibrium_N = _hypot(force_sums, "global force equilibrium")
    if dim == 2:
        moment_equilibrium = abs(moment_sums[0])
    else:
        moment_equilibrium = _hypot(
            moment_sums, "global moment equilibrium")
    if not math.isfinite(moment_equilibrium):
        raise SolveFailed("global moment equilibrium is not finite")

    return TrussResult(
        dim=dim,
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


def solve_truss_2d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        nodal_forces=None,
) -> TrussResult:
    """Solve a linear static 2D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`TrussMember`.  ``fixed_dofs`` accepts
    either a mapping ``{(node, axis): value}`` for supports and non-zero
    prescribed displacements, or an iterable of ``(node, axis)`` pairs for
    homogeneous supports.  Axes are ``"x"``, ``"y"`` (or ``0, 1``).
    ``nodal_forces`` maps ``(node, axis)`` to a global force in N.  At most
    :data:`DENSE_DOF_LIMIT` free DOFs are accepted.
    """
    return _solve_truss(nodes, members, fixed_dofs, nodal_forces, 2)


def solve_truss_3d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        nodal_forces=None,
) -> TrussResult:
    """Solve a linear static 3D pin-jointed truss.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`TrussMember`.  ``fixed_dofs`` accepts
    either a mapping ``{(node, axis): value}`` for supports and non-zero
    prescribed displacements, or an iterable of ``(node, axis)`` pairs for
    homogeneous supports.  Axes are ``"x"``, ``"y"``, ``"z"`` (or ``0, 1,
    2``).  ``nodal_forces`` maps ``(node, axis)`` to a global force in N.  At
    most :data:`DENSE_DOF_LIMIT` free DOFs are accepted.
    """
    return _solve_truss(nodes, members, fixed_dofs, nodal_forces, 3)
