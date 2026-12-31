"""Three-dimensional Euler-Bernoulli frames and beam-columns, pure Python.

The module is a self-contained dense solver for small and moderate 3D
rigid-jointed frames built from straight prismatic members.  Every node has
six global degrees of freedom::

    (ux, uy, uz, rx, ry, rz)

with translations in metres and right-handed rotations in radians.  The
element has twelve local degrees of freedom, ordered as::

    (u_i, v_i, w_i, rx_i, ry_i, rz_i, u_j, v_j, w_j, rx_j, ry_j, rz_j)

Local axes
----------
For a member from ``p_i`` to ``p_j`` (centred as ``p_j - p_i`` before
normalisation), the direct orthonormal local frame is built as::

    e_x = (p_j - p_i) / L
    e_y = normalize(ref_up x e_x)
    e_z = e_x x e_y

``ref_up`` must be non-zero and not collinear with ``e_x``; it indicates the
approximate direction of ``+e_z`` (and defaults to global ``+z``).  The frame
is right-handed, ``det([e_x, e_y, e_z]) = +1``.  Local displacements and
rotations are obtained from global ones with ``u_loc = R u_glob`` where the
rows of ``R`` are ``e_x``, ``e_y`` and ``e_z``; the global element stiffness is
``T^T K_loc T`` with ``T = blockdiag(R, R, R, R)``.

Element formulation
-------------------
The local Euler-Bernoulli stiffness combines:

* axial elasticity ``EA / L`` along ``e_x``;
* Saint-Venant torsion ``GJ / L`` about ``e_x`` (``G = shear_Pa``);
* bending in the ``(e_x, e_y)`` plane governed by ``iz_m4``, with rotations
  ``rz`` about ``e_z`` and slope ``dv/dx = +theta_z``;
* bending in the ``(e_x, e_z)`` plane governed by ``iy_m4``, with rotations
  ``ry`` about ``e_y`` and slope ``dw/dx = -theta_y`` because a right-handed
  rotation about ``+y`` rotates ``+x`` toward ``-z``.

Uniform local distributed loads ``(q_x, q_y, q_z)`` are converted to their
exact consistent nodal forces and moments::

    f_eq = (q_x L/2, q_y L/2, q_z L/2, ...,
            q_x L/2, q_y L/2, q_z L/2, ...)
    Mz_i = + q_y L^2 / 12,  Mz_j = - q_y L^2 / 12
    My_i = - q_z L^2 / 12,  My_j = + q_z L^2 / 12

The local end force vector reported for each member is exactly
``f_int_loc = K_loc u_loc - f_eq_loc``; its six components are
``(N, V_y, V_z, T, M_y, M_z)`` at each end.

Numerical method
----------------
Assembly, scaled Cholesky factorisation, one iterative refinement pass and
global six-component equilibrium checking use only the Python standard
library.  The dense solver is deliberately limited to 300 free DOFs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from . import _check
from .errors import ModelError, SolveFailed

DENSE_DOF_LIMIT = 300
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_AXIS_NAMES = ("x", "y", "z", "rx", "ry", "rz")


@dataclass(frozen=True)
class FrameMember3D:
    """A straight prismatic 3D Euler-Bernoulli frame member.

    ``iy_m4`` governs bending in the local ``(e_x, e_z)`` plane (rotation
    about ``e_y``), while ``iz_m4`` governs bending in the local
    ``(e_x, e_y)`` plane (rotation about ``e_z``).
    """

    node_i: int
    node_j: int
    young_Pa: float
    shear_Pa: float
    area_m2: float
    iy_m4: float
    iz_m4: float
    j_torsion_m4: float
    ref_up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    distributed_x_N_m: float = 0.0
    distributed_y_N_m: float = 0.0
    distributed_z_N_m: float = 0.0


@dataclass(frozen=True)
class FrameElementResult3D:
    """Local end forces of one member.

    ``forces_i`` and ``forces_j`` are six-component tuples
    ``(N, V_y, V_z, T, M_y, M_z)`` in the member local frame.
    """

    element: int
    length_m: float
    forces_i: tuple[float, float, float, float, float, float]
    forces_j: tuple[float, float, float, float, float, float]

    def to_dict(self):
        return {
            "element": self.element,
            "length_m": self.length_m,
            "forces_i": list(self.forces_i),
            "forces_j": list(self.forces_j),
        }


@dataclass(frozen=True)
class FrameResult3D:
    """Result of a linear static 3D frame analysis."""

    displacements: tuple[tuple[float, ...], ...]
    reactions: tuple[tuple[float, ...], ...]
    element_forces: tuple[FrameElementResult3D, ...]
    relative_residual: float
    equilibrium_N: float
    moment_equilibrium_N_m: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_result_arrays(self)
        return {
            "displacements": [list(row) for row in self.displacements],
            "reactions": [list(row) for row in self.reactions],
            "element_forces": [
                element.to_dict() for element in self.element_forces],
            "relative_residual": self.relative_residual,
            "equilibrium_N": self.equilibrium_N,
            "moment_equilibrium_N_m": self.moment_equilibrium_N_m,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _validate_forces_tuple(forces, label):
    if not isinstance(forces, (tuple, list)) or len(forces) != 6:
        raise ModelError(f"invalid {label} storage")
    if any(not _finite(value) for value in forces):
        raise ModelError(f"non-finite {label} value")


def _validate_result_arrays(result):
    if type(result.n_nodes) is not int or result.n_nodes < 0:
        raise ModelError("n_nodes must be a non-negative integer")
    if type(result.n_elements) is not int or result.n_elements < 0:
        raise ModelError("n_elements must be a non-negative integer")
    if type(result.n_free_dofs) is not int or result.n_free_dofs < 0:
        raise ModelError("n_free_dofs must be a non-negative integer")
    for name in ("relative_residual", "equilibrium_N",
                 "moment_equilibrium_N_m"):
        if not _finite(getattr(result, name)):
            raise ModelError(f"non-finite {name} in frame result")
    for name, rows in (("displacements", result.displacements),
                       ("reactions", result.reactions)):
        if not isinstance(rows, (tuple, list)):
            raise ModelError(f"invalid {name} storage")
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 6:
                raise ModelError(f"invalid {name} row")
            if any(not _finite(value) for value in row):
                raise ModelError(f"non-finite {name} value")
    if len(result.displacements) != result.n_nodes:
        raise ModelError("displacements length does not match n_nodes")
    if len(result.reactions) != result.n_nodes:
        raise ModelError("reactions length does not match n_nodes")
    if not isinstance(result.element_forces, (tuple, list)):
        raise ModelError("invalid element_forces storage")
    if len(result.element_forces) != result.n_elements:
        raise ModelError("element_forces length does not match n_elements")
    for element in result.element_forces:
        if not isinstance(element, FrameElementResult3D):
            raise ModelError("invalid element result in element_forces")
        if type(element.element) is not int or element.element < 0:
            raise ModelError("element index must be a non-negative integer")
        if not _finite(element.length_m) or not element.length_m > 0.0:
            raise ModelError("non-positive or non-finite member length")
        _validate_forces_tuple(element.forces_i, "forces_i")
        _validate_forces_tuple(element.forces_j, "forces_j")


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        try:
            return _AXIS_NAMES.index(raw_axis)
        except ValueError:
            raise ModelError(
                "axis must be 'x', 'y', 'z', 'rx', 'ry' or 'rz'") from None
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
        raise ModelError("axis must be 'x', 'y', 'z', 'rx', 'ry' or 'rz'")
    return int(axis)


def _dof_from_entry(entry, n_nodes, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _check.index(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis)
    return (node, axis)


def _fixed_dofs_from(fixed_dofs, n_nodes):
    """Normalise prescribed displacements/rotations from mapping or sequence."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping of (node, axis) to prescribed "
            "value or an iterable of (node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            dof = _dof_from_entry(key, n_nodes, "fixed_dofs")
            prescribed = _check.number(value, "fixed displacement")
            entries.append((dof, prescribed))
    else:
        try:
            items = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping of (node, axis) to prescribed "
                "value or an iterable of (node, axis) pairs") from None
        entries = [(_dof_from_entry(item, n_nodes, "fixed_dofs"), 0.0)
                   for item in items]
    fixed = {}
    for dof, value in entries:
        fixed[dof] = value
    return fixed


def _sum_terms(terms, message):
    """Protected math.fsum followed by a finiteness check."""
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(message) from None
    if not math.isfinite(value):
        raise SolveFailed(message)
    return value


def _nodal_forces(raw_forces, n_nodes):
    total = 6 * n_nodes
    if raw_forces is None:
        return [0.0] * total
    if (isinstance(raw_forces, (str, bytes, bytearray))
            or not isinstance(raw_forces, Mapping)):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values "
            "or None")
    terms = {}
    for key, value in raw_forces.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        force = _check.number(value, "nodal_forces")
        terms.setdefault(dof, []).append(force)
    forces = [0.0] * total
    for (node, axis), values in terms.items():
        forces[6 * node + axis] = _sum_terms(
            values,
            "summed nodal force outside the finite floating-point range")
    return forces


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a, b):
    return _sum_terms(
        (a[0] * b[0], a[1] * b[1], a[2] * b[2]),
        "local axis computation overflowed f64")


def _vector_norm(vector):
    try:
        return math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf


def _member_ref_up(raw, index):
    if (isinstance(raw, (str, bytes, bytearray))
            or not isinstance(raw, (tuple, list)) or len(raw) != 3):
        raise ModelError(
            f"member {index} ref_up must be a 3-component vector")
    ref_up = tuple(_check.number(value, "ref_up") for value in raw)
    norm = _vector_norm(ref_up)
    if not math.isfinite(norm) or not norm > 0.0:
        raise ModelError(
            f"member {index} ref_up must be non-zero and finite")
    unit = tuple(value / norm for value in ref_up)
    if not all(math.isfinite(value) for value in unit):
        raise ModelError(f"member {index} ref_up is not normalisable")
    return unit


def _member_local_frame(start, end, index, ref_up):
    """Local orthonormal direct frame ``(R, length)`` with rows ex, ey, ez."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dz = end[2] - start[2]
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise ModelError(
            f"member {index} has a non-finite or overflowing edge vector")
    length = _vector_norm((dx, dy, dz))
    if not math.isfinite(length) or not length > 0.0:
        raise ModelError(
            f"member {index} has zero or non-finite length")
    ex = (dx / length, dy / length, dz / length)
    if not all(math.isfinite(value) for value in ex):
        raise ModelError(f"member {index} has a non-normalisable direction")

    cross_ref = _cross(ref_up, ex)
    cross_norm = _vector_norm(cross_ref)
    if not math.isfinite(cross_norm) or cross_norm <= 1e-12:
        raise ModelError(
            f"member {index} ref_up is zero or collinear with the member axis")
    ey_raw = tuple(value / cross_norm for value in cross_ref)
    proj = _dot3(ey_raw, ex)
    ey_orth = (
        ey_raw[0] - proj * ex[0],
        ey_raw[1] - proj * ex[1],
        ey_raw[2] - proj * ex[2],
    )
    ey_norm = _vector_norm(ey_orth)
    if not math.isfinite(ey_norm) or not ey_norm > 0.0:
        raise ModelError(
            f"member {index} ref_up is zero or collinear with the member axis")
    ey = tuple(value / ey_norm for value in ey_orth)
    ez_raw = _cross(ex, ey)
    ez_norm = _vector_norm(ez_raw)
    if not math.isfinite(ez_norm) or not ez_norm > 0.0:
        raise ModelError(f"member {index} local frame is degenerate")
    ez = tuple(value / ez_norm for value in ez_raw)
    if not all(math.isfinite(value)
               for value in ey + ez):
        raise ModelError(f"member {index} local frame is not finite")
    R = (ex, ey, ez)
    for r_i in range(3):
        for r_j in range(3):
            target = 1.0 if r_i == r_j else 0.0
            if abs(_dot3(R[r_i], R[r_j]) - target) > 1e-12:
                raise ModelError(
                    f"member {index} local frame failed orthonormality check")
    det = _dot3(ex, _cross(ey, ez))
    if not math.isfinite(det) or det <= 0.0 or abs(det - 1.0) > 1e-12:
        raise ModelError(
            f"member {index} local frame is not right-handed (det != +1)")
    return R, length


def _scaled_stiffness_term(coeff, modulus, prop, length, power, index):
    cm, ce = math.frexp(coeff)
    mm, me = math.frexp(modulus)
    pm, pe = math.frexp(prop)
    lm, le = math.frexp(length)
    mantissa = (cm * mm * pm) / (lm ** power)
    exponent = ce + me + pe - power * le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"member {index} stiffness calculation overflowed f64") from None
    if not math.isfinite(out) or out == 0.0:
        raise SolveFailed(
            f"member {index} stiffness calculation underflowed or overflowed f64")
    return out


def _member_local_stiffness(young, shear, area, iy, iz, jtorsion, length,
                            index):
    """Exact 12x12 local Euler-Bernoulli stiffness matrix."""
    k_axial = _scaled_stiffness_term(1.0, young, area, length, 1, index)
    k_torsion = _scaled_stiffness_term(1.0, shear, jtorsion, length, 1, index)
    az = _scaled_stiffness_term(12.0, young, iz, length, 3, index)
    bz = _scaled_stiffness_term(6.0, young, iz, length, 2, index)
    cz = _scaled_stiffness_term(4.0, young, iz, length, 1, index)
    dz = _scaled_stiffness_term(2.0, young, iz, length, 1, index)
    ay = _scaled_stiffness_term(12.0, young, iy, length, 3, index)
    by = _scaled_stiffness_term(6.0, young, iy, length, 2, index)
    cy = _scaled_stiffness_term(4.0, young, iy, length, 1, index)
    dy = _scaled_stiffness_term(2.0, young, iy, length, 1, index)
    K = [[0.0] * 12 for _ in range(12)]

    def put(i, j, value):
        K[i][j] = value
        K[j][i] = value

    # Axial along ex and torsion about ex.
    put(0, 0, k_axial)
    put(0, 6, -k_axial)
    put(6, 6, k_axial)
    put(3, 3, k_torsion)
    put(3, 9, -k_torsion)
    put(9, 9, k_torsion)
    # Bending in the local xy plane: DOFs (v_i, rz_i, v_j, rz_j).
    put(1, 1, az)
    put(1, 5, bz)
    put(1, 7, -az)
    put(1, 11, bz)
    put(5, 5, cz)
    put(5, 7, -bz)
    put(5, 11, dz)
    put(7, 7, az)
    put(7, 11, -bz)
    put(11, 11, cz)
    # Bending in the local xz plane: DOFs (w_i, ry_i, w_j, ry_j), with
    # dw/dx = -ry so the coupling signs oppose those of the xy plane.
    put(2, 2, ay)
    put(2, 4, -by)
    put(2, 8, -ay)
    put(2, 10, -by)
    put(4, 4, cy)
    put(4, 8, by)
    put(4, 10, dy)
    put(8, 8, ay)
    put(8, 10, by)
    put(10, 10, cy)
    return K


def _scaled_load_term(q, length, power, divisor, index):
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
        raise SolveFailed(
            f"member {index} distributed load calculation overflowed f64"
        ) from None
    if not math.isfinite(out) or out == 0.0:
        raise SolveFailed(
            f"member {index} distributed load underflowed or overflowed f64")
    return out


def _member_equivalent_loads(qx, qy, qz, length, index):
    """Exact consistent nodal load vector for uniform local distributed loads."""
    fx = _scaled_load_term(qx, length, 1, 2.0, index)
    fy = _scaled_load_term(qy, length, 1, 2.0, index)
    fz = _scaled_load_term(qz, length, 1, 2.0, index)
    mz = _scaled_load_term(qy, length, 2, 12.0, index)
    my = _scaled_load_term(qz, length, 2, 12.0, index)
    return [
        fx, fy, fz, 0.0, -my, mz,
        fx, fy, fz, 0.0, my, -mz,
    ]


def _transform_stiffness(K_loc, R, index):
    """Return the 12x12 global stiffness T^T K_loc T."""
    G = [[0.0] * 12 for _ in range(12)]
    for block_i in range(4):
        for block_j in range(4):
            for p in range(3):
                for q in range(3):
                    value = _sum_terms(
                        (R[r][p] * K_loc[3 * block_i + r][3 * block_j + s]
                         * R[s][q]
                         for r in range(3) for s in range(3)),
                        f"member {index} stiffness transformation overflowed")
                    G[3 * block_i + p][3 * block_j + q] = value
    for i in range(12):
        for j in range(i):
            average = 0.5 * (G[i][j] + G[j][i])
            if not math.isfinite(average):
                raise SolveFailed(
                    f"member {index} stiffness transformation overflowed")
            G[i][j] = average
            G[j][i] = average
    return G


def _transform_node_vector(vector, R, index, label):
    """Apply the block-diagonal local rotation T to a 12-vector."""
    out = [0.0] * 12
    for block in range(4):
        for p in range(3):
            out[3 * block + p] = _sum_terms(
                (R[p][r] * vector[3 * block + r] for r in range(3)),
                f"member {index} {label} transformation overflowed")
    return out


def _transform_node_vector_transpose(vector, R, index, label):
    """Apply T^T to a 12-vector."""
    out = [0.0] * 12
    for block in range(4):
        for p in range(3):
            out[3 * block + p] = _sum_terms(
                (R[r][p] * vector[3 * block + r] for r in range(3)),
                f"member {index} {label} transformation overflowed")
    return out


def _validate_nodes(raw_nodes):
    if isinstance(raw_nodes, (str, bytes, bytearray)):
        raise ModelError(
            f"nodes must be an iterable of 3D coordinates "
            f"({type(raw_nodes).__name__})")
    try:
        items = list(raw_nodes)
    except TypeError:
        raise ModelError(
            f"nodes must be an iterable of 3D coordinates "
            f"({type(raw_nodes).__name__})") from None
    if not items:
        raise ModelError("the frame has no node")
    points = []
    for index, point in enumerate(items):
        if (isinstance(point, (str, bytes, bytearray))
                or not isinstance(point, (tuple, list)) or len(point) != 3):
            raise ModelError(
                f"node {index} must be a 3D coordinate triple")
        points.append((
            _check.number(point[0], "coordinate"),
            _check.number(point[1], "coordinate"),
            _check.number(point[2], "coordinate"),
        ))
    return points


def _validate_members(raw_members, points):
    if isinstance(raw_members, (str, bytes, bytearray)):
        raise ModelError(
            f"members must be an iterable of FrameMember3D "
            f"({type(raw_members).__name__})")
    try:
        items = list(raw_members)
    except TypeError:
        raise ModelError(
            f"members must be an iterable of FrameMember3D "
            f"({type(raw_members).__name__})") from None
    if not items:
        raise ModelError("the frame has no member")
    n_nodes = len(points)
    minimum_normal = sys.float_info.min
    records = []
    for index, member in enumerate(items):
        if not isinstance(member, FrameMember3D):
            raise ModelError(
                f"member {index} must be a FrameMember3D "
                f"({type(member).__name__})")
        node_i = _check.index(member.node_i, n_nodes, "node_i")
        node_j = _check.index(member.node_j, n_nodes, "node_j")
        if node_i == node_j:
            raise ModelError(f"member {index} connects a node to itself")
        young = _check.number(member.young_Pa, "young_Pa")
        shear = _check.number(member.shear_Pa, "shear_Pa")
        area = _check.number(member.area_m2, "area_m2")
        iy = _check.number(member.iy_m4, "iy_m4")
        iz = _check.number(member.iz_m4, "iz_m4")
        jtorsion = _check.number(member.j_torsion_m4, "j_torsion_m4")
        for name, value in (
                ("young_Pa", young), ("shear_Pa", shear),
                ("area_m2", area), ("iy_m4", iy), ("iz_m4", iz),
                ("j_torsion_m4", jtorsion)):
            if not value > 0.0:
                raise ModelError(
                    f"member {index} {name} must be greater than zero")
        ref_up = _member_ref_up(member.ref_up, index)
        qx = _check.number(member.distributed_x_N_m, "distributed_x_N_m")
        qy = _check.number(member.distributed_y_N_m, "distributed_y_N_m")
        qz = _check.number(member.distributed_z_N_m, "distributed_z_N_m")
        if any(value != 0.0 and abs(value) < minimum_normal
               for value in (qx, qy, qz)):
            raise SolveFailed(
                f"member {index} distributed load is subnormal and cannot "
                "be resolved accurately")
        R, length = _member_local_frame(
            points[node_i], points[node_j], index, ref_up)
        K_loc = _member_local_stiffness(
            young, shear, area, iy, iz, jtorsion, length, index)
        K_glob = _transform_stiffness(K_loc, R, index)
        f_eq_loc = _member_equivalent_loads(qx, qy, qz, length, index)
        f_eq_glob = _transform_node_vector_transpose(
            f_eq_loc, R, index, "distributed load")
        records.append({
            "index": index,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "R": R,
            "K_loc": K_loc,
            "K_glob": K_glob,
            "f_eq_loc": f_eq_loc,
            "f_eq_glob": f_eq_glob,
        })
    return records


def _check_rigid_body_constraints(points, records, fixed):
    """Verify every connected component suppresses all 6 3D rigid modes."""
    n_nodes = len(points)
    adj = [set() for _ in range(n_nodes)]
    for record in records:
        i = record["node_i"]
        j = record["node_j"]
        adj[i].add(j)
        adj[j].add(i)
    for node in range(n_nodes):
        if not adj[node]:
            raise ModelError(
                f"isolated node {node} is not connected to any frame member")
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adj[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        try:
            centroid = [
                _sum_terms(
                    (points[node][axis] for node in component),
                    "connected component centroid overflowed f64")
                / len(component)
                for axis in range(3)
            ]
        except (OverflowError, ValueError):
            raise ModelError(
                "connected component has non-finite centroid coordinates"
            ) from None
        if not all(math.isfinite(value) for value in centroid):
            raise ModelError(
                "connected component has non-finite centroid coordinates")
        scale = 0.0
        for node in component:
            for axis in range(3):
                offset = points[node][axis] - centroid[axis]
                if not math.isfinite(offset):
                    raise ModelError(
                        "connected component has non-finite coordinates")
                scale = max(scale, abs(offset))
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError(
                "connected component has degenerate coordinates")

        rows = []
        for node in component:
            rx = (points[node][0] - centroid[0]) / scale
            ry = (points[node][1] - centroid[1]) / scale
            rz = (points[node][2] - centroid[2]) / scale
            for axis in range(6):
                if (node, axis) not in fixed:
                    continue
                if axis == 0:
                    rows.append([1.0, 0.0, 0.0, 0.0, rz, -ry])
                elif axis == 1:
                    rows.append([0.0, 1.0, 0.0, -rz, 0.0, rx])
                elif axis == 2:
                    rows.append([0.0, 0.0, 1.0, ry, -rx, 0.0])
                elif axis == 3:
                    rows.append([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
                elif axis == 4:
                    rows.append([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
                else:
                    rows.append([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        if len(rows) < 6:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(6):
            pivot_row = max(
                range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= 1e-10:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_p = 1.0 / pivot
            prow = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_p
                if factor != 0.0:
                    for c in range(col, 6):
                        rows[r][c] -= factor * prow[c]
            rank += 1
            if rank == 6:
                break
        if rank < 6:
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
                raise SolveFailed(
                    f"{label} factorisation overflowed f64")
            if i == j:
                if not value > 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); a mechanism or unconstrained "
                        "rigid-body mode is present, check fixed_dofs")
                lower_i[j] = math.sqrt(value)
            else:
                lowered = value / lower_j[j]
                if not math.isfinite(lowered):
                    raise SolveFailed(
                        f"{label} factorisation overflowed f64")
                lower_i[j] = lowered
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
            raise SolveFailed("Cholesky forward solve overflowed f64")
        result[i] = value / row[i]
    return result


def _solve_upper_transpose(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, n):
            value -= lower[k][i] * result[k]
        if not math.isfinite(value):
            raise SolveFailed("Cholesky back substitution overflowed f64")
        result[i] = value / lower[i][i]
    return result


def _solve_cholesky(lower, vector):
    result = _solve_upper_transpose(lower, _solve_lower(lower, vector))
    if not all(math.isfinite(value) for value in result):
        raise SolveFailed("non-finite Cholesky solution")
    return result


def _matvec(matrix, vector):
    out = []
    for row in matrix:
        out.append(_sum_terms(
            (a * b for a, b in zip(row, vector)),
            "matrix-vector product overflowed f64"))
    return out


def _norm(vector):
    if not vector:
        return 0.0
    value = _vector_norm(vector)
    if not math.isfinite(value):
        return math.inf
    return value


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
    ku_s = [value / s for value in ku]
    rhs_s = [value / s for value in rhs]
    denom = _norm(ku_s) + _norm(rhs_s)
    if denom == 0.0 or not math.isfinite(denom):
        return math.inf
    diff_norm = _norm([a - b for a, b in zip(ku_s, rhs_s)])
    if not math.isfinite(diff_norm):
        return math.inf
    return diff_norm / denom


def solve_frame_3d(
        nodes,
        members,
        fixed_dofs=(),
        nodal_forces=None,
) -> FrameResult3D:
    """Solve a linear static 3D Euler-Bernoulli frame problem.

    ``nodes`` is an iterable of 3D coordinates and ``members`` an iterable of
    :class:`FrameMember3D`.  ``fixed_dofs`` maps ``(node, axis)`` pairs to
    prescribed displacements or rotations, where ``axis`` is one of
    ``"x"``, ``"y"``, ``"z"``, ``"rx"``, ``"ry"``, ``"rz"`` or an integer
    ``0..5``; a plain iterable imposes homogeneous supports.
    ``nodal_forces`` maps ``(node, axis)`` pairs to global nodal forces or
    moments.  The dense scaled-Cholesky solver accepts at most 300 free DOFs.
    """
    points = _validate_nodes(nodes)
    n_nodes = len(points)
    records = _validate_members(members, points)
    n_elements = len(records)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)
    external_nodal = _nodal_forces(nodal_forces, n_nodes)

    minimum_normal = sys.float_info.min
    if any(value != 0.0 and abs(value) < minimum_normal
           for value in external_nodal):
        raise SolveFailed(
            "nodal force is subnormal and cannot be resolved accurately")
    if any(value != 0.0 and abs(value) < minimum_normal
           for value in fixed.values()):
        raise SolveFailed(
            "prescribed displacement is subnormal and cannot be resolved "
            "accurately")

    free_map = [-1] * (6 * n_nodes)
    free_global = []
    n_free = 0
    for node in range(n_nodes):
        for axis in range(6):
            if (node, axis) in fixed:
                continue
            free_map[6 * node + axis] = n_free
            free_global.append(6 * node + axis)
            n_free += 1
    if n_free == 0:
        raise ModelError("static frame analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python frame solver "
            f"limit of {DENSE_DOF_LIMIT} free DOFs")

    _check_rigid_body_constraints(points, records, fixed)

    k_terms = [[None] * n_free for _ in range(n_free)]
    rhs_terms = [None] * n_free
    for free_index, global_dof in enumerate(free_global):
        rhs_terms[free_index] = [external_nodal[global_dof]]
    eq_terms = [[] for _ in range(6 * n_nodes)]

    for record in records:
        index = record["index"]
        node_i = record["node_i"]
        node_j = record["node_j"]
        K_glob = record["K_glob"]
        f_eq_glob = record["f_eq_glob"]
        global_dofs = [6 * node_i + axis for axis in range(6)] + [
            6 * node_j + axis for axis in range(6)]
        local_fixed = [
            fixed.get((node_i, axis)) for axis in range(6)
        ] + [fixed.get((node_j, axis)) for axis in range(6)]
        local_free = [free_map[dof] for dof in global_dofs]
        for i in range(12):
            fi = local_free[i]
            if fi < 0:
                continue
            row_terms = k_terms[fi]
            k_i = K_glob[i]
            for j in range(12):
                gj = local_free[j]
                if gj >= 0:
                    bucket = row_terms[gj]
                    if bucket is None:
                        row_terms[gj] = [k_i[j]]
                    else:
                        bucket.append(k_i[j])
                else:
                    prescribed = local_fixed[j]
                    if prescribed is not None and prescribed != 0.0:
                        value = -k_i[j] * prescribed
                        if not math.isfinite(value):
                            raise SolveFailed(
                                f"member {index} prescribed-displacement "
                                "force overflowed f64")
                        rhs_terms[fi].append(value)
        for i in range(12):
            global_dof = global_dofs[i]
            eq_terms[global_dof].append(f_eq_glob[i])
            fi = local_free[i]
            if fi >= 0:
                rhs_terms[fi].append(f_eq_glob[i])

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    rhs = [0.0] * n_free
    for i in range(n_free):
        row_terms = k_terms[i]
        row = stiffness[i]
        for j in range(n_free):
            bucket = row_terms[j]
            if bucket is not None:
                row[j] = _sum_terms(
                    bucket, "stiffness matrix assembly overflowed f64")
        rhs[i] = _sum_terms(
            rhs_terms[i], "load vector assembly overflowed f64")
    if not all(math.isfinite(value)
               for row in stiffness for value in row):
        raise SolveFailed("assembled stiffness matrix is not finite")

    external_eq = [
        _sum_terms(terms, "distributed load assembly overflowed f64")
        if terms else 0.0
        for terms in eq_terms
    ]
    external_total = [
        _sum_terms(
            (external_nodal[dof], external_eq[dof]),
            "external nodal load assembly overflowed f64")
        for dof in range(6 * n_nodes)
    ]

    k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    try:
        stiffness_scaled = [
            [value / k_scale for value in row] for row in stiffness]
        rhs_scaled = [value / k_scale for value in rhs]
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed("stiffness scaling overflowed f64") from None
    if not all(math.isfinite(value)
               for row in stiffness_scaled for value in row):
        raise SolveFailed("scaled stiffness matrix is not finite")
    if not all(math.isfinite(value) for value in rhs_scaled):
        raise SolveFailed("scaled load vector is not finite")
    lower_scaled = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
    if min(lower_scaled[i][i] * lower_scaled[i][i]
           for i in range(n_free)) <= 1e-14:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    u_free = _solve_cholesky(lower_scaled, rhs_scaled)
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    def free_relative_residual(solution):
        ku = _matvec(stiffness, solution)
        residual_block = [
            _sum_terms((b, -a), "residual computation overflowed f64")
            for a, b in zip(ku, rhs)
        ]
        value = _scaled_relative_residual(ku, rhs)
        return value, ku, residual_block

    relative_residual, k_u, residual_vector = free_relative_residual(u_free)
    if (math.isfinite(relative_residual)
            and 1e-13 < relative_residual <= 0.1
            and all(math.isfinite(value) for value in u_free)):
        try:
            scaled_residual = [value / k_scale for value in residual_vector]
        except (OverflowError, ZeroDivisionError):
            scaled_residual = None
        if (scaled_residual is not None
                and all(math.isfinite(value) for value in scaled_residual)):
            correction = _solve_cholesky(lower_scaled, scaled_residual)
            candidate = [u + d for u, d in zip(u_free, correction)]
            if all(math.isfinite(value) for value in candidate):
                (refined_residual, refined_ku,
                 refined_vector) = free_relative_residual(candidate)
                if (math.isfinite(refined_residual)
                        and refined_residual < relative_residual):
                    u_free = candidate
                    relative_residual = refined_residual
                    k_u = refined_ku
                    residual_vector = refined_vector
    if (not math.isfinite(relative_residual)
            or relative_residual > _RESIDUAL_LIMIT):
        raise SolveFailed(
            f"relative residual {relative_residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    full_u = [0.0] * (6 * n_nodes)
    for node in range(n_nodes):
        for axis in range(6):
            dof = 6 * node + axis
            free_index = free_map[dof]
            if free_index >= 0:
                full_u[dof] = u_free[free_index]
            else:
                full_u[dof] = fixed[(node, axis)]
    if not all(math.isfinite(value) for value in full_u):
        raise SolveFailed("non-finite nodal displacement or rotation")

    internal_terms = [[] for _ in range(6 * n_nodes)]
    element_results = []
    for record in records:
        index = record["index"]
        node_i = record["node_i"]
        node_j = record["node_j"]
        R = record["R"]
        K_loc = record["K_loc"]
        f_eq_loc = record["f_eq_loc"]
        global_dofs = [6 * node_i + axis for axis in range(6)] + [
            6 * node_j + axis for axis in range(6)]
        u_global_local = [full_u[dof] for dof in global_dofs]
        u_loc = _transform_node_vector(
            u_global_local, R, index, "displacement")
        k_u_local = [
            _sum_terms(
                (a * b for a, b in zip(K_loc[row_index], u_loc)),
                "element stiffness product overflowed f64")
            for row_index in range(12)
        ]
        forces_loc = [
            _sum_terms((k_u_local[d], -f_eq_loc[d]),
                       "element internal force overflowed f64")
            for d in range(12)
        ]
        forces_i = tuple(forces_loc[:6])
        forces_j = tuple(forces_loc[6:])
        if (any(not math.isfinite(value) for value in forces_i)
                or any(not math.isfinite(value) for value in forces_j)):
            raise SolveFailed("non-finite element internal force")
        element_results.append(FrameElementResult3D(
            element=index,
            length_m=record["length"],
            forces_i=forces_i,
            forces_j=forces_j,
        ))
        internal_glob = _transform_node_vector_transpose(
            k_u_local, R, index, "internal force")
        for local_index in range(12):
            internal_terms[global_dofs[local_index]].append(
                internal_glob[local_index])

    internal = [
        _sum_terms(terms, "internal force assembly overflowed f64")
        if terms else 0.0
        for terms in internal_terms
    ]
    displacements = []
    reactions = []
    for node in range(n_nodes):
        displacement = tuple(
            full_u[6 * node + axis] for axis in range(6))
        reaction = tuple(
            _sum_terms(
                (internal[6 * node + axis],
                 -external_total[6 * node + axis]),
                "reaction computation overflowed f64")
            for axis in range(6))
        if (any(not math.isfinite(value) for value in displacement)
                or any(not math.isfinite(value) for value in reaction)):
            raise SolveFailed("non-finite nodal displacement or reaction")
        displacements.append(displacement)
        reactions.append(reaction)

    try:
        ref_x, ref_y, ref_z = points[0]
        fx_terms = []
        fy_terms = []
        fz_terms = []
        mx_terms = []
        my_terms = []
        mz_terms = []
        force_scale_terms = []
        moment_scale_terms = []
        char_length = 0.0
        for node, point in enumerate(points):
            dx = point[0] - ref_x
            dy = point[1] - ref_y
            dz = point[2] - ref_z
            if not all(math.isfinite(value) for value in (dx, dy, dz)):
                raise SolveFailed(
                    "global equilibrium coordinates are not finite")
            char_length = max(char_length, abs(dx), abs(dy), abs(dz))
            ext = external_total[6 * node:6 * node + 6]
            reac = reactions[node]
            total = [
                _sum_terms(
                    (ext[axis],
                     reac[axis] if (node, axis) in fixed else 0.0),
                    "global equilibrium sum overflowed f64")
                for axis in range(6)
            ]
            fx, fy, fz, mx, my, mz = total
            fx_terms.append(fx)
            fy_terms.append(fy)
            fz_terms.append(fz)
            mx_terms.append(_sum_terms(
                (mx, dy * fz, -dz * fy),
                "global equilibrium moment sum overflowed f64"))
            my_terms.append(_sum_terms(
                (my, dz * fx, -dx * fz),
                "global equilibrium moment sum overflowed f64"))
            mz_terms.append(_sum_terms(
                (mz, dx * fy, -dy * fx),
                "global equilibrium moment sum overflowed f64"))
            force_scale_terms.append(_sum_terms(
                (abs(fx), abs(fy), abs(fz)),
                "global equilibrium scale overflowed f64"))
            moment_scale_terms.append(_sum_terms(
                (abs(mx), abs(my), abs(mz),
                 abs(dx * fy), abs(dy * fx), abs(dz * fx), abs(dx * fz),
                 abs(dy * fz), abs(dz * fy)),
                "global equilibrium scale overflowed f64"))
        sum_fx = _sum_terms(
            fx_terms, "global equilibrium sum overflowed f64")
        sum_fy = _sum_terms(
            fy_terms, "global equilibrium sum overflowed f64")
        sum_fz = _sum_terms(
            fz_terms, "global equilibrium sum overflowed f64")
        sum_mx = _sum_terms(
            mx_terms, "global equilibrium moment sum overflowed f64")
        sum_my = _sum_terms(
            my_terms, "global equilibrium moment sum overflowed f64")
        sum_mz = _sum_terms(
            mz_terms, "global equilibrium moment sum overflowed f64")
        force_scale = _sum_terms(
            force_scale_terms, "global equilibrium scale overflowed f64")
        moment_scale = _sum_terms(
            moment_scale_terms, "global equilibrium scale overflowed f64")
        moment_scale = max(moment_scale, force_scale * char_length)
    except (OverflowError, ValueError):
        raise SolveFailed(
            "global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value) for value in (
            sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz,
            force_scale, moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    force_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, force_scale)
    moment_tolerance = _EQUILIBRIUM_LIMIT * max(1.0, moment_scale)
    if (abs(sum_fx) > force_tolerance
            or abs(sum_fy) > force_tolerance
            or abs(sum_fz) > force_tolerance
            or abs(sum_mx) > moment_tolerance
            or abs(sum_my) > moment_tolerance
            or abs(sum_mz) > moment_tolerance):
        raise SolveFailed("global equilibrium check failed")

    return FrameResult3D(
        displacements=tuple(displacements),
        reactions=tuple(reactions),
        element_forces=tuple(element_results),
        relative_residual=relative_residual,
        equilibrium_N=max(abs(sum_fx), abs(sum_fy), abs(sum_fz)),
        moment_equilibrium_N_m=max(abs(sum_mx), abs(sum_my), abs(sum_mz)),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )
