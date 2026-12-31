"""Free-vibration modal analysis of 3D Euler-Bernoulli frames.

The module is a pure-standard-library dense eigensolver for small and
moderate three-dimensional rigid-jointed frames built from straight
prismatic members.  Every node has six global degrees of freedom::

    (ux, uy, uz, rx, ry, rz)

with translations in metres and right-handed rotations in radians.  Each
member has twelve local degrees of freedom, ordered as::

    (u_i, v_i, w_i, rx_i, ry_i, rz_i, u_j, v_j, w_j, rx_j, ry_j, rz_j)

Local axes
----------
The local frame follows :mod:`catory.frame3d`: for a member from ``p_i`` to
``p_j`` the direct orthonormal basis is built from the direct edge vector
``(dx, dy, dz) = p_j - p_i`` without any translation-sensitive
intermediate::

    e_x = (p_j - p_i) / L
    e_y = normalize(ref x e_x)
    e_z = e_x x e_y

``ref_axis`` is an optional reference vector (``None`` selects a robust
automatically chosen global axis that is not collinear with the member).
The basis is re-orthogonalised by Gram-Schmidt so that ``R`` (whose rows are
``e_x, e_y, e_z``) satisfies ``R R^T = I`` to better than ``1e-15`` and
``det(R) = +1``.  Local displacements and rotations are ``u_loc = R u_glob``
block by block, and global matrices are ``T^T K_loc T`` with
``T = blockdiag(R, R, R, R)``.

Element formulation
-------------------
The 12x12 local Euler-Bernoulli stiffness is exact:

* axial ``EA / L`` along ``e_x``;
* Saint-Venant torsion ``GJ / L`` about ``e_x``;
* bending in the local ``(e_x, e_y)`` plane governed by ``inertia_z_m4``
  (``iz``), with rotations ``rz`` and slope ``dv/dx = +theta_z``;
* bending in the local ``(e_x, e_z)`` plane governed by ``inertia_y_m4``
  (``iy``), with rotations ``ry`` and slope ``dw/dx = -theta_y`` because a
  right-handed rotation about ``+y`` rotates ``+x`` toward ``-z``.

Mass formulations
-----------------
With ``m_el = rho A L`` (evaluated through ``frexp``/``ldexp`` so neither
``rho A`` nor ``L`` is formed separately):

``consistent`` uses the exact Euler-Bernoulli consistent mass matrix:

* axial ``(u_i, u_j)``: ``(m_el / 6) [[2, 1], [1, 2]]``;
* torsion about ``e_x``: the polar section inertia is documented explicitly
  as ``I_p = inertia_y_m4 + inertia_z_m4`` (not the torsional constant
  ``torsion_J_m4``, which governs stiffness only), giving
  ``rho I_p L * [[1/3, 1/6], [1/6, 1/3]]`` on ``(rx_i, rx_j)``;
* bending in both principal planes: ``(m_el / 420)`` times the exact 4x4
  Hermite matrix in ``(v, theta_z)`` and its rotation-sign congruence in
  ``(w, theta_y)`` where ``theta_y = -dw/dx``.

``lumped`` uses a strictly positive diagonal mass matrix::

    m_el / 2            on every translational DOF,
    m_el L^2 / 420      on every bending rotation (ry, rz),
    rho I_p L / 2       on the torsional rotations (rx).

Numerical method
----------------
Mechanisms are refused independently of ``E`` and the user tolerance by a
rank test of the six 3D rigid-body constraints on every connected
component.  The generalised eigenproblem ``K_ff phi = omega^2 M_ff phi`` is
reduced through the Cholesky factor of ``M_ff / m_scale`` and diagonalised
with cyclic Jacobi using the relative convergence threshold
``min(tol, 1e-12)``.  Angular frequencies are computed directly from the
frexp mantissa/exponent pair with ``divmod(exponent, 2)`` so no underflow
occurs before the square root.  Every retained mode is mass-normalised
(``phi^T M phi = 1``), refined, re-orthogonalised against the M inner
product, verified below ``1e-10`` for both relative residual and
M-orthonormality, and given a deterministic sign.  The dense solver is
deliberately limited to 240 free DOFs.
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
_RANK_LIMIT = 1e-12
_JSON_COUNTER_LIMIT = 10**9
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_AXIS_NAMES = ("x", "y", "z", "rx", "ry", "rz")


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


def _clean_ref_axis(raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw in ("x", "y", "z"):
            vector = [0.0, 0.0, 0.0]
            vector["xyz".index(raw)] = 1.0
            return tuple(vector)
        raise ModelError("ref_axis must be None, a 3-component vector or "
                         "'x'/'y'/'z'")
    if isinstance(raw, (bytes, bytearray)):
        raise ModelError("ref_axis must be a 3-component vector")
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ModelError("ref_axis must be a 3-component vector")
    values = tuple(_number(value, "ref_axis") for value in raw)
    norm = math.hypot(*values)
    if not math.isfinite(norm) or not norm > 0.0:
        raise ModelError("ref_axis must be non-zero and finite")
    return values


@dataclass(frozen=True)
class FrameModalMember3D:
    """One 3D Euler-Bernoulli frame member used in modal analysis.

    ``inertia_y_m4`` governs bending in the local ``(x, z)`` plane (rotation
    about ``y``) and ``inertia_z_m4`` bending in the local ``(x, y)`` plane
    (rotation about ``z``).  ``torsion_J_m4`` is the Saint-Venant torsional
    constant and ``ref_axis`` is an optional reference vector used to build
    the local frame (``None`` chooses a non-collinear global axis).
    """

    n0: int
    n1: int
    young_Pa: float
    shear_modulus_Pa: float
    area_m2: float
    inertia_y_m4: float
    inertia_z_m4: float
    torsion_J_m4: float
    density_kg_m3: float
    ref_axis: tuple[float, float, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "n0", _integer(self.n0, "n0"))
        object.__setattr__(self, "n1", _integer(self.n1, "n1"))
        object.__setattr__(
            self, "young_Pa", _positive(self.young_Pa, "young_Pa"))
        object.__setattr__(
            self, "shear_modulus_Pa",
            _positive(self.shear_modulus_Pa, "shear_modulus_Pa"))
        object.__setattr__(
            self, "area_m2", _positive(self.area_m2, "area_m2"))
        object.__setattr__(
            self, "inertia_y_m4", _positive(self.inertia_y_m4, "inertia_y_m4"))
        object.__setattr__(
            self, "inertia_z_m4", _positive(self.inertia_z_m4, "inertia_z_m4"))
        object.__setattr__(
            self, "torsion_J_m4", _positive(self.torsion_J_m4, "torsion_J_m4"))
        object.__setattr__(
            self, "density_kg_m3",
            _positive(self.density_kg_m3, "density_kg_m3"))
        object.__setattr__(self, "ref_axis", _clean_ref_axis(self.ref_axis))

    # Compatibility aliases with the naming used by frame3d.py / frame_modal.py.
    @property
    def node_i(self):
        return self.n0

    @property
    def node_j(self):
        return self.n1

    @property
    def shear_Pa(self):
        return self.shear_modulus_Pa

    @property
    def iy_m4(self):
        return self.inertia_y_m4

    @property
    def iz_m4(self):
        return self.inertia_z_m4

    @property
    def j_torsion_m4(self):
        return self.torsion_J_m4

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        for name in (
                "n0", "n1", "young_Pa", "shear_modulus_Pa", "area_m2",
                "inertia_y_m4", "inertia_z_m4", "torsion_J_m4",
                "density_kg_m3"):
            _finite_json_number(getattr(self, name), name)
        ref = self.ref_axis
        if ref is None:
            payload_ref = None
        else:
            if not isinstance(ref, (tuple, list)) or len(ref) != 3:
                raise ModelError("ref_axis must be a 3-component vector")
            payload_ref = [
                _finite_json_number(value, "ref_axis") for value in ref]
        return {
            "n0": self.n0,
            "n1": self.n1,
            "young_Pa": self.young_Pa,
            "shear_modulus_Pa": self.shear_modulus_Pa,
            "area_m2": self.area_m2,
            "inertia_y_m4": self.inertia_y_m4,
            "inertia_z_m4": self.inertia_z_m4,
            "torsion_J_m4": self.torsion_J_m4,
            "density_kg_m3": self.density_kg_m3,
            "ref_axis": payload_ref,
        }


@dataclass(frozen=True)
class FrameMode3D:
    """One mass-normalised 3D free-vibration mode.

    ``displacements`` is a tuple of ``(ux, uy, uz, rx, ry, rz)`` six-tuples,
    one per node.  The vector is normalised so that ``phi^T M phi = 1`` and
    its sign is fixed by making the largest-magnitude free component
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
        clean = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 6:
                raise ModelError(
                    "mode displacement rows must have 6 components")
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
class FrameModalResult3D:
    """Result of a 3D Euler-Bernoulli frame modal analysis."""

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
            if not isinstance(mode, FrameMode3D):
                raise ModelError("modes must contain FrameMode3D values")
            payload = mode.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise ModelError(
                    "mode displacement count does not match n_nodes")
            payload_modes.append(payload)
        return {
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


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in _AXIS_NAMES:
            raise ModelError(
                "axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' "
                "or an integer 0..5")
        return _AXIS_NAMES.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' or 0..5 "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' or 0..5 "
            f"({type(raw_axis).__name__})") from None
    if axis not in (0, 1, 2, 3, 4, 5):
        raise ModelError(
            "axis must be 'x', 'y', 'z', 'rx', 'ry', 'rz' or 0..5")
    return int(axis)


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
        raise ModelError("nodes must be a sequence of 3D coordinates")
    try:
        raw_nodes = list(nodes)
    except TypeError:
        raise ModelError("nodes must be a sequence of 3D coordinates") from None
    if not raw_nodes:
        raise ModelError("the frame has no node")
    points = []
    for index, point in enumerate(raw_nodes):
        if (isinstance(point, (str, bytes, bytearray))
                or not isinstance(point, (tuple, list)) or len(point) != 3):
            raise ModelError(f"node {index} must be a 3D coordinate triple")
        points.append((
            _number(point[0], "coordinate"),
            _number(point[1], "coordinate"),
            _number(point[2], "coordinate"),
        ))
    return points


def _validate_members(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError(
            "members must be a sequence of FrameModalMember3D")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError(
            "members must be a sequence of FrameModalMember3D") from None
    if not raw_members:
        raise ModelError("the frame requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, FrameModalMember3D):
            raise ModelError(
                f"member {index} must be a FrameModalMember3D "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.n0, n_nodes, "n0")
        node_j = _node_in_range(member.n1, n_nodes, "n1")
        if node_i == node_j:
            raise ModelError(
                f"member {index} has zero length (coincident nodes)")
        _positive(member.young_Pa, "young_Pa")
        _positive(member.shear_modulus_Pa, "shear_modulus_Pa")
        _positive(member.area_m2, "area_m2")
        _positive(member.inertia_y_m4, "inertia_y_m4")
        _positive(member.inertia_z_m4, "inertia_z_m4")
        _positive(member.torsion_J_m4, "torsion_J_m4")
        _positive(member.density_kg_m3, "density_kg_m3")
        _clean_ref_axis(member.ref_axis)
        clean.append((index, member, node_i, node_j))
    return clean


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a, b):
    return _fsum(
        (a[0] * b[0], a[1] * b[1], a[2] * b[2]),
        "local axis computation overflowed or is not finite")


def _vector_norm(vector):
    try:
        return math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf


def _unit(vector, label):
    norm = _vector_norm(vector)
    if not math.isfinite(norm) or not norm > 0.0:
        raise ModelError(label)
    result = tuple(value / norm for value in vector)
    if not all(math.isfinite(value) for value in result):
        raise ModelError(label)
    return result


def _member_local_frame(start, end, index, ref_axis):
    """Local orthonormal direct frame ``R`` (rows ex, ey, ez) and length."""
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

    if ref_axis is None:
        # Deterministic automatic reference: pick the world axis least
        # collinear with the member.  This keeps vertical and horizontal
        # members usable without forcing callers to pass a ref_axis.
        candidates = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
        best_ref = None
        best_norm = -1.0
        for candidate in candidates:
            norm = _vector_norm(_cross(candidate, ex))
            if math.isfinite(norm) and norm > best_norm:
                best_norm = norm
                best_ref = candidate
        if best_ref is None or not best_norm > 1e-12:
            raise ModelError(f"member {index} local frame is degenerate")
        ref = best_ref
    else:
        ref = _unit(tuple(ref_axis), f"member {index} ref_axis is invalid")

    cross_ref = _cross(ref, ex)
    cross_norm = _vector_norm(cross_ref)
    if not math.isfinite(cross_norm) or cross_norm <= 1e-12:
        raise ModelError(
            f"member {index} ref_axis is collinear with the member axis")
    ey_raw = tuple(value / cross_norm for value in cross_ref)
    # Gram-Schmidt first pass: orthogonalise ey against ex and renormalise.
    proj = _dot3(ey_raw, ex)
    ey = (ey_raw[0] - proj * ex[0],
          ey_raw[1] - proj * ex[1],
          ey_raw[2] - proj * ex[2])
    ey = _unit(ey, f"member {index} local frame is degenerate")
    # ez = ex x ey and a second Gram-Schmidt pass against both ex and ey.
    ez_raw = _cross(ex, ey)
    proj_ex = _dot3(ez_raw, ex)
    ez = (ez_raw[0] - proj_ex * ex[0],
          ez_raw[1] - proj_ex * ex[1],
          ez_raw[2] - proj_ex * ex[2])
    proj_ey = _dot3(ez, ey)
    ez = (ez[0] - proj_ey * ey[0],
          ez[1] - proj_ey * ey[1],
          ez[2] - proj_ey * ey[2])
    ez = _unit(ez, f"member {index} local frame is degenerate")
    # Final light re-orthogonalisation of ey against ez (and ex again).
    proj = _dot3(ey, ez)
    ey = (ey[0] - proj * ez[0],
          ey[1] - proj * ez[1],
          ey[2] - proj * ez[2])
    proj = _dot3(ey, ex)
    ey = (ey[0] - proj * ex[0],
          ey[1] - proj * ex[1],
          ey[2] - proj * ex[2])
    ey = _unit(ey, f"member {index} local frame is degenerate")

    if not all(math.isfinite(value) for value in ey + ez):
        raise ModelError(f"member {index} local frame is not finite")
    R = (ex, ey, ez)
    for r_i in range(3):
        for r_j in range(3):
            target = 1.0 if r_i == r_j else 0.0
            if abs(_dot3(R[r_i], R[r_j]) - target) > 1e-15:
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
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"member {index} stiffness calculation underflowed or "
            "overflowed f64")
    return out


def _local_stiffness(member, length, index):
    """Exact 12x12 local Euler-Bernoulli stiffness matrix."""
    k_axial = _scaled_stiffness_term(
        1.0, member.young_Pa, member.area_m2, length, 1, index)
    k_torsion = _scaled_stiffness_term(
        1.0, member.shear_modulus_Pa, member.torsion_J_m4, length, 1,
        index)
    az = _scaled_stiffness_term(
        12.0, member.young_Pa, member.inertia_z_m4, length, 3, index)
    bz = _scaled_stiffness_term(
        6.0, member.young_Pa, member.inertia_z_m4, length, 2, index)
    cz = _scaled_stiffness_term(
        4.0, member.young_Pa, member.inertia_z_m4, length, 1, index)
    dz = _scaled_stiffness_term(
        2.0, member.young_Pa, member.inertia_z_m4, length, 1, index)
    ay = _scaled_stiffness_term(
        12.0, member.young_Pa, member.inertia_y_m4, length, 3, index)
    by = _scaled_stiffness_term(
        6.0, member.young_Pa, member.inertia_y_m4, length, 2, index)
    cy = _scaled_stiffness_term(
        4.0, member.young_Pa, member.inertia_y_m4, length, 1, index)
    dy = _scaled_stiffness_term(
        2.0, member.young_Pa, member.inertia_y_m4, length, 1, index)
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
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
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
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "element mass coefficient underflowed or overflowed f64")
    return out


def _scaled_mass_property(density, prop, length, coefficient, divisor):
    """``density * prop * length * coefficient / divisor`` safely."""
    dm, de = math.frexp(density)
    pm, pe = math.frexp(prop)
    lm, le = math.frexp(length)
    cm, ce = math.frexp(coefficient)
    vm, ve = math.frexp(divisor)
    mantissa = ((dm * pm * lm) * cm) / vm
    exponent = de + pe + le + ce - ve
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("element mass coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "element mass coefficient underflowed or overflowed f64")
    return out


def _torsion_mass_factor(member, length, coefficient, divisor, index):
    polar = _fsum(
        (member.inertia_y_m4, member.inertia_z_m4),
        f"member {index} polar inertia is not finite")
    if not polar > 0.0:
        raise SolveFailed(f"member {index} polar inertia is not positive")
    return _scaled_mass_property(
        member.density_kg_m3, polar, length, coefficient, divisor)


def _local_mass(member, length, mass_el, mass_formulation, index):
    M = [[0.0] * 12 for _ in range(12)]
    if mass_formulation == "consistent":
        # Axial piece.
        m3 = _scaled_mass_factor(mass_el, length, 0, 1, 3)
        m6 = _scaled_mass_factor(mass_el, length, 0, 1, 6)
        M[0][0] = m3
        M[6][6] = m3
        M[0][6] = m6
        M[6][0] = m6
        # Torsion piece: polar inertia I_p = I_y + I_z, NOT torsion_J_m4.
        t3 = _torsion_mass_factor(member, length, 1, 3, index)
        t6 = _torsion_mass_factor(member, length, 1, 6, index)
        M[3][3] = t3
        M[9][9] = t3
        M[3][9] = t6
        M[9][3] = t6
        # Bending Hermite pieces (identical magnitudes in both planes).
        m156 = _scaled_mass_factor(mass_el, length, 0, 156, 420)
        m22l = _scaled_mass_factor(mass_el, length, 1, 22, 420)
        m54 = _scaled_mass_factor(mass_el, length, 0, 54, 420)
        m13l = _scaled_mass_factor(mass_el, length, 1, 13, 420)
        m4l2 = _scaled_mass_factor(mass_el, length, 2, 4, 420)
        m3l2 = _scaled_mass_factor(mass_el, length, 2, 3, 420)

        # Local xy plane: DOFs (v_i, rz_i, v_j, rz_j) = (1, 5, 7, 11).
        H_xy = (
            (m156, m22l, m54, -m13l),
            (m22l, m4l2, m13l, -m3l2),
            (m54, m13l, m156, -m22l),
            (-m13l, -m3l2, -m22l, m4l2),
        )
        xy = (1, 5, 7, 11)
        for r, i in enumerate(xy):
            for c, j in enumerate(xy):
                M[i][j] = H_xy[r][c]

        # Local xz plane: DOFs (w_i, ry_i, w_j, ry_j) = (2, 4, 8, 10),
        # where theta_y = -dw/dx flips the sign of rows/columns 1 and 3.
        H_xz = (
            (m156, -m22l, m54, m13l),
            (-m22l, m4l2, -m13l, -m3l2),
            (m54, -m13l, m156, m22l),
            (m13l, -m3l2, m22l, m4l2),
        )
        xz = (2, 4, 8, 10)
        for r, i in enumerate(xz):
            for c, j in enumerate(xz):
                M[i][j] = H_xz[r][c]
        return M

    # Lumped mass: positive diagonal including torsional inertia.
    half = _scaled_mass_factor(mass_el, length, 0, 1, 2)
    rotary = _scaled_mass_factor(mass_el, length, 2, 1, 420)
    torsional = _torsion_mass_factor(member, length, 1, 2, index)
    for position in (0, 1, 2, 6, 7, 8):
        M[position][position] = half
    for position in (4, 5, 10, 11):
        M[position][position] = rotary
    for position in (3, 9):
        M[position][position] = torsional
    return M


def _transform_block_matrix(local, R, index, label):
    """Return the 12x12 global matrix ``T^T local T`` with T=blockdiag(R)."""
    G = [[0.0] * 12 for _ in range(12)]
    for block_i in range(4):
        for block_j in range(4):
            for p in range(3):
                for q in range(3):
                    value = _fsum(
                        (R[r][p] * local[3 * block_i + r][3 * block_j + s]
                         * R[s][q]
                         for r in range(3) for s in range(3)),
                        f"member {index} {label} transformation overflowed")
                    G[3 * block_i + p][3 * block_j + q] = value
    for i in range(12):
        for j in range(i):
            average = 0.5 * (G[i][j] + G[j][i])
            if not math.isfinite(average):
                raise SolveFailed(
                    f"member {index} {label} transformation overflowed")
            G[i][j] = average
            G[j][i] = average
    return G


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
    """Every connected component must suppress all 6 3D rigid modes."""
    for component in components:
        base = points[component[0]]
        offsets = []
        scale = 0.0
        for node in component:
            dx = points[node][0] - base[0]
            dy = points[node][1] - base[1]
            dz = points[node][2] - base[2]
            if not all(math.isfinite(value) for value in (dx, dy, dz)):
                raise SolveFailed(
                    "connected component coordinate normalisation failed")
            offsets.append((dx, dy, dz))
            for value in (dx, dy, dz):
                if abs(value) > scale:
                    scale = abs(value)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("connected component has degenerate coordinates")
        normalized = [(dx / scale, dy / scale, dz / scale)
                      for dx, dy, dz in offsets]
        rows = []
        for node, (rx, ry, rz) in zip(component, normalized):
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
                for c in range(col, 6):
                    target[c] -= factor * pivot_values[c]
            rank += 1
            if rank == 6:
                break
        if rank < 6:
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


def solve_frame_modal_3d(
        nodes,
        members,
        fixed_dofs=(),
        *,
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-10,
        max_sweeps: int = 60,
) -> FrameModalResult3D:
    """Solve the free-vibration eigenproblem of a 3D Euler-Bernoulli frame.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember3D`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"z"``, ``"rx"``,
    ``"ry"``, ``"rz"`` (or integers ``0..5``).  The first ``n_modes``
    mass-normalised modes are returned sorted by increasing frequency.  At
    most :data:`DENSE_DOF_LIMIT` free DOFs are accepted.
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
        n_modes_value = operator.index(n_modes)
    except TypeError:
        raise ModelError(
            f"n_modes must be a positive integer ({type(n_modes).__name__})"
        ) from None
    if n_modes_value < 1:
        raise ModelError("n_modes must be at least 1")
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

    points = _validate_nodes(nodes)
    n_nodes = len(points)
    clean_members = _validate_members(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes)

    adjacency = [set() for _ in range(n_nodes)]
    records = []
    for index, member, node_i, node_j in clean_members:
        R, length = _member_local_frame(
            points[node_i], points[node_j], index, member.ref_axis)
        adjacency[node_i].add(node_j)
        adjacency[node_j].add(node_i)
        records.append({
            "index": index,
            "member": member,
            "node_i": node_i,
            "node_j": node_j,
            "length": length,
            "R": R,
            "dofs": [
                6 * node_i, 6 * node_i + 1, 6 * node_i + 2,
                6 * node_i + 3, 6 * node_i + 4, 6 * node_i + 5,
                6 * node_j, 6 * node_j + 1, 6 * node_j + 2,
                6 * node_j + 3, 6 * node_j + 4, 6 * node_j + 5,
            ],
        })

    components = _connected_components(n_nodes, adjacency)

    free_map = [-1] * (6 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in range(6):
            if (node, axis) in fixed:
                continue
            free_map[6 * node + axis] = n_free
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
        index = record["index"]
        member = record["member"]
        length = record["length"]
        R = record["R"]
        K_local = _local_stiffness(member, length, index)
        M_local = _local_mass(
            member, length, record["mass_el"], mass_formulation, index)
        K_global = _transform_block_matrix(K_local, R, index, "stiffness")
        M_global = _transform_block_matrix(M_local, R, index, "mass")
        local_free = [free_map[dof] for dof in record["dofs"]]
        for i in range(12):
            gi = local_free[i]
            if gi < 0:
                continue
            K_row = K_global[i]
            M_row = M_global[i]
            for j in range(12):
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

    # The rigid-body rank test per connected component already rejected
    # unconstrained rigid modes independently of E and tol.  K_ff is now
    # scaled only for the transformed eigenproblem; it is not factored here
    # so very anisotropic (E/G or soft/stiff) frames are not mistaken for
    # mechanisms by an arbitrary pivot threshold.
    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not all(math.isfinite(value)
               for row in K_scaled for value in row):
        raise SolveFailed("normalised stiffness matrix is not finite")
    for i in range(n_free):
        if K[i][i] != 0.0 and abs(K_scaled[i][i]) < sys.float_info.min:
            raise SolveFailed(
                "normalised stiffness matrix diagonal underflowed to "
                "subnormal precision")

    m_scale = max((abs(M[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    M_scaled = [[value / m_scale for value in row] for row in M]
    if not all(math.isfinite(value)
               for row in M_scaled for value in row):
        raise SolveFailed("normalised mass matrix is not finite")
    for i in range(n_free):
        if M[i][i] != 0.0 and abs(M_scaled[i][i]) < sys.float_info.min:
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
            for axis in range(6):
                dof = 6 * node + axis
                free_index = free_map[dof]
                if free_index >= 0:
                    value = phi_phys[free_index]
                else:
                    value = 0.0
                if not math.isfinite(value):
                    raise SolveFailed("non-finite mode displacement")
                values.append(value)
            full.append(tuple(values))
        modes.append(FrameMode3D(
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
    return FrameModalResult3D(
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
