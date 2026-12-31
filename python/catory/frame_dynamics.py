"""Transient dynamics of 2D and 3D Euler-Bernoulli structural frames.

The module is a pure-standard-library dense implicit Newmark-beta solver for
small and moderate rigid-jointed frames.  It reuses the exact Euler-Bernoulli
stiffness and mass formulations of :mod:`catory.frame_modal` (three degrees of
freedom per node: ``ux, uy, rz``) and :mod:`catory.frame_modal3d` (six degrees
of freedom per node: ``ux, uy, uz, rx, ry, rz``).  The free equations of motion

    M_ff a + C_ff v + K_ff u = f(t),       C_ff = alpha M_ff + beta K_ff

are integrated with the average-acceleration Newmark scheme (``beta = 1/4``,
``gamma = 1/2``).  The initial acceleration is obtained from the exact
dynamic equilibrium at ``t = 0`` and the effective stiffness

    K_eff = (4 / dt^2) M_ff + (2 / dt) C_ff + K_ff

is factorised once by normalized Cholesky and reused at every step.

Scaling and hardening
---------------------
All matrices are normalized before Cholesky.  The normalized Cholesky is
performed on ``M_ff / m_scale``, ``K_ff / k_scale`` and
``K_eff / k_eff_scale``; every original non-zero entry whose normalized value
falls below the normal f64 floor raises :class:`SolveFailed` before any
factorization, so subnormal entries can never silently invert scales or
truncate the dynamics.  Right-hand sides, energies and dynamic equilibrium
residuals are evaluated through ``frexp``/``ldexp`` scaled vectors so tiny
physical scales (for example ``E = rho = 1e-170`` or initial displacements of
``1e-170``) never underflow to zero before the linear solves.  Supports are
homogeneous; non-zero prescribed values are refused with :class:`ModelError`
before any float conversion of the supplied value.  The dense solver is
limited to 240 free DOFs and 2000 time steps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .frame_modal import (
    FrameModalMember2D,
    _axis_index as _axis_index_2d,
    _check_rigid_body_constraints as _check_rigid_body_2d,
    _cholesky,
    _connected_components,
    _element_geometry,
    _element_mass,
    _fsum,
    _local_mass as _local_mass_2d,
    _local_stiffness as _local_stiffness_2d,
    _matmul,
    _node_in_range,
    _number,
    _symmetrise,
    _transformation,
    _transpose,
    _validate_members as _validate_members_2d,
    _validate_nodes as _validate_nodes_2d,
)
from .frame_modal3d import (
    FrameModalMember3D,
    _axis_index as _axis_index_3d,
    _check_rigid_body_constraints as _check_rigid_body_3d,
    _local_mass as _local_mass_3d,
    _local_stiffness as _local_stiffness_3d,
    _member_local_frame,
    _transform_block_matrix,
    _validate_members as _validate_members_3d,
    _validate_nodes as _validate_nodes_3d,
)

DENSE_DOF_LIMIT = 240
MAX_STEPS = 2000

_RESIDUAL_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_JSON_COUNTER_LIMIT = 10**9


@dataclass(frozen=True)
class FrameDynamicsStep:
    """Immutable state at one time step, including step 0 at ``t = 0``.

    ``displacements``, ``velocities`` and ``accelerations`` hold all nodes in
    order as ``(ux, uy, rz)`` triples in 2D or
    ``(ux, uy, uz, rx, ry, rz)`` six-tuples in 3D.  Energies are in J,
    ``time_s`` in s and ``relative_residual`` is the normalized infinity-norm
    dynamic equilibrium residual at the step.
    """

    step_index: int
    time_s: float
    displacements: tuple
    velocities: tuple
    accelerations: tuple
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _json_counter(self.step_index, "step_index")
        time_s = _finite_json_number(self.time_s, "time_s")
        if time_s < 0.0:
            raise ModelError("time_s must be non-negative")
        for name in (
                "kinetic_energy_J", "strain_energy_J", "total_energy_J",
                "relative_residual"):
            value = _finite_json_number(getattr(self, name), name)
            if value < 0.0:
                raise ModelError(f"{name} must be non-negative")
        payload_vectors = {}
        width = None
        row_count = None
        for name in ("displacements", "velocities", "accelerations"):
            try:
                rows = tuple(getattr(self, name))
            except TypeError:
                raise ModelError(
                    f"invalid {name} storage") from None
            if not rows:
                raise ModelError(f"{name} must contain at least one node")
            clean = []
            for row in rows:
                if not isinstance(row, (tuple, list)):
                    raise ModelError(
                        f"{name} rows must be component tuples")
                if width is None:
                    width = len(row)
                    if width not in (3, 6):
                        raise ModelError(
                            f"{name} rows must have 3 or 6 components")
                if len(row) != width:
                    raise ModelError(
                        f"{name} rows must have consistent width")
                clean.append(tuple(
                    _finite_json_number(value, name) for value in row))
            if row_count is None:
                row_count = len(clean)
            elif len(clean) != row_count:
                raise ModelError(
                    "displacement, velocity and acceleration counts must match")
            payload_vectors[name] = [list(row) for row in clean]
        return {
            "step_index": self.step_index,
            "time_s": self.time_s,
            "displacements": payload_vectors["displacements"],
            "velocities": payload_vectors["velocities"],
            "accelerations": payload_vectors["accelerations"],
            "kinetic_energy_J": self.kinetic_energy_J,
            "strain_energy_J": self.strain_energy_J,
            "total_energy_J": self.total_energy_J,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class FrameDynamicsResult:
    """Result of a 2D or 3D frame transient dynamic analysis."""

    dimension: int
    n_nodes: int
    n_members: int
    n_dofs: int
    n_free_dofs: int
    mass_formulation: str
    dt_s: float
    n_steps: int
    rayleigh_alpha_s_inv: float
    rayleigh_beta_s: float
    total_mass_kg: float
    max_relative_residual: float
    steps: tuple

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        if (isinstance(self.dimension, bool)
                or not isinstance(self.dimension, int)
                or self.dimension not in (2, 3)):
            raise ModelError("dimension must be 2 or 3")
        for name in ("n_nodes", "n_members", "n_dofs", "n_free_dofs"):
            _json_counter(getattr(self, name), name)
        _json_counter(self.n_steps, "n_steps", minimum=1)
        if not isinstance(self.mass_formulation, str) or (
                self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        dt = _finite_json_number(self.dt_s, "dt_s")
        if not dt > 0.0:
            raise ModelError("dt_s must be greater than zero")
        alpha = _finite_json_number(
            self.rayleigh_alpha_s_inv, "rayleigh_alpha_s_inv")
        beta = _finite_json_number(
            self.rayleigh_beta_s, "rayleigh_beta_s")
        if alpha < 0.0 or beta < 0.0:
            raise ModelError(
                "Rayleigh damping coefficients must be non-negative")
        total_mass = _finite_json_number(self.total_mass_kg, "total_mass_kg")
        if not total_mass > 0.0:
            raise ModelError("total_mass_kg must be greater than zero")
        max_residual = _finite_json_number(
            self.max_relative_residual, "max_relative_residual")
        if max_residual < 0.0:
            raise ModelError("max_relative_residual must be non-negative")
        try:
            steps = tuple(self.steps)
        except TypeError:
            raise ModelError("invalid steps storage") from None
        if len(steps) != self.n_steps + 1:
            raise ModelError("steps must contain n_steps + 1 entries")
        width = 3 if self.dimension == 2 else 6
        payload_steps = []
        for step in steps:
            if not isinstance(step, FrameDynamicsStep):
                raise ModelError(
                    "steps must contain FrameDynamicsStep values")
            payload = step.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise ModelError(
                    "step displacement count does not match n_nodes")
            for row in payload["displacements"]:
                if len(row) != width:
                    raise ModelError(
                        "step displacement width does not match dimension")
            payload_steps.append(payload)
        return {
            "dimension": self.dimension,
            "n_nodes": self.n_nodes,
            "n_members": self.n_members,
            "n_dofs": self.n_dofs,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "dt_s": self.dt_s,
            "n_steps": self.n_steps,
            "rayleigh_alpha_s_inv": self.rayleigh_alpha_s_inv,
            "rayleigh_beta_s": self.rayleigh_beta_s,
            "total_mass_kg": self.total_mass_kg,
            "max_relative_residual": self.max_relative_residual,
            "steps": payload_steps,
        }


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


def _require_zero(value, label):
    """Refuse a non-zero homogeneous value without calling ``float``.

    The comparison ``value == 0`` is deliberately performed before any
    numeric conversion so extreme exact decimals such as
    ``Decimal("1e-500")`` are rejected as non-zero with :class:`ModelError`
    instead of underflowing to zero in ``float``.  Text and booleans are
    refused before the comparison.
    """
    if isinstance(value, (str, bytes, bytearray, bool)):
        raise ModelError(
            f"{label} must be the homogeneous value 0 "
            f"({type(value).__name__})")
    try:
        is_zero = (value == 0)
    except Exception:
        raise ModelError(
            f"{label} must be the homogeneous value 0 "
            f"({type(value).__name__})") from None
    if not is_zero:
        raise ModelError(
            f"{label} must be the homogeneous value 0 (non-zero or invalid "
            f"value of type {type(value).__name__})")


def _dof_from_entry(entry, n_nodes, axis_parser, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(
            f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _node_in_range(raw_node, n_nodes, "node")
    axis = axis_parser(raw_axis)
    return node, axis


def _fixed_dofs_from(raw, n_nodes, axis_parser):
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        entries = []
        for key, value in raw.items():
            _require_zero(value, "fixed displacement")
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
        fixed.add(_dof_from_entry(entry, n_nodes, axis_parser, "fixed_dofs"))
    return fixed


def _field_mapping(values, n_nodes, fixed, axis_parser, label):
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(
            values, Mapping):
        raise ModelError(f"{label} must be a mapping of (node, axis) to values")
    parsed = {}
    for key, value in values.items():
        dof = _dof_from_entry(key, n_nodes, axis_parser, label)
        if dof in fixed:
            _require_zero(value, f"{label} on fixed DOF")
            parsed[dof] = 0.0
        else:
            parsed[dof] = _number(value, label)
    return parsed


def _force_vector(
        raw, n_nodes, free_map, n_free, dofs_per_node, axis_parser):
    if not isinstance(raw, Mapping):
        raise ModelError("force history entries must be mappings")
    forces = [0.0] * n_free
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, axis_parser, "nodal_forces")
        number = _number(value, "nodal_forces")
        index = free_map[dofs_per_node * dof[0] + dof[1]]
        if index >= 0:
            total = forces[index] + number
            if not math.isfinite(total):
                raise ModelError("nodal_forces sum is not finite")
            forces[index] = total
    return forces


def _sv_from_vector(vector):
    """Represent ``vector`` as normalized values times ``2**exponent``."""
    size = len(vector)
    max_abs = 0.0
    for value in vector:
        if not math.isfinite(value):
            raise SolveFailed("vector contains a non-finite value")
        magnitude = abs(value)
        if magnitude > max_abs:
            max_abs = magnitude
    if max_abs == 0.0:
        return [0.0] * size, 0
    _, exponent = math.frexp(max_abs)
    normalized = []
    for value in vector:
        if value == 0.0:
            normalized.append(0.0)
            continue
        try:
            scaled = math.ldexp(value, -exponent)
        except OverflowError:
            raise SolveFailed("vector scaling overflowed f64") from None
        if abs(scaled) < sys.float_info.min:
            raise SolveFailed(
                "vector dynamic range underflows f64 precision; "
                "mixed-scale components cannot be represented without loss")
        normalized.append(scaled)
    return normalized, exponent


def _sv_normalize(values, exponent, label):
    max_abs = max((abs(value) for value in values), default=0.0)
    if not math.isfinite(max_abs):
        raise SolveFailed(f"{label} produced a non-finite value")
    if max_abs == 0.0:
        return [0.0] * len(values), 0
    _, shift = math.frexp(max_abs)
    if shift == 0:
        return list(values), exponent
    normalized = []
    for value in values:
        if value == 0.0:
            normalized.append(0.0)
            continue
        try:
            normalized.append(math.ldexp(value, -shift))
        except OverflowError:
            raise SolveFailed(f"{label} scaling overflowed f64") from None
    return normalized, exponent + shift


def _sv_mul_float(sv, factor, label):
    values, exponent = sv
    if factor == 0.0 or all(value == 0.0 for value in values):
        return [0.0] * len(values), 0
    if not math.isfinite(factor):
        raise SolveFailed(f"{label} multiplier is not finite")
    fm, fe = math.frexp(factor)
    products = []
    for value in values:
        products.append(value * fm if value != 0.0 else 0.0)
    return _sv_normalize(products, exponent + fe, label)


def _sv_div_float(sv, divisor, label):
    if divisor == 0.0 or not math.isfinite(divisor):
        raise SolveFailed(f"{label} divisor is not finite or zero")
    values, exponent = sv
    if all(value == 0.0 for value in values):
        return [0.0] * len(values), 0
    dm, de = math.frexp(divisor)
    quotients = [value / dm if value != 0.0 else 0.0 for value in values]
    return _sv_normalize(quotients, exponent - de, label)


def _sv_add(terms, label):
    if not terms:
        return [], 0
    size = len(terms[0][0])
    for values, _ in terms:
        if len(values) != size:
            raise SolveFailed("inconsistent scaled vector lengths")
    nonzero = [
        (values, exponent) for values, exponent in terms
        if any(value != 0.0 for value in values)]
    if not nonzero:
        return [0.0] * size, 0
    max_exponent = max(exponent for _, exponent in nonzero)
    buckets = [[] for _ in range(size)]
    for values, exponent in terms:
        shift = exponent - max_exponent
        for index, value in enumerate(values):
            if value == 0.0:
                continue
            if shift == 0:
                aligned = value
            else:
                try:
                    aligned = math.ldexp(value, shift)
                except OverflowError:
                    raise SolveFailed(f"{label} overflowed f64") from None
            if aligned != 0.0:
                buckets[index].append(aligned)
    result = [
        _fsum(bucket, label) if bucket else 0.0 for bucket in buckets]
    return _sv_normalize(result, max_exponent, label)


def _sv_matvec(matrix, sv, label):
    values, exponent = sv
    product = _matvec(matrix, values, label)
    return _sv_normalize(product, exponent, label)


def _sv_to_physical(sv, label):
    values, exponent = sv
    result = []
    for value in values:
        if value == 0.0:
            result.append(0.0)
            continue
        try:
            physical = math.ldexp(value, exponent)
        except OverflowError:
            raise SolveFailed(f"{label} overflowed f64") from None
        if not math.isfinite(physical):
            raise SolveFailed(f"{label} is not finite")
        result.append(physical)
    return result


def _sv_inf_norm_aligned(sv, common_exponent):
    values, exponent = sv
    if not values:
        return 0.0
    shift = exponent - common_exponent
    maximum = 0.0
    for value in values:
        if value == 0.0:
            continue
        if shift == 0:
            aligned = value
        else:
            try:
                aligned = math.ldexp(value, shift)
            except OverflowError:
                raise SolveFailed(
                    "residual norm alignment overflowed f64") from None
        magnitude = abs(aligned)
        if magnitude > maximum:
            maximum = magnitude
    return maximum


def _matvec(matrix, vector, label):
    out = []
    for row in matrix:
        out.append(_fsum((a * b for a, b in zip(row, vector)), label))
    return out


def _solve_lower(lower, vector, label):
    size = len(vector)
    result = [0.0] * size
    for i in range(size):
        value = vector[i]
        row = lower[i]
        for k in range(i):
            value -= row[k] * result[k]
            if not math.isfinite(value):
                raise SolveFailed(f"{label} forward substitution overflowed")
        result[i] = value / row[i]
        if not math.isfinite(result[i]):
            raise SolveFailed(
                f"{label} forward substitution produced a non-finite value")
    return result


def _solve_upper_transpose(lower, vector, label):
    size = len(vector)
    result = [0.0] * size
    for i in range(size - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, size):
            value -= lower[k][i] * result[k]
            if not math.isfinite(value):
                raise SolveFailed(f"{label} back substitution overflowed")
        result[i] = value / lower[i][i]
        if not math.isfinite(result[i]):
            raise SolveFailed(f"{label} back substitution is not finite")
    return result


def _solve_cholesky(lower, vector, label):
    return _solve_upper_transpose(
        lower, _solve_lower(lower, vector, label), label)


def _solve_scaled(lower, matrix, rhs_sv, scale, label):
    """Solve ``(scale * matrix) x = rhs_sv`` with one refinement pass."""
    rhs_values, rhs_exponent = rhs_sv
    size = len(rhs_values)
    if size == 0:
        raise ModelError("the frame has no free DOF to solve")
    solution = _solve_cholesky(lower, rhs_values, label)
    product = _matvec(matrix, solution, f"{label} refinement product")
    residual = [
        _fsum((rhs_i, -prod_i), f"{label} refinement residual")
        for rhs_i, prod_i in zip(rhs_values, product)
    ]
    correction = _solve_cholesky(
        lower, residual, f"{label} refinement")
    solution = [
        _fsum((value, delta), f"{label} refinement update")
        for value, delta in zip(solution, correction)
    ]
    if any(not math.isfinite(value) for value in solution):
        raise SolveFailed(f"{label} produced a non-finite solution")
    scaled = _sv_normalize(solution, rhs_exponent, label)
    if scale != 1.0:
        scaled = _sv_div_float(scaled, scale, label)
    return _sv_to_physical(scaled, label)


def _normalized_matrix(matrix, scale, label):
    if not math.isfinite(scale) or not scale > 0.0:
        raise ModelError(f"{label} is degenerate")
    if scale < sys.float_info.min:
        raise SolveFailed(
            f"{label} scale underflowed to subnormal precision")
    normalized = [[0.0] * len(matrix) for _ in range(len(matrix))]
    floor = sys.float_info.min
    for i, row in enumerate(matrix):
        target = normalized[i]
        for j, value in enumerate(row):
            if not math.isfinite(value):
                raise SolveFailed(f"assembled {label} has non-finite entries")
            scaled = value / scale
            if not math.isfinite(scaled):
                raise SolveFailed(f"normalized {label} is not finite")
            if value != 0.0 and abs(scaled) < floor:
                raise SolveFailed(
                    f"normalized {label} entry ({i}, {j}) underflowed to "
                    "subnormal precision before Cholesky")
            target[j] = scaled
    return normalized


def _energy_scaled(matrix, scale, vector, factor, label):
    values, exponent = _sv_from_vector(vector)
    if not any(value != 0.0 for value in values):
        return 0.0
    product = _matvec(matrix, values, f"{label} product")
    quadratic = _fsum(
        (x * y for x, y in zip(values, product)), f"{label} quadratic form")
    if not math.isfinite(quadratic):
        raise SolveFailed(f"{label} is not finite")
    if quadratic < 0.0:
        raise SolveFailed(f"{label} is negative")
    if quadratic == 0.0:
        return 0.0
    sm, se = math.frexp(scale)
    mantissa = factor * sm * quadratic
    if not math.isfinite(mantissa):
        raise SolveFailed(f"{label} is not finite")
    try:
        result = math.ldexp(mantissa, se + 2 * exponent)
    except OverflowError:
        raise SolveFailed(f"{label} overflowed f64") from None
    if not math.isfinite(result):
        raise SolveFailed(f"{label} is not finite")
    if result < 0.0:
        raise SolveFailed(f"{label} is negative")
    return result


def _dynamic_relative_residual(
        M_n, m_scale, K_n, k_scale, alpha, beta, u, v, a, f, label):
    sv_u = _sv_from_vector(u)
    sv_v = _sv_from_vector(v)
    sv_a = _sv_from_vector(a)
    sv_f = _sv_from_vector(f)
    ma = _sv_mul_float(
        _sv_matvec(M_n, sv_a, f"{label} M a"), m_scale, f"{label} M a")
    ku = _sv_mul_float(
        _sv_matvec(K_n, sv_u, f"{label} K u"), k_scale, f"{label} K u")
    cv_terms = []
    if alpha != 0.0:
        mv = _sv_matvec(M_n, sv_v, f"{label} alpha M v")
        cv_terms.append(_sv_mul_float(
            _sv_mul_float(mv, alpha, f"{label} alpha M v"),
            m_scale, f"{label} alpha M v"))
    if beta != 0.0:
        kv = _sv_matvec(K_n, sv_v, f"{label} beta K v")
        cv_terms.append(_sv_mul_float(
            _sv_mul_float(kv, beta, f"{label} beta K v"),
            k_scale, f"{label} beta K v"))
    if cv_terms:
        cv = _sv_add(cv_terms, f"{label} C v")
    else:
        cv = ([0.0] * len(sv_v[0]), 0)
    negative_f = _sv_mul_float(sv_f, -1.0, f"{label} f")
    residual_sv = _sv_add(
        [ma, cv, ku, negative_f], f"{label} equilibrium residual")
    terms = (ma, cv, ku, sv_f)
    exponents = [
        exponent for values, exponent in terms + (residual_sv,)
        if any(value != 0.0 for value in values)]
    if not exponents:
        return 0.0
    common = max(exponents)
    numerator = _sv_inf_norm_aligned(residual_sv, common)
    denominator = 0.0
    for term in terms:
        denominator = denominator + _sv_inf_norm_aligned(term, common)
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise SolveFailed(f"{label} residual is not finite")
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _linear_combination(terms, label):
    size = 0
    scaled_terms = []
    for vector, factor in terms:
        if size == 0:
            size = len(vector)
        if factor == 0.0:
            continue
        sv = _sv_mul_float(_sv_from_vector(vector), factor, label)
        if any(value != 0.0 for value in sv[0]):
            scaled_terms.append(sv)
    if not scaled_terms:
        return [0.0] * size
    return _sv_to_physical(_sv_add(scaled_terms, label), label)


def _full_vectors(values, free_map, n_nodes, dofs_per_node):
    rows = []
    for node in range(n_nodes):
        components = []
        for axis in range(dofs_per_node):
            index = free_map[dofs_per_node * node + axis]
            value = values[index] if index >= 0 else 0.0
            if not math.isfinite(value):
                raise SolveFailed("non-finite nodal dynamic state")
            components.append(value)
        rows.append(tuple(components))
    return tuple(rows)


def _validate_steps(n_steps):
    if isinstance(n_steps, bool):
        raise ModelError(
            f"n_steps must be a positive integer ({type(n_steps).__name__})")
    try:
        value = operator.index(n_steps)
    except TypeError:
        raise ModelError(
            f"n_steps must be a positive integer ({type(n_steps).__name__})"
        ) from None
    if value < 1 or value > MAX_STEPS:
        raise ModelError(
            f"n_steps must be between 1 and {MAX_STEPS}")
    return value


def _validate_common_options(
        mass_formulation, dt_s, n_steps, rayleigh_alpha, rayleigh_beta):
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
    dt = _number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    steps = _validate_steps(n_steps)
    alpha = _number(rayleigh_alpha, "rayleigh_alpha")
    if not alpha >= 0.0:
        raise ModelError("rayleigh_alpha must be non-negative")
    beta = _number(rayleigh_beta, "rayleigh_beta")
    if not beta >= 0.0:
        raise ModelError("rayleigh_beta must be non-negative")
    dt2 = dt * dt
    if not math.isfinite(dt2) or not dt2 > 0.0:
        raise ModelError("dt_s is outside the stable floating-point range")
    try:
        m_eff = 4.0 / dt2
        c_eff = 2.0 / dt
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "dt_s is outside the stable floating-point range") from None
    if not (math.isfinite(m_eff) and m_eff > 0.0
            and math.isfinite(c_eff) and c_eff >= 0.0):
        raise ModelError("dt_s is outside the stable floating-point range")
    total_time = steps * dt
    if not math.isfinite(total_time):
        raise ModelError("dt_s * n_steps is not finite")
    return dt, steps, alpha, beta, dt2, m_eff, c_eff


def _load_schedule(
        nodal_forces, force_history, n_steps, n_nodes, free_map, n_free,
        dofs_per_node, axis_parser):
    if nodal_forces is not None and force_history is not None:
        raise ModelError("nodal_forces and force_history are mutually exclusive")
    if nodal_forces is not None:
        if not isinstance(nodal_forces, Mapping):
            raise ModelError("nodal_forces must be a mapping or None")
        constant = _force_vector(
            nodal_forces, n_nodes, free_map, n_free, dofs_per_node,
            axis_parser)
        return ("constant", constant)
    if force_history is not None:
        if callable(force_history):
            def load_callable(time_s, _fn=force_history):
                return _force_vector(
                    _fn(time_s), n_nodes, free_map, n_free, dofs_per_node,
                    axis_parser)
            return ("callable", load_callable)
        if isinstance(force_history, (str, bytes, bytearray)):
            raise ModelError(
                "force_history must be a callable or a sequence of mappings")
        try:
            entries = list(force_history)
        except TypeError:
            raise ModelError(
                "force_history must be a callable or a sequence of mappings"
            ) from None
        if len(entries) != n_steps + 1:
            raise ModelError(
                f"force_history must contain n_steps + 1 = {n_steps + 1} "
                "mappings")
        vectors = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ModelError(
                    "force_history entries must be mappings")
            vectors.append(_force_vector(
                entry, n_nodes, free_map, n_free, dofs_per_node,
                axis_parser))
        return ("sequence", vectors)
    zero = [0.0] * n_free
    return ("constant", zero)


def _assemble_2d(points, records, fixed, free_map, n_free, mass_formulation):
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
        K_local = _local_stiffness_2d(member, length)
        M_local = _local_mass_2d(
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
    return stiffness_terms, mass_buckets


def _assemble_3d(points, records, fixed, free_map, n_free, mass_formulation):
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
        K_local = _local_stiffness_3d(member, length, index)
        M_local = _local_mass_3d(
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
    return stiffness_terms, mass_buckets


def _build_matrices(stiffness_terms, mass_buckets, n_free):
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
    return K, M


def _assemble_total_mass(records):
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
    return total_mass


def _solve_frame_dynamics(
        dimension, nodes, members, fixed_dofs, dt_s, n_steps,
        mass_formulation, rayleigh_alpha, rayleigh_beta,
        initial_displacements, initial_velocities, nodal_forces,
        force_history):
    axis_parser = _axis_index_2d if dimension == 2 else _axis_index_3d
    dofs_per_node = 3 if dimension == 2 else 6
    dt, steps_count, alpha, beta_damp, dt2, m_eff, c_eff = \
        _validate_common_options(
            mass_formulation, dt_s, n_steps, rayleigh_alpha, rayleigh_beta)
    if dimension == 2:
        points = _validate_nodes_2d(nodes)
        n_nodes = len(points)
        clean_members = _validate_members_2d(members, n_nodes)
    else:
        points = _validate_nodes_3d(nodes)
        n_nodes = len(points)
        clean_members = _validate_members_3d(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, axis_parser)
    n_dofs = dofs_per_node * n_nodes

    adjacency = [set() for _ in range(n_nodes)]
    records = []
    if dimension == 2:
        for index, member, node_i, node_j in clean_members:
            if node_i == node_j:
                raise ModelError(
                    f"element {index} has zero length (coincident nodes)")
            length, c, s = _element_geometry(
                points, node_i, node_j, index)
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
    else:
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

    free_map = [-1] * n_dofs
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dofs_per_node):
            if (node, axis) in fixed:
                continue
            free_map[dofs_per_node * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("frame dynamics needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python frame "
            f"dynamics solver limit of {DENSE_DOF_LIMIT} free DOFs")

    if dimension == 2:
        _check_rigid_body_2d(points, components, fixed)
    else:
        _check_rigid_body_3d(points, components, fixed)

    initial_u = {}
    if initial_displacements is not None:
        initial_u = _field_mapping(
            initial_displacements, n_nodes, fixed, axis_parser,
            "initial_displacements")
    initial_v = {}
    if initial_velocities is not None:
        initial_v = _field_mapping(
            initial_velocities, n_nodes, fixed, axis_parser,
            "initial_velocities")

    schedule = _load_schedule(
        nodal_forces, force_history, steps_count, n_nodes, free_map, n_free,
        dofs_per_node, axis_parser)

    total_mass = _assemble_total_mass(records)

    if dimension == 2:
        stiffness_terms, mass_buckets = _assemble_2d(
            points, records, fixed, free_map, n_free, mass_formulation)
    else:
        stiffness_terms, mass_buckets = _assemble_3d(
            points, records, fixed, free_map, n_free, mass_formulation)
    K, M = _build_matrices(stiffness_terms, mass_buckets, n_free)

    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_n = _normalized_matrix(K, k_scale, "stiffness matrix K_ff")
    _cholesky(K_n, "stiffness matrix K_ff", _PIVOT_LIMIT)

    m_scale = max((abs(M[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    M_n = _normalized_matrix(M, m_scale, "mass matrix M_ff")
    lower_mass = _cholesky(M_n, "mass matrix M_ff")

    # Effective stiffness K_eff = a_M M + a_K K expressed through the already
    # normalized M_n and K_n so no physical matrix product can underflow
    # before normalization.
    a_mass = m_eff + c_eff * alpha
    a_stiff = 1.0 + c_eff * beta_damp
    if not math.isfinite(a_mass) or not a_mass > 0.0:
        raise ModelError(
            "effective Newmark mass coefficient is not finite or positive")
    if not math.isfinite(a_stiff) or not a_stiff > 0.0:
        raise ModelError(
            "effective Newmark stiffness coefficient is not finite or positive")
    sm, se = math.frexp(a_mass)
    mm, me = math.frexp(m_scale)
    try:
        mass_factor = math.ldexp(sm * mm, se + me)
    except OverflowError:
        raise SolveFailed("effective stiffness mass factor overflowed") from None
    sk, ske = math.frexp(a_stiff)
    ks, kse = math.frexp(k_scale)
    try:
        stiff_factor = math.ldexp(sk * ks, ske + kse)
    except OverflowError:
        raise SolveFailed("effective stiffness coefficient overflowed") from None
    if not (math.isfinite(mass_factor) and math.isfinite(stiff_factor)):
        raise SolveFailed("effective stiffness coefficient is not finite")
    K_eff = [[0.0] * n_free for _ in range(n_free)]
    for i in range(n_free):
        for j in range(n_free):
            value = _fsum((
                mass_factor * M_n[i][j],
                stiff_factor * K_n[i][j],
            ), "effective stiffness assembly")
            if not math.isfinite(value):
                raise SolveFailed(
                    "effective stiffness matrix has a non-finite entry")
            K_eff[i][j] = value
    k_eff_scale = max(
        (abs(K_eff[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_eff_scale) or not k_eff_scale > 0.0:
        raise SolveFailed(
            "effective stiffness matrix K_eff is degenerate")
    K_eff_n = _normalized_matrix(
        K_eff, k_eff_scale, "effective stiffness matrix K_eff")
    lower_eff = _cholesky(K_eff_n, "effective stiffness matrix K_eff")

    u = [0.0] * n_free
    v = [0.0] * n_free
    for (node, axis), value in initial_u.items():
        index = free_map[dofs_per_node * node + axis]
        if index >= 0:
            u[index] = value
    for (node, axis), value in initial_v.items():
        index = free_map[dofs_per_node * node + axis]
        if index >= 0:
            v[index] = value

    def load_for(step_index, time_s):
        kind, payload = schedule
        if kind == "constant":
            return payload
        if kind == "sequence":
            return payload[step_index]
        return payload(time_s)

    f0 = load_for(0, 0.0)

    # Initial acceleration from M a0 = f0 - C v0 - K u0 divided by m_scale.
    rhs_terms = [
        _sv_div_float(
            _sv_from_vector(f0), m_scale, "initial acceleration force"),
    ]
    if alpha != 0.0:
        mv = _sv_matvec(M_n, _sv_from_vector(v), "initial acceleration M v")
        rhs_terms.append(_sv_mul_float(
            mv, -alpha, "initial acceleration M v"))
    if beta_damp != 0.0:
        kv = _sv_matvec(K_n, _sv_from_vector(v), "initial acceleration K v")
        kv_term = _sv_mul_float(
            _sv_mul_float(kv, -beta_damp, "initial acceleration K v"),
            k_scale, "initial acceleration K v")
        kv_term = _sv_div_float(kv_term, m_scale, "initial acceleration K v")
        rhs_terms.append(kv_term)
    ku = _sv_matvec(K_n, _sv_from_vector(u), "initial acceleration K u")
    ku_term = _sv_mul_float(
        _sv_mul_float(ku, -1.0, "initial acceleration K u"),
        k_scale, "initial acceleration K u")
    ku_term = _sv_div_float(ku_term, m_scale, "initial acceleration K u")
    rhs_terms.append(ku_term)
    rhs_sv = _sv_add(rhs_terms, "initial acceleration right-hand side")
    a = _solve_scaled(
        lower_mass, M_n, rhs_sv, 1.0, "initial acceleration")

    def make_step(step_index, time_s, u_state, v_state, a_state, f_state):
        kinetic = _energy_scaled(
            M_n, m_scale, v_state, 0.5, "kinetic energy")
        strain = _energy_scaled(
            K_n, k_scale, u_state, 0.5, "strain energy")
        total = _fsum(
            (kinetic, strain), "total mechanical energy")
        if not math.isfinite(total):
            raise SolveFailed(
                f"step {step_index}: total energy is not finite")
        residual = _dynamic_relative_residual(
            M_n, m_scale, K_n, k_scale, alpha, beta_damp,
            u_state, v_state, a_state, f_state, f"step {step_index}")
        if not math.isfinite(residual):
            raise SolveFailed(
                f"step {step_index}: relative dynamic residual is not finite")
        if residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"step {step_index}: relative dynamic residual "
                f"{residual!r} exceeds {_RESIDUAL_LIMIT}")
        return FrameDynamicsStep(
            step_index=step_index,
            time_s=time_s,
            displacements=_full_vectors(
                u_state, free_map, n_nodes, dofs_per_node),
            velocities=_full_vectors(
                v_state, free_map, n_nodes, dofs_per_node),
            accelerations=_full_vectors(
                a_state, free_map, n_nodes, dofs_per_node),
            kinetic_energy_J=kinetic,
            strain_energy_J=strain,
            total_energy_J=total,
            relative_residual=residual,
        )

    steps = [make_step(0, 0.0, u, v, a, f0)]
    half_dt = 0.5 * dt
    quarter_dt2 = 0.25 * dt2
    for step_index in range(1, steps_count + 1):
        time_s = step_index * dt
        if not math.isfinite(time_s):
            raise SolveFailed(
                f"step {step_index}: time overflowed f64")
        u_hat = _linear_combination(
            ((u, 1.0), (v, dt), (a, quarter_dt2)),
            f"step {step_index} displacement predictor")
        v_hat = _linear_combination(
            ((v, 1.0), (a, half_dt)),
            f"step {step_index} velocity predictor")
        f = load_for(step_index, time_s)
        rhs_terms = [
            _sv_div_float(
                _sv_from_vector(f), k_eff_scale,
                f"step {step_index} force")
        ]
        m_uh = _sv_matvec(
            M_n, _sv_from_vector(u_hat),
            f"step {step_index} M u_hat")
        term = _sv_mul_float(
            m_uh, m_eff, f"step {step_index} M u_hat")
        term = _sv_mul_float(
            term, m_scale, f"step {step_index} M u_hat")
        term = _sv_div_float(
            term, k_eff_scale, f"step {step_index} M u_hat")
        rhs_terms.append(term)
        if alpha != 0.0:
            term = _sv_mul_float(
                m_uh, alpha, f"step {step_index} alpha M u_hat")
            term = _sv_mul_float(
                term, c_eff, f"step {step_index} alpha M u_hat")
            term = _sv_mul_float(
                term, m_scale, f"step {step_index} alpha M u_hat")
            term = _sv_div_float(
                term, k_eff_scale, f"step {step_index} alpha M u_hat")
            rhs_terms.append(term)
            m_vh = _sv_matvec(
                M_n, _sv_from_vector(v_hat),
                f"step {step_index} M v_hat")
            term = _sv_mul_float(
                m_vh, -alpha, f"step {step_index} M v_hat")
            term = _sv_mul_float(
                term, m_scale, f"step {step_index} M v_hat")
            term = _sv_div_float(
                term, k_eff_scale, f"step {step_index} M v_hat")
            rhs_terms.append(term)
        if beta_damp != 0.0:
            k_uh = _sv_matvec(
                K_n, _sv_from_vector(u_hat),
                f"step {step_index} K u_hat")
            term = _sv_mul_float(
                k_uh, beta_damp, f"step {step_index} K u_hat")
            term = _sv_mul_float(
                term, c_eff, f"step {step_index} K u_hat")
            term = _sv_mul_float(
                term, k_scale, f"step {step_index} K u_hat")
            term = _sv_div_float(
                term, k_eff_scale, f"step {step_index} K u_hat")
            rhs_terms.append(term)
            k_vh = _sv_matvec(
                K_n, _sv_from_vector(v_hat),
                f"step {step_index} K v_hat")
            term = _sv_mul_float(
                k_vh, -beta_damp, f"step {step_index} K v_hat")
            term = _sv_mul_float(
                term, k_scale, f"step {step_index} K v_hat")
            term = _sv_div_float(
                term, k_eff_scale, f"step {step_index} K v_hat")
            rhs_terms.append(term)
        rhs_sv = _sv_add(
            rhs_terms, f"step {step_index} effective right-hand side")
        u_new = _solve_scaled(
            lower_eff, K_eff_n, rhs_sv, 1.0,
            f"step {step_index} displacement update")
        difference = [
            _fsum((new, -hat), f"step {step_index} acceleration difference")
            for new, hat in zip(u_new, u_hat)
        ]
        a_new = _linear_combination(
            ((difference, m_eff),),
            f"step {step_index} acceleration")
        v_new = _linear_combination(
            ((v_hat, 1.0), (a_new, half_dt)),
            f"step {step_index} velocity")
        steps.append(make_step(
            step_index, time_s, u_new, v_new, a_new, f))
        u, v, a = u_new, v_new, a_new

    max_residual = max(
        (step.relative_residual for step in steps), default=0.0)
    return FrameDynamicsResult(
        dimension=dimension,
        n_nodes=n_nodes,
        n_members=len(records),
        n_dofs=n_dofs,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        dt_s=dt,
        n_steps=steps_count,
        rayleigh_alpha_s_inv=alpha,
        rayleigh_beta_s=beta_damp,
        total_mass_kg=total_mass,
        max_relative_residual=max_residual,
        steps=tuple(steps),
    )


def solve_frame_dynamics_2d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        dt_s,
        n_steps,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> FrameDynamicsResult:
    """Solve the transient dynamics of a 2D Euler-Bernoulli frame.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember2D`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"rz"`` or
    ``0, 1, 2``.  The returned history contains step 0 at ``t = 0`` and
    ``n_steps`` subsequent Newmark steps, so ``len(steps)`` is
    ``n_steps + 1``.  At most :data:`DENSE_DOF_LIMIT` free DOFs and
    :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_frame_dynamics(
        2, nodes, members, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)


def solve_frame_dynamics_3d(
        nodes,
        members,
        *,
        fixed_dofs=(),
        dt_s,
        n_steps,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> FrameDynamicsResult:
    """Solve the transient dynamics of a 3D Euler-Bernoulli frame.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember3D`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0.0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"z"``, ``"rx"``,
    ``"ry"``, ``"rz"`` or ``0..5``.  The returned history contains step 0 at
    ``t = 0`` and ``n_steps`` subsequent Newmark steps, so ``len(steps)`` is
    ``n_steps + 1``.  At most :data:`DENSE_DOF_LIMIT` free DOFs and
    :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_frame_dynamics(
        3, nodes, members, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)
