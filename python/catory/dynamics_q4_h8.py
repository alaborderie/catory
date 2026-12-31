"""Transient dynamics of 2D Q4 quadrilaterals and 3D H8 hexahedra.

The module is a pure-standard-library dense implicit Newmark-beta solver for
small and moderate meshes.  It reuses the exact Q4 2x2 and H8 2x2x2 Gauss
quadrature of :mod:`catory.modal_q4` and :mod:`catory.modal_h8`, including
their recentered and length-scaled element geometry, consistent and row-sum
lumped mass formulations, and rigid-body rank checks per connected component.
The Q4 stiffness uses the dimensionless ``E = 1`` constitutive matrix and the
H8 stiffness uses dimensionless Lame coefficients, both combined with the
material scale through ``frexp``/``ldexp``.

The free equations of motion

    M_ff a + C_ff v + K_ff u = f(t),       C_ff = alpha M_ff + beta K_ff

are integrated with the average-acceleration Newmark scheme (``beta = 1/4``,
``gamma = 1/2``).  The initial acceleration is obtained from the exact dynamic
equilibrium at ``t = 0`` and the effective stiffness

    K_eff = (4 / dt^2) M_ff + (2 / dt) C_ff + K_ff

is factorised once by normalized Cholesky and reused at every step.

Scaling and hardening
---------------------
Both ``K_ff`` and ``M_ff`` are normalized and Cholesky-checked before any time
step, in both 2D and 3D.  Every ``(i, j)`` entry of the normalized stiffness,
mass and effective stiffness is checked against the normal f64 floor before
Cholesky.  All right-hand sides, energies and dynamic residuals use
``frexp``/``ldexp`` scaled vectors that reject mixed-scale underflow in both
``_sv_from_vector`` and ``_sv_add``.  Supports are homogeneous; non-zero
prescribed values are refused before any float conversion.  The dense solver
is limited to 240 free DOFs and 2000 time steps.  VTU/PVD export is atomic and
hardened against symbolic links, non-regular targets, XML control characters
and the shared heavy lock.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET

from .errors import ModelError, OutputError, SolveFailed
from .h8 import MeshH8, _validate_mesh_h8, box_h8
from .modal_q4 import (
    _check_rigid_body_constraints as _check_q4_rigid_body,
    _element_geometry as _q4_element_geometry,
    _element_mass as _q4_element_mass,
    _element_stiffness as _q4_element_stiffness,
    _index_value,
    _scaled_power_product,
    _scaled_product_product,
)
from .modal_h8 import (
    _check_rigid_body_constraints as _check_h8_rigid_body,
    _element_geometry as _h8_element_geometry,
    _element_mass as _h8_element_mass,
)
from .q4 import MeshQ4, _elastic_matrix_unit, _validate_mesh_q4, rectangle_q4

DENSE_DOF_LIMIT = 240
MAX_STEPS = 2000
VTK_QUAD = 9
VTK_HEXAHEDRON = 12

_RESIDUAL_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_JSON_COUNTER_LIMIT = 10**9
_MIN_NORMAL = sys.float_info.min
_SUBNORMAL_STIFFNESS_FLOOR = sys.float_info.min * 1e6
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")


# ---------------------------------------------------------------------------
# Strict validation helpers
# ---------------------------------------------------------------------------

def _number(value, name):
    """Finite float, refusing booleans and never echoing huge inputs."""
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


def _validate_json_payload(payload, label):
    """Recursively validate counters and finite numbers of a JSON payload."""
    if isinstance(payload, bool):
        raise ModelError(f"{label} contains an unsupported JSON value")
    if isinstance(payload, int):
        if not 0 <= payload <= _JSON_COUNTER_LIMIT:
            raise ModelError(
                f"{label} contains an integer counter outside 0..10**9")
        return
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ModelError(f"{label} contains a non-finite number")
        return
    if isinstance(payload, str):
        return
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if not isinstance(key, str):
                raise ModelError(f"{label} contains a non-string key")
            _validate_json_payload(value, f"{label}.{key}")
        return
    if isinstance(payload, (tuple, list)):
        for value in payload:
            _validate_json_payload(value, label)
        return
    raise ModelError(f"{label} contains an unsupported JSON value")


def _fsum(terms, label):
    """Protected ``math.fsum`` converting numeric failures to ``SolveFailed``."""
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _require_zero(value, label):
    """Refuse a non-zero homogeneous value without calling ``float``."""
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


def _axis_index(raw_axis, dim):
    if isinstance(raw_axis, str):
        allowed = ("x", "y") if dim == 2 else ("x", "y", "z")
        if raw_axis not in allowed:
            raise ModelError(f"axis must be one of {allowed}")
        return allowed.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y' or 0..{dim - 1} "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y' or 0..{dim - 1} "
            f"({type(raw_axis).__name__})") from None
    if axis not in range(dim):
        raise ModelError(f"axis must be 0..{dim - 1}")
    return int(axis)


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _index_value(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis, dim)
    return node, axis


def _fixed_dofs_from(raw, n_nodes, dim):
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        entries = []
        for key, value in raw.items():
            dof = _dof_from_entry(key, n_nodes, dim, "fixed_dofs")
            _require_zero(value, "fixed displacement")
            entries.append(dof)
    else:
        try:
            entries = list(raw)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
    fixed = set()
    for entry in entries:
        fixed.add(_dof_from_entry(entry, n_nodes, dim, "fixed_dofs"))
    return fixed


def _field_mapping(values, n_nodes, fixed, dim, label):
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(
            values, Mapping):
        raise ModelError(f"{label} must be a mapping of (node, axis) to values")
    parsed = {}
    for key, value in values.items():
        dof = _dof_from_entry(key, n_nodes, dim, label)
        if dof in fixed:
            _require_zero(value, f"{label} on fixed DOF")
            parsed[dof] = 0.0
        else:
            parsed[dof] = _number(value, label)
    return parsed


def _force_vector(raw, n_nodes, free_map, n_free, dim):
    if not isinstance(raw, Mapping):
        raise ModelError("force history entries must be mappings")
    forces = [0.0] * n_free
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, "nodal_forces")
        number = _number(value, "nodal_forces")
        index = free_map[dim * node + axis]
        if index >= 0:
            total = forces[index] + number
            if not math.isfinite(total):
                raise ModelError("nodal_forces sum is not finite")
            forces[index] = total
    return forces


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
        raise ModelError(f"n_steps must be between 1 and {MAX_STEPS}")
    return int(value)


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
        nodal_forces, force_history, n_steps, n_nodes, free_map, n_free, dim):
    if nodal_forces is not None and force_history is not None:
        raise ModelError("nodal_forces and force_history are mutually exclusive")
    if nodal_forces is not None:
        if not isinstance(nodal_forces, Mapping):
            raise ModelError("nodal_forces must be a mapping or None")
        constant = _force_vector(
            nodal_forces, n_nodes, free_map, n_free, dim)
        return ("constant", constant)
    if force_history is not None:
        if callable(force_history):
            def load_callable(time_s, _fn=force_history):
                return _force_vector(
                    _fn(time_s), n_nodes, free_map, n_free, dim)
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
                raise ModelError("force_history entries must be mappings")
            vectors.append(_force_vector(
                entry, n_nodes, free_map, n_free, dim))
        return ("sequence", vectors)
    zero = [0.0] * n_free
    return ("constant", zero)


# ---------------------------------------------------------------------------
# Scaled-vector arithmetic
# ---------------------------------------------------------------------------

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
        if abs(scaled) < _MIN_NORMAL:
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
    normalized = []
    for value in values:
        if value == 0.0:
            normalized.append(0.0)
            continue
        if shift == 0:
            scaled = value
        else:
            try:
                scaled = math.ldexp(value, -shift)
            except OverflowError:
                raise SolveFailed(f"{label} scaling overflowed f64") from None
        if abs(scaled) < sys.float_info.min:
            raise SolveFailed(
                f"{label} dynamic range underflows f64 precision")
        normalized.append(scaled)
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
            if abs(aligned) < _MIN_NORMAL:
                raise SolveFailed(
                    f"{label} dynamic range underflows f64 precision; "
                    "mixed-scale components cannot be combined without loss")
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
        raise ModelError("the mesh has no free DOF to solve")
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


# ---------------------------------------------------------------------------
# Linear algebra and energy diagnostics
# ---------------------------------------------------------------------------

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


def _normalized_matrix(matrix, scale, label):
    if not math.isfinite(scale) or not scale > 0.0:
        raise ModelError(f"{label} is degenerate")
    if scale < _MIN_NORMAL:
        raise SolveFailed(
            f"{label} scale underflowed to subnormal precision")
    normalized = [[0.0] * len(matrix) for _ in range(len(matrix))]
    for i, row in enumerate(matrix):
        target = normalized[i]
        for j, value in enumerate(row):
            if not math.isfinite(value):
                raise SolveFailed(f"assembled {label} has non-finite entries")
            scaled = value / scale
            if not math.isfinite(scaled):
                raise SolveFailed(f"normalized {label} is not finite")
            if value != 0.0 and abs(scaled) < _MIN_NORMAL:
                raise SolveFailed(
                    f"normalized {label} entry ({i}, {j}) underflowed to "
                    "subnormal precision before Cholesky")
            target[j] = scaled
    return normalized


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = 0.5 * _fsum((matrix[i][j], matrix[j][i]), label)
            result[i][j] = value
            result[j][i] = value
    return result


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


# ---------------------------------------------------------------------------
# Element matrices
# ---------------------------------------------------------------------------

def _h8_elastic_unit(poisson):
    """Dimensionless Lame coefficients with E = 1."""
    try:
        denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
        lam = poisson / denominator
        mu = 1.0 / (2.0 * (1.0 + poisson))
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "elastic constants are outside the finite f64 range") from None
    if not (math.isfinite(lam) and math.isfinite(mu)):
        raise ModelError(
            "elastic constants are outside the finite f64 range")
    if not mu > 0.0:
        raise ModelError(
            "elastic shear modulus is zero or subnormal for this material")
    return lam, mu


def _h8_element_stiffness(gauss, length_scale, young, lam, mu, element_index):
    d_scale = max(abs(lam), abs(mu))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise ModelError(
            f"element {element_index} has degenerate constitutive matrix")
    dn_lam = lam / d_scale
    dn_mu = mu / d_scale
    d11 = dn_lam + 2.0 * dn_mu
    d12 = dn_lam
    d44 = dn_mu
    dimless = [[0.0] * 24 for _ in range(24)]
    try:
        for _shape, dndx, dndy, dndz, det_hat in gauss:
            b = [[0.0] * 24 for _ in range(6)]
            for k in range(8):
                i0 = 3 * k
                i1 = i0 + 1
                i2 = i0 + 2
                dx = dndx[k]
                dy = dndy[k]
                dz = dndz[k]
                b[0][i0] = dx
                b[1][i1] = dy
                b[2][i2] = dz
                b[3][i0] = dy
                b[3][i1] = dx
                b[4][i1] = dz
                b[4][i2] = dy
                b[5][i0] = dz
                b[5][i2] = dx
            db = [[0.0] * 24 for _ in range(6)]
            for j in range(24):
                b0 = b[0][j]
                b1 = b[1][j]
                b2 = b[2][j]
                db[0][j] = d11 * b0 + d12 * (b1 + b2)
                db[1][j] = d11 * b1 + d12 * (b0 + b2)
                db[2][j] = d11 * b2 + d12 * (b0 + b1)
                db[3][j] = d44 * b[3][j]
                db[4][j] = d44 * b[4][j]
                db[5][j] = d44 * b[5][j]
            for i in range(24):
                row_b = [b[r][i] for r in range(6)]
                if all(value == 0.0 for value in row_b):
                    continue
                row = dimless[i]
                for j in range(24):
                    value = (
                        row_b[0] * db[0][j] + row_b[1] * db[1][j]
                        + row_b[2] * db[2][j] + row_b[3] * db[3][j]
                        + row_b[4] * db[4][j] + row_b[5] * db[5][j])
                    row[j] += det_hat * value
    except OverflowError:
        raise SolveFailed(
            f"element {element_index} stiffness calculation overflowed f64"
        ) from None

    lm, le = math.frexp(length_scale)
    ym, ye = math.frexp(young)
    dm, de = math.frexp(d_scale)
    scale_m = lm * ym * dm
    scale_e = le + ye + de
    stiffness = [[0.0] * 24 for _ in range(24)]
    max_entry = 0.0
    message = (
        f"element {element_index} stiffness is outside the finite f64 range")
    for i in range(24):
        for j in range(i, 24):
            value = 0.5 * (dimless[i][j] + dimless[j][i])
            if value == 0.0:
                scaled = 0.0
            else:
                vm, ve = math.frexp(value)
                try:
                    scaled = math.ldexp(vm * scale_m, ve + scale_e)
                except OverflowError:
                    raise ModelError(message) from None
            if not math.isfinite(scaled):
                raise ModelError(message)
            stiffness[i][j] = scaled
            stiffness[j][i] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise ModelError(message)
    if max_entry < _SUBNORMAL_STIFFNESS_FLOOR:
        raise SolveFailed(
            f"element {element_index} stiffness is subnormal or zero "
            f"(max entry {max_entry!r})")
    return stiffness


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Q4H8DynamicStep:
    """Immutable state at one time step, including step 0 at ``t = 0``.

    ``displacements``, ``velocities`` and ``accelerations`` hold all nodes in
    order as ``(ux, uy)`` pairs for Q4 or ``(ux, uy, uz)`` triples for H8.
    Energies are in J, ``time_s`` in s and ``relative_residual`` is the
    normalized infinity-norm dynamic equilibrium residual at the step.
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
                raise ModelError(f"invalid {name} storage") from None
            if not rows:
                raise ModelError(f"{name} must contain at least one node")
            clean = []
            for row in rows:
                if not isinstance(row, (tuple, list)):
                    raise ModelError(f"{name} rows must be component tuples")
                if width is None:
                    width = len(row)
                    if width not in (2, 3):
                        raise ModelError(
                            f"{name} rows must have 2 or 3 components")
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
        payload = {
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
        _validate_json_payload(payload, "Q4H8DynamicStep")
        return payload


@dataclass(frozen=True)
class Q4H8TransientResult:
    """Result of a 2D Q4 or 3D H8 transient dynamic analysis."""

    dimension: int
    element_type: str
    n_nodes: int
    n_elements: int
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
        _validate_result(self)
        payload = {
            "dimension": self.dimension,
            "element_type": self.element_type,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "dt_s": self.dt_s,
            "n_steps": self.n_steps,
            "rayleigh_alpha_s_inv": self.rayleigh_alpha_s_inv,
            "rayleigh_beta_s": self.rayleigh_beta_s,
            "total_mass_kg": self.total_mass_kg,
            "max_relative_residual": self.max_relative_residual,
            "steps": [step.to_dict() for step in self.steps],
        }
        _validate_json_payload(payload, "Q4H8TransientResult")
        return payload

    def write_vtu(self, mesh, path, step_index=-1):
        """Write one time step as VTK XML using type 9 (Q4) or 12 (H8)."""
        _validate_result(self)
        if self.dimension == 2:
            if not isinstance(mesh, MeshQ4):
                raise ModelError("mesh must be a catory.MeshQ4")
            points, cells = _validate_mesh_q4(mesh)
        else:
            if not isinstance(mesh, MeshH8):
                raise ModelError("mesh must be a catory.MeshH8")
            points, cells = _validate_mesh_h8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError(
                f"mesh size does not match the {self.element_type} result")
        if isinstance(step_index, bool):
            raise ModelError(
                f"step_index must be an integer "
                f"({type(step_index).__name__})")
        try:
            index = operator.index(step_index)
        except TypeError:
            raise ModelError(
                f"step_index must be an integer "
                f"({type(step_index).__name__})") from None
        if not -len(self.steps) <= index < len(self.steps):
            raise ModelError(
                f"step_index is out of range -{len(self.steps)}.."
                f"{len(self.steps) - 1}")
        step = self.steps[index]
        step.to_dict()
        target, parent_dir = _prepare_output_path(path, "VTU")
        root = _build_vtu_root(points, cells, step, self.dimension)
        _write_vtu_atomic(target, parent_dir, root)

    def write_pvd(self, mesh, path):
        """Write a ParaView PVD collection and one VTU frame per step."""
        _validate_result_header(self)
        if self.dimension == 2:
            if not isinstance(mesh, MeshQ4):
                raise ModelError("mesh must be a catory.MeshQ4")
            points, cells = _validate_mesh_q4(mesh)
        else:
            if not isinstance(mesh, MeshH8):
                raise ModelError("mesh must be a catory.MeshH8")
            points, cells = _validate_mesh_h8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError(
                f"mesh size does not match the {self.element_type} result")
        target, parent = _prepare_output_path(path, "PVD", pvd=True)
        try:
            steps = tuple(self.steps)
        except TypeError:
            raise OutputError("invalid transient history") from None
        if not steps or len(steps) != self.n_steps + 1:
            raise OutputError("invalid transient history")
        prepared_steps = []
        previous_time = None
        for expected, step in enumerate(steps):
            if not isinstance(step, Q4H8DynamicStep):
                raise OutputError(
                    f"invalid transient step at index {expected}")
            if type(step.step_index) is not int or step.step_index != expected:
                raise OutputError(
                    f"invalid transient step at index {expected}")
            time_val = step.time_s
            if (isinstance(time_val, bool)
                    or not isinstance(time_val, (int, float))):
                raise OutputError(
                    f"invalid transient time at step {step.step_index}")
            try:
                time_f = float(time_val)
            except (OverflowError, ValueError):
                raise OutputError(
                    f"invalid transient time at step {step.step_index}") from None
            if not math.isfinite(time_f) or time_f < 0.0:
                raise OutputError(
                    f"invalid transient time at step {step.step_index}")
            if previous_time is not None and not time_f > previous_time:
                raise OutputError(
                    f"non-increasing transient chronology at step "
                    f"{step.step_index}")
            previous_time = time_f
            payload = step.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise OutputError(
                    "step displacement count does not match n_nodes")
            width = 2 if self.dimension == 2 else 3
            for name in ("displacements", "velocities", "accelerations"):
                for row in payload[name]:
                    if len(row) != width:
                        raise OutputError(
                            f"step {name} width does not match dimension")
            prepared_steps.append((step, time_f))

        series = ET.Element(
            "VTKFile", type="Collection", version="0.1",
            byte_order="LittleEndian")
        collection = ET.SubElement(series, "Collection")
        gen_dir_name = f"{target.stem}_vtu_{uuid.uuid4().hex[:12]}"
        frame_dir = parent / gen_dir_name
        _check_output_target(frame_dir, "PVD", allow_directory=True)
        frame_specs = []
        for step, time_f in prepared_steps:
            frame_name = f"step_{step.step_index:06d}.vtu"
            frame_specs.append((frame_name, step))
            ET.SubElement(
                collection, "DataSet", timestep=repr(time_f), group="",
                part="0", file=f"{gen_dir_name}/{frame_name}")

        pvd_temp = None
        dir_created = False
        try:
            frame_dir.mkdir(exist_ok=False)
            dir_created = True
            for frame_name, step in frame_specs:
                root = _build_vtu_root(
                    points, cells, step, self.dimension)
                ET.ElementTree(root).write(
                    frame_dir / frame_name, encoding="utf-8",
                    xml_declaration=True)
            with tempfile.NamedTemporaryFile(
                    mode="wb", dir=parent, prefix=f".{target.name}.",
                    suffix=".tmp", delete=False) as handle:
                pvd_temp = Path(handle.name)
                ET.ElementTree(series).write(
                    handle, encoding="utf-8", xml_declaration=True)
                handle.flush()
            _check_output_target(target, "PVD")
            _check_output_target(
                frame_dir, "PVD", allow_directory=True)
            old_dirs = _collect_owned_old_pvd_dirs(
                target, parent, gen_dir_name)
            os.replace(pvd_temp, target)
            pvd_temp = None
            for old_dir in old_dirs:
                shutil.rmtree(old_dir, ignore_errors=True)
        except BaseException:
            if pvd_temp is not None:
                try:
                    pvd_temp.unlink()
                except OSError:
                    pass
            if dir_created:
                shutil.rmtree(frame_dir, ignore_errors=True)
            raise
        return target


def _validate_result_header(result):
    if not isinstance(result, Q4H8TransientResult):
        raise ModelError("invalid Q4/H8 transient result object")
    if (isinstance(result.dimension, bool)
            or not isinstance(result.dimension, int)
            or result.dimension not in (2, 3)):
        raise ModelError("dimension must be 2 or 3")
    expected_element = "Q4" if result.dimension == 2 else "H8"
    if not isinstance(result.element_type, str) or (
            result.element_type != expected_element):
        raise ModelError(
            "element_type must match the result dimension (Q4 or H8)")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _json_counter(getattr(result, name), name)
    _json_counter(result.n_steps, "n_steps", minimum=1)
    if not isinstance(result.mass_formulation, str) or (
            result.mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped'")
    dt = _finite_json_number(result.dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    alpha = _finite_json_number(
        result.rayleigh_alpha_s_inv, "rayleigh_alpha_s_inv")
    beta = _finite_json_number(
        result.rayleigh_beta_s, "rayleigh_beta_s")
    if alpha < 0.0 or beta < 0.0:
        raise ModelError(
            "Rayleigh damping coefficients must be non-negative")
    total_mass = _finite_json_number(result.total_mass_kg, "total_mass_kg")
    if not total_mass > 0.0:
        raise ModelError("total_mass_kg must be greater than zero")
    max_residual = _finite_json_number(
        result.max_relative_residual, "max_relative_residual")
    if max_residual < 0.0:
        raise ModelError("max_relative_residual must be non-negative")


def _validate_result(result):
    _validate_result_header(result)
    try:
        steps = tuple(result.steps)
    except TypeError:
        raise ModelError("invalid steps storage") from None
    if len(steps) != result.n_steps + 1:
        raise ModelError("steps must contain n_steps + 1 entries")
    width = 2 if result.dimension == 2 else 3
    for step in steps:
        if not isinstance(step, Q4H8DynamicStep):
            raise ModelError(
                "steps must contain Q4H8DynamicStep values")
        payload = step.to_dict()
        if len(payload["displacements"]) != result.n_nodes:
            raise ModelError(
                "step displacement count does not match n_nodes")
        for name in ("displacements", "velocities", "accelerations"):
            for row in payload[name]:
                if len(row) != width:
                    raise ModelError(
                        f"step {name} width does not match dimension")


# ---------------------------------------------------------------------------
# Output path hardening and VTU construction
# ---------------------------------------------------------------------------

def _valid_xml_text(text):
    if not isinstance(text, str) or not text or not text.strip():
        return False
    for ch in text:
        code = ord(ch)
        if (code < 0x20 or code == 0x7F
                or 0xD800 <= code <= 0xDFFF
                or code in (0xFFFE, 0xFFFF)):
            return False
    return True


def _canonical_path(raw):
    abs_path = os.path.abspath(raw)
    abs_path = os.path.normpath(abs_path)
    while abs_path.startswith("//"):
        abs_path = "/" + abs_path[2:]
    return Path(abs_path).resolve(strict=False)


def _check_output_target(target, label, *, allow_directory=False):
    """Refuse symbolic links anywhere on target/ancestors and lock collisions."""
    if target.is_symlink() or any(
            parent.is_symlink() for parent in target.parents):
        raise ModelError(
            f"refusing to write {label} through a symbolic link")
    lock = _canonical_path(os.fspath(_HEAVY_LOCK))
    normalized = _canonical_path(os.fspath(target))
    if normalized == lock or lock in normalized.parents:
        raise ModelError(
            f"refusing to write {label} over the heavy lock "
            "/tmp/catory-heavy.lock")
    parent_dir = target.parent
    try:
        parent_stat = os.lstat(parent_dir)
    except OSError:
        raise ModelError(
            f"{label} parent directory does not exist") from None
    if not stat.S_ISDIR(parent_stat.st_mode):
        raise ModelError(f"{label} parent path is not a directory")
    try:
        target_stat = os.lstat(target)
    except FileNotFoundError:
        target_stat = None
    except OSError:
        raise ModelError(f"unable to inspect {label} target path") from None
    if target_stat is not None:
        if stat.S_ISLNK(target_stat.st_mode):
            raise ModelError(
                f"refusing to write {label} through a symbolic link")
        if not stat.S_ISREG(target_stat.st_mode):
            if stat.S_ISDIR(target_stat.st_mode) and allow_directory:
                pass
            elif stat.S_ISDIR(target_stat.st_mode):
                raise ModelError(f"{label} output path is a directory")
            else:
                raise ModelError(
                    f"refusing to overwrite non-regular {label} target")
    try:
        if (lock.exists() and target_stat is not None
                and os.path.samefile(target, lock)):
            raise ModelError(
                f"refusing to write {label} over the heavy lock "
                "/tmp/catory-heavy.lock")
    except OSError:
        pass


def _collect_owned_old_pvd_dirs(target, parent, gen_dir_name):
    """Return old frame dirs safely owned by the existing PVD file."""
    try:
        existing_stat = os.lstat(target)
    except OSError:
        return []
    if (not stat.S_ISREG(existing_stat.st_mode)
            or existing_stat.st_nlink != 1):
        return []
    try:
        old_tree = ET.parse(target)
    except (ET.ParseError, OSError):
        return []
    datasets = old_tree.findall(".//DataSet")
    if not datasets:
        return []
    referenced = None
    basenames = set()
    prefix = f"{target.stem}_vtu_"
    for ds in datasets:
        rel_file = ds.get("file")
        if not isinstance(rel_file, str) or "/" not in rel_file:
            return []
        parts = rel_file.split("/")
        if len(parts) != 2:
            return []
        dir_name, base_name = parts
        if (not dir_name or dir_name in (".", "..")
                or dir_name == gen_dir_name
                or not dir_name.startswith(prefix)):
            return []
        if (not base_name or base_name in (".", "..")
                or not base_name.endswith(".vtu")):
            return []
        if referenced is None:
            referenced = dir_name
        elif referenced != dir_name:
            return []
        basenames.add(base_name)
    if referenced is None:
        return []
    candidate = parent / referenced
    if candidate.parent != parent:
        return []
    try:
        candidate_stat = os.lstat(candidate)
    except OSError:
        return []
    if (stat.S_ISLNK(candidate_stat.st_mode)
            or not stat.S_ISDIR(candidate_stat.st_mode)):
        return []
    try:
        entries = list(os.scandir(candidate))
    except OSError:
        return []
    names = set()
    for entry in entries:
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            return []
        if not entry.name.endswith(".vtu"):
            return []
        names.add(entry.name)
    if names != basenames:
        return []
    return [candidate]


def _prepare_output_path(path, label, *, pvd=False):
    try:
        raw_path = os.fspath(path)
    except (TypeError, ValueError):
        raise ModelError("path must be a filesystem path") from None
    if not isinstance(raw_path, str):
        raise ModelError("path must be a text filesystem path")
    if raw_path.startswith("//"):
        raise ModelError("output path must not start with '//'")
    if not _valid_xml_text(raw_path):
        raise ModelError(
            f"{label} path must not be empty or contain control characters")
    if raw_path.endswith("/"):
        raise ModelError(f"invalid {label} output path")
    target = Path(raw_path)
    if not target.name or target.name in (".", ".."):
        raise ModelError(f"{label} target must be a regular file path")
    if pvd and not _valid_xml_text(target.stem):
        raise ModelError("invalid PVD output path")
    _check_output_target(target, label)
    return target, target.parent


def _build_vtu_root(points, cells, step, dimension):
    is_quad = dimension == 2
    root = ET.Element(
        "VTKFile", type="UnstructuredGrid", version="0.1",
        byte_order="LittleEndian")
    grid = ET.SubElement(root, "UnstructuredGrid")
    fields = ET.SubElement(grid, "FieldData")
    for name, value in (
            ("step", float(step.step_index)),
            ("time_s", float(step.time_s)),
            ("kinetic_energy_J", float(step.kinetic_energy_J)),
            ("strain_energy_J", float(step.strain_energy_J)),
            ("total_energy_J", float(step.total_energy_J))):
        array = ET.SubElement(
            fields, "DataArray", type="Float64", Name=name,
            NumberOfTuples="1", format="ascii")
        array.text = repr(value)
    piece = ET.SubElement(
        grid, "Piece", NumberOfPoints=str(len(points)),
        NumberOfCells=str(len(cells)))
    point_parent = ET.SubElement(piece, "PointData")
    for name, attr in (
            ("displacement_m", "displacements"),
            ("velocity_m_s", "velocities"),
            ("acceleration_m_s2", "accelerations")):
        rows = getattr(step, attr)
        array = ET.SubElement(
            point_parent, "DataArray",
            {"type": "Float64", "Name": name,
             "NumberOfComponents": "3", "ComponentName0": "X",
             "ComponentName1": "Y", "ComponentName2": "Z",
             "format": "ascii"})
        if is_quad:
            array.text = "\n" + "\n".join(
                f"{row[0]!r} {row[1]!r} 0.0" for row in rows) + "\n"
        else:
            array.text = "\n" + "\n".join(
                " ".join(map(repr, row)) for row in rows) + "\n"
    ET.SubElement(piece, "CellData")
    points_array = ET.SubElement(
        ET.SubElement(piece, "Points"), "DataArray",
        {"type": "Float64", "Name": "points",
         "NumberOfComponents": "3", "format": "ascii"})
    if is_quad:
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} 0.0" for x, y in points) + "\n"
    else:
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} {z!r}" for x, y, z in points) + "\n"
    cell_arrays = ET.SubElement(piece, "Cells")
    connectivity = ET.SubElement(
        cell_arrays, "DataArray",
        {"type": "Int64", "Name": "connectivity", "format": "ascii"})
    connectivity.text = "\n" + "\n".join(
        " ".join(map(str, cell)) for cell in cells) + "\n"
    offsets = ET.SubElement(
        cell_arrays, "DataArray",
        {"type": "Int64", "Name": "offsets", "format": "ascii"})
    width = 4 if is_quad else 8
    offsets.text = "\n" + "\n".join(
        str(width * (i + 1)) for i in range(len(cells))) + "\n"
    kinds = ET.SubElement(
        cell_arrays, "DataArray",
        {"type": "UInt8", "Name": "types", "format": "ascii"})
    vtk_type = VTK_QUAD if is_quad else VTK_HEXAHEDRON
    kinds.text = "\n" + "\n".join(str(vtk_type) for _ in cells) + "\n"
    return root


def _write_vtu_atomic(target, parent_dir, root):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=parent_dir, prefix=f".{target.name}.",
                suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            ET.ElementTree(root).write(
                handle, encoding="utf-8", xml_declaration=True)
            handle.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError:
        raise ModelError("could not write the VTU file") from None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Assembly and solver
# ---------------------------------------------------------------------------

def _assemble_matrices(dimension, geometries, young, poisson, density,
                       thickness, plane_strain, mass_formulation, free_map,
                       n_free):
    if dimension == 2:
        c11, c12, c33 = _elastic_matrix_unit(poisson, plane_strain)
    else:
        lam, mu = _h8_elastic_unit(poisson)
    stiffness_terms = [{} for _ in range(n_free)]
    mass_buckets = [{} for _ in range(n_free)]

    def add_term(buckets, row, column, value):
        bucket = buckets[row].get(column)
        if bucket is None:
            buckets[row][column] = [value]
        else:
            bucket.append(value)

    for element_index, (cell, length_scale, gauss) in enumerate(geometries):
        if dimension == 2:
            stiffness = _q4_element_stiffness(
                gauss, thickness, young, c11, c12, c33, element_index)
            mass = _q4_element_mass(
                gauss, length_scale, thickness, density, mass_formulation,
                element_index)
            local_size = 8
        else:
            stiffness = _h8_element_stiffness(
                gauss, length_scale, young, lam, mu, element_index)
            mass = _h8_element_mass(
                gauss, length_scale, density, mass_formulation, element_index)
            local_size = 24
        local_free = []
        for node in cell:
            base = dimension * node
            for axis in range(dimension):
                local_free.append(free_map[base + axis])
        for i in range(local_size):
            gi = local_free[i]
            if gi < 0:
                continue
            K_row = stiffness[i]
            M_row = mass[i]
            row_k = stiffness_terms[gi]
            row_m = mass_buckets[gi]
            for j in range(local_size):
                gj = local_free[j]
                if gj < 0:
                    continue
                bucket = row_k.get(gj)
                if bucket is None:
                    row_k[gj] = [K_row[j]]
                else:
                    bucket.append(K_row[j])
                bucket = row_m.get(gj)
                if bucket is None:
                    row_m[gj] = [M_row[j]]
                else:
                    bucket.append(M_row[j])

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


def _solve_transient(
        dimension, mesh, young_Pa, poisson, density_kg_m3, thickness_m,
        plane_strain, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history):
    dt, steps_count, alpha, beta_damp, dt2, m_eff, c_eff = (
        _validate_common_options(
            mass_formulation, dt_s, n_steps, rayleigh_alpha, rayleigh_beta))

    if dimension == 2:
        if not isinstance(plane_strain, bool):
            raise ModelError(
                f"plane_strain must be True or False "
                f"({type(plane_strain).__name__})")
        thick = _number(thickness_m, "thickness_m")
        if not thick > 0.0:
            raise ModelError("thickness_m must be greater than zero")
    else:
        thick = None

    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if dimension == 2:
        if plane_strain:
            if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
                raise ModelError(
                    "poisson is too close to the singular limits -1 or 0.5 "
                    "for plane strain")
        elif not (1.0 + nu >= 1e-6 and 1.0 - nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 1 "
                "for plane stress")
    elif not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")

    if dimension == 2:
        points, cells = _validate_mesh_q4(mesh)
    else:
        points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    n_dofs = dimension * n_nodes

    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, dimension)
    free_map = [-1] * n_dofs
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dimension):
            if (node, axis) in fixed:
                continue
            free_map[dimension * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("transient dynamics needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python Q4/H8 "
            f"transient solver limit of {DENSE_DOF_LIMIT} free DOFs")

    if dimension == 2:
        _check_q4_rigid_body(points, cells, fixed)
    else:
        _check_h8_rigid_body(points, cells, fixed)

    initial_u = {}
    if initial_displacements is not None:
        initial_u = _field_mapping(
            initial_displacements, n_nodes, fixed, dimension,
            "initial_displacements")
    initial_v = {}
    if initial_velocities is not None:
        initial_v = _field_mapping(
            initial_velocities, n_nodes, fixed, dimension,
            "initial_velocities")

    schedule = _load_schedule(
        nodal_forces, force_history, steps_count, n_nodes, free_map, n_free,
        dimension)

    geometries = []
    volume_terms = []
    for element_index, cell in enumerate(cells):
        if dimension == 2:
            length_scale, gauss = _q4_element_geometry(
                points, cell, element_index)
            for _shape, _dx, _dy, det_hat in gauss:
                volume_terms.append(_scaled_power_product(
                    det_hat, length_scale, 2,
                    "total_mass_kg is outside the finite positive f64 range"))
        else:
            length_scale, gauss = _h8_element_geometry(
                points, cell, element_index)
            for _shape, _dx, _dy, _dz, det_hat in gauss:
                volume_terms.append(_scaled_power_product(
                    det_hat, length_scale, 3,
                    "total_mass_kg is outside the finite positive f64 range"))
        geometries.append((cell, length_scale, gauss))
    try:
        total_volume = math.fsum(volume_terms)
    except (OverflowError, ValueError):
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_volume) or not total_volume > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    if dimension == 2:
        total_mass = _scaled_product_product(
            thick, density, total_volume,
            "total_mass_kg is outside the finite positive f64 range")
    else:
        try:
            dm, de = math.frexp(density)
            vm, ve = math.frexp(total_volume)
            total_mass = math.ldexp(dm * vm, de + ve)
        except OverflowError:
            raise ModelError(
                "total_mass_kg is outside the finite positive f64 range"
            ) from None
        if not math.isfinite(total_mass) or not total_mass > 0.0:
            raise ModelError(
                "total_mass_kg is outside the finite positive f64 range")

    K, M = _assemble_matrices(
        dimension, geometries, young, nu, density, thick, plane_strain,
        mass_formulation, free_map, n_free)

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
    if not (math.isfinite(mass_factor) and mass_factor > 0.0
            and math.isfinite(stiff_factor) and stiff_factor > 0.0):
        raise SolveFailed(
            "effective stiffness coefficients are not finite and positive")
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
        raise SolveFailed("effective stiffness matrix K_eff is degenerate")
    K_eff_n = _normalized_matrix(
        K_eff, k_eff_scale, "effective stiffness matrix K_eff")
    lower_eff = _cholesky(K_eff_n, "effective stiffness matrix K_eff")

    u = [0.0] * n_free
    v = [0.0] * n_free
    for (node, axis), value in initial_u.items():
        index = free_map[dimension * node + axis]
        if index >= 0:
            u[index] = value
    for (node, axis), value in initial_v.items():
        index = free_map[dimension * node + axis]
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
        total = _fsum((kinetic, strain), "total mechanical energy")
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
        return Q4H8DynamicStep(
            step_index=step_index,
            time_s=time_s,
            displacements=_full_vectors(
                u_state, free_map, n_nodes, dimension),
            velocities=_full_vectors(
                v_state, free_map, n_nodes, dimension),
            accelerations=_full_vectors(
                a_state, free_map, n_nodes, dimension),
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
            raise SolveFailed(f"step {step_index}: time overflowed f64")
        # Incremental Newmark-beta (beta = 1/4, gamma = 1/2):
        # K_eff du = f_{n+1} - K u_n + M ((4/dt) v_n + a_n) + C v_n
        # Avoids subtracting O(1) displacements u_{n+1} - u_hat at tiny dt.
        f = load_for(step_index, time_s)
        rhs_terms = [
            _sv_div_float(
                _sv_from_vector(f), k_eff_scale,
                f"step {step_index} force")
        ]
        k_u = _sv_matvec(
            K_n, _sv_from_vector(u), f"step {step_index} K u")
        term = _sv_mul_float(k_u, -k_scale, f"step {step_index} K u")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} K u")
        rhs_terms.append(term)

        v_coeff = 2.0 * c_eff + alpha  # 4/dt + alpha
        m_v = _sv_matvec(
            M_n, _sv_from_vector(v), f"step {step_index} M v")
        term = _sv_mul_float(m_v, v_coeff, f"step {step_index} M v")
        term = _sv_mul_float(term, m_scale, f"step {step_index} M v")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} M v")
        rhs_terms.append(term)

        m_a = _sv_matvec(
            M_n, _sv_from_vector(a), f"step {step_index} M a")
        term = _sv_mul_float(m_a, m_scale, f"step {step_index} M a")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} M a")
        rhs_terms.append(term)

        if beta_damp != 0.0:
            k_v = _sv_matvec(
                K_n, _sv_from_vector(v), f"step {step_index} K v")
            term = _sv_mul_float(k_v, beta_damp, f"step {step_index} K v")
            term = _sv_mul_float(term, k_scale, f"step {step_index} K v")
            term = _sv_div_float(term, k_eff_scale, f"step {step_index} K v")
            rhs_terms.append(term)

        rhs_sv = _sv_add(
            rhs_terms, f"step {step_index} effective right-hand side")
        du = _solve_scaled(
            lower_eff, K_eff_n, rhs_sv, 1.0,
            f"step {step_index} displacement increment")
        u_new = _linear_combination(
            ((u, 1.0), (du, 1.0)),
            f"step {step_index} displacement")
        v_new = _linear_combination(
            ((du, c_eff), (v, -1.0)),
            f"step {step_index} velocity")
        a_new = _linear_combination(
            ((du, m_eff), (v, -2.0 * c_eff), (a, -1.0)),
            f"step {step_index} acceleration")
        steps.append(make_step(
            step_index, time_s, u_new, v_new, a_new, f))
        u, v, a = u_new, v_new, a_new

    max_residual = max(
        (step.relative_residual for step in steps), default=0.0)
    result = Q4H8TransientResult(
        dimension=dimension,
        element_type="Q4" if dimension == 2 else "H8",
        n_nodes=n_nodes,
        n_elements=n_elements,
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
    _validate_result(result)
    return result


def solve_transient_q4(
        mesh: MeshQ4,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs=(),
        dt_s: float,
        n_steps: int,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> Q4H8TransientResult:
    """Solve the transient dynamics of a 2D linear elastic Q4 mesh.

    The returned history contains step 0 at ``t = 0`` and ``n_steps``
    subsequent average-acceleration Newmark steps.  At most
    :data:`DENSE_DOF_LIMIT` free DOFs and :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_transient(
        2, mesh, young_Pa, poisson, density_kg_m3, thickness_m,
        plane_strain, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)


def solve_transient_h8(
        mesh: MeshH8,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs=(),
        dt_s: float,
        n_steps: int,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> Q4H8TransientResult:
    """Solve the transient dynamics of a 3D linear elastic H8 mesh.

    The returned history contains step 0 at ``t = 0`` and ``n_steps``
    subsequent average-acceleration Newmark steps.  At most
    :data:`DENSE_DOF_LIMIT` free DOFs and :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_transient(
        3, mesh, young_Pa, poisson, density_kg_m3, None,
        None, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)
