"""Transient dynamics and steady-state harmonic FRF of 2D/3D pin-jointed trusses.

The module solves small and moderate two-dimensional pin-jointed trusses with
two degrees of freedom per node ``(ux, uy)`` and three-dimensional trusses with
three degrees of freedom per node ``(ux, uy, uz)``.  It reuses the exact axial
stiffness and consistent/lumped mass matrices of :mod:`catory.truss_modal`,
including the direct coordinate differences (so a model translated by
``2**52`` keeps every length and direction) and the material-independent
numerical rank test (relative pivot tolerance ``1e-10``) of the free
compatibility matrix ``B_free`` that refuses infinitesimal mechanisms
independently of ``E``, ``A`` and ``rho``.

Transient dynamics
------------------
The free equations of motion

    M_ff a + C_ff v + K_ff u = f(t),       C_ff = alpha M_ff + beta K_ff

are integrated with the average-acceleration Newmark scheme (``beta = 1/4``,
``gamma = 1/2``).  The initial acceleration follows from exact dynamic
equilibrium at ``t = 0`` and the effective stiffness

    K_eff = (4 / dt^2) M_ff + (2 / dt) C_ff + K_ff

is factorised once by normalized Cholesky and reused at every step.  Both
stiffness and mass matrices are normalized before Cholesky, with full
``(i, j)`` subnormal checks, and right-hand sides, energies and equilibrium
residuals use ``frexp``/``ldexp`` scaled vectors that refuse mixed-scale
underflow.  Supports are homogeneous; non-zero prescribed values are refused
before any float conversion of the supplied value.

Harmonic response
-----------------
At each excitation frequency the steady-state FRF solves

    (K - omega^2 M + i (omega C + eta K)) U(omega) = F

with Rayleigh damping ``C = alpha M + beta K`` and structural damping
``eta K``.  The dynamic matrix is normalized, factorised by complex Gaussian
elimination with partial pivoting and refined once.  ``omega^2 M`` is formed
through ``frexp``/``ldexp`` so an intermediate ``omega^2`` underflow cannot
erase a representable mass term.  The static limit ``f = 0`` reduces to the
stiffness system.

The dense transient solver is limited to 240 free DOFs and 2000 steps; the
harmonic solver to 120 free DOFs and 500 frequencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .truss_modal import (
    TrussModalMember,
    _axis_index,
    _check_kinematic_compatibility,
    _cholesky,
    _connected_components,
    _element_geometry,
    _element_mass,
    _element_matrices,
    _finite_json_number,
    _fsum,
    _json_counter,
    _node_in_range,
    _number,
    _scaled_stiffness,
    _symmetrise,
    _validate_members,
    _validate_nodes,
)

DENSE_DOF_LIMIT = 240
HARMONIC_DOF_LIMIT = 120
MAX_STEPS = 2000
MAX_FREQUENCIES = 500

_DYNAMIC_RESIDUAL_LIMIT = 1e-8
_HARMONIC_RESIDUAL_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-14
_HARMONIC_PIVOT_LIMIT = 1e-13
_JSON_COUNTER_LIMIT = 10**9
_MIN_NORMAL = sys.float_info.min


@dataclass(frozen=True)
class TrussDynamicsStep:
    """Immutable truss state at one time step, including step 0 at ``t = 0``.

    ``displacements``, ``velocities`` and ``accelerations`` hold all nodes in
    order as ``(ux, uy)`` pairs in 2D or ``(ux, uy, uz)`` triples in 3D.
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
class TrussDynamicsResult:
    """Result of a 2D or 3D pin-jointed truss transient dynamic analysis."""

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
        width = 2 if self.dimension == 2 else 3
        payload_steps = []
        for step in steps:
            if not isinstance(step, TrussDynamicsStep):
                raise ModelError(
                    "steps must contain TrussDynamicsStep values")
            payload = step.to_dict()
            if len(payload["displacements"]) != self.n_nodes:
                raise ModelError(
                    "step displacement count does not match n_nodes")
            for name in ("displacements", "velocities", "accelerations"):
                for row in payload[name]:
                    if len(row) != width:
                        raise ModelError(
                            f"step {name} width does not match dimension")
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


@dataclass(frozen=True)
class TrussHarmonicStep:
    """Complex steady-state response at one excitation frequency."""

    frequency_Hz: float
    angular_frequency_rad_s: float
    displacements_real: tuple
    displacements_imag: tuple
    amplitudes: tuple
    max_amplitude: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        frequency = _finite_json_number(self.frequency_Hz, "frequency_Hz")
        angular = _finite_json_number(
            self.angular_frequency_rad_s, "angular_frequency_rad_s")
        if frequency < 0.0 or angular < 0.0:
            raise ModelError(
                "frequency_Hz and angular_frequency_rad_s must be "
                "non-negative")
        max_amplitude = _finite_json_number(
            self.max_amplitude, "max_amplitude")
        residual = _finite_json_number(
            self.relative_residual, "relative_residual")
        if max_amplitude < 0.0 or residual < 0.0:
            raise ModelError(
                "max_amplitude and relative_residual must be non-negative")
        payload_vectors = {}
        width = None
        row_count = None
        for name in (
                "displacements_real", "displacements_imag", "amplitudes"):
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
                if name == "amplitudes":
                    values = []
                    for value in row:
                        number = _finite_json_number(value, name)
                        if number < 0.0:
                            raise ModelError(
                                "amplitudes must be non-negative")
                        values.append(number)
                    clean.append(tuple(values))
                else:
                    clean.append(tuple(
                        _finite_json_number(value, name) for value in row))
            if row_count is None:
                row_count = len(clean)
            elif len(clean) != row_count:
                raise ModelError(
                    "real, imaginary and amplitude counts must match")
            payload_vectors[name] = [list(row) for row in clean]
        return {
            "frequency_Hz": self.frequency_Hz,
            "angular_frequency_rad_s": self.angular_frequency_rad_s,
            "displacements_real": payload_vectors["displacements_real"],
            "displacements_imag": payload_vectors["displacements_imag"],
            "amplitudes": payload_vectors["amplitudes"],
            "max_amplitude": self.max_amplitude,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class TrussHarmonicResult:
    """Result of a 2D or 3D pin-jointed truss harmonic FRF analysis."""

    dimension: int
    n_nodes: int
    n_members: int
    n_dofs: int
    n_free_dofs: int
    mass_formulation: str
    rayleigh_alpha_s_inv: float
    rayleigh_beta_s: float
    structural_damping: float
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
        if not isinstance(self.mass_formulation, str) or (
                self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        alpha = _finite_json_number(
            self.rayleigh_alpha_s_inv, "rayleigh_alpha_s_inv")
        beta = _finite_json_number(
            self.rayleigh_beta_s, "rayleigh_beta_s")
        eta = _finite_json_number(
            self.structural_damping, "structural_damping")
        if alpha < 0.0 or beta < 0.0 or eta < 0.0:
            raise ModelError(
                "damping coefficients must be non-negative")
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
        if not steps:
            raise ModelError("steps must not be empty")
        if len(steps) > MAX_FREQUENCIES:
            raise ModelError(
                f"steps must contain at most {MAX_FREQUENCIES} entries")
        width = 2 if self.dimension == 2 else 3
        payload_steps = []
        for step in steps:
            if not isinstance(step, TrussHarmonicStep):
                raise ModelError(
                    "steps must contain TrussHarmonicStep values")
            payload = step.to_dict()
            for name in (
                    "displacements_real", "displacements_imag", "amplitudes"):
                if len(payload[name]) != self.n_nodes:
                    raise ModelError(
                        f"step {name} count does not match n_nodes")
                for row in payload[name]:
                    if len(row) != width:
                        raise ModelError(
                            f"step {name} width does not match dimension")
            payload_steps.append(payload)
        return {
            "dimension": self.dimension,
            "n_nodes": self.n_nodes,
            "n_members": self.n_members,
            "n_dofs": self.n_dofs,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "rayleigh_alpha_s_inv": self.rayleigh_alpha_s_inv,
            "rayleigh_beta_s": self.rayleigh_beta_s,
            "structural_damping": self.structural_damping,
            "total_mass_kg": self.total_mass_kg,
            "max_relative_residual": self.max_relative_residual,
            "steps": payload_steps,
        }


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


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(
            f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _node_in_range(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis, dim)
    return node, axis


def _fixed_dofs_from(raw, n_nodes, dim):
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


def _complex_number(value, name):
    if isinstance(value, complex):
        real = value.real
        imag = value.imag
        if not (math.isfinite(real) and math.isfinite(imag)):
            raise ModelError(f"{name} must be finite")
        return complex(real, imag)
    return complex(_number(value, name), 0.0)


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


def _complex_force_vector(raw, n_nodes, free_map, n_free, dim):
    if not isinstance(raw, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values")
    forces = [0j] * n_free
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, "nodal_forces")
        number = _complex_number(value, "nodal_forces")
        index = free_map[dim * node + axis]
        if index >= 0:
            total = forces[index] + number
            if not (math.isfinite(total.real)
                    and math.isfinite(total.imag)):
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
                if abs(aligned) < sys.float_info.min:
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
        raise ModelError("the truss has no free DOF to solve")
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
    if scale < _MIN_NORMAL:
        raise SolveFailed(
            f"{label} scale underflowed to subnormal precision")
    normalized = [[0.0] * len(matrix) for _ in range(len(matrix))]
    floor = _MIN_NORMAL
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
                raise ModelError(
                    "force_history entries must be mappings")
            vectors.append(_force_vector(
                entry, n_nodes, free_map, n_free, dim))
        return ("sequence", vectors)
    zero = [0.0] * n_free
    return ("constant", zero)


def _prepare_model(nodes, members, fixed_dofs, dim, dof_limit, solver):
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

    n_dofs = dim * n_nodes
    free_map = [-1] * n_dofs
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dim):
            if (node, axis) in fixed:
                continue
            free_map[dim * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("analysis needs at least one free DOF")
    if n_free > dof_limit:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python {solver} "
            f"solver limit of {dof_limit} free DOFs")

    # Mechanisms are refused independently of E, A and rho before any
    # material coefficient is evaluated, so subnormal coefficients cannot
    # mask a kinematic mechanism refusal.
    _check_kinematic_compatibility(records, free_map, n_free, dim)
    return points, n_nodes, records, fixed, free_map, n_free, n_dofs


def _prepare_material(records):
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
    return total_mass


def _assemble_free_matrices(records, free_map, n_free, dim, mass_formulation):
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
        for matrix, label in ((K_e, "stiffness"), (M_e, "mass")):
            for row in matrix:
                for value in row:
                    if value != 0.0 and abs(value) < _MIN_NORMAL:
                        raise SolveFailed(
                            f"member {record['index']} projected {label} "
                            "underflowed to subnormal precision")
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
    return K, M


def _solve_truss_dynamics(
        dimension, nodes, members, fixed_dofs, dt_s, n_steps,
        mass_formulation, rayleigh_alpha, rayleigh_beta,
        initial_displacements, initial_velocities, nodal_forces,
        force_history):
    dt, steps_count, alpha, beta_damp, dt2, m_eff, c_eff = (
        _validate_common_options(
            mass_formulation, dt_s, n_steps, rayleigh_alpha, rayleigh_beta))
    points, n_nodes, records, fixed, free_map, n_free, n_dofs = (
        _prepare_model(
            nodes, members, fixed_dofs, dimension, DENSE_DOF_LIMIT,
            "truss dynamics"))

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

    total_mass = _prepare_material(records)
    K, M = _assemble_free_matrices(
        records, free_map, n_free, dimension, mass_formulation)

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
        raise SolveFailed(
            "effective stiffness matrix K_eff is degenerate")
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
        if residual > _DYNAMIC_RESIDUAL_LIMIT:
            raise SolveFailed(
                f"step {step_index}: relative dynamic residual "
                f"{residual!r} exceeds {_DYNAMIC_RESIDUAL_LIMIT}")
        return TrussDynamicsStep(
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
    return TrussDynamicsResult(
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


def _validate_frequencies(frequencies_Hz):
    if isinstance(frequencies_Hz, (str, bytes, bytearray)):
        raise ModelError(
            "frequencies_Hz must be an iterable of non-negative frequencies")
    try:
        raw = list(frequencies_Hz)
    except TypeError:
        raise ModelError(
            "frequencies_Hz must be an iterable of non-negative frequencies"
        ) from None
    if not 1 <= len(raw) <= MAX_FREQUENCIES:
        raise ModelError(
            "frequencies_Hz must contain between 1 and "
            f"{MAX_FREQUENCIES} frequencies, got {len(raw)}")
    parsed = []
    for value in raw:
        frequency = _number(value, "frequencies_Hz")
        if not frequency >= 0.0:
            raise ModelError(
                "frequencies_Hz values must be greater than or equal to zero")
        omega = 2.0 * math.pi * frequency
        if not math.isfinite(omega):
            raise ModelError(
                "frequencies_Hz is outside the finite angular-frequency range")
        if frequency != 0.0 and omega == 0.0:
            raise ModelError(
                "frequencies_Hz underflowed to a zero angular frequency")
        parsed.append((frequency, omega))
    return parsed


def _validate_harmonic_options(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping):
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
    alpha = _number(rayleigh_alpha, "rayleigh_alpha")
    if not alpha >= 0.0:
        raise ModelError("rayleigh_alpha must be non-negative")
    beta = _number(rayleigh_beta, "rayleigh_beta")
    if not beta >= 0.0:
        raise ModelError("rayleigh_beta must be non-negative")
    eta = _number(structural_damping, "structural_damping")
    if not eta >= 0.0:
        raise ModelError("structural_damping must be non-negative")
    return alpha, beta, eta


def _cabs(value, frequency):
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise SolveFailed(
            f"non-finite complex value at frequency {frequency!r}")
    try:
        magnitude = math.hypot(value.real, value.imag)
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"complex magnitude overflowed at frequency {frequency!r}"
        ) from None
    if not math.isfinite(magnitude):
        raise SolveFailed(
            f"complex magnitude overflowed at frequency {frequency!r}")
    return magnitude


def _mul_omega2_m(omega, m_val, frequency):
    if omega == 0.0 or m_val == 0.0:
        return 0.0
    om, oe = math.frexp(omega)
    mm, me = math.frexp(m_val)
    try:
        out = math.ldexp(om * om * mm, 2 * oe + me)
    except OverflowError:
        raise SolveFailed(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}") from None
    if not math.isfinite(out):
        raise SolveFailed(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}")
    return out


def _matvec_complex(matrix, vector, frequency):
    out = []
    for row in matrix:
        try:
            real = math.fsum(
                a.real * b.real - a.imag * b.imag
                for a, b in zip(row, vector))
            imag = math.fsum(
                a.real * b.imag + a.imag * b.real
                for a, b in zip(row, vector))
        except (ValueError, OverflowError):
            raise SolveFailed(
                "dynamic matrix-vector product overflowed at frequency "
                f"{frequency!r}") from None
        value = complex(real, imag)
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "dynamic matrix-vector product is not finite at frequency "
                f"{frequency!r}")
        out.append(value)
    return out


def _lu_factor_normalized(matrix, frequency):
    n = len(matrix)
    lu = [list(row) for row in matrix]
    piv = list(range(n))
    for k in range(n):
        pivot_row = k
        best = _cabs(lu[k][k], frequency)
        for i in range(k + 1, n):
            magnitude = _cabs(lu[i][k], frequency)
            if magnitude > best:
                best = magnitude
                pivot_row = i
        if not math.isfinite(best) or best <= _HARMONIC_PIVOT_LIMIT:
            raise SolveFailed(
                "dynamic matrix is singular at frequency "
                f"{frequency!r} (pivot magnitude {best:.3e})")
        if pivot_row != k:
            lu[k], lu[pivot_row] = lu[pivot_row], lu[k]
            piv[k], piv[pivot_row] = piv[pivot_row], piv[k]
        pivot = lu[k][k]
        row_k = lu[k]
        for i in range(k + 1, n):
            row_i = lu[i]
            factor = row_i[k] / pivot
            if not (math.isfinite(factor.real)
                    and math.isfinite(factor.imag)):
                raise SolveFailed(
                    "dynamic matrix factorization overflowed at frequency "
                    f"{frequency!r}")
            row_i[k] = factor
            if factor != 0j:
                for j in range(k + 1, n):
                    updated = row_i[j] - factor * row_k[j]
                    if not (math.isfinite(updated.real)
                            and math.isfinite(updated.imag)):
                        raise SolveFailed(
                            "dynamic matrix factorization overflowed at "
                            f"frequency {frequency!r}")
                    row_i[j] = updated
    return lu, piv


def _lu_solve(lu, piv, rhs, frequency):
    n = len(rhs)
    y = [0j] * n
    for i in range(n):
        value = rhs[piv[i]]
        row = lu[i]
        for k in range(i):
            value -= row[k] * y[k]
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "forward substitution overflowed at frequency "
                f"{frequency!r}")
        y[i] = value
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        value = y[i]
        row = lu[i]
        for k in range(i + 1, n):
            value -= row[k] * x[k]
        pivot = row[i]
        if pivot == 0j:
            raise SolveFailed(
                "dynamic matrix is singular at frequency "
                f"{frequency!r}")
        value /= pivot
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise SolveFailed(
                "back substitution overflowed at frequency "
                f"{frequency!r}")
        x[i] = value
    return x


def _relative_residual(matrix, vector, rhs, frequency):
    product = _matvec_complex(matrix, vector, frequency)
    scale = 0.0
    for value in product:
        magnitude = _cabs(value, frequency)
        if magnitude > scale:
            scale = magnitude
    for value in rhs:
        magnitude = _cabs(value, frequency)
        if magnitude > scale:
            scale = magnitude
    if scale == 0.0:
        return 0.0
    residual = [a - b for a, b in zip(product, rhs)]
    try:
        numerator = math.hypot(
            *(_cabs(value, frequency) / scale for value in residual))
        product_norm = math.hypot(
            *(_cabs(value, frequency) / scale for value in product))
        rhs_norm = math.hypot(
            *(_cabs(value, frequency) / scale for value in rhs))
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"residual norm overflowed at frequency {frequency!r}") from None
    denominator = product_norm + rhs_norm
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise SolveFailed(
            f"residual norm is not finite at frequency {frequency!r}")
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _rescale_complex(value, ratio_m, ratio_e, frequency):
    def _scale_part(part):
        if part == 0.0:
            return 0.0
        pm, pe = math.frexp(part)
        try:
            out = math.ldexp(pm * ratio_m, pe + ratio_e)
        except OverflowError:
            raise SolveFailed(
                f"solution overflowed f64 at frequency {frequency!r}"
            ) from None
        if not math.isfinite(out):
            raise SolveFailed(
                f"solution overflowed f64 at frequency {frequency!r}")
        if out == 0.0 or abs(out) < _MIN_NORMAL:
            raise SolveFailed(
                f"non-zero solution underflowed f64 at frequency "
                f"{frequency!r}")
        return out

    return complex(_scale_part(value.real), _scale_part(value.imag))


def _solve_dynamic(D, F, ref_scale, frequency):
    n = len(D)
    scale = ref_scale
    for row in D:
        for value in row:
            magnitude = _cabs(value, frequency)
            if magnitude > scale:
                scale = magnitude
    if not math.isfinite(scale) or not scale > 0.0:
        raise SolveFailed(
            "dynamic matrix is degenerate at frequency "
            f"{frequency!r}")
    matrix = [[value / scale for value in row] for row in D]
    for row in matrix:
        for value in row:
            if not (math.isfinite(value.real)
                    and math.isfinite(value.imag)):
                raise SolveFailed(
                    "normalized dynamic matrix is not finite at frequency "
                    f"{frequency!r}")
    lu, piv = _lu_factor_normalized(matrix, frequency)

    rhs_scale = 0.0
    for value in F:
        magnitude = _cabs(value, frequency)
        if magnitude > rhs_scale:
            rhs_scale = magnitude
    if rhs_scale == 0.0:
        return [0j] * n, 0.0
    if rhs_scale < _MIN_NORMAL:
        raise SolveFailed(
            "force vector is subnormal and cannot be resolved at frequency "
            f"{frequency!r}")
    for value in F:
        if value == 0j:
            continue
        for component in (value.real, value.imag):
            if component == 0.0:
                continue
            ratio = abs(component) / rhs_scale
            if ratio < _MIN_NORMAL:
                raise SolveFailed(
                    "force vector dynamic range underflows f64 precision "
                    f"at frequency {frequency!r}")
    rhs_unit = [value / rhs_scale for value in F]
    u_hat = _lu_solve(lu, piv, rhs_unit, frequency)
    # One iterative-refinement pass using the retained factorisation.
    product = _matvec_complex(matrix, u_hat, frequency)
    correction_rhs = [a - b for a, b in zip(rhs_unit, product)]
    correction = _lu_solve(lu, piv, correction_rhs, frequency)
    u_hat = [a + b for a, b in zip(u_hat, correction)]
    if not all(
            math.isfinite(value.real) and math.isfinite(value.imag)
            for value in u_hat):
        raise SolveFailed(
            "refined solution is not finite at frequency "
            f"{frequency!r}")
    rm, re = math.frexp(rhs_scale)
    sm, se = math.frexp(scale)
    ratio_m = rm / sm
    ratio_e = re - se
    solution = [
        _rescale_complex(v, ratio_m, ratio_e, frequency) for v in u_hat]
    residual = _relative_residual(D, solution, F, frequency)
    if (not math.isfinite(residual)
            or residual > _HARMONIC_RESIDUAL_LIMIT):
        raise SolveFailed(
            f"frequency {frequency!r} relative residual {residual!r} "
            f"exceeds {_HARMONIC_RESIDUAL_LIMIT}")
    return solution, residual


def _solve_frequency(
        K, M, force, frequency, omega, alpha, beta, eta,
        free_map, n_nodes, dim):
    n_free = len(K)
    ref_scale = 0.0
    if omega == 0.0:
        D = []
        for i in range(n_free):
            row = []
            for j in range(n_free):
                kij = K[i][j]
                if not math.isfinite(kij):
                    raise SolveFailed(
                        "dynamic matrix is not finite at frequency "
                        f"{frequency!r}")
                magnitude = abs(kij)
                if magnitude > ref_scale:
                    ref_scale = magnitude
                row.append(complex(kij, 0.0))
            D.append(row)
    else:
        def _mul_damping(a, b, c):
            if a == 0.0 or b == 0.0 or c == 0.0:
                return 0.0
            am, ae = math.frexp(a)
            bm, be = math.frexp(b)
            cm, ce = math.frexp(c)
            try:
                out = math.ldexp(am * bm * cm, ae + be + ce)
            except OverflowError:
                raise SolveFailed(
                    "damping terms are outside the finite range at frequency "
                    f"{frequency!r}") from None
            if not math.isfinite(out):
                raise SolveFailed(
                    "damping terms are outside the finite range at frequency "
                    f"{frequency!r}")
            return out

        D = []
        for i in range(n_free):
            Ki = K[i]
            Mi = M[i]
            row = []
            for j in range(n_free):
                kij = Ki[j]
                mij = Mi[j]
                w2m = _mul_omega2_m(omega, mij, frequency)
                real = _fsum(
                    (kij, -w2m),
                    f"dynamic matrix real part at frequency {frequency!r}")
                imag_m = _mul_damping(omega, alpha, mij)
                imag_kb = _mul_damping(omega, beta, kij)
                imag_ke = _mul_damping(1.0, eta, kij)
                imag = _fsum(
                    (imag_m, imag_kb, imag_ke),
                    f"dynamic damping at frequency {frequency!r}")
                if not (math.isfinite(real) and math.isfinite(imag)):
                    raise SolveFailed(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}")
                value = complex(real, imag)
                magnitude = _cabs(value, frequency)
                entry_ref = max(
                    abs(kij), abs(w2m), abs(imag), magnitude)
                if not math.isfinite(entry_ref):
                    raise SolveFailed(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}")
                if entry_ref > ref_scale:
                    ref_scale = entry_ref
                row.append(value)
            D.append(row)
    solution, residual = _solve_dynamic(D, force, ref_scale, frequency)
    full_real = []
    full_imag = []
    amplitudes = []
    max_amplitude = 0.0
    for node in range(n_nodes):
        base = dim * node
        real_row = []
        imag_row = []
        amplitude_row = []
        for axis in range(dim):
            index = free_map[base + axis]
            if index >= 0:
                value = solution[index]
                real_value = float(value.real)
                imag_value = float(value.imag)
            else:
                real_value = 0.0
                imag_value = 0.0
            amplitude = _cabs(
                complex(real_value, imag_value), frequency)
            if amplitude > max_amplitude:
                max_amplitude = amplitude
            real_row.append(real_value)
            imag_row.append(imag_value)
            amplitude_row.append(amplitude)
        full_real.append(tuple(real_row))
        full_imag.append(tuple(imag_row))
        amplitudes.append(tuple(amplitude_row))
    return TrussHarmonicStep(
        frequency_Hz=float(frequency),
        angular_frequency_rad_s=float(omega),
        displacements_real=tuple(full_real),
        displacements_imag=tuple(full_imag),
        amplitudes=tuple(amplitudes),
        max_amplitude=max_amplitude,
        relative_residual=float(residual),
    )


def _solve_truss_harmonic(
        dimension, nodes, members, fixed_dofs, frequencies_Hz, nodal_forces,
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping):
    alpha, beta, eta = _validate_harmonic_options(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
    frequencies = _validate_frequencies(frequencies_Hz)
    points, n_nodes, records, fixed, free_map, n_free, n_dofs = (
        _prepare_model(
            nodes, members, fixed_dofs, dimension, HARMONIC_DOF_LIMIT,
            "harmonic"))
    force = _complex_force_vector(
        nodal_forces, n_nodes, free_map, n_free, dimension)
    total_mass = _prepare_material(records)
    K, M = _assemble_free_matrices(
        records, free_map, n_free, dimension, mass_formulation)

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
    _normalized_matrix(M, m_scale, "mass matrix M_ff")

    steps = []
    for frequency, omega in frequencies:
        steps.append(_solve_frequency(
            K, M, force, frequency, omega, alpha, beta, eta,
            free_map, n_nodes, dimension))
    max_residual = max(
        (step.relative_residual for step in steps), default=0.0)
    return TrussHarmonicResult(
        dimension=dimension,
        n_nodes=n_nodes,
        n_members=len(records),
        n_dofs=n_dofs,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha_s_inv=alpha,
        rayleigh_beta_s=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
        max_relative_residual=max_residual,
        steps=tuple(steps),
    )


def solve_truss_dynamics_2d(
        nodes,
        members,
        *,
        fixed_dofs,
        dt_s,
        n_steps,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> TrussDynamicsResult:
    """Solve the transient dynamics of a 2D pin-jointed truss."""
    return _solve_truss_dynamics(
        2, nodes, members, fixed_dofs, dt_s, n_steps,
        mass_formulation, rayleigh_alpha, rayleigh_beta,
        initial_displacements, initial_velocities, nodal_forces,
        force_history)


def solve_truss_dynamics_3d(
        nodes,
        members,
        *,
        fixed_dofs,
        dt_s,
        n_steps,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> TrussDynamicsResult:
    """Solve the transient dynamics of a 3D pin-jointed truss."""
    return _solve_truss_dynamics(
        3, nodes, members, fixed_dofs, dt_s, n_steps,
        mass_formulation, rayleigh_alpha, rayleigh_beta,
        initial_displacements, initial_velocities, nodal_forces,
        force_history)


def solve_truss_harmonic_2d(
        nodes,
        members,
        *,
        fixed_dofs,
        frequencies_Hz,
        nodal_forces,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        structural_damping=0.0,
) -> TrussHarmonicResult:
    """Solve the steady-state harmonic FRF of a 2D pin-jointed truss."""
    return _solve_truss_harmonic(
        2, nodes, members, fixed_dofs, frequencies_Hz, nodal_forces,
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)


def solve_truss_harmonic_3d(
        nodes,
        members,
        *,
        fixed_dofs,
        frequencies_Hz,
        nodal_forces,
        mass_formulation="consistent",
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        structural_damping=0.0,
) -> TrussHarmonicResult:
    """Solve the steady-state harmonic FRF of a 3D pin-jointed truss."""
    return _solve_truss_harmonic(
        3, nodes, members, fixed_dofs, frequencies_Hz, nodal_forces,
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
