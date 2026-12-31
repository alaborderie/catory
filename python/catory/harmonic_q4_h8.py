"""Steady-state harmonic response (FRF) of linear elastic Q4 and H8 meshes.

The module is a pure-standard-library dense complex solver for small and
moderate two- and three-dimensional meshes of 4-node bilinear quadrilaterals
(``VTK_QUAD = 9``) and 8-node trilinear hexahedra (``VTK_HEXAHEDRON = 12``).
Stiffness and consistent or lumped mass reuse the exact 2x2 / 2x2x2 Gauss
element formulations of :mod:`catory.modal_q4` and :mod:`catory.modal_h8`.
At each excitation frequency ``omega = 2 pi f`` the free-DOF system is

    Z(omega) U(omega) = F,
    Z(omega) = (K_ff - omega^2 M_ff)
               + i (omega (alpha M_ff + beta K_ff) + eta K_ff)

with Rayleigh damping ``C = alpha M + beta K`` and structural (hysteretic)
damping ``eta K``.  Both ``K_ff`` and ``M_ff`` are checked positive definite
through scaled Cholesky factorisations before the frequency sweep.  The
complex dynamic matrix is pre-normalised by its largest source or entry
magnitude, factorised by Gaussian elimination with partial pivoting, refined
once, and checked against a strict relative residual limit.  Exact undamped
resonances, subnormal loads, matrix entries or solutions, and overflowing
complex moduli are refused with ``SolveFailed``.  The dense solver is
deliberately limited to 120 free DOFs and 500 frequencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .h8 import MeshH8, _validate_mesh_h8, box_h8
from .harmonic import HarmonicResult, HarmonicStep
from .modal_h8 import (
    _check_rigid_body_constraints as _check_rigid_body_3d,
    _elastic_lame,
    _element_geometry as _element_geometry_h8,
    _element_mass as _element_mass_h8,
    _element_stiffness as _element_stiffness_h8,
    _scaled_power_product as _scaled_power_product_h8,
)
from .modal_q4 import (
    _check_rigid_body_constraints as _check_rigid_body_2d,
    _elastic_matrix,
    _element_geometry as _element_geometry_q4,
    _element_mass as _element_mass_q4,
    _element_stiffness as _element_stiffness_q4,
    _scaled_power_product as _scaled_power_product_q4,
    _scaled_product_product,
)
from .q4 import MeshQ4, _validate_mesh_q4, rectangle_q4

DENSE_DOF_LIMIT = 120
MAX_FREQUENCIES = 500
_RESIDUAL_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-13
_RANK_LIMIT = 1e-12
_JSON_COUNTER_LIMIT = 10**9
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6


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
    """Validate a finite JSON number without echoing huge inputs."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ModelError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _json_counter(value, name, *, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > _JSON_COUNTER_LIMIT):
        raise ModelError(f"{name} must be an integer in range")
    return value


def _index_value(value, count, name):
    """A 0-based index below ``count``, without formatting the raw value."""
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if not 0 <= result < count:
        raise ModelError(f"{name} index is out of range 0..{count - 1}")
    return int(result)


def _axis_index(raw_axis, dim):
    names = "xyz"[:dim]
    if isinstance(raw_axis, str):
        if raw_axis not in tuple(names):
            raise ModelError(
                f"axis must be one of {names!r} or 0..{dim - 1}")
        return names.index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be an integer or coordinate name "
            f"({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be an integer or coordinate name "
            f"({type(raw_axis).__name__})") from None
    if axis not in range(dim):
        raise ModelError(
            f"axis must be one of {names!r} or 0..{dim - 1}")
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
    return (node, axis)


def _homogeneous_zero(value):
    """Check ``value == 0`` without ever calling ``float()`` on it."""
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ModelError(
            "harmonic analysis requires homogeneous fixed displacements "
            "(value 0)")
    try:
        is_zero = bool(value == 0)
    except Exception:
        raise ModelError(
            "harmonic analysis requires homogeneous fixed displacements "
            "(value 0)") from None
    if not is_zero:
        raise ModelError(
            "harmonic analysis requires homogeneous fixed displacements "
            "(value 0)")


def _fixed_dofs_from(raw, n_nodes, dim):
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of (node, axis) pairs")
    if isinstance(raw, Mapping):
        entries = []
        for key, value in raw.items():
            _homogeneous_zero(value)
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


def _validate_damping(mass_formulation, rayleigh_alpha, rayleigh_beta,
                      structural_damping):
    if not isinstance(mass_formulation, str) or mass_formulation not in (
            "consistent", "lumped"):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
    alpha = _number(rayleigh_alpha, "rayleigh_alpha")
    if not alpha >= 0.0:
        raise ModelError(
            "rayleigh_alpha must be greater than or equal to zero")
    beta = _number(rayleigh_beta, "rayleigh_beta")
    if not beta >= 0.0:
        raise ModelError(
            "rayleigh_beta must be greater than or equal to zero")
    eta = _number(structural_damping, "structural_damping")
    if not eta >= 0.0:
        raise ModelError(
            "structural_damping must be greater than or equal to zero")
    return alpha, beta, eta


def _validate_material(young_Pa, poisson, density_kg_m3):
    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    return young, nu, density


def _validate_poisson_2d(nu, plane_strain):
    if plane_strain:
        if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 0.5 "
                "for plane strain")
    else:
        if not (1.0 + nu >= 1e-6 and 1.0 - nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 1 "
                "for plane stress")


def _validate_poisson_3d(nu):
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")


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
        try:
            omega2 = omega * omega
        except OverflowError:
            omega2 = math.inf
        if not math.isfinite(omega2):
            raise ModelError(
                "frequencies_Hz is outside the finite dynamic range")
        parsed.append((frequency, omega))
    return parsed


def _nodal_forces(raw, n_nodes, dim, free_map, n_free):
    if not isinstance(raw, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values")
    force_real = [0.0] * n_free
    force_imag = [0.0] * n_free
    for key, value in raw.items():
        node, axis = _dof_from_entry(key, n_nodes, dim, "nodal_forces")
        if isinstance(value, complex):
            real = value.real
            imag = value.imag
            if not (math.isfinite(real) and math.isfinite(imag)):
                raise ModelError("nodal_forces values must be finite")
        else:
            real = _number(value, "nodal_forces")
            imag = 0.0
        index = free_map[dim * node + axis]
        if index >= 0:
            new_real = force_real[index] + real
            new_imag = force_imag[index] + imag
            if not (math.isfinite(new_real) and math.isfinite(new_imag)):
                raise ModelError(
                    "nodal_forces values overflow the finite range")
            force_real[index] = new_real
            force_imag[index] = new_imag
    if not any(
            real != 0.0 or imag != 0.0
            for real, imag in zip(force_real, force_imag)):
        raise ModelError(
            "nodal_forces must have at least one non-zero component on a "
            "free DOF")
    return force_real, force_imag


# ---------------------------------------------------------------------------
# Result and step dataclasses (harmonic.py contract, strict JSON payload)
# ---------------------------------------------------------------------------


def _clean_step_rows(rows, name):
    if isinstance(rows, (str, bytes, bytearray)) or not isinstance(
            rows, (tuple, list)):
        raise ModelError(f"invalid {name} storage")
    if not rows:
        raise ModelError(f"{name} must not be empty")
    clean = []
    width = None
    for row in rows:
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(
                row, (tuple, list)):
            raise ModelError(
                f"{name} rows must be sequences of finite numbers")
        if not row:
            raise ModelError(f"{name} rows must not be empty")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ModelError(f"{name} rows must have equal length")
        clean.append(tuple(
            _finite_json_number(value, name) for value in row))
    return tuple(clean), width


class Q4H8HarmonicStep(HarmonicStep):
    """Complex Q4/H8 displacement field at one excitation frequency."""

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        frequency = _finite_json_number(self.frequency_Hz, "frequency_Hz")
        omega = _finite_json_number(self.omega_rad_s, "omega_rad_s")
        if frequency < 0.0 or omega < 0.0:
            raise ModelError(
                "frequency and angular frequency must be non-negative")
        real, real_width = _clean_step_rows(
            self.displacements_real, "displacements_real")
        imag, imag_width = _clean_step_rows(
            self.displacements_imag, "displacements_imag")
        if (real_width != imag_width or len(real) != len(imag)):
            raise ModelError(
                "step displacement arrays must have matching shapes")
        if real_width not in (2, 3):
            raise ModelError(
                "step displacement width must match the analysis dimension")
        amplitudes = []
        for row_real, row_imag in zip(real, imag):
            try:
                amplitude = math.hypot(*row_real, *row_imag)
            except (OverflowError, ValueError):
                raise ModelError(
                    "displacement amplitude is not finite") from None
            if not math.isfinite(amplitude):
                raise ModelError("displacement amplitude is not finite")
            amplitudes.append(amplitude)
        max_amplitude = _finite_json_number(
            self.max_amplitude_m, "max_amplitude_m")
        residual = _finite_json_number(
            self.relative_residual, "relative_residual")
        if max_amplitude < 0.0 or residual < 0.0:
            raise ModelError(
                "step amplitudes and residual must be non-negative")
        return {
            "frequency_Hz": frequency,
            "omega_rad_s": omega,
            "displacements_real": [list(row) for row in real],
            "displacements_imag": [list(row) for row in imag],
            "amplitudes_m": amplitudes,
            "max_amplitude_m": max_amplitude,
            "relative_residual": residual,
        }


class Q4H8HarmonicResult(HarmonicResult):
    """Result of a Q4 or H8 steady-state harmonic response analysis."""

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        dim = _json_counter(self.dim, "dim")
        if dim not in (2, 3):
            raise ModelError("dim must be 2 or 3")
        if (not isinstance(self.mass_formulation, str)
                or self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        n_nodes = _json_counter(self.n_nodes, "n_nodes")
        n_elements = _json_counter(self.n_elements, "n_elements")
        n_free_dofs = _json_counter(self.n_free_dofs, "n_free_dofs")
        alpha = _finite_json_number(self.rayleigh_alpha, "rayleigh_alpha")
        beta = _finite_json_number(self.rayleigh_beta, "rayleigh_beta")
        eta = _finite_json_number(self.structural_damping,
                                  "structural_damping")
        if alpha < 0.0 or beta < 0.0 or eta < 0.0:
            raise ModelError("damping parameters must be non-negative")
        total_mass = _finite_json_number(self.total_mass_kg, "total_mass_kg")
        if not total_mass > 0.0:
            raise ModelError("total_mass_kg must be greater than zero")
        if not isinstance(self.steps, (tuple, list)):
            raise ModelError("invalid steps storage")
        if not 1 <= len(self.steps) <= MAX_FREQUENCIES:
            raise ModelError(
                "steps must contain between 1 and "
                f"{MAX_FREQUENCIES} frequency results")
        payload_steps = []
        for step in self.steps:
            if not isinstance(step, Q4H8HarmonicStep):
                raise ModelError(
                    "steps must contain Q4H8HarmonicStep values")
            payload = step.to_dict()
            if len(payload["displacements_real"]) != n_nodes:
                raise ModelError(
                    "step displacement count does not match n_nodes")
            if len(payload["displacements_real"][0]) != dim:
                raise ModelError(
                    "step displacement width does not match dim")
            payload_steps.append(payload)
        return {
            "dim": dim,
            "steps": payload_steps,
            "n_nodes": n_nodes,
            "n_elements": n_elements,
            "n_free_dofs": n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "rayleigh_alpha": alpha,
            "rayleigh_beta": beta,
            "structural_damping": eta,
            "total_mass_kg": total_mass,
        }


# Alternate spellings kept as aliases for callers preferring the reversed order.
HarmonicQ4H8Step = Q4H8HarmonicStep
HarmonicQ4H8Result = Q4H8HarmonicResult


# ---------------------------------------------------------------------------
# Complex linear algebra (Astra-hardened, harmonic.py conventions)
# ---------------------------------------------------------------------------


def _cabs(value, frequency):
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise SolveFailed(
            f"non-finite complex value at frequency {frequency!r}")
    try:
        magnitude = math.hypot(value.real, value.imag)
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"complex magnitude overflowed at frequency {frequency!r}") from None
    if not math.isfinite(magnitude):
        raise SolveFailed(
            f"complex magnitude overflowed at frequency {frequency!r}")
    return magnitude


def _mul_omega2_m(omega, m_val, frequency):
    """``omega^2 * m_val`` without squaring omega into underflow."""
    if omega == 0.0 or m_val == 0.0:
        return 0.0
    om, oe = math.frexp(omega)
    mm, me = math.frexp(m_val)
    try:
        out = math.ldexp(om * om * mm, 2 * oe + me)
    except OverflowError:
        raise ModelError(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}") from None
    if not math.isfinite(out):
        raise ModelError(
            "dynamic matrix is outside the finite range at frequency "
            f"{frequency!r}")
    return out


def _mul_scaled(a, b, frequency, label="dynamic matrix"):
    """``a * b`` through frexp/ldexp, refusing overflow."""
    if a == 0.0 or b == 0.0:
        return 0.0
    am, ae = math.frexp(a)
    bm, be = math.frexp(b)
    try:
        out = math.ldexp(am * bm, ae + be)
    except OverflowError:
        raise ModelError(
            f"{label} is outside the finite range at frequency "
            f"{frequency!r}") from None
    if not math.isfinite(out):
        raise ModelError(
            f"{label} is outside the finite range at frequency "
            f"{frequency!r}")
    return out


def _mul_three(a, b, c, frequency, label="dynamic matrix"):
    """``a * b * c`` through frexp/ldexp, refusing overflow."""
    if a == 0.0 or b == 0.0 or c == 0.0:
        return 0.0
    am, ae = math.frexp(a)
    bm, be = math.frexp(b)
    cm, ce = math.frexp(c)
    try:
        out = math.ldexp(am * bm * cm, ae + be + ce)
    except OverflowError:
        raise ModelError(
            f"{label} is outside the finite range at frequency "
            f"{frequency!r}") from None
    if not math.isfinite(out):
        raise ModelError(
            f"{label} is outside the finite range at frequency "
            f"{frequency!r}")
    return out


def _mul_damping(a, b, c, frequency):
    """``a * b * c`` damping product through frexp/ldexp."""
    return _mul_three(a, b, c, frequency)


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
        if not math.isfinite(best) or best <= _PIVOT_LIMIT:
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
            row_i[k] = factor
            if factor != 0j:
                for j in range(k + 1, n):
                    row_i[j] -= factor * row_k[j]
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
    numerator = math.hypot(
        *(_cabs(value, frequency) / scale for value in residual))
    product_norm = math.hypot(
        *(_cabs(value, frequency) / scale for value in product))
    rhs_norm = math.hypot(
        *(_cabs(value, frequency) / scale for value in rhs))
    denominator = product_norm + rhs_norm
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
        if out == 0.0 or abs(out) < sys.float_info.min:
            raise SolveFailed(
                "non-zero solution underflowed into subnormal f64 at "
                f"frequency {frequency!r}")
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
    matrix = []
    for row in D:
        norm_row = []
        for value in row:
            try:
                re_n = value.real / scale if value.real != 0.0 else 0.0
                im_n = value.imag / scale if value.imag != 0.0 else 0.0
            except OverflowError:
                raise SolveFailed(
                    "dynamic matrix normalisation overflowed at frequency "
                    f"{frequency!r}") from None
            if not (math.isfinite(re_n) and math.isfinite(im_n)):
                raise SolveFailed(
                    "normalised dynamic matrix is not finite at frequency "
                    f"{frequency!r}")
            if ((value.real != 0.0 and abs(re_n) < sys.float_info.min)
                    or (value.imag != 0.0 and abs(im_n) < sys.float_info.min)):
                raise SolveFailed(
                    "dynamic matrix component underflowed into subnormal f64 "
                    f"at frequency {frequency!r}")
            norm_row.append(complex(re_n, im_n))
        matrix.append(norm_row)
    lu, piv = _lu_factor_normalized(matrix, frequency)

    rhs_scale = 0.0
    for value in F:
        magnitude = _cabs(value, frequency)
        if magnitude > rhs_scale:
            rhs_scale = magnitude
    if not math.isfinite(rhs_scale) or rhs_scale == 0.0:
        raise SolveFailed(
            "load vector is zero or not finite at frequency "
            f"{frequency!r}")
    if rhs_scale < sys.float_info.min:
        raise SolveFailed(
            "load vector is subnormal at frequency "
            f"{frequency!r}")
    rhs_unit = []
    for value in F:
        re_part = value.real / rhs_scale if value.real != 0.0 else 0.0
        im_part = value.imag / rhs_scale if value.imag != 0.0 else 0.0
        if ((value.real != 0.0 and abs(re_part) < sys.float_info.min)
                or (value.imag != 0.0 and abs(im_part) < sys.float_info.min)):
            raise SolveFailed(
                "load vector dynamic range underflows f64 precision at "
                f"frequency {frequency!r}")
        rhs_unit.append(complex(re_part, im_part))
    if not all(
            math.isfinite(value.real) and math.isfinite(value.imag)
            for value in rhs_unit):
        raise SolveFailed(
            "normalised load vector is not finite at frequency "
            f"{frequency!r}")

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

    # The residual is measured entirely on the normalised system so that
    # extremely small loads or large matrix scales cannot underflow to a
    # fake zero residual.
    residual = _relative_residual(matrix, u_hat, rhs_unit, frequency)
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"frequency {frequency!r} relative residual {residual!r} "
            f"exceeds {_RESIDUAL_LIMIT}")

    rm, re = math.frexp(rhs_scale)
    sm, se = math.frexp(scale)
    ratio_m = rm / sm
    ratio_e = re - se
    solution = [
        _rescale_complex(value, ratio_m, ratio_e, frequency)
        for value in u_hat
    ]
    return solution, residual


# ---------------------------------------------------------------------------
# Matrix checks, geometry and assembly
# ---------------------------------------------------------------------------


def _check_normalized_matrix(matrix, scale, label):
    n = len(matrix)
    normalized = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = matrix[i]
        out_row = normalized[i]
        for j in range(n):
            value = row[j] / scale
            out_row[j] = value
            if not math.isfinite(value):
                raise SolveFailed(f"normalised {label} matrix is not finite")
    for i in range(n):
        for j in range(n):
            orig = matrix[i][j]
            if orig != 0.0 and abs(normalized[i][j]) < sys.float_info.min:
                raise SolveFailed(
                    f"normalised {label} matrix entry underflowed to "
                    "subnormal precision")
    return normalized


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


def _prepare_matrices(K, M):
    n = len(K)
    k_scale = max((abs(K[i][i]) for i in range(n)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal or zero; check material "
            "and geometry")
    K_normalized = _check_normalized_matrix(K, k_scale, "stiffness")

    m_scale = max((abs(M[i][i]) for i in range(n)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; check density and geometry")
    if m_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "mass matrix M_ff is subnormal or zero; check density and "
            "geometry")
    M_normalized = _check_normalized_matrix(M, m_scale, "mass")

    L_stiff = _cholesky(K_normalized, "stiffness matrix K_ff")
    if min(
            L_stiff[i][i] * L_stiff[i][i] for i in range(n)) <= _RANK_LIMIT:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")
    _cholesky(M_normalized, "mass matrix M_ff")


def _prepare_q4_geometry(points, cells, thickness, density):
    geometries = []
    volume_terms = []
    for element_index, cell in enumerate(cells):
        length_scale, gauss = _element_geometry_q4(
            points, cell, element_index)
        geometries.append((cell, length_scale, gauss))
        for _shape, _dx, _dy, det_hat in gauss:
            volume_terms.append(_scaled_power_product_q4(
                det_hat, length_scale, 2,
                "total_mass_kg is outside the finite positive f64 range"))
    try:
        total_volume = math.fsum(volume_terms)
    except (OverflowError, ValueError):
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_volume) or not total_volume > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    total_mass = _scaled_product_product(
        thickness, density, total_volume,
        "total_mass_kg is outside the finite positive f64 range")
    return geometries, total_mass


def _assemble_q4(geometries, young, poisson, density, thickness,
                 plane_strain, mass_formulation, free_map, n_free):
    c11, c12, c33 = _elastic_matrix(poisson, plane_strain)
    k_terms = [[None] * n_free for _ in range(n_free)]
    m_terms = [[None] * n_free for _ in range(n_free)]

    def add_term(terms, row, column, value):
        bucket = terms[row][column]
        if bucket is None:
            terms[row][column] = [value]
        else:
            bucket.append(value)

    for element_index, (cell, length_scale, gauss) in enumerate(geometries):
        stiffness = _element_stiffness_q4(
            gauss, thickness, young, c11, c12, c33, element_index)
        mass = _element_mass_q4(
            gauss, length_scale, thickness, density, mass_formulation,
            element_index)
        local_free = []
        for node in cell:
            base = 2 * node
            local_free.extend((free_map[base], free_map[base + 1]))
        for i in range(8):
            gi = local_free[i]
            if gi < 0:
                continue
            Kei = stiffness[i]
            Mei = mass[i]
            for j in range(8):
                gj = local_free[j]
                if gj < 0:
                    continue
                add_term(k_terms, gi, gj, Kei[j])
                add_term(m_terms, gi, gj, Mei[j])

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    try:
        for i in range(n_free):
            for j in range(n_free):
                bucket = k_terms[i][j]
                if bucket is not None:
                    K[i][j] = math.fsum(bucket)
                bucket = m_terms[i][j]
                if bucket is not None:
                    M[i][j] = math.fsum(bucket)
    except (OverflowError, ValueError):
        raise ModelError(
            "assembled stiffness or mass matrix is outside the finite "
            "f64 range") from None
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise ModelError(
                    f"assembled {label} has non-finite entries")
    return K, M


def _prepare_h8_geometry(points, cells, density):
    geometries = []
    volume_terms = []
    for element_index, cell in enumerate(cells):
        length_scale, gauss = _element_geometry_h8(
            points, cell, element_index)
        geometries.append((cell, length_scale, gauss))
        for _shape, _dx, _dy, _dz, det_hat in gauss:
            volume_terms.append(_scaled_power_product_h8(
                det_hat, length_scale, 3,
                "total_mass_kg is outside the finite positive f64 range"))
    try:
        total_volume = math.fsum(volume_terms)
    except (OverflowError, ValueError):
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_volume) or not total_volume > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    try:
        dm, de = math.frexp(density)
        vm, ve = math.frexp(total_volume)
        total_mass = math.ldexp(dm * vm, de + ve)
    except OverflowError:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_mass) or not total_mass > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    return geometries, total_mass


def _assemble_h8(geometries, young, poisson, density, mass_formulation,
                 free_map, n_free):
    lam, mu = _elastic_lame(young, poisson)
    k_terms = [[None] * n_free for _ in range(n_free)]
    m_terms = [[None] * n_free for _ in range(n_free)]

    def add_term(terms, row, column, value):
        bucket = terms[row][column]
        if bucket is None:
            terms[row][column] = [value]
        else:
            bucket.append(value)

    for element_index, (cell, length_scale, gauss) in enumerate(geometries):
        stiffness, _max_entry = _element_stiffness_h8(
            gauss, length_scale, lam, mu, element_index)
        mass = _element_mass_h8(
            gauss, length_scale, density, mass_formulation, element_index)
        local_free = []
        for node in cell:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        for i in range(24):
            gi = local_free[i]
            if gi < 0:
                continue
            Kei = stiffness[i]
            Mei = mass[i]
            for j in range(24):
                gj = local_free[j]
                if gj < 0:
                    continue
                add_term(k_terms, gi, gj, Kei[j])
                add_term(m_terms, gi, gj, Mei[j])

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    try:
        for i in range(n_free):
            for j in range(n_free):
                bucket = k_terms[i][j]
                if bucket is not None:
                    K[i][j] = math.fsum(bucket)
                bucket = m_terms[i][j]
                if bucket is not None:
                    M[i][j] = math.fsum(bucket)
    except (OverflowError, ValueError):
        raise ModelError(
            "assembled stiffness or mass matrix is outside the finite "
            "f64 range") from None
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise ModelError(
                    f"assembled {label} has non-finite entries")
    return K, M


# ---------------------------------------------------------------------------
# Frequency solve
# ---------------------------------------------------------------------------


def _solve_frequency(
        K, M, force_real, force_imag, frequency, omega,
        alpha, beta, eta, free_map, n_nodes, dim):
    n_free = len(K)
    F = [complex(force_real[i], force_imag[i]) for i in range(n_free)]
    ref_scale = 0.0
    if omega == 0.0:
        D = []
        for i in range(n_free):
            row = []
            Ki = K[i]
            for j in range(n_free):
                kij = Ki[j]
                magnitude = abs(kij)
                if magnitude > ref_scale:
                    ref_scale = magnitude
                row.append(complex(kij, 0.0))
            D.append(row)
    else:
        D = []
        for i in range(n_free):
            Ki = K[i]
            Mi = M[i]
            row = []
            for j in range(n_free):
                kij = Ki[j]
                mij = Mi[j]
                w2m = _mul_omega2_m(omega, mij, frequency)
                try:
                    real = kij - w2m
                except OverflowError:
                    raise ModelError(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}") from None
                if not math.isfinite(real):
                    raise ModelError(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}")
                mass_term = _mul_three(omega, alpha, mij, frequency)
                beta_term = _mul_three(omega, beta, kij, frequency)
                eta_term = _mul_scaled(eta, kij, frequency)
                try:
                    imag = mass_term + beta_term + eta_term
                except OverflowError:
                    raise ModelError(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}") from None
                if not math.isfinite(imag):
                    raise ModelError(
                        "dynamic matrix is outside the finite range at "
                        f"frequency {frequency!r}")
                entry_ref = max(abs(kij), abs(w2m), abs(imag))
                if entry_ref > ref_scale:
                    ref_scale = entry_ref
                row.append(complex(real, imag))
            D.append(row)
    solution, residual = _solve_dynamic(D, F, ref_scale, frequency)
    full_real = []
    full_imag = []
    amplitudes = []
    max_amplitude = 0.0
    for node in range(n_nodes):
        base = dim * node
        real_row = []
        imag_row = []
        for axis in range(dim):
            index = free_map[base + axis]
            if index >= 0:
                value = solution[index]
                part_real = float(value.real)
                part_imag = float(value.imag)
            else:
                part_real = 0.0
                part_imag = 0.0
            real_row.append(part_real)
            imag_row.append(part_imag)
        node_amplitude = math.hypot(*real_row, *imag_row)
        if not math.isfinite(node_amplitude):
            raise SolveFailed(
                "displacement amplitude is not finite at frequency "
                f"{frequency!r}")
        if node_amplitude > max_amplitude:
            max_amplitude = node_amplitude
        full_real.append(tuple(real_row))
        full_imag.append(tuple(imag_row))
        amplitudes.append(node_amplitude)
    return Q4H8HarmonicStep(
        frequency_Hz=float(frequency),
        omega_rad_s=float(omega),
        displacements_real=tuple(full_real),
        displacements_imag=tuple(full_imag),
        max_amplitude_m=max_amplitude,
        relative_residual=float(residual),
    )


# ---------------------------------------------------------------------------
# Public solvers
# ---------------------------------------------------------------------------


def solve_harmonic_q4(
        mesh: MeshQ4,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[
            tuple[int, str]] = (),
        frequencies_Hz: Sequence[float],
        nodal_forces: Mapping[tuple[int, str], float | complex],
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        structural_damping: float = 0.0,
) -> Q4H8HarmonicResult:
    """Solve the 2D Q4 steady-state harmonic response.

    ``nodal_forces`` maps ``(node, axis)`` to a finite real or complex force.
    ``fixed_dofs`` accepts a homogeneous mapping or an iterable of
    ``(node, axis)`` pairs.  Mechanisms, non-positive elements, invalid
    material values and meshes above 120 free DOFs raise ``ModelError``;
    singular dynamic matrices, subnormal data and unattained residuals raise
    ``SolveFailed``.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            "plane_strain must be True or False "
            f"({type(plane_strain).__name__})")
    alpha, beta, eta = _validate_damping(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
    young, nu, density = _validate_material(
        young_Pa, poisson, density_kg_m3)
    _validate_poisson_2d(nu, plane_strain)
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    frequencies = _validate_frequencies(frequencies_Hz)
    points, cells = _validate_mesh_q4(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    geometries, total_mass = _prepare_q4_geometry(
        points, cells, thickness, density)

    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, 2)
    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("harmonic analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python harmonic "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    _check_rigid_body_2d(points, cells, fixed)
    force_real, force_imag = _nodal_forces(
        nodal_forces, n_nodes, 2, free_map, n_free)

    K, M = _assemble_q4(
        geometries, young, nu, density, thickness, plane_strain,
        mass_formulation, free_map, n_free)
    _prepare_matrices(K, M)
    steps = []
    for frequency, omega in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega,
            alpha, beta, eta, free_map, n_nodes, 2))
    return Q4H8HarmonicResult(
        dim=2,
        steps=tuple(steps),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
    )


def solve_harmonic_h8(
        mesh: MeshH8,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[
            tuple[int, str]] = (),
        frequencies_Hz: Sequence[float],
        nodal_forces: Mapping[tuple[int, str], float | complex],
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        structural_damping: float = 0.0,
) -> Q4H8HarmonicResult:
    """Solve the 3D H8 steady-state harmonic response.

    ``nodal_forces`` maps ``(node, axis)`` to a finite real or complex force.
    ``fixed_dofs`` accepts a homogeneous mapping or an iterable of
    ``(node, axis)`` pairs.  Mechanisms, non-positive elements, invalid
    material values and meshes above 120 free DOFs raise ``ModelError``;
    singular dynamic matrices, subnormal data and unattained residuals raise
    ``SolveFailed``.
    """
    alpha, beta, eta = _validate_damping(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
    young, nu, density = _validate_material(
        young_Pa, poisson, density_kg_m3)
    _validate_poisson_3d(nu)
    frequencies = _validate_frequencies(frequencies_Hz)
    points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    geometries, total_mass = _prepare_h8_geometry(points, cells, density)

    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, 3)
    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("harmonic analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python harmonic "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    _check_rigid_body_3d(points, cells, fixed)
    force_real, force_imag = _nodal_forces(
        nodal_forces, n_nodes, 3, free_map, n_free)

    K, M = _assemble_h8(
        geometries, young, nu, density, mass_formulation, free_map, n_free)
    _prepare_matrices(K, M)
    steps = []
    for frequency, omega in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega,
            alpha, beta, eta, free_map, n_nodes, 3))
    return Q4H8HarmonicResult(
        dim=3,
        steps=tuple(steps),
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha=alpha,
        rayleigh_beta=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
    )
