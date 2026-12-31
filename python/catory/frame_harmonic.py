"""Steady-state harmonic response (FRF) of 2D and 3D Euler-Bernoulli frames.

The module is a pure-standard-library dense complex solver for small and
moderate two- and three-dimensional rigid-jointed frames.  Two-dimensional
frames have three global degrees of freedom per node ``(ux, uy, rz)`` and
three-dimensional frames have six ``(ux, uy, uz, rx, ry, rz)``.  Each straight
prismatic member reuses the exact Euler-Bernoulli stiffness and consistent or
lumped mass formulations of :mod:`catory.frame_modal` and
:mod:`catory.frame_modal3d`.

At each excitation frequency ``omega = 2 pi f`` the free-DOF system is

    Z(omega) U(omega) = F,
    Z(omega) = (K_ff - omega^2 M_ff)
               + i (omega (alpha M_ff + beta K_ff) + eta K_ff)

with Rayleigh damping ``C = alpha M + beta K`` and structural (hysteretic)
damping ``eta K``.  The complex dynamic matrix is pre-normalised by its
largest source or entry magnitude, factorised by Gaussian elimination with
partial pivoting, refined once, and checked against a strict relative residual
limit on the normalised system.  Exact undamped resonances and subnormal
loads, matrix entries or solutions are refused with ``SolveFailed``.  The
dense solver is deliberately limited to 120 free DOFs and 500 frequencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import sys

from .errors import ModelError, SolveFailed
from .frame_modal import FrameModalMember2D
from .frame_modal3d import FrameModalMember3D

DENSE_DOF_LIMIT = 120
MAX_FREQUENCIES = 500
_RESIDUAL_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-12
_RANK_PIVOT_LIMIT = 1e-14
_RANK_LIMIT = 1e-12
_JSON_COUNTER_LIMIT = 10**9
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_AXES_2D = ("x", "y", "rz")
_AXES_3D = ("x", "y", "z", "rx", "ry", "rz")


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


def _nested_rows(raw, label):
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(f"{label} must be a 2D sequence of finite numbers")
    try:
        rows = tuple(raw)
    except TypeError:
        raise ModelError(
            f"{label} must be a 2D sequence of finite numbers") from None
    if not rows:
        raise ModelError(f"{label} must not be empty")
    clean = []
    width = None
    for row in rows:
        if isinstance(row, (str, bytes, bytearray)):
            raise ModelError(f"{label} rows must be sequences of numbers")
        if not isinstance(row, (tuple, list)):
            raise ModelError(f"{label} rows must be sequences of numbers")
        if not row:
            raise ModelError(f"{label} rows must not be empty")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ModelError(f"{label} rows must have equal length")
        clean.append(tuple(
            _finite_json_number(value, label) for value in row))
    return tuple(clean), width


@dataclass(frozen=True)
class FrameHarmonicStep:
    """Complex frame displacement response at one excitation frequency."""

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
        omega = _finite_json_number(
            self.angular_frequency_rad_s, "angular_frequency_rad_s")
        if frequency < 0.0 or omega < 0.0:
            raise ModelError("frequency and angular frequency must be "
                             "non-negative")
        real, real_width = _nested_rows(
            self.displacements_real, "displacements_real")
        imag, imag_width = _nested_rows(
            self.displacements_imag, "displacements_imag")
        amplitudes, amplitude_width = _nested_rows(
            self.amplitudes, "amplitudes")
        if (real_width != imag_width or real_width != amplitude_width
                or len(real) != len(imag) or len(real) != len(amplitudes)):
            raise ModelError("step displacement and amplitude arrays must "
                             "have matching shapes")
        max_amplitude = _finite_json_number(
            self.max_amplitude, "max_amplitude")
        residual = _finite_json_number(
            self.relative_residual, "relative_residual")
        if max_amplitude < 0.0 or residual < 0.0:
            raise ModelError("step amplitudes and residual must be "
                             "non-negative")
        return {
            "frequency_Hz": frequency,
            "angular_frequency_rad_s": omega,
            "displacements_real": [list(row) for row in real],
            "displacements_imag": [list(row) for row in imag],
            "amplitudes": [list(row) for row in amplitudes],
            "max_amplitude": max_amplitude,
            "relative_residual": residual,
        }


@dataclass(frozen=True)
class FrameHarmonicResult:
    """Result of a 2D or 3D Euler-Bernoulli frame harmonic analysis."""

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
        dimension = _json_counter(self.dimension, "dimension")
        if dimension not in (2, 3):
            raise ModelError("dimension must be 2 or 3")
        if not isinstance(self.mass_formulation, str) or (
                self.mass_formulation not in ("consistent", "lumped")):
            raise ModelError(
                "mass_formulation must be 'consistent' or 'lumped'")
        for name in ("n_nodes", "n_members", "n_dofs", "n_free_dofs"):
            _json_counter(getattr(self, name), name)
        alpha = _finite_json_number(
            self.rayleigh_alpha_s_inv, "rayleigh_alpha_s_inv")
        beta = _finite_json_number(
            self.rayleigh_beta_s, "rayleigh_beta_s")
        eta = _finite_json_number(
            self.structural_damping, "structural_damping")
        if alpha < 0.0 or beta < 0.0 or eta < 0.0:
            raise ModelError("damping parameters must be non-negative")
        total_mass = _finite_json_number(self.total_mass_kg, "total_mass_kg")
        if total_mass <= 0.0:
            raise ModelError("total_mass_kg must be greater than zero")
        max_residual = _finite_json_number(
            self.max_relative_residual, "max_relative_residual")
        if max_residual < 0.0:
            raise ModelError("max_relative_residual must be non-negative")
        try:
            steps = tuple(self.steps)
        except TypeError:
            raise ModelError("invalid steps storage") from None
        if not 1 <= len(steps) <= MAX_FREQUENCIES:
            raise ModelError(
                "steps must contain between 1 and "
                f"{MAX_FREQUENCIES} frequency results")
        payload_steps = []
        for step in steps:
            if not isinstance(step, FrameHarmonicStep):
                raise ModelError(
                    "steps must contain FrameHarmonicStep values")
            payload = step.to_dict()
            if len(payload["displacements_real"]) != self.n_nodes:
                raise ModelError(
                    "step displacement count does not match n_nodes")
            expected_width = 3 if dimension == 2 else 6
            if len(payload["displacements_real"][0]) != expected_width:
                raise ModelError(
                    "step displacement width does not match dimension")
            payload_steps.append(payload)
        return {
            "dimension": dimension,
            "n_nodes": self.n_nodes,
            "n_members": self.n_members,
            "n_dofs": self.n_dofs,
            "n_free_dofs": self.n_free_dofs,
            "mass_formulation": self.mass_formulation,
            "rayleigh_alpha_s_inv": alpha,
            "rayleigh_beta_s": beta,
            "structural_damping": eta,
            "total_mass_kg": total_mass,
            "max_relative_residual": max_residual,
            "steps": payload_steps,
        }


# ---------------------------------------------------------------------------
# Shared complex linear algebra (Astra-hardened, harmonic.py conventions)
# ---------------------------------------------------------------------------


def _cabs(value, frequency):
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise SolveFailed(
            f"non-finite complex value at frequency {frequency!r}")
    magnitude = math.hypot(value.real, value.imag)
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
        if abs(out) < sys.float_info.min:
            raise SolveFailed(
                f"non-zero solution underflowed into subnormal f64 at "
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
    try:
        matrix = [[value / scale for value in row] for row in D]
    except OverflowError:
        raise SolveFailed(
            "dynamic matrix normalisation overflowed at frequency "
            f"{frequency!r}") from None
    if not all(
            math.isfinite(value.real) and math.isfinite(value.imag)
            for row in matrix for value in row):
        raise SolveFailed(
            "normalised dynamic matrix is not finite at frequency "
            f"{frequency!r}")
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
        parsed.append((frequency, omega, omega2))
    return parsed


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


def _axis_index(raw_axis, dim):
    names = _AXES_2D if dim == 2 else _AXES_3D
    dofs_per_node = len(names)
    if isinstance(raw_axis, str):
        if raw_axis not in names:
            raise ModelError(
                f"axis must be one of {names!r} or 0..{dofs_per_node - 1}")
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
    if axis not in range(dofs_per_node):
        raise ModelError(
            f"axis must be one of {names!r} or 0..{dofs_per_node - 1}")
    return int(axis)


def _node_in_range(value, n_nodes, name):
    node = _integer(value, name)
    if node >= n_nodes:
        raise ModelError(f"{name} index is out of range 0..{n_nodes - 1}")
    return node


def _dof_from_entry(entry, n_nodes, dim, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    node = _node_in_range(raw_node, n_nodes, "node")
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


def _nodal_forces(raw, n_nodes, dim, free_map, n_free):
    if not isinstance(raw, Mapping):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values")
    dofs_per_node = 3 if dim == 2 else 6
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
        index = free_map[dofs_per_node * node + axis]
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


def _check_normalized_matrix(matrix, scale, label):
    n = len(matrix)
    normalized = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = matrix[i]
        out_row = normalized[i]
        for j in range(n):
            value = row[j] / scale
            orig = row[j]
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


# ---------------------------------------------------------------------------
# 2D Euler-Bernoulli frame geometry and assembly
# ---------------------------------------------------------------------------


def _validate_nodes_2d(nodes):
    if isinstance(nodes, (str, bytes, bytearray)):
        raise ModelError("nodes must be a sequence of (x, y) pairs")
    try:
        raw_nodes = list(nodes)
    except TypeError:
        raise ModelError("nodes must be a sequence of (x, y) pairs") from None
    if not raw_nodes:
        raise ModelError("the frame has no node")
    points = []
    for point in raw_nodes:
        if isinstance(point, (str, bytes, bytearray)):
            raise ModelError("nodes must be (x, y) pairs")
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ModelError("nodes must be (x, y) pairs")
        points.append((
            _number(point[0], "coordinate"),
            _number(point[1], "coordinate"),
        ))
    return points


def _validate_members_2d(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of FrameModalMember2D")
    try:
        raw_members = list(members)
    except TypeError:
        raise ModelError(
            "members must be a sequence of FrameModalMember2D") from None
    if not raw_members:
        raise ModelError("the frame requires at least one member")
    clean = []
    for index, member in enumerate(raw_members):
        if not isinstance(member, FrameModalMember2D):
            raise ModelError(
                f"member {index} must be a FrameModalMember2D "
                f"({type(member).__name__})")
        node_i = _node_in_range(member.node_i, n_nodes, "node_i")
        node_j = _node_in_range(member.node_j, n_nodes, "node_j")
        _positive(member.young_Pa, "young_Pa")
        _positive(member.area_m2, "area_m2")
        _positive(member.inertia_m4, "inertia_m4")
        _positive(member.density_kg_m3, "density_kg_m3")
        clean.append((index, member, node_i, node_j))
    return clean


def _element_geometry_2d(points, node_i, node_j, element_index):
    x_i, y_i = points[node_i]
    x_j, y_j = points[node_j]
    dx = x_j - x_i
    dy = y_j - y_i
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    length = math.hypot(dx, dy)
    if not math.isfinite(length):
        raise ModelError(
            f"element {element_index} length overflows floating point")
    if not length > 0.0:
        raise ModelError(
            f"element {element_index} has zero length (coincident nodes)")
    c = dx / length
    s = dy / length
    if not math.isfinite(c) or not math.isfinite(s):
        raise ModelError(
            f"element {element_index} direction is not finite")
    return length, c, s


def _scaled_stiffness_term_2d(coeff, young, prop, length, power):
    cm, ce = math.frexp(coeff)
    ym, ye = math.frexp(young)
    pm, pe = math.frexp(prop)
    lm, le = math.frexp(length)
    mantissa = (cm * ym * pm) / (lm ** power)
    exponent = ce + ye + pe - power * le
    try:
        out = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed("element stiffness coefficient overflowed f64") from None
    if not math.isfinite(out) or abs(out) < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "element stiffness coefficient underflowed or overflowed f64")
    return out


def _local_stiffness_2d(member, length):
    axial = _scaled_stiffness_term_2d(
        1.0, member.young_Pa, member.area_m2, length, 1)
    k12 = _scaled_stiffness_term_2d(
        12.0, member.young_Pa, member.inertia_m4, length, 3)
    k6 = _scaled_stiffness_term_2d(
        6.0, member.young_Pa, member.inertia_m4, length, 2)
    k4 = _scaled_stiffness_term_2d(
        4.0, member.young_Pa, member.inertia_m4, length, 1)
    k2 = _scaled_stiffness_term_2d(
        2.0, member.young_Pa, member.inertia_m4, length, 1)
    K = [[0.0] * 6 for _ in range(6)]
    K[0][0] = axial
    K[0][3] = -axial
    K[3][0] = -axial
    K[3][3] = axial
    K[1][1] = k12
    K[1][2] = k6
    K[1][4] = -k12
    K[1][5] = k6
    K[2][1] = k6
    K[2][2] = k4
    K[2][4] = -k6
    K[2][5] = k2
    K[4][1] = -k12
    K[4][2] = -k6
    K[4][4] = k12
    K[4][5] = -k6
    K[5][1] = k6
    K[5][2] = k2
    K[5][4] = -k6
    K[5][5] = k4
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


def _local_mass_2d(member, length, mass_el, mass_formulation):
    M = [[0.0] * 6 for _ in range(6)]
    if mass_formulation == "consistent":
        m2 = _scaled_mass_factor(mass_el, length, 0, 2, 6)
        m1 = _scaled_mass_factor(mass_el, length, 0, 1, 6)
        M[0][0] = m2
        M[0][3] = m1
        M[3][0] = m1
        M[3][3] = m2
        m156 = _scaled_mass_factor(mass_el, length, 0, 156, 420)
        m22l = _scaled_mass_factor(mass_el, length, 1, 22, 420)
        m54 = _scaled_mass_factor(mass_el, length, 0, 54, 420)
        m13l = _scaled_mass_factor(mass_el, length, 1, 13, 420)
        m4l2 = _scaled_mass_factor(mass_el, length, 2, 4, 420)
        m3l2 = _scaled_mass_factor(mass_el, length, 2, 3, 420)
        M[1][1] = m156
        M[1][2] = m22l
        M[1][4] = m54
        M[1][5] = -m13l
        M[2][1] = m22l
        M[2][2] = m4l2
        M[2][4] = m13l
        M[2][5] = -m3l2
        M[4][1] = m54
        M[4][2] = m13l
        M[4][4] = m156
        M[4][5] = -m22l
        M[5][1] = -m13l
        M[5][2] = -m3l2
        M[5][4] = -m22l
        M[5][5] = m4l2
        return M
    half = _scaled_mass_factor(mass_el, length, 0, 1, 2)
    rotary = _scaled_mass_factor(mass_el, length, 2, 1, 420)
    for index in (0, 1, 3, 4):
        M[index][index] = half
    for index in (2, 5):
        M[index][index] = rotary
    return M


def _transformation_2d(c, s):
    return [
        [c, s, 0.0, 0.0, 0.0, 0.0],
        [-s, c, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c, s, 0.0],
        [0.0, 0.0, 0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]


def _transpose(matrix):
    return [[matrix[j][i] for j in range(len(matrix))]
            for i in range(len(matrix[0]))]


def _matmul(A, B, label):
    rows = len(A)
    inner = len(A[0])
    cols = len(B[0])
    result = []
    for i in range(rows):
        row = []
        Ai = A[i]
        for j in range(cols):
            row.append(_fsum(
                (Ai[k] * B[k][j] for k in range(inner)), label))
        result.append(row)
    return result


def _check_rigid_body_2d(points, components, fixed):
    """Every connected component must suppress the 3 2D rigid-body modes."""
    for component in components:
        base_x, base_y = points[component[0]]
        offsets = []
        scale = 0.0
        for node in component:
            dx = points[node][0] - base_x
            dy = points[node][1] - base_y
            if not math.isfinite(dx) or not math.isfinite(dy):
                raise SolveFailed(
                    "connected component coordinate normalization failed")
            offsets.append((dx, dy))
            if abs(dx) > scale:
                scale = abs(dx)
            if abs(dy) > scale:
                scale = abs(dy)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("connected component has degenerate coordinates")
        count = len(component)
        inv_count = 1.0 / count
        normalized = [(dx / scale, dy / scale) for dx, dy in offsets]
        mean_x = _fsum(
            (nx * inv_count for nx, _ in normalized), "component centroid")
        mean_y = _fsum(
            (ny * inv_count for _, ny in normalized), "component centroid")
        rows = []
        for node, (nx, ny) in zip(component, normalized):
            dx = nx - mean_x
            dy = ny - mean_y
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, dx])
            if (node, 2) in fixed:
                rows.append([0.0, 0.0, 1.0])
        if len(rows) < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(3):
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
                for c in range(col, 3):
                    target[c] -= factor * pivot_values[c]
            rank += 1
            if rank == 3:
                break
        if rank < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


def _assemble_2d(records, mass_formulation, free_map, n_free):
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
        T = _transformation_2d(c, s)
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


# ---------------------------------------------------------------------------
# 3D Euler-Bernoulli frame geometry and assembly
# ---------------------------------------------------------------------------


def _validate_nodes_3d(nodes):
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


def _validate_members_3d(members, n_nodes):
    if isinstance(members, (str, bytes, bytearray)):
        raise ModelError("members must be a sequence of FrameModalMember3D")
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
    proj = _dot3(ey_raw, ex)
    ey = (ey_raw[0] - proj * ex[0],
          ey_raw[1] - proj * ex[1],
          ey_raw[2] - proj * ex[2])
    ey = _unit(ey, f"member {index} local frame is degenerate")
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


def _scaled_stiffness_term_3d(coeff, modulus, prop, length, power, index):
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


def _local_stiffness_3d(member, length, index):
    k_axial = _scaled_stiffness_term_3d(
        1.0, member.young_Pa, member.area_m2, length, 1, index)
    k_torsion = _scaled_stiffness_term_3d(
        1.0, member.shear_modulus_Pa, member.torsion_J_m4, length, 1,
        index)
    az = _scaled_stiffness_term_3d(
        12.0, member.young_Pa, member.inertia_z_m4, length, 3, index)
    bz = _scaled_stiffness_term_3d(
        6.0, member.young_Pa, member.inertia_z_m4, length, 2, index)
    cz = _scaled_stiffness_term_3d(
        4.0, member.young_Pa, member.inertia_z_m4, length, 1, index)
    dz = _scaled_stiffness_term_3d(
        2.0, member.young_Pa, member.inertia_z_m4, length, 1, index)
    ay = _scaled_stiffness_term_3d(
        12.0, member.young_Pa, member.inertia_y_m4, length, 3, index)
    by = _scaled_stiffness_term_3d(
        6.0, member.young_Pa, member.inertia_y_m4, length, 2, index)
    cy = _scaled_stiffness_term_3d(
        4.0, member.young_Pa, member.inertia_y_m4, length, 1, index)
    dy = _scaled_stiffness_term_3d(
        2.0, member.young_Pa, member.inertia_y_m4, length, 1, index)
    K = [[0.0] * 12 for _ in range(12)]

    def put(i, j, value):
        K[i][j] = value
        K[j][i] = value

    put(0, 0, k_axial)
    put(0, 6, -k_axial)
    put(6, 6, k_axial)
    put(3, 3, k_torsion)
    put(3, 9, -k_torsion)
    put(9, 9, k_torsion)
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


def _scaled_mass_property(density, prop, length, coefficient, divisor):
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


def _local_mass_3d(member, length, mass_el, mass_formulation, index):
    M = [[0.0] * 12 for _ in range(12)]
    if mass_formulation == "consistent":
        m3 = _scaled_mass_factor(mass_el, length, 0, 1, 3)
        m6 = _scaled_mass_factor(mass_el, length, 0, 1, 6)
        M[0][0] = m3
        M[6][6] = m3
        M[0][6] = m6
        M[6][0] = m6
        t3 = _torsion_mass_factor(member, length, 1, 3, index)
        t6 = _torsion_mass_factor(member, length, 1, 6, index)
        M[3][3] = t3
        M[9][9] = t3
        M[3][9] = t6
        M[9][3] = t6
        m156 = _scaled_mass_factor(mass_el, length, 0, 156, 420)
        m22l = _scaled_mass_factor(mass_el, length, 1, 22, 420)
        m54 = _scaled_mass_factor(mass_el, length, 0, 54, 420)
        m13l = _scaled_mass_factor(mass_el, length, 1, 13, 420)
        m4l2 = _scaled_mass_factor(mass_el, length, 2, 4, 420)
        m3l2 = _scaled_mass_factor(mass_el, length, 2, 3, 420)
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


def _check_rigid_body_3d(points, components, fixed):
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


def _assemble_3d(records, mass_formulation, free_map, n_free):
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
                mass_term = _mul_three(
                    omega, alpha, mij, frequency)
                beta_term = _mul_three(
                    omega, beta, kij, frequency)
                eta_term = _mul_scaled(
                    eta, kij, frequency)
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
    dofs_per_node = 3 if dim == 2 else 6
    full_real = []
    full_imag = []
    amplitudes = []
    max_amplitude = 0.0
    for node in range(n_nodes):
        base = dofs_per_node * node
        real_row = []
        imag_row = []
        amplitude_row = []
        for axis in range(dofs_per_node):
            index = free_map[base + axis]
            if index >= 0:
                value = solution[index]
                part_real = float(value.real)
                part_imag = float(value.imag)
            else:
                part_real = 0.0
                part_imag = 0.0
            amplitude = math.hypot(part_real, part_imag)
            if not math.isfinite(amplitude):
                raise SolveFailed(
                    "displacement amplitude is not finite at frequency "
                    f"{frequency!r}")
            real_row.append(part_real)
            imag_row.append(part_imag)
            amplitude_row.append(amplitude)
            if amplitude > max_amplitude:
                max_amplitude = amplitude
        full_real.append(tuple(real_row))
        full_imag.append(tuple(imag_row))
        amplitudes.append(tuple(amplitude_row))
    return FrameHarmonicStep(
        frequency_Hz=float(frequency),
        angular_frequency_rad_s=float(omega),
        displacements_real=tuple(full_real),
        displacements_imag=tuple(full_imag),
        amplitudes=tuple(amplitudes),
        max_amplitude=max_amplitude,
        relative_residual=float(residual),
    )


def _prepare_matrices(K, M, label_dim):
    k_scale = max((abs(K[i][i]) for i in range(len(K))), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_normalized = _check_normalized_matrix(K, k_scale, "stiffness")
    _cholesky(K_normalized, "stiffness matrix K_ff", _RANK_PIVOT_LIMIT)

    m_scale = max((abs(M[i][i]) for i in range(len(M))), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    M_normalized = _check_normalized_matrix(M, m_scale, "mass")
    _cholesky(M_normalized, "mass matrix M_ff")


def solve_frame_harmonic_2d(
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
):
    """Solve the 2D Euler-Bernoulli frame steady-state harmonic response.

    ``nodes`` is a sequence of ``(x, y)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember2D`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"rz"`` or
    ``0, 1, 2``.  ``nodal_forces`` maps ``(node, axis)`` to a finite real or
    :class:`complex` force or moment.  At most :data:`DENSE_DOF_LIMIT` free
    DOFs and :data:`MAX_FREQUENCIES` frequencies are accepted.
    """
    alpha, beta, eta = _validate_damping(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
    frequencies = _validate_frequencies(frequencies_Hz)
    points = _validate_nodes_2d(nodes)
    n_nodes = len(points)
    clean_members = _validate_members_2d(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, 2)

    adjacency = [set() for _ in range(n_nodes)]
    records = []
    for index, member, node_i, node_j in clean_members:
        if node_i == node_j:
            raise ModelError(
                f"element {index} has zero length (coincident nodes)")
        length, c, s = _element_geometry_2d(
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

    components = _connected_components(n_nodes, adjacency)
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
    _check_rigid_body_2d(points, components, fixed)
    force_real, force_imag = _nodal_forces(
        nodal_forces, n_nodes, 2, free_map, n_free)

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

    K, M = _assemble_2d(records, mass_formulation, free_map, n_free)
    _prepare_matrices(K, M, 2)

    steps = []
    for frequency, omega, _omega2 in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega,
            alpha, beta, eta, free_map, n_nodes, 2))
    max_residual = max(step.relative_residual for step in steps)
    return FrameHarmonicResult(
        dimension=2,
        n_nodes=n_nodes,
        n_members=len(records),
        n_dofs=3 * n_nodes,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha_s_inv=alpha,
        rayleigh_beta_s=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
        max_relative_residual=max_residual,
        steps=tuple(steps),
    )


def solve_frame_harmonic_3d(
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
):
    """Solve the 3D Euler-Bernoulli frame steady-state harmonic response.

    ``nodes`` is a sequence of ``(x, y, z)`` coordinates in metres and
    ``members`` a sequence of :class:`FrameModalMember3D`.  ``fixed_dofs``
    accepts a homogeneous mapping ``{(node, axis): 0}`` or an iterable of
    ``(node, axis)`` pairs; axes are ``"x"``, ``"y"``, ``"z"``, ``"rx"``,
    ``"ry"``, ``"rz"`` or ``0..5``.  ``nodal_forces`` maps ``(node, axis)``
    to a finite real or :class:`complex` force or moment.  At most
    :data:`DENSE_DOF_LIMIT` free DOFs and :data:`MAX_FREQUENCIES` frequencies
    are accepted.
    """
    alpha, beta, eta = _validate_damping(
        mass_formulation, rayleigh_alpha, rayleigh_beta, structural_damping)
    frequencies = _validate_frequencies(frequencies_Hz)
    points = _validate_nodes_3d(nodes)
    n_nodes = len(points)
    clean_members = _validate_members_3d(members, n_nodes)
    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, 3)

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
        raise ModelError("harmonic analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python harmonic "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    _check_rigid_body_3d(points, components, fixed)
    force_real, force_imag = _nodal_forces(
        nodal_forces, n_nodes, 3, free_map, n_free)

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

    K, M = _assemble_3d(records, mass_formulation, free_map, n_free)
    _prepare_matrices(K, M, 3)

    steps = []
    for frequency, omega, _omega2 in frequencies:
        steps.append(_solve_frequency(
            K, M, force_real, force_imag, frequency, omega,
            alpha, beta, eta, free_map, n_nodes, 3))
    max_residual = max(step.relative_residual for step in steps)
    return FrameHarmonicResult(
        dimension=3,
        n_nodes=n_nodes,
        n_members=len(records),
        n_dofs=6 * n_nodes,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        rayleigh_alpha_s_inv=alpha,
        rayleigh_beta_s=beta,
        structural_damping=eta,
        total_mass_kg=total_mass,
        max_relative_residual=max_residual,
        steps=tuple(steps),
    )
