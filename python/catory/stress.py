"""Post-processing of 2D and 3D stress tensors.

Pure standard-library utilities computing principal stresses, rotation
invariants, element principal stresses for every Catory result object and
area- or volume-weighted nodal stress averages.  Every eigenvalue, square root
and weighted average is evaluated after scaling by the largest tensor or
geometric component, so values from 1e-300 Pa to 1e307 Pa stay free of
overflow and underflow.  Invalid inputs raise :class:`ModelError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import operator
import sys
from typing import Optional

from .errors import ModelError

_MAX_FLOAT_FRACTION = Fraction(sys.float_info.max)
_SQRT_HALF = math.sqrt(0.5)
_SQRT_TWO_THIRDS = math.sqrt(2.0 / 3.0)
_H8_SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)
_GAUSS = 1.0 / math.sqrt(3.0)


def _finite(value, name):
    """Return a finite float or raise ModelError without printing values."""
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})") from None
    if not math.isfinite(result):
        raise ModelError(
            f"{name} must be finite ({type(value).__name__})")
    return result


def _index(value, count, name):
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer index ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer index ({type(value).__name__})") from None
    if not 0 <= result < count:
        raise ModelError(f"{name} index is out of range 0..{count - 1}")
    return result


def _denormalize(scale, normalized, name):
    """Multiply a dimensionless normalized value by positive ``scale``."""
    if normalized == 0.0 or scale == 0.0:
        return 0.0
    mantissa, exponent = math.frexp(scale)
    try:
        value = math.ldexp(normalized * mantissa, exponent)
    except (OverflowError, ValueError):
        raise ModelError(f"{name} is outside floating-point range") from None
    if not math.isfinite(value):
        raise ModelError(f"{name} is outside floating-point range")
    return value


def _power_scaled(scale, base, power, name):
    """Return ``base * scale**power`` or None when not representable in f64."""
    if base == 0.0 or scale == 0.0:
        return 0.0
    sign = -1.0 if base < 0.0 else 1.0
    mantissa, exponent = math.frexp(abs(base))
    scale_mantissa, scale_exponent = math.frexp(scale)
    factor = mantissa * (scale_mantissa ** power)
    total_exponent = exponent + scale_exponent * power
    factor_mantissa, factor_exponent = math.frexp(factor)
    total_exponent += factor_exponent
    if total_exponent > 1024:
        return None
    if total_exponent < -1080:
        return None
    try:
        value = math.ldexp(sign * factor_mantissa, total_exponent)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(value) or value == 0.0:
        return None
    return value


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _determinant(columns):
    return _dot(columns[0], _cross(columns[1], columns[2]))


@dataclass(frozen=True)
class PrincipalStress2D:
    """Principal stresses and invariants of a 2D stress state in Pa.

    ``sigma_1_Pa >= sigma_2_Pa >= sigma_3_Pa`` are the three eigenvalues sorted
    over the complete 3D stress state (the in-plane eigenvalues plus
    ``szz``), so ``tresca_Pa == sigma_1_Pa - sigma_3_Pa`` always holds.
    ``principal_in_plane`` exposes the ``(s_max, s_min)`` pair of the 2D
    in-plane block itself.  ``angle_rad`` is the orientation of the maximum
    in-plane principal stress, ``0.5 * atan2(2 sxy, sxx - syy)``, in
    ``(-pi/2, pi/2]``.
    """

    sigma_1_Pa: float
    sigma_2_Pa: float
    sigma_3_Pa: float
    angle_rad: float
    von_mises_Pa: float
    tresca_Pa: float
    hydrostatic_Pa: float
    mean_stress_Pa: float

    def __post_init__(self):
        for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa", "angle_rad",
                     "von_mises_Pa", "tresca_Pa", "hydrostatic_Pa",
                     "mean_stress_Pa"):
            object.__setattr__(self, name,
                               _finite(getattr(self, name), name))

    @property
    def principal_in_plane(self):
        """In-plane ``(s_max, s_min)`` pair; built by principal_stresses_2d."""
        stored = self.__dict__.get("_principal_in_plane")
        if stored is not None:
            return stored
        return (self.sigma_1_Pa, self.sigma_3_Pa)

    @property
    def octahedral_shear_Pa(self):
        """Octahedral shear stress ``sqrt(2/3) * von_mises_Pa`` in Pa."""
        return _SQRT_TWO_THIRDS * self.von_mises_Pa

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "sigma_1_Pa": self.sigma_1_Pa,
            "sigma_2_Pa": self.sigma_2_Pa,
            "sigma_3_Pa": self.sigma_3_Pa,
            "angle_rad": self.angle_rad,
            "von_mises_Pa": self.von_mises_Pa,
            "tresca_Pa": self.tresca_Pa,
            "hydrostatic_Pa": self.hydrostatic_Pa,
            "mean_stress_Pa": self.mean_stress_Pa,
            "principal_in_plane": list(self.principal_in_plane),
            "octahedral_shear_Pa": self.octahedral_shear_Pa,
        }


@dataclass(frozen=True)
class PrincipalStress3D:
    """Principal stresses, directions and invariants of a 3D stress in Pa.

    ``sigma_1_Pa >= sigma_2_Pa >= sigma_3_Pa`` and ``directions`` are the
    corresponding orthonormal eigenvectors ``(v1, v2, v3)``.  Each vector has
    its dominant component made positive and the frame is then oriented so
    that ``det(v1, v2, v3) = +1``; when those two conventions conflict, the
    right-handed frame wins by flipping ``v3``.  ``triaxiality`` is
    ``mean_stress_Pa / von_mises_Pa`` when ``von_mises_Pa > 0``, ``0.0`` for
    the zero tensor, and ``None`` for a non-zero purely hydrostatic state.
    ``i1_Pa`` is linear in Pa; ``j2_Pa2`` and ``j3_Pa3`` are ``None`` when
    the true value lies outside the finite f64 range (for example at
    1e307 Pa), while ``octahedral_shear_Pa = sqrt(2/3) * von_mises_Pa`` and
    ``mean_stress_Pa`` always remain finite at every supported scale.
    """

    sigma_1_Pa: float
    sigma_2_Pa: float
    sigma_3_Pa: float
    directions: tuple
    von_mises_Pa: float
    tresca_Pa: float
    hydrostatic_Pa: float
    mean_stress_Pa: float
    i1_Pa: float
    j2_Pa2: Optional[float]
    j3_Pa3: Optional[float]
    triaxiality: Optional[float]

    def __post_init__(self):
        for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa",
                     "von_mises_Pa", "tresca_Pa", "hydrostatic_Pa",
                     "mean_stress_Pa", "i1_Pa"):
            object.__setattr__(self, name,
                               _finite(getattr(self, name), name))
        raw_directions = self.directions
        if (not isinstance(raw_directions, (tuple, list))
                or len(raw_directions) != 3):
            raise ModelError("directions must be three 3D vectors")
        directions = []
        for vector in raw_directions:
            if (not isinstance(vector, (tuple, list)) or len(vector) != 3):
                raise ModelError("each principal direction must have 3 components")
            directions.append(tuple(
                _finite(value, "direction component") for value in vector))
        object.__setattr__(self, "directions", tuple(directions))
        for name in ("j2_Pa2", "j3_Pa3", "triaxiality"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite(value, name))

    @property
    def principal_stresses(self):
        """Tuple ``(sigma_1_Pa, sigma_2_Pa, sigma_3_Pa)`` sorted descending."""
        return (self.sigma_1_Pa, self.sigma_2_Pa, self.sigma_3_Pa)

    @property
    def octahedral_shear_Pa(self):
        """Octahedral shear stress ``sqrt(2/3) * von_mises_Pa`` in Pa."""
        return _SQRT_TWO_THIRDS * self.von_mises_Pa

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return {
            "sigma_1_Pa": self.sigma_1_Pa,
            "sigma_2_Pa": self.sigma_2_Pa,
            "sigma_3_Pa": self.sigma_3_Pa,
            "directions": [list(vector) for vector in self.directions],
            "von_mises_Pa": self.von_mises_Pa,
            "tresca_Pa": self.tresca_Pa,
            "hydrostatic_Pa": self.hydrostatic_Pa,
            "mean_stress_Pa": self.mean_stress_Pa,
            "i1_Pa": self.i1_Pa,
            "j2_Pa2": self.j2_Pa2,
            "j3_Pa3": self.j3_Pa3,
            "triaxiality": self.triaxiality,
            "octahedral_shear_Pa": self.octahedral_shear_Pa,
        }


def _fraction_to_float(value: Fraction, name: str) -> float:
    if abs(value) > _MAX_FLOAT_FRACTION:
        raise ModelError(f"{name} is outside floating-point range")
    result = float(value)
    if not math.isfinite(result):
        raise ModelError(f"{name} is outside floating-point range")
    return result


def _fraction_frexp(value: Fraction) -> tuple[float, int]:
    """Return (mantissa, exponent) with value ≈ mantissa * 2**exponent, 0.5 <= m < 1."""
    if value <= 0:
        return 0.0, 0
    num, den = value.numerator, value.denominator
    shift = num.bit_length() - den.bit_length()
    if shift >= 0:
        scaled = Fraction(num, den << shift)
    else:
        scaled = Fraction(num << (-shift), den)
    m, e = math.frexp(float(scaled))
    return m, shift + e


def _scale_by_frexp(mantissa: float, exponent: int, factor: float, name: str) -> float:
    if factor == 0.0 or mantissa == 0.0:
        return 0.0
    fm, fe = math.frexp(factor)
    prod = mantissa * fm
    total_exp = exponent + fe
    try:
        out = math.ldexp(prod, total_exp)
    except OverflowError:
        raise ModelError(f"{name} is outside floating-point range") from None
    if not math.isfinite(out):
        raise ModelError(f"{name} is outside floating-point range")
    return out


def _power_scaled_frexp(mantissa: float, exponent: int, value: float, power: int) -> Optional[float]:
    if value == 0.0 or mantissa == 0.0:
        return 0.0
    vm, ve = math.frexp(value)
    prod = (mantissa ** power) * vm
    total_exp = exponent * power + ve
    try:
        out = math.ldexp(prod, total_exp)
    except OverflowError:
        return None
    if not math.isfinite(out) or out == 0.0:
        return None
    return out


def principal_stresses_2d(sxx, syy, sxy, *, szz=0.0):
    """Principal stresses and invariants of a 2D tensor with out-of-plane szz.

    The in-plane block is ``[[sxx, sxy], [sxy, syy]]`` and ``szz`` defaults to
    zero for plane stress.  All stored principal values are sorted over the
    three-dimensional state, so ``tresca_Pa == sigma_1_Pa - sigma_3_Pa`` even
    when the out-of-plane stress lies between the in-plane eigenvalues.
    """
    sxx = _finite(sxx, "sxx")
    syy = _finite(syy, "syy")
    sxy = _finite(sxy, "sxy")
    szz = _finite(szz, "szz")
    if sxx == 0.0 and syy == 0.0 and sxy == 0.0 and szz == 0.0:
        return PrincipalStress2D(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    f_sxx = Fraction(sxx)
    f_syy = Fraction(syy)
    f_sxy = Fraction(sxy)
    f_szz = Fraction(szz)

    # In-plane block normalized independently of out-of-plane szz.
    f_diff = f_sxx - f_syy
    f_sum = f_sxx + f_syy
    f_center = f_sum / 2
    if f_diff == 0 and f_sxy == 0:
        angle = 0.0
        f_radius = Fraction(0)
        f_in_max = f_sxx
        f_in_min = f_syy
    else:
        dev2_scale = max(abs(f_diff) / 2, abs(f_sxy))
        half_diff_n = float((f_diff / 2) / dev2_scale)
        sxy_n = float(f_sxy / dev2_scale)
        angle = 0.5 * math.atan2(2.0 * sxy_n, 2.0 * half_diff_n)
        if angle <= -0.5 * math.pi:
            angle += math.pi
        elif angle > 0.5 * math.pi:
            angle -= math.pi
        rad_n = math.hypot(half_diff_n, sxy_n)
        f_radius = dev2_scale * Fraction(rad_n)
        f_in_max = f_center + f_radius
        f_in_min = f_center - f_radius

    s_max = _fraction_to_float(f_in_max, "principal_in_plane maximum")
    s_min = _fraction_to_float(f_in_min, "principal_in_plane minimum")
    p_exact = sorted((f_in_max, f_in_min, f_szz), reverse=True)
    sigma_1 = _fraction_to_float(p_exact[0], "sigma_1_Pa")
    sigma_2 = _fraction_to_float(p_exact[1], "sigma_2_Pa")
    sigma_3 = _fraction_to_float(p_exact[2], "sigma_3_Pa")

    tresca = _fraction_to_float(p_exact[0] - p_exact[2], "tresca_Pa")
    mean_exact = (f_sxx + f_syy + f_szz) / 3
    hydrostatic = _fraction_to_float(mean_exact, "hydrostatic_Pa")

    d1_e = p_exact[0] - mean_exact
    d2_e = p_exact[1] - mean_exact
    d3_e = p_exact[2] - mean_exact
    dev_scale_e = max(abs(d1_e), abs(d2_e), abs(d3_e))
    if dev_scale_e == 0:
        von_mises = 0.0
    else:
        ds_m, ds_e = _fraction_frexp(dev_scale_e)
        dp1 = float(d1_e / dev_scale_e)
        dp2 = float(d2_e / dev_scale_e)
        dp3 = float(d3_e / dev_scale_e)
        vm_norm = _SQRT_HALF * math.hypot(dp1 - dp2, dp2 - dp3, dp3 - dp1)
        von_mises = _scale_by_frexp(ds_m, ds_e, vm_norm, "von_mises_Pa")

    result = PrincipalStress2D(
        sigma_1, sigma_2, sigma_3, angle, von_mises, tresca,
        hydrostatic, hydrostatic)
    object.__setattr__(result, "_principal_in_plane", (s_max, s_min))
    return result


def _jacobi_symmetric_3x3(matrix):
    """Cyclic Jacobi eigendecomposition of a normalized symmetric 3x3 matrix."""
    a = [list(row) for row in matrix]
    v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    converged = False
    for _ in range(100):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            off = a[p][q]
            if abs(off) <= 1e-300:
                continue
            tau = (a[q][q] - a[p][p]) / (2.0 * off)
            if not math.isfinite(tau):
                continue
            if tau >= 0.0:
                t = 1.0 / (tau + math.hypot(1.0, tau))
            else:
                t = -1.0 / (-tau + math.hypot(1.0, tau))
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            app = a[p][p]
            aqq = a[q][q]
            a[p][p] = app - t * off
            a[q][q] = aqq + t * off
            a[p][q] = 0.0
            a[q][p] = 0.0
            for k in range(3):
                if k == p or k == q:
                    continue
                akp = a[k][p]
                akq = a[k][q]
                nkp = c * akp - s * akq
                nkq = s * akp + c * akq
                a[k][p] = nkp
                a[p][k] = nkp
                a[k][q] = nkq
                a[q][k] = nkq
            for r in range(3):
                vp = v[r][p]
                vq = v[r][q]
                v[r][p] = c * vp - s * vq
                v[r][q] = s * vp + c * vq
        off_diagonal = max(abs(a[0][1]), abs(a[0][2]), abs(a[1][2]))
        if off_diagonal <= 1e-15:
            converged = True
            break
        if off_diagonal != off_diagonal or off_diagonal == math.inf:
            break
    if not converged:
        raise ModelError("3D stress eigendecomposition did not converge")
    eigenvalues = [a[0][0], a[1][1], a[2][2]]
    order = sorted(range(3), key=lambda index: (-eigenvalues[index], index))
    vectors = []
    for index in order:
        vector = [v[r][index] for r in range(3)]
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm == 0.0:
            raise ModelError("3D stress eigendecomposition produced a zero vector")
        vector = [component / norm for component in vector]
        dominant = max(range(3), key=lambda r: abs(vector[r]))
        if vector[dominant] < 0.0:
            vector = [-component for component in vector]
        vectors.append(vector)
    if _determinant(vectors) < 0.0:
        vectors[2] = [-component for component in vectors[2]]
    return [eigenvalues[index] for index in order], vectors


def _verify_eigensystem(matrix, eigenvalues, vectors):
    for i in range(3):
        vector = vectors[i]
        product = [
            sum(matrix[r][c] * vector[c] for c in range(3))
            for r in range(3)
        ]
        residual = math.hypot(*(
            product[r] - eigenvalues[i] * vector[r] for r in range(3)))
        if not math.isfinite(residual) or residual > 1e-12:
            raise ModelError("3D stress eigenpair failed residual verification")
        for j in range(3):
            product = sum(
                vectors[i][r] * vectors[j][r] for r in range(3))
            target = 1.0 if i == j else 0.0
            if abs(product - target) > 1e-12:
                raise ModelError(
                    "3D stress eigenvectors failed orthonormality verification")
    if _determinant(vectors) < 0.0:
        raise ModelError("3D stress eigenvectors are not right-handed")


def principal_stresses_3d(sxx, syy, szz, sxy, syz, sxz):
    """Principal stresses and invariants of a symmetric 3D stress tensor.

    Component order is ``(sxx, syy, szz, sxy, syz, sxz)`` in Pa.  The
    hydrostatic mean stress is separated in exact rational arithmetic before
    normalizing the deviatoric tensor by its own maximum magnitude, so shear
    components and deviatoric invariants are never lost under large hydrostatic
    stress and trace cancellation cannot corrupt ``i1_Pa`` or ``j3_Pa3``.
    """
    sxx = _finite(sxx, "sxx")
    syy = _finite(syy, "syy")
    szz = _finite(szz, "szz")
    sxy = _finite(sxy, "sxy")
    syz = _finite(syz, "syz")
    sxz = _finite(sxz, "sxz")
    if (sxx == 0.0 and syy == 0.0 and szz == 0.0
            and sxy == 0.0 and syz == 0.0 and sxz == 0.0):
        return PrincipalStress3D(
            0.0, 0.0, 0.0,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    f_sxx = Fraction(sxx)
    f_syy = Fraction(syy)
    f_szz = Fraction(szz)
    f_sxy = Fraction(sxy)
    f_syz = Fraction(syz)
    f_sxz = Fraction(sxz)

    i1_exact = f_sxx + f_syy + f_szz
    mean_exact = i1_exact / 3
    i1 = _fraction_to_float(i1_exact, "i1_Pa")
    hydrostatic = _fraction_to_float(mean_exact, "hydrostatic_Pa")

    dxx_e = f_sxx - mean_exact
    dyy_e = f_syy - mean_exact
    dzz_e = f_szz - mean_exact
    dev_scale_e = max(
        abs(dxx_e), abs(dyy_e), abs(dzz_e),
        abs(f_sxy), abs(f_syz), abs(f_sxz))
    if dev_scale_e == 0:
        return PrincipalStress3D(
            hydrostatic, hydrostatic, hydrostatic,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            0.0, 0.0, hydrostatic, hydrostatic, i1, 0.0, 0.0, None)

    a = float(dxx_e / dev_scale_e)
    b = float(dyy_e / dev_scale_e)
    c = float(dzz_e / dev_scale_e)
    d = float(f_sxy / dev_scale_e)
    e = float(f_syz / dev_scale_e)
    f = float(f_sxz / dev_scale_e)
    matrix = ((a, d, f), (d, b, e), (f, e, c))
    eigenvalues, vectors = _jacobi_symmetric_3x3(matrix)
    _verify_eigensystem(matrix, eigenvalues, vectors)
    dp1, dp2, dp3 = eigenvalues

    ds_m, ds_e = _fraction_frexp(dev_scale_e)
    sigma_1 = _fraction_to_float(
        mean_exact + dev_scale_e * Fraction(dp1), "sigma_1_Pa")
    sigma_2 = _fraction_to_float(
        mean_exact + dev_scale_e * Fraction(dp2), "sigma_2_Pa")
    sigma_3 = _fraction_to_float(
        mean_exact + dev_scale_e * Fraction(dp3), "sigma_3_Pa")
    if sigma_2 > sigma_1:
        sigma_2 = sigma_1
    if sigma_3 > sigma_2:
        sigma_3 = sigma_2

    tresca = _scale_by_frexp(ds_m, ds_e, dp1 - dp3, "tresca_Pa")
    vm_norm = _SQRT_HALF * math.hypot(dp1 - dp2, dp2 - dp3, dp3 - dp1)
    von_mises = _scale_by_frexp(ds_m, ds_e, vm_norm, "von_mises_Pa")
    octahedral = _SQRT_TWO_THIRDS * von_mises
    if not math.isfinite(octahedral):
        raise ModelError("octahedral_shear_Pa is outside floating-point range")

    if vm_norm == 0.0:
        j2 = 0.0
        j3 = 0.0
        triaxiality = None
    else:
        j2 = _power_scaled_frexp(ds_m, ds_e, (vm_norm * vm_norm) / 3.0, 2)
        j3 = _power_scaled_frexp(ds_m, ds_e, dp1 * dp2 * dp3, 3)
        if mean_exact == 0:
            triaxiality = 0.0
        else:
            mm, me = _fraction_frexp(abs(mean_exact))
            sign = 1.0 if mean_exact > 0 else -1.0
            vm_m, vm_e = math.frexp(vm_norm)
            try:
                ratio = math.ldexp(sign * mm / (ds_m * vm_m), me - (ds_e + vm_e))
            except OverflowError:
                ratio = math.inf
            triaxiality = ratio if math.isfinite(ratio) else None
    return PrincipalStress3D(
        sigma_1, sigma_2, sigma_3,
        tuple(tuple(component for component in vector) for vector in vectors),
        von_mises, tresca, hydrostatic, hydrostatic, i1,
        j2, j3, triaxiality)


def _row_sequence(values, name):
    if isinstance(values, (str, bytes, bytearray)) or values is None:
        raise ModelError(f"{name} must be a sequence of element stresses")
    if isinstance(values, (tuple, list)):
        return values
    try:
        return tuple(values)
    except TypeError:
        raise ModelError(
            f"{name} must be a sequence of element stresses") from None


def _rows_to_principal(rows, dim=None):
    rows = tuple(rows)
    if not rows:
        return ()
    for row in rows:
        if not isinstance(row, (tuple, list)):
            raise ModelError("each element stress must be a tuple or list")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ModelError("element stress rows must have a uniform width")
    width = widths.pop()
    if dim is None:
        if width in (3, 4):
            dim = 2
        elif width in (6, 7):
            dim = 3
        else:
            raise ModelError("unsupported element stress row width")
    if dim == 2:
        if width not in (3, 4):
            raise ModelError("2D element stress rows must have 3 or 4 components")
        elements = []
        for row in rows:
            sxx = _finite(row[0], "sxx")
            syy = _finite(row[1], "syy")
            sxy = _finite(row[2], "sxy")
            if width == 4:
                _finite(row[3], "von_mises_Pa")
            elements.append(principal_stresses_2d(sxx, syy, sxy))
        return tuple(elements)
    if dim == 3:
        if width not in (6, 7):
            raise ModelError("3D element stress rows must have 6 or 7 components")
        elements = []
        for row in rows:
            sxx = _finite(row[0], "sxx")
            syy = _finite(row[1], "syy")
            szz = _finite(row[2], "szz")
            sxy = _finite(row[3], "sxy")
            syz = _finite(row[4], "syz")
            sxz = _finite(row[5], "sxz")
            if width == 7:
                _finite(row[6], "von_mises_Pa")
            elements.append(principal_stresses_3d(sxx, syy, szz, sxy, syz, sxz))
        return tuple(elements)
    raise ModelError("element stress dimension must be 2 or 3")


def _mechanical_principal(result):
    rows = _row_sequence(result.stress, "stress")
    mesh = getattr(result, "mesh", None)
    dim = getattr(mesh, "dim", None)
    if type(dim) is not int or dim not in (2, 3):
        dim = None
    if not rows:
        return ()
    if dim is None:
        for row in rows:
            if not isinstance(row, (tuple, list)):
                raise ModelError("each element stress must be a tuple or list")
        widths = {len(row) for row in rows}
        if len(widths) != 1:
            raise ModelError("element stress rows must have a uniform width")
        width = widths.pop()
        if width == 3:
            dim = 2
        elif width == 6:
            dim = 3
        else:
            raise ModelError("cannot determine element stress dimension")
    if dim == 2:
        stress_zz = getattr(result, "stress_zz", ()) or ()
        stress_tt = getattr(result, "stress_tt", ()) or ()
        if stress_tt and not stress_zz:
            stress_zz = stress_tt
        if stress_zz:
            if len(stress_zz) != len(rows):
                raise ModelError("out-of-plane stress count does not match cells")
            elements = []
            for row, szz_value in zip(rows, stress_zz):
                if not isinstance(row, (tuple, list)) or len(row) != 3:
                    raise ModelError("2D element stress row must have 3 components")
                sxx = _finite(row[0], "sxx")
                syy = _finite(row[1], "syy")
                sxy = _finite(row[2], "sxy")
                szz = _finite(szz_value, "szz")
                elements.append(
                    principal_stresses_2d(sxx, syy, sxy, szz=szz))
            return tuple(elements)
    return _rows_to_principal(rows, dim)


def element_principal_stresses(result):
    """Principal stresses for every element of a Catory result or raw rows.

    Accepts ``MechanicalResult`` (2D or 3D, including plane-strain and
    axisymmetric out-of-plane components), ``T6Result``, ``T10Result``,
    ``H8Result``, generic objects exposing ``stresses``/``element_stresses``
    or ``element_stresses_Pa``, and raw sequences of stress tuples.  T6
    stresses expose only the in-plane tensor, so their out-of-plane stress is
    zero; raw 4- or 7-component rows carry a trailing von Mises value that is
    validated and ignored here.
    """
    if isinstance(result, (tuple, list)):
        if not result:
            return ()
        if all(isinstance(row, (tuple, list)) for row in result):
            return _rows_to_principal(result)
        if all(not isinstance(row, (tuple, list)) for row in result):
            return _rows_to_principal((result,))
        raise ModelError("raw element stresses mix rows and scalar components")
    if hasattr(result, "stress"):
        return _mechanical_principal(result)
    for attribute in ("element_stresses_Pa", "stresses", "element_stresses"):
        if hasattr(result, attribute):
            rows = _row_sequence(
                getattr(result, attribute), attribute)
            return _rows_to_principal(rows)
    raise ModelError(
        "unsupported result type for element principal stresses "
        f"({type(result).__name__})")


def _mesh_points_and_cells(mesh):
    points_raw = getattr(mesh, "points", None)
    cells_raw = getattr(mesh, "cells", None)
    if (not isinstance(points_raw, (tuple, list))
            or not isinstance(cells_raw, (tuple, list))):
        raise ModelError("mesh must expose points and cells sequences")
    if not points_raw:
        raise ModelError("mesh has no point")
    if not cells_raw:
        raise ModelError("mesh has no cell")
    points = []
    for point in points_raw:
        if not isinstance(point, (tuple, list)) or len(point) not in (2, 3):
            raise ModelError("mesh points must have 2 or 3 coordinates")
        points.append(tuple(
            _finite(value, "coordinate") for value in point))
    dim = len(points[0])
    if any(len(point) != dim for point in points):
        raise ModelError("all mesh points must have the same dimension")
    mesh_dim = getattr(mesh, "dim", None)
    if mesh_dim is not None and (type(mesh_dim) is not int or mesh_dim != dim):
        raise ModelError("mesh dimension does not match its points")
    cells = []
    widths = set()
    for cell in cells_raw:
        if not isinstance(cell, (tuple, list)):
            raise ModelError("mesh cells must be node index sequences")
        widths.add(len(cell))
        nodes = tuple(
            _index(node, len(points), "node") for node in cell)
        if len(set(nodes)) != len(nodes):
            raise ModelError("duplicate node in mesh cell")
        cells.append(nodes)
    if len(widths) != 1:
        raise ModelError("mesh cells must all have the same node count")
    width = widths.pop()
    if dim == 2 and width not in (3, 6):
        raise ModelError("2D nodal averaging supports T3 and T6 meshes")
    if dim == 3 and width not in (4, 8, 10):
        raise ModelError("3D nodal averaging supports T4, T10 and H8 meshes")
    return points, cells, dim, width


def _difference(a, b, name):
    values = tuple(x - y for x, y in zip(a, b))
    if any(not math.isfinite(value) for value in values):
        raise ModelError(f"non-finite {name} geometry")
    return values


def _cell_unit_measure(points, cell, dim, width, element_index):
    if len({points[node] for node in cell}) != len(cell):
        raise ModelError(f"degenerate element {element_index}")
    if dim == 2:
        p0 = points[cell[0]]
        p1 = points[cell[1]]
        p2 = points[cell[2]]
        det_exact = (
            (Fraction(p1[0]) - Fraction(p0[0])) * (Fraction(p2[1]) - Fraction(p0[1]))
            - (Fraction(p1[1]) - Fraction(p0[1])) * (Fraction(p2[0]) - Fraction(p0[0]))
        )
        if det_exact == 0:
            raise ModelError(f"degenerate element {element_index}")
        u = _difference(p1, p0, "element")
        v = _difference(p2, p0, "element")
        scale = max(abs(u[0]), abs(u[1]), abs(v[0]), abs(v[1]))
        if not scale > 0.0:
            raise ModelError(f"degenerate element {element_index}")
        ux, uy = u[0] / scale, u[1] / scale
        vx, vy = v[0] / scale, v[1] / scale
        determinant = ux * vy - uy * vx
        if not math.isfinite(determinant) or determinant == 0.0:
            raise ModelError(f"degenerate element {element_index}")
        return 0.5 * abs(determinant), scale
    if width in (4, 10):
        p0 = points[cell[0]]
        p1 = points[cell[1]]
        p2 = points[cell[2]]
        p3 = points[cell[3]]
        u = _difference(p1, p0, "element")
        v = _difference(p2, p0, "element")
        w = _difference(p3, p0, "element")
        scale = max(abs(value) for vector in (u, v, w) for value in vector)
        if not scale > 0.0:
            raise ModelError(f"degenerate element {element_index}")
        u = tuple(value / scale for value in u)
        v = tuple(value / scale for value in v)
        w = tuple(value / scale for value in w)
        determinant = _dot(u, _cross(v, w))
        if not math.isfinite(determinant) or determinant == 0.0:
            raise ModelError(f"degenerate element {element_index}")
        return abs(determinant) / 6.0, scale
    # Hexahedral H8: 2x2x2 Gauss integration of the trilinear Jacobian.
    p0 = points[cell[0]]
    differences = [
        _difference(points[node], p0, "element") for node in cell
    ]
    scale = max(abs(value) for vector in differences for value in vector)
    if not scale > 0.0:
        raise ModelError(f"degenerate element {element_index}")
    coordinates = [
        tuple(value / scale for value in vector) for vector in differences
    ]
    def _h8_det(xi, eta, zeta):
        derivatives_xi = []
        derivatives_eta = []
        derivatives_zeta = []
        for sign_x, sign_y, sign_z in _H8_SIGNS:
            derivatives_xi.append(
                0.125 * sign_x * (1.0 + sign_y * eta) * (1.0 + sign_z * zeta))
            derivatives_eta.append(
                0.125 * sign_y * (1.0 + sign_x * xi) * (1.0 + sign_z * zeta))
            derivatives_zeta.append(
                0.125 * sign_z * (1.0 + sign_x * xi) * (1.0 + sign_y * eta))
        dx_dxi = math.fsum(
            derivatives_xi[k] * coordinates[k][0] for k in range(8))
        dx_deta = math.fsum(
            derivatives_eta[k] * coordinates[k][0] for k in range(8))
        dx_dzeta = math.fsum(
            derivatives_zeta[k] * coordinates[k][0] for k in range(8))
        dy_dxi = math.fsum(
            derivatives_xi[k] * coordinates[k][1] for k in range(8))
        dy_deta = math.fsum(
            derivatives_eta[k] * coordinates[k][1] for k in range(8))
        dy_dzeta = math.fsum(
            derivatives_zeta[k] * coordinates[k][1] for k in range(8))
        dz_dxi = math.fsum(
            derivatives_xi[k] * coordinates[k][2] for k in range(8))
        dz_deta = math.fsum(
            derivatives_eta[k] * coordinates[k][2] for k in range(8))
        dz_dzeta = math.fsum(
            derivatives_zeta[k] * coordinates[k][2] for k in range(8))
        det = (
            dx_dxi * (dy_deta * dz_dzeta - dy_dzeta * dz_deta)
            - dx_deta * (dy_dxi * dz_dzeta - dy_dzeta * dz_dxi)
            + dx_dzeta * (dy_dxi * dz_deta - dy_deta * dz_dxi)
        )
        if not math.isfinite(det) or det == 0.0:
            raise ModelError(f"degenerate element {element_index}")
        return det

    determinants = [
        _h8_det(sx * _GAUSS, sy * _GAUSS, sz * _GAUSS)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    sign = 1.0 if determinants[0] > 0.0 else -1.0
    if any(det * sign <= 0.0 for det in determinants):
        raise ModelError(f"degenerate or inverted element {element_index}")
    # Also verify corners and centroid so locally folded hexahedra are refused.
    for xi, eta, zeta in _H8_SIGNS + ((0.0, 0.0, 0.0),):
        if _h8_det(xi, eta, zeta) * sign <= 0.0:
            raise ModelError(f"degenerate or inverted element {element_index}")
    volume = abs(math.fsum(determinants))
    if not math.isfinite(volume) or volume <= 0.0:
        raise ModelError(f"degenerate element {element_index}")
    return volume, scale


def nodal_stress_average(mesh, element_stresses):
    """Area- or volume-weighted nodal average of element stress tensors.

    Supports T3/T6 2D meshes (3 tensor components ``sxx, syy, sxy``) and
    T4/T10/H8 3D meshes (6 components ``sxx, syy, szz, sxy, syz, sxz``).
    Rows of width 4 or 7 carry the solver's trailing von Mises value, which is
    validated and ignored.  The number of stress rows must equal the number of
    cells, every node must belong to at least one non-degenerate element and
    all geometry and stress values must be finite.  Geometry is scaled before
    area or volume evaluation and each stress component is scaled before the
    weighted average, so extreme coordinates and stresses cannot overflow or
    underflow.
    """
    points, cells, dim, width = _mesh_points_and_cells(mesh)
    rows = _row_sequence(element_stresses, "element_stresses")
    if len(rows) != len(cells):
        raise ModelError(
            "element stress count must match mesh cell count "
            f"({len(rows)} != {len(cells)})")
    component_count = 3 if dim == 2 else 6
    stress_rows = []
    for row in rows:
        if not isinstance(row, (tuple, list)):
            raise ModelError("each element stress must be a tuple or list")
        if len(row) not in (component_count, component_count + 1):
            raise ModelError(
                f"{dim}D element stress rows must have {component_count} "
                "components or that many plus von Mises")
        values = tuple(_finite(value, "element stress") for value in row)
        stress_rows.append(values[:component_count])
    weights_raw = []
    for element_index, cell in enumerate(cells):
        unit, scale = _cell_unit_measure(
            points, cell, dim, len(cell), element_index)
        mantissa, exponent = math.frexp(scale)
        scaled_unit = unit * (mantissa ** dim)
        weights_raw.append((scaled_unit, exponent * dim))
    node_elements = [[] for _ in points]
    for element_index, cell in enumerate(cells):
        for node in cell:
            node_elements[node].append(element_index)

    averages = []
    for node in range(len(points)):
        elems = node_elements[node]
        if not elems:
            raise ModelError(
                f"isolated node {node} has no incident element")
        local_max_exp = max(weights_raw[e][1] for e in elems)
        local_weights = []
        for e in elems:
            unit, exp = weights_raw[e]
            diff = exp - local_max_exp
            if diff < -1074:
                local_weights.append(0.0)
            else:
                try:
                    local_weights.append(math.ldexp(unit, diff))
                except (OverflowError, ValueError):
                    local_weights.append(0.0)
        total_weight = math.fsum(local_weights)
        if not (total_weight > 0.0 and math.isfinite(total_weight)):
            raise ModelError(
                f"node {node} has degenerate or underflowed averaging weights")
        values = []
        for component in range(component_count):
            local_scale = max(abs(stress_rows[e][component]) for e in elems)
            if local_scale == 0.0:
                values.append(0.0)
            else:
                normalized_average = (
                    math.fsum(
                        w * (stress_rows[e][component] / local_scale)
                        for w, e in zip(local_weights, elems))
                    / total_weight)
                value = _denormalize(
                    local_scale, normalized_average, "averaged element stress")
                values.append(value)
        averages.append(tuple(values))
    return tuple(averages)
