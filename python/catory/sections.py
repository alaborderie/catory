"""Exact cross-section geometric properties for frame and truss members.

The module builds frozen :class:`CrossSection` records for six standard
shapes.  Lengths are supplied in metres; areas are in m^2, second moments of
area and the Saint-Venant torsion constant in m^4, elastic section moduli in
m^3 and radii of gyration in m.

Axis conventions match :mod:`catory.frame2d`, :mod:`catory.frame3d` and the
modal frame members: ``y`` is the horizontal centroidal axis (height in the
cross-section plane), so ``iy_m4`` is the second moment of area about the
horizontal centroidal axis ``y``.  ``z`` is the vertical centroidal axis, so
``iz_m4`` is the second moment of area about the vertical centroidal axis
``z``.  The torsion constant ``j_torsion_m4`` is Saint-Venant's ``J``.

Numerical method
----------------
For polynomial shape properties, all lengths are first rescaled by a common
power of two with :func:`math.ldexp` so that the largest dimension lies in
``[0.5, 1)``.  Dimensionless products (differences of fourth powers for
tubes, factored thin-walled area and inertia terms for boxes, and so on) are
then evaluated exactly with :class:`fractions.Fraction`, so no catastrophic
cancellation occurs even for wall thicknesses of ``1e-10`` times the outer
dimension.  Tube and hollow-rectangle properties are evaluated directly from
exact fractions of the binary64 inputs, so a tiny wall-to-outer ratio does
not trigger premature rejection while the wall is still representable in
scaled form; every result is rescaled back with :func:`math.ldexp`, and
overflow, underflow to zero and subnormal results raise
:class:`ModelError`.

Rectangle torsion uses the exact Fourier series for Saint-Venant's constant,
summed with the high-precision tail of ``sum 1/n^5`` over odd integers so the
result is accurate to machine precision for every aspect ratio.  Hollow
rectangle torsion is the closed-cell Bredt-Batho formula (exact in the
thin-walled limit).  I-beam and T-section torsion sum the exact Saint-Venant
rectangle constants of their flange and web rectangles (exact in the
thin-walled open-section limit, and always respecting ``J <= Iy + Iz``).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import sys

from .errors import ModelError

_MIN_NORMAL = sys.float_info.min
_SHAPES = frozenset({
    "rectangle", "hollow_rectangle", "circle", "tube", "i_beam", "t_section",
})
_NUMERIC_FIELDS = (
    "area_m2", "iy_m4", "iz_m4", "j_torsion_m4", "wy_el_m3", "wz_el_m3",
    "ry_m", "rz_m", "centroid_z_m", "height_m", "width_m",
)
_TORSION_TANH_CUTOFF = 25.0


def _positive(value, name):
    """Finite real, non-bool, strictly positive float."""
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
    if not result > 0.0:
        raise ModelError(f"{name} must be greater than zero")
    return result


def _scale_lengths(values):
    """Rescale positive lengths by a common power of two.

    The largest length lands in ``[0.5, 1)``; any smaller length that
    underflows or becomes subnormal cannot be used safely and is rejected.
    """
    exponent = max(math.frexp(value)[1] for value in values.values())
    scaled = {}
    for name, value in values.items():
        result = math.ldexp(value, -exponent)
        if not math.isfinite(result) or result < _MIN_NORMAL:
            raise ModelError(
                f"{name} is out of range for the cross-section properties")
        scaled[name] = result
    return exponent, scaled


def _fraction_parts(value):
    """Return ``(mantissa, exponent)`` with ``value = mantissa * 2**exponent``
    and ``0.5 <= mantissa < 1`` for an exact positive fraction."""
    if value <= 0:
        raise ModelError("cross-section property must be positive")
    numerator = value.numerator
    denominator = value.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        mantissa = value / (1 << exponent)
    else:
        mantissa = value * (1 << -exponent)
    while mantissa >= 1:
        mantissa /= 2
        exponent += 1
    while mantissa < Fraction(1, 2):
        mantissa *= 2
        exponent -= 1
    return float(mantissa), exponent


def _checked_ldexp(mantissa, exponent, name):
    """Scale by a power of two, refusing overflow, zero and subnormals."""
    try:
        result = math.ldexp(mantissa, exponent)
    except (OverflowError, ValueError):
        raise ModelError(f"{name} overflows binary64") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} overflows binary64")
    if result == 0.0 or result < _MIN_NORMAL:
        raise ModelError(f"{name} underflows binary64")
    return result


def _rescale(value, factor, shift, name):
    """Evaluate ``value * factor * 2**shift`` for a positive Fraction."""
    mantissa, exponent = _fraction_parts(value)
    return _checked_ldexp(mantissa * factor, exponent + shift, name)


def _rescale_sqrt(value, factor, shift, name):
    """Evaluate ``sqrt(value * factor) * 2**shift`` for a positive Fraction."""
    mantissa, exponent = _fraction_parts(value)
    product = mantissa * factor
    if exponent % 2:
        root = math.sqrt(product * 2.0)
        exponent = (exponent - 1) // 2
    else:
        root = math.sqrt(product)
        exponent //= 2
    return _checked_ldexp(root, exponent + shift, name)


def _odd_fifth_reciprocal_sum():
    """High-precision ``sum_{n odd} 1/n^5 = (31/32) zeta(5)``.

    Direct summation to ``n = 1001`` plus the Euler-Maclaurin tail for the
    odd lattice of step two, accurate to the last bit of binary64.
    """
    n = 1001
    partial = math.fsum(1.0 / odd ** 5 for odd in range(1, n, 2))
    nf = float(n)
    tail = (
        nf ** -4 / 8.0
        + nf ** -5 / 2.0
        + (5.0 / 6.0) * nf ** -6
        - (7.0 / 3.0) * nf ** -8
        + 16.0 * nf ** -10
    )
    return partial + tail


_ODD_FIFTH_SUM = _odd_fifth_reciprocal_sum()


def _rectangle_torsion_factor(ratio):
    """Dimensionless factor in ``J = a^3 b * factor`` for ``ratio = a / b``.

    ``ratio`` is in ``(0, 1]`` with ``a`` the shorter side.  The series uses
    the exact identity ``tanh(n*pi*b/(2*a)) = 1`` once the argument reaches
    the binary64 saturation threshold, adding the remaining odd inverse
    fifth-power sum in closed form.
    """
    if ratio <= 1e-18:
        # The leading correction is O(ratio) < 1e-18, below binary64.
        return 1.0 / 3.0
    argument = math.pi / (2.0 * ratio)
    needed = max(1, math.ceil(_TORSION_TANH_CUTOFF / argument))
    if needed % 2 == 0:
        needed += 1
    terms = [_ODD_FIFTH_SUM]
    for n in range(1, needed, 2):
        # tanh(x) - 1 is added to the saturated unit sum.
        terms.append((math.tanh(n * argument) - 1.0) / n ** 5)
    total = math.fsum(terms)
    return 1.0 / 3.0 - (64.0 / math.pi ** 5) * ratio * total


def _sum_rectangle_torsions(rectangles):
    """Exact Saint-Venant torsion sum for constituent rectangles.

    Each entry is a ``(side_a, side_b)`` pair of scaled lengths; the
    contribution is ``short**3 * long * factor(short / long)`` with the exact
    rectangle Fourier-series factor.
    """
    total = Fraction(0)
    for side_a, side_b in rectangles:
        short, long = (
            (side_a, side_b) if side_a <= side_b else (side_b, side_a))
        feature = _rectangle_torsion_factor(float(short / long))
        total += short ** 3 * long * Fraction(feature)
    return total, 1.0


def _assemble(shape, exponent, height, width, centroid, area, iy, iz,
              torsion):
    """Turn dimensionless exact properties into a rescaled CrossSection.

    Each property is a ``(Fraction, factor)`` pair in scaled length units;
    ``factor`` carries constants such as powers of pi.
    """
    y_top = height - centroid
    y_max = centroid if centroid >= y_top else y_top
    half_width = width / 2
    area_f, area_factor = area
    iy_f, iy_factor = iy
    iz_f, iz_factor = iz
    torsion_f, torsion_factor = torsion
    return CrossSection(
        shape=shape,
        area_m2=_rescale(area_f, area_factor, 2 * exponent, "area_m2"),
        iy_m4=_rescale(iy_f, iy_factor, 4 * exponent, "iy_m4"),
        iz_m4=_rescale(iz_f, iz_factor, 4 * exponent, "iz_m4"),
        j_torsion_m4=_rescale(
            torsion_f, torsion_factor, 4 * exponent, "j_torsion_m4"),
        wy_el_m3=_rescale(
            iy_f / y_max, iy_factor, 3 * exponent, "wy_el_m3"),
        wz_el_m3=_rescale(
            iz_f / half_width, iz_factor, 3 * exponent, "wz_el_m3"),
        ry_m=_rescale_sqrt(
            iy_f / area_f, iy_factor / area_factor, exponent, "ry_m"),
        rz_m=_rescale_sqrt(
            iz_f / area_f, iz_factor / area_factor, exponent, "rz_m"),
        centroid_z_m=_rescale(centroid, 1.0, exponent, "centroid_z_m"),
        height_m=_rescale(height, 1.0, exponent, "height_m"),
        width_m=_rescale(width, 1.0, exponent, "width_m"),
    )


def _validate_section(section, *, uploaded=False):
    """Validate a CrossSection, optionally with JSON-storage strictness."""
    shape = section.shape
    if not isinstance(shape, str) or shape not in _SHAPES:
        raise ModelError(f"unknown cross-section shape {shape!r}")
    for name in _NUMERIC_FIELDS:
        value = getattr(section, name)
        if uploaded:
            if type(value) is not float:
                raise ModelError(f"{name} must be a finite float")
            result = value
        else:
            if isinstance(value, (str, bytes, bytearray, bool)):
                raise ModelError(
                    f"{name} must be a finite number ({type(value).__name__})")
            try:
                result = float(value)
            except (TypeError, ValueError, OverflowError):
                raise ModelError(
                    f"{name} must be a finite number "
                    f"({type(value).__name__})") from None
        if not math.isfinite(result):
            raise ModelError(f"{name} must be finite")
        if not result > 0.0:
            raise ModelError(f"{name} must be greater than zero")
        if result < _MIN_NORMAL:
            raise ModelError(f"{name} must be a normal positive value")
        if not uploaded:
            object.__setattr__(section, name, result)
    if not section.centroid_z_m <= section.height_m:
        raise ModelError("centroid_z_m must not exceed height_m")
    if section.j_torsion_m4 > (section.iy_m4 + section.iz_m4) * (
            1.0 + 1e-12):
        raise ModelError(
            "j_torsion_m4 must not exceed iy_m4 + iz_m4")


@dataclass(frozen=True)
class CrossSection:
    """Exact cross-section properties in SI units.

    ``iy_m4`` and ``iz_m4`` are second moments of area about the horizontal
    ``y`` and vertical ``z`` centroidal axes; ``j_torsion_m4`` is the
    Saint-Venant torsion constant.  ``wy_el_m3`` and ``wz_el_m3`` are the
    minimum elastic section moduli, using the farthest extreme fibre from the
    corresponding centroidal axis.  ``centroid_z_m`` is the vertical distance
    from the bottom fibre to the centroid.
    """

    shape: str
    area_m2: float
    iy_m4: float
    iz_m4: float
    j_torsion_m4: float
    wy_el_m3: float
    wz_el_m3: float
    ry_m: float
    rz_m: float
    centroid_z_m: float
    height_m: float
    width_m: float

    def __post_init__(self):
        _validate_section(self)

    def to_dict(self):
        """Strict JSON-serialisable dictionary; rejects NaN, Inf and tampering."""
        _validate_section(self, uploaded=True)
        return {
            "shape": self.shape,
            "area_m2": self.area_m2,
            "iy_m4": self.iy_m4,
            "iz_m4": self.iz_m4,
            "j_torsion_m4": self.j_torsion_m4,
            "wy_el_m3": self.wy_el_m3,
            "wz_el_m3": self.wz_el_m3,
            "ry_m": self.ry_m,
            "rz_m": self.rz_m,
            "centroid_z_m": self.centroid_z_m,
            "height_m": self.height_m,
            "width_m": self.width_m,
        }


def rectangle_section(*, width_m: float, height_m: float) -> CrossSection:
    """Solid rectangle of width ``b`` and height ``h``.

    ``A = b h``, ``Iy = b h^3 / 12``, ``Iz = h b^3 / 12`` and ``J`` is the
    exact Saint-Venant Fourier series for the rectangle.
    """
    width = _positive(width_m, "width_m")
    height = _positive(height_m, "height_m")
    exponent, scaled = _scale_lengths(
        {"width_m": width, "height_m": height})
    b = Fraction(scaled["width_m"])
    h = Fraction(scaled["height_m"])
    area = b * h
    iy = b * h ** 3 / 12
    iz = h * b ** 3 / 12
    short, long = (b, h) if b <= h else (h, b)
    ratio = float(short / long)
    feature = _rectangle_torsion_factor(ratio)
    torsion = (short ** 3 * long, feature)
    return _assemble(
        "rectangle", exponent, h, b, h / 2,
        (area, 1.0), (iy, 1.0), (iz, 1.0), torsion)


def hollow_rectangle_section(
        *, width_m: float, height_m: float,
        wall_thickness_m: float) -> CrossSection:
    """Rectangular box with uniform wall thickness ``t``.

    Polynomial inertia properties are exact.  Torsion uses the closed-cell
    Bredt-Batho formula ``J = 4 A_m^2 t / P_m`` with midline area
    ``A_m = (b - t)(h - t)`` and perimeter ``P_m = 2(b + h - 2t)``, exact in
    the thin-walled limit.
    """
    width = _positive(width_m, "width_m")
    height = _positive(height_m, "height_m")
    wall = _positive(wall_thickness_m, "wall_thickness_m")
    if wall >= 0.5 * width or wall >= 0.5 * height:
        raise ModelError(
            "wall_thickness_m must be strictly less than half of width_m "
            "and height_m")
    b = Fraction(width)
    h = Fraction(height)
    t = Fraction(wall)
    inner_b = b - 2 * t
    inner_h = h - 2 * t
    area = 2 * t * (b + h - 2 * t)
    iy = (b * h ** 3 - inner_b * inner_h ** 3) / 12
    iz = (h * b ** 3 - inner_h * inner_b ** 3) / 12
    midline_area = (b - t) * (h - t)
    midline_perimeter = 2 * (b + h - 2 * t)
    torsion = 4 * midline_area ** 2 * t / midline_perimeter
    return _assemble(
        "hollow_rectangle", 0, h, b, h / 2,
        (area, 1.0), (iy, 1.0), (iz, 1.0), (torsion, 1.0))


def circle_section(*, diameter_m: float) -> CrossSection:
    """Solid circle of diameter ``D``."""
    diameter = _positive(diameter_m, "diameter_m")
    exponent, scaled = _scale_lengths({"diameter_m": diameter})
    d = Fraction(scaled["diameter_m"])
    area = d ** 2
    iy = d ** 4
    return _assemble(
        "circle", exponent, d, d, d / 2,
        (area, math.pi / 4),
        (iy, math.pi / 64),
        (iy, math.pi / 64),
        (2 * iy, math.pi / 64))


def tube_section(
        *, outer_diameter_m: float, wall_thickness_m: float) -> CrossSection:
    """Circular tube with outer diameter ``D`` and uniform wall ``t``.

    The fourth-power differences are evaluated through the factored form
    ``D^4 - d^4 = (D - d)(D + d)(D^2 + d^2)`` with ``d = D - 2t`` and exact
    rational arithmetic, so even ``t / D = 1e-10`` retains full accuracy.
    """
    diameter = _positive(outer_diameter_m, "outer_diameter_m")
    wall = _positive(wall_thickness_m, "wall_thickness_m")
    if wall >= 0.5 * diameter:
        raise ModelError(
            "wall_thickness_m must be strictly less than half of "
            "outer_diameter_m")
    outer = Fraction(diameter)
    t = Fraction(wall)
    inner = outer - 2 * t
    # pi/4 * (D^2 - d^2) = pi/4 * 4 t (D - t).
    area = 4 * t * (outer - t)
    iy = (outer - inner) * (outer + inner) * (outer ** 2 + inner ** 2)
    return _assemble(
        "tube", 0, outer, outer, outer / 2,
        (area, math.pi / 4),
        (iy, math.pi / 64),
        (iy, math.pi / 64),
        (2 * iy, math.pi / 64))


def i_beam_section(
        *, height_m: float, flange_width_m: float,
        web_thickness_m: float, flange_thickness_m: float) -> CrossSection:
    """Doubly symmetric I-beam with equal top and bottom flanges.

    The torsion constant is the sum of the exact Saint-Venant rectangle
    constants of the two flanges and the web:
    ``J = 2 J_rect(b_f, t_f) + J_rect(t_w, h - 2 t_f)``.  It reduces to the
    open-section thin-walled value ``(2 b_f t_f^3 + (h - 2 t_f) t_w^3) / 3``
    for thin walls and always respects the physical bound ``J <= Iy + Iz``.
    """
    height = _positive(height_m, "height_m")
    flange_width = _positive(flange_width_m, "flange_width_m")
    web = _positive(web_thickness_m, "web_thickness_m")
    flange = _positive(flange_thickness_m, "flange_thickness_m")
    if web >= flange_width:
        raise ModelError(
            "web_thickness_m must be strictly less than flange_width_m")
    if flange >= 0.5 * height:
        raise ModelError(
            "flange_thickness_m must be strictly less than half of height_m")
    exponent, scaled = _scale_lengths({
        "height_m": height, "flange_width_m": flange_width,
        "web_thickness_m": web, "flange_thickness_m": flange,
    })
    h = Fraction(scaled["height_m"])
    bf = Fraction(scaled["flange_width_m"])
    tw = Fraction(scaled["web_thickness_m"])
    tf = Fraction(scaled["flange_thickness_m"])
    web_height = h - 2 * tf
    area = 2 * bf * tf + web_height * tw
    iy = (bf * h ** 3 - (bf - tw) * web_height ** 3) / 12
    iz = (2 * tf * bf ** 3 + web_height * tw ** 3) / 12
    torsion = _sum_rectangle_torsions(
        [(bf, tf), (bf, tf), (tw, web_height)])
    return _assemble(
        "i_beam", exponent, h, bf, h / 2,
        (area, 1.0), (iy, 1.0), (iz, 1.0), torsion)


def t_section(
        *, height_m: float, flange_width_m: float,
        web_thickness_m: float, flange_thickness_m: float) -> CrossSection:
    """T-section with a top flange and central web.

    The vertical centroid is measured from the bottom fibre of the web.  The
    inertia about the horizontal centroidal axis is summed directly with the
    parallel-axis theorem (no subtraction of large nearly equal terms).
    Torsion is the sum of the exact Saint-Venant rectangle constants of the
    flange and web: ``J = J_rect(b_f, t_f) + J_rect(t_w, h - t_f)``.  It
    reduces to the open-section thin-walled value
    ``(b_f t_f^3 + (h - t_f) t_w^3) / 3`` for thin walls and always respects
    the physical bound ``J <= Iy + Iz``.
    """
    height = _positive(height_m, "height_m")
    flange_width = _positive(flange_width_m, "flange_width_m")
    web = _positive(web_thickness_m, "web_thickness_m")
    flange = _positive(flange_thickness_m, "flange_thickness_m")
    if web >= flange_width:
        raise ModelError(
            "web_thickness_m must be strictly less than flange_width_m")
    if flange >= height:
        raise ModelError(
            "flange_thickness_m must be strictly less than height_m")
    exponent, scaled = _scale_lengths({
        "height_m": height, "flange_width_m": flange_width,
        "web_thickness_m": web, "flange_thickness_m": flange,
    })
    h = Fraction(scaled["height_m"])
    bf = Fraction(scaled["flange_width_m"])
    tw = Fraction(scaled["web_thickness_m"])
    tf = Fraction(scaled["flange_thickness_m"])
    web_height = h - tf
    flange_area = bf * tf
    web_area = tw * web_height
    area = flange_area + web_area
    y_flange = h - tf / 2
    y_web = web_height / 2
    centroid = (flange_area * y_flange + web_area * y_web) / area
    iy = (
        bf * tf ** 3 / 12 + flange_area * (centroid - y_flange) ** 2
        + tw * web_height ** 3 / 12 + web_area * (centroid - y_web) ** 2
    )
    iz = (tf * bf ** 3 + web_height * tw ** 3) / 12
    torsion = _sum_rectangle_torsions([(bf, tf), (tw, web_height)])
    return _assemble(
        "t_section", exponent, h, bf, centroid,
        (area, 1.0), (iy, 1.0), (iz, 1.0), torsion)
