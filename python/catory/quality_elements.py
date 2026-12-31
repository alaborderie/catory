"""Opt-in geometric quality diagnostics for Q4, H8, T6, Q8 and T10 meshes.

The diagnostics are strictly read-only: the input mesh is never modified and
no solver or Blood executable is invoked.  Only the Python standard library
is used.

Every element is recentered with exact rational arithmetic (``Fraction``) and
scaled by a power of two derived from its largest edge, so geometric quality
is translation invariant at large coordinates and never suffers intermediate
overflow/underflow for extreme element scales.  The Jacobian determinant is
bounded globally on the reference cell: exactly for bilinear Q4 and quadratic
T6, and with certified Bernstein-Bezier subdivision for H8 (quadratic tensor
product), Q8 (bicubic 4x4 de Casteljau) and T10 (cubic tetrahedral 20x20
Bernstein with 1-to-8 subdivision).  A locally inverted or degenerate element
is reported with ``is_valid = False`` and ``jacobian_ratio <= 0.0`` instead of
raising, so that the offending element can be identified.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from statistics import median
import sys

from . import _check
from .errors import ModelError
from .h8 import MeshH8
from .q4 import MeshQ4
from .q8 import MeshQ8
from .t6 import MeshT6
from .t10 import MeshT10

_JSON_COUNTER_LIMIT = 10**9
_ELEMENT_DIMENSIONS = {"Q4": 2, "H8": 3, "T6": 2, "Q8": 2, "T10": 3}

# Corner-to-corner edges of each reference cell in the VTK node ordering used
# by the catory mesh dataclasses.
_CORNER_EDGES = {
    "Q4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "H8": (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ),
    "T6": ((0, 1), (1, 2), (2, 0)),
    "Q8": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "T10": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
}

# Edge midpoint node index for the quadratic elements, keyed by the sorted
# corner pair.
_EDGE_MIDNODES = {
    "Q4": {},
    "H8": {},
    "T6": {(0, 1): 3, (1, 2): 4, (0, 2): 5},
    "Q8": {(0, 1): 4, (1, 2): 5, (2, 3): 6, (0, 3): 7},
    "T10": {
        (0, 1): 4, (1, 2): 5, (0, 2): 6,
        (0, 3): 7, (1, 3): 8, (2, 3): 9,
    },
}

_H8_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
_T10_FACES = (
    (0, 1, 2),
    (0, 1, 3),
    (0, 2, 3),
    (1, 2, 3),
)

_CORNER_COUNTS = {
    "Q4": 4,
    "H8": 8,
    "T6": 3,
    "Q8": 4,
    "T10": 4,
}

# 2x2 Gauss-Legendre on [-1, 1]^2, weights per direction 1.0.
_Q4_GAUSS_COORD = 1.0 / math.sqrt(3.0)
_Q4_GAUSS = tuple(
    (sx * _Q4_GAUSS_COORD, sy * _Q4_GAUSS_COORD, 1.0)
    for sx in (-1.0, 1.0)
    for sy in (-1.0, 1.0)
)
_Q4_SIGNS = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
_Q4_SIGNS_INT = ((-1, -1), (1, -1), (1, 1), (-1, 1))

# 2x2x2 Gauss-Legendre on [-1, 1]^3, weights per direction 1.0.
_H8_GAUSS = tuple(
    (sx * _Q4_GAUSS_COORD, sy * _Q4_GAUSS_COORD,
     sz * _Q4_GAUSS_COORD, 1.0)
    for sx in (-1.0, 1.0)
    for sy in (-1.0, 1.0)
    for sz in (-1.0, 1.0)
)
_H8_SIGNS = (
    (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
)

# 3-point degree-2 Hammer quadrature on the reference T6 triangle.
_T6_HAMMER = (
    (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
)

# 3x3 Gauss-Legendre on [-1, 1]^2 (exact through degree 5 per direction).
_Q8_GAUSS_COORD = math.sqrt(3.0 / 5.0)
_Q8_GAUSS_1D = (
    (-_Q8_GAUSS_COORD, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (_Q8_GAUSS_COORD, 5.0 / 9.0),
)
_Q8_GAUSS = tuple(
    (xi, eta, wxi * weta)
    for xi, wxi in _Q8_GAUSS_1D
    for eta, weta in _Q8_GAUSS_1D
)

# 5-point degree-3 Keast rule on the reference tetrahedron (weights sum 1/6).
_T10_KEAST = (
    ((0.25, 0.25, 0.25, 0.25), -2.0 / 15.0),
    ((0.5, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0), 3.0 / 40.0),
    ((1.0 / 6.0, 0.5, 1.0 / 6.0, 1.0 / 6.0), 3.0 / 40.0),
    ((1.0 / 6.0, 1.0 / 6.0, 0.5, 1.0 / 6.0), 3.0 / 40.0),
    ((1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5), 3.0 / 40.0),
)

# Bernstein sample coordinates and inverse Vandermonde for degree 2 and 3.
_QUAD_SAMPLE_COORDS = (-1.0, 0.0, 1.0)
_QUAD_BERNSTEIN_INV = (
    (1.0, 0.0, 0.0),
    (-0.5, 2.0, -0.5),
    (0.0, 0.0, 1.0),
)
_CUBIC_SAMPLE_COORDS = (-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0)
_CUBIC_BERNSTEIN_INV = (
    (1.0, 0.0, 0.0, 0.0),
    (-5.0 / 6.0, 3.0, -1.5, 1.0 / 3.0),
    (1.0 / 3.0, -1.5, 3.0, -5.0 / 6.0),
    (0.0, 0.0, 0.0, 1.0),
)

_T10_BERNSTEIN_LATTICE = tuple(
    (i, j, k, 3 - i - j - k)
    for i in range(4)
    for j in range(4 - i)
    for k in range(4 - i - j)
)
_T10_LATTICE_INDEX = {
    lattice: index for index, lattice in enumerate(_T10_BERNSTEIN_LATTICE)
}
_T10_CORNER_INDICES = tuple(
    _T10_LATTICE_INDEX[corner]
    for corner in (
        (3, 0, 0, 0), (0, 3, 0, 0), (0, 0, 3, 0), (0, 0, 0, 3)
    )
)


def _build_t10_bernstein_inv():
    """Exact inverse of the 20x20 cubic tetrahedral Bernstein Vandermonde."""
    fact = (1, 1, 2, 6)
    n = len(_T10_BERNSTEIN_LATTICE)
    aug = []
    for row_index, (r0, r1, r2, r3) in enumerate(_T10_BERNSTEIN_LATTICE):
        u = (
            Fraction(r0, 3), Fraction(r1, 3),
            Fraction(r2, 3), Fraction(r3, 3),
        )
        row = []
        for i, j, k, l in _T10_BERNSTEIN_LATTICE:
            coeff = Fraction(6, fact[i] * fact[j] * fact[k] * fact[l])
            row.append(
                coeff * (u[0] ** i) * (u[1] ** j)
                * (u[2] ** k) * (u[3] ** l))
        row.extend(
            Fraction(1 if col == row_index else 0) for col in range(n))
        aug.append(row)
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [value / scale for value in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [
                    aug[r][c] - factor * aug[col][c]
                    for c in range(2 * n)
                ]
    return tuple(tuple(float(value) for value in row[n:]) for row in aug)


_T10_BERNSTEIN_INV = _build_t10_bernstein_inv()
_T10_ROOT_VERTICES = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


# ---------------------------------------------------------------------------
# Strict JSON validation and public dataclasses
# ---------------------------------------------------------------------------

def _json_counter(value, name, *, minimum=0, maximum=_JSON_COUNTER_LIMIT):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > maximum):
        raise ModelError(f"{name} must be an integer in range")
    return int(value)


def _finite_json_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{name} must be a finite number")
    if isinstance(value, int):
        if value > _JSON_COUNTER_LIMIT:
            raise ModelError(f"{name} integer is outside 0..10**9")
        try:
            result = float(value)
        except OverflowError:
            raise ModelError(f"{name} must be finite") from None
    else:
        result = float(value)
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _validate_element_type(value, label="element_type"):
    if not isinstance(value, str) or value not in _ELEMENT_DIMENSIONS:
        raise ModelError(f"{label} must be one of Q4, H8, T6, Q8 or T10")
    return value


def _checked_element_dict(element, label="element"):
    if not isinstance(element, HigherOrderElementQuality):
        raise ModelError(f"{label} must be a HigherOrderElementQuality")
    element_index = _json_counter(element.element_index, "element_index")
    element_type = _validate_element_type(
        element.element_type, "element_type")
    measure = _finite_json_number(element.measure, "measure")
    min_edge = _finite_json_number(element.min_edge_m, "min_edge_m")
    max_edge = _finite_json_number(element.max_edge_m, "max_edge_m")
    aspect = _finite_json_number(element.aspect_ratio, "aspect_ratio")
    min_angle = _finite_json_number(
        element.min_corner_angle_deg, "min_corner_angle_deg")
    max_angle = _finite_json_number(
        element.max_corner_angle_deg, "max_corner_angle_deg")
    jacobian_ratio = _finite_json_number(
        element.jacobian_ratio, "jacobian_ratio")
    offset = _finite_json_number(
        element.max_midnode_offset_ratio, "max_midnode_offset_ratio")
    if element.is_valid is not True and element.is_valid is not False:
        raise ModelError("is_valid must be True or False")
    if measure < 0.0:
        raise ModelError("measure must be non-negative")
    if min_edge < 0.0 or max_edge < 0.0:
        raise ModelError("edge lengths must be non-negative")
    if aspect < 0.0:
        raise ModelError("aspect_ratio must be non-negative")
    if not (0.0 <= min_angle <= 180.0 and 0.0 <= max_angle <= 180.0):
        raise ModelError("corner angles must lie in 0..180 degrees")
    if min_angle > max_angle:
        raise ModelError("min_corner_angle_deg exceeds max_corner_angle_deg")
    if offset < 0.0:
        raise ModelError("max_midnode_offset_ratio must be non-negative")
    return {
        "element_index": element_index,
        "element_type": element_type,
        "measure": measure,
        "min_edge_m": min_edge,
        "max_edge_m": max_edge,
        "aspect_ratio": aspect,
        "min_corner_angle_deg": min_angle,
        "max_corner_angle_deg": max_angle,
        "jacobian_ratio": jacobian_ratio,
        "max_midnode_offset_ratio": offset,
        "is_valid": element.is_valid,
    }


@dataclass(frozen=True)
class HigherOrderElementQuality:
    """Geometric metrics of one Q4, H8, T6, Q8 or T10 element."""

    element_index: int
    element_type: str
    measure: float
    min_edge_m: float
    max_edge_m: float
    aspect_ratio: float
    min_corner_angle_deg: float
    max_corner_angle_deg: float
    jacobian_ratio: float
    max_midnode_offset_ratio: float
    is_valid: bool

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN, infinity or bool ints)."""
        return _checked_element_dict(self)


@dataclass(frozen=True)
class HigherOrderMeshQuality:
    """Deterministic quality report for a homogeneous higher-order mesh."""

    element_type: str
    dimension: int
    n_nodes: int
    n_elements: int
    n_invalid_elements: int
    total_measure: float
    min_aspect_ratio: float
    max_aspect_ratio: float
    median_aspect_ratio: float
    min_jacobian_ratio: float
    max_midnode_offset_ratio: float
    worst_element_index: int
    elements: tuple[HigherOrderElementQuality, ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN, infinity or bool ints)."""
        element_type = _validate_element_type(self.element_type)
        dimension = _json_counter(self.dimension, "dimension", minimum=2,
                                  maximum=3)
        if dimension != _ELEMENT_DIMENSIONS[element_type]:
            raise ModelError("dimension does not match element_type")
        n_nodes = _json_counter(self.n_nodes, "n_nodes")
        n_elements = _json_counter(self.n_elements, "n_elements")
        n_invalid = _json_counter(
            self.n_invalid_elements, "n_invalid_elements")
        if not isinstance(self.elements, (tuple, list)):
            raise ModelError("elements must be a sequence")
        if len(self.elements) != n_elements:
            raise ModelError("elements length does not match n_elements")
        if n_invalid > n_elements:
            raise ModelError("n_invalid_elements exceeds n_elements")
        total_measure = _finite_json_number(
            self.total_measure, "total_measure")
        min_aspect = _finite_json_number(
            self.min_aspect_ratio, "min_aspect_ratio")
        max_aspect = _finite_json_number(
            self.max_aspect_ratio, "max_aspect_ratio")
        median_aspect = _finite_json_number(
            self.median_aspect_ratio, "median_aspect_ratio")
        min_jacobian = _finite_json_number(
            self.min_jacobian_ratio, "min_jacobian_ratio")
        max_offset = _finite_json_number(
            self.max_midnode_offset_ratio, "max_midnode_offset_ratio")
        worst = _json_counter(
            self.worst_element_index, "worst_element_index",
            maximum=_JSON_COUNTER_LIMIT)
        if n_elements == 0:
            if worst != 0:
                raise ModelError("worst_element_index must be 0 for empty report")
        elif worst >= n_elements:
            raise ModelError("worst_element_index is out of range")
        if total_measure < 0.0:
            raise ModelError("total_measure must be non-negative")
        if min_aspect < 0.0 or max_aspect < 0.0 or median_aspect < 0.0:
            raise ModelError("aspect ratios must be non-negative")
        if max_offset < 0.0:
            raise ModelError("max_midnode_offset_ratio must be non-negative")
        dicts = []
        invalid_count = 0
        for index, element in enumerate(self.elements):
            item = _checked_element_dict(
                element, f"element {index}")
            if item["element_type"] != element_type:
                raise ModelError("element type mismatch in report")
            if not item["is_valid"]:
                invalid_count += 1
            dicts.append(item)
        if invalid_count != n_invalid:
            raise ModelError(
                "n_invalid_elements does not match the element reports")
        return {
            "element_type": element_type,
            "dimension": dimension,
            "n_nodes": n_nodes,
            "n_elements": n_elements,
            "n_invalid_elements": n_invalid,
            "total_measure": total_measure,
            "min_aspect_ratio": min_aspect,
            "max_aspect_ratio": max_aspect,
            "median_aspect_ratio": median_aspect,
            "min_jacobian_ratio": min_jacobian,
            "max_midnode_offset_ratio": max_offset,
            "worst_element_index": worst,
            "elements": dicts,
        }


# ---------------------------------------------------------------------------
# Exact rational and numerical helpers
# ---------------------------------------------------------------------------

def _sqrt_fraction(value):
    """Floating square root of a non-negative rational without underflow."""
    if value <= 0:
        return 0.0
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if exponent % 2:
        exponent -= 1
    scaled = value / (Fraction(2) ** exponent)
    try:
        factor = math.ldexp(1.0, exponent // 2)
    except OverflowError:
        return math.inf
    result = math.sqrt(float(scaled)) * factor
    return result


def _fraction_binary_exponent(value):
    """Return e with 1 <= value * 2**-e < 2 for a positive Fraction."""
    if value <= 0:
        raise ValueError("binary exponent requires a positive Fraction")
    numerator = value.numerator
    denominator = value.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        lower = Fraction(1 << exponent)
    else:
        lower = Fraction(1, 1 << (-exponent))
    if value < lower:
        exponent -= 1
        lower = Fraction(2) ** exponent
    upper = lower * 2
    if value >= upper:
        exponent += 1
    return exponent


def _fraction_to_float(value):
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _sub_frac(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot_frac(a, b):
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def _cross3_frac(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _angle_vectors_deg(first, second):
    """Angle between two vectors (exact rational components) in degrees."""
    if len(first) == 2:
        dot = first[0] * second[0] + first[1] * second[1]
        cross = first[0] * second[1] - first[1] * second[0]
        cross_sq = cross * cross
        dot_sq = dot * dot
        if dot_sq == 0 and cross_sq == 0:
            return None
        if dot_sq >= cross_sq:
            sign = 1.0 if dot > 0 else (-1.0 if dot < 0 else 0.0)
            sin_scaled = _sqrt_fraction(cross_sq / dot_sq)
            cos_scaled = sign
        else:
            sin_scaled = 1.0
            sign = 1.0 if dot > 0 else (-1.0 if dot < 0 else 0.0)
            cos_scaled = sign * _sqrt_fraction(dot_sq / cross_sq)
        angle = math.degrees(math.atan2(sin_scaled, cos_scaled))
    else:
        dot = _dot_frac(first, second)
        if _dot_frac(first, first) == 0 or _dot_frac(second, second) == 0:
            return None
        cross = _cross3_frac(first, second)
        cross_sq = _dot_frac(cross, cross)
        dot_sq = dot * dot
        if dot_sq == 0 and cross_sq == 0:
            return None
        if dot_sq >= cross_sq:
            sign = 1.0 if dot > 0 else (-1.0 if dot < 0 else 0.0)
            sin_scaled = _sqrt_fraction(cross_sq / dot_sq)
            cos_scaled = sign
        else:
            sin_scaled = 1.0
            sign = 1.0 if dot > 0 else (-1.0 if dot < 0 else 0.0)
            cos_scaled = sign * _sqrt_fraction(dot_sq / cross_sq)
        angle = math.degrees(math.atan2(sin_scaled, cos_scaled))
    if not math.isfinite(angle):
        return None
    return angle


def _vector_norm_sq_frac(vector):
    return sum((value * value for value in vector), Fraction(0))


# ---------------------------------------------------------------------------
# Reference shape gradients and determinants on scaled coordinates
# ---------------------------------------------------------------------------

def _q4_det(xs, ys, xi, eta):
    dx_dxi_terms = []
    dx_deta_terms = []
    dy_dxi_terms = []
    dy_deta_terms = []
    for k, (sx, sy) in enumerate(_Q4_SIGNS):
        dxi = 0.25 * sx * (1.0 + sy * eta)
        deta = 0.25 * sy * (1.0 + sx * xi)
        dx_dxi_terms.append(dxi * xs[k])
        dx_deta_terms.append(deta * xs[k])
        dy_dxi_terms.append(dxi * ys[k])
        dy_deta_terms.append(deta * ys[k])
    dx_dxi = math.fsum(dx_dxi_terms)
    dx_deta = math.fsum(dx_deta_terms)
    dy_dxi = math.fsum(dy_dxi_terms)
    dy_deta = math.fsum(dy_deta_terms)
    return math.fsum((dx_dxi * dy_deta, -dx_deta * dy_dxi))


def _q4_exact_corner_determinants(xs, ys):
    """Exact determinants at the four corners of the reference square."""
    values = []
    for xi, eta in _Q4_SIGNS_INT:
        dx_dxi = Fraction(0)
        dx_deta = Fraction(0)
        dy_dxi = Fraction(0)
        dy_deta = Fraction(0)
        for k, (sx, sy) in enumerate(_Q4_SIGNS_INT):
            dxi = Fraction(sx * (1 + sy * eta), 4)
            deta = Fraction(sy * (1 + sx * xi), 4)
            dx_dxi += dxi * xs[k]
            dx_deta += deta * xs[k]
            dy_dxi += dxi * ys[k]
            dy_deta += deta * ys[k]
        values.append(dx_dxi * dy_deta - dx_deta * dy_dxi)
    return tuple(values)


def _h8_det(xs, ys, zs, xi, eta, zeta):
    dx_dxi_terms = []
    dx_deta_terms = []
    dx_dzeta_terms = []
    dy_dxi_terms = []
    dy_deta_terms = []
    dy_dzeta_terms = []
    dz_dxi_terms = []
    dz_deta_terms = []
    dz_dzeta_terms = []
    for k, (sx, sy, sz) in enumerate(_H8_SIGNS):
        dxi = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
        deta = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta)
        dzeta = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)
        dx_dxi_terms.append(dxi * xs[k])
        dx_deta_terms.append(deta * xs[k])
        dx_dzeta_terms.append(dzeta * xs[k])
        dy_dxi_terms.append(dxi * ys[k])
        dy_deta_terms.append(deta * ys[k])
        dy_dzeta_terms.append(dzeta * ys[k])
        dz_dxi_terms.append(dxi * zs[k])
        dz_deta_terms.append(deta * zs[k])
        dz_dzeta_terms.append(dzeta * zs[k])
    a = math.fsum(dx_dxi_terms)
    b = math.fsum(dx_deta_terms)
    c = math.fsum(dx_dzeta_terms)
    d = math.fsum(dy_dxi_terms)
    e = math.fsum(dy_deta_terms)
    f = math.fsum(dy_dzeta_terms)
    g = math.fsum(dz_dxi_terms)
    h = math.fsum(dz_deta_terms)
    i = math.fsum(dz_dzeta_terms)
    return math.fsum((
        a * (e * i - f * h),
        -b * (d * i - f * g),
        c * (d * h - e * g),
    ))


def _t6_derivatives(xi, eta):
    l0 = 1.0 - xi - eta
    l1 = xi
    l2 = eta
    dxi = (
        1.0 - 4.0 * l0,
        4.0 * l1 - 1.0,
        0.0,
        4.0 * (l0 - l1),
        4.0 * l2,
        -4.0 * l2,
    )
    deta = (
        1.0 - 4.0 * l0,
        0.0,
        4.0 * l2 - 1.0,
        -4.0 * l1,
        4.0 * l1,
        4.0 * (l0 - l2),
    )
    return dxi, deta


def _t6_det(xs, ys, xi, eta):
    dxi, deta = _t6_derivatives(xi, eta)
    dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(6))
    dx_deta = math.fsum(deta[k] * xs[k] for k in range(6))
    dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(6))
    dy_deta = math.fsum(deta[k] * ys[k] for k in range(6))
    return math.fsum((dx_dxi * dy_deta, -dx_deta * dy_dxi))


def _q8_derivatives(xi, eta):
    dxi = [0.0] * 8
    deta = [0.0] * 8
    for k, (sx, sy) in enumerate(_Q4_SIGNS):
        dxi[k] = 0.25 * sx * (1.0 + sy * eta) * (2.0 * sx * xi + sy * eta)
        deta[k] = 0.25 * sy * (1.0 + sx * xi) * (sx * xi + 2.0 * sy * eta)
    for k, sy in ((4, -1.0), (6, 1.0)):
        dxi[k] = -xi * (1.0 + sy * eta)
        deta[k] = 0.5 * sy * (1.0 - xi * xi)
    for k, sx in ((5, 1.0), (7, -1.0)):
        dxi[k] = 0.5 * sx * (1.0 - eta * eta)
        deta[k] = -eta * (1.0 + sx * xi)
    return dxi, deta


def _q8_det(xs, ys, xi, eta):
    dxi, deta = _q8_derivatives(xi, eta)
    dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(8))
    dx_deta = math.fsum(deta[k] * xs[k] for k in range(8))
    dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(8))
    dy_deta = math.fsum(deta[k] * ys[k] for k in range(8))
    return math.fsum((dx_dxi * dy_deta, -dx_deta * dy_dxi))


_T10_DL_DXI = (-1.0, 1.0, 0.0, 0.0)
_T10_DL_DETA = (-1.0, 0.0, 1.0, 0.0)
_T10_DL_DZETA = (-1.0, 0.0, 0.0, 1.0)
_T10_EDGE_PAIRS = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def _t10_derivatives(L0, L1, L2, L3):
    L = (L0, L1, L2, L3)
    dxi = [0.0] * 10
    deta = [0.0] * 10
    dzeta = [0.0] * 10
    for index in range(4):
        derivative = 4.0 * L[index] - 1.0
        dxi[index] = derivative * _T10_DL_DXI[index]
        deta[index] = derivative * _T10_DL_DETA[index]
        dzeta[index] = derivative * _T10_DL_DZETA[index]
    for offset, (i, j) in enumerate(_T10_EDGE_PAIRS):
        node = 4 + offset
        li, lj = L[i], L[j]
        dxi[node] = 4.0 * (lj * _T10_DL_DXI[i] + li * _T10_DL_DXI[j])
        deta[node] = 4.0 * (lj * _T10_DL_DETA[i] + li * _T10_DL_DETA[j])
        dzeta[node] = 4.0 * (lj * _T10_DL_DZETA[i] + li * _T10_DL_DZETA[j])
    return dxi, deta, dzeta


def _t10_det(xs, ys, zs, bary):
    dxi, deta, dzeta = _t10_derivatives(*bary)
    dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(10))
    dx_deta = math.fsum(deta[k] * xs[k] for k in range(10))
    dx_dzeta = math.fsum(dzeta[k] * xs[k] for k in range(10))
    dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(10))
    dy_deta = math.fsum(deta[k] * ys[k] for k in range(10))
    dy_dzeta = math.fsum(dzeta[k] * ys[k] for k in range(10))
    dz_dxi = math.fsum(dxi[k] * zs[k] for k in range(10))
    dz_deta = math.fsum(deta[k] * zs[k] for k in range(10))
    dz_dzeta = math.fsum(dzeta[k] * zs[k] for k in range(10))
    return math.fsum((
        dx_dxi * (dy_deta * dz_dzeta - dy_dzeta * dz_deta),
        -dx_deta * (dy_dxi * dz_dzeta - dy_dzeta * dz_dxi),
        dx_dzeta * (dy_dxi * dz_deta - dy_deta * dz_dxi),
    ))


# ---------------------------------------------------------------------------
# Bernstein-Bezier certification and box bounds
# ---------------------------------------------------------------------------

def _split_bernstein_1d(coeffs):
    """Split a 1D Bernstein control polygon at t = 1/2."""
    levels = [list(coeffs)]
    while len(levels[-1]) > 1:
        last = levels[-1]
        levels.append([
            0.5 * (left + right)
            for left, right in zip(last, last[1:])
        ])
    left = tuple(level[0] for level in levels)
    right = tuple(level[-1] for level in reversed(levels))
    return left, right


def _quadratic_patch_bounds(patch):
    values = [
        value
        for plane in patch
        for row in plane
        for value in row
    ]
    return min(values), max(values)


def _quadratic_patch_corners(patch):
    return (
        patch[0][0][0], patch[0][0][2],
        patch[0][2][0], patch[0][2][2],
        patch[2][0][0], patch[2][0][2],
        patch[2][2][0], patch[2][2][2],
    )


def _split_h8_axis(patch, axis):
    if axis == 0:
        left = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        right = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        for j in range(3):
            for k in range(3):
                lft, rgt = _split_bernstein_1d(
                    (patch[0][j][k], patch[1][j][k], patch[2][j][k]))
                for i in range(3):
                    left[i][j][k] = lft[i]
                    right[i][j][k] = rgt[i]
    elif axis == 1:
        left = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        right = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for k in range(3):
                lft, rgt = _split_bernstein_1d(
                    (patch[i][0][k], patch[i][1][k], patch[i][2][k]))
                for j in range(3):
                    left[i][j][k] = lft[j]
                    right[i][j][k] = rgt[j]
    else:
        left = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        right = [[[None] * 3 for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                lft, rgt = _split_bernstein_1d(
                    (patch[i][j][0], patch[i][j][1], patch[i][j][2]))
                for k in range(3):
                    left[i][j][k] = lft[k]
                    right[i][j][k] = rgt[k]
    return (
        tuple(tuple(tuple(row) for row in plane) for plane in left),
        tuple(tuple(tuple(row) for row in plane) for plane in right),
    )


def _subdivide_h8_patch(patch):
    children = []
    for first in _split_h8_axis(patch, 0):
        for second in _split_h8_axis(first, 1):
            for third in _split_h8_axis(second, 2):
                children.append(third)
    return children


def _h8_patch_axis_variation(patch, axis):
    """Largest coefficient range along one axis of a 3x3x3 patch."""
    variation = 0.0
    if axis == 0:
        for j in range(3):
            for k in range(3):
                values = (patch[0][j][k], patch[1][j][k], patch[2][j][k])
                span = max(values) - min(values)
                if span > variation:
                    variation = span
    elif axis == 1:
        for i in range(3):
            for k in range(3):
                values = (patch[i][0][k], patch[i][1][k], patch[i][2][k])
                span = max(values) - min(values)
                if span > variation:
                    variation = span
    else:
        for i in range(3):
            for j in range(3):
                values = (patch[i][j][0], patch[i][j][1], patch[i][j][2])
                span = max(values) - min(values)
                if span > variation:
                    variation = span
    return variation


def _most_varying_h8_axis(patch):
    variations = tuple(
        _h8_patch_axis_variation(patch, axis) for axis in range(3))
    best_axis = 0
    best_variation = variations[0]
    for axis in (1, 2):
        if variations[axis] > best_variation:
            best_axis = axis
            best_variation = variations[axis]
    return best_axis


_H8_BOUND_MAX_DEPTH = 24
_H8_BOUND_MAX_BOXES = 4096


def _h8_best_first_extremum(root, *, maximize, stop_threshold=None):
    """Certified extremum of a quadratic Bernstein patch, best-first."""
    root_min, root_max = _quadratic_patch_bounds(root)
    corners = _quadratic_patch_corners(root)
    if maximize:
        sample = max(corners)
        bound = root_max
        key = -bound
    else:
        sample = min(corners)
        bound = root_min
        key = bound
    heap = [(key, 0, 0, root)]
    counter = 1
    while heap:
        if not maximize and stop_threshold is not None:
            if sample <= stop_threshold:
                break
        global_bound = -heap[0][0] if maximize else heap[0][0]
        scale = max(
            abs(global_bound), abs(sample),
            abs(stop_threshold or 0.0), 1e-300)
        gap = (global_bound - sample) if maximize else (sample - global_bound)
        if gap <= 1e-12 * scale:
            break
        if (heap[0][2] >= _H8_BOUND_MAX_DEPTH
                or len(heap) >= _H8_BOUND_MAX_BOXES):
            break
        _priority, _seq, depth, patch = heapq.heappop(heap)
        axis = _most_varying_h8_axis(patch)
        left, right = _split_h8_axis(patch, axis)
        for child in (left, right):
            child_min, child_max = _quadratic_patch_bounds(child)
            child_corners = _quadratic_patch_corners(child)
            if maximize:
                sample = max(sample, max(child_corners))
                child_bound = child_max
                child_key = -child_bound
            else:
                sample = min(sample, min(child_corners))
                child_bound = child_min
                child_key = child_bound
            heapq.heappush(
                heap, (child_key, counter, depth + 1, child))
            counter += 1
    if maximize:
        final_bound = -heap[0][0] if heap else root_max
    else:
        final_bound = heap[0][0] if heap else root_min
    return final_bound, sample


def _de_casteljau_subdivide_q8(patch):
    left_rows = []
    right_rows = []
    for row in patch:
        left, right = _split_bernstein_1d(row)
        left_rows.append(left)
        right_rows.append(right)
    out = []
    for half in (left_rows, right_rows):
        bot_cols = []
        top_cols = []
        for j in range(4):
            bot, top = _split_bernstein_1d(
                (half[0][j], half[1][j], half[2][j], half[3][j]))
            bot_cols.append(bot)
            top_cols.append(top)
        for cols in (bot_cols, top_cols):
            out.append(tuple(
                tuple(cols[j][i] for j in range(4)) for i in range(4)))
    return out


def _q8_patch_bounds(patch):
    values = [value for row in patch for value in row]
    return min(values), max(values)


def _q8_patch_corners(patch):
    return (
        patch[0][0], patch[0][3], patch[3][0], patch[3][3],
    )


def _t10_patch_bounds(bernstein):
    return min(bernstein), max(bernstein)


def _t10_patch_corners(bernstein):
    return tuple(bernstein[index] for index in _T10_CORNER_INDICES)


def _subdivide_t10_vertices(v0, v1, v2, v3):
    def midpoint(first, second):
        return tuple(
            0.5 * (a + b) for a, b in zip(first, second))

    m01 = midpoint(v0, v1)
    m02 = midpoint(v0, v2)
    m03 = midpoint(v0, v3)
    m12 = midpoint(v1, v2)
    m13 = midpoint(v1, v3)
    m23 = midpoint(v2, v3)
    return (
        (v0, m01, m02, m03),
        (m01, v1, m12, m13),
        (m02, m12, v2, m23),
        (m03, m13, m23, v3),
        (m01, m23, m02, m03),
        (m01, m23, m03, m13),
        (m01, m23, m13, m12),
        (m01, m23, m12, m02),
    )


def _branch_bound_extremum(root, bounds, corners, subdivide, *,
                           maximize, max_depth, max_patches, tolerance):
    """Return (sample_extreme, bound_extreme) for a Bernstein patch."""
    if maximize:
        sample = max(corners(root))
        root_bound = bounds(root)[1]

        def key(value):
            return -value

        heap = [(key(root_bound), 0, 0, root)]
    else:
        sample = min(corners(root))
        root_bound = bounds(root)[0]

        def key(value):
            return value

        heap = [(key(root_bound), 0, 0, root)]
    counter = 1
    while heap:
        bound = -heap[0][0] if maximize else heap[0][0]
        gap = (bound - sample) if maximize else (sample - bound)
        if gap <= tolerance * (1.0 + abs(sample)):
            break
        if heap[0][2] >= max_depth or len(heap) >= max_patches:
            break
        _priority, _seq, depth, patch = heapq.heappop(heap)
        for child in subdivide(patch):
            child_min, child_max = bounds(child)
            child_corners = corners(child)
            if maximize:
                sample = max(sample, max(child_corners))
                child_bound = child_max
            else:
                sample = min(sample, min(child_corners))
                child_bound = child_min
            heapq.heappush(
                heap, (key(child_bound), counter, depth + 1, child))
            counter += 1
    if maximize:
        final_bound = -heap[0][0] if heap else root_bound
    else:
        final_bound = heap[0][0] if heap else root_bound
    return sample, final_bound


def _q4_jacobian_bounds(xs, ys):
    values = _q4_exact_corner_determinants(xs, ys)
    low = min(values)
    high = max(values)
    return low, high, low, high


def _h8_jacobian_bounds(xs, ys, zs):
    samples = [[[0.0] * 3 for _ in range(3)] for _ in range(3)]
    for i, xi in enumerate(_QUAD_SAMPLE_COORDS):
        for j, eta in enumerate(_QUAD_SAMPLE_COORDS):
            for k, zeta in enumerate(_QUAD_SAMPLE_COORDS):
                samples[i][j][k] = _h8_det(xs, ys, zs, xi, eta, zeta)
    # Convert to the 3x3x3 quadratic Bernstein basis along each axis.
    step_x = [[[0.0] * 3 for _ in range(3)] for _ in range(3)]
    for j in range(3):
        for k in range(3):
            line = [samples[i][j][k] for i in range(3)]
            for i in range(3):
                step_x[i][j][k] = math.fsum(
                    _QUAD_BERNSTEIN_INV[i][r] * line[r]
                    for r in range(3))
    step_y = [[[0.0] * 3 for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for k in range(3):
            line = [step_x[i][j][k] for j in range(3)]
            for j in range(3):
                step_y[i][j][k] = math.fsum(
                    _QUAD_BERNSTEIN_INV[j][r] * line[r]
                    for r in range(3))
    patch = [[[0.0] * 3 for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            line = [step_y[i][j][k] for k in range(3)]
            for k in range(3):
                patch[i][j][k] = math.fsum(
                    _QUAD_BERNSTEIN_INV[k][r] * line[r]
                    for r in range(3))
    if not all(math.isfinite(value)
               for plane in patch for row in plane for value in row):
        raise ModelError("non-finite H8 Jacobian determinant")
    root = tuple(tuple(tuple(row) for row in plane) for plane in patch)
    max_ub, max_sample = _h8_best_first_extremum(root, maximize=True)
    max_reference = max_ub if max_ub > 0.0 else max_sample
    stop_threshold = 1e-12 * max_reference if max_reference > 0.0 else None
    min_lb, min_sample = _h8_best_first_extremum(
        root, maximize=False, stop_threshold=stop_threshold)
    min_value = 0.5 * (min_lb + min_sample)
    max_value = 0.5 * (max_sample + max_ub)
    return min_lb, min_sample, max_sample, max_ub, min_value, max_value


def _t6_jacobian_bounds(xs, ys):
    q00 = _t6_det(xs, ys, 0.0, 0.0)
    q10 = _t6_det(xs, ys, 1.0, 0.0)
    q01 = _t6_det(xs, ys, 0.0, 1.0)
    qm1 = _t6_det(xs, ys, 0.5, 0.0)
    qm2 = _t6_det(xs, ys, 0.5, 0.5)
    qm3 = _t6_det(xs, ys, 0.0, 0.5)
    if not all(math.isfinite(value)
               for value in (q00, q10, q01, qm1, qm2, qm3)):
        raise ModelError("non-finite T6 Jacobian determinant")
    a = q00
    b = 4.0 * qm1 - 3.0 * q00 - q10
    c = 4.0 * qm3 - 3.0 * q00 - q01
    d = 2.0 * q10 + 2.0 * q00 - 4.0 * qm1
    f = 2.0 * q01 + 2.0 * q00 - 4.0 * qm3
    e = 4.0 * (qm2 - qm1 - qm3 + q00)
    candidates = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    if d != 0.0 and math.isfinite(d):
        xi_c = -b / (2.0 * d)
        if math.isfinite(xi_c) and 0.0 < xi_c < 1.0:
            candidates.append((xi_c, 0.0))
    if f != 0.0 and math.isfinite(f):
        eta_c = -c / (2.0 * f)
        if math.isfinite(eta_c) and 0.0 < eta_c < 1.0:
            candidates.append((0.0, eta_c))
    g2 = d - e + f
    g1 = b - c + e - 2.0 * f
    if g2 != 0.0 and math.isfinite(g2):
        xi_c = -g1 / (2.0 * g2)
        if math.isfinite(xi_c) and 0.0 < xi_c < 1.0:
            candidates.append((xi_c, 1.0 - xi_c))
    det_h = 4.0 * d * f - e * e
    if det_h != 0.0 and math.isfinite(det_h):
        xi_c = (-2.0 * f * b + e * c) / det_h
        eta_c = (e * b - 2.0 * d * c) / det_h
        if (math.isfinite(xi_c) and math.isfinite(eta_c)
                and xi_c > 0.0 and eta_c > 0.0
                and xi_c + eta_c < 1.0):
            candidates.append((xi_c, eta_c))

    def evaluate(xi, eta):
        return math.fsum((
            a, b * xi, c * eta, d * xi * xi,
            e * xi * eta, f * eta * eta,
        ))

    values = [evaluate(xi, eta) for xi, eta in candidates]
    if not all(math.isfinite(value) for value in values):
        raise ModelError("non-finite T6 Jacobian extremum")
    return min(values), max(values), min(values), max(values)


def _q8_jacobian_bounds(xs, ys):
    values = [[0.0] * 4 for _ in range(4)]
    for r, xi in enumerate(_CUBIC_SAMPLE_COORDS):
        for s, eta in enumerate(_CUBIC_SAMPLE_COORDS):
            values[r][s] = _q8_det(xs, ys, xi, eta)
    temp = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        inv_i = _CUBIC_BERNSTEIN_INV[i]
        for s in range(4):
            temp[i][s] = math.fsum(
                inv_i[r] * values[r][s] for r in range(4))
    bernstein = tuple(
        tuple(
            math.fsum(
                temp[i][s] * _CUBIC_BERNSTEIN_INV[j][s]
                for s in range(4))
            for j in range(4))
        for i in range(4))
    if not all(math.isfinite(value)
               for row in bernstein for value in row):
        raise ModelError("non-finite Q8 Jacobian determinant")
    min_sample, min_lb = _branch_bound_extremum(
        bernstein, _q8_patch_bounds, _q8_patch_corners,
        _de_casteljau_subdivide_q8, maximize=False, max_depth=20,
        max_patches=4096, tolerance=1e-11)
    max_sample, max_ub = _branch_bound_extremum(
        bernstein, _q8_patch_bounds, _q8_patch_corners,
        _de_casteljau_subdivide_q8, maximize=True, max_depth=20,
        max_patches=4096, tolerance=1e-11)
    min_value = 0.5 * (min_lb + min_sample)
    max_value = 0.5 * (max_sample + max_ub)
    return min_lb, min_sample, max_sample, max_ub, min_value, max_value


def _t10_jacobian_bounds(xs, ys, zs):
    def evaluate_patch(vertices):
        values = []
        for i, j, k, l in _T10_BERNSTEIN_LATTICE:
            w0 = i / 3.0
            w1 = j / 3.0
            w2 = k / 3.0
            w3 = l / 3.0
            bary = (
                w0 * vertices[0][0] + w1 * vertices[1][0]
                + w2 * vertices[2][0] + w3 * vertices[3][0],
                w0 * vertices[0][1] + w1 * vertices[1][1]
                + w2 * vertices[2][1] + w3 * vertices[3][1],
                w0 * vertices[0][2] + w1 * vertices[1][2]
                + w2 * vertices[2][2] + w3 * vertices[3][2],
                w0 * vertices[0][3] + w1 * vertices[1][3]
                + w2 * vertices[2][3] + w3 * vertices[3][3],
            )
            values.append(_t10_det(xs, ys, zs, bary))
        bernstein = tuple(
            math.fsum(
                inv_row[c] * values[c] for c in range(20))
            for inv_row in _T10_BERNSTEIN_INV)
        if not all(math.isfinite(value) for value in bernstein):
            raise ModelError("non-finite T10 Jacobian determinant")
        return tuple(bernstein)

    root_bernstein = evaluate_patch(_T10_ROOT_VERTICES)

    def bounds_function(entry):
        vertices, bernstein = entry
        return _t10_patch_bounds(bernstein)

    def corners_function(entry):
        vertices, bernstein = entry
        return _t10_patch_corners(bernstein)

    def subdivide_function(entry):
        vertices, _bernstein = entry
        children = []
        for child_vertices in _subdivide_t10_vertices(*vertices):
            child_bernstein = evaluate_patch(child_vertices)
            children.append((child_vertices, child_bernstein))
        return children

    root_entry = (_T10_ROOT_VERTICES, root_bernstein)
    min_sample, min_lb = _branch_bound_extremum(
        root_entry, bounds_function, corners_function,
        subdivide_function, maximize=False, max_depth=18,
        max_patches=2048, tolerance=1e-10)
    max_sample, max_ub = _branch_bound_extremum(
        root_entry, bounds_function, corners_function,
        subdivide_function, maximize=True, max_depth=18,
        max_patches=2048, tolerance=1e-10)
    min_value = 0.5 * (min_lb + min_sample)
    max_value = 0.5 * (max_sample + max_ub)
    return min_lb, min_sample, max_sample, max_ub, min_value, max_value


# ---------------------------------------------------------------------------
# Element analysis
# ---------------------------------------------------------------------------

def _validate_mesh(mesh, expected_class, label, dimension, n_nodes):
    if not isinstance(mesh, expected_class):
        raise ModelError(f"mesh quality expects a catory.{label}")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError(f"invalid {label} storage, rebuild the mesh")
    if not raw_points:
        raise ModelError("mesh has no point")
    if not raw_cells:
        raise ModelError("mesh has no element")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != dimension:
            raise ModelError(f"{label} points must have {dimension} coordinates")
        points.append(tuple(
            _check.number(value, "coordinate") for value in point))
    count = len(points)
    cells = []
    for index, cell in enumerate(raw_cells):
        if (isinstance(cell, (str, bytes, bytearray))
                or not isinstance(cell, (tuple, list))
                or len(cell) != n_nodes):
            raise ModelError(
                f"element {index} must have {n_nodes} nodes")
        nodes = tuple(
            _check.index(node, count, "node") for node in cell)
        if len(set(nodes)) != n_nodes:
            raise ModelError(f"duplicate node in element {index}")
        cells.append(nodes)
    return points, cells


def _edge_metrics(centered, element_type):
    edges = _CORNER_EDGES[element_type]
    squared = []
    edge_vectors = []
    for first, second in edges:
        vector = _sub_frac(centered[second], centered[first])
        edge_vectors.append(vector)
        squared.append(_vector_norm_sq_frac(vector))
    q_max = max(squared)
    q_min = min(squared)
    if q_max > 0:
        max_edge = _sqrt_fraction(q_max)
    else:
        max_edge = 0.0
    if q_min > 0:
        min_edge = _sqrt_fraction(q_min)
    else:
        min_edge = 0.0
    if not (math.isfinite(max_edge) and math.isfinite(min_edge)):
        raise ModelError("element edge length is outside floating-point range")
    if min_edge > 0.0 and q_max > 0:
        aspect = _sqrt_fraction(q_max / q_min)
        if not math.isfinite(aspect):
            raise ModelError("element aspect ratio is not finite")
        if abs(aspect - 1.0) <= 1e-12:
            aspect = 1.0
    else:
        aspect = 0.0
    return min_edge, max_edge, aspect, squared


def _midnode_offset_ratio(centered, element_type):
    if element_type in ("Q4", "H8"):
        return 0.0
    mids = _EDGE_MIDNODES[element_type]
    best = 0.0
    for first, second in _CORNER_EDGES[element_type]:
        mid_index = mids[tuple(sorted((first, second)))]
        midpoint = tuple(
            (a + b) / 2
            for a, b in zip(centered[first], centered[second]))
        diff = _sub_frac(centered[mid_index], midpoint)
        q_diff = _vector_norm_sq_frac(diff)
        edge = _sub_frac(centered[second], centered[first])
        q_edge = _vector_norm_sq_frac(edge)
        if q_diff > 0 and q_edge > 0:
            ratio = _sqrt_fraction(q_diff / q_edge)
            if not math.isfinite(ratio):
                raise ModelError("midnode offset ratio is not finite")
            if ratio <= 1e-15:
                ratio = 0.0
            if ratio > best:
                best = ratio
    return best


def _corner_angles(centered, element_type):
    dimension = _ELEMENT_DIMENSIONS[element_type]
    mids = _EDGE_MIDNODES[element_type]

    def edge_direction(vertex, neighbor):
        if element_type in ("T6", "Q8", "T10"):
            mid_index = mids[tuple(sorted((vertex, neighbor)))]
            return tuple(
                4 * centered[mid_index][component]
                - 3 * centered[vertex][component]
                - centered[neighbor][component]
                for component in range(dimension)
            )
        return _sub_frac(centered[neighbor], centered[vertex])

    angles = []
    if dimension == 2:
        n_corners = _CORNER_COUNTS[element_type]
        for vertex in range(n_corners):
            previous = (vertex - 1) % n_corners
            following = (vertex + 1) % n_corners
            first = edge_direction(vertex, previous)
            second = edge_direction(vertex, following)
            angle = _angle_vectors_deg(first, second)
            angles.append(0.0 if angle is None else angle)
    else:
        faces = _H8_FACES if element_type == "H8" else _T10_FACES
        for face in faces:
            count = len(face)
            for position, vertex in enumerate(face):
                previous = face[(position - 1) % count]
                following = face[(position + 1) % count]
                first = edge_direction(vertex, previous)
                second = edge_direction(vertex, following)
                angle = _angle_vectors_deg(first, second)
                angles.append(0.0 if angle is None else angle)
    if not angles:
        return 0.0, 0.0
    return min(angles), max(angles)


def _quadrature_measure(element_type, scaled, scale_exps):
    if element_type == "Q4":
        xs = [point[0] for point in scaled]
        ys = [point[1] for point in scaled]
        integral = math.fsum(
            weight * _q4_det(xs, ys, xi, eta)
            for xi, eta, weight in _Q4_GAUSS)
    elif element_type == "H8":
        xs = [point[0] for point in scaled]
        ys = [point[1] for point in scaled]
        zs = [point[2] for point in scaled]
        integral = math.fsum(
            weight * _h8_det(xs, ys, zs, xi, eta, zeta)
            for xi, eta, zeta, weight in _H8_GAUSS)
    elif element_type == "T6":
        xs = [point[0] for point in scaled]
        ys = [point[1] for point in scaled]
        integral = math.fsum(
            weight * _t6_det(xs, ys, xi, eta)
            for xi, eta, weight in _T6_HAMMER)
    elif element_type == "Q8":
        xs = [point[0] for point in scaled]
        ys = [point[1] for point in scaled]
        integral = math.fsum(
            weight * _q8_det(xs, ys, xi, eta)
            for xi, eta, weight in _Q8_GAUSS)
    else:
        xs = [point[0] for point in scaled]
        ys = [point[1] for point in scaled]
        zs = [point[2] for point in scaled]
        integral = math.fsum(
            weight * _t10_det(xs, ys, zs, bary)
            for bary, weight in _T10_KEAST)
    if not math.isfinite(integral):
        raise ModelError("element measure is not representable in binary64")
    if integral == 0.0:
        return 0.0
    try:
        measure = math.ldexp(abs(integral), sum(scale_exps))
    except (OverflowError, ValueError):
        raise ModelError(
            "element measure is not representable in binary64") from None
    if (not math.isfinite(measure)
            or measure < sys.float_info.min):
        raise ModelError("element measure is not representable in binary64")
    try:
        simple = float(Fraction(measure).limit_denominator(24))
    except (OverflowError, ValueError):
        simple = measure
    if (math.isfinite(simple)
            and (simple != 0.0 or measure == 0.0)
            and abs(measure - simple)
            <= 1e-12 * max(abs(measure), abs(simple))):
        measure = simple
    return measure


def _analyze_element(index, element_type, points, cell):
    dimension = _ELEMENT_DIMENSIONS[element_type]
    raw = [
        tuple(Fraction(value) for value in points[node])
        for node in cell
    ]
    count = len(raw)
    centroid = tuple(
        sum((point[component] for point in raw), Fraction(0)) / count
        for component in range(dimension))
    centered = [
        tuple(point[component] - centroid[component]
              for component in range(dimension))
        for point in raw
    ]
    min_edge, max_edge, aspect, _squared = _edge_metrics(
        centered, element_type)
    offset = _midnode_offset_ratio(centered, element_type)
    min_angle, max_angle = _corner_angles(centered, element_type)

    # Choose a power-of-two scale per coordinate axis from its bounding
    # extent, so extreme axis ratios cannot underflow the Jacobian ratio.
    extents = []
    for component in range(dimension):
        values = [point[component] for point in centered]
        extents.append(max(values) - min(values))
    if all(extent == 0 for extent in extents):
        return HigherOrderElementQuality(
            element_index=index,
            element_type=element_type,
            measure=0.0,
            min_edge_m=min_edge,
            max_edge_m=max_edge,
            aspect_ratio=aspect,
            min_corner_angle_deg=min_angle,
            max_corner_angle_deg=max_angle,
            jacobian_ratio=0.0,
            max_midnode_offset_ratio=offset,
            is_valid=False,
        )
    scale_exps = []
    factors = []
    for extent in extents:
        if extent > 0:
            exponent = _fraction_binary_exponent(extent)
            scale_exps.append(exponent)
            factors.append(Fraction(2) ** (-exponent))
        else:
            scale_exps.append(0)
            factors.append(Fraction(1))
    scaled = []
    for point in centered:
        row = []
        for component in range(dimension):
            try:
                value = float(point[component] * factors[component])
            except OverflowError:
                raise ModelError(
                    "element coordinate overflow after normalization") from None
            if not math.isfinite(value):
                raise ModelError(
                    "element coordinate is not finite after normalization")
            row.append(value)
        scaled.append(tuple(row))

    if element_type == "Q4":
        cx = [point[0] for point in centered]
        cy = [point[1] for point in centered]
        min_exact, max_exact, _, _ = _q4_jacobian_bounds(cx, cy)
        valid = max_exact > 0 and min_exact > max_exact / 10**12
        if valid:
            ratio = _fraction_to_float(min_exact / max_exact)
            if not math.isfinite(ratio) or ratio <= 0.0:
                valid = False
                ratio = 0.0
            else:
                if ratio > 1.0:
                    ratio = 1.0
                if abs(ratio - 1.0) <= 1e-12:
                    ratio = 1.0
        else:
            if max_exact != 0:
                value = _fraction_to_float(min_exact / max_exact)
                ratio = min(0.0, value) if math.isfinite(value) else 0.0
            else:
                ratio = 0.0
            if ratio == 0.0:
                ratio = 0.0
    else:
        if element_type == "H8":
            xs = [point[0] for point in scaled]
            ys = [point[1] for point in scaled]
            zs = [point[2] for point in scaled]
            (min_j, min_sample, max_sample, max_ub,
             min_est, max_est) = _h8_jacobian_bounds(xs, ys, zs)
        elif element_type == "T6":
            xs = [point[0] for point in scaled]
            ys = [point[1] for point in scaled]
            min_j, max_j, min_est, max_est = _t6_jacobian_bounds(xs, ys)
        elif element_type == "Q8":
            xs = [point[0] for point in scaled]
            ys = [point[1] for point in scaled]
            (min_j, min_sample, max_sample, max_ub,
             min_est, max_est) = _q8_jacobian_bounds(xs, ys)
        else:
            xs = [point[0] for point in scaled]
            ys = [point[1] for point in scaled]
            zs = [point[2] for point in scaled]
            (min_j, min_sample, max_sample, max_ub,
             min_est, max_est) = _t10_jacobian_bounds(xs, ys, zs)

        if element_type == "T6":
            valid = max_j > 0.0 and min_j > 1e-12 * max_j
        else:
            valid = (max_sample > 0.0
                     and min_j > 1e-12 * max_ub)
        if valid:
            if not (math.isfinite(min_est) and math.isfinite(max_est)
                    and max_est > 0.0):
                valid = False
            else:
                ratio = min_est / max_est
                if not math.isfinite(ratio):
                    ratio = 0.0
                if ratio > 1.0:
                    ratio = 1.0
                if abs(ratio - 1.0) <= 1e-12:
                    ratio = 1.0
                if ratio <= 0.0:
                    valid = False
        if not valid:
            denominator = max_est if math.isfinite(max_est) else 0.0
            if denominator != 0.0 and math.isfinite(min_est):
                raw_ratio = min_est / denominator
                ratio = (raw_ratio if math.isfinite(raw_ratio) else 0.0)
                ratio = min(0.0, ratio)
            else:
                ratio = 0.0
            if ratio == 0.0:
                ratio = 0.0

    measure = _quadrature_measure(element_type, scaled, scale_exps)
    return HigherOrderElementQuality(
        element_index=index,
        element_type=element_type,
        measure=measure,
        min_edge_m=min_edge,
        max_edge_m=max_edge,
        aspect_ratio=aspect,
        min_corner_angle_deg=min_angle,
        max_corner_angle_deg=max_angle,
        jacobian_ratio=ratio,
        max_midnode_offset_ratio=offset,
        is_valid=bool(valid),
    )


def _mesh_quality(mesh, expected_class, label, element_type):
    dimension = _ELEMENT_DIMENSIONS[element_type]
    n_nodes_per_cell = {
        "Q4": 4, "H8": 8, "T6": 6, "Q8": 8, "T10": 10,
    }[element_type]
    points, cells = _validate_mesh(
        mesh, expected_class, label, dimension, n_nodes_per_cell)
    elements = tuple(
        _analyze_element(index, element_type, points, cell)
        for index, cell in enumerate(cells))
    measures = [element.measure for element in elements]
    aspects = [element.aspect_ratio for element in elements]
    jacobians = [element.jacobian_ratio for element in elements]
    worst = min(
        elements,
        key=lambda element: (
            element.jacobian_ratio,
            -element.aspect_ratio,
            element.element_index))
    try:
        total_measure = math.fsum(measures)
    except OverflowError:
        raise ModelError(
            "total mesh measure overflows binary64") from None
    if not math.isfinite(total_measure):
        raise ModelError("total mesh measure overflows binary64")
    return HigherOrderMeshQuality(
        element_type=element_type,
        dimension=dimension,
        n_nodes=len(points),
        n_elements=len(elements),
        n_invalid_elements=sum(
            1 for element in elements if not element.is_valid),
        total_measure=total_measure,
        min_aspect_ratio=min(aspects),
        max_aspect_ratio=max(aspects),
        median_aspect_ratio=float(median(aspects)),
        min_jacobian_ratio=min(jacobians),
        max_midnode_offset_ratio=max(
            element.max_midnode_offset_ratio for element in elements),
        worst_element_index=worst.element_index,
        elements=elements,
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def mesh_quality_q4(mesh: MeshQ4) -> HigherOrderMeshQuality:
    """Return the geometric quality report for a Q4 mesh."""
    return _mesh_quality(mesh, MeshQ4, "MeshQ4", "Q4")


def mesh_quality_h8(mesh: MeshH8) -> HigherOrderMeshQuality:
    """Return the geometric quality report for an H8 mesh."""
    return _mesh_quality(mesh, MeshH8, "MeshH8", "H8")


def mesh_quality_t6(mesh: MeshT6) -> HigherOrderMeshQuality:
    """Return the geometric quality report for a T6 mesh."""
    return _mesh_quality(mesh, MeshT6, "MeshT6", "T6")


def mesh_quality_q8(mesh: MeshQ8) -> HigherOrderMeshQuality:
    """Return the geometric quality report for a Q8 mesh."""
    return _mesh_quality(mesh, MeshQ8, "MeshQ8", "Q8")


def mesh_quality_t10(mesh: MeshT10) -> HigherOrderMeshQuality:
    """Return the geometric quality report for a T10 mesh."""
    return _mesh_quality(mesh, MeshT10, "MeshT10", "T10")


def mesh_quality_element(mesh) -> HigherOrderMeshQuality:
    """Dispatch to the quality report matching the mesh type."""
    if isinstance(mesh, MeshQ4):
        return mesh_quality_q4(mesh)
    if isinstance(mesh, MeshH8):
        return mesh_quality_h8(mesh)
    if isinstance(mesh, MeshT6):
        return mesh_quality_t6(mesh)
    if isinstance(mesh, MeshQ8):
        return mesh_quality_q8(mesh)
    if isinstance(mesh, MeshT10):
        return mesh_quality_t10(mesh)
    raise ModelError(
        "mesh_quality_element expects MeshQ4, MeshH8, MeshT6, MeshQ8 or MeshT10")
