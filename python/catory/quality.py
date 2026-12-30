"""Opt-in geometric quality diagnostics for T3 and T4 simplex meshes.

The diagnostic is strictly read-only: it never modifies a ``Mesh`` and never
touches the Blood solvers.  Coordinates are converted to exact rationals for
the geometric construction, then dimensionless quantities are normalized by
the largest edge before conversion to floats.  Normalized edge lengths (and
3D face areas) are sorted, so geometric quality is invariant under any
permutation of a cell's vertices.  Only the Python standard library is used.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import acos, atan2, degrees, frexp, isfinite, ldexp, sqrt
from statistics import median

from .errors import ModelError
from .mesh import Mesh

_REGULAR_DIHEDRAL_DEG = degrees(acos(1.0 / 3.0))


@dataclass(frozen=True)
class ElementQuality:
    """Geometric metrics of one T3 (2D) or T4 (3D) element in SI units."""

    element_index: int
    measure: float
    min_edge_m: float
    max_edge_m: float
    min_angle_deg: float
    max_angle_deg: float
    aspect_ratio: float
    mean_ratio: float

    def to_dict(self):
        return {
            "element_index": self.element_index,
            "measure": self.measure,
            "min_edge_m": self.min_edge_m,
            "max_edge_m": self.max_edge_m,
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "aspect_ratio": self.aspect_ratio,
            "mean_ratio": self.mean_ratio,
        }


@dataclass(frozen=True)
class MeshQualityReport:
    """Deterministic geometric quality report for a 2D or 3D simplex mesh."""

    dimension: int
    element_count: int
    min_measure: float
    max_measure: float
    measure_ratio: float
    min_angle_deg: float
    max_angle_deg: float
    max_aspect_ratio: float
    min_mean_ratio: float
    median_mean_ratio: float
    flagged_elements: tuple
    elements: tuple

    def to_dict(self):
        return {
            "dimension": self.dimension,
            "element_count": self.element_count,
            "min_measure": self.min_measure,
            "max_measure": self.max_measure,
            "measure_ratio": self.measure_ratio,
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "max_aspect_ratio": self.max_aspect_ratio,
            "min_mean_ratio": self.min_mean_ratio,
            "median_mean_ratio": self.median_mean_ratio,
            "flagged_elements": [
                element.to_dict() for element in self.flagged_elements
            ],
            "elements": [element.to_dict() for element in self.elements],
        }


def _threshold(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(
            f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        # Never format the offending value: repr(10**5000) is both huge and
        # rejected by Python's integer-string conversion limit.
        raise ModelError(
            f"{label} is outside floating-point range") from None
    if not isfinite(number):
        raise ModelError(f"{label} must be finite, got {value!r}")
    return number


def _validate_thresholds(dimension, min_angle_deg, max_angle_deg,
                         max_aspect_ratio, min_mean_ratio):
    min_angle = _threshold(min_angle_deg, "min_angle_deg")
    max_angle = _threshold(max_angle_deg, "max_angle_deg")
    aspect = _threshold(max_aspect_ratio, "max_aspect_ratio")
    mean_ratio = _threshold(min_mean_ratio, "min_mean_ratio")

    if dimension == 2:
        if not 0.0 < min_angle < 60.0:
            raise ModelError(
                "min_angle_deg must be strictly between 0 and 60 degrees")
        if not 60.0 < max_angle < 180.0:
            raise ModelError(
                "max_angle_deg must be strictly between 60 and 180 degrees")
    else:
        if not 0.0 < min_angle < _REGULAR_DIHEDRAL_DEG:
            raise ModelError(
                "min_angle_deg must be strictly between 0 and "
                "arccos(1/3) degrees in 3D")
        if not _REGULAR_DIHEDRAL_DEG < max_angle < 180.0:
            raise ModelError(
                "max_angle_deg must be strictly between arccos(1/3) and "
                "180 degrees in 3D")
    if not aspect >= 1.0:
        raise ModelError("max_aspect_ratio must be greater than or equal to 1")
    if not 0.0 < mean_ratio <= 1.0:
        raise ModelError(
            "min_mean_ratio must be strictly positive and at most 1")
    return min_angle, max_angle, aspect, mean_ratio


def _validated_mesh(mesh):
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh_quality expects a catory.Mesh")
    dimension = mesh.dim
    if type(dimension) is not int or dimension not in (2, 3):
        raise ModelError("mesh dimension must be 2 or 3")
    if type(mesh.points) not in (list, tuple) or type(mesh.cells) not in (list, tuple):
        raise ModelError("invalid mesh storage, rebuild the Mesh")
    if not mesh.points or not mesh.cells:
        raise ModelError("mesh must have points and cells")
    # Rebuild a private validated copy.  The original mesh is never modified.
    checked = Mesh(mesh.points, mesh.cells)
    if checked.dim != dimension:
        raise ModelError("mesh dimension does not match its points")
    return checked


def _snap_unit(value):
    if abs(value - 1.0) <= 1e-12:
        return 1.0
    return value


def _sqrt_fraction(value):
    """Floating square root of a positive rational, without squared underflow."""
    if value <= 0:
        return 0.0
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if exponent % 2:
        exponent -= 1
    scaled = value / (Fraction(2) ** exponent)
    try:
        factor = ldexp(1.0, exponent // 2)
    except OverflowError:
        return float("inf")
    return sqrt(float(scaled)) * factor


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sqdist(a, b):
    return _dot(_sub(a, b), _sub(a, b))


def _edge_lengths(points):
    """Exact squared edge lengths and sorted normalized edge lengths."""
    vertices = [points[n] for n in range(len(points))]
    dimension = len(vertices[0])
    pairs = []
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            pairs.append((i, j))
    qs = [_sqdist(vertices[i], vertices[j]) for i, j in pairs]
    for q in qs:
        if q <= 0:
            raise ModelError("degenerate element: zero-length edge")
    q_max = max(qs)
    if not q_max > 0:
        raise ModelError("degenerate element: no edge")
    normalized = sorted(_sqrt_fraction(q / q_max) for q in qs)
    if not all(isfinite(s) and s > 0.0 for s in normalized):
        raise ModelError("element edge length is zero or non-finite")
    min_edge = _sqrt_fraction(min(qs))
    max_edge = _sqrt_fraction(q_max)
    if not (isfinite(min_edge) and min_edge > 0.0
            and isfinite(max_edge) and max_edge > 0.0):
        raise ModelError("element edge length is zero or non-finite")
    return qs, q_max, min_edge, max_edge, normalized


def _angle2_deg(first, second):
    dot = first[0] * second[0] + first[1] * second[1]
    cross = abs(first[0] * second[1] - first[1] * second[0])
    scale = max(abs(dot), cross)
    if scale == 0:
        raise ModelError("degenerate element: undetermined angle")
    return degrees(atan2(float(cross / scale), float(dot / scale)))


def _snap_angle_2d(angle):
    if abs(angle - 60.0) <= 1e-12:
        return 60.0
    return angle


def _triangle_quality(index, vertices):
    # Exact rational translation to local vertex 0 and exact edge vectors.
    a, b, c = vertices
    ab = _sub(b, a)
    ac = _sub(c, a)
    bc = _sub(c, b)
    twice_area = abs(ab[0] * ac[1] - ab[1] * ac[0])
    if twice_area == 0:
        raise ModelError("degenerate triangle: zero area")
    area_frac = twice_area / 2
    try:
        measure = float(area_frac)
    except OverflowError:
        raise ModelError("triangle area is outside floating-point range") from None
    if not (isfinite(measure) and measure > 0.0):
        raise ModelError("triangle area is zero or non-finite")

    qs, q_max, min_edge, max_edge, normalized = _edge_lengths(vertices)
    area_norm = float(area_frac / q_max)
    if not (isfinite(area_norm) and area_norm > 0.0):
        raise ModelError("normalized triangle area is zero or non-finite")

    angles = [
        _snap_angle_2d(_angle2_deg(ab, ac)),
        _snap_angle_2d(_angle2_deg(_sub(a, b), bc)),
        _snap_angle_2d(_angle2_deg(_sub(a, c), _sub(b, c))),
    ]
    if not all(isfinite(angle) and 0.0 < angle < 180.0 for angle in angles):
        raise ModelError("triangle angle is invalid")

    s0, s1, s2 = normalized
    # Compute R / (2r) = s0*s1*s2*(s0+s1+s2) / (16 * area_norm^2) via frexp/ldexp
    # so neither intermediate products nor area_norm^2 can overflow/underflow
    # when the exact ratio itself is representable in binary64.
    m0, e0 = frexp(s0)
    m1, e1 = frexp(s1)
    m2, e2 = frexp(s2)
    mp, ep = frexp(s0 + s1 + s2)
    ma, ea = frexp(area_norm)
    try:
        aspect = ldexp((m0 * m1 * m2 * mp) / (ma * ma), e0 + e1 + e2 + ep - 2 * ea - 4)
    except OverflowError:
        raise ModelError("triangle aspect ratio is not finite") from None
    if not isfinite(aspect):
        raise ModelError("triangle aspect ratio is not finite")
    aspect = _snap_unit(max(1.0, aspect))

    sum_sq_norm = float(sum(qs) / q_max)
    mean_ratio = 4.0 * sqrt(3.0) * area_norm / sum_sq_norm
    if not isfinite(mean_ratio):
        raise ModelError("triangle mean ratio is not finite")
    mean_ratio = _snap_unit(min(1.0, max(0.0, mean_ratio)))
    if not mean_ratio > 0.0:
        raise ModelError("triangle mean ratio underflowed to zero")

    return ElementQuality(
        element_index=index,
        measure=measure,
        min_edge_m=min_edge,
        max_edge_m=max_edge,
        min_angle_deg=min(angles),
        max_angle_deg=max(angles),
        aspect_ratio=aspect,
        mean_ratio=mean_ratio,
    )


def _dihedral_deg(first, second):
    # Exact rational outward normals; atan2 keeps small angles accurate where
    # acos would round the cosine to 1.0 and report a zero angle.
    if _dot(first, first) == 0 or _dot(second, second) == 0:
        raise ModelError("degenerate tetrahedron: zero face normal")
    cross = _cross(first, second)
    c_sq = _dot(cross, cross)
    d = -_dot(first, second)
    d_sq = d * d
    if d_sq == 0 and c_sq == 0:
        raise ModelError("degenerate tetrahedron: undetermined dihedral angle")
    if d_sq >= c_sq:
        cos_scaled = 1.0 if d > 0 else -1.0
        sin_scaled = _sqrt_fraction(c_sq / d_sq)
    else:
        sin_scaled = 1.0
        if d == 0:
            cos_scaled = 0.0
        else:
            cos_scaled = (1.0 if d > 0 else -1.0) * _sqrt_fraction(d_sq / c_sq)
    angle = degrees(atan2(sin_scaled, cos_scaled))
    if not isfinite(angle):
        raise ModelError("tetrahedron dihedral angle is not finite")
    if abs(angle - _REGULAR_DIHEDRAL_DEG) <= 1e-12:
        return _REGULAR_DIHEDRAL_DEG
    return angle


def _tetrahedron_quality(index, vertices):
    a, b, c, d = vertices
    u = _sub(b, a)
    v = _sub(c, a)
    w = _sub(d, a)
    det = _dot(u, _cross(v, w))
    if det == 0:
        raise ModelError("degenerate tetrahedron: zero volume")
    volume_frac = abs(det) / 6
    try:
        measure = float(volume_frac)
    except OverflowError:
        raise ModelError("tetrahedron volume is outside floating-point range") from None
    if not (isfinite(measure) and measure > 0.0):
        raise ModelError("tetrahedron volume is zero or non-finite")

    qs, q_max, min_edge, max_edge, normalized = _edge_lengths(vertices)

    # Four outward face normals, each oriented away from its opposite vertex.
    vertices_list = [a, b, c, d]
    normals = []
    area_norm_sq = []
    for omitted in range(4):
        face = [vertices_list[j] for j in range(4) if j != omitted]
        e1 = _sub(face[1], face[0])
        e2 = _sub(face[2], face[0])
        normal = _cross(e1, e2)
        opposite_dir = _sub(vertices_list[omitted], face[0])
        if _dot(normal, opposite_dir) > 0:
            normal = tuple(-component for component in normal)
        if _dot(normal, normal) == 0:
            raise ModelError("degenerate tetrahedron: zero face area")
        normals.append(normal)
        area_norm_sq.append(_dot(normal, normal) / (q_max * q_max))

    area_norms = sorted(0.5 * _sqrt_fraction(value) for value in area_norm_sq)
    if not all(isfinite(value) and value > 0.0 for value in area_norms):
        raise ModelError("tetrahedron face area is zero or non-finite")
    surface_norm = sum(area_norms)

    # Circumradius squared, computed exactly from the tetrahedron edges.
    vw = _cross(v, w)
    wu = _cross(w, u)
    uv = _cross(u, v)
    numerator = tuple(
        _dot(u, u) * vw[k] + _dot(v, v) * wu[k] + _dot(w, w) * uv[k]
        for k in range(3)
    )
    circumradius_sq = _dot(numerator, numerator) / (4 * det * det)
    r_norm_sq = circumradius_sq / q_max
    r_norm = _sqrt_fraction(r_norm_sq)
    if not (isfinite(r_norm) and r_norm > 0.0):
        raise ModelError("tetrahedron circumradius is invalid")

    volume_norm_sq = (volume_frac * volume_frac) / (q_max ** 3)
    volume_norm = _sqrt_fraction(volume_norm_sq)
    if not (isfinite(volume_norm) and volume_norm > 0.0):
        raise ModelError("tetrahedron normalized volume is invalid")

    aspect = r_norm * surface_norm / (9.0 * volume_norm)
    if not isfinite(aspect):
        raise ModelError("tetrahedron aspect ratio is not finite")
    aspect = _snap_unit(max(1.0, aspect))

    sum_sq_norm = float(sum(qs) / q_max)
    three_volume = 3.0 * volume_norm
    mean_ratio = 12.0 * (three_volume ** (2.0 / 3.0)) / sum_sq_norm
    if not isfinite(mean_ratio):
        raise ModelError("tetrahedron mean ratio is not finite")
    mean_ratio = _snap_unit(min(1.0, max(0.0, mean_ratio)))
    if not mean_ratio > 0.0:
        raise ModelError("tetrahedron mean ratio underflowed to zero")

    angles = []
    for i in range(4):
        for j in range(i + 1, 4):
            angles.append(_dihedral_deg(normals[i], normals[j]))
    angles.sort()
    if not all(isfinite(angle) and 0.0 < angle < 180.0 for angle in angles):
        raise ModelError("tetrahedron dihedral angle is invalid")

    return ElementQuality(
        element_index=index,
        measure=measure,
        min_edge_m=min_edge,
        max_edge_m=max_edge,
        min_angle_deg=angles[0],
        max_angle_deg=angles[-1],
        aspect_ratio=aspect,
        mean_ratio=mean_ratio,
    )


def mesh_quality(mesh, *, min_angle_deg=None, max_angle_deg=None,
                 max_aspect_ratio=5.0, min_mean_ratio=0.3):
    """Return a geometric quality report for a T3 (2D) or T4 (3D) mesh.

    Threshold defaults depend on the mesh dimension: 15/150 degrees in 2D and
    10/165 degrees of dihedral angle in 3D.  The mesh is never modified.
    """
    checked = _validated_mesh(mesh)
    dimension = checked.dim
    if min_angle_deg is None:
        min_angle_deg = 15.0 if dimension == 2 else 10.0
    if max_angle_deg is None:
        max_angle_deg = 150.0 if dimension == 2 else 165.0
    min_angle_limit, max_angle_limit, aspect_limit, mean_ratio_limit = (
        _validate_thresholds(
            dimension, min_angle_deg, max_angle_deg,
            max_aspect_ratio, min_mean_ratio))

    points = tuple(
        tuple(Fraction(value) for value in point)
        for point in checked.points
    )

    evaluate = _triangle_quality if dimension == 2 else _tetrahedron_quality
    elements = tuple(
        evaluate(index, [points[node] for node in cell])
        for index, cell in enumerate(checked.cells)
    )

    def flagged(element):
        return (
            element.min_angle_deg < min_angle_limit
            or element.max_angle_deg > max_angle_limit
            or element.aspect_ratio > aspect_limit
            or element.mean_ratio < mean_ratio_limit
        )

    bad = [element for element in elements if flagged(element)]
    bad.sort(key=lambda element: (
        element.mean_ratio, -element.aspect_ratio,
        element.min_angle_deg, element.element_index))

    measures = [element.measure for element in elements]
    min_measure = min(measures)
    max_measure = max(measures)
    if not (isfinite(min_measure) and min_measure > 0.0):
        raise ModelError("minimum element measure is invalid")
    if not (isfinite(max_measure) and max_measure > 0.0):
        raise ModelError("maximum element measure is invalid")
    try:
        measure_ratio = max_measure / min_measure
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "element measure ratio is outside floating-point range") from None
    if not (isfinite(measure_ratio) and measure_ratio > 0.0):
        raise ModelError("element measure ratio is not finite")

    return MeshQualityReport(
        dimension=dimension,
        element_count=len(elements),
        min_measure=min_measure,
        max_measure=max_measure,
        measure_ratio=measure_ratio,
        min_angle_deg=min(element.min_angle_deg for element in elements),
        max_angle_deg=max(element.max_angle_deg for element in elements),
        max_aspect_ratio=max(element.aspect_ratio for element in elements),
        min_mean_ratio=min(element.mean_ratio for element in elements),
        median_mean_ratio=float(median(
            element.mean_ratio for element in elements)),
        flagged_elements=tuple(bad),
        elements=elements,
    )
