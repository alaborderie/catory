"""Diagnostic facultatif de qualité géométrique des triangles T3.

Le contrôle est strictement en lecture seule : il ne modifie jamais le modèle
et ne déclenche aucun remaillage. Les calculs géométriques sont menés en
arithmétique rationnelle exacte sur les coordonnées flottantes puis normalisés
par la plus grande arête avant conversion en flottant, ce qui évite
débordements, sous-flux et dépendances à l'ordre cyclique des sommets.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import atan2, degrees, isfinite, ldexp, sqrt
from statistics import median

from .model import ModelError


class QualityError(ModelError):
    """Seuils de qualité invalides ou triangle dégénéré rencontré."""


@dataclass(frozen=True)
class TriangleQuality:
    """Métriques géométriques d'un triangle T3, en unités SI."""

    triangle_id: int
    area_m2: float
    min_edge_m: float
    max_edge_m: float
    min_angle_deg: float
    max_angle_deg: float
    aspect_ratio: float
    mean_ratio: float

    def to_dict(self):
        return {
            "triangle_id": self.triangle_id,
            "area_m2": self.area_m2,
            "min_edge_m": self.min_edge_m,
            "max_edge_m": self.max_edge_m,
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "aspect_ratio": self.aspect_ratio,
            "mean_ratio": self.mean_ratio,
        }


@dataclass(frozen=True)
class QualityReport:
    """Rapport déterministe de qualité géométrique d'un maillage T3."""

    triangle_count: int
    min_area_m2: float
    max_area_m2: float
    area_ratio: float
    min_angle_deg: float
    max_angle_deg: float
    max_aspect_ratio: float
    min_mean_ratio: float
    median_mean_ratio: float
    flagged_triangles: tuple[TriangleQuality, ...]
    triangles: tuple[TriangleQuality, ...]

    def to_dict(self):
        return {
            "triangle_count": self.triangle_count,
            "min_area_m2": self.min_area_m2,
            "max_area_m2": self.max_area_m2,
            "area_ratio": self.area_ratio,
            "min_angle_deg": self.min_angle_deg,
            "max_angle_deg": self.max_angle_deg,
            "max_aspect_ratio": self.max_aspect_ratio,
            "min_mean_ratio": self.min_mean_ratio,
            "median_mean_ratio": self.median_mean_ratio,
            "flagged_triangles": [
                triangle.to_dict() for triangle in self.flagged_triangles
            ],
            "triangles": [triangle.to_dict() for triangle in self.triangles],
        }


def _threshold(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QualityError(
            f"seuil {label} invalide : nombre fini attendu, reçu {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise QualityError(
            f"seuil {label} invalide : dépassement de capacité flottante") from None
    if not isfinite(number):
        raise QualityError(
            f"seuil {label} invalide : nombre fini attendu, reçu {value!r}")
    return number


def _validate_thresholds(min_angle_deg, max_angle_deg, max_aspect_ratio,
                         min_mean_ratio):
    min_angle = _threshold(min_angle_deg, "min_angle_deg")
    max_angle = _threshold(max_angle_deg, "max_angle_deg")
    aspect = _threshold(max_aspect_ratio, "max_aspect_ratio")
    mean_ratio = _threshold(min_mean_ratio, "min_mean_ratio")
    if not 0.0 < min_angle < 60.0:
        raise QualityError(
            f"seuil min_angle_deg invalide : {min_angle_deg!r} "
            "(attendu strictement entre 0 et 60 degrés)")
    if not 60.0 < max_angle < 180.0:
        raise QualityError(
            f"seuil max_angle_deg invalide : {max_angle_deg!r} "
            "(attendu strictement entre 60 et 180 degrés)")
    if not aspect >= 1.0:
        raise QualityError(
            f"seuil max_aspect_ratio invalide : {max_aspect_ratio!r} "
            "(attendu supérieur ou égal à 1)")
    if not 0.0 < mean_ratio <= 1.0:
        raise QualityError(
            f"seuil min_mean_ratio invalide : {min_mean_ratio!r} "
            "(attendu strictement positif et inférieur ou égal à 1)")
    return min_angle, max_angle, aspect, mean_ratio


def _snap_unit(value):
    # Un triangle équilatéral exact n'est pas représentable en binaire :
    # ramener les valeurs numériquement égales à 1 sans masquer un écart réel.
    if abs(value - 1.0) <= 1e-12:
        return 1.0
    return value


def _sqrt_fraction(value):
    """Racine carrée flottante d'un rationnel positif, sans sous-flux carré."""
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


def _angle_deg(first, second):
    dot = first[0] * second[0] + first[1] * second[1]
    cross = abs(first[0] * second[1] - first[1] * second[0])
    scale = max(abs(dot), cross)
    if scale == 0:
        raise QualityError("triangle dégénéré (angle indéterminé)")
    return degrees(atan2(float(cross / scale), float(dot / scale)))


def _triangle_quality(triangle, points):
    try:
        ax_float, ay_float = points[triangle.nodes[0]]
        bx_float, by_float = points[triangle.nodes[1]]
        cx_float, cy_float = points[triangle.nodes[2]]
    except KeyError:
        raise QualityError(
            f"triangle {triangle.id} : nœud inexistant") from None
    # Coordonnées rationnelles exactes : chaque sommet est évalué à partir de
    # ses propres vecteurs d'arêtes, sans translation ni arrondi intermédiaire
    # dépendant du choix du sommet local 0.
    ax, ay = Fraction(ax_float), Fraction(ay_float)
    bx, by = Fraction(bx_float), Fraction(by_float)
    cx, cy = Fraction(cx_float), Fraction(cy_float)
    ab = (bx - ax, by - ay)
    ac = (cx - ax, cy - ay)
    bc = (cx - bx, cy - by)
    ca = (ax - cx, ay - cy)
    ba = (-ab[0], -ab[1])
    cb = (-bc[0], -bc[1])
    twice_area = abs(ab[0] * ac[1] - ab[1] * ac[0])
    if twice_area == 0:
        raise QualityError(
            f"triangle {triangle.id} : triangle dégénéré (aire nulle)")

    physical_area = twice_area / 2
    try:
        area_m2 = float(physical_area)
    except OverflowError:
        raise QualityError(
            f"triangle {triangle.id} : aire non finie") from None
    if not isfinite(area_m2) or area_m2 <= 0.0:
        raise QualityError(
            f"triangle {triangle.id} : aire nulle ou non finie après "
            "conversion en flottant")

    q_ab = ab[0] * ab[0] + ab[1] * ab[1]
    q_bc = bc[0] * bc[0] + bc[1] * bc[1]
    q_ca = ca[0] * ca[0] + ca[1] * ca[1]
    q_max = max(q_ab, q_bc, q_ca)
    edge_ab = _sqrt_fraction(q_ab)
    edge_bc = _sqrt_fraction(q_bc)
    edge_ca = _sqrt_fraction(q_ca)
    if not all(
            edge > 0.0 and isfinite(edge)
            for edge in (edge_ab, edge_bc, edge_ca)):
        raise QualityError(
            f"triangle {triangle.id} : arête nulle ou non finie")
    min_edge_m = min(edge_ab, edge_bc, edge_ca)
    max_edge_m = max(edge_ab, edge_bc, edge_ca)

    # Grandeurs sans échelle, obtenues depuis les rapports rationnels exacts.
    side_ab = _sqrt_fraction(q_ab / q_max)
    side_bc = _sqrt_fraction(q_bc / q_max)
    side_ca = _sqrt_fraction(q_ca / q_max)
    area_normalized = float(physical_area / q_max)
    if not isfinite(area_normalized) or area_normalized == 0.0:
        raise QualityError(
            f"triangle {triangle.id} : aire normalisée nulle ou non finie")

    angles_deg = [
        _angle_deg(ab, ac),
        _angle_deg(bc, ba),
        _angle_deg(ca, cb),
    ]
    # Un triangle équilatéral exact donne 60° à l'arrondi binaire près.
    angles_deg = [
        60.0 if abs(angle - 60.0) <= 1e-12 else angle
        for angle in angles_deg
    ]
    min_angle = min(angles_deg)
    max_angle = max(angles_deg)

    # Tri des longueurs normalisées pour garantir l'invariance bit-à-bit par permutation.
    s0, s1, s2 = sorted((side_ab, side_bc, side_ca))

    # R_circ / (2 r_in) = abc(a+b+c) / (16 A^2), sans échelle.
    aspect = (
        s0 * s1 * s2 * (s0 + s1 + s2)
        / (16.0 * area_normalized * area_normalized)
    )
    aspect = max(1.0, aspect)
    aspect = _snap_unit(aspect)

    # 4 sqrt(3) A / (a^2 + b^2 + c^2), dans (0, 1].
    sum_sq_normalized = float((q_ab + q_bc + q_ca) / q_max)
    mean_ratio = 4.0 * sqrt(3.0) * area_normalized / sum_sq_normalized
    mean_ratio = min(1.0, max(0.0, mean_ratio))
    mean_ratio = _snap_unit(mean_ratio)

    return TriangleQuality(
        triangle_id=triangle.id,
        area_m2=area_m2,
        min_edge_m=min_edge_m,
        max_edge_m=max_edge_m,
        min_angle_deg=min_angle,
        max_angle_deg=max_angle,
        aspect_ratio=aspect,
        mean_ratio=mean_ratio,
    )


def check_mesh_quality(model, *, min_angle_deg=15.0, max_angle_deg=150.0,
                       max_aspect_ratio=5.0, min_mean_ratio=0.3):
    """Rapport de qualité géométrique T3, sans modification du modèle."""
    min_angle_limit, max_angle_limit, aspect_limit, mean_ratio_limit = (
        _validate_thresholds(
            min_angle_deg, max_angle_deg, max_aspect_ratio, min_mean_ratio))
    model.validate()
    points = {node.id: (node.x_m, node.y_m) for node in model.nodes}
    triangles = tuple(
        _triangle_quality(triangle, points) for triangle in model.triangles)

    def flagged(triangle):
        return (
            triangle.min_angle_deg < min_angle_limit
            or triangle.max_angle_deg > max_angle_limit
            or triangle.aspect_ratio > aspect_limit
            or triangle.mean_ratio < mean_ratio_limit
        )

    bad = [triangle for triangle in triangles if flagged(triangle)]
    bad.sort(key=lambda triangle: (
        triangle.mean_ratio, -triangle.aspect_ratio,
        triangle.min_angle_deg, triangle.triangle_id))

    if not triangles:
        raise QualityError("modèle vide : aucun triangle à évaluer")
    areas = [triangle.area_m2 for triangle in triangles]
    min_area = min(areas)
    max_area = max(areas)
    if not isfinite(min_area) or min_area <= 0.0:
        raise QualityError(
            f"aire minimale invalide : {min_area!r} "
            "(attendu finie et strictement positive)")
    if not isfinite(max_area) or max_area <= 0.0:
        raise QualityError(
            f"aire maximale invalide : {max_area!r} "
            "(attendu finie et strictement positive)")
    try:
        area_ratio = max_area / min_area
    except (OverflowError, ZeroDivisionError):
        raise QualityError(
            f"rapport d'aires hors plage flottante : "
            f"{max_area!r} / {min_area!r}") from None
    if not isfinite(area_ratio):
        raise QualityError(
            f"rapport d'aires non fini : {max_area!r} / {min_area!r}")
    return QualityReport(
        triangle_count=len(triangles),
        min_area_m2=min_area,
        max_area_m2=max_area,
        area_ratio=area_ratio,
        min_angle_deg=min(t.min_angle_deg for t in triangles),
        max_angle_deg=max(t.max_angle_deg for t in triangles),
        max_aspect_ratio=max(t.aspect_ratio for t in triangles),
        min_mean_ratio=min(t.mean_ratio for t in triangles),
        median_mean_ratio=median(t.mean_ratio for t in triangles),
        flagged_triangles=tuple(bad),
        triangles=triangles,
    )
