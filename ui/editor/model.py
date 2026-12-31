"""Modèle ingénieur versionné en unités SI pour le solveur Blood `plane`.

Le module n'utilise que la bibliothèque standard. Il ne lance aucun solveur :
il valide le modèle, le sérialise en JSON de façon atomique, le relit de façon
stricte et produit l'entrée texte réelle de `plane`.
"""

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

FORMAT_NAME = "catory-editor-model"
FORMAT_VERSION = 1
PRESSURE_FORMAT_VERSION = 2
MATERIAL_FORMAT_VERSION = 3
HYPOTHESIS_FORMAT_VERSION = 4
BODY_FORCE_FORMAT_VERSION = 5
THERMAL_FORMAT_VERSION = 6
# Maillage Q4 seul : `quads` remplace `triangles`.
QUAD_FORMAT_VERSION = 7
HYPOTHESES = ("plane_stress", "plane_strain", "axisymmetric")
DEFAULT_HYPOTHESIS = "plane_stress"
UNITS = {"system": "SI", "length": "m", "force": "N", "stress": "Pa"}
PLANE_STRESS = "linear_elastic_plane_stress"
AXES = ("x", "y")
AXIS_INDEX = {"x": 0, "y": 1}
FORCE_GROUP_MODES = ("per_node", "total_uniform", "edge_traction")
LENGTH_UNITS = {"m": 1.0, "mm": 1e-3}
MAX_NODES = 1_000_000
MAX_ELEMENTS = 2_000_000
MIN_NORMAL = sys.float_info.min
HEAVY_LOCK_PATH = Path("/tmp/catory-heavy.lock")
_NUMBER_TEXT = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

_TOP_KEYS = {
    "format", "version", "units", "nodes", "triangles", "material",
    "thickness_m", "constraints", "forces", "groups",
}


class EditorError(Exception):
    """Erreur signalée en français sur stderr, avec un code non nul."""


class UnitError(EditorError):
    """Unité de longueur absente ou non prise en charge."""


class ModelError(EditorError):
    """Modèle ou fichier JSON non conforme."""


class OutputError(EditorError):
    """Écriture atomique impossible."""


def _loads_strict_json(text):
    if not isinstance(text, str):
        raise ModelError("texte JSON attendu")
    if text.startswith("\ufeff"):
        raise ModelError("BOM UTF-8 interdit dans le modèle JSON")

    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ModelError(f"clé JSON en double : {key!r}")
            result[key] = value
        return result

    def bad_constant(token):
        raise ModelError(f"nombre JSON non fini interdit : {token}")

    def parse_float_token(token):
        return _number_text(token, "nombre JSON", ModelError)

    try:
        return json.loads(
            text, object_pairs_hook=no_duplicates,
            parse_constant=bad_constant,
            parse_float=parse_float_token)
    except RecursionError:
        raise ModelError(
            "JSON invalide : imbrication trop profonde") from None
    except ValueError as error:
        raise ModelError(f"JSON invalide : {error}") from None


def length_scale(unit):
    """Facteur de conversion vers le mètre pour une unité explicite m/mm."""
    if not isinstance(unit, str) or unit not in LENGTH_UNITS:
        raise UnitError(
            f"unité de longueur invalide : {unit!r} "
            "(attendu explicitement : m ou mm)")
    return LENGTH_UNITS[unit]


def _number_text(token, label, error=ModelError):
    """Analyse un nombre décimal textuel sans confondre sous-flux et zéro."""
    if not isinstance(token, str) or not _NUMBER_TEXT.fullmatch(token):
        raise error(f"{label} : nombre fini attendu, reçu {token!r}")
    mantissa = re.split(r"[eE]", token, maxsplit=1)[0]
    if not any("1" <= character <= "9" for character in mantissa):
        return 0.0
    try:
        value = float(token)
    except (OverflowError, ValueError):
        raise error(f"{label} : nombre non fini ({token!r})") from None
    if not math.isfinite(value):
        raise error(f"{label} : nombre non fini ({token!r})")
    if value == 0.0 or abs(value) < MIN_NORMAL:
        raise error(
            f"{label} : nombre non nul hors plage normale f64 "
            f"({token!r}, seuil 2.2250738585072014e-308)")
    return value


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{label} doit être un nombre")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ModelError(f"{label} doit être un nombre fini") from None
    if not math.isfinite(number):
        raise ModelError(f"{label} doit être un nombre fini")
    if number != 0.0 and abs(number) < MIN_NORMAL:
        raise ModelError(
            f"{label} doit être nul ou dans la plage normale f64 "
            "(seuil 2.2250738585072014e-308)")
    if number == 0.0:
        return 0.0
    return number


def _exact_sum(values):
    """Somme exacte des flottants, arrondie au f64 le plus proche."""
    total = sum((Fraction(value) for value in values), Fraction(0))
    return float(total)


def _integer(value, label, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"{label} doit être un entier")
    if minimum is not None and value < minimum:
        raise ModelError(f"{label} doit être supérieur ou égal à {minimum}")
    return value


def _axis(value, label="axe"):
    if not isinstance(value, str) or value not in AXIS_INDEX:
        raise ModelError(f"{label} doit être 'x' ou 'y', reçu {value!r}")
    return value


@dataclass(frozen=True)
class Node:
    id: int
    x_m: float
    y_m: float


@dataclass(frozen=True)
class Triangle:
    id: int
    n1: int
    n2: int
    n3: int

    @property
    def nodes(self):
        return (self.n1, self.n2, self.n3)

    @property
    def key(self):
        return tuple(sorted(self.nodes))


@dataclass(frozen=True)
class Quad:
    """Quadrangle linéaire Q4, sommets en sens trigonométrique."""

    id: int
    n1: int
    n2: int
    n3: int
    n4: int

    @property
    def nodes(self):
        return (self.n1, self.n2, self.n3, self.n4)

    @property
    def key(self):
        return tuple(sorted(self.nodes))


@dataclass(frozen=True)
class ElasticMaterial:
    E_Pa: float
    nu: float


@dataclass(frozen=True)
class MaterialAssignment:
    group: str
    material: ElasticMaterial


@dataclass(frozen=True)
class Constraint:
    node: int
    axis: str
    value_m: float


@dataclass(frozen=True)
class NodalForce:
    node: int
    axis: str
    value_N: float


@dataclass(frozen=True)
class EdgePressure:
    name: str
    group: str
    pressure_Pa: float


@dataclass(frozen=True)
class BodyForce:
    name: str
    group: str | None
    fx_N_m3: float
    fy_N_m3: float


@dataclass(frozen=True)
class ThermalLoad:
    alpha_per_K: float
    reference_temperature_K: float
    nodal_temperatures_K: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Groups:
    nodes: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)


def _coerce_node(value):
    if not isinstance(value, Node):
        raise ModelError("chaque nœud doit être un Node")
    return Node(
        _integer(value.id, "identifiant de nœud", minimum=1),
        _number(value.x_m, f"x_m du nœud {value.id}"),
        _number(value.y_m, f"y_m du nœud {value.id}"),
    )


def _coerce_triangle(value):
    if not isinstance(value, Triangle):
        raise ModelError("chaque triangle doit être un Triangle")
    ident = _integer(value.id, "identifiant de triangle", minimum=1)
    nodes = []
    for index, node in enumerate(value.nodes):
        node_id = _integer(node, f"sommet {index + 1} du triangle {ident}",
                           minimum=1)
        nodes.append(node_id)
    return Triangle(ident, nodes[0], nodes[1], nodes[2])


def _coerce_quad(value):
    if not isinstance(value, Quad):
        raise ModelError("chaque quadrangle doit être un Quad")
    ident = _integer(value.id, "identifiant de quadrangle", minimum=1)
    nodes = [
        _integer(node, f"sommet {index} du quadrangle {ident}", minimum=1)
        for index, node in enumerate(value.nodes, 1)
    ]
    return Quad(ident, *nodes)


def _check_quad_shape(index, points):
    """Refuse un Q4 dégénéré, horaire, non convexe ou croisé.

    Chaque sommet doit tourner à gauche avec la même marge relative que le
    seuil de dégénérescence T3 (`1e-10` fois le carré de la plus grande arête).
    """
    longest = 0.0
    crosses = []
    for k in range(4):
        ax, ay = points[k - 1]
        bx, by = points[k]
        cx, cy = points[(k + 1) % 4]
        dx, dy = bx - ax, by - ay
        squared = dx * dx + dy * dy
        if not math.isfinite(squared):
            raise ModelError(f"quadrangle {index} : arête non finie")
        longest = max(longest, squared)
        cross = dx * (cy - by) - (cx - bx) * dy
        if not math.isfinite(cross):
            raise ModelError(f"quadrangle {index} : aire non finie")
        crosses.append(cross)
    limit = 1e-10 * longest
    if any(abs(cross) <= limit for cross in crosses):
        raise ModelError(
            f"quadrangle {index} : quadrangle dégénéré (sommets confondus "
            "ou alignés)")
    if all(cross < 0.0 for cross in crosses):
        raise ModelError(
            f"quadrangle {index} : orientation horaire (sommets attendus en "
            "sens trigonométrique)")
    if any(cross < 0.0 for cross in crosses):
        raise ModelError(f"quadrangle {index} : quadrangle non convexe ou croisé")


def _coerce_material(value):
    if not isinstance(value, ElasticMaterial):
        raise ModelError("material doit être un ElasticMaterial")
    young = _number(value.E_Pa, "material.E_Pa")
    nu = _number(value.nu, "material.nu")
    if not young > 0.0:
        raise ModelError("material.E_Pa doit être strictement positif")
    if not (-1.0 < nu < 0.5):
        raise ModelError("material.nu doit satisfaire -1 < nu < 0.5")
    return ElasticMaterial(young, nu)


def _coerce_constraint(value):
    if not isinstance(value, Constraint):
        raise ModelError("chaque contrainte doit être un Constraint")
    return Constraint(
        _integer(value.node, "nœud de contrainte", minimum=1),
        _axis(value.axis, "axe de contrainte"),
        _number(value.value_m, "value_m de contrainte"),
    )


def _coerce_force(value):
    if not isinstance(value, NodalForce):
        raise ModelError("chaque charge doit être un NodalForce")
    return NodalForce(
        _integer(value.node, "nœud de charge", minimum=1),
        _axis(value.axis, "axe de charge"),
        _number(value.value_N, "value_N de charge"),
    )


def _group_name(name):
    if not isinstance(name, str) or not name:
        raise ModelError("nom de groupe vide ou non texte")
    for character in name:
        code = ord(character)
        if code < 32 or 0xD800 <= code <= 0xDFFF:
            raise ModelError(f"nom de groupe invalide : {name!r}")
    return name


def _pressure_name(name):
    if not isinstance(name, str) or not name or any(
            ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in name):
        raise ModelError(f"nom de pression invalide : {name!r}")
    return name


def _coerce_material_assignment(value):
    if not isinstance(value, MaterialAssignment):
        raise ModelError("chaque affectation doit être un MaterialAssignment")
    return MaterialAssignment(
        _group_name(value.group), _coerce_material(value.material))


def _coerce_pressure(value):
    if not isinstance(value, EdgePressure):
        raise ModelError("chaque pression doit être une EdgePressure")
    return EdgePressure(
        _pressure_name(value.name), _group_name(value.group),
        _number(value.pressure_Pa, "pression pressure_Pa"))


def _body_force_name(name):
    if not isinstance(name, str) or not name or any(
            ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in name):
        raise ModelError(
            f"nom de force volumique invalide ({type(name).__name__})")
    return name


def _scaled_gravity_component(density, accel, label):
    if accel == 0.0:
        return 0.0
    raw = Fraction(density) * Fraction(accel)
    try:
        value = float(raw)
    except OverflowError:
        raise ModelError(f"{label} : débordement f64") from None
    if not math.isfinite(value):
        raise ModelError(f"{label} : débordement f64")
    if value == 0.0 or abs(value) < MIN_NORMAL:
        raise ModelError(f"{label} : sous-flux f64")
    return value


def _coerce_body_force(value):
    if not isinstance(value, BodyForce):
        raise ModelError("chaque force volumique doit être une BodyForce")
    group = value.group
    if group is not None:
        group = _group_name(group)
    return BodyForce(
        _body_force_name(value.name), group,
        _number(value.fx_N_m3, "force volumique fx_N_m3"),
        _number(value.fy_N_m3, "force volumique fy_N_m3"),
    )


def _safe_identifier(value):
    try:
        return str(value)
    except (ValueError, OverflowError):
        return "<identifiant trop grand>"


_MAX_FLOAT_FRACTION = Fraction(sys.float_info.max)


def _temperature_delta(temperature, reference, node_id, *, error_cls=ModelError):
    """Écart T - T_ref arrondi une fois, refusant tout débordement f64."""
    try:
        exact = Fraction(temperature) - Fraction(reference)
    except (OverflowError, ValueError):
        raise error_cls(
            f"écart T - T_ref du nœud {_safe_identifier(node_id)} : "
            "débordement f64") from None
    if abs(exact) > _MAX_FLOAT_FRACTION:
        raise error_cls(
            f"écart T - T_ref du nœud {_safe_identifier(node_id)} : "
            "débordement f64")
    try:
        delta = float(exact)
    except (OverflowError, ValueError):
        raise error_cls(
            f"écart T - T_ref du nœud {_safe_identifier(node_id)} : "
            "débordement f64") from None
    if not math.isfinite(delta):
        raise error_cls(
            f"écart T - T_ref du nœud {_safe_identifier(node_id)} : "
            "valeur non finie")
    return 0.0 if delta == 0.0 else delta


def _coerce_thermal_load(value, node_count):
    if not isinstance(value, ThermalLoad):
        raise ModelError("thermal_load doit être un ThermalLoad")
    alpha = _number(value.alpha_per_K, "alpha_per_K du chargement thermique")
    reference = _number(
        value.reference_temperature_K,
        "reference_temperature_K du chargement thermique")
    rows = value.nodal_temperatures_K
    if isinstance(rows, Mapping):
        rows = _thermal_rows(rows, node_count)
    if not isinstance(rows, (list, tuple)):
        raise ModelError(
            "nodal_temperatures_K doit être une liste ou un tuple de "
            "couples (nœud, T_K)")
    cleaned = []
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ModelError(
                f"température nodale {index} : couple (nœud, T_K) attendu")
        node_id = _integer(row[0], f"nœud de température {index}", minimum=1)
        if node_id > node_count:
            raise ModelError(
                "température nodale : nœud inconnu "
                f"{_safe_identifier(node_id)}")
        temperature = _number(row[1], f"température_K du nœud {node_id}")
        if node_id in seen:
            raise ModelError(
                f"température en double pour le nœud {node_id}")
        seen.add(node_id)
        _temperature_delta(temperature, reference, node_id)
        cleaned.append((node_id, temperature))
    if len(cleaned) != node_count:
        missing = next(
            index for index in range(1, node_count + 1)
            if index not in seen)
        raise ModelError(
            f"température manquante pour le nœud {missing} : tous les "
            f"nœuds 1..{node_count} sont requis")
    cleaned.sort(key=lambda item: item[0])
    return ThermalLoad(alpha, reference, tuple(cleaned))


def _thermal_rows(temperatures, node_count):
    """Normalise un champ uniforme, un mapping ou une séquence en couples."""
    if isinstance(temperatures, Mapping):
        mapping = {}
        for key, value in temperatures.items():
            if type(key) is not int:
                raise ModelError(
                    "les clés de températures doivent être des entiers de nœud")
            if key < 1 or key > node_count:
                raise ModelError(
                    "température nodale : nœud inconnu "
                    f"{_safe_identifier(key)}")
            if key in mapping:
                raise ModelError(
                    f"température en double pour le nœud {key}")
            mapping[key] = _number(value, f"température_K du nœud {key}")
        if len(mapping) != node_count:
            missing = next(
                index for index in range(1, node_count + 1)
                if index not in mapping)
            raise ModelError(
                f"température manquante pour le nœud {missing} : tous les "
                f"nœuds 1..{node_count} sont requis")
        return tuple(sorted(mapping.items()))
    if isinstance(temperatures, bool):
        raise ModelError(
            "températures doit être un scalaire, un mapping ou une séquence")
    if isinstance(temperatures, (int, float)):
        value = _number(temperatures, "température_K uniforme")
        return tuple((index, value) for index in range(1, node_count + 1))
    if (isinstance(temperatures, Sequence)
            and not isinstance(temperatures, (str, bytes, bytearray))):
        items = list(temperatures)
        if items and all(
                isinstance(item, (list, tuple)) and len(item) == 2
                for item in items):
            mapping = {}
            for index, (key, value) in enumerate(items):
                if type(key) is not int:
                    raise ModelError(
                        f"température nodale {index} : nœud entier attendu")
                if key < 1 or key > node_count:
                    raise ModelError(
                        "température nodale : nœud inconnu "
                        f"{_safe_identifier(key)}")
                if key in mapping:
                    raise ModelError(
                        f"température en double pour le nœud {key}")
                mapping[key] = _number(
                    value, f"température_K du nœud {key}")
            if len(mapping) != node_count:
                missing = next(
                    index for index in range(1, node_count + 1)
                    if index not in mapping)
                raise ModelError(
                    f"température manquante pour le nœud {missing} : tous "
                    f"les nœuds 1..{node_count} sont requis")
            return tuple(sorted(mapping.items()))
        if len(items) != node_count:
            raise ModelError(
                f"températures : {node_count} valeurs attendues, "
                f"{len(items)} reçues")
        return tuple(
            (index, _number(value, f"température_K du nœud {index}"))
            for index, value in enumerate(items, 1))
    raise ModelError(
        "températures doit être un scalaire, un mapping ou une séquence")


def _pressure_unit(unit):
    if not isinstance(unit, str) or unit != "Pa":
        raise UnitError(
            f"unité de pression invalide : {unit!r} (attendu explicitement : Pa)")


def _normalize_groups(groups):
    if groups is None:
        return Groups()
    if isinstance(groups, Groups):
        source = {"nodes": groups.nodes, "edges": groups.edges,
                  "cells": groups.cells}
    elif isinstance(groups, dict):
        unknown = set(groups) - {"nodes", "edges", "cells"}
        if unknown:
            raise ModelError(
                "groupes : clés inconnues " + ", ".join(sorted(unknown)))
        source = {"nodes": groups.get("nodes", {}),
                  "edges": groups.get("edges", {}),
                  "cells": groups.get("cells", {})}
    else:
        raise ModelError("groups doit être un Groups ou un objet")
    for dimension, mapping in source.items():
        if not isinstance(mapping, dict):
            raise ModelError(f"groupes {dimension} : objet attendu")
    names = set()
    for dimension in ("nodes", "edges", "cells"):
        for name in source[dimension]:
            if name in names:
                raise ModelError(
                    f"nom de groupe {name!r} utilisé pour plusieurs dimensions")
            names.add(name)

    node_groups = {}
    for name, members in source["nodes"].items():
        _group_name(name)
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe de nœuds {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe de nœuds {name!r} : vide")
        cleaned = []
        for member in members:
            cleaned.append(_integer(member, f"membre du groupe {name!r}",
                                    minimum=1))
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe de nœuds {name!r} : membre en double")
        node_groups[name] = tuple(sorted(cleaned))

    edge_groups = {}
    for name, members in source["edges"].items():
        _group_name(name)
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe d'arêtes {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe d'arêtes {name!r} : vide")
        cleaned = []
        for member in members:
            if not isinstance(member, (list, tuple)) or len(member) != 2:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : paire de nœuds attendue")
            a = _integer(member[0], f"extrémité du groupe {name!r}", minimum=1)
            b = _integer(member[1], f"extrémité du groupe {name!r}", minimum=1)
            if a == b:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : boucle interdite ({a})")
            cleaned.append((min(a, b), max(a, b)))
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe d'arêtes {name!r} : arête en double")
        edge_groups[name] = tuple(sorted(cleaned))

    cell_groups = {}
    for name, members in source["cells"].items():
        _group_name(name)
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe de cellules {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe de cellules {name!r} : vide")
        cleaned = [
            _integer(member, f"cellule du groupe {name!r}", minimum=1)
            for member in members
        ]
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe de cellules {name!r} : cellule en double")
        cell_groups[name] = tuple(sorted(cleaned))

    return Groups(
        nodes={name: node_groups[name] for name in sorted(node_groups)},
        edges={name: edge_groups[name] for name in sorted(edge_groups)},
        cells={name: cell_groups[name] for name in sorted(cell_groups)},
    )


def _check_hypothesis(hypothesis):
    if not isinstance(hypothesis, str) or hypothesis not in HYPOTHESES:
        raise ModelError(
            "hypothèse invalide : plane_stress, plane_strain ou axisymmetric attendu")


def _check_axisymmetric_poisson(nu, label):
    """Refuse un coefficient de Poisson trop proche des limites singulières."""
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            f"axisymétrie : matériau {label} : nu trop proche des limites "
            "singulières -1 ou 0.5")


def import_gmsh(path, *, unit, E_Pa, nu, thickness_m, hypothesis=DEFAULT_HYPOTHESIS):
    from .gmsh22 import import_gmsh as load_mesh_model

    model = load_mesh_model(path, unit=unit, E_Pa=E_Pa, nu=nu, thickness_m=thickness_m)
    return model.set_hypothesis(hypothesis)


class EditorModel:
    """Modèle plan T3 ou Q4 linéaire élastique en unités SI, validable."""

    def __init__(self, nodes, triangles, material, thickness_m,
                 constraints=(), forces=(), groups=None, pressures=(),
                 material_assignments=(), hypothesis=DEFAULT_HYPOTHESIS,
                 body_forces=(), thermal_load=None, quads=()):
        self.set_hypothesis(hypothesis)
        if not isinstance(nodes, (list, tuple)):
            raise ModelError("nodes doit être une liste de Node")
        if not isinstance(triangles, (list, tuple)):
            raise ModelError("triangles doit être une liste de Triangle")
        if not isinstance(constraints, (list, tuple)):
            raise ModelError("constraints doit être une liste de Constraint")
        if not isinstance(forces, (list, tuple)):
            raise ModelError("forces doit être une liste de NodalForce")
        if not isinstance(quads, (list, tuple)):
            raise ModelError("quads doit être une liste de Quad")
        self.nodes = [_coerce_node(node) for node in nodes]
        self.triangles = [_coerce_triangle(triangle)
                          for triangle in triangles]
        self.quads = [_coerce_quad(quad) for quad in quads]
        self.material = _coerce_material(material)
        self.thickness_m = _number(thickness_m, "thickness_m")
        if not self.thickness_m > 0.0:
            raise ModelError("thickness_m doit être strictement positif")
        coerced_constraints = [_coerce_constraint(item)
                               for item in constraints]
        coerced_constraints.sort(
            key=lambda item: (item.node, AXIS_INDEX[item.axis]))
        self.constraints = coerced_constraints
        self.forces = [_coerce_force(item) for item in forces]
        self.groups = _normalize_groups(groups)
        if not isinstance(pressures, (list, tuple)):
            raise ModelError("pressures doit être une liste ou un tuple")
        self.pressures = sorted(
            (_coerce_pressure(item) for item in pressures),
            key=lambda item: item.name)
        if not isinstance(material_assignments, (list, tuple)):
            raise ModelError("material_assignments doit être une liste ou un tuple")
        self.material_assignments = sorted(
            (_coerce_material_assignment(item) for item in material_assignments),
            key=lambda item: item.group)
        if not isinstance(body_forces, (list, tuple)):
            raise ModelError("body_forces doit être une liste ou un tuple")
        self.body_forces = sorted(
            (_coerce_body_force(item) for item in body_forces),
            key=lambda item: item.name)
        self.thermal_load = (
            None if thermal_load is None
            else _coerce_thermal_load(thermal_load, len(self.nodes)))
        self.validate()

    @property
    def cells(self):
        """Cellules du maillage : les Q4 s'il y en a, sinon les T3.

        `validate()` refuse un modèle qui contient les deux familles.
        """
        return self.quads if self.quads else self.triangles

    @property
    def cell_noun(self):
        return "quadrangle" if self.quads else "triangle"

    def _refuse_q4_unsupported(self):
        if self.triangles:
            raise ModelError(
                "maillage mixte T3/Q4 refusé : le solveur Q4 (catory.q4) "
                "n'accepte que des quadrangles et plane que des triangles")
        if self.hypothesis == "axisymmetric":
            raise ModelError("Q4 : l'hypothèse axisymmetric n'est pas supportée")
        if self.thermal_load is not None:
            raise ModelError("Q4 : le chargement thermique n'est pas supporté")
        if self.material_assignments:
            raise ModelError(
                "Q4 : les matériaux par groupe ne sont pas supportés "
                "(un matériau homogène unique est requis)")
        if self.body_forces:
            raise ModelError(
                "Q4 : les forces volumiques et la gravité ne sont pas "
                "supportées")

    def validate(self):
        """Vérifie toutes les invariantes ; lève ModelError si invalide."""
        if not isinstance(self.nodes, list):
            raise ModelError("nodes doit être une liste")
        if not self.nodes:
            raise ModelError("le modèle ne contient aucun nœud")
        if len(self.nodes) > MAX_NODES:
            raise ModelError(
                f"trop de nœuds : {len(self.nodes)} (maximum {MAX_NODES})")
        if not isinstance(self.triangles, list):
            raise ModelError("triangles doit être une liste")
        if not isinstance(self.quads, list):
            raise ModelError("quads doit être une liste")
        if not self.triangles and not self.quads:
            raise ModelError("le modèle ne contient aucun triangle")
        if len(self.quads) > MAX_ELEMENTS:
            raise ModelError(
                f"trop de quadrangles : {len(self.quads)} "
                f"(maximum {MAX_ELEMENTS})")
        if len(self.triangles) > MAX_ELEMENTS:
            raise ModelError(
                f"trop de triangles : {len(self.triangles)} "
                f"(maximum {MAX_ELEMENTS})")
        _check_hypothesis(self.hypothesis)
        if self.quads:
            self._refuse_q4_unsupported()
        noun = self.cell_noun
        axisymmetric = self.hypothesis == "axisymmetric"
        material = _coerce_material(self.material)
        if material != self.material:
            raise ModelError("matériau non canonique")
        thickness = _number(self.thickness_m, "thickness_m")
        if not thickness > 0.0:
            raise ModelError("thickness_m doit être strictement positif")
        if thickness != self.thickness_m:
            raise ModelError("épaisseur non canonique")
        if axisymmetric:
            _check_axisymmetric_poisson(self.material.nu, "global")
            if self.pressures:
                raise ModelError(
                    "axisymétrie : les pressions sur arêtes ne sont pas "
                    "supportées (intégrale surfacique 2*pi*r indisponible)")
            if self.body_forces:
                raise ModelError(
                    "axisymétrie : les forces volumiques ne sont pas "
                    "supportées (intégrale volumique 2*pi*r indisponible)")
            if self.thermal_load is not None:
                raise ModelError(
                    "axisymétrie : le chargement thermique (expansion) est "
                    "interdit par le solveur plane")

        def _safe_id(value):
            if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10**18:
                return "entier hors plage"
            return repr(value)

        node_map = {}
        for index, node in enumerate(self.nodes, 1):
            if not isinstance(node, Node):
                raise ModelError("nœud invalide")
            if type(node.id) is not int or node.id != index:
                raise ModelError(
                    f"les identifiants de nœuds doivent être 1..n dans "
                    f"l'ordre, attendu {index}, reçu {_safe_id(node.id)}")
            x = _number(node.x_m, f"x_m du nœud {index}")
            y = _number(node.y_m, f"y_m du nœud {index}")
            if x != node.x_m or y != node.y_m:
                raise ModelError(f"coordonnées non canoniques au nœud {index}")
            if axisymmetric and x < 0.0:
                raise ModelError(
                    f"axisymétrie : le rayon r = x_m du nœud {index} doit "
                    "être supérieur ou égal à 0")
            node_map[index] = (x, y)

        # Côté du premier triangle (+1 ou -1), puis 0 dès le deuxième.
        edge_sides = {}
        folded = None
        used_nodes = set()
        seen_cells = {}

        def add_cell(corners, directed_edges, winding):
            nonlocal folded
            for a, b in directed_edges:
                edge = (a, b) if a < b else (b, a)
                side = winding if a < b else -winding
                prior = edge_sides.get(edge)
                if prior is None:
                    edge_sides[edge] = side
                elif prior == 0:
                    raise ModelError(
                        f"arête {edge} partagée par plus de deux {noun}s")
                else:
                    # Un troisième triangle doit primer sur le repli.
                    if prior == side and folded is None:
                        folded = edge
                    edge_sides[edge] = 0
            used_nodes.update(corners)

        for index, quad in enumerate(self.quads, 1):
            if not isinstance(quad, Quad):
                raise ModelError("quadrangle invalide")
            if type(quad.id) is not int or quad.id != index:
                raise ModelError(
                    f"les identifiants de quadrangles doivent être 1..n dans "
                    f"l'ordre, attendu {index}, reçu {_safe_id(quad.id)}")
            corners = quad.nodes
            if len(set(corners)) != 4:
                raise ModelError(
                    f"quadrangle {index} : sommets répétés {corners}")
            for corner in corners:
                if type(corner) is not int or corner not in node_map:
                    raise ModelError(
                        f"quadrangle {index} : nœud {_safe_id(corner)} "
                        "inexistant")
            key = quad.key
            if key in seen_cells:
                raise ModelError(
                    f"quadrangle {index} : même connectivité que le "
                    f"quadrangle {seen_cells[key]}")
            seen_cells[key] = index
            _check_quad_shape(index, [node_map[corner] for corner in corners])
            directed_edges = tuple(zip(corners, corners[1:] + corners[:1]))
            add_cell(corners, directed_edges, 1)

        for index, triangle in enumerate(self.triangles, 1):
            if not isinstance(triangle, Triangle):
                raise ModelError("triangle invalide")
            if type(triangle.id) is not int or triangle.id != index:
                raise ModelError(
                    f"les identifiants de triangles doivent être 1..n dans "
                    f"l'ordre, attendu {index}, reçu {_safe_id(triangle.id)}")
            corners = triangle.nodes
            if len(set(corners)) != 3:
                raise ModelError(
                    f"triangle {index} : sommets répétés {corners}")
            for corner in corners:
                if type(corner) is not int or corner not in node_map:
                    raise ModelError(
                        f"triangle {index} : nœud {_safe_id(corner)} inexistant")
            key = triangle.key
            if key in seen_cells:
                raise ModelError(
                    f"triangle {index} : même connectivité que le triangle "
                    f"{seen_cells[key]}")
            seen_cells[key] = index
            ax, ay = node_map[corners[0]]
            bx, by = node_map[corners[1]]
            cx, cy = node_map[corners[2]]
            cross = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if not math.isfinite(cross):
                raise ModelError(f"triangle {index} : aire non finie")
            edges = []
            directed_edges = ((corners[0], corners[1]),
                              (corners[1], corners[2]),
                              (corners[2], corners[0]))
            for a, b in directed_edges:
                point_a = node_map[a]
                point_b = node_map[b]
                dx = point_b[0] - point_a[0]
                dy = point_b[1] - point_a[1]
                squared = dx * dx + dy * dy
                if not math.isfinite(squared):
                    raise ModelError(f"triangle {index} : arête non finie")
                edges.append(squared)
            longest = max(edges)
            if abs(cross) <= 1e-10 * longest or abs(cross) == 0.0:
                raise ModelError(f"triangle {index} : triangle dégénéré")
            if axisymmetric:
                centroid_radius = (ax + bx + cx) / 3.0
                size = max(abs(bx - ax), abs(by - ay),
                           abs(cx - ax), abs(cy - ay))
                if (not math.isfinite(centroid_radius)
                        or not math.isfinite(size)
                        or not centroid_radius > 0.0
                        or centroid_radius <= 1e-12 * size):
                    raise ModelError(
                        f"triangle {index} : rayon centroïde axisymétrique "
                        "strictement positif et non négligeable requis")
            # Le signe de l'aire situe le sommet opposé par rapport à
            # chaque arête orientée. Le sens canonique peut l'inverser.
            winding = 1 if cross > 0 else -1
            add_cell(corners, directed_edges, winding)

        if folded is not None:
            raise ModelError(
                f"deux {noun}s du même côté de l'arête {folded}")
        if len(used_nodes) != len(self.nodes):
            missing = next(
                index for index in range(1, len(self.nodes) + 1)
                if index not in used_nodes)
            raise ModelError(
                f"nœud {missing} non utilisé par aucun {noun}")

        if not isinstance(self.constraints, list):
            raise ModelError("constraints doit être une liste")
        seen_fix = set()
        previous_key = None
        for item in self.constraints:
            if not isinstance(item, Constraint):
                raise ModelError("contrainte invalide")
            if type(item.node) is not int or item.node not in node_map:
                raise ModelError(
                    f"contrainte : nœud {item.node!r} inexistant ou non entier")
            _axis(item.axis, "axe de contrainte")
            value = _number(item.value_m, "value_m de contrainte")
            if value != item.value_m:
                raise ModelError("valeur de contrainte non canonique")
            if (axisymmetric and item.axis == "x" and value != 0.0
                    and node_map[item.node][0] == 0.0):
                raise ModelError(
                    f"axisymétrie : le déplacement radial x prescrit sur le "
                    f"nœud d'axe {item.node} (r = 0) doit être nul")
            key = (item.node, AXIS_INDEX[item.axis])
            if key in seen_fix:
                raise ModelError(
                    f"le DDL ({item.node}, {item.axis}) est fixé deux fois")
            seen_fix.add(key)
            if previous_key is not None and key < previous_key:
                raise ModelError("contraintes non triées")
            previous_key = key

        if not isinstance(self.forces, list):
            raise ModelError("forces doit être une liste")
        sums = {}
        for item in self.forces:
            if not isinstance(item, NodalForce):
                raise ModelError("charge invalide")
            if type(item.node) is not int or item.node not in node_map:
                raise ModelError(
                    f"charge : nœud {item.node!r} inexistant ou non entier")
            _axis(item.axis, "axe de charge")
            value = _number(item.value_N, "value_N de charge")
            if value != item.value_N:
                raise ModelError("valeur de charge non canonique")
            key = (item.node, item.axis)
            sums.setdefault(key, []).append(value)
        for (node, axis), values in sums.items():
            try:
                try:
                    total = math.fsum(values)
                except OverflowError:
                    # Même règle que fem.exact_sum : une somme exacte finie
                    # reste acceptée même si des termes intermédiaires
                    # dépassent la plage f64, par exemple 1e308 + 1e308
                    # - 1e308 - 1e308 = 0.
                    total = _exact_sum(values)
            except OverflowError:
                raise ModelError(
                    f"somme des charges en ({node}, {axis}) : débordement")
            if not math.isfinite(total):
                raise ModelError(
                    f"somme des charges en ({node}, {axis}) non finie")

        if not isinstance(self.groups, Groups):
            raise ModelError("groups doit être un Groups")
        group_names = set()
        for dimension, mapping in (
                ("nodes", self.groups.nodes),
                ("edges", self.groups.edges),
                ("cells", self.groups.cells)):
            if not isinstance(mapping, dict):
                raise ModelError(f"groupes {dimension} : objet attendu")
            for name, members in mapping.items():
                _group_name(name)
                if name in group_names:
                    raise ModelError(
                        f"nom de groupe {name!r} utilisé pour plusieurs "
                        "dimensions")
                group_names.add(name)
                if not isinstance(members, tuple) or not members:
                    raise ModelError(
                        f"groupe {dimension} {name!r} vide ou non canonique")
                if dimension == "nodes":
                    if tuple(sorted(set(members))) != members:
                        raise ModelError(
                            f"groupe de nœuds {name!r} non trié ou dupliqué")
                    for member in members:
                        if type(member) is not int or member not in node_map:
                            raise ModelError(
                                f"groupe de nœuds {name!r} : nœud "
                                f"{member!r} inexistant ou non entier")
                elif dimension == "edges":
                    if tuple(sorted(set(members))) != members:
                        raise ModelError(
                            f"groupe d'arêtes {name!r} non trié ou dupliqué")
                    for member in members:
                        if (not isinstance(member, tuple) or len(member) != 2
                                or not all(type(x) is int for x in member)
                                or not (member[0] < member[1])):
                            raise ModelError(
                                f"groupe d'arêtes {name!r} : arête invalide")
                        if member not in edge_sides:
                            raise ModelError(
                                f"groupe d'arêtes {name!r} : arête "
                                f"{member} absente des {noun}s")
                else:
                    if tuple(sorted(set(members))) != members:
                        raise ModelError(
                            f"groupe de cellules {name!r} non trié ou dupliqué")
                    for member in members:
                        if type(member) is not int or not (
                                1 <= member <= len(self.cells)):
                            raise ModelError(
                                f"groupe de cellules {name!r} : cellule "
                                f"{member!r} inexistante")
        if not isinstance(self.material_assignments, list):
            raise ModelError("material_assignments doit être une liste")
        previous = None
        owners = {}
        for item in self.material_assignments:
            if _coerce_material_assignment(item) != item:
                raise ModelError("affectation de matériau non canonique")
            if axisymmetric:
                _check_axisymmetric_poisson(
                    item.material.nu, f"du groupe {item.group!r}")
            if previous == item.group:
                raise ModelError(
                    f"affectation de matériau en double : {item.group!r}")
            if previous is not None and previous > item.group:
                raise ModelError("affectations de matériau non triées")
            previous = item.group
            for cell_id in self._material_cells(item.group):
                existing = owners.setdefault(cell_id, item)
                if existing.material != item.material:
                    raise ModelError(
                        f"cellule {cell_id} : affectation de matériau ambiguë "
                        f"entre les groupes {existing.group!r} et {item.group!r}")

        if not isinstance(self.pressures, list):
            raise ModelError("pressures doit être une liste")
        previous = None
        for item in self.pressures:
            if _coerce_pressure(item) != item:
                raise ModelError("pression non canonique")
            if previous == item.name:
                raise ModelError(f"nom de pression en double : {item.name!r}")
            if previous is not None and previous > item.name:
                raise ModelError("pressions non triées")
            previous = item.name
        if not isinstance(self.body_forces, list):
            raise ModelError("body_forces doit être une liste")
        previous = None
        for item in self.body_forces:
            if _coerce_body_force(item) != item:
                raise ModelError("force volumique non canonique")
            if previous == item.name:
                raise ModelError(
                    f"nom de force volumique en double : {item.name!r}")
            if previous is not None and previous > item.name:
                raise ModelError("forces volumiques non triées")
            previous = item.name
            if item.group is not None and item.group not in self.groups.cells:
                if (item.group in self.groups.nodes
                        or item.group in self.groups.edges):
                    raise ModelError(
                        f"force volumique {item.name!r} : groupe de cellules "
                        f"attendu pour {item.group!r}")
                known = ", ".join(sorted(self.groups.cells)) or "aucun"
                raise ModelError(
                    f"force volumique {item.name!r} : groupe inconnu "
                    f"{item.group!r} (groupes de cellules : {known})")
        if self.pressures or self.body_forces:
            additions = []
            if self.pressures:
                additions.extend(self._pressure_forces(node_map))
            exact_body = (
                self._body_force_contributions(node_map)
                if self.body_forces else None
            )
            self._check_force_candidate(additions, exact_body=exact_body)
        if self.thermal_load is not None:
            canonical = _coerce_thermal_load(
                self.thermal_load, len(self.nodes))
            if canonical != self.thermal_load:
                raise ModelError("chargement thermique non canonique")
        return self

    def add_node(self, x_m, y_m):
        """Ajoute un nœud et renvoie son identifiant 1-based."""
        if self.thermal_load is not None:
            raise ModelError(
                "impossible d'ajouter un nœud avec un chargement thermique "
                "persistant")
        node_id = len(self.nodes) + 1
        if node_id > MAX_NODES:
            raise ModelError(f"plus de {MAX_NODES} nœuds")
        x = _number(x_m, "x_m du nouveau nœud")
        y = _number(y_m, "y_m du nouveau nœud")
        if self.hypothesis == "axisymmetric" and x < 0.0:
            raise ModelError(
                "axisymétrie : le rayon r = x_m du nouveau nœud doit être "
                "supérieur ou égal à 0")
        self.nodes.append(Node(node_id, x, y))
        return node_id

    def add_triangle(self, n1, n2, n3):
        """Ajoute un triangle T3 à nœuds existants et renvoie son identifiant."""
        if self.quads:
            raise ModelError(
                "Q4 : add_triangle refusé (maillage mixte T3/Q4 non pris en "
                "charge)")
        element_id = len(self.triangles) + 1
        if element_id > MAX_ELEMENTS:
            raise ModelError(f"plus de {MAX_ELEMENTS} triangles")
        corners = []
        for name, value in (("n1", n1), ("n2", n2), ("n3", n3)):
            node_id = _integer(value, f"{name} du nouveau triangle", minimum=1)
            if node_id > len(self.nodes):
                raise ModelError(
                    f"{name} du nouveau triangle : nœud {node_id} inexistant")
            corners.append(node_id)
        if len(set(corners)) != 3:
            raise ModelError("nouveau triangle : sommets répétés")
        self.triangles.append(Triangle(element_id, *corners))
        return element_id

    def set_material(self, E_Pa, nu):
        material = _coerce_material(ElasticMaterial(E_Pa, nu))
        if self.hypothesis == "axisymmetric":
            _check_axisymmetric_poisson(material.nu, "global")
        self.material = material

    def _material_cells(self, group):
        dimension, members = self._find_group(group)
        if dimension != "cells":
            raise ModelError(
                f"matériau : groupe de cellules attendu pour {group!r} "
                f"(dimension : {dimension})")
        return members

    def resolved_cell_materials(self) -> dict[int, ElasticMaterial]:
        """Matériaux explicitement affectés, par numéro de cellule."""
        self.validate()
        materials = {cell_id: item.material
                     for item in self.material_assignments
                     for cell_id in self.groups.cells[item.group]}
        return dict(sorted(materials.items()))

    def _replace_material_assignments(self, assignments):
        candidate = copy(self)
        candidate.material_assignments = sorted(
            assignments, key=lambda item: item.group)
        candidate.validate()
        self.material_assignments = candidate.material_assignments

    def assign_material(self, group, E_Pa, nu) -> MaterialAssignment:
        self._material_cells(group)
        assignment = MaterialAssignment(
            group, _coerce_material(ElasticMaterial(E_Pa, nu)))
        assignments = [item for item in self.material_assignments
                       if item.group != group]
        self._replace_material_assignments([*assignments, assignment])
        return assignment

    def remove_material(self, group) -> MaterialAssignment:
        assignments = self.material_assignments.copy()
        for index, item in enumerate(assignments):
            if item.group == group:
                assignments.pop(index)
                self._replace_material_assignments(assignments)
                return item
        raise ModelError(f"affectation de matériau absente pour {group!r}")

    def set_hypothesis(self, hypothesis):
        _check_hypothesis(hypothesis)
        previous = getattr(self, "hypothesis", None)
        self.hypothesis = hypothesis
        if (hypothesis == "axisymmetric"
                and hasattr(self, "nodes") and hasattr(self, "pressures")):
            try:
                self.validate()
            except BaseException:
                if previous is None:
                    del self.hypothesis
                else:
                    self.hypothesis = previous
                raise
        return self

    def set_thickness(self, thickness_m):
        thickness = _number(thickness_m, "thickness_m")
        if not thickness > 0.0:
            raise ModelError("thickness_m doit être strictement positif")
        if self.pressures or self.body_forces:
            candidate = copy(self)
            candidate.thickness_m = thickness
            candidate.validate()
        self.thickness_m = thickness

    def fix(self, node, axis, value_m=0.0):
        """Fixe un DDL nodal (déplacement imposé en m)."""
        node_id = _integer(node, "nœud de contrainte", minimum=1)
        if node_id > len(self.nodes):
            raise ModelError(f"contrainte : nœud {node_id} inexistant")
        axis = _axis(axis, "axe de contrainte")
        value = _number(value_m, "value_m de contrainte")
        if (self.hypothesis == "axisymmetric" and axis == "x"
                and value != 0.0 and self.nodes[node_id - 1].x_m == 0.0):
            raise ModelError(
                f"axisymétrie : le déplacement radial x prescrit sur le "
                f"nœud d'axe {node_id} (r = 0) doit être nul")
        for item in self.constraints:
            if item.node == node_id and item.axis == axis:
                raise ModelError(
                    f"le DDL ({node_id}, {axis}) est déjà fixé")
        self.constraints.append(Constraint(node_id, axis, value))
        self.constraints.sort(
            key=lambda item: (item.node, AXIS_INDEX[item.axis]))

    def force(self, node, axis, value_N):
        """Ajoute une charge nodale en N (répétable, somme exacte plane)."""
        node_id = _integer(node, "nœud de charge", minimum=1)
        if node_id > len(self.nodes):
            raise ModelError(f"charge : nœud {node_id} inexistant")
        axis = _axis(axis, "axe de charge")
        value = _number(value_N, "value_N de charge")
        candidate = NodalForce(node_id, axis, value)
        self._check_fixed_additions([candidate])
        self.forces.append(candidate)

    def nodes_in_group(self, name):
        """Identifiants triés des nœuds d'un groupe (nœuds, arêtes ou cellules)."""
        if isinstance(name, str):
            if name in self.groups.nodes:
                return list(self.groups.nodes[name])
            if name in self.groups.edges:
                found = {node for edge in self.groups.edges[name]
                         for node in edge}
                return sorted(found)
            if name in self.groups.cells:
                found = set()
                for cell in self.groups.cells[name]:
                    found.update(self.cells[cell - 1].nodes)
                return sorted(found)
        known = ", ".join(sorted(
            set(self.groups.nodes) | set(self.groups.edges)
            | set(self.groups.cells))) or "aucun"
        raise ModelError(f"groupe inconnu {name!r} (groupes : {known})")

    def fix_group(self, name, axis, value_m=0.0):
        """Fixe un même DDL de tous les nœuds d'un groupe, tout ou rien."""
        node_ids = []
        for raw_node in self.nodes_in_group(name):
            node_id = _integer(raw_node, "nœud de contrainte", minimum=1)
            if node_id > len(self.nodes):
                raise ModelError(f"contrainte : nœud {node_id} inexistant")
            node_ids.append(node_id)
        axis = _axis(axis, "axe de contrainte")
        value = _number(value_m, "value_m de contrainte")
        if self.hypothesis == "axisymmetric" and axis == "x" and value != 0.0:
            for node_id in node_ids:
                if self.nodes[node_id - 1].x_m == 0.0:
                    raise ModelError(
                        f"axisymétrie : le déplacement radial x prescrit sur "
                        f"le nœud d'axe {node_id} (r = 0) doit être nul")
        fixed = {
            (item.node, item.axis) for item in self.constraints
            if isinstance(item, Constraint)
        }
        additions = []
        for node_id in node_ids:
            if (node_id, axis) in fixed:
                raise ModelError(
                    f"le DDL ({node_id}, {axis}) est déjà fixé")
            fixed.add((node_id, axis))
            additions.append(Constraint(node_id, axis, value))
        self.constraints.extend(additions)
        self.constraints.sort(
            key=lambda item: (item.node, AXIS_INDEX[item.axis]))

    def _group_names(self):
        return (set(self.groups.nodes) | set(self.groups.edges)
                | set(self.groups.cells))

    def _new_groups(self, *, nodes=None, edges=None, cells=None):
        def canonical(mapping):
            return {name: mapping[name] for name in sorted(mapping)}

        return Groups(
            nodes=canonical(self.groups.nodes if nodes is None else nodes),
            edges=canonical(self.groups.edges if edges is None else edges),
            cells=canonical(self.groups.cells if cells is None else cells),
        )

    def _find_group(self, name):
        if isinstance(name, str):
            for dimension in ("nodes", "edges", "cells"):
                mapping = getattr(self.groups, dimension)
                if name in mapping:
                    return dimension, mapping[name]
        known = ", ".join(sorted(self._group_names())) or "aucun"
        raise ModelError(f"groupe inconnu {name!r} (groupes : {known})")

    def _require_new_group_name(self, name):
        _group_name(name)
        if name in self._group_names():
            raise ModelError(f"nom de groupe {name!r} déjà utilisé")

    def _real_edges(self):
        edges = set()
        for cell in self.cells:
            nodes = cell.nodes
            for first, second in zip(nodes, nodes[1:] + nodes[:1]):
                edges.add((min(first, second), max(first, second)))
        return edges

    def _clean_node_members(self, name, members):
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe de nœuds {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe de nœuds {name!r} : vide")
        cleaned = []
        for member in members:
            node_id = _integer(
                member, f"membre du groupe {name!r}", minimum=1)
            if node_id > len(self.nodes):
                raise ModelError(
                    f"groupe de nœuds {name!r} : nœud {node_id} inexistant")
            cleaned.append(node_id)
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe de nœuds {name!r} : membre en double")
        return tuple(sorted(cleaned))

    def _clean_edge_members(self, name, members):
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe d'arêtes {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe d'arêtes {name!r} : vide")
        real_edges = self._real_edges()
        cleaned = []
        for member in members:
            if not isinstance(member, (list, tuple)) or len(member) != 2:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : paire de nœuds attendue")
            a = _integer(
                member[0], f"extrémité du groupe {name!r}", minimum=1)
            b = _integer(
                member[1], f"extrémité du groupe {name!r}", minimum=1)
            if a > len(self.nodes) or b > len(self.nodes):
                missing = a if a > len(self.nodes) else b
                raise ModelError(
                    f"groupe d'arêtes {name!r} : nœud {missing} inexistant")
            if a == b:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : boucle interdite ({a})")
            edge = (min(a, b), max(a, b))
            if edge not in real_edges:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : arête {edge} absente "
                    f"des {self.cell_noun}s")
            cleaned.append(edge)
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe d'arêtes {name!r} : arête en double")
        return tuple(sorted(cleaned))

    def _clean_cell_members(self, name, members):
        if not isinstance(members, (list, tuple)):
            raise ModelError(f"groupe de cellules {name!r} : liste attendue")
        if not members:
            raise ModelError(f"groupe de cellules {name!r} : vide")
        cleaned = []
        for member in members:
            cell = _integer(
                member, f"cellule du groupe {name!r}", minimum=1)
            if cell > len(self.cells):
                raise ModelError(
                    f"groupe de cellules {name!r} : cellule {cell} inexistante")
            cleaned.append(cell)
        if len(set(cleaned)) != len(cleaned):
            raise ModelError(f"groupe de cellules {name!r} : cellule en double")
        return tuple(sorted(cleaned))

    def add_node_group(self, name, nodes):
        """Crée un groupe de nœuds (nom unique toutes dimensions, atomique)."""
        self._require_new_group_name(name)
        members = self._clean_node_members(name, nodes)
        mapping = dict(self.groups.nodes)
        mapping[name] = members
        self.groups = self._new_groups(nodes=mapping)

    def add_edge_group(self, name, edges):
        """Crée un groupe d'arêtes réelles des cellules, atomique."""
        self._require_new_group_name(name)
        members = self._clean_edge_members(name, edges)
        mapping = dict(self.groups.edges)
        mapping[name] = members
        self.groups = self._new_groups(edges=mapping)

    def add_cell_group(self, name, cells):
        """Crée un groupe de cellules, atomique."""
        self._require_new_group_name(name)
        members = self._clean_cell_members(name, cells)
        mapping = dict(self.groups.cells)
        mapping[name] = members
        self.groups = self._new_groups(cells=mapping)

    def rename_group(self, old_name, new_name):
        """Renomme un groupe existant sans autoriser de collision."""
        dimension, _ = self._find_group(old_name)
        self._require_new_group_name(new_name)
        mapping = dict(getattr(self.groups, dimension))
        members = mapping.pop(old_name)
        mapping[new_name] = members
        groups = self._new_groups(**{dimension: mapping})
        if dimension == "edges" and any(
                item.group == old_name for item in self.pressures):
            candidate = copy(self)
            candidate.groups = groups
            candidate.pressures = [
                EdgePressure(item.name, new_name, item.pressure_Pa)
                if item.group == old_name else item for item in self.pressures]
            candidate.validate()
            self.pressures = candidate.pressures
        material_changed = dimension == "cells" and any(
            item.group == old_name for item in self.material_assignments)
        body_changed = dimension == "cells" and any(
            item.group == old_name for item in self.body_forces)
        if material_changed or body_changed:
            candidate = copy(self)
            candidate.groups = groups
            if material_changed:
                candidate.material_assignments = sorted(
                    (MaterialAssignment(new_name, item.material)
                     if item.group == old_name else item
                     for item in self.material_assignments),
                    key=lambda item: item.group)
            if body_changed:
                candidate.body_forces = sorted(
                    (BodyForce(item.name,
                               new_name if item.group == old_name else item.group,
                               item.fx_N_m3, item.fy_N_m3)
                     for item in self.body_forces),
                    key=lambda item: item.name)
            candidate.validate()
            if material_changed:
                self.material_assignments = candidate.material_assignments
            if body_changed:
                self.body_forces = candidate.body_forces
        self.groups = groups

    def remove_group(self, name):
        """Supprime un groupe existant, en refusant son absence."""
        dimension, _ = self._find_group(name)
        if any(item.group == name for item in self.material_assignments):
            raise ModelError(
                f"groupe de cellules {name!r} utilisé par une affectation de matériau")
        for item in self.pressures:
            if item.group == name:
                raise ModelError(
                    f"groupe {name!r} utilisé par la pression {item.name!r}")
        for item in self.body_forces:
            if item.group == name:
                raise ModelError(
                    f"groupe {name!r} utilisé par la force volumique "
                    f"{item.name!r}")
        mapping = dict(getattr(self.groups, dimension))
        del mapping[name]
        self.groups = self._new_groups(**{dimension: mapping})

    def _replace_pressures(self, pressures):
        candidate = copy(self)
        candidate.pressures = sorted(pressures, key=lambda item: item.name)
        candidate.validate()
        self.pressures = candidate.pressures

    def add_pressure(self, name, group, pressure_Pa, *, unit="Pa"):
        """Ajoute une pression persistante dont le nom est unique."""
        _pressure_unit(unit)
        item = _coerce_pressure(EdgePressure(name, group, pressure_Pa))
        self._replace_pressures([*self.pressures, item])
        return item

    def _pressure_index(self, name):
        _pressure_name(name)
        for index, item in enumerate(self.pressures):
            if item.name == name:
                return index
        raise ModelError(f"pression {name!r} absente")

    def set_pressure(self, name, pressure_Pa, *, group=None, unit="Pa"):
        """Modifie la valeur et éventuellement le groupe d'une pression."""
        _pressure_unit(unit)
        index = self._pressure_index(name)
        if group is None:
            group = self.pressures[index].group
        item = _coerce_pressure(EdgePressure(name, group, pressure_Pa))
        pressures = self.pressures.copy()
        pressures[index] = item
        self._replace_pressures(pressures)
        return item

    def remove_pressure(self, name):
        """Retire une pression en vérifiant la somme des charges restantes."""
        index = self._pressure_index(name)
        pressures = self.pressures.copy()
        item = pressures.pop(index)
        self._replace_pressures(pressures)
        return item

    def _replace_body_forces(self, body_forces):
        candidate = copy(self)
        candidate.body_forces = sorted(body_forces, key=lambda item: item.name)
        candidate.validate()
        self.body_forces = candidate.body_forces

    def add_body_force(self, name, fx_N_m3, fy_N_m3, *, group=None):
        """Ajoute une densité de force volumique persistante (N/m³)."""
        item = _coerce_body_force(BodyForce(name, group, fx_N_m3, fy_N_m3))
        self._replace_body_forces([*self.body_forces, item])
        return item

    def _body_force_index(self, name):
        _body_force_name(name)
        for index, item in enumerate(self.body_forces):
            if item.name == name:
                return index
        raise ModelError(f"force volumique {name!r} absente")

    def set_body_force(self, name, fx_N_m3, fy_N_m3, *, group=None):
        """Modifie une force volumique ; group=None conserve le groupe courant."""
        index = self._body_force_index(name)
        if group is None:
            group = self.body_forces[index].group
        item = _coerce_body_force(BodyForce(name, group, fx_N_m3, fy_N_m3))
        body_forces = self.body_forces.copy()
        body_forces[index] = item
        self._replace_body_forces(body_forces)
        return item

    def remove_body_force(self, name):
        """Retire une force volumique persistante par son nom."""
        index = self._body_force_index(name)
        body_forces = self.body_forces.copy()
        item = body_forces.pop(index)
        self._replace_body_forces(body_forces)
        return item

    def set_thermal_load(self, alpha_per_K, reference_temperature_K,
                         temperatures):
        """Définit atomiquement un chargement thermoélastique global.

        `temperatures` accepte un scalaire uniforme, un mapping
        `{nœud: T_K}` couvrant exactement `1..N` ou une séquence de `N`
        températures (ou de couples `(nœud, T_K)`).
        """
        rows = _thermal_rows(temperatures, len(self.nodes))
        load = _coerce_thermal_load(
            ThermalLoad(alpha_per_K, reference_temperature_K, rows),
            len(self.nodes))
        candidate = copy(self)
        candidate.thermal_load = load
        candidate.validate()
        self.thermal_load = candidate.thermal_load
        return load

    def clear_thermal_load(self):
        """Retire le chargement thermique persistant et renvoie l'ancien."""
        previous = self.thermal_load
        self.thermal_load = None
        return previous

    def add_gravity(self, name, density_kg_m3, *, gx_m_s2=0.0,
                    gy_m_s2=-9.81, group=None):
        """Ajoute une gravité comme force volumique (fx = rho*gx, fy = rho*gy)."""
        density = _number(density_kg_m3, "density_kg_m3")
        if not density > 0.0:
            raise ModelError("density_kg_m3 doit être strictement positive")
        gx = _number(gx_m_s2, "gx_m_s2")
        gy = _number(gy_m_s2, "gy_m_s2")
        fx = _scaled_gravity_component(
            density, gx, "fx = density_kg_m3 * gx_m_s2")
        fy = _scaled_gravity_component(
            density, gy, "fy = density_kg_m3 * gy_m_s2")
        return self.add_body_force(name, fx, fy, group=group)

    def _pressure_owners(self):
        owners = {}
        for cell in self.cells:
            nodes = cell.nodes
            count = len(nodes)
            for k in range(count):
                u, v = nodes[k], nodes[(k + 1) % count]
                # Cellule convexe : tout autre sommet indique l'intérieur.
                opp = nodes[(k + 2) % count]
                key = (u, v) if u < v else (v, u)
                owners.setdefault(key, []).append((cell.id, opp))
        return owners

    def _pressure_forces(self, node_map):
        owners = self._pressure_owners()
        forces = []
        for item in self.pressures:
            forces.extend(self._pressure_forces_for_group(
                item.group, item.pressure_Pa, self.thickness_m, node_map, owners))
        return forces

    def _body_force_contributions(self, node_map):
        contributions = {}
        for item in self.body_forces:
            if item.group is None:
                cell_ids = range(1, len(self.triangles) + 1)
            else:
                cell_ids = self.groups.cells[item.group]
            fx = Fraction(item.fx_N_m3)
            fy = Fraction(item.fy_N_m3)
            thickness = Fraction(self.thickness_m)
            for cell_id in cell_ids:
                triangle = self.triangles[cell_id - 1]
                a, b, c = triangle.nodes
                ax, ay = map(Fraction, node_map[a])
                bx, by = map(Fraction, node_map[b])
                cx, cy = map(Fraction, node_map[c])
                cross = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
                area = abs(cross) / 2
                volume = area * thickness
                share_x = volume * fx / 3
                share_y = volume * fy / 3
                for node_id in (a, b, c):
                    for axis, share in (("x", share_x), ("y", share_y)):
                        key = (node_id, axis)
                        contributions[key] = (
                            contributions.get(key, Fraction(0)) + share
                        )
        return contributions

    def _combine_exact_forces(self, base_forces, exact_body):
        totals = {}
        for item in base_forces:
            key = (item.node, item.axis)
            totals[key] = totals.get(key, Fraction(0)) + Fraction(item.value_N)
        for key, share in exact_body.items():
            totals[key] = totals.get(key, Fraction(0)) + share
        combined = []
        for (node_id, axis), raw in sorted(totals.items()):
            if raw == 0:
                continue
            label = f"somme des charges au DDL ({node_id}, {axis})"
            try:
                number = float(raw)
            except OverflowError:
                raise ModelError(f"{label} : débordement f64") from None
            if not math.isfinite(number):
                raise ModelError(f"{label} : débordement f64")
            if number == 0.0 or abs(number) < MIN_NORMAL:
                raise ModelError(f"{label} : sous-flux f64")
            combined.append(NodalForce(node_id, axis, number))
        return combined

    def resolved_forces(self) -> list[NodalForce]:
        """Renvoie les forces fixes, des pressions puis volumiques courantes."""
        self.validate()
        forces = list(self.forces)
        if not (self.pressures or self.body_forces):
            return forces
        positions = {n.id: (n.x_m, n.y_m) for n in self.nodes}
        if self.pressures:
            forces.extend(self._pressure_forces(positions))
        if self.body_forces:
            exact_body = self._body_force_contributions(positions)
            return self._combine_exact_forces(forces, exact_body)
        return forces

    def pressure_group(self, name, pressure_Pa, *, unit="Pa"):
        """Applique une pression uniforme positive vers l'intérieur du bord."""
        _pressure_unit(unit)
        pressure = _number(pressure_Pa, "pression pressure_Pa")
        if self.hypothesis == "axisymmetric":
            raise ModelError(
                "axisymétrie : pressure_group n'est pas supporté "
                "(intégrale surfacique 2*pi*r indisponible)")
        self.validate()
        positions = {n.id: (n.x_m, n.y_m) for n in self.nodes}
        additions = self._pressure_forces_for_group(
            name, pressure, self.thickness_m, positions, self._pressure_owners())
        self._check_fixed_additions(additions)
        self.forces.extend(additions)
        return list(additions)

    def _pressure_forces_for_group(self, name, pressure_Pa, thickness_m,
                                   node_map, owners):
        if not isinstance(name, str) or name not in self.groups.edges:
            if isinstance(name, str) and (
                    name in self.groups.nodes or name in self.groups.cells):
                raise ModelError(
                    f"pressure_group exige un groupe d'arêtes ; "
                    f"{name!r} n'en est pas un")
            known = ", ".join(sorted(self._group_names())) or "aucun"
            raise ModelError(
                f"groupe inconnu {name!r} (groupes : {known})")

        edges = self.groups.edges[name]
        if not edges:
            raise ModelError(f"groupe d'arêtes {name!r} vide")
        seen = set()
        for u, v in edges:
            key = (u, v) if u < v else (v, u)
            if key in seen:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : arête {key} en double")
            seen.add(key)

        half_pt = Fraction(pressure_Pa) * Fraction(thickness_m) / 2
        contributions = {}
        for u, v in edges:
            key = (u, v) if u < v else (v, u)
            adjacent = owners.get(key, ())
            if not adjacent:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : arête {key} absente des "
                    f"{self.cell_noun}s")
            if len(adjacent) > 1:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : arête interne {key} partagée "
                    f"par {len(adjacent)} {self.cell_noun}s "
                    "(pression réservée aux arêtes extérieures)")

            cell_id, opp_id = adjacent[0]
            x, y = map(Fraction, node_map[u])
            end_x, end_y = map(Fraction, node_map[v])
            opp_x, opp_y = map(Fraction, node_map[opp_id])
            dx, dy = end_x - x, end_y - y
            vx, vy = opp_x - x, opp_y - y
            cross = dx * vy - dy * vx
            if cross == 0:
                raise ModelError(
                    f"{self.cell_noun} {cell_id} dégénéré sur l'arête {key}")
            # La normale de longueur égale à l'arête pointe vers le sommet opposé.
            sign = 1 if cross > 0 else -1
            nx_len, ny_len = sign * (-dy), sign * dx
            fx, fy = half_pt * nx_len, half_pt * ny_len
            for node_id in (u, v):
                for axis, force in (("x", fx), ("y", fy)):
                    dof = (node_id, axis)
                    contributions[dof] = contributions.get(dof, 0) + force

        additions = []
        for (node_id, axis), raw in sorted(contributions.items()):
            if raw == 0:
                continue
            label = f"pression du groupe {name!r} au DDL ({node_id}, {axis})"
            try:
                number = float(raw)
            except OverflowError:
                raise ModelError(f"{label} : débordement f64") from None
            if not math.isfinite(number):
                raise ModelError(f"{label} : débordement f64")
            if number == 0.0 or abs(number) < MIN_NORMAL:
                raise ModelError(f"{label} : sous-flux f64")
            additions.append(NodalForce(node_id, axis, number))
        return additions

    def _check_fixed_additions(self, additions):
        self._check_force_candidate(additions)
        if self.pressures or self.body_forces:
            positions = {n.id: (n.x_m, n.y_m) for n in self.nodes}
            persistent = []
            if self.pressures:
                persistent.extend(self._pressure_forces(positions))
            exact_body = (
                self._body_force_contributions(positions)
                if self.body_forces else None
            )
            self._check_force_candidate(
                additions + persistent, exact_body=exact_body)

    def _check_force_candidate(self, additions, *, exact_body=None):
        combined = list(self.forces) + list(additions)
        sums = {}
        for item in combined:
            if not isinstance(item, NodalForce):
                raise ModelError("charge invalide")
            if type(item.node) is not int or not (
                    1 <= item.node <= len(self.nodes)):
                raise ModelError(
                    f"charge : nœud {item.node!r} inexistant ou non entier")
            _axis(item.axis, "axe de charge")
            value = _number(item.value_N, "value_N de charge")
            if value != item.value_N:
                raise ModelError("valeur de charge non canonique")
            sums.setdefault((item.node, item.axis), []).append(value)
        if exact_body is not None:
            all_keys = set(sums) | set(exact_body)
            for key in sorted(all_keys):
                raw = sum(
                    (Fraction(v) for v in sums.get(key, ())),
                    exact_body.get(key, Fraction(0)),
                )
                if raw == 0:
                    continue
                node, axis = key
                try:
                    total = float(raw)
                except OverflowError:
                    raise ModelError(
                        f"somme des charges en ({node}, {axis}) : débordement"
                    ) from None
                if not math.isfinite(total):
                    raise ModelError(
                        f"somme des charges en ({node}, {axis}) non finie")
                if total == 0.0 or abs(total) < MIN_NORMAL:
                    raise ModelError(
                        f"somme des charges en ({node}, {axis}) : sous-flux f64")
            return
        for (node, axis), values in sums.items():
            try:
                try:
                    total = math.fsum(values)
                except OverflowError:
                    total = _exact_sum(values)
            except OverflowError:
                raise ModelError(
                    f"somme des charges en ({node}, {axis}) : débordement"
                ) from None
            if not math.isfinite(total):
                raise ModelError(
                    f"somme des charges en ({node}, {axis}) non finie")

    def _edge_traction_forces(self, name, axis, value):
        edges = self.groups.edges[name]
        positions = {node.id: (node.x_m, node.y_m) for node in self.nodes}
        lengths = []
        for a, b in edges:
            if a not in positions or b not in positions:
                raise ModelError(
                    f"groupe d'arêtes {name!r} : extrémité inexistante")
            ax, ay = positions[a]
            bx, by = positions[b]
            dx = bx - ax
            dy = by - ay
            if not (math.isfinite(dx) and math.isfinite(dy)):
                raise ModelError(
                    f"groupe d'arêtes {name!r} : arête ({a}, {b}) non finie")
            length = math.hypot(dx, dy)
            if not math.isfinite(length):
                raise ModelError(
                    f"groupe d'arêtes {name!r} : longueur non finie")
            lengths.append(length)
        total_exact = sum(
            (Fraction(length) for length in lengths), Fraction(0))
        try:
            total_float = float(total_exact)
        except OverflowError:
            raise ModelError(
                f"groupe d'arêtes {name!r} : longueur totale en débordement"
            ) from None
        if not math.isfinite(total_float) or total_float <= 0.0:
            raise ModelError(
                f"groupe d'arêtes {name!r} : longueur totale strictement "
                "positive requise")
        value_fraction = Fraction(value)
        contributions = {}
        for (a, b), length in zip(edges, lengths):
            share = value_fraction * Fraction(length) / (2 * total_exact)
            contributions[a] = contributions.get(a, Fraction(0)) + share
            contributions[b] = contributions.get(b, Fraction(0)) + share
        additions = []
        for node_id in sorted(contributions):
            raw = contributions[node_id]
            if raw == 0:
                number = 0.0
            else:
                try:
                    number = float(raw)
                except OverflowError:
                    raise ModelError(
                        f"charge de bord au nœud {node_id} : débordement"
                    ) from None
                if not math.isfinite(number):
                    raise ModelError(
                        f"charge de bord au nœud {node_id} : débordement")
                if number == 0.0 or abs(number) < MIN_NORMAL:
                    raise ModelError(
                        f"charge de bord au nœud {node_id} : sous-flux f64")
            additions.append(NodalForce(node_id, axis, number))
        return additions

    def force_group(self, name, axis, value_N, *, mode="per_node"):
        """Applique une charge à un groupe, strictement tout ou rien.

        Modes : `per_node` (même valeur à chaque nœud unique), `total_uniform`
        (résultante répartie à parts égales) ou `edge_traction` (bord d'arêtes,
        poids proportionnels aux longueurs, charge consistante T3).
        """
        if not isinstance(mode, str) or mode not in FORCE_GROUP_MODES:
            raise ModelError(
                f"mode de répartition invalide : {mode!r} "
                "(attendu : per_node, total_uniform ou edge_traction)")
        axis = _axis(axis, "axe de charge")
        value = _number(value_N, "value_N de charge")
        if mode == "edge_traction" and self.hypothesis == "axisymmetric":
            raise ModelError(
                "axisymétrie : le mode edge_traction n'est pas supporté "
                "(intégrale de bord 2*pi*r indisponible)")
        if mode == "edge_traction":
            if not isinstance(name, str) or name not in self.groups.edges:
                if isinstance(name, str) and (
                        name in self.groups.nodes
                        or name in self.groups.cells):
                    raise ModelError(
                        f"le mode edge_traction exige un groupe d'arêtes ; "
                        f"{name!r} n'en est pas un")
                known = ", ".join(sorted(self._group_names())) or "aucun"
                raise ModelError(
                    f"groupe inconnu {name!r} (groupes : {known})")
            additions = self._edge_traction_forces(name, axis, value)
        else:
            node_ids = self.nodes_in_group(name)
            if not node_ids:
                raise ModelError(f"groupe {name!r} sans nœud unique")
            if mode == "per_node":
                additions = [
                    NodalForce(node_id, axis, value)
                    for node_id in node_ids
                ]
            else:
                count = len(node_ids)
                if value == 0.0:
                    share = 0.0
                else:
                    share = value / count
                    if not math.isfinite(share):
                        raise ModelError(
                            f"répartition de la charge : débordement "
                            f"(groupe {name!r})")
                    if share == 0.0 or abs(share) < MIN_NORMAL:
                        raise ModelError(
                            f"répartition de la charge : sous-flux f64 "
                            f"(groupe {name!r})")
                additions = [
                    NodalForce(node_id, axis, share)
                    for node_id in node_ids
                ]
        self._check_fixed_additions(additions)
        self.forces.extend(additions)

    def remove_fix(self, node, axis):
        """Retire une contrainte existante, en refusant son absence."""
        node_id = _integer(node, "nœud de contrainte", minimum=1)
        if node_id > len(self.nodes):
            raise ModelError(f"contrainte : nœud {node_id} inexistant")
        axis = _axis(axis, "axe de contrainte")
        for index, item in enumerate(self.constraints):
            if item.node == node_id and item.axis == axis:
                del self.constraints[index]
                return
        raise ModelError(f"contrainte ({node_id}, {axis}) absente")

    def clear_group_fixes(self, name, axis=None):
        """Retire les contraintes des nœuds d'un groupe, renvoie le compte."""
        node_ids = set(self.nodes_in_group(name))
        if axis is not None:
            axis = _axis(axis, "axe de contrainte")
        kept = []
        removed = 0
        for item in self.constraints:
            if item.node in node_ids and (axis is None or item.axis == axis):
                removed += 1
            else:
                kept.append(item)
        self.constraints = kept
        return removed

    def remove_force(self, index):
        """Retire la charge d'index donné (0-based) dans self.forces."""
        position = _integer(index, "index de charge", minimum=0)
        if position >= len(self.forces):
            raise ModelError(
                f"index de charge hors limites : {position} "
                f"(charges : {len(self.forces)})")
        del self.forces[position]

    def clear_node_forces(self, node, axis=None):
        """Retire les charges d'un nœud, renvoie le nombre supprimé."""
        node_id = _integer(node, "nœud de charge", minimum=1)
        if node_id > len(self.nodes):
            raise ModelError(f"charge : nœud {node_id} inexistant")
        if axis is not None:
            axis = _axis(axis, "axe de charge")
        kept = []
        removed = 0
        for item in self.forces:
            if item.node == node_id and (axis is None or item.axis == axis):
                removed += 1
            else:
                kept.append(item)
        self.forces = kept
        return removed

    def clear_group_forces(self, name, axis=None):
        """Retire les charges des nœuds d'un groupe, renvoie le compte."""
        node_ids = set(self.nodes_in_group(name))
        if axis is not None:
            axis = _axis(axis, "axe de charge")
        kept = []
        removed = 0
        for item in self.forces:
            if item.node in node_ids and (axis is None or item.axis == axis):
                removed += 1
            else:
                kept.append(item)
        self.forces = kept
        return removed

    def check_interface_conformity(self):
        """Signale les contacts sans liaison, sans modifier le modèle."""
        from .conformity import check_interface_conformity

        return check_interface_conformity(self)

    def write_conformity_svg(self, path, *, title=None):
        """Écrit le diagnostic graphique et renvoie les écarts détectés."""
        from .conformity_svg import write_conformity_svg

        return write_conformity_svg(self, path, title=title)

    def validate_ready_for_solve(self):
        """Vérifie les appuis, les articulations et les superpositions.

        Vérifie les deux translations et la rotation de chaque composante.
        Détecte aussi par calcul rationnel exact les mécanismes certains des
        sous-assemblages reliés par un seul nœud, en chaîne ou en arbre.
        Supposer les blocs biconnexes rigides évite tout faux refus mais
        laisse à `plane` les mécanismes internes aux blocs cycliques (tel un
        quadrilatère articulé autour d'un trou) et le conditionnement numérique.

        Enfin, refuse toute intersection d'aire positive entre cellules par
        calcul rationnel exact sur les coordonnées SI stockées. Les contacts
        d'aire nulle restent admis par ce contrôle.
        """
        self.validate()
        if self.hypothesis == "axisymmetric":
            _check_axisymmetric_component_supports(
                self.nodes, self.triangles, self.constraints)
            _check_cell_overlaps(self.nodes, self.triangles)
            return self
        blocked = {(item.node, item.axis) for item in self.constraints}
        count = len(blocked)
        if count < 3:
            raise ModelError(
                f"modèle non prêt pour le calcul : au moins 3 DDL bloqués "
                f"sont requis pour empêcher les modes rigides en 2D "
                f"({count} trouvé(s))")
        axes = {axis for _, axis in blocked}
        missing = [axis for axis in AXES if axis not in axes]
        if missing:
            labels = {"x": "translation x", "y": "translation y"}
            details = ", ".join(
                f"axe {axis} ({labels[axis]})" for axis in missing)
            raise ModelError(
                f"modèle non prêt pour le calcul : aucun blocage sur "
                f"{details} ; un mode rigide reste libre")
        _check_component_supports(self.nodes, self.cells, self.constraints)
        _check_articulation_mechanisms(self.nodes, self.cells, self.constraints)
        _check_cell_overlaps(self.nodes, self.cells)
        return self

    def to_dict(self):
        self.validate()
        data = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "units": dict(UNITS),
            "nodes": [
                {"id": node.id, "x_m": node.x_m, "y_m": node.y_m}
                for node in self.nodes
            ],
            "triangles": [
                {"id": triangle.id, "nodes": list(triangle.nodes)}
                for triangle in self.triangles
            ],
            "material": {
                "E_Pa": self.material.E_Pa,
                "nu": self.material.nu,
            },
            "thickness_m": self.thickness_m,
            "constraints": [
                {"node": item.node, "axis": item.axis,
                 "value_m": item.value_m}
                for item in self.constraints
            ],
            "forces": [
                {"node": item.node, "axis": item.axis,
                 "value_N": item.value_N}
                for item in self.forces
            ],
            "groups": {
                "nodes": {name: list(members)
                          for name, members in self.groups.nodes.items()},
                "edges": {name: [list(edge) for edge in members]
                          for name, members in self.groups.edges.items()},
                "cells": {name: list(members)
                          for name, members in self.groups.cells.items()},
            },
        }
        if self.quads:
            return self._quad_dict(data)
        explicit_hypothesis = self.hypothesis != DEFAULT_HYPOTHESIS
        thermal = self.thermal_load is not None
        if (self.pressures or self.material_assignments or explicit_hypothesis
                or self.body_forces or thermal):
            data["version"] = PRESSURE_FORMAT_VERSION
            data["pressures"] = [
                {"name": p.name, "group": p.group, "pressure_Pa": p.pressure_Pa}
                for p in self.pressures]
        if (self.material_assignments or explicit_hypothesis
                or self.body_forces or thermal):
            data["version"] = MATERIAL_FORMAT_VERSION
            data["material_assignments"] = [
                {"group": a.group, "E_Pa": a.material.E_Pa, "nu": a.material.nu}
                for a in self.material_assignments]
        if explicit_hypothesis or self.body_forces or thermal:
            data["version"] = HYPOTHESIS_FORMAT_VERSION
            data["hypothesis"] = self.hypothesis
        if self.body_forces or thermal:
            data["version"] = BODY_FORCE_FORMAT_VERSION
            data["body_forces"] = [
                {"name": b.name, "group": b.group,
                 "fx_N_m3": b.fx_N_m3, "fy_N_m3": b.fy_N_m3}
                for b in self.body_forces]
        if thermal:
            data["version"] = THERMAL_FORMAT_VERSION
            load = self.thermal_load
            data["thermal_load"] = {
                "alpha_per_K": load.alpha_per_K,
                "reference_temperature_K": load.reference_temperature_K,
                "nodal_temperatures_K": [
                    [node_id, temperature]
                    for node_id, temperature in load.nodal_temperatures_K
                ],
            }
        return data

    def _quad_dict(self, data):
        """Version 7 : `quads` à la place de `triangles`, pressions et
        hypothèse toujours écrites. Les autres extensions sont refusées en Q4.
        """
        result = {}
        for key, value in data.items():
            if key == "triangles":
                result["quads"] = [
                    {"id": quad.id, "nodes": list(quad.nodes)}
                    for quad in self.quads]
            else:
                result[key] = value
        result["version"] = QUAD_FORMAT_VERSION
        result["pressures"] = [
            {"name": p.name, "group": p.group, "pressure_Pa": p.pressure_Pa}
            for p in self.pressures]
        result["hypothesis"] = self.hypothesis
        return result

    def to_json(self):
        return json.dumps(
            self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n"

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ModelError("le modèle JSON doit être un objet")
        version = data.get("version")
        if (isinstance(version, bool) or not isinstance(version, int)
                or version not in (FORMAT_VERSION, PRESSURE_FORMAT_VERSION,
                                   MATERIAL_FORMAT_VERSION, HYPOTHESIS_FORMAT_VERSION,
                                   BODY_FORCE_FORMAT_VERSION,
                                   THERMAL_FORMAT_VERSION,
                                   QUAD_FORMAT_VERSION)):
            raise ModelError(
                "version de modèle non prise en charge : "
                f"{_safe_identifier(version)} "
                "(attendu 1, 2, 3, 4, 5, 6 ou 7)")
        keys = set(data)
        quad_mesh = version == QUAD_FORMAT_VERSION
        # Niveau des extensions cumulatives 1 à 6 ; la v7 n'en a que deux.
        level = FORMAT_VERSION if quad_mesh else version
        expected = _TOP_KEYS
        if quad_mesh:
            expected = (expected - {"triangles"}) | {
                "quads", "pressures", "hypothesis"}
        if level >= PRESSURE_FORMAT_VERSION:
            expected = expected | {"pressures"}
        if level >= MATERIAL_FORMAT_VERSION:
            expected = expected | {"material_assignments"}
        if level >= HYPOTHESIS_FORMAT_VERSION:
            expected = expected | {"hypothesis"}
        if level >= BODY_FORCE_FORMAT_VERSION:
            expected = expected | {"body_forces"}
        if level >= THERMAL_FORMAT_VERSION:
            expected = expected | {"thermal_load"}
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(map(_safe_identifier, keys - expected))
            details = []
            if missing:
                details.append("champs manquants : " + ", ".join(missing))
            if extra:
                details.append("champs inconnus : " + ", ".join(extra))
            raise ModelError("; ".join(details))
        if data["format"] != FORMAT_NAME:
            raise ModelError(
                f"format de modèle invalide : {data['format']!r} "
                f"(attendu {FORMAT_NAME!r})")
        if not isinstance(data["units"], dict) or data["units"] != UNITS:
            raise ModelError(
                "unités du modèle invalides : le modèle doit être en SI "
                "(m, N, Pa)")
        if not isinstance(data["nodes"], list):
            raise ModelError("nodes doit être une liste")
        nodes = []
        for index, entry in enumerate(data["nodes"]):
            if not isinstance(entry, dict) or set(entry) != {
                    "id", "x_m", "y_m"}:
                raise ModelError(
                    f"nœud {index} : clés attendues id, x_m, y_m")
            id_value = _integer(entry["id"], f"id du nœud {index}", minimum=1)
            nodes.append(Node(
                id_value,
                _number(entry["x_m"], f"x_m du nœud {index}"),
                _number(entry["y_m"], f"y_m du nœud {index}"),
            ))
        raw_triangles = [] if quad_mesh else data["triangles"]
        if not isinstance(raw_triangles, list):
            raise ModelError("triangles doit être une liste")
        quads = []
        if quad_mesh:
            if not isinstance(data["quads"], list) or not data["quads"]:
                raise ModelError("quads doit être une liste non vide")
            for index, entry in enumerate(data["quads"]):
                if not isinstance(entry, dict) or set(entry) != {"id", "nodes"}:
                    raise ModelError(
                        f"quadrangle {index} : clés attendues id, nodes")
                id_value = _integer(
                    entry["id"], f"id du quadrangle {index}", minimum=1)
                corners = entry["nodes"]
                if not isinstance(corners, list) or len(corners) != 4:
                    raise ModelError(
                        f"quadrangle {index} : quatre nœuds attendus")
                quads.append(Quad(id_value, *[
                    _integer(node, f"sommet du quadrangle {index}", minimum=1)
                    for node in corners]))
        triangles = []
        for index, entry in enumerate(raw_triangles):
            if not isinstance(entry, dict) or set(entry) != {"id", "nodes"}:
                raise ModelError(
                    f"triangle {index} : clés attendues id, nodes")
            id_value = _integer(entry["id"], f"id du triangle {index}",
                                minimum=1)
            corners = entry["nodes"]
            if not isinstance(corners, list) or len(corners) != 3:
                raise ModelError(
                    f"triangle {index} : trois nœuds attendus")
            cleaned = [
                _integer(node, f"sommet du triangle {index}", minimum=1)
                for node in corners
            ]
            triangles.append(Triangle(id_value, *cleaned))
        material_entry = data["material"]
        if not isinstance(material_entry, dict) or set(material_entry) != {
                "E_Pa", "nu"}:
            raise ModelError("material : clés attendues E_Pa, nu")
        material = ElasticMaterial(
            _number(material_entry["E_Pa"], "material.E_Pa"),
            _number(material_entry["nu"], "material.nu"),
        )
        thickness = _number(data["thickness_m"], "thickness_m")
        if not isinstance(data["constraints"], list):
            raise ModelError("constraints doit être une liste")
        constraints = []
        for index, entry in enumerate(data["constraints"]):
            if not isinstance(entry, dict) or set(entry) != {
                    "node", "axis", "value_m"}:
                raise ModelError(
                    f"contrainte {index} : clés attendues node, axis, value_m")
            constraints.append(Constraint(
                _integer(entry["node"], f"nœud de contrainte {index}",
                         minimum=1),
                _axis(entry["axis"], f"axe de contrainte {index}"),
                _number(entry["value_m"], f"value_m de contrainte {index}"),
            ))
        if not isinstance(data["forces"], list):
            raise ModelError("forces doit être une liste")
        forces = []
        for index, entry in enumerate(data["forces"]):
            if not isinstance(entry, dict) or set(entry) != {
                    "node", "axis", "value_N"}:
                raise ModelError(
                    f"charge {index} : clés attendues node, axis, value_N")
            forces.append(NodalForce(
                _integer(entry["node"], f"nœud de charge {index}", minimum=1),
                _axis(entry["axis"], f"axe de charge {index}"),
                _number(entry["value_N"], f"value_N de charge {index}"),
            ))
        pressures = ()
        if quad_mesh or level >= PRESSURE_FORMAT_VERSION:
            if not isinstance(data["pressures"], list):
                raise ModelError("pressures doit être une liste")
            pressures = []
            for index, entry in enumerate(data["pressures"]):
                if not isinstance(entry, dict) or set(entry) != {
                        "name", "group", "pressure_Pa"}:
                    raise ModelError(
                        f"pression {index} : clés attendues name, group, pressure_Pa")
                pressures.append(EdgePressure(
                    entry["name"], entry["group"], entry["pressure_Pa"]))
        assignments = []
        if level >= MATERIAL_FORMAT_VERSION:
            if not isinstance(data["material_assignments"], list):
                raise ModelError("material_assignments doit être une liste")
            for index, entry in enumerate(data["material_assignments"]):
                if not isinstance(entry, dict) or set(entry) != {
                        "group", "E_Pa", "nu"}:
                    raise ModelError(
                        f"affectation {index} : clés attendues group, E_Pa, nu")
                assignments.append(MaterialAssignment(
                    entry["group"], ElasticMaterial(entry["E_Pa"], entry["nu"])))
        body_forces = []
        if level >= BODY_FORCE_FORMAT_VERSION:
            if not isinstance(data["body_forces"], list):
                raise ModelError("body_forces doit être une liste")
            for index, entry in enumerate(data["body_forces"]):
                if not isinstance(entry, dict) or set(entry) != {
                        "name", "group", "fx_N_m3", "fy_N_m3"}:
                    raise ModelError(
                        f"force volumique {index} : clés attendues name, group, "
                        "fx_N_m3, fy_N_m3")
                body_forces.append(BodyForce(
                    entry["name"], entry["group"],
                    entry["fx_N_m3"], entry["fy_N_m3"]))
        thermal_load = None
        if level >= THERMAL_FORMAT_VERSION:
            entry = data["thermal_load"]
            if not isinstance(entry, dict) or set(entry) != {
                    "alpha_per_K", "reference_temperature_K",
                    "nodal_temperatures_K"}:
                raise ModelError(
                    "thermal_load : clés attendues alpha_per_K, "
                    "reference_temperature_K, nodal_temperatures_K")
            rows = entry["nodal_temperatures_K"]
            if not isinstance(rows, list):
                raise ModelError(
                    "thermal_load.nodal_temperatures_K doit être une liste")
            pairs = []
            for index, row in enumerate(rows):
                if not isinstance(row, list) or len(row) != 2:
                    raise ModelError(
                        f"température nodale {index} : paire [nœud, T_K] "
                        "attendue")
                pairs.append((row[0], row[1]))
            thermal_load = _coerce_thermal_load(
                ThermalLoad(entry["alpha_per_K"],
                            entry["reference_temperature_K"], tuple(pairs)),
                len(nodes))
        groups_entry = data["groups"]
        if not isinstance(groups_entry, dict) or set(groups_entry) != {
                "nodes", "edges", "cells"}:
            raise ModelError(
                "groups : clés attendues nodes, edges, cells")
        for dimension in ("nodes", "edges", "cells"):
            if not isinstance(groups_entry[dimension], dict):
                raise ModelError(f"groups.{dimension} doit être un objet")
        groups = Groups(
            nodes=groups_entry["nodes"],
            edges=groups_entry["edges"],
            cells=groups_entry["cells"],
        )
        return cls(nodes, triangles, material, thickness,
                   constraints, forces, groups, pressures, assignments,
                   hypothesis=data.get("hypothesis", DEFAULT_HYPOTHESIS),
                   body_forces=body_forces, thermal_load=thermal_load,
                   quads=quads)

    @classmethod
    def loads(cls, text):
        return cls.from_dict(_loads_strict_json(text))

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            raw = path.read_bytes()
        except OSError as error:
            raise ModelError(
                f"impossible de lire le modèle {path} : {error}") from None
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ModelError(
                f"modèle non UTF-8 : {path}") from None
        return cls.loads(text)

    def save(self, path):
        text = self.to_json()
        _atomic_write(path, text.encode("utf-8"), OutputError)

    def to_plane_text(self):
        if self.quads:
            raise ModelError(
                "Q4 : entrée plane indisponible, le solveur Blood plane ne lit "
                "que des triangles T3 ; utiliser la commande solve (catory.q4)")
        forces = self.resolved_forces()
        lines = []
        if self.hypothesis != "axisymmetric":
            lines.append(f"thickness {self.thickness_m!r}")
        lines.append(f"material {self.material.E_Pa!r} {self.material.nu!r}")
        if self.hypothesis == "plane_strain":
            lines.append("plane_strain")
        elif self.hypothesis == "axisymmetric":
            lines.append("axisymmetric")
        if self.thermal_load is not None:
            load = self.thermal_load
            lines.append(
                f"expansion {load.alpha_per_K!r} "
                f"{load.reference_temperature_K!r}")
        for node in self.nodes:
            lines.append(f"node {node.id} {node.x_m!r} {node.y_m!r}")
        for triangle in self.triangles:
            lines.append(
                f"element {triangle.id} {triangle.n1} {triangle.n2} "
                f"{triangle.n3}")
        if self.material_assignments:
            for cell_id, mat in self.resolved_cell_materials().items():
                lines.append(f"material_element {cell_id} {mat.E_Pa!r} {mat.nu!r}")
        if self.thermal_load is not None:
            for node_id, temperature in self.thermal_load.nodal_temperatures_K:
                lines.append(f"temperature {node_id} {temperature!r}")
        for item in self.constraints:
            lines.append(
                f"fix {item.node} {item.axis} {item.value_m!r}")
        for item in forces:
            lines.append(
                f"force {item.node} {item.axis} {item.value_N!r}")
        text = "\n".join(lines) + "\n"
        try:
            text.encode("ascii")
        except UnicodeEncodeError as error:
            raise ModelError(
                f"entrée plane non ASCII : {error}") from None
        return text

    def write_plane(self, path):
        text = self.to_plane_text()
        _atomic_write(path, text.encode("ascii"), OutputError)


def _refuse_heavy_lock_target(target, output_error):
    """Refuse toute écriture ciblant le verrou partagé (chemin, alias ou inode)."""
    lock_path = Path(HEAVY_LOCK_PATH)
    try:
        target_canon = Path(target).resolve(strict=False)
        lock_canon = lock_path.resolve(strict=False)
    except (OSError, RuntimeError):
        target_canon = Path(os.path.abspath(target))
        lock_canon = Path(os.path.abspath(lock_path))
    if target_canon == lock_canon:
        raise output_error(
            f"collision de chemins : sortie {str(target)!r} désigne le verrou partagé")
    try:
        target_stat = os.stat(target)
        lock_stat = os.stat(lock_path)
    except OSError:
        return
    if (target_stat.st_dev, target_stat.st_ino) == (
            lock_stat.st_dev, lock_stat.st_ino):
        raise output_error(
            f"collision de chemins : sortie {str(target)!r} désigne le verrou partagé")


def _prepare_write(path, payload, output_error):
    path = Path(path)
    if not path.name or str(path).endswith(os.sep):
        raise output_error(f"chemin de sortie invalide : {path}")
    _refuse_heavy_lock_target(path, output_error)
    try:
        if path.exists() and path.is_dir():
            raise output_error(f"la cible est un répertoire : {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    except output_error:
        raise
    except OSError as error:
        raise output_error(
            f"répertoire de sortie inaccessible : {error}") from None
    temporary = None
    descriptor = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with open(descriptor, "wb", closefd=False) as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            os.close(descriptor)
            descriptor = None
        return path, temporary
    except BaseException as error:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
        if isinstance(error, OSError):
            raise output_error(f"écriture atomique impossible : {error}") from None
        raise


def _atomic_write(path, payload, output_error):
    target, temporary = _prepare_write(path, payload, output_error)
    try:
        os.replace(temporary, target)
        temporary = None
    except OSError as error:
        raise output_error(f"écriture atomique impossible : {error}") from None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


def _discard(path):
    """Efface un temporaire ou une sauvegarde au mieux, sans lever."""
    try:
        os.unlink(path)
    except OSError:
        pass


def _backup_target(target):
    """Copie la cible vers un .bak sans jamais la déplacer."""
    if not (target.exists() or target.is_symlink()):
        return None
    descriptor, backup = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".bak")
    try:
        if target.is_symlink():
            os.close(descriptor)
            descriptor = None
            os.unlink(backup)
            os.symlink(os.readlink(target), backup,
                       target_is_directory=target.is_dir())
        else:
            with os.fdopen(descriptor, "wb") as output:
                descriptor = None
                with open(target, "rb") as source:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            os.chmod(backup, stat.S_IMODE(target.stat().st_mode))
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        _discard(backup)
        raise
    return backup


def _recovery_note(paths):
    return ("restauration impossible ; sauvegarde(s) de récupération : "
            + ", ".join(str(path) for path in paths))


def _add_note(error, note):
    """Ajoute une note à une exception, y compris sur Python 3.9."""
    try:
        notes = list(getattr(error, "__notes__", ()))
        if note in notes:
            return
        if hasattr(error, "add_note"):
            error.add_note(note)
        else:
            error.__notes__ = notes + [note]
    except BaseException:
        pass


def _existing_backups(entries, needed_backups):
    paths = []
    for entry in entries:
        if entry[2] is not None and entry[2] not in paths:
            paths.append(entry[2])
    for path in needed_backups:
        if path not in paths:
            paths.append(path)
    recovery = []
    for path in paths:
        try:
            if os.path.lexists(path):
                recovery.append(path)
        except BaseException:
            recovery.append(path)
    return recovery


def _atomic_write_many(items, output_error):
    """Écrit une cible atomiquement, ou deux cibles sans jamais les masquer.

    Pour deux sorties, chaque cible est remplacée atomiquement et reste
    visible pendant l'opération ; les anciennes versions sont copiées en
    .bak sans déplacement. Sur échec ou interruption Python (BaseException),
    les cibles déjà remplacées sont restaurées depuis leur .bak ; si une
    restauration échoue ou est elle-même interrompue, le .bak encore
    nécessaire est conservé et son chemin est signalé dans la mesure où
    l'exception permet de porter la note (attribut __notes__). Un arrêt brutal
    (SIGKILL, SIGTERM) ne peut pas être rattrapé : chaque cible reste ancienne
    ou nouvelle, jamais absente, et des .tmp/.bak peuvent subsister.
    """
    items = list(items)
    if len(items) == 1:
        path, payload = items[0]
        _atomic_write(path, payload, output_error)
        return
    entries = []
    needed_backups = {}
    try:
        try:
            for path, payload in items:
                target, temporary = _prepare_write(path, payload, output_error)
                entries.append([target, temporary, None, False])
            for entry in entries:
                entry[2] = _backup_target(entry[0])
        except OSError as error:
            for entry in entries:
                if entry[1] is not None:
                    _discard(entry[1])
                if entry[2] is not None:
                    _discard(entry[2])
            raise output_error(
                f"écriture atomique impossible : {error}") from None
        except BaseException:
            for entry in entries:
                if entry[1] is not None:
                    _discard(entry[1])
                if entry[2] is not None:
                    _discard(entry[2])
            raise
        try:
            for entry in entries:
                target, temporary = entry[0], entry[1]
                os.replace(temporary, target)
                entry[3] = True
                entry[1] = None
        except BaseException as error:
            committed_entries = []
            for entry in reversed(entries):
                target, temporary, backup, installed = entry
                # Une interruption peut survenir après le rename réussi mais
                # avant la mise à jour des drapeaux Python : le temporaire a
                # alors déjà disparu. Un temporaire None signifie aussi que le
                # rename a déjà été enregistré.
                if installed or temporary is None:
                    committed = True
                else:
                    try:
                        committed = not os.path.lexists(temporary)
                    except BaseException:
                        committed = False
                if not committed:
                    continue
                entry[1] = None
                entry[3] = True
                committed_entries.append(entry)
            # Détacher les sauvegardes avant toute restauration : elles ne
            # seront plus supprimées par les nettoyages de sortie.
            restorations = []
            for entry in committed_entries:
                target, backup = entry[0], entry[2]
                if backup is not None:
                    # Enregistrer la sauvegarde avant de détacher l'entrée :
                    # une seconde interruption laisse toujours un chemin à
                    # signaler dans la note de récupération.
                    needed_backups[backup] = target
                    entry[2] = None
                restorations.append((target, backup))
            for target, backup in restorations:
                if backup is not None:
                    try:
                        os.replace(backup, target)
                    except BaseException:
                        pass
                    try:
                        still_there = os.path.lexists(backup)
                    except BaseException:
                        still_there = True
                    if not still_there:
                        needed_backups.pop(backup, None)
                else:
                    try:
                        os.unlink(target)
                    except OSError:
                        pass
            for entry in entries:
                if entry[1] is not None:
                    _discard(entry[1])
                    entry[1] = None
                if not entry[3] and entry[2] is not None:
                    _discard(entry[2])
                    entry[2] = None
            if isinstance(error, OSError):
                recovery = list(needed_backups)
                message = f"écriture atomique impossible : {error}"
                if recovery:
                    message += f" ; {_recovery_note(recovery)}"
                raise output_error(message) from None
            raise
        else:
            for entry in entries:
                if entry[2] is not None:
                    _discard(entry[2])
                    entry[2] = None
        finally:
            for entry in entries:
                if entry[1] is not None:
                    _discard(entry[1])
                    entry[1] = None
    finally:
        for entry in entries:
            if entry[1] is not None:
                _discard(entry[1])
                entry[1] = None
        active = sys.exc_info()[1]
        if active is not None:
            recovery = _existing_backups(entries, needed_backups)
            if recovery:
                note = _recovery_note(recovery)
                if note not in str(active):
                    _add_note(active, note)


def _check_axisymmetric_component_supports(nodes, cells, constraints):
    """En axisymétrique, seul le mode rigide de translation axiale z subsiste."""
    parent = {node.id: node.id for node in nodes}

    def find(node_id):
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    for cell in cells:
        root = find(cell.nodes[0])
        for other in cell.nodes[1:]:
            parent[find(other)] = root

    components = {}
    for node in nodes:
        components.setdefault(find(node.id), []).append(node.id)
    grounded = set()
    for item in constraints:
        if item.axis == "y":
            grounded.add(find(item.node))
    for root, members in components.items():
        if root not in grounded:
            raise ModelError(
                f"modèle non prêt pour le calcul : composante du nœud "
                f"{members[0]} : mode rigide libre (translation axiale z)")


def _check_component_supports(nodes, cells, constraints):
    parent = {node.id: node.id for node in nodes}

    def find(node_id):
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    for cell in cells:
        root = find(cell.nodes[0])
        for other in cell.nodes[1:]:
            parent[find(other)] = root

    components = {}
    for node in nodes:
        components.setdefault(find(node.id), []).append(node.id)
    by_id = {node.id: node for node in nodes}
    constrained = {}
    for item in constraints:
        root = find(item.node)
        axes = constrained.setdefault(root, {})
        node = by_id[item.node]
        arm = node.y_m if item.axis == "x" else node.x_m
        if axes.setdefault(item.axis, arm) != arm:
            axes["rotation"] = True

    for root, members in components.items():
        axes = constrained.get(root, {})
        for key, mode in (("x", "translation x"), ("y", "translation y"),
                          ("rotation", "rotation")):
            if key not in axes:
                raise ModelError(
                    f"modèle non prêt pour le calcul : composante du nœud "
                    f"{members[0]} : mode rigide libre ({mode})")


def _component_blocks(adjacency):
    """Tarjan itératif : produit les blocs de chaque composante connexe."""
    discovery = {}
    low = {}
    for root in sorted(adjacency):
        if root in discovery:
            continue
        blocks = []
        edges = []
        discovery[root] = low[root] = len(discovery)
        stack = [(root, iter(adjacency[root]))]
        while stack:
            u, neighbors = stack[-1]
            v = next(neighbors, None)
            if v is not None:
                if v not in discovery:
                    edges.append((u, v))
                    discovery[v] = low[v] = len(discovery)
                    stack.append((v, iter(adjacency[v])))
                elif (len(stack) > 1 and v != stack[-2][0]
                      and discovery[v] < discovery[u]):
                    edges.append((u, v))
                    low[u] = min(low[u], discovery[v])
                continue

            stack.pop()
            if not stack:
                break
            parent = stack[-1][0]
            low[parent] = min(low[parent], low[u])
            if low[u] >= discovery[parent]:
                block = set()
                while True:
                    edge = edges.pop()
                    block.update(edge)
                    if edge == (parent, u):
                        break
                blocks.append(sorted(block))
        yield blocks


def _reduce_2d(rows):
    """Base échelonnée réduite des contraintes sur les deux translations."""
    zero, one = Fraction(0), Fraction(1)
    basis = []
    for a, b in rows:
        if not (a or b):
            continue
        if not basis:
            basis.append((one, Fraction(b, a)) if a else (zero, one))
        else:
            x, y = basis[0]
            if x * b != y * a:
                return [(one, zero), (zero, one)]
    return basis


def _eliminate_rotation(rows, pivot):
    ak, bk, ck = pivot
    for a, b, c in rows:
        if c:
            factor = Fraction(c, ck)
            a, b = a - factor * ak, b - factor * bk
        yield a, b


def _rank_3d(rows):
    pivot = next((row for row in rows if row[2]), None)
    if pivot is None:
        return len(_reduce_2d((a, b) for a, b, _ in rows))
    return 1 + len(_reduce_2d(_eliminate_rotation(rows, pivot)))


def _block_cut_tree(blocks):
    """Numérote les articulations après les blocs et enracine au bloc 0."""
    memberships = {}
    for index, block in enumerate(blocks):
        for node in block:
            memberships.setdefault(node, []).append(index)
    cuts = [node for node in sorted(memberships) if len(memberships[node]) >= 2]
    neighbors = [[] for _ in blocks]
    for node in cuts:
        for index in memberships[node]:
            neighbors[index].append(len(neighbors))
        neighbors.append(memberships[node])

    parent = [None] * len(neighbors)
    children = [[] for _ in neighbors]
    order = [0]
    for u in order:
        for v in neighbors[u]:
            if v != parent[u]:
                parent[v] = u
                children[u].append(v)
                order.append(v)
    cut_ids = dict(enumerate(cuts, start=len(blocks)))
    return cut_ids, parent, children, order


def _orient2d_exact(p0, p1, p2):
    """Déterminant orienté de trois points à coordonnées Fraction."""
    ux, uy = p0
    vx, vy = p1
    qx, qy = p2
    return (vx - ux) * (qy - uy) - (vy - uy) * (qx - ux)


def _check_cell_overlaps(nodes, cells):
    """Refuse les cellules exactement dégénérées puis les superpositions.

    Les cellules sont des triangles ou des quadrangles strictement convexes :
    deux intérieurs sont disjoints si une arête de l'une des deux les sépare.
    """
    if not cells:
        return

    by_id = {node.id: node for node in nodes}
    exact = {}

    def point(node_id):
        value = exact.get(node_id)
        if value is None:
            node = by_id[node_id]
            value = (Fraction(node.x_m), Fraction(node.y_m))
            exact[node_id] = value
        return value

    def orient2d(u, v, q):
        return _orient2d_exact(point(u), point(v), point(q))

    noun = "triangle" if len(cells[0].nodes) == 3 else "quadrangle"
    oriented = {}
    for cell in cells:
        corners = cell.nodes
        if len(corners) == 3:
            a, b, c = corners
            det = orient2d(a, b, c)
            if det == 0:
                raise ModelError(
                    f"modèle non prêt pour le calcul : triangle {cell.id} "
                    "exactement dégénéré (sommets colinéaires)")
            if det < 0:
                corners = (a, c, b)
        elif any(orient2d(corners[k - 1], corners[k],
                          corners[(k + 1) % 4]) <= 0 for k in range(4)):
            raise ModelError(
                f"modèle non prêt pour le calcul : quadrangle {cell.id} "
                "exactement dégénéré ou non convexe")
        oriented[cell.id] = corners

    if len(cells) < 2:
        return

    boxes = []
    for cell in cells:
        points = [by_id[key] for key in cell.nodes]
        xs = [point.x_m for point in points]
        ys = [point.y_m for point in points]
        boxes.append((min(xs), max(xs), min(ys), max(ys), cell.id))

    span_x = max(box[1] for box in boxes) - min(box[0] for box in boxes)
    span_y = max(box[3] for box in boxes) - min(box[2] for box in boxes)
    if math.isfinite(span_x) and math.isfinite(span_y) and span_y > span_x:
        boxes = [(y0, y1, x0, x1, key) for x0, x1, y0, y1, key in boxes]
    boxes.sort()

    def has_separating_edge(corners, other):
        # En sens direct, l'intérieur est strictement à gauche de chaque
        # arête. Une séparation avec égalité autorise donc le contact.
        for u, v in zip(corners, corners[1:] + corners[:1]):
            if all(q == u or q == v or orient2d(u, v, q) <= 0 for q in other):
                return True
        return False

    for i, (_, end, low, high, left_id) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            start, _, other_low, other_high, right_id = boxes[j]
            if start >= end:
                break
            if high <= other_low or other_high <= low:
                continue
            left, right = oriented[left_id], oriented[right_id]
            if has_separating_edge(left, right) or has_separating_edge(right, left):
                continue
            first_id, second_id = sorted((left_id, right_id))
            raise ModelError(
                f"modèle non prêt pour le calcul : superposition d'aire positive "
                f"entre les {noun}s {first_id} et {second_id}")


def _articulation_error(pivot_id, member_id):
    return ModelError(
        f"modèle non prêt pour le calcul : mécanisme interne à l'articulation "
        f"du nœud {pivot_id} (rotation libre du sous-assemblage du nœud {member_id})")


def _check_articulation_mechanisms(nodes, cells, constraints):
    by_id = {node.id: node for node in nodes}
    neighbors = {node: set() for node in by_id}
    for cell in cells:
        for node_id in cell.nodes:
            neighbors[node_id].update(
                other for other in cell.nodes if other != node_id)
    adjacency = {node: sorted(group) for node, group in neighbors.items()}
    fixed = {}
    for item in constraints:
        fixed.setdefault(item.node, set()).add(item.axis)

    for blocks in _component_blocks(adjacency):
        if len(blocks) <= 1:
            continue
        cut_ids, parent, children, order = _block_cut_tree(blocks)
        cuts = set(cut_ids.values())
        coords = {}
        supports = {}
        zero, one = Fraction(0), Fraction(1)
        for block in blocks:
            for v in block:
                if v in coords:
                    continue
                node = by_id[v]
                coords[v] = Fraction(node.x_m), Fraction(node.y_m)
                axes = fixed.get(v, ())
                supports[v] = []
                if "x" in axes:
                    supports[v].append((one, zero))
                if "y" in axes:
                    supports[v].append((zero, one))

        # Chaque sous-arbre transmet uniquement les contraintes sur le
        # déplacement de son articulation commune avec le parent.
        condensed = {}
        for u in reversed(order):
            if u in cut_ids:
                rows = list(supports[cut_ids[u]])
                for child in children[u]:
                    rows.extend(condensed[child])
                condensed[u] = _reduce_2d(rows)
                continue

            block = blocks[u]
            ref_id = cut_ids[parent[u]] if u else min(block)
            xp, yp = coords[ref_id]
            equations = []
            restrictions = [(v, supports[v]) for v in block if v not in cuts]
            restrictions.extend((cut_ids[q], condensed[q]) for q in children[u])
            for v, rows in restrictions:
                x, y = coords[v]
                dx, dy = x - xp, y - yp
                for a, b in rows:
                    equations.append((a, b, -a * dy + b * dx))

            if u == 0:
                if _rank_3d(equations) < 3:
                    pivot_id = min(cut_ids[q] for q in children[u])
                    member_id = min(v for v in block if v != pivot_id)
                    raise _articulation_error(pivot_id, member_id)
                continue

            pivot = next((row for row in equations if row[2]), None)
            if pivot is None:
                member_id = min(v for v in block if v != ref_id)
                raise _articulation_error(ref_id, member_id)
            condensed[u] = _reduce_2d(_eliminate_rotation(equations, pivot))
