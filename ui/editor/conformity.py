"""Diagnostic facultatif des contacts géométriques entre interfaces T3/Q4."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from .model import ModelError, _orient2d_exact


@dataclass(frozen=True)
class InterfaceIssue:
    """Écart localisé par identifiants et coordonnées SI du modèle."""

    kind: str
    nodes: tuple[int, ...]
    cells: tuple[int, ...]
    coordinates_m: tuple[tuple[float, float], ...]
    message: str


class ConformityError(ModelError):
    """Interfaces à examiner avant d'exiger un maillage conforme."""

    def __init__(self, message, *, issues):
        super().__init__(message)
        self.issues = tuple(issues)


_KIND_RANK = {"coincident_nodes": 0, "hanging_node": 1, "collinear_edges": 2}


def _issue(element, kind, nodes, cells, coordinates, description):
    cells = tuple(sorted(cells))
    message = (
        f"{description}, coordonnées en mètres (m) {coordinates}, "
        f"cellules {element} {cells}. Ce contact sans liaison peut être un défaut "
        "de maillage, une fissure volontaire ou un contact ponctuel volontaire. "
        "Aucune soudure automatique."
    )
    return InterfaceIssue(kind, nodes, cells, coordinates, message)


def _main_axis(points):
    xs, ys = zip(*points.values())
    dx, dy = max(xs) - min(xs), max(ys) - min(ys)
    return 1 if isfinite(dx) and isfinite(dy) and dy > dx else 0


def _edge_box(edge, points, main):
    a, b = edge
    p, q = points[a], points[b]
    other = 1 - main
    return (min(p[main], q[main]), max(p[main], q[main]),
            min(p[other], q[other]), max(p[other], q[other]), a, b)


def check_interface_conformity(model) -> tuple[InterfaceIssue, ...]:
    """Liste les contacts sans liaison exacte, sans soudure ni tolérance."""
    model.validate()
    element = "Q4" if model.quads else "T3"
    points = {}
    coincident = defaultdict(list)
    for node in model.nodes:
        x, y = node.x_m, node.y_m
        points[node.id] = (x, y)
        key = (0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y)
        coincident[key].append(node.id)

    node_cells = defaultdict(set)
    edge_cells = defaultdict(set)
    for cell in model.cells:
        corners = cell.nodes
        for node_id in corners:
            node_cells[node_id].add(cell.id)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edge_cells[min(a, b), max(a, b)].add(cell.id)

    issues = []
    for point, ids in coincident.items():
        if len(ids) >= 2:
            nodes = tuple(sorted(ids))
            cells = set().union(*(node_cells[n] for n in nodes))
            issues.append(_issue(element, "coincident_nodes", nodes, cells,
                                 (point,), f"Nœuds coïncidents {nodes}"))

    if edge_cells:
        main = _main_axis(points)
        boxes = sorted(_edge_box(edge, points, main) for edge in edge_cells)
        exact = {n: (Fraction(x), Fraction(y)) for n, (x, y) in points.items()}
        issues.extend(_hanging_nodes(
            element, boxes, points, exact, main, node_cells, edge_cells))
        issues.extend(_collinear_edges(element, boxes, points, exact, edge_cells))

    return tuple(sorted(issues, key=lambda i: (_KIND_RANK[i.kind], i.nodes, i.cells)))


def _hanging_nodes(element, boxes, points, exact, main, node_cells,
                   edge_cells):
    ordered = sorted(points, key=lambda n: points[n][main])
    node_mains = [points[n][main] for n in ordered]
    for lo, hi, bottom, top, a, b in boxes:
        start = bisect_left(node_mains, lo)
        end = bisect_right(node_mains, hi)
        for index in range(start, end):
            n = ordered[index]
            point = points[n]
            if not bottom <= point[1 - main] <= top:
                continue
            if n in (a, b) or point in (points[a], points[b]):
                continue
            if _orient2d_exact(exact[a], exact[b], exact[n]) == 0:
                yield _issue(
                    element, "hanging_node", (n, a, b), node_cells[n] | edge_cells[a, b],
                    (point, points[a], points[b]),
                    f"Nœud pendant {n} strictement à l'intérieur de l'arête "
                    f"de nœuds ({a}, {b})")


def _collinear_edges(element, boxes, points, exact, edge_cells):
    for i, (lo, hi, bottom, top, a, b) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            left, right, low, high, c, d = boxes[j]
            if left > hi:
                break
            if top < low or high < bottom:
                continue
            # Un seul point commun ne constitue pas un segment partagé.
            if min(hi, right) <= max(lo, left) and min(top, high) <= max(bottom, low):
                continue
            if (_orient2d_exact(exact[a], exact[b], exact[c]) == 0
                    and _orient2d_exact(exact[a], exact[b], exact[d]) == 0):
                first, second = sorted(((a, b), (c, d)))
                nodes = first + second
                yield _issue(
                    element, "collinear_edges", nodes, edge_cells[first] | edge_cells[second],
                    tuple(points[n] for n in nodes),
                    f"Arêtes colinéaires de nœuds {first} et {second} "
                    "avec recouvrement de longueur positive")


def _raise_if_issues(issues, element="T3"):
    if issues:
        details = "\n".join(issue.message for issue in issues)
        count = len(issues)
        label = "écart" if count == 1 else "écarts"
        raise ConformityError(
            f"Interfaces {element} non conformes ({count} {label})\n{details}",
            issues=issues)


def require_interface_conformity(model):
    """Renvoie le modèle inchangé ou lève une erreur regroupant tous les écarts."""
    issues = check_interface_conformity(model)
    _raise_if_issues(issues, "Q4" if model.quads else "T3")
    return model
