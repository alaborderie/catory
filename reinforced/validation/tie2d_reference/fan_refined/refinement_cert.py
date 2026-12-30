"""Exact red refinement of the pinned fan and coupled Blood model records."""

import hashlib
import json
from fractions import Fraction
from math import sqrt
from pathlib import Path

FAN_SHA256 = "15d0296dc4e5eb85533cafc257c609f579e03d3b034063ea61ce1932029ba7d8"
COARSE_DATA_PATH = Path(__file__).resolve().parent.parent / "fan" / "data" / "fan.json"
UNITS_PER_M = 81920
BLOOD_SPARSE_MAX_NODES = 100000
BLOOD_DENSE_MAX_NODES = 256
BLOOD_DEFAULT_FACTOR_LIMIT_MIB = 64


def load_coarse_fan(path=COARSE_DATA_PATH) -> tuple[int, int, list, list]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FAN_SHA256:
        raise ValueError("fan SHA-256 mismatch")
    X0, Y0, P0, T0, _ux, _uy = json.loads(raw)
    del _ux, _uy
    if (X0, Y0, len(P0), len(T0)) != (32768, 6144, 2307, 4419):
        raise ValueError("unexpected fan dimensions or mesh counts")
    return X0, Y0, P0, T0


def refine_red(X0, Y0, P0, T0) -> tuple[
    int, int, list[list[int]], list[list[int]], list[tuple[int, int]]
]:
    P = [[2 * x, 2 * y] for x, y in P0]
    T = []
    midpoint_parents = []
    indices = {}

    def mid(i, j):
        edge = min(i, j), max(i, j)
        if edge not in indices:
            sx = P[i][0] + P[j][0]
            sy = P[i][1] + P[j][1]
            if sx % 2 or sy % 2:
                raise ValueError("nonintegral edge midpoint")
            indices[edge] = len(P)
            P.append([sx // 2, sy // 2])
            midpoint_parents.append(edge)
        return indices[edge]

    for a, b, c in T0:
        d, e, f = mid(a, b), mid(b, c), mid(c, a)
        T.extend([[a, d, f], [d, b, e], [f, e, c], [d, e, f]])
    return 2 * X0, 2 * Y0, P, T, midpoint_parents


def _det(P, triangle):
    (xa, ya), (xb, yb), (xc, yc) = (P[i] for i in triangle)
    return (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)


def _check_boundary(X, Y, P, edges):
    successor = {}
    for a, b in edges:
        if (b, a) not in edges:
            if a in successor:
                raise ValueError("branched boundary")
            successor[a] = b

    start = P.index([0, 0])
    a = start
    lengths = [0] * 4
    while a in successor:
        b = successor.pop(a)
        x, y = P[a]
        u, v = P[b]
        if y == v == 0 and u > x:
            lengths[0] += u - x
        elif x == u == X and v > y:
            lengths[1] += v - y
        elif y == v == Y and x > u:
            lengths[2] += x - u
        elif x == u == 0 and y > v:
            lengths[3] += y - v
        else:
            raise ValueError("invalid CCW boundary edge")
        a = b
    if successor or a != start or lengths != [X, Y, X, Y]:
        raise ValueError("expected one closed rectangular boundary")


def _check_nesting(P0, T0, P, T, determinants):
    for k, (a, b, c) in enumerate(T0):
        children = T[4 * k:4 * k + 4]
        d, e, f = children[3]
        if children != [[a, d, f], [d, b, e], [f, e, c], [d, e, f]]:
            raise ValueError(f"broken child nesting at parent {k}")
        for i, j, m in ((a, b, d), (b, c, e), (c, a, f)):
            if m < len(P0) or any(2 * P[m][s] != P[i][s] + P[j][s] for s in (0, 1)):
                raise ValueError(f"incorrect nesting midpoint at parent {k}")
        if determinants[4 * k:4 * k + 4] != [_det(P0, (a, b, c))] * 4:
            raise ValueError(f"incorrect child determinant at parent {k}")


def _bar_owners(X, Y, P, T, edges):
    mid = Y // 2
    nodes = sorted((i for i, (_, y) in enumerate(P) if y == mid), key=lambda i: P[i][0])
    if len(nodes) != 143 or P[nodes[0]][0] != 0 or P[nodes[-1]][0] != X:
        raise ValueError("invalid bar nodes or endpoints")
    owners = []
    seen = set()
    length = 0
    for a, b in zip(nodes, nodes[1:]):
        dx = P[b][0] - P[a][0]
        if dx <= 0 or (a, b) not in edges or (b, a) not in edges:
            raise ValueError("bar gap or overlap")
        above, below = edges[a, b], edges[b, a]
        if any(P[i][1] < mid for i in T[above]) or any(P[i][1] > mid for i in T[below]):
            raise ValueError("incorrect bar adjacency")
        owner = min(above, below)
        if owner in seen:
            raise ValueError("repeated bar owner")
        seen.add(owner)
        owners.append((owner, tuple(T[owner]), a, b))
        length += dx
    if length != X:
        raise ValueError("incorrect bar length")
    return owners


def certify_refined_geometry(X0, Y0, P0, T0, X, Y, P, T) -> dict:
    if (X0, Y0, len(P0), len(T0)) != (32768, 6144, 2307, 4419):
        raise ValueError("unexpected coarse geometry")
    if type(X) is not int or type(Y) is not int or (X, Y) != (65536, 12288):
        raise ValueError("invalid refined extents")
    if len(P) != 9032 or len(T) != 17676:
        raise ValueError("unexpected refined mesh counts")
    if not BLOOD_DENSE_MAX_NODES < len(P) <= BLOOD_SPARSE_MAX_NODES:
        raise ValueError("unexpected Blood node capacity")

    seen = set()
    for x, y in P:
        if type(x) is not int or type(y) is not int or not (0 <= x <= X and 0 <= y <= Y):
            raise ValueError("invalid lattice coordinate")
        if (x, y) in seen:
            raise ValueError("duplicate point")
        seen.add((x, y))
    for i, (x, y) in enumerate(P0):
        if P[i] != [2 * x, 2 * y]:
            raise ValueError(f"coarse point {i} moved")

    edges = {}
    used = set()
    determinants = []
    shortest2 = X * X + Y * Y
    for k, triangle in enumerate(T):
        if len(triangle) != 3 or any(type(i) is not int or not 0 <= i < len(P) for i in triangle):
            raise ValueError(f"invalid node indices in triangle {k}")
        if len(set(triangle)) != 3:
            raise ValueError(f"repeated vertex in triangle {k}")
        used.update(triangle)
        det = _det(P, triangle)
        if det <= 0:
            raise ValueError(f"nonpositive determinant in triangle {k}")
        determinants.append(det)
        a, b, c = triangle
        squared = []
        for i, j in ((a, b), (b, c), (c, a)):
            if (i, j) in edges:
                raise ValueError(f"duplicate directed edge {i}, {j}")
            edges[i, j] = k
            squared.append((P[i][0] - P[j][0]) ** 2 + (P[i][1] - P[j][1]) ** 2)
        e0, e1, e2 = sorted(squared)
        if e0 != e1 or e0 + e1 != e2:
            raise ValueError(f"triangle {k} is not isosceles right")
        shortest2 = min(shortest2, e0)

    area2 = sum(determinants)
    if area2 != 2 * X * Y or len(used) != len(P):
        raise ValueError("invalid twice-area or unused nodes")
    _check_boundary(X, Y, P, edges)
    _check_nesting(P0, T0, P, T, determinants)
    owners = _bar_owners(X, Y, P, T, edges)

    fixed_x = [i for i, (x, y) in enumerate(P) if x == 0]
    fixed_y = [P.index([0, 0])]
    driven_x = [i for i, (x, y) in enumerate(P) if x == X and 3 * y >= 2 * Y]
    free = 2 * len(P) - len(fixed_x) - len(fixed_y) - len(driven_x)
    if free != 17993:
        raise ValueError("unexpected free DOF count")
    mesh = json.dumps([X, Y, P, T], separators=(",", ":")).encode("ascii")
    return {
        "node_count": len(P),
        "triangle_count": len(T),
        "bar_segment_count": len(owners),
        "bar_owners": owners,
        "fixed_x": fixed_x,
        "fixed_y": fixed_y,
        "driven_x": driven_x,
        "free_dofs": free,
        "min_edge_m": sqrt(shortest2) / UNITS_PER_M,
        "min_det": min(determinants),
        "total_area_m2": area2 / (2 * UNITS_PER_M ** 2),
        "mesh_sha256": hashlib.sha256(mesh).hexdigest(),
        "nested_from_coarse": True,
        "within_sparse_node_cap": True,
    }


def exact_decimal(value: int, den: int = UNITS_PER_M) -> str:
    fraction = Fraction(value, den)
    d = fraction.denominator
    for factor in (2, 5):
        while d % factor == 0:
            d //= factor
    if d != 1:
        raise ValueError("nonterminating decimal")
    whole, remainder = divmod(abs(fraction.numerator), fraction.denominator)
    result = ("-" if fraction < 0 else "") + str(whole)
    if remainder:
        result += "."
    while remainder:
        digit, remainder = divmod(10 * remainder, fraction.denominator)
        result += str(digit)
    return result


def build_blood_model(X, Y, P, T, cert, *, solver_line="solver sparse_elastic_direct", fault=None) -> str:
    if fault not in (None, "dense_cap", "factor_limit_1kib", "omission_gap", "double_count"):
        raise ValueError(f"unknown fault {fault!r}")
    lines = [
        "concrete_elastic 30000000000 0.2",
        "steel 210000000000 500000000 2000000000",
        "thickness 0.1",
        "net_volume uniform_smeared_net",
    ]
    if fault == "factor_limit_1kib":
        lines.append("solver sparse_elastic_direct 1KiB")
    elif fault != "dense_cap" and solver_line:
        lines.append(solver_line)

    coords = [f"{exact_decimal(x)} {exact_decimal(y)}" for x, y in P]
    lines.append(f"nodes {len(P)}")
    lines.extend(f"node {i} {xy}" for i, xy in enumerate(coords))
    lines.extend(f"element {i} {a} {b} {c}" for i, (a, b, c) in enumerate(T))
    lines.append("bar 0.0003 0 0.075 0.8 0.075")
    owners = cert["bar_owners"]
    if fault == "omission_gap":
        owners = owners[:-1]
    for index, (_, (i, j, k), a, b) in enumerate(owners):
        record = (f"segment {i} {j} {k} {coords[i]} {coords[j]} {coords[k]} "
                  f"{coords[a]} {coords[b]}")
        lines.append(record)
        if index == 0 and fault == "double_count":
            lines.append(record)
    lines.extend(f"fix {i} x" for i in cert["fixed_x"])
    lines.extend(f"fix {i} y" for i in cert["fixed_y"])
    lines.extend(f"drive {i} x" for i in cert["driven_x"])
    lines.append("load 4e-5")
    return "\n".join(lines) + "\n"
