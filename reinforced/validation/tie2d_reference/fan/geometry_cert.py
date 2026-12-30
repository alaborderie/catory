"""Exact lattice checks for the frozen tie fan and its shared reinforcement."""

import hashlib
import json
from fractions import Fraction
from math import sqrt
from pathlib import Path


FAN_SHA256 = "15d0296dc4e5eb85533cafc257c609f579e03d3b034063ea61ce1932029ba7d8"
DATA_PATH = Path(__file__).resolve().parent / "data" / "fan.json"
UNITS_PER_M = 40960


def load_fan(path=DATA_PATH) -> tuple[int, int, list, list, list, list]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FAN_SHA256:
        raise ValueError("fan SHA-256 mismatch")
    X, Y, P, T, ux, uy = json.loads(raw)
    if (X, Y, len(P), len(T)) != (32768, 6144, 2307, 4419):
        raise ValueError("unexpected fan dimensions or mesh counts")
    return X, Y, P, T, ux, uy


def _check_boundary(X, Y, P, edges):
    following = {}
    lengths = [0, 0, 0, 0]
    for a, b in edges:
        if (b, a) in edges:
            continue
        x, y = P[a]
        u, v = P[b]
        if y == v == 0 and u > x:
            lengths[0] += u - x
        elif x == u == X and v > y:
            lengths[1] += v - y
        elif y == v == Y and u < x:
            lengths[2] += x - u
        elif x == u == 0 and v < y:
            lengths[3] += y - v
        else:
            raise ValueError(f"unpaired or reversed edge {a}, {b}")
        if a in following:
            raise ValueError("branching boundary")
        following[a] = b

    if lengths != [X, Y, X, Y]:
        raise ValueError("incorrect boundary lengths")
    start = current = next(iter(following))
    while current in following:
        current = following.pop(current)
    if current != start or following:
        raise ValueError("boundary must form one closed loop")
    return lengths


def _bar_owners(X, Y, P, T, edges):
    mid = Y // 2
    nodes = sorted((x, i) for i, (x, y) in enumerate(P) if y == mid)
    if len(nodes) != 72 or nodes[0][0] != 0 or nodes[-1][0] != X:
        raise ValueError("unexpected bar nodes or endpoints")
    owners = []
    length = 0
    for (x, a), (u, b) in zip(nodes, nodes[1:]):
        if u <= x or (a, b) not in edges or (b, a) not in edges:
            raise ValueError("bar interval must be a shared positive-length edge")
        # Each directed edge occurs once. CCW orientation puts its face on the left.
        above, below = edges[a, b], edges[b, a]
        if (any(P[i][1] < mid for i in T[above])
                or any(P[i][1] > mid for i in T[below])):
            raise ValueError("bar must separate upper and lower triangles")
        owner = min(above, below)
        owners.append((owner, tuple(T[owner]), a, b))
        length += u - x
    if length != X:
        raise ValueError("incomplete bar coverage")
    return owners


def certify_geometry(X, Y, P, T) -> dict:
    if type(X) is not int or type(Y) is not int or (X, Y) != (32768, 6144):
        raise ValueError("invalid fan extents")
    seen = set()
    for x, y in P:
        if type(x) is not int or type(y) is not int or not (0 <= x <= X and 0 <= y <= Y):
            raise ValueError("invalid lattice coordinate")
        if (x, y) in seen:
            raise ValueError("duplicate point")
        seen.add((x, y))

    edges = {}
    area2 = 0
    shortest2 = X * X + Y * Y
    for index, (a, b, c) in enumerate(T):
        if any(type(i) is not int or not 0 <= i < len(P) for i in (a, b, c)):
            raise ValueError(f"invalid node index in triangle {index}")
        if len({a, b, c}) != 3:
            raise ValueError(f"repeated vertex in triangle {index}")
        xa, ya = P[a]
        xb, yb = P[b]
        xc, yc = P[c]
        det = (xb - xa) * (yc - ya) - (yb - ya) * (xc - xa)
        if det <= 0:
            raise ValueError(f"nonpositive determinant in triangle {index}")
        area2 += det
        squared = []
        for m, n in ((a, b), (b, c), (c, a)):
            if (m, n) in edges:
                raise ValueError(f"duplicate directed edge {m}, {n}")
            edges[m, n] = index
            squared.append((P[m][0] - P[n][0]) ** 2 + (P[m][1] - P[n][1]) ** 2)
        e0, e1, e2 = sorted(squared)
        if e0 != e1 or e0 + e1 != e2:
            raise ValueError(f"triangle {index} is not isosceles right")
        shortest2 = min(shortest2, e0)

    if area2 != 2 * X * Y:
        raise ValueError("incorrect total twice-area")
    if len({m for m, n in edges}) != len(P):
        raise ValueError("unused node")
    lengths = _check_boundary(X, Y, P, edges)
    owners = _bar_owners(X, Y, P, T, edges)
    fixed_x = [i for i, (x, y) in enumerate(P) if x == 0]
    fixed_y = [i for i, (x, y) in enumerate(P) if x == y == 0]
    driven_x = [i for i, (x, y) in enumerate(P) if x == X and 3 * y >= 2 * Y]
    free = 2 * len(P) - len(fixed_x) - len(fixed_y) - len(driven_x)
    if (len(fixed_x), len(fixed_y), len(driven_x), free) != (13, 1, 23, 4577):
        raise ValueError("incorrect boundary conditions or free DOF count")
    return {
        "node_count": len(P),
        "triangle_count": len(T),
        "boundary_lengths": lengths,
        "bar_segments": len(owners),
        "bar_owners": owners,
        "fixed_x": fixed_x,
        "fixed_y": fixed_y,
        "driven_x": driven_x,
        "free_dofs": free,
        "min_edge_m": sqrt(shortest2) / UNITS_PER_M,
        "total_area_m2": area2 / (2 * UNITS_PER_M ** 2),
    }


def exact_decimal(num, den=UNITS_PER_M):
    """Render a terminating rational by integer long division."""
    value = Fraction(num, den)
    d = value.denominator
    for factor in (2, 5):
        while d % factor == 0:
            d //= factor
    if d != 1:
        raise ValueError("nonterminating decimal")
    whole, remainder = divmod(abs(value.numerator), value.denominator)
    result = ("-" if value < 0 else "") + str(whole)
    if remainder:
        result += "."
    while remainder:
        digit, remainder = divmod(10 * remainder, value.denominator)
        result += str(digit)
    return result


def build_fan_model_text(X, Y, P, T, cert, *, solver="sparse_elastic_direct", fault=None) -> str:
    """Write the coupled model using only geometry and prescribed conditions."""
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
    elif fault != "dense_cap":
        lines.append(f"solver {solver}")

    coords = [f"{exact_decimal(x)} {exact_decimal(y)}" for x, y in P]
    lines.append(f"nodes {len(P)}")
    lines.extend(f"node {i} {xy}" for i, xy in enumerate(coords))
    lines.extend(f"element {i} {a} {b} {c}" for i, (a, b, c) in enumerate(T))
    lines.append("bar 0.0003 0 0.075 0.8 0.075")

    def segment(triangle, a, b):
        i, j, k = triangle
        return (f"segment {i} {j} {k} {coords[i]} {coords[j]} {coords[k]} "
                f"{coords[a]} {coords[b]}")

    owners = cert["bar_owners"]
    if fault == "omission_gap":
        owners = owners[:-1]
    for index, (owner, triangle, a, b) in enumerate(owners):
        lines.append(segment(triangle, a, b))
        if index == 0 and fault == "double_count":
            other, = (t for i, t in enumerate(T) if i != owner and a in t and b in t)
            lines.append(segment(other, a, b))

    lines.extend(f"fix {i} x" for i in cert["fixed_x"])
    lines.extend(f"fix {i} y" for i in cert["fixed_y"])
    lines.extend(f"drive {i} x" for i in cert["driven_x"])
    lines.append("load 0.00004")
    return "\n".join(lines) + "\n"
