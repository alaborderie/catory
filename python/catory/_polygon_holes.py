"""Exact contour validation, bridge insertion and triangulation for polygon_with_holes."""

from collections import defaultdict, deque
from fractions import Fraction
from heapq import heappop, heappush

from .errors import ModelError
from .polygon import (
    _ear_quality, _orient2d_int, _point_in_closed_triangle_int,
    _segments_intersect_int, _validate_simple_polygon,
)


def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def orient_rings(xs, ys, contours):
    """Return solid-on-left rings and whether each input retained its direction."""
    rings = []
    forward = []
    for i, ids in enumerate(contours):
        try:
            ccw = _validate_simple_polygon(xs[ids.start:ids.stop], ys[ids.start:ids.stop])
        except ModelError as exc:
            label = "outer" if i == 0 else f"hole {i - 1}"
            raise ModelError(f"{label}: {exc}") from exc
        forward.append(ccw == (i == 0))
        rings.append(list(ids) if forward[-1] else [ids.start, *ids[:0:-1]])

    def inside(p, ring):
        parity = False
        for a, b in edges(ring):
            if (ys[a] > ys[p]) != (ys[b] > ys[p]):
                if (_orient2d_int(xs, ys, a, b, p) > 0) == (ys[b] > ys[a]):
                    parity = not parity
        return parity

    for i, hole in enumerate(rings[1:]):
        for j, other in enumerate(rings[:i + 1]):
            if any(_segments_intersect_int(xs, ys, a, b, c, d)
                   for a, b in edges(hole) for c, d in edges(other)):
                label = "outer" if j == 0 else f"hole {j - 1}"
                raise ModelError(f"hole {i} and {label} intersect or touch")
            # Disjoint simple contours have constant containment along each ring.
            if j == 0:
                if not inside(hole[0], other):
                    raise ModelError(f"hole {i} must be strictly inside outer")
            elif inside(hole[0], other) or inside(other[0], hole):
                raise ModelError(f"nested holes {i} and {j - 1} are unsupported")
    return rings, forward


def _in_sector(turn, a, b, c, p):
    """Strictly inside the local material sector at b on path a -> b -> c."""
    left_in = turn(a, b, p) > 0
    left_out = turn(b, c, p) > 0
    if turn(a, b, c) < 0:
        return left_in or left_out
    return left_in and left_out


def _bridge_target(xs, ys, ring, m, turn):
    """Eberly visibility triangle, including contacts at horizontal ray endpoints."""
    x, y = xs[m], ys[m]
    hit = None
    for a, b in edges(ring):
        if ys[a] > ys[b]:
            a, b = b, a
        if not ys[a] <= y <= ys[b]:
            continue
        if ys[a] == ys[b]:
            ix = min(xs[a], xs[b])
        else:
            ix = xs[a] + Fraction((y - ys[a]) * (xs[b] - xs[a]), ys[b] - ys[a])
        if ix > x and (hit is None or ix < hit[0]):
            hit = ix, a, b
    if hit is None:
        raise ModelError("no bridge ray intersection for hole")
    ix, a, b = hit
    for v in (a, b):
        if ys[v] == y and xs[v] == ix:
            return v

    p = max((a, b), key=lambda v: (xs[v], ys[v]))
    # a -> b is upward. The triangle is left of that edge and between
    # the horizontal ray and m -> p. Axis scaling preserves slope order.
    side = 1 if ys[p] > y else -1

    def candidates():
        for v in ring:
            dx, dy = xs[v] - x, ys[v] - y
            if (dx > 0 and side * dy >= 0 and side * turn(m, p, v) <= 0
                    and turn(a, b, v) >= 0):
                yield Fraction(abs(dy), dx), dx * dx + dy * dy, v

    return min(candidates())[2]


def _merge(xs, ys, rings, turn):
    ring = rings[0][:]
    order = []
    for i, hole in enumerate(rings[1:]):
        m = max(hole, key=lambda v: (xs[v], ys[v]))
        order.append((-xs[m], -ys[m], i, m))
    for _, _, i, m in sorted(order):
        hole = rings[i + 1]
        p = _bridge_target(xs, ys, ring, m, turn)
        slots = [j for j, v in enumerate(ring)
                 if v == p and _in_sector(turn, ring[j - 1], p, ring[(j + 1) % len(ring)], m)]
        if len(slots) != 1:
            raise ModelError(f"ambiguous bridge sector for hole {i}")
        k = hole.index(m)
        j = slots[0] + 1
        ring[j:j] = hole[k:] + hole[:k] + [m, p]
    return ring


def _clip(xs, ys, ring, turn, quality):
    """Clip by slot. A bridge endpoint can have unrelated neighbors at each visit."""
    n = len(ring)
    prev = [(i - 1) % n for i in range(n)]
    nxt = [(i + 1) % n for i in range(n)]
    active = dict.fromkeys(range(n))
    queue = []
    blocked = defaultdict(list)
    version = [0] * n

    def offer(i):
        # A changed neighborhood invalidates both queued and blocked entries.
        version[i] += 1
        l, r = prev[i], nxt[i]
        a, b, c = ring[l], ring[i], ring[r]
        if turn(a, b, c) > 0:
            heappush(queue, (-quality(a, b, c), i, version[i]))

    def sector(i, p):
        return _in_sector(turn, ring[prev[i]], ring[i], ring[nxt[i]], p)

    def blocker(i, l, r):
        a, b, c = ring[l], ring[i], ring[r]
        if not sector(l, c):
            return l
        if not sector(r, a):
            return r
        for j in active:
            p, q = ring[j], ring[nxt[j]]
            if p == b and j != i:
                for v in (ring[prev[j]], q):
                    if turn(a, b, v) > 0 and turn(b, c, v) > 0:
                        return j
            if p != a and p != b and p != c:
                if _point_in_closed_triangle_int(xs, ys, a, b, c, p):
                    return j
            if a not in (p, q) and c not in (p, q):
                if _segments_intersect_int(xs, ys, a, c, p, q):
                    return j
        return None

    for i in active:
        offer(i)
    cells = []
    while len(active) > 3:
        if not queue:
            raise ModelError("triangulation failed: no valid ear for bridged polygon")
        _, i, stamp = heappop(queue)
        if i not in active or stamp != version[i]:
            continue
        l, r = prev[i], nxt[i]
        j = blocker(i, l, r)
        if j is not None:
            blocked[j].append((i, stamp))
            continue
        cells.append((ring[l], ring[i], ring[r]))
        del active[i]
        nxt[l], prev[r] = r, l
        # Release candidates when the blocking slot disappears or changes neighbors.
        for j in (i, l, r):
            for k, stamp in blocked.pop(j, ()):
                if k in active and stamp == version[k] and k not in (l, r):
                    offer(k)
        offer(l)
        offer(r)
    a, b, c = (ring[i] for i in active)
    if turn(a, b, c) <= 0:
        raise ModelError("degenerate final triangle in bridged polygon")
    cells.append((a, b, c))
    return cells


def _improve(cells, turn, quality):
    """Lawson worklist of directed interior edges and their opposite vertices."""
    adjacent = {}

    def sides(t):
        a, b, c = t
        return ((a, b, c), (b, c, a), (c, a, b))

    def add(i):
        for u, v, a in sides(cells[i]):
            adjacent[u, v] = i, a

    for i in range(len(cells)):
        add(i)
    pending = deque(sorted((u, v) for u, v in adjacent if u < v and (v, u) in adjacent))
    flips = 0
    while pending and flips < 16 * len(cells):
        u, v = pending.popleft()
        if (u, v) not in adjacent or (v, u) not in adjacent:
            continue
        i, a = adjacent[u, v]
        j, b = adjacent[v, u]
        if (a, b) in adjacent or (b, a) in adjacent:
            continue
        if turn(a, u, b) <= 0 or turn(b, v, a) <= 0:
            continue
        before = min(quality(*cells[i]), quality(*cells[j]))
        if min(quality(a, u, b), quality(b, v, a)) <= before:
            continue
        del adjacent[u, v], adjacent[v, u]
        cells[i], cells[j] = (a, u, b), (b, v, a)
        add(i)
        add(j)
        pending.extend(((a, u), (u, b), (b, v), (v, a)))
        flips += 1


def triangulate(xs, ys, rings, normalized):
    def turn(a, b, c):
        return _orient2d_int(xs, ys, a, b, c)

    def quality(a, b, c):
        return _ear_quality(normalized, a, b, c)

    ring = _merge(xs, ys, rings, turn)
    cells = _clip(xs, ys, ring, turn, quality)
    _improve(cells, turn, quality)
    return cells
