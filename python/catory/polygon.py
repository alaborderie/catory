"""Deterministic 2D simple-polygon T3 triangulation and uniform conforming refinement.

All coordinates are in metres (SI). Vertices are 0-based; boundary edge `i`
connects `vertices[i]` to `vertices[(i + 1) % n]` regardless of whether the
input contour is given counter-clockwise (CCW) or clockwise (CW). Output
triangles are always positively oriented (CCW) and exterior boundary facets are
oriented so that their outward normal is `(dy, -dx)`.
"""

from collections.abc import Mapping, Set
from itertools import islice
import math

from . import _check
from .errors import ModelError
from .mesh import Mesh

DEFAULT_MAX_VERTICES = 4096
DEFAULT_MAX_CELLS = 200_000
MAX_REFINE = 12


def _iter_ordered(values, name):
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise ModelError(f"{name} must be an ordered iterable")
    try:
        return iter(values)
    except TypeError:
        raise ModelError(f"{name} must be an ordered iterable") from None


def _exact_scale_coords(points):
    """Map finite float 2D points to exact shifted integer coordinates `(X, Y)`.

    Because every binary64 float is an exact dyadic rational `num / 2^k`,
    scaling x by `max(den_x)` and y by `max(den_y)` is an exact,
    orientation-preserving diagonal affine map with strictly positive scales.
    """
    x_ratios = [x.as_integer_ratio() for x, _ in points]
    y_ratios = [y.as_integer_ratio() for _, y in points]
    sx = max(d for _, d in x_ratios)
    sy = max(d for _, d in y_ratios)
    xs = [n * (sx // d) for n, d in x_ratios]
    ys = [n * (sy // d) for n, d in y_ratios]
    x0, y0 = xs[0], ys[0]
    return [x - x0 for x in xs], [y - y0 for y in ys]


def _orient2d_int(xs, ys, a, b, c):
    """Exact sign (-1, 0, +1) of `det(b - a, c - a)` on integer coordinates."""
    val = (xs[b] - xs[a]) * (ys[c] - ys[a]) - (ys[b] - ys[a]) * (xs[c] - xs[a])
    return (val > 0) - (val < 0)


def _exact_orient2d_floats(pa, pb, pc):
    """Exact sign (-1, 0, +1) of `det(pb - pa, pc - pa)` for three float 2D points."""
    xr = (pa[0].as_integer_ratio(), pb[0].as_integer_ratio(), pc[0].as_integer_ratio())
    yr = (pa[1].as_integer_ratio(), pb[1].as_integer_ratio(), pc[1].as_integer_ratio())
    sx = max(d for _, d in xr)
    sy = max(d for _, d in yr)
    x0, x1, x2 = (n * (sx // d) for n, d in xr)
    y0, y1, y2 = (n * (sy // d) for n, d in yr)
    val = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    return (val > 0) - (val < 0)


def _on_segment_int(xs, ys, a, b, p):
    """True when `p` lies on the closed segment `[a, b]` (assuming collinearity)."""
    ax, ay = xs[a], ys[a]
    bx, by = xs[b], ys[b]
    px, py = xs[p], ys[p]
    return (min(ax, bx) <= px <= max(ax, bx)
            and min(ay, by) <= py <= max(ay, by))


def _segments_intersect_int(xs, ys, a, b, c, d):
    """Exact closed-segment intersection test for `[a, b]` and `[c, d]`."""
    ax, ay, bx, by = xs[a], ys[a], xs[b], ys[b]
    cx, cy, dx, dy = xs[c], ys[c], xs[d], ys[d]
    if (max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx)
            or max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by)):
        return False

    o1 = _orient2d_int(xs, ys, a, b, c)
    o2 = _orient2d_int(xs, ys, a, b, d)
    o3 = _orient2d_int(xs, ys, c, d, a)
    o4 = _orient2d_int(xs, ys, c, d, b)

    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if o1 == 0 and _on_segment_int(xs, ys, a, b, c):
        return True
    if o2 == 0 and _on_segment_int(xs, ys, a, b, d):
        return True
    if o3 == 0 and _on_segment_int(xs, ys, c, d, a):
        return True
    if o4 == 0 and _on_segment_int(xs, ys, c, d, b):
        return True
    return False


def _point_in_closed_triangle_int(xs, ys, a, b, c, p):
    """Exact test: `p` inside or on the boundary of strictly CCW triangle `(a, b, c)`."""
    return (_orient2d_int(xs, ys, a, b, p) >= 0
            and _orient2d_int(xs, ys, b, c, p) >= 0
            and _orient2d_int(xs, ys, c, a, p) >= 0)


def _normalized_points(points):
    """Isotropic scaled coordinates in `[-1, 1]` for ear quality tie-breaking only."""
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    # Use half-differences to avoid overflow on extreme coordinates.
    half_dx = 0.5 * max_x - 0.5 * min_x
    half_dy = 0.5 * max_y - 0.5 * min_y
    half_span = max(half_dx, half_dy)
    if not (half_span > 0.0 and math.isfinite(half_span)):
        return None
    cx = 0.5 * min_x + 0.5 * max_x
    cy = 0.5 * min_y + 0.5 * max_y
    return [((x - cx) / half_span, (y - cy) / half_span) for x, y in points]


def _ear_quality(norm_pts, a, b, c):
    """Isotropic triangle shape quality in `[0, 1]` (mean ratio, higher is better)."""
    if norm_pts is None:
        return 0.0
    ax, ay = norm_pts[a]
    bx, by = norm_pts[b]
    cx, cy = norm_pts[c]
    abx, aby = bx - ax, by - ay
    bcx, bcy = cx - bx, cy - by
    cax, cay = ax - cx, ay - cy
    area2 = abx * (cy - ay) - aby * (cx - ax)
    denom = abx * abx + aby * aby + bcx * bcx + bcy * bcy + cax * cax + cay * cay
    if not (area2 > 0.0 and denom > 0.0 and math.isfinite(area2) and math.isfinite(denom)):
        return 0.0
    return area2 / denom


def _midpoint(pa, pb):
    """Overflow-safe midpoint of two 2D float points."""
    dx = pb[0] - pa[0]
    dy = pb[1] - pa[1]
    mx = pa[0] + 0.5 * dx if math.isfinite(dx) else 0.5 * pa[0] + 0.5 * pb[0]
    my = pa[1] + 0.5 * dy if math.isfinite(dy) else 0.5 * pa[1] + 0.5 * pb[1]
    if not (math.isfinite(mx) and math.isfinite(my)):
        raise ModelError("refinement midpoint overflowed floating-point range")
    if (mx, my) == pa or (mx, my) == pb:
        raise ModelError("refinement collapsed an edge in floating-point precision")
    return (mx, my)


def _safe_int_label(value):
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1000:
        return f"<int({value.bit_length()} bits)>"
    return repr(value)


def _validate_non_negative_int(value, name, *, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelError(f"{name} must be a non-negative integer, got {_safe_int_label(value)}")
    if maximum is not None and value > maximum:
        raise ModelError(f"{name}={_safe_int_label(value)} exceeds limit {maximum}")
    return value


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelError(f"{name} must be a positive integer, got {_safe_int_label(value)}")
    return value


def _validate_boundaries(boundaries, n_edges):
    if boundaries is None:
        return None
    if not isinstance(boundaries, Mapping):
        raise ModelError("boundaries must be a mapping of group names to edge indices")
    validated = {}
    for name, edge_ids in boundaries.items():
        if not isinstance(name, str) or not name:
            raise ModelError("boundary group name must be a non-empty string")
        seen = set()
        group = []
        for raw in _iter_ordered(edge_ids, f"edge indices for group {name!r}"):
            idx = _check.index(raw, n_edges, f"boundary edge of group {name!r}")
            if idx in seen:
                raise ModelError(f"duplicate boundary edge index {idx} in group {name!r}")
            seen.add(idx)
            group.append(idx)
        validated[name] = group
    return validated


def _validate_simple_polygon(xs, ys):
    """Validate that `(xs, ys)` is a simple 2D polygon and return `is_ccw`."""
    n = len(xs)
    seen = {}
    for i in range(n):
        key = (xs[i], ys[i])
        if key in seen:
            prev = seen[key]
            if prev == 0 and i == n - 1:
                raise ModelError(
                    "closing vertex repeats vertex 0; pass open contour without repeating the first vertex"
                )
            raise ModelError(f"duplicate vertex at indices {prev} and {i}")
        seen[key] = i

    # Reject 180-degree backtracking (0-degree interior spikes) while allowing
    # straight-through collinear vertices on a boundary segment.
    for i in range(n):
        p = (i - 1) % n
        q = (i + 1) % n
        if _orient2d_int(xs, ys, p, i, q) == 0:
            dot = (xs[i] - xs[p]) * (xs[q] - xs[i]) + (ys[i] - ys[p]) * (ys[q] - ys[i])
            if dot <= 0:
                raise ModelError(f"overlapping or backtracking consecutive edges at vertex {i}")

    # Reject any intersection or touching between non-adjacent edges.
    for i in range(n):
        i_next = (i + 1) % n
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            j_next = (j + 1) % n
            if _segments_intersect_int(xs, ys, i, i_next, j, j_next):
                raise ModelError(f"self-intersecting or touching polygon edges {i} and {j}")

    two_area = 0
    for i in range(n):
        j = (i + 1) % n
        two_area += xs[i] * ys[j] - ys[i] * xs[j]
    if two_area == 0:
        raise ModelError("degenerate polygon with zero area")
    return two_area > 0


def _triangulate_ear_clipping(xs, ys, ring, norm_pts):
    """Deterministic quality-guided ear clipping on a CCW simple polygon ring."""
    m = len(ring)
    if m == 3:
        a, b, c = ring
        if _orient2d_int(xs, ys, a, b, c) <= 0:
            raise ModelError("degenerate or inverted polygon triangle")
        return [(a, b, c)]

    # Doubly-linked list over active vertex indices (original 0..n-1).
    prev_of = {}
    next_of = {}
    for pos, v in enumerate(ring):
        prev_of[v] = ring[(pos - 1) % m]
        next_of[v] = ring[(pos + 1) % m]

    active = list(ring)
    active_set = set(ring)
    # blocker[v] == -1: valid ear; -2: non-convex; >= 0: vertex index inside triangle.
    blocker = {}
    quality = {}

    def evaluate(v):
        a = prev_of[v]
        c = next_of[v]
        if _orient2d_int(xs, ys, a, v, c) <= 0:
            blocker[v] = -2
            quality[v] = -1.0
            return
        min_x = min(xs[a], xs[v], xs[c])
        max_x = max(xs[a], xs[v], xs[c])
        min_y = min(ys[a], ys[v], ys[c])
        max_y = max(ys[a], ys[v], ys[c])
        for p in active:
            if p == a or p == v or p == c or p not in active_set:
                continue
            px, py = xs[p], ys[p]
            if min_x <= px <= max_x and min_y <= py <= max_y:
                if _point_in_closed_triangle_int(xs, ys, a, v, c, p):
                    blocker[v] = p
                    quality[v] = -1.0
                    return
        blocker[v] = -1
        quality[v] = _ear_quality(norm_pts, a, v, c)

    for v in active:
        evaluate(v)

    cells = []
    remaining = m
    while remaining > 3:
        best_v = None
        best_key = None
        for v in active:
            if v not in active_set or blocker[v] != -1:
                continue
            key = (quality[v], -v)
            if best_key is None or key > best_key:
                best_key = key
                best_v = v
        if best_v is None:
            raise ModelError("triangulation failed: no valid ear found for polygon")

        a = prev_of[best_v]
        c = next_of[best_v]
        cells.append((a, best_v, c))

        active_set.remove(best_v)
        next_of[a] = c
        prev_of[c] = a
        remaining -= 1

        if remaining == 3:
            break

        # Compact active list occasionally to keep scans tight.
        if len(active) > 2 * remaining:
            active = [v for v in active if v in active_set]

        # Re-evaluate only vertices whose neighborhood or blocker changed.
        to_update = [a, c]
        for v in active:
            if v in active_set and v != a and v != c and blocker[v] == best_v:
                to_update.append(v)
        for v in to_update:
            evaluate(v)

    # Final triangle: walk 3 remaining vertices in CCW order from smallest active vertex.
    start = min(active_set)
    b = next_of[start]
    c = next_of[b]
    if _orient2d_int(xs, ys, start, b, c) <= 0:
        raise ModelError("triangulation ended with a degenerate or inverted triangle")
    cells.append((start, b, c))
    return cells


def _refine_uniform(points, cells, boundary_groups, levels):
    """Uniform 1-to-4 conforming refinement preserving CCW cells and boundary facets."""
    pts = list(points)
    seen_coords = set(pts)
    tris = list(cells)
    groups = {name: list(facets) for name, facets in boundary_groups.items()}

    for _ in range(levels):
        midpoints = {}

        def get_mid(u, v):
            key = (u, v) if u < v else (v, u)
            mid = midpoints.get(key)
            if mid is None:
                mid_pt = _midpoint(pts[u], pts[v])
                if mid_pt in seen_coords:
                    raise ModelError(
                        "refinement produced coincident node coordinates in floating-point precision"
                    )
                mid = len(pts)
                pts.append(mid_pt)
                seen_coords.add(mid_pt)
                midpoints[key] = mid
            return mid

        next_tris = []
        for a, b, c in tris:
            mab = get_mid(a, b)
            mbc = get_mid(b, c)
            mca = get_mid(c, a)
            sub = (
                (a, mab, mca),
                (mab, b, mbc),
                (mca, mbc, c),
                (mab, mbc, mca),
            )
            for t in sub:
                if _exact_orient2d_floats(pts[t[0]], pts[t[1]], pts[t[2]]) <= 0:
                    raise ModelError(
                        f"refinement produced a degenerate or inverted triangle {t}"
                    )
                next_tris.append(t)

        next_groups = {}
        for name, facets in groups.items():
            refined = []
            for u, v in facets:
                key = (u, v) if u < v else (v, u)
                m = midpoints[key]
                refined.append((u, m))
                refined.append((m, v))
            next_groups[name] = refined

        tris = next_tris
        groups = next_groups

    return pts, tris, groups


def polygon(
    vertices,
    *,
    boundaries=None,
    refine=0,
    holes=None,
    max_vertices=DEFAULT_MAX_VERTICES,
    max_cells=DEFAULT_MAX_CELLS,
):
    """Build a conforming 2D T3 `Mesh` from a simple polygonal contour.

    Parameters
    ----------
    vertices:
        Ordered iterable of `(x, y)` coordinates in metres (SI). Both convex
        and concave simple contours are accepted, in CCW or CW order. Do not
        repeat the first vertex at the end.
    boundaries:
        Optional mapping `{group_name: [edge_index, ...]}` where edge `i` is
        the contour segment connecting `vertices[i]` and `vertices[(i + 1) % n]`.
        Edge indices and their order are preserved even when the input contour
        is CW and reversed internally to CCW. When `None`, a single group
        `"boundary"` containing all exterior facets in CCW order is created.
    refine:
        Number of uniform 1-to-4 conforming refinement passes (`0 <= refine <= 12`).
    holes:
        Not supported. Passing any non-empty `holes` raises `ModelError` rather
        than silently filling interior voids.
    max_vertices:
        Upper bound on input contour vertices enforced before triangulation.
    max_cells:
        Upper bound on final triangle count `(n - 2) * 4**refine` enforced
        before triangulation and refinement allocations.
    """
    if holes is not None:
        if isinstance(holes, (str, bytes, bytearray, Mapping, Set)):
            raise ModelError("polygons with holes are not supported")
        try:
            hole_iter = iter(holes)
        except TypeError:
            raise ModelError("polygons with holes are not supported") from None
        sentinel = object()
        if next(hole_iter, sentinel) is not sentinel:
            raise ModelError("use polygon_with_holes() for polygons with holes")

    max_vertices = _validate_positive_int(max_vertices, "max_vertices")
    max_cells = _validate_positive_int(max_cells, "max_cells")
    refine = _validate_non_negative_int(refine, "refine", maximum=MAX_REFINE)

    raw_vertices = []
    for item in _iter_ordered(vertices, "vertices"):
        if len(raw_vertices) >= max_vertices:
            raise ModelError(f"polygon vertex count exceeds max_vertices={max_vertices}")
        coords = tuple(islice(_iter_ordered(item, "vertex"), 3))
        if len(coords) != 2:
            raise ModelError("each polygon vertex must have exactly 2 coordinates")
        raw_vertices.append((
            _check.number(coords[0], "coordinate"),
            _check.number(coords[1], "coordinate"),
        ))

    n = len(raw_vertices)
    if n < 3:
        raise ModelError(f"polygon needs at least 3 vertices, got {n}")

    # Enforce cost limit on final cell count BEFORE triangulation or refinement allocation.
    final_cells = (n - 2) * (1 << (2 * refine))
    if final_cells > max_cells:
        raise ModelError(
            f"polygon with {n} vertices and refine={refine} requires {final_cells} cells, "
            f"exceeding max_cells={max_cells}"
        )

    validated_boundaries = _validate_boundaries(boundaries, n)

    xs, ys = _exact_scale_coords(raw_vertices)
    is_ccw = _validate_simple_polygon(xs, ys)

    # Keep original vertex indices 0..n-1; only orient the ring CCW for triangulation.
    ring = list(range(n)) if is_ccw else [0] + list(range(n - 1, 0, -1))
    norm_pts = _normalized_points(raw_vertices)
    cells = _triangulate_ear_clipping(xs, ys, ring, norm_pts)

    # Map original edge index `e` (between vertex `e` and `(e + 1) % n`) to its
    # CCW-oriented exterior facet so outward normals are always `(dy, -dx)`.
    if is_ccw:
        edge_facet = [(e, (e + 1) % n) for e in range(n)]
    else:
        edge_facet = [((e + 1) % n, e) for e in range(n)]

    if validated_boundaries is None:
        ccw_order = range(n) if is_ccw else range(n - 1, -1, -1)
        boundary_groups = {"boundary": [edge_facet[e] for e in ccw_order]}
    else:
        boundary_groups = {
            name: [edge_facet[e] for e in edge_ids]
            for name, edge_ids in validated_boundaries.items()
        }

    return _finish_mesh(raw_vertices, cells, boundary_groups, refine)


def _finish_mesh(raw_vertices, cells, boundary_groups, refine):
    if refine > 0:
        points, cells, boundary_groups = _refine_uniform(
            raw_vertices, cells, boundary_groups, refine
        )
    else:
        points = raw_vertices

    mesh = Mesh(points, cells, boundaries=boundary_groups)
    # Reject meshes whose triangle area overflows or underflows binary64.
    for i in range(len(mesh.cells)):
        area = mesh.signed_measure(i)
        if not (area > 0.0 and math.isfinite(area)):
            raise ModelError(
                f"triangle {i} area is not representable as a positive binary64 float"
            )
    return mesh


def _hole_groups(boundaries, outer_groups, contours):
    if boundaries is None:
        return {}
    if not isinstance(boundaries, Mapping):
        raise ModelError("hole_boundaries must be a mapping")
    groups = {}
    for name, pairs in boundaries.items():
        if not isinstance(name, str) or not name:
            raise ModelError("hole boundary group name must be a non-empty string")
        if name in outer_groups:
            raise ModelError(f"duplicate outer and hole boundary group {name!r}")
        seen = set()
        group = []
        for pair in _iter_ordered(pairs, f"hole edges for {name!r}"):
            ids = tuple(islice(_iter_ordered(pair, "hole edge pair"), 3))
            if len(ids) != 2:
                raise ModelError("hole edge must be a (hole index, edge index) pair")
            h, e = ids
            _validate_non_negative_int(h, "hole index", maximum=len(contours) - 2)
            _validate_non_negative_int(e, "hole edge index", maximum=len(contours[h + 1]) - 1)
            if ids in seen:
                raise ModelError(f"duplicate hole edge {ids} in group {name!r}")
            seen.add(ids)
            group.append(ids)
        groups[name] = group
    return groups


def polygon_with_holes(
    outer,
    holes=(),
    *,
    outer_boundaries=None,
    hole_boundaries=None,
    refine=0,
    max_vertices=DEFAULT_MAX_VERTICES,
    max_cells=DEFAULT_MAX_CELLS,
):
    """Mesh an open outer contour and disjoint, strictly interior open holes in metres.

    Either winding is accepted. Original node IDs follow input order, outer first.
    Outer groups select input edge indices and hole groups select (hole, edge)
    pairs. Facets always have material on the left. With neither mapping supplied,
    groups are outer, hole_i, holes (when present), and boundary (all facets).
    Input vertices and final cells are capped before triangulation.
    """
    from ._polygon_holes import edges, orient_rings, triangulate

    _validate_positive_int(max_vertices, "max_vertices")
    _validate_positive_int(max_cells, "max_cells")
    _validate_non_negative_int(refine, "refine", maximum=MAX_REFINE)
    points = []
    contours = []

    def read_ring(values, label):
        start = len(points)
        for vertex in _iter_ordered(values, label):
            if len(points) >= max_vertices:
                raise ModelError(f"polygon vertex count exceeds max_vertices={_safe_int_label(max_vertices)}")
            coords = tuple(islice(_iter_ordered(vertex, "vertex"), 3))
            if len(coords) != 2:
                raise ModelError(f"each {label} vertex must have exactly 2 coordinates")
            try:
                points.append(tuple(_check.number(x, "coordinate") for x in coords))
            except ModelError:
                raise
            except (ValueError, OverflowError) as exc:
                raise ModelError(f"invalid {label} coordinate") from exc
        if len(points) - start < 3:
            raise ModelError(f"{label} needs at least 3 vertices")
        contours.append(range(start, len(points)))

    read_ring(outer, "outer")
    for i, hole in enumerate(_iter_ordered(holes, "holes")):
        read_ring(hole, f"hole {i}")
    count = (len(points) + 2 * (len(contours) - 1) - 2) << (2 * refine)
    if count > max_cells:
        raise ModelError(f"polygon requires {count} cells, exceeding max_cells={_safe_int_label(max_cells)}")

    try:
        exterior = _validate_boundaries(outer_boundaries, len(contours[0])) or {}
    except ModelError:
        raise
    except (ValueError, OverflowError) as exc:
        raise ModelError("invalid outer boundary index") from exc
    interior = _hole_groups(hole_boundaries, exterior, contours)
    xs, ys = _exact_scale_coords(points)
    rings, forward = orient_rings(xs, ys, contours)

    def facet(i, e):
        ids = contours[i]
        a, b = ids[e], ids[(e + 1) % len(ids)]
        return (a, b) if forward[i] else (b, a)

    if outer_boundaries is None and hole_boundaries is None:
        groups = {"outer": list(edges(rings[0]))}
        all_holes = []
        for i, ring in enumerate(rings[1:]):
            groups[f"hole_{i}"] = list(edges(ring))
            all_holes.extend(groups[f"hole_{i}"])
        if all_holes:
            groups["holes"] = all_holes
        groups["boundary"] = groups["outer"] + all_holes
    else:
        groups = {name: [facet(0, e) for e in ids] for name, ids in exterior.items()}
        for name, pairs in interior.items():
            groups[name] = [facet(h + 1, e) for h, e in pairs]

    cells = triangulate(xs, ys, rings, _normalized_points(points))
    return _finish_mesh(points, cells, groups, refine)
