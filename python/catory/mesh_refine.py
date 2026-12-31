"""Uniform mesh refinement and conforming cross-family conversions.

Everything here is pure Python standard library.  Every public function is
strictly read-only on its input mesh and returns a new validated mesh instance
or raises :class:`~catory.errors.ModelError`.

Refinement uses exact rational midpoints (``fractions.Fraction``) before
rounding the new coordinates to binary64.  This keeps midpoint creation free
of ``(a + b)`` overflow near ``1e307`` and exact for translations near
``2**52``.

Conversions
-----------
``q4_to_t3`` splits each quadrilateral along its shorter diagonal and fall
back to the other diagonal when the shorter one produces an inverted or
degenerate triangle on a concave quadrilateral.

``h8_to_t4`` produces **12 positively oriented T4 tetrahedra per H8
hexahedron**: one new center node per hex and two center-to-face tetrahedra
per hex face.  Every quadrilateral face is split along the diagonal incident
to the minimum global vertex index of that face.  Because the shared face has
the same four global vertex indices on both adjacent hexes, both cells pick
the exact same diagonal, so the decomposition is conforming on any
unstructured H8 mesh with no diagonal-parity conflicts.  For every hex the
12 tetrahedra reproduce the hexahedron volume (planar-faced hexes) and every
child tetrahedron has strictly positive signed volume (checked exactly).
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from itertools import combinations, product
import math

from . import _check
from .errors import ModelError
from .h8 import MeshH8, _validate_mesh_h8
from .mesh import Mesh, _exact_determinant
from .q4 import MeshQ4, _validate_mesh_q4
from .quality_elements import _fraction_binary_exponent, _h8_jacobian_bounds

MAX_REFINEMENT_LEVELS = 4
MAX_OUTPUT_CELLS = 200_000

_T3_FACTOR = 4
_T4_FACTOR = 8
_Q4_FACTOR = 4
_H8_FACTOR = 8

_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))

# VTK_HEXAHEDRON local signs in (xi, eta, zeta) order.
_H8_SIGNS = (
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
)
_H8_INDEX_BY_SIGN = {sign: index for index, sign in enumerate(_H8_SIGNS)}
_H8_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_H8_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)

# Octahedron faces inside a red-refined tetrahedron.  Local midpoint order is
# (m01, m12, m20, m03, m13, m23).
_OCTAHEDRON_FACES = (
    (0, 1, 2), (0, 4, 3), (2, 5, 3), (1, 4, 5),
    (0, 2, 3), (0, 1, 4), (2, 1, 5), (3, 4, 5),
)
_OCTAHEDRON_DIAGONALS = ((0, 5), (1, 3), (2, 4))


def _safe_label(value):
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1000:
        return f"<int({value.bit_length()} bits)>"
    return repr(value)


def _validate_levels(levels):
    if isinstance(levels, bool) or not isinstance(levels, int):
        raise ModelError(
            "levels must be an integer between 1 and "
            f"{MAX_REFINEMENT_LEVELS}, got {_safe_label(levels)}")
    if not 1 <= levels <= MAX_REFINEMENT_LEVELS:
        raise ModelError(
            "levels must be between 1 and "
            f"{MAX_REFINEMENT_LEVELS}, got {_safe_label(levels)}")
    return int(levels)


def _check_output_cells(n_cells, factor, levels, label):
    final_cells = n_cells * (factor ** levels)
    if final_cells > MAX_OUTPUT_CELLS:
        raise ModelError(
            f"{label}: {n_cells} cells at {levels} level(s) would produce "
            f"{final_cells} cells, exceeding MAX_OUTPUT_CELLS="
            f"{MAX_OUTPUT_CELLS}")
    return final_cells


def _exact_average(coords):
    """Exact rational average of points, rounded once to binary64.

    Refuse a midpoint whenever rounding its exact rational coordinates to
    binary64 distorts the local geometry by more than a relative
    ``1e-12`` of the parent span (for example near ``2**52``).
    """
    count = len(coords)
    dim = len(coords[0])
    exact_points = [
        tuple(Fraction(point[axis]) for axis in range(dim))
        for point in coords
    ]
    totals = [Fraction(0) for _ in range(dim)]
    for point in exact_points:
        for axis in range(dim):
            totals[axis] += point[axis]
    spans = [
        max(point[axis] for point in exact_points)
        - min(point[axis] for point in exact_points)
        for axis in range(dim)
    ]
    max_coord_span = max(spans)
    tolerance = Fraction(1, 10**12) * max_coord_span
    result = []
    for axis, total in enumerate(totals):
        exact_value = total / count
        try:
            value = float(exact_value)
        except OverflowError:
            raise ModelError(
                "midpoint is outside the finite floating-point range") from None
        if not math.isfinite(value):
            raise ModelError(
                "midpoint is outside the finite floating-point range")
        if (max_coord_span > 0
                and abs(Fraction(value) - exact_value) > tolerance):
            raise ModelError(
                "refined midpoint cannot be represented accurately in "
                "binary64 without distorting geometry")
        result.append(value)
    return tuple(result)


def _exact_distance_sq(points, first, second):
    p = points[first]
    q = points[second]
    return sum(
        (Fraction(a) - Fraction(b)) ** 2 for a, b in zip(p, q)
    )


def _determinant_sign(points, nodes):
    num, _den = _exact_determinant([points[node] for node in nodes])
    return (num > 0) - (num < 0)


def _require_positive_simplex(points, nodes, label):
    num, _den = _exact_determinant([points[node] for node in nodes])
    if num == 0:
        raise ModelError(f"{label} produced a degenerate cell {nodes}")
    if num < 0:
        raise ModelError(f"{label} produced an inverted cell {nodes}")


def _positive_tet(points, nodes, label):
    """Return ``nodes`` oriented so its signed volume is strictly positive."""
    sign = _determinant_sign(points, nodes)
    if sign == 0:
        raise ModelError(f"{label} produced a degenerate tetrahedron {nodes}")
    if sign < 0:
        return (nodes[0], nodes[2], nodes[1], nodes[3])
    return tuple(nodes)


def _validate_simplex_mesh(mesh, dim, label):
    if not isinstance(mesh, Mesh):
        raise ModelError(f"{label} requires a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != dim:
        family = "T3" if dim == 2 else "T4"
        raise ModelError(f"{label} requires a {dim}D {family} Mesh")
    raw_points = mesh.points
    raw_cells = mesh.cells
    if (not isinstance(raw_points, (tuple, list))
            or not isinstance(raw_cells, (tuple, list))):
        raise ModelError("invalid mesh storage, rebuild the Mesh")
    if not raw_points:
        raise ModelError("the mesh has no point")
    if not raw_cells:
        raise ModelError("the mesh has no cell")
    points = []
    for point in raw_points:
        if not isinstance(point, (tuple, list)) or len(point) != dim:
            raise ModelError(f"{label} requires {dim}D points")
        points.append(tuple(
            _check.number(value, "coordinate") for value in point))
    n_points = len(points)
    cells = []
    seen = set()
    for index, cell in enumerate(raw_cells):
        if (isinstance(cell, (str, bytes, bytearray))
                or not isinstance(cell, (tuple, list))
                or len(cell) != dim + 1):
            raise ModelError(
                f"element {index} must be a "
                f"{dim + 1}-node simplex")
        nodes = tuple(_check.index(node, n_points, "node") for node in cell)
        if len(set(nodes)) != dim + 1:
            raise ModelError(f"duplicate node in element {index}")
        key = tuple(sorted(nodes))
        if key in seen:
            raise ModelError(f"duplicate element {index}")
        seen.add(key)
        num, _den = _exact_determinant([points[n] for n in nodes])
        if num == 0:
            raise ModelError(f"element {index} is degenerate")
        if num < 0:
            raise ModelError(f"element {index} is inverted")
        cells.append(nodes)

    facet_keys = {
        tuple(sorted(facet))
        for cell in cells
        for facet in combinations(cell, dim)
    }
    boundaries = _normalise_boundaries(mesh, dim, facet_keys)
    return points, cells, boundaries


def _normalise_boundaries(mesh, dim, facet_keys):
    raw = mesh.boundaries
    if not isinstance(raw, Mapping):
        raise ModelError("boundaries must be a mapping of group names to facets")
    result = {}
    for name, facets in raw.items():
        if not isinstance(name, str) or not name:
            raise ModelError("boundary group name must be a non-empty string")
        if isinstance(facets, (str, bytes, bytearray)):
            raise ModelError(
                f"facets of group {name!r} must be an iterable of facets")
        try:
            items = list(facets)
        except TypeError:
            raise ModelError(
                f"facets of group {name!r} must be an iterable of facets") from None
        group = []
        seen = set()
        for item in items:
            if (isinstance(item, (str, bytes, bytearray))
                    or not isinstance(item, (tuple, list))
                    or len(item) != dim):
                raise ModelError(
                    f"a facet of group {name!r} needs {dim} nodes")
            facet = tuple(_check.index(node, len(mesh.points), "node")
                          for node in item)
            if len(set(facet)) != dim:
                raise ModelError(
                    f"duplicate node in facet {facet} of group {name!r}")
            key = tuple(sorted(facet))
            if key in seen:
                raise ModelError(
                    f"duplicate facet {facet} in group {name!r}")
            if key not in facet_keys:
                raise ModelError(
                    f"boundary facet {facet} does not match any cell facet")
            seen.add(key)
            group.append(facet)
        result[name] = group
    return result


def _validate_q4_cells(points, cells, label):
    """Reject degenerate, inverted and concave Q4 elements exactly."""
    for index, cell in enumerate(cells):
        for corner in range(4):
            current = cell[corner]
            following = cell[(corner + 1) % 4]
            previous = cell[(corner - 1) % 4]
            num, _den = _exact_determinant(
                [points[current], points[following], points[previous]])
            if num == 0:
                raise ModelError(
                    f"{label}: element {index} is degenerate or collapsed")
            if num < 0:
                raise ModelError(
                    f"{label}: element {index} is inverted or concave "
                    "(non-positive Jacobian)")


def _h8_element_positive(points, cell, label):
    """Certified global positivity of an H8 element Jacobian determinant."""
    raw = [
        tuple(Fraction(value) for value in points[cell[k]])
        for k in range(8)
    ]
    centroid = tuple(
        sum((point[axis] for point in raw), Fraction(0)) / 8
        for axis in range(3)
    )
    centered = [
        tuple(point[axis] - centroid[axis] for axis in range(3))
        for point in raw
    ]
    extents = [
        max(point[axis] for point in centered)
        - min(point[axis] for point in centered)
        for axis in range(3)
    ]
    if all(extent == 0 for extent in extents):
        raise ModelError(f"{label}: degenerate H8 element")
    scaled = []
    for point in centered:
        row = []
        for axis in range(3):
            if extents[axis] > 0:
                exponent = _fraction_binary_exponent(extents[axis])
                value = float(point[axis] * (Fraction(2) ** -exponent))
            else:
                value = 0.0
            if not math.isfinite(value):
                raise ModelError(f"{label}: non-finite H8 coordinates")
            row.append(value)
        scaled.append(tuple(row))
    xs = [point[0] for point in scaled]
    ys = [point[1] for point in scaled]
    zs = [point[2] for point in scaled]
    try:
        min_lb, _min_sample, max_sample, max_ub, _min_est, _max_est = (
            _h8_jacobian_bounds(xs, ys, zs))
    except ModelError as exc:
        raise ModelError(f"{label}: {exc}") from None
    if max_sample <= 0.0 or not (min_lb > 1e-12 * max_ub):
        raise ModelError(
            f"{label}: inverted, folded or degenerate H8 element")


def _validate_h8_cells(points, cells, label):
    for index, cell in enumerate(cells):
        _h8_element_positive(points, cell, f"{label}: element {index}")


def _get_edge_midpoint(points, midpoints, first, second):
    key = (first, second) if first < second else (second, first)
    index = midpoints.get(key)
    if index is None:
        index = len(points)
        points.append(_exact_average((points[first], points[second])))
        midpoints[key] = index
    return index


def refine_t3(mesh: Mesh, levels: int = 1) -> Mesh:
    """Uniform 1-to-4 red refinement of a 2D T3 mesh.

    ``levels`` is in ``1..MAX_REFINEMENT_LEVELS``.  Shared edges reuse one
    midpoint node, every child triangle is strictly counter-clockwise, and
    each boundary group facet is split into two oriented sub-facets, so the
    new edge midpoints are added to the same group.
    """
    levels = _validate_levels(levels)
    points, cells, boundaries = _validate_simplex_mesh(mesh, 2, "refine_t3")
    _check_output_cells(len(cells), _T3_FACTOR, levels, "refine_t3")

    triangles = cells
    groups = boundaries
    for _ in range(levels):
        midpoints = {}
        next_triangles = []
        for a, b, c in triangles:
            m_ab = _get_edge_midpoint(points, midpoints, a, b)
            m_bc = _get_edge_midpoint(points, midpoints, b, c)
            m_ca = _get_edge_midpoint(points, midpoints, c, a)
            children = (
                (a, m_ab, m_ca),
                (m_ab, b, m_bc),
                (m_ca, m_bc, c),
                (m_ab, m_bc, m_ca),
            )
            for child in children:
                _require_positive_simplex(points, child, "refine_t3")
            next_triangles.extend(children)

        next_groups = {}
        for name, facets in groups.items():
            refined = []
            for u, v in facets:
                key = (u, v) if u < v else (v, u)
                midpoint = midpoints.get(key)
                if midpoint is None:
                    raise ModelError(
                        f"boundary facet {(u, v)} is not an edge of any cell")
                refined.append((u, midpoint))
                refined.append((midpoint, v))
            next_groups[name] = refined
        triangles = next_triangles
        groups = next_groups

    return Mesh(points, triangles, boundaries=groups)


def _octahedron_cycle(chosen):
    """Return the four equatorial midpoint indices around a chosen diagonal."""
    first, second = chosen
    remaining = [node for node in range(6) if node not in chosen]
    adjacency = {node: set() for node in remaining}
    for face in _OCTAHEDRON_FACES:
        if first in face:
            others = [node for node in face if node != first]
            if len(others) != 2 or any(
                    node in chosen for node in others):
                raise ModelError("invalid tetrahedral octahedron topology")
            a, b = others
            adjacency[a].add(b)
            adjacency[b].add(a)
    if any(len(neighbours) != 2 for neighbours in adjacency.values()):
        raise ModelError("invalid tetrahedral octahedron topology")
    start = min(remaining)
    cycle = [start]
    previous = None
    current = start
    while len(cycle) < 4:
        candidates = sorted(adjacency[current] - ({previous} if previous is not None else set()))
        if not candidates:
            raise ModelError("invalid tetrahedral octahedron topology")
        nxt = candidates[0]
        if nxt == start or nxt in cycle:
            raise ModelError("invalid tetrahedral octahedron topology")
        cycle.append(nxt)
        previous, current = current, nxt
    if start not in adjacency[current]:
        raise ModelError("invalid tetrahedral octahedron topology")
    return cycle


def refine_t4(mesh: Mesh, levels: int = 1) -> Mesh:
    """Uniform 1-to-8 Bey/red refinement of a 3D T4 mesh.

    Each tetrahedron spawns four corner tetrahedra and four interior
    octahedron tetrahedra.  The octahedron is split along the shortest of its
    three interior diagonals (ties broken deterministically by midpoint node
    indices).  Every child tetrahedron has strictly positive signed volume.
    Boundary group triangles are split into four oriented sub-triangles, so the
    new edge midpoints are propagated to the group.
    """
    levels = _validate_levels(levels)
    points, cells, boundaries = _validate_simplex_mesh(mesh, 3, "refine_t4")
    _check_output_cells(len(cells), _T4_FACTOR, levels, "refine_t4")

    tetrahedra = cells
    groups = boundaries
    for _ in range(levels):
        midpoints = {}
        next_tets = []
        for cell in tetrahedra:
            edge_midpoints = [
                _get_edge_midpoint(points, midpoints, cell[a], cell[b])
                for a, b in _TET_EDGES
            ]
            m01, m12, m20, m03, m13, m23 = edge_midpoints
            n0, n1, n2, n3 = cell
            corner_children = (
                (n0, m01, m20, m03),
                (m01, n1, m12, m13),
                (m20, m12, n2, m23),
                (m03, m13, m23, n3),
            )
            for child in corner_children:
                next_tets.append(_positive_tet(points, child, "refine_t4"))

            best = min(
                _OCTAHEDRON_DIAGONALS,
                key=lambda pair: (
                    _exact_distance_sq(
                        points,
                        edge_midpoints[pair[0]],
                        edge_midpoints[pair[1]]),
                    min(edge_midpoints[pair[0]], edge_midpoints[pair[1]]),
                    max(edge_midpoints[pair[0]], edge_midpoints[pair[1]]),
                ),
            )
            cycle = _octahedron_cycle(best)
            p = edge_midpoints[best[0]]
            q = edge_midpoints[best[1]]
            for index in range(4):
                u = edge_midpoints[cycle[index]]
                v = edge_midpoints[cycle[(index + 1) % 4]]
                next_tets.append(
                    _positive_tet(points, (p, q, u, v), "refine_t4"))

        next_groups = {}
        for name, facets in groups.items():
            refined = []
            for a, b, c in facets:
                edges = ((a, b), (b, c), (c, a))
                mids = []
                for first, second in edges:
                    key = (first, second) if first < second else (second, first)
                    midpoint = midpoints.get(key)
                    if midpoint is None:
                        raise ModelError(
                            f"boundary facet {(a, b, c)} is not a cell face")
                    mids.append(midpoint)
                m_ab, m_bc, m_ca = mids
                refined.extend((
                    (a, m_ab, m_ca),
                    (m_ab, b, m_bc),
                    (m_ca, m_bc, c),
                    (m_ab, m_bc, m_ca),
                ))
            next_groups[name] = refined
        tetrahedra = next_tets
        groups = next_groups

    return Mesh(points, tetrahedra, boundaries=groups)


def refine_q4(mesh: MeshQ4, levels: int = 1) -> MeshQ4:
    """Uniform 1-to-4 refinement of a 2D Q4 mesh.

    Edge midpoints are shared and one center node (the exact corner average)
    is created per element.  Every child quadrilateral is counter-clockwise
    with a strictly positive Jacobian.
    """
    levels = _validate_levels(levels)
    points, cells = _validate_mesh_q4(mesh)
    _validate_q4_cells(points, cells, "refine_q4")
    _check_output_cells(len(cells), _Q4_FACTOR, levels, "refine_q4")

    quads = cells
    for _ in range(levels):
        midpoints = {}
        next_quads = []
        for n0, n1, n2, n3 in quads:
            m01 = _get_edge_midpoint(points, midpoints, n0, n1)
            m12 = _get_edge_midpoint(points, midpoints, n1, n2)
            m23 = _get_edge_midpoint(points, midpoints, n2, n3)
            m30 = _get_edge_midpoint(points, midpoints, n3, n0)
            center = len(points)
            points.append(_exact_average((
                points[n0], points[n1], points[n2], points[n3])))
            children = (
                (n0, m01, center, m30),
                (m01, n1, m12, center),
                (center, m12, n2, m23),
                (m30, center, m23, n3),
            )
            for child in children:
                _validate_q4_cells(points, (child,), "refine_q4")
            next_quads.extend(children)
        quads = next_quads

    result = MeshQ4(points=tuple(points), cells=tuple(quads))
    _validate_q4_cells(result.points, result.cells, "refine_q4")
    return result


def refine_h8(mesh: MeshH8, levels: int = 1) -> MeshH8:
    """Uniform 1-to-8 refinement of a 3D H8 mesh.

    Shared edge midpoints and shared face centers are created once per unique
    edge/face; each element also gets its own center node.  Every child
    hexahedron keeps the positive orientation of its parent.
    """
    levels = _validate_levels(levels)
    points, cells = _validate_mesh_h8(mesh)
    _validate_h8_cells(points, cells, "refine_h8")
    _check_output_cells(len(cells), _H8_FACTOR, levels, "refine_h8")

    hexes = cells
    for _ in range(levels):
        edge_midpoints = {}
        face_centers = {}
        next_hexes = []
        for cell in hexes:
            for a, b in _H8_EDGES:
                _get_edge_midpoint(
                    points, edge_midpoints, cell[a], cell[b])
            for local_face in _H8_FACES:
                face_nodes = tuple(cell[k] for k in local_face)
                key = tuple(sorted(face_nodes))
                if key not in face_centers:
                    index = len(points)
                    points.append(_exact_average(
                        tuple(points[node] for node in key)))
                    face_centers[key] = index
            center = len(points)
            points.append(_exact_average(
                tuple(points[node] for node in cell)))
            vertices = {
                sign: cell[k] for k, sign in enumerate(_H8_SIGNS)
            }

            def resolve(coord):
                zero_axes = [axis for axis, value in enumerate(coord)
                             if value == 0]
                if not zero_axes:
                    return vertices[tuple(coord)]
                if len(zero_axes) == 1:
                    axis = zero_axes[0]
                    first = list(coord)
                    second = list(coord)
                    first[axis] = -1
                    second[axis] = 1
                    u = vertices[tuple(first)]
                    v = vertices[tuple(second)]
                    key = (u, v) if u < v else (v, u)
                    return edge_midpoints[key]
                if len(zero_axes) == 2:
                    nodes = []
                    first_axis, second_axis = zero_axes
                    for first_value in (-1, 1):
                        for second_value in (-1, 1):
                            candidate = list(coord)
                            candidate[first_axis] = first_value
                            candidate[second_axis] = second_value
                            nodes.append(vertices[tuple(candidate)])
                    return face_centers[tuple(sorted(nodes))]
                return center

            for octant in product((-1, 1), repeat=3):
                child = tuple(
                    resolve(tuple(
                        (octant[axis] + sign[axis]) // 2
                        for axis in range(3)))
                    for sign in _H8_SIGNS
                )
                _h8_element_positive(points, child, "refine_h8")
                next_hexes.append(child)
        hexes = next_hexes

    result = MeshH8(points=tuple(points), cells=tuple(hexes))
    _validate_h8_cells(result.points, result.cells, "refine_h8")
    return result


def q4_to_t3(mesh: MeshQ4) -> Mesh:
    """Split each CCW Q4 cell into two positively oriented T3 triangles.

    The shorter of the two diagonals is used first, with ``(0, 2)`` as the
    deterministic tie-break.  If that diagonal yields a non-positive triangle
    area (a concave quadrilateral), the other diagonal is tried; if neither
    diagonal yields two strictly positive triangles the mesh is refused.
    """
    points, cells = _validate_mesh_q4(mesh)
    final_cells = len(cells) * 2
    if final_cells > MAX_OUTPUT_CELLS:
        raise ModelError(
            f"q4_to_t3: {len(cells)} cells would produce {final_cells} "
            f"triangles, exceeding MAX_OUTPUT_CELLS={MAX_OUTPUT_CELLS}")

    triangles = []
    for index, cell in enumerate(cells):
        n0, n1, n2, n3 = cell
        for corner in range(4):
            current = cell[corner]
            following = cell[(corner + 1) % 4]
            previous = cell[(corner - 1) % 4]
            num, _den = _exact_determinant(
                [points[current], points[following], points[previous]])
            if num == 0:
                raise ModelError(
                    f"q4_to_t3: element {index} is degenerate "
                    "(zero corner Jacobian)")
        diagonal_02 = _exact_distance_sq(points, n0, n2)
        diagonal_13 = _exact_distance_sq(points, n1, n3)
        if diagonal_02 <= diagonal_13:
            order = (((n0, n1, n2), (n0, n2, n3)),
                     ((n1, n2, n3), (n1, n3, n0)))
        else:
            order = (((n1, n2, n3), (n1, n3, n0)),
                     ((n0, n1, n2), (n0, n2, n3)))
        chosen = None
        for candidate in order:
            if all(_determinant_sign(points, tri) > 0 for tri in candidate):
                chosen = candidate
                break
        if chosen is None:
            raise ModelError(
                f"q4_to_t3: element {index} cannot be split into two "
                "positive CCW triangles (degenerate, inverted or concave "
                "quadrilateral)")
        triangles.extend(chosen)

    return Mesh(points, triangles)


def h8_to_t4(mesh: MeshH8) -> Mesh:
    """Conforming 12-tetrahedron decomposition of each H8 hexahedron.

    One center node is added at the exact average of each hexahedron's eight
    corners.  Each of its six quadrilateral faces is split into two triangles
    along the diagonal incident to the minimum global vertex index of that
    face; each triangle with the hex center forms one T4 tetrahedron (12
    tetrahedra per H8).  Since adjacent hexes share the same four global face
    vertices, they choose the identical face diagonal, making the T4 mesh
    conforming on any unstructured H8 mesh with no hanging or crossed
    diagonals.  Every tetrahedron is oriented to have strictly positive signed
    volume.
    """
    points, cells = _validate_mesh_h8(mesh)
    _validate_h8_cells(points, cells, "h8_to_t4")
    final_cells = len(cells) * 12
    if final_cells > MAX_OUTPUT_CELLS:
        raise ModelError(
            f"h8_to_t4: {len(cells)} cells would produce {final_cells} "
            f"tetrahedra, exceeding MAX_OUTPUT_CELLS={MAX_OUTPUT_CELLS}")

    tetrahedra = []
    for index, cell in enumerate(cells):
        center = len(points)
        points.append(_exact_average(
            tuple(points[node] for node in cell)))
        for face in _H8_FACES:
            face_nodes = [cell[local] for local in face]
            minimum = min(face_nodes)
            position = face_nodes.index(minimum)
            first = (
                face_nodes[position],
                face_nodes[(position + 1) % 4],
                face_nodes[(position + 2) % 4],
            )
            second = (
                face_nodes[position],
                face_nodes[(position + 2) % 4],
                face_nodes[(position + 3) % 4],
            )
            for triangle in (first, second):
                tetrahedra.append(_positive_tet(
                    points,
                    (center, triangle[0], triangle[1], triangle[2]),
                    f"h8_to_t4 element {index}",
                ))

    result = Mesh(points, tetrahedra)
    for index, cell in enumerate(result.cells):
        if _determinant_sign(result.points, cell) <= 0:
            raise ModelError(
                f"h8_to_t4 produced a non-positive tetrahedron at {index}")
    return result
