"""Deterministic Gmsh 2.2 T3 mesh generator for a notched three-point bending beam.

The concrete domain is the rectangle ``[-length/2, length/2] x [0, height]``
minus the open-bottom rectangular notch
``[-notch_width/2, notch_width/2] x [0, notch_depth]``.  All arguments are in
meters.  The notch is a real void: no node lies inside it and no triangle
covers it.

The mesh is a conforming structured tensor-product grid aligned with every
geometric landmark: the notch walls and crown, the outer edges, the two
bottom support abscissas ``+-span/2`` and the top loading abscissa ``x = 0``.
Each grid interval is subdivided so that every triangle edge is at most ``h``.
Reflection symmetry across ``x = 0`` is exact in the coordinates and
connectivity, and every triangle is counter-clockwise.

Physical groups:

- curves: ``bottom`` (bottom concrete face, excluding the notch opening),
  ``top``, ``left``, ``right`` and ``notch`` (both walls and the crown);
- surface: ``concrete``, covering all triangles.

The written file is ASCII Gmsh 2.2 and can be read with
``catory.read_gmsh(path)``.  The same arguments always produce identical
bytes.  Invalid arguments and meshes above the built-in size limit raise
``ValueError`` before coordinates or elements are allocated and before the
output file is created.
"""

import math
from pathlib import Path

BOUNDARY_GROUPS = ("bottom", "top", "left", "right", "notch")
SURFACE_GROUP = "concrete"
MAX_TRIANGLES = 500_000
MAX_GRID_CELLS = 1_000_000

_BOUNDARY_TAGS = {
    "bottom": 1,
    "top": 2,
    "left": 3,
    "right": 4,
    "notch": 5,
}
_SURFACE_TAG = 10


def _number(value, name):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a real number, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def _positive(value, name):
    result = _number(value, name)
    if not result > 0.0:
        raise ValueError(f"{name} must be greater than zero, got {result!r}")
    return result


def _segment_counts(bounds, step):
    """Number of intervals per segment, bounded before any allocation."""
    counts = []
    cap = MAX_TRIANGLES + 1
    for start, end in zip(bounds, bounds[1:]):
        ratio = (end - start) / step
        if not math.isfinite(ratio) or ratio > cap:
            counts.append(cap)
            continue
        # Avoid one extra interval when a ratio is an integer up to rounding.
        counts.append(max(1, math.ceil(ratio * (1.0 - 1e-12))))
    return counts


def _coordinates(bounds, counts):
    coordinates = [float(bounds[0])]
    for start, end, count in zip(bounds, bounds[1:], counts):
        for index in range(1, count):
            value = start + (end - start) * (index / count)
            if not value > coordinates[-1]:
                raise ValueError(
                    "geometry landmarks are too close to resolve at the "
                    "requested mesh size")
            coordinates.append(value)
        if not end > coordinates[-1]:
            raise ValueError(
                "geometry landmarks are too close to resolve at the "
                "requested mesh size")
        coordinates.append(end)
    return coordinates


def _format_number(value):
    value = float(value)
    if value == 0.0:
        value = 0.0  # normalize -0.0
    return repr(value)


def write_mesh(path, *, length, height, span, notch_width, notch_depth, h,
               platen_width=None):
    """Write the notched beam mesh to ``path`` as ASCII Gmsh 2.2.

    ``length``, ``height``, ``span``, ``notch_width``, ``notch_depth`` and
    ``h`` are positive finite numbers in meters.  The centered notch must fit
    below the top face (``notch_depth < height``), be narrower than the beam
    (``notch_width < length``), and leave both bottom supports on concrete
    outside the opening: ``notch_width < span <= length``.  The two supports
    are the bottom nodes at ``x = -span/2`` and ``x = +span/2``; the top
    loading node is at ``x = 0``, ``y = height``.  ``h`` bounds every triangle
    edge. Optional platen_width places columns at both platen edges.
    Raises ``ValueError`` for invalid input or if the requested mesh
    would exceed the built-in size limit.
    """
    length = _positive(length, "length")
    height = _positive(height, "height")
    span = _positive(span, "span")
    notch_width = _positive(notch_width, "notch_width")
    notch_depth = _positive(notch_depth, "notch_depth")
    h = _positive(h, "h")

    if notch_depth >= height:
        raise ValueError(
            f"notch_depth must be less than height, got {notch_depth!r} >= {height!r}")
    if notch_width >= length:
        raise ValueError(
            f"notch_width must be less than length, got {notch_width!r} >= {length!r}")
    if span > length:
        raise ValueError(
            f"span must not exceed length, got {span!r} > {length!r}")
    if span <= notch_width:
        raise ValueError(
            f"span must be greater than notch_width so supports lie on concrete, "
            f"got {span!r} <= {notch_width!r}")

    half_length = length / 2.0
    half_span = span / 2.0
    half_width = notch_width / 2.0
    if not (half_width > 0.0 and half_span > half_width and half_length >= half_span):
        raise ValueError(
            "beam landmarks collapse after halving; dimensions are too close "
            "or too small to resolve")

    # Each rectangle diagonal must not exceed h: sides are at most h / sqrt(2).
    # The tiny margin keeps rounded coordinates strictly below h.
    target = (h / math.sqrt(2.0)) * (1.0 - 1e-12)
    positive_landmarks = []
    landmarks = [half_width, half_span, half_length]
    if platen_width is not None:
        edge = _positive(platen_width, "platen_width") / 2
        if not half_width <= edge <= half_length:
            raise ValueError("platen_width must lie between notch_width and length")
        landmarks.append(edge)
    for value in sorted(landmarks):
        if not positive_landmarks or value != positive_landmarks[-1]:
            positive_landmarks.append(value)
    x_counts = _segment_counts([0.0] + positive_landmarks, target)
    y_counts = _segment_counts([0.0, notch_depth, height], target)

    nx = 2 * sum(x_counts)
    ny = sum(y_counts)
    notch_columns = 2 * x_counts[0]
    notch_rows = y_counts[0]
    grid_cells = nx * ny
    rectangles = grid_cells - notch_columns * notch_rows
    triangles = 2 * rectangles
    if grid_cells > MAX_GRID_CELLS or triangles > MAX_TRIANGLES:
        raise ValueError(
            f"mesh size limit exceeded for h={h!r}: estimated {triangles} "
            f"triangles on {grid_cells} grid cells (limits {MAX_TRIANGLES} "
            f"triangles and {MAX_GRID_CELLS} grid cells)")

    positive = _coordinates([0.0] + positive_landmarks, x_counts)
    xs = [-value for value in reversed(positive[1:])] + positive
    ys = _coordinates([0.0, notch_depth, height], y_counts)

    grid_cells_list = []
    used = set()
    for j in range(ny):
        y0, y1 = ys[j], ys[j + 1]
        ymid = 0.5 * (y0 + y1)
        for i in range(nx):
            x0, x1 = xs[i], xs[i + 1]
            xmid = 0.5 * (x0 + x1)
            if abs(xmid) < half_width and ymid < notch_depth:
                continue
            a = (i, j)
            b = (i + 1, j)
            c = (i + 1, j + 1)
            d = (i, j + 1)
            if xmid > 0.0:
                # Mirror-order diagonals keep the triangulation exactly
                # symmetric across x = 0.
                grid_cells_list.append((a, b, c))
                grid_cells_list.append((a, c, d))
            else:
                grid_cells_list.append((a, b, d))
                grid_cells_list.append((b, c, d))
            used.update((a, b, c, d))

    keys = sorted(used, key=lambda key: (key[1], key[0]))
    node_id = {key: index for index, key in enumerate(keys, 1)}
    points = [(xs[i], ys[j]) for i, j in keys]
    cells = [tuple(node_id[key] for key in triangle)
             for triangle in grid_cells_list]

    edge_counts = {}
    for cell in cells:
        for u, v in ((cell[0], cell[1]), (cell[1], cell[2]), (cell[2], cell[0])):
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    groups = {name: [] for name in BOUNDARY_GROUPS}
    for edge in sorted(edge for edge, count in edge_counts.items() if count == 1):
        u, v = edge
        p, q = points[u - 1], points[v - 1]
        if p[1] == 0.0 and q[1] == 0.0:
            groups["bottom"].append(edge)
        elif p[1] == height and q[1] == height:
            groups["top"].append(edge)
        elif p[0] == -half_length and q[0] == -half_length:
            groups["left"].append(edge)
        elif p[0] == half_length and q[0] == half_length:
            groups["right"].append(edge)
        elif ((p[0] == -half_width and q[0] == -half_width
               and p[1] <= notch_depth and q[1] <= notch_depth)
              or (p[0] == half_width and q[0] == half_width
                  and p[1] <= notch_depth and q[1] <= notch_depth)
              or (p[1] == notch_depth and q[1] == notch_depth
                  and min(p[0], q[0]) >= -half_width
                  and max(p[0], q[0]) <= half_width)):
            groups["notch"].append(edge)
        else:  # pragma: no cover - the tensor grid cannot leave other edges
            raise RuntimeError(f"unclassified exterior edge {edge} at {p}, {q}")

    physical = [(1, _BOUNDARY_TAGS[name], name) for name in BOUNDARY_GROUPS]
    physical.append((2, _SURFACE_TAG, SURFACE_GROUP))
    element_count = sum(len(edges) for edges in groups.values()) + len(cells)

    output = Path(path)
    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        stream.write(f"$PhysicalNames\n{len(physical)}\n")
        for dimension, tag, name in physical:
            stream.write(f'{dimension} {tag} "{name}"\n')
        stream.write("$EndPhysicalNames\n")
        stream.write(f"$Nodes\n{len(points)}\n")
        for index, (x, y) in enumerate(points, 1):
            stream.write(
                f"{index} {_format_number(x)} {_format_number(y)} 0.0\n")
        stream.write("$EndNodes\n")
        stream.write(f"$Elements\n{element_count}\n")
        element_id = 1
        for name in BOUNDARY_GROUPS:
            tag = _BOUNDARY_TAGS[name]
            for u, v in groups[name]:
                stream.write(f"{element_id} 1 2 {tag} {tag} {u} {v}\n")
                element_id += 1
        for a, b, c in cells:
            stream.write(
                f"{element_id} 2 2 {_SURFACE_TAG} {_SURFACE_TAG} {a} {b} {c}\n")
            element_id += 1
        stream.write("$EndElements\n")
