"""Simplex meshes: triangles (T3) in 2D, tetrahedra (T4) in 3D.

Indices are 0-based. A boundary group is a named list of facets (edges in 2D,
triangles in 3D), each a tuple of node indices.
"""

from collections import Counter
from collections.abc import Mapping, Set
from itertools import combinations, permutations
import math
import operator

from . import _check
from .errors import ModelError

# Local facets of a positively oriented cell, ordered so that the normal points out.
_FACETS = {
    2: ((0, 1), (1, 2), (2, 0)),
    3: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
}


def _items(values, name):
    try:
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError
        return iter(values)
    except TypeError:
        raise ModelError(f"{name} must be an iterable of numeric values or tuples") from None


def _exact_determinant(vertices):
    """Exact signed 2*area (2D) or 6*volume (3D) as integer `(num, den)`."""
    edges = []
    den = 1
    for axis in zip(*vertices):
        ratios = [float(x).as_integer_ratio() for x in axis]
        scale = max(d for _, d in ratios)
        origin, *others = [n * (scale // d) for n, d in ratios]
        edges.append([x - origin for x in others])
        den *= scale
    if len(edges) == 2:
        (a, b), (c, d) = edges
        return a * d - b * c, den
    (a, b, c), (d, e, f), (g, h, i) = edges
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g), den


def _scaled_edges(points, nodes):
    base = points[nodes[0]]
    edges = [tuple(q - p for p, q in zip(base, points[n])) for n in nodes[1:]]
    size = max(abs(x) for edge in edges for x in edge)
    if not (size > 0 and math.isfinite(size)):
        raise ModelError(f"degenerate or non-finite geometry at nodes {nodes}")
    return size, [tuple(x / size for x in edge) for edge in edges]


def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


class Mesh:
    """`points` [(x, y[, z])] in m, `cells` [(n0, n1, n2[, n3])], `boundaries` {name: [facet]}."""

    def __init__(self, points, cells, boundaries=None):
        points = [tuple(_items(p, "point")) for p in _items(points, "points")]
        if not points or len(points[0]) not in (2, 3):
            raise ModelError("points must be a non-empty list of 2D or 3D coordinates")
        self.dim = len(points[0])
        if any(len(p) != self.dim for p in points):
            raise ModelError("all points must have the same dimension")
        self.points = [tuple(_check.number(v, "coordinate") for v in p) for p in points]
        self.cells = []
        seen = set()
        for item in _items(cells, "cells"):
            cell = self._nodes(item, self.dim + 1, "cell")
            key = tuple(sorted(cell))
            if key in seen:
                raise ModelError(f"duplicate cell {cell}")
            seen.add(key)
            self._check_cell_geometry(cell)
            self.cells.append(cell)
        if not self.cells:
            raise ModelError("the mesh has no cell")
        del seen
        counts = self._facet_counts()
        for facet, count in counts.items():
            if count > 2:
                raise ModelError(f"non-manifold facet {facet} belongs to {count} cells")

        self.boundaries = {}
        if boundaries is None:
            return
        if not isinstance(boundaries, Mapping):
            raise ModelError("boundaries must be a mapping of group names to facets")
        for name, facets in boundaries.items():
            if not isinstance(name, str) or not name:
                raise ModelError("boundary group name must be a non-empty string")
            group = []
            seen = set()
            for item in _items(facets, f"facets of group {name!r}"):
                facet = self._nodes(item, self.dim, f"facet of group {name!r}")
                key = tuple(sorted(facet))
                if key in seen:
                    raise ModelError(f"duplicate facet {facet} in group {name!r}")
                if key not in counts:
                    raise ModelError(f"boundary facet {facet} does not match any cell facet")
                seen.add(key)
                group.append(facet)
            self.boundaries[name] = group

    def _nodes(self, items, size, name):
        items = tuple(_items(items, name))
        if len(items) != size:
            raise ModelError(f"a {name} needs {size} nodes, got {len(items)}")
        nodes = tuple(_check.index(n, len(self.points), "node") for n in items)
        if len(set(nodes)) != size:
            raise ModelError(f"duplicate node in {name} {nodes}")
        return nodes

    def group(self, name):
        """Facets of a boundary group."""
        if name not in self.boundaries:
            known = ", ".join(sorted(self.boundaries)) or "none"
            raise ModelError(f"unknown boundary group {name!r} (groups: {known})")
        return self.boundaries[name]

    def nodes(self, where):
        """Sorted node indices of a group name, one node index or an iterable of indices."""
        if isinstance(where, (bytes, bytearray, bool)):
            raise ModelError("expected a group name, node index or iterable of indices")
        if isinstance(where, str):
            found = {n for facet in self.group(where) for n in facet}
        else:
            items = where if hasattr(where, "__iter__") else [where]
            found = {_check.index(n, len(self.points), "node") for n in items}
        if not found:
            raise ModelError(f"no node selected by {where!r}")
        return sorted(found)

    def _check_cell_geometry(self, cell):
        num, den = _exact_determinant([self.points[n] for n in cell])
        if num == 0:
            raise ModelError(f"degenerate cell {cell}")
        return num, den

    def signed_measure(self, cell):
        """Signed area (m²) or volume (m³) of a cell given by index or node tuple."""
        if isinstance(cell, bool):
            raise ModelError(f"cell index must be an integer, got {cell!r}")
        try:
            idx = operator.index(cell)
        except TypeError:
            idx = None
        if idx is not None:
            cell = self.cells[_check.index(idx, len(self.cells), "cell")]
        else:
            cell = self._nodes(cell, self.dim + 1, "cell")
        num, den = self._check_cell_geometry(cell)
        divisor = 2 if self.dim == 2 else 6
        try:
            return num / (divisor * den)
        except OverflowError:
            raise ModelError(f"signed measure of cell {cell} outside floating-point range") from None

    def measure(self, facet):
        """Length of an edge (m) or area of a triangle (m2)."""
        facet = self._nodes(facet, self.dim, "facet")
        if self.dim == 2:
            return math.dist(*(self.points[n] for n in facet))
        size, (u, v) = _scaled_edges(self.points, facet)
        area = math.hypot(*_cross(u, v))
        return area * (size / 2) * size

    def _facet_counts(self):
        return Counter(facet for cell in self.cells
                       for facet in combinations(sorted(cell), self.dim))

    def exterior_facets(self):
        """Set of sorted node tuples of the facets that belong to exactly one cell."""
        return {facet for facet, n in self._facet_counts().items() if n == 1}

    def cell_group(self, cells):
        """Immutable, reusable group of 0-based cell indices on this mesh."""
        return CellGroup(self, cells)


class CellGroup:
    """Immutable set of cell indices tied to one `Mesh`.

    Indices are 0-based. Duplicates, empty groups and indices outside the mesh
    raise ModelError. Cells are kept sorted for deterministic model files.
    """

    __slots__ = ("_mesh", "_cells")

    def __init__(self, mesh, cells):
        if not isinstance(mesh, Mesh):
            raise ModelError("cell group needs a catory.Mesh")
        if isinstance(cells, (str, bytes)):
            raise ModelError("cell indices must be an iterable of integers, not text")
        try:
            items = list(cells)
        except TypeError:
            raise ModelError("cell indices must be an iterable of integers") from None
        if not items:
            raise ModelError("cell group is empty")
        chosen = []
        seen = set()
        for value in items:
            index = _check.index(value, len(mesh.cells), "cell")
            if index in seen:
                raise ModelError(f"duplicate cell index {index} in cell group")
            seen.add(index)
            chosen.append(index)
        object.__setattr__(self, "_mesh", mesh)
        object.__setattr__(self, "_cells", tuple(sorted(chosen)))

    @property
    def mesh(self):
        return self._mesh

    @property
    def cells(self):
        return self._cells

    def __len__(self):
        return len(self._cells)

    def __iter__(self):
        return iter(self._cells)

    def __eq__(self, other):
        return (isinstance(other, CellGroup) and self._mesh is other._mesh
                and self._cells == other._cells)

    def __hash__(self):
        return hash((id(self._mesh), self._cells))

    def __repr__(self):
        return f"CellGroup(cells={list(self._cells)})"

    def __setattr__(self, name, value):
        raise AttributeError("CellGroup is immutable")


def _divisions(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ModelError(f"{name} must be a positive integer, got {value!r}")
    return value


def _origin(origin, dim):
    if isinstance(origin, (Mapping, Set)):
        raise ModelError("origin must be ordered")
    values = tuple(_items(origin, "origin"))
    if len(values) != dim:
        raise ModelError(f"origin needs {dim} coordinates")
    return values


def _axis(start, length, n, name):
    length = _check.number(length, name)
    if not length > 0:
        raise ModelError(f"{name} must be greater than zero, got {length!r}")
    start = _check.number(start, "origin")
    xs = [start + length * (i / n) for i in range(n + 1)]
    if any(not math.isfinite(xs[i]) or xs[i] <= xs[i - 1] for i in range(1, n + 1)):
        raise ModelError(f"{name} must give finite, strictly increasing grid coordinates")
    return xs


def _with_sides(points, cells, grid, divisions):
    """Adds the groups xmin, xmax, ... from the integer grid position of each node."""
    mesh = Mesh(points, cells)
    exterior = mesh.exterior_facets()
    names = [f"{axis}{side}" for axis in "xyz"[: mesh.dim] for side in ("min", "max")]
    mesh.boundaries = {name: [] for name in names}
    for cell in mesh.cells:
        for local in _FACETS[mesh.dim]:
            facet = tuple(cell[k] for k in local)
            if tuple(sorted(facet)) not in exterior:
                continue
            for a, n in enumerate(divisions):
                for side, value in (("min", 0), ("max", n)):
                    if all(grid[node][a] == value for node in facet):
                        mesh.boundaries["xyz"[a] + side].append(facet)
    return mesh


def rectangle(length, height, nx, ny, origin=(0.0, 0.0)):
    """Conforming T3 mesh of a rectangle, `2 nx ny` counter-clockwise triangles.

    Node (i, j) has index `j * (nx + 1) + i`. Groups: xmin, xmax, ymin, ymax.
    """
    nx, ny = _divisions(nx, "nx"), _divisions(ny, "ny")
    origin = _origin(origin, 2)
    xs = _axis(origin[0], length, nx, "length")
    ys = _axis(origin[1], height, ny, "height")
    grid = [(i, j) for j in range(ny + 1) for i in range(nx + 1)]
    cells = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            cells += [(a, b, c), (a, c, d)]
    return _with_sides([(xs[i], ys[j]) for i, j in grid], cells, grid, (nx, ny))


def box(length, width, height, nx, ny, nz, origin=(0.0, 0.0, 0.0)):
    """Conforming T4 mesh of a box, 6 positively oriented tetrahedra per brick.

    Each brick is split around the same diagonal direction, so neighbours share
    their faces. Node (i, j, k) has index `(k (ny + 1) + j) (nx + 1) + i`.
    Groups: xmin, xmax, ymin, ymax, zmin, zmax.
    """
    nx, ny, nz = _divisions(nx, "nx"), _divisions(ny, "ny"), _divisions(nz, "nz")
    origin = _origin(origin, 3)
    xs = _axis(origin[0], length, nx, "length")
    ys = _axis(origin[1], width, ny, "width")
    zs = _axis(origin[2], height, nz, "height")
    grid = [(i, j, k) for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)]
    steps = (1, nx + 1, (nx + 1) * (ny + 1))
    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                first = i + j * steps[1] + k * steps[2]
                for p, q, r in permutations(range(3)):
                    b = first + steps[p]
                    c = b + steps[q]
                    d = c + steps[r]
                    # Odd permutations give a negative volume: swap two nodes.
                    odd = (q - p) % 3 != 1
                    cells.append((first, c, b, d) if odd else (first, b, c, d))
    return _with_sides([(xs[i], ys[j], zs[k]) for i, j, k in grid], cells, grid, (nx, ny, nz))
