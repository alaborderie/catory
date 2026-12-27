"""Simplex meshes: triangles (T3) in 2D, tetrahedra (T4) in 3D.

Indices are 0-based. A boundary group is a named list of facets (edges in 2D,
triangles in 3D), each a tuple of node indices.
"""

from collections import Counter
from itertools import permutations
import math

from . import _check
from .errors import ModelError

# Local facets of a positively oriented cell, ordered so that the normal points out.
_FACETS = {
    2: ((0, 1), (1, 2), (2, 0)),
    3: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
}


class Mesh:
    """`points` [(x, y[, z])] in m, `cells` [(n0, n1, n2[, n3])], `boundaries` {name: [facet]}."""

    def __init__(self, points, cells, boundaries=None):
        points = [tuple(p) for p in points]
        if not points or len(points[0]) not in (2, 3):
            raise ModelError("points must be a non-empty list of 2D or 3D coordinates")
        self.dim = len(points[0])
        if any(len(p) != self.dim for p in points):
            raise ModelError("all points must have the same dimension")
        self.points = [tuple(_check.number(v, "coordinate") for v in p) for p in points]
        self.cells = [self._nodes(c, self.dim + 1, "cell") for c in cells]
        if not self.cells:
            raise ModelError("the mesh has no cell")
        self.boundaries = {
            str(name): [self._nodes(f, self.dim, f"facet of group {name!r}") for f in facets]
            for name, facets in (boundaries or {}).items()
        }

    def _nodes(self, items, size, name):
        items = tuple(items)
        if len(items) != size:
            raise ModelError(f"a {name} needs {size} nodes, got {len(items)}")
        return tuple(_check.index(n, len(self.points), "node") for n in items)

    def group(self, name):
        """Facets of a boundary group."""
        if name not in self.boundaries:
            known = ", ".join(sorted(self.boundaries)) or "none"
            raise ModelError(f"unknown boundary group {name!r} (groups: {known})")
        return self.boundaries[name]

    def nodes(self, where):
        """Sorted node indices of a group name, one node index or an iterable of indices."""
        if isinstance(where, str):
            found = {n for facet in self.group(where) for n in facet}
        else:
            items = where if hasattr(where, "__iter__") else [where]
            found = {_check.index(n, len(self.points), "node") for n in items}
        if not found:
            raise ModelError(f"no node selected by {where!r}")
        return sorted(found)

    def measure(self, facet):
        """Length of an edge (m) or area of a triangle (m2)."""
        if self.dim == 2:
            return math.dist(*(self.points[n] for n in facet))
        a, b, c = (self.points[n] for n in facet)
        u = [q - p for p, q in zip(a, b)]
        v = [q - p for p, q in zip(a, c)]
        return math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                          u[0] * v[1] - u[1] * v[0]) / 2

    def exterior_facets(self):
        """Set of sorted node tuples of the facets that belong to exactly one cell."""
        count = Counter(tuple(sorted(cell[k] for k in local))
                        for cell in self.cells for local in _FACETS[self.dim])
        return {facet for facet, n in count.items() if n == 1}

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


def _axis(start, length, n, name):
    length = _check.number(length, name)
    if not length > 0:
        raise ModelError(f"{name} must be greater than zero, got {length!r}")
    start = _check.number(start, "origin")
    return [start + length * (i / n) for i in range(n + 1)]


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
