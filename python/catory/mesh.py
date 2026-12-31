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
        positive = bytearray()
        seen = set()
        for item in _items(cells, "cells"):
            cell = self._nodes(item, self.dim + 1, "cell")
            key = tuple(sorted(cell))
            if key in seen:
                raise ModelError(f"duplicate cell {cell}")
            seen.add(key)
            num, _ = self._check_cell_geometry(key)
            positive.append(num > 0)
            self.cells.append(cell)
        if not self.cells:
            raise ModelError("the mesh has no cell")
        del seen
        # combinations omits the last vertex first, then moves backwards.
        # Moving the omitted vertex to the end therefore alternates the
        # exact determinant sign relative to each sorted facet.
        sides = {}
        folded = None
        for cell, sign in zip(self.cells, positive):
            for facet in combinations(sorted(cell), self.dim):
                previous = sides.get(facet)
                if previous is None:
                    sides[facet] = sign
                elif previous == 2:
                    raise ModelError(f"non-manifold facet {facet} belongs to more than two cells")
                else:
                    # Defer folds so a third owner takes precedence.
                    if previous == sign and folded is None:
                        folded = facet
                    sides[facet] = 2
                sign ^= 1
        if folded is not None:
            raise ModelError(f"cells lie on the same side of shared facet {folded}")

        # Only retain references to the immutable, normalized rows. Models
        # on this mesh share them even if their loads and materials differ.
        self._geometry = (self.dim, tuple(self.points), tuple(self.cells))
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
                if key not in sides:
                    raise ModelError(f"boundary facet {facet} does not match any cell facet")
                seen.add(key)
                group.append(facet)
            self.boundaries[name] = group

    def _matches_geometry(self, geometry):
        dim, points, cells = geometry
        if type(self.dim) is not int or self.dim != dim:
            return False
        for current, original in ((self.points, points), (self.cells, cells)):
            if type(current) not in (list, tuple) or len(current) != len(original):
                return False
            if all(map(operator.is_, current, original)):
                continue
            for row, expected in zip(current, original):
                if row is expected:
                    continue
                if type(row) is not tuple or len(row) != len(expected):
                    return False
                for a, b in zip(row, expected):
                    if type(a) is not type(b) or a != b:
                        return False
                    # The solver input uses repr, which preserves signed zero.
                    if type(a) is float and a == 0 and math.copysign(1, a) != math.copysign(1, b):
                        return False
        return True

    def _geometry_for_model(self):
        geometry = getattr(self, "_geometry", None)
        if geometry is None or not self._matches_geometry(geometry):
            # A caller may have changed the winding before binding the model.
            # Recheck the edited domain including any boundary groups.
            if type(self.points) not in (list, tuple) or type(self.cells) not in (list, tuple):
                raise ModelError("invalid mesh storage, rebuild the Mesh")
            checked = Mesh(self.points, self.cells, self.boundaries)
            if not self._matches_geometry(checked._geometry):
                raise ModelError("noncanonical mesh rows, rebuild the Mesh")
            # Keep the actual immutable rows for subsequent identity checks.
            self._geometry = (self.dim, tuple(self.points), tuple(self.cells))
        return self._geometry

    def _nodes(self, items, size, name):
        items = tuple(_items(items, name))
        if len(items) != size:
            raise ModelError(f"a {name} needs {size} nodes, got {len(items)}")
        # On Python 3.9 operator.index can still return an int subclass.
        nodes = tuple(int(_check.index(n, len(self.points), "node")) for n in items)
        if len(set(nodes)) != size:
            raise ModelError(f"duplicate node in {name} {nodes}")
        return nodes

    def group(self, name):
        """Facets of a boundary group."""
        if not isinstance(name, str) or not isinstance(self.boundaries, Mapping):
            raise ModelError("expected a boundary group name and a mapping of groups")
        if name not in self.boundaries:
            known = ", ".join(sorted(map(str, self.boundaries))) or "none"
            raise ModelError(f"unknown boundary group {name!r} (groups: {known})")
        return self.boundaries[name]

    def _checked_facets(self, name, *, exterior=False):
        """Validate mutable boundary data at selection and freeze the selected rows."""
        facets = tuple(self._nodes(row, self.dim, "facet")
                       for row in _items(self.group(name), "boundary facets"))
        if not facets:
            raise ModelError(f"boundary group {name!r} is empty")
        counts = {}
        for facet in facets:
            key = tuple(sorted(facet))
            if key in counts:
                raise ModelError(f"duplicate facet {facet} in group {name!r}")
            counts[key] = 0
        # Count only requested facets, even for a very small boundary on a large mesh.
        for cell in self.cells:
            for key in combinations(sorted(cell), self.dim):
                if key in counts:
                    counts[key] += 1
        for key, owners in counts.items():
            if not owners:
                raise ModelError(f"boundary facet {key} does not match any cell facet")
            if exterior and owners != 1:
                raise ModelError(f"group {name!r}: facet {key} is not on the boundary")
        return facets

    def nodes(self, where):
        """Sorted node indices of a group name, one node index or an iterable of indices."""
        if isinstance(where, (bytes, bytearray, bool, CellGroup)):
            raise ModelError("expected a group name, node index or iterable of indices")
        if isinstance(where, str):
            found = {n for facet in self._checked_facets(where) for n in facet}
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

    __slots__ = ("_mesh", "_cells", "_members")

    def __init__(self, mesh, cells):
        if not isinstance(mesh, Mesh):
            raise ModelError("cell group needs a catory.Mesh")
        if isinstance(cells, CellGroup) and cells.mesh is not mesh:
            raise ModelError("cell group belongs to another mesh")
        if isinstance(cells, (str, bytes, bytearray)):
            raise ModelError("cell indices must be an iterable of integers, not text")
        try:
            items = list(cells)
        except TypeError:
            raise ModelError("cell indices must be an iterable of integers") from None
        if not items:
            raise ModelError("cell group is empty")
        geometry = getattr(mesh, "_geometry", None)
        if (type(mesh.dim) is not int or geometry is None or mesh.dim != geometry[0]
                or type(mesh.cells) not in (list, tuple)
                or type(mesh.points) not in (list, tuple)):
            raise ModelError("invalid cell group connectivity or dimension")
        seen = set()
        for position, value in enumerate(items):
            index = int(_check.index(value, len(mesh.cells), "cell"))
            if index in seen:
                raise ModelError(f"duplicate cell index {index} in cell group")
            seen.add(index)
            items[position] = index
        del seen
        items.sort()
        members = tuple(mesh.cells[i] for i in items)
        if any(type(row) is not tuple or len(row) != mesh.dim + 1
               or any(type(n) is not int or not 0 <= n < len(mesh.points) for n in row)
               or len(set(row)) != len(row) for row in members):
            raise ModelError("invalid cell group connectivity")
        object.__setattr__(self, "_mesh", mesh)
        object.__setattr__(self, "_cells", tuple(items))
        object.__setattr__(self, "_members", members)

    @staticmethod
    def _same_nodes(row, expected):
        return (row is expected or
                (type(row) is tuple and len(row) == len(expected)
                 and all(type(n) is int for n in row)
                 and sorted(row) == sorted(expected)))

    def _indices_for(self, geometry=None, error=ModelError):
        # Check only the selected cells. A model may refer to a different
        # revision of this very same mesh than the current mutable lists.
        dim = len(self._members[0]) - 1
        mesh = self._mesh
        current = (mesh.dim, mesh.points, mesh.cells)
        domains = (current,) if geometry is None else (current, geometry)
        for dimension, points, rows in domains:
            if (type(dimension) is not int or dimension != dim
                    or type(rows) not in (list, tuple) or type(points) not in (list, tuple)):
                raise error("cell group connectivity or dimension changed, rebuild the group")
            for i, member in zip(self._cells, self._members):
                if (type(i) is not int or i < 0 or i >= len(rows)
                        or max(member) >= len(points)
                        or not self._same_nodes(rows[i], member)):
                    raise error("cell group connectivity changed, rebuild the group")
        return self._cells

    @property
    def mesh(self):
        return self._mesh

    @property
    def cells(self):
        return self._indices_for()

    def __len__(self):
        return len(self._cells)

    def __iter__(self):
        return iter(self._indices_for())

    def __eq__(self, other):
        return (isinstance(other, CellGroup) and self._mesh is other._mesh
                and self._cells == other._cells
                and all(self._same_nodes(a, b)
                        for a, b in zip(self._members, other._members)))

    def __hash__(self):
        return hash((id(self._mesh), self._cells))

    def __repr__(self):
        return f"CellGroup(cells={list(self._cells)})"

    def __setattr__(self, name, value):
        raise AttributeError("CellGroup is immutable")

    def __delattr__(self, name):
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
