import math
import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


def signed_measure(mesh, cell):
    a = mesh.points[cell[0]]
    edges = [[q - p for p, q in zip(a, mesh.points[n])] for n in cell[1:]]
    if mesh.dim == 2:
        (x1, y1), (x2, y2) = edges
        return (x1 * y2 - x2 * y1) / 2
    u, v, w = edges
    return (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])) / 6


class Generators(unittest.TestCase):
    def check(self, mesh, sizes, divisions, origin):
        measures = [signed_measure(mesh, c) for c in mesh.cells]
        self.assertGreater(min(measures), 0)
        self.assertAlmostEqual(math.fsum(measures), math.prod(sizes), places=12)

        shared = Counter(frozenset(f) for c in mesh.cells for f in combinations(c, mesh.dim))
        self.assertLessEqual(max(shared.values()), 2)
        exterior = {f for f, n in shared.items() if n == 1}
        listed = [frozenset(f) for facets in mesh.boundaries.values() for f in facets]
        # Every face with a single owner is in exactly one group: no crack inside.
        self.assertEqual(Counter(listed), Counter(dict.fromkeys(exterior, 1)))
        self.assertEqual(len(set(n for c in mesh.cells for n in c)), len(mesh.points))

        for a in range(mesh.dim):
            others = [s for b, s in enumerate(sizes) if b != a]
            for side, position, sign in (("min", origin[a], -1), ("max", origin[a] + sizes[a], 1)):
                facets = mesh.group("xyz"[a] + side)
                self.assertAlmostEqual(math.fsum(map(mesh.measure, facets)), math.prod(others), places=12)
                for facet in facets:
                    p = [mesh.points[n] for n in facet]
                    self.assertTrue(all(math.isclose(q[a], position) for q in p))
                    u = [y - x for x, y in zip(p[0], p[1])]
                    if mesh.dim == 2:
                        normal = (u[1], -u[0])
                    else:
                        v = [y - x for x, y in zip(p[0], p[2])]
                        normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                  u[0] * v[1] - u[1] * v[0])
                    self.assertGreater(sign * normal[a], 0, "facet normal must point out")

    def test_rectangle(self):
        mesh = catory.rectangle(2.0, 0.5, 4, 3, origin=(-1.0, 2.0))
        self.assertEqual((len(mesh.points), len(mesh.cells)), (20, 24))
        self.check(mesh, (2.0, 0.5), (4, 3), (-1.0, 2.0))

    def test_box(self):
        mesh = catory.box(2.0, 0.5, 1.5, 3, 2, 4, origin=(1.0, -1.0, 0.5))
        self.assertEqual((len(mesh.points), len(mesh.cells)), (60, 144))
        self.check(mesh, (2.0, 0.5, 1.5), (3, 2, 4), (1.0, -1.0, 0.5))

    def test_invalid_arguments(self):
        for arguments in [(0, 1, 1, 1), (1, -1, 1, 1), (1, 1, 0, 1), (1, 1, 1.5, 1),
                          (math.inf, 1, 1, 1)]:
            with self.assertRaises(catory.ModelError):
                catory.rectangle(*arguments)
        with self.assertRaisesRegex(catory.ModelError, "out of range"):
            catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 3)])


class Connectivity(unittest.TestCase):
    points = [(0, 0), (1, 0), (0, 1), (1, 1), (0, -1)]
    cells = [(0, 1, 2), (1, 3, 2)]

    def test_invalid_inputs(self):
        for args in [(None, self.cells), ([1], self.cells), (self.points, None),
                     (self.points, [1]), (self.points, self.cells, []),
                     (self.points, self.cells, {"edge": None}),
                     (self.points, self.cells, {"edge": [1]}),
                     (self.points, self.cells, {"": []}),
                     (self.points, self.cells, {3: []})]:
            with self.subTest(args=args), self.assertRaises(catory.ModelError):
                catory.Mesh(*args)

    def test_invalid_cells(self):
        for cells in [[(0, 0, 2)], [self.cells[0]] * 2, self.cells + [(2, 0, 1)],
                      [(0, 1, 2), (0, 1, 3), (1, 0, 4)]]:
            with self.subTest(cells=cells), self.assertRaises(catory.ModelError):
                catory.Mesh(self.points, cells)

    def test_tetrahedral_connectivity(self):
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 1)]
        cells = [(0, 1, 2, 3), (2, 1, 0, 4)]
        with self.assertRaisesRegex(catory.ModelError, "non-manifold"):
            catory.Mesh(points, cells + [(1, 2, 0, 5)])
        for facets in [[(0, 1, 1)], [(1, 2, 0), (2, 1, 0)], [(0, 3, 4)]]:
            with self.assertRaises(catory.ModelError):
                catory.Mesh(points, cells, {"face": facets})
        mesh = catory.Mesh(points, cells, {"interface": [(2, 1, 0)]})
        self.assertEqual(mesh.measure(mesh.group("interface")[0]), 0.5)

    def test_invalid_facets(self):
        for facets in [[(1, 1)], [(0, 1)] * 2, [(0, 1), (1, 0)], [(0, 3)]]:
            with self.subTest(facets=facets), self.assertRaises(catory.ModelError):
                catory.Mesh(self.points, self.cells, {"edge": facets})

    def test_interface_can_belong_to_multiple_groups(self):
        boundaries = {"a": [(1, 2)], "b": [(2, 1)]}
        mesh = catory.Mesh(iter(self.points), iter(self.cells), boundaries)
        self.assertEqual(mesh.boundaries, boundaries)

    def test_invalid_selections_and_measures(self):
        mesh = catory.Mesh(self.points, self.cells)
        for where in (b"\x00\x01", False, True):
            with self.assertRaises(catory.ModelError):
                mesh.nodes(where)
        for facet in (None, (0,), (0, 1, 2), (1, 1), (-1, 1), (0, 5), (True, 1)):
            with self.assertRaises(catory.ModelError):
                mesh.measure(facet)
        for cell in (-1, 2, True, (0, 1), (0, 1, 1)):
            with self.assertRaises(catory.ModelError):
                mesh.signed_measure(cell)


class Geometry(unittest.TestCase):
    def test_degenerate_simplices(self):
        for points in [[(0, 0), (1, 2), (2, 4)], [(0, 0), (1, 2), (1, 2)],
                       [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 2)],
                       [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0)]]:
            with self.subTest(points=points), self.assertRaisesRegex(catory.ModelError, "degenerate"):
                catory.Mesh(points, [range(len(points))])

    def test_orientation_and_scale(self):
        for scale in (1e-100, 1., 1e100):
            for dim in (2, 3):
                points = [(0,) * dim] + [tuple(scale if j == i else 0 for j in range(dim))
                                        for i in range(dim)]
                cell = tuple(range(dim + 1))
                for sign, nodes in [(1, cell), (-1, (0, 2, 1) + cell[3:])]:
                    with self.subTest(scale=scale, dim=dim, sign=sign):
                        mesh = catory.Mesh(points, [nodes])
                        expected = sign * scale**dim / math.factorial(dim)
                        self.assertTrue(math.isclose(mesh.signed_measure(0), expected))
                        self.assertTrue(math.isclose(mesh.signed_measure(nodes), expected))
                        if dim == 3:
                            self.assertTrue(math.isclose(mesh.measure((0, 1, 2)), scale**2 / 2))

    def test_facet_products_beyond_float_range(self):
        mesh = catory.Mesh([(0, 0, 0), (1e200, 1e200, 0), (1e200, 1e200, 1),
                            (0, 1e200, 0)], [(0, 1, 2, 3)])
        self.assertTrue(math.isclose(mesh.measure((0, 1, 2)), 1e200 / math.sqrt(2)))

    def test_exact_collinearity_and_index_protocol(self):
        # Exact collinearity check agrees with VTU export (no float rounding false-accept).
        with self.assertRaisesRegex(catory.ModelError, "degenerate"):
            catory.Mesh([(0.5728887708850572, -0.3377250960745395),
                         (0.9723095099389913, 0.8805528419816022),
                         (1.1720198794659584, 1.489691811009673)], [(0, 1, 2)])
        # Extreme aspect ratio with exact area 0.5 is non-degenerate and accepted.
        extreme = catory.Mesh([(0.0, 0.0), (1e200, 0.0), (0.0, 1e-200)], [(0, 1, 2)])
        self.assertAlmostEqual(extreme.signed_measure(0), 0.5, places=12)

        class IndexLike:
            def __index__(self):
                return 0

        self.assertAlmostEqual(extreme.signed_measure(IndexLike()), 0.5, places=12)
        with self.assertRaises(catory.ModelError):
            extreme.signed_measure(True)

    def test_origins_and_collapsed_grids(self):
        for generate, dim in [(catory.rectangle, 2), (catory.box, 3)]:
            args = (1,) * (2 * dim)
            for origin in (None, 1, {1, 2}, {0: 1, 1: 2}, (0,) * (dim - 1),
                           (0,) * (dim + 1), (math.inf,) * dim, ("0",) * dim):
                with self.subTest(origin=origin, dim=dim), self.assertRaises(catory.ModelError):
                    generate(*args, origin=origin)
            self.assertEqual(generate(*args, origin=iter(range(dim))).points[0], tuple(range(dim)))
            for length, start in [(1e-3, 1e16), (1e308, 1e308)]:
                with self.assertRaises(catory.ModelError):
                    generate(length, *args[1:], origin=(start,) + (0,) * (dim - 1))


class GmshNumbering(unittest.TestCase):
    v22 = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
4
90 0 0 0
10 1.0 0 0
55 0 1 0
42 1 1 0
$EndNodes
$Elements
3
81 2 2 7 1 90 10 55
12 1 2 5 1 10 90
39 2 2 8 2 10 42 55
$EndElements
"""
    v41 = """$MeshFormat
4.1 0 8
$EndMeshFormat
$Entities
0 1 2 0
1 0 0 0 1 0 0 1 5 0
1 0 0 0 1 1 0 1 7 0
2 0 0 0 1 1 0 1 8 0
$EndEntities
$Nodes
2 4 10 90
1 1 0 2
90
10
0 0 0
1.0 0 0
2 2 0 2
55
42
0 1 0
1 1 0
$EndNodes
$Elements
3 3 12 81
2 1 2 1
81 90 10 55
1 1 1 1
12 10 90
2 2 2 1
39 10 42 55
$EndElements
"""

    def read(self, text):
        with patch.object(Path, "read_bytes", return_value=text.encode()):
            return catory.read_gmsh("mesh.msh")

    def test_unordered_sparse_ids(self):
        for data in (self.v22, self.v41):
            mesh, groups = self.read(data)
            self.assertEqual(mesh.points, [(0, 0), (1, 0), (0, 1), (1, 1)])
            self.assertEqual(mesh.cells, [(0, 1, 2), (1, 3, 2)])
            self.assertEqual(mesh.boundaries, {"5": [(0, 1)]})
            self.assertEqual({k: tuple(v) for k, v in groups.items()}, {"7": (0,), "8": (1,)})

    def test_invalid_numbers_and_format(self):
        for data in (self.v22, self.v41):
            for before, after in [("81", "8_1"), ("81", "８１"), ("1.0", "1_0.5"),
                                  (" 0 8\n", " 0 8\nextra\n"), (" 0 8\n", " 0 8 4\n"),
                                  (" 0 8\n", " 0\n"), (" 0 8\n", " 0 0\n"),
                                  (" 0 8\n", " 0 -1\n"), (" 0 8\n", " 0 8.0\n")]:
                with self.subTest(after=after), self.assertRaises(catory.ModelError):
                    self.read(data.replace(before, after))

    def test_duplicate_entities(self):
        for entries in ["2 0 0 0\n1 0 0 0 0\n1 0 0 0 0",
                        "0 1 2 0\n1 0 0 0 1 0 0 1 5 0\n" + "1 0 0 0 1 1 0 1 7 0\n" * 2]:
            data = self.v41.split("$Entities")[0] + "$Entities\n" + entries + "\n$EndEntities"
            data += self.v41.split("$EndEntities")[1]
            with self.assertRaisesRegex(catory.ModelError, "duplicate entity"):
                self.read(data)

    def test_degenerate_cell(self):
        for data in (self.v22, self.v41):
            with self.assertRaisesRegex(catory.ModelError, "degenerate"):
                self.read(data.replace("1.0 0 0", "0 2 0"))

    def test_duplicate_cell_overlapping_physical_groups(self):
        dup = self.v22.replace(
            "$Elements\n3\n", "$Elements\n4\n"
        ).replace(
            "39 2 2 8 2 10 42 55\n",
            "39 2 2 8 2 10 42 55\n40 2 2 9 2 10 42 55\n",
        )
        with self.assertRaisesRegex(catory.ModelError, "overlapping physical groups"):
            self.read(dup)


if __name__ == "__main__":
    unittest.main()
