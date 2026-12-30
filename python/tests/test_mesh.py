import math
import sys
import unittest
from collections import Counter
from itertools import combinations, permutations, product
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
        self.assertEqual(mesh._facet_counts(), {tuple(sorted(f)): n for f, n in shared.items()})
        self.assertEqual(mesh.exterior_facets(), {tuple(sorted(f)) for f in exterior})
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


class SharedFacetTests(unittest.TestCase):
    def test_all_numberings_and_windings(self):
        for dim in (2, 3):
            base = [(0, 0), (1, 0)] if dim == 2 else [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            top = (0,) * (dim - 1) + (1,)
            bottom = (0,) * (dim - 1) + (-1,)
            inside = (0.125,) * dim
            points = base + [top, bottom]
            for order in permutations(range(dim + 2)):
                valid = [points[i] for i in order]
                folded = valid.copy()
                folded[order.index(dim + 1)] = inside
                facet = tuple(order.index(i) for i in range(dim))
                first = facet + (order.index(dim),)
                second = facet + (order.index(dim + 1),)
                pairs = (
                    (first, second),
                    (first, second[1:] + second[:1]),
                    (first, (second[1], second[0], *second[2:])),
                )
                for a, b in pairs:
                    cells = [a, b]
                    self.assertEqual(catory.Mesh(valid, cells).cells, [a, b], order)
                    with self.assertRaisesRegex(catory.ModelError, "same side of shared facet",
                                                msg=(order, cells)):
                        catory.Mesh(folded, cells)
            valid = list(points)
            folded = base + [top, inside]
            first = tuple(range(dim + 1))
            second = tuple(range(dim)) + (dim + 1,)
            for a, b in product(permutations(first), permutations(second)):
                cells = [a, b]
                self.assertEqual(catory.Mesh(valid, cells).cells, [a, b])
                with self.assertRaisesRegex(catory.ModelError, "same side of shared facet",
                                            msg=cells):
                    catory.Mesh(folded, cells)

    def test_exact_sign_at_extreme_scales(self):
        for scales in [(1e-200, 1e-200), (1e200, 1e200), (1e200, 1e-200),
                       (1e-200,) * 3, (1e200,) * 3,
                       (1e200, 1e-200, 1e-200), (1e-200, 1e200, 1e200)]:
            with self.subTest(scales=scales):
                dim = len(scales)
                points = [(0,) * dim] + [tuple(s if i == j else 0 for j in range(dim))
                                         for i, s in enumerate(scales)]
                facet = tuple(range(dim))
                cells = [facet + (dim,), facet + (dim + 1,)]
                points.append((0,) * (dim - 1) + (-scales[-1],))
                self.assertEqual(catory.Mesh(points, cells).cells, cells)
                points[-1] = tuple(s / 8 for s in scales)
                with self.assertRaisesRegex(catory.ModelError, "same side of shared facet"):
                    catory.Mesh(points, cells)

    def test_invalid_neighbors(self):
        for base in [[(0, 0), (1, 0)], [(0, 0, 0), (1, 0, 0), (0, 1, 0)]]:
            dim = len(base)
            points = base + [(0,) * (dim - 1) + (h,) for h in (1, 2, -1, 0)]
            a, b, c, flat = [tuple(range(dim)) + (i,) for i in range(dim, dim + 4)]
            for cells, error in [([a, b, c], "non-manifold"), ([a, c, b], "non-manifold"),
                                 ([a, flat], "degenerate"), ([a, a[::-1]], "duplicate cell")]:
                with self.subTest(cells=cells), self.assertRaisesRegex(catory.ModelError, error):
                    catory.Mesh(points, cells)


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


class GeometryBinding(unittest.TestCase):
    @staticmethod
    def domain(dim):
        if dim == 2:
            return catory.Mesh([(0, 0), (1, 0), (0, 1), (0, -1)],
                               [(0, 1, 2), (0, 3, 1)])
        return catory.Mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0),
                            (0, 0, 1), (0, 0, -1)],
                           [(0, 1, 2, 3), (0, 2, 1, 4)])

    @staticmethod
    def model(mesh, thermal):
        if thermal:
            return catory.ThermalModel(mesh, 5, 0.1 if mesh.dim == 2 else None)
        if mesh.dim == 2:
            return catory.PlaneModel(mesh, 1000, 0.25, 0.1)
        return catory.SolidModel(mesh, 1000, 0.25)

    def test_fold_before_binding(self):
        for d in (2, 3):
            for thermal in (True, False):
                with self.subTest(d=d, thermal=thermal):
                    mesh = self.domain(d)
                    mesh.points[-1] = (0.125,) * d
                    with self.assertRaisesRegex(catory.ModelError, "same side"):
                        self.model(mesh, thermal)

    def test_geometry_mutations_stop_before_solver(self):
        for d in (2, 3):
            for thermal in (True, False):
                for change in ("fold", "renumber", "drop", "add_point", "add_cell",
                               "drop_cell", "wrong_dim", "swap_mesh", "bool"):
                    with self.subTest(d=d, thermal=thermal, change=change):
                        mesh = self.domain(d)
                        model = self.model(mesh, thermal)
                        if change == "fold":
                            mesh.points[-1] = (0.125,) * d
                        elif change == "renumber":
                            mesh.cells.reverse()
                        elif change == "drop":
                            mesh.points.pop()
                        elif change == "add_point":
                            mesh.points.append((2.0,) * d)
                        elif change == "add_cell":
                            mesh.cells.append(mesh.cells[0])
                        elif change == "drop_cell":
                            mesh.cells.pop()
                        elif change == "wrong_dim":
                            mesh.dim = 5 - d
                        elif change == "swap_mesh":
                            model.mesh = self.domain(5 - d)
                        else:
                            mesh.cells[0] = (False,) + mesh.cells[0][1:]
                        with patch("catory.models.engine.run_captured") as run:
                            with self.assertRaises(catory.ModelError):
                                model.to_text()
                            with self.assertRaises(catory.ModelError):
                                model.solve()
                            run.assert_not_called()

    def test_rebind_after_edit_and_preserve_inverted_cells(self):
        for d in (2, 3):
            mesh = self.domain(d)
            first = self.model(mesh, False)
            original = first.to_text()
            previous = mesh.cells.copy()
            mesh.cells = [(b, a, *rest) for a, b, *rest in mesh.cells]
            second = self.model(mesh, True)
            self.assertIn("element 1 2 1 3", second.to_text())
            with self.assertRaises(catory.ModelError):
                first.to_text()
            mesh.cells = previous
            self.assertEqual(first.to_text(), original)
            with self.assertRaises(catory.ModelError):
                second.to_text()

    def test_equal_looking_values_and_malformed_storage(self):
        for d in (2, 3):
            point = (0.0,) * d
            cell = tuple(range(d + 1))
            for name, value in (
                    ("dim", float(d)), ("dim", True),
                    ("points", None), ("cells", {}),
                    ("points", [list(point)]), ("cells", [list(cell)]),
                    ("points", [(False, *point[1:])]), ("points", [(0, *point[1:])]),
                    ("points", [(math.nan, *point[1:])]), ("cells", [(0.0, *cell[1:])]),
                    ("cells", [(False, *cell[1:])])):
                with self.subTest(d=d, name=name, value=value):
                    mesh = self.domain(d)
                    model = self.model(mesh, True)
                    if type(value) is list:
                        value = value + getattr(mesh, name)[1:]
                    setattr(mesh, name, value)
                    with self.assertRaises(catory.ModelError):
                        model.to_text()
                    with self.assertRaises(catory.ModelError):
                        self.model(mesh, True)

    def test_group_checks_both_domains_and_preserves_hash(self):
        for d in (2, 3):
            mesh = self.domain(d)
            group = mesh.cell_group([1, 0])
            lookup = {group: "original"}
            original = mesh._geometry_for_model()
            mesh.cells.reverse()
            fresh = mesh.cell_group([0, 1])
            revised = mesh._geometry_for_model()
            self.assertNotEqual(group, fresh)
            self.assertEqual(lookup[group], "original")
            for read in (lambda: group.cells, lambda: iter(group),
                         lambda: group._indices_for(original),
                         lambda: fresh._indices_for(original)):
                with self.assertRaises(catory.ModelError):
                    read()
            mesh.cells.reverse()
            with self.assertRaises(catory.OutputError):
                group._indices_for(geometry=revised, error=catory.OutputError)
            mesh.cells[0] = mesh.cells[0][::-1]
            self.assertEqual(lookup[mesh.cell_group([0, 1])], "original")
            self.assertEqual(group.cells, (0, 1))

    def test_invalid_group_storage_before_and_after_selection(self):
        for d in (2, 3):
            for name, value in (("dim", float(d)), ("dim", None), ("dim", 5 - d),
                                ("cells", None), ("cells", {0: tuple(range(d + 1))}),
                                ("cells", [(0,) * (d + 1)]),
                                ("cells", [(False, *range(1, d + 1))]),
                                ("cells", [(99, *range(1, d + 1))]),
                                ("points", [])):
                with self.subTest(d=d, name=name, value=value):
                    mesh = self.domain(d)
                    group = mesh.cell_group([0])
                    setattr(mesh, name, value)
                    with self.assertRaises(catory.ModelError):
                        mesh.cell_group([0])
                    with self.assertRaises(catory.ModelError):
                        tuple(group)

    def test_stale_model_rejects_assignments_before_recording(self):
        material = catory.Material(young=50, poisson=.1, conductivity=2)
        for d in (2, 3):
            mesh = self.domain(d)
            mesh.boundaries["face"] = [tuple(range(1, d + 1))]
            group = mesh.cell_group([0])
            thermal = self.model(mesh, True)
            mechanical = self.model(mesh, False)
            plastic = self.model(mesh, False)
            plastic.plastic = (100., 1.)
            operations = [
                (thermal, lambda: thermal.source(2)),
                (thermal, lambda: thermal.source(2, [0])),
                (thermal, lambda: thermal.source(2, group)),
                (thermal, lambda: thermal.heat_capacity(2)),
                (thermal, lambda: thermal.heat_capacity(2, group)),
                (thermal, lambda: thermal.assign_material(group, material)),
                (thermal, lambda: thermal.temperature("face", 10)),
                (thermal, lambda: thermal.initial_temperature(20)),
                (thermal, lambda: thermal.flux("face", 1)),
                (thermal, lambda: thermal.convection("face", 1, 10)),
                (mechanical, lambda: mechanical.clamp("face")),
                (mechanical, lambda: mechanical.force(0, fx=1)),
                (mechanical, lambda: mechanical.traction("face", tx=1)),
                (plastic, lambda: plastic.assign_plastic(group, (200., 2.))),
                (plastic, lambda: plastic.plastic_element(0, (200., 2.))),
            ]
            if d == 2:
                operations.append((mechanical, lambda: mechanical.assign_material(group, material)))
            else:
                mechanical.thermal_expansion(self.field(mesh), alpha=1e-5, reference=20)
                operations.extend([
                    (mechanical, lambda: mechanical.assign_expansion(group, 2e-5)),
                    (mechanical, lambda: mechanical.expansion_element(0, 2e-5)),
                ])
            for index, (model, apply) in enumerate(operations):
                with self.subTest(d=d, operation=index):
                    before = model.to_text()
                    old = mesh.points[1]
                    mesh.points[1] = (2.0, *old[1:])
                    self.model(mesh, True)
                    with self.assertRaises(catory.ModelError):
                        apply()
                    mesh.points[1] = old
                    self.assertEqual(model.to_text(), before)
                    self.assertFalse(thermal._convection_facets)

    @staticmethod
    def field(mesh):
        return catory.ThermalResult(mesh, [300.] * len(mesh.points), [0.] * len(mesh.points),
                                    [(0.,) * mesh.dim] * len(mesh.cells), "K", 0, 0., {}, "cg", 0)

    def test_transfer_checks_types_and_signed_zero(self):
        for d in (2, 3):
            source = self.domain(d)
            target = self.domain(d)
            model = self.model(target, False)
            result = self.field(source)
            model.thermal_expansion(result, alpha=1e-5, reference=20)
            before = model.to_text()
            for mesh in (source, target):
                for rows, value in ((mesh.points, 0), (mesh.cells, False), (mesh.points, -0.0)):
                    original = rows[0]
                    rows[0] = (value, *original[1:])
                    with self.assertRaises(catory.ModelError):
                        model.thermal_expansion(result, alpha=2e-5, reference=10)
                    rows[0] = original
                    self.assertEqual(model.to_text(), before)
            source.points[0] = (-0.0, *source.points[0][1:])
            with self.assertRaises(catory.ModelError):
                model.thermal_expansion(self.field(source), alpha=2e-5, reference=10)
            self.assertEqual(model.to_text(), before)

    def test_source_validates_group_and_stages_iterables(self):
        mesh = self.domain(2)
        old = mesh.cell_group([0])
        mesh.cells.reverse()
        model = self.model(mesh, True)
        model.source(2, mesh.cell_group([1]))
        before = model.to_text()
        self.assertIn("source 2 2.0", before)
        for cells in (old, self.domain(2).cell_group([0]), [0, False], [0, 2], 0):
            with self.assertRaises(catory.ModelError):
                model.source(3, cells)
            self.assertEqual(model.to_text(), before)

        def selection():
            yield 0
            mesh.cells.reverse()

        with self.assertRaises(catory.ModelError):
            model.source(3, selection())
        mesh.cells.reverse()
        self.assertEqual(model.to_text(), before)

    def test_boundary_rows_are_checked_and_frozen(self):
        mesh = self.domain(2)
        mesh.boundaries["edge"] = [[1, 2]]
        model = self.model(mesh, False)
        model.traction("edge", tx=1)
        before = model.to_text()
        mesh.boundaries["edge"][0][:] = [False, 2]
        self.assertEqual(model.to_text(), before)
        with self.assertRaises(catory.ModelError):
            model.clamp("edge")
        self.assertEqual(model.to_text(), before)

    def test_iterable_cannot_rebind_during_transfer_or_prescription(self):
        mesh = self.domain(3)
        model = self.model(mesh, False)
        result = self.field(mesh)
        before = model.to_text()

        def overrides():
            yield 0, 1e-5
            mesh.cells.reverse()

        with self.assertRaises(catory.ModelError):
            model.thermal_expansion(result, alpha=2e-5, reference=20, element_alpha=overrides())
        mesh.cells.reverse()
        self.assertEqual(model.to_text(), before)

        def nodes():
            yield 0
            mesh.points.reverse()

        with self.assertRaises(catory.ModelError):
            model.clamp(nodes())
        mesh.points.reverse()
        self.assertEqual(model.to_text(), before)

    def test_solver_cannot_return_results_on_changed_mesh(self):
        mesh = self.domain(2)
        model = self.model(mesh, True)

        def run(*args, **kwargs):
            mesh.cells.reverse()
            return "", ""

        with patch("catory.models.engine.run_captured", side_effect=run), \
                patch.object(model, "_read") as read:
            with self.assertRaises(catory.ModelError):
                model.solve()
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
