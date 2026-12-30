"""Conformité géométrique facultative des interfaces, sans solveur."""

import math
import re
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

EDITOR = Path(__file__).resolve().parents[1]
ROOT = EDITOR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.editor import (  # noqa: E402
    ConformityError, EditorModel, ElasticMaterial, InterfaceIssue, ModelError,
    NodalForce, Node, Triangle, check_interface_conformity, import_gmsh,
    require_interface_conformity,
)


def naive_conformity_oracle(model):
    """Toutes les paires, en arithmétique exacte sur les valeurs stockées."""
    points = {n.id: (Fraction(n.x_m), Fraction(n.y_m)) for n in model.nodes}
    vertices = defaultdict(set)
    edges = defaultdict(set)
    for cell in model.triangles:
        for node in cell.nodes:
            vertices[node].add(cell.id)
        for edge in combinations(sorted(cell.nodes), 2):
            edges[edge].add(cell.id)

    def aligned(a, b, p):
        x, y = points[a]
        u, v = points[b]
        s, t = points[p]
        return (u - x) * (t - y) == (v - y) * (s - x)

    issues = set()
    duplicates = defaultdict(set)
    for a, b in combinations(points, 2):
        if points[a] == points[b]:
            duplicates[points[a]].update((a, b))
    for group in duplicates.values():
        cells = set().union(*(vertices[i] for i in group))
        issues.add(("coincident_nodes", tuple(sorted(group)), tuple(sorted(cells))))

    # Sur une droite, l'ordre lexicographique ordonne aussi les verticales.
    for p, point in points.items():
        for (a, b), owners in edges.items():
            low, high = sorted((points[a], points[b]))
            if low < point < high and aligned(a, b, p):
                issues.add(("hanging_node", (p, a, b),
                            tuple(sorted(vertices[p] | owners))))
    for first, second in combinations(sorted(edges), 2):
        a, b = first
        c, d = second
        lo, hi = sorted((points[a], points[b]))
        start, end = sorted((points[c], points[d]))
        if (max(lo, start) < min(hi, end)
                and aligned(a, b, c) and aligned(a, b, d)):
            issues.add(("collinear_edges", first + second,
                        tuple(sorted(edges[first] | edges[second]))))
    return issues


PAIR = ((1, 2, 3), (4, 5, 6))
BASE = ((0, 0), (6, 0), (0, 6))
TEE = BASE + ((3, 0), (2, -2), (4, -2))
CRACK = BASE + ((0, 0), (6, 0), (0, -6))
PARTIAL = BASE + ((3, 0), (9, 0), (9, -3))
SHARED = BASE + ((0, -6),)
SHARED_CELLS = ((1, 2, 3), (2, 1, 4))


def mesh(points, cells=PAIR):
    return EditorModel(
        [Node(i, float(x), float(y)) for i, (x, y) in enumerate(points, 1)],
        [Triangle(i, *ids) for i, ids in enumerate(cells, 1)],
        ElasticMaterial(210e9, 0.3), 0.01)


def grid(width, height, hole=None):
    stride = width + 1
    points = [(x, y) for y in range(height + 1) for x in range(stride)]
    cells = []
    for y in range(height):
        for x in range(width):
            if (x, y) == hole:
                continue
            a = 1 + x + y * stride
            b, c, d = a + 1, a + stride + 1, a + stride
            cells.extend(((a, b, c), (a, c, d)))
    return mesh(points, cells)


class InterfaceConformityTests(unittest.TestCase):
    def check_mesh(self, model, expected=None, *, small=True):
        before = model.to_json()
        issues = check_interface_conformity(model)
        self.assertEqual(model.to_json(), before)
        self.assertIsInstance(issues, tuple)
        self.assertEqual(model.check_interface_conformity(), issues)
        self.assertEqual(model.to_json(), before)
        positions = {n.id: (n.x_m, n.y_m) for n in model.nodes}
        actual = set()
        for issue in issues:
            self.assertIsInstance(issue, InterfaceIssue)
            actual.add((issue.kind, issue.nodes, issue.cells))
            ids = issue.nodes[:1] if issue.kind == "coincident_nodes" else issue.nodes
            self.assertEqual(issue.coordinates_m, tuple(positions[i] for i in ids))
            self.assertTrue(issue.message.strip())
            with self.assertRaises(FrozenInstanceError):
                issue.message = ""
        self.assertEqual(len(actual), len(issues))
        if small:
            self.assertEqual(actual, naive_conformity_oracle(model))
        if expected is not None:
            self.assertEqual(actual, expected)
        if issues:
            with self.assertRaises(ConformityError) as caught:
                require_interface_conformity(model)
            self.assertIsInstance(caught.exception, ModelError)
            self.assertEqual(caught.exception.issues, issues)
        else:
            self.assertIs(require_interface_conformity(model), model)
        self.assertEqual(model.to_json(), before)
        return issues

    def test_shared_edge_vertex_hole_and_collinear_endpoint(self):
        self.check_mesh(mesh(SHARED, SHARED_CELLS), set())
        self.check_mesh(mesh(BASE + ((-2, -1), (-1, -2)),
                             ((1, 2, 3), (1, 4, 5))), set())
        self.check_mesh(grid(3, 3, hole=(1, 1)), set())
        self.check_mesh(mesh(((0, 0), (3, 0), (0, 2), (6, 0), (6, -2)),
                             ((1, 2, 3), (2, 4, 5))), set())

    def test_gmsh_examples(self):
        for name in ("cantilever_2d.msh", "traction_strip.msh",
                     "series_bimaterial.msh"):
            with self.subTest(name=name):
                model = import_gmsh(EDITOR / "examples" / name, unit="mm",
                                    E_Pa=210e9, nu=0.3, thickness_m=0.01)
                self.check_mesh(model, set())

    def test_distinct_ids_at_point_only(self):
        self.check_mesh(mesh(BASE + ((0, 0), (-2, -1), (-1, -2))), {
            ("coincident_nodes", (1, 4), (1, 2)),
        })

    def test_all_cells_incident_to_hanging_vertex(self):
        points = TEE + ((3, -3),)
        cells = ((4, 5, 7), (1, 2, 3), (4, 7, 6))
        self.check_mesh(mesh(points, cells), {
            ("hanging_node", (4, 1, 2), (1, 2, 3)),
        })

    def test_hanging_nodes(self):
        for points, edge in (
            (TEE, (1, 2)),
            (tuple((y, x) for x, y in TEE), (1, 2)),
            (BASE + ((3, 3), (6, 5), (5, 6)), (2, 3)),
        ):
            with self.subTest(edge=edge, point=points[3]):
                issue, = self.check_mesh(mesh(points), {
                    ("hanging_node", (4, *edge), (1, 2)),
                })
                self.assertEqual(issue.coordinates_m[0], points[3])
                self.assertRegex(issue.message, r"\bm\b|\bmètres?\b")
                for node in issue.nodes:
                    self.assertRegex(issue.message, rf"(?<!\d){node}(?!\d)")

    def test_partial_collinear_edges(self):
        for points, (a, b) in (
            (PARTIAL, (1, 2)),
            (tuple((y, x) for x, y in PARTIAL), (1, 2)),
            (BASE + ((3, 3), (9, -3), (9, 3)), (3, 2)),
        ):
            with self.subTest(points=points):
                edge = tuple(sorted((a, b)))
                self.check_mesh(mesh(points), {
                    ("collinear_edges", (*edge, 4, 5), (1, 2)),
                    ("hanging_node", (4, *edge), (1, 2)),
                    ("hanging_node", (b, 4, 5), (1, 2)),
                })

    def test_unwelded_crack(self):
        self.check_mesh(mesh(CRACK), {
            ("coincident_nodes", (1, 4), (1, 2)),
            ("coincident_nodes", (2, 5), (1, 2)),
            ("collinear_edges", (1, 2, 4, 5), (1, 2)),
        })
        crack_issues = self.check_mesh(mesh(CRACK))
        self.assertEqual(
            [item.kind for item in crack_issues],
            ["coincident_nodes", "coincident_nodes", "collinear_edges"],
        )

    def test_one_ulp_gap(self):
        for level in (1.0, float(2**20)):
            for sign in (-1, 1):
                near = math.nextafter(level, sign * math.inf)
                for shape in (TEE, CRACK, PARTIAL,
                              BASE + ((0, 0), (-2, -1), (-1, -2))):
                    for offset in (level, near):
                        with self.subTest(level=level, sign=sign, shape=shape,
                                          offset=offset):
                            points = [(x, level - sign * y) for x, y in BASE]
                            points.extend((x, offset - sign * y)
                                          for x, y in shape[3:])
                            issues = self.check_mesh(mesh(points))
                            self.assertEqual(bool(issues), offset == level)
        # Nœud oblique à 1 ULP restant dans la boîte [0, 6] x [0, 6] de
        # l'hypoténuse (6, 0)-(0, 6) : exerce directement _orient2d_exact.
        oblique_near = BASE + ((3.0, math.nextafter(3.0, math.inf)),
                               (5.0, 4.0), (4.0, 5.0))
        self.check_mesh(mesh(oblique_near), set())
        # Zéro signé -0.0 sur le premier nœud du groupe : normalisé en +0.0.
        signed_zero = mesh(BASE + ((0.0, 0.0), (-2.0, -1.0), (-1.0, -2.0)))
        signed_zero.nodes[0] = Node(1, -0.0, -0.0)
        zero_issues = self.check_mesh(
            signed_zero, {("coincident_nodes", (1, 4), (1, 2))})
        zx, zy = zero_issues[0].coordinates_m[0]
        self.assertEqual((math.copysign(1.0, zx), math.copysign(1.0, zy)),
                         (1.0, 1.0))

    def test_orientation_cell_order_translation_and_scale(self):
        for shape in (TEE, CRACK, PARTIAL):
            expected = naive_conformity_oracle(mesh(shape))
            for order in permutations(range(3)):
                pair = tuple(tuple(cell[i] for i in order) for cell in PAIR)
                for cells in (pair, pair[::-1]):
                    with self.subTest(shape=shape, cells=cells):
                        self.check_mesh(mesh(shape, cells), expected)
            for scale in (1e-6, 1e-3, 1.0, 1e6):
                for shift in (0, 2**30):
                    with self.subTest(shape=shape, scale=scale, shift=shift):
                        points = [(shift + scale*x, shift + scale*y)
                                  for x, y in shape]
                        self.check_mesh(mesh(points), expected)

    def test_large_grid_then_hanging_node(self):
        model = grid(50, 20)
        self.assertEqual(len(model.triangles), 2000)
        self.check_mesh(model, set(), small=False)
        p = len(model.nodes) + 1
        model.nodes.extend((Node(p, 0.5, 0.), Node(p + 1, 0., -1.),
                            Node(p + 2, 1., -1.)))
        model.triangles.append(Triangle(2001, p, p + 1, p + 2))
        self.check_mesh(model, {("hanging_node", (p, 1, 2), (1, 2001))},
                        small=False)

    def run_validate(self, model, *options, status=0):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            before = path.read_bytes(), path.stat().st_mtime_ns
            result = subprocess.run(
                [sys.executable, "-B", str(EDITOR / "run.py"), "validate",
                 str(path), *options], cwd=directory, capture_output=True,
                text=True, timeout=30)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(result.stdout, "")
            if status == 0:
                self.assertEqual(result.stderr, "")
            else:
                self.assertTrue(result.stderr.strip())
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
            return result.stderr

    def test_default_validation_and_opt_in_diagnostics(self):
        for shape in (TEE, CRACK):
            with self.subTest(shape=shape):
                model = mesh([(x + 10.25, y + 20.5) for x, y in shape])
                for first in (1, 4):
                    model.fix(first, "x", 0.)
                    model.fix(first, "y", 0.)
                    model.fix(first + 1, "y", 0.)
                model.forces.append(NodalForce(3, "x", 1.))
                model.validate()
                model.validate_ready_for_solve()
                issues = self.check_mesh(model)
                self.assertTrue(issues)
                self.run_validate(model)
                error = self.run_validate(model, "--check-conformity", status=1)
                self.assertRegex(error, r"\bm\b|\bmètres?\b")
                numbers = {float(token) for token in re.findall(
                    r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", error)}
                for issue in issues:
                    self.assertIn(issue.message, error)
                    self.assertTrue(set(issue.nodes + issue.cells) <= numbers, error)
                    for point in issue.coordinates_m:
                        self.assertTrue(set(point) <= numbers, error)

    def test_cli_success_and_usage(self):
        model = mesh(SHARED, SHARED_CELLS)
        self.check_mesh(model, set())
        self.run_validate(model, "--check-conformity")
        self.run_validate(model, "--unknown", status=2)
        self.run_validate(model, "--check-conformity", "--check-conformity",
                          status=2)
        for bad_args in (("--unknown",), ("--unknown", "--check-conformity"),
                         ("--check-conformity",)):
            with self.subTest(bad_args=bad_args):
                proc = subprocess.run(
                    [sys.executable, "-B", str(EDITOR / "run.py"), "validate",
                     *bad_args], capture_output=True, text=True, timeout=30)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(proc.stdout, "")
                self.assertIn("usage attendu", proc.stderr)


if __name__ == "__main__":
    unittest.main()
