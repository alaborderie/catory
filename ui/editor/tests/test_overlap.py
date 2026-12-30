"""Superpositions de T3, avec découpage polygonal exact comme témoin."""

from contextlib import redirect_stderr
from fractions import Fraction
from io import StringIO
from itertools import permutations, product
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.editor import (
    Constraint, EditorModel, ElasticMaterial, ModelError, NodalForce, Node,
    Triangle, provenance, run, solve,
)
from ui.editor.examples import cantilever_2d, traction_strip


def exact_intersection_area(tri1_pts, tri2_pts):
    """Sutherland-Hodgman sur les valeurs binaires exactes, puis aire du lacet."""
    def cross(a, b, p):
        return ((b[0] - a[0]) * (p[1] - a[1])
                - (b[1] - a[1]) * (p[0] - a[0]))

    polygon = [(Fraction(x), Fraction(y)) for x, y in tri1_pts]
    clip = [(Fraction(x), Fraction(y)) for x, y in tri2_pts]
    if cross(*clip) < 0:
        clip.reverse()
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not polygon:
            return Fraction(0)
        previous = polygon[-1]
        d0 = cross(a, b, previous)
        output = []
        for current in polygon:
            d1 = cross(a, b, current)
            if (d0 >= 0) != (d1 >= 0):
                t = d0 / (d0 - d1)
                output.append(tuple(u + t * (v - u)
                                    for u, v in zip(previous, current)))
            if d1 >= 0:
                output.append(current)
            previous, d0 = current, d1
        polygon = output
    twice = sum((x * v - y * u for (x, y), (u, v) in
                 zip(polygon, polygon[1:] + polygon[:1])), Fraction(0))
    return abs(twice) / 2


def overlapping_pairs(model):
    points = {n.id: (n.x_m, n.y_m) for n in model.nodes}
    if len(model.triangles) <= 40:
        pairs = set()
        cells = [(cell.id, [points[i] for i in cell.nodes])
                 for cell in model.triangles]
        for i, (first, pts) in enumerate(cells):
            for second, other in cells[i + 1:]:
                if exact_intersection_area(pts, other) > 0:
                    pairs.add(tuple(sorted((first, second))))
        return pairs
    boxes = []
    for cell in model.triangles:
        pts = [points[i] for i in cell.nodes]
        xs, ys = zip(*pts)
        boxes.append((min(xs), max(xs), min(ys), max(ys), cell.id, pts))
    boxes.sort()
    pairs = set()
    for i, (_, right, bottom, top, first, pts) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            left, _, low, high, second, other = boxes[j]
            if left >= right:
                break
            if high > bottom and low < top and exact_intersection_area(pts, other) > 0:
                pairs.add(tuple(sorted((first, second))))
    return pairs


MATERIAL = ElasticMaterial(210e9, 0.3)
STAR = (((-3, -1), (3, -1), (0, 3)), ((-3, 1), (3, 1), (0, -3)))
BASE = ((0, 0), (6, 0), (0, 6))
TOUCH = ((2, 0), (1, -2), (3, -2))
OBLIQUE_TOUCH = ((3, 3), (5, 4), (4, 5))


def pair_model(first, second, *, shared=False):
    points = []
    cells = []
    for index, triangle in enumerate((first, second), 1):
        ids = []
        for point in triangle:
            if shared and point in points:
                ids.append(points.index(point) + 1)
            else:
                points.append(point)
                ids.append(len(points))
        cells.append(Triangle(index, *ids))
    nodes = [Node(i, *p) for i, p in enumerate(points, 1)]
    # Immobiliser séparément les deux cellules, même en cas d'articulation.
    fixed = {i for cell in cells for i in cell.nodes[:2]}
    constraints = [Constraint(i, axis, 0.0) for i in sorted(fixed) for axis in "xy"]
    return EditorModel(nodes, cells, MATERIAL, 0.01, constraints=constraints)


def grid(nx, ny, *, hole=None, overlap=None):
    nodes = [Node(1 + x + (nx + 1) * y, x, y)
             for y in range(ny + 1) for x in range(nx + 1)]
    cells = []
    for y in range(ny):
        for x in range(nx):
            if (x, y) == hole:
                continue
            a = 1 + x + (nx + 1) * y
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            cells.append(Triangle(len(cells) + 1, a, b, c))
            cells.append(Triangle(len(cells) + 1, a, c, d))
    fixed = [n.id for n in nodes if n.x_m == 0]
    if overlap is not None:
        x, y = overlap
        start = len(nodes) + 1
        for dx, dy in ((0.5, 0.125), (0.875, 0.125), (0.875, 0.375)):
            nodes.append(Node(len(nodes) + 1, x + dx, y + dy))
        cells.append(Triangle(len(cells) + 1, start, start + 1, start + 2))
        fixed.extend((start, start + 1))
    tip = (nx + 1) * (ny + 1)
    return EditorModel(
        nodes, cells, MATERIAL, 0.01,
        constraints=[Constraint(i, axis, 0.0) for i in fixed for axis in "xy"],
        forces=[NodalForce(tip, "x", 120.0), NodalForce(tip, "y", -75.0)])


def diagnostic(first, second):
    low, high = sorted((first, second))
    return rf"superposition.*triangles {low} et {high}\b"


class TriangleOverlapTests(unittest.TestCase):
    def check_mesh(self, model, expected=None):
        model.validate()
        self.assertEqual(overlapping_pairs(model), {expected} if expected else set())
        if expected:
            with self.assertRaisesRegex(ModelError, diagnostic(*expected)):
                model.validate_ready_for_solve()
        else:
            model.validate_ready_for_solve()

    def check_pair(self, first, second, positive, *, shared=False):
        area = exact_intersection_area(first, second)
        self.assertIsInstance(area, Fraction)
        if positive:
            self.assertGreater(area, 0)
        else:
            self.assertEqual(area, 0)
        self.check_mesh(pair_model(first, second, shared=shared),
                        (1, 2) if positive else None)

    def test_positive_area(self):
        for name, first, second in (
            ("croisement", *STAR),
            ("inclusion", BASE, ((1, 1), (2, 1), (1, 2))),
            ("sommet", BASE, ((0, 0), (2, 1), (1, 2))),
            ("bord", BASE, ((2, 0), (3, 1), (1, 1))),
            ("colinéaires", BASE, ((3, 0), (8, 0), (4, 3))),
            ("doublon", BASE, BASE),
        ):
            with self.subTest(case=name):
                self.check_pair(first, second, True)

    def test_zero_area(self):
        for name, second, shared in (
            ("interface", ((0, 0), (6, 0), (2, -2)), True),
            ("articulation", ((0, 0), (-1, 0), (0, -1)), True),
            ("sommet distinct", ((0, 0), (-1, 0), (0, -1)), False),
            ("jonction en T", TOUCH, False),
            ("jonction en T oblique", OBLIQUE_TOUCH, False),
            ("colinéaires opposées", ((3, 0), (8, 0), (4, -3)), False),
        ):
            with self.subTest(case=name):
                self.check_pair(BASE, second, False, shared=shared)

    def test_exact_collinear_underflow_refused_as_degenerate(self):
        # Témoin de sous-flux binary64 : exactement colinéaire en rationnel,
        # mais produit vectoriel flottant non nul dans validate().
        s = 2.0 ** -538
        t = 7.0 * (2.0 ** -56)
        collinear = ((-t * s, -5.0 * t * s / 4.0), (s, 5.0 * s / 4.0),
                     (8.0 * s, 10.0 * s))
        enclosing = ((-s, -s), (20.0 * s, -s), (-s, 25.0 * s))
        alone = EditorModel(
            [Node(i, x, y) for i, (x, y) in enumerate(collinear, 1)],
            [Triangle(1, 1, 2, 3)], MATERIAL, 0.01,
            constraints=[Constraint(1, "x", 0.0), Constraint(1, "y", 0.0),
                         Constraint(2, "x", 0.0), Constraint(2, "y", 0.0)],
        )
        alone.validate()
        with self.assertRaisesRegex(ModelError, r"triangle 1.*dégénéré"):
            alone.validate_ready_for_solve()
        nested = pair_model(collinear, enclosing)
        nested.validate()
        self.assertEqual(exact_intersection_area(collinear, enclosing), 0)
        with self.assertRaises(ModelError) as caught:
            nested.validate_ready_for_solve()
        self.assertRegex(str(caught.exception), r"triangle 1.*dégénéré")
        self.assertNotIn("superposition", str(caught.exception))

    def test_winding_vertex_and_cell_order(self):
        for first, second, positive in ((*STAR, True), (BASE, TOUCH, False)):
            for a, b in product(permutations(first), permutations(second)):
                for left, right in ((a, b), (b, a)):
                    with self.subTest(left=left, right=right):
                        self.check_pair(left, right, positive)

    def test_translation_and_scale(self):
        for scale, shift in product((1e-6, 1e-3, 1.0, 1e6), (0, 2**30)):
            for first, second, positive in ((*STAR, True), (BASE, TOUCH, False)):
                with self.subTest(scale=scale, shift=shift, positive=positive):
                    a, b = [tuple((shift + scale * x, shift + scale * y) for x, y in tri)
                            for tri in (first, second)]
                    self.check_pair(a, b, positive)

    def test_representable_gaps_and_slivers(self):
        for x in (1.0, float(2**20)):
            first = ((x, 0), (x, 2), (x - 1, 1))
            cases = [(math.nextafter(x, math.inf), False),
                     (x, False), (math.nextafter(x, -math.inf), True)]
            if x == 1.0:
                cases.append((x + 1e-12, False))
            for edge, positive in cases:
                with self.subTest(x=x, edge=edge):
                    self.check_pair(first, ((edge, 0), (edge, 2), (x + 1, 1)), positive)

    def test_editable_round_trip(self):
        model = pair_model(*STAR)
        model.validate()
        plane = model.to_plane_text()
        with TemporaryDirectory() as directory:
            source = Path(directory) / "model.json"
            model.save(source)
            loaded = EditorModel.load(source)
            self.assertEqual(loaded.to_dict(), model.to_dict())
            self.assertEqual(loaded.to_plane_text(), plane)
            self.check_mesh(loaded, (1, 2))

    def test_refusal_before_lock_preflight_and_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.json"
            pair_model(*STAR).save(source)
            for cli, exists in product((False, True), repeat=2):
                with self.subTest(cli=cli, exists=exists):
                    target = root / f"result-{cli}-{exists}.txt"
                    if exists:
                        target.write_bytes(b"ancien resultat\n")
                        before = target.stat()
                    args = [str(source), "1", str(target)]
                    with patch.object(solve, "LOCK_PATH", root / "fake.lock"), \
                            patch.object(solve, "heavy_lock") as lock, \
                            patch.object(solve, "preflight_memory") as memory, \
                            patch.object(solve, "run_plane_solver") as solver, \
                            patch.object(solve, "_write_result") as write:
                        if cli:
                            stderr = StringIO()
                            with redirect_stderr(stderr):
                                code = run.main(["solve", *args])
                            self.assertEqual(code, 1)
                            self.assertRegex(stderr.getvalue(), diagnostic(1, 2))
                        else:
                            with self.assertRaisesRegex(ModelError, diagnostic(1, 2)):
                                solve.solve_command(*args)
                        for operation in (lock, memory, solver, write):
                            operation.assert_not_called()
                    if exists:
                        self.assertEqual(target.read_bytes(), b"ancien resultat\n")
                        self.assertEqual(target.stat().st_ino, before.st_ino)
                        self.assertEqual(target.stat().st_mtime_ns, before.st_mtime_ns)
                    else:
                        self.assertFalse(target.exists())

    def test_examples(self):
        self.check_mesh(cantilever_2d.build_model(210e9))
        self.check_mesh(traction_strip.build_model())

    def test_ring(self):
        self.check_mesh(grid(3, 3, hole=(1, 1)))
        self.check_mesh(grid(3, 3, hole=(1, 1), overlap=(1, 0)), (3, 17))

    def test_large_grid(self):
        regular = grid(50, 20)
        self.assertEqual(len(regular.triangles), 2000)
        self.check_mesh(regular)
        self.check_mesh(grid(50, 20, overlap=(25, 10)), (1051, 2001))


@unittest.skipUnless(os.environ.get("CATORY_EDITOR_REAL_TESTS") == "1",
                     "solveur réel désactivé")
class RealOverlapTests(unittest.TestCase):
    def test_ring_equilibrium_and_overlap_refusal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.json"

            def invoke(model, target):
                model.save(source)
                return subprocess.run(
                    [sys.executable, str(ROOT / "ui/editor/run.py"), "solve",
                     str(source), "1", str(target)],
                    cwd=ROOT, capture_output=True, text=True, timeout=120)

            model = grid(3, 3, hole=(1, 1))
            target = root / "result.txt"
            success = invoke(model, target)
            self.assertEqual(success.returncode, 0, success.stderr)
            result = provenance.parse_result_v1(target.read_text(encoding="ascii"), model)
            for index, axis in enumerate("xy"):
                applied = math.fsum(f.value_N for f in model.forces if f.axis == axis)
                reaction = math.fsum(row[index] for row in result.reaction)
                self.assertAlmostEqual(reaction + applied, 0.0, delta=1e-4)
            by_id = {n.id: n for n in model.nodes}
            applied_moment = math.fsum(
                by_id[f.node].x_m * f.value_N if f.axis == "y"
                else -by_id[f.node].y_m * f.value_N
                for f in model.forces)
            reaction_moment = math.fsum(
                n.x_m * ry - n.y_m * rx
                for n, (rx, ry) in zip(model.nodes, result.reaction))
            self.assertAlmostEqual(applied_moment, -585.0, delta=1e-9)
            self.assertAlmostEqual(reaction_moment + applied_moment, 0.0, delta=1e-3)

            rejected = root / "rejected.txt"
            failure = invoke(grid(3, 3, hole=(1, 1), overlap=(1, 0)), rejected)
            self.assertEqual(failure.returncode, 1, failure.stderr)
            self.assertRegex(failure.stderr, diagnostic(3, 17))
            self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
