import math
import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
