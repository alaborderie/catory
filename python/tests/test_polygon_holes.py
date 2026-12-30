"""Independent exact topology and integration checks. No solver required."""

from collections import Counter
from fractions import Fraction as Q
from itertools import chain, combinations, product, repeat
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from catory.errors import ModelError
from catory.polygon import polygon_with_holes


def box(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


OUTER = [(0, 0), (8, 0), (8, 3), (5, 3), (5, 5), (0, 5)]
HOLES = [[(1, 1), (1, 4), (2, 4), (2, 1)], [(4, 1), (4, 2), (7, 2), (7, 1)]]
MOMENTS = (28, 100, 64, Q(1486, 3), 208, Q(622, 3))


def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])


def moments(polygons):
    # Signed fans about the origin. Accumulate before dividing.
    sums = [0] * 6
    for ring in polygons:
        for (x, y), (u, v) in edges(ring):
            det = x*v - y*u
            terms = (1, x+u, y+v, x*x+x*u+u*u, (x+u)*(y+v)+x*y+u*v, y*y+y*v+v*v)
            for i, t in enumerate(terms):
                sums[i] += det*t
    return tuple(Q(s, d) for s, d in zip(sums, (2, 6, 6, 12, 24, 12)))


def inside(p, ring):
    winding = 0
    for a, b in edges(ring):
        d = cross(a, b, p)
        if d == 0 and all(min(x, y) <= z <= max(x, y) for x, y, z in zip(a, b, p)):
            return False
        if a[1] <= p[1] < b[1] and d > 0:
            winding += 1
        if b[1] <= p[1] < a[1] and d < 0:
            winding -= 1
    return winding != 0


def variants(ring):
    for order in (ring, ring[::-1]):
        for i in range(len(order)):
            yield order[i:] + order[:i]


def directed(ring, hole):
    return ring if (moments([ring])[0] < 0) == hole else ring[:1] + ring[:0:-1]


class Topology(unittest.TestCase):
    def check_mesh(self, outer, holes, level=0):
        mesh = polygon_with_holes(outer, holes, refine=level)
        rings = [directed(outer, False)] + [directed(h, True) for h in holes]
        originals = outer + list(chain.from_iterable(holes))
        n, h, k = len(originals), len(holes), 2**level
        f = (n + 2*h - 2)*k*k
        e = (3*f + n*k)//2
        v = e - f + 1 - h
        self.assertEqual(mesh.points[:n], originals)
        self.assertEqual((len(mesh.points), len(set(mesh.points)), len(mesh.cells)), (v, v, f))
        self.assertEqual(set(chain.from_iterable(mesh.cells)), set(range(v)))
        halves = Counter(edge for t in mesh.cells for edge in edges(t))
        self.assertEqual(set(halves.values()), {1})
        self.assertEqual(len({tuple(sorted(edge)) for edge in halves}), e)
        skin = {(a, b) for a, b in halves if (b, a) not in halves}
        self.assertEqual(len(skin), n*k)
        self.assertEqual(skin, set(mesh.boundaries["boundary"]))

        points = [tuple(map(Q, p)) for p in mesh.points] if level else originals
        ids = {p: i for i, p in enumerate(points)}
        groups = {}
        for i, ring in enumerate(rings):
            facets = []
            for a, b in edges(ring):
                path = [ids[tuple(Q(x*(k-j)+y*j, k) for x, y in zip(a, b))]
                        for j in range(k + 1)]
                facets.extend(zip(path, path[1:]))
            groups["outer" if i == 0 else f"hole_{i-1}"] = facets
        if holes:
            groups["holes"] = sum((groups[f"hole_{i}"] for i in range(h)), [])
        groups["boundary"] = groups["outer"] + groups.get("holes", [])
        self.assertEqual(mesh.boundaries, groups)

        triangles = [[points[i] for i in cell] for cell in mesh.cells]
        for i, t in enumerate(triangles):
            self.assertGreater(cross(*t), 0)
            self.assertGreater(mesh.signed_measure(i), 0)
            self.assertTrue(math.isfinite(mesh.signed_measure(i)))
        self.assertEqual(moments(triangles), moments(rings))
        if not level:
            # Separating-axis test including identical or partially coincident triangles.
            for t, u in combinations(triangles, 2):
                self.assertTrue(any(all(cross(a, b, p) <= 0 for p in other)
                                    for tri, other in ((t, u), (u, t)) for a, b in edges(tri)))
        for hole in holes:
            probes = [tuple(Q(sum(z), len(hole)) for z in zip(*hole))]
            for i, b in enumerate(hole):
                probes.append(tuple(Q(x+6*y+z, 8) for x, y, z in
                                    zip(hole[i-1], b, hole[(i+1) % len(hole)])))
            probes = [p for p in probes if inside(p, hole)]
            self.assertTrue(probes)
            for p in probes:
                self.assertFalse(any(all(cross(a, b, p) >= 0 for a, b in edges(t))
                                     for t in triangles))
            for i, j in halves:
                if i > j and (j, i) in halves:
                    continue
                a, b = points[i], points[j]
                self.assertFalse(inside(tuple(Q(x+y, 2) for x, y in zip(a, b)), hole))
                for c, d in edges(hole):
                    self.assertFalse(cross(a, b, c)*cross(a, b, d) < 0
                                     and cross(c, d, a)*cross(c, d, b) < 0)
        return mesh

    def test_exact_plate_and_nodal_reactions(self):
        for level in range(4):
            mesh = self.check_mesh(OUTER, HOLES, level)
            points = [tuple(map(Q, p)) for p in mesh.points]
            self.assertEqual(moments([[points[i] for i in t] for t in mesh.cells]), MOMENTS)
            kt = 50 * Q(4, 100)
            temperature = [20 + 3*x - 2*y for x, y in points]
            actual = [0]*len(points)
            expected = actual[:]
            for t in mesh.cells:
                det = cross(*(points[i] for i in t))
                grads = []
                for i in range(3):
                    x, y = points[t[i-2]]
                    u, v = points[t[i-1]]
                    grads.append(((y-v)/det, (u-x)/det))
                for i, (gx, gy) in zip(t, grads):
                    actual[i] += kt*det/2 * sum(temperature[j]*(gx*dx+gy*dy)
                                                for j, (dx, dy) in zip(t, grads))
            for a, b in mesh.boundaries["boundary"]:
                x, y = points[a]
                u, v = points[b]
                load = kt*(3*(v-y)+2*(u-x))/2
                expected[a] += load
                expected[b] += load
            self.assertEqual(actual, expected)

    def test_geometry(self):
        self.check_mesh(OUTER, [])
        self.check_mesh(OUTER[::-1], HOLES[:1], 1)
        self.check_mesh(box(0, 0, 20, 20), [box(3, y, 4, 1) for y in range(1, 18, 3)])
        self.check_mesh([(0, 0), (6, 0), (20, 0), (20, 12), (0, 12)], [
            [(1, 1), (3, 1), (7, 1), (7, 3), (4, 3), (4, 8), (1, 8)],
            [(14, 1), (15, 4), (19, 5), (15, 6), (14, 10), (13, 6), (9, 5), (13, 4)],
        ])
        self.check_mesh(box(0, 0, 24, 24), [box(x, y, 2, 2)
                        for x, y in product(range(2, 22, 5), repeat=2)])

    def test_different_dyadic_scales(self):
        outer = box(0, 0, 8, 8)
        holes = [box(Q(1, 1024), 1, 2, 3), box(3, Q(1, 16), 1, 2)]
        self.check_mesh(outer, holes, 1)

    def test_all_windings_and_rotations(self):
        for outer, h0, h1 in product(*map(variants, [OUTER, *HOLES])):
            rings = [outer, h0, h1]
            kwargs = dict(outer_boundaries={"wall": [4, 0, 3]},
                          hole_boundaries={"cuts": [(1, 3), (0, 2), (1, 0)]})
            m = polygon_with_holes(outer, [h0, h1], **kwargs)
            again = polygon_with_holes(outer, [h0, h1], **kwargs)
            self.assertEqual(vars(m), vars(again))
            self.assertEqual(m.points, outer+h0+h1)
            vertices = outer + h0 + h1
            self.assertEqual(moments([[vertices[i] for i in t] for t in m.cells]), MOMENTS)

            def facet(i, e):
                ring = rings[i]
                offset = sum(map(len, rings[:i]))
                pair = (offset+e, offset+(e+1) % len(ring))
                return pair if directed(ring, i > 0) == ring else pair[::-1]

            self.assertEqual(m.boundaries, {"wall": [facet(0, e) for e in (4, 0, 3)],
                                           "cuts": [facet(2, 3), facet(1, 2), facet(2, 0)]})

    def test_explicit_groups_only(self):
        for key in ("outer_boundaries", "hole_boundaries"):
            self.assertEqual(polygon_with_holes(OUTER, HOLES, **{key: {}}).boundaries, {})
        m = polygon_with_holes(OUTER, HOLES, hole_boundaries={"cut": [(1, 1), (0, 2)]}, refine=2)
        self.assertEqual(list(m.boundaries), ["cut"])
        self.assertEqual(len(m.boundaries["cut"]), 8)


class Refusals(unittest.TestCase):
    def test_bad_rings(self):
        for bad in ([], [(1, 1), (2, 1)], [(1, 1), (3, 3), (3, 1), (1, 3)],
                    [(1, 1), (2, 1), (2, 1), (2, 2)],
                    [(1, 1), (2, 1), (2, 2), (1, 1)],
                    [(1, 1), (3, 1), (2, 1), (2, 2)],
                    [(1, 1), (2, 1), (3, 1)],
                    [(1, 1), (3, 1), (3, 3), (2, 1), (1, 3)],
                    [(1, 1), (3, 1), (2, math.inf)],
                    [(1, 1), (3, 1), (math.nan, 3)]):
            with self.assertRaises(ModelError):
                polygon_with_holes(bad)
            with self.assertRaises(ModelError):
                polygon_with_holes(OUTER, [bad])
        for bad in (None, "abc", b"abc", bytearray(), {}, set(), 42):
            for outer, holes in ((bad, []), (OUTER, bad), (OUTER, [bad])):
                with self.assertRaises(ModelError):
                    polygon_with_holes(outer, holes)

    def test_contact_and_containment(self):
        outer = box(0, 0, 10, 10)
        for hole in (box(11, 1, 2, 2), box(-1, -1, 12, 12), box(8, 2, 3, 3),
                     box(0, 3, 2, 2), [(0, 0), (2, 1), (1, 2)],
                     [(0, 3), (1, 2), (1, 4)]):
            with self.assertRaises(ModelError):
                polygon_with_holes(outer, [hole])
        first = box(1, 1, 5, 5)
        for other in (box(2, 2, 1, 1), box(4, 4, 3, 3), box(6, 6, 1, 1),
                      box(6, 3, 1, 1), [(6, 3), (7, 2), (7, 4)]):
            for holes in ([first, other], [other, first]):
                with self.assertRaises(ModelError):
                    polygon_with_holes(outer, holes)

    def test_cost_and_bounded_streams(self):
        huge = 10**5000
        for key in ("max_cells", "max_vertices", "refine"):
            for value in (True, -huge, 1.5, None, huge if key == "refine" else 0):
                with self.assertRaises(ModelError):
                    polygon_with_holes(OUTER, HOLES, **{key: value})
        with self.assertRaises(ModelError):
            polygon_with_holes(OUTER, HOLES, refine=13)
        with self.assertRaisesRegex(ModelError, "max_cells"):
            polygon_with_holes(OUTER, HOLES, refine=2, max_cells=255)
        mesh = polygon_with_holes(iter(OUTER), map(iter, HOLES), refine=2,
                                  max_cells=256, max_vertices=14)
        self.assertEqual(len(mesh.cells), 256)
        with self.assertRaisesRegex(ModelError, "max_vertices"):
            polygon_with_holes(OUTER, HOLES, max_vertices=13)
        for outer, holes in ((repeat((1, 2)), []), (OUTER, repeat(HOLES[0])),
                             (OUTER, [repeat((1, 2))]), (OUTER, repeat([])),
                             ([repeat(1)], []), (OUTER, [[repeat(1)]]),
                             (OUTER, [[(huge, 0)]])):
            with self.assertRaises(ModelError):
                polygon_with_holes(outer, holes, max_vertices=20)

    def test_bad_groups(self):
        huge = 10**5000
        for bad in ([], {"": []}, {1: []}, {"a": {0}}, {"a": None}, {"a": [0, 0]},
                    {"a": [True]}, {"a": [-1]}, {"a": [6]}, {"a": [huge]}):
            with self.assertRaises(ModelError):
                polygon_with_holes(OUTER, HOLES, outer_boundaries=bad)
        for bad in ([], {"": []}, {1: []}, {"a": {(0, 0)}}, {"a": None},
                    {"a": [(1, 0), (1, 0)]}, {"wall": []}):
            with self.assertRaises(ModelError):
                polygon_with_holes(OUTER, HOLES, outer_boundaries={"wall": []}, hole_boundaries=bad)
        for pair in (1, None, "01", {0, 1}, {}, (), (0,), (0, 0, 1), repeat(1),
                     (-1, 2), (2, 0), (1, 4), (0, -1), (True, 1), (0, False),
                     (1.0, 0), (0, 0.5), (huge, 0), (0, huge)):
            with self.assertRaises(ModelError):
                polygon_with_holes(OUTER, HOLES, hole_boundaries={"bad": [pair]})

    def test_float_limits(self):
        for s in (1e-200, 1e200):
            with self.assertRaises(ModelError):
                polygon_with_holes(box(0, 0, 4*s, 4*s), [box(s, s, s, s)])
        with self.assertRaisesRegex(ModelError, "collapsed|degenerate|coincident"):
            polygon_with_holes(box(1e15, 0, 4, 4), [box(1e15+1, 1, 1, 1)], refine=4)
        u = math.ulp(1.)
        notch = [(1+x*u, 1+y*u) for x, y in ((12, 4), (6, 11), (2, 9), (11, 2), (4, 9))]
        with self.assertRaisesRegex(ModelError, "coincident"):
            polygon_with_holes(notch, refine=1)


if __name__ == "__main__":
    unittest.main()
