"""Pure-Python tests for `catory.polygon` (no Blood solver required)."""

from collections import Counter
from fractions import Fraction
import itertools
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402
from catory.polygon import (  # noqa: E402
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_VERTICES,
    MAX_REFINE,
    polygon,
)


L_BRACKET = (
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 1.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (0.0, 2.0),
)


def exact_triangle_moments(pa, pb, pc):
    """Exact rational integrals of (1, x, y, x^2, x*y, y^2) over triangle (pa, pb, pc)."""
    ax, ay = Fraction(pa[0]), Fraction(pa[1])
    bx, by = Fraction(pb[0]), Fraction(pb[1])
    cx, cy = Fraction(pc[0]), Fraction(pc[1])
    area = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
    mx = area * (ax + bx + cx) / 3
    my = area * (ay + by + cy) / 3
    mxx = area * (ax * ax + bx * bx + cx * cx + ax * bx + bx * cx + cx * ax) / 6
    myy = area * (ay * ay + by * by + cy * cy + ay * by + by * cy + cy * ay) / 6
    mxy = area * (
        2 * (ax * ay + bx * by + cx * cy)
        + ax * by + bx * ay
        + bx * cy + cx * by
        + cx * ay + ax * cy
    ) / 12
    return (area, mx, my, mxx, mxy, myy)


def exact_mesh_moments(mesh):
    """Sum exact rational triangle moments over all cells in a 2D T3 mesh."""
    totals = [Fraction(0)] * 6
    for a, b, c in mesh.cells:
        vals = exact_triangle_moments(mesh.points[a], mesh.points[b], mesh.points[c])
        for k in range(6):
            totals[k] += vals[k]
    return tuple(totals)


def exact_polygon_area_and_moments(vertices):
    """Exact rational (1, x, y, x^2, x*y, y^2) via Green's theorem on a CCW contour."""
    pts = [(Fraction(x), Fraction(y)) for x, y in vertices]
    n = len(pts)
    area = mx = my = mxx = mxy = myy = Fraction(0)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area += cross
        mx += (x0 + x1) * cross
        my += (y0 + y1) * cross
        mxx += (x0 * x0 + x0 * x1 + x1 * x1) * cross
        myy += (y0 * y0 + y0 * y1 + y1 * y1) * cross
        mxy += (x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * cross
    return (area / 2, mx / 6, my / 6, mxx / 12, mxy / 24, myy / 12)


def assert_valid_conforming_t3(test, mesh, n_contour, refine):
    """Independent topological and orientation verification of a 2D polygon T3 mesh."""
    expected_cells = (n_contour - 2) * (4 ** refine)
    expected_boundary = n_contour * (2 ** refine)
    expected_nodes = 1 + (expected_cells + expected_boundary) // 2
    expected_edges = (3 * expected_cells + expected_boundary) // 2

    test.assertEqual(mesh.dim, 2)
    test.assertEqual(len(mesh.cells), expected_cells)
    test.assertEqual(len(mesh.points), expected_nodes)

    # All vertices are used by at least one cell.
    used_nodes = {v for cell in mesh.cells for v in cell}
    test.assertEqual(used_nodes, set(range(len(mesh.points))))

    # Every cell has strictly positive exact area (CCW) and finite signed_measure.
    directed = Counter()
    undirected = Counter()
    for idx, (a, b, c) in enumerate(mesh.cells):
        area = exact_triangle_moments(mesh.points[a], mesh.points[b], mesh.points[c])[0]
        test.assertGreater(area, 0)
        test.assertTrue(math.isfinite(mesh.signed_measure(idx)))
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(min(u, v), max(u, v))] += 1

    # No duplicate directed half-edges; interior edges have opposite orientations.
    test.assertEqual(max(directed.values()), 1)
    test.assertEqual(len(undirected), expected_edges)
    exterior_directed = set()
    for (u, v), count in undirected.items():
        test.assertIn(count, (1, 2))
        if count == 2:
            test.assertEqual(directed[(u, v)], 1)
            test.assertEqual(directed[(v, u)], 1)
        else:
            edge = (u, v) if directed[(u, v)] == 1 else (v, u)
            exterior_directed.add(edge)

    test.assertEqual(len(exterior_directed), expected_boundary)
    # Euler characteristic V - E + F = 1 for a simply connected 2D domain.
    test.assertEqual(len(mesh.points) - len(undirected) + len(mesh.cells), 1)
    return exterior_directed


class LBracketAndMoments(unittest.TestCase):
    def test_l_bracket_exact_moments_and_refinement(self):
        expected = (
            Fraction(4),
            Fraction(5),
            Fraction(3),
            Fraction(28, 3),
            Fraction(3),
            Fraction(10, 3),
        )
        self.assertEqual(exact_polygon_area_and_moments(L_BRACKET), expected)
        for refine in (0, 1, 2, 3):
            for contour in (L_BRACKET, tuple(reversed(L_BRACKET))):
                with self.subTest(refine=refine, ccw=(contour == L_BRACKET)):
                    mesh = polygon(contour, refine=refine)
                    exterior = assert_valid_conforming_t3(self, mesh, len(L_BRACKET), refine)
                    self.assertEqual(exact_mesh_moments(mesh), expected)
                    # Default boundary group contains every exterior facet in CCW orientation.
                    self.assertEqual(set(mesh.group("boundary")), exterior)
                    self.assertEqual(len(mesh.group("boundary")), len(exterior))
                    self.assertAlmostEqual(
                        math.fsum(mesh.measure(e) for e in mesh.group("boundary")),
                        10.0,
                        places=12,
                    )

    def test_convex_and_concave_shapes(self):
        shapes = {
            "triangle": [(0, 0), (2, 0), (0.5, 1.5)],
            "square": [(0, 0), (1, 0), (1, 1), (0, 1)],
            "u_shape": [(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)],
            "star": [
                (0.0, -2.0), (0.5, -0.5), (2.0, 0.0), (0.5, 0.5),
                (0.0, 2.0), (-0.5, 0.5), (-2.0, 0.0), (-0.5, -0.5),
            ],
            "comb": [
                (0, 0), (5, 0), (5, 3), (4, 3), (4, 1),
                (3, 1), (3, 3), (2, 3), (2, 1), (1, 1), (1, 3), (0, 3),
            ],
            "spiral": [
                (0, 0), (5, 0), (5, 5), (0, 5), (0, 2), (3, 2),
                (3, 3), (1, 3), (1, 4), (4, 4), (4, 1), (0, 1),
            ],
            "deep_chevron": [(0, 0), (4, 0), (2, 3), (2, 0.25)],
        }
        for name, pts in shapes.items():
            expected = exact_polygon_area_and_moments(pts)
            for refine in (0, 1):
                with self.subTest(shape=name, refine=refine):
                    mesh = polygon(pts, refine=refine)
                    assert_valid_conforming_t3(self, mesh, len(pts), refine)
                    self.assertEqual(exact_mesh_moments(mesh), expected)


class BoundaryGroupsAndInversion(unittest.TestCase):
    def test_cw_inversion_preserves_edge_ids_and_order(self):
        # CW contour of the L-bracket:
        # edge 0: (0,0)-(0,2), edge 1: (0,2)-(1,2), edge 2: (1,2)-(1,1),
        # edge 3: (1,1)-(3,1), edge 4: (3,1)-(3,0), edge 5: (3,0)-(0,0).
        cw = ((0.0, 0.0), (0.0, 2.0), (1.0, 2.0), (1.0, 1.0), (3.0, 1.0), (3.0, 0.0))
        groups = {
            "left": [0],
            "bottom": [5],
            "mixed_order": [4, 1, 0],
            "all": list(range(6)),
        }
        for refine in (0, 1, 2):
            with self.subTest(refine=refine):
                mesh = polygon(cw, boundaries=groups, refine=refine)
                exterior = assert_valid_conforming_t3(self, mesh, 6, refine)
                # Original vertices 0..5 are preserved in place.
                self.assertEqual(mesh.points[:6], list(cw))
                # Every facet in every group is a CCW exterior facet (outward normal).
                for gname, facets in mesh.boundaries.items():
                    for facet in facets:
                        self.assertIn(facet, exterior, msg=f"{gname}: {facet}")

                # Left edge (x=0, length 2) has outward normal (-1, 0).
                left_facets = mesh.group("left")
                self.assertEqual(len(left_facets), 2 ** refine)
                self.assertAlmostEqual(
                    math.fsum(mesh.measure(e) for e in left_facets), 2.0, places=12
                )
                for u, v in left_facets:
                    x0, y0 = mesh.points[u]
                    x1, y1 = mesh.points[v]
                    self.assertEqual(x0, 0.0)
                    self.assertEqual(x1, 0.0)
                    # Outward normal (dy, -dx) must point in -x direction -> dy < 0.
                    self.assertLess(y1 - y0, 0.0)

                # Bottom edge (y=0, length 3) has outward normal (0, -1).
                bottom_facets = mesh.group("bottom")
                self.assertEqual(len(bottom_facets), 2 ** refine)
                self.assertAlmostEqual(
                    math.fsum(mesh.measure(e) for e in bottom_facets), 3.0, places=12
                )
                for u, v in bottom_facets:
                    x0, y0 = mesh.points[u]
                    x1, y1 = mesh.points[v]
                    self.assertEqual(y0, 0.0)
                    self.assertEqual(y1, 0.0)
                    # Outward normal (dy, -dx) points in -y -> dx > 0.
                    self.assertGreater(x1 - x0, 0.0)

                # Order of edge IDs [4, 1, 0] is preserved in "mixed_order".
                step = 2 ** refine
                mixed = mesh.group("mixed_order")
                self.assertEqual(len(mixed), 3 * step)
                # First block: edge 4 (x=3, y from 0 to 1)
                self.assertTrue(all(mesh.points[u][0] == 3.0 and mesh.points[v][0] == 3.0
                                    for u, v in mixed[:step]))
                # Second block: edge 1 (y=2, x from 1 to 0)
                self.assertTrue(all(mesh.points[u][1] == 2.0 and mesh.points[v][1] == 2.0
                                    for u, v in mixed[step:2 * step]))
                # Third block: edge 0 (x=0, y from 2 to 0)
                self.assertTrue(all(mesh.points[u][0] == 0.0 and mesh.points[v][0] == 0.0
                                    for u, v in mixed[2 * step:]))

    def test_empty_boundaries_mapping(self):
        mesh = polygon(L_BRACKET, boundaries={})
        self.assertEqual(mesh.boundaries, {})
        mesh_empty_group = polygon(L_BRACKET, boundaries={"unused": []})
        self.assertEqual(mesh_empty_group.boundaries, {"unused": []})


class CollinearAndTransformations(unittest.TestCase):
    def test_collinear_boundary_segments(self):
        cases = [
            # Square with subdivided bottom and top edges.
            [(0, 0), (0.25, 0), (0.75, 0), (1, 0), (1, 1), (0.5, 1), (0, 1)],
            # Triangle with all three edges subdivided.
            [(0, 0), (1, 0), (2, 0), (1, 1), (0, 2), (0, 1)],
            # L-bracket with collinear vertices on both outer and re-entrant edges.
            [(0, 0), (1.5, 0), (3, 0), (3, 1), (2, 1), (1, 1), (1, 1.5), (1, 2), (0, 2)],
        ]
        for pts in cases:
            expected = exact_polygon_area_and_moments(pts)
            for refine in (0, 1):
                with self.subTest(n=len(pts), refine=refine):
                    mesh = polygon(
                        pts,
                        boundaries={"first": [0], "second": [1]},
                        refine=refine,
                    )
                    assert_valid_conforming_t3(self, mesh, len(pts), refine)
                    self.assertEqual(exact_mesh_moments(mesh), expected)
                    self.assertEqual(len(mesh.group("first")), 2 ** refine)
                    self.assertEqual(len(mesh.group("second")), 2 ** refine)

    def test_translation_and_scaling_invariance(self):
        base_area = Fraction(4)
        for scale in (1e-100, 1e-6, 1.0, 1e6, 1e100):
            scaled = [(x * scale, y * scale) for x, y in L_BRACKET]
            with self.subTest(scale=scale):
                mesh = polygon(scaled, refine=1)
                assert_valid_conforming_t3(self, mesh, len(L_BRACKET), 1)
                moments = exact_mesh_moments(mesh)
                self.assertEqual(moments, exact_polygon_area_and_moments(scaled))
                self.assertTrue(math.isclose(float(moments[0]), 4.0 * scale * scale, rel_tol=1e-14))

        for scale in (2.0 ** -100, 2.0 ** 100):
            scaled = [(x * scale, y * scale) for x, y in L_BRACKET]
            with self.subTest(dyadic_scale=scale):
                mesh = polygon(scaled, refine=1)
                assert_valid_conforming_t3(self, mesh, len(L_BRACKET), 1)
                expected_area = base_area * Fraction(scale) * Fraction(scale)
                self.assertEqual(exact_mesh_moments(mesh)[0], expected_area)

        for tx, ty in ((1e6, -1e6), (-1e9, 2e9), (1e12, 1e12)):
            shifted = [(x + tx, y + ty) for x, y in L_BRACKET]
            with self.subTest(shift=(tx, ty)):
                mesh = polygon(shifted, refine=1)
                assert_valid_conforming_t3(self, mesh, len(L_BRACKET), 1)
                self.assertEqual(exact_mesh_moments(mesh), exact_polygon_area_and_moments(shifted))
                self.assertEqual(exact_mesh_moments(mesh)[0], base_area)

    def test_extreme_aspect_ratio_and_near_collinear(self):
        sliver = [(0.0, 0.0), (1e50, 0.0), (0.0, 1e-50)]
        mesh = polygon(sliver, refine=1)
        assert_valid_conforming_t3(self, mesh, 3, 1)
        self.assertAlmostEqual(
            math.fsum(mesh.signed_measure(i) for i in range(len(mesh.cells))),
            0.5,
            places=12,
        )

        # Slightly non-collinear vertex is accepted and produces positive-area triangles.
        nearly_flat = [(0.0, 0.0), (1.0, 1e-12), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
        mesh2 = polygon(nearly_flat)
        assert_valid_conforming_t3(self, mesh2, 5, 0)
        self.assertEqual(exact_mesh_moments(mesh2), exact_polygon_area_and_moments(nearly_flat))

    def test_cyclic_permutations_and_determinism(self):
        expected = exact_polygon_area_and_moments(L_BRACKET)
        for base in (L_BRACKET, tuple(reversed(L_BRACKET))):
            for shift in range(len(base)):
                perm = base[shift:] + base[:shift]
                with self.subTest(reversed=(base != L_BRACKET), shift=shift):
                    m1 = polygon(perm, refine=1)
                    m2 = polygon(perm, refine=1)
                    self.assertEqual(m1.points, m2.points)
                    self.assertEqual(m1.cells, m2.cells)
                    self.assertEqual(m1.boundaries, m2.boundaries)
                    assert_valid_conforming_t3(self, m1, len(base), 1)
                    self.assertEqual(exact_mesh_moments(m1), expected)


class PathologicalAndRefusals(unittest.TestCase):
    def test_reject_self_intersections_and_touching(self):
        bad_contours = {
            "bowtie": [(0, 0), (2, 2), (2, 0), (0, 2)],
            "touching_vertex_on_edge": [(0, 0), (2, 0), (2, 2), (1, 0), (0, 2)],
            "collinear_overlap": [(0, 0), (2, 0), (2, 2), (0, 2), (0, 1), (2, 1), (2, 0.5), (0, 0.5)],
            "keyhole_slit_for_hole": [
                (0, 0), (4, 0), (4, 4), (0, 4),
                (0, 2), (1, 2), (1, 3), (3, 3), (3, 1), (1, 1), (1, 2), (0, 2),
            ],
            "backtracking_spike": [(0, 0), (2, 0), (1, 0), (1, 1), (0, 1)],
            "repeated_closing_vertex": list(L_BRACKET) + [L_BRACKET[0]],
            "duplicate_vertex": [(0, 0), (1, 0), (1, 0), (0, 1)],
            "all_collinear": [(0, 0), (1, 1), (2, 2), (3, 3)],
            "exact_float_collinear": [
                (0.5728887708850572, -0.3377250960745395),
                (0.9723095099389913, 0.8805528419816022),
                (1.1720198794659584, 1.489691811009673),
            ],
        }
        for name, pts in bad_contours.items():
            with self.subTest(case=name), self.assertRaises(catory.ModelError):
                polygon(pts)

    def test_reject_holes_never_silently_filled(self):
        hole = [(0.5, 0.25), (0.8, 0.25), (0.8, 0.75), (0.5, 0.75)]
        with self.assertRaisesRegex(catory.ModelError, "holes"):
            polygon(L_BRACKET, holes=[hole])
        with self.assertRaisesRegex(catory.ModelError, "holes"):
            polygon(L_BRACKET, holes=(hole for _ in range(10 ** 9)))
        with self.assertRaisesRegex(catory.ModelError, "holes"):
            polygon(L_BRACKET, holes=[None])
        with self.assertRaisesRegex(catory.ModelError, "holes"):
            polygon(L_BRACKET, holes="invalid")
        # Multi-ring list passed as vertices must be rejected, not silently stripped.
        with self.assertRaises(catory.ModelError):
            polygon([L_BRACKET, hole])

    def test_reject_invalid_inputs_and_boundaries(self):
        for bad_vertices in (
            [],
            [(0, 0), (1, 0)],
            "001001",
            {(0, 0), (1, 0), (0, 1)},
            {0: (0, 0), 1: (1, 0), 2: (0, 1)},
            [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
            [(0, 0), (math.nan, 0), (0, 1)],
            [(0, 0), (math.inf, 0), (0, 1)],
            [(0, 0), (True, 0), (0, 1)],
            [(0, 0), ("1", 0), (0, 1)],
        ):
            with self.subTest(vertices=bad_vertices), self.assertRaises(catory.ModelError):
                polygon(bad_vertices)

        for bad_boundaries in (
            [0, 1],
            {"": [0]},
            {1: [0]},
            {"a": {0, 1}},
            {"a": "01"},
            {"a": [0, 0]},
            {"a": [-1]},
            {"a": [6]},
            {"a": [True]},
            {"a": [0.5]},
        ):
            with self.subTest(boundaries=bad_boundaries), self.assertRaises(catory.ModelError):
                polygon(L_BRACKET, boundaries=bad_boundaries)

    def test_cost_limits_before_allocation(self):
        for bad_refine in (-1, True, 1.5, MAX_REFINE + 1, 10 ** 9):
            with self.subTest(refine=bad_refine), self.assertRaises(catory.ModelError):
                polygon(L_BRACKET, refine=bad_refine)

        # L-bracket has 4 base cells; refine=5 needs 4 * 1024 = 4096 cells.
        with self.assertRaisesRegex(catory.ModelError, "max_cells"):
            polygon(L_BRACKET, refine=5, max_cells=1000)

        # Huge generator stopped immediately at max_vertices without allocating 10^9 items.
        huge_vertices = ((float(i), 0.0) for i in range(10 ** 9))
        with self.assertRaisesRegex(catory.ModelError, "max_vertices"):
            polygon(huge_vertices, max_vertices=32)

        # Infinite/huge coordinate iterator inside a single vertex stopped in O(1).
        with self.assertRaisesRegex(catory.ModelError, "2 coordinates"):
            polygon([itertools.count()])
        with self.assertRaisesRegex(catory.ModelError, "2 coordinates"):
            polygon([range(2 * 10 ** 7)])

        # Huge integers (>4300 digits) still raise ModelError, not ValueError.
        with self.assertRaises(catory.ModelError):
            polygon(L_BRACKET, refine=10 ** 5000)
        with self.assertRaises(catory.ModelError):
            polygon(L_BRACKET, max_cells=-(10 ** 5000))

        # Huge boundary edge generator stopped immediately on out-of-range index.
        with self.assertRaises(catory.ModelError):
            polygon(L_BRACKET, boundaries={"bad": range(10 ** 9)})

        # Invalid limit arguments.
        for bad_limit in (0, -5, True, 1.5):
            with self.assertRaises(catory.ModelError):
                polygon(L_BRACKET, max_cells=bad_limit)
            with self.assertRaises(catory.ModelError):
                polygon(L_BRACKET, max_vertices=bad_limit)

    def test_overflow_and_refinement_precision_collapse(self):
        # Triangle area 0.5e400 overflows binary64; 0.5e-400 underflows to 0.0.
        with self.assertRaises(catory.ModelError):
            polygon([(0.0, 0.0), (1e200, 0.0), (0.0, 1e200)])
        with self.assertRaisesRegex(catory.ModelError, "positive binary64"):
            polygon([(0.0, 0.0), (1e-200, 0.0), (0.0, 1e-200)])

        # At x = 1e15, ULP is 0.125; refine=4 needs step 0.0625 -> collapses onto endpoint.
        shifted = [(1e15, 0.0), (1e15 + 1.0, 0.0), (1e15 + 1.0, 1.0), (1e15, 1.0)]
        with self.assertRaisesRegex(catory.ModelError, "collapsed|degenerate"):
            polygon(shifted, refine=4)

        # ULP-scale notch whose distinct walls share a rounded midpoint under refinement.
        ulp = lambda k: 1.0 + k * (2.0 ** -52)
        notch = [(ulp(x), ulp(y)) for x, y in ((12, 4), (6, 11), (2, 9), (11, 2), (4, 9))]
        with self.assertRaisesRegex(catory.ModelError, "coincident"):
            polygon(notch, refine=1)


if __name__ == "__main__":
    unittest.main()
