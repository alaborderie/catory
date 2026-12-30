import itertools
import json
import math
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import catory  # noqa: E402


REGULAR_DIHEDRAL_DEG = math.degrees(math.acos(1.0 / 3.0))
CUBE_CORNER_DIHEDRAL_DEG = math.degrees(math.acos(1.0 / math.sqrt(3.0)))


def triangle_mesh(points, cells=None):
    if cells is None:
        cells = [tuple(range(len(points)))]
    return catory.Mesh(points, cells)


class TriangleQuality(unittest.TestCase):
    def test_equilateral(self):
        mesh = triangle_mesh([(0.0, 0.0), (1.0, 0.0),
                              (0.5, math.sqrt(3.0) / 2.0)])
        report = catory.mesh_quality(mesh)
        self.assertEqual(report.dimension, 2)
        self.assertEqual(report.element_count, 1)
        element = report.elements[0]
        self.assertIsInstance(element, catory.ElementQuality)
        self.assertEqual(element.element_index, 0)
        self.assertAlmostEqual(element.measure, math.sqrt(3.0) / 4.0, places=14)
        self.assertAlmostEqual(element.min_edge_m, 1.0, places=14)
        self.assertAlmostEqual(element.max_edge_m, 1.0, places=14)
        self.assertEqual(element.min_angle_deg, 60.0)
        self.assertEqual(element.max_angle_deg, 60.0)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.mean_ratio, 1.0)
        self.assertEqual(report.flagged_elements, ())

    def test_isosceles_right_triangle(self):
        mesh = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)])
        element = catory.mesh_quality(mesh).elements[0]
        self.assertEqual(element.min_angle_deg, 45.0)
        self.assertEqual(element.max_angle_deg, 90.0)
        self.assertAlmostEqual(element.measure, 0.5)
        self.assertAlmostEqual(element.mean_ratio, math.sqrt(3.0) / 2.0)
        self.assertAlmostEqual(element.aspect_ratio, (1.0 + math.sqrt(2.0)) / 2.0)

    def test_permutation_invariance_bit_for_bit(self):
        points = [(0.1, 0.2), (1.3, -0.4), (0.7, 1.1)]
        signatures = set()
        for permutation in itertools.permutations(range(3)):
            mesh = catory.Mesh(points, [permutation])
            element = catory.mesh_quality(mesh).elements[0]
            signatures.add((
                element.measure, element.min_edge_m, element.max_edge_m,
                element.min_angle_deg, element.max_angle_deg,
                element.aspect_ratio, element.mean_ratio,
            ))
        self.assertEqual(len(signatures), 1)

    def test_scales(self):
        base = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0)]
        reference = catory.mesh_quality(triangle_mesh(base)).elements[0]
        for scale in (1e-100, 1e100):
            scaled = [(x * scale, y * scale) for x, y in base]
            element = catory.mesh_quality(triangle_mesh(scaled)).elements[0]
            self.assertAlmostEqual(element.measure,
                                   reference.measure * scale * scale,
                                   delta=abs(element.measure) * 1e-12 + 1e-320)
            self.assertAlmostEqual(element.min_edge_m,
                                   reference.min_edge_m * scale,
                                   delta=abs(element.min_edge_m) * 1e-12 + 1e-320)
            self.assertAlmostEqual(element.max_edge_m,
                                   reference.max_edge_m * scale,
                                   delta=abs(element.max_edge_m) * 1e-12 + 1e-320)
            self.assertEqual(element.min_angle_deg, reference.min_angle_deg)
            self.assertEqual(element.max_angle_deg, reference.max_angle_deg)
            self.assertEqual(element.aspect_ratio, reference.aspect_ratio)
            self.assertEqual(element.mean_ratio, reference.mean_ratio)

    def test_sliver_flagged_and_disordered_sorting(self):
        points = [
            # Good triangle (cell 0)
            (0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0),
            # Mild sliver (cell 1)
            (3.0, 0.0), (4.0, 0.0), (3.5, 0.05),
            # Worse sliver (cell 2)
            (6.0, 0.0), (7.0, 0.0), (6.5, 0.005),
        ]
        cells = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
        report = catory.mesh_quality(triangle_mesh(points, cells))
        self.assertEqual([e.element_index for e in report.elements], [0, 1, 2])
        self.assertEqual([e.element_index for e in report.flagged_elements], [2, 1])
        worst_first = report.flagged_elements
        self.assertLessEqual(worst_first[0].mean_ratio, worst_first[1].mean_ratio)
        self.assertGreater(worst_first[0].aspect_ratio, 5.0)
        self.assertLess(worst_first[0].min_angle_deg, 15.0)

    def test_thin_triangle_aspect_does_not_underflow(self):
        mesh = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1e-170)])
        element = catory.mesh_quality(mesh).elements[0]
        self.assertTrue(math.isfinite(element.aspect_ratio))
        self.assertAlmostEqual(element.aspect_ratio, 5e169,
                               delta=5e169 * 1e-12)
        self.assertGreater(element.min_angle_deg, 0.0)
        self.assertGreater(element.mean_ratio, 0.0)

    def test_aspect_ratio_overflow_raises(self):
        mesh = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1e-310)])
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(mesh)

    def test_measure_ratio_overflow(self):
        small = 1e-150
        large = 1e150
        points = [
            (0.0, 0.0), (small, 0.0), (0.0, small),
            (large, large), (2.0 * large, large), (large, 2.0 * large),
        ]
        mesh = triangle_mesh(points, [(0, 1, 2), (3, 4, 5)])
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(mesh)


class TetrahedronQuality(unittest.TestCase):
    def test_regular_tetrahedron(self):
        points = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                  (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]
        report = catory.mesh_quality(triangle_mesh(points))
        self.assertEqual(report.dimension, 3)
        element = report.elements[0]
        self.assertAlmostEqual(element.measure, 1.0 / 3.0, places=14)
        self.assertAlmostEqual(element.min_edge_m, math.sqrt(2.0), places=14)
        self.assertAlmostEqual(element.max_edge_m, math.sqrt(2.0), places=14)
        self.assertEqual(element.min_angle_deg, REGULAR_DIHEDRAL_DEG)
        self.assertEqual(element.max_angle_deg, REGULAR_DIHEDRAL_DEG)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.mean_ratio, 1.0)
        self.assertEqual(report.flagged_elements, ())

    def test_cube_corner_tetrahedron(self):
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                  (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        element = catory.mesh_quality(triangle_mesh(points)).elements[0]
        self.assertAlmostEqual(element.measure, 1.0 / 6.0, places=15)
        self.assertAlmostEqual(element.min_angle_deg, CUBE_CORNER_DIHEDRAL_DEG,
                               places=12)
        self.assertAlmostEqual(element.max_angle_deg, 90.0, places=12)
        self.assertAlmostEqual(element.aspect_ratio,
                               (math.sqrt(3.0) + 1.0) / 2.0, places=12)
        self.assertLess(element.mean_ratio, 1.0)

    def test_asymmetric_tetrahedron_values(self):
        points = [(0.0, 0.0, 0.0), (2.0, 1.0, 0.0),
                  (-1.0, 3.0, 1.0), (1.0, -2.0, 4.0)]
        element = catory.mesh_quality(triangle_mesh(points)).elements[0]
        self.assertAlmostEqual(element.aspect_ratio, 1.693116869, places=8)
        self.assertAlmostEqual(element.mean_ratio, 0.676299971, places=8)
        self.assertAlmostEqual(element.min_angle_deg, 45.774361584, places=8)
        self.assertAlmostEqual(element.max_angle_deg, 101.490459904, places=8)

    def test_small_dihedral_angles_stay_positive(self):
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                  (0.0, 1.0, 0.0), (0.0, 0.0, 1e-8)]
        element = catory.mesh_quality(triangle_mesh(points)).elements[0]
        self.assertTrue(math.isfinite(element.min_angle_deg))
        self.assertGreater(element.min_angle_deg, 0.0)
        self.assertLess(element.min_angle_deg, 1e-5)
        self.assertAlmostEqual(element.max_angle_deg, 90.0, places=6)
        self.assertGreater(element.aspect_ratio, 1e7)

    def test_coplanar_tetrahedron_raises(self):
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                  (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(triangle_mesh(points))

    def test_volume_underflow_raises(self):
        small = 1e-110
        points = [(0.0, 0.0, 0.0), (small, 0.0, 0.0),
                  (0.0, small, 0.0), (0.0, 0.0, small)]
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(triangle_mesh(points))

    def test_permutation_invariance_bit_for_bit(self):
        points = [(0.1, 0.2, -0.3), (1.3, -0.4, 0.2),
                  (0.7, 1.1, 0.5), (-0.2, 0.6, 1.4)]
        signatures = set()
        for permutation in itertools.permutations(range(4)):
            mesh = catory.Mesh(points, [permutation])
            element = catory.mesh_quality(mesh).elements[0]
            signatures.add((
                element.measure, element.min_edge_m, element.max_edge_m,
                element.min_angle_deg, element.max_angle_deg,
                element.aspect_ratio, element.mean_ratio,
            ))
        self.assertEqual(len(signatures), 1)

    def test_sliver_flagged(self):
        points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                  (0.0, 1.0, 0.0), (0.0, 0.0, 1e-3)]
        report = catory.mesh_quality(triangle_mesh(points))
        self.assertEqual(len(report.flagged_elements), 1)
        element = report.elements[0]
        self.assertGreater(element.aspect_ratio, 5.0)
        self.assertLess(element.mean_ratio, 0.3)

    def test_scales(self):
        base = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0),
                (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]
        reference = catory.mesh_quality(triangle_mesh(base)).elements[0]
        for scale in (1e-50, 1e50):
            scaled = [tuple(v * scale for v in p) for p in base]
            element = catory.mesh_quality(triangle_mesh(scaled)).elements[0]
            self.assertAlmostEqual(element.measure,
                                   reference.measure * scale ** 3,
                                   delta=abs(element.measure) * 1e-12 + 1e-320)
            self.assertAlmostEqual(element.min_edge_m,
                                   reference.min_edge_m * scale,
                                   delta=abs(element.min_edge_m) * 1e-12 + 1e-320)
            self.assertAlmostEqual(element.max_edge_m,
                                   reference.max_edge_m * scale,
                                   delta=abs(element.max_edge_m) * 1e-12 + 1e-320)
            self.assertEqual(element.min_angle_deg, reference.min_angle_deg)
            self.assertEqual(element.max_angle_deg, reference.max_angle_deg)
            self.assertEqual(element.aspect_ratio, reference.aspect_ratio)
            self.assertEqual(element.mean_ratio, reference.mean_ratio)

    def test_measure_ratio_overflow(self):
        small = 1e-80
        large = 1e100
        points = [
            (0.0, 0.0, 0.0), (small, 0.0, 0.0),
            (0.0, small, 0.0), (0.0, 0.0, small),
            (large, large, large), (2.0 * large, large, large),
            (large, 2.0 * large, large), (large, large, 2.0 * large),
        ]
        mesh = triangle_mesh(points, [(0, 1, 2, 3), (4, 5, 6, 7)])
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(mesh)

    def test_box_mesh(self):
        mesh = catory.box(2.0, 0.5, 1.5, 2, 2, 2)
        before_points = tuple(mesh.points)
        before_cells = tuple(mesh.cells)
        before_geometry = mesh._geometry
        report = catory.mesh_quality(mesh)
        self.assertEqual(report.dimension, 3)
        self.assertEqual(report.element_count, len(mesh.cells))
        self.assertEqual(len(report.elements), len(mesh.cells))
        self.assertGreater(report.min_measure, 0.0)
        self.assertGreaterEqual(report.measure_ratio, 1.0)
        self.assertTrue(math.isfinite(report.measure_ratio))
        self.assertGreater(report.min_mean_ratio, 0.0)
        self.assertLessEqual(report.min_mean_ratio, 1.0)
        self.assertLessEqual(report.median_mean_ratio, 1.0)
        self.assertEqual(tuple(mesh.points), before_points)
        self.assertEqual(tuple(mesh.cells), before_cells)
        self.assertIs(mesh._geometry, before_geometry)


class ThresholdsAndValidation(unittest.TestCase):
    def setUp(self):
        self.mesh2 = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
        self.mesh3 = triangle_mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])

    def test_defaults_by_dimension(self):
        self.assertEqual(
            catory.mesh_quality(self.mesh2).to_dict(),
            catory.mesh_quality(self.mesh2, min_angle_deg=15.0,
                                max_angle_deg=150.0).to_dict())
        self.assertEqual(
            catory.mesh_quality(self.mesh3).to_dict(),
            catory.mesh_quality(self.mesh3, min_angle_deg=10.0,
                                max_angle_deg=165.0).to_dict())

    def test_default_thresholds_discriminate_2d(self):
        # 12.1 deg min angle (between 3D default 10 and 2D default 15), max < 150.
        acute = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.7, 0.15)])
        r_acute = catory.mesh_quality(
            acute, max_aspect_ratio=1e9, min_mean_ratio=1e-9)
        self.assertTrue(10.0 < r_acute.min_angle_deg < 15.0)
        self.assertLess(r_acute.max_angle_deg, 150.0)
        self.assertEqual(len(r_acute.flagged_elements), 1)
        # 155.2 deg max angle (between 2D default 150 and 3D default 165).
        obtuse = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.5, 0.11)])
        r_obtuse = catory.mesh_quality(
            obtuse, min_angle_deg=1.0, max_aspect_ratio=1e9, min_mean_ratio=1e-9)
        self.assertTrue(150.0 < r_obtuse.max_angle_deg < 165.0)
        self.assertEqual(len(r_obtuse.flagged_elements), 1)
        # Representable extreme sliver (~1.25e308) must not overflow intermediately.
        near_max = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 4e-309)])
        r_max = catory.mesh_quality(near_max)
        self.assertTrue(math.isfinite(r_max.max_aspect_ratio))
        self.assertAlmostEqual(r_max.max_aspect_ratio / 1.25e308, 1.0, places=6)

    def test_default_thresholds_discriminate_3d(self):
        # 12.75 deg min dihedral (between 3D default 10 and 2D default 15), max 90.
        mild = triangle_mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                              (0.0, 1.0, 0.0), (0.0, 0.0, 0.16)])
        r_mild = catory.mesh_quality(
            mild, max_aspect_ratio=1e9, min_mean_ratio=1e-9)
        self.assertTrue(10.0 < r_mild.min_angle_deg < 15.0)
        self.assertLess(r_mild.max_angle_deg, 150.0)
        self.assertEqual(r_mild.flagged_elements, ())
        # 155+ deg max dihedral (between 2D default 150 and 3D default 165).
        flat = triangle_mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                              (0.0, 1.0, 0.0), (0.3, 0.3, 0.08)])
        r_flat = catory.mesh_quality(
            flat, min_angle_deg=1.0, max_aspect_ratio=1e9, min_mean_ratio=1e-9)
        self.assertTrue(150.0 < r_flat.max_angle_deg < 165.0)
        self.assertEqual(r_flat.flagged_elements, ())

    def test_invalid_scalar_thresholds(self):
        bad_values = [True, False, float("nan"), float("inf"),
                      float("-inf"), 10 ** 5000, "1"]
        for value in bad_values:
            for keyword in ("min_angle_deg", "max_angle_deg",
                            "max_aspect_ratio", "min_mean_ratio"):
                with self.subTest(keyword=keyword, value=type(value).__name__):
                    with self.assertRaises(catory.ModelError) as caught:
                        catory.mesh_quality(self.mesh2, **{keyword: value})
                    if isinstance(value, int) and not isinstance(value, bool):
                        self.assertLess(len(str(caught.exception)), 200)
        for keyword in ("max_aspect_ratio", "min_mean_ratio"):
            with self.subTest(keyword=keyword, value="None"):
                with self.assertRaises(catory.ModelError):
                    catory.mesh_quality(self.mesh2, **{keyword: None})

    def test_invalid_2d_bounds(self):
        for kwargs in (
            {"min_angle_deg": 0.0}, {"min_angle_deg": -1.0},
            {"min_angle_deg": 60.0}, {"min_angle_deg": 61.0},
            {"max_angle_deg": 60.0}, {"max_angle_deg": 180.0},
            {"max_angle_deg": 200.0}, {"max_aspect_ratio": 0.99},
            {"min_mean_ratio": 0.0}, {"min_mean_ratio": 1.01},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(catory.ModelError):
                    catory.mesh_quality(self.mesh2, **kwargs)

    def test_invalid_3d_bounds(self):
        for kwargs in (
            {"min_angle_deg": 0.0},
            {"min_angle_deg": REGULAR_DIHEDRAL_DEG},
            {"min_angle_deg": REGULAR_DIHEDRAL_DEG + 1.0},
            {"max_angle_deg": REGULAR_DIHEDRAL_DEG},
            {"max_angle_deg": 180.0},
            {"max_aspect_ratio": 0.5},
            {"min_mean_ratio": -0.1},
            {"min_mean_ratio": 1.1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(catory.ModelError):
                    catory.mesh_quality(self.mesh3, **kwargs)

    def test_invalid_mesh(self):
        for value in (None, object(), "mesh", [1, 2, 3]):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(catory.ModelError):
                    catory.mesh_quality(value)

        wrong_dim = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
        wrong_dim.dim = 4
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(wrong_dim)

        degenerate = triangle_mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
        degenerate.points[2] = (2.0, 0.0)
        with self.assertRaises(catory.ModelError):
            catory.mesh_quality(degenerate)

    def test_report_serialization_and_immutability(self):
        mesh = triangle_mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3.0) / 2.0),
             (3.0, 0.0), (4.0, 0.0), (3.5, 0.01)],
            [(0, 1, 2), (3, 4, 5)],
        )
        report = catory.mesh_quality(mesh)
        data = report.to_dict()
        text = json.dumps(data, allow_nan=False, sort_keys=True)
        decoded = json.loads(text)
        self.assertEqual(decoded["dimension"], 2)
        self.assertEqual(decoded["element_count"], 2)
        self.assertEqual(len(decoded["elements"]), 2)
        self.assertEqual(len(decoded["flagged_elements"]), 1)
        self.assertIsInstance(report.flagged_elements, tuple)
        self.assertIsInstance(report.elements, tuple)
        with self.assertRaises(FrozenInstanceError):
            report.element_count = 9
        with self.assertRaises(FrozenInstanceError):
            report.elements[0].measure = 0.0


if __name__ == "__main__":
    unittest.main()
