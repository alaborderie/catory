"""Qualité géométrique facultative des maillages T3, sans solveur."""

import json
import math
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

EDITOR = Path(__file__).resolve().parents[1]
ROOT = EDITOR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.editor import (  # noqa: E402
    EditorError, EditorModel, ElasticMaterial, ModelError, Node, QualityError,
    QualityReport, Triangle, TriangleQuality, check_mesh_quality, import_gmsh,
)


def mesh(points, cells):
    return EditorModel(
        [Node(i, float(x), float(y)) for i, (x, y) in enumerate(points, 1)],
        [Triangle(i, *ids) for i, ids in enumerate(cells, 1)],
        ElasticMaterial(210e9, 0.3), 0.01)


def triangle_mesh(a, b, c):
    return mesh((a, b, c), ((1, 2, 3),))


class TriangleQualityTests(unittest.TestCase):
    def assertUnchanged(self, model, function):
        before = model.to_json()
        result = function(model)
        self.assertEqual(model.to_json(), before)
        return result

    def test_equilateral_exact(self):
        height = math.sqrt(3.0) / 2.0
        model = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.5, height))
        report = self.assertUnchanged(model, check_mesh_quality)
        self.assertIsInstance(report, QualityReport)
        self.assertEqual(report.triangle_count, 1)
        self.assertEqual(report.flagged_triangles, ())
        triangle = report.triangles[0]
        self.assertIsInstance(triangle, TriangleQuality)
        self.assertEqual(triangle.triangle_id, 1)
        self.assertAlmostEqual(triangle.area_m2, math.sqrt(3.0) / 4.0, places=15)
        self.assertAlmostEqual(triangle.min_edge_m, 1.0, places=15)
        self.assertAlmostEqual(triangle.max_edge_m, 1.0, places=15)
        self.assertEqual(triangle.min_angle_deg, 60.0)
        self.assertEqual(triangle.max_angle_deg, 60.0)
        self.assertEqual(triangle.aspect_ratio, 1.0)
        self.assertEqual(triangle.mean_ratio, 1.0)
        self.assertEqual(report.area_ratio, 1.0)
        self.assertEqual(report.min_angle_deg, 60.0)
        self.assertEqual(report.max_angle_deg, 60.0)
        self.assertEqual(report.max_aspect_ratio, 1.0)
        self.assertEqual(report.min_mean_ratio, 1.0)
        self.assertEqual(report.median_mean_ratio, 1.0)
        with self.assertRaises(FrozenInstanceError):
            triangle.area_m2 = 0.0
        with self.assertRaises(FrozenInstanceError):
            report.triangle_count = 2

    def test_isosceles_right_triangle(self):
        model = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        report = check_mesh_quality(model)
        triangle = report.triangles[0]
        self.assertAlmostEqual(triangle.area_m2, 0.5, places=15)
        self.assertAlmostEqual(triangle.min_edge_m, 1.0, places=15)
        self.assertAlmostEqual(triangle.max_edge_m, math.sqrt(2.0), places=15)
        self.assertAlmostEqual(triangle.min_angle_deg, 45.0, places=12)
        self.assertAlmostEqual(triangle.max_angle_deg, 90.0, places=12)
        expected_aspect = (1.0 + math.sqrt(2.0)) / 2.0
        expected_mean = math.sqrt(3.0) / 2.0
        self.assertAlmostEqual(triangle.aspect_ratio, expected_aspect, places=14)
        self.assertAlmostEqual(triangle.mean_ratio, expected_mean, places=14)
        self.assertEqual(report.flagged_triangles, ())

    def test_sliver_flags_and_deterministic_worst_order(self):
        thin = ((0.0, 0.0), (1.0, 0.0), (0.5, 0.001))
        medium = ((2.0, 0.0), (3.0, 0.0), (2.5, 0.02))
        equilateral = ((4.0, 0.0), (5.0, 0.0), (4.5, math.sqrt(3.0) / 2.0))
        model = mesh(thin + medium + equilateral,
                     ((1, 2, 3), (4, 5, 6), (7, 8, 9)))
        before = model.to_json()
        report = check_mesh_quality(model)
        self.assertEqual(model.to_json(), before)
        self.assertEqual(report.triangle_count, 3)
        self.assertEqual(
            [t.triangle_id for t in report.flagged_triangles], [1, 2])
        self.assertLess(report.flagged_triangles[0].mean_ratio,
                        report.flagged_triangles[1].mean_ratio)
        self.assertLess(report.flagged_triangles[0].min_angle_deg, 15.0)
        self.assertGreater(report.flagged_triangles[0].aspect_ratio, 5.0)
        self.assertLess(report.min_mean_ratio, 0.3)
        self.assertGreater(report.max_aspect_ratio, 5.0)
        for _ in range(3):
            again = check_mesh_quality(model)
            self.assertEqual(
                [t.triangle_id for t in again.flagged_triangles], [1, 2])
            self.assertEqual(again, report)
        # Un seuil plus permissif ne signale plus les triangles modérés.
        relaxed = check_mesh_quality(
            model, min_angle_deg=0.01, max_angle_deg=179.9,
            max_aspect_ratio=1e6, min_mean_ratio=1e-8)
        self.assertEqual(relaxed.flagged_triangles, ())

    def test_scales_and_large_offset_invariance(self):
        base = triangle_mesh((0.0, 0.0), (8.0, 0.0), (0.0, 8.0))
        expected = check_mesh_quality(base).triangles[0]
        offset = float(2 ** 50)
        shifted = triangle_mesh(
            (offset, offset), (offset + 8.0, offset), (offset, offset + 8.0))
        shifted_triangle = check_mesh_quality(shifted).triangles[0]
        self.assertAlmostEqual(
            shifted_triangle.area_m2, expected.area_m2, places=10)
        self.assertAlmostEqual(
            shifted_triangle.min_edge_m, expected.min_edge_m, places=10)
        self.assertAlmostEqual(
            shifted_triangle.max_edge_m, expected.max_edge_m, places=10)
        self.assertAlmostEqual(
            shifted_triangle.min_angle_deg, expected.min_angle_deg, places=10)
        self.assertAlmostEqual(
            shifted_triangle.max_angle_deg, expected.max_angle_deg, places=10)
        self.assertAlmostEqual(
            shifted_triangle.aspect_ratio, expected.aspect_ratio, places=10)
        self.assertAlmostEqual(
            shifted_triangle.mean_ratio, expected.mean_ratio, places=10)

        height = math.sqrt(3.0) / 2.0
        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                model = triangle_mesh(
                    (0.0, 0.0), (scale, 0.0), (0.5 * scale, height * scale))
                report = check_mesh_quality(model)
                triangle = report.triangles[0]
                self.assertTrue(math.isfinite(triangle.area_m2))
                self.assertGreater(triangle.area_m2, 0.0)
                self.assertAlmostEqual(
                    triangle.area_m2 / (scale * scale),
                    math.sqrt(3.0) / 4.0, places=12)
                self.assertAlmostEqual(triangle.min_edge_m / scale, 1.0, places=12)
                self.assertAlmostEqual(triangle.max_edge_m / scale, 1.0, places=12)
                self.assertAlmostEqual(triangle.min_angle_deg, 60.0, places=9)
                self.assertAlmostEqual(triangle.max_angle_deg, 60.0, places=9)
                self.assertEqual(triangle.aspect_ratio, 1.0)
                self.assertEqual(triangle.mean_ratio, 1.0)
                self.assertEqual(report.flagged_triangles, ())

    def test_rejects_invalid_thresholds(self):
        model = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        invalid = [
            {"min_angle_deg": nan} for nan in (math.nan,)
        ] + [
            {"min_angle_deg": value} for value in (math.inf, -math.inf, True,
                                                    False, 0.0, -1.0, 60.0, 75.0)
        ] + [
            {"max_angle_deg": value} for value in (math.nan, math.inf, True,
                                                    0.0, 60.0, 45.0, 180.0)
        ] + [
            {"max_aspect_ratio": value} for value in (math.nan, math.inf, True,
                                                      0.5, 0.0, -2.0)
        ] + [
            {"min_mean_ratio": value} for value in (math.nan, math.inf, True,
                                                    0.0, -0.1, 1.0001)
        ] + [
            {"min_angle_deg": "15"},
            {"min_angle_deg": 10 ** 400},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(QualityError) as caught:
                    check_mesh_quality(model, **kwargs)
                self.assertIsInstance(caught.exception, ModelError)
                self.assertIsInstance(caught.exception, EditorError)

    def test_rejects_degenerate_triangle(self):
        with self.assertRaises(ModelError):
            mesh(((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)), ((1, 2, 3),))
        model = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        model.nodes[2] = Node(3, 2.0, 0.0)
        with self.assertRaises(ModelError):
            check_mesh_quality(model)

    def test_rejects_area_ratio_overflow(self):
        model = mesh(
            ((0.0, 0.0), (1e-100, 0.0), (0.0, 1e-100),
             (1e100, 0.0), (0.0, 1e100)),
            ((1, 2, 3), (1, 4, 5)))
        with self.assertRaises(QualityError) as caught:
            check_mesh_quality(model)
        self.assertIn("rapport d'aires", str(caught.exception))

    def test_rejects_underflowed_physical_area(self):
        model = triangle_mesh(
            (0.0, 0.0), (2e-162, 0.0), (0.0, 2e-162))
        with self.assertRaises(QualityError) as caught:
            check_mesh_quality(model)
        self.assertIn("aire", str(caught.exception))
        self.assertNotIsInstance(caught.exception, ZeroDivisionError)

    def test_cyclic_permutation_invariance_on_thin_triangle(self):
        e = 2.0 ** -33
        a = (0.0, 0.0)
        b = (1.0, 2.0)
        c = (1.0 - 2.0 * e, 2.0 + e)
        triangles = []
        reports = []
        for points in ((a, b, c), (b, c, a), (c, a, b)):
            report = check_mesh_quality(triangle_mesh(*points))
            triangle = report.triangles[0]
            self.assertAlmostEqual(triangle.max_angle_deg, 90.0, delta=1e-12)
            self.assertLess(triangle.min_angle_deg, 1e-6)
            triangles.append(triangle)
            reports.append(report.to_dict())
        self.assertEqual(triangles[1], triangles[0])
        self.assertEqual(triangles[2], triangles[0])
        self.assertEqual(reports[1], reports[0])
        self.assertEqual(reports[2], reports[0])

    def test_disordered_model_flags_worst_triangle_first(self):
        equilateral = ((0.0, 0.0), (1.0, 0.0),
                       (0.5, math.sqrt(3.0) / 2.0))
        medium = ((2.0, 0.0), (3.0, 0.0), (2.5, 0.02))
        thin = ((4.0, 0.0), (5.0, 0.0), (4.5, 0.001))
        model = mesh(equilateral + medium + thin,
                     ((1, 2, 3), (4, 5, 6), (7, 8, 9)))
        report = check_mesh_quality(model)
        self.assertEqual(
            [t.triangle_id for t in report.flagged_triangles], [3, 2])
        self.assertLess(report.flagged_triangles[0].mean_ratio,
                        report.flagged_triangles[1].mean_ratio)

    def test_rejects_empty_model(self):
        with self.assertRaises(ModelError):
            EditorModel([], [], ElasticMaterial(210e9, 0.3), 0.01)
        no_triangles = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        no_triangles.triangles.clear()
        with self.assertRaises(ModelError):
            check_mesh_quality(no_triangles)
        no_nodes = triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        no_nodes.nodes.clear()
        with self.assertRaises(ModelError):
            check_mesh_quality(no_nodes)

    def test_to_dict_strict_json_serialisable(self):
        points = ((0.0, 0.0), (1.0, 0.0), (0.5, 0.01),
                  (2.0, 0.0), (3.0, 0.0), (2.0, 1.0))
        model = mesh(points, ((1, 2, 3), (4, 5, 6)))
        report = check_mesh_quality(model)
        data = report.to_dict()
        text = json.dumps(data, allow_nan=False, sort_keys=True)
        restored = json.loads(text)
        self.assertEqual(restored["triangle_count"], 2)
        self.assertEqual(len(restored["triangles"]), 2)
        self.assertEqual(len(restored["flagged_triangles"]), 1)
        self.assertEqual(restored["flagged_triangles"][0]["triangle_id"], 1)
        self.assertEqual(
            set(restored["triangles"][0]),
            {"triangle_id", "area_m2", "min_edge_m", "max_edge_m",
             "min_angle_deg", "max_angle_deg", "aspect_ratio", "mean_ratio"})


class QualityCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(EDITOR / "run.py"), *args],
            cwd=ROOT, capture_output=True, text=True, check=False)

    def test_quality_cli_examples_read_only(self):
        for name in ("cantilever_2d.msh", "traction_strip.msh"):
            source = EDITOR / "examples" / name
            with self.subTest(name=name):
                model = import_gmsh(source, unit="mm", E_Pa=210e9, nu=0.3,
                                    thickness_m=0.01)
                expected = check_mesh_quality(model)
                before = source.read_bytes()
                stat_before = source.stat().st_mtime_ns

                text = self.run_cli("quality", str(source))
                # Le maillage MSH n'est pas un modèle JSON : erreur propre.
                self.assertEqual(text.returncode, 1)
                self.assertIn("erreur", text.stderr.lower())

                # Utiliser un modèle JSON temporaire, sans toucher au MSH.
                import tempfile
                with tempfile.TemporaryDirectory() as folder:
                    model_path = Path(folder) / "model.json"
                    model.save(model_path)
                    model_bytes = model_path.read_bytes()

                    result = self.run_cli("quality", str(model_path))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    self.assertIn("Qualité géométrique T3", result.stdout)
                    self.assertIn(
                        f"{expected.triangle_count} triangles", result.stdout)

                    as_json = self.run_cli(
                        "quality", str(model_path), "--json")
                    self.assertEqual(as_json.returncode, 0, as_json.stderr)
                    self.assertEqual(as_json.stderr, "")
                    parsed = json.loads(as_json.stdout)
                    self.assertEqual(parsed, expected.to_dict())

                    strict = self.run_cli(
                        "quality", str(model_path), "--json",
                        "--min-angle", "0.01", "--max-angle", "179",
                        "--max-aspect", "1000000", "--min-mean-ratio", "0.000001")
                    self.assertEqual(strict.returncode, 0, strict.stderr)
                    strict_data = json.loads(strict.stdout)
                    self.assertEqual(strict_data["flagged_triangles"], [])

                    bad = self.run_cli(
                        "quality", str(model_path), "--min-angle", "60")
                    self.assertEqual(bad.returncode, 1)
                    self.assertIn("min_angle_deg", bad.stderr)

                    self.assertEqual(model_path.read_bytes(), model_bytes)
                self.assertEqual(source.read_bytes(), before)
                self.assertEqual(source.stat().st_mtime_ns, stat_before)

    def test_quality_cli_rejects_area_ratio_overflow_cleanly(self):
        model = mesh(
            ((0.0, 0.0), (1e-100, 0.0), (0.0, 1e-100),
             (1e100, 0.0), (0.0, 1e100)),
            ((1, 2, 3), (1, 4, 5)))
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            model_path = Path(folder) / "overflow.json"
            model.save(model_path)
            for extra in ((), ("--json",)):
                with self.subTest(extra=extra):
                    result = self.run_cli(
                        "quality", str(model_path), *extra)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("erreur", result.stderr.lower())
                    self.assertIn("rapport d'aires", result.stderr)

    def test_quality_cli_usage_errors(self):
        missing = self.run_cli("quality")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage attendu", missing.stderr)
        unknown = self.run_cli("quality", "model.json", "--inconnu", "1")
        self.assertEqual(unknown.returncode, 2)
        self.assertIn("option inconnue", unknown.stderr)

    def test_quality_cli_duplicate_options_and_missing_values(self):
        repeated = self.run_cli(
            "quality", "model.json", "--min-angle", "15", "--min-angle", "16")
        self.assertEqual(repeated.returncode, 2)
        self.assertIn("répétée", repeated.stderr)
        repeated_flag = self.run_cli(
            "quality", "model.json", "--json", "--json")
        self.assertEqual(repeated_flag.returncode, 2)
        self.assertIn("répétée", repeated_flag.stderr)
        for args in (
                ("quality", "model.json", "--min-angle"),
                ("quality", "model.json", "--max-angle", "--json")):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("valeur manquante", result.stderr)

    def test_cyclic_permutation_bit_identical_and_huge_int_threshold(self):
        pts = ((0.0, 0.0), (1.0, 0.0), (1.0, 2.0))
        reports = [
            check_mesh_quality(
                triangle_mesh(pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]),
                min_mean_ratio=0.692820323027551,
            )
            for i in range(3)
        ]
        first = reports[0]
        for rep in reports[1:]:
            self.assertEqual(rep.triangles[0], first.triangles[0])
            self.assertEqual(len(rep.flagged_triangles), len(first.flagged_triangles))
        with self.assertRaises(QualityError):
            check_mesh_quality(
                triangle_mesh((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                min_angle_deg=10**5000,
            )


if __name__ == "__main__":
    unittest.main()
