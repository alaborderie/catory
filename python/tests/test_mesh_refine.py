"""Uniform mesh refinement and conforming cross-family conversions."""

import copy
from collections import Counter
from fractions import Fraction
from itertools import combinations
import math
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.h8 import MeshH8, box_h8  # noqa: E402
from catory.mesh import _exact_determinant  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402


def _simplex_measure(points, cell):
    """Exact signed area (2D) or volume (3D) of a simplex as a Fraction."""
    num, den = _exact_determinant([points[node] for node in cell])
    divisor = 2 if len(cell) == 3 else 6
    return Fraction(num, divisor * den)


def _quad_area(points, cell):
    total = Fraction(0)
    for index in range(4):
        x0, y0 = points[cell[index]]
        x1, y1 = points[cell[(index + 1) % 4]]
        total += Fraction(x0) * Fraction(y1) - Fraction(x1) * Fraction(y0)
    return total / 2


def _unique_edges(cells):
    return {
        (a, b) if a < b else (b, a)
        for cell in cells
        for a, b in combinations(cell, 2)
    }


def _translated(points, shift):
    return [tuple(value + shift for value in point) for point in points]


class RefineT3Tests(unittest.TestCase):
    def test_levels_area_counts_and_shared_midpoints(self):
        base = catory.rectangle(2.0, 1.0, 2, 1)
        base_area = sum(
            (_simplex_measure(base.points, cell) for cell in base.cells),
            Fraction(0),
        )
        self.assertEqual(base_area, Fraction(2))

        level1 = catory.refine_t3(base, 1)
        self.assertIsInstance(level1, catory.Mesh)
        self.assertEqual(len(level1.cells), 4 * len(base.cells))
        self.assertEqual(len(level1.points),
                         len(base.points) + len(_unique_edges(base.cells)))
        self.assertEqual(len(set(level1.points)), len(level1.points))
        self.assertEqual(
            sum((_simplex_measure(level1.points, cell)
                 for cell in level1.cells), Fraction(0)),
            base_area)
        for cell in level1.cells:
            self.assertGreater(_simplex_measure(level1.points, cell), 0)

        level2 = catory.refine_t3(base, 2)
        self.assertEqual(len(level2.cells), 16 * len(base.cells))
        expected_nodes = (
            len(base.points)
            + len(_unique_edges(base.cells))
            + len(_unique_edges(level1.cells))
        )
        self.assertEqual(len(level2.points), expected_nodes)
        self.assertEqual(len(set(level2.points)), len(level2.points))
        self.assertEqual(
            sum((_simplex_measure(level2.points, cell)
                 for cell in level2.cells), Fraction(0)),
            base_area)
        for cell in level2.cells:
            self.assertGreater(_simplex_measure(level2.points, cell), 0)

    def test_boundary_group_propagation(self):
        base = catory.rectangle(2.0, 1.0, 2, 1)
        original_counts = {
            name: len(facets) for name, facets in base.boundaries.items()
        }
        original_lengths = {
            name: math.fsum(base.measure(facet) for facet in facets)
            for name, facets in base.boundaries.items()
        }
        for levels in (1, 2):
            with self.subTest(levels=levels):
                refined = catory.refine_t3(base, levels)
                factor = 2 ** levels
                for name, facets in refined.boundaries.items():
                    self.assertEqual(
                        len(facets), original_counts[name] * factor)
                    self.assertAlmostEqual(
                        math.fsum(refined.measure(facet) for facet in facets),
                        original_lengths[name], places=12)
                    for facet in facets:
                        self.assertIn(
                            tuple(sorted(facet)),
                            refined.exterior_facets())
                # The first-level boundary midpoints are present in the groups.
                refined1 = catory.refine_t3(base, 1)
                for name, facets in base.boundaries.items():
                    group_nodes = {
                        node for facet in refined1.boundaries[name]
                        for node in facet
                    }
                    for u, v in facets:
                        midpoint = tuple(
                            (a + b) / 2.0
                            for a, b in zip(base.points[u], base.points[v])
                        )
                        matches = [
                            index for index, point in
                            enumerate(refined1.points)
                            if point == midpoint
                        ]
                        self.assertEqual(len(matches), 1)
                        self.assertIn(matches[0], group_nodes)

    def test_plane_model_and_modal_compatibility(self):
        refined = catory.refine_t3(catory.rectangle(1.0, 0.5, 1, 1), 1)
        model = catory.PlaneModel(
            refined, 210e9, 0.3, thickness=1.0)
        model.fix("xmin", ux=0.0, uy=0.0)
        text = model.to_text()
        self.assertIn("element 1 ", text)
        self.assertEqual(text.count("element "), len(refined.cells))

        fixed = [
            (node, axis)
            for node, (x, _y) in enumerate(refined.points)
            if abs(x) <= 1e-15
            for axis in ("x", "y")
        ]
        result = catory.solve_modal_2d(
            refined, young_Pa=210e9, poisson=0.0,
            density_kg_m3=7850.0, thickness_m=1.0,
            fixed_dofs=fixed, n_modes=2)
        self.assertEqual(result.n_nodes, len(refined.points))
        self.assertEqual(result.n_elements, len(refined.cells))
        for mode in result.modes:
            self.assertGreater(mode.frequency_hz, 0.0)
            self.assertLess(mode.relative_residual, 1e-10)


class RefineT4Tests(unittest.TestCase):
    def test_levels_volume_and_positive_children(self):
        base = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        for levels, factor in ((1, 8), (2, 64)):
            with self.subTest(levels=levels):
                refined = catory.refine_t4(base, levels)
                self.assertIsInstance(refined, catory.Mesh)
                self.assertEqual(len(refined.cells), factor * len(base.cells))
                self.assertEqual(len(set(refined.points)), len(refined.points))
                volume = sum(
                    (_simplex_measure(refined.points, cell)
                     for cell in refined.cells), Fraction(0))
                self.assertEqual(volume, Fraction(1))
                for cell in refined.cells:
                    self.assertGreater(
                        _simplex_measure(refined.points, cell), 0)
        level1 = catory.refine_t4(base, 1)
        expected_nodes = (
            len(base.points) + len(_unique_edges(base.cells)))
        self.assertEqual(len(level1.points), expected_nodes)
        level2 = catory.refine_t4(base, 2)
        self.assertEqual(
            len(level2.points),
            expected_nodes + len(_unique_edges(level1.cells)))

    def test_boundary_group_propagation(self):
        base = catory.box(2.0, 1.0, 1.0, 2, 1, 1)
        original_counts = {
            name: len(facets) for name, facets in base.boundaries.items()
        }
        original_areas = {
            name: math.fsum(base.measure(facet) for facet in facets)
            for name, facets in base.boundaries.items()
        }
        for levels in (1, 2):
            with self.subTest(levels=levels):
                refined = catory.refine_t4(base, levels)
                factor = 4 ** levels
                exterior = refined.exterior_facets()
                for name, facets in refined.boundaries.items():
                    self.assertEqual(
                        len(facets), original_counts[name] * factor)
                    self.assertAlmostEqual(
                        math.fsum(refined.measure(facet) for facet in facets),
                        original_areas[name], places=12)
                    for facet in facets:
                        self.assertIn(tuple(sorted(facet)), exterior)
                refined1 = catory.refine_t4(base, 1)
                for name, facets in base.boundaries.items():
                    group_nodes = {
                        node for facet in refined1.boundaries[name]
                        for node in facet
                    }
                    for facet in facets:
                        for u, v in combinations(facet, 2):
                            midpoint = tuple(
                                (a + b) / 2.0
                                for a, b in zip(
                                    base.points[u], base.points[v])
                            )
                            matches = [
                                index for index, point in
                                enumerate(refined1.points)
                                if point == midpoint
                            ]
                            self.assertEqual(len(matches), 1)
                            self.assertIn(matches[0], group_nodes)

    def test_modal_compatibility(self):
        refined = catory.refine_t4(
            catory.box(1.0, 0.5, 0.5, 1, 1, 1), 1)
        fixed = [
            (node, axis)
            for node, (_x, _y, z) in enumerate(refined.points)
            if abs(z) <= 1e-15
            for axis in range(3)
        ]
        result = catory.solve_modal_3d(
            refined, young_Pa=210e9, poisson=0.0,
            density_kg_m3=7850.0, fixed_dofs=fixed, n_modes=2)
        self.assertEqual(result.n_nodes, len(refined.points))
        self.assertEqual(result.n_elements, len(refined.cells))
        for mode in result.modes:
            self.assertGreater(mode.frequency_hz, 0.0)
            self.assertLess(mode.relative_residual, 1e-10)


class RefineQ4Tests(unittest.TestCase):
    def test_levels_area_and_shared_nodes(self):
        base = rectangle_q4(1.0, 1.0, 1, 1)
        for levels, factor, nodes in ((1, 4, 9), (2, 16, 25)):
            with self.subTest(levels=levels):
                refined = catory.refine_q4(base, levels)
                self.assertIsInstance(refined, catory.MeshQ4)
                self.assertEqual(len(refined.cells), factor * len(base.cells))
                self.assertEqual(len(refined.points), nodes)
                self.assertEqual(len(set(refined.points)), nodes)
                self.assertEqual(
                    sum((_quad_area(refined.points, cell)
                         for cell in refined.cells), Fraction(0)),
                    Fraction(1))
                report = catory.mesh_quality_q4(refined)
                self.assertEqual(report.n_invalid_elements, 0)
                self.assertGreater(report.min_jacobian_ratio, 0.0)

        base2 = rectangle_q4(2.0, 1.0, 2, 1)
        refined = catory.refine_q4(base2, 1)
        self.assertEqual(len(refined.cells), 4 * len(base2.cells))
        self.assertEqual(
            sum((_quad_area(refined.points, cell)
                 for cell in refined.cells), Fraction(0)),
            sum((_quad_area(base2.points, cell)
                 for cell in base2.cells), Fraction(0)))

    def test_solve_q4_patch_test_on_refined_mesh(self):
        base = rectangle_q4(2.0, 2.0, 2, 2)
        refined = catory.refine_q4(base, 1)
        self.assertEqual(len(refined.cells), 16)
        fixed = {}
        for node, (x, y) in enumerate(refined.points):
            if (x <= 1e-12 or x >= 2.0 - 1e-12
                    or y <= 1e-12 or y >= 2.0 - 1e-12):
                fixed[(node, "x")] = 1e-3 * x + 2e-4 * y
                fixed[(node, "y")] = -1e-4 * x + 8e-4 * y
        result = catory.solve_q4(
            refined, young_Pa=210e9, poisson=0.3, fixed_dofs=fixed)
        self.assertLess(result.relative_residual, 1e-12)
        for node, (x, y) in enumerate(refined.points):
            ux, uy = result.displacements[node]
            self.assertAlmostEqual(ux, 1e-3 * x + 2e-4 * y, places=12)
            self.assertAlmostEqual(uy, -1e-4 * x + 8e-4 * y, places=12)


class RefineH8Tests(unittest.TestCase):
    def test_levels_volume_and_shared_nodes(self):
        base = box_h8(2.0, 1.0, 1.5, 2, 1, 1)
        for levels, cells, nodes in ((1, 16, 45), (2, 128, 225)):
            with self.subTest(levels=levels):
                refined = catory.refine_h8(base, levels)
                self.assertIsInstance(refined, catory.MeshH8)
                self.assertEqual(len(refined.cells), cells)
                self.assertEqual(len(refined.points), nodes)
                self.assertEqual(len(set(refined.points)), nodes)
                report = catory.mesh_quality_h8(refined)
                self.assertEqual(report.n_invalid_elements, 0)
                self.assertGreater(report.min_jacobian_ratio, 0.0)
                self.assertAlmostEqual(
                    report.total_measure, 2.0 * 1.0 * 1.5, places=12)

        single = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        refined1 = catory.refine_h8(single, 1)
        self.assertEqual(len(refined1.points), 27)
        self.assertEqual(len(refined1.cells), 8)

    def test_solve_h8_patch_test_on_refined_mesh(self):
        base = box_h8(2.0, 2.0, 2.0, 1, 1, 1)
        refined = catory.refine_h8(base, 1)
        self.assertEqual(len(refined.cells), 8)
        fixed = {}
        for node, (x, y, z) in enumerate(refined.points):
            if (min(x, y, z) <= 1e-12
                    or max(x, y, z) >= 2.0 - 1e-12):
                fixed[(node, "x")] = 1e-3 * (x + 0.5 * y + 0.2 * z)
                fixed[(node, "y")] = 1e-3 * (0.3 * x - 0.2 * y + 0.4 * z)
                fixed[(node, "z")] = 1e-3 * (0.1 * x - 0.25 * y + 0.15 * z)
        result = catory.solve_h8(
            refined, young_Pa=210e9, poisson=0.3, fixed_dofs=fixed)
        self.assertLess(result.relative_residual, 1e-12)
        for node, (x, y, z) in enumerate(refined.points):
            ux, uy, uz = result.displacements[node]
            self.assertAlmostEqual(
                ux, 1e-3 * (x + 0.5 * y + 0.2 * z), places=12)
            self.assertAlmostEqual(
                uy, 1e-3 * (0.3 * x - 0.2 * y + 0.4 * z), places=12)
            self.assertAlmostEqual(
                uz, 1e-3 * (0.1 * x - 0.25 * y + 0.15 * z), places=12)


class Q4ToT3Tests(unittest.TestCase):
    def test_area_conservation_and_positive_triangles(self):
        base = rectangle_q4(2.0, 1.0, 2, 2)
        result = catory.q4_to_t3(base)
        self.assertIsInstance(result, catory.Mesh)
        self.assertEqual(len(result.cells), 2 * len(base.cells))
        self.assertEqual(
            sum((_simplex_measure(result.points, cell)
                 for cell in result.cells), Fraction(0)),
            sum((_quad_area(base.points, cell)
                 for cell in base.cells), Fraction(0)))
        for cell in result.cells:
            self.assertGreater(_simplex_measure(result.points, cell), 0)

    def test_shorter_diagonal_selection_and_tie_break(self):
        cases = (
            # (points, expected diagonal, expected cells)
            (((0.0, 0.0), (3.0, 0.0), (2.0, 1.0), (0.0, 1.0)),
             (0, 2), [(0, 1, 2), (0, 2, 3)]),
            (((0.0, 0.0), (1.0, 0.0), (3.0, 1.0), (0.0, 1.0)),
             (1, 3), [(1, 2, 3), (1, 3, 0)]),
            (((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)),
             (0, 2), [(0, 1, 2), (0, 2, 3)]),
        )
        for points, diagonal, cells in cases:
            with self.subTest(points=points):
                mesh = MeshQ4(points=points, cells=((0, 1, 2, 3),))
                result = catory.q4_to_t3(mesh)
                self.assertEqual(result.cells, cells)
                diagonal_edges = {
                    (cell[i], cell[(i + 1) % 3])
                    for cell in result.cells for i in range(3)
                }
                self.assertTrue(
                    diagonal in diagonal_edges or diagonal[::-1] in diagonal_edges)

    def test_concave_quad_falls_back_to_other_diagonal(self):
        points = ((0.0, 0.0), (0.0, 0.3), (1.5, 0.2), (-1.0, 3.0))
        mesh = MeshQ4(points=points, cells=((0, 1, 2, 3),))
        result = catory.q4_to_t3(mesh)
        # The shorter diagonal (0, 2) gives a non-positive triangle, so the
        # longer interior diagonal (1, 3) is selected.
        self.assertEqual(result.cells, [(1, 2, 3), (1, 3, 0)])
        for cell in result.cells:
            self.assertGreater(_simplex_measure(result.points, cell), 0)
        self.assertEqual(
            sum((_simplex_measure(result.points, cell)
                 for cell in result.cells), Fraction(0)),
            _quad_area(points, (0, 1, 2, 3)))

    def test_degenerate_and_inverted_quads_rejected(self):
        degenerate = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),),
        )
        inverted = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 3, 2, 1),),
        )
        for mesh in (degenerate, inverted):
            with self.assertRaises(catory.ModelError):
                catory.q4_to_t3(mesh)


class H8ToT4Tests(unittest.TestCase):
    def test_volume_and_positive_tetrahedra(self):
        source = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        result = catory.h8_to_t4(source)
        self.assertIsInstance(result, catory.Mesh)
        self.assertEqual(len(result.cells), 12)
        self.assertEqual(len(result.points), len(source.points) + 1)
        self.assertEqual(
            sum((_simplex_measure(result.points, cell)
                 for cell in result.cells), Fraction(0)),
            Fraction(1))
        for cell in result.cells:
            self.assertGreater(_simplex_measure(result.points, cell), 0)

    def test_multi_hex_conformity_and_min_index_face_diagonals(self):
        source = box_h8(2.0, 2.0, 2.0, 2, 2, 2)
        result = catory.h8_to_t4(source)
        self.assertEqual(len(result.cells), 12 * len(source.cells))
        self.assertEqual(len(result.points), 35)
        volume = sum(
            (_simplex_measure(result.points, cell)
             for cell in result.cells), Fraction(0))
        self.assertEqual(volume, Fraction(8))

        face_counts = Counter(
            tuple(sorted(face))
            for cell in result.cells
            for face in combinations(cell, 3)
        )
        self.assertEqual(set(face_counts.values()), {1, 2})
        self.assertEqual(sum(1 for count in face_counts.values() if count == 1),
                         48)
        self.assertEqual(sum(1 for count in face_counts.values() if count == 2),
                         168)
        for face, count in face_counts.items():
            self.assertLessEqual(count, 2)
            coordinates = [result.points[node] for node in face]
            interior = all(
                all(1e-12 < axis < 2.0 - 1e-12 for axis in point)
                for point in coordinates
            )
            if interior:
                self.assertEqual(count, 2, face)
            else:
                centroid = tuple(
                    math.fsum(point[axis] for point in coordinates) / 3.0
                    for axis in range(3)
                )
                if (all(1e-12 < value < 2.0 - 1e-12 for value in centroid)
                        and not any(
                            all(abs(point[axis] - value) <= 1e-12
                                for point in coordinates)
                            for axis in range(3)
                            for value in (0.0, 2.0))):
                    self.assertEqual(count, 2, face)
            if count == 1:
                self.assertTrue(any(
                    all(abs(point[axis] - side) <= 1e-12
                        for point in coordinates)
                    for axis in range(3)
                    for side in (0.0, 2.0)
                ), face)

        # Shared face x = 1, y in [0, 1], z in [0, 1]: global box_h8 node ids
        # are 1, 4, 10, 13; the minimum-id rule must select diagonal 1-13.
        shared = {
            face for face in face_counts
            if set(face).issubset({1, 4, 10, 13})
        }
        self.assertEqual(shared, {(1, 4, 13), (1, 10, 13)})

    def test_modal_compatibility_on_converted_mesh(self):
        converted = catory.h8_to_t4(box_h8(1.0, 0.5, 0.5, 1, 1, 1))
        fixed = [
            (node, axis)
            for node, (_x, _y, z) in enumerate(converted.points)
            if abs(z) <= 1e-15
            for axis in range(3)
        ]
        result = catory.solve_modal_3d(
            converted, young_Pa=210e9, poisson=0.0,
            density_kg_m3=7850.0, fixed_dofs=fixed, n_modes=2)
        self.assertEqual(result.n_nodes, len(converted.points))
        self.assertEqual(result.n_elements, len(converted.cells))
        for mode in result.modes:
            self.assertGreater(mode.frequency_hz, 0.0)
            self.assertLess(mode.relative_residual, 1e-10)


class RobustnessAndRefusalTests(unittest.TestCase):
    def test_folded_h8_reproducer_is_rejected(self):
        points = (
            (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
            (10, 7, 1), (-10, 7, 1), (-10, -7, 1), (10, -7, 1),
        )
        mesh = MeshH8(points=points, cells=(tuple(range(8)),))
        with self.assertRaises(catory.ModelError):
            catory.refine_h8(mesh)

    def test_non_representable_midpoints_at_2_to_the_52_are_rejected(self):
        shift = 2 ** 52
        B = shift
        triangle = catory.Mesh(
            [(B, B), (B + 3, B), (B + 1, B + 4)], [(0, 1, 2)])
        with self.assertRaises(catory.ModelError):
            catory.refine_t3(triangle)
        tetra = catory.Mesh(
            [(B, B, 0), (B + 3, B, 0), (B + 1, B + 4, 0), (B, B, B + 4)],
            [(0, 1, 2, 3)])
        with self.assertRaises(catory.ModelError):
            catory.refine_t4(tetra)
        quad = MeshQ4(
            points=((B, B), (B + 3, B), (B + 4, B + 4), (B, B + 4)),
            cells=((0, 1, 2, 3),))
        with self.assertRaises(catory.ModelError):
            catory.refine_q4(quad)
        bottom = ((B, B, 0), (B + 3, B, 0),
                  (B + 4, B + 4, 0), (B, B + 4, 0))
        top = tuple((x, y, 4) for x, y, _z in bottom)
        hexa = MeshH8(points=tuple(bottom + top),
                      cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        with self.assertRaises(catory.ModelError):
            catory.refine_h8(hexa)

    def test_representable_translation_at_2_to_the_52_refines_exactly(self):
        shift = 2.0 ** 52
        base_t3 = catory.rectangle(4.0, 4.0, 1, 1)
        mesh_t3 = catory.Mesh(
            _translated(base_t3.points, shift), base_t3.cells)
        refined_t3 = catory.refine_t3(mesh_t3)
        self.assertEqual(
            sum((_simplex_measure(refined_t3.points, cell)
                 for cell in refined_t3.cells), Fraction(0)),
            Fraction(16))

        base_t4 = catory.box(4.0, 4.0, 4.0, 1, 1, 1)
        mesh_t4 = catory.Mesh(
            _translated(base_t4.points, shift), base_t4.cells)
        refined_t4 = catory.refine_t4(mesh_t4)
        self.assertEqual(
            sum((_simplex_measure(refined_t4.points, cell)
                 for cell in refined_t4.cells), Fraction(0)),
            Fraction(64))

        base_q4 = rectangle_q4(4.0, 4.0, 1, 1)
        mesh_q4 = MeshQ4(
            points=tuple(_translated(base_q4.points, shift)),
            cells=base_q4.cells)
        refined_q4 = catory.refine_q4(mesh_q4)
        self.assertEqual(
            sum((_quad_area(refined_q4.points, cell)
                 for cell in refined_q4.cells), Fraction(0)),
            Fraction(16))

        base_h8 = box_h8(4.0, 4.0, 4.0, 1, 1, 1)
        mesh_h8 = MeshH8(
            points=tuple(_translated(base_h8.points, shift)),
            cells=base_h8.cells)
        refined_h8 = catory.refine_h8(mesh_h8)
        report = catory.mesh_quality_h8(refined_h8)
        self.assertEqual(report.n_invalid_elements, 0)
        self.assertAlmostEqual(report.total_measure, 64.0, places=12)

    def test_extreme_midpoints_do_not_overflow(self):
        triangle = catory.Mesh(
            [(0.0, 0.0), (1e308, 0.0), (0.0, 1e308)],
            [(0, 1, 2)],
        )
        refined_t3 = catory.refine_t3(triangle)
        self.assertEqual(len(refined_t3.points), 6)
        self.assertTrue(all(
            math.isfinite(value)
            for point in refined_t3.points for value in point))

        tetra = catory.Mesh(
            [(0.0, 0.0, 0.0), (1e308, 0.0, 0.0),
             (0.0, 1e308, 0.0), (0.0, 0.0, 1e308)],
            [(0, 1, 2, 3)],
        )
        refined_t4 = catory.refine_t4(tetra)
        self.assertEqual(len(refined_t4.cells), 8)
        self.assertTrue(all(
            math.isfinite(value)
            for point in refined_t4.points for value in point))

        quad = MeshQ4(
            points=((0.0, 0.0), (1e308, 0.0),
                    (1e308, 1e308), (0.0, 1e308)),
            cells=((0, 1, 2, 3),),
        )
        refined_q4 = catory.refine_q4(quad)
        self.assertEqual(len(refined_q4.cells), 4)
        self.assertTrue(all(
            math.isfinite(value)
            for point in refined_q4.points for value in point))

        hexa = box_h8(1e308, 1e308, 1e308, 1, 1, 1)
        refined_h8 = catory.refine_h8(hexa)
        self.assertEqual(len(refined_h8.cells), 8)
        self.assertTrue(all(
            math.isfinite(value)
            for point in refined_h8.points for value in point))
        converted = catory.h8_to_t4(hexa)
        self.assertEqual(len(converted.cells), 12)
        self.assertTrue(all(
            math.isfinite(value)
            for point in converted.points for value in point))

    def test_translation_by_two_to_the_52_invariance(self):
        shift = 2.0 ** 52
        base_t3 = catory.rectangle(2.0, 2.0, 1, 1)
        mesh_t3 = catory.Mesh(
            _translated(base_t3.points, shift),
            base_t3.cells,
            base_t3.boundaries,
        )
        refined_t3 = catory.refine_t3(base_t3)
        shifted_t3 = catory.refine_t3(mesh_t3)
        self.assertEqual(
            list(shifted_t3.points),
            _translated(refined_t3.points, shift))

        base_t4 = catory.box(2.0, 2.0, 2.0, 1, 1, 1)
        mesh_t4 = catory.Mesh(
            _translated(base_t4.points, shift),
            base_t4.cells,
            base_t4.boundaries,
        )
        refined_t4 = catory.refine_t4(base_t4)
        shifted_t4 = catory.refine_t4(mesh_t4)
        self.assertEqual(
            list(shifted_t4.points),
            _translated(refined_t4.points, shift))

        base_q4 = rectangle_q4(2.0, 2.0, 1, 1)
        mesh_q4 = MeshQ4(
            points=tuple(_translated(base_q4.points, shift)),
            cells=base_q4.cells,
        )
        refined_q4 = catory.refine_q4(base_q4)
        shifted_q4 = catory.refine_q4(mesh_q4)
        self.assertEqual(
            list(shifted_q4.points),
            _translated(refined_q4.points, shift))

        base_h8 = box_h8(2.0, 2.0, 2.0, 1, 1, 1)
        mesh_h8 = MeshH8(
            points=tuple(_translated(base_h8.points, shift)),
            cells=base_h8.cells,
        )
        refined_h8 = catory.refine_h8(base_h8)
        shifted_h8 = catory.refine_h8(mesh_h8)
        self.assertEqual(
            list(shifted_h8.points),
            _translated(refined_h8.points, shift))

    def test_invalid_levels_are_rejected(self):
        inputs = (
            (catory.refine_t3, catory.rectangle(1.0, 1.0, 1, 1)),
            (catory.refine_t4, catory.box(1.0, 1.0, 1.0, 1, 1, 1)),
            (catory.refine_q4, rectangle_q4(1.0, 1.0, 1, 1)),
            (catory.refine_h8, box_h8(1.0, 1.0, 1.0, 1, 1, 1)),
        )
        for function, mesh in inputs:
            for levels in (True, False, 0, -1, 5, 1.0, "1", None):
                with self.subTest(function=function.__name__, levels=levels):
                    with self.assertRaises(catory.ModelError):
                        function(mesh, levels)

    def test_output_cell_cap_is_checked_before_refinement(self):
        cases = (
            (catory.refine_t3, catory.rectangle(1.0, 1.0, 40, 10), 4),
            (catory.refine_t4, catory.box(1.0, 1.0, 1.0, 3, 2, 2), 4),
            (catory.refine_q4, rectangle_q4(1.0, 1.0, 50, 40), 4),
            (catory.refine_h8, box_h8(1.0, 1.0, 1.0, 4, 4, 4), 4),
        )
        for function, mesh, levels in cases:
            with self.subTest(function=function.__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    function(mesh, levels)
                self.assertIn("MAX_OUTPUT_CELLS", str(caught.exception))

    def test_wrong_dimension_and_family_are_rejected(self):
        mesh2 = catory.rectangle(1.0, 1.0, 1, 1)
        mesh3 = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        q4 = rectangle_q4(1.0, 1.0, 1, 1)
        h8 = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        refusals = (
            (catory.refine_t3, mesh3),
            (catory.refine_t3, q4),
            (catory.refine_t3, h8),
            (catory.refine_t4, mesh2),
            (catory.refine_t4, q4),
            (catory.refine_t4, h8),
            (catory.refine_q4, mesh2),
            (catory.refine_q4, h8),
            (catory.refine_h8, mesh3),
            (catory.refine_h8, q4),
            (catory.q4_to_t3, mesh2),
            (catory.q4_to_t3, h8),
            (catory.h8_to_t4, mesh3),
            (catory.h8_to_t4, q4),
            (catory.refine_t3, None),
            (catory.refine_t4, "mesh"),
            (catory.refine_q4, None),
            (catory.refine_h8, "mesh"),
        )
        for function, mesh in refusals:
            with self.subTest(function=function.__name__, mesh=type(mesh).__name__):
                with self.assertRaises(catory.ModelError):
                    function(mesh)

    def test_inverted_and_degenerate_cells_are_rejected(self):
        inverted_t3 = catory.Mesh(
            [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)], [(0, 1, 2)])
        with self.assertRaises(catory.ModelError):
            catory.refine_t3(inverted_t3)

        inverted_t4 = catory.Mesh(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 2, 1, 3)])
        with self.assertRaises(catory.ModelError):
            catory.refine_t4(inverted_t4)

        degenerate_t3 = catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        degenerate_t3.points[2] = (2.0, 0.0)
        with self.assertRaises(catory.ModelError):
            catory.refine_t3(degenerate_t3)

        degenerate_q4 = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3),),
        )
        inverted_q4 = MeshQ4(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 3, 2, 1),),
        )
        for mesh in (degenerate_q4, inverted_q4):
            with self.subTest(q4=mesh.cells):
                with self.assertRaises(catory.ModelError):
                    catory.refine_q4(mesh)

        points = box_h8(1.0, 1.0, 1.0, 1, 1, 1).points
        inverted_h8 = MeshH8(
            points=points, cells=((4, 5, 6, 7, 0, 1, 2, 3),))
        degenerate_h8 = MeshH8(
            points=tuple((x, y, 0.0) for x, y, _z in points),
            cells=((0, 1, 3, 2, 4, 5, 7, 6),),
        )
        for mesh in (inverted_h8, degenerate_h8):
            for function in (catory.refine_h8, catory.h8_to_t4):
                with self.subTest(function=function.__name__,
                                  cells=mesh.cells):
                    with self.assertRaises(catory.ModelError):
                        function(mesh)

    def test_input_meshes_are_never_mutated(self):
        mesh2 = catory.rectangle(1.0, 1.0, 1, 1)
        points2 = copy.deepcopy(mesh2.points)
        cells2 = copy.deepcopy(mesh2.cells)
        boundaries2 = copy.deepcopy(mesh2.boundaries)
        refined2 = catory.refine_t3(mesh2, 1)
        self.assertEqual(mesh2.points, points2)
        self.assertEqual(mesh2.cells, cells2)
        self.assertEqual(mesh2.boundaries, boundaries2)
        self.assertIsNot(refined2, mesh2)
        self.assertIsNot(refined2.points, mesh2.points)
        self.assertIsNot(refined2.cells, mesh2.cells)
        self.assertIsNot(refined2.boundaries, mesh2.boundaries)
        for name in mesh2.boundaries:
            self.assertIsNot(refined2.boundaries[name],
                             mesh2.boundaries[name])

        mesh3 = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        points3 = copy.deepcopy(mesh3.points)
        cells3 = copy.deepcopy(mesh3.cells)
        boundaries3 = copy.deepcopy(mesh3.boundaries)
        refined3 = catory.refine_t4(mesh3, 1)
        self.assertEqual(mesh3.points, points3)
        self.assertEqual(mesh3.cells, cells3)
        self.assertEqual(mesh3.boundaries, boundaries3)
        self.assertIsNot(refined3, mesh3)

        q4 = rectangle_q4(1.0, 1.0, 1, 1)
        q4_points = copy.deepcopy(q4.points)
        q4_cells = copy.deepcopy(q4.cells)
        refined_q4 = catory.refine_q4(q4, 1)
        converted_q4 = catory.q4_to_t3(q4)
        self.assertEqual(q4.points, q4_points)
        self.assertEqual(q4.cells, q4_cells)
        self.assertIsNot(refined_q4, q4)
        self.assertIsNot(converted_q4, q4)

        h8 = box_h8(1.0, 1.0, 1.0, 2, 1, 1)
        h8_points = copy.deepcopy(h8.points)
        h8_cells = copy.deepcopy(h8.cells)
        refined_h8 = catory.refine_h8(h8, 1)
        converted_h8 = catory.h8_to_t4(h8)
        self.assertEqual(h8.points, h8_points)
        self.assertEqual(h8.cells, h8_cells)
        self.assertIsNot(refined_h8, h8)
        self.assertIsNot(converted_h8, h8)


if __name__ == "__main__":
    unittest.main()
