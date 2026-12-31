"""Geometric quality diagnostics for Q4, H8, T6, Q8 and T10 meshes."""

import dataclasses
import json
import math
import unittest

import catory
from catory import (HigherOrderElementQuality, HigherOrderMeshQuality,
                    Mesh, MeshH8, MeshQ4, MeshQ8, MeshT10, MeshT6, ModelError,
                    mesh_quality_element, mesh_quality_h8, mesh_quality_q4,
                    mesh_quality_q8, mesh_quality_t10, mesh_quality_t6)


def _unit_cube_h8():
    signs = (
        (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
    )
    points = tuple(tuple((coord + 1.0) / 2.0 for coord in p) for p in signs)
    return MeshH8(points, ((0, 1, 2, 3, 4, 5, 6, 7),))


def _unit_t10():
    points = (
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
    )
    return MeshT10(points, (tuple(range(10)),))


def _integer_curved_t6():
    return MeshT6(
        ((0.0, 0.0), (8.0, 0.0), (0.0, 8.0),
         (4.0, 1.0), (4.0, 4.0), (0.0, 4.0)),
        ((0, 1, 2, 3, 4, 5),))


def _integer_curved_q8():
    return MeshQ8(
        ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
         (2.0, 1.0), (4.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
        (tuple(range(8)),))


def _integer_curved_t10():
    return MeshT10(
        ((0.0, 0.0, 0.0), (8.0, 0.0, 0.0),
         (0.0, 8.0, 0.0), (0.0, 0.0, 8.0),
         (4.0, 1.0, 0.0), (4.0, 4.0, 0.0), (0.0, 4.0, 0.0),
         (0.0, 0.0, 4.0), (4.0, 0.0, 4.0), (0.0, 4.0, 4.0)),
        (tuple(range(10)),))


def _rotate_2d(points, angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return tuple(
        (c * x - s * y, s * x + c * y) for x, y in points)


def _rotate_3d(points, angle=0.9):
    axis = (1.0 / math.sqrt(14.0), 2.0 / math.sqrt(14.0),
            3.0 / math.sqrt(14.0))
    ux, uy, uz = axis
    c = math.cos(angle)
    s = math.sin(angle)
    result = []
    for x, y, z in points:
        dot = ux * x + uy * y + uz * z
        cross = (uy * z - uz * y, uz * x - ux * z, ux * y - uy * x)
        result.append((
            x * c + cross[0] * s + ux * dot * (1.0 - c),
            y * c + cross[1] * s + uy * dot * (1.0 - c),
            z * c + cross[2] * s + uz * dot * (1.0 - c),
        ))
    return tuple(result)


def _assert_json_strict(testcase, report):
    payload = report.to_dict()
    text = json.dumps(payload, allow_nan=False)
    testcase.assertIsInstance(text, str)
    return payload


class TestQ4Quality(unittest.TestCase):
    def test_unit_square_exact(self):
        mesh = MeshQ4(
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            ((0, 1, 2, 3),))
        before = mesh.points
        report = mesh_quality_q4(mesh)
        self.assertEqual(mesh.points, before)
        self.assertEqual(report.element_type, "Q4")
        self.assertEqual(report.dimension, 2)
        self.assertEqual(report.n_nodes, 4)
        self.assertEqual(report.n_elements, 1)
        self.assertEqual(report.n_invalid_elements, 0)
        self.assertEqual(report.total_measure, 1.0)
        self.assertEqual(report.min_aspect_ratio, 1.0)
        self.assertEqual(report.max_aspect_ratio, 1.0)
        self.assertEqual(report.median_aspect_ratio, 1.0)
        self.assertEqual(report.min_jacobian_ratio, 1.0)
        self.assertEqual(report.max_midnode_offset_ratio, 0.0)
        self.assertEqual(report.worst_element_index, 0)
        element = report.elements[0]
        self.assertEqual(element.element_index, 0)
        self.assertEqual(element.element_type, "Q4")
        self.assertEqual(element.measure, 1.0)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertEqual(element.max_edge_m, 1.0)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.min_corner_angle_deg, 90.0)
        self.assertEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertEqual(element.max_midnode_offset_ratio, 0.0)
        self.assertIs(element.is_valid, True)
        _assert_json_strict(self, report)

    def test_stretched_and_multi_element_worst_index(self):
        stretched = MeshQ4(
            ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)),
            ((0, 1, 2, 3),))
        element = mesh_quality_q4(stretched).elements[0]
        self.assertEqual(element.measure, 2.0)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertEqual(element.max_edge_m, 2.0)
        self.assertEqual(element.aspect_ratio, 2.0)
        self.assertEqual(element.min_corner_angle_deg, 90.0)
        self.assertEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertTrue(element.is_valid)

        mixed = MeshQ4(
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
             (3.0, 0.0), (3.0, 1.0), (4.0, 1.0), (4.0, 0.0)),
            ((0, 1, 2, 3), (4, 5, 6, 7)))
        report = mesh_quality_q4(mixed)
        self.assertEqual(report.n_elements, 2)
        self.assertEqual(report.n_invalid_elements, 1)
        self.assertEqual(report.worst_element_index, 1)
        self.assertEqual(report.total_measure, 2.0)
        self.assertEqual(report.median_aspect_ratio, 1.0)
        self.assertFalse(report.elements[1].is_valid)
        self.assertLessEqual(report.elements[1].jacobian_ratio, 0.0)
        _assert_json_strict(self, report)

    def test_concave_and_inverted_q4_are_reported_not_raised(self):
        concave = MeshQ4(
            ((0.0, 0.0), (2.0, 0.0), (1.0, 0.5), (0.0, 2.0)),
            ((0, 1, 2, 3),))
        report = mesh_quality_q4(concave)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertEqual(element.measure, 1.5)
        self.assertGreater(element.min_corner_angle_deg, 0.0)
        self.assertLessEqual(element.max_corner_angle_deg, 180.0)
        _assert_json_strict(self, report)

        clockwise = MeshQ4(
            ((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)),
            ((0, 1, 2, 3),))
        report = mesh_quality_q4(clockwise)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertEqual(element.measure, 1.0)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.min_corner_angle_deg, 90.0)
        self.assertEqual(element.max_corner_angle_deg, 90.0)
        _assert_json_strict(self, report)


class TestH8Quality(unittest.TestCase):
    def test_unit_cube_exact(self):
        report = mesh_quality_h8(_unit_cube_h8())
        self.assertEqual(report.element_type, "H8")
        self.assertEqual(report.dimension, 3)
        self.assertEqual(report.n_nodes, 8)
        self.assertEqual(report.n_elements, 1)
        self.assertEqual(report.n_invalid_elements, 0)
        self.assertEqual(report.total_measure, 1.0)
        self.assertEqual(report.min_aspect_ratio, 1.0)
        self.assertEqual(report.max_aspect_ratio, 1.0)
        self.assertEqual(report.median_aspect_ratio, 1.0)
        self.assertEqual(report.min_jacobian_ratio, 1.0)
        self.assertEqual(report.max_midnode_offset_ratio, 0.0)
        element = report.elements[0]
        self.assertEqual(element.measure, 1.0)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertEqual(element.max_edge_m, 1.0)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.min_corner_angle_deg, 90.0)
        self.assertEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertEqual(element.max_midnode_offset_ratio, 0.0)
        self.assertTrue(element.is_valid)
        _assert_json_strict(self, report)

    def test_stretched_tapered_and_inverted_h8(self):
        stretched = catory.box_h8(2.0, 1.0, 1.0, 1, 1, 1)
        element = mesh_quality_h8(stretched).elements[0]
        self.assertEqual(element.measure, 2.0)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertEqual(element.max_edge_m, 2.0)
        self.assertEqual(element.aspect_ratio, 2.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertTrue(element.is_valid)

        # Taper the top face slightly: a valid non-affine H8 with J ratio < 1.
        cube = _unit_cube_h8()
        points = list(cube.points)
        for index in range(4, 8):
            x, y, z = points[index]
            points[index] = (0.1 + 0.8 * x, 0.1 + 0.8 * y, z)
        tapered = MeshH8(tuple(points), cube.cells)
        tapered_element = mesh_quality_h8(tapered).elements[0]
        self.assertTrue(tapered_element.is_valid)
        self.assertGreater(tapered_element.jacobian_ratio, 0.0)
        self.assertLessEqual(tapered_element.jacobian_ratio, 1.0)
        self.assertGreater(tapered_element.measure, 0.0)
        _assert_json_strict(self, mesh_quality_h8(tapered))

        reflected = MeshH8(
            tuple((1.0 - x, y, z) for x, y, z in cube.points),
            cube.cells)
        report = mesh_quality_h8(reflected)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertEqual(element.measure, 1.0)
        _assert_json_strict(self, report)

        collapsed_points = list(cube.points)
        for index in range(4, 8):
            collapsed_points[index] = cube.points[index - 4]
        collapsed = MeshH8(tuple(collapsed_points), cube.cells)
        report = mesh_quality_h8(collapsed)
        self.assertFalse(report.elements[0].is_valid)
        self.assertLessEqual(report.elements[0].jacobian_ratio, 0.0)
        _assert_json_strict(self, report)


class TestT6Quality(unittest.TestCase):
    def test_straight_unit_triangle(self):
        mesh = MeshT6(
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
            ((0, 1, 2, 3, 4, 5),))
        report = mesh_quality_t6(mesh)
        element = report.elements[0]
        self.assertEqual(element.element_type, "T6")
        self.assertEqual(element.measure, 0.5)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertAlmostEqual(element.max_edge_m, math.sqrt(2.0))
        self.assertAlmostEqual(element.aspect_ratio, math.sqrt(2.0))
        self.assertAlmostEqual(element.min_corner_angle_deg, 45.0)
        self.assertAlmostEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertEqual(element.max_midnode_offset_ratio, 0.0)
        self.assertTrue(element.is_valid)
        _assert_json_strict(self, report)

    def test_curved_t6_and_midnode_offset(self):
        report = mesh_quality_t6(_integer_curved_t6())
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertAlmostEqual(element.jacobian_ratio, 0.5, places=12)
        self.assertEqual(element.max_midnode_offset_ratio, 0.125)
        self.assertAlmostEqual(element.measure, 80.0 / 3.0, places=12)
        self.assertGreater(element.min_corner_angle_deg, 0.0)
        self.assertLess(element.max_corner_angle_deg, 180.0)
        _assert_json_strict(self, report)

    def test_astra_inverted_and_tangential_zero_t6(self):
        curved_inverted = MeshT6(
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (0.2, -0.1), (0.8, 0.9), (0.3, 0.4)),
            ((0, 1, 2, 3, 4, 5),))
        report = mesh_quality_t6(curved_inverted)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        _assert_json_strict(self, report)

        # det J = 64 * [(3*xi - 1)^2 + (3*eta - 1)^2] vanishes at (1/3, 1/3).
        tangential_zero = MeshT6(
            ((0.0, 0.0), (4.0, -8.0), (-4.0, -8.0),
             (-1.0, -4.0), (0.0, -2.0), (1.0, -4.0)),
            ((0, 1, 2, 3, 4, 5),))
        report = mesh_quality_t6(tangential_zero)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertEqual(element.measure, 32.0)
        self.assertAlmostEqual(element.max_midnode_offset_ratio, 0.75)
        _assert_json_strict(self, report)


class TestQ8Quality(unittest.TestCase):
    def test_straight_unit_square(self):
        mesh = MeshQ8(
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
             (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)),
            (tuple(range(8)),))
        report = mesh_quality_q8(mesh)
        element = report.elements[0]
        self.assertEqual(element.element_type, "Q8")
        self.assertEqual(element.measure, 1.0)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertEqual(element.max_edge_m, 1.0)
        self.assertEqual(element.aspect_ratio, 1.0)
        self.assertEqual(element.min_corner_angle_deg, 90.0)
        self.assertEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertEqual(element.max_midnode_offset_ratio, 0.0)
        self.assertTrue(element.is_valid)
        _assert_json_strict(self, report)

    def test_curved_valid_and_inverted_q8(self):
        report = mesh_quality_q8(_integer_curved_q8())
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertAlmostEqual(element.jacobian_ratio, 0.75, places=12)
        self.assertEqual(element.max_midnode_offset_ratio, 0.25)
        self.assertAlmostEqual(element.measure, 40.0 / 3.0, places=12)
        _assert_json_strict(self, report)

        # Astra's locally inverted curved Q8: positive at the corners/Gauss
        # points but negative in the interior of the reference square.
        inverted = MeshQ8(
            ((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
             (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            (tuple(range(8)),))
        report = mesh_quality_q8(inverted)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertAlmostEqual(element.max_midnode_offset_ratio, 0.75)
        _assert_json_strict(self, report)


class TestT10Quality(unittest.TestCase):
    def test_straight_unit_tetrahedron(self):
        report = mesh_quality_t10(_unit_t10())
        element = report.elements[0]
        self.assertEqual(element.element_type, "T10")
        self.assertAlmostEqual(element.measure, 1.0 / 6.0, places=15)
        self.assertEqual(element.min_edge_m, 1.0)
        self.assertAlmostEqual(element.max_edge_m, math.sqrt(2.0))
        self.assertAlmostEqual(element.aspect_ratio, math.sqrt(2.0))
        self.assertAlmostEqual(element.min_corner_angle_deg, 45.0)
        self.assertAlmostEqual(element.max_corner_angle_deg, 90.0)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertEqual(element.max_midnode_offset_ratio, 0.0)
        self.assertTrue(element.is_valid)
        _assert_json_strict(self, report)

    def test_curved_valid_t10_and_exact_jacobian_ratio(self):
        report = mesh_quality_t10(_integer_curved_t10())
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertAlmostEqual(element.jacobian_ratio, 0.5, places=12)
        self.assertEqual(element.max_midnode_offset_ratio, 0.125)
        self.assertAlmostEqual(element.measure, 224.0 / 3.0, places=12)
        _assert_json_strict(self, report)

        # F(x,y,z) = (x, (x+0.1)y, (x+0.1)z) has det J = (x+0.1)^2 on
        # x in [0, 1], so the exact Jacobian ratio is 0.01/1.21 = 1/121.
        reference = _unit_t10().points
        curved_points = tuple(
            (x, (x + 0.1) * y, (x + 0.1) * z)
            for x, y, z in reference)
        curved = MeshT10(curved_points, (tuple(range(10)),))
        report = mesh_quality_t10(curved)
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertAlmostEqual(
            element.jacobian_ratio, 1.0 / 121.0, places=12)
        self.assertGreater(element.max_midnode_offset_ratio, 0.0)
        _assert_json_strict(self, report)

    def test_astra_locally_inverted_t10(self):
        # F(x,y,z) = (x, (x-0.18)y, (x-0.22)z) has det J = (x-0.18)(x-0.22),
        # negative at x = 0.20 while positive at all vertices and quadrature
        # points of the quadratic T10 element.
        reference = _unit_t10().points
        curved_points = tuple(
            (x, (x - 0.18) * y, (x - 0.22) * z)
            for x, y, z in reference)
        curved = MeshT10(curved_points, (tuple(range(10)),))
        report = mesh_quality_t10(curved)
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLessEqual(element.jacobian_ratio, 0.0)
        self.assertGreater(element.max_midnode_offset_ratio, 0.0)
        self.assertEqual(report.n_invalid_elements, 1)
        _assert_json_strict(self, report)


class TestInvarianceAndScale(unittest.TestCase):
    def test_translation_invariance_at_2_pow_52(self):
        shift = float(2 ** 52)
        cases = (
            ("Q4", MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ((0, 1, 2, 3),)), mesh_quality_q4),
            ("H8", _unit_cube_h8(), mesh_quality_h8),
            ("T6", _integer_curved_t6(), mesh_quality_t6),
            ("Q8", _integer_curved_q8(), mesh_quality_q8),
            ("T10", _integer_curved_t10(), mesh_quality_t10),
        )
        fields = (
            "measure", "min_edge_m", "max_edge_m", "aspect_ratio",
            "min_corner_angle_deg", "max_corner_angle_deg",
            "jacobian_ratio", "max_midnode_offset_ratio", "is_valid",
        )
        for label, mesh, function in cases:
            with self.subTest(element_type=label):
                base = function(mesh).elements[0]
                shifted_points = tuple(
                    tuple(coordinate + shift for coordinate in point)
                    for point in mesh.points)
                shifted_mesh = type(mesh)(shifted_points, mesh.cells)
                moved = function(shifted_mesh).elements[0]
                for field in fields:
                    self.assertEqual(
                        getattr(base, field), getattr(moved, field),
                        f"{label}.{field}")

    def test_rotation_invariance(self):
        angle = 0.7
        cases_2d = (
            ("T6", _integer_curved_t6(), mesh_quality_t6),
            ("Q8", _integer_curved_q8(), mesh_quality_q8),
        )
        for label, mesh, function in cases_2d:
            with self.subTest(element_type=label):
                base = function(mesh).elements[0]
                rotated = type(mesh)(
                    _rotate_2d(mesh.points, angle), mesh.cells)
                moved = function(rotated).elements[0]
                self.assertAlmostEqual(
                    base.measure, moved.measure, places=11)
                self.assertAlmostEqual(
                    base.min_edge_m, moved.min_edge_m, places=11)
                self.assertAlmostEqual(
                    base.max_edge_m, moved.max_edge_m, places=11)
                self.assertAlmostEqual(
                    base.aspect_ratio, moved.aspect_ratio, places=11)
                self.assertAlmostEqual(
                    base.min_corner_angle_deg,
                    moved.min_corner_angle_deg, places=11)
                self.assertAlmostEqual(
                    base.max_corner_angle_deg,
                    moved.max_corner_angle_deg, places=11)
                self.assertAlmostEqual(
                    base.jacobian_ratio, moved.jacobian_ratio, places=11)
                self.assertAlmostEqual(
                    base.max_midnode_offset_ratio,
                    moved.max_midnode_offset_ratio, places=11)

        cases_3d = (
            ("H8", _unit_cube_h8(), mesh_quality_h8),
            ("T10", _integer_curved_t10(), mesh_quality_t10),
        )
        for label, mesh, function in cases_3d:
            with self.subTest(element_type=label):
                base = function(mesh).elements[0]
                rotated = type(mesh)(
                    _rotate_3d(mesh.points), mesh.cells)
                moved = function(rotated).elements[0]
                self.assertAlmostEqual(
                    base.measure, moved.measure, places=11)
                self.assertAlmostEqual(
                    base.min_edge_m, moved.min_edge_m, places=11)
                self.assertAlmostEqual(
                    base.max_edge_m, moved.max_edge_m, places=11)
                self.assertAlmostEqual(
                    base.aspect_ratio, moved.aspect_ratio, places=11)
                self.assertAlmostEqual(
                    base.min_corner_angle_deg,
                    moved.min_corner_angle_deg, places=11)
                self.assertAlmostEqual(
                    base.max_corner_angle_deg,
                    moved.max_corner_angle_deg, places=11)
                self.assertAlmostEqual(
                    base.jacobian_ratio, moved.jacobian_ratio, places=11)
                self.assertAlmostEqual(
                    base.max_midnode_offset_ratio,
                    moved.max_midnode_offset_ratio, places=11)

        square = MeshQ4(
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            ((0, 1, 2, 3),))
        rotated_square = MeshQ4(
            _rotate_2d(square.points, angle), square.cells)
        base = mesh_quality_q4(square).elements[0]
        moved = mesh_quality_q4(rotated_square).elements[0]
        for field in ("measure", "min_edge_m", "max_edge_m",
                      "aspect_ratio", "min_corner_angle_deg",
                      "max_corner_angle_deg", "jacobian_ratio"):
            self.assertAlmostEqual(
                getattr(base, field), getattr(moved, field), places=11)

    def test_extreme_scale(self):
        cases_2d = (
            ("Q4", MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ((0, 1, 2, 3),)), mesh_quality_q4),
            ("T6", MeshT6(
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                 (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                ((0, 1, 2, 3, 4, 5),)), mesh_quality_t6),
            ("Q8", MeshQ8(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                 (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)),
                (tuple(range(8)),)), mesh_quality_q8),
        )
        for label, mesh, function in cases_2d:
            base = function(mesh).elements[0]
            for scale in (1e-100, 1e100, 1e-150, 1e150):
                with self.subTest(element_type=label, scale=scale):
                    scaled_mesh = type(mesh)(
                        tuple((x * scale, y * scale)
                              for x, y in mesh.points),
                        mesh.cells)
                    element = function(scaled_mesh).elements[0]
                    self.assertTrue(element.is_valid)
                    self.assertAlmostEqual(
                        element.aspect_ratio, base.aspect_ratio, places=11)
                    self.assertAlmostEqual(
                        element.jacobian_ratio,
                        base.jacobian_ratio, places=11)
                    self.assertTrue(
                        math.isclose(
                            element.measure,
                            base.measure * scale * scale,
                            rel_tol=1e-11, abs_tol=0.0),
                        (element.measure, base.measure * scale * scale))
                    self.assertGreater(element.measure, 0.0)

        cases_3d = (
            ("H8", _unit_cube_h8(), mesh_quality_h8),
            ("T10", _unit_t10(), mesh_quality_t10),
        )
        for label, mesh, function in cases_3d:
            base = function(mesh).elements[0]
            for scale in (1e-100, 1e100):
                with self.subTest(element_type=label, scale=scale):
                    scaled_mesh = type(mesh)(
                        tuple(tuple(c * scale for c in point)
                              for point in mesh.points),
                        mesh.cells)
                    element = function(scaled_mesh).elements[0]
                    self.assertTrue(element.is_valid)
                    self.assertAlmostEqual(
                        element.aspect_ratio, base.aspect_ratio, places=11)
                    self.assertAlmostEqual(
                        element.jacobian_ratio,
                        base.jacobian_ratio, places=11)
                    self.assertTrue(
                        math.isclose(
                            element.measure,
                            base.measure * scale ** 3,
                            rel_tol=1e-11, abs_tol=0.0))
                    self.assertGreater(element.measure, 0.0)


class TestAstraFindings(unittest.TestCase):
    def test_q4_exact_corner_determinant_cancellation(self):
        a = 2 ** 51 - 5
        points = (
            (0, 0), (a, a + 1), (2 * a + 1, 2 * a + 3), (a + 10, a + 17))
        report = mesh_quality_q4(MeshQ4(points, ((0, 1, 2, 3),)))
        element = report.elements[0]
        self.assertFalse(element.is_valid)
        self.assertLess(element.jacobian_ratio, 0.0)
        self.assertEqual(report.n_invalid_elements, 1)
        _assert_json_strict(self, report)

    def test_h8_best_first_detects_strictly_positive_twist(self):
        square = ((0, 0), (1, 0), (1, 1), (0, 1))
        a, s = 13 / 64, 1 / 256
        points = tuple(
            (x, (x - a) * y - s * z, s * y + (x - a) * z)
            for z in (0, 1) for x, y in square)
        report = mesh_quality_h8(
            MeshH8(points, (tuple(range(8)),)))
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertTrue(math.isclose(
            element.jacobian_ratio, 1.0 / 41617.0,
            rel_tol=1e-6, abs_tol=1e-7))
        _assert_json_strict(self, report)

    def test_h8_anisotropic_axis_ratio_does_not_underflow(self):
        signs = (
            (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
            (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
        )
        points = tuple(
            ((sx + 1) / 2 * 1e150, (sy + 1) / 2 * 1e-50,
             (sz + 1) / 2 * 1e-50)
            for sx, sy, sz in signs)
        report = mesh_quality_h8(
            MeshH8(points, (tuple(range(8)),)))
        element = report.elements[0]
        self.assertTrue(element.is_valid)
        self.assertEqual(element.jacobian_ratio, 1.0)
        self.assertTrue(math.isclose(
            element.measure, 1e50, rel_tol=1e-12, abs_tol=0.0))
        _assert_json_strict(self, report)

    def test_non_representable_3d_measure_is_rejected(self):
        cases = (
            ("H8", _unit_cube_h8(), mesh_quality_h8),
            ("T10", _unit_t10(), mesh_quality_t10),
        )
        for label, mesh, function in cases:
            for scale in (1e-150, 1e150):
                with self.subTest(element_type=label, scale=scale):
                    scaled = type(mesh)(
                        tuple(tuple(coord * scale for coord in point)
                              for point in mesh.points),
                        mesh.cells)
                    with self.assertRaisesRegex(
                            ModelError,
                            "element measure is not representable in binary64"):
                        function(scaled)

    def test_total_measure_overflow_is_wrapped(self):
        side = 1e154
        square = (
            (0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
        shifted = tuple(
            (x + 2 * side, y) for x, y in square)
        mesh = MeshQ4(square + shifted, ((0, 1, 2, 3), (4, 5, 6, 7)))
        with self.assertRaisesRegex(
                ModelError, "total mesh measure overflows binary64"):
            mesh_quality_q4(mesh)


class TestJsonDispatchAndRefusals(unittest.TestCase):
    def test_json_keys_and_strictness(self):
        report = mesh_quality_q4(MeshQ4(
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            ((0, 1, 2, 3),)))
        payload = _assert_json_strict(self, report)
        self.assertEqual(
            set(payload),
            {
                "element_type", "dimension", "n_nodes", "n_elements",
                "n_invalid_elements", "total_measure", "min_aspect_ratio",
                "max_aspect_ratio", "median_aspect_ratio",
                "min_jacobian_ratio", "max_midnode_offset_ratio",
                "worst_element_index", "elements",
            })
        element = report.elements[0]
        self.assertEqual(
            set(element.to_dict()),
            {
                "element_index", "element_type", "measure", "min_edge_m",
                "max_edge_m", "aspect_ratio", "min_corner_angle_deg",
                "max_corner_angle_deg", "jacobian_ratio",
                "max_midnode_offset_ratio", "is_valid",
            })
        huge = 10 ** 5000
        bad_elements = (
            {"measure": math.nan},
            {"measure": math.inf},
            {"min_edge_m": -math.inf},
            {"jacobian_ratio": math.nan},
            {"measure": True},
            {"min_corner_angle_deg": False},
            {"aspect_ratio": True},
            {"is_valid": 1},
            {"is_valid": "True"},
            {"element_index": True},
            {"element_index": -1},
            {"element_index": 10 ** 9 + 1},
            {"element_index": huge},
            {"measure": 10 ** 9 + 1},
            {"element_type": "T3"},
            {"min_corner_angle_deg": 120.0, "max_corner_angle_deg": 90.0},
            {"measure": -1.0},
            {"max_midnode_offset_ratio": -0.1},
        )
        for replacement in bad_elements:
            with self.subTest(replacement=tuple(replacement)):
                bad = dataclasses.replace(element, **replacement)
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

        bad_reports = (
            {"n_nodes": huge},
            {"n_nodes": -1},
            {"n_nodes": True},
            {"n_elements": 2},
            {"n_elements": -1},
            {"n_invalid_elements": 10 ** 9 + 1},
            {"n_invalid_elements": 2},
            {"total_measure": math.nan},
            {"total_measure": math.inf},
            {"min_aspect_ratio": -1.0},
            {"median_aspect_ratio": math.nan},
            {"min_jacobian_ratio": True},
            {"max_midnode_offset_ratio": float("inf")},
            {"dimension": 4},
            {"dimension": True},
            {"element_type": "H8"},
            {"element_type": "Q9"},
            {"worst_element_index": 1},
            {"worst_element_index": huge},
            {"elements": "not a sequence"},
            {"elements": (object(),)},
        )
        for replacement in bad_reports:
            with self.subTest(report=tuple(replacement)):
                bad = dataclasses.replace(report, **replacement)
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

    def test_dispatcher_and_mesh_refusals(self):
        cases = (
            (MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ((0, 1, 2, 3),)), "Q4", 2),
            (_unit_cube_h8(), "H8", 3),
            (MeshT6(
                ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                 (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
                ((0, 1, 2, 3, 4, 5),)), "T6", 2),
            (MeshQ8(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                 (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)),
                (tuple(range(8)),)), "Q8", 2),
            (_unit_t10(), "T10", 3),
        )
        for mesh, element_type, dimension in cases:
            with self.subTest(element_type=element_type):
                report = mesh_quality_element(mesh)
                self.assertIsInstance(report, HigherOrderMeshQuality)
                self.assertIsInstance(
                    report.elements[0], HigherOrderElementQuality)
                self.assertEqual(report.element_type, element_type)
                self.assertEqual(report.dimension, dimension)

        unsupported = (
            Mesh(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                 ((0, 1, 2),)),
            object(),
            None,
        )
        for bad in unsupported:
            with self.assertRaises(ModelError):
                mesh_quality_element(bad)
        with self.assertRaises(ModelError):
            mesh_quality_q4(_unit_cube_h8())
        with self.assertRaises(ModelError):
            mesh_quality_h8(MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                ((0, 1, 2, 3),)))
        with self.assertRaises(ModelError):
            mesh_quality_t6(_unit_cube_h8())
        with self.assertRaises(ModelError):
            mesh_quality_q8(_unit_t10())
        with self.assertRaises(ModelError):
            mesh_quality_t10(MeshQ8(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                 (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)),
                (tuple(range(8)),)))

        square_points = (
            (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        bad_meshes = (
            MeshQ4((), ()),
            MeshQ4(square_points, ()),
            MeshQ4(square_points, ((0, 1, 2, 4),)),
            MeshQ4(square_points, ((0, 1, 2, 2),)),
            MeshQ4(square_points, ((0, 1, 2),)),
            MeshQ4(square_points, ((True, 1, 2, 3),)),
            MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0),
                 (float("nan"), 1.0)),
                ((0, 1, 2, 3),)),
            MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0),
                 (float("inf"), 1.0)),
                ((0, 1, 2, 3),)),
            MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (True, 1.0)),
                ((0, 1, 2, 3),)),
            MeshQ4(
                ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0),
                 (10 ** 5000, 1.0)),
                ((0, 1, 2, 3),)),
        )
        for bad in bad_meshes:
            with self.assertRaises(ModelError) as caught:
                mesh_quality_q4(bad)
            self.assertLess(len(str(caught.exception)), 500)


if __name__ == "__main__":
    unittest.main()
