"""3D T10 modal analysis: mass matrices, bar, symmetry, JSON/VTU and Astra."""

import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.modal_t10 import (DENSE_DOF_LIMIT, T10ModalResult,  # noqa: E402
                              T10ModeShape, VTK_QUADRATIC_TETRA,
                              _element_geometry, _element_mass,
                              _mode_residual, _validate_mesh_t10,
                              solve_modal_t10)


# Exact normalized T10 consistent mass matrix in VTK node ordering,
# multiplied by 420 / (rho * V).
_T10_MASS_COEFFS = (
    (6, 1, 1, 1, -4, -6, -4, -4, -6, -6),
    (1, 6, 1, 1, -4, -4, -6, -6, -4, -6),
    (1, 1, 6, 1, -6, -4, -4, -6, -6, -4),
    (1, 1, 1, 6, -6, -6, -6, -4, -4, -4),
    (-4, -4, -6, -6, 32, 16, 16, 16, 16, 8),
    (-6, -4, -4, -6, 16, 32, 16, 8, 16, 16),
    (-4, -6, -4, -6, 16, 16, 32, 16, 8, 16),
    (-4, -6, -6, -4, 16, 8, 16, 32, 16, 16),
    (-6, -4, -6, -4, 16, 16, 8, 16, 32, 16),
    (-6, -6, -4, -4, 8, 16, 16, 16, 16, 32),
)


def unit_t10():
    t4 = catory.Mesh(
        points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        cells=((0, 1, 2, 3),))
    return catory.t4_to_t10(t4)


def bar_fixed(mesh):
    fixed = []
    for node, (x, _y, _z) in enumerate(mesh.points):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def clamp_zmin(mesh, z_value=0.0):
    return [(node, axis)
            for node, (_x, _y, z) in enumerate(mesh.points)
            if abs(z - z_value) <= 1e-12
            for axis in range(3)]


def _symmetric_cube_t4():
    """Cube [-1, 1]^3 meshed into 24 tetrahedra with full cubic symmetry."""
    corners = [
        (float(x), float(y), float(z))
        for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)
    ]
    points = list(corners)
    index = {point: i for i, point in enumerate(points)}
    face_centers = (
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
    )
    faces = (
        ((1, 0, 0), ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1))),
        ((-1, 0, 0), ((-1, -1, -1), (-1, -1, 1), (-1, 1, 1),
                      (-1, 1, -1))),
        ((0, 1, 0), ((-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1))),
        ((0, -1, 0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1),
                      (-1, -1, 1))),
        ((0, 0, 1), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
        ((0, 0, -1), ((-1, -1, -1), (-1, 1, -1), (1, 1, -1),
                      (1, -1, -1))),
    )
    for center in face_centers:
        index[center] = len(points)
        points.append(tuple(float(value) for value in center))
    cube_center = (0.0, 0.0, 0.0)
    index[cube_center] = len(points)
    points.append(cube_center)
    cells = []
    for face_center, corners_face in faces:
        for k in range(4):
            a = corners_face[k]
            b = corners_face[(k + 1) % 4]
            vertices = (cube_center, face_center, a, b)
            p0, p1, p2, p3 = (points[index[v]] for v in vertices)
            ax = tuple(p1[c] - p0[c] for c in range(3))
            bx = tuple(p2[c] - p0[c] for c in range(3))
            cx = tuple(p3[c] - p0[c] for c in range(3))
            det6 = (ax[0] * (bx[1] * cx[2] - bx[2] * cx[1])
                    - ax[1] * (bx[0] * cx[2] - bx[2] * cx[0])
                    + ax[2] * (bx[0] * cx[1] - bx[1] * cx[0]))
            if det6 < 0.0:
                vertices = (cube_center, face_center, b, a)
            cells.append(tuple(index[v] for v in vertices))
    return catory.Mesh(points=tuple(points), cells=tuple(cells))


class MassMatrixT10(unittest.TestCase):
    """Exact T10 consistent mass and strictly positive HRZ lumping."""

    def setUp(self):
        mesh = unit_t10()
        points, cells = _validate_mesh_t10(mesh)
        (self.length_scale, self.volume_hat, _kg,
         self.mass_gauss) = _element_geometry(points, cells[0], 0)
        self.rho = 7800.0

    def test_consistent_mass_matches_exact_analytic_matrix(self):
        self.assertAlmostEqual(self.length_scale, 1.0, places=15)
        volume = self.volume_hat * self.length_scale ** 3
        self.assertAlmostEqual(volume, 1.0 / 6.0, places=15)
        mass = _element_mass(
            self.mass_gauss, self.length_scale, self.rho, "consistent",
            self.volume_hat, 0)
        scale = self.rho * volume / 420.0
        for a in range(10):
            for b in range(10):
                expected = scale * _T10_MASS_COEFFS[a][b]
                for axis in range(3):
                    got = mass[3 * a + axis][3 * b + axis]
                    self.assertLessEqual(
                        abs(got - expected),
                        1e-14 * max(1.0, abs(expected)),
                        (a, b, axis, got, expected))
                for axis_a in range(3):
                    for axis_b in range(3):
                        if axis_a != axis_b:
                            self.assertEqual(
                                mass[3 * a + axis_a][3 * b + axis_b], 0.0)

    def test_total_mass_conserved_on_each_axis_and_hrz_is_positive(self):
        volume = self.volume_hat * self.length_scale ** 3
        total = self.rho * volume
        consistent = _element_mass(
            self.mass_gauss, self.length_scale, self.rho, "consistent",
            self.volume_hat, 0)
        lumped = _element_mass(
            self.mass_gauss, self.length_scale, self.rho, "lumped",
            self.volume_hat, 0)
        for axis in range(3):
            consistent_sum = math.fsum(
                consistent[3 * a + axis][3 * b + axis]
                for a in range(10) for b in range(10))
            lumped_sum = math.fsum(
                lumped[3 * a + axis][3 * a + axis] for a in range(10))
            self.assertLess(abs(consistent_sum - total), 1e-10 * total)
            self.assertLess(abs(lumped_sum - total), 1e-12 * total)
            # Plain row-sum lumping gives -rho V / 20 at a corner.
            corner_row = math.fsum(
                consistent[axis][3 * b + axis] for b in range(10))
            self.assertLess(corner_row, 0.0)
        diagonal = [consistent[3 * a][3 * a] for a in range(10)]
        diagonal_sum = math.fsum(diagonal)
        for a in range(10):
            expected = diagonal[a] * (total / diagonal_sum)
            for axis in range(3):
                value = lumped[3 * a + axis][3 * a + axis]
                self.assertGreater(value, 0.0)
                self.assertLessEqual(abs(value - expected), 1e-12 * total)
        for i in range(30):
            for j in range(30):
                if i != j:
                    self.assertEqual(lumped[i][j], 0.0)


class BarModalT10(unittest.TestCase):
    """Fixed-free T10 bar at nu = 0: first axial mode and formulations."""

    L = 1.0
    a = 0.1
    E = 210e9
    rho = 7850.0

    def solve(self, formulation):
        mesh = catory.t4_to_t10(catory.box(self.L, self.a, self.a, 2, 1, 1))
        return mesh, solve_modal_t10(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, fixed_dofs=bar_fixed(mesh),
            n_modes=3, mass_formulation=formulation)

    def test_first_axial_mode_and_formulations(self):
        mesh, consistent = self.solve("consistent")
        _, lumped = self.solve("lumped")
        exact = math.sqrt(self.E / self.rho) / (4.0 * self.L)
        self.assertEqual(consistent.n_nodes, len(mesh.points))
        self.assertEqual(consistent.n_elements, len(mesh.cells))
        self.assertEqual(consistent.n_free_dofs,
                         3 * len(mesh.points) - len(bar_fixed(mesh)))
        self.assertEqual(consistent.n_requested_modes, 3)
        self.assertEqual(consistent.mass_formulation, "consistent")
        self.assertEqual(lumped.mass_formulation, "lumped")
        expected_mass = self.rho * self.L * self.a * self.a
        for result in (consistent, lumped):
            self.assertAlmostEqual(
                result.total_mass_kg, expected_mass, places=8)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)
            freqs = [mode.frequency_Hz for mode in result.modes]
            self.assertEqual(freqs, sorted(freqs))
            for position, mode in enumerate(result.modes, 1):
                self.assertEqual(mode.mode_index, position)
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertAlmostEqual(
                    mode.angular_frequency_rad_s,
                    2.0 * math.pi * mode.frequency_Hz, places=7)
                self.assertAlmostEqual(
                    mode.period_s, 1.0 / mode.frequency_Hz, places=15)
                self.assertAlmostEqual(
                    mode.generalized_mass_kg, 1.0, places=12)
                self.assertTrue(math.isclose(
                    mode.generalized_stiffness_N_m,
                    mode.angular_frequency_rad_s ** 2,
                    rel_tol=1e-10))
                self.assertEqual(len(mode.displacements), len(mesh.points))
        first_consistent = consistent.modes[0].frequency_Hz
        first_lumped = lumped.modes[0].frequency_Hz
        self.assertLess(abs(first_consistent / exact - 1.0), 0.005)
        self.assertLess(abs(first_lumped / exact - 1.0), 0.005)
        self.assertGreater(first_consistent, exact)
        self.assertLess(first_lumped, exact)
        self.assertGreater(first_consistent, first_lumped)


class CubicSymmetryT10(unittest.TestCase):
    """Cubic T10 cube: degenerate bending pair, residual and total mass."""

    def test_degenerate_bending_pair_and_total_mass(self):
        t4 = _symmetric_cube_t4()
        mesh = catory.t4_to_t10(t4)
        fixed = clamp_zmin(mesh, -1.0)
        result = solve_modal_t10(
            mesh, young_Pa=200e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=6)
        self.assertEqual(result.n_nodes, 65)
        self.assertEqual(result.n_elements, 24)
        self.assertEqual(result.n_free_dofs, 156)
        self.assertAlmostEqual(result.total_mass_kg, 7800.0 * 8.0, places=8)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-10)
        first, second = result.modes[0], result.modes[1]
        relative_gap = (
            abs(first.frequency_Hz - second.frequency_Hz)
            / first.frequency_Hz)
        self.assertLess(relative_gap, 1e-12)
        for mode in result.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertAlmostEqual(mode.generalized_mass_kg, 1.0, places=12)


class RobustnessT10(unittest.TestCase):
    """Translation, tolerance, subnormal eigenvalue and diagonal guards."""

    def setUp(self):
        t4 = catory.Mesh(
            points=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                    (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)),
            cells=((0, 1, 2, 3),))
        self.mesh = catory.t4_to_t10(t4)
        self.fixed = clamp_zmin(self.mesh)

    def test_translation_invariance_at_2_pow_52(self):
        base = solve_modal_t10(
            self.mesh, young_Pa=210e9, poisson=0.3,
            density_kg_m3=7850.0, fixed_dofs=self.fixed, n_modes=3)
        shift = float(2 ** 52)
        shifted_mesh = catory.MeshT10(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in self.mesh.points),
            cells=self.mesh.cells)
        shifted = solve_modal_t10(
            shifted_mesh, young_Pa=210e9, poisson=0.3,
            density_kg_m3=7850.0, fixed_dofs=self.fixed, n_modes=3)
        self.assertEqual(
            [mode.frequency_Hz for mode in base.modes],
            [mode.frequency_Hz for mode in shifted.modes])
        self.assertEqual(
            [mode.displacements for mode in base.modes],
            [mode.displacements for mode in shifted.modes])
        self.assertAlmostEqual(
            base.total_mass_kg, shifted.total_mass_kg, places=10)

    def test_tol_one_preserves_spectral_order(self):
        base = solve_modal_t10(
            self.mesh, young_Pa=210e9, poisson=0.3,
            density_kg_m3=7850.0, fixed_dofs=self.fixed, n_modes=3)
        loose = solve_modal_t10(
            self.mesh, young_Pa=210e9, poisson=0.3,
            density_kg_m3=7850.0, fixed_dofs=self.fixed, n_modes=3,
            tol=1.0)
        freqs = [mode.frequency_Hz for mode in loose.modes]
        self.assertEqual(freqs, sorted(freqs))
        for first, second in zip(base.modes, loose.modes):
            self.assertLess(
                abs(first.frequency_Hz - second.frequency_Hz)
                / first.frequency_Hz, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_subnormal_lambda_uses_direct_omega(self):
        reference = solve_modal_t10(
            self.mesh, young_Pa=1.0, poisson=0.3,
            density_kg_m3=1.0, fixed_dofs=self.fixed, n_modes=1)
        scaled = solve_modal_t10(
            self.mesh, young_Pa=1e-170, poisson=0.3,
            density_kg_m3=1e153, fixed_dofs=self.fixed, n_modes=1)
        expected = (reference.modes[0].frequency_Hz
                    * (math.sqrt(1e-170) / math.sqrt(1e153)))
        self.assertTrue(
            math.isclose(
                scaled.modes[0].frequency_Hz, expected, rel_tol=1e-12),
            f"{scaled.modes[0].frequency_Hz} != {expected}")
        self.assertGreater(scaled.modes[0].frequency_Hz, 0.0)
        self.assertGreater(scaled.modes[0].period_s, 0.0)
        self.assertTrue(math.isfinite(scaled.modes[0].period_s))
        self.assertGreaterEqual(
            scaled.modes[0].generalized_stiffness_N_m, 0.0)

    def test_subnormal_stiffness_and_mass_raise_solve_failed(self):
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_t10(
                self.mesh, young_Pa=1e-310, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=self.fixed, n_modes=1)
        for rho in (1e-322, 1e-310):
            for formulation in ("consistent", "lumped"):
                with self.subTest(rho=rho, formulation=formulation):
                    with self.assertRaises(catory.SolveFailed):
                        solve_modal_t10(
                            self.mesh, young_Pa=1e-170, poisson=0.3,
                            density_kg_m3=rho, fixed_dofs=self.fixed,
                            n_modes=1, tol=1.0,
                            mass_formulation=formulation)

    def test_subnormal_normalised_mass_diagonal_raises_solve_failed(self):
        def tet_at(scale, x0=0.0):
            points = (
                (x0, 0.0, 0.0), (x0 + scale, 0.0, 0.0),
                (x0, scale, 0.0), (x0, 0.0, scale))
            return catory.Mesh(
                points=points, cells=((0, 1, 2, 3),))

        tiny = tet_at(1e-60)
        huge = tet_at(1e45, 1e45)
        combined = catory.Mesh(
            points=tuple(tiny.points) + tuple(huge.points),
            cells=tuple(tiny.cells) + tuple(
                tuple(i + 4 for i in cell) for cell in huge.cells))
        mesh = catory.t4_to_t10(combined)
        # One free DOF in each connected component.
        free = {(0, 0), (4, 0)}
        fixed = [
            (node, axis)
            for node in range(len(mesh.points))
            for axis in range(3)
            if (node, axis) not in free
        ]
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                with self.assertRaises(catory.SolveFailed):
                    solve_modal_t10(
                        mesh, young_Pa=1.0, poisson=0.0,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        n_modes=1, mass_formulation=formulation)

    def test_residual_scaling_does_not_use_half_over_s(self):
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                ((value,),), ((value,),), (1.0,), 1.0)
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)


class JsonAndVtuT10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t4 = catory.Mesh(
            points=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                    (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)),
            cells=((0, 1, 2, 3),))
        cls.mesh = catory.t4_to_t10(t4)
        cls.fixed = clamp_zmin(cls.mesh)
        cls.result = solve_modal_t10(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=cls.fixed, n_modes=3)

    def test_dataclasses_are_frozen_and_exported(self):
        self.assertIsInstance(self.result, T10ModalResult)
        self.assertIsInstance(self.result.modes[0], T10ModeShape)
        self.assertIs(catory.T10ModalResult, T10ModalResult)
        self.assertIs(catory.T10ModeShape, T10ModeShape)
        self.assertIs(catory.solve_modal_t10, solve_modal_t10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.modes[0].frequency_Hz = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"modes", "total_mass_kg", "mass_formulation", "n_nodes",
             "n_elements", "n_free_dofs", "n_requested_modes",
             "max_relative_residual", "max_orthogonality_error"})
        self.assertEqual(len(decoded["modes"]), 3)
        self.assertEqual(
            set(decoded["modes"][0]),
            {"mode_index", "frequency_Hz", "angular_frequency_rad_s",
             "period_s", "generalized_mass_kg",
             "generalized_stiffness_N_m", "relative_residual",
             "displacements"})
        self.assertEqual(
            decoded["modes"][0]["displacements"],
            [list(row) for row in self.result.modes[0].displacements])
        self.assertEqual(decoded["n_nodes"], len(self.mesh.points))
        self.assertEqual(decoded["n_elements"], len(self.mesh.cells))
        self.assertEqual(decoded["n_free_dofs"], self.result.n_free_dofs)
        self.assertEqual(decoded["n_requested_modes"], 3)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        bad_mode = dataclasses.replace(
            self.result.modes[0], frequency_Hz=float("nan"))
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.result, modes=(bad_mode,), n_requested_modes=1
            ).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.result, total_mass_kg=float("inf")).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(self.result, n_nodes=True).to_dict()
        huge = 10 ** 5000
        for name in ("n_nodes", "n_elements", "n_free_dofs",
                     "n_requested_modes"):
            with self.subTest(counter=name):
                with self.assertRaises(catory.ModelError) as caught:
                    dataclasses.replace(self.result, **{name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        for field in ("mode_index", "frequency_Hz", "generalized_mass_kg"):
            with self.subTest(mode_field=field):
                with self.assertRaises(catory.ModelError) as caught:
                    dataclasses.replace(
                        self.result.modes[0], **{field: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.result.modes[0], period_s=0.0).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.result.modes[0],
                displacements=((math.inf, 0.0, 0.0),)).to_dict()

    def test_write_vtu_type_24_atomic_and_mesh_unchanged(self):
        points_before = tuple(self.mesh.points)
        cells_before = tuple(self.mesh.cells)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "mode.vtu"
            target.write_bytes(b"old")
            alias = root / "alias.vtu"
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target, mode_index=2)
            self.assertEqual(target.read_bytes()[:5], b"<?xml")
            self.assertEqual(alias.read_bytes(), b"old")
            self.assertEqual(tuple(self.mesh.points), points_before)
            self.assertEqual(tuple(self.mesh.cells), cells_before)

            xml_root = ET.parse(target).getroot()
            self.assertEqual(xml_root.tag, "VTKFile")
            self.assertEqual(
                xml_root.attrib["type"], "UnstructuredGrid")
            piece = xml_root.find("./UnstructuredGrid/Piece")
            self.assertEqual(
                piece.attrib["NumberOfPoints"],
                str(self.result.n_nodes))
            self.assertEqual(
                piece.attrib["NumberOfCells"],
                str(self.result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_QUADRATIC_TETRA)] * self.result.n_elements)
            self.assertEqual(VTK_QUADRATIC_TETRA, 24)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(10 * (i + 1))
                 for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            fields = {
                node.attrib["Name"]: float(node.text)
                for node in xml_root.findall(
                    "./UnstructuredGrid/FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["frequency_Hz"],
                self.result.modes[1].frequency_Hz)
            self.assertAlmostEqual(
                fields["angular_frequency_rad_s"],
                self.result.modes[1].angular_frequency_rad_s)
            self.assertAlmostEqual(
                fields["period_s"], self.result.modes[1].period_s)
            self.assertAlmostEqual(
                fields["generalized_mass_kg"], 1.0)
            point_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./PointData/DataArray")}
            self.assertIn("mode_displacement_m", point_arrays)
            self.assertEqual(
                point_arrays["mode_displacement_m"].attrib[
                    "NumberOfComponents"], "3")
            for bad_index in (0, 4, True, 1.5):
                with self.subTest(mode_index=bad_index):
                    with self.assertRaises(catory.ModelError):
                        self.result.write_vtu(
                            self.mesh, target, mode_index=bad_index)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    catory.box(1.0, 1.0, 1.0, 1, 1, 1), target)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu("not a mesh", target)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    catory.t4_to_t10(
                        catory.box(1.0, 1.0, 1.0, 1, 1, 1)),
                    target)

    def test_write_vtu_refuses_links_fifo_dir_control_and_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link, mode_index=1)
            self.assertEqual(
                real_file.read_text(encoding="utf-8"), "do not touch")
            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(
                    self.mesh, linked_dir / "mode.vtu", mode_index=1)
            self.assertEqual(list(real_dir.iterdir()), [])

            fifo = root / "pipe.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, fifo)
            subdir = root / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, subdir)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, root / "bad\x01name.vtu")
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    self.mesh, root / "missing" / "out.vtu")

            lock = root / "lock"
            with patch("catory.modal_t10._HEAVY_LOCK", lock):
                with self.assertRaisesRegex(
                        catory.ModelError, "heavy lock"):
                    self.result.write_vtu(self.mesh, "/" + str(lock))
                self.assertFalse(lock.exists())
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"), mode_index=1)
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"),
                mode_index=1)


class RefusalsT10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t4 = catory.Mesh(
            points=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
                    (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)),
            cells=((0, 1, 2, 3),))
        cls.mesh = catory.t4_to_t10(t4)
        cls.fixed = clamp_zmin(cls.mesh)
        cls.base = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed, n_modes=2)

    def test_invalid_parameters_and_huge_integers(self):
        huge = 10 ** 5000
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"), ("young_Pa", huge),
            ("poisson", -1.0), ("poisson", 0.5), ("poisson", 2.0),
            ("poisson", float("nan")), ("poisson", False),
            ("poisson", huge),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")),
            ("density_kg_m3", True), ("density_kg_m3", huge),
            ("n_modes", 0), ("n_modes", -1), ("n_modes", True),
            ("n_modes", 1.5), ("n_modes", huge),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1), ("mass_formulation", huge),
            ("tol", 0.0), ("tol", -1e-12), ("tol", float("nan")),
            ("tol", float("inf")), ("tol", 2.0), ("tol", True),
            ("tol", huge),
            ("max_sweeps", 0), ("max_sweeps", -1), ("max_sweeps", True),
            ("max_sweeps", 1.5), ("max_sweeps", float("nan")),
            ("max_sweeps", float("inf")), ("max_sweeps", huge),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_t10(self.mesh, **options)
                self.assertLess(len(str(caught.exception)), 500)

    def test_near_singular_poisson_and_total_mass_overflow(self):
        for bad_nu in (math.nextafter(0.5, 0.0),
                       math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_modal_t10(
                        self.mesh, **dict(self.base, poisson=bad_nu))
        heavy = catory.t4_to_t10(catory.box(2.0, 1.0, 1.0, 1, 1, 1))
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_t10(
                heavy, young_Pa=100e9, poisson=0.25,
                density_kg_m3=1e308, fixed_dofs=clamp_zmin(heavy),
                n_modes=1)
        huge_points = (
            (0.0, 0.0, 0.0), (2e103, 0.0, 0.0),
            (0.0, 2e103, 0.0), (0.0, 0.0, 2e103),
            (1e103, 0.0, 0.0), (1e103, 1e103, 0.0),
            (0.0, 1e103, 0.0), (0.0, 0.0, 1e103),
            (1e103, 0.0, 1e103), (0.0, 1e103, 1e103),
        )
        huge_mesh = catory.MeshT10(
            points=huge_points, cells=((0, 1, 2, 3, 4, 5, 6,
                                        7, 8, 9),))
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_t10(
                huge_mesh, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1.0, fixed_dofs=clamp_zmin(huge_mesh),
                n_modes=1)

    def test_invalid_mesh_supports_and_jacobian(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_t10(catory.box(1.0, 1.0, 1.0, 1, 1, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_t10("mesh", **self.base)
        duplicate_node = catory.MeshT10(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 8),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_modal_t10(duplicate_node, **self.base)
        empty = catory.MeshT10(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            solve_modal_t10(empty, **self.base)
        huge = 10 ** 5000
        for bad_fixed in (
                [(0, "w")], [(99, "x")], [(True, "x")], [(0, 3)],
                [(0, True)], "zmin", [("bad",)], [(0,)],
                [(huge, "x")], [(0, huge)]):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_t10(self.mesh, **options)
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_t10(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): 1e-4}))
        for bad_value in (float("nan"), huge):
            with self.subTest(fixed_value=type(bad_value).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_t10(
                        self.mesh, **dict(
                            self.base, fixed_dofs={(0, "x"): bad_value}))
                self.assertLess(len(str(caught.exception)), 500)
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in (0, 1, 2)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_t10(
                self.mesh, **dict(
                    self.base, fixed_dofs=all_fixed, n_modes=1))
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_modal_t10(
                self.mesh, **dict(self.base, n_modes=13))

        points = list(self.mesh.points)
        points[0] = (2.0, 2.0, 2.0)
        inverted = catory.MeshT10(
            points=tuple(points), cells=self.mesh.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave"):
            solve_modal_t10(inverted, **self.base)
        flat = list(self.mesh.points)
        flat[3] = (0.0, 0.0, 0.0)
        degenerate = catory.MeshT10(
            points=tuple(flat), cells=self.mesh.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave|volume"):
            solve_modal_t10(degenerate, **self.base)

    def test_rigid_modes_refused_for_any_E_and_tol(self):
        cases = (
            (),
            ((0, "x"), (0, "y"), (0, "z")),
            tuple((node, axis)
                  for node in range(len(self.mesh.points))
                  for axis in ("x", "y")),
        )
        for young in (1.0, 1e-170):
            for case_index, fixed in enumerate(cases):
                with self.subTest(young=young, case=case_index):
                    with self.assertRaisesRegex(
                            catory.ModelError, "rigid|mechanism"):
                        solve_modal_t10(
                            self.mesh, young_Pa=young, poisson=0.3,
                            density_kg_m3=1.0, fixed_dofs=fixed,
                            n_modes=1, tol=1.0)
        # Two connected components: clamping only one leaves a rigid mode.
        points = list(self.mesh.points)
        cells = tuple(self.mesh.cells) + (
            tuple(i + len(points) for i in self.mesh.cells[0]),)
        points.extend((x + 4.0, y, z) for x, y, z in self.mesh.points)
        two = catory.MeshT10(points=tuple(points), cells=cells)
        with self.assertRaisesRegex(catory.ModelError, "rigid|mechanism"):
            solve_modal_t10(
                two, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=clamp_zmin(self.mesh), n_modes=1, tol=1.0)

    def test_dense_dof_limit_240(self):
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        points = []
        cells = []
        for index in range(9):
            base = len(points)
            x = 3.0 * index
            points.extend((
                (x, 0.0, 0.0), (x + 1.0, 0.0, 0.0),
                (x, 1.0, 0.0), (x, 0.0, 1.0)))
            cells.append((base, base + 1, base + 2, base + 3))
        mesh = catory.t4_to_t10(catory.Mesh(
            points=tuple(points), cells=tuple(cells)))
        self.assertEqual(len(mesh.points), 90)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_t10(
                mesh, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, n_modes=1)

    def test_astra_regressions_offdiag_decimal_and_hrz_overflow(self):
        from decimal import Decimal

        unit = catory.t4_to_t10(catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            cells=((0, 1, 2, 3),)))

        # 1a. Off-diagonal K_n subnormal (nu=1e-308) -> SolveFailed.
        fixed_k = [
            (i, a) for i in range(10) for a in ("x", "y", "z")
            if (i, a) not in {(1, "x"), (2, "y")}
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_modal_t10(
                unit, young_Pa=1e100, poisson=1e-308, density_kg_m3=1e100,
                fixed_dofs=fixed_k, n_modes=1)

        # 1b. Off-diagonal M_n subnormal (s=2**-340 vs 1) -> SolveFailed.
        s = 2.0 ** -340
        two_t10 = catory.t4_to_t10(catory.Mesh(
            points=(
                (0.0, 0.0, 0.0), (s, 0.0, 0.0),
                (0.0, s, 0.0), (0.0, 0.0, s),
                (2.0, 0.0, 0.0), (3.0, 0.0, 0.0),
                (2.0, 1.0, 0.0), (2.0, 0.0, 1.0),
            ),
            cells=((0, 1, 2, 3), (4, 5, 6, 7))))
        fixed_m = [
            (i, a) for i in range(len(two_t10.points))
            for a in ("x", "y", "z")
            if (i, a) not in {(0, "x"), (1, "x"), (4, "x")}
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_modal_t10(
                two_t10, young_Pa=1e100, poisson=0.3, density_kg_m3=1e100,
                fixed_dofs=fixed_m, n_modes=1)

        # 2. Non-zero Decimal("1e-500") fixed displacement -> ModelError.
        fixed_dec = {
            (i, a): Decimal("1e-500")
            for i in range(10) for a in ("x", "y", "z")
            if (i, a) != (1, "x")
        }
        with self.assertRaises(catory.ModelError):
            solve_modal_t10(
                unit, young_Pa=1e100, poisson=0.3, density_kg_m3=1e100,
                fixed_dofs=fixed_dec, n_modes=1)

        # 3. HRZ lumped mass at rho=1e308 must not overflow element_mass/diag_sum.
        fixed_one = [
            (i, a) for i in range(10) for a in ("x", "y", "z")
            if (i, a) != (1, "x")
        ]
        hrz_res = solve_modal_t10(
            unit, young_Pa=1e100, poisson=0.3, density_kg_m3=1e308,
            fixed_dofs=fixed_one, n_modes=1, mass_formulation="lumped")
        self.assertTrue(math.isfinite(hrz_res.total_mass_kg))
        self.assertAlmostEqual(
            hrz_res.total_mass_kg, 1e308 / 6.0, delta=1e308 * 1e-12)
        self.assertGreater(hrz_res.modes[0].frequency_Hz, 0.0)


if __name__ == "__main__":
    unittest.main()
