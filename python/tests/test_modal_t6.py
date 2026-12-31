"""2D T6 modal analysis: bar, beam, symmetry, JSON/VTU and Astra refusals."""

import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.modal_t6 import (DENSE_DOF_LIMIT, T6ModalResult,  # noqa: E402
                             T6ModeShape, VTK_QUADRATIC_TRIANGLE,
                             _MASS_POINTS, _mode_residual, solve_modal_t6)
from catory.t6 import MeshT6, t3_to_t6  # noqa: E402


def bar_fixed(mesh):
    fixed = []
    for node, (x, _y) in enumerate(mesh.points):
        fixed.append((node, "y"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def clamp_left(mesh):
    fixed = []
    for node, (x, _y) in enumerate(mesh.points):
        if abs(x) <= 1e-15:
            fixed.extend(((node, "x"), (node, "y")))
    return fixed


def _t6_mass_matrix(mesh, density, thickness, formulation):
    """Reference T6 mass matrix from the exact degree-4 rule or HRZ."""
    n_nodes = len(mesh.points)
    full = [[0.0] * (2 * n_nodes) for _ in range(2 * n_nodes)]
    for cell in mesh.cells:
        (x0, y0), (x1, y1), (x2, y2) = (
            mesh.points[cell[0]], mesh.points[cell[1]], mesh.points[cell[2]])
        det_j = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        integral = [[0.0] * 6 for _ in range(6)]
        for xi, eta, weight in _MASS_POINTS:
            l0 = 1.0 - xi - eta
            l1 = xi
            l2 = eta
            shape = (
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            )
            for a in range(6):
                for b in range(6):
                    integral[a][b] += (
                        density * thickness * weight * shape[a] * shape[b]
                        * det_j)
        if formulation == "consistent":
            for a in range(6):
                for b in range(6):
                    for axis in (0, 1):
                        i = 2 * cell[a] + axis
                        j = 2 * cell[b] + axis
                        full[i][j] += integral[a][b]
        else:
            area = 0.5 * det_j
            element_mass = density * thickness * area
            sum_diag = math.fsum(integral[a][a] for a in range(6))
            for a in range(6):
                value = integral[a][a] * (element_mass / sum_diag)
                for axis in (0, 1):
                    i = 2 * cell[a] + axis
                    full[i][i] += value
    return full


def _vector(mode):
    return [
        component
        for row in mode.displacements
        for component in row]


def _matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector))
            for row in matrix]


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _beam_exact_frequency(length, height, young, density):
    beta = 1.875104068711961
    return ((beta ** 2) / (2.0 * math.pi * length ** 2)
            * math.sqrt(young * height ** 2 / (12.0 * density)))


class QuadratureAndMassT6(unittest.TestCase):
    def test_dunavant_rule_integrates_degree_four_exactly(self):
        self.assertEqual(len(_MASS_POINTS), 6)
        self.assertAlmostEqual(
            math.fsum(weight for _xi, _eta, weight in _MASS_POINTS),
            0.5, places=15)
        for _xi, _eta, weight in _MASS_POINTS:
            self.assertGreater(weight, 0.0)
        max_error = 0.0
        for p in range(5):
            for q in range(5 - p):
                exact = (math.factorial(p) * math.factorial(q)
                         / math.factorial(p + q + 2))
                value = math.fsum(
                    weight * (xi ** p) * (eta ** q)
                    for xi, eta, weight in _MASS_POINTS)
                max_error = max(max_error, abs(value - exact))
        self.assertLess(max_error, 1e-15)

    def test_hrz_lumped_mass_is_positive_and_conserves_mass(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
        density = 7800.0
        thickness = 0.02
        expected_mass = density * thickness * 1.0
        consistent = _t6_mass_matrix(
            mesh, density, thickness, "consistent")
        lumped = _t6_mass_matrix(mesh, density, thickness, "lumped")
        # Plain row-sum lumping vanishes at T6 corner nodes on a straight
        # element, which motivates the strictly positive HRZ scaling.
        for cell in mesh.cells:
            for corner in cell[:3]:
                row_sum = math.fsum(
                    consistent[2 * corner][2 * other]
                    for other in range(len(mesh.points)))
                self.assertLess(abs(row_sum), 1e-8)
        for node in range(len(mesh.points)):
            self.assertGreater(lumped[2 * node][2 * node], 0.0)
            self.assertGreater(lumped[2 * node + 1][2 * node + 1], 0.0)
        lumped_total = math.fsum(
            lumped[2 * node][2 * node]
            for node in range(len(mesh.points)))
        self.assertAlmostEqual(lumped_total, expected_mass, places=12)
        consistent_total = math.fsum(
            consistent[2 * a][2 * b]
            for a in range(len(mesh.points))
            for b in range(len(mesh.points)))
        self.assertAlmostEqual(consistent_total, expected_mass, places=12)

        fixed = clamp_left(mesh)
        for formulation, reference in (
                ("consistent", consistent), ("lumped", lumped)):
            with self.subTest(formulation=formulation):
                result = solve_modal_t6(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=density, thickness_m=thickness,
                    fixed_dofs=fixed, n_modes=4,
                    mass_formulation=formulation)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertAlmostEqual(
                    result.total_mass_kg, expected_mass, places=10)
                vectors = [_vector(mode) for mode in result.modes]
                for i, first in enumerate(vectors):
                    for j, second in enumerate(vectors):
                        target = 1.0 if i == j else 0.0
                        value = _dot(first, _matvec(reference, second))
                        self.assertLessEqual(abs(value - target), 1e-10)
                    self.assertAlmostEqual(
                        result.modes[i].generalized_mass_kg, 1.0, places=10)
                    self.assertAlmostEqual(
                        result.modes[i].generalized_stiffness_N_m,
                        result.modes[i].angular_frequency_rad_s ** 2,
                        delta=1e-6
                        * result.modes[i].angular_frequency_rad_s ** 2)


class BarModalT6(unittest.TestCase):
    """Fixed-free T6 bar at nu = 0: axial frequency in both plane models."""

    L = 1.0
    a = 0.1
    thickness = 0.01
    E = 210e9
    rho = 7850.0

    def test_first_axial_mode_plane_stress_and_strain(self):
        mesh = t3_to_t6(catory.rectangle(self.L, self.a, 6, 1))
        exact = (1.0 / (4.0 * self.L)) * math.sqrt(self.E / self.rho)
        for plane_strain in (False, True):
            with self.subTest(plane_strain=plane_strain):
                fixed = bar_fixed(mesh)
                consistent = solve_modal_t6(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    n_modes=3, mass_formulation="consistent")
                lumped = solve_modal_t6(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    n_modes=3, mass_formulation="lumped")
                self.assertEqual(consistent.n_nodes, 39)
                self.assertEqual(consistent.n_elements, 12)
                self.assertEqual(consistent.n_free_dofs, 36)
                self.assertEqual(consistent.plane_strain, plane_strain)
                self.assertEqual(consistent.thickness_m, self.thickness)
                self.assertEqual(consistent.n_requested_modes, 3)
                expected_mass = self.rho * self.L * self.a * self.thickness
                for result in (consistent, lumped):
                    self.assertAlmostEqual(
                        result.total_mass_kg, expected_mass, places=10)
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
                            mode.generalized_mass_kg, 1.0, places=10)
                        self.assertAlmostEqual(
                            mode.generalized_stiffness_N_m,
                            mode.angular_frequency_rad_s ** 2,
                            delta=1e-8 * mode.angular_frequency_rad_s ** 2)
                        self.assertEqual(len(mode.displacements), 39)
                first_consistent = consistent.modes[0].frequency_Hz
                first_lumped = lumped.modes[0].frequency_Hz
                self.assertLess(abs(first_consistent / exact - 1.0), 1e-3)
                self.assertLess(abs(first_lumped / exact - 1.0), 1e-3)
                self.assertGreater(first_consistent, exact)
                self.assertLess(first_lumped, exact)
                self.assertGreater(first_consistent, first_lumped)


class CantileverBeamT6(unittest.TestCase):
    """T6 beam beats T3 and Q4 on the same coarse cantilever mesh."""

    def test_first_bending_mode_is_more_accurate_than_t3_and_q4(self):
        length = 1.0
        height = 0.2
        young = 210e9
        density = 7850.0
        t3 = catory.rectangle(length, height, 2, 1)
        t6 = t3_to_t6(t3)
        q4 = catory.rectangle_q4(length, height, 2, 1)
        exact = _beam_exact_frequency(length, height, young, density)
        t6_result = solve_modal_t6(
            t6, young_Pa=young, poisson=0.3, density_kg_m3=density,
            fixed_dofs=clamp_left(t6), n_modes=2)
        t3_result = catory.solve_modal_2d(
            t3, young_Pa=young, poisson=0.3, density_kg_m3=density,
            fixed_dofs=clamp_left(t3), n_modes=1)
        q4_result = catory.solve_modal_q4(
            q4, young_Pa=young, poisson=0.3, density_kg_m3=density,
            fixed_dofs=clamp_left(q4), n_modes=1)
        t6_error = abs(t6_result.modes[0].frequency_Hz / exact - 1.0)
        t3_error = abs(t3_result.modes[0].frequency_hz / exact - 1.0)
        q4_error = abs(q4_result.modes[0].frequency_Hz / exact - 1.0)
        self.assertLess(t6_error, 0.03)
        self.assertLess(t6_error, 0.3 * q4_error)
        self.assertLess(t6_error, 0.2 * t3_error)
        self.assertEqual(t6_result.n_free_dofs, 24)
        self.assertGreater(
            t6_result.modes[1].frequency_Hz,
            t6_result.modes[0].frequency_Hz)
        self.assertLessEqual(t6_result.max_relative_residual, 1e-10)
        self.assertLessEqual(t6_result.max_orthogonality_error, 1e-10)


class SymmetryAndFormulationsT6(unittest.TestCase):
    E = 200e9
    nu = 0.3
    rho = 7800.0
    thickness = 0.02

    def setUp(self):
        self.mesh = t3_to_t6(catory.rectangle(2.0, 2.0, 1, 1))
        self.fixed = clamp_left(self.mesh)

    def solve(self, mesh, formulation="consistent", n_modes=4, **options):
        return solve_modal_t6(
            mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=self.fixed, n_modes=n_modes,
            mass_formulation=formulation, **options)

    def test_consistent_lumped_m_orthonormality_and_mass(self):
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = self.solve(self.mesh, formulation)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertAlmostEqual(
                    result.total_mass_kg,
                    self.rho * 4.0 * self.thickness, places=10)
                mass = _t6_mass_matrix(
                    self.mesh, self.rho, self.thickness, formulation)
                vectors = [_vector(mode) for mode in result.modes]
                for i, first in enumerate(vectors):
                    for j, second in enumerate(vectors):
                        target = 1.0 if i == j else 0.0
                        value = _dot(first, _matvec(mass, second))
                        self.assertLessEqual(abs(value - target), 1e-10)
                for mode in result.modes:
                    self.assertAlmostEqual(
                        mode.generalized_mass_kg, 1.0, places=10)
                    self.assertAlmostEqual(
                        mode.generalized_stiffness_N_m,
                        mode.angular_frequency_rad_s ** 2,
                        delta=1e-6 * mode.angular_frequency_rad_s ** 2)

    def test_translation_invariance_at_2_pow_52(self):
        mesh = self.mesh
        base = self.solve(mesh)
        shift = float(2 ** 52)
        shifted_mesh = MeshT6(
            points=tuple((x + shift, y + shift)
                         for x, y in mesh.points),
            cells=mesh.cells)
        shifted = solve_modal_t6(
            shifted_mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=self.fixed, n_modes=4)
        self.assertEqual(
            [mode.frequency_Hz for mode in base.modes],
            [mode.frequency_Hz for mode in shifted.modes])
        self.assertEqual(
            [mode.displacements for mode in base.modes],
            [mode.displacements for mode in shifted.modes])
        self.assertAlmostEqual(
            base.total_mass_kg, shifted.total_mass_kg, places=10)

    def test_tol_one_preserves_spectral_order(self):
        default = self.solve(self.mesh, "consistent", n_modes=4)
        loose = self.solve(self.mesh, "consistent", n_modes=4, tol=1.0)
        freqs = [mode.frequency_Hz for mode in loose.modes]
        self.assertEqual(freqs, sorted(freqs))
        for first, second in zip(default.modes, loose.modes):
            self.assertLess(
                abs(first.frequency_Hz - second.frequency_Hz)
                / first.frequency_Hz, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)


class JsonAndVtuT6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 1))
        cls.fixed = clamp_left(cls.mesh)
        cls.result = solve_modal_t6(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            density_kg_m3=7800.0, thickness_m=0.02,
            fixed_dofs=cls.fixed, n_modes=3)

    def test_dataclasses_are_frozen_and_exported(self):
        self.assertIsInstance(self.result, T6ModalResult)
        self.assertIsInstance(self.result.modes[0], T6ModeShape)
        self.assertIs(catory.T6ModalResult, T6ModalResult)
        self.assertIs(catory.T6ModeShape, T6ModeShape)
        self.assertIs(catory.solve_modal_t6, solve_modal_t6)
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
            {"modes", "total_mass_kg", "mass_formulation", "plane_strain",
             "thickness_m", "n_nodes", "n_elements", "n_free_dofs",
             "n_requested_modes", "max_relative_residual",
             "max_orthogonality_error"})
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
        self.assertEqual(decoded["n_nodes"], 15)
        self.assertEqual(decoded["n_elements"], 4)
        self.assertEqual(decoded["n_free_dofs"], 24)
        self.assertEqual(decoded["n_requested_modes"], 3)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        self.assertFalse(decoded["plane_strain"])
        bad_mode = dataclasses.replace(
            self.result.modes[0], frequency_Hz=float("nan"))
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(self.result, modes=(bad_mode,)).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                self.result, total_mass_kg=float("inf")).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(self.result, plane_strain=1).to_dict()

    def test_write_vtu_type_22_and_mesh_unchanged(self):
        points_before = tuple(self.mesh.points)
        cells_before = tuple(self.mesh.cells)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mode.vtu"
            self.result.write_vtu(self.mesh, path, mode_index=2)
            self.assertEqual(tuple(self.mesh.points), points_before)
            self.assertEqual(tuple(self.mesh.cells), cells_before)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(
                piece.attrib["NumberOfPoints"], str(self.result.n_nodes))
            self.assertEqual(
                piece.attrib["NumberOfCells"], str(self.result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_QUADRATIC_TRIANGLE)] * 4)
            self.assertEqual(VTK_QUADRATIC_TRIANGLE, 22)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(6 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            fields = {
                node.attrib["Name"]: float(node.text)
                for node in root.findall(
                    "./UnstructuredGrid/FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["frequency_Hz"],
                self.result.modes[1].frequency_Hz)
            self.assertAlmostEqual(
                fields["angular_frequency_rad_s"],
                self.result.modes[1].angular_frequency_rad_s)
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
                            self.mesh, path, mode_index=bad_index)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    catory.rectangle(1.0, 1.0, 2, 1), path)
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    t3_to_t6(catory.rectangle(1.0, 1.0, 2, 2)), path)

    def test_write_vtu_refuses_symlinks_fifo_dir_control_and_lock(self):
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
                self.result.write_vtu(self.mesh, root / "missing" / "out.vtu")
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(
                    self.mesh, os.fsencode(root / "bytes.vtu"))

            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))
        for locked in (
                "/tmp/catory-heavy.lock",
                "//tmp/catory-heavy.lock",
                "/tmp/catory-heavy.lock/sub/mode.vtu",
                "//tmp/catory-heavy.lock/sub/mode.vtu"):
            with self.subTest(locked=locked):
                with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
                    self.result.write_vtu(self.mesh, locked, mode_index=1)


class RefusalsT6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 1))
        cls.fixed = clamp_left(cls.mesh)
        cls.base = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            thickness_m=0.02, fixed_dofs=cls.fixed, n_modes=2)

    def test_invalid_parameters(self):
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"),
            ("poisson", float("nan")), ("poisson", False),
            ("plane_strain", 1), ("plane_strain", None),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")), ("density_kg_m3", True),
            ("thickness_m", 0.0), ("thickness_m", -1.0),
            ("thickness_m", float("nan")), ("thickness_m", True),
            ("n_modes", 0), ("n_modes", -1), ("n_modes", True),
            ("n_modes", 1.5), ("n_modes", 1000),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1),
            ("tol", 0.0), ("tol", -1e-12), ("tol", float("nan")),
            ("tol", float("inf")), ("tol", 2.0), ("tol", True),
            ("max_sweeps", 0), ("max_sweeps", -1),
            ("max_sweeps", True), ("max_sweeps", 1.5),
            ("max_sweeps", float("nan")), ("max_sweeps", float("inf")),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError):
                    solve_modal_t6(self.mesh, **options)

    def test_poisson_limits_by_formulation(self):
        for plane_strain, bad in (
                (True, math.nextafter(0.5, 0.0)),
                (True, math.nextafter(-1.0, 0.0)),
                (False, math.nextafter(1.0, 0.0)),
                (False, math.nextafter(-1.0, 0.0))):
            with self.subTest(plane_strain=plane_strain, nu=bad):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_modal_t6(
                        self.mesh, **dict(
                            self.base, poisson=bad,
                            plane_strain=plane_strain))
        result = solve_modal_t6(
            self.mesh, **dict(
                self.base, poisson=0.49, plane_strain=False))
        self.assertEqual(result.n_requested_modes, 2)

    def test_invalid_mesh_and_fixed_dofs(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_t6(
                catory.rectangle(1.0, 1.0, 2, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_t6("mesh", **self.base)
        duplicate_node = MeshT6(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 4),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_modal_t6(duplicate_node, **self.base)
        empty = MeshT6(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            solve_modal_t6(empty, **self.base)
        for bad_fixed in (
                [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
                [(0, True)], "xmin", [("bad",)], [(0,)]):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_modal_t6(self.mesh, **options)
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_t6(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): 1e-4}))
        with self.assertRaises(catory.ModelError):
            solve_modal_t6(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): float("nan")}))
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in (0, 1)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_t6(
                self.mesh, **dict(
                    self.base, fixed_dofs=all_fixed, n_modes=1))
        triangle = MeshT6(
            points=((0.0, 0.0), (2.0, 0.0), (0.0, 2.0),
                    (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        one_free = [(node, axis)
                    for node in range(6) for axis in (0, 1)
                    if (node, axis) != (1, 0)]
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_modal_t6(
                triangle, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=one_free, n_modes=2)

    def test_jacobian_refusals(self):
        clockwise = MeshT6(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 0.0),
                    (0.0, 0.5), (0.5, 0.5), (0.5, 0.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        collapsed = MeshT6(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
                    (0.5, 0.0), (1.5, 0.0), (1.0, 0.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        folded = MeshT6(
            points=((0.0, 0.0), (2.0, 0.0), (0.0, 2.0),
                    (1.0, 0.0), (1.0, 0.1), (0.0, 1.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        for mesh in (clockwise, collapsed, folded):
            with self.subTest(mesh=mesh):
                with self.assertRaisesRegex(
                        catory.ModelError,
                        "Jacobian|degenerate|inverted|concave"):
                    solve_modal_t6(
                        mesh, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, n_modes=1,
                        fixed_dofs=[(0, "x"), (0, "y")])

    def test_rigid_modes_and_mechanisms_refused_for_any_E_and_tol(self):
        square = t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
        all_y = [(node, "y") for node in range(len(square.points))]
        both_axes = [dof for node in range(len(square.points))
                     for dof in ((node, "x"), (node, "y"))]
        for young in (1.0, 1e-170):
            with self.subTest(mode="unconstrained", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_t6(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, n_modes=1, tol=1.0)
            with self.subTest(mode="pin", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_t6(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0,
                        fixed_dofs=[(0, "x"), (0, "y")],
                        n_modes=1, tol=1.0)
            with self.subTest(mode="translation_only", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_t6(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=all_y,
                        n_modes=1, tol=1.0)
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_t6(
                square, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=both_axes, n_modes=1)
        first = (
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
            (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))
        second = tuple((x + 2.0, y) for x, y in first)
        two_components = MeshT6(
            points=first + second,
            cells=((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)))
        with self.assertRaisesRegex(catory.ModelError, "rigid|mechanism"):
            solve_modal_t6(
                two_components, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0,
                fixed_dofs=clamp_left(two_components), n_modes=1)

    def test_huge_int_10_5000_raises_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "density_kg_m3", "thickness_m",
                    "tol", "n_modes", "max_sweeps", "mass_formulation",
                    "plane_strain"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_t6(
                        self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_t6(
                self.mesh, **dict(self.base, fixed_dofs=[(huge, "x")]))
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_t6(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
        self.assertLess(len(str(caught.exception)), 500)

    def test_subnormal_stiffness_and_mass(self):
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_t6(
                self.mesh, **dict(self.base, young_Pa=1e-310))
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_t6(
                self.mesh, **dict(self.base, thickness_m=1e-310))
        for rho in (1e-322, 1e-310):
            for form in ("consistent", "lumped"):
                with self.subTest(rho=rho, form=form):
                    with self.assertRaises(catory.SolveFailed):
                        solve_modal_t6(
                            self.mesh, young_Pa=1e-170, poisson=0.3,
                            density_kg_m3=rho,
                            fixed_dofs=self.fixed, n_modes=2,
                            tol=1.0, mass_formulation=form)

    def test_dense_dof_limit(self):
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        big = t3_to_t6(catory.rectangle(1.0, 1.0, 6, 5))
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_t6(
                big, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")], n_modes=1)

    def test_residual_scaling_does_not_use_half_over_s(self):
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                ((value,),), ((value,),), (1.0,), 1.0)
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)

    def test_astra_regressions_subnormal_lambda_and_json_ints(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
        fixed = clamp_left(mesh)
        reference = solve_modal_t6(
            mesh, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
            fixed_dofs=fixed, n_modes=1)
        scaled = solve_modal_t6(
            mesh, young_Pa=1e-300, poisson=0.3, density_kg_m3=1e20,
            fixed_dofs=fixed, n_modes=1)
        expected = (reference.modes[0].frequency_Hz
                    * (math.sqrt(1e-300) / math.sqrt(1e20)))
        self.assertTrue(
            math.isclose(
                scaled.modes[0].frequency_Hz, expected, rel_tol=1e-12),
            f"{scaled.modes[0].frequency_Hz} != {expected}")
        self.assertGreater(scaled.modes[0].frequency_Hz, 0.0)
        self.assertGreater(scaled.modes[0].period_s, 0.0)
        self.assertTrue(math.isfinite(scaled.modes[0].period_s))
        self.assertGreaterEqual(
            scaled.modes[0].generalized_stiffness_N_m, 0.0)
        result = solve_modal_t6(
            mesh, young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed, n_modes=2)
        for name in ("n_nodes", "n_elements", "n_free_dofs",
                     "n_requested_modes"):
            with self.subTest(name=name):
                with self.assertRaises(catory.ModelError):
                    dataclasses.replace(result, **{name: 10 ** 5000}).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                result.modes[0], mode_index=10 ** 5000).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                result.modes[0], frequency_Hz=10 ** 5000).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(result, n_nodes=True).to_dict()

        # 3. Subnormal E compensated by large thickness must keep exact c33.
        triangle = MeshT6(
            points=((0.0, 0.0), (2.0, 0.0), (0.0, 2.0),
                    (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        fixed_one_free = [
            (i, a) for i in range(6) for a in ("x", "y")
            if (i, a) != (1, "x")
        ]
        for form in ("consistent", "lumped"):
            r_sub = solve_modal_t6(
                triangle, young_Pa=math.ulp(0.0), poisson=0.0,
                density_kg_m3=2.0 ** -80, thickness_m=2.0 ** 100,
                fixed_dofs=fixed_one_free, n_modes=1,
                mass_formulation=form)
            r_ref = solve_modal_t6(
                triangle, young_Pa=math.ulp(0.0) * (2.0 ** 100),
                poisson=0.0, density_kg_m3=2.0 ** 20, thickness_m=1.0,
                fixed_dofs=fixed_one_free, n_modes=1,
                mass_formulation=form)
            self.assertTrue(
                math.isclose(
                    r_sub.modes[0].angular_frequency_rad_s,
                    r_ref.modes[0].angular_frequency_rad_s,
                    rel_tol=1e-12))

        # 4. Normalised mass diagonal below sys.float_info.min raises
        #    SolveFailed (never ModelError).
        def triangle_points(size, offset=0.0):
            return (
                (offset, offset),
                (offset + size, offset),
                (offset, offset + size),
                (offset + 0.5 * size, offset),
                (offset + 0.5 * size, offset + 0.5 * size),
                (offset, offset + 0.5 * size),
            )

        two_scales = MeshT6(
            points=(triangle_points(1.3e-9)
                    + triangle_points(1e145, 1e145)),
            cells=((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)))
        fixed_two = [
            (i, a) for i in range(12) for a in ("x", "y")
            if (i, a) not in {(1, "x"), (7, "x")}
        ]
        for form in ("consistent", "lumped"):
            with self.assertRaises(catory.SolveFailed):
                solve_modal_t6(
                    two_scales, young_Pa=1.0, poisson=0.0,
                    density_kg_m3=1.0, thickness_m=1.0,
                    fixed_dofs=fixed_two, n_modes=1,
                    mass_formulation=form)

        # 5. Astra regressions: Decimal("1e-500") support, off-diagonal
        #    subnormal K_n (nu=1e-310), and off-diagonal subnormal M_n.
        from decimal import Decimal

        unit_pts = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                    (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))
        unit_tri = MeshT6(unit_pts, (tuple(range(6)),))
        free_pair = {(1, "x"), (2, "y")}
        fixed_dec = {
            (i, a): 0.0 for i in range(6) for a in ("x", "y")
            if (i, a) not in free_pair
        }
        fixed_dec[(0, "x")] = Decimal("1e-500")
        with self.assertRaises(catory.ModelError):
            solve_modal_t6(
                unit_tri, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
                fixed_dofs=fixed_dec, n_modes=1)

        fixed_clean = {
            (i, a): 0.0 for i in range(6) for a in ("x", "y")
            if (i, a) not in free_pair
        }
        with self.assertRaises(catory.SolveFailed):
            solve_modal_t6(
                unit_tri, young_Pa=1.0, poisson=1e-310, density_kg_m3=1.0,
                fixed_dofs=fixed_clean, n_modes=1)

        s = 2.0 ** -511
        pair_mesh = MeshT6(
            tuple((x * s, y * s) for x, y in unit_pts)
            + tuple((x + 2.0, y) for x, y in unit_pts),
            (tuple(range(6)), tuple(range(6, 12))))
        free_three = {(1, "x"), (2, "x"), (7, "x")}
        fixed_three = {
            (i, a): 0.0 for i in range(12) for a in ("x", "y")
            if (i, a) not in free_three
        }
        with self.assertRaises(catory.SolveFailed):
            solve_modal_t6(
                pair_mesh, young_Pa=1.0, poisson=0.0, density_kg_m3=2.0 ** 100,
                fixed_dofs=fixed_three, n_modes=1)


if __name__ == "__main__":
    unittest.main()
