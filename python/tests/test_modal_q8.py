"""2D Q8 modal analysis: bar, beam, HRZ, JSON/VTU and Astra refusals."""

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
import catory.modal_q8 as modal_q8  # noqa: E402
from catory.modal_q8 import (DENSE_DOF_LIMIT, Q8ModalResult,  # noqa: E402
                             Q8ModeShape, VTK_QUADRATIC_QUAD,
                             _mode_residual, solve_modal_q8)
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402
from catory.q8 import (MeshQ8, _reference_gradients,  # noqa: E402
                       q4_to_q8)

_SIGNS = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
_HORIZONTAL_MIDS = ((4, -1.0), (6, 1.0))
_VERTICAL_MIDS = ((5, 1.0), (7, -1.0))
_GAUSS_COORD = math.sqrt(3.0 / 5.0)
_GAUSS_1D = (
    (-_GAUSS_COORD, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (_GAUSS_COORD, 5.0 / 9.0),
)
_GAUSS = tuple(
    (xi, eta, wxi * weta)
    for xi, wxi in _GAUSS_1D
    for eta, weta in _GAUSS_1D)


def _shape(xi, eta):
    shape = [0.0] * 8
    for k, (sx, sy) in enumerate(_SIGNS):
        shape[k] = (
            0.25 * (1.0 + sx * xi) * (1.0 + sy * eta)
            * (sx * xi + sy * eta - 1.0))
    for k, sy in _HORIZONTAL_MIDS:
        shape[k] = 0.5 * (1.0 - xi * xi) * (1.0 + sy * eta)
    for k, sx in _VERTICAL_MIDS:
        shape[k] = 0.5 * (1.0 + sx * xi) * (1.0 - eta * eta)
    return shape


def _assemble_mass(mesh, density, thickness, formulation):
    """Independent 3x3 Gauss mass assembly, including HRZ lumping."""
    n_nodes = len(mesh.points)
    mass = [[0.0] * (2 * n_nodes) for _ in range(2 * n_nodes)]
    for index, cell in enumerate(mesh.cells):
        integral = [[0.0] * 8 for _ in range(8)]
        area = 0.0
        for xi, eta, weight in _GAUSS:
            shape = _shape(xi, eta)
            _dndx, _dndy, det = _reference_gradients(
                mesh.points, cell, xi, eta, index)
            area += weight * det
            for a in range(8):
                for b in range(8):
                    integral[a][b] += (
                        weight * shape[a] * shape[b] * det)
        if formulation == "consistent":
            factor = density * thickness
            for a in range(8):
                for b in range(8):
                    value = factor * integral[a][b]
                    for axis in (0, 1):
                        i = 2 * cell[a] + axis
                        j = 2 * cell[b] + axis
                        mass[i][j] += value
        else:
            factor = density * thickness
            diag_sum = math.fsum(integral[a][a] for a in range(8))
            m_el = factor * area
            for a in range(8):
                value = (factor * integral[a][a]) * (m_el / (factor * diag_sum))
                for axis in (0, 1):
                    i = 2 * cell[a] + axis
                    mass[i][i] += value
    return mass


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


class BarModalQ8(unittest.TestCase):
    """Fixed-free Q8 bar at nu = 0: axial frequency and formulations."""

    L = 1.0
    a = 0.1
    thickness = 0.01
    E = 210e9
    rho = 7850.0

    def test_first_axial_mode_plane_stress_and_strain(self):
        mesh = q4_to_q8(rectangle_q4(self.L, self.a, 6, 1))
        points_before = tuple(mesh.points)
        cells_before = tuple(mesh.cells)
        exact = math.sqrt(self.E / self.rho) / (4.0 * self.L)
        for plane_strain in (False, True):
            with self.subTest(plane_strain=plane_strain):
                fixed = bar_fixed(mesh)
                consistent = solve_modal_q8(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    n_modes=3, mass_formulation="consistent")
                lumped = solve_modal_q8(
                    mesh, young_Pa=self.E, poisson=0.0,
                    density_kg_m3=self.rho, thickness_m=self.thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    n_modes=3, mass_formulation="lumped")
                self.assertEqual(tuple(mesh.points), points_before)
                self.assertEqual(tuple(mesh.cells), cells_before)
                self.assertEqual(consistent.n_nodes, 33)
                self.assertEqual(consistent.n_elements, 6)
                self.assertEqual(consistent.n_free_dofs, 30)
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
                        self.assertEqual(len(mode.displacements), 33)
                first_consistent = consistent.modes[0].frequency_Hz
                first_lumped = lumped.modes[0].frequency_Hz
                self.assertLess(abs(first_consistent / exact - 1.0), 0.005)
                self.assertLess(abs(first_lumped / exact - 1.0), 0.005)
                self.assertGreater(first_consistent, exact)
                self.assertLess(first_lumped, exact)
                self.assertGreater(first_consistent, first_lumped)


class CantileverBeamQ8(unittest.TestCase):
    """Clamped-free 2D Q8 beam accurate even with 2x1 elements."""

    def test_first_bending_mode_matches_euler_bernoulli(self):
        length = 4.0
        height = 1.0
        nx = 2
        ny = 1
        young = 210e9
        density = 7850.0
        mesh = q4_to_q8(rectangle_q4(length, height, nx, ny))
        fixed = clamp_left(mesh)
        result = solve_modal_q8(
            mesh, young_Pa=young, poisson=0.3,
            density_kg_m3=density, fixed_dofs=fixed, n_modes=2)
        beta = 1.875104068711961
        exact = ((beta ** 2) / (2.0 * math.pi * length ** 2)
                 * math.sqrt(young * height ** 2 / (12.0 * density)))
        first = result.modes[0].frequency_Hz
        self.assertLess(abs(first / exact - 1.0), 0.01)
        self.assertEqual(result.n_free_dofs, 20)
        self.assertGreater(result.modes[1].frequency_Hz, first)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-10)


class SymmetryAndFormulationsQ8(unittest.TestCase):
    E = 200e9
    nu = 0.3
    rho = 7800.0
    thickness = 0.02

    def setUp(self):
        self.mesh = q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1))
        self.fixed = clamp_left(self.mesh)

    def solve(self, mesh, formulation="consistent", n_modes=4, **options):
        return solve_modal_q8(
            mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=self.fixed, n_modes=n_modes,
            mass_formulation=formulation, **options)

    def test_consistent_lumped_hrz_m_orthonormality_and_mass(self):
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = self.solve(self.mesh, formulation)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertAlmostEqual(
                    result.total_mass_kg,
                    self.rho * 1.0 * 1.0 * self.thickness, places=10)
                mass = _assemble_mass(
                    self.mesh, self.rho, self.thickness, formulation)
                if formulation == "lumped":
                    for i in range(len(mass)):
                        self.assertGreaterEqual(mass[i][i], 0.0)
                    diag_sum = math.fsum(
                        mass[i][i] for i in range(0, len(mass), 2))
                    self.assertAlmostEqual(
                        diag_sum,
                        self.rho * self.thickness * 1.0,
                        places=10)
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

    def test_hrz_lumped_element_masses_are_strictly_positive(self):
        points = self.mesh.points
        cell = self.mesh.cells[0]
        length_scale, gauss = modal_q8._element_geometry(points, cell, 0)
        area_hat = modal_q8._element_area_hat(gauss, 0)
        mass = modal_q8._element_mass(
            gauss, area_hat, length_scale, self.thickness, self.rho,
            "lumped", 0)
        diagonal = [mass[i][i] for i in range(16)]
        self.assertTrue(all(value > 0.0 for value in diagonal))
        axis_sum = math.fsum(mass[i][i] for i in range(0, 16, 2))
        self.assertAlmostEqual(
            axis_sum, self.rho * self.thickness * 1.0, places=10)

    def test_translation_invariance_at_2_pow_52(self):
        base_mesh = q4_to_q8(rectangle_q4(2.0, 2.0, 1, 1))
        fixed = clamp_left(base_mesh)
        base = solve_modal_q8(
            base_mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, n_modes=2)
        shift = float(2 ** 52)
        shifted_mesh = MeshQ8(
            points=tuple((x + shift, y + shift)
                         for x, y in base_mesh.points),
            cells=base_mesh.cells)
        shifted = solve_modal_q8(
            shifted_mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, thickness_m=self.thickness,
            fixed_dofs=fixed, n_modes=2)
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


class JsonAndVtuQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = q4_to_q8(rectangle_q4(1.0, 1.0, 2, 1))
        cls.fixed = clamp_left(cls.mesh)
        cls.result = solve_modal_q8(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            density_kg_m3=7800.0, thickness_m=0.02,
            fixed_dofs=cls.fixed, n_modes=3)

    def test_dataclasses_are_frozen_and_exported(self):
        self.assertIsInstance(self.result, Q8ModalResult)
        self.assertIsInstance(self.result.modes[0], Q8ModeShape)
        self.assertIs(catory.Q8ModalResult, Q8ModalResult)
        self.assertIs(catory.Q8ModeShape, Q8ModeShape)
        self.assertIs(catory.solve_modal_q8, solve_modal_q8)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.modes[0].frequency_Hz = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()

    def test_to_dict_is_strict_json_and_validation(self):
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
        self.assertEqual(decoded["n_nodes"], 13)
        self.assertEqual(decoded["n_elements"], 2)
        self.assertEqual(decoded["n_free_dofs"], 20)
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
        for bad in (
                dataclasses.replace(self.result, mass_formulation="rowsum"),
                dataclasses.replace(self.result, thickness_m=0.0),
                dataclasses.replace(self.result, max_relative_residual=-1.0),
                dataclasses.replace(
                    self.result, max_orthogonality_error=math.inf),
                dataclasses.replace(self.result, n_nodes=True),
                dataclasses.replace(
                    self.result, n_free_dofs=10 ** 5000),
                dataclasses.replace(
                    self.result.modes[0], mode_index=0),
                dataclasses.replace(
                    self.result.modes[0], mode_index=10 ** 5000),
                dataclasses.replace(
                    self.result.modes[0], period_s=0.0),
                dataclasses.replace(
                    self.result.modes[0], generalized_mass_kg=0.0),
                dataclasses.replace(
                    self.result.modes[0],
                    generalized_stiffness_N_m=-1.0),
                dataclasses.replace(
                    self.result.modes[0], relative_residual=float("nan")),
                dataclasses.replace(
                    self.result.modes[0],
                    displacements=((math.nan, 0.0),) * self.result.n_nodes)):
            with self.subTest(bad=bad):
                with self.assertRaises(catory.ModelError):
                    bad.to_dict()

    def test_write_vtu_type_23_and_mesh_unchanged(self):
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
                [str(VTK_QUADRATIC_QUAD)] * self.result.n_elements)
            self.assertEqual(VTK_QUADRATIC_QUAD, 23)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(8 * (i + 1)) for i in range(self.result.n_elements)])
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
                    q4_to_q8(rectangle_q4(1.0, 1.0, 2, 2)), path)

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
                self.result.write_vtu(self.mesh, root / "bad\x7fname.vtu")
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, root / "missing" / "out.vtu")
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, b"bytes.vtu")
            with self.assertRaises(catory.ModelError):
                self.result.write_vtu(self.mesh, 123)

            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"), mode_index=1)
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"),
                mode_index=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            lock = Path(tmpdir) / "fake.lock"
            with patch.object(modal_q8, "_HEAVY_LOCK", lock):
                with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
                    self.result.write_vtu(self.mesh, "/" + str(lock))
                self.assertFalse(lock.exists())


class RefusalsQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1))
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
                    solve_modal_q8(self.mesh, **options)

    def test_poisson_limits_by_formulation(self):
        for plane_strain, bad in (
                (True, math.nextafter(0.5, 0.0)),
                (True, math.nextafter(-1.0, 0.0)),
                (False, math.nextafter(1.0, 0.0)),
                (False, math.nextafter(-1.0, 0.0))):
            with self.subTest(plane_strain=plane_strain, nu=bad):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_modal_q8(
                        self.mesh, **dict(
                            self.base, poisson=bad,
                            plane_strain=plane_strain))
        result = solve_modal_q8(
            self.mesh, **dict(
                self.base, poisson=0.49, plane_strain=False))
        self.assertEqual(result.n_requested_modes, 2)

    def test_invalid_mesh_and_fixed_dofs(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_q8(
                catory.rectangle(1.0, 1.0, 2, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_q8("mesh", **self.base)
        duplicate_node = MeshQ8(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 6),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_modal_q8(duplicate_node, **self.base)
        empty = MeshQ8(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            solve_modal_q8(empty, **self.base)
        for bad_fixed in (
                [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
                [(0, True)], "xmin", [("bad",)], [(0,)]):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_modal_q8(self.mesh, **options)
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_q8(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): 1e-4}))
        with self.assertRaises(catory.ModelError):
            solve_modal_q8(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): float("nan")}))
        mapping_zero = {(node, axis): 0.0
                        for node, axis in self.fixed}
        mapped = solve_modal_q8(
            self.mesh, **dict(self.base, fixed_dofs=mapping_zero))
        self.assertEqual(mapped.n_requested_modes, 2)
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in (0, 1)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_q8(
                self.mesh, **dict(
                    self.base, fixed_dofs=all_fixed, n_modes=1))

    def test_jacobian_refusals_and_promotion_untouched(self):
        clockwise = MeshQ8(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0),
                    (0.0, 0.5), (0.5, 1.0), (1.0, 0.5), (0.5, 0.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        collapsed = MeshQ8(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0),
                    (0.5, 0.0), (1.5, 0.0), (2.5, 0.0), (0.5, 0.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        locally_inverted = MeshQ8(
            points=((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
                    (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            cells=(tuple(range(8)),))
        for bad_mesh in (clockwise, collapsed, locally_inverted):
            with self.subTest(mesh=bad_mesh):
                with self.assertRaisesRegex(
                        catory.ModelError,
                        "Jacobian|degenerate|inverted|concave"):
                    solve_modal_q8(
                        bad_mesh, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, n_modes=1,
                        fixed_dofs=[(0, "x"), (0, "y")])
        mesh4 = rectangle_q4(1.0, 1.0, 2, 1)
        points_before = tuple(mesh4.points)
        cells_before = tuple(mesh4.cells)
        promoted = q4_to_q8(mesh4)
        self.assertEqual(tuple(mesh4.points), points_before)
        self.assertEqual(tuple(mesh4.cells), cells_before)
        self.assertEqual(len(promoted.cells), 2)

    def test_rigid_modes_and_mechanisms_refused_for_any_E_and_tol(self):
        square = q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1))
        all_y = [(node, "y") for node in range(len(square.points))]
        both_axes = [dof for node in range(len(square.points))
                     for dof in ((node, "x"), (node, "y"))]
        for young in (1.0, 1e-170):
            with self.subTest(mode="unconstrained", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_q8(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, n_modes=1, tol=1.0)
            with self.subTest(mode="pin", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_q8(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0,
                        fixed_dofs=[(0, "x"), (0, "y")],
                        n_modes=1, tol=1.0)
            with self.subTest(mode="translation_only", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_q8(
                        square, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=all_y,
                        n_modes=1, tol=1.0)
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_q8(
                square, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=both_axes, n_modes=1)
        two_components = q4_to_q8(MeshQ4(
            points=(
                (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                (2.0, 0.0), (3.0, 0.0), (3.0, 1.0), (2.0, 1.0),
            ),
            cells=((0, 1, 2, 3), (4, 5, 6, 7))))
        with self.assertRaisesRegex(catory.ModelError, "rigid|mechanism"):
            solve_modal_q8(
                two_components, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0,
                fixed_dofs=[
                    dof for node, (x, _) in enumerate(two_components.points)
                    if abs(x) <= 1e-15
                    for dof in ((node, "x"), (node, "y"))],
                n_modes=1)

        # Two Q8 patches joined at a single vertex form a hinge mechanism
        # even though the global rigid-body check is fully constrained.
        hinge = q4_to_q8(MeshQ4(
            points=(
                (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                (2.0, 1.0), (2.0, 2.0), (1.0, 2.0),
            ),
            cells=((0, 1, 2, 3), (2, 4, 5, 6))))
        hinge_fixed = clamp_left(hinge)
        with self.assertRaisesRegex(
                catory.ModelError, "mechanism|positive definite|semi-definite"):
            solve_modal_q8(
                hinge, young_Pa=200e9, poisson=0.3,
                density_kg_m3=7800.0, fixed_dofs=hinge_fixed,
                n_modes=1)

    def test_huge_int_10_5000_raises_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "density_kg_m3", "thickness_m",
                    "tol", "n_modes", "max_sweeps", "mass_formulation",
                    "plane_strain"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_q8(
                        self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_q8(
                self.mesh, **dict(self.base, fixed_dofs=[(huge, "x")]))
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_q8(
                self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
        self.assertLess(len(str(caught.exception)), 500)

    def test_subnormal_stiffness_and_mass_guards_before_cholesky(self):
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_q8(
                self.mesh, **dict(self.base, young_Pa=1e-310))
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_q8(
                self.mesh, **dict(self.base, thickness_m=1e-310))
        for rho in (1e-322, 1e-310):
            for form in ("consistent", "lumped"):
                with self.subTest(rho=rho, form=form):
                    with self.assertRaises(catory.SolveFailed):
                        solve_modal_q8(
                            self.mesh, young_Pa=1e-170, poisson=0.3,
                            density_kg_m3=rho,
                            fixed_dofs=self.fixed, n_modes=2,
                            tol=1.0, mass_formulation=form)

        calls = []
        original = modal_q8._cholesky

        def spy(matrix, label):
            calls.append(label)
            return original(matrix, label)

        with patch.object(modal_q8, "_cholesky", side_effect=spy):
            with self.assertRaises(catory.SolveFailed):
                solve_modal_q8(
                    self.mesh, young_Pa=1e-310, poisson=0.3,
                    density_kg_m3=1.0, fixed_dofs=self.fixed,
                    n_modes=1)
        self.assertEqual(calls, [])
        calls.clear()
        with patch.object(modal_q8, "_cholesky", side_effect=spy):
            with self.assertRaises(catory.SolveFailed):
                solve_modal_q8(
                    self.mesh, young_Pa=1.0, poisson=0.3,
                    density_kg_m3=1e-310, fixed_dofs=self.fixed,
                    n_modes=1)
        self.assertEqual(calls, [])

    def test_total_mass_overflow(self):
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_q8(
                self.mesh, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1e308, thickness_m=1e10,
                fixed_dofs=self.fixed, n_modes=1)

    def test_dense_dof_limit(self):
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        big = q4_to_q8(rectangle_q4(1.0, 1.0, 12, 10))
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_q8(
                big, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")], n_modes=1)

    def test_residual_scaling_does_not_use_half_over_s(self):
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                ((value,),), ((value,),), (1.0,), 1.0)
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)

    def test_astra_regressions_subnormal_lambda_E_and_mass(self):
        mesh = q4_to_q8(rectangle_q4(2.0, 2.0, 1, 1))
        fixed = clamp_left(mesh)
        reference = solve_modal_q8(
            mesh, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
            fixed_dofs=fixed, n_modes=1)
        scaled = solve_modal_q8(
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

        def sq(s, x=0.0):
            return ((x, 0.0), (x + s, 0.0), (x + s, s), (x, s))

        unit = q4_to_q8(MeshQ4(sq(1.0), ((0, 1, 2, 3),)))
        fixed_one_free = [
            (i, a) for i in range(len(unit.points)) for a in ("x", "y")
            if (i, a) != (2, "x")
        ]
        for form in ("consistent", "lumped"):
            r_sub = solve_modal_q8(
                unit, young_Pa=math.ulp(0.0), poisson=0.0,
                density_kg_m3=2.0 ** -80, thickness_m=2.0 ** 100,
                fixed_dofs=fixed_one_free, n_modes=1, mass_formulation=form)
            r_ref = solve_modal_q8(
                unit, young_Pa=math.ulp(0.0) * (2.0 ** 100), poisson=0.0,
                density_kg_m3=2.0 ** 20, thickness_m=1.0,
                fixed_dofs=fixed_one_free, n_modes=1,
                mass_formulation=form)
            self.assertTrue(
                math.isclose(
                    r_sub.modes[0].angular_frequency_rad_s,
                    r_ref.modes[0].angular_frequency_rad_s,
                    rel_tol=1e-12))

        two_sq = q4_to_q8(MeshQ4(
            sq(1.3e-9) + sq(1e145, 1e145),
            ((0, 1, 2, 3), (4, 5, 6, 7))))
        fixed_two = [
            (i, a) for i in range(len(two_sq.points)) for a in ("x", "y")
            if (i, a) not in {(2, "x"), (6, "x")}
        ]
        for form in ("consistent", "lumped"):
            with self.assertRaises(catory.SolveFailed):
                solve_modal_q8(
                    two_sq, young_Pa=1.0, poisson=0.0,
                    density_kg_m3=1.0, thickness_m=1.0,
                    fixed_dofs=fixed_two, n_modes=1,
                    mass_formulation=form)

        # Astra regressions: Decimal("1e-500") support, off-diagonal M_n
        # subnormal, and off-diagonal K_n subnormal before Cholesky.
        from decimal import Decimal
        from unittest.mock import patch
        import catory.modal_q8 as mq8

        fixed_dec = {dof: 0.0 for dof in clamp_left(unit)}
        fixed_dec[(0, "x")] = Decimal("1e-500")
        with self.assertRaises(catory.ModelError):
            solve_modal_q8(
                unit, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed_dec, n_modes=1)

        two_off = q4_to_q8(MeshQ4(
            sq(2.0 ** -511, 0.0) + sq(1.0, 2.0),
            ((0, 1, 2, 3), (4, 5, 6, 7))))
        fixed_off = [
            (i, a) for i in range(len(two_off.points)) for a in ("x", "y")
            if (i, a) not in {(8, "x"), (9, "x"), (12, "x")}
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_modal_q8(
                two_off, young_Pa=1.0, poisson=0.3,
                density_kg_m3=2.0 ** 80, thickness_m=1.0,
                fixed_dofs=fixed_off, n_modes=1, mass_formulation="consistent")

        orig_stiff = mq8._element_stiffness

        def injected_stiff(*args, **kwargs):
            ke = orig_stiff(*args, **kwargs)
            ke[2][5] = 1e-310
            ke[5][2] = 1e-310
            return ke

        fixed_pair = [
            (i, a) for i in range(len(unit.points)) for a in ("x", "y")
            if (i, a) not in {(1, "x"), (2, "y")}
        ]
        with patch.object(mq8, "_element_stiffness", side_effect=injected_stiff):
            with self.assertRaises(catory.SolveFailed):
                solve_modal_q8(
                    unit, young_Pa=1.0, poisson=1e-310, density_kg_m3=1.0,
                    thickness_m=1.0, fixed_dofs=fixed_pair, n_modes=1)


if __name__ == "__main__":
    unittest.main()
