"""3D H8 modal analysis: bar, symmetry, JSON/VTU and Astra refusals."""

import dataclasses
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.h8 import MeshH8, box_h8  # noqa: E402
from catory.modal_h8 import (H8ModalResult, H8ModeShape,  # noqa: E402
                             VTK_HEXAHEDRON, solve_modal_h8)
from catory.modal_h8 import _mode_residual  # noqa: E402


def bar_fixed(mesh):
    fixed = []
    for node, (x, _y, _z) in enumerate(mesh.points):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def clamp_zmin(mesh):
    return [(node, axis) for node, (_x, _y, z) in enumerate(mesh.points)
            if abs(z) <= 1e-15 for axis in range(3)]


def _cube_consistent_mass(fixed_nodes, density, side=1.0):
    """Closed-form H8 consistent mass for an axis-aligned unit cube.

    For a cube of side ``side`` the local entry between two nodes depends on
    the number ``d`` of differing natural coordinates: ``V / (27 * 2**d)``.
    """
    volume = density * side ** 3
    # box_h8 orders nodes with x fastest, then y, then z.
    signs = tuple(
        (1 if node & 1 else -1, 1 if node & 2 else -1,
         1 if node & 4 else -1)
        for node in range(8))
    fixed = set(fixed_nodes)
    free = {(node, axis) for node in range(8) for axis in range(3)
            if (node, axis) not in fixed}
    index = {dof: i for i, dof in enumerate(sorted(free))}
    n = len(index)
    M = [[0.0] * n for _ in range(n)]
    for i, (node_a, axis_a) in enumerate(sorted(free)):
        for j, (node_b, axis_b) in enumerate(sorted(free)):
            if axis_a != axis_b:
                continue
            differing = sum(
                signs[node_a][k] != signs[node_b][k] for k in range(3))
            M[i][j] = volume / (27.0 * (2 ** differing))
    return M, index


def _free_vector(result, mode, index):
    values = [0.0] * (3 * result.n_nodes)
    for node, (ux, uy, uz) in enumerate(mode.displacements):
        values[3 * node] = ux
        values[3 * node + 1] = uy
        values[3 * node + 2] = uz
    return [values[3 * node + axis] for (node, axis) in sorted(index)]


def _matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


class BarModalH8(unittest.TestCase):
    """Fixed-free H8 bar: first axial mode and consistent/lumped comparison."""

    L = 1.0
    a = 0.1
    E = 210e9
    rho = 7850.0

    def solve(self, formulation):
        mesh = box_h8(self.L, self.a, self.a, 6, 1, 1)
        return mesh, solve_modal_h8(
            mesh, young_Pa=self.E, poisson=0.0,
            density_kg_m3=self.rho, fixed_dofs=bar_fixed(mesh),
            n_modes=3, mass_formulation=formulation)

    def test_first_axial_mode_and_formulations(self):
        mesh, consistent = self.solve("consistent")
        _, lumped = self.solve("lumped")
        exact = math.sqrt(self.E / self.rho) / (4.0 * self.L)
        self.assertEqual(consistent.n_nodes, 28)
        self.assertEqual(consistent.n_elements, 6)
        self.assertEqual(consistent.n_free_dofs, 24)
        self.assertEqual(consistent.mass_formulation, "consistent")
        self.assertEqual(lumped.mass_formulation, "lumped")
        expected_mass = self.rho * self.L * self.a * self.a
        for result in (consistent, lumped):
            self.assertAlmostEqual(
                result.total_mass_kg, expected_mass, places=9)
            self.assertLessEqual(result.max_m_orthogonality_error, 1e-10)
            freqs = [mode.frequency_hz for mode in result.modes]
            self.assertEqual(freqs, sorted(freqs))
            for position, mode in enumerate(result.modes, 1):
                self.assertEqual(mode.mode_index, position)
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertGreater(mode.max_amplitude_m, 0.0)
                self.assertAlmostEqual(
                    mode.omega_rad_s, 2.0 * math.pi * mode.frequency_hz,
                    places=8)
        first_consistent = consistent.modes[0].frequency_hz
        first_lumped = lumped.modes[0].frequency_hz
        self.assertLess(abs(first_consistent / exact - 1.0), 0.005)
        self.assertLess(abs(first_lumped / exact - 1.0), 0.005)
        self.assertGreater(first_consistent, exact)
        self.assertLess(first_lumped, exact)
        self.assertGreater(first_consistent, first_lumped)


class CubicSymmetryH8(unittest.TestCase):
    """Clamped cube: degenerate bending pair, M-orthonormality, translation."""

    E = 200e9
    nu = 0.3
    rho = 7800.0

    def setUp(self):
        self.cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        self.fixed = clamp_zmin(self.cube)

    def solve(self, mesh, formulation="consistent", n_modes=4):
        return solve_modal_h8(
            mesh, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, fixed_dofs=self.fixed,
            n_modes=n_modes, mass_formulation=formulation)

    def test_degenerate_bending_pair_and_m_orthonormality(self):
        fixed_nodes = {(node, axis) for node, axis in self.fixed}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = self.solve(self.cube, formulation)
                if formulation == "consistent":
                    first, second = result.modes[0], result.modes[1]
                    relative_gap = (
                        abs(first.frequency_hz - second.frequency_hz)
                        / first.frequency_hz)
                else:
                    # With row-sum lumping the alternating twisting singlet
                    # crosses below the degenerate bending pair.
                    first, second = result.modes[1], result.modes[2]
                    relative_gap = (
                        abs(first.frequency_hz - second.frequency_hz)
                        / first.frequency_hz)
                self.assertLess(relative_gap, 1e-12)
                self.assertLessEqual(
                    result.max_m_orthogonality_error, 1e-10)
                if formulation == "consistent":
                    M, index = _cube_consistent_mass(
                        fixed_nodes, self.rho)
                    vectors = [_free_vector(result, mode, index)
                               for mode in result.modes]
                    for i in range(len(vectors)):
                        for j in range(len(vectors)):
                            target = 1.0 if i == j else 0.0
                            value = _dot(vectors[i],
                                         _matvec(M, vectors[j]))
                            self.assertLessEqual(
                                abs(value - target), 1e-10)
                else:
                    # Lumped cube mass is V/8 on every free DOF.
                    vectors = []
                    for mode in result.modes:
                        flat = [
                            component
                            for node, row in enumerate(mode.displacements)
                            if (node, 0) not in fixed_nodes
                            and (node, 1) not in fixed_nodes
                            and (node, 2) not in fixed_nodes
                            for component in row
                        ]
                        vectors.append(flat)
                    for i in range(len(vectors)):
                        for j in range(len(vectors)):
                            target = 1.0 if i == j else 0.0
                            value = (
                                self.rho * 0.125
                                * _dot(vectors[i], vectors[j]))
                            self.assertLessEqual(
                                abs(value - target), 1e-10)

    def test_translation_invariance_at_2_pow_52(self):
        base = self.solve(self.cube)
        shift = float(2 ** 52)
        shifted_mesh = MeshH8(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in self.cube.points),
            cells=self.cube.cells)
        shifted = self.solve(shifted_mesh)
        self.assertEqual(
            [mode.frequency_hz for mode in base.modes],
            [mode.frequency_hz for mode in shifted.modes])
        self.assertEqual(
            [mode.displacements for mode in base.modes],
            [mode.displacements for mode in shifted.modes])
        self.assertAlmostEqual(
            base.total_mass_kg, shifted.total_mass_kg, places=10)

    def test_tol_one_preserves_spectral_order(self):
        default = self.solve(self.cube, "consistent", n_modes=4)
        loose = solve_modal_h8(
            self.cube, young_Pa=self.E, poisson=self.nu,
            density_kg_m3=self.rho, fixed_dofs=self.fixed,
            n_modes=4, tol=1.0)
        freqs = [mode.frequency_hz for mode in loose.modes]
        self.assertEqual(freqs, sorted(freqs))
        for a, b in zip(default.modes, loose.modes):
            self.assertLess(
                abs(a.frequency_hz - b.frequency_hz) / a.frequency_hz,
                1e-10)
            self.assertLessEqual(b.relative_residual, 1e-10)


class JsonAndVtuH8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        cls.fixed = clamp_zmin(cls.mesh)
        cls.result = solve_modal_h8(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=cls.fixed, n_modes=3)

    def test_dataclasses_are_frozen_and_exported(self):
        self.assertIsInstance(self.result, H8ModalResult)
        self.assertIsInstance(self.result.modes[0], H8ModeShape)
        self.assertIs(catory.H8ModalResult, H8ModalResult)
        self.assertIs(catory.H8ModeShape, H8ModeShape)
        self.assertIs(catory.solve_modal_h8, solve_modal_h8)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.modes[0].frequency_hz = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"modes", "mass_formulation", "n_nodes", "n_elements",
             "n_free_dofs", "total_mass_kg",
             "max_m_orthogonality_error"})
        self.assertEqual(len(decoded["modes"]), 3)
        self.assertEqual(
            set(decoded["modes"][0]),
            {"mode_index", "frequency_hz", "omega_rad_s", "displacements",
             "max_amplitude_m", "relative_residual"})
        self.assertEqual(
            decoded["modes"][0]["displacements"],
            [list(row) for row in self.result.modes[0].displacements])
        self.assertEqual(decoded["n_nodes"], 8)
        self.assertEqual(decoded["n_elements"], 1)
        self.assertEqual(decoded["n_free_dofs"], 12)
        self.assertEqual(decoded["mass_formulation"], "consistent")
        # One manually forged NaN result must not serialise silently.
        bad_mode = dataclasses.replace(
            self.result.modes[0], frequency_hz=float("nan"))
        bad_result = dataclasses.replace(self.result, modes=(bad_mode,))
        with self.assertRaises(catory.ModelError):
            bad_result.to_dict()

    def test_write_vtu_type_12_and_mesh_unchanged(self):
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
                [str(VTK_HEXAHEDRON)] * self.result.n_elements)
            self.assertEqual(VTK_HEXAHEDRON, 12)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(8 * (i + 1))
                 for i in range(self.result.n_elements)])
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
                fields["frequency_hz"],
                self.result.modes[1].frequency_hz)
            self.assertAlmostEqual(
                fields["omega_rad_s"],
                self.result.modes[1].omega_rad_s)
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
                    box_h8(2.0, 1.0, 1.0, 2, 1, 1), path)

    def test_write_vtu_refuses_symlinks_and_heavy_lock(self):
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
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"), mode_index=1)
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"),
                mode_index=1)


class RefusalsH8(unittest.TestCase):
    def setUp(self):
        self.cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        self.fixed = clamp_zmin(self.cube)
        self.base = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=self.fixed, n_modes=2)

    def test_invalid_parameters(self):
        cases = [
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"),
            ("poisson", -1.0), ("poisson", -1.5), ("poisson", 0.5),
            ("poisson", 1.0), ("poisson", float("nan")),
            ("poisson", False),
            ("density_kg_m3", 0.0), ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")),
            ("density_kg_m3", True),
            ("n_modes", 0), ("n_modes", -1), ("n_modes", True),
            ("n_modes", 1.5), ("n_modes", 1000),
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1),
            ("tol", 0.0), ("tol", -1e-12), ("tol", float("nan")),
            ("tol", float("inf")), ("tol", 2.0), ("tol", True),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                options = dict(self.base)
                options[name] = value
                with self.assertRaises(catory.ModelError):
                    solve_modal_h8(self.cube, **options)

    def test_invalid_mesh_and_fixed_dofs(self):
        with self.assertRaises(catory.ModelError):
            solve_modal_h8(
                catory.rectangle(1.0, 1.0, 2, 1), **self.base)
        with self.assertRaises(catory.ModelError):
            solve_modal_h8("mesh", **self.base)
        duplicate_node = MeshH8(
            points=self.cube.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 6),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            solve_modal_h8(duplicate_node, **self.base)
        empty = MeshH8(points=self.cube.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            solve_modal_h8(empty, **self.base)
        for bad_fixed in (
                [(0, "w")], [(99, "x")], [(True, "x")], [(0, 3)],
                [(0, True)], "zmin", [("bad",)], [(0,)]):
            with self.subTest(bad_fixed=bad_fixed):
                options = dict(self.base)
                options["fixed_dofs"] = bad_fixed
                with self.assertRaises(catory.ModelError):
                    solve_modal_h8(self.cube, **options)
        with self.assertRaisesRegex(catory.ModelError, "homogeneous"):
            solve_modal_h8(
                self.cube, **dict(
                    self.base, fixed_dofs={(0, "x"): 1e-4}))
        with self.assertRaises(catory.ModelError):
            solve_modal_h8(
                self.cube, **dict(
                    self.base, fixed_dofs={(0, "x"): float("nan")}))
        all_fixed = [(node, axis)
                     for node in range(len(self.cube.points))
                     for axis in (0, 1, 2)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_modal_h8(
                self.cube, **dict(
                    self.base, fixed_dofs=all_fixed, n_modes=1))

    def test_locally_inverted_h8_at_vertex_refused(self):
        points = list(self.cube.points)
        # Pull vertex 0 through the element: the Jacobian is negative at
        # that corner while the node ordering is unchanged.
        points[0] = (2.0, 2.0, 2.0)
        moved = MeshH8(points=tuple(points), cells=self.cube.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave"):
            solve_modal_h8(moved, **self.base)

    def test_rigid_modes_refused_for_any_E_and_tol(self):
        for young in (1.0, 1e-170):
            with self.subTest(mode="unconstrained", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_h8(
                        self.cube, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, n_modes=1, tol=1.0)
            with self.subTest(mode="pin", young=young):
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_h8(
                        self.cube, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0,
                        fixed_dofs=[(0, "x"), (0, "y"), (0, "z")],
                        n_modes=1, tol=1.0)
            with self.subTest(mode="translation_only", young=young):
                fixed = [(node, axis)
                         for node in range(len(self.cube.points))
                         for axis in (0, 1)]
                with self.assertRaisesRegex(
                        catory.ModelError, "rigid|mechanism"):
                    solve_modal_h8(
                        self.cube, young_Pa=young, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        n_modes=1, tol=1.0)

    def test_huge_int_10_5000_raises_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "density_kg_m3",
                    "tol", "n_modes", "mass_formulation"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_modal_h8(
                        self.cube, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_h8(
                self.cube, **dict(
                    self.base, fixed_dofs=[(huge, "x")]))
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            solve_modal_h8(
                self.cube, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
        self.assertLess(len(str(caught.exception)), 500)

    def test_near_singular_poisson_and_total_mass_overflow(self):
        for bad_nu in (math.nextafter(0.5, 0.0),
                       math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    solve_modal_h8(
                        self.cube, **dict(self.base, poisson=bad_nu))
        heavy = box_h8(2.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_h8(
                heavy, young_Pa=100e9, poisson=0.25,
                density_kg_m3=1e308, fixed_dofs=clamp_zmin(heavy),
                n_modes=1)
        huge_box = box_h8(1e103, 5e102, 5e102, 2, 1, 1)
        with self.assertRaisesRegex(catory.ModelError, "total_mass_kg"):
            solve_modal_h8(
                huge_box, young_Pa=1.0, poisson=0.25,
                density_kg_m3=1.0, fixed_dofs=clamp_zmin(huge_box),
                n_modes=1)

    def test_subnormal_stiffness_and_dense_dof_limit(self):
        with self.assertRaisesRegex(
                catory.SolveFailed, "stiffness|subnormal"):
            solve_modal_h8(
                self.cube, **dict(self.base, young_Pa=1e-310))
        big = box_h8(1.0, 1.0, 1.0, 4, 4, 3)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_modal_h8(
                big, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")], n_modes=1)

    def test_residual_scaling_does_not_use_half_over_s(self):
        # Both near-max and subnormal matrices must normalise through `s`
        # directly, never through 0.5 / s.
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                ((value,),), ((value,),), (1.0,), 1.0)
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)

    def test_astra_regressions_subnormal_mass_eigenvalue_and_json_ints(self):
        # 1. Subnormal mass (consistent & lumped) must raise SolveFailed.
        for rho in (1e-322, 1e-310):
            for form in ("consistent", "lumped"):
                with self.assertRaises(catory.SolveFailed):
                    solve_modal_h8(
                        self.cube, young_Pa=1e-170, poisson=0.3,
                        density_kg_m3=rho, fixed_dofs=clamp_zmin(self.cube),
                        n_modes=3, tol=1.0, mass_formulation=form)

        # 2. Subnormal lambda = omega^2 (E=1e-170, rho=1e153) must still produce
        #    accurate omega and frequency via direct exponent halving.
        ref = solve_modal_h8(
            self.cube, young_Pa=1.0, poisson=0.3,
            density_kg_m3=1.0, fixed_dofs=clamp_zmin(self.cube),
            n_modes=1)
        scaled = solve_modal_h8(
            self.cube, young_Pa=1e-170, poisson=0.3,
            density_kg_m3=1e153, fixed_dofs=clamp_zmin(self.cube),
            n_modes=1)
        expected_f = ref.modes[0].frequency_hz * (
            math.sqrt(1e-170) / math.sqrt(1e153))
        self.assertTrue(
            math.isclose(scaled.modes[0].frequency_hz, expected_f, rel_tol=1e-12),
            f"{scaled.modes[0].frequency_hz} != {expected_f}")

        # 3. Huge integer counters in result/mode must raise ModelError in to_dict().
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.assertRaises(catory.ModelError):
                dataclasses.replace(ref, **{name: 10**5000}).to_dict()
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(ref.modes[0], mode_index=10**5000).to_dict()


if __name__ == "__main__":
    unittest.main()
