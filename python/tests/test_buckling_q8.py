"""2D Q8 linear buckling: Euler column, algebra, VTU and refusals."""

import dataclasses
from decimal import Decimal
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
from catory.buckling_q8 import (  # noqa: E402
    DENSE_DOF_LIMIT,
    VTK_QUADRATIC_QUAD,
    Q8BucklingMode,
    Q8BucklingResult,
    _mode_residual,
    solve_buckling_q8,
)
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402
from catory.q8 import MeshQ8, Q8Result, q4_to_q8  # noqa: E402


L = 10.0
H = 1.0
T = 0.01
E = 210e9
P_REF = 1000.0
EXACT = math.pi ** 2 * E * (T * H ** 3 / 12.0) / (4.0 * L ** 2)


def clamp_xmin(mesh):
    return [(node, axis) for node, (x, _y) in enumerate(mesh.points)
            if abs(x) <= 1e-12 for axis in ("x", "y")]


def tip_forces(mesh, total, length=L, sign=-1.0):
    """Consistent nodal x forces for a uniform traction on x = length."""
    ys = sorted({y for x, y in mesh.points if abs(x - length) <= 1e-12})
    if len(ys) == 1:
        weights = {ys[0]: 1.0}
    elif len(ys) == 3:
        # Quadratic edge shape functions on [-1, 1].
        weights = {ys[0]: 1.0 / 6.0, ys[1]: 2.0 / 3.0, ys[2]: 1.0 / 6.0}
    else:
        span = ys[-1] - ys[0]
        weights = {}
        for index, y in enumerate(ys):
            if index == 0:
                weight = 0.5 * (ys[1] - ys[0])
            elif index == len(ys) - 1:
                weight = 0.5 * (ys[-1] - ys[-2])
            else:
                weight = 0.5 * (ys[index + 1] - ys[index - 1])
            weights[y] = weight / span
    return {
        (node, "x"): sign * total * weights[y]
        for node, (x, y) in enumerate(mesh.points)
        if abs(x - length) <= 1e-12
    }


class EulerCantileverBucklingQ8(unittest.TestCase):
    """Compressed clamped-free Q8 column against Euler's critical load."""

    def solve(self, nx, ny=1, n_modes=1, plane_strain=False, tol=1e-10):
        mesh = q4_to_q8(rectangle_q4(L, H, nx, ny))
        return mesh, solve_buckling_q8(
            mesh, young_Pa=E, poisson=0.0, thickness_m=T,
            plane_strain=plane_strain, fixed_dofs=clamp_xmin(mesh),
            nodal_forces=tip_forces(mesh, P_REF), n_modes=n_modes,
            tol=tol)

    def test_euler_convergence_and_bending_mode(self):
        coarse_mesh, coarse = self.solve(2, n_modes=2)
        fine_mesh, fine = self.solve(4, n_modes=2)
        self.assertEqual(coarse.n_elements, 2)
        self.assertEqual(fine.n_elements, 4)
        self.assertEqual(coarse.n_nodes, 13)
        self.assertEqual(fine.n_nodes, 23)
        loads = []
        for result in (coarse, fine):
            mode = result.modes[0]
            load = mode.load_factor * P_REF
            loads.append(load)
            self.assertGreater(load, 0.0)
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)
            self.assertEqual(result.n_requested_modes, 2)
            self.assertIsInstance(result.prebuckling, Q8Result)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy))
                    for ux, uy in mode.displacements),
                1.0, places=12)
            self.assertTrue(any(
                abs(value) == 1.0
                for ux, uy in mode.displacements
                for value in (ux, uy)))
            max_ux = max(abs(ux) for ux, _ in mode.displacements)
            max_uy = max(abs(uy) for _, uy in mode.displacements)
            self.assertGreater(max_uy, 5.0 * max_ux)
            self.assertLess(result.modes[0].load_factor,
                            result.modes[1].load_factor)
            # Prebuckling state is a uniform axial shortening.
            expected = -P_REF * L / (E * T * H)
            for (x, _y), (ux, _uy) in zip(
                    fine_mesh.points if result is fine else
                    coarse_mesh.points,
                    result.prebuckling.displacements):
                if abs(x - L) <= 1e-12:
                    self.assertAlmostEqual(ux, expected, delta=1e-9)
        coarse_error = abs(loads[0] / EXACT - 1.0)
        fine_error = abs(loads[1] / EXACT - 1.0)
        self.assertLess(coarse_error, 0.05)
        self.assertLess(fine_error, 0.002)
        self.assertLess(fine_error, 0.2 * coarse_error)

    def test_plane_strain_flag(self):
        mesh, result = self.solve(2, ny=2, plane_strain=True)
        self.assertTrue(result.plane_strain)
        self.assertTrue(result.prebuckling.plane_strain)
        self.assertEqual(result.thickness_m, T)
        self.assertEqual(result.prebuckling.thickness_m, T)
        self.assertGreater(result.modes[0].load_factor, 0.0)
        self.assertLessEqual(result.modes[0].relative_residual, 1e-10)


class BucklingAlgebraQ8(unittest.TestCase):
    """Eigenproperties, invariances, serialisation and VTU export."""

    def setUp(self):
        # L = 4, H = 2 has integer Q8 coordinates for exact 2**52 shifts.
        self.mesh = q4_to_q8(rectangle_q4(4.0, 2.0, 2, 1))
        self.fixed = clamp_xmin(self.mesh)
        self.forces = tip_forces(self.mesh, P_REF, length=4.0)

    def solve(self, mesh=None, n_modes=2, **overrides):
        arguments = dict(
            young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=self.fixed, nodal_forces=self.forces,
            n_modes=n_modes)
        arguments.update(overrides)
        return solve_buckling_q8(
            self.mesh if mesh is None else mesh, **arguments)

    def test_eigen_residuals_orthogonality_and_json(self):
        result = self.solve(n_modes=3)
        self.assertIsInstance(result, Q8BucklingResult)
        self.assertIsInstance(result.modes[0], Q8BucklingMode)
        self.assertEqual(result.n_nodes, 13)
        self.assertEqual(result.n_elements, 2)
        self.assertEqual(result.n_free_dofs, 20)
        self.assertEqual(result.n_requested_modes, 3)
        self.assertEqual(len(result.modes), 3)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 for value in factors))
        for position, mode in enumerate(result.modes, 1):
            self.assertEqual(mode.mode_index, position)
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy))
                    for ux, uy in mode.displacements),
                1.0, places=12)
            self.assertTrue(any(
                abs(value) == 1.0
                for ux, uy in mode.displacements
                for value in (ux, uy)))
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-10)
        payload = result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"modes", "prebuckling", "plane_strain", "thickness_m",
             "n_nodes", "n_elements", "n_free_dofs", "n_requested_modes",
             "max_relative_residual", "max_orthogonality_error"})
        self.assertEqual(
            set(decoded["modes"][0]),
            {"mode_index", "load_factor", "relative_residual",
             "displacements"})
        self.assertEqual(decoded["n_nodes"], result.n_nodes)
        self.assertEqual(decoded["n_elements"], result.n_elements)
        self.assertEqual(decoded["n_free_dofs"], result.n_free_dofs)
        self.assertEqual(decoded["n_requested_modes"], 3)
        self.assertEqual(
            len(decoded["prebuckling"]["displacements"]), result.n_nodes)
        self.assertEqual(
            decoded["prebuckling"]["n_nodes"], result.n_nodes)
        self.assertEqual(
            decoded["prebuckling"]["n_elements"], result.n_elements)
        self.assertEqual(
            len(decoded["modes"][0]["displacements"]), result.n_nodes)
        self.assertEqual(len(decoded["modes"][0]["displacements"][0]), 2)

    def test_load_scaling_invariance(self):
        base = self.solve(n_modes=2)
        alpha = 2.5
        doubled = self.solve(
            n_modes=2,
            nodal_forces=tip_forces(
                self.mesh, alpha * P_REF, length=4.0))
        for first, second in zip(base.modes, doubled.modes):
            relative = abs(
                alpha * second.load_factor - first.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-11)

    def test_translation_invariance_at_2_pow_52(self):
        base = self.solve(n_modes=2)
        shift = float(2 ** 52)
        shifted_mesh = MeshQ8(
            points=tuple((x + shift, y + shift)
                         for x, y in self.mesh.points),
            cells=self.mesh.cells)
        shifted = self.solve(mesh=shifted_mesh, n_modes=2)
        self.assertEqual(
            [mode.load_factor for mode in base.modes],
            [mode.load_factor for mode in shifted.modes])
        self.assertEqual(
            [mode.displacements for mode in base.modes],
            [mode.displacements for mode in shifted.modes])
        self.assertEqual(
            base.prebuckling.displacements,
            shifted.prebuckling.displacements)

    def test_tol_one_preserves_spectral_order(self):
        default = self.solve(n_modes=2)
        loose = self.solve(n_modes=2, tol=1.0)
        factors = [mode.load_factor for mode in loose.modes]
        self.assertEqual(factors, sorted(factors))
        for first, second in zip(default.modes, loose.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_tension_has_no_positive_buckling_mode(self):
        with self.assertRaisesRegex(
                ModelError, "positive buckling modes"):
            self.solve(
                n_modes=1,
                nodal_forces=tip_forces(
                    self.mesh, P_REF, length=4.0, sign=1.0))

    def test_decimal_fixed_displacement_is_refused(self):
        fixed = {dof: 0.0 for dof in self.fixed}
        fixed[self.fixed[0]] = Decimal("1e-500")
        with self.assertRaises(ModelError):
            self.solve(n_modes=1, fixed_dofs=fixed)

    def test_dataclasses_are_frozen_and_exported(self):
        result = self.solve(n_modes=1)
        self.assertIs(catory.Q8BucklingMode, Q8BucklingMode)
        self.assertIs(catory.Q8BucklingResult, Q8BucklingResult)
        self.assertIs(catory.solve_buckling_q8, solve_buckling_q8)
        self.assertIs(catory.MeshQ8, MeshQ8)
        self.assertIs(catory.q4_to_q8, q4_to_q8)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.modes[0].load_factor = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()

    def test_write_vtu_type_23_and_mesh_unchanged(self):
        result = self.solve(n_modes=2)
        points_before = tuple(self.mesh.points)
        cells_before = tuple(self.mesh.cells)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mode.vtu"
            result.write_vtu(self.mesh, path, mode_index=2)
            self.assertEqual(tuple(self.mesh.points), points_before)
            self.assertEqual(tuple(self.mesh.cells), cells_before)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(
                piece.attrib["NumberOfPoints"], str(result.n_nodes))
            self.assertEqual(
                piece.attrib["NumberOfCells"], str(result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_QUADRATIC_QUAD)] * result.n_elements)
            self.assertEqual(VTK_QUADRATIC_QUAD, 23)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(8 * (i + 1)) for i in range(result.n_elements)])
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
                fields["load_factor"],
                result.modes[1].load_factor, places=12)
            self.assertAlmostEqual(
                fields["relative_residual"],
                result.modes[1].relative_residual, places=12)
            point_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./PointData/DataArray")}
            self.assertIn("mode_displacement_m", point_arrays)
            displacement = point_arrays["mode_displacement_m"]
            self.assertEqual(
                displacement.attrib["NumberOfComponents"], "3")
            rows = displacement.text.strip().splitlines()
            self.assertEqual(len(rows), result.n_nodes)
            for bad_index in (0, 3, True, 1.5):
                with self.subTest(mode_index=bad_index):
                    with self.assertRaises(ModelError):
                        result.write_vtu(
                            self.mesh, path, mode_index=bad_index)
            with self.assertRaises(ModelError):
                result.write_vtu(catory.rectangle(1.0, 1.0, 2, 1), path)
            with self.assertRaises(ModelError):
                result.write_vtu(
                    q4_to_q8(rectangle_q4(5.0, 2.0, 1, 1)), path)
            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, b"bytes.vtu")
            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, 123)

    def test_write_vtu_refuses_links_fifo_directory_and_controls(self):
        result = self.solve(n_modes=1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                result.write_vtu(self.mesh, link)
            self.assertEqual(
                real_file.read_text(encoding="utf-8"), "do not touch")
            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                result.write_vtu(self.mesh, linked_dir / "mode.vtu")
            self.assertEqual(list(real_dir.iterdir()), [])

            fifo = root / "pipe.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, fifo)

            subdir = root / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, subdir)

            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, root / "bad\x01name.vtu")
            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, root / "bad\x7fname.vtu")

            with self.assertRaises(ModelError):
                result.write_vtu(self.mesh, root / "missing" / "out.vtu")

            # Atomic replacement preserves hard-link aliases.
            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            result.write_vtu(self.mesh, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))
            self.assertEqual(
                {path.name for path in root.iterdir()} - {
                    "keep.txt", "out.vtu", "real", "linked", "pipe.vtu",
                    "dir.vtu"},
                {"target.vtu", "alias.vtu"})
        with self.assertRaisesRegex(ModelError, "heavy lock"):
            result.write_vtu(self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaisesRegex(ModelError, "heavy lock"):
            result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"))
        with tempfile.TemporaryDirectory() as tmpdir:
            lock = Path(tmpdir) / "fake.lock"
            with patch("catory.buckling_q8._HEAVY_LOCK", lock):
                with self.assertRaisesRegex(ModelError, "heavy lock"):
                    result.write_vtu(self.mesh, "/" + str(lock))
                self.assertFalse(lock.exists())


class BucklingRefusalsQ8(unittest.TestCase):
    """Eager ModelError validation of every public input."""

    def setUp(self):
        self.mesh = q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1))
        self.fixed = clamp_xmin(self.mesh)
        ys = sorted({y for x, y in self.mesh.points
                     if abs(x - 1.0) <= 1e-12})
        self.forces = {
            (node, "x"): -1000.0 * (1.0 / len(ys))
            for node, (x, _y) in enumerate(self.mesh.points)
            if abs(x - 1.0) <= 1e-12
        }

    def solve(self, mesh=None, **overrides):
        arguments = dict(
            young_Pa=E, poisson=0.0, thickness_m=T,
            fixed_dofs=self.fixed, nodal_forces=self.forces, n_modes=2)
        arguments.update(overrides)
        return solve_buckling_q8(
            self.mesh if mesh is None else mesh, **arguments)

    def test_invalid_mesh_and_material(self):
        with self.assertRaises(ModelError):
            self.solve(mesh="not a mesh")
        with self.assertRaises(ModelError):
            self.solve(mesh=catory.rectangle(1.0, 1.0, 2, 1))
        duplicate = MeshQ8(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 6),))
        with self.assertRaisesRegex(ModelError, "duplicate"):
            self.solve(mesh=duplicate)
        empty = MeshQ8(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(ModelError, "element"):
            self.solve(mesh=empty)
        clockwise = MeshQ8(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0),
                    (0.0, 0.5), (0.5, 1.0), (1.0, 0.5), (0.5, 0.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_buckling_q8(
                clockwise, young_Pa=1.0, poisson=0.3,
                fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces={(1, "x"): -1.0}, n_modes=1)
        invalid = (
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", 10 ** 5000), ("young_Pa", True),
            ("young_Pa", "100"), ("young_Pa", -10 ** 5000),
            ("thickness_m", 0.0), ("thickness_m", -1.0),
            ("thickness_m", float("inf")), ("thickness_m", False),
            ("thickness_m", 10 ** 5000),
            ("poisson", -1.0), ("poisson", 2.0),
            ("poisson", math.nextafter(-1.0, 0.0)),
            ("poisson", float("nan")), ("poisson", float("inf")),
            ("poisson", True), ("poisson", 10 ** 5000),
            ("tol", 0.0), ("tol", -1.0), ("tol", 1.5),
            ("tol", float("nan")), ("tol", float("inf")),
            ("tol", True), ("tol", 10 ** 5000),
            ("max_sweeps", 0), ("max_sweeps", -1), ("max_sweeps", True),
            ("max_sweeps", 1.5), ("max_sweeps", 10 ** 5000),
            ("max_sweeps", 100001),
            ("plane_strain", 0), ("plane_strain", 1),
            ("plane_strain", "yes"),
        )
        for position, (key, value) in enumerate(invalid):
            with self.subTest(case=position, key=key):
                with self.assertRaises(ModelError) as caught:
                    self.solve(**{key: value})
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaisesRegex(ModelError, "singular"):
            self.solve(plane_strain=True, poisson=math.nextafter(0.5, 0.0))
        with self.assertRaisesRegex(ModelError, "singular"):
            self.solve(plane_strain=False, poisson=math.nextafter(1.0, 0.0))

    def test_invalid_mode_count_and_dof_limit(self):
        for position, value in enumerate(
                (True, 0, -1, 2.0, "2", 10 ** 5000)):
            with self.subTest(case=position):
                with self.assertRaises(ModelError) as caught:
                    self.solve(n_modes=value)
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaisesRegex(ModelError, "free DOFs"):
            self.solve(n_modes=100)
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in ("x", "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            self.solve(fixed_dofs=all_fixed)
        large = q4_to_q8(rectangle_q4(1.0, 1.0, 10, 10))
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_buckling_q8(
                large, young_Pa=E, poisson=0.0, thickness_m=T,
                fixed_dofs=[(0, "x")],
                nodal_forces={(len(large.points) - 1, "x"): -1.0},
                n_modes=1)
        self.assertEqual(DENSE_DOF_LIMIT, 240)

    def test_invalid_supports_and_forces(self):
        huge = 10 ** 5000
        bad_fixed = (
            {(0, "x"): 1e-9},
            {(0, "x"): True},
            {(0, "x"): float("nan")},
            {(0, "x"): huge},
            {(0, "x"): Decimal("1e-500")},
            "xy",
            [(0, "x", 0)],
            [(0, "z")],
            [(0, 2)],
            [(True, "x")],
            [(huge, "x")],
            [(0, huge)],
            [(0, True)],
            [(99, "x")],
        )
        for position, fixed_dofs in enumerate(bad_fixed):
            with self.subTest(case=position):
                with self.assertRaises(ModelError) as caught:
                    self.solve(fixed_dofs=fixed_dofs)
                self.assertLess(len(str(caught.exception)), 500)
        bad_forces = (
            None,
            {},
            {(0, "x"): 0.0},
            {(0, "x"): 0.0, (1, "y"): 0.0},
            "not a mapping",
            [(0, "x", -1.0)],
            {(0, "z"): -1.0},
            {(True, "x"): -1.0},
            {(2, "x"): float("nan")},
            {(2, "x"): float("inf")},
            {(2, "x"): huge},
            {(2, "x"): True},
            {(2, "x"): 1e308, (2, 0): 1e308},
            {(huge, "x"): -1.0},
        )
        for position, nodal_forces in enumerate(bad_forces):
            with self.subTest(case=position):
                with self.assertRaises(ModelError) as caught:
                    self.solve(nodal_forces=nodal_forces)
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaisesRegex(ModelError, "free degrees"):
            self.solve(nodal_forces={(0, "x"): 1.0})
        locally_inverted = MeshQ8(
            points=((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
                    (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            cells=(tuple(range(8)),))
        with self.assertRaisesRegex(ModelError, "Jacobian|inverted|degenerate"):
            solve_buckling_q8(
                locally_inverted, young_Pa=1000.0, poisson=0.3,
                fixed_dofs=[(i, a) for i in (0, 3, 7) for a in ("x", "y")],
                nodal_forces={(5, "x"): -1.0}, n_modes=1)

    def test_mechanism_is_refused_for_any_young_and_tol(self):
        all_y = [(node, "y") for node in range(len(self.mesh.points))]
        for young in (1.0, 1e-170):
            for fixed_dofs in (
                    (), [(0, "x"), (0, "y")], all_y):
                with self.subTest(young=young, fixed_dofs=fixed_dofs):
                    with self.assertRaisesRegex(
                            ModelError, "rigid|mechanism"):
                        self.solve(
                            fixed_dofs=fixed_dofs,
                            young_Pa=young, n_modes=1, tol=1.0)
        hinge = q4_to_q8(MeshQ4(
            points=(
                (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                (2.0, 1.0), (2.0, 2.0), (1.0, 2.0),
            ),
            cells=((0, 1, 2, 3), (2, 4, 5, 6))))
        hinge_forces = {(node, "x"): -100.0
                        for node, (x, _y) in enumerate(hinge.points)
                        if abs(x - 2.0) <= 1e-12}
        with self.assertRaisesRegex(
                ModelError, "mechanism|positive definite|semi-definite"):
            solve_buckling_q8(
                hinge, young_Pa=E, poisson=0.3, thickness_m=T,
                fixed_dofs=clamp_xmin(hinge),
                nodal_forces=hinge_forces, n_modes=1)
        # A stable very soft cantilever still solves accurately.
        soft = solve_buckling_q8(
            self.mesh, young_Pa=1e-170, poisson=0.0, thickness_m=T,
            fixed_dofs=self.fixed,
            nodal_forces={key: value * 1e-170
                          for key, value in self.forces.items()},
            n_modes=1, tol=1.0)
        self.assertGreater(soft.modes[0].load_factor, 0.0)
        self.assertLessEqual(soft.modes[0].relative_residual, 1e-10)

    def test_subnormal_matrices_and_residual_scaling(self):
        # Subnormal stiffness matrix K_ff.
        with self.assertRaisesRegex(SolveFailed, "stiffness|subnormal"):
            solve_buckling_q8(
                self.mesh, young_Pa=1e-310, poisson=0.3, thickness_m=T,
                fixed_dofs=self.fixed,
                nodal_forces={key: value * 1e-300
                              for key, value in self.forces.items()},
                n_modes=1)
        # Subnormal geometric stiffness K_g_ff: huge elements and tiny load.
        side = 1e100
        huge = q4_to_q8(rectangle_q4(side, side, 1, 1))
        huge_forces = {(1, "x"): -5e-308, (2, "x"): -5e-308}
        with self.assertRaisesRegex(
                SolveFailed, "geometric|subnormal"):
            solve_buckling_q8(
                huge, young_Pa=1.0, poisson=0.3, thickness_m=1.0,
                fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
                nodal_forces=huge_forces, n_modes=1)
        # Residual scaling must not use 0.5 / s for near-max or subnormal
        # magnitudes.
        res = _mode_residual([1.0], 1.0, [[8.9e307]], [[-9.2e307]])
        self.assertAlmostEqual(res, 0.3 / 18.1, delta=1e-12)
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                [1.0], 1.0, [[value]], [[-value]])
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)

    def test_json_validation_and_nested_giant_counters(self):
        base = self.solve(n_modes=1)
        huge = 10 ** 5000
        for field_name in (
                "n_nodes", "n_elements", "n_free_dofs",
                "n_requested_modes"):
            with self.subTest(field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        base, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(ModelError):
            dataclasses.replace(
                base.modes[0], mode_index=huge).to_dict()
        for field_name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.subTest(prebuckling=field_name):
                bad_static = dataclasses.replace(
                    base.prebuckling, **{field_name: huge})
                with self.assertRaises(ModelError) as caught:
                    bad_static.to_dict()
                self.assertLess(len(str(caught.exception)), 300)
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        base, prebuckling=bad_static).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        # Non-finite values and malformed modes are refused by to_dict().
        for bad in (
                dataclasses.replace(base, max_relative_residual=math.nan),
                dataclasses.replace(
                    base, max_orthogonality_error=math.inf),
                dataclasses.replace(base, thickness_m=0.0),
                dataclasses.replace(base, plane_strain=1),
                dataclasses.replace(base, modes=()),
                dataclasses.replace(base, prebuckling=object())):
            with self.assertRaises(ModelError):
                bad.to_dict()
        for bad_mode in (
                dataclasses.replace(
                    base.modes[0], load_factor=math.nan),
                dataclasses.replace(
                    base.modes[0], load_factor=0.0),
                dataclasses.replace(
                    base.modes[0], relative_residual=-1.0),
                dataclasses.replace(
                    base.modes[0], mode_index=0),
                dataclasses.replace(
                    base.modes[0],
                    displacements=((math.nan, 0.0),) * base.n_nodes)):
            with self.assertRaises(ModelError):
                bad_mode.to_dict()

    def test_astra_regressions_subnormal_E_double_slash_and_pre_cholesky(self):
        m = q4_to_q8(rectangle_q4(1.0, 1.0, 1, 1))
        fixed = [(i, a) for i in range(len(m.points))
                 for a in ("x", "y") if (i, a) != (1, "x")]

        # 1. Subnormal E compensated by large thickness preserves exact lambda.
        r_ref = solve_buckling_q8(
            m, young_Pa=2.0 ** -974, poisson=0.0, thickness_m=1.0,
            fixed_dofs=fixed, nodal_forces={(1, "x"): -(2.0 ** -974)},
            n_modes=1)
        r_sub = solve_buckling_q8(
            m, young_Pa=math.ulp(0.0), poisson=0.0,
            thickness_m=2.0 ** 100, fixed_dofs=fixed,
            nodal_forces={(1, "x"): -(math.ulp(0.0) * (2.0 ** 100))},
            n_modes=1)
        self.assertAlmostEqual(
            r_sub.modes[0].load_factor, r_ref.modes[0].load_factor,
            places=12)
        self.assertAlmostEqual(
            r_sub.prebuckling.displacements[1][0],
            r_ref.prebuckling.displacements[1][0],
            places=12)

        # 2. Leading "//" must not bypass the heavy lock guard.
        with tempfile.TemporaryDirectory() as tmpdir:
            lock = Path(tmpdir) / "fake.lock"
            with patch("catory.buckling_q8._HEAVY_LOCK", lock):
                with self.assertRaisesRegex(ModelError, "heavy lock"):
                    r_ref.write_vtu(m, "/" + str(lock))
                self.assertFalse(lock.exists())

        # 3. Subnormal K must raise SolveFailed before any Cholesky call.
        import catory.buckling_q8 as bq8
        import catory.q8 as q8_mod

        calls = []
        orig_cholesky = q8_mod._cholesky

        def spy_cholesky(*args, **kwargs):
            calls.append(1)
            return orig_cholesky(*args, **kwargs)

        with patch.object(q8_mod, "_cholesky", side_effect=spy_cholesky):
            with self.assertRaises(SolveFailed):
                solve_buckling_q8(
                    m, young_Pa=1e-310, poisson=0.0, thickness_m=1.0,
                    fixed_dofs=fixed, nodal_forces={(1, "x"): -1e-300},
                    n_modes=1)
        self.assertEqual(calls, [])

        # 4. Off-diagonal K entry underflow after normalisation is refused
        #    before any prebuckling or Cholesky call.
        orig_stiff = bq8._element_stiffness

        def injected(*args, **kwargs):
            ke = orig_stiff(*args, **kwargs)
            ke[2][5] = 1e-310
            ke[5][2] = 1e-310
            return ke

        solve_calls = []

        def forbidden_solve(*args, **kwargs):
            solve_calls.append(1)
            raise AssertionError("prebuckling must not run")

        cell = m.cells[0]
        free_a = (cell[1], "x")
        free_b = (cell[2], "y")
        with patch.object(bq8, "_element_stiffness", side_effect=injected):
            with patch.object(bq8, "solve_q8", side_effect=forbidden_solve):
                with self.assertRaises(SolveFailed):
                    solve_buckling_q8(
                        m, young_Pa=1.0, poisson=0.3, thickness_m=1.0,
                        fixed_dofs=[(i, a) for i in range(len(m.points))
                                    for a in ("x", "y")
                                    if (i, a) not in (free_a, free_b)],
                        nodal_forces={free_a: -1.0}, n_modes=1)
        self.assertEqual(solve_calls, [])


if __name__ == "__main__":
    unittest.main()
