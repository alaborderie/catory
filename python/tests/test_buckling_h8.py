"""3D H8 linear buckling: Euler columns, JSON/VTU and Astra refusals."""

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
from catory.buckling_h8 import (DENSE_DOF_LIMIT, H8BucklingMode,  # noqa: E402
                                 H8BucklingResult, VTK_HEXAHEDRON,
                                 _mode_residual, solve_buckling_h8)
from catory.h8 import H8Result, MeshH8, box_h8  # noqa: E402


E = 1e9
B = 2.0
H = 1.0
L = 4.0
P_REF = 1e5
I_WEAK = B * H ** 3 / 12.0
EXACT = math.pi ** 2 * E * I_WEAK / (4.0 * L ** 2)


def clamp_zmin(mesh):
    return [(node, axis) for node, (_x, _y, z) in enumerate(mesh.points)
            if abs(z) <= 1e-12 for axis in range(3)]


def tip_forces(mesh, total=P_REF, length=L, sign=-1.0):
    top = [node for node, (_x, _y, z) in enumerate(mesh.points)
           if abs(z - length) <= 1e-12]
    return {(node, "z"): sign * total / len(top) for node in top}


def column_mesh(nz=3):
    return box_h8(B, H, L, 1, 1, nz)


def cube_setup():
    mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
    fixed = clamp_zmin(mesh)
    forces = tip_forces(mesh, total=1000.0, length=1.0)
    return mesh, fixed, forces


class EulerColumnH8(unittest.TestCase):
    def solve_column(self, nz=3, n_modes=3, **overrides):
        mesh = column_mesh(nz)
        options = dict(
            young_Pa=E, poisson=0.0, fixed_dofs=clamp_zmin(mesh),
            nodal_forces=tip_forces(mesh), n_modes=n_modes)
        options.update(overrides)
        return mesh, solve_buckling_h8(mesh, **options)

    def test_euler_convergence_and_weak_axis_mode(self):
        coarse_mesh, coarse = self.solve_column(nz=4, n_modes=2)
        fine_mesh, fine = self.solve_column(nz=8, n_modes=2)
        self.assertEqual(coarse.n_elements, len(coarse_mesh.cells))
        self.assertEqual(fine.n_elements, len(fine_mesh.cells))
        for result in (coarse, fine):
            self.assertIsInstance(result.prebuckling, H8Result)
            self.assertEqual(result.n_nodes, len(result.prebuckling.displacements))
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)
            mode = result.modes[0]
            self.assertEqual(mode.mode_index, 1)
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertAlmostEqual(
                max(max(abs(ux), abs(uy), abs(uz))
                    for ux, uy, uz in mode.displacements),
                1.0, places=12)
            self.assertTrue(any(
                abs(value) == 1.0
                for row in mode.displacements for value in row))
            max_ux = max(abs(ux) for ux, _uy, _uz in mode.displacements)
            max_uy = max(abs(uy) for _ux, uy, _uz in mode.displacements)
            max_uz = max(abs(uz) for _ux, _uy, uz in mode.displacements)
            # Weak-axis bending deflects along y (b > h).
            self.assertGreater(max_uy, 3.0 * max(max_ux, max_uz))
            for other in result.modes[1:]:
                self.assertGreaterEqual(
                    other.load_factor, mode.load_factor)
        coarse_load = coarse.modes[0].load_factor * P_REF
        fine_load = fine.modes[0].load_factor * P_REF
        self.assertGreater(fine_load, EXACT)
        self.assertLess(fine_load, coarse_load)
        coarse_error = coarse_load / EXACT - 1.0
        fine_error = fine_load / EXACT - 1.0
        self.assertGreater(coarse_error, 0.0)
        self.assertLess(fine_error, 0.25 * coarse_error)
        self.assertLess(fine_error, 0.12)

    def test_load_scaling_invariance(self):
        mesh = column_mesh(3)
        fixed = clamp_zmin(mesh)
        forces = tip_forces(mesh)
        base = solve_buckling_h8(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=3)
        alpha = 2.5
        scaled_forces = {
            key: alpha * value for key, value in forces.items()}
        scaled = solve_buckling_h8(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=scaled_forces, n_modes=3)
        for first, second in zip(base.modes, scaled.modes):
            expected = first.load_factor / alpha
            self.assertLess(
                abs(second.load_factor - expected) / expected, 1e-12)

    def test_translation_invariance_at_2_pow_52(self):
        # Coordinates are integers so adding 2**52 is exact in f64.
        mesh = column_mesh(4)
        fixed = clamp_zmin(mesh)
        forces = tip_forces(mesh)
        base = solve_buckling_h8(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=3)
        shift = float(2 ** 52)
        shifted_mesh = MeshH8(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in mesh.points),
            cells=mesh.cells)
        shifted = solve_buckling_h8(
            shifted_mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=3)
        for first, second in zip(base.modes, shifted.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-12)
            for row_a, row_b in zip(
                    first.displacements, second.displacements):
                for value_a, value_b in zip(row_a, row_b):
                    self.assertAlmostEqual(value_a, value_b, places=12)
        for row_a, row_b in zip(
                base.prebuckling.displacements,
                shifted.prebuckling.displacements):
            for value_a, value_b in zip(row_a, row_b):
                self.assertAlmostEqual(value_a, value_b, places=12)

    def test_tol_one_preserves_modes(self):
        mesh = column_mesh(3)
        fixed = clamp_zmin(mesh)
        forces = tip_forces(mesh)
        base = solve_buckling_h8(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=3)
        loose = solve_buckling_h8(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=3, tol=1.0)
        self.assertEqual(len(loose.modes), 3)
        for first, second in zip(base.modes, loose.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_pure_tension_is_refused(self):
        mesh = column_mesh(2)
        with self.assertRaisesRegex(catory.ModelError, "positive"):
            solve_buckling_h8(
                mesh, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(mesh),
                nodal_forces=tip_forces(mesh, sign=1.0),
                n_modes=1)


class HardeningH8(unittest.TestCase):
    def test_subnormal_K_and_Kg_and_extreme_dynamics(self):
        mesh, fixed, forces = cube_setup()
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_h8(
                mesh, young_Pa=1e-310, poisson=0.0,
                fixed_dofs=fixed, nodal_forces=forces, n_modes=1)
        with self.assertRaisesRegex(
                catory.SolveFailed, "geometric|subnormal"):
            solve_buckling_h8(
                mesh, young_Pa=1e-300, poisson=0.0,
                fixed_dofs=fixed,
                nodal_forces=tip_forces(mesh, total=1e-310, length=1.0),
                n_modes=1)
        # Dynamic range overflowing the load factor must be a SolveFailed.
        with self.assertRaisesRegex(catory.SolveFailed, "load factor|residual"):
            solve_buckling_h8(
                mesh, young_Pa=1e300, poisson=0.0,
                fixed_dofs=fixed,
                nodal_forces=tip_forces(mesh, total=1e-10, length=1.0),
                n_modes=1)

    def test_residual_scaling_never_uses_half_over_s(self):
        for value in (1e308, 1e-310):
            residual = _mode_residual(
                (1.0,), 1.0, ((value,),), ((-value,),))
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)
        near = _mode_residual(
            (1.0,), 1.0, ((8.9e307,),), ((-9.2e307,),))
        self.assertAlmostEqual(near, 0.3 / 18.1, delta=1e-12)

    def test_3d_mechanisms_refused_for_any_E_and_tol(self):
        mesh, _fixed, forces = cube_setup()
        cases = (
            (),
            ((0, "x"), (0, "y"), (0, "z")),
            tuple((node, axis)
                  for node in range(len(mesh.points))
                  for axis in ("x", "y")),
        )
        for young in (1.0, 1e-170):
            for case_index, fixed in enumerate(cases):
                with self.subTest(young=young, case=case_index):
                    with self.assertRaisesRegex(
                            catory.ModelError, "rigid|mechanism"):
                        solve_buckling_h8(
                            mesh, young_Pa=young, poisson=0.3,
                            fixed_dofs=fixed, nodal_forces=forces,
                            n_modes=1, tol=1.0)

    def test_dense_dof_limit_240(self):
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        large = box_h8(1.0, 1.0, 1.0, 1, 1, 21)
        self.assertGreater(3 * len(large.points) - 12, 240)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_buckling_h8(
                large, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(large),
                nodal_forces=tip_forces(large, length=1.0), n_modes=1)
        mesh, fixed, forces = cube_setup()
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_buckling_h8(
                mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
                nodal_forces=forces, n_modes=13)


class JsonAndVtuH8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh, cls.fixed, cls.forces = cube_setup()
        cls.result = solve_buckling_h8(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            fixed_dofs=cls.fixed, nodal_forces=cls.forces, n_modes=2)

    def test_exports_frozen_and_strict_json(self):
        result = self.result
        self.assertIsInstance(result, H8BucklingResult)
        self.assertIsInstance(result.modes[0], H8BucklingMode)
        self.assertIs(catory.H8BucklingMode, H8BucklingMode)
        self.assertIs(catory.H8BucklingResult, H8BucklingResult)
        self.assertIs(catory.solve_buckling_h8, solve_buckling_h8)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.modes[0].load_factor = 0.0
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "modes", "prebuckling", "n_nodes", "n_elements",
            "n_free_dofs", "n_requested_modes", "max_relative_residual",
            "max_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "load_factor", "relative_residual",
            "displacements",
        })
        self.assertEqual(set(payload["prebuckling"]), {
            "displacements", "reactions", "element_stresses_Pa",
            "n_nodes", "n_elements", "n_free_dofs", "relative_residual",
            "sum_fx_N", "sum_fy_N", "sum_fz_N", "sum_mx_Nm",
            "sum_my_Nm", "sum_mz_Nm",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        self.assertEqual(payload["n_requested_modes"], 2)
        self.assertEqual(len(payload["modes"]), 2)

    def test_forged_nan_and_giant_counter_refused(self):
        result = self.result
        bad_mode = dataclasses.replace(
            result.modes[0], load_factor=float("nan"))
        with self.assertRaises(catory.ModelError):
            bad_mode.to_dict()
        bad_result = dataclasses.replace(
            result, modes=(bad_mode,), n_requested_modes=1)
        with self.assertRaises(catory.ModelError):
            bad_result.to_dict()
        bad_displacements = dataclasses.replace(
            result.modes[0], displacements=((math.inf, 0.0, 0.0),))
        with self.assertRaises(catory.ModelError):
            dataclasses.replace(
                result, modes=(bad_displacements,), n_requested_modes=1
            ).to_dict()
        huge = 10 ** 5000
        for name in ("n_nodes", "n_elements", "n_free_dofs",
                     "n_requested_modes"):
            with self.subTest(counter=name):
                with self.assertRaises(catory.ModelError) as caught:
                    dataclasses.replace(result, **{name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(catory.ModelError) as caught:
            dataclasses.replace(
                result.modes[0], mode_index=huge).to_dict()
        self.assertLess(len(str(caught.exception)), 500)
        # Nested counters inside prebuckling are capped too.
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.subTest(prebuckling_counter=name):
                bad_static = dataclasses.replace(
                    result.prebuckling, **{name: huge})
                bad_nested = dataclasses.replace(
                    result, prebuckling=bad_static)
                with self.assertRaises(catory.ModelError) as caught:
                    bad_nested.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

    def test_write_vtu_type_12_atomic_and_refusals(self):
        result = self.result
        mesh = self.mesh
        points_before = tuple(mesh.points)
        cells_before = tuple(mesh.cells)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "mode.vtu"
            target.write_bytes(b"old")
            alias = root / "alias.vtu"
            os.link(target, alias)
            result.write_vtu(mesh, target, mode_index=2)
            # Atomic replace preserves hardlink aliases.
            self.assertEqual(target.read_bytes()[:5], b"<?xml")
            self.assertEqual(alias.read_bytes(), b"old")
            self.assertEqual(tuple(mesh.points), points_before)
            self.assertEqual(tuple(mesh.cells), cells_before)

            xml_root = ET.parse(target).getroot()
            self.assertEqual(xml_root.tag, "VTKFile")
            piece = xml_root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"],
                             str(result.n_nodes))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_HEXAHEDRON)] * result.n_elements)
            self.assertEqual(VTK_HEXAHEDRON, 12)
            fields = {
                node.attrib["Name"]: float(node.text)
                for node in xml_root.findall(
                    "./UnstructuredGrid/FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["load_factor"],
                result.modes[1].load_factor)
            point_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./PointData/DataArray")}
            self.assertIn("mode_displacement_m", point_arrays)
            for bad_index in (0, 3, True, 1.5):
                with self.subTest(mode_index=bad_index):
                    with self.assertRaises(catory.ModelError):
                        result.write_vtu(mesh, target, mode_index=bad_index)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(box_h8(2.0, 1.0, 1.0, 2, 1, 1), target)
            with self.assertRaises(catory.ModelError):
                result.write_vtu("not a mesh", target)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, root / "bad\x01.vtu")
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, root / "missing" / "out.vtu")
            fifo = root / "fifo.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, fifo)
            subdir = root / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(catory.ModelError):
                result.write_vtu(mesh, subdir)
            real = root / "real.vtu"
            real.write_text("keep", encoding="utf-8")
            link = root / "link.vtu"
            link.symlink_to(real)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(mesh, link)
            self.assertEqual(real.read_text(encoding="utf-8"), "keep")
            real_dir = root / "realdir"
            real_dir.mkdir()
            linked_dir = root / "linkeddir"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(mesh, linked_dir / "mode.vtu")
            self.assertEqual(list(real_dir.iterdir()), [])
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            result.write_vtu(mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            result.write_vtu(
                mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"))


class RefusalsH8(unittest.TestCase):
    def setUp(self):
        self.mesh, self.fixed, self.forces = cube_setup()
        self.base = dict(
            young_Pa=200e9, poisson=0.3, fixed_dofs=self.fixed,
            nodal_forces=self.forces, n_modes=1)

    def solve(self, mesh=None, **overrides):
        options = dict(self.base)
        options.update(overrides)
        return solve_buckling_h8(
            self.mesh if mesh is None else mesh, **options)

    def test_invalid_parameters_with_huge_integers(self):
        huge = 10 ** 5000
        cases = (
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"), ("young_Pa", huge),
            ("poisson", -1.0), ("poisson", 0.5), ("poisson", 2.0),
            ("poisson", math.nextafter(0.5, 0.0)),
            ("poisson", math.nextafter(-1.0, 0.0)),
            ("poisson", float("nan")), ("poisson", True),
            ("poisson", huge),
            ("tol", 0.0), ("tol", -1.0), ("tol", 1.5),
            ("tol", float("nan")), ("tol", float("inf")),
            ("tol", True), ("tol", huge),
            ("n_modes", True), ("n_modes", 0), ("n_modes", -1),
            ("n_modes", 2.0), ("n_modes", "2"), ("n_modes", huge),
            ("max_sweeps", True), ("max_sweeps", 0),
            ("max_sweeps", -1), ("max_sweeps", 2.0),
            ("max_sweeps", huge),
        )
        for position, (name, value) in enumerate(cases):
            with self.subTest(name=name, case=position):
                with self.assertRaises(catory.ModelError) as caught:
                    self.solve(**{name: value})
                self.assertLess(len(str(caught.exception)), 500)

    def test_invalid_mesh_and_supports_and_forces(self):
        with self.assertRaises(catory.ModelError):
            self.solve(mesh="mesh")
        with self.assertRaises(catory.ModelError):
            self.solve(mesh=catory.rectangle(1.0, 1.0, 2, 1))
        duplicate = MeshH8(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 6),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            self.solve(mesh=duplicate)
        empty = MeshH8(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            self.solve(mesh=empty)
        inverted_points = list(self.mesh.points)
        inverted_points[0] = (2.0, 2.0, 2.0)
        inverted = MeshH8(
            points=tuple(inverted_points), cells=self.mesh.cells)
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted|concave"):
            self.solve(mesh=inverted)
        huge = 10 ** 5000
        bad_fixed = (
            {(0, "x"): 1e-9}, {(0, "x"): True},
            {(0, "x"): float("nan")}, {(0, "x"): huge},
            "xyz", [(0, "x", 0)], [(0, "w")], [(0, 3)],
            [(True, "x")], [(huge, "x")], [(0, huge)],
            [(0, True)], [(99, "x")],
        )
        for position, fixed_dofs in enumerate(bad_fixed):
            with self.subTest(fixed_case=position):
                with self.assertRaises(catory.ModelError) as caught:
                    self.solve(fixed_dofs=fixed_dofs)
                self.assertLess(len(str(caught.exception)), 500)
        bad_forces = (
            None, {}, {(0, "z"): 0.0}, "bad",
            [(0, "z", -1.0)], {(0, "w"): -1.0},
            {(0, "z"): float("nan")}, {(0, "z"): float("inf")},
            {(0, "z"): True}, {(0, "z"): huge},
            {(True, "z"): -1.0}, {(99, "z"): -1.0},
            {(4, "z"): 1e308, (4, 2): 1e308},
        )
        for position, forces in enumerate(bad_forces):
            with self.subTest(force_case=position):
                with self.assertRaises(catory.ModelError) as caught:
                    self.solve(nodal_forces=forces)
                self.assertLess(len(str(caught.exception)), 500)
        # Force applied only on fixed DOFs leaves the free load zero.
        with self.assertRaisesRegex(catory.ModelError, "load"):
            self.solve(nodal_forces={(0, "z"): -1.0})
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in (0, 1, 2)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            self.solve(fixed_dofs=all_fixed)

    def test_astra_regressions_diagonal_underflow_and_double_slash_lock(self):
        from unittest.mock import patch

        m, f, p = cube_setup()
        # 1 & 2. Both Kg_scaled (1e200 vs 1e-200) and K_scaled (1e-200 vs 1e200)
        #    diagonal underflow to zero must raise SolveFailed before Cholesky.
        for s, t, a, b in (
            (1.0, 1.0, 1e200, 1e-200),
            (1e-200, 1e200, 1.0, 1.0),
        ):
            mesh = MeshH8(
                points=(
                    tuple((s * x, s * y, s * z) for x, y, z in m.points)
                    + tuple(((x + 2.0) * t, y * t, z * t)
                            for x, y, z in m.points)
                ),
                cells=m.cells + tuple(
                    tuple(i + 8 for i in c) for c in m.cells),
            )
            with self.assertRaises(catory.SolveFailed):
                solve_buckling_h8(
                    mesh, young_Pa=1.0, poisson=0.0, n_modes=1,
                    fixed_dofs=f + [(i + 8, j) for i, j in f],
                    nodal_forces={(i + k, j): -v for i, j in p
                                  for k, v in ((0, a), (8, b))},
                )

        # 3. Leading "//" must not bypass the heavy lock guard.
        res = solve_buckling_h8(
            m, young_Pa=1e9, poisson=0.0, fixed_dofs=f,
            nodal_forces=p, n_modes=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            lock = Path(tmpdir) / "lock"
            with patch("catory.buckling_h8._HEAVY_LOCK", lock):
                with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
                    res.write_vtu(m, "/" + str(lock))
                self.assertFalse(lock.exists())


if __name__ == "__main__":
    unittest.main()
