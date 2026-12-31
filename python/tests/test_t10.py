"""Tests for the pure-Python 3D quadratic T10 solver."""

import dataclasses
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import t10  # noqa: E402


EDGE_PAIRS = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def _boundary_nodes(mesh, bounds):
    boundary = []
    interior = []
    for index, point in enumerate(mesh.points):
        on_boundary = any(
            abs(value - low) <= 1.0e-12 or abs(value - high) <= 1.0e-12
            for value, (low, high) in zip(point, bounds)
        )
        (boundary if on_boundary else interior).append(index)
    return boundary, interior


def _pure_moment_loads(t4_mesh, t10_mesh, moment, inertia, z_center):
    """Consistent nodal forces for sigma_xx = M (z - zc) / I on x = xmax."""
    xmax = max(point[0] for point in t4_mesh.points)
    edge_mid = {}
    for cell in t10_mesh.cells:
        corners = cell[:4]
        for offset, (i, j) in enumerate(EDGE_PAIRS):
            a, b = corners[i], corners[j]
            edge_mid[tuple(sorted((a, b)))] = cell[4 + offset]
    # Interior 7-point Dunavant rule (degree 5) on each quadratic face.
    rule = (
        ((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 0.225),
        ((0.059715871789770, 0.470142064105115, 0.470142064105115),
         0.132394152788506),
        ((0.470142064105115, 0.059715871789770, 0.470142064105115),
         0.132394152788506),
        ((0.470142064105115, 0.470142064105115, 0.059715871789770),
         0.132394152788506),
        ((0.797426985353087, 0.101286507323456, 0.101286507323456),
         0.125939180544827),
        ((0.101286507323456, 0.797426985353087, 0.101286507323456),
         0.125939180544827),
        ((0.101286507323456, 0.101286507323456, 0.797426985353087),
         0.125939180544827),
    )
    loads = {}
    for cell in t4_mesh.cells:
        for face in (
                (cell[0], cell[1], cell[2]),
                (cell[0], cell[1], cell[3]),
                (cell[0], cell[2], cell[3]),
                (cell[1], cell[2], cell[3])):
            if not all(abs(t4_mesh.points[node][0] - xmax) <= 1.0e-12
                       for node in face):
                continue
            a, b, c = face
            pa, pb, pc = (t4_mesh.points[node] for node in face)
            area = 0.5 * abs(
                (pb[1] - pa[1]) * (pc[2] - pa[2])
                - (pc[1] - pa[1]) * (pb[2] - pa[2]))
            middles = [
                edge_mid[tuple(sorted(edge))]
                for edge in ((a, b), (b, c), (c, a))
            ]
            for bary, weight in rule:
                l0, l1, l2 = bary
                z = l0 * pa[2] + l1 * pb[2] + l2 * pc[2]
                sx = (moment / inertia) * (z - z_center)
                shape = (
                    l0 * (2.0 * l0 - 1.0),
                    l1 * (2.0 * l1 - 1.0),
                    l2 * (2.0 * l2 - 1.0),
                    4.0 * l0 * l1,
                    4.0 * l1 * l2,
                    4.0 * l2 * l0,
                )
                for node, value in zip([a, b, c] + middles, shape):
                    loads[node] = loads.get(node, 0.0) + (
                        weight * area * value * sx)
    return {(node, "x"): value for node, value in loads.items()}


class MeshAndVariationalTests(unittest.TestCase):
    def test_t4_to_t10_is_conforming_and_deterministic(self):
        t4 = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        original_points = [tuple(point) for point in t4.points]
        original_cells = [tuple(cell) for cell in t4.cells]
        promoted = catory.t4_to_t10(t4)
        repeated = catory.t4_to_t10(t4)
        self.assertEqual(promoted, repeated)
        self.assertEqual(t4.points, original_points)
        self.assertEqual(t4.cells, original_cells)
        self.assertIsInstance(promoted, catory.MeshT10)
        self.assertEqual(len(promoted.points), 27)
        self.assertEqual(promoted.points[: len(t4.points)],
                         tuple(tuple(p) for p in t4.points))
        for cell in promoted.cells:
            self.assertEqual(len(cell), 10)
            self.assertEqual(len(set(cell)), 10)
        edge_index = {}
        for cell in promoted.cells:
            corners = cell[:4]
            for offset, (i, j) in enumerate(EDGE_PAIRS):
                a, b = corners[i], corners[j]
                key = tuple(sorted((a, b)))
                node = cell[4 + offset]
                if key in edge_index:
                    self.assertEqual(edge_index[key], node)
                else:
                    edge_index[key] = node
                pa, pb = promoted.points[a], promoted.points[b]
                midpoint = promoted.points[node]
                for axis in range(3):
                    self.assertAlmostEqual(
                        midpoint[axis], 0.5 * (pa[axis] + pb[axis]),
                        places=14)
        self.assertEqual(len(edge_index), 19)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            promoted.points = ()
        with self.assertRaises(catory.ModelError):
            catory.t4_to_t10(catory.rectangle(1.0, 1.0, 1, 1))

    def test_quadratic_patch_test_is_exact(self):
        mesh = catory.t4_to_t10(catory.box(2.0, 0.5, 0.5, 1, 1, 1))
        young, poisson, moment = 1000.0, 0.3, 1.0
        width, height = 0.5, 0.5
        inertia = width * height ** 3 / 12.0
        factor = moment / (young * inertia)
        bounds = ((0.0, 2.0), (0.0, width), (0.0, height))
        boundary, interior = _boundary_nodes(mesh, bounds)
        self.assertEqual(len(interior), 1)
        fixed = {}
        for node in boundary:
            x, y, z = mesh.points[node]
            ux = factor * x * z
            uy = -poisson * factor * y * z
            uz = -(moment / (2.0 * young * inertia)) * (
                x * x + poisson * (z * z - y * y))
            fixed[(node, "x")] = ux
            fixed[(node, "y")] = uy
            fixed[(node, "z")] = uz
        result = catory.solve_t10(
            mesh, young_Pa=young, poisson=poisson, fixed_dofs=fixed)
        self.assertEqual(result.n_nodes, 27)
        self.assertEqual(result.n_elements, 6)
        self.assertEqual(result.n_free_dofs, 3)
        self.assertLessEqual(result.relative_residual, 1.0e-10)
        for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                    "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            self.assertLess(abs(getattr(result, key)), 1.0e-9)
        for node in boundary:
            self.assertEqual(
                result.displacements[node],
                (fixed[(node, "x")], fixed[(node, "y")], fixed[(node, "z")]))
        for node in interior:
            x, y, z = mesh.points[node]
            expected = (
                factor * x * z,
                -poisson * factor * y * z,
                -(moment / (2.0 * young * inertia)) * (
                    x * x + poisson * (z * z - y * y)),
            )
            for got, want in zip(result.displacements[node], expected):
                self.assertLess(abs(got - want), 1.0e-12)
        for element, cell in enumerate(mesh.cells):
            z_centroid = sum(mesh.points[node][2] for node in cell[:4]) / 4.0
            expected_sxx = (moment / inertia) * z_centroid
            sxx, syy, szz, sxy, syz, szx, vm = (
                result.element_stresses_Pa[element])
            self.assertLess(abs(sxx - expected_sxx), 1.0e-12)
            for value in (syy, szz, sxy, syz, szx):
                self.assertLess(abs(value), 1.0e-12)
            self.assertLess(abs(vm - abs(expected_sxx)), 1.0e-12)

    def test_cantilever_pure_bending_matches_timoshenko(self):
        young, poisson, moment = 210.0e9, 0.3, 1.0
        length, width, height = 2.0, 0.2, 0.2
        inertia = width * height ** 3 / 12.0
        t4 = catory.box(length, width, height, 2, 1, 1)
        mesh = catory.t4_to_t10(t4)
        loads = _pure_moment_loads(
            t4, mesh, moment, inertia, 0.5 * height)
        # Timoshenko beam clamp conditions (u_x = 0 at the root) plus the
        # minimal supports that leave the analytical quadratic bending field
        # admissible: u_y = 0 on y = 0 and u_z = 0 at the neutral axis.
        fixed = {}
        for node, (x, y, z) in enumerate(mesh.points):
            if abs(x) <= 1.0e-12:
                fixed[(node, "x")] = 0.0
            if abs(x) <= 1.0e-12 and abs(y) <= 1.0e-12:
                fixed[(node, "y")] = 0.0
            if (abs(x) <= 1.0e-12 and abs(y) <= 1.0e-12
                    and abs(z - 0.5 * height) <= 1.0e-12):
                fixed[(node, "z")] = 0.0
        result = catory.solve_t10(
            mesh, young_Pa=young, poisson=poisson,
            fixed_dofs=fixed, nodal_forces=loads)
        xmax = [
            node for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x - length) <= 1.0e-12]
        tip = sum(result.displacements[node][2] for node in xmax) / len(xmax)
        # Timoshenko beam with a pure end moment has zero shear force:
        # w(L) = M L^2 / (2 E I).
        expected = moment * length ** 2 / (2.0 * young * inertia)
        self.assertLess(abs(abs(tip) - expected) / expected, 0.02)
        self.assertLessEqual(result.relative_residual, 1.0e-12)
        for key in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                    "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
            self.assertLess(abs(getattr(result, key)), 1.0e-9)


class ExportAndRefusalTests(unittest.TestCase):
    def _small_result(self):
        mesh = catory.t4_to_t10(catory.box(1.0, 1.0, 1.0, 1, 1, 1))
        fixed = {
            (node, axis): 0.0
            for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x) <= 1.0e-12
            for axis in ("x", "y", "z")
        }
        xmax = [
            node for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x - 1.0) <= 1.0e-12]
        loads = {(node, "z"): -10.0 / len(xmax) for node in xmax}
        return mesh, catory.solve_t10(
            mesh, young_Pa=1000.0, poisson=0.25,
            fixed_dofs=fixed, nodal_forces=loads)

    def test_strict_json_vtu_and_symlink_refusals(self):
        mesh, result = self._small_result()
        payload = result.to_dict()
        encoded = json.dumps(payload, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["n_nodes"], len(mesh.points))
        self.assertEqual(decoded["n_elements"], len(mesh.cells))
        self.assertEqual(decoded["n_free_dofs"], result.n_free_dofs)
        self.assertEqual(decoded["displacements"],
                         [list(row) for row in result.displacements])
        self.assertEqual(decoded["reactions"],
                         [list(row) for row in result.reactions])
        self.assertEqual(decoded["element_stresses_Pa"],
                         [list(row) for row in result.element_stresses_Pa])
        with tempfile.TemporaryDirectory() as folder:
            folder_path = Path(folder)
            path = folder_path / "t10.vtu"
            result.write_vtu(mesh, path)
            root = ET.parse(path).getroot()
            self.assertEqual(root.get("type"), "UnstructuredGrid")
            point_names = {
                array.get("Name")
                for array in root.findall(".//PointData/DataArray")}
            self.assertIn("displacement_m", point_names)
            self.assertIn("reaction_N", point_names)
            cell_names = {
                array.get("Name")
                for array in root.findall(".//CellData/DataArray")}
            self.assertIn("stress_Pa", cell_names)
            self.assertIn("von_mises_Pa", cell_names)
            types = root.find(".//Cells/DataArray[@Name='types']").text.split()
            self.assertEqual(len(types), len(mesh.cells))
            self.assertEqual({int(value) for value in types}, {24})
            connectivity = root.find(
                ".//Cells/DataArray[@Name='connectivity']").text.split()
            self.assertEqual(len(connectivity), 10 * len(mesh.cells))
            offsets = root.find(
                ".//Cells/DataArray[@Name='offsets']").text.split()
            self.assertEqual([int(value) for value in offsets],
                             [10 * (i + 1) for i in range(len(mesh.cells))])
            # Existing symlink target must not be touched.
            keep = folder_path / "keep.txt"
            keep.write_text("do not touch", encoding="utf-8")
            link = folder_path / "link.vtu"
            link.symlink_to(keep)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(mesh, link)
            self.assertEqual(keep.read_text(encoding="utf-8"), "do not touch")
            # Symlinked parent directory must be refused too.
            real_dir = folder_path / "real"
            real_dir.mkdir()
            linked_dir = folder_path / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                result.write_vtu(mesh, linked_dir / "t10.vtu")
            self.assertEqual(list(real_dir.iterdir()), [])
            with self.assertRaises(catory.ModelError):
                result.write_vtu(catory.box(1.0, 1.0, 1.0, 1, 1, 1), path)

    def test_scalar_material_and_constraint_guards(self):
        mesh, result = self._small_result()
        self.assertIsInstance(result, catory.T10Result)
        base = dict(young_Pa=1000.0, poisson=0.25,
                    fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        for key in ("young_Pa", "poisson"):
            for value in (float("nan"), float("inf"), float("-inf"),
                          True, "1", 10 ** 5000):
                with self.subTest(key=key, value_type=type(value).__name__):
                    arguments = dict(base)
                    arguments[key] = value
                    with self.assertRaises(catory.ModelError) as caught:
                        catory.solve_t10(mesh, **arguments)
                    self.assertLess(len(str(caught.exception)), 200)
        for bad_young in (0.0, -1.0):
            with self.assertRaises(catory.ModelError):
                catory.solve_t10(mesh, **{**base, "young_Pa": bad_young})
        for bad_poisson in (-1.0, 0.5, math.nextafter(0.5, 0.0),
                            math.nextafter(-1.0, 0.0)):
            with self.assertRaises(catory.ModelError):
                catory.solve_t10(mesh, **{**base, "poisson": bad_poisson})
        bad_fixed_cases = (
            [(10 ** 5000, "x")], [(0, "w")], [(0, 10 ** 5000)],
            [(999, "x")], [(True, "x")], [(0, "x", 0.0)],
            "xy", {(0, "x"): 10 ** 5000}, {(0, "x"): float("nan")})
        for case_number, bad_fixed in enumerate(bad_fixed_cases):
            with self.subTest(fixed=case_number):
                with self.assertRaises(catory.ModelError):
                    catory.solve_t10(mesh, **{**base, "fixed_dofs": bad_fixed})
        bad_force_cases = (
            [(0, "x", 1.0)],
            {(10 ** 5000, "x"): 1.0},
            {(0, "w"): 1.0},
            {(0, "x"): 10 ** 5000},
            {(0, "x"): float("inf")})
        for case_number, bad_forces in enumerate(bad_force_cases):
            with self.subTest(forces=case_number):
                with self.assertRaises(catory.ModelError):
                    catory.solve_t10(mesh, **{**base, "nodal_forces": bad_forces})

    def test_degenerate_returned_mechanism_and_limit_refusals(self):
        points = [
            (0.0, 0.0, 0.0), (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        ]
        t4 = catory.Mesh(points, [(0, 1, 2, 3)])
        valid = catory.t4_to_t10(t4)
        # Single T10 element with only one node clamped leaves mechanisms.
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                valid, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        # Returned element: swap two corners and keep their edge midpoints.
        old = valid.cells[0]
        returned_cell = (
            old[1], old[0], old[2], old[3], old[4], old[6],
            old[5], old[8], old[7], old[9])
        returned = catory.MeshT10(
            points=valid.points, cells=(returned_cell,))
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                returned, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=[(0, "x")])
        # Degenerate flat T10 element.
        flat_points = tuple((x, y, 0.0) for x, y, _z in valid.points)
        flat = catory.MeshT10(points=flat_points, cells=valid.cells)
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                flat, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=[(0, "x")])
        # Non-finite coordinates in a T10 mesh.
        bad_points = list(valid.points)
        bad_points[0] = (float("nan"), 0.0, 0.0)
        bad = catory.MeshT10(
            points=tuple(bad_points), cells=valid.cells)
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                bad, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=[(0, "x")])
        # Every DOF fixed is refused.
        all_fixed = [
            (node, axis)
            for node in range(len(valid.points))
            for axis in ("x", "y", "z")]
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                valid, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=all_fixed)
        # More than 360 free DOFs is refused before assembly.
        many_points = tuple((float(index), 0.0, 0.0) for index in range(121))
        too_large = catory.MeshT10(
            points=many_points, cells=(tuple(range(10)),))
        with self.assertRaisesRegex(catory.ModelError, "360"):
            catory.solve_t10(
                too_large, young_Pa=1000.0, poisson=0.25)

    def test_astra_regressions_jacobian_coplanar_residual_and_export(self) -> None:
        # 1. Negative vertex Jacobian (det(J) = -0.2 at node 0) despite positive
        #    4-point Gauss Jacobians must be refused.
        t4 = catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            cells=((0, 1, 2, 3),))
        unit = catory.t4_to_t10(t4)
        curved_points = list(unit.points)
        curved_points[4] = (0.2, 0.0, 0.0)
        curved = catory.MeshT10(
            points=tuple(curved_points), cells=unit.cells)
        with self.assertRaisesRegex(catory.ModelError, "Jacobian|degenerate"):
            catory.solve_t10(
                curved, young_Pa=1000.0, poisson=0.25,
                fixed_dofs=[
                    (0, "x"), (0, "y"), (0, "z"),
                    (1, "y"), (1, "z"), (2, "z")])

        # 2. Coplanar T4 mutated after Mesh construction must be refused by t4_to_t10.
        coplanar = catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            cells=((0, 1, 2, 3),))
        coplanar.points = (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (1.0, 1.0, 0.0))
        with self.assertRaisesRegex(catory.ModelError, "degenerate|volume|coplanar"):
            catory.t4_to_t10(coplanar)

        # 3. Near-f64-max residual denominator must not under-report a non-zero
        #    residual as 0.0.
        prescribed = {
            (node, axis): (16.400000000000002 if axis == "x" else 0.0)
            for node in range(len(unit.points))
            for axis in ("x", "y", "z")
            if not (node == 4 and axis == "x")
        }
        high_scale = catory.solve_t10(
            unit, young_Pa=1e307, poisson=0.25,
            fixed_dofs=prescribed,
            nodal_forces={(4, "x"): 1e305})
        self.assertTrue(math.isfinite(high_scale.relative_residual))
        self.assertGreater(high_scale.relative_residual, 0.0)
        self.assertLess(high_scale.relative_residual, 1.0e-10)

        # 4. Huge int (10**5000) in solve_t10 or T10Result must raise ModelError,
        #    never OverflowError.
        with self.assertRaises(catory.ModelError):
            catory.solve_t10(
                unit, young_Pa=10**5000, poisson=0.25,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        self.assertFalse(t10._finite(10**5000))


if __name__ == "__main__":
    unittest.main()
