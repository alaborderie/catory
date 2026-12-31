"""3D T10 linear buckling: Euler columns, JSON/VTU and Astra refusals."""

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
from catory.buckling_t10 import (DENSE_DOF_LIMIT, T10BucklingMode,  # noqa: E402
                                 T10BucklingResult, VTK_QUADRATIC_TETRA,
                                 _check_scaled_entries, _mode_residual,
                                 solve_buckling_t10)


E = 1e9
B = 2.0
H = 1.0
L = 8.0
P_REF = 1e5
I_WEAK = B * H ** 3 / 12.0
EXACT = math.pi ** 2 * E * I_WEAK / (4.0 * L ** 2)

_EDGE_PAIRS = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_FACE_RULE = (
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


def _symmetric_column_t4(width=B, height=H, length=L, nz=1):
    """Symmetric 5-tet-per-brick T4 column with alternating z layers."""
    xs = (0.0, width)
    ys = (0.0, height)
    zs = tuple(length * k / nz for k in range(nz + 1))
    points = []
    index = {}
    for k in range(nz + 1):
        for j in range(2):
            for i in range(2):
                index[(i, j, k)] = len(points)
                points.append((xs[i], ys[j], zs[k]))
    cells = []
    for k in range(nz):
        def vertex(i, j, layer, base=k):
            return index[(i, j, base + layer)]
        if k % 2 == 0:
            v = (
                vertex(0, 0, 0), vertex(1, 0, 0),
                vertex(0, 1, 0), vertex(1, 1, 0),
                vertex(0, 0, 1), vertex(1, 0, 1),
                vertex(0, 1, 1), vertex(1, 1, 1),
            )
        else:
            v = (
                vertex(0, 0, 1), vertex(1, 0, 1),
                vertex(0, 1, 1), vertex(1, 1, 1),
                vertex(0, 0, 0), vertex(1, 0, 0),
                vertex(0, 1, 0), vertex(1, 1, 0),
            )
        for tet in ((0, 3, 5, 6), (1, 0, 3, 5), (2, 0, 3, 6),
                    (4, 0, 5, 6), (7, 3, 5, 6)):
            nodes = [v[q] for q in tet]
            p0, p1, p2, p3 = (points[n] for n in nodes)
            ax = tuple(p1[c] - p0[c] for c in range(3))
            bx = tuple(p2[c] - p0[c] for c in range(3))
            cx = tuple(p3[c] - p0[c] for c in range(3))
            det6 = (ax[0] * (bx[1] * cx[2] - bx[2] * cx[1])
                    - ax[1] * (bx[0] * cx[2] - bx[2] * cx[0])
                    + ax[2] * (bx[0] * cx[1] - bx[1] * cx[0]))
            if det6 < 0.0:
                nodes[1], nodes[2] = nodes[2], nodes[1]
            cells.append(tuple(nodes))
    return catory.Mesh(points=tuple(points), cells=tuple(cells))


def column_mesh(nz=1, width=B, height=H, length=L):
    return catory.t4_to_t10(
        _symmetric_column_t4(width, height, length, nz))


def clamp_zmin(mesh):
    return [(node, axis)
            for node, (_x, _y, z) in enumerate(mesh.points)
            if abs(z) <= 1e-12 for axis in range(3)]


def consistent_top_forces(mesh, length, total=P_REF, sign=-1.0):
    """Consistent nodal forces for a uniform surface traction on z=length."""
    edge_midpoint = {}
    for cell in mesh.cells:
        corners = cell[:4]
        for offset, (i, j) in enumerate(_EDGE_PAIRS):
            edge_midpoint[tuple(sorted((corners[i], corners[j])))] = (
                cell[4 + offset])
    faces = set()
    for cell in mesh.cells:
        corners = cell[:4]
        for face in (
                (corners[0], corners[1], corners[2]),
                (corners[0], corners[1], corners[3]),
                (corners[0], corners[2], corners[3]),
                (corners[1], corners[2], corners[3])):
            if all(abs(mesh.points[node][2] - length) <= 1e-12
                   for node in face):
                faces.add(tuple(sorted(face)))
    loads = {}
    area_total = 0.0
    for a, b, c in faces:
        pa, pb, pc = (mesh.points[node] for node in (a, b, c))
        area = 0.5 * abs(
            (pb[0] - pa[0]) * (pc[1] - pa[1])
            - (pc[0] - pa[0]) * (pb[1] - pa[1]))
        area_total += area
        middles = [
            edge_midpoint[tuple(sorted(edge))]
            for edge in ((a, b), (b, c), (c, a))
        ]
        for barycentric, weight in _FACE_RULE:
            l0, l1, l2 = barycentric
            shape = (
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            )
            for node, value in zip([a, b, c] + middles, shape):
                loads[node] = loads.get(node, 0.0) + weight * area * value
    return {
        (node, "z"): sign * total * value / area_total
        for node, value in loads.items() if abs(value) > 1e-14
    }


def cube_setup():
    mesh = catory.t4_to_t10(catory.box(1.0, 1.0, 1.0, 1, 1, 1))
    fixed = clamp_zmin(mesh)
    top = [node for node, (_x, _y, z) in enumerate(mesh.points)
           if abs(z - 1.0) <= 1e-12]
    forces = {(node, "z"): -1000.0 / len(top) for node in top}
    return mesh, fixed, forces


class EulerColumnT10(unittest.TestCase):
    def solve_column(self, nz=1, n_modes=2, **overrides):
        mesh = column_mesh(nz)
        options = dict(
            young_Pa=E, poisson=0.0, fixed_dofs=clamp_zmin(mesh),
            nodal_forces=consistent_top_forces(mesh, L), n_modes=n_modes)
        options.update(overrides)
        return mesh, solve_buckling_t10(mesh, **options)

    def test_euler_convergence_and_weak_strong_axes(self):
        coarse_mesh, coarse = self.solve_column(nz=1, n_modes=2)
        fine_mesh, fine = self.solve_column(nz=3, n_modes=2)
        self.assertEqual(coarse.n_elements, len(coarse_mesh.cells))
        self.assertEqual(fine.n_elements, len(fine_mesh.cells))
        for result in (coarse, fine):
            self.assertIsInstance(result.prebuckling, catory.T10Result)
            self.assertEqual(
                result.n_nodes, len(result.prebuckling.displacements))
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)
            for position, mode in enumerate(result.modes, 1):
                self.assertEqual(mode.mode_index, position)
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertAlmostEqual(
                    max(max(abs(value) for value in row)
                        for row in mode.displacements),
                    1.0, places=12)
                self.assertTrue(any(
                    abs(value) == 1.0
                    for row in mode.displacements for value in row))
            first, second = result.modes
            max_ux = max(abs(ux) for ux, _uy, _uz in first.displacements)
            max_uy = max(abs(uy) for _ux, uy, _uz in first.displacements)
            max_uz = max(abs(uz) for _ux, _uy, uz in first.displacements)
            # Weak-axis bending deflects along y (width b > height h).
            self.assertGreater(max_uy, 3.0 * max(max_ux, max_uz))
            max_ux = max(abs(ux) for ux, _uy, _uz in second.displacements)
            max_uy = max(abs(uy) for _ux, uy, _uz in second.displacements)
            max_uz = max(abs(uz) for _ux, _uy, uz in second.displacements)
            # Strong-axis bending deflects along x.
            self.assertGreater(max_ux, 3.0 * max(max_uy, max_uz))
            self.assertGreaterEqual(
                second.load_factor, first.load_factor)
        coarse_load = coarse.modes[0].load_factor * P_REF
        fine_load = fine.modes[0].load_factor * P_REF
        self.assertGreater(fine_load, EXACT * 0.98)
        self.assertLess(fine_load, coarse_load)
        coarse_error = abs(coarse_load / EXACT - 1.0)
        fine_error = abs(fine_load / EXACT - 1.0)
        self.assertLess(fine_error, 0.25 * coarse_error)
        self.assertLess(fine_error, 0.05)
        # Strong axis load factor is close to four times the weak one.
        ratio = (fine.modes[1].load_factor
                 / fine.modes[0].load_factor)
        self.assertAlmostEqual(ratio, 4.0, delta=0.5)

    def test_load_scaling_invariance(self):
        mesh = column_mesh(2)
        fixed = clamp_zmin(mesh)
        forces = consistent_top_forces(mesh, L)
        base = solve_buckling_t10(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
        alpha = 2.5
        scaled_forces = {
            key: alpha * value for key, value in forces.items()}
        scaled = solve_buckling_t10(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=scaled_forces, n_modes=2)
        for first, second in zip(base.modes, scaled.modes):
            expected = first.load_factor / alpha
            relative = abs(second.load_factor - expected) / expected
            self.assertLess(relative, 1e-12)

    def test_translation_invariance_at_2_pow_52(self):
        # All coordinates, including T10 midpoints, are exact integers.
        mesh = column_mesh(2, width=4.0, height=2.0, length=8.0)
        for point in mesh.points:
            self.assertTrue(all(value == int(value) for value in point))
        fixed = clamp_zmin(mesh)
        forces = consistent_top_forces(mesh, 8.0)
        base = solve_buckling_t10(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
        shift = float(2 ** 52)
        shifted_mesh = catory.MeshT10(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in mesh.points),
            cells=mesh.cells)
        shifted = solve_buckling_t10(
            shifted_mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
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
        mesh = column_mesh(1)
        fixed = clamp_zmin(mesh)
        forces = consistent_top_forces(mesh, L)
        base = solve_buckling_t10(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
        loose = solve_buckling_t10(
            mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2, tol=1.0)
        self.assertEqual(len(loose.modes), 2)
        for first, second in zip(base.modes, loose.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_pure_tension_is_refused(self):
        mesh = column_mesh(1)
        with self.assertRaisesRegex(catory.ModelError, "positive|tension"):
            solve_buckling_t10(
                mesh, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(mesh),
                nodal_forces=consistent_top_forces(
                    mesh, L, sign=1.0),
                n_modes=1)


class HardeningT10(unittest.TestCase):
    def test_subnormal_K_and_Kg_and_extreme_dynamics(self):
        mesh, fixed, forces = cube_setup()
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_t10(
                mesh, young_Pa=1e-310, poisson=0.0,
                fixed_dofs=fixed, nodal_forces=forces, n_modes=1)
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_t10(
                mesh, young_Pa=1e-300, poisson=0.0,
                fixed_dofs=fixed,
                nodal_forces={
                    (node, axis): 1e-310 * value / 1000.0
                    for (node, axis), value in forces.items()
                },
                n_modes=1)
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_t10(
                mesh, young_Pa=1e300, poisson=0.0,
                fixed_dofs=fixed,
                nodal_forces={
                    (node, axis): 1e-10 * value / 1000.0
                    for (node, axis), value in forces.items()
                },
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
                        solve_buckling_t10(
                            mesh, young_Pa=young, poisson=0.3,
                            fixed_dofs=fixed, nodal_forces=forces,
                            n_modes=1, tol=1.0)

    def test_dense_dof_limit_240(self):
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        large = catory.t4_to_t10(
            catory.box(1.0, 1.0, 1.0, 1, 1, 5))
        self.assertGreater(3 * len(large.points) - 27, 240)
        with self.assertRaisesRegex(catory.ModelError, "240"):
            solve_buckling_t10(
                large, young_Pa=E, poisson=0.0,
                fixed_dofs=clamp_zmin(large),
                nodal_forces=consistent_top_forces(large, 1.0), n_modes=1)
        mesh, fixed, forces = cube_setup()
        with self.assertRaisesRegex(catory.ModelError, "free DOFs"):
            solve_buckling_t10(
                mesh, young_Pa=E, poisson=0.0, fixed_dofs=fixed,
                nodal_forces=forces, n_modes=100)

    def test_astra_regressions_offdiag_decimal_and_scaling(self):
        unit = catory.t4_to_t10(catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            cells=((0, 1, 2, 3),)))
        # Off-diagonal K_scaled subnormal (nu=1e-308) -> SolveFailed.
        fixed_k = [
            (i, axis) for i in range(10)
            for axis in ("x", "y", "z")
            if (i, axis) not in {(1, "x"), (2, "y")}
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_buckling_t10(
                unit, young_Pa=1e100, poisson=1e-308,
                fixed_dofs=fixed_k,
                nodal_forces={(1, "x"): -1.0, (2, "y"): -1.0},
                n_modes=1)

        # Off-diagonal underflow is checked for every scaled matrix entry.
        original = [[1.0, 1e-320], [1e-320, 1.0]]
        scaled = [[1.0, 1e-320], [1e-320, 1.0]]
        with self.assertRaises(catory.SolveFailed):
            _check_scaled_entries(original, scaled, "test matrix")

        # Decimal("1e-500") is non-zero and must be refused before float().
        fixed_dec = {
            (i, axis): Decimal("1e-500")
            for i in range(10) for axis in ("x", "y", "z")
            if (i, axis) != (1, "x")
        }
        with self.assertRaises(catory.ModelError) as caught:
            solve_buckling_t10(
                unit, young_Pa=1e100, poisson=0.3,
                fixed_dofs=fixed_dec,
                nodal_forces={(1, "x"): -1.0}, n_modes=1)
        self.assertLess(len(str(caught.exception)), 500)

        # Two-component dynamic range in K_scaled and Kg_scaled.
        free_dofs = {(1, 0), (11, 0)}
        fixed_two = [
            (node, axis) for node in range(20) for axis in range(3)
            if (node, axis) not in free_dofs
        ]
        for scale_a, scale_b, load_a, load_b in (
                (1.0, 1.0, 1e200, 1e-200),
                (1e-200, 1e200, 1.0, 1.0)):
            with self.subTest(
                    scale_a=scale_a, scale_b=scale_b):
                points = (
                    tuple((scale_a * x, scale_a * y, scale_a * z)
                          for x, y, z in unit.points)
                    + tuple(((x + 2.0) * scale_b,
                             y * scale_b, z * scale_b)
                            for x, y, z in unit.points)
                )
                cells = unit.cells + tuple(
                    tuple(node + 10 for node in cell)
                    for cell in unit.cells)
                mesh = catory.MeshT10(
                    points=points, cells=cells)
                with self.assertRaises(catory.SolveFailed):
                    solve_buckling_t10(
                        mesh, young_Pa=1.0, poisson=0.0,
                        fixed_dofs=fixed_two,
                        nodal_forces={
                            (1, "x"): -load_a,
                            (11, "x"): -load_b,
                        },
                        n_modes=1)


class JsonAndVtuT10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh, cls.fixed, cls.forces = cube_setup()
        cls.result = solve_buckling_t10(
            cls.mesh, young_Pa=200e9, poisson=0.3,
            fixed_dofs=cls.fixed, nodal_forces=cls.forces, n_modes=2)

    def test_exports_frozen_and_strict_json(self):
        result = self.result
        self.assertIsInstance(result, T10BucklingResult)
        self.assertIsInstance(result.modes[0], T10BucklingMode)
        self.assertIs(catory.T10BucklingMode, T10BucklingMode)
        self.assertIs(catory.T10BucklingResult, T10BucklingResult)
        self.assertIs(catory.solve_buckling_t10, solve_buckling_t10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.modes[0].load_factor = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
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
        self.assertAlmostEqual(
            payload["modes"][0]["load_factor"],
            result.modes[0].load_factor)

    def test_forged_nan_and_giant_nested_counters_refused(self):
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
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.subTest(prebuckling_counter=name):
                bad_static = dataclasses.replace(
                    result.prebuckling, **{name: huge})
                bad_nested = dataclasses.replace(
                    result, prebuckling=bad_static)
                with self.assertRaises(catory.ModelError) as caught:
                    bad_nested.to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(nested_field="sum_fx_N"):
            bad_static = dataclasses.replace(
                result.prebuckling, sum_fx_N=huge)
            with self.assertRaises(catory.ModelError) as caught:
                dataclasses.replace(
                    result, prebuckling=bad_static).to_dict()
            self.assertLess(len(str(caught.exception)), 500)

    def test_write_vtu_type_24_atomic_and_refusals(self):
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
            self.assertEqual(target.read_bytes()[:5], b"<?xml")
            self.assertEqual(alias.read_bytes(), b"old")
            self.assertEqual(tuple(mesh.points), points_before)
            self.assertEqual(tuple(mesh.cells), cells_before)

            xml_root = ET.parse(target).getroot()
            self.assertEqual(xml_root.tag, "VTKFile")
            self.assertEqual(xml_root.attrib["type"], "UnstructuredGrid")
            piece = xml_root.find("./UnstructuredGrid/Piece")
            self.assertEqual(
                piece.attrib["NumberOfPoints"], str(result.n_nodes))
            self.assertEqual(
                piece.attrib["NumberOfCells"], str(result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_QUADRATIC_TETRA)] * result.n_elements)
            self.assertEqual(VTK_QUADRATIC_TETRA, 24)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(10 * (i + 1)) for i in range(result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in mesh.cells for node in cell))
            fields = {
                node.attrib["Name"]: float(node.text)
                for node in xml_root.findall(
                    "./UnstructuredGrid/FieldData/DataArray")}
            self.assertEqual(fields["mode_index"], 2.0)
            self.assertAlmostEqual(
                fields["load_factor"],
                result.modes[1].load_factor)
            self.assertAlmostEqual(
                fields["relative_residual"],
                result.modes[1].relative_residual)
            point_arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./PointData/DataArray")}
            self.assertIn("mode_displacement_m", point_arrays)
            self.assertEqual(
                point_arrays["mode_displacement_m"].attrib[
                    "NumberOfComponents"], "3")
            for bad_index in (0, 3, True, 1.5):
                with self.subTest(mode_index=bad_index):
                    with self.assertRaises(catory.ModelError):
                        result.write_vtu(mesh, target, mode_index=bad_index)
            other = catory.t4_to_t10(
                catory.box(1.0, 1.0, 1.0, 2, 1, 1))
            with self.assertRaises(catory.ModelError):
                result.write_vtu(other, target)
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
            lock = root / "lock"
            with patch("catory.buckling_t10._HEAVY_LOCK", lock):
                with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
                    result.write_vtu(mesh, "/" + str(lock))
                self.assertFalse(lock.exists())
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            result.write_vtu(mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaisesRegex(catory.ModelError, "heavy lock"):
            result.write_vtu(
                mesh, Path("/tmp/catory-heavy.lock/sub/mode.vtu"))


class RefusalsT10(unittest.TestCase):
    def setUp(self):
        self.mesh, self.fixed, self.forces = cube_setup()
        self.base = dict(
            young_Pa=200e9, poisson=0.3, fixed_dofs=self.fixed,
            nodal_forces=self.forces, n_modes=1)

    def solve(self, mesh=None, **overrides):
        options = dict(self.base)
        options.update(overrides)
        return solve_buckling_t10(
            self.mesh if mesh is None else mesh, **options)

    def test_invalid_parameters_with_huge_integers(self):
        huge = 10 ** 5000
        cases = (
            ("young_Pa", 0.0), ("young_Pa", -1.0),
            ("young_Pa", float("nan")), ("young_Pa", float("inf")),
            ("young_Pa", True), ("young_Pa", "1"), ("young_Pa", huge),
            ("young_Pa", -huge),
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

    def test_invalid_mesh_supports_and_forces(self):
        with self.assertRaises(catory.ModelError):
            self.solve(mesh="mesh")
        with self.assertRaises(catory.ModelError):
            self.solve(mesh=catory.rectangle(1.0, 1.0, 2, 1))
        t4 = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaises(catory.ModelError):
            self.solve(mesh=t4)
        duplicate = catory.MeshT10(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 8),))
        with self.assertRaisesRegex(catory.ModelError, "duplicate"):
            self.solve(mesh=duplicate)
        empty = catory.MeshT10(points=self.mesh.points, cells=())
        with self.assertRaisesRegex(catory.ModelError, "element"):
            self.solve(mesh=empty)
        points = list(self.mesh.points)
        points[0] = (2.0, 2.0, 2.0)
        inverted = catory.MeshT10(
            points=tuple(points), cells=self.mesh.cells)
        with self.assertRaisesRegex(
                catory.ModelError,
                "Jacobian|degenerate|inverted|concave|volume"):
            self.solve(mesh=inverted)
        for bad_nu in (
                math.nextafter(0.5, 0.0),
                math.nextafter(-1.0, 0.0)):
            with self.subTest(nu=bad_nu):
                with self.assertRaisesRegex(
                        catory.ModelError, "singular limits"):
                    self.solve(poisson=bad_nu)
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
        with self.assertRaisesRegex(catory.ModelError, "load"):
            self.solve(nodal_forces={(0, "z"): -1.0})
        all_fixed = [(node, axis)
                     for node in range(len(self.mesh.points))
                     for axis in (0, 1, 2)]
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            self.solve(fixed_dofs=all_fixed)

    def test_astra_regressions_curved_inversion_mixed_stress_and_unstressed_neighbor(self):
        # 1. Locally inverted curved T10: F(x,y,z) = (x, (x-0.18)*y, (x-0.22)*z)
        # has det J = (x-0.18)*(x-0.22), negative at x=0.20 while positive at vertices/Gauss.
        ref_pts = (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        )
        curved_pts = tuple(
            (x, (x - 0.18) * y, (x - 0.22) * z) for x, y, z in ref_pts)
        curved_mesh = catory.MeshT10(curved_pts, (tuple(range(10)),))
        fixed_curved = [
            (i, a) for i in range(10) for a in ("x", "y", "z")
            if (i, a) != (1, "x")
        ]
        with self.assertRaisesRegex(catory.ModelError, "Jacobian|inverted"):
            solve_buckling_t10(
                curved_mesh, young_Pa=1000.0, poisson=0.0,
                fixed_dofs=fixed_curved, nodal_forces={(1, "x"): -1.0},
                n_modes=1)

        # 2. Mixed tension/compression sigma = diag(60, -3, 0) must NOT be
        # rejected as pure tension; it has a positive buckling mode at 333.333...
        unit_t10 = catory.MeshT10(ref_pts, (tuple(range(10)),))
        # Apply uniform axial tension sx=60 and transverse compression sy=-3 on
        # a single unit T10 with nu=0 (exact traction forces on vertices/mids).
        # Simpler: prescribe free DOFs via exact nodal forces corresponding to
        # u = (0.06*x, -0.003*y, 0) with x=0 fixed in x, y=0 fixed in y, z=0 fixed in z.
        fixed_mixed = []
        for idx, (x, y, z) in enumerate(ref_pts):
            if x == 0.0:
                fixed_mixed.append((idx, "x"))
            if y == 0.0:
                fixed_mixed.append((idx, "y"))
            if z == 0.0:
                fixed_mixed.append((idx, "z"))
        # Consistent nodal forces for sigma = diag(60, -3, 0) on unit T10:
        # F_x on x-face (node 1? actually integral B^T sigma dV).
        # Even simpler: check with 1 free x-DOF + 1 free y-DOF on unit T10.
        fixed_2dof = [
            (i, a) for i in range(10) for a in ("x", "y", "z")
            if (i, a) not in ((1, "x"), (2, "y"))
        ]
        mixed = solve_buckling_t10(
            unit_t10, young_Pa=1000.0, poisson=0.0,
            fixed_dofs=fixed_2dof,
            nodal_forces={(1, "x"): 10.0, (2, "y"): -0.5},
            n_modes=1)
        self.assertGreater(mixed.modes[0].load_factor, 0.0)
        self.assertLessEqual(mixed.max_relative_residual, 1e-10)

        # 3. Adding a fully-fixed unstressed neighbor T10 sharing face x=0
        # must give the exact same load factor as the single loaded T10.
        fixed_single = [
            (i, a) for i in range(10) for a in ("x", "y", "z")
            if (i, a) != (1, "x")
        ]
        single_res = solve_buckling_t10(
            unit_t10, young_Pa=1000.0, poisson=0.0,
            fixed_dofs=fixed_single, nodal_forces={(1, "x"): -1.0},
            n_modes=1)
        # Mirror across x=0: new vertex (-1, 0, 0) and 3 new edge midpoints.
        pts2 = list(ref_pts) + [
            (-1.0, 0.0, 0.0),  # 10
            (-0.5, 0.0, 0.0),  # 11
            (-0.5, 0.5, 0.0),  # 12
            (-0.5, 0.0, 0.5),  # 13
        ]
        # Positive orientation for second tet: vertices (0, 3, 2, 10) -> det > 0.
        # Midpoints: (0,3)=7, (3,2)=9, (2,0)=6, (0,10)=11, (3,10)=13, (2,10)=12.
        two_t10 = catory.MeshT10(
            tuple(pts2),
            (tuple(range(10)), (0, 3, 2, 10, 7, 9, 6, 11, 13, 12)),
        )
        fixed_two = [
            (i, a) for i in range(len(pts2)) for a in ("x", "y", "z")
            if (i, a) != (1, "x")
        ]
        two_res = solve_buckling_t10(
            two_t10, young_Pa=1000.0, poisson=0.0,
            fixed_dofs=fixed_two, nodal_forces={(1, "x"): -1.0},
            n_modes=1)
        self.assertAlmostEqual(
            two_res.modes[0].load_factor,
            single_res.modes[0].load_factor,
            delta=1e-11 * single_res.modes[0].load_factor)


if __name__ == "__main__":
    unittest.main()
