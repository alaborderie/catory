"""Quadratic T6 plane elasticity: exact patch tests, cantilever, refusals."""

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
from catory.t6 import MeshT6, T6Result, solve_t6, t3_to_t6  # noqa: E402


def _solve_t3_cst(mesh, young, poisson, fixed, forces):
    """Independent small plane-stress CST reference used for the T3 comparison."""
    free_map = {}
    for node in range(len(mesh.points)):
        for axis in (0, 1):
            if (node, axis) not in fixed:
                free_map[(node, axis)] = len(free_map)
    n = len(free_map)
    K = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    for dof, value in forces.items():
        index = free_map.get(dof)
        if index is not None:
            rhs[index] += value
    c = young / (1.0 - poisson * poisson)
    D = ((c, c * poisson, 0.0),
         (c * poisson, c, 0.0),
         (0.0, 0.0, c * (1.0 - poisson) / 2.0))
    for cell in mesh.cells:
        (x1, y1), (x2, y2), (x3, y3) = [mesh.points[i] for i in cell]
        area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        area = area2 / 2.0
        b = [y2 - y3, y3 - y1, y1 - y2]
        cc = [x3 - x2, x1 - x3, x2 - x1]
        B = [[0.0] * 6 for _ in range(3)]
        for k in range(3):
            B[0][2 * k] = b[k] / area2
            B[1][2 * k + 1] = cc[k] / area2
            B[2][2 * k] = cc[k] / area2
            B[2][2 * k + 1] = b[k] / area2
        DB = [[sum(D[r][k] * B[k][j] for k in range(3)) for j in range(6)]
              for r in range(3)]
        Ke = [[area * sum(B[r][i] * DB[r][j] for r in range(3))
               for j in range(6)] for i in range(6)]
        dofs = []
        for node in cell:
            dofs += [free_map.get((node, 0), -1), free_map.get((node, 1), -1)]
        for i in range(6):
            gi = dofs[i]
            if gi < 0:
                continue
            for j in range(6):
                gj = dofs[j]
                if gj >= 0:
                    K[gi][gj] += Ke[i][j]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = K[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(value) if i == j else value / L[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x, free_map


def _guided_clamp_fixed(mesh, height):
    """Clamp rotation along x=0 while allowing Poisson contraction at the root."""
    left = [i for i, (x, _) in enumerate(mesh.points) if abs(x) <= 1e-12]
    fixed = {(i, "x"): 0.0 for i in left}
    pin = min(left, key=lambda i: abs(mesh.points[i][1] - height / 2.0))
    fixed[(pin, "y")] = 0.0
    return fixed


def _tip_shear_forces(mesh, length, force_y):
    right = [i for i, (x, _) in enumerate(mesh.points) if abs(x - length) <= 1e-12]
    ordered = sorted(right, key=lambda i: mesh.points[i][1])
    assert len(ordered) == 3
    weights = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
    return {(node, "y"): force_y * weight
            for node, weight in zip(ordered, weights)}


class MeshPromotion(unittest.TestCase):
    def test_preserves_vertices_and_shares_midpoint_edges(self):
        mesh = catory.rectangle(2.0, 1.0, 2, 1)
        promoted = t3_to_t6(mesh)
        self.assertIsInstance(promoted, MeshT6)
        n_original = len(mesh.points)
        self.assertEqual(promoted.points[:n_original], tuple(mesh.points))
        # 6 vertices + 9 distinct edges (3 horizontal, 4 vertical, 2 diagonal).
        self.assertEqual(len(promoted.points), 15)
        self.assertEqual(len(promoted.cells), len(mesh.cells))

        edge_nodes = {}
        for original, cell in zip(mesh.cells, promoted.cells):
            self.assertEqual(cell[:3], original)
            edges = ((original[0], original[1]),
                     (original[1], original[2]),
                     (original[2], original[0]))
            for offset, (a, b) in enumerate(edges):
                midpoint = cell[3 + offset]
                key = tuple(sorted((a, b)))
                if key in edge_nodes:
                    self.assertEqual(edge_nodes[key], midpoint)
                else:
                    edge_nodes[key] = midpoint
                (xa, ya), (xb, yb) = promoted.points[a], promoted.points[b]
                xm, ym = promoted.points[midpoint]
                self.assertAlmostEqual(xm, 0.5 * (xa + xb), places=15)
                self.assertAlmostEqual(ym, 0.5 * (ya + yb), places=15)
        self.assertEqual(len(edge_nodes), 9)
        self.assertEqual(len(set(edge_nodes.values())), 9)
        self.assertEqual(t3_to_t6(mesh), promoted)

    def test_refuses_non_mesh_and_3d(self):
        with self.assertRaises(catory.ModelError):
            t3_to_t6(object())
        box = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaises(catory.ModelError):
            t3_to_t6(box)


class QuadraticPatchTest(unittest.TestCase):
    E = 210e9
    nu = 0.3
    thickness = 1.0
    height = 0.5
    moment = 1.0

    @classmethod
    def setUpClass(cls):
        cls.mesh3 = catory.rectangle(2.0, cls.height, 2, 1)
        cls.mesh = t3_to_t6(cls.mesh3)
        cls.inertia = cls.thickness * cls.height ** 3 / 12.0

    def exact_bending(self, x, y):
        factor = self.moment / (self.E * self.inertia)
        return (factor * x * y,
                -0.5 * factor * (x * x + self.nu * y * y))

    def test_quadratic_bending_field_is_exact(self):
        fixed = {}
        interior = []
        for index, (x, y) in enumerate(self.mesh.points):
            on_boundary = (abs(x) <= 1e-12 or abs(x - 2.0) <= 1e-12
                           or abs(y) <= 1e-12 or abs(y - self.height) <= 1e-12)
            if on_boundary:
                ux, uy = self.exact_bending(x, y)
                fixed[(index, "x")] = ux
                fixed[(index, "y")] = uy
            else:
                interior.append(index)
        self.assertEqual(len(interior), 3)

        result = solve_t6(
            self.mesh, young_Pa=self.E, poisson=self.nu,
            thickness_m=self.thickness, fixed_dofs=fixed)
        self.assertEqual(result.n_nodes, len(self.mesh.points))
        self.assertEqual(result.n_elements, len(self.mesh.cells))
        self.assertEqual(result.n_free_dofs, 2 * len(interior))
        self.assertFalse(result.plane_strain)
        self.assertLess(result.relative_residual, 1e-12)
        for name, value in (("sum_fx_N", result.sum_fx_N),
                            ("sum_fy_N", result.sum_fy_N),
                            ("sum_mz_Nm", result.sum_mz_Nm)):
            self.assertLess(abs(value), 1e-10, name)

        for index in interior:
            x, y = self.mesh.points[index]
            ux, uy = self.exact_bending(x, y)
            self.assertLess(abs(result.displacements[index][0] - ux), 1e-12)
            self.assertLess(abs(result.displacements[index][1] - uy), 1e-12)

        for cell, (sxx, syy, sxy, von_mises) in zip(
                self.mesh.cells, result.element_stresses_Pa):
            centroid_y = sum(self.mesh.points[node][1] for node in cell[:3]) / 3.0
            expected = self.moment * centroid_y / self.inertia
            self.assertLess(abs(sxx - expected), 1e-12)
            self.assertLess(abs(syy), 1e-12)
            self.assertLess(abs(sxy), 1e-12)
            self.assertLess(abs(von_mises - abs(expected)), 1e-12)

    def test_nonzero_prescribed_linear_field(self):
        strain = 1e-3
        fixed = {}
        interior = []
        for index, (x, y) in enumerate(self.mesh.points):
            on_boundary = (abs(x) <= 1e-12 or abs(x - 2.0) <= 1e-12
                           or abs(y) <= 1e-12 or abs(y - self.height) <= 1e-12)
            if on_boundary:
                fixed[(index, "x")] = strain * x
                fixed[(index, "y")] = -self.nu * strain * y
            else:
                interior.append(index)
        result = solve_t6(
            self.mesh, young_Pa=self.E, poisson=self.nu,
            thickness_m=self.thickness, fixed_dofs=fixed)
        self.assertEqual(result.n_free_dofs, 2 * len(interior))
        for index in interior:
            x, y = self.mesh.points[index]
            self.assertLess(
                abs(result.displacements[index][0] - strain * x), 1e-12)
            self.assertLess(
                abs(result.displacements[index][1] + self.nu * strain * y), 1e-12)
        expected = self.E * strain
        for sxx, syy, sxy, von_mises in result.element_stresses_Pa:
            self.assertLess(abs(sxx - expected), 1e-9 * abs(expected))
            self.assertLess(abs(syy), 1e-9 * abs(expected))
            self.assertLess(abs(sxy), 1e-9 * abs(expected))
            self.assertLess(abs(von_mises - abs(sxx)), 1e-9 * abs(expected))


class CantileverT6(unittest.TestCase):
    length = 5.0
    height = 1.0
    young = 210e9
    poisson = 0.3
    load = 100.0  # N downward at the free end

    def test_four_by_one_matches_timoshenko_without_shear_locking(self):
        mesh = t3_to_t6(catory.rectangle(
            self.length, self.height, 4, 1))
        fixed = _guided_clamp_fixed(mesh, self.height)
        forces = _tip_shear_forces(mesh, self.length, -self.load)
        result = solve_t6(
            mesh, young_Pa=self.young, poisson=self.poisson,
            thickness_m=1.0, fixed_dofs=fixed, nodal_forces=forces)

        right = [i for i, (x, _) in enumerate(mesh.points)
                 if abs(x - self.length) <= 1e-12]
        tip = min(right, key=lambda i: abs(
            mesh.points[i][1] - self.height / 2.0))
        deflection = abs(result.displacements[tip][1])

        inertia = self.height ** 3 / 12.0
        area = self.height
        shear_modulus = self.young / (2.0 * (1.0 + self.poisson))
        bending = self.load * self.length ** 3 / (3.0 * self.young * inertia)
        shear = self.load * self.length / (
            (5.0 / 6.0) * shear_modulus * area)
        timoshenko = bending + shear
        error = deflection / timoshenko - 1.0
        self.assertLess(abs(error), 0.01)
        self.assertLess(result.relative_residual, 1e-12)
        for name, value in (("sum_fx_N", result.sum_fx_N),
                            ("sum_fy_N", result.sum_fy_N),
                            ("sum_mz_Nm", result.sum_mz_Nm)):
            self.assertLess(abs(value), 1e-10, name)

        # The clamped-edge reaction balances the applied shear force and moment.
        reaction_fx = sum(
            result.reactions[node][0] for node in range(len(mesh.points)))
        reaction_fy = sum(
            result.reactions[node][1] for node in range(len(mesh.points)))
        self.assertLess(abs(reaction_fx), 1e-8 * self.load)
        self.assertLess(abs(reaction_fy + forces_total(forces)), 1e-8 * self.load)
        reaction_mz = sum(
            x * result.reactions[node][1] - y * result.reactions[node][0]
            for node, (x, y) in enumerate(mesh.points))
        applied_mz = sum(
            x * value for (node, _), value in forces.items()
            for x in (mesh.points[node][0],))
        self.assertLess(abs(reaction_mz + applied_mz), 1e-8 * self.load * self.length)

        # The coarse 4x1 CST mesh locks in shear by a large margin.
        mesh3 = catory.rectangle(self.length, self.height, 4, 1)
        left3 = [i for i, (x, _) in enumerate(mesh3.points)
                 if abs(x) <= 1e-12]
        fixed3 = {(i, 0): 0.0 for i in left3}
        pin3 = min(left3, key=lambda i: mesh3.points[i][1])
        fixed3[(pin3, 1)] = 0.0
        right3 = [i for i, (x, _) in enumerate(mesh3.points)
                  if abs(x - self.length) <= 1e-12]
        forces3 = {(i, 1): -self.load / len(right3) for i in right3}
        solution3, map3 = _solve_t3_cst(
            mesh3, self.young, self.poisson, fixed3, forces3)
        deflection3 = abs(sum(
            solution3[map3[(i, 1)]] for i in right3) / len(right3))
        error3 = deflection3 / timoshenko - 1.0
        self.assertGreater(abs(error3), 0.5)


def forces_total(forces):
    return sum(forces.values())


class PlaneHypotheses(unittest.TestCase):
    def test_plane_stress_and_plane_strain_stiffness(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
        strain = 1e-3
        fixed = {}
        interior = []
        for index, (x, y) in enumerate(mesh.points):
            on_boundary = (abs(x) <= 1e-12 or abs(x - 1.0) <= 1e-12
                           or abs(y) <= 1e-12 or abs(y - 1.0) <= 1e-12)
            if on_boundary:
                fixed[(index, "x")] = strain * x
                fixed[(index, "y")] = 0.0
            else:
                interior.append(index)
        self.assertEqual(len(interior), 1)

        young = 210e9
        poisson = 0.3
        stress = solve_t6(
            mesh, young_Pa=young, poisson=poisson, thickness_m=2.0,
            plane_strain=False, fixed_dofs=fixed)
        strain_result = solve_t6(
            mesh, young_Pa=young, poisson=poisson, thickness_m=2.0,
            plane_strain=True, fixed_dofs=fixed)
        self.assertFalse(stress.plane_strain)
        self.assertTrue(strain_result.plane_strain)
        for result in (stress, strain_result):
            for index in interior:
                x, y = mesh.points[index]
                self.assertLess(
                    abs(result.displacements[index][0] - strain * x), 1e-12)
                self.assertLess(abs(result.displacements[index][1]), 1e-12)

        plane_stress_xx = young / (1.0 - poisson * poisson) * strain
        plane_stress_yy = poisson * plane_stress_xx
        plane_stress_vm = math.sqrt(
            plane_stress_xx ** 2 - plane_stress_xx * plane_stress_yy
            + plane_stress_yy ** 2)
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        plane_strain_xx = factor * (1.0 - poisson) * strain
        plane_strain_yy = factor * poisson * strain
        plane_strain_zz = poisson * (plane_strain_xx + plane_strain_yy)
        expected_vm = math.sqrt(0.5 * (
            (plane_strain_xx - plane_strain_yy) ** 2
            + (plane_strain_yy - plane_strain_zz) ** 2
            + (plane_strain_zz - plane_strain_xx) ** 2))
        for sxx, syy, sxy, von_mises in stress.element_stresses_Pa:
            self.assertLess(abs(sxx - plane_stress_xx), 1e-9 * plane_stress_xx)
            self.assertLess(abs(syy - plane_stress_yy), 1e-9 * plane_stress_yy)
            self.assertLess(abs(sxy), 1e-9 * plane_stress_xx)
            self.assertLess(
                abs(von_mises - plane_stress_vm),
                1e-9 * plane_stress_xx)
        for sxx, syy, sxy, von_mises in strain_result.element_stresses_Pa:
            self.assertLess(
                abs(sxx - plane_strain_xx), 1e-9 * plane_strain_xx)
            self.assertLess(
                abs(syy - plane_strain_yy), 1e-9 * plane_strain_yy)
            self.assertLess(abs(sxy), 1e-9 * plane_strain_xx)
            self.assertLess(abs(von_mises - expected_vm), 1e-9 * expected_vm)
        self.assertGreater(plane_strain_xx, plane_stress_xx)


class Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 1))
        cls.left = [i for i, (x, _) in enumerate(cls.mesh.points)
                    if abs(x) <= 1e-12]
        cls.fixed = [(node, axis) for node in cls.left for axis in ("x", "y")]
        cls.base = {
            "young_Pa": 210e9,
            "poisson": 0.3,
            "thickness_m": 1.0,
            "plane_strain": False,
            "fixed_dofs": cls.fixed,
        }

    def test_huge_integers_raise_model_error_without_huge_message(self):
        huge = 10 ** 5000
        for key in ("young_Pa", "poisson", "thickness_m", "plane_strain"):
            with self.subTest(key=key):
                with self.assertRaises(catory.ModelError) as caught:
                    solve_t6(self.mesh, **dict(self.base, **{key: huge}))
                self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="fixed_displacement"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_t6(self.mesh, **dict(
                    self.base, fixed_dofs={(0, "x"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="nodal_force"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_t6(self.mesh, **dict(
                    self.base, nodal_forces={(0, "y"): huge}))
            self.assertLess(len(str(caught.exception)), 500)
        with self.subTest(key="node_index"):
            with self.assertRaises(catory.ModelError) as caught:
                solve_t6(self.mesh, **dict(
                    self.base, fixed_dofs={(huge, "x"): 0.0}))
            self.assertLess(len(str(caught.exception)), 500)

    def test_material_and_geometry_guardrails(self):
        for key, value in (
                ("young_Pa", 0.0), ("young_Pa", -1.0),
                ("young_Pa", float("nan")), ("young_Pa", float("inf")),
                ("young_Pa", True), ("young_Pa", "210e9"),
                ("poisson", float("nan")), ("poisson", float("inf")),
                ("poisson", True),
                ("thickness_m", 0.0), ("thickness_m", -1.0),
                ("thickness_m", float("nan")), ("thickness_m", True),
                ("plane_strain", 1), ("plane_strain", "yes")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(catory.ModelError):
                    solve_t6(self.mesh, **dict(self.base, **{key: value}))
        for plane_strain in (False, True):
            for bad_nu in (math.nextafter(0.5, 0.0), math.nextafter(-1.0, 0.0)):
                with self.subTest(plane_strain=plane_strain, nu=bad_nu):
                    with self.assertRaisesRegex(
                            catory.ModelError, "singular limits"):
                        solve_t6(
                            self.mesh, **dict(
                                self.base, poisson=bad_nu,
                                plane_strain=plane_strain))

    def test_degenerate_and_inverted_elements_refused(self):
        degenerate = MeshT6(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
                    (0.5, 0.0), (1.5, 0.0), (1.0, 0.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted"):
            solve_t6(degenerate, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y")])
        inverted = MeshT6(
            points=((0.0, 0.0), (0.0, 1.0), (1.0, 0.0),
                    (0.0, 0.5), (0.5, 0.5), (0.5, 0.0)),
            cells=((0, 1, 2, 3, 4, 5),))
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted"):
            solve_t6(inverted, young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y")])
        # A clockwise T3 mesh promotes cleanly but is refused by the solver.
        clockwise = catory.Mesh(
            [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)], [(0, 1, 2)])
        with self.assertRaisesRegex(
                catory.ModelError, "Jacobian|degenerate|inverted"):
            solve_t6(t3_to_t6(clockwise), young_Pa=1e6, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y")])

    def test_mechanisms_and_free_dof_limits(self):
        with self.assertRaisesRegex(
                catory.ModelError, "definite|mechanism|rigid"):
            solve_t6(self.mesh, young_Pa=210e9, poisson=0.3)
        with self.assertRaisesRegex(
                catory.ModelError, "definite|mechanism|rigid"):
            solve_t6(self.mesh, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=[(0, "x"), (0, "y")])
        all_fixed = {
            (node, axis): 0.0
            for node in range(len(self.mesh.points)) for axis in ("x", "y")
        }
        with self.assertRaisesRegex(catory.ModelError, "free DOF"):
            solve_t6(self.mesh, young_Pa=210e9, poisson=0.3,
                     fixed_dofs=all_fixed)

        big = t3_to_t6(catory.rectangle(1.0, 1.0, 12, 3))
        with self.assertRaisesRegex(catory.ModelError, "300"):
            solve_t6(big, young_Pa=210e9, poisson=0.3)
        with self.assertRaises(catory.ModelError):
            solve_t6(catory.rectangle(1.0, 1.0, 2, 1),
                     young_Pa=210e9, poisson=0.3)

    def test_ill_conditioned_sliver_fails_strict_residual(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1e-4, 3, 1))
        fixed = [(node, axis) for node, (x, _) in enumerate(mesh.points)
                 if abs(x) <= 1e-15 for axis in ("x", "y")]
        xmax = max(x for x, _ in mesh.points)
        loaded = min(node for node, (x, _) in enumerate(mesh.points)
                     if abs(x - xmax) <= 1e-12)
        with self.assertRaises((catory.ModelError, catory.SolveFailed)):
            solve_t6(
                mesh, young_Pa=1.0, poisson=0.3, fixed_dofs=fixed,
                nodal_forces={(loaded, "y"): 1.0})

    def test_astra_regressions_jacobian_mechanism_overflow_and_von_mises(self):
        # 1. Negative corner Jacobian with shifted midside node m01=(0.2, 0).
        bad_mid = MeshT6(
            points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                    (0.2, 0.0), (0.5, 0.5), (0.0, 0.5)),
            cells=((0, 1, 2, 3, 4, 5),),
        )
        with self.assertRaisesRegex(catory.ModelError, "Jacobian"):
            solve_t6(
                bad_mid, young_Pa=1.0, poisson=0.3,
                fixed_dofs=[(0, "x"), (0, "y"), (1, "y")])
        # 2. Unsupported single T6 triangle with zero load is a mechanism.
        unit_t6 = t3_to_t6(
            catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)]))
        with self.assertRaisesRegex(catory.ModelError, "mechanism|rigid|definite"):
            solve_t6(unit_t6, young_Pa=1.0, poisson=0.3, fixed_dofs=())
        # 3. _matvec overflow raises SolveFailed, never ValueError.
        with self.assertRaises(catory.SolveFailed):
            solve_t6(
                unit_t6, young_Pa=1e-170, poisson=0.3,
                fixed_dofs=[(0, "x"), (0, "y"), (2, "x")],
                nodal_forces={(1, "x"): 1e140})
        # 4. Huge force/thickness near f64 max never overflows to 0 residual.
        one_free = [(n, ax) for n in range(6) for ax in ("x", "y")
                    if (n, ax) != (1, "x")]
        with self.assertRaises(catory.SolveFailed):
            solve_t6(
                unit_t6, young_Pa=10.0, poisson=0.3, thickness_m=1e306,
                fixed_dofs=one_free, nodal_forces={(1, "x"): 9e307})
        # 5. Von Mises does not underflow at 1e-170 or overflow at 1e160.
        tiny = solve_t6(
            unit_t6, young_Pa=1e-170, poisson=0.0,
            fixed_dofs=[(0, "x"), (0, "y"), (2, "x"), (5, "x")],
            nodal_forces={(1, "x"): 1e-170})
        self.assertGreater(tiny.element_stresses_Pa[0][3], 0.0)
        huge = solve_t6(
            unit_t6, young_Pa=1.0, poisson=0.0,
            fixed_dofs=[(0, "x"), (0, "y"), (2, "x"), (5, "x")],
            nodal_forces={(1, "x"): 1e160})
        self.assertTrue(math.isfinite(huge.element_stresses_Pa[0][3]))
        self.assertGreater(huge.element_stresses_Pa[0][3], 1e159)
        # 6. t3_to_t6 refuses altered Mesh with collinear vertices.
        altered = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        altered.points = ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))
        with self.assertRaisesRegex(catory.ModelError, "collinear|area"):
            t3_to_t6(altered)


class JsonAndVtu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 1))
        left = [i for i, (x, _) in enumerate(cls.mesh.points)
                if abs(x) <= 1e-12]
        fixed = [(node, axis) for node in left for axis in ("x", "y")]
        right = [i for i, (x, _) in enumerate(cls.mesh.points)
                 if abs(x - 1.0) <= 1e-12]
        cls.result = solve_t6(
            cls.mesh, young_Pa=210e9, poisson=0.3, fixed_dofs=fixed,
            nodal_forces={(right[0], "y"): -10.0})

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        self.assertIsInstance(self.result, T6Result)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"displacements", "reactions", "element_stresses_Pa",
             "n_nodes", "n_elements", "n_free_dofs", "plane_strain",
             "relative_residual", "sum_fx_N", "sum_fy_N", "sum_mz_Nm"})
        self.assertEqual(len(decoded["displacements"]), self.result.n_nodes)
        self.assertEqual(len(decoded["reactions"]), self.result.n_nodes)
        self.assertEqual(len(decoded["element_stresses_Pa"]),
                         self.result.n_elements)
        self.assertTrue(all(len(row) == 2 for row in decoded["displacements"]))
        self.assertTrue(all(len(row) == 4
                            for row in decoded["element_stresses_Pa"]))
        self.assertEqual(decoded["plane_strain"], False)
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_dofs"], self.result.n_free_dofs)

    def test_write_vtu_type_22_and_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t6.vtu"
            self.result.write_vtu(self.mesh, path)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"],
                             str(self.result.n_nodes))
            self.assertEqual(piece.attrib["NumberOfCells"],
                             str(self.result.n_elements))
            arrays = {node.attrib["Name"]: node
                      for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(arrays["types"].text.split(),
                             ["22"] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(6 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(len(connectivity), 6 * self.result.n_elements)
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(len(points.text.split()), 3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(point_names, {"displacement_m", "reaction_N"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names, {"stress_Pa", "von_mises_Pa"})

    def test_write_vtu_refuses_symlinks_on_path_and_parents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link)
            self.assertEqual(real_file.read_text(encoding="utf-8"),
                             "do not touch")

            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            parent_path = linked_dir / "out.vtu"
            with self.assertRaisesRegex(catory.ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, parent_path)
            self.assertFalse((real_dir / "out.vtu").exists())

        with self.assertRaises(catory.ModelError):
            self.result.write_vtu(catory.rectangle(1.0, 1.0, 2, 1),
                                  Path(tempfile.gettempdir()) / "unused.vtu")


if __name__ == "__main__":
    unittest.main()
