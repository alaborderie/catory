"""2D and 3D pin-jointed trusses: analytic cases, JSON and refusals."""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.truss import (DENSE_DOF_LIMIT, TrussElementResult,  # noqa: E402
                          TrussMember, TrussResult, _matvec,
                          _scaled_relative_residual, solve_truss_2d,
                          solve_truss_3d)


E = 210e9
A = 0.01
P = 1000.0


class TrussCase(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-12):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")

    def assertSmall(self, value, limit=1e-8):
        self.assertTrue(math.isfinite(value), value)
        self.assertLessEqual(abs(value), limit)


class TestTruss2DAnalytic(TrussCase):
    def test_triangular_truss_analytic_and_translation(self):
        # 8-3-5 half triangle: pin at 0, roller at 1, load at apex 2.
        L = 8.0
        H = 3.0
        nodes = [(0.0, 0.0), (L, 0.0), (L / 2.0, H)]
        members = [
            TrussMember(0, 1, E, A),
            TrussMember(0, 2, E, A),
            TrussMember(1, 2, E, A),
        ]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        forces = {(2, "y"): -P}
        result = solve_truss_2d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        self.assertEqual(result.dim, 2)
        self.assertEqual(result.n_nodes, 3)
        self.assertEqual(result.n_elements, 3)
        self.assertEqual(result.n_free_dofs, 3)
        expected = (2.0 * P / 3.0, -5.0 * P / 6.0, -5.0 * P / 6.0)
        for element, force in zip(result.element_forces, expected):
            self.assertClose(element.axial_force_N, force)
            self.assertClose(element.axial_stress_Pa, force / A)
            self.assertClose(
                element.axial_strain, force / (E * A))
        self.assertClose(result.element_forces[0].length_m, 8.0)
        self.assertClose(result.element_forces[1].length_m, 5.0)
        self.assertClose(result.element_forces[2].length_m, 5.0)
        self.assertClose(result.reactions[0][0], 0.0,
                         rel=0.0, abs_tol=1e-9)
        self.assertClose(result.reactions[0][1], P / 2.0)
        self.assertClose(result.reactions[1][0], 0.0)
        self.assertClose(result.reactions[1][1], P / 2.0)
        self.assertEqual(result.reactions[2], (0.0, 0.0))
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

        # Exact translation invariance at 2**52 (integer offsets stay exact).
        B = float(2**52)
        shifted_nodes = [(x + B, y + B) for x, y in nodes]
        shifted = solve_truss_2d(
            shifted_nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        self.assertEqual(shifted.element_forces[0].length_m, 8.0)
        self.assertEqual(shifted.element_forces[1].length_m, 5.0)
        for before, after in zip(result.displacements, shifted.displacements):
            for a, b in zip(before, after):
                self.assertClose(b, a)
        for before, after in zip(result.reactions, shifted.reactions):
            for a, b in zip(before, after):
                self.assertClose(b, a)
        for before, after in zip(
                result.element_forces, shifted.element_forces):
            self.assertClose(after.axial_force_N, before.axial_force_N)
        self.assertSmall(shifted.relative_residual, 1e-10)
        self.assertSmall(shifted.equilibrium_N, 1e-8)
        self.assertSmall(shifted.moment_equilibrium_N_m, 1e-8)

    def test_rotation_invariance_2d(self):
        L = 3.0
        H = 2.0
        nodes = [(0.0, 0.0), (L, 0.0), (L / 2.0, H)]
        members = [
            TrussMember(0, 1, E, A),
            TrussMember(0, 2, E, A),
            TrussMember(1, 2, E, A),
        ]
        fixed = {
            (0, "x"): 0.0, (0, "y"): 0.0,
            (1, "x"): 0.0, (1, "y"): 0.0,
        }
        forces = {(2, "x"): 300.0, (2, "y"): -P}
        base = solve_truss_2d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        angle = 0.7
        c = math.cos(angle)
        s = math.sin(angle)

        def rotate_point(point):
            x, y = point
            return (c * x - s * y, s * x + c * y)

        rotated_nodes = [rotate_point(point) for point in nodes]
        rotated_forces = {}
        for node in range(len(nodes)):
            fx = forces.get((node, "x"), 0.0)
            fy = forces.get((node, "y"), 0.0)
            rfx = c * fx - s * fy
            rfy = s * fx + c * fy
            if rfx != 0.0:
                rotated_forces[(node, "x")] = rfx
            if rfy != 0.0:
                rotated_forces[(node, "y")] = rfy
        rotated = solve_truss_2d(
            rotated_nodes, members, fixed_dofs=fixed,
            nodal_forces=rotated_forces)
        for before, after in zip(base.displacements, rotated.displacements):
            ex = c * before[0] - s * before[1]
            ey = s * before[0] + c * before[1]
            self.assertClose(after[0], ex, rel=1e-9, abs_tol=1e-12)
            self.assertClose(after[1], ey, rel=1e-9, abs_tol=1e-12)
        for before, after in zip(base.reactions, rotated.reactions):
            ex = c * before[0] - s * before[1]
            ey = s * before[0] + c * before[1]
            self.assertClose(after[0], ex, rel=1e-8, abs_tol=1e-7)
            self.assertClose(after[1], ey, rel=1e-8, abs_tol=1e-7)
        for before, after in zip(
                base.element_forces, rotated.element_forces):
            self.assertClose(
                after.length_m, before.length_m, rel=1e-9, abs_tol=1e-12)
            self.assertClose(
                after.axial_force_N, before.axial_force_N,
                rel=1e-8, abs_tol=1e-7)
            self.assertClose(
                after.axial_stress_Pa, before.axial_stress_Pa,
                rel=1e-8, abs_tol=1e-4)
        self.assertSmall(rotated.relative_residual, 1e-10)
        self.assertSmall(rotated.equilibrium_N, 1e-8)
        self.assertSmall(rotated.moment_equilibrium_N_m, 1e-8)

    def test_hyperstatic_three_bar_thermal_prestrain(self):
        theta = 1.2e-4
        L = 3.0
        H = 2.0
        nodes = [(0.0, 0.0), (L, 0.0), (L / 2.0, H)]
        members = [
            TrussMember(0, 1, E, A, thermal_strain=theta),
            TrussMember(0, 2, E, A),
            TrussMember(1, 2, E, A),
        ]
        fixed = [
            (0, "x"), (0, "y"), (1, "x"), (1, "y"),
        ]
        result = solve_truss_2d(
            nodes, members, fixed_dofs=fixed)
        self.assertEqual(result.n_free_dofs, 2)
        base_bar = result.element_forces[0]
        self.assertClose(base_bar.axial_force_N, -E * A * theta)
        self.assertClose(base_bar.axial_stress_Pa, -E * theta)
        self.assertClose(base_bar.axial_strain, 0.0,
                         rel=0.0, abs_tol=1e-15)
        for element in result.element_forces[1:]:
            self.assertClose(element.axial_force_N, 0.0,
                             rel=0.0, abs_tol=1e-7)
        self.assertClose(result.reactions[0][0], E * A * theta)
        self.assertClose(result.reactions[1][0], -E * A * theta)
        for row in result.displacements:
            for value in row:
                self.assertClose(value, 0.0, rel=0.0, abs_tol=1e-15)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

        # A bar with one free end expands freely without axial force.
        free = solve_truss_2d(
            [(0.0, 0.0), (L, 0.0)],
            [TrussMember(0, 1, E, A, thermal_strain=theta)],
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y")])
        self.assertClose(free.displacements[1][0], theta * L)
        self.assertClose(free.displacements[1][1], 0.0,
                         rel=0.0, abs_tol=1e-15)
        self.assertClose(free.element_forces[0].axial_force_N, 0.0,
                         rel=0.0, abs_tol=1e-9)
        self.assertClose(free.element_forces[0].axial_strain, theta)
        for row in free.reactions:
            for value in row:
                self.assertClose(value, 0.0, rel=0.0, abs_tol=1e-8)

    def test_extreme_EA_over_L_is_exact(self):
        result = solve_truss_2d(
            [(0.0, 0.0), (1e-100, 0.0)],
            [TrussMember(0, 1, 1e-170, 1e-170)],
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y")],
            nodal_forces={(1, "x"): 1e-240})
        self.assertClose(result.displacements[1][0], 1.0)
        self.assertClose(result.reactions[0][0], -1e-240,
                         rel=1e-12, abs_tol=0.0)
        element = result.element_forces[0]
        self.assertClose(element.length_m, 1e-100)
        self.assertClose(element.axial_force_N, 1e-240,
                         rel=1e-12, abs_tol=0.0)
        self.assertClose(element.axial_stress_Pa, 1e-70,
                         rel=1e-12, abs_tol=0.0)
        self.assertClose(element.axial_strain, 1e100,
                         rel=1e-12, abs_tol=0.0)
        self.assertSmall(result.relative_residual, 1e-10)


class TestTruss3DAnalytic(TrussCase):
    def tetrahedron(self):
        L = 1.0
        nodes = [
            (0.0, 0.0, 0.0), (L, 0.0, 0.0),
            (0.0, L, 0.0), (0.0, 0.0, L),
        ]
        members = [
            TrussMember(0, 1, E, A),
            TrussMember(1, 2, E, A),
            TrussMember(2, 0, E, A),
            TrussMember(0, 3, E, A),
            TrussMember(1, 3, E, A),
            TrussMember(2, 3, E, A),
        ]
        fixed = [
            (node, axis)
            for node in (0, 1, 2)
            for axis in ("x", "y", "z")
        ]
        return nodes, members, fixed

    def test_tetrahedron_analytic_and_six_component_equilibrium(self):
        nodes, members, fixed = self.tetrahedron()
        forces = {(3, "x"): P, (3, "y"): 2.0 * P, (3, "z"): -P}
        result = solve_truss_3d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        self.assertEqual(result.dim, 3)
        self.assertEqual(result.n_nodes, 4)
        self.assertEqual(result.n_elements, 6)
        self.assertEqual(result.n_free_dofs, 3)
        expected = (
            0.0, 0.0, 0.0,
            2.0 * P, -math.sqrt(2.0) * P, -2.0 * math.sqrt(2.0) * P,
        )
        for element, force in zip(result.element_forces, expected):
            self.assertClose(element.axial_force_N, force,
                             rel=1e-12, abs_tol=1e-9)
            self.assertClose(
                element.axial_strain, force / (E * A),
                rel=1e-12, abs_tol=1e-15)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

        # Explicitly check all six global equilibrium components about node 0.
        force_sums = [0.0, 0.0, 0.0]
        moment_sums = [0.0, 0.0, 0.0]
        reference = nodes[0]
        for index, point in enumerate(nodes):
            arms = [point[a] - reference[a] for a in range(3)]
            force = [
                (forces.get((index, "xyz"[a]), 0.0)
                 + result.reactions[index][a])
                for a in range(3)
            ]
            for a in range(3):
                force_sums[a] += force[a]
            moment_sums[0] += arms[1] * force[2] - arms[2] * force[1]
            moment_sums[1] += arms[2] * force[0] - arms[0] * force[2]
            moment_sums[2] += arms[0] * force[1] - arms[1] * force[0]
        for value in force_sums + moment_sums:
            self.assertSmall(value, 1e-8)

    def test_tripod_analytic(self):
        L = 2.0
        Fx, Fy, Fz = 100.0, -200.0, 300.0
        nodes = [(L, 0.0, 0.0), (0.0, L, 0.0), (0.0, 0.0, L),
                 (0.0, 0.0, 0.0)]
        members = [
            TrussMember(0, 3, E, A),
            TrussMember(1, 3, E, A),
            TrussMember(2, 3, E, A),
        ]
        fixed = [
            (node, axis)
            for node in (0, 1, 2)
            for axis in ("x", "y", "z")
        ]
        result = solve_truss_3d(
            nodes, members, fixed_dofs=fixed,
            nodal_forces={(3, "x"): Fx, (3, "y"): Fy, (3, "z"): Fz})
        stiffness = E * A / L
        apex = result.displacements[3]
        self.assertClose(apex[0], Fx / stiffness)
        self.assertClose(apex[1], Fy / stiffness)
        self.assertClose(apex[2], Fz / stiffness)
        expected = (-Fx, -Fy, -Fz)
        for element, force in zip(result.element_forces, expected):
            self.assertClose(element.axial_force_N, force)
        self.assertClose(result.reactions[0][0], -Fx)
        self.assertClose(result.reactions[1][1], -Fy)
        self.assertClose(result.reactions[2][2], -Fz)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

    def test_rotation_invariance_3d(self):
        nodes, members, fixed = self.tetrahedron()
        forces = {(3, "x"): P, (3, "y"): 2.0 * P, (3, "z"): -P}
        base = solve_truss_3d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        axis = (1.0, 2.0, 3.0)
        norm = math.sqrt(sum(value * value for value in axis))
        ux, uy, uz = (value / norm for value in axis)
        angle = 0.8
        c = math.cos(angle)
        s = math.sin(angle)
        t = 1.0 - c
        R = (
            (t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy),
            (t * uy * ux + s * uz, t * uy * uy + c, t * uy * uz - s * ux),
            (t * uz * ux - s * uy, t * uz * uy + s * ux, t * uz * uz + c),
        )

        def rotate(vector):
            return tuple(
                sum(R[row][col] * vector[col] for col in range(3))
                for row in range(3))

        rotated_nodes = [rotate(point) for point in nodes]
        # Rotate the load components directly from the base force vector.
        apex_force = (P, 2.0 * P, -P)
        rotated_apex = rotate(apex_force)
        rotated_forces = {
            (3, "x"): rotated_apex[0],
            (3, "y"): rotated_apex[1],
            (3, "z"): rotated_apex[2],
        }
        rotated = solve_truss_3d(
            rotated_nodes, members, fixed_dofs=fixed,
            nodal_forces=rotated_forces)
        for before, after in zip(base.displacements, rotated.displacements):
            expected = rotate(before)
            for a, b in zip(after, expected):
                self.assertClose(a, b, rel=1e-9, abs_tol=1e-12)
        for before, after in zip(base.reactions, rotated.reactions):
            expected = rotate(before)
            for a, b in zip(after, expected):
                self.assertClose(a, b, rel=1e-8, abs_tol=1e-7)
        for before, after in zip(
                base.element_forces, rotated.element_forces):
            self.assertClose(
                after.length_m, before.length_m, rel=1e-9, abs_tol=1e-12)
            self.assertClose(
                after.axial_force_N, before.axial_force_N,
                rel=1e-8, abs_tol=1e-7)
        self.assertSmall(rotated.relative_residual, 1e-10)
        self.assertSmall(rotated.equilibrium_N, 1e-8)
        self.assertSmall(rotated.moment_equilibrium_N_m, 1e-8)


class TestTrussContract(TrussCase):
    def test_frozen_dataclasses_and_strict_json(self):
        member = TrussMember(0, 1, E, A, thermal_strain=1e-4)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            member.young_Pa = 1.0
        result = solve_truss_2d(
            [(0.0, 0.0), (1.0, 0.0)], [TrussMember(0, 1, E, A)],
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y")],
            nodal_forces={(1, "x"): 100.0})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.relative_residual = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.element_forces[0].axial_force_N = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            member.area_m2 = 1.0
        self.assertEqual(set(member.to_dict()), {
            "node_i", "node_j", "young_Pa", "area_m2", "thermal_strain",
        })
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dim", "displacements", "reactions", "element_forces",
            "relative_residual", "equilibrium_N",
            "moment_equilibrium_N_m", "n_nodes", "n_elements",
            "n_free_dofs",
        })
        self.assertEqual(set(payload["element_forces"][0]), {
            "element", "length_m", "axial_force_N", "axial_stress_Pa",
            "axial_strain",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        with self.assertRaises(ModelError):
            TrussMember(0, 1, math.nan, A)
        with self.assertRaises(ModelError):
            TrussElementResult(0, 1.0, math.inf, 0.0, 0.0)
        with self.assertRaises(ModelError):
            TrussResult(
                dim=2,
                displacements=((math.inf, 0.0),),
                reactions=((0.0, 0.0),),
                element_forces=(),
                relative_residual=0.0,
                equilibrium_N=0.0,
                moment_equilibrium_N_m=0.0,
                n_nodes=1,
                n_elements=0,
                n_free_dofs=0,
            )
        with self.assertRaises(ModelError):
            TrussResult(
                dim=4,
                displacements=(),
                reactions=(),
                element_forces=(),
                relative_residual=0.0,
                equilibrium_N=0.0,
                moment_equilibrium_N_m=0.0,
                n_nodes=0,
                n_elements=0,
                n_free_dofs=0,
            )

    def test_member_refusals_and_huge_ints(self):
        huge = 10**5000
        for kwargs in (
            {"young_Pa": 0.0}, {"young_Pa": -1.0}, {"young_Pa": True},
            {"young_Pa": math.nan}, {"young_Pa": math.inf},
            {"young_Pa": huge}, {"young_Pa": -huge},
            {"area_m2": 0.0}, {"area_m2": -1.0}, {"area_m2": True},
            {"area_m2": math.nan}, {"area_m2": math.inf},
            {"area_m2": huge}, {"area_m2": -huge},
            {"thermal_strain": True}, {"thermal_strain": math.nan},
            {"thermal_strain": math.inf}, {"thermal_strain": huge},
            {"thermal_strain": -huge},
            {"node_i": True}, {"node_j": -1}, {"node_i": 1.5},
            {"node_i": huge},
        ):
            values = {
                "node_i": 0, "node_j": 1, "young_Pa": E, "area_m2": A,
            }
            values.update(kwargs)
            with self.subTest(case=tuple(sorted(kwargs))):
                with self.assertRaises(ModelError) as context:
                    TrussMember(**values)
                self.assertLess(len(str(context.exception)), 200)

    def test_input_refusals_for_huge_values_and_types(self):
        huge = 10**5000
        member = TrussMember(0, 1, E, A)
        good_nodes = [(0.0, 0.0), (1.0, 0.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        for index, bad_value in enumerate(
                (True, math.nan, math.inf, -math.inf, huge, -huge, "1")):
            with self.subTest(force=index):
                with self.assertRaises(ModelError):
                    solve_truss_2d(
                        good_nodes, [member], fixed_dofs=fixed,
                        nodal_forces={(1, "x"): bad_value})
        for index, bad_value in enumerate((True, math.nan, math.inf, huge, "0")):
            with self.subTest(prescribed=index):
                with self.assertRaises(ModelError):
                    solve_truss_2d(
                        good_nodes, [member],
                        fixed_dofs={(0, "x"): bad_value},
                        nodal_forces={(1, "x"): 1.0})
        for bad_axis in ("z", "rz", True, 3, -1, None):
            with self.subTest(axis=bad_axis):
                with self.assertRaises(ModelError):
                    solve_truss_2d(
                        good_nodes, [member], fixed_dofs=[(0, bad_axis)])
        for index, bad_node in enumerate((2, -1, True, huge)):
            with self.subTest(node=index):
                with self.assertRaises(ModelError):
                    solve_truss_2d(
                        good_nodes, [member],
                        nodal_forces={(bad_node, "x"): 1.0})
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(0.0, math.nan), (1.0, 0.0)], [member],
                fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(0.0, 0.0), (huge, 0.0)], [member], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_truss_2d(
                good_nodes, [member],
                fixed_dofs={(0, "x"): 0.0, (0, 0): 1.0})
        with self.assertRaises(ModelError):
            solve_truss_2d(good_nodes, [object()], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_truss_2d([], [member])
        with self.assertRaises(ModelError):
            solve_truss_2d(good_nodes, [])
        with self.assertRaises(ModelError):
            solve_truss_2d("bad", [member])
        with self.assertRaises(ModelError):
            solve_truss_2d(good_nodes, [member], nodal_forces=[("x", 1)])

        good_3d = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        fixed_3d = [(0, "x"), (0, "y"), (0, "z"), (1, "y"), (1, "z")]
        for bad_point, bad_axis in (
                ((0.0, 1.0), "x"), ((0.0, 1.0, 2.0, 3.0), "x"),
                ((0.0, 1.0, 2.0), "w"), ((0.0, 1.0, 2.0), 3),
                ((0.0, 1.0, 2.0), True)):
            with self.subTest(point=bad_point, axis=bad_axis):
                if len(bad_point) != 3:
                    with self.assertRaises(ModelError):
                        solve_truss_3d(
                            [(0.0, 0.0, 0.0), bad_point], [member],
                            fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
                else:
                    with self.assertRaises(ModelError):
                        solve_truss_3d(
                            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [member],
                            fixed_dofs=[(0, "x"), (0, "y"), (0, "z"),
                                        (1, bad_axis)])
        with self.assertRaises(ModelError):
            solve_truss_3d(
                good_3d, [TrussMember(0, 1, E, A)],
                fixed_dofs=fixed_3d, nodal_forces={(1, "x"): huge})

    def test_geometry_and_isolated_node_refusals(self):
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(0.0, 0.0), (0.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[(0, "x"), (0, "y")])
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussMember(0, 0, E, A)],
                fixed_dofs=[(0, "x"), (0, "y")])
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_truss_2d(
                [(0.0, 0.0), (1.0, 0.0), (3.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[(0, "x"), (0, "y")])
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussMember(0, 2, E, A)],
                fixed_dofs=[(0, "x"), (0, "y")])
        with self.assertRaises(ModelError):
            solve_truss_2d(
                [(-1.5e308, 0.0), (1.5e308, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[(0, "x"), (0, "y")])
        with self.assertRaises(ModelError):
            solve_truss_3d(
                [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_truss_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])

    def test_mechanism_refusals(self):
        member = TrussMember(0, 1, E, A)
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_truss_2d(nodes, [member])
        for fixed in (
            [(0, "x"), (0, "y")],
            [(0, "x"), (1, "x")],
            [(0, "x"), (0, "y"), (1, "x")],
        ):
            with self.subTest(fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "rigid|mechanism|definite"):
                    solve_truss_2d(nodes, [member], fixed_dofs=fixed)
        # A square with four perimeter bars violates Maxwell and hinges.
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        square_members = [
            TrussMember(0, 1, E, A), TrussMember(1, 2, E, A),
            TrussMember(2, 3, E, A), TrussMember(3, 0, E, A),
        ]
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_truss_2d(
                square, square_members,
                fixed_dofs=[(0, "x"), (0, "y"), (1, "y")])

        bar3d = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        member3d = TrussMember(0, 1, E, A)
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_truss_3d(bar3d, [member3d])
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_truss_3d(
                bar3d, [member3d],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        # A 3D tripod missing one bar has a free mode along that direction.
        tripod_nodes = [
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
        ]
        fixed = [
            (node, axis)
            for node in (0, 1, 2)
            for axis in ("x", "y", "z")
        ]
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_truss_3d(
                tripod_nodes,
                [TrussMember(0, 3, E, A), TrussMember(1, 3, E, A),
                 TrussMember(2, 0, E, A)],
                fixed_dofs=fixed)

    def test_free_dof_limit_and_all_fixed(self):
        n_nodes = DENSE_DOF_LIMIT // 2 + 3
        nodes = [(float(i), 0.0) for i in range(n_nodes)]
        members = [
            TrussMember(i, i + 1, 1e9, 1.0)
            for i in range(n_nodes - 1)
        ]
        self.assertGreater(2 * n_nodes - 2, DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_2d(
                nodes, members, fixed_dofs=[(0, "x"), (0, "y")])
        nodes3 = [(float(i), 0.0, 0.0) for i in range(n_nodes)]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_3d(
                nodes3, members,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")])
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[
                    (0, "x"), (0, "y"), (1, "x"), (1, "y"),
                ])
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [TrussMember(0, 1, E, A)],
                fixed_dofs=[
                    (0, "x"), (0, "y"), (0, "z"),
                    (1, "x"), (1, "y"), (1, "z"),
                ])

    def test_subnormal_load_and_overflow_refusals(self):
        member = TrussMember(0, 1, 1.0, 1.0)
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes, [member], fixed_dofs=fixed,
                nodal_forces={(1, "x"): 1e-310})
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes, [member],
                fixed_dofs={(0, "x"): 0.0, (0, "y"): 0.0,
                            (1, "y"): 0.0, (1, "x"): 1e-310})
        self.assertEqual(
            _scaled_relative_residual([1e-310], [1e-310]), 0.0)
        value = _scaled_relative_residual([1.5e308], [1.5e308])
        self.assertTrue(math.isfinite(value))
        self.assertEqual(value, 0.0)
        with self.assertRaises(SolveFailed):
            _matvec([[1e308, 1e308]], [2.0, -2.0], "test product")

        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes, [member], fixed_dofs=fixed,
                nodal_forces={(1, "x"): 1.5e308})
        with self.assertRaises(SolveFailed):
            solve_truss_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [member],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z"),
                            (1, "y"), (1, "z")],
                nodal_forces={(1, "x"): 1.5e308})

    def test_stiffness_and_thermal_underflow_and_overflow(self):
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes, [TrussMember(0, 1, 1e-200, 1e-200)],
                fixed_dofs=fixed)
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes, [TrussMember(0, 1, 1.5e308, 1e10)],
                fixed_dofs=fixed)
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes,
                [TrussMember(0, 1, 1e-170, 1.0, thermal_strain=1e-200)],
                fixed_dofs=fixed)
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes,
                [TrussMember(0, 1, 1.0, 10.0, thermal_strain=1e308)],
                fixed_dofs=fixed)
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                nodes,
                [TrussMember(0, 1, 1.0, 1.0, thermal_strain=1e-310)],
                fixed_dofs=fixed)

    def test_module_exports(self):
        for name in ("TrussMember", "TrussElementResult", "TrussResult",
                     "solve_truss_2d", "solve_truss_3d"):
            self.assertTrue(hasattr(catory, name), name)

    def test_astra_regressions_mechanism_free_thermal_and_force_underflow(self):
        # 1. Kinematic mechanism (2D & 3D, with and without duplicate bar) -> ModelError.
        for E_val in (1.0, 1e-170):
            with self.assertRaises(ModelError):
                solve_truss_2d(
                    [(0.0, 0.0), (44.0, 44.0), (88.0, 89.0)],
                    [TrussMember(0, 1, E_val, 1.0),
                     TrussMember(1, 2, E_val, 1.0)],
                    fixed_dofs=[(0, 0), (0, 1), (2, 1)])
            with self.assertRaises(ModelError):
                solve_truss_2d(
                    [(0.0, 0.0), (44.0, 44.0), (88.0, 89.0)],
                    [TrussMember(0, 1, E_val, 1.0),
                     TrussMember(0, 1, E_val, 1.0),
                     TrussMember(1, 2, E_val, 1.0)],
                    fixed_dofs=[(0, 0), (0, 1), (2, 1)])
            with self.assertRaises(ModelError):
                solve_truss_3d(
                    [(0.0, 0.0, 0.0), (44.0, 44.0, 0.0), (88.0, 89.0, 0.0)],
                    [TrussMember(0, 1, E_val, 1.0),
                     TrussMember(0, 1, E_val, 1.0),
                     TrussMember(1, 2, E_val, 1.0)],
                    fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 2), (2, 1), (2, 2)])

        # 2. Free thermal expansion on stiff bar succeeds in 2D and 3D.
        r2 = solve_truss_2d(
            [(0.0, 0.0), (9.0, 0.0)],
            [TrussMember(0, 1, 2e11, 1.0, 0.001)],
            fixed_dofs=[(0, 0), (0, 1), (1, 1)])
        self.assertTrue(math.isclose(r2.displacements[1][0], 0.009, rel_tol=1e-12))
        self.assertLess(abs(r2.element_forces[0].axial_force_N), 1e-6)
        r3 = solve_truss_3d(
            [(0.0, 0.0, 0.0), (9.0, 0.0, 0.0)],
            [TrussMember(0, 1, 2e11, 1.0, 0.001)],
            fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)])
        self.assertTrue(math.isclose(r3.displacements[1][0], 0.009, rel_tol=1e-12))

        # 3. Underflowing non-zero axial force (1e-325 N) must raise SolveFailed.
        with self.assertRaises(SolveFailed):
            solve_truss_2d(
                [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)],
                [TrussMember(0, 1, 1.0, 1e-307),
                 TrussMember(1, 2, 1.0, 1.0)],
                fixed_dofs={
                    (0, 0): 0.0, (0, 1): 0.0,
                    (1, 0): 1e-18, (1, 1): 0.0,
                    (2, 1): 0.0,
                })


if __name__ == "__main__":
    unittest.main()
