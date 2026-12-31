"""2D Euler-Bernoulli frames: analytic beams, frames, JSON and refusals."""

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
from catory.frame2d import (DENSE_DOF_LIMIT, FrameElementResult2D,  # noqa: E402
                            FrameMember2D, FrameResult2D,
                            _matvec, _scaled_relative_residual,
                            solve_frame_2d)


E = 210e9
A = 0.01
I = 1e-4
L = 2.0


class FrameCase(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-12):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")

    def assertSmall(self, value, limit=1e-8):
        self.assertTrue(math.isfinite(value), value)
        self.assertLessEqual(abs(value), limit)


class TestFrameAnalytic(FrameCase):
    def test_cantilever_tip_load(self):
        P = 1000.0
        result = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)],
            [FrameMember2D(0, 1, E, A, I)],
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            nodal_forces={(1, "y"): P},
        )
        self.assertEqual(result.n_nodes, 2)
        self.assertEqual(result.n_elements, 1)
        self.assertEqual(result.n_free_dofs, 3)
        self.assertEqual(result.displacements[0], (0.0, 0.0, 0.0))
        ux, uy, rz = result.displacements[1]
        self.assertClose(ux, 0.0, rel=0.0, abs_tol=1e-15)
        self.assertClose(uy, P * L**3 / (3.0 * E * I))
        self.assertClose(rz, P * L**2 / (2.0 * E * I))

        e = result.element_forces[0]
        self.assertClose(e.length_m, L)
        self.assertClose(e.axial_i_N, 0.0, rel=0.0, abs_tol=1e-9)
        self.assertClose(e.axial_j_N, 0.0, rel=0.0, abs_tol=1e-9)
        self.assertClose(e.shear_i_N, -P)
        self.assertClose(e.shear_j_N, P)
        self.assertClose(e.moment_i_N_m, -P * L)
        self.assertClose(e.moment_j_N_m, 0.0, rel=0.0, abs_tol=1e-9)

        self.assertClose(result.reactions[0][1], -P)
        self.assertClose(result.reactions[0][2], -P * L)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

    def test_fixed_fixed_distributed_load(self):
        q = -1200.0
        result = solve_frame_2d(
            [(0.0, 0.0), (L / 2.0, 0.0), (L, 0.0)],
            [
                FrameMember2D(0, 1, E, A, I, distributed_n_N_m=q),
                FrameMember2D(1, 2, E, A, I, distributed_n_N_m=q),
            ],
            fixed_dofs={
                (0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0,
                (2, "x"): 0.0, (2, "y"): 0.0, (2, "rz"): 0.0,
            },
        )
        ux, uy, rz = result.displacements[1]
        self.assertClose(ux, 0.0, rel=0.0, abs_tol=1e-15)
        self.assertClose(uy, q * L**4 / (384.0 * E * I))
        self.assertClose(rz, 0.0, rel=0.0, abs_tol=1e-15)

        e0, e1 = result.element_forces
        self.assertClose(abs(e0.moment_i_N_m), abs(q) * L**2 / 12.0)
        self.assertClose(e0.moment_i_N_m, -q * L**2 / 12.0)
        self.assertClose(e1.moment_j_N_m, q * L**2 / 12.0)
        self.assertClose(abs(e0.shear_i_N), abs(q) * L / 2.0)
        self.assertClose(e0.shear_i_N, -q * L / 2.0)
        self.assertClose(e1.shear_j_N, -q * L / 2.0)
        # Midspan node equilibrium: the two element end moments cancel.
        self.assertClose(e0.moment_j_N_m + e1.moment_i_N_m, 0.0,
                         rel=0.0, abs_tol=1e-8)
        self.assertClose(e0.shear_j_N, 0.0, rel=0.0, abs_tol=1e-8)
        self.assertClose(e1.shear_i_N, 0.0, rel=0.0, abs_tol=1e-8)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

    def test_simply_supported_distributed_load(self):
        q = -800.0
        # Two elements put a node at midspan for the exact quartic deflection.
        result = solve_frame_2d(
            [(0.0, 0.0), (L / 2.0, 0.0), (L, 0.0)],
            [
                FrameMember2D(0, 1, E, A, I, distributed_n_N_m=q),
                FrameMember2D(1, 2, E, A, I, distributed_n_N_m=q),
            ],
            fixed_dofs=[(0, "x"), (0, "y"), (2, "y")],
        )
        self.assertClose(
            result.displacements[1][1],
            5.0 * q * L**4 / (384.0 * E * I))
        self.assertClose(
            result.displacements[1][2], 0.0, rel=0.0, abs_tol=1e-14)
        self.assertClose(result.reactions[0][1], -q * L / 2.0)
        self.assertClose(result.reactions[2][1], -q * L / 2.0)
        self.assertSmall(result.equilibrium_N, 1e-8)
        self.assertSmall(result.moment_equilibrium_N_m, 1e-8)

        # One element gives the exact end rotations.
        one = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)],
            [FrameMember2D(0, 1, E, A, I, distributed_n_N_m=q)],
            fixed_dofs=[(0, "x"), (0, "y"), (1, "y")],
        )
        self.assertClose(
            one.displacements[0][2], q * L**3 / (24.0 * E * I))
        self.assertClose(
            one.displacements[1][2], -q * L**3 / (24.0 * E * I))
        self.assertSmall(one.relative_residual, 1e-10)

    def test_distributed_axial_load(self):
        q_t = 300.0
        result = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)],
            [FrameMember2D(0, 1, E, A, I, distributed_t_N_m=q_t)],
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
        )
        self.assertClose(
            result.displacements[1][0], q_t * L**2 / (2.0 * E * A))
        self.assertClose(result.displacements[1][1], 0.0,
                         rel=0.0, abs_tol=1e-15)
        e = result.element_forces[0]
        self.assertClose(e.axial_i_N, -q_t * L)
        self.assertClose(e.axial_j_N, 0.0, rel=0.0, abs_tol=1e-9)
        self.assertClose(result.reactions[0][0], -q_t * L)
        self.assertSmall(result.relative_residual, 1e-10)
        self.assertSmall(result.equilibrium_N, 1e-8)

    def test_asymmetric_inclined_frame_rotation_invariance(self):
        nodes = [
            (0.0, 0.0), (0.0, 3.0), (4.2, 3.4),
            (4.5, 0.1), (6.2, 4.0),
        ]
        members = [
            FrameMember2D(0, 1, E, 0.02, 2e-4, distributed_n_N_m=200.0),
            FrameMember2D(
                1, 2, E, 0.02, 2e-4,
                distributed_t_N_m=100.0, distributed_n_N_m=-800.0),
            FrameMember2D(2, 3, E, 0.02, 2e-4, distributed_n_N_m=120.0),
            FrameMember2D(
                2, 4, E, 0.02, 2e-4,
                distributed_t_N_m=-50.0, distributed_n_N_m=-300.0),
        ]
        fixed = {
            (0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0,
            (3, "x"): 0.0, (3, "y"): 0.0,
        }
        forces = {
            (1, "x"): -200.0, (1, "y"): 500.0,
            (2, "rz"): 150.0, (4, "y"): -350.0,
        }
        base = solve_frame_2d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        self.assertSmall(base.relative_residual, 1e-10)
        self.assertSmall(base.equilibrium_N, 1e-8)
        self.assertSmall(base.moment_equilibrium_N_m, 1e-8)

        # Every bar is in exact local equilibrium with its distributed load.
        for member, element in zip(members, base.element_forces):
            qt = member.distributed_t_N_m
            qn = member.distributed_n_N_m
            length = element.length_m
            self.assertClose(
                element.axial_i_N + element.axial_j_N + qt * length,
                0.0, rel=0.0, abs_tol=1e-7)
            self.assertClose(
                element.shear_i_N + element.shear_j_N + qn * length,
                0.0, rel=0.0, abs_tol=1e-7)
            self.assertClose(
                element.moment_i_N_m + element.moment_j_N_m
                + length * element.shear_j_N + qn * length**2 / 2.0,
                0.0, rel=0.0, abs_tol=1e-6)

        angle = 0.6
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
            if (node, "rz") in forces:
                rotated_forces[(node, "rz")] = forces[(node, "rz")]
        rotated = solve_frame_2d(
            rotated_nodes, members,
            fixed_dofs=fixed, nodal_forces=rotated_forces)

        for before, after in zip(base.displacements, rotated.displacements):
            ex = c * before[0] - s * before[1]
            ey = s * before[0] + c * before[1]
            self.assertClose(after[0], ex, rel=1e-9, abs_tol=1e-12)
            self.assertClose(after[1], ey, rel=1e-9, abs_tol=1e-12)
            self.assertClose(after[2], before[2], rel=1e-9, abs_tol=1e-12)
        for before, after in zip(base.reactions, rotated.reactions):
            ex = c * before[0] - s * before[1]
            ey = s * before[0] + c * before[1]
            self.assertClose(after[0], ex, rel=1e-8, abs_tol=1e-7)
            self.assertClose(after[1], ey, rel=1e-8, abs_tol=1e-7)
            self.assertClose(after[2], before[2], rel=1e-8, abs_tol=1e-7)
        for before, after in zip(base.element_forces, rotated.element_forces):
            for name in ("axial_i_N", "shear_i_N", "moment_i_N_m",
                         "axial_j_N", "shear_j_N", "moment_j_N_m"):
                self.assertClose(
                    getattr(after, name), getattr(before, name),
                    rel=1e-8, abs_tol=1e-7)
        self.assertClose(
            rotated.equilibrium_N, base.equilibrium_N,
            rel=1e-8, abs_tol=1e-8)
        self.assertClose(
            rotated.moment_equilibrium_N_m,
            base.moment_equilibrium_N_m, rel=1e-8, abs_tol=1e-8)

    def test_prescribed_nonzero_displacements_and_rotation(self):
        delta = 2e-3
        axial = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)],
            [FrameMember2D(0, 1, E, A, I)],
            fixed_dofs={
                (0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                (1, 0): delta,
            },
        )
        self.assertClose(axial.displacements[1][0], delta)
        self.assertClose(axial.displacements[1][1], 0.0,
                         rel=0.0, abs_tol=1e-15)
        self.assertClose(axial.displacements[1][2], 0.0,
                         rel=0.0, abs_tol=1e-15)
        force = E * A / L * delta
        element = axial.element_forces[0]
        self.assertClose(element.axial_i_N, -force)
        self.assertClose(element.axial_j_N, force)
        self.assertClose(axial.reactions[0][0], -force)
        self.assertClose(axial.reactions[1][0], force)
        self.assertSmall(axial.equilibrium_N, 1e-8)
        self.assertSmall(axial.relative_residual, 1e-10)

        theta = 3e-3
        rotation = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)],
            [FrameMember2D(0, 1, E, A, I)],
            fixed_dofs={
                (0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0,
                (1, "rz"): theta,
            },
        )
        self.assertClose(rotation.displacements[1][0], 0.0,
                         rel=0.0, abs_tol=1e-15)
        self.assertClose(rotation.displacements[1][1], theta * L / 2.0)
        self.assertClose(rotation.displacements[1][2], theta)
        moment = E * I / L * theta
        element = rotation.element_forces[0]
        self.assertClose(element.shear_i_N, 0.0, rel=0.0, abs_tol=1e-8)
        self.assertClose(element.shear_j_N, 0.0, rel=0.0, abs_tol=1e-8)
        self.assertClose(element.moment_i_N_m, -moment)
        self.assertClose(element.moment_j_N_m, moment)
        self.assertClose(rotation.reactions[0][2], -moment)
        self.assertClose(rotation.reactions[1][2], moment)
        self.assertSmall(rotation.moment_equilibrium_N_m, 1e-8)
        self.assertSmall(rotation.relative_residual, 1e-10)


class TestFrameContract(FrameCase):
    def test_frozen_dataclasses_and_strict_json(self):
        member = FrameMember2D(0, 1, E, A, I)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            member.young_Pa = 1.0
        result = solve_frame_2d(
            [(0.0, 0.0), (L, 0.0)], [member],
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            nodal_forces={(1, "y"): 100.0},
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.relative_residual = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.element_forces[0].axial_i_N = 0.0
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "displacements", "reactions", "element_forces",
            "relative_residual", "equilibrium_N",
            "moment_equilibrium_N_m", "n_nodes", "n_elements",
            "n_free_dofs",
        })
        self.assertEqual(set(payload["element_forces"][0]), {
            "element", "length_m", "axial_i_N", "shear_i_N",
            "moment_i_N_m", "axial_j_N", "shear_j_N", "moment_j_N_m",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        with self.assertRaises(ModelError):
            FrameMember2D(0, 1, math.nan, A, I)
        with self.assertRaises(ModelError):
            FrameResult2D(
                displacements=((math.inf, 0.0, 0.0),),
                reactions=((0.0, 0.0, 0.0),),
                element_forces=(),
                relative_residual=0.0,
                equilibrium_N=0.0,
                moment_equilibrium_N_m=0.0,
                n_nodes=1,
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
            {"area_m2": math.nan}, {"area_m2": huge},
            {"inertia_m4": 0.0}, {"inertia_m4": -1.0},
            {"inertia_m4": math.inf}, {"inertia_m4": huge},
            {"distributed_t_N_m": True},
            {"distributed_t_N_m": math.nan},
            {"distributed_t_N_m": math.inf},
            {"distributed_t_N_m": huge},
            {"distributed_n_N_m": False},
            {"distributed_n_N_m": math.inf},
            {"distributed_n_N_m": -huge},
            {"node_i": True}, {"node_j": -1}, {"node_i": 1.5},
            {"node_i": huge},
        ):
            values = {
                "node_i": 0, "node_j": 1, "young_Pa": E,
                "area_m2": A, "inertia_m4": I,
            }
            values.update(kwargs)
            with self.subTest(case=tuple(sorted(kwargs))):
                with self.assertRaises(ModelError) as context:
                    FrameMember2D(**values)
                self.assertLess(len(str(context.exception)), 200)

    def test_input_refusals_for_huge_values_and_types(self):
        huge = 10**5000
        member = FrameMember2D(0, 1, E, A, I)
        good_nodes = [(0.0, 0.0), (L, 0.0)]
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        for index, bad_value in enumerate(
                (True, math.nan, math.inf, -math.inf, huge, -huge, "1")):
            with self.subTest(force=index):
                with self.assertRaises(ModelError):
                    solve_frame_2d(
                        good_nodes, [member], fixed_dofs=fixed,
                        nodal_forces={(1, "y"): bad_value})
        for index, bad_value in enumerate((True, math.nan, math.inf, huge, "0")):
            with self.subTest(prescribed=index):
                with self.assertRaises(ModelError):
                    solve_frame_2d(
                        good_nodes, [member],
                        fixed_dofs={(0, "rz"): bad_value},
                        nodal_forces={(1, "y"): 1.0})
        for bad_axis in ("z", "theta", True, 3, -1, None):
            with self.subTest(axis=bad_axis):
                with self.assertRaises(ModelError):
                    solve_frame_2d(
                        good_nodes, [member],
                        fixed_dofs=[(0, bad_axis)])
        for index, bad_node in enumerate((2, -1, True, huge)):
            with self.subTest(node=index):
                with self.assertRaises(ModelError):
                    solve_frame_2d(
                        good_nodes, [member],
                        nodal_forces={(bad_node, "y"): 1.0})
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(0.0, math.nan), (L, 0.0)], [member], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(0.0, 0.0), (huge, 0.0)], [member], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_2d(
                good_nodes, [member],
                fixed_dofs={(0, "x"): 0.0, (0, 0): 1.0})
        with self.assertRaises(ModelError):
            solve_frame_2d(good_nodes, [object()], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_2d([], [member])
        with self.assertRaises(ModelError):
            solve_frame_2d(good_nodes, [])
        with self.assertRaises(ModelError):
            solve_frame_2d("bad", [member])
        with self.assertRaises(ModelError):
            solve_frame_2d(good_nodes, [member], nodal_forces=[("x", 1)])

    def test_geometry_and_isolated_node_refusals(self):
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(0.0, 0.0), (0.0, 0.0)],
                [FrameMember2D(0, 1, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(0.0, 0.0), (L, 0.0)],
                [FrameMember2D(0, 0, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_frame_2d(
                [(0.0, 0.0), (L, 0.0), (3.0, 0.0)],
                [FrameMember2D(0, 1, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(0.0, 0.0), (L, 0.0)],
                [FrameMember2D(0, 2, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])
        # Huge coordinate differences overflow the member length.
        with self.assertRaises(ModelError):
            solve_frame_2d(
                [(-1.5e308, 0.0), (1.5e308, 0.0)],
                [FrameMember2D(0, 1, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])

    def test_mechanism_refusals(self):
        member = FrameMember2D(0, 1, E, A, I)
        nodes = [(0.0, 0.0), (L, 0.0)]
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_2d(nodes, [member])
        for fixed in (
            [(0, "x"), (0, "y")],
            [(0, "x"), (1, "x")],
            [(0, "rz")],
            [(0, "x"), (0, "y"), (1, "x")],
        ):
            with self.subTest(fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "rigid|mechanism|definite"):
                    solve_frame_2d(nodes, [member], fixed_dofs=fixed)
        # A rotated frame with a single pin has a free rigid rotation.
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_2d(
                [(1.0, 0.0), (2.0, 1.0)],
                [FrameMember2D(0, 1, E, A, I)],
                fixed_dofs=[(0, "x"), (0, "y")])

    def test_free_dof_limit_and_all_fixed(self):
        nodes = [(float(i), 0.0) for i in range(DENSE_DOF_LIMIT // 3 + 3)]
        members = [
            FrameMember2D(i, i + 1, 1e9, 1.0, 1.0)
            for i in range(len(nodes) - 1)
        ]
        self.assertGreater(3 * (len(nodes) - 1), DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_2d(
                nodes, members,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")])
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [FrameMember2D(0, 1, E, A, I)],
                fixed_dofs=[
                    (0, "x"), (0, "y"), (0, "rz"),
                    (1, "x"), (1, "y"), (1, "rz"),
                ])

    def test_subnormal_load_and_overflow_refusals(self):
        member = FrameMember2D(0, 1, 1.0, 1.0, 1.0)
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        sub = solve_frame_2d(
            nodes, [member],
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            nodal_forces={(1, "x"): 1e-310},
        )
        self.assertTrue(math.isfinite(sub.relative_residual))
        self.assertLessEqual(sub.relative_residual, 1e-10)
        self.assertTrue(math.isfinite(sub.displacements[1][0]))
        self.assertClose(sub.displacements[1][0], 1e-310,
                         rel=1e-12, abs_tol=0.0)
        self.assertEqual(
            _scaled_relative_residual([1e-310], [1e-310]), 0.0)
        value = _scaled_relative_residual([1.5e308], [1.5e308])
        self.assertTrue(math.isfinite(value))
        self.assertEqual(value, 0.0)
        with self.assertRaises(SolveFailed):
            _matvec([[1e308, 1e308]], [2.0, -2.0], "test product")

        # Overflowing force or distributed load raises SolveFailed.
        with self.assertRaises(SolveFailed):
            solve_frame_2d(
                nodes, [member],
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
                nodal_forces={(1, "y"): 1.5e308})
        overflow_load = FrameMember2D(
            0, 1, 1.0, 1.0, 1.0, distributed_n_N_m=1.5e308)
        with self.assertRaises(SolveFailed):
            solve_frame_2d(
                [(0.0, 0.0), (10.0, 0.0)], [overflow_load],
                fixed_dofs={
                    (0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0,
                    (1, "x"): 0.0, (1, "y"): 0.0,
                })

    def test_astra_regressions_translation_moment_ea_and_dist_underflow(self):
        B = float(2**52)
        F_clamp = [(0, 0), (0, 1), (0, 2)]

        # 1. Exact translation invariance at 2**52.
        ref = solve_frame_2d(
            [(0.0, B / 2.0), (1.0, B / 2.0)],
            [FrameMember2D(0, 1, 1.0, 1.0, 1.0)],
            fixed_dofs=F_clamp, nodal_forces={(1, 1): 1.0})
        shifted = solve_frame_2d(
            [(B, B + B / 2.0), (B + 1.0, B + B / 2.0)],
            [FrameMember2D(0, 1, 1.0, 1.0, 1.0)],
            fixed_dofs=F_clamp, nodal_forces={(1, 1): 1.0})
        self.assertEqual(shifted.element_forces[0].length_m, 1.0)
        self.assertClose(shifted.displacements[1][1], ref.displacements[1][1])
        self.assertClose(shifted.displacements[1][2], ref.displacements[1][2])
        self.assertClose(shifted.element_forces[0].moment_i_N_m, -1.0)

        # 2. Global moment equilibrium stays near machine precision under 2**52 shift.
        dist_shifted = solve_frame_2d(
            [(B, 2.0 * B), (B + 1.0, 2.0 * B)],
            [FrameMember2D(0, 1, 1.0, 1.0, 1.0, 0.0, 6.0)],
            fixed_dofs=F_clamp)
        self.assertLess(dist_shifted.moment_equilibrium_N_m, 1e-12)

        # 3. Tiny E*A=1e-340 with L=1e-100 gives representable EA/L = 1e-240.
        ea_case = solve_frame_2d(
            [(0.0, 0.0), (1e-100, 0.0)],
            [FrameMember2D(0, 1, 1e-170, 1e-170, 1.0)],
            fixed_dofs={(0, 0): 0.0, (0, 1): 0.0, (0, 2): 0.0,
                        (1, 0): 1.0, (1, 1): 0.0})
        self.assertClose(ea_case.reactions[0][0], -1e-240, rel=1e-12, abs_tol=0.0)
        self.assertClose(ea_case.reactions[1][0], 1e-240, rel=1e-12, abs_tol=0.0)

        # 4. Distributed load moment underflow (q*L^2/12 -> 0) must raise SolveFailed.
        with self.assertRaises(SolveFailed):
            solve_frame_2d(
                [(0.0, 0.0), (1e-8, 0.0)],
                [FrameMember2D(0, 1, 1e-300, 1.0, 1.0, 0.0, 1e-310)],
                fixed_dofs=[(0, 0), (0, 1), (1, 1)])


if __name__ == "__main__":
    unittest.main()
