"""3D Euler-Bernoulli frames: beams, torsion, loads, invariance and refusals."""

import dataclasses
import json
import math
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.frame3d import (DENSE_DOF_LIMIT, FrameElementResult3D,  # noqa: E402
                            FrameMember3D, FrameResult3D, solve_frame_3d)


L = 2.0
YOUNG = 210e9
SHEAR = 80e9
AREA = 0.01
IY = 2.0e-5
IZ = 3.0e-5
J_TORSION = 5.0e-5


def member(node_i=0, node_j=1, *, ref_up=(0.0, 0.0, 1.0), **overrides):
    values = dict(
        node_i=node_i, node_j=node_j,
        young_Pa=YOUNG, shear_Pa=SHEAR, area_m2=AREA,
        iy_m4=IY, iz_m4=IZ, j_torsion_m4=J_TORSION,
        ref_up=ref_up,
    )
    values.update(overrides)
    return FrameMember3D(**values)


def clamp_nodes(*nodes):
    return {(node, axis): 0.0 for node in nodes for axis in range(6)}


def orthogonal_matrix(a, b, c):
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rx = ((1.0, 0.0, 0.0), (0.0, ca, -sa), (0.0, sa, ca))
    ry = ((cb, 0.0, sb), (0.0, 1.0, 0.0), (-sb, 0.0, cb))
    rz = ((cc, -sc, 0.0), (sc, cc, 0.0), (0.0, 0.0, 1.0))

    def multiply(left, right):
        return tuple(
            tuple(math.fsum(left[i][k] * right[k][j] for k in range(3))
                  for j in range(3))
            for i in range(3)
        )

    return multiply(rx, multiply(ry, rz))


def apply_rotation(matrix, vector):
    return tuple(
        math.fsum(matrix[i][j] * vector[j] for j in range(3))
        for i in range(3)
    )


class CantileverFrame3D(unittest.TestCase):
    """Clamped-free member checked against closed-form Euler-Bernoulli tips."""

    def solve_cantilever(self, force_axis, value, *, nodes=None):
        if nodes is None:
            nodes = ((0.0, 0.0, 0.0), (L, 0.0, 0.0))
        return solve_frame_3d(
            nodes, [member()],
            fixed_dofs=clamp_nodes(0),
            nodal_forces={(1, force_axis): value},
        )

    def test_axial_and_torsion_exact(self):
        axial = self.solve_cantilever("x", 1000.0)
        self.assertAlmostEqual(
            axial.displacements[1][0], 1000.0 * L / (YOUNG * AREA),
            delta=1e-12)
        self.assertEqual(axial.displacements[1][1:], (0.0,) * 5)
        self.assertLessEqual(axial.relative_residual, 1e-10)
        self.assertLess(axial.equilibrium_N, 1e-8)
        self.assertLess(axial.moment_equilibrium_N_m, 1e-8)
        self.assertAlmostEqual(axial.element_forces[0].forces_i[0], -1000.0,
                               delta=1e-10)
        self.assertAlmostEqual(axial.element_forces[0].forces_j[0], 1000.0,
                               delta=1e-10)

        torsion = self.solve_cantilever("rx", 1000.0)
        self.assertAlmostEqual(
            torsion.displacements[1][3],
            1000.0 * L / (SHEAR * J_TORSION), delta=1e-12)
        self.assertEqual(torsion.displacements[1][:3], (0.0,) * 3)
        self.assertEqual(torsion.displacements[1][4:], (0.0, 0.0))
        self.assertAlmostEqual(
            torsion.element_forces[0].forces_j[3], 1000.0, delta=1e-10)

    def test_bending_in_y_and_z_exact_with_signs(self):
        load = 1000.0
        in_y = self.solve_cantilever("y", load)
        expected_v = load * L ** 3 / (3.0 * YOUNG * IZ)
        expected_rz = load * L ** 2 / (2.0 * YOUNG * IZ)
        self.assertAlmostEqual(
            in_y.displacements[1][1], expected_v, delta=1e-12)
        self.assertAlmostEqual(
            in_y.displacements[1][5], expected_rz, delta=1e-12)
        self.assertAlmostEqual(
            in_y.displacements[1][2], 0.0, delta=1e-15)
        self.assertAlmostEqual(
            in_y.displacements[1][4], 0.0, delta=1e-15)
        self.assertLessEqual(in_y.relative_residual, 1e-10)
        self.assertLess(in_y.equilibrium_N, 1e-8)
        self.assertLess(in_y.moment_equilibrium_N_m, 1e-8)
        forces_i = in_y.element_forces[0].forces_i
        forces_j = in_y.element_forces[0].forces_j
        self.assertAlmostEqual(forces_i[1], -load, delta=1e-9)
        self.assertAlmostEqual(forces_j[1], load, delta=1e-9)
        self.assertAlmostEqual(
            forces_i[5], -load * L, delta=1e-8)
        self.assertAlmostEqual(forces_j[5], 0.0, delta=1e-8)

        in_z = self.solve_cantilever("z", load)
        expected_w = load * L ** 3 / (3.0 * YOUNG * IY)
        expected_ry = -load * L ** 2 / (2.0 * YOUNG * IY)
        self.assertAlmostEqual(
            in_z.displacements[1][2], expected_w, delta=1e-12)
        self.assertAlmostEqual(
            in_z.displacements[1][4], expected_ry, delta=1e-12)
        self.assertAlmostEqual(
            in_z.displacements[1][1], 0.0, delta=1e-15)
        self.assertAlmostEqual(
            in_z.displacements[1][5], 0.0, delta=1e-15)
        self.assertLessEqual(in_z.relative_residual, 1e-10)
        forces_i = in_z.element_forces[0].forces_i
        forces_j = in_z.element_forces[0].forces_j
        self.assertAlmostEqual(forces_i[2], -load, delta=1e-9)
        self.assertAlmostEqual(forces_j[2], load, delta=1e-9)
        self.assertAlmostEqual(
            forces_i[4], load * L, delta=1e-8)
        self.assertAlmostEqual(forces_j[4], 0.0, delta=1e-8)

    def test_prescribed_nonzero_translation_and_rotation(self):
        delta = 1.0e-3
        fixed = clamp_nodes(0)
        fixed[(1, 0)] = delta
        result = solve_frame_3d(
            ((0.0, 0.0, 0.0), (L, 0.0, 0.0)), [member()],
            fixed_dofs=fixed)
        self.assertEqual(result.displacements[1][0], delta)
        self.assertAlmostEqual(
            result.element_forces[0].forces_j[0],
            YOUNG * AREA * delta / L, delta=1e-9)
        self.assertLess(result.equilibrium_N, 1e-8)

        twist = 2.0e-3
        fixed = clamp_nodes(0)
        fixed[(1, "rx")] = twist
        result = solve_frame_3d(
            ((0.0, 0.0, 0.0), (L, 0.0, 0.0)), [member()],
            fixed_dofs=fixed)
        self.assertEqual(result.displacements[1][3], twist)
        self.assertAlmostEqual(
            result.element_forces[0].forces_j[3],
            SHEAR * J_TORSION * twist / L, delta=1e-9)


class DistributedBeamFrame3D(unittest.TestCase):
    """Fixed-fixed beam split at midspan under uniform local loads."""

    def solve_fixed_fixed(self, qy, qz):
        nodes = (
            (0.0, 0.0, 0.0),
            (L / 2.0, 0.0, 0.0),
            (L, 0.0, 0.0),
        )
        members = [
            member(0, 1, distributed_y_N_m=qy, distributed_z_N_m=qz),
            member(1, 2, distributed_y_N_m=qy, distributed_z_N_m=qz),
        ]
        return solve_frame_3d(
            nodes, members, fixed_dofs=clamp_nodes(0, 2))

    def test_fixed_fixed_uniform_loads_exact_midspan(self):
        qy = 1000.0
        qz = 500.0
        result = self.solve_fixed_fixed(qy, qz)
        expected_v = qy * L ** 4 / (384.0 * YOUNG * IZ)
        expected_w = qz * L ** 4 / (384.0 * YOUNG * IY)
        self.assertAlmostEqual(
            result.displacements[1][1], expected_v, delta=1e-12)
        self.assertAlmostEqual(
            result.displacements[1][2], expected_w, delta=1e-12)
        self.assertAlmostEqual(result.displacements[1][5], 0.0, delta=1e-12)
        self.assertAlmostEqual(result.displacements[1][4], 0.0, delta=1e-12)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLess(result.equilibrium_N, 1e-8 * qy * L)
        self.assertLess(
            result.moment_equilibrium_N_m, 1e-8 * qy * L * L)
        # End moment magnitude q L^2 / 12 and exact end shears.
        left = result.element_forces[0]
        right = result.element_forces[1]
        self.assertAlmostEqual(
            left.forces_i[1], -qy * L / 2.0, delta=1e-8 * qy * L)
        self.assertAlmostEqual(
            left.forces_i[5], -qy * L ** 2 / 12.0,
            delta=1e-7 * qy * L ** 2)
        self.assertAlmostEqual(
            right.forces_j[2], -qz * L / 2.0, delta=1e-8 * qz * L)
        self.assertAlmostEqual(
            right.forces_j[4], -qz * L ** 2 / 12.0,
            delta=1e-7 * qz * L ** 2)


class SpatialPortalFrame3D(unittest.TestCase):
    """Spatial L/U portal: equilibrium, rotation and translation invariance."""

    height = 2.0
    width = 3.0
    depth = 1.0
    force = (1000.0, -500.0, 300.0)
    moment = (120.0, -80.0, 60.0)

    def base_model(self):
        nodes = (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, self.height),
            (self.width, 0.0, self.height),
            (self.width, self.depth, self.height),
            (self.width, self.depth, 0.0),
        )
        members = (
            member(0, 1, ref_up=(1.0, 0.0, 0.0)),
            member(1, 2, distributed_y_N_m=-200.0),
            member(2, 3, distributed_z_N_m=50.0),
            member(3, 4, ref_up=(1.0, 0.0, 0.0)),
        )
        fixed = clamp_nodes(0, 4)
        forces = {}
        for axis in range(3):
            forces[(2, axis)] = self.force[axis]
            forces[(2, 3 + axis)] = self.moment[axis]
        return nodes, members, fixed, forces

    def test_portal_equilibrium_and_element_results(self):
        nodes, members, fixed, forces = self.base_model()
        result = solve_frame_3d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        self.assertEqual(result.n_nodes, 5)
        self.assertEqual(result.n_elements, 4)
        self.assertEqual(result.n_free_dofs, 18)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLess(result.equilibrium_N, 1e-8 * 1000.0)
        self.assertLess(
            result.moment_equilibrium_N_m, 1e-8 * 1000.0 * 3.0)
        self.assertEqual(len(result.element_forces), 4)
        magnitude = math.fsum(
            [value * value for value in self.force]
            + [value * value for value in self.moment])
        for element in result.element_forces:
            self.assertIsInstance(element, FrameElementResult3D)
            self.assertGreater(element.length_m, 0.0)
            self.assertEqual(len(element.forces_i), 6)
            self.assertEqual(len(element.forces_j), 6)
            self.assertLess(
                max(abs(value) for value in element.forces_i),
                1e4)
        self.assertGreater(magnitude, 0.0)

    def test_rotation_and_translation_invariance(self):
        nodes, members, fixed, forces = self.base_model()
        base = solve_frame_3d(
            nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        Q = orthogonal_matrix(0.3, -0.7, 1.1)
        det = (
            Q[0][0] * (Q[1][1] * Q[2][2] - Q[1][2] * Q[2][1])
            - Q[0][1] * (Q[1][0] * Q[2][2] - Q[1][2] * Q[2][0])
            + Q[0][2] * (Q[1][0] * Q[2][1] - Q[1][1] * Q[2][0])
        )
        self.assertAlmostEqual(det, 1.0, delta=1e-12)
        rotated_nodes = tuple(apply_rotation(Q, point) for point in nodes)
        rotated_members = tuple(
            dataclasses.replace(
                item, ref_up=apply_rotation(Q, item.ref_up))
            for item in members
        )
        rotated_forces = {}
        rotated_force = apply_rotation(Q, self.force)
        rotated_moment = apply_rotation(Q, self.moment)
        for axis in range(3):
            rotated_forces[(2, axis)] = rotated_force[axis]
            rotated_forces[(2, 3 + axis)] = rotated_moment[axis]
        rotated = solve_frame_3d(
            rotated_nodes, rotated_members,
            fixed_dofs=fixed, nodal_forces=rotated_forces)
        self.assertLess(rotated.relative_residual, 1e-10)
        self.assertLess(rotated.equilibrium_N, 1e-8 * 1000.0)
        self.assertLess(
            rotated.moment_equilibrium_N_m, 1e-8 * 1000.0 * 3.0)
        for node in range(len(nodes)):
            expected_disp = (
                apply_rotation(Q, base.displacements[node][:3])
                + apply_rotation(Q, base.displacements[node][3:]))
            expected_reaction = (
                apply_rotation(Q, base.reactions[node][:3])
                + apply_rotation(Q, base.reactions[node][3:]))
            for got, expected in zip(
                    rotated.displacements[node], expected_disp):
                self.assertLess(abs(got - expected), 1e-12)
            for got, expected in zip(
                    rotated.reactions[node], expected_reaction):
                self.assertLess(abs(got - expected), 1e-8)
        for first, second in zip(base.element_forces,
                                 rotated.element_forces):
            self.assertAlmostEqual(first.length_m, second.length_m,
                                   delta=1e-12)
            for got, expected in zip(
                    second.forces_i + second.forces_j,
                    first.forces_i + first.forces_j):
                self.assertLess(abs(got - expected), 1e-7)

        shift = float(2 ** 52)
        shifted_nodes = tuple(
            (point[0] + shift, point[1] - shift, point[2] + shift)
            for point in nodes)
        shifted = solve_frame_3d(
            shifted_nodes, members, fixed_dofs=fixed, nodal_forces=forces)
        for node in range(len(nodes)):
            for got, expected in zip(
                    shifted.displacements[node], base.displacements[node]):
                self.assertLess(abs(got - expected), 1e-12)
        self.assertLess(shifted.relative_residual, 1e-10)
        self.assertLess(shifted.equilibrium_N, 1e-8 * 1000.0)
        self.assertLess(
            shifted.moment_equilibrium_N_m, 1e-8 * 1000.0 * 3.0)


class JsonAndFrozenFrame3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve_frame_3d(
            ((0.0, 0.0, 0.0), (L, 0.0, 0.0)), [member()],
            fixed_dofs=clamp_nodes(0),
            nodal_forces={(1, "y"): 1000.0})

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.element_forces[0].length_m = 1.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            member().area_m2 = 1.0
        self.assertIsInstance(self.result, FrameResult3D)
        self.assertIsInstance(self.result.element_forces[0],
                              FrameElementResult3D)
        self.assertIsInstance(member(), FrameMember3D)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(
            set(decoded),
            {"displacements", "reactions", "element_forces",
             "relative_residual", "equilibrium_N",
             "moment_equilibrium_N_m", "n_nodes", "n_elements",
             "n_free_dofs"})
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_dofs"],
                         self.result.n_free_dofs)
        self.assertEqual(len(decoded["displacements"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["reactions"]),
                         self.result.n_nodes)
        self.assertTrue(all(len(row) == 6
                            for row in decoded["displacements"]))
        self.assertTrue(all(len(row) == 6
                            for row in decoded["reactions"]))
        self.assertEqual(len(decoded["element_forces"]), 1)
        entry = decoded["element_forces"][0]
        self.assertEqual(
            set(entry),
            {"element", "length_m", "forces_i", "forces_j"})
        self.assertEqual(len(entry["forces_i"]), 6)
        self.assertEqual(len(entry["forces_j"]), 6)
        self.assertEqual(entry["element"], 0)

    def test_to_dict_rejects_corrupted_non_finite_values(self):
        bad = dataclasses.replace(
            self.result, relative_residual=float("nan"))
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(
            self.result, equilibrium_N=float("inf"))
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(
            self.result,
            displacements=((0.0, float("nan"), 0.0, 0.0, 0.0, 0.0),
                           (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad_element = dataclasses.replace(
            self.result.element_forces[0],
            forces_i=(0.0, float("nan"), 0.0, 0.0, 0.0, 0.0))
        bad = dataclasses.replace(
            self.result, element_forces=(bad_element,))
        with self.assertRaises(ModelError):
            bad.to_dict()


class RefusalsFrame3D(unittest.TestCase):
    nodes = ((0.0, 0.0, 0.0), (L, 0.0, 0.0))

    def test_member_geometry_and_parameter_refusals(self):
        fixed = clamp_nodes(0)
        # Zero-length member.
        with self.assertRaisesRegex(ModelError, "length"):
            solve_frame_3d(
                ((0.0, 1.0, 2.0), (0.0, 1.0, 2.0)), [member()],
                fixed_dofs=fixed)
        # Collinear or zero ref_up, including default on a vertical member.
        vertical_nodes = ((0.0, 0.0, 0.0), (0.0, 0.0, L))
        with self.assertRaisesRegex(ModelError, "ref_up"):
            solve_frame_3d(vertical_nodes, [member()], fixed_dofs=fixed)
        for bad_up in ((0.0, 0.0, 0.0),
                       (1.0, 0.0, 0.0),
                       (-2.0, 0.0, 0.0)):
            with self.subTest(bad_up=bad_up):
                with self.assertRaisesRegex(ModelError, "ref_up"):
                    solve_frame_3d(
                        self.nodes,
                        [member(ref_up=bad_up)],
                        fixed_dofs=fixed)
        # Self-loop, invalid node indices and wrong member type.
        with self.assertRaises(ModelError):
            solve_frame_3d(
                self.nodes, [member(0, 0)], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_3d(
                self.nodes, [member(0, 2)], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_3d(
                self.nodes, [member(True, 1)], fixed_dofs=fixed)
        with self.assertRaises(ModelError):
            solve_frame_3d(self.nodes, ["member"], fixed_dofs=fixed)
        # Parameters must be finite and strictly positive.
        for name in ("young_Pa", "shear_Pa", "area_m2", "iy_m4",
                     "iz_m4", "j_torsion_m4"):
            for value in (0.0, -1.0, float("nan"), float("inf"),
                          True, "1.0"):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ModelError):
                        solve_frame_3d(
                            self.nodes,
                            [member(**{name: value})],
                            fixed_dofs=fixed)
        # Isolated node refused even if otherwise supported.
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_frame_3d(
                self.nodes + ((0.0, 2.0, 0.0),), [member()],
                fixed_dofs=clamp_nodes(0, 2))

    def test_huge_values_and_messages(self):
        huge = 10 ** 5000
        fixed = clamp_nodes(0)
        cases = (
            ("young_Pa", dict(member=member(young_Pa=huge))),
            ("shear_Pa", dict(member=member(shear_Pa=-huge))),
            ("area_m2", dict(member=member(area_m2=huge))),
            ("iy_m4", dict(member=member(iy_m4=huge))),
            ("iz_m4", dict(member=member(iz_m4=-huge))),
            ("j_torsion", dict(member=member(j_torsion_m4=huge))),
            ("ref_up", dict(member=member(ref_up=(0.0, 0.0, huge)))),
        )
        for label, case in cases:
            with self.subTest(label=label):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_3d(
                        self.nodes, [case["member"]], fixed_dofs=fixed)
                self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_frame_3d(
                ((0.0, 0.0, 0.0), (huge, 0.0, 0.0)),
                [member()], fixed_dofs=fixed)
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_frame_3d(
                self.nodes, [member()],
                fixed_dofs={(0, "x"): huge})
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_frame_3d(
                self.nodes, [member()],
                fixed_dofs=fixed,
                nodal_forces={(1, "y"): huge})
        self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_frame_3d(
                self.nodes, [member()],
                fixed_dofs={(huge, "x"): 0.0})
        self.assertLess(len(str(caught.exception)), 500)

    def test_mechanisms_and_rigid_modes_refused(self):
        # Only translations suppressed: global rotations remain free.
        translations = {(0, axis): 0.0 for axis in range(3)}
        with self.assertRaisesRegex(ModelError, "rigid|mechanism"):
            solve_frame_3d(
                self.nodes, [member()], fixed_dofs=translations)
        # Two distinct points with translations fixed leave rotation about
        # the line through them free.
        with self.assertRaisesRegex(ModelError, "rigid|mechanism"):
            solve_frame_3d(
                self.nodes, [member()],
                fixed_dofs={
                    (node, axis): 0.0
                    for node in (0, 1) for axis in range(3)
                })
        # No supports at all.
        with self.assertRaisesRegex(ModelError, "rigid|mechanism"):
            solve_frame_3d(self.nodes, [member()])
        # All DOFs fixed: no free DOF.
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_3d(
                ((0.0, 0.0, 0.0), (L, 0.0, 0.0), (2.0 * L, 0.0, 0.0)),
                [member(0, 1), member(1, 2)],
                fixed_dofs=clamp_nodes(0, 1, 2))

    def test_subnormal_loads_and_overflow_refusals(self):
        fixed = clamp_nodes(0)
        with self.assertRaises(SolveFailed):
            solve_frame_3d(
                self.nodes, [member()], fixed_dofs=fixed,
                nodal_forces={(1, "y"): 1e-310})
        with self.assertRaises(SolveFailed):
            solve_frame_3d(
                self.nodes,
                [member(distributed_y_N_m=1e-310)],
                fixed_dofs=fixed)
        with self.assertRaises(SolveFailed):
            solve_frame_3d(
                self.nodes, [member()],
                fixed_dofs={**fixed, (1, "x"): 1e-310})
        for kwargs in (
                {"member": member(young_Pa=1.5e308),
                 "nodal_forces": None},
                {"member": member(),
                 "nodal_forces": {(1, "y"): 1.5e308}},
                {"member": member(young_Pa=1e-170),
                 "nodal_forces": {(1, "x"): 1e140}},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((ModelError, SolveFailed)):
                    solve_frame_3d(
                        self.nodes, [kwargs["member"]],
                        fixed_dofs=fixed,
                        nodal_forces=kwargs["nodal_forces"])

    def test_free_dof_limit(self):
        count = DENSE_DOF_LIMIT + 3
        n_members_needed = (count + 5) // 6
        n_nodes = n_members_needed + 1
        nodes = tuple((float(index), 0.0, 0.0) for index in range(n_nodes))
        members = tuple(
            member(index, index + 1)
            for index in range(n_members_needed - 1))
        # Add one last member so every node is connected.
        members = members + (member(n_members_needed - 1,
                                    n_members_needed),)
        nodes = nodes[:n_members_needed + 1]
        with self.assertRaisesRegex(ModelError, "300"):
            solve_frame_3d(nodes, members, fixed_dofs=clamp_nodes(0))
        self.assertGreater(n_nodes * 6 - 6, DENSE_DOF_LIMIT)

    def test_astra_regressions_stiffness_underflow_dist_moment_and_orthonormality(self):
        # 1. Tiny E*A=1e-340 with L=1e-100 gives representable EA/L = 1e-240.
        m_ea = FrameMember3D(0, 1, 1e-170, 1.0, 1e-170, 1.0, 1.0, 1e-100)
        fixed_ea = {
            (i, j): 0.0 for i in range(2) for j in range(6)
            if (i, j) != (1, 3)
        }
        fixed_ea[(1, 0)] = 0.01
        r_ea = solve_frame_3d(
            [(0.0, 0.0, 0.0), (1e-100, 0.0, 0.0)], [m_ea], fixed_ea)
        self.assertTrue(
            math.isclose(r_ea.element_forces[0].forces_j[0], 1e-242, rel_tol=1e-12))

        # 2. Tiny L=1e-170 with q_y=1e300 must preserve representable moments ±q*L^2/12.
        m_dist = FrameMember3D(
            0, 1, 1e-150, 1.0, 1e-20, 1e-150, 1e-150, 1e-170,
            distributed_y_N_m=1e300)
        fixed_dist = {
            (i, j): 0.0 for i in range(2) for j in range(6)
            if (i, j) != (1, 0)
        }
        r_dist = solve_frame_3d(
            [(0.0, 0.0, 0.0), (1e-170, 0.0, 0.0)], [m_dist], fixed_dist)
        expected_m = 1e300 * (1e-170 / 12.0) * 1e-170
        self.assertTrue(
            math.isclose(r_dist.element_forces[0].forces_i[5], -expected_m, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(r_dist.element_forces[0].forces_j[5], expected_m, rel_tol=1e-12))

        # 3. Near-collinear ref_up must yield orthonormal R (|R R^T - I| < 1e-12)
        #    and exact axial tension displacement.
        m_orth = FrameMember3D(
            0, 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ref_up=(1.00000000001, 2.0, 3.0))
        r_orth = solve_frame_3d(
            [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)], [m_orth],
            fixed_dofs=clamp_nodes(0),
            nodal_forces={(1, "x"): 1.0, (1, "y"): 2.0, (1, "z"): 3.0})
        scale = math.sqrt(14.0)
        self.assertTrue(math.isclose(r_orth.displacements[1][0], 1.0 * scale, rel_tol=1e-12))
        self.assertTrue(math.isclose(r_orth.displacements[1][1], 2.0 * scale, rel_tol=1e-12))
        self.assertTrue(math.isclose(r_orth.displacements[1][2], 3.0 * scale, rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
