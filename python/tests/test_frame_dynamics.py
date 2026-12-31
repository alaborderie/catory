"""2D and 3D Euler-Bernoulli frame transient dynamics: analytic and contracts."""

import dataclasses
from decimal import Decimal
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.frame_dynamics import (  # noqa: E402
    DENSE_DOF_LIMIT, MAX_STEPS, FrameDynamicsResult, FrameDynamicsStep,
    solve_frame_dynamics_2d, solve_frame_dynamics_3d)
from catory.frame_modal import (  # noqa: E402
    FrameModalMember2D, solve_frame_modal_2d)
from catory.frame_modal3d import (  # noqa: E402
    FrameModalMember3D, solve_frame_modal_3d)
from catory.frame2d import FrameMember2D, solve_frame_2d  # noqa: E402


E = 210e9
G = 80e9
A = 0.01
I = 1e-4
IY = 2.0e-5
IZ = 3.0e-5
J = 7.0e-5
RHO = 7850.0
L = 2.0
AXES_2D = ("x", "y", "rz")
AXES_3D = ("x", "y", "z", "rx", "ry", "rz")


def beam_mesh_2d(n_elements, length=L, *, density=RHO):
    nodes = [(length * index / n_elements, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember2D(index, index + 1, E, A, I, density)
        for index in range(n_elements)
    ]
    return nodes, members


def beam_mesh_3d(n_elements, length=L, *, density=RHO):
    nodes = [(length * index / n_elements, 0.0, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember3D(index, index + 1, E, G, A, IY, IZ, J, density)
        for index in range(n_elements)
    ]
    return nodes, members


def clamp_nodes_3d(*nodes):
    return [(node, axis) for node in nodes for axis in range(6)]


def field_from_mode_2d(mode, n_nodes, amplitude=0.01):
    largest = max(abs(value) for row in mode.displacements for value in row)
    scale = amplitude / largest
    return {
        (node, AXES_2D[axis]): scale * mode.displacements[node][axis]
        for node in range(n_nodes) for axis in range(3)
    }


def field_from_mode_3d(mode, n_nodes, amplitude=0.002):
    largest = max(abs(value) for row in mode.displacements for value in row)
    scale = amplitude / largest
    return {
        (node, AXES_3D[axis]): scale * mode.displacements[node][axis]
        for node in range(n_nodes) for axis in range(6)
    }


def max_row_difference(rows_a, rows_b):
    return max(
        abs(a - b)
        for row_a, row_b in zip(rows_a, rows_b)
        for a, b in zip(row_a, row_b)
    )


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


def rotate_field_3d(field, matrix, n_nodes):
    rows = {node: [0.0] * 6 for node in range(n_nodes)}
    for (node, axis), value in field.items():
        rows[node][AXES_3D.index(axis)] = value
    rotated = {}
    for node, row in rows.items():
        translation = apply_rotation(matrix, row[:3])
        rotation = apply_rotation(matrix, row[3:])
        combined = list(translation) + list(rotation)
        for index, axis in enumerate(AXES_3D):
            if combined[index] != 0.0:
                rotated[(node, axis)] = combined[index]
    return rotated


class FrameDynamics2D(unittest.TestCase):
    def test_cantilever_free_vibration_matches_first_mode(self):
        nodes, members = beam_mesh_2d(6)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = solve_frame_modal_2d(
                    nodes, members, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                mode = modal.modes[0]
                omega = mode.omega_rad_s
                u0 = field_from_mode_2d(mode, len(nodes))
                dt = 2.0 * math.pi / omega / 200.0
                n_steps = 200
                result = solve_frame_dynamics_2d(
                    nodes, members, fixed_dofs=fixed, dt_s=dt,
                    n_steps=n_steps, mass_formulation=formulation,
                    initial_displacements=u0)
                self.assertIsInstance(result, FrameDynamicsResult)
                self.assertIsInstance(result.steps[0], FrameDynamicsStep)
                self.assertEqual(result.dimension, 2)
                self.assertEqual(result.n_nodes, len(nodes))
                self.assertEqual(result.n_members, len(members))
                self.assertEqual(result.n_dofs, 3 * len(nodes))
                self.assertEqual(result.n_free_dofs, 18)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertEqual(result.dt_s, dt)
                self.assertEqual(result.n_steps, n_steps)
                self.assertEqual(len(result.steps), n_steps + 1)
                self.assertEqual(result.rayleigh_alpha_s_inv, 0.0)
                self.assertEqual(result.rayleigh_beta_s, 0.0)
                self.assertAlmostEqual(
                    result.total_mass_kg, RHO * A * L, places=9)
                self.assertEqual(
                    [step.step_index for step in result.steps],
                    list(range(n_steps + 1)))
                self.assertEqual(
                    result.max_relative_residual,
                    max(step.relative_residual for step in result.steps))
                self.assertLessEqual(result.max_relative_residual, 1e-10)
                for step in result.steps:
                    self.assertLessEqual(step.relative_residual, 1e-8)
                    self.assertGreaterEqual(step.total_energy_J, 0.0)
                    self.assertAlmostEqual(
                        step.total_energy_J,
                        step.kinetic_energy_J + step.strain_energy_J,
                        delta=1e-12 * max(step.total_energy_J, 1.0))

                initial_energy = result.steps[0].total_energy_J
                self.assertGreater(initial_energy, 0.0)
                max_energy_error = max(
                    abs(step.total_energy_J - initial_energy) / initial_energy
                    for step in result.steps)
                self.assertLess(max_energy_error, 1e-11)

                # The initial acceleration of an exact eigenmode is
                # a0 = -omega^2 u0, proving the frequency match.
                initial = result.steps[0]
                expected_acceleration = [
                    -omega * omega * step_value
                    for row in initial.displacements
                    for step_value in row
                ]
                actual_acceleration = [
                    value for row in initial.accelerations for value in row
                ]
                scale = max(
                    abs(value) for value in expected_acceleration)
                error = max(
                    abs(a - b)
                    for a, b in zip(actual_acceleration, expected_acceleration))
                self.assertLess(error, 1e-8 * max(scale, 1.0))

                # Zero crossing of the tip transverse displacement gives the
                # quarter period directly from the time history.
                tip_axis = 1
                tip = [step.displacements[-1][tip_axis]
                       for step in result.steps]
                crossing = None
                for index in range(1, len(tip)):
                    if tip[index - 1] > 0.0 and tip[index] <= 0.0:
                        fraction = tip[index - 1] / (
                            tip[index - 1] - tip[index])
                        crossing = (
                            result.steps[index - 1].time_s
                            + fraction * dt)
                        break
                self.assertIsNotNone(crossing)
                expected_quarter = math.pi / (2.0 * omega)
                self.assertLess(
                    abs(crossing - expected_quarter), 2e-3 * expected_quarter)

    def test_rayleigh_damping_exponential_amplitude_and_energy_decay(self):
        nodes, members = beam_mesh_2d(6)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        mode = solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=1).modes[0]
        omega = mode.omega_rad_s
        alpha = 1.0
        beta = 1e-4
        zeta = 0.5 * (alpha / omega + beta * omega)
        omega_d = omega * math.sqrt(1.0 - zeta * zeta)
        dt = 2.0 * math.pi / omega_d / 200.0
        n_steps = 600
        u0 = field_from_mode_2d(mode, len(nodes))
        result = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt, n_steps=n_steps,
            initial_displacements=u0, rayleigh_alpha=alpha,
            rayleigh_beta=beta)
        self.assertEqual(result.rayleigh_alpha_s_inv, alpha)
        self.assertEqual(result.rayleigh_beta_s, beta)
        self.assertLessEqual(result.max_relative_residual, 1e-8)
        energies = [step.total_energy_J for step in result.steps]
        self.assertTrue(all(
            next_energy < energy
            for energy, next_energy in zip(energies, energies[1:])))
        self.assertGreater(energies[-1], 0.0)

        tip_initial = u0[(len(nodes) - 1, "y")]
        self.assertGreater(abs(tip_initial), 0.0)
        for period in range(4):
            step = result.steps[period * 200]
            time_s = step.time_s
            expected = math.exp(-zeta * omega * time_s)
            actual = step.displacements[-1][1] / tip_initial
            self.assertGreater(actual, 0.0)
            self.assertLess(
                abs(actual - expected), 2e-2 * expected)

    def test_step_load_overshoot_and_force_history_schedules(self):
        nodes, members = beam_mesh_2d(8)
        static_members = [
            FrameMember2D(index, index + 1, E, A, I)
            for index in range(len(members))
        ]
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        tip_node = len(nodes) - 1
        force = -1000.0
        loads = {(tip_node, "y"): force}
        static = solve_frame_2d(
            nodes, static_members, fixed_dofs=fixed, nodal_forces=loads)
        static_tip = static.displacements[tip_node][1]
        self.assertNotEqual(static_tip, 0.0)

        mode = solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=1).modes[0]
        omega = mode.omega_rad_s
        dt = 2.0 * math.pi / omega / 200.0
        n_steps = 200
        step_result = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt, n_steps=n_steps,
            nodal_forces=loads)
        self.assertLessEqual(step_result.max_relative_residual, 1e-8)
        tip_history = [
            step.displacements[tip_node][1] for step in step_result.steps]
        peak = max(abs(value) for value in tip_history)
        overshoot = peak / abs(static_tip)
        self.assertGreater(overshoot, 1.8)
        self.assertLess(overshoot, 2.05)

        sequence_steps = 10
        constant_sequence = [loads] * (sequence_steps + 1)
        constant_nodal = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, nodal_forces=loads)
        constant_list = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, force_history=constant_sequence)
        constant_callable = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps,
            force_history=lambda _time: loads)
        for other in (constant_list, constant_callable):
            self.assertLess(
                max_row_difference(
                    constant_nodal.steps[-1].displacements,
                    other.steps[-1].displacements),
                1e-12)

        history = [
            {(tip_node, "y"): force * math.cos(
                2.0 * math.pi * index * dt / (2.0 * math.pi / omega))}
            for index in range(sequence_steps + 1)
        ]
        from_sequence = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, force_history=history)
        from_callable = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps,
            force_history=lambda time_s: {
                (tip_node, "y"): force * math.cos(
                    2.0 * math.pi * time_s / (2.0 * math.pi / omega))
            })
        self.assertLess(
            max_row_difference(
                from_sequence.steps[-1].displacements,
                from_callable.steps[-1].displacements),
            1e-12)
        self.assertGreater(
            max(abs(step.displacements[tip_node][1])
                for step in from_sequence.steps), 0.0)


class FrameDynamics3D(unittest.TestCase):
    def select_family_mode(self, modes, indices, n_nodes):
        chosen = []
        other = [index for index in range(6) if index not in indices]
        for mode in modes:
            family = max(
                abs(mode.displacements[node][index])
                for node in range(n_nodes) for index in indices)
            rest = max(
                abs(mode.displacements[node][index])
                for node in range(n_nodes) for index in other)
            if family > 100.0 * rest:
                chosen.append(mode)
        chosen.sort(key=lambda mode: mode.frequency_Hz)
        return chosen[0]

    def test_cantilever_bending_y_bending_z_torsion_modes(self):
        nodes, members = beam_mesh_3d(4)
        fixed = clamp_nodes_3d(0)
        modal = solve_frame_modal_3d(
            nodes, members, fixed_dofs=fixed, n_modes=12)
        families = {
            "bending_y": (1, 5),
            "bending_z": (2, 4),
            "torsion": (3,),
        }
        selected = {
            name: self.select_family_mode(modal.modes, indices, len(nodes))
            for name, indices in families.items()
        }
        self.assertEqual(
            len({mode.mode_index for mode in selected.values()}), 3)
        for name, mode in selected.items():
            with self.subTest(family=name):
                omega = mode.angular_frequency_rad_s
                u0 = field_from_mode_3d(mode, len(nodes))
                dt = 2.0 * math.pi / omega / 100.0
                n_steps = 50
                result = solve_frame_dynamics_3d(
                    nodes, members, fixed_dofs=fixed, dt_s=dt,
                    n_steps=n_steps, initial_displacements=u0)
                self.assertEqual(result.dimension, 3)
                self.assertEqual(result.n_nodes, len(nodes))
                self.assertEqual(result.n_members, len(members))
                self.assertEqual(result.n_dofs, 6 * len(nodes))
                self.assertEqual(result.n_free_dofs, 6 * (len(nodes) - 1))
                self.assertAlmostEqual(
                    result.total_mass_kg, RHO * A * L, places=9)
                self.assertEqual(len(result.steps), n_steps + 1)
                self.assertLessEqual(result.max_relative_residual, 1e-8)
                initial_energy = result.steps[0].total_energy_J
                self.assertGreater(initial_energy, 0.0)
                max_energy_error = max(
                    abs(step.total_energy_J - initial_energy)
                    / initial_energy for step in result.steps)
                self.assertLess(max_energy_error, 1e-11)

                initial = result.steps[0]
                # Frequency from the exact initial acceleration relation.
                numerator = 0.0
                denominator = 0.0
                for node in range(len(nodes)):
                    for axis in range(6):
                        displacement = initial.displacements[node][axis]
                        acceleration = initial.accelerations[node][axis]
                        numerator += -acceleration * displacement
                        denominator += displacement * displacement
                omega_numeric = math.sqrt(numerator / denominator)
                self.assertLess(
                    abs(omega_numeric - omega) / omega, 1e-6)
                error = max_row_difference(
                    initial.accelerations,
                    tuple(
                        tuple(-omega * omega * value for value in row)
                        for row in initial.displacements))
                scale = max(
                    abs(value)
                    for row in initial.displacements for value in row)
                self.assertLess(
                    error, 1e-6 * omega * omega * max(scale, 1.0))

    def test_rotation_invariance_and_translation_invariance(self):
        nodes = [
            (0.0, 0.0, 0.0), (0.0, 0.0, 3.0),
            (4.0, 0.0, 3.0), (4.0, 0.0, 0.0),
        ]
        specs = [
            (0, 1, (0.0, 1.0, 0.0)),
            (1, 2, (0.0, 0.0, 1.0)),
            (2, 3, (0.0, 1.0, 0.0)),
        ]
        members = [
            FrameModalMember3D(
                node_i, node_j, E, G, 0.02, IY, IZ, J, RHO,
                ref_axis=ref)
            for node_i, node_j, ref in specs
        ]
        fixed_3d = clamp_nodes_3d(0, 3)
        u0 = {
            (1, "z"): 0.001, (2, "z"): 0.001,
            (1, "rx"): 0.0001, (1, "ry"): 0.0002,
        }
        v0 = {(1, "y"): 0.01, (2, "rz"): 0.001}
        dt = 1e-4
        n_steps = 20
        base = solve_frame_dynamics_3d(
            nodes, members, fixed_dofs=fixed_3d, dt_s=dt,
            n_steps=n_steps, initial_displacements=u0,
            initial_velocities=v0)
        self.assertLessEqual(base.max_relative_residual, 1e-8)

        shift = float(2 ** 52)
        shifted_nodes = [
            (x + shift, y - shift, z + shift) for x, y, z in nodes
        ]
        shifted = solve_frame_dynamics_3d(
            shifted_nodes, members, fixed_dofs=fixed_3d, dt_s=dt,
            n_steps=n_steps, initial_displacements=u0,
            initial_velocities=v0)
        self.assertLessEqual(shifted.max_relative_residual, 1e-8)
        for base_step, shifted_step in (
                (base.steps[10], shifted.steps[10]),
                (base.steps[-1], shifted.steps[-1])):
            self.assertLess(
                max_row_difference(
                    base_step.displacements, shifted_step.displacements),
                1e-12)
            self.assertLess(
                max_row_difference(
                    base_step.velocities, shifted_step.velocities),
                1e-12)
        self.assertLess(
            abs(base.steps[-1].total_energy_J
                - shifted.steps[-1].total_energy_J)
            / base.steps[-1].total_energy_J,
            1e-10)

        matrix = orthogonal_matrix(0.7, -0.4, 1.1)
        rotated_nodes = [apply_rotation(matrix, point) for point in nodes]
        rotated_members = [
            FrameModalMember3D(
                node_i, node_j, E, G, 0.02, IY, IZ, J, RHO,
                ref_axis=apply_rotation(matrix, ref))
            for node_i, node_j, ref in specs
        ]
        rotated = solve_frame_dynamics_3d(
            rotated_nodes, rotated_members, fixed_dofs=fixed_3d,
            dt_s=dt, n_steps=n_steps,
            initial_displacements=rotate_field_3d(u0, matrix, len(nodes)),
            initial_velocities=rotate_field_3d(v0, matrix, len(nodes)))
        self.assertLessEqual(rotated.max_relative_residual, 1e-8)
        for step in rotated.steps:
            for row in step.displacements:
                self.assertTrue(all(math.isfinite(value) for value in row))
        for base_step, rotated_step in (
                (base.steps[10], rotated.steps[10]),
                (base.steps[-1], rotated.steps[-1])):
            transformed = []
            for row in base_step.displacements:
                translated = apply_rotation(matrix, row[:3])
                rotated_part = apply_rotation(matrix, row[3:])
                transformed.append(tuple(translated + rotated_part))
            difference = max_row_difference(
                transformed, rotated_step.displacements)
            scale = max(
                abs(value)
                for row in rotated_step.displacements for value in row)
            self.assertLess(difference, 1e-10 * max(scale, 1e-3))
        self.assertLess(
            abs(base.steps[-1].total_energy_J
                - rotated.steps[-1].total_energy_J)
            / base.steps[-1].total_energy_J,
            1e-9)

        # 2D translation invariance at 2**52.
        nodes_2d = [
            (0.0, 0.0), (0.0, 3.0), (4.0, 3.0), (4.0, 0.0),
        ]
        members_2d = [
            FrameModalMember2D(0, 1, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(1, 2, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(2, 3, E, 0.02, 2e-4, RHO),
        ]
        fixed_2d = [
            (node, axis) for node in (0, 3)
            for axis in ("x", "y", "rz")
        ]
        u0_2d = {(1, "x"): 0.001, (2, "y"): 0.002}
        base_2d = solve_frame_dynamics_2d(
            nodes_2d, members_2d, fixed_dofs=fixed_2d, dt_s=1e-4,
            n_steps=10, initial_displacements=u0_2d)
        shifted_2d = solve_frame_dynamics_2d(
            [(x + shift, y - shift) for x, y in nodes_2d],
            members_2d, fixed_dofs=fixed_2d, dt_s=1e-4, n_steps=10,
            initial_displacements=u0_2d)
        self.assertLess(
            max_row_difference(
                base_2d.steps[-1].displacements,
                shifted_2d.steps[-1].displacements),
            1e-12)
        self.assertLessEqual(base_2d.max_relative_residual, 1e-8)
        self.assertLessEqual(shifted_2d.max_relative_residual, 1e-8)


class FrameDynamicsHardening(unittest.TestCase):
    def test_extreme_scales_do_not_silently_zero_dynamics(self):
        # E = rho = 1e-170 in 2D: both stiffness and mass are tiny, yet the
        # energies and accelerations stay representable and nonzero.
        nodes = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        tiny_members = [
            FrameModalMember2D(0, 1, 1e-170, 1.0, 0.008, 1e-170),
            FrameModalMember2D(1, 2, 1e-170, 1.0, 0.008, 1e-170),
        ]
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        result = solve_frame_dynamics_2d(
            nodes, tiny_members, fixed_dofs=fixed, dt_s=0.01,
            n_steps=20, initial_displacements={(2, "y"): 1.0})
        self.assertLessEqual(result.max_relative_residual, 1e-8)
        initial = result.steps[0]
        self.assertGreater(initial.strain_energy_J, 0.0)
        self.assertGreater(initial.total_energy_J, 0.0)
        self.assertTrue(math.isfinite(initial.total_energy_J))
        self.assertGreater(
            abs(result.steps[-1].displacements[2][1]), 1e-3)
        self.assertTrue(any(
            step.total_energy_J > 0.0 for step in result.steps))

        # Initial displacement 1e-170 with normal engineering properties:
        # the acceleration and later displacements stay nonzero.
        normal_members = [
            FrameModalMember2D(0, 1, E, A, I, RHO),
            FrameModalMember2D(1, 2, E, A, I, RHO),
        ]
        result_tiny_u = solve_frame_dynamics_2d(
            nodes, normal_members, fixed_dofs=fixed, dt_s=1e-5,
            n_steps=20, initial_displacements={(2, "y"): 1e-170})
        self.assertLessEqual(
            result_tiny_u.max_relative_residual, 1e-8)
        self.assertEqual(
            result_tiny_u.steps[0].displacements[2][1], 1e-170)
        self.assertNotEqual(
            result_tiny_u.steps[0].accelerations[2][1], 0.0)
        self.assertGreater(
            abs(result_tiny_u.steps[-1].displacements[2][1]), 1e-180)
        self.assertTrue(math.isfinite(
            result_tiny_u.steps[-1].total_energy_J))
        self.assertGreaterEqual(
            result_tiny_u.steps[-1].total_energy_J, 0.0)

        # 3D with E = G = rho = 1e-170 stays nonzero as well.
        nodes_3d = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        tiny_members_3d = [
            FrameModalMember3D(
                0, 1, 1e-170, 1e-170, 1.0, 0.008, 0.008, 0.008, 1e-170),
            FrameModalMember3D(
                1, 2, 1e-170, 1e-170, 1.0, 0.008, 0.008, 0.008, 1e-170),
        ]
        fixed_3d = clamp_nodes_3d(0)
        result_3d = solve_frame_dynamics_3d(
            nodes_3d, tiny_members_3d, fixed_dofs=fixed_3d, dt_s=0.01,
            n_steps=10, initial_displacements={(2, "y"): 1.0})
        self.assertLessEqual(result_3d.max_relative_residual, 1e-8)
        self.assertGreater(result_3d.steps[0].total_energy_J, 0.0)
        self.assertGreater(
            abs(result_3d.steps[-1].displacements[2][1]), 1e-3)

    def test_subnormal_off_diagonal_raises_solve_failed(self):
        # Two heavy members give normal diagonals on nodes 1 and 2 while the
        # light connecting member contributes a nonzero but subnormal
        # normalized off-diagonal entry to M_ff.  It must be refused before
        # Cholesky rather than silently becoming zero.
        nodes = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        members = [
            FrameModalMember2D(0, 1, 1.0, 1.0, 0.008, 1e290),
            FrameModalMember2D(0, 2, 1.0, 1.0, 0.008, 1e290),
            FrameModalMember2D(1, 2, 1.0, 1.0, 0.008, 1e-290),
        ]
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_frame_dynamics_2d(
                nodes, members, fixed_dofs=fixed, dt_s=0.1, n_steps=2)

        # Subnormal material coefficients are also refused.
        for young, density in ((8e-322, 1.0), (1.0, 8e-322)):
            with self.subTest(young=young, density=density):
                with self.assertRaises(SolveFailed):
                    solve_frame_dynamics_2d(
                        [(0.0, 0.0), (1.0, 0.0)],
                        [FrameModalMember2D(
                            0, 1, young, 1.0, 0.008, density)],
                        fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1)],
                        dt_s=0.1, n_steps=1)

    def test_input_and_option_refusals(self):
        nodes = [(0.0, 0.0), (L, 0.0)]
        member = FrameModalMember2D(0, 1, E, A, I, RHO)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        huge = 10 ** 5000

        for bad_fixed in (
                {(0, "x"): Decimal("1e-500")},
                {(0, "x"): 1e-6},
                {(0, "x"): True},
                {(0, "x"): "0"},
                {(0, "x"): math.nan},
                {(0, "x"): math.inf},
                {(0, "x"): huge},
                [(0, "z")], [(True, "x")], [(0, 3)], [(99, "x")],
                [("bad",)], [(0,)], "x", () + ((0, 0, 0),),
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_dynamics_2d(
                        nodes, [member], fixed_dofs=bad_fixed,
                        dt_s=1e-5, n_steps=1)
                self.assertLess(len(str(caught.exception)), 400)

        # A mapping value of exact zero is accepted.
        accepted = solve_frame_dynamics_2d(
            nodes, [member],
            fixed_dofs={
                (0, "x"): Decimal("0E-500"),
                (0, "y"): 0.0,
                (0, "rz"): 0,
            },
            dt_s=1e-5, n_steps=1)
        self.assertEqual(len(accepted.steps), 2)

        for label, kwargs in (
                ("initial_fixed_decimal", {
                    "initial_displacements": {(0, "x"): Decimal("1e-500")}}),
                ("initial_fixed_bool", {
                    "initial_displacements": {(0, "x"): True}}),
                ("initial_fixed_nonzero", {
                    "initial_velocities": {(0, "y"): 1e-6}}),
                ("initial_free_nan", {
                    "initial_displacements": {(1, "y"): math.nan}}),
                ("initial_free_bool", {
                    "initial_displacements": {(1, "y"): True}}),
                ("initial_not_mapping", {
                    "initial_displacements": [0.0, 1.0]}),
                ("both_loads", {
                    "nodal_forces": {}, "force_history": []}),
                ("force_not_mapping", {
                    "nodal_forces": lambda _t: {}}),
                ("force_bad_value", {
                    "nodal_forces": {(1, "y"): math.inf}}),
                ("history_short", {"force_history": []}),
                ("history_long", {
                    "force_history": [{}] * 3}),
                ("history_text", {"force_history": "bad"}),
                ("history_entries", {
                    "force_history": [object(), object()]}),
        ):
            kwargs = dict(kwargs)
            n_steps = 1
            with self.subTest(label=label):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_dynamics_2d(
                        nodes, [member], fixed_dofs=fixed, dt_s=1e-5,
                        n_steps=n_steps, **kwargs)
                self.assertLess(len(str(caught.exception)), 400)

        # Zero-valued fields on fixed DOFs are accepted.
        result = solve_frame_dynamics_2d(
            nodes, [member], fixed_dofs=fixed, dt_s=1e-5, n_steps=1,
            initial_displacements={(0, "x"): 0.0},
            initial_velocities={(0, "y"): Decimal("0")})
        self.assertEqual(len(result.steps), 2)

        for kwargs in (
                {"n_steps": 0}, {"n_steps": -1}, {"n_steps": True},
                {"n_steps": 1.5}, {"n_steps": math.nan},
                {"n_steps": MAX_STEPS + 1}, {"n_steps": huge},
                {"dt_s": 0.0}, {"dt_s": -1.0}, {"dt_s": math.nan},
                {"dt_s": math.inf}, {"dt_s": True}, {"dt_s": "1e-5"},
                {"dt_s": 1e-200}, {"dt_s": 1e200},
                {"mass_formulation": "rowsum"},
                {"mass_formulation": None},
                {"rayleigh_alpha": -1.0}, {"rayleigh_alpha": math.nan},
                {"rayleigh_alpha": True}, {"rayleigh_beta": -1e-6},
                {"rayleigh_beta": math.inf}, {"rayleigh_beta": "0"},
        ):
            base = {"dt_s": 1e-5, "n_steps": 1}
            base.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_dynamics_2d(
                        nodes, [member], fixed_dofs=fixed, **base)
                self.assertLess(len(str(caught.exception)), 400)

        for bad_nodes in (
                [], "bad", [(0.0, 0.0)], [(0.0, math.nan), (L, 0.0)],
                [(0.0, 0.0), (huge, 0.0)]):
            with self.assertRaises(ModelError):
                solve_frame_dynamics_2d(
                    bad_nodes, [member], fixed_dofs=fixed, dt_s=1e-5,
                    n_steps=1)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_frame_dynamics_2d(
                    nodes, bad_members, fixed_dofs=fixed, dt_s=1e-5,
                    n_steps=1)
        with self.assertRaises(ModelError):
            solve_frame_dynamics_2d(
                nodes, [FrameModalMember2D(0, 1, E, A, I, RHO)],
                fixed_dofs=[(0, "x"), (0, "y")], dt_s=1e-5, n_steps=1)

        # Mechanisms are refused with ModelError in both dimensions.
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_dynamics_2d(
                nodes, [member], fixed_dofs=[], dt_s=1e-5, n_steps=1)
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_dynamics_2d(
                nodes, [member], fixed_dofs=[(0, "x"), (0, "y")],
                dt_s=1e-5, n_steps=1)
        member_3d = FrameModalMember3D(0, 1, E, G, A, IY, IZ, J, RHO)
        nodes_3d = [(0.0, 0.0, 0.0), (L, 0.0, 0.0)]
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_dynamics_3d(
                nodes_3d, [member_3d], fixed_dofs=[], dt_s=1e-5, n_steps=1)
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            solve_frame_dynamics_3d(
                nodes_3d, [member_3d],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],
                dt_s=1e-5, n_steps=1)

        # Dense DOF limits in both dimensions.
        count_2d = DENSE_DOF_LIMIT // 3 + 3
        many_nodes_2d = [(float(index), 0.0) for index in range(count_2d)]
        many_members_2d = [
            FrameModalMember2D(index, index + 1, E, A, I, RHO)
            for index in range(count_2d - 1)
        ]
        self.assertGreater(3 * (count_2d - 1), DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_dynamics_2d(
                many_nodes_2d, many_members_2d, fixed_dofs=fixed,
                dt_s=1e-5, n_steps=1)
        count_3d = DENSE_DOF_LIMIT // 6 + 3
        many_nodes_3d = [
            (float(index), 0.0, 0.0) for index in range(count_3d)]
        many_members_3d = [
            FrameModalMember3D(index, index + 1, E, G, A, IY, IZ, J, RHO)
            for index in range(count_3d - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_dynamics_3d(
                many_nodes_3d, many_members_3d,
                fixed_dofs=clamp_nodes_3d(0), dt_s=1e-5, n_steps=1)

    def test_frozen_dataclasses_strict_json_and_huge_counters(self):
        nodes, members = beam_mesh_2d(3)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        result = solve_frame_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=1e-5, n_steps=2,
            initial_displacements={(3, "y"): 0.001})
        self.assertIsInstance(result, FrameDynamicsResult)
        self.assertIsInstance(result.steps[0], FrameDynamicsStep)
        for item, field, value in (
                (result, "n_steps", 0),
                (result.steps[0], "time_s", 0.0),
                (members[0], "young_Pa", 1.0)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)

        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dimension", "n_nodes", "n_members", "n_dofs", "n_free_dofs",
            "mass_formulation", "dt_s", "n_steps", "rayleigh_alpha_s_inv",
            "rayleigh_beta_s", "total_mass_kg", "max_relative_residual",
            "steps",
        })
        self.assertEqual(set(payload["steps"][0]), {
            "step_index", "time_s", "displacements", "velocities",
            "accelerations", "kinetic_energy_J", "strain_energy_J",
            "total_energy_J", "relative_residual",
        })
        self.assertEqual(len(payload["steps"]), 3)
        self.assertEqual(
            len(payload["steps"][0]["displacements"]), len(nodes))
        self.assertEqual(
            len(payload["steps"][0]["displacements"][0]), 3)
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

        # 3D contract and strict JSON round-trip.
        nodes_3d, members_3d = beam_mesh_3d(2)
        result_3d = solve_frame_dynamics_3d(
            nodes_3d, members_3d, fixed_dofs=clamp_nodes_3d(0),
            dt_s=1e-5, n_steps=1)
        payload_3d = result_3d.to_dict()
        self.assertEqual(payload_3d["dimension"], 3)
        self.assertEqual(len(payload_3d["steps"][0]["displacements"][0]), 6)
        self.assertEqual(
            json.loads(json.dumps(payload_3d, allow_nan=False)), payload_3d)

        huge = 10 ** 5000
        for field_name in (
                "n_nodes", "n_members", "n_dofs", "n_free_dofs",
                "n_steps"):
            with self.subTest(field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        result, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        for replacement in (
                {"dimension": 4}, {"dimension": True},
                {"mass_formulation": "rowsum"},
                {"dt_s": math.nan}, {"dt_s": 0.0},
                {"rayleigh_alpha_s_inv": -1.0},
                {"total_mass_kg": math.inf},
                {"total_mass_kg": 0.0},
                {"max_relative_residual": math.nan},
                {"steps": (object(),)}):
            with self.assertRaises(ModelError):
                dataclasses.replace(result, **replacement).to_dict()

        with self.assertRaises(ModelError) as caught:
            dataclasses.replace(
                result.steps[0], step_index=huge).to_dict()
        self.assertLess(len(str(caught.exception)), 300)
        for replacement in (
                {"time_s": math.inf}, {"kinetic_energy_J": math.nan},
                {"strain_energy_J": -1.0},
                {"total_energy_J": math.inf},
                {"relative_residual": math.nan},
                {"displacements": ((math.nan, 0.0, 0.0),) * len(nodes)},
                {"velocities": ((0.0, 0.0),) * len(nodes)},
                {"accelerations": (math.inf,) * len(nodes)},
        ):
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result.steps[0], **replacement).to_dict()

        # Re-exports in the package namespace.
        self.assertIs(
            catory.solve_frame_dynamics_2d, solve_frame_dynamics_2d)
        self.assertIs(
            catory.solve_frame_dynamics_3d, solve_frame_dynamics_3d)
        self.assertIs(catory.FrameDynamicsResult, FrameDynamicsResult)
        self.assertIs(catory.FrameDynamicsStep, FrameDynamicsStep)
        self.assertEqual(catory.DENSE_DOF_LIMIT, 240)
        self.assertEqual(catory.MAX_STEPS, 2000)

    def test_astra_mixed_scale_forces_and_3d_singular_stiffness_refused(self):
        # 1. Mixed-scale forces (1e-170 alongside 1e170) must not silently drop
        # the small decoupled axial response.
        isolated = solve_frame_dynamics_2d(
            [(0.0, 0.0), (1.0, 0.0)],
            [FrameModalMember2D(0, 1, 1e40, 1.0, 1.0, 1e40)],
            fixed_dofs=[(0, i) for i in range(3)],
            dt_s=1.0, n_steps=1,
            nodal_forces={(1, 0): 1e-170, (1, 1): 0.0},
        )
        self.assertAlmostEqual(
            isolated.steps[0].accelerations[1][0], 3e-210, delta=1e-222)
        with self.assertRaises(SolveFailed):
            solve_frame_dynamics_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [FrameModalMember2D(0, 1, 1e40, 1.0, 1.0, 1e40)],
                fixed_dofs=[(0, i) for i in range(3)],
                dt_s=1.0, n_steps=1,
                nodal_forces={(1, 0): 1e-170, (1, 1): 1e170},
            )
        # 2. 3D stiffness singular by rounding (Iz = 1e-20 on diagonal bar)
        # must be rejected before integration instead of returning zero energy.
        with self.assertRaises((ModelError, SolveFailed)):
            solve_frame_dynamics_3d(
                [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
                [FrameModalMember3D(
                    0, 1, 1.0, 1.0, 1.0, 1.0, 1e-20, 1.0, 1.0)],
                fixed_dofs=(
                    [(0, i) for i in range(6)]
                    + [(1, i) for i in range(2, 6)]
                ),
                initial_displacements={(1, 0): 1.0, (1, 1): -1.0},
                mass_formulation="lumped",
                dt_s=1.0, n_steps=1,
            )


if __name__ == "__main__":
    unittest.main()
