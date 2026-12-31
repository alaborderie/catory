"""2D and 3D pin-jointed truss transient dynamics and harmonic FRF."""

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
from catory.truss import TrussMember, solve_truss_2d, solve_truss_3d  # noqa: E402
from catory.truss_dynamics import (  # noqa: E402
    DENSE_DOF_LIMIT, HARMONIC_DOF_LIMIT, MAX_FREQUENCIES, MAX_STEPS,
    TrussDynamicsResult, TrussDynamicsStep, TrussHarmonicResult,
    TrussHarmonicStep, solve_truss_dynamics_2d, solve_truss_dynamics_3d,
    solve_truss_harmonic_2d, solve_truss_harmonic_3d)
from catory.truss_modal import (  # noqa: E402
    TrussModalMember, solve_truss_modal_2d, solve_truss_modal_3d)

E = 210e9
A = 0.01
RHO = 7850.0
L = 2.0
AXES_2D = ("x", "y")
AXES_3D = ("x", "y", "z")


def bar_2d(young=E, area=A, density=RHO, length=L):
    nodes = [(0.0, 0.0), (length, 0.0)]
    members = [TrussModalMember(0, 1, young, area, density)]
    fixed = [(0, "x"), (0, "y"), (1, "y")]
    return nodes, members, fixed


def triangle_2d(young=E, area=A, density=RHO):
    nodes = [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]
    members = [
        TrussModalMember(0, 2, young, area, density),
        TrussModalMember(1, 2, young, area, density),
    ]
    fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
    return nodes, members, fixed


def tripod_3d(young=E, area=A, density=RHO, height=2.0):
    nodes = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (-1.0, -1.0, 0.0),
        (0.0, 0.0, height),
    ]
    members = [TrussModalMember(index, 3, young, area, density)
               for index in range(3)]
    fixed = [(node, axis) for node in range(3) for axis in range(3)]
    return nodes, members, fixed


def field_from_mode_2d(mode, n_nodes, amplitude=0.001):
    largest = max(abs(value) for row in mode.displacements for value in row)
    scale = amplitude / largest
    return {
        (node, AXES_2D[axis]): scale * mode.displacements[node][axis]
        for node in range(n_nodes) for axis in range(2)
    }


def field_from_mode_3d(mode, n_nodes, amplitude=0.001):
    largest = max(abs(value) for row in mode.displacements for value in row)
    scale = amplitude / largest
    return {
        (node, AXES_3D[axis]): scale * mode.displacements[node][axis]
        for node in range(n_nodes) for axis in range(3)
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
    rows = {node: [0.0] * 3 for node in range(n_nodes)}
    for (node, axis), value in field.items():
        rows[node][AXES_3D.index(axis)] = value
    rotated = {}
    for node, row in rows.items():
        combined = apply_rotation(matrix, row)
        for index, axis in enumerate(AXES_3D):
            if combined[index] != 0.0:
                rotated[(node, axis)] = combined[index]
    return rotated


def rotate_field_2d(field, angle):
    c, s = math.cos(angle), math.sin(angle)
    rows = {}
    for (node, axis), value in field.items():
        rows.setdefault(node, [0.0, 0.0])[AXES_2D.index(axis)] = value
    rotated = {}
    for node, (ux, uy) in rows.items():
        values = (c * ux - s * uy, s * ux + c * uy)
        for index, axis in enumerate(AXES_2D):
            if values[index] != 0.0:
                rotated[(node, axis)] = values[index]
    return rotated


class TransientDynamics(unittest.TestCase):
    def test_free_vibration_matches_modal_frequencies_and_conserves_energy(self):
        for formulation in ("consistent", "lumped"):
            nodes, members, fixed = triangle_2d()
            modal = solve_truss_modal_2d(
                nodes, members, fixed, n_modes=2,
                mass_formulation=formulation)
            for mode in modal.modes:
                with self.subTest(dimension=2, formulation=formulation,
                                  mode=mode.mode_index):
                    omega = mode.angular_frequency_rad_s
                    u0 = field_from_mode_2d(mode, len(nodes))
                    dt = 2.0 * math.pi / omega / 100.0
                    n_steps = 50
                    result = solve_truss_dynamics_2d(
                        nodes, members, fixed_dofs=fixed, dt_s=dt,
                        n_steps=n_steps, mass_formulation=formulation,
                        initial_displacements=u0)
                    self.assertIsInstance(result, TrussDynamicsResult)
                    self.assertIsInstance(result.steps[0], TrussDynamicsStep)
                    self.assertEqual(result.dimension, 2)
                    self.assertEqual(result.n_nodes, len(nodes))
                    self.assertEqual(result.n_members, len(members))
                    self.assertEqual(result.n_dofs, 2 * len(nodes))
                    self.assertEqual(result.n_free_dofs, 2)
                    self.assertEqual(result.mass_formulation, formulation)
                    self.assertEqual(result.dt_s, dt)
                    self.assertEqual(result.n_steps, n_steps)
                    self.assertEqual(len(result.steps), n_steps + 1)
                    self.assertEqual(
                        [step.step_index for step in result.steps],
                        list(range(n_steps + 1)))
                    self.assertAlmostEqual(
                        result.total_mass_kg,
                        RHO * A * 2.0 * math.hypot(2.0, 3.0), places=9)
                    self.assertLessEqual(result.max_relative_residual, 1e-8)
                    self.assertEqual(
                        result.max_relative_residual,
                        max(step.relative_residual
                            for step in result.steps))
                    initial_energy = result.steps[0].total_energy_J
                    self.assertGreater(initial_energy, 0.0)
                    max_error = max(
                        abs(step.total_energy_J - initial_energy)
                        / initial_energy for step in result.steps)
                    self.assertLess(max_error, 1e-11)
                    for step in result.steps:
                        self.assertAlmostEqual(
                            step.total_energy_J,
                            step.kinetic_energy_J + step.strain_energy_J,
                            delta=1e-12 * max(step.total_energy_J, 1.0))
                    initial = result.steps[0]
                    expected = [
                        -omega * omega * value
                        for row in initial.displacements for value in row
                    ]
                    actual = [
                        value for row in initial.accelerations
                        for value in row
                    ]
                    scale = max(abs(value) for value in expected)
                    error = max(
                        abs(a - b) for a, b in zip(actual, expected))
                    self.assertLess(error, 1e-8 * max(scale, 1.0))

        for formulation in ("consistent", "lumped"):
            nodes, members, fixed = tripod_3d()
            modal = solve_truss_modal_3d(
                nodes, members, fixed, n_modes=3,
                mass_formulation=formulation)
            for mode in modal.modes:
                with self.subTest(dimension=3, formulation=formulation,
                                  mode=mode.mode_index):
                    omega = mode.angular_frequency_rad_s
                    u0 = field_from_mode_3d(mode, len(nodes))
                    dt = 2.0 * math.pi / omega / 100.0
                    n_steps = 50
                    result = solve_truss_dynamics_3d(
                        nodes, members, fixed_dofs=fixed, dt_s=dt,
                        n_steps=n_steps, mass_formulation=formulation,
                        initial_displacements=u0)
                    self.assertEqual(result.dimension, 3)
                    self.assertEqual(result.n_nodes, len(nodes))
                    self.assertEqual(result.n_members, len(members))
                    self.assertEqual(result.n_dofs, 3 * len(nodes))
                    self.assertEqual(result.n_free_dofs, 3)
                    self.assertEqual(result.mass_formulation, formulation)
                    self.assertEqual(len(result.steps), n_steps + 1)
                    self.assertAlmostEqual(
                        result.total_mass_kg,
                        RHO * A * (2.0 * math.sqrt(5.0) + math.sqrt(6.0)),
                        places=9)
                    self.assertLessEqual(result.max_relative_residual, 1e-8)
                    initial_energy = result.steps[0].total_energy_J
                    self.assertGreater(initial_energy, 0.0)
                    max_error = max(
                        abs(step.total_energy_J - initial_energy)
                        / initial_energy for step in result.steps)
                    self.assertLess(max_error, 1e-11)
                    initial = result.steps[0]
                    expected = [
                        -omega * omega * value
                        for row in initial.displacements for value in row
                    ]
                    actual = [
                        value for row in initial.accelerations
                        for value in row
                    ]
                    scale = max(abs(value) for value in expected)
                    error = max(
                        abs(a - b) for a, b in zip(actual, expected))
                    self.assertLess(error, 1e-8 * max(scale, 1.0))

    def test_rayleigh_damping_exponential_decay(self):
        nodes, members, fixed = bar_2d()
        mode = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=1).modes[0]
        omega = mode.angular_frequency_rad_s
        alpha = 1.0
        beta = 1e-4
        zeta = 0.5 * (alpha / omega + beta * omega)
        self.assertLess(zeta, 0.5)
        omega_d = omega * math.sqrt(1.0 - zeta * zeta)
        dt = 2.0 * math.pi / omega_d / 200.0
        n_steps = 600
        initial = field_from_mode_2d(mode, len(nodes))
        result = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt, n_steps=n_steps,
            initial_displacements=initial, rayleigh_alpha=alpha,
            rayleigh_beta=beta)
        self.assertEqual(result.rayleigh_alpha_s_inv, alpha)
        self.assertEqual(result.rayleigh_beta_s, beta)
        self.assertLessEqual(result.max_relative_residual, 1e-8)
        energies = [step.total_energy_J for step in result.steps]
        self.assertTrue(all(
            later < earlier
            for earlier, later in zip(energies, energies[1:])))
        self.assertGreater(energies[-1], 0.0)
        tip_initial = initial[(1, "x")]
        self.assertGreater(abs(tip_initial), 0.0)
        for period in range(4):
            step = result.steps[period * 200]
            expected = math.exp(-zeta * omega * step.time_s)
            actual = step.displacements[1][0] / tip_initial
            self.assertGreater(actual, 0.0)
            self.assertLess(abs(actual - expected), 2e-2 * expected)

    def test_step_load_overshoot_and_force_history_schedules(self):
        nodes, members, fixed = bar_2d()
        static = solve_truss_2d(
            nodes, [TrussMember(0, 1, E, A)], fixed_dofs=fixed,
            nodal_forces={(1, "x"): 1000.0})
        static_tip = static.displacements[1][0]
        self.assertNotEqual(static_tip, 0.0)
        mode = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=1).modes[0]
        omega = mode.angular_frequency_rad_s
        dt = 2.0 * math.pi / omega / 200.0
        loads = {(1, "x"): 1000.0}
        step_result = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt, n_steps=200,
            nodal_forces=loads)
        self.assertLessEqual(step_result.max_relative_residual, 1e-8)
        history = [step.displacements[1][0] for step in step_result.steps]
        overshoot = max(abs(value) for value in history) / abs(static_tip)
        self.assertGreater(overshoot, 1.9)
        self.assertLess(overshoot, 2.05)

        sequence_steps = 10
        constant_sequence = [loads] * (sequence_steps + 1)
        constant_nodal = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, nodal_forces=loads)
        constant_list = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, force_history=constant_sequence)
        constant_callable = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, force_history=lambda _time: loads)
        for other in (constant_list, constant_callable):
            self.assertLess(
                max_row_difference(
                    constant_nodal.steps[-1].displacements,
                    other.steps[-1].displacements),
                1e-12)
        history = [
            {(1, "x"): 1000.0 * math.cos(2.0 * math.pi * index * dt / (
                2.0 * math.pi / omega))}
            for index in range(sequence_steps + 1)
        ]
        from_sequence = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps, force_history=history)
        from_callable = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=dt,
            n_steps=sequence_steps,
            force_history=lambda time_s: {
                (1, "x"): 1000.0 * math.cos(
                    2.0 * math.pi * time_s / (2.0 * math.pi / omega))
            })
        self.assertLess(
            max_row_difference(
                from_sequence.steps[-1].displacements,
                from_callable.steps[-1].displacements),
            1e-12)
        self.assertGreater(
            max(abs(step.displacements[1][0])
                for step in from_sequence.steps), 0.0)

    def test_rotation_and_translation_invariance_2d_and_3d(self):
        shift = float(2 ** 52)
        for formulation in ("consistent", "lumped"):
            with self.subTest(dimension=2, formulation=formulation):
                nodes, members, fixed = triangle_2d()
                u0 = {(2, "x"): 0.001, (2, "y"): -0.0005}
                v0 = {(2, "x"): 0.02, (2, "y"): -0.01}
                dt = 1e-5
                base = solve_truss_dynamics_2d(
                    nodes, members, fixed_dofs=fixed, dt_s=dt,
                    n_steps=20, mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(base.max_relative_residual, 1e-8)
                shifted = solve_truss_dynamics_2d(
                    [(x + shift, y - shift) for x, y in nodes],
                    members, fixed_dofs=fixed, dt_s=dt, n_steps=20,
                    mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(shifted.max_relative_residual, 1e-8)
                for base_step, shifted_step in (
                        (base.steps[10], shifted.steps[10]),
                        (base.steps[-1], shifted.steps[-1])):
                    self.assertLess(
                        max_row_difference(
                            base_step.displacements,
                            shifted_step.displacements),
                        1e-12)
                    self.assertLess(
                        max_row_difference(
                            base_step.velocities,
                            shifted_step.velocities),
                        1e-12)
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - shifted.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-10)

                angle = 0.7
                c, s = math.cos(angle), math.sin(angle)
                rotated_nodes = [
                    (c * x - s * y, s * x + c * y) for x, y in nodes]
                rotated = solve_truss_dynamics_2d(
                    rotated_nodes, members, fixed_dofs=fixed, dt_s=dt,
                    n_steps=20, mass_formulation=formulation,
                    initial_displacements=rotate_field_2d(u0, angle),
                    initial_velocities=rotate_field_2d(v0, angle))
                self.assertLessEqual(rotated.max_relative_residual, 1e-8)
                for base_step, rotated_step in (
                        (base.steps[10], rotated.steps[10]),
                        (base.steps[-1], rotated.steps[-1])):
                    transformed = tuple(
                        (
                            c * row[0] - s * row[1],
                            s * row[0] + c * row[1],
                        )
                        for row in base_step.displacements)
                    difference = max_row_difference(
                        transformed, rotated_step.displacements)
                    scale = max(
                        abs(value)
                        for row in rotated_step.displacements
                        for value in row)
                    self.assertLess(difference, 1e-10 * max(scale, 1e-3))
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - rotated.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-9)

            with self.subTest(dimension=3, formulation=formulation):
                nodes, members, fixed = tripod_3d()
                u0 = {(3, "x"): 0.001, (3, "y"): -0.0004,
                      (3, "z"): 0.0007}
                v0 = {(3, "x"): 0.01, (3, "y"): 0.02,
                      (3, "z"): -0.015}
                dt = 1e-5
                base = solve_truss_dynamics_3d(
                    nodes, members, fixed_dofs=fixed, dt_s=dt,
                    n_steps=20, mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(base.max_relative_residual, 1e-8)
                shifted = solve_truss_dynamics_3d(
                    [(x + shift, y - shift, z + shift)
                     for x, y, z in nodes],
                    members, fixed_dofs=fixed, dt_s=dt, n_steps=20,
                    mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(shifted.max_relative_residual, 1e-8)
                for base_step, shifted_step in (
                        (base.steps[10], shifted.steps[10]),
                        (base.steps[-1], shifted.steps[-1])):
                    self.assertLess(
                        max_row_difference(
                            base_step.displacements,
                            shifted_step.displacements),
                        1e-12)
                    self.assertLess(
                        max_row_difference(
                            base_step.velocities,
                            shifted_step.velocities),
                        1e-12)
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - shifted.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-10)

                matrix = orthogonal_matrix(0.7, -0.4, 1.1)
                rotated_nodes = [apply_rotation(matrix, point)
                                 for point in nodes]
                rotated = solve_truss_dynamics_3d(
                    rotated_nodes, members, fixed_dofs=fixed,
                    dt_s=dt, n_steps=20, mass_formulation=formulation,
                    initial_displacements=rotate_field_3d(
                        u0, matrix, len(nodes)),
                    initial_velocities=rotate_field_3d(
                        v0, matrix, len(nodes)))
                self.assertLessEqual(rotated.max_relative_residual, 1e-8)
                for base_step, rotated_step in (
                        (base.steps[10], rotated.steps[10]),
                        (base.steps[-1], rotated.steps[-1])):
                    transformed = tuple(
                        apply_rotation(matrix, row)
                        for row in base_step.displacements)
                    difference = max_row_difference(
                        transformed, rotated_step.displacements)
                    scale = max(
                        abs(value)
                        for row in rotated_step.displacements
                        for value in row)
                    self.assertLess(difference, 1e-10 * max(scale, 1e-3))
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - rotated.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-9)


class HarmonicResponse(unittest.TestCase):
    def test_static_limit_matches_static_truss_2d_and_3d(self):
        for formulation in ("consistent", "lumped"):
            nodes, members, fixed = triangle_2d()
            loads = {(2, "x"): 1000.0, (2, "y"): -500.0}
            static_members = [
                TrussMember(member.n0, member.n1, member.young_Pa,
                            member.area_m2)
                for member in members
            ]
            static = solve_truss_2d(
                nodes, static_members, fixed_dofs=fixed,
                nodal_forces=loads)
            harmonic = solve_truss_harmonic_2d(
                nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
                nodal_forces=loads, mass_formulation=formulation)
            self.assertIsInstance(harmonic, TrussHarmonicResult)
            self.assertIsInstance(harmonic.steps[0], TrussHarmonicStep)
            self.assertEqual(harmonic.dimension, 2)
            self.assertEqual(harmonic.n_nodes, len(nodes))
            self.assertEqual(harmonic.n_members, len(members))
            self.assertEqual(harmonic.n_dofs, 2 * len(nodes))
            self.assertEqual(harmonic.n_free_dofs, 2)
            self.assertEqual(harmonic.mass_formulation, formulation)
            self.assertEqual(harmonic.rayleigh_alpha_s_inv, 0.0)
            self.assertEqual(harmonic.rayleigh_beta_s, 0.0)
            self.assertEqual(harmonic.structural_damping, 0.0)
            self.assertLessEqual(harmonic.max_relative_residual, 1e-10)
            step = harmonic.steps[0]
            self.assertEqual(step.frequency_Hz, 0.0)
            self.assertEqual(step.angular_frequency_rad_s, 0.0)
            self.assertLessEqual(step.relative_residual, 1e-10)
            difference = max_row_difference(
                static.displacements, step.displacements_real)
            self.assertLess(difference, 1e-12)
            for row in step.displacements_imag:
                self.assertEqual(row, (0.0, 0.0))
            for node, row in enumerate(step.amplitudes):
                for axis in range(2):
                    self.assertAlmostEqual(
                        row[axis],
                        abs(step.displacements_real[node][axis]), places=15)
            self.assertEqual(
                step.max_amplitude,
                max(value for row in step.amplitudes for value in row))

            with self.subTest(dimension=3, formulation=formulation):
                nodes3, members3, fixed3 = tripod_3d()
                loads3 = {
                    (3, "x"): 300.0, (3, "y"): -200.0, (3, "z"): -1000.0}
                static3 = solve_truss_3d(
                    nodes3,
                    [TrussMember(member.n0, member.n1, member.young_Pa,
                                 member.area_m2)
                     for member in members3],
                    fixed_dofs=fixed3, nodal_forces=loads3)
                harmonic3 = solve_truss_harmonic_3d(
                    nodes3, members3, fixed_dofs=fixed3,
                    frequencies_Hz=[0.0], nodal_forces=loads3,
                    mass_formulation=formulation)
                self.assertEqual(harmonic3.dimension, 3)
                self.assertEqual(harmonic3.n_free_dofs, 3)
                self.assertEqual(len(harmonic3.steps), 1)
                step3 = harmonic3.steps[0]
                self.assertLess(
                    max_row_difference(
                        static3.displacements, step3.displacements_real),
                    1e-12)
                self.assertLessEqual(step3.relative_residual, 1e-10)
                for row in step3.displacements_imag:
                    self.assertEqual(row, (0.0, 0.0, 0.0))

    def test_damped_resonance_peak_phase_and_rayleigh_structural_complex(self):
        nodes, members, fixed = bar_2d()
        mode = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=1).modes[0]
        frequency = mode.frequency_Hz
        loads = {(1, "x"): 1000.0}
        sweep = solve_truss_harmonic_2d(
            nodes, members, fixed_dofs=fixed,
            frequencies_Hz=[0.8 * frequency, frequency, 1.2 * frequency],
            nodal_forces=loads, structural_damping=0.05)
        self.assertEqual(len(sweep.steps), 3)
        amplitudes = [step.max_amplitude for step in sweep.steps]
        self.assertGreater(amplitudes[1], amplitudes[0])
        self.assertGreater(amplitudes[1], amplitudes[2])
        peak = sweep.steps[1]
        real = peak.displacements_real[1][0]
        imag = peak.displacements_imag[1][0]
        self.assertLess(abs(real), 1e-10 * peak.max_amplitude)
        self.assertLess(imag, 0.0)
        self.assertAlmostEqual(
            math.atan2(imag, real), -0.5 * math.pi, places=9)
        self.assertAlmostEqual(
            peak.amplitudes[1][0], peak.max_amplitude, places=15)
        self.assertAlmostEqual(
            peak.amplitudes[1][0], abs(imag), places=15)

        # Analytic single-DOF FRF with Rayleigh and structural damping and a
        # complex nodal force.
        nodes_l, members_l, fixed_l = bar_2d()
        young, area, density = E, A, RHO
        stiffness = young * area / L
        mass = density * area * L / 2.0  # lumped free node 1 x
        natural_omega = math.sqrt(stiffness / mass)
        test_frequency = 0.7 * natural_omega / (2.0 * math.pi)
        omega = 2.0 * math.pi * test_frequency
        alpha = 2.0
        beta = 1e-5
        eta = 0.03
        force = complex(1000.0, 250.0)
        impedance = (stiffness - omega * omega * mass) + 1j * (
            omega * (alpha * mass + beta * stiffness) + eta * stiffness)
        expected = force / impedance
        result = solve_truss_harmonic_2d(
            nodes_l, members_l, fixed_dofs=fixed_l,
            frequencies_Hz=[test_frequency],
            nodal_forces={(1, "x"): force},
            mass_formulation="lumped", rayleigh_alpha=alpha,
            rayleigh_beta=beta, structural_damping=eta)
        step = result.steps[0]
        self.assertLessEqual(step.relative_residual, 1e-10)
        self.assertTrue(math.isclose(
            step.displacements_real[1][0], expected.real,
            rel_tol=1e-10, abs_tol=0.0))
        self.assertTrue(math.isclose(
            step.displacements_imag[1][0], expected.imag,
            rel_tol=1e-10, abs_tol=0.0))
        self.assertTrue(math.isclose(
            step.amplitudes[1][0], abs(expected),
            rel_tol=1e-10, abs_tol=0.0))
        self.assertEqual(step.displacements_real[0], (0.0, 0.0))
        self.assertEqual(step.displacements_imag[0], (0.0, 0.0))

    def test_exact_undamped_resonance_raises_solve_failed_2d_and_3d(self):
        nodes, members, fixed = bar_2d()
        mode = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=1).modes[0]
        with self.assertRaises(SolveFailed):
            solve_truss_harmonic_2d(
                nodes, members, fixed_dofs=fixed,
                frequencies_Hz=[mode.frequency_Hz],
                nodal_forces={(1, "x"): 1000.0})
        damped = solve_truss_harmonic_2d(
            nodes, members, fixed_dofs=fixed,
            frequencies_Hz=[mode.frequency_Hz],
            nodal_forces={(1, "x"): 1000.0}, structural_damping=0.05)
        self.assertLessEqual(damped.steps[0].relative_residual, 1e-10)

        nodes3, members3, fixed3 = tripod_3d()
        mode3 = solve_truss_modal_3d(
            nodes3, members3, fixed3, n_modes=1).modes[0]
        with self.assertRaises(SolveFailed):
            solve_truss_harmonic_3d(
                nodes3, members3, fixed_dofs=fixed3,
                frequencies_Hz=[mode3.frequency_Hz],
                nodal_forces={(3, "x"): 1000.0})
        damped3 = solve_truss_harmonic_3d(
            nodes3, members3, fixed_dofs=fixed3,
            frequencies_Hz=[mode3.frequency_Hz],
            nodal_forces={(3, "x"): 1000.0}, structural_damping=0.05)
        self.assertLessEqual(damped3.steps[0].relative_residual, 1e-10)

    def test_harmonic_refusals_dense_limit_and_max_frequencies(self):
        nodes, members, fixed = bar_2d()
        base = dict(
            fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces={(1, "x"): 1.0})
        huge = 10 ** 5000
        cases = [
            ("mass_formulation", "rowsum"), ("mass_formulation", None),
            ("mass_formulation", 1),
            ("rayleigh_alpha", -1.0), ("rayleigh_alpha", math.nan),
            ("rayleigh_alpha", math.inf), ("rayleigh_alpha", True),
            ("rayleigh_alpha", huge),
            ("rayleigh_beta", -1e-9), ("rayleigh_beta", math.nan),
            ("rayleigh_beta", True), ("rayleigh_beta", huge),
            ("structural_damping", -1.0),
            ("structural_damping", math.nan),
            ("structural_damping", math.inf),
            ("structural_damping", True),
            ("structural_damping", huge),
            ("frequencies_Hz", []), ("frequencies_Hz", [-1.0]),
            ("frequencies_Hz", [math.nan]),
            ("frequencies_Hz", [math.inf]),
            ("frequencies_Hz", [True]), ("frequencies_Hz", "bad"),
            ("frequencies_Hz", huge), ("frequencies_Hz", [huge]),
            ("frequencies_Hz", list(range(MAX_FREQUENCIES + 1))),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(base)
                options[name] = value
                with self.assertRaises(ModelError) as caught:
                    solve_truss_harmonic_2d(nodes, members, **options)
                self.assertLess(len(str(caught.exception)), 400)

        for bad_fixed in (
                {(0, "x"): Decimal("1e-500")},
                {(0, "x"): 1e-6}, {(0, "x"): True},
                {(0, "x"): "0"}, {(0, "x"): math.nan},
                {(0, "x"): math.inf}, {(0, "x"): huge},
                [(0, "z")], [(True, "x")], [(0, 3)], [(99, "x")],
                [("bad",)], [(0,)], "x", (0, 0, 0),
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_harmonic_2d(
                        nodes, members,
                        **dict(base, fixed_dofs=bad_fixed))
                self.assertLess(len(str(caught.exception)), 400)
        accepted = solve_truss_harmonic_2d(
            nodes, members,
            **dict(base, fixed_dofs={
                (0, "x"): Decimal("0E-500"), (0, "y"): 0.0,
                (1, "y"): 0}))
        self.assertEqual(len(accepted.steps), 1)

        for bad_force in (
                None, [], "bad", {"x": 1.0}, {(99, "x"): 1.0},
                {(0, "z"): 1.0}, {(1, "x"): math.nan},
                {(1, "x"): math.inf}, {(1, "x"): True},
                {(1, "x"): huge}, {(1, "x"): complex(math.nan, 0.0)},
                {(1, "x"): complex(0.0, math.inf)},
        ):
            with self.subTest(bad_force=bad_force):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_harmonic_2d(
                        nodes, members,
                        **dict(base, nodal_forces=bad_force))
                self.assertLess(len(str(caught.exception)), 400)

        # Mechanisms are refused even with a subnormal Young modulus.
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_harmonic_2d(
                nodes, [TrussModalMember(0, 1, 1e-310, A, RHO)],
                fixed_dofs=[(0, "x"), (0, "y")],
                frequencies_Hz=[0.0], nodal_forces={(1, "x"): 1.0})
        all_fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_harmonic_2d(
                nodes, members,
                **dict(base, fixed_dofs=all_fixed))

        # Dense harmonic DOF limit in 2D and 3D.
        count_2d = HARMONIC_DOF_LIMIT // 2 + 3
        many_nodes_2d = [(float(index), 0.0)
                         for index in range(count_2d)]
        many_members_2d = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count_2d - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(HARMONIC_DOF_LIMIT)):
            solve_truss_harmonic_2d(
                many_nodes_2d, many_members_2d,
                fixed_dofs=[(0, "x"), (0, "y")],
                frequencies_Hz=[0.0], nodal_forces={})
        count_3d = HARMONIC_DOF_LIMIT // 3 + 3
        many_nodes_3d = [(float(index), 0.0, 0.0)
                         for index in range(count_3d)]
        many_members_3d = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count_3d - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(HARMONIC_DOF_LIMIT)):
            solve_truss_harmonic_3d(
                many_nodes_3d, many_members_3d,
                fixed_dofs=[(0, 0), (0, 1), (0, 2)],
                frequencies_Hz=[0.0], nodal_forces={})

        # Maximum accepted frequency count.
        result = solve_truss_harmonic_2d(
            nodes, members,
            **dict(base, frequencies_Hz=[0.0] * MAX_FREQUENCIES))
        self.assertEqual(len(result.steps), MAX_FREQUENCIES)
        for step in result.steps:
            self.assertEqual(step.relative_residual, 0.0)

    def test_astra_regressions_tiny_load_omega2_underflow_complex_overflow(self):
        # 1. Subnormal load must raise SolveFailed, never silently vanish.
        for dimension in (2, 3):
            with self.subTest(dimension=dimension, case="tiny_load"):
                nodes, members, fixed = bar_2d(
                    young=1e307, area=1.0, density=1.0, length=1.0)
                if dimension == 2:
                    with self.assertRaises(SolveFailed):
                        solve_truss_harmonic_2d(
                            nodes, members, fixed_dofs=fixed,
                            frequencies_Hz=[0.0],
                            nodal_forces={(1, "x"): 1e-310})
                else:
                    nodes3 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
                    members3 = [TrussModalMember(0, 1, 1e307, 1.0, 1.0)]
                    fixed3 = [
                        (0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
                    with self.assertRaises(SolveFailed):
                        solve_truss_harmonic_3d(
                            nodes3, members3, fixed_dofs=fixed3,
                            frequencies_Hz=[0.0],
                            nodal_forces={(1, "x"): 1e-310})

        # 2. omega^2 underflow with huge mass must still produce the exact
        # dynamic impedance through frexp/ldexp.
        frequency = 1e-170 / math.tau
        omega = 2.0 * math.pi * frequency
        self.assertEqual(omega * omega, 0.0)
        expected = float(
            Decimal(1)
            / (Decimal(repr(2e-40))
               - Decimal(repr(omega)) ** 2 * Decimal(repr(1.2e302)) / 2))
        for dimension in (2, 3):
            with self.subTest(dimension=dimension, case="omega2_underflow"):
                nodes, members, fixed = bar_2d(
                    young=2e-40, area=1.0, density=1.2e302, length=1.0)
                if dimension == 2:
                    step = solve_truss_harmonic_2d(
                        nodes, members, fixed_dofs=fixed,
                        frequencies_Hz=[frequency],
                        nodal_forces={(1, "x"): 1.0},
                        mass_formulation="lumped").steps[0]
                    actual = step.displacements_real[1][0]
                else:
                    nodes3 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
                    members3 = [TrussModalMember(
                        0, 1, 2e-40, 1.0, 1.2e302)]
                    fixed3 = [
                        (0, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
                    step = solve_truss_harmonic_3d(
                        nodes3, members3, fixed_dofs=fixed3,
                        frequencies_Hz=[frequency],
                        nodal_forces={(1, "x"): 1.0},
                        mass_formulation="lumped").steps[0]
                    actual = step.displacements_real[1][0]
                self.assertTrue(math.isclose(
                    actual, expected, rel_tol=1e-12, abs_tol=0.0),
                    f"{actual!r} != {expected!r}")
                self.assertLessEqual(step.relative_residual, 1e-10)

        # 3. Complex magnitude overflow must raise SolveFailed.
        nodes, members, fixed = bar_2d(
            young=1e307, area=1.0, density=1.0, length=1.0)
        with self.assertRaises(SolveFailed):
            solve_truss_harmonic_2d(
                nodes, members, fixed_dofs=fixed,
                frequencies_Hz=[1.0], nodal_forces={(1, "x"): 1.0},
                structural_damping=35.95)
        with self.assertRaises(SolveFailed):
            solve_truss_harmonic_2d(
                nodes, members, fixed_dofs=fixed,
                frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): complex(1.5e308, 1.5e308)})


class HardeningRegressions(unittest.TestCase):
    def test_transient_mixed_scale_forces_and_3d_singular_stiffness(self):
        nodes, _, fixed = triangle_2d()
        members = [
            TrussModalMember(0, 2, 1e40, 1.0, 1e40),
            TrussModalMember(1, 2, 1e40, 1.0, 1e40),
        ]
        isolated = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=1.0, n_steps=1,
            nodal_forces={(2, 0): 1e-170})
        self.assertNotEqual(isolated.steps[0].accelerations[2][0], 0.0)
        self.assertEqual(isolated.steps[0].accelerations[2][1], 0.0)
        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_2d(
                nodes, members, fixed_dofs=fixed, dt_s=1.0, n_steps=1,
                nodal_forces={(2, 0): 1e-170, (2, 1): 1e170})

        # 3D stiffness singular by rounding: near-planar tripod passes the
        # compatibility rank test but Cholesky rejects the tiny pivot.
        nodes3, members3, fixed3 = tripod_3d(height=1e-8)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_truss_dynamics_3d(
                nodes3, members3, fixed_dofs=fixed3, dt_s=1e-4,
                n_steps=1, initial_displacements={(3, "z"): 0.001})
        with self.assertRaises((ModelError, SolveFailed)):
            solve_truss_harmonic_3d(
                nodes3, members3, fixed_dofs=fixed3,
                frequencies_Hz=[0.0],
                nodal_forces={(3, "x"): 1.0})
        nodes3_mech, members3_mech, fixed3_mech = tripod_3d(height=1e-11)
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_dynamics_3d(
                nodes3_mech, members3_mech, fixed_dofs=fixed3_mech,
                dt_s=1e-4, n_steps=1)

    def test_subnormal_offdiagonal_k_m_length_and_projected_stiffness(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        # Subnormal normalized M off-diagonal from a very light connector.
        members_m = [
            TrussModalMember(0, 1, 1.0, 1.0, 1e290),
            TrussModalMember(0, 2, 1.0, 1.0, 1e290),
            TrussModalMember(1, 2, 1.0, 1.0, 1e-290),
        ]
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_truss_dynamics_2d(
                nodes, members_m, fixed_dofs=fixed, dt_s=0.1, n_steps=2)
        # Subnormal normalized K off-diagonal from a very soft connector.
        members_k = [
            TrussModalMember(0, 1, 1e290, 1.0, 1.0),
            TrussModalMember(0, 2, 1e290, 1.0, 1.0),
            TrussModalMember(1, 2, 1e290, 1.0, 1.0),
        ]
        # Same geometry with a tiny connecting stiffness is expressed by a
        # tiny Young modulus on the connector.
        members_k[2] = TrussModalMember(1, 2, 1e-290, 1.0, 1.0)
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_truss_dynamics_2d(
                nodes, members_k, fixed_dofs=fixed, dt_s=0.1, n_steps=2)
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_truss_harmonic_2d(
                nodes, members_m, fixed_dofs=fixed,
                frequencies_Hz=[0.0], nodal_forces={})
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_truss_harmonic_2d(
                nodes, members_k, fixed_dofs=fixed,
                frequencies_Hz=[0.0], nodal_forces={})

        # Subnormal material coefficients and projected stiffness.
        for young, density in ((8e-322, 1.0), (1.0, 8e-322)):
            with self.subTest(young=young, density=density):
                with self.assertRaises(SolveFailed):
                    solve_truss_dynamics_2d(
                        [(0.0, 0.0), (1.0, 0.0)],
                        [TrussModalMember(
                            0, 1, young, 1.0, density)],
                        fixed_dofs=[
                            (0, 0), (0, 1), (1, 1)],
                        dt_s=0.1, n_steps=1)

        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_2d(
                [(0.0, 0.0), (1.1e-10, 1.0)],
                [TrussModalMember(0, 1, 1.0, 3e-302, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (1, 1)],
                dt_s=0.1, n_steps=1)
        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_3d(
                [(0.0, 0.0, 0.0), (1.1e-10, 1.0, 0.0)],
                [TrussModalMember(0, 1, 1.0, 3e-302, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                dt_s=0.1, n_steps=1)
        with self.assertRaises(SolveFailed):
            solve_truss_harmonic_2d(
                [(0.0, 0.0), (1.1e-10, 1.0)],
                [TrussModalMember(0, 1, 1.0, 3e-302, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (1, 1)],
                frequencies_Hz=[0.0], nodal_forces={})

        # Subnormal member length in 2D and 3D.
        d = 5e-324
        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_2d(
                [(0.0, 0.0), (d, d)],
                [TrussModalMember(0, 1, 1e-300, 1.0, 1e308)],
                fixed_dofs=[(0, 0), (0, 1), (1, 1)],
                dt_s=0.1, n_steps=1)
        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_3d(
                [(0.0, 0.0, 0.0), (d, d, 0.0)],
                [TrussModalMember(0, 1, 1e-300, 1.0, 1e308)],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                dt_s=0.1, n_steps=1)

    def test_dynamics_input_and_option_refusals(self):
        nodes, members, fixed = bar_2d()
        member = members[0]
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
                [("bad",)], [(0,)], "x", ((0, 0, 0),),
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_dynamics_2d(
                        nodes, [member], fixed_dofs=bad_fixed,
                        dt_s=1e-5, n_steps=1)
                self.assertLess(len(str(caught.exception)), 400)
        accepted = solve_truss_dynamics_2d(
            nodes, [member],
            fixed_dofs={
                (0, "x"): Decimal("0E-500"),
                (0, "y"): 0.0,
                (1, "y"): 0,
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
                    "initial_displacements": {(1, "x"): math.nan}}),
                ("initial_free_bool", {
                    "initial_displacements": {(1, "x"): True}}),
                ("initial_not_mapping", {
                    "initial_displacements": [0.0, 1.0]}),
                ("both_loads", {
                    "nodal_forces": {}, "force_history": []}),
                ("force_not_mapping", {
                    "nodal_forces": lambda _t: {}}),
                ("force_bad_value", {
                    "nodal_forces": {(1, "x"): math.inf}}),
                ("history_short", {"force_history": []}),
                ("history_long", {"force_history": [{}] * 3}),
                ("history_text", {"force_history": "bad"}),
                ("history_entries", {
                    "force_history": [object(), object()]}),
        ):
            with self.subTest(label=label):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_dynamics_2d(
                        nodes, [member], fixed_dofs=fixed, dt_s=1e-5,
                        n_steps=1, **kwargs)
                self.assertLess(len(str(caught.exception)), 400)

        result = solve_truss_dynamics_2d(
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
                {"rayleigh_alpha": -1.0},
                {"rayleigh_alpha": math.nan},
                {"rayleigh_alpha": True},
                {"rayleigh_beta": -1e-6},
                {"rayleigh_beta": math.inf},
                {"rayleigh_beta": "0"},
        ):
            base = {"dt_s": 1e-5, "n_steps": 1}
            base.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_dynamics_2d(
                        nodes, [member], fixed_dofs=fixed, **base)
                self.assertLess(len(str(caught.exception)), 400)

        for bad_nodes in (
                [], "bad", [(0.0, 0.0)], [(0.0, math.nan), (L, 0.0)],
                [(0.0, 0.0), (huge, 0.0)]):
            with self.assertRaises(ModelError):
                solve_truss_dynamics_2d(
                    bad_nodes, [member], fixed_dofs=fixed, dt_s=1e-5,
                    n_steps=1)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_truss_dynamics_2d(
                    nodes, bad_members, fixed_dofs=fixed, dt_s=1e-5,
                    n_steps=1)

        # Mechanisms are refused with ModelError even at E = rho = 1e-310.
        for young in (1.0, 1e-310):
            with self.subTest(mechanism_young=young):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_truss_dynamics_2d(
                        nodes,
                        [TrussModalMember(0, 1, young, A, RHO)],
                        fixed_dofs=[], dt_s=1e-5, n_steps=1)
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_truss_dynamics_2d(
                        nodes,
                        [TrussModalMember(0, 1, young, A, RHO)],
                        fixed_dofs=[(0, "x"), (0, "y")], dt_s=1e-5,
                        n_steps=1)
        nodes3 = [(0.0, 0.0, 0.0), (L, 0.0, 0.0)]
        member3 = TrussModalMember(0, 1, E, A, RHO)
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_dynamics_3d(
                nodes3, [member3], fixed_dofs=[], dt_s=1e-5, n_steps=1)
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_dynamics_3d(
                nodes3, [member3],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 2)],
                dt_s=1e-5, n_steps=1)
        all_fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_dynamics_2d(
                nodes, [member], fixed_dofs=all_fixed, dt_s=1e-5, n_steps=1)

        # Dense DOF limits in both dimensions.
        count_2d = DENSE_DOF_LIMIT // 2 + 3
        many_nodes_2d = [(float(index), 0.0)
                         for index in range(count_2d)]
        many_members_2d = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count_2d - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_dynamics_2d(
                many_nodes_2d, many_members_2d,
                fixed_dofs=[(0, "x"), (0, "y")], dt_s=1e-5, n_steps=1)
        count_3d = DENSE_DOF_LIMIT // 3 + 3
        many_nodes_3d = [(float(index), 0.0, 0.0)
                         for index in range(count_3d)]
        many_members_3d = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count_3d - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_dynamics_3d(
                many_nodes_3d, many_members_3d,
                fixed_dofs=[(0, 0), (0, 1), (0, 2)], dt_s=1e-5, n_steps=1)

    def test_frozen_dataclasses_strict_json_and_huge_counters(self):
        nodes, members, fixed = bar_2d()
        result = solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=1e-5, n_steps=2,
            initial_displacements={(1, "x"): 0.001})
        self.assertIsInstance(result, TrussDynamicsResult)
        self.assertIsInstance(result.steps[0], TrussDynamicsStep)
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
        self.assertEqual(len(payload["steps"][0]["displacements"]), 2)
        self.assertEqual(len(payload["steps"][0]["displacements"][0]), 2)
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

        nodes3, members3, fixed3 = tripod_3d()
        result3 = solve_truss_dynamics_3d(
            nodes3, members3, fixed_dofs=fixed3, dt_s=1e-5, n_steps=1)
        payload3 = result3.to_dict()
        self.assertEqual(payload3["dimension"], 3)
        self.assertEqual(len(payload3["steps"][0]["displacements"][0]), 3)
        self.assertEqual(
            json.loads(json.dumps(payload3, allow_nan=False)), payload3)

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
                {"rayleigh_beta_s": math.inf},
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
                {"displacements": ((math.nan, 0.0),) * 2},
                {"velocities": ((0.0, 0.0, 0.0),) * 2},
                {"accelerations": (math.inf,) * 2},
        ):
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result.steps[0], **replacement).to_dict()

        # Harmonic result contract and strict JSON.
        harmonic = solve_truss_harmonic_2d(
            nodes, members, fixed_dofs=fixed,
            frequencies_Hz=[0.0, 100.0],
            nodal_forces={(1, "x"): 1000.0},
            rayleigh_alpha=0.1, rayleigh_beta=1e-5,
            structural_damping=0.02)
        payload_h = harmonic.to_dict()
        self.assertEqual(set(payload_h), {
            "dimension", "n_nodes", "n_members", "n_dofs", "n_free_dofs",
            "mass_formulation", "rayleigh_alpha_s_inv", "rayleigh_beta_s",
            "structural_damping", "total_mass_kg", "max_relative_residual",
            "steps",
        })
        self.assertEqual(set(payload_h["steps"][0]), {
            "frequency_Hz", "angular_frequency_rad_s", "displacements_real",
            "displacements_imag", "amplitudes", "max_amplitude",
            "relative_residual",
        })
        self.assertEqual(
            json.loads(json.dumps(payload_h, allow_nan=False)), payload_h)
        self.assertEqual(len(payload_h["steps"]), 2)
        self.assertEqual(len(payload_h["steps"][0]["displacements_real"]), 2)
        self.assertEqual(
            len(payload_h["steps"][0]["amplitudes"][0]), 2)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            harmonic.steps[0].frequency_Hz = 1.0

        harmonic3 = solve_truss_harmonic_3d(
            nodes3, members3, fixed_dofs=fixed3,
            frequencies_Hz=[0.0], nodal_forces={(3, "z"): -100.0})
        payload_h3 = harmonic3.to_dict()
        self.assertEqual(payload_h3["dimension"], 3)
        self.assertEqual(
            len(payload_h3["steps"][0]["amplitudes"][0]), 3)
        self.assertEqual(
            json.loads(json.dumps(payload_h3, allow_nan=False)), payload_h3)

        for field_name in (
                "n_nodes", "n_members", "n_dofs", "n_free_dofs"):
            with self.subTest(harmonic_field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        harmonic, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        for replacement in (
                {"dimension": 4}, {"dimension": True},
                {"mass_formulation": "rowsum"},
                {"rayleigh_alpha_s_inv": -1.0},
                {"rayleigh_beta_s": -1.0},
                {"structural_damping": -0.1},
                {"total_mass_kg": 0.0},
                {"max_relative_residual": math.nan},
                {"steps": ()}, {"steps": (object(),)}):
            with self.assertRaises(ModelError):
                dataclasses.replace(harmonic, **replacement).to_dict()
        for replacement in (
                {"frequency_Hz": -1.0},
                {"frequency_Hz": math.nan},
                {"angular_frequency_rad_s": math.inf},
                {"max_amplitude": -1.0},
                {"max_amplitude": math.nan},
                {"relative_residual": math.nan},
                {"displacements_real": ((math.nan, 0.0),) * 2},
                {"displacements_imag": ((0.0, 0.0, 0.0),) * 2},
                {"amplitudes": ((-1.0, 0.0),) * 2},
                {"amplitudes": ((0.0, 0.0, 0.0),) * 2},
        ):
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    harmonic.steps[0], **replacement).to_dict()

        # Package re-exports and constants.
        self.assertIs(
            catory.solve_truss_dynamics_2d, solve_truss_dynamics_2d)
        self.assertIs(
            catory.solve_truss_dynamics_3d, solve_truss_dynamics_3d)
        self.assertIs(
            catory.solve_truss_harmonic_2d, solve_truss_harmonic_2d)
        self.assertIs(
            catory.solve_truss_harmonic_3d, solve_truss_harmonic_3d)
        self.assertIs(catory.TrussDynamicsResult, TrussDynamicsResult)
        self.assertIs(catory.TrussDynamicsStep, TrussDynamicsStep)
        self.assertIs(catory.TrussHarmonicResult, TrussHarmonicResult)
        self.assertIs(catory.TrussHarmonicStep, TrussHarmonicStep)
        self.assertEqual(catory.DENSE_DOF_LIMIT, 240)
        self.assertEqual(catory.HARMONIC_DOF_LIMIT, 120)
        self.assertEqual(catory.MAX_STEPS, 2000)
        self.assertEqual(catory.MAX_FREQUENCIES, 500)
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        self.assertEqual(MAX_STEPS, 2000)

    def test_inputs_are_not_modified(self):
        nodes, members, fixed = triangle_2d()
        nodes_before = list(nodes)
        members_before = list(members)
        fixed_before = list(fixed)
        force = {(2, "x"): 100.0}
        solve_truss_dynamics_2d(
            nodes, members, fixed_dofs=fixed, dt_s=1e-5, n_steps=2,
            nodal_forces=force)
        solve_truss_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces=force)
        self.assertEqual(nodes, nodes_before)
        self.assertEqual(members, members_before)
        self.assertEqual(fixed, fixed_before)

    def test_astra_regressions_sv_add_underflow_and_rayleigh_damping_underflow(self):
        # 1. Mixed-scale initial displacement + tiny decoupled force must raise
        # SolveFailed in _sv_add instead of silently zeroing a_x = 1e-210.
        with self.assertRaises(SolveFailed):
            solve_truss_dynamics_2d(
                [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)],
                [TrussModalMember(i, 2, 1e40, 1.0, 1e40) for i in range(2)],
                fixed_dofs=[(0, 0), (0, 1), (1, 0), (1, 1)],
                mass_formulation="lumped", dt_s=1.0, n_steps=1,
                initial_displacements={(2, 1): 1e130},
                nodal_forces={(2, 0): 1e-170},
            )

        # 2. Rayleigh damping omega * alpha * M must not underflow when
        # omega = 1e-170, alpha = 1e-170, M = 1e300 (exact Z = 1e-40*(1 + i)).
        for dim in (2, 3):
            with self.subTest(dim=dim):
                if dim == 2:
                    step = solve_truss_harmonic_2d(
                        [(0.0, 0.0), (1.0, 0.0)],
                        [TrussModalMember(0, 1, 2e-40, 1.0, 2e300)],
                        fixed_dofs=[(0, 0), (0, 1), (1, 1)],
                        mass_formulation="lumped",
                        frequencies_Hz=[1e-170 / math.tau],
                        rayleigh_alpha=1e-170,
                        nodal_forces={(1, 0): 1.0},
                    ).steps[0]
                else:
                    step = solve_truss_harmonic_3d(
                        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                        [TrussModalMember(0, 1, 2e-40, 1.0, 2e300)],
                        fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                        mass_formulation="lumped",
                        frequencies_Hz=[1e-170 / math.tau],
                        rayleigh_alpha=1e-170,
                        nodal_forces={(1, 0): 1.0},
                    ).steps[0]
                self.assertTrue(math.isclose(
                    step.displacements_real[1][0], 5e39, rel_tol=1e-12))
                self.assertTrue(math.isclose(
                    step.displacements_imag[1][0], -5e39, rel_tol=1e-12))
                self.assertLessEqual(step.relative_residual, 1e-10)


if __name__ == "__main__":
    unittest.main()
