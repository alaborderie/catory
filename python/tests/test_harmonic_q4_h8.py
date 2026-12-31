"""2D Q4 and 3D H8 harmonic FRF: static limits, resonances, invariances, Astra."""

import dataclasses
import decimal
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.h8 import MeshH8, box_h8  # noqa: E402
from catory.harmonic import HarmonicResult, HarmonicStep  # noqa: E402
from catory.harmonic_q4_h8 import (DENSE_DOF_LIMIT, MAX_FREQUENCIES,  # noqa: E402
                                   Q4H8HarmonicResult, Q4H8HarmonicStep,
                                   _cabs, _prepare_matrices,
                                   solve_harmonic_h8, solve_harmonic_q4)
from catory.modal_h8 import solve_modal_h8  # noqa: E402
from catory.modal_q4 import solve_modal_q4  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402


def clamp_left_q4(mesh):
    return [(node, axis)
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) <= 1e-15 for axis in ("x", "y")]


def bar_fixed_q4(mesh):
    fixed = [(node, "y") for node in range(len(mesh.points))]
    fixed += [(node, "x")
              for node, (x, _y) in enumerate(mesh.points)
              if abs(x) <= 1e-15]
    return fixed


def clamp_left_h8(mesh):
    return [(node, axis)
            for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x) <= 1e-15 for axis in range(3)]


def bar_fixed_h8(mesh):
    fixed = []
    for node, (x, _y, _z) in enumerate(mesh.points):
        fixed.append((node, "y"))
        fixed.append((node, "z"))
        if abs(x) <= 1e-15:
            fixed.append((node, "x"))
    return fixed


def tip_q4(mesh, coordinate=1.0):
    return [node for node, (x, _y) in enumerate(mesh.points)
            if abs(x - coordinate) <= 1e-12]


def tip_h8(mesh, coordinate=1.0):
    return [node for node, (x, _y, _z) in enumerate(mesh.points)
            if abs(x - coordinate) <= 1e-12]


def single_dof_q4(*, young=1.0, density=1.0, thickness=1.0):
    mesh = rectangle_q4(1.0, 1.0, 1, 1)
    free = (3, "x")
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in ("x", "y") if (node, axis) != free]
    return mesh, fixed, free


def single_dof_h8(*, young=1.0, density=1.0):
    mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
    free = (7, "x")
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in ("x", "y", "z") if (node, axis) != free]
    return mesh, fixed, free


def w2_times_m(omega, mass):
    """``omega^2 * mass`` through frexp/ldexp without omega^2 underflow."""
    om, oe = math.frexp(omega)
    mm, me = math.frexp(mass)
    return math.ldexp(om * om * mm, 2 * oe + me)


def rotation_matrix_2d(theta):
    c, s = math.cos(theta), math.sin(theta)
    return ((c, -s), (s, c))


class StaticLimit(unittest.TestCase):
    def test_q4_static_limit_plane_stress_and_strain_real_and_complex(self):
        mesh = rectangle_q4(1.0, 0.5, 3, 2)
        fixed = clamp_left_q4(mesh)
        tips = tip_q4(mesh)
        force = {(node, axis): value
                 for node in tips
                 for axis, value in (
                     ("x", complex(2.0, -0.75)),
                     ("y", complex(-0.5, 1.25)))}
        real_force = {key: value.real for key, value in force.items()}
        imag_force = {key: value.imag for key, value in force.items()}
        E, nu, rho, thickness = 120e9, 0.27, 3000.0, 0.01
        for plane_strain in (False, True):
            with self.subTest(plane_strain=plane_strain):
                static_real = catory.solve_q4(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=real_force)
                static_imag = catory.solve_q4(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=imag_force)
                result = solve_harmonic_q4(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertIsInstance(result, Q4H8HarmonicResult)
                self.assertIsInstance(result, HarmonicResult)
                self.assertIsInstance(result.steps[0], Q4H8HarmonicStep)
                self.assertIsInstance(result.steps[0], HarmonicStep)
                self.assertEqual(result.dim, 2)
                self.assertEqual(result.n_nodes, len(mesh.points))
                self.assertEqual(result.n_elements, len(mesh.cells))
                self.assertEqual(result.n_free_dofs,
                                 2 * len(mesh.points) - 2 * len(
                                     [n for n in mesh.points
                                      if abs(n[0]) <= 1e-15]))
                self.assertEqual(result.mass_formulation, "consistent")
                self.assertEqual(result.rayleigh_alpha, 0.3)
                self.assertEqual(result.rayleigh_beta, 1e-4)
                self.assertEqual(result.structural_damping, 0.05)
                self.assertAlmostEqual(
                    result.total_mass_kg, rho * thickness * 1.0 * 0.5,
                    places=10)
                step = result.steps[0]
                self.assertEqual(step.frequency_Hz, 0.0)
                self.assertEqual(step.omega_rad_s, 0.0)
                max_error = 0.0
                for row_real, row_imag, expected_real, expected_imag in zip(
                        step.displacements_real, step.displacements_imag,
                        static_real.displacements, static_imag.displacements):
                    self.assertEqual(len(row_real), 2)
                    for actual, expected in zip(row_real, expected_real):
                        max_error = max(max_error, abs(actual - expected))
                    for actual, expected in zip(row_imag, expected_imag):
                        max_error = max(max_error, abs(actual - expected))
                self.assertLess(max_error, 1e-12)
                self.assertLess(step.relative_residual, 1e-10)
                self.assertAlmostEqual(
                    step.max_amplitude_m, max(step.amplitudes_m), places=15)
                for node, (real_row, imag_row) in enumerate(
                        zip(step.displacements_real,
                            step.displacements_imag)):
                    self.assertAlmostEqual(
                        step.amplitudes_m[node],
                        math.hypot(*real_row, *imag_row), places=15)
                real_only = solve_harmonic_q4(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=real_force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertTrue(all(
                    value == 0.0
                    for row in real_only.steps[0].displacements_imag
                    for value in row))

    def test_h8_static_limit_real_and_complex(self):
        mesh = box_h8(1.0, 0.3, 0.2, 2, 1, 1)
        fixed = clamp_left_h8(mesh)
        tips = tip_h8(mesh)
        force = {(node, axis): value
                 for node in tips
                 for axis, value in (
                     ("x", complex(1.5, 0.25)),
                     ("y", 2.0),
                     ("z", -0.5j))}
        real_force = {key: (value.real if isinstance(value, complex)
                            else value) for key, value in force.items()}
        imag_force = {key: (value.imag if isinstance(value, complex)
                            else 0.0) for key, value in force.items()}
        E, nu, rho = 120e9, 0.27, 3000.0
        static_real = catory.solve_h8(
            mesh, young_Pa=E, poisson=nu, fixed_dofs=fixed,
            nodal_forces=real_force)
        static_imag = catory.solve_h8(
            mesh, young_Pa=E, poisson=nu, fixed_dofs=fixed,
            nodal_forces=imag_force)
        result = solve_harmonic_h8(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            fixed_dofs=fixed, nodal_forces=force, frequencies_Hz=[0.0],
            rayleigh_alpha=0.2, rayleigh_beta=2e-4,
            structural_damping=0.03)
        self.assertEqual(result.dim, 3)
        self.assertEqual(result.n_nodes, len(mesh.points))
        self.assertEqual(result.n_elements, len(mesh.cells))
        self.assertEqual(result.n_free_dofs, 24)
        self.assertAlmostEqual(
            result.total_mass_kg, rho * 1.0 * 0.3 * 0.2, places=9)
        step = result.steps[0]
        max_error = 0.0
        for row_real, row_imag, expected_real, expected_imag in zip(
                step.displacements_real, step.displacements_imag,
                static_real.displacements, static_imag.displacements):
            self.assertEqual(len(row_real), 3)
            for actual, expected in zip(row_real, expected_real):
                max_error = max(max_error, abs(actual - expected))
            for actual, expected in zip(row_imag, expected_imag):
                max_error = max(max_error, abs(actual - expected))
        self.assertLess(max_error, 1e-12)
        self.assertLess(step.relative_residual, 1e-10)
        self.assertAlmostEqual(
            step.max_amplitude_m, max(step.amplitudes_m), places=15)
        real_only = solve_harmonic_h8(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            fixed_dofs=fixed, nodal_forces=real_force,
            frequencies_Hz=[0.0])
        self.assertTrue(all(
            value == 0.0
            for row in real_only.steps[0].displacements_imag
            for value in row))


class ResonanceAndDamping(unittest.TestCase):
    def _check_resonance(self, result, tip_node, axis):
        static, below, peak, above = result.steps
        self.assertEqual(static.frequency_Hz, 0.0)
        self.assertTrue(all(
            value == 0.0
            for row in static.displacements_imag for value in row))
        self.assertGreater(peak.max_amplitude_m, below.max_amplitude_m)
        self.assertGreater(peak.max_amplitude_m, above.max_amplitude_m)
        displacement = complex(
            peak.displacements_real[tip_node][axis],
            peak.displacements_imag[tip_node][axis])
        phase = math.degrees(math.atan2(displacement.imag,
                                        displacement.real))
        self.assertGreater(phase, -100.0)
        self.assertLess(phase, -80.0)
        for step in result.steps:
            self.assertLess(step.relative_residual, 1e-10)
            self.assertAlmostEqual(
                step.max_amplitude_m, max(step.amplitudes_m), places=12)

    def test_q4_resonance_peak_phase_consistent_lumped_rayleigh_eta(self):
        mesh = rectangle_q4(1.0, 0.02, 8, 1)
        fixed = bar_fixed_q4(mesh)
        tips = tip_q4(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        E, rho, thickness = 210e9, 7850.0, 1.0
        damping_cases = (
            dict(rayleigh_alpha=0.3, rayleigh_beta=1e-5),
            dict(structural_damping=0.05),
        )
        for formulation in ("consistent", "lumped"):
            modal = solve_modal_q4(
                mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
                thickness_m=thickness, fixed_dofs=fixed, n_modes=1,
                mass_formulation=formulation)
            f1 = modal.modes[0].frequency_Hz
            for damping in damping_cases:
                with self.subTest(formulation=formulation, **damping):
                    result = solve_harmonic_q4(
                        mesh, young_Pa=E, poisson=0.0,
                        density_kg_m3=rho, thickness_m=thickness,
                        fixed_dofs=fixed, nodal_forces=force,
                        frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                        mass_formulation=formulation, **damping)
                    self.assertEqual(result.mass_formulation, formulation)
                    self._check_resonance(result, tips[0], 0)

    def test_h8_resonance_peak_phase_consistent_lumped_rayleigh_eta(self):
        mesh = box_h8(1.0, 0.1, 0.1, 3, 1, 1)
        fixed = bar_fixed_h8(mesh)
        tips = tip_h8(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        E, rho = 210e9, 7850.0
        damping_cases = (
            dict(rayleigh_alpha=0.3, rayleigh_beta=1e-5),
            dict(structural_damping=0.05),
        )
        for formulation in ("consistent", "lumped"):
            modal = solve_modal_h8(
                mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
                fixed_dofs=fixed, n_modes=1,
                mass_formulation=formulation)
            f1 = modal.modes[0].frequency_hz
            for damping in damping_cases:
                with self.subTest(formulation=formulation, **damping):
                    result = solve_harmonic_h8(
                        mesh, young_Pa=E, poisson=0.0,
                        density_kg_m3=rho, fixed_dofs=fixed,
                        nodal_forces=force,
                        frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                        mass_formulation=formulation, **damping)
                    self.assertEqual(result.mass_formulation, formulation)
                    self._check_resonance(result, tips[0], 0)


class UndampedResonance(unittest.TestCase):
    def test_exact_undamped_resonance_q4_consistent_and_lumped(self):
        mesh = rectangle_q4(1.0, 1.0, 1, 1)
        fixed = clamp_left_q4(mesh)
        force = {(3, "x"): 1.0}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = solve_modal_q4(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                f1 = modal.modes[0].frequency_Hz
                with self.assertRaises(SolveFailed):
                    solve_harmonic_q4(
                        mesh, young_Pa=200e9, poisson=0.3,
                        density_kg_m3=7800.0, fixed_dofs=fixed,
                        nodal_forces=force, frequencies_Hz=[f1],
                        mass_formulation=formulation)
                solved = solve_harmonic_q4(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[f1],
                    mass_formulation=formulation,
                    structural_damping=0.05)
                self.assertLess(
                    solved.steps[0].relative_residual, 1e-10)

    def test_exact_undamped_resonance_h8_consistent_and_lumped(self):
        mesh = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        fixed = clamp_left_h8(mesh)
        force = {(7, "x"): 1.0}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = solve_modal_h8(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                f1 = modal.modes[0].frequency_hz
                with self.assertRaises(SolveFailed):
                    solve_harmonic_h8(
                        mesh, young_Pa=200e9, poisson=0.3,
                        density_kg_m3=7800.0, fixed_dofs=fixed,
                        nodal_forces=force, frequencies_Hz=[f1],
                        mass_formulation=formulation)
                solved = solve_harmonic_h8(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[f1],
                    mass_formulation=formulation,
                    structural_damping=0.05)
                self.assertLess(
                    solved.steps[0].relative_residual, 1e-10)


class Invariances(unittest.TestCase):
    def test_translation_invariance_at_2_pow_52_q4_and_h8(self):
        shift = float(2 ** 52)
        mesh = rectangle_q4(1.0, 1.0, 1, 1)
        fixed = clamp_left_q4(mesh)
        force = {(3, "x"): 3.0, (3, "y"): complex(-1.0, 2.0)}
        base = solve_harmonic_q4(
            mesh, young_Pa=100e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed, frequencies_Hz=[0.0, 50.0],
            nodal_forces=force, structural_damping=0.02)
        shifted_mesh = MeshQ4(
            points=tuple((x + shift, y + shift)
                         for x, y in mesh.points),
            cells=mesh.cells)
        shifted = solve_harmonic_q4(
            shifted_mesh, young_Pa=100e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=fixed,
            frequencies_Hz=[0.0, 50.0], nodal_forces=force,
            structural_damping=0.02)
        for first, second in zip(base.steps, shifted.steps):
            self.assertEqual(
                first.displacements_real, second.displacements_real)
            self.assertEqual(
                first.displacements_imag, second.displacements_imag)
            self.assertEqual(first.max_amplitude_m, second.max_amplitude_m)
        self.assertEqual(base.total_mass_kg, shifted.total_mass_kg)

        cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        fixed3 = clamp_left_h8(cube)
        force3 = {(7, "x"): 2.0}
        base3 = solve_harmonic_h8(
            cube, young_Pa=100e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed3, frequencies_Hz=[0.0, 50.0],
            nodal_forces=force3, structural_damping=0.02)
        shifted_cube = MeshH8(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in cube.points),
            cells=cube.cells)
        shifted3 = solve_harmonic_h8(
            shifted_cube, young_Pa=100e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=fixed3,
            frequencies_Hz=[0.0, 50.0], nodal_forces=force3,
            structural_damping=0.02)
        for first, second in zip(base3.steps, shifted3.steps):
            self.assertEqual(
                first.displacements_real, second.displacements_real)
            self.assertEqual(
                first.displacements_imag, second.displacements_imag)
            self.assertEqual(first.max_amplitude_m, second.max_amplitude_m)
        self.assertEqual(base3.total_mass_kg, shifted3.total_mass_kg)

    def test_rotation_invariance_q4_and_h8(self):
        theta = 0.7
        R = rotation_matrix_2d(theta)
        c, s = R[0][0], R[1][0]

        def rotate2(x, y):
            return (c * x - s * y, s * x + c * y)

        mesh = rectangle_q4(1.0, 1.0, 1, 1)
        fixed = clamp_left_q4(mesh)
        force = {(3, "x"): complex(3.0, -1.0),
                 (3, "y"): complex(-0.5, 2.0)}
        base = solve_harmonic_q4(
            mesh, young_Pa=100e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed, frequencies_Hz=[0.0, 50.0],
            nodal_forces=force, structural_damping=0.02)
        rotated_mesh = MeshQ4(
            points=tuple(rotate2(x, y) for x, y in mesh.points),
            cells=mesh.cells)
        rotated_force = {}
        for node in {key[0] for key in force}:
            fx = complex(force.get((node, "x"), 0j))
            fy = complex(force.get((node, "y"), 0j))
            rotated_force[(node, "x")] = c * fx - s * fy
            rotated_force[(node, "y")] = s * fx + c * fy
        rotated = solve_harmonic_q4(
            rotated_mesh, young_Pa=100e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=fixed,
            frequencies_Hz=[0.0, 50.0], nodal_forces=rotated_force,
            structural_damping=0.02)
        self.assertAlmostEqual(
            base.total_mass_kg, rotated.total_mass_kg, places=9)
        for first, second in zip(base.steps, rotated.steps):
            scale = max(first.max_amplitude_m, 1e-300)
            for node in range(len(mesh.points)):
                ux = complex(first.displacements_real[node][0],
                             first.displacements_imag[node][0])
                uy = complex(first.displacements_real[node][1],
                             first.displacements_imag[node][1])
                vx = complex(second.displacements_real[node][0],
                             second.displacements_imag[node][0])
                vy = complex(second.displacements_real[node][1],
                             second.displacements_imag[node][1])
                back_x = c * vx + s * vy
                back_y = -s * vx + c * vy
                self.assertLess(abs(back_x - ux) / scale, 1e-9)
                self.assertLess(abs(back_y - uy) / scale, 1e-9)

        cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        fixed3 = clamp_left_h8(cube)
        force3 = {(7, "x"): complex(2.0, 0.5)}
        base3 = solve_harmonic_h8(
            cube, young_Pa=100e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=fixed3, frequencies_Hz=[0.0, 50.0],
            nodal_forces=force3, structural_damping=0.02)
        rotated_cube = MeshH8(
            points=tuple(rotate2(x, y) + (z,)
                         for x, y, z in cube.points),
            cells=cube.cells)
        rotated_force3 = {
            (7, "x"): c * complex(force3[(7, "x")]),
            (7, "y"): s * complex(force3[(7, "x")]),
        }
        rotated3 = solve_harmonic_h8(
            rotated_cube, young_Pa=100e9, poisson=0.3,
            density_kg_m3=7800.0, fixed_dofs=fixed3,
            frequencies_Hz=[0.0, 50.0], nodal_forces=rotated_force3,
            structural_damping=0.02)
        self.assertAlmostEqual(
            base3.total_mass_kg, rotated3.total_mass_kg, places=9)
        for first, second in zip(base3.steps, rotated3.steps):
            scale = max(first.max_amplitude_m, 1e-300)
            for node in range(len(cube.points)):
                ux = complex(first.displacements_real[node][0],
                             first.displacements_imag[node][0])
                uy = complex(first.displacements_real[node][1],
                             first.displacements_imag[node][1])
                vx = complex(second.displacements_real[node][0],
                             second.displacements_imag[node][0])
                vy = complex(second.displacements_real[node][1],
                             second.displacements_imag[node][1])
                back_x = c * vx + s * vy
                back_y = -s * vx + c * vy
                self.assertLess(abs(back_x - ux) / scale, 1e-9)
                self.assertLess(abs(back_y - uy) / scale, 1e-9)

    def test_mechanisms_raise_model_error(self):
        square = rectangle_q4(1.0, 1.0, 1, 1)
        all_y = [(node, "y") for node in range(len(square.points))]
        for fixed in (
                (), [(0, "x")], [(0, "x"), (0, "y")], all_y):
            with self.subTest(mesh="q4", fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_harmonic_q4(
                        square, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={(2, "x"): 1.0})
        all_fixed_q4 = [(node, axis)
                        for node in range(len(square.points))
                        for axis in ("x", "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_harmonic_q4(
                square, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=all_fixed_q4,
                frequencies_Hz=[0.0], nodal_forces={(2, "x"): 1.0})

        cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        for fixed3 in (
                (),
                [(0, "x"), (0, "y"), (0, "z")],
                [(node, axis)
                 for node in range(len(cube.points))
                 for axis in (0, 1)]):
            with self.subTest(mesh="h8", fixed3=fixed3):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_harmonic_h8(
                        cube, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed3,
                        frequencies_Hz=[0.0],
                        nodal_forces={(7, "x"): 1.0})
        all_fixed_h8 = [(node, axis)
                        for node in range(len(cube.points))
                        for axis in range(3)]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_harmonic_h8(
                cube, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=all_fixed_h8,
                frequencies_Hz=[0.0], nodal_forces={(7, "x"): 1.0})

    def test_degenerate_elements_raise_model_error(self):
        concave = MeshQ4(
            points=((0.0, 0.0), (2.0, 0.0), (0.5, 0.5), (2.0, 2.0)),
            cells=((0, 1, 2, 3),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_harmonic_q4(
                concave, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=[(0, "x"), (0, "y")],
                frequencies_Hz=[0.0], nodal_forces={(1, "x"): 1.0})
        cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        points = list(cube.points)
        points[0] = (2.0, 2.0, 2.0)
        inverted = MeshH8(points=tuple(points), cells=cube.cells)
        with self.assertRaisesRegex(
                ModelError, "Jacobian|degenerate|inverted|concave"):
            solve_harmonic_h8(
                inverted, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=clamp_left_h8(cube),
                frequencies_Hz=[0.0], nodal_forces={(7, "x"): 1.0})


class RefusalsAndAstra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.square = rectangle_q4(1.0, 1.0, 1, 1)
        cls.fixed2 = clamp_left_q4(cls.square)
        cls.base2 = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed2, frequencies_Hz=[0.0],
            nodal_forces={(3, "x"): 1.0})
        cls.cube = box_h8(1.0, 1.0, 1.0, 1, 1, 1)
        cls.fixed3 = clamp_left_h8(cls.cube)
        cls.base3 = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed3, frequencies_Hz=[0.0],
            nodal_forces={(7, "x"): 1.0})

    def test_invalid_parameters_and_inputs_q4(self):
        huge = 10 ** 5000
        bad_options = [
            ("fixed_dofs", "xmin"),
            ("fixed_dofs", [(0, "z")]),
            ("fixed_dofs", [(99, "x")]),
            ("fixed_dofs", [(True, "x")]),
            ("fixed_dofs", [(0, 2)]),
            ("fixed_dofs", [(0, True)]),
            ("fixed_dofs", [("bad",)]),
            ("fixed_dofs", [(0,)]),
            ("fixed_dofs", [(0, "x", 0)]),
            ("fixed_dofs", [(huge, "x")]),
            ("fixed_dofs", {(huge, "x"): 0.0}),
            ("fixed_dofs", {(0, "x"): 1e-4}),
            ("fixed_dofs", {(0, "x"): -1.0}),
            ("fixed_dofs", {(0, "x"): float("nan")}),
            ("fixed_dofs", {(0, "x"): float("inf")}),
            ("fixed_dofs", {(0, "x"): True}),
            ("fixed_dofs", {(0, "x"): False}),
            ("fixed_dofs", {(0, "x"): "0"}),
            ("fixed_dofs", {(0, "x"): b"0"}),
            ("fixed_dofs", {(0, "x"): bytearray(b"0")}),
            ("fixed_dofs", {(0, "x"): huge}),
            ("fixed_dofs", {(0, "x"): -huge}),
            ("fixed_dofs", {(0, "x"): decimal.Decimal("1e-500")}),
            ("frequencies_Hz", []),
            ("frequencies_Hz", [-1.0]),
            ("frequencies_Hz", [float("nan")]),
            ("frequencies_Hz", [float("inf")]),
            ("frequencies_Hz", [True]),
            ("frequencies_Hz", [huge]),
            ("frequencies_Hz", [-huge]),
            ("frequencies_Hz", list(range(MAX_FREQUENCIES + 1))),
            ("frequencies_Hz", None),
            ("frequencies_Hz", "100"),
            ("mass_formulation", "rowsum"),
            ("mass_formulation", None),
            ("mass_formulation", 1),
            ("mass_formulation", huge),
            ("plane_strain", 1),
            ("plane_strain", None),
            ("plane_strain", "true"),
            ("plane_strain", huge),
            ("thickness_m", 0.0),
            ("thickness_m", -0.1),
            ("thickness_m", float("nan")),
            ("thickness_m", False),
            ("thickness_m", huge),
            ("rayleigh_alpha", -1.0),
            ("rayleigh_alpha", float("nan")),
            ("rayleigh_alpha", float("inf")),
            ("rayleigh_alpha", True),
            ("rayleigh_alpha", huge),
            ("rayleigh_beta", -1e-9),
            ("rayleigh_beta", float("nan")),
            ("rayleigh_beta", huge),
            ("structural_damping", -1.0),
            ("structural_damping", float("nan")),
            ("structural_damping", huge),
            ("young_Pa", 0.0),
            ("young_Pa", -1.0),
            ("young_Pa", float("nan")),
            ("young_Pa", float("inf")),
            ("young_Pa", True),
            ("young_Pa", "1"),
            ("young_Pa", huge),
            ("poisson", -1.0),
            ("poisson", float("nan")),
            ("poisson", False),
            ("poisson", huge),
            ("density_kg_m3", 0.0),
            ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")),
            ("density_kg_m3", True),
            ("density_kg_m3", huge),
            ("nodal_forces", None),
            ("nodal_forces", []),
            ("nodal_forces", {"x": 1.0}),
            ("nodal_forces", {(99, "x"): 1.0}),
            ("nodal_forces", {(0, "z"): 1.0}),
            ("nodal_forces", {(0, True): 1.0}),
            ("nodal_forces", {(True, "x"): 1.0}),
            ("nodal_forces", {(huge, "x"): 1.0}),
            ("nodal_forces", {(3, "x"): float("nan")}),
            ("nodal_forces", {(3, "x"): float("inf")}),
            ("nodal_forces", {(3, "x"): True}),
            ("nodal_forces", {(3, "x"): False}),
            ("nodal_forces", {(3, "x"): "1"}),
            ("nodal_forces", {(3, "x"): b"1"}),
            ("nodal_forces", {(3, "x"): huge}),
            ("nodal_forces", {(3, "x"): -huge}),
            ("nodal_forces", {(3, "x"): complex(float("nan"), 0.0)}),
            ("nodal_forces", {(3, "x"): complex(0.0, float("inf"))}),
        ]
        for name, value in bad_options:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(self.base2)
                options[name] = value
                with self.assertRaises(ModelError) as caught:
                    solve_harmonic_q4(self.square, **options)
                self.assertLess(len(str(caught.exception)), 300)
        for bad_mesh in (
                catory.box(1, 1, 1, 1, 1, 1), "mesh", None):
            with self.assertRaises(ModelError):
                solve_harmonic_q4(bad_mesh, **self.base2)
        empty = MeshQ4(points=self.square.points, cells=())
        with self.assertRaisesRegex(ModelError, "element"):
            solve_harmonic_q4(empty, **self.base2)
        duplicate = MeshQ4(
            points=self.square.points, cells=((0, 1, 2, 2),))
        with self.assertRaisesRegex(ModelError, "duplicate"):
            solve_harmonic_q4(duplicate, **self.base2)
        # A homogeneous zero mapping and Decimal zero are accepted.
        accepted = solve_harmonic_q4(
            self.square, **dict(
                self.base2,
                fixed_dofs={
                    (0, "x"): 0.0, (0, "y"): -0.0,
                    (1, "x"): 0, (1, "y"): decimal.Decimal("0")}))
        self.assertEqual(
            accepted.steps[0].displacements_real[0], (0.0, 0.0))
        # A non-zero force only on fixed DOFs is refused.
        with self.assertRaises(ModelError):
            solve_harmonic_q4(
                self.square, **dict(
                    self.base2, nodal_forces={(0, "x"): 1.0}))
        with self.assertRaises(ModelError):
            solve_harmonic_q4(
                self.square, **dict(self.base2, nodal_forces={}))

    def test_invalid_parameters_and_inputs_h8(self):
        huge = 10 ** 5000
        bad_options = [
            ("fixed_dofs", "xmin"),
            ("fixed_dofs", [(0, "w")]),
            ("fixed_dofs", [(99, "x")]),
            ("fixed_dofs", [(True, "x")]),
            ("fixed_dofs", [(0, 3)]),
            ("fixed_dofs", [(0, True)]),
            ("fixed_dofs", [("bad",)]),
            ("fixed_dofs", [(0,)]),
            ("fixed_dofs", [(huge, "x")]),
            ("fixed_dofs", {(0, "x"): 1e-4}),
            ("fixed_dofs", {(0, "x"): decimal.Decimal("1e-500")}),
            ("fixed_dofs", {(0, "x"): True}),
            ("fixed_dofs", {(0, "x"): "0"}),
            ("fixed_dofs", {(0, "x"): huge}),
            ("frequencies_Hz", []),
            ("frequencies_Hz", [-1.0]),
            ("frequencies_Hz", [float("nan")]),
            ("frequencies_Hz", [float("inf")]),
            ("frequencies_Hz", [True]),
            ("frequencies_Hz", [huge]),
            ("frequencies_Hz", list(range(MAX_FREQUENCIES + 1))),
            ("frequencies_Hz", None),
            ("mass_formulation", "rowsum"),
            ("mass_formulation", None),
            ("rayleigh_alpha", -1.0),
            ("rayleigh_alpha", float("nan")),
            ("rayleigh_alpha", huge),
            ("rayleigh_beta", -huge),
            ("rayleigh_beta", float("inf")),
            ("structural_damping", -1e-12),
            ("structural_damping", float("nan")),
            ("structural_damping", huge),
            ("young_Pa", 0.0),
            ("young_Pa", -1.0),
            ("young_Pa", float("nan")),
            ("young_Pa", float("inf")),
            ("young_Pa", True),
            ("young_Pa", huge),
            ("poisson", -1.0),
            ("poisson", 0.5),
            ("poisson", 1.0),
            ("poisson", float("nan")),
            ("poisson", False),
            ("poisson", huge),
            ("density_kg_m3", 0.0),
            ("density_kg_m3", -3.0),
            ("density_kg_m3", float("inf")),
            ("density_kg_m3", huge),
            ("nodal_forces", None),
            ("nodal_forces", []),
            ("nodal_forces", {"x": 1.0}),
            ("nodal_forces", {(99, "x"): 1.0}),
            ("nodal_forces", {(0, "w"): 1.0}),
            ("nodal_forces", {(0, True): 1.0}),
            ("nodal_forces", {(True, "x"): 1.0}),
            ("nodal_forces", {(7, "x"): float("nan")}),
            ("nodal_forces", {(7, "x"): float("inf")}),
            ("nodal_forces", {(7, "x"): True}),
            ("nodal_forces", {(7, "x"): "1"}),
            ("nodal_forces", {(7, "x"): huge}),
            ("nodal_forces", {(7, "x"): complex(float("nan"), 0.0)}),
            ("nodal_forces", {(7, "x"): complex(0.0, float("inf"))}),
        ]
        for name, value in bad_options:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(self.base3)
                options[name] = value
                with self.assertRaises(ModelError) as caught:
                    solve_harmonic_h8(self.cube, **options)
                self.assertLess(len(str(caught.exception)), 300)
        for bad_mesh in (
                catory.rectangle(1.0, 1.0, 2, 1), "mesh", None):
            with self.assertRaises(ModelError):
                solve_harmonic_h8(bad_mesh, **self.base3)
        empty = MeshH8(points=self.cube.points, cells=())
        with self.assertRaisesRegex(ModelError, "element"):
            solve_harmonic_h8(empty, **self.base3)
        duplicate = MeshH8(
            points=self.cube.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 6),))
        with self.assertRaisesRegex(ModelError, "duplicate"):
            solve_harmonic_h8(duplicate, **self.base3)
        with self.assertRaisesRegex(ModelError, "singular limits"):
            solve_harmonic_h8(
                self.cube, **dict(
                    self.base3, poisson=math.nextafter(0.5, 0.0)))
        accepted = solve_harmonic_h8(
            self.cube, **dict(
                self.base3,
                fixed_dofs={
                    (node, axis): decimal.Decimal("0")
                    for node, axis in self.fixed3}))
        self.assertEqual(
            accepted.steps[0].displacements_real[0], (0.0, 0.0, 0.0))

    def test_poisson_limits_by_q4_formulation(self):
        for plane_strain, bad in (
                (True, math.nextafter(0.5, 0.0)),
                (True, math.nextafter(-1.0, 0.0)),
                (False, math.nextafter(1.0, 0.0)),
                (False, math.nextafter(-1.0, 0.0))):
            with self.subTest(plane_strain=plane_strain, nu=bad):
                with self.assertRaisesRegex(ModelError, "singular limits"):
                    solve_harmonic_q4(
                        self.square, **dict(
                            self.base2, poisson=bad,
                            plane_strain=plane_strain))
        accepted = solve_harmonic_q4(
            self.square, **dict(
                self.base2, poisson=0.49, plane_strain=False))
        self.assertEqual(accepted.dim, 2)

    def test_dense_dof_limit_and_frequency_cap(self):
        self.assertEqual(DENSE_DOF_LIMIT, 120)
        self.assertEqual(MAX_FREQUENCIES, 500)
        big_q4 = rectangle_q4(1.0, 1.0, 6, 10)
        with self.assertRaisesRegex(ModelError, "120"):
            solve_harmonic_q4(
                big_q4, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0], nodal_forces={(1, "x"): 1.0})
        big_h8 = box_h8(1.0, 1.0, 1.0, 3, 3, 3)
        with self.assertRaisesRegex(ModelError, "120"):
            solve_harmonic_h8(
                big_h8, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0], nodal_forces={(1, "x"): 1.0})

        mesh, fixed, free = single_dof_q4()
        result = solve_harmonic_q4(
            mesh, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
            fixed_dofs=fixed, frequencies_Hz=[0.0] * MAX_FREQUENCIES,
            nodal_forces={free: 1.0})
        self.assertEqual(len(result.steps), MAX_FREQUENCIES)
        for step in result.steps:
            self.assertEqual(step.relative_residual, 0.0)
        with self.assertRaisesRegex(ModelError, "500"):
            solve_harmonic_q4(
                mesh, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
                fixed_dofs=fixed,
                frequencies_Hz=[0.0] * (MAX_FREQUENCIES + 1),
                nodal_forces={free: 1.0})

        mesh3, fixed3, free3 = single_dof_h8()
        result3 = solve_harmonic_h8(
            mesh3, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
            fixed_dofs=fixed3, frequencies_Hz=[0.0] * MAX_FREQUENCIES,
            nodal_forces={free3: 1.0})
        self.assertEqual(len(result3.steps), MAX_FREQUENCIES)
        for step in result3.steps:
            self.assertEqual(step.relative_residual, 0.0)
        with self.assertRaisesRegex(ModelError, "500"):
            solve_harmonic_h8(
                mesh3, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
                fixed_dofs=fixed3,
                frequencies_Hz=[0.0] * (MAX_FREQUENCIES + 1),
                nodal_forces={free3: 1.0})

    def test_astra_tiny_load_and_subnormal_solution(self):
        # Tiny load is refused even when the solution would be representable.
        mesh2, fixed2, free2 = single_dof_q4()
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                mesh2, young_Pa=1e-6, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed2, frequencies_Hz=[0.0],
                nodal_forces={free2: 1e-310})
        mesh3, fixed3, free3 = single_dof_h8()
        with self.assertRaises(SolveFailed):
            solve_harmonic_h8(
                mesh3, young_Pa=1e-6, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed3, frequencies_Hz=[0.0],
                nodal_forces={free3: 1e-310})

        # Subnormal rescaled solution (3e-308 / 1e16 -> ~1e-324) refused.
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                mesh2, young_Pa=1e16, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed2, frequencies_Hz=[0.0],
                nodal_forces={free2: 3e-308})
        with self.assertRaises(SolveFailed):
            solve_harmonic_h8(
                mesh3, young_Pa=1e16, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed3, frequencies_Hz=[0.0],
                nodal_forces={free3: 3e-308})

    def test_astra_mixed_scale_forces(self):
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                self.square, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=self.fixed2,
                frequencies_Hz=[0.0],
                nodal_forces={(3, "x"): 1e-170, (3, "y"): 1e170})
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                self.square, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=self.fixed2,
                frequencies_Hz=[0.0],
                nodal_forces={(3, "x"): complex(1e170, 1e-170)})
        with self.assertRaises(SolveFailed):
            solve_harmonic_h8(
                self.cube, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=self.fixed3,
                frequencies_Hz=[0.0],
                nodal_forces={(7, "x"): 1e-170, (7, "y"): 1e170})
        with self.assertRaises(SolveFailed):
            solve_harmonic_h8(
                self.cube, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=self.fixed3,
                frequencies_Hz=[0.0],
                nodal_forces={(7, "x"): complex(1e170, 1e-170)})

    def test_astra_omega_squared_underflow(self):
        tiny_frequency = 1e-170 / math.tau
        omega = math.tau * tiny_frequency
        for label, solver, mesh, fixed, free, young, density, depth, kwargs in (
                ("q4", solve_harmonic_q4, *single_dof_q4(), 1e-100,
                 1.2e302, "2d", dict(thickness_m=1.0)),
                ("h8", solve_harmonic_h8, *single_dof_h8(), 1e-100,
                 1.2e302, "3d", {})):
            with self.subTest(dimension=label):
                result = solver(
                    mesh, young_Pa=young, poisson=0.3,
                    density_kg_m3=density, fixed_dofs=fixed,
                    frequencies_Hz=[tiny_frequency],
                    nodal_forces={free: 1.0},
                    mass_formulation="lumped", **kwargs)
                mass = result.total_mass_kg / len(mesh.points)
                w2m = w2_times_m(omega, mass)
                expected = -1.0 / w2m
                actual = result.steps[0].displacements_real[free[0]][0]
                self.assertTrue(
                    math.isclose(actual, expected, rel_tol=1e-9),
                    f"{actual} != {expected}")
                self.assertLessEqual(
                    result.steps[0].relative_residual, 1e-10)

    def test_astra_rayleigh_omega_alpha_underflow(self):
        tiny_frequency = 1e-170 / math.tau
        omega = math.tau * tiny_frequency
        for label, solver, mesh, fixed, free, density, kwargs in (
                ("q4", solve_harmonic_q4, *single_dof_q4(),
                 4e300, dict(thickness_m=1.0)),
                ("h8", solve_harmonic_h8, *single_dof_h8(),
                 8e300, {})):
            with self.subTest(dimension=label):
                result = solver(
                    mesh, young_Pa=1e-100, poisson=0.3,
                    density_kg_m3=density, fixed_dofs=fixed,
                    frequencies_Hz=[tiny_frequency],
                    nodal_forces={free: 1.0},
                    mass_formulation="lumped",
                    rayleigh_alpha=1e-170, **kwargs)
                mass = result.total_mass_kg / len(mesh.points)
                w2m = w2_times_m(omega, mass)
                expected = -1.0 / (2.0 * w2m)
                step = result.steps[0]
                actual_real = step.displacements_real[free[0]][0]
                actual_imag = step.displacements_imag[free[0]][0]
                self.assertTrue(
                    math.isclose(actual_real, expected, rel_tol=1e-9),
                    f"real {actual_real} != {expected}")
                self.assertTrue(
                    math.isclose(actual_imag, expected, rel_tol=1e-9),
                    f"imag {actual_imag} != {expected}")
                self.assertLessEqual(step.relative_residual, 1e-10)

    def test_astra_complex_overflow(self):
        mesh2, fixed2, free2 = single_dof_q4()
        mesh3, fixed3, free3 = single_dof_h8()
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                mesh2, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed2, frequencies_Hz=[0.0],
                nodal_forces={free2: complex(1.5e308, 1.5e308)})
        with self.assertRaises(SolveFailed):
            solve_harmonic_h8(
                mesh3, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed3, frequencies_Hz=[0.0],
                nodal_forces={free3: complex(1.5e308, 1.5e308)})
        with self.assertRaises(SolveFailed):
            _cabs(complex(1.5e308, 1.5e308), 0.0)
        # A finite dynamic matrix with structural damping whose complex
        # modulus overflows must raise SolveFailed as well.
        with self.assertRaises(SolveFailed):
            solve_harmonic_q4(
                self.square, young_Pa=1.7e308, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=[(0, "x"), (0, "y"),
                                               (2, "x"), (2, "y")],
                frequencies_Hz=[1.0],
                nodal_forces={(3, "x"): 1.0},
                structural_damping=2.0)

    def test_astra_subnormal_offdiagonal_matrices(self):
        for label, K, M in (
                ("K", [[1.0, 1e-310], [1e-310, 1.0]],
                 [[1.0, 0.0], [0.0, 1.0]]),
                ("M", [[1.0, 0.0], [0.0, 1.0]],
                 [[1.0, 1e-310], [1e-310, 1.0]])):
            with self.subTest(matrix=label):
                with self.assertRaisesRegex(
                        SolveFailed, "subnormal"):
                    _prepare_matrices(K, M)

        # Solver-level subnormal mass: two disconnected elements of vastly
        # different size but with each element mass above the floor.
        big = 1e150
        small = 1e-150
        square_points = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        points = tuple((x * big, y * big) for x, y in square_points)
        points += tuple((x * small, y * small) for x, y in square_points)
        mesh2 = MeshQ4(points=points, cells=((0, 1, 2, 3), (4, 5, 6, 7)))
        fixed2 = [(0, "x"), (0, "y"), (3, "x"), (3, "y"),
                  (4, "x"), (4, "y"), (7, "x"), (7, "y")]
        with self.assertRaisesRegex(SolveFailed, "subnormal"):
            solve_harmonic_q4(
                mesh2, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed2, frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1.0})

        big3 = 1e102
        small3 = 1e-100
        basis = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                 (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
                 (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
                 (1.0, 1.0, 1.0), (0.0, 1.0, 1.0))
        points3 = tuple(tuple(v * big3 for v in p) for p in basis)
        points3 += tuple(tuple(v * small3 for v in p) for p in basis)
        cells3 = (tuple(range(8)), tuple(range(8, 16)))
        mesh3 = MeshH8(points=points3, cells=cells3)
        fixed3 = [
            (node, axis)
            for base in (0, 8)
            for node in (base, base + 1, base + 2, base + 4)
            for axis in range(3)
        ]
        with self.assertRaisesRegex(SolveFailed, "subnormal"):
            solve_harmonic_h8(
                mesh3, young_Pa=1.0, poisson=0.3, density_kg_m3=1.0,
                fixed_dofs=fixed3, frequencies_Hz=[0.0],
                nodal_forces={(3, "x"): 1.0}, mass_formulation="lumped")

    def test_astra_decimal_and_huge_int_inputs(self):
        huge = 10 ** 5000
        for solver, mesh, base in (
                (solve_harmonic_q4, self.square, self.base2),
                (solve_harmonic_h8, self.cube, self.base3)):
            with self.subTest(solver=solver.__name__):
                for bad_fixed in (
                        {(0, "x"): decimal.Decimal("1e-500")},
                        {(0, "x"): huge},
                        [(huge, "x")]):
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **dict(base, fixed_dofs=bad_fixed))
                    self.assertLess(len(str(caught.exception)), 300)
                for key in ("young_Pa", "poisson", "density_kg_m3"):
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **dict(base, **{key: huge}))
                    self.assertLess(len(str(caught.exception)), 300)

    def test_strict_json_and_counter_caps(self):
        result2 = solve_harmonic_q4(
            self.square, **dict(
                self.base2, frequencies_Hz=[0.0],
                nodal_forces={(3, "x"): complex(1.0, 2.0)},
                structural_damping=0.02))
        result3 = solve_harmonic_h8(
            self.cube, **dict(
                self.base3, frequencies_Hz=[0.0]))
        for result, width in ((result2, 2), (result3, 3)):
            payload = result.to_dict()
            text = json.dumps(payload, allow_nan=False)
            decoded = json.loads(text)
            self.assertEqual(
                set(decoded),
                {"dim", "steps", "n_nodes", "n_elements", "n_free_dofs",
                 "mass_formulation", "rayleigh_alpha", "rayleigh_beta",
                 "structural_damping", "total_mass_kg"})
            step_payload = decoded["steps"][0]
            self.assertEqual(
                set(step_payload),
                {"frequency_Hz", "omega_rad_s", "displacements_real",
                 "displacements_imag", "amplitudes_m",
                 "max_amplitude_m", "relative_residual"})
            self.assertEqual(len(step_payload["displacements_real"][0]),
                             width)
            self.assertEqual(
                len(decoded["steps"][0]["amplitudes_m"]),
                result.n_nodes)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result2.dim = 3
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result2.steps[0].frequency_Hz = 1.0

        huge = 10 ** 5000
        for result in (result2, result3):
            for name in ("n_nodes", "n_elements", "n_free_dofs", "dim"):
                with self.subTest(result=result.dim, name=name):
                    with self.assertRaises(ModelError) as caught:
                        dataclasses.replace(
                            result, **{name: huge}).to_dict()
                    self.assertLess(len(str(caught.exception)), 300)
            for name in ("frequency_Hz", "omega_rad_s", "max_amplitude_m",
                         "relative_residual"):
                with self.subTest(result=result.dim, step=name):
                    with self.assertRaises(ModelError) as caught:
                        dataclasses.replace(
                            result.steps[0], **{name: huge}).to_dict()
                    self.assertLess(len(str(caught.exception)), 300)
            for bad in (True, False, float("nan"), float("inf"), -1.0):
                with self.subTest(result=result.dim, bad=bad):
                    with self.assertRaises(ModelError):
                        dataclasses.replace(
                            result.steps[0],
                            frequency_Hz=bad).to_dict()
            with self.assertRaises(ModelError):
                dataclasses.replace(result, n_nodes=True).to_dict()
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result, rayleigh_alpha=float("nan")).to_dict()
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result, total_mass_kg=float("inf")).to_dict()
            with self.assertRaises(ModelError):
                dataclasses.replace(result, steps=()).to_dict()
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result,
                    steps=result.steps * (MAX_FREQUENCIES + 1)).to_dict()
            corrupted_step = dataclasses.replace(
                result.steps[0],
                displacements_real=((True, 0.0),))
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result, steps=(corrupted_step,)).to_dict()
            widened = dataclasses.replace(
                result.steps[0],
                displacements_real=((1.0, 2.0, 3.0),))
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result, steps=(widened,)).to_dict()

    def test_exports_and_aliases(self):
        self.assertIs(catory.Q4H8HarmonicResult, Q4H8HarmonicResult)
        self.assertIs(catory.Q4H8HarmonicStep, Q4H8HarmonicStep)
        self.assertIs(catory.solve_harmonic_q4, solve_harmonic_q4)
        self.assertIs(catory.solve_harmonic_h8, solve_harmonic_h8)

    def test_astra_damping_component_underflow_after_normalisation(self):
        # Rayleigh beta and Rayleigh alpha whose imaginary part underflows
        # relative to scale must raise SolveFailed instead of dropping to 0.
        for fixture, solve, young in (
                (single_dof_q4, solve_harmonic_q4, 2e40),
                (single_dof_h8, solve_harmonic_h8, 4.5e40)):
            with self.subTest(case="rayleigh_beta", solve=solve.__name__):
                mesh, fixed, free = fixture()
                with self.assertRaises(SolveFailed):
                    solve(
                        mesh, young_Pa=young, poisson=0.0,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[1e-170 / math.tau],
                        nodal_forces={free: 1e308},
                        rayleigh_beta=1e-170)
        for fixture, solve, young, rho in (
                (single_dof_q4, solve_harmonic_q4, 2e285, 9e300),
                (single_dof_h8, solve_harmonic_h8, 4.5e285, 27e300)):
            with self.subTest(case="rayleigh_alpha", solve=solve.__name__):
                mesh, fixed, free = fixture()
                with self.assertRaises(SolveFailed):
                    solve(
                        mesh, young_Pa=young, poisson=0.0,
                        density_kg_m3=rho, fixed_dofs=fixed,
                        frequencies_Hz=[1e-170 / math.tau],
                        nodal_forces={free: 1e308},
                        rayleigh_alpha=1e-170)


if __name__ == "__main__":
    unittest.main()
