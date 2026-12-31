"""Quadratic T6/Q8/T10 harmonic FRF: static limits, resonances, Astra."""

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
from catory.harmonic import HarmonicResult, HarmonicStep  # noqa: E402
from catory.harmonic_quadratic import (MAX_FREE_DOFS, MAX_FREQUENCIES,  # noqa: E402
                                       Q8HarmonicResult, Q8HarmonicStep,
                                       T10HarmonicResult, T10HarmonicStep,
                                       T6HarmonicResult, T6HarmonicStep,
                                       _cabs, _prepare_matrices,
                                       solve_harmonic_q8,
                                       solve_harmonic_t10,
                                       solve_harmonic_t6)
from catory.q4 import rectangle_q4  # noqa: E402
from catory.q8 import MeshQ8  # noqa: E402
from catory.t6 import MeshT6, t3_to_t6  # noqa: E402


def t6_mesh(length=1.0, height=0.5, nx=2, ny=1):
    return t3_to_t6(catory.rectangle(length, height, nx, ny))


def q8_mesh(length=1.0, height=0.5, nx=2, ny=1):
    return catory.q4_to_q8(rectangle_q4(length, height, nx, ny))


def unit_t10(scale=1.0):
    t4 = catory.Mesh(
        points=((0.0, 0.0, 0.0), (scale, 0.0, 0.0),
                (0.0, scale, 0.0), (0.0, 0.0, scale)),
        cells=((0, 1, 2, 3),))
    return catory.t4_to_t10(t4)


def clamp_left(mesh, dim):
    return [(node, axis)
            for node, point in enumerate(mesh.points)
            if abs(point[0]) <= 1e-15
            for axis in range(dim)]


def bar_fixed(mesh, dim):
    fixed = []
    for node, point in enumerate(mesh.points):
        for axis in range(1, dim):
            fixed.append((node, axis))
        if abs(point[0]) <= 1e-15:
            fixed.append((node, 0))
    return fixed


def tip_nodes(mesh, coordinate=1.0):
    return [node for node, point in enumerate(mesh.points)
            if abs(point[0] - coordinate) <= 1e-12]


def first_tip(mesh, coordinate=1.0):
    return tip_nodes(mesh, coordinate)[0]


def single_dof_t6():
    mesh = MeshT6(
        points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
        cells=((0, 1, 2, 3, 4, 5),))
    free = (1, "x")
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in ("x", "y") if (node, axis) != free]
    return mesh, fixed, free


def single_dof_q8():
    mesh = q8_mesh(1.0, 1.0, 1, 1)
    free = (2, "x")
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in ("x", "y") if (node, axis) != free]
    return mesh, fixed, free


def single_dof_t10():
    mesh = unit_t10()
    free = (1, "x")
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in ("x", "y", "z") if (node, axis) != free]
    return mesh, fixed, free


def two_free_dofs(mesh, free_node, dim):
    axes = ("x", "y", "z")[:dim]
    free = [(free_node, axis) for axis in axes[:2]]
    fixed = [(node, axis)
             for node in range(len(mesh.points))
             for axis in axes if (node, axis) not in free]
    return fixed, free


class StaticLimit(unittest.TestCase):
    def test_t6_static_limit_plane_stress_and_plane_strain(self):
        mesh = t6_mesh(1.0, 0.5, 2, 1)
        fixed = clamp_left(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, axis): value
                 for node in tips
                 for axis, value in (
                     ("x", complex(2.0, -0.75)),
                     ("y", complex(-0.5, 1.25)))}
        real_force = {key: value.real for key, value in force.items()}
        imag_force = {key: value.imag for key, value in force.items()}
        E, nu, rho, thickness = 120e9, 0.27, 3000.0, 0.01
        for plane_stress in (True, False):
            with self.subTest(plane_stress=plane_stress):
                plane_strain = not plane_stress
                static_real = catory.solve_t6(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=real_force)
                static_imag = catory.solve_t6(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=imag_force)
                result = solve_harmonic_t6(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_stress=plane_stress, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertIsInstance(result, T6HarmonicResult)
                self.assertIsInstance(result, HarmonicResult)
                self.assertIsInstance(result.steps[0], T6HarmonicStep)
                self.assertIsInstance(result.steps[0], HarmonicStep)
                self.assertEqual(result.dim, 2)
                self.assertEqual(result.n_nodes, len(mesh.points))
                self.assertEqual(result.n_elements, len(mesh.cells))
                self.assertEqual(result.mass_formulation, "consistent")
                self.assertEqual(result.rayleigh_alpha, 0.3)
                self.assertEqual(result.rayleigh_beta, 1e-4)
                self.assertEqual(result.structural_damping, 0.05)
                self.assertAlmostEqual(
                    result.total_mass_kg, rho * thickness * 0.5, places=10)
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
                real_only = solve_harmonic_t6(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_stress=plane_stress, fixed_dofs=fixed,
                    nodal_forces=real_force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertTrue(all(
                    value == 0.0
                    for row in real_only.steps[0].displacements_imag
                    for value in row))

    def test_q8_static_limit_plane_stress_and_plane_strain(self):
        mesh = q8_mesh(1.0, 0.5, 2, 1)
        fixed = clamp_left(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, axis): value
                 for node in tips
                 for axis, value in (
                     ("x", complex(2.0, -0.75)),
                     ("y", complex(-0.5, 1.25)))}
        real_force = {key: value.real for key, value in force.items()}
        imag_force = {key: value.imag for key, value in force.items()}
        E, nu, rho, thickness = 120e9, 0.27, 3000.0, 0.01
        for plane_stress in (True, False):
            with self.subTest(plane_stress=plane_stress):
                plane_strain = not plane_stress
                static_real = catory.solve_q8(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=real_force)
                static_imag = catory.solve_q8(
                    mesh, young_Pa=E, poisson=nu, thickness_m=thickness,
                    plane_strain=plane_strain, fixed_dofs=fixed,
                    nodal_forces=imag_force)
                result = solve_harmonic_q8(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_stress=plane_stress, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertIsInstance(result, Q8HarmonicResult)
                self.assertIsInstance(result, HarmonicResult)
                self.assertIsInstance(result.steps[0], Q8HarmonicStep)
                self.assertIsInstance(result.steps[0], HarmonicStep)
                self.assertEqual(result.dim, 2)
                self.assertEqual(result.n_nodes, len(mesh.points))
                self.assertEqual(result.n_elements, len(mesh.cells))
                self.assertEqual(result.mass_formulation, "consistent")
                self.assertAlmostEqual(
                    result.total_mass_kg, rho * thickness * 0.5, places=10)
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
                real_only = solve_harmonic_q8(
                    mesh, young_Pa=E, poisson=nu,
                    density_kg_m3=rho, thickness_m=thickness,
                    plane_stress=plane_stress, fixed_dofs=fixed,
                    nodal_forces=real_force, frequencies_Hz=[0.0],
                    rayleigh_alpha=0.3, rayleigh_beta=1e-4,
                    structural_damping=0.05)
                self.assertTrue(all(
                    value == 0.0
                    for row in real_only.steps[0].displacements_imag
                    for value in row))

    def test_t10_static_limit_real_and_complex(self):
        mesh = unit_t10()
        fixed = clamp_left(mesh, 3)
        force = {(1, axis): value
                 for axis, value in (
                     ("x", complex(1.5, 0.25)),
                     ("y", 1.0),
                     ("z", complex(0.0, -0.5)))}
        real_force = {key: complex(value).real
                      for key, value in force.items()}
        imag_force = {key: complex(value).imag
                      for key, value in force.items()}
        E, nu, rho = 120e9, 0.27, 3000.0
        static_real = catory.solve_t10(
            mesh, young_Pa=E, poisson=nu, fixed_dofs=fixed,
            nodal_forces=real_force)
        static_imag = catory.solve_t10(
            mesh, young_Pa=E, poisson=nu, fixed_dofs=fixed,
            nodal_forces=imag_force)
        result = solve_harmonic_t10(
            mesh, young_Pa=E, poisson=nu, density_kg_m3=rho,
            fixed_dofs=fixed, nodal_forces=force, frequencies_Hz=[0.0],
            rayleigh_alpha=0.2, rayleigh_beta=2e-4,
            structural_damping=0.03)
        self.assertIsInstance(result, T10HarmonicResult)
        self.assertIsInstance(result, HarmonicResult)
        self.assertIsInstance(result.steps[0], T10HarmonicStep)
        self.assertIsInstance(result.steps[0], HarmonicStep)
        self.assertEqual(result.dim, 3)
        self.assertEqual(result.n_nodes, len(mesh.points))
        self.assertEqual(result.n_elements, len(mesh.cells))
        self.assertAlmostEqual(
            result.total_mass_kg, rho / 6.0, places=9)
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
        real_only = solve_harmonic_t10(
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

    def test_t6_resonance_peak_phase_consistent_lumped_rayleigh_eta(self):
        mesh = t6_mesh(1.0, 0.05, 4, 1)
        fixed = bar_fixed(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        E, rho = 210e9, 7850.0
        damping_cases = (
            dict(rayleigh_alpha=0.3, rayleigh_beta=1e-5),
            dict(structural_damping=0.05),
        )
        for formulation in ("consistent", "lumped"):
            modal = catory.solve_modal_t6(
                mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
                thickness_m=1.0, fixed_dofs=fixed, n_modes=1,
                mass_formulation=formulation)
            f1 = modal.modes[0].frequency_Hz
            for damping in damping_cases:
                with self.subTest(formulation=formulation, **damping):
                    result = solve_harmonic_t6(
                        mesh, young_Pa=E, poisson=0.0,
                        density_kg_m3=rho, thickness_m=1.0,
                        fixed_dofs=fixed, nodal_forces=force,
                        frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                        mass_formulation=formulation, **damping)
                    self.assertEqual(result.mass_formulation, formulation)
                    self._check_resonance(result, tips[0], 0)

    def test_q8_resonance_peak_phase_consistent_lumped_rayleigh_eta(self):
        mesh = q8_mesh(1.0, 0.05, 4, 1)
        fixed = bar_fixed(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        E, rho = 210e9, 7850.0
        damping_cases = (
            dict(rayleigh_alpha=0.3, rayleigh_beta=1e-5),
            dict(structural_damping=0.05),
        )
        for formulation in ("consistent", "lumped"):
            modal = catory.solve_modal_q8(
                mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
                thickness_m=1.0, fixed_dofs=fixed, n_modes=1,
                mass_formulation=formulation)
            f1 = modal.modes[0].frequency_Hz
            for damping in damping_cases:
                with self.subTest(formulation=formulation, **damping):
                    result = solve_harmonic_q8(
                        mesh, young_Pa=E, poisson=0.0,
                        density_kg_m3=rho, thickness_m=1.0,
                        fixed_dofs=fixed, nodal_forces=force,
                        frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                        mass_formulation=formulation, **damping)
                    self.assertEqual(result.mass_formulation, formulation)
                    self._check_resonance(result, tips[0], 0)

    def test_t10_resonance_peak_phase_consistent_lumped_rayleigh_eta(self):
        mesh = unit_t10()
        fixed = bar_fixed(mesh, 3)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        E, rho = 210e9, 7850.0
        damping_cases = (
            dict(rayleigh_alpha=0.3, rayleigh_beta=1e-5),
            dict(structural_damping=0.05),
        )
        for formulation in ("consistent", "lumped"):
            modal = catory.solve_modal_t10(
                mesh, young_Pa=E, poisson=0.0, density_kg_m3=rho,
                fixed_dofs=fixed, n_modes=1,
                mass_formulation=formulation)
            f1 = modal.modes[0].frequency_Hz
            for damping in damping_cases:
                with self.subTest(formulation=formulation, **damping):
                    result = solve_harmonic_t10(
                        mesh, young_Pa=E, poisson=0.0,
                        density_kg_m3=rho, fixed_dofs=fixed,
                        nodal_forces=force,
                        frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                        mass_formulation=formulation, **damping)
                    self.assertEqual(result.mass_formulation, formulation)
                    self._check_resonance(result, tips[0], 0)

    def test_complex_forces_and_rayleigh_plus_structural_damping(self):
        fixtures = (
            ("t6", t6_mesh(1.0, 1.0, 1, 1), clamp_left(
                t6_mesh(1.0, 1.0, 1, 1), 2), 2, solve_harmonic_t6),
            ("q8", q8_mesh(1.0, 1.0, 1, 1), clamp_left(
                q8_mesh(1.0, 1.0, 1, 1), 2), 2, solve_harmonic_q8),
            ("t10", unit_t10(), clamp_left(unit_t10(), 3), 3,
             solve_harmonic_t10),
        )
        damping = dict(rayleigh_alpha=0.4, rayleigh_beta=2e-5,
                       structural_damping=0.03)
        frequencies = [0.0, 50.0, 120.0]
        for label, mesh, fixed, dim, solve in fixtures:
            with self.subTest(element=label):
                if dim == 3:
                    node = 1
                    axes = ("x", "y", "z")
                    real_force = {(node, "x"): 2.0, (node, "y"): -0.5}
                    imag_force = {(node, "x"): -0.75,
                                  (node, "y"): 1.25,
                                  (node, "z"): 0.4}
                else:
                    node = first_tip(mesh)
                    axes = ("x", "y")
                    real_force = {(node, "x"): 2.0, (node, "y"): -0.5}
                    imag_force = {(node, "x"): -0.75,
                                  (node, "y"): 1.25}
                combined_force = {}
                for axis in axes:
                    combined_force[(node, axis)] = complex(
                        real_force.get((node, axis), 0.0),
                        imag_force.get((node, axis), 0.0))
                combined = solve(
                    mesh, young_Pa=120e9, poisson=0.27,
                    density_kg_m3=3000.0, fixed_dofs=fixed,
                    nodal_forces=combined_force,
                    frequencies_Hz=frequencies, **damping)
                real_part = solve(
                    mesh, young_Pa=120e9, poisson=0.27,
                    density_kg_m3=3000.0, fixed_dofs=fixed,
                    nodal_forces=real_force,
                    frequencies_Hz=frequencies, **damping)
                imag_part = solve(
                    mesh, young_Pa=120e9, poisson=0.27,
                    density_kg_m3=3000.0, fixed_dofs=fixed,
                    nodal_forces=imag_force,
                    frequencies_Hz=frequencies, **damping)
                undamped = solve(
                    mesh, young_Pa=120e9, poisson=0.27,
                    density_kg_m3=3000.0, fixed_dofs=fixed,
                    nodal_forces=real_force,
                    frequencies_Hz=frequencies)
                for step, s_re, s_im, s_undamped in zip(
                        combined.steps, real_part.steps,
                        imag_part.steps, undamped.steps):
                    self.assertLess(step.relative_residual, 1e-10)
                    scale = max(step.max_amplitude_m, 1e-300)
                    for node_index in range(len(mesh.points)):
                        for axis_index in range(dim):
                            actual = complex(
                                step.displacements_real[node_index][axis_index],
                                step.displacements_imag[node_index][axis_index])
                            expected = complex(
                                s_re.displacements_real[node_index][axis_index],
                                s_re.displacements_imag[node_index][axis_index])
                            expected += 1j * complex(
                                s_im.displacements_real[node_index][axis_index],
                                s_im.displacements_imag[node_index][axis_index])
                            self.assertLess(
                                abs(actual - expected) / scale, 1e-9)
                    if step.frequency_Hz > 0.0:
                        self.assertNotEqual(step.max_amplitude_m,
                                            s_undamped.max_amplitude_m)


class UndampedResonance(unittest.TestCase):
    def test_exact_undamped_resonance_t6_consistent_and_lumped(self):
        mesh = t6_mesh(1.0, 0.05, 4, 1)
        fixed = bar_fixed(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = catory.solve_modal_t6(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                f1 = modal.modes[0].frequency_Hz
                with self.assertRaises(SolveFailed):
                    solve_harmonic_t6(
                        mesh, young_Pa=200e9, poisson=0.3,
                        density_kg_m3=7800.0, fixed_dofs=fixed,
                        nodal_forces=force, frequencies_Hz=[f1],
                        mass_formulation=formulation)
                solved = solve_harmonic_t6(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[f1],
                    mass_formulation=formulation,
                    structural_damping=0.05)
                self.assertLess(
                    solved.steps[0].relative_residual, 1e-10)

    def test_exact_undamped_resonance_q8_consistent_and_lumped(self):
        mesh = q8_mesh(1.0, 0.05, 4, 1)
        fixed = bar_fixed(mesh, 2)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = catory.solve_modal_q8(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                f1 = modal.modes[0].frequency_Hz
                with self.assertRaises(SolveFailed):
                    solve_harmonic_q8(
                        mesh, young_Pa=200e9, poisson=0.3,
                        density_kg_m3=7800.0, fixed_dofs=fixed,
                        nodal_forces=force, frequencies_Hz=[f1],
                        mass_formulation=formulation)
                solved = solve_harmonic_q8(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[f1],
                    mass_formulation=formulation,
                    structural_damping=0.05)
                self.assertLess(
                    solved.steps[0].relative_residual, 1e-10)

    def test_exact_undamped_resonance_t10_consistent_and_lumped(self):
        mesh = unit_t10()
        fixed = bar_fixed(mesh, 3)
        tips = tip_nodes(mesh)
        force = {(node, "x"): 1.0 / len(tips) for node in tips}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                modal = catory.solve_modal_t10(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed, n_modes=1,
                    mass_formulation=formulation)
                f1 = modal.modes[0].frequency_Hz
                with self.assertRaises(SolveFailed):
                    solve_harmonic_t10(
                        mesh, young_Pa=200e9, poisson=0.3,
                        density_kg_m3=7800.0, fixed_dofs=fixed,
                        nodal_forces=force, frequencies_Hz=[f1],
                        mass_formulation=formulation)
                solved = solve_harmonic_t10(
                    mesh, young_Pa=200e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    nodal_forces=force, frequencies_Hz=[f1],
                    mass_formulation=formulation,
                    structural_damping=0.05)
                self.assertLess(
                    solved.steps[0].relative_residual, 1e-10)


class Invariances(unittest.TestCase):
    def test_translation_invariance_at_2_pow_52(self):
        shift = float(2 ** 52)
        fixtures = (
            ("t6", t6_mesh(2.0, 2.0, 1, 1), clamp_left(
                t6_mesh(2.0, 2.0, 1, 1), 2), 2, solve_harmonic_t6),
            ("q8", q8_mesh(2.0, 2.0, 1, 1), clamp_left(
                q8_mesh(2.0, 2.0, 1, 1), 2), 2, solve_harmonic_q8),
            ("t10", unit_t10(2.0), clamp_left(unit_t10(2.0), 3), 3,
             solve_harmonic_t10),
        )
        for label, mesh, fixed, dim, solve in fixtures:
            with self.subTest(element=label):
                if dim == 3:
                    tip = 1
                    axes = ("x", "y", "z")
                    force = {(tip, "x"): complex(2.0, -0.5)}
                else:
                    tip = first_tip(mesh, 2.0)
                    axes = ("x", "y")
                    force = {(tip, "x"): 3.0,
                             (tip, "y"): complex(-1.0, 2.0)}
                base = solve(
                    mesh, young_Pa=100e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    frequencies_Hz=[0.0, 50.0], nodal_forces=force,
                    structural_damping=0.02)
                if label == "t6":
                    shifted_mesh = MeshT6(
                        points=tuple((x + shift, y + shift)
                                     for x, y in mesh.points),
                        cells=mesh.cells)
                elif label == "q8":
                    shifted_mesh = MeshQ8(
                        points=tuple((x + shift, y + shift)
                                     for x, y in mesh.points),
                        cells=mesh.cells)
                else:
                    shifted_mesh = catory.MeshT10(
                        points=tuple((x + shift, y + shift, z + shift)
                                     for x, y, z in mesh.points),
                        cells=mesh.cells)
                shifted = solve(
                    shifted_mesh, young_Pa=100e9, poisson=0.3,
                    density_kg_m3=7800.0, fixed_dofs=fixed,
                    frequencies_Hz=[0.0, 50.0], nodal_forces=force,
                    structural_damping=0.02)
                for first, second in zip(base.steps, shifted.steps):
                    self.assertEqual(
                        first.displacements_real, second.displacements_real)
                    self.assertEqual(
                        first.displacements_imag, second.displacements_imag)
                    self.assertEqual(first.max_amplitude_m,
                                     second.max_amplitude_m)
                self.assertEqual(base.total_mass_kg, shifted.total_mass_kg)

    def test_mechanisms_raise_model_error(self):
        mesh2 = t6_mesh(1.0, 1.0, 1, 1)
        all_y = [(node, "y") for node in range(len(mesh2.points))]
        for fixed in ((), [(0, "x")], [(0, "x"), (0, "y")], all_y):
            with self.subTest(mesh="t6", fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_harmonic_t6(
                        mesh2, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={(first_tip(mesh2), "x"): 1.0})
        all_fixed = [(node, axis)
                     for node in range(len(mesh2.points))
                     for axis in ("x", "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_harmonic_t6(
                mesh2, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=all_fixed,
                frequencies_Hz=[0.0],
                nodal_forces={(first_tip(mesh2), "x"): 1.0})

        q8 = q8_mesh(1.0, 1.0, 1, 1)
        all_y_q8 = [(node, "y") for node in range(len(q8.points))]
        for fixed in ((), [(0, "x")], [(0, "x"), (0, "y")], all_y_q8):
            with self.subTest(mesh="q8", fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_harmonic_q8(
                        q8, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={(first_tip(q8), "x"): 1.0})
        all_fixed_q8 = [(node, axis)
                        for node in range(len(q8.points))
                        for axis in ("x", "y")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_harmonic_q8(
                q8, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=all_fixed_q8,
                frequencies_Hz=[0.0],
                nodal_forces={(first_tip(q8), "x"): 1.0})

        t10 = unit_t10()
        for fixed3 in (
                (),
                [(0, "x"), (0, "y"), (0, "z")],
                [(node, axis)
                 for node in range(len(t10.points))
                 for axis in (0, 1)]):
            with self.subTest(mesh="t10", fixed3=fixed3):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_harmonic_t10(
                        t10, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed3,
                        frequencies_Hz=[0.0],
                        nodal_forces={(1, "x"): 1.0})
        all_fixed_t10 = [(node, axis)
                         for node in range(len(t10.points))
                         for axis in ("x", "y", "z")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_harmonic_t10(
                t10, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=all_fixed_t10,
                frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1.0})

    def test_curved_inverted_elements_rejected(self):
        curved_t6 = MeshT6(
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (0.2, -0.1), (0.8, 0.9), (0.3, 0.4)),
            ((0, 1, 2, 3, 4, 5),))
        fixed_t6 = [(node, axis)
                    for node in range(6) for axis in ("x", "y")
                    if (node, axis) != (1, "x")]
        with self.assertRaisesRegex(
                ModelError, "Jacobian|inverted|degenerate|concave"):
            solve_harmonic_t6(
                curved_t6, young_Pa=1.0, poisson=0.0,
                density_kg_m3=1.0, fixed_dofs=fixed_t6,
                nodal_forces={(1, "x"): -1.0},
                frequencies_Hz=[0.0])
        tangent_zero = MeshT6(
            ((0.0, 0.0), (4.0, -8.0), (-4.0, -8.0),
             (-1.0, -4.0), (0.0, -2.0), (1.0, -4.0)),
            ((0, 1, 2, 3, 4, 5),))
        with self.assertRaisesRegex(ModelError, "Jacobian|singular|inverted"):
            solve_harmonic_t6(
                tangent_zero, young_Pa=1.0, poisson=0.0,
                density_kg_m3=1.0, fixed_dofs=fixed_t6,
                nodal_forces={(1, "x"): -1.0},
                frequencies_Hz=[0.0])

        curved_q8 = MeshQ8(
            points=((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
                    (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            cells=(tuple(range(8)),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|inverted|degenerate|concave"):
            solve_harmonic_q8(
                curved_q8, young_Pa=1.0, poisson=0.3,
                density_kg_m3=1.0, fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces={(5, "x"): -1.0},
                frequencies_Hz=[0.0])

        reference = (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
            (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.5),
            (0.0, 0.5, 0.5))
        curved_points = tuple(
            (x, (x - 0.18) * y, (x - 0.22) * z)
            for x, y, z in reference)
        curved_t10 = catory.MeshT10(
            points=curved_points, cells=(tuple(range(10)),))
        fixed_t10 = [(node, axis)
                     for node in range(10) for axis in ("x", "y", "z")
                     if (node, axis) != (1, "x")]
        with self.assertRaisesRegex(
                ModelError, "Jacobian|inverted|degenerate|concave"):
            solve_harmonic_t10(
                curved_t10, young_Pa=1000.0, poisson=0.0,
                density_kg_m3=1.0, fixed_dofs=fixed_t10,
                nodal_forces={(1, "x"): -1.0},
                frequencies_Hz=[0.0])


class RefusalsAndAstra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.square = t6_mesh(1.0, 1.0, 1, 1)
        cls.tip2 = first_tip(cls.square)
        cls.fixed2 = clamp_left(cls.square, 2)
        cls.base2 = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed2, frequencies_Hz=[0.0],
            nodal_forces={(cls.tip2, "x"): 1.0})
        cls.q8 = q8_mesh(1.0, 1.0, 1, 1)
        cls.tip_q8 = first_tip(cls.q8)
        cls.fixed_q8 = clamp_left(cls.q8, 2)
        cls.base_q8 = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed_q8, frequencies_Hz=[0.0],
            nodal_forces={(cls.tip_q8, "x"): 1.0})
        cls.t10 = unit_t10()
        cls.fixed3 = clamp_left(cls.t10, 3)
        cls.base3 = dict(
            young_Pa=200e9, poisson=0.3, density_kg_m3=7800.0,
            fixed_dofs=cls.fixed3, frequencies_Hz=[0.0],
            nodal_forces={(1, "x"): 1.0})

    def _solvers(self):
        return (
            ("t6", solve_harmonic_t6, self.square, self.base2, 2),
            ("q8", solve_harmonic_q8, self.q8, self.base_q8, 2),
            ("t10", solve_harmonic_t10, self.t10, self.base3, 3),
        )

    def test_invalid_parameters_and_inputs(self):
        huge = 10 ** 5000
        for label, solver, mesh, base, dim in self._solvers():
            with self.subTest(element=label):
                bad_axis = "z" if dim == 2 else "w"
                bad_index = 2 if dim == 2 else 3
                bad_fixed = [
                    "xmin", [(0, bad_axis)], [(99, "x")],
                    [(True, "x")], [(0, bad_index)], [(0, True)],
                    [("bad",)], [(0,)], [(0, "x", 0)],
                    [(huge, "x")], {(huge, "x"): 0.0},
                    {(0, "x"): 1e-4}, {(0, "x"): -1.0},
                    {(0, "x"): float("nan")},
                    {(0, "x"): float("inf")},
                    {(0, "x"): True}, {(0, "x"): False},
                    {(0, "x"): "0"}, {(0, "x"): b"0"},
                    {(0, "x"): bytearray(b"0")},
                    {(0, "x"): huge}, {(0, "x"): -huge},
                    {(0, "x"): decimal.Decimal("1e-500")},
                ]
                for value in bad_fixed:
                    options = dict(base, fixed_dofs=value)
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **options)
                    self.assertLess(len(str(caught.exception)), 400)
                bad_options = [
                    ("frequencies_Hz", []),
                    ("frequencies_Hz", [-1.0]),
                    ("frequencies_Hz", [float("nan")]),
                    ("frequencies_Hz", [float("inf")]),
                    ("frequencies_Hz", [True]),
                    ("frequencies_Hz", [huge]),
                    ("frequencies_Hz", [-huge]),
                    ("frequencies_Hz",
                     list(range(MAX_FREQUENCIES + 1))),
                    ("frequencies_Hz", None),
                    ("frequencies_Hz", "100"),
                    ("mass_formulation", "rowsum"),
                    ("mass_formulation", None),
                    ("mass_formulation", 1),
                    ("mass_formulation", huge),
                    ("rayleigh_alpha", -1.0),
                    ("rayleigh_alpha", float("nan")),
                    ("rayleigh_alpha", float("inf")),
                    ("rayleigh_alpha", True),
                    ("rayleigh_alpha", huge),
                    ("rayleigh_beta", -1e-9),
                    ("rayleigh_beta", float("nan")),
                    ("rayleigh_beta", float("inf")),
                    ("rayleigh_beta", huge),
                    ("structural_damping", -1.0),
                    ("structural_damping", float("nan")),
                    ("structural_damping", float("inf")),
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
                    ("nodal_forces", {(0, bad_axis): 1.0}),
                    ("nodal_forces", {(0, True): 1.0}),
                    ("nodal_forces", {(True, "x"): 1.0}),
                    ("nodal_forces", {(huge, "x"): 1.0}),
                    ("nodal_forces", {(1, "x"): float("nan")}),
                    ("nodal_forces", {(1, "x"): float("inf")}),
                    ("nodal_forces", {(1, "x"): True}),
                    ("nodal_forces", {(1, "x"): False}),
                    ("nodal_forces", {(1, "x"): "1"}),
                    ("nodal_forces", {(1, "x"): b"1"}),
                    ("nodal_forces", {(1, "x"): huge}),
                    ("nodal_forces", {(1, "x"): -huge}),
                    ("nodal_forces",
                     {(1, "x"): complex(float("nan"), 0.0)}),
                    ("nodal_forces",
                     {(1, "x"): complex(0.0, float("inf"))}),
                ]
                if dim == 2:
                    bad_options += [
                        ("plane_stress", 1),
                        ("plane_stress", None),
                        ("plane_stress", "true"),
                        ("plane_stress", huge),
                        ("thickness_m", 0.0),
                        ("thickness_m", -0.1),
                        ("thickness_m", float("nan")),
                        ("thickness_m", False),
                        ("thickness_m", huge),
                    ]
                for name, value in bad_options:
                    options = dict(base)
                    options[name] = value
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **options)
                    self.assertLess(len(str(caught.exception)), 400)
                # A force only on a fixed DOF and an empty force mapping fail.
                with self.assertRaises(ModelError):
                    solver(mesh, **dict(
                        base, nodal_forces={(0, "x"): 1.0}))
                with self.assertRaises(ModelError):
                    solver(mesh, **dict(base, nodal_forces={}))
                # Homogeneous zero mappings (including Decimal zero) work.
                accepted = solver(
                    mesh, **dict(
                        base,
                        fixed_dofs={key: decimal.Decimal("0")
                                    for key in base["fixed_dofs"]}))
                self.assertEqual(
                    accepted.steps[0].displacements_real[0],
                    (0.0,) * dim)
                # Wrong mesh types, empty cells and duplicate nodes.
                for bad_mesh in (
                        catory.box(1, 1, 1, 1, 1, 1),
                        "mesh", None):
                    with self.assertRaises(ModelError):
                        solver(bad_mesh, **base)
                if label == "t6":
                    empty = MeshT6(points=mesh.points, cells=())
                    duplicate = MeshT6(
                        points=mesh.points,
                        cells=((0, 1, 2, 3, 4, 4),))
                elif label == "q8":
                    empty = MeshQ8(points=mesh.points, cells=())
                    duplicate = MeshQ8(
                        points=mesh.points,
                        cells=((0, 1, 2, 3, 4, 5, 6, 6),))
                else:
                    empty = catory.MeshT10(points=mesh.points, cells=())
                    duplicate = catory.MeshT10(
                        points=mesh.points,
                        cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 8),))
                with self.assertRaisesRegex(ModelError, "element"):
                    solver(empty, **base)
                with self.assertRaisesRegex(ModelError, "duplicate"):
                    solver(duplicate, **base)

    def test_poisson_limits_by_formulation(self):
        for label, solver, mesh, base in (
                ("t6", solve_harmonic_t6, self.square, self.base2),
                ("q8", solve_harmonic_q8, self.q8, self.base_q8)):
            with self.subTest(element=label):
                for plane_stress, bad in (
                        (False, math.nextafter(0.5, 0.0)),
                        (False, math.nextafter(-1.0, 0.0)),
                        (True, math.nextafter(1.0, 0.0)),
                        (True, math.nextafter(-1.0, 0.0))):
                    with self.subTest(plane_stress=plane_stress, nu=bad):
                        with self.assertRaisesRegex(
                                ModelError, "singular limits"):
                            solver(mesh, **dict(
                                base, poisson=bad,
                                plane_stress=plane_stress))
                accepted = solver(
                    mesh, **dict(base, poisson=0.49, plane_stress=True))
                self.assertEqual(accepted.dim, 2)
        for bad in (-1.0, 0.5, math.nextafter(0.5, 0.0),
                    math.nextafter(-1.0, 0.0)):
            with self.subTest(element="t10", nu=bad):
                with self.assertRaisesRegex(ModelError, "poisson"):
                    solve_harmonic_t10(
                        self.t10, **dict(self.base3, poisson=bad))

    def test_dense_dof_limit_and_frequency_cap(self):
        self.assertEqual(MAX_FREE_DOFS, 120)
        self.assertEqual(MAX_FREQUENCIES, 500)
        big_t6 = t6_mesh(1.0, 1.0, 6, 2)
        with self.assertRaisesRegex(ModelError, "120"):
            solve_harmonic_t6(
                big_t6, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1.0})
        big_q8 = q8_mesh(1.0, 1.0, 4, 4)
        with self.assertRaisesRegex(ModelError, "120"):
            solve_harmonic_q8(
                big_q8, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1.0})
        big_t10 = catory.t4_to_t10(catory.box(1.0, 1.0, 1.0, 2, 1, 1))
        with self.assertRaisesRegex(ModelError, "120"):
            solve_harmonic_t10(
                big_t10, young_Pa=100e9, poisson=0.25,
                density_kg_m3=2700.0, fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1.0})

        for label, fixture, solver, dim in (
                ("t6", single_dof_t6, solve_harmonic_t6, 2),
                ("q8", single_dof_q8, solve_harmonic_q8, 2),
                ("t10", single_dof_t10, solve_harmonic_t10, 3)):
            with self.subTest(frequency_cap=label):
                mesh, fixed, free = fixture()
                result = solver(
                    mesh, young_Pa=1.0, poisson=0.0, density_kg_m3=1.0,
                    fixed_dofs=fixed,
                    frequencies_Hz=[0.0] * MAX_FREQUENCIES,
                    nodal_forces={free: 1.0})
                self.assertEqual(len(result.steps), MAX_FREQUENCIES)
                for step in result.steps:
                    self.assertEqual(step.relative_residual, 0.0)
                with self.assertRaisesRegex(ModelError, "500"):
                    solver(
                        mesh, young_Pa=1.0, poisson=0.0,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0] * (MAX_FREQUENCIES + 1),
                        nodal_forces={free: 1.0})

    def test_astra_tiny_load_and_subnormal_solution(self):
        for label, fixture, solver in (
                ("t6", single_dof_t6, solve_harmonic_t6),
                ("q8", single_dof_q8, solve_harmonic_q8),
                ("t10", single_dof_t10, solve_harmonic_t10)):
            mesh, fixed, free = fixture()
            with self.subTest(case="subnormal_load", element=label):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1e-6, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={free: 1e-310})
            with self.subTest(case="subnormal_solution", element=label):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1e16, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={free: 3e-308})

    def test_astra_mixed_scale_forces(self):
        for label, fixture, solver, dim in (
                ("t6", single_dof_t6, solve_harmonic_t6, 2),
                ("q8", single_dof_q8, solve_harmonic_q8, 2),
                ("t10", single_dof_t10, solve_harmonic_t10, 3)):
            mesh, _fixed, free = fixture()
            fixed, free_pair = two_free_dofs(mesh, free[0], dim)
            with self.subTest(element=label, case="real"):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={free_pair[0]: 1e-170,
                                      free_pair[1]: 1e170})
            with self.subTest(element=label, case="complex"):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={
                            free_pair[0]: complex(1e170, 1e-170)})

    def test_astra_subnormal_damping_underflow_all_combinations(self):
        mesh_t6 = MeshT6(
            points=((0., 0.), (4., 0.), (0., 4.),
                    (2., 0.), (2., 2.), (0., 2.)),
            cells=((0, 1, 2, 3, 4, 5),))
        fixtures = (
            ("t6", mesh_t6, solve_harmonic_t6, 2),
            ("q8", q8_mesh(4.0, 4.0, 1, 1), solve_harmonic_q8, 2),
            ("t10", unit_t10(), solve_harmonic_t10, 3),
        )
        for label, mesh, solver, dim in fixtures:
            free = (1, 0)
            fixed = [(i, j)
                     for i in range(len(mesh.points))
                     for j in range(dim)
                     if (i, j) != free]
            base = dict(
                young_Pa=1e-20, poisson=0.0, density_kg_m3=1e-20,
                fixed_dofs=fixed,
                frequencies_Hz=[1e-10 / math.tau],
                nodal_forces={free: 1e100})
            for damping in (
                    ("rayleigh_alpha", 1e-300),
                    ("rayleigh_beta", 1e-300),
                    ("structural_damping", 1e-310)):
                with self.subTest(element=label, damping=damping[0]):
                    with self.assertRaises(SolveFailed):
                        solver(mesh, **dict(
                            base, **{damping[0]: damping[1]}))

    def test_astra_rayleigh_damping_imaginary_underflow(self):
        tiny_frequency = 1e-170 / math.tau
        for label, fixture, solver in (
                ("t6", single_dof_t6, solve_harmonic_t6),
                ("q8", single_dof_q8, solve_harmonic_q8),
                ("t10", single_dof_t10, solve_harmonic_t10)):
            mesh, fixed, free = fixture()
            with self.subTest(element=label, case="rayleigh_beta"):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=2e40, poisson=0.0,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[tiny_frequency],
                        nodal_forces={free: 1e308},
                        rayleigh_beta=1e-170)
            with self.subTest(element=label, case="rayleigh_alpha"):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1e285, poisson=0.0,
                        density_kg_m3=1e302, fixed_dofs=fixed,
                        frequencies_Hz=[tiny_frequency],
                        nodal_forces={free: 1e308},
                        rayleigh_alpha=1e-170)

    def test_astra_subnormal_offdiagonal_matrices(self):
        for label, K, M in (
                ("K", [[1.0, 1e-310], [1e-310, 1.0]],
                 [[1.0, 0.0], [0.0, 1.0]]),
                ("M", [[1.0, 0.0], [0.0, 1.0]],
                 [[1.0, 1e-310], [1e-310, 1.0]])):
            with self.subTest(matrix=label):
                with self.assertRaisesRegex(SolveFailed, "subnormal"):
                    _prepare_matrices(K, M)

    def test_astra_complex_overflow(self):
        with self.assertRaises(SolveFailed):
            _cabs(complex(1.5e308, 1.5e308), 0.0)
        for label, fixture, solver in (
                ("t6", single_dof_t6, solve_harmonic_t6),
                ("q8", single_dof_q8, solve_harmonic_q8),
                ("t10", single_dof_t10, solve_harmonic_t10)):
            mesh, fixed, free = fixture()
            with self.subTest(element=label):
                with self.assertRaises(SolveFailed):
                    solver(
                        mesh, young_Pa=1.0, poisson=0.3,
                        density_kg_m3=1.0, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={
                            free: complex(1.5e308, 1.5e308)})

    def test_astra_decimal_and_huge_int_inputs(self):
        huge = 10 ** 5000
        for label, solver, mesh, base in (
                ("t6", solve_harmonic_t6, self.square, self.base2),
                ("q8", solve_harmonic_q8, self.q8, self.base_q8),
                ("t10", solve_harmonic_t10, self.t10, self.base3)):
            with self.subTest(element=label):
                for bad_fixed in (
                        {(0, "x"): decimal.Decimal("1e-500")},
                        {(0, "x"): huge},
                        [(huge, "x")]):
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **dict(base, fixed_dofs=bad_fixed))
                    self.assertLess(len(str(caught.exception)), 400)
                for key in ("young_Pa", "poisson", "density_kg_m3"):
                    with self.assertRaises(ModelError) as caught:
                        solver(mesh, **dict(base, **{key: huge}))
                    self.assertLess(len(str(caught.exception)), 400)

    def test_strict_json_and_counter_caps(self):
        results = []
        results.append(("t6", solve_harmonic_t6(
            self.square, **dict(
                self.base2, nodal_forces={
                    (self.tip2, "x"): complex(1.0, 2.0)},
                structural_damping=0.02)), 2))
        results.append(("q8", solve_harmonic_q8(
            self.q8, **dict(
                self.base_q8, nodal_forces={
                    (self.tip_q8, "x"): complex(1.0, 2.0)},
                structural_damping=0.02)), 2))
        results.append(("t10", solve_harmonic_t10(
            self.t10, **dict(
                self.base3, nodal_forces={
                    (1, "x"): complex(1.0, 2.0)},
                structural_damping=0.02)), 3))
        huge = 10 ** 5000
        result_objs = [item[1] for item in results]
        for label, result, width in results:
            with self.subTest(element=label):
                payload = result.to_dict()
                text = json.dumps(payload, allow_nan=False)
                decoded = json.loads(text)
                self.assertEqual(
                    set(decoded),
                    {"dim", "steps", "n_nodes", "n_elements",
                     "n_free_dofs", "mass_formulation", "rayleigh_alpha",
                     "rayleigh_beta", "structural_damping",
                     "total_mass_kg"})
                step_payload = decoded["steps"][0]
                self.assertEqual(
                    set(step_payload),
                    {"frequency_Hz", "omega_rad_s", "displacements_real",
                     "displacements_imag", "amplitudes_m",
                     "max_amplitude_m", "relative_residual"})
                self.assertEqual(
                    len(step_payload["displacements_real"][0]), width)
                self.assertEqual(
                    len(decoded["steps"][0]["amplitudes_m"]),
                    result.n_nodes)
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    result.dim = 3
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    result.steps[0].frequency_Hz = 1.0
                for name in ("n_nodes", "n_elements", "n_free_dofs",
                             "dim"):
                    with self.subTest(element=label, name=name):
                        with self.assertRaises(ModelError) as caught:
                            dataclasses.replace(
                                result, **{name: huge}).to_dict()
                        self.assertLess(len(str(caught.exception)), 400)
                for name in ("frequency_Hz", "omega_rad_s",
                             "max_amplitude_m", "relative_residual"):
                    with self.subTest(element=label, step=name):
                        with self.assertRaises(ModelError) as caught:
                            dataclasses.replace(
                                result.steps[0], **{name: huge}).to_dict()
                        self.assertLess(len(str(caught.exception)), 400)
                for bad in (True, False, float("nan"), float("inf"), -1.0):
                    with self.subTest(element=label, bad=bad):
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
                        steps=result.steps * (MAX_FREQUENCIES + 1)
                    ).to_dict()
                corrupted_step = dataclasses.replace(
                    result.steps[0],
                    displacements_real=((True, 0.0),))
                with self.assertRaises(ModelError):
                    dataclasses.replace(
                        result, steps=(corrupted_step,)).to_dict()
                huge_step = dataclasses.replace(
                    result.steps[0],
                    displacements_real=((huge, 0.0),))
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        result, steps=(huge_step,)).to_dict()
                self.assertLess(len(str(caught.exception)), 400)
                widened = dataclasses.replace(
                    result.steps[0],
                    displacements_real=((1.0, 2.0, 3.0),))
                with self.assertRaises(ModelError):
                    dataclasses.replace(
                        result, steps=(widened,)).to_dict()
        t6_result, q8_result, t10_result = result_objs
        for result, wrong_step in (
                (t6_result, q8_result.steps[0]),
                (q8_result, t6_result.steps[0]),
                (t10_result, t6_result.steps[0])):
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result, steps=(wrong_step,)).to_dict()

    def test_exports_and_aliases(self):
        self.assertIs(catory.T6HarmonicResult, T6HarmonicResult)
        self.assertIs(catory.T6HarmonicStep, T6HarmonicStep)
        self.assertIs(catory.Q8HarmonicResult, Q8HarmonicResult)
        self.assertIs(catory.Q8HarmonicStep, Q8HarmonicStep)
        self.assertIs(catory.T10HarmonicResult, T10HarmonicResult)
        self.assertIs(catory.T10HarmonicStep, T10HarmonicStep)
        self.assertIs(catory.solve_harmonic_t6, solve_harmonic_t6)
        self.assertIs(catory.solve_harmonic_q8, solve_harmonic_q8)
        self.assertIs(catory.solve_harmonic_t10, solve_harmonic_t10)
        self.assertEqual(catory.MAX_FREE_DOFS, MAX_FREE_DOFS)
        self.assertEqual(catory.MAX_FREQUENCIES, MAX_FREQUENCIES)
        for name in (
                "T6HarmonicResult", "T6HarmonicStep",
                "Q8HarmonicResult", "Q8HarmonicStep",
                "T10HarmonicResult", "T10HarmonicStep",
                "MAX_FREE_DOFS", "MAX_FREQUENCIES",
                "solve_harmonic_t6", "solve_harmonic_q8",
                "solve_harmonic_t10"):
            self.assertIn(name, catory.__all__)


if __name__ == "__main__":
    unittest.main()
