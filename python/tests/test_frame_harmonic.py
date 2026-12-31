"""2D/3D Euler-Bernoulli frame harmonic response: analytic, algebra and refusals."""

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
from catory.frame2d import FrameMember2D  # noqa: E402
from catory.frame3d import FrameMember3D  # noqa: E402
from catory.frame_harmonic import (DENSE_DOF_LIMIT, MAX_FREQUENCIES,  # noqa: E402
                                   FrameHarmonicResult, FrameHarmonicStep,
                                   solve_frame_harmonic_2d,
                                   solve_frame_harmonic_3d)
from catory.frame_modal import FrameModalMember2D  # noqa: E402
from catory.frame_modal3d import FrameModalMember3D  # noqa: E402


E2 = 210e9
A2 = 0.01
I2 = 1e-4
RHO2 = 7850.0
L2 = 2.0

E3 = 210e9
G3 = 80e9
A3 = 0.01
IY3 = 3.0e-5
IZ3 = 1.0e-5
J3 = 7.0e-5
RHO3 = 7850.0
L3 = 2.0


def beam_2d(n_elements=4, length=L2, *, young=E2, area=A2,
            inertia=I2, density=RHO2):
    nodes = [(length * index / n_elements, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember2D(index, index + 1, young, area, inertia, density)
        for index in range(n_elements)
    ]
    return nodes, members


def beam_3d(n_elements=4, length=L3, *, young=E3, shear=G3, area=A3,
            iy=IY3, iz=IZ3, torsion=J3, density=RHO3):
    nodes = [(length * index / n_elements, 0.0, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember3D(
            index, index + 1, young, shear, area, iy, iz, torsion, density)
        for index in range(n_elements)
    ]
    return nodes, members


def beam_static_members_2d(n_elements=4, length=L2):
    return [
        FrameMember2D(index, index + 1, E2, A2, I2)
        for index in range(n_elements)
    ]


def beam_static_members_3d(n_elements=4, length=L3):
    return [
        FrameMember3D(index, index + 1, E3, G3, A3, IY3, IZ3, J3)
        for index in range(n_elements)
    ]


def clamp_nodes(*nodes, dofs):
    return [(node, axis) for node in nodes for axis in range(dofs)]


def single_dof_2d(*, young=210e9, area=0.01, inertia=1e-4, density=7850.0):
    nodes = [(0.0, 0.0), (1.0, 0.0)]
    members = [FrameModalMember2D(0, 1, young, area, inertia, density)]
    fixed = [(0, "x"), (0, "y"), (0, "rz"), (1, "y"), (1, "rz")]
    return nodes, members, fixed


def single_dof_3d(*, young=210e9, shear=80e9, area=0.01, iy=1e-4,
                  iz=1e-4, torsion=1e-4, density=7850.0):
    nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    members = [
        FrameModalMember3D(
            0, 1, young, shear, area, iy, iz, torsion, density)
    ]
    fixed = [
        (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
    ]
    return nodes, members, fixed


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


def apply_rotation_complex(matrix, vector):
    return tuple(
        sum(matrix[i][j] * vector[j] for j in range(3))
        for i in range(3)
    )


def rotate_forces_2d(force, c, s):
    rotated = {}
    for (node, axis), value in force.items():
        index = axis if isinstance(axis, int) else ("x", "y", "rz").index(axis)
        rotated[(node, index)] = value
    result = {}
    for node in {key[0] for key in rotated}:
        fx = complex(rotated.get((node, 0), 0j))
        fy = complex(rotated.get((node, 1), 0j))
        rz = complex(rotated.get((node, 2), 0j))
        result[(node, "x")] = c * fx - s * fy
        result[(node, "y")] = s * fx + c * fy
        if rz != 0j:
            result[(node, "rz")] = rz
    return result


def rotate_forces_3d(force, Q):
    result = {}
    for node in {key[0] for key in force}:
        translation = [complex(0j)] * 3
        rotation = [complex(0j)] * 3
        for (n, axis), value in force.items():
            if n != node:
                continue
            index = axis if isinstance(axis, int) else (
                "x", "y", "z", "rx", "ry", "rz").index(axis)
            target = translation if index < 3 else rotation
            target[index % 3] = complex(value)
        new_translation = apply_rotation_complex(Q, translation)
        new_rotation = apply_rotation_complex(Q, rotation)
        for axis in range(3):
            if new_translation[axis] != 0j:
                result[(node, axis)] = new_translation[axis]
            if new_rotation[axis] != 0j:
                result[(node, 3 + axis)] = new_rotation[axis]
    return result


class StaticAndAlgebra(unittest.TestCase):
    def test_static_limit_matches_solve_frame_2d_real_and_complex(self):
        nodes, members = beam_2d(4)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        force = {
            (4, "x"): 200.0 + 150.0j,
            (4, "y"): 1000.0 - 250.0j,
            (4, "rz"): 50.0 + 10.0j,
        }
        real_force = {key: value.real for key, value in force.items()}
        imag_force = {key: value.imag for key, value in force.items()}
        static_real = catory.solve_frame_2d(
            nodes, beam_static_members_2d(4), fixed_dofs=fixed,
            nodal_forces=real_force)
        static_imag = catory.solve_frame_2d(
            nodes, beam_static_members_2d(4), fixed_dofs=fixed,
            nodal_forces=imag_force)
        result = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces=force, rayleigh_alpha=0.3,
            rayleigh_beta=1e-4, structural_damping=0.05)
        self.assertIsInstance(result, FrameHarmonicResult)
        self.assertIsInstance(result.steps[0], FrameHarmonicStep)
        self.assertEqual(result.dimension, 2)
        self.assertEqual(result.n_nodes, 5)
        self.assertEqual(result.n_members, 4)
        self.assertEqual(result.n_dofs, 15)
        self.assertEqual(result.n_free_dofs, 12)
        self.assertEqual(result.mass_formulation, "consistent")
        self.assertEqual(result.rayleigh_alpha_s_inv, 0.3)
        self.assertEqual(result.rayleigh_beta_s, 1e-4)
        self.assertEqual(result.structural_damping, 0.05)
        self.assertAlmostEqual(
            result.total_mass_kg, RHO2 * A2 * L2, places=10)
        step = result.steps[0]
        self.assertEqual(step.frequency_Hz, 0.0)
        self.assertEqual(step.angular_frequency_rad_s, 0.0)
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
        self.assertLess(step.relative_residual, 1e-8)
        real_only = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces=real_force, rayleigh_alpha=0.3,
            rayleigh_beta=1e-4, structural_damping=0.05)
        for row in real_only.steps[0].displacements_imag:
            for value in row:
                self.assertEqual(value, 0.0)

    def test_static_limit_matches_solve_frame_3d_real_and_complex(self):
        nodes, members = beam_3d(4)
        fixed = clamp_nodes(0, dofs=6)
        force = {
            (4, "x"): 200.0 + 100.0j,
            (4, "y"): 1000.0 - 300.0j,
            (4, "z"): -400.0 + 75.0j,
            (4, "rz"): 50.0 + 20.0j,
        }
        real_force = {key: value.real for key, value in force.items()}
        imag_force = {key: value.imag for key, value in force.items()}
        static_real = catory.solve_frame_3d(
            nodes, beam_static_members_3d(4), fixed_dofs=fixed,
            nodal_forces=real_force)
        static_imag = catory.solve_frame_3d(
            nodes, beam_static_members_3d(4), fixed_dofs=fixed,
            nodal_forces=imag_force)
        result = solve_frame_harmonic_3d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces=force, rayleigh_alpha=0.2,
            rayleigh_beta=2e-4, structural_damping=0.03)
        self.assertEqual(result.dimension, 3)
        self.assertEqual(result.n_nodes, 5)
        self.assertEqual(result.n_members, 4)
        self.assertEqual(result.n_dofs, 30)
        self.assertEqual(result.n_free_dofs, 24)
        self.assertAlmostEqual(
            result.total_mass_kg, RHO3 * A3 * L3, places=9)
        step = result.steps[0]
        max_error = 0.0
        for row_real, row_imag, expected_real, expected_imag in zip(
                step.displacements_real, step.displacements_imag,
                static_real.displacements, static_imag.displacements):
            self.assertEqual(len(row_real), 6)
            for actual, expected in zip(row_real, expected_real):
                max_error = max(max_error, abs(actual - expected))
            for actual, expected in zip(row_imag, expected_imag):
                max_error = max(max_error, abs(actual - expected))
        self.assertLess(max_error, 1e-12)
        self.assertLess(step.relative_residual, 1e-8)

    def test_complex_force_linearity_and_mass_formulations(self):
        nodes, members = beam_2d(3)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        frequencies = [0.0, 150.0, 350.0]
        base = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=frequencies,
            nodal_forces={(3, "y"): 2.0}, structural_damping=0.02)
        shifted = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=frequencies,
            nodal_forces={(3, "y"): 2.0j}, structural_damping=0.02)
        for first, second in zip(base.steps, shifted.steps):
            # A pure +90 degree force rotates the response by +90 degrees:
            # i * (a + i b) = -b + i a.
            for a_re, a_im, b_re, b_im in zip(
                    [v for row in first.displacements_real for v in row],
                    [v for row in first.displacements_imag for v in row],
                    [v for row in second.displacements_real for v in row],
                    [v for row in second.displacements_imag for v in row]):
                self.assertAlmostEqual(b_re, -a_im, places=13)
                self.assertAlmostEqual(b_im, a_re, places=13)
        doubled = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=frequencies,
            nodal_forces={(3, "y"): 4.0}, structural_damping=0.02)
        for first, second in zip(base.steps, doubled.steps):
            self.assertAlmostEqual(
                second.max_amplitude, 2.0 * first.max_amplitude, places=12)
        lumped = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=frequencies,
            nodal_forces={(3, "y"): 2.0}, structural_damping=0.02,
            mass_formulation="lumped")
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertEqual(lumped.total_mass_kg, base.total_mass_kg)
        self.assertEqual(
            lumped.steps[0].displacements_real,
            base.steps[0].displacements_real)
        self.assertNotAlmostEqual(
            lumped.steps[2].max_amplitude,
            base.steps[2].max_amplitude, places=12)

    def test_json_strict_frozen_shapes_and_counter_caps(self):
        nodes, members = beam_2d(2)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        result = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0, 120.0],
            nodal_forces={(2, "y"): 100.0 + 25.0j},
            rayleigh_alpha=0.1, rayleigh_beta=1e-4,
            structural_damping=0.01)
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dimension", "n_nodes", "n_members", "n_dofs", "n_free_dofs",
            "mass_formulation", "rayleigh_alpha_s_inv", "rayleigh_beta_s",
            "structural_damping", "total_mass_kg", "max_relative_residual",
            "steps",
        })
        self.assertEqual(len(payload["steps"]), 2)
        self.assertEqual(set(payload["steps"][0]), {
            "frequency_Hz", "angular_frequency_rad_s",
            "displacements_real", "displacements_imag", "amplitudes",
            "max_amplitude", "relative_residual",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        for original, step_json in zip(result.steps, payload["steps"]):
            self.assertEqual(step_json["frequency_Hz"], original.frequency_Hz)
            self.assertEqual(
                step_json["angular_frequency_rad_s"],
                original.angular_frequency_rad_s)
            self.assertEqual(
                step_json["displacements_real"],
                [list(row) for row in original.displacements_real])
            self.assertEqual(
                step_json["displacements_imag"],
                [list(row) for row in original.displacements_imag])
            expected_amplitudes = tuple(
                tuple(math.hypot(re, im) for re, im in zip(real_row, imag_row))
                for real_row, imag_row in zip(
                    original.displacements_real, original.displacements_imag))
            self.assertEqual(original.amplitudes, expected_amplitudes)
            self.assertEqual(
                step_json["amplitudes"],
                [list(row) for row in expected_amplitudes])
            self.assertEqual(
                original.max_amplitude,
                max(value for row in expected_amplitudes for value in row))
            self.assertLess(original.relative_residual, 1e-8)
        self.assertEqual(
            result.max_relative_residual,
            max(step.relative_residual for step in result.steps))

        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.dimension = 3
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.steps[0].frequency_Hz = 1.0

        huge = 10 ** 5000
        bad_cases = [
            dataclasses.replace(result, total_mass_kg=math.nan),
            dataclasses.replace(result, total_mass_kg=math.inf),
            dataclasses.replace(result, max_relative_residual=math.nan),
            dataclasses.replace(result, structural_damping=-1.0),
            dataclasses.replace(result, rayleigh_alpha_s_inv=-1.0),
            dataclasses.replace(result, rayleigh_beta_s=math.inf),
            dataclasses.replace(result, mass_formulation="rowsum"),
            dataclasses.replace(result, mass_formulation=None),
            dataclasses.replace(result, dimension=4),
            dataclasses.replace(result, dimension=True),
            dataclasses.replace(result, dimension=huge),
            dataclasses.replace(result, n_nodes=huge),
            dataclasses.replace(result, n_members=huge),
            dataclasses.replace(result, n_dofs=huge),
            dataclasses.replace(result, n_free_dofs=huge),
            dataclasses.replace(result, n_nodes=-1),
            dataclasses.replace(result, steps=()),
            dataclasses.replace(result, steps=(object(),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0], frequency_Hz=math.nan),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0], frequency_Hz=huge),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0], relative_residual=math.inf),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0], max_amplitude=-1.0),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0],
                    displacements_real=(
                        (math.nan, 0.0, 0.0),) * result.n_nodes),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0],
                    amplitudes=((1.0, 2.0),) * result.n_nodes),)),
            dataclasses.replace(
                result,
                steps=(dataclasses.replace(
                    result.steps[0],
                    displacements_real=((0.0, 0.0, 0.0),)),)),
        ]
        for bad in bad_cases:
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 300)


class ResonanceAndDamping(unittest.TestCase):
    def test_2d_resonance_peak_and_phase_with_damping(self):
        nodes, members = beam_2d(8)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        modal = catory.solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=1)
        f1 = modal.modes[0].frequency_hz
        for damping in (
                {"structural_damping": 0.05},
                {"rayleigh_alpha": 2.0, "rayleigh_beta": 1e-5}):
            with self.subTest(**damping):
                result = solve_frame_harmonic_2d(
                    nodes, members, fixed_dofs=fixed,
                    frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                    nodal_forces={(8, "y"): 1000.0}, **damping)
                static, below, peak, above = result.steps
                self.assertEqual(static.frequency_Hz, 0.0)
                for row in static.displacements_imag:
                    for value in row:
                        self.assertEqual(value, 0.0)
                self.assertGreater(
                    peak.max_amplitude, below.max_amplitude)
                self.assertGreater(
                    peak.max_amplitude, above.max_amplitude)
                displacement = complex(
                    peak.displacements_real[8][1],
                    peak.displacements_imag[8][1])
                phase = math.degrees(math.atan2(
                    displacement.imag, displacement.real))
                self.assertGreater(phase, -95.0)
                self.assertLess(phase, -85.0)
                for step in result.steps:
                    self.assertLess(step.relative_residual, 1e-8)
                    self.assertAlmostEqual(
                        step.angular_frequency_rad_s,
                        2.0 * math.pi * step.frequency_Hz, places=9)

    def test_3d_resonance_peak_and_phase_with_damping(self):
        nodes, members = beam_3d(4)
        fixed = clamp_nodes(0, dofs=6)
        modal = catory.solve_frame_modal_3d(
            nodes, members, fixed, n_modes=1)
        f1 = modal.modes[0].frequency_Hz
        for damping in (
                {"structural_damping": 0.05},
                {"rayleigh_alpha": 2.0, "rayleigh_beta": 1e-5}):
            with self.subTest(**damping):
                result = solve_frame_harmonic_3d(
                    nodes, members, fixed_dofs=fixed,
                    frequencies_Hz=[0.0, 0.5 * f1, f1, 1.5 * f1],
                    nodal_forces={(4, "y"): 1000.0}, **damping)
                static, below, peak, above = result.steps
                self.assertGreater(
                    peak.max_amplitude, below.max_amplitude)
                self.assertGreater(
                    peak.max_amplitude, above.max_amplitude)
                displacement = complex(
                    peak.displacements_real[4][1],
                    peak.displacements_imag[4][1])
                phase = math.degrees(math.atan2(
                    displacement.imag, displacement.real))
                self.assertGreater(phase, -95.0)
                self.assertLess(phase, -85.0)
                self.assertLess(static.max_amplitude,
                                below.max_amplitude)
                for step in result.steps:
                    self.assertLess(step.relative_residual, 1e-8)

    def test_exact_undamped_resonance_raises_solve_failed_2d_and_3d(self):
        nodes, members = beam_2d(8)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        f1 = catory.solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=1
        ).modes[0].frequency_hz
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                nodes, members, fixed_dofs=fixed, frequencies_Hz=[f1],
                nodal_forces={(8, "y"): 1000.0})
        damped = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[f1],
            nodal_forces={(8, "y"): 1000.0}, structural_damping=0.05)
        self.assertLess(damped.steps[0].relative_residual, 1e-8)

        nodes3, members3 = beam_3d(4)
        fixed3 = clamp_nodes(0, dofs=6)
        f31 = catory.solve_frame_modal_3d(
            nodes3, members3, fixed3, n_modes=1
        ).modes[0].frequency_Hz
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_3d(
                nodes3, members3, fixed_dofs=fixed3, frequencies_Hz=[f31],
                nodal_forces={(4, "y"): 1000.0})
        damped3 = solve_frame_harmonic_3d(
            nodes3, members3, fixed_dofs=fixed3, frequencies_Hz=[f31],
            nodal_forces={(4, "y"): 1000.0}, structural_damping=0.05)
        self.assertLess(damped3.steps[0].relative_residual, 1e-8)


class Invariances(unittest.TestCase):
    def setUp(self):
        self.nodes2 = [
            (0.0, 0.0), (0.0, 3.0), (4.0, 3.0), (4.0, 0.0),
        ]
        self.members2 = [
            FrameModalMember2D(0, 1, E2, 0.02, 2e-4, RHO2),
            FrameModalMember2D(1, 2, E2, 0.02, 2e-4, RHO2),
            FrameModalMember2D(2, 3, E2, 0.02, 2e-4, RHO2),
        ]
        self.fixed2 = [
            (0, "x"), (0, "y"), (0, "rz"),
            (3, "x"), (3, "y"), (3, "rz"),
        ]
        self.nodes3 = [
            (0.0, 0.0, 0.0), (0.0, 0.0, 3.0),
            (4.0, 0.0, 3.0), (4.0, 0.0, 0.0),
        ]
        self.specs3 = [
            (0, 1, (0.0, 1.0, 0.0)),
            (1, 2, (0.0, 0.0, 1.0)),
            (2, 3, (0.0, 1.0, 0.0)),
        ]
        self.members3 = [
            FrameModalMember3D(
                node_i, node_j, E3, G3, 0.02, IY3, IZ3, J3, RHO3,
                ref_axis=ref)
            for node_i, node_j, ref in self.specs3
        ]
        self.fixed3 = [
            (node, axis) for node in (0, 3) for axis in range(6)
        ]

    def test_2d_rotation_and_translation_invariance_both_masses(self):
        force2 = {(1, "x"): 1000.0 + 200.0j, (2, "y"): -300.0j}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                base = solve_frame_harmonic_2d(
                    self.nodes2, self.members2, fixed_dofs=self.fixed2,
                    frequencies_Hz=[100.0], nodal_forces=force2,
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                angle = 0.6
                c = math.cos(angle)
                s = math.sin(angle)
                rotated_nodes = [
                    (c * x - s * y, s * x + c * y)
                    for x, y in self.nodes2
                ]
                rotated = solve_frame_harmonic_2d(
                    rotated_nodes, self.members2, fixed_dofs=self.fixed2,
                    frequencies_Hz=[100.0],
                    nodal_forces=rotate_forces_2d(force2, c, s),
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                scale = max(
                    abs(value) for row in base.steps[0].displacements_real
                    for value in row)
                max_error = 0.0
                for part in ("displacements_real", "displacements_imag"):
                    for row_a, row_b in zip(
                            getattr(base.steps[0], part),
                            getattr(rotated.steps[0], part)):
                        transformed = (
                            c * row_a[0] - s * row_a[1],
                            s * row_a[0] + c * row_a[1],
                            row_a[2],
                        )
                        for a, b in zip(transformed, row_b):
                            max_error = max(max_error, abs(a - b))
                self.assertLess(
                    max_error, 1e-8 * max(scale, 1e-12))

                shift = float(2 ** 52)
                shifted_nodes = [
                    (x + shift, y - shift) for x, y in self.nodes2
                ]
                shifted = solve_frame_harmonic_2d(
                    shifted_nodes, self.members2, fixed_dofs=self.fixed2,
                    frequencies_Hz=[100.0], nodal_forces=force2,
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                for part in ("displacements_real", "displacements_imag"):
                    for row_a, row_b in zip(
                            getattr(base.steps[0], part),
                            getattr(shifted.steps[0], part)):
                        for a, b in zip(row_a, row_b):
                            self.assertLess(
                                abs(a - b), 1e-9 * max(scale, 1e-12))
                for result in (base, rotated, shifted):
                    self.assertLess(
                        result.steps[0].relative_residual, 1e-8)

    def test_3d_rotation_and_translation_invariance_both_masses(self):
        force3 = {
            (2, "x"): 1000.0,
            (2, "y"): 200.0j,
            (2, "z"): 100.0,
            (2, "rz"): 50.0j,
        }
        Q = orthogonal_matrix(0.7, -0.4, 1.1)
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                base = solve_frame_harmonic_3d(
                    self.nodes3, self.members3, fixed_dofs=self.fixed3,
                    frequencies_Hz=[80.0], nodal_forces=force3,
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                rotated_nodes = [
                    apply_rotation(Q, point) for point in self.nodes3
                ]
                rotated_members = [
                    FrameModalMember3D(
                        node_i, node_j, E3, G3, 0.02, IY3, IZ3, J3, RHO3,
                        ref_axis=apply_rotation(Q, ref))
                    for node_i, node_j, ref in self.specs3
                ]
                rotated = solve_frame_harmonic_3d(
                    rotated_nodes, rotated_members, fixed_dofs=self.fixed3,
                    frequencies_Hz=[80.0],
                    nodal_forces=rotate_forces_3d(force3, Q),
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                scale = max(
                    abs(value) for row in base.steps[0].displacements_real
                    for value in row)
                max_error = 0.0
                for part in ("displacements_real", "displacements_imag"):
                    for row_a, row_b in zip(
                            getattr(base.steps[0], part),
                            getattr(rotated.steps[0], part)):
                        transformed = (
                            apply_rotation(Q, row_a[:3])
                            + apply_rotation(Q, row_a[3:]))
                        for a, b in zip(transformed, row_b):
                            max_error = max(max_error, abs(a - b))
                self.assertLess(
                    max_error, 1e-8 * max(scale, 1e-12))

                shift = float(2 ** 52)
                shifted_nodes = [
                    (x + shift, y - shift, z + shift)
                    for x, y, z in self.nodes3
                ]
                shifted = solve_frame_harmonic_3d(
                    shifted_nodes, self.members3, fixed_dofs=self.fixed3,
                    frequencies_Hz=[80.0], nodal_forces=force3,
                    mass_formulation=formulation, rayleigh_alpha=1.0,
                    rayleigh_beta=1e-5, structural_damping=0.02)
                for part in ("displacements_real", "displacements_imag"):
                    for row_a, row_b in zip(
                            getattr(base.steps[0], part),
                            getattr(shifted.steps[0], part)):
                        for a, b in zip(row_a, row_b):
                            self.assertLess(
                                abs(a - b), 1e-9 * max(scale, 1e-12))
                for result in (base, rotated, shifted):
                    self.assertLess(
                        result.steps[0].relative_residual, 1e-8)


class RefusalsAndAstra(unittest.TestCase):
    def setUp(self):
        self.nodes2, self.members2 = beam_2d(2)
        self.fixed2 = [(0, "x"), (0, "y"), (0, "rz")]
        self.base2 = dict(
            fixed_dofs=self.fixed2, frequencies_Hz=[0.0],
            nodal_forces={(2, "y"): 100.0})
        self.nodes3, self.members3 = beam_3d(2)
        self.fixed3 = clamp_nodes(0, dofs=6)
        self.base3 = dict(
            fixed_dofs=self.fixed3, frequencies_Hz=[0.0],
            nodal_forces={(2, "y"): 100.0})

    def test_invalid_parameters_nodes_members_and_fixed_dofs(self):
        huge = 10 ** 5000
        bad_2d_options = [
            ("fixed_dofs", "xmin"),
            ("fixed_dofs", [(0, "z")]),
            ("fixed_dofs", [(99, "x")]),
            ("fixed_dofs", [(True, "x")]),
            ("fixed_dofs", [(0, 3)]),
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
            ("rayleigh_alpha", -1.0),
            ("rayleigh_alpha", float("nan")),
            ("rayleigh_alpha", huge),
            ("rayleigh_beta", -1e-9),
            ("rayleigh_beta", float("inf")),
            ("rayleigh_beta", huge),
            ("structural_damping", -1.0),
            ("structural_damping", float("nan")),
            ("structural_damping", huge),
            ("nodal_forces", None),
            ("nodal_forces", []),
            ("nodal_forces", {"x": 1.0}),
            ("nodal_forces", {(99, "x"): 1.0}),
            ("nodal_forces", {(0, "zz"): 1.0}),
            ("nodal_forces", {(0, True): 1.0}),
            ("nodal_forces", {(True, "x"): 1.0}),
            ("nodal_forces", {(huge, "x"): 1.0}),
            ("nodal_forces", {(2, "x"): float("nan")}),
            ("nodal_forces", {(2, "x"): float("inf")}),
            ("nodal_forces", {(2, "x"): True}),
            ("nodal_forces", {(2, "x"): False}),
            ("nodal_forces", {(2, "x"): "1"}),
            ("nodal_forces", {(2, "x"): b"1"}),
            ("nodal_forces", {(2, "x"): huge}),
            ("nodal_forces", {(2, "x"): -huge}),
            ("nodal_forces", {(2, "x"): complex(float("nan"), 0.0)}),
            ("nodal_forces", {(2, "x"): complex(0.0, float("inf"))}),
        ]
        for name, value in bad_2d_options:
            with self.subTest(name=name, value=type(value).__name__):
                options = dict(self.base2)
                options[name] = value
                with self.assertRaises(ModelError) as caught:
                    solve_frame_harmonic_2d(self.nodes2, self.members2,
                                            **options)
                self.assertLess(len(str(caught.exception)), 300)
        for bad_nodes in (
                [], "bad", [(0.0, 0.0)],
                [(0.0, 0.0), (1.0, math.nan)],
                [(0.0, 0.0), (huge, 0.0)]):
            with self.assertRaises(ModelError):
                solve_frame_harmonic_2d(
                    bad_nodes, self.members2, **self.base2)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_frame_harmonic_2d(
                    self.nodes2, bad_members, **self.base2)
        bad_zero = FrameModalMember2D(0, 0, E2, A2, I2, RHO2)
        with self.assertRaises(ModelError):
            solve_frame_harmonic_2d(
                self.nodes2, [bad_zero], **self.base2)
        # A homogeneous zero mapping and Decimal zero are accepted.
        mapping_fixed = {(0, "x"): 0.0, (0, "y"): -0.0, (0, "rz"): 0}
        mapping_fixed[(0, "rz")] = decimal.Decimal("0")
        accepted = solve_frame_harmonic_2d(
            self.nodes2, self.members2,
            **dict(self.base2, fixed_dofs=mapping_fixed))
        self.assertEqual(accepted.steps[0].displacements_real[0],
                         (0.0, 0.0, 0.0))

        bad_3d_options = [
            ("fixed_dofs", "zmin"),
            ("fixed_dofs", [(0, "w")]),
            ("fixed_dofs", [(99, "x")]),
            ("fixed_dofs", [(True, "x")]),
            ("fixed_dofs", [(0, 6)]),
            ("fixed_dofs", [(0, True)]),
            ("fixed_dofs", {(0, 6): 0.0}),
            ("fixed_dofs", {huge: 0.0}),
            ("fixed_dofs", {(0, "x"): decimal.Decimal("1e-500")}),
            ("frequencies_Hz", []),
            ("frequencies_Hz", [float("nan")]),
            ("frequencies_Hz", list(range(MAX_FREQUENCIES + 1))),
            ("mass_formulation", "rowsum"),
            ("rayleigh_alpha", -1.0),
            ("rayleigh_beta", -huge),
            ("structural_damping", -1e-12),
            ("nodal_forces", {}),
            ("nodal_forces", {(0, "x"): 1.0}),
            ("nodal_forces", {(2, "x"): complex(float("inf"), 0.0)}),
            ("nodal_forces", {(2, "x"): True}),
            ("nodal_forces", {(2, "x"): huge}),
        ]
        for name, value in bad_3d_options:
            with self.subTest(dim3=name, value=type(value).__name__):
                options = dict(self.base3)
                options[name] = value
                with self.assertRaises(ModelError) as caught:
                    solve_frame_harmonic_3d(self.nodes3, self.members3,
                                            **options)
                self.assertLess(len(str(caught.exception)), 300)
        for bad_nodes in (
                [], "bad", [(0.0, 0.0, 0.0)],
                [(0.0, 0.0, 0.0), (math.nan, 0.0, 0.0)],
                [(0.0, 0.0, 0.0), (huge, 0.0, 0.0)]):
            with self.assertRaises(ModelError):
                solve_frame_harmonic_3d(
                    bad_nodes, self.members3, **self.base3)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_frame_harmonic_3d(
                    self.nodes3, bad_members, **self.base3)

    def test_force_aggregation_and_mixed_complex_acceptance(self):
        nodes, members = beam_2d(2)
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        result = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
            nodal_forces={(2, "y"): 100.0, (2, 1): 50.0j})
        self.assertGreater(result.steps[0].max_amplitude, 0.0)
        with self.assertRaises(ModelError):
            solve_frame_harmonic_2d(
                nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
                nodal_forces={(0, "x"): 100.0})
        with self.assertRaises(ModelError):
            solve_frame_harmonic_2d(
                nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
                nodal_forces={})
        with self.assertRaises(ModelError):
            solve_frame_harmonic_2d(
                nodes, members, fixed_dofs=fixed, frequencies_Hz=[0.0],
                nodal_forces={(2, "y"): 1e308, (2, 1): 1e308})

    def test_mechanisms_dense_limit_and_frequency_cap(self):
        self.assertEqual(DENSE_DOF_LIMIT, 120)
        self.assertEqual(MAX_FREQUENCIES, 500)
        nodes, members = beam_2d(2)
        for fixed in (
                (),
                [(0, "x")],
                [(0, "x"), (0, "y")],
                [(0, "x"), (0, "y"), (1, "x")]):
            with self.subTest(fixed=fixed):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_frame_harmonic_2d(
                        nodes, members, fixed_dofs=fixed,
                        frequencies_Hz=[0.0],
                        nodal_forces={(2, "y"): 1.0})
        nodes3, members3 = beam_3d(2)
        for fixed3 in (
                (),
                [(0, "x")],
                [(0, "x"), (0, "y"), (0, "z")],
                [(0, a) for a in range(5)]):
            with self.subTest(fixed3=fixed3):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_frame_harmonic_3d(
                        nodes3, members3, fixed_dofs=fixed3,
                        frequencies_Hz=[0.0],
                        nodal_forces={(2, "y"): 1.0})
        isolated_nodes = [(0.0, 0.0), (1.0, 0.0), (3.0, 0.0)]
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_frame_harmonic_2d(
                isolated_nodes, [members[0]], fixed_dofs=[(0, "x")],
                frequencies_Hz=[0.0], nodal_forces={(1, "x"): 1.0})
        all_fixed = [(node, axis) for node in range(len(nodes))
                     for axis in ("x", "y", "rz")]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_harmonic_2d(
                nodes, members, fixed_dofs=all_fixed,
                frequencies_Hz=[0.0], nodal_forces={(2, "y"): 1.0})
        with self.assertRaisesRegex(ModelError, "120"):
            dense_nodes = [(float(i), 0.0) for i in range(42)]
            dense_members = [
                FrameModalMember2D(i, i + 1, E2, A2, I2, RHO2)
                for i in range(41)
            ]
            solve_frame_harmonic_2d(
                dense_nodes, dense_members, fixed_dofs=[(0, "x"), (0, "y"),
                                                        (0, "rz")],
                frequencies_Hz=[0.0], nodal_forces={(41, "y"): 1.0})
        with self.assertRaisesRegex(ModelError, "120"):
            dense_nodes3 = [(float(i), 0.0, 0.0) for i in range(22)]
            dense_members3 = [
                FrameModalMember3D(
                    i, i + 1, E3, G3, A3, IY3, IZ3, J3, RHO3)
                for i in range(21)
            ]
            solve_frame_harmonic_3d(
                dense_nodes3, dense_members3,
                fixed_dofs=clamp_nodes(0, dofs=6),
                frequencies_Hz=[0.0], nodal_forces={(21, "y"): 1.0})

        # Exactly MAX_FREQUENCIES static steps are accepted and solved.
        sd_nodes, sd_members, sd_fixed = single_dof_2d(
            young=1.0, area=1.0, inertia=1.0, density=1.0)
        result = solve_frame_harmonic_2d(
            sd_nodes, sd_members, fixed_dofs=sd_fixed,
            frequencies_Hz=[0.0] * MAX_FREQUENCIES,
            nodal_forces={(1, "x"): 1.0})
        self.assertEqual(len(result.steps), MAX_FREQUENCIES)
        for step in result.steps:
            self.assertEqual(step.relative_residual, 0.0)
        with self.assertRaisesRegex(ModelError, "500"):
            solve_frame_harmonic_2d(
                sd_nodes, sd_members, fixed_dofs=sd_fixed,
                frequencies_Hz=[0.0] * (MAX_FREQUENCIES + 1),
                nodal_forces={(1, "x"): 1.0})

    def test_astra_tiny_load_and_tiny_frequency_underflow(self):
        # Tiny load is refused even when the corresponding solution would be
        # representable (K = 1e-6, F = 1e-310 -> U = 1e-304).
        nodes2, members2, fixed2 = single_dof_2d(
            young=1e-6, area=1.0, inertia=1e-2, density=1.0)
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                nodes2, members2, fixed_dofs=fixed2, frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1e-310})
        nodes3, members3, fixed3 = single_dof_3d(
            young=1e-6, shear=1e-6, area=1.0, iy=1e-2, iz=1e-2,
            torsion=1e-2, density=1.0)
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_3d(
                nodes3, members3, fixed_dofs=fixed3, frequencies_Hz=[0.0],
                nodal_forces={(1, "x"): 1e-310})

        # omega^2 underflows to zero while omega > 0; frexp/ldexp on
        # omega^2 * M must still recover the dynamic term.
        tiny_frequency = 1e-170 / math.tau
        expected = -1.0 / 3.8e-39
        nodes, members, fixed = single_dof_2d(
            young=2e-40, area=1.0, inertia=1.0e-10, density=1.2e302)
        step = solve_frame_harmonic_2d(
            nodes, members, fixed_dofs=fixed,
            frequencies_Hz=[tiny_frequency],
            nodal_forces={(1, "x"): 1.0}).steps[0]
        self.assertTrue(
            math.isclose(step.displacements_real[1][0], expected,
                         rel_tol=1e-9),
            f"got {step.displacements_real[1][0]}, expected {expected}")
        self.assertLessEqual(step.relative_residual, 1e-8)

        nodes3, members3, fixed3 = single_dof_3d(
            young=2e-40, shear=2e-40, area=1.0, iy=1.0e-10, iz=1.0e-10,
            torsion=1.0e-10, density=1.2e302)
        step3 = solve_frame_harmonic_3d(
            nodes3, members3, fixed_dofs=fixed3,
            frequencies_Hz=[tiny_frequency],
            nodal_forces={(1, "x"): 1.0}).steps[0]
        self.assertTrue(
            math.isclose(step3.displacements_real[1][0], expected,
                         rel_tol=1e-9),
            f"got {step3.displacements_real[1][0]}, expected {expected}")
        self.assertLessEqual(step3.relative_residual, 1e-8)

    def test_astra_complex_overflow_and_subnormal_matrices(self):
        # Huge but finite real and imaginary dynamic entries whose complex
        # modulus overflows f64 must raise SolveFailed, never OverflowError.
        nodes2, members2, fixed2 = single_dof_2d(
            young=1.5e308, area=1.0, inertia=1e-10, density=1.0)
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                nodes2, members2, fixed_dofs=fixed2, frequencies_Hz=[1.0],
                nodal_forces={(1, "x"): 1.0}, structural_damping=1.0)
        nodes3, members3, fixed3 = single_dof_3d(
            young=1.5e308, shear=1.5e308, area=1.0, iy=1e-10,
            iz=1e-10, torsion=1e-10, density=1.0)
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_3d(
                nodes3, members3, fixed_dofs=fixed3, frequencies_Hz=[1.0],
                nodal_forces={(1, "x"): 1.0}, structural_damping=1.0)

        # A non-zero off-diagonal after scaling that falls below the smallest
        # normal f64 must raise SolveFailed for both K and M, in 2D and 3D.
        nodes = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        fixed2 = [
            (0, "x"), (0, "y"), (0, "rz"),
            (1, "y"), (1, "rz"), (2, "y"), (2, "rz"),
        ]
        for label, stiff_member, soft_member in (
                ("K", FrameModalMember2D(0, 1, 1e305, 1.0, 1.0, 1.0),
                 FrameModalMember2D(1, 2, 1e-300, 1.0, 1.0, 1.0)),
                ("M", FrameModalMember2D(0, 1, 1.0, 1.0, 1.0, 1e302),
                 FrameModalMember2D(1, 2, 1.0, 1.0, 1.0, 1e-298))):
            with self.subTest(dim=2, matrix=label):
                with self.assertRaises(SolveFailed):
                    solve_frame_harmonic_2d(
                        nodes, [stiff_member, soft_member],
                        fixed_dofs=fixed2, frequencies_Hz=[0.0],
                        nodal_forces={(1, "x"): 1.0})
        nodes3 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        fixed3 = [
            (0, axis) for axis in range(6)
        ] + [
            (node, axis) for node in (1, 2) for axis in (1, 2, 3, 4, 5)
        ]
        for label, young_a, young_b, rho_a, rho_b in (
                ("K", 1e305, 1e-300, 1.0, 1.0),
                ("M", 1.0, 1.0, 1e302, 1e-298)):
            with self.subTest(dim=3, matrix=label):
                with self.assertRaises(SolveFailed):
                    solve_frame_harmonic_3d(
                        nodes3,
                        [
                            FrameModalMember3D(
                                0, 1, young_a, young_a, 1.0, 1.0, 1.0, 1.0,
                                rho_a),
                            FrameModalMember3D(
                                1, 2, young_b, young_b, 1.0, 1.0, 1.0, 1.0,
                                rho_b),
                        ],
                        fixed_dofs=fixed3, frequencies_Hz=[0.0],
                        nodal_forces={(1, "x"): 1.0})

    def test_astra_regressions_mixed_forces_subnormal_solution_and_3d_cholesky(self):
        # B1: mixed-scale forces (2D, 3D, and single complex force) -> SolveFailed.
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [FrameModalMember2D(0, 1, 1.0, 1.0, 1.0, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 2)],
                frequencies_Hz=[0.0],
                nodal_forces={(1, 0): 1e-170, (1, 1): 1e170})
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [FrameModalMember2D(0, 1, 1.0, 1.0, 1.0, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                frequencies_Hz=[0.0],
                nodal_forces={(1, 0): complex(1e170, 1e-170)})
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [FrameModalMember3D(0, 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)],
                fixed_dofs=[(0, i) for i in range(6)] + [(1, i) for i in range(2, 6)],
                frequencies_Hz=[0.0],
                nodal_forces={(1, 0): 1e-170, (1, 1): 1e170})

        # B2: subnormal rescaled solution (3e-324 -> 5e-324) -> SolveFailed in 2D and 3D.
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [FrameModalMember2D(0, 1, 1e16, 1.0, 1.0, 1.0)],
                fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                frequencies_Hz=[0.0],
                nodal_forces={(1, 0): 3e-308})
        with self.assertRaises(SolveFailed):
            solve_frame_harmonic_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [FrameModalMember3D(0, 1, 1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)],
                fixed_dofs=[(0, i) for i in range(6)] + [(1, i) for i in range(1, 6)],
                frequencies_Hz=[0.0],
                nodal_forces={(1, 0): 3e-308})

        # B3: 3D stiffness singular by rounding must fail before frequency solve.
        with self.assertRaises(ModelError):
            solve_frame_harmonic_3d(
                [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
                [FrameModalMember3D(0, 1, 1.0, 1.0, 1.0, 1e-20, 1e-20, 1.0, 1.0)],
                fixed_dofs=[(0, i) for i in range(6)] + [(1, i) for i in range(2, 6)],
                frequencies_Hz=[1.0],
                nodal_forces={(1, 0): 1.0})


if __name__ == "__main__":
    unittest.main()
