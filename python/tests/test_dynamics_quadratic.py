"""Transient Newmark dynamics of T6, Q8 and T10 quadratic elements."""

import dataclasses
from decimal import Decimal
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.dynamics_quadratic import (  # noqa: E402
    MAX_FREE_DOFS, MAX_STEPS, VTK_QUADRATIC_QUAD,
    VTK_QUADRATIC_TETRA, VTK_QUADRATIC_TRIANGLE, Q8DynamicsResult,
    Q8DynamicsStep, T10DynamicsResult, T10DynamicsStep, T6DynamicsResult,
    T6DynamicsStep, _normalized_matrix, _sv_add, _sv_from_vector,
    _sv_normalize, solve_transient_q8, solve_transient_t10,
    solve_transient_t6)
from catory.errors import ModelError, OutputError, SolveFailed  # noqa: E402
from catory.modal_q8 import solve_modal_q8  # noqa: E402
from catory.modal_t10 import solve_modal_t10  # noqa: E402
from catory.modal_t6 import solve_modal_t6  # noqa: E402
from catory.q8 import MeshQ8, solve_q8  # noqa: E402
from catory.t10 import MeshT10, solve_t10  # noqa: E402
from catory.t6 import MeshT6, solve_t6  # noqa: E402

E = 200e9
NU = 0.3
RHO = 7800.0
THICKNESS = 0.02
AXES_2D = ("x", "y")
AXES_3D = ("x", "y", "z")


def mesh_t6():
    return MeshT6(
        points=(
            (0.0, 0.0), (4.0, 0.0), (0.0, 4.0),
            (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)),
        cells=((0, 1, 2, 3, 4, 5),),
    )


def mesh_q8():
    return MeshQ8(
        points=(
            (0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0),
            (1.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)),
        cells=((0, 1, 2, 3, 4, 5, 6, 7),),
    )


def mesh_t10():
    return MeshT10(
        points=(
            (0.0, 0.0, 0.0), (4.0, 0.0, 0.0),
            (0.0, 4.0, 0.0), (0.0, 0.0, 4.0),
            (2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0),
            (0.0, 0.0, 2.0), (2.0, 0.0, 2.0), (0.0, 2.0, 2.0)),
        cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 9),),
    )


def fixed_t6():
    return [(0, "x"), (0, "y"), (1, "y")]


def fixed_q8():
    return [(0, "x"), (0, "y"), (1, "y")]


def fixed_t10():
    return [
        (0, "x"), (0, "y"), (0, "z"),
        (1, "y"), (1, "z"), (2, "z"),
    ]


def field_from_mode(mode, n_nodes, dim, amplitude=0.001):
    axes = AXES_2D if dim == 2 else AXES_3D
    largest = max(abs(value) for row in mode.displacements for value in row)
    scale = amplitude / largest
    return {
        (node, axes[axis]): scale * mode.displacements[node][axis]
        for node in range(n_nodes) for axis in range(dim)
    }


def max_row_difference(rows_a, rows_b):
    return max(
        abs(a - b)
        for row_a, row_b in zip(rows_a, rows_b)
        for a, b in zip(row_a, row_b)
    )


def solve_t6_base(mesh, fixed, **kwargs):
    options = dict(
        young_Pa=E, poisson=NU, density_kg_m3=RHO,
        thickness_m=THICKNESS, fixed_dofs=fixed,
        dt_s=1e-5, n_steps=1)
    options.update(kwargs)
    return solve_transient_t6(mesh, **options)


def solve_q8_base(mesh, fixed, **kwargs):
    options = dict(
        young_Pa=E, poisson=NU, density_kg_m3=RHO,
        thickness_m=THICKNESS, fixed_dofs=fixed,
        dt_s=1e-5, n_steps=1)
    options.update(kwargs)
    return solve_transient_q8(mesh, **options)


def solve_t10_base(mesh, fixed, **kwargs):
    options = dict(
        young_Pa=E, poisson=NU, density_kg_m3=RHO,
        fixed_dofs=fixed, dt_s=1e-5, n_steps=1)
    options.update(kwargs)
    return solve_transient_t10(mesh, **options)


class FreeVibration(unittest.TestCase):
    def test_t6_consistent_lumped_and_plane_modes(self):
        mesh = mesh_t6()
        fixed = fixed_t6()
        n_nodes = len(mesh.points)
        for plane_stress in (True, False):
            for formulation in ("consistent", "lumped"):
                modal = solve_modal_t6(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    thickness_m=THICKNESS,
                    plane_strain=not plane_stress, fixed_dofs=fixed,
                    n_modes=2, mass_formulation=formulation)
                for mode in modal.modes:
                    with self.subTest(
                            plane_stress=plane_stress,
                            formulation=formulation,
                            mode=mode.mode_index):
                        omega = mode.angular_frequency_rad_s
                        u0 = field_from_mode(mode, n_nodes, 2)
                        dt = 2.0 * math.pi / omega / 100.0
                        n_steps = 50
                        result = solve_t6_base(
                            mesh, fixed, dt_s=dt, n_steps=n_steps,
                            plane_stress=plane_stress,
                            mass_formulation=formulation,
                            initial_displacements=u0)
                        self.assertIsInstance(result, T6DynamicsResult)
                        self.assertIsInstance(
                            result.steps[0], T6DynamicsStep)
                        self.assertEqual(result.dimension, 2)
                        self.assertEqual(result.element_type, "T6")
                        self.assertEqual(result.n_nodes, n_nodes)
                        self.assertEqual(result.n_elements, 1)
                        self.assertEqual(result.n_free_dofs, 9)
                        self.assertEqual(
                            result.mass_formulation, formulation)
                        self.assertEqual(len(result.steps), n_steps + 1)
                        self.assertEqual(
                            [s.step_index for s in result.steps],
                            list(range(n_steps + 1)))
                        self.assertAlmostEqual(
                            result.total_mass_kg,
                            RHO * THICKNESS * 8.0, places=8)
                        self.assertLessEqual(
                            result.max_relative_residual, 1e-8)
                        e0 = result.steps[0].total_energy_J
                        self.assertGreater(e0, 0.0)
                        drift = max(
                            abs(s.total_energy_J - e0) / e0
                            for s in result.steps)
                        self.assertLess(drift, 1e-11)
                        expected = [
                            -omega * omega * value
                            for row in result.steps[0].displacements
                            for value in row]
                        actual = [
                            value
                            for row in result.steps[0].accelerations
                            for value in row]
                        scale = max(abs(v) for v in expected)
                        error = max(
                            abs(a - b) for a, b in zip(actual, expected))
                        self.assertLess(error, 1e-8 * max(scale, 1.0))

    def test_q8_consistent_lumped_and_plane_modes(self):
        mesh = mesh_q8()
        fixed = fixed_q8()
        n_nodes = len(mesh.points)
        for plane_stress in (True, False):
            for formulation in ("consistent", "lumped"):
                modal = solve_modal_q8(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    thickness_m=THICKNESS,
                    plane_strain=not plane_stress, fixed_dofs=fixed,
                    n_modes=2, mass_formulation=formulation)
                for mode in modal.modes:
                    with self.subTest(
                            plane_stress=plane_stress,
                            formulation=formulation,
                            mode=mode.mode_index):
                        omega = mode.angular_frequency_rad_s
                        u0 = field_from_mode(mode, n_nodes, 2)
                        dt = 2.0 * math.pi / omega / 100.0
                        n_steps = 50
                        result = solve_q8_base(
                            mesh, fixed, dt_s=dt, n_steps=n_steps,
                            plane_stress=plane_stress,
                            mass_formulation=formulation,
                            initial_displacements=u0)
                        self.assertIsInstance(result, Q8DynamicsResult)
                        self.assertIsInstance(
                            result.steps[0], Q8DynamicsStep)
                        self.assertEqual(result.dimension, 2)
                        self.assertEqual(result.element_type, "Q8")
                        self.assertEqual(result.n_nodes, n_nodes)
                        self.assertEqual(result.n_elements, 1)
                        self.assertEqual(result.n_free_dofs, 13)
                        self.assertEqual(len(result.steps), n_steps + 1)
                        self.assertAlmostEqual(
                            result.total_mass_kg,
                            RHO * THICKNESS * 4.0, places=8)
                        self.assertLessEqual(
                            result.max_relative_residual, 1e-8)
                        e0 = result.steps[0].total_energy_J
                        self.assertGreater(e0, 0.0)
                        drift = max(
                            abs(s.total_energy_J - e0) / e0
                            for s in result.steps)
                        self.assertLess(drift, 1e-11)
                        expected = [
                            -omega * omega * value
                            for row in result.steps[0].displacements
                            for value in row]
                        actual = [
                            value
                            for row in result.steps[0].accelerations
                            for value in row]
                        scale = max(abs(v) for v in expected)
                        error = max(
                            abs(a - b) for a, b in zip(actual, expected))
                        self.assertLess(error, 1e-8 * max(scale, 1.0))

    def test_t10_consistent_lumped_free_vibration(self):
        mesh = mesh_t10()
        fixed = fixed_t10()
        n_nodes = len(mesh.points)
        for formulation in ("consistent", "lumped"):
            modal = solve_modal_t10(
                mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                fixed_dofs=fixed, n_modes=2,
                mass_formulation=formulation)
            for mode in modal.modes:
                with self.subTest(
                        formulation=formulation,
                        mode=mode.mode_index):
                    omega = mode.angular_frequency_rad_s
                    u0 = field_from_mode(mode, n_nodes, 3)
                    dt = 2.0 * math.pi / omega / 100.0
                    n_steps = 50
                    result = solve_t10_base(
                        mesh, fixed, dt_s=dt, n_steps=n_steps,
                        mass_formulation=formulation,
                        initial_displacements=u0)
                    self.assertIsInstance(result, T10DynamicsResult)
                    self.assertIsInstance(
                        result.steps[0], T10DynamicsStep)
                    self.assertEqual(result.dimension, 3)
                    self.assertEqual(result.element_type, "T10")
                    self.assertEqual(result.n_nodes, n_nodes)
                    self.assertEqual(result.n_elements, 1)
                    self.assertEqual(result.n_free_dofs, 24)
                    self.assertEqual(len(result.steps), n_steps + 1)
                    self.assertAlmostEqual(
                        result.total_mass_kg,
                        RHO * 64.0 / 6.0, places=6)
                    self.assertLessEqual(
                        result.max_relative_residual, 1e-8)
                    e0 = result.steps[0].total_energy_J
                    self.assertGreater(e0, 0.0)
                    drift = max(
                        abs(s.total_energy_J - e0) / e0
                        for s in result.steps)
                    self.assertLess(drift, 1e-11)
                    expected = [
                        -omega * omega * value
                        for row in result.steps[0].displacements
                        for value in row]
                    actual = [
                        value
                        for row in result.steps[0].accelerations
                        for value in row]
                    scale = max(abs(v) for v in expected)
                    error = max(
                        abs(a - b) for a, b in zip(actual, expected))
                    self.assertLess(error, 1e-8 * max(scale, 1.0))


class Physics(unittest.TestCase):
    def test_rayleigh_damping_energy_decay_all_elements(self):
        alpha = 1.0
        beta = 1e-4
        cases = (
            ("T6", mesh_t6(), fixed_t6(), 2, solve_modal_t6,
             solve_t6_base, {"thickness_m": THICKNESS}),
            ("Q8", mesh_q8(), fixed_q8(), 2, solve_modal_q8,
             solve_q8_base, {"thickness_m": THICKNESS}),
            ("T10", mesh_t10(), fixed_t10(), 3, solve_modal_t10,
             solve_t10_base, {}),
        )
        for name, mesh, fixed, dim, modal_fn, solve, kw in cases:
            with self.subTest(element=name):
                mode = modal_fn(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    fixed_dofs=fixed, n_modes=1, **kw).modes[0]
                omega = mode.angular_frequency_rad_s
                zeta = 0.5 * (alpha / omega + beta * omega)
                self.assertLess(zeta, 0.5)
                omega_d = omega * math.sqrt(1.0 - zeta * zeta)
                dt = 2.0 * math.pi / omega_d / 200.0
                n_steps = 600
                initial = field_from_mode(
                    mode, len(mesh.points), dim)
                result = solve(
                    mesh, fixed, dt_s=dt, n_steps=n_steps,
                    initial_displacements=initial,
                    rayleigh_alpha=alpha, rayleigh_beta=beta,
                    **kw)
                self.assertEqual(result.rayleigh_alpha_s_inv, alpha)
                self.assertEqual(result.rayleigh_beta_s, beta)
                self.assertLessEqual(
                    result.max_relative_residual, 1e-8)
                energies = [
                    step.total_energy_J for step in result.steps]
                self.assertTrue(all(
                    later < earlier
                    for earlier, later in zip(energies, energies[1:])))
                self.assertGreater(energies[-1], 0.0)
                axes = AXES_2D if dim == 2 else AXES_3D
                node, axis = max(
                    ((node, axis) for (node, axis), value
                     in initial.items()),
                    key=lambda key: abs(initial[key]))
                axis_index = axes.index(axis)
                initial_value = initial[(node, axis)]
                for period in range(4):
                    step = result.steps[period * 200]
                    expected = math.exp(-zeta * omega * step.time_s)
                    actual = (
                        step.displacements[node][axis_index] / initial_value)
                    self.assertGreater(actual, 0.0)
                    self.assertLess(
                        abs(actual - expected), 2e-2 * expected)

    def test_step_load_overshoot_and_schedules_all_elements(self):
        # T6 axial step load.
        mesh = mesh_t6()
        fixed_t6_step = (
            [(node, "y") for node in range(len(mesh.points))]
            + [(0, "x")])
        loads_t6 = {(1, "x"): 500.0}
        static = solve_t6(
            mesh, young_Pa=E, poisson=NU, thickness_m=THICKNESS,
            fixed_dofs=fixed_t6_step, nodal_forces=loads_t6)
        static_tip = static.displacements[1][0]
        self.assertNotEqual(static_tip, 0.0)
        omega = solve_modal_t6(
            mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
            thickness_m=THICKNESS, fixed_dofs=fixed_t6_step,
            n_modes=1).modes[0].angular_frequency_rad_s
        dt = 2.0 * math.pi / omega / 200.0
        step_result = solve_t6_base(
            mesh, fixed_t6_step, dt_s=dt, n_steps=200,
            nodal_forces=loads_t6)
        self.assertLessEqual(step_result.max_relative_residual, 1e-8)
        history = [
            step.displacements[1][0] for step in step_result.steps]
        overshoot = max(abs(v) for v in history) / abs(static_tip)
        self.assertGreater(overshoot, 1.5)
        self.assertLess(overshoot, 2.1)

        # Q8 axial step load.
        mesh_q = mesh_q8()
        fixed_q8_step = (
            [(node, "y") for node in range(len(mesh_q.points))]
            + [(0, "x")])
        loads_q8 = {(node, "x"): 250.0 for node in (1, 2, 5)}
        static_q = solve_q8(
            mesh_q, young_Pa=E, poisson=NU, thickness_m=THICKNESS,
            fixed_dofs=fixed_q8_step, nodal_forces=loads_q8)
        static_tip_q = static_q.displacements[1][0]
        self.assertNotEqual(static_tip_q, 0.0)
        omega_q = solve_modal_q8(
            mesh_q, young_Pa=E, poisson=NU, density_kg_m3=RHO,
            thickness_m=THICKNESS, fixed_dofs=fixed_q8_step,
            n_modes=1).modes[0].angular_frequency_rad_s
        dt_q = 2.0 * math.pi / omega_q / 200.0
        step_result_q = solve_q8_base(
            mesh_q, fixed_q8_step, dt_s=dt_q, n_steps=200,
            nodal_forces=loads_q8)
        self.assertLessEqual(step_result_q.max_relative_residual, 1e-8)
        history_q = [
            step.displacements[1][0] for step in step_result_q.steps]
        overshoot_q = (
            max(abs(v) for v in history_q) / abs(static_tip_q))
        self.assertGreater(overshoot_q, 1.5)
        self.assertLess(overshoot_q, 2.1)

        # T10 axial step load.
        mesh_10 = mesh_t10()
        fixed_t10_step = (
            [(node, axis) for node in range(len(mesh_10.points))
             for axis in ("y", "z")]
            + [(0, "x")])
        loads_t10 = {(1, "x"): 250.0}
        static_10 = solve_t10(
            mesh_10, young_Pa=E, poisson=NU,
            fixed_dofs=fixed_t10_step, nodal_forces=loads_t10)
        static_tip_10 = static_10.displacements[1][0]
        self.assertNotEqual(static_tip_10, 0.0)
        omega_10 = solve_modal_t10(
            mesh_10, young_Pa=E, poisson=NU, density_kg_m3=RHO,
            fixed_dofs=fixed_t10_step,
            n_modes=1).modes[0].angular_frequency_rad_s
        dt_10 = 2.0 * math.pi / omega_10 / 200.0
        step_result_10 = solve_t10_base(
            mesh_10, fixed_t10_step, dt_s=dt_10, n_steps=200,
            nodal_forces=loads_t10)
        self.assertLessEqual(step_result_10.max_relative_residual, 1e-8)
        history_10 = [
            step.displacements[1][0] for step in step_result_10.steps]
        overshoot_10 = (
            max(abs(v) for v in history_10) / abs(static_tip_10))
        self.assertGreater(overshoot_10, 1.5)
        self.assertLess(overshoot_10, 2.1)

        # Constant and time-varying forces agree across schedules.
        for name, solve, mesh_, fixed_, loads_, om_, dt_ in (
                ("T6", solve_t6_base, mesh, fixed_t6_step,
                 loads_t6, omega, dt),
                ("Q8", solve_q8_base, mesh_q, fixed_q8_step,
                 loads_q8, omega_q, dt_q),
                ("T10", solve_t10_base, mesh_10, fixed_t10_step,
                 loads_t10, omega_10, dt_10)):
            with self.subTest(element=name, schedule="constant"):
                constant = [loads_] * 11
                one = solve(
                    mesh_, fixed_, dt_s=dt_, n_steps=10,
                    nodal_forces=loads_)
                two = solve(
                    mesh_, fixed_, dt_s=dt_, n_steps=10,
                    force_history=constant)
                three = solve(
                    mesh_, fixed_, dt_s=dt_, n_steps=10,
                    force_history=lambda _t, value=loads_: value)
                for other in (two, three):
                    self.assertLess(
                        max_row_difference(
                            one.steps[-1].displacements,
                            other.steps[-1].displacements),
                        1e-12)
            with self.subTest(element=name, schedule="cosine"):
                period = 2.0 * math.pi / om_
                seq = [
                    {
                        key: value * math.cos(
                            2.0 * math.pi * index * dt_ / period)
                        for key, value in loads_.items()
                    }
                    for index in range(11)
                ]
                from_seq = solve(
                    mesh_, fixed_, dt_s=dt_, n_steps=10,
                    force_history=seq)
                from_call = solve(
                    mesh_, fixed_, dt_s=dt_, n_steps=10,
                    force_history=lambda time_s, loads=loads_, period=period: {
                        key: value * math.cos(
                            2.0 * math.pi * time_s / period)
                        for key, value in loads.items()
                    })
                self.assertLess(
                    max_row_difference(
                        from_seq.steps[-1].displacements,
                        from_call.steps[-1].displacements),
                    1e-12)

    def test_translation_invariance_2p52(self):
        shift = float(2 ** 52)
        cases = (
            ("T6", mesh_t6(), MeshT6, fixed_t6(), solve_t6_base,
             {"thickness_m": THICKNESS}, 2,
             {(2, "x"): 0.001, (5, "y"): -0.0005},
             {(2, "x"): 0.02, (5, "y"): -0.01}, True),
            ("Q8", mesh_q8(), MeshQ8, fixed_q8(), solve_q8_base,
             {"thickness_m": THICKNESS}, 2,
             {(4, "x"): 0.001, (5, "y"): -0.0005},
             {(4, "x"): 0.02, (5, "y"): -0.01}, True),
            ("T10", mesh_t10(), MeshT10, fixed_t10(), solve_t10_base,
             {}, 3,
             {(4, "x"): 0.001, (4, "y"): -0.0004, (4, "z"): 0.0007},
             {(4, "x"): 0.01, (4, "y"): 0.02, (4, "z"): -0.015},
             False),
        )
        for name, mesh, mesh_class, fixed, solve, kw, dim, u0, v0, is2d in cases:
            with self.subTest(element=name):
                for formulation in ("consistent", "lumped"):
                    base = solve(
                        mesh, fixed, dt_s=1e-6, n_steps=20,
                        mass_formulation=formulation,
                        initial_displacements=u0,
                        initial_velocities=v0, **kw)
                    self.assertLessEqual(
                        base.max_relative_residual, 1e-8)
                    if is2d:
                        shifted_points = tuple(
                            (x + shift, y - shift)
                            for x, y in mesh.points)
                    else:
                        shifted_points = tuple(
                            (x + shift, y - shift, z + shift)
                            for x, y, z in mesh.points)
                    shifted_mesh = mesh_class(
                        points=shifted_points, cells=mesh.cells)
                    shifted = solve(
                        shifted_mesh, fixed, dt_s=1e-6, n_steps=20,
                        mass_formulation=formulation,
                        initial_displacements=u0,
                        initial_velocities=v0, **kw)
                    self.assertLessEqual(
                        shifted.max_relative_residual, 1e-8)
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


class RefusalsAndContract(unittest.TestCase):
    def test_invalid_options_all_elements(self):
        cases = (
            ("T6", lambda **kw: solve_t6_base(mesh_t6(), fixed_t6(), **kw)),
            ("Q8", lambda **kw: solve_q8_base(mesh_q8(), fixed_q8(), **kw)),
            ("T10", lambda **kw: solve_t10_base(
                mesh_t10(), fixed_t10(), **kw)),
        )
        huge = 10 ** 5000
        common_bad = [
            {"young_Pa": 0.0}, {"young_Pa": -1.0},
            {"young_Pa": math.nan}, {"young_Pa": math.inf},
            {"young_Pa": True}, {"young_Pa": "1"}, {"young_Pa": huge},
            {"poisson": math.nan}, {"poisson": False},
            {"poisson": -1.0}, {"poisson": 0.5},
            {"density_kg_m3": 0.0}, {"density_kg_m3": -3.0},
            {"density_kg_m3": math.inf}, {"density_kg_m3": True},
            {"mass_formulation": "rowsum"}, {"mass_formulation": None},
            {"mass_formulation": 1},
            {"n_steps": 0}, {"n_steps": -1}, {"n_steps": True},
            {"n_steps": 1.5}, {"n_steps": math.nan},
            {"n_steps": MAX_STEPS + 1}, {"n_steps": huge},
            {"dt_s": 0.0}, {"dt_s": -1.0}, {"dt_s": math.nan},
            {"dt_s": math.inf}, {"dt_s": True}, {"dt_s": "1e-5"},
            {"dt_s": 1e-200}, {"dt_s": 1e200},
            {"rayleigh_alpha": -1.0}, {"rayleigh_alpha": math.nan},
            {"rayleigh_alpha": True}, {"rayleigh_alpha": huge},
            {"rayleigh_beta": -1e-6}, {"rayleigh_beta": math.inf},
            {"rayleigh_beta": "0"}, {"rayleigh_beta": huge},
        ]
        for name, solve in cases:
            for case in common_bad:
                with self.subTest(element=name, case=case):
                    with self.assertRaises(ModelError) as caught:
                        solve(**case)
                    self.assertLess(len(str(caught.exception)), 400)
        for name, solve in cases[:2]:
            for case in (
                    {"thickness_m": 0.0}, {"thickness_m": -1.0},
                    {"thickness_m": math.nan}, {"thickness_m": True},
                    {"plane_stress": 1}, {"plane_stress": None}):
                with self.subTest(element=name, case=case):
                    with self.assertRaises(ModelError) as caught:
                        solve(**case)
                    self.assertLess(len(str(caught.exception)), 400)

    def test_fixed_and_initial_field_refusals_before_float(self):
        huge = 10 ** 5000
        cases = (
            ("T6", mesh_t6(), fixed_t6(), 2, solve_t6_base, True),
            ("Q8", mesh_q8(), fixed_q8(), 2, solve_q8_base, True),
            ("T10", mesh_t10(), fixed_t10(), 3, solve_t10_base, False),
        )
        for name, mesh, fixed, dim, solve, is2d in cases:
            axes = AXES_2D if dim == 2 else AXES_3D
            other_axis = "z" if dim == 2 else "w"
            bad_fixed = [
                {(0, "x"): Decimal("1e-500")},
                {(0, "x"): 1e-6}, {(0, "x"): True},
                {(0, "x"): "0"}, {(0, "x"): math.nan},
                {(0, "x"): math.inf}, {(0, "x"): huge},
                [(0, other_axis)], [(True, "x")], [(0, 3)],
                [(99, "x")], [("bad",)], [(0,)], "x",
                ((0, 0, 0),),
            ]
            for bad in bad_fixed:
                with self.subTest(element=name, bad_fixed=bad):
                    with self.assertRaises(ModelError) as caught:
                        solve(mesh, bad, dt_s=1e-6, n_steps=1)
                    self.assertLess(len(str(caught.exception)), 400)
            accepted_fixed = {
                key: Decimal("0E-500") if index == 0 else 0.0
                for index, key in enumerate(fixed)
            }
            accepted = solve(
                mesh, accepted_fixed, dt_s=1e-6, n_steps=1)
            self.assertEqual(len(accepted.steps), 2)
            if is2d:
                free_dof = (2, axes[0])
            else:
                free_dof = (4, axes[0])
            fixed_dof = (0, axes[0])
            bad_options = [
                {"initial_displacements": {fixed_dof: Decimal("1e-500")}},
                {"initial_displacements": {fixed_dof: True}},
                {"initial_velocities": {fixed_dof: 1e-6}},
                {"initial_displacements": {free_dof: math.nan}},
                {"initial_displacements": {free_dof: True}},
                {"initial_displacements": [0.0, 1.0]},
                {"nodal_forces": lambda _t: {}},
                {"nodal_forces": {free_dof: math.inf}},
                {"nodal_forces": {}, "force_history": []},
                {"force_history": []},
                {"force_history": [{}] * 3},
                {"force_history": "bad"},
                {"force_history": [object(), object()]},
            ]
            for options in bad_options:
                with self.subTest(
                        element=name, options=type(options).__name__):
                    with self.assertRaises(ModelError) as caught:
                        solve(mesh, fixed, dt_s=1e-6, n_steps=1, **options)
                    self.assertLess(len(str(caught.exception)), 400)
            result = solve(
                mesh, fixed, dt_s=1e-6, n_steps=1,
                initial_displacements={fixed_dof: 0.0},
                initial_velocities={fixed_dof: Decimal("0")})
            self.assertEqual(len(result.steps), 2)
            with self.assertRaises(ModelError):
                solve(
                    mesh, fixed, dt_s=1e-6, n_steps=1,
                    force_history=lambda _t: [])

    def test_mechanisms_limits_and_inverted_curved_elements(self):
        cases = (
            ("T6", mesh_t6(), fixed_t6(), 2, solve_t6_base,
             {"thickness_m": THICKNESS}),
            ("Q8", mesh_q8(), fixed_q8(), 2, solve_q8_base,
             {"thickness_m": THICKNESS}),
            ("T10", mesh_t10(), fixed_t10(), 3, solve_t10_base, {}),
        )
        for name, mesh, fixed, dim, solve, kw in cases:
            for young in (E, 1e-310):
                with self.subTest(element=name, young=young, case="free"):
                    with self.assertRaisesRegex(
                            ModelError, "mechanism|rigid|definite"):
                        solve(mesh, [], young_Pa=young, **kw)
                with self.subTest(element=name, young=young, case="partial"):
                    partial = [(0, "x")]
                    with self.assertRaisesRegex(
                            ModelError, "mechanism|rigid|definite"):
                        solve(mesh, partial, young_Pa=young, **kw)
            all_fixed = [
                (node, axis) for node in range(len(mesh.points))
                for axis in (AXES_2D if dim == 2 else AXES_3D)]
            with self.subTest(element=name, case="all_fixed"):
                with self.assertRaisesRegex(ModelError, "free DOF"):
                    solve(mesh, all_fixed, **kw)
            with self.subTest(element=name, case="max_steps"):
                with self.assertRaisesRegex(ModelError, str(MAX_STEPS)):
                    solve(mesh, fixed, n_steps=MAX_STEPS + 1, **kw)
            with self.subTest(element=name, case="inverted"):
                if dim == 2:
                    inverted_points = tuple(
                        (-x, y) for x, y in mesh.points)
                    inverted = type(mesh)(
                        points=inverted_points, cells=mesh.cells)
                else:
                    inverted_points = tuple(
                        (x, -y, z) for x, y, z in mesh.points)
                    inverted = type(mesh)(
                        points=inverted_points, cells=mesh.cells)
                with self.assertRaises(ModelError):
                    solve(inverted, fixed, **kw)
            with self.subTest(element=name, case="curved_inverted"):
                if name == "T6":
                    # Curved T6 with a collapsed/inverted mid-edge mapping.
                    curved = MeshT6(
                        points=(
                            (0.0, 0.0), (4.0, 0.0), (0.0, 4.0),
                            (2.0, 0.0), (0.0, 0.0), (0.0, 2.0)),
                        cells=((0, 1, 2, 3, 4, 5),))
                elif name == "Q8":
                    curved = MeshQ8(
                        points=(
                            (0.0, 0.0), (2.0, 0.0),
                            (2.0, 2.0), (0.0, 2.0),
                            (1.337019288583999, 4.099719988535936),
                            (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)),
                        cells=((0, 1, 2, 3, 4, 5, 6, 7),))
                else:
                    # Curved T10 with one edge midpoint pulled across the
                    # opposite face while the four corners stay positive.
                    curved = MeshT10(
                        points=(
                            (0.0, 0.0, 0.0), (4.0, 0.0, 0.0),
                            (0.0, 4.0, 0.0), (0.0, 0.0, 4.0),
                            (-2.0, 0.0, 4.0), (2.0, 2.0, 0.0),
                            (0.0, 2.0, 0.0), (0.0, 0.0, 2.0),
                            (2.0, 0.0, 2.0), (0.0, 2.0, 2.0)),
                        cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 9),))
                with self.assertRaises(ModelError):
                    solve(curved, fixed, **kw)

        self.assertEqual(MAX_FREE_DOFS, 120)
        self.assertEqual(MAX_STEPS, 2000)
        self.assertEqual(VTK_QUADRATIC_TRIANGLE, 22)
        self.assertEqual(VTK_QUADRATIC_QUAD, 23)
        self.assertEqual(VTK_QUADRATIC_TETRA, 24)
        # 6 disconnected T10 elements = 180 DOFs; fixing 18 leaves 162 > 120.
        points = []
        cells = []
        for index in range(6):
            offset = len(points)
            bx = 2.0 * index
            points.extend((
                (bx, 0.0, 0.0), (bx + 2.0, 0.0, 0.0),
                (bx, 2.0, 0.0), (bx, 0.0, 2.0),
                (bx + 1.0, 0.0, 0.0),
                (bx + 1.0, 1.0, 0.0), (bx, 1.0, 0.0),
                (bx, 0.0, 1.0), (bx + 1.0, 0.0, 1.0),
                (bx, 1.0, 1.0)))
            cells.append(tuple(range(offset, offset + 10)))
        with self.assertRaisesRegex(ModelError, str(MAX_FREE_DOFS)):
            solve_transient_t10(
                MeshT10(points=tuple(points), cells=tuple(cells)),
                young_Pa=E, poisson=NU, density_kg_m3=RHO,
                fixed_dofs=(
                    (0, "x"), (0, "y"), (0, "z"),
                    (10, "x"), (10, "y"), (10, "z"),
                    (20, "x"), (20, "y"), (20, "z"),
                    (30, "x"), (30, "y"), (30, "z"),
                    (40, "x"), (40, "y"), (40, "z"),
                    (50, "x"), (50, "y"), (50, "z")),
                dt_s=1e-5, n_steps=1)

    def test_frozen_dataclasses_strict_json_and_huge_counters(self):
        t6_result = solve_t6_base(
            mesh_t6(), fixed_t6(), dt_s=1e-6, n_steps=2,
            initial_displacements={(2, "x"): 0.001})
        q8_result = solve_q8_base(
            mesh_q8(), fixed_q8(), dt_s=1e-6, n_steps=2,
            initial_displacements={(4, "x"): 0.001})
        t10_result = solve_t10_base(
            mesh_t10(), fixed_t10(), dt_s=1e-6, n_steps=2,
            initial_displacements={(4, "x"): 0.001})
        for item, field, value in (
                (t6_result, "n_steps", 0),
                (q8_result.steps[0], "time_s", 0.0),
                (t10_result, "dimension", 2)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)
        expected_keys = {
            "dimension", "element_type", "n_nodes", "n_elements",
            "n_free_dofs", "mass_formulation", "dt_s", "n_steps",
            "rayleigh_alpha_s_inv", "rayleigh_beta_s", "total_mass_kg",
            "max_relative_residual", "steps",
        }
        expected_step_keys = {
            "step_index", "time_s", "displacements", "velocities",
            "accelerations", "kinetic_energy_J", "strain_energy_J",
            "total_energy_J", "relative_residual",
        }
        for result, name, dim, width, nodes in (
                (t6_result, "T6", 2, 2, 6),
                (q8_result, "Q8", 2, 2, 8),
                (t10_result, "T10", 3, 3, 10)):
            with self.subTest(element=name):
                payload = result.to_dict()
                self.assertEqual(set(payload), expected_keys)
                self.assertEqual(
                    set(payload["steps"][0]), expected_step_keys)
                self.assertEqual(payload["element_type"], name)
                self.assertEqual(payload["dimension"], dim)
                self.assertEqual(len(payload["steps"]), 3)
                self.assertEqual(
                    len(payload["steps"][0]["displacements"]), nodes)
                self.assertEqual(
                    len(payload["steps"][0]["displacements"][0]), width)
                encoded = json.dumps(payload, allow_nan=False)
                self.assertEqual(json.loads(encoded), payload)
                huge = 10 ** 5000
                for field_name in (
                        "n_nodes", "n_elements", "n_free_dofs",
                        "n_steps"):
                    with self.assertRaises(ModelError) as caught:
                        dataclasses.replace(
                            result, **{field_name: huge}).to_dict()
                    self.assertLess(len(str(caught.exception)), 300)
                bad_replacements = (
                    {"dimension": 4}, {"dimension": True},
                    {"element_type": "T3"}, {"element_type": None},
                    {"mass_formulation": "rowsum"},
                    {"dt_s": math.nan}, {"dt_s": 0.0},
                    {"dt_s": huge},
                    {"rayleigh_alpha_s_inv": -1.0},
                    {"rayleigh_beta_s": math.inf},
                    {"total_mass_kg": math.inf},
                    {"total_mass_kg": 0.0},
                    {"max_relative_residual": math.nan},
                    {"n_nodes": True}, {"n_steps": True},
                    {"steps": (object(),)}, {"steps": ()},
                    {"n_steps": MAX_STEPS + 1},
                )
                for replacement in bad_replacements:
                    with self.subTest(
                            element=name, replacement=replacement):
                        with self.assertRaises(ModelError):
                            dataclasses.replace(
                                result, **replacement).to_dict()
                bad_steps = (
                    {"step_index": huge},
                    {"step_index": True},
                    {"time_s": math.inf},
                    {"time_s": -1.0},
                    {"kinetic_energy_J": math.nan},
                    {"strain_energy_J": -1.0},
                    {"total_energy_J": math.inf},
                    {"relative_residual": math.nan},
                    {"displacements": ((math.nan,) * width,) * nodes},
                    {"velocities": ((0.0,) * (width + 1),) * nodes},
                    {"accelerations": (math.inf,) * nodes},
                )
                for replacement in bad_steps:
                    with self.subTest(
                            element=name, step=replacement):
                        bad_step = dataclasses.replace(
                            result.steps[0], **replacement)
                        with self.assertRaises(ModelError):
                            bad_step.to_dict()
                bad_result = dataclasses.replace(
                    result, steps=(dataclasses.replace(
                        result.steps[0],
                        displacements=((0.0,) * (width + 1),) * nodes),
                    ) * len(result.steps))
                with self.assertRaises(ModelError):
                    bad_result.to_dict()

        self.assertIs(catory.solve_transient_t6, solve_transient_t6)
        self.assertIs(catory.solve_transient_q8, solve_transient_q8)
        self.assertIs(catory.solve_transient_t10, solve_transient_t10)
        self.assertIs(catory.T6DynamicsResult, T6DynamicsResult)
        self.assertIs(catory.Q8DynamicsStep, Q8DynamicsStep)
        self.assertIs(catory.T10DynamicsResult, T10DynamicsResult)
        self.assertEqual(catory.MAX_FREE_DOFS, 120)
        self.assertEqual(catory.MAX_STEPS, 2000)
        t6_mesh = mesh_t6()
        before_points = tuple(t6_mesh.points)
        before_cells = tuple(t6_mesh.cells)
        solve_t6_base(
            t6_mesh, fixed_t6(), dt_s=1e-6, n_steps=2,
            nodal_forces={(1, "x"): 10.0})
        self.assertEqual(tuple(t6_mesh.points), before_points)
        self.assertEqual(tuple(t6_mesh.cells), before_cells)


class AstraHardeningRegressions(unittest.TestCase):
    def test_mixed_scale_forces_sv_add_and_sv_normalize(self):
        # Direct scaled-vector underflow checks.
        a = 0.75 * (2.0 ** 1000)
        b = 2.0 ** -22
        c = math.nextafter(b, math.inf)
        with self.assertRaises(SolveFailed):
            _sv_add([
                _sv_from_vector([a, c]),
                _sv_from_vector([a, -b]),
            ], "test")
        with self.assertRaises(SolveFailed):
            _sv_normalize([1.0, math.nextafter(0.0, 1.0)], 0, "test")
        with self.assertRaises(SolveFailed):
            _sv_from_vector([1e170, 1e-170])

        cases = (
            ("T6", mesh_t6(), fixed_t6(), (2, "x"), (5, "y"),
             solve_t6_base, {"thickness_m": THICKNESS}),
            ("Q8", mesh_q8(), fixed_q8(), (4, "x"), (5, "y"),
             solve_q8_base, {"thickness_m": THICKNESS}),
            ("T10", mesh_t10(), fixed_t10(), (4, "x"), (4, "y"),
             solve_t10_base, {}),
        )
        for name, mesh, fixed, free_x, free_y, solve, kw in cases:
            with self.subTest(element=name, case="isolated_tiny"):
                isolated = solve(
                    mesh, fixed, young_Pa=1e40, poisson=NU,
                    density_kg_m3=1e40, dt_s=1.0, n_steps=1,
                    nodal_forces={free_x: 1e-170}, **kw)
                accelerations = [
                    value for row in isolated.steps[0].accelerations
                    for value in row]
                self.assertTrue(any(value != 0.0 for value in accelerations))
            with self.subTest(element=name, case="mixed_forces"):
                with self.assertRaises(SolveFailed):
                    solve(
                        mesh, fixed, young_Pa=1e40, poisson=NU,
                        density_kg_m3=1e40, dt_s=1.0, n_steps=1,
                        nodal_forces={
                            free_x: 1e-170, free_y: 1e170}, **kw)
            with self.subTest(element=name, case="sv_add_underflow"):
                with self.assertRaises(SolveFailed):
                    solve(
                        mesh, fixed, young_Pa=1e40, poisson=NU,
                        density_kg_m3=1e40, dt_s=1.0, n_steps=1,
                        mass_formulation="lumped",
                        initial_displacements={free_y: 1e130},
                        nodal_forces={free_x: 1e-170}, **kw)

    def test_subnormal_normalized_matrices_and_off_diagonal_entries(self):
        tiny = math.nextafter(0.0, 1.0)
        # Off-diagonal non-zero subnormal entries must be rejected even when
        # both diagonal entries are well-scaled.
        for matrix in (
                ((1.0, tiny), (tiny, 1.0)),
                ((1.0, tiny), (0.0, 1.0))):
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(
                        SolveFailed, r"entry \(|subnormal|underflow"):
                    _normalized_matrix(matrix, 1.0, "test matrix")
        # Tiny/huge disconnected components make normalized blocks subnormal.
        h = 1e-154
        small_pts = (
            (0.0, 0.0), (h, 0.0), (0.0, h),
            (0.5 * h, 0.0), (0.5 * h, 0.5 * h), (0.0, 0.5 * h))
        big_pts = (
            (0.0, 0.0), (4.0, 0.0), (0.0, 4.0),
            (2.0, 0.0), (2.0, 2.0), (0.0, 2.0))
        points_t6 = small_pts + big_pts
        mesh_t6_two = MeshT6(
            points=points_t6,
            cells=((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11)))
        fixed = (
            [(0, "x"), (0, "y"), (1, "y")]
            + [(6, "x"), (6, "y"), (7, "y")])
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_t6_base(
                mesh_t6_two, fixed, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, thickness_m=1.0,
                dt_s=1e-5, n_steps=1)
        # Tiny/huge disconnected Q8 elements make the mass block subnormal.
        h2 = 1e-154
        small_q8 = (
            (0.0, 0.0), (h2, 0.0), (h2, h2), (0.0, h2),
            (0.5 * h2, 0.0), (h2, 0.5 * h2),
            (0.5 * h2, h2), (0.0, 0.5 * h2))
        big_q8 = tuple(
            (x + 10.0, y + 10.0) for x, y in mesh_q8().points)
        mesh_q8_two = MeshQ8(
            points=small_q8 + big_q8,
            cells=((0, 1, 2, 3, 4, 5, 6, 7),
                   (8, 9, 10, 11, 12, 13, 14, 15)))
        fixed_q8_two = (
            [(0, "x"), (0, "y"), (1, "y")]
            + [(8, "x"), (8, "y"), (9, "y")])
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_q8_base(
                mesh_q8_two, fixed_q8_two, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, thickness_m=1.0,
                dt_s=1e-5, n_steps=1)
        # Tiny/huge disconnected T10 elements make the mass block subnormal.
        h3 = 1e-105
        small_t10 = (
            (0.0, 0.0, 0.0), (h3, 0.0, 0.0),
            (0.0, h3, 0.0), (0.0, 0.0, h3),
            (0.5 * h3, 0.0, 0.0), (0.5 * h3, 0.5 * h3, 0.0),
            (0.0, 0.5 * h3, 0.0), (0.0, 0.0, 0.5 * h3),
            (0.5 * h3, 0.0, 0.5 * h3), (0.0, 0.5 * h3, 0.5 * h3))
        big_t10 = mesh_t10().points
        points_t10 = small_t10 + big_t10
        mesh_t10_two = MeshT10(
            points=points_t10,
            cells=(
                (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
                (10, 11, 12, 13, 14, 15, 16, 17, 18, 19)))
        fixed_t10_two = (
            [(0, "x"), (0, "y"), (0, "z"),
             (1, "y"), (1, "z"), (2, "z")]
            + [(10, "x"), (10, "y"), (10, "z"),
               (11, "y"), (11, "z"), (12, "z")])
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_t10_base(
                mesh_t10_two, fixed_t10_two, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, dt_s=1e-5, n_steps=1)

    def test_tiny_dt_incremental_newmark_energy_2000_steps(self):
        cases = (
            ("T6", solve_t6_base, mesh_t6(), fixed_t6(),
             {"thickness_m": THICKNESS}, {(2, "x"): 0.001}),
            ("Q8", solve_q8_base, mesh_q8(), fixed_q8(),
             {"thickness_m": THICKNESS}, {(4, "x"): 0.001}),
            ("T10", solve_t10_base, mesh_t10(), fixed_t10(),
             {}, {(4, "x"): 0.001}),
        )
        for name, solve, mesh, fixed, kw, initial in cases:
            with self.subTest(element=name):
                result = solve(
                    mesh, fixed, dt_s=2e-7, n_steps=2000,
                    initial_displacements=initial, **kw)
                e0 = result.steps[0].total_energy_J
                drift = max(
                    abs(s.total_energy_J / e0 - 1.0)
                    for s in result.steps)
                self.assertLess(drift, 1e-11)
                self.assertLessEqual(result.max_relative_residual, 1e-8)


class ExportHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for element_type, mesh, fixed, solve, kw, vtk_type, cell_nodes in (
                ("T6", mesh_t6(), fixed_t6(), solve_t6_base,
                 {"thickness_m": THICKNESS}, VTK_QUADRATIC_TRIANGLE, 6),
                ("Q8", mesh_q8(), fixed_q8(), solve_q8_base,
                 {"thickness_m": THICKNESS}, VTK_QUADRATIC_QUAD, 8),
                ("T10", mesh_t10(), fixed_t10(), solve_t10_base,
                 {}, VTK_QUADRATIC_TETRA, 10)):
            result = solve(
                mesh, fixed, dt_s=2e-7, n_steps=3,
                initial_displacements={(0 if element_type == "T10" else
                                         (4 if element_type == "Q8" else 2),
                                        "y"): 0.0},
                nodal_forces={((4 if element_type == "T10" else
                                (4 if element_type == "Q8" else 1)),
                               "x"): 10.0},
                **kw)
            cls.cases.append(
                (element_type, result, mesh, vtk_type, cell_nodes))

    def check_frame(self, frame, element_type, result, mesh, step,
                    vtk_type, cell_nodes):
        root = ET.parse(frame).getroot()
        self.assertEqual(root.tag, "VTKFile")
        self.assertEqual(root.get("type"), "UnstructuredGrid")
        piece = root.find("./UnstructuredGrid/Piece")
        self.assertEqual(
            piece.get("NumberOfPoints"), str(len(mesh.points)))
        self.assertEqual(
            piece.get("NumberOfCells"), str(len(mesh.cells)))
        arrays = {
            node.get("Name"): node
            for node in piece.findall("./Cells/DataArray")}
        self.assertEqual(
            arrays["types"].text.split(),
            [str(vtk_type)] * len(mesh.cells))
        self.assertEqual(
            arrays["offsets"].text.split(),
            [str(cell_nodes * (i + 1)) for i in range(len(mesh.cells))])
        connectivity = tuple(
            map(int, arrays["connectivity"].text.split()))
        self.assertEqual(
            connectivity,
            tuple(node for cell in mesh.cells for node in cell))
        point_data = {
            node.get("Name"): node
            for node in piece.findall("./PointData/DataArray")}
        self.assertEqual(
            set(point_data),
            {"displacement_m", "velocity_m_s", "acceleration_m_s2"})
        expected_arrays = {
            "displacement_m": step.displacements,
            "velocity_m_s": step.velocities,
            "acceleration_m_s2": step.accelerations,
        }
        for name, rows in expected_arrays.items():
            array = point_data[name]
            self.assertEqual(array.get("type"), "Float64")
            self.assertEqual(array.get("NumberOfComponents"), "3")
            flattened = []
            for row in rows:
                flattened.extend(tuple(row) + (0.0,) * (3 - len(row)))
            self.assertEqual(
                list(map(float, array.text.split())), flattened)
        fields = {
            node.get("Name"): float(node.text)
            for node in root.findall(
                "./UnstructuredGrid/FieldData/DataArray")}
        self.assertEqual(
            set(fields),
            {"step", "time_s", "kinetic_energy_J",
             "strain_energy_J", "total_energy_J"})
        self.assertEqual(fields["step"], float(step.step_index))
        self.assertEqual(fields["time_s"], step.time_s)
        self.assertEqual(
            fields["total_energy_J"], step.total_energy_J)
        points = list(map(
            float, piece.find("./Points/DataArray").text.split()))
        expected_points = []
        for point in mesh.points:
            expected_points.extend(
                tuple(point) + (0.0,) * (3 - len(point)))
        self.assertEqual(points, expected_points)

    def test_write_vtu_types_22_23_24_and_atomic(self):
        for element_type, result, mesh, vtk_type, cell_nodes in self.cases:
            with self.subTest(element=element_type), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "frame.vtu"
                before_points = tuple(mesh.points)
                before_cells = tuple(mesh.cells)
                self.assertIsNone(result.write_vtu(mesh, path))
                self.assertEqual(tuple(mesh.points), before_points)
                self.assertEqual(tuple(mesh.cells), before_cells)
                self.assertEqual(
                    sorted(p.name for p in root.iterdir()),
                    ["frame.vtu"])
                self.check_frame(
                    path, element_type, result, mesh,
                    result.steps[-1], vtk_type, cell_nodes)
                for index in (0, 2):
                    result.write_vtu(mesh, path, step_index=index)
                    self.check_frame(
                        path, element_type, result, mesh,
                        result.steps[index], vtk_type, cell_nodes)
                for bad_index in (
                        len(result.steps), -len(result.steps) - 1,
                        True, 1.5):
                    with self.assertRaises(ModelError):
                        result.write_vtu(mesh, path, step_index=bad_index)
                wrong_type = (
                    mesh_q8() if element_type == "T6"
                    else mesh_t6() if element_type == "Q8"
                    else mesh_q8())
                with self.assertRaises(ModelError):
                    result.write_vtu(wrong_type, path)

    def test_write_pvd_frames_sibling_preservation_and_cleanup(self):
        for element_type, result, mesh, vtk_type, cell_nodes in self.cases:
            with self.subTest(element=element_type), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pvd = root / "series.pvd"
                index = result.write_pvd(mesh, pvd)
                self.assertEqual(index, pvd)
                doc = ET.parse(pvd).getroot()
                self.assertEqual(doc.tag, "VTKFile")
                self.assertEqual(doc.get("type"), "Collection")
                self.assertEqual(doc.get("version"), "0.1")
                self.assertEqual(doc.get("byte_order"), "LittleEndian")
                entries = doc.findall("./Collection/DataSet")
                self.assertEqual(len(entries), len(result.steps))
                frame_dirs = set()
                for entry, step in zip(entries, result.steps):
                    self.assertEqual(
                        entry.get("timestep"), repr(float(step.time_s)))
                    self.assertEqual(entry.get("part"), "0")
                    self.assertEqual(entry.get("group"), "")
                    frame = root / entry.get("file")
                    self.assertEqual(frame.parent.parent, root)
                    self.assertTrue(frame.parent.name.startswith(
                        f"{pvd.stem}_vtu_"))
                    frame_dirs.add(frame.parent.name)
                    self.assertTrue(frame.is_file())
                    self.check_frame(
                        frame, element_type, result, mesh, step,
                        vtk_type, cell_nodes)
                self.assertEqual(len(frame_dirs), 1)
                unrelated = root / f"{pvd.stem}_vtu_unrelated"
                unrelated.mkdir()
                result.write_pvd(mesh, pvd)
                new_doc = ET.parse(pvd).getroot()
                new_dirs = {
                    (root / entry.get("file")).parent.name
                    for entry in new_doc.findall("./Collection/DataSet")}
                self.assertEqual(len(new_dirs), 1)
                self.assertTrue(new_dirs.isdisjoint(frame_dirs))
                self.assertTrue(unrelated.exists())
                for old_name in frame_dirs:
                    self.assertFalse((root / old_name).exists())
                target = root / "hard.pvd"
                alias = root / "hard_alias.pvd"
                target.write_text("original", encoding="utf-8")
                os.link(target, alias)
                result.write_pvd(mesh, target)
                self.assertEqual(
                    alias.read_text(encoding="utf-8"), "original")
                self.assertEqual(
                    ET.parse(target).getroot().get("type"), "Collection")

    def test_pvd_never_prefix_globs_sibling_series_or_directories(self):
        element_type, result, mesh, _vtk, _nodes = self.cases[0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result.write_pvd(mesh, root / "a_vtu_b.pvd")
            notes = root / "a_vtu_notes"
            notes.mkdir()
            (notes / "data").write_text("keep", encoding="utf-8")
            result.write_pvd(mesh, root / "a.pvd")
            frame = ET.parse(
                root / "a_vtu_b.pvd").find(".//DataSet").get("file")
            self.assertTrue((root / frame).exists())
            self.assertTrue((notes / "data").exists())
            # Re-exporting a.pvd removes only its own XML-referenced dirs.
            result.write_pvd(mesh, root / "a.pvd")
            self.assertTrue((root / frame).exists())
            self.assertTrue((notes / "data").exists())

    def test_path_hardening_hardlinks_and_export_refusals(self):
        for element_type, result, mesh, vtk_type, cell_nodes in self.cases:
            with self.subTest(element=element_type), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                keep = root / "keep.txt"
                keep.write_text("do not touch", encoding="utf-8")
                link = root / "out.vtu"
                link.symlink_to(keep)
                with self.assertRaisesRegex(
                        ModelError, "symbolic link"):
                    result.write_vtu(mesh, link)
                self.assertEqual(
                    keep.read_text(encoding="utf-8"), "do not touch")
                real_dir = root / "real"
                real_dir.mkdir()
                linked_dir = root / "linked"
                linked_dir.symlink_to(
                    real_dir, target_is_directory=True)
                with self.assertRaisesRegex(
                        ModelError, "symbolic link"):
                    result.write_vtu(mesh, linked_dir / "out.vtu")
                self.assertEqual(list(real_dir.iterdir()), [])
                fifo = root / "pipe.vtu"
                os.mkfifo(fifo)
                with self.assertRaises(ModelError):
                    result.write_vtu(mesh, fifo)
                subdir = root / "dir.vtu"
                subdir.mkdir()
                with self.assertRaises(ModelError):
                    result.write_vtu(mesh, subdir)
                with self.assertRaises(ModelError):
                    result.write_vtu(mesh, root / "bad\x01name.vtu")
                with self.assertRaises(ModelError):
                    result.write_vtu(mesh, root / "bad\x7fname.vtu")
                with self.assertRaises(ModelError):
                    result.write_vtu(mesh, root / "missing" / "out.vtu")
                for lock_target in (
                        Path("/tmp/catory-heavy.lock"),
                        Path("/tmp/./catory-heavy.lock"),
                        Path("/tmp/catory-heavy.lock/sub/out.vtu")):
                    with self.assertRaisesRegex(
                            ModelError, "heavy lock"):
                        result.write_vtu(mesh, lock_target)
                with self.assertRaisesRegex(
                        ModelError, "must not start with '//'"):
                    result.write_vtu(
                        mesh, "/" + str(root / "double.vtu"))
                target = root / "target.vtu"
                alias = root / "alias.vtu"
                target.write_text("original", encoding="utf-8")
                os.link(target, alias)
                result.write_vtu(mesh, target)
                self.assertEqual(
                    alias.read_text(encoding="utf-8"), "original")
                self.assertIn(
                    "VTKFile", target.read_text(encoding="utf-8"))
                with mock.patch(
                        "os.replace", side_effect=OSError("failure")):
                    with self.assertRaises(ModelError):
                        result.write_vtu(mesh, target)
                self.assertIn(
                    "VTKFile", target.read_text(encoding="utf-8"))

                pvd_link = root / "series.pvd"
                pvd_link.symlink_to(keep)
                with self.assertRaisesRegex(
                        ModelError, "symbolic link"):
                    result.write_pvd(mesh, pvd_link)
                self.assertEqual(
                    keep.read_text(encoding="utf-8"), "do not touch")
                dangling = root / "dangling.pvd"
                dangling.symlink_to(root / "missing.pvd")
                with self.assertRaisesRegex(
                        ModelError, "symbolic link"):
                    result.write_pvd(mesh, dangling)
                pvd_fifo = root / "pipe.pvd"
                os.mkfifo(pvd_fifo)
                with self.assertRaises(ModelError):
                    result.write_pvd(mesh, pvd_fifo)
                pvd_dir = root / "dir.pvd"
                pvd_dir.mkdir()
                with self.assertRaises(ModelError):
                    result.write_pvd(mesh, pvd_dir)
                for bad_path in (
                        root / "bad\x01.pvd",
                        root / "missing" / "x.pvd", "", "   ",
                        str(root) + "/"):
                    with self.assertRaises(ModelError):
                        result.write_pvd(mesh, bad_path)
                for lock_target in (
                        Path("/tmp/catory-heavy.lock"),
                        Path("/tmp/./catory-heavy.lock"),
                        Path("/tmp/catory-heavy.lock/series.pvd")):
                    with self.assertRaisesRegex(
                            ModelError, "heavy lock"):
                        result.write_pvd(mesh, lock_target)
                with self.assertRaisesRegex(
                        ModelError, "must not start with '//'"):
                    result.write_pvd(
                        mesh, "/" + str(root / "double.pvd"))
                wrong_mesh = (
                    "mesh", None,
                    mesh_q8() if element_type == "T6" else mesh_t6())
                for bad_mesh in wrong_mesh:
                    with self.assertRaises(ModelError):
                        result.write_pvd(bad_mesh, root / "wrong.pvd")
                self.assertFalse((root / "wrong.pvd").exists())
                # Invalid chronology raises OutputError before creating frames.
                for bad_times in (
                        (0.0, -1.0, 2e-7, 4e-7),
                        (0.0, 2e-7, 2e-7, 4e-7)):
                    bad_steps = tuple(
                        dataclasses.replace(step, time_s=time)
                        for step, time in zip(result.steps, bad_times))
                    bad_result = dataclasses.replace(
                        result, steps=bad_steps)
                    with self.assertRaises(OutputError):
                        bad_result.write_pvd(
                            mesh, root / "bad_time.pvd")
                bad_index = dataclasses.replace(
                    result, steps=(
                        dataclasses.replace(
                            result.steps[0], step_index=1),
                    ) + result.steps[1:])
                with self.assertRaises(OutputError):
                    bad_index.write_pvd(mesh, root / "bad_index.pvd")
                # Failed os.replace leaves the old PVD and frames intact.
                pvd = root / "series2.pvd"
                result.write_pvd(mesh, pvd)
                old_doc = pvd.read_bytes()
                old_dirs = sorted(
                    p.name for p in root.iterdir()
                    if p.is_dir()
                    and p.name.startswith(f"{pvd.stem}_vtu_"))
                with mock.patch(
                        "os.replace", side_effect=OSError("failure")):
                    with self.assertRaises(OSError):
                        result.write_pvd(mesh, pvd)
                self.assertEqual(pvd.read_bytes(), old_doc)
                new_dirs = sorted(
                    p.name for p in root.iterdir()
                    if p.is_dir()
                    and p.name.startswith(f"{pvd.stem}_vtu_"))
                self.assertEqual(new_dirs, old_dirs)
                self.assertFalse(any(
                    p.name.startswith(f".{pvd.name}.")
                    for p in root.iterdir()))


    def test_pvd_cleanup_ownership_hardlink_and_double_slash(self):
        for element_type, result, mesh, _vtk, _nodes in self.cases:
            with self.subTest(element=element_type), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                # Finding 1: an unowned directory referenced by a crafted
                # PVD must not be deleted, even if its name matches the prefix.
                notes = root / "a_vtu_notes"
                notes.mkdir()
                (notes / "keep.txt").write_text("keep", encoding="utf-8")
                (root / "a.pvd").write_text(
                    '<?xml version="1.0"?>'
                    '<VTKFile type="Collection" version="0.1">'
                    '<Collection><DataSet timestep="0.0" group="" part="0" '
                    'file="a_vtu_notes/missing.vtu"/></Collection></VTKFile>',
                    encoding="utf-8")
                result.write_pvd(mesh, root / "a.pvd")
                self.assertTrue(notes.is_dir())
                self.assertEqual(
                    (notes / "keep.txt").read_text(encoding="utf-8"),
                    "keep")

                # Finding 2: overwriting a hardlinked PVD must keep the old
                # frames intact for the surviving backup link.
                target = root / "series.pvd"
                backup = root / "backup.pvd"
                result.write_pvd(mesh, target)
                backup_frames = [
                    root / ds.get("file")
                    for ds in ET.parse(target).findall(".//DataSet")]
                self.assertTrue(backup_frames)
                os.link(target, backup)
                backup_bytes = backup.read_bytes()
                result.write_pvd(mesh, target)
                for frame in backup_frames:
                    self.assertTrue(frame.is_file(), frame)
                    self.assertIn(
                        "VTKFile", frame.read_text(encoding="utf-8"))
                self.assertEqual(backup.read_bytes(), backup_bytes)

                # Finding 3: ordinary //-prefixed paths are rejected.
                for path in (
                        "/" + str(root / "double.vtu"),
                        "/" + str(root / "double.pvd")):
                    with self.assertRaisesRegex(
                            ModelError, "must not start with '//'"):
                        if path.endswith(".vtu"):
                            result.write_vtu(mesh, path)
                        else:
                            result.write_pvd(mesh, path)


if __name__ == "__main__":
    unittest.main()
