"""2D Q4 and 3D H8 transient Newmark dynamics and atomic PVD/VTU export."""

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
from catory.dynamics_q4_h8 import (  # noqa: E402
    DENSE_DOF_LIMIT, MAX_STEPS, VTK_HEXAHEDRON, VTK_QUAD,
    Q4H8DynamicStep, Q4H8TransientResult, solve_transient_h8,
    solve_transient_q4)
from catory.errors import ModelError, OutputError, SolveFailed  # noqa: E402
from catory.h8 import MeshH8, box_h8, solve_h8  # noqa: E402
from catory.modal_h8 import solve_modal_h8  # noqa: E402
from catory.modal_q4 import solve_modal_q4  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4, solve_q4  # noqa: E402

E = 200e9
NU = 0.3
RHO = 7800.0
THICKNESS = 0.02
AXES_2D = ("x", "y")
AXES_3D = ("x", "y", "z")


def mesh_q4():
    return rectangle_q4(2.0, 1.0, 1, 1)


def fixed_q4():
    return [(0, "x"), (0, "y"), (3, "x"), (3, "y")]


def mesh_h8():
    return box_h8(2.0, 1.0, 1.0, 1, 1, 1)


def fixed_h8():
    return [(node, axis) for node in range(4) for axis in AXES_3D]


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


def box_points(lx, ly, lz, ox=0.0, oy=0.0, oz=0.0):
    return (
        (ox, oy, oz), (ox + lx, oy, oz),
        (ox + lx, oy + ly, oz), (ox, oy + ly, oz),
        (ox, oy, oz + lz), (ox + lx, oy, oz + lz),
        (ox + lx, oy + ly, oz + lz), (ox, oy + ly, oz + lz),
    )


def solve_q4_base(mesh, fixed, **kwargs):
    options = dict(
        young_Pa=E, poisson=NU, density_kg_m3=RHO,
        thickness_m=THICKNESS, fixed_dofs=fixed,
        dt_s=1e-6, n_steps=1)
    options.update(kwargs)
    return solve_transient_q4(mesh, **options)


def solve_h8_base(mesh, fixed, **kwargs):
    options = dict(
        young_Pa=E, poisson=NU, density_kg_m3=RHO,
        fixed_dofs=fixed, dt_s=1e-6, n_steps=1)
    options.update(kwargs)
    return solve_transient_h8(mesh, **options)


class FreeVibration(unittest.TestCase):
    def test_q4_plane_stress_and_plane_strain_consistent_and_lumped(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        n_nodes = len(mesh.points)
        for plane_strain in (False, True):
            for formulation in ("consistent", "lumped"):
                modal = solve_modal_q4(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    thickness_m=THICKNESS, plane_strain=plane_strain,
                    fixed_dofs=fixed, n_modes=2,
                    mass_formulation=formulation)
                for mode in modal.modes:
                    with self.subTest(
                            plane_strain=plane_strain,
                            formulation=formulation,
                            mode=mode.mode_index):
                        omega = mode.angular_frequency_rad_s
                        u0 = field_from_mode(mode, n_nodes, 2)
                        dt = 2.0 * math.pi / omega / 100.0
                        n_steps = 50
                        result = solve_q4_base(
                            mesh, fixed, dt_s=dt, n_steps=n_steps,
                            plane_strain=plane_strain,
                            mass_formulation=formulation,
                            initial_displacements=u0)
                        self.assertIsInstance(result, Q4H8TransientResult)
                        self.assertIsInstance(
                            result.steps[0], Q4H8DynamicStep)
                        self.assertEqual(result.dimension, 2)
                        self.assertEqual(result.element_type, "Q4")
                        self.assertEqual(result.n_nodes, n_nodes)
                        self.assertEqual(result.n_elements, 1)
                        self.assertEqual(result.n_free_dofs, 4)
                        self.assertEqual(result.mass_formulation, formulation)
                        self.assertEqual(result.dt_s, dt)
                        self.assertEqual(result.n_steps, n_steps)
                        self.assertEqual(len(result.steps), n_steps + 1)
                        self.assertEqual(
                            [step.step_index for step in result.steps],
                            list(range(n_steps + 1)))
                        self.assertAlmostEqual(
                            result.total_mass_kg,
                            RHO * THICKNESS * 2.0 * 1.0, places=9)
                        self.assertLessEqual(
                            result.max_relative_residual, 1e-8)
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
                                step.kinetic_energy_J
                                + step.strain_energy_J,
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

    def test_h8_consistent_and_lumped_free_vibration(self):
        mesh = mesh_h8()
        fixed = fixed_h8()
        n_nodes = len(mesh.points)
        for formulation in ("consistent", "lumped"):
            modal = solve_modal_h8(
                mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                fixed_dofs=fixed, n_modes=2,
                mass_formulation=formulation)
            for mode in modal.modes:
                with self.subTest(
                        formulation=formulation,
                        mode=mode.mode_index):
                    omega = mode.omega_rad_s
                    u0 = field_from_mode(mode, n_nodes, 3)
                    dt = 2.0 * math.pi / omega / 100.0
                    n_steps = 50
                    result = solve_h8_base(
                        mesh, fixed, dt_s=dt, n_steps=n_steps,
                        mass_formulation=formulation,
                        initial_displacements=u0)
                    self.assertEqual(result.dimension, 3)
                    self.assertEqual(result.element_type, "H8")
                    self.assertEqual(result.n_nodes, n_nodes)
                    self.assertEqual(result.n_elements, 1)
                    self.assertEqual(result.n_free_dofs, 12)
                    self.assertEqual(result.mass_formulation, formulation)
                    self.assertEqual(len(result.steps), n_steps + 1)
                    self.assertEqual(
                        [step.step_index for step in result.steps],
                        list(range(n_steps + 1)))
                    self.assertAlmostEqual(
                        result.total_mass_kg, RHO * 2.0 * 1.0 * 1.0,
                        places=9)
                    self.assertLessEqual(
                        result.max_relative_residual, 1e-8)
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


class Physics(unittest.TestCase):
    def test_rayleigh_damping_exponential_decay_q4_and_h8(self):
        alpha = 1.0
        beta = 1e-4
        for dim in (2, 3):
            if dim == 2:
                mesh = mesh_q4()
                fixed = fixed_q4()
                mode = solve_modal_q4(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    thickness_m=THICKNESS, fixed_dofs=fixed,
                    n_modes=1).modes[0]
                n_nodes = len(mesh.points)
                axes = AXES_2D
                solve = lambda **kw: solve_q4_base(
                    mesh, fixed, **kw)
                omega = mode.angular_frequency_rad_s
            else:
                mesh = mesh_h8()
                fixed = fixed_h8()
                mode = solve_modal_h8(
                    mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
                    fixed_dofs=fixed, n_modes=1).modes[0]
                n_nodes = len(mesh.points)
                axes = AXES_3D
                solve = lambda **kw: solve_h8_base(
                    mesh, fixed, **kw)
                omega = mode.omega_rad_s
            with self.subTest(dimension=dim):
                zeta = 0.5 * (alpha / omega + beta * omega)
                self.assertLess(zeta, 0.5)
                omega_d = omega * math.sqrt(1.0 - zeta * zeta)
                dt = 2.0 * math.pi / omega_d / 200.0
                n_steps = 600
                initial = field_from_mode(mode, n_nodes, dim)
                result = solve(
                    dt_s=dt, n_steps=n_steps,
                    initial_displacements=initial,
                    rayleigh_alpha=alpha, rayleigh_beta=beta)
                self.assertEqual(result.rayleigh_alpha_s_inv, alpha)
                self.assertEqual(result.rayleigh_beta_s, beta)
                self.assertLessEqual(result.max_relative_residual, 1e-8)
                energies = [step.total_energy_J for step in result.steps]
                self.assertTrue(all(
                    later < earlier
                    for earlier, later in zip(energies, energies[1:])))
                self.assertGreater(energies[-1], 0.0)
                node, axis = max(
                    ((node, axis) for (node, axis), value in initial.items()),
                    key=lambda key: abs(initial[key]))
                axis_index = axes.index(axis)
                initial_value = initial[(node, axis)]
                for period in range(4):
                    step = result.steps[period * 200]
                    expected = math.exp(-zeta * omega * step.time_s)
                    actual = step.displacements[node][axis_index] / initial_value
                    self.assertGreater(actual, 0.0)
                    self.assertLess(
                        abs(actual - expected), 2e-2 * expected)

    def test_step_load_overshoot_and_force_history_schedules(self):
        # 2D Q4 axial step load.
        mesh = mesh_q4()
        fixed = (
            [(node, "y") for node in range(4)]
            + [(0, "x"), (3, "x")])
        loads = {(1, "x"): 500.0, (2, "x"): 500.0}
        static = solve_q4(
            mesh, young_Pa=E, poisson=NU, thickness_m=THICKNESS,
            fixed_dofs=fixed, nodal_forces=loads)
        static_tip = static.displacements[1][0]
        self.assertNotEqual(static_tip, 0.0)
        omega = solve_modal_q4(
            mesh, young_Pa=E, poisson=NU, density_kg_m3=RHO,
            thickness_m=THICKNESS, fixed_dofs=fixed,
            n_modes=1).modes[0].angular_frequency_rad_s
        dt = 2.0 * math.pi / omega / 200.0
        step_result = solve_q4_base(
            mesh, fixed, dt_s=dt, n_steps=200, nodal_forces=loads)
        self.assertLessEqual(step_result.max_relative_residual, 1e-8)
        history = [step.displacements[1][0] for step in step_result.steps]
        overshoot = max(abs(value) for value in history) / abs(static_tip)
        self.assertGreater(overshoot, 1.9)
        self.assertLess(overshoot, 2.05)

        # 3D H8 axial step load.
        mesh3 = mesh_h8()
        fixed3 = (
            [(node, axis) for node in range(8) for axis in ("y", "z")]
            + [(node, "x") for node in (0, 3, 4, 7)])
        loads3 = {(node, "x"): 250.0 for node in (1, 2, 5, 6)}
        static3 = solve_h8(
            mesh3, young_Pa=E, poisson=NU, fixed_dofs=fixed3,
            nodal_forces=loads3)
        static_tip3 = static3.displacements[1][0]
        self.assertNotEqual(static_tip3, 0.0)
        omega3 = solve_modal_h8(
            mesh3, young_Pa=E, poisson=NU, density_kg_m3=RHO,
            fixed_dofs=fixed3, n_modes=1).modes[0].omega_rad_s
        dt3 = 2.0 * math.pi / omega3 / 200.0
        step_result3 = solve_h8_base(
            mesh3, fixed3, dt_s=dt3, n_steps=200, nodal_forces=loads3)
        self.assertLessEqual(step_result3.max_relative_residual, 1e-8)
        history3 = [
            step.displacements[1][0] for step in step_result3.steps]
        overshoot3 = max(abs(value) for value in history3) / abs(static_tip3)
        self.assertGreater(overshoot3, 1.9)
        self.assertLess(overshoot3, 2.05)

        # Constant and time-varying sequence/callable schedules agree.
        sequence_steps = 10
        for dim in (2, 3):
            if dim == 2:
                mesh_ = mesh
                fixed_ = fixed
                loads_ = loads
                om_ = omega
                solve_ = lambda **kw: solve_q4_base(mesh_, fixed_, **kw)
            else:
                mesh_ = mesh3
                fixed_ = fixed3
                loads_ = loads3
                om_ = omega3
                solve_ = lambda **kw: solve_h8_base(mesh_, fixed_, **kw)
            with self.subTest(dimension=dim, schedule="constant"):
                constant_sequence = [loads_] * (sequence_steps + 1)
                constant_nodal = solve_(
                    dt_s=dt, n_steps=sequence_steps, nodal_forces=loads_)
                constant_list = solve_(
                    dt_s=dt, n_steps=sequence_steps,
                    force_history=constant_sequence)
                constant_callable = solve_(
                    dt_s=dt, n_steps=sequence_steps,
                    force_history=lambda _time, value=loads_: value)
                for other in (constant_list, constant_callable):
                    self.assertLess(
                        max_row_difference(
                            constant_nodal.steps[-1].displacements,
                            other.steps[-1].displacements),
                        1e-12)
            with self.subTest(dimension=dim, schedule="cosine"):
                period = 2.0 * math.pi / om_
                history = [
                    {
                        key: value * math.cos(
                            2.0 * math.pi * index * dt / period)
                        for key, value in loads_.items()
                    }
                    for index in range(sequence_steps + 1)
                ]
                from_sequence = solve_(
                    dt_s=dt, n_steps=sequence_steps,
                    force_history=history)
                from_callable = solve_(
                    dt_s=dt, n_steps=sequence_steps,
                    force_history=lambda time_s, loads=loads_, period=period: {
                        key: value * math.cos(2.0 * math.pi * time_s / period)
                        for key, value in loads.items()
                    })
                self.assertLess(
                    max_row_difference(
                        from_sequence.steps[-1].displacements,
                        from_callable.steps[-1].displacements),
                    1e-12)
                self.assertGreater(
                    max(
                        abs(row[0])
                        for step in from_sequence.steps
                        for row in step.displacements),
                    0.0)

    def test_translation_invariance_2d_and_3d(self):
        shift = float(2 ** 52)
        mesh = mesh_q4()
        fixed = fixed_q4()
        mesh3 = mesh_h8()
        fixed3 = fixed_h8()
        for formulation in ("consistent", "lumped"):
            with self.subTest(dimension=2, formulation=formulation):
                u0 = {(1, "x"): 0.001, (1, "y"): -0.0005}
                v0 = {(1, "x"): 0.02, (1, "y"): -0.01}
                base = solve_q4_base(
                    mesh, fixed, dt_s=1e-6, n_steps=20,
                    mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(base.max_relative_residual, 1e-8)
                shifted_mesh = MeshQ4(
                    points=tuple((x + shift, y - shift)
                                 for x, y in mesh.points),
                    cells=mesh.cells)
                shifted = solve_q4_base(
                    shifted_mesh, fixed, dt_s=1e-6, n_steps=20,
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
                            base_step.velocities, shifted_step.velocities),
                        1e-12)
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - shifted.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-10)

            with self.subTest(dimension=3, formulation=formulation):
                u0 = {
                    (4, "x"): 0.001, (4, "y"): -0.0004,
                    (4, "z"): 0.0007,
                }
                v0 = {(4, "x"): 0.01, (4, "y"): 0.02, (4, "z"): -0.015}
                base = solve_h8_base(
                    mesh3, fixed3, dt_s=1e-6, n_steps=20,
                    mass_formulation=formulation,
                    initial_displacements=u0, initial_velocities=v0)
                self.assertLessEqual(base.max_relative_residual, 1e-8)
                shifted_mesh = MeshH8(
                    points=tuple((x + shift, y - shift, z + shift)
                                 for x, y, z in mesh3.points),
                    cells=mesh3.cells)
                shifted = solve_h8_base(
                    shifted_mesh, fixed3, dt_s=1e-6, n_steps=20,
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
                            base_step.velocities, shifted_step.velocities),
                        1e-12)
                self.assertLess(
                    abs(base.steps[-1].total_energy_J
                        - shifted.steps[-1].total_energy_J)
                    / base.steps[-1].total_energy_J,
                    1e-10)


class RefusalsAndContract(unittest.TestCase):
    def test_invalid_options_q4_and_h8(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        huge = 10 ** 5000
        q4_cases = [
            {"young_Pa": 0.0}, {"young_Pa": -1.0},
            {"young_Pa": math.nan}, {"young_Pa": math.inf},
            {"young_Pa": True}, {"young_Pa": "1"}, {"young_Pa": huge},
            {"poisson": math.nan}, {"poisson": False},
            {"poisson": -1.0}, {"poisson": 0.5},
            {"density_kg_m3": 0.0}, {"density_kg_m3": -3.0},
            {"density_kg_m3": math.inf}, {"density_kg_m3": True},
            {"thickness_m": 0.0}, {"thickness_m": -1.0},
            {"thickness_m": math.nan}, {"thickness_m": True},
            {"plane_strain": 1}, {"plane_strain": None},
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
        for case in q4_cases:
            with self.subTest(case=case):
                with self.assertRaises(ModelError) as caught:
                    solve_q4_base(mesh, fixed, **case)
                self.assertLess(len(str(caught.exception)), 400)
        h8_cases = [
            {"young_Pa": 0.0}, {"young_Pa": math.inf},
            {"young_Pa": True}, {"young_Pa": huge},
            {"poisson": -1.5}, {"poisson": 0.5},
            {"poisson": math.nan}, {"poisson": False},
            {"density_kg_m3": 0.0}, {"density_kg_m3": math.nan},
            {"density_kg_m3": True},
            {"mass_formulation": "rowsum"}, {"mass_formulation": None},
            {"n_steps": 0}, {"n_steps": True}, {"n_steps": 1.5},
            {"n_steps": MAX_STEPS + 1}, {"n_steps": huge},
            {"dt_s": 0.0}, {"dt_s": math.nan}, {"dt_s": math.inf},
            {"dt_s": True}, {"dt_s": 1e-200}, {"dt_s": 1e200},
            {"rayleigh_alpha": -1.0}, {"rayleigh_alpha": math.inf},
            {"rayleigh_beta": -1.0}, {"rayleigh_beta": True},
        ]
        for case in h8_cases:
            with self.subTest(dimension=3, case=case):
                with self.assertRaises(ModelError) as caught:
                    solve_h8_base(mesh_h8(), fixed_h8(), **case)
                self.assertLess(len(str(caught.exception)), 400)

    def test_fixed_and_initial_field_refusals_before_float(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        mesh3 = mesh_h8()
        fixed3 = fixed_h8()
        huge = 10 ** 5000
        for dim, mesh_, fixed_ in ((2, mesh, fixed), (3, mesh3, fixed3)):
            axes = AXES_2D if dim == 2 else AXES_3D
            other_axis = "z" if dim == 2 else "w"
            solve = (
                (lambda **kw: solve_q4_base(mesh, fixed, **kw))
                if dim == 2 else
                (lambda **kw: solve_h8_base(mesh3, fixed3, **kw)))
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
                with self.subTest(dim=dim, bad_fixed=bad):
                    with self.assertRaises(ModelError) as caught:
                        solve(fixed_dofs=bad, dt_s=1e-6, n_steps=1)
                    self.assertLess(len(str(caught.exception)), 400)
            accepted_fixed = {
                key: Decimal("0E-500") if index == 0 else 0.0
                for index, key in enumerate(fixed_)
            }
            accepted = solve(
                fixed_dofs=accepted_fixed, dt_s=1e-6, n_steps=1)
            self.assertEqual(len(accepted.steps), 2)

            free_dof = (4, axes[0]) if dim == 3 else (1, axes[0])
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
                with self.subTest(dim=dim, options=type(options).__name__):
                    with self.assertRaises(ModelError) as caught:
                        solve(dt_s=1e-6, n_steps=1, **options)
                    self.assertLess(len(str(caught.exception)), 400)
            result = solve(
                dt_s=1e-6, n_steps=1,
                initial_displacements={fixed_dof: 0.0},
                initial_velocities={fixed_dof: Decimal("0")})
            self.assertEqual(len(result.steps), 2)
            with self.assertRaises(ModelError):
                solve(
                    dt_s=1e-6, n_steps=1,
                    force_history=lambda _t: [])

    def test_mechanisms_dense_limits_and_max_steps(self):
        mesh = mesh_q4()
        mesh3 = mesh_h8()
        for young in (E, 1e-310):
            with self.subTest(element="Q4", young=young):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_q4_base(mesh, [], young_Pa=young)
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_q4_base(
                        mesh, [(0, "x")], young_Pa=young)
            with self.subTest(element="H8", young=young):
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_h8_base(mesh3, [], young_Pa=young)
                with self.assertRaisesRegex(
                        ModelError, "mechanism|rigid|definite"):
                    solve_h8_base(
                        mesh3, [(0, "x"), (0, "y"), (0, "z")],
                        young_Pa=young)
        all_fixed_q4 = [
            (node, axis) for node in range(4) for axis in AXES_2D]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_q4_base(mesh, all_fixed_q4)
        all_fixed_h8 = [
            (node, axis) for node in range(8) for axis in AXES_3D]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_h8_base(mesh3, all_fixed_h8)

        many_q4 = rectangle_q4(1.0, 1.0, 123, 1)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_q4_base(
                many_q4, [(0, "x"), (0, "y")])
        many_h8 = box_h8(1.0, 1.0, 1.0, 20, 1, 1)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_h8_base(
                many_h8, [(0, "x"), (0, "y"), (0, "z")])
        with self.assertRaisesRegex(ModelError, str(MAX_STEPS)):
            solve_q4_base(mesh, fixed_q4(), n_steps=MAX_STEPS + 1)
        huge = 10 ** 5000
        with self.assertRaises(ModelError) as caught:
            solve_q4_base(mesh, fixed_q4(), n_steps=huge)
        self.assertLess(len(str(caught.exception)), 300)
        self.assertEqual(DENSE_DOF_LIMIT, 240)
        self.assertEqual(MAX_STEPS, 2000)
        self.assertEqual(VTK_QUAD, 9)
        self.assertEqual(VTK_HEXAHEDRON, 12)

    def test_frozen_dataclasses_strict_json_and_huge_counters(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        result = solve_q4_base(
            mesh, fixed, dt_s=1e-6, n_steps=2,
            initial_displacements={(1, "x"): 0.001})
        result3 = solve_h8_base(
            mesh_h8(), fixed_h8(), dt_s=1e-6, n_steps=1)
        for item, field, value in (
                (result, "n_steps", 0),
                (result.steps[0], "time_s", 0.0),
                (result3, "dimension", 2)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dimension", "element_type", "n_nodes", "n_elements",
            "n_free_dofs", "mass_formulation", "dt_s", "n_steps",
            "rayleigh_alpha_s_inv", "rayleigh_beta_s", "total_mass_kg",
            "max_relative_residual", "steps",
        })
        self.assertEqual(set(payload["steps"][0]), {
            "step_index", "time_s", "displacements", "velocities",
            "accelerations", "kinetic_energy_J", "strain_energy_J",
            "total_energy_J", "relative_residual",
        })
        self.assertEqual(payload["element_type"], "Q4")
        self.assertEqual(payload["dimension"], 2)
        self.assertEqual(len(payload["steps"]), 3)
        self.assertEqual(len(payload["steps"][0]["displacements"]), 4)
        self.assertEqual(len(payload["steps"][0]["displacements"][0]), 2)
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        payload3 = result3.to_dict()
        self.assertEqual(payload3["dimension"], 3)
        self.assertEqual(payload3["element_type"], "H8")
        self.assertEqual(len(payload3["steps"][0]["displacements"][0]), 3)
        self.assertEqual(
            json.loads(json.dumps(payload3, allow_nan=False)), payload3)

        huge = 10 ** 5000
        for field_name in (
                "n_nodes", "n_elements", "n_free_dofs", "n_steps"):
            with self.subTest(field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        result, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        for replacement in (
                {"dimension": 4}, {"dimension": True},
                {"element_type": "T3"}, {"element_type": None},
                {"element_type": "H8"},
                {"mass_formulation": "rowsum"},
                {"dt_s": math.nan}, {"dt_s": 0.0}, {"dt_s": huge},
                {"rayleigh_alpha_s_inv": -1.0},
                {"rayleigh_beta_s": math.inf},
                {"total_mass_kg": math.inf}, {"total_mass_kg": 0.0},
                {"max_relative_residual": math.nan},
                {"n_nodes": True}, {"n_steps": True},
                {"steps": (object(),)}, {"steps": ()}):
            with self.assertRaises(ModelError):
                dataclasses.replace(result, **replacement).to_dict()
        with self.assertRaises(ModelError) as caught:
            dataclasses.replace(
                result.steps[0], step_index=huge).to_dict()
        self.assertLess(len(str(caught.exception)), 300)
        for replacement in (
                {"step_index": True}, {"time_s": math.inf},
                {"time_s": -1.0}, {"kinetic_energy_J": math.nan},
                {"strain_energy_J": -1.0},
                {"total_energy_J": math.inf},
                {"relative_residual": math.nan},
                {"displacements": ((math.nan, 0.0),) * 4},
                {"velocities": ((0.0, 0.0, 0.0),) * 4},
                {"accelerations": (math.inf,) * 4}):
            with self.assertRaises(ModelError):
                dataclasses.replace(
                    result.steps[0], **replacement).to_dict()
        with self.assertRaises(ModelError):
            dataclasses.replace(
                result, steps=(dataclasses.replace(
                    result.steps[0],
                    displacements=((0.0, 0.0, 0.0),) * 4),) * 3,
            ).to_dict()

        # Package re-exports and unmodified inputs.
        self.assertIs(catory.solve_transient_q4, solve_transient_q4)
        self.assertIs(catory.solve_transient_h8, solve_transient_h8)
        self.assertIs(catory.Q4H8TransientResult, Q4H8TransientResult)
        self.assertIs(catory.Q4H8DynamicStep, Q4H8DynamicStep)
        self.assertEqual(catory.VTK_QUAD, 9)
        self.assertEqual(catory.VTK_HEXAHEDRON, 12)
        self.assertEqual(catory.DENSE_DOF_LIMIT, 240)
        self.assertEqual(catory.MAX_STEPS, 2000)
        points_before = tuple(mesh.points)
        cells_before = tuple(mesh.cells)
        solve_q4_base(
            mesh, fixed, dt_s=1e-6, n_steps=2,
            nodal_forces={(1, "x"): 10.0})
        self.assertEqual(tuple(mesh.points), points_before)
        self.assertEqual(tuple(mesh.cells), cells_before)


class AstraHardeningRegressions(unittest.TestCase):
    def test_mixed_scale_forces_and_sv_add_underflow(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        mesh3 = mesh_h8()
        fixed3 = fixed_h8()
        for dim, mesh_, fixed_, free_x, free_y in (
                (2, mesh, fixed, (1, "x"), (1, "y")),
                (3, mesh3, fixed3, (4, "x"), (4, "y"))):
            solve = (
                (lambda **kw: solve_q4_base(mesh, fixed, **kw))
                if dim == 2 else
                (lambda **kw: solve_h8_base(mesh3, fixed3, **kw)))
            with self.subTest(dimension=dim, case="isolated_tiny"):
                isolated = solve(
                    young_Pa=1e40, poisson=NU, density_kg_m3=1e40,
                    dt_s=1.0, n_steps=1,
                    nodal_forces={free_x: 1e-170})
                accelerations = [
                    value for row in isolated.steps[0].accelerations
                    for value in row
                ]
                self.assertTrue(any(value != 0.0 for value in accelerations))
            with self.subTest(dimension=dim, case="mixed_forces"):
                with self.assertRaises(SolveFailed):
                    solve(
                        young_Pa=1e40, poisson=NU, density_kg_m3=1e40,
                        dt_s=1.0, n_steps=1,
                        nodal_forces={
                            free_x: 1e-170, free_y: 1e170,
                        })
            with self.subTest(dimension=dim, case="sv_add_underflow"):
                with self.assertRaises(SolveFailed):
                    solve(
                        young_Pa=1e40, poisson=NU, density_kg_m3=1e40,
                        dt_s=1.0, n_steps=1,
                        mass_formulation="lumped",
                        initial_displacements={free_y: 1e130},
                        nodal_forces={free_x: 1e-170})

    def test_extreme_homogeneous_scale_and_subnormal_matrices(self):
        mesh = mesh_q4()
        fixed = fixed_q4()
        mesh3 = mesh_h8()
        fixed3 = fixed_h8()
        for dim, mesh_, fixed_, free in (
                (2, mesh, fixed, (1, "x")),
                (3, mesh3, fixed3, (4, "x"))):
            with self.subTest(dimension=dim, case="tiny_material"):
                if dim == 2:
                    result = solve_q4_base(
                        mesh_, fixed_, young_Pa=1e-170, poisson=NU,
                        density_kg_m3=1e-170, thickness_m=1.0,
                        dt_s=1e-3, n_steps=2,
                        initial_displacements={free: 1e-3},
                        initial_velocities={(free[0], "y"): 1e-2})
                else:
                    result = solve_h8_base(
                        mesh_, fixed_, young_Pa=1e-170, poisson=NU,
                        density_kg_m3=1e-170, dt_s=1e-3, n_steps=2,
                        initial_displacements={free: 1e-3},
                        initial_velocities={(free[0], "y"): 1e-2})
                self.assertGreater(result.total_mass_kg, 0.0)
                self.assertTrue(math.isfinite(result.total_mass_kg))
                energy = result.steps[0].total_energy_J
                self.assertGreater(energy, 0.0)
                self.assertTrue(math.isfinite(energy))
                self.assertLessEqual(result.max_relative_residual, 1e-8)

        # Subnormal normalized mass from two disconnected components with a
        # huge size ratio (same uniform material).
        l_big = 1e120
        l_small = 1e-35
        points_q4 = (
            (0.0, 0.0), (l_small, 0.0),
            (l_small, l_small), (0.0, l_small),
            (1.0, 1.0), (1.0 + l_big, 1.0),
            (1.0 + l_big, 1.0 + l_big), (1.0, 1.0 + l_big),
        )
        mesh_m = MeshQ4(
            points=points_q4, cells=((0, 1, 2, 3), (4, 5, 6, 7)))
        fixed_m = [
            (0, "x"), (0, "y"), (1, "y"),
            (4, "x"), (4, "y"), (5, "y"),
        ]
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_q4_base(
                mesh_m, fixed_m, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, thickness_m=1.0,
                dt_s=1e-5, n_steps=1)

        # Subnormal normalized stiffness: a very thin H8 element whose
        # transverse stiffness is ~1/h while in-plane stiffness is ~h.
        h = 1.3e-154
        points_h = (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (1.0, h, 0.0), (0.0, h, 0.0),
            (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
            (1.0, h, 1.0), (0.0, h, 1.0),
        )
        mesh_k = MeshH8(points=points_h, cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        fixed_k = [
            (node, axis) for node in (0, 1, 4, 5)
            for axis in AXES_3D]
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_h8_base(
                mesh_k, fixed_k, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, dt_s=1e-5, n_steps=1)

        # Subnormal normalized mass in 3D: a small thin plate beside a huge
        # cube; the stiffness ratio stays well above the pivot floor.
        points_m3 = (
            box_points(1e-5, 1e-5, 1e-82)
            + box_points(1e80, 1e80, 1e80, ox=-1e80 - 1.0))
        mesh_m3 = MeshH8(
            points=points_m3,
            cells=((0, 1, 2, 3, 4, 5, 6, 7),
                   (8, 9, 10, 11, 12, 13, 14, 15)))
        fixed_m3 = [
            (node, axis)
            for node in (0, 1, 2, 3, 8, 9, 10, 11)
            for axis in AXES_3D]
        with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
            solve_h8_base(
                mesh_m3, fixed_m3, young_Pa=1.0, poisson=NU,
                density_kg_m3=1.0, dt_s=1e-5, n_steps=1)


class ExportHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh2 = mesh_q4()
        cls.fixed2 = fixed_q4()
        cls.result2 = solve_q4_base(
            cls.mesh2, cls.fixed2, dt_s=1e-6, n_steps=3,
            initial_displacements={(1, "x"): 1e-4},
            nodal_forces={(2, "x"): 10.0})
        cls.mesh3 = mesh_h8()
        cls.fixed3 = fixed_h8()
        cls.result3 = solve_h8_base(
            cls.mesh3, cls.fixed3, dt_s=1e-6, n_steps=3,
            initial_displacements={(4, "x"): 1e-4},
            nodal_forces={(5, "x"): 10.0})
        cls.cases = (
            (cls.result2, cls.mesh2, 2, 4, VTK_QUAD),
            (cls.result3, cls.mesh3, 3, 8, VTK_HEXAHEDRON),
        )

    def check_frame(self, frame, result, mesh, step, vtk_type):
        root = ET.parse(frame).getroot()
        self.assertEqual(root.tag, "VTKFile")
        self.assertEqual(root.get("type"), "UnstructuredGrid")
        piece = root.find("./UnstructuredGrid/Piece")
        self.assertEqual(piece.get("NumberOfPoints"), str(len(mesh.points)))
        self.assertEqual(piece.get("NumberOfCells"), str(len(mesh.cells)))
        arrays = {
            node.get("Name"): node
            for node in piece.findall("./Cells/DataArray")}
        self.assertEqual(
            arrays["types"].text.split(),
            [str(vtk_type)] * len(mesh.cells))
        width = 4 if result.dimension == 2 else 8
        self.assertEqual(
            arrays["offsets"].text.split(),
            [str(width * (i + 1)) for i in range(len(mesh.cells))])
        connectivity = tuple(map(int, arrays["connectivity"].text.split()))
        self.assertEqual(
            connectivity, tuple(node for cell in mesh.cells for node in cell))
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
            self.assertEqual(
                [array.get(f"ComponentName{i}") for i in range(3)],
                ["X", "Y", "Z"])
            flattened = []
            for row in rows:
                flattened.extend(tuple(row) + (0.0,) * (3 - len(row)))
            self.assertEqual(list(map(float, array.text.split())), flattened)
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
        self.assertEqual(fields["kinetic_energy_J"], step.kinetic_energy_J)
        self.assertEqual(fields["strain_energy_J"], step.strain_energy_J)
        self.assertEqual(fields["total_energy_J"], step.total_energy_J)
        points = list(map(float, piece.find(
            "./Points/DataArray").text.split()))
        expected_points = []
        for point in mesh.points:
            padded = tuple(point) + (0.0,) * (3 - len(point))
            expected_points.extend(padded)
        self.assertEqual(points, expected_points)

    def test_write_vtu_type_9_and_12_and_atomic(self):
        for result, mesh, dim, cell_nodes, vtk_type in self.cases:
            with self.subTest(dimension=dim), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "frame.vtu"
                points_before = tuple(mesh.points)
                cells_before = tuple(mesh.cells)
                self.assertIsNone(result.write_vtu(mesh, path))
                self.assertEqual(tuple(mesh.points), points_before)
                self.assertEqual(tuple(mesh.cells), cells_before)
                self.assertEqual(sorted(p.name for p in root.iterdir()),
                                 ["frame.vtu"])
                self.check_frame(
                    path, result, mesh, result.steps[-1], vtk_type)
                result.write_vtu(mesh, path, step_index=0)
                self.check_frame(
                    path, result, mesh, result.steps[0], vtk_type)
                result.write_vtu(mesh, path, step_index=2)
                self.check_frame(
                    path, result, mesh, result.steps[2], vtk_type)
                for bad_index in (
                        len(result.steps), -len(result.steps) - 1,
                        True, 1.5):
                    with self.subTest(step_index=bad_index):
                        with self.assertRaises(ModelError):
                            result.write_vtu(
                                mesh, path, step_index=bad_index)
                wrong_type = (
                    catory.rectangle(1.0, 1.0, 1, 1) if dim == 2
                    else rectangle_q4(2.0, 1.0, 1, 1))
                wrong_size = (
                    rectangle_q4(1.0, 1.0, 2, 1) if dim == 2
                    else box_h8(1.0, 1.0, 1.0, 2, 1, 1))
                with self.assertRaises(ModelError):
                    result.write_vtu(wrong_type, path)
                with self.assertRaises(ModelError):
                    result.write_vtu(wrong_size, path)

    def test_write_vtu_path_hardening_and_hardlink(self):
        for result, mesh, dim, cell_nodes, vtk_type in self.cases:
            with self.subTest(dimension=dim), \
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
                linked_dir.symlink_to(real_dir, target_is_directory=True)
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
                    with self.subTest(lock=lock_target):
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
                # A failed atomic replace leaves the existing file intact
                # and removes the staging temporary file.
                with mock.patch(
                        "os.replace", side_effect=OSError("failure")):
                    with self.assertRaises(ModelError):
                        result.write_vtu(mesh, target)
                self.assertIn(
                    "VTKFile", target.read_text(encoding="utf-8"))
                self.assertEqual(
                    sorted(p.name for p in root.iterdir()),
                    sorted([
                        "keep.txt", "out.vtu", "real", "linked", "pipe.vtu",
                        "dir.vtu", "target.vtu", "alias.vtu",
                    ]))

    def test_write_pvd_frames_reexport_cleanup_and_hardlink(self):
        for result, mesh, dim, cell_nodes, vtk_type in self.cases:
            with self.subTest(dimension=dim), \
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
                    self.assertTrue(
                        frame.parent.name.startswith(
                            f"{pvd.stem}_vtu_"))
                    frame_dirs.add(frame.parent.name)
                    self.assertTrue(frame.is_file())
                    self.check_frame(frame, result, mesh, step, vtk_type)
                self.assertEqual(len(frame_dirs), 1)

                # Re-export replaces the collection and removes only the older
                # frame directory referenced by the replaced PVD, leaving
                # unrelated sibling directories intact.
                unrelated = root / f"{pvd.stem}_vtu_unrelated"
                unrelated.mkdir()
                result.write_pvd(mesh, pvd)
                new_doc = ET.parse(pvd).getroot()
                new_frame_dirs = {
                    (root / entry.get("file")).parent.name
                    for entry in new_doc.findall("./Collection/DataSet")
                }
                self.assertEqual(len(new_frame_dirs), 1)
                self.assertTrue(new_frame_dirs.isdisjoint(frame_dirs))
                self.assertTrue(unrelated.exists())
                for old_name in frame_dirs:
                    self.assertFalse((root / old_name).exists())

                # Hard-link alias must retain the old bytes after os.replace.
                target = root / "hard.pvd"
                alias = root / "hard_alias.pvd"
                target.write_text("original", encoding="utf-8")
                os.link(target, alias)
                result.write_pvd(mesh, target)
                self.assertEqual(
                    alias.read_text(encoding="utf-8"), "original")
                self.assertEqual(
                    ET.parse(target).getroot().get("type"), "Collection")

    def test_write_pvd_refusals_chronology_and_atomic_failure(self):
        result = self.result2
        mesh = self.mesh2
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            keep = root / "keep.txt"
            keep.write_text("do not touch", encoding="utf-8")
            link = root / "series.pvd"
            link.symlink_to(keep)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                result.write_pvd(mesh, link)
            self.assertEqual(
                keep.read_text(encoding="utf-8"), "do not touch")
            dangling = root / "dangling.pvd"
            dangling.symlink_to(root / "missing.pvd")
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                result.write_pvd(mesh, dangling)
            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir, target_is_directory=True)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                result.write_pvd(mesh, linked_dir / "series.pvd")
            self.assertEqual(list(real_dir.iterdir()), [])
            fifo = root / "pipe.pvd"
            os.mkfifo(fifo)
            with self.assertRaises(ModelError):
                result.write_pvd(mesh, fifo)
            subdir = root / "dir.pvd"
            subdir.mkdir()
            with self.assertRaises(ModelError):
                result.write_pvd(mesh, subdir)
            for bad_path in (
                    root / "bad\x01.pvd", root / "missing" / "x.pvd",
                    "", "   ", str(root) + "/"):
                with self.assertRaises(ModelError):
                    result.write_pvd(mesh, bad_path)
            for lock_target in (
                    Path("/tmp/catory-heavy.lock"),
                    Path("/tmp/./catory-heavy.lock"),
                    Path("/tmp/catory-heavy.lock/series.pvd")):
                with self.subTest(lock=lock_target):
                    with self.assertRaisesRegex(ModelError, "heavy lock"):
                        result.write_pvd(mesh, lock_target)
            with self.assertRaisesRegex(
                    ModelError, "must not start with '//'"):
                result.write_pvd(mesh, "/" + str(root / "double.pvd"))
            wrong_type = catory.rectangle(1.0, 1.0, 1, 1)
            wrong_size = rectangle_q4(1.0, 1.0, 2, 1)
            for bad_mesh in (wrong_type, wrong_size, "mesh", None):
                with self.assertRaises(ModelError):
                    result.write_pvd(bad_mesh, root / "wrong.pvd")
            self.assertFalse((root / "wrong.pvd").exists())

            # Invalid chronology raises OutputError before creating frames.
            for bad_times in ((0.0, -1.0, 2e-6, 3e-6),
                              (0.0, 1e-6, 1e-6, 2e-6)):
                bad_steps = tuple(
                    dataclasses.replace(step, time_s=time)
                    for step, time in zip(result.steps, bad_times))
                bad_result = dataclasses.replace(result, steps=bad_steps)
                with self.assertRaises(OutputError):
                    bad_result.write_pvd(mesh, root / "bad_time.pvd")
            bad_index = dataclasses.replace(
                result, steps=(
                    dataclasses.replace(result.steps[0], step_index=1),
                ) + result.steps[1:])
            with self.assertRaises(OutputError):
                bad_index.write_pvd(mesh, root / "bad_index.pvd")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                sorted(["keep.txt", "series.pvd", "dangling.pvd", "real",
                        "linked", "pipe.pvd", "dir.pvd"]))

            # Simulated failed os.replace leaves the previous PVD and its
            # frames intact and removes the staging directory and temp file.
            pvd = root / "series.pvd"
            pvd.unlink()
            result.write_pvd(mesh, pvd)
            old_doc = pvd.read_bytes()
            old_dirs = sorted(
                p.name for p in root.iterdir()
                if p.is_dir() and p.name.startswith(f"{pvd.stem}_vtu_"))
            with mock.patch(
                    "os.replace", side_effect=OSError("simulated failure")):
                with self.assertRaises(OSError):
                    result.write_pvd(mesh, pvd)
            self.assertEqual(pvd.read_bytes(), old_doc)
            new_dirs = sorted(
                p.name for p in root.iterdir()
                if p.is_dir() and p.name.startswith(f"{pvd.stem}_vtu_"))
            self.assertEqual(new_dirs, old_dirs)
            self.assertFalse(any(
                p.name.startswith(f".{pvd.name}.")
                for p in root.iterdir()))
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                sorted(["keep.txt", "series.pvd", "dangling.pvd", "real",
                        "linked", "pipe.pvd", "dir.pvd"] + old_dirs))

    def test_astra_regressions_pvd_isolation_sv_normalize_and_tiny_dt_energy(self):
        from catory.dynamics_q4_h8 import _sv_add, _sv_from_vector

        # 1. PVD export must never delete sibling series or user directories
        # sharing the prefix <stem>_vtu_.
        m = mesh_q4()
        r = solve_q4_base(m, fixed_q4())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            r.write_pvd(m, root / "a_vtu_b.pvd")
            notes = root / "a_vtu_notes"
            notes.mkdir()
            (notes / "data").write_text("keep", encoding="utf-8")
            r.write_pvd(m, root / "a.pvd")
            frame = ET.parse(root / "a_vtu_b.pvd").find(".//DataSet").get("file")
            self.assertTrue((root / frame).exists())
            self.assertTrue((notes / "data").exists())

        # 2. _sv_normalize must reject non-zero subnormal components after sum.
        a = 0.75 * (2.0 ** 1000)
        b = 2.0 ** -22
        c = math.nextafter(b, math.inf)
        with self.assertRaises(SolveFailed):
            _sv_add([
                _sv_from_vector([a, c]),
                _sv_from_vector([a, -b]),
            ], "test")

        # 3. Incremental Newmark preserves energy to < 1e-11 over 2000 tiny steps.
        tiny = solve_q4_base(
            m, fixed_q4(), dt_s=2e-7, n_steps=2000,
            initial_displacements={(1, "x"): 0.001})
        e0 = tiny.steps[0].total_energy_J
        drift = max(abs(s.total_energy_J / e0 - 1.0) for s in tiny.steps)
        self.assertLess(drift, 1e-11)


if __name__ == "__main__":
    unittest.main()
