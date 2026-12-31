"""Thermal Q8 conduction: patch tests, transient decay, JSON/VTU and refusals."""

import dataclasses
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
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.q4 import MeshQ4, rectangle_q4  # noqa: E402
from catory.q8 import MeshQ8, q4_to_q8  # noqa: E402
import catory.thermal_q8 as thermal_q8  # noqa: E402
from catory.thermal_q8 import (  # noqa: E402
    DENSE_NODE_LIMIT, MAX_STEPS, VTK_QUADRATIC_QUAD, ThermalQ8Result,
    ThermalQ8TransientResult, ThermalQ8TransientStep, solve_thermal_q8,
    solve_thermal_transient_q8)


def q8_rectangle(length=1.0, height=1.0, nx=1, ny=1):
    return q4_to_q8(rectangle_q4(length, height, nx, ny))


def unit_square_q8():
    return q8_rectangle(1.0, 1.0, 1, 1)


class ThermalQ8PatchTests(unittest.TestCase):
    def test_quadratic_patch_is_exact_on_q8_mesh(self):
        mesh = q8_rectangle(2.0, 2.0, 2, 2)
        a = 300.0
        conductivity = 2.3
        thickness = 0.7
        source = -18.0 * conductivity

        def exact(x, y):
            return a + 2.0 * x - 3.0 * y + 4.0 * x * x - 2.0 * x * y \
                + 5.0 * y * y

        fixed = {
            node: exact(x, y)
            for node, (x, y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - 2.0) < 1e-12
            or abs(y) < 1e-12 or abs(y - 2.0) < 1e-12
        }
        result = solve_thermal_q8(
            mesh, conductivity_W_mK=conductivity,
            fixed_temperatures_K=fixed, thickness_m=thickness,
            heat_source_W_m3=source)
        self.assertIsInstance(result, ThermalQ8Result)
        self.assertEqual(result.n_nodes, 21)
        self.assertEqual(result.n_elements, 4)
        self.assertGreater(result.n_free_nodes, 0)
        self.assertEqual(result.thickness_m, thickness)
        self.assertEqual(result.conductivity_W_mK, conductivity)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-8)
        for node, (x, y) in enumerate(mesh.points):
            self.assertTrue(math.isclose(
                result.temperatures_K[node], exact(x, y),
                rel_tol=0.0, abs_tol=1e-11), (node, x, y))
        for cell, (qx, qy) in zip(
                mesh.cells, result.element_fluxes_W_m2):
            corners = [mesh.points[node] for node in cell[:4]]
            xc = sum(x for x, _ in corners) / 4.0
            yc = sum(y for _, y in corners) / 4.0
            expected_x = -conductivity * (8.0 * xc + 2.0 - 2.0 * yc)
            expected_y = -conductivity * (-3.0 - 2.0 * xc + 10.0 * yc)
            self.assertTrue(math.isclose(
                qx, expected_x, rel_tol=0.0, abs_tol=1e-10))
            self.assertTrue(math.isclose(
                qy, expected_y, rel_tol=0.0, abs_tol=1e-10))
        fixed_nodes = set(fixed)
        for node, reaction in enumerate(result.nodal_heat_reactions_W):
            if node not in fixed_nodes:
                self.assertLessEqual(abs(reaction), 1e-10)

    def test_plane_wall_with_uniform_source_is_exact(self):
        length = 2.0
        height = 1.0
        conductivity = 2.5
        thickness = 0.4
        source = 120.0
        mesh = q8_rectangle(length, height, 4, 1)
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        result = solve_thermal_q8(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures_K=fixed, heat_source_W_m3=source)
        self.assertEqual(result.n_free_nodes, 17)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for node, (x, _y) in enumerate(mesh.points):
            expected = source * x * (length - x) / (2.0 * conductivity)
            self.assertTrue(math.isclose(
                result.temperatures_K[node], expected,
                rel_tol=0.0, abs_tol=1e-11), (node, expected))
        total_source = source * length * height * thickness
        self.assertTrue(math.isclose(
            sum(result.nodal_heat_reactions_W), -total_source,
            rel_tol=0.0, abs_tol=1e-12 * total_source))
        self.assertLessEqual(
            abs(result.heat_balance_error_W), 1e-12 * total_source)
        fixed_nodes = set(fixed)
        for node, reaction in enumerate(result.nodal_heat_reactions_W):
            if node not in fixed_nodes:
                self.assertLessEqual(abs(reaction), 1e-10)
        for cell, (qx, qy) in zip(
                mesh.cells, result.element_fluxes_W_m2):
            corners = [mesh.points[node] for node in cell[:4]]
            centroid_x = sum(x for x, _ in corners) / 4.0
            self.assertTrue(math.isclose(
                qx, -source * (length - 2.0 * centroid_x) / 2.0,
                rel_tol=0.0, abs_tol=1e-10))
            self.assertTrue(math.isclose(
                qy, 0.0, rel_tol=0.0, abs_tol=1e-10))

    def test_per_element_source_and_nodal_heat_load_balance(self):
        mesh = q8_rectangle(1.0, 1.0, 2, 1)
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        free_node = next(
            node for node, (x, y) in enumerate(mesh.points)
            if abs(x - 0.5) < 1e-12 and abs(y) < 1e-12)
        other_node = next(
            node for node, (x, y) in enumerate(mesh.points)
            if abs(x - 1.0) < 1e-12 and abs(y - 0.5) < 1e-12)
        sources = {0: 10.0, 1: -3.0}
        loads = {free_node: 1.25, other_node: -0.5}
        result = solve_thermal_q8(
            mesh, conductivity_W_mK=0.75, thickness_m=0.2,
            fixed_temperatures_K=fixed, heat_source_W_m3=sources,
            nodal_heat_loads_W=loads)
        self.assertEqual(result.n_free_nodes, len(mesh.points) - len(fixed))
        self.assertEqual(len(result.element_fluxes_W_m2), 2)
        self.assertLessEqual(result.relative_residual, 1e-10)
        source_total = (10.0 - 3.0) * 0.5 * 0.2
        load_total = 1.25 - 0.5
        self.assertTrue(math.isclose(
            sum(result.nodal_heat_reactions_W),
            -(source_total + load_total),
            rel_tol=0.0, abs_tol=1e-12))
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-12)
        for node, reaction in enumerate(result.nodal_heat_reactions_W):
            if node not in fixed:
                self.assertLessEqual(abs(reaction), 1e-10)

    def test_translation_by_2_pow_52_invariance(self):
        mesh = q8_rectangle(2.0, 2.0, 1, 1)
        fixed = {
            node: 10.0 + 2.0 * x - y
            for node, (x, y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        free_load_node = next(
            node for node, (x, y) in enumerate(mesh.points)
            if abs(x - 1.0) < 1e-12 and abs(y) < 1e-12)
        base = solve_thermal_q8(
            mesh, conductivity_W_mK=5.0, fixed_temperatures_K=fixed,
            heat_source_W_m3=3.0, nodal_heat_loads_W={free_load_node: 1.5})
        shift = float(2 ** 52)
        shifted = MeshQ8(
            points=tuple((x + shift, y - shift) for x, y in mesh.points),
            cells=mesh.cells)
        other = solve_thermal_q8(
            shifted, conductivity_W_mK=5.0, fixed_temperatures_K=fixed,
            heat_source_W_m3=3.0, nodal_heat_loads_W={free_load_node: 1.5})
        self.assertEqual(base.n_free_nodes, other.n_free_nodes)
        for a, b in zip(base.temperatures_K, other.temperatures_K):
            self.assertLessEqual(abs(a - b), 1e-9)
        for row_a, row_b in zip(
                base.element_fluxes_W_m2, other.element_fluxes_W_m2):
            for a, b in zip(row_a, row_b):
                self.assertLessEqual(abs(a - b), 1e-9)
        for a, b in zip(
                base.nodal_heat_reactions_W,
                other.nodal_heat_reactions_W):
            self.assertLessEqual(abs(a - b), 1e-7)
        self.assertLessEqual(other.relative_residual, 1e-10)
        self.assertLessEqual(abs(other.heat_balance_error_W), 1e-12)


class ThermalQ8TransientTests(unittest.TestCase):
    def plate_setup(self, nx=6, length=1.0, height=1.0):
        mesh = q8_rectangle(length, height, nx, 1)
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        initial = {
            node: math.sin(math.pi * x / length)
            for node, (x, _y) in enumerate(mesh.points)
        }
        midpoint = min(
            range(len(mesh.points)),
            key=lambda node: abs(mesh.points[node][0] - 0.5 * length))
        return mesh, fixed, initial, midpoint

    def test_1d_slab_exponential_decay_and_temporal_convergence(self):
        mesh, fixed, initial, midpoint = self.plate_setup()
        conductivity = 1.0
        density = 1.0
        specific_heat = 1.0
        alpha = conductivity / (density * specific_heat)
        total_time = 0.05

        def run(scheme, n_steps, formulation="consistent"):
            result = solve_thermal_transient_q8(
                mesh, conductivity_W_mK=conductivity,
                density_kg_m3=density, specific_heat_J_kgK=specific_heat,
                fixed_temperatures_K=fixed,
                initial_temperatures_K=initial,
                dt_s=total_time / n_steps, n_steps=n_steps,
                scheme=scheme, capacity_formulation=formulation)
            self.assertIsInstance(result, ThermalQ8TransientResult)
            self.assertEqual(result.n_steps, n_steps)
            self.assertEqual(len(result.steps), n_steps + 1)
            self.assertEqual(result.steps[0].step_index, 0)
            self.assertEqual(result.steps[0].time_s, 0.0)
            self.assertEqual(result.steps[-1].step_index, n_steps)
            self.assertAlmostEqual(
                result.steps[-1].time_s, total_time, places=14)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            for expected, step in enumerate(result.steps):
                self.assertIsInstance(step, ThermalQ8TransientStep)
                self.assertEqual(step.step_index, expected)
                self.assertEqual(
                    len(step.temperatures_K), len(mesh.points))
                self.assertEqual(
                    len(step.element_fluxes_W_m2), len(mesh.cells))
                self.assertTrue(all(
                    len(row) == 2 for row in step.element_fluxes_W_m2))
                self.assertLessEqual(step.relative_residual, 1e-10)
            return result.steps[-1].temperatures_K[midpoint]

        exact = math.exp(-alpha * (math.pi / 1.0) ** 2 * total_time)
        for scheme in ("backward_euler", "crank_nicolson"):
            with self.subTest(scheme=scheme):
                value = run(scheme, 20)
                self.assertLessEqual(abs(value - exact), 0.01)
                for formulation in ("consistent", "lumped"):
                    with self.subTest(
                            formulation=formulation, scheme=scheme):
                        alternate = run(scheme, 20, formulation)
                        self.assertGreater(alternate, 0.0)
                        self.assertLess(alternate, 1.0)
                        self.assertLess(alternate, 1.0)

        reference_cn = run("crank_nicolson", 320)
        reference_be = run("backward_euler", 400)
        cn_errors = [
            abs(run("crank_nicolson", n_steps) - reference_cn)
            for n_steps in (5, 10, 20)]
        be_errors = [
            abs(run("backward_euler", n_steps) - reference_be)
            for n_steps in (5, 10, 20)]
        self.assertLess(cn_errors[1], 0.3 * cn_errors[0])
        self.assertLess(cn_errors[2], 0.3 * cn_errors[1])
        self.assertLess(be_errors[1], 0.6 * be_errors[0])
        self.assertLess(be_errors[2], 0.6 * be_errors[1])

    def test_insulated_uniform_field_remains_constant(self):
        mesh = q8_rectangle(1.0, 1.0, 2, 1)
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_q8(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        initial_temperatures_K=300.0,
                        dt_s=0.1, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertEqual(
                        result.n_free_nodes, len(mesh.points))
                    self.assertEqual(len(result.steps), 5)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertTrue(math.isclose(
                                value, 300.0, rel_tol=0.0, abs_tol=1e-10))
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)
                        for qx, qy in step.element_fluxes_W_m2:
                            self.assertLessEqual(abs(qx), 1e-10)
                            self.assertLessEqual(abs(qy), 1e-10)

    def test_nonzero_dirichlet_constant_field_stays_constant(self):
        mesh = q8_rectangle(1.0, 1.0, 2, 1)
        fixed = {
            node: 300.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_q8(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        fixed_temperatures_K=fixed,
                        initial_temperatures_K=300.0,
                        dt_s=0.05, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertTrue(math.isclose(
                                value, 300.0, rel_tol=0.0, abs_tol=1e-9))
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)

    def test_transient_with_heat_source_and_fixed_temperature(self):
        mesh = q8_rectangle(1.0, 1.0, 2, 1)
        fixed = {
            node: 10.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        source = 4.0
        load_node = next(
            node for node, (x, y) in enumerate(mesh.points)
            if abs(x - 1.0) < 1e-12 and abs(y) < 1e-12)
        result = solve_thermal_transient_q8(
            mesh, conductivity_W_mK=1.0, density_kg_m3=2.0,
            specific_heat_J_kgK=3.0, fixed_temperatures_K=fixed,
            initial_temperatures_K=10.0, heat_source_W_m3=source,
            nodal_heat_loads_W={load_node: 0.5}, dt_s=0.01, n_steps=5,
            scheme="crank_nicolson")
        self.assertEqual(result.steps[0].temperatures_K[0], 10.0)
        self.assertGreater(max(result.steps[-1].temperatures_K), 10.0)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
            self.assertEqual(len(step.temperatures_K), len(mesh.points))
            self.assertEqual(
                len(step.element_fluxes_W_m2), len(mesh.cells))
            for node in fixed:
                self.assertEqual(step.temperatures_K[node], 10.0)

    def test_tiny_scale_uniform_temperature_all_combinations(self):
        mesh = unit_square_q8()
        fixed_cases = ({}, {0: 1e-170})
        for fixed in fixed_cases:
            for formulation in ("consistent", "lumped"):
                for scheme in ("backward_euler", "crank_nicolson"):
                    with self.subTest(
                            fixed=bool(fixed), formulation=formulation,
                            scheme=scheme):
                        result = solve_thermal_transient_q8(
                            mesh, conductivity_W_mK=1e-170,
                            density_kg_m3=1e-170,
                            specific_heat_J_kgK=1.0,
                            dt_s=1.0, n_steps=2,
                            initial_temperatures_K=1e-170,
                            fixed_temperatures_K=fixed,
                            scheme=scheme,
                            capacity_formulation=formulation)
                        self.assertEqual(len(result.steps), 3)
                        self.assertLessEqual(
                            result.max_relative_residual, 1e-12)
                        for step in result.steps:
                            self.assertLessEqual(
                                step.relative_residual, 1e-12)
                            for value in step.temperatures_K:
                                self.assertAlmostEqual(
                                    value, 1e-170, delta=1e-182)
                            for qx, qy in step.element_fluxes_W_m2:
                                self.assertAlmostEqual(
                                    qx, 0.0, delta=1e-182)
                                self.assertAlmostEqual(
                                    qy, 0.0, delta=1e-182)

    def test_lumped_capacity_keeps_rho_cp_1e308_in_range(self):
        mesh = unit_square_q8()
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_thermal_transient_q8(
                    mesh, conductivity_W_mK=1e150,
                    density_kg_m3=1e308, specific_heat_J_kgK=1.0,
                    dt_s=1.0, n_steps=1,
                    initial_temperatures_K=1.0,
                    capacity_formulation=formulation)
                self.assertLessEqual(
                    result.max_relative_residual, 1e-10)
                for step in result.steps:
                    for value in step.temperatures_K:
                        self.assertTrue(math.isfinite(value))
                        self.assertAlmostEqual(value, 1.0, delta=1e-9)


class RefusalsThermalQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = unit_square_q8()
        cls.fixed = {0: 0.0, 2: 0.0}
        cls.base = {
            "conductivity_W_mK": 2.0,
            "thickness_m": 1.0,
            "fixed_temperatures_K": cls.fixed,
        }
        cls.transient_base = {
            "conductivity_W_mK": 2.0,
            "density_kg_m3": 4.0,
            "specific_heat_J_kgK": 3.0,
            "dt_s": 0.1,
            "n_steps": 2,
            "initial_temperatures_K": 0.0,
        }

    def test_steady_1e_170_uniform_temperature_and_extreme_flux(self):
        mesh = unit_square_q8()
        fixed = {
            node: 1e-170
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        result = solve_thermal_q8(
            mesh, conductivity_W_mK=1e-170,
            fixed_temperatures_K=fixed)
        self.assertLessEqual(result.relative_residual, 1e-12)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-182)
        for value in result.temperatures_K:
            self.assertAlmostEqual(value, 1e-170, delta=1e-182)

        big_length = 1e150
        big_mesh = q8_rectangle(big_length, big_length, 1, 1)
        for difference in (1e-200, math.ulp(0.0)):
            with self.subTest(difference=difference):
                fixed_big = {
                    node: difference * (x / big_length)
                    for node, (x, _y) in enumerate(big_mesh.points)}
                solved = solve_thermal_q8(
                    big_mesh, conductivity_W_mK=1e150,
                    fixed_temperatures_K=fixed_big)
                self.assertEqual(solved.n_free_nodes, 0)
                qx, qy = solved.element_fluxes_W_m2[0]
                if difference == math.ulp(0.0):
                    self.assertEqual(qx, -math.ulp(0.0))
                else:
                    self.assertAlmostEqual(
                        qx, -difference, delta=1e-212)
                self.assertEqual(qy, 0.0)

    def test_locally_inverted_curved_q8_is_rejected(self):
        bad = MeshQ8(
            points=((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0),
                    (2.0, 2.0), (7.0, 2.0), (2.0, 4.0), (0.0, 2.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        with self.assertRaisesRegex(
                ModelError,
                "Jacobian|degenerate|inverted|concave|determinant|positive"):
            solve_thermal_q8(
                bad, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        with self.assertRaisesRegex(
                ModelError,
                "Jacobian|degenerate|inverted|concave|determinant|positive"):
            solve_thermal_transient_q8(
                bad, conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, dt_s=0.1, n_steps=1,
                initial_temperatures_K=0.0,
                fixed_temperatures_K={0: 0.0})

    def test_connectivity_before_subnormal_check(self):
        for conductivity in (1e-310, math.ulp(0.0)):
            with self.subTest(conductivity=conductivity):
                with self.assertRaisesRegex(
                        ModelError, "Dirichlet|component"):
                    solve_thermal_q8(
                        self.mesh, conductivity_W_mK=conductivity,
                        fixed_temperatures_K={})
                with self.assertRaises(SolveFailed):
                    solve_thermal_q8(
                        self.mesh, conductivity_W_mK=conductivity,
                        fixed_temperatures_K={0: 0.0})
        with self.assertRaisesRegex(ModelError, "Dirichlet|component"):
            solve_thermal_q8(
                self.mesh, conductivity_W_mK=1.0, fixed_temperatures_K={})

    def test_off_diagonal_subnormal_fails_before_cholesky(self):
        with mock.patch.object(
                thermal_q8, "_cholesky",
                side_effect=AssertionError("Cholesky must not be called")):
            with self.assertRaisesRegex(SolveFailed, "subnormal"):
                solve_thermal_transient_q8(
                    self.mesh, conductivity_W_mK=1.0,
                    density_kg_m3=1e308, specific_heat_J_kgK=1.0,
                    dt_s=1.0, n_steps=1,
                    initial_temperatures_K=1.0,
                    fixed_temperatures_K={0: 0.0},
                    capacity_formulation="lumped")

    def test_huge_integers_raise_short_model_errors(self):
        huge = 10 ** 5000
        for key in ("conductivity_W_mK", "thickness_m"):
            for value in (huge, -huge):
                with self.subTest(key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_q8(
                            self.mesh, **dict(self.base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("heat_source_W_m3", huge),
                ("heat_source_W_m3", -huge),
                ("fixed_temperatures_K", {(0,): huge}),
                ("fixed_temperatures_K", {0: huge}),
                ("fixed_temperatures_K", {huge: 0.0}),
                ("nodal_heat_loads_W", {0: huge}),
                ("nodal_heat_loads_W", {huge: 1.0})):
            with self.subTest(key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_q8(
                        self.mesh, **dict(self.base, **{key: value}))
                self.assertLess(len(str(caught.exception)), 500)
        for key in ("conductivity_W_mK", "density_kg_m3",
                    "specific_heat_J_kgK", "thickness_m", "dt_s",
                    "n_steps"):
            for value in (huge, -huge):
                with self.subTest(transient_key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_transient_q8(
                            self.mesh, **dict(
                                self.transient_base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        with self.assertRaises(ModelError) as caught:
            solve_thermal_transient_q8(
                self.mesh, **dict(
                    self.transient_base,
                    initial_temperatures_K={0: huge}))
        self.assertLess(len(str(caught.exception)), 500)

    def test_material_and_input_guardrails(self):
        for key, value in (
                ("conductivity_W_mK", 0.0),
                ("conductivity_W_mK", -1.0),
                ("conductivity_W_mK", math.nan),
                ("conductivity_W_mK", math.inf),
                ("conductivity_W_mK", True),
                ("conductivity_W_mK", "2.0"),
                ("thickness_m", 0.0),
                ("thickness_m", -1.0),
                ("thickness_m", math.nan),
                ("thickness_m", True),
                ("heat_source_W_m3", math.nan),
                ("heat_source_W_m3", math.inf),
                ("heat_source_W_m3", True),
                ("nodal_heat_loads_W", {0: math.nan}),
                ("nodal_heat_loads_W", {0: math.inf}),
                ("nodal_heat_loads_W", {0: True}),
                ("fixed_temperatures_K", {0: math.nan}),
                ("fixed_temperatures_K", {0: True}),
                ("fixed_temperatures_K", {True: 0.0}),
                ("fixed_temperatures_K", "bad")):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_q8(self.mesh, **dict(
                        self.base, **{key: value}))
        for key, value in (
                ("conductivity_W_mK", 0.0),
                ("density_kg_m3", 0.0),
                ("density_kg_m3", -1.0),
                ("specific_heat_J_kgK", 0.0),
                ("specific_heat_J_kgK", -1.0),
                ("thickness_m", 0.0),
                ("dt_s", 0.0),
                ("dt_s", -0.1),
                ("dt_s", math.nan),
                ("n_steps", 0),
                ("n_steps", -1),
                ("n_steps", MAX_STEPS + 1),
                ("n_steps", True),
                ("n_steps", 1.5),
                ("scheme", "theta"),
                ("scheme", None),
                ("capacity_formulation", "rowsum"),
                ("capacity_formulation", None),
                ("initial_temperatures_K", math.nan),
                ("initial_temperatures_K", True)):
            with self.subTest(transient_key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_transient_q8(
                        self.mesh, **dict(
                            self.transient_base, **{key: value}))
        with self.assertRaises(ModelError):
            solve_thermal_q8(
                catory.rectangle(1.0, 1.0, 2, 1),
                conductivity_W_mK=1.0, fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_transient_q8(
                catory.rectangle(1.0, 1.0, 2, 1),
                conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, dt_s=0.1, n_steps=1,
                initial_temperatures_K=0.0)

    def test_subnormal_material_refusals(self):
        with self.assertRaises(SolveFailed):
            solve_thermal_q8(
                self.mesh, conductivity_W_mK=1.0,
                thickness_m=1e-310, fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_q8(
                self.mesh, conductivity_W_mK=8e-322,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_q8(
                self.mesh, conductivity_W_mK=1.5e308,
                thickness_m=1.5e308, fixed_temperatures_K=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_q8(
                self.mesh, conductivity_W_mK=1.0,
                thickness_m=1.5e308,
                heat_source_W_m3=1.5e308,
                fixed_temperatures_K=self.fixed)
        transient = dict(
            self.transient_base, fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_q8(
                self.mesh, **dict(
                    transient, density_kg_m3=8e-322))
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_q8(
                self.mesh, **dict(
                    transient, specific_heat_J_kgK=1.0,
                    density_kg_m3=1.0, thickness_m=1e-310))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_q8(
                self.mesh, **dict(
                    transient, density_kg_m3=1.5e308,
                    specific_heat_J_kgK=1.5e308))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_q8(
                self.mesh, **dict(
                    transient, thickness_m=1.5e308,
                    conductivity_W_mK=1.5e308))

    def test_dense_node_limit(self):
        mesh = q8_rectangle(1.0, 1.0, 24, 4)
        self.assertGreater(len(mesh.points) - 1, DENSE_NODE_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_q8(
                mesh, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_transient_q8(
                mesh, conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, dt_s=0.1, n_steps=1,
                initial_temperatures_K=0.0)


class JsonAndVtuThermalQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = q8_rectangle(1.0, 1.0, 2, 1)
        cls.fixed = {0: 10.0, 2: 20.0}
        cls.result = solve_thermal_q8(
            cls.mesh, conductivity_W_mK=2.0, thickness_m=0.5,
            fixed_temperatures_K=cls.fixed,
            heat_source_W_m3=3.0, nodal_heat_loads_W={4: 0.25})
        cls.transient = solve_thermal_transient_q8(
            cls.mesh, conductivity_W_mK=2.0, density_kg_m3=4.0,
            specific_heat_J_kgK=3.0, thickness_m=0.5,
            fixed_temperatures_K=cls.fixed,
            initial_temperatures_K=15.0, dt_s=0.02, n_steps=3,
            scheme="crank_nicolson", capacity_formulation="lumped")

    def test_constants_and_exports(self):
        self.assertEqual(VTK_QUADRATIC_QUAD, 23)
        self.assertEqual(DENSE_NODE_LIMIT, 300)
        self.assertEqual(MAX_STEPS, 2000)
        self.assertIs(catory.ThermalQ8Result, ThermalQ8Result)
        self.assertIs(
            catory.ThermalQ8TransientResult, ThermalQ8TransientResult)
        self.assertIs(
            catory.ThermalQ8TransientStep, ThermalQ8TransientStep)
        self.assertIs(catory.solve_thermal_q8, solve_thermal_q8)
        self.assertIs(
            catory.solve_thermal_transient_q8, solve_thermal_transient_q8)
        self.assertEqual(catory.VTK_QUADRATIC_QUAD, 23)
        self.assertEqual(catory.DENSE_NODE_LIMIT, 300)

    def test_dataclasses_are_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.n_free_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.steps[0].time_s = 1.0
        self.assertIsInstance(self.result, ThermalQ8Result)
        self.assertIsInstance(
            self.transient.steps[0], ThermalQ8TransientStep)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(set(decoded), {
            "n_nodes", "n_elements", "n_free_nodes", "thickness_m",
            "conductivity_W_mK", "temperatures_K",
            "nodal_heat_reactions_W", "element_fluxes_W_m2",
            "heat_balance_error_W", "relative_residual",
        })
        self.assertEqual(len(decoded["temperatures_K"]), self.result.n_nodes)
        self.assertEqual(
            len(decoded["nodal_heat_reactions_W"]), self.result.n_nodes)
        self.assertEqual(
            len(decoded["element_fluxes_W_m2"]), self.result.n_elements)
        self.assertTrue(all(
            len(row) == 2 for row in decoded["element_fluxes_W_m2"]))

        transient_payload = self.transient.to_dict()
        transient_text = json.dumps(transient_payload, allow_nan=False)
        transient_decoded = json.loads(transient_text)
        self.assertEqual(set(transient_decoded), {
            "n_nodes", "n_elements", "n_free_nodes", "thickness_m",
            "conductivity_W_mK", "density_kg_m3", "specific_heat_J_kgK",
            "capacity_formulation", "scheme", "dt_s", "n_steps",
            "max_relative_residual", "steps",
        })
        self.assertEqual(len(transient_decoded["steps"]), 4)
        self.assertEqual(set(transient_decoded["steps"][0]), {
            "step_index", "time_s", "temperatures_K",
            "element_fluxes_W_m2", "relative_residual",
        })
        self.assertEqual(transient_decoded["scheme"], "crank_nicolson")
        self.assertEqual(
            transient_decoded["capacity_formulation"], "lumped")
        self.assertEqual(transient_decoded["n_steps"], 3)

    def test_to_dict_rejects_non_finite_and_huge_values(self):
        temperatures = self.result.temperatures_K
        reactions = self.result.nodal_heat_reactions_W
        fluxes = self.result.element_fluxes_W_m2
        for field, value in (
                ("temperatures_K", (math.nan,) + temperatures[1:]),
                ("temperatures_K", (math.inf,) + temperatures[1:]),
                ("temperatures_K", (10 ** 5000,) + temperatures[1:]),
                ("nodal_heat_reactions_W", (0.0, 0.0, 0.0, 0.0,
                                            math.nan) + reactions[5:]),
                ("element_fluxes_W_m2", ((math.nan, 0.0),) + fluxes[1:]),
                ("element_fluxes_W_m2",
                 ((10 ** 5000, 0.0),) + fluxes[1:]),
                ("heat_balance_error_W", math.inf),
                ("heat_balance_error_W", math.nan),
                ("relative_residual", math.nan),
                ("relative_residual", -1.0),
                ("thickness_m", math.nan),
                ("conductivity_W_mK", math.inf),
                ("n_nodes", 10 ** 5000),
                ("n_nodes", True),
                ("n_elements", 10 ** 5000),
                ("n_free_nodes", 10 ** 5000)):
            with self.subTest(field=field):
                bad = dataclasses.replace(self.result, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

        step = self.transient.steps[0]
        step_temps = step.temperatures_K
        step_fluxes = step.element_fluxes_W_m2
        for field, value in (
                ("step_index", 10 ** 5000),
                ("step_index", True),
                ("time_s", math.nan),
                ("time_s", -1.0),
                ("temperatures_K",
                 (math.nan,) + step_temps[1:]),
                ("temperatures_K",
                 (10 ** 5000,) + step_temps[1:]),
                ("element_fluxes_W_m2",
                 ((math.nan, 0.0),) + step_fluxes[1:]),
                ("relative_residual", math.nan),
                ("relative_residual", -1.0)):
            with self.subTest(step_field=field):
                bad_step = dataclasses.replace(step, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad_step.to_dict()
                self.assertLess(len(str(caught.exception)), 500)
        for field, value in (
                ("dt_s", math.nan),
                ("dt_s", -1.0),
                ("conductivity_W_mK", math.nan),
                ("density_kg_m3", math.inf),
                ("specific_heat_J_kgK", math.nan),
                ("thickness_m", math.nan),
                ("scheme", "theta"),
                ("capacity_formulation", "rowsum"),
                ("n_nodes", 10 ** 5000),
                ("n_steps", 10 ** 5000),
                ("n_steps", True),
                ("n_steps", 10),
                ("max_relative_residual", math.nan),
                ("max_relative_residual", -1.0),
                ("steps", ())):
            with self.subTest(result_field=field):
                bad = dataclasses.replace(
                    self.transient, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

    def test_write_vtu_type_23_and_fields(self):
        before = (tuple(self.mesh.points), tuple(self.mesh.cells))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thermal_q8.vtu"
            self.result.write_vtu(self.mesh, path)
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            self.assertEqual(root.attrib["type"], "UnstructuredGrid")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"],
                             str(self.result.n_nodes))
            self.assertEqual(piece.attrib["NumberOfCells"],
                             str(self.result.n_elements))
            arrays = {
                node.attrib["Name"]: node
                for node in piece.findall("./Cells/DataArray")}
            self.assertEqual(
                arrays["types"].text.split(),
                [str(VTK_QUADRATIC_QUAD)] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(8 * (i + 1)) for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(
                len(points.text.split()), 3 * self.result.n_nodes)
            point_names = {
                node.attrib["Name"]
                for node in piece.findall("./PointData/DataArray")}
            self.assertEqual(
                point_names, {"temperature_K", "reaction_W"})
            cell_names = {
                node.attrib["Name"]
                for node in piece.findall("./CellData/DataArray")}
            self.assertEqual(cell_names, {"heat_flux_W_m2"})
            flux_array = piece.find(
                "./CellData/DataArray[@Name='heat_flux_W_m2']")
            self.assertEqual(
                flux_array.attrib["NumberOfComponents"], "2")

            transient_path = Path(folder) / "thermal_q8_transient.vtu"
            self.transient.write_vtu(self.mesh, transient_path)
            transient_root = ET.parse(transient_path).getroot()
            cell_types = transient_root.findall(
                "./UnstructuredGrid/Piece/Cells/DataArray"
                "[@Name='types']")
            self.assertEqual(
                cell_types[0].text.split(),
                [str(VTK_QUADRATIC_QUAD)] * self.result.n_elements)
        self.assertEqual(
            (tuple(self.mesh.points), tuple(self.mesh.cells)), before)

    def test_write_vtu_refuses_symlinks_nonregular_and_heavy_lock(self):
        before = (tuple(self.mesh.points), tuple(self.mesh.cells))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            real_file = root / "keep.txt"
            real_file.write_text("do not touch", encoding="utf-8")
            link = root / "out.vtu"
            link.symlink_to(real_file)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                self.result.write_vtu(self.mesh, link)
            self.assertEqual(
                real_file.read_text(encoding="utf-8"), "do not touch")

            real_dir = root / "real"
            real_dir.mkdir()
            linked_dir = root / "linked"
            linked_dir.symlink_to(real_dir)
            with self.assertRaisesRegex(ModelError, "symbolic link"):
                self.result.write_vtu(
                    self.mesh, linked_dir / "out.vtu")
            self.assertFalse((real_dir / "out.vtu").exists())

            fifo = root / "pipe.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, fifo)

            subdir = root / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, subdir)

            for bad_name in ("bad\x01name.vtu", "bad\x7fname.vtu"):
                with self.assertRaises(ModelError):
                    self.result.write_vtu(self.mesh, root / bad_name)
            with self.assertRaises(ModelError):
                self.result.write_vtu(
                    self.mesh, root / "missing" / "out.vtu")

            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target)
            self.assertEqual(
                alias.read_text(encoding="utf-8"), "original")
            self.assertIn(
                "VTKFile", target.read_text(encoding="utf-8"))

        with self.assertRaisesRegex(ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaisesRegex(ModelError, "heavy lock"):
            self.result.write_vtu(
                self.mesh, "//tmp/catory-heavy.lock")
        with self.assertRaises(ModelError):
            self.result.write_vtu(
                catory.rectangle(1.0, 1.0, 2, 1),
                Path(tempfile.gettempdir()) / "unused_thermal_q8.vtu")
        self.assertEqual(
            (tuple(self.mesh.points), tuple(self.mesh.cells)), before)

    def test_astra_regressions_mixed_axis_flux_and_high_aspect_capacity_1e308(self):
        # 1. Mixed-scale orthogonal temperatures must preserve both qx and qy.
        square = MeshQ8(
            points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                    (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5)),
            cells=(tuple(range(8)),))
        temps = [0.0, 0.0, 0.0, 0.0, 0.0, 3e-170, 3e170, 0.0]
        steady = solve_thermal_q8(
            square, conductivity_W_mK=1.0,
            fixed_temperatures_K=dict(enumerate(temps)))
        qx, qy = steady.element_fluxes_W_m2[0]
        self.assertTrue(math.isclose(qx, -3e-170, rel_tol=1e-12))
        self.assertTrue(math.isclose(qy, -3e170, rel_tol=1e-12))

        # 2. Unit-area 2 x 0.5 rectangle with rho = 1e308 must not overflow
        # intermediate rho * cp * h * L^2 before multiplying by area_hat = 0.25.
        rect = q4_to_q8(rectangle_q4(2.0, 0.5, 1, 1))
        for cap in ("lumped", "consistent"):
            with self.subTest(capacity_formulation=cap):
                tr = solve_thermal_transient_q8(
                    rect, conductivity_W_mK=1e150, density_kg_m3=1e308,
                    specific_heat_J_kgK=1.0, dt_s=1.0, n_steps=1,
                    initial_temperatures_K=1.0, capacity_formulation=cap)
                self.assertTrue(all(
                    math.isclose(t, 1.0, rel_tol=1e-12)
                    for t in tr.steps[-1].temperatures_K))


if __name__ == "__main__":
    unittest.main()
