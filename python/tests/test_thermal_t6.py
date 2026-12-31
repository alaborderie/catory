"""Thermal T6 conduction: patch tests, transient decay, JSON/VTU and refusals."""

import dataclasses
import json
import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
import catory.thermal_t6 as thermal_t6  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.t6 import MeshT6, t3_to_t6  # noqa: E402
from catory.thermal_t6 import (  # noqa: E402
    DENSE_NODE_LIMIT,
    MAX_STEPS,
    VTK_QUADRATIC_TRIANGLE,
    ThermalT6Result,
    ThermalT6TransientResult,
    ThermalT6TransientStep,
    solve_thermal_t6,
    solve_thermal_transient_t6,
)


def unit_triangle():
    return t3_to_t6(catory.Mesh(
        [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)]))


def triangle_area(points, cell):
    (x0, y0), (x1, y1), (x2, y2) = (
        points[cell[0]], points[cell[1]], points[cell[2]])
    return 0.5 * abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))


def two_element_wall():
    return t3_to_t6(catory.rectangle(2.0, 1.0, 2, 1))


class ThermalT6PatchTests(unittest.TestCase):
    def test_quadratic_patch_on_t6_is_exact(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 2))
        a, b, c = 300.0, 2.0, -3.0
        d, e, f = 4.0, -2.0, 5.0
        conductivity = 3.7
        thickness = 0.25

        def exact(x, y):
            return (a + b * x + c * y + d * x * x
                    + e * x * y + f * y * y)

        fixed = {
            node: exact(*point)
            for node, point in enumerate(mesh.points)
            if (abs(point[0]) < 1e-12 or abs(point[0] - 1.0) < 1e-12
                or abs(point[1]) < 1e-12 or abs(point[1] - 1.0) < 1e-12)
        }
        before_points = tuple(mesh.points)
        before_cells = tuple(mesh.cells)
        # div(grad T) = 2*d + 2*f = 18, so Q = -18*k.
        result = solve_thermal_t6(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures_K=fixed,
            heat_source_W_m3=-18.0 * conductivity)
        self.assertIsInstance(result, ThermalT6Result)
        self.assertEqual(result.n_nodes, len(mesh.points))
        self.assertEqual(result.n_elements, len(mesh.cells))
        self.assertGreater(result.n_free_nodes, 0)
        self.assertEqual(result.conductivity_W_mK, conductivity)
        self.assertEqual(result.thickness_m, thickness)
        self.assertEqual(tuple(mesh.points), before_points)
        self.assertEqual(tuple(mesh.cells), before_cells)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-12)

        for node, point in enumerate(mesh.points):
            self.assertTrue(math.isclose(
                result.temperatures_K[node], exact(*point),
                rel_tol=0.0, abs_tol=1e-11), node)
        for cell, (qx, qy) in zip(mesh.cells, result.element_fluxes_W_m2):
            vertices = [mesh.points[cell[k]] for k in range(3)]
            xc = sum(point[0] for point in vertices) / 3.0
            yc = sum(point[1] for point in vertices) / 3.0
            expected_qx = -conductivity * (b + 2.0 * d * xc + e * yc)
            expected_qy = -conductivity * (c + e * xc + 2.0 * f * yc)
            self.assertTrue(math.isclose(
                qx, expected_qx, rel_tol=0.0, abs_tol=1e-11))
            self.assertTrue(math.isclose(
                qy, expected_qy, rel_tol=0.0, abs_tol=1e-11))

    def test_plane_wall_with_uniform_source_is_exact_and_balanced(self):
        length = 2.0
        height = 1.0
        conductivity = 2.5
        thickness = 0.4
        source = 120.0
        mesh = t3_to_t6(catory.rectangle(length, height, 4, 1))
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        result = solve_thermal_t6(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures_K=fixed, heat_source_W_m3=source)
        self.assertGreater(result.n_free_nodes, 0)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for node, (x, _y) in enumerate(mesh.points):
            expected = source * x * (length - x) / (2.0 * conductivity)
            self.assertTrue(math.isclose(
                result.temperatures_K[node], expected,
                rel_tol=0.0, abs_tol=1e-11), (node, expected))
        total_source = source * length * height * thickness
        self.assertTrue(math.isclose(
            sum(result.nodal_heat_reactions_W), -total_source,
            rel_tol=0.0, abs_tol=1e-11 * total_source))
        self.assertLessEqual(
            abs(result.heat_balance_error_W), 1e-12 * total_source)
        for cell, (qx, qy) in zip(mesh.cells, result.element_fluxes_W_m2):
            x_coords = [mesh.points[cell[k]][0] for k in range(3)]
            centroid_x = sum(x_coords) / 3.0
            self.assertAlmostEqual(qy, 0.0, places=11)
            self.assertTrue(math.isclose(
                qx, -source * (length - 2.0 * centroid_x) / 2.0,
                rel_tol=0.0, abs_tol=1e-11))

    def test_per_element_source_and_nodal_load_energy_balance(self):
        mesh = two_element_wall()
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12
        }
        sources = {0: 10.0, 1: -3.0}
        loads = {2: 1.25, 5: -0.5}
        conductivity = 0.75
        thickness = 0.2
        result = solve_thermal_t6(
            mesh, conductivity_W_mK=conductivity, thickness_m=thickness,
            fixed_temperatures_K=fixed, heat_source_W_m3=sources,
            nodal_heat_loads_W=loads)
        self.assertEqual(len(result.element_fluxes_W_m2), 4)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-12)
        source_total = sum(
            source * triangle_area(mesh.points, mesh.cells[element])
            * thickness for element, source in sources.items())
        load_total = sum(loads.values())
        self.assertTrue(math.isclose(
            sum(result.nodal_heat_reactions_W), -(source_total + load_total),
            rel_tol=0.0, abs_tol=1e-12))
        fixed_nodes = set(fixed)
        for node, reaction in enumerate(result.nodal_heat_reactions_W):
            if node not in fixed_nodes:
                self.assertLessEqual(abs(reaction), 1e-10)

    def test_translation_by_2_pow_52_invariance(self):
        mesh = t3_to_t6(catory.rectangle(4.0, 2.0, 2, 1))
        fixed = {
            node: (10.0 if abs(x) < 1e-12 else 20.0)
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - 4.0) < 1e-12
        }
        load_node = min(
            range(len(mesh.points)),
            key=lambda node: (mesh.points[node][0] - 2.0) ** 2
            + (mesh.points[node][1] - 1.0) ** 2)
        base = solve_thermal_t6(
            mesh, conductivity_W_mK=5.0, fixed_temperatures_K=fixed,
            heat_source_W_m3=3.0, nodal_heat_loads_W={load_node: 1.5})
        shift = float(2 ** 52)
        shifted = MeshT6(
            points=tuple((x + shift, y - shift) for x, y in mesh.points),
            cells=mesh.cells)
        other = solve_thermal_t6(
            shifted, conductivity_W_mK=5.0, fixed_temperatures_K=fixed,
            heat_source_W_m3=3.0, nodal_heat_loads_W={load_node: 1.5})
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


class ThermalT6TransientTests(unittest.TestCase):
    def plate_setup(self, nx=6, length=1.0, height=1.0):
        mesh = t3_to_t6(catory.rectangle(length, height, nx, 1))
        fixed = {
            node: 0.0
            for node, (x, _y) in enumerate(mesh.points)
            if abs(x) < 1e-12 or abs(x - length) < 1e-12
        }
        initial = [
            math.sin(math.pi * x / length) for x, _y in mesh.points]
        midpoint = min(
            range(len(mesh.points)),
            key=lambda node: abs(mesh.points[node][0] - 0.5 * length))
        return mesh, fixed, initial, midpoint

    def test_1d_plate_mode_decay_and_temporal_convergence(self):
        mesh, fixed, initial, midpoint = self.plate_setup()
        conductivity = 1.0
        density = 1.0
        specific_heat = 1.0
        alpha = conductivity / (density * specific_heat)
        total_time = 0.05

        def run(scheme, n_steps, formulation="consistent"):
            result = solve_thermal_transient_t6(
                mesh, conductivity_W_mK=conductivity,
                density_kg_m3=density, specific_heat_J_kgK=specific_heat,
                fixed_temperatures_K=fixed,
                initial_temperatures_K=initial,
                dt_s=total_time / n_steps, n_steps=n_steps,
                scheme=scheme, capacity_formulation=formulation)
            self.assertIsInstance(result, ThermalT6TransientResult)
            self.assertEqual(len(result.steps), n_steps + 1)
            self.assertEqual(result.n_steps, n_steps)
            self.assertEqual(result.steps[0].step_index, 0)
            self.assertEqual(result.steps[0].time_s, 0.0)
            self.assertEqual(result.steps[-1].step_index, n_steps)
            self.assertAlmostEqual(
                result.steps[-1].time_s, total_time, places=14)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            for expected, step in enumerate(result.steps):
                self.assertIsInstance(step, ThermalT6TransientStep)
                self.assertEqual(step.step_index, expected)
                self.assertEqual(len(step.temperatures_K), len(mesh.points))
                self.assertEqual(
                    len(step.element_fluxes_W_m2), len(mesh.cells))
                self.assertLessEqual(step.relative_residual, 1e-10)
                self.assertEqual(
                    len(result.to_dict()["steps"]), n_steps + 1)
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
                        self.assertLessEqual(abs(alternate - exact), 0.06)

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
        mesh = unit_triangle()
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_t6(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        initial_temperatures_K=300.0,
                        dt_s=0.1, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertEqual(result.n_free_nodes, 6)
                    self.assertEqual(len(result.steps), 5)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertTrue(math.isclose(
                                value, 300.0, rel_tol=0.0, abs_tol=1e-10))
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)

    def test_nonzero_dirichlet_constant_field_stays_constant(self):
        mesh = unit_triangle()
        fixed = {0: 300.0}
        for formulation in ("consistent", "lumped"):
            for scheme in ("backward_euler", "crank_nicolson"):
                with self.subTest(
                        formulation=formulation, scheme=scheme):
                    result = solve_thermal_transient_t6(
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
        mesh = unit_triangle()
        fixed = {0: 10.0, 1: 10.0, 2: 10.0}
        result = solve_thermal_transient_t6(
            mesh, conductivity_W_mK=1.0, density_kg_m3=2.0,
            specific_heat_J_kgK=3.0, fixed_temperatures_K=fixed,
            initial_temperatures_K=10.0, heat_source_W_m3=4.0,
            nodal_heat_loads_W={5: 0.5}, dt_s=0.01, n_steps=5,
            scheme="crank_nicolson")
        self.assertEqual(result.steps[0].temperatures_K[0], 10.0)
        self.assertGreater(result.steps[-1].temperatures_K[3], 10.0)
        for step in result.steps:
            self.assertLessEqual(step.relative_residual, 1e-10)
            self.assertEqual(step.temperatures_K[0], 10.0)
            self.assertEqual(len(step.temperatures_K), 6)
            self.assertEqual(len(step.element_fluxes_W_m2), 1)

    def test_extreme_small_uniform_conservation_all_combinations(self):
        mesh = unit_triangle()
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(
                        scheme=scheme, formulation=formulation):
                    result = solve_thermal_transient_t6(
                        mesh, conductivity_W_mK=1e-170,
                        density_kg_m3=1e-170, specific_heat_J_kgK=1.0,
                        dt_s=1.0, n_steps=2,
                        initial_temperatures_K=1e-170,
                        scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertLessEqual(
                        result.max_relative_residual, 1e-12)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertAlmostEqual(
                                value, 1e-170, delta=1e-182)
                        spread = (max(step.temperatures_K)
                                  - min(step.temperatures_K))
                        self.assertLessEqual(spread, 1e-182)
                        for qx, qy in step.element_fluxes_W_m2:
                            self.assertEqual(qx, 0.0)
                            self.assertEqual(qy, 0.0)
                    self.assertLessEqual(
                        max(result.steps[-1].temperatures_K)
                        - min(result.steps[-1].temperatures_K), 1e-182)

    def test_lumped_hrz_capacity_at_rho_cp_1e308_no_overflow(self):
        # L = 2 gives a total element capacity 2e308 > f64 max, so naive
        # element_cap = factor * area overflow would reject representable
        # per-node HRZ lumps.  All nodes fixed isolates capacity assembly.
        mesh = t3_to_t6(catory.Mesh(
            [(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)], [(0, 1, 2)]))
        fixed = {node: 1.0 for node in range(len(mesh.points))}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_thermal_transient_t6(
                    mesh, conductivity_W_mK=1.0,
                    density_kg_m3=1e154, specific_heat_J_kgK=1e154,
                    thickness_m=1.0, dt_s=1.0, n_steps=1,
                    initial_temperatures_K=1.0,
                    fixed_temperatures_K=fixed,
                    capacity_formulation=formulation)
                self.assertEqual(result.n_free_nodes, 0)
                for value in result.steps[-1].temperatures_K:
                    self.assertEqual(value, 1.0)
        # With a moderate effective scale, free nodes also solve cleanly.
        for formulation in ("consistent", "lumped"):
            with self.subTest(free_formulation=formulation):
                result = solve_thermal_transient_t6(
                    mesh, conductivity_W_mK=1.0,
                    density_kg_m3=1e154, specific_heat_J_kgK=1e154,
                    thickness_m=1.0, dt_s=1e308, n_steps=1,
                    initial_temperatures_K=1.0,
                    capacity_formulation=formulation)
                self.assertLessEqual(result.max_relative_residual, 1e-10)
                for value in result.steps[-1].temperatures_K:
                    self.assertAlmostEqual(value, 1.0, delta=1e-10)


class ThermalT6AstraRegressions(unittest.TestCase):
    def test_steady_extreme_small_uniform_temperature(self):
        mesh = unit_triangle()
        result = solve_thermal_t6(
            mesh, conductivity_W_mK=1e-170,
            fixed_temperatures_K={0: 1e-170})
        self.assertLessEqual(result.relative_residual, 1e-12)
        for value in result.temperatures_K:
            self.assertAlmostEqual(value, 1e-170, delta=1e-182)
        self.assertEqual(result.temperatures_K[0], 1e-170)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-300)

    def test_extreme_fourier_centroid_flux(self):
        # (L = 1e150, k = 1e150, dT = 1e-200) would underflow k * dT / L
        # if multiplied naively in the inappropriate order.
        length = 1e150
        mesh = t3_to_t6(catory.Mesh(
            [(0.0, 0.0), (length, 0.0), (length, length),
             (0.0, length)], [(0, 1, 2), (0, 2, 3)]))
        fixed = {
            node: 1e-200 * (x / length)
            for node, (x, _y) in enumerate(mesh.points)
        }
        result = solve_thermal_t6(
            mesh, conductivity_W_mK=1e150, fixed_temperatures_K=fixed)
        for qx, qy in result.element_fluxes_W_m2:
            self.assertAlmostEqual(qx, -1e-200, delta=1e-212)
            self.assertAlmostEqual(qy, 0.0, delta=1e-212)

        # A subnormal temperature difference math.ulp(0.0) must stay exact.
        triangle = unit_triangle()
        ulp = math.ulp(0.0)
        fixed_ulp = {
            node: (ulp if node == 1 else 0.0)
            for node in range(len(triangle.points))
        }
        ulp_result = solve_thermal_t6(
            triangle, conductivity_W_mK=1e150,
            fixed_temperatures_K=fixed_ulp)
        qx, qy = ulp_result.element_fluxes_W_m2[0]
        expected = -(1e150 * ulp / 3.0)
        self.assertAlmostEqual(qx, expected, delta=abs(expected) * 1e-12)
        self.assertAlmostEqual(qy, 0.0, delta=abs(expected) * 1e-12)
        self.assertNotEqual(qx, 0.0)

    def test_connectivity_is_checked_before_subnormal_material(self):
        mesh = unit_triangle()
        for conductivity in (1e-310, math.ulp(0.0)):
            with self.subTest(conductivity=conductivity):
                with self.assertRaisesRegex(
                        ModelError, "Dirichlet|component"):
                    solve_thermal_t6(
                        mesh, conductivity_W_mK=conductivity,
                        fixed_temperatures_K={})
        second = t3_to_t6(catory.Mesh(
            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (5.0, 0.0), (6.0, 0.0), (5.0, 1.0)],
            [(0, 1, 2), (3, 4, 5)]))
        with self.assertRaisesRegex(ModelError, "Dirichlet|component"):
            solve_thermal_t6(
                second, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})

    def test_locally_inverted_and_tangential_zero_curved_t6(self):
        inverted = MeshT6(
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
             (0.2, -0.1), (0.8, 0.9), (0.3, 0.4)),
            ((0, 1, 2, 3, 4, 5),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|singular|inverted|degenerate"):
            solve_thermal_t6(
                inverted, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        # det J = 64 * [(3*xi - 1)^2 + (3*eta - 1)^2] vanishes tangentially
        # at (1/3, 1/3) although f64 rounding gives ~2.77e-32 > 0 there.
        tangent_zero = MeshT6(
            ((0.0, 0.0), (4.0, -8.0), (-4.0, -8.0),
             (-1.0, -4.0), (0.0, -2.0), (1.0, -4.0)),
            ((0, 1, 2, 3, 4, 5),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|singular|inverted|degenerate"):
            solve_thermal_t6(
                tangent_zero, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})

    def test_off_diagonal_subnormal_fails_before_cholesky(self):
        height = 2e-154
        skinny = MeshT6(
            ((0.0, 0.0), (1.0, 0.0), (0.0, height),
             (0.5, 0.0), (0.5, height / 2.0), (0.0, height / 2.0)),
            ((0, 1, 2, 3, 4, 5),))
        calls = []
        original = thermal_t6._cholesky

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with patch.object(thermal_t6, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
                solve_thermal_t6(
                    skinny, conductivity_W_mK=1.0,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])

        calls.clear()
        with patch.object(thermal_t6, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "stiffness|subnormal"):
                solve_thermal_t6(
                    unit_triangle(), conductivity_W_mK=1e-310,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])

        # Transient matrices are likewise checked before Cholesky.
        calls.clear()
        with patch.object(thermal_t6, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
                solve_thermal_transient_t6(
                    skinny, conductivity_W_mK=1.0, density_kg_m3=1.0,
                    specific_heat_J_kgK=1.0, dt_s=1.0, n_steps=1,
                    initial_temperatures_K=0.0,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])


class ThermalT6JsonAndVtu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 2, 1))
        cls.result = solve_thermal_t6(
            cls.mesh, conductivity_W_mK=2.0, thickness_m=0.5,
            fixed_temperatures_K={0: 10.0, 5: 20.0},
            heat_source_W_m3=3.0, nodal_heat_loads_W={4: 0.25})
        cls.transient = solve_thermal_transient_t6(
            cls.mesh, conductivity_W_mK=2.0, density_kg_m3=4.0,
            specific_heat_J_kgK=3.0, thickness_m=0.5,
            fixed_temperatures_K={0: 10.0, 5: 20.0},
            initial_temperatures_K=15.0, dt_s=0.02, n_steps=3,
            scheme="crank_nicolson", capacity_formulation="lumped")

    def test_dataclasses_are_frozen_and_exported(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.result.n_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.mesh.points = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.n_free_nodes = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.transient.steps[0].time_s = 1.0
        self.assertIsInstance(self.result, ThermalT6Result)
        self.assertIsInstance(
            self.transient, ThermalT6TransientResult)
        self.assertIsInstance(
            self.transient.steps[0], ThermalT6TransientStep)
        self.assertEqual(VTK_QUADRATIC_TRIANGLE, 22)
        self.assertEqual(DENSE_NODE_LIMIT, 300)
        self.assertEqual(MAX_STEPS, 2000)
        self.assertIs(catory.solve_thermal_t6, solve_thermal_t6)
        self.assertIs(
            catory.solve_thermal_transient_t6,
            solve_thermal_transient_t6)
        self.assertIs(catory.ThermalT6Result, ThermalT6Result)
        self.assertIs(
            catory.ThermalT6TransientResult, ThermalT6TransientResult)
        self.assertIs(
            catory.ThermalT6TransientStep, ThermalT6TransientStep)
        self.assertEqual(catory.VTK_QUADRATIC_TRIANGLE, 22)
        self.assertEqual(catory.DENSE_NODE_LIMIT, 300)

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
        self.assertEqual(len(decoded["temperatures_K"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["nodal_heat_reactions_W"]),
                         self.result.n_nodes)
        self.assertEqual(len(decoded["element_fluxes_W_m2"]),
                         self.result.n_elements)
        self.assertTrue(all(
            len(row) == 2 for row in decoded["element_fluxes_W_m2"]))
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_nodes"],
                         self.result.n_free_nodes)

        transient_payload = self.transient.to_dict()
        transient_text = json.dumps(
            transient_payload, allow_nan=False)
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
        self.assertEqual(
            transient_decoded["scheme"], "crank_nicolson")
        self.assertEqual(
            transient_decoded["capacity_formulation"], "lumped")
        self.assertEqual(transient_decoded["n_steps"], 3)

    def test_to_dict_rejects_non_finite_and_huge_values(self):
        n_nodes = self.result.n_nodes
        n_elements = self.result.n_elements
        huge = 10 ** 5000
        for field, value in (
                ("temperatures_K", (math.nan,) * n_nodes),
                ("temperatures_K", (math.inf,) * n_nodes),
                ("temperatures_K", (huge,) * n_nodes),
                ("nodal_heat_reactions_W", (0.0,) * (n_nodes - 1)
                 + (math.nan,)),
                ("element_fluxes_W_m2", ((math.nan, 0.0),)
                 * n_elements),
                ("relative_residual", math.nan),
                ("heat_balance_error_W", math.inf),
                ("thickness_m", math.nan),
                ("thickness_m", 0.0),
                ("conductivity_W_mK", math.inf),
                ("conductivity_W_mK", -1.0),
                ("n_nodes", huge),
                ("n_elements", huge),
                ("n_free_nodes", huge)):
            with self.subTest(field=field):
                bad = dataclasses.replace(self.result, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

        step = self.transient.steps[0]
        n_step_nodes = len(step.temperatures_K)
        for field, value in (
                ("step_index", huge),
                ("time_s", math.nan),
                ("time_s", -1.0),
                ("temperatures_K", (math.nan,) * n_step_nodes),
                ("temperatures_K", (huge,) * n_step_nodes),
                ("element_fluxes_W_m2", ((math.nan, 0.0),)
                 * n_elements),
                ("relative_residual", math.nan),
                ("relative_residual", -1.0)):
            with self.subTest(step_field=field):
                bad_step = dataclasses.replace(
                    step, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad_step.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

        for field, value in (
                ("dt_s", math.nan),
                ("dt_s", -1.0),
                ("scheme", "theta"),
                ("capacity_formulation", "rowsum"),
                ("n_steps", huge),
                ("n_steps", 0),
                ("n_steps", 2001),
                ("max_relative_residual", math.inf),
                ("max_relative_residual", -1.0),
                ("n_nodes", huge),
                ("thickness_m", math.nan),
                ("conductivity_W_mK", math.inf),
                ("density_kg_m3", 0.0),
                ("specific_heat_J_kgK", -1.0),
                ("steps", ())):
            with self.subTest(result_field=field):
                bad = dataclasses.replace(
                    self.transient, **{field: value})
                with self.assertRaises(ModelError) as caught:
                    bad.to_dict()
                self.assertLess(len(str(caught.exception)), 500)

    def test_write_vtu_type_22_and_fields(self):
        before = (tuple(self.mesh.points), tuple(self.mesh.cells))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thermal_t6.vtu"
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
                [str(VTK_QUADRATIC_TRIANGLE)] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(6 * (i + 1))
                 for i in range(self.result.n_elements)])
            connectivity = list(
                map(int, arrays["connectivity"].text.split()))
            self.assertEqual(
                tuple(connectivity),
                tuple(node for cell in self.mesh.cells for node in cell))
            points = piece.find("./Points/DataArray")
            self.assertEqual(len(points.text.split()),
                             3 * self.result.n_nodes)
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
        self.assertEqual(
            (tuple(self.mesh.points), tuple(self.mesh.cells)), before)

    def test_write_vtu_atomic_and_refuses_links_fifo_dir_controls(self):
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
                self.result.write_vtu(self.mesh, linked_dir / "out.vtu")
            self.assertFalse((real_dir / "out.vtu").exists())

            fifo = root / "pipe.vtu"
            os.mkfifo(fifo)
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, fifo)
            subdir = root / "dir.vtu"
            subdir.mkdir()
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, subdir)
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, root / "bad\x01name.vtu")
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, root / "bad\x7fname.vtu")
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, root / "missing" / "out.vtu")

            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))

            fake_lock = root / "fake.lock"
            with patch.object(thermal_t6, "_HEAVY_LOCK", fake_lock):
                with self.assertRaisesRegex(ModelError, "heavy lock"):
                    self.result.write_vtu(self.mesh, "/" + str(fake_lock))
                self.assertFalse(fake_lock.exists())
            with self.assertRaisesRegex(ModelError, "heavy lock"):
                self.result.write_vtu(
                    self.mesh, Path("/tmp/catory-heavy.lock"))
        with self.assertRaises(ModelError):
            self.result.write_vtu(
                catory.rectangle(1.0, 1.0, 2, 1),
                Path(tempfile.gettempdir()) / "unused_thermal_t6.vtu")


class ThermalT6Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = unit_triangle()
        cls.fixed = {0: 0.0}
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

    def test_huge_integers_raise_short_model_errors(self):
        huge = 10 ** 5000
        for key in ("conductivity_W_mK", "thickness_m"):
            for value in (huge, -huge):
                with self.subTest(key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_t6(
                            self.mesh, **dict(
                                self.base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("heat_source_W_m3", huge),
                ("heat_source_W_m3", -huge),
                ("fixed_temperatures_K", {huge: 0.0}),
                ("fixed_temperatures_K", {0: huge}),
                ("nodal_heat_loads_W", {0: huge}),
                ("nodal_heat_loads_W", {huge: 1.0}),
                ("nodal_heat_loads_W", [huge] * 6)):
            with self.subTest(key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_t6(
                        self.mesh, **dict(self.base, **{key: value}))
                self.assertLess(len(str(caught.exception)), 500)
        for key in ("conductivity_W_mK", "density_kg_m3",
                    "specific_heat_J_kgK", "thickness_m", "dt_s",
                    "n_steps", "initial_temperatures_K"):
            for value in (huge, -huge):
                with self.subTest(transient_key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_transient_t6(
                            self.mesh, **dict(
                                self.transient_base, **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("fixed_temperatures_K", {0: huge}),
                ("nodal_heat_loads_W", {0: huge}),
                ("initial_temperatures_K", [huge] * 6)):
            with self.subTest(transient_key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_transient_t6(
                        self.mesh, **dict(
                            self.transient_base, **{key: value}))
                self.assertLess(len(str(caught.exception)), 500)

    def test_material_geometry_and_step_guardrails(self):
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
                    solve_thermal_t6(
                        self.mesh, **dict(self.base, **{key: value}))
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
                ("n_steps", 2001),
                ("n_steps", True),
                ("n_steps", 1.5),
                ("scheme", "theta"),
                ("scheme", None),
                ("capacity_formulation", "rowsum"),
                ("capacity_formulation", None),
                ("initial_temperatures_K", math.nan),
                ("initial_temperatures_K", True),
                ("initial_temperatures_K", "bad"),
                ("initial_temperatures_K", [0.0] * 5),
                ("initial_temperatures_K", {0: 0.0})):
            with self.subTest(transient_key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_transient_t6(
                        self.mesh, **dict(
                            self.transient_base, **{key: value}))
        with self.assertRaises(ModelError):
            solve_thermal_t6(
                catory.rectangle(1.0, 1.0, 2, 1),
                conductivity_W_mK=1.0, fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_transient_t6(
                catory.rectangle(1.0, 1.0, 2, 1),
                **self.transient_base)

    def test_subnormal_and_overflow_refusals(self):
        with self.assertRaises(SolveFailed):
            solve_thermal_t6(
                self.mesh, conductivity_W_mK=1e-310, thickness_m=1.0,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_t6(
                self.mesh, conductivity_W_mK=8e-322, thickness_m=1.0,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_t6(
                self.mesh, conductivity_W_mK=1.0, thickness_m=1e-310,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_t6(
                self.mesh, conductivity_W_mK=1.5e308,
                thickness_m=1.5e308, fixed_temperatures_K=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_t6(
                self.mesh, conductivity_W_mK=1.0, thickness_m=1.5e308,
                heat_source_W_m3=1.5e308,
                fixed_temperatures_K=self.fixed)

        transient = dict(self.transient_base, fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_t6(
                self.mesh, **dict(
                    transient, density_kg_m3=8e-322))
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_t6(
                self.mesh, **dict(
                    transient, density_kg_m3=1e-310))
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_t6(
                self.mesh, **dict(
                    transient, specific_heat_J_kgK=1.0,
                    density_kg_m3=1.0, thickness_m=1e-310))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_t6(
                self.mesh, **dict(
                    transient, density_kg_m3=1.5e308,
                    specific_heat_J_kgK=1.5e308))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_t6(
                self.mesh, **dict(
                    transient, thickness_m=1.5e308,
                    conductivity_W_mK=1.5e308))

    def test_dense_node_limit(self):
        mesh = t3_to_t6(catory.rectangle(1.0, 1.0, 17, 17))
        self.assertGreater(len(mesh.points) - 1, DENSE_NODE_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_t6(
                mesh, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_transient_t6(
                mesh, conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, fixed_temperatures_K={0: 0.0},
                dt_s=0.1, n_steps=1, initial_temperatures_K=0.0)
        with self.assertRaises(ModelError):
            solve_thermal_transient_t6(
                unit_triangle(), **dict(
                    self.transient_base, n_steps=MAX_STEPS + 1))

    def test_astra_regressions_flux_affine_coupling_curved_source_and_cn_zero_bprev(self):
        m = unit_triangle()
        # 1. Mixed-scale orthogonal temperatures must preserve both qx and qy.
        r_flux = solve_thermal_t6(
            m, conductivity_W_mK=1.0,
            fixed_temperatures_K=dict(enumerate([0.0, 3e-170, 3e170, 0.0, 0.0, 0.0])))
        qx, qy = r_flux.element_fluxes_W_m2[0]
        self.assertTrue(math.isclose(qx, -1e-170, rel_tol=1e-12))
        self.assertTrue(math.isclose(qy, -1e170, rel_tol=1e-12))

        # 2. Exact zero K_04 on affine T6 and exact compensated volumetric source.
        r_zero = solve_thermal_t6(
            m, conductivity_W_mK=1.0,
            fixed_temperatures_K={1: 0.0, 2: 0.0, 3: 0.0, 4: 1e20, 5: 0.0},
            nodal_heat_loads_W={0: 1.0})
        self.assertTrue(math.isclose(r_zero.temperatures_K[0], 1.0, rel_tol=1e-12))
        r_comp = solve_thermal_t6(
            m, conductivity_W_mK=1.0,
            fixed_temperatures_K={j: 0.0 for j in range(6) if j != 3},
            heat_source_W_m3=6e20, nodal_heat_loads_W={3: -1e20})
        self.assertAlmostEqual(r_comp.temperatures_K[3], 0.0, places=9)

        # 3. Curved T6 volumetric source uses Dunavant degree-4 (exact -1 W at vertex 1).
        mc = MeshT6(
            tuple((x, y * (1.0 + x)) for x, y in m.points), m.cells)
        r_curved = solve_thermal_t6(
            mc, conductivity_W_mK=1.0,
            fixed_temperatures_K=dict.fromkeys(range(6), 0.0),
            heat_source_W_m3=60.0)
        self.assertTrue(math.isclose(
            r_curved.nodal_heat_reactions_W[1], -1.0, rel_tol=1e-12))

        # 4. Crank-Nicolson with dt = 2*C_00/K_00 (B_prev == 0) must succeed.
        for cap, dt in (
                ("consistent", 0.03333333333333332),
                ("lumped", 0.052631578947368404)):
            with self.subTest(cap=cap):
                tr = solve_thermal_transient_t6(
                    m, conductivity_W_mK=1.0, density_kg_m3=1.0,
                    specific_heat_J_kgK=1.0, dt_s=dt, n_steps=1,
                    initial_temperatures_K=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    fixed_temperatures_K={j: 0.0 for j in range(1, 6)},
                    scheme="crank_nicolson", capacity_formulation=cap)
                self.assertAlmostEqual(tr.steps[-1].temperatures_K[0], 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
