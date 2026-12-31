"""Thermal T10 conduction: patch tests, transient decay, JSON/VTU and refusals."""

import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
import catory.thermal_t10 as thermal_t10  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.t10 import MeshT10, t4_to_t10  # noqa: E402
from catory.thermal_t10 import (  # noqa: E402
    DENSE_NODE_LIMIT,
    MAX_STEPS,
    VTK_QUADRATIC_TETRA,
    ThermalT10Result,
    ThermalT10TransientResult,
    ThermalT10TransientStep,
    solve_thermal_t10,
    solve_thermal_transient_t10,
)


def unit_t10():
    return t4_to_t10(catory.Mesh(
        points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        cells=((0, 1, 2, 3),)))


def box_t10(length, width, height, nx, ny, nz):
    return t4_to_t10(catory.box(length, width, height, nx, ny, nz))


def x_fixed(mesh, length, value=0.0):
    return {
        node: value
        for node, (x, _y, _z) in enumerate(mesh.points)
        if abs(x) <= 1e-12 or abs(x - length) <= 1e-12
    }


def boundary_fixed(mesh, bounds, temperature):
    fixed = {}
    for node, point in enumerate(mesh.points):
        if any(abs(value - low) <= 1e-12
               or abs(value - high) <= 1e-12
               for value, (low, high) in zip(point, bounds)):
            fixed[node] = temperature(*point)
    return fixed


class ThermalT10PatchTests(unittest.TestCase):
    def test_quadratic_patch_on_t10_is_exact(self):
        mesh = box_t10(1.0, 1.0, 1.0, 2, 2, 2)
        a, b, c = 300.0, 2.0, -3.0
        d, e, f = 4.0, -2.0, 3.0
        g, h, i = 5.0, 1.0, 2.0
        conductivity = 3.7

        def exact(x, y, z):
            return (a + b * x + c * y + d * x * x + e * x * y
                    + f * y * y + g * z + h * x * z + i * z * z)

        fixed = boundary_fixed(
            mesh, ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), exact)
        before = (tuple(mesh.points), tuple(mesh.cells))
        # Laplacian = 2*d + 2*f + 2*i = 8 + 6 + 4 = 18, so Q = -18*k.
        result = solve_thermal_t10(
            mesh, conductivity_W_mK=conductivity,
            fixed_temperatures_K=fixed,
            heat_source_W_m3=-18.0 * conductivity)
        self.assertIsInstance(result, ThermalT10Result)
        self.assertEqual(result.n_nodes, len(mesh.points))
        self.assertEqual(result.n_elements, len(mesh.cells))
        self.assertGreater(result.n_free_nodes, 0)
        self.assertEqual(result.conductivity_W_mK, conductivity)
        self.assertEqual((tuple(mesh.points), tuple(mesh.cells)), before)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-11)
        for node, point in enumerate(mesh.points):
            self.assertTrue(math.isclose(
                result.temperatures_K[node], exact(*point),
                rel_tol=0.0, abs_tol=1e-11), node)
        for cell, (qx, qy, qz) in zip(
                mesh.cells, result.element_fluxes_W_m2):
            vertices = [mesh.points[node] for node in cell[:4]]
            xc = sum(point[0] for point in vertices) / 4.0
            yc = sum(point[1] for point in vertices) / 4.0
            zc = sum(point[2] for point in vertices) / 4.0
            expected_qx = -conductivity * (b + 2.0 * d * xc + e * yc + h * zc)
            expected_qy = -conductivity * (c + e * xc + 2.0 * f * yc)
            expected_qz = -conductivity * (g + h * xc + 2.0 * i * zc)
            self.assertTrue(math.isclose(
                qx, expected_qx, rel_tol=0.0, abs_tol=1e-11))
            self.assertTrue(math.isclose(
                qy, expected_qy, rel_tol=0.0, abs_tol=1e-11))
            self.assertTrue(math.isclose(
                qz, expected_qz, rel_tol=0.0, abs_tol=1e-11))

    def test_wall_with_uniform_source_is_exact_and_balanced(self):
        length = 2.0
        width = 1.0
        height = 1.0
        conductivity = 2.5
        source = 120.0
        base_temperature = 300.0
        mesh = box_t10(length, width, height, 3, 1, 1)
        fixed = x_fixed(mesh, length, base_temperature)
        result = solve_thermal_t10(
            mesh, conductivity_W_mK=conductivity,
            fixed_temperatures_K=fixed, heat_source_W_m3=source)
        self.assertGreater(result.n_free_nodes, 0)
        self.assertLessEqual(result.relative_residual, 1e-10)
        for node, (x, _y, _z) in enumerate(mesh.points):
            expected = (base_temperature
                        + source * x * (length - x) / (2.0 * conductivity))
            self.assertTrue(math.isclose(
                result.temperatures_K[node], expected,
                rel_tol=0.0, abs_tol=1e-10), (node, expected))
        total_source = source * length * width * height
        reaction_sum = math.fsum(result.nodal_heat_reactions_W)
        self.assertTrue(math.isclose(
            reaction_sum, -total_source,
            rel_tol=0.0, abs_tol=1e-9 * total_source))
        self.assertLessEqual(
            abs(result.heat_balance_error_W), 1e-9 * total_source)
        for cell, (qx, qy, qz) in zip(
                mesh.cells, result.element_fluxes_W_m2):
            x_coords = [mesh.points[node][0] for node in cell[:4]]
            centroid_x = sum(x_coords) / 4.0
            self.assertTrue(math.isclose(
                qx, source * (centroid_x - length / 2.0),
                rel_tol=0.0, abs_tol=1e-9))
            self.assertAlmostEqual(qy, 0.0, places=10)
            self.assertAlmostEqual(qz, 0.0, places=10)
        mapping = solve_thermal_t10(
            mesh, conductivity_W_mK=conductivity,
            fixed_temperatures_K=fixed,
            heat_source_W_m3={
                element: source for element in range(len(mesh.cells))})
        sequence = solve_thermal_t10(
            mesh, conductivity_W_mK=conductivity,
            fixed_temperatures_K=fixed,
            heat_source_W_m3=[source] * len(mesh.cells))
        self.assertEqual(result.to_dict(), mapping.to_dict())
        self.assertEqual(result.to_dict(), sequence.to_dict())

    def test_per_element_source_and_nodal_load_balance(self):
        mesh = box_t10(1.0, 1.0, 1.0, 1, 1, 1)
        fixed = {0: 0.0}
        sources = {0: 10.0, 1: -3.0}
        loads = {7: 1.25, 12: -0.5}
        result = solve_thermal_t10(
            mesh, conductivity_W_mK=0.75,
            fixed_temperatures_K=fixed,
            heat_source_W_m3=sources,
            nodal_heat_loads_W=loads)
        self.assertLessEqual(result.relative_residual, 1e-10)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-11)
        # Unit T10 elements have physical volume 1/6 each.
        source_total = (sources[0] + sources[1]) / 6.0
        load_total = sum(loads.values())
        self.assertTrue(math.isclose(
            math.fsum(result.nodal_heat_reactions_W),
            -(source_total + load_total),
            rel_tol=0.0, abs_tol=1e-10))

    def test_translation_by_2_pow_52_invariance(self):
        mesh = box_t10(2.0, 2.0, 2.0, 1, 1, 1)
        for point in mesh.points:
            self.assertTrue(all(value == int(value) for value in point))
        fixed = {node: 300.0
                 for node, (x, _y, _z) in enumerate(mesh.points)
                 if x == 0.0}
        load_node = max(
            range(len(mesh.points)),
            key=lambda node: (mesh.points[node][0], mesh.points[node][1],
                              mesh.points[node][2]))
        kwargs = dict(
            conductivity_W_mK=10.0,
            fixed_temperatures_K=fixed,
            heat_source_W_m3=25.0,
            nodal_heat_loads_W={load_node: -3.0},
        )
        base = solve_thermal_t10(mesh, **kwargs)
        shift = float(2 ** 52)
        shifted = MeshT10(
            points=tuple((x + shift, y + shift, z + shift)
                         for x, y, z in mesh.points),
            cells=mesh.cells)
        moved = solve_thermal_t10(shifted, **kwargs)
        self.assertEqual(base.temperatures_K, moved.temperatures_K)
        self.assertEqual(base.nodal_heat_reactions_W,
                         moved.nodal_heat_reactions_W)
        self.assertEqual(base.element_fluxes_W_m2,
                         moved.element_fluxes_W_m2)
        self.assertEqual(base.heat_balance_error_W,
                         moved.heat_balance_error_W)

        transient_kwargs = dict(
            conductivity_W_mK=10.0, density_kg_m3=10.0,
            specific_heat_J_kgK=1.0,
            fixed_temperatures_K=fixed,
            initial_temperatures_K=300.0,
            dt_s=0.1, n_steps=2, scheme="crank_nicolson")
        base_step = solve_thermal_transient_t10(mesh, **transient_kwargs)
        moved_step = solve_thermal_transient_t10(
            shifted, **transient_kwargs)
        self.assertEqual(base_step.to_dict(), moved_step.to_dict())


class ThermalT10TransientTests(unittest.TestCase):
    def slab_setup(self, nx=4, length=1.0):
        mesh = box_t10(length, 0.25, 0.25, nx, 1, 1)
        fixed = x_fixed(mesh, length)
        initial = [
            math.sin(math.pi * x / length) for x, _y, _z in mesh.points]
        midpoint = min(
            range(len(mesh.points)),
            key=lambda node: abs(mesh.points[node][0] - 0.5 * length))
        return mesh, fixed, initial, midpoint

    def test_1d_slab_mode_decay_and_scheme_comparison(self):
        mesh, fixed, initial, midpoint = self.slab_setup()
        conductivity = 1.0
        density = 1.0
        specific_heat = 1.0
        alpha = conductivity / (density * specific_heat)
        total_time = 0.05
        exact = math.exp(-alpha * (math.pi / 1.0) ** 2 * total_time)

        def run(scheme, formulation="consistent"):
            result = solve_thermal_transient_t10(
                mesh, conductivity_W_mK=conductivity,
                density_kg_m3=density, specific_heat_J_kgK=specific_heat,
                fixed_temperatures_K=fixed,
                initial_temperatures_K=initial,
                dt_s=total_time / 20.0, n_steps=20,
                scheme=scheme, capacity_formulation=formulation)
            self.assertIsInstance(result, ThermalT10TransientResult)
            self.assertEqual(result.n_nodes, len(mesh.points))
            self.assertEqual(result.n_elements, len(mesh.cells))
            self.assertEqual(result.n_steps, 20)
            self.assertEqual(len(result.steps), 21)
            self.assertEqual(result.steps[0].step_index, 0)
            self.assertEqual(result.steps[0].time_s, 0.0)
            self.assertAlmostEqual(
                result.steps[-1].time_s, total_time, places=14)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            for index, step in enumerate(result.steps):
                self.assertIsInstance(step, ThermalT10TransientStep)
                self.assertEqual(step.step_index, index)
                self.assertEqual(len(step.temperatures_K), len(mesh.points))
                self.assertEqual(
                    len(step.element_fluxes_W_m2), len(mesh.cells))
                self.assertLessEqual(step.relative_residual, 1e-10)
            self.assertLess(
                result.steps[-1].temperatures_K[midpoint],
                result.steps[0].temperatures_K[midpoint])
            self.assertEqual(len(result.to_dict()["steps"]), 21)
            return result.steps[-1].temperatures_K[midpoint]

        errors = {}
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(scheme=scheme, formulation=formulation):
                    value = run(scheme, formulation)
                    error = abs(value - exact)
                    errors[(scheme, formulation)] = error
                    if formulation == "consistent":
                        self.assertLessEqual(error, 0.01)
                    else:
                        self.assertLessEqual(error, 0.06)
        self.assertLess(
            errors[("crank_nicolson", "consistent")],
            errors[("backward_euler", "consistent")])

    def test_insulated_uniform_field_remains_constant(self):
        mesh = unit_t10()
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(scheme=scheme, formulation=formulation):
                    result = solve_thermal_transient_t10(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        initial_temperatures_K=300.0,
                        dt_s=0.1, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    self.assertEqual(result.n_free_nodes, 10)
                    self.assertEqual(len(result.steps), 5)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertAlmostEqual(value, 300.0, places=10)
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)

    def test_nonzero_dirichlet_constant_field_stays_constant(self):
        mesh = unit_t10()
        fixed = {0: 300.0}
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(scheme=scheme, formulation=formulation):
                    result = solve_thermal_transient_t10(
                        mesh, conductivity_W_mK=2.0,
                        density_kg_m3=5.0, specific_heat_J_kgK=3.0,
                        fixed_temperatures_K=fixed,
                        initial_temperatures_K=300.0,
                        dt_s=0.05, n_steps=4, scheme=scheme,
                        capacity_formulation=formulation)
                    for step in result.steps:
                        for value in step.temperatures_K:
                            self.assertAlmostEqual(value, 300.0, places=9)
                        self.assertLessEqual(
                            step.relative_residual, 1e-10)
                    self.assertEqual(
                        result.steps[-1].temperatures_K[0], 300.0)

    def test_transient_with_source_and_fixed_temperature(self):
        mesh = unit_t10()
        fixed = {0: 10.0, 1: 10.0, 2: 10.0}
        result = solve_thermal_transient_t10(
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
            self.assertEqual(len(step.temperatures_K), 10)
            self.assertEqual(len(step.element_fluxes_W_m2), 1)

    def test_extreme_small_uniform_conservation_all_combinations(self):
        mesh = unit_t10()
        for scheme in ("backward_euler", "crank_nicolson"):
            for formulation in ("consistent", "lumped"):
                with self.subTest(scheme=scheme, formulation=formulation):
                    result = solve_thermal_transient_t10(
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
                        for flux in step.element_fluxes_W_m2:
                            for component in flux:
                                self.assertEqual(component, 0.0)

    def test_lumped_hrz_capacity_at_rho_cp_1e308_no_overflow(self):
        base = unit_t10()
        scale = 2.5
        mesh = MeshT10(
            points=tuple((x * scale, y * scale, z * scale)
                         for x, y, z in base.points),
            cells=base.cells)
        fixed = {node: 1.0 for node in range(len(mesh.points))}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation, fixed=True):
                result = solve_thermal_transient_t10(
                    mesh, conductivity_W_mK=1.0,
                    density_kg_m3=1e154, specific_heat_J_kgK=1e154,
                    dt_s=1.0, n_steps=1,
                    initial_temperatures_K=1.0,
                    fixed_temperatures_K=fixed,
                    capacity_formulation=formulation)
                self.assertEqual(result.n_free_nodes, 0)
                for value in result.steps[-1].temperatures_K:
                    self.assertEqual(value, 1.0)
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation, fixed=False):
                result = solve_thermal_transient_t10(
                    mesh, conductivity_W_mK=1.0,
                    density_kg_m3=1e154, specific_heat_J_kgK=1e154,
                    dt_s=1e308, n_steps=1,
                    initial_temperatures_K=1.0,
                    capacity_formulation=formulation)
                self.assertLessEqual(result.max_relative_residual, 1e-10)
                for value in result.steps[-1].temperatures_K:
                    self.assertAlmostEqual(value, 1.0, delta=1e-10)


class ThermalT10AstraRegressions(unittest.TestCase):
    def test_steady_extreme_small_uniform_temperature(self):
        mesh = unit_t10()
        result = solve_thermal_t10(
            mesh, conductivity_W_mK=1e-170,
            fixed_temperatures_K={0: 1e-170})
        self.assertLessEqual(result.relative_residual, 1e-12)
        for value in result.temperatures_K:
            self.assertAlmostEqual(value, 1e-170, delta=1e-182)
        self.assertEqual(result.temperatures_K[0], 1e-170)
        self.assertLessEqual(abs(result.heat_balance_error_W), 1e-300)

    def test_extreme_3d_fourier_centroid_flux(self):
        base = unit_t10()
        length = 1e150
        dT = 1e-200
        mesh = MeshT10(
            points=tuple((x * length, y * length, z * length)
                         for x, y, z in base.points),
            cells=base.cells)
        fixed = {
            node: dT * base.points[node][0]
            for node in range(len(base.points))
        }
        result = solve_thermal_t10(
            mesh, conductivity_W_mK=1e150, fixed_temperatures_K=fixed)
        qx, qy, qz = result.element_fluxes_W_m2[0]
        self.assertAlmostEqual(qx, -1e-200, delta=1e-212)
        self.assertAlmostEqual(qy, 0.0, delta=1e-212)
        self.assertAlmostEqual(qz, 0.0, delta=1e-212)

        # Also exercise the linear solve with free interior nodes at L=1e150.
        base_box = box_t10(1.0, 1.0, 1.0, 2, 2, 2)
        huge_box = MeshT10(
            points=tuple((x * length, y * length, z * length)
                         for x, y, z in base_box.points),
            cells=base_box.cells)
        fixed_box = {
            node: dT * base_box.points[node][0]
            for node in range(len(base_box.points))
            if any(abs(value) <= 1e-12 or abs(value - 1.0) <= 1e-12
                   for value in base_box.points[node])
        }
        box_result = solve_thermal_t10(
            huge_box, conductivity_W_mK=1e150,
            fixed_temperatures_K=fixed_box)
        self.assertGreater(box_result.n_free_nodes, 0)
        self.assertLessEqual(box_result.relative_residual, 1e-10)
        for node, (x, _y, _z) in enumerate(base_box.points):
            self.assertAlmostEqual(
                box_result.temperatures_K[node], dT * x, delta=1e-212)
        for qx, qy, qz in box_result.element_fluxes_W_m2:
            self.assertAlmostEqual(qx, -1e-200, delta=1e-212)
            self.assertAlmostEqual(qy, 0.0, delta=1e-212)
            self.assertAlmostEqual(qz, 0.0, delta=1e-212)

        # A subnormal temperature difference math.ulp(0.0) must stay exact.
        ulp = math.ulp(0.0)
        unit = unit_t10()
        fixed_ulp = {
            node: (ulp if node == 5 else 0.0)
            for node in range(len(unit.points))
        }
        ulp_result = solve_thermal_t10(
            unit, conductivity_W_mK=1e150,
            fixed_temperatures_K=fixed_ulp)
        # Node 5 is the midpoint of edge (1, 2); at the centroid its shape
        # gradient is (1, 1, 0).
        expected = -(1e150 * ulp)
        qx, qy, qz = ulp_result.element_fluxes_W_m2[0]
        self.assertAlmostEqual(qx, expected, delta=abs(expected) * 1e-12)
        self.assertAlmostEqual(qy, expected, delta=abs(expected) * 1e-12)
        self.assertEqual(qz, 0.0)
        self.assertNotEqual(qx, 0.0)

    def test_connectivity_is_checked_before_subnormal_material(self):
        mesh = unit_t10()
        for conductivity in (1e-310, math.ulp(0.0)):
            with self.subTest(conductivity=conductivity):
                with self.assertRaisesRegex(
                        ModelError, "Dirichlet|component"):
                    solve_thermal_t10(
                        mesh, conductivity_W_mK=conductivity,
                        fixed_temperatures_K={})
        two_t4 = catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                    (5.0, 0.0, 0.0), (6.0, 0.0, 0.0),
                    (5.0, 1.0, 0.0), (5.0, 0.0, 1.0)),
            cells=((0, 1, 2, 3), (4, 5, 6, 7)))
        with self.assertRaisesRegex(ModelError, "Dirichlet|component"):
            solve_thermal_t10(
                t4_to_t10(two_t4), conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})

    def test_locally_inverted_curved_t10_is_refused(self):
        ref_pts = (
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.0, 0.5, 0.0),
            (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        )
        curved_pts = tuple(
            (x, (x - 0.18) * y, (x - 0.22) * z)
            for x, y, z in ref_pts)
        curved = MeshT10(curved_pts, (tuple(range(10)),))
        with self.assertRaisesRegex(
                ModelError, "Jacobian|inverted|degenerate|concave"):
            solve_thermal_t10(
                curved, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 300.0})
        with self.assertRaisesRegex(
                ModelError, "Jacobian|inverted|degenerate|concave"):
            solve_thermal_transient_t10(
                curved, conductivity_W_mK=1.0,
                density_kg_m3=1.0, specific_heat_J_kgK=1.0,
                dt_s=1.0, n_steps=1, initial_temperatures_K=0.0)

    def test_subnormal_entries_fail_before_cholesky(self):
        height = 2e-154
        skinny = t4_to_t10(catory.Mesh(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, height)),
            cells=((0, 1, 2, 3),)))
        calls = []
        original = thermal_t10._cholesky

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with patch.object(thermal_t10, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
                solve_thermal_t10(
                    skinny, conductivity_W_mK=1.0,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])

        calls.clear()
        with patch.object(thermal_t10, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "stiffness|subnormal"):
                solve_thermal_t10(
                    unit_t10(), conductivity_W_mK=1e-310,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])

        calls.clear()
        with patch.object(thermal_t10, "_cholesky", side_effect=spy):
            with self.assertRaisesRegex(SolveFailed, "subnormal|underflow"):
                solve_thermal_transient_t10(
                    skinny, conductivity_W_mK=1.0,
                    density_kg_m3=1.0, specific_heat_J_kgK=1.0,
                    dt_s=1.0, n_steps=1, initial_temperatures_K=0.0,
                    fixed_temperatures_K={0: 0.0})
        self.assertEqual(calls, [])

    def test_scheme_and_residual_scaling_helpers(self):
        for value in (1e308, 1e-310):
            residual = thermal_t10._scaled_relative_residual(
                (value,), (value,))
            self.assertTrue(math.isfinite(residual))
            self.assertLessEqual(residual, 1e-10)
        for scheme in ("forward_euler", "theta", None):
            with self.assertRaises(ModelError):
                solve_thermal_transient_t10(
                    unit_t10(), conductivity_W_mK=1.0,
                    density_kg_m3=1.0, specific_heat_J_kgK=1.0,
                    dt_s=0.1, n_steps=1, initial_temperatures_K=0.0,
                    scheme=scheme)
        for formulation in ("rowsum", "hrz", None):
            with self.assertRaises(ModelError):
                solve_thermal_transient_t10(
                    unit_t10(), conductivity_W_mK=1.0,
                    density_kg_m3=1.0, specific_heat_J_kgK=1.0,
                    dt_s=0.1, n_steps=1, initial_temperatures_K=0.0,
                    capacity_formulation=formulation)


class ThermalT10JsonAndVtu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = unit_t10()
        cls.result = solve_thermal_t10(
            cls.mesh, conductivity_W_mK=2.0,
            fixed_temperatures_K={0: 10.0, 5: 20.0},
            heat_source_W_m3=3.0, nodal_heat_loads_W={4: 0.25})
        cls.transient = solve_thermal_transient_t10(
            cls.mesh, conductivity_W_mK=2.0, density_kg_m3=4.0,
            specific_heat_J_kgK=3.0,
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
        self.assertIsInstance(self.result, ThermalT10Result)
        self.assertIsInstance(self.transient, ThermalT10TransientResult)
        self.assertIsInstance(
            self.transient.steps[0], ThermalT10TransientStep)
        self.assertEqual(VTK_QUADRATIC_TETRA, 24)
        self.assertEqual(DENSE_NODE_LIMIT, 300)
        self.assertEqual(MAX_STEPS, 2000)
        self.assertIs(catory.solve_thermal_t10, solve_thermal_t10)
        self.assertIs(
            catory.solve_thermal_transient_t10,
            solve_thermal_transient_t10)
        self.assertIs(catory.ThermalT10Result, ThermalT10Result)
        self.assertIs(
            catory.ThermalT10TransientResult, ThermalT10TransientResult)
        self.assertIs(
            catory.ThermalT10TransientStep, ThermalT10TransientStep)
        self.assertEqual(catory.VTK_QUADRATIC_TETRA, 24)
        self.assertEqual(catory.DENSE_NODE_LIMIT, 300)

    def test_to_dict_is_strict_json(self):
        payload = self.result.to_dict()
        text = json.dumps(payload, allow_nan=False)
        decoded = json.loads(text)
        self.assertEqual(set(decoded), {
            "n_nodes", "n_elements", "n_free_nodes",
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
            len(row) == 3 for row in decoded["element_fluxes_W_m2"]))
        self.assertEqual(decoded["n_nodes"], self.result.n_nodes)
        self.assertEqual(decoded["n_elements"], self.result.n_elements)
        self.assertEqual(decoded["n_free_nodes"],
                         self.result.n_free_nodes)

        transient_payload = self.transient.to_dict()
        transient_text = json.dumps(
            transient_payload, allow_nan=False)
        transient_decoded = json.loads(transient_text)
        self.assertEqual(set(transient_decoded), {
            "n_nodes", "n_elements", "n_free_nodes",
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
                ("nodal_heat_reactions_W",
                 (0.0,) * (n_nodes - 1) + (math.nan,)),
                ("element_fluxes_W_m2",
                 ((math.nan, 0.0, 0.0),) * n_elements),
                ("element_fluxes_W_m2",
                 ((0.0, 0.0),) * n_elements),
                ("relative_residual", math.nan),
                ("heat_balance_error_W", math.inf),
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
                ("element_fluxes_W_m2",
                 ((math.nan, 0.0, 0.0),) * n_elements),
                ("element_fluxes_W_m2", ()),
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

    def test_write_vtu_type_24_and_fields(self):
        before = (tuple(self.mesh.points), tuple(self.mesh.cells))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "thermal_t10.vtu"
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
                [str(VTK_QUADRATIC_TETRA)] * self.result.n_elements)
            self.assertEqual(
                arrays["offsets"].text.split(),
                [str(10 * (i + 1))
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
                flux_array.attrib["NumberOfComponents"], "3")
            self.assertEqual(flux_array.attrib["ComponentName0"], "X")
            self.assertEqual(flux_array.attrib["ComponentName1"], "Y")
            self.assertEqual(flux_array.attrib["ComponentName2"], "Z")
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
            with self.assertRaises(ModelError):
                self.result.write_vtu(self.mesh, 123)

            target = root / "target.vtu"
            alias = root / "alias.vtu"
            target.write_text("original", encoding="utf-8")
            os.link(target, alias)
            self.result.write_vtu(self.mesh, target)
            self.assertEqual(alias.read_text(encoding="utf-8"), "original")
            self.assertIn("VTKFile", target.read_text(encoding="utf-8"))

            fake_lock = root / "fake.lock"
            with patch.object(thermal_t10, "_HEAVY_LOCK", fake_lock):
                with self.assertRaisesRegex(ModelError, "heavy lock"):
                    self.result.write_vtu(self.mesh, "/" + str(fake_lock))
                self.assertFalse(fake_lock.exists())
                with self.assertRaisesRegex(ModelError, "heavy lock"):
                    self.result.write_vtu(
                        self.mesh, "/" + str(fake_lock) + "/sub/out.vtu")
            with self.assertRaisesRegex(ModelError, "heavy lock"):
                self.result.write_vtu(
                    self.mesh, Path("/tmp/catory-heavy.lock"))
            with self.assertRaisesRegex(ModelError, "heavy lock"):
                self.result.write_vtu(
                    self.mesh,
                    Path("/tmp/catory-heavy.lock/sub/out.vtu"))
        with self.assertRaises(ModelError):
            self.result.write_vtu(catory.rectangle(1.0, 1.0, 2, 1),
                                  Path(tempfile.gettempdir()) / "unused.vtu")
        with self.assertRaises(ModelError):
            self.result.write_vtu(
                box_t10(1.0, 1.0, 1.0, 1, 1, 1),
                Path(tempfile.gettempdir()) / "unused.vtu")


class ThermalT10Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = unit_t10()
        cls.fixed = {0: 0.0}
        cls.base = {
            "conductivity_W_mK": 2.0,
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
        for value in (huge, -huge):
            with self.subTest(sign=value > 0):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_t10(
                        self.mesh, **dict(
                            self.base, conductivity_W_mK=value))
                self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("heat_source_W_m3", huge),
                ("heat_source_W_m3", -huge),
                ("fixed_temperatures_K", {huge: 0.0}),
                ("fixed_temperatures_K", {0: huge}),
                ("nodal_heat_loads_W", {0: huge}),
                ("nodal_heat_loads_W", {huge: 1.0}),
                ("nodal_heat_loads_W", [huge] * 10)):
            with self.subTest(key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_t10(
                        self.mesh, **dict(self.base, **{key: value}))
                self.assertLess(len(str(caught.exception)), 500)
        for key in ("conductivity_W_mK", "density_kg_m3",
                    "specific_heat_J_kgK", "dt_s", "n_steps",
                    "initial_temperatures_K", "scheme",
                    "capacity_formulation"):
            for value in (huge, -huge):
                with self.subTest(transient_key=key, sign=value > 0):
                    with self.assertRaises(ModelError) as caught:
                        solve_thermal_transient_t10(
                            self.mesh, **dict(
                                self.transient_base,
                                **{key: value}))
                    self.assertLess(len(str(caught.exception)), 500)
        for key, value in (
                ("fixed_temperatures_K", {0: huge}),
                ("nodal_heat_loads_W", {0: huge}),
                ("initial_temperatures_K", [huge] * 10)):
            with self.subTest(transient_key=key):
                with self.assertRaises(ModelError) as caught:
                    solve_thermal_transient_t10(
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
                ("conductivity_W_mK", 1 + 2j),
                ("conductivity_W_mK", None),
                ("heat_source_W_m3", math.nan),
                ("heat_source_W_m3", math.inf),
                ("heat_source_W_m3", True),
                ("heat_source_W_m3", "10"),
                ("heat_source_W_m3", [1.0, 2.0]),
                ("heat_source_W_m3", {1: 1.0}),
                ("nodal_heat_loads_W", {0: math.nan}),
                ("nodal_heat_loads_W", {0: math.inf}),
                ("nodal_heat_loads_W", {0: True}),
                ("nodal_heat_loads_W", True),
                ("nodal_heat_loads_W", "10"),
                ("nodal_heat_loads_W", [1.0]),
                ("nodal_heat_loads_W", {12: 1.0}),
                ("fixed_temperatures_K", {0: math.nan}),
                ("fixed_temperatures_K", {0: True}),
                ("fixed_temperatures_K", {True: 0.0}),
                ("fixed_temperatures_K", {12: 0.0}),
                ("fixed_temperatures_K", "bad"),
                ("fixed_temperatures_K", [(0,)]),
                ("fixed_temperatures_K", None)):
            with self.subTest(key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_t10(
                        self.mesh, **dict(self.base, **{key: value}))
        for key, value in (
                ("conductivity_W_mK", 0.0),
                ("density_kg_m3", 0.0),
                ("density_kg_m3", -1.0),
                ("specific_heat_J_kgK", 0.0),
                ("specific_heat_J_kgK", -1.0),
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
                ("initial_temperatures_K", [0.0] * 9),
                ("initial_temperatures_K", {0: 0.0})):
            with self.subTest(transient_key=key, value=value):
                with self.assertRaises(ModelError):
                    solve_thermal_transient_t10(
                        self.mesh, **dict(
                            self.transient_base, **{key: value}))
        with self.assertRaises(ModelError):
            solve_thermal_t10(
                catory.rectangle(1.0, 1.0, 2, 1),
                conductivity_W_mK=1.0, fixed_temperatures_K=self.fixed)
        with self.assertRaises(ModelError):
            solve_thermal_transient_t10(
                catory.rectangle(1.0, 1.0, 2, 1),
                **self.transient_base)
        with self.assertRaises(ModelError):
            solve_thermal_t10("not a mesh", **self.base)
        duplicate = MeshT10(
            points=self.mesh.points,
            cells=((0, 1, 2, 3, 4, 5, 6, 7, 8, 8),))
        with self.assertRaises(ModelError):
            solve_thermal_t10(
                duplicate, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        empty = MeshT10(points=self.mesh.points, cells=())
        with self.assertRaises(ModelError):
            solve_thermal_t10(
                empty, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        points = list(self.mesh.points)
        points[0] = (2.0, 2.0, 2.0)
        inverted = MeshT10(points=tuple(points), cells=self.mesh.cells)
        with self.assertRaises(ModelError):
            solve_thermal_t10(
                inverted, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})

    def test_subnormal_and_overflow_refusals(self):
        with self.assertRaises(SolveFailed):
            solve_thermal_t10(
                self.mesh, conductivity_W_mK=1e-310,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises(SolveFailed):
            solve_thermal_t10(
                self.mesh, conductivity_W_mK=8e-322,
                fixed_temperatures_K=self.fixed)
        tiny = MeshT10(
            points=tuple((x * 1e-3, y * 1e-3, z * 1e-3)
                         for x, y, z in self.mesh.points),
            cells=self.mesh.cells)
        with self.assertRaises(SolveFailed):
            solve_thermal_t10(
                tiny, conductivity_W_mK=1e-300,
                fixed_temperatures_K=self.fixed)
        long_mesh = box_t10(2.0, 1.0, 1.0, 1, 1, 1)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_t10(
                long_mesh, conductivity_W_mK=1.5e308,
                fixed_temperatures_K=self.fixed)
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_t10(
                long_mesh, conductivity_W_mK=1.0,
                fixed_temperatures_K=self.fixed,
                heat_source_W_m3=1.5e308)

        transient = dict(
            self.transient_base, fixed_temperatures_K=self.fixed)
        for density, cp in (
                (8e-322, 1.0), (1e-310, 1.0), (1.0, 1e-310)):
            with self.subTest(density=density, cp=cp):
                with self.assertRaises(SolveFailed):
                    solve_thermal_transient_t10(
                        self.mesh,
                        **dict(transient, density_kg_m3=density,
                               specific_heat_J_kgK=cp))
        with self.assertRaises(SolveFailed):
            solve_thermal_transient_t10(
                self.mesh, **dict(transient, conductivity_W_mK=1e-310))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_t10(
                self.mesh, **dict(
                    transient, density_kg_m3=1.5e308,
                    specific_heat_J_kgK=1.5e308))
        with self.assertRaises((ModelError, SolveFailed)):
            solve_thermal_transient_t10(
                long_mesh, **dict(
                    transient, conductivity_W_mK=1.5e308))

    def test_dense_node_limit_and_max_steps(self):
        big = box_t10(1.0, 1.0, 1.0, 6, 2, 2)
        self.assertGreater(len(big.points) - 1, DENSE_NODE_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_t10(
                big, conductivity_W_mK=1.0,
                fixed_temperatures_K={0: 0.0})
        with self.assertRaisesRegex(ModelError, str(DENSE_NODE_LIMIT)):
            solve_thermal_transient_t10(
                big, conductivity_W_mK=1.0, density_kg_m3=1.0,
                specific_heat_J_kgK=1.0, fixed_temperatures_K={0: 0.0},
                dt_s=0.1, n_steps=1, initial_temperatures_K=0.0)
        with self.assertRaises(ModelError):
            solve_thermal_transient_t10(
                self.mesh, **dict(
                    self.transient_base, n_steps=MAX_STEPS + 1))

    def test_astra_regressions_mixed_flux_cancellation_and_cn_zero_bprev(self):
        # 1. Mixed-scale temperatures where 1.5e170 cancels in qx and qy
        # must preserve qx = qy = 3e-170 and qz = 3e170 without underflow.
        mesh = unit_t10()
        fixed = dict.fromkeys(range(10), 0.0)
        fixed.update({4: 1.5e170, 5: 1.5e170, 6: 1.5e170, 7: 3e-170})
        r = solve_thermal_t10(
            mesh, conductivity_W_mK=1.0, fixed_temperatures_K=fixed)
        qx, qy, qz = r.element_fluxes_W_m2[0]
        self.assertTrue(math.isclose(qx, 3e-170, rel_tol=1e-12))
        self.assertTrue(math.isclose(qy, 3e-170, rel_tol=1e-12))
        self.assertTrue(math.isclose(qz, 3e170, rel_tol=1e-12))

        # 2. Crank-Nicolson with dt = 2*C_00/K_00 (B_prev == 0) must succeed.
        for form, dt in (
                ("consistent", 0.01587301587301588),
                ("lumped", 0.030864197530864203)):
            with self.subTest(capacity_formulation=form):
                tr = solve_thermal_transient_t10(
                    mesh, conductivity_W_mK=1.0, density_kg_m3=1.0,
                    specific_heat_J_kgK=1.0, initial_temperatures_K=1.0,
                    fixed_temperatures_K={i: 0.0 for i in range(1, 10)},
                    dt_s=dt, n_steps=1, scheme="crank_nicolson",
                    capacity_formulation=form)
                self.assertAlmostEqual(
                    tr.steps[-1].temperatures_K[0], 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
