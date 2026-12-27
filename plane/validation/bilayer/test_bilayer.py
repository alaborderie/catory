"""Tests of the bilayer validation lot, standard library only.

Run from the repository root after building ``plane`` and ``thermal``:

    python3 -m unittest discover -s plane/validation/bilayer -v
"""

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(REPOSITORY / "python"))
sys.path.insert(0, str(REPOSITORY / "plane" / "validation" / "thermoelastic"))
sys.path.insert(0, str(HERE))

import catory  # noqa: E402
import measure  # noqa: E402
import oracles  # noqa: E402

PLANE_BINARY = REPOSITORY / "plane" / "build" / "plane"
THERMAL_BINARY = REPOSITORY / "thermal" / "build" / "thermal"


def strict_json(path):
    def reject(token):
        raise ValueError(f"not strict JSON: {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def fraction_reference():
    """Independent exact-Fraction reference for the bilayer case."""
    height = Fraction(1, 10)
    length = Fraction(2, 5)
    thickness = Fraction(1, 100)
    conductivity = (Fraction(10), Fraction(30))
    young = (Fraction(210) * 10 ** 9, Fraction(70) * 10 ** 9)
    poisson = (Fraction(3, 10), Fraction(33, 100))
    alpha = (Fraction(12, 10 ** 6), Fraction(24, 10 ** 6))
    t_bottom, t_top, reference = Fraction(100), Fraction(20), Fraction(20)
    flux = (t_bottom - t_top) / (
        height / conductivity[0] + height / conductivity[1])
    interface = t_bottom - flux * height / conductivity[0]
    bounds = (Fraction(0), height, 2 * height)
    temperatures = (t_bottom, interface, t_top)
    m0 = m1 = m2 = n0 = n1 = Fraction(0)
    records = []
    for index in range(2):
        y0, y1 = bounds[index], bounds[index + 1]
        slope = (temperatures[index + 1] - temperatures[index]) / height
        c0 = (temperatures[index] - reference) - slope * y0
        i1 = (y1 * y1 - y0 * y0) / 2
        i2 = (y1 ** 3 - y0 ** 3) / 3
        m0 += young[index] * height
        m1 += young[index] * i1
        m2 += young[index] * i2
        n0 += young[index] * alpha[index] * (c0 * height + slope * i1)
        n1 += young[index] * alpha[index] * (c0 * i1 + slope * i2)
        records.append((y0, y1, slope, c0))
    determinant = m0 * m2 - m1 * m1
    a = (n0 * m2 - n1 * m1) / determinant
    b = (m0 * n1 - m1 * n0) / determinant
    stresses = []
    for index, (y0, y1, slope, c0) in enumerate(records):
        def sigma(y, index=index, slope=slope, c0=c0):
            return young[index] * (
                (a + b * y) - alpha[index] * (c0 + slope * y))
        stresses.append((sigma(y0), sigma(y1)))
    l0, h0 = stresses[0]
    l1, h1 = stresses[1]
    forces = tuple(thickness * height * (2 * low + high) / 6
                   for low, high in stresses)
    upper = tuple(thickness * height * (low + 2 * high) / 6
                  for low, high in stresses)
    return {
        "height": height, "length": length, "thickness": thickness,
        "flux": flux, "interface": interface, "a": a, "b": b,
        "stresses": stresses,
        "nodal_lower": forces, "nodal_upper": upper,
        "sum_lh": l0 + h0 + l1 + h1,
        "weighted": (l0 + 2 * h0) + (4 * l1 + 5 * h1),
        "force_total": sum(forces) + sum(upper),
        "moment_total": (height * upper[0] + height * forces[1]
                         + 2 * height * upper[1]),
    }


class AnalyticReference(unittest.TestCase):
    def test_oracle_matches_goal_values_and_exact_fractions(self):
        exact = fraction_reference()
        materials = measure.materials_from_properties()
        reference = measure.reference_for(materials)
        self.assertEqual(reference["T_interfaces"], [100.0, 40.0, 20.0])
        self.assertAlmostEqual(reference["heat_flux_W_m2"][1], 6000.0, places=9)
        self.assertEqual(float(exact["flux"]), 6000.0)
        self.assertEqual(float(exact["interface"]), 40.0)
        self.assertEqual(exact["a"] * 10 ** 6, Fraction(11040, 13))
        self.assertEqual((exact["a"] + exact["b"] * exact["height"]) * 10 ** 6,
                         Fraction(5160, 13))
        self.assertAlmostEqual(
            reference["strain_axial_at_y0"] * 1e6, 11040.0 / 13.0, places=11)
        self.assertAlmostEqual(
            (reference["strain_axial_at_y0"]
             + reference["strain_gradient_per_m"] * measure.LAYER_HEIGHT) * 1e6,
            5160.0 / 13.0, places=11)
        self.assertAlmostEqual(
            oracles.multilayer_temperature(reference, 0.05), 70.0, places=12)
        self.assertAlmostEqual(
            oracles.multilayer_temperature(reference, 0.15), 30.0, places=12)
        self.assertEqual(reference["layers"][0]["sigma_xx_y1_Pa"],
                         reference["layers"][0]["sigma_xx_const_Pa"]
                         + reference["layers"][0]["sigma_xx_slope_Pa_per_m"] * 0.1)
        self.assertAlmostEqual(
            reference["layers"][0]["sigma_xx_y1_Pa"] / 1e6,
            32.953846, delta=5e-7)
        self.assertAlmostEqual(
            reference["layers"][1]["sigma_xx_y0_Pa"] / 1e6,
            -5.815385, delta=5e-7)
        for index, (low, high) in enumerate(exact["stresses"]):
            layer = reference["layers"][index]
            self.assertLessEqual(abs(float(low) - layer["sigma_xx_y0_Pa"]),
                                 1e-4)
            self.assertLessEqual(abs(float(high) - layer["sigma_xx_y1_Pa"]),
                                 1e-4)
        # Analytical stress identities are exact in rational arithmetic.
        self.assertEqual(exact["sum_lh"], 0)
        self.assertEqual(exact["weighted"], 0)
        self.assertEqual(exact["force_total"], 0)
        self.assertEqual(exact["moment_total"], 0)
        self.assertLessEqual(
            abs(reference["layers"][0]["sigma_xx_y0_Pa"]
                + reference["layers"][0]["sigma_xx_y1_Pa"]
                + reference["layers"][1]["sigma_xx_y0_Pa"]
                + reference["layers"][1]["sigma_xx_y1_Pa"]),
            1e-5)
        weighted = (
            reference["layers"][0]["sigma_xx_y0_Pa"]
            + 2.0 * reference["layers"][0]["sigma_xx_y1_Pa"]
            + 4.0 * reference["layers"][1]["sigma_xx_y0_Pa"]
            + 5.0 * reference["layers"][1]["sigma_xx_y1_Pa"])
        self.assertLessEqual(abs(weighted), 1e-5)
        uy_l = oracles.multilayer_displacement(
            reference, measure.LENGTH, 0.0)[1]
        self.assertAlmostEqual(uy_l,
                               -0.5 * reference["strain_gradient_per_m"]
                               * measure.LENGTH ** 2, places=15)
        self.assertAlmostEqual(uy_l,
                               -0.5 * float(exact["b"]) * 0.4 ** 2,
                               places=15)

    def test_end_loads_are_integrated_edge_by_edge_without_smoothing(self):
        exact = fraction_reference()
        materials = measure.materials_from_properties()
        reference = measure.reference_for(materials)
        mesh = measure.make_mesh(2)  # one edge per layer on each end
        forces = measure.end_loads(mesh, reference)
        h = float(exact["height"])
        expected = {}
        # Explicit nodal values per end: y=0 gets lower-layer lower value,
        # y=0.1 sums the two layer contributions, y=0.2 gets upper top value.
        end_values = (
            (0.0, float(exact["nodal_lower"][0])),
            (h, float(exact["nodal_upper"][0] + exact["nodal_lower"][1])),
            (2.0 * h, float(exact["nodal_upper"][1])),
        )
        for sign, x in ((-1.0, 0.0), (1.0, measure.LENGTH)):
            for y, value in end_values:
                node = measure.node_at(mesh, x, y)
                expected[(node, 0)] = sign * value
        self.assertEqual(set(forces), set(expected))
        for key, value in expected.items():
            self.assertLessEqual(abs(forces[key] - value), 1e-6)
        # Sum and moment of the edge-by-edge nodal loads vanish.
        mesh4 = measure.make_mesh(4)
        reference4 = measure.reference_for(materials)
        forces4 = measure.end_loads(mesh4, reference4)
        zero = [(0.0, 0.0)] * len(mesh4.points)
        totals = oracles.force_moment_totals(
            mesh4, zero, extra_forces=forces4)
        force_scale = measure.scales(reference4, mesh4)[2]
        self.assertLessEqual(abs(totals["sum_fx_N"]), 1e-12 * force_scale)
        self.assertLessEqual(abs(totals["sum_fy_N"]), 1e-12 * force_scale)
        self.assertLessEqual(abs(totals["sum_mz_Nm"]),
                             1e-12 * force_scale * measure.LENGTH)

        # Smoothing the interface (using the mean of both layer limits on both
        # adjacent edges) leaves the resultant zero but breaks the moment
        # identity by 646.15 N m for t = 0.01 m and h = 0.1 m.
        l0, h0 = exact["stresses"][0]
        l1, h1 = exact["stresses"][1]
        average = (h0 + l1) / 2
        smoothed = (
            exact["thickness"] * exact["height"] * (2 * l0 + average) / 6,
            exact["thickness"] * exact["height"] * (l0 + 2 * average) / 6,
            exact["thickness"] * exact["height"] * (2 * average + h1) / 6,
            exact["thickness"] * exact["height"] * (average + 2 * h1) / 6,
        )
        smoothed_moment = (
            exact["height"] * smoothed[1]
            + exact["height"] * smoothed[2]
            + 2 * exact["height"] * smoothed[3])
        self.assertAlmostEqual(float(smoothed_moment), 646.1538461538462,
                               delta=1e-3)


class GeometryAndSupports(unittest.TestCase):
    def test_four_conforming_refined_meshes_and_explicit_supports(self):
        materials = measure.materials_from_properties()
        reference = measure.reference_for(materials)
        for ny in measure.LEVELS:
            with self.subTest(ny=ny):
                mesh = measure.make_mesh(ny)
                self.assertEqual((len(mesh.points), len(mesh.cells)),
                                 ((2 * ny + 1) * (ny + 1), 4 * ny * ny))
                lower, upper = measure.layer_groups(mesh)
                self.assertIsInstance(lower, catory.CellGroup)
                self.assertIsInstance(upper, catory.CellGroup)
                self.assertEqual(lower.mesh, mesh)
                self.assertEqual(set(lower.cells) | set(upper.cells),
                                 set(range(len(mesh.cells))))
                self.assertFalse(set(lower.cells) & set(upper.cells))
                for cell in lower.cells:
                    centroid = sum(mesh.points[n][1] for n in mesh.cells[cell]) / 3
                    self.assertLess(centroid, measure.LAYER_HEIGHT)
                for cell in upper.cells:
                    centroid = sum(mesh.points[n][1] for n in mesh.cells[cell]) / 3
                    self.assertGreater(centroid, measure.LAYER_HEIGHT)
                fixed = measure.fixed_dofs(mesh, reference)
                n0 = measure.node_at(mesh, 0.0, 0.0)
                n_l = measure.node_at(mesh, measure.LENGTH, 0.0)
                self.assertEqual(set(fixed), {(n0, 0), (n0, 1), (n_l, 1)})
                self.assertEqual(fixed[n0, 0], 0.0)
                self.assertEqual(fixed[n0, 1], 0.0)
                self.assertEqual(fixed[n_l, 1],
                                 oracles.multilayer_displacement(
                                     reference, measure.LENGTH, 0.0)[1])
                self.assertNotEqual(fixed[n_l, 1], 0.0)

    def test_build_models_emits_per_cell_materials_and_three_supports(self):
        mesh = measure.make_mesh(4)
        lower, upper = measure.layer_groups(mesh)
        materials = measure.materials_from_properties()
        thermal, plane, reference, fixed, applied = measure.build_models(
            mesh, lower, upper, materials)
        thermal_text = thermal.to_text()
        plane_text = plane.to_text()
        self.assertEqual(
            sum(line.startswith("conductivity_element ") for line in
                thermal_text.splitlines()), len(mesh.cells))
        self.assertEqual(
            sum(line.startswith("material_element ") for line in
                plane_text.splitlines()), len(mesh.cells))
        self.assertEqual(
            sum(line.startswith("fix ") for line in plane_text.splitlines()), 3)
        self.assertIn(f"fix {measure.node_at(mesh, 0.0, 0.0) + 1} y 0.0",
                      plane_text)
        self.assertIn("fix ", plane_text)
        self.assertEqual(len(fixed), 3)
        self.assertTrue(applied)
        self.assertEqual(reference["T_interfaces"][1], 40.0)

    def test_no_hidden_support_is_added_by_thermal_expansion(self):
        mesh = measure.make_mesh(4)
        lower, upper = measure.layer_groups(mesh)
        materials = measure.materials_from_properties()
        thermal, plane, reference, fixed, applied = measure.build_models(
            mesh, lower, upper, materials)
        field = thermal.solve(binary=THERMAL_BINARY)
        plane.thermal_expansion(field, reference=measure.REFERENCE, unit="degC")
        result = plane.solve(binary=PLANE_BINARY)
        self.assertLessEqual(result.residual, 1e-8)
        unsupported = catory.PlaneModel(
            mesh, materials[0].young, materials[0].poisson, measure.THICKNESS)
        unsupported.assign_material(lower, materials[0])
        unsupported.assign_material(upper, materials[1])
        for (node, axis), value in applied.items():
            unsupported.force(node, fx=value)
        unsupported.thermal_expansion(
            field, reference=measure.REFERENCE, unit="degC")
        with self.assertRaises(catory.InputRejected) as caught:
            unsupported.solve(binary=PLANE_BINARY)
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIn("mechanism", str(caught.exception))


class MaterialSubstitution(unittest.TestCase):
    def test_negative_jump_has_positive_relative_error(self):
        level = measure.measure_level(
            8, PLANE_BINARY, THERMAL_BINARY, measure.materials_from_properties()[::-1])
        for method in ("cg", "ldlt"):
            m = level[method]
            self.assertLess(m["interface_jump_expected_Pa"], 0)
            self.assertAlmostEqual(m["interface_jump_error_scaled"],
                                   abs(m["interface_jump_Pa"] /
                                       m["interface_jump_expected_Pa"] - 1))


    def test_swapped_materials_reuse_mesh_groups_and_scenario(self):
        mesh = measure.make_mesh(4)
        lower, upper = measure.layer_groups(mesh)
        materials = measure.materials_from_properties()
        swapped = (materials[1], materials[0])
        thermal, plane, reference, fixed, applied = measure.build_models(
            mesh, lower, upper, swapped)
        self.assertIs(thermal.mesh, mesh)
        self.assertIs(plane.mesh, mesh)
        self.assertEqual(reference["T_interfaces"][1], 80.0)
        field = thermal.solve(binary=THERMAL_BINARY)
        interface = [t for (_, y), t in zip(mesh.points, field.temperature)
                     if abs(y - measure.LAYER_HEIGHT) <= 1e-12]
        self.assertTrue(interface)
        self.assertLessEqual(
            max(abs(t - 80.0) for t in interface), 1e-8)
        for flux in field.flux:
            self.assertLessEqual(abs(flux[0]), 1e-6)
            self.assertLessEqual(abs(flux[1] - 6000.0), 1e-4)
        self.assertLessEqual(abs(field.energy["imbalance_W"]), 1e-9)
        self.assertLessEqual(
            abs(field.energy["boundary_flux_W"] - 24.0), 1e-9)
        plane.thermal_expansion(field, reference=measure.REFERENCE, unit="degC")
        result = plane.solve(binary=PLANE_BINARY)
        self.assertLessEqual(result.residual, 1e-8)
        self.assertTrue(all(math.isfinite(v)
                            for row in result.displacement for v in row))


class RealSolvers(unittest.TestCase):
    def test_single_level_runs_both_real_solvers_and_passes_verdicts(self):
        level = measure.measure_level(
            8, PLANE_BINARY, THERMAL_BINARY)
        limits = measure.thresholds()
        failures = []
        measure.check_thermal([level], limits["thermal"], failures)
        measure.check_mechanics([level], limits["mechanics"], failures)
        self.assertEqual(failures, [])
        for method in ("cg", "ldlt"):
            self.assertEqual(level["thermal"][method]["method"], method)
            self.assertEqual(level[method]["method"], method)
        self.assertEqual(level["thermal"]["cg"]["factor_bytes"], 0)
        self.assertEqual(level["cg"]["factor_bytes"], 0)
        self.assertGreater(level["thermal"]["ldlt"]["factor_bytes"], 0)
        self.assertGreater(level["ldlt"]["factor_bytes"], 0)
        self.assertLessEqual(level["cg"]["residual"], 1e-8)
        self.assertLessEqual(level["ldlt"]["residual"], 1e-8)
        self.assertLessEqual(abs(level["thermal"]["cg"]["imbalance_W"]), 1e-9)
        self.assertLessEqual(abs(level["thermal"]["ldlt"]["imbalance_W"]), 1e-9)
        self.assertLessEqual(level["cg"]["prescribed_error_scaled"], 1e-11)
        self.assertLessEqual(level["cg_ldlt"]["displacement_gap_scaled"], 1e-7)
        self.assertLessEqual(level["cg_ldlt"]["stress_gap_scaled"], 1e-7)
        self.assertLessEqual(level["cg_ldlt"]["reaction_gap_scaled"], 1e-7)

    def test_example_script_runs_end_to_end(self):
        script = REPOSITORY / "python" / "examples" / "bilayer.py"
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "bilayer.vtu"
            env = dict(os.environ, PYTHONPATH=str(REPOSITORY / "python"))
            done = subprocess.run(
                [sys.executable, str(script), str(output)],
                cwd=folder, env=env, capture_output=True, text=True,
                timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(output.is_file())
            ET.parse(output)
            self.assertIn("baseline: interface 40.000000", done.stdout)
            self.assertIn("substituted: interface 80.000000", done.stdout)
            self.assertIn("exact", done.stdout)


class ProvenanceAndVerdicts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = strict_json(HERE / "results.json")
        cls.limits = measure.thresholds()

    def test_recorded_results_match_sources_and_pass(self):
        report = self.report
        self.assertTrue(report["passed"])
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["environment"]["solver_sources_sha256"],
                         measure.sources_sha256(measure.ALL_SOURCE_PATTERNS))
        self.assertEqual([level["ny"] for level in report["levels"]],
                         list(measure.LEVELS))
        self.assertEqual(len(report["levels"]), 4)
        self.assertEqual(report["reference"]["T_interfaces_degC"],
                         [100.0, 40.0, 20.0])
        self.assertAlmostEqual(
            report["reference"]["interface_sigma_xx_Pa"][0] / 1e6,
            32.953846, delta=5e-7)
        self.assertAlmostEqual(
            report["reference"]["interface_sigma_xx_Pa"][1] / 1e6,
            -5.815385, delta=5e-7)
        failures = []
        measure.check_report(report, report["thresholds"], failures)
        self.assertEqual(failures, [])

    def test_verdict_rejects_thermal_faults_and_both_energy_signs(self):
        for imbalance in (-1.0, 1.0):
            with self.subTest(imbalance=imbalance):
                report = copy.deepcopy(self.report)
                metric = report["levels"][0]["thermal"]["cg"]
                metric["imbalance_W"] = imbalance
                metric["energy_imbalance_abs_W"] = abs(imbalance)
                failures = []
                measure.check_thermal(
                    report["levels"], self.limits["thermal"], failures)
                self.assertTrue(
                    any("energy_imbalance_W" in item for item in failures),
                    failures)
        with self.subTest(imbalance=-5e-10):
            report = copy.deepcopy(self.report)
            metric = report["levels"][0]["thermal"]["cg"]
            metric["imbalance_W"] = -5e-10
            metric["energy_imbalance_abs_W"] = 5e-10
            failures = []
            measure.check_thermal(
                report["levels"], self.limits["thermal"], failures)
            self.assertEqual(failures, [])
        cases = (
            ("temperature_error_degC", 1.0, "temperature_error_degC"),
            ("flux_error_scaled", 1.0, "flux_error_scaled"),
            ("boundary_flux_error_W", 1.0, "boundary_flux_error_W"),
            ("reaction_error_W", 1.0, "reaction_error_W"),
        )
        for field, value, token in cases:
            with self.subTest(field=field):
                report = copy.deepcopy(self.report)
                report["levels"][0]["thermal"]["ldlt"][field] = value
                failures = []
                measure.check_thermal(
                    report["levels"], self.limits["thermal"], failures)
                self.assertTrue(any(token in item for item in failures), failures)
        for field, token in (
                ("temperature_gap_degC", "cg_ldlt_temperature_gap_degC"),
                ("flux_gap_scaled", "cg_ldlt_flux_gap_scaled"),
                ("energy_gap_W", "cg_ldlt_energy_gap_W")):
            with self.subTest(gap=field):
                report = copy.deepcopy(self.report)
                report["levels"][0]["thermal_cg_ldlt"][field] = 1.0
                failures = []
                measure.check_thermal(
                    report["levels"], self.limits["thermal"], failures)
                self.assertTrue(any(token in item for item in failures), failures)

    def test_verdict_rejects_mechanical_and_coupling_faults(self):
        cases = (
            ("residual", 1.0, "solver residual"),
            ("prescribed_error_scaled", 1.0, "prescribed_error_scaled"),
            ("support_reaction_scaled", 1.0, "support_reaction_scaled"),
            ("stress_postprocess_gap_scaled", 1.0,
             "stress_postprocess_gap_scaled"),
            ("reaction_force_balance_scaled", 1.0,
             "reaction_force_balance_scaled"),
            ("reaction_moment_balance_scaled", 1.0,
             "reaction_moment_balance_scaled"),
            ("applied_load_force_balance_scaled", 1.0,
             "applied_load_force_balance_scaled"),
            ("applied_load_moment_balance_scaled", 1.0,
             "applied_load_moment_balance_scaled"),
            ("reported_equilibrium_force_scaled", 1.0,
             "reported_equilibrium_force_scaled"),
            ("reported_equilibrium_moment_scaled", 1.0,
             "reported_equilibrium_moment_scaled"),
        )
        for field, value, token in cases:
            with self.subTest(field=field):
                report = copy.deepcopy(self.report)
                report["levels"][0]["cg"][field] = value
                failures = []
                measure.check_mechanics(
                    report["levels"], self.limits["mechanics"], failures)
                self.assertTrue(any(token in item for item in failures), failures)
        for field, token in (
                ("displacement_gap_scaled", "cg_ldlt_displacement_gap_scaled"),
                ("stress_gap_scaled", "cg_ldlt_stress_gap_scaled"),
                ("reaction_gap_scaled", "cg_ldlt_reaction_gap_scaled")):
            with self.subTest(gap=field):
                report = copy.deepcopy(self.report)
                report["levels"][0]["cg_ldlt"][field] = 1.0
                failures = []
                measure.check_mechanics(
                    report["levels"], self.limits["mechanics"], failures)
                self.assertTrue(any(token in item for item in failures), failures)

    def test_missing_interface_jump_fails_each_solver(self):
        for method in ("cg", "ldlt"):
            for error in (1.0, 0.0):
                with self.subTest(method=method, reported_error=error):
                    report = copy.deepcopy(self.report)
                    metrics = report["levels"][-1][method]
                    metrics["interface_jump_Pa"] = 0.0
                    metrics["interface_jump_error_scaled"] = error
                    failures = []
                    measure.check_report(report, self.limits, failures)
                    self.assertTrue(any(f"{method}: interface jump" in f
                                        for f in failures), failures)

    def test_verdict_rejects_convergence_faults(self):
        limits = self.limits["convergence"]
        with self.subTest(case="one_level"):
            report = copy.deepcopy(self.report)
            failures = []
            measure.check_convergence(
                report["levels"][:1], limits, failures)
            self.assertTrue(
                any("at least two" in item for item in failures), failures)
        mutations = (
            ("displacement_not_decreasing", "finest", "cg",
             "displacement_l2_relative", 1.0,
             "displacement error did not decrease"),
            ("stress_not_decreasing", "finest", "cg",
             "stress_l2_error_Pa_m", 1e30,
             "stress error did not decrease"),
            ("zero_order", "finest", "order_u", None, 0.0,
             "non-positive displacement order"),
            ("negative_order", "finest", "order_s", None, -1.0,
             "non-positive stress order"),
            ("fine_order_u_bounds", "finest", "order_u", None, 2.5,
             "finest displacement order"),
            ("fine_order_s_bounds", "finest", "order_s", None, 0.5,
             "finest stress order"),
            ("finest_u_limit", "finest", "cg", "displacement_l2_relative", 0.02,
             "finest displacement L2 relative error above limit"),
            ("finest_s_limit", "finest", "cg", "stress_l2_error_scaled", 0.2,
             "finest stress L2 error above limit"),
        )
        for label, target, section, field, value, token in mutations:
            with self.subTest(label=label):
                report = copy.deepcopy(self.report)
                if target == "finest":
                    level = report["levels"][-1]
                if section in ("order_u", "order_s"):
                    level[section] = value
                else:
                    level[section][field] = value
                failures = []
                measure.check_convergence(report["levels"], limits, failures)
                self.assertTrue(
                    any(token in item for item in failures),
                    (token, failures))


if __name__ == "__main__":
    unittest.main()
