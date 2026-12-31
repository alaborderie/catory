"""Analyse harmonique FRF et post-traitement des contraintes de l'éditeur."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

EDITOR = Path(__file__).resolve().parents[1]
ROOT = EDITOR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.editor import (  # noqa: E402
    Constraint, EditorModel, ElasticMaterial, Groups, ModelError, NodalForce,
    Node, Triangle, run_harmonic_analysis, run_modal_analysis,
    run_stress_analysis,
)
from ui.editor import analysis as editor_analysis  # noqa: E402
from ui.editor import solve as editor_solve  # noqa: E402
import ui.editor.run as editor_run  # noqa: E402

import catory  # noqa: E402

EDITOR_RUN = EDITOR / "run.py"


def make_grid(nx, ny, *, length=1.0, height=0.05, E=210e9, nu=0.0,
              thickness=0.01, hypothesis="plane_stress", constraints=(),
              forces=(), groups=None):
    def node_id(i, j):
        return j * (nx + 1) + i + 1

    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append(Node(
                node_id(i, j), length * i / nx, height * j / ny))
    triangles = []
    identifier = 0
    for j in range(ny):
        for i in range(nx):
            a = node_id(i, j)
            b = node_id(i + 1, j)
            c = node_id(i, j + 1)
            d = node_id(i + 1, j + 1)
            identifier += 1
            triangles.append(Triangle(identifier, a, b, d))
            identifier += 1
            triangles.append(Triangle(identifier, a, d, c))
    return EditorModel(
        nodes, triangles, ElasticMaterial(E, nu), thickness,
        constraints=list(constraints), forces=list(forces), groups=groups,
        hypothesis=hypothesis)


def clamp_left(model):
    return [
        constraint
        for node in model.nodes if abs(node.x_m) <= 1e-12
        for constraint in (Constraint(node.id, "x", 0.0),
                           Constraint(node.id, "y", 0.0))
    ]


def loaded_bar_model(nx=4, ny=1, height=0.05, force=1000.0):
    base = make_grid(nx, ny, height=height)
    constraints = clamp_left(base)
    tip = sorted(node.id for node in base.nodes
                 if abs(node.x_m - 1.0) <= 1e-12)
    forces = [NodalForce(node, "x", force / len(tip)) for node in tip]
    return make_grid(
        nx, ny, height=height, constraints=constraints, forces=forces)


def bending_model(nx=6, ny=2, height=0.2, force=100.0):
    base = make_grid(nx, ny, height=height)
    constraints = clamp_left(base)
    tip = sorted(node.id for node in base.nodes
                 if abs(node.x_m - 1.0) <= 1e-12)
    forces = [NodalForce(node, "y", force / len(tip)) for node in tip]
    return make_grid(
        nx, ny, height=height, constraints=constraints, forces=forces)


def axisymmetric_model():
    nodes = [
        Node(1, 0.0, 0.0),
        Node(2, 1.0, 0.0),
        Node(3, 1.0, 1.0),
        Node(4, 0.0, 1.0),
    ]
    triangles = [Triangle(1, 1, 2, 3), Triangle(2, 1, 3, 4)]
    return EditorModel(
        nodes, triangles, ElasticMaterial(210e9, 0.3), 0.01,
        hypothesis="axisymmetric")


def plane_stress_fake_result(model, *, sxx=100e6, syy=0.0, sxy=0.0):
    vm = math.sqrt(sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy)
    count_nodes = len(model.nodes)
    count_elements = len(model.triangles)
    return SimpleNamespace(
        iterations=2,
        residual=1e-12,
        displacement=[[0.0, 0.0] for _ in range(count_nodes)],
        reaction=[[0.0, 0.0] for _ in range(count_nodes)],
        stress=[(sxx, syy, sxy) for _ in range(count_elements)],
        von_mises=[vm for _ in range(count_elements)],
    )


class HarmonicAnalysisTests(unittest.TestCase):
    def test_static_limit_at_zero_hz_and_read_only(self):
        model = loaded_bar_model(4, 1, height=0.05)
        before = model.to_json()
        result = run_harmonic_analysis(
            model, frequencies_Hz=[0.0], density_kg_m3=7850.0)
        self.assertEqual(model.to_json(), before)
        self.assertEqual(result.dim, 2)
        self.assertEqual(result.n_nodes, len(model.nodes))
        self.assertEqual(result.n_elements, len(model.triangles))
        self.assertEqual(result.n_free_dofs, 16)
        self.assertEqual(len(result.steps), 1)
        step = result.steps[0]
        self.assertEqual(step.frequency_Hz, 0.0)
        self.assertLess(step.relative_residual, 1e-10)
        expected_mass = 7850.0 * 1.0 * 0.05 * 0.01
        self.assertAlmostEqual(
            result.total_mass_kg, expected_mass, places=12)
        # Barre axiale : u = F L / (E A), exacte pour une discrétisation T3
        # régulière en charge nodale répartie.
        expected = 1000.0 / (210e9 * 0.05 * 0.01)
        axial_tip = [abs(real[0])
                     for real in step.displacements_real]
        self.assertAlmostEqual(max(axial_tip), expected, places=14)
        self.assertTrue(all(abs(imag[0]) < 1e-18
                            for imag in step.displacements_imag))
        payload = result.to_dict()
        json.dumps(payload, allow_nan=False)
        self.assertEqual(len(payload["steps"]), 1)

    def test_damped_resonance_peak_matches_modal_frequency(self):
        model = bending_model(6, 2, height=0.2)
        modal = run_modal_analysis(
            model, density_kg_m3=7850.0, n_modes=1)
        f1 = modal.modes[0].frequency_hz
        frequencies = [0.0, 0.5 * f1, f1, 2.0 * f1]
        result = run_harmonic_analysis(
            model, frequencies_Hz=frequencies, density_kg_m3=7850.0,
            structural_damping=0.05)
        self.assertEqual(
            [step.frequency_Hz for step in result.steps], frequencies)
        for step in result.steps:
            self.assertLess(step.relative_residual, 1e-10)
            self.assertTrue(math.isfinite(step.max_amplitude_m))
        peak = max(result.steps, key=lambda step: step.max_amplitude_m)
        self.assertEqual(peak.frequency_Hz, f1)
        others = [step.max_amplitude_m for step in result.steps
                  if step is not peak]
        self.assertGreater(peak.max_amplitude_m, 5.0 * max(others))
        self.assertEqual(result.structural_damping, 0.05)

    def test_structural_and_rayleigh_damping_reduce_amplitude(self):
        model = bending_model(6, 2, height=0.2)
        f1 = run_modal_analysis(
            model, density_kg_m3=7850.0, n_modes=1
        ).modes[0].frequency_hz
        frequency = [0.98 * f1]
        reference = run_harmonic_analysis(
            model, frequencies_Hz=frequency, density_kg_m3=7850.0)
        structural = run_harmonic_analysis(
            model, frequencies_Hz=frequency, density_kg_m3=7850.0,
            structural_damping=0.1)
        alpha = run_harmonic_analysis(
            model, frequencies_Hz=frequency, density_kg_m3=7850.0,
            rayleigh_alpha=100.0)
        beta = run_harmonic_analysis(
            model, frequencies_Hz=frequency, density_kg_m3=7850.0,
            rayleigh_beta=1e-4)
        lumped = run_harmonic_analysis(
            model, frequencies_Hz=frequency, density_kg_m3=7850.0,
            mass_formulation="lumped")
        base = reference.steps[0].max_amplitude_m
        self.assertLess(
            structural.steps[0].max_amplitude_m, 0.8 * base)
        self.assertLess(alpha.steps[0].max_amplitude_m, 0.9 * base)
        self.assertLess(beta.steps[0].max_amplitude_m, 0.8 * base)
        self.assertEqual(alpha.rayleigh_alpha, 100.0)
        self.assertEqual(beta.rayleigh_beta, 1e-4)
        self.assertEqual(structural.structural_damping, 0.1)
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertNotEqual(
            lumped.steps[0].max_amplitude_m, base)

    def test_refuses_axisymmetric_prescribed_thermal_and_limits(self):
        axisymmetric = loaded_bar_model(2, 1)
        axisymmetric.hypothesis = "axisymmetric"
        with self.assertRaises(ModelError) as caught:
            run_harmonic_analysis(
                axisymmetric, frequencies_Hz=[0.0], density_kg_m3=7850.0)
        self.assertIn("axisym", str(caught.exception).lower())

        prescribed = make_grid(
            2, 1,
            constraints=[Constraint(1, "x", 0.0),
                         Constraint(1, "y", 0.0),
                         Constraint(2, "y", 1e-5)],
            forces=[NodalForce(3, "x", 10.0)])
        with self.assertRaises(ModelError) as caught:
            run_harmonic_analysis(
                prescribed, frequencies_Hz=[0.0], density_kg_m3=7850.0)
        self.assertIn("homogènes", str(caught.exception))

        thermal = loaded_bar_model(2, 1)
        thermal.set_thermal_load(1e-5, 300.0, 350.0)
        with self.assertRaises(ModelError) as caught:
            run_harmonic_analysis(
                thermal, frequencies_Hz=[0.0], density_kg_m3=7850.0)
        self.assertIn("thermique", str(caught.exception))

        group_model = make_grid(
            2, 1, groups=Groups(cells={"all": tuple(range(1, 5))}))
        group_model.assign_material("all", 70e9, 0.33)
        with self.assertRaises(ModelError):
            run_harmonic_analysis(
                group_model, frequencies_Hz=[0.0], density_kg_m3=7850.0)

        model = loaded_bar_model(2, 1)
        bad_frequencies = ([], [float("nan")], [-1.0], [float("inf")],
                           [float("-inf")], [True], [[0.0]], [10 ** 5000],
                           [1.0] * 501)
        for index, value in enumerate(bad_frequencies):
            with self.subTest(frequencies=index):
                with self.assertRaises(ModelError):
                    run_harmonic_analysis(
                        model, frequencies_Hz=value, density_kg_m3=7850.0)
        with self.assertRaises(ModelError):
            run_harmonic_analysis(
                model, frequencies_Hz=1.0, density_kg_m3=7850.0)
        with self.assertRaises(ModelError):
            run_harmonic_analysis(
                model, frequencies_Hz=[0.0], density_kg_m3=7850.0,
                mass_formulation="bad")

    def test_refuses_invalid_numbers_without_formatting(self):
        model = loaded_bar_model(2, 1)
        common = {"frequencies_Hz": [0.0], "density_kg_m3": 7850.0}
        for value in (True, False, float("nan"), float("inf"),
                      float("-inf"), 10 ** 5000, -(10 ** 5000)):
            with self.subTest(parameter="density", value=type(value).__name__):
                with self.assertRaises(ModelError) as caught:
                    run_harmonic_analysis(
                        model, **dict(common, density_kg_m3=value))
                text = str(caught.exception)
                self.assertIn("density_kg_m3", text)
                self.assertLess(len(text), 200)
            for name in ("rayleigh_alpha", "rayleigh_beta",
                         "structural_damping"):
                with self.subTest(parameter=name,
                                  value=type(value).__name__):
                    with self.assertRaises(ModelError) as caught:
                        run_harmonic_analysis(
                            model, **dict(common, **{name: value}))
                    text = str(caught.exception)
                    self.assertIn(name, text)
                    self.assertLess(len(text), 200)
        for value in (0.0, -1.0):
            with self.subTest(density=value):
                with self.assertRaises(ModelError):
                    run_harmonic_analysis(
                        model, **dict(common, density_kg_m3=value))
        for value in (-1.0, -0.5):
            for name in ("rayleigh_alpha", "rayleigh_beta",
                         "structural_damping"):
                with self.subTest(parameter=name, negative=value):
                    with self.assertRaises(ModelError):
                        run_harmonic_analysis(
                            model, **dict(common, **{name: value}))

    def test_refuses_dense_limit_and_exact_undamped_resonance(self):
        big = make_grid(14, 8, height=0.5)
        with self.assertRaises(ModelError) as caught:
            run_harmonic_analysis(
                big, frequencies_Hz=[0.0], density_kg_m3=7850.0)
        self.assertIn("120", str(caught.exception))

        model = bending_model(6, 2, height=0.2)
        f1 = run_modal_analysis(
            model, density_kg_m3=7850.0, n_modes=1
        ).modes[0].frequency_hz
        with self.assertRaises(ModelError):
            run_harmonic_analysis(
                model, frequencies_Hz=[f1], density_kg_m3=7850.0)


class StressAnalysisTests(unittest.TestCase):
    def test_plane_stress_uniaxial_and_plane_strain(self):
        model = make_grid(1, 1, height=0.05)
        before = model.to_json()
        components = [
            {"sxx_Pa": 100e6, "syy_Pa": 0.0, "sxy_Pa": 0.0}
            for _ in model.triangles
        ]
        report = run_stress_analysis(model, {"elements": components})
        self.assertEqual(model.to_json(), before)
        self.assertEqual(report.hypothesis, "plane_stress")
        self.assertEqual(report.n_nodes, 4)
        self.assertEqual(report.n_elements, 2)
        for element in report.elements:
            self.assertEqual(element.sigma1_Pa, 100e6)
            self.assertEqual(element.sigma2_Pa, 0.0)
            self.assertEqual(element.sigma3_Pa, 0.0)
            self.assertEqual(element.von_mises_Pa, 100e6)
            self.assertEqual(element.tresca_Pa, 100e6)
            self.assertAlmostEqual(element.hydrostatic_Pa, 100e6 / 3.0)
            self.assertEqual(element.max_in_plane_shear_Pa, 50e6)
            self.assertEqual(element.angle_deg, 0.0)
        self.assertEqual(report.max_von_mises_Pa, 100e6)
        self.assertEqual(report.max_tresca_Pa, 100e6)
        self.assertEqual(report.max_principal_Pa, 100e6)
        self.assertEqual(report.min_principal_Pa, 0.0)
        self.assertEqual(report.critical_element_id, 1)
        self.assertEqual(report.critical_element_index, 0)
        self.assertEqual(len(report.nodal_average), len(model.nodes))
        self.assertEqual(
            [item.node_id for item in report.nodal_average],
            [node.id for node in model.nodes])
        for node in report.nodal_average:
            self.assertEqual(node.sxx_Pa, 100e6)
        json.dumps(report.to_dict(), allow_nan=False)

        strain = make_grid(1, 1, height=0.05, hypothesis="plane_strain")
        strain_components = [
            {"sxx_Pa": 100e6, "syy_Pa": 0.0, "sxy_Pa": 0.0,
             "szz_Pa": 30e6}
            for _ in strain.triangles
        ]
        strain_report = run_stress_analysis(
            strain, {"elements": strain_components})
        expected = catory.principal_stresses_2d(
            100e6, 0.0, 0.0, szz=30e6)
        element = strain_report.elements[0]
        self.assertEqual(element.sigma1_Pa, expected.sigma_1_Pa)
        self.assertEqual(element.sigma2_Pa, expected.sigma_2_Pa)
        self.assertEqual(element.sigma3_Pa, expected.sigma_3_Pa)
        self.assertEqual(element.sigma2_Pa, 30e6)
        self.assertEqual(element.von_mises_Pa, expected.von_mises_Pa)
        self.assertAlmostEqual(element.hydrostatic_Pa, 130e6 / 3.0)
        self.assertEqual(element.max_in_plane_shear_Pa, 50e6)

    def test_pure_shear_angle_and_principal_stresses(self):
        model = make_grid(1, 1, height=0.05)
        tau = 50e6
        components = [
            {"sxx_Pa": 0.0, "syy_Pa": 0.0, "sxy_Pa": tau}
            for _ in model.triangles
        ]
        report = run_stress_analysis(model, {"elements": components})
        element = report.elements[0]
        self.assertAlmostEqual(element.angle_deg, 45.0)
        self.assertAlmostEqual(element.sigma1_Pa, tau)
        self.assertAlmostEqual(element.sigma3_Pa, -tau)
        self.assertAlmostEqual(element.principal_in_plane[0], tau)
        self.assertAlmostEqual(element.principal_in_plane[1], -tau)
        self.assertAlmostEqual(element.max_in_plane_shear_Pa, tau)
        expected_vm = math.sqrt(3.0) * tau
        self.assertAlmostEqual(element.von_mises_Pa, expected_vm, places=4)
        self.assertAlmostEqual(element.tresca_Pa, 2.0 * tau)
        self.assertAlmostEqual(element.hydrostatic_Pa, 0.0)
        self.assertEqual(
            report.to_dict()["elements"][0]["principal_in_plane_Pa"],
            [tau, -tau])

    def test_axisymmetric_3d_principal_stresses_and_nodal_average(self):
        model = axisymmetric_model()
        components = [
            {"srr_Pa": 1e6, "szz_Pa": 2e6,
             "stt_Pa": 3e6, "srz_Pa": 0.5e6},
            {"srr_Pa": 10e6, "szz_Pa": 12e6,
             "stt_Pa": 14e6, "srz_Pa": -0.25e6},
        ]
        report = run_stress_analysis(
            model, {"hypothesis": "axisymmetric", "elements": components})
        self.assertEqual(report.hypothesis, "axisymmetric")
        expected = catory.principal_stresses_3d(
            1e6, 2e6, 3e6, 0.5e6, 0.0, 0.0)
        first = report.elements[0]
        self.assertEqual(first.sigma1_Pa, expected.sigma_1_Pa)
        self.assertEqual(first.sigma2_Pa, expected.sigma_2_Pa)
        self.assertEqual(first.sigma3_Pa, expected.sigma_3_Pa)
        self.assertEqual(first.von_mises_Pa, expected.von_mises_Pa)
        self.assertEqual(first.tresca_Pa, expected.tresca_Pa)
        self.assertEqual(first.hydrostatic_Pa, expected.hydrostatic_Pa)
        self.assertEqual(first.srr_Pa, 1e6)
        self.assertEqual(first.szz_Pa, 2e6)
        self.assertEqual(first.stt_Pa, 3e6)
        self.assertEqual(first.srz_Pa, 0.5e6)
        self.assertIn("srr_Pa", first.to_dict())
        self.assertNotIn("sxx_Pa", first.to_dict())
        self.assertEqual(report.critical_element_id, 2)
        self.assertEqual(report.critical_element_index, 1)

        average = {item.node_id: item for item in report.nodal_average}
        self.assertEqual(sorted(average), [1, 2, 3, 4])
        self.assertAlmostEqual(average[1].srr_Pa, 5.5e6)
        self.assertAlmostEqual(average[1].szz_Pa, 7.0e6)
        self.assertAlmostEqual(average[1].stt_Pa, 8.5e6)
        self.assertAlmostEqual(average[1].srz_Pa, 0.125e6)
        self.assertEqual(average[2].srr_Pa, 1e6)
        self.assertEqual(average[4].stt_Pa, 14e6)
        json.dumps(report.to_dict(), allow_nan=False)

        # Même résultat via un objet statique de type SimpleNamespace.
        statique = SimpleNamespace(
            hypothesis="axisymmetric",
            stress=[(1e6, 2e6, 0.5e6), (10e6, 12e6, -0.25e6)],
            stress_tt=[3e6, 14e6],
        )
        object_report = run_stress_analysis(model, statique)
        self.assertEqual(
            object_report.to_dict(), report.to_dict())

    def test_accepts_parsed_editor_static_result_text(self):
        model = make_grid(2, 1, height=0.05)
        fake = plane_stress_fake_result(model, sxx=80e6, syy=20e6, sxy=10e6)
        text = editor_solve.format_result(model, fake)
        from ui.editor.provenance import parse_result
        parsed = parse_result(text, model)
        report = run_stress_analysis(model, parsed)
        self.assertEqual(report.hypothesis, "plane_stress")
        expected = catory.principal_stresses_2d(80e6, 20e6, 10e6)
        self.assertEqual(
            report.elements[0].sigma1_Pa, expected.sigma_1_Pa)
        self.assertEqual(
            report.elements[0].von_mises_Pa, expected.von_mises_Pa)
        self.assertEqual(
            len(report.elements), len(model.triangles))

    def test_refuses_missing_nonfinite_and_incompatible_results(self):
        model = make_grid(1, 1, height=0.05)
        good = {"sxx_Pa": 1e6, "syy_Pa": 0.0, "sxy_Pa": 0.0}
        bad_results = [
            None,
            {},
            {"elements": []},
            {"elements": [good]},
            {"elements": [{"sxx_Pa": 1e6, "syy_Pa": 0.0}] * 2},
            {"stresses": [(1e6, 0.0, 0.0)]},
            {"stresses": [(1e6, 0.0, 0.0, 0.0)] * 2},
            {"hypothesis": "plane_strain",
             "elements": [good, good]},
            {"elements": [dict(good, sxx_Pa=True), good]},
            {"elements": [dict(good, sxx_Pa="1e6"), good]},
            {"elements": [dict(good, sxx_Pa=float("nan")), good]},
            {"elements": [dict(good, sxx_Pa=float("inf")), good]},
            {"elements": [dict(good, sxx_Pa=10 ** 5000), good]},
            {"elements": [dict(good, sxx_Pa=-(10 ** 5000)), good]},
            {"stresses": [(1e6, 0.0, 0.0), (1e6, 0.0, 0.0)],
             "stress_zz": [0.0]},
        ]
        for index, result in enumerate(bad_results):
            with self.subTest(case=index):
                with self.assertRaises(ModelError) as caught:
                    run_stress_analysis(model, result)
                self.assertLess(len(str(caught.exception)), 200)

        axisym = axisymmetric_model()
        with self.assertRaises(ModelError):
            run_stress_analysis(axisym, {
                "hypothesis": "axisymmetric",
                "elements": [{"srr_Pa": 1e6, "szz_Pa": 2e6,
                              "stt_Pa": 3e6}] * 2,
            })
        with self.assertRaises(ModelError):
            run_stress_analysis(axisym, {
                "elements": [{"sxx_Pa": 1e6, "syy_Pa": 0.0,
                              "sxy_Pa": 0.0}] * 2,
            })
        with self.assertRaises(ModelError):
            run_stress_analysis(axisym, {
                "hypothesis": "plane_stress",
                "elements": [{"srr_Pa": 1e6, "szz_Pa": 2e6,
                              "stt_Pa": 3e6, "srz_Pa": 0.0}] * 2,
            })


class HarmonicStressCliTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, model, name="model.json"):
        path = self.directory / name
        model.save(path)
        return path

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, str(EDITOR_RUN), *map(str, arguments)],
            cwd=str(ROOT), capture_output=True, text=True)

    def test_harmonic_text_json_range_and_refusals(self):
        model = loaded_bar_model(4, 1, height=0.05)
        path = self.save(model)
        before = path.read_bytes()

        text_run = self.run_cli(
            "harmonic", path, "--density", "7850", "--freq", "0,100",
            "--structural-damping", "0.05")
        self.assertEqual(text_run.returncode, 0, text_run.stderr)
        self.assertEqual(text_run.stderr, "")
        for expected in (
                "Analyse harmonique 2D", "fréquence", "pic d'amplitude",
                "résidu max"):
            self.assertIn(expected, text_run.stdout)

        json_run = self.run_cli(
            "harmonic", path, "--density", "7850", "--fmin", "0",
            "--fmax", "200", "--nfreq", "3", "--rayleigh-alpha", "100",
            "--rayleigh-beta", "1e-6", "--structural-damping", "0.02",
            "--mass", "lumped", "--json")
        self.assertEqual(json_run.returncode, 0, json_run.stderr)
        self.assertNotIn("NaN", json_run.stdout)
        payload = json.loads(
            json_run.stdout,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(token)))
        self.assertEqual(
            [step["frequency_Hz"] for step in payload["steps"]],
            [0.0, 100.0, 200.0])
        self.assertEqual(payload["mass_formulation"], "lumped")
        self.assertEqual(payload["rayleigh_alpha"], 100.0)
        self.assertEqual(payload["rayleigh_beta"], 1e-6)
        self.assertEqual(payload["structural_damping"], 0.02)
        self.assertEqual(path.read_bytes(), before)

        for arguments in (
                ("--density", "7850", "--freq", "-1"),
                ("--density", "7850", "--freq", "nan"),
                ("--density", "0", "--freq", "0"),
                ("--density", "7850", "--freq", "0",
                 "--fmin", "0", "--fmax", "1", "--nfreq", "2"),
                ("--density", "7850", "--fmin", "0", "--fmax", "1")):
            with self.subTest(arguments=arguments):
                proc = self.run_cli("harmonic", path, *arguments)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(proc.stdout, "")
                self.assertTrue(proc.stderr.startswith("erreur :"))

        axisym = axisymmetric_model()
        axisym_path = self.save(axisym, "axisym.json")
        proc = self.run_cli(
            "harmonic", axisym_path, "--density", "7850", "--freq", "0")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("axisym", proc.stderr.lower())

        bending = bending_model(6, 2, height=0.2)
        bending_path = self.save(bending, "bending.json")
        f1 = run_modal_analysis(
            bending, density_kg_m3=7850.0, n_modes=1
        ).modes[0].frequency_hz
        proc = self.run_cli(
            "harmonic", bending_path, "--density", "7850",
            "--freq", repr(f1))
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))

    def test_stress_text_json_text_and_json_results_and_refusals(self):
        model = make_grid(2, 1, height=0.05)
        path = self.save(model)
        before = path.read_bytes()
        fake = plane_stress_fake_result(model, sxx=80e6, syy=20e6, sxy=10e6)
        result_text = editor_solve.format_result(model, fake)
        result_path = self.directory / "result.txt"
        result_path.write_text(result_text, encoding="ascii")

        text_run = self.run_cli(
            "stress", path, "--result", result_path)
        self.assertEqual(text_run.returncode, 0, text_run.stderr)
        self.assertEqual(text_run.stderr, "")
        for expected in (
                "Post-traitement des contraintes", "von Mises max",
                "Tresca max", "σ1 max", "σ3 min", "élément critique"):
            self.assertIn(expected, text_run.stdout)

        json_run = self.run_cli(
            "stress", path, "--result", result_path, "--json")
        self.assertEqual(json_run.returncode, 0, json_run.stderr)
        self.assertNotIn("NaN", json_run.stdout)
        payload = json.loads(
            json_run.stdout,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(token)))
        self.assertEqual(payload["hypothesis"], "plane_stress")
        self.assertEqual(payload["n_nodes"], len(model.nodes))
        self.assertEqual(payload["n_elements"], len(model.triangles))
        self.assertEqual(len(payload["elements"]), len(model.triangles))
        self.assertEqual(len(payload["nodal_average"]), len(model.nodes))
        expected = catory.principal_stresses_2d(80e6, 20e6, 10e6)
        self.assertEqual(
            payload["elements"][0]["sigma1_Pa"], expected.sigma_1_Pa)
        self.assertEqual(
            payload["critical_element_id"], payload["elements"][0][
                "element_id"])
        self.assertEqual(path.read_bytes(), before)

        json_result = {
            "hypothesis": "plane_stress",
            "elements": [{"sxx_Pa": 100e6, "syy_Pa": 0.0, "sxy_Pa": 0.0}
                         for _ in model.triangles],
        }
        json_result_path = self.directory / "result.json"
        json_result_path.write_text(
            json.dumps(json_result), encoding="utf-8")
        proc = self.run_cli(
            "stress", path, "--result", json_result_path, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        json_payload = json.loads(proc.stdout)
        self.assertEqual(json_payload["max_von_mises_Pa"], 100e6)

        # Résultat incompatible avec le modèle, résultat absent, JSON NaN.
        other = make_grid(3, 1, height=0.05)
        other_result = editor_solve.format_result(
            other, plane_stress_fake_result(other))
        incompatible = self.directory / "other.txt"
        incompatible.write_text(other_result, encoding="ascii")
        proc = self.run_cli(
            "stress", path, "--result", incompatible)
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))

        proc = self.run_cli(
            "stress", path, "--result", self.directory / "absent.txt")
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))

        bad_json = self.directory / "bad.json"
        bad_json.write_text(
            '{"elements":[{"sxx_Pa":NaN,"syy_Pa":0,"sxy_Pa":0}]}',
            encoding="utf-8")
        proc = self.run_cli("stress", path, "--result", bad_json)
        self.assertEqual(proc.returncode, 1)
        self.assertTrue(proc.stderr.startswith("erreur :"))

        proc = self.run_cli("stress", path)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")

    def test_astra_regressions_stress_cli_and_numerics(self):
        # 1. CLI stress must refuse symlink and FIFO without blocking.
        model = make_grid(1, 1, height=0.1)
        path = self.directory / "astra.json"
        model.save(path)
        res_file = self.directory / "res.json"
        res_file.write_text(json.dumps({
            "hypothesis": "plane_stress",
            "elements": [{"sxx_Pa": 10.0, "syy_Pa": 0.0, "sxy_Pa": 0.0}
                         for _ in model.triangles],
        }), encoding="utf-8")
        sym = self.directory / "sym.json"
        sym.symlink_to(res_file)
        proc = self.run_cli("stress", path, "--result", sym)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("lien symbolique", proc.stderr)

        fifo = self.directory / "pipe.json"
        os.mkfifo(fifo)
        proc = self.run_cli("stress", path, "--result", fifo)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("non régulier", proc.stderr)

        # 2. Max in-plane shear under 1e20 Pa hydrostatic + 1 Pa shear = 1 Pa.
        axi = axisymmetric_model()
        axi_report = run_stress_analysis(axi, {
            "hypothesis": "axisymmetric",
            "elements": [{
                "srr_Pa": 1e20, "szz_Pa": 1e20, "stt_Pa": 1e20, "srz_Pa": 1.0,
            } for _ in axi.triangles],
        })
        self.assertAlmostEqual(
            axi_report.elements[0].max_in_plane_shear_Pa, 1.0, places=12)
        self.assertAlmostEqual(
            axi_report.elements[0].tresca_Pa, 2.0, places=12)

        # 3. Nodal averaging at mixed scales (1e-200 vs 1e307) preserves
        #    1e-200 on nodes touching only element 0.
        mixed = run_stress_analysis(model, {
            "hypothesis": "plane_stress",
            "stresses": [[1e-200, 0.0, 0.0], [1e307, 0.0, 0.0]],
        })
        by_node = {item.node_id: item for item in mixed.nodal_average}
        # Find node belonging exclusively to triangle 0.
        t0_nodes = set(model.triangles[0].nodes)
        t1_nodes = set(model.triangles[1].nodes)
        only_t0 = next(iter(t0_nodes - t1_nodes))
        self.assertAlmostEqual(
            by_node[only_t0].sxx_Pa, 1e-200, delta=1e-212)

        # 4. Incomplete plane_strain result without stress_zz / szz_Pa refused.
        ps_model = make_grid(1, 1, height=0.1, hypothesis="plane_strain")
        with self.assertRaises(ModelError):
            run_stress_analysis(ps_model, {
                "hypothesis": "plane_strain",
                "stresses": [[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            })
        with self.assertRaises(ModelError):
            run_stress_analysis(ps_model, {
                "hypothesis": "plane_strain",
                "elements": [{"sxx_Pa": 100.0, "syy_Pa": 0.0, "sxy_Pa": 0.0},
                             {"sxx_Pa": 100.0, "syy_Pa": 0.0, "sxy_Pa": 0.0}],
            })

        # 5. Element IDs in result["elements"] are respected (and validated).
        reordered = run_stress_analysis(model, {
            "hypothesis": "plane_stress",
            "elements": [
                {"element_id": 2, "sxx_Pa": 2.0, "syy_Pa": 0.0, "sxy_Pa": 0.0},
                {"element_id": 1, "sxx_Pa": 1.0, "syy_Pa": 0.0, "sxy_Pa": 0.0},
            ],
        })
        self.assertEqual(reordered.critical_element_id, 2)
        self.assertEqual(reordered.elements[0].element_id, 1)
        self.assertEqual(reordered.elements[0].sxx_Pa, 1.0)
        self.assertEqual(reordered.elements[1].element_id, 2)
        self.assertEqual(reordered.elements[1].sxx_Pa, 2.0)


if __name__ == "__main__":
    unittest.main()
