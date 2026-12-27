"""Tests de l'étude de la barre EF élastoplastique en série, stdlib seule.

Les tests de référence n'appellent pas le binaire ; les tests du binaire réel
construisent les cycles, les raffinements et les subdivisions via le vrai
exécutable ``plastic chain``. Les tests négatifs falsifient le rapport
enregistré, détaillé ou agrégé, et exigent un rejet.

    make -C plastic plastic
    python3 -m unittest discover -s plastic/chain_validation -v
"""

import copy
import json
import os
import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))

import measure  # noqa: E402

BINARY = Path(os.environ.get(
    "PLASTIC_BINARY", REPOSITORY / "plastic" / "build" / "plastic"))


def strict_json(path):
    def reject(token):
        raise ValueError(f"JSON non strict : {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def spec_named(name):
    return next(spec for spec in measure.build_cases() if spec["name"] == name)


def case_named(report, name):
    return next(case for case in report["cases"] if case["name"] == name)


def refinement_named(report, name):
    return next(
        item for item in report["refinements"] if item["name"] == name)


def as_fraction(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))


class ReferenceExacte(unittest.TestCase):
    def test_cycle_reference_valeurs_fermees(self):
        spec = spec_named("cycle_reference")
        reference = measure.exact_history(spec)
        self.assertTrue(reference["identities_exact"])
        steps = reference["steps"]
        self.assertEqual(len(steps), 7)
        d_mm = [0, 2, Fraction("4.4"), 2, Fraction("-0.4"),
                Fraction("-2.8"), 0]
        u_mid_mm = [0, 1, Fraction("3.2"), 2, Fraction("0.8"),
                    Fraction("-1.4"), 0]
        force_kn = [0, 20, 24, 0, -24, -28, 0]
        energy_j = [0, 20, Fraction("32.8"), 4, Fraction("32.8"),
                    Fraction("55.2"), 16]
        diss_j = [0, 0, 40, 40, 40, 80, 80]
        step_diss_j = [0, 0, 40, 0, 0, 40, 0]
        tangent = [Fraction(10_000_000), Fraction(10_000_000),
                   Fraction(5_000_000, 3), Fraction(10_000_000),
                   Fraction(10_000_000), Fraction(5_000_000, 3),
                   Fraction(10_000_000)]
        eps_p_left = [0, 0, Fraction("0.002"), Fraction("0.002"),
                      Fraction("0.002"), 0, 0]
        alpha_left = [0, 0, Fraction("0.002"), Fraction("0.002"),
                      Fraction("0.002"), Fraction("0.004"),
                      Fraction("0.004")]
        regimes_left = [
            "elastic", "elastic", "plastic", "elastic",
            "elastic", "plastic", "elastic",
        ]
        for index, step in enumerate(steps):
            self.assertEqual(
                step["displacement_m"], as_fraction(d_mm[index]) / 1000)
            self.assertEqual(
                step["nodes"][1]["u_m"],
                as_fraction(u_mid_mm[index]) / 1000)
            self.assertEqual(
                step["force_N"], as_fraction(force_kn[index]) * 1000)
            self.assertEqual(step["reaction_left_N"], -step["force_N"])
            self.assertEqual(
                step["stored_energy_J"], as_fraction(energy_j[index]))
            self.assertEqual(
                step["cumulative_dissipation_J"],
                as_fraction(diss_j[index]))
            self.assertEqual(
                step["step_dissipation_J"],
                as_fraction(step_diss_j[index]))
            self.assertEqual(
                step["tangent_N_m"], tangent[index])
            self.assertTrue(step["trapezoid_exact_at_step"])
            self.assertEqual(
                step["trapezoid_work_J"],
                step["stored_energy_J"]
                + step["cumulative_dissipation_J"])
            self.assertEqual(
                step["exact_segmented_work_J"], step["trapezoid_work_J"])
            self.assertTrue(step["reference_work_identity_exact"])
            left, right = step["elements"]
            self.assertEqual(left["regime"], regimes_left[index])
            self.assertEqual(left["eps_p"], as_fraction(eps_p_left[index]))
            self.assertEqual(left["alpha"], as_fraction(alpha_left[index]))
            self.assertEqual(right["regime"], "elastic")
            self.assertEqual(right["eps_p"], 0)
            self.assertEqual(right["alpha"], 0)
            if regimes_left[index] == "elastic":
                self.assertEqual(
                    step["tangent_N_m"], step["tangent_N_m"])
            else:
                self.assertEqual(
                    step["tangent_N_m"], Fraction(5_000_000, 3))
            self.assertEqual(step["nodes"][0]["u_m"], 0)
            self.assertEqual(step["nodes"][2]["u_m"],
                             step["displacement_m"])
        self.assertEqual(steps[2]["elements"][0]["yield_Pa"]
                         * 1, Fraction(240_000_000))
        self.assertEqual(steps[5]["elements"][0]["yield_Pa"] * 1,
                         Fraction(280_000_000))

    def test_trajet_grossier_seuils_et_trapeze(self):
        grossier = measure.exact_history(
            spec_named("cycle_reference_grossier"))
        reference = measure.exact_history(spec_named("cycle_reference"))
        self.assertTrue(grossier["identities_exact"])
        steps = grossier["steps"]
        self.assertEqual(len(steps), 4)
        self.assertEqual(
            [step["trapezoid_exact_at_step"] for step in steps],
            [True, False, False, True])
        self.assertEqual(
            steps[1]["direct_trapezoid_increment_J"],
            Fraction("52.8"))
        self.assertEqual(
            steps[1]["exact_work_increment_J"],
            Fraction("72.8"))
        self.assertEqual(
            steps[1]["trapezoid_increment_gap_J"],
            Fraction("-20"))
        self.assertEqual(
            steps[2]["direct_trapezoid_increment_J"],
            Fraction("14.4"))
        self.assertEqual(
            steps[2]["exact_work_increment_J"],
            Fraction("62.4"))
        self.assertEqual(
            steps[2]["trapezoid_increment_gap_J"],
            Fraction("-48"))
        self.assertEqual(steps[3]["trapezoid_work_J"], Fraction(28))
        self.assertEqual(steps[3]["exact_segmented_work_J"], Fraction(96))
        self.assertEqual(
            steps[3]["exact_segmented_work_J"],
            steps[3]["stored_energy_J"]
            + steps[3]["cumulative_dissipation_J"])
        self.assertEqual(len(steps[1]["work_segments"]), 2)
        self.assertEqual(
            steps[1]["work_segments"][0]["displacement_end_m"],
            Fraction("0.002"))
        self.assertEqual(
            steps[1]["work_segments"][0]["force_end_N"],
            Fraction(20_000))
        self.assertEqual(
            steps[1]["work_segments"][0]["work_J"], Fraction(20))
        self.assertEqual(
            steps[1]["work_segments"][1]["work_J"],
            Fraction("52.8"))
        self.assertEqual(len(steps[2]["work_segments"]), 2)
        self.assertEqual(
            steps[2]["work_segments"][0]["displacement_end_m"],
            Fraction("-0.0004"))
        self.assertEqual(
            steps[2]["work_segments"][1]["work_J"], Fraction("62.4"))
        source_indices = (0, 2, 5, 6)
        for coarse, source_index in zip(steps, source_indices):
            source = reference["steps"][source_index]
            for key in ("displacement_m", "force_N", "stored_energy_J",
                        "cumulative_dissipation_J", "step_dissipation_J",
                        "tangent_N_m"):
                self.assertEqual(coarse[key], source[key], (key, source_index))
            for coarse_element, source_element in zip(
                    coarse["elements"], source["elements"]):
                for key in ("strain", "stress_Pa", "eps_p", "alpha",
                            "yield_Pa", "tangent_Pa", "stored_energy_J",
                            "cumulative_dissipation_J", "regime"):
                    self.assertEqual(
                        coarse_element[key], source_element[key],
                        (key, source_index))

    def test_cycle_deux_sections_valeurs_fermees(self):
        spec = spec_named("cycle_deux_sections")
        reference = measure.exact_history(spec)
        self.assertTrue(reference["identities_exact"])
        steps = reference["steps"]
        self.assertEqual(len(steps), 8)
        forces = [0, 20_000, 30_000, 32_000, 0, -32_000, -36_000, 0]
        u_mid_um = [0, 500, 3250, 3800, 3000, 2200, 1100, 2000]
        d_um = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
        for step, force, u_mid, displacement in zip(
                steps, forces, u_mid_um, d_um):
            self.assertEqual(step["force_N"], Fraction(force))
            self.assertEqual(step["reaction_left_N"], Fraction(-force))
            self.assertEqual(
                step["nodes"][1]["u_m"], Fraction(u_mid, 1_000_000))
            self.assertEqual(
                step["displacement_m"], Fraction(displacement, 1_000_000))
            self.assertEqual(step["displacement_m"],
                             step["nodes"][2]["u_m"])
            self.assertTrue(step["trapezoid_exact_at_step"])
            self.assertEqual(
                step["trapezoid_work_J"],
                step["stored_energy_J"]
                + step["cumulative_dissipation_J"])
            self.assertEqual(
                step["exact_segmented_work_J"], step["trapezoid_work_J"])
            self.assertTrue(step["reference_work_identity_exact"])
        regimes = [
            ("elastic", "elastic"),
            ("elastic", "elastic"),
            ("plastic", "elastic"),
            ("plastic", "plastic"),
            ("elastic", "elastic"),
            ("elastic", "elastic"),
            ("plastic", "plastic"),
            ("elastic", "elastic"),
        ]
        for step, pair in zip(steps, regimes):
            self.assertEqual(
                (step["elements"][0]["regime"],
                 step["elements"][1]["regime"]), pair)
        self.assertEqual(steps[3]["elements"][0]["yield_Pa"],
                         Fraction(320_000_000))
        self.assertEqual(steps[3]["elements"][1]["yield_Pa"],
                         Fraction(160_000_000))
        self.assertEqual(steps[6]["elements"][0]["yield_Pa"],
                         Fraction(360_000_000))
        self.assertEqual(steps[6]["elements"][1]["yield_Pa"],
                         Fraction(180_000_000))
        final = steps[-1]
        self.assertEqual(final["stored_energy_J"], Fraction("45.5"))
        self.assertEqual(final["cumulative_dissipation_J"], Fraction(215))
        self.assertEqual(final["exact_segmented_work_J"],
                         Fraction("260.5"))
        self.assertEqual(
            final["stored_energy_J"]
            + final["cumulative_dissipation_J"],
            final["exact_segmented_work_J"])
        self.assertEqual(final["nodes"][1]["u_m"],
                         Fraction(2000, 1_000_000))
        self.assertEqual(final["force_N"], 0)

    def test_cycle_deux_sections_permute(self):
        original = measure.exact_history(
            spec_named("cycle_deux_sections"))
        permuted_spec = spec_named("cycle_deux_sections_permute")
        permuted = measure.exact_history(permuted_spec)
        self.assertTrue(permuted["identities_exact"])
        u_original_um = [0, 500, 3250, 3800, 3000, 2200, 1100, 2000]
        d_um = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
        difference_um = [
            displacement - interior
            for displacement, interior in zip(d_um, u_original_um)]
        self.assertEqual(
            difference_um, [0, 1500, 2250, 3900, 1500, -900, -4200, -1500])
        for left, right, difference in zip(
                original["steps"], permuted["steps"], difference_um):
            self.assertEqual(left["force_N"], right["force_N"])
            self.assertEqual(left["stored_energy_J"], right["stored_energy_J"])
            self.assertEqual(
                left["cumulative_dissipation_J"],
                right["cumulative_dissipation_J"])
            self.assertEqual(
                left["exact_segmented_work_J"],
                right["exact_segmented_work_J"])
            self.assertEqual(
                right["nodes"][1]["u_m"],
                Fraction(difference, 1_000_000))
            self.assertEqual(
                left["nodes"][1]["u_m"] + right["nodes"][1]["u_m"],
                left["displacement_m"])
            for original_element, permuted_element in zip(
                    left["elements"], reversed(right["elements"])):
                for key in ("strain", "stress_Pa", "eps_p", "alpha",
                            "yield_Pa", "tangent_Pa", "stored_energy_J",
                            "cumulative_dissipation_J", "regime"):
                    self.assertEqual(
                        original_element[key], permuted_element[key], key)
        self.assertEqual(permuted["steps"][-1]["force_N"], 0)
        self.assertEqual(permuted["steps"][-1]["stored_energy_J"],
                         Fraction("45.5"))
        self.assertEqual(
            permuted["steps"][-1]["cumulative_dissipation_J"], Fraction(215))
        self.assertEqual(
            permuted["steps"][-1]["exact_segmented_work_J"],
            Fraction("260.5"))

    def test_subdivision_du_chemin_retrouve_les_sommets(self):
        names = (
            ("cycle_reference_subdivise", "cycle_reference"),
            ("cycle_deux_sections_subdivise", "cycle_deux_sections"),
            ("extrema_subdivise", "cycle_reference"),
        )
        for case_name, source_name in names:
            with self.subTest(case=case_name):
                case_spec = spec_named(case_name)
                source_spec = spec_named(source_name)
                subdivided = measure.exact_history(case_spec)
                source = measure.exact_history(source_spec)
                self.assertTrue(subdivided["identities_exact"])
                metadata = case_spec["subdivision"]
                for vertex, source_index in zip(
                        metadata["vertex_indices"],
                        metadata["source_vertex_indices"]):
                    step = subdivided["steps"][vertex]
                    source_step = source["steps"][source_index]
                    for key in ("displacement_m", "force_N", "reaction_left_N",
                                "stored_energy_J",
                                "cumulative_dissipation_J", "tangent_N_m",
                                "exact_segmented_work_J",
                                "trapezoid_exact_at_step"):
                        self.assertEqual(
                            step[key], source_step[key],
                            (case_name, key, vertex))
                    for fine_element, source_element in zip(
                            step["elements"], source_step["elements"]):
                        for key in ("strain", "stress_Pa", "eps_p", "alpha",
                                    "yield_Pa", "tangent_Pa",
                                    "stored_energy_J",
                                    "cumulative_dissipation_J", "regime"):
                            self.assertEqual(
                                fine_element[key], source_element[key],
                                (case_name, key, vertex))
        extrema = measure.exact_history(spec_named("extrema_subdivise"))
        self.assertFalse(all(
            step["trapezoid_exact_at_step"]
            for step in extrema["steps"]))
        self.assertEqual(
            max(abs(float(step["trapezoid_increment_gap_J"]))
                for step in extrema["steps"]), 3.0)
        self.assertTrue(all(
            step["trapezoid_exact_at_step"]
            for name in ("cycle_reference_subdivise",
                         "cycle_deux_sections_subdivise")
            for step in measure.exact_history(spec_named(name))["steps"]))

    def test_identites_rationnelles_exactes_de_tous_les_cas(self):
        for spec in measure.build_cases():
            with self.subTest(case=spec["name"]):
                reference = measure.exact_history(spec)
                self.assertTrue(reference["identities_exact"])
                previous_stored = Fraction(0)
                for step in reference["steps"]:
                    self.assertTrue(step["reference_work_identity_exact"])
                    self.assertEqual(
                        step["exact_work_increment_J"],
                        step["stored_energy_J"] - previous_stored
                        + step["step_dissipation_J"])
                    self.assertEqual(
                        step["exact_segmented_work_J"],
                        step["stored_energy_J"]
                        + step["cumulative_dissipation_J"])
                    self.assertEqual(
                        sum(element["stored_energy_J"]
                            for element in step["elements"]),
                        step["stored_energy_J"])
                    self.assertEqual(
                        sum(element["step_dissipation_J"]
                            for element in step["elements"]),
                        step["step_dissipation_J"])
                    self.assertEqual(
                        sum(element["cumulative_dissipation_J"]
                            for element in step["elements"]),
                        step["cumulative_dissipation_J"])
                    self.assertEqual(
                        sum(element["force_N"]
                            for element in step["elements"]),
                        len(step["elements"]) * step["force_N"])
                    previous_stored = step["stored_energy_J"]


class BinaireReel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BINARY.is_file() and os.access(BINARY, os.X_OK)):
            raise unittest.SkipTest(
                "binaire plastic absent ; construire avec "
                "make -C plastic plastic")
        cls.report = measure.build_report(BINARY)

    def test_rapport_complet_et_verdict(self):
        report = self.report
        limits = measure.thresholds()
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["verdict"], "ISSUES" if report["issues"] else "PASS")
        self.assertIs(report["passed"], not report["issues"])
        self.assertEqual(report["thresholds"], limits)
        failures = []
        measure.check_report(report, limits, failures)
        self.assertEqual(failures, [])
        self.assertEqual(
            report["summary"]["issues_count"], len(report["issues"]))
        self.assertEqual(
            report["summary"]["refinement_max_elements"], 256)
        self.assertGreaterEqual(
            report["summary"]["refinement_max_elements"], 128)
        self.assertEqual(report["summary"]["regime_mismatch_count"], 0)
        self.assertIs(report["summary"]["newton_all_converged"], True)
        self.assertLessEqual(
            report["summary"]["max_newton_residual_scaled"],
            limits["newton_residual_error_scaled"])
        expected_cases = [spec["name"] for spec in measure.build_cases()]
        expected_refinements = [
            spec["name"] for spec in measure.build_refinement_specs()]
        self.assertEqual(
            [case["name"] for case in report["cases"]], expected_cases)
        self.assertEqual(
            [item["name"] for item in report["refinements"]],
            expected_refinements)
        for issue in report["issues"]:
            self.assertEqual(
                issue["kind"], "seuil_de_plasticite_au_raffinement")
            self.assertGreater(issue["regime_mismatch_count"], 0)
            self.assertGreater(
                issue["tangent_stiffness_error_scaled"],
                limits["tangent_stiffness_error_scaled"])
            self.assertGreater(
                issue["element_tangent_error_scaled"],
                limits["element_tangent_error_scaled"])
            for key in ("force_error_scaled", "reaction_error_scaled",
                        "node_displacement_error_scaled",
                        "stored_energy_error_scaled", "exact_work_error_scaled",
                        "equilibrium_reaction_error_scaled",
                        "equilibrium_element_error_scaled",
                        "extra_plastic_alpha_error_scaled"):
                limit_key = (
                    "element_alpha_error_scaled"
                    if key == "extra_plastic_alpha_error_scaled" else key)
                self.assertLessEqual(issue[key], limits[limit_key])
        for case in report["cases"]:
            for key in measure.ERROR_KEYS:
                self.assertLessEqual(case["metrics"][key], limits[key])
            self.assertEqual(case["metrics"]["regime_mismatch_count"], 0)
        for refinement in report["refinements"]:
            for key in measure.ERROR_KEYS:
                self.assertLessEqual(
                    refinement["gate_metrics"][key], limits[key])
            self.assertEqual(
                refinement["gate_metrics"]["regime_mismatch_count"], 0)
            self.assertEqual(
                refinement["metrics"]["regime_mismatch_count"],
                sum(step["regime_mismatch_count"]
                    for step in refinement["steps"]))
        by_name = {case["name"]: case for case in report["cases"]}
        for issue in report["issues"]:
            refinement = refinement_named(report, issue["case"])
            base = by_name[refinement["base_case"]]
            reference = base["steps"][issue["step"] - 1]["reference"]
            self.assertTrue(reference["yield_boundary"])

    def test_donnees_enregistrees_reproduites(self):
        saved = strict_json(HERE / "results.json")
        replay = measure.build_report(BINARY)
        for key in ("cases", "refinements", "case_summary",
                    "refinement_summary", "issues", "summary",
                    "thresholds"):
            self.assertEqual(saved[key], replay[key], key)
        self.assertEqual(saved["verdict"], replay["verdict"])
        self.assertIs(saved["passed"], replay["passed"])
        provenance = saved["provenance"]
        self.assertEqual(provenance["sources"], measure.source_files())
        self.assertEqual(provenance["sources_sha256"],
                         measure.sources_sha256())
        self.assertEqual(provenance["commands"], list(measure.COMMANDS))
        self.assertTrue(provenance["blood_version"].startswith("blood "))
        self.assertEqual(len(provenance["binary_sha256"]), 64)
        int(provenance["binary_sha256"], 16)
        self.assertEqual(provenance["binary"], "plastic/build/plastic")
        failures = []
        measure.check_report(saved, measure.thresholds(), failures)
        self.assertEqual(failures, [])

    def test_execution_deterministe(self):
        spec = spec_named("cycle_reference")
        first = measure.measure_case(spec, BINARY)
        second = measure.measure_case(spec, BINARY)
        self.assertEqual(first["steps"], second["steps"])
        self.assertEqual(first["metrics"], second["metrics"])
        refine_spec = measure.build_refinement_specs()[0]
        base = first
        first_refine = measure.measure_refinement(refine_spec, base, BINARY)
        second_refine = measure.measure_refinement(refine_spec, base, BINARY)
        self.assertEqual(first_refine, second_refine)

    def test_work_quadrature_et_valeurs_finales(self):
        report = self.report
        quadrature = report["summary"]["work_quadrature"]
        self.assertEqual(
            quadrature["aligned_cases"],
            ["cycle_reference", "cycle_deux_sections",
             "cycle_deux_sections_permute", "cycle_reference_subdivise",
             "cycle_deux_sections_subdivise"])
        self.assertEqual(
            quadrature["threshold_crossing_cases"],
            ["cycle_reference_grossier", "extrema_subdivise"])
        self.assertEqual(
            quadrature["max_trapezoid_increment_gap_by_case"][
                "cycle_reference_grossier"], 48.0)
        self.assertEqual(
            quadrature["max_trapezoid_increment_gap_by_case"][
                "extrema_subdivise"], 3.0)
        coarse = case_named(report, "cycle_reference_grossier")
        self.assertAlmostEqual(
            coarse["steps"][-1]["engine"]["trapezoid_work_J"],
            28.0, delta=1e-9)
        self.assertAlmostEqual(
            coarse["steps"][-1]["engine"]["stored_energy_J"]
            + coarse["steps"][-1]["engine"]["cumulative_dissipation_J"],
            96.0, delta=1e-9)
        final = report["summary"]["cycle_reference_final"]
        self.assertAlmostEqual(
            final["engine"]["stored_energy_J"], 16.0, delta=1e-9)
        self.assertAlmostEqual(
            final["engine"]["cumulative_dissipation_J"], 80.0, delta=1e-9)
        self.assertAlmostEqual(
            final["engine"]["trapezoid_work_J"], 96.0, delta=1e-9)
        final_b = report["summary"]["cycle_deux_sections_final"]
        self.assertAlmostEqual(
            final_b["engine"]["stored_energy_J"], 45.5, delta=1e-9)
        self.assertAlmostEqual(
            final_b["engine"]["cumulative_dissipation_J"], 215.0, delta=1e-9)
        self.assertAlmostEqual(
            final_b["engine"]["trapezoid_work_J"], 260.5, delta=1e-9)
        permuted = case_named(report, "cycle_deux_sections_permute")
        original = case_named(report, "cycle_deux_sections")
        for index, (left_step, right_step) in enumerate(
                zip(original["steps"], permuted["steps"])):
            self.assertAlmostEqual(
                left_step["engine"]["force_N"],
                right_step["engine"]["force_N"], delta=1e-8)
            self.assertAlmostEqual(
                left_step["engine"]["nodes"][1]["u_m"]
                + right_step["engine"]["nodes"][1]["u_m"],
                left_step["engine"]["displacement_m"], delta=1e-15)
        refinement = refinement_named(
            report, "raffinement_cycle_reference_128")
        self.assertEqual(refinement["element_count"], 256)
        self.assertEqual(refinement["node_count"], 257)


class VerdictsNegatifs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = strict_json(HERE / "results.json")
        cls.limits = measure.thresholds()

    def failures_after(self, mutate):
        report = copy.deepcopy(self.report)
        mutate(report)
        failures = []
        measure.check_report(report, self.limits, failures)
        return failures

    def test_rejette_metadonnees_et_scales(self):
        mutations = (
            ("description", lambda r: case_named(r, "cycle_reference").__setitem__(
                "description", "autre")),
            ("materials", lambda r: case_named(
                r, "cycle_reference")["materials"][0].__setitem__(
                    "young_Pa", 1.0)),
            ("elements", lambda r: case_named(
                r, "cycle_reference")["elements"][0].__setitem__(
                    "length_m", 2.0)),
            ("displacements", lambda r: case_named(
                r, "cycle_reference")["displacements_m"].__setitem__(
                    1, 0.0)),
            ("flag", lambda r: case_named(
                r, "cycle_reference").__setitem__(
                    "expect_trapezoid_exact", False)),
            ("method", lambda r: case_named(
                r, "cycle_reference").__setitem__(
                    "reference_method", "autre")),
            ("scales", lambda r: case_named(
                r, "cycle_reference")["scales"].__setitem__(
                    "force_N", 1.0)),
            ("step_count", lambda r: case_named(
                r, "cycle_reference").__setitem__("step_count", 1)),
            ("subdivision_source", lambda r: case_named(
                r, "extrema_subdivise").__setitem__(
                    "subdivision_of", "cycle_deux_sections")),
            ("subdivision_invariance", lambda r: case_named(
                r, "cycle_reference_subdivise")[
                    "subdivision_invariance"].__setitem__(
                        "force_gap_scaled", 1.0)),
            ("max_trapezoid_gap", lambda r: case_named(
                r, "cycle_reference_grossier").__setitem__(
                    "max_abs_trapezoid_increment_gap_J", 0.0)),
        )
        for label, mutate in mutations:
            with self.subTest(fault=label):
                self.assertTrue(self.failures_after(mutate), label)

    def test_rejette_details_du_moteur_et_reference(self):
        step_mutations = (
            ("force", ("engine", "force_N"), 0.0),
            ("reaction", ("engine", "reaction_left_N"), 0.0),
            ("displacement", ("engine", "displacement_m"), 0.0),
            ("tangent", ("engine", "tangent_N_m"), 0.0),
            ("stored", ("engine", "stored_energy_J"), 0.0),
            ("step_dissipation", ("engine", "step_dissipation_J"), 0.0),
            ("cumulative_dissipation", ("engine",
                                        "cumulative_dissipation_J"), 0.0),
            ("trapezoid", ("engine", "trapezoid_work_J"), 0.0),
            ("residual", ("engine", "residual_N"), 1.0),
            ("iterations", ("engine", "iterations"), 0),
            ("node_u", ("engine", "nodes"), None),
            ("element_stress", ("engine", "elements"), None),
            ("reference_force", ("reference", "force_N"), 0.0),
            ("reference_trapezoid_flag",
             ("reference", "trapezoid_exact_at_step"), False),
            ("reference_work_segments", ("reference", "work_segments"), []),
            ("reference_exact_work",
             ("reference", "exact_segmented_work_J"), 0.0),
            ("errors_scaled", ("errors_scaled",
                               "stored_energy_error_scaled"), 1.0),
            ("equilibrium", ("equilibrium",
                             "newton_residual_scaled"), 1.0),
            ("work_balance", ("work_balance",
                              "trapezoid_exact"), False),
            ("regime_matches", ("regime_matches", 0), False),
            ("reference_identity", ("reference",
                                    "reference_work_identity_exact"), False),
        )
        for label, path, value in step_mutations:
            with self.subTest(fault=label):
                report = copy.deepcopy(self.report)
                step = case_named(report, "cycle_reference")["steps"][2]
                if path[-1] in ("nodes", "elements"):
                    if path[-1] == "nodes":
                        step["engine"]["nodes"][1]["u_m"] = 0.5
                    else:
                        step["engine"]["elements"][0]["stress_Pa"] = 0.0
                elif path[0] == "regime_matches":
                    step["regime_matches"][0] = False
                elif path[0] == "work_balance":
                    step["work_balance"]["trapezoid_exact"] = False
                else:
                    cursor = step[path[0]]
                    cursor[path[1]] = value
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(failures, label)

    def test_rejette_metriques_detaillees_et_resumes(self):
        for key in measure.ERROR_KEYS:
            with self.subTest(case_metric=key):
                failures = self.failures_after(
                    lambda r, k=key: case_named(
                        r, "cycle_reference")["metrics"].__setitem__(k, 1.0))
                self.assertTrue(failures, key)
        for key in measure.ERROR_KEYS:
            with self.subTest(summary_metric=key):
                field = "max_" + key
                failures = self.failures_after(
                    lambda r, f=field: r["summary"].__setitem__(f, 1.0))
                self.assertTrue(failures, field)
                field_ref = "max_refinement_" + key
                failures = self.failures_after(
                    lambda r, f=field_ref: r["summary"].__setitem__(f, 1.0))
                self.assertTrue(failures, field_ref)
        labels = (
            ("summary_regimes", lambda r: r["summary"].__setitem__(
                "regime_mismatch_count", 1)),
            ("summary_newton", lambda r: r["summary"].__setitem__(
                "newton_all_converged", False)),
            ("summary_issue_count", lambda r: r["summary"].__setitem__(
                "issues_count", -1)),
            ("summary_elements", lambda r: r["summary"].__setitem__(
                "refinement_max_elements", 64)),
            ("summary_gap", lambda r: r["summary"]["work_quadrature"][
                "max_trapezoid_increment_gap_by_case"].__setitem__(
                    "cycle_reference_grossier", 0.0)),
            ("case_summary_final", lambda r: r["case_summary"][0]["final"].
                __setitem__("force_N", 1.0)),
            ("case_summary_error", lambda r: r["case_summary"][0][
                "max_errors_scaled"].__setitem__(
                    "force_error_scaled", 1.0)),
            ("refinement_summary_error", lambda r: r["refinement_summary"][0][
                "max_errors_scaled"].__setitem__(
                    "force_error_scaled", 1.0)),
            ("refinement_summary_gate", lambda r: r["refinement_summary"][0][
                "max_gated_errors_scaled"].__setitem__(
                    "force_error_scaled", 1.0)),
            ("newton_block", lambda r: case_named(
                r, "cycle_reference")["newton"].__setitem__(
                    "all_converged", False)),
            ("metrics_missing", lambda r: case_named(
                r, "cycle_reference")["metrics"].pop(
                    "stored_energy_error_scaled")),
            ("case_missing", lambda r: r["cases"].pop()),
            ("case_renamed", lambda r: case_named(
                r, "cycle_reference").__setitem__("name", "autre")),
            ("refinement_missing", lambda r: r["refinements"].pop()),
        )
        for label, mutate in labels:
            with self.subTest(fault=label):
                self.assertTrue(self.failures_after(mutate), label)

    def test_rejette_raffinement_et_seuil_falsifies(self):
        mutations = (
            ("base_case", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "base_case", "cycle_deux_sections")),
            ("parts", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "parts_per_segment", 3)),
            ("elements", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "element_count", 10)),
            ("nodes", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "node_count", 10)),
            ("step_count", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "step_count", 1)),
            ("description", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2").__setitem__(
                    "description", "autre")),
            ("scales", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["scales"].__setitem__(
                    "force_N", 1.0)),
            ("step_error", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1][
                    "errors_scaled"].__setitem__(
                        "force_error_scaled", 1.0)),
            ("step_residual", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "residual_error_scaled", 1.0)),
            ("step_iterations", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "iterations", 0)),
            ("step_boundary_marker", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "yield_boundary_step", False)),
            ("step_expected_plastic", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "expected_plastic_element_count", 99)),
            ("step_plastic", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "plastic_element_count", 99)),
            ("step_mismatch", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "regime_mismatch_count", 1)),
            ("step_extra", lambda r: refinement_named(
                r, "raffinement_cycle_reference_128")["steps"][1].__setitem__(
                    "extra_plastic_element_count", 999)),
            ("step_alpha", lambda r: refinement_named(
                r, "raffinement_cycle_reference_128")["steps"][1].__setitem__(
                    "extra_plastic_alpha_error_scaled", 1.0)),
            ("step_interface", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["steps"][1].__setitem__(
                    "interface_displacement_m", 0.0)),
            ("metric_force", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["metrics"].__setitem__(
                    "force_error_scaled", 1.0)),
            ("gate_metric_force", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["gate_metrics"].__setitem__(
                    "force_error_scaled", 1.0)),
            ("gate_regime", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["gate_metrics"].__setitem__(
                    "regime_mismatch_count", 1)),
            ("newton", lambda r: refinement_named(
                r, "raffinement_cycle_reference_2")["newton"].__setitem__(
                    "all_converged", False)),
            ("threshold", lambda r: r["thresholds"].__setitem__(
                "field_error_scaled", 1.0)),
            ("threshold_newton", lambda r: r["thresholds"].__setitem__(
                "newton_residual_error_scaled", 1.0)),
        )
        for label, mutate in mutations:
            with self.subTest(fault=label):
                self.assertTrue(self.failures_after(mutate), label)

    def test_controle_local_au_seuil(self):
        for key, value in (("step", 999), ("expected_interface_displacement_m", 42),
                           ("series_tangent_N_m", 1.), ("plastic_indices", [3]),
                           ("tangents_Pa", [200e9, 200e9, 200e9, -1.])):
            with self.subTest(field=key):
                def mutate(report):
                    row = refinement_named(report, "raffinement_cycle_reference_2")["steps"][1]
                    row[key] = value
                self.assertTrue(self.failures_after(mutate))
        spec = measure.build_refinement_specs()[0]
        case = case_named(self.report, spec["base_case"])
        refinement = refinement_named(self.report, spec["name"])
        row = copy.deepcopy(refinement["steps"][1])
        row["plastic_indices"] = [3]
        row["tangents_Pa"][3] = 200e9 / 11
        row["extra_plastic_element_count"] = row["plastic_element_count"] = 1
        with self.assertRaisesRegex(ValueError, "off-threshold"):
            measure.check_branches(row, case["steps"][1]["reference"], spec,
                                   case["scales"], measure.thresholds())

    def test_rejette_issues_et_provenance_falsifiees(self):
        mutations = (
            ("issues_changed", lambda r: r.__setitem__("issues", [] if r["issues"] else [{}])),
            ("issues_detail", lambda r: r["issues"][0].__setitem__(
                "tangent_stiffness_error_scaled", 0.0)),
            ("issues_count", lambda r: r["summary"].__setitem__(
                "issues_count", -1)),
            ("issues_case", lambda r: r["issues"][0].__setitem__(
                "case", "autre")),
            ("issues_kind", lambda r: r["issues"][0].__setitem__(
                "kind", "autre")),
            ("passed", lambda r: r.__setitem__("passed", not r["passed"])),
            ("verdict", lambda r: r.__setitem__("verdict", "incorrect")),
            ("sources", lambda r: r["provenance"].__setitem__(
                "sources", [])),
            ("sources_sha", lambda r: r["provenance"].__setitem__(
                "sources_sha256", "0" * 64)),
            ("binary_sha", lambda r: r["provenance"].__setitem__(
                "binary_sha256", "invalide")),
            ("commands", lambda r: r["provenance"].__setitem__(
                "commands", [])),
            ("blood_version", lambda r: r["provenance"].__setitem__(
                "blood_version", "autre")),
        )
        if not self.report["issues"]:
            mutations = tuple(pair for pair in mutations
                              if pair[0] not in ("issues_detail", "issues_case", "issues_kind"))
        for label, mutate in mutations:
            with self.subTest(fault=label):
                self.assertTrue(self.failures_after(mutate), label)

    def test_la_falsification_d_un_pas_ne_masque_pas_les_agregats(self):
        report = copy.deepcopy(self.report)
        case = case_named(report, "cycle_reference")
        case["steps"][2]["engine"]["force_N"] = 0.0
        failures = []
        measure.check_report(report, self.limits, failures)
        self.assertTrue(any("cycle_reference" in item for item in failures))
        self.assertTrue(any("force_error_scaled" in item
                            for item in failures))

    def test_livrables_sans_reference_interdite(self):
        forbidden = ("GO" + "AL", "/" + "home/", "/" + "tmp/",
                     "/" + "Users/")
        for name in ("measure.py", "results.json", "README.md",
                     "test_validation.py"):
            path = HERE / name
            with self.subTest(file=name):
                text = path.read_text(encoding="utf-8")
                for token in forbidden:
                    self.assertNotIn(token, text, f"{token} dans {name}")
        saved = self.report
        self.assertFalse(
            any(source.startswith("/") for source in
                saved["provenance"]["sources"]))
        self.assertFalse(saved["provenance"]["binary"].startswith("/"))
        self.assertTrue(measure.finite(saved))


if __name__ == "__main__":
    unittest.main()
