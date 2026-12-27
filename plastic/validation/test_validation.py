"""Tests de l'étude du point matériel plastique uniaxial, sans dépendance externe.

Les tests de référence n'appellent pas le binaire ; les tests du binaire réel
construisent tous les cas via l'API catory et vérifient les seuils et verdicts.
Les tests négatifs falsifient le rapport enregistré et exigent un rejet.

    make -C plastic plastic
    python3 -m unittest discover -s plastic/validation -v
"""

import copy
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(REPOSITORY / "python"))
sys.path.insert(0, str(HERE))

import catory  # noqa: E402
import measure  # noqa: E402

BINARY = REPOSITORY / "plastic" / "build" / "plastic"


def strict_json(path):
    def reject(token):
        raise ValueError(f"JSON non strict : {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def spec_named(name):
    return next(spec for spec in measure.build_cases() if spec["name"] == name)


def case_named(report, name):
    return next(case for case in report["cases"] if case["name"] == name)


class ReferenceExacte(unittest.TestCase):
    def test_cycle_sept_pas_valeurs_fermees(self):
        spec = spec_named("cycle_sept_pas")
        reference = measure.exact_history(
            spec["young"], spec["yield"], spec["hardening"], spec["strains"])
        steps = reference["steps"]
        self.assertTrue(reference["identities_exact"])
        self.assertEqual(len(steps), 7)
        expected_stress = [Fraction(value) * 10 ** 6
                           for value in (0, 200, 240, 0, -240, -280, 0)]
        expected_plastic = [Fraction(value, 10000)
                            for value in (0, 0, 20, 20, 20, 0, 0)]
        expected_alpha = [Fraction(value, 10000)
                          for value in (0, 0, 20, 20, 20, 40, 40)]
        expected_regimes = [
            "elastic", "elastic", "plastic", "elastic",
            "elastic", "plastic", "elastic",
        ]
        for step, stress, plastic, alpha, regime in zip(
                steps, expected_stress, expected_plastic, expected_alpha,
                expected_regimes):
            self.assertEqual(step["stress_Pa"], stress)
            self.assertEqual(step["plastic_strain"], plastic)
            self.assertEqual(step["accumulated_plastic_strain"], alpha)
            self.assertEqual(step["current_yield_Pa"],
                             spec["yield"] + spec["hardening"] * alpha)
            self.assertEqual(step["regime"], regime)
            self.assertEqual(step["work_identity_exact"], True)
            self.assertEqual(step["cumulative_work_J_m3"],
                             step["stored_energy_J_m3"]
                             + step["cumulative_dissipation_J_m3"])
        tangent_plastic = (spec["young"] * spec["hardening"]
                           / (spec["young"] + spec["hardening"]))
        self.assertEqual(steps[0]["consistent_tangent_Pa"], spec["young"])
        self.assertEqual(steps[2]["consistent_tangent_Pa"], tangent_plastic)
        self.assertEqual(steps[5]["consistent_tangent_Pa"], tangent_plastic)
        final = steps[-1]
        self.assertEqual(final["stored_energy_J_m3"],
                         Fraction(4, 25) * 1_000_000)
        self.assertEqual(final["cumulative_dissipation_J_m3"],
                         Fraction(4, 5) * 1_000_000)
        self.assertEqual(final["cumulative_work_J_m3"],
                         Fraction(24, 25) * 1_000_000)

    def test_travail_grossier_decoupe_aux_seuils_exacts(self):
        spec = spec_named("trajet_grossier")
        reference = measure.exact_history(
            spec["young"], spec["yield"], spec["hardening"], spec["strains"])
        self.assertTrue(reference["identities_exact"])
        steps = reference["steps"]
        first_branch = steps[1]
        self.assertEqual(first_branch["internal_breakpoints_strain"],
                         [Fraction(1, 1000)])
        self.assertEqual(len(first_branch["work_segments"]), 2)
        self.assertEqual(first_branch["work_segments"][0]["regime"], "elastic")
        self.assertEqual(first_branch["work_segments"][0]["work_J_m3"],
                         Fraction(100_000))
        self.assertEqual(first_branch["work_segments"][1]["regime"],
                         "plastic_positive")
        self.assertEqual(first_branch["work_segments"][1]["work_J_m3"],
                         Fraction(484_000))
        self.assertEqual(first_branch["work_increment_J_m3"],
                         Fraction(584_000))
        second_branch = steps[3]
        self.assertEqual(second_branch["internal_breakpoints_strain"],
                         [Fraction(8, 10000)])
        self.assertEqual(len(second_branch["work_segments"]), 2)
        self.assertEqual(second_branch["work_segments"][0]["regime"],
                         "elastic")
        self.assertEqual(second_branch["work_segments"][0]["work_J_m3"],
                         Fraction(144_000))
        self.assertEqual(second_branch["work_segments"][1]["regime"],
                         "plastic_negative")
        self.assertEqual(second_branch["work_segments"][1]["work_J_m3"],
                         Fraction(572_000))
        self.assertEqual(second_branch["work_increment_J_m3"],
                         Fraction(716_000))
        naive_trapezoid = (
            (second_branch["work_segments"][0]["stress_start_Pa"]
             + second_branch["work_segments"][1]["stress_end_Pa"]) / 2
            * (Fraction(-14, 10000) - Fraction(20, 10000)))
        self.assertEqual(naive_trapezoid, Fraction(476_000))
        self.assertNotEqual(naive_trapezoid,
                            second_branch["work_increment_J_m3"])
        final = steps[-1]
        self.assertEqual(final["stored_energy_J_m3"],
                         Fraction(4, 25) * 1_000_000)
        self.assertEqual(final["cumulative_dissipation_J_m3"],
                         Fraction(4, 5) * 1_000_000)
        self.assertEqual(final["cumulative_work_J_m3"],
                         Fraction(24, 25) * 1_000_000)

    def test_paliers_repetes_sans_dissipation(self):
        for name in ("palier_00317", "palier_00121"):
            with self.subTest(case=name):
                spec = spec_named(name)
                reference = measure.exact_history(
                    spec["young"], spec["yield"], spec["hardening"],
                    spec["strains"])
                self.assertTrue(reference["identities_exact"])
                first, repeated = reference["steps"]
                self.assertEqual(first["regime"], "plastic")
                self.assertEqual(repeated["regime"], "elastic")
                self.assertEqual(repeated["dissipation_increment_J_m3"],
                                 Fraction(0))
                self.assertEqual(repeated["plastic_strain"],
                                 first["plastic_strain"])
                self.assertEqual(repeated["accumulated_plastic_strain"],
                                 first["accumulated_plastic_strain"])
                self.assertEqual(repeated["stress_Pa"], first["stress_Pa"])
                self.assertEqual(repeated["stored_energy_J_m3"],
                                 first["stored_energy_J_m3"])
                self.assertEqual(repeated["consistent_tangent_Pa"],
                                 spec["young"])
                self.assertEqual(repeated["work_increment_J_m3"], Fraction(0))
        perfect = spec_named("palier_parfait")
        reference = measure.exact_history(
            perfect["young"], perfect["yield"], perfect["hardening"],
            perfect["strains"])
        self.assertTrue(reference["identities_exact"])
        steps = reference["steps"]
        for step in steps[:2]:
            self.assertEqual(step["regime"], "plastic")
            self.assertEqual(step["stress_Pa"], perfect["yield"])
            self.assertEqual(step["consistent_tangent_Pa"], Fraction(0))
            self.assertEqual(step["stored_energy_J_m3"], Fraction(100_000))
        self.assertEqual(steps[2]["regime"], "elastic")
        self.assertEqual(steps[2]["accumulated_plastic_strain"],
                         steps[1]["accumulated_plastic_strain"])
        self.assertEqual(steps[2]["dissipation_increment_J_m3"], Fraction(0))
        self.assertEqual(steps[2]["consistent_tangent_Pa"], perfect["young"])

    def test_subdivision_branches_retrouve_le_cycle(self):
        subdivision_spec = spec_named("subdivision_branches")
        cycle_spec = spec_named("cycle_sept_pas")
        subdivision = measure.exact_history(
            subdivision_spec["young"], subdivision_spec["yield"],
            subdivision_spec["hardening"], subdivision_spec["strains"])
        cycle = measure.exact_history(
            cycle_spec["young"], cycle_spec["yield"], cycle_spec["hardening"],
            cycle_spec["strains"])
        self.assertTrue(subdivision["identities_exact"])
        vertices = subdivision_spec["subdivision"]["vertex_indices"]
        self.assertEqual(len(vertices), len(cycle["steps"]))
        fields = (
            "strain_target", "stress_Pa", "plastic_strain",
            "accumulated_plastic_strain", "current_yield_Pa",
            "consistent_tangent_Pa", "cumulative_dissipation_J_m3",
            "stored_energy_J_m3", "cumulative_work_J_m3", "regime",
        )
        for vertex, source in zip(vertices, cycle["steps"]):
            for field in fields:
                self.assertEqual(
                    subdivision["steps"][vertex][field], source[field],
                    f"sommet {vertex + 1} champ {field}")

    def test_inversion_ecrouissage_nul_et_positif(self):
        zero_spec = spec_named("inversion_ecrouissage_nul")
        positive_spec = spec_named("inversion_ecrouissage_positif")
        zero = measure.exact_history(
            zero_spec["young"], zero_spec["yield"], zero_spec["hardening"],
            zero_spec["strains"])
        positive = measure.exact_history(
            positive_spec["young"], positive_spec["yield"],
            positive_spec["hardening"], positive_spec["strains"])
        self.assertTrue(zero["identities_exact"])
        self.assertTrue(positive["identities_exact"])
        for step in zero["steps"]:
            if step["regime"] == "plastic":
                self.assertEqual(step["consistent_tangent_Pa"], Fraction(0))
                self.assertEqual(abs(step["stress_Pa"]), zero_spec["yield"])
        expected_tangent = (positive_spec["young"] * positive_spec["hardening"]
                            / (positive_spec["young"]
                               + positive_spec["hardening"]))
        positive_tangents = {
            step["consistent_tangent_Pa"] for step in positive["steps"]
            if step["regime"] == "plastic"
        }
        self.assertEqual(positive_tangents, {expected_tangent})
        self.assertGreater(
            max(abs(step["stress_Pa"]) for step in positive["steps"]),
            zero_spec["yield"])
        self.assertLess(positive["steps"][-1]["accumulated_plastic_strain"],
                        zero["steps"][-1]["accumulated_plastic_strain"])
        for step in zero["steps"] + positive["steps"]:
            self.assertEqual(
                step["cumulative_work_J_m3"],
                step["stored_energy_J_m3"]
                + step["cumulative_dissipation_J_m3"])

    def test_toutes_les_identites_rationnelles_exactes(self):
        for spec in measure.build_cases():
            with self.subTest(case=spec["name"]):
                reference = measure.exact_history(
                    spec["young"], spec["yield"], spec["hardening"],
                    spec["strains"])
                self.assertTrue(reference["identities_exact"])
                for step in reference["steps"]:
                    self.assertEqual(
                        step["work_increment_J_m3"],
                        step["stored_energy_J_m3"]
                        - (reference["steps"][step["step"] - 2]
                           ["stored_energy_J_m3"]
                           if step["step"] > 1 else Fraction(0))
                        + step["dissipation_increment_J_m3"])
                    self.assertEqual(
                        step["cumulative_work_J_m3"],
                        step["stored_energy_J_m3"]
                        + step["cumulative_dissipation_J_m3"])


class BinaireReel(unittest.TestCase):
    def test_rapport_complet_avec_le_binaire_reel(self):
        report = measure.build_report(BINARY)
        limits = measure.thresholds()
        failures = []
        measure.check_report(report, limits, failures)
        self.assertEqual(failures, [])
        self.assertTrue(report["passed"])
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["failures"], [])
        self.assertEqual(len(report["cases"]), len(measure.build_cases()))
        self.assertEqual(report["provenance"]["point_sources_sha256"],
                         measure.sources_sha256())
        subdivision = case_named(report, "subdivision_branches")
        self.assertIn("subdivision_invariance", subdivision)
        for name in ("palier_00317", "palier_00121", "palier_parfait"):
            plateau = case_named(report, name)["plateau_check"]
            self.assertEqual(plateau["regime"], "elastic")
            self.assertEqual(plateau["dissipation_increment_J_m3"], 0.0)
            self.assertLessEqual(plateau["stress_change_scaled"], 1e-12)
            self.assertLessEqual(plateau["state_change_scaled"], 1e-12)
        final = report["summary"]["seven_step_final"]
        self.assertAlmostEqual(final["engine"]["stored_energy_J_m3"],
                               160_000.0, delta=1e-9)
        self.assertAlmostEqual(
            final["engine"]["cumulative_dissipation_J_m3"],
            800_000.0, delta=1e-9)
        self.assertAlmostEqual(final["engine"]["cumulative_work_J_m3"],
                               960_000.0, delta=1e-9)

    def test_donnees_enregistrees_reproduites(self):
        saved = strict_json(HERE / "results.json")
        replay = measure.build_report(BINARY)
        # Compiler and platform metadata may differ between installations.
        for key in ("cases", "case_summary", "summary", "hardening_comparison"):
            self.assertEqual(saved[key], replay[key], key)

    def test_execution_deterministe_et_api_catory(self):
        spec = spec_named("cycle_sept_pas")
        first = measure.measure_case(spec, BINARY)
        second = measure.measure_case(spec, BINARY)
        self.assertEqual(first["steps"], second["steps"])
        self.assertEqual(first["metrics"], second["metrics"])
        material = catory.PlasticMaterial(
            young_pa=float(spec["young"]),
            initial_yield_pa=float(spec["yield"]),
            hardening_pa=float(spec["hardening"]))
        direct = material.history(
            [float(strain) for strain in spec["strains"]],
            binary=str(BINARY))
        self.assertEqual(len(direct), 7)
        self.assertEqual([step.regime for step in direct],
                         [step["engine"]["regime"]
                          for step in first["steps"]])


class ProvenanceEtVerdicts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = strict_json(HERE / "results.json")
        cls.limits = measure.thresholds()

    def test_rapport_enregistre_correspond_aux_sources_et_passe(self):
        report = self.report
        self.assertTrue(report["passed"])
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["thresholds"], self.limits)
        provenance = report["provenance"]
        self.assertEqual(provenance["point_sources"],
                         measure.source_files())
        self.assertEqual(provenance["point_sources_sha256"],
                         measure.sources_sha256())
        self.assertEqual(provenance["commands"], list(measure.COMMANDS))
        self.assertTrue(provenance["blood_version"].startswith("blood "))
        self.assertEqual(len(provenance["binary_sha256"]), 64)
        int(provenance["binary_sha256"], 16)
        expected_names = [spec["name"] for spec in measure.build_cases()]
        self.assertEqual(
            [case["name"] for case in report["cases"]], expected_names)
        self.assertEqual(report["summary"]["case_count"], len(expected_names))
        self.assertEqual(
            report["summary"]["step_count"],
            sum(len(case["steps"]) for case in report["cases"]))
        final = report["summary"]["seven_step_final"]
        self.assertEqual(final["reference"]["stress_Pa"], 0.0)
        self.assertEqual(final["reference"]["accumulated_plastic_strain"],
                         0.004)
        self.assertEqual(final["reference"]["stored_energy_J_m3"],
                         160_000.0)
        self.assertEqual(
            final["reference"]["cumulative_dissipation_J_m3"], 800_000.0)
        self.assertEqual(final["reference"]["cumulative_work_J_m3"],
                         960_000.0)
        failures = []
        measure.check_report(report, self.limits, failures)
        self.assertEqual(failures, [])

    def test_verdict_rejette_les_metriques_falsifiees(self):
        for key in measure.ERROR_THRESHOLD_KEYS:
            with self.subTest(metric=key):
                report = copy.deepcopy(self.report)
                case_named(report, "cycle_sept_pas")["metrics"][key] = 1.0
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(any(key in item for item in failures), failures)
        for key in measure.ERROR_THRESHOLD_KEYS:
            with self.subTest(summary_metric=key):
                report = copy.deepcopy(self.report)
                field = "max_" + key
                report["summary"][field] = 1.0
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(any(field in item for item in failures),
                                failures)
        for label, mutate in (
                ("regime_mismatch", lambda r: case_named(
                    r, "cycle_sept_pas")["metrics"].__setitem__(
                        "regime_mismatch_count", 1)),
                ("negative_error", lambda r: case_named(
                    r, "cycle_sept_pas")["metrics"].__setitem__(
                        "stress_error_scaled", -1.0)),
                ("identities", lambda r: case_named(
                    r, "cycle_sept_pas").__setitem__(
                        "reference_identities_exact", False)),
                ("missing_case", lambda r: r["cases"].pop()),
                ("renamed_case", lambda r: case_named(
                    r, "cycle_sept_pas").__setitem__("name", "autre")),
                ("missing_plateau_check", lambda r: case_named(
                    r, "palier_00317").pop("plateau_check")),
                ("missing_subdivision", lambda r: case_named(
                    r, "subdivision_branches").pop("subdivision_invariance")),
                ("missing_hardening", lambda r: r.__setitem__(
                    "hardening_comparison", {})),
                ("summary_regimes", lambda r: r["summary"].__setitem__(
                    "regime_mismatch_count", 1)),
        ):
            with self.subTest(fault=label):
                report = copy.deepcopy(self.report)
                mutate(report)
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(failures, label)

    def test_verdict_rejette_paliers_et_subdivision_falsifies(self):
        for field in ("stress_change_scaled", "state_change_scaled",
                      "energy_change_scaled", "tangent_error_scaled"):
            with self.subTest(plateau_field=field):
                report = copy.deepcopy(self.report)
                plateau = case_named(report, "palier_00317")["plateau_check"]
                plateau[field] = 1.0
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(
                    any(field in item for item in failures), failures)
        for value in (1.0, 1e-9):
            with self.subTest(plateau_dissipation=value):
                report = copy.deepcopy(self.report)
                plateau = case_named(report, "palier_00121")["plateau_check"]
                plateau["dissipation_increment_J_m3"] = value
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(
                    any("dissipation_increment_J_m3" in item
                        for item in failures), failures)
        report = copy.deepcopy(self.report)
        case_named(report, "palier_parfait")["plateau_check"]["regime"] = (
            "plastic")
        failures = []
        measure.check_report(report, self.limits, failures)
        self.assertTrue(any("régime répété" in item for item in failures),
                        failures)
        for field in ("stress_gap_scaled", "tangent_gap_scaled",
                      "state_gap_scaled", "energy_gap_scaled"):
            with self.subTest(subdivision_field=field):
                report = copy.deepcopy(self.report)
                invariance = case_named(
                    report, "subdivision_branches")["subdivision_invariance"]
                invariance[field] = 1.0
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(
                    any(field in item for item in failures), failures)

    def test_seuil_accepte_juste_en_dessous_et_rejette_juste_au_dessus(self):
        band = self.limits["stress_error_scaled"]
        for label, value, expect_failure in (
                ("moitie", 0.5 * band, False),
                ("juste_au_dessus", 2.0 * band, True)):
            with self.subTest(label=label):
                report = copy.deepcopy(self.report)
                case_named(report, "cycle_sept_pas")["metrics"][
                    "stress_error_scaled"] = value
                failures = []
                measure.check_report(report, self.limits, failures)
                if expect_failure:
                    self.assertTrue(failures)
                else:
                    self.assertEqual(failures, [])

    def test_falsification_des_pas_sans_modifier_le_resume(self):
        for section, key, value in (("engine", "stress_Pa", 0.0),
                                    ("engine", "regime", "elastic"),
                                    ("reference", "stress_Pa", 0.0),
                                    ("errors_scaled", "stress_error_scaled", 1.0)):
            with self.subTest(section=section, key=key):
                report = copy.deepcopy(self.report)
                report["cases"][0]["steps"][2][section][key] = value
                failures = []
                measure.check_report(report, self.limits, failures)
                self.assertTrue(failures)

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


if __name__ == "__main__":
    unittest.main()
