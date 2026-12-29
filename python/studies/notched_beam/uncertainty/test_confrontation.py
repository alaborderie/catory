"""Synthetic tests and mutation checks for the notched-beam confrontation."""

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import confrontation as c  # noqa: E402

FRACTIONS = [index / 20.0 for index in range(1, 21)]
REFINED_FRACTIONS = sorted(set(FRACTIONS + [0.925]))
CALIBRATION_TRAVEL = 2.5e-5
CALIBRATION_GC = 6.25
BASE_SOLVER = "a" * 64
H8_SOLVER = "b" * 64
H8_INPUT = "c" * 64

ARCHIVE_GROUP_MEMBERS = {
    "Half-notched": {
        1: ["Ep111", "Ep211", "Ep212"],
        2: ["Ep121", "Ep122", "Ep721", "Ep722", "Ep823"],
        3: ["Ep134", "Ep235"],
        4: ["Ep145", "Ep146", "Ep246"],
    },
    "Fifth-notched": {
        1: ["Ep511", "Ep612", "Ep613"],
        2: ["Ep522", "Ep523", "Ep621"],
        3: ["Ep531", "Ep733", "Ep832"],
        4: ["Ep541", "Ep642"],
    },
    "Un-notched": {
        1: ["Ep311", "Ep413"],
        2: ["Ep321", "Ep322", "Ep423"],
        3: ["Ep331", "Ep432", "Ep433"],
        4: ["Ep341", "Ep342"],
    },
}


def synthetic_peak_kn(group_index, member_index):
    return 100.0 * group_index + member_index + 1.0


def synthetic_cmod_mm(group_index, member_index):
    return 0.01 + 0.001 * group_index + 0.001 * member_index


def make_record(specimen, forces, cmods):
    role = c.EXPECTED_ROLES[specimen]
    geometry = c._expected_geometry(specimen)
    samples = []
    for index, (force, cmod) in enumerate(zip(forces, cmods)):
        samples.append([
            float(force), (index + 1) * 1e-6, float(cmod), float(index)])
    return {
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "archive_sha256": c.SHA256,
        "member": f"synthetic/{specimen}.txt",
        "specimen": specimen,
        "role": role,
        "self_weight_corrected": False,
        "geometry_m": geometry,
        "nominal_dimensions": ["length", "notch_width"],
        "columns": ["force_N", "machine_travel_m", "cmod_m", "time_s"],
        "samples": samples,
    }


def make_history(fractions, final_travel, forces, cmods):
    rows = []
    work = 0.0
    previous_force = 0.0
    previous_travel = 0.0
    for fraction, force, cmod in zip(fractions, forces, cmods):
        travel = fraction * final_travel
        work += (previous_force + force) * (travel - previous_travel) / 2.0
        elastic = 0.5 * force * travel
        fracture = max(0.0, work - elastic)
        gap = work - elastic - fracture
        stored = elastic + fracture
        rows.append({
            "travel_m": travel,
            "force_N": float(force),
            "cmod_m": float(cmod),
            "left_N": float(force) / 2.0,
            "right_N": float(force) / 2.0,
            "tensile_pad_N": 0.0,
            "max_damage": min(0.9, 0.1 + 0.4 * fraction),
            "pad_gap_m": [0.0],
            "work_trapezoid_J": work,
            "elastic_J": elastic,
            "fracture_J": fracture,
            "work_gap_J": gap,
            "mechanical_residual": 1e-11,
            "damage_residual": 1e-11,
            "force_imbalance_N": 0.0,
            "gap_rel_stored": gap / stored if stored > 0.0 else 0.0,
        })
        previous_force = force
        previous_travel = travel
    return rows


def make_case(specimen, fractions, final_travel, forces, cmods,
              method="direct", h_m=0.01, gc=CALIBRATION_GC):
    return {
        "requested_width_m": 0.02,
        "driven_nodes": 2,
        "driven_span_m": 0.02,
        "history": make_history(fractions, final_travel, forces, cmods),
        "platen_nodes": [0, 1],
        "points": [[0.0, 0.0], [1.0, 0.0]],
        "cells": [[0, 1, 0]],
        "specimen": specimen,
        "role": c.EXPECTED_ROLES[specimen],
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "geometry_m": c._expected_geometry(specimen),
        "h_m": h_m,
        "spectral": True,
        "at2": [gc, 0.01, 1e-5],
        "method": method,
        "peak_sample": 1,
        "peak_at_boundary": False,
        "bilateral_loading": False,
        "illustrative": True,
    }


def make_h8_case(forces, cmods, solver_sha=H8_SOLVER):
    rows = make_history(
        FRACTIONS, CALIBRATION_TRAVEL, forces, cmods)
    steps = []
    for index, row in enumerate(rows):
        step = {
            "step": index + 1,
            "fraction": FRACTIONS[index],
            "force_N": row["force_N"],
            "cmod_m": row["cmod_m"],
            "mechanical_residual": row["mechanical_residual"],
            "damage_residual": row["damage_residual"],
            "elastic_J": row["elastic_J"],
            "fracture_J": row["fracture_J"],
            "work_trapezoid_J": row["work_trapezoid_J"],
            "work_gap_J": row["work_gap_J"],
            "gap_rel_stored": row["gap_rel_stored"],
            "max_damage": row["max_damage"],
        }
        steps.append(step)
    return {
        "level": "h-0.008",
        "solver": "plane --direct",
        "solver_sha256": solver_sha,
        "input_sha256": H8_INPUT,
        "fractions": list(FRACTIONS),
        "fractions_exact_frozen_grid": True,
        "model_roundtrip_exact": True,
        "strict_at2_parser_and_final_balance": "PASS",
        "mesh_refinement_validate_case": "PASS",
        "final_travel_m": CALIBRATION_TRAVEL,
        "irreversible_node_by_node": True,
        "max_tensile_pad_N": 0.0,
        "min_pad_gap_m": 0.0,
        "max_abs_force_imbalance_N": 0.0,
        "per_step": steps,
    }


def profile(peak_index, peak_force, base_force=100.0, count=20):
    fractions = [(index + 1) / count for index in range(count)]
    peak_fraction = fractions[peak_index]
    values = []
    for index, fraction in enumerate(fractions):
        if index <= peak_index:
            values.append(peak_force * fraction / peak_fraction)
        else:
            tail = (fraction - peak_fraction) / (1.0 - peak_fraction)
            values.append(peak_force * (1.0 - 0.2 * tail))
    return values


def linear_cmods(start, end, count):
    return [start + (end - start) * index / (count - 1)
            for index in range(count)]


def synthetic_archive_fixture():
    lines = [
        "| Size index | Half-notched (i = 1) | Fifth-notched (i = 2) "
        "| Un-notched (i = 3) |",
        "|---|---|---|---|",
    ]
    files = {}
    group_index = 0
    for size in (1, 2, 3, 4):
        cells = [f"n = {size}"]
        for configuration in c.GROUP_CONFIGURATIONS:
            cells.append(", ".join(
                ARCHIVE_GROUP_MEMBERS[configuration][size]))
        lines.append("| " + " | ".join(cells) + " |")
    for configuration in c.GROUP_CONFIGURATIONS:
        for size in (1, 2, 3, 4):
            for member_index, member in enumerate(
                    ARCHIVE_GROUP_MEMBERS[configuration][size]):
                force_kn = synthetic_peak_kn(group_index, member_index)
                cmod_mm = synthetic_cmod_mm(group_index, member_index)
                text = (
                    "# synthetic record\n"
                    f"{force_kn * 0.5:.6f} 0.000000 {cmod_mm * 0.5:.9f} 0.0\n"
                    f"{force_kn:.6f} 0.001000 {cmod_mm:.9f} 1.0\n"
                )
                files[
                    f"{c.GROUP_DATA_PREFIX}{configuration}_{member}.txt"
                ] = text.encode("ascii")
            group_index += 1
    return "\n".join(lines) + "\n", files


def make_synthetic_dispersion():
    readme, files = synthetic_archive_fixture()
    groups = c.parse_group_members(readme)
    public, member_map = c.compute_group_dispersion(
        groups, lambda name: files[name])
    return c._dispersion_document(public, member_map)


def fixture():
    records = {
        "Ep134": make_record("Ep134", [10.0, 500.0], [1e-6, 5e-6]),
        "Ep235": make_record("Ep235", [10.0, 320.0, 100.0],
                             [1e-6, 2.5e-6, 5e-6]),
        "Ep121": make_record("Ep121", [10.0, 20.0, 500.0],
                             [1e-6, 2e-6, 10e-6]),
    }
    reference_geometry = c._expected_geometry("Ep134")
    reference = {
        "requested_width_m": 0.02,
        "driven_nodes": 2,
        "driven_span_m": 0.02,
        "history": make_history(
            FRACTIONS, 1e-4, [100.0 * index for index in range(1, 21)],
            linear_cmods(1e-6, 1e-4, 20)),
        "platen_nodes": [0, 1],
        "points": [[0.0, 0.0], [1.0, 0.0]],
        "cells": [[0, 1, 0]],
        "specimen": "Ep134",
        "role": "calibration",
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "geometry_m": reference_geometry,
        "h_m": 0.01,
        "spectral": True,
        "at2": [100.0, 0.01, 1e-5],
        "method": "direct",
        "peak_at_boundary": True,
        "bilateral_loading": False,
    }
    calibration_case = make_case(
        "Ep134", FRACTIONS, CALIBRATION_TRAVEL,
        profile(4, 500.0), linear_cmods(0.8e-6, 4.0e-6, 20))
    fit = {
        "archive_sha256": c.SHA256,
        "parameters": {
            "scale": 0.25,
            "gc_J_m2": CALIBRATION_GC,
            "travel_m": CALIBRATION_TRAVEL,
        },
        "cases": [{
            "specimen": "Ep134", "role": "calibration", "solved": True,
            "predicted_peak_N": 500.0, "observed_peak_N": 500.0,
        }],
    }
    controls = [
        {
            "label": "Ep235-h10-direct",
            "sha256": "1" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep235", FRACTIONS, CALIBRATION_TRAVEL,
                profile(11, 300.0), linear_cmods(1e-6, 5e-5, 20)),
        },
        {
            "label": "Ep121-h10-direct",
            "sha256": "2" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
                profile(11, 400.0), linear_cmods(1.2e-6, 8e-6, 20)),
        },
        {
            "label": "Ep121-h10-pcg",
            "sha256": "3" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
                profile(11, 400.0), linear_cmods(1.2e-6, 8e-6, 20),
                method="pcg"),
        },
        {
            "label": "Ep121-h20-direct",
            "sha256": "4" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
                [100.0 + 20.0 * index for index in range(20)],
                linear_cmods(1.2e-6, 7e-6, 20), h_m=0.02),
        },
        {
            "label": "Ep121-h10-refined-direct",
            "sha256": "5" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep121", REFINED_FRACTIONS, CALIBRATION_TRAVEL,
                profile(11, 401.0, count=len(REFINED_FRACTIONS)),
                linear_cmods(1.2e-6, 8.1e-6, len(REFINED_FRACTIONS))),
        },
        {
            "label": "Ep121-h8-direct",
            "sha256": "6" * 64,
            "solver_sha256": H8_SOLVER,
            "data": make_h8_case(
                profile(11, 399.0), linear_cmods(1.2e-6, 7.9e-6, 20)),
        },
    ]
    return {
        "records": records,
        "reference": reference,
        "fit": fit,
        "calibration_case": {
            "data": calibration_case, "sha256": "7" * 64},
        "controls": controls,
        "experimental_dispersion": make_synthetic_dispersion(),
        "hashes": {
            "provenance_manifest_sha256": "0" * 64,
            "reference_sha256": "8" * 64,
            "fit_report_sha256": "9" * 64,
            "calibration_case_sha256": "7" * 64,
            "reference_solver_sha256": BASE_SOLVER,
            "fit_report_solver_sha256": BASE_SOLVER,
            "calibration_case_solver_sha256": BASE_SOLVER,
        },
    }


def build(fixture_data, controls=None):
    return c.build_report(
        records=fixture_data["records"],
        reference=fixture_data["reference"],
        fit_report=fixture_data["fit"],
        controls=fixture_data["controls"] if controls is None
        else controls,
        calibration_case=fixture_data["calibration_case"],
        hashes=fixture_data["hashes"],
        experimental_dispersion=fixture_data["experimental_dispersion"])


def find_keys(value, target):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == target:
                found.append(key)
            found.extend(find_keys(item, target))
    elif isinstance(value, list):
        for item in value:
            found.extend(find_keys(item, target))
    return found


def independent_distribution(values):
    count = len(values)
    mean = math.fsum(values) / count
    variance = math.fsum((value - mean) ** 2 for value in values) / (
        count - 1)
    return {
        "count": count,
        "minimum": min(values),
        "maximum": max(values),
        "range": max(values) - min(values),
        "mean": mean,
        "sample_standard_deviation": math.sqrt(variance),
        "coefficient_of_variation": math.sqrt(variance) / mean,
    }


class ConfrontationTests(unittest.TestCase):
    def assert_invalid(self, function, *args, **kwargs):
        with self.assertRaises(ValueError):
            function(*args, **kwargs)

    def test_synthetic_report_clean_calibration_and_schema(self):
        report = build(fixture())
        self.assertEqual(
            report["schema"],
            "catory-notched-beam-uncertainty-confrontation-2")
        self.assertTrue(report["non_blind"])
        self.assertEqual(report["calibration_ep134"]["specimen"], "Ep134")
        self.assertTrue(report["calibration_ep134"]["separate_from_controls"])
        self.assertAlmostEqual(
            report["calibration_ep134"]
            ["parameters_recomputed_from_ep134_peak_only"]["gc_J_m2"],
            CALIBRATION_GC)
        self.assertIn("Ep235-h10-direct", report["controls"])
        self.assertIn("Ep121-h10-direct", report["controls"])
        for summary in report["controls"].values():
            self.assertIn(summary["specimen"], ("Ep235", "Ep121"))
        for forbidden in ("samples", "history", "points", "cells",
                          "damage", "per_step", "members", "member_to_group"):
            self.assertEqual(find_keys(report, forbidden), [])
        encoded = json.dumps(report, allow_nan=False)
        for non_target in ("Ep111", "Ep122", "Ep211", "Ep311"):
            self.assertNotIn(non_target, encoded)
        self.assertIsNone(
            report["criteria"]["predictive_accuracy_pass_fail_threshold"])
        self.assertNotIn(
            "post_hoc_threshold_adjustment", report["criteria"])
        self.assertNotIn(
            "predefined", json.dumps(report["criteria"]).lower())
        self.assertNotIn(
            "post-hoc", json.dumps(report["criteria"]).lower())
        self.assertTrue(report["experimental_uncertainty"]["available"]
                        is False)
        self.assertTrue(report["instrumental_uncertainty"]["available"]
                        is False)
        self.assertTrue(
            report["repeatability"]["comparable_repetitions_available"]
            is False)
        self.assertEqual(len(report["solver_fingerprints"]), 9)
        for value in report["solver_fingerprints"].values():
            self.assertRegex(value, r"^[0-9a-f]{64}$")

    def test_full_linear_recalculation_peak_bias_rms_sign(self):
        record = make_record("Ep121", [100.0, 200.0], [1e-6, 10e-6])
        case_data = make_case(
            "Ep121", [0.5, 1.0], CALIBRATION_TRAVEL,
            [50.0, 150.0], [1e-6, 10e-6])
        calibration = {
            "gc_J_m2": CALIBRATION_GC, "travel_m": CALIBRATION_TRAVEL}
        info = c._validate_full_case(
            case_data, record, calibration, "linear")
        info.update({
            "label": "linear", "sha256": "d" * 64,
            "solver_sha256": BASE_SOLVER, "input_sha256": None,
            "extras": None, "group_key": "half_notched_n2",
        })
        summary, normalized = c._summarize_case(
            record, info, calibration, "d" * 64)
        self.assertEqual(summary["predicted_peak_N"], 150.0)
        self.assertEqual(summary["observed_peak_N"], 200.0)
        self.assertEqual(summary["peak_force_difference_N"], -50.0)
        self.assertAlmostEqual(summary["relative_peak_error"], -0.25)
        self.assertEqual(summary["cmod_at_peak_difference_simulated_minus_observed_m"],
                         0.0)
        self.assertEqual(summary["coverage"]["common_domain_m"],
                         [1e-6, 10e-6])
        metrics = summary["common_domain_metrics"]
        self.assertEqual(metrics["evaluated_points"], 101)
        self.assertAlmostEqual(metrics["bias_N"], -50.0)
        self.assertAlmostEqual(metrics["rms_N"], 50.0)
        self.assertAlmostEqual(metrics["maximum_absolute_residual_N"], 50.0)
        self.assertEqual(normalized["final_force_N"], 150.0)
        # A positive residual sign is also checked independently.
        case_data = make_case(
            "Ep121", [0.5, 1.0], CALIBRATION_TRAVEL,
            [250.0, 350.0], [1e-6, 10e-6])
        info = c._validate_full_case(
            case_data, record, calibration, "linear-positive")
        info.update({
            "label": "linear-positive", "sha256": "e" * 64,
            "solver_sha256": BASE_SOLVER, "input_sha256": None,
            "extras": None, "group_key": "half_notched_n2",
        })
        summary, _ = c._summarize_case(
            record, info, calibration, "e" * 64)
        self.assertAlmostEqual(summary["common_domain_metrics"]["bias_N"],
                               150.0)
        self.assertAlmostEqual(summary["common_domain_metrics"]["rms_N"],
                               150.0)

    def test_peak_metrics_coverage_boundary_thickness_and_h8_isolation(self):
        report = build(fixture())
        ep121 = report["controls"]["Ep121-h10-direct"]
        self.assertEqual(ep121["predicted_peak_N"], 400.0)
        self.assertEqual(ep121["observed_peak_N"], 500.0)
        self.assertAlmostEqual(ep121["relative_peak_error"], -0.2)
        self.assertAlmostEqual(ep121["relative_peak_error_interior"], -0.2)
        coverage = ep121["coverage"]
        self.assertAlmostEqual(coverage["common_domain_m"][0], 1.2e-6)
        self.assertAlmostEqual(coverage["common_domain_m"][1], 8e-6)
        self.assertEqual(coverage["observed_peak_in_common_domain"],
                         "outside_above")
        self.assertAlmostEqual(coverage["observed_peak_outside_common_m"],
                               2e-6)
        self.assertAlmostEqual(
            coverage["common_upper_over_observed_peak_cmod"], 0.8)
        self.assertEqual(ep121["common_domain_metrics"]["evaluated_points"],
                         101)
        ep235 = report["controls"]["Ep235-h10-direct"]
        self.assertEqual(ep235["coverage"]["observed_peak_in_common_domain"],
                         "interior")
        self.assertAlmostEqual(
            ep235["coverage"]["observed_peak_outside_common_m"], 0.0)
        ratio = (c._expected_geometry("Ep235")["thickness"]
                 / c._expected_geometry("Ep134")["thickness"])
        self.assertAlmostEqual(
            ep235["thickness_ratio_ep235_over_ep134"], ratio)
        self.assertAlmostEqual(
            ep235["ep134_thickness_scaled_peak_N"], 500.0 * ratio)
        self.assertAlmostEqual(
            ep235["predicted_peak_relative_to_thickness_scaled_ep134"],
            300.0 / (500.0 * ratio) - 1.0)
        boundary = report["controls"]["Ep121-h20-direct"]
        self.assertTrue(boundary["predicted_peak_is_boundary"])
        self.assertIsNone(boundary["relative_peak_error_interior"])
        self.assertIsNotNone(boundary["relative_peak_error"])
        self.assertIn("sampled_peak_at_boundary_is_only_a_lower_bound",
                      boundary["qualifiers"])
        h8 = report["controls"]["Ep121-h8-direct"]
        self.assertEqual(h8["h_m"], 0.008)
        self.assertEqual(h8["solver_sha256"], H8_SOLVER)
        self.assertEqual(h8["input_sha256"], H8_INPUT)
        self.assertEqual(h8["source_format"], "h8_direct_aggregate")
        mesh = report["numerical_sensitivity"]["mesh"]
        self.assertEqual(len(mesh), 1)
        self.assertEqual(mesh[0]["solver_sha256"], BASE_SOLVER)
        self.assertEqual([level["h_m"] for level in mesh[0]["levels"]],
                         [0.02, 0.01])
        self.assertNotIn(0.008, [level["h_m"] for level in mesh[0]["levels"]])
        isolated = report["numerical_sensitivity"]["changed_solver_isolated"]
        self.assertEqual(len(isolated), 1)
        self.assertEqual(isolated[0]["baseline_solver_sha256"], BASE_SOLVER)
        self.assertEqual(isolated[0]["changed_solver_sha256"], H8_SOLVER)
        self.assertEqual(isolated[0]["changed_h_m"], 0.008)
        self.assertAlmostEqual(
            isolated[0]["peak_force_difference_changed_minus_baseline_N"],
            -1.0)
        self.assertIn("mixed mesh and solver-fingerprint change",
                      isolated[0]["interpretation"])

    def test_experimental_group_dispersion_recomputed_and_clean(self):
        dispersion = make_synthetic_dispersion()
        self.assertEqual(len(dispersion["groups"]), 12)
        self.assertEqual(dispersion["units"]["peak_force"], "N")
        self.assertEqual(dispersion["units"]["peak_cmod"], "m")
        self.assertIn("n-1",
                      dispersion["criteria"]["sample_standard_deviation"])
        by_key = {group["key"]: group for group in dispersion["groups"]}
        self.assertEqual(set(by_key), {
            f"{configuration.lower().replace('-', '_')}_n{size}"
            for configuration in c.GROUP_CONFIGURATIONS
            for size in (1, 2, 3, 4)})
        target = by_key["half_notched_n2"]
        self.assertEqual(target["n_specimens"], 5)
        self.assertNotIn("members", target)
        group_index = 1
        forces = [
            synthetic_peak_kn(group_index, index) * 1000.0
            for index in range(5)]
        cmods = [
            synthetic_cmod_mm(group_index, index) / 1000.0
            for index in range(5)]
        expected_force = independent_distribution(forces)
        expected_cmod = independent_distribution(cmods)
        for name, expected in expected_force.items():
            self.assertAlmostEqual(target["peak_force_N"][name], expected)
        for name, expected in expected_cmod.items():
            self.assertAlmostEqual(target["peak_cmod_m"][name], expected)
        self.assertEqual(
            target["peak_force_N"]
            ["sample_standard_deviation_denominator"], "n-1")
        self.assertAlmostEqual(
            target["peak_force_N"]["coefficient_of_variation"],
            expected_force["coefficient_of_variation"])
        self.assertFalse(
            dispersion["criteria"]["individual_curves_published"])
        self.assertFalse(
            dispersion["criteria"]
            ["explicit_specimen_to_value_mapping_table_stored"])
        self.assertTrue(
            dispersion["criteria"]
            ["n2_individual_values_published_as_min_max"])
        self.assertTrue(
            dispersion["criteria"]
            ["target_n2_values_identifiable_from_calibration_controls"])
        self.assertIn("n=2",
                      dispersion["criteria"]["envelope_interpretation"])
        self.assertIn("two individual specimen",
                      dispersion["criteria"]["envelope_interpretation"])
        self.assertIn("identifiable",
                      dispersion["criteria"]["envelope_interpretation"])
        self.assertEqual(dispersion["member_to_group"]["Ep121"],
                         "half_notched_n2")
        # Mutating one synthetic peak changes the recomputed statistics.
        readme, files = synthetic_archive_fixture()
        first_member = (
            f"{c.GROUP_DATA_PREFIX}Half-notched_Ep121.txt")
        lines = files[first_member].decode("ascii").splitlines()
        lines[-1] = "250.000000 0.001000 0.011000000 1.0"
        files[first_member] = ("\n".join(lines) + "\n").encode("ascii")
        groups = c.parse_group_members(readme)
        public, _ = c.compute_group_dispersion(
            groups, lambda name: files[name])
        changed = {group["key"]: group for group in public}[
            "half_notched_n2"]
        new_forces = forces[:]
        new_forces[0] = 250000.0
        expected_new = independent_distribution(new_forces)
        self.assertAlmostEqual(
            changed["peak_force_N"]["sample_standard_deviation"],
            expected_new["sample_standard_deviation"])
        self.assertNotAlmostEqual(
            changed["peak_force_N"]["sample_standard_deviation"],
            expected_force["sample_standard_deviation"])
        # Parser and document validations reject malformed/leaking groups.
        self.assert_invalid(c.parse_group_members, readme.replace(
            "Ep122, Ep721", "Ep122, Ep122"))
        self.assert_invalid(c.parse_group_members, readme.replace(
            "| n = 4 |", "| n = 5 |"))
        leaking = copy.deepcopy(dispersion)
        leaking["groups"][0]["members"] = ["Ep111", "Ep211"]
        data = fixture()
        data["experimental_dispersion"] = leaking
        self.assert_invalid(build, data)
        wrong_sd = copy.deepcopy(dispersion)
        wrong_sd["groups"][0]["peak_force_N"][
            "sample_standard_deviation_denominator"] = "n"
        data = fixture()
        data["experimental_dispersion"] = wrong_sd
        self.assert_invalid(build, data)

    def test_disjoint_common_domain_is_rejected(self):
        data = fixture()
        case = data["controls"][1]["data"]
        for row in case["history"]:
            row["cmod_m"] += 5e-5
        self.assert_invalid(build, data)

    def test_calibration_isolation_and_protocol_mutations(self):
        base = fixture()
        data = copy.deepcopy(base)
        data["controls"][0]["data"] = copy.deepcopy(
            data["calibration_case"]["data"])
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["fit"]["parameters"]["gc_J_m2"] *= 1.0001
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["records"]["Ep235"]["geometry_m"]["thickness"] *= 1.01
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["records"]["Ep121"]["role"] = "calibration"
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["records"]["Ep121"]["samples"][2][3] = 1.0
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["hashes"]["reference_solver_sha256"] = "xyz"
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        del data["controls"][0]["solver_sha256"]
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["controls"][-1]["solver_sha256"] = BASE_SOLVER
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["experimental_dispersion"]["groups"] = \
            data["experimental_dispersion"]["groups"][:11]
        self.assert_invalid(build, data)
        for mutate in (
                lambda d: d["controls"][0]["data"]["at2"].__setitem__(0, 7.0),
                lambda d: d["controls"][0]["data"].__setitem__(
                    "geometry_m", c._expected_geometry("Ep121")),
                lambda d: d["controls"][0]["data"]["history"][-1].__setitem__(
                    "travel_m", CALIBRATION_TRAVEL * 2),
                lambda d: d["controls"][1]["data"].__setitem__(
                    "method", "unknown"),
                lambda d: d["controls"][1]["data"].__setitem__(
                    "spectral", False),
                lambda d: d["controls"][1]["data"].__setitem__(
                    "bilateral_loading", True)):
            data = copy.deepcopy(base)
            mutate(data)
            self.assert_invalid(build, data)
        for field, delta in (("work_gap_J", 1e-6), ("elastic_J", 1e-6)):
            data = copy.deepcopy(base)
            data["controls"][1]["data"]["history"][5][field] += delta
            self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["controls"][1]["data"]["history"][3]["force_N"] = float("nan")
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["controls"][1]["data"]["history"][4]["max_damage"] = 0.01
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        duplicate = copy.deepcopy(data["controls"][0])
        data["controls"].append(duplicate)
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["calibration_case"]["data"]["history"][4]["force_N"] = 450.0
        self.assert_invalid(build, data)
        data = copy.deepcopy(base)
        data["hashes"]["calibration_case_solver_sha256"] = None
        self.assert_invalid(build, data)

    def test_prepeak_equilibrium_traction_and_residual_diagnostics(self):
        data = fixture()
        report = build(data)
        self.assertTrue(report["controls"]["Ep235-h10-direct"]["diagnostics"]
                        ["energy_prepeak_gap_within_0_1pct"])
        self.assertTrue(report["controls"]["Ep235-h10-direct"]["diagnostics"]
                        ["force_balance_within_tolerance"])
        self.assertTrue(report["controls"]["Ep235-h10-direct"]["diagnostics"]
                        ["unilateral_no_tension_within_tolerance"])
        # Direct synthetic recomputation: a pre-peak gap between 0.1 % and
        # 5 % flags only the pre-peak criterion; global remains within 5 %.
        rows = []
        for index, (force, gap) in enumerate(zip(
                (90.0, 100.0, 80.0), (0.0, 0.002, 0.010))):
            rows.append({
                "travel_m": (index + 1) * 1e-6,
                "force_N": force,
                "left_N": force / 2.0,
                "right_N": force / 2.0,
                "force_imbalance_N": 0.0,
                "tensile_pad_N": 0.0,
                "min_pad_gap_m": 0.0,
                "work_trapezoid_J": 1.0 + gap,
                "elastic_J": 1.0,
                "fracture_J": 0.0,
                "work_gap_J": gap,
                "mechanical_residual": 1e-11,
                "damage_residual": 1e-11,
            })
        diagnostics = c._diagnostics(rows, 3e-6, None)
        self.assertEqual(
            diagnostics["peak_step_index_zero_based"], 1)
        self.assertAlmostEqual(
            diagnostics["energy_max_gap_rel_stored_prepeak"], 0.002)
        self.assertFalse(
            diagnostics["energy_prepeak_gap_within_0_1pct"])
        self.assertTrue(diagnostics["energy_global_gap_within_5pct"])
        # Force equilibrium flag catches declared and recomputed imbalance.
        data = fixture()
        data["controls"][0]["data"]["history"][4]["force_imbalance_N"] = 1.0
        summary = build(data)["controls"]["Ep235-h10-direct"]
        self.assertFalse(
            summary["diagnostics"]["force_balance_within_tolerance"])
        self.assertIn("force_balance_above_inherited_tolerance",
                      summary["qualifiers"])
        data = fixture()
        data["controls"][0]["data"]["history"][4]["left_N"] = 0.0
        summary = build(data)["controls"]["Ep235-h10-direct"]
        self.assertFalse(
            summary["diagnostics"]["force_balance_within_tolerance"])
        # Tensile platen reaction and negative gap flags/rejections.
        data = fixture()
        data["controls"][0]["data"]["history"][4]["tensile_pad_N"] = 1.0
        summary = build(data)["controls"]["Ep235-h10-direct"]
        self.assertFalse(
            summary["diagnostics"]["unilateral_no_tension_within_tolerance"])
        self.assertIn("tensile_pad_above_inherited_tolerance",
                      summary["qualifiers"])
        data = fixture()
        data["controls"][0]["data"]["history"][4]["pad_gap_m"] = [-1e-6]
        self.assert_invalid(build, data)
        # h8 aggregate traction flag is also checked from its top level.
        data = fixture()
        h8 = data["controls"][-1]["data"]
        h8["max_tensile_pad_N"] = 1.0
        summary = build(data)["controls"]["Ep121-h8-direct"]
        self.assertFalse(
            summary["diagnostics"]["unilateral_no_tension_within_tolerance"])
        # h8 aggregate equilibrium flag is recomputed from its top level.
        data = fixture()
        h8 = data["controls"][-1]["data"]
        h8["max_abs_force_imbalance_N"] = 1.0
        summary = build(data)["controls"]["Ep121-h8-direct"]
        self.assertFalse(
            summary["diagnostics"]["force_balance_within_tolerance"])
        self.assertIn("force_balance_above_inherited_tolerance",
                      summary["qualifiers"])

    def test_diagnostic_flags_are_reported_without_predictive_cutoff(self):
        data = fixture()
        case = data["controls"][0]["data"]
        row = case["history"][12]
        row["fracture_J"] = 0.0
        row["work_gap_J"] = row["work_trapezoid_J"] - row["elastic_J"]
        stored = row["elastic_J"]
        row["gap_rel_stored"] = row["work_gap_J"] / stored if stored else 0.0
        row["mechanical_residual"] = 2e-10
        row["damage_residual"] = 2e-9
        report = build(data)
        summary = report["controls"]["Ep235-h10-direct"]
        flags = summary["diagnostics"]
        self.assertFalse(flags["energy_global_gap_within_5pct"])
        self.assertFalse(flags["mechanical_within_1e-10"])
        self.assertFalse(flags["damage_within_1e-9"])
        self.assertIn("global_energy_gap_above_inherited_5pct_flag",
                      summary["qualifiers"])
        self.assertIn("mechanical_residual_above_inherited_bound",
                      summary["qualifiers"])
        self.assertEqual(
            report["criteria"]["documented_diagnostic_flags_inherited"]
            ["global_absolute_relative_energy_gap_max"], 0.05)
        self.assertEqual(
            report["criteria"]["documented_diagnostic_flags_inherited"]
            ["prepeak_absolute_relative_energy_gap_max"], 0.001)
        self.assertIsNone(
            report["criteria"]["predictive_accuracy_pass_fail_threshold"])

    def test_repeatability_requires_identical_runs_and_sensitivity_is_separate(self):
        report = build(fixture())
        self.assertFalse(report["repeatability"]
                         ["comparable_repetitions_available"])
        self.assertEqual(report["repeatability"]["groups_with_repeats"], [])
        solver = report["numerical_sensitivity"]["solver_method"]
        self.assertEqual(len(solver), 1)
        self.assertEqual(solver[0]["solver_sha256"], BASE_SOLVER)
        self.assertAlmostEqual(
            solver[0]["peak_force_difference_pcg_minus_direct_N"], 0.0)
        self.assertIn("not repeatability", solver[0]["interpretation"])
        mesh = report["numerical_sensitivity"]["mesh"]
        self.assertEqual(len(mesh), 1)
        self.assertEqual(mesh[0]["solver_sha256"], BASE_SOLVER)
        self.assertEqual(len(mesh[0]["levels"]), 2)
        self.assertIn("same-solver spatial discretization",
                      mesh[0]["interpretation"])
        isolated = report["numerical_sensitivity"]["changed_solver_isolated"]
        self.assertEqual(len(isolated), 1)
        self.assertIn("mixed mesh and solver-fingerprint change",
                      isolated[0]["interpretation"])
        load = report["numerical_sensitivity"]["load_step"]
        self.assertEqual(len(load), 1)
        self.assertEqual([grid["n_steps"] for grid in load[0]["grids"]],
                         [20, len(REFINED_FRACTIONS)])
        data = fixture()
        duplicate = copy.deepcopy(data["controls"][1])
        duplicate["label"] = "Ep121-h10-direct-repeat"
        duplicate["sha256"] = "e" * 64
        duplicate["solver_sha256"] = BASE_SOLVER
        duplicate["data"] = make_case(
            "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
            profile(11, 402.0), linear_cmods(1.2e-6, 8e-6, 20))
        data["controls"].append(duplicate)
        repeated = build(data)
        self.assertTrue(repeated["repeatability"]
                        ["comparable_repetitions_available"])
        groups = repeated["repeatability"]["groups_with_repeats"]
        self.assertEqual(len(groups), 1)
        metric = groups[0]["metrics"]["predicted_peak_N"]
        self.assertEqual(metric["values"], [400.0, 402.0])
        self.assertAlmostEqual(metric["range"], 2.0)
        self.assertAlmostEqual(metric["mean"], 401.0)
        self.assertAlmostEqual(metric["sample_standard_deviation"],
                               math.sqrt(2.0))
        # Same method/grid but a different solver fingerprint is not a repeat.
        data = fixture()
        duplicate = copy.deepcopy(data["controls"][1])
        duplicate["label"] = "Ep121-h10-direct-other-binary"
        duplicate["sha256"] = "f" * 64
        duplicate["solver_sha256"] = "d" * 64
        duplicate["data"] = make_case(
            "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
            profile(11, 402.0), linear_cmods(1.2e-6, 8e-6, 20))
        data["controls"].append(duplicate)
        not_repeated = build(data)
        self.assertFalse(not_repeated["repeatability"]
                         ["comparable_repetitions_available"])

    def test_h8_direct_real_aggregate_and_mutations(self):
        path = HERE.parent / "mesh_refinement" / "h8_direct.json"
        data = json.loads(path.read_text())
        history, rows, extras, travel = c._validate_h8_direct(
            data, 3.084863443309796e-5, "h8")
        self.assertEqual(len(history), 20)
        self.assertEqual(len(rows), 20)
        peak = max(rows, key=lambda row: row["force_N"])
        self.assertAlmostEqual(peak["force_N"], 2398.3916386316478)
        self.assertAlmostEqual(peak["fraction"], 0.9)
        self.assertEqual(extras["max_tensile_pad_N"], 0.0)
        self.assertEqual(
            data["solver_sha256"],
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38")
        mutations = []
        broken = copy.deepcopy(data)
        broken["final_travel_m"] *= 1.01
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["fractions"][3] = 0.21
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["solver"] = "plane --pcg"
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["level"] = "h-0.010"
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["solver_sha256"] = "xyz"
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["input_sha256"] = "not-a-sha"
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["per_step"][5]["force_N"] = float("inf")
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["per_step"][10]["max_damage"] = 0.0
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["per_step"][7]["work_gap_J"] += 1e-5
        mutations.append(broken)
        broken = copy.deepcopy(data)
        broken["max_tensile_pad_N"] = -1.0
        mutations.append(broken)
        for item in mutations:
            self.assert_invalid(c._validate_h8_direct, item,
                                3.084863443309796e-5, "h8")

    def test_mesh_interior_range_recomputed_excludes_boundary_h20(self):
        data = fixture()
        data["controls"].append({
            "label": "Ep121-h15-direct",
            "sha256": "a" * 64,
            "solver_sha256": BASE_SOLVER,
            "data": make_case(
                "Ep121", FRACTIONS, CALIBRATION_TRAVEL,
                profile(11, 450.0), linear_cmods(1.2e-6, 8e-6, 20),
                h_m=0.015),
        })
        report = build(data)
        mesh = report["numerical_sensitivity"]["mesh"]
        self.assertEqual(len(mesh), 1)
        block = mesh[0]
        self.assertEqual([level["h_m"] for level in block["levels"]],
                         [0.02, 0.015, 0.01])
        self.assertTrue(block["levels"][0]["predicted_peak_is_boundary"])
        self.assertFalse(block["levels"][1]["predicted_peak_is_boundary"])
        self.assertFalse(block["levels"][2]["predicted_peak_is_boundary"])
        self.assertEqual(block["interior_levels_h_m"], [0.015, 0.01])
        self.assertAlmostEqual(
            block["predicted_peak_range_all_levels_N"], 480.0 - 400.0)
        self.assertAlmostEqual(
            block["predicted_peak_range_interior_levels_N"], 450.0 - 400.0)
        self.assertAlmostEqual(
            block["predicted_peak_range_diagnostic_pass_interior_N"],
            450.0 - 400.0)

    def test_provenance_manifest_portable_and_links_verified_binaries(self):
        manifest_path = HERE / "provenance.json"
        manifest = c.load_provenance(manifest_path)
        self.assertEqual(manifest["schema"],
                         "catory-notched-beam-uncertainty-provenance-1")
        self.assertEqual(manifest["archive_sha256"], c.SHA256)
        inputs = manifest["inputs"]
        external = [key for key, entry in inputs.items()
                    if entry["kind"] == "preserved_external"]
        committed = [key for key, entry in inputs.items()
                     if entry["kind"] == "committed_in_repository"]
        self.assertEqual(len(external), 10)
        self.assertEqual(committed, ["Ep121-h8-direct"])
        for key, entry in inputs.items():
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(entry["solver_sha256"], r"^[0-9a-f]{64}$")
        raw_manifest = manifest_path.read_text()
        self.assertNotIn("/tmp", raw_manifest)
        self.assertNotIn("/home", raw_manifest)
        report = json.loads((HERE / "results.json").read_text())
        self.assertEqual(
            report["inputs"]["provenance_manifest_sha256"],
            c._sha256_file(manifest_path))
        self.assertEqual(report["inputs"]["reference_sha256"],
                         inputs["Ep134-reference"]["sha256"])
        self.assertEqual(report["inputs"]["fit_report_sha256"],
                         inputs["fit-report"]["sha256"])
        self.assertEqual(report["inputs"]["calibration_case_sha256"],
                         inputs["Ep134-calibration"]["sha256"])
        self.assertEqual(
            report["solver_fingerprints"]["Ep134-reference"],
            inputs["Ep134-reference"]["solver_sha256"])
        self.assertEqual(
            report["solver_fingerprints"]["fit-report"],
            inputs["fit-report"]["solver_sha256"])
        self.assertEqual(
            report["solver_fingerprints"]["Ep134-calibration"],
            inputs["Ep134-calibration"]["solver_sha256"])
        for label, case in report["inputs"]["control_cases"].items():
            self.assertIn(label, inputs)
            self.assertEqual(case["sha256"], inputs[label]["sha256"])
            self.assertEqual(report["solver_fingerprints"][label],
                             inputs[label]["solver_sha256"])
        self.assertEqual(
            report["inputs"]["control_cases"]["Ep121-h8-direct"]
            ["input_sha256"], inputs["Ep121-h8-direct"]["input_sha256"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.json"
            path.write_text("{}\n")
            self.assert_invalid(
                c.verify_input_provenance, manifest, "Ep121-h8-direct", path)
            matching = copy.deepcopy(manifest)
            matching["inputs"]["Ep121-h8-direct"]["sha256"] = (
                c._sha256_file(path))
            entry = c.verify_input_provenance(
                matching, "Ep121-h8-direct", path)
            self.assertEqual(entry["solver_sha256"],
                             inputs["Ep121-h8-direct"]["solver_sha256"])
            broken_solver = copy.deepcopy(matching)
            broken_solver["inputs"]["Ep121-h8-direct"]["solver_sha256"] = (
                "not-a-sha")
            self.assert_invalid(
                c.validate_provenance_manifest, broken_solver)
            missing = copy.deepcopy(manifest)
            del missing["inputs"]["Ep121-h15-direct"]
            self.assert_invalid(c.validate_provenance_manifest, missing)
            path_field = copy.deepcopy(manifest)
            path_field["inputs"]["Ep121-h8-direct"]["path"] = "/tmp/x"
            self.assert_invalid(c.validate_provenance_manifest, path_field)

    def test_committed_aggregate_recomputed_values_and_clean(self):
        path = HERE / "results.json"
        if not path.exists():
            self.skipTest("results.json not generated yet")
        report = json.loads(path.read_text())
        self.assertEqual(
            report["schema"],
            "catory-notched-beam-uncertainty-confrontation-2")
        self.assertTrue(report["non_blind"])
        self.assertEqual(report["calibration_ep134"]["specimen"], "Ep134")
        self.assertEqual(report["controls"]["Ep235-h10-direct"]
                         ["coverage"]["observed_peak_in_common_domain"],
                         "interior")
        ep121 = report["controls"]["Ep121-h10-direct"]
        self.assertEqual(ep121["coverage"]["observed_peak_in_common_domain"],
                         "outside_above")
        self.assertAlmostEqual(ep121["common_domain_metrics"]["rms_N"],
                               537.3662278694502)
        self.assertAlmostEqual(
            report["controls"]["Ep235-h10-direct"]["predicted_peak_N"],
            1709.178466135458)
        self.assertAlmostEqual(
            report["controls"]["Ep235-h10-direct"]
            ["ep134_thickness_scaled_peak_N"],
            1712.5900000000001 * 50.1 / 50.2)
        h8 = report["controls"]["Ep121-h8-direct"]
        self.assertEqual(h8["h_m"], 0.008)
        self.assertEqual(
            h8["solver_sha256"],
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38")
        self.assertAlmostEqual(h8["predicted_peak_N"],
                               2398.3916386316478)
        self.assertEqual(
            report["solver_fingerprints"]["Ep121-h10-direct"],
            "fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b")
        self.assertEqual(
            report["solver_fingerprints"]["Ep121-h8-direct"],
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38")
        mesh = report["numerical_sensitivity"]["mesh"]
        self.assertEqual(len(mesh), 1)
        self.assertEqual([level["h_m"] for level in mesh[0]["levels"]],
                         [0.02, 0.015, 0.0125, 0.01])
        self.assertNotIn(0.008, [level["h_m"] for level in mesh[0]["levels"]])
        self.assertAlmostEqual(
            mesh[0]["predicted_peak_range_interior_levels_N"],
            2670.8906220486456 - 2445.5628289103815)
        self.assertAlmostEqual(
            mesh[0]["predicted_peak_range_all_levels_N"],
            2819.309727637858 - 2445.5628289103815)
        isolated = report["numerical_sensitivity"]["changed_solver_isolated"]
        self.assertEqual(len(isolated), 1)
        self.assertEqual(isolated[0]["changed_solver_sha256"],
                         h8["solver_sha256"])
        self.assertEqual(isolated[0]["baseline_solver_sha256"],
                         "fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b")
        dispersion = report["experimental_group_dispersion"]
        self.assertEqual(len(dispersion["groups"]), 12)
        target = {group["key"]: group
                  for group in dispersion["groups"]}["half_notched_n2"]
        self.assertEqual(target["n_specimens"], 5)
        self.assertAlmostEqual(target["peak_force_N"]["minimum"], 2741.55)
        self.assertAlmostEqual(target["peak_force_N"]["maximum"], 3287.87)
        self.assertAlmostEqual(target["peak_force_N"]["mean"], 3007.02,
                               places=2)
        self.assertAlmostEqual(
            target["peak_force_N"]["sample_standard_deviation"], 241.15,
            places=2)
        self.assertAlmostEqual(
            target["peak_force_N"]["coefficient_of_variation"], 0.0802,
            places=4)
        self.assertEqual(
            dispersion["specimen_groups"]["Ep121"], "half_notched_n2")
        self.assertFalse(report["experimental_uncertainty"]["available"])
        self.assertFalse(report["instrumental_uncertainty"]["available"])
        self.assertFalse(report["repeatability"]
                         ["comparable_repetitions_available"])
        self.assertTrue(report["criteria"]["predictive_accuracy_pass_fail_threshold"]
                        is None)
        self.assertNotIn(
            "post_hoc_threshold_adjustment", report["criteria"])
        for forbidden in ("samples", "history", "points", "cells",
                          "damage", "per_step", "members", "member_to_group"):
            self.assertEqual(find_keys(report, forbidden), [])
        json.dumps(report, allow_nan=False)

    def test_cli_rejects_falsified_h8_input_sha_in_manifest(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {}
            values = {
                "Ep134-reference": data["reference"],
                "fit-report": data["fit"],
                "Ep134-calibration": data["calibration_case"]["data"],
            }
            for entry in data["controls"]:
                if entry["label"] in ("Ep235-h10-direct",
                                      "Ep121-h10-direct",
                                      "Ep121-h8-direct"):
                    values[entry["label"]] = entry["data"]
            for index, (label, value) in enumerate(values.items()):
                path = folder / f"input-{index}.json"
                path.write_text(json.dumps(value, allow_nan=False))
                files[label] = path
            inputs = {}
            dummy = "d" * 64
            for label in c.PROVENANCE_EXTERNAL_KEYS:
                path = files.get(label)
                inputs[label] = {
                    "role": "synthetic",
                    "kind": "preserved_external",
                    "sha256": (c._sha256_file(path) if path else dummy),
                    "solver_sha256": BASE_SOLVER,
                }
            h8_entry = next(entry for entry in data["controls"]
                            if entry["label"] == "Ep121-h8-direct")
            inputs["Ep121-h8-direct"] = {
                "role": "h8_direct_aggregate",
                "kind": "committed_in_repository",
                "sha256": c._sha256_file(files["Ep121-h8-direct"]),
                "solver_sha256": h8_entry["solver_sha256"],
                "input_sha256": "e" * 64,
            }
            manifest = {
                "schema": c.PROVENANCE_SCHEMA,
                "note": "synthetic CLI manifest",
                "archive_sha256": c.SHA256,
                "inputs": inputs,
            }
            manifest_path = folder / "provenance.json"
            manifest_path.write_text(json.dumps(manifest))
            output = folder / "out.json"
            argv = [
                "--archive", str(folder / "archive.zip"),
                "--reference", str(files["Ep134-reference"]),
                "--fit", str(files["fit-report"]),
                "--calibration-case", str(files["Ep134-calibration"]),
                "--provenance", str(manifest_path),
                "--case", "Ep235-h10-direct=" + str(
                    files["Ep235-h10-direct"]),
                "--case", "Ep121-h10-direct=" + str(
                    files["Ep121-h10-direct"]),
                "--case", "Ep121-h8-direct=" + str(
                    files["Ep121-h8-direct"]),
                "--output", str(output),
            ]
            with mock.patch.object(
                    c, "extract",
                    side_effect=lambda archive, specimen:
                    data["records"][specimen]), \
                 mock.patch.object(
                    c, "archive_group_dispersion",
                    return_value=data["experimental_dispersion"]):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = c.main(argv)
                self.assertEqual(code, 2)
                self.assertFalse(output.exists())
                self.assertIn("input_sha256", stderr.getvalue())
                manifest["inputs"]["Ep121-h8-direct"]["input_sha256"] = (
                    h8_entry["data"]["input_sha256"])
                manifest_path.write_text(json.dumps(manifest))
                code = c.main(argv)
                self.assertEqual(code, 0)
                self.assertTrue(output.exists())

    def test_cli_invalid_input_returns_nonzero_without_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out.json"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = c.main([
                    "--archive", str(Path(folder) / "absent.zip"),
                    "--reference", str(Path(folder) / "absent-ref.json"),
                    "--fit", str(Path(folder) / "absent-fit.json"),
                    "--case", "Ep121-h8-direct="
                              + str(Path(folder) / "absent-case.json"),
                    "--output", str(output),
                ])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())
            self.assertIn("cannot read", stderr.getvalue())
        self.assert_invalid(c._parse_case_args, ["bad"])


if __name__ == "__main__":
    unittest.main()
