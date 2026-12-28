"""Synthetic tests and mutation checks for the Ep121 step-refinement study."""

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import step_refinement as study  # noqa: E402


def synthetic_case():
    gc, ell = study.GC, study.ELL
    thickness = study.EXPECTED_GEOMETRY["thickness"]
    rows = []
    work = previous_travel = previous_force = 0.0
    for i, fraction in enumerate(study.BASE_FRACTIONS, start=1):
        travel = study.TRAVEL_M * fraction
        if i <= 17:
            force = 10.0 + 0.5 * i
        elif i == 18:
            force = 20.0
        elif i == 19:
            force = 12.0
        else:
            force = 10.0
        damage_value = 0.01 * i
        # One unit right triangle, thickness T, uniform damage d:
        # fracture energy = T * gc * d^2 / (4 * ell).
        fracture = thickness * gc * damage_value ** 2 / (4.0 * ell)
        elastic = 0.5 * force * travel
        work += (travel - previous_travel) * (force + previous_force) / 2.0
        rows.append({
            "travel_m": travel, "force_N": force, "cmod_m": 1.1 * travel,
            "elastic_J": elastic, "fracture_J": fracture,
            "work_trapezoid_J": work, "work_gap_J": work - elastic - fracture,
            "force_imbalance_N": 0.0, "mechanical_residual": 1e-12,
            "damage_residual": 1e-11, "tensile_pad_N": 0.0,
            "damage": [damage_value] * 3,
        })
        previous_travel, previous_force = travel, force
    return {
        "specimen": "Ep121", "method": "direct", "spectral": True,
        "h_m": study.H_M, "requested_width_m": study.WIDTH_M,
        "bilateral_loading": False, "driven_nodes": study.EXPECTED_DRIVEN_NODES,
        "driven_span_m": study.EXPECTED_DRIVEN_SPAN_M,
        "platen_nodes": list(study.EXPECTED_PLATEN_NODES),
        "at2": [gc, ell, study.ETA],
        "geometry_m": dict(study.EXPECTED_GEOMETRY),
        "points": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "cells": [[0, 1, 2]],
        "history": rows,
    }


class StepRefinementTest(unittest.TestCase):
    def setUp(self):
        case = synthetic_case()
        self.synthetic_digest = {
            "points": study._mesh_sha256(case["points"]),
            "cells": study._mesh_sha256(case["cells"]),
        }
        self.mesh_patch = patch.dict(
            study.EXPECTED_MESH_SHA256, self.synthetic_digest)
        self.mesh_patch.start()

    def tearDown(self):
        self.mesh_patch.stop()

    def test_summary_and_measurements(self):
        case = synthetic_case()
        summary = study.summarize(case)
        self.assertEqual(summary["n_steps"], 20)
        self.assertEqual(summary["peak"]["sample"], 18)
        self.assertEqual(summary["peak"]["fraction"], 0.9)
        self.assertEqual(summary["peak"]["force_N"], 20.0)
        expected_gap = case["history"][-1]["work_gap_J"]
        self.assertAlmostEqual(summary["final"]["work_gap_J"], expected_gap)
        self.assertAlmostEqual(
            summary["final"]["gap_rel_stored"],
            expected_gap / (case["history"][-1]["elastic_J"]
                            + case["history"][-1]["fracture_J"]))
        self.assertAlmostEqual(
            summary["energy"]["max_fracture_recomputation_discrepancy_J"],
            0.0, delta=1e-14)
        self.assertAlmostEqual(
            summary["energy"]["max_work_trapezoid_discrepancy_J"], 0.0)
        self.assertAlmostEqual(
            summary["energy"]["max_signed_gap_recomputation_discrepancy_J"],
            0.0, delta=1e-15)
        self.assertAlmostEqual(
            summary["energy"]["max_elastic_half_force_travel_discrepancy_J"], 0.0)
        self.assertTrue(summary["irreversibility"]["damage_non_decreasing"])
        self.assertEqual(summary["residuals"]["max_mechanical_residual"], 1e-12)
        self.assertEqual(summary["jump"]["before_fraction"], 0.9)
        self.assertEqual(summary["jump"]["after_fraction"], 0.95)
        self.assertEqual(summary["jump"]["drop_N"], 8.0)
        self.assertEqual(summary["force_drops"][0]["drop_N"], 8.0)
        self.assertEqual(summary["force_drops"][1]["drop_N"], 2.0)
        self.assertIn("0.5", summary["checkpoints"])
        self.assertIn("1", summary["checkpoints"])
        self.assertIn("gap_relative_denominator", summary["energy"])

    def test_detects_irreversibility_violation(self):
        case = synthetic_case()
        case["history"][19]["damage"] = [0.05, 0.05, 0.05]
        summary = study.summarize(case)
        self.assertFalse(summary["irreversibility"]["damage_non_decreasing"])
        self.assertEqual(summary["irreversibility"]["damage_decrease_count"], 3)
        self.assertAlmostEqual(
            summary["irreversibility"]["max_damage_decrease"], 0.14)

    def test_comparison_reports_differences_and_intervals(self):
        baseline = synthetic_case()
        changed = copy.deepcopy(baseline)
        last = changed["history"][-1]
        previous = changed["history"][-2]
        last["force_N"] = 9.0
        last["cmod_m"] += 1e-6
        last["elastic_J"] = 0.5 * last["force_N"] * last["travel_m"]
        last["work_trapezoid_J"] = (
            previous["work_trapezoid_J"]
            + (last["travel_m"] - previous["travel_m"])
            * (last["force_N"] + previous["force_N"]) / 2.0)
        last["work_gap_J"] = (last["work_trapezoid_J"] - last["elastic_J"]
                              - last["fracture_J"])
        report = study.build_report({"baseline": baseline, "changed": changed})
        comparison = report["comparisons_vs_baseline"]["changed"]
        self.assertEqual(comparison["final"]["force_difference_N"], -1.0)
        self.assertAlmostEqual(comparison["final"]["cmod_difference_m"], 1e-6)
        self.assertEqual(comparison["common_fractions"]["1"]["force_N"], -1.0)
        intervals = comparison["common_intervals"]
        self.assertIn("up_to_0_95", intervals)
        self.assertIn("after_main_jump", intervals)
        self.assertIn("interval_0_95_to_1_00", intervals)
        self.assertEqual(
            intervals["up_to_0_95"]["gap_difference_case_minus_baseline_J"], 0.0)
        self.assertAlmostEqual(
            intervals["after_main_jump"]["baseline"]["fraction"], 0.95)
        self.assertAlmostEqual(
            intervals["after_main_jump"]["case"]["fraction"], 0.95)
        share = intervals["interval_0_95_to_1_00"]["share_of_final_gap_difference"]
        self.assertIsNotNone(share)
        self.assertGreater(share, 0.0)
        self.assertLessEqual(share, 1.0)

    def test_rejects_protocol_changes(self):
        mutations = [
            ("method", "pcg"),
            ("specimen", "Ep134"),
            ("spectral", False),
            ("bilateral_loading", True),
            ("h_m", 0.02),
            ("requested_width_m", 0.04),
            ("at2", [study.GC, 0.02, study.ETA]),
            ("driven_nodes", 5),
            ("driven_span_m", 0.015),
            ("platen_nodes", study.EXPECTED_PLATEN_NODES[:-1]),
        ]
        for field, value in mutations:
            with self.subTest(field=field):
                case = synthetic_case()
                case[field] = value
                with self.assertRaises(ValueError):
                    study.validate_case(case)

    def test_rejects_geometry_and_mesh_changes(self):
        geometry = synthetic_case()
        geometry["geometry_m"]["thickness"] *= 2.0
        with self.assertRaises(ValueError):
            study.validate_case(geometry)
        points = synthetic_case()
        points["points"][0][0] += 0.001
        with self.assertRaises(ValueError):
            study.validate_case(points)
        cells = synthetic_case()
        cells["cells"][0] = [0, 2, 1]
        with self.assertRaises(ValueError):
            study.validate_case(cells)

    def test_rejects_history_grid_and_balance_mutations(self):
        doubled = synthetic_case()
        for row in doubled["history"]:
            row["travel_m"] *= 2.0
        with self.assertRaises(ValueError):
            study.validate_case(doubled)

        truncated = synthetic_case()
        truncated["history"] = truncated["history"][:19]
        with self.assertRaises(ValueError):
            study.validate_case(truncated)

        falsified_gap = synthetic_case()
        falsified_gap["history"][19]["work_gap_J"] += 1e-6
        with self.assertRaises(ValueError):
            study.validate_case(falsified_gap)

        falsified_work = synthetic_case()
        falsified_work["history"][10]["work_trapezoid_J"] += 1e-6
        falsified_work["history"][10]["work_gap_J"] += 1e-6
        with self.assertRaises(ValueError):
            study.validate_case(falsified_work)

        shifted_fraction = synthetic_case()
        shifted_fraction["history"][10]["travel_m"] *= 1.0001
        with self.assertRaises(ValueError):
            study.validate_case(shifted_fraction)

        bad_residual = synthetic_case()
        bad_residual["history"][0]["mechanical_residual"] = 2e-10
        with self.assertRaises(ValueError):
            study.validate_case(bad_residual)

    def test_rejects_named_grid_mismatch_and_report_inputs(self):
        baseline = synthetic_case()
        wrong_grid = copy.deepcopy(baseline)
        with self.assertRaises(ValueError):
            study.build_report({"baseline": baseline,
                                "refined-0.01": wrong_grid})
        bad_mesh = copy.deepcopy(baseline)
        bad_mesh["points"][0][1] += 1.0
        with self.assertRaises(ValueError):
            study.build_report({"baseline": baseline, "refined-0.01": bad_mesh})

    def test_command_contains_frozen_parameters_and_extras(self):
        command = study._run_command(
            Path("archive.zip"), Path("plane"), Path("out.json"),
            Path("cmp.json"), steps=20, extra=study.REFINED_EXTRA, timeout=1500)
        joined = " ".join(command)
        self.assertIn("--specimen Ep121 --unilateral --align-pad", joined)
        self.assertIn(repr(study.GC), command)
        self.assertIn(repr(study.TRAVEL_M), command)
        self.assertIn("--extra-fractions", command)
        self.assertIn("0.99", command)
        self.assertNotIn("0.95 0.96", joined)

    def test_summarize_writes_aggregate_json(self):
        case = synthetic_case()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "base.json"
            path.write_text(json.dumps(case), encoding="utf-8")
            output = root / "report.json"
            study.summarize_main(types.SimpleNamespace(
                case=[f"baseline={path}"], output=output))
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(report["simulated_aggregates_only"])
            self.assertEqual(report["protocol"]["specimen"], "Ep121")
            self.assertNotIn("points", report["cases"]["baseline"])
            self.assertNotIn("history", report["cases"]["baseline"])


if __name__ == "__main__":
    unittest.main()
