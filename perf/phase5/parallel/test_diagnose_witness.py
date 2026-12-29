#!/usr/bin/env python3
"""Lightweight tests for the read-only witness diagnostic.

No solver, binary, build, lock, GPU, network or temporary file is used.  The
tests only read the archived JSON reports and exercise the fixed-input
source-level arithmetic model.
"""

from __future__ import annotations

import json
import sys
import unittest
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnose_witness as diag  # noqa: E402

NY512 = HERE / "results" / "ny512-parallel-traced.json"
NY256 = HERE / "results" / "ny256-parallel-traced.json"
NY128 = HERE / "results" / "ny128-parallel-traced.json"
NY128_REGRESSION = HERE / "results" / "ny128-regression-512-cap.json"


class ArchivedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ny512 = diag.analyze_report(NY512)
        cls.ny256 = diag.analyze_report(NY256)
        cls.ny128 = diag.analyze_report(NY128)
        cls.ny128_regression = diag.analyze_report(NY128_REGRESSION)

    def test_ny512_recomputes_left_bottom_and_all_thresholds_from_raw(self):
        report = self.ny512
        self.assertEqual(report["status"], "partial_failed")
        self.assertFalse(report["passed"])
        self.assertEqual(report["failures"], [
            "t2 comparison to reference failed: ['witness_gap_tight']"
        ])
        self.assertEqual(set(report["configs"]), {"t1", "t2"})
        reference = report["reference"]
        self.assertTrue(reference["raw_available"])
        self.assertTrue(reference["raw_stdout_sha256_matches"])
        self.assertTrue(reference["raw_quantities_match"])
        self.assertTrue(reference["analytic"]["stored_matches"])

        t1 = report["configs"]["t1"]
        self.assertTrue(t1["raw_available"])
        self.assertTrue(t1["raw_stdout_sha256_matches"])
        self.assertTrue(t1["raw_quantities_match"])
        self.assertTrue(t1["raw_quantities_equal_reference"])
        self.assertFalse(t1["raw_stdout_equal_reference"])
        self.assertTrue(t1["stored_matches_recomputed"]["exact_equal_all"])
        self.assertTrue(t1["comparison"]["passed"])
        self.assertEqual(
            set(t1["comparison"]["witness_gaps"].values()), {0.0}
        )

        t2 = report["configs"]["t2"]
        self.assertTrue(t2["raw_available"])
        self.assertTrue(t2["raw_stdout_sha256_matches"])
        self.assertTrue(t2["raw_quantities_match"])
        self.assertFalse(t2["raw_quantities_equal_reference"])
        self.assertTrue(t2["stored_matches_recomputed"]["exact_equal_all"])
        comparison = t2["comparison"]
        self.assertEqual(
            comparison["witness_gaps"],
            {
                "left_mid": 0.0,
                "right_mid": 1.6204560375919193e-12,
                "left_bottom": 6.222970342401232e-10,
                "right_top": 1.9496949594254266e-12,
                "center": 4.048681816192543e-12,
            },
        )
        self.assertEqual(
            comparison["failures"], ["witness_gap_tight"]
        )
        self.assertFalse(comparison["checks"]["witness_gap_tight"])
        for key, value in comparison["checks"].items():
            if key != "witness_gap_tight":
                self.assertTrue(value, key)

        left = comparison["witness_details"]["left_bottom"]
        self.assertEqual(left["threshold"], 1e-10)
        self.assertFalse(left["within_threshold"])
        self.assertAlmostEqual(left["threshold_ratio"], 6.222970342401232,
                               places=12)
        self.assertEqual(left["abs_delta_max"], 2.2215343171809454e-14)
        self.assertEqual(left["denominator_reference"],
                         3.5698937885725662e-05)
        self.assertEqual(left["delta_ux"], -9.153816967469198e-15)
        self.assertEqual(left["delta_uy"], 2.2215343171809454e-14)
        # The left_bottom denominator is the smaller bending displacement;
        # right_mid/right_top denominators are >50x larger.
        self.assertLess(
            left["denominator_reference"],
            comparison["witness_details"]["right_mid"][
                "denominator_reference"] / 50.0,
        )
        self.assertTrue(
            comparison["witness_details"]["left_mid"]["within_threshold"]
        )
        self.assertEqual(
            comparison["witness_details"]["left_mid"]["denominator_reference"],
            1e-30,
        )

        self.assertEqual(comparison["reaction_max_over_traction"],
                         4.691485989605226e-11)
        self.assertEqual(comparison["strain_energy_relative_gap"],
                         1.961234608808387e-11)
        self.assertEqual(comparison["external_work_relative_gap"],
                         9.801696567677546e-12)
        self.assertEqual(comparison["balance_max_scaled"],
                         4.28985913458746e-15)
        self.assertEqual(comparison["true_residual_abs_gap"],
                         2.962011890610075e-14)
        self.assertTrue(t2["analytic"]["stored_matches"])
        self.assertEqual(t2["analytic"]["max_relative_gap"],
                         0.0004297398217109519)

    def test_ny512_first_observable_divergence_is_end_of_pass_1(self):
        t1 = self.ny512["configs"]["t1"]
        t2 = self.ny512["configs"]["t2"]
        self.assertIsNone(t1["pass_divergence"])
        self.assertEqual(t1["iterations_delta"], 0)
        divergence = t2["pass_divergence"]
        self.assertIsNotNone(divergence)
        self.assertEqual(divergence["pass_index"], 1)
        self.assertEqual(t2["iterations_delta"], -15)
        fields = divergence["fields"]
        self.assertEqual(
            set(fields),
            {
                "pass_iterations",
                "total_iterations",
                "reported_relative_residual",
                "true_relative_residual",
                "best_true_relative_residual",
            },
        )
        self.assertEqual(fields["pass_iterations"]["delta"], -15)
        self.assertEqual(
            fields["reported_relative_residual"]["reference"],
            4.9773903264328205e-11,
        )
        self.assertEqual(
            fields["reported_relative_residual"]["config"],
            4.99029250646604e-11,
        )
        self.assertEqual(
            fields["true_relative_residual"]["reference"],
            4.6291790774841803e-10,
        )
        self.assertEqual(
            fields["true_relative_residual"]["config"],
            4.646931311517858e-10,
        )

    def test_ny128_and_ny256_archives_and_raw_availability(self):
        # ny=128 regression carries raw stdout and reproduces the stored gaps.
        regression = self.ny128_regression
        self.assertEqual(regression["status"], "completed")
        self.assertTrue(regression["passed"])
        self.assertTrue(regression["reference"]["raw_available"])
        for name in ("t1", "t2", "t4", "t8", "t16"):
            entry = regression["configs"][name]
            self.assertTrue(entry["raw_available"], name)
            self.assertTrue(entry["raw_stdout_sha256_matches"], name)
            self.assertTrue(entry["raw_quantities_match"], name)
            self.assertTrue(
                entry["stored_matches_recomputed"]["exact_equal_all"], name
            )
        regression_t2 = regression["configs"]["t2"]["comparison"]
        self.assertEqual(regression_t2["witness_worst_relative_gap"],
                         3.90281903023278e-11)
        self.assertEqual(
            regression_t2["witness_gaps"]["left_bottom"],
            3.90281903023278e-11,
        )
        self.assertTrue(regression_t2["passed"])

        # Original ny=128 archive has no raw stdout but stores per-witness
        # gaps and matches the regression numbers.
        old_ny128 = self.ny128
        self.assertTrue(old_ny128["passed"])
        self.assertFalse(old_ny128["reference"]["raw_available"])
        old_t2 = old_ny128["configs"]["t2"]
        self.assertFalse(old_t2["raw_available"])
        self.assertFalse(old_t2["recomputed_from_raw"])
        self.assertIsNone(old_t2["comparison"])
        self.assertEqual(old_t2["stored_comparison"]["witness_gaps"],
                         regression_t2["witness_gaps"])
        self.assertTrue(old_t2["stored_comparison"]["passed"])
        self.assertEqual(old_t2["iterations_delta"], 0)
        self.assertEqual(old_t2["pass_divergence"]["pass_index"], 1)
        self.assertEqual(
            set(old_t2["pass_divergence"]["fields"]),
            {
                "reported_relative_residual",
                "true_relative_residual",
                "best_true_relative_residual",
            },
        )

        # ny=256 archive stores aggregates/per-witness derived gaps only.
        ny256 = self.ny256
        self.assertTrue(ny256["passed"])
        self.assertFalse(ny256["reference"]["raw_available"])
        for name in ("t1", "t2", "t4", "t8", "t16"):
            entry = ny256["configs"][name]
            self.assertFalse(entry["raw_available"], name)
            self.assertFalse(entry["recomputed_from_raw"], name)
            self.assertIsNone(entry["comparison"], name)
        ny256_t2 = ny256["configs"]["t2"]
        self.assertEqual(ny256_t2["iterations_delta"], -1)
        self.assertEqual(ny256_t2["stored_comparison"]["witness_worst_relative_gap"],
                         6.485401297152331e-11)
        self.assertEqual(
            ny256_t2["stored_comparison"]["witness_gaps"]["left_bottom"],
            6.485401297152331e-11,
        )
        self.assertTrue(ny256_t2["stored_comparison"]["passed"])
        self.assertEqual(ny256_t2["pass_divergence"]["pass_index"], 1)
        self.assertEqual(
            ny256_t2["pass_divergence"]["fields"]["pass_iterations"]["delta"],
            -1,
        )

    def test_text_and_json_outputs_only_relative_paths(self):
        reports = [
            (self.ny512, "ny512-parallel-traced.json"),
            (self.ny256, "ny256-parallel-traced.json"),
            (self.ny128, "ny128-parallel-traced.json"),
            (self.ny128_regression, "ny128-regression-512-cap.json"),
        ]
        for report, filename in reports:
            self.assertEqual(report["path"], f"results/{filename}")
            self.assertFalse(Path(report["path"]).is_absolute())
        text = "\n".join(
            "\n".join(diag.format_report(report)) for report, _ in reports
        )
        payload = json.dumps({"reports": [report for report, _ in reports]})
        self.assertNotIn(str(HERE), text)
        self.assertNotIn(str(HERE), payload)
        self.assertNotIn("/home/", text)
        self.assertNotIn("/home/", payload)
        self.assertIn("REPORT results/ny512-parallel-traced.json", text)

    def test_formatters_and_malformed_raw_stdout_rejected(self):
        report_text = "\n".join(diag.format_report(self.ny512))
        self.assertIn("left_bottom", report_text)
        self.assertIn("6.2229703424e-10", report_text)
        self.assertIn("first archived pass divergence: pass 1", report_text)
        raw = json.loads(NY512.read_text())["reference"]["raw_stdout"]
        lines = raw.splitlines()
        with self.assertRaises(ValueError):
            diag.parse_raw_stdout("\n".join(lines[:-1]))
        with self.assertRaises(ValueError):
            diag.parse_raw_stdout(
                "\n".join(lines[:-1] + [lines[-1].replace("ux_m -1", "ux_m nan")])
            )
        parsed = diag.parse_raw_stdout(raw)
        self.assertEqual(parsed["iterations"], 12527)
        self.assertEqual(parsed["witnesses"]["left_bottom"]["node"], 0)


class MiniReductionDiscriminant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reductions = diag.reduction_experiment()

    def test_dot_and_weighted_differ_exactly_and_match_high_precision(self):
        for name in ("dot", "weighted"):
            case = self.reductions[name]
            self.assertEqual(case["n"], 8192)
            self.assertEqual(case["block_size"], 4096)
            self.assertEqual(case["sequential"], float(2 ** 53))
            self.assertEqual(case["fixed_block"], float(2 ** 53 + 4))
            self.assertTrue(case["differs"])
            self.assertEqual(case["absolute_difference"], 4.0)
            self.assertEqual(case["exact_fraction_integer"],
                             str(2 ** 53 + 4))
            self.assertEqual(case["exact_decimal"], str(2 ** 53 + 4))
            self.assertEqual(case["fixed_block_relative_error"], 0.0)
            self.assertGreater(case["sequential_relative_error"], 0.0)
            self.assertTrue(case["task_independent"])

    def test_norm_discriminant_against_high_precision_reference(self):
        case = self.reductions["norm"]
        self.assertEqual(case["n"], 8192)
        self.assertEqual(case["sequential"], 64.0)
        self.assertNotEqual(case["fixed_block"], case["sequential"])
        self.assertTrue(case["differs"])
        exact = Decimal(case["exact_decimal"])
        seq_error = abs(Decimal.from_float(case["sequential"]) - exact)
        block_error = abs(Decimal.from_float(case["fixed_block"]) - exact)
        self.assertGreater(seq_error, 0)
        self.assertLess(block_error, seq_error)
        self.assertLess(case["fixed_block_relative_error"],
                        case["sequential_relative_error"])
        self.assertTrue(case["task_independent"])
        self.assertEqual(
            set(case["task_invariance"].values()), {case["fixed_block"]}
        )

    def test_partial_last_block_and_planned_tasks(self):
        partial = self.reductions["dot_partial_block"]
        self.assertEqual(partial["n"], 4103)
        self.assertEqual(partial["blocks"], 2)
        self.assertEqual(partial["sequential"], float(2 ** 53))
        self.assertEqual(partial["fixed_block"], float(2 ** 53 + 4))
        self.assertTrue(partial["differs"])
        self.assertEqual(Decimal(partial["exact_decimal"]),
                         Decimal("9007199254740995.5"))
        for name in ("dot", "weighted", "norm"):
            invariance = self.reductions[name]["task_invariance"]
            self.assertEqual(set(invariance), {"1", "2", "4", "8", "16"})
            self.assertEqual(len(set(invariance.values())), 1)
        self.assertTrue(self.reductions["all_discriminate"])


class KernelPartitionAndSeparation(unittest.TestCase):
    def test_row_partitioned_kernel_is_bitwise_identical_on_fixed_input(self):
        kernel = diag.kernel_experiment()
        self.assertEqual(kernel["ny"], 4)
        self.assertEqual(kernel["dofs"], 90)
        self.assertTrue(kernel["all_bitwise_equal"])
        self.assertTrue(kernel["failed_fixed_rows_zero"])
        for tasks in ("2", "3", "4", "8", "16"):
            comparison = kernel["comparisons"][tasks]
            self.assertTrue(comparison["bitwise_equal"], tasks)
            self.assertEqual(comparison["max_abs_difference"], 0.0, tasks)

    def test_mini_experiment_separates_reduction_and_kernels_with_limits(self):
        experiment = diag.mini_experiment()
        self.assertTrue(
            experiment["separation"]["reduction_order_differs_on_fixed_input"]
        )
        self.assertFalse(
            experiment["separation"]["kernel_partition_differs_on_fixed_input"]
        )
        self.assertTrue(experiment["reductions"]["all_discriminate"])
        self.assertTrue(experiment["kernel_partition"]["all_bitwise_equal"])
        description = experiment["description"]
        self.assertIn("not a solver replay", description)
        self.assertIn("binary64", description)
        self.assertIn("FMA", description)
        self.assertIn("compiler reassociation", description)
        formatted = "\n".join(diag.format_mini(experiment))
        self.assertIn("separation: reduction_differs=True kernel_differs=False",
                      formatted)


if __name__ == "__main__":
    unittest.main()
