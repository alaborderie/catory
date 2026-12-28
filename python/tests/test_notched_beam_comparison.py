"""Synthetic tests for the notched-beam force-CMOD comparison."""

import copy
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE / "studies" / "notched_beam"))
from comparison import GRID_POINTS, compare  # noqa: E402


def make_record(points, *, role="calibration", specimen="Synthetic"):
    """Build a minimal extracted-style SI record from (cmod, force) pairs."""
    samples = []
    for index, (cmod, force) in enumerate(points):
        samples.append([force, 1e-6 * index, cmod, 1.0 + index])
    return {
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "archive_sha256": "0" * 64,
        "member": "zenodo.24785838/synthetic.txt",
        "specimen": specimen,
        "role": role,
        "self_weight_corrected": False,
        "geometry_m": {
            "length": 0.35,
            "height": 0.101,
            "span": 0.25,
            "thickness": 0.0502,
            "notch_width": 0.002,
            "notch_depth": 0.0507,
        },
        "nominal_dimensions": ["length", "notch_width"],
        "columns": [
            "force_N", "machine_travel_m", "cmod_m", "time_s"],
        "samples": samples,
    }


def make_history(points, *, extra=None):
    """Build a footprint-style history from (cmod, force) pairs."""
    history = []
    for index, (cmod, force) in enumerate(points):
        step = {
            "force_N": force,
            "cmod_m": cmod,
            "travel_m": 2e-6 * (index + 1),
        }
        if extra is not None:
            step.update(extra)
        history.append(step)
    return history


class LinearComparison(unittest.TestCase):
    def test_identical_linear_series_zero_error_and_metadata(self):
        record = make_record([(0.0, 0.0), (1.0, 10.0), (2.0, 20.0)])
        history = make_history(
            [(0.0, 0.0), (1.0, 10.0), (2.0, 20.0)],
            extra={"ignored_marker": "do-not-copy", "ignored_other": float("nan")})
        original_record = copy.deepcopy(record)
        original_history = copy.deepcopy(history)

        result = compare(record, history)

        self.assertEqual(record, original_record)
        self.assertEqual(history, original_history)
        json.dumps(result, allow_nan=False)
        self.assertNotIn("ignored_marker", json.dumps(result))
        self.assertEqual(result["specimen"], "Synthetic")
        self.assertEqual(result["role"], "calibration")
        self.assertEqual(result["role_category"], "calibration")
        self.assertIn("Calibration", result["role_note"])
        self.assertEqual(result["record_metadata"]["archive_sha256"], "0" * 64)
        self.assertEqual(
            result["record_metadata"]["columns"],
            ["force_N", "machine_travel_m", "cmod_m", "time_s"])
        self.assertEqual(result["units"]["force"], "N")
        self.assertEqual(result["units"]["cmod"], "m")
        self.assertEqual(result["units"]["residual"], "N")
        self.assertEqual(result["method"]["extrapolation"], False)
        self.assertFalse(result["method"]["sorting_applied"])
        self.assertFalse(result["method"]["smoothing_applied"])
        self.assertEqual(result["method"]["corrections_applied"], [])
        self.assertEqual(result["domain"]["cmod_m"]["minimum"], 0.0)
        self.assertEqual(result["domain"]["cmod_m"]["maximum"], 2.0)
        self.assertEqual(result["domain"]["cmod_m"]["width"], 2.0)
        self.assertEqual(result["grid"]["points"], GRID_POINTS)
        self.assertEqual(result["grid"]["evaluated_points"], GRID_POINTS)
        self.assertEqual(len(result["grid"]["cmod_m"]), GRID_POINTS)
        self.assertEqual(result["grid"]["cmod_m"][0], 0.0)
        self.assertEqual(result["grid"]["cmod_m"][-1], 2.0)
        self.assertEqual(result["grid"]["step_m"], 2.0 / (GRID_POINTS - 1))
        self.assertEqual(result["metrics"]["evaluated_points"], GRID_POINTS)
        self.assertEqual(result["metrics"]["bias_N"], 0.0)
        self.assertEqual(result["metrics"]["rms_N"], 0.0)
        self.assertEqual(
            result["metrics"]["maximum_absolute_residual_N"], 0.0)
        self.assertEqual(result["metrics"]["residual_definition"],
                         "simulated minus experimental")
        self.assertEqual(result["series"]["experimental"]["sample_count"], 3)
        self.assertEqual(result["series"]["simulated"]["sample_count"], 3)
        self.assertTrue(any("partial" in item
                            for item in result["limitations"]))
        self.assertTrue(any("fracture" in item
                            for item in result["limitations"]))
        for key in ("experimental", "simulated"):
            peak = result["peaks"][key]
            self.assertEqual(peak["force_N"], 20.0)
            self.assertEqual(peak["cmod_m"], 2.0)
            self.assertEqual(peak["index"], 2)
            self.assertEqual(peak["position"], "boundary")
            self.assertEqual(peak["boundary_end"], "end")
            self.assertEqual(peak["position_in_common_domain"],
                             "upper_boundary")

    def test_roles_distinguish_calibration_and_controls(self):
        for role, category in (
                ("calibration", "calibration"),
                ("same_size_check", "control"),
                ("size_transfer_check", "control")):
            with self.subTest(role=role):
                record = make_record(
                    [(0.0, 0.0), (1.0, 10.0)], role=role)
                result = compare(record, make_history(
                    [(0.0, 0.0), (1.0, 10.0)]))
                self.assertEqual(result["role"], role)
                self.assertEqual(result["role_category"], category)
                self.assertEqual(
                    result["record_metadata"]["role"], role)
                if category == "control":
                    self.assertIn("must not be used", result["role_note"])


class AscendingCrossing(unittest.TestCase):
    def test_first_crossing_uses_order_and_keeps_reversal(self):
        record = make_record([
            (0.0, 0.0), (0.6, 60.0), (0.4, 0.0), (1.0, 60.0)])
        history = make_history([(0.0, 0.0), (1.0, 50.0)])
        result = compare(record, history)

        self.assertEqual(
            result["series"]["experimental"]["cmod_decreases"], 1)
        self.assertEqual(
            result["series"]["experimental"]["cmod_flat_steps"], 0)
        self.assertEqual(result["series"]["simulated"]["cmod_decreases"], 0)
        self.assertEqual(result["domain"]["cmod_m"]["minimum"], 0.0)
        self.assertEqual(result["domain"]["cmod_m"]["maximum"], 1.0)
        grid = result["grid"]["cmod_m"]
        index_half = 50
        index_point_eight = 80
        self.assertAlmostEqual(grid[index_half], 0.5, delta=1e-15)
        self.assertAlmostEqual(grid[index_point_eight], 0.8, delta=1e-15)
        # At 0.5 the first crossing is on the initial 0 -> 0.6 branch.
        self.assertAlmostEqual(
            result["grid"]["force_experimental_N"][index_half],
            50.0, delta=1e-12)
        self.assertAlmostEqual(
            result["grid"]["force_simulated_N"][index_half],
            25.0, delta=1e-12)
        self.assertAlmostEqual(
            result["grid"]["residual_simulated_minus_experimental_N"][index_half],
            -25.0, delta=1e-12)
        # Above 0.6 the first crossing is on the later 0.4 -> 1.0 branch,
        # not on a sorted curve.
        self.assertAlmostEqual(
            result["grid"]["force_experimental_N"][index_point_eight],
            40.0, delta=1e-12)
        self.assertAlmostEqual(
            result["grid"]["force_simulated_N"][index_point_eight],
            40.0, delta=1e-12)
        self.assertAlmostEqual(
            result["grid"]["residual_simulated_minus_experimental_N"][index_point_eight],
            0.0, delta=1e-12)
        # The target 0.6 is itself the end of the first increasing segment,
        # so its first crossing is 60 N, not the later 20 N branch.
        index_point_six = 60
        self.assertAlmostEqual(grid[index_point_six], 0.6, delta=1e-15)
        self.assertAlmostEqual(
            result["grid"]["force_experimental_N"][index_point_six],
            60.0, delta=1e-12)

        expected_residuals = []
        for value in grid:
            experimental = (100.0 * value if value <= 0.6
                            else 100.0 * value - 40.0)
            simulated = 50.0 * value
            expected_residuals.append(simulated - experimental)
        expected_bias = math.fsum(expected_residuals) / GRID_POINTS
        expected_rms = math.sqrt(
            math.fsum(value * value for value in expected_residuals)
            / GRID_POINTS)
        self.assertAlmostEqual(
            result["metrics"]["bias_N"], expected_bias, delta=1e-12)
        self.assertAlmostEqual(
            result["metrics"]["rms_N"], expected_rms, delta=1e-12)
        self.assertTrue(result["metrics"]["bias_N"] < 0.0)


class DomainAndPeaks(unittest.TestCase):
    def test_common_domain_restriction_and_peak_positions(self):
        record = make_record([
            (0.0, 0.0), (0.5, 10.0), (1.0, 20.0),
            (1.5, 15.0), (2.0, 30.0)])
        history = make_history([
            (0.5, 5.0), (1.0, 12.0), (0.8, 8.0), (1.5, 10.0)])
        result = compare(record, history)

        self.assertEqual(result["domain"]["cmod_m"]["minimum"], 0.5)
        self.assertEqual(result["domain"]["cmod_m"]["maximum"], 1.5)
        self.assertEqual(result["domain"]["cmod_m"]["width"], 1.0)
        self.assertEqual(result["grid"]["cmod_m"][0], 0.5)
        self.assertEqual(result["grid"]["cmod_m"][-1], 1.5)
        self.assertTrue(all(
            0.5 <= value <= 1.5 for value in result["grid"]["cmod_m"]))
        self.assertEqual(result["series_coverage_cmod_m"]["experimental"],
                         [[0.0, 2.0]])
        self.assertEqual(result["series_coverage_cmod_m"]["simulated"],
                         [[0.5, 1.5]])
        self.assertEqual(result["series_coverage_cmod_m"]["common"],
                         [[0.5, 1.5]])
        # Experimental peak lies beyond the simulated partial range.
        experimental_peak = result["peaks"]["experimental"]
        self.assertEqual(experimental_peak["force_N"], 30.0)
        self.assertEqual(experimental_peak["cmod_m"], 2.0)
        self.assertEqual(experimental_peak["position"], "boundary")
        self.assertEqual(experimental_peak["boundary_end"], "end")
        self.assertEqual(experimental_peak["position_in_common_domain"],
                         "outside_above")
        # Simulated peak is interior to both its series and the domain.
        simulated_peak = result["peaks"]["simulated"]
        self.assertEqual(simulated_peak["force_N"], 12.0)
        self.assertEqual(simulated_peak["cmod_m"], 1.0)
        self.assertEqual(simulated_peak["index"], 1)
        self.assertIsNone(simulated_peak["boundary_end"])
        self.assertEqual(simulated_peak["position"], "interior")
        self.assertEqual(simulated_peak["position_in_common_domain"],
                         "interior")
        self.assertEqual(
            result["grid"]["force_experimental_N"][50],
            20.0)
        self.assertEqual(
            result["grid"]["force_simulated_N"][50],
            12.0)

    def test_peak_start_boundary_and_tie_rule(self):
        record = make_record([
            (0.0, 10.0), (1.0, 5.0), (2.0, 1.0)])
        history = make_history([
            (0.0, 10.0), (1.0, 10.0), (2.0, 1.0)])
        result = compare(record, history)

        peak = result["peaks"]["experimental"]
        self.assertEqual(peak["index"], 0)
        self.assertEqual(peak["position"], "boundary")
        self.assertEqual(peak["boundary_end"], "start")
        self.assertEqual(peak["position_in_common_domain"],
                         "lower_boundary")
        # Equal maxima keep the first acquisition-order occurrence.
        simulated = result["peaks"]["simulated"]
        self.assertEqual(simulated["index"], 0)
        self.assertEqual(simulated["force_N"], 10.0)
        self.assertEqual(simulated["position"], "boundary")
        self.assertEqual(simulated["boundary_end"], "start")

    def test_noncontiguous_and_empty_domains_are_rejected(self):
        record = make_record([
            (1.0, 0.0), (2.0, 1.0), (0.1, 2.0), (0.2, 3.0)])
        history = make_history([(0.0, 0.0), (3.0, 3.0)])
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            compare(record, history)

        disjoint_record = make_record([(0.0, 0.0), (1.0, 1.0)])
        disjoint_history = make_history([(2.0, 0.0), (3.0, 1.0)])
        with self.assertRaisesRegex(ValueError, "no common"):
            compare(disjoint_record, disjoint_history)

        single_record = make_record([(0.0, 0.0), (1.0, 1.0)])
        single_history = make_history([(1.0, 0.0), (2.0, 1.0)])
        with self.assertRaisesRegex(ValueError, "empty or degenerate"):
            compare(single_record, single_history)

        decreasing_record = make_record([(1.0, 0.0), (0.5, 1.0)])
        with self.assertRaisesRegex(ValueError, "no strictly increasing"):
            compare(decreasing_record, make_history(
                [(0.0, 0.0), (1.0, 1.0)]))


class InputValidation(unittest.TestCase):
    def setUp(self):
        self.record = make_record([(0.0, 0.0), (1.0, 10.0)])
        self.history = make_history([(0.0, 0.0), (1.0, 10.0)])

    def test_invalid_records_are_rejected(self):
        cases = []
        cases.append(("not dict", []))
        for field in ("source", "archive_sha256", "member", "specimen",
                      "role", "self_weight_corrected", "geometry_m",
                      "nominal_dimensions", "columns", "samples"):
            broken = copy.deepcopy(self.record)
            del broken[field]
            cases.append((f"missing {field}", broken))
        for field in ("source", "archive_sha256", "member", "specimen"):
            broken = copy.deepcopy(self.record)
            broken[field] = ""
            cases.append((f"empty {field}", broken))
        broken = copy.deepcopy(self.record)
        broken["role"] = "unknown"
        cases.append(("bad role", broken))
        broken = copy.deepcopy(self.record)
        broken["self_weight_corrected"] = True
        cases.append(("corrected self weight", broken))
        broken = copy.deepcopy(self.record)
        broken["self_weight_corrected"] = 0
        cases.append(("non-bool flag", broken))
        broken = copy.deepcopy(self.record)
        broken["geometry_m"] = []
        cases.append(("geometry not dict", broken))
        for field in ("length", "height", "span", "thickness",
                      "notch_width", "notch_depth"):
            broken = copy.deepcopy(self.record)
            del broken["geometry_m"][field]
            cases.append((f"geometry missing {field}", broken))
        broken = copy.deepcopy(self.record)
        broken["geometry_m"]["length"] = 0.0
        cases.append(("nonpositive geometry", broken))
        broken = copy.deepcopy(self.record)
        broken["geometry_m"]["length"] = True
        cases.append(("bool geometry", broken))
        broken = copy.deepcopy(self.record)
        broken["geometry_m"]["length"] = math.inf
        cases.append(("infinite geometry", broken))
        broken = copy.deepcopy(self.record)
        broken["nominal_dimensions"] = ["length", 3]
        cases.append(("bad nominal dimensions", broken))
        broken = copy.deepcopy(self.record)
        broken["columns"] = ["force_N", "cmod_m", "machine_travel_m", "time_s"]
        cases.append(("wrong column order", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"] = []
        cases.append(("empty samples", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"] = [[0.0, 0.0, 0.0, 1.0]]
        cases.append(("single sample", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][0] = [0.0, 0.0, 0.0]
        cases.append(("short row", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][0][0] = 10 ** 1000
        cases.append(("huge integer force", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][0][0] = True
        cases.append(("bool force", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][0][0] = "0"
        cases.append(("string force", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][1][2] = math.nan
        cases.append(("nan cmod", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][1][3] = math.inf
        cases.append(("infinite time", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][1][3] = 1.0
        cases.append(("duplicate time", broken))
        broken = copy.deepcopy(self.record)
        broken["samples"][1][3] = 0.5
        cases.append(("decreasing time", broken))

        for name, record in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                compare(record, self.history)

    def test_invalid_histories_are_rejected(self):
        cases = []
        cases.append(("not list", {"force_N": 0.0}))
        cases.append(("empty", []))
        cases.append(("single point", self.history[:1]))
        broken = copy.deepcopy(self.history)
        broken[0] = []
        cases.append(("step not dict", broken))
        for field in ("force_N", "cmod_m", "travel_m"):
            broken = copy.deepcopy(self.history)
            del broken[0][field]
            cases.append((f"missing {field}", broken))
        broken = copy.deepcopy(self.history)
        broken[0]["force_N"] = True
        cases.append(("bool force", broken))
        broken = copy.deepcopy(self.history)
        broken[0]["cmod_m"] = math.nan
        cases.append(("nan cmod", broken))
        broken = copy.deepcopy(self.history)
        broken[0]["travel_m"] = math.inf
        cases.append(("infinite travel", broken))
        broken = copy.deepcopy(self.history)
        broken[0]["travel_m"] = "0"
        cases.append(("string travel", broken))

        for name, history in cases:
            with self.subTest(case=name), self.assertRaises(ValueError):
                compare(self.record, history)

    def test_history_extra_fields_are_ignored_not_serialized(self):
        history = make_history(
            [(0.0, 0.0), (1.0, 10.0)],
            extra={"private_value": float("nan"), "private_marker": object()})
        result = compare(self.record, history)
        text = json.dumps(result, allow_nan=False)
        self.assertNotIn("private_marker", text)
        self.assertNotIn("private_value", text)


if __name__ == "__main__":
    unittest.main()
