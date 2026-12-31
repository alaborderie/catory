"""Offline tests for the compact (24, 32) recovery result checker."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_result_24_32",
                                              HERE / "check_result_24_32.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
RESULT_PATH = HERE / "RESULT_24_32.json"


class Result2432Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = RESULT_PATH.read_text(encoding="utf-8")
        cls.result = json.loads(cls.raw)

    def mutated(self, mutate):
        data = copy.deepcopy(self.result)
        mutate(data)
        return data

    def test_committed_result_is_valid_and_compact(self):
        summary = checker.validate(self.result)
        self.assertEqual(summary["steps"], 32)
        self.assertLess(len(self.raw.encode("utf-8")), 64 * 1024)
        for row in self.result["steps"]:
            self.assertEqual(set(row), set(checker._STEP_KEYS))
            self.assertFalse(any(isinstance(v, list) for v in row.values()))
        self.assertEqual(summary["identity_max_abs_K"], 0.0)
        self.assertLessEqual(summary["max_cosine_gap"], 1e-11)
        for key, value in summary["maxima"].items():
            self.assertLessEqual(value, 1e-8, key)
        self.assertGreaterEqual(summary["orders"]["time.rel_l2"], 0.85)
        self.assertLessEqual(summary["orders"]["time.rel_l2"], 1.15)
        self.assertTrue(summary["stdout_byte_identical_all"])
        self.assertLessEqual(summary["max_thread_temperature_diff_K"], 1e-10)

    def test_rejects_altered_thresholds(self):
        def loosen(data):
            data["thresholds"]["true_residual_rel"] = 1e-7
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(loosen))

    def test_rejects_step_over_physical_thresholds(self):
        for key in checker.PHYSICS:
            with self.subTest(key=key):
                def overflow(data, key=key):
                    data["steps"][0][key] = 2e-8
                    data["acceptance"]["maxima"][key] = 2e-8
                with self.assertRaises(ValueError):
                    checker.validate(self.mutated(overflow))

    def test_rejects_identity_and_cosine_violations(self):
        def identity(data):
            data["steps"][4]["identity_max_abs_K"] = 2e-12
            data["acceptance"]["identity_max_abs_K"] = 2e-12
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(identity))

        def cosine(data):
            data["steps"][4]["cos_space_time"] += 2e-11
            data["acceptance"]["max_cosine_gap"] = 0.0
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(cosine))

    def test_rejects_missing_steps_or_noncontiguous_history(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(lambda d: d["steps"].pop()))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["steps"][3].update(step=99)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["steps"][3].update(time_s=99.0)))

    def test_rejects_inconsistent_acceptance_summary(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["acceptance"].update(steps_verified=31)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["acceptance"]["maxima"].update(true_residual_rel=0.0)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["acceptance"].update(all_passed=False)))

    def test_rejects_bad_provenance_or_partial_archive_status(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["provenance"]["gates"].update(lock=False)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["provenance"].update(binary_sha256="0" * 64)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["historical_archive"].update(status="complete")))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["campaign"].update(complete_points=20)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["provenance"].update(git_revision="0" * 40)))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["historical_archive"].update(
                    path="some/relative/archive.json")))

    def test_rejects_incomplete_temporal_slice_and_wrong_orders(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["temporal_slice"].update(grid=[32])))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["temporal_slice"]["endpoints"].pop(0)))

        def bad_order(data):
            data["temporal_slice"]["orders"]["time.rel_l2"] += 0.01
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(bad_order))

        def outside_band(data):
            better = data["temporal_slice"]["endpoints"][1]["time"]["rel_l2"] * 1.1
            data["temporal_slice"]["endpoints"][0]["time"]["rel_l2"] = better
            order = math.log(better / data["temporal_slice"]["endpoints"][1]["time"]["rel_l2"]) / math.log(4.0)
            data["temporal_slice"]["orders"]["time.rel_l2"] = order
            data["temporal_slice"]["orders"]["time_rel_l2_within_band"] = 0.85 <= order <= 1.15
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(outside_band))

        for key in ("rel_l2_total", "rel_l2_space", "rel_l2_time"):
            with self.subTest(key=key):
                def bad_norm(data, key=key):
                    data["steps"][-1][key] += 1e-3
                with self.assertRaises(ValueError):
                    checker.validate(self.mutated(bad_norm))

        def fine_residual_differs(data):
            data["temporal_slice"]["endpoints"][1]["checks"]["true_residual_rel"] = (
                data["acceptance"]["maxima"]["true_residual_rel"])
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(fine_residual_differs))

        def fine_residual_too_large(data):
            data["temporal_slice"]["endpoints"][1]["checks"]["true_residual_rel"] = 2e-8
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(fine_residual_too_large))

    def test_rejects_thread_difference_or_inconsistent_stdout_flags(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["thread_invariance"]["max_abs_temperature_diff_K"]
                .update({"1_vs_2": 1.1e-10})))
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["thread_invariance"]["stdout_sha256"]
                .update({"4": "0" * 64})))

    def test_rejects_nonfinite_and_unsafe_private_references(self):
        with self.assertRaises(ValueError):
            checker.validate(self.mutated(
                lambda d: d["steps"][0].update(rel_l2_total=math.nan)))
        unsafe_values = ("/" + "home/alice/run",
                         "mcp:" + "launch:" + "f" * 64,
                         "t3-" + "thread://example")
        for unsafe in unsafe_values:
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(ValueError):
                    checker.validate(self.mutated(
                        lambda d, unsafe=unsafe: d.update(note=unsafe)))

    def test_cli_validates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            path.write_text(self.raw, encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                code = checker.main([str(path)])
            self.assertEqual(code, 0)
            self.assertIn("21/21", output.getvalue())


if __name__ == "__main__":
    unittest.main()
