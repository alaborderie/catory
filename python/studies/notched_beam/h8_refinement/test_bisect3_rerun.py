"""Offline checks of the bisect-3 newer-solver rerun record."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bisect3_rerun_proof as rerun  # noqa: E402
import h8_refinement as study  # noqa: E402


class Bisect3RerunRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(
            (HERE / "bisect3_rerun_proof.json").read_text(encoding="utf-8"))

    def test_same_input_newer_solver_beside_the_standing_refusal(self):
        provenance = self.record["provenance"]
        self.assertEqual(self.record["schema"], rerun.SCHEMA)
        self.assertEqual(provenance["input_sha256"],
                         study.LEVEL_INPUT_SHA256["bisect-3"])
        self.assertNotEqual(provenance["binary_sha256"],
                            study.H8_SOLVER_SHA256)
        refusal = HERE / "bisect3_refusal.json"
        self.assertEqual(provenance["refusal_record_sha256"],
                         study._sha256_file(refusal))
        self.assertEqual(json.loads(refusal.read_text())["outcome"], "refused")
        for name, digest in rerun.HISTORICAL_SHA256.items():
            self.assertEqual(study._sha256_file(HERE / name), digest)

    def test_frozen_thresholds_and_reported_failure(self):
        record = self.record
        protocol = record["frozen_protocol_unchanged"]
        self.assertFalse(protocol["thresholds_modified"])
        self.assertEqual(protocol["stability_relative_tolerance"],
                         study.STABILITY_REL)
        self.assertEqual(protocol["convergence_relative_tolerance"],
                         study.CONVERGENCE_REL)
        self.assertLessEqual(
            record["solve"]["residuals"]["max_mechanical_residual"],
            study.MECHANICAL_TOLERANCE)
        pair = record["pair_bisect2_to_bisect3"]
        for name, limit in (("common_fraction_stability", study.STABILITY_REL),
                            ("common_fraction_convergence",
                             study.CONVERGENCE_REL)):
            failing = pair[name]["failing_fields"]
            self.assertGreater(
                failing["work_gap_J"]["max_normalised_change"], limit)
        verdict = record["frozen_verdict"]
        self.assertTrue(verdict["localization_pass"])
        self.assertFalse(verdict["stability_pass"])
        self.assertFalse(verdict["convergence_pass"])
        self.assertFalse(verdict["global_pass"])

    def test_generator_refuses_a_run_that_was_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = [f"{key} {'1' if key == 'exit_code' else 'x'}\n"
                     for key in rerun.PROVENANCE_KEYS]
            (Path(folder) / "provenance.txt").write_text("".join(lines))
            with self.assertRaisesRegex(ValueError, "not accepted"):
                rerun.build(folder, Path(folder) / "absent")


if __name__ == "__main__":
    unittest.main()
