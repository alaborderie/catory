"""Offline tests for the bisect-2 proof, bisect-3 plan and attestation."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO_PYTHON = HERE.parents[2]
for _path in (str(HERE), str(STUDY), str(REPO_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import h8_refinement as study  # noqa: E402
import plan_attestation as attestation  # noqa: E402
import field_comparison as fields  # noqa: E402


class RecordedBisect2ProofTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = json.loads(
            (HERE / "bisect2_proof.json").read_text(encoding="utf-8"))
        cls.bisect3 = json.loads(
            (HERE / "bisect3_plan.json").read_text(encoding="utf-8"))

    def test_bisect2_proof_is_compact_reproducible_and_unchanged_refs(self):
        text = (HERE / "bisect2_proof.json").read_text(encoding="utf-8")
        self.assertNotIn('"history"', text)
        proof = self.proof
        self.assertEqual(proof["schema"], "h8_bisect2_offline_review_v1")
        self.assertTrue(proof["global_first_pair_failure"][
            "recomposed_with_three_levels"])
        self.assertTrue(proof["global_first_pair_failure"][
            "provided_summary_omits_bisect1"])
        self.assertEqual(proof["global_first_pair_failure"]["missing_levels"],
                         ["bisect-3"])
        self.assertTrue(proof["global_first_pair_failure"][
            "first_pair"]["stability_pass"] is False)
        self.assertTrue(proof["global_first_pair_failure"][
            "first_pair"]["convergence_pass"] is False)
        self.assertTrue(proof["provenance"]["bisect1_proof_sha256"])
        self.assertEqual(
            hashlib.sha256((HERE / "bisect1_proof.json").read_bytes()).hexdigest(),
            "2dd3757ac60901e07f02ee092357c627d11b725848ead4acd064c3f77f7dfb5f")
        self.assertEqual(
            hashlib.sha256((HERE / "h8_refinement.py").read_bytes()).hexdigest(),
            "8fd70606ca4fd209b61e20957b02cc55c1dcc64f1d4516269e5b76be014a5e52")
        self.assertEqual(proof["provenance"]["input_sha256"],
                         study.LEVEL_INPUT_SHA256["bisect-2"])
        self.assertEqual(proof["provenance"]["attestation_operator"],
                         "T3-P6-worker-opencode-go-deepseek-v4.1-flash")
        self.assertTrue(proof["provenance"][
            "attestation_external_to_fresh_work_dir"])
        self.assertTrue(proof["provenance"]["attestation_work_dir_absent"])
        self.assertIn("indirect via attestation_sha256",
                      proof["provenance"]["attestation_link"])
        self.assertFalse(proof["provenance"]["run_json_has_pilot_commit"])
        self.assertIn("selected_per_fraction",
                      proof["local_field_comparisons"][
                          "bisect2_vs_reference"])
        self.assertNotIn("per_fraction",
                         proof["local_field_comparisons"][
                             "bisect2_vs_reference"])

    def test_prefix_local_fields_three_level_pairs_and_balance(self):
        proof = self.proof
        prefix = proof["prefix_up_to_0_90"]
        self.assertTrue(prefix["vs_reference_pass"])
        self.assertTrue(prefix["vs_reference_all_max_abs_differences_zero"])
        self.assertEqual(prefix["vs_reference_fraction_count"], 18)
        self.assertTrue(prefix["vs_bisect1_local_direct_exact_equal"])
        self.assertEqual(prefix["vs_bisect1_fraction_count"], 18)
        self.assertIn("bisect-3 is absent", prefix["distinction"])
        comparisons = proof["local_field_comparisons"]
        self.assertEqual(comparisons["common_fraction_counts"],
                         {"vs_reference": 20, "vs_bisect1": 21})
        self.assertEqual(comparisons["post_drop_common_fractions"],
                         {"vs_reference": [0.95, 1.0],
                          "vs_bisect1": [0.925, 0.95, 1.0]})
        self.assertEqual(comparisons["candidate_only_fractions"],
                         {"vs_reference": [0.9125, 0.925, 0.9375],
                          "vs_bisect1": [0.9125, 0.9375]})
        damage = proof["work_balance_and_gaps"]["damage_max_comparisons"]
        self.assertAlmostEqual(damage["vs_bisect1_direct_max_abs"],
                               0.008834211194475888)
        self.assertAlmostEqual(damage["vs_reference_mirrored_max_abs"],
                               0.008834211194475583)
        self.assertAlmostEqual(damage["vs_reference_direct_max_abs"],
                               0.20794748890770254)
        self.assertAlmostEqual(damage["vs_bisect1_mirrored_max_abs"],
                               0.20794144906445222)
        pair12 = proof["pair_bisect1_to_bisect2"]
        self.assertAlmostEqual(
            pair12["work_gap_J_max_relative_difference"],
            0.14169590015574027)
        self.assertFalse(pair12["stability_pass"])
        self.assertFalse(pair12["convergence_pass"])
        self.assertTrue(pair12["bracket_nested"])
        self.assertTrue(pair12["amplitude"]["stability_pass"])
        self.assertTrue(pair12["amplitude"]["convergence_pass"])
        self.assertAlmostEqual(pair12["amplitude"]["relative_difference"],
                               0.007027441542123306)
        gap = proof["work_balance_and_gaps"]["gap_evolution"]
        self.assertAlmostEqual(
            gap["pair01_work_gap_J_max_relative_difference"],
            0.25235959055605023)
        self.assertAlmostEqual(
            gap["pair12_work_gap_J_max_relative_difference"],
            0.14169590015574027)
        self.assertTrue(gap["final_gap_increases_J"])
        self.assertTrue(gap["relative_pair_error_decreases"])
        self.assertFalse(gap["monotonic_toward_zero"])
        self.assertTrue(gap["extrapolation_to_zero_forbidden"])
        delta = proof["work_balance_and_gaps"]["delta_vs_bisect1"]
        self.assertAlmostEqual(delta["work_trapezoid_difference_mJ"],
                               0.21724109475740327)
        self.assertAlmostEqual(delta["stored_difference_mJ"],
                               0.007053439933658867)
        self.assertAlmostEqual(delta["work_gap_difference_mJ"],
                               0.21018765482374788)
        self.assertLess(delta["gap_identity_residual_J"], 1e-15)
        final = proof["work_balance_and_gaps"]["bisect2_final"]
        self.assertAlmostEqual(final["work_gap_J"] * 1000.0,
                               1.5327351725465226)
        self.assertAlmostEqual(final["gap_rel_stored"] * 100.0,
                               3.877036762945098)
        self.assertAlmostEqual(final["gap_rel_work"] * 100.0,
                               3.732332846375639)
        acceptance = proof["work_balance_and_gaps"]["bisect2_acceptance"]
        self.assertTrue(acceptance["global_gap_within_5pct"])
        self.assertTrue(acceptance["prepeak_gap_within_0_1pct"])
        self.assertAlmostEqual(acceptance["max_gap_rel_stored_over_path"],
                               0.04042486047806847)
        self.assertTrue(proof["work_balance_and_gaps"][
            "bisect2_irreversibility"]["damage_non_decreasing"])
        localization = proof["localization_only"]
        self.assertEqual(localization["grid_resolution"], 0.0125)
        self.assertTrue(localization["inside_window"])
        self.assertFalse(localization["target_reached"])
        self.assertTrue(localization["requires_bisect3_for_target"])
        self.assertEqual(localization["dominant_drop"]["before_fraction"],
                         0.9125)
        self.assertEqual(localization["dominant_drop"]["after_fraction"],
                         0.925)
        self.assertAlmostEqual(
            localization["dominant_drop"]["drop_N"], 1134.4620748206266)
        self.assertFalse(proof["conclusion"]["global_frozen_criteria_failure"]
                         is False)
        self.assertTrue(proof["conclusion"]["localization_only"])
        self.assertFalse(proof["conclusion"][
            "stability_or_convergence_or_validation_claimed"])

    def test_bisect3_plan_and_historical_bisect2_preservation(self):
        plan = self.bisect3
        self.assertEqual(plan["schema"], "h8_bisect3_localization_plan_v1")
        self.assertEqual(plan["status"], "prepared_not_launched")
        self.assertEqual(plan["level"], "bisect-3")
        self.assertEqual(plan["steps"], 27)
        self.assertEqual(plan["input_sha256"],
                         study.LEVEL_INPUT_SHA256["bisect-3"])
        self.assertEqual(plan["new_fractions_beyond_bisect_2"],
                         [0.90625, 0.91875, 0.93125, 0.94375])
        self.assertFalse(plan["frozen_protocol"]["thresholds_modified"])
        self.assertEqual(
            plan["frozen_protocol"]["plan_sha256"],
            hashlib.sha256((HERE / "plan.json").read_bytes()).hexdigest())
        self.assertTrue(plan["localization_only"][
            "target_grid_resolution_reached_at_this_level"])
        self.assertTrue(plan["localization_only"][
            "no_stability_or_convergence_claim"])
        self.assertIn("plan_attestation.py",
                      plan["launch"]["attestation_command_template"])
        self.assertIn("bisect3_plan.json",
                      plan["launch"]["attestation_command_template"])
        self.assertIn("both historical bisect2_plan.json",
                      plan["launch_attestation_proposal"]["compatibility"])
        historical = json.loads(
            (HERE / "bisect2_plan.json").read_text(encoding="utf-8"))
        self.assertEqual(historical["schema"],
                         "h8_bisect2_localization_plan_v1")
        self.assertEqual(historical["status"], "prepared_not_launched")
        self.assertEqual(historical["level"], "bisect-2")


class PlanAttestationCompatibilityTest(unittest.TestCase):
    def make_fixture(self, root, schema, level):
        repo = root / "repo"
        repo.mkdir(exist_ok=True)
        if not (repo / ".git").exists():
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True,
                           capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email",
                            "fixture.invalid"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name",
                            "Test"], check=True)
        pilot = repo / "pilot.py"
        pilot.write_text("# pilot\\n", encoding="utf-8")
        frozen = repo / "plan.json"
        frozen.write_text('{"frozen": true}\\n', encoding="utf-8")
        assets = root / "assets"
        assets.mkdir(exist_ok=True)
        archive = assets / "archive.zip"
        archive.write_bytes(b"dummy-archive")
        binary = assets / "plane"
        binary.write_bytes(b"dummy-binary")
        binary.chmod(0o755)
        plan = {
            "schema": schema,
            "status": "prepared_not_launched",
            "level": level,
            "input_sha256": study.LEVEL_INPUT_SHA256[level],
            "archive": {"sha256": fields._sha256_bytes(archive.read_bytes())},
            "binary": {"sha256": fields._sha256_bytes(binary.read_bytes())},
            "baseline": {
                "file_sha256": study.H8_DIRECT_SHA256,
                "canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256},
            "frozen_protocol": {
                "plan_sha256": fields._sha256_bytes(frozen.read_bytes()),
                "thresholds_modified": False},
            "localization_only": {
                "no_stability_or_convergence_claim": True},
            "launch": {"timeout_requested_s": 7200}}
        launch = repo / f"launch_{level}.json"
        launch.write_text(json.dumps(plan), encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True,
                       capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"],
                       check=True, capture_output=True)
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True).stdout.strip()
        evidence = root / "evidence"
        evidence.mkdir(exist_ok=True)
        return {
            "repo": repo, "pilot": pilot, "frozen": frozen,
            "archive": archive, "binary": binary, "launch": launch,
            "work": evidence / f"run_{level}", "evidence": evidence,
            "head": head, "plan": plan}

    def test_both_plans_supported_with_level2_protections(self):
        for schema, level in (
                ("h8_bisect2_localization_plan_v1", "bisect-2"),
                ("h8_bisect3_localization_plan_v1", "bisect-3")):
            with self.subTest(schema=schema), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                fx = self.make_fixture(root, schema, level)
                with patch.object(study, "REPO_ROOT", fx["repo"]):
                    result = attestation.attest_launch(
                        fx["work"], operator="alice", level=level,
                        archive=fx["archive"], binary=fx["binary"],
                        launch_plan=fx["launch"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"])
                att_path = Path(str(fx["work"]) + ".attestation.json")
                self.assertFalse(fx["work"].exists())
                self.assertTrue(att_path.is_file())
                stored = json.loads(att_path.read_text("utf-8"))
                self.assertEqual(stored, result)
                self.assertEqual(stored["level"], level)
                self.assertEqual(stored["launch_plan_schema"], schema)
                self.assertEqual(stored["operator"], "alice")
                self.assertEqual(stored["pilot_commit"], fx["head"])
                self.assertTrue(stored["git_worktree_clean"])
                self.assertTrue(
                    stored["attestation_external_to_fresh_work_dir"])
                self.assertIn(level, stored["command"])
                self.assertEqual(stored["timeout_requested_s"], 7200.0)

    def test_attestation_refusals_preserve_protections(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            schema = "h8_bisect3_localization_plan_v1"
            fx = self.make_fixture(root, schema, "bisect-3")

            def call(work_name, **overrides):
                kwargs = dict(
                    operator="alice", level="bisect-3",
                    archive=fx["archive"], binary=fx["binary"],
                    launch_plan=fx["launch"], repo_root=fx["repo"],
                    pilot_source=fx["pilot"], frozen_plan=fx["frozen"])
                kwargs.update(overrides)
                return attestation.attest_launch(
                    fx["evidence"] / work_name, **kwargs)

            with patch.object(study, "REPO_ROOT", fx["repo"]):
                fx["work"].mkdir()
                with self.assertRaisesRegex(study.RunRefused, "fresh work"):
                    call("run_bisect-3")
                self.assertFalse(Path(
                    str(fx["work"]) + ".attestation.json").exists())
                existing_work = fx["evidence"] / "exists"
                existing_att = Path(str(existing_work) + ".attestation.json")
                existing_att.write_text("keep", encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "attestation path already exists"):
                    call("exists")
                self.assertEqual(existing_att.read_text("utf-8"), "keep")
                with self.assertRaisesRegex(study.RunRefused, "operator"):
                    call("bad_operator", operator=" ")
                with self.assertRaisesRegex(study.RunRefused, "level differs"):
                    call("bad_level", level="bisect-2")
                modified = copy.deepcopy(fx["plan"])
                modified["frozen_protocol"]["thresholds_modified"] = True
                bad_plan = fx["repo"] / "bad_threshold.json"
                bad_plan.write_text(json.dumps(modified), encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "preserve frozen thresholds"):
                    call("bad_threshold", launch_plan=bad_plan)
                no_claim = copy.deepcopy(fx["plan"])
                no_claim["localization_only"][
                    "no_stability_or_convergence_claim"] = False
                claim_plan = fx["repo"] / "bad_claim.json"
                claim_plan.write_text(json.dumps(no_claim), encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "localization-only no-claim"):
                    call("bad_claim", launch_plan=claim_plan)
                bad_schema = copy.deepcopy(fx["plan"])
                bad_schema["schema"] = "unknown_plan_schema"
                schema_plan = fx["repo"] / "bad_schema.json"
                schema_plan.write_text(json.dumps(bad_schema), encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "unexpected launch plan schema"):
                    call("bad_schema", launch_plan=schema_plan)
                wrong_plan = copy.deepcopy(fx["plan"])
                wrong_plan["schema"] = "h8_bisect2_localization_plan_v1"
                wrong_plan["level"] = "bisect-2"
                wrong_plan["input_sha256"] = study.LEVEL_INPUT_SHA256[
                    "bisect-2"]
                mixed = fx["repo"] / "mixed_schema.json"
                mixed.write_text(json.dumps(wrong_plan), encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "level differs"):
                    call("mixed_schema", launch_plan=mixed)
                wrong_archive = root / "assets" / "wrong.zip"
                wrong_archive.write_bytes(b"wrong")
                with self.assertRaisesRegex(
                        study.RunRefused, "archive SHA-256"):
                    call("bad_archive", archive=wrong_archive)
                wrong_binary = root / "assets" / "wrong_plane"
                wrong_binary.write_bytes(b"wrong")
                wrong_binary.chmod(0o755)
                with self.assertRaisesRegex(
                        study.RunRefused, "binary SHA-256"):
                    call("bad_binary", binary=wrong_binary)
                wrong_frozen = root / "wrong_frozen.json"
                wrong_frozen.write_text('{"frozen": false}\\n',
                                        encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "frozen plan SHA-256"):
                    call("bad_frozen", frozen_plan=wrong_frozen)
                (fx["repo"] / "dirty.tmp").write_text("dirty",
                                                       encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not clean"):
                    call("dirty_repo")
            for name in ("bad_operator", "bad_level", "bad_threshold",
                         "bad_claim", "bad_schema", "mixed_schema",
                         "bad_archive", "bad_binary", "bad_frozen",
                         "dirty_repo"):
                self.assertFalse(Path(
                    str(fx["evidence"] / name) + ".attestation.json").exists())
        self.assertEqual(attestation.main([
            "attest", "--work-dir", "/nonexistent/fresh",
            "--operator", "alice", "--archive", "/nonexistent/archive",
            "--binary", "/nonexistent/plane"]), 2)


if __name__ == "__main__":
    unittest.main()
