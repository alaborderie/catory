"""Positive and mutation tests for the offline bisect-3 refusal proof."""

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO_PYTHON = HERE.parents[2]
for _path in (str(HERE), str(STUDY), str(REPO_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import bisect3_refusal_generator as generator  # noqa: E402
import h8_refinement as study  # noqa: E402

PILOT_COMMIT = "f7ee418ee4b1df643881b89224a44e43bd04569e"
REAL_STDERR = (
    b"plane: at2 spectral fraction 1.0: iteration 50: Newton 50: "
    b"fixed-damage Newton did not converge "
    b"(residual 1.1690266600430535e-10, before displacement allowance "
    b"3.4741692433809243e-10)\n")
_MODEL_BYTES = None


def model_bytes():
    global _MODEL_BYTES
    if _MODEL_BYTES is None:
        _MODEL_BYTES = study.generate_model(
            level="bisect-3")["text"].encode("utf-8")
    return _MODEL_BYTES


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


def make_fixture(root):
    root = Path(root)
    work = root / "WORK"
    work.mkdir()
    plan = root / "bisect3_plan.json"
    plan.write_bytes((HERE / "bisect3_plan.json").read_bytes())
    plan_obj = json.loads(plan.read_text(encoding="utf-8"))
    stdout = work / "stdout.txt"
    stderr = work / "stderr.txt"
    model = work / "model.txt"
    stdout.write_bytes(b"")
    stderr.write_bytes(REAL_STDERR)
    model.write_bytes(model_bytes())
    input_sha = study.LEVEL_INPUT_SHA256["bisect-3"]
    empty_sha = generator.EMPTY_SHA256
    run = {
        "level": "bisect-3",
        "status": "solver_failed",
        "error": "compute process ended with code 1",
        "command": ["/private/synthetic/plane", "--direct", "/dev/stdin"],
        "command_line": "/private/synthetic/plane --direct /dev/stdin",
        "input_file": "model.txt",
        "input_sha256": input_sha,
        "binary_sha256": study.H8_SOLVER_SHA256,
        "output_file": "stdout.txt",
        "output_sha256": empty_sha,
        "stdout_file": "stdout.txt",
        "stdout_sha256": empty_sha,
        "stderr_file": "stderr.txt",
        "stderr_sha256": sha_bytes(REAL_STDERR),
        "simulation_file": "simulation.json",
        "simulation_sha256": None,
        "returncode": 1,
        "timed_out": False,
        "interrupted_signal": None,
        "group_reaped": True,
        "duration_s": 3831.597904353868,
        "peak_rss_kib": 41948,
        "lock": {
            "path": "/private/synthetic/catory-heavy.lock",
            "mode": "exclusive_nonblocking",
            "acquired": True,
            "fd_passed_to_compute_child": True},
        "virtual_memory_limit_bytes": 4294967296,
        "timeout_requested_s": 7200.0,
        "hard_timeout_s": 7320.0,
        "preflight": {
            "static_under_lock": {
                "archive": "/private/synthetic/zenodo_24785838.zip",
                "archive_sha256": generator.EXPECTED_ARCHIVE_SHA256,
                "binary": "/private/synthetic/plane",
                "binary_sha256": study.H8_SOLVER_SHA256,
                "level": "bisect-3",
                "input_sha256": input_sha,
                "input_model_matches_frozen_sha": True,
                "level_input_sha256": dict(study.LEVEL_INPUT_SHA256),
                "model": {
                    "sha256": input_sha,
                    "nodes": study.H8_MESH["nodes"],
                    "triangles": study.H8_MESH["triangles"],
                    "platen_nodes": list(study.H8_MESH["platen_nodes"]),
                    "points_sha256": study.H8_MESH["points_sha256"],
                    "cells_sha256": study.H8_MESH["cells_sha256"]},
                "baseline_file_sha256": study.H8_DIRECT_SHA256,
                "baseline_canonical_sha256":
                    study.H8_DIRECT_CANONICAL_SHA256,
                "lock": "/private/synthetic/catory-heavy.lock"},
            "model_file_sha256": input_sha,
            "memory": {
                "required_bytes": study.MEMORY_REQUIRED_BYTES,
                "minimum_required_bytes": study.MEMORY_REQUIRED_BYTES,
                "effective_available_bytes": 8 * 1024 ** 3,
                "swap_excluded": True,
                "margin_ok": True}},
        "virtual_memory_limit_effective_bytes": 4294967296,
        "validation": None}
    run_path = work / "run.json"
    write_json(run_path, run)
    attestation_path = Path(str(work) + ".attestation.json")
    attestation = {
        "schema": "h8_launch_attestation_v1",
        "operator": "synthetic-operator",
        "pilot_commit": PILOT_COMMIT,
        "git_worktree_clean": True,
        "level": "bisect-3",
        "launch_plan_schema": "h8_bisect3_localization_plan_v1",
        "pilot_source_sha256": sha_file(HERE / "h8_refinement.py"),
        "frozen_plan_sha256": sha_file(HERE / "plan.json"),
        "launch_plan_sha256": sha_file(plan),
        "archive_sha256": generator.EXPECTED_ARCHIVE_SHA256,
        "binary_sha256": study.H8_SOLVER_SHA256,
        "input_sha256": input_sha,
        "model_sha256": input_sha,
        "baseline_file_sha256": study.H8_DIRECT_SHA256,
        "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
        "work_dir": str(work.resolve()),
        "work_dir_absent_at_attestation": True,
        "attestation_path": str(attestation_path.resolve()),
        "attestation_external_to_fresh_work_dir": True,
        "fresh_work_directory_required": True,
        "command": [
            "python3", "-I", "-B",
            "/private/synthetic/h8_refinement.py", "run",
            "--archive", "/private/synthetic/zenodo_24785838.zip",
            "--binary", "/private/synthetic/plane",
            "--work-dir", str(work),
            "--levels", "bisect-3", "--timeout", "7200.0"],
        "timeout_requested_s": 7200.0}
    write_json(attestation_path, attestation)
    return {
        "root": root, "work": work, "plan": plan, "plan_obj": plan_obj,
        "attestation": attestation_path, "run": run_path,
        "stdout": stdout, "stderr": stderr, "model": model}


def generate(fx, **overrides):
    kwargs = dict(
        expected_pilot_commit=PILOT_COMMIT,
        launch_plan_path=fx["plan"])
    kwargs.update(overrides)
    return generator.generate_bisect3_refusal(
        fx["attestation"], fx["run"], fx["stderr"], fx["stdout"],
        fx["model"], **kwargs)


def json_diff_paths(left, right, path=""):
    """Return every JSON path where two decoded proofs differ."""
    if type(left) is not type(right):
        return [path or "."]
    if isinstance(left, dict):
        if set(left) != set(right):
            return [f"{path}.KEYS"]
        found = []
        for key in sorted(left):
            found.extend(json_diff_paths(
                left[key], right[key], f"{path}.{key}"))
        return found
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path}.LEN"]
        found = []
        for index, (a, b) in enumerate(zip(left, right)):
            found.extend(json_diff_paths(a, b, f"{path}[{index}]"))
        return found
    return [] if left == right else [path or "."]


def cli_args(fx, output, expected=PILOT_COMMIT):
    args = [
        "generate",
        "--attestation", str(fx["attestation"]),
        "--run", str(fx["run"]),
        "--stderr", str(fx["stderr"]),
        "--stdout", str(fx["stdout"]),
        "--model", str(fx["model"]),
        "--launch-plan", str(fx["plan"]),
        "--output", str(output)]
    if expected is not None:
        args += ["--expected-pilot-commit", expected]
    return args


def mutate_json(fx, key, path, value):
    target = Path(fx[key])
    data = json.loads(target.read_text(encoding="utf-8"))
    current = data
    for part in path[:-1]:
        current = current[part]
    current[path[-1]] = value
    write_json(target, data)
    if key == "plan":
        attestation_path = Path(fx["attestation"])
        attestation = json.loads(
            attestation_path.read_text(encoding="utf-8"))
        attestation["launch_plan_sha256"] = sha_file(fx["plan"])
        write_json(attestation_path, attestation)


class Bisect3RefusalTest(unittest.TestCase):
    def test_positive_refusal_proof_is_distinct_compact_and_private_path_free(
            self):
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            proof = generate(fx)
            text = json.dumps(proof, allow_nan=False)
            for forbidden in ("/private/", "/tmp", "zenodo_24785838",
                              "catory-heavy.lock", str(fx["root"])):
                self.assertNotIn(forbidden, text)
            attestation_sha = sha_file(fx["attestation"])
            run_json_sha = sha_file(fx["run"])
        self.assertEqual(proof["schema"], "h8_bisect3_refusal_v1")
        self.assertEqual(proof["outcome"], "refused")
        self.assertEqual(proof["proof_kind"], "refusal_only")
        self.assertEqual(proof["success_proof_schema"],
                         "h8_bisect3_offline_review_v1")
        self.assertTrue(proof["distinct_from_success_proof"])
        self.assertFalse(proof["success_proof_written"])
        self.assertEqual(proof["launch_count"], 1)
        self.assertTrue(proof["no_retry"])
        for absent in ("work_balance_and_gaps", "local_field_comparisons",
                       "successive_pairs"):
            self.assertNotIn(absent, proof)
        self.assertNotIn("bisect3_final", text)
        self.assertNotIn('"history"', text)
        self.assertLess(len(text.encode("utf-8")), 25000)

        prov = proof["provenance"]
        self.assertEqual(prov["expected_pilot_commit"], PILOT_COMMIT)
        self.assertEqual(prov["attestation_declared_pilot_commit"],
                         PILOT_COMMIT)
        self.assertTrue(prov["expected_pilot_commit_matches_attestation"])
        self.assertEqual(prov["attestation_operator"], "synthetic-operator")
        self.assertEqual(
            prov["launch_plan_sha256"],
            "eadf6a1d9251f5d5ec2c1b6da531f69a90028abdf79d852314824749ea357c12")
        self.assertEqual(
            prov["frozen_plan_sha256"],
            "15830c8d7b32f9e63c74807e6f6ded87291491a9725621f9ff739c28a8e6d990")
        self.assertEqual(
            prov["pilot_source_sha256"],
            "8fd70606ca4fd209b61e20957b02cc55c1dcc64f1d4516269e5b76be014a5e52")
        self.assertEqual(
            prov["input_sha256"],
            "e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af")
        self.assertEqual(prov["model_txt_sha256"], prov["input_sha256"])
        self.assertTrue(prov["model_txt_matches_frozen_input_sha"])
        self.assertEqual(prov["stdout_sha256"], generator.EMPTY_SHA256)
        self.assertTrue(prov["stdout_empty"])
        self.assertEqual(prov["stdout_size_bytes"], 0)
        self.assertEqual(prov["stderr_sha256"], sha_bytes(REAL_STDERR))
        self.assertIsNone(prov["simulation_sha256"])
        self.assertIsNone(prov["validation"])
        self.assertEqual(prov["timeout_requested_s"], 7200.0)
        self.assertEqual(prov["hard_timeout_s"], 7320.0)
        self.assertEqual(prov["virtual_memory_limit_bytes"], 4294967296)
        self.assertEqual(
            prov["virtual_memory_limit_effective_bytes"], 4294967296)
        self.assertFalse(prov["run_json_has_pilot_commit"])
        self.assertEqual(prov["attestation_sha256"], attestation_sha)
        self.assertEqual(prov["run_json_sha256"], run_json_sha)
        self.assertTrue(prov["model_mesh_identity"]["nodes"] ==
                        study.H8_MESH["nodes"] == 4755)

        refusal = proof["run_refusal"]
        self.assertEqual(refusal["level"], "bisect-3")
        self.assertEqual(refusal["status"], "solver_failed")
        self.assertEqual(refusal["error"],
                         "compute process ended with code 1")
        self.assertEqual(refusal["solver_returncode"], 1)
        self.assertTrue(refusal["solver_returncode_nonzero"])
        self.assertEqual(refusal["pilot_cli_refusal_exit_code"], 2)
        self.assertIn("h8_refinement.main returns 2",
                      refusal["pilot_cli_refusal_exit_code_source"])
        self.assertFalse(refusal["timed_out"])
        self.assertTrue(refusal["group_reaped"])
        self.assertTrue(refusal["stdout_empty"])
        self.assertEqual(refusal["stdout_size_bytes"], 0)
        self.assertEqual(refusal["stdout_sha256"], generator.EMPTY_SHA256)
        self.assertIsNone(refusal["simulation_sha256"])
        self.assertIsNone(refusal["validation"])
        self.assertFalse(refusal["accepted"])
        self.assertEqual(refusal["accepted_steps"], 0)
        self.assertEqual(refusal["accepted_fields"], [])
        self.assertTrue(refusal["no_accepted_case"])
        self.assertTrue(refusal["no_complete_summary"])
        self.assertTrue(refusal["no_localization_observation"])

        diag = proof["failure_diagnostic"]
        self.assertEqual(diag["spectral_fraction"], 1.0)
        self.assertEqual(diag["iteration"], 50)
        self.assertEqual(diag["newton_count"], 50)
        self.assertEqual(diag["failure_stage"],
                         "fixed-damage Newton did not converge")
        self.assertFalse(diag["fixed_damage_newton_converged"])
        self.assertEqual(diag["residual_after_displacement_allowance"],
                         1.1690266600430535e-10)
        self.assertEqual(diag["residual_before_displacement_allowance"],
                         3.4741692433809243e-10)
        self.assertEqual(diag["residual_units"], "dimensionless")
        self.assertEqual(diag["mechanical_tolerance"], 1e-10)
        self.assertTrue(
            diag["tolerance_exceeded_after_displacement_allowance"])
        self.assertAlmostEqual(
            diag["tolerance_excess_percent_after_displacement_allowance"],
            16.90266600430535)
        self.assertEqual(diag["newton_target_residual"], 1e-11)
        self.assertAlmostEqual(diag["residual_over_newton_target_factor"],
                               11.690266600430537)
        self.assertIn("different DOFs",
                      diag["pre_displacement_allowance_note"])
        self.assertEqual(diag["alternation_counter"],
                         {"used": 50, "limit": 500})
        self.assertEqual(diag["newton_correction_cap"],
                         {"used": 50, "limit": 50})
        self.assertTrue(diag["alternation_and_newton_cap_distinct"])
        self.assertEqual(diag["preceding_planned_fraction_count"], 26)

        scope = proof["failure_diagnostic_scope"]
        self.assertEqual(scope["planned_fraction_count"], 27)
        self.assertEqual(scope["fraction_at_failure"], 1.0)
        self.assertEqual(scope["preceding_planned_fraction_count"], 26)
        self.assertTrue(
            scope["preceding_fractions_inferred_from_code_path_only"])
        self.assertFalse(scope["verifiable_step_outputs_available"])
        self.assertFalse(
            scope["step_outputs_available_for_preceding_fractions"])
        self.assertIn("localization", scope["not_inferred"])
        self.assertIn("rounding cause", scope["not_inferred"])
        self.assertIn("physical instability", scope["not_inferred"])
        self.assertIn("absence of equilibrium", scope["not_inferred"])

        accepted = proof["accepted_levels"]
        self.assertEqual(accepted["present"],
                         ["baseline", "bisect-1", "bisect-2"])
        self.assertEqual(accepted["missing"], ["bisect-3"])
        self.assertFalse(accepted["all_four_levels_present"])
        self.assertTrue(accepted["baseline"]["accepted"])
        self.assertEqual(accepted["baseline"]["step_count"], 20)
        self.assertTrue(accepted["bisect1"]["accepted"])
        self.assertEqual(accepted["bisect1"]["step_count"], 21)
        self.assertEqual(accepted["bisect1"]["run_returncode"], 0)
        self.assertTrue(accepted["bisect2"]["accepted"])
        self.assertEqual(accepted["bisect2"]["step_count"], 23)
        self.assertEqual(accepted["bisect2"]["run_returncode"], 0)

        prefixes = proof["prefixes_up_to_0_90"]
        self.assertEqual(prefixes["scope"],
                         ["baseline", "bisect-1", "bisect-2"])
        self.assertEqual(prefixes["bisect1_vs_reference"]["fraction_count"],
                         18)
        self.assertTrue(prefixes["bisect1_vs_reference"][
            "all_max_abs_differences_zero"])
        self.assertTrue(prefixes["bisect2_vs_reference"][
            "all_max_abs_differences_zero"])
        self.assertTrue(prefixes["bisect2_vs_bisect1"][
            "local_direct_exact_equal"])
        self.assertFalse(prefixes["bisect3_prefix_evaluated"])
        self.assertIsNone(prefixes["bisect3_prefix_pass"])

        loc = proof["last_accepted_localization"]
        self.assertEqual(loc["level"], "bisect-2")
        self.assertEqual(loc["dominant_drop"]["before_fraction"], 0.9125)
        self.assertEqual(loc["dominant_drop"]["after_fraction"], 0.925)
        self.assertEqual(loc["grid_resolution"], 0.0125)
        self.assertTrue(loc["inside_window"])
        self.assertFalse(loc["dominant_drop_ambiguous"])
        self.assertFalse(loc["target_reached"])
        self.assertFalse(loc["localization_pass_global"])
        self.assertTrue(loc["bisect3_attempted_and_refused"])
        self.assertIsNone(loc["bisect3_interval"])
        self.assertIsNone(loc["bisect3_grid_resolution"])
        self.assertFalse(loc["target_00625_reached"])
        self.assertNotIn("localization_only", proof)

        failure = proof["global_frozen_failure"]
        self.assertTrue(failure["definitive_global_criteria_failure"])
        self.assertFalse(failure["first_pair"]["stability_pass"])
        self.assertFalse(failure["first_pair"]["convergence_pass"])
        self.assertFalse(failure["bisect1_to_bisect2"]["stability_pass"])
        self.assertFalse(failure["bisect1_to_bisect2"]["convergence_pass"])
        self.assertIn("work_gap_J",
                      failure["first_pair"]["stability_failing_fields"])
        self.assertIn("work_gap_J",
                      failure["bisect1_to_bisect2"]["convergence_failing_fields"])
        self.assertEqual(failure["missing_levels"], ["bisect-3"])
        self.assertEqual(failure["missing_next_pair"]["status"],
                         "missing_level")
        self.assertFalse(failure["global_verdict"]["global_pass"])
        self.assertFalse(failure["global_verdict"]["all_four_levels_present"])

        conclusion = proof["conclusion"]
        self.assertEqual(conclusion["outcome"], "refused")
        self.assertFalse(conclusion["bisect3_accepted"])
        self.assertEqual(conclusion["accepted_step_count_bisect3"], 0)
        self.assertEqual(conclusion["accepted_fields_bisect3"], [])
        self.assertFalse(conclusion["complete_summary_produced"])
        self.assertFalse(conclusion["localization_updated"])
        self.assertFalse(conclusion["localization_target_00625_reached"])
        self.assertTrue(
            conclusion["last_accepted_interval_preserved_from_bisect2"])
        self.assertTrue(
            conclusion["global_frozen_criteria_failure_preserved"])
        self.assertTrue(
            conclusion["prefix_claims_limited_to_accepted_levels"])
        self.assertFalse(conclusion["success_proof_fabricated"])

    def test_full_json_consistency_with_generator_and_exact_recomputations(
            self):
        committed = json.loads(
            (HERE / "bisect3_refusal.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            generated = generate(fx)
            generated_again = generate(fx)
        self.assertEqual(
            json.dumps(generated, allow_nan=False, sort_keys=True),
            json.dumps(generated_again, allow_nan=False, sort_keys=True))
        self.assertEqual(
            json.loads(json.dumps(generated, allow_nan=False)), generated)
        self.assertEqual(json_diff_paths(committed, generated), [
            ".provenance.attestation_operator",
            ".provenance.attestation_sha256",
            ".provenance.preflight_memory.effective_available_bytes",
            ".provenance.run_json_sha256"])
        masked_committed = copy.deepcopy(committed)
        masked_generated = copy.deepcopy(generated)
        for masked in (masked_committed, masked_generated):
            masked["provenance"]["attestation_operator"] = "<fixture>"
            masked["provenance"]["attestation_sha256"] = "<fixture>"
            masked["provenance"]["run_json_sha256"] = "<fixture>"
            masked["provenance"]["preflight_memory"][
                "effective_available_bytes"] = "<fixture>"
        self.assertEqual(masked_committed, masked_generated)

        for proof in (committed, generated):
            drop = proof["last_accepted_localization"]["dominant_drop"]
            self.assertEqual(
                drop["drop_N"],
                drop["before_force_N"] - drop["after_force_N"])
            self.assertEqual(
                drop["relative_drop"],
                drop["drop_N"] / drop["before_force_N"])
            self.assertEqual(drop["drop_N"], 1134.4620748206266)
            diag = proof["failure_diagnostic"]
            residual = diag["residual_after_displacement_allowance"]
            tolerance = diag["mechanical_tolerance"]
            target = diag["newton_target_residual"]
            self.assertEqual(
                diag["tolerance_excess_percent_after_displacement_allowance"],
                (residual - tolerance) / tolerance * 100.0)
            self.assertEqual(diag["residual_over_newton_target_factor"],
                             residual / target)
            self.assertEqual(
                diag["tolerance_excess_percent_after_displacement_allowance"],
                16.90266600430535)
            stderr_bytes = diag["stderr_text"].encode("utf-8")
            self.assertEqual(stderr_bytes, REAL_STDERR)
            self.assertEqual(hashlib.sha256(stderr_bytes).hexdigest(),
                             proof["provenance"]["stderr_sha256"])
            self.assertEqual(hashlib.sha256(stderr_bytes).hexdigest(),
                             proof["run_refusal"]["stderr_sha256"])
            self.assertEqual(proof["run_refusal"]["duration_s"],
                             3831.597904353868)
            self.assertEqual(proof["run_refusal"]["peak_rss_kib"], 41948.0)
            first_pair = proof["global_frozen_failure"]["first_pair"]
            self.assertEqual(first_pair["amplitude_relative_difference"],
                             0.020064639703871567)
            self.assertEqual(
                first_pair["stability_failing_fields"]["work_gap_J"][
                    "max_relative_difference"],
                0.25235959055605023)
            self.assertEqual(
                first_pair["convergence_failing_fields"]["work_trapezoid_J"][
                    "max_relative_difference"],
                0.010925804759567155)
            self.assertEqual(
                first_pair["convergence_failing_fields"]["work_gap_J"][
                    "violations"], 2)
            pair12 = proof["global_frozen_failure"]["bisect1_to_bisect2"]
            self.assertEqual(
                pair12["stability_failing_fields"]["work_gap_J"][
                    "max_relative_difference"],
                0.14169590015574027)
            self.assertEqual(
                pair12["convergence_failing_fields"]["work_gap_J"][
                    "violations"], 3)

    def test_recorded_refusal_proof_is_compact_and_matches_pinned_artifacts(
            self):
        path = HERE / "bisect3_refusal.json"
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        proof = json.loads(text)
        self.assertEqual(proof["schema"], "h8_bisect3_refusal_v1")
        self.assertNotIn("/tmp", text)
        self.assertNotIn("/home/", text)
        self.assertNotIn("h8-bisect3-f7ee418", text)
        self.assertNotIn("WORK.attestation", text)
        self.assertNotIn("zenodo_24785838", text)
        self.assertLess(len(raw), 25000)
        self.assertNotIn("bisect3_final", text)
        self.assertEqual(
            proof["provenance"]["expected_pilot_commit"], PILOT_COMMIT)
        self.assertEqual(
            proof["provenance"]["attestation_declared_pilot_commit"],
            PILOT_COMMIT)
        self.assertEqual(
            proof["provenance"]["attestation_sha256"],
            "e8c0446377b22f8e5336455b60725724d3fa7a980b1af1213465ee0a98b90b51")
        self.assertEqual(
            proof["provenance"]["run_json_sha256"],
            "569ad47cb16a8abd69dded9c60ede4b520862f994845a703fbaf1c4a2f93a4ec")
        self.assertEqual(
            proof["provenance"]["stderr_sha256"],
            "63f5109d4424549d7e13080ec96918668fc994ba0d6f698b73a89b0813b72ac5")
        self.assertEqual(
            proof["provenance"]["stdout_sha256"],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        self.assertEqual(
            proof["provenance"]["input_sha256"],
            "e578f8d07063e9bb176aaece1dce79a21f5ff9a2fd24a7ff3e69df64c7b871af")
        self.assertEqual(
            proof["provenance"]["launch_plan_sha256"],
            sha_file(HERE / "bisect3_plan.json"))
        self.assertEqual(
            proof["provenance"]["frozen_plan_sha256"],
            sha_file(HERE / "plan.json"))
        self.assertEqual(
            proof["provenance"]["pilot_source_sha256"],
            sha_file(HERE / "h8_refinement.py"))
        self.assertEqual(
            proof["provenance"]["pilot_source_sha256"],
            "8fd70606ca4fd209b61e20957b02cc55c1dcc64f1d4516269e5b76be014a5e52")
        self.assertEqual(proof["run_refusal"]["solver_returncode"], 1)
        self.assertEqual(proof["run_refusal"]["pilot_cli_refusal_exit_code"],
                         2)
        self.assertFalse(proof["run_refusal"]["accepted"])
        self.assertEqual(proof["run_refusal"]["accepted_steps"], 0)
        self.assertEqual(proof["failure_diagnostic"]["spectral_fraction"], 1.0)
        self.assertEqual(proof["failure_diagnostic"]["iteration"], 50)
        self.assertAlmostEqual(
            proof["failure_diagnostic"][
                "tolerance_excess_percent_after_displacement_allowance"],
            16.90266600430535)
        self.assertEqual(
            proof["failure_diagnostic"]["preceding_planned_fraction_count"],
            26)
        self.assertEqual(proof["last_accepted_localization"]["level"],
                         "bisect-2")
        self.assertEqual(
            proof["last_accepted_localization"]["dominant_drop"][
                "before_fraction"], 0.9125)
        self.assertEqual(
            proof["last_accepted_localization"]["dominant_drop"][
                "after_fraction"], 0.925)
        self.assertFalse(
            proof["last_accepted_localization"]["target_reached"])
        self.assertFalse(
            proof["last_accepted_localization"]["target_00625_reached"])
        self.assertFalse(
            proof["global_frozen_failure"]["global_verdict"]["global_pass"])
        self.assertEqual(
            proof["historical_proofs"]["bisect1"]["sha256"],
            "2dd3757ac60901e07f02ee092357c627d11b725848ead4acd064c3f77f7dfb5f")
        self.assertEqual(
            proof["historical_proofs"]["bisect2"]["sha256"],
            "158bacac4d56407f43b55ea87bc9b96ee293353ea7d424e900343b07d7ac7643")
        self.assertEqual(
            sha_file(HERE / "bisect1_proof.json"),
            generator.HISTORICAL_BISECT1_PROOF_SHA256)
        self.assertEqual(
            sha_file(HERE / "bisect2_proof.json"),
            generator.HISTORICAL_BISECT2_PROOF_SHA256)
        self.assertFalse((HERE / "bisect3_proof.json").exists())

    def test_cli_output_is_exclusive_and_requires_expected_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            output = Path(folder) / "refusal.json"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(generator.main(cli_args(fx, output)), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")),
                             generate(fx))
            before = output.read_text(encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(generator.main(cli_args(fx, output)), 2)
            self.assertEqual(output.read_text(encoding="utf-8"), before)
            with self.assertRaises(SystemExit) as caught:
                with contextlib.redirect_stderr(io.StringIO()):
                    generator.main(cli_args(fx, output, expected=None))
            self.assertEqual(caught.exception.code, 2)
            missing = Path(folder) / "missing.json"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(generator.main([
                    "generate", "--attestation",
                    str(Path(folder) / "missing-attestation.json"),
                    "--run", str(fx["run"]),
                    "--stderr", str(fx["stderr"]),
                    "--stdout", str(fx["stdout"]),
                    "--model", str(fx["model"]),
                    "--launch-plan", str(fx["plan"]),
                    "--output", str(missing),
                    "--expected-pilot-commit", PILOT_COMMIT]), 2)
            self.assertFalse(missing.exists())
            sentinel = Path(folder) / "sentinel.json"
            sentinel.write_text("sentinel", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                generator.write_output_exclusive(sentinel, "new")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "sentinel")
            fresh = Path(folder) / "fresh.json"
            generator.write_output_exclusive(fresh, "new")
            self.assertEqual(fresh.read_text(encoding="utf-8"), "new")
            with self.assertRaises(FileExistsError):
                generator.write_output_exclusive(fresh, "again")
            self.assertEqual(fresh.read_text(encoding="utf-8"), "new")

    def test_expected_commit_missing_short_or_wrong_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            for value, message in (
                    (None, "expected-pilot-commit must be a full launch HEAD"),
                    ("a" * 39, "expected-pilot-commit must be a full launch HEAD"),
                    ("b" * 40,
                     "attestation declared pilot HEAD differs from expected")):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, message):
                        generate(fx, expected_pilot_commit=value)

    def test_attestation_and_plan_mutations_refused(self):
        mutations = [
            ("attestation", ["schema"], "wrong", "attestation schema mismatch"),
            ("attestation", ["level"], "bisect-2",
             "attestation level mismatch"),
            ("attestation", ["operator"], " ",
             "attestation operator missing"),
            ("attestation", ["pilot_commit"], "xyz",
             "attestation declared pilot HEAD invalid"),
            ("attestation", ["pilot_commit"], "b" * 40,
             "attestation declared pilot HEAD differs"),
            ("attestation", ["launch_plan_schema"], "wrong",
             "attestation launch plan schema mismatch"),
            ("attestation", ["launch_plan_sha256"], "0" * 64,
             "attestation launch plan SHA-256 mismatch"),
            ("attestation", ["frozen_plan_sha256"], "0" * 64,
             "attestation frozen plan SHA-256 mismatch"),
            ("attestation", ["pilot_source_sha256"], "0" * 64,
             "attestation pilot source SHA-256 mismatch"),
            ("attestation", ["archive_sha256"], "0" * 64,
             "attestation archive SHA-256 mismatch"),
            ("attestation", ["binary_sha256"], "0" * 64,
             "attestation binary SHA-256 mismatch"),
            ("attestation", ["input_sha256"], "0" * 64,
             "attestation input SHA-256 mismatch"),
            ("attestation", ["model_sha256"], "0" * 64,
             "attestation model SHA-256 mismatch"),
            ("attestation", ["baseline_file_sha256"], "0" * 64,
             "attestation baseline identity mismatch"),
            ("attestation", ["git_worktree_clean"], False,
             "attestation does not declare clean git worktree"),
            ("attestation", ["work_dir_absent_at_attestation"], False,
             "attestation work directory was not absent"),
            ("attestation", ["attestation_external_to_fresh_work_dir"], False,
             "attestation is not external"),
            ("attestation", ["fresh_work_directory_required"], False,
             "attestation does not require fresh work directory"),
            ("attestation", ["timeout_requested_s"], 7000,
             "attestation timeout differs from launch plan"),
            ("attestation", ["command"], ["python3", "run"],
             "attestation command is not a run command"),
            ("attestation", ["command"], [
                "python3", "run", "--levels", "bisect-2"],
             "attestation command level mismatch"),
            ("attestation", ["work_dir"], "/private/other",
             "attestation work_dir does not match run directory"),
            ("attestation", ["attestation_path"], "/private/other.json",
             "attestation path field mismatch"),
            ("plan", ["schema"], "wrong", "launch plan schema mismatch"),
            ("plan", ["level"], "bisect-2", "launch plan level mismatch"),
            ("plan", ["status"], "executed", "launch plan status mismatch"),
            ("plan", ["input_sha256"], "0" * 64,
             "launch plan input SHA-256 mismatch"),
            ("plan", ["archive", "sha256"], "0" * 64,
             "launch plan archive SHA-256 mismatch"),
            ("plan", ["binary", "sha256"], "0" * 64,
             "launch plan binary SHA-256 mismatch"),
            ("plan", ["baseline", "file_sha256"], "0" * 64,
             "launch plan baseline identity mismatch"),
            ("plan", ["frozen_protocol", "thresholds_modified"], True,
             "launch plan modifies frozen thresholds"),
            ("plan", ["frozen_protocol", "plan_sha256"], "0" * 64,
             "launch plan frozen plan SHA-256 mismatch"),
            ("plan", ["frozen_protocol", "mechanical_residual_max"], 1e-9,
             "launch plan threshold values differ from frozen protocol"),
            ("plan", ["localization_only",
                      "no_stability_or_convergence_claim"], False,
             "launch plan loses localization-only no-claim flag"),
            ("plan", ["launch", "launch_count"], 2,
             "launch plan does not enforce one launch and no retry"),
            ("plan", ["launch", "no_retry"], False,
             "launch plan does not enforce one launch and no retry"),
            ("plan", ["launch", "timeout_requested_s"], 7000,
             "attestation timeout differs from launch plan"),
            ("plan", ["launch", "memory_preflight", "minimum_bytes"],
             1024 ** 3,
             "launch plan memory minimum below frozen 4 GiB requirement"),
            ("plan", ["launch", "memory_preflight", "swap_excluded"], False,
             "launch plan memory preflight must exclude swap"),
            ("plan", ["launch", "virtual_memory_limit_bytes"], 1024 ** 3,
             "launch plan virtual memory limit differs from frozen 4 GiB"),
        ]
        for key, path, value, message in mutations:
            with self.subTest(key=key, path=".".join(path)), \
                    tempfile.TemporaryDirectory() as folder:
                fx = make_fixture(folder)
                mutate_json(fx, key, path, value)
                with self.assertRaisesRegex(ValueError, message):
                    generate(fx)
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            plan = json.loads(fx["plan"].read_text(encoding="utf-8"))
            plan["fractions"] = plan["fractions"][:-1]
            write_json(fx["plan"], plan)
            with self.assertRaisesRegex(
                    ValueError, "launch plan fraction grid"):
                generate(fx)

    def test_run_stderr_stdout_model_mutations_refused(self):
        mutations = [
            (["status"], "accepted",
             "refused run must have solver_failed status"),
            (["returncode"], 0,
             "run solver returncode differs from recorded code 1"),
            (["returncode"], 2,
             "run solver returncode differs from recorded code 1"),
            (["error"], "compute process ended with code 2",
             "run refusal error text mismatch"),
            (["timed_out"], True, "run did not finish cleanly"),
            (["group_reaped"], False, "run did not finish cleanly"),
            (["interrupted_signal"], "SIGTERM",
             "run was interrupted by a signal"),
            (["simulation_sha256"], "0" * 64,
             "refused run must not carry a simulation SHA-256"),
            (["validation"], {"accepted": True},
             "refused run must not carry accepted validation"),
            (["timeout_requested_s"], 7000,
             "run timeout_requested_s differs from plan/attestation"),
            (["hard_timeout_s"], 7000,
             "run hard_timeout_s differs from timeout plus margin"),
            (["virtual_memory_limit_bytes"], 1024 ** 3,
             "run virtual memory limit differs from plan"),
            (["virtual_memory_limit_effective_bytes"], 5 * 1024 ** 3,
             "run effective virtual memory limit is out of range"),
            (["preflight", "memory", "required_bytes"], 1024 ** 3,
             "run preflight memory minimum/required below 4 GiB"),
            (["preflight", "memory", "minimum_required_bytes"], 1024 ** 3,
             "run preflight memory minimum/required below 4 GiB"),
            (["preflight", "memory", "effective_available_bytes"], 1024 ** 3,
             "run preflight effective available below required"),
            (["preflight", "memory", "swap_excluded"], False,
             "run preflight memory must exclude swap"),
            (["preflight", "memory", "margin_ok"], False,
             "run preflight memory margin not ok"),
            (["preflight", "model_file_sha256"], "0" * 64,
             "run preflight model SHA-256 mismatch"),
            (["preflight", "static_under_lock",
              "input_model_matches_frozen_sha"], False,
             "run static preflight input identity mismatch"),
            (["preflight", "static_under_lock", "model", "sha256"],
             "0" * 64,
             "run static preflight model mesh identity mismatch"),
            (["lock", "acquired"], False,
             "run lock was not acquired and passed to compute child"),
            (["lock", "fd_passed_to_compute_child"], False,
             "run lock was not acquired and passed to compute child"),
            (["input_sha256"], "0" * 64,
             "run input SHA-256 differs from plan/attestation"),
            (["binary_sha256"], "0" * 64,
             "run binary SHA-256 differs from plan/attestation"),
            (["stdout_sha256"], "0" * 64,
             "run stdout SHA-256 differs from durable stdout file"),
            (["stderr_sha256"], "0" * 64,
             "run stderr SHA-256 differs from durable stderr file"),
        ]
        for path, value, message in mutations:
            with self.subTest(path=".".join(path), value=value), \
                    tempfile.TemporaryDirectory() as folder:
                fx = make_fixture(folder)
                mutate_json(fx, "run", path, value)
                with self.assertRaisesRegex(ValueError, message):
                    generate(fx)

        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            fx["stdout"].write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError,
                                        "run stdout must be empty"):
                generate(fx)
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            fx["model"].write_bytes(fx["model"].read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError,
                                        "model.txt SHA-256 differs"):
                generate(fx)

        stderr_mutations = [
            (b"", "stderr diagnostic does not match"),
            (REAL_STDERR.replace(b"fraction 1.0", b"fraction 0.5"),
             "stderr failure fraction differs from 1.0"),
            (REAL_STDERR.replace(b"iteration 50", b"iteration 49"),
             "stderr iteration differs from 50"),
            (REAL_STDERR.replace(b"Newton 50", b"Newton 49"),
             "stderr Newton count differs from 50"),
            (REAL_STDERR.replace(b"1.1690266600430535e-10",
                                 b"1.2e-10"),
             "stderr residual differs from the recorded refusal"),
            (REAL_STDERR.replace(b"3.4741692433809243e-10",
                                 b"3.5e-10"),
             "stderr before-allowance residual differs from the recorded refusal"),
            (REAL_STDERR.replace(b"did not converge", b"converged"),
             "stderr diagnostic does not match"),
        ]
        for stderr_bytes, message in stderr_mutations:
            with self.subTest(message=message), \
                    tempfile.TemporaryDirectory() as folder:
                fx = make_fixture(folder)
                fx["stderr"].write_bytes(stderr_bytes)
                mutate_json(fx, "run", ["stderr_sha256"],
                            sha_bytes(stderr_bytes))
                with self.assertRaisesRegex(ValueError, message):
                    generate(fx)

    def test_historical_proof_mutations_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            proof1_copy = Path(folder) / "bisect1_proof.json"
            proof1_copy.write_bytes((HERE / "bisect1_proof.json").read_bytes())
            original = generator.generate_bisect3_refusal(
                fx["attestation"], fx["run"], fx["stderr"], fx["stdout"],
                fx["model"], expected_pilot_commit=PILOT_COMMIT,
                launch_plan_path=fx["plan"],
                bisect1_proof_path=proof1_copy)
            self.assertEqual(original["historical_proofs"]["bisect1"]["sha256"],
                             generator.HISTORICAL_BISECT1_PROOF_SHA256)
        with tempfile.TemporaryDirectory() as folder:
            fx = make_fixture(folder)
            proof1_copy = Path(folder) / "bisect1_proof.json"
            proof1_copy.write_bytes((HERE / "bisect1_proof.json").read_bytes()
                                    + b" ")
            with self.assertRaisesRegex(
                    ValueError,
                    "historical bisect-1 proof SHA-256 differs from pinned"):
                generate(fx, bisect1_proof_path=proof1_copy)

        def proof_mutation(path_name, mutator, message, *, target=2):
            with self.subTest(path=path_name), \
                    tempfile.TemporaryDirectory() as folder:
                fx = make_fixture(folder)
                source = HERE / path_name
                target_path = Path(folder) / path_name
                data = json.loads(source.read_text(encoding="utf-8"))
                mutator(data)
                write_json(target_path, data)
                new_sha = sha_file(target_path)
                if target == 1:
                    proof2_copy = Path(folder) / "bisect2_proof.json"
                    data2 = json.loads((HERE / "bisect2_proof.json").read_text(
                        encoding="utf-8"))
                    data2["provenance"]["bisect1_proof_sha256"] = new_sha
                    write_json(proof2_copy, data2)
                    kwargs = {
                        "bisect1_proof_path": target_path,
                        "bisect2_proof_path": proof2_copy,
                        "historical_proof_hashes": (
                            new_sha, sha_file(proof2_copy))}
                else:
                    hashes = (generator.HISTORICAL_BISECT1_PROOF_SHA256,
                              new_sha)
                    kwargs = {"bisect2_proof_path": target_path,
                              "historical_proof_hashes": hashes}
                with self.assertRaisesRegex(ValueError, message):
                    generate(fx, **kwargs)

        proof_mutation(
            "bisect1_proof.json",
            lambda p: p.__setitem__("schema", "wrong"),
            "historical bisect-1 proof schema mismatch", target=1)
        proof_mutation(
            "bisect1_proof.json",
            lambda p: p["provenance"].__setitem__("run_status", "refused"),
            "bisect-1 proof does not record an accepted code-0 run", target=1)
        proof_mutation(
            "bisect1_proof.json",
            lambda p: p["prefix_up_to_0_90"].__setitem__(
                "comparison_pass", False),
            "bisect-1 prefix up to 0.90 is not exact", target=1)
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["provenance"].__setitem__(
                "bisect1_proof_sha256", "0" * 64),
            "historical bisect-1 proof SHA-256 differs from bisect-2 proof")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["prefix_up_to_0_90"].__setitem__(
                "vs_reference_pass", False),
            "bisect-2 prefix up to 0.90 is not exact")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["localization_only"].__setitem__("target_reached",
                                                         True),
            "bisect-2 localization scope mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["localization_only"]["dominant_drop"].__setitem__(
                "before_fraction", 0.9),
            "bisect-2 last localization interval mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["global_first_pair_failure"].__setitem__(
                "definitive_global_criteria_failure", False),
            "bisect-2 proof does not preserve definitive global failure")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["global_first_pair_failure"]["first_pair"].__setitem__(
                "stability_pass", True),
            "bisect-2 first-pair failure mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["global_first_pair_failure"].__setitem__(
                "missing_levels", []),
            "bisect-2 proof level inventory mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["pair_bisect1_to_bisect2"].__setitem__(
                "stability_pass", True),
            "bisect-1 to bisect-2 pair failure mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["conclusion"].__setitem__("missing_bisect3", False),
            "bisect-2 conclusion mismatch")
        proof_mutation(
            "bisect2_proof.json",
            lambda p: p["provenance"].__setitem__("run_status", "refused"),
            "bisect-2 proof does not record an accepted code-0 run")


if __name__ == "__main__":
    unittest.main()
