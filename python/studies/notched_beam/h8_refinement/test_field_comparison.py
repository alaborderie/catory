"""Offline tests for the h8 field comparator, compact proof and bisect-2 plan."""

import copy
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
import field_comparison as fields  # noqa: E402


def symmetric_mesh():
    points = [[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0],
              [-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]
    cells = [[0, 1, 4], [0, 4, 3], [1, 2, 4], [2, 5, 4]]
    return points, cells


def raw_output(steps):
    lines = ["# at2_step id fraction alternations linear_iterations sweeps "
             "mechanical_residual damage_residual elastic_J fracture_J total_J",
             "# at2_node step node damage ux_m uy_m rx_N ry_N",
             "# at2_element step element mean_g"]
    for step in steps:
        fraction = step["fraction"]
        lines.append(
            f"at2_step {step['step']} {fraction!r} 2 3 4 1e-12 1e-11 "
            f"{step['elastic_J']!r} {step['fracture_J']!r} "
            f"{step['total_J']!r}")
        for node in range(6):
            lines.append(
                f"at2_node {step['step']} {node + 1} "
                f"{step['damage'][node]!r} {step['ux'][node]!r} "
                f"{step['uy'][node]!r} {step['rx'][node]!r} "
                f"{step['ry'][node]!r}")
        for cell in range(4):
            lines.append(
                f"at2_element {step['step']} {cell + 1} "
                f"{step['mean_g'][cell]!r}")
    return "\n".join(lines) + "\n"


def field_step(step_id, fraction, damage, mean_g, *, ux=None, uy=None,
               rx=None, ry=None, elastic=0.01, fracture=0.02):
    return {
        "step": step_id, "fraction": fraction,
        "damage": list(damage), "mean_g": list(mean_g),
        "ux": [0.0] * 6 if ux is None else list(ux),
        "uy": [0.0] * 6 if uy is None else list(uy),
        "rx": [0.0] * 6 if rx is None else list(rx),
        "ry": [0.0] * 6 if ry is None else list(ry),
        "elastic_J": elastic, "fracture_J": fracture,
        "total_J": elastic + fracture}


class ReflectionBijectionTest(unittest.TestCase):
    def test_bijections_and_orientation(self):
        points, cells = symmetric_mesh()
        maps = fields.build_reflection_maps(points, cells)
        self.assertEqual(maps["node_map"], [2, 1, 0, 5, 4, 3])
        self.assertEqual(maps["cell_map"], [2, 3, 0, 1])
        self.assertTrue(maps["node_bijective"])
        self.assertTrue(maps["cell_bijective"])
        self.assertTrue(maps["involution"])
        self.assertTrue(maps["orientation_flipped"])

    def test_rejects_broken_coordinate_or_element_bijections(self):
        points, cells = symmetric_mesh()
        missing = copy.deepcopy(points)
        missing[0][0] = -1.1
        with self.assertRaisesRegex(ValueError, "not closed"):
            fields.build_reflection_maps(missing, cells)
        duplicate = copy.deepcopy(points)
        duplicate[1] = list(duplicate[0])
        with self.assertRaisesRegex(ValueError, "duplicate coordinate"):
            fields.build_reflection_maps(duplicate, cells)
        duplicate_cell = copy.deepcopy(cells)
        duplicate_cell[1] = list(duplicate_cell[0])
        with self.assertRaisesRegex(ValueError, "duplicate element"):
            fields.build_reflection_maps(points, duplicate_cell)
        missing_cell = copy.deepcopy(cells)
        missing_cell.pop()
        with self.assertRaisesRegex(ValueError, "reflected element is missing"):
            fields.build_reflection_maps(points, missing_cell)
        orientation = copy.deepcopy(cells)
        orientation[0] = [4, 1, 0]
        with self.assertRaisesRegex(ValueError, "counter-clockwise"):
            fields.build_reflection_maps(points, orientation)


class FieldComparisonTest(unittest.TestCase):
    def setUp(self):
        self.points, self.cells = symmetric_mesh()
        reference_damage = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        reference_mean_g = [0.8, 0.7, 0.6, 0.5]
        mirror_nodes = [2, 1, 0, 5, 4, 3]
        mirror_cells = [2, 3, 0, 1]
        candidate_damage = [reference_damage[mirror_nodes[i]]
                            for i in range(6)]
        candidate_mean_g = [reference_mean_g[mirror_cells[i]]
                            for i in range(4)]
        self.steps = {
            "reference": [
                field_step(1, 0.05, reference_damage, reference_mean_g,
                           elastic=0.01, fracture=0.02),
                field_step(2, 0.90, reference_damage, reference_mean_g,
                           elastic=0.02, fracture=0.03)],
            "candidate": [
                field_step(1, 0.05, candidate_damage, candidate_mean_g,
                           elastic=0.01, fracture=0.02),
                field_step(2, 0.50, candidate_damage, candidate_mean_g,
                           elastic=0.02, fracture=0.03),
                field_step(3, 0.90, candidate_damage, candidate_mean_g,
                           elastic=0.02, fracture=0.03)]}
        self.reference_text = raw_output(self.steps["reference"])
        self.candidate_text = raw_output(self.steps["candidate"])

    def test_parser_and_direct_vs_mirrored_fields(self):
        reference_steps = fields.parse_plane_fields(
            self.reference_text, 6, 4)
        candidate_steps = fields.parse_plane_fields(
            self.candidate_text, 6, 4)
        self.assertEqual(len(reference_steps), 2)
        self.assertEqual(len(candidate_steps), 3)
        result = fields.compare_field_steps(
            reference_steps, candidate_steps, self.points, self.cells,
            platen_nodes=[1])
        self.assertEqual(result["common_fraction_count"], 2)
        self.assertEqual(result["common_fractions"], [0.05, 0.9])
        damage = result["field_maxima"]["damage"]
        self.assertAlmostEqual(damage["direct"]["value"], 0.2)
        self.assertAlmostEqual(damage["mirrored"]["value"], 0.0)
        mean_g = result["field_maxima"]["mean_g"]
        self.assertAlmostEqual(mean_g["direct"]["value"], 0.2)
        self.assertAlmostEqual(mean_g["mirrored"]["value"], 0.0)
        self.assertTrue(
            result["prefix_0_90"]["all_local_direct_exact_equal"] is False)
        self.assertEqual(result["prefix_0_90"]["fraction_count"], 2)

    def test_parser_and_comparison_reject_mutations(self):
        truncated = raw_output([self.steps["reference"][0]]).replace(
            "at2_element 1 4 0.5\n", "")
        with self.assertRaisesRegex(ValueError, "incomplete element"):
            fields.parse_plane_fields(truncated, 6, 4)
        bad_number = self.reference_text.replace("0.1", "nan", 1)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            fields.parse_plane_fields(bad_number, 6, 4)
        bad_keyword = self.reference_text + "mystery 1 2\n"
        with self.assertRaisesRegex(ValueError, "unexpected output keyword"):
            fields.parse_plane_fields(bad_keyword, 6, 4)
        bad_damage = self.reference_text.replace("0.1", "1.1", 1)
        with self.assertRaisesRegex(ValueError, "damage outside"):
            fields.parse_plane_fields(bad_damage, 6, 4)
        reference_steps = fields.parse_plane_fields(
            self.reference_text, 6, 4)
        candidate_steps = fields.parse_plane_fields(
            self.candidate_text, 6, 4)
        candidate_steps[0]["damage"][0] += 0.01
        result = fields.compare_field_steps(
            reference_steps, candidate_steps, self.points, self.cells,
            platen_nodes=[1])
        self.assertGreater(
            result["maxima"]["damage_mirrored_max_abs"]["value"], 0.0)
        truncated_step = copy.deepcopy(candidate_steps)
        truncated_step[0]["damage"] = truncated_step[0]["damage"][:-1]
        with self.assertRaisesRegex(ValueError, "field length differs"):
            fields.compare_field_steps(
                reference_steps, truncated_step, self.points, self.cells,
                platen_nodes=[1])
        modified = copy.deepcopy(candidate_steps)
        modified[0]["fraction"] = 0.06
        modified[1]["fraction"] = 0.7
        modified[2]["fraction"] = 0.8
        with self.assertRaisesRegex(ValueError, "no common load fraction"):
            fields.compare_field_steps(
                reference_steps, modified, self.points, self.cells,
                platen_nodes=[1])


    def test_nonzero_ux_and_rx_mirror_sign_and_translation_removal(self):
        points, cells = symmetric_mesh()
        mirror_nodes = [2, 1, 0, 5, 4, 3]
        reference_ux = [0.0, 0.1, 0.4, 0.0, 0.2, 0.5]
        reference_rx = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0]
        reference_uy = [0.0, 0.02, 0.03, 0.04, 0.05, 0.06]
        reference_ry = [10.0, -20.0, 30.0, -40.0, 50.0, -60.0]
        offset = 0.03
        candidate_ux = [
            -reference_ux[mirror_nodes[i]] + offset for i in range(6)]
        candidate_rx = [
            -reference_rx[mirror_nodes[i]] for i in range(6)]
        candidate_uy = [
            reference_uy[mirror_nodes[i]] for i in range(6)]
        candidate_ry = [
            reference_ry[mirror_nodes[i]] for i in range(6)]
        reference_step = field_step(
            1, 0.95, [0.1] * 6, [0.5] * 4,
            ux=reference_ux, uy=reference_uy,
            rx=reference_rx, ry=reference_ry)
        candidate_step = field_step(
            1, 0.95, [0.1] * 6, [0.5] * 4,
            ux=candidate_ux, uy=candidate_uy,
            rx=candidate_rx, ry=candidate_ry)
        result = fields.compare_field_steps(
            [reference_step], [candidate_step], points, cells,
            platen_nodes=[1], support_nodes=(0, 2))
        self.assertGreater(result["field_maxima"]["ux"]["direct"]["value"], 0.0)
        self.assertAlmostEqual(
            abs(result["field_maxima"]["ux"]["mirrored"]["value"]), offset)
        self.assertAlmostEqual(
            result["maxima"]["ux_mirrored_translation_removed_max_abs"][
                "value"], 0.0)
        self.assertGreater(result["field_maxima"]["rx"]["direct"]["value"], 0.0)
        self.assertAlmostEqual(
            result["field_maxima"]["rx"]["mirrored"]["value"], 0.0)
        self.assertAlmostEqual(
            result["field_maxima"]["uy"]["mirrored"]["value"], 0.0)
        self.assertAlmostEqual(
            result["field_maxima"]["ry"]["mirrored"]["value"], 0.0)
        self.assertNotEqual(
            result["field_maxima"]["ux"]["mirrored"]["value"], 0.0)
        self.assertEqual(result["support_reference_nodes"],
                         {"left_x_fixed": 0, "right_y_fixed": 2})

    def test_record_and_compare_cli_read_files_and_refuse_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            missing = root / "missing.json"
            self.assertEqual(fields.main([
                "compare", "--reference", str(missing),
                "--candidate", str(missing)]), 2)
            summary = root / "summary.json"
            run = root / "run.json"
            simulation = root / "simulation.json"
            reference = root / "reference.txt"
            candidate = root / "candidate.txt"
            output = root / "proof.json"
            for path in (summary, run, simulation):
                path.write_text("{}", encoding="utf-8")
            reference.write_text("not plane output\n", encoding="utf-8")
            candidate.write_text("not plane output\n", encoding="utf-8")
            self.assertEqual(fields.main([
                "record", "--summary", str(summary), "--run", str(run),
                "--simulation", str(simulation),
                "--reference-raw", str(reference),
                "--candidate-raw", str(candidate),
                "--output", str(output)]), 2)
            self.assertFalse(output.exists())
            bad_raw = root / "bad.txt"
            bad_raw.write_text("mystery 1 2 3\n", encoding="utf-8")
            self.assertEqual(fields.main([
                "compare", "--reference", str(bad_raw),
                "--candidate", str(bad_raw)]), 2)


class RecordedProofAndPlanTest(unittest.TestCase):
    def test_compact_proof_values_and_no_raw_or_private_data(self):
        text = (HERE / "bisect1_proof.json").read_text(encoding="utf-8")
        proof = json.loads(text)
        self.assertNotIn('"history"', text)
        self.assertEqual(proof["schema"], "h8_bisect1_offline_review_v1")
        self.assertTrue(proof["prefix_up_to_0_90"]["comparison_pass"])
        self.assertTrue(
            proof["prefix_up_to_0_90"]["all_max_abs_differences_zero"])
        self.assertEqual(
            proof["prefix_up_to_0_90"]["fraction_count"], 18)
        self.assertEqual(
            proof["local_field_comparison"]["post_drop_common_fractions"],
            [0.95, 1.0])
        self.assertEqual(
            proof["local_field_comparison"]["candidate_only_fractions"],
            [0.925])
        self.assertNotIn(
            0.925, proof["local_field_comparison"]["common_fractions"])
        self.assertIn("only because bisect-2",
                      proof["prefix_up_to_0_90"]["distinction"])
        self.assertTrue(
            proof["successive_pair_reference_to_bisect1"]["bracket_nested"])
        self.assertFalse(
            proof["successive_pair_reference_to_bisect1"]["stability_pass"])
        self.assertFalse(
            proof["successive_pair_reference_to_bisect1"]["convergence_pass"])
        stability_fail = proof["successive_pair_reference_to_bisect1"][
            "stability_failing_fields"]
        self.assertAlmostEqual(
            stability_fail["work_gap_J"]["max_relative_difference"],
            0.25235959055605023)
        self.assertEqual(stability_fail["work_gap_J"]["violations"], 2)
        amplitude = proof["successive_pair_reference_to_bisect1"]["amplitude"]
        self.assertAlmostEqual(amplitude["relative_difference"],
                               0.020064639703871567)
        self.assertFalse(amplitude["convergence_pass"])
        convergence_fail = proof["successive_pair_reference_to_bisect1"][
            "convergence_failing_fields"]
        self.assertAlmostEqual(
            convergence_fail["work_trapezoid_J"]["max_relative_difference"],
            0.010925804759567155)
        self.assertAlmostEqual(
            convergence_fail["work_gap_J"]["max_relative_difference"],
            0.25235959055605023)
        self.assertFalse(proof["frozen_verdict"]["global_pass"])
        self.assertTrue(
            proof["frozen_verdict"]["definitive_global_criteria_failure"])
        self.assertEqual(proof["levels"]["missing"],
                         ["bisect-2", "bisect-3"])
        self.assertFalse(
            proof["provenance"]["pilot_commit_recorded_in_run_json"])
        self.assertEqual(
            proof["provenance"]["input_sha256"],
            study.LEVEL_INPUT_SHA256["bisect-1"])
        fields_proof = proof["local_field_comparison"]
        self.assertTrue(fields_proof["mesh_reflection"]["node_bijective"])
        self.assertTrue(fields_proof["mesh_reflection"]["cell_bijective"])
        self.assertTrue(fields_proof["prefix_0_90"]["all_local_direct_exact_equal"])
        self.assertEqual(fields_proof["prefix_0_90"]["fraction_count"], 18)
        self.assertAlmostEqual(
            fields_proof["field_maxima"]["damage"]["direct"]["value"],
            0.20794564009601435)
        self.assertAlmostEqual(
            fields_proof["field_maxima"]["damage"]["mirrored"]["value"],
            0.000348949219238337)
        self.assertAlmostEqual(
            fields_proof["field_maxima"]["mean_g"]["direct"]["value"],
            0.09980792780632586)
        self.assertAlmostEqual(
            fields_proof["field_maxima"]["mean_g"]["mirrored"]["value"],
            0.0003423304897294255)
        energy = proof["energy_and_drop_checks"]
        self.assertAlmostEqual(
            energy["bisect_drop_relative_percent"], 47.63570903797721)
        self.assertAlmostEqual(
            energy["bisect_final"]["work_gap_J"] * 1000.0, 1.3225475177227747)
        self.assertAlmostEqual(
            energy["bisect_final"]["gap_rel_stored"] * 100.0, 3.345966375468529)
        self.assertAlmostEqual(
            energy["bisect_final"]["gap_rel_work"] * 100.0, 3.2376361582533604)
        self.assertGreater(energy["quadrature_share_of_gap_change"], 0.999)
        opus = proof["opus_findings"]
        self.assertEqual(opus["post_drop_common_fractions"], [0.95, 1.0])
        self.assertTrue(opus["zero_nine_two_five_never_a_common_difference"])
        self.assertAlmostEqual(opus["ux_raw_mirrored_max_abs"],
                               4.2360106804815325e-05)
        self.assertAlmostEqual(
            opus["ux_mirror_translation_removed_max_abs"],
            7.06772565213493e-10)
        self.assertAlmostEqual(opus["ux_mirror_translation_max_abs_m"],
                               4.2359938078312626e-05)
        self.assertIn("fixed-x left support",
                      opus["ux_mirror_translation_explanation"])
        self.assertTrue(proof["opus_findings"]["eighteen_steps_identical"])
        self.assertTrue(
            proof["opus_findings"]["variation_mainly_quadrature"])
        self.assertFalse(proof["conclusion"][
            "stability_or_convergence_or_validation_claimed"])
        self.assertFalse(proof["conclusion"]["thresholds_or_protocol_modified"])

    def test_bisect2_localization_plan_matches_frozen_plan(self):
        plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
        bisect2 = json.loads(
            (HERE / "bisect2_plan.json").read_text(encoding="utf-8"))
        text = json.dumps(bisect2)
        self.assertNotIn('"history"', text)
        self.assertEqual(bisect2["status"], "prepared_not_launched")
        self.assertEqual(bisect2["level"], "bisect-2")
        self.assertEqual(bisect2["steps"], 23)
        self.assertEqual(bisect2["fractions"],
                         [round(f, 12) for f in study.NESTED_GRIDS["bisect-2"]])
        self.assertEqual(bisect2["input_sha256"],
                         study.LEVEL_INPUT_SHA256["bisect-2"])
        self.assertEqual(bisect2["archive"]["sha256"],
                         "842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859")
        self.assertEqual(bisect2["binary"]["sha256"],
                         study.H8_SOLVER_SHA256)
        self.assertEqual(bisect2["launch"]["launch_count"], 1)
        self.assertTrue(bisect2["launch"]["no_retry"])
        self.assertEqual(bisect2["launch"]["timeout_requested_s"], 7200)
        self.assertEqual(
            bisect2["launch"]["memory_preflight"]["minimum_bytes"],
            study.MEMORY_MINIMUM_REQUIRED_BYTES)
        self.assertEqual(bisect2["launch"]["virtual_memory_limit_bytes"],
                         study.SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES)
        self.assertFalse(bisect2["frozen_protocol"]["thresholds_modified"])
        plan_sha = __import__("hashlib").sha256(
            (HERE / "plan.json").read_bytes()).hexdigest()
        self.assertEqual(
            bisect2["frozen_protocol"]["plan_sha256"], plan_sha)
        self.assertIn("pilot_commit",
                      bisect2["launch_attestation_proposal"]["required_fields"])
        self.assertIn("operator",
                      bisect2["launch_attestation_proposal"]["required_fields"])
        self.assertTrue(
            bisect2["launch_attestation_proposal"]["not_part_of_run_json"])
        self.assertIn(".attestation.json",
                      bisect2["launch_attestation_proposal"][
                          "external_attestation_rule"])
        self.assertIn(" attest ",
                      bisect2["launch"]["attestation_command_template"])
        self.assertIn("operator_definition",
                      bisect2["launch_attestation_proposal"])
        self.assertFalse(
            bisect2["localization_only"][
                "target_grid_resolution_reached_at_this_level"])
        self.assertEqual(
            bisect2["frozen_protocol"]["target_grid_resolution"],
            study.TARGET_GRID_RESOLUTION)
        self.assertEqual(plan["nested_levels"][2]["level"], "bisect-2")


class AttestationTest(unittest.TestCase):
    def make_fixture(self, root):
        repo = root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True,
                       capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email",
                        "fixture.invalid"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name",
                        "Test"], check=True)
        pilot = repo / "pilot.py"
        pilot.write_text("# pilot source\n", encoding="utf-8")
        frozen = repo / "plan.json"
        frozen.write_text('{"frozen": true}\n', encoding="utf-8")
        assets = root / "assets"
        assets.mkdir()
        archive = assets / "archive.zip"
        archive.write_bytes(b"dummy-archive-bytes")
        binary = assets / "plane"
        binary.write_bytes(b"dummy-binary-bytes")
        binary.chmod(0o755)
        plan_obj = {
            "schema": "h8_bisect2_localization_plan_v1",
            "status": "prepared_not_launched",
            "level": "bisect-2",
            "input_sha256": study.LEVEL_INPUT_SHA256["bisect-2"],
            "archive": {"sha256": fields._sha256_bytes(
                archive.read_bytes())},
            "binary": {"sha256": fields._sha256_bytes(
                binary.read_bytes())},
            "baseline": {
                "file_sha256": study.H8_DIRECT_SHA256,
                "canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256},
            "frozen_protocol": {
                "plan_sha256": fields._sha256_bytes(frozen.read_bytes()),
                "thresholds_modified": False},
            "launch": {"timeout_requested_s": 7200}}
        launch = repo / "launch_plan.json"
        launch.write_text(json.dumps(plan_obj), encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True,
                       capture_output=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"],
                       check=True, capture_output=True)
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
        evidence = root / "evidence"
        evidence.mkdir()
        work = evidence / "run1"
        return {
            "repo": repo, "pilot": pilot, "frozen": frozen,
            "archive": archive, "binary": binary, "launch": launch,
            "work": work, "evidence": evidence, "head": head,
            "plan": plan_obj}

    def test_attestation_external_exclusive_git_and_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fx = self.make_fixture(root)
            with patch.object(study, "REPO_ROOT", fx["repo"]):
                result = study.attest_launch(
                    fx["work"], operator="alice", level="bisect-2",
                    archive=fx["archive"], binary=fx["binary"],
                    repo_root=fx["repo"], pilot_source=fx["pilot"],
                    frozen_plan=fx["frozen"], launch_plan=fx["launch"])
            attestation_path = Path(
                str(fx["work"]) + ".attestation.json")
            self.assertFalse(fx["work"].exists())
            self.assertTrue(attestation_path.is_file())
            stored = json.loads(attestation_path.read_text("utf-8"))
            self.assertEqual(stored, result)
            self.assertEqual(stored["operator"], "alice")
            self.assertEqual(stored["pilot_commit"], fx["head"])
            self.assertTrue(stored["git_worktree_clean"])
            self.assertEqual(stored["level"], "bisect-2")
            self.assertEqual(stored["archive_sha256"],
                             fields._sha256_bytes(fx["archive"].read_bytes()))
            self.assertEqual(stored["binary_sha256"],
                             fields._sha256_bytes(fx["binary"].read_bytes()))
            self.assertEqual(stored["launch_plan_sha256"],
                             fields._sha256_bytes(fx["launch"].read_bytes()))
            self.assertEqual(stored["frozen_plan_sha256"],
                             fields._sha256_bytes(fx["frozen"].read_bytes()))
            self.assertEqual(stored["input_sha256"],
                             study.LEVEL_INPUT_SHA256["bisect-2"])
            self.assertTrue(stored["work_dir_absent_at_attestation"])
            self.assertTrue(
                stored["attestation_external_to_fresh_work_dir"])
            self.assertIn("--levels", stored["command"])
            self.assertIn("bisect-2", stored["command"])
            self.assertEqual(stored["timeout_requested_s"], 7200.0)

    def test_attestation_refuses_existing_dirty_and_mismatches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fx = self.make_fixture(root)
            with patch.object(study, "REPO_ROOT", fx["repo"]):
                # Existing work directory refused without creating attestation.
                fx["work"].mkdir()
                with self.assertRaisesRegex(study.RunRefused, "fresh work"):
                    study.attest_launch(
                        fx["work"], operator="alice", level="bisect-2",
                        archive=fx["archive"], binary=fx["binary"],
                        repo_root=fx["repo"], pilot_source=fx["pilot"],
                        frozen_plan=fx["frozen"], launch_plan=fx["launch"])
                self.assertFalse(Path(
                    str(fx["work"]) + ".attestation.json").exists())
                # Existing external attestation is not overwritten.
                work2 = fx["evidence"] / "run2"
                att2 = Path(str(work2) + ".attestation.json")
                att2.write_text("keep", encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "attestation path already exists"):
                    study.attest_launch(
                        work2, operator="alice", level="bisect-2",
                        archive=fx["archive"], binary=fx["binary"],
                        repo_root=fx["repo"], pilot_source=fx["pilot"],
                        frozen_plan=fx["frozen"], launch_plan=fx["launch"])
                self.assertEqual(att2.read_text("utf-8"), "keep")
                # Empty operator and mismatched identities.
                with self.assertRaisesRegex(study.RunRefused, "operator"):
                    study.attest_launch(
                        fx["evidence"] / "run3", operator="  ",
                        level="bisect-2", archive=fx["archive"],
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=fx["launch"])
                with self.assertRaisesRegex(
                        study.RunRefused, "level differs"):
                    study.attest_launch(
                        fx["evidence"] / "run4", operator="alice",
                        level="bisect-1", archive=fx["archive"],
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=fx["launch"])
                wrong_archive = root / "assets" / "wrong.zip"
                wrong_archive.write_bytes(b"wrong")
                with self.assertRaisesRegex(
                        study.RunRefused, "archive SHA-256"):
                    study.attest_launch(
                        fx["evidence"] / "run5", operator="alice",
                        level="bisect-2", archive=wrong_archive,
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=fx["launch"])
                wrong_binary = root / "assets" / "wrong_plane"
                wrong_binary.write_bytes(b"wrong")
                wrong_binary.chmod(0o755)
                with self.assertRaisesRegex(
                        study.RunRefused, "binary SHA-256"):
                    study.attest_launch(
                        fx["evidence"] / "run6", operator="alice",
                        level="bisect-2", archive=fx["archive"],
                        binary=wrong_binary, repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=fx["launch"])
                wrong_frozen = root / "wrong_plan.json"
                wrong_frozen.write_text('{"frozen": false}\n', encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "frozen plan SHA-256"):
                    study.attest_launch(
                        fx["evidence"] / "run7", operator="alice",
                        level="bisect-2", archive=fx["archive"],
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=wrong_frozen,
                        launch_plan=fx["launch"])
                modified_plan = copy.deepcopy(fx["plan"])
                modified_plan["frozen_protocol"]["thresholds_modified"] = True
                bad_launch = fx["repo"] / "bad_plan.json"
                bad_launch.write_text(json.dumps(modified_plan),
                                      encoding="utf-8")
                with self.assertRaisesRegex(
                        study.RunRefused, "preserve frozen thresholds"):
                    study.attest_launch(
                        fx["evidence"] / "run8", operator="alice",
                        level="bisect-2", archive=fx["archive"],
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=bad_launch)
                # Dirty git worktree refused.
                (fx["repo"] / "dirty.tmp").write_text("dirty", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not clean"):
                    study.attest_launch(
                        fx["evidence"] / "run9", operator="alice",
                        level="bisect-2", archive=fx["archive"],
                        binary=fx["binary"], repo_root=fx["repo"],
                        pilot_source=fx["pilot"], frozen_plan=fx["frozen"],
                        launch_plan=fx["launch"])
            for name in ("run3", "run4", "run5", "run6", "run7", "run8", "run9"):
                self.assertFalse(Path(
                    str(fx["evidence"] / name) + ".attestation.json").exists())


if __name__ == "__main__":
    unittest.main()
