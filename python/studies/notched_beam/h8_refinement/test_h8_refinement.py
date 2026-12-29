"""Offline tests for the nested Ep121 h8 step-refinement pilot.

No solver, archive, private path or shared real lock is used.  Temporary
files, fake solver commands and a temporary lock path are doubles only.
"""

import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
REPO_PYTHON = HERE.parents[2]
for _path in (str(HERE), str(STUDY), str(REPO_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import catory  # noqa: E402
from mesh_writer import write_mesh  # noqa: E402
import h8_refinement as study  # noqa: E402


def load_h8_mesh():
    dims = {k: v for k, v in study.GEOMETRY.items() if k != "thickness"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "h8.msh"
        write_mesh(path, h=study.H8_M, platen_width=study.WIDTH_M, **dims)
        mesh, _ = catory.read_gmsh(path)
    return [list(p) for p in mesh.points], [list(c) for c in mesh.cells]


def synthetic_case(points, cells, level, *, drop=0.5, drop_at=0.935,
                   force_offset=0.0, drop_override=None,
                   drop_after=0.0, drop_after_at=0.975,
                   force_rate=100.0):
    grid = study.NESTED_GRIDS[level]
    driven = study.spatial._platen_nodes(points)
    base = {
        "specimen": study.SPECIMEN, "method": "direct", "spectral": True,
        "h_m": study.H8_M, "requested_width_m": study.WIDTH_M,
        "bilateral_loading": False, "driven_nodes": len(driven),
        "driven_span_m": 2.0 * max(abs(points[i][0]) for i in driven),
        "platen_nodes": driven, "at2": [study.GC, study.ELL, study.ETA],
        "geometry_m": dict(study.GEOMETRY),
        "points": points, "cells": cells}
    rows = []
    work = previous_travel = previous_force = 0.0
    for index, fraction in enumerate(grid, start=1):
        travel = study.TRAVEL_M * fraction
        force = 100.0 + force_rate * fraction + force_offset
        if fraction >= drop_at - 1e-12:
            force -= drop
        if drop_override is not None and fraction >= 0.95 - 1e-12:
            force -= drop_override
        if drop_after and fraction >= drop_after_at - 1e-12:
            force -= drop_after
        damage_value = min(1.0, 0.001 * fraction)
        field = [damage_value] * len(points)
        fracture = study.spatial.fracture_energy(base, field)
        elastic = 0.5 * force * travel
        work += (travel - previous_travel) * (force + previous_force) / 2.0
        rows.append({
            "travel_m": travel, "force_N": force, "cmod_m": 1.1 * travel,
            "left_N": force, "right_N": 0.0,
            "elastic_J": elastic, "fracture_J": fracture,
            "work_trapezoid_J": work,
            "work_gap_J": work - elastic - fracture,
            "force_imbalance_N": 0.0,
            "mechanical_residual": 1e-12, "damage_residual": 1e-11,
            "tensile_pad_N": 0.0, "pad_gap_m": [0.0] * len(driven),
            "max_damage": damage_value, "crown_damage": damage_value,
            "damage": field})
        previous_travel, previous_force = travel, force
    base["history"] = rows
    return base


class PlanAndInputTest(unittest.TestCase):
    def test_committed_plan_matches_module_and_thresholds(self):
        plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan, study.build_plan())
        self.assertEqual(plan["status"], "frozen_plan_no_measurement")
        self.assertEqual(
            [len(study.NESTED_GRIDS[name]) for name in study.NESTED_ORDER],
            [20, 21, 23, 27])
        criteria = plan["criteria"]
        self.assertTrue(criteria["fixed_before_measurement"])
        self.assertEqual(
            criteria["physical_protocol_unchanged"]["mechanical_residual_max"],
            1e-10)
        self.assertEqual(
            criteria["physical_protocol_unchanged"]["damage_residual_max"], 1e-9)
        self.assertEqual(
            criteria["diagnostic_comparison"]["relative_tolerances"],
            {"stability": 5e-2, "convergence": 1e-2})
        self.assertEqual(
            criteria["identity"]["level_input_sha256"],
            study.LEVEL_INPUT_SHA256)
        self.assertEqual(len(plan["historical_refusals_preserved"]), 2)
        self.assertNotIn("/tmp/", json.dumps(plan))

    def test_plan_rejects_broken_nesting_and_has_three_pairs(self):
        original = dict(study.NESTED_GRIDS)
        try:
            broken = dict(original)
            broken["bisect-1"] = tuple(
                frac for frac in original["bisect-1"] if frac != 0.925)
            study.NESTED_GRIDS.clear()
            study.NESTED_GRIDS.update(broken)
            with self.assertRaisesRegex(ValueError, "nested"):
                study._check_plan_geometry()
        finally:
            study.NESTED_GRIDS.clear()
            study.NESTED_GRIDS.update(original)
        self.assertEqual(
            [f"{a}->{b}" for a, b in zip(
                study.NESTED_ORDER, study.NESTED_ORDER[1:])],
            ["baseline->bisect-1", "bisect-1->bisect-2",
             "bisect-2->bisect-3"])

    def test_level_input_sha_frozen_and_actual_probe_capture(self):
        self.assertEqual(
            study.LEVEL_INPUT_SHA256["baseline"],
            "3dadf50680c8972ae4ad76986d9dc1ba19e7b2b11d17b03e240509e456c90f72")
        self.assertEqual(
            study.LEVEL_INPUT_SHA256["bisect-1"],
            "23e4ee2c520306390771ff975505de0b4df5f279e7e2585becfad447c8ffcadf")
        models = {}
        for level in study.NESTED_ORDER:
            model = study.generate_model(level=level)
            self.assertEqual(model["sha256"], study.LEVEL_INPUT_SHA256[level])
            self.assertEqual(
                hashlib.sha256(model["text"].encode("utf-8")).hexdigest(),
                study.LEVEL_INPUT_SHA256[level])
            models[level] = model
        self.assertEqual(models["baseline"]["nodes"], 4755)
        self.assertEqual(models["baseline"]["triangles"], 9144)
        captured = {}

        def fake_run_captured(*args, **kwargs):
            captured["name"] = args[0]
            captured["text"] = args[1]
            raise RuntimeError("captured input without running solver")

        import footprint
        for level in ("baseline", "bisect-1"):
            captured.clear()
            with patch("catory.engine.run_captured",
                       side_effect=fake_run_captured):
                with self.assertRaisesRegex(RuntimeError, "captured input"):
                    footprint.probe(
                        study.GEOMETRY, study.H8_M, study.WIDTH_M,
                        binary="plane-not-run", direct=True, spectral=True,
                        travel=study.TRAVEL_M,
                        fractions=study.NESTED_GRIDS[level],
                        at2=(study.GC, study.ELL, study.ETA), fields=True,
                        unilateral=True, align_pad=True)
            self.assertEqual(captured["name"], "plane")
            self.assertEqual(captured["text"], models[level]["text"])
            self.assertEqual(
                hashlib.sha256(captured["text"].encode("utf-8")).hexdigest(),
                study.LEVEL_INPUT_SHA256[level])
        with self.assertRaisesRegex(ValueError, "unknown level"):
            study.generate_model(level="unknown")

    def test_direct_solver_command_absolute_env_and_fresh_guards(self):
        self.assertEqual(
            study._solver_command(Path("/tmp/plane")),
            ["/tmp/plane", "--direct", "/dev/stdin"])
        self.assertEqual(
            study._child_env()["PYTHONPATH"], str(study.PYTHON_DIR))
        self.assertTrue(Path(study._child_env()["PYTHONPATH"]).is_absolute())
        with tempfile.TemporaryDirectory() as folder:
            completed = subprocess.run(
                [sys.executable, str(study.STUDY_DIR / "bending_path.py"),
                 "--help"], cwd=folder, env=study._child_env(),
                capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            existing = Path(folder) / "existing"
            existing.mkdir()
            sentinel = existing / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")
            with self.assertRaisesRegex(study.RunRefused, "fresh output"):
                study._create_fresh_dir(existing)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
            for levels in (["bisect-1", "bisect-2"], ["bisect-1", "bisect-1"]):
                fresh = Path(folder) / "never_created"
                with self.assertRaisesRegex(study.RunRefused, "exactly one"):
                    study.run_cases(
                        "archive.zip", "plane", fresh, levels,
                        lock_path=Path(folder) / "lock")
                self.assertFalse(fresh.exists())
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            study._check_work_dir(study.REPO_ROOT / "tmp-work")


class MemoryPreflightTest(unittest.TestCase):
    def _write_cgroup(self, node, *, max_value="max", high_value="max",
                      current=0):
        node.mkdir(parents=True, exist_ok=True)
        (node / "memory.max").write_text(str(max_value), encoding="utf-8")
        (node / "memory.high").write_text(str(high_value), encoding="utf-8")
        (node / "memory.current").write_text(str(current), encoding="utf-8")

    def _tree(self, root):
        (root / "cgroup.controllers").write_text("memory cpu\n", encoding="utf-8")
        for node in (root, root / "a", root / "a" / "b"):
            self._write_cgroup(node)
        return root

    def _meminfo(self, available_kib=8 * 1024 * 1024):
        return f"MemTotal: 8388608 kB\nMemAvailable: {available_kib} kB\n"

    def test_four_gib_minimum_and_all_ancestors(self):
        four_gib = 4 * 1024 ** 3
        self.assertEqual(study.MEMORY_MINIMUM_REQUIRED_BYTES, four_gib)
        self.assertEqual(study.MEMORY_REQUIRED_BYTES, four_gib)
        self.assertEqual(study.SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES, four_gib)
        with tempfile.TemporaryDirectory() as folder:
            root = self._tree(Path(folder))
            result = study.preflight_memory(
                meminfo_text=self._meminfo(),
                proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self.assertTrue(result["cgroup"]["cgroup_v2_verified"])
            self.assertEqual(result["cgroup_ancestors_checked"], 3)
            self.assertEqual(result["required_bytes"], four_gib)
            self.assertEqual(
                result["minimum_required_bytes"], four_gib)
            self.assertTrue(result["swap_excluded"])
            self.assertIn("170", result["estimate_measurements"]["basis"])
            self.assertIn("38360", result["estimate_measurements"]["basis"])
            self.assertIn("4 GiB", result["estimate_measurements"]["basis"])

    def test_two_gib_host_and_any_ancestor_below_four_gib_refuse(self):
        four_gib = 4 * 1024 ** 3
        with tempfile.TemporaryDirectory() as folder:
            root = self._tree(Path(folder))
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text=self._meminfo(available_kib=2 * 1024 * 1024),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            # Root ancestor headroom below 4 GiB, even with open children.
            (root / "memory.high").write_text(str(four_gib - 1), encoding="utf-8")
            with self.assertRaisesRegex(
                    study.memory_guard.PreflightError, "memory preflight refused"):
                study.preflight_memory(
                    meminfo_text=self._meminfo(),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self._write_cgroup(root)
            # Intermediate ancestor limit minus current below 4 GiB.
            (root / "a" / "memory.max").write_text(
                str(four_gib + 100), encoding="utf-8")
            (root / "a" / "memory.current").write_text("101", encoding="utf-8")
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text=self._meminfo(),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self._write_cgroup(root / "a")
            # Huge swap never rescues a restrictive limit.
            (root / "a" / "b" / "memory.swap.max").write_text(
                str(64 * 1024 ** 4), encoding="utf-8")
            (root / "a" / "b" / "memory.high").write_text(
                str(four_gib), encoding="utf-8")
            (root / "a" / "b" / "memory.current").write_text(
                "1", encoding="utf-8")
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text=self._meminfo(),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)

    def test_missing_or_malformed_cgroup_interface_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self._tree(Path(folder))
            (root / "a" / "memory.max").unlink()
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text=self._meminfo(),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "cgroup.controllers").write_text("memory\n", encoding="utf-8")
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text=self._meminfo(),
                    proc_cgroup_text="1::/legacy\n", cgroup_root=root)
            with self.assertRaises(study.memory_guard.PreflightError):
                study.preflight_memory(
                    meminfo_text="MemTotal: 1 kB\n",
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)


class BaselineAndComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points, cls.cells = load_h8_mesh()
        cls.baseline_data = study.load_h8_direct()
        cls.cases = {
            "baseline": cls.baseline_data,
            **{level: synthetic_case(cls.points, cls.cells, level)
               for level in study.RUNNABLE_LEVELS}}

    def test_baseline_file_and_canonical_sha_reread_offline(self):
        raw = study.H8_DIRECT_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), study.H8_DIRECT_SHA256)
        self.assertEqual(
            study._canonical_json_sha256(self.baseline_data),
            study.H8_DIRECT_CANONICAL_SHA256)
        summary = study.summarize_h8_direct(self.baseline_data)
        self.assertEqual(summary["n_steps"], 20)
        self.assertEqual(summary["peak"]["force_N"], 2398.3916386316478)
        drop = summary["dominant_drop"]
        self.assertEqual((drop["before_fraction"], drop["after_fraction"]),
                         (0.9, 0.95))
        self.assertAlmostEqual(drop["grid_resolution"], 0.05)
        mutated = copy.deepcopy(self.baseline_data)
        mutated["peak"]["force_N"] = 1.0
        with self.assertRaisesRegex(ValueError, "canonical JSON SHA"):
            study.validate_h8_direct(mutated)
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "h8_direct.json"
            changed.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "file SHA-256"):
                study.load_h8_direct(changed)

    def test_prefix_strict_floors_and_stability_convergence_wide_floors(self):
        fractions = [0.5]
        zero = {field: 0.0 for field in study.SCALAR_FIELDS}
        prev_rows = [dict(zero)]
        next_rows = [dict(zero, force_N=5e-4, cmod_m=5e-10, elastic_J=5e-7)]
        _, prefix_pass = study._compare_common(
            prev_rows, fractions, next_rows, fractions,
            abs_floor=None, rel_tol=study.PREFIX_REL)
        self.assertFalse(prefix_pass)
        metrics, _ = study._compare_common(
            prev_rows, fractions, next_rows, fractions,
            abs_floor=None, rel_tol=study.PREFIX_REL)
        for field in ("force_N", "cmod_m", "elastic_J"):
            self.assertFalse(metrics[field]["pass"], field)
        wide_metrics, wide_pass = study._compare_common(
            prev_rows, fractions, next_rows, fractions,
            abs_floor=True, rel_tol=0.0)
        self.assertTrue(wide_pass)
        for field in ("force_N", "cmod_m", "elastic_J"):
            self.assertTrue(wide_metrics[field]["pass"], field)
        above = [dict(zero, force_N=2e-3, cmod_m=2e-9, elastic_J=2e-6)]
        _, above_pass = study._compare_common(
            prev_rows, fractions, above, fractions,
            abs_floor=True, rel_tol=0.0)
        self.assertFalse(above_pass)

    def test_dominant_drop_whole_path_window_ties_absence_and_zero(self):
        fractions = [0.90, 0.925, 0.95, 0.975, 1.0]
        rows = [{"force_N": value}
                for value in (100.0, 99.99, 99.9, 50.0, 50.0)]
        drop = study.dominant_drop(rows, fractions)
        self.assertEqual(drop["before_fraction"], 0.95)
        self.assertFalse(drop["inside_window"])
        absent = study.dominant_drop(
            [{"force_N": 10.0 + i} for i in range(5)], fractions)
        self.assertEqual(absent["status"], "absent")
        self.assertIsNone(absent["relative_drop"])
        tie_rows = [{"force_N": value}
                    for value in (100.0, 90.0, 80.0, 70.0, 1000.0)]
        self.assertTrue(study.dominant_drop(tie_rows, fractions)["ambiguous"])
        zero_rows = [{"force_N": value}
                     for value in (0.0, -5.0, -5.0, -5.0, -5.0)]
        drop_zero = study.dominant_drop(zero_rows, fractions)
        self.assertTrue(drop_zero["present"])
        self.assertIsNone(drop_zero["relative_drop"])
        self.assertIsNone(study._safe_ratio(1.0, 0.0))

    def test_bisect3_tiny_window_drop_does_not_pass_localization(self):
        tiny = {"baseline": copy.deepcopy(self.baseline_data)}
        for name in study.RUNNABLE_LEVELS:
            tiny[name] = synthetic_case(
                self.points, self.cells, name, drop=0.01,
                drop_after=100.0, drop_after_at=0.975)
        report = study.build_report(tiny)
        self.assertEqual(
            report["cases"]["bisect-3"]["dominant_drop"]["before_fraction"],
            0.95)
        self.assertFalse(report["verdict"]["localization_pass"])
        self.assertFalse(report["verdict"]["global_pass"])

    def test_nested_report_with_real_baseline_keeps_three_pairs(self):
        cases = {
            "baseline": copy.deepcopy(self.baseline_data),
            **{level: synthetic_case(self.points, self.cells, level,
                                     drop=10.0, force_rate=1.0)
               for level in study.RUNNABLE_LEVELS}}
        report = study.build_report(cases)
        self.assertEqual(
            set(report["successive_comparisons"]),
            {"baseline->bisect-1", "bisect-1->bisect-2",
             "bisect-2->bisect-3"})
        self.assertEqual(
            report["cases"]["bisect-3"]["dominant_drop"]["grid_resolution"],
            0.00625)
        self.assertTrue(report["verdict"]["all_four_levels_present"])
        self.assertFalse(report["verdict"]["global_pass"])
        self.assertFalse(
            report["comparisons_vs_baseline"]["bisect-3"][
                "baseline_prefix_up_to_0_90"]["pass"])

    def test_synthetic_global_verdict_requires_all_three_pairs(self):
        summaries, rows_by = {}, {}
        for level in study.NESTED_ORDER:
            case = synthetic_case(self.points, self.cells, level,
                                  drop=1.0, force_rate=0.1)
            rows = case["history"]
            fractions = [row["travel_m"] / study.TRAVEL_M for row in rows]
            summaries[level] = study._summarize_core(rows, fractions)
            summaries[level]["level"] = level
            rows_by[level] = rows
        successive, prefix = {}, {}
        for prev, nxt in zip(study.NESTED_ORDER, study.NESTED_ORDER[1:]):
            successive[f"{prev}->{nxt}"] = study.compare_successive(
                summaries[prev], rows_by[prev], summaries[nxt], rows_by[nxt])
        base_fracs = [row["travel_m"] / study.TRAVEL_M
                      for row in rows_by["baseline"]]
        for level in study.RUNNABLE_LEVELS:
            _, pass_prefix = study._compare_common(
                rows_by["baseline"], base_fracs, rows_by[level],
                [row["travel_m"] / study.TRAVEL_M for row in rows_by[level]],
                abs_floor=None, rel_tol=study.PREFIX_REL,
                max_fraction=study.WINDOW_LOW)
            prefix[level] = {"pass": pass_prefix}
        evaluation = study._evaluate_verdict(summaries, successive, prefix)
        self.assertTrue(evaluation["verdict"]["localization_pass"])
        self.assertTrue(evaluation["verdict"]["stability_pass"])
        self.assertTrue(evaluation["verdict"]["convergence_pass"])
        self.assertTrue(evaluation["verdict"]["global_pass"])
        missing = dict(successive)
        missing["bisect-2->bisect-3"] = {
            "status": "missing_level", "stability_pass": False,
            "convergence_pass": False, "normalised_changes": None}
        evaluation = study._evaluate_verdict(
            {k: v for k, v in summaries.items() if k != "bisect-3"},
            missing, prefix)
        self.assertFalse(evaluation["verdict"]["global_pass"])

    def test_missing_level_and_amplitude_or_prefix_failure_fail_global(self):
        partial = {"baseline": copy.deepcopy(self.baseline_data),
                   "bisect-1": copy.deepcopy(self.cases["bisect-1"])}
        report = study.build_report(partial)
        self.assertFalse(report["verdict"]["all_four_levels_present"])
        self.assertFalse(report["verdict"]["global_pass"])
        changed = copy.deepcopy(self.cases)
        changed["bisect-2"] = synthetic_case(
            self.points, self.cells, "bisect-2", drop=0.9)
        report = study.build_report(changed)
        self.assertFalse(report["verdict"]["stability_pass"])
        self.assertFalse(report["verdict"]["global_pass"])
        shifted = copy.deepcopy(self.cases)
        shifted["bisect-1"] = synthetic_case(
            self.points, self.cells, "bisect-1", force_offset=1.0)
        report = study.build_report(shifted)
        self.assertFalse(
            report["comparisons_vs_baseline"]["bisect-1"][
                "baseline_prefix_up_to_0_90"]["pass"])
        self.assertFalse(report["verdict"]["global_pass"])

    def test_baseline_raw_output_validates_with_spatial_validator(self):
        raw_case = synthetic_case(self.points, self.cells, "baseline")
        validated = study.validate_refined_case(
            raw_case, name="baseline", level="baseline")
        self.assertEqual(validated["mesh"]["triangles"], 9144)
        bad = copy.deepcopy(self.cases["bisect-1"])
        bad["history"].pop()
        with self.assertRaises(ValueError):
            study.validate_refined_case(bad, name="bisect-1", level="bisect-1")


class LockAndEvidenceTest(unittest.TestCase):
    def test_nonblocking_lock_busy_and_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            lock_path = Path(folder) / "lock"
            first = study.NonBlockingLock(lock_path)
            first.acquire()
            try:
                with self.assertRaises(study.LockBusy):
                    study.NonBlockingLock(lock_path).acquire()
                out = Path(folder) / "out"
                marker = Path(folder) / "child_ran"
                command = [sys.executable, "-c",
                           f"open({str(marker)!r}, 'w').write('x')"]
                with self.assertRaises(study.RunRefused):
                    study.execute_locked_command(
                        command, out, lock_path=lock_path, hard_timeout=2.0)
                self.assertFalse(marker.exists())
                evidence = json.loads(
                    (out / "run.json").read_text(encoding="utf-8"))
                self.assertEqual(evidence["status"], "refused_lock_busy")
                self.assertFalse(evidence["lock"]["acquired"])
                for key in ("command", "input_sha256", "binary_sha256",
                            "output_sha256", "stdout_sha256",
                            "stderr_sha256", "returncode", "duration_s",
                            "peak_rss_kib", "virtual_memory_limit_bytes"):
                    self.assertIn(key, evidence)
                self.assertTrue((out / "stdout.txt").is_file())
                self.assertTrue((out / "stderr.txt").is_file())
            finally:
                first.release()
            second = study.NonBlockingLock(lock_path)
            second.acquire()
            second.release()

    def test_durable_outputs_virtual_limit_timeout_and_failure(self):
        four_gib = 4 * 1024 ** 3
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            limit_out = root / "limit_out"
            limit_command = [
                sys.executable, "-c",
                "import resource; print(*resource.getrlimit(resource.RLIMIT_AS))"]
            evidence = study.execute_locked_command(
                limit_command, limit_out, lock_path=lock_path, hard_timeout=5.0)
            self.assertEqual(evidence["status"], "process_ok")
            self.assertEqual(evidence["virtual_memory_limit_bytes"], four_gib)
            effective = evidence["virtual_memory_limit_effective_bytes"]
            self.assertGreater(effective, 0)
            self.assertLessEqual(effective, four_gib)
            self.assertEqual(
                (limit_out / "stdout.txt").read_text(encoding="utf-8").strip(),
                f"{effective} {effective}")
            self.assertEqual(
                evidence["stdout_sha256"],
                hashlib.sha256(
                    (limit_out / "stdout.txt").read_bytes()).hexdigest())
            timeout_out = root / "timeout_out"
            partial_output = timeout_out / "simulation.json"
            timeout_command = [
                sys.executable, "-c",
                f"open({str(partial_output)!r}, 'w').write('partial'); "
                "import time; print('started', flush=True); time.sleep(5)"]
            with self.assertRaises(study.RunRefused):
                study.execute_locked_command(
                    timeout_command, timeout_out, lock_path=lock_path,
                    hard_timeout=0.25, level="bisect-1",
                    output_path=partial_output)
            timeout_evidence = json.loads(
                (timeout_out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(timeout_evidence["status"], "timeout")
            self.assertTrue(timeout_evidence["timed_out"])
            self.assertIn("started",
                          (timeout_out / "stdout.txt").read_text("utf-8"))
            self.assertEqual(
                timeout_evidence["output_sha256"],
                hashlib.sha256(b"partial").hexdigest())
            self.assertTrue(timeout_evidence["group_reaped"])
            failure_out = root / "failure_out"
            failing = [
                sys.executable, "-c",
                "import sys; print('out'); sys.stderr.write('err'); sys.exit(3)"]
            with self.assertRaises(study.RunRefused):
                study.execute_locked_command(
                    failing, failure_out, lock_path=lock_path, hard_timeout=5.0)
            failure_evidence = json.loads(
                (failure_out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(failure_evidence["status"], "solver_failed")
            self.assertEqual(failure_evidence["returncode"], 3)
            self.assertEqual(
                (failure_out / "stdout.txt").read_bytes(), b"out\n")
            self.assertEqual(
                (failure_out / "stderr.txt").read_bytes(), b"err")
            self.assertIsNotNone(failure_evidence["duration_s"])
            self.assertIsNotNone(failure_evidence["peak_rss_kib"])

    def test_run_cases_direct_stdin_sha_order_and_failure_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            work = root / "work"
            log = root / "order.log"
            stdin_sha_file = root / "stdin.sha"
            fake_static = {
                "archive": "a", "archive_sha256": "ash", "binary": "b",
                "binary_sha256": "bsh", "level": "bisect-1",
                "input_sha256": study.LEVEL_INPUT_SHA256["bisect-1"],
                "input_model_matches_frozen_sha": True,
                "level_input_sha256": dict(study.LEVEL_INPUT_SHA256),
                "model": {"sha256": study.LEVEL_INPUT_SHA256["bisect-1"],
                          "nodes": 4755, "triangles": 9144},
                "baseline_file_sha256": study.H8_DIRECT_SHA256,
                "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
                "lock": str(lock_path)}

            def fake_preflight_static(*args, **kwargs):
                with log.open("a", encoding="utf-8") as stream:
                    stream.write("static\n")
                return copy.deepcopy(fake_static)

            child_code = (
                "import hashlib, sys; "
                f"data=sys.stdin.buffer.read(); "
                f"open({str(stdin_sha_file)!r}, 'w').write("
                "hashlib.sha256(data).hexdigest()); "
                f"open({str(log)!r}, 'a').write('child\\n'); "
                "print('raw-solver-stdout'); "
                "sys.stderr.write('raw-solver-stderr'); sys.exit(7)")

            def fake_solver_command(binary):
                return [sys.executable, "-c", child_code]

            def memory_check():
                with log.open("a", encoding="utf-8") as stream:
                    stream.write("memory\n")
                return {}

            with patch.object(study, "REPO_ROOT", root / "repo_root"), \
                    patch.object(study, "preflight_static",
                                 side_effect=fake_preflight_static), \
                    patch.object(study, "_solver_command",
                                 side_effect=fake_solver_command):
                with self.assertRaises(study.RunRefused):
                    study.run_cases(
                        "archive.zip", "plane", work, ["bisect-1"],
                        timeout=2.0, lock_path=lock_path,
                        memory_check=memory_check)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "static")
            self.assertLess(lines.index("memory"), lines.index("child"))
            self.assertEqual(
                stdin_sha_file.read_text(encoding="utf-8"),
                study.LEVEL_INPUT_SHA256["bisect-1"])
            self.assertEqual(
                hashlib.sha256((work / "model.txt").read_bytes()).hexdigest(),
                study.LEVEL_INPUT_SHA256["bisect-1"])
            evidence = json.loads(
                (work / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["status"], "solver_failed")
            self.assertEqual(evidence["returncode"], 7)
            self.assertEqual(evidence["input_sha256"],
                             study.LEVEL_INPUT_SHA256["bisect-1"])
            self.assertEqual(
                evidence["command"],
                [sys.executable, "-c", child_code])
            self.assertEqual((work / "stdout.txt").read_bytes(),
                             b"raw-solver-stdout\n")
            self.assertEqual((work / "stderr.txt").read_bytes(),
                             b"raw-solver-stderr")
            self.assertEqual(
                evidence["output_sha256"], evidence["stdout_sha256"])
            self.assertEqual(
                evidence["stdout_sha256"],
                hashlib.sha256(b"raw-solver-stdout\n").hexdigest())
            self.assertIsNotNone(evidence["duration_s"])
            self.assertIsNotNone(evidence["peak_rss_kib"])

    def test_run_cases_preflight_validation_and_accepted_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            work_pre = root / "preflight_refused"

            def bad_preflight(*args, **kwargs):
                raise ValueError("archive deliberately refused")

            with patch.object(study, "REPO_ROOT", root / "repo_root"), \
                    patch.object(study, "preflight_static",
                                 side_effect=bad_preflight):
                with self.assertRaises(study.RunRefused):
                    study.run_cases(
                        "archive.zip", "plane", work_pre, ["bisect-1"],
                        lock_path=lock_path)
            evidence = json.loads(
                (work_pre / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["status"], "refused_preflight")
            self.assertIn("archive deliberately refused", evidence["error"])
            self.assertTrue((work_pre / "stdout.txt").is_file())
            self.assertTrue((work_pre / "stderr.txt").is_file())

            fake_static = {
                "archive": "a", "archive_sha256": "ash", "binary": "b",
                "binary_sha256": "bsh", "level": "bisect-1",
                "input_sha256": study.LEVEL_INPUT_SHA256["bisect-1"],
                "input_model_matches_frozen_sha": True,
                "level_input_sha256": dict(study.LEVEL_INPUT_SHA256),
                "model": {"sha256": study.LEVEL_INPUT_SHA256["bisect-1"],
                          "nodes": 4755, "triangles": 9144},
                "baseline_file_sha256": study.H8_DIRECT_SHA256,
                "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
                "lock": str(lock_path)}

            def raw_command(binary):
                return [sys.executable, "-c",
                        "import sys; sys.stdin.buffer.read(); "
                        "print('not valid raw plane output'); "
                        "sys.stderr.write('raw diag\\n')"]

            work_val = root / "validation_refused"
            with patch.object(study, "REPO_ROOT", root / "repo_root"), \
                    patch.object(study, "preflight_static",
                                 return_value=copy.deepcopy(fake_static)), \
                    patch.object(study, "_solver_command",
                                 side_effect=raw_command):
                with self.assertRaises(study.RunRefused):
                    study.run_cases(
                        "archive.zip", "plane", work_val, ["bisect-1"],
                        timeout=2.0, lock_path=lock_path,
                        memory_check=lambda: {"margin_ok": True})
            evidence = json.loads(
                (work_val / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["status"], "validation_refused")
            self.assertEqual(
                (work_val / "stdout.txt").read_text(encoding="utf-8"),
                "not valid raw plane output\n")
            self.assertEqual(
                (work_val / "stderr.txt").read_text(encoding="utf-8"),
                "raw diag\n")
            self.assertEqual(
                evidence["output_sha256"],
                hashlib.sha256(b"not valid raw plane output\n").hexdigest())
            self.assertEqual(evidence["returncode"], 0)
            self.assertEqual(
                hashlib.sha256((work_val / "model.txt").read_bytes()).hexdigest(),
                study.LEVEL_INPUT_SHA256["bisect-1"])

            work_ok = root / "accepted"
            def accepted_command(binary):
                return [sys.executable, "-c",
                        "import sys; sys.stdin.buffer.read(); print('raw-ok')"]

            with patch.object(study, "REPO_ROOT", root / "repo_root"), \
                    patch.object(study, "preflight_static",
                                 return_value=copy.deepcopy(fake_static)), \
                    patch.object(study, "_solver_command",
                                 side_effect=accepted_command), \
                    patch.object(study, "parse_raw_case",
                                 return_value={"fake": "case"}), \
                    patch.object(study, "validate_refined_case",
                                 return_value={"mesh": {}, "case": {}}), \
                    patch.object(study, "summarize_refined_case",
                                 return_value={
                                     "n_steps": 21,
                                     "dominant_drop": {"inside_window": True},
                                     "peak": {"force_N": 1.0},
                                     "final": {"force_N": 0.5}}):
                evidence = study.run_cases(
                    "archive.zip", "plane", work_ok, ["bisect-1"],
                    timeout=2.0, lock_path=lock_path,
                    memory_check=lambda: {"margin_ok": True})
            self.assertEqual(evidence["status"], "accepted")
            self.assertEqual(
                evidence["output_sha256"],
                hashlib.sha256(b"raw-ok\n").hexdigest())
            self.assertTrue((work_ok / "simulation.json").is_file())
            self.assertEqual(
                evidence["simulation_sha256"],
                hashlib.sha256(
                    (work_ok / "simulation.json").read_bytes()).hexdigest())

    def test_timeout_kills_group_and_reaps_double(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            pid_file = root / "double.pid"
            code = (
                "import subprocess, sys, time; "
                "child=subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(10)']); "
                f"open({str(pid_file)!r}, 'w').write(str(child.pid)); "
                "time.sleep(10)")
            out = root / "timeout"
            with self.assertRaises(study.RunRefused):
                study.execute_locked_command(
                    [sys.executable, "-c", code], out, lock_path=lock_path,
                    hard_timeout=0.4)
            double = int(pid_file.read_text(encoding="utf-8"))
            deadline = time.monotonic() + 3.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    stat = Path(f"/proc/{double}/stat").read_text()
                    state = stat.rsplit(")", 1)[1].split()[0]
                    alive = state != "Z"
                except OSError:
                    alive = False
                if not alive:
                    break
                time.sleep(0.02)
            self.assertFalse(alive, "timeout left the solver double alive")
            evidence = json.loads((out / "run.json").read_text("utf-8"))
            self.assertEqual(evidence["status"], "timeout")
            self.assertTrue(evidence["group_reaped"])

    def test_sigint_kills_group_writes_run_json_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            out = root / "out"
            pids = root / "pids.txt"
            solver_code = (
                "import os, subprocess, sys, time; "
                "double=subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(10)']); "
                f"open({str(pids)!r}, 'w').write("
                f"f'{{os.getpid()}} {{double.pid}}'); "
                "time.sleep(10)")
            supervisor_code = (
                "import sys\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import h8_refinement as m\n"
                "try:\n"
                "    m.execute_locked_command("
                f"[sys.executable, '-c', {solver_code!r}], "
                f"{str(out)!r}, lock_path={str(lock_path)!r}, "
                "hard_timeout=30.0, level='bisect-1')\n"
                "except m.RunRefused:\n"
                "    pass\n")
            supervisor = subprocess.Popen(
                [sys.executable, "-c", supervisor_code])
            try:
                deadline = time.monotonic() + 5.0
                pids_text = ""
                while time.monotonic() < deadline:
                    if pids.exists():
                        pids_text = pids.read_text(encoding="utf-8").strip()
                        if len(pids_text.split()) == 2:
                            break
                    time.sleep(0.02)
                self.assertEqual(len(pids_text.split()), 2)
                child_pid, double_pid = [
                    int(value) for value in pids_text.split()]
                supervisor.send_signal(signal.SIGINT)
                self.assertNotEqual(supervisor.wait(timeout=10.0), None)
            finally:
                if supervisor.poll() is None:
                    supervisor.kill()
                    supervisor.wait()
            evidence = json.loads((out / "run.json").read_text("utf-8"))
            self.assertEqual(evidence["status"], "interrupted")
            self.assertEqual(evidence["interrupted_signal"], "SIGINT")
            self.assertTrue(evidence["group_reaped"])
            for pid in (child_pid, double_pid):
                deadline = time.monotonic() + 2.0
                alive = True
                while time.monotonic() < deadline:
                    try:
                        stat = Path(f"/proc/{pid}/stat").read_text()
                        alive = stat.rsplit(")", 1)[1].split()[0] != "Z"
                    except OSError:
                        alive = False
                    if not alive:
                        break
                    time.sleep(0.02)
                self.assertFalse(alive, f"pid {pid} survived SIGINT")
            lock = study.NonBlockingLock(lock_path)
            lock.acquire()
            lock.release()

    def test_lock_passed_to_child_survives_parent_kill(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock_path = root / "lock"
            out = root / "out"
            marker = root / "child_started"
            child_code = (
                f"open({str(marker)!r}, 'w').write('started'); "
                "import time; time.sleep(1.0)")
            parent_code = (
                "import sys\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import h8_refinement as m\n"
                "try:\n"
                "    m.execute_locked_command("
                f"[sys.executable, '-c', {child_code!r}], "
                f"{str(out)!r}, lock_path={str(lock_path)!r}, "
                "hard_timeout=10.0, level='bisect-1')\n"
                "except m.RunRefused:\n"
                "    pass\n")
            parent = subprocess.Popen([sys.executable, "-c", parent_code])
            deadline = time.monotonic() + 5.0
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists())
            parent.kill()
            parent.wait(timeout=5.0)
            probe = study.NonBlockingLock(lock_path)
            with self.assertRaises(study.LockBusy):
                probe.acquire()
            deadline = time.monotonic() + 5.0
            acquired = False
            while time.monotonic() < deadline:
                try:
                    probe.acquire()
                    acquired = True
                    break
                except study.LockBusy:
                    time.sleep(0.05)
            self.assertTrue(acquired, "child did not release inherited lock")
            probe.release()


if __name__ == "__main__":
    unittest.main()
