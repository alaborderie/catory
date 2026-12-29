#!/usr/bin/env python3
"""Tests for the isolated parallel phase-5 PCG stencil lot.

No heavy command is run directly: every binary execution goes through the
signal-safe guarded driver under /tmp/catory-heavy.lock and strict preflight.
Built binaries come from the pinned 2c2c4fea9 reference sources.
"""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_parallel as bench  # noqa: E402
import gen_parallel  # noqa: E402
import parallel_common as common  # noqa: E402
import parallel_preflight as preflight  # noqa: E402

PARALLEL = HERE / "build" / "parallel"
REFERENCE = HERE / "build" / "scale-ref"
PROFILE = HERE / "build" / "profile" / "profile"
PARALLEL_GENERATED = HERE / "build" / "gen" / "src" / "main.blood"
PROFILE_GENERATED = HERE / "build" / "profile" / "gen" / "src" / "main.blood"
LOCK_PATH = Path("/tmp/catory-heavy.lock")
NY128_ARCHIVE_PATH = HERE / "results" / "ny128-parallel-traced.json"
NY128_ARCHIVE_SHA256 = (
    "d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67")
NY128_EXPECTED_STDOUT_SHA256 = {
    "reference": "f5dca1cda36c6a0ab45ea7eb043e2a95a92f5ca3c19764bcc7b52f9f351de6dc",
    "t1": "2d77cdd9c9f7034095eda22477fad1d8ad39090c6bda3eefa041ef23ee8aaa75",
    "t2": "3a24631d7a5f9e1365c832bec1b1286ce254636acc0c3ef6485fa54a71bcce03",
    "t4": "3a24631d7a5f9e1365c832bec1b1286ce254636acc0c3ef6485fa54a71bcce03",
    "t8": "3a24631d7a5f9e1365c832bec1b1286ce254636acc0c3ef6485fa54a71bcce03",
    "t16": "3a24631d7a5f9e1365c832bec1b1286ce254636acc0c3ef6485fa54a71bcce03",
}


def verify_ny128_archive_fingerprints(campaign):
    """Check the intact ny=128 archive records every full stdout SHA-256."""
    expected = NY128_EXPECTED_STDOUT_SHA256
    failures = []
    if campaign.get("schema") != "catory-phase5-parallel-v1":
        failures.append("schema")
    if campaign.get("kind") != "ny128-thread-campaign":
        failures.append("kind")
    case = campaign.get("case", {})
    if case.get("ny") != 128:
        failures.append("case.ny")
    if case.get("thread_counts") != [1, 2, 4, 8, 16]:
        failures.append("case.thread_counts")
    if campaign.get("reference", {}).get("stdout_sha256_set") != [
            expected["reference"]]:
        failures.append("reference.stdout_sha256_set")
    if campaign.get("determinism", {}).get(
            "reference_stdout_sha256_set") != [expected["reference"]]:
        failures.append("determinism.reference_stdout_sha256_set")
    if campaign.get("determinism", {}).get(
            "parallel_configs_2_16_stdout_sha256") != expected["t2"]:
        failures.append("determinism.parallel_configs_2_16_stdout_sha256")
    configs = campaign.get("configs", {})
    for name in ("t1", "t2", "t4", "t8", "t16"):
        entry = configs.get(name)
        if not isinstance(entry, dict):
            failures.append(f"{name} missing")
            continue
        if entry.get("stdout_sha256_set") != [expected[name]]:
            failures.append(f"{name}.stdout_sha256_set")
        details = entry.get("samples_detail")
        if not isinstance(details, list) or not details:
            failures.append(f"{name}.samples_detail missing")
        elif any(sample.get("stdout_sha256") != expected[name]
                 for sample in details):
            failures.append(f"{name}.samples_detail stdout_sha256")
    if failures:
        raise AssertionError(
            "ny128 archive stdout fingerprint mismatch: " + ", ".join(failures))
    return dict(expected)


def load_verified_ny128_archive(path=NY128_ARCHIVE_PATH):
    path = Path(path)
    digest = common.sha256_file(path)
    if digest != NY128_ARCHIVE_SHA256:
        raise AssertionError(
            f"ny128 archive SHA-256 changed: {digest} != {NY128_ARCHIVE_SHA256}")
    return verify_ny128_archive_fingerprints(
        json.loads(path.read_text()))


def run_raw(argv, *, env=None, ny=2, threads=1, min_dofs=50000,
            timeout=15.0, guard_mib=256, check=True, allocated=True):
    extra = {
        "BLOOD_THREADS": str(threads),
        "CATORY_THREADS": str(threads),
        "CATORY_PARALLEL_MIN": str(min_dofs),
    }
    extra.update(env or {})
    limit = preflight.hard_address_limit(
        ny, max(1, threads), allocated=allocated)
    limit = min(limit, guard_mib * 1024 * 1024) if guard_mib is not None else limit
    with preflight.HeavyLock():
        preflight.preflight_memory(ny, max(1, threads), allocated=allocated)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = common.execute_guarded(
                [str(PARALLEL), *argv], folder, "case",
                extra_env=extra, timeout=timeout,
                address_limit_bytes=limit, check=check,
            )
            out, _ = common.read_bounded(cost["stdout_path"])
            err, _ = common.read_bounded(cost["stderr_path"])
    return cost, out, err


def check_refused(test, out, err, cost, code, message_part=None):
    test.assertEqual(cost["returncode"], code, err[:300])
    test.assertEqual(out, "")
    test.assertTrue(err.strip())
    test.assertNotIn("blood trap", err)
    test.assertNotIn("backtrace", err)
    if message_part:
        test.assertIn(message_part, err)


class BuildAndProvenance(unittest.TestCase):
    def test_binaries_and_pinned_references(self):
        for path in (PARALLEL, REFERENCE, PROFILE):
            self.assertTrue(path.is_file(), f"build with make -C {HERE} all")
            self.assertTrue(os.access(path, os.X_OK))
        self.assertEqual(common.sha256_file(gen_parallel.PCG_MAIN),
                         gen_parallel.PCG_MAIN_SHA256)
        self.assertEqual(common.sha256_file(gen_parallel.SCALE_GEN),
                         gen_parallel.SCALE_GEN_SHA256)
        self.assertEqual(common.sha256_file(gen_parallel.SCALE_TAIL),
                         gen_parallel.SCALE_TAIL_SHA256)
        self.assertEqual(common.sha256_file(preflight.base.__file__),
                         preflight.REFERENCE_PREFLIGHT_SHA256)
        self.assertEqual(common.sha256_file(REFERENCE),
                         bench.REFERENCE_BINARY_SHA256)
        self.assertEqual(
            common.sha256_file(HERE / "reference" / "scale" / "src" / "package.blood"),
            "3ba7baa47e0962887303417eda732093e7fc00198174a9b89f9cd42bcf5d6769")
        parallel_gen = gen_parallel.generate(
            HERE / "src" / "parallel_tail.blood", "p5parallel",
            "usage: p5parallel <witness|stencil> NY MAX_ITERATIONS")
        self.assertEqual(common.sha256_file(PARALLEL_GENERATED),
                         common.sha256_text(parallel_gen.decode()))
        profile_gen = gen_parallel.generate(
            HERE / "src" / "profile_tail.blood", "p5profile",
            "usage: p5profile NY MAX_ITERATIONS")
        self.assertEqual(common.sha256_file(PROFILE_GENERATED),
                         common.sha256_text(profile_gen.decode()))
        self.assertEqual(
            common.sha256_text(gen_parallel.scale_generated_full()),
            gen_parallel.SCALE_GENERATED_SHA256)
        self.assertEqual(
            common.sha256_file(HERE / "build" / "reference" / "src" / "main.blood"),
            common.sha256_text(gen_parallel.scale_reference_generated()))
        generated = parallel_gen.decode()
        self.assertIn("const MAX_NY: u64 = 512", generated)
        self.assertIn("const MAX_DOFS: u64 = 1051650", generated)
        self.assertIn("must be an even integer in [2, 512]", generated)
        self.assertIn("PCG_TARGET: f64 = 5e-11", generated)
        self.assertIn("PCG_ACCEPT: f64 = 1e-10", generated)
        self.assertIn("const MAX_PASSES: u64 = 16", generated)
        self.assertIn("const MAX_STAGNANT_PASSES: u64 = 2", generated)
        self.assertIn("PCG stagnated after", generated)
        self.assertIn("apply_triangle_difference", generated)
        self.assertIn("fn solve_scale_pcg", generated)
        self.assertIn("fn solve_pcg_parallel", generated)
        self.assertNotIn("p5scale", generated)
        profile_text = profile_gen.decode()
        self.assertIn("const MAX_NY: u64 = 512", profile_text)
        self.assertIn("const MAX_DOFS: u64 = 1051650", profile_text)
        self.assertIn("must be an even integer in [2, 512]", profile_text)
        self.assertIn("const MAX_PASSES: u64 = 16", profile_text)
        self.assertIn("PCG stagnated after", profile_text)
        self.assertIn("apply_triangle_difference", profile_text)
        self.assertIn("let bnorm = norm(r.view_of())", profile_text)
        self.assertNotIn("let bnorm = norm_compensated", profile_text)
        ref_text = gen_parallel.scale_reference_generated()
        self.assertIn("const MAX_NY: u64 = 512", ref_text)
        self.assertIn("const MAX_DOFS: u64 = 1051650", ref_text)
        self.assertIn("must be an even integer in [2, 512]", ref_text)

    def test_generator_refuses_mutated_pinned_source(self):
        original = gen_parallel.PCG_MAIN
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "main.blood"
            mutated.write_bytes(original.read_bytes() + b"\n// mutation\n")
            gen_parallel.PCG_MAIN = mutated
            try:
                with self.assertRaises(ValueError):
                    gen_parallel.generate(
                        HERE / "src" / "parallel_tail.blood", "p5parallel",
                        "usage: p5parallel <witness|stencil> NY MAX_ITERATIONS")
            finally:
                gen_parallel.PCG_MAIN = original
        self.assertEqual(common.sha256_file(gen_parallel.PCG_MAIN),
                         gen_parallel.PCG_MAIN_SHA256)

    def test_generator_refuses_mutated_pinned_scale_tail(self):
        original = gen_parallel.SCALE_TAIL
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "command_tail.blood"
            mutated.write_bytes(original.read_bytes() + b"\n// mutation\n")
            gen_parallel.SCALE_TAIL = mutated
            try:
                with self.assertRaises(ValueError):
                    gen_parallel.scale_generated_full()
            finally:
                gen_parallel.SCALE_TAIL = original
        self.assertEqual(common.sha256_file(gen_parallel.SCALE_TAIL),
                         gen_parallel.SCALE_TAIL_SHA256)


class SmallMeshesAndThreshold(unittest.TestCase):
    def test_small_meshes_match_pinned_scale_sequential(self):
        worst = 0.0
        for ny in (2, 4, 8, 16):
            with self.subTest(ny=ny):
                ref = bench.run_one(
                    REFERENCE, ny, "stencil", threads=1, is_reference=True)
                run = bench.run_one(PARALLEL, ny, "stencil", threads=1)
                self.assertTrue(ref["validation"]["passed"])
                self.assertTrue(run["validation"]["passed"])
                comparison = bench.compare_to_reference(
                    run["parsed"], ref["parsed"])
                self.assertTrue(comparison["passed"], comparison["failures"])
                self.assertFalse(run["timing"]["parallel"])
                self.assertEqual(run["timing"]["tasks"], 1)
                worst = max(worst, comparison["witness_worst_relative_gap"])
                self.assertLessEqual(comparison["witness_worst_relative_gap"], 1e-14)
        print(f"\nworst small sequential witness gap={worst:.3e}")

    def test_threshold_keeps_small_cases_on_sequential_core(self):
        for ny, t in ((8, 16), (16, 4)):
            with self.subTest(ny=ny, threads=t):
                ref = bench.run_one(
                    REFERENCE, ny, "stencil", threads=1, is_reference=True)
                run = bench.run_one(
                    PARALLEL, ny, "stencil", threads=t, parallel_min=50000)
                self.assertFalse(run["timing"]["parallel"])
                self.assertEqual(run["timing"]["tasks"], 1)
                self.assertEqual(run["timing"]["tasks_apply"], 1)
                self.assertEqual(run["timing"]["tasks_update"], 1)
                self.assertEqual(run["timing"]["tasks_reduce"], 1)
                comparison = bench.compare_to_reference(
                    run["parsed"], ref["parsed"])
                self.assertTrue(comparison["passed"], comparison["failures"])
                self.assertEqual(comparison["witness_worst_relative_gap"], 0.0)

    def test_witness_mode_still_valid(self):
        ref = bench.run_one(
            REFERENCE, 8, "witness", threads=1, is_reference=True)
        run = bench.run_one(PARALLEL, 8, "witness", threads=4)
        self.assertTrue(run["validation"]["passed"], run["validation"]["failures"])
        self.assertFalse(run["timing"]["parallel"])
        self.assertTrue(bench.compare_to_reference(
            run["parsed"], ref["parsed"])["passed"])

    def test_forced_parallel_small_meshes_match_scale_and_are_deterministic(self):
        for ny in (8, 16):
            with self.subTest(ny=ny):
                ref = bench.run_one(
                    REFERENCE, ny, "stencil", threads=1, is_reference=True)
                shas = set()
                residuals = []
                for t in (2, 4, 8):
                    run = bench.run_one(
                        PARALLEL, ny, "stencil", threads=t, parallel_min=0)
                    self.assertTrue(run["timing"]["parallel"])
                    self.assertGreaterEqual(run["timing"]["tasks"], 1)
                    self.assertTrue(run["validation"]["passed"],
                                    run["validation"]["failures"])
                    comparison = bench.compare_to_reference(
                        run["parsed"], ref["parsed"])
                    self.assertTrue(comparison["passed"], comparison["failures"])
                    shas.add(run["stdout_sha256"])
                    residuals.append(
                        run["parsed"]["true_relative_residual"])
                self.assertEqual(len(shas), 1)
                self.assertEqual(len(set(residuals)), 1)
                self.assertLessEqual(residuals[0], 1e-10)


class Ny128Comparison(unittest.TestCase):
    def test_ny128_parallel_matches_scale_and_parallel_threads_same_bytes(self):
        expected = load_verified_ny128_archive()
        ref = bench.run_one(
            REFERENCE, 128, "stencil", threads=1, is_reference=True)
        self.assertEqual(ref["stdout_sha256"], expected["reference"])
        shas = set()
        for t in (2, 4, 8, 16):
            run = bench.run_one(PARALLEL, 128, "stencil", threads=t)
            self.assertEqual(run["stdout_sha256"], expected[f"t{t}"])
            self.assertTrue(run["timing"]["parallel"])
            self.assertGreaterEqual(run["timing"]["tasks"], t - 2)
            self.assertTrue(run["validation"]["passed"], run["validation"]["failures"])
            comparison = bench.compare_to_reference(run["parsed"], ref["parsed"])
            self.assertTrue(comparison["passed"], comparison["failures"])
            self.assertLessEqual(
                comparison["witness_worst_relative_gap"], 1e-10)
            self.assertLessEqual(run["parsed"]["true_relative_residual"], 1e-10)
            shas.add(run["stdout_sha256"])
        self.assertEqual(len(shas), 1)
        self.assertEqual(shas, {expected["t2"]})
        t1 = bench.run_one(PARALLEL, 128, "stencil", threads=1)
        self.assertEqual(t1["stdout_sha256"], expected["t1"])
        self.assertFalse(t1["timing"]["parallel"])
        self.assertTrue(bench.compare_to_reference(
            t1["parsed"], ref["parsed"])["passed"])
        self.assertEqual(
            t1["parsed"]["true_relative_residual"],
            ref["parsed"]["true_relative_residual"])
        self.assertTrue(bench.t1_matches_reference_numerically([t1], [ref]))
        mutant = json.loads(json.dumps(t1))
        mutant["parsed"]["witnesses"]["center"]["ux_m"] += 1e-6
        self.assertFalse(
            bench.t1_matches_reference_numerically([mutant], [ref]))
        mutant_residual = json.loads(json.dumps(t1))
        mutant_residual["parsed"]["true_relative_residual"] += 1e-9
        self.assertFalse(
            bench.t1_matches_reference_numerically(
                [mutant_residual], [ref]))
        self.assertEqual(
            len(t1["timing"]["passes"]), 1)
        self.assertEqual(
            t1["timing"]["passes"][-1]["status"], "accept")


class Refusals(unittest.TestCase):
    def test_invalid_arguments_env_cap_and_nonconvergence(self):
        bad_argv = [
            [], ["bogus", "2", "10"], ["stencil", "3", "10"],
            ["stencil", "0", "10"], ["stencil", "514", "10"],
            ["stencil", "516", "10"],
            ["witness", "514", "10"],
            ["stencil", "18446744073709551615", "10"],
            ["stencil", "2", "0"], ["stencil", "2", "1000001"],
            ["stencil", "2", "18446744073709551615"], ["stencil", "2", "-1"],
            ["stencil", "2", "abc"], ["stencil", "2"], ["stencil", "2", "10", "extra"],
        ]
        for argv in bad_argv:
            with self.subTest(argv=argv):
                cost, out, err = run_raw(argv, ny=2, check=False, timeout=10)
                check_refused(self, out, err, cost, 2)
        bad_env = [
            ({"CATORY_THREADS": "0"}, "CATORY_THREADS"),
            ({"CATORY_THREADS": "4097"}, "CATORY_THREADS"),
            ({"CATORY_THREADS": "four"}, "CATORY_THREADS"),
            ({"CATORY_PARALLEL_MIN": "-1"}, "CATORY_PARALLEL_MIN"),
            ({"CATORY_PARALLEL_MIN": "abc"}, "CATORY_PARALLEL_MIN"),
        ]
        for env, keyword in bad_env:
            with self.subTest(env=env):
                cost, out, err = run_raw(
                    ["stencil", "2", "10"], ny=2, env=env, check=False, timeout=10)
                check_refused(self, out, err, cost, 2, keyword)
        for mode in ("witness", "stencil"):
            cost, out, err = run_raw(
                [mode, "8", "1"], ny=8, check=False, timeout=10)
            check_refused(self, out, err, cost, 1, "did not converge")
            cost, out, err = run_raw(
                [mode, "16", "350"], ny=16, check=False, timeout=10)
            check_refused(
                self, out, err, cost, 1,
                "did not converge after 350 iterations")
            self.assertIn("status=not_converged", err)
        # Parallel path also refuses non-convergence strictly.
        cost, out, err = run_raw(
            ["stencil", "16", "350"], ny=16, threads=4, min_dofs=0,
            check=False, timeout=10)
        check_refused(
            self, out, err, cost, 1,
            "did not converge after 350 iterations")
        self.assertIn("status=not_converged", err)

    def test_pass_trace_parser_rejects_malformed_or_non_accepting_trace(self):
        counts = bench.preflight.counts(8)
        good_pass = (
            "pass index=1 iterations=173 total_iterations=173 "
            "reported_relative_residual=3.7e-11 "
            "true_relative_residual=3.7e-11 "
            "best_true_relative_residual=3.7e-11 status=accept")
        timing = (
            "timing mode=stencil ny=8 nodes=153 elements=256 dofs=306 "
            "free=303 iterations=173 reported_relative_residual=3.7e-11 "
            "true_relative_residual=3.7e-11 setup_ns=0 assembly_ns=0 "
            "solve_ns=0 residual_ns=0 write_ns=0 total_ns=0 "
            "threads_requested=1 pool_width=1 parallel=false tasks=1 "
            "tasks_apply=1 tasks_update=1 tasks_reduce=1 threshold_dofs=50000 "
            "solve_stencil_ns=0 solve_update_ns=0 solve_reduction_ns=0 "
            "solve_check_ns=0")
        for text in (
            timing + "\n",
            good_pass + "\n",
            good_pass.replace("status=accept", "status=restart")
            + "\n" + timing + "\n",
            good_pass.replace("iterations=173", "iterations=172")
            + "\n" + timing + "\n",
            good_pass.replace("best_true_relative_residual=3.7e-11",
                              "best_true_relative_residual=9.0e-11")
            + "\n" + timing + "\n",
            good_pass + "\n" + timing + "\nextra\n",
        ):
            with self.subTest(text=text[:48]):
                with self.assertRaises(common.HarnessError):
                    bench.parse_timing(text, "stencil", 8, counts, 173)
        parsed = bench.parse_timing(
            good_pass + "\n" + timing + "\n", "stencil", 8, counts, 173)
        self.assertEqual(len(parsed["passes"]), 1)
        self.assertEqual(parsed["passes"][-1]["status"], "accept")


class ComparisonDiagnostics(unittest.TestCase):
    @staticmethod
    def _parsed(iterations=10, residual=5e-11, ux=1e-6):
        witness = {"node": 0, "x_m": 0.0, "y_m": 0.0,
                   "ux_m": ux, "uy_m": -2e-6}
        return {
            "iterations": iterations,
            "reported_relative_residual": residual,
            "true_relative_residual": residual,
            "external_work_J": 10.0,
            "strain_energy_J": 5.0,
            "strain_energy_over_exact": 1.0,
            "reaction": {
                "rx_middle_N": 1e-4, "ry_middle_N": -2e-4,
                "rx_top_N": 3e-4,
            },
            "balance": {
                "total_fx_N": 1e-5, "total_fy_N": -2e-5,
                "total_mz_Nm": 3e-5,
            },
            "witnesses": {
                name: dict(witness)
                for name in ("left_mid", "right_mid", "left_bottom",
                             "right_top", "center")
            },
        }

    def test_iteration_count_is_diagnostic_only_and_nan_rejected(self):
        reference = self._parsed(iterations=3107)
        restarted = self._parsed(iterations=3112)
        comparison = bench.compare_to_reference(restarted, reference)
        self.assertTrue(comparison["passed"], comparison["failures"])
        self.assertFalse(comparison["iterations_equal"])
        self.assertTrue(comparison["iterations_diagnostic_only"])
        self.assertNotIn("iterations_equal", comparison["checks"])
        # Strict witness: 1 thread must match reference exactly, including
        # iteration count and every numeric value.
        self.assertFalse(bench.t1_matches_reference_numerically(
            [{"parsed": restarted}], [{"parsed": reference}]))
        exact = self._parsed(iterations=3107)
        self.assertTrue(bench.t1_matches_reference_numerically(
            [{"parsed": exact}], [{"parsed": reference}]))
        # NaN is rejected explicitly everywhere, never absorbed by tolerance.
        mutations = (
            ("witness_ux", lambda d: d["witnesses"]["center"].__setitem__(
                "ux_m", float("nan"))),
            ("witness_x", lambda d: d["witnesses"]["center"].__setitem__(
                "x_m", float("nan"))),
            ("witness_y", lambda d: d["witnesses"]["center"].__setitem__(
                "y_m", float("nan"))),
            ("reaction", lambda d: d["reaction"].__setitem__(
                "rx_middle_N", float("nan"))),
            ("balance", lambda d: d["balance"].__setitem__(
                "total_fx_N", float("nan"))),
            ("true_residual", lambda d: d.__setitem__(
                "true_relative_residual", float("nan"))),
            ("reported_residual", lambda d: d.__setitem__(
                "reported_relative_residual", float("nan"))),
            ("energy_ratio", lambda d: d.__setitem__(
                "strain_energy_over_exact", float("nan"))),
        )
        for name, mutate in mutations:
            broken = json.loads(json.dumps(exact))
            mutate(broken)
            with self.subTest(field=name):
                result = bench.compare_to_reference(broken, reference)
                self.assertFalse(result["passed"])
                self.assertFalse(result["checks"]["all_values_finite"])
                self.assertFalse(bench.t1_matches_reference_numerically(
                    [{"parsed": broken}], [{"parsed": reference}]))
        # Tolerances stay strict: a gap above the unchanged bound fails.
        drifted = self._parsed(iterations=3107, ux=1e-6 * (1 + 4e-10))
        for witness in drifted["witnesses"].values():
            witness["ux_m"] = 1e-6 * (1 + 4e-10)
        self.assertFalse(bench.compare_to_reference(
            drifted, reference)["passed"])


class PreflightGuardsAndSignals(unittest.TestCase):
    def test_strict_preflight_ancestors_swap_thread_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cgroup.controllers").write_text("memory\n")
            child = root / "a" / "b"
            child.mkdir(parents=True)
            for node, cur, high, mx, swap in (
                (root, 1_000_000_000, 12_000_000_000, 13_000_000_000, "123456789"),
                (root / "a", 1_000_000_000, "max", "max", "0"),
                (child, 500, "max", 20_000_000_000, "0"),
            ):
                (node / "memory.current").write_text(str(cur))
                (node / "memory.high").write_text(str(high))
                (node / "memory.max").write_text(str(mx))
                (node / "memory.swap.current").write_text(swap)
                (node / "memory.swap.max").write_text("999999999")
            meminfo = ("MemTotal:       33554432 kB\n"
                       "MemAvailable:   16777216 kB\n")
            result = preflight.preflight_memory(
                16, 4, meminfo_text=meminfo,
                proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self.assertTrue(result["swap_excluded"])
            self.assertTrue(result["cgroup"]["cgroup_v2_verified"])
            self.assertEqual(len(result["cgroup"]["levels"]), 3)
            self.assertEqual(result["cgroup"]["effective_headroom_bytes"],
                             11_000_000_000)
            budget = preflight.allocation_budget(16, 4)
            self.assertEqual(budget["threads"], 4)
            self.assertEqual(budget["thread_stack_bytes"],
                             4 * preflight.THREAD_STACK_BYTES)
            self.assertEqual(budget["workspace_bytes"],
                             budget["reduction_blocks"] * 8)
            self.assertEqual(result["required_bytes"], budget["required_bytes"])
            self.assertEqual(
                result["required_bytes"],
                2 * (preflight.BASE_BYTES + budget["vector_bytes"]
                     + budget["workspace_bytes"] + 4 * preflight.THREAD_STACK_BYTES)
                + preflight.RESERVE_BYTES)
            self.assertGreater(
                preflight.hard_address_limit(16, 8),
                preflight.hard_address_limit(16, 1) + 6 * preflight.THREAD_STACK_BYTES)
            self.assertGreater(
                preflight.hard_address_limit(128, 16),
                preflight.allocation_budget(128, 16)["vector_bytes"])
            # ny=512 (1,051,650 DOFs) is the bounded compute cap; above it is refused.
            self.assertEqual(preflight.check_compute_allowed(256)["dofs"],
                             263_682)
            self.assertEqual(preflight.check_compute_allowed(512)["dofs"],
                             1_051_650)
            self.assertEqual(preflight.check_compute_allowed(512)["free_dofs"],
                             1_051_647)
            allowed_512 = preflight.preflight_memory(
                512, 16, meminfo_text=meminfo,
                proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self.assertGreater(allowed_512["required_bytes"], 0)
            with self.assertRaisesRegex(preflight.PreflightError, "ny<=512"):
                preflight.preflight_memory(514, 4)
            with self.assertRaisesRegex(preflight.PreflightError, "ny<=512"):
                preflight.preflight_memory(516, 4)
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(16, 4097)
            (root / "memory.high").write_text("1500000000")
            (root / "memory.max").write_text("1500000000")
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    16, 4, meminfo_text=meminfo,
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            (root / "memory.high").write_text("max")
            (root / "memory.max").write_text("max")
            (root / "a" / "memory.high").unlink()
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    16, 4, meminfo_text=meminfo,
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            (root / "cgroup.controllers").unlink()
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    16, 4, meminfo_text=meminfo,
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            low = "MemTotal:       33554432 kB\nMemAvailable:   1024 kB\n"
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    16, 1, meminfo_text=low,
                    proc_cgroup_text="0::/a/b\n",
                    cgroup_root=Path("/sys/fs/cgroup"))

    def _pid_gone(self, pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False

    def _wait_gone(self, pid, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._pid_gone(pid):
                return True
            time.sleep(0.02)
        return self._pid_gone(pid)

    def _assert_private_lock_free(self, lock_path):
        with open(lock_path, "a+b") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def test_timeout_and_normal_exit_kill_whole_group_before_unlock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            with preflight.HeavyLock(lock_path):
                started = time.monotonic()
                with self.assertRaisesRegex(common.HarnessError, "timeout"):
                    common.execute_guarded(
                        ["/bin/sh", "-c", "sleep 30"], folder, "sleep",
                        timeout=0.2, address_limit_bytes=256 * 1024 * 1024)
                self.assertLess(time.monotonic() - started, 3.0)
            self._assert_private_lock_free(lock_path)
            # Normal leader exit must still kill a leftover background child.
            grandpid = folder / "grand.pid"
            script = f"sleep 30 & echo $! > {shlex.quote(str(grandpid))}"
            with preflight.HeavyLock(lock_path):
                cost = common.execute_guarded(
                    ["/bin/sh", "-c", script], folder, "bg",
                    timeout=10, address_limit_bytes=256 * 1024 * 1024)
                self.assertEqual(cost["returncode"], 0)
            pid = int(grandpid.read_text().strip())
            self.assertTrue(self._wait_gone(pid), f"background pid {pid} survived")
            self._assert_private_lock_free(lock_path)

    def _signal_fixture(self, folder):
        child_script = folder / "child.sh"
        child_script.write_text(
            "#!/bin/sh\n"
            "echo $$ > \"$1\"\n"
            "sleep 30 &\n"
            "echo $! > \"$2\"\n"
            "echo ready > \"$3\"\n"
            "wait\n")
        child_script.chmod(0o755)
        normal_script = folder / "normal.sh"
        normal_script.write_text(
            "#!/bin/sh\n"
            "sleep 30 &\n"
            "echo $$ > \"$1\"\n"
            "echo $! > \"$2\"\n"
            "echo ready > \"$3\"\n"
            "exit 0\n")
        normal_script.chmod(0o755)
        external_script = folder / "external.sh"
        external_script.write_text(
            "#!/bin/sh\n"
            "sleep 30 &\n"
            "echo $PPID > \"$1\"\n"
            "echo $! > \"$2\"\n"
            "echo ready > \"$3\"\n"
            "exit 0\n")
        external_script.chmod(0o755)
        (folder / "external_signaller.py").write_text(
            "import os, signal, sys, time\n"
            "parent = int(sys.argv[1])\n"
            "leader_file, deadline = sys.argv[2], time.monotonic() + 5.0\n"
            "text = ''\n"
            "while not text and time.monotonic() < deadline:\n"
            "    try:\n"
            "        text = open(leader_file).read().strip()\n"
            "    except OSError:\n"
            "        text = ''\n"
            "    if not text:\n"
            "        time.sleep(0.001)\n"
            "if not text:\n"
            "    raise SystemExit('leader pid missing')\n"
            "leader = int(text)\n"
            "while os.path.exists(f'/proc/{leader}') and time.monotonic() < deadline:\n"
            "    time.sleep(0.001)\n"
            "os.kill(parent, signal.SIGTERM)\n")
        harness = folder / "signal_harness.py"
        harness.write_text(
            "import fcntl, inspect, linecache, os, signal, subprocess, sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(HERE)!r})\n"
            "import parallel_common as c\n"
            "import parallel_preflight as preflight\n"
            "mode, lock_path, out_dir, pid_file, grand_file, ready_file, script = sys.argv[1:8]\n"
            "def alive(pid):\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "    except ProcessLookupError:\n"
            "        return False\n"
            "    except PermissionError:\n"
            "        return True\n"
            "    return True\n"
            "def wait_dead(pid):\n"
            "    deadline = time.monotonic() + 2.0\n"
            "    while alive(pid) and time.monotonic() < deadline:\n"
            "        time.sleep(0.01)\n"
            "    return not alive(pid)\n"
            "def cleanup_lines():\n"
            "    source, base = inspect.getsourcelines(c.execute_guarded)\n"
            "    def find(text, occurrence=0):\n"
            "        hits = [base + i for i, line in enumerate(source) if text in line]\n"
            "        return hits[occurrence]\n"
            "    flags = [base + i for i, line in enumerate(source)\n"
            "             if line.strip() == 'cleanup_active = True']\n"
            "    return {'before': flags[-1], 'after-flag': flags[-1] + 1,\n"
            "            'masked': find('if process is not None and process.returncode is not None:', 1),\n"
            "            'killloop': find('os.killpg(process.pid'),\n"
            "            'restore': find('for signum, handler in old_handlers')}\n"
            "timed_out = False\n"
            "signum = 0\n"
            "outer = [0]\n"
            "signal.signal(signal.SIGTERM, lambda s, f: outer.__setitem__(0, s))\n"
            "signaller = None\n"
            "with preflight.HeavyLock(lock_path):\n"
            "    if mode == 'timeout':\n"
            "        real_terminate = c.terminate_process_group\n"
            "        def hooked_terminate(process, grace_s=10.0):\n"
            "            os.kill(os.getpid(), signal.SIGINT)\n"
            "            os.kill(os.getpid(), signal.SIGHUP)\n"
            "            os.kill(os.getpid(), signal.SIGTERM)\n"
            "            return real_terminate(process, grace_s)\n"
            "        c.terminate_process_group = hooked_terminate\n"
            "    elif mode == 'launch':\n"
            "        real_popen = c.subprocess.Popen\n"
            "        def hooked_popen(*args, **kwargs):\n"
            "            proc = real_popen(*args, **kwargs)\n"
            "            deadline = time.monotonic() + 5.0\n"
            "            while not Path(ready_file).exists() and time.monotonic() < deadline:\n"
            "                time.sleep(0.01)\n"
            "            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):\n"
            "                os.kill(os.getpid(), sig)\n"
            "            return proc\n"
            "        c.subprocess.Popen = hooked_popen\n"
            "    elif mode in ('late-normal', 'late-burst'):\n"
            "        injected = [False]\n"
            "        def tracer(frame, event, arg):\n"
            "            if (event == 'line' and not injected[0]\n"
            "                    and frame.f_code.co_name == 'execute_guarded'\n"
            "                    and frame.f_code.co_filename.endswith('parallel_common.py')):\n"
            "                process = frame.f_locals.get('process')\n"
            "                cleanup = frame.f_locals.get('cleanup_active')\n"
            "                source = linecache.getline(frame.f_code.co_filename, frame.f_lineno)\n"
            "                if ('cleanup_active = True' in source and cleanup is False\n"
            "                        and process is not None\n"
            "                        and process.returncode is not None):\n"
            "                    injected[0] = True\n"
            "                    os.kill(os.getpid(), signal.SIGTERM)\n"
            "                    handler = signal.getsignal(signal.SIGTERM)\n"
            "                    if callable(handler):\n"
            "                        handler(signal.SIGTERM, None)\n"
            "                    if mode == 'late-burst':\n"
            "                        for extra in (signal.SIGINT, signal.SIGHUP):\n"
            "                            os.kill(os.getpid(), extra)\n"
            "                            other = signal.getsignal(extra)\n"
            "                            if callable(other):\n"
            "                                other(extra, None)\n"
            "                    time.sleep(0.01)\n"
            "            return tracer\n"
            "        sys.settrace(tracer)\n"
            "    elif mode.startswith('cleanup-'):\n"
            "        point = mode[len('cleanup-'):]\n"
            "        burst = point.endswith('-burst')\n"
            "        if burst:\n"
            "            point = point[:-len('-burst')]\n"
            "        target = cleanup_lines()[point]\n"
            "        injected = [False]\n"
            "        def cleanup_tracer(frame, event, arg):\n"
            "            if (event == 'line' and not injected[0]\n"
            "                    and frame.f_code is c.execute_guarded.__code__\n"
            "                    and frame.f_lineno == target\n"
            "                    and frame.f_locals.get('returncode') is not None):\n"
            "                injected[0] = True\n"
            "                os.kill(os.getpid(), signal.SIGTERM)\n"
            "                if burst:\n"
            "                    for extra in (signal.SIGINT, signal.SIGHUP):\n"
            "                        os.kill(os.getpid(), extra)\n"
            "                time.sleep(0.01)\n"
            "            return cleanup_tracer\n"
            "        sys.settrace(cleanup_tracer)\n"
            "    elif mode == 'external-cleanup':\n"
            "        signaller = subprocess.Popen(\n"
            "            [sys.executable, '-I', str(Path(script).with_name('external_signaller.py')),\n"
            "             str(os.getpid()), pid_file],\n"
            "            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)\n"
            "    launches = 0\n"
            "    launches_to_run = 3 if mode in ('late-normal', 'late-burst') else 1\n"
            "    for index in range(launches_to_run):\n"
            "        launches += 1\n"
            "        try:\n"
            "            c.execute_guarded(\n"
            "                ['/bin/sh', script, pid_file, grand_file, ready_file],\n"
            "                out_dir, f'probe{launches}',\n"
            "                timeout=(0.25 if mode == 'timeout' else 30.0),\n"
            "                address_limit_bytes=256 * 1024 * 1024)\n"
            "        except c.SignalExit as error:\n"
            "            signum = error.signum\n"
            "            break\n"
            "        except c.HarnessError as error:\n"
            "            if mode != 'timeout' or 'timeout' not in str(error):\n"
            "                raise\n"
            "            timed_out = True\n"
            "            break\n"
            "    if signaller is not None:\n"
            "        _, signaller_err = signaller.communicate(timeout=5)\n"
            "        if signaller.returncode != 0:\n"
            "            raise SystemExit(f'external signaller failed: {signaller_err}')\n"
            "    outcome = 'none'\n"
            "    if mode in ('late-normal', 'late-burst'):\n"
            "        sys.settrace(None)\n"
            "        if signum != int(signal.SIGTERM) or launches != 1:\n"
            "            raise SystemExit(f'late propagation failed signum={signum} launches={launches}')\n"
            "        outcome = 'propagated'\n"
            "    elif mode.startswith('cleanup-'):\n"
            "        sys.settrace(None)\n"
            "        expected = ((int(signal.SIGTERM), int(signal.SIGINT), int(signal.SIGHUP))\n"
            "                    if mode.endswith('-burst') else (int(signal.SIGTERM),))\n"
            "        if signum not in expected or launches != 1:\n"
            "            raise SystemExit(f'cleanup propagation failed mode={mode} signum={signum} launches={launches}')\n"
            "        outcome = 'propagated'\n"
            "    elif mode == 'external-cleanup':\n"
            "        if signum == int(signal.SIGTERM):\n"
            "            outcome = 'propagated'\n"
            "        elif signum == 0 and outer[0] == int(signal.SIGTERM):\n"
            "            outcome = 'after'\n"
            "        elif signum == 0 and outer[0] == 0:\n"
            "            outcome = 'absorbed'\n"
            "        else:\n"
            "            outcome = f'unexpected:{signum}:{outer[0]}'\n"
            "    elif signum == 0 and not timed_out:\n"
            "        raise SystemExit('execute_guarded did not raise')\n"
            "    child_pid = int(Path(pid_file).read_text().strip())\n"
            "    grand_pid = int(Path(grand_file).read_text().strip())\n"
            "    child_dead = wait_dead(child_pid)\n"
            "    grand_dead = wait_dead(grand_pid)\n"
            "    print(f'mode={mode} signum={signum} timeout={timed_out} launches={launches} '\n"
            "          f'outcome={outcome} child_alive={not child_dead} grandchild_alive={not grand_dead}')\n")
        return child_script, normal_script, harness

    def _run_signal_case(self, folder, harness, script, mode, sent, repeat):
        case = folder / f"{mode}-{repeat}"
        case.mkdir()
        lock_path = case / "private.lock"
        pid_file = case / "child.pid"
        grand_file = case / "grandchild.pid"
        ready_file = case / "ready"
        witness_file = case / "witness.txt"
        witness_proc = None
        if (mode in ("late-normal", "late-burst")
                or mode.startswith("cleanup-")
                or mode == "external-cleanup"):
            witness_file.write_text("external-witness-intact")
            witness_proc = subprocess.Popen(
                [sys.executable, "-I", "-c",
                 "import pathlib, sys, time; "
                 "pathlib.Path(sys.argv[1]).write_text('external-witness-intact'); "
                 "time.sleep(30)", str(witness_file)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 5.0
            while witness_file.read_text() != "external-witness-intact" \
                    and time.monotonic() < deadline:
                time.sleep(0.01)
        proc = subprocess.Popen(
            [sys.executable, "-I", str(harness), mode, str(lock_path),
             str(case), str(pid_file), str(grand_file), str(ready_file),
             str(script)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        outcome = None
        try:
            if mode in ("running", "mixed"):
                deadline = time.monotonic() + 5.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.01)
                if not ready_file.exists():
                    stdout, stderr = proc.communicate(timeout=2)
                    self.fail(f"harness did not reach ready: {stderr}")
                # Probe that the private test lock is genuinely held while
                # the child runs (not the shared production lock).
                probe = open(lock_path, "a+b")
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    probe.close()
                for signum in sent:
                    proc.send_signal(signum)
            stdout, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertIn(f"mode={mode}", stdout)
            self.assertIn("child_alive=False", stdout)
            self.assertIn("grandchild_alive=False", stdout)
            self.assertIn(f"timeout={mode == 'timeout'}", stdout)
            observed = int(stdout.split("signum=", 1)[1].split()[0])
            launches = int(stdout.split("launches=", 1)[1].split()[0])
            self.assertEqual(launches, 1, stdout)
            if mode == "running":
                self.assertEqual(observed, int(sent[0]), stdout)
            elif mode == "mixed":
                self.assertIn(observed, {int(value) for value in sent}, stdout)
            elif mode == "timeout":
                self.assertEqual(observed, 0, stdout)
            elif mode == "launch":
                self.assertIn(observed, {
                    int(signal.SIGTERM), int(signal.SIGHUP), int(signal.SIGINT)})
            elif mode in ("late-normal", "late-burst"):
                self.assertEqual(observed, int(signal.SIGTERM), stdout)
            elif mode.startswith("cleanup-"):
                if mode.endswith("-burst"):
                    self.assertIn(observed, {
                        int(signal.SIGTERM), int(signal.SIGINT),
                        int(signal.SIGHUP)}, stdout)
                else:
                    self.assertEqual(observed, int(signal.SIGTERM), stdout)
            elif mode == "external-cleanup":
                outcome = stdout.split("outcome=", 1)[1].split()[0]
                self.assertIn(outcome, {"propagated", "after", "absorbed"},
                              stdout)
            else:
                self.assertEqual(observed, 0, stdout)
            if witness_proc is not None:
                self.assertIsNone(witness_proc.poll())
                self.assertEqual(witness_file.read_text(),
                                 "external-witness-intact")
            self._assert_private_lock_free(lock_path)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
            if witness_proc is not None and witness_proc.poll() is None:
                witness_proc.kill()
                witness_proc.communicate()
        return outcome

    def test_signal_bursts_timeout_launch_and_late_exit_private_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            child_script, normal_script, harness = self._signal_fixture(folder)
            scenarios = (
                ("running", child_script, (signal.SIGTERM,)),
                ("running", child_script, (signal.SIGINT,)),
                ("running", child_script, (signal.SIGHUP,)),
                ("mixed", child_script,
                 (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)),
                ("mixed", child_script,
                 (signal.SIGINT, signal.SIGTERM, signal.SIGHUP,
                  signal.SIGTERM)),
                ("launch", child_script, ()),
                ("timeout", child_script, ()),
                ("late-normal", normal_script, ()),
                ("late-burst", normal_script, ()),
            )
            for index, (mode, script, sent) in enumerate(scenarios):
                for repeat in range(3):
                    with self.subTest(mode=mode, sent=sent, repeat=repeat):
                        self._run_signal_case(
                            folder, harness, script, mode, sent,
                            f"{index}-{repeat}")

    def test_signal_after_cleanup_flag_points_and_external_untraced_private_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            _child, normal_script, harness = self._signal_fixture(folder)
            external_script = folder / "external.sh"
            index = 0
            for point in ("after-flag", "masked", "killloop", "restore"):
                for burst in (False, True):
                    mode = f"cleanup-{point}" + ("-burst" if burst else "")
                    for repeat in range(2):
                        with self.subTest(mode=mode, repeat=repeat):
                            self._run_signal_case(
                                folder, harness, normal_script, mode, (),
                                f"c{index}-{repeat}")
                    index += 1
            # External untraced SIGTERM: the signaller waits until the leader
            # has been reaped (and its background descendant is still in the
            # group), then signals the driver during cleanup.  An unabsorbed
            # outcome is required; 'after' is a harmless scheduling race and
            # is not counted as proof.
            propagated = 0
            for attempt in range(12):
                outcome = self._run_signal_case(
                    folder, harness, external_script, "external-cleanup", (),
                    f"e{attempt}")
                self.assertNotEqual(outcome, "absorbed", f"attempt {attempt}")
                if outcome == "propagated":
                    propagated += 1
                if propagated >= 4:
                    break
            self.assertGreaterEqual(propagated, 4)

    def test_private_signal_lock_under_over_ten_seconds_shared_contention(self):
        # Simulate an external long (>10 s) holder of a shared-style lock in a
        # private path.  The light signal test uses its own private lock and
        # must complete promptly; the external holder/witness stays intact.
        # The real /tmp/catory-heavy.lock is never artificially blocked.
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            child_script, _normal, harness = self._signal_fixture(folder)
            shared_lock = folder / "external-shared.lock"
            ready = folder / "holder-ready"
            witness = folder / "witness.txt"
            witness.write_text("external-witness-intact")
            holder_script = folder / "holder.py"
            holder_script.write_text(
                "import fcntl, sys, time\n"
                "from pathlib import Path\n"
                "lock_path, ready_path, witness_path = sys.argv[1:4]\n"
                "with open(lock_path, 'a+b') as stream:\n"
                "    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)\n"
                "    Path(witness_path).write_text('external-witness-intact')\n"
                "    Path(ready_path).write_text('ready')\n"
                "    time.sleep(10.5)\n")
            holder = subprocess.Popen(
                [sys.executable, "-I", str(holder_script), str(shared_lock),
                 str(ready), str(witness)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 5.0
                while not ready.exists() and time.monotonic() < deadline:
                    if holder.poll() is not None:
                        self.fail("external lock holder exited early")
                    time.sleep(0.01)
                self.assertTrue(ready.exists())
                started = time.monotonic()
                self._run_signal_case(
                    folder, harness, child_script, "mixed",
                    (signal.SIGTERM, signal.SIGINT, signal.SIGHUP),
                    "contention")
                signal_elapsed = time.monotonic() - started
                self.assertLess(signal_elapsed, 5.0)
                # External holder is still alive and still owns its lock.
                self.assertIsNone(holder.poll())
                probe = open(shared_lock, "a+b")
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    probe.close()
                self.assertEqual(witness.read_text(),
                                 "external-witness-intact")
                # Wait past the old 10 s shared-lock retry bound while the
                # external holder remains alive, proving no dependence on it.
                while time.monotonic() - started < 10.2:
                    if holder.poll() is not None:
                        self.fail("external lock holder did not last >10 s")
                    time.sleep(0.05)
                self.assertIsNone(holder.poll())
                probe = open(shared_lock, "a+b")
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    probe.close()
                self.assertEqual(witness.read_text(),
                                 "external-witness-intact")
                stdout, stderr = holder.communicate(timeout=5)
                self.assertEqual(holder.returncode, 0, stderr)
                print(
                    f"\ncontention proof: external_holder_s>=10.2 "
                    f"signal_case_s={signal_elapsed:.3f} witness=intact")
            finally:
                if holder.poll() is None:
                    holder.kill()
                    holder.communicate()


class SavedReports(unittest.TestCase):
    HISTORICAL_TEST_PARALLEL_SHA256 = (
        "a3f247a00b35f7aef56eefb3c8e9467fd78a2f526b3df97dc8ed7f08a759ad79")

    def test_archived_ny128_reports_preserved_distinct(self):
        profile_path = HERE / "results" / "ny128-profile-traced.json"
        campaign_path = HERE / "results" / "ny128-parallel-traced.json"
        # Archives are preserved byte-for-byte; they record the harness state
        # of the previous delivery (including test_parallel.py a3f247a0...).
        self.assertEqual(
            common.sha256_file(profile_path),
            "21cecd301e8a9fa6d2af49e58d9943c2600ca774ce4cb1f3e1a069e9852eec80")
        self.assertEqual(
            common.sha256_file(campaign_path),
            "d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67")
        profile = json.loads(profile_path.read_text())
        campaign = json.loads(campaign_path.read_text())
        self.assertEqual(profile["schema"], "catory-phase5-parallel-profile-v1")
        self.assertEqual(campaign["schema"], "catory-phase5-parallel-v1")
        self.assertTrue(campaign["passed"], campaign["failures"])
        self.assertEqual(profile["provenance"]["reference_commit"],
                         gen_parallel.REFERENCE_COMMIT)
        self.assertEqual(campaign["provenance"]["reference_commit"],
                         gen_parallel.REFERENCE_COMMIT)
        self.assertEqual(
            profile["provenance"]["harness_files_sha256"]["src/profile_tail.blood"],
            "fb47513c1fa995d27b8e65ac8a7cdbc4659e9568149635b908acaec6569202ee")
        self.assertEqual(
            campaign["provenance"]["harness_files_sha256"]["test_parallel.py"],
            self.HISTORICAL_TEST_PARALLEL_SHA256)
        self.assertNotIn("stdout_path", profile["cost"])
        self.assertNotIn("stderr_path", profile["cost"])
        self.assertGreaterEqual(len(profile["profile"]["passes"]), 1)
        self.assertEqual(profile["profile"]["passes"][-1]["status"], "accept")
        main_loop = profile["profile"]["main_loop_ns"]
        shares = profile["profile"]["shares_of_main_loop"]
        self.assertIn("stencil_ns", shares)
        self.assertIn("update_ns", shares)
        self.assertIn("reduction_ns", shares)
        self.assertGreater(main_loop, 0)
        self.assertEqual(campaign["case"]["rounds"], 3)
        self.assertEqual(campaign["case"]["thread_counts"], [1, 2, 4, 8, 16])
        self.assertEqual(campaign["case"]["max_passes"], 16)
        self.assertEqual(campaign["case"]["max_stagnant_passes"], 2)
        self.assertEqual(set(campaign["configs"]), {"t1", "t2", "t4", "t8", "t16"})
        self.assertTrue(campaign["determinism"]["parallel_configs_2_16_single_sha"])
        self.assertTrue(campaign["determinism"]["t1_matches_reference_numerically"])
        self.assertGreaterEqual(len(campaign["reference"]["passes_last"]), 1)
        for name, entry in campaign["configs"].items():
            self.assertEqual(len(entry["samples_detail"]), 3)
            self.assertGreaterEqual(len(entry["passes_last"]), 1)
            self.assertEqual(entry["passes_last"][-1]["status"], "accept")
            self.assertEqual(
                entry["passes_last"][-1]["total_iterations"],
                entry["iterations"])
            for sample in entry["samples_detail"]:
                self.assertTrue(sample["validation"]["passed"])
                self.assertTrue(sample["comparison_to_reference"]["passed"])
                self.assertLessEqual(sample["true_relative_residual"], 1e-10)
                self.assertTrue(sample["comparison_to_reference"]
                                ["witness_worst_relative_gap"] <= 1e-10)
                self.assertGreaterEqual(sample["tasks"]["actual_max"], 1)

    def test_ny128_future_regression_fingerprints_match_intact_archive(self):
        expected = load_verified_ny128_archive()
        self.assertEqual(expected, NY128_EXPECTED_STDOUT_SHA256)
        self.assertEqual(
            set(expected), {"reference", "t1", "t2", "t4", "t8", "t16"})
        campaign = json.loads(NY128_ARCHIVE_PATH.read_text())
        mutations = (
            ("reference", lambda c: c["reference"].__setitem__(
                "stdout_sha256_set", ["0" * 64])),
            ("t1", lambda c: c["configs"]["t1"].__setitem__(
                "stdout_sha256_set", ["1" * 64])),
            ("t2", lambda c: c["configs"]["t2"].__setitem__(
                "stdout_sha256_set", ["2" * 64])),
            ("t16", lambda c: c["configs"]["t16"]["samples_detail"][0].__setitem__(
                "stdout_sha256", "f" * 64)),
            ("determinism", lambda c: c["determinism"].__setitem__(
                "parallel_configs_2_16_stdout_sha256", "e" * 64)),
        )
        for label, mutate in mutations:
            broken = json.loads(json.dumps(campaign))
            mutate(broken)
            with self.subTest(label=label):
                with self.assertRaises(AssertionError):
                    verify_ny128_archive_fingerprints(broken)
        with tempfile.TemporaryDirectory() as temporary:
            tampered = Path(temporary) / "ny128-parallel-traced.json"
            tampered.write_text(
                NY128_ARCHIVE_PATH.read_text().replace(
                    expected["t2"], "0" * 64, 1))
            with self.assertRaisesRegex(AssertionError, "archive SHA-256 changed"):
                load_verified_ny128_archive(tampered)

    def test_archived_ny256_report_preserved_distinct(self):
        campaign_path = HERE / "results" / "ny256-parallel-traced.json"
        self.assertEqual(
            common.sha256_file(campaign_path),
            "71b50c4b602cf1b9a7e6dad6edf34256f2948302449115e4dce34b73953c9414")
        campaign = json.loads(campaign_path.read_text())
        self.assertEqual(campaign["schema"], "catory-phase5-parallel-v1")
        self.assertEqual(campaign["kind"], "ny256-thread-campaign")
        self.assertTrue(campaign["passed"], campaign["failures"])
        self.assertEqual(campaign["failures"], [])
        self.assertEqual(campaign["provenance"]["reference_commit"],
                         gen_parallel.REFERENCE_COMMIT)
        # The ny=256 report JSON is preserved byte-for-byte with its historical
        # ny<=256 binary and source hashes (distinct from the ny<=512 binaries).
        self.assertEqual(
            campaign["provenance"]["parallel_binary_sha256"],
            "26b23d6eff5df540afa2d39d579e8091123bee1d19fe4ca4933787d8e1a76349")
        self.assertEqual(
            campaign["provenance"]["reference_binary_sha256"],
            bench.REFERENCE_256_BINARY_SHA256)
        self.assertEqual(
            campaign["provenance"]["parallel_generated_source_sha256"],
            "29259b669235c3269f1291da8928fec2c0e70aaf1519f5cc3e9a3903c219c494")
        # The ny=256 report JSON is preserved byte-for-byte; its provenance
        # keeps the harness hashes measured at campaign time (test_parallel.py
        # d796ecd8, bench_parallel.py 722e0005), distinct from the delivered
        # files and without any new campaign or cap change.
        self.assertEqual(campaign["provenance"]["harness_files_sha256"]
                         ["test_parallel.py"],
                         "d796ecd84c23d463d509031ea637712e5769af3054c9aaed4ec634c66f5ba817")
        self.assertEqual(campaign["provenance"]["harness_files_sha256"]
                         ["bench_parallel.py"],
                         "722e0005d6b223edb96104bbffa9f1c70f39d24cfde8d2a9dcc8f09f88226ed0")
        self.assertEqual(campaign["provenance"]["harness_files_sha256"]
                         ["parallel_common.py"],
                         "f573b7a2693cae47f738159dbd45ba86b12c41d51e2d14d9441461d93bec5d61")
        self.assertEqual(campaign["case"]["ny"], 256)
        self.assertEqual(campaign["case"]["rounds"], 1)
        self.assertEqual(campaign["case"]["thread_counts"], [1, 2, 4, 8, 16])
        self.assertEqual(set(campaign["configs"]),
                         {"t1", "t2", "t4", "t8", "t16"})
        self.assertTrue(campaign["determinism"]["parallel_configs_2_16_single_sha"])
        self.assertTrue(campaign["determinism"]["t1_matches_reference_numerically"])
        for name, entry in campaign["configs"].items():
            self.assertEqual(entry["samples"], 1)
            self.assertEqual(entry["samples_detail"][0]["validation"]["passed"],
                             True)
            self.assertTrue(entry["samples_detail"][0]
                            ["comparison_to_reference"]["passed"])
            self.assertGreaterEqual(len(entry["passes_last"]), 1)
            self.assertEqual(
                [p["status"] for p in entry["passes_last"]][-1], "accept")
            self.assertEqual(entry["passes_last"][-1]["total_iterations"],
                             entry["iterations"])
            self.assertLessEqual(entry["true_relative_residual"], 1e-10)
            self.assertGreater(entry["timing"]["RSS_MiB"]["median"], 0)
        self.assertGreaterEqual(len(campaign["reference"]["passes_last"]), 1)
        self.assertEqual([p["status"] for p in
                          campaign["reference"]["passes_last"]][-1], "accept")
        self.assertLessEqual(campaign["reference"]["true_relative_residual"],
                             1e-10)

    def test_historical_reports_preserved_distinct_and_clean(self):
        historical_profile = json.loads(
            (HERE / "results" / "ny128-profile.json").read_text())
        historical_campaign = json.loads(
            (HERE / "results" / "ny128-parallel.json").read_text())
        old_commit = "4cf60dec0ca98bd4ac642b6a393ebe7453dd8df6"
        self.assertEqual(
            historical_profile["provenance"]["reference_commit"], old_commit)
        self.assertEqual(
            historical_campaign["provenance"]["reference_commit"], old_commit)
        self.assertNotIn("stdout_path", historical_profile["cost"])
        self.assertNotIn("stderr_path", historical_profile["cost"])
        self.assertEqual(historical_profile["profile"]["iterations"], 3107)


class Tier512Preparation(unittest.TestCase):
    @staticmethod
    def _synthetic_parsed(ny, *, residual=4e-11, analytic_gap=0.0,
                          rx_middle=0.0, total_fx=0.0, iterations=12527):
        counts = preflight.counts(ny)
        nx = counts["nx"]
        stride = nx + 1
        rows_cols = {
            "left_mid": (ny // 2, 0),
            "right_mid": (ny // 2, nx),
            "left_bottom": (0, 0),
            "right_top": (ny, nx),
            "center": (ny // 2, nx // 2),
        }
        witnesses = {}
        for name, (row, col) in rows_cols.items():
            x, y, ux, uy = bench.exact_witness_displacement(row, col, nx, ny)
            node = row * stride + col
            if name == "right_mid" and analytic_gap != 0.0:
                scale = max(abs(ux), abs(uy), 1e-12)
                uy = uy + analytic_gap * scale
            witnesses[name] = {
                "node": node, "x_m": x, "y_m": y, "ux_m": ux, "uy_m": uy,
            }
        energy = bench.EXACT_ENERGY * 0.99998
        return {
            "header": {
                "mode": "stencil", "ny": ny, "nodes": counts["nodes"],
                "elements": counts["elements"], "dofs": counts["dofs"],
                "free": counts["free_dofs"],
            },
            "iterations": iterations,
            "reported_relative_residual": residual,
            "true_relative_residual": residual,
            "external_work_J": 2.0 * energy,
            "strain_energy_J": energy,
            "strain_energy_over_exact": energy / bench.EXACT_ENERGY,
            "reaction": {
                "rx_middle_N": rx_middle, "ry_middle_N": 0.0, "rx_top_N": 0.0,
            },
            "balance": {
                "total_fx_N": total_fx, "total_fy_N": 0.0, "total_mz_Nm": 0.0,
            },
            "witnesses": witnesses,
        }

    @classmethod
    def _synthetic_run(cls, ny, threads, *, is_reference=False,
                       sha="a" * 64, parsed=None):
        counts = preflight.counts(ny)
        parsed = cls._synthetic_parsed(ny) if parsed is None else parsed
        validation = bench.validate_result(parsed, counts)
        timing = {
            "mode": "stencil", "ny": ny, "nodes": counts["nodes"],
            "elements": counts["elements"], "dofs": counts["dofs"],
            "free": counts["free_dofs"], "iterations": parsed["iterations"],
            "reported_relative_residual": parsed["reported_relative_residual"],
            "true_relative_residual": parsed["true_relative_residual"],
            "passes": [{
                "index": 1, "pass_iterations": parsed["iterations"],
                "total_iterations": parsed["iterations"],
                "reported_relative_residual": parsed["reported_relative_residual"],
                "true_relative_residual": parsed["true_relative_residual"],
                "best_true_relative_residual": parsed["true_relative_residual"],
                "status": "accept",
            }],
            "setup_ns": 1000, "assembly_ns": 2000, "solve_ns": 100000,
            "residual_ns": 5000, "write_ns": 500, "total_ns": 108500,
        }
        if not is_reference:
            timing.update({
                "threads_requested": threads,
                "pool_width": threads,
                "parallel": threads > 1,
                "tasks": threads,
                "tasks_apply": threads,
                "tasks_update": threads,
                "tasks_reduce": threads,
                "threshold_dofs": bench.PARALLEL_MIN,
                "solve_stencil_ns": 40000,
                "solve_update_ns": 20000,
                "solve_reduction_ns": 30000,
                "solve_check_ns": 10000,
            })
        return {
            "counts": counts,
            "parsed": parsed,
            "timing": timing,
            "cost": {
                "wall_s": 0.1, "user_s": 0.1, "system_s": 0.0, "cpu_s": 0.1,
                "peak_rss_kib": 40960, "peak_rss_MiB": 40.0,
                "guarded_monotonic_s": 0.1,
                "address_space_limit_bytes": preflight.hard_address_limit(
                    ny, threads, allocated=True),
                "timeout_s": preflight.case_timeout(ny),
            },
            "stdout_sha256": sha,
            "validation": validation,
            "preflight": {
                "host": {"memavailable_bytes": 16 * 1024 ** 3},
                "effective_available_bytes": 16 * 1024 ** 3,
                "required_bytes": preflight.allocation_budget(
                    ny, threads)["required_bytes"],
                "margin_bytes": 14 * 1024 ** 3,
                "swap_excluded": True,
                "threads": threads,
                "estimated_peak_bytes": preflight.allocation_budget(
                    ny, threads)["estimated_peak_bytes"],
                "allocated_vector_bytes": preflight.allocation_budget(
                    ny, threads)["vector_bytes"],
                "workspace_bytes": preflight.allocation_budget(
                    ny, threads)["workspace_bytes"],
                "thread_stack_bytes": preflight.allocation_budget(
                    ny, threads)["thread_stack_bytes"],
                "cgroup": {
                    "levels": [{}], "cgroup_v2_verified": True,
                    "limiting_constraint": None,
                },
            },
            "hard_guard": {
                "address_space_limit_bytes": preflight.hard_address_limit(
                    ny, threads, allocated=True),
                "timeout_s": preflight.case_timeout(ny),
                "threads": threads,
            },
        }

    def test_cap_coherence_512_and_514_rejected_everywhere(self):
        self.assertEqual(gen_parallel.COMPUTE_MAX_NY, 512)
        self.assertEqual(gen_parallel.COMPUTE_MAX_DOFS, 1_051_650)
        self.assertEqual(preflight.COMPUTE_MAX_NY, 512)
        self.assertEqual(preflight.COMPUTE_MAX_DOFS, 1_051_650)
        c512 = preflight.check_compute_allowed(512)
        self.assertEqual(c512["nx"], 1024)
        self.assertEqual(c512["nodes"], 525_825)
        self.assertEqual(c512["elements"], 1_048_576)
        self.assertEqual(c512["dofs"], 1_051_650)
        self.assertEqual(c512["free_dofs"], 1_051_647)
        self.assertEqual(c512["nnz"], 14_698_500)
        # All three binaries reject ny=514 immediately without heavy allocation.
        with preflight.HeavyLock():
            preflight.preflight_memory(2, 1, allocated=True)
            with tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                limit = 256 * 1024 * 1024
                for label, cmd in (
                    ("parallel-514", [str(PARALLEL), "stencil", "514", "10"]),
                    ("reference-514", [str(REFERENCE), "stencil", "514", "10"]),
                    ("profile-514", [str(PROFILE), "514", "10"]),
                ):
                    with self.subTest(label=label):
                        cost = common.execute_guarded(
                            cmd, folder, label, timeout=10.0,
                            address_limit_bytes=limit, check=False)
                        out, _ = common.read_bounded(cost["stdout_path"])
                        err, _ = common.read_bounded(cost["stderr_path"])
                        check_refused(self, out, err, cost, 2, "[2, 512]")
                # scale-ref dry 512 reports cap 512 without allocating vectors.
                cost = common.execute_guarded(
                    [str(REFERENCE), "dry", "512"], folder, "ref-dry-512",
                    timeout=10.0, address_limit_bytes=limit, check=True)
                out, _ = common.read_bounded(cost["stdout_path"])
                self.assertIn("dofs 1051650 free 1051647", out)
                self.assertIn("compute_cap_ny 512 dry_only true", out)
                self.assertIn("vectors 5 vector_bytes 42066000", out)
        with self.assertRaisesRegex(common.HarnessError, "ny <= 512"):
            bench.measure(514, 1, (1,))
        with self.assertRaisesRegex(preflight.PreflightError, "ny<=512"):
            bench.run_one(PARALLEL, 514, "stencil", threads=1)

    def test_timeout_scales_monotonically_with_size(self):
        t16 = preflight.case_timeout(16)
        t128 = preflight.case_timeout(128)
        t256 = preflight.case_timeout(256)
        t512 = preflight.case_timeout(512)
        self.assertGreaterEqual(t16, preflight.TIMEOUT_BASE_S)
        self.assertLess(t16, t128)
        self.assertLess(t128, t256)
        self.assertLess(t256, t512)
        self.assertEqual(t512, 1346.628)
        self.assertLessEqual(t512, preflight.TIMEOUT_MAX_S)
        run = bench.run_one(PARALLEL, 16, "stencil", threads=1)
        self.assertEqual(run["hard_guard"]["timeout_s"], t16)
        self.assertEqual(
            run["hard_guard"]["timeout_policy"]["reference_ny"],
            preflight.TIMEOUT_REFERENCE_NY)

    def test_analytic_validation_enforced_from_512_and_strict_checks(self):
        c512 = preflight.counts(512)
        c256 = preflight.counts(256)
        good_512 = self._synthetic_parsed(512, analytic_gap=4.3e-4)
        res_good = bench.validate_result(good_512, c512)
        self.assertTrue(res_good["passed"], res_good["failures"])
        self.assertTrue(res_good["witness_analytic_required_for_acceptance"])
        self.assertTrue(res_good["witness_analytic_finite"])
        self.assertLessEqual(res_good["witness_analytic_max_relative_gap"], 5e-3)
        # Gap > 5e-3 rejected at ny=512, informational only at ny=256.
        bad_gap_512 = self._synthetic_parsed(512, analytic_gap=5.1e-3)
        res_bad = bench.validate_result(bad_gap_512, c512)
        self.assertFalse(res_bad["passed"])
        self.assertIn("witness_analytic_within_tolerance", res_bad["failures"])
        gap_256 = self._synthetic_parsed(256, analytic_gap=5.1e-3)
        res_256 = bench.validate_result(gap_256, c256)
        self.assertTrue(res_256["passed"], res_256["failures"])
        self.assertFalse(res_256["witness_analytic_required_for_acceptance"])
        # Non-finite analytic witness rejected at both 256 and 512.
        for ny, c in ((256, c256), (512, c512)):
            for bad_val in (float("nan"), float("inf")):
                broken = self._synthetic_parsed(ny)
                broken["witnesses"]["right_mid"]["uy_m"] = bad_val
                res = bench.validate_result(broken, c)
                self.assertFalse(res["passed"])
                self.assertFalse(res["witness_analytic_finite"])
                self.assertIn("witness_analytic_finite", res["failures"])
                self.assertIn("all_numeric_finite", res["failures"])
        # True residual > 1e-10, bad reaction, bad balance all rejected at 512.
        bad_res = bench.validate_result(
            self._synthetic_parsed(512, residual=1.01e-10), c512)
        self.assertFalse(bad_res["passed"])
        self.assertIn("true_residual_within_accept", bad_res["failures"])
        bad_react = bench.validate_result(
            self._synthetic_parsed(512, rx_middle=bench.TRACTION * 1e-7), c512)
        self.assertFalse(bad_react["passed"])
        self.assertIn("support_reaction_middle_x", bad_react["failures"])
        bad_bal = bench.validate_result(
            self._synthetic_parsed(512, total_fx=bench.TRACTION * 1e-7), c512)
        self.assertFalse(bad_bal["passed"])
        self.assertIn("balance_fx", bad_bal["failures"])

    def test_stop_on_first_failure_preserves_partial_results_at_512(self):
        # Case A: validation failure at t4 stops before t8 and t16, keeping
        # reference, t1, t2, and the failing t4 record.
        calls_a = []

        def runner_a(_binary, ny, _mode, *, threads, is_reference=False):
            calls_a.append(("ref" if is_reference else f"t{threads}", ny))
            if is_reference:
                return self._synthetic_run(ny, 1, is_reference=True, sha="1" * 64)
            if threads == 1:
                return self._synthetic_run(ny, 1, sha="1" * 64)
            if threads == 4:
                bad = self._synthetic_parsed(ny, analytic_gap=6.0e-3)
                return self._synthetic_run(ny, 4, sha="2" * 64, parsed=bad)
            return self._synthetic_run(ny, threads, sha="2" * 64)

        with tempfile.TemporaryDirectory() as temporary:
            private_lock = Path(temporary) / "private.lock"
            report_a = bench.measure(
                512, 1, (1, 2, 4, 8, 16), runner=runner_a,
                verify_binaries=False, lock_path=private_lock)
        self.assertEqual(
            calls_a, [("ref", 512), ("t1", 512), ("t2", 512), ("t4", 512)])
        self.assertFalse(report_a["passed"])
        self.assertFalse(report_a["completed"])
        self.assertTrue(report_a["stopped_on_first_failure"])
        self.assertEqual(report_a["stopped_at"]["config"], "t4")
        self.assertEqual(report_a["stopped_at"]["stage"], "validation")
        self.assertEqual(report_a["reference"]["samples"], 1)
        self.assertEqual(set(report_a["configs"]), {"t1", "t2", "t4"})
        self.assertEqual(
            report_a["partial_results"]["completed_configs"],
            {"t1": 1, "t2": 1, "t4": 1})
        serialized = json.dumps(
            bench._json_safe(report_a), indent=2, allow_nan=False)
        self.assertIn('"stopped_on_first_failure": true', serialized)

        # Case B: execution error (timeout/crash) at t2 stops before t4..t16,
        # preserving reference and t1 partial results.
        calls_b = []

        def runner_b(_binary, ny, _mode, *, threads, is_reference=False):
            calls_b.append(("ref" if is_reference else f"t{threads}", ny))
            if is_reference:
                return self._synthetic_run(ny, 1, is_reference=True, sha="1" * 64)
            if threads == 1:
                return self._synthetic_run(ny, 1, sha="1" * 64)
            if threads == 2:
                raise common.HarnessError("t2 exceeded bounded timeout")
            return self._synthetic_run(ny, threads, sha="2" * 64)

        with tempfile.TemporaryDirectory() as temporary:
            private_lock = Path(temporary) / "private.lock"
            report_b = bench.measure(
                512, 1, (1, 2, 4, 8, 16), runner=runner_b,
                verify_binaries=False, lock_path=private_lock)
        self.assertEqual(calls_b, [("ref", 512), ("t1", 512), ("t2", 512)])
        self.assertFalse(report_b["passed"])
        self.assertFalse(report_b["completed"])
        self.assertTrue(report_b["stopped_on_first_failure"])
        self.assertEqual(report_b["stopped_at"]["config"], "t2")
        self.assertEqual(report_b["stopped_at"]["stage"], "execution")
        self.assertEqual(report_b["reference"]["samples"], 1)
        self.assertEqual(set(report_b["configs"]), {"t1"})

    def test_small_real_campaign_ny8_end_to_end(self):
        report = bench.measure(8, 1, (1, 2, 4))
        self.assertTrue(report["passed"], report["failures"])
        self.assertTrue(report["completed"])
        self.assertFalse(report["stopped_on_first_failure"])
        self.assertIsNone(report["stopped_at"])
        self.assertEqual(report["reference"]["samples"], 1)
        self.assertEqual(set(report["configs"]), {"t1", "t2", "t4"})
        self.assertTrue(report["determinism"]["t1_matches_reference_numerically"])
        self.assertTrue(report["determinism"]["parallel_configs_2_16_single_sha"])
        self.assertFalse(report["case"]["witness_analytic_enforced"])
        self.assertEqual(report["case"]["witness_analytic_required_min_ny"], 512)
        self.assertEqual(report["case"]["witness_analytic_tolerance"], 5e-3)
        self.assertIn("raw_quantities", report["reference"])
        self.assertIn("witnesses", report["reference"]["raw_quantities"])
        self.assertIn("energy", report["reference"]["raw_quantities"])
        self.assertIn("reaction", report["reference"]["raw_quantities"])
        self.assertIn("balance", report["reference"]["raw_quantities"])
        self.assertIn("residuals", report["reference"]["raw_quantities"])
        self.assertTrue(report["reference"]["raw_stdout"])
        self.assertTrue(report["configs"]["t1"]["samples_detail"][0]["raw_stdout"])
        self.assertFalse(report["determinism"]["repeatability_proven"])
        self.assertTrue(report["determinism"]["repeat_one_warning"])


class HarnessInjectionAndPersistence(unittest.TestCase):
    @staticmethod
    def _synthetic_run_with_raw(ny, threads, *, is_reference=False,
                                sha="a" * 64, parsed=None):
        run = Tier512Preparation._synthetic_run(
            ny, threads, is_reference=is_reference, sha=sha, parsed=parsed)
        label = "p5scale" if is_reference else "p5parallel"
        run["raw_stdout"] = (
            f"# {label} mode stencil ny {ny} synthetic\n"
            f"residual iterations {run['parsed']['iterations']}\n"
        )
        run["raw_stdout_truncated"] = False
        run["raw_quantities"] = bench.extract_raw_quantities(run["parsed"])
        return run

    def test_t16_signal_and_oserror_preserve_acquisitions_and_atomic_out(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            out_sig = folder / "t16-signal.json"
            writes = []

            def hook(stage, path):
                data = json.loads(path.read_text())
                writes.append((stage, data["status"], data["partial"],
                               data["reference"]["samples"],
                               sorted(data["configs"])))

            def runner_signal(_binary, ny, _mode, *, threads, is_reference=False):
                if is_reference:
                    return self._synthetic_run_with_raw(
                        ny, 1, is_reference=True, sha="1" * 64)
                if threads == 1:
                    return self._synthetic_run_with_raw(ny, 1, sha="1" * 64)
                if threads == 16:
                    raise common.SignalExit(signal.SIGTERM)
                return self._synthetic_run_with_raw(ny, threads, sha="2" * 64)

            report = bench.measure(
                512, 1, (1, 2, 4, 8, 16),
                runner=runner_signal, verify_binaries=False,
                out_path=out_sig, lock_path=lock_path, after_write_hook=hook,
            )
            self.assertEqual(
                [w[0] for w in writes],
                ["init", "reference", "t1", "t2", "t4", "t8"],
            )
            self.assertTrue(all(w[2] is True for w in writes))
            saved = json.loads(out_sig.read_text())
            self.assertFalse(saved["passed"])
            self.assertFalse(saved["completed"])
            self.assertTrue(saved["partial"])
            self.assertEqual(saved["status"], "interrupted")
            self.assertEqual(saved["interrupted_signal"], int(signal.SIGTERM))
            self.assertEqual(saved["stopped_at"]["config"], "t16")
            self.assertEqual(saved["stopped_at"]["stage"], "signal")
            self.assertEqual(saved["reference"]["samples"], 1)
            self.assertEqual(set(saved["configs"]), {"t1", "t2", "t4", "t8"})
            for field in ("witnesses", "energy", "reaction", "balance", "residuals"):
                self.assertIn(field, saved["reference"]["raw_quantities"])
                self.assertIn(field, saved["configs"]["t8"]["raw_quantities"])
                self.assertIn(
                    field,
                    saved["configs"]["t8"]["samples_detail"][0]["raw_quantities"],
                )
            self.assertIn("p5scale", saved["reference"]["raw_stdout"])
            self.assertIn("p5parallel", saved["configs"]["t8"]["raw_stdout"])
            self.assertEqual(report["interrupted_signal"], int(signal.SIGTERM))

            # OSError at t16 must also preserve reference + t1..t8 atomically.
            out_os = folder / "t16-oserror.json"

            def runner_oserror(_binary, ny, _mode, *, threads, is_reference=False):
                if is_reference:
                    return self._synthetic_run_with_raw(
                        ny, 1, is_reference=True, sha="1" * 64)
                if threads == 1:
                    return self._synthetic_run_with_raw(ny, 1, sha="1" * 64)
                if threads == 16:
                    raise OSError("simulated EIO at t16")
                return self._synthetic_run_with_raw(ny, threads, sha="2" * 64)

            report_os = bench.measure(
                512, 1, (1, 2, 4, 8, 16),
                runner=runner_oserror, verify_binaries=False,
                out_path=out_os, lock_path=lock_path,
            )
            saved_os = json.loads(out_os.read_text())
            self.assertFalse(report_os["passed"])
            self.assertFalse(saved_os["completed"])
            self.assertTrue(saved_os["partial"])
            self.assertEqual(saved_os["stopped_at"]["config"], "t16")
            self.assertEqual(saved_os["stopped_at"]["stage"], "execution")
            self.assertEqual(saved_os["stopped_at"]["error_type"], "OSError")
            self.assertEqual(saved_os["reference"]["samples"], 1)
            self.assertEqual(set(saved_os["configs"]), {"t1", "t2", "t4", "t8"})

    def test_signal_between_variants_and_after_final_write_preserves_acquisitions(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            # Signal between t4 and t8 via real SIGTERM to self right after t4 write.
            out_between = folder / "between.json"
            launched = []

            def runner_ok(_binary, ny, _mode, *, threads, is_reference=False):
                launched.append("ref" if is_reference else f"t{threads}")
                sha = "1" * 64 if (is_reference or threads == 1) else "2" * 64
                return self._synthetic_run_with_raw(
                    ny, threads, is_reference=is_reference, sha=sha)

            def hook_between(stage, _path):
                if stage == "t4":
                    os.kill(os.getpid(), signal.SIGTERM)

            report_between = bench.measure(
                512, 1, (1, 2, 4, 8, 16),
                runner=runner_ok, verify_binaries=False,
                out_path=out_between, lock_path=lock_path,
                after_write_hook=hook_between,
            )
            self.assertEqual(launched, ["ref", "t1", "t2", "t4"])
            saved_between = json.loads(out_between.read_text())
            self.assertFalse(saved_between["completed"])
            self.assertTrue(saved_between["partial"])
            self.assertEqual(saved_between["interrupted_signal"], int(signal.SIGTERM))
            self.assertEqual(saved_between["stopped_at"]["config"], "t8")
            self.assertEqual(saved_between["stopped_at"]["stage"], "signal")
            self.assertEqual(set(saved_between["configs"]), {"t1", "t2", "t4"})
            self.assertEqual(report_between["interrupted_signal"], int(signal.SIGTERM))

            # Signal right after final write (after t16 persisted): keep ALL acquisitions.
            out_after = folder / "after-write.json"
            launched_after = []

            def runner_after(_binary, ny, _mode, *, threads, is_reference=False):
                launched_after.append("ref" if is_reference else f"t{threads}")
                sha = "1" * 64 if (is_reference or threads == 1) else "2" * 64
                return self._synthetic_run_with_raw(
                    ny, threads, is_reference=is_reference, sha=sha)

            def hook_after(stage, _path):
                if stage == "t16":
                    os.kill(os.getpid(), signal.SIGTERM)

            report_after = bench.measure(
                512, 1, (1, 2, 4, 8, 16),
                runner=runner_after, verify_binaries=False,
                out_path=out_after, lock_path=lock_path,
                after_write_hook=hook_after,
            )
            self.assertEqual(
                launched_after, ["ref", "t1", "t2", "t4", "t8", "t16"])
            saved_after = json.loads(out_after.read_text())
            self.assertTrue(saved_after["completed"])
            self.assertEqual(saved_after["interrupted_signal"], int(signal.SIGTERM))
            self.assertEqual(saved_after["reference"]["samples"], 1)
            self.assertEqual(
                set(saved_after["configs"]), {"t1", "t2", "t4", "t8", "t16"})
            self.assertEqual(report_after["interrupted_signal"], int(signal.SIGTERM))

    def test_exclusive_output_reservation_refuses_overwrite_and_concurrent_race(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            existing = folder / "existing.json"
            existing.write_text('{"sentinel": "intact"}\n')
            with self.assertRaisesRegex(
                common.HarnessError, "refusing to overwrite"
            ):
                bench.measure(
                    8, 1, (1,),
                    runner=lambda *a, **kw: self._synthetic_run_with_raw(
                        8, 1, is_reference=kw.get("is_reference", False)),
                    verify_binaries=False, out_path=existing, lock_path=lock_path,
                )
            self.assertEqual(existing.read_text(), '{"sentinel": "intact"}\n')
            # Concurrent race on reserve_output_path: strictly 1 winner.
            raced = folder / "raced.json"
            barrier = threading.Barrier(6)
            wins = []
            conflicts = []
            guard = threading.Lock()

            def racer():
                barrier.wait()
                try:
                    bench.reserve_output_path(raced)
                    with guard:
                        wins.append(1)
                except FileExistsError:
                    with guard:
                        conflicts.append(1)

            threads = [threading.Thread(target=racer) for _ in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            self.assertEqual(len(wins), 1)
            self.assertEqual(len(conflicts), 5)

    def test_parsing_error_preserves_bounded_stdout_without_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            # Short malformed stdout
            bad_short = folder / "bad_short.sh"
            bad_short.write_text(
                "#!/bin/sh\n"
                "echo 'corrupted header line without fields'\n"
                "echo 'extra malformed payload 12345'\n"
                "exit 0\n"
            )
            bad_short.chmod(0o755)
            with self.assertRaises(common.HarnessError) as ctx_short:
                bench.run_one(
                    bad_short, 8, "stencil", threads=2,
                    verify_artifacts=False, lock_path=lock_path,
                )
            diag_short = getattr(ctx_short.exception, "diagnostics", {})
            self.assertEqual(diag_short.get("stage"), "parsing")
            self.assertIn("corrupted header line", diag_short.get("raw_stdout", ""))
            self.assertFalse(diag_short.get("raw_stdout_truncated"))

            # Oversized (>16 KiB) malformed stdout must be bounded.
            bad_big = folder / "bad_big.sh"
            bad_big.write_text(
                "#!/bin/sh\n"
                "python3 -I -c \"print('X' * 20000)\"\n"
                "exit 0\n"
            )
            bad_big.chmod(0o755)
            with self.assertRaises(common.HarnessError) as ctx_big:
                bench.run_one(
                    bad_big, 8, "stencil", threads=2,
                    verify_artifacts=False, lock_path=lock_path,
                )
            diag_big = getattr(ctx_big.exception, "diagnostics", {})
            self.assertEqual(diag_big.get("stage"), "parsing")
            self.assertTrue(diag_big.get("raw_stdout_truncated"))
            self.assertLessEqual(
                len(diag_big.get("raw_stdout", "").encode("utf-8")),
                bench.RAW_OUTPUT_CAPTURE_LIMIT,
            )

            # End-to-end in measure(): parsing error at t2 preserves ref + t1 + bounded stdout.
            out_parse = folder / "parse-fail.json"

            def runner_parse(_binary, ny, mode, *, threads, is_reference=False):
                if is_reference:
                    return self._synthetic_run_with_raw(
                        ny, 1, is_reference=True, sha="1" * 64)
                if threads == 1:
                    return self._synthetic_run_with_raw(ny, 1, sha="1" * 64)
                return bench.run_one(
                    bad_short, ny, mode, threads=threads,
                    verify_artifacts=False, lock_path=lock_path,
                )

            report = bench.measure(
                8, 1, (1, 2, 4),
                runner=runner_parse, verify_binaries=False,
                out_path=out_parse, lock_path=lock_path,
            )
            saved = json.loads(out_parse.read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(saved["stopped_at"]["config"], "t2")
            self.assertEqual(saved["stopped_at"]["stage"], "parsing")
            self.assertIn(
                "corrupted header line", saved["stopped_at"]["raw_stdout"])
            self.assertEqual(saved["reference"]["samples"], 1)
            self.assertEqual(set(saved["configs"]), {"t1"})

    def test_sigterm_between_t16_end_and_save_preserves_t16_and_code143(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            out_sig = folder / "t16-before-save.json"
            launched = []
            orig_compare = bench.compare_to_reference
            compared = []

            def runner(_binary, ny, _mode, *, threads, is_reference=False):
                launched.append("ref" if is_reference else f"t{threads}")
                sha = "1" * 64 if (is_reference or threads == 1) else "2" * 64
                parsed = (
                    Tier512Preparation._synthetic_parsed(ny, iterations=1616)
                    if threads == 16 and not is_reference else None)
                return self._synthetic_run_with_raw(
                    ny, threads, is_reference=is_reference, sha=sha,
                    parsed=parsed)

            def compare_with_sigterm(parsed, reference_parsed):
                compared.append(1)
                if parsed["iterations"] == 1616:
                    os.kill(os.getpid(), signal.SIGTERM)
                return orig_compare(parsed, reference_parsed)

            bench.compare_to_reference = compare_with_sigterm
            try:
                report = bench.measure(
                    512, 1, (1, 2, 4, 8, 16),
                    runner=runner, verify_binaries=False,
                    out_path=out_sig, lock_path=lock_path,
                )
            finally:
                bench.compare_to_reference = orig_compare
            self.assertEqual(launched, ["ref", "t1", "t2", "t4", "t8", "t16"])
            self.assertTrue(compared)
            saved = json.loads(out_sig.read_text())
            for view in (report, saved):
                self.assertFalse(view["passed"])
                self.assertTrue(view["completed"])
                self.assertFalse(view["partial"])
                self.assertEqual(view["status"], "completed")
                self.assertEqual(
                    view["interrupted_signal"], int(signal.SIGTERM))
                self.assertEqual(view["reference"]["samples"], 1)
                self.assertEqual(
                    set(view["configs"]), {"t1", "t2", "t4", "t8", "t16"})
            self.assertEqual(saved["configs"]["t16"]["samples"], 1)
            self.assertEqual(
                saved["configs"]["t16"]["samples_detail"][0]["stdout_sha256"],
                "2" * 64)

            # Same injection through main() gives coherent CLI code 143.
            out_main = folder / "t16-before-save-main.json"
            launched_main = []
            compared_main = []
            orig_measure = bench.measure

            def runner_main(_binary, ny, _mode, *, threads,
                            is_reference=False):
                launched_main.append("ref" if is_reference else f"t{threads}")
                sha = "1" * 64 if (is_reference or threads == 1) else "2" * 64
                parsed = (
                    Tier512Preparation._synthetic_parsed(ny, iterations=1616)
                    if threads == 16 and not is_reference else None)
                return self._synthetic_run_with_raw(
                    ny, threads, is_reference=is_reference, sha=sha,
                    parsed=parsed)

            def compare_main(parsed, reference_parsed):
                compared_main.append(1)
                if parsed["iterations"] == 1616:
                    os.kill(os.getpid(), signal.SIGTERM)
                return orig_compare(parsed, reference_parsed)

            def wrapped_measure(ny=128, repeats=3,
                                thread_counts=bench.DEFAULT_THREADS, **kw):
                return orig_measure(
                    ny, repeats, thread_counts, runner=runner_main,
                    verify_binaries=False, lock_path=lock_path, **kw)

            bench.measure = wrapped_measure
            bench.compare_to_reference = compare_main
            try:
                code = bench.main([
                    "--ny", "8", "--repeat", "1", "--threads",
                    "1", "2", "4", "8", "16", "--out", str(out_main),
                ])
            finally:
                bench.measure = orig_measure
                bench.compare_to_reference = orig_compare
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertEqual(code, 143)
            self.assertTrue(compared_main)
            self.assertEqual(
                launched_main, ["ref", "t1", "t2", "t4", "t8", "t16"])
            saved_main = json.loads(out_main.read_text())
            self.assertEqual(saved_main["status"], "completed")
            self.assertTrue(saved_main["completed"])
            self.assertFalse(saved_main["passed"])
            self.assertEqual(
                saved_main["interrupted_signal"], int(signal.SIGTERM))
            self.assertEqual(
                set(saved_main["configs"]),
                {"t1", "t2", "t4", "t8", "t16"})

    def test_malformed_timing_residual_is_bounded_parsing_error_without_solver(self):
        counts = preflight.counts(8)
        nx = counts["nx"]
        ny = counts["ny"]
        stride = nx + 1

        def witness_line(name, row, col):
            x, y, ux, uy = bench.exact_witness_displacement(row, col, nx, ny)
            return (
                f"witness {name} node {row * stride + col} "
                f"x_m {x!r} y_m {y!r} ux_m {ux!r} uy_m {uy!r}")

        def timing_line(reported, true_relative="3.7e-11"):
            return (
                "timing mode=stencil ny=8 nodes=153 elements=256 dofs=306 "
                f"free=303 iterations=173 reported_relative_residual={reported} "
                f"true_relative_residual={true_relative} setup_ns=10 "
                "assembly_ns=10 solve_ns=100 residual_ns=10 write_ns=10 "
                "total_ns=140 threads_requested=2 pool_width=2 parallel=true "
                "tasks=2 tasks_apply=2 tasks_update=2 tasks_reduce=2 "
                "threshold_dofs=50000 solve_stencil_ns=40 solve_update_ns=20 "
                "solve_reduction_ns=30 solve_check_ns=10")

        good_pass = (
            "pass index=1 iterations=173 total_iterations=173 "
            "reported_relative_residual=3.7e-11 "
            "true_relative_residual=3.7e-11 "
            "best_true_relative_residual=3.7e-11 status=accept")
        good_timing = timing_line("3.7e-11")
        for field in ("reported_relative_residual",
                      "true_relative_residual"):
            bad_timing = good_timing.replace(
                f"{field}=3.7e-11", f"{field}=1e--5")
            with self.subTest(field=field):
                with self.assertRaises(common.HarnessError) as ctx:
                    bench.parse_timing(
                        good_pass + "\n" + bad_timing + "\n",
                        "stencil", 8, counts, 173)
                self.assertNotIsInstance(ctx.exception, ValueError)
                self.assertIn("malformed timing residual", str(ctx.exception))

        stdout_lines = [
            "# p5parallel mode stencil ny 8 nodes 153 elements 256 "
            "dofs 306 free 303",
            "residual iterations 173 reported_relative_residual 3.7e-11 "
            "true_relative_residual 3.7e-11",
            "energy external_work_J 1.0 strain_energy_J 0.5 "
            "strain_energy_over_exact 0.5",
            "reaction rx_middle_N 0.0 ry_middle_N 0.0 rx_top_N 0.0",
            "balance total_fx_N 0.0 total_fy_N 0.0 total_mz_Nm 0.0",
            witness_line("left_mid", ny // 2, 0),
            witness_line("right_mid", ny // 2, nx),
            witness_line("left_bottom", 0, 0),
            witness_line("right_top", ny, nx),
            witness_line("center", ny // 2, nx // 2),
        ]
        padded_stdout = "\n".join(
            [*stdout_lines[:-1], " " * 9000 + stdout_lines[-1]]) + "\n"
        bad_token = "1e--5" + "0" * 9000
        bad_stderr = good_pass + "\n" + timing_line(bad_token) + "\n"
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            fake = folder / "bad_timing.py"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                f"sys.stdout.write({padded_stdout!r})\n"
                f"sys.stderr.write({bad_stderr!r})\n"
            )
            fake.chmod(0o755)
            with self.assertRaises(common.HarnessError) as ctx_run:
                bench.run_one(
                    fake, 8, "stencil", threads=2,
                    verify_artifacts=False, lock_path=lock_path,
                )
            error = ctx_run.exception
            self.assertNotIsInstance(error, ValueError)
            diag = getattr(error, "diagnostics", {})
            self.assertEqual(diag.get("stage"), "parsing")
            self.assertIn("malformed timing residual", str(error))
            self.assertTrue(diag.get("raw_stdout_truncated"))
            self.assertTrue(diag.get("raw_stderr_truncated"))
            self.assertLessEqual(
                len(diag.get("raw_stdout", "").encode("utf-8")),
                bench.RAW_OUTPUT_CAPTURE_LIMIT)
            self.assertLessEqual(
                len(diag.get("raw_stderr", "").encode("utf-8")),
                bench.RAW_OUTPUT_CAPTURE_LIMIT)
            self.assertIn("1e--5", diag.get("raw_stderr", ""))
            self.assertIn(
                "# p5parallel mode stencil ny 8", diag.get("raw_stdout", ""))
            self.assertEqual(
                diag.get("stdout_sha256"),
                common.sha256_text(padded_stdout))

            out_parse = folder / "timing-parse-fail.json"

            def runner_parse(_binary, ny_arg, mode, *, threads,
                             is_reference=False):
                if is_reference:
                    return self._synthetic_run_with_raw(
                        ny_arg, 1, is_reference=True, sha="1" * 64)
                if threads == 1:
                    return self._synthetic_run_with_raw(
                        ny_arg, 1, sha="1" * 64)
                return bench.run_one(
                    fake, ny_arg, mode, threads=threads,
                    verify_artifacts=False, lock_path=lock_path,
                )

            report = bench.measure(
                8, 1, (1, 2, 4),
                runner=runner_parse, verify_binaries=False,
                out_path=out_parse, lock_path=lock_path,
            )
            saved = json.loads(out_parse.read_text())
            self.assertFalse(report["passed"])
            self.assertFalse(saved["completed"])
            self.assertEqual(saved["status"], "partial_failed")
            self.assertEqual(saved["stopped_at"]["config"], "t2")
            self.assertEqual(saved["stopped_at"]["stage"], "parsing")
            self.assertEqual(saved["stopped_at"]["error_type"], "HarnessError")
            self.assertIn(
                "malformed timing residual", saved["stopped_at"]["reason"])
            self.assertTrue(saved["stopped_at"]["raw_stdout_truncated"])
            self.assertTrue(saved["stopped_at"]["raw_stderr_truncated"])
            self.assertLessEqual(
                len(saved["stopped_at"]["raw_stdout"].encode("utf-8")),
                bench.RAW_OUTPUT_CAPTURE_LIMIT)
            self.assertLessEqual(
                len(saved["stopped_at"]["raw_stderr"].encode("utf-8")),
                bench.RAW_OUTPUT_CAPTURE_LIMIT)
            self.assertEqual(saved["reference"]["samples"], 1)
            self.assertEqual(set(saved["configs"]), {"t1"})

    def test_stale_or_mutated_sha_refused_at_launch_and_under_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            # 1. Mutated parallel binary at launch refused before any run.
            mutated_bin = folder / "mutated_parallel"
            mutated_bin.write_text("#!/bin/sh\nexit 0\n")
            mutated_bin.chmod(0o755)
            orig_par = bench.PARALLEL
            try:
                bench.PARALLEL = mutated_bin
                with self.assertRaisesRegex(
                    common.HarnessError, "parallel binary SHA-256 mismatch"
                ):
                    bench.verify_launch_artifacts()
            finally:
                bench.PARALLEL = orig_par

            # 2. Mutated generated source at launch refused before any run.
            mutated_gen = folder / "mutated_main.blood"
            mutated_gen.write_text("// stale generated source\n")
            orig_gen = bench.PARALLEL_GENERATED
            try:
                bench.PARALLEL_GENERATED = mutated_gen
                with self.assertRaisesRegex(
                    common.HarnessError,
                    "parallel generated source SHA-256 mismatch",
                ):
                    bench.verify_launch_artifacts()
            finally:
                bench.PARALLEL_GENERATED = orig_gen

            # 3. Under-lock re-verification catches mutation after launch and
            #    NEVER executes the mutated binary.
            sentinel = folder / "executed_marker"
            fake_bin = folder / "fake_bin.sh"
            fake_bin.write_text(
                f"#!/bin/sh\necho ran > {shlex.quote(str(sentinel))}\nexit 0\n"
            )
            fake_bin.chmod(0o755)
            fake_gen = folder / "fake_gen.blood"
            fake_gen.write_text("// valid gen v1\n")
            expected_bin_sha = common.sha256_file(fake_bin)
            expected_gen_sha = common.sha256_file(fake_gen)
            # Mutate binary after launch (simulating concurrent tampering).
            fake_bin.write_text(
                f"#!/bin/sh\necho tampered > {shlex.quote(str(sentinel))}\nexit 0\n"
            )
            fake_bin.chmod(0o755)
            with self.assertRaisesRegex(
                common.HarnessError, "parallel binary SHA-256 mismatch"
            ):
                bench.run_one(
                    fake_bin, 8, "stencil", threads=2,
                    verify_artifacts=True,
                    expected_binary_sha256=expected_bin_sha,
                    generated_source=fake_gen,
                    expected_generated_sha256=expected_gen_sha,
                    lock_path=lock_path,
                )
            self.assertFalse(
                sentinel.exists(), "mutated binary must never be executed")

            # Also check generated source mutation under lock.
            fake_bin.write_text(
                f"#!/bin/sh\necho ran > {shlex.quote(str(sentinel))}\nexit 0\n"
            )
            fake_bin.chmod(0o755)
            expected_bin_sha = common.sha256_file(fake_bin)
            fake_gen.write_text("// mutated gen v2\n")
            with self.assertRaisesRegex(
                common.HarnessError,
                "parallel generated source SHA-256 mismatch",
            ):
                bench.run_one(
                    fake_bin, 8, "stencil", threads=2,
                    verify_artifacts=True,
                    expected_binary_sha256=expected_bin_sha,
                    generated_source=fake_gen,
                    expected_generated_sha256=expected_gen_sha,
                    lock_path=lock_path,
                )
            self.assertFalse(sentinel.exists())

    def test_contention_and_signal_group_cleanup_before_unlock_fake_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            out_path = folder / "campaign-signal.json"
            grand_file = folder / "grand.pid"
            ready_file = folder / "t16.ready"
            # Fake solver script that emits valid compact output for ny=8
            # for ref/t1..t8, and at t16 spawns a sleep 30 grandchild and waits.
            fake_solver = folder / "fake_solver.py"
            fake_solver.write_text(
                "#!/usr/bin/env python3\n"
                "import os, subprocess, sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import bench_parallel as bench\n"
                "import parallel_preflight as preflight\n"
                "mode, ny_s, _max_it = sys.argv[1:4]\n"
                "ny = int(ny_s)\n"
                "is_ref = os.environ.get('FAKE_IS_REF') == '1'\n"
                "threads = int(os.environ.get('CATORY_THREADS', '1'))\n"
                "if not is_ref and threads == 16:\n"
                "    grand = subprocess.Popen(['sleep', '30'])\n"
                f"    Path({str(grand_file)!r}).write_text(str(grand.pid))\n"
                f"    Path({str(ready_file)!r}).write_text('ready')\n"
                "    time.sleep(30)\n"
                "    sys.exit(0)\n"
                "c = preflight.counts(ny)\n"
                "nx = c['nx']; stride = nx + 1\n"
                "name = 'p5scale' if is_ref else 'p5parallel'\n"
                "energy = bench.EXACT_ENERGY * 0.99998\n"
                "work = 2.0 * energy\n"
                "print(f'# {name} mode {mode} ny {ny} nodes {c[\"nodes\"]} '\n"
                "      f'elements {c[\"elements\"]} dofs {c[\"dofs\"]} free {c[\"free_dofs\"]}')\n"
                "print('residual iterations 100 reported_relative_residual 4e-11 true_relative_residual 4e-11')\n"
                "print(f'energy external_work_J {work:.17g} strain_energy_J {energy:.17g} strain_energy_over_exact {energy/bench.EXACT_ENERGY:.17g}')\n"
                "print('reaction rx_middle_N 0.0 ry_middle_N 0.0 rx_top_N 0.0')\n"
                "print('balance total_fx_N 0.0 total_fy_N 0.0 total_mz_Nm 0.0')\n"
                "for wname, (r, col) in (('left_mid', (ny//2, 0)), ('right_mid', (ny//2, nx)),\n"
                "                        ('left_bottom', (0, 0)), ('right_top', (ny, nx)),\n"
                "                        ('center', (ny//2, nx//2))):\n"
                "    x, y, ux, uy = bench.exact_witness_displacement(r, col, nx, ny)\n"
                "    print(f'witness {wname} node {r*stride+col} x_m {x:.17g} y_m {y:.17g} ux_m {ux:.17g} uy_m {uy:.17g}')\n"
                "print('pass index=1 iterations=100 total_iterations=100 reported_relative_residual=4e-11 '\n"
                "      'true_relative_residual=4e-11 best_true_relative_residual=4e-11 status=accept', file=sys.stderr)\n"
                "if is_ref:\n"
                "    print(f'timing mode={mode} ny={ny} nodes={c[\"nodes\"]} elements={c[\"elements\"]} '\n"
                "          f'dofs={c[\"dofs\"]} free={c[\"free_dofs\"]} iterations=100 '\n"
                "          f'reported_relative_residual=4e-11 true_relative_residual=4e-11 '\n"
                "          f'setup_ns=10 assembly_ns=10 solve_ns=100 residual_ns=10 write_ns=10 total_ns=140', file=sys.stderr)\n"
                "else:\n"
                "    par = 'true' if threads > 1 else 'false'\n"
                "    print(f'timing mode={mode} ny={ny} nodes={c[\"nodes\"]} elements={c[\"elements\"]} '\n"
                "          f'dofs={c[\"dofs\"]} free={c[\"free_dofs\"]} iterations=100 '\n"
                "          f'reported_relative_residual=4e-11 true_relative_residual=4e-11 '\n"
                "          f'setup_ns=10 assembly_ns=10 solve_ns=100 residual_ns=10 write_ns=10 total_ns=140 '\n"
                "          f'threads_requested={threads} pool_width={threads} parallel={par} '\n"
                "          f'tasks={threads} tasks_apply={threads} tasks_update={threads} tasks_reduce={threads} '\n"
                "          f'threshold_dofs=50000 solve_stencil_ns=40 solve_update_ns=20 solve_reduction_ns=30 solve_check_ns=10', file=sys.stderr)\n"
            )
            fake_solver.chmod(0o755)
            fake_ref = folder / "fake_ref.sh"
            fake_ref.write_text(
                f"#!/bin/sh\nFAKE_IS_REF=1 exec {shlex.quote(sys.executable)} -I "
                f"{shlex.quote(str(fake_solver))} \"$@\"\n"
            )
            fake_ref.chmod(0o755)
            fake_par = folder / "fake_par.sh"
            fake_par.write_text(
                f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I "
                f"{shlex.quote(str(fake_solver))} \"$@\"\n"
            )
            fake_par.chmod(0o755)
            driver = folder / "driver.py"
            driver.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import bench_parallel as bench\n"
                f"bench.REFERENCE = Path({str(fake_ref)!r})\n"
                f"bench.PARALLEL = Path({str(fake_par)!r})\n"
                f"LOCK = Path({str(lock_path)!r})\n"
                "orig_measure = bench.measure\n"
                "def wrapped(ny=128, repeats=3, thread_counts=bench.DEFAULT_THREADS, **kw):\n"
                "    kw['verify_binaries'] = False\n"
                "    kw['lock_path'] = LOCK\n"
                "    return orig_measure(ny, repeats, thread_counts, **kw)\n"
                "bench.measure = wrapped\n"
                f"sys.exit(bench.main(['--ny', '8', '--repeat', '1', '--threads', '1', '2', '4', '8', '16', '--out', {str(out_path)!r}]))\n"
            )
            # Hold private lock briefly to test contention before driver proceeds.
            holder = open(lock_path, "a+b")
            fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
            proc = subprocess.Popen(
                [sys.executable, "-I", str(driver)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                time.sleep(0.25)
                self.assertIsNone(proc.poll())
                self.assertFalse(out_path.exists())
                fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                holder.close()
                holder = None
                deadline = time.monotonic() + 10.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                self.assertTrue(ready_file.exists(), "driver did not reach t16")
                grand_pid = int(grand_file.read_text().strip())
                # Verify private lock is held while t16 child runs.
                probe = open(lock_path, "a+b")
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    probe.close()
                # Send SIGTERM to driver while t16 fake child + grandchild run.
                proc.send_signal(signal.SIGTERM)
                _out, err = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 128 + int(signal.SIGTERM), err)
                # Grandchild must be dead and private lock must be free.
                dead = False
                end = time.monotonic() + 2.0
                while time.monotonic() < end:
                    try:
                        os.kill(grand_pid, 0)
                    except ProcessLookupError:
                        dead = True
                        break
                    time.sleep(0.02)
                self.assertTrue(dead, f"grandchild {grand_pid} survived SIGTERM")
                probe2 = open(lock_path, "a+b")
                try:
                    fcntl.flock(probe2.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe2.fileno(), fcntl.LOCK_UN)
                finally:
                    probe2.close()
                saved = json.loads(out_path.read_text())
                self.assertFalse(saved["passed"])
                self.assertFalse(saved["completed"])
                self.assertTrue(saved["partial"])
                self.assertEqual(saved["interrupted_signal"], int(signal.SIGTERM))
                self.assertEqual(saved["stopped_at"]["config"], "t16")
                self.assertEqual(saved["reference"]["samples"], 1)
                self.assertEqual(
                    set(saved["configs"]), {"t1", "t2", "t4", "t8"})
            finally:
                if holder is not None:
                    try:
                        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                    holder.close()
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()

    def test_pre_trial_policy_t2_violation_stops_no_retry_and_repeat1_warning(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            out_t2 = folder / "t2-violation.json"
            calls = []

            def runner_t2(_binary, ny, _mode, *, threads, is_reference=False):
                calls.append("ref" if is_reference else f"t{threads}")
                if is_reference:
                    return self._synthetic_run_with_raw(
                        ny, 1, is_reference=True, sha="1" * 64)
                if threads == 1:
                    return self._synthetic_run_with_raw(ny, 1, sha="1" * 64)
                if threads == 2:
                    bad = Tier512Preparation._synthetic_parsed(ny)
                    # Witness relative gap 2e-10 > strict 1e-10 threshold.
                    base_uy = bad["witnesses"]["right_mid"]["uy_m"]
                    bad["witnesses"]["right_mid"]["uy_m"] = base_uy * (1.0 + 2e-10)
                    return self._synthetic_run_with_raw(
                        ny, 2, sha="2" * 64, parsed=bad)
                return self._synthetic_run_with_raw(ny, threads, sha="2" * 64)

            report = bench.measure(
                512, 1, (1, 2, 4, 8, 16),
                runner=runner_t2, verify_binaries=False,
                out_path=out_t2, lock_path=lock_path,
            )
            self.assertEqual(calls, ["ref", "t1", "t2"])
            saved = json.loads(out_t2.read_text())
            self.assertFalse(report["passed"])
            self.assertFalse(saved["completed"])
            self.assertTrue(saved["stopped_on_first_failure"])
            self.assertEqual(saved["stopped_at"]["config"], "t2")
            self.assertEqual(saved["stopped_at"]["stage"], "comparison")
            self.assertIn("witness_gap_tight", saved["stopped_at"]["reason"])
            self.assertEqual(
                saved["case"]["pre_trial_policy"],
                {
                    "witness_gap_tolerance": 1e-10,
                    "stop_on_first_violation": True,
                    "no_retry": True,
                    "repeat_one_proves_repeatability": False,
                },
            )
            self.assertFalse(saved["determinism"]["repeatability_proven"])
            self.assertTrue(saved["determinism"]["repeat_one_warning"])
            # repeat=2 passing proves repeatability; repeat=1 does not.
            report_r1 = bench.measure(
                512, 1, (1, 2),
                runner=lambda _b, ny, _m, *, threads, is_reference=False: (
                    self._synthetic_run_with_raw(
                        ny, threads, is_reference=is_reference,
                        sha="1" * 64 if (is_reference or threads == 1) else "2" * 64)
                ),
                verify_binaries=False, lock_path=lock_path,
            )
            self.assertTrue(report_r1["passed"])
            self.assertFalse(report_r1["determinism"]["repeatability_proven"])
            self.assertTrue(report_r1["determinism"]["repeat_one_warning"])
            report_r2 = bench.measure(
                512, 2, (1, 2),
                runner=lambda _b, ny, _m, *, threads, is_reference=False: (
                    self._synthetic_run_with_raw(
                        ny, threads, is_reference=is_reference,
                        sha="1" * 64 if (is_reference or threads == 1) else "2" * 64)
                ),
                verify_binaries=False, lock_path=lock_path,
            )
            self.assertTrue(report_r2["passed"])
            self.assertTrue(report_r2["determinism"]["repeatability_proven"])
            self.assertFalse(report_r2["determinism"]["repeat_one_warning"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
