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
            common.sha256_file(HERE / "build" / "reference" / "src" / "main.blood"),
            gen_parallel.SCALE_GENERATED_SHA256)
        generated = parallel_gen.decode()
        self.assertIn("const MAX_NY: u64 = 256", generated)
        self.assertIn("must be an even integer in [2, 256]", generated)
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
        self.assertIn("const MAX_NY: u64 = 256", profile_text)
        self.assertIn("must be an even integer in [2, 256]", profile_text)
        self.assertIn("const MAX_PASSES: u64 = 16", profile_text)
        self.assertIn("PCG stagnated after", profile_text)
        self.assertIn("apply_triangle_difference", profile_text)
        self.assertIn("let bnorm = norm(r.view_of())", profile_text)
        self.assertNotIn("let bnorm = norm_compensated", profile_text)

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
        ref = bench.run_one(
            REFERENCE, 128, "stencil", threads=1, is_reference=True)
        shas = set()
        for t in (2, 4):
            run = bench.run_one(PARALLEL, 128, "stencil", threads=t)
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
        t1 = bench.run_one(PARALLEL, 128, "stencil", threads=1)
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
            ["stencil", "0", "10"], ["stencil", "258", "10"],
            ["stencil", "260", "10"],
            ["witness", "258", "10"],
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
            # ny=256 is the new strict cap; above it is refused.
            self.assertEqual(preflight.check_compute_allowed(256)["dofs"],
                             263_682)
            allowed_256 = preflight.preflight_memory(
                256, 16, meminfo_text=meminfo,
                proc_cgroup_text="0::/a/b\n", cgroup_root=root)
            self.assertGreater(allowed_256["required_bytes"], 0)
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(258, 4)
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(260, 4)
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

    def test_ny256_campaign_report_matches_current_binaries(self):
        campaign_path = HERE / "results" / "ny256-parallel-traced.json"
        campaign = json.loads(campaign_path.read_text())
        self.assertEqual(campaign["schema"], "catory-phase5-parallel-v1")
        self.assertEqual(campaign["kind"], "ny256-thread-campaign")
        self.assertTrue(campaign["passed"], campaign["failures"])
        self.assertEqual(campaign["failures"], [])
        self.assertEqual(campaign["provenance"]["reference_commit"],
                         gen_parallel.REFERENCE_COMMIT)
        self.assertEqual(
            campaign["provenance"]["parallel_binary_sha256"],
            common.sha256_file(PARALLEL))
        self.assertEqual(
            campaign["provenance"]["reference_binary_sha256"],
            common.sha256_file(REFERENCE))
        self.assertEqual(
            campaign["provenance"]["parallel_generated_source_sha256"],
            common.sha256_file(PARALLEL_GENERATED))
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
