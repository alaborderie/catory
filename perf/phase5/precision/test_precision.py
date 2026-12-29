#!/usr/bin/env python3
"""Reproducible checks for the isolated six-vector paired precision module."""

import copy
import fcntl
import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE5 / "pcg"))
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bench_precision as bench  # noqa: E402
import gen_precision  # noqa: E402
import precision_preflight as preflight  # noqa: E402
import bending  # noqa: E402

PRECISION = HERE / "build" / "precision"

def run_raw(argv, *, limit=256 * 1024 * 1024, timeout=15):
    import resource
    def set_limit():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return subprocess.run(
        [str(PRECISION), *argv], capture_output=True, text=True, timeout=timeout,
        env=bench.witness_harness.clean_environment(), preexec_fn=set_limit)

def check_refused(test, done, code, message_part=None):
    test.assertEqual(done.returncode, code, done.stderr[:300])
    test.assertEqual(done.stdout, "")
    test.assertTrue(done.stderr.strip())
    test.assertNotIn("blood trap", done.stderr)
    test.assertNotIn("backtrace", done.stderr)
    if message_part:
        test.assertIn(message_part, done.stderr)

class BuildAndProvenance(unittest.TestCase):
    def test_binary_source_and_frozen_witness(self):
        self.assertTrue(PRECISION.is_file(), "build with make -C perf/phase5/precision precision")
        self.assertEqual(bench.sha256_file(gen_precision.PCG_MAIN),
                         gen_precision.PCG_MAIN_SHA256)
        generated = gen_precision.generate()
        self.assertEqual(bench.sha256_file(bench.GENERATED_SOURCE),
                         bench.sha256_text(generated.decode()))
        self.assertEqual(bench.sha256_file(bench.GENERATED_SOURCE),
                         bench.PRECISION_GENERATED_SOURCE_SHA256)
        self.assertEqual(bench.sha256_file(PRECISION),
                         bench.PRECISION_BINARY_SHA256)
        self.assertEqual(bench.sha256_file(bench.WITNESS_SOURCE),
                         bench.WITNESS_SOURCE_SHA256)
        self.assertEqual(bench.sha256_file(bench.WITNESS),
                         bench.WITNESS_SHA256)
        prov = bench.provenance()
        self.assertTrue(prov["pcg_source_unchanged"])
        self.assertTrue(prov["witness_binary_frozen_match"])
        self.assertTrue(prov["generated_source_regenerated_match"])
        self.assertTrue(prov["witness_generated_source_regenerated_match"])
        self.assertTrue(prov["precision_binary_pinned_match"])
        self.assertEqual(prov["precision_binary_sha256"],
                         bench.PRECISION_BINARY_SHA256)
        self.assertEqual(prov["witness_generated_source_sha256"],
                         bench.WITNESS_SOURCE_SHA256)
        text = generated.decode()
        self.assertIn("const MAX_NY: u64 = 1024", text)
        self.assertIn("const MAX_DOFS: u64 = 4200450", text)
        self.assertIn("[2, 1024]", text)
        self.assertIn("const VECTOR_COUNT: u64 = 6", text)
        self.assertIn("PCG_TARGET: f64 = 5e-11", text)
        self.assertIn("PCG_ACCEPT: f64 = 1e-10", text)
        self.assertIn("fn pair_accumulate", text)
        self.assertIn("apply_difference_pair", text)
        self.assertNotIn("namespace p5scale", text)

    def test_generator_refuses_mutated_pcg_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "main.blood"
            mutated.write_bytes(gen_precision.PCG_MAIN.read_bytes() + b"\n// mutation\n")
            with self.assertRaises(ValueError):
                gen_precision.generate(mutated, gen_precision.TAIL)
        self.assertEqual(bench.sha256_file(gen_precision.PCG_MAIN),
                         gen_precision.PCG_MAIN_SHA256)

    def test_git_head_requires_real_repository_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            outer = Path(temporary) / "outer"
            outer.mkdir()
            env = dict(os.environ)
            env.update({
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@users.noreply.github.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@users.noreply.github.com",
            })
            subprocess.run(["git", "init", "-q", str(outer)], check=True,
                           capture_output=True, env=env)
            (outer / "file.txt").write_text("x\n")
            subprocess.run(["git", "-C", str(outer), "add", "file.txt"],
                           check=True, capture_output=True, env=env)
            subprocess.run(["git", "-C", str(outer), "commit", "-qm", "init"],
                           check=True, capture_output=True, env=env)
            expected = subprocess.run(
                ["git", "-C", str(outer), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True, env=env).stdout.strip()
            nested = outer / "archive"
            nested.mkdir()
            plain = Path(temporary) / "plain"
            plain.mkdir()
            self.assertEqual(bench.git_head_for_repository(outer), expected)
            self.assertIsNone(bench.git_head_for_repository(nested))
            self.assertIsNone(bench.git_head_for_repository(plain))
            artifacts = {
                "pcg_source_sha256": bench.PCG_SOURCE_SHA256,
                "generated_source_sha256": bench.PRECISION_GENERATED_SOURCE_SHA256,
                "generated_source_regenerated_match": True,
                "precision_binary_sha256": bench.PRECISION_BINARY_SHA256,
                "witness_generated_source_sha256": bench.WITNESS_SOURCE_SHA256,
                "witness_generated_source_regenerated_match": True,
                "witness_binary_sha256": bench.WITNESS_SHA256,
            }
            with mock.patch.object(bench, "REPOSITORY", nested), \
                 mock.patch.object(bench, "verify_artifacts",
                                   return_value=artifacts):
                self.assertIsNone(bench.provenance()["git_head"])

    def test_stale_or_tampered_artifacts_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            stale_generated = folder / "main.blood"
            stale_generated.write_bytes(
                bench.GENERATED_SOURCE.read_bytes() + b"\n// stale\n")
            stale_precision = folder / "precision"
            stale_precision.write_bytes(b"stale prototype binary\n")
            missing_witness_source = folder / "missing-witness.blood"
            stale_witness_source = folder / "witness.blood"
            stale_witness_source.write_bytes(
                bench.WITNESS_SOURCE.read_bytes() + b"\n// stale\n")
            stale_witness = folder / "scale"
            stale_witness.write_bytes(b"stale witness binary\n")
            cases = (
                ("stale generated source", {"generated_source": stale_generated},
                 "prototype generated source"),
                ("stale prototype binary", {"precision_binary": stale_precision},
                 "prototype binary"),
                ("missing witness source", {"witness_source": missing_witness_source},
                 "frozen witness generated source"),
                ("stale witness source", {"witness_source": stale_witness_source},
                 "frozen witness generated source"),
                ("stale witness binary", {"witness_binary": stale_witness},
                 "frozen witness binary"),
            )
            for label, kwargs, message in cases:
                with self.subTest(label=label):
                    with self.assertRaises(bench.PrecisionError) as caught:
                        bench.verify_artifacts(**kwargs)
                    self.assertIn(message, str(caught.exception))

class RealBlockBudgetFields(unittest.TestCase):
    def test_real_run_precision_block_exposes_budget_fields(self):
        ny = 2
        run = bench.run_precision_case(ny, "pair")
        self.assertTrue(run["validation"]["passed"],
                        run["validation"]["failures"])
        block = bench.prototype_report_block(run)
        budget = preflight.allocation_budget(ny)
        self.assertEqual(preflight.VECTOR_COUNT, 6)
        guard = block["sample"]["hard_guard"]
        self.assertEqual(guard, run["hard_guard"])
        self.assertEqual(guard["allocated_vector_bytes"],
                         budget["vector_bytes"])
        self.assertEqual(guard["estimated_peak_bytes"],
                         budget["estimated_peak_bytes"])
        self.assertEqual(guard["required_bytes"], budget["required_bytes"])
        self.assertEqual(
            guard["required_bytes"],
            2 * guard["estimated_peak_bytes"] + guard["reserve_bytes"])
        self.assertEqual(guard["vector_count"], 6)
        self.assertEqual(run["preflight"]["allocated_vector_bytes"],
                         budget["vector_bytes"])
        self.assertEqual(run["preflight"]["estimated_peak_bytes"],
                         budget["estimated_peak_bytes"])
        self.assertEqual(run["preflight"]["required_bytes"],
                         budget["required_bytes"])
        self.assertEqual(
            run["preflight"]["margin_bytes"],
            run["preflight"]["effective_available_bytes"]
            - run["preflight"]["required_bytes"])
        self.assertEqual(
            run["build_preflight"]["required_bytes"],
            2 * run["build_preflight"]["estimated_peak_bytes"]
            + run["build_preflight"]["reserve_bytes"])
        self.assertEqual(
            run["build_preflight"]["margin_bytes"],
            run["build_preflight"]["effective_available_bytes"]
            - run["build_preflight"]["required_bytes"])


class SmallMeshesAndOracle(unittest.TestCase):
    def test_small_pair_states_balances_energy(self):
        for ny in (2, 4):
            with self.subTest(ny=ny):
                run = bench.run_precision_case(ny, "pair")
                self.assertTrue(run["validation"]["passed"],
                                run["validation"]["failures"])
                self.assertLessEqual(run["parsed"]["true_relative_residual_paired"],
                                     bench.PCG_ACCEPT)
                self.assertLessEqual(run["parsed"]["true_relative_residual_rounded"],
                                     bench.PCG_ACCEPT)
                analytic = run["validation"]["witness_analytic"]
                self.assertEqual(analytic["tolerance"], 5e-3)
                self.assertGreater(analytic["max_relative_gap"], 5e-3)
                self.assertFalse(analytic["within_tolerance"])
                self.assertEqual(analytic["status"],
                                 "above_tolerance_discrete_convergence")
                self.assertTrue(all(
                    value is not None for value in analytic["points"].values()))
                # Real run_precision_case block must expose the full preflight
                # and hard_guard budget fields, not test-added placeholders.
                block = bench.prototype_report_block(run)
                budget = preflight.allocation_budget(ny)
                guard = block["sample"]["hard_guard"]
                self.assertEqual(guard["allocated_vector_bytes"],
                                 budget["vector_bytes"])
                self.assertEqual(guard["estimated_peak_bytes"],
                                 budget["estimated_peak_bytes"])
                self.assertEqual(guard["required_bytes"],
                                 budget["required_bytes"])
                self.assertEqual(
                    guard["required_bytes"],
                    2 * guard["estimated_peak_bytes"]
                    + guard["reserve_bytes"])
                self.assertEqual(
                    block["sample"]["hard_guard"],
                    run["hard_guard"])
                self.assertEqual(block["preflight"]["allocated_vector_bytes"],
                                 budget["vector_bytes"])
                self.assertEqual(block["preflight"]["estimated_peak_bytes"],
                                 budget["estimated_peak_bytes"])
                self.assertEqual(block["preflight"]["required_bytes"],
                                 budget["required_bytes"])
                self.assertEqual(
                    block["build_preflight"]["required_bytes"],
                    2 * block["build_preflight"]["estimated_peak_bytes"]
                    + block["build_preflight"]["reserve_bytes"])

    def test_decimal60_oracle_on_pair_exports_ny8_ny16(self):
        observed_max = 0.0
        for ny in (8, 16):
            with self.subTest(ny=ny):
                witness = bench.witness_harness.run_scale_case(ny, "stencil")
                self.assertTrue(witness["validation"]["passed"])
                bench.attach_witness_analytic(witness)
                witness_analytic = witness["validation"]["witness_analytic"]
                self.assertGreater(witness_analytic["max_relative_gap"], 5e-3)
                self.assertFalse(witness_analytic["within_tolerance"])
                run = bench.run_precision_case(ny, "export")
                self.assertTrue(run["validation"]["passed"],
                                run["validation"]["failures"])
                pairs = run["parsed"].pop("pair_export")
                oracle = bench.decimal_oracle(pairs, run["counts"])
                p = run["parsed"]
                tolerance = bench.ORACLE_ABS_TOLERANCE
                self.assertEqual(tolerance, 2e-16)
                deltas = bench.oracle_deltas(oracle, p)
                self.assertTrue(all(delta <= tolerance for delta in deltas.values()),
                                deltas)
                observed_max = max(observed_max, max(deltas.values()))
                checks = bench.oracle_checks(oracle, p)
                self.assertTrue(all(checks.values()), checks)
                # Negative: hiding the difference by reporting zero must fail
                # unconditionally for each real frozen case.
                zero_diff = dict(p)
                zero_diff["residual_difference_relative"] = 0.0
                zero_checks = bench.oracle_checks(oracle, zero_diff)
                self.assertFalse(zero_checks["oracle_difference_matches_reported"])
                self.assertGreater(
                    abs(oracle["residual_difference_relative"]), tolerance)
                # Negative: an offset tolerated only by the old 1e-12 bound.
                shifted = dict(p)
                shifted["true_relative_residual_paired"] += 5e-13
                shifted_checks = bench.oracle_checks(oracle, shifted)
                self.assertFalse(shifted_checks["oracle_paired_matches_reported"])
                # Negative: real paired/rounded permutation must be rejected
                # unconditionally at both ny=8 and ny=16, without a synthetic
                # amplification case.
                separation = abs(oracle["paired_relative_residual"]
                                 - oracle["rounded_relative_residual"])
                self.assertGreater(separation, tolerance)
                swapped = dict(p)
                swapped["true_relative_residual_paired"] = (
                    p["true_relative_residual_rounded"])
                swapped["true_relative_residual_rounded"] = (
                    p["true_relative_residual_paired"])
                swapped_checks = bench.oracle_checks(oracle, swapped)
                self.assertFalse(
                    swapped_checks["oracle_paired_matches_reported"])
                self.assertFalse(
                    swapped_checks["oracle_rounded_matches_reported"])
                self.assertLessEqual(oracle["paired_relative_residual"], bench.PCG_ACCEPT)
                self.assertLessEqual(oracle["rounded_relative_residual"], bench.PCG_ACCEPT)
                comparison = bench.compare_witness_prototype(ny, witness, run)
                self.assertTrue(comparison["passed"], comparison["failures"])
                print(f"\nny={ny} paired={p['true_relative_residual_paired']:.3e} "
                      f"rounded={p['true_relative_residual_rounded']:.3e} "
                      f"diff={p['residual_difference_relative']:.3e} "
                      f"oracle_pair={oracle['paired_relative_residual']:.3e}")
        # The tight absolute bound keeps a small documented margin over the
        # frozen-case maximum residual difference (1.555e-16 observed).
        self.assertLessEqual(observed_max, 2e-16)
        self.assertGreater(observed_max, 1.5e-16)

    def test_witness_analytic_status_is_separate(self):
        counts = preflight.counts(8)
        nx, ny = counts["nx"], counts["ny"]
        rows_cols = {
            "left_mid": (ny // 2, 0), "right_mid": (ny // 2, nx),
            "left_bottom": (0, 0), "right_top": (ny, nx),
            "center": (ny // 2, nx // 2),
        }
        witnesses = {}
        for name, (row, col) in rows_cols.items():
            x = bending.LENGTH * col / nx
            y = bending.HEIGHT * (row / ny - 0.5)
            ux, uy = bending.exact_u(x, y)
            witnesses[name] = {
                "node": 0, "x_m": x, "y_m": y, "ux_m": ux, "uy_m": uy,
            }
        analytic = bench.witness_analytic_report({"witnesses": witnesses}, counts)
        self.assertEqual(analytic["max_relative_gap"], 0.0)
        self.assertTrue(analytic["within_tolerance"])
        self.assertEqual(analytic["status"], "within_tolerance")
        self.assertEqual(analytic["criterion"],
                         "informational_only_discrete_mesh_convergence")

class PartialFailureReport(unittest.TestCase):
    def test_prototype_failures_preserve_witness_partial(self):
        witness_run = bench.witness_harness.run_scale_case(2, "stencil")
        cases = (
            ("timeout", "prec exceeded bounded timeout 120.0s",
             bench.witness_harness.ScaleError(
                 "prec exceeded bounded timeout 120.0s"), None),
            ("stagnation",
             "prec exit 1: p5prec: PCG stagnated after 2 passes "
             "(4 iterations): true paired relative residual 2e-10, best 2e-10",
             bench.witness_harness.ScaleError(
                 "prec exit 1: p5prec: PCG stagnated after 2 passes "
                 "(4 iterations): true paired relative residual 2e-10, "
                 "best 2e-10"), None),
            ("preflight", "memory preflight refused: injected",
             preflight.PreflightError("memory preflight refused: injected"), None),
            ("os_error", "injected I/O failure",
             OSError("injected I/O failure"), None),
            ("signal", "interrupted by signal 15",
             bench.HarnessInterrupted(15), 15),
            ("signal", "interrupted by signal 2",
             bench.witness_harness.HarnessInterrupted(2), 2),
        )
        for kind, message, error, signum in cases:
            with self.subTest(kind=kind, signum=signum):
                with mock.patch.object(
                        bench, "run_witness_case",
                        return_value=copy.deepcopy(witness_run)), \
                     mock.patch.object(
                        bench, "run_precision_case",
                        side_effect=error):
                    report = bench.measure_compare(2)
                self.assertFalse(report["passed"])
                self.assertTrue(report["partial"])
                self.assertEqual(report["prototype"]["failure_kind"], kind)
                self.assertFalse(report["prototype"]["completed"])
                self.assertIn(message, report["prototype"]["error"])
                self.assertEqual(report["case"]["ny"], 2)
                self.assertIn("parsed_last", report["witness"])
                self.assertTrue(report["witness"]["validation_last"]["passed"])
                self.assertIsNotNone(
                    report["witness"]["validation_last"]["witness_analytic"])
                self.assertIsNotNone(
                    report["witness_analytic"]["witness"]["max_relative_gap"])
                self.assertIsNone(report["witness_analytic"]["prototype"])
                self.assertIsNone(report["comparison"])
                self.assertIsNone(report["oracle_decimal60"])
                self.assertTrue(any("prototype failed" in item
                                    for item in report["failures"]))
                if signum is None:
                    self.assertNotIn("interrupted_signal", report)
                else:
                    self.assertEqual(report["interrupted_signal"], signum)
                    self.assertEqual(
                        report["prototype"]["interrupted_signal"], signum)

    def test_failure_between_variants_preserves_witness(self):
        witness_run = bench.witness_harness.run_scale_case(2, "stencil")
        for error, kind in (
            (preflight.PreflightError("between variants preflight"),
             "preflight"),
            (OSError("between variants io"), "os_error"),
        ):
            with self.subTest(kind=kind):
                with mock.patch.object(
                        bench, "run_witness_case",
                        return_value=copy.deepcopy(witness_run)), \
                     mock.patch.object(
                        bench, "run_precision_case",
                        side_effect=error):
                    report = bench.measure_compare(2)
                self.assertTrue(report["partial"])
                self.assertEqual(report["prototype"]["failure_kind"], kind)
                self.assertTrue(report["witness"]["validation_last"]["passed"])

    def test_sigterm_between_variants_exits_128_plus_signal(self):
        witness_run = bench.witness_harness.run_scale_case(2, "stencil")

        def interrupt(*_args, **_kwargs):
            os.kill(os.getpid(), signal.SIGTERM)

        with mock.patch.object(
                bench, "run_witness_case",
                return_value=copy.deepcopy(witness_run)), \
             mock.patch.object(
                bench, "run_precision_case", side_effect=interrupt):
            report = bench.measure_compare(2)
        self.assertTrue(report["partial"])
        self.assertEqual(report["prototype"]["failure_kind"], "signal")
        self.assertEqual(report["interrupted_signal"], int(signal.SIGTERM))
        self.assertTrue(report["witness"]["validation_last"]["passed"])

    def test_main_writes_partial_report_and_refuses_overwrite(self):
        witness_run = bench.witness_harness.run_scale_case(2, "stencil")
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "partial.json"
            message = ("prec exit 1: p5prec: PCG stagnated after 2 passes "
                       "(2 iterations): true paired relative residual 2e-10, "
                       "best 2e-10")
            with mock.patch.object(
                    bench, "run_witness_case",
                    return_value=copy.deepcopy(witness_run)), \
                 mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=bench.witness_harness.ScaleError(message)), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--ny", "2", "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertTrue(report["partial"])
            self.assertFalse(report["passed"])
            self.assertEqual(report["prototype"]["failure_kind"], "stagnation")
            self.assertTrue(report["witness"]["validation_last"]["passed"])
            sentinel = out.read_text()
            with mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=AssertionError("must not run")) as mocked, \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--ny", "2", "--out", str(out)]):
                with self.assertRaises(SystemExit) as caught:
                    bench.main()
            self.assertEqual(caught.exception.code, 2)
            mocked.assert_not_called()
            self.assertEqual(out.read_text(), sentinel)

    def test_main_signal_partial_report_and_output_cleanup(self):
        witness_run = bench.witness_harness.run_scale_case(2, "stencil")
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "signal.json"
            with mock.patch.object(
                    bench, "run_witness_case",
                    return_value=copy.deepcopy(witness_run)), \
                 mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=bench.HarnessInterrupted(int(signal.SIGTERM))), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--ny", "2", "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            report = json.loads(out.read_text())
            self.assertTrue(report["partial"])
            self.assertEqual(report["interrupted_signal"], int(signal.SIGTERM))
            self.assertTrue(report["witness"]["validation_last"]["passed"])
            # Failure before the witness is acquired must remove the
            # exclusively reserved placeholder instead of overwriting.
            failed_out = Path(temporary) / "failed.json"
            with mock.patch.object(
                    bench, "run_witness_case",
                    side_effect=bench.witness_harness.ScaleError("witness failed")), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--ny", "2", "--out", str(failed_out)]):
                code = bench.main()
            self.assertEqual(code, 2)
            self.assertFalse(failed_out.exists())

class OutputSafety(unittest.TestCase):
    def test_exclusive_output_refuses_existing_and_injected_write_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            existing = folder / "existing.json"
            existing.write_text("sentinel\n")
            with self.assertRaises(bench.PrecisionError) as caught:
                bench.ExclusiveOutput(existing).open()
            self.assertIn("refusing to overwrite", str(caught.exception))
            self.assertEqual(existing.read_text(), "sentinel\n")
            fresh = folder / "fresh.json"
            output = bench.ExclusiveOutput(fresh).open()
            with mock.patch("bench_precision.os.write",
                            side_effect=OSError("injected write failure")):
                with self.assertRaises(OSError):
                    output.write("{}\n")
            self.assertFalse(fresh.exists())

    def test_exclusive_output_thread_contention(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "race.json"
            barrier = threading.Barrier(2)
            outcomes = []
            lock = threading.Lock()

            def worker(index):
                barrier.wait()
                try:
                    output = bench.ExclusiveOutput(path).open()
                    output.write(json.dumps({"winner": index}) + "\n")
                    result = ("written", index)
                except bench.PrecisionError as error:
                    result = ("refused", str(error))
                with lock:
                    outcomes.append(result)

            threads = [threading.Thread(target=worker, args=(index,))
                       for index in (0, 1)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            written = [item for item in outcomes if item[0] == "written"]
            refused = [item for item in outcomes if item[0] == "refused"]
            self.assertEqual(len(written), 1, outcomes)
            self.assertEqual(len(refused), 1, outcomes)
            self.assertIn("refusing to overwrite", refused[0][1])
            self.assertEqual(json.loads(path.read_text()),
                             {"winner": written[0][1]})

    def test_exclusive_output_concurrent_main_processes(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            worker = folder / "worker.py"
            worker.write_text(
                "import sys, time\n"
                "from pathlib import Path\n"
                "here, out, ready, go, tag = sys.argv[1:]\n"
                "sys.path.insert(0, here)\n"
                "import bench_precision as bench\n"
                "bench.measure_compare = lambda ny, result_holder=None: {\n"
                "    'schema': 'test', 'ny': ny, 'passed': True,\n"
                "    'partial': False, 'tag': tag}\n"
                "Path(ready).write_text('ready')\n"
                "while not Path(go).exists():\n"
                "    time.sleep(0.005)\n"
                "sys.argv = ['bench_precision.py', '--ny', '8', '--out', out]\n"
                "sys.exit(bench.main())\n")
            out = folder / "shared.json"
            go = folder / "go"
            processes = []
            readies = []
            for tag in ("first", "second"):
                ready = folder / f"ready-{tag}"
                readies.append(ready)
                processes.append(subprocess.Popen(
                    [sys.executable, "-I", str(worker), str(HERE),
                     str(out), str(ready), str(go), tag],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            deadline = time.monotonic() + 10.0
            while not all(path.exists() for path in readies):
                self.assertLess(time.monotonic(), deadline, "workers did not start")
                time.sleep(0.01)
            go.write_text("go")
            results = [process.communicate(timeout=10) for process in processes]
            codes = sorted(process.returncode for process in processes)
            self.assertEqual(codes, [0, 2], results)
            report = json.loads(out.read_text())
            winner = [process.returncode == 0 for process in processes].index(True)
            expected_tag = ("first", "second")[winner]
            self.assertEqual(report["tag"], expected_tag)
            self.assertEqual(report["partial"], False)

    def test_sigterm_kills_child_releases_lock_and_writes_partial(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            lock_path = folder / "private.lock"
            out = folder / "signal-partial.json"
            marker = folder / "child-marker"
            fake_binary = folder / "fake-precision"
            fake_binary.write_text(
                f"#!{sys.executable}\n"
                "import os, subprocess, sys, time\n"
                "child = subprocess.Popen(\n"
                "    [sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(marker)!r}, 'w').write(\n"
                "    f'{os.getpid()} {child.pid}')\n"
                "time.sleep(60)\n")
            fake_binary.chmod(0o755)
            harness = folder / "signal-worker.py"
            harness.write_text(
                "import sys\n"
                "from pathlib import Path\n"
                "here, lock_path, out, fake_binary = sys.argv[1:]\n"
                "sys.path.insert(0, here)\n"
                "import bench_precision as bench\n"
                "import precision_preflight as preflight\n"
                "class PrivateLock(preflight.HeavyLock):\n"
                "    def __init__(self, path=lock_path):\n"
                "        super().__init__(path)\n"
                "preflight.HeavyLock = PrivateLock\n"
                "bench.verify_artifacts = lambda *a, **k: {}\n"
                "bench.provenance = lambda: {'test_provenance': True}\n"
                "bench.PRECISION = Path(fake_binary)\n"
                "sys.argv = ['bench_precision.py', '--ny', '2',\n"
                "            '--out', out]\n"
                "sys.exit(bench.main())\n")
            process = subprocess.Popen(
                [sys.executable, "-I", str(harness), str(HERE),
                 str(lock_path), str(out), str(fake_binary)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            deadline = time.monotonic() + 20.0
            while not marker.exists():
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(f"worker exited early: {stdout}\n{stderr}")
                self.assertLess(time.monotonic(), deadline, "child not ready")
                time.sleep(0.01)
            with open(lock_path, "a+b") as stream:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            leader_pid, grandchild_pid = (
                int(part) for part in marker.read_text().split())
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 128 + int(signal.SIGTERM),
                             f"{stdout}\n{stderr}")
            report = json.loads(out.read_text())
            self.assertTrue(report["partial"])
            self.assertEqual(report["interrupted_signal"], int(signal.SIGTERM))
            self.assertEqual(report["prototype"]["failure_kind"], "signal")
            self.assertTrue(report["witness"]["validation_last"]["passed"])
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    os.killpg(leader_pid, 0)
                except ProcessLookupError:
                    break
                except PermissionError:
                    break
                if time.monotonic() >= deadline:
                    self.fail(f"child process group {leader_pid} still alive")
                time.sleep(0.01)
            self.assertFalse(os.path.exists(f"/proc/{grandchild_pid}"))
            with open(lock_path, "a+b") as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class Refusals(unittest.TestCase):
    def test_invalid_arguments_cap_and_nonconvergence(self):
        bad = [
            [], ["bogus", "2", "10"], ["pair", "3", "10"],
            ["pair", "0", "10"], ["pair", "1026", "10"],
            ["pair", "18446744073709551615", "10"], ["pair", "2", "0"],
            ["pair", "2", "1000001"], ["pair", "2", "-1"], ["pair", "2", "abc"],
            ["pair", "2"], ["export", "18", "10"], ["export", "2"],
        ]
        with preflight.HeavyLock():
            preflight.preflight_memory(2, allocated=True)
            for argv in bad:
                with self.subTest(argv=argv):
                    done = run_raw(argv)
                    check_refused(self, done, 2)
            done = run_raw(["pair", "1026", "10"])
            check_refused(self, done, 2, "[2, 1024]")
            self.assertEqual(done.stderr.strip(),
                             "p5prec: ny '1026' must be an even integer in [2, 1024]")
            done = run_raw(["pair", "8", "1"])
            check_refused(self, done, 1, "did not converge")
            done = run_raw(["export", "8", "1"])
            check_refused(self, done, 1, "did not converge")

    def test_parser_rejects_bad_trace(self):
        counts = preflight.counts(8)
        good = ("pass index=1 iterations=173 total_iterations=173 "
                "reported_relative_residual=3.7e-11 "
                "true_relative_residual_paired=3.7e-11 "
                "true_relative_residual_rounded=3.8e-11 "
                "residual_difference_relative=1.0e-12 "
                "best_true_relative_residual=3.7e-11 status=accept")
        timing = ("timing mode=pair ny=8 nodes=153 elements=256 dofs=306 "
                  "free=303 iterations=173 reported_relative_residual=3.7e-11 "
                  "true_relative_residual_paired=3.7e-11 "
                  "true_relative_residual_rounded=3.8e-11 "
                  "residual_difference_relative=1.0e-12 setup_ns=0 assembly_ns=0 "
                  "solve_ns=0 residual_ns=0 write_ns=0 total_ns=0")
        for text in (
            timing + "\n",
            good + "\n",
            good.replace("status=accept", "status=restart") + "\n" + timing + "\n",
            good.replace("best_true_relative_residual=3.7e-11",
                         "best_true_relative_residual=9.0e-11") + "\n" + timing + "\n",
            good + "\n" + timing + "\nextra\n",
        ):
            with self.subTest(text=text[:40]):
                with self.assertRaises(bench.PrecisionError):
                    bench.parse_precision_timing(text, "pair", 8, counts, 173)

class PreflightAndBudget(unittest.TestCase):
    def test_six_vector_budget_caps_and_guard(self):
        c256 = preflight.check_compute_allowed(256)
        self.assertEqual(c256["dofs"], 263682)
        self.assertEqual(c256["nodes"], 131841)
        self.assertEqual(c256["elements"], 262144)
        self.assertEqual(c256["free_dofs"], 263679)
        c512 = preflight.check_compute_allowed(512)
        self.assertEqual(c512["dofs"], 1051650)
        self.assertEqual(c512["nodes"], 525825)
        self.assertEqual(c512["elements"], 1048576)
        self.assertEqual(c512["free_dofs"], 1051647)
        budget = preflight.allocation_budget(256)
        self.assertEqual(budget["vectors"], 6)
        self.assertEqual(budget["vector_bytes"], 6 * 8 * 263682)
        self.assertEqual(budget["required_bytes"],
                         2 * (preflight.BASE_BYTES + budget["vector_bytes"])
                         + preflight.RESERVE_BYTES)
        budget512 = preflight.allocation_budget(512)
        self.assertEqual(budget512["vectors"], 6)
        self.assertEqual(budget512["vector_bytes"], 6 * 8 * 1051650)
        self.assertEqual(budget512["required_bytes"], 1_241_809_088)
        c768 = preflight.check_compute_allowed(768)
        self.assertEqual(c768["dofs"], 2363906)
        self.assertEqual(c768["nodes"], 1181953)
        self.assertEqual(c768["elements"], 2359296)
        self.assertEqual(c768["free_dofs"], 2363903)
        budget768 = preflight.allocation_budget(768)
        self.assertEqual(budget768["vectors"], 6)
        self.assertEqual(budget768["vector_bytes"], 6 * 8 * 2363906)
        self.assertEqual(budget768["required_bytes"], 1_367_785_664)
        self.assertEqual(preflight.allocation_budget(128)["vectors"], 6)
        c1024 = preflight.check_compute_allowed(1024)
        self.assertEqual(c1024["dofs"], 4200450)
        self.assertEqual(c1024["nodes"], 2100225)
        self.assertEqual(c1024["elements"], 4194304)
        self.assertEqual(c1024["free_dofs"], 4200447)
        budget1024 = preflight.allocation_budget(1024)
        self.assertEqual(budget1024["vectors"], 6)
        self.assertEqual(budget1024["vector_bytes"], 201621600)
        self.assertEqual(budget1024["required_bytes"], 1_544_093_888)
        self.assertEqual(preflight.STANDARD_COMPARE_MAX_NY, 768)
        self.assertEqual(preflight.COMPUTE_MAX_NY, 1024)
        with self.assertRaises(preflight.PreflightError):
            preflight.check_compute_allowed(1026)
        with self.assertRaises(preflight.PreflightError):
            preflight.check_standard_compute_allowed(770)
        with self.assertRaises(preflight.PreflightError):
            preflight.check_standard_compute_allowed(1024)
        with self.assertRaises(preflight.PreflightError):
            preflight.preflight_memory(1026, allocated=True)
        with self.assertRaises(preflight.PreflightError):
            preflight.preflight_memory(256, allocated=False)
        self.assertEqual(bench.case_block(512, c512, False)["trial_cap_ny_max"],
                         768)
        self.assertEqual(bench.case_block(768, c768, False)["trial_cap_ny_max"],
                         768)
        self.assertEqual(bench.case_block(1024, c1024, False)["trial_cap_ny_max"],
                         768)
        self.assertEqual(
            bench.diagnostic_case_block(c1024, bench.ARCHIVED_WITNESS_REPORT_SHA256)
            ["standard_compare_cap_ny_max"], 768)
        self.assertEqual(
            bench.diagnostic_case_block(c1024, bench.ARCHIVED_WITNESS_REPORT_SHA256)
            ["diagnostic_cap_ny_max"], 1024)
        self.assertGreater(bench.hard_address_limit(256), budget["vector_bytes"])
        self.assertGreater(bench.hard_address_limit(512),
                           budget512["vector_bytes"])
        self.assertGreater(bench.hard_address_limit(768),
                           budget768["vector_bytes"])
        self.assertEqual(bench.hard_address_limit(768), 4 * 6 * 8 * 2363906
                         + bench.HARD_ADDRESS_MIN_BYTES)
        self.assertEqual(bench.hard_address_limit(1024), 1_074_921_856)
        self.assertEqual(bench.hard_address_limit(1024),
                         4 * budget1024["vector_bytes"]
                         + bench.HARD_ADDRESS_MIN_BYTES)
        self.assertGreater(bench.case_timeout(512), bench.case_timeout(256))
        self.assertGreater(bench.case_timeout(768), bench.case_timeout(512))
        self.assertEqual(bench.case_timeout(768), 4255.832)
        self.assertEqual(bench.case_timeout(1024), 9918.674)
        self.assertGreater(bench.case_timeout(256), bench.case_timeout(128))
        self.assertGreaterEqual(bench.case_timeout(128), 120.0)

    def test_768_cap_is_prepared_without_launching_the_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cgroup.controllers").write_text("memory\n")
            child = root / "a"
            child.mkdir()
            for name, value in (("memory.current", "1000000000"),
                                ("memory.high", "16000000000"),
                                ("memory.max", "16000000000")):
                (child / name).write_text(value)
            meminfo = ("MemTotal:       33554432 kB\n"
                       "MemAvailable:   16777216 kB\n")
            result = preflight.preflight_memory(
                768, meminfo_text=meminfo, proc_cgroup_text="0::/a\n",
                cgroup_root=root)
            self.assertEqual(result["allocated_vector_bytes"], 6 * 8 * 2363906)
            self.assertEqual(result["required_bytes"], 1_367_785_664)
            self.assertTrue(result["margin_ok"])
            result512 = preflight.preflight_memory(
                512, meminfo_text=meminfo, proc_cgroup_text="0::/a\n",
                cgroup_root=root)
            self.assertEqual(result512["required_bytes"], 1_241_809_088)
            result1024 = preflight.preflight_memory(
                1024, meminfo_text=meminfo, proc_cgroup_text="0::/a\n",
                cgroup_root=root)
            self.assertEqual(result1024["allocated_vector_bytes"],
                             201_621_600)
            self.assertEqual(result1024["required_bytes"], 1_544_093_888)
            self.assertEqual(
                result1024["margin_bytes"],
                result1024["effective_available_bytes"]
                - result1024["required_bytes"])
            self.assertTrue(result1024["margin_ok"])
        with mock.patch.object(
                bench, "run_witness_case",
                side_effect=AssertionError("solver must not run")) as mocked, \
             mock.patch.object(
                bench, "run_precision_case",
                side_effect=AssertionError("solver must not run")) as proto_mocked, \
             mock.patch.object(
                bench, "provenance", side_effect=AssertionError(
                    "cap refusal must precede provenance")):
            with self.assertRaises(preflight.PreflightError):
                bench.measure_compare(770)
            with self.assertRaises(preflight.PreflightError):
                bench.measure_compare(1024)
            mocked.assert_not_called()
            proto_mocked.assert_not_called()
        for ny in (512, 768):
            with self.subTest(ny=ny), \
                 mock.patch.object(bench, "provenance", return_value={}), \
                 mock.patch.object(bench, "environment", return_value={}), \
                 mock.patch.object(
                    bench, "run_witness_case",
                    side_effect=bench.witness_harness.ScaleError(
                        "injected before solver")) as witness:
                with self.assertRaisesRegex(
                        bench.witness_harness.ScaleError,
                        "injected before solver"):
                    bench.measure_compare(ny)
                witness.assert_called_once()

    def test_ancestor_cgroup_and_swap_excluded(self):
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
                2, meminfo_text=meminfo, proc_cgroup_text="0::/a/b\n",
                cgroup_root=root)
            self.assertTrue(result["swap_excluded"])
            self.assertEqual(result["cgroup"]["effective_headroom_bytes"], 11_000_000_000)
            self.assertEqual(result["cgroup"]["limiting_constraint"]["field"], "memory.high")
            (root / "memory.high").write_text("1500000000")
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=meminfo, proc_cgroup_text="0::/a/b\n",
                    cgroup_root=root)

    def test_swap_never_counts_and_partial_interface_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cgroup.controllers").write_text("memory\n")
            child = root / "a"
            child.mkdir()
            for node in (root, child):
                (node / "memory.current").write_text("0")
                (node / "memory.high").write_text("max")
                (node / "memory.max").write_text("max")
                (node / "memory.swap.current").write_text("0")
                (node / "memory.swap.max").write_text("1099511627776")
            low_meminfo = ("MemTotal:       33554432 kB\n"
                           "MemAvailable:      65536 kB\n")
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=low_meminfo, proc_cgroup_text="0::/a\n",
                    cgroup_root=root)
            high_meminfo = ("MemTotal:       33554432 kB\n"
                            "MemAvailable:   16777216 kB\n")
            self.assertTrue(preflight.preflight_memory(
                2, meminfo_text=high_meminfo, proc_cgroup_text="0::/a\n",
                cgroup_root=root)["swap_excluded"])
            (root / "memory.high").unlink()
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=high_meminfo, proc_cgroup_text="0::/a\n",
                    cgroup_root=root)

def _synthetic_parsed(counts, gap=0.0, gap_point="right_mid", ux_override=None):
    ny, nx = counts["ny"], counts["nx"]
    rows_cols = {
        "left_mid": (ny // 2, 0), "right_mid": (ny // 2, nx),
        "left_bottom": (0, 0), "right_top": (ny, nx),
        "center": (ny // 2, nx // 2),
    }
    witnesses = {}
    for name, (row, col) in rows_cols.items():
        x = bending.LENGTH * col / nx
        y = bending.HEIGHT * (row / ny - 0.5)
        ux, uy = bending.exact_u(x, y)
        ux_m, uy_m = ux, uy
        if name == gap_point:
            scale = max(abs(ux), abs(uy), 1e-12)
            ux_m = ux + gap * scale
        if name == gap_point and ux_override is not None:
            ux_m = ux_override
        witnesses[name] = {
            "node": 0, "x_m": x, "y_m": y, "ux_m": ux_m, "uy_m": uy_m,
        }
    energy = bending.ENERGY
    return {
        "reported_relative_residual": 1e-11,
        "true_relative_residual_paired": 1e-11,
        "true_relative_residual_rounded": 1e-11,
        "residual_difference_relative": 1e-13,
        "iterations": 1,
        "reaction": {"rx_middle_N": 0.0, "ry_middle_N": 0.0, "rx_top_N": 0.0},
        "balance": {"total_fx_N": 0.0, "total_fy_N": 0.0, "total_mz_Nm": 0.0},
        "external_work_J": 2.0 * energy,
        "strain_energy_J": energy,
        "strain_energy_over_exact": 1.0,
        "witnesses": witnesses,
    }


def _fake_witness_run(counts, parsed, *, validation=None):
    if validation is None:
        validation = {"checks": {"forced_ok": True}, "failures": [], "passed": True}
    return {
        "counts": counts, "parsed": parsed, "timing": {"passes": []},
        "cost": {}, "stdout_sha256": "0" * 64, "stderr_timing_line": "",
        "preflight": {}, "build_preflight": {}, "hard_guard": {},
        "validation": validation,
    }


def _fake_precision_run(counts, parsed, *, validation=None):
    if validation is None:
        validation = bench.validate_precision_result(parsed, counts)
    return {
        "counts": counts, "parsed": parsed, "timing": {"passes": []},
        "cost": {}, "stdout_sha256": "0" * 64, "stderr_timing_line": "",
        "preflight": {}, "build_preflight": {}, "hard_guard": {},
        "validation": validation,
    }


def _run_main(ny, out):
    with mock.patch.object(
            sys, "argv",
            ["bench_precision.py", "--ny", str(ny), "--out", str(out)]):
        return bench.main()


def _diagnostic_fake_run(witness, *, paired=5.0e-11, rounded=5.1e-11,
                         difference=1.1e-11, iterations=26_187,
                         peak_rss_kib=150_000, wall_s=2000.0,
                         guarded_monotonic_s=2000.001,
                         solve_ns=2_000_000_000_000, total_ns=None):
    """Fake run_precision_case(1024) shaped exactly like prototype_report_block."""
    counts = preflight.counts(1024)
    wparsed = witness["parsed_last"]
    first_recursive = witness["passes_last"][0]["reported_relative_residual"]
    header = {
        "mode": "pair", "ny": 1024, "nodes": counts["nodes"],
        "elements": counts["elements"], "dofs": counts["dofs"],
        "free": counts["free_dofs"],
    }
    parsed = {
        "header": header,
        "iterations": iterations,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "external_work_J": wparsed["external_work_J"],
        "strain_energy_J": wparsed["strain_energy_J"],
        "strain_energy_over_exact": wparsed["strain_energy_over_exact"],
        "reaction": copy.deepcopy(wparsed["reaction"]),
        "balance": copy.deepcopy(wparsed["balance"]),
        "witnesses": copy.deepcopy(wparsed["witnesses"]),
    }
    pass_entry = {
        "index": 1,
        "pass_iterations": iterations,
        "total_iterations": iterations,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "best_true_relative_residual": paired,
        "status": "accept",
    }
    setup_ns = 1000
    assembly_ns = 1000
    residual_ns = 1000
    write_ns = 1000
    if total_ns is None:
        total_ns = (setup_ns + assembly_ns + solve_ns
                    + residual_ns + write_ns)
    passes = [copy.deepcopy(pass_entry)]
    timing = {
        "mode": "pair", "ny": 1024, "nodes": counts["nodes"],
        "elements": counts["elements"], "dofs": counts["dofs"],
        "free": counts["free_dofs"], "iterations": iterations,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "passes": passes,
        "setup_ns": setup_ns, "assembly_ns": assembly_ns,
        "solve_ns": solve_ns, "residual_ns": residual_ns,
        "write_ns": write_ns, "total_ns": total_ns,
    }
    cost = {
        "stdout_path": "/tmp/prototype.out",
        "stderr_path": "/tmp/prototype.err",
        "wall_s": wall_s, "user_s": 1999.0, "system_s": 0.1,
        "cpu_s": 1999.1, "peak_rss_kib": peak_rss_kib,
        "peak_rss_MiB": round(peak_rss_kib / 1024.0, 1),
        "guarded_monotonic_s": guarded_monotonic_s,
        "address_space_limit_bytes": bench.hard_address_limit(1024),
        "timeout_s": bench.case_timeout(1024),
    }
    effective = 17_575_616_512
    compute_budget = preflight.allocation_budget(1024)
    build_estimate = preflight.BUILD_ESTIMATE_BYTES
    build_required = (int(math.ceil(build_estimate * preflight.SAFETY_FACTOR))
                      + preflight.RESERVE_BYTES)
    preflight_compute = {
        "effective_available_bytes": effective,
        "required_bytes": compute_budget["required_bytes"],
        "margin_bytes": effective - compute_budget["required_bytes"],
        "margin_ok": True,
        "swap_excluded": True,
        "allocated_vector_bytes": compute_budget["vector_bytes"],
        "estimated_peak_bytes": compute_budget["estimated_peak_bytes"],
        "safety_factor": compute_budget["safety_factor"],
        "reserve_bytes": compute_budget["reserve_bytes"],
        "refused": False,
    }
    preflight_build = {
        "effective_available_bytes": effective,
        "required_bytes": build_required,
        "margin_bytes": effective - build_required,
        "margin_ok": True,
        "swap_excluded": True,
        "estimated_peak_bytes": build_estimate,
        "safety_factor": preflight.SAFETY_FACTOR,
        "reserve_bytes": preflight.RESERVE_BYTES,
        "refused": False,
    }
    hard_guard = {
        "address_space_limit_bytes": bench.hard_address_limit(1024),
        "timeout_s": bench.case_timeout(1024),
        "vector_count": 6,
        "allocated_vector_bytes": compute_budget["vector_bytes"],
        "estimated_peak_bytes": compute_budget["estimated_peak_bytes"],
        "required_bytes": compute_budget["required_bytes"],
        "safety_factor": compute_budget["safety_factor"],
        "reserve_bytes": compute_budget["reserve_bytes"],
        "timeout_reference_ny": 256,
        "timeout_safety_factor": 8.0,
        "timeout_base_s": 120.0,
        "timeout_max_s": 43200.0,
    }
    validation = bench.validate_precision_result(parsed, counts)
    return {
        "counts": counts, "parsed": parsed, "timing": timing, "cost": cost,
        "stdout_sha256": "a" * 64, "stderr_timing_line": "timing injected",
        "preflight": preflight_compute, "build_preflight": preflight_build,
        "hard_guard": hard_guard, "validation": validation,
    }


def _controlled_imports():
    """Fixture of controlled imported files with matching pinned hashes."""
    from contextlib import contextmanager

    @contextmanager
    def controlled():
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "controlled-imports"
            paths = {}
            expected = {}
            for index, rel in enumerate(bench.IMPORTED_MODULE_PATHS):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(
                    f"# controlled fixture {index} {rel}\n".encode("utf-8"))
                paths[rel] = target
                expected[rel] = bench.sha256_file(target)
            with mock.patch.object(bench, "IMPORTED_MODULE_PATHS", paths), \
                 mock.patch.object(bench, "IMPORTED_MODULE_EXPECTED_SHA256",
                                   expected):
                yield {"root": root, "paths": paths, "expected": expected}

    return controlled()


class Diagnostic1024Harness(unittest.TestCase):
    def test_end_to_end_injection_uses_archived_witness_without_replay(self):
        witness, witness_sha, witness_bytes = \
            bench.load_archived_witness_report()
        fake_run = _diagnostic_fake_run(witness)
        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            out = Path(temporary) / "ny1024-diagnostic.json"
            with mock.patch.object(
                    bench, "run_precision_case",
                    return_value=copy.deepcopy(fake_run)) as prototype, \
                 mock.patch.object(
                    bench, "run_witness_case",
                    side_effect=AssertionError("witness must not be replayed")) as replay, \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--ny", "1024", "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 0)
            prototype.assert_called_once_with(1024, "pair")
            replay.assert_not_called()
            report = json.loads(out.read_text())
            self.assertEqual(report["mode"], "diagnostic-1024")
            self.assertFalse(report["partial"])
            self.assertTrue(report["passed"])
            self.assertFalse(report["pause_required"])
            self.assertEqual(report["decision"],
                             "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY")
            self.assertIs(report["authorizes_10m"], False)
            self.assertIs(report["automatic_10m_authorization"], False)
            self.assertFalse(report["witness"]["replayed"])
            self.assertEqual(report["witness"]["sha256"], witness_sha)
            self.assertEqual(report["witness"]["bytes"], witness_bytes)
            self.assertEqual(report["witness"]["expected_sha256"],
                             bench.ARCHIVED_WITNESS_REPORT_SHA256)
            self.assertEqual(report["provenance"]["witness_report_sha256"],
                             bench.ARCHIVED_WITNESS_REPORT_SHA256)
            self.assertTrue(report["provenance"]
                            ["witness_report_verified_before_launch"])
            self.assertEqual(
                set(report["provenance"]["imported_modules_sha256"]),
                set(bench.IMPORTED_MODULE_EXPECTED_SHA256))
            self.assertTrue(
                report["provenance"]["imported_modules_all_pinned_match"])
            self.assertTrue(
                report["provenance"]["imported_modules_strict_enforced"])
            self.assertIn("git_dirty", report["provenance"])
            self.assertIn("is_git_worktree", report["provenance"])
            self.assertTrue(report["prototype_block"]["completed"])
            self.assertEqual(report["prototype_block"], report["prototype"])
            block = report["prototype_block"]
            self.assertEqual(block["preflight"]["allocated_vector_bytes"],
                             201_621_600)
            self.assertEqual(block["preflight"]["required_bytes"],
                             1_544_093_888)
            self.assertEqual(
                block["preflight"]["required_bytes"],
                2 * block["preflight"]["estimated_peak_bytes"]
                + block["preflight"]["reserve_bytes"])
            self.assertEqual(block["build_preflight"]["required_bytes"],
                             1_207_959_552)
            self.assertEqual(
                block["build_preflight"]["required_bytes"],
                2 * block["build_preflight"]["estimated_peak_bytes"]
                + block["build_preflight"]["reserve_bytes"])
            self.assertEqual(block["sample"]["hard_guard"]
                             ["allocated_vector_bytes"], 201_621_600)
            self.assertEqual(block["sample"]["hard_guard"]["required_bytes"],
                             1_544_093_888)
            self.assertEqual(block["sample"]["hard_guard"]
                             ["estimated_peak_bytes"],
                             preflight.allocation_budget(1024)
                             ["estimated_peak_bytes"])
            self.assertEqual(block["sample"]["hard_guard"]["required_bytes"],
                             2 * block["sample"]["hard_guard"]
                             ["estimated_peak_bytes"]
                             + block["sample"]["hard_guard"]["reserve_bytes"])
            self.assertEqual(block["sample"]["total_ns"],
                             sum(block["sample"][key] for key in
                                 ("setup_ns", "assembly_ns", "solve_ns",
                                  "residual_ns", "write_ns")))
            diagnostic = report["diagnostic"]
            self.assertTrue(diagnostic["passed"])
            self.assertEqual(diagnostic["decision"],
                             "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY")
            self.assertIs(diagnostic["authorizes_10m"], False)
            self.assertIs(diagnostic["automatic_10m_authorization"], False)
            self.assertTrue(diagnostic["criteria"]["witness_archived"]["ok"])
            self.assertTrue(diagnostic["criteria"]["prototype_block"]["ok"])

    def test_witness_sha_mismatch_is_refused_before_calculation(self):
        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            folder = Path(temporary)
            tampered = folder / "ny1024-trial-traced.json"
            tampered.write_bytes(bench.ARCHIVED_WITNESS_REPORT.read_bytes()
                                 + b" ")
            out = folder / "diagnostic.json"
            with mock.patch.object(
                    bench, "ARCHIVED_WITNESS_REPORT", tampered), \
                 mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=AssertionError("must not calculate")) as prototype, \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 2)
            prototype.assert_not_called()
            self.assertFalse(out.exists())
            with self.assertRaisesRegex(
                    bench.PrecisionError, "archived witness report SHA-256"):
                bench.verify_archived_witness_report(tampered)
            with self.assertRaisesRegex(
                    bench.PrecisionError, "archived witness report SHA-256"):
                bench.load_archived_witness_report(tampered)

    def test_precision_1024_verifies_witness_under_lock_before_child(self):
        events = []
        held = {"value": False}

        class FakeLock:
            def __init__(self, path=None):
                self.path = path

            def __enter__(self):
                held["value"] = True
                events.append("lock_enter")
                return self

            def __exit__(self, *exc_info):
                held["value"] = False
                events.append("lock_exit")
                return False

        def verify_artifacts():
            self.assertTrue(held["value"])
            events.append("verify_artifacts")
            return {}

        original_verify_imports = bench.verify_imported_modules

        def verify_imports(*args, **kwargs):
            self.assertTrue(held["value"])
            self.assertTrue(kwargs.get("strict", True))
            events.append("verify_imported_modules")
            return original_verify_imports(*args, **kwargs)

        def verify_witness():
            self.assertTrue(held["value"])
            events.append("verify_witness")
            return bench.ARCHIVED_WITNESS_REPORT_SHA256

        with _controlled_imports(), \
             mock.patch.object(bench.preflight, "HeavyLock", FakeLock), \
             mock.patch.object(bench, "verify_artifacts",
                               side_effect=verify_artifacts), \
             mock.patch.object(bench, "verify_imported_modules",
                               side_effect=verify_imports), \
             mock.patch.object(bench, "verify_archived_witness_report",
                               side_effect=verify_witness), \
             mock.patch.object(
                 bench.preflight, "preflight_memory",
                 side_effect=bench.PrecisionError("injected stop")) as memory, \
             mock.patch.object(
                 bench.witness_harness, "execute_guarded",
                 side_effect=AssertionError("child must not launch")) as child:
            with self.assertRaisesRegex(bench.PrecisionError, "injected stop"):
                bench.run_precision_case(1024, "pair")
        self.assertEqual(events, ["lock_enter", "verify_artifacts",
                                  "verify_imported_modules",
                                  "verify_witness", "lock_exit"])
        memory.assert_called_once()
        child.assert_not_called()

    def test_precision_1024_refuses_tampered_witness_inside_lock(self):
        class FakeLock:
            def __init__(self, path=None):
                self.path = path

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            tampered = Path(temporary) / "witness.json"
            tampered.write_bytes(bench.ARCHIVED_WITNESS_REPORT.read_bytes()
                                 + b" ")
            with mock.patch.object(bench, "ARCHIVED_WITNESS_REPORT", tampered), \
                 mock.patch.object(bench.preflight, "HeavyLock", FakeLock), \
                 mock.patch.object(bench, "verify_artifacts", return_value={}), \
                 mock.patch.object(
                     bench.preflight, "preflight_memory",
                     side_effect=AssertionError("preflight must not run")) as memory, \
                 mock.patch.object(
                     bench.witness_harness, "execute_guarded",
                     side_effect=AssertionError("child must not launch")) as child:
                with self.assertRaisesRegex(
                        bench.PrecisionError, "archived witness report SHA-256"):
                    bench.run_precision_case(1024, "pair")
            memory.assert_not_called()
            child.assert_not_called()

    def test_failures_preserve_raw_block_and_diagnostic_even_on_error(self):
        cases = (
            ("preflight", preflight.PreflightError(
                "memory preflight refused: injected")),
            ("os_error", OSError("injected I/O failure")),
            ("timeout", bench.witness_harness.ScaleError(
                "prec exceeded bounded timeout 120.0s")),
            ("signal", bench.HarnessInterrupted(int(signal.SIGTERM))),
        )
        for kind, error in cases:
            with self.subTest(kind=kind):
                with tempfile.TemporaryDirectory() as temporary:
                    out = Path(temporary) / f"{kind}.json"
                    with mock.patch.object(
                            bench, "provenance", return_value={}), \
                         mock.patch.object(
                            bench, "environment", return_value={}), \
                         mock.patch.object(
                            bench, "run_witness_case",
                            side_effect=AssertionError("no replay")), \
                         mock.patch.object(
                            bench, "run_precision_case",
                            side_effect=error), \
                         mock.patch.object(
                            sys, "argv",
                            ["bench_precision.py", "--diagnostic-1024",
                             "--out", str(out)]):
                        code = bench.main()
                    expected = (128 + int(signal.SIGTERM)
                                if kind == "signal" else 1)
                    self.assertEqual(code, expected)
                    report = json.loads(out.read_text())
                    self.assertTrue(report["partial"])
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["decision"], "FAILED")
                    self.assertIs(report["authorizes_10m"], False)
                    self.assertIs(report["automatic_10m_authorization"], False)
                    block = report["prototype_block"]
                    self.assertEqual(block, report["prototype"])
                    self.assertFalse(block["completed"])
                    self.assertEqual(block["failure_kind"], kind)
                    self.assertIn(str(error), block["error"])
                    diagnostic = report["diagnostic"]
                    self.assertIsInstance(diagnostic, dict)
                    self.assertFalse(diagnostic["passed"])
                    self.assertEqual(diagnostic["decision"], "FAILED")
                    self.assertIs(diagnostic["authorizes_10m"], False)
                    self.assertIs(diagnostic["automatic_10m_authorization"],
                                  False)
                    self.assertTrue(diagnostic["criteria"][
                        "prototype_block"]["issues"])
                    if kind == "signal":
                        self.assertEqual(report["interrupted_signal"],
                                         int(signal.SIGTERM))
                        self.assertEqual(block["interrupted_signal"],
                                         int(signal.SIGTERM))
                    else:
                        self.assertNotIn("interrupted_signal", report)

    def test_witness_refusal_under_lock_aborts_before_calculation(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "lock-mismatch.json"
            with mock.patch.object(
                    bench, "provenance", return_value={}), \
                 mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=bench.ArchivedWitnessError(
                        "archived witness report SHA-256 mismatch: "
                        "injected")), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_validation_failure_after_run_preserves_raw_block_and_diagnostic(self):
        witness, _, _ = bench.load_archived_witness_report()
        fake_run = _diagnostic_fake_run(
            witness, paired=1.5e-10, rounded=1.6e-10)
        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            out = Path(temporary) / "validation-fail.json"
            with mock.patch.object(
                    bench, "run_precision_case",
                    return_value=copy.deepcopy(fake_run)), \
                 mock.patch.object(
                    bench, "run_witness_case",
                    side_effect=AssertionError("no replay")), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertFalse(report["partial"])
            self.assertFalse(report["passed"])
            block = report["prototype_block"]
            self.assertTrue(block["completed"])
            self.assertFalse(block["validation_last"]["passed"])
            self.assertIn("paired_residual_within_accept",
                          block["validation_last"]["failures"])
            self.assertIsNotNone(report["diagnostic"])
            self.assertFalse(report["diagnostic"]["passed"])
            self.assertEqual(report["diagnostic"]["decision"], "FAILED")
            self.assertIs(report["authorizes_10m"], False)

    def test_evaluator_exception_fails_closed_and_preserves_raw_block(self):
        witness, _, _ = bench.load_archived_witness_report()
        fake_run = _diagnostic_fake_run(witness)
        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            out = Path(temporary) / "evaluator-error.json"
            with mock.patch.object(
                    bench, "run_precision_case",
                    return_value=copy.deepcopy(fake_run)), \
                 mock.patch.object(
                    bench.diagnostic_1024, "evaluate_diagnostic",
                    side_effect=RuntimeError("injected evaluator failure")), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertFalse(report["passed"])
            self.assertTrue(report["prototype_block"]["completed"])
            self.assertEqual(report["diagnostic"]["decision"], "FAILED")
            self.assertIn("injected evaluator failure",
                          " ".join(report["diagnostic"]["failures"]))
            self.assertIs(report["diagnostic"]["authorizes_10m"], False)
            self.assertIs(report["authorizes_10m"], False)

    def test_pause_decision_exits_1_and_never_authorizes_10m(self):
        witness, _, _ = bench.load_archived_witness_report()
        fake_run = _diagnostic_fake_run(
            witness, paired=8.5e-11, rounded=8.6e-11)
        with tempfile.TemporaryDirectory() as temporary, _controlled_imports():
            out = Path(temporary) / "pause.json"
            with mock.patch.object(
                    bench, "run_precision_case",
                    return_value=copy.deepcopy(fake_run)), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertFalse(report["partial"])
            self.assertFalse(report["passed"])
            self.assertTrue(report["pause_required"])
            self.assertEqual(report["decision"], "PAUSE")
            self.assertEqual(report["diagnostic"]["decision"], "PAUSE")
            self.assertTrue(report["diagnostic"]["passed"])
            self.assertIn("true_residual_above_8e-11",
                          report["pause_triggers"])
            self.assertIs(report["authorizes_10m"], False)
            self.assertIs(report["automatic_10m_authorization"], False)
            self.assertIs(report["diagnostic"]["authorizes_10m"], False)
            self.assertIs(report["diagnostic"]["automatic_10m_authorization"],
                          False)

    def test_explicit_diagnostic_mode_only_and_standard_cap_stays_768(self):
        with mock.patch.object(
                bench, "provenance",
                side_effect=AssertionError("refusal must precede provenance")), \
             mock.patch.object(
                bench, "run_witness_case",
                side_effect=AssertionError("no witness replay")) as replay, \
             mock.patch.object(
                bench, "run_precision_case",
                side_effect=AssertionError("no calculation")) as prototype:
            with self.assertRaises(preflight.PreflightError):
                bench.measure_compare(1024)
            with self.assertRaises(bench.PrecisionError):
                bench.measure_diagnostic_1024(768)
            replay.assert_not_called()
            prototype.assert_not_called()
        with self.assertRaises(bench.witness_harness.ScaleError):
            bench.run_witness_case(1024, "stencil")
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "standard-1024.json"
            with mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--ny", "1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            with mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--ny", "768", "--out", str(out)]):
                with self.assertRaises(SystemExit) as caught:
                    bench.main()
            self.assertEqual(caught.exception.code, 2)

    def test_evaluate_diagnostic_receives_exact_archived_witness_bytes(self):
        witness, witness_sha, _ = bench.load_archived_witness_report()
        fake_run = _diagnostic_fake_run(witness)
        captured = {}

        def capture(witness_arg, prototype_block):
            captured["witness"] = witness_arg
            captured["block"] = prototype_block
            return {
                "schema": "catory-phase5-precision-diagnostic-1024-v1",
                "kind": "prototype-only-vs-archived-scale-witness-diagnostic",
                "authorizes_10m": True,
                "automatic_10m_authorization": True,
                "passed": True,
                "failures": [],
                "pause_triggers": [],
                "triggers": [],
                "pause_required": False,
                "decision": "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY",
            }

        with mock.patch.object(
                bench, "provenance", return_value={}), \
             mock.patch.object(
                bench, "environment", return_value={}), \
             mock.patch.object(
                bench, "run_precision_case",
                return_value=copy.deepcopy(fake_run)), \
             mock.patch.object(
                bench.diagnostic_1024, "evaluate_diagnostic",
                side_effect=capture), \
             mock.patch.object(
                sys, "argv",
                ["bench_precision.py", "--diagnostic-1024", "--out",
                 str(Path(tempfile.gettempdir()) / "unused-diagnostic.json")]):
            report = bench.measure_diagnostic_1024()
        self.assertEqual(captured["witness"], witness)
        self.assertEqual(bench.load_archived_witness_report()[0],
                         captured["witness"])
        self.assertEqual(captured["witness"],
                         json.loads(bench.ARCHIVED_WITNESS_REPORT.read_text()))
        self.assertTrue(captured["block"]["completed"])
        self.assertEqual(captured["block"]["preflight"]
                         ["allocated_vector_bytes"], 201_621_600)
        self.assertIs(report["authorizes_10m"], False)
        self.assertIs(report["automatic_10m_authorization"], False)
        self.assertIs(report["diagnostic"]["authorizes_10m"], False)
        self.assertIs(report["diagnostic"]
                      ["automatic_10m_authorization"], False)
        self.assertEqual(report["witness"]["sha256"], witness_sha)


class Ny512AnalyticAcceptance(unittest.TestCase):
    def test_boundary_and_nonfinite_are_explicit(self):
        tolerance = bench.WITNESS_ANALYTIC_TOLERANCE
        self.assertEqual(tolerance, 5e-3)
        self.assertTrue(bench.analytic_gap_within_tolerance(tolerance, tolerance))
        self.assertTrue(bench.analytic_gap_within_tolerance(
            math.nextafter(tolerance, 0.0), tolerance))
        self.assertFalse(bench.analytic_gap_within_tolerance(
            math.nextafter(tolerance, math.inf), tolerance))
        for value in (math.nan, math.inf, -math.inf, -1e-3):
            self.assertFalse(bench.analytic_gap_within_tolerance(value, tolerance))

    def test_ny512_enforced_for_both_variants_and_small_sizes_informational(self):
        for ny in (512, 768):
            with self.subTest(ny=ny):
                counts = preflight.counts(ny)
                parsed = _synthetic_parsed(counts, gap=5.129e-3)
                analytic = bench.witness_analytic_report(parsed, counts)
                self.assertTrue(analytic["finite"])
                self.assertTrue(analytic["required_for_acceptance"])
                self.assertTrue(analytic["tolerance_enforced"])
                self.assertFalse(analytic["within_tolerance"])
                self.assertGreater(analytic["max_relative_gap"], 5e-3)
                self.assertEqual(analytic["criterion"],
                                 "required_acceptance_finite_relative_gap")
                # Witness variant.
                witness = _fake_witness_run(counts, parsed)
                bench.attach_witness_analytic(witness)
                self.assertFalse(witness["validation"]["passed"])
                self.assertIn("witness_analytic_within_tolerance",
                              witness["validation"]["failures"])
                self.assertTrue(witness["validation"]
                                ["witness_analytic_required_for_acceptance"])
                # Prototype variant.
                prototype_validation = bench.validate_precision_result(
                    parsed, counts)
                self.assertFalse(prototype_validation["passed"])
                self.assertIn("witness_analytic_within_tolerance",
                              prototype_validation["failures"])
                self.assertFalse(prototype_validation["checks"][
                    "witness_analytic_within_tolerance"])
                self.assertTrue(prototype_validation[
                    "witness_analytic_required_for_acceptance"])
                self.assertTrue(prototype_validation["witness_analytic"]["finite"])
        # Small sizes keep the informational status even above 5e-3.
        for ny in (128, 256):
            counts = preflight.counts(ny)
            parsed = _synthetic_parsed(counts, gap=5.129e-3)
            analytic = bench.witness_analytic_report(parsed, counts)
            self.assertFalse(analytic["required_for_acceptance"])
            self.assertFalse(analytic["tolerance_enforced"])
            self.assertFalse(analytic["within_tolerance"])
            self.assertEqual(
                analytic["criterion"],
                "informational_only_discrete_mesh_convergence")
            witness = _fake_witness_run(counts, parsed)
            bench.attach_witness_analytic(witness)
            self.assertTrue(witness["validation"]["passed"])
            validation = bench.validate_precision_result(parsed, counts)
            self.assertTrue(validation["passed"], validation["failures"])
            self.assertNotIn("witness_analytic_within_tolerance",
                             validation["checks"])

    def test_nonfinite_gap_is_rejected_at_ny512(self):
        for ny in (512, 768):
            with self.subTest(ny=ny):
                counts = preflight.counts(ny)
                parsed = _synthetic_parsed(counts, gap_point="right_mid",
                                           ux_override=math.nan)
                analytic = bench.witness_analytic_report(parsed, counts)
                self.assertFalse(analytic["finite"])
                self.assertFalse(analytic["within_tolerance"])
                self.assertEqual(analytic["status"], "non_finite_gap")
                self.assertIsNone(analytic["max_relative_gap"])
                validation = bench.validate_precision_result(parsed, counts)
                self.assertFalse(validation["passed"])
                self.assertFalse(validation["checks"][
                    "witness_analytic_within_tolerance"])

    def test_extreme_finite_gap_preserves_witness_and_json(self):
        counts = preflight.counts(512)
        parsed = _synthetic_parsed(counts, gap_point="right_mid",
                                   ux_override=1e308)
        self.assertTrue(math.isfinite(1e308))
        analytic = bench.witness_analytic_report(parsed, counts)
        self.assertFalse(analytic["finite"])
        self.assertFalse(analytic["within_tolerance"])
        self.assertEqual(analytic["status"], "non_finite_gap")
        self.assertIsNone(analytic["max_relative_gap"])
        self.assertIsNone(analytic["points"]["right_mid"]["relative_gap"])
        self.assertIsNone(analytic["points"]["right_mid"]["gap_ux"])
        witness = _fake_witness_run(counts, parsed)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "ny512-extreme-gap.json"
            with mock.patch.object(bench, "provenance", return_value={}), \
                 mock.patch.object(bench, "environment", return_value={}), \
                 mock.patch.object(bench, "run_witness_case",
                                   return_value=copy.deepcopy(witness)), \
                 mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=AssertionError("prototype must not run")) as prototype:
                code = _run_main(512, out)
            prototype.assert_not_called()
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertTrue(report["partial"])
            self.assertFalse(report["passed"])
            self.assertEqual(
                report["witness"]["parsed_last"]["witnesses"]["right_mid"]["ux_m"],
                1e308)
            self.assertFalse(report["witness_analytic"]["witness"]["finite"])
            self.assertIsNone(
                report["witness_analytic"]["witness"]["max_relative_gap"])

    def test_extreme_prototype_comparison_gap_is_json_safe(self):
        counts = preflight.counts(128)
        witness_parsed = _synthetic_parsed(counts)
        witness_parsed["true_relative_residual"] = 1e-11
        witness = _fake_witness_run(counts, witness_parsed)
        prototype_parsed = _synthetic_parsed(
            counts, gap_point="right_mid", ux_override=1e308)
        prototype = _fake_precision_run(counts, prototype_parsed)
        comparison = bench.compare_witness_prototype(128, witness, prototype)
        self.assertFalse(comparison["passed"])
        self.assertIn("witness_points_consistent", comparison["failures"])
        self.assertIsNone(comparison["witness_worst_relative_gap"])
        self.assertIsNone(comparison["witness_gaps"]["right_mid"]["relative"])
        json.dumps(comparison, allow_nan=False)

    def test_simulated_512_witness_failure_skips_prototype_and_exits_1(self):
        counts = preflight.counts(512)
        parsed = _synthetic_parsed(counts, gap=5.129e-3)
        witness = _fake_witness_run(counts, parsed)
        with mock.patch.object(bench, "provenance", return_value={}), \
             mock.patch.object(bench, "environment", return_value={}), \
             mock.patch.object(bench, "run_witness_case",
                               return_value=copy.deepcopy(witness)), \
             mock.patch.object(bench, "run_precision_case",
                               side_effect=AssertionError(
                                   "prototype must not run")) as prototype:
            report = bench.measure_compare(512)
        prototype.assert_not_called()
        self.assertTrue(report["partial"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["prototype"]["failure_kind"],
                         "witness_validation")
        self.assertTrue(report["prototype"]["not_run"])
        self.assertFalse(report["prototype"]["completed"])
        self.assertIn("witness validation failed",
                      " ".join(report["failures"]))
        self.assertGreater(report["witness_analytic"]["witness"]
                           ["max_relative_gap"], 5e-3)
        self.assertTrue(report["witness_analytic"]
                        ["required_for_acceptance"])
        self.assertTrue(report["case"]
                        ["witness_analytic_required_for_acceptance"])
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "ny512-witness-fail.json"
            with mock.patch.object(bench, "provenance", return_value={}), \
                 mock.patch.object(bench, "environment", return_value={}), \
                 mock.patch.object(bench, "run_witness_case",
                                   return_value=copy.deepcopy(witness)), \
                 mock.patch.object(bench, "run_precision_case",
                                   side_effect=AssertionError(
                                       "prototype must not run")) as prototype:
                code = _run_main(512, out)
            prototype.assert_not_called()
            self.assertEqual(code, 1)
            written = json.loads(out.read_text())
            self.assertTrue(written["partial"])
            self.assertFalse(written["passed"])
            self.assertEqual(written["prototype"]["failure_kind"],
                             "witness_validation")

    def test_simulated_512_prototype_analytic_failure_exits_1(self):
        counts = preflight.counts(512)
        witness = _fake_witness_run(counts, _synthetic_parsed(counts))
        prototype = _fake_precision_run(
            counts, _synthetic_parsed(counts, gap=5.129e-3))
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "ny512-prototype-fail.json"
            with mock.patch.object(bench, "provenance", return_value={}), \
                 mock.patch.object(bench, "environment", return_value={}), \
                 mock.patch.object(bench, "run_witness_case",
                                   return_value=copy.deepcopy(witness)), \
                 mock.patch.object(bench, "run_precision_case",
                                   return_value=copy.deepcopy(prototype)), \
                 mock.patch.object(bench, "compare_witness_prototype",
                                   return_value={"passed": True}):
                code = _run_main(512, out)
            self.assertEqual(code, 1)
            written = json.loads(out.read_text())
            self.assertFalse(written["partial"])
            self.assertFalse(written["passed"])
            self.assertIn("prototype validation failed", written["failures"])
            self.assertTrue(written["witness_analytic"]
                            ["required_for_acceptance"])
            self.assertTrue(written["witness_analytic"]["witness"]
                            ["within_tolerance"])
            self.assertFalse(written["witness_analytic"]["prototype"]
                             ["within_tolerance"])
            self.assertTrue(written["witness_analytic"]["prototype"][
                "required_for_acceptance"])


class ArtifactRecheckUnderLock(unittest.TestCase):
    def test_precision_rechecks_artifacts_inside_lock_before_child(self):
        events = []
        held = {"value": False}

        class FakeLock:
            def __init__(self, path=None):
                self.path = path
            def __enter__(self):
                held["value"] = True
                events.append("lock_enter")
                return self
            def __exit__(self, *exc_info):
                held["value"] = False
                events.append("lock_exit")
                return False

        def verify():
            self.assertTrue(held["value"], "verify_artifacts must run under lock")
            events.append("verify")
            return {}

        with mock.patch.object(bench.preflight, "HeavyLock", FakeLock), \
             mock.patch.object(bench, "verify_artifacts", side_effect=verify), \
             mock.patch.object(
                 bench.preflight, "preflight_memory",
                 side_effect=bench.PrecisionError("injected stop")) as memory, \
             mock.patch.object(
                 bench.witness_harness, "execute_guarded",
                 side_effect=AssertionError("child must not launch")) as child:
            with self.assertRaisesRegex(bench.PrecisionError, "injected stop"):
                bench.run_precision_case(2, "pair")
        self.assertEqual(events, ["lock_enter", "verify", "lock_exit"])
        memory.assert_called_once()
        child.assert_not_called()

    def test_witness_rechecks_artifacts_inside_lock_before_child(self):
        events = []
        held = {"value": False}

        class FakeLock:
            def __init__(self, path=None):
                self.path = path
            def __enter__(self):
                held["value"] = True
                events.append("lock_enter")
                return self
            def __exit__(self, *exc_info):
                held["value"] = False
                events.append("lock_exit")
                return False

        def verify():
            self.assertTrue(held["value"], "verify_artifacts must run under lock")
            events.append("verify")
            return {}

        with mock.patch.object(bench.preflight, "HeavyLock", FakeLock), \
             mock.patch.object(bench, "verify_artifacts", side_effect=verify), \
             mock.patch.object(
                 bench.witness_harness.preflight, "preflight_memory",
                 side_effect=bench.witness_harness.ScaleError(
                     "injected stop")) as memory, \
             mock.patch.object(
                 bench.witness_harness, "execute_guarded",
                 side_effect=AssertionError("child must not launch")) as child:
            with self.assertRaisesRegex(
                    bench.witness_harness.ScaleError, "injected stop"):
                bench.run_witness_case(2, "stencil")
        self.assertEqual(events, ["lock_enter", "verify", "lock_exit"])
        memory.assert_called_once()
        child.assert_not_called()


class SignalProtectionBoundaries(unittest.TestCase):
    def test_sigterm_just_before_measure_guard_removes_empty_reservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "before-guard.json"

            def interrupt(*_args, **_kwargs):
                os.kill(os.getpid(), signal.SIGTERM)
                raise AssertionError("signal must interrupt")

            with mock.patch.object(bench, "measure_compare",
                                   side_effect=interrupt):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertFalse(out.exists())

    def test_sigterm_after_exclusive_reservation_removes_empty_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "reservation.json"
            original_open = bench.ExclusiveOutput.open

            def open_then_signal(self):
                result = original_open(self)
                os.kill(os.getpid(), signal.SIGTERM)
                return result

            with mock.patch.object(bench.ExclusiveOutput, "open",
                                   open_then_signal):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertFalse(out.exists())

    def test_sigterm_just_after_measure_guard_preserves_complete_result(self):
        counts = preflight.counts(128)
        witness = _fake_witness_run(counts, _synthetic_parsed(counts))
        prototype = _fake_precision_run(counts, _synthetic_parsed(counts))
        original_exit = bench.SignalGuard.__exit__
        sent = []
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "after-guard.json"

            def exit_then_signal(self, *exc_info):
                result = original_exit(self, *exc_info)
                if not sent:
                    sent.append(True)
                    os.kill(os.getpid(), signal.SIGTERM)
                return result

            with mock.patch.object(bench, "provenance", return_value={}), \
                 mock.patch.object(bench, "environment", return_value={}), \
                 mock.patch.object(bench, "run_witness_case",
                                   return_value=copy.deepcopy(witness)), \
                 mock.patch.object(bench, "run_precision_case",
                                   return_value=copy.deepcopy(prototype)), \
                 mock.patch.object(bench, "compare_witness_prototype",
                                   return_value={"passed": True}), \
                 mock.patch.object(bench.SignalGuard, "__exit__",
                                   exit_then_signal):
                code = _run_main(128, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertTrue(sent)
            report = json.loads(out.read_text())
            self.assertFalse(report["partial"])
            self.assertTrue(report["passed"])
            self.assertEqual(report["interrupted_signal"],
                             int(signal.SIGTERM))
            self.assertTrue(report["interrupted_after_completion"])
            self.assertEqual(report["case"]["ny"], 128)

    def test_sigterm_during_final_write_commits_report_and_keeps_signal_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "write.json"
            report = {"schema": "test-write", "passed": True,
                      "partial": False, "marker": 42}
            original_write = bench.ExclusiveOutput.write
            sent = []

            def write_then_signal(self, text):
                original_write(self, text)
                if not sent:
                    sent.append(True)
                    os.kill(os.getpid(), signal.SIGTERM)

            with mock.patch.object(bench, "measure_compare",
                                   return_value=dict(report)), \
                 mock.patch.object(bench.ExclusiveOutput, "write",
                                   write_then_signal):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertTrue(sent)
            self.assertEqual(json.loads(out.read_text()), report)

    def test_sigterm_during_final_sha_preserves_report_and_code_143(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "sha.json"
            report = {"schema": "test-sha", "passed": True,
                      "partial": False, "marker": 99}
            original_sha = bench.sha256_file
            sent = []

            def hash_then_signal(path):
                value = original_sha(path)
                if not sent:
                    sent.append(True)
                    os.kill(os.getpid(), signal.SIGTERM)
                return value

            with mock.patch.object(bench, "measure_compare",
                                   return_value=dict(report)), \
                 mock.patch.object(bench, "sha256_file", hash_then_signal):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertTrue(sent)
            self.assertEqual(json.loads(out.read_text()), report)
            self.assertEqual(original_sha(out), hash_then_signal(out))

    def test_sigterm_between_measure_return_and_commit_preserves_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "post-measure.json"
            report = {"schema": "test-result", "passed": True,
                      "partial": False, "marker": 7}

            def return_and_signal(ny, result_holder=None):
                if result_holder is not None:
                    result_holder.append(dict(report))
                os.kill(os.getpid(), signal.SIGTERM)
                return dict(report)

            with mock.patch.object(bench, "measure_compare",
                                   side_effect=return_and_signal):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            written = json.loads(out.read_text())
            self.assertTrue(written["passed"])
            self.assertFalse(written["partial"])
            self.assertEqual(written["marker"], 7)
            self.assertEqual(written["interrupted_signal"],
                             int(signal.SIGTERM))

    def test_sigterm_during_final_display_preserves_report_and_returns_143(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "final-display.json"
            report = {"schema": "test-display", "passed": True,
                      "partial": False, "marker": 143}
            original_print = print
            sent = []

            def print_then_signal(*args, **kwargs):
                original_print(*args, **kwargs)
                if not sent:
                    sent.append(True)
                    os.kill(os.getpid(), signal.SIGTERM)

            def return_with_holder(ny, result_holder=None):
                if result_holder is not None:
                    result_holder.append(dict(report))
                return dict(report)

            with mock.patch.object(bench, "measure_compare",
                                   side_effect=return_with_holder), \
                 mock.patch("builtins.print", print_then_signal):
                code = _run_main(2, out)
            self.assertEqual(code, 128 + int(signal.SIGTERM))
            self.assertTrue(sent)
            self.assertEqual(json.loads(out.read_text()), report)


class FailureEvidenceCapture(unittest.TestCase):
    """Inject all 4 failure cases on the real run_precision_case path without solver."""

    def _valid_1024_stdout_and_stderr(self):
        counts = preflight.counts(1024)
        nx, ny = counts["nx"], counts["ny"]
        stride = nx + 1
        witness_lines = []
        for name, node in (
            ("left_mid", (ny // 2) * stride),
            ("right_mid", (ny // 2) * stride + nx),
            ("left_bottom", 0),
            ("right_top", ny * stride + nx),
            ("center", (ny // 2) * stride + nx // 2),
        ):
            i = node % stride
            j = node // stride
            x = bending.LENGTH * i / nx
            y = bending.HEIGHT * (j / ny - 0.5)
            ux, uy = bending.exact_u(x, y)
            witness_lines.append(
                f"witness {name} node {node} x_m {x:.17g} y_m {y:.17g} "
                f"ux_m {ux:.17g} uy_m {uy:.17g}"
            )
        stdout_text = "\n".join([
            (f"# p5prec mode pair ny {ny} nodes {counts['nodes']} "
             f"elements {counts['elements']} dofs {counts['dofs']} "
             f"free {counts['free_dofs']}"),
            ("residual iterations 26187 reported_relative_residual 4.9e-11 "
             "true_relative_residual_paired 5.0e-11 "
             "true_relative_residual_rounded 5.1e-11 "
             "residual_difference_relative 1.1e-11"),
            (f"energy external_work_J {2.0 * bending.ENERGY:.17g} "
             f"strain_energy_J {bending.ENERGY:.17g} "
             "strain_energy_over_exact 1.0"),
            "reaction rx_middle_N 0.0 ry_middle_N 0.0 rx_top_N 0.0",
            "balance total_fx_N 0.0 total_fy_N 0.0 total_mz_Nm 0.0",
            *witness_lines,
        ]) + "\n"
        stderr_text = (
            "pass index=1 iterations=26187 total_iterations=26187 "
            "reported_relative_residual=4.9e-11 "
            "true_relative_residual_paired=5.0e-11 "
            "true_relative_residual_rounded=5.1e-11 "
            "residual_difference_relative=1.1e-11 "
            "best_true_relative_residual=5.0e-11 status=accept\n"
            f"timing mode=pair ny={ny} nodes={counts['nodes']} "
            f"elements={counts['elements']} dofs={counts['dofs']} "
            f"free={counts['free_dofs']} iterations=26187 "
            "reported_relative_residual=4.9e-11 "
            "true_relative_residual_paired=5.0e-11 "
            "true_relative_residual_rounded=5.1e-11 "
            "residual_difference_relative=1.1e-11 "
            "setup_ns=1000 assembly_ns=1000 solve_ns=2000000 "
            "residual_ns=1000 write_ns=1000 total_ns=2004000\n"
        )
        return stdout_text, stderr_text

    def _run_simulated_diagnostic(self, execute_fn, out_path):
        class FakeLock:
            def __init__(self, path=None):
                self.path = path
            def __enter__(self):
                return self
            def __exit__(self, *exc_info):
                return False

        budget = preflight.allocation_budget(1024)
        fake_mem = {
            "effective_available_bytes": 20_000_000_000,
            "required_bytes": budget["required_bytes"],
            "margin_bytes": 20_000_000_000 - budget["required_bytes"],
            "margin_ok": True,
            "swap_excluded": True,
            "allocated_vector_bytes": budget["vector_bytes"],
            "estimated_peak_bytes": budget["estimated_peak_bytes"],
            "safety_factor": budget["safety_factor"],
            "reserve_bytes": budget["reserve_bytes"],
            "refused": False,
        }
        fake_build = {
            "effective_available_bytes": 20_000_000_000,
            "required_bytes": 1_207_959_552,
            "margin_bytes": 20_000_000_000 - 1_207_959_552,
            "margin_ok": True,
            "swap_excluded": True,
            "estimated_peak_bytes": preflight.BUILD_ESTIMATE_BYTES,
            "safety_factor": preflight.SAFETY_FACTOR,
            "reserve_bytes": preflight.RESERVE_BYTES,
            "refused": False,
        }
        with _controlled_imports(), \
             mock.patch.object(bench.preflight, "HeavyLock", FakeLock), \
             mock.patch.object(bench, "verify_artifacts", return_value={}), \
             mock.patch.object(bench, "provenance", return_value={"sim": True}), \
             mock.patch.object(bench, "environment", return_value={"sim": True}), \
             mock.patch.object(bench.os, "access", return_value=True), \
             mock.patch.object(bench.preflight, "preflight_memory",
                               return_value=fake_mem), \
             mock.patch.object(bench.preflight, "preflight_build",
                               return_value=fake_build), \
             mock.patch.object(bench.witness_harness, "execute_guarded",
                               side_effect=execute_fn), \
             mock.patch.object(
                 sys, "argv",
                 ["bench_precision.py", "--diagnostic-1024",
                  "--out", str(out_path)]):
            return bench.main(), fake_mem, fake_build

    def test_extra_stderr_preserves_bounded_evidence_and_json_report(self):
        stdout_text, stderr_text = self._valid_1024_stdout_and_stderr()
        extra_stderr = stderr_text + "unexpected extra diagnostic line\n"

        def fake_exec(cmd, folder, name, *, timeout, address_limit_bytes):
            out_file = Path(folder) / f"{name}.out"
            err_file = Path(folder) / f"{name}.err"
            out_file.write_text(stdout_text, encoding="utf-8")
            err_file.write_text(extra_stderr, encoding="utf-8")
            return {
                "stdout_path": str(out_file), "stderr_path": str(err_file),
                "wall_s": 12.34, "user_s": 12.0, "system_s": 0.1,
                "cpu_s": 12.1, "peak_rss_kib": 140000, "peak_rss_MiB": 136.7,
                "guarded_monotonic_s": 12.35,
                "address_space_limit_bytes": address_limit_bytes,
                "timeout_s": timeout,
            }

        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "extra-stderr.json"
            code, fake_mem, fake_build = self._run_simulated_diagnostic(
                fake_exec, out)
            self.assertEqual(code, 1)
            report = json.loads(out.read_text())
            self.assertTrue(report["partial"])
            self.assertFalse(report["passed"])
            block = report["prototype_block"]
            self.assertFalse(block["completed"])
            self.assertEqual(block["status"], "output_invalid")
            self.assertEqual(block["exit_code"], 0)
            self.assertEqual(block["preflight"], fake_mem)
            self.assertEqual(block["build_preflight"], fake_build)
            self.assertEqual(block["hard_guard"]["allocated_vector_bytes"],
                             201_621_600)
            self.assertEqual(block["cost"]["wall_s"], 12.34)
            self.assertTrue(block["stderr"]["present"])
            self.assertFalse(block["stderr"]["truncated"])
            self.assertIn("unexpected extra diagnostic line",
                          block["stderr"]["text"])
            self.assertEqual(block["stderr"]["sha256"],
                             bench.sha256_text(extra_stderr))
            self.assertTrue(block["stdout"]["present"])
            self.assertFalse(block["stdout"]["truncated"])
            self.assertEqual(block["stdout"]["sha256"],
                             bench.sha256_text(stdout_text))
            self.assertEqual(block["failure_evidence"]["exit_code"], 0)
            self.assertIsNone(block["failure_evidence"]["signal"])

    def test_truncated_and_oversized_stdout_preserve_evidence(self):
        stdout_text, stderr_text = self._valid_1024_stdout_and_stderr()
        oversized_stdout = stdout_text + ("X" * (bench.SCALE_OUTPUT_LIMIT + 512))
        short_stdout = "\n".join(stdout_text.splitlines()[:3]) + "\n"
        cases = (
            ("oversized", oversized_stdout, True, "stdout_limit"),
            ("short_truncated", short_stdout, False, "output_invalid"),
        )
        for label, payload, expect_truncated, expect_status in cases:
            with self.subTest(case=label):
                def fake_exec(cmd, folder, name, *, timeout,
                              address_limit_bytes, _payload=payload):
                    out_file = Path(folder) / f"{name}.out"
                    err_file = Path(folder) / f"{name}.err"
                    out_file.write_text(_payload, encoding="utf-8")
                    err_file.write_text(stderr_text, encoding="utf-8")
                    return {
                        "stdout_path": str(out_file),
                        "stderr_path": str(err_file),
                        "wall_s": 5.5, "user_s": 5.4, "system_s": 0.1,
                        "cpu_s": 5.5, "peak_rss_kib": 120000,
                        "peak_rss_MiB": 117.2, "guarded_monotonic_s": 5.51,
                        "address_space_limit_bytes": address_limit_bytes,
                        "timeout_s": timeout,
                    }

                with tempfile.TemporaryDirectory() as temporary:
                    out = Path(temporary) / f"stdout-{label}.json"
                    code, fake_mem, fake_build = self._run_simulated_diagnostic(
                        fake_exec, out)
                    self.assertEqual(code, 1)
                    report = json.loads(out.read_text())
                    block = report["prototype_block"]
                    self.assertFalse(block["completed"])
                    self.assertEqual(block["status"], expect_status)
                    self.assertEqual(block["exit_code"], 0)
                    self.assertTrue(block["stdout"]["present"])
                    self.assertEqual(block["stdout"]["truncated"],
                                     expect_truncated)
                    self.assertEqual(block["stdout"]["sha256"],
                                     bench.sha256_text(payload))
                    self.assertEqual(block["stdout"]["bytes"],
                                     len(payload.encode("utf-8")))
                    if expect_truncated:
                        self.assertEqual(block["stdout"]["captured_bytes"],
                                         bench.SCALE_OUTPUT_LIMIT)
                    else:
                        self.assertEqual(block["stdout"]["text"], payload)
                    self.assertTrue(block["stderr"]["present"])
                    self.assertEqual(block["stderr"]["sha256"],
                                     bench.sha256_text(stderr_text))
                    self.assertEqual(block["preflight"], fake_mem)
                    self.assertEqual(block["build_preflight"], fake_build)
                    self.assertEqual(block["cost"]["wall_s"], 5.5)

    def test_timeout_preserves_evidence_with_partial_and_absent_files(self):
        for with_files in (True, False):
            with self.subTest(with_files=with_files):
                partial_out = "# p5prec partial stdout before timeout\n"
                partial_err = "pass index=1 iterations=5000 status=restart\n"

                def fake_exec(cmd, folder, name, *, timeout,
                              address_limit_bytes, _with_files=with_files):
                    if _with_files:
                        (Path(folder) / f"{name}.out").write_text(
                            partial_out, encoding="utf-8")
                        (Path(folder) / f"{name}.err").write_text(
                            partial_err, encoding="utf-8")
                    raise bench.witness_harness.ScaleError(
                        f"{name} exceeded bounded timeout {timeout}s")

                with tempfile.TemporaryDirectory() as temporary:
                    out = Path(temporary) / f"timeout-{with_files}.json"
                    code, fake_mem, fake_build = self._run_simulated_diagnostic(
                        fake_exec, out)
                    self.assertEqual(code, 1)
                    report = json.loads(out.read_text())
                    block = report["prototype_block"]
                    self.assertFalse(block["completed"])
                    self.assertEqual(block["failure_kind"], "timeout")
                    self.assertEqual(block["status"], "timeout")
                    self.assertIsNone(block["failure_evidence"]["signal"])
                    self.assertEqual(block["preflight"], fake_mem)
                    self.assertEqual(block["build_preflight"], fake_build)
                    self.assertEqual(block["hard_guard"]["timeout_s"],
                                     bench.case_timeout(1024))
                    self.assertIsNone(block["failure_evidence"]["cost"])
                    if with_files:
                        self.assertTrue(block["stdout"]["present"])
                        self.assertEqual(block["stdout"]["text"], partial_out)
                        self.assertEqual(block["stdout"]["sha256"],
                                         bench.sha256_text(partial_out))
                        self.assertTrue(block["stderr"]["present"])
                        self.assertEqual(block["stderr"]["text"], partial_err)
                        self.assertEqual(block["stderr"]["sha256"],
                                         bench.sha256_text(partial_err))
                    else:
                        self.assertFalse(block["stdout"]["present"])
                        self.assertIsNone(block["stdout"]["text"])
                        self.assertIsNone(block["stdout"]["sha256"])
                        self.assertFalse(block["stderr"]["present"])
                        self.assertIsNone(block["stderr"]["text"])
                        self.assertIsNone(block["stderr"]["sha256"])

    def test_sigterm_preserves_evidence_exit_143_with_partial_and_absent_files(self):
        for with_files in (True, False):
            with self.subTest(with_files=with_files):
                partial_out = "# p5prec partial stdout before sigterm\n"
                partial_err = "pass index=1 iterations=9000 status=restart\n"
                partial_time = "Command terminated by signal 9\n42.50 42.10 0.20 155000\n"

                def fake_exec(cmd, folder, name, *, timeout,
                              address_limit_bytes, _with_files=with_files):
                    if _with_files:
                        (Path(folder) / f"{name}.out").write_text(
                            partial_out, encoding="utf-8")
                        (Path(folder) / f"{name}.err").write_text(
                            partial_err, encoding="utf-8")
                        (Path(folder) / f"{name}.time").write_text(
                            partial_time, encoding="utf-8")
                    raise bench.witness_harness.HarnessInterrupted(
                        int(signal.SIGTERM))

                with tempfile.TemporaryDirectory() as temporary:
                    out = Path(temporary) / f"sigterm-{with_files}.json"
                    code, fake_mem, fake_build = self._run_simulated_diagnostic(
                        fake_exec, out)
                    self.assertEqual(code, 128 + int(signal.SIGTERM))
                    report = json.loads(out.read_text())
                    self.assertTrue(report["partial"])
                    self.assertEqual(report["interrupted_signal"],
                                     int(signal.SIGTERM))
                    block = report["prototype_block"]
                    self.assertFalse(block["completed"])
                    self.assertEqual(block["failure_kind"], "signal")
                    self.assertEqual(block["status"], "signal")
                    self.assertEqual(block["interrupted_signal"],
                                     int(signal.SIGTERM))
                    self.assertEqual(block["failure_evidence"]["signal"],
                                     int(signal.SIGTERM))
                    self.assertEqual(block["preflight"], fake_mem)
                    self.assertEqual(block["build_preflight"], fake_build)
                    self.assertEqual(block["hard_guard"]["allocated_vector_bytes"],
                                     201_621_600)
                    if with_files:
                        self.assertTrue(block["stdout"]["present"])
                        self.assertEqual(block["stdout"]["text"], partial_out)
                        self.assertEqual(block["stdout"]["sha256"],
                                         bench.sha256_text(partial_out))
                        self.assertTrue(block["stderr"]["present"])
                        self.assertEqual(block["stderr"]["text"], partial_err)
                        self.assertEqual(block["stderr"]["sha256"],
                                         bench.sha256_text(partial_err))
                        self.assertEqual(block["cost"]["wall_s"], 42.5)
                        self.assertEqual(block["cost"]["peak_rss_kib"], 155000)
                        self.assertTrue(block["cost"]["partial_from_time_file"])
                    else:
                        self.assertFalse(block["stdout"]["present"])
                        self.assertIsNone(block["stdout"]["text"])
                        self.assertIsNone(block["stdout"]["sha256"])
                        self.assertFalse(block["stderr"]["present"])
                        self.assertIsNone(block["stderr"]["text"])
                        self.assertIsNone(block["stderr"]["sha256"])
                        self.assertIsNone(block["failure_evidence"]["cost"])


class ImportedModulesAndGitProvenance(unittest.TestCase):
    EXPECTED_IMPORTS = (
        "perf/phase5/scale/bench_scale.py",
        "perf/phase5/scale/scale_preflight.py",
        "perf/phase5/scale/gen_scale.py",
        "plane/validation/bending.py",
        "perf/phase5/bench.py",
        "perf/phase5/pcg/bench_pcg.py",
    )

    def test_expected_import_inventory_and_non_at2_files_match(self):
        self.assertEqual(
            tuple(bench.IMPORTED_MODULE_EXPECTED_SHA256.keys()),
            self.EXPECTED_IMPORTS)
        self.assertEqual(
            tuple(bench.IMPORTED_MODULE_PATHS.keys()),
            self.EXPECTED_IMPORTS)
        for rel in self.EXPECTED_IMPORTS[:4]:
            path = bench.IMPORTED_MODULE_PATHS[rel]
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(
                bench.sha256_file(path),
                bench.IMPORTED_MODULE_EXPECTED_SHA256[rel],
                rel)
        at2_imports = (
            "perf/phase5/bench.py",
            "perf/phase5/pcg/bench_pcg.py",
        )
        actual = {
            rel: bench.sha256_file(bench.IMPORTED_MODULE_PATHS[rel])
            for rel in at2_imports
        }
        mismatched = [
            rel for rel in at2_imports
            if actual[rel] != bench.IMPORTED_MODULE_EXPECTED_SHA256[rel]
        ]
        recorded = bench.verify_imported_modules(strict=False)
        if not mismatched:
            # Pinned archive 1e12c83: the AT2 variants are absent.
            self.assertTrue(recorded["all_pinned_match"])
            self.assertEqual(recorded["mismatched"], [])
            self.assertTrue(
                bench.verify_imported_modules(strict=True)["all_pinned_match"])
            return
        # AT2 worktree: standard provenance records both imports without
        # blocking, while the real diagnostic path refuses them explicitly.
        self.assertFalse(recorded["all_pinned_match"])
        self.assertEqual(set(recorded["mismatched"]), set(mismatched))
        for rel in mismatched:
            self.assertFalse(recorded["matches_pinned"][rel])
            self.assertEqual(recorded["sha256"][rel], actual[rel])
        for rel in mismatched:
            expected = dict(bench.IMPORTED_MODULE_EXPECTED_SHA256)
            for other in mismatched:
                if other != rel:
                    expected[other] = actual[other]
            with self.assertRaises(bench.ImportedModuleError) as caught:
                bench.verify_imported_modules(
                    expected_shas=expected, strict=True)
            self.assertIn(rel, str(caught.exception))
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "at2-diagnostic-refused.json"
            captured = io.StringIO()
            with mock.patch.object(
                    bench, "run_precision_case",
                    side_effect=AssertionError("no calculation")) as calc, \
                 mock.patch.object(
                    bench.witness_harness, "execute_guarded",
                    side_effect=AssertionError("no child")) as child, \
                 mock.patch.object(sys, "stderr", captured), \
                 mock.patch.object(
                    sys, "argv",
                    ["bench_precision.py", "--diagnostic-1024",
                     "--out", str(out)]):
                code = bench.main()
            self.assertEqual(code, 2)
            message = captured.getvalue()
            self.assertIn(
                f"imported module {mismatched[0]} SHA-256 mismatch", message)
            self.assertIn("refusing mutated import", message)
            self.assertFalse(out.exists())
            calc.assert_not_called()
            child.assert_not_called()

    def test_mutation_of_each_import_refused_in_diagnostic_and_recorded_in_standard(self):
        class FakeLock:
            def __init__(self, path=None):
                self.path = path
            def __enter__(self):
                return self
            def __exit__(self, *exc_info):
                return False

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_paths = {}
            base_shas = {}
            for index, rel in enumerate(self.EXPECTED_IMPORTS):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                content = f"# clean fixture {index} {rel}\n".encode("utf-8")
                target.write_bytes(content)
                base_paths[rel] = target
                base_shas[rel] = bench.sha256_file(target)

            # Clean set passes strict verification.
            clean = bench.verify_imported_modules(
                module_paths=base_paths, expected_shas=base_shas, strict=True)
            self.assertTrue(clean["all_pinned_match"])
            self.assertEqual(clean["mismatched"], [])
            self.assertEqual(clean["sha256"], base_shas)

            for mutated_rel in self.EXPECTED_IMPORTS:
                with self.subTest(mutated=mutated_rel):
                    original = base_paths[mutated_rel].read_bytes()
                    mutated_bytes = original + b"# silent mutation\n"
                    base_paths[mutated_rel].write_bytes(mutated_bytes)
                    mutated_sha = bench.sha256_file(base_paths[mutated_rel])
                    try:
                        # Strict mode refuses the mutation.
                        with self.assertRaises(bench.ImportedModuleError) as caught:
                            bench.verify_imported_modules(
                                module_paths=base_paths,
                                expected_shas=base_shas, strict=True)
                        self.assertIn(mutated_rel, str(caught.exception))

                        # Non-strict mode (standard/historical compare) records
                        # real SHA and mismatch without blocking.
                        recorded = bench.verify_imported_modules(
                            module_paths=base_paths,
                            expected_shas=base_shas, strict=False)
                        self.assertFalse(recorded["all_pinned_match"])
                        self.assertEqual(recorded["mismatched"], [mutated_rel])
                        self.assertFalse(recorded["matches_pinned"][mutated_rel])
                        self.assertEqual(recorded["sha256"][mutated_rel],
                                         mutated_sha)
                        self.assertEqual(
                            recorded["expected_sha256"][mutated_rel],
                            base_shas[mutated_rel])

                        # Under lock in run_precision_case(1024, "pair"),
                        # mutation is refused before preflight or child launch.
                        with mock.patch.object(
                                bench, "IMPORTED_MODULE_PATHS", base_paths), \
                             mock.patch.object(
                                bench, "IMPORTED_MODULE_EXPECTED_SHA256",
                                base_shas), \
                             mock.patch.object(
                                bench.preflight, "HeavyLock", FakeLock), \
                             mock.patch.object(
                                bench, "verify_artifacts", return_value={}), \
                             mock.patch.object(
                                bench.preflight, "preflight_memory",
                                side_effect=AssertionError("no preflight")) as mem, \
                             mock.patch.object(
                                bench.witness_harness, "execute_guarded",
                                side_effect=AssertionError("no child")) as child:
                            with self.assertRaises(bench.ImportedModuleError):
                                bench.run_precision_case(1024, "pair")
                            mem.assert_not_called()
                            child.assert_not_called()

                        # CLI --diagnostic-1024 refuses with exit code 2 and
                        # removes the empty output file.
                        out = root / f"diag-{mutated_rel.replace('/', '_')}.json"
                        with mock.patch.object(
                                bench, "IMPORTED_MODULE_PATHS", base_paths), \
                             mock.patch.object(
                                bench, "IMPORTED_MODULE_EXPECTED_SHA256",
                                base_shas), \
                             mock.patch.object(
                                bench, "verify_artifacts",
                                return_value={
                                    "pcg_source_sha256": bench.PCG_SOURCE_SHA256,
                                    "generated_source_sha256":
                                        bench.PRECISION_GENERATED_SOURCE_SHA256,
                                    "generated_source_regenerated_match": True,
                                    "precision_binary_sha256":
                                        bench.PRECISION_BINARY_SHA256,
                                    "witness_generated_source_sha256":
                                        bench.WITNESS_SOURCE_SHA256,
                                    "witness_generated_source_regenerated_match": True,
                                    "witness_binary_sha256": bench.WITNESS_SHA256,
                                }), \
                             mock.patch.object(
                                bench, "run_precision_case",
                                side_effect=AssertionError("no calc")) as calc, \
                             mock.patch.object(
                                sys, "argv",
                                ["bench_precision.py", "--diagnostic-1024",
                                 "--out", str(out)]):
                            code = bench.main()
                        self.assertEqual(code, 2)
                        self.assertFalse(out.exists())
                        calc.assert_not_called()
                    finally:
                        base_paths[mutated_rel].write_bytes(original)

    def test_git_dirty_state_and_nested_archive_null(self):
        with tempfile.TemporaryDirectory() as temporary:
            outer = Path(temporary) / "outer"
            outer.mkdir()
            env = dict(os.environ)
            env.update({
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test",
            })
            subprocess.run(["git", "init", "-q", str(outer)], check=True,
                           capture_output=True, env=env)
            (outer / "file.txt").write_text("clean\n")
            subprocess.run(["git", "-C", str(outer), "add", "file.txt"],
                           check=True, capture_output=True, env=env)
            subprocess.run(["git", "-C", str(outer), "commit", "-qm", "init"],
                           check=True, capture_output=True, env=env)
            expected_head = subprocess.run(
                ["git", "-C", str(outer), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True, env=env).stdout.strip()

            # Clean real worktree.
            clean_state = bench.git_worktree_state(outer)
            self.assertTrue(clean_state["is_git_worktree"])
            self.assertEqual(clean_state["git_head"], expected_head)
            self.assertIs(clean_state["git_dirty"], False)
            self.assertEqual(clean_state["git_modified_files"], [])
            self.assertIs(clean_state["git_modified_truncated"], False)

            # Dirty real worktree.
            (outer / "file.txt").write_text("modified\n")
            dirty_state = bench.git_worktree_state(outer)
            self.assertTrue(dirty_state["is_git_worktree"])
            self.assertEqual(dirty_state["git_head"], expected_head)
            self.assertIs(dirty_state["git_dirty"], True)
            self.assertTrue(any("file.txt" in entry
                                for entry in dirty_state["git_modified_files"]))

            # Nested archive inside the dirty worktree must yield null, not
            # inherit outer HEAD or outer dirty state.
            nested = outer / "archive"
            nested.mkdir()
            nested_state = bench.git_worktree_state(nested)
            self.assertFalse(nested_state["is_git_worktree"])
            self.assertIsNone(nested_state["git_head"])
            self.assertIsNone(nested_state["git_dirty"])
            self.assertIsNone(nested_state["git_modified_files"])
            self.assertIsNone(nested_state["git_modified_truncated"])

            # Plain directory outside git also yields null.
            plain = Path(temporary) / "plain"
            plain.mkdir()
            plain_state = bench.git_worktree_state(plain)
            self.assertFalse(plain_state["is_git_worktree"])
            self.assertIsNone(plain_state["git_head"])
            self.assertIsNone(plain_state["git_dirty"])
            self.assertIsNone(plain_state["git_modified_files"])
            self.assertIsNone(plain_state["git_modified_truncated"])

            # Provenance propagates git_dirty=None for nested archive and
            # git_dirty=True for dirty real worktree.
            artifacts = {
                "pcg_source_sha256": bench.PCG_SOURCE_SHA256,
                "generated_source_sha256": bench.PRECISION_GENERATED_SOURCE_SHA256,
                "generated_source_regenerated_match": True,
                "precision_binary_sha256": bench.PRECISION_BINARY_SHA256,
                "witness_generated_source_sha256": bench.WITNESS_SOURCE_SHA256,
                "witness_generated_source_regenerated_match": True,
                "witness_binary_sha256": bench.WITNESS_SHA256,
            }
            with mock.patch.object(bench, "REPOSITORY", nested), \
                 mock.patch.object(bench, "verify_artifacts",
                                   return_value=artifacts):
                prov_nested = bench.provenance(strict_imports=False)
            self.assertFalse(prov_nested["is_git_worktree"])
            self.assertIsNone(prov_nested["git_head"])
            self.assertIsNone(prov_nested["git_dirty"])
            self.assertIsNone(prov_nested["git_modified_files"])

            with mock.patch.object(bench, "REPOSITORY", outer), \
                 mock.patch.object(bench, "verify_artifacts",
                                   return_value=artifacts):
                prov_dirty = bench.provenance(strict_imports=False)
            self.assertTrue(prov_dirty["is_git_worktree"])
            self.assertEqual(prov_dirty["git_head"], expected_head)
            self.assertIs(prov_dirty["git_dirty"], True)
            self.assertTrue(any("file.txt" in entry
                                for entry in prov_dirty["git_modified_files"]))


if __name__ == "__main__":
    unittest.main()
