#!/usr/bin/env python3
"""Reproducible checks for the isolated scale PCG stencil Blood path.

    flock /tmp/catory-heavy.lock make -C perf/phase5/scale scale
    python3 -m unittest discover -s perf/phase5/scale -v

All heavy loads and the build preflight hold /tmp/catory-heavy.lock and use
the path-specific memory preflight; no computation above ny=768 is launched.
"""

import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE5 / "pcg"))
import bench_scale  # noqa: E402
import scale_preflight as preflight  # noqa: E402
import gen_scale  # noqa: E402

SCALE = HERE / "build" / "scale"
PCG = PHASE5 / "pcg" / "build" / "pcg"


def run_raw(argv, *, limit=256 * 1024 * 1024, timeout=15):
    import resource

    def set_limit():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return subprocess.run(
        [str(SCALE), *argv], capture_output=True, text=True, timeout=timeout,
        env=bench_scale.clean_environment(), preexec_fn=set_limit,
    )


def check_refused(test, done, code, message_part=None):
    test.assertEqual(done.returncode, code, done.stderr[:300])
    test.assertEqual(done.stdout, "")
    test.assertTrue(done.stderr.strip())
    test.assertNotIn("blood trap", done.stderr)
    test.assertNotIn("backtrace", done.stderr)
    if message_part:
        test.assertIn(message_part, done.stderr)


def high_precision_true_residual(mesh, u):
    """Independent T3 physical residual in Decimal (60 digits, no f64 sums)."""
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 60
        D = Decimal
        height = D(1)
        thickness = D("0.01")
        young = D("210e9")
        poisson = D("0.3")
        sigma_max = D("100e6")
        curvature = sigma_max / (young * height / D(2))
        c = young / (D(1) - poisson * poisson)
        shear = young / (D(2) * (D(1) + poisson))
        nodes = [(D.from_float(x), D.from_float(y)) for x, y in mesh.nodes]
        disp = [D.from_float(value) for value in u]
        internal = [D(0)] * len(disp)
        for tri in mesh.elements:
            (x1, y1), (x2, y2), (x3, y3) = (nodes[n] for n in tri)
            det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = det / D(2)
            grad = (
                ((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det),
            )
            ux = [disp[2 * n] for n in tri]
            uy = [disp[2 * n + 1] for n in tri]
            exx = sum(g[0] * v for g, v in zip(grad, ux))
            eyy = sum(g[1] * v for g, v in zip(grad, uy))
            gxy = sum(g[1] * a + g[0] * b for g, a, b in zip(grad, ux, uy))
            sxx = c * (exx + poisson * eyy)
            syy = c * (eyy + poisson * exx)
            sxy = shear * gxy
            for g, n in zip(grad, tri):
                internal[2 * n] += thickness * area * (g[0] * sxx + g[1] * sxy)
                internal[2 * n + 1] += thickness * area * (g[1] * syy + g[0] * sxy)
        force = [D(0)] * len(disp)
        for i, normal in ((0, D(-1)), (mesh.nx, D(1))):
            for j in range(mesh.ny):
                a = mesh.node(i, j)
                b = mesh.node(i, j + 1)
                ya = nodes[a][1]
                yb = nodes[b][1]
                factor = normal * thickness * young * curvature * (yb - ya) / D(6)
                force[2 * a] += factor * (D(2) * ya + yb)
                force[2 * b] += factor * (ya + D(2) * yb)
        middle = mesh.node(0, mesh.ny // 2)
        top = mesh.node(0, mesh.ny)
        fixed = {2 * middle, 2 * middle + 1, 2 * top}
        num = sum((internal[d] - force[d]) ** 2
                  for d in range(len(disp)) if d not in fixed)
        den = sum(force[d] ** 2
                  for d in range(len(disp)) if d not in fixed)
        return float((num / den).sqrt())


class BuildAndProvenance(unittest.TestCase):
    def test_binary_and_exact_pcg_source(self):
        self.assertTrue(SCALE.is_file(), "build with make -C perf/phase5/scale scale")
        self.assertEqual(bench_scale.sha256_file(gen_scale.PCG_MAIN),
                         gen_scale.PCG_MAIN_SHA256)
        generated = gen_scale.generate()
        self.assertEqual(bench_scale.sha256_file(bench_scale.GENERATED_SOURCE),
                         bench_scale.sha256_text(generated.decode()))
        prov = bench_scale.provenance()
        self.assertTrue(prov["pcg_source_unchanged"])
        self.assertEqual(prov["scale_binary_sha256"],
                         bench_scale.sha256_file(SCALE))
        # Generated source really differs only in controlled prefix/tail edits.
        self.assertIn("const MAX_NY: u64 = 768", generated.decode())
        self.assertIn("const MAX_DOFS: u64 = 2400000", generated.decode())
        self.assertIn("PCG_TARGET: f64 = 5e-11", generated.decode())
        self.assertIn("PCG_ACCEPT: f64 = 1e-10", generated.decode())
        self.assertIn("const MAX_PASSES: u64 = 16", generated.decode())
        self.assertIn("const MAX_STAGNANT_PASSES: u64 = 2", generated.decode())
        self.assertIn("PCG stagnated after", generated.decode())
        self.assertIn("apply_triangle_difference", generated.decode())

    def test_generator_refuses_mutated_pcg_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "main.blood"
            mutated.write_bytes(gen_scale.PCG_MAIN.read_bytes() + b"\n// mutation\n")
            with self.assertRaises(ValueError):
                gen_scale.generate(mutated, gen_scale.TAIL)
        self.assertEqual(bench_scale.sha256_file(gen_scale.PCG_MAIN),
                         gen_scale.PCG_MAIN_SHA256)


class ScaleBehaviour(unittest.TestCase):
    def test_small_meshes_match_sequential_pcg_stencil(self):
        worst_witness = 0.0
        worst_energy = 0.0
        for ny in (2, 4, 8, 16):
            with self.subTest(ny=ny):
                scale_run, pcg_run = bench_scale.run_scale_case(ny, "stencil"), \
                    bench_scale.run_pcg_reference(ny)
                comparison = bench_scale.compare_with_pcg(scale_run, pcg_run)
                self.assertTrue(scale_run["validation"]["passed"],
                                scale_run["validation"]["failures"])
                self.assertTrue(comparison["passed"], comparison["failures"])
                worst_witness = max(worst_witness,
                                    comparison["witness_worst_relative_gap"])
                worst_energy = max(
                    worst_energy,
                    comparison["energy_work_gaps"]["strain_energy_relative_gap"],
                )
                self.assertLessEqual(scale_run["parsed"]["true_relative_residual"],
                                     bench_scale.PCG_ACCEPT)
        print(f"\nworst small-mesh witness gap={worst_witness:.3e} "
              f"energy gap={worst_energy:.3e}")

    def test_high_precision_oracle_matches_reported_true_residual(self):
        bending = bench_scale.bending
        for ny in (8, 16):
            with self.subTest(ny=ny):
                scale_run = bench_scale.run_scale_case(ny, "stencil")
                pcg_run = bench_scale.run_pcg_reference(ny)
                mesh = bending.Mesh(ny)
                oracle = high_precision_true_residual(mesh, pcg_run["u"])
                reported = scale_run["parsed"]["true_relative_residual"]
                self.assertLessEqual(abs(reported - oracle), 1e-12)
                self.assertLessEqual(
                    abs(oracle - pcg_run["evaluation"]["true_relative_residual"]),
                    1e-12)
                self.assertLessEqual(reported, bench_scale.PCG_ACCEPT)
                self.assertLessEqual(oracle, bench_scale.PCG_ACCEPT)
                print(f"\nny={ny} scale true={reported:.3e} "
                      f"decimal oracle={oracle:.3e}")

    def test_witness_mode_core_also_valid(self):
        run = bench_scale.run_scale_case(8, "witness")
        self.assertTrue(run["validation"]["passed"], run["validation"]["failures"])
        self.assertEqual(run["parsed"]["header"]["mode"], "witness")

    def test_ny128_matches_pcg_exact_and_is_deterministic(self):
        report = bench_scale.measure_compare(128, repeats=2)
        self.assertTrue(report["passed"], report["failures"])
        self.assertTrue(report["comparison"]["passed"])
        self.assertTrue(report["determinism_stdout_sha_equal"])
        self.assertTrue(
            report["comparison"]["residual_gaps"]["iterations_equal"])
        self.assertLessEqual(report["comparison"]["witness_worst_relative_gap"],
                             1e-10)
        self.assertLessEqual(
            report["comparison"]["energy_work_gaps"]["strain_energy_relative_gap"],
            1e-10)
        print(f"\nny128 scale iterations={report['scale']['parsed_last']['iterations']} "
              f"RSS={report['scale']['samples'][0]['peak_rss_MiB']} MiB "
              f"wall={report['scale']['samples'][0]['wall_s']} s")

    def test_dry_ny1582_budget_under_small_guard(self):
        report = bench_scale.measure_dry(1582)
        self.assertTrue(report["passed"], report["failures"])
        dry = report["parsed_dry_output"]
        self.assertTrue(dry["dry_only"])
        self.assertEqual(dry["dofs"], 10_020_390)
        self.assertEqual(dry["nodes"], 5_010_195)
        self.assertEqual(dry["elements"], 10_010_896)
        self.assertEqual(dry["vector_bytes"], 5 * 8 * 10_020_390)
        self.assertEqual(dry["required_bytes"],
                         2 * (preflight.BASE_BYTES + dry["vector_bytes"])
                         + preflight.RESERVE_BYTES)
        self.assertLess(report["hard_guard"]["address_space_limit_bytes"],
                        dry["vector_bytes"])
        self.assertTrue(report["checks"]["projected_required_fits_current_available"])

    def test_compact_output_bounded_no_nodal_table(self):
        run = bench_scale.run_scale_case(8, "stencil")
        out = Path(run["cost"]["stdout_path"])
        # File was in a temporary directory; re-run through a bounded direct check.
        with preflight.HeavyLock():
            preflight.preflight_memory(8, allocated=True)
            done = run_raw(["stencil", "8", "1000000"])
        self.assertEqual(done.returncode, 0)
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 10)
        self.assertLess(len(done.stdout.encode()), 4096)
        self.assertNotIn("# node id", done.stdout)
        stderr_lines = [l for l in done.stderr.splitlines() if l.strip()]
        timing_lines = [l for l in stderr_lines if l.startswith("timing ")]
        pass_lines = [l for l in stderr_lines if l.startswith("pass ")]
        self.assertEqual(len(timing_lines), 1)
        self.assertEqual(len(pass_lines), len(stderr_lines) - 1)
        self.assertGreaterEqual(len(pass_lines), 1)
        self.assertLessEqual(len(pass_lines), 16)
        self.assertIn("status=accept", pass_lines[-1])
        self.assertIn("timing mode=stencil", timing_lines[0])
        parsed = bench_scale.parse_scale_timing(
            done.stderr, "stencil", 8, bench_scale.preflight.counts(8), 173)
        self.assertEqual(len(parsed["passes"]), len(pass_lines))
        self.assertEqual(parsed["passes"][-1]["status"], "accept")


class Refusals(unittest.TestCase):
    def test_invalid_arguments_and_nonconvergence(self):
        bad = [
            [], ["bogus", "2", "10"], ["stencil", "3", "10"],
            ["stencil", "0", "10"], ["stencil", "770", "10"],
            ["stencil", "18446744073709551615", "10"],
            ["stencil", "2", "0"], ["stencil", "2", "1000001"],
            ["stencil", "2", "18446744073709551615"], ["stencil", "2", "-1"],
            ["stencil", "2", "abc"], ["stencil", "2"],
            ["dry"], ["dry", "0"], ["dry", "3"], ["dry", "4098"],
            ["dry", "abc"], ["dry", "18446744073709551615"],
        ]
        with preflight.HeavyLock():
            preflight.preflight_memory(2, allocated=False)
            for argv in bad:
                with self.subTest(argv=argv):
                    done = run_raw(argv)
                    check_refused(self, done, 2)
            done = run_raw(["dry", "1582"])
            self.assertEqual(done.returncode, 0)
            self.assertIn("dry_only true", done.stdout)
            self.assertNotIn("blood trap", done.stderr)
            for mode in ("witness", "stencil"):
                done = run_raw([mode, "8", "1"])
                check_refused(self, done, 1, "did not converge")
                done = run_raw([mode, "16", "350"])
                check_refused(self, done, 1, "did not converge after 350 iterations")
                self.assertIn("true relative residual", done.stderr)


    def test_pass_trace_parser_rejects_malformed_or_non_accepting_trace(self):
        counts = bench_scale.preflight.counts(8)
        good_pass = ("pass index=1 iterations=173 total_iterations=173 "
                     "reported_relative_residual=3.7e-11 "
                     "true_relative_residual=3.7e-11 "
                     "best_true_relative_residual=3.7e-11 status=accept")
        timing = ("timing mode=stencil ny=8 nodes=153 elements=256 dofs=306 "
                  "free=303 iterations=173 "
                  "reported_relative_residual=3.7e-11 "
                  "true_relative_residual=3.7e-11 setup_ns=0 assembly_ns=0 "
                  "solve_ns=0 residual_ns=0 write_ns=0 total_ns=0")
        for text in (
            timing + "\n",
            good_pass + "\n",
            good_pass.replace("status=accept", "status=restart") + "\n" + timing + "\n",
            good_pass.replace("iterations=173", "iterations=172") + "\n" + timing + "\n",
            good_pass.replace("best_true_relative_residual=3.7e-11",
                              "best_true_relative_residual=9.0e-11") + "\n" + timing + "\n",
            good_pass + "\n" + timing + "\nextra\n",
        ):
            with self.subTest(text=text[:40]):
                with self.assertRaises(bench_scale.ScaleError):
                    bench_scale.parse_scale_timing(text, "stencil", 8, counts, 173)


class PreflightAndGuards(unittest.TestCase):
    def test_all_ancestor_cgroup_margins_and_swap_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "cgroup.controllers").write_text("memory\n")
            child = root / "a" / "b"
            child.mkdir(parents=True)
            # Chain in preflight is [b, a, root]; root is mount root level 2.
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
                cgroup_root=root,
            )
            cg = result["cgroup"]
            self.assertTrue(result["swap_excluded"])
            self.assertTrue(cg["cgroup_v2_verified"])
            self.assertEqual(len(cg["levels"]), 3)
            self.assertEqual(cg["effective_headroom_bytes"], 11_000_000_000)
            self.assertEqual(cg["limiting_constraint"]["field"], "memory.high")
            self.assertEqual(cg["limiting_constraint"]["level"], 2)
            # Tight ancestor limit refuses; swap is never added to the margin.
            (root / "memory.high").write_text("1500000000")
            (root / "memory.max").write_text("1500000000")
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=meminfo, proc_cgroup_text="0::/a/b\n",
                    cgroup_root=root,
                )
            # Partial interface at one ancestor refuses.
            (root / "a" / "memory.high").unlink()
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=meminfo, proc_cgroup_text="0::/a/b\n",
                    cgroup_root=root,
                )
            # Host MemAvailable below required refuses too.
            low = "MemTotal:       33554432 kB\nMemAvailable:   1024 kB\n"
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=low, proc_cgroup_text="0::/a/b\n",
                    cgroup_root=root,
                )
            # Missing cgroup mount marker refuses.
            (root / "cgroup.controllers").unlink()
            with self.assertRaises(preflight.PreflightError):
                preflight.preflight_memory(
                    2, meminfo_text=meminfo, proc_cgroup_text="0::/a/b\n",
                    cgroup_root=root,
                )

    def test_budget_model_caps_and_allocations(self):
        counts = preflight.counts(1582)
        self.assertEqual(counts["dofs"], 10_020_390)
        budget = preflight.allocation_budget(1582)
        self.assertEqual(budget["vectors"], 5)
        self.assertEqual(budget["vector_bytes"], 400_815_600)
        self.assertEqual(budget["required_bytes"], 1_942_481_888)
        self.assertEqual(budget["required_bytes"],
                         2 * (preflight.BASE_BYTES + budget["vector_bytes"])
                         + preflight.RESERVE_BYTES)
        self.assertEqual(preflight.check_compute_allowed(768)["dofs"], 2_363_906)
        self.assertEqual(preflight.check_compute_allowed(512)["dofs"], 1_051_650)
        with self.assertRaises(preflight.PreflightError):
            preflight.check_compute_allowed(770)
        with self.assertRaises(preflight.PreflightError):
            preflight.counts(3)
        with self.assertRaises(preflight.PreflightError):
            preflight.preflight_memory(770, allocated=True)
        with self.assertRaises(preflight.PreflightError):
            preflight.preflight_memory(4098, allocated=False)
        self.assertLess(
            bench_scale.hard_address_limit(1582, allocated=False),
            budget["vector_bytes"],
        )
        self.assertGreater(
            bench_scale.hard_address_limit(256, allocated=True),
            preflight.allocation_budget(256)["vector_bytes"],
        )
        self.assertGreater(
            bench_scale.hard_address_limit(512, allocated=True),
            preflight.allocation_budget(512)["vector_bytes"],
        )
        self.assertGreater(
            bench_scale.hard_address_limit(768, allocated=True),
            preflight.allocation_budget(768)["vector_bytes"],
        )

    def test_timeout_model_is_bounded_and_adapts_to_future_levels(self):
        low = bench_scale.case_timeout(2)
        t128 = bench_scale.case_timeout(128)
        t256 = bench_scale.case_timeout(256)
        t512 = bench_scale.case_timeout(512)
        t768 = bench_scale.case_timeout(768)
        t1024 = bench_scale.case_timeout(1024)
        t1582 = bench_scale.case_timeout(1582)
        self.assertEqual(low, bench_scale.TIMEOUT_BASE_S)
        self.assertGreaterEqual(t128, bench_scale.TIMEOUT_BASE_S)
        self.assertGreater(t256, t128)
        self.assertGreater(t512, t256)
        self.assertGreater(t768, t512)
        self.assertGreater(t1024, t768)
        self.assertGreater(t1582, t1024)
        self.assertLessEqual(t1582, bench_scale.TIMEOUT_MAX_S)
        self.assertGreater(t256, 10.0 * bench_scale.TIMEOUT_REFERENCE_SOLVE_S)
        expected = round(min(
            bench_scale.TIMEOUT_MAX_S,
            bench_scale.TIMEOUT_BASE_S + bench_scale.TIMEOUT_SAFETY_FACTOR
            * bench_scale.TIMEOUT_REFERENCE_SOLVE_S
            * (256 / bench_scale.TIMEOUT_REFERENCE_NY)
            * (263682 / bench_scale.TIMEOUT_REFERENCE_DOFS)), 3)
        self.assertEqual(t256, expected)

    def test_hard_address_guard_and_bounded_timeout(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            started = time.monotonic()
            with self.assertRaises(bench_scale.ScaleError):
                bench_scale.execute_guarded(
                    ["/bin/sleep", "5"], folder, "sleep", timeout=0.2,
                    address_limit_bytes=256 * 1024 * 1024,
                )
            self.assertLess(time.monotonic() - started, 3.0)
            # A deliberately tiny address space kills the compute binary.
            with preflight.HeavyLock():
                preflight.preflight_memory(4, allocated=False)
                with self.assertRaises(bench_scale.ScaleError):
                    bench_scale.execute_guarded(
                        [str(SCALE), "stencil", "4", "1000000"], folder, "tiny",
                        timeout=15, address_limit_bytes=1024 * 1024,
                    )

    def test_timeout_kills_and_reaps_descendant_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pidfile = folder / "grandchild.pid"
            script = folder / "spawn.sh"
            script.write_text(
                f"#!/bin/sh\nsleep 30 &\necho $! > {pidfile}\nwait\n")
            script.chmod(0o755)
            started = time.monotonic()
            with self.assertRaisesRegex(bench_scale.ScaleError, "timeout"):
                bench_scale.execute_guarded(
                    ["/bin/sh", str(script)], folder, "timeout-group",
                    timeout=0.5, address_limit_bytes=256 * 1024 * 1024,
                )
            self.assertLess(time.monotonic() - started, 3.0)
            pid = int(pidfile.read_text().strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_launch_window_signal_is_deferred_then_group_cleaned(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            script = folder / "probe.sh"
            script.write_text("#!/bin/sh\nexec sleep 30\n")
            script.chmod(0o755)
            real_popen = bench_scale.subprocess.Popen
            seen = []

            def intercept(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                seen.append(proc)
                os.kill(os.getpid(), signal.SIGTERM)
                return proc

            with mock.patch.object(bench_scale.subprocess, "Popen", side_effect=intercept):
                with self.assertRaises(bench_scale.HarnessInterrupted) as caught:
                    bench_scale.execute_guarded(
                        ["/bin/sh", str(script)], folder, "launch", timeout=10.0,
                        address_limit_bytes=256 * 1024 * 1024,
                    )
            self.assertEqual(caught.exception.signum, signal.SIGTERM)
            self.assertEqual(len(seen), 1)
            self.assertIsNotNone(seen[0].returncode)
            with self.assertRaises(ProcessLookupError):
                os.killpg(seen[0].pid, 0)

    def test_harness_sigint_sigterm_clean_group_before_unlock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            child_script = folder / "child.sh"
            child_script.write_text(
                "#!/bin/sh\necho $$ > \"$1\"\necho ready > \"$2\"\nexec sleep 30\n")
            child_script.chmod(0o755)
            harness = folder / "harness.py"
            harness.write_text(
                "import os, sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import bench_scale\n"
                "lock_path, out_dir, pid_file, ready_file, script = sys.argv[1:6]\n"
                "with bench_scale.preflight.HeavyLock(lock_path):\n"
                "    try:\n"
                "        bench_scale.execute_guarded(\n"
                "            ['/bin/sh', script, pid_file, ready_file],\n"
                "            out_dir, 'probe', timeout=30.0,\n"
                "            address_limit_bytes=256 * 1024 * 1024)\n"
                "    except bench_scale.HarnessInterrupted as error:\n"
                "        pid = int(Path(pid_file).read_text().strip())\n"
                "        alive = True\n"
                "        try:\n"
                "            os.kill(pid, 0)\n"
                "        except ProcessLookupError:\n"
                "            alive = False\n"
                "        print(f'interrupted={error.signum} child_alive={alive}')\n"
                "        sys.exit(3 if alive else 0)\n"
                "sys.exit(4)\n")
            for signum in (signal.SIGINT, signal.SIGTERM):
                with self.subTest(signal=signum):
                    case = folder / f"case-{int(signum)}"
                    case.mkdir()
                    lock_path = case / "heavy.lock"
                    pid_file = case / "child.pid"
                    ready_file = case / "ready"
                    proc = subprocess.Popen(
                        [sys.executable, "-I", str(harness), str(lock_path), str(case),
                         str(pid_file), str(ready_file), str(child_script)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    )
                    try:
                        deadline = time.monotonic() + 5.0
                        while not ready_file.exists() and time.monotonic() < deadline:
                            if proc.poll() is not None:
                                break
                            time.sleep(0.01)
                        if not ready_file.exists():
                            stdout, stderr = proc.communicate(timeout=2)
                            self.fail(f"harness did not reach ready: {stderr}")
                        proc.send_signal(signum)
                        stdout, stderr = proc.communicate(timeout=10)
                        self.assertEqual(proc.returncode, 0, stderr)
                        self.assertIn(
                            f"interrupted={int(signum)} child_alive=False", stdout)
                        pid = int(pid_file.read_text().strip())
                        with self.assertRaises(ProcessLookupError):
                            os.kill(pid, 0)
                        with open(lock_path, "a+b") as stream:
                            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.communicate()


    def test_signal_scenarios_repeat_with_private_lock_no_leak(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            child_script = folder / "child.sh"
            child_script.write_text(
                "#!/bin/sh\n"
                "echo $$ > \"$1\"\n"
                "sleep 30 &\n"
                "echo $! > \"$2\"\n"
                "echo ready > \"$3\"\n"
                "wait\n")
            child_script.chmod(0o755)
            harness = folder / "signal_harness.py"
            harness.write_text(
                "import os, signal, sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import bench_scale\n"
                "import scale_preflight as preflight\n"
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
                "timed_out = False\n"
                "signum = 0\n"
                "with preflight.HeavyLock(lock_path):\n"
                "    if mode == 'timeout':\n"
                "        real_terminate = bench_scale._terminate_process_group\n"
                "        def hooked_terminate(process, pgid):\n"
                "            os.kill(os.getpid(), signal.SIGINT)\n"
                "            os.kill(os.getpid(), signal.SIGHUP)\n"
                "            real_terminate(process, pgid)\n"
                "        bench_scale._terminate_process_group = hooked_terminate\n"
                "    elif mode == 'launch':\n"
                "        real_popen = bench_scale.subprocess.Popen\n"
                "        def hooked_popen(*args, **kwargs):\n"
                "            proc = real_popen(*args, **kwargs)\n"
                "            deadline = time.monotonic() + 5.0\n"
                "            while not Path(ready_file).exists() and time.monotonic() < deadline:\n"
                "                time.sleep(0.01)\n"
                "            os.kill(os.getpid(), signal.SIGTERM)\n"
                "            os.kill(os.getpid(), signal.SIGHUP)\n"
                "            return proc\n"
                "        bench_scale.subprocess.Popen = hooked_popen\n"
                "    try:\n"
                "        bench_scale.execute_guarded(\n"
                "            ['/bin/sh', script, pid_file, grand_file, ready_file],\n"
                "            out_dir, 'probe',\n"
                "            timeout=(0.25 if mode == 'timeout' else 30.0),\n"
                "            address_limit_bytes=256 * 1024 * 1024)\n"
                "    except bench_scale.HarnessInterrupted as error:\n"
                "        signum = error.signum\n"
                "    except bench_scale.ScaleError as error:\n"
                "        if mode != 'timeout' or 'timeout' not in str(error):\n"
                "            raise\n"
                "        timed_out = True\n"
                "    else:\n"
                "        raise SystemExit('execute_guarded did not raise')\n"
                "    child_pid = int(Path(pid_file).read_text().strip())\n"
                "    grand_pid = int(Path(grand_file).read_text().strip())\n"
                "    child_dead = wait_dead(child_pid)\n"
                "    grand_dead = wait_dead(grand_pid)\n"
                "    print(f'mode={mode} signum={signum} timeout={timed_out} '\n"
                "          f'child_alive={not child_dead} grandchild_alive={not grand_dead}')\n")
            scenarios = (
                ("sigint", "running", (signal.SIGINT,), {int(signal.SIGINT)}),
                ("sigterm", "running", (signal.SIGTERM,), {int(signal.SIGTERM)}),
                ("sighup", "running", (signal.SIGHUP,), {int(signal.SIGHUP)}),
                ("mixed-int-term", "running",
                 (signal.SIGINT, signal.SIGTERM), {int(signal.SIGINT)}),
                ("launch-mixed", "launch", (),
                 {int(signal.SIGTERM), int(signal.SIGHUP)}),
                ("timeout-cleanup-mixed", "timeout", (), {0}),
            )
            for name, mode, sent, allowed in scenarios:
                for repeat in range(3):
                    with self.subTest(scenario=name, repeat=repeat):
                        case = folder / f"{name}-{repeat}"
                        case.mkdir()
                        lock_path = case / "private.lock"
                        pid_file = case / "child.pid"
                        grand_file = case / "grandchild.pid"
                        ready_file = case / "ready"
                        proc = subprocess.Popen(
                            [sys.executable, "-I", str(harness), mode,
                             str(lock_path), str(case), str(pid_file),
                             str(grand_file), str(ready_file), str(child_script)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        )
                        try:
                            if mode == "running":
                                deadline = time.monotonic() + 5.0
                                while not ready_file.exists() and time.monotonic() < deadline:
                                    if proc.poll() is not None:
                                        break
                                    time.sleep(0.01)
                                if not ready_file.exists():
                                    stdout, stderr = proc.communicate(timeout=2)
                                    self.fail(f"harness did not reach ready: {stderr}")
                                for signum in sent:
                                    proc.send_signal(signum)
                            stdout, stderr = proc.communicate(timeout=10)
                            self.assertEqual(proc.returncode, 0, stderr)
                            self.assertIn(f"mode={mode}", stdout)
                            self.assertIn("child_alive=False", stdout)
                            self.assertIn("grandchild_alive=False", stdout)
                            self.assertIn(
                                f"timeout={mode == 'timeout'}", stdout)
                            observed = int(stdout.split("signum=", 1)[1].split()[0])
                            self.assertIn(observed, allowed, stdout)
                            with open(lock_path, "a+b") as stream:
                                fcntl.flock(
                                    stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                                proc.communicate()

    def test_stagnated_diagnostic_preserved_when_stderr_long(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            script = folder / "stagnate.sh"
            script.write_text(
                "#!/bin/sh\n"
                "i=1\n"
                "while [ \"$i\" -le 16 ]; do\n"
                "  echo \"pass index=$i iterations=100 "
                "total_iterations=$((i * 100)) "
                "reported_relative_residual=1.0 true_relative_residual=1.0 "
                "best_true_relative_residual=1.0 status=restart\" >&2\n"
                "  i=$((i + 1))\n"
                "done\n"
                "echo 'p5scale: PCG stagnated after 16 passes (1600 iterations): "
                "true relative residual 1.0, best 1.0' >&2\n"
                "exit 1\n")
            script.chmod(0o755)
            with self.assertRaises(bench_scale.ScaleError) as caught:
                bench_scale.execute_guarded(
                    ["/bin/sh", str(script)], folder, "stagnate",
                    timeout=10.0, address_limit_bytes=256 * 1024 * 1024,
                )
            message = str(caught.exception)
            self.assertIn("PCG stagnated after 16 passes", message)
            self.assertIn("best 1.0", message)
            self.assertLessEqual(len(message), 2100)


    def test_stagnated_nine_pass_diagnostic_preserved_near_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            final = ("p5scale: PCG stagnated after 9 passes (900 iterations): "
                     "true relative residual 1.0, best 1.0\n")
            base_lines = [
                f"pass index={i} iterations=100 total_iterations={i * 100} "
                "reported_relative_residual=1.0 true_relative_residual=1.0 "
                "best_true_relative_residual=1.0 status=restart\n"
                for i in range(1, 10)
            ]
            target = 2040
            extra = target - sum(len(line) for line in base_lines) - len(final)
            self.assertGreater(extra, 0)
            per_line, remainder = divmod(extra, len(base_lines))
            lines = []
            for index, line in enumerate(base_lines):
                pad = per_line + (1 if index < remainder else 0)
                lines.append(line.replace(
                    "reported_relative_residual=1.0",
                    "reported_relative_residual=1." + "0" * (1 + pad)))
            stderr_data = ("".join(lines) + final).encode()
            self.assertEqual(len(stderr_data), target)
            self.assertGreater(len(stderr_data), 2000)
            self.assertLess(len(stderr_data), 2100)
            data_file = folder / "nine.err"
            data_file.write_bytes(stderr_data)
            script = folder / "stagnate9.sh"
            script.write_text(
                f'#!/bin/sh\ncat "{data_file}" >&2\nexit 1\n')
            script.chmod(0o755)
            with self.assertRaises(bench_scale.ScaleError) as caught:
                bench_scale.execute_guarded(
                    ["/bin/sh", str(script)], folder, "stagnate9",
                    timeout=10.0, address_limit_bytes=256 * 1024 * 1024,
                )
            message = str(caught.exception)
            self.assertIn("PCG stagnated after 9 passes", message)
            self.assertIn("best 1.0", message)
            self.assertLessEqual(len(message), 2100)
            snippet = bench_scale.read_bounded_diagnostic(data_file, 2000)
            self.assertLessEqual(len(snippet.encode()), 2000)
            self.assertIn("pass index=1", snippet)
            self.assertIn("PCG stagnated after 9 passes", snippet)
            self.assertIn("best 1.0", snippet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
