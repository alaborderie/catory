#!/usr/bin/env python3
"""Tests of the phase 5 profiling harness itself.

    flock /tmp/catory-heavy.lock make -C plane plane
    python3 -m unittest discover -s perf/phase5 -v
"""

import contextlib
import fcntl
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402
import campaign_fixture  # noqa: E402

PLANE = REPOSITORY / "plane" / "build" / "plane"
GIB = 1024 ** 3


def meminfo(total=32 * GIB, available=16 * GIB):
    return (
        f"MemTotal:        {total // 1024} kB\n"
        f"MemFree:         {GIB // 1024} kB\n"
        f"MemAvailable:    {available // 1024} kB\n"
    )


def write_cgroup_path(root, names, values):
    """Simpler explicit fake tree: names from root to leaf, values leaf first."""
    root = Path(root)
    (root / "cgroup.controllers").write_text("cpu memory\n")
    path = root / names
    path.mkdir(parents=True, exist_ok=True)
    # values is a list of dicts for each level from leaf to root.
    current = path
    root_resolved = root.resolve()
    for entry in values:
        for name, value in entry.items():
            (current / name).write_text(f"{value}\n")
        if current == root_resolved:
            break
        current = current.parent
    return "/" + names


class MemoryParsing(unittest.TestCase):
    def test_meminfo_parses_bytes_and_refuses_missing_or_invalid(self):
        total, available = bench.parse_meminfo(meminfo(8 * GIB, 3 * GIB))
        self.assertEqual((total, available), (8 * GIB, 3 * GIB))
        bad = (
            "MemTotal: 1024 kB\nMemFree: 512 kB\n",
            meminfo(total=2 * GIB, available=3 * GIB),
            "MemTotal: 1024 MB\nMemAvailable: 512 kB\n",
            "MemTotal: x kB\nMemAvailable: 512 kB\n",
            "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        )
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(bench.PreflightError):
                    bench.parse_meminfo(text)

    def test_proc_cgroup_requires_exactly_one_unified_entry(self):
        self.assertEqual(bench.parse_proc_cgroup("0::/a/b\n"), "/a/b")
        self.assertEqual(bench.parse_proc_cgroup("0::/\n"), "/")
        for text in ("", "1:memory:/a\n", "0::/a\n0::/b\n", "0::a/b\n",
                     "0::/a/../b\n"):
            with self.subTest(text=text):
                with self.assertRaises(bench.PreflightError):
                    bench.parse_proc_cgroup(text)

    def test_all_ancestors_high_and_max_subsume_current_without_swap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = write_cgroup_path(root, "a/b", [
                # self: max 8 GiB, high 6 GiB, current 1 GiB -> 7 / 5 GiB
                {"memory.max": 8 * GIB, "memory.high": 6 * GIB,
                 "memory.current": 1 * GIB, "memory.swap.current": 100 * GIB,
                 "memory.swap.max": "max"},
                # ancestor: max 10 GiB, high 9 GiB, current 5 GiB -> 5 / 4 GiB
                {"memory.max": 10 * GIB, "memory.high": 9 * GIB,
                 "memory.current": 5 * GIB, "memory.swap.current": 200 * GIB,
                 "memory.swap.max": "max"},
            ])
            result = bench.preflight_memory(
                128, meminfo_text=meminfo(32 * GIB, 20 * GIB),
                proc_cgroup_text="0::/a/b\n", cgroup_root=root,
            )
            self.assertTrue(result["cgroup"]["cgroup_v2_verified"])
            self.assertTrue(result["cgroup"]["swap_excluded"])
            self.assertEqual(result["cgroup"]["effective_headroom_bytes"], 4 * GIB)
            self.assertEqual(result["cgroup"]["limiting_constraint"]["field"], "memory.high")
            self.assertEqual(result["cgroup"]["limiting_constraint"]["level"], 1)
            self.assertEqual(result["effective_available_bytes"], 4 * GIB)
            self.assertEqual(len(result["cgroup"]["levels"]), 2)
            self.assertFalse(result["cgroup"]["mount_root_memory_interface"])
            # Swap is visible but never added to the available memory.
            self.assertEqual(result["cgroup"]["levels"][0]["swap_current_bytes"], 100 * GIB)
            self.assertEqual(result["effective_available_bytes"], 4 * GIB)

    def test_limited_mount_root_is_checked_against_host_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_cgroup_path(root, "a/b", [
                {"memory.max": "max", "memory.high": "max",
                 "memory.current": 0},
                {"memory.max": "max", "memory.high": "max",
                 "memory.current": 0},
            ])
            (root / "memory.max").write_text(f"{1 * GIB}\n")
            (root / "memory.high").write_text("max\n")
            (root / "memory.current").write_text("0\n")
            cgroup = bench.read_cgroup_memory(root, "/a/b")
            self.assertTrue(cgroup["mount_root_memory_interface"])
            self.assertEqual(cgroup["effective_headroom_bytes"], 1 * GIB)
            self.assertEqual(cgroup["limiting_constraint"]["field"], "memory.max")
            self.assertEqual(cgroup["limiting_constraint"]["level"], 2)
            # Host reports 16 GiB available, but the 1 GiB container root wins.
            with self.assertRaises(bench.PreflightError):
                bench.preflight_memory(
                    128, meminfo_text=meminfo(32 * GIB, 16 * GIB),
                    proc_cgroup_text="0::/a/b\n", cgroup_root=root,
                )

    def test_partial_or_ambiguous_mount_root_memory_interface_refuses(self):
        for root_files in (
            {"memory.max": f"{1 * GIB}\n"},
            {"memory.max": f"{1 * GIB}\n", "memory.high": "max\n"},
            {"memory.max": f"{1 * GIB}\n", "memory.current": "0\n"},
        ):
            with self.subTest(root_files=sorted(root_files)), \
                    tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                write_cgroup_path(root, "a/b", [
                    {"memory.max": "max", "memory.high": "max",
                     "memory.current": 0},
                    {"memory.max": "max", "memory.high": "max",
                     "memory.current": 0},
                ])
                for name, value in root_files.items():
                    (root / name).write_text(value)
                with self.assertRaisesRegex(bench.PreflightError, "partial|missing"):
                    bench.preflight_memory(
                        128, meminfo_text=meminfo(32 * GIB, 16 * GIB),
                        proc_cgroup_text="0::/a/b\n", cgroup_root=root,
                    )

    def test_host_available_can_be_the_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_cgroup_path(root, "a/b", [
                {"memory.max": "max", "memory.high": "max",
                 "memory.current": 1 * GIB},
                {"memory.max": 16 * GIB, "memory.high": 12 * GIB,
                 "memory.current": 2 * GIB},
            ])
            result = bench.preflight_memory(
                128, meminfo_text=meminfo(32 * GIB, 3 * GIB),
                proc_cgroup_text="0::/a/b\n", cgroup_root=root,
            )
            self.assertEqual(result["effective_available_bytes"], 3 * GIB)
            self.assertEqual(result["cgroup"]["effective_headroom_bytes"], 10 * GIB)

    def test_missing_or_malformed_cgroup_files_refuse(self):
        for remove in ("memory.max", "memory.high", "memory.current"):
            with self.subTest(remove=remove), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                write_cgroup_path(root, "a/b", [
                    {"memory.max": 8 * GIB, "memory.high": 6 * GIB,
                     "memory.current": 1 * GIB},
                    {"memory.max": 10 * GIB, "memory.high": 9 * GIB,
                     "memory.current": 2 * GIB},
                ])
                (root / "a" / "b" / remove).unlink()
                with self.assertRaises(bench.PreflightError):
                    bench.preflight_memory(
                        128, meminfo_text=meminfo(32 * GIB, 16 * GIB),
                        proc_cgroup_text="0::/a/b\n", cgroup_root=root,
                    )
        for bad in ("lots", "-1", "1.5"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                write_cgroup_path(root, "a", [
                    {"memory.max": 8 * GIB, "memory.high": bad,
                     "memory.current": 1 * GIB},
                ])
                with self.assertRaises(bench.PreflightError):
                    bench.preflight_memory(
                        128, meminfo_text=meminfo(32 * GIB, 16 * GIB),
                        proc_cgroup_text="0::/a\n", cgroup_root=root,
                    )

    def test_missing_cgroup_mount_or_directory_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(bench.PreflightError):
                bench.preflight_memory(
                    128, meminfo_text=meminfo(), proc_cgroup_text="0::/a\n",
                    cgroup_root=root,
                )
            (root / "cgroup.controllers").write_text("memory\n")
            with self.assertRaises(bench.PreflightError):
                bench.preflight_memory(
                    128, meminfo_text=meminfo(), proc_cgroup_text="0::/a\n",
                    cgroup_root=root,
                )

    def test_two_times_estimate_plus_two_gib_margin_and_no_swap_credit(self):
        counts = bench.bending.counts(128)
        estimate = bench.estimate_peak_bytes(counts["dofs"])
        required = bench.required_memory_bytes(estimate)
        self.assertEqual(bench.MEMORY_SAFETY_FACTOR, 2.0)
        self.assertEqual(bench.MEMORY_RESERVE_BYTES, 2 * GIB)
        self.assertEqual(required, 2 * estimate + 2 * GIB)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_cgroup_path(root, "a", [
                {"memory.max": "max", "memory.high": "max",
                 "memory.current": 1 * GIB, "memory.swap.current": 99 * GIB,
                 "memory.swap.max": 200 * GIB},
            ])
            # Exactly required passes; one byte less refuses even with huge swap.
            for available, should_pass in ((required, True), (required - 1, False)):
                with self.subTest(available=available):
                    if should_pass:
                        result = bench.preflight_memory(
                            128, meminfo_text=meminfo(64 * GIB, available),
                            proc_cgroup_text="0::/a\n", cgroup_root=root,
                        )
                        self.assertTrue(result["margin_ok"])
                        self.assertTrue(result["swap_excluded"])
                    else:
                        with self.assertRaises(bench.PreflightError):
                            bench.preflight_memory(
                                128, meminfo_text=meminfo(64 * GIB, available),
                                proc_cgroup_text="0::/a\n", cgroup_root=root,
                            )
            # A finite cgroup high below required refuses even with host memory.
            write_cgroup_path(root, "a", [
                {"memory.max": "max", "memory.high": required - 1,
                 "memory.current": 0},
            ])
            with self.assertRaises(bench.PreflightError):
                bench.preflight_memory(
                    128, meminfo_text=meminfo(64 * GIB, 40 * GIB),
                    proc_cgroup_text="0::/a\n", cgroup_root=root,
                )


class CaseAndParserCaps(unittest.TestCase):
    def test_milestone_cap_refuses_large_before_any_model(self):
        counts = bench.check_case_allowed(128)
        self.assertEqual((counts["nodes"], counts["elements"], counts["dofs"]),
                         (33153, 65536, 66306))
        with self.assertRaisesRegex(bench.PreflightError, "milestone 1 refuses"):
            bench.check_case_allowed(256)
        with self.assertRaises(bench.PreflightError):
            bench.check_case_allowed(7)

    def test_parser_caps_are_checked_and_match_the_solver_source(self):
        source = (REPOSITORY / "plane" / "src" / "input.blood").read_text()
        main_source = (REPOSITORY / "plane" / "src" / "main.blood").read_text()
        self.assertRegex(source, r"const MAX_NODES: u64 = 1000000\b")
        self.assertRegex(source, r"const MAX_ELEMENTS: u64 = 2000000\b")
        self.assertIn("next > MAX_NODES", source)
        self.assertIn("next > MAX_ELEMENTS", source)
        self.assertIn("node ids must be 1, 2, 3, ... in order", source)
        self.assertIn("element ids must be 1, 2, 3, ... in order", source)
        self.assertIn("parse(text)?", main_source)
        self.assertTrue(bench.check_parser_limits(bench.bending.counts(128), 128)
                        ["nodes_below_cap"])
        self.assertTrue(bench.check_parser_limits(
            {"nodes": bench.PARSER_MAX_NODES, "elements": bench.PARSER_MAX_ELEMENTS},
            512,
        )["nodes_below_cap"])
        with self.assertRaises(bench.PreflightError):
            bench.check_parser_limits(
                {"nodes": bench.PARSER_MAX_NODES + 1,
                 "elements": bench.PARSER_MAX_ELEMENTS},
                1000,
            )
        with self.assertRaisesRegex(bench.PreflightError, "parser caps"):
            bench.check_case_allowed(1000)

    def test_harness_cap_is_distinct_from_parser_caps(self):
        self.assertEqual(bench.bending.counts(256),
                         {"nx": 512, "ny": 256, "nodes": 131841,
                          "elements": 262144, "dofs": 263682})
        self.assertTrue(bench.check_parser_limits(
            bench.bending.counts(256), 256)["nodes_below_cap"])
        # The harness still refuses ny=256 although the parser could accept it.
        with self.assertRaisesRegex(bench.PreflightError, "milestone 1 refuses"):
            bench.check_case_allowed(256)
        self.assertEqual(bench.bending.counts(706),
                         {"nx": 1412, "ny": 706, "nodes": 998991,
                          "elements": 1993744, "dofs": 1997982})
        self.assertTrue(bench.check_parser_limits(
            bench.bending.counts(706), 706)["elements_below_cap"])
        self.assertEqual(bench.bending.counts(708),
                         {"nx": 1416, "ny": 708, "nodes": 1004653,
                          "elements": 2005056, "dofs": 2009306})
        with self.assertRaisesRegex(bench.PreflightError, "parser caps"):
            bench.check_parser_limits(bench.bending.counts(708), 708)

    def test_write_model_ids_are_sequential_so_parser_counts_apply(self):
        mesh = bench.bending.Mesh(4)
        lines = []
        bench.bending.write_model(mesh, type("Sink", (), {
            "write": lambda self, text: lines.append(text),
        })())
        text = "".join(lines).splitlines()
        nodes = [line.split() for line in text if line.startswith("node ")]
        elements = [line.split() for line in text if line.startswith("element ")]
        self.assertEqual([int(fields[1]) for fields in nodes],
                         list(range(1, len(mesh.nodes) + 1)))
        self.assertEqual([int(fields[1]) for fields in elements],
                         list(range(1, len(mesh.elements) + 1)))


class TimingAndReport(unittest.TestCase):
    def test_timing_line_is_parsed_and_post_phase_derived(self):
        text = ("timing tasks=4 parse_ns=10 assembly_ns=20 supports_ns=5 "
                "solve_ns=100 total_ns=150\n")
        got = bench.parse_timing(text)
        self.assertEqual(got, {
            "tasks": 4, "parse_ns": 10, "assembly_ns": 20, "supports_ns": 5,
            "solve_ns": 100, "post_and_write_ns": 15, "total_ns": 150,
        })

    def test_bad_timing_lines_refuse(self):
        bad = (
            "",
            "timing tasks=1 parse_ns=1 assembly_ns=1 supports_ns=1 solve_ns=1 total_ns=1\n"
            "timing tasks=1 parse_ns=1 assembly_ns=1 supports_ns=1 solve_ns=1 total_ns=1\n",
            "timing tasks=1 parse_ns=10 assembly_ns=10 supports_ns=10 solve_ns=10 total_ns=5\n",
            "timing tasks=0 parse_ns=1 assembly_ns=1 supports_ns=1 solve_ns=1 total_ns=4\n",
            "timing tasks=1 parse_ns=-1 assembly_ns=1 supports_ns=1 solve_ns=1 total_ns=4\n",
            "warning\n",
            "wow\n",
        )
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(bench.HarnessError):
                    bench.parse_timing(text)

    def test_time_file_is_parsed_and_malformed_refuses(self):
        got = bench.parse_time_file("1.23 0.50 0.10 4096\n")
        self.assertEqual(got["wall_s"], 1.23)
        self.assertEqual(got["cpu_s"], 0.6)
        self.assertEqual(got["peak_rss_kib"], 4096)
        self.assertEqual(got["peak_rss_MiB"], 4.0)
        for text in ("", "1 2 3\n", "nan 1 1 10\n", "1 2 3 -1\n",
                     "1 2 3 4\n1 2 3 4\n"):
            with self.subTest(text=text):
                with self.assertRaises(bench.HarnessError):
                    bench.parse_time_file(text)

    def test_summary_medians_and_speedups(self):
        samples = [
            {"wall_s": 3.0, "user_s": 2.5, "system_s": 0.2, "cpu_s": 2.7,
             "peak_rss_kib": 100, "peak_rss_MiB": 0.1, "tasks": 1,
             "parse_ns": 10, "assembly_ns": 20, "supports_ns": 5,
             "solve_ns": 100, "post_and_write_ns": 25, "total_ns": 150},
            {"wall_s": 1.0, "user_s": 0.5, "system_s": 0.1, "cpu_s": 0.6,
             "peak_rss_kib": 120, "peak_rss_MiB": 0.12, "tasks": 1,
             "parse_ns": 30, "assembly_ns": 10, "supports_ns": 5,
             "solve_ns": 60, "post_and_write_ns": 15, "total_ns": 120},
            {"wall_s": 2.0, "user_s": 1.5, "system_s": 0.2, "cpu_s": 1.7,
             "peak_rss_kib": 110, "peak_rss_MiB": 0.11, "tasks": 1,
             "parse_ns": 20, "assembly_ns": 15, "supports_ns": 5,
             "solve_ns": 80, "post_and_write_ns": 20, "total_ns": 140},
        ]
        summary, medians = bench.summarize_samples(samples)
        self.assertEqual(summary["wall_s"], {"median": 2.0, "min": 1.0, "max": 3.0})
        self.assertEqual(summary["solve_ns"]["median"], 80)
        self.assertEqual(summary["tasks"], {"median": 1, "min": 1, "max": 1})
        self.assertAlmostEqual(sum(summary["shares_of_total_median"].values()), 1.0)
        witness = {field: 1.0 for field in ("wall_s", "cpu_s", "solve_ns", "total_ns")}
        bench.add_speedups(summary, medians, witness)
        self.assertAlmostEqual(summary["speedup_vs_witness"]["solve_ns"], 1 / 80)
        self.assertAlmostEqual(summary["speedup_vs_witness"]["wall_s"], 0.5)
        self.assertEqual(medians["wall_s"], 2.0)

    def test_zero_gnu_time_medians_never_invent_speedups(self):
        def sample(wall_s):
            return {
                "wall_s": wall_s, "user_s": 0.0, "system_s": 0.0,
                "cpu_s": 0.0, "peak_rss_kib": 1024,
                "peak_rss_MiB": 1.0, "tasks": 1,
                "parse_ns": 10, "assembly_ns": 20, "supports_ns": 5,
                "solve_ns": 100, "post_and_write_ns": 25, "total_ns": 150,
            }

        for witness_wall, other_wall in (
            (0.0, 0.0), (0.0, 0.02), (0.02, 0.0),
        ):
            with self.subTest(witness=witness_wall, other=other_wall):
                witness_summary, witness_medians = bench.summarize_samples(
                    [sample(witness_wall)]
                )
                other_summary, other_medians = bench.summarize_samples(
                    [sample(other_wall)]
                )
                bench.add_speedups(
                    witness_summary, witness_medians, witness_medians
                )
                bench.add_speedups(
                    other_summary, other_medians, witness_medians
                )
                self.assertIsNone(
                    other_summary["speedup_vs_witness"]["wall_s"]
                )
                self.assertIsNone(
                    other_summary["speedup_vs_witness"]["cpu_s"]
                )
                self.assertIsNotNone(
                    other_summary["speedup_vs_witness"]["solve_ns"]
                )
                # Strict JSON: no NaN/Infinity, and a zero-resolution wall
                # ratio stays null rather than a fabricated number.
                encoded = json.dumps(other_summary, allow_nan=False)
                self.assertNotIn("NaN", encoded)
                self.assertNotIn("Infinity", encoded)

        report = {
            "case": {"ny": 16, "dofs": 34, "free_dofs": 31},
            "rounds": 1,
            "configurations": {
                "1": {"summary": witness_summary},
                "2": {"summary": other_summary},
            },
            "bottleneck": {
                "dominant_phase": "solve",
                "sequential_shares_of_total_median": {"solve": 2 / 3},
                "best_wall_configuration_threads": None,
                "best_wall_speedup_vs_witness": None,
            },
            "witness": {"verified": True},
            "all_outputs_identical": True,
            "passed": True,
        }
        table = bench.format_table(report)
        self.assertIn("insufficient resolution", table)
        self.assertNotIn("nan", table.lower())
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "report.json"
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                bench.write_report(report, out)
            text = stream.getvalue()
            self.assertIn("insufficient resolution", text)
            written = json.loads(out.read_text())
            self.assertIsNone(
                written["configurations"]["2"]["summary"]
                ["speedup_vs_witness"]["wall_s"]
            )

    def test_solution_gaps_are_relative_to_witness_scale(self):
        witness = ([2.0, -1.0], [0.0, 0.0], [(100.0, 0.0, 0.0)])
        same = ([2.0, -1.0], [0.0, 0.0], [(100.0, 0.0, 0.0)])
        self.assertEqual(bench.largest_gap(witness, same),
                         {"displacement": 0.0, "reaction": 0.0, "stress": 0.0})
        moved = ([2.1, -1.0], [0.0, 0.0], [(101.0, 0.0, 0.0)])
        gaps = bench.largest_gap(witness, moved)
        self.assertAlmostEqual(gaps["displacement"], 0.1 / 2.0)
        self.assertAlmostEqual(gaps["stress"], 1.0 / 100.0)
        half_edge = bench.bending.THICKNESS * bench.bending.SIGMA_MAX * bench.bending.HEIGHT / 4
        reacted = ([2.0, -1.0], [half_edge, 0.0], [(100.0, 0.0, 0.0)])
        self.assertAlmostEqual(bench.largest_gap(witness, reacted)["reaction"], 1.0)
        with self.assertRaises(bench.HarnessError):
            bench.largest_gap(witness, ([2.0], [0.0, 0.0], [(1.0, 0.0, 0.0)]))

    def test_thread_plan_skips_unavailable_counts(self):
        plan = bench.plan_threads((1, 2, 4, 8, 16), logical_cpus=16,
                                  affinity_cpus=16, quota_cpus=8)
        self.assertEqual(plan["executed"], [1, 2, 4, 8])
        self.assertEqual(plan["skipped"],
                         [{"threads": 16, "reason": "only 8 CPUs available"}])
        self.assertEqual(plan["effective_cpus"], 8)
        with self.assertRaises(bench.HarnessError):
            bench.plan_threads((1, 1), logical_cpus=4)
        with self.assertRaises(bench.HarnessError):
            bench.plan_threads((0, 1), logical_cpus=4)

    def test_bounded_read_marks_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "long.txt"
            path.write_text("abcdef")
            text, truncated = bench.read_bounded(path, 4)
            self.assertEqual(text, "abcd")
            self.assertTrue(truncated)
            text, truncated = bench.read_bounded(path, 6)
            self.assertEqual(text, "abcdef")
            self.assertFalse(truncated)

    def test_heavy_lock_is_exclusive_and_uses_the_required_path(self):
        self.assertEqual(str(bench.LOCK_PATH), "/tmp/catory-heavy.lock")
        # Use a private lock file here so the unit tests never wait on a real
        # heavy campaign that legitimately owns /tmp/catory-heavy.lock.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.lock"
            with bench.heavy_lock(path):
                other = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o666)
                try:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(other)
            other = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o666)
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(other, fcntl.LOCK_UN)
            finally:
                os.close(other)

    def test_environment_report_excludes_private_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "plane"
            binary.write_bytes(b"binary")
            env = bench.bending.environment(binary)
            text = json.dumps(env)
        self.assertNotIn("private", text)
        self.assertNotIn(str(Path.home()), text)


def copy_snapshot(destination, *, use_real_binary=False):
    """Minimal solver source snapshot without any .git directory."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    for rel in ("workspace.blood", "plane/validation/bending.py",
                "perf/phase5/bench.py"):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / rel, target)
    for pattern in ("fem/*.blood", "plane/src/*.blood"):
        for source in REPOSITORY.glob(pattern):
            if source.is_file():
                target = dest / source.relative_to(REPOSITORY)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    binary = dest / "plane" / "build" / "plane"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if use_real_binary:
        if not PLANE.is_file():
            raise AssertionError(f"plane binary is missing: {PLANE}")
        shutil.copy2(PLANE, binary)
    else:
        binary.write_bytes(b"fake plane binary")
    return dest, binary


def allow_current_sources(test):
    """Add the current sources to the allow-list for the duration of a test."""
    name, entry = campaign_fixture.current_campaign(PLANE)
    patcher = mock.patch.dict(bench.SOLVER_VERSIONS, {name: entry})
    patcher.start()
    test.addCleanup(patcher.stop)
    return name, entry


def snapshot_provenance(snapshot, binary, campaign):
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(snapshot / 'perf' / 'phase5')!r})\n"
        "import bench\n"
        + campaign_fixture.patch_line(campaign) +
        f"env, prov = bench.build_provenance(bench.Path({str(binary)!r}))\n"
        "print(json.dumps(prov, sort_keys=True))\n"
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(snapshot),
        "BLOOD": "/bin/false",
    }
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=snapshot,
        capture_output=True, text=True, env=env, timeout=60,
    )
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    return json.loads(done.stdout)


class ProvenanceWithoutPrivateHistory(unittest.TestCase):
    def test_copy_without_git_accepts_matching_sources(self):
        campaign, entry = allow_current_sources(self)
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertFalse(prov["git_available"])
            self.assertFalse(prov["pinned_base_commit_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["campaign_commit"], entry["commit"])
            self.assertEqual(prov["pinned_base_commit"], entry["commit"])
            self.assertTrue(prov["solver_sources_hash_matches_pinned"])
            self.assertTrue(prov["solver_sources_hash_matches_campaign"])
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_no_git")
            self.assertTrue(prov["solver_sources_verified"])
            self.assertIsNone(prov["solver_sources_match_pinned_base"])
            self.assertIsNone(prov["measured_head_commit"])
            bench.validate_solver_provenance(prov)

    def test_git_snapshot_without_private_object_accepts_hash_only(self):
        campaign, entry = allow_current_sources(self)
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder)
            subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.email",
                            "test-snapshot@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.name", "Test Snapshot"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "add", "."], check=True)
            subprocess.run(["git", "-C", str(snapshot), "commit", "-q", "-m",
                            "public snapshot without private history"], check=True)
            missing = subprocess.run([
                "git", "-C", str(snapshot), "cat-file", "-e",
                f"{entry['commit']}^{{commit}}",
            ], capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertTrue(prov["git_available"])
            self.assertFalse(prov["pinned_base_commit_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_commit_unavailable")
            self.assertTrue(prov["solver_sources_verified"])
            self.assertIsNone(prov["solver_sources_match_pinned_base"])
            self.assertIsNotNone(prov["measured_head_commit"])
            bench.validate_solver_provenance(prov)

    def test_unpatched_harness_refuses_unlisted_current_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder)
            binary.chmod(0o755)
            campaign_fixture.make_unlisted(snapshot)
            out = Path(folder) / "report.json"
            done = subprocess.run(
                [sys.executable, "-I",
                 str(snapshot / "perf" / "phase5" / "bench.py"),
                 "--ny", "2", "--threads", "1", "--repeat", "1",
                 "--binary", str(binary), "--out", str(out)],
                cwd=snapshot, capture_output=True, text=True, timeout=120,
                env={"PATH": os.environ.get("PATH", ""),
                     "HOME": str(snapshot), "BLOOD": "/bin/false"},
            )
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("diverge", done.stderr)
            self.assertFalse(out.exists())

    def test_mutated_sources_are_refused_as_divergence(self):
        campaign = campaign_fixture.current_campaign(PLANE)
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder)
            source = snapshot / "workspace.blood"
            source.write_text(source.read_text() + "# mutation\n")
            prov = snapshot_provenance(snapshot, binary, campaign)
            self.assertIsNone(prov["campaign"])
            self.assertFalse(prov["solver_sources_hash_matches_pinned"])
            self.assertFalse(prov["solver_sources_hash_matches_campaign"])
            self.assertFalse(prov["solver_sources_verified"])
            self.assertEqual(prov["solver_sources_verification"],
                             "divergence_sources_hash")
            with self.assertRaisesRegex(bench.HarnessError, "diverge"):
                bench.validate_solver_provenance(prov)

    def test_untracked_copy_in_parent_git_repository_accepts_hash_only(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder)
            subprocess.run(["git", "init", "-q", str(parent)], check=True)
            subprocess.run(["git", "-C", str(parent), "config",
                            "user.email",
                            "test-snapshot@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(parent), "config",
                            "user.name", "Test Snapshot"], check=True)
            (parent / "parent.txt").write_text("parent repository\n")
            subprocess.run(["git", "-C", str(parent), "add", "parent.txt"],
                           check=True)
            subprocess.run(["git", "-C", str(parent), "commit", "-q", "-m",
                            "parent commit"], check=True)
            snapshot, binary = copy_snapshot(parent / "snapshot")
            campaign, entry = allow_current_sources(self)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertTrue(prov["git_parent_repository"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["campaign_commit"], entry["commit"])
            self.assertFalse(prov["git_available"])
            self.assertFalse(prov["pinned_base_commit_available"])
            self.assertEqual(prov["solver_sources_verification"],
                             "hash_only_no_git")
            self.assertTrue(prov["solver_sources_verified"])
            self.assertIsNone(prov["solver_sources_match_pinned_base"])
            self.assertIsNone(prov["measured_head_commit"])
            bench.validate_solver_provenance(prov)

    def test_dirty_own_git_worktree_is_refused_as_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder)
            subprocess.run(["git", "init", "-q", str(snapshot)], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.email",
                            "test-snapshot@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "config",
                            "user.name", "Test Snapshot"], check=True)
            subprocess.run(["git", "-C", str(snapshot), "add", "."], check=True)
            subprocess.run(["git", "-C", str(snapshot), "commit", "-q", "-m",
                            "clean snapshot"], check=True)
            # An extra non-source file under a tracked path leaves the solver
            # source fingerprint intact but dirties the real worktree.
            (snapshot / "fem" / "untracked.tmp").write_text("mutation\n")
            campaign, entry = allow_current_sources(self)
            prov = snapshot_provenance(snapshot, binary, (campaign, entry))
            self.assertFalse(prov["git_parent_repository"])
            self.assertTrue(prov["git_available"])
            self.assertEqual(prov["campaign"], campaign)
            self.assertEqual(prov["campaign_commit"], entry["commit"])
            self.assertTrue(prov["solver_sources_hash_matches_pinned"])
            self.assertTrue(prov["solver_sources_hash_matches_campaign"])
            self.assertFalse(prov["solver_sources_verified"])
            self.assertEqual(prov["solver_sources_verification"],
                             "mutation_git_worktree")
            with self.assertRaisesRegex(bench.HarnessError, "mutation"):
                bench.validate_solver_provenance(prov)


class CampaignIdentityAndFingerprints(unittest.TestCase):
    def test_registered_campaigns_are_unique_and_include_at2(self):
        entries = bench.SOLVER_VERSIONS
        self.assertEqual(
            sorted(entries),
            ["70f71081", "93e6d91d", "a49697d", "ba421d34", "d1ddcd1", "e3d01d94",
             "e4a4f23"],
        )
        self.assertEqual(len({entry["commit"] for entry in entries.values()}), 7)
        self.assertEqual(len({entry["sources_sha256"] for entry in entries.values()}), 7)
        self.assertEqual(len({entry["binary_sha256"] for entry in entries.values()}), 7)
        j2 = entries["e3d01d94"]
        self.assertEqual(
            j2["commit"], "e3d01d94ca76d236807e5902ee0047744b5d65b2"
        )
        self.assertEqual(
            j2["sources_sha256"],
            "4be46a69a5c1fa5d48a83738dfd3055f5ffa4d20c1dbdbc45fe71037d031438b",
        )
        self.assertEqual(
            j2["binary_sha256"],
            "8335398af79ecc7a434833748e65ac0550a0319722804a185e140aee935ee9f1",
        )
        at2 = entries["93e6d91d"]
        self.assertEqual(
            at2["commit"], "93e6d91d1861d458784fe59c2d0f0094d343326d"
        )
        self.assertEqual(
            at2["sources_sha256"],
            "6a928591e4fa469209f0ded2e06b384cb69c433f66aa6664c26ffc893360219d",
        )
        self.assertEqual(
            at2["binary_sha256"],
            "084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b",
        )
        d1ddcd1 = entries["d1ddcd1"]
        self.assertEqual(
            d1ddcd1["commit"],
            "d1ddcd19d431455f8caa1526ac52d460100a4cf1",
        )
        self.assertEqual(
            d1ddcd1["sources_sha256"],
            "ab2ec60244302c06353e25184ae516d755e11adc49db9253b09a182367fcdb03",
        )
        self.assertEqual(
            d1ddcd1["binary_sha256"],
            "3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab",
        )
        a49697d = entries["a49697d"]
        self.assertEqual(
            a49697d["commit"],
            "a49697deb637258165f5a8c2554601e8947e67a3",
        )
        self.assertEqual(
            a49697d["sources_sha256"],
            "c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777",
        )
        self.assertEqual(
            a49697d["binary_sha256"],
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38",
        )
        e4a4f23 = entries["e4a4f23"]
        self.assertEqual(
            e4a4f23["commit"],
            "e4a4f238d60eb2b389f7d87d48e3ba923880d3e6",
        )
        self.assertEqual(
            e4a4f23["sources_sha256"],
            "55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1",
        )
        self.assertEqual(
            e4a4f23["binary_sha256"],
            "f0968d1c8798feaa856fb689312872bebf1bebb52574814e7d31b1ca32ce3549",
        )

    def test_all_campaigns_accepted_by_exact_hash_without_git(self):
        for name, entry in sorted(bench.SOLVER_VERSIONS.items()):
            for requested in (name, None):
                with self.subTest(campaign=name, requested=requested), \
                        tempfile.TemporaryDirectory() as folder:
                    prov = bench.inspect_solver_provenance(
                        entry["sources_sha256"], repository=folder,
                        campaign=requested,
                    )
                    self.assertEqual(prov["campaign"], name)
                    self.assertEqual(prov["campaign_commit"], entry["commit"])
                    self.assertEqual(
                        prov["campaign_solver_sources_sha256"],
                        entry["sources_sha256"],
                    )
                    self.assertEqual(
                        prov["campaign_solver_binary_sha256"],
                        entry["binary_sha256"],
                    )
                    self.assertFalse(prov["git_available"])
                    self.assertEqual(prov["solver_sources_verification"],
                                     "hash_only_no_git")
                    self.assertTrue(prov["solver_sources_verified"])
                    self.assertTrue(prov["solver_sources_hash_matches_campaign"])
                    self.assertIsNone(prov["solver_sources_match_pinned_base"])
                    bench.validate_solver_provenance(prov)

    def test_campaign_mismatch_unknown_hash_and_unknown_campaign_refuse(self):
        names = sorted(bench.SOLVER_VERSIONS)
        for name in names:
            for other in (candidate for candidate in names if candidate != name):
                entry = bench.SOLVER_VERSIONS[other]
                with self.subTest(campaign=name, other=other), \
                        tempfile.TemporaryDirectory() as folder:
                    prov = bench.inspect_solver_provenance(
                        entry["sources_sha256"], repository=folder, campaign=name,
                    )
                    self.assertEqual(prov["campaign"], name)
                    self.assertFalse(prov["solver_sources_hash_matches_campaign"])
                    self.assertFalse(prov["solver_sources_verified"])
                    self.assertEqual(prov["solver_sources_verification"],
                                     "divergence_sources_hash")
                    with self.assertRaisesRegex(bench.HarnessError, "diverge"):
                        bench.validate_solver_provenance(prov)
        with tempfile.TemporaryDirectory() as folder:
            prov = bench.inspect_solver_provenance(
                "0" * 64, repository=folder,
            )
            self.assertIsNone(prov["campaign"])
            self.assertFalse(prov["solver_sources_hash_matches_campaign"])
            self.assertFalse(prov["solver_sources_verified"])
            with self.assertRaisesRegex(bench.HarnessError, "diverge"):
                bench.validate_solver_provenance(prov)
            with self.assertRaisesRegex(bench.HarnessError, "unknown campaign"):
                bench.inspect_solver_provenance(
                    "0" * 64, repository=folder, campaign="unknown",
                )

    def test_all_campaigns_hash_only_when_git_lacks_private_object(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config",
                            "user.email",
                            "test-snapshot@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config",
                            "user.name", "Test Snapshot"], check=True)
            (repo / "public.txt").write_text("public snapshot\n")
            subprocess.run(["git", "-C", str(repo), "add", "public.txt"],
                           check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m",
                            "public snapshot without private history"], check=True)
            for name, entry in sorted(bench.SOLVER_VERSIONS.items()):
                with self.subTest(campaign=name):
                    prov = bench.inspect_solver_provenance(
                        entry["sources_sha256"], repository=repo,
                        campaign=name,
                    )
                    self.assertTrue(prov["git_available"])
                    self.assertFalse(prov["pinned_base_commit_available"])
                    self.assertEqual(prov["campaign"], name)
                    self.assertEqual(prov["campaign_commit"], entry["commit"])
                    self.assertEqual(prov["solver_sources_verification"],
                                     "hash_only_commit_unavailable")
                    self.assertTrue(prov["solver_sources_verified"])
                    self.assertIsNone(prov["solver_sources_match_pinned_base"])
                    bench.validate_solver_provenance(prov)


class CampaignReportIntegrity(unittest.TestCase):
    def test_new_campaign_reports_record_explicit_identity(self):
        expected_reports = {
            "ba421d34": HERE / "results" / "bending-ny128-ba421d34.json",
            "e3d01d94": HERE / "results" / "bending-ny128-e3d01d94.json",
            "93e6d91d": HERE / "results" / "bending-ny128-93e6d91d.json",
        }
        for campaign, path in sorted(expected_reports.items()):
            with self.subTest(campaign=campaign):
                report = json.loads(path.read_text())
                entry = bench.SOLVER_VERSIONS[campaign]
                prov = report["provenance"]
                self.assertEqual(report["schema"], "catory-phase5-profile-v1")
                self.assertTrue(report["passed"])
                self.assertEqual(report["failures"], [])
                self.assertEqual(prov["campaign"], campaign)
                self.assertEqual(prov["pinned_base_commit"], entry["commit"])
                self.assertEqual(prov["solver_sources_sha256"], entry["sources_sha256"])
                self.assertEqual(prov["solver_binary_sha256"], entry["binary_sha256"])
                self.assertTrue(prov["solver_sources_verified"])
                self.assertTrue(prov["solver_binary_matches_campaign"])
                self.assertEqual(report["rounds"], 3)
                self.assertEqual(sorted(report["configurations"], key=int),
                                 ["1", "2", "4", "8", "16"])
                self.assertTrue(report["all_outputs_identical"])


class HistoricalReportIntegrity(unittest.TestCase):
    REPORT = HERE / "results" / "bending-ny128-70f71081.json"

    def test_archived_json_integrity_is_independent_of_current_sources(self):
        with mock.patch.object(
            bench, "inspect_solver_provenance",
            side_effect=AssertionError("current sources must not be consulted"),
        ):
            report = bench.verify_archived_report(self.REPORT)
        self.assertEqual(report["provenance"]["pinned_base_commit"],
                         bench.PINNED_BASE_COMMIT)
        self.assertTrue(report["passed"])
        # Fields added after the historical run are absent from the unchanged
        # archived JSON; its integrity does not require them.
        self.assertNotIn("solver_sources_verification",
                         report["provenance"])
        self.assertNotIn("solver_sources_verified", report["provenance"])
        # The compatibility guard for a new measurement is strict and separate:
        # divergent current sources are refused while the archived JSON stays valid.
        divergent = bench.inspect_solver_provenance("0" * 64)
        self.assertFalse(divergent["solver_sources_verified"])
        with self.assertRaisesRegex(bench.HarnessError, "diverge"):
            bench.validate_solver_provenance(divergent)
        self.assertIsNotNone(bench.verify_archived_report(self.REPORT))

    def test_tampered_archived_json_is_refused(self):
        raw = self.REPORT.read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            tampered = Path(folder) / self.REPORT.name
            tampered.write_bytes(raw.replace(b'"passed": true',
                                             b'"passed": false', 1))
            with self.assertRaisesRegex(bench.HarnessError, "digest"):
                bench.verify_archived_report(tampered)


class RealSolverIntegration(unittest.TestCase):
    def test_small_case_runs_locks_verifies_and_cleans_report(self):
        if not PLANE.is_file():
            self.fail(f"plane binary is missing: {PLANE}; run make -C plane plane")
        campaign, entry = allow_current_sources(self)
        report = bench.measure_case(
            ny=32, threads=(1, 2), repeats=2, parallel_min=0, binary=PLANE,
        )
        self.assertTrue(report["passed"], report["failures"])
        self.assertTrue(report["witness"]["verified"])
        self.assertTrue(report["all_outputs_identical"])
        self.assertEqual(report["witness"]["tasks_used"], [1, 1])
        self.assertEqual(report["configurations"]["2"]["summary"]["tasks"]["median"], 2)
        self.assertEqual(len(report["configurations"]["1"]["samples"]), 2)
        self.assertEqual(len(report["configurations"]["2"]["samples"]), 2)
        self.assertEqual(report["bottleneck"]["dominant_phase"], "solve")
        self.assertTrue(report["preflight"]["margin_ok"])
        self.assertTrue(report["preflight"]["cgroup"]["swap_excluded"])
        self.assertEqual(report["provenance"]["campaign"], campaign)
        self.assertEqual(report["provenance"]["pinned_base_commit"],
                         entry["commit"])
        self.assertTrue(report["provenance"]["solver_sources_hash_matches_pinned"])
        self.assertTrue(report["provenance"]["solver_sources_verified"])
        self.assertTrue(report["provenance"]["solver_binary_matches_campaign"])
        self.assertEqual(report["provenance"]["solver_binary_sha256"],
                         bench.file_sha256(PLANE))
        self.assertTrue(report["case"]["parser_caps"]["nodes_below_cap"])
        self.assertTrue(report["case"]["parser_caps"]["elements_below_cap"])
        self.assertGreaterEqual(report["preflight"]["rechecks"], 4)
        strict = json.dumps(report, allow_nan=False)
        self.assertNotIn(str(REPOSITORY), strict)
        self.assertNotIn(str(Path.home()), strict)
        self.assertNotIn("model.txt", strict)
        # Every raw sample carries cleaned measurements and phases.
        for config in report["configurations"].values():
            for sample in config["samples"]:
                for key in ("wall_s", "cpu_s", "peak_rss_MiB", "tasks",
                            "assembly_ns", "solve_ns", "total_ns",
                            "post_and_write_ns", "output_sha256"):
                    self.assertIn(key, sample)
                self.assertTrue(math.isfinite(sample["wall_s"]))

    def test_mutated_binary_is_refused_before_launch(self):
        if not PLANE.is_file():
            self.fail(f"plane binary is missing: {PLANE}; run make -C plane plane")
        with tempfile.TemporaryDirectory() as folder:
            mutated = Path(folder) / "plane"
            mutated.write_bytes(PLANE.read_bytes() + b"x")
            mutated.chmod(0o755)
            allow_current_sources(self)
            with self.assertRaisesRegex(bench.HarnessError, "does not match campaign"):
                bench.measure_case(
                    ny=32, threads=(1,), repeats=1, parallel_min=0,
                    binary=mutated,
                )

    def test_large_case_is_refused_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.json"
            rc = bench.main(["--ny", "256", "--out", str(out)])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.json"
            rc = bench.main(["--ny", "1000", "--out", str(out)])
            self.assertEqual(rc, 2)
            self.assertFalse(out.exists())

    def test_existing_output_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.json"
            out.write_text("keep")
            with self.assertRaises(SystemExit):
                bench.main(["--ny", "8", "--threads", "1", "--repeat", "1",
                            "--out", str(out)])
            self.assertEqual(out.read_text(), "keep")

    def test_snapshot_without_git_runs_and_reports_hash_only_provenance(self):
        if not PLANE.is_file():
            self.fail(f"plane binary is missing: {PLANE}; run make -C plane plane")
        with tempfile.TemporaryDirectory() as folder:
            snapshot, binary = copy_snapshot(folder, use_real_binary=True)
            campaign, entry = campaign_fixture.current_campaign(PLANE)
            out = Path(folder) / "report.json"
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(("CATORY_", "BLOOD_"))}
            done = subprocess.run(
                campaign_fixture.wrapped_command(
                    snapshot / "perf" / "phase5" / "bench.py",
                    (campaign, entry),
                    ["--ny", "32", "--threads", "1", "--repeat", "1",
                     "--parallel-min", "0", "--binary", str(binary),
                     "--out", str(out)],
                ),
                cwd=snapshot, capture_output=True, text=True, env=env,
                timeout=180,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            report = json.loads(out.read_text())
            self.assertTrue(report["passed"], report["failures"])
            self.assertFalse(report["provenance"]["git_available"])
            self.assertEqual(report["provenance"]["campaign"], campaign)
            self.assertEqual(report["provenance"]["pinned_base_commit"],
                             entry["commit"])
            self.assertEqual(
                report["provenance"]["solver_sources_verification"],
                "hash_only_no_git",
            )
            self.assertTrue(report["provenance"]["solver_sources_verified"])
            self.assertTrue(
                report["provenance"]["solver_binary_matches_campaign"])
            self.assertIsNone(report["provenance"]["measured_head_commit"])
            self.assertNotIn(str(snapshot), json.dumps(report))


if __name__ == "__main__":
    unittest.main()
