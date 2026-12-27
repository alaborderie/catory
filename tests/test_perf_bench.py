"""``perf/bench.py`` must not be able to overwrite a file the user owns."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_bar import BAR, TIMEOUT_S
from test_parallel import run, used_threads

SCRIPT = Path(__file__).resolve().parent.parent / "perf" / "bench.py"


def bench(*args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--sizes", "10", "--threads", "1", "2", "--rounds", "1", *args],
        capture_output=True, text=True, timeout=TIMEOUT_S,
    )


class PerfBenchFileSafetyTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(BAR.exists(), "run make bar first")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.victim = Path(scratch.name) / "notes.txt"
        self.victim.write_text("keep me")
        self.scratch = Path(scratch.name)

    def test_sink_takes_no_path(self):
        result = bench("--sink", str(self.victim))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.victim.read_text(), "keep me")

    def test_out_does_not_replace_a_file(self):
        result = bench("--out", str(self.victim))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.victim.read_text(), "keep me")

    def test_file_sink_and_new_report(self):
        out = self.scratch / "report.json"
        result = bench("--sink", "file", "--out", str(out))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"sink": "file"', out.read_text())


class PerfBenchThreadCountTests(unittest.TestCase):
    def test_requested_and_effective_threads_are_reported_apart(self):
        self.assertTrue(BAR.exists(), "run make bar first")
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "report.json"
            done = bench("--sizes", "1000", "49999", "--threads", "1", "16", "--out", str(out))
            self.assertEqual(done.returncode, 0, done.stderr)
            results = json.loads(out.read_text())["results"]
        # 1001 rows are one block; 50000 rows are 13 blocks of 4096.
        # The pool can be narrower than os.cpu_count() (CPU quota of a cgroup): ask
        # the engine, on 245 blocks so that only the pool width can bound it.
        # test_parallel pins the 13-block ceiling itself with an explicit pool.
        probe = run(1_000_000, CATORY_THREADS="4096", CATORY_TIMING="1")
        self.assertEqual(probe.returncode, 0, probe.stderr)
        width = used_threads(probe)
        self.assertTrue(1 <= width <= os.cpu_count(), width)
        blocks = min(13, width)
        self.assertEqual(
            [(r["n"], r["requested_threads"], r["effective_threads"]) for r in results],
            [(1000, 1, 1), (1000, 16, 1), (49999, 1, 1), (49999, 16, blocks)],
        )
        self.assertIn("| requested | effective |", done.stdout)
        self.assertIn("| 1000 | 16 | 1 |", done.stdout)
        self.assertIn(f"| 49999 | 16 | {blocks} |", done.stdout)


def load_bench():
    spec = importlib.util.spec_from_file_location("perf_bench", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PerfBenchPortabilityTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(BAR.exists(), "run make bar first")
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.perf = load_bench()

    def fake_time(self, name, body):
        path = self.scratch / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return str(path)

    def test_only_gnu_time_is_accepted(self):
        bsd = self.fake_time("bsd", "echo 'usage: time [-lp] utility' >&2; exit 1")
        gnu = self.fake_time("gnu", "echo 'time (GNU Time) 1.9'")
        self.assertIsNone(self.perf.find_gnu_time((bsd, str(self.scratch / "absent"))))
        self.assertEqual(self.perf.find_gnu_time((bsd, gnu)), gnu)

    def test_without_gnu_time_rss_and_cpu_are_absent_not_invented(self):
        out = self.scratch / "report.json"
        argv = ["bench.py", "--sizes", "10", "--threads", "1", "2", "--rounds", "1", "--out", str(out)]
        printed = io.StringIO()
        with mock.patch.object(self.perf, "GNU_TIME_CANDIDATES", ()), \
                mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(printed):
            self.perf.main()
        report = json.loads(out.read_text())
        self.assertFalse(report["gnu_time"])
        self.assertEqual(report["imposed_env"]["CATORY_PARALLEL_MIN"], "0")
        for result in report["results"]:
            self.assertNotIn("rss_kib", result["median"])
            self.assertNotIn("cpu_ns", result["median"])
            self.assertIn("wall_ns", result["median"])
            self.assertIn("load_1m", result["median"])
        self.assertIn("| - | - |\n", printed.getvalue())
        self.assertIn("CATORY_PARALLEL_MIN=0 is imposed", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
