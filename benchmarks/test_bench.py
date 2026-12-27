"""Tests of the benchmark's verifier and measurement, without the solver.

python3 -m unittest discover -s benchmarks -v
"""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from bench import ROOT, BenchError, main, measure, rss_bytes, shown, verify

# L=2 m, A=1e-4 m2, E=200 GPa, F=1000 N, n=2: u(1 m) = 5e-5 m, u(2 m) = 1e-4 m.
PARAMS = (2.0, 1e-4, 200e9, 1000.0, 2)
GOOD = ["0 0 0 -1000\n", "1 1 5e-05 0\n", "2 2 0.0001 0\n"]


class Verifier(unittest.TestCase):
    def test_exact_solution_has_no_error(self):
        metrics = verify(GOOD, *PARAMS)
        self.assertEqual(metrics.pop("reaction_N"), -1000)
        for name, value in metrics.items():
            self.assertLess(value, 1e-14, name)

    def test_metrics_are_normalised_maxima(self):
        rows = ["0 0 0 -1000.000001\n", "1 1 5.00000000001e-05 2e-6\n", "2 2 0.0001 -1e-6\n"]
        metrics = verify(rows, *PARAMS)
        self.assertAlmostEqual(metrics["max_u_error"], 1e-16 / 1e-4, delta=1e-15)
        self.assertAlmostEqual(metrics["max_free_residual"], 2e-9, delta=1e-20)
        self.assertAlmostEqual(metrics["reaction_error"], 1e-9, delta=1e-15)
        # k = 2e7 N/m, so 1e-16 m at the middle node unbalances it by 4e-9 N.
        self.assertAlmostEqual(metrics["max_free_residual_from_u"], 4e-12, delta=1e-13)

    def test_compression(self):
        rows = ["0 0 0 1000\n", "1 1 -5e-05 0\n", "2 2 -1e-4 0\n"]
        verify(rows, 2.0, 1e-4, 200e9, -1000.0, 2)

    def test_rejects_wrong_tables(self):
        wrong = {
            "empty": [],
            "missing row": GOOD[:2],
            "extra row": GOOD + ["3 3 0.00015 0\n"],
            "index": ["0 0 0 -1000\n", "2 1 5e-05 0\n", GOOD[2]],
            "fields": ["0 0 0\n", *GOOD[1:]],
            "text": [GOOD[0], "1 1 abc 0\n", GOOD[2]],
            "nan": [GOOD[0], "1 1 nan 0\n", GOOD[2]],
            "position": [GOOD[0], "1 1.1 5e-05 0\n", GOOD[2]],
            "displacement": [GOOD[0], "1 1 5.001e-05 0\n", GOOD[2]],
            "reaction": ["0 0 0 1000\n", *GOOD[1:]],
            "residual": [GOOD[0], "1 1 5e-05 1\n", GOOD[2]],
        }
        for name, rows in wrong.items():
            with self.subTest(name), self.assertRaises(BenchError):
                verify(rows, *PARAMS)


class Measurement(unittest.TestCase):
    def run_python(self, code):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            result = measure([sys.executable, "-I", "-S", "-c", code], out, 30)
            return result, out.read_text()

    def test_units(self):
        self.assertEqual(rss_bytes(3, "Linux"), 3072)
        self.assertEqual(rss_bytes(3, "Darwin"), 3)
        with self.assertRaises(BenchError):
            rss_bytes(3, "Windows")

    def test_child_memory_time_and_output(self):
        small, _ = self.run_python("pass")
        ballast = bytearray(b"x") * (200 << 20)  # must not leak into the child's figure
        again, _ = self.run_python("pass")
        big, out = self.run_python(
            "import time; a = bytearray(b'x') * (100 << 20); time.sleep(0.2); print('ok')")
        del ballast
        self.assertLess(again["rss_bytes"], small["rss_bytes"] + (50 << 20))
        self.assertGreater(big["rss_bytes"], 100 << 20)
        self.assertLess(big["rss_bytes"], 200 << 20)
        self.assertGreaterEqual(big["wall_s"], 0.2)
        self.assertEqual(out, "ok\n")

    def test_failed_child(self):
        with self.assertRaises(BenchError):
            self.run_python("raise SystemExit(3)")


# A stand-in for bar that prints the exact solution.
FAKE_BAR = """#!{python}
import sys
L, A, E, F, n = *map(float, sys.argv[1:5]), int(sys.argv[5])
for i in range(n + 1):
    print(i, L * (i / n), F / E / A * L * (i / n), -F if i == 0 else 0)
"""


class Report(unittest.TestCase):
    def test_paths_shown(self):
        self.assertEqual(shown(ROOT / "build" / "bar"), "./build/bar")
        self.assertEqual(shown(Path("/home/someone/secret/alt")), "<external>/alt")

    def test_other_binary_is_recorded_without_its_directory(self):
        with tempfile.TemporaryDirectory(prefix="private-") as directory:
            binary = Path(directory) / "alt"
            binary.write_text(FAKE_BAR.format(python=sys.executable))
            binary.chmod(0o700)
            output = Path(directory) / "r.json"
            arguments = [f"--bin={binary}", "--sizes", "1000", "--repetitions", "1",
                         "--output", str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)
            text = output.read_text()
        self.assertNotIn(Path(directory).name, text)
        report = json.loads(text)
        self.assertEqual(shlex.split(report["cases"][0]["command"]),
                         ["<external>/alt", "2", "1e-4", "210e9", "1000", "1000"])
        [command] = report["commands"]  # `make bar` did not build this binary
        self.assertEqual(shlex.split(command), [
            "python3", "benchmarks/bench.py", "--binary", "<external>/alt",
            "--sizes", "1000", "--repetitions", "1", "--output", "<external>/r.json"])


if __name__ == "__main__":
    unittest.main()
