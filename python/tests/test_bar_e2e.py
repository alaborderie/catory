"""End-to-end tests of `catory.bar` against the real compiled `./build/bar` binary.

A missing executable is an error, never a skip.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

PACKAGE = Path(__file__).resolve().parent.parent
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from catory.bar import Bar1D, MIN_NORMAL, find_binary, solve  # noqa: E402
from catory.errors import InputRejected, SolveFailed  # noqa: E402


class RealBarBinaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = find_binary()

    def test_traction_compression_and_zero_force(self):
        for force in (1000.0, -1000.0, 0.0, -0.0):
            for n in (1, 2, 7, 100):
                with self.subTest(force=force, n=n):
                    result = solve(2.0, 1e-4, 210e9, force, n, binary=self.binary, timeout=30.0)
                    self.assertEqual(len(result.nodes), n + 1)
                    expected_tip = force * 2.0 / (210e9 * 1e-4) if force != 0.0 else 0.0
                    if force == 0.0:
                        self.assertEqual(result.tip_displacement_m, 0.0)
                        self.assertEqual(result.support_reaction_n, 0.0)
                    else:
                        self.assertLessEqual(
                            abs(result.tip_displacement_m - expected_tip),
                            1e-9 * abs(expected_tip),
                        )
                        self.assertLessEqual(
                            abs(result.support_reaction_n + force),
                            1e-9 * abs(force),
                        )

    def test_deterministic_results(self):
        a = solve(2.0, 1e-4, 210e9, 1000.0, 200, binary=self.binary, timeout=30.0)
        b = solve(2.0, 1e-4, 210e9, 1000.0, 200, binary=self.binary, timeout=30.0)
        self.assertEqual(a, b)

    def test_extreme_normal_cases_on_real_binary(self):
        cases = (
            (1e300, 1e300, 7e-24, 7e-24, 3, 1.0),
            (1e300, 1e300, 7e-24, 7e-24, 1000, 1.0),
            (1.0, 1.0, 1e307, 1e308, 8, 10.0),
            (1.0, 1.0, 1e307, -1e308, 8, -10.0),
            (MIN_NORMAL, 1.0, 1e-10, 1.0, 100, MIN_NORMAL / 1e-10),
        )
        for length, area, young, force, n, expected_tip in cases:
            with self.subTest(case=(length, area, young, force, n)):
                result = solve(length, area, young, force, n, binary=self.binary, timeout=30.0)
                self.assertLessEqual(
                    abs(result.tip_displacement_m - expected_tip),
                    1e-8 * abs(expected_tip),
                )

    def test_real_binary_solve_refusals(self):
        # Displacement overflows f64 -> exit 1 (SolveFailed).
        with self.assertRaises(SolveFailed) as ctx_disp:
            solve(1e10, 1.0, 1e-10, 1e300, 2, binary=self.binary, timeout=30.0)
        self.assertEqual(ctx_disp.exception.returncode, 1)

        # 2k overflows f64 for n > 1 -> exit 1 (SolveFailed).
        with self.assertRaises(SolveFailed) as ctx_stiff:
            solve(1.0, 1.0, 1e308, 1e300, 2, binary=self.binary, timeout=30.0)
        self.assertEqual(ctx_stiff.exception.returncode, 1)

    def test_real_binary_env_rejection(self):
        with mock.patch.dict(os.environ, {"CATORY_THREADS": "0"}, clear=False):
            with self.assertRaises(InputRejected) as ctx:
                Bar1D(2.0, 1e-4, 210e9, 1000.0, 4).solve(binary=self.binary, timeout=30.0)
        self.assertEqual(ctx.exception.returncode, 2)

    def test_example_script_runs(self):
        example = PACKAGE / "examples" / "bar_1d.py"
        env = dict(os.environ, PYTHONPATH=str(PACKAGE), CATORY_BAR=str(self.binary))
        with tempfile.TemporaryDirectory(prefix="catory-bar-vtu-") as tmp:
            vtu = Path(tmp) / "bar_1d.vtu"
            done = subprocess.run(
                [sys.executable, "-W", "error", str(example), str(vtu)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("tip displacement:", done.stdout)
            self.assertIn("-1000", done.stdout)
            piece = ET.parse(vtu).find("./UnstructuredGrid/Piece")
            self.assertIsNotNone(piece)
            assert piece is not None
            self.assertEqual(int(piece.attrib["NumberOfPoints"]), 5)
            self.assertEqual(int(piece.attrib["NumberOfCells"]), 4)


if __name__ == "__main__":
    unittest.main()
