"""Checks of the checkers on hand-computed data. No solver is involved.

These pass without any executable:  python3 -m unittest discover -s tests -p 'test_harness.py'
"""

from __future__ import annotations

import subprocess
import unittest

from bar_checks import check_rejection, check_success

# L=2 m, A=1e-4 m2, E=200 GPa, F=1000 N, n=2.
# EA = 2e7 N, so u(1 m) = 5e-5 m and u(2 m) = 1e-4 m.
PARAMS = (2.0, 1e-4, 200e9, 1000.0, 2)
GOOD = "0 0 0 -1000\n1 1 5e-05 0\n2 2.0 0.0001 1e-12\n"


def done(stdout="", stderr="", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class SuccessChecker(unittest.TestCase):
    def test_accepts_known_solution(self):
        check_success(done(GOOD), *PARAMS)

    def test_accepts_compression(self):
        stdout = "0 0 0 1000\n1 1 -5e-05 0\n2 2 -1e-4 0\n"
        check_success(done(stdout), 2.0, 1e-4, 200e9, -1000.0, 2)

    def test_accepts_zero_force(self):
        check_success(done("0 0 0 -0.0\n1 2 0 0\n"), 2.0, 1e-4, 200e9, 0.0, 1)

    def test_rejects_wrong_output(self):
        wrong = {
            "empty": "",
            "header": "index x u r\n" + GOOD,
            "no final newline": GOOD[:-1],
            "blank line": GOOD + "\n",
            "missing node": "0 0 0 -1000\n2 2 1e-4 0\n",
            "one-based index": "1 0 0 -1000\n2 1 5e-05 0\n3 2 1e-4 0\n",
            "extra field": GOOD.replace("-1000\n", "-1000 0\n"),
            "comma separator": GOOD.replace(" ", ","),
            "position": GOOD.replace("1 1 ", "1 1.001 "),
            "displacement 1e-6 off": GOOD.replace("5e-05", "5.000005e-05"),
            "truncated digits": GOOD.replace("5e-05", "0.000000"),
            "reaction sign": GOOD.replace("-1000", "1000"),
            "free residual": GOOD.replace("5e-05 0", "5e-05 1e-3"),
            "nan": GOOD.replace("5e-05", "nan"),
            "inf": GOOD.replace("5e-05", "inf"),
        }
        for name, stdout in wrong.items():
            with self.subTest(name), self.assertRaises(AssertionError):
                check_success(done(stdout), *PARAMS)

    def test_rejects_failed_process(self):
        with self.assertRaises(AssertionError):
            check_success(done(GOOD, "boom", 1), *PARAMS)

    def test_zero_force_is_exact(self):
        with self.assertRaises(AssertionError):
            check_success(done("0 0 0 0\n1 2 1e-30 0\n"), 2.0, 1e-4, 200e9, 0.0, 1)


class RejectionChecker(unittest.TestCase):
    def test_accepts_clean_refusal(self):
        check_rejection(done(stderr="error: n must be >= 1\n", code=2))

    def test_rejects_anything_else(self):
        wrong = {
            "success": done(GOOD),
            "signal": done(stderr="crash", code=-11),
            "silent": done(code=1),
            "partial data": done("0 0 0 0\n", "error", 1),
        }
        for name, result in wrong.items():
            with self.subTest(name), self.assertRaises(AssertionError):
                check_rejection(result)


if __name__ == "__main__":
    unittest.main()
