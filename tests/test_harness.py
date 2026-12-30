"""Checks of the checkers on hand-computed data. No solver is involved.

These pass without any executable:  python3 -m unittest discover -s tests -p 'test_harness.py'
"""

from __future__ import annotations

from fractions import Fraction
import subprocess
import sys
import unittest

from bar_checks import check_rejection, check_rows, check_success, parse_rows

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
            "crlf": GOOD.replace("\n", "\r\n"),
            "non-ascii digit": GOOD.replace("2 2.0", "\u0662 2.0"),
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

    @staticmethod
    def _exact_rows(length, area, young, force, n):
        q_len, q_area, q_young, q_force = map(Fraction, (length, area, young, force))
        rows = []
        for i in range(n + 1):
            x = q_len * i / n
            u = q_force * x / (q_area * q_young)
            r = -q_force if i == 0 else Fraction(0)
            rows.append((i, float(x), float(u), float(r)))
        return rows

    def test_accepts_extreme_off_scale_cases_without_false_rejection(self):
        # All 4 cases have exact u(L) = +/-1 while naive float intermediates
        # (F/E or E/L) underflow to 0 or overflow to inf.
        extreme_cases = (
            (1e200, 1e-200, 1e200, 1e-200, 2),
            (1e-200, 1e-200, 1e200, 1e200, 2),
            (1e200, 1e-200, 1e200, -1e-200, 2),
            (1e-200, 1e-200, 1e200, -1e200, 2),
        )
        for args in extreme_cases:
            with self.subTest(args=args):
                rows = self._exact_rows(*args)
                self.assertEqual(abs(rows[-1][2]), 1.0)
                check_rows(rows, *args)

    def test_accepts_extreme_stiffness_overflowing_f64(self):
        # k = E*A*n/L = 2e500 overflows f64, yet u(L) = 1e-300 and F = 1e200 are normal.
        args = (1e-100, 1e200, 1e200, 1e200, 2)
        rows = self._exact_rows(*args)
        check_rows(rows, *args)

    def test_rejects_rigid_offset_on_extreme_scale(self):
        args = (1.0, 1e200, 1e-200, 1e200, 2)
        wrong = [(i, x, u + 1e200, r) for i, x, u, r in self._exact_rows(*args)]
        with self.assertRaises(AssertionError):
            check_rows(wrong, *args)

    def test_rejects_alternating_displacement_oscillation_at_large_n(self):
        # Synthetic n=100000 witness: u_i = (i + 2*(i%2))/n gives axial force
        # oscillating between +3 N and -1 N under F = 1 N.
        n = 100_000
        bad = [(i, i / n, (i + 2 * (i % 2)) / n, -1.0 if i == 0 else 0.0)
               for i in range(n + 1)]
        with self.assertRaises(AssertionError):
            check_rows(bad, 1.0, 1.0, 1.0, 1.0, n)

    def test_rejects_small_oscillation_incompatible_with_residuals_at_large_n(self):
        # Even a 1e-3 N oscillation (well inside naive 2*n*tol_u*F) is rejected.
        n = 100_000
        delta = 1e-3 / n
        bad = [(i, i / n, i / n + (delta if i % 2 else 0.0), -1.0 if i == 0 else 0.0)
               for i in range(n + 1)]
        with self.assertRaises(AssertionError):
            check_rows(bad, 1.0, 1.0, 1.0, 1.0, n)

    def test_accepts_twelve_digit_rounded_solution_at_large_n(self):
        # A valid solver printing 12 significant digits must still pass at n=100000.
        n = 100_000
        rounded = [
            (i, float(f"{i / n:.12g}"), float(f"{i / n:.12g}"), -1.0 if i == 0 else 0.0)
            for i in range(n + 1)
        ]
        check_rows(rounded, 1.0, 1.0, 1.0, 1.0, n)

    def test_accepts_consistent_nonzero_iterative_residuals(self):
        # Consistent K u = f + r with small free residuals within tol_reaction.
        n = 4
        # k = 1, F = 1000, r = [-1000 + 1e-7, 1e-7, -1e-7, 0, -1e-7] -> sum(r)+F = 0
        r = [-1000.0 + 1e-7, 1e-7, -1e-7, 0.0, -1e-7]
        # Exact element forces N_e = -sum_{j<=e} r_j
        u = [0.0]
        cum = 0.0
        for e in range(n):
            cum += r[e]
            u.append(u[-1] - cum)
        rows = [(i, i / n, u[i], r[i]) for i in range(n + 1)]
        check_rows(rows, 1.0, 1.0, 0.25, 1000.0, n)

    def test_rejects_inconsistent_hardcoded_zero_residuals(self):
        # Same drifted u as above, but with residuals falsely hard-coded to exact [-F, 0, ...].
        n = 4
        r_true = [-1000.0 + 5e-7, 0.0, 0.0, 0.0, -5e-7]
        u = [0.0]
        cum = 0.0
        for e in range(n):
            cum += r_true[e]
            u.append(u[-1] - cum)
        fake_rows = [(i, i / n, u[i], -1000.0 if i == 0 else 0.0) for i in range(n + 1)]
        with self.assertRaises(AssertionError):
            check_rows(fake_rows, 1.0, 1.0, 0.25, 1000.0, n)

    def test_parse_rows_rejects_non_ascii(self):
        with self.assertRaises(AssertionError):
            parse_rows("0 0 0 0\n1 1 1 0\n".replace("1", "\u0661", 1))

    def test_parse_rows_rejects_huge_or_zero_padded_index_and_underflow_text(self):
        with self.assertRaises(AssertionError):
            parse_rows("9" * 5000 + " 0 0 0\n1 1 1 0\n")
        with self.assertRaises(AssertionError):
            parse_rows("00 0 0 -1000\n1 2 1e-4 0\n")
        with self.assertRaises(AssertionError):
            parse_rows("0 0 0 0\n1 2 1e-400 0\n")

    def test_rejects_small_rigid_offset_at_clamp(self):
        # Even a tiny rigid offset (below tol_u) violates u(0) = 0.
        n = 100
        d = 1e-10
        shifted = [(i, i / n, i / n + d, -1.0 if i == 0 else 0.0) for i in range(n + 1)]
        with self.assertRaises(AssertionError):
            check_rows(shifted, 1.0, 1.0, 1.0, 1.0, n)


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
