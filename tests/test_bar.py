"""Black-box tests of the built ``bar`` executable.

Run after ``make bar``:  python3 -m unittest discover -s tests -v

CATORY_BAR overrides the executable (default: <repo>/build/bar). A missing
executable is an error, never a skip, so an unbuilt tree cannot look green.
"""

from __future__ import annotations

import os
import random
import resource
import signal
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from bar_checks import check_rejection, check_success, parse_rows

ROOT = Path(__file__).resolve().parent.parent
BAR = Path(os.environ.get("CATORY_BAR", ROOT / "build" / "bar")).resolve()

TIMEOUT_S = 30
# Protect the host from a runaway allocation or print loop. The same limits
# apply to every case, so a runtime that cannot live within them fails the
# nominal cases too instead of passing the refusal cases by accident.
LIMITS = ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_FSIZE, 16 << 20))

# name: (L_m, A_m2, E_Pa, F_N)
STEEL = ("2", "1e-4", "200e9", "1000")  # tip displacement 1e-4 m
CASES = {
    "traction": STEEL,
    "compression": ("2", "1e-4", "200e9", "-1000"),
    "unit_values": ("1", "1", "1", "1"),
    "micrometre_newton": ("1e-6", "1e-12", "1.7e11", "1e-6"),
    "civil_meganewton": ("1000", "2.5", "3e10", "-5e7"),
    "soft_elastomer": ("0.1", "1e-4", "1e6", "5"),
    "tiny_force": ("2", "1e-4", "200e9", "1e-12"),
    "huge_force": ("2", "1e2", "1e12", "1e12"),
    "scientific_notation": ("+2.0E0", "1.0e-04", "2E+11", "-1.5E+3"),
}


def _limit_child():
    for kind, value in LIMITS:
        try:
            resource.setrlimit(kind, (value, resource.getrlimit(kind)[1]))
        except (ValueError, OSError):  # not adjustable on this platform (macOS)
            pass


def run_bar(*args):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        done = subprocess.run(
            [str(BAR), *args],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            timeout=TIMEOUT_S,
            preexec_fn=_limit_child,
        )
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(
            done.args,
            done.returncode,
            out.read().decode("utf-8", "replace"),
            err.read().decode("utf-8", "replace"),
        )


class BarTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (BAR.is_file() and os.access(BAR, os.X_OK)):
            raise AssertionError(f"bar executable not found: {BAR} (run `make bar`)")

    def solve(self, params, n):
        result = run_bar(*params, str(n))
        check_success(result, *map(float, params), n)
        return result

    def refuse(self, *args):
        with self.subTest(args=args):
            check_rejection(run_bar(*args))


class AnalyticTests(BarTestCase):
    def test_cases_over_discretisations(self):
        for name, params in CASES.items():
            for n in (1, 2, 3, 7, 100):
                with self.subTest(case=name, n=n):
                    self.solve(params, n)

    def test_fine_meshes(self):
        for n in (1000, 10000):
            for name in ("traction", "compression"):
                with self.subTest(case=name, n=n):
                    self.solve(CASES[name], n)

    def test_zero_force(self):
        for force in ("0", "-0.0", "0e0"):
            for n in (1, 10):
                with self.subTest(force=force, n=n):
                    self.solve(("2", "1e-4", "200e9", force), n)

    def test_output_is_deterministic(self):
        self.assertEqual(self.solve(STEEL, 100).stdout, self.solve(STEEL, 100).stdout)


class RefusalTests(BarTestCase):
    def _replace(self, position, value):
        args = [*STEEL, "4"]
        args[position] = value
        return args

    def test_wrong_argument_count(self):
        self.refuse()
        self.refuse(*STEEL)
        self.refuse(*STEEL, "4", "extra")

    def test_unparsable_values(self):
        for position in range(5):
            for value in ("", "abc", "1x", "1,5", "1e", "1 2"):
                self.refuse(*self._replace(position, value))

    def test_non_finite_values(self):
        values = ("nan", "NaN", "inf", "-inf", "+Infinity", "1e400", "-1e400")
        for position in range(4):
            for value in values:
                self.refuse(*self._replace(position, value))

    def test_non_positive_physical_parameters(self):
        for position in range(3):  # L, A, E. F is signed.
            for value in ("0", "-0.0", "-1", "-2e-9", "1e-400"):
                self.refuse(*self._replace(position, value))

    def test_invalid_element_count(self):
        for value in ("0", "-1", "-100", "1.5", "nan", "inf"):
            self.refuse(*self._replace(4, value))

    def test_excessive_element_count(self):
        # 2**32+1 and 2**64+1 become 1 if silently truncated.
        sizes = (2**31 - 1, 2**32 + 1, 10**12, 2**63 - 1, 2**63, 2**64 + 1, 10**30)
        for n in sizes:
            self.refuse(*self._replace(4, str(n)))

    def test_unrepresentable_result(self):
        # Finite inputs, tip displacement 1e320 m: never print inf with exit 0.
        self.refuse("1e10", "1", "1e-10", "1e300", "2")
        self.refuse("1e10", "1", "1e-10", "-1e300", "2")


class FloatRangeTests(BarTestCase):
    """Values near the ends of binary64, where an intermediate can lose precision.

    The oracle is rational arithmetic: the float checker of ``bar_checks`` would
    itself overflow or underflow on these inputs.
    """

    def assert_exact(self, result, args):
        length, area, young, force = (Fraction(float(a)) for a in args[:4])
        n = int(args[4])
        self.assertEqual(result.returncode, 0, f"{args}: {result.stderr}")
        rows = parse_rows(result.stdout)
        self.assertEqual(len(rows), n + 1, args)
        previous = None
        for i, (_, x, u, _) in enumerate(rows):
            want_x = length * i / n
            want_u = force * want_x / (young * area)
            self.assertLessEqual(abs(Fraction(x) - want_x), want_x / 10**12, args)
            self.assertLessEqual(abs(Fraction(u) - want_u), abs(want_u) / 10**8, args)
            if previous is not None:
                self.assertGreater(x, previous, args)
            previous = x

    def check(self, *args):
        with self.subTest(args=args):
            self.assert_exact(run_bar(*args), args)

    def test_stiffness_survives_extreme_intermediates(self):
        self.check("1e300", "1e300", "7e-24", "7e-24", "1")  # E/L is subnormal
        self.check("1e300", "1e300", "7e-24", "7e-24", "3")
        self.check("1e-10", "1e-20", "1e300", "1e290", "2")  # E/L overflows
        self.check("1e-300", "1e-300", "3e8", "1", "4")

    def test_stiffness_above_half_of_f64_max_with_one_element(self):
        self.check("1", "1", "1e308", "1e300", "1")

    def test_load_near_f64_max(self):
        # F + k u overflows while u = F x / (E A) and the reaction -F do not.
        for force in ("1e308", "-1e308"):
            for n in (2, 3, 8):
                args = ("1", "1", "1e307", force, str(n))
                with self.subTest(args=args):
                    result = run_bar(*args)
                    self.assert_exact(result, args)
                    reactions = [row[3] for row in parse_rows(result.stdout)]
                    self.assertLessEqual(abs(reactions[0] + float(force)), 1e300, args)
                    self.assertLessEqual(max(map(abs, reactions[1:])), 1e300, args)

    def test_stiffness_sum_overflow_is_refused(self):
        # An interior node needs 2k.
        self.refuse("1", "1", "1e308", "1e300", "2")

    def test_unrepresentable_mesh(self):
        self.refuse("5e-324", "1e-20", "1e-20", "1", "2")

    def test_smallest_normal_length_gives_a_distinct_mesh(self):
        tiny = repr(sys.float_info.min)
        self.check(tiny, "1", "1e-10", "1", "1000")

    def test_subnormal_inputs(self):
        # 7e-324 is read as 4.9e-324: solving it would be 30 % off.
        self.refuse("1", "1", "1", "7e-324", "1")
        self.refuse("1", "1", "1", "-7e-324", "1")
        self.refuse("1", "1e300", "7e-324", "1e-23", "1")
        self.refuse("1", "7e-324", "1e300", "1e-23", "1")
        self.refuse("7e-324", "1", "1", "1", "1")

    def test_no_inaccurate_success_over_the_whole_range(self):
        draw = random.Random(1)
        solved = 0
        for _ in range(400):
            # E chosen so that k = E A n / L is mostly representable.
            a, l, k, u = (draw.uniform(-280, 280) for _ in range(4))
            e = k + l - a
            if not (-307 < e < 307 and -307 < k + u < 307):
                continue
            args = tuple(f"{draw.uniform(1, 9):.6f}e{int(p)}" for p in (l, a, e, k + u))
            args += (str(draw.choice((1, 2, 7))),)
            result = run_bar(*args)
            with self.subTest(args=args):
                if result.returncode == 0:
                    self.assert_exact(result, args)
                    solved += 1
                else:
                    check_rejection(result)
        self.assertGreater(solved, 100)


class OutputFailureTests(BarTestCase):
    ARGS = ("1", "1", "1", "1", "100000")

    @unittest.skipUnless(os.path.exists("/dev/full"), "no /dev/full on this platform")
    def test_full_device_is_reported(self):
        with open("/dev/full", "wb") as full:
            done = subprocess.run(
                [str(BAR), *self.ARGS], stdout=full, stderr=subprocess.PIPE, timeout=TIMEOUT_S
            )
        self.assertEqual(done.returncode, 1)
        self.assertIn(b"cannot write", done.stderr)

    def test_closed_pipe_ends_by_sigpipe(self):
        with subprocess.Popen(
            [str(BAR), *self.ARGS], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as child:
            child.stdout.readline()
            child.stdout.close()
            stderr = child.stderr.read()
            self.assertEqual(child.wait(TIMEOUT_S), -signal.SIGPIPE)
        self.assertEqual(stderr, b"")


if __name__ == "__main__":
    unittest.main()
