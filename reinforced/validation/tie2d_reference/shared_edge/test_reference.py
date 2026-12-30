"""Exact regression checks for the shared-edge tie."""

import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from . import reference
else:
    import reference


class SharedEdgeReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = reference.reference_table()
        cls.cases = {(c["count"], c["flip"], c["full"]): c for c in cls.table}

    def test_exact_balance_and_work(self):
        self.assertEqual(len(self.table), 12)
        self.assertEqual(set(self.cases), set(product(range(3), (False, True), (True, False))))
        imposed = Fraction(1, 25_000)
        for (count, flip, full), case in self.cases.items():
            with self.subTest(count=count, flip=flip, full=full):
                u, f = case["u"], case["f"]
                for vector in (u, f):
                    self.assertIsInstance(vector, tuple)
                    self.assertEqual(len(vector), 42)
                    self.assertTrue(all(isinstance(v, Fraction) for v in vector))
                for value in (case["R"], case["energy_total"], *case["bar_um"], *case["right_N"]):
                    self.assertIsInstance(value, Fraction)
                self.assertEqual(case["R_float"], float(round(case["R"], 12)))
                fixed = {0, 1, 6, 12, 18, 24, 30, 36}
                driven = (4, 10, 16, 22, 28, 34, 40) if full else (28, 34, 40)
                for k in fixed:
                    self.assertEqual(u[k], 0)
                for k in driven:
                    self.assertEqual(u[k], imposed)
                for k in set(range(42)) - fixed - set(driven):
                    self.assertEqual(f[k], 0)
                self.assertEqual(case["right_N"], tuple(f[k] for k in driven))
                self.assertEqual(case["R"], sum(case["right_N"]))
                self.assertEqual(
                    case["bar_um"],
                    ((u[20] - u[18]) * 10**6, (u[22] - u[20]) * 10**6),
                )
                self.assertEqual(sum(f[::2]), 0)
                self.assertEqual(sum(f[1::2]), 0)
                moment = sum(
                    Fraction(2 * (n % 3), 5) * f[2 * n + 1] - Fraction(n // 3, 40) * f[2 * n]
                    for n in range(21)
                )
                self.assertEqual(moment, 0)
                work = sum(u[k] * f[k] for k in range(42))
                self.assertEqual(work, imposed * case["R"])
                self.assertEqual(case["energy_total"], work / 2)

    def test_uniform_extension(self):
        for flip in (False, True):
            with self.subTest(flip=flip):
                case = self.cases[1, flip, True]
                self.assertEqual(case["R"], 25_200)
                self.assertEqual(case["energy_total"], Fraction(504, 1000))
                self.assertEqual(case["bar_um"], (20, 20))
                self.assertEqual(self.cases[0, flip, True]["R"], 22_050)
                self.assertEqual(self.cases[2, flip, True]["R"], 28_350)

    def test_upper_third_diagonals(self):
        expected = {False: Fraction("23741.05786659"), True: Fraction("23743.13872001")}
        for flip, target in expected.items():
            with self.subTest(flip=flip):
                case = self.cases[1, flip, False]
                self.assertLessEqual(abs(case["R"] - target), Fraction(1, 10**8))
                self.assertLess(case["right_N"][-1], 0)
        gap = abs(self.cases[1, True, False]["R"] - self.cases[1, False, False]["R"])
        self.assertGreater(gap, 2)
        self.assertEqual(reference.REACTION_REL_TOL, Fraction(1, 10**10))
        self.assertGreater(gap, 1000 * reference.REACTION_REL_TOL * 25_200)

    def test_upper_third_bar_mutations(self):
        for flip in (False, True):
            physical = self.cases[1, flip, False]["R"]
            for count in (0, 2):
                with self.subTest(flip=flip, count=count):
                    self.assertGreater(abs(self.cases[count, flip, False]["R"] - physical), 1000)

    def test_invalid_inputs(self):
        for count in (-1, 3):
            with self.subTest(count=count), self.assertRaises(ValueError):
                reference.solve_case(count, False, True)
        for args in ((True, False, True), (1.0, False, True), (1, 0, True), (1, False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                reference.solve_case(*args)


if __name__ == "__main__":
    unittest.main()
