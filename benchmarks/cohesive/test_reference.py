from fractions import Fraction as Q
import unittest

from reference import cycle, paths


class CohesiveReference(unittest.TestCase):
    def test_subdivision(self):
        for parts in (2, 4, 8, 16, 32, 64):
            self.assertEqual(cycle(parts)[::parts], cycle(1))
        for bad in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                cycle(bad)

    def test_envelope_and_unloading(self):
        for name, rows in paths().items():
            with self.subTest(path=name):
                peak = 0
                for d, opening, force, damage, loss, work in rows:
                    peak = max(peak, opening)
                    self.assertEqual(d, opening + Q(force, 10))
                    self.assertEqual(force, (1 - damage) * 100 * opening)
                    self.assertEqual(work, Q(force * d, 2) + loss)
                    self.assertEqual(loss, min(500000, max(0, Q(500000 * (peak - 10), 990))))
                    if opening == peak and 10 <= opening <= 1000:
                        self.assertEqual(force, Q(1000 * (1000 - opening), 990))
                self.assertEqual(rows[-1][3:], (1, 500000, 500000))

    def test_trapezoid_requires_breakpoints(self):
        for name, rows in paths().items():
            total = sum(Q(b[0] - a[0], 2) * (a[2] + b[2]) for a, b in zip(rows, rows[1:]))
            if name in ("jump_to_failure", "partial_reloads"):
                self.assertNotEqual(total, 500000)
            else:
                self.assertEqual(total, 500000)
