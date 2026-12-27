from fractions import Fraction
import unittest
from unittest.mock import patch

import measure


class Cycle(unittest.TestCase):
    def test_exact_thresholds(self):
        self.assertEqual(measure.reference(Fraction(10, 3))[:4], (Fraction(2, 3), 1, 0, 0))
        self.assertEqual(measure.reference(Fraction(10))[:4], (1, 1, 0, 10))
        self.assertEqual(measure.reference(Fraction(15))[2:], (5, 15, -10, 5))

    def test_closed_cycle(self):
        for level in measure.study()["levels"]:
            rows = level["steps"]
            self.assertEqual(len(rows), 13)
            for i in (0, 10, 12):
                self.assertLess(abs(rows[i]["integrated_work_J"]), 1e-15)
            self.assertAlmostEqual(rows[5]["integrated_work_J"], 5e-6, delta=1e-15)
            self.assertEqual(rows[11]["stop_forces_N"], [0, 0])

    def test_corrupt_output(self):
        real = measure.run_ok
        for field, key, value in (("elements", "force", 42.), ("nodes", "u", float("nan")),
                                  ("stops", "status", "open"), ("stops", "force", -1.),
                                  ("stops", "clearance", 1.), (None, "stored_energy", 0.),
                                  (None, "reaction_left", 0.), (None, "elements", [])):
            def corrupt(model):
                steps = real(model)
                row = steps[5]
                (row[field][0] if field else row)[key] = value
                return steps
            with self.subTest(key=key), patch.object(measure, "run_ok", corrupt):
                with self.assertRaises(ValueError):
                    measure.measure(2)

    def test_missing_transition(self):
        with patch.object(measure, "PATH", (Fraction(0), Fraction(6))):
            with self.assertRaisesRegex(ValueError, "missing threshold"):
                measure.measure(1)
