import unittest
from unittest.mock import patch

import work


class Work(unittest.TestCase):
    def test_derivatives(self):
        for force in (-1e7, 0., 2e7):
            a, b = [work.reference(force + delta) for delta in (-100, 100)]
            delta_d = b[0][-1] - a[0][-1]
            self.assertAlmostEqual((b[2] - a[2]) / delta_d, force, delta=.01)
            self.assertAlmostEqual(200 / delta_d, work.reference(force)[3], delta=.01)

    def test_ramps(self):
        for ramp in work.study()["ramps"]:
            first, last = ramp["levels"][0], ramp["levels"][-1]
            self.assertLess(last["relative_work_error"], 3e-6)
            self.assertGreater(first["relative_work_error"], last["relative_work_error"] * 4000)
            self.assertAlmostEqual(last["order"], 2., delta=1e-4)

    def test_corruption(self):
        real = work.simulate
        for group, key, value in ((None, "stored_energy_J", 0.), (None, "trapezoid_work_J", 0.),
                                  (None, "tangent_stiffness_N_m", 0.), (None, "reaction_left_N", 0.),
                                  ("elements", "force_N", 0.), ("elements", "stretch", float("nan")),
                                  ("nodes", "u_m", 1.), ("nodes", "node", 9)):
            def corrupt(displacements):
                steps = real(displacements)
                row = steps[-1]
                (row[group][0] if group else row)[key] = value
                return steps
            with self.subTest(key=key), patch.object(work, "simulate", corrupt):
                with self.assertRaises(ValueError):
                    work.measure(2e7, 4)

    def test_truncation(self):
        with patch.object(work, "simulate", return_value=[]):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                work.measure(-1e7, 4)
