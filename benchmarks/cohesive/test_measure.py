import unittest
from unittest.mock import patch

import measure


class MeasuredPaths(unittest.TestCase):
    def test_all_histories(self):
        levels = measure.study()["levels"]
        self.assertEqual([level["sections"] for level in levels], [2, 8, 32])
        for level in levels:
            rows = level["paths"]
            self.assertEqual(sum(r["steps"] for r in rows.values()), 2065)
            for path in rows.values():
                self.assertAlmostEqual(path["final_dissipation_J"], .5, delta=1e-10)
            after = rows["jump_to_failure"]["history"][-1]
            self.assertEqual(after["force_N"], 0.)
            self.assertEqual(after["opening_m"], after["displacement_m"])

    def test_complete_fracture_uses_total_extension(self):
        for step in measure.simulate([(0,), (1150,), (935/32,), (1151,)], 16)[1:]:
            self.assertEqual(step["opening_m"], step["displacement_m"])
            self.assertEqual(step["force_N"], 0.)
            self.assertEqual(step["residual_N"], 0.)

    def test_reject_inconsistent_reports(self):
        rows = measure.paths()["midpoint"]
        original = measure.simulate
        for group, key, value in (("interface", "force_N", 0.),
                                  ("interface", "traction_Pa", float("inf")),
                                  ("interface", "damage", 0.),
                                  ("interface", "cumulative_dissipation_J", 0.),
                                  ("sections", "stored_energy_J", 1.),
                                  ("nodes", "node", 2),
                                  (None, "exact_work_J", 0.),
                                  (None, "step_dissipation_J", -1.)):
            def broken(model, parts):
                steps = original(model, parts)
                target = steps[3]
                if group:
                    target = target[group] if group == "interface" else target[group][0]
                target[key] = value
                return steps
            with self.subTest(key=key), patch.object(measure, "simulate", broken):
                with self.assertRaises(ValueError):
                    measure.measure(rows, 1)
