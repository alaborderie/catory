"""Slow numerical regression for the Ep134 load drop, without experimental data."""

import math
import unittest

from bending_path import simulate

# Same dimensions as the Ep134 run in README.md, in metres.
GEOMETRY = dict(length=.35, height=.101, span=.25, thickness=.0502,
                notch_width=.002, notch_depth=.0507)


def fracture_energy(case, damage):
    """Integrate the T3 surface functional with edge-midpoint quadrature."""
    gc, ell, _ = case["at2"]
    points = case["points"]
    terms = []
    for a, b, c in case["cells"]:
        x, y = points[a]
        bx, by = points[b][0] - x, points[b][1] - y
        cx, cy = points[c][0] - x, points[c][1] - y
        det = bx * cy - by * cx
        da, db, dc = damage[a], damage[b], damage[c]
        dx = ((db - da) * cy - (dc - da) * by) / det
        dy = ((dc - da) * bx - (db - da) * cx) / det
        mean_square = ((da + db)**2 + (db + dc)**2 + (dc + da)**2) / 12
        terms.append(abs(det) / 2 * (mean_square / ell + ell * (dx*dx + dy*dy)))
    return math.fsum(terms) * GEOMETRY["thickness"] * gc / 2


class Transition(unittest.TestCase):
    def check_path(self, case):
        rows = case["history"]
        self.assertEqual(len(rows), 20)
        self.assertEqual(case["peak_sample"], 13)
        self.assertFalse(case["peak_at_boundary"])
        previous = [0.] * len(case["points"])
        work = last_force = 0.
        for i, row in enumerate(rows, 1):
            travel = i * 5e-6
            force = row["force_N"]
            self.assertAlmostEqual(row["travel_m"], travel, delta=1e-18)
            self.assertLessEqual(row["mechanical_residual"], 1e-10)
            self.assertLessEqual(row["damage_residual"], 1e-9)
            self.assertAlmostEqual(row["left_N"] + row["right_N"], force, delta=1e-5)
            self.assertAlmostEqual(row["elastic_J"], force * travel / 2, delta=1e-9)
            damage = row["damage"]
            self.assertEqual(len(damage), len(previous))
            self.assertTrue(all(lo <= d <= 1 for lo, d in zip(previous, damage)))
            fracture = fracture_energy(case, damage)
            self.assertAlmostEqual(row["fracture_J"], fracture, delta=1e-10)
            work += 2.5e-6 * (last_force + force)
            self.assertAlmostEqual(row["work_trapezoid_J"], work, delta=1e-12)
            self.assertAlmostEqual(row["work_gap_J"], work - row["elastic_J"] - fracture,
                                   delta=1e-10)
            previous, last_force = damage, force

        before, after = rows[13:15]
        self.assertAlmostEqual(before["force_N"], 5486.32, delta=1.)
        expected = 2289.22 if case["bilateral_loading"] else 2271.13
        self.assertAlmostEqual(after["force_N"], expected, delta=1.)
        self.assertLess(max(before["damage"]), .62)
        self.assertGreater(after["crown_damage"], .99)
        self.assertGreater(after["cmod_m"] - before["cmod_m"], 20e-6)
        stored = after["elastic_J"] + after["fracture_J"]
        if case["bilateral_loading"]:
            self.assertAlmostEqual(after["tensile_pad_N"], 500., delta=1.)
            self.assertAlmostEqual(after["work_gap_J"] / stored, .082214, delta=.0001)
            return
        self.assertAlmostEqual(after["work_gap_J"] / stored, .082393, delta=.0001)
        self.assertEqual(len(case["platen_nodes"]), 5)
        for k, row in enumerate(rows):
            self.assertEqual(row["tensile_pad_N"], 0.)
            pressures = row["pad_compression_N"]
            gaps = row["pad_gap_m"]
            self.assertEqual(len(pressures), 5)
            self.assertEqual(len(gaps), 5)
            self.assertAlmostEqual(math.fsum(pressures), row["force_N"], delta=1e-10)
            for i, (force, gap) in enumerate(zip(pressures, gaps)):
                if k < 14 or i in (0, 4):
                    self.assertGreater(force, 0.)
                    self.assertEqual(gap, 0.)
                else:
                    self.assertEqual(force, 0.)
                    self.assertGreater(gap, 0.)
        self.assertAlmostEqual(rows[-1]["force_N"], 1188.15, delta=1.)
        self.assertAlmostEqual(max(rows[-1]["pad_gap_m"]), 1.067e-6, delta=1e-9)

    def test_load_drop(self):
        self.run_path(False)

    def test_platen_lift(self):
        self.run_path(True)

    def run_path(self, unilateral):
        record = dict(specimen="Ep134", geometry_m=GEOMETRY, role="calibration",
                      source="geometry only")
        for direct in (True, False):
            with self.subTest(direct=direct):
                case = simulate(record, h=.01, width=.02, travel=100e-6, steps=20,
                                gc=100., binary=None, direct=direct, timeout=300.,
                                unilateral=unilateral)
                self.assertEqual(case["bilateral_loading"], not unilateral)
                self.check_path(case)


if __name__ == "__main__":
    unittest.main()
