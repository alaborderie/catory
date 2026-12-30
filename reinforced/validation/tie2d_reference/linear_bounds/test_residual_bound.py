"""Analytical checks on regular grids, without solving for displacements."""

import unittest
from fractions import Fraction as Q

if __package__:
    from . import residual_bound as rb
else:
    import residual_bound as rb


def nodes(n, m):
    for j in range(m + 1):
        for i in range(n + 1):
            yield rb.L * i / n, rb.H * j / m


def tension(n, m):
    return [(rb.U * x / rb.L, -rb.NU * rb.U * y / rb.L)
            for x, y in nodes(n, m)]


def layouts():
    for n, m in ((4, 3), (12, 9), (36, 9), (12, 27)):
        for flip in (False, True):
            yield n, m, flip


class AssemblyTests(unittest.TestCase):
    def test_tension_full_and_partial_drive(self):
        for n, m, flip in layouts():
            with self.subTest(n=n, m=m, flip=flip):
                values = tension(n, m)
                forces, work = rb.assemble_ideal(n, m, flip, values)
                self.assertEqual(work, Q("1.008"))
                self.assertEqual(work / 2, Q("0.504"))
                self.assertEqual(sum(fx for fx, _ in forces[n::n+1]), 25200)
                # The concrete contributes 22050 N. Each bar row takes
                # half the 3150 N steel force at the end of the tie.
                for k, (fx, fy) in enumerate(forces):
                    j, i = divmod(k, n + 1)
                    end = Q(22050, m) * (Q(1, 2) if j in (0, m) else 1)
                    if j in (m // 2, m // 2 + 1):
                        end += 1575
                    self.assertEqual(fx, end * ((i == n) - (i == 0)))
                    self.assertEqual(fy, 0)

                result = rb.enclosure(n, m, flip, values)
                right = [fx for fx, _ in forces[n::n+1]]
                free = right[:2*m//3]
                self.assertEqual(result["reaction"], 25200 - sum(free))
                self.assertEqual(result["max_free_residual"], max(free))
                self.assertEqual(result["D"], rb.sensitivity_bounds(n, m)["X"] * sum(free))
                self.assertLessEqual(result["lo"], result["hi"])
                self.assertEqual(result["hi"], work / rb.U)
                self.assertFalse(result["drive_adjusted"])

    def test_rigid_modes(self):
        omega = Q(3, 17)
        for n, m, flip in layouts():
            with self.subTest(n=n, m=m, flip=flip):
                rotation = [(-omega * y, omega * x) for x, y in nodes(n, m)]
                translation = [("1/3", -2)] * len(rotation)
                for values in (translation, rotation):
                    forces, work = rb.assemble_ideal(n, m, flip, values)
                    self.assertEqual(work, 0)
                    self.assertTrue(all(fx == fy == 0 for fx, fy in forces))

    def test_shear_has_only_concrete_boundary_tractions(self):
        gamma = Q(1, 10000)
        tau = Q(1_250_000)
        self.assertEqual(tau, rb.EC * gamma / (2 * (1 + rb.NU)))
        for n, m, flip in layouts():
            with self.subTest(n=n, m=m, flip=flip):
                values = [(gamma * y, 0) for x, y in nodes(n, m)]
                forces, work = rb.assemble_ideal(n, m, flip, values)
                self.assertEqual(work, tau * gamma * rb.T * rb.L * rb.H)
                for k, (fx, fy) in enumerate(forces):
                    j, i = divmod(k, n + 1)
                    width = rb.L / n / (2 if i in (0, n) else 1)
                    height = rb.H / m / (2 if j in (0, m) else 1)
                    self.assertEqual(fx, tau * rb.T * width * ((j == m) - (j == 0)))
                    self.assertEqual(fy, tau * rb.T * height * ((i == n) - (i == 0)))

    def test_reflected_interior_perturbation(self):
        for n, m, flip in layouts():
            if flip:
                continue
            with self.subTest(n=n, m=m):
                # Reflect about mid-height, removing the rigid vertical shift.
                # The perturbation cannot reach the drive or the anchor.
                results = []
                for reverse in (False, True):
                    trial = tension(n, m)
                    row = m - 1 if reverse else 1
                    k = row * (n + 1) + 2
                    u, v = trial[k]
                    trial[k] = (u + rb.U / 7, v + (-1 if reverse else 1) * rb.U / 9)
                    results.append(rb.enclosure(n, m, reverse, trial))
                self.assertGreater(results[0]["work"], Q("1.008"))
                for key in ("work", "reaction", "D", "lo", "hi"):
                    self.assertEqual(results[0][key], results[1][key], key)

    def test_binary64_drive_adjustment_is_explicit(self):
        values = tension(4, 3)
        exact = rb.enclosure(4, 3, False, values)
        values[-1] = (float(rb.U), values[-1][1])
        rounded = rb.enclosure(4, 3, False, values)
        self.assertTrue(rounded["drive_adjusted"])
        self.assertEqual(rounded, dict(exact, drive_adjusted=True))
        self.assertIsInstance(values[-1][0], float)


class BoundTests(unittest.TestCase):
    def test_sqrt_rounds_up_by_less_than_one_unit(self):
        for q in (Q(0), Q(1, 4), Q(2), Q(1, 3), Q(1, 10**30), Q(10**40 + 1)):
            r = rb.sqrt_upper(q)
            self.assertIsInstance(r, Q)
            self.assertGreaterEqual(r, 0)
            self.assertGreaterEqual(r**2, q)
            if r:
                self.assertLess((r - Q(1, 10**12))**2, q)
        self.assertEqual(rb.sqrt_upper(Q(17, 16), 0), 2)
        with self.assertRaises(ValueError):
            rb.sqrt_upper(Q(-1))

    def test_sensitivity(self):
        bounds = rb.sensitivity_bounds(36, 27)
        self.assertEqual(bounds["free_x"], 998)
        self.assertEqual(bounds["free_y"], 1035)
        self.assertLessEqual(bounds["C"], 100514)
        self.assertEqual(bounds["C"], 998 * bounds["X"] + 1035 * bounds["Y"])

    def test_steel_caps(self):
        for n, m, direct, diff in (
            (4, 3, "35.288", "40.199"),
            (12, 9, "91.012", "87.098"),
            (36, 27, "204.499", "182.612"),
            (36, 9, "157.637", "143.172"),
            (12, 27, "118.068", "109.869"),
        ):
            with self.subTest(n=n, m=m):
                caps = rb.regular_steel_stress_bound(n, m)
                self.assertEqual(caps["R_min_upper_third"], 7350)
                self.assertEqual(caps["sigma_direct_mpa"], Q(direct))
                self.assertEqual(caps["sigma_diff_mpa"], Q(diff))
                for key in ("sigma_direct", "sigma_diff"):
                    stress = caps[key]
                    self.assertLess(stress, 500_000_000)
                    for fy in (stress, stress - 1):
                        with self.assertRaises(ValueError):
                            rb.regular_steel_stress_bound(n, m, fy=fy)


class RefusalTests(unittest.TestCase):
    def test_prescribed_values(self):
        delta = Q(1, 10**30)
        for k, axis, value in ((5, 0, delta), (0, 1, -delta),
                               (14, 0, rb.U + delta), (19, 0, 0)):
            with self.subTest(k=k, axis=axis):
                values = tension(4, 3)
                values[k] = list(values[k])
                values[k][axis] = value
                with self.assertRaises(ValueError):
                    rb.enclosure(4, 3, True, values)

    def test_invalid_inputs(self):
        for evaluate in (rb.assemble_ideal, rb.enclosure):
            for scalar in (False, True, float("nan"), float("inf"), float("-inf")):
                values = tension(4, 3)
                values[6] = (scalar, 0)
                with self.assertRaises((ValueError, TypeError)):
                    evaluate(4, 3, False, values)
            with self.assertRaises(ValueError):
                evaluate(4, 3, True, tension(4, 3)[:-1])
            with self.assertRaises(TypeError):
                evaluate(4, 3, 1, tension(4, 3))
        for grid in ((0, 3), (1, 1), (4, 6), (4, 5), (True, 3)):
            for bound in (rb.sensitivity_bounds, rb.regular_steel_stress_bound):
                with self.assertRaises((ValueError, TypeError)):
                    bound(*grid)


if __name__ == "__main__":
    unittest.main()
