"""Bounded offline checks. The full witness integrations belong to the CLI."""

import unittest
from fractions import Fraction as F

if __package__:
    from . import bracket_verifier as bv
else:
    import bracket_verifier as bv


KNOTS = [0, F(1, 2), F(2, 3), 1]
LOW, HIGH = F("14605.65"), F("14665.05")


def tension(relaxed=False):
    slope = -bv.nu / bv.b if relaxed else F(0)
    return [({(1, 0): 1}, {(0, 0): slope*c, (0, 1): slope}) for c in KNOTS[:-1]]


def axial():
    return [bv.airy_stress(phi) for phi in ({}, {}, {(0, 2): F(3, 2)})]


class WitnessTests(unittest.TestCase):
    def test_model(self):
        self.assertEqual(bv.verify_model_conformity(), dict(
            b=F(16, 3), a=F(2, 3), h=F(1, 2), t_net=F(49, 500),
            F_SCALE=22050, STEEL_RATIO=F(1, 7)))

    def test_fixtures(self):
        for kind, count, expected in (
            ("lower", 245, "961ee6b87e489d05f210d8a3dfd4916cb7e4df49dacd8041e98641f77a6c6993"),
            ("upper", 408, "716245a6ad1574b5f651440a0d09a6526d08741dfe0f98e6a6ee216e0133c688"),
        ):
            values, digest = bv.read_fixture(kind)
            self.assertEqual(digest, expected)
            self.assertEqual(len(values), count)
            self.assertTrue(all(type(x) is int for x in values))
            self.assertEqual(len(bv.basis(kind)), count)

    def test_analytical(self):
        self.assertEqual(bv.verify_upper_polys(KNOTS, tension(True)), 25200)
        self.assertEqual(bv.verify_upper_polys(KNOTS, tension()), F("26118.75"))
        self.assertEqual(bv.verify_lower_polys(KNOTS, axial()), 7350)

    def test_strip_expansion(self):
        term = (((0, 1),), bv.shape((F(1, 4), 2, 1)), 2)
        knots, fields = bv.expand_strips("lower", [term], [5_000_000_000])
        self.assertEqual(knots, [0, F(1, 4), *KNOTS[1:]])
        self.assertEqual(fields[0], {})
        self.assertEqual(fields[1], {(0, 2): F(1, 2)})
        self.assertEqual(fields[2], {(0, 0): F(1, 32), (0, 1): F(1, 4),
                                     (0, 2): F(1, 2)})
        self.assertEqual(bv.integrate_strip_product({(2, 1): F(2, 3)},
                                                   {(3, 2): 3}, F(1, 2)), F(1, 192))

    def test_interior_trace(self):
        fields = tension()
        u = fields[-1][0]
        u.update({(1, 1): F(1, 3), (1, 2): -1})
        for z in (0, F(1, 3)):
            self.assertEqual(bv.eval_s(u, z), {1: 1})
        with self.assertRaisesRegex(ValueError, "driven trace"):
            bv.verify_upper_polys(KNOTS, fields)

    def test_displacements(self):
        fields = tension()
        fields[0][0][0, 0] = 1
        with self.assertRaisesRegex(ValueError, "left displacement"):
            bv.verify_upper_polys(KNOTS, fields)
        for mode in (0, 1):
            fields = tension()
            fields[1][mode][1, 0] = 2
            with self.assertRaisesRegex(ValueError, "displacement jump"):
                bv.verify_upper_polys(KNOTS, fields)

    def test_tractions_and_balance(self):
        for strip, component, monomial, error in (
            (0, 1, (0, 0), "bottom traction"),
            (2, 1, (0, 1), "vertical equilibrium"),
            (1, 1, (0, 0), "normal jump"),
            (0, 0, (0, 0), "undriven traction"),
            (2, 0, (0, 0), "unit normalization"),
            (2, 0, (1, 0), "axial equilibrium"),
        ):
            fields = axial()
            fields[strip][component][monomial] = 1
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                bv.verify_lower_polys(KNOTS, fields)

    def test_shear_and_top(self):
        for phi, error in (
            ({(1, 1): 1}, "end shear"),
            ({(2, 1): F(1, 2), (3, 1): F(-1, 3)}, "shear jump"),
            ({(2, 2): F(1, 2), (3, 2): F(-1, 3)}, "top traction"),
        ):
            fields = axial()
            for field, change in zip(fields[-1], bv.airy_stress(phi)):
                bv.add_scaled(field, change, 1)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                bv.verify_lower_polys(KNOTS, fields)

    def test_bar(self):
        jump = {1: 3, 2: -3}
        force = bv.bar_force(jump)
        self.assertEqual(force, {0: bv.b/2, 2: -3*bv.b/2, 3: bv.b})
        bv.verify_bar(force, jump)
        with self.assertRaisesRegex(ValueError, "bar end force"):
            bv.verify_bar({0: 1}, {})
        with self.assertRaisesRegex(ValueError, "bar equilibrium"):
            bv.verify_bar({}, jump)

    def test_reactions(self):
        result = bv.check_conforming_reaction(14550, LOW, HIGH)
        self.assertTrue(result["conformity_anomaly"])
        self.assertEqual(result["accuracy"], "pass")
        self.assertEqual(result["conformity"], "contradiction")
        self.assertEqual(result["verdict"], "contradiction")
        result = bv.check_conforming_reaction(F("16324.7903"), LOW, HIGH)
        self.assertFalse(result["conformity_anomaly"])
        self.assertEqual(result["gap_percent"], ("11.31", "11.78"))
        self.assertEqual(result["accuracy"], "fail")

    def test_intervals(self):
        for p, q, conformity, accuracy, verdict in (
            (14600, 14620, "undecided", "pass", "undecided"),
            (LOW, LOW*F(101, 100), "pass", "pass", "conditional_pass"),
            (HIGH, HIGH*F(101, 100), "pass", "undecided", "undecided"),
            (15000, 15001, "pass", "fail", "fail"),
            (14000, 14001, "contradiction", "fail", "contradiction"),
            (LOW*F(99, 100), 14500, "contradiction", "undecided", "contradiction"),
        ):
            with self.subTest(p=p, q=q):
                result = bv.compare_intervals(p, q, LOW, HIGH)
                self.assertEqual((result["conformity"], result["accuracy"], result["verdict"]),
                                 (conformity, accuracy, verdict))
        for args in ((2, 1, LOW, HIGH), (1, 2, 0, HIGH), (1.0, 2, LOW, HIGH)):
            with self.assertRaises(ValueError):
                bv.compare_intervals(*args)


if __name__ == "__main__":
    unittest.main()
