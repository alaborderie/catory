"""Offline identities and refusal cases for the pinned fan fixture."""

import hashlib
import json
import unittest
from fractions import Fraction as F
from pathlib import Path

if __package__:
    from . import exact_eval as ev
else:
    import exact_eval as ev


class ExactEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = Path(__file__).with_name("data").joinpath("fan.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != ev.FAN_SHA256:
            raise ValueError("unexpected fan fixture digest")
        X, Y, P, T, ux, uy = json.loads(raw)
        cls.mesh = X, Y, P, T
        cls.u = [ev.U * z / 10**12 for z in ux]
        cls.v = [ev.U * z / 10**12 for z in uy]

    def check_equilibrium(self, result):
        fx, fy = result["Fx"], result["Fy"]
        self.assertEqual(sum(fx), 0)
        self.assertEqual(sum(fy), 0)
        self.assertEqual(sum(x * fy[i] - y * fx[i]
                             for i, (x, y) in enumerate(self.mesh[2])), 0)

    def test_path_weights(self):
        result = ev.compute_path_weights(*self.mesh)
        self.assertEqual(result["start"], 3)
        self.assertEqual(result["free_dofs"], 4577)
        self.assertEqual(len(result["weights_micro"]), 2307)
        self.assertGreater(min(result["weights_micro"]), 0)
        self.assertLessEqual(result["sum_weight_micro"], 160233940)

    def test_affine_tension_and_rigid_modes_and_shear(self):
        X, Y, P, _ = self.mesh
        u = [ev.U * x / X for x, y in P]
        v = [-ev.NU * ev.U * y / X for x, y in P]
        tension = ev.assemble_fan_exact(*self.mesh, u, v)
        self.check_equilibrium(tension)
        self.assertEqual(tension["work"] / ev.U, 25200)
        self.assertEqual(tension["max_abs_steel_stress_Pa"], 10_500_000)
        self.assertEqual(tension["sigma_s"], [10_500_000] * 71)

        gamma = F(1, 1000)
        shear_u = [gamma * y / ev.SCALE_DEN for x, y in P]
        for name, u, v in (
            ("translation", [F(1, 7)] * len(P), [F(-1, 11)] * len(P)),
            ("rotation", shear_u, [-gamma * x / ev.SCALE_DEN for x, y in P]),
        ):
            with self.subTest(mode=name):
                rigid = ev.assemble_fan_exact(*self.mesh, u, v)
                self.assertEqual(rigid["work"], 0)
                self.assertFalse(any(rigid["Fx"]))
                self.assertFalse(any(rigid["Fy"]))
                self.assertEqual(rigid["max_abs_steel_stress_Pa"], 0)

        shear = ev.assemble_fan_exact(*self.mesh, shear_u, [0] * len(P))
        self.check_equilibrium(shear)
        self.assertEqual(shear["max_abs_steel_stress_Pa"], 0)
        area = F(X * Y, ev.SCALE_DEN**2)
        modulus = ev.EC / (2 * (1 + ev.NU))
        self.assertEqual(shear["work"] / 2, modulus * ev.T_NET * area * gamma**2 / 2)

    def test_fan_trial_field(self):
        X, Y, P, _ = self.mesh
        forces = ev.assemble_fan_exact(*self.mesh, self.u, self.v)
        self.check_equilibrium(forces)
        weights = ev.compute_path_weights(*self.mesh)["weights_micro"]
        result = ev.enclose_raw_displacements(*self.mesh, self.u, self.v,
                                              weights_micro=weights)
        self.assertFalse(result["drive_adjusted"])
        self.assertLessEqual(result["Q"], F(1473034, 100))
        self.assertGreaterEqual(result["Q"], ev.LOT4_LOWER_N)
        self.assertEqual(result["Q"], forces["work"] / ev.U)
        self.assertEqual(result["hi"], result["Q"])
        self.assertEqual(result["lo"], result["Q"] - result["B"])
        self.assertEqual(result["energy_J"] * 2, forces["work"])
        residuals = []
        driven = 0
        for i, (x, y) in enumerate(P):
            if x == X and 3*y >= 2*Y:
                driven += forces["Fx"][i]
            elif x:
                residuals.append((weights[i], abs(forces["Fx"][i])))
            if x or y:
                residuals.append((weights[i], abs(forces["Fy"][i])))
        self.assertEqual(result["driven_x_ideal"], driven)
        self.assertEqual(result["max_free_residual_N"], max(r for w, r in residuals))
        self.assertEqual(result["B"], sum(w*r for w, r in residuals)**2 / (10**12 * ev.U))
        for key, sign in (("lo", -1), ("hi", 1)):
            printed = result[key + "_outward"]
            self.assertRegex(printed, r"^-?[0-9]+\.[0-9]{6}$")
            delta = sign * (F(printed) - result[key])
            self.assertGreaterEqual(delta, 0)
            self.assertLess(delta, F(1, 10**6))

    def test_support_and_drive_refusals(self):
        X, Y, P, _ = self.mesh
        left = next(i for i, (x, y) in enumerate(P) if not x and y)
        corner = next(i for i, (x, y) in enumerate(P) if not x and not y)
        right = next(i for i, (x, y) in enumerate(P) if x == X and 3*y >= 2*Y)
        tiny = F(1, 10**30)
        for axis, index, value in (
            (0, left, tiny), (1, corner, -tiny), (0, right, ev.U + tiny),
            (1, right, float("nan")), (1, right, float("inf")),
            (0, left, False), (1, left, "NaN"),
        ):
            with self.subTest(axis=axis, index=index, value=value):
                field = self.u.copy(), self.v.copy()
                field[axis][index] = value
                with self.assertRaises((ValueError, TypeError)):
                    ev.enclose_raw_displacements(*self.mesh, *field)
        for u, v in ((self.u[:-1], self.v), (self.u, self.v + [0])):
            with self.assertRaises(ValueError):
                ev.enclose_raw_displacements(*self.mesh, u, v)
        with self.assertRaises(ValueError):
            ev.enclose_raw_displacements(*self.mesh, self.u, self.v,
                                         weights_micro=[0] * len(P))

        u = self.u.copy()
        u[right] = float(ev.U)
        u[left] = "0.0"
        corrected = ev.enclose_raw_displacements(*self.mesh, u, self.v)
        self.assertTrue(corrected["drive_adjusted"])
        self.assertEqual(corrected["work_J"],
                         ev.assemble_fan_exact(*self.mesh, self.u, self.v)["work"])

    def test_two_interval_decision(self):
        for lo, hi, conformity, accuracy, verdict in (
            (14550, 14550, "contradiction", "pass", "contradiction"),
            (14600, 14620, "undecided", "pass", "undecided"),
            (F("14605.65"), F("14751.7065"), "pass", "pass", "conditional_pass"),
            (16324, 16325, "pass", "fail", "fail"),
            (14610, 14752, "pass", "undecided", "undecided"),
        ):
            with self.subTest(lo=lo, hi=hi):
                result = ev.evaluate_decision(lo, hi, ev.LOT4_LOWER_N, ev.LOT4_UPPER_N)
                self.assertEqual(result["conformity"], conformity)
                self.assertEqual(result["accuracy"], accuracy)
                self.assertEqual(result["verdict"], verdict)
