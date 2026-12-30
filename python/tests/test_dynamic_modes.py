"""Spatial convergence of the first fixed-free bar mode at t = 0."""

import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

L = 1.0
A = 1e-4
E = 200e9
rho = 8000.0
U = 1e-5
k = math.pi / (2 * L)
omega = k * math.sqrt(E / rho)
R_ref = -E * A * U * k
a_tip_ref = -omega**2 * U
MESHES = (4, 8, 16, 32)


def _mode(n):
    h = L / n
    theta = k * h
    u = [U * math.sin(j * theta) for j in range(n + 1)]
    eigenvalue = (12 * (E / rho) * math.sin(theta / 2)**2
                  / (h**2 * (2 + math.cos(theta))))
    lumped = 4 * (E / rho) * math.sin(theta / 2)**2 / h**2
    return h, theta, u, eigenvalue, lumped


class ModeCase(unittest.TestCase):
    def assertConvergence(self, errors):
        for coarse, fine in zip(MESHES, MESHES[1:]):
            # A failed mesh subtest may have no positive errors to compare.
            if coarse not in errors or fine not in errors:
                continue
            with self.subTest(coarse=coarse, fine=fine):
                acc_order = math.log2(errors[coarse][0] / errors[fine][0])
                react_order = math.log2(errors[coarse][1] / errors[fine][1])
                self.assertGreaterEqual(acc_order, 1.9)
                self.assertLessEqual(acc_order, 2.1)
                self.assertGreaterEqual(react_order, 3.9)
                self.assertLessEqual(react_order, 4.1)


class AnalyticalMode(ModeCase):
    def test_element_products_and_rayleigh_quotient(self):
        errors = {}
        for n in MESHES:
            with self.subTest(n=n):
                h, theta, u, predicted, lumped = _mode(n)
                mass = rho * A * h
                stiffness = E * A / h
                mu = [0.0] * (n + 1)
                ku = [0.0] * (n + 1)
                for i in range(n):
                    mu[i] += mass * (2 * u[i] + u[i + 1]) / 6
                    mu[i + 1] += mass * (u[i] + 2 * u[i + 1]) / 6
                    tension = stiffness * (u[i + 1] - u[i])
                    ku[i] -= tension
                    ku[i + 1] += tension

                rayleigh = (math.fsum(x * f for x, f in zip(u, ku))
                            / math.fsum(x * m for x, m in zip(u, mu)))
                self.assertLess(abs(rayleigh / predicted - 1.0), 2e-14)
                for j in range(1, n + 1):
                    self.assertLess(abs(ku[j] - rayleigh * mu[j]), 1e-9,
                                    f"free node {j}")

                reaction = ku[0] - rayleigh * mu[0]
                ratio = 3 * math.sin(theta) / (theta * (2 + math.cos(theta)))
                self.assertLess(abs(reaction / R_ref - ratio), 1e-14)
                acc_err = rayleigh / omega**2 - 1.0
                react_err = 1.0 - reaction / R_ref
                self.assertGreater(acc_err, 0.0)
                self.assertGreater(react_err, 0.0)
                errors[n] = acc_err, react_err
                self.assertLess(lumped, omega**2)
                self.assertGreater(abs(ku[0] / R_ref - 1.0), 10 * react_err)
        self.assertConvergence(errors)


class DynamicBarMode(ModeCase):
    def test_initial_accelerations_and_support_reaction(self):
        errors = {}
        dt_s = 1e-5  # Only the initial state is requested.
        for n in MESHES:
            with self.subTest(n=n):
                h, theta, u_init, eigenvalue, lumped = _mode(n)
                bar = catory.DynamicBar([(h, A, E, rho)] * n)
                step = bar.history(
                    [0.0], dt_s, initial_displacements=u_init).initial_step
                self.assertEqual(step.time_s, 0.0)
                self.assertEqual(len(step.nodes), n + 1)
                self.assertEqual(step.nodes[0].displacement_m, 0.0)
                self.assertEqual(step.nodes[0].acceleration_m_s2, 0.0)
                for j, node in enumerate(step.nodes):
                    self.assertEqual(node.velocity_m_s, 0.0, f"node {j}")
                    self.assertAlmostEqual(
                        node.acceleration_m_s2, -eigenvalue * u_init[j],
                        delta=1e-9 * abs(a_tip_ref), msg=f"node {j}")

                expected = (-(E * A / h + eigenvalue * rho * A * h / 6.0)
                            * U * math.sin(theta))
                reaction = step.reaction_left_n
                self.assertAlmostEqual(reaction, expected,
                                       delta=1e-10 * abs(R_ref))
                tip = step.nodes[-1].acceleration_m_s2
                self.assertLess(tip, a_tip_ref)
                self.assertLess(a_tip_ref, 0.0)
                self.assertLess(R_ref, reaction)
                self.assertLess(reaction, 0.0)
                acc_err = tip / a_tip_ref - 1.0
                react_err = 1.0 - reaction / R_ref
                self.assertGreater(acc_err, 0.0)
                self.assertGreater(react_err, 0.0)
                errors[n] = acc_err, react_err

                measured_lambda = -tip / U
                self.assertLess(lumped, omega**2)
                self.assertGreater(measured_lambda, omega**2)
                self.assertGreater(abs(measured_lambda - lumped),
                                   abs(measured_lambda - omega**2))
                elastic = -(E * A / h) * U * math.sin(theta)
                self.assertGreater(abs(elastic / R_ref - 1.0), 10 * react_err)
                self.assertGreater(abs(reaction - elastic),
                                   10 * abs(reaction - R_ref))
        self.assertConvergence(errors)


if __name__ == "__main__":
    unittest.main()
