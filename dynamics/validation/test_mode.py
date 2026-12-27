"""Cross-check modal predictions against element identities, without a solver."""
import math
import unittest

import mode as m


class Mode(unittest.TestCase):
    def test_equilibrium_energy_and_momentum(self):
        for n in (1, 2, 7, 32):
            h = m.LENGTH / n
            mass = m.DENSITY * m.AREA * h
            k = m.YOUNG * m.AREA / h
            for step in (0, 1, 9, 40):
                u, v, a, reaction, energy = m.predicted_state(n, m.PERIOD / 40, step)
                residual = [0.] * (n + 1)
                total = momentum_rate = 0.
                for i in range(n):
                    j = i + 1
                    force = k * (u[j] - u[i])
                    residual[i] += mass * (2*a[i] + a[j]) / 6 - force
                    residual[j] += mass * (a[i] + 2*a[j]) / 6 + force
                    momentum_rate += mass * (a[i] + a[j]) / 2
                    total += .5 * force * (u[j] - u[i])
                    total += mass * (v[i]**2 + v[i]*v[j] + v[j]**2) / 6
                self.assertLess(max(map(abs, residual[1:])), 1e-9)
                self.assertAlmostEqual(residual[0], reaction, delta=1e-10)
                self.assertAlmostEqual(momentum_rate, reaction, delta=1e-9)
                self.assertAlmostEqual(total, energy, delta=1e-14)

    def test_separate_space_and_time_orders(self):
        self.assertAlmostEqual(m.PERIOD, .0016)
        spatial, temporal = [], []
        for n in (8, 16, 32, 64):
            _, omega_h, _ = m.mode(n)
            spatial.append(omega_h / m.OMEGA - 1)
            dt = 2 * math.pi / (n * omega_h)
            temporal.append(1 - 2 * math.atan(omega_h * dt / 2) / (dt * omega_h))
        for errors in (spatial, temporal):
            self.assertTrue(all(x > 0 for x in errors))
            self.assertAlmostEqual(math.log2(errors[-2] / errors[-1]), 2, delta=.01)
