"""Backward Euler histories from the thermal executable."""

import math
import unittest
from fractions import Fraction

from test_thermal import model_text, run


def simplex(d, initial, dt, steps, offset=0, film=False):
    points = [tuple(int(i == j) for j in range(1, d + 1)) for i in range(d + 1)]
    films = [(range(1, d + 1), 2 / math.sqrt(d), offset + 10)] if film else []
    text = model_text(points, [range(d + 1)], {0: offset + 20} if film else {},
                      k=2, t=1, convections=films)
    return text + history(initial, dt, steps, offset)


def history(initial, dt, steps, offset=0):
    return f"capacity 12\ntransient {dt} {steps}\n" + "".join(
        f"initial_temperature {i} {offset + t}\n" for i, t in enumerate(initial, 1))


def modes(d):
    # The free block preserves the mean and zero-sum subspaces separately.
    v = Fraction(1, math.factorial(d))
    b = 2 * d * v
    m = 12 * v / ((d + 1) * (d + 2))
    dt = Fraction(1, 4)
    mean, swing = 30, 6
    for _ in range(4):
        old = mean
        mean = 15 + (old - 15) * (d + 1) * m / ((d + 1) * m + dt * 4 * v)
        swing *= m / (m + dt * (2 * v + b / (d * (d + 1))))
        reaction = d * (m * (mean - old) / dt + 2 * v * (20 - mean))
        storage = 12 * v * d * (mean - old) / ((d + 1) * dt)
        heat = b * (10 - mean)
        assert storage == reaction + heat
        yield [20, mean + swing, mean - swing] + [mean] * (d - 2), reaction, storage, heat


class Transient(unittest.TestCase):
    def solve(self, text, direct, dt, steps):
        proc = run(text, *(("--direct",) if direct else ()))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        head, *blocks = proc.stdout.split("# step ")
        headers = [s.split() for s in head.splitlines() if s.startswith("# transient ")]
        self.assertEqual(len(headers), 1)
        header, = headers
        self.assertEqual(header[:5], ["#", "transient", "scheme", "backward_euler", "dt"])
        self.assertEqual(float(header[5]), dt)
        self.assertEqual(header[6:], ["steps", str(steps)])
        self.assertEqual(len(blocks), steps)
        for i, block in enumerate(blocks, 1):
            stamp, *lines = block.splitlines()
            index, label, time = stamp.split()
            self.assertEqual((index, label, float(time)), (str(i), "time_s", i * dt))
            rows = [line.split() for line in lines]
            solver, = [row for row in rows if row[:2] == ["#", "solver"]]
            self.assertEqual(solver[2], "ldlt" if direct else "cg")
            energy, = [row for row in rows if row[:2] == ["#", "energy"]]
            self.assertEqual(energy[2::2], ["source_W", "boundary_flux_W", "reaction_W",
                                           "storage_W", "imbalance_W"])
            powers = dict(zip(energy[2::2], map(float, energy[3::2])))
            films = [row for row in rows if row[:2] == ["#", "convection"]]
            if films:
                film, = films
                self.assertEqual(film[2], "heat_W")
                powers["heat_W"] = float(film[3])
            nodes = [row for row in rows if row[0] == "node"]
            self.assertEqual([int(row[1]) for row in nodes], list(range(1, text.count("\nnode ") + 1)))
            yield [float(row[-2]) for row in nodes], powers

    def test_modes_and_common_offset(self):
        for d in (2, 3):
            for direct in (False, True):
                for offset in (0, 10**9):
                    with self.subTest(d=d, direct=direct, offset=offset):
                        text = simplex(d, [20, 36, 24, 30][:d + 1], 0.25, 4, offset, True)
                        tol = 2e-5 if offset else 1e-8
                        actual = list(self.solve(text, direct, 0.25, 4))
                        for (temps, p), (target, reaction, storage, heat) in zip(actual, modes(d)):
                            for t, expected in zip(temps, target):
                                self.assertAlmostEqual(t - offset, float(expected), delta=tol)
                            for key, expected in (("reaction_W", reaction), ("storage_W", storage),
                                                  ("heat_W", heat), ("boundary_flux_W", heat),
                                                  ("imbalance_W", 0), ("source_W", 0)):
                                self.assertAlmostEqual(p[key], float(expected), delta=tol)

    def test_uniform_cooling_order(self):
        # Equal Robin edge lengths give equal loads. h*A/(cv*V) = 1/s.
        points = [(0, 0), (1, 0), (0.5, math.sqrt(3) / 2)]
        films = [(edge, math.sqrt(3), 10) for edge in ((0, 1), (1, 2), (2, 0))]
        base = model_text(points, [(0, 1, 2)], {}, k=1000, t=1, convections=films)
        for direct in (False, True):
            errors = []
            for n in (8, 16, 32):
                text = base + history([30] * 3, 1 / n, n)
                temps, _ = list(self.solve(text, direct, 1 / n, n))[-1]
                errors.append(max(abs(t - (10 + 20 * math.exp(-1))) for t in temps))
            for coarse, fine in zip(errors, errors[1:]):
                self.assertGreater(math.log2(coarse / fine), 0.85)

    def test_adiabatic(self):
        for direct in (False, True):
            for d in (2, 3):
                with self.subTest(d=d, direct=direct):
                    initial = [36, 24] + [30] * (d - 1)
                    text = simplex(d, initial, 1, 24)
                    for temps, p in self.solve(text, direct, 1, 24):
                        self.assertAlmostEqual(sum(temps), sum(initial))
                        self.assertAlmostEqual(p["storage_W"], 0)
                        self.assertAlmostEqual(p["imbalance_W"], 0)
                        self.assertNotIn("heat_W", p)
                    for t in temps:
                        self.assertAlmostEqual(t, 30)
                    text = simplex(d, [20] * (d + 1), 0.25, 4) + "source 1 24\n"
                    for i, (temps, p) in enumerate(self.solve(text, direct, 0.25, 4), 1):
                        for t in temps:
                            self.assertAlmostEqual(t, 20 + i / 2)
                        self.assertAlmostEqual(p["storage_W"], 24 / math.factorial(d))
                        self.assertAlmostEqual(p["imbalance_W"], 0)

    def test_capacity_weighted_equilibrium(self):
        text = model_text([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 1, 2), (0, 2, 3)],
                          {}, k=2, t=1)
        text += history([20, 38, 20, 20], 10, 20) + "capacity_element 2 24\n"
        # Integral weights cv*V/3 are 2 and 4 J/K on the two triangles.
        for direct in (False, True):
            for temps, p in self.solve(text, direct, 10, 20):
                a, b, c, d = temps
                self.assertAlmostEqual(6*a + 2*b + 6*c + 4*d, 396)
                self.assertAlmostEqual(p["storage_W"], 0)
            for t in temps:
                self.assertAlmostEqual(t, 22)

    def test_stiff_small_dt_cg_keeps_storage_sign_and_balance(self):
        # Small dt where (M/dt)/K ~ 1e6: incremental Backward Euler must keep
        # CG residuals scaled to physical flux, not (M/dt)*(T - ref).
        nodes = [(i / 8.0, j / 2.0) for j in range(3) for i in range(9)]
        elements = []
        for j in range(2):
            for i in range(8):
                a = j * 9 + i
                elements.extend([(a, a + 1, a + 10), (a, a + 10, a + 9)])
        fixed = {i: (0.0 if p[0] == 0.0 else 100.0)
                 for i, p in enumerate(nodes) if p[0] in (0.0, 1.0)}
        initial = [0.0 if p[0] == 0.0 else (100.0 if p[0] == 1.0 else 50.0) for p in nodes]
        base = model_text(nodes, elements, fixed, k=1.0, t=1.0)
        text = base + history(initial, 1e-8, 2)
        cg = self.solve(text, False, 1e-8, 2)
        direct = self.solve(text, True, 1e-8, 2)
        for (_, p_cg), (_, p_dir) in zip(cg, direct):
            self.assertAlmostEqual(p_cg["storage_W"], p_dir["storage_W"], delta=1e-6 * max(1.0, abs(p_dir["storage_W"])))
            self.assertLess(abs(p_cg["imbalance_W"]), 1e-6 * max(1.0, abs(p_cg["reaction_W"]) + abs(p_cg["storage_W"])))

    def test_stationary_and_rejections(self):
        base = model_text([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], {0: 20}, t=1)
        proc = run(base)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("# transient", proc.stdout)
        self.assertNotIn("storage_W", proc.stdout)
        valid = history([20] * 3, 1, 4)
        bad = ["capacity 12\n", "initial_temperature 1 20\n", "capacity_element 1 12\n",
               valid.replace("capacity 12\n", ""), valid.replace("initial_temperature 3 20\n", ""),
               valid + "initial_temperature 1 20\n", valid + "capacity 12\n",
               valid + "transient 1 4\n", valid + "capacity_element 2 10\n",
               valid + "capacity_element 1 10\n" * 2]
        for value in ("0", "-1", "1e-310", "nan", "inf"):
            bad.extend([valid.replace("capacity 12", "capacity " + value),
                        valid + f"capacity_element 1 {value}\n",
                        valid.replace("transient 1", "transient " + value)])
        for steps in ("0", "100001"):
            bad.append(valid.replace("transient 1 4", "transient 1 " + steps))
        for suffix in bad:
            with self.subTest(suffix=suffix):
                proc = run(base + suffix)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual(proc.stdout, "")


if __name__ == "__main__":
    unittest.main()
