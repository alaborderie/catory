"""Prescribe interface openings independently and compare two mesh descriptions."""
import math
import random
import unittest

from measure import DEFAULT_BINARY, run
from pathlib import Path
from tempfile import TemporaryDirectory


class Heterogeneous(unittest.TestCase):
    def test_splitting_and_closure(self):
        rng = random.Random(20261227)
        for case in range(32):
            # Dyadic lengths keep the two interface coordinates identical.
            sections = [(rng.randint(2, 12) / 16, rng.choice((1e-4, 2e-4, 4e-4)),
                         rng.choice((70e9, 100e9, 210e9))) for _ in range(5)]
            index = case % len(sections)
            length, area, young = sections[index]
            half = (length / 2, area, young)
            split = sections[:index] + [half, half] + sections[index + 1:]
            x = sum(s[0] for s in split[:index + 1])
            compliance = math.fsum(l / (a * e) for l, a, e in split)
            peak = work = previous_d = previous_force = 0.
            expected = []
            # N, µm. Visit the corners exactly for the independent work integral.
            for opening in (0, 10, 406, 203, 0, -7, 0, 406, 802, 401,
                            0, -2, 0, 802, 1000, 1220, 0, -3, 0, 33):
                peak = max(peak, opening)
                if opening < 0 or peak <= 10:
                    force = 100 * opening
                elif peak >= 1000:
                    force = 0
                else:
                    force = (1000 - peak) * 1000 / 990 * opening / peak
                d = opening * 1e-6 + compliance * force
                work += (d - previous_d) * (force + previous_force) / 2
                previous_d, previous_force = d, force
                expected.append((d, opening * 1e-6, force, work))
            self.assertAlmostEqual(work, .5, delta=1e-14)
            for mesh in (sections, split):
                with self.subTest(case=case, elements=len(mesh)), TemporaryDirectory() as folder:
                    model = Path(folder) / "model.txt"
                    lines = [f"interface {x} 1e-4 1e12 1e7 5000"]
                    for i, (l, a, e) in enumerate(mesh):
                        lines.extend([f"material m{i} {e}", f"element {l} {a} m{i}"])
                    lines.extend(f"displacement {row[0]}" for row in expected)
                    model.write_text("\n".join(lines) + "\n")
                    steps = run(DEFAULT_BINARY, model)
                    self.assertEqual(len(steps), len(expected))
                    for step, (d, w, force, work) in zip(steps, expected):
                        self.assertEqual(len(step["sections"]), len(split))
                        self.assertAlmostEqual(step["opening_m"], w, delta=1e-13)
                        self.assertAlmostEqual(step["force_N"], force, delta=1e-7)
                        self.assertAlmostEqual(step["exact_work_J"], work, delta=1e-10)
                        self.assertAlmostEqual(step["stored_energy_J"], force*d/2, delta=1e-10)
                        self.assertAlmostEqual(step["cumulative_dissipation_J"],
                                               work - force*d/2, delta=1e-10)
                        nodes = step["nodes"]
                        self.assertEqual(len(nodes), len(split) + 2)
                        for i, (l, a, e) in enumerate(split):
                            j = i if i <= index else i + 1
                            self.assertAlmostEqual(nodes[j+1]["u_m"] - nodes[j]["u_m"],
                                                   l*force/(a*e), delta=1e-13)
