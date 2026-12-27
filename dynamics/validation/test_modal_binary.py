"""Compare the complete Blood history to the closed-form discrete mode."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import mode as m


class ModalHistory(unittest.TestCase):
    def test_free_oscillation(self):
        for n in (1, 4, 16, 64):
            for dt in (m.PERIOD / 40, 10 * m.PERIOD):
                with self.subTest(elements=n, dt=dt):
                    self.check_history(n, dt)

    def check_history(self, n, dt):
        binary = Path(__file__).resolve().parents[1] / "build" / "dynamics"
        shape, omega, energy = m.mode(n)
        lines = [f"dt {dt}"]
        lines += [f"element {m.LENGTH/n} {m.AREA} {m.YOUNG} {m.DENSITY}"] * n
        lines += [f"initial_displacement {i} {shape[i]}" for i in range(1, n + 1)]
        lines += ["force 0"] * 401
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "free.txt"
            model.write_text("\n".join(lines) + "\n")
            run = subprocess.run([binary, model], capture_output=True, text=True, timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = iter(line.split() for line in run.stdout.splitlines() if not line.startswith("#"))
        for step in range(401):
            u, v, a, reaction, _ = m.predicted_state(n, dt, step)
            record = next(rows)
            self.assertEqual(record[:2], ["step", str(step)])
            self.assertAlmostEqual(float(record[2]), step * dt, delta=1e-14)
            self.assertAlmostEqual(float(record[4]), reaction, delta=1e-5)
            self.assertAlmostEqual(float(record[6]) + float(record[7]), energy, delta=energy * 1e-10)
            for i in range(n + 1):
                node = next(rows)
                self.assertEqual(node[:3], ["node", str(step), str(i)])
                for j, field in enumerate((u, v, a)):
                    self.assertAlmostEqual(float(node[4+j]), field[i],
                                           delta=m.AMPLITUDE * omega**j * 1e-8)
            for i in range(n):
                element = next(rows)
                self.assertEqual(element[:3], ["element", str(step), str(i)])
                stress = m.YOUNG * (u[i+1] - u[i]) * n / m.LENGTH
                self.assertAlmostEqual(float(element[4]), stress, delta=.1)
        self.assertIsNone(next(rows, None))


class Dispersion(unittest.TestCase):
    def test_replay(self):
        import json
        import measure

        saved = json.loads(Path(__file__).with_name("results.json").read_text())
        replay = measure.study()
        for key in ("period_s", "omega_rad_s", "sources", "model"):
            self.assertEqual(saved[key], replay[key])
        for series in ("space", "time"):
            self.assertEqual(len(saved[series]), 5)
            self.assertEqual(len(replay[series]), 5)
            for before, after in zip(saved[series], replay[series]):
                self.assertEqual(before.keys(), after.keys())
                for key in before:
                    if key in ("elements", "steps_per_period", "dt_s"):
                        self.assertEqual(before[key], after[key])
                    elif key.startswith("max_"):
                        self.assertGreaterEqual(before[key], 0)
                        self.assertLessEqual(before[key], 1e-6 if key == "max_residual_N" else 1e-10)
                    else:
                        self.assertAlmostEqual(before[key], after[key], delta=1e-8)
