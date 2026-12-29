"""Cross-check the separate Ep121 8 mm history without running the solver."""
import json
from pathlib import Path
import unittest


class DirectHistory(unittest.TestCase):
    def test_energy_and_peak_from_steps(self):
        data = json.loads(Path(__file__).with_name("h8_direct.json").read_text())
        rows = data["per_step"]
        self.assertEqual([r["fraction"] for r in rows], [i / 20 for i in range(1, 21)])
        work = previous_force = previous_damage = 0.0
        for row in rows:
            force = row["force_N"]
            work += (previous_force + force) * data["final_travel_m"] / 40
            stored = row["elastic_J"] + row["fracture_J"]
            self.assertAlmostEqual(work, row["work_trapezoid_J"], places=13)
            self.assertAlmostEqual(work - stored, row["work_gap_J"], places=13)
            self.assertAlmostEqual((work - stored) / stored, row["gap_rel_stored"], places=12)
            self.assertLessEqual(row["mechanical_residual"], 1e-10)
            self.assertLessEqual(row["damage_residual"], 1e-9)
            self.assertLessEqual(previous_damage, row["max_damage"])
            previous_force, previous_damage = force, row["max_damage"]
        peak = max(rows, key=lambda row: row["force_N"])
        self.assertEqual(peak["fraction"], 0.9)
        self.assertEqual(peak["force_N"], data["peak"]["force_N"])
        gaps = [abs(row["gap_rel_stored"]) for row in rows]
        self.assertLessEqual(max(gaps[:peak["step"]]), 0.001)
        self.assertLessEqual(max(gaps), 0.05)
        self.assertEqual(max(gaps), data["acceptance"]["max_gap_rel_stored_over_path"])
