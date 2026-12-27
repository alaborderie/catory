"""Tests of the LE1 harness: it must accept the real solver and reject wrong
problems and wrong solutions. Needs build/plane.

    python3 -m unittest discover -s validation/le1 -v
"""

import io
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import le1

BINARY = le1.bending.ROOT / "build" / "plane"


def model_text(mesh):
    out = io.StringIO()
    le1.write_model(mesh, out)
    return out.getvalue()


def run(text):
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "model.txt"
        model.write_text(text)
        return subprocess.run([str(BINARY), str(model)], capture_output=True, text=True)


def solve(n, text=None):
    mesh = le1.Mesh(n)
    done = run(text or model_text(mesh))
    assert done.returncode == 0, done.stderr
    u, reaction, stress, _ = le1.bending.read_output(io.StringIO(done.stdout))
    return mesh, u, reaction, stress


def study(solutions):
    levels = [{"n_across": s[0].n, **le1.evaluate(*s)} for s in solutions]
    le1.add_orders(levels)
    return levels


class Problem(unittest.TestCase):
    def test_boundary_nodes_lie_on_the_ellipses_and_axes(self):
        mesh = le1.Mesh(5)
        for j in range(mesh.m + 1):
            for i, (a, b) in ((0, le1.INNER), (mesh.n, le1.OUTER)):
                x, y = mesh.nodes[mesh.node(i, j)]
                self.assertAlmostEqual((x / a) ** 2 + (y / b) ** 2, 1.0, delta=1e-14)
        self.assertEqual(mesh.nodes[0], (2.0, 0.0))
        self.assertTrue(all(mesh.nodes[mesh.node(i, mesh.m)][0] == 0.0 for i in range(mesh.n + 1)))

    def test_loads_act_outwards_on_the_outer_arc_with_the_exact_resultant(self):
        mesh = le1.Mesh(6)
        forces = le1.loads(mesh)
        self.assertEqual({n for n, _ in forces},
                         {mesh.node(mesh.n, j) for j in range(mesh.m + 1)})
        self.assertTrue(all(v >= 0 for v in forces.values()))
        for axis, expected in enumerate((10e6 * 0.1 * 2.75, 10e6 * 0.1 * 3.25)):
            total = math.fsum(v for (_, a), v in forces.items() if a == axis)
            self.assertAlmostEqual(total / expected, 1.0, delta=1e-14)

    def test_estimate_is_exact_for_a_field_linear_across(self):
        mesh = le1.Mesh(4)
        stress = [(0.0, 0.0, 0.0)] * len(mesh.elements)
        for i in range(2):
            stress[2 * i] = stress[2 * i + 1] = (0.0, 7.0 - 2.0 * (i + 0.5), 0.0)
        self.assertEqual(le1.estimates(mesh, stress)["extrapolated"], 7.0)

    def test_too_coarse_mesh_is_refused(self):
        with self.assertRaises(ValueError):
            le1.Mesh(1)


class RealSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solutions = [solve(n) for n in (16, 32, 64)]

    def test_accepted(self):
        levels = study(self.solutions)
        self.assertEqual(le1.verdict(levels), [], levels)
        self.assertGreater(levels[-1]["sigma_yy_D_Pa"], 0)

    def test_wrong_solutions_are_rejected(self):
        mesh, u, reaction, stress = self.solutions[-1]
        node = mesh.node(mesh.n // 2, mesh.m // 2)
        moved = list(u)
        moved[2 * node] *= 1.001
        shifted = [v + 1e-9 for v in u]
        free_reaction = list(reaction)
        free_reaction[2 * node] = 1e12
        for name, wrong in {
            "invalid free reaction": (u, free_reaction, stress),
            "moved node": (moved, reaction, stress),
            "shifted": (shifted, reaction, stress),
            "scaled stress": (u, reaction, [(a, 1.001 * b, c) for a, b, c in stress]),
            "zero reaction": (u, [0.0] * len(reaction), stress),
        }.items():
            with self.subTest(name):
                levels = study(self.solutions[:-1] + [(mesh, *wrong)])
                self.assertTrue(le1.verdict(levels))
        with self.assertRaises(ValueError):
            le1.evaluate(mesh, [math.nan] + u[1:], reaction, stress)
        with self.assertRaises(ValueError):
            le1.evaluate(mesh, u[:-2], reaction, stress)

    def test_wrong_problems_are_rejected(self):
        def scaled_forces(factor):
            def change(line):
                f = line.split()
                if f[0] == "force":
                    f[3] = repr(float(f[3]) * factor)
                return " ".join(f)
            return change

        for name, change in {
            "inward pressure": scaled_forces(-1),
            "one percent more pressure": scaled_forces(1.01),
            "plane-strain equivalent material": lambda line: (
                f"material {210e9 / (1 - 0.09)!r} {0.3 / 0.7!r}"
                if line.startswith("material") else line),
        }.items():
            with self.subTest(name):
                solutions = [solve(n, "\n".join(map(change, model_text(le1.Mesh(n)).splitlines())))
                             for n in (16, 32, 64)]
                self.assertTrue(le1.verdict(study(solutions)))

    def test_solver_refuses_a_missing_symmetry_support(self):
        for axis in "xy":
            text = "\n".join(line for line in model_text(le1.Mesh(4)).splitlines()
                             if not (line.startswith("fix") and line.split()[2] == axis))
            done = run(text)
            self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)

    def test_two_meshes_are_not_a_study(self):
        self.assertTrue(le1.verdict(study(self.solutions[:2])))


class RecordedResults(unittest.TestCase):
    def test_corrupted_estimate_and_orders_are_refused(self):
        for key in ("sigma_yy_D_Pa", "sigma_yy_D_corner_cell_Pa", "error_vs_reference",
                    "corner_order", "estimate_order", "corner_limit_Pa"):
            with self.subTest(key=key):
                levels = json.loads((Path(__file__).parent / "results.json").read_text())["levels"]
                levels[-1][key] = 0.0
                self.assertTrue(any("inconsistent" in f for f in le1.verdict(levels)))

    def test_corrected_engine_replay(self):
        folder = Path(__file__).parent
        old = json.loads((folder / "results.json").read_text())
        replay = json.loads((folder / "replay.json").read_text())
        self.assertEqual(replay["environment"]["solver_sources_sha256"], le1.bending.sources_sha256())
        self.assertEqual(replay["case"], old["case"])
        self.assertEqual(replay["limits"], old["limits"])
        self.assertEqual(len(replay["levels"]), len(old["levels"]))
        # Reaction residual keys measure rounding, not physics: the single
        # physical reaction conversion of phase 2 (commit 15a0a1d) moved them
        # below 1e-12 relative between engine versions. They stay bounded by
        # the study's own residual limit instead of matching the frozen study
        # bit for bit; every other value must be exactly reproduced.
        residual_keys = ("reaction_resultant_error", "reported_reaction_gap",
                         "free_reaction_gap")
        for prior, current in zip(old["levels"], replay["levels"]):
            for key, value in prior.items():
                if key in ("wall_s", "cpu_s", "peak_rss_MiB"):
                    continue
                if key in residual_keys:
                    self.assertLessEqual(current[key], le1.MAX_RESIDUAL, key)
                else:
                    self.assertEqual(current[key], value, key)
            self.assertLessEqual(current["free_reaction_gap"], le1.MAX_RESIDUAL)
        self.assertIs(replay["passed"], False)
        self.assertEqual(replay["failures"], old["failures"])
        self.assertEqual(le1.verdict(replay["levels"]), replay["failures"])

    def test_recorded_study_preserves_failed_initial_order(self):
        report = json.loads((Path(__file__).parent / "results.json").read_text())
        self.assertEqual(report["environment"]["solver_sources_sha256"],
                         "2451be83740974096e0c75bd604d9630f4812a24508f46be08aff77fbe06a4d9")
        self.assertEqual(report["limits"]["estimate_order"], list(le1.ORDER))
        self.assertEqual(report["case"]["reference_sigma_yy_D_Pa"], le1.REFERENCE)
        self.assertEqual([r["n_across"] for r in report["levels"]], [4, 8, 16, 32, 64, 128, 256, 512])
        self.assertIs(report["passed"], False)
        failures = le1.verdict(report["levels"], historical=True)
        self.assertEqual(report["failures"], failures)
        self.assertEqual(len(failures), 1)
        self.assertIn("extrapolated self-convergence order", failures[0])
        self.assertFalse(report["assessment"]["printed_free_reactions_checked"])
        self.assertTrue(report["assessment"]["corner_order_exploratory"])


if __name__ == "__main__":
    unittest.main()
