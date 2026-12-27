"""Cross-check the Python API and history replay against exact interface paths."""
from pathlib import Path
import sys
import unittest

from check import State, check_path
from reference import paths

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import catory


class CohesiveWorkflow(unittest.TestCase):
    def test_substitute_and_resume(self):
        material = catory.PlasticMaterial(1e11, 250e6, 1e9)
        interface = catory.CohesiveInterface(.5, 1e-4, 1e12, 1e7, 5000)
        for parts in (1, 4, 16):
            chain = catory.PlasticChain([(.5 / parts, 1e-4, material)] * (2 * parts))
            elastic = catory.FiniteStrainBar.from_plastic_chain(chain)
            bar = catory.CohesiveBar.from_finite_strain_bar(elastic, interface)
            self.assertEqual(bar, catory.CohesiveBar.from_plastic_chain(chain, interface))
            for name, rows in paths().items():
                with self.subTest(parts=parts, path=name):
                    d = [float(row[0] / 1000000) for row in rows]
                    history = bar.history(d)
                    if name in ("partial_reloads", "midpoint", "jump_to_failure"):
                        split = len(d) // 2
                        past = bar.history(d[:split])
                        self.assertEqual(past.resume(d[split:]).steps, history.steps)
                        self.assertEqual(past.steps, history.steps[:split])
                    states = [State(s.force_n, s.reaction_left_n, s.opening_m, s.damage,
                                    s.stored_energy_j, s.cumulative_dissipation_j,
                                    s.exact_work_j, s.node_displacements_m) for s in history]
                    check_path(rows, states, parts)
