"""End-to-end checks of transferring an elastic static preload to dynamics.

Every positive test runs both real Blood binaries: `plastic chain` builds the
static preload history and `dynamics` replays the dynamic calculation. The
negative tests check that incompatible or invalid inputs fail before any binary
lookup.
"""

import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

REL = 1e-9


def _elements():
    return (
        (0.8, 1.2e-4, 210e9, 7800.0),
        (1.1, 2.5e-4, 70e9, 2700.0),
    )


def _chain():
    return catory.PlasticChain([
        catory.ChainElement(0.8, 1.2e-4,
                            catory.PlasticMaterial(210e9, 250e6, 2e9)),
        catory.ChainElement(1.1, 2.5e-4,
                            catory.PlasticMaterial(70e9, 120e6, 0.0)),
    ])


def _bar():
    return catory.DynamicBar.from_plastic_chain(_chain(), [7800.0, 2700.0])


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale, label=""):
        self.assertTrue(
            abs(got - expected) <= REL * max(abs(scale), abs(expected)),
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")


class Physics(Case):
    @classmethod
    def setUpClass(cls):
        cls.chain = _chain()
        cls.bar = _bar()
        cls.preload = cls.chain.history([2.0e-4, 4.7e-4])
        cls.static = cls.preload.final_step
        cls.forces = [0.0, 0.0, 0.0, 500.0, -300.0, 200.0, 0.0,
                      0.0, 0.0, 0.0, 0.0, 0.0]
        cls.dt_s = 2.0e-5

    def test_real_elastic_preload_and_initial_field_continuity(self):
        self.assertEqual(self.preload.displacements, (2.0e-4, 4.7e-4))
        self.assertTrue(all(not element.is_plastic
                            for step in self.preload
                            for element in step.elements))
        history = self.bar.history_from_preload(
            self.preload, [0.0], self.dt_s)
        self.assertEqual(len(history), 1)
        self.assertEqual(
            history.initial_displacements_m,
            self.static.node_displacements_m)
        self.assertEqual(history.initial_velocities_m_s, (0.0, 0.0, 0.0))
        self.assertEqual(history.forces, (0.0,))
        step = history.initial_step
        scale_u = max(abs(value) for value in self.static.node_displacements_m)
        for got, want in zip(step.node_displacements_m,
                             self.static.node_displacements_m):
            self.assertClose(got, want, scale_u, "initial displacement")
        self.assertEqual(step.node_velocities_m_s, (0.0, 0.0, 0.0))
        self.assertEqual(step.kinetic_energy_j, 0.0)
        self.assertEqual(step.external_work_j, 0.0)
        self.assertClose(step.elastic_energy_j, self.static.stored_energy_j,
                         self.static.stored_energy_j, "initial elastic energy")
        scale_strain = max(abs(element.strain)
                           for element in self.static.elements)
        scale_stress = max(abs(element.stress_pa)
                           for element in self.static.elements)
        for got, want in zip(step.elements, self.static.elements):
            self.assertClose(got.strain, want.strain, scale_strain,
                             f"element {got.index} initial strain")
            self.assertClose(got.stress_pa, want.stress_pa, scale_stress,
                             f"element {got.index} initial stress")

    def test_hold_at_static_equilibrium(self):
        force = self.static.force_n
        hold = self.bar.history_from_preload(
            self.preload, [force, force, force], 1.0e-4)
        total_mass = sum(element.mass_kg for element in self.bar.elements)
        acceleration_scale = abs(force) / total_mass
        displacement_scale = max(
            abs(value) for value in self.static.node_displacements_m)
        self.assertEqual(hold.initial_velocities_m_s, (0.0, 0.0, 0.0))
        for step in hold:
            self.assertEqual(step.force_right_n, force)
            self.assertClose(step.reaction_left_n, -force, force,
                             "equilibrium reaction")
            for node in step.nodes:
                self.assertClose(node.displacement_m,
                                 self.static.nodes[node.index].displacement_m,
                                 displacement_scale,
                                 f"hold node {node.index} displacement")
                self.assertLessEqual(
                    abs(node.velocity_m_s), REL * acceleration_scale * 1.0e-4,
                    f"hold node {node.index} velocity")
                self.assertLessEqual(
                    abs(node.acceleration_m_s2), REL * acceleration_scale,
                    f"hold node {node.index} acceleration")
            self.assertClose(step.elastic_energy_j,
                             self.static.stored_energy_j,
                             self.static.stored_energy_j,
                             "hold elastic energy")

    def test_sudden_release_conserves_energy_without_work(self):
        release = self.bar.history_from_preload(
            self.preload, [0.0] * 101, self.dt_s)
        self.assertEqual(len(release), 101)
        self.assertEqual(release.initial_velocities_m_s, (0.0, 0.0, 0.0))
        initial = release.initial_step
        self.assertEqual(initial.kinetic_energy_j, 0.0)
        self.assertEqual(initial.external_work_j, 0.0)
        energy = initial.elastic_energy_j
        self.assertClose(energy, self.static.stored_energy_j,
                         self.static.stored_energy_j, "released energy")
        scale_stress = max(abs(element.stress_pa)
                           for element in self.static.elements)
        for got, want in zip(initial.elements, self.static.elements):
            self.assertClose(got.stress_pa, want.stress_pa, scale_stress,
                             f"released initial element {got.index} stress")
        peak_kinetic = 0.0
        for step in release:
            self.assertEqual(step.force_right_n, 0.0)
            self.assertEqual(step.external_work_j, 0.0)
            total = step.kinetic_energy_j + step.elastic_energy_j
            self.assertClose(total, energy, energy, f"step {step.number} energy")
            peak_kinetic = max(peak_kinetic, step.kinetic_energy_j)
        self.assertGreater(peak_kinetic, 0.5 * energy)
        self.assertEqual(len(release.initial_step.nodes), 3)
        self.assertEqual(len(release.initial_step.elements), 2)

    def test_resume_mid_history_reproduces_the_tail(self):
        full = self.bar.history_from_preload(
            self.preload, self.forces, self.dt_s)
        scales = {
            "reaction": max(abs(step.reaction_left_n) for step in full) or 1e-30,
            "kinetic": max(abs(step.kinetic_energy_j) for step in full) or 1e-30,
            "elastic": max(abs(step.elastic_energy_j) for step in full) or 1e-30,
            "displacement": max(
                abs(value) for step in full
                for value in step.node_displacements_m) or 1e-30,
            "velocity": max(
                abs(value) for step in full
                for value in step.node_velocities_m_s) or 1e-30,
            "acceleration": max(
                abs(value) for step in full
                for value in step.node_accelerations_m_s2) or 1e-30,
            "strain": max(
                abs(value) for step in full
                for value in step.element_strains) or 1e-30,
            "stress": max(
                abs(value) for step in full
                for value in step.element_stresses_pa) or 1e-30,
            "work": max(abs(step.external_work_j) for step in full) or 1e-30,
            "time": max(step.time_s for step in full) or 1e-30,
            "force": max(abs(step.force_right_n) for step in full) or 1e-30,
        }
        geometry_scale = max(
            abs(position) for position in self.bar.node_positions_m) or 1e-30
        for resume_index in (0, 1, 4, len(self.forces) - 2):
            with self.subTest(resume_index=resume_index):
                resumed = full.resume(resume_index)
                self.assertEqual(len(resumed),
                                 len(self.forces) - resume_index)
                for new_step, old_step in zip(resumed,
                                              full[resume_index:]):
                    self.assertEqual(new_step.number,
                                     old_step.number - resume_index)
                    self.assertClose(
                        new_step.time_s,
                        old_step.time_s - full[resume_index].time_s,
                        scales["time"], "resumed time")
                    self.assertClose(new_step.force_right_n,
                                     old_step.force_right_n,
                                     scales["force"], "resumed force")
                    for name, scale in (
                            ("reaction_left_n", scales["reaction"]),
                            ("kinetic_energy_j", scales["kinetic"]),
                            ("elastic_energy_j", scales["elastic"])):
                        self.assertClose(getattr(new_step, name),
                                         getattr(old_step, name), scale,
                                         f"resumed {name}")
                    for new_node, old_node in zip(new_step.nodes,
                                                  old_step.nodes):
                        for name, scale in (
                                ("x_m", geometry_scale),
                                ("displacement_m", scales["displacement"]),
                                ("velocity_m_s", scales["velocity"]),
                                ("acceleration_m_s2", scales["acceleration"])):
                            self.assertClose(
                                getattr(new_node, name),
                                getattr(old_node, name), scale,
                                f"resumed node {new_node.index} {name}")
                    for new_element, old_element in zip(new_step.elements,
                                                        old_step.elements):
                        for name, scale in (
                                ("strain", scales["strain"]),
                                ("stress_pa", scales["stress"])):
                            self.assertClose(
                                getattr(new_element, name),
                                getattr(old_element, name), scale,
                                f"resumed element {name}")
                    self.assertClose(
                        new_step.external_work_j,
                        old_step.external_work_j
                        - full[resume_index].external_work_j,
                        scales["work"], "resumed work")
                self.assertEqual(resumed[0].external_work_j, 0.0)
                self.assertEqual(resumed[0].time_s, 0.0)
        self.assertEqual(full.forces, tuple(self.forces))
        self.assertEqual(full.initial_displacements_m,
                         self.static.node_displacements_m)

    def test_workdir_and_model_text_match_documented_fields(self):
        forces = [0.0, 100.0]
        with tempfile.TemporaryDirectory() as folder:
            written = self.bar.history_from_preload(
                self.preload, forces, self.dt_s, workdir=folder)
            self.assertEqual(
                (Path(folder) / "model.txt").read_text(),
                self.bar.to_text(
                    forces, self.dt_s,
                    initial_displacements=self.static.node_displacements_m))
            self.assertNotIn("initial_velocity",
                             (Path(folder) / "model.txt").read_text())
            self.assertTrue(
                (Path(folder) / "results.txt").read_text().endswith("\n"))
        self.assertEqual(len(written), len(forces))

    def test_other_yield_or_hardening_with_elastic_history_is_accepted(self):
        chain = catory.PlasticChain([
            catory.ChainElement(
                0.8, 1.2e-4,
                catory.PlasticMaterial(210e9, 900e6, 50e9)),
            catory.ChainElement(
                1.1, 2.5e-4,
                catory.PlasticMaterial(70e9, 1e9, 10e9)),
        ])
        preload = chain.history([2.0e-4, 4.7e-4])
        expected = self.bar.history_from_preload(
            self.preload, [0.0, 300.0], self.dt_s)
        got = self.bar.history_from_preload(
            preload, [0.0, 300.0], self.dt_s)
        self.assertEqual(got, expected)


class Inputs(Case):
    @classmethod
    def setUpClass(cls):
        cls.chain = _chain()
        cls.bar = _bar()
        cls.preload = cls.chain.history([2.0e-4, 4.7e-4])

    def test_plastic_preload_is_refused_even_after_elastic_unloading(self):
        chain = catory.PlasticChain([(
            1.0, 1.0e-4, catory.PlasticMaterial(200e9, 200e6, 20e9))])
        bar = catory.DynamicBar.from_plastic_chain(chain, [7800.0])
        plastic = chain.history([0.002, 0.0005])
        final = plastic.final_step
        self.assertFalse(final.elements[0].is_plastic)
        self.assertGreater(final.elements[0].accumulated_plastic_strain, 0.0)
        self.assertGreater(final.elements[0].cumulative_dissipation_j, 0.0)
        with self.assertRaisesRegex(catory.ModelError, "purely elastic"):
            bar.history_from_preload(
                plastic, [0.0], 1.0e-4, binary="/nonexistent/dynamics")

    def test_geometry_section_modulus_and_order_must_match_exactly(self):
        bad_bars = {
            "element count": catory.DynamicBar([
                (1.9, 1.2e-4, 210e9, 7800.0)]),
            "length": catory.DynamicBar([
                (0.9, 1.2e-4, 210e9, 7800.0),
                (1.1, 2.5e-4, 70e9, 2700.0)]),
            "length perturbation": catory.DynamicBar([
                (0.8 + 1e-12, 1.2e-4, 210e9, 7800.0),
                (1.1, 2.5e-4, 70e9, 2700.0)]),
            "area": catory.DynamicBar([
                (0.8, 1.3e-4, 210e9, 7800.0),
                (1.1, 2.5e-4, 70e9, 2700.0)]),
            "modulus": catory.DynamicBar([
                (0.8, 1.2e-4, 200e9, 7800.0),
                (1.1, 2.5e-4, 70e9, 2700.0)]),
            "swapped sections": catory.DynamicBar([
                (0.8, 2.5e-4, 70e9, 7800.0),
                (1.1, 1.2e-4, 210e9, 2700.0)]),
            "reversed order": catory.DynamicBar([
                (1.1, 2.5e-4, 70e9, 2700.0),
                (0.8, 1.2e-4, 210e9, 7800.0)]),
        }
        for label, bar in bad_bars.items():
            with self.subTest(case=label):
                with self.assertRaises(catory.ModelError):
                    bar.history_from_preload(
                        self.preload, [0.0], 1.0e-4,
                        binary="/nonexistent/dynamics")

    def test_invalid_preload_objects_and_step_shapes(self):
        final = self.preload.final_step
        cases = {
            "none": None,
            "text": "history",
            "mapping": self.preload.final_step,
            "wrong chain": catory.ChainHistory("not a chain", self.preload.steps),
            "empty steps": catory.ChainHistory(self.chain, ()),
            "fake step": catory.ChainHistory(self.chain, (object(),)),
            "truncated nodes": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, nodes=final.nodes[:-1]),)),
            "truncated elements": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, elements=final.elements[:-1]),)),
            "reordered nodes": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, nodes=(final.nodes[1], final.nodes[0],
                                         final.nodes[2])),)),
            "reordered elements": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, elements=tuple(reversed(final.elements))),)),
            "nonzero fixed node": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, nodes=(
                    replace(final.nodes[0], displacement_m=1.0e-6),
                    final.nodes[1],
                    final.nodes[2])),)),
            "wrong right displacement": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, displacement_m=final.displacement_m + 1e-9),)),
            "plastic flag": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, elements=(
                    replace(final.elements[0], is_plastic=True),
                    final.elements[1])),)),
            "fake node": catory.ChainHistory(
                self.chain,
                self.preload.steps[:-1]
                + (replace(final, nodes=(
                    final.nodes[0], object(), final.nodes[2])),)),
        }
        for label, preload in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(catory.ModelError):
                    self.bar.history_from_preload(
                        preload, [0.0], 1.0e-4,
                        binary="/nonexistent/dynamics")

    def test_invalid_forces_and_time_step_fail_before_binary_lookup(self):
        bad_forces = [
            [], (), "", b"0", 1, None, [math.nan], [math.inf],
            [-math.inf], [True], ["0"], [5e-324], [0.0, math.nan],
            (value for value in []),
        ]
        for forces in bad_forces:
            with self.subTest(forces=forces):
                with self.assertRaises(catory.ModelError):
                    self.bar.history_from_preload(
                        self.preload, forces, 1.0e-4,
                        binary="/nonexistent/dynamics")
        bad_times = [0.0, -1.0, math.nan, math.inf, -math.inf,
                     True, "0.1", 5e-324]
        for dt_s in bad_times:
            with self.subTest(dt_s=dt_s):
                with self.assertRaises(catory.ModelError):
                    self.bar.history_from_preload(
                        self.preload, [0.0], dt_s,
                        binary="/nonexistent/dynamics")
        with self.assertRaises(catory.BinaryNotFoundError):
            self.bar.history_from_preload(
                self.preload, [0.0], 1.0e-4,
                binary="/nonexistent/dynamics")


if __name__ == "__main__":
    unittest.main()
