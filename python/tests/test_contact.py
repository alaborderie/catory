"""End-to-end tests of the Python wrapper around the Blood contact binary.

Positive tests always run the real Blood binary. Analytical references below
are independent closed-form solutions of bars in series with rigid unilateral
stops. Malformed-output and status tests use stand-in executables only to
produce invalid replies.
"""

import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

REL = 1e-9


class ContactEquilibrium(unittest.TestCase):
    def test_unloaded_tail(self):
        for count in (3, 10, 100):
            bar = catory.ContactBar([(1, 1e-4, 210e9)] * count, [(count, .001)])
            step = bar.history([{1: 1000}]).final_step
            for u in step.node_displacements_m[1:]:
                self.assertAlmostEqual(u, 1000 / 21e6, delta=1e-15)

    def test_inconsistent_preload_totals(self):
        chain = catory.PlasticChain([(1, 1e-4, catory.PlasticMaterial(200e9, 200e6, 0))])
        preload = chain.history([.0001])
        bar = catory.ContactBar.from_plastic_chain(chain)
        for key in ("force_n", "reaction_left_n", "stored_energy_j"):
            with self.subTest(key=key):
                step = replace(preload.final_step, **{key: 0.})
                with self.assertRaises(catory.ModelError):
                    bar.history_from_preload(replace(preload, steps=(step,)), [{1: step.force_n}])


def _steel_chain():
    return catory.PlasticChain([
        catory.ChainElement(0.5, 2.0e-4,
                            catory.PlasticMaterial(70e9, 120e6, 0.0)),
        catory.ChainElement(1.2, 1.0e-4,
                            catory.PlasticMaterial(210e9, 250e6, 2e9)),
    ])


def _test_bar():
    return catory.ContactBar([
        catory.ContactElement(1.0, 1.0e-4, 100e9),
        catory.ContactElement(1.0, 1.0e-4, 100e9),
    ], [(1, 1.0e-6), (2, 1.0e-6)])


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale=0.0, label="", rel=REL):
        self.assertTrue(
            abs(got - expected)
            <= rel * max(abs(scale), abs(expected)) + 1e-15,
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")

    def _fake(self, folder, body):
        path = Path(folder) / "fake-contact"
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def _reply_fake(self, folder, output, status=0, stderr=""):
        body = (f"import sys\nsys.stdout.write({output!r})\n"
                f"sys.stderr.write({stderr!r})\nsys.exit({status})\n")
        return self._fake(folder, body)


class SingleStopCycle(Case):
    def test_closure_holding_unloading_and_reopening(self):
        young = 200e9
        area = 1.0e-4
        length = 1.0
        stiffness = young * area / length
        gap = 5.0e-5
        closure = stiffness * gap
        forces = [0.0, 500.0, 900.0, closure, 1500.0, 2000.0, 250.0,
                  -300.0, 0.0]
        bar = catory.ContactBar([(length, area, young)], [(1, gap)])
        history = bar.history([{1: force} for force in forces])
        self.assertEqual(len(history), len(forces))
        self.assertEqual(history.bar, bar)
        self.assertEqual(history.final_step, history[-1])
        self.assertEqual(history[0].number, 1)
        self.assertEqual(history[0].loads_n, (0.0, 0.0))
        for index, (step, force) in enumerate(zip(history, forces), 1):
            self.assertEqual(step.number, index)
            self.assertEqual(step.loads_n, (0.0, force))
            if force < closure:
                want_u = force / stiffness
                want_lambda = 0.0
                want_status = "open"
            elif force > closure:
                want_u = gap
                want_lambda = force - closure
                want_status = "contact"
            else:
                want_u = gap
                want_lambda = 0.0
                want_status = None
            self.assertClose(step.nodes[1].displacement_m, want_u,
                             label=f"step {index} u")
            self.assertEqual(step.nodes[0].displacement_m, 0.0)
            self.assertClose(step.stops[0].contact_force_n, want_lambda,
                             label=f"step {index} lambda")
            self.assertEqual(step.contact_forces_n, (step.stops[0].contact_force_n,))
            self.assertEqual(step.stop_statuses, (step.stops[0].status,))
            if want_status is not None:
                self.assertEqual(step.stops[0].status, want_status)
            self.assertClose(step.elements[0].force_n, stiffness * want_u,
                             label=f"step {index} element force")
            self.assertClose(step.reaction_left_n, -stiffness * want_u,
                             label=f"step {index} reaction")
            self.assertClose(step.stored_energy_j,
                             0.5 * stiffness * want_u * want_u,
                             label=f"step {index} energy")
            scale = max(abs(force), stiffness * abs(want_u), 1.0)
            self.assertLessEqual(abs(step.energy_residual_j),
                                 1e-8 * max(step.stored_energy_j, 1e-15))
            self.assertLessEqual(step.max_complementarity_n_m, 1e-8 * scale)
            self.assertLessEqual(step.max_equilibrium_residual_n,
                                 1e-8 * scale + 1e-12)
            self.assertLessEqual(step.max_penetration_m, 1e-12)
            self.assertEqual(step.active_stops,
                             1 if step.stops[0].status == "contact" else 0)
            self.assertClose(step.total_load_n, force, label="total load")
            self.assertClose(step.total_contact_force_n,
                             step.stops[0].contact_force_n,
                             label="total contact")
            self.assertClose(step.load_work_term_j, force * want_u,
                             label="load work")
            self.assertClose(step.contact_term_j,
                             step.stops[0].contact_force_n * want_u,
                             label="contact term")
        statuses = [step.stop_statuses[0] for step in history]
        self.assertEqual(statuses[:3], ["open", "open", "open"])
        self.assertIn(statuses[3], ("open", "contact"))
        self.assertEqual(statuses[4:], [
            "contact", "contact", "open", "open", "open"])
        self.assertClose(history[4].stops[0].contact_force_n, 500.0,
                         label="holding lambda")
        self.assertClose(history[5].stops[0].contact_force_n, 1000.0,
                         label="larger holding lambda")
        self.assertClose(history[6].nodes[1].displacement_m,
                         250.0 / stiffness, label="reopened u")
        self.assertEqual(history[6].active_stops, 0)

        # Values are immutable and a resumed tail replays the same fields.
        with self.assertRaises(AttributeError):
            bar.stops = ()
        with self.assertRaises(AttributeError):
            history.steps = ()
        self.assertIsInstance(history.steps, tuple)
        self.assertIsInstance(history.steps[0].nodes, tuple)
        resumed = history.resume(3)
        self.assertEqual(len(resumed), len(history) - 3)
        for new_step, old_step in zip(resumed, history[3:]):
            self.assertEqual(new_step.number,
                             old_step.number - 3)
            for new_node, old_node in zip(new_step.nodes, old_step.nodes):
                self.assertEqual(new_node, old_node)
            for new_element, old_element in zip(new_step.elements,
                                                old_step.elements):
                self.assertEqual(new_element, old_element)
            for new_stop, old_stop in zip(new_step.stops, old_step.stops):
                self.assertEqual(new_stop, old_stop)
            self.assertEqual(new_step.reaction_left_n, old_step.reaction_left_n)
            self.assertEqual(new_step.energy_residual_j,
                             old_step.energy_residual_j)
        self.assertEqual(history.resume(0), history)
        with self.assertRaises(catory.ModelError):
            history.resume(-1)
        with self.assertRaises(catory.ModelError):
            history.resume(len(history))

    def test_elastic_bar_without_stops(self):
        young = 200e9
        area = 1.0e-4
        length = 2.0
        stiffness = young * area / length
        bar = catory.ContactBar([(length, area, young)])
        history = bar.history([{1: 1000.0}, None])
        loaded, empty = history
        self.assertEqual(loaded.stops, ())
        self.assertEqual(loaded.active_stops, 0)
        self.assertEqual(loaded.min_gap_m, 0.0)
        self.assertEqual(loaded.min_contact_force_n, 0.0)
        self.assertClose(loaded.nodes[1].displacement_m, 1000.0 / stiffness,
                         label="elastic u")
        self.assertClose(loaded.reaction_left_n, -1000.0,
                         label="elastic reaction")
        self.assertClose(loaded.stored_energy_j,
                         0.5 * stiffness * (1000.0 / stiffness) ** 2,
                         label="elastic energy")
        self.assertEqual(empty.node_displacements_m, (0.0, 0.0))
        self.assertEqual(empty.stored_energy_j, 0.0)

    def test_load_step_forms_and_node_zero_load(self):
        bar = catory.ContactBar([(1.0, 1.0e-4, 200e9)], [(1, 5e-5)])
        forms = [
            [[(1, 0.0)], [(1, 500.0)]],
            [{1: 0.0}, {1: 500.0}],
            [[0.0, 0.0], [0.0, 500.0]],
            [[0.0], [500.0]],
            [[], [500.0]],
            [None, [500.0]],
        ]
        histories = [bar.history(steps) for steps in forms]
        reference = histories[0]
        for history in histories[1:]:
            self.assertEqual(history, reference)
        node_zero = bar.history([{0: 250.0}])
        step = node_zero.final_step
        self.assertEqual(step.nodes[1].displacement_m, 0.0)
        self.assertClose(step.reaction_left_n, -250.0, label="clamp load")
        self.assertClose(step.total_load_n, 250.0, label="total load")
        self.assertEqual(step.load_work_term_j, 0.0)
        self.assertClose(step.reaction_left_n + step.total_load_n
                         - step.total_contact_force_n, 0.0,
                         label="global balance")


class TwoContacts(Case):
    def test_sequential_two_contacts_and_release(self):
        young = 100e9
        area = 1.0e-4
        length = 1.0
        stiffness = young * area / length
        gap = 1.0e-6
        kg = stiffness * gap
        forces = [0.0, 2.0, 6.0, 15.0, 6.0, 2.0, -5.0]
        bar = catory.ContactBar([
            (length, area, young), (length, area, young)],
            [(1, gap), (2, gap)])
        history = bar.history(
            [[(1, force), (2, force)] for force in forces])
        statuses = []
        for index, (step, force) in enumerate(zip(history, forces), 1):
            u1 = step.nodes[1].displacement_m
            u2 = step.nodes[2].displacement_m
            lam1 = step.stops[0].contact_force_n
            lam2 = step.stops[1].contact_force_n
            if force < kg / 3.0:
                want_u1 = 2.0 * force / stiffness
                want_u2 = 3.0 * force / stiffness
                want_lam1 = 0.0
                want_lam2 = 0.0
                want_status = ("open", "open")
            elif force < kg:
                want_u2 = gap
                want_u1 = (gap + force / stiffness) / 2.0
                want_lam1 = 0.0
                want_lam2 = 1.5 * force - 0.5 * kg
                want_status = ("open", "contact")
            else:
                want_u1 = gap
                want_u2 = gap
                want_lam1 = force - kg
                want_lam2 = force
                want_status = ("contact", "contact")
            self.assertClose(u1, want_u1, label=f"step {index} u1")
            self.assertClose(u2, want_u2, label=f"step {index} u2")
            self.assertClose(lam1, want_lam1, label=f"step {index} lambda1")
            self.assertClose(lam2, want_lam2, label=f"step {index} lambda2")
            self.assertEqual(step.stop_statuses, want_status)
            statuses.append(step.stop_statuses)
            self.assertClose(step.reaction_left_n, -stiffness * u1,
                             label=f"step {index} reaction")
            self.assertClose(step.total_contact_force_n, lam1 + lam2,
                             label=f"step {index} total contact")
            self.assertEqual(step.element_forces_n,
                             tuple(element.force_n for element in step.elements))
            self.assertAlmostEqual(
                step.element_forces_n[0],
                stiffness * (u1 - 0.0), places=6)
        self.assertEqual(statuses, [
            ("open", "open"),
            ("open", "open"),
            ("open", "contact"),
            ("contact", "contact"),
            ("open", "contact"),
            ("open", "open"),
            ("open", "open"),
        ])
        self.assertClose(history[2].stops[1].contact_force_n, 4.0,
                         label="F=6 node2 lambda")
        self.assertClose(history[3].stops[0].contact_force_n, 5.0,
                         label="F=15 node1 lambda")
        self.assertClose(history[3].stops[1].contact_force_n, 15.0,
                         label="F=15 node2 lambda")
        self.assertClose(history[3].total_contact_force_n, 20.0,
                         label="F=15 total contact")
        self.assertEqual(history[3].active_stops, 2)
        self.assertEqual(history[4].active_stops, 1)


class Heterogeneous(Case):
    def test_heterogeneous_bar_with_interior_stop(self):
        elements = [
            (0.5, 2.0e-4, 70e9),
            (1.2, 1.0e-4, 210e9),
        ]
        k0 = 70e9 * 2.0e-4 / 0.5
        k1 = 210e9 * 1.0e-4 / 1.2
        gap = 1.0e-4
        closure = k0 * gap
        load_steps = [
            {1: 1000.0, 2: 500.0},
            {1: 1500.0, 2: 2000.0},
            {1: 500.0, 2: 1000.0},
            {1: -500.0, 2: 100.0},
        ]
        bar = catory.ContactBar(elements, [(1, gap)])
        history = bar.history(load_steps)
        for index, (step, loads) in enumerate(zip(history, load_steps), 1):
            f1 = loads[1]
            f2 = loads[2]
            total = f1 + f2
            if total > closure:
                u1 = gap
                u2 = gap + f2 / k1
                lam = total - closure
                status = "contact"
            else:
                u1 = total / k0
                u2 = u1 + f2 / k1
                lam = 0.0
                status = "open"
            self.assertClose(step.nodes[1].displacement_m, u1,
                             label=f"step {index} u1")
            self.assertClose(step.nodes[2].displacement_m, u2,
                             label=f"step {index} u2")
            self.assertClose(step.stops[0].contact_force_n, lam,
                             label=f"step {index} lambda")
            self.assertEqual(step.stops[0].status, status)
            self.assertClose(step.elements[0].force_n, k0 * u1,
                             label=f"step {index} element 0 force")
            self.assertClose(step.elements[1].force_n, k1 * (u2 - u1),
                             label=f"step {index} element 1 force")
            self.assertClose(step.elements[0].strain, u1 / elements[0][0],
                             label=f"step {index} element 0 strain")
            self.assertClose(step.elements[1].strain,
                             (u2 - u1) / elements[1][0],
                             label=f"step {index} element 1 strain")
            self.assertClose(step.reaction_left_n, -k0 * u1,
                             label=f"step {index} reaction")
        self.assertClose(history[1].stops[0].contact_force_n, 700.0,
                         label="heterogeneous lambda")

    def test_text_model_workdir_and_input_forms(self):
        bar = catory.ContactBar.from_plastic_chain(
            _steel_chain(), [(1, 1.0e-4)])
        loads = [
            {1: 1000.0, 2: 500.0},
            [(1, 1500.0), (2, 2000.0)],
            [0.0, 500.0, 1000.0],
            [500.0, 1000.0],
        ]
        text = bar.to_text(loads)
        lines = text.splitlines()
        self.assertEqual(text, "\n".join(lines) + "\n")
        self.assertIn("material material_1 70000000000.0", lines)
        self.assertIn("material material_2 210000000000.0", lines)
        self.assertIn("element 0.5 0.0002 material_1", lines)
        self.assertIn("element 1.2 0.0001 material_2", lines)
        self.assertIn("stop 1 0.0001", lines)
        self.assertEqual(lines.count("step"), 4)
        self.assertIn("load 1 1000.0", lines)
        self.assertIn("load 2 500.0", lines)
        self.assertEqual(bar.node_count, 3)
        self.assertEqual(bar.node_positions_m, (0.0, 0.5, 1.7))
        self.assertAlmostEqual(bar.elements[0].volume_m3, 1.0e-4)
        self.assertAlmostEqual(bar.elements[0].axial_stiffness_n_m,
                               28e6)
        with tempfile.TemporaryDirectory() as folder:
            history = bar.history(loads, workdir=folder)
            self.assertEqual(
                (Path(folder) / "model.txt").read_text(), text)
            output = (Path(folder) / "results.txt").read_text()
            self.assertTrue(output.endswith("\n"))
            self.assertIn("# columns step", output)
            self.assertIn("# columns stop", output)
        self.assertEqual(len(history), 4)
        # The same steps in different forms give the same history.
        variants = [
            [{1: 1000.0, 2: 500.0},
             [(1, 1500.0), (2, 2000.0)],
             [0.0, 500.0, 1000.0],
             [500.0, 1000.0]],
            [[(1, 1000.0), (2, 500.0)],
             {1: 1500.0, 2: 2000.0},
             {1: 500.0, 2: 1000.0},
             {1: 500.0, 2: 1000.0}],
        ]
        for steps in variants:
            self.assertEqual(bar.history(steps), history)


class Transfers(Case):
    def test_reuses_order_section_and_modulus_from_plastic_chain(self):
        chain = _steel_chain()
        other = catory.PlasticChain([
            catory.ChainElement(
                0.5, 2.0e-4, catory.PlasticMaterial(70e9, 900e6, 50e9)),
            catory.ChainElement(
                1.2, 1.0e-4, catory.PlasticMaterial(210e9, 1e9, 10e9)),
        ])
        bar = catory.ContactBar.from_plastic_chain(chain, [(1, 1e-4)])
        same = catory.ContactBar.from_plastic_chain(other, [(1, 1e-4)])
        self.assertEqual(bar, same)
        self.assertEqual(bar.stops, (catory.ContactStop(1, 1e-4),))
        self.assertEqual(
            tuple((element.length_m, element.area_m2, element.young_pa)
                  for element in bar.elements),
            ((0.5, 2e-4, 70e9), (1.2, 1e-4, 210e9)))
        self.assertFalse(hasattr(bar.elements[0], "material"))
        self.assertFalse(hasattr(bar, "history_from_preload_plastic"))
        with self.assertRaises(catory.ModelError):
            catory.ContactBar.from_plastic_chain("not a chain")
        with self.assertRaises(catory.ModelError):
            catory.ContactBar.from_plastic_chain(
                catory.DynamicBar([(1.0, 1.0e-4, 70e9, 2700.0)]))

    def test_reuses_order_section_and_modulus_from_dynamic_bar(self):
        dynamic = catory.DynamicBar([
            (0.5, 2.0e-4, 70e9, 2700.0),
            (1.2, 1.0e-4, 210e9, 7800.0),
        ])
        bar = catory.ContactBar.from_dynamic_bar(dynamic, [(1, 1e-4)])
        expected = catory.ContactBar.from_plastic_chain(
            _steel_chain(), [(1, 1e-4)])
        self.assertEqual(bar, expected)
        other = catory.ContactBar.from_dynamic_bar(
            catory.DynamicBar([
                (0.5, 2e-4, 70e9, 1.0),
                (1.2, 1e-4, 210e9, 1.0),
            ]), [(1, 1e-4)])
        self.assertEqual(other, expected)
        with self.assertRaises(catory.ModelError):
            catory.ContactBar.from_dynamic_bar("not a bar")
        with self.assertRaises(catory.ModelError):
            catory.ContactBar.from_dynamic_bar(_steel_chain())

    def test_elastic_preload_field_continuation_and_incompatible_fields(self):
        chain = catory.PlasticChain([
            catory.ChainElement(0.8, 1.2e-4,
                                catory.PlasticMaterial(210e9, 250e6, 2e9)),
            catory.ChainElement(1.1, 2.5e-4,
                                catory.PlasticMaterial(70e9, 120e6, 0.0)),
        ])
        preload = chain.history([2.0e-4, 4.7e-4])
        static = preload.final_step
        self.assertTrue(all(not element.is_plastic
                            for step in preload
                            for element in step.elements))
        bar = catory.ContactBar.from_plastic_chain(
            chain, [(1, 1.0e-3), (2, 1.0e-3)])
        hold = bar.history_from_preload(
            preload, [{2: static.force_n}])
        step = hold.final_step
        self.assertEqual(hold.loads_n, ((0.0, 0.0, static.force_n),))
        scale_u = max(abs(value) for value in static.node_displacements_m)
        for got, want in zip(step.node_displacements_m,
                             static.node_displacements_m):
            self.assertClose(got, want, scale_u, "preload displacement")
        scale_strain = max(abs(element.strain)
                           for element in static.elements)
        scale_stress = max(abs(element.stress_pa)
                           for element in static.elements)
        for got, want in zip(step.elements, static.elements):
            self.assertClose(got.strain, want.strain, scale_strain,
                             "preload strain")
            self.assertClose(got.stress_pa, want.stress_pa, scale_stress,
                             "preload stress")
        self.assertClose(step.stored_energy_j, static.stored_energy_j,
                         static.stored_energy_j, "preload energy")
        release = bar.history_from_preload(preload, [None])
        released = release.final_step
        self.assertEqual(released.node_displacements_m, (0.0, 0.0, 0.0))
        self.assertEqual(released.stored_energy_j, 0.0)

        with tempfile.TemporaryDirectory() as folder:
            written = bar.history_from_preload(
                preload, [{2: static.force_n}], workdir=folder)
            self.assertEqual(
                (Path(folder) / "model.txt").read_text(),
                bar.to_text([{2: static.force_n}]))
        self.assertEqual(len(written), 1)
        self.assertEqual(preload.final_step, static)

        # Plastic preload, even after elastic unloading, is refused.
        plastic_chain = catory.PlasticChain([
            (1.0, 1.0e-4, catory.PlasticMaterial(200e9, 200e6, 20e9))])
        plastic_bar = catory.ContactBar.from_plastic_chain(
            plastic_chain, [(1, 1.0)])
        plastic = plastic_chain.history([0.002, 0.0005])
        self.assertFalse(plastic.final_step.elements[0].is_plastic)
        self.assertGreater(
            plastic.final_step.elements[0].accumulated_plastic_strain, 0.0)
        with self.assertRaisesRegex(catory.ModelError, "purely elastic"):
            plastic_bar.history_from_preload(
                plastic, [None], binary="/nonexistent/contact")

        # Geometry, section, modulus and order must match exactly.
        bad_bars = {
            "element count": catory.ContactBar([
                (1.9, 1.2e-4, 210e9)]),
            "length": catory.ContactBar([
                (0.9, 1.2e-4, 210e9), (1.1, 2.5e-4, 70e9)]),
            "length perturbation": catory.ContactBar([
                (0.8 + 1e-12, 1.2e-4, 210e9), (1.1, 2.5e-4, 70e9)]),
            "area": catory.ContactBar([
                (0.8, 1.3e-4, 210e9), (1.1, 2.5e-4, 70e9)]),
            "modulus": catory.ContactBar([
                (0.8, 1.2e-4, 200e9), (1.1, 2.5e-4, 70e9)]),
            "swapped sections": catory.ContactBar([
                (0.8, 2.5e-4, 70e9), (1.1, 1.2e-4, 210e9)]),
            "reversed order": catory.ContactBar([
                (1.1, 2.5e-4, 70e9), (0.8, 1.2e-4, 210e9)]),
        }
        for label, bad_bar in bad_bars.items():
            with self.subTest(case=label):
                with self.assertRaises(catory.ModelError):
                    bad_bar.history_from_preload(
                        preload, [None], binary="/nonexistent/contact")

        # Preload field penetrating a stop gap is incompatible.
        tight = catory.ContactBar.from_plastic_chain(
            chain, [(1, 1.0e-5)])
        with self.assertRaisesRegex(catory.ModelError, "penetrates|clearance"):
            tight.history_from_preload(
                preload, [None], binary="/nonexistent/contact")

        final = preload.final_step
        bad_preloads = {
            "none": None,
            "text": "history",
            "contact history": bar.history([None]),
            "dynamic bar": catory.DynamicBar([(1.0, 1e-4, 1e9, 1.0)]),
            "wrong chain": catory.ChainHistory("not a chain", preload.steps),
            "empty steps": catory.ChainHistory(chain, ()),
            "fake step": catory.ChainHistory(chain, (object(),)),
            "truncated nodes": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, nodes=final.nodes[:-1]),)),
            "truncated elements": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, elements=final.elements[:-1]),)),
            "reordered nodes": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, nodes=(final.nodes[1], final.nodes[0],
                                         final.nodes[2])),)),
            "reordered elements": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, elements=tuple(reversed(final.elements))),)),
            "nonzero fixed node": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, nodes=(
                    replace(final.nodes[0], displacement_m=1.0e-6),
                    final.nodes[1],
                    final.nodes[2])),)),
            "wrong right displacement": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, displacement_m=final.displacement_m + 1e-9),)),
            "plastic flag": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, elements=(
                    replace(final.elements[0], is_plastic=True),
                    final.elements[1])),)),
            "fake node": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, nodes=(
                    final.nodes[0], object(), final.nodes[2])),)),
            "inconsistent node field": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, nodes=(
                    final.nodes[0],
                    replace(final.nodes[1],
                            displacement_m=final.nodes[1].displacement_m + 1e-6),
                    final.nodes[2])),)),
            "inconsistent element field": catory.ChainHistory(
                chain,
                preload.steps[:-1]
                + (replace(final, elements=(
                    replace(final.elements[0],
                            strain=final.elements[0].strain + 1e-3),
                    final.elements[1])),)),
        }
        for label, bad in bad_preloads.items():
            with self.subTest(case=label):
                with self.assertRaises(catory.ModelError):
                    bar.history_from_preload(
                        bad, [None], binary="/nonexistent/contact")


class Inputs(Case):
    def test_element_stop_and_bar_validation(self):
        good = (1.0, 1.0e-4, 1.0e9)
        bad_bar_cases = [
            ("no elements", [], ()),
            ("text elements", "bar", ()),
            ("bad triple", [(1.0, 1e-4)], ()),
            ("zero length", [(0.0, 1e-4, 1e9)], ()),
            ("negative length", [(-1.0, 1e-4, 1e9)], ()),
            ("zero area", [(1.0, 0.0, 1e9)], ()),
            ("negative area", [(1.0, -1e-4, 1e9)], ()),
            ("zero modulus", [(1.0, 1e-4, 0.0)], ()),
            ("negative modulus", [(1.0, 1e-4, -1e9)], ()),
            ("nan length", [(math.nan, 1e-4, 1e9)], ()),
            ("inf area", [(1.0, math.inf, 1e9)], ()),
            ("bool modulus", [(1.0, 1e-4, True)], ()),
            ("subnormal modulus", [(1.0, 1e-4, 5e-324)], ()),
            ("overflow volume", [(1e200, 1e200, 1e9)], ()),
            ("too many elements", [good] * 100001, ()),
            ("text stops", [good], "stop"),
            ("bad stop pair", [good], [(1,)]),
            ("node zero stop", [good], [(0, 0.0)]),
            ("node beyond bar", [good], [(2, 0.0)]),
            ("bool stop node", [good], [(True, 0.0)]),
            ("float stop node", [good], [(1.0, 0.0)]),
            ("negative gap", [good], [(1, -1e-5)]),
            ("nan gap", [good], [(1, math.nan)]),
            ("inf gap", [good], [(1, math.inf)]),
            ("subnormal gap", [good], [(1, 5e-324)]),
            ("duplicate stop", [good], [(1, 0.0), (1, 1e-5)]),
        ]
        for label, elements, stops in bad_bar_cases:
            with self.subTest(case=label):
                with self.assertRaises(catory.ModelError):
                    catory.ContactBar(elements, stops)
        self.assertEqual(
            catory.ContactBar([good], {1: 1e-4}).stops,
            (catory.ContactStop(1, 1e-4),))
        self.assertEqual(catory.ContactBar([good]).stops, ())

    def test_load_step_validation_before_binary_lookup(self):
        bar = catory.ContactBar([(1.0, 1.0e-4, 1.0e9)], [(1, 1e-4)])
        bad_loads = [
            [], (), "", b"0", 1, None,
            [None] * 100001,
            [[math.nan]], [[math.inf]], [[-math.inf]], [[True]],
            [["0"]], [[5e-324]],
            [{1: math.nan}], [{1: math.inf}], [{1: True}], [{1: "0"}],
            [{2: 1.0}], [{-1: 1.0}], [{True: 1.0}], [{"1": 1.0}],
            [[(1, 1.0), (1, 2.0)]],
            [[(2, 1.0)]], [[(True, 1.0)]], [[(1, math.nan)]],
            [[0.0, 1.0, 2.0]],
            ["load"], [[object()]],
        ]
        for loads in bad_loads:
            with self.subTest(loads=loads):
                with self.assertRaises(catory.ModelError):
                    bar.to_text(loads)
                with self.assertRaises(catory.ModelError):
                    bar.history(loads, binary="/nonexistent/contact")
        # Valid zero-load step and node-zero load are accepted.
        self.assertIn("step", bar.to_text([None]))
        self.assertFalse("load" in bar.to_text([None]).split("step\n")[1])
        self.assertIn("load 0 250.0", bar.to_text([{0: 250.0}]))
        with self.assertRaises(catory.ModelError):
            bar.history([[math.nan]], binary="/nonexistent/contact")

    def test_binary_lookup_and_status_failures(self):
        bar = catory.ContactBar([(1.0, 1.0e-4, 200e9)], [(1, 5e-5)])
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            bar.history([[500.0]], binary="/nonexistent/contact")
        self.assertIn("binary argument", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            fake = self._fake(
                folder,
                "import sys\n"
                "sys.stderr.write('contact: line 1: bad model\\n')\n"
                "sys.exit(2)\n")
            with self.assertRaises(catory.InputRejected) as caught:
                bar.history([[500.0]], binary=fake)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             bar.to_text([[500.0]]).splitlines()[0])
            self.assertIn("bad model", caught.exception.stderr)
            fake = self._fake(
                folder,
                "import sys\n"
                "sys.stderr.write('contact: step 1: boom\\n')\n"
                "sys.exit(1)\n")
            with self.assertRaises(catory.SolveFailed) as caught:
                bar.history([[500.0]], binary=fake)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("boom", caught.exception.stderr)
            fake = self._fake(folder, "import time\ntime.sleep(2)\n")
            with self.assertRaises(catory.SolverError) as caught:
                bar.history([[500.0]], binary=fake, timeout=0.05)
            self.assertIsNone(caught.exception.returncode)
        overflow = catory.ContactBar([(1.0, 1e200, 1e200)])
        with self.assertRaises(catory.SolveFailed) as caught:
            overflow.history([None])
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("stiffness", caught.exception.stderr)
        overflow_energy = catory.ContactBar([(1.0, 1.0, 1.0)])
        with self.assertRaises(catory.SolveFailed) as caught:
            overflow_energy.history([{1: 1e308}])
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("step 1", caught.exception.stderr)


class OutputChecks(Case):
    @classmethod
    def setUpClass(cls):
        cls.bar = _test_bar()
        cls.loads = [{1: 15.0, 2: 15.0}, {1: 2.0, 2: 2.0}]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.history = cls.bar.history(cls.loads, workdir=cls.tmp.name)
        cls.good = (Path(cls.tmp.name) / "results.txt").read_text()
        cls.records = [
            line for line in cls.good.splitlines()
            if line and not line.startswith("#")
        ]
        # 2 steps: 2 * (1 step + 3 nodes + 2 elements + 2 stops) = 16 records.
        cls.per_step = 8

    def _reply(self, records):
        return "\n".join(records) + "\n"

    def _mutated(self, index, replacement):
        records = list(self.records)
        if replacement is None:
            del records[index]
        else:
            records[index] = replacement
        return self._reply(records)

    def _tokens(self, index):
        return self.records[index].split()

    def _changed_token(self, index, token_index, value):
        tokens = self._tokens(index)
        tokens[token_index] = value
        return " ".join(tokens)

    def _assert_bad(self, folder, reply, label):
        with self.subTest(case=label):
            fake = self._reply_fake(folder, reply)
            with self.assertRaises(catory.OutputError):
                self.bar.history(self.loads, binary=fake)

    def test_blank_lines_and_comments_are_skipped(self):
        records = []
        for index, line in enumerate(self.records):
            if index in (2, 9):
                records.append("")
                records.append("# inserted comment")
            records.append(line)
        reply = "\n".join(records) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            fake = self._reply_fake(folder, reply)
            history = self.bar.history(self.loads, binary=fake)
        self.assertEqual(history, self.history)

    def test_malformed_and_inconsistent_replies_are_refused(self):
        step1 = 0
        step2 = self.per_step
        node0 = 1
        element0 = 4
        stop0 = 6
        cases = {
            "empty": "",
            "comments only": "# no numeric records\n",
            "truncated without newline": self.good[:-1],
            "truncated record": self.good[:-20] + "\n",
            "missing step record": self._mutated(step1, None),
            "missing node record": self._mutated(node0, None),
            "missing element record": self._mutated(element0, None),
            "missing stop record": self._mutated(stop0, None),
            "extra record": self._reply(self.records + [self.records[0]]),
            "trailing garbage": self.good + "garbage\n",
            "wrong step keyword": self._changed_token(step1, 0, "Step"),
            "wrong node keyword": self._changed_token(node0, 0, "Node"),
            "wrong element keyword": self._changed_token(element0, 0, "Element"),
            "wrong stop keyword": self._changed_token(stop0, 0, "Stop"),
            "step too few tokens":
                " ".join(self._tokens(step1)[:-1]),
            "step too many tokens": self.records[step1] + " extra",
            "node too few tokens":
                " ".join(self._tokens(node0)[:-1]),
            "node too many tokens": self.records[node0] + " extra",
            "element too few tokens":
                " ".join(self._tokens(element0)[:-1]),
            "element too many tokens": self.records[element0] + " extra",
            "stop too few tokens":
                " ".join(self._tokens(stop0)[:-1]),
            "stop too many tokens": self.records[stop0] + " extra",
            "step leading zero": self._changed_token(step1, 1, "01"),
            "step out of order": self._changed_token(step2, 1, "1"),
            "iterations zero": self._changed_token(step1, 2, "0"),
            "iterations leading zero": self._changed_token(step1, 2, "01"),
            "iterations too large": self._changed_token(step1, 2, "100"),
            "active stops negative": self._changed_token(step1, 3, "-1"),
            "active stops too large": self._changed_token(step1, 3, "3"),
            "active stops mismatch": self._changed_token(step1, 3, "0"),
            "negative penetration": self._changed_token(step1, 4, "-1.0"),
            "wrong penetration": self._changed_token(step1, 4, "1e-6"),
            "wrong minimum gap": self._changed_token(step1, 5, "1.0"),
            "negative complementarity": self._changed_token(step1, 6, "-1.0"),
            "wrong complementarity": self._changed_token(step1, 6, "1.0"),
            "negative equilibrium residual":
                self._changed_token(step1, 7, "-1.0"),
            "wrong equilibrium residual":
                self._changed_token(step1, 7, "1.0"),
            "wrong energy residual": self._changed_token(step1, 8, "1e-3"),
            "wrong left reaction": self._changed_token(step1, 9, "1.0"),
            "wrong total load": self._changed_token(step1, 10, "1.0"),
            "negative total contact": self._changed_token(step1, 11, "-1.0"),
            "wrong total contact": self._changed_token(step1, 11, "1.0"),
            "negative stored energy": self._changed_token(step1, 12, "-1.0"),
            "wrong stored energy": self._changed_token(step1, 12, "1.0"),
            "wrong load work": self._changed_token(step1, 13, "1.0"),
            "negative contact term": self._changed_token(step1, 14, "-1.0"),
            "wrong contact term": self._changed_token(step1, 14, "1.0"),
            "negative min contact force":
                self._changed_token(step1, 15, "-1.0"),
            "wrong min contact force": self._changed_token(step1, 15, "1.0"),
            "non numeric reaction": self._changed_token(step1, 9, "abc"),
            "nan stored energy": self._changed_token(step1, 12, "nan"),
            "inf total load": self._changed_token(step1, 10, "inf"),
            "node leading zero": self._changed_token(node0, 2, "01"),
            "node out of order": self._changed_token(node0, 2, "1"),
            "node step out of order": self._changed_token(node0, 1, "2"),
            "wrong node position": self._changed_token(node0, 3, "0.5"),
            "fixed node displacement":
                self._changed_token(node0, 4, "1e-6"),
            "nan node u": self._changed_token(node0, 4, "nan"),
            "element leading zero": self._changed_token(element0, 2, "01"),
            "element out of order": self._changed_token(element0, 2, "1"),
            "element step out of order":
                self._changed_token(element0, 1, "2"),
            "non numeric strain": self._changed_token(element0, 3, "abc"),
            "nan stress": self._changed_token(element0, 4, "nan"),
            "inf force": self._changed_token(element0, 5, "inf"),
            "wrong element strain": self._changed_token(element0, 3, "1e-3"),
            "wrong element stress": self._changed_token(element0, 4, "999.0"),
            "wrong element force": self._changed_token(element0, 5, "999.0"),
            "wrong element energy": self._changed_token(element0, 6, "1.0"),
            "non numeric element energy":
                self._changed_token(element0, 6, "x"),
            "stop leading zero": self._changed_token(stop0, 2, "01"),
            "stop out of order": self._changed_token(stop0, 2, "1"),
            "stop step out of order": self._changed_token(stop0, 1, "2"),
            "wrong stop node": self._changed_token(stop0, 3, "1"),
            "non numeric stop node": self._changed_token(stop0, 3, "x"),
            "wrong stop gap": self._changed_token(stop0, 4, "2e-6"),
            "wrong stop u": self._changed_token(stop0, 5, "2e-6"),
            "wrong stop clearance": self._changed_token(stop0, 6, "1e-6"),
            "wrong stop force": self._changed_token(stop0, 7, "1.0"),
            "negative stop force": self._changed_token(stop0, 7, "-1.0"),
            "non numeric stop force": self._changed_token(stop0, 7, "x"),
            "unknown stop status": self._changed_token(stop0, 8, "closed"),
            "open stop with force": self._changed_token(
                step2 + 1 + 3 + 2 + 1, 7, "0.5"),
            "contact stop marked open": self._changed_token(stop0, 8, "open"),
            "open stop marked contact": self._changed_token(
                step2 + 1 + 3 + 2, 8, "contact"),
        }
        with tempfile.TemporaryDirectory() as folder:
            for label, reply in cases.items():
                self._assert_bad(folder, reply, label)

    def test_energy_and_balance_are_checked_independently(self):
        # Change a node displacement and its element fields consistently enough
        # that only the reaction/balance identity is broken.
        records = list(self.records)
        step_tokens = records[0].split()
        step_tokens[9] = "1.0"
        records[0] = " ".join(step_tokens)
        reply = self._reply(records)
        with tempfile.TemporaryDirectory() as folder:
            self._assert_bad(folder, reply, "independent reaction")

        # A reply where every element energy is doubled and all totals are
        # adjusted to match it still fails the nodal strain/energy references.
        records = list(self.records)
        for element_line in (4, 5):
            tokens = records[element_line].split()
            tokens[6] = repr(float(tokens[6]) * 2.0)
            records[element_line] = " ".join(tokens)
        step_tokens = records[0].split()
        stored = sum(float(records[index].split()[6]) for index in (4, 5))
        step_tokens[12] = repr(stored)
        records[0] = " ".join(step_tokens)
        reply = self._reply(records)
        with tempfile.TemporaryDirectory() as folder:
            self._assert_bad(folder, reply, "doubled element energy")


class Example(Case):
    def test_example_writes_valid_vtu(self):
        script = PACKAGE / "examples" / "contact_bar.py"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contact_bar.vtu"
            env = os.environ.copy()
            env["PYTHONPATH"] = (
                str(PACKAGE) + os.pathsep + env.get("PYTHONPATH", ""))
            done = subprocess.run(
                [sys.executable, str(script), str(path)],
                capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("final stored energy", done.stdout)
            self.assertIn("final contact status: open", done.stdout)
            self.assertTrue(path.is_file())
            root = ET.parse(path).getroot()
            self.assertEqual(root.tag, "VTKFile")
            piece = root.find("./UnstructuredGrid/Piece")
            self.assertIsNotNone(piece)
            self.assertEqual(piece.get("NumberOfPoints"), "3")
            self.assertEqual(piece.get("NumberOfCells"), "2")
            names = {
                array.get("Name")
                for array in root.iter("DataArray")
                if array.get("Name") is not None
            }
            for name in ("displacement_m", "contact_force_N", "strain",
                         "stress_Pa", "force_N", "stored_energy_J",
                         "connectivity", "offsets", "types"):
                self.assertIn(name, names)
            points = root.find(".//Points/DataArray")
            self.assertEqual(len(points.text.split()), 9)
            connectivity = root.find(
                ".//Cells/DataArray[@Name='connectivity']")
            self.assertEqual(connectivity.text.split(), ["0", "1", "1", "2"])
            points_data = root.find(
                ".//PointData/DataArray[@Name='displacement_m']")
            values = [float(token) for token in points_data.text.split()]
            self.assertEqual(len(values), 9)
            self.assertTrue(all(math.isfinite(value) for value in values))


if __name__ == "__main__":
    unittest.main()
