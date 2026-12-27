"""End-to-end and negative tests of the Python wrapper around `damage`.

Positive tests always run the real Blood binary. The closed-form/bisection
reference below is derived from the documented bilinear law and condensed
equilibrium and imports nothing from Blood. Malformed-output and status tests
use stand-in executables only to produce invalid replies.
"""

import math
import os
import random
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine  # noqa: E402
from catory.damage import _parse_history  # noqa: E402

REL = 1e-8


class CohesivePrecision(unittest.TestCase):
    def test_near_rupture_equilibrium(self):
        bar = catory.CohesiveBar([(1, 1, 3)], (.5, 1, 2, 1, 1))
        step = bar.history([1.999999999]).final_step
        self.assertAlmostEqual(step.force_n, 6e-9 / 7, delta=2e-15)

    def test_reject_inverted_collapsed_or_disconnected_short_section(self):
        bar = catory.CohesiveBar([(1, 1, 1), (3e-16, 3e-16, 1)], (.5, 1, 2, 1, 2))
        output = engine.run("damage", bar.to_text([.1]))
        right = "1.0000000000000002"
        self.assertEqual(output.count(right), 2)
        for replacement, count in (("0.9999999999999", 2), ("1.0", 2), ("1.0000000000000004", 1)):
            bad = output.replace(right, replacement, count)
            with self.assertRaisesRegex(catory.OutputError, "invalid section geometry"):
                _parse_history(bar, [.1], bad)

    def test_short_section_retains_input_length(self):
        for x in (.5, 1.):
            bar = catory.CohesiveBar([(1, 1, 1), (3e-16, 3e-16, 1)], (x, 1, 2, 1, 2))
            step = bar.history([.1]).final_step
            self.assertEqual(step.sections[-1].length_m, 3e-16)
            self.assertAlmostEqual(step.force_n, .04)


def elements_payload(elements):
    return tuple((element.length_m, element.area_m2, element.young_pa)
                 for element in elements)


def interface_payload(interface):
    return (interface.position_m, interface.area_m2,
            interface.stiffness_pa_per_m, interface.strength_pa,
            interface.fracture_energy_j_m2)


class Construction(unittest.TestCase):
    def test_element_interface_and_bar_geometry(self):
        element = catory.CohesiveElement(2, 1e-4, 200e9)
        self.assertEqual(element.length_m, 2.0)
        self.assertEqual(element.area_m2, 1e-4)
        self.assertEqual(element.young_pa, 200e9)
        self.assertEqual(element.volume_m3, 2e-4)
        self.assertEqual(element.axial_stiffness_n_m, 1e7)
        with self.assertRaises(AttributeError):
            setattr(element, "young_pa", 1.0)

        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        self.assertEqual(interface.position_m, 0.5)
        self.assertEqual(interface.x_m, 0.5)
        self.assertEqual(interface.area_m2, 1e-4)
        self.assertEqual(interface.stiffness_pa_per_m, 1e13)
        self.assertEqual(interface.strength_pa, 30e6)
        self.assertEqual(interface.fracture_energy_j_m2, 10000.0)
        self.assertAlmostEqual(interface.peak_opening_m, 3e-6)
        self.assertAlmostEqual(interface.rupture_opening_m, 20000.0 / 30e6)
        with self.assertRaises(AttributeError):
            setattr(interface, "strength_pa", 1.0)

        bar = catory.CohesiveBar([
            element,
            (0.5, 2e-4, 200e9),
            catory.CohesiveElement(0.5, 0.5e-4, 100e9),
        ], (0.75, 1e-4, 1e13, 30e6, 10000.0))
        self.assertIsInstance(bar.interface, catory.CohesiveInterface)
        self.assertEqual(bar.total_length_m, 3.0)
        self.assertEqual(bar.node_positions_m,
                         (0.0, 0.75, 0.75, 2.0, 2.5, 3.0))
        self.assertEqual(bar.interface_node_index, 1)
        self.assertEqual(bar, catory.CohesiveBar([
            (2.0, 1e-4, 200e9), (0.5, 2e-4, 200e9),
            (0.5, 0.5e-4, 100e9)],
            catory.CohesiveInterface(0.75, 1e-4, 1e13, 30e6, 10000.0)))
        self.assertEqual(hash(bar), hash(catory.CohesiveBar(
            bar.elements, bar.interface)))
        with self.assertRaises(AttributeError):
            setattr(bar, "elements", ())

        # Interface exactly at an existing node uses that boundary.
        boundary = catory.CohesiveBar([
            (1.0, 1e-4, 200e9), (0.5, 2e-4, 100e9)],
            catory.CohesiveInterface(1.0, 1e-4, 1e13, 30e6, 10000.0))
        self.assertEqual(boundary.node_positions_m, (0.0, 1.0, 1.0, 1.5))

    def test_element_and_interface_rejections(self):
        bad_elements = (
            (0.0, 1e-4, 200e9), (-1.0, 1e-4, 200e9),
            (1.0, 0.0, 200e9), (1.0, -1e-4, 200e9),
            (1.0, 1e-4, 0.0), (1.0, 1e-4, -1.0),
            (math.nan, 1e-4, 200e9), (math.inf, 1e-4, 200e9),
            (1.0, 1e-4, math.inf), (1e-400, 1e-4, 200e9),
            (1.0, 1e-400, 200e9), (1.0, 1e-4, 1e-400),
            (1e308, 1e308, 200e9), (1e200, 1e200, 200e9),
            ("1", 1e-4, 200e9), (1.0, 1e-4, None), (True, 1e-4, 1e9),
        )
        for values in bad_elements:
            with self.subTest(element=values):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveElement(*values)

        valid = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        bad_interfaces = [
            (position, area, stiffness, strength, gc)
            for position, area, stiffness, strength, gc in (
                (0.0, 1e-4, 1e13, 30e6, 10000.0),
                (-0.5, 1e-4, 1e13, 30e6, 10000.0),
                (0.5, 0.0, 1e13, 30e6, 10000.0),
                (0.5, 1e-4, 0.0, 30e6, 10000.0),
                (0.5, 1e-4, 1e13, 0.0, 10000.0),
                (0.5, 1e-4, 1e13, 30e6, 0.0),
                (math.nan, 1e-4, 1e13, 30e6, 10000.0),
                (0.5, math.inf, 1e13, 30e6, 10000.0),
                (0.5, 1e-4, 1e-400, 30e6, 10000.0),
                ("0.5", 1e-4, 1e13, 30e6, 10000.0),
                (True, 1e-4, 1e13, 30e6, 10000.0),
            )
        ]
        for values in bad_interfaces:
            with self.subTest(interface=values):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveInterface(*values)

        for other in (
                None, 1, "x", [], (1, 2), (1, 2, 3, 4, 5, 6),
                (0.5, 0.0, 1e13, 30e6, 10000.0),
                catory.CohesiveElement(1, 1e-4, 1e9)):
            with self.subTest(bar_interface=other):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveBar([(1.0, 1e-4, 200e9)], other)

        good = catory.CohesiveBar(
            [(1.0, 1e-4, 200e9)],
            catory.CohesiveInterface(*valid))
        self.assertTrue(good.interface == catory.CohesiveInterface(*valid))
        for elements in (
                [], (), "", b"x", 1, None, [object()], [(1.0, 1e-4)],
                [(1.0, 1e-4, 200e9, 1.0)], ["abc"],
                [(1.0, 1e-4, 200e9)] * 100001,
                [(1e308, 1e-4, 200e9), (1e308, 1e-4, 200e9)]):
            with self.subTest(elements=str(elements)[:60]):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveBar(elements, good.interface)
        for position in (0.0, -1.0, 1.0, 2.0):
            with self.subTest(position=position):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveBar(
                        [(1.0, 1e-4, 200e9)],
                        catory.CohesiveInterface(
                            position, 1e-4, 1e13, 30e6, 10000.0))


class TextAndInput(unittest.TestCase):
    def setUp(self):
        self.bar = catory.CohesiveBar([
            (1.0, 1e-4, 210e9),
            catory.CohesiveElement(0.5, 2e-4, 210e9),
            (0.25, 3e-4, 70e9),
        ], catory.CohesiveInterface(1.2, 1e-4, 1e13, 30e6, 10000.0))

    def test_text_format_and_displacement_validation(self):
        self.assertEqual(
            self.bar.to_text([0.0, 0.001]),
            "material material_1 210000000000.0\n"
            "material material_2 70000000000.0\n"
            "element 1.0 0.0001 material_1\n"
            "element 0.5 0.0002 material_1\n"
            "element 0.25 0.0003 material_2\n"
            "interface 1.2 0.0001 10000000000000.0 30000000.0 10000.0\n"
            "displacement 0.0\n"
            "displacement 0.001\n")
        self.assertIn(
            "material material_1 200000000000.0\n",
            catory.CohesiveBar(
                [(1.0, 1e-4, 200e9)],
                catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
            ).to_text([0.0]))
        bad = ([], (), "", b"0.001", 1, None, [math.nan], [math.inf],
               [-math.inf], [True], ["0.001"], [5e-324], [0.0, math.nan],
               [0.0, -math.inf], (value for value in []))
        for displacements in bad:
            with self.subTest(displacements=displacements):
                with self.assertRaises(catory.ModelError):
                    self.bar.to_text(displacements)
                with self.assertRaises(catory.ModelError):
                    self.bar.history(displacements, binary="/nonexistent/damage")


class Transfers(unittest.TestCase):
    def test_from_plastic_chain_copies_geometry_young_only(self):
        steel = catory.PlasticMaterial(200e9, 200e6, 20e9)
        steel_other = catory.PlasticMaterial(200e9, 800e6, 0.0)
        soft = catory.PlasticMaterial(100e9, 150e6, 10e9)
        chain = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, steel),
            catory.ChainElement(1.5, 200e-6, soft),
        ])
        same_e = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, steel_other),
            catory.ChainElement(1.5, 200e-6,
                                catory.PlasticMaterial(100e9, 900e6, 5e9)),
        ])
        other_e = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, soft),
            catory.ChainElement(1.5, 200e-6, steel),
        ])
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar.from_plastic_chain(chain, interface)
        self.assertEqual(bar.node_positions_m, (0.0, 0.5, 0.5, 2.0))
        self.assertEqual(elements_payload(bar.elements), (
            (0.5, 100e-6, 200e9), (1.5, 200e-6, 100e9)))
        self.assertEqual(
            bar, catory.CohesiveBar.from_plastic_chain(same_e, interface))
        self.assertNotEqual(
            bar, catory.CohesiveBar.from_plastic_chain(other_e, interface))
        self.assertFalse(hasattr(bar.elements[0], "material"))
        self.assertFalse(hasattr(bar, "initial_states"))
        for bad in (None, 1, "chain",
                    catory.FiniteStrainBar([(1, 1e-4, 200e9)])):
            with self.subTest(bad=bad):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveBar.from_plastic_chain(bad, interface)

    def test_from_finite_strain_bar_and_alias(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        finite = catory.FiniteStrainBar([
            (0.5, 100e-6, 100e9), (1.5, 200e-6, 200e9)])
        finite_other = catory.FiniteStrainBar([
            (0.5, 100e-6, 100e9), (1.5, 200e-6, 50e9)])
        bar = catory.CohesiveBar.from_finite_strain_bar(finite, interface)
        self.assertEqual(bar.node_positions_m, (0.0, 0.5, 0.5, 2.0))
        self.assertEqual(elements_payload(bar.elements), (
            (0.5, 100e-6, 100e9), (1.5, 200e-6, 200e9)))
        self.assertEqual(bar, catory.CohesiveBar.from_finite_strain(
            finite, interface))
        self.assertNotEqual(
            bar, catory.CohesiveBar.from_finite_strain(finite_other, interface))
        chain = catory.PlasticChain([
            (0.5, 100e-6, catory.PlasticMaterial(100e9, 1e6, 0.0)),
            (1.5, 200e-6, catory.PlasticMaterial(200e9, 1e6, 0.0)),
        ])
        self.assertEqual(
            bar, catory.CohesiveBar.from_plastic_chain(chain, interface))
        for bad in (None, 1, "bar", chain):
            with self.subTest(bad=bad):
                with self.assertRaises(catory.ModelError):
                    catory.CohesiveBar.from_finite_strain_bar(bad, interface)

    def test_replay_and_resume_do_not_transfer_state(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        full = bar.history([0.0, 3e-4, 2e-4, -5e-5])
        replayed = bar.replay(full)
        self.assertEqual(replayed.steps, full.steps)
        partial = bar.history([0.0, 3e-4])
        resumed = partial.resume([2e-4, -5e-5])
        self.assertEqual(resumed.steps, full.steps)
        self.assertEqual(resumed.displacements, full.displacements)
        self.assertEqual(partial.displacements, (0.0, 3e-4))
        self.assertEqual(len(partial), 2)
        # A direct fresh run below the peak stays elastic; resume keeps damage.
        fresh = bar.history([1e-4]).final_step
        self.assertEqual(fresh.damage, 0.0)
        self.assertGreater(resumed.final_step.damage, 0.9)
        self.assertEqual(
            resumed.final_step.damage, full.final_step.damage)
        self.assertEqual(
            resumed.final_step.interface.max_opening_m,
            full.final_step.interface.max_opening_m)
        for bad in (None, 1, "history", catory.PlasticChain([
                (1.0, 1e-4, catory.PlasticMaterial(200e9, 1e6, 0.0))])):
            with self.subTest(replay=bad):
                with self.assertRaises(catory.ModelError):
                    bar.replay(bad)
        for bad in ([], (), 1, [math.nan], [5e-324]):
            with self.subTest(resume=bad):
                with self.assertRaises(catory.ModelError):
                    partial.resume(bad)
        self.assertEqual(partial.displacements, (0.0, 3e-4))


def interface_params(interface):
    w0 = interface.strength_pa / interface.stiffness_pa_per_m
    wc = 2.0 * interface.fracture_energy_j_m2 / interface.strength_pa
    softening = wc - w0
    slope = interface.strength_pa / softening
    return {
        "area": interface.area_m2,
        "K": interface.stiffness_pa_per_m,
        "strength": interface.strength_pa,
        "Gc": interface.fracture_energy_j_m2,
        "w0": w0,
        "wc": wc,
        "softening": softening,
        "slope": slope,
        "k0": interface.area_m2 * interface.stiffness_pa_per_m,
        "k_s": interface.area_m2 * slope,
        "n_u": interface.area_m2 * interface.strength_pa,
        "gc_energy": interface.area_m2 * interface.fracture_energy_j_m2,
    }


def trial_force_reference(w, w_max, p):
    if w < 0.0:
        return p["k0"] * w
    if w <= w_max:
        if w_max <= p["w0"]:
            ku = p["k0"]
        elif w_max >= p["wc"]:
            ku = 0.0
        else:
            ku = p["k_s"] * (p["wc"] - w_max) / w_max
        return ku * w
    if w_max >= p["wc"] or w >= p["wc"]:
        return 0.0
    if w <= p["w0"]:
        return p["k0"] * w
    return p["n_u"] * (p["wc"] - w) / (p["wc"] - p["w0"])


def secant_stiffness_reference(w_max, p):
    if w_max <= p["w0"]:
        return p["k0"]
    if w_max >= p["wc"]:
        return 0.0
    return p["k_s"] * (p["wc"] - w_max) / w_max


def reference_solve(compliance, p, w_max_prev, target):
    k_el = 1.0 / compliance
    if target == 0.0:
        w = 0.0
    else:
        lo = min(0.0, target)
        hi = max(0.0, target)
        for _ in range(220):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            residual = (
                trial_force_reference(mid, w_max_prev, p)
                - k_el * (target - mid))
            if residual > 0.0:
                hi = mid
            else:
                lo = mid
        w = 0.5 * (lo + hi)
    w_max = max(w_max_prev, w)
    if w < 0.0:
        traction = (p["k0"] / p["area"]) * w
        k_int = p["k0"]
        regime = "compression"
        stored_int = 0.5 * p["k0"] * w * w
    elif w_max >= p["wc"]:
        traction = 0.0
        k_int = 0.0
        regime = "rupture"
        stored_int = 0.0
    elif w_max <= p["w0"]:
        traction = (p["k0"] / p["area"]) * w
        k_int = p["k0"]
        regime = "elastic"
        stored_int = 0.5 * p["k0"] * w * w
    elif w < w_max:
        ku = secant_stiffness_reference(w_max, p)
        traction = (ku / p["area"]) * w
        k_int = ku
        regime = "unloading"
        stored_int = 0.5 * ku * w * w
    else:
        traction = (
            (p["n_u"] / p["area"]) * (p["wc"] - w)
            / (p["wc"] - p["w0"]))
        k_int = -p["k_s"]
        regime = "softening"
        ku = secant_stiffness_reference(w_max, p)
        stored_int = 0.5 * ku * w * w
    ku = secant_stiffness_reference(w_max, p)
    if w_max <= p["w0"]:
        damage = 0.0
    elif w_max >= p["wc"]:
        damage = 1.0
    else:
        damage = min(1.0, max(0.0, 1.0 - ku / p["k0"]))
    if w_max <= p["w0"]:
        cumulative = 0.0
    elif w_max >= p["wc"]:
        cumulative = p["gc_energy"]
    else:
        cumulative = (
            p["gc_energy"] * (w_max - p["w0"]) / (p["wc"] - p["w0"]))
    stored_bar = 0.5 * compliance * (k_el * (target - w)) ** 2
    stored_total = stored_bar + stored_int
    if k_int > 0.0:
        tangent = 1.0 / (compliance + 1.0 / k_int)
    elif k_int < 0.0:
        tangent = k_int / (1.0 + compliance * k_int)
    else:
        tangent = 0.0
    return {
        "w": w, "w_max": w_max, "traction": traction,
        "force": k_el * (target - w), "force_interface": p["area"] * traction,
        "damage": damage, "secant_stiffness": ku,
        "tangent_interface": k_int, "tangent": tangent,
        "stored_bar": stored_bar, "stored_interface": stored_int,
        "stored_energy": stored_total, "cumulative": cumulative,
        "work": stored_total + cumulative, "regime": regime,
    }


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale, label="", rel=REL):
        limit = rel * max(abs(scale), abs(expected))
        self.assertLessEqual(
            abs(got - expected), limit,
            f"{label}: got {got!r}, expected {expected!r}, limit {limit!r}")


class Physics(Case):
    def test_elastic_loading_fields_and_si_units(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        targets = [0.0, 1e-5, 5e-5, 1e-4]
        p = interface_params(interface)
        compliance = 1.0 / (1e-4 * 200e9)
        history = bar.history(targets)
        self.assertEqual(len(history), len(targets))
        self.assertEqual(history.bar, bar)
        self.assertEqual(history.displacements, tuple(targets))
        self.assertEqual(history.final_step, history[-1])
        self.assertEqual(history[0].number, 1)
        self.assertEqual(history[:2], history.steps[:2])
        wm = 0.0
        for record, target in zip(history, targets):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertClose(record.displacement_m, target, target)
            self.assertClose(record.opening_m, ref["w"], 1e-8)
            self.assertClose(record.force_n, ref["force"], 1e-8)
            self.assertClose(record.reaction_left_n, -ref["force"], 1e-8)
            self.assertClose(record.damage, ref["damage"], 1.0)
            self.assertLessEqual(record.damage, 1e-14)
            self.assertClose(record.tangent_stiffness_n_m, ref["tangent"],
                             1e-8)
            self.assertClose(record.stored_energy_j, ref["stored_energy"],
                             1e-8)
            self.assertClose(record.step_dissipation_j, 0.0, 0.0)
            self.assertClose(record.cumulative_dissipation_j, 0.0, 0.0)
            self.assertClose(record.exact_work_j, record.stored_energy_j,
                             1e-8)
            self.assertLessEqual(
                record.residual_n, 1e-9 * max(abs(record.force_n), 1.0))
            self.assertEqual(record.regime, "elastic")
            self.assertEqual(record.iterations, 0)
            iface = record.interface
            self.assertIs(iface, record.interface_state)
            self.assertClose(iface.x_m, 0.5, 1.0)
            self.assertClose(iface.opening_m, record.opening_m, 1.0)
            self.assertClose(iface.max_opening_m, wm, 1e-8)
            self.assertClose(iface.force_n, ref["force_interface"], 1e-8)
            self.assertClose(iface.traction_pa, ref["traction"], 1e-8)
            self.assertClose(iface.damage, record.damage, 1.0)
            self.assertClose(iface.secant_stiffness_n_m,
                             ref["secant_stiffness"], 1e-8)
            self.assertClose(iface.tangent_stiffness_n_m,
                             ref["tangent_interface"], 1e-8)
            self.assertEqual(iface.tangent_n_m, iface.tangent_stiffness_n_m)
            self.assertClose(iface.stored_energy_j,
                             ref["stored_interface"], 1e-8)
            total_section_energy = 0.0
            for section in record.sections:
                strain = ref["force"] / (1e-4 * 200e9)
                energy = 0.5 * ref["force"] ** 2 / 4e7
                self.assertClose(section.strain, strain, 1e-8)
                self.assertClose(section.stress_pa, 200e9 * strain, 1e-8)
                self.assertClose(section.force_n, ref["force"], 1e-8)
                self.assertClose(section.stiffness_n_m, 4e7, 4e7)
                self.assertClose(section.stored_energy_j, energy, 1e-8)
                self.assertAlmostEqual(section.length_m, 0.5)
                self.assertAlmostEqual(section.area_m2, 1e-4)
                self.assertAlmostEqual(section.young_pa, 200e9)
                total_section_energy += section.stored_energy_j
            self.assertClose(
                record.stored_energy_j,
                total_section_energy + iface.stored_energy_j, 1e-8)
            nodes = record.nodes
            self.assertEqual(len(nodes), 4)
            self.assertEqual([n.x_m for n in nodes], [0.0, 0.5, 0.5, 1.0])
            self.assertEqual(nodes[1].x_m, nodes[2].x_m)
            self.assertNotEqual(nodes[1].index, nodes[2].index)
            self.assertClose(nodes[0].displacement_m, 0.0, 1.0)
            self.assertClose(nodes[-1].displacement_m, target, 1.0)
            self.assertClose(nodes[2].displacement_m - nodes[1].displacement_m,
                             record.opening_m, 1e-9)
            self.assertClose(nodes[0].residual_n, -ref["force"], 1e-8)
            self.assertClose(nodes[-1].residual_n, ref["force"], 1e-8)
            self.assertLessEqual(abs(nodes[1].residual_n),
                                 1e-8 * max(abs(ref["force"]), 1.0))
            self.assertClose(nodes[2].residual_n, -nodes[1].residual_n, 1e-8)
        self.assertEqual(history.final_step.node_displacements_m,
                         tuple(n.displacement_m for n in history.final_step.nodes))
        self.assertEqual(history.final_step.section_forces_n,
                         tuple(s.force_n for s in history.final_step.sections))
        # SI scale of the elastic series: k_el = 1/C_el and interface 1e9 N/m.
        self.assertAlmostEqual(
            history[1].tangent_stiffness_n_m,
            1.0 / (compliance + 1.0 / 1e9), places=6)

    def test_softening_cycle_irreversible_dissipation(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        targets = [0.0, 3e-4, 2e-4, -5e-5, 2e-4, 4e-4]
        p = interface_params(interface)
        compliance = 1.0 / (1e-4 * 200e9)
        history = bar.history(targets)
        wm = 0.0
        previous_cumulative = 0.0
        previous_ref_cumulative = 0.0
        previous_damage = 0.0
        previous_max = 0.0
        for index, (record, target) in enumerate(zip(history, targets), 1):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertClose(record.opening_m, ref["w"], 1e-8)
            self.assertClose(record.force_n, ref["force"], 1e-8)
            self.assertClose(record.damage, ref["damage"], 1.0)
            self.assertClose(record.tangent_stiffness_n_m, ref["tangent"],
                             1e-8)
            self.assertClose(record.stored_energy_j, ref["stored_energy"],
                             1e-8)
            self.assertClose(record.cumulative_dissipation_j,
                             ref["cumulative"], 1e-8)
            expected_step_dissipation = (
                ref["cumulative"] - previous_ref_cumulative
                if wm > previous_max else 0.0)
            self.assertClose(
                record.step_dissipation_j, expected_step_dissipation,
                max(abs(record.step_dissipation_j),
                    abs(expected_step_dissipation),
                    abs(ref["cumulative"]) * 1e-12), "step dissipation")
            self.assertClose(record.exact_work_j, ref["work"], 1e-8)
            self.assertEqual(record.regime, ref["regime"])
            self.assertEqual(record.interface.regime, ref["regime"])
            self.assertClose(record.interface.max_opening_m, wm, wm)
            self.assertGreaterEqual(record.step_dissipation_j, 0.0)
            self.assertGreaterEqual(record.damage, previous_damage - 1e-15)
            self.assertGreaterEqual(
                record.cumulative_dissipation_j, previous_cumulative - 1e-15)
            self.assertGreaterEqual(wm, previous_max)
            if index == 2:
                self.assertEqual(record.regime, "softening")
                self.assertGreater(record.damage, 0.0)
                self.assertLess(record.damage, 1.0)
                self.assertLess(record.tangent_stiffness_n_m, 0.0)
                softening_damage = record.damage
                softening_diss = record.cumulative_dissipation_j
                peak_w = wm
            elif index == 3:
                self.assertEqual(record.regime, "unloading")
                self.assertClose(record.damage, softening_damage, 1.0)
                self.assertClose(record.cumulative_dissipation_j,
                                 softening_diss, softening_diss)
                self.assertClose(record.step_dissipation_j, 0.0, 0.0)
                self.assertGreater(record.tangent_stiffness_n_m, 0.0)
            elif index == 4:
                self.assertEqual(record.regime, "compression")
                self.assertLess(record.opening_m, 0.0)
                self.assertLess(record.force_n, 0.0)
                self.assertLess(record.interface.traction_pa, 0.0)
                self.assertGreater(record.tangent_stiffness_n_m, 0.0)
                self.assertClose(record.damage, softening_damage, 1.0)
                self.assertClose(record.cumulative_dissipation_j,
                                 softening_diss, softening_diss)
                self.assertClose(record.step_dissipation_j, 0.0, 0.0)
                self.assertClose(record.interface.max_opening_m, peak_w,
                                 peak_w)
            elif index == 5:
                self.assertEqual(record.regime, "unloading")
                self.assertClose(record.damage, softening_damage, 1.0)
                self.assertClose(record.cumulative_dissipation_j,
                                 softening_diss, softening_diss)
                self.assertClose(record.opening_m, history[2].opening_m, 1e-8)
                self.assertClose(record.force_n, history[2].force_n, 1e-8)
            elif index == 6:
                self.assertEqual(record.regime, "softening")
                self.assertGreater(record.damage, softening_damage)
                self.assertLess(record.tangent_stiffness_n_m, 0.0)
                self.assertGreater(record.step_dissipation_j, 0.0)
            previous_damage = record.damage
            previous_cumulative = record.cumulative_dissipation_j
            previous_ref_cumulative = ref["cumulative"]
            previous_max = wm
        self.assertClose(history.final_step.exact_work_j,
                         history.final_step.stored_energy_j
                         + history.final_step.cumulative_dissipation_j,
                         1e-8)

    def test_rupture_jump_closure_and_no_tensile_restoration(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        p = interface_params(interface)
        compliance = 1.0 / (1e-4 * 200e9)
        targets = [0.0, 8e-4, 2e-4, -1e-5, 3e-4]
        history = bar.history(targets)
        steps = history.steps
        self.assertClose(steps[1].opening_m, 8e-4, 1e-10)
        self.assertClose(steps[1].force_n, 0.0, 0.0)
        self.assertClose(steps[1].damage, 1.0, 1.0)
        self.assertClose(steps[1].stored_energy_j, 0.0, 0.0)
        self.assertClose(steps[1].cumulative_dissipation_j,
                         p["gc_energy"], 1e-9)
        self.assertClose(steps[1].step_dissipation_j, p["gc_energy"], 1e-9)
        self.assertClose(steps[1].exact_work_j, p["gc_energy"], 1e-9)
        self.assertClose(steps[1].tangent_stiffness_n_m, 0.0, 0.0)
        self.assertEqual(steps[1].regime, "rupture")
        self.assertEqual(steps[1].interface.secant_stiffness_n_m, 0.0)
        self.assertAlmostEqual(steps[1].interface.max_opening_m, 8e-4)
        self.assertClose(steps[2].opening_m, 2e-4, 1e-10)
        self.assertClose(steps[2].force_n, 0.0, 0.0)
        self.assertClose(steps[2].damage, 1.0, 1.0)
        self.assertClose(steps[2].cumulative_dissipation_j,
                         p["gc_energy"], 1e-9)
        self.assertEqual(steps[2].step_dissipation_j, 0.0)
        self.assertClose(steps[2].exact_work_j, p["gc_energy"], 1e-9)
        self.assertEqual(steps[2].regime, "rupture")
        ref = reference_solve(compliance, p, 8e-4, -1e-5)
        self.assertEqual(steps[3].regime, "compression")
        self.assertLess(steps[3].opening_m, 0.0)
        self.assertClose(steps[3].opening_m, ref["w"], 1e-8)
        self.assertClose(steps[3].force_n, ref["force"], 1e-8)
        self.assertClose(steps[3].damage, 1.0, 1.0)
        self.assertClose(steps[3].cumulative_dissipation_j,
                         p["gc_energy"], 1e-9)
        self.assertEqual(steps[3].step_dissipation_j, 0.0)
        self.assertClose(steps[3].stored_energy_j,
                         ref["stored_energy"], 1e-8)
        self.assertClose(steps[3].exact_work_j,
                         p["gc_energy"] + ref["stored_energy"], 1e-8)
        self.assertEqual(steps[3].interface.secant_stiffness_n_m, 0.0)
        self.assertClose(steps[4].opening_m, 3e-4, 1e-10)
        self.assertClose(steps[4].force_n, 0.0, 0.0)
        self.assertClose(steps[4].damage, 1.0, 1.0)
        self.assertClose(steps[4].cumulative_dissipation_j,
                         p["gc_energy"], 1e-9)
        self.assertClose(steps[4].exact_work_j, p["gc_energy"], 1e-9)
        self.assertEqual(steps[4].regime, "rupture")
        for section in steps[1].sections:
            self.assertClose(section.force_n, 0.0, 0.0)
            self.assertClose(section.stored_energy_j, 0.0, 0.0)

    def test_jump_across_one_and_two_thresholds(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        p = interface_params(interface)
        compliance = 1.0 / (1e-4 * 200e9)
        peak_force = p["n_u"]
        d_peak = p["w0"] + compliance * peak_force
        self.assertLess(d_peak, p["wc"])
        soft_target = 4e-4
        self.assertGreater(soft_target, d_peak)
        self.assertLess(soft_target, p["wc"])
        steps = bar.history([0.0, soft_target])
        ref = reference_solve(compliance, p, 0.0, soft_target)
        self.assertEqual(steps[1].regime, "softening")
        self.assertGreater(steps[1].opening_m, p["w0"])
        self.assertLess(steps[1].opening_m, p["wc"])
        self.assertClose(steps[1].opening_m, ref["w"], 1e-8)
        self.assertClose(steps[1].force_n, ref["force"], 1e-8)
        self.assertClose(steps[1].damage, ref["damage"], 1.0)
        self.assertClose(
            steps[1].cumulative_dissipation_j,
            p["gc_energy"] * (ref["w"] - p["w0"]) / p["softening"], 1e-8)
        self.assertClose(steps[1].step_dissipation_j,
                         steps[1].cumulative_dissipation_j, 1e-8)
        self.assertClose(steps[1].stored_energy_j, ref["stored_energy"], 1e-8)
        self.assertClose(
            steps[1].exact_work_j,
            steps[1].stored_energy_j
            + steps[1].cumulative_dissipation_j, 1e-8)
        steps_both = bar.history([0.0, 8e-4])
        self.assertClose(steps_both[1].opening_m, 8e-4, 1e-10)
        self.assertClose(steps_both[1].force_n, 0.0, 0.0)
        self.assertClose(steps_both[1].damage, 1.0, 1.0)
        self.assertClose(steps_both[1].cumulative_dissipation_j,
                         p["gc_energy"], 1e-9)
        self.assertClose(steps_both[1].exact_work_j,
                         p["gc_energy"], 1e-9)
        self.assertClose(steps_both[1].stored_energy_j, 0.0, 0.0)
        self.assertEqual(steps_both[1].regime, "rupture")

    def test_heterogeneous_split_and_boundary_geometry(self):
        materials = [100e9, 150e9, 210e9]
        elements = [
            (1.0, 2e-4, materials[0]),
            (1.5, 0.5e-4, materials[1]),
            (0.5, 1e-4, materials[2]),
        ]
        position, area, stiffness, strength, gc = (
            1.2, 0.8e-4, 2e13, 25e6, 12000.0)
        interface = catory.CohesiveInterface(
            position, area, stiffness, strength, gc)
        p = interface_params(interface)
        compliance = (
            1.0 / (2e-4 * 100e9)
            + 1.5 / (0.5e-4 * 150e9)
            + 0.5 / (1e-4 * 210e9))
        self.assertLess(compliance * p["k_s"], 1.0)
        targets = [0.0, 3e-4, 5e-4, 2e-4, -1e-5, 6e-4]
        bar = catory.CohesiveBar(elements, interface)
        self.assertEqual(bar.node_positions_m,
                         (0.0, 1.0, 1.2, 1.2, 2.5, 3.0))
        self.assertEqual(bar.interface_node_index, 2)
        history = bar.history(targets)
        expected_positions = [0.0, 1.0, 1.2, 1.2, 2.5, 3.0]
        expected_sections = [
            (0.0, 1.0), (1.0, 1.2), (1.2, 2.5), (2.5, 3.0)]
        wm = 0.0
        for record, target in zip(history, targets):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertEqual(len(record.sections), 4)
            self.assertEqual(len(record.nodes), 6)
            self.assertClose(record.opening_m, ref["w"], 1e-8)
            self.assertClose(record.force_n, ref["force"], 1e-8)
            self.assertClose(record.damage, ref["damage"], 1.0)
            self.assertClose(record.stored_energy_j, ref["stored_energy"],
                             1e-8)
            self.assertClose(record.cumulative_dissipation_j,
                             ref["cumulative"], 1e-8)
            self.assertClose(record.exact_work_j, ref["work"], 1e-8)
            self.assertEqual(record.regime, ref["regime"])
            self.assertClose(record.interface.x_m, 1.2, 1.2)
            self.assertEqual([n.x_m for n in record.nodes],
                             expected_positions)
            self.assertEqual(
                [(s.x_left_m, s.x_right_m) for s in record.sections],
                expected_sections)
            self.assertClose(record.interface_state.max_opening_m, wm, wm)
            for section in record.sections:
                self.assertGreater(section.x_right_m, section.x_left_m)
            self.assertClose(record.nodes[-1].x_m, 3.0, 3.0)
            self.assertClose(record.nodes[-1].displacement_m, target, 1.0)
            self.assertClose(
                record.nodes[3].displacement_m
                - record.nodes[2].displacement_m, record.opening_m, 1e-9)
        boundary_steps = catory.CohesiveBar(
            elements, catory.CohesiveInterface(1.0, area, stiffness,
                                               strength, gc)
        ).history([0.0, 3e-4])
        self.assertEqual(len(boundary_steps[1].sections), 3)
        self.assertEqual([n.x_m for n in boundary_steps[1].nodes],
                         [0.0, 1.0, 1.0, 2.5, 3.0])
        self.assertClose(boundary_steps[1].interface.x_m, 1.0, 1.0)

    def test_random_heterogeneous_histories_against_reference(self):
        rng = random.Random(20261227)
        for case in range(3):
            n = rng.randrange(1, 5)
            elements = [
                (rng.uniform(0.4, 1.2), rng.uniform(0.8e-4, 2.0e-4),
                 rng.uniform(80e9, 210e9))
                for _ in range(n)
            ]
            total = sum(item[0] for item in elements)
            interface = catory.CohesiveInterface(
                rng.uniform(0.2, 0.8) * total, 1e-4, 1e13, 30e6, 10000.0)
            bar = catory.CohesiveBar(elements, interface)
            p = interface_params(interface)
            compliance = sum(length / (area * young)
                             for length, area, young in elements)
            if compliance * p["k_s"] >= 0.99:
                continue
            targets = [fraction * p["wc"]
                       for fraction in [0.0, 0.2, 0.5, 0.3,
                                        -0.1, 0.4, 0.7]]
            history = bar.history(targets)
            wm = 0.0
            for step, target in zip(history, targets):
                ref = reference_solve(compliance, p, wm, target)
                wm = ref["w_max"]
                with self.subTest(case=case, target=target):
                    self.assertClose(step.force_n, ref["force"], 1e-8)
                    self.assertClose(step.opening_m, ref["w"], 1e-8)
                    self.assertClose(step.damage, ref["damage"], 1.0)
                    self.assertClose(step.stored_energy_j,
                                     ref["stored_energy"], 1e-8)
                    self.assertClose(step.cumulative_dissipation_j,
                                     ref["cumulative"], 1e-8)
                    self.assertEqual(step.regime, ref["regime"])
                    self.assertLessEqual(
                        step.residual_n, 1e-8 * max(abs(step.force_n), 1.0))


class Contract(Case):
    def test_history_immutability_workdir_and_properties(self):
        interface = catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0)
        bar = catory.CohesiveBar([(1.0, 1e-4, 200e9)], interface)
        with tempfile.TemporaryDirectory() as folder:
            displacements = (value for value in [0.0, 3e-4, -5e-5])
            history = bar.history(displacements, workdir=folder)
            self.assertEqual((Path(folder) / "model.txt").read_text(),
                             bar.to_text([0.0, 3e-4, -5e-5]))
            self.assertTrue(
                (Path(folder) / "results.txt").read_text().endswith("\n"))
        self.assertEqual(history.displacements, (0.0, 3e-4, -5e-5))
        self.assertEqual(len(history), 3)
        self.assertEqual(history.final_step, history.steps[-1])
        self.assertEqual(list(history), list(history.steps))
        step = history[1]
        self.assertIs(history[1], history.steps[1])
        self.assertEqual(step.number, 2)
        self.assertEqual(step.nodes[0].displacement_m, 0.0)
        self.assertEqual(step.nodes[-1].displacement_m, 3e-4)
        self.assertEqual(step.section_strains,
                         tuple(s.strain for s in step.sections))
        self.assertEqual(step.section_stresses_pa,
                         tuple(s.stress_pa for s in step.sections))
        self.assertEqual(step.elements, step.sections)
        before = history.steps
        second = bar.history([-2e-4])
        self.assertEqual(history.steps, before)
        self.assertEqual(len(second), 1)
        for action in (
                lambda: setattr(history, "steps", ()),
                lambda: setattr(step, "force_n", 0.0),
                lambda: setattr(step.nodes[0], "displacement_m", 1.0),
                lambda: setattr(step.sections[0], "strain", 1.0),
                lambda: setattr(step.interface, "damage", 0.0),
                lambda: setattr(bar.elements[0], "length_m", 2.0),
                lambda: setattr(bar.interface, "position_m", 0.2)):
            with self.assertRaises(AttributeError):
                action()

    def test_good_fake_reply_matches_real_history(self):
        bar = catory.CohesiveBar(
            [(1.0, 1e-4, 200e9)],
            catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0))
        displacements = (3e-4, -5e-5)
        real = bar.history(displacements)
        good = engine.run("damage", bar.to_text(displacements))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake-damage"
            path.write_text(
                f"#!{sys.executable}\nimport sys\nsys.stdout.write({good!r})\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            parsed = bar.history(displacements, binary=path)
        self.assertEqual(parsed.steps, real.steps)

    def test_real_binary_status_line_and_timeout(self):
        bar = catory.CohesiveBar(
            [(1.0, 1e-4, 200e9)],
            catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0))
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            bar.history([0.0], binary="/nonexistent/damage")
        self.assertIn("binary argument", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake-damage"
            path.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "if len(sys.argv) != 2: sys.exit(9)\n"
                "sys.stderr.write('damage: line 3: bad interface\\n')\n"
                "sys.exit(2)\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(catory.InputRejected) as caught:
                bar.history([0.0], binary=path)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             bar.to_text([0.0]).splitlines()[2])
            self.assertIn("bad interface", caught.exception.stderr)
            path.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "sys.stderr.write('damage: step 1: boom\\n')\n"
                "sys.exit(1)\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(catory.SolveFailed) as caught:
                bar.history([0.0], binary=path)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("boom", caught.exception.stderr)
            path.write_text(
                f"#!{sys.executable}\nimport time\ntime.sleep(2)\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(catory.SolverError) as caught:
                bar.history([0.0], binary=path, timeout=0.05)
            self.assertIsNone(caught.exception.returncode)

        # Real binary negative checks: snap-back and wc <= w0.
        compliant = catory.CohesiveBar(
            [(1.0, 1e-4, 1e9)],
            catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0))
        with self.assertRaises(catory.InputRejected) as caught:
            compliant.history([0.0])
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIn("snap-back", caught.exception.stderr)
        self.assertEqual(caught.exception.input_line,
                         compliant.to_text([0.0]).splitlines()[2])
        narrow = catory.CohesiveBar(
            [(1.0, 1e-4, 200e9)],
            catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 1.0))
        with self.assertRaises(catory.InputRejected) as caught:
            narrow.history([0.0])
        self.assertIn("bilinear", caught.exception.stderr)


class OutputChecks(Case):
    @classmethod
    def setUpClass(cls):
        cls.bar = catory.CohesiveBar(
            [(1.0, 1e-4, 200e9)],
            catory.CohesiveInterface(0.5, 1e-4, 1e13, 30e6, 10000.0))
        cls.displacements = (3e-4, -5e-5)
        cls.good = engine.run(
            "damage", cls.bar.to_text(cls.displacements))

    def test_bad_replies_are_errors(self):
        lines = self.good.splitlines(keepends=True)

        def find(prefix):
            for i, line in enumerate(lines):
                if line.startswith(prefix):
                    return i
            raise AssertionError(prefix)

        def fields(i):
            return lines[i].rstrip("\n").split()

        def mutate(prefix, column, value):
            copy = list(lines)
            i = find(prefix)
            f = fields(i)
            if value is None:
                del f[column]
            else:
                f[column] = str(value)
            copy[i] = " ".join(f) + "\n"
            return "".join(copy)

        def replace_line(prefix, text):
            copy = list(lines)
            copy[find(prefix)] = text
            return "".join(copy)

        step1 = "step 1 "
        step2 = "step 2 "
        node = "node 2 1 "
        section = "section 2 0 "
        interface = "interface 2 "
        bad = {
            "empty": "",
            "truncated without newline": self.good[:-1],
            "blank line": "\n" + self.good,
            "wrong keyword": mutate("step 1 ", 0, "Step"),
            "wrong step number": mutate("step 1 ", 1, 2),
            "leading zero step": mutate("step 1 ", 1, "01"),
            "bad iteration negative": mutate(step2, 3, -1),
            "bad iteration too large": mutate(step2, 3, 201),
            "bad iteration float": mutate(step2, 3, "0.0"),
            "too few tokens step": mutate(step2, 13, None),
            "too many tokens step": replace_line(
                step2, " ".join(fields(find(step2)) + ["extra"]) + "\n"),
            "non numeric": mutate(step2, 4, "abc"),
            "nan": mutate(step2, 4, "nan"),
            "inf": mutate(step2, 5, "inf"),
            "negative residual": mutate(step2, 4, -1.0),
            "damage above one": mutate(step2, 8, 1.5),
            "damage below zero": mutate(step2, 8, -0.1),
            "decreasing damage": mutate(step2, 8, 0.0),
            "negative step dissipation": mutate(step2, 11, -1.0),
            "decreasing cumulative dissipation": mutate(step2, 12, 0.0),
            "wrong displacement echo": mutate("step 1 ", 2, 0.4),
            "wrong reaction equilibrium": mutate(step2, 6, 0.0),
            "wrong opening": mutate(step2, 7, 0.0),
            "wrong step damage": mutate(step2, 8, 0.5),
            "wrong step tangent": mutate(step2, 9, 0.0),
            "wrong stored total": mutate(step2, 10, 0.0),
            "wrong step dissipation": mutate("step 1 ", 11, 0.0),
            "wrong cumulative": mutate(step2, 12, 0.0),
            "wrong exact work": mutate(step2, 13, 0.0),
            "wrong regime": mutate(step2, 14, "elastic"),
            "unknown regime": mutate(step2, 14, "crushed"),
            "wrong node keyword": mutate(node, 0, "Node"),
            "wrong node step": mutate(node, 1, 1),
            "wrong node index": mutate(node, 2, 2),
            "wrong node position": mutate(node, 3, 2.0),
            "nonzero fixed node": mutate("node 2 0 ", 4, 0.001),
            "wrong right node echo": mutate("node 2 3 ", 4, -0.3),
            "node nan": mutate(node, 4, "nan"),
            "wrong node residual": mutate(node, 5, 1.0),
            "node jump breaks opening": mutate(node, 4, 0.1),
            "too few node tokens": mutate(node, 5, None),
            "wrong section keyword": mutate(section, 0, "Section"),
            "wrong section step": mutate(section, 1, 1),
            "wrong section index": mutate(section, 2, 1),
            "wrong section left": mutate(section, 3, 0.25),
            "wrong section right": mutate(section, 4, 0.75),
            "wrong section strain": mutate(section, 5, 0.5),
            "wrong section stress": mutate(section, 6, 1.0),
            "wrong section force": mutate(section, 7, 1.0),
            "wrong section stiffness": mutate(section, 8, 1.0),
            "negative section energy": mutate(section, 9, -1.0),
            "wrong section energy": mutate(section, 9, 1.0),
            "too few section tokens": mutate(section, 9, None),
            "wrong interface keyword": mutate(interface, 0, "Interface"),
            "wrong interface step": mutate(interface, 1, 1),
            "wrong interface x": mutate(interface, 2, 0.75),
            "wrong interface opening": mutate(interface, 3, 0.0),
            "wrong interface traction": mutate(interface, 4, 1.0),
            "wrong interface force": mutate(interface, 5, 1.0),
            "wrong interface damage": mutate(interface, 6, 0.5),
            "wrong interface secant": mutate(interface, 7, 1.0),
            "wrong interface tangent": mutate(interface, 8, 1.0),
            "negative interface stored": mutate(interface, 9, -1.0),
            "wrong interface stored": mutate(interface, 9, 1.0),
            "wrong interface step dissipation": mutate(
                "interface 1 ", 10, 0.0),
            "wrong interface cumulative": mutate(interface, 11, 0.0),
            "wrong interface regime": mutate(interface, 12, "elastic"),
            "unknown interface regime": mutate(interface, 12, "crushed"),
            "unknown record": replace_line("node 1 0 ", "foo bar\n"),
            "extra record": self.good + "node 2 4 0.5 0.1 0.0\n",
            "missing node": "".join(
                line for line in lines if not line.startswith("node 2 1 ")),
            "missing section": "".join(
                line for line in lines if not line.startswith(section)),
            "missing interface": "".join(
                line for line in lines if not line.startswith(interface)),
            "missing step": "".join(
                line for line in lines if not line.startswith("step 2 ")
                and not line.startswith("node 2 ")
                and not line.startswith(section)
                and not line.startswith(interface)),
            "extra step": self.good + self.good,
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, reply in bad.items():
                with self.subTest(name=name):
                    fake = self._fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        self.bar.history(self.displacements, binary=fake)

    def test_parser_accepts_comment_headers(self):
        steps = _parse_history(
            self.bar, self.displacements, "# extra header\n" + self.good)
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps, self.bar.history(self.displacements).steps)

    def _fake(self, folder, output):
        path = Path(folder) / "fake-damage"
        body = (
            "import sys\n"
            "if len(sys.argv) != 2: sys.exit(9)\n"
            f"sys.stdout.write({output!r})\n")
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_block_mutations_targeting_physics(self):
        # Mutate both fields consistently so a single law-consistency check
        # rejects a physically impossible state.
        lines = self.good.splitlines(keepends=True)

        def find(prefix):
            for i, line in enumerate(lines):
                if line.startswith(prefix):
                    return i
            raise AssertionError(prefix)

        def mutate_both(prefix, column, value):
            """Change the same column on all records with this prefix."""
            copy = list(lines)
            for i, line in enumerate(copy):
                if line.startswith(prefix):
                    fields = line.split()
                    fields[column] = str(value)
                    copy[i] = " ".join(fields) + "\n"
            return "".join(copy)

        # Step and interface opening both altered; node jump still differs.
        interface_prefix = "interface 2 "
        bad = mutate_both("step 2 ", 7, 0.0)
        idx = find(interface_prefix)
        fields = bad.splitlines(keepends=True)[idx].split()
        fields[3] = "0.0"
        bad_lines = bad.splitlines(keepends=True)
        bad_lines[idx] = " ".join(fields) + "\n"
        with self.assertRaises(catory.OutputError):
            _parse_history(self.bar, self.displacements, "".join(bad_lines))
        # Step and interface damage both rewritten without changing node fields.
        with self.assertRaises(catory.OutputError):
            _parse_history(self.bar, self.displacements,
                           mutate_both(interface_prefix, 6, 0.0))


class ExampleAndVTU(Case):
    def test_example_real_history_and_vtu(self):
        example = PACKAGE / "examples" / "cohesive_bar.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PACKAGE)
        with tempfile.TemporaryDirectory() as folder:
            vtu = Path(folder) / "cohesive.vtu"
            result = subprocess.run(
                [sys.executable, str(example), str(vtu)],
                capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("same final state", result.stdout)
            self.assertIn("wrote VTU", result.stdout)
            self.assertTrue(vtu.is_file())
            root = ET.parse(vtu).getroot()
            piece = root.find(".//Piece")
            self.assertEqual(piece.attrib["NumberOfPoints"], "5")
            self.assertEqual(piece.attrib["NumberOfCells"], "3")
            points = [float(v) for v in
                      piece.find('.//Points/DataArray').text.split()]
            xs = points[0::3]
            self.assertEqual(xs, [0.0, 0.5, 0.5, 0.6, 1.5])
            self.assertEqual(xs[1], xs[2])
            fields = root.findall("./UnstructuredGrid/FieldData/DataArray")
            self.assertEqual(len(fields), 11)
            for field in fields:
                self.assertEqual(field.get("NumberOfTuples"), "1")
                self.assertTrue(math.isfinite(float(field.text)))
            arrays = {}
            for data in (piece.findall(".//PointData/DataArray")
                         + piece.findall(".//CellData/DataArray")
                         + fields):
                name = data.attrib["Name"]
                arrays[name] = data
            for name in (
                    "displacement_m", "residual_N", "strain", "stress_Pa",
                    "force_N", "stiffness_N_m", "stored_energy_J",
                    "interface_opening_m", "interface_traction_Pa",
                    "interface_force_N", "interface_damage",
                    "interface_secant_stiffness_N_m",
                    "interface_tangent_N_m", "interface_stored_energy_J",
                    "interface_step_dissipation_J",
                    "interface_cumulative_dissipation_J"):
                self.assertIn(name, arrays, name)
            displacement = [float(v) for v in
                            arrays["displacement_m"].text.split()]
            self.assertEqual(len(displacement), 15)
            ux = displacement[0::3]
            self.assertEqual(ux[0], 0.0)
            self.assertAlmostEqual(ux[-1], 1e-4, delta=1e-15)
            opening = float(arrays["interface_opening_m"].text)
            self.assertAlmostEqual(ux[2] - ux[1], opening, delta=1e-15)
            self.assertNotEqual(ux[1], ux[2])
            self.assertTrue(math.isfinite(opening))
            connectivity = [
                int(v) for v in arrays_connectivity(root).text.split()]
            cells = [connectivity[i:i + 2]
                     for i in range(0, len(connectivity), 2)]
            self.assertEqual(cells, [[0, 1], [2, 3], [3, 4]])
            for name in ("strain", "stress_Pa", "force_N",
                         "stiffness_N_m", "stored_energy_J"):
                values = [float(v) for v in arrays[name].text.split()]
                self.assertEqual(len(values), 3)
                self.assertTrue(all(math.isfinite(v) for v in values))
            residuals = [float(v) for v in arrays["residual_N"].text.split()]
            self.assertEqual(len(residuals), 5)
            self.assertTrue(all(math.isfinite(v) for v in residuals))
            for name in ("interface_x_m", "interface_max_opening_m",
                         "interface_traction_Pa", "interface_force_N",
                         "interface_damage", "interface_secant_stiffness_N_m",
                         "interface_tangent_N_m", "interface_stored_energy_J",
                         "interface_step_dissipation_J",
                         "interface_cumulative_dissipation_J"):
                self.assertTrue(math.isfinite(
                    float(arrays[name].text.strip())))

    def test_example_without_vtu_and_bad_usage(self):
        example = PACKAGE / "examples" / "cohesive_bar.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PACKAGE)
        result = subprocess.run(
            [sys.executable, str(example)], capture_output=True, text=True,
            timeout=120, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("interface x =", result.stdout)
        self.assertNotIn("wrote VTU", result.stdout)
        result = subprocess.run(
            [sys.executable, str(example), "a.vtu", "b.vtu"],
            capture_output=True, text=True, timeout=120, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("usage:", result.stderr)


def arrays_connectivity(root):
    for data in root.findall(".//Cells/DataArray"):
        if data.attrib.get("Name") == "connectivity":
            return data
    raise AssertionError("connectivity missing")


if __name__ == "__main__":
    unittest.main()
