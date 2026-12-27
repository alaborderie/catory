"""End-to-end tests of the Python wrapper around `finite_strain`.

Positive tests always run the real Blood binary; the closed-form values and
the independent common-force bisection below are derived from the documented
law and import nothing from Blood. Malformed-output and status tests use
stand-in executables only to produce invalid replies.
"""

import math
import os
import random
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine  # noqa: E402
from catory.finite_strain import _parse_history  # noqa: E402

class EnergyScaling(unittest.TestCase):
    def test_tiny_strain_keeps_representable_energy(self):
        bar = catory.FiniteStrainBar([(1., 1., 1e200)])
        output = """step 1 1e-170 0 0.0 1e30 -1e30 1e200 5e-141 5e-141
node 1 0 0.0 0.0 -1e30
node 1 1 1.0 1e-170 1e30
element 1 0 1.0 1e-170 1e30 1e200 1e200 1e30 1.0 5e-141 5e-141
"""
        _parse_history(bar, (1e-170,), output)
        for displacement in (1e-170, -1e-170):
            step = bar.history([displacement]).final_step
            self.assertTrue(math.isclose(step.stored_energy_j, 5e-141, rel_tol=1e-14))
        with self.assertRaises(catory.OutputError):
            broken = output.replace("1e200 5e-141", "1e200 0").replace(
                "1.0 5e-141 5e-141", "1.0 0 0")
            _parse_history(bar, (1e-170,), broken)

    def test_subnormal_energy_rounding(self):
        step = catory.FiniteStrainBar([(1, 1, 1.05e20)]).history([1e-170]).final_step
        self.assertEqual(step.stored_energy_j, 5.25e-321)

    def test_large_stiffness_bound(self):
        step = catory.FiniteStrainBar([(1, 1, 1e308)] * 2).history([2.]).final_step
        self.assertEqual(step.residual_n, 0.)
        self.assertAlmostEqual(step.force_n / 1e308, .75)

    def test_roundoff_limited_equilibrium(self):
        for sections, d in (([(1, 1, 1), (1, 10000, 1)], .1),
                            ([(1, 1, 1)] * 1000, 1.)):
            step = catory.FiniteStrainBar(sections).history([d]).final_step
            self.assertLess(step.residual_n, 1e-12 * abs(step.force_n))
            self.assertGreater(step.stored_energy_j, 0.)


REL = 1e-8


def reference_p(young, strain):
    return 0.5 * young * strain * (2.0 + strain) / (1.0 + strain)


def reference_c(young, strain):
    stretch = 1.0 + strain
    return 0.5 * young * (1.0 + 1.0 / (stretch * stretch))


def reference_w(young, strain):
    if abs(strain) <= 0.01:
        term = strain * strain
        value = 2.0 * term
        for k in range(3, 30):
            term *= strain
            value += 2.0 * (-1.0) ** k / k * term
        return 0.25 * young * value
    return 0.25 * young * (
        strain * (2.0 + strain) - 2.0 * math.log1p(strain))


def stretch_from_force(force, area, young):
    return math.exp(math.asinh(force / (area * young)))


def common_force(elements, target):
    if target == 0.0:
        return 0.0

    def extension(force):
        total = 0.0
        for length, area, young in elements:
            total += length * (stretch_from_force(force, area, young) - 1.0)
        return total

    low, high = -1.0, 1.0
    while extension(low) > target:
        low *= 2.0
    while extension(high) < target:
        high *= 2.0
    for _ in range(120):
        mid = 0.5 * (low + high)
        if mid == low or mid == high:
            break
        if extension(mid) < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale, label=""):
        self.assertLessEqual(
            abs(got - expected), REL * max(abs(scale), abs(expected)),
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")


class Construction(Case):
    def test_element_and_bar_geometry(self):
        element = catory.FiniteStrainElement(2, 1e-4, 200e9)
        self.assertEqual(element.length_m, 2.0)
        self.assertEqual(element.area_m2, 1e-4)
        self.assertEqual(element.young_pa, 200e9)
        self.assertEqual(element.volume_m3, 2e-4)

        bar = catory.FiniteStrainBar([
            element,
            (0.5, 2e-4, 200e9),
            catory.FiniteStrainElement(1.5, 0.5e-4, 100e9),
        ])
        self.assertEqual(len(bar.elements), 3)
        self.assertEqual(bar.node_positions_m, (0.0, 2.0, 2.5, 4.0))
        self.assertEqual(bar, catory.FiniteStrainBar([
            (2.0, 1e-4, 200e9), (0.5, 2e-4, 200e9),
            (1.5, 0.5e-4, 100e9)]))
        self.assertEqual(hash(bar), hash(catory.FiniteStrainBar(bar.elements)))

        with self.assertRaises(AttributeError):
            setattr(element, "young_pa", 1.0)
        with self.assertRaises(AttributeError):
            setattr(bar, "elements", ())

    def test_element_and_bar_rejections(self):
        bad_elements = (
            (0.0, 1e-4, 200e9), (-1.0, 1e-4, 200e9),
            (1.0, 0.0, 200e9), (1.0, -1e-4, 200e9),
            (1.0, 1e-4, 0.0), (1.0, 1e-4, -1.0),
            (math.nan, 1e-4, 200e9), (math.inf, 1e-4, 200e9),
            (1.0, 1e-4, math.inf), (1e-400, 1e-4, 200e9),
            (1.0, 1e-400, 200e9), (1.0, 1e-4, 1e-400),
            (1e308, 1e308, 200e9), (1e-200, 1e-200, 200e9),
            ("1", 1e-4, 200e9), (1.0, 1e-4, None),
        )
        for values in bad_elements:
            with self.subTest(values=values):
                with self.assertRaises(catory.ModelError):
                    catory.FiniteStrainElement(*values)

        for elements in (
            [], (), "", b"x", 1, None, [object()], [(1.0, 1e-4)],
            [(1.0, 1e-4, 200e9, 1.0)], ["abc"],
            [(1.0, 1e-4, 200e9)] * 100001,
            [(1e308, 1e-4, 200e9), (1e308, 1e-4, 200e9)],
        ):
            with self.subTest(elements=str(elements)[:60]):
                with self.assertRaises(catory.ModelError):
                    catory.FiniteStrainBar(elements)

    def test_text_format_and_displacement_validation(self):
        bar = catory.FiniteStrainBar([
            (1.0, 1e-4, 210e9),
            catory.FiniteStrainElement(0.5, 2e-4, 210e9),
            (0.25, 3e-4, 70e9),
        ])
        self.assertEqual(
            bar.to_text([0.0, 0.001]),
            "material material_1 210000000000.0\n"
            "material material_2 70000000000.0\n"
            "element 1.0 0.0001 material_1\n"
            "element 0.5 0.0002 material_1\n"
            "element 0.25 0.0003 material_2\n"
            "displacement 0.0\n"
            "displacement 0.001\n")
        self.assertIn("material material_1 100000000000.0\n",
                      catory.FiniteStrainBar([(1.0, 1e-4, 100e9)]).to_text([0.0]))
        bad = ([], (), "", b"0.001", 1, None, [math.nan], [math.inf],
               [-math.inf], [True], ["0.001"], [5e-324], [0.0, math.nan],
               [0.0, -math.inf], (value for value in []))
        for displacements in bad:
            with self.subTest(displacements=displacements):
                with self.assertRaises(catory.ModelError):
                    bar.to_text(displacements)
                with self.assertRaises(catory.ModelError):
                    bar.history(displacements, binary="/nonexistent/finite_strain")


class Substitution(Case):
    def test_from_plastic_chain_copies_geometry_and_young_only(self):
        steel = catory.PlasticMaterial(200e9, 200e6, 20e9)
        steel_other = catory.PlasticMaterial(200e9, 800e6, 0.0)
        soft = catory.PlasticMaterial(100e9, 150e6, 10e9)
        geometry = [(0.5, 100e-6), (1.5, 200e-6)]
        chain = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, steel),
            catory.ChainElement(1.5, 200e-6, soft),
        ])
        same_e = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, steel_other),
            catory.ChainElement(1.5, 200e-6, catory.PlasticMaterial(
                100e9, 900e6, 5e9)),
        ])
        other_e = catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, soft),
            catory.ChainElement(1.5, 200e-6, steel),
        ])
        bar = catory.FiniteStrainBar.from_plastic_chain(chain)
        self.assertEqual(bar.node_positions_m, chain.node_positions_m)
        self.assertEqual(
            [(e.length_m, e.area_m2, e.young_pa) for e in bar.elements],
            [(length, area, chain.elements[i].material.young_pa)
             for i, (length, area) in enumerate(geometry)])
        self.assertEqual(bar, catory.FiniteStrainBar.from_plastic_chain(same_e))
        self.assertNotEqual(bar, catory.FiniteStrainBar.from_plastic_chain(other_e))
        self.assertFalse(hasattr(bar.elements[0], "material"))
        self.assertFalse(hasattr(bar, "initial_states"))

        for bad in (None, 1, "chain", catory.FiniteStrainElement(1, 1e-4, 1.0)):
            with self.subTest(bad=bad):
                with self.assertRaises(catory.ModelError):
                    catory.FiniteStrainBar.from_plastic_chain(bad)

    def test_same_geometry_and_displacement_history_are_comparable(self):
        material = catory.PlasticMaterial(200e9, 400e6, 20e9)
        chain = catory.PlasticChain([
            catory.ChainElement(1.0, 1e-4, material),
            catory.ChainElement(0.5, 2e-4, material),
        ])
        bar = catory.FiniteStrainBar.from_plastic_chain(chain)
        displacements = [0.0, 0.002, -0.001, 0.003, 0.0]
        history = bar.history(displacements)
        self.assertEqual(history.displacements, tuple(displacements))
        self.assertEqual(len(history), len(displacements))
        # Same geometry and E as the chain; the finite-strain result is fully
        # determined by them and contains no plastic state.
        again = catory.FiniteStrainBar.from_plastic_chain(chain).history(
            displacements)
        self.assertEqual(history.steps, again.steps)
        for step in history:
            self.assertEqual(len(step.nodes), 3)
            self.assertEqual(len(step.elements), 2)
            self.assertLessEqual(step.residual_n, 1e-9 * max(step.force_n, 1.0))
        self.assertAlmostEqual(history.final_step.force_n, 0.0, delta=1e-12)


class LinearLimit(Case):
    def test_single_element_small_strain_matches_linear_bar(self):
        young, length, area = 200e9, 2.0, 1e-4
        bar = catory.FiniteStrainBar([(length, area, young)])
        for eps in (1e-4, 1e-6, 1e-8):
            with self.subTest(eps=eps):
                step = bar.history([eps * length]).final_step
                element = step.elements[0]
                linear_force = young * area * eps
                linear_stiffness = young * area / length
                linear_energy = 0.5 * young * area * length * eps * eps
                self.assertClose(element.force_n,
                                 area * reference_p(young, eps), linear_force,
                                 "exact law force")
                self.assertClose(step.tangent_stiffness_n_m,
                                 area * reference_c(young, eps) / length,
                                 linear_stiffness, "exact law stiffness")
                self.assertClose(element.energy_j,
                                 area * length * reference_w(young, eps),
                                 linear_energy, "exact law energy")
                self.assertClose(element.stretch, 1.0 + eps, 1.0 + eps,
                                 "stretch")
                self.assertClose(element.strain, eps, eps, "strain")
                self.assertEqual(step.iterations, 0)
                self.assertEqual(step.residual_n, 0.0)
                self.assertEqual(step.nodes[0].residual_n, -element.force_n)
                self.assertEqual(step.nodes[1].residual_n, element.force_n)
                rel_force = abs(element.force_n - linear_force) / linear_force
                rel_energy = abs(element.energy_j - linear_energy) / linear_energy
                self.assertLess(rel_force, 0.6 * eps)
                self.assertGreater(rel_force, 0.4 * eps)
                self.assertLess(rel_energy, 0.4 * eps)
                self.assertGreater(rel_energy, 0.2 * eps)

    def test_heterogeneous_small_strain_converges_to_linear_series(self):
        elements = [
            (1.0, 1e-4, 100e9),
            (0.5, 2e-4, 200e9),
            (1.5, 0.7e-4, 100e9),
        ]
        total = sum(length for length, _, _ in elements)
        compliance = sum(length / (area * young)
                         for length, area, young in elements)
        bar = catory.FiniteStrainBar(elements)
        errors = []
        for scale in (1e-6, 1e-8):
            target = scale * total
            step = bar.history([target]).final_step
            linear_force = target / compliance
            rel = abs(step.force_n - linear_force) / abs(linear_force)
            errors.append(rel)
            self.assertLess(rel, 0.01)
            self.assertLessEqual(step.residual_n,
                                 1e-12 * max(abs(step.force_n), 1.0))
            expected_u = 0.0
            for index, (length, area, young) in enumerate(elements):
                expected_u += linear_force * length / (area * young)
                node = step.nodes[index + 1]
                self.assertLessEqual(
                    abs(node.displacement_m - expected_u),
                    1e-4 * max(abs(expected_u), 1e-15),
                    f"u node {index + 1} at scale {scale}")
            self.assertClose(step.reaction_left_n, -step.force_n,
                             max(abs(step.force_n), 1.0), "reaction")
        # First-order relative error in strain scales by 100 when scaled by 100.
        self.assertLess(errors[1], 0.05 * errors[0])


class LargeDisplacement(Case):
    def test_single_element_large_tension_diverges_from_linear(self):
        young, length, area = 200e9, 2.0, 1e-4
        bar = catory.FiniteStrainBar([(length, area, young)])
        step = bar.history([2.0]).final_step
        element = step.elements[0]
        self.assertClose(element.stretch, 2.0, 2.0, "F")
        self.assertClose(element.strain, 1.0, 1.0, "F-1")
        self.assertClose(element.nominal_stress_pa, 0.75 * young, young, "P")
        self.assertClose(element.tangent_pa, 0.625 * young, young, "C")
        self.assertClose(element.force_n, 15e6, 15e6, "force")
        self.assertClose(step.reaction_left_n, -15e6, 15e6, "reaction")
        self.assertClose(step.tangent_stiffness_n_m, 6.25e6, 6.25e6,
                         "tangent stiffness")
        expected_energy = 0.25 * young * area * length * (
            3.0 - 2.0 * math.log(2.0))
        self.assertClose(element.energy_j, expected_energy, expected_energy,
                         "stored energy")
        self.assertGreater(step.stored_energy_j, step.trapezoid_work_j)
        linear_force = young * area * (2.0 / length)
        linear_energy = 0.5 * young * area * length * (2.0 / length) ** 2
        self.assertAlmostEqual(element.force_n / linear_force, 0.75, places=12)
        self.assertLess(element.force_n, 0.9 * linear_force)
        self.assertLess(step.stored_energy_j, linear_energy)
        self.assertLess(element.tangent_pa, young)
        self.assertEqual(step.iterations, 0)
        self.assertEqual(step.residual_n, 0.0)

    def test_near_collapse_compression_stays_positive_and_diverges(self):
        elements = [(1.0, 1e-4, 100e9), (1.0, 2e-4, 200e9)]
        bar = catory.FiniteStrainBar(elements)
        target = -1.99
        step = bar.history([target]).final_step
        force = common_force(elements, target)
        self.assertClose(step.force_n, force, abs(force), "common force")
        self.assertClose(step.reaction_left_n, -force, abs(force), "reaction")
        self.assertLess(step.residual_n, 1e-8 * max(abs(force), 1.0))
        self.assertGreater(step.iterations, 0)
        for element in step.elements:
            self.assertGreater(element.stretch, 0.0)
            self.assertLess(element.stretch, 0.02)
            self.assertGreater(element.energy_j, 0.0)
            self.assertGreater(element.nominal_stress_pa, -1e99)
        compliance = sum(length / (area * young)
                         for length, area, young in elements)
        linear_force = target / compliance
        self.assertGreater(abs(step.force_n), 5.0 * abs(linear_force))
        self.assertNotAlmostEqual(step.elements[0].stretch,
                                  step.elements[1].stretch, places=3)

    def test_impossible_compression_and_overflow(self):
        bar = catory.FiniteStrainBar([(1.0, 1e-4, 200e9)])
        for displacement in (-1.0, -1.5, -2.0):
            with self.subTest(displacement=displacement):
                with self.assertRaises(catory.InputRejected) as caught:
                    bar.history([displacement])
                self.assertEqual(caught.exception.returncode, 2)
                self.assertIn("stretch", str(caught.exception))
                self.assertIsNotNone(caught.exception.input_line)
        with self.assertRaises(catory.SolveFailed) as caught:
            bar.history([1e150])
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("range", str(caught.exception))

    def test_path_independence_and_repeated_targets(self):
        elements = [(1.0, 1.2e-4, 90e9), (0.8, 0.7e-4, 160e9),
                    (1.4, 1.8e-4, 210e9)]
        bar = catory.FiniteStrainBar(elements)
        history = [0.0, 0.8, 0.2, -0.4, 0.8, 0.0, -0.4, 0.0, 0.2, 0.8]
        result = bar.history(history)
        by_target = {}
        for step in result:
            if step.displacement_m in by_target:
                first = by_target[step.displacement_m]
                self.assertClose(step.force_n, first.force_n,
                                 max(abs(first.force_n), 1.0), "repeat force")
                self.assertClose(step.reaction_left_n, first.reaction_left_n,
                                 max(abs(first.reaction_left_n), 1.0),
                                 "repeat reaction")
                self.assertClose(step.stored_energy_j, first.stored_energy_j,
                                 max(abs(first.stored_energy_j), 1e-12),
                                 "repeat energy")
                for node_a, node_b in zip(first.nodes, step.nodes):
                    self.assertAlmostEqual(node_a.displacement_m,
                                           node_b.displacement_m, delta=1e-12)
                for element_a, element_b in zip(first.elements, step.elements):
                    self.assertClose(element_a.stretch, element_b.stretch,
                                     max(element_b.stretch, 1.0), "repeat F")
                    self.assertClose(element_a.energy_j, element_b.energy_j,
                                     max(element_b.energy_j, 1e-12),
                                     "repeat element energy")
            else:
                by_target[step.displacement_m] = step
        zero = by_target[0.0]
        self.assertEqual(zero.force_n, 0.0)
        self.assertEqual(zero.stored_energy_j, 0.0)
        for node in zero.nodes:
            self.assertEqual(node.displacement_m, 0.0)
        for element in zero.elements:
            self.assertEqual(element.stretch, 1.0)
            self.assertEqual(element.nominal_stress_pa, 0.0)
            self.assertEqual(element.energy_j, 0.0)
        for target, step in by_target.items():
            if target > 0.0:
                self.assertGreater(step.force_n, 0.0)
            elif target < 0.0:
                self.assertLess(step.force_n, 0.0)

    def test_random_heterogeneous_histories_against_common_force(self):
        rng = random.Random(20261227)
        for case in range(5):
            n = rng.randrange(2, 6)
            elements = [
                (rng.uniform(0.5, 1.5), rng.uniform(0.8e-4, 2.0e-4),
                 rng.uniform(80e9, 210e9))
                for _ in range(n)
            ]
            total = sum(element[0] for element in elements)
            history = [fraction * total
                       for fraction in [0.0, 0.6, -0.25, 0.0, 0.4, -0.4, 0.7, 0.0]]
            bar = catory.FiniteStrainBar(elements)
            result = bar.history(history)
            self.assertEqual(result.displacements, tuple(history))
            for step, target in zip(result, history):
                force = common_force(elements, target)
                with self.subTest(case=case, target=target):
                    self.assertClose(step.force_n, force,
                                     max(abs(force), 1e-8), "common force")
                    self.assertClose(step.reaction_left_n, -force,
                                     max(abs(force), 1e-8), "reaction")
                    expected_u = 0.0
                    compliance = 0.0
                    for index, (length, area, young) in enumerate(elements):
                        stretch = stretch_from_force(force, area, young)
                        strain = stretch - 1.0
                        element = step.elements[index]
                        expected_u += length * strain
                        p = reference_p(young, strain)
                        c = reference_c(young, strain)
                        w = reference_w(young, strain)
                        k = area * c / length
                        compliance += 1.0 / k
                        self.assertClose(element.stretch, stretch,
                                         max(stretch, 1.0), "stretch")
                        self.assertClose(element.nominal_stress_pa, p,
                                         max(abs(p), 1e-8), "P")
                        self.assertClose(element.force_n, area * p,
                                         max(abs(area * p), 1e-8), "N")
                        self.assertClose(element.energy_j, area * length * w,
                                         max(abs(area * length * w), 1e-9), "U")
                        node = step.nodes[index + 1]
                        self.assertClose(node.displacement_m, expected_u,
                                         max(abs(expected_u), 1e-9), "u")
                    self.assertClose(step.tangent_stiffness_n_m,
                                     1.0 / compliance, 1.0 / compliance,
                                     "series tangent")
                    self.assertLessEqual(
                        step.residual_n, 1e-8 * max(abs(force), 1.0))


class Contract(Case):
    def test_history_immutability_workdir_and_properties(self):
        bar = catory.FiniteStrainBar([
            (1.0, 1e-4, 200e9), (0.5, 2e-4, 100e9)])
        with tempfile.TemporaryDirectory() as folder:
            displacements = (value for value in [0.0, 0.4, -0.2])
            history = bar.history(displacements, workdir=folder)
            self.assertEqual((Path(folder) / "model.txt").read_text(),
                             bar.to_text([0.0, 0.4, -0.2]))
            self.assertTrue(
                (Path(folder) / "results.txt").read_text().endswith("\n"))
        self.assertEqual(history.displacements, (0.0, 0.4, -0.2))
        self.assertEqual(len(history), 3)
        self.assertEqual(history.final_step, history.steps[-1])
        self.assertEqual(list(history), list(history.steps))
        self.assertEqual(history[:2], history.steps[:2])
        step = history[1]
        self.assertIs(history[1], history.steps[1])
        self.assertEqual(step.number, 2)
        self.assertEqual(step.nodes[0].displacement_m, 0.0)
        self.assertEqual(step.nodes[-1].displacement_m, 0.4)
        self.assertEqual(step.node_displacements_m,
                         tuple(node.displacement_m for node in step.nodes))
        self.assertEqual(step.element_forces_n,
                         tuple(element.force_n for element in step.elements))
        self.assertEqual(step.element_stretches,
                         tuple(element.stretch for element in step.elements))
        before = history.steps
        second = bar.history([-0.25])
        self.assertEqual(history.steps, before)
        self.assertEqual(history[1], step)
        self.assertEqual(len(second), 1)
        self.assertEqual(bar, catory.FiniteStrainBar([
            (1.0, 1e-4, 200e9), (0.5, 2e-4, 100e9)]))
        for action in (
                lambda: setattr(history, "steps", ()),
                lambda: setattr(step, "force_n", 0.0),
                lambda: setattr(step.nodes[0], "displacement_m", 1.0),
                lambda: setattr(step.elements[0], "stretch", 1.0),
                lambda: setattr(bar.elements[0], "length_m", 2.0)):
            with self.assertRaises(AttributeError):
                action()

    def test_good_fake_reply_matches_real_history(self):
        bar = catory.FiniteStrainBar([
            (1.0, 1e-4, 200e9), (0.5, 2e-4, 100e9)])
        displacements = (0.2, -0.1)
        real = bar.history(displacements)
        good = engine.run("finite_strain", bar.to_text(displacements))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake-finite-strain"
            path.write_text(
                f"#!{sys.executable}\nimport sys\nsys.stdout.write({good!r})\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            parsed = bar.history(displacements, binary=path)
        self.assertEqual(parsed.steps, real.steps)

    def test_example_script_runs_on_real_binary(self):
        example = PACKAGE / "examples" / "finite_strain.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PACKAGE)
        result = subprocess.run(
            [sys.executable, str(example)], capture_output=True, text=True,
            timeout=120, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Single element: finite-strain hyperelastic bar",
                      result.stdout)
        self.assertIn("FiniteStrainBar from PlasticChain", result.stdout)
        self.assertIn("no plastic state", result.stdout)

    def test_real_binary_status_and_line_diagnostics(self):
        bar = catory.FiniteStrainBar([(1.0, 1e-4, 200e9)])
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            bar.history([0.0], binary="/nonexistent/finite_strain")
        self.assertIn("binary argument", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake-finite-strain"
            path.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "if len(sys.argv) != 2: sys.exit(9)\n"
                "sys.stderr.write('finite_strain: line 3: bad element\\n')\n"
                "sys.exit(2)\n")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(catory.InputRejected) as caught:
                bar.history([0.0], binary=path)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             bar.to_text([0.0]).splitlines()[2])
            self.assertIn("bad element", caught.exception.stderr)
            path.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "sys.stderr.write('finite_strain: step 1: boom\\n')\n"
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


class OutputChecks(Case):
    @classmethod
    def setUpClass(cls):
        cls.bar = catory.FiniteStrainBar([
            (1.0, 1e-4, 200e9), (0.75, 0.5e-4, 100e9)])
        cls.displacements = (0.3, -0.2)
        cls.good = engine.run(
            "finite_strain", cls.bar.to_text(cls.displacements))

    def _fake(self, folder, output):
        path = Path(folder) / "fake-finite-strain"
        body = (
            "import sys\n"
            "if len(sys.argv) != 2: sys.exit(9)\n"
            f"sys.stdout.write({output!r})\n")
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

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

        step2 = "step 2 "
        node = "node 2 1 "
        element = "element 2 0 "
        bad = {
            "empty": "",
            "truncated without newline": self.good[:-1],
            "blank line": "\n" + self.good,
            "wrong keyword": mutate("step 1 ", 0, "Step"),
            "wrong step number": mutate("step 1 ", 1, 2),
            "leading zero step": mutate("step 1 ", 1, "01"),
            "bad iteration negative": mutate(step2, 3, -1),
            "bad iteration too large": mutate(step2, 3, 61),
            "bad iteration float": mutate(step2, 3, "1.0"),
            "too few tokens step": mutate(step2, 9, None),
            "too many tokens step": replace_line(
                step2, " ".join(fields(find(step2)) + ["extra"]) + "\n"),
            "non numeric": mutate(step2, 4, "abc"),
            "nan": mutate(step2, 4, "nan"),
            "inf": mutate(step2, 5, "inf"),
            "negative residual": mutate(step2, 4, -1.0),
            "zero tangent": mutate(step2, 7, 0.0),
            "negative tangent": mutate(step2, 7, -1.0),
            "negative stored": mutate(step2, 8, -1.0),
            "wrong displacement echo": mutate("step 1 ", 2, 0.4),
            "wrong reaction equilibrium": mutate(step2, 6, 0.0),
            "wrong summary force": mutate(step2, 5, 1.0),
            "wrong trapezoid work": mutate(step2, 9, 0.0),
            "wrong stored total": mutate(step2, 8, 1.0),
            "wrong tangent global": mutate(step2, 7, 1.0),
            "wrong node keyword": mutate(node, 0, "Node"),
            "wrong node step": mutate(node, 1, 1),
            "wrong node index": mutate(node, 2, 2),
            "wrong node position": mutate(node, 3, 2.0),
            "nonzero fixed node": mutate("node 2 0 ", 4, 0.001),
            "wrong right node echo": mutate("node 2 2 ", 4, -0.3),
            "node nan": mutate(node, 4, "nan"),
            "wrong node residual": mutate(node, 5, 1.0),
            "node displacement breaks element strain": mutate(node, 4, 0.1),
            "too few node tokens": mutate(node, 5, None),
            "wrong element keyword": mutate(element, 0, "Element"),
            "wrong element step": mutate(element, 1, 1),
            "wrong element index": mutate(element, 2, 1),
            "zero stretch": mutate(element, 3, 0.0),
            "negative stretch": mutate(element, 3, -1.0),
            "wrong element stretch": mutate(element, 3, 1.5),
            "wrong element strain": mutate(element, 4, 0.5),
            "wrong element stress": mutate(element, 5, 1.0),
            "wrong element tangent": mutate(element, 6, 1.0),
            "wrong element stiffness": mutate(element, 7, 1.0),
            "wrong element force": mutate(element, 8, 1.0),
            "zero current length": mutate(element, 9, 0.0),
            "wrong current length": mutate(element, 9, 2.0),
            "negative energy density": mutate(element, 10, -1.0),
            "wrong energy density": mutate(element, 10, 1.0),
            "negative energy": mutate(element, 11, -1.0),
            "wrong energy": mutate(element, 11, 1.0),
            "too few element tokens": mutate(element, 11, None),
            "unknown record": replace_line("node 1 0 ", "foo bar\n"),
            "extra record": self.good + "node 2 1 1.0 0.2 0.0\n",
            "missing node": "".join(
                line for line in lines if not line.startswith("node 2 1 ")),
            "missing element": "".join(
                line for line in lines if not line.startswith("element 2 1 ")),
            "missing step": "".join(
                line for line in lines if not line.startswith("step 2 ")
                and not line.startswith("node 2 ")
                and not line.startswith("element 2 ")),
            "extra step": self.good + self.good,
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, reply in bad.items():
                with self.subTest(name=name):
                    fake = self._fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        self.bar.history(self.displacements, binary=fake)

    def test_parser_accepts_comment_headers(self):
        steps = _parse_history(self.bar, self.displacements, self.good)
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps, self.bar.history(self.displacements).steps)


if __name__ == "__main__":
    unittest.main()
