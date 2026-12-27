"""End-to-end tests of the Python wrapper around `plastic chain`.

Positive tests always run the real Blood binary; the closed-form oracle below
uses exact rational arithmetic from the constitutive equations and imports
nothing from Blood. Malformed-output and status tests use stand-in executables
only to produce invalid replies.
"""

import itertools
import math
import stat
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import engine  # noqa: E402

REL = 1e-8


def _oracle(material, strains):
    """Exact uniaxial return mapping with linear isotropic hardening."""
    young = Fraction(material.young_pa)
    yield0 = Fraction(material.initial_yield_pa)
    hardening = Fraction(material.hardening_pa)
    zero = Fraction(0)
    eps_prev = zero
    eps_p = zero
    alpha = zero
    dissipation = zero
    out = []
    for target in strains:
        target = target if isinstance(target, Fraction) else Fraction(target)
        increment = target - eps_prev
        eps_prev = target
        trial = young * (target - eps_p)
        yield_old = yield0 + hardening * alpha
        if abs(trial) <= yield_old:
            sigma = trial
            current_yield = yield_old
            tangent = young
            ddiss = zero
            plastic = False
        else:
            dgamma = (abs(trial) - yield_old) / (young + hardening)
            sign = Fraction(1) if trial > 0 else Fraction(-1)
            eps_p = eps_p + sign * dgamma
            alpha = alpha + dgamma
            current_yield = yield0 + hardening * alpha
            sigma = sign * current_yield
            tangent = young * hardening / (young + hardening) if hardening > 0 else zero
            ddiss = yield0 * dgamma
            dissipation = dissipation + ddiss
            plastic = True
        stored = sigma * sigma / (2 * young) + hardening * alpha * alpha / 2
        out.append({
            "total_strain": target, "strain_increment": increment,
            "stress": sigma, "plastic_strain": eps_p, "alpha": alpha,
            "current_yield": current_yield, "tangent": tangent,
            "ddiss": ddiss, "dissipation": dissipation, "stored": stored,
            "regime": "plastic" if plastic else "elastic",
        })
    return out


class Case(unittest.TestCase):
    def assertClose(self, got, expected, scale, label=""):
        self.assertLessEqual(
            abs(got - expected), REL * max(abs(scale), abs(expected)),
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")


class GoalBars(Case):
    """The two reference bars, checked against exact rational values."""

    def test_elastic_output_must_obey_hooke_and_yield(self):
        from catory.chain import _parse_history
        def bar(y):
            return catory.PlasticChain([(1, 1, catory.PlasticMaterial(200e9, y, 20e9))])

        weak = bar(200e6)
        strong = bar(500e6)
        output = engine.run("plastic", strong.to_text([.002]), subcommand="chain")
        self.assertIn("500000000.0", output)
        with self.subTest("above yield"), self.assertRaisesRegex(catory.OutputError, "exceeds yield"):
            _parse_history(weak, [.002], output.replace("500000000.0", "200000000.0"))
        unloaded = engine.run("plastic", weak.to_text([0.]), subcommand="chain")
        lines = []
        for line in unloaded.splitlines():
            fields = line.split()
            if fields[0] == "step":
                fields[2] = "0.002"
            elif fields[0] == "node" and fields[2] == "1":
                fields[4] = "0.002"
            elif fields[0] == "element":
                fields[3] = "0.002"
            lines.append(" ".join(fields))
        with self.subTest("missing stress"), self.assertRaisesRegex(catory.OutputError, "elastic strain"):
            _parse_history(weak, [.002], "\n".join(lines) + "\n")

    def test_refined_section_histories(self):
        left = catory.PlasticMaterial(200e9, 200e6, 20e9)
        for sections, path, work in (
            ([(1., 1e-4, left), (1., 1e-4, catory.PlasticMaterial(200e9, 400e6, 20e9))],
             [0., .002, .0044, .002, -.0004, -.0028, 0.], 96.),
            ([(.5, 1e-4, left), (1.5, 2e-4, catory.PlasticMaterial(100e9, 150e6, 10e9))],
             [0., .002, .0055, .0077, .0045, .0013, -.0031, .0005], 260.5),
        ):
            for n in (1, 2, 3, 4, 8, 16, 32, 64, 128):
                with self.subTest(work=work, subdivisions=n):
                    bar = catory.PlasticChain([(length / n, area, material)
                                               for length, area, material in sections
                                               for _ in range(n)])
                    final = bar.history(path).final_step
                    self.assertAlmostEqual(final.trapezoid_work_j, work, delta=1e-8)
                    self.assertAlmostEqual(final.stored_energy_j + final.cumulative_dissipation_j,
                                           work, delta=1e-8)

    def test_reload_from_unloaded_hold(self):
        sections = [catory.ChainElement(1., 1e-4, catory.PlasticMaterial(200e9, y, 20e9))
                    for y in (200e6, 400e6)]
        for order in (sections, sections[::-1]):
            for sign in (-1, 1):
                bar = catory.PlasticChain(order)
                result = bar.history([.0044, .002, .002, .002 + sign * 1e-9])
                self.assertAlmostEqual(result.final_step.force_n, sign * .01, delta=1e-10)
                self.assertAlmostEqual(result.final_step.reaction_left_n, -sign * .01, delta=1e-10)

    E1 = 200_000_000_000
    Y1 = 200_000_000
    H1 = 20_000_000_000
    AREA1 = 1e-4
    D1_MM = [0.0, 2.0, 4.4, 2.0, -0.4, -2.8, 0.0]
    U1_MM = [0.0, 1.0, 3.2, 2.0, 0.8, -1.4, 0.0]
    F1_KN = [0.0, 20.0, 24.0, 0.0, -24.0, -28.0, 0.0]
    ENERGY1_J = [0.0, 20.0, 32.8, 4.0, 32.8, 55.2, 16.0]
    DISS1_J = [0.0, 0.0, 40.0, 40.0, 40.0, 80.0, 80.0]
    STEP_DISS1_J = [0.0, 0.0, 40.0, 0.0, 0.0, 40.0, 0.0]
    TANGENT1 = [1e7, 1e7, 5e6 / 3.0, 1e7, 1e7, 5e6 / 3.0, 1e7]
    EPS_P1_LEFT = [0.0, 0.0, 0.002, 0.002, 0.002, 0.0, 0.0]
    ALPHA1_LEFT = [0.0, 0.0, 0.002, 0.002, 0.002, 0.004, 0.004]
    REGIME1_LEFT = [
        "elastic", "elastic", "plastic", "elastic", "elastic", "plastic", "elastic",
    ]

    D2_UM = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
    U2_UM = [0, 500, 3250, 3800, 3000, 2200, 1100, 2000]
    F2_KN = [0, 20, 30, 32, 0, -32, -36, 0]

    def bar1(self):
        left = catory.PlasticMaterial(self.E1, self.Y1, self.H1)
        right = catory.PlasticMaterial(self.E1, 400_000_000, self.H1)
        return catory.PlasticChain([
            catory.ChainElement(1.0, self.AREA1, left),
            catory.ChainElement(1.0, self.AREA1, right),
        ])

    def bar2(self):
        left = catory.PlasticMaterial(200e9, 200e6, 20e9)
        right = catory.PlasticMaterial(100e9, 150e6, 10e9)
        return catory.PlasticChain([
            catory.ChainElement(0.5, 100e-6, left),
            catory.ChainElement(1.5, 200e-6, right),
        ])

    def check_step_balance(self, step, label):
        self.assertGreaterEqual(step.iterations, 1)
        self.assertGreaterEqual(step.residual_n, 0.0)
        scale = max(abs(step.force_n), abs(step.reaction_left_n),
                    max(abs(f) for f in step.element_forces_n), 1.0)
        self.assertLessEqual(abs(step.reaction_left_n + step.force_n), REL * scale,
                             f"{label} reaction equilibrium")
        for element in step.elements:
            self.assertLessEqual(abs(element.force_n - step.force_n), REL * scale,
                                 f"{label} element force equilibrium")
        self.assertClose(sum(e.stored_energy_j for e in step.elements),
                         step.stored_energy_j,
                         max(abs(step.stored_energy_j), 1e-12),
                         f"{label} stored sum")
        self.assertClose(sum(e.step_dissipation_j for e in step.elements),
                         step.step_dissipation_j,
                         max(abs(step.step_dissipation_j), 1e-12),
                         f"{label} step dissipation sum")
        self.assertClose(sum(e.cumulative_dissipation_j for e in step.elements),
                         step.cumulative_dissipation_j,
                         max(abs(step.cumulative_dissipation_j), 1e-12),
                         f"{label} cumulative dissipation sum")

    def test_first_goal_bar_with_exact_element_oracle(self):
        chain = self.bar1()
        displacements = [value * 1e-3 for value in self.D1_MM]
        history = chain.history(displacements)
        self.assertEqual(len(history), len(self.D1_MM))
        self.assertEqual(history.displacements, tuple(displacements))
        self.assertEqual(history.initial_states,
                         (catory.PlasticState.initial(),) * 2)
        left_material, right_material = (e.material for e in chain.elements)
        left_oracle = _oracle(left_material, [
            Fraction(str(value)) / 1000 for value in self.U1_MM])
        right_oracle = _oracle(right_material, [
            Fraction(str(d - u)) / 1000 for d, u in zip(self.D1_MM, self.U1_MM)])
        work = 0.0
        previous_force = 0.0
        previous_d = 0.0
        for i, step in enumerate(history):
            label = f"bar1 step {i + 1}"
            d = displacements[i]
            self.assertEqual(step.number, i + 1)
            self.assertEqual(step.displacement_m, d)
            self.assertEqual([n.index for n in step.nodes], [0, 1, 2])
            self.assertEqual([n.x_m for n in step.nodes], [0.0, 1.0, 2.0])
            self.assertEqual(step.nodes[0].displacement_m, 0.0)
            self.assertClose(step.nodes[1].displacement_m,
                             self.U1_MM[i] * 1e-3, 1e-3, f"{label} u_mid")
            self.assertEqual(step.nodes[2].displacement_m, d)
            self.assertClose(step.force_n, self.F1_KN[i] * 1e3,
                             max(abs(self.F1_KN[i] * 1e3), 1.0),
                             f"{label} force")
            self.assertClose(step.reaction_left_n, -self.F1_KN[i] * 1e3,
                             max(abs(self.F1_KN[i] * 1e3), 1.0),
                             f"{label} reaction")
            self.assertClose(step.tangent_stiffness_n_m, self.TANGENT1[i],
                             self.TANGENT1[i], f"{label} tangent")
            self.assertClose(step.stored_energy_j, self.ENERGY1_J[i],
                             max(self.ENERGY1_J[i], 1e-9), f"{label} stored")
            self.assertClose(step.cumulative_dissipation_j, self.DISS1_J[i],
                             max(self.DISS1_J[i], 1e-9), f"{label} dissipation")
            self.assertClose(step.step_dissipation_j, self.STEP_DISS1_J[i],
                             max(self.STEP_DISS1_J[i], 1e-9),
                             f"{label} step dissipation")
            work += 0.5 * (previous_force + self.F1_KN[i] * 1e3) * (d - previous_d)
            self.assertClose(step.trapezoid_work_j, work,
                             max(abs(work), 1e-9), f"{label} work")
            self.assertClose(step.trapezoid_work_j,
                             step.stored_energy_j + step.cumulative_dissipation_j,
                             max(abs(work), 1e-9), f"{label} work balance")
            previous_force = self.F1_KN[i] * 1e3
            previous_d = d
            self.check_step_balance(step, label)
            left, right = step.elements
            self.assertEqual(left.index, 0)
            self.assertEqual(right.index, 1)
            self.assertEqual(left.regime, self.REGIME1_LEFT[i])
            self.assertClose(left.plastic_strain, self.EPS_P1_LEFT[i],
                             max(abs(left.plastic_strain), 1e-12),
                             f"{label} eps_p")
            self.assertClose(left.accumulated_plastic_strain,
                             self.ALPHA1_LEFT[i],
                             max(abs(self.ALPHA1_LEFT[i]), 1e-12),
                             f"{label} alpha")
            self.assertEqual(right.regime, "elastic")
            self.assertEqual(right.plastic_strain, 0.0)
            self.assertEqual(right.accumulated_plastic_strain, 0.0)
            self.assertEqual(right.step_dissipation_j, 0.0)
            self.assertEqual(len(history[i].nodes), 3)
            for element, material, want, volume in (
                    (left, left_material, left_oracle[i], 1e-4),
                    (right, right_material, right_oracle[i], 1e-4)):
                self.assertEqual(element.regime, want["regime"])
                self.assertClose(element.strain, float(want["total_strain"]),
                                 max(abs(element.strain), 1e-12),
                                 f"{label} element strain")
                self.assertClose(element.stress_pa, float(want["stress"]),
                                 max(abs(element.stress_pa),
                                     float(want["current_yield"]), 1.0),
                                 f"{label} element stress")
                self.assertClose(element.plastic_strain,
                                 float(want["plastic_strain"]),
                                 max(abs(element.plastic_strain), 1e-12),
                                 f"{label} element eps_p")
                self.assertClose(element.accumulated_plastic_strain,
                                 float(want["alpha"]),
                                 max(abs(element.accumulated_plastic_strain), 1e-12),
                                 f"{label} element alpha")
                self.assertClose(element.stored_energy_j,
                                 float(want["stored"] * Fraction(volume)),
                                 max(abs(element.stored_energy_j), 1e-12),
                                 f"{label} element stored")
                self.assertClose(element.cumulative_dissipation_j,
                                 float(want["dissipation"] * Fraction(volume)),
                                 max(abs(element.cumulative_dissipation_j), 1e-12),
                                 f"{label} element cumulative diss")
                self.assertClose(element.force_n, self.F1_KN[i] * 1e3,
                                 max(abs(self.F1_KN[i] * 1e3), 1.0),
                                 f"{label} element force")

    def test_second_goal_bar_two_sections_and_two_thresholds(self):
        chain = self.bar2()
        displacements = [value * 1e-6 for value in self.D2_UM]
        history = chain.history(displacements)
        self.assertEqual(len(history), len(self.D2_UM))
        left_material, right_material = (e.material for e in chain.elements)
        left_oracle = _oracle(left_material, [
            Fraction(value, 1_000_000) / Fraction(1, 2) for value in self.U2_UM])
        right_oracle = _oracle(right_material, [
            Fraction(d - u, 1_000_000) / Fraction(3, 2)
            for d, u in zip(self.D2_UM, self.U2_UM)])
        volumes = [0.5 * 1e-4, 1.5 * 2e-4]
        work = 0.0
        previous_force = 0.0
        previous_d = 0.0
        for i, step in enumerate(history):
            label = f"bar2 step {i + 1}"
            d = displacements[i]
            self.assertEqual(step.number, i + 1)
            self.assertEqual([n.x_m for n in step.nodes], [0.0, 0.5, 2.0])
            self.assertEqual(step.nodes[0].displacement_m, 0.0)
            self.assertClose(step.nodes[1].displacement_m,
                             self.U2_UM[i] * 1e-6, 1e-3, f"{label} u_mid")
            self.assertEqual(step.nodes[2].displacement_m, d)
            self.assertClose(step.force_n, self.F2_KN[i] * 1e3,
                             max(abs(self.F2_KN[i] * 1e3), 1.0),
                             f"{label} force")
            self.assertClose(step.reaction_left_n, -self.F2_KN[i] * 1e3,
                             max(abs(self.F2_KN[i] * 1e3), 1.0),
                             f"{label} reaction")
            work += 0.5 * (previous_force + self.F2_KN[i] * 1e3) * (d - previous_d)
            self.assertClose(step.trapezoid_work_j, work,
                             max(abs(work), 1e-9), f"{label} work")
            previous_force = self.F2_KN[i] * 1e3
            previous_d = d
            self.check_step_balance(step, label)
            for element, material, want, volume in (
                    (step.elements[0], left_material, left_oracle[i], volumes[0]),
                    (step.elements[1], right_material, right_oracle[i], volumes[1])):
                factor = material.young_pa
                self.assertEqual(element.regime, want["regime"])
                self.assertClose(element.strain, float(want["total_strain"]),
                                 max(abs(element.strain), 1e-12),
                                 f"{label} element strain")
                self.assertClose(element.stress_pa, float(want["stress"]),
                                 max(abs(element.stress_pa),
                                     float(want["current_yield"]), 1.0),
                                 f"{label} element stress")
                self.assertClose(element.plastic_strain,
                                 float(want["plastic_strain"]),
                                 max(abs(element.plastic_strain), 1e-12),
                                 f"{label} element eps_p")
                self.assertClose(element.accumulated_plastic_strain,
                                 float(want["alpha"]),
                                 max(abs(element.accumulated_plastic_strain), 1e-12),
                                 f"{label} element alpha")
                self.assertClose(element.current_yield_pa,
                                 float(want["current_yield"]),
                                 max(abs(element.current_yield_pa), 1.0),
                                 f"{label} element yield")
                self.assertClose(element.consistent_tangent_pa,
                                 float(want["tangent"]),
                                 max(abs(factor), 1.0),
                                 f"{label} element tangent")
                self.assertClose(element.stored_energy_j,
                                 float(want["stored"] * Fraction(volume)),
                                 max(abs(element.stored_energy_j), 1e-12),
                                 f"{label} element stored")
                self.assertClose(element.step_dissipation_j,
                                 float(want["ddiss"] * Fraction(volume)),
                                 max(abs(element.step_dissipation_j), 1e-12),
                                 f"{label} element step diss")
                self.assertClose(element.cumulative_dissipation_j,
                                 float(want["dissipation"] * Fraction(volume)),
                                 max(abs(element.cumulative_dissipation_j), 1e-12),
                                 f"{label} element cumulative diss")
                self.assertClose(element.force_n, self.F2_KN[i] * 1e3,
                                 max(abs(self.F2_KN[i] * 1e3), 1.0),
                                 f"{label} element force")
        final = history.final_step
        self.assertAlmostEqual(final.stored_energy_j, 45.5, delta=1e-8)
        self.assertAlmostEqual(final.cumulative_dissipation_j, 215.0, delta=1e-8)
        self.assertAlmostEqual(final.trapezoid_work_j, 260.5, delta=1e-8)

    def test_permuted_second_bar_keeps_force_and_work(self):
        chain = self.bar2()
        swapped = catory.PlasticChain([chain.elements[1], chain.elements[0]])
        displacements = [value * 1e-6 for value in self.D2_UM]
        original = chain.history(displacements)
        permuted = swapped.history(displacements)
        self.assertEqual(len(original), len(permuted))
        for i, (a, b) in enumerate(zip(original, permuted)):
            label = f"permuted step {i + 1}"
            self.assertEqual([n.x_m for n in b.nodes], [0.0, 1.5, 2.0])
            self.assertEqual(b.nodes[0].displacement_m, 0.0)
            self.assertEqual(b.nodes[2].displacement_m, displacements[i])
            expected_inner = displacements[i] - a.nodes[1].displacement_m
            self.assertClose(b.nodes[1].displacement_m, expected_inner,
                             max(abs(displacements[i]), 1e-4),
                             f"{label} inner displacement")
            self.assertClose(b.force_n, a.force_n,
                             max(abs(a.force_n), 1.0), f"{label} force")
            self.assertClose(b.reaction_left_n, a.reaction_left_n,
                             max(abs(a.reaction_left_n), 1.0),
                             f"{label} reaction")
            self.assertClose(b.tangent_stiffness_n_m, a.tangent_stiffness_n_m,
                             max(abs(a.tangent_stiffness_n_m), 1.0),
                             f"{label} tangent")
            self.assertClose(b.stored_energy_j, a.stored_energy_j,
                             max(abs(a.stored_energy_j), 1e-12),
                             f"{label} stored")
            self.assertClose(b.step_dissipation_j, a.step_dissipation_j,
                             max(abs(a.step_dissipation_j), 1e-12),
                             f"{label} step diss")
            self.assertClose(b.cumulative_dissipation_j, a.cumulative_dissipation_j,
                             max(abs(a.cumulative_dissipation_j), 1e-12),
                             f"{label} cumulative diss")
            self.assertClose(b.trapezoid_work_j, a.trapezoid_work_j,
                             max(abs(a.trapezoid_work_j), 1e-12),
                             f"{label} work")
            self.check_step_balance(b, label)
            for expected, got in zip(a.elements, reversed(b.elements)):
                self.assertEqual(got.regime, expected.regime)
                for name in (
                        "strain", "stress_pa", "plastic_strain",
                        "accumulated_plastic_strain", "current_yield_pa",
                        "consistent_tangent_pa", "stored_energy_j",
                        "step_dissipation_j", "cumulative_dissipation_j",
                        "force_n"):
                    left_value = getattr(expected, name)
                    if name in ("stress_pa", "current_yield_pa",
                                "consistent_tangent_pa"):
                        floor = 1e6
                    elif name == "force_n":
                        floor = 1.0
                    elif name in ("strain", "plastic_strain",
                                  "accumulated_plastic_strain"):
                        floor = 1e-3
                    else:
                        floor = 1e-3
                    self.assertClose(getattr(got, name), left_value,
                                     max(abs(left_value), abs(getattr(got, name)),
                                         floor),
                                     f"{label} {name}")

    def test_permuted_first_bar_keeps_force_and_work(self):
        chain = self.bar1()
        swapped = catory.PlasticChain([chain.elements[1], chain.elements[0]])
        displacements = [value * 1e-3 for value in self.D1_MM]
        original = chain.history(displacements)
        permuted = swapped.history(displacements)
        for i, (a, b) in enumerate(zip(original, permuted)):
            expected_inner = displacements[i] - a.nodes[1].displacement_m
            self.assertClose(b.nodes[1].displacement_m, expected_inner,
                             max(abs(displacements[i]), 1e-4),
                             f"bar1 permuted inner step {i + 1}")
            self.assertClose(b.force_n, a.force_n,
                             max(abs(a.force_n), 1.0), "bar1 permuted force")
            self.assertClose(b.trapezoid_work_j, a.trapezoid_work_j,
                             max(abs(a.trapezoid_work_j), 1e-12),
                             "bar1 permuted work")
            self.assertClose(b.stored_energy_j, a.stored_energy_j,
                             max(abs(a.stored_energy_j), 1e-12),
                             "bar1 permuted stored")
            self.assertClose(b.cumulative_dissipation_j,
                             a.cumulative_dissipation_j,
                             max(abs(a.cumulative_dissipation_j), 1e-12),
                             "bar1 permuted dissipation")
            self.check_step_balance(b, f"bar1 permuted step {i + 1}")
            for expected, got in zip(a.elements, reversed(b.elements)):
                self.assertEqual(got.regime, expected.regime)
                self.assertClose(got.stress_pa, expected.stress_pa,
                                 max(abs(expected.stress_pa),
                                     expected.current_yield_pa, 1.0),
                                 "bar1 permuted stress")
                self.assertClose(got.plastic_strain, expected.plastic_strain,
                                 max(abs(expected.total_strain),
                                     abs(got.total_strain), 1e-3),
                                 "bar1 permuted plastic strain")


class Inputs(Case):
    def material(self):
        return catory.PlasticMaterial(210e9, 250e6, 2e9)

    def chain(self):
        material = self.material()
        return catory.PlasticChain([
            catory.ChainElement(1.0, 1e-4, material),
            (0.5, 2e-4, material),
        ])

    def test_element_and_chain_validation(self):
        material = self.material()
        for arguments in (
                (0.0, 1e-4, material), (-1.0, 1e-4, material),
                (math.nan, 1e-4, material), (math.inf, 1e-4, material),
                (1.0, 0.0, material), (1.0, -1e-4, material),
                (1.0, math.nan, material), (1.0, math.inf, material),
                (True, 1e-4, material), ("1.0", 1e-4, material),
                (5e-324, 1e-4, material), (1.0, 5e-324, material),
                (1e-200, 1e-200, material), (1e300, 1e300, material),
                (1.0, 1e-4, None), (1.0, 1e-4, "steel"),
                (1.0, 1e-4, catory.Material(young=210e9, poisson=0.3))):
            with self.subTest(arguments=arguments):
                with self.assertRaises(catory.ModelError):
                    catory.ChainElement(*arguments)
        for elements in (
                [], (), "", b"x", 1, None, [(1.0, 1e-4)],
                [(1.0, 1e-4, material, "extra")], ["abc"],
                [(0.0, 1e-4, material)], [(1.0, 1e-4, None)],
                itertools.repeat((1.0, 1e-4, material), 100001),
                [(1e308, 1e-4, material), (1e308, 1e-4, material)]):
            with self.subTest(elements=type(elements).__name__):
                with self.assertRaises(catory.ModelError):
                    catory.PlasticChain(elements)
        valid = self.chain()
        self.assertEqual(len(valid.elements), 2)
        self.assertEqual(valid.node_positions_m, (0.0, 1.0, 1.5))
        self.assertEqual(valid.elements[0].volume_m3, 1e-4)
        self.assertEqual(valid.elements[1].volume_m3, 1e-4)
        with self.assertRaises(AttributeError):
            valid.elements[0].length_m = 2.0
        with self.assertRaises(AttributeError):
            valid.elements = ()

    def test_displacement_validation_and_model_text(self):
        chain = self.chain()
        material = self.material()
        expected_text = chain.to_text([0.0, 0.001])
        self.assertEqual(
            expected_text,
            "material material_1 210000000000.0 250000000.0 2000000000.0\n"
            "element 1.0 0.0001 material_1\n"
            "element 0.5 0.0002 material_1\n"
            "displacement 0.0\ndisplacement 0.001\n")
        bad_displacements = (
            [], (), "", b"0.001", 1, None, [math.nan], [math.inf],
            [-math.inf], [True], ["0.001"], [5e-324], [0.0, math.nan],
            [0.0, -math.inf], (value for value in []),
        )
        for displacements in bad_displacements:
            with self.subTest(displacements=displacements):
                with self.assertRaises(catory.ModelError):
                    chain.to_text(displacements)
                with self.assertRaises(catory.ModelError):
                    chain.history(displacements, binary="/nonexistent/plastic")
        self.assertEqual(chain.to_text([0.0, 0.001]), expected_text)
        other = catory.PlasticMaterial(100e9, 150e6, 10e9)
        mixed = catory.PlasticChain([
            (1.0, 1e-4, material), (0.5, 2e-4, other)])
        self.assertIn("material material_2 100000000000.0 150000000.0 10000000000.0\n",
                      mixed.to_text([0.001]))
        self.assertIn("element 0.5 0.0002 material_2\n", mixed.to_text([0.001]))

    def test_history_immutability_workdir_and_generator_input(self):
        chain = self.chain()
        with tempfile.TemporaryDirectory() as folder:
            displacements = (value for value in [0.001, 0.002, 0.0015])
            history = chain.history(displacements, workdir=folder)
            self.assertEqual((Path(folder) / "model.txt").read_text(),
                             chain.to_text([0.001, 0.002, 0.0015]))
            self.assertTrue((Path(folder) / "results.txt").read_text().endswith("\n"))
        self.assertEqual(history.displacements, (0.001, 0.002, 0.0015))
        before = history.steps
        step = history[0]
        node = step.nodes[0]
        element = step.elements[0]
        state = element.state
        second = chain.history([-0.001])
        self.assertEqual(history.steps, before)
        self.assertEqual(history[0], step)
        self.assertIs(history[0], history.steps[0])
        self.assertEqual(list(history), list(history.steps))
        self.assertEqual(history[:1], before[:1])
        self.assertEqual(history.final_step, history.steps[-1])
        self.assertEqual(len(second), 1)
        self.assertEqual(chain, catory.PlasticChain([
            (1.0, 1e-4, self.material()), (0.5, 2e-4, self.material())]))
        self.assertEqual(hash(chain), hash(catory.PlasticChain([
            (1.0, 1e-4, self.material()), (0.5, 2e-4, self.material())])))
        for action in (
                lambda: setattr(history, "steps", ()),
                lambda: setattr(step, "force_n", 0.0),
                lambda: setattr(node, "displacement_m", 0.0),
                lambda: setattr(element, "stress_pa", 0.0),
                lambda: setattr(state, "accumulated_plastic_strain", 0.0)):
            with self.assertRaises(AttributeError):
                action()

    def _fake(self, folder, body):
        path = Path(folder) / "fake-plastic"
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_missing_binary_arguments_and_failures(self):
        chain = self.chain()
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            chain.history([0.001], binary="/nonexistent/plastic")
        self.assertIn("binary argument", str(caught.exception))
        with tempfile.TemporaryDirectory() as folder:
            fake = self._fake(
                folder,
                "import sys\n"
                "if len(sys.argv) != 3 or sys.argv[1] != 'chain': sys.exit(9)\n"
                "sys.stderr.write('plastic-chain: line 3: bad element\\n')\n"
                "sys.exit(2)\n")
            with self.assertRaises(catory.InputRejected) as caught:
                chain.history([0.001], binary=fake)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             chain.to_text([0.001]).splitlines()[2])
            self.assertIn("bad element", caught.exception.stderr)
            self.assertIn("plastic-chain", str(caught.exception))
            fake = self._fake(
                folder,
                "import sys\n"
                "if len(sys.argv) != 3 or sys.argv[1] != 'chain': sys.exit(9)\n"
                "sys.stderr.write('plastic-chain: step 1: boom\\n')\n"
                "sys.exit(1)\n")
            with self.assertRaises(catory.SolveFailed) as caught:
                chain.history([0.001], binary=fake)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("boom", caught.exception.stderr)
            fake = self._fake(folder, "import time\ntime.sleep(2)\n")
            with self.assertRaises(catory.SolverError) as caught:
                chain.history([0.001], binary=fake, timeout=0.05)
            self.assertIsNone(caught.exception.returncode)

    def test_real_binary_computed_failure_has_status_one(self):
        chain = catory.PlasticChain([(1.0, 1e-4,
                                      catory.PlasticMaterial(1e308, 250e6, 0.0))])
        with self.assertRaises(catory.SolveFailed) as caught:
            chain.history([2.0])
        self.assertEqual(caught.exception.returncode, 1)
        self.assertTrue(caught.exception.stderr)


class OutputChecks(Case):
    @classmethod
    def setUpClass(cls):
        cls.chain = catory.PlasticChain([(
            1.0, 1e-4, catory.PlasticMaterial(210e9, 250e6, 2e9))])
        cls.displacements = (0.001, 0.004)
        cls.good = engine.run(
            "plastic", cls.chain.to_text(cls.displacements), subcommand="chain")

    def _fake(self, folder, output):
        path = Path(folder) / "fake-plastic"
        body = (
            "import sys\n"
            "if len(sys.argv) != 3 or sys.argv[1] != 'chain': sys.exit(9)\n"
            f"sys.stdout.write({output!r})\n")
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_good_reply_through_fake_matches_real_history(self):
        real = self.chain.history(self.displacements)
        with tempfile.TemporaryDirectory() as folder:
            fake = self._fake(folder, self.good)
            parsed = self.chain.history(self.displacements, binary=fake)
        self.assertEqual(parsed.steps, real.steps)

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
        node = "node 2 0 "
        element = "element 2 0 "
        bad = {
            "empty": "",
            "truncated without newline": self.good[:-1],
            "blank line": "\n" + self.good,
            "wrong keyword": mutate("step 1 ", 0, "Step"),
            "wrong step number": mutate("step 1 ", 1, 2),
            "leading zero step": mutate("step 1 ", 1, "01"),
            "bad iteration zero": mutate(step2, 3, 0),
            "bad iteration too large": mutate(step2, 3, 61),
            "bad iteration float": mutate(step2, 3, "1.0"),
            "too few tokens step": mutate(step2, 11, None),
            "too many tokens step": replace_line(
                step2, " ".join(fields(find(step2)) + ["extra"]) + "\n"),
            "non numeric": mutate(step2, 4, "abc"),
            "nan": mutate(step2, 4, "nan"),
            "inf": mutate(step2, 5, "inf"),
            "negative residual": mutate(step2, 4, -1.0),
            "negative stored": mutate(step2, 8, -1.0),
            "negative step dissipation": mutate(step2, 9, -1.0),
            "negative cumulative dissipation": mutate(step2, 10, -1.0),
            "negative tangent stiffness": mutate(step2, 7, -1.0),
            "wrong displacement echo": mutate("step 1 ", 2, 0.002),
            "wrong reaction equilibrium": mutate(step2, 6, 0.0),
            "wrong summary force": mutate(step2, 5, 1.0),
            "wrong trapezoid work": mutate(step2, 11, 0.0),
            "wrong stored total": mutate(step2, 8, 1.0),
            "wrong cumulative total": mutate(step2, 10, 1.0),
            "wrong tangent global": mutate(step2, 7, 1.0),
            "decreasing cumulative": mutate("step 2 ", 10, 1.0),
            "wrong node keyword": mutate(node, 0, "Node"),
            "wrong node step": mutate(node, 1, 1),
            "wrong node index": mutate(node, 2, 1),
            "wrong node position": mutate(node, 3, 2.0),
            "nonzero fixed node": mutate(node, 4, 0.001),
            "wrong right node echo": mutate("node 2 1 ", 4, 0.003),
            "node nan": mutate("node 1 1 ", 3, "nan"),
            "too few node tokens": mutate(node, 4, None),
            "wrong element keyword": mutate(element, 0, "Element"),
            "wrong element step": mutate(element, 1, 1),
            "wrong element index": mutate(element, 2, 1),
            "wrong element strain": mutate(element, 3, 0.005),
            "wrong element stress": mutate(element, 4, 1.0),
            "wrong element force": mutate(element, 12, 1.0),
            "negative alpha": mutate(element, 6, -0.1),
            "zero yield": mutate(element, 7, 0.0),
            "negative tangent": mutate(element, 8, -1.0),
            "negative stored": mutate(element, 9, -1.0),
            "negative step diss": mutate(element, 10, -1.0),
            "negative cumulative diss": mutate(element, 11, -1.0),
            "bad regime": mutate(element, 13, "viscoplastic"),
            "wrong yield identity": mutate(element, 7, 1.0),
            "wrong stored identity": mutate(element, 9, 1.0),
            "wrong cumulative identity": mutate(element, 11, 1.0),
            "elastic changed alpha": mutate("element 1 0 ", 6, 0.001),
            "elastic with dissipation": mutate("element 1 0 ", 10, 1.0),
            "plastic without evolution": mutate(element, 6, 0.0),
            "plastic wrong flow direction": mutate(element, 5, -0.002783018867924528),
            "too few element tokens": mutate(element, 13, None),
            "extra record": self.good + "node 2 1 1.0 0.004\n",
            "missing node": "".join(
                line for i, line in enumerate(lines) if not line.startswith("node 1 1 ")),
            "missing step": "".join(
                line for line in lines if not line.startswith("step 2 ")
                and not line.startswith("node 2 ") and not line.startswith("element 2 ")),
            "extra step": self.good + self.good.replace("step 1", "step 3").replace(
                "step 2", "step 3"),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, reply in bad.items():
                with self.subTest(name=name):
                    fake = self._fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        self.chain.history(self.displacements, binary=fake)


if __name__ == "__main__":
    unittest.main()
