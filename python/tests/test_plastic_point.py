"""End-to-end tests of the Python wrapper around the Blood plastic binary.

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

REL = 1e-12


def _oracle(material, strains):
    """Exact uniaxial return mapping with linear isotropic hardening.

    Each `strains` entry may be a Fraction (decimal intention) or a float
    (converted exactly to its binary value). Returned values are Fractions.
    """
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
        self.assertTrue(
            abs(got - expected) <= REL * max(abs(scale), abs(expected)),
            f"{label}: got {got!r}, expected {expected!r}, scale {scale!r}")

    def assertHistoryMatches(self, history, material, oracle):
        self.assertEqual(len(history), len(oracle))
        strain_scale = max([abs(float(step["total_strain"])) for step in oracle] + [1e-12])
        stress_scale = max(
            [abs(float(step["stress"])) for step in oracle]
            + [abs(float(step["current_yield"])) for step in oracle] + [1.0])
        tangent_scale = max(abs(material.young_pa), abs(material.hardening_pa), 1.0)
        energy_scale = max(
            [abs(float(step["stored"])) for step in oracle]
            + [abs(float(step["dissipation"])) for step in oracle]
            + [abs(float(step["ddiss"])) for step in oracle] + [1e-12])
        for got, want in zip(history, oracle):
            self.assertEqual(got.regime, want["regime"])
            self.assertEqual(got.is_plastic, want["regime"] == "plastic")
            self.assertClose(got.total_strain, float(want["total_strain"]),
                             strain_scale, "total_strain")
            self.assertClose(got.strain_increment, float(want["strain_increment"]),
                             strain_scale, "strain_increment")
            self.assertClose(got.stress_pa, float(want["stress"]), stress_scale, "stress_pa")
            self.assertClose(got.plastic_strain, float(want["plastic_strain"]),
                             strain_scale, "plastic_strain")
            self.assertClose(got.state.accumulated_plastic_strain, float(want["alpha"]),
                             strain_scale, "accumulated_plastic_strain")
            self.assertClose(got.current_yield_pa, float(want["current_yield"]),
                             stress_scale, "current_yield_pa")
            self.assertClose(got.consistent_tangent_pa, float(want["tangent"]),
                             tangent_scale, "consistent_tangent_pa")
            self.assertClose(got.dissipation_increment_j_m3, float(want["ddiss"]),
                             energy_scale, "dissipation_increment_j_m3")
            self.assertClose(got.cumulative_dissipation_j_m3,
                             float(want["dissipation"]), energy_scale,
                             "cumulative_dissipation_j_m3")
            self.assertClose(got.stored_energy_j_m3, float(want["stored"]),
                             energy_scale, "stored_energy_j_m3")

    def assertWorkIdentity(self, history, material):
        young = material.young_pa
        yield0 = material.initial_yield_pa
        hardening = material.hardening_pa
        energy_scale = max(
            [abs(step.stored_energy_j_m3) for step in history]
            + [abs(step.cumulative_dissipation_j_m3) for step in history] + [1.0])
        for step in history:
            alpha = step.state.accumulated_plastic_strain
            work = (step.stress_pa ** 2 / (2.0 * young)
                    + 0.5 * hardening * alpha ** 2 + yield0 * alpha)
            self.assertClose(step.stored_energy_j_m3 + step.cumulative_dissipation_j_m3,
                             work, energy_scale, f"work step {step.number}")
            self.assertClose(step.stored_energy_j_m3,
                             step.stress_pa ** 2 / (2.0 * young)
                             + 0.5 * hardening * alpha ** 2,
                             energy_scale, f"stored step {step.number}")

    def _fake(self, folder, body):
        path = Path(folder) / "fake-plastic"
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def _reply_fake(self, folder, output):
        return self._fake(folder, f"import sys\nsys.stdout.write({output!r})\n")


class GoalCycle(Case):
    """Independent rational checks of cyclic loading, reverse yield and energy."""

    E_PA = 200_000_000_000
    Y_PA = 200_000_000
    H_PA = 20_000_000_000

    def material(self):
        return catory.PlasticMaterial(
            young_pa=self.E_PA, initial_yield_pa=self.Y_PA, hardening_pa=self.H_PA)

    def test_goal_cycle_with_both_thresholds(self):
        units = [0, 10, 32, 20, 8, -14, 0]
        strains = [value / 10000.0 for value in units]
        material = self.material()
        history = material.history(strains)
        oracle = _oracle(material, [Fraction(value, 10000) for value in units])
        self.assertEqual([step["regime"] for step in oracle],
                         ["elastic", "elastic", "plastic", "elastic",
                          "elastic", "plastic", "elastic"])
        stress_mpa = [0, 200, 240, 0, -240, -280, 0]
        eps_p_units = [0, 0, 20, 20, 20, 0, 0]
        alpha_units = [0, 0, 20, 20, 20, 40, 40]
        for want, s_mpa, ep, al in zip(oracle, stress_mpa, eps_p_units, alpha_units):
            self.assertEqual(want["stress"], Fraction(s_mpa) * 10 ** 6)
            self.assertEqual(want["plastic_strain"], Fraction(ep, 10000))
            self.assertEqual(want["alpha"], Fraction(al, 10000))
        self.assertHistoryMatches(history, material, oracle)
        self.assertWorkIdentity(history, material)
        final = history.final_step
        MJ = 1_000_000.0
        self.assertAlmostEqual(final.stored_energy_j_m3, 4 / 25 * MJ, delta=1e-6)
        self.assertAlmostEqual(final.cumulative_dissipation_j_m3, 4 / 5 * MJ, delta=1e-6)
        self.assertAlmostEqual(final.stored_energy_j_m3
                               + final.cumulative_dissipation_j_m3,
                               24 / 25 * MJ, delta=1e-6)

    def test_goal_extreme_points_skipping_thresholds(self):
        units = [0, 32, 20, -14, 0]
        strains = [value / 10000.0 for value in units]
        material = self.material()
        history = material.history(strains)
        oracle = _oracle(material, [Fraction(value, 10000) for value in units])
        full = _oracle(material, [Fraction(value, 10000)
                                  for value in [0, 10, 32, 20, 8, -14, 0]])
        for skip_step, full_index in zip(oracle[1:], [2, 3, 5, 6]):
            for key in ("plastic_strain", "alpha", "stress", "stored", "dissipation"):
                self.assertEqual(skip_step[key], full[full_index][key])
        self.assertHistoryMatches(history, material, oracle)
        self.assertWorkIdentity(history, material)
        final = history.final_step
        MJ = 1_000_000.0
        self.assertAlmostEqual(final.stored_energy_j_m3, 4 / 25 * MJ, delta=1e-6)
        self.assertAlmostEqual(final.cumulative_dissipation_j_m3, 4 / 5 * MJ, delta=1e-6)
        self.assertAlmostEqual(final.stored_energy_j_m3
                               + final.cumulative_dissipation_j_m3,
                               24 / 25 * MJ, delta=1e-6)


class SeriesReference(Case):
    def test_two_prescribed_point_histories_balance_at_every_vertex(self):
        # Prescribed elongations, not a global solve. Both materials reach
        # yield at different forces and reverse together at -32 kN.
        force = [0, 20000, 30000, 32000, 0, -32000, -36000, 0]
        total_um = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
        left_um = [0, 500, 3250, 3800, 3000, 2200, 1100, 2000]
        right_um = [d - u for d, u in zip(total_um, left_um)]
        left = catory.PlasticMaterial(200e9, 200e6, 20e9).history(
            [u / 500000 for u in left_um])
        right = catory.PlasticMaterial(100e9, 150e6, 10e9).history(
            [u / 1500000 for u in right_um])
        work = Fraction(0)
        for i, (a, b) in enumerate(zip(left, right)):
            self.assertAlmostEqual(a.stress_pa * 1e-4, force[i], delta=1e-8)
            self.assertAlmostEqual(b.stress_pa * 2e-4, force[i], delta=1e-8)
            if i:
                # The path explicitly includes every change of tangent.
                work += Fraction((force[i] + force[i-1]) *
                                 (total_um[i] - total_um[i-1]), 2000000)
            stored = a.stored_energy_j_m3 * 5e-5 + b.stored_energy_j_m3 * 3e-4
            lost = (a.cumulative_dissipation_j_m3 * 5e-5
                    + b.cumulative_dissipation_j_m3 * 3e-4)
            self.assertAlmostEqual(stored + lost, float(work), delta=1e-10)
        self.assertAlmostEqual(stored, 45.5, delta=1e-10)
        self.assertAlmostEqual(lost, 215.0, delta=1e-10)


class Behaviour(Case):
    def test_repeated_symmetric_loading(self):
        # At successive reversals the gap to the asymptotic yield stress
        # shrinks by (E-H)/(E+H). With H=0 the plastic excursion is constant.
        strains = [.003, -.003] * 500
        for hardening in (0, 20e9):
            history = catory.PlasticMaterial(200e9, 200e6, hardening).history(strains)
            for i, step in enumerate(history):
                if hardening:
                    alpha = .02 * (1 - (10 / 11) * (9 / 11) ** i)
                else:
                    alpha = .002 + .004 * i
                self.assertAlmostEqual(step.accumulated_plastic_strain, alpha, delta=2e-13)
                self.assertAlmostEqual(step.cumulative_dissipation_j_m3, 200e6 * alpha,
                                       delta=5e-5)
                sign = 1 if i % 2 == 0 else -1
                self.assertAlmostEqual(step.stress_pa, sign * (200e6 + hardening * alpha),
                                       delta=1e-5)

    def test_elastic_loading_and_unloading_are_reversible(self):
        material = catory.PlasticMaterial(210e9, 250e6, 2e9)
        strains = [0.0005, 0.001, 0.0, -0.0005, 0.0]
        history = material.history(strains)
        self.assertHistoryMatches(history, material, _oracle(material, strains))
        self.assertTrue(all(not step.is_plastic for step in history))
        for step in history:
            self.assertEqual(step.consistent_tangent_pa, 210e9)
        for step in history:
            self.assertEqual(step.plastic_strain, 0.0)
            self.assertEqual(step.accumulated_plastic_strain, 0.0)
            self.assertEqual(step.dissipation_increment_j_m3, 0.0)
            self.assertEqual(step.cumulative_dissipation_j_m3, 0.0)

    def test_plastic_unloading_freezes_plastic_state(self):
        material = catory.PlasticMaterial(210e9, 250e6, 2e9)
        strains = [0.001, 0.002, 0.0015, 0.001]
        history = material.history(strains)
        self.assertHistoryMatches(history, material, _oracle(material, strains))
        peak, unload, further = history[1], history[2], history[3]
        self.assertTrue(history[0].is_plastic is False)
        self.assertTrue(peak.is_plastic)
        self.assertFalse(unload.is_plastic)
        self.assertFalse(further.is_plastic)
        for step in (unload, further):
            self.assertEqual(step.plastic_strain, peak.plastic_strain)
            self.assertEqual(step.accumulated_plastic_strain,
                             peak.accumulated_plastic_strain)
            self.assertEqual(step.cumulative_dissipation_j_m3,
                             peak.cumulative_dissipation_j_m3)
            self.assertEqual(step.dissipation_increment_j_m3, 0.0)
            self.assertEqual(step.consistent_tangent_pa, 210e9)
            self.assertLess(step.stored_energy_j_m3, peak.stored_energy_j_m3)
            self.assertClose(step.stress_pa,
                             210e9 * (step.total_strain - step.plastic_strain),
                             peak.current_yield_pa, "elastic unload stress")
        self.assertLess(unload.stress_pa, peak.stress_pa)
        self.assertLess(further.stress_pa, unload.stress_pa)

    def test_perfect_plasticity_plateau_and_tangent(self):
        material = catory.PlasticMaterial(200e9, 200e6, 0.0)
        strains = [0.002, 0.003]
        history = material.history(strains)
        self.assertHistoryMatches(history, material, _oracle(material, strains))
        self.assertEqual([step.is_plastic for step in history], [True, True])
        for step in history:
            self.assertClose(step.stress_pa, 200e6, 200e6, "plateau stress")
            self.assertEqual(step.consistent_tangent_pa, 0.0)
            self.assertEqual(step.current_yield_pa, 200e6)
            self.assertClose(step.stored_energy_j_m3, 100_000.0, 100_000.0,
                             "stored energy")
        self.assertGreater(history[1].accumulated_plastic_strain,
                           history[0].accumulated_plastic_strain)
        self.assertGreater(history[1].cumulative_dissipation_j_m3,
                           history[0].cumulative_dissipation_j_m3)

    def test_permuting_the_strain_history_changes_the_path(self):
        material = catory.PlasticMaterial(200e9, 200e6, 20e9)
        values = (0.004, 0.0015, -0.002)
        signatures = set()
        for order in itertools.permutations(values):
            history = material.history(order)
            self.assertEqual(history.strains, order)
            self.assertHistoryMatches(history, material, _oracle(material, order))
            signatures.add((
                history[-1].stress_pa,
                history[-1].plastic_strain,
                history[-1].accumulated_plastic_strain,
                history[-1].cumulative_dissipation_j_m3,
            ))
        self.assertGreater(len(signatures), 1)


class Inputs(Case):
    def material(self):
        return catory.PlasticMaterial(210e9, 250e6, 2e9)

    def test_material_and_strain_boundaries(self):
        bad_materials = [
            (0.0, 250e6, 2e9), (-1.0, 250e6, 2e9), (math.nan, 250e6, 2e9),
            (math.inf, 250e6, 2e9), (210e9, 0.0, 2e9), (210e9, -1.0, 2e9),
            (210e9, math.nan, 2e9), (210e9, math.inf, 2e9),
            (210e9, 250e6, -1.0), (210e9, 250e6, math.nan),
            (210e9, 250e6, math.inf), (True, 250e6, 2e9), ("210e9", 250e6, 2e9),
            (5e-324, 250e6, 2e9), (210e9, 5e-324, 2e9),
        ]
        for arguments in bad_materials:
            with self.subTest(material=arguments):
                with self.assertRaises(catory.ModelError):
                    catory.PlasticMaterial(*arguments)
        material = self.material()
        bad_strains = [
            [], (), "", b"0.001", 1, None, [math.nan], [math.inf], [-math.inf],
            [True], ["0.001"], [0.0, math.nan], [5e-324], [0.0, -math.inf],
            (value for value in []),
        ]
        expected = material.to_text([0.001])
        for strains in bad_strains:
            with self.subTest(strains=strains):
                with self.assertRaises(catory.ModelError):
                    material.to_text(strains)
                with self.assertRaises(catory.ModelError):
                    material.history(strains, binary="/nonexistent/plastic")
        self.assertEqual(material.to_text([0.001]), expected)

    def test_model_text_and_workdir(self):
        material = self.material()
        self.assertEqual(
            material.to_text([0.0, 0.001]),
            "material 210000000000.0 250000000.0 2000000000.0\n"
            "strain 0.0\nstrain 0.001\n")
        with tempfile.TemporaryDirectory() as folder:
            history = material.history((value for value in [0.0, 0.001]), workdir=folder)
            self.assertEqual((Path(folder) / "model.txt").read_text(),
                             material.to_text([0.0, 0.001]))
            self.assertTrue((Path(folder) / "results.txt").read_text().endswith("\n"))
            self.assertEqual(history.strains, (0.0, 0.001))

    def test_history_is_immutable_and_reusable(self):
        material = self.material()
        same = catory.PlasticMaterial(210e9, 250e6, 2e9)
        self.assertEqual(material, same)
        self.assertEqual(hash(material), hash(same))
        history = material.history([0.001, 0.002])
        before_steps = history.steps
        before_step = history[0]
        second = material.history([-0.001])
        self.assertEqual(history.steps, before_steps)
        self.assertEqual(history[0], before_step)
        self.assertEqual(len(history), 2)
        self.assertEqual(len(second), 1)
        self.assertEqual(list(history), list(history.steps))
        self.assertIs(history[0], history.steps[0])
        self.assertEqual(history[:1], before_steps[:1])
        self.assertEqual(history.final_step, history.steps[-1])
        self.assertEqual(history.final_state, history.steps[-1].state)
        self.assertEqual(history.initial_state, catory.PlasticState.initial())
        self.assertEqual(history.strains, (0.001, 0.002))
        self.assertEqual(history[-1].regime, "plastic")
        for action in (
            lambda: setattr(material, "young_pa", 1.0),
            lambda: setattr(history, "steps", ()),
            lambda: setattr(history[0], "stress_pa", 0.0),
            lambda: setattr(history[0].state, "accumulated_plastic_strain", 0.0),
        ):
            with self.assertRaises(AttributeError):
                action()

    def test_missing_binary_and_solver_failures(self):
        material = self.material()
        with self.assertRaises(catory.BinaryNotFoundError) as caught:
            material.history([0.001], binary="/nonexistent/plastic")
        self.assertIn("binary argument", str(caught.exception))

        # A finite increment overflow is refused by the real binary with status 1.
        far = catory.PlasticMaterial(2.2250738585072014e-308, 3.0, 0.0)
        with self.assertRaises(catory.SolveFailed) as caught:
            far.history([9.1e307, -9.1e307])
        self.assertEqual(caught.exception.returncode, 1)
        self.assertIn("strain increment", caught.exception.stderr)

        with tempfile.TemporaryDirectory() as folder:
            fake = self._fake(folder, "import sys\n"
                                      "sys.stderr.write('plastic: line 1: bad material\\n')\n"
                                      "sys.exit(2)\n")
            with self.assertRaises(catory.InputRejected) as caught:
                material.history([0.001], binary=fake)
            self.assertEqual(caught.exception.returncode, 2)
            self.assertEqual(caught.exception.input_line,
                             material.to_text([0.001]).splitlines()[0])
            self.assertIn("bad material", caught.exception.stderr)

            fake = self._fake(folder, "import sys\n"
                                      "sys.stderr.write('plastic: boom\\n')\n"
                                      "sys.exit(1)\n")
            with self.assertRaises(catory.SolveFailed) as caught:
                material.history([0.001], binary=fake)
            self.assertEqual(caught.exception.returncode, 1)
            self.assertIn("boom", caught.exception.stderr)

            fake = self._fake(folder, "import time\ntime.sleep(2)\n")
            with self.assertRaises(catory.SolverError) as caught:
                material.history([0.001], binary=fake, timeout=0.05)
            self.assertIsNone(caught.exception.returncode)


class OutputChecks(Case):
    GOOD = ("step 1 0.001 0.001 210000000.0 0.0 0.0 250000000.0 "
            "210000000000.0 0.0 0.0 105000.0 elastic\n")

    def material(self):
        return catory.PlasticMaterial(210e9, 250e6, 2e9)

    def test_bad_replies_are_errors(self):
        material = self.material()
        good = self.GOOD
        fields = good.split()
        def change(index, value):
            copy = list(fields)
            copy[index] = value
            return " ".join(copy) + "\n"
        bad = {
            "empty": "",
            "truncated without newline": good[:-1],
            "blank line": "\n" + good,
            "wrong keyword": change(0, "Step"),
            "wrong step number": change(1, "2"),
            "leading zero step": change(1, "01"),
            "too few tokens": " ".join(fields[:-1]) + "\n",
            "too many tokens": good.replace(" elastic\n", " elastic extra\n"),
            "non numeric": change(4, "abc"),
            "nan": change(4, "nan"),
            "inf": change(9, "inf"),
            "negative alpha": change(6, "-0.1"),
            "negative tangent": change(8, "-1.0"),
            "zero yield": change(7, "0.0"),
            "negative energy": change(11, "-1.0"),
            "bad regime": change(12, "viscoplastic"),
            "wrong total strain echo": change(2, "0.002"),
            "wrong increment echo": change(3, "0.002"),
            "elastic changed alpha": change(6, "0.001"),
            "elastic with dissipation": change(9, "1.0"),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, reply in bad.items():
                with self.subTest(name=name):
                    fake = self._reply_fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        material.history([0.001], binary=fake)

    def test_inconsistent_plastic_history_is_rejected(self):
        material = catory.PlasticMaterial(200000, 100, 0)
        first = "step 1 .001 .001 100 .0005 .0005 100 0 .05 .05 .025 plastic\n"
        bad = [
            (first + "step 2 .001 0 100 .0005 .0005000000004 100 0 4e-11 .05000000004 .025 plastic\n",
             [.001, .001]),
            (first.replace(".05 .05", ".05 0"), [.001]),
            (first.replace(".0005 .0005", ".01 .0005"), [.001]),
            (first.replace(".05 .05", ".02 .02"), [.001]),
            (first + "step 2 -.001 -.002 -100 -.0005 .0015 100 0 .1 .1 .025 plastic\n",
             [.001, -.001]),
            (first + "step 2 -.001 -.002 -100 .0005 .0015 100 0 .1 .15 .025 plastic\n",
             [.001, -.001]),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for reply, strains in bad:
                with self.subTest(reply=reply):
                    fake = self._reply_fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        material.history(strains, binary=fake)

    def test_flow_direction_even_when_cumulative_identities_hold(self):
        material = catory.PlasticMaterial(200000, 100, 0)
        first = "step 1 .001 .001 100 .0005 .0005 100 0 .05 .05 .025 plastic\n"
        # Each tuple isolates one invalid evolution while keeping the
        # dissipation and accumulated strain consistent to reporting precision.
        cases = (
            ("reverse flow in tension", .002, .001, 0, .001, .05, .1),
            ("forward flow in compression", 0, -.001, .001, .001, .05, .1),
            ("reverse flow on hold", .001, 0, 0, .001, .05, .1),
            ("no flow in compression", 0, -.001, .0005, .0005000000004,
             4e-11, .05000000004),
        )
        with tempfile.TemporaryDirectory() as folder:
            for label, eps, deps, ep, alpha, ddiss, total in cases:
                with self.subTest(case=label):
                    reply = first + (f"step 2 {eps} {deps} 100 {ep} {alpha} 100 0 "
                                     f"{ddiss} {total} .025 plastic\n")
                    fake = self._reply_fake(folder, reply)
                    with self.assertRaisesRegex(catory.OutputError, "without plastic evolution"):
                        material.history([.001, eps], binary=fake)

    def test_wrong_step_count_and_plastic_without_flow(self):
        material = self.material()
        plastic_zero = ("step 1 0.001 0.001 210000000.0 0.0 0.0 250000000.0 "
                        "210000000000.0 0.0 0.0 105000.0 plastic\n")
        two_steps = self.GOOD + self.GOOD.replace("step 1", "step 2")
        with tempfile.TemporaryDirectory() as folder:
            for reply, strains in ((plastic_zero, [0.001]), ("", [0.001]),
                                   (self.GOOD, [0.001, 0.002]),
                                   (two_steps, [0.001])):
                with self.subTest(reply=reply[:40], count=len(strains)):
                    fake = self._reply_fake(folder, reply)
                    with self.assertRaises(catory.OutputError):
                        material.history(strains, binary=fake)


if __name__ == "__main__":
    unittest.main()
