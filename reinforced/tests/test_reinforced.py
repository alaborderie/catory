"""Independent tests of the reinforced uniaxial tie module.

Standard library only.  Analytic references are recomputed here from the
Mazars tension branch and uniaxial elastoplastic hardening equations; the
Blood binary is exercised through the Python pilot and directly for input
rejections.
"""
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("REINFORCED_BINARY", ROOT / "build" / "reinforced"))
sys.path.insert(0, str(ROOT))

import pilot  # noqa: E402


def close(got, want, scale=1.0, tol=1e-8):
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


def concrete_ref(eps, prev_kappa, c):
    """Independent Mazars tension branch and active-branch tangent."""
    eps_eq = max(eps, 0.0)
    kappa = max(prev_kappa, eps_eq)
    if kappa <= c.K0:
        keep = 1.0
        slope = 0.0
    else:
        delta = kappa - c.K0
        expo = math.exp(-c.BT * delta) if c.BT * delta <= 1500.0 else 0.0
        keep = (1.0 - c.AT) * c.K0 / kappa + c.AT * expo
        keep = min(1.0, max(0.0, keep))
        if keep < 1.0:
            slope = (1.0 - c.AT) * c.K0 / (kappa * kappa) + c.AT * c.BT * expo
        else:
            slope = 0.0
    loading = eps > prev_kappa and eps > 0.0
    stress = keep * c.Ec * eps
    if loading and keep < 1.0:
        tangent = keep * c.Ec - c.Ec * eps * slope
    else:
        tangent = keep * c.Ec
    return {
        "kappa": kappa, "damage": 1.0 - keep, "stress": stress,
        "tangent": tangent, "energy": 0.5 * stress * eps,
        "loading": loading,
        "regime": ("damage" if keep < 1.0 else "elastic") if loading else "secant",
    }


def steel_ref(eps, state, m):
    """Independent radial return for linear isotropic hardening."""
    eps_p, alpha, diss = state
    trial = m.Es * (eps - eps_p)
    yield_old = m.fy + m.H * alpha
    roundoff = 4.0 * 2.0 ** -52 * max(m.Es * (abs(eps) + abs(eps_p)), yield_old)
    excess = abs(trial) - yield_old
    if excess <= roundoff:
        stress = trial
        if excess > 0.0:
            stress = math.copysign(yield_old, trial)
        return {
            "stress": stress, "yield": yield_old, "eps_p": eps_p,
            "alpha": alpha, "dissipation": diss, "ddiss": 0.0,
            "tangent": m.Es, "regime": "elastic",
            "energy": 0.5 * stress * stress / m.Es + 0.5 * m.H * alpha * alpha,
        }
    sign = 1.0 if trial > 0.0 else -1.0
    dgamma = excess / (m.Es + m.H)
    alpha_new = alpha + dgamma
    eps_p_new = eps_p + sign * dgamma
    yield_new = m.fy + m.H * alpha_new
    stress = sign * yield_new
    ddiss = m.fy * dgamma
    tangent = m.Es * m.H / (m.Es + m.H) if m.H > 0.0 else 0.0
    energy = 0.5 * stress * stress / m.Es + 0.5 * m.H * alpha_new * alpha_new
    return {
        "stress": stress, "yield": yield_new, "eps_p": eps_p_new,
        "alpha": alpha_new, "dissipation": diss + ddiss, "ddiss": ddiss,
        "tangent": tangent, "regime": "plastic", "energy": energy,
    }


def run_raw_text(text, timeout=30):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text, encoding="utf-8")
        return subprocess.run(
            [str(BINARY), str(path)], capture_output=True, text=True,
            timeout=timeout,
        )


VALID_TEXT = """\
concrete 30e9 1e-4 0.8 12000
steel 210e9 500e6 2e9
section 0.01 0.0005
strain 1e-4
"""

CYCLE_STRAINS = (5e-5, 5e-4, 1e-3, 3e-3, 1e-3, 0.0, 2e-3, 4e-3)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.concrete = pilot.Concrete(30e9, 1e-4, 0.8, 12000.0)
        self.steel = pilot.Steel(210e9, 500e6, 2e9)
        self.section = pilot.Section(0.01, 0.0005)

    def test_initial_stiffness_and_force_equilibrium(self):
        eps = 2e-5
        result = pilot.solve(self.concrete, self.steel, self.section, [eps], binary=BINARY)
        self.assertEqual(len(result.steps), 1)
        rec = result.steps[0]
        self.assertEqual(rec.concrete_regime, "elastic")
        self.assertEqual(rec.steel_regime, "elastic")
        self.assertEqual(rec.concrete_damage, 0.0)
        self.assertTrue(close(rec.concrete_stress, self.concrete.Ec * eps, self.concrete.Ec * eps))
        self.assertTrue(close(rec.concrete_tangent, self.concrete.Ec, self.concrete.Ec))
        self.assertTrue(close(rec.steel_stress, self.steel.Es * eps, self.steel.Es * eps))
        self.assertTrue(close(rec.steel_tangent, self.steel.Es, self.steel.Es))
        stiffness = self.section.Ac * self.concrete.Ec + self.section.As * self.steel.Es
        self.assertTrue(close(rec.tangent, stiffness, stiffness))
        self.assertTrue(close(rec.concrete_force, self.section.Ac * rec.concrete_stress,
                              abs(rec.concrete_force)))
        self.assertTrue(close(rec.steel_force, self.section.As * rec.steel_stress,
                              abs(rec.steel_force)))
        self.assertTrue(close(rec.force, rec.concrete_force + rec.steel_force,
                              abs(rec.force)))
        self.assertTrue(close(rec.concrete_energy, 0.5 * rec.concrete_stress * eps,
                              abs(rec.concrete_energy)))

    def test_concrete_mazars_branch_and_irreversible_damage(self):
        c = self.concrete
        strains = [5e-5, 1e-4, 1.5e-4, 5e-4, 1e-3, 2e-4, 0.0, 6e-4, 1.5e-3]
        result = pilot.solve(c, self.steel, self.section, strains, binary=BINARY)
        kappa = 0.0
        previous_damage = 0.0
        for rec in result.steps:
            ref = concrete_ref(rec.strain, kappa, c)
            kappa = ref["kappa"]
            self.assertTrue(close(rec.concrete_damage, ref["damage"], 1.0, 1e-10))
            self.assertTrue(close(rec.concrete_stress, ref["stress"],
                                  c.Ec * abs(rec.strain), 1e-9))
            self.assertTrue(close(rec.concrete_tangent, ref["tangent"],
                                  c.Ec, 1e-9))
            self.assertTrue(close(rec.concrete_energy, ref["energy"],
                                  abs(ref["energy"]), 1e-9))
            self.assertEqual(rec.concrete_regime, ref["regime"])
            if rec.strain == 1e-4:
                self.assertEqual(rec.concrete_damage, 0.0)
            if rec.strain == 0.0:
                self.assertEqual(rec.concrete_stress, 0.0)
                self.assertGreater(rec.concrete_tangent, 0.0)
                self.assertLess(rec.concrete_tangent, c.Ec)
            self.assertGreaterEqual(rec.concrete_damage, previous_damage - 1e-15)
            previous_damage = rec.concrete_damage
        damage_by_strain = {rec.strain: rec for rec in result.steps}
        d_peak = damage_by_strain[1e-3].concrete_damage
        self.assertGreater(d_peak, 0.9)
        self.assertEqual(damage_by_strain[2e-4].concrete_damage, d_peak)
        self.assertEqual(damage_by_strain[0.0].concrete_damage, d_peak)
        self.assertTrue(close(damage_by_strain[2e-4].concrete_stress,
                              (1.0 - d_peak) * c.Ec * 2e-4,
                              c.Ec * 2e-4, 1e-9))
        self.assertTrue(close(damage_by_strain[2e-4].concrete_tangent,
                              (1.0 - d_peak) * c.Ec, c.Ec, 1e-9))
        self.assertGreater(damage_by_strain[1.5e-3].concrete_damage, d_peak)

    def test_steel_plastic_hardening_unload_and_reload(self):
        concrete = pilot.Concrete(30e9, 1.0, 0.8, 0.0)  # no damage in range
        steel = self.steel
        strains = [0.001, 0.003, 0.004, 0.001, 0.0, 0.0035, 0.005]
        result = pilot.solve(concrete, steel, self.section, strains, binary=BINARY)
        state = (0.0, 0.0, 0.0)
        for rec in result.steps:
            ref = steel_ref(rec.strain, state, steel)
            state = (ref["eps_p"], ref["alpha"], ref["dissipation"])
            self.assertTrue(close(rec.steel_stress, ref["stress"], steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_yield, ref["yield"], steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_plastic_strain, ref["eps_p"], 1.0, 1e-9))
            self.assertTrue(close(rec.steel_alpha, ref["alpha"], 1.0, 1e-9))
            self.assertTrue(close(rec.steel_tangent, ref["tangent"], steel.Es, 1e-9))
            self.assertTrue(close(rec.steel_dissipation, ref["dissipation"],
                                  steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_energy, ref["energy"],
                                  abs(ref["energy"]), 1e-9))
            self.assertEqual(rec.steel_regime, ref["regime"])
            self.assertEqual(rec.concrete_damage, 0.0)
            self.assertTrue(close(rec.concrete_stress, concrete.Ec * rec.strain,
                                  concrete.Ec * abs(rec.strain), 1e-9))
        first_plastic = result.steps[1]
        self.assertEqual(first_plastic.steel_regime, "plastic")
        self.assertGreater(first_plastic.steel_alpha, 0.0)
        self.assertGreater(first_plastic.steel_dissipation, 0.0)
        unload = result.steps[3]
        self.assertEqual(unload.steel_regime, "elastic")
        self.assertEqual(unload.steel_alpha, result.steps[2].steel_alpha)
        self.assertEqual(unload.steel_plastic_strain, result.steps[2].steel_plastic_strain)
        self.assertEqual(unload.steel_dissipation, result.steps[2].steel_dissipation)
        self.assertTrue(close(unload.steel_tangent, steel.Es, steel.Es))
        self.assertLess(unload.steel_stress, first_plastic.steel_stress)
        self.assertTrue(close(result.steps[4].steel_stress,
                              -steel.Es * result.steps[2].steel_plastic_strain,
                              steel.fy, 1e-9))
        reload_elastic = result.steps[5]
        self.assertEqual(reload_elastic.steel_regime, "elastic")
        self.assertEqual(reload_elastic.steel_alpha, result.steps[2].steel_alpha)
        self.assertEqual(result.steps[6].steel_regime, "plastic")
        self.assertGreater(result.steps[6].steel_alpha, result.steps[2].steel_alpha)

    def test_tangent_across_thresholds_and_finite_difference(self):
        c = self.concrete
        s = self.steel
        kr = 1e-4
        ey = s.fy / s.Es
        boundary = pilot.solve(
            c, s, self.section,
            [0.999 * kr, kr, 1.001 * kr, 0.999 * ey, ey, 1.001 * ey],
            binary=BINARY,
        )
        below_c, at_c, above_c, below_s, at_s, above_s = boundary.steps
        self.assertEqual(below_c.concrete_damage, 0.0)
        self.assertTrue(close(below_c.concrete_tangent, c.Ec, c.Ec))
        self.assertEqual(at_c.concrete_damage, 0.0)
        self.assertTrue(close(at_c.concrete_tangent, c.Ec, c.Ec))
        self.assertGreater(above_c.concrete_damage, 0.0)
        self.assertLess(above_c.concrete_tangent, c.Ec)
        ref_above = concrete_ref(1.001 * kr, kr, c)
        self.assertTrue(close(above_c.concrete_tangent, ref_above["tangent"],
                              c.Ec, 1e-9))
        self.assertEqual(below_s.steel_regime, "elastic")
        self.assertTrue(close(below_s.steel_tangent, s.Es, s.Es))
        self.assertEqual(at_s.steel_regime, "elastic")
        self.assertTrue(close(at_s.steel_tangent, s.Es, s.Es))
        self.assertEqual(above_s.steel_regime, "plastic")
        self.assertTrue(close(above_s.steel_tangent,
                              s.Es * s.H / (s.Es + s.H), s.Es, 1e-9))

        target_c = 1e-3
        h = 1e-7
        low = pilot.solve(c, s, self.section, [target_c - h], binary=BINARY).steps[0]
        mid = pilot.solve(c, s, self.section, [target_c], binary=BINARY).steps[0]
        high = pilot.solve(c, s, self.section, [target_c + h], binary=BINARY).steps[0]
        fd_c = (high.concrete_stress - low.concrete_stress) / (2.0 * h)
        self.assertTrue(close(mid.concrete_tangent, fd_c, c.Ec, 1e-4))
        target_s = 0.003
        low = pilot.solve(c, s, self.section, [target_s - h], binary=BINARY).steps[0]
        mid = pilot.solve(c, s, self.section, [target_s], binary=BINARY).steps[0]
        high = pilot.solve(c, s, self.section, [target_s + h], binary=BINARY).steps[0]
        fd_s = (high.steel_stress - low.steel_stress) / (2.0 * h)
        self.assertTrue(close(mid.steel_tangent, fd_s, s.Es, 1e-4))
        fd_f = (high.force - low.force) / (2.0 * h)
        self.assertTrue(close(mid.tangent, fd_f, mid.tangent, 1e-4))

    def test_concrete_compression_virgin_and_after_cracking(self):
        c = self.concrete
        # Virgin compression: no tensile history, so concrete stays undamaged
        # and elastic even well above the tensile threshold K0 in magnitude.
        eps = -1e-3
        virgin = pilot.solve(c, self.steel, self.section, [eps], binary=BINARY).steps[0]
        self.assertEqual(virgin.concrete_damage, 0.0)
        self.assertEqual(virgin.concrete_regime, "secant")
        self.assertTrue(close(virgin.concrete_stress, c.Ec * eps, c.Ec * abs(eps), 1e-9))
        self.assertTrue(close(virgin.concrete_tangent, c.Ec, c.Ec, 1e-9))
        self.assertEqual(virgin.steel_regime, "elastic")

        # Crack in tension, unload to zero, then compress.  Damage and kappa
        # remain frozen and compression uses the damaged secant (1-D)Ec.
        cracked = pilot.solve(
            c, self.steel, self.section, [1e-3, 0.0, -5e-4], binary=BINARY,
        )
        peak, zero, compression = cracked.steps
        damage = peak.concrete_damage
        self.assertGreater(damage, 0.9)
        self.assertEqual(zero.concrete_damage, damage)
        self.assertEqual(compression.concrete_damage, damage)
        self.assertEqual(compression.concrete_regime, "secant")
        self.assertTrue(close(compression.concrete_stress,
                              (1.0 - damage) * c.Ec * (-5e-4),
                              c.Ec * 5e-4, 1e-9))
        self.assertTrue(close(compression.concrete_tangent,
                              (1.0 - damage) * c.Ec, c.Ec, 1e-9))
        self.assertLess(compression.concrete_stress, 0.0)

    def test_steel_reverse_plasticisation(self):
        concrete = pilot.Concrete(30e9, 1.0, 0.8, 0.0)
        steel = self.steel
        strains = [0.004, -0.004, 0.004]
        result = pilot.solve(concrete, steel, self.section, strains, binary=BINARY)
        state = (0.0, 0.0, 0.0)
        references = []
        for rec in result.steps:
            ref = steel_ref(rec.strain, state, steel)
            state = (ref["eps_p"], ref["alpha"], ref["dissipation"])
            references.append((rec, ref))
            self.assertEqual(rec.concrete_damage, 0.0)
        forward, reverse, again = references
        self.assertEqual(forward[0].steel_regime, "plastic")
        self.assertEqual(reverse[0].steel_regime, "plastic")
        self.assertEqual(again[0].steel_regime, "plastic")
        self.assertGreater(forward[0].steel_stress, 0.0)
        self.assertLess(reverse[0].steel_stress, 0.0)
        self.assertGreater(again[0].steel_stress, 0.0)
        for rec, ref in references:
            self.assertTrue(close(rec.steel_stress, ref["stress"], steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_yield, ref["yield"], steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_plastic_strain, ref["eps_p"], 1.0, 1e-9))
            self.assertTrue(close(rec.steel_alpha, ref["alpha"], 1.0, 1e-9))
            self.assertTrue(close(rec.steel_dissipation, ref["dissipation"],
                                  steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_tangent, ref["tangent"], steel.Es, 1e-9))
        self.assertGreater(reverse[0].steel_alpha, forward[0].steel_alpha)
        self.assertLess(reverse[0].steel_plastic_strain, 0.0)
        self.assertGreater(again[0].steel_alpha, reverse[0].steel_alpha)
        self.assertGreater(reverse[0].steel_dissipation,
                           forward[0].steel_dissipation)

    def test_steel_repeated_cycle_rounding_plateau(self):
        concrete = pilot.Concrete(30e9, 1.0, 0.8, 0.0)
        steel = self.steel
        strains = [0.0111, -0.026] * 3 + [0.0, 0.0]
        result = pilot.solve(concrete, steel, self.section, strains, binary=BINARY)
        first_zero, second_zero = result.steps[6], result.steps[7]
        self.assertEqual(first_zero.steel_regime, "plastic")
        self.assertEqual(second_zero.steel_regime, "elastic")
        self.assertEqual(second_zero.steel_alpha, first_zero.steel_alpha)
        self.assertEqual(second_zero.steel_plastic_strain,
                         first_zero.steel_plastic_strain)
        self.assertEqual(second_zero.steel_dissipation,
                         first_zero.steel_dissipation)
        self.assertEqual(second_zero.steel_yield, first_zero.steel_yield)
        self.assertTrue(close(second_zero.steel_stress,
                              first_zero.steel_yield, steel.fy, 1e-9))
        self.assertTrue(close(second_zero.steel_tangent, steel.Es, steel.Es, 1e-9))

        # A genuinely representable overshoot beyond the rounding band still
        # yields plastically; an overflowing history is still a hard failure.
        ey = steel.fy / steel.Es
        real = pilot.solve(
            concrete, steel, self.section, [ey * (1.0 + 1e-9)], binary=BINARY,
        ).steps[0]
        self.assertEqual(real.steel_regime, "plastic")
        self.assertGreater(real.steel_alpha, 0.0)
        self.assertTrue(close(real.steel_tangent,
                              steel.Es * steel.H / (steel.Es + steel.H),
                              steel.Es, 1e-9))
        failed = run_raw_text(
            "concrete 30e9 1.0 0.8 0.0\n"
            "steel 210e9 500e6 2e9\n"
            "section 0.01 0.0005\n"
            "strain 1e300\n"
        )
        self.assertEqual(failed.returncode, 1)
        self.assertEqual(failed.stdout, "")
        self.assertTrue(failed.stderr.startswith("reinforced:"), failed.stderr)

    def test_plane_closed_uniaxial_tension_case(self):
        # Exact closed-form case of plane/src/mazars_tests.blood:
        # E=1000, K0=1e-4, AT=0.5, BT=2000, strain=3e-4 then lower=1e-4.
        concrete = pilot.Concrete(1000.0, 1e-4, 0.5, 2000.0)
        steel = pilot.Steel(210e9, 500e6, 2e9)
        section = pilot.Section(1.0, 1e-6)
        result = pilot.solve(
            concrete, steel, section, [3e-4, 1e-4], binary=BINARY,
        )
        strain = 3e-4
        dt = 1.0 - (1.0 - 0.5) * 1e-4 / strain \
            - 0.5 * math.exp(-2000.0 * (strain - 1e-4))
        loaded, unloaded = result.steps
        self.assertTrue(close(loaded.concrete_damage, dt, 1.0, 1e-12))
        self.assertTrue(close(loaded.concrete_stress,
                              (1.0 - dt) * 1000.0 * strain,
                              1000.0 * strain, 1e-12))
        self.assertTrue(close(unloaded.concrete_damage, dt, 1.0, 1e-12))
        self.assertTrue(close(unloaded.concrete_stress,
                              (1.0 - dt) * 1000.0 * 1e-4,
                              1000.0 * 1e-4, 1e-12))

    def test_one_step_jump_across_both_thresholds(self):
        eps = 0.005
        result = pilot.solve(self.concrete, self.steel, self.section, [eps], binary=BINARY)
        rec = result.steps[0]
        cref = concrete_ref(eps, 0.0, self.concrete)
        sref = steel_ref(eps, (0.0, 0.0, 0.0), self.steel)
        self.assertTrue(close(rec.concrete_damage, cref["damage"], 1.0, 1e-10))
        self.assertTrue(close(rec.concrete_tangent, cref["tangent"],
                              self.concrete.Ec, 1e-8))
        self.assertTrue(close(rec.steel_stress, sref["stress"], self.steel.fy, 1e-9))
        self.assertTrue(close(rec.steel_alpha, sref["alpha"], 1.0, 1e-9))
        self.assertTrue(close(rec.force, self.section.Ac * cref["stress"] +
                              self.section.As * sref["stress"],
                              abs(rec.force), 1e-9))


class RejectionAndPilotTests(unittest.TestCase):
    def assert_rejected(self, text):
        proc = run_raw_text(text)
        self.assertEqual(proc.returncode, 2, (text, proc.stdout, proc.stderr))
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("reinforced:"), proc.stderr)

    def test_nonphysical_parameters_and_malformed_input(self):
        base = {
            "concrete": "concrete 30e9 1e-4 0.8 12000\n",
            "steel": "steel 210e9 500e6 2e9\n",
            "section": "section 0.01 0.0005\n",
            "strain": "strain 1e-4\n",
        }
        self.assert_rejected(VALID_TEXT + "strain nan\n")
        self.assert_rejected(VALID_TEXT + "strain inf\n")
        self.assert_rejected(VALID_TEXT + "strain 1e-400\n")
        bad_values = [
            ("concrete", "concrete 0 1e-4 0.8 12000\n"),
            ("concrete", "concrete -1 1e-4 0.8 12000\n"),
            ("concrete", "concrete 30e9 0 0.8 12000\n"),
            ("concrete", "concrete 30e9 -1e-4 0.8 12000\n"),
            ("concrete", "concrete 30e9 1e-4 -0.1 12000\n"),
            ("concrete", "concrete 30e9 1e-4 1.1 12000\n"),
            ("concrete", "concrete 30e9 1e-4 0.8 -1\n"),
            ("concrete", "concrete inf 1e-4 0.8 12000\n"),
            ("steel", "steel 0 500e6 2e9\n"),
            ("steel", "steel 210e9 0 2e9\n"),
            ("steel", "steel 210e9 500e6 -1\n"),
            ("steel", "steel nan 500e6 2e9\n"),
            ("section", "section 0 0.0005\n"),
            ("section", "section 0.01 0\n"),
            ("section", "section 0.01 -0.0005\n"),
            ("section", "section 0.01\n"),
            ("strain", "strain\n"),
            ("strain", "unknown 1\n"),
        ]
        for key, replacement in bad_values:
            parts = dict(base)
            parts[key] = replacement
            text = "".join(parts[k] for k in ("concrete", "steel", "section", "strain"))
            self.assert_rejected(text)
        self.assert_rejected(VALID_TEXT + "concrete 30e9 1e-4 0.8 12000\n")
        self.assert_rejected(VALID_TEXT.replace("steel ", ""))
        self.assert_rejected("concrete 30e9 1e-4 0.8 12000\nsteel 210e9 500e6 2e9\nsection 0.01 0.0005\n")
        self.assert_rejected(VALID_TEXT + "strain abc\n")

    def test_missing_file_and_python_validation(self):
        proc = subprocess.run(
            [str(BINARY), "/nonexistent/reinforced-model.txt"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("reinforced:"))
        with self.assertRaises(ValueError):
            pilot.Concrete(0.0, 1e-4, 0.8, 12000.0)
        with self.assertRaises(ValueError):
            pilot.Concrete(30e9, 1e-4, 1.2, 12000.0)
        with self.assertRaises(ValueError):
            pilot.Steel(210e9, 0.0, 2e9)
        with self.assertRaises(ValueError):
            pilot.Steel(210e9, 500e6, -1.0)
        with self.assertRaises(ValueError):
            pilot.Section(0.0, 0.0005)
        with self.assertRaises(ValueError):
            pilot.Concrete(float("nan"), 1e-4, 0.8, 12000.0)
        with self.assertRaises(ValueError):
            pilot.format_model(
                pilot.Concrete(30e9, 1e-4, 0.8, 12000.0),
                pilot.Steel(210e9, 500e6, 2e9),
                pilot.Section(0.01, 0.0005), [],
            )
        with self.assertRaises(ValueError):
            pilot.solve(
                pilot.Concrete(30e9, 1e-4, 0.8, 12000.0),
                pilot.Steel(210e9, 500e6, 2e9),
                pilot.Section(0.01, 0.0005), [float("nan")], binary=BINARY,
            )

    def _raw_output(self, concrete, steel, section, strains):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model.txt"
            model.write_text(pilot.format_model(concrete, steel, section, strains))
            proc = subprocess.run(
                [str(BINARY), str(model)], capture_output=True, text=True,
                timeout=30, check=True,
            )
        return proc.stdout.splitlines()

    def _mutate_concrete_stress(self, lines, strain, section, delta):
        """Coherently mutate stress, energy, concrete force and total force."""
        lines = list(lines)
        index = next(i for i, line in enumerate(lines) if line.startswith("step 1 "))
        fields = lines[index].split()
        stress = float(fields[4]) + delta
        concrete_force = section.Ac * stress
        steel_force = float(fields[17])
        fields[4] = repr(stress)
        fields[7] = repr(0.5 * stress * strain)
        fields[16] = repr(concrete_force)
        fields[18] = repr(concrete_force + steel_force)
        lines[index] = " ".join(fields)
        return lines

    def test_pilot_near_complete_damage_roundoff_and_significant_errors(self):
        steel = pilot.Steel(210e9, 500e6, 2e9)
        section = pilot.Section(0.01, 0.0005)

        # Near complete damage: the valid output is accepted despite D = 1-D
        # cancellation, but a coherently propagated stress mutation is not.
        concrete = pilot.Concrete(30e9, 1e-4, 1.0, 12000.0)
        strains = (2.5e-3,)
        result = pilot.solve(concrete, steel, section, strains, binary=BINARY)
        self.assertGreater(result.steps[0].concrete_damage, 0.999999)
        lines = self._raw_output(concrete, steel, section, strains)
        tampered = self._mutate_concrete_stress(lines, strains[0], section, 1e-5)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete, steel,
                                section, strains)
        index = next(i for i, line in enumerate(lines) if line.startswith("step 1 "))
        fields = lines[index].split()
        fields[3] = "0.9"
        tampered = list(lines)
        tampered[index] = " ".join(fields)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete, steel,
                                section, strains)

        # Low strain: stress is 300 Pa while (1-D)Ec = 30 GPa.  The old scale
        # admitted ~300 Pa; a coherent +250 Pa mutation must now be refused.
        concrete_low = pilot.Concrete(30e9, 1e-4, 0.8, 12000.0)
        low_strains = (1e-8,)
        low = pilot.solve(concrete_low, steel, section, low_strains, binary=BINARY)
        self.assertTrue(close(low.steps[0].concrete_stress, 300.0, 300.0, 1e-9))
        lines = self._raw_output(concrete_low, steel, section, low_strains)
        tampered = self._mutate_concrete_stress(lines, low_strains[0], section, 250.0)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete_low,
                                steel, section, low_strains)

        # Zero strain: stress and energy are exactly zero and any non-zero
        # mutation is refused even though the absolute roundoff allowance is 0.
        zero_strains = (0.0,)
        zero = pilot.solve(concrete_low, steel, section, zero_strains, binary=BINARY)
        self.assertEqual(zero.steps[0].concrete_stress, 0.0)
        lines = self._raw_output(concrete_low, steel, section, zero_strains)
        tampered = self._mutate_concrete_stress(lines, 0.0, section, 1e-12)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete_low,
                                steel, section, zero_strains)

    def test_pilot_rejects_tampered_output(self):
        concrete = pilot.Concrete(30e9, 1e-4, 0.8, 12000.0)
        steel = pilot.Steel(210e9, 500e6, 2e9)
        section = pilot.Section(0.01, 0.0005)
        good = subprocess.run(
            [str(BINARY), str(ROOT / "examples" / "cycle.txt")],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        lines = good.splitlines()
        first = next(i for i, line in enumerate(lines) if line.startswith("step 1 "))
        fields = lines[first].split()
        fields[18] = "0.0"
        tampered = list(lines)
        tampered[first] = " ".join(fields)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete, steel,
                                section, CYCLE_STRAINS)
        tampered = list(lines)
        tampered[first] = lines[first].replace("step 1 ", "step 2 ", 1)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("\n".join(tampered) + "\n", concrete, steel,
                                section, CYCLE_STRAINS)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_output("garbage\n", concrete, steel, section, (1e-4,))


if __name__ == "__main__":
    unittest.main()
