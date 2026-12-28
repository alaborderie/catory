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


# ---- Embedded steel rebar element in a 2D T3 triangle ---------------------

BAR_VALID_TEXT = """\
steel 210e9 500e6 2e9
triangle 0 0 1 0 0 1
bar 0.0005 0.2 0.2 0.8 0.2
displacement 0 0 1e-4 0 0 0
"""


def bar_b_ref(triangle, rebar):
    """Independent barycentric shape vector b in strain = b . u."""
    x1, y1, x2, y2, x3, y3 = (
        triangle.x1, triangle.y1, triangle.x2,
        triangle.y2, triangle.x3, triangle.y3,
    )
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)

    def bary(px, py):
        rx, ry = px - x1, py - y1
        l2 = (rx * (y3 - y1) - (x3 - x1) * ry) / det
        l3 = ((x2 - x1) * ry - rx * (y2 - y1)) / det
        return 1.0 - l2 - l3, l2, l3

    lp = bary(rebar.px, rebar.py)
    lq = bary(rebar.qx, rebar.qy)
    dx = rebar.qx - rebar.px
    dy = rebar.qy - rebar.py
    length = math.hypot(dx, dy)
    ex = dx / length
    ey = dy / length
    d2 = (dx * (y3 - y1) - (x3 - x1) * dy) / det
    d3 = ((x2 - x1) * dy - dx * (y2 - y1)) / det
    d = [-(d2 + d3), d2, d3]
    b = []
    for i in range(3):
        c = d[i] / length
        b.extend((c * ex, c * ey))
    return tuple(b), (ex, ey), length, lp, lq


def bar_geometry(steel, triangle, rebar, displacement_steps):
    return pilot.solve_bar(steel, triangle, rebar, displacement_steps,
                           binary=BINARY)


class BarReferenceTests(unittest.TestCase):
    def setUp(self):
        self.steel = pilot.Steel(210e9, 500e6, 2e9)
        self.triangle = pilot.Triangle(0, 0, 2, 0, 0, 1)
        self.rebar = pilot.Rebar(0.0005, 0.2, 0.1, 1.2, 0.3)
        self.b, self.e, self.length, _, _ = bar_b_ref(self.triangle, self.rebar)

    def test_translation_and_infinitesimal_rotation_are_objective(self):
        tx, ty = 1.7e-3, -0.9e-3
        translation = (tx, ty) * 3
        result = bar_geometry(
            self.steel, self.triangle, self.rebar, [translation],
        )
        rec = result.steps[0]
        self.assertLess(abs(rec.strain), 1e-12)
        self.assertLess(abs(rec.steel_stress),
                        self.steel.Es * 1e-12)
        self.assertLess(abs(rec.axial_force),
                        self.rebar.As * self.steel.Es * 1e-12)
        self.assertTrue(all(abs(f) <= self.rebar.As * self.steel.Es * 1e-12
                            for f in rec.forces))

        omega = 1.0e-3
        pts = ((0, 0), (2, 0), (0, 1))
        rotation = tuple(c for x, y in pts
                         for c in (-omega * y, omega * x))
        result = bar_geometry(
            self.steel, self.triangle, self.rebar, [rotation],
        )
        rec = result.steps[0]
        self.assertLess(abs(rec.strain), 1e-12)
        self.assertLess(abs(rec.steel_stress),
                        self.steel.Es * 1e-12)
        self.assertLess(abs(rec.axial_force),
                        self.rebar.As * self.steel.Es * 1e-12)

    def test_aligned_tension_is_equivalent_to_1d_steel(self):
        triangle = pilot.Triangle(0, 0, 1, 0, 0, 1)
        rebar = pilot.Rebar(0.0005, 0.2, 0.1, 0.8, 0.1)
        strain_history = (1e-3, 3e-3, 1e-3)
        displacements = []
        for eps in strain_history:
            displacements.append((0.0, 0.0, eps, 0.0, 0.0, 0.0))
        bar_result = bar_geometry(
            self.steel, triangle, rebar, displacements,
        )
        concrete = pilot.Concrete(1.0, 1.0, 0.0, 0.0)
        section = pilot.Section(1.0, rebar.As)
        tie_result = pilot.solve(
            concrete, self.steel, section, strain_history, binary=BINARY,
        )
        b, _, length, _, _ = bar_b_ref(triangle, rebar)
        for bar_rec, tie_rec in zip(bar_result.steps, tie_result.steps):
            self.assertTrue(close(bar_rec.strain, tie_rec.strain,
                                  abs(tie_rec.strain), 1e-9))
            self.assertTrue(close(bar_rec.steel_stress, tie_rec.steel_stress,
                                  self.steel.fy, 1e-9))
            self.assertTrue(close(bar_rec.axial_force, tie_rec.steel_force,
                                  abs(tie_rec.steel_force), 1e-9))
            self.assertTrue(close(bar_rec.steel_tangent, tie_rec.steel_tangent,
                                  self.steel.Es, 1e-9))
            self.assertTrue(close(bar_rec.steel_alpha, tie_rec.steel_alpha,
                                  1.0, 1e-9))
            self.assertTrue(close(bar_rec.steel_plastic_strain,
                                  tie_rec.steel_plastic_strain, 1.0, 1e-9))
            self.assertTrue(close(bar_rec.steel_dissipation,
                                  tie_rec.steel_dissipation,
                                  self.steel.fy, 1e-9))
            self.assertTrue(close(bar_rec.steel_energy, tie_rec.steel_energy,
                                  abs(tie_rec.steel_energy), 1e-9))
            for r in range(6):
                for c in range(6):
                    ref = (rebar.As * bar_rec.steel_tangent * length
                           * b[r] * b[c])
                    self.assertTrue(close(
                        bar_rec.tangent[6 * r + c], ref,
                        abs(rebar.As * bar_rec.steel_tangent * length), 1e-9,
                    ))
        self.assertEqual([r.steel_regime for r in bar_result.steps],
                         ["elastic", "plastic", "elastic"])

    def test_length_factor_force_tangent_additivity_and_energy(self):
        triangle = pilot.Triangle(0, 0, 2, 0, 0, 2)
        rebar = pilot.Rebar(0.0005, 0, 0, 2, 0)
        disp = (0.0, 0.0, 2e-3, 0.0, 0.0, 0.0)
        rec = bar_geometry(self.steel, triangle, rebar, [disp]).steps[0]
        expected_strain = 1e-3
        expected_N = rebar.As * self.steel.Es * expected_strain
        self.assertTrue(close(rec.strain, expected_strain, 1e-3, 1e-12))
        self.assertTrue(close(rec.axial_force, expected_N, expected_N, 1e-10))
        self.assertTrue(close(rec.forces[0], -expected_N, expected_N, 1e-10))
        self.assertTrue(close(rec.forces[2], 105000.0, 105000.0, 1e-10))
        self.assertTrue(close(rec.forces[4], 0.0, expected_N, 1e-10))
        expected_K22 = rebar.As * self.steel.Es / 2.0
        self.assertTrue(close(expected_K22, 5.25e7, 5.25e7, 1e-12))
        self.assertTrue(close(rec.tangent[14], 5.25e7, 5.25e7, 1e-10))
        self.assertTrue(close(rec.tangent[0], expected_K22, expected_K22, 1e-10))
        self.assertTrue(close(rec.tangent[2], -expected_K22, expected_K22, 1e-10))

        # Two half-length segments in the same affine strain field add up
        # to the whole-bar end force.
        halves = [
            bar_geometry(
                self.steel, triangle,
                pilot.Rebar(0.0005, x, 0, x + 1, 0), [disp],
            ).steps[0].forces[2]
            for x in (0.0, 1.0)
        ]
        self.assertTrue(close(halves[0], 52500.0, 52500.0, 1e-10))
        self.assertTrue(close(halves[1], 52500.0, 52500.0, 1e-10))
        self.assertTrue(close(sum(halves), rec.forces[2], 105000.0, 1e-10))

        # Virtual work and derivative of the total bar energy As L psi.
        h = 1e-6
        low = bar_geometry(
            self.steel, triangle, rebar,
            [(0.0, 0.0, 2e-3 - h, 0.0, 0.0, 0.0)],
        ).steps[0]
        high = bar_geometry(
            self.steel, triangle, rebar,
            [(0.0, 0.0, 2e-3 + h, 0.0, 0.0, 0.0)],
        ).steps[0]
        length = 2.0
        energy_plus = rebar.As * length * high.steel_energy
        energy_minus = rebar.As * length * low.steel_energy
        fd_energy = (energy_plus - energy_minus) / (2.0 * h)
        self.assertTrue(close(fd_energy, rec.forces[2], 105000.0, 1e-5))
        work = sum(rec.forces[i] * disp[i] for i in range(6))
        self.assertTrue(close(work, rec.axial_force * rec.strain * length,
                              abs(work), 1e-10))

    def test_short_bar_accuracy_and_offset_rotation_objectivity(self):
        from fractions import Fraction as F
        steel = self.steel
        tri = (0.13, 0.27, 2.31, 0.41, 0.35, 1.93)
        for length in (1e-3, 1e-9, 1e-12, 1e-15):
            rebar = pilot.Rebar(5e-4, 0.8, 0.8,
                                0.8 + length * 0.6, 0.8 + length * 0.8)
            geometry = pilot._bar_geometry(pilot.Triangle(*tri), rebar)
            ft = tuple(F(v) for v in tri)
            fr = (F(5e-4), F(0.8), F(0.8), F(rebar.qx), F(rebar.qy))
            x1, y1, x2, y2, x3, y3 = ft
            dx, dy = fr[3] - fr[1], fr[4] - fr[2]
            det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            d2 = (dx * (y3 - y1) - (x3 - x1) * dy) / det
            d3 = ((x2 - x1) * dy - dx * (y2 - y1)) / det
            l2 = dx * dx + dy * dy
            exact_b = [float(c * e / l2)
                       for c in (-d2 - d3, d2, d3) for e in (dx, dy)]
            error = max(abs(a - b) / max(abs(b), 1e-300)
                        for a, b in zip(geometry["b"], exact_b))
            self.assertLess(error, 1e-12, length)

        # Rigid infinitesimal rotation of a tiny bar and of a triangle far
        # from the origin gives a vanishing axial strain.
        omega = 1e-3
        tiny = pilot.Rebar(5e-4, 0.8, 0.8, 0.8 + 3e-16, 0.8 + 7e-16)
        triangle = pilot.Triangle(*tri)
        rot = tuple(c for i in range(3)
                    for c in (-omega * tri[2 * i + 1],
                              omega * tri[2 * i]))
        rec = bar_geometry(steel, triangle, tiny, [rot]).steps[0]
        self.assertLess(abs(rec.strain), 1e-12)
        self.assertLess(abs(rec.steel_stress), steel.Es * 1e-12)

        shifted = tuple(v + 1e6 for v in tri)
        tri_big = pilot.Triangle(*shifted)
        bar_big = pilot.Rebar(5e-4, 1e6 + 0.5, 1e6 + 0.6,
                              1e6 + 1.1, 1e6 + 0.9)
        rec = bar_geometry(steel, tri_big, bar_big, [rot]).steps[0]
        self.assertLess(abs(rec.strain), 1e-9)

    def test_oblique_bias_and_shear_projection(self):
        triangle = pilot.Triangle(0, 0, 2, 0, 0, 2)
        rebar = pilot.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)
        b, (ex, ey), _, _, _ = bar_b_ref(triangle, rebar)
        self.assertGreater(abs(ex - ey), 0.1)  # genuinely oblique
        eps = 2e-4
        # Affine uniaxial strain u_x = eps*x: bar strain = eps*ex^2.
        d_stretch = tuple(c for x, y in ((0, 0), (2, 0), (0, 2))
                          for c in (eps * x, 0.0))
        # Affine simple shear u_x = gamma*y: bar strain = gamma*ex*ey.
        gamma = 3e-4
        d_shear = tuple(c for x, y in ((0, 0), (2, 0), (0, 2))
                        for c in (gamma * y, 0.0))
        result = bar_geometry(
            self.steel, triangle, rebar, [d_stretch, d_shear],
        )
        stretch, shear = result.steps
        self.assertTrue(close(stretch.strain, eps * ex * ex,
                              eps, 1e-10))
        self.assertTrue(close(stretch.strain,
                              sum(b[i] * d_stretch[i] for i in range(6)),
                              eps, 1e-10))
        self.assertTrue(close(stretch.steel_stress,
                              self.steel.Es * stretch.strain,
                              self.steel.Es * eps, 1e-10))
        self.assertTrue(close(shear.strain, gamma * ex * ey,
                              gamma, 1e-10))
        self.assertTrue(close(shear.strain,
                              sum(b[i] * d_shear[i] for i in range(6)),
                              gamma, 1e-10))
        self.assertNotEqual(stretch.strain, eps)

    def test_force_and_moment_equilibrium_and_virtual_work(self):
        triangle = pilot.Triangle(0.3, -0.2, 2.4, 0.1, 0.1, 1.9)
        rebar = pilot.Rebar(0.0005, 0.5, 0.1, 1.2, 0.7)
        b, _, length, _, _ = bar_b_ref(triangle, rebar)
        d_elastic = (1.1e-4, -2.0e-5, -3.5e-5, 0.8e-4, 0.4e-5, 1.6e-4)
        strain_elastic = sum(b[i] * d_elastic[i] for i in range(6))
        factor = 5e-3 / strain_elastic
        d_plastic = tuple(factor * x for x in d_elastic)
        result = bar_geometry(
            self.steel, triangle, rebar, [d_elastic, d_plastic],
        )
        pts = ((triangle.x1, triangle.y1), (triangle.x2, triangle.y2),
               (triangle.x3, triangle.y3))
        for rec, disp in zip(result.steps, (d_elastic, d_plastic)):
            f = rec.forces
            self.assertLess(abs(sum(f[0::2])),
                            max(1.0, abs(rec.axial_force)) * 1e-9)
            self.assertLess(abs(sum(f[1::2])),
                            max(1.0, abs(rec.axial_force)) * 1e-9)
            moment = sum(pts[i][0] * f[2 * i + 1]
                         - pts[i][1] * f[2 * i]
                         for i in range(3))
            self.assertLess(abs(moment),
                            max(1.0, abs(rec.axial_force)) * 1e-9)
            shift = (0.7, -1.3)
            moment_shift = sum((pts[i][0] - shift[0]) * f[2 * i + 1]
                               - (pts[i][1] - shift[1]) * f[2 * i]
                               for i in range(3))
            self.assertLess(abs(moment_shift),
                            max(1.0, abs(rec.axial_force)) * 1e-9)
            work = sum(f[i] * disp[i] for i in range(6))
            energy_work = rec.axial_force * rec.strain * length
            self.assertTrue(close(work, energy_work,
                                  abs(energy_work), 1e-8))
            for r in range(6):
                for c in range(6):
                    self.assertEqual(rec.tangent[6 * r + c],
                                     rec.tangent[6 * c + r])
            # Rigid translations and rotation lie in the tangent nullspace.
            for rigid in ((1, 0) * 3, (0, 1) * 3,
                          (-pts[0][1], pts[0][0],
                           -pts[1][1], pts[1][0],
                           -pts[2][1], pts[2][0])):
                for r in range(6):
                    ku = sum(rec.tangent[6 * r + c] * rigid[c]
                             for c in range(6))
                    self.assertLess(abs(ku),
                                    max(1e-6, abs(rebar.As * rec.steel_tangent
                                                  * length
                                                  * sum(abs(v) for v in b)))
                                    * 1e-9)
        self.assertEqual(result.steps[0].steel_regime, "elastic")
        self.assertEqual(result.steps[1].steel_regime, "plastic")

    def test_consistent_tangent_matches_finite_differences(self):
        triangle = pilot.Triangle(0, 0, 2, 0, 0, 2)
        rebar = pilot.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)
        b, _, _, _, _ = bar_b_ref(triangle, rebar)
        bb = sum(v * v for v in b)

        def disp_for_strain(eps):
            return tuple(eps * v / bb for v in b)

        for prefix, target_strain, expected_regime in (
            ((), 1e-3, "elastic"),
            ((disp_for_strain(3e-3),), 6e-3, "plastic"),
        ):
            target = disp_for_strain(target_strain)
            base = bar_geometry(self.steel, triangle, rebar,
                                list(prefix) + [target])
            rec = base.steps[-1]
            self.assertEqual(rec.steel_regime, expected_regime)
            if expected_regime == "plastic":
                self.assertTrue(close(
                    rec.steel_tangent,
                    self.steel.Es * self.steel.H / (self.steel.Es + self.steel.H),
                    self.steel.Es, 1e-9,
                ))
                self.assertLess(rec.steel_tangent, self.steel.Es)
            h = 1e-7
            fd = [0.0] * 36
            for col in range(6):
                plus = list(target)
                minus = list(target)
                plus[col] += h
                minus[col] -= h
                fp = bar_geometry(self.steel, triangle, rebar,
                                  list(prefix) + [tuple(plus)]).steps[-1].forces
                fm = bar_geometry(self.steel, triangle, rebar,
                                  list(prefix) + [tuple(minus)]).steps[-1].forces
                for row in range(6):
                    fd[6 * row + col] = (fp[row] - fm[row]) / (2.0 * h)
            scale = max(abs(v) for v in rec.tangent)
            for k in range(36):
                self.assertTrue(close(rec.tangent[k], fd[k], scale, 1e-4),
                                (prefix, k, rec.tangent[k], fd[k]))

    def test_unloading_preserves_plastic_state_and_reloading_works(self):
        triangle = pilot.Triangle(0, 0, 2, 0, 0, 2)
        rebar = pilot.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)
        b, _, _, _, _ = bar_b_ref(triangle, rebar)
        bb = sum(v * v for v in b)
        strains = (1e-3, 4e-3, 2e-3, 0.0, 3e-3, 5e-3)
        displacements = [tuple(eps * v / bb for v in b) for eps in strains]
        result = bar_geometry(self.steel, triangle, rebar, displacements)
        state = (0.0, 0.0, 0.0)
        for rec in result.steps:
            ref = steel_ref(rec.strain, state, self.steel)
            state = (ref["eps_p"], ref["alpha"], ref["dissipation"])
            self.assertEqual(rec.steel_regime, ref["regime"])
            self.assertTrue(close(rec.steel_stress, ref["stress"],
                                  self.steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_yield, ref["yield"],
                                  self.steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_plastic_strain, ref["eps_p"],
                                  1.0, 1e-9))
            self.assertTrue(close(rec.steel_alpha, ref["alpha"],
                                  1.0, 1e-9))
            self.assertTrue(close(rec.steel_tangent, ref["tangent"],
                                  self.steel.Es, 1e-9))
            self.assertTrue(close(rec.steel_dissipation,
                                  ref["dissipation"], self.steel.fy, 1e-9))
            self.assertTrue(close(rec.steel_energy, ref["energy"],
                                  abs(ref["energy"]), 1e-9))
        peak, unload, zero, reload_below, plastic = (
            result.steps[1], result.steps[2], result.steps[3],
            result.steps[4], result.steps[5],
        )
        self.assertEqual(peak.steel_regime, "plastic")
        self.assertEqual(unload.steel_regime, "elastic")
        self.assertEqual(zero.steel_regime, "elastic")
        self.assertEqual(reload_below.steel_regime, "elastic")
        self.assertEqual(plastic.steel_regime, "plastic")
        for later in (unload, zero, reload_below):
            self.assertEqual(later.steel_alpha, peak.steel_alpha)
            self.assertEqual(later.steel_plastic_strain,
                             peak.steel_plastic_strain)
            self.assertEqual(later.steel_dissipation,
                             peak.steel_dissipation)
            self.assertTrue(close(later.steel_tangent, self.steel.Es,
                                  self.steel.Es, 1e-9))
        self.assertGreater(plastic.steel_alpha, peak.steel_alpha)
        self.assertLess(unload.steel_stress, peak.steel_stress)
        self.assertLess(zero.steel_stress, 0.0)

    def test_boundary_endpoints_are_accepted(self):
        triangle = pilot.Triangle(0, 0, 1, 0, 0, 1)
        for p, q in (((0, 0), (1, 0)), ((0, 0), (0, 1)),
                     ((1, 0), (0, 1)), ((0.5, 0), (0, 0.5))):
            rebar = pilot.Rebar(0.0005, p[0], p[1], q[0], q[1])
            result = bar_geometry(
                self.steel, triangle, rebar,
                [tuple(c for x, y in ((0, 0), (1, 0), (0, 1))
                       for c in (1e-4 * x, 0.0))],
            )
            self.assertEqual(len(result.steps), 1)


class BarRejectionAndPilotTests(unittest.TestCase):
    def assert_rejected(self, text, code=2):
        proc = run_raw_text(text)
        self.assertEqual(proc.returncode, code, (text, proc.stdout, proc.stderr))
        self.assertEqual(proc.stdout, "")
        self.assertTrue(proc.stderr.startswith("reinforced:"), proc.stderr)

    def test_invalid_geometry_outside_and_malformed_input(self):
        good = run_raw_text(BAR_VALID_TEXT)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(good.stderr, "")
        replacements = [
            ("steel", "steel 210e9 500e6 -1\n"),
            ("steel", "steel nan 500e6 2e9\n"),
            ("triangle", "triangle 0 0 1 0 2 0\n"),
            ("triangle", "triangle 0 0 0 0 0 1\n"),
            ("triangle", "triangle 0 0 1 0 0 nan\n"),
            ("triangle", "triangle 0 0 1 0 0 inf\n"),
            ("triangle", "triangle 0 0 1\n"),
            ("bar", "bar 0 0.2 0.2 0.8 0.2\n"),
            ("bar", "bar 0.0005 0.2 0.2 0.2 0.2\n"),
            ("bar", "bar 0.0005 0.2 0.2 1.2 0.2\n"),
            ("bar", "bar 0.0005 -0.1 0.2 0.8 0.2\n"),
            ("bar", "bar 0.0005 0.2 nan 0.8 0.2\n"),
            ("bar", "bar 0.0005 0.2 0.2\n"),
            ("displacement", "displacement 0 0 nan 0 0 0\n"),
            ("displacement", "displacement 0 0 inf 0 0 0\n"),
            ("displacement", "displacement 0 0 1e-4 0 0\n"),
        ]
        base = {
            "steel": "steel 210e9 500e6 2e9\n",
            "triangle": "triangle 0 0 1 0 0 1\n",
            "bar": "bar 0.0005 0.2 0.2 0.8 0.2\n",
            "displacement": "displacement 0 0 1e-4 0 0 0\n",
        }
        for key, replacement in replacements:
            parts = dict(base)
            parts[key] = replacement
            self.assert_rejected("".join(parts[k] for k in
                                         ("steel", "triangle", "bar", "displacement")))
        self.assert_rejected(BAR_VALID_TEXT + "triangle 0 0 1 0 0 1\n")
        self.assert_rejected(BAR_VALID_TEXT + "bar 0.0005 0.2 0.2 0.8 0.2\n")
        self.assert_rejected(BAR_VALID_TEXT + "strain 1e-4\n")
        self.assert_rejected(
            "concrete 30e9 1e-4 0.8 12000\n" + BAR_VALID_TEXT,
        )
        self.assert_rejected(BAR_VALID_TEXT.replace("steel ", ""))
        self.assert_rejected(BAR_VALID_TEXT.replace("triangle ", ""))
        self.assert_rejected(BAR_VALID_TEXT.replace("bar ", ""))
        self.assert_rejected("steel 210e9 500e6 2e9\ntriangle 0 0 1 0 0 1\nbar 0.0005 0.2 0.2 0.8 0.2\n")
        self.assert_rejected(BAR_VALID_TEXT + "unknown 1\n")
        # Finite but overflowing displacement is a computation failure (1).
        self.assert_rejected(
            "steel 210e9 500e6 2e9\ntriangle 0 0 1 0 0 1\n"
            "bar 0.0005 0.2 0.2 0.8 0.2\n"
            "displacement 0 0 1e308 0 0 0\n",
            code=1,
        )

    def test_python_bar_validation_and_formatting(self):
        steel = pilot.Steel(210e9, 500e6, 2e9)
        triangle = pilot.Triangle(0, 0, 1, 0, 0, 1)
        rebar = pilot.Rebar(0.0005, 0.2, 0.2, 0.8, 0.2)
        with self.assertRaises(ValueError):
            pilot.Triangle(0, 0, 1, 0, 2, 0)
        with self.assertRaises(ValueError):
            pilot.Triangle(0, 0, float("nan"), 0, 0, 1)
        with self.assertRaises(ValueError):
            pilot.Rebar(0.0, 0.2, 0.2, 0.8, 0.2)
        with self.assertRaises(ValueError):
            pilot.Rebar(0.0005, 0.2, 0.2, float("inf"), 0.2)
        outside = pilot.Rebar(0.0005, 0.2, 0.2, 1.2, 0.2)
        with self.assertRaises(ValueError):
            pilot.format_bar_model(steel, triangle, outside,
                                   [(0, 0, 1e-4, 0, 0, 0)])
        with self.assertRaises(ValueError):
            pilot.format_bar_model(steel, triangle, rebar, [])
        with self.assertRaises(ValueError):
            pilot.format_bar_model(steel, triangle, rebar,
                                   [(0, 0, 1e-4, 0, 0)])
        with self.assertRaises(ValueError):
            pilot.solve_bar(steel, triangle, rebar,
                            [(float("nan"), 0, 0, 0, 0, 0)],
                            binary=BINARY)
        text = pilot.format_bar_model(steel, triangle, rebar,
                                      [(0, 0, 1e-4, 0, 0, 0)])
        self.assertIn("\ntriangle ", text)
        self.assertIn("\nbar ", text)
        self.assertIn("\ndisplacement ", text)
        self.assertNotIn("concrete", text)

    def _bar_stdout(self, steel, triangle, rebar, steps):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "bar.txt"
            model.write_text(pilot.format_bar_model(steel, triangle,
                                                    rebar, steps))
            return subprocess.run(
                [str(BINARY), str(model)], capture_output=True, text=True,
                timeout=30, check=True,
            ).stdout

    def test_pilot_bar_rejects_tampered_output(self):
        steel = pilot.Steel(210e9, 500e6, 2e9)
        triangle = pilot.Triangle(0, 0, 1, 0, 0, 1)
        rebar = pilot.Rebar(0.0005, 0.2, 0.2, 0.8, 0.2)
        steps = ((0, 0, 1e-4, 0, 0, 0),)
        stdout = self._bar_stdout(steel, triangle, rebar, steps)
        lines = stdout.splitlines()
        good = pilot._parse_bar_output(stdout, steel, triangle, rebar, steps)
        self.assertEqual(len(good), 1)
        first = next(i for i, line in enumerate(lines)
                     if line.startswith("step 1 "))
        fields = lines[first].split()
        b, _, length, _, _ = bar_b_ref(triangle, rebar)
        # Tamper an axial force, a tangent entry, a strain and an index.
        for mutate in (
            lambda f: f.__setitem__(17, str(float(f[17]) + 1.0)),
            lambda f: f.__setitem__(24, str(float(f[24]) + 1.0e6)),
            lambda f: f.__setitem__(8, str(float(f[8]) + 1e-6)),
            lambda f: f.__setitem__(1, "2"),
            lambda f: f.__setitem__(16, "bogus"),
            lambda f: f.__setitem__(16, "plastic"),
            lambda f: f.__setitem__(11, "0.001"),
            lambda f: f.pop(),
        ):
            tampered = list(lines)
            fields = lines[first].split()
            mutate(fields)
            tampered[first] = " ".join(fields)
            with self.assertRaises(pilot.PilotError):
                pilot._parse_bar_output("\n".join(tampered) + "\n",
                                        steel, triangle, rebar, steps)
        # Coherent sigma x 1.5 propagation with unchanged strain/eps_p.
        tampered = list(lines)
        fields = lines[first].split()
        stress = float(fields[9]) * 1.5
        axial = rebar.As * stress
        fields[9] = repr(stress)
        fields[15] = repr(0.5 * stress * stress / steel.Es)
        fields[17] = repr(axial)
        for i in range(6):
            fields[18 + i] = repr(axial * length * b[i])
        tampered[first] = " ".join(fields)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_bar_output("\n".join(tampered) + "\n",
                                    steel, triangle, rebar, steps)
        # False steel, triangle or bar headers are rejected.
        for header_index, replacement in (
            (1, "# steel Es_Pa 1 fy_Pa 2 H_Pa 3"),
            (2, "# triangle x1_m 9 y1_m 0 x2_m 1 y2_m 0 x3_m 0 y3_m 1"),
            (3, "# bar As_m2 9 length_m 1 area_m2 1 b 0 0 0 0 0 0"),
        ):
            tampered = list(lines)
            tampered[header_index] = replacement
            with self.assertRaises(pilot.PilotError):
                pilot._parse_bar_output("\n".join(tampered) + "\n",
                                        steel, triangle, rebar, steps)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_bar_output("garbage\n", steel, triangle, rebar, steps)

        # A doubled K22 must fail even on a 100 km triangle where the
        # physical tangent is tiny, preventing absolute-scale tolerance gaps.
        big_triangle = pilot.Triangle(0, 0, 1e5, 0, 0, 1e5)
        big_rebar = pilot.Rebar(0.0005, 2e4, 2e4, 8e4, 2e4)
        big_steps = ((0, 0, 10, 0, 0, 0),)
        big_out = self._bar_stdout(steel, big_triangle, big_rebar, big_steps)
        big_lines = big_out.splitlines()
        self.assertEqual(len(pilot._parse_bar_output(
            big_out, steel, big_triangle, big_rebar, big_steps)), 1)
        big_first = next(i for i, line in enumerate(big_lines)
                         if line.startswith("step 1 "))
        fields = big_lines[big_first].split()
        fields[24 + 14] = repr(float(fields[24 + 14]) * 2.0)
        big_lines[big_first] = " ".join(fields)
        with self.assertRaises(pilot.PilotError):
            pilot._parse_bar_output("\n".join(big_lines) + "\n", steel,
                                    big_triangle, big_rebar, big_steps)


if __name__ == "__main__":
    unittest.main()
