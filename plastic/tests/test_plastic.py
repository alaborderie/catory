"""Black-box tests of the built plastic binary, Python standard library only.

The reference values are closed-form uniaxial elastoplasticity with linear
isotropic hardening, recomputed here independently from the constitutive
equations. Nothing is imported from the Blood package.
"""

import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("PLASTIC_BINARY", ROOT / "build" / "plastic"))

FIELDS = (
    "index", "eps", "deps", "sigma", "eps_p", "alpha",
    "yield", "tangent", "ddiss", "dissipation", "energy", "regime",
)


def run(text, *args):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "history.txt"
        path.write_text(text)
        return subprocess.run(
            [str(BINARY), *args, str(path)],
            capture_output=True, text=True, timeout=120,
        )


def history(material, strains):
    e, sy, h = material
    lines = [f"material {e!r} {sy!r} {h!r}"]
    lines += [f"strain {eps!r}" for eps in strains]
    return "\n".join(lines) + "\n"


def parse(output):
    records = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        assert len(fields) == 13, fields
        assert fields[0] == "step", fields
        record = {"index": int(fields[1]), "regime": fields[12]}
        for name, text in zip(FIELDS[1:11], fields[2:12]):
            value = float(text)
            assert math.isfinite(value), (name, text)
            record[name] = value
        records.append(record)
    for number, record in enumerate(records, 1):
        assert record["index"] == number
    return records


def solve(material, strains):
    result = run(history(material, strains))
    if result.returncode != 0:
        raise AssertionError(f"exit {result.returncode}: {result.stderr!r}")
    return parse(result.stdout)


def oracle(material, strains):
    """Closed-form uniaxial return mapping written from the constitutive laws."""
    e, sy, h = material
    eps_prev = 0.0
    eps_p = 0.0
    alpha = 0.0
    dissipation = 0.0
    out = []
    for eps in strains:
        deps = eps - eps_prev
        eps_prev = eps
        trial = e * (eps - eps_p)
        yield_old = sy + h * alpha
        if abs(trial) <= yield_old:
            sigma = trial
            yield_new = yield_old
            tangent = e
            ddiss = 0.0
            plastic = False
        else:
            dgamma = (abs(trial) - yield_old) / (e + h)
            sign = 1.0 if trial > 0.0 else -1.0
            eps_p = eps_p + sign * dgamma
            alpha = alpha + dgamma
            yield_new = sy + h * alpha
            sigma = sign * yield_new
            tangent = e * h / (e + h) if h > 0.0 else 0.0
            ddiss = sy * dgamma
            dissipation = dissipation + ddiss
            plastic = True
        energy = sigma * sigma / (2.0 * e) + 0.5 * h * alpha * alpha
        out.append({
            "eps": eps, "deps": deps, "sigma": sigma, "eps_p": eps_p,
            "alpha": alpha, "yield": yield_new, "tangent": tangent,
            "ddiss": ddiss, "dissipation": dissipation, "energy": energy,
            "regime": "plastic" if plastic else "elastic",
        })
    return out


def close(got, want, rel=1e-12, absolute=0.0):
    return abs(got - want) <= rel * max(abs(got), abs(want)) + absolute


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-12, absolute=0.0, label=""):
        self.assertTrue(
            close(got, want, rel, absolute),
            f"{label}: got {got!r}, want {want!r}",
        )

    def assertHistoryMatchesOracle(self, material, strains, rel=1e-12):
        got = solve(material, strains)
        want = oracle(material, strains)
        self.assertEqual(len(got), len(want))
        for i, (g, w) in enumerate(zip(got, want), 1):
            self.assertEqual(g["regime"], w["regime"], f"step {i} regime")
            for name in FIELDS[1:11]:
                scale = max(abs(w[name]) for _ in (0,))
                self.assertClose(
                    g[name], w[name], rel,
                    absolute=1e-300 if scale == 0.0 else 0.0,
                    label=f"step {i} {name}",
                )


class TestElasticity(Base):
    def test_below_yield_is_linear_elastic(self):
        material = (210e9, 250e6, 2e9)
        got = solve(material, [0.0005, 0.001, 0.0, -0.0005])
        for step, eps in zip(got, [0.0005, 0.001, 0.0, -0.0005]):
            self.assertEqual(step["regime"], "elastic")
            self.assertClose(step["sigma"], 210e9 * eps, label="stress")
            self.assertClose(step["tangent"], 210e9, label="tangent")
            self.assertEqual(step["eps_p"], 0.0)
            self.assertEqual(step["alpha"], 0.0)
            self.assertEqual(step["ddiss"], 0.0)
            self.assertEqual(step["dissipation"], 0.0)
            self.assertClose(step["energy"], (210e9 * eps) ** 2 / (2.0 * 210e9), label="energy")

    def test_zero_strain_is_accepted(self):
        got = solve((200.0, 100.0, 20.0), [0.0, 0.0])
        self.assertEqual(len(got), 2)
        for step in got:
            self.assertEqual(step["sigma"], 0.0)
            self.assertEqual(step["energy"], 0.0)
            self.assertEqual(step["tangent"], 200.0)

    def test_total_target_preserves_tiny_strain_after_larger_step(self):
        material = (210e9, 250e6, 2e9)
        first, second = solve(material, [0.001, 1e-20])
        self.assertEqual(first["regime"], "elastic")
        self.assertEqual(second["regime"], "elastic")
        self.assertEqual(second["eps"], 1e-20)
        self.assertClose(second["sigma"], 2.1e-9, rel=1e-12, label="tiny total strain stress")
        self.assertClose(
            second["energy"], 2.1e-9 * 2.1e-9 / (2.0 * 210e9), rel=1e-12,
            label="tiny total strain energy",
        )


class TestThresholdAndPlasticFlow(Base):
    def test_exact_yield_threshold_stays_elastic(self):
        # E = 200 and sy = 100 make the yield strain exactly 0.5 in binary.
        material = (200.0, 100.0, 20.0)
        got = solve(material, [0.5, -0.5])
        self.assertEqual([s["regime"] for s in got], ["elastic", "elastic"])
        self.assertEqual(got[0]["sigma"], 100.0)
        self.assertEqual(got[1]["sigma"], -100.0)
        self.assertEqual(got[0]["alpha"], 0.0)
        self.assertEqual(got[1]["alpha"], 0.0)
        self.assertEqual(got[0]["tangent"], 200.0)
        self.assertEqual(got[1]["tangent"], 200.0)

    def test_just_below_and_above_yield(self):
        material = (200.0, 100.0, 20.0)
        delta = 1e-9
        got = solve(material, [0.5 - delta, 0.5 + delta])
        below, above = got
        self.assertEqual(below["regime"], "elastic")
        self.assertClose(below["sigma"], 100.0 - 200.0 * delta, rel=1e-12)
        self.assertEqual(above["regime"], "plastic")
        alpha = (200.0 * (0.5 + delta) - 100.0) / (200.0 + 20.0)
        eps_p = alpha
        sigma = 100.0 + 20.0 * alpha
        self.assertClose(above["alpha"], alpha, label="alpha")
        self.assertClose(above["eps_p"], eps_p, label="eps_p")
        self.assertClose(above["sigma"], sigma, label="sigma")
        self.assertClose(above["yield"], sigma, label="yield")
        self.assertClose(above["tangent"], 200.0 * 20.0 / 220.0, label="tangent")
        self.assertClose(above["ddiss"], 100.0 * alpha, label="ddiss")
        self.assertClose(above["dissipation"], 100.0 * alpha, label="dissipation")
        self.assertClose(
            above["energy"],
            sigma * sigma / (2.0 * 200.0) + 0.5 * 20.0 * alpha * alpha,
            label="energy",
        )

    def test_compression_yield_has_negative_sign(self):
        material = (200.0, 100.0, 20.0)
        got = solve(material, [-0.6])
        step = got[0]
        alpha = (200.0 * 0.6 - 100.0) / 220.0
        self.assertEqual(step["regime"], "plastic")
        self.assertClose(step["sigma"], -(100.0 + 20.0 * alpha), label="sigma")
        self.assertClose(step["eps_p"], -alpha, label="eps_p")
        self.assertClose(step["alpha"], alpha, label="alpha")
        self.assertClose(step["tangent"], 200.0 * 20.0 / 220.0, label="tangent")
        self.assertClose(step["energy"], step["sigma"] ** 2 / 400.0 + 10.0 * alpha ** 2, label="energy")

    def test_elastic_plastic_history_matches_oracle(self):
        material = (210e9, 250e6, 2e9)
        strains = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.0025, 0.001, 0.0, -0.001, -0.002, -0.0025]
        self.assertHistoryMatchesOracle(material, strains)

    def test_repeated_plateau_steps_are_elastic_without_evolution(self):
        material = (210e9, 250e6, 2e9)
        for target in (0.00317, 0.00121):
            with self.subTest(target=target):
                first, second = solve(material, [target, target])
                self.assertEqual(first["regime"], "plastic")
                self.assertEqual(second["regime"], "elastic")
                self.assertEqual(second["deps"], 0.0)
                self.assertEqual(second["ddiss"], 0.0)
                for name in ("sigma", "eps_p", "alpha", "yield", "dissipation", "energy"):
                    self.assertEqual(second[name], first[name], name)
                self.assertEqual(second["tangent"], 210e9)

    def test_inverse_yield_seven_step_history_matches_coarse_cycle(self):
        material = (200e9, 200e6, 20e9)
        exact = solve(material, [0.0, 0.001, 0.0032, 0.002, 0.0008, -0.0014, 0.0])
        coarse = solve(material, [0.0, 0.0032, -0.0014, 0.0])
        self.assertEqual(
            [s["regime"] for s in exact],
            ["elastic", "elastic", "plastic", "elastic", "elastic", "plastic", "elastic"],
        )
        self.assertEqual(exact[4]["ddiss"], 0.0)
        for name in ("eps_p", "alpha", "yield", "dissipation"):
            self.assertEqual(exact[4][name], exact[3][name], name)
        for name in ("eps", "sigma", "eps_p", "alpha", "yield", "tangent", "dissipation", "energy"):
            self.assertClose(exact[-1][name], coarse[-1][name], rel=1e-12, label=name)
        self.assertEqual(exact[-1]["regime"], "elastic")
        self.assertEqual(coarse[-1]["regime"], "elastic")
        self.assertClose(exact[-1]["dissipation"], 800000.0, rel=1e-12, label="final dissipation")
        self.assertClose(exact[-1]["energy"], 160000.0, rel=1e-12, label="final energy")

    def test_repeated_cycle_rounding_plateau_keeps_state_and_elastic_tangent(self):
        material = (210e9, 500e6, 2e9)
        strains = [0.0111, -0.026] * 3 + [0.0, 0.0]
        got = solve(material, strains)
        self.assertEqual([s["regime"] for s in got], ["plastic"] * 7 + ["elastic"])
        first_zero, repeated = got[6], got[7]
        self.assertEqual(repeated["deps"], 0.0)
        self.assertEqual(repeated["ddiss"], 0.0)
        for name in ("eps_p", "alpha", "yield", "dissipation", "energy"):
            self.assertEqual(repeated[name], first_zero[name], name)
        # The rounding plateau projects the trial stress on the current yield
        # surface without plastic evolution, so the tangent is elastic.
        self.assertEqual(repeated["sigma"], first_zero["yield"])
        self.assertEqual(repeated["tangent"], 210e9)

    def test_plastic_flow_resumes_at_relative_overshoot_1e_9(self):
        material = (210e9, 500e6, 2e9)
        ey = material[1] / material[0]
        got = solve(material, [ey * (1.0 + 1e-9)])[0]
        reference = oracle(material, [ey * (1.0 + 1e-9)])[0]
        self.assertEqual(got["regime"], "plastic")
        self.assertGreater(got["alpha"], 0.0)
        self.assertGreater(got["ddiss"], 0.0)
        self.assertClose(got["alpha"], reference["alpha"], rel=1e-9, label="alpha")
        self.assertClose(got["sigma"], reference["sigma"], rel=1e-9, label="sigma")
        self.assertClose(
            got["tangent"], 210e9 * 2e9 / (210e9 + 2e9), rel=1e-12, label="tangent",
        )

    def test_plastic_flow_resumes_after_rounding_plateau(self):
        material = (210e9, 500e6, 2e9)
        strains = [0.0111, -0.026] * 3 + [0.0, 0.0, 1e-9]
        got = solve(material, strains)
        plateau, resumed = got[7], got[8]
        self.assertEqual(plateau["regime"], "elastic")
        self.assertEqual(resumed["regime"], "plastic")
        self.assertGreater(resumed["alpha"], plateau["alpha"])
        self.assertGreater(resumed["ddiss"], 0.0)
        self.assertGreater(resumed["eps_p"], plateau["eps_p"])
        self.assertAlmostEqual(
            resumed["alpha"] - plateau["alpha"],
            resumed["eps_p"] - plateau["eps_p"],
            delta=1e-15,
        )
        self.assertClose(
            resumed["tangent"], 210e9 * 2e9 / (210e9 + 2e9), rel=1e-12, label="tangent",
        )

    def test_small_overshoots_above_roundoff_stay_plastic(self):
        material = (200.0, 100.0, 20.0)
        for delta in (1e-13, 1e-12, 1e-10):
            with self.subTest(delta=delta):
                eps = 0.5 + delta
                step = solve(material, [eps])[0]
                self.assertEqual(step["regime"], "plastic")
                expected_alpha = (200.0 * eps - 100.0) / 220.0
                self.assertGreater(step["alpha"], 0.0)
                self.assertGreater(step["ddiss"], 0.0)
                self.assertClose(step["alpha"], expected_alpha, rel=1e-9, label="alpha")
                self.assertClose(step["eps_p"], step["alpha"], rel=1e-9, label="eps_p")
                self.assertClose(step["ddiss"], 100.0 * step["alpha"], rel=1e-9, label="ddiss")
                self.assertGreater(step["sigma"], 100.0)

    def test_large_strain_plateau_and_small_overshoot_use_strain_scaled_roundoff(self):
        material = (200.0, 100.0, 0.0)
        base = 12345.6789
        plateau = solve(material, [base, base])
        self.assertEqual(plateau[0]["regime"], "plastic")
        self.assertEqual(plateau[1]["regime"], "elastic")
        self.assertEqual(plateau[1]["ddiss"], 0.0)
        self.assertEqual(plateau[1]["alpha"], plateau[0]["alpha"])
        self.assertEqual(plateau[1]["sigma"], plateau[0]["sigma"])
        delta = 1e-8
        step = solve(material, [base, base + delta])[1]
        self.assertEqual(step["regime"], "plastic")
        self.assertGreater(step["alpha"], plateau[0]["alpha"])
        self.assertClose(
            step["alpha"] - plateau[0]["alpha"], delta, absolute=1e-11,
            label="large-strain plastic increment",
        )


class TestUnloadingAndReversal(Base):
    def test_unloading_is_elastic_and_freezes_plastic_state(self):
        material = (210e9, 250e6, 2e9)
        loaded = solve(material, [0.002])[0]
        self.assertEqual(loaded["regime"], "plastic")
        # Unload by 0.0005, still far from reverse yield.
        unloaded = solve(material, [0.002, 0.0015])[1]
        self.assertEqual(unloaded["regime"], "elastic")
        self.assertClose(unloaded["sigma"], loaded["sigma"] - 210e9 * 0.0005, label="unloaded stress")
        self.assertLess(abs(unloaded["sigma"]), loaded["yield"])
        for name in ("eps_p", "alpha", "yield", "dissipation"):
            self.assertEqual(unloaded[name], loaded[name], name)
        self.assertEqual(unloaded["ddiss"], 0.0)
        self.assertEqual(unloaded["tangent"], 210e9)
        self.assertClose(
            unloaded["energy"],
            unloaded["sigma"] ** 2 / (2.0 * 210e9) + 0.5 * 2e9 * unloaded["alpha"] ** 2,
            label="energy",
        )

    def test_reversal_reaches_opposite_yield(self):
        material = (210e9, 250e6, 2e9)
        strains = [0.002, -0.002, -0.004, -0.0035]
        got = solve(material, strains)
        reference = oracle(material, strains)
        self.assertEqual([s["regime"] for s in got], ["plastic", "plastic", "plastic", "elastic"])
        for i, (g, w) in enumerate(zip(got, reference), 1):
            self.assertEqual(g["regime"], w["regime"], f"step {i}")
            for name in FIELDS[1:11]:
                self.assertClose(g[name], w[name], label=f"step {i} {name}")
        # After reversal plastic strain is negative and accumulated strain keeps growing.
        self.assertLess(got[2]["eps_p"], 0.0)
        self.assertGreater(got[2]["alpha"], got[1]["alpha"])
        self.assertGreater(got[2]["dissipation"], got[1]["dissipation"])
        # Final unloading leaves the plastic state frozen.
        self.assertEqual(got[3]["eps_p"], got[2]["eps_p"])
        self.assertEqual(got[3]["alpha"], got[2]["alpha"])
        self.assertClose(got[3]["sigma"], got[2]["sigma"] + 210e9 * 0.0005, label="unloading stress")

    def test_cyclic_history_matches_oracle(self):
        material = (210e9, 250e6, 2e9)
        strains = []
        for amplitude in (0.001, 0.0025, 0.004, 0.003, 0.001):
            strains.extend([amplitude, -amplitude, 0.0])
        self.assertHistoryMatchesOracle(material, strains)

    def test_plastic_work_and_energy_identity(self):
        material = (210e9, 250e6, 2e9)
        got = solve(material, [0.002, 0.003, -0.001, -0.003, 0.002])
        for step in got:
            self.assertClose(step["dissipation"], 250e6 * step["alpha"], label="dissipation")
            stored = step["sigma"] ** 2 / (2.0 * 210e9) + 0.5 * 2e9 * step["alpha"] ** 2
            self.assertClose(step["energy"], stored, label="stored energy")
            plastic_work = 250e6 * step["alpha"] + 0.5 * 2e9 * step["alpha"] ** 2
            self.assertClose(
                plastic_work, step["energy"] - step["sigma"] ** 2 / (2.0 * 210e9) + step["dissipation"],
                label="plastic work split",
            )


class TestZeroHardening(Base):
    def test_perfect_plasticity_stress_plateaus(self):
        material = (200.0, 100.0, 0.0)
        got = solve(material, [0.6, 1.0, 0.5, -0.6, -1.0])
        self.assertEqual([s["regime"] for s in got], ["plastic", "plastic", "elastic", "plastic", "plastic"])
        self.assertEqual(got[0]["sigma"], 100.0)
        self.assertEqual(got[1]["sigma"], 100.0)
        self.assertEqual(got[0]["tangent"], 0.0)
        self.assertEqual(got[1]["tangent"], 0.0)
        self.assertClose(got[0]["alpha"], (0.6 - 0.5), label="alpha 0.6")
        self.assertClose(got[1]["alpha"], (1.0 - 0.5), label="alpha 1.0")
        # Unloading from 1.0 to 0.5 is elastic with slope E.
        self.assertClose(got[2]["sigma"], 100.0 - 200.0 * 0.5, label="unload stress")
        self.assertEqual(got[2]["tangent"], 200.0)
        self.assertEqual(got[2]["alpha"], got[1]["alpha"])
        # Reversal reaches -yield and then stays at -yield.
        self.assertEqual(got[3]["sigma"], -100.0)
        self.assertEqual(got[4]["sigma"], -100.0)
        self.assertEqual(got[3]["tangent"], 0.0)
        self.assertEqual(got[4]["tangent"], 0.0)
        for step in got:
            self.assertClose(step["energy"], step["sigma"] ** 2 / 400.0, label="no hardening energy")
            self.assertClose(step["dissipation"], 100.0 * step["alpha"], label="dissipation")

    def test_zero_hardening_subdivision_and_cycle_match_oracle(self):
        material = (210e9, 250e6, 0.0)
        strains = [0.002, 0.004, 0.001, -0.003, -0.005, 0.002]
        self.assertHistoryMatchesOracle(material, strains)


class TestSubdivision(Base):
    def test_monotonic_step_subdivision_gives_same_final_state(self):
        material = (210e9, 250e6, 2e9)
        for final in (0.004, -0.004):
            coarse = solve(material, [final])[0]
            for parts in (2, 7, 50):
                fine = solve(material, [final * i / parts for i in range(1, parts + 1)])[-1]
                # Last state fields must agree, including the recorded strain.
                for name in ("eps", "sigma", "eps_p", "alpha", "yield", "tangent", "dissipation", "energy"):
                    self.assertClose(fine[name], coarse[name], rel=1e-11, label=f"{final} parts={parts} {name}")

    def test_subdividing_elastic_and_plastic_branch_preserves_history(self):
        material = (200.0, 100.0, 20.0)
        # Total target above yield: one step versus small substeps crossing yield.
        final = 0.8
        coarse = solve(material, [final])[0]
        fine_strains = [final * i / 100 for i in range(1, 101)]
        fine = solve(material, fine_strains)
        self.assertEqual(fine[61]["regime"], "elastic")
        self.assertEqual(fine[62]["regime"], "plastic")
        for name in ("eps", "sigma", "eps_p", "alpha", "yield", "tangent", "dissipation", "energy"):
            self.assertClose(fine[-1][name], coarse[name], rel=1e-10, label=name)
        # Cumulative dissipation equals the sum of the reported step dissipations.
        total = sum(step["ddiss"] for step in fine)
        self.assertClose(total, fine[-1]["dissipation"], rel=1e-11, label="sum of ddiss")


class TestConsistentTangent(Base):
    def _stress_after(self, material, prefix, strain):
        return solve(material, list(prefix) + [strain])[-1]

    def finite_difference(self, material, prefix, strain, h, reported_tangent):
        plus = self._stress_after(material, prefix, strain + h)["sigma"]
        minus = self._stress_after(material, prefix, strain - h)["sigma"]
        return (plus - minus) / (2.0 * h), reported_tangent

    def test_elastic_tangent_matches_finite_difference(self):
        material = (210e9, 250e6, 2e9)
        prefix = [0.0002]
        strain = 0.0006
        step = self._stress_after(material, prefix, strain)
        self.assertEqual(step["regime"], "elastic")
        h = 1e-8 * abs(strain - prefix[-1])
        numeric, tangent = self.finite_difference(material, prefix, strain, h, step["tangent"])
        self.assertClose(numeric, tangent, rel=1e-6, label="elastic tangent")
        self.assertEqual(tangent, 210e9)

    def test_plastic_tangent_matches_finite_difference_both_signs(self):
        material = (210e9, 250e6, 2e9)
        expected = 210e9 * 2e9 / (210e9 + 2e9)
        for prefix, increment in (([0.003], 0.0005), ([-0.003], -0.0005)):
            strain = prefix[-1] + increment
            step = self._stress_after(material, prefix, strain)
            self.assertEqual(step["regime"], "plastic")
            self.assertClose(step["tangent"], expected, rel=1e-12, label="reported tangent")
            h = 1e-7 * abs(increment)
            numeric, tangent = self.finite_difference(material, prefix, strain, h, step["tangent"])
            # Avoid crossing the opposite branch at the perturbation endpoints.
            self.assertClose(numeric, tangent, rel=1e-5, label="numeric tangent")

    def test_zero_hardening_tangent_is_zero_by_finite_difference(self):
        material = (200.0, 100.0, 0.0)
        prefix = [0.7]
        strain = 0.8
        step = self._stress_after(material, prefix, strain)
        self.assertEqual(step["regime"], "plastic")
        self.assertEqual(step["tangent"], 0.0)
        h = 1e-7
        numeric, tangent = self.finite_difference(material, prefix, strain, h, step["tangent"])
        self.assertClose(numeric, 0.0, absolute=1e-8, label="zero tangent")
        self.assertEqual(tangent, 0.0)


class TestInvalidInput(Base):
    def assertRejected(self, text, code=2):
        result = run(text)
        self.assertEqual(result.returncode, code, f"stdout={result.stdout!r} stderr={result.stderr!r}")
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("plastic:"), result.stderr)
        return result

    def test_invalid_inputs_are_rejected(self):
        cases = {
            "empty": "",
            "comments only": "# nothing\n\n",
            "missing material": "strain 0.001\n",
            "missing strain": "material 200 100 20\n",
            "duplicate material": "material 200 100 20\nmaterial 200 100 20\nstrain 0.001\n",
            "zero E": "material 0 100 20\nstrain 0.001\n",
            "negative E": "material -200 100 20\nstrain 0.001\n",
            "zero yield": "material 200 0 20\nstrain 0.001\n",
            "negative yield": "material 200 -100 20\nstrain 0.001\n",
            "negative hardening": "material 200 100 -20\nstrain 0.001\n",
            "unknown keyword": "material 200 100 20\nstrain 0.001\nload 1\n",
            "short material": "material 200 100\nstrain 0.001\n",
            "long material": "material 200 100 20 1\nstrain 0.001\n",
            "short strain": "material 200 100 20\nstrain\n",
            "long strain": "material 200 100 20\nstrain 0.001 2\n",
            "bad number": "material 200 100 20\nstrain abc\n",
            "nan material": "material nan 100 20\nstrain 0.001\n",
            "inf material": "material inf 100 20\nstrain 0.001\n",
            "nan strain": "material 200 100 20\nstrain nan\n",
            "inf strain": "material 200 100 20\nstrain inf\n",
            "negative inf strain": "material 200 100 20\nstrain -inf\n",
            "overflow number": "material 1e309 100 20\nstrain 0.001\n",
            "underflow strain": "material 200 100 20\nstrain 1e-400\n",
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertRejected(text)

    def test_comments_tabs_and_crlf_are_accepted(self):
        text = "material\t200\t100\t20 # steel-like\r\nstrain 0.25 # below yield\r\n"
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        records = parse(result.stdout)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["sigma"], 50.0)

    def test_usage_and_missing_file(self):
        result = subprocess.run([str(BINARY)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("usage", result.stderr)
        result = run("material 200 100 20\nstrain 0.1\n", "extra")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.txt"
            result = subprocess.run([str(BINARY), str(missing)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("cannot read", result.stderr)
            bad = Path(folder) / "bad.txt"
            bad.write_bytes(b"\xff\xfe")
            result = subprocess.run([str(BINARY), str(bad)], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("UTF-8", result.stderr)

    def test_non_finite_result_is_a_compute_failure_with_no_stdout(self):
        # Finite inputs whose elastic predictor overflows f64.
        result = run("material 1e308 1 0\nstrain 1e308\n")
        self.assertEqual(result.returncode, 1, f"stdout={result.stdout!r} stderr={result.stderr!r}")
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("plastic:"), result.stderr)

    def test_later_failure_keeps_stdout_empty(self):
        # First step is valid, a later increment overflows.
        result = run("material 1e308 1 0\nstrain 0.0\nstrain 1e308\n")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")


class TestExampleAndOutput(Base):
    def test_small_yield_repeated_strain(self):
        for sign in (-1, 1):
            steps = solve((2e11, 1, 0), [sign * .001, sign * .001])
            self.assertEqual([s["regime"] for s in steps], ["plastic", "elastic"])
            self.assertEqual(steps[0]["sigma"], sign)
            self.assertAlmostEqual(steps[1]["sigma"], sign, delta=1e-7)
            self.assertEqual(steps[1]["ddiss"], 0)
            self.assertEqual(steps[1]["alpha"], steps[0]["alpha"])

    def test_unresolvable_elastic_strain_is_rejected(self):
        result = run("material 2e11 1e-12 0\nstrain 0.001\n")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")


    def test_output_header_and_example(self):
        result = subprocess.run(
            [str(BINARY), str(ROOT / "examples" / "cycle.txt")],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        header = [line for line in result.stdout.splitlines() if line.startswith("#")]
        self.assertTrue(any("columns step eps_total deps sigma_Pa" in line for line in header))
        self.assertTrue(any("material E_Pa" in line for line in header))
        records = parse(result.stdout)
        self.assertEqual(len(records), 6)
        self.assertEqual(
            [r["regime"] for r in records],
            ["elastic", "plastic", "plastic", "elastic", "plastic", "elastic"],
        )
        for step in records:
            self.assertTrue(math.isfinite(step["sigma"]))
            self.assertGreaterEqual(step["alpha"], 0.0)
            self.assertGreaterEqual(step["dissipation"], 0.0)
            self.assertGreaterEqual(step["ddiss"], 0.0)
            self.assertGreaterEqual(step["energy"], 0.0)


if __name__ == "__main__":
    unittest.main()
