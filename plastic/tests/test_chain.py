"""Black-box tests of the `plastic chain` 1D nonlinear bar solver.

The binary under test is `build/plastic chain MODEL_FILE`. Reference values are
independent closed-form solutions of the two-element elastoplastic bar
and of an elastic heterogeneous series bar. Python standard library only.
"""

import math
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("PLASTIC_BINARY", ROOT / "build" / "plastic"))

E = 200e9
AREA = 1e-4
HARD = 20e9
MATERIALS = [
    ("left", E, 200e6, HARD),
    ("right", E, 400e6, HARD),
]
ELEMENTS = [(1.0, AREA, "left"), (1.0, AREA, "right")]

# Two-element reference in mm, kN and J.
D_MM = [0.0, 2.0, 4.4, 2.0, -0.4, -2.8, 0.0]
U_MID_MM = [0.0, 1.0, 3.2, 2.0, 0.8, -1.4, 0.0]
FORCE_KN = [0.0, 20.0, 24.0, 0.0, -24.0, -28.0, 0.0]
ENERGY_J = [0.0, 20.0, 32.8, 4.0, 32.8, 55.2, 16.0]
DISSIPATION_J = [0.0, 0.0, 40.0, 40.0, 40.0, 80.0, 80.0]
STEP_DISSIPATION_J = [0.0, 0.0, 40.0, 0.0, 0.0, 40.0, 0.0]
TANGENT_N_M = [
    1e7, 1e7, 5e6 / 3.0, 1e7, 1e7, 5e6 / 3.0, 1e7,
]
EPS_P_LEFT = [0.0, 0.0, 0.002, 0.002, 0.002, 0.0, 0.0]
ALPHA_LEFT = [0.0, 0.0, 0.002, 0.002, 0.002, 0.004, 0.004]
REGIME_LEFT = [
    "elastic", "elastic", "plastic", "elastic", "elastic", "plastic", "elastic",
]


def build_input(materials, elements, displacements):
    lines = []
    for name, young, yield_stress, hardening in materials:
        lines.append(
            f"material {name} {young!r} {yield_stress!r} {hardening!r}"
        )
    for length, area, material in elements:
        lines.append(f"element {length!r} {area!r} {material}")
    for displacement in displacements:
        lines.append(f"displacement {displacement!r}")
    return "\n".join(lines) + "\n"


def run_raw(args, timeout=120):
    return subprocess.run(
        [str(BINARY), "chain", *args],
        capture_output=True, text=True, timeout=timeout,
    )


def run_chain(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chain.txt"
        path.write_text(text)
        result = run_raw([str(path)])
        if result.returncode != 0:
            raise AssertionError(
                f"exit {result.returncode}: {result.stderr!r}"
            )
        return parse(result.stdout)


def parse(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if fields[0] == "step":
            assert len(fields) == 12, fields
            record = {
                "index": int(fields[1]),
                "displacement": float(fields[2]),
                "iterations": int(fields[3]),
                "residual": float(fields[4]),
                "force": float(fields[5]),
                "reaction_left": float(fields[6]),
                "tangent_stiffness": float(fields[7]),
                "stored_energy": float(fields[8]),
                "step_dissipation": float(fields[9]),
                "cumulative_dissipation": float(fields[10]),
                "trapezoid_work": float(fields[11]),
                "nodes": [],
                "elements": [],
            }
            for key in (
                "displacement", "residual", "force", "reaction_left",
                "tangent_stiffness", "stored_energy", "step_dissipation",
                "cumulative_dissipation", "trapezoid_work",
            ):
                assert math.isfinite(record[key]), (key, fields)
            steps.append(record)
        elif fields[0] == "node":
            assert len(fields) == 5, fields
            step = int(fields[1])
            node = int(fields[2])
            x = float(fields[3])
            u = float(fields[4])
            assert math.isfinite(x) and math.isfinite(u), fields
            steps[step - 1]["nodes"].append({"node": node, "x": x, "u": u})
        elif fields[0] == "element":
            assert len(fields) == 14, fields
            step = int(fields[1])
            element = int(fields[2])
            record = {
                "element": element,
                "strain": float(fields[3]),
                "stress": float(fields[4]),
                "eps_p": float(fields[5]),
                "alpha": float(fields[6]),
                "yield": float(fields[7]),
                "tangent": float(fields[8]),
                "stored_energy": float(fields[9]),
                "step_dissipation": float(fields[10]),
                "cumulative_dissipation": float(fields[11]),
                "force": float(fields[12]),
                "regime": fields[13],
            }
            for key in (
                "strain", "stress", "eps_p", "alpha", "yield", "tangent",
                "stored_energy", "step_dissipation",
                "cumulative_dissipation", "force",
            ):
                assert math.isfinite(record[key]), (key, fields)
            assert record["regime"] in ("elastic", "plastic"), fields
            steps[step - 1]["elements"].append(record)
        else:
            raise AssertionError(f"unknown record: {fields}")
    for number, step in enumerate(steps, 1):
        assert step["index"] == number, step
        assert [n["node"] for n in step["nodes"]] == list(
            range(len(step["nodes"]))
        ), (number, step["nodes"])
        assert [e["element"] for e in step["elements"]] == list(
            range(len(step["elements"]))
        ), (number, step["elements"])
    return steps


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-9, absolute=0.0, label=""):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(got), abs(want)) + absolute,
            f"{label}: got {got!r}, want {want!r}",
        )

    def assertEquilibrium(self, step, rel=1e-8):
        scale = max(abs(step["force"]), 1.0)
        self.assertLessEqual(step["residual"], rel * scale)
        self.assertClose(
            step["reaction_left"], -step["force"],
            rel=rel, absolute=1e-9 * scale, label="reaction equilibrium",
        )


class TestPrescribedHistory(Base):
    def test_heterogeneous_histories_by_force_bisection(self):
        # The common force determines plastic flow directly for H > 0.
        # Invert the sum of extensions without a tangent or nodal solve.
        rng = random.Random(123)
        for case in range(100):
            n = rng.randrange(2, 9)
            materials = [(f"m{i}", rng.uniform(70, 210) * 1e9,
                          rng.uniform(100, 400) * 1e6, rng.uniform(2, 40) * 1e9)
                         for i in range(n)]
            elements = [(rng.uniform(.4, 1.5), rng.uniform(.5, 2) * 1e-4, name)
                        for name, *_ in materials]
            path = [rng.uniform(-.003, .003) * n for _ in range(10)]
            plastic, alpha = [0.] * n, [0.] * n

            def trial(force):
                extension, increments = 0., []
                for i, (element, material) in enumerate(zip(elements, materials)):
                    length, area, _ = element
                    _, young, initial, hardening = material
                    stress = force / area
                    flow = max(0., (abs(stress) - initial) / hardening - alpha[i])
                    increment = math.copysign(flow, stress)
                    extension += length * (plastic[i] + stress / young + increment)
                    increments.append(increment)
                return extension, increments

            steps = run_chain(build_input(materials, elements, path))
            self.assertEqual(len(steps), len(path))
            for target, step in zip(path, steps):
                with self.subTest(case=case, step=step["index"]):
                    low, high = -1e7, 1e7
                    for _ in range(75):
                        force = (low + high) / 2
                        if trial(force)[0] < target:
                            low = force
                        else:
                            high = force
                    extension, increments = trial(force)
                    self.assertAlmostEqual(extension, target, delta=1e-14)
                    self.assertAlmostEqual(step["force"], force, delta=1e-7)
                    self.assertAlmostEqual(step["reaction_left"], -force, delta=1e-7)
                    self.assertEqual(len(step["elements"]), n)
                    for i, increment in enumerate(increments):
                        plastic[i] += increment
                        alpha[i] += abs(increment)
                        result = step["elements"][i]
                        self.assertAlmostEqual(result["eps_p"], plastic[i], delta=1e-13)
                        self.assertAlmostEqual(result["alpha"], alpha[i], delta=1e-13)

    def test_short_section_retains_resolvable_plastic_flow(self):
        elements = [(1e-8, AREA, "left"), (1., AREA, "right")]
        for sign in (-1, 1):
            step = run_chain(build_input(MATERIALS, elements, [sign * .00100000011]))[0]
            self.assertAlmostEqual(step["force"], sign * 20000.002, delta=1e-8)
            self.assertAlmostEqual(step["elements"][0]["eps_p"], sign * 1e-9, delta=1e-15)

    def test_incremental_flow_on_short_section_at_first_yield(self):
        elements = [(1e-8, AREA, "left"), (1., AREA, "right")]
        # Above first yield, du = dF * (L1/EA + L1/HA + L2/EA).
        compliance = (1 + 1e-8) / (E * AREA) + 1e-8 / (HARD * AREA)
        for sign in (-1, 1):
            for excess in (1e-13, 1e-16, 1e-17):
                target = sign * (.00100000001 + excess)
                step = run_chain(build_input(MATERIALS, elements, [target]))[0]
                expected = sign * excess / (compliance * HARD * AREA)
                # The input displacement itself is rounded to binary64.
                uncertainty = 3 * math.ulp(target) / (compliance * HARD * AREA)
                self.assertAlmostEqual(step["elements"][0]["eps_p"], expected,
                                       delta=uncertainty)

    def test_nanometre_reload_after_zero_force_unload(self):
        for elements in (ELEMENTS, ELEMENTS[::-1]):
            for hold in ([], [.002]):
                for sign in (-1, 1):
                    path = [.0044, .002] + hold + [.002 + sign * 1e-9]
                    step = run_chain(build_input(MATERIALS, elements, path))[-1]
                    self.assertAlmostEqual(step["force"], sign * .01, delta=1e-10)
                    self.assertAlmostEqual(step["reaction_left"], -sign * .01, delta=1e-10)
                    self.assertLess(step["residual"], 1e-10)
                    self.assertEqual(step["step_dissipation"], 0)

    def test_hold_after_zero_force_unload(self):
        for elements in (ELEMENTS, ELEMENTS[::-1]):
            steps = run_chain(build_input(MATERIALS, elements, [.0044, .002, .002]))
            self.assertAlmostEqual(steps[-1]["force"], 0, delta=1e-8)
            self.assertEqual(steps[-1]["step_dissipation"], 0)
            self.assertEqual(steps[-1]["nodes"], steps[-2]["nodes"])

    def test_unique_perfect_plastic_section_in_both_orders(self):
        mats = [(name, young, sy, 0.) for name, young, sy, _ in MATERIALS]
        for elements in (ELEMENTS, ELEMENTS[::-1]):
            steps = run_chain(build_input(mats, elements, [.0044, .0024, -.0044]))
            for s, force in zip(steps, [20000, 0, -20000]):
                self.assertClose(s["force"], force, absolute=1e-8)
                self.assertEquilibrium(s)
            self.assertEqual(steps[0]["tangent_stiffness"], 0)
            self.assertEqual(steps[-1]["tangent_stiffness"], 0)

    def test_tied_perfect_plastic_sections(self):
        mats = [("m", E, 200e6, 0.)]
        elements = [(1., AREA, "m")] * 2
        run_chain(build_input(mats, elements, [.001]))
        r = _run_text(build_input(mats, elements, [.001, .0044]))
        self.assertEqual(r.returncode, 1)
        self.assertIn("non-unique", r.stderr)
        self.assertEqual(r.stdout, "")

    def test_unrepresentable_nodal_positions(self):
        for lengths in [(1e308, 1e308), (1e20, 1.)]:
            elements = [(l, AREA, "left") for l in lengths]
            r = _run_text(build_input(MATERIALS, elements, [0.]))
            self.assertNotEqual(r.returncode, 0)
            self.assertEqual(r.stdout, "")


    def test_tiny_target_after_unloading(self):
        steps = run_chain(build_input([("m", 210e9, 250e6, 2e9)],
                                      [(1., 1e-4, "m")], [.001, 1e-20]))
        self.assertClose(steps[-1]["elements"][0]["strain"], 1e-20)
        self.assertClose(steps[-1]["force"], 2.1e-13)

    def test_yield_in_both_sections_and_reverse_order(self):
        materials = [("a", 200e9, 200e6, 20e9), ("b", 100e9, 150e6, 10e9)]
        elements = [(.5, 1e-4, "a"), (1.5, 2e-4, "b")]
        targets = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
        left = [0, 500, 3250, 3800, 3000, 2200, 1100, 2000]
        forces = [0, 20000, 30000, 32000, 0, -32000, -36000, 0]
        for reverse in (False, True):
            chain = elements[::-1] if reverse else elements
            steps = run_chain(build_input(materials, chain, [x / 1e6 for x in targets]))
            self.assertEqual(len(steps), len(targets))
            for i, step in enumerate(steps):
                mid = targets[i] - left[i] if reverse else left[i]
                self.assertClose(step["nodes"][1]["u"], mid / 1e6, absolute=1e-14)
                self.assertClose(step["force"], forces[i], absolute=1e-8)
                self.assertEquilibrium(step)
            self.assertClose(steps[-1]["stored_energy"], 45.5)
            self.assertClose(steps[-1]["cumulative_dissipation"], 215)
            self.assertClose(steps[-1]["trapezoid_work"], 260.5)


class TestElasticHeterogeneous(Base):
    def test_elastic_two_materials_different_lengths_and_areas(self):
        materials = [
            ("a", 100e9, 100e6, 1e9),
            ("b", 50e9, 100e6, 1e9),
        ]
        elements = [(0.5, 2e-4, "a"), (1.2, 0.5e-4, "b")]
        displacements = [-1e-4, 1e-4]
        steps = run_chain(build_input(materials, elements, displacements))
        self.assertEqual(len(steps), 2)
        compliance = 0.5 / (2e-4 * 100e9) + 1.2 / (0.5e-4 * 50e9)
        tangent = 1.0 / compliance
        previous_work = 0.0
        previous_d = 0.0
        previous_force = 0.0
        for step, displacement in zip(steps, displacements):
            self.assertEqual(step["iterations"] >= 1, True)
            self.assertClose(step["displacement"], displacement, label="D")
            force = displacement / compliance
            self.assertClose(
                step["force"], force, absolute=1e-8, label="force"
            )
            self.assertEquilibrium(step)
            self.assertClose(
                step["tangent_stiffness"], tangent, label="tangent stiffness"
            )
            self.assertEqual(len(step["nodes"]), 3)
            self.assertEqual(step["nodes"][0]["x"], 0.0)
            self.assertEqual(step["nodes"][0]["u"], 0.0)
            self.assertClose(step["nodes"][1]["x"], 0.5, label="x1")
            self.assertClose(step["nodes"][2]["x"], 1.7, label="x2")
            midpoint = force * 0.5 / (2e-4 * 100e9)
            self.assertClose(step["nodes"][1]["u"], midpoint, label="u_mid")
            self.assertClose(
                step["nodes"][2]["u"], displacement, label="u_right"
            )
            stored = 0.5 * force * displacement
            self.assertClose(
                step["stored_energy"], stored, rel=1e-8, label="stored"
            )
            self.assertEqual(step["step_dissipation"], 0.0)
            self.assertEqual(step["cumulative_dissipation"], 0.0)
            increment = 0.5 * (previous_force + force) * (
                displacement - previous_d
            )
            previous_work += increment
            self.assertClose(
                step["trapezoid_work"], previous_work,
                rel=1e-8, absolute=1e-12, label="trapezoid work",
            )
            self.assertClose(
                step["trapezoid_work"], stored, rel=1e-8,
                absolute=1e-12, label="elastic work energy",
            )
            previous_d = displacement
            previous_force = force
            for element, (length, area, material), young in zip(
                step["elements"], elements, (100e9, 50e9)
            ):
                self.assertEqual(element["regime"], "elastic")
                strain = force / (area * young)
                self.assertClose(element["strain"], strain, label="strain")
                self.assertClose(
                    element["stress"], force / area, rel=1e-8, label="stress"
                )
                self.assertClose(
                    element["force"], force, rel=1e-8, absolute=1e-8,
                    label="element force",
                )
                self.assertClose(
                    element["stored_energy"],
                    0.5 * force * strain * length,
                    rel=1e-8, label="element stored",
                )
                self.assertClose(
                    element["tangent"], young, label="element tangent"
                )
                self.assertEqual(element["eps_p"], 0.0)
                self.assertEqual(element["alpha"], 0.0)
                self.assertEqual(element["step_dissipation"], 0.0)
                self.assertEqual(element["cumulative_dissipation"], 0.0)

    def test_material_may_be_declared_after_element_and_comments_crlf(self):
        text = (
            "# element before material\r\n"
            "element\t1.0\t1e-4\tsteel # length area material\r\n"
            "material\tsteel\t200e9\t400e6\t20e9\r\n"
            "displacement 0.001 # elastic\r\n"
        )
        steps = run_chain(text)
        self.assertEqual(len(steps), 1)
        self.assertClose(
            steps[0]["force"], 200e9 * 0.001 * 1e-4,
            absolute=1e-8, label="force",
        )
        self.assertEqual(steps[0]["elements"][0]["regime"], "elastic")

    def test_single_plastic_step_matches_reference(self):
        steps = run_chain(
            build_input(MATERIALS, ELEMENTS, [D_MM[2] * 1e-3])
        )
        self.assertEqual(len(steps), 1)
        step = steps[0]
        self.assertClose(step["nodes"][1]["u"], U_MID_MM[2] * 1e-3, label="u")
        self.assertClose(
            step["force"], FORCE_KN[2] * 1e3, absolute=1e-8, label="force"
        )
        self.assertClose(step["stored_energy"], ENERGY_J[2], label="energy")
        self.assertClose(
            step["cumulative_dissipation"], DISSIPATION_J[2], label="diss"
        )
        self.assertClose(
            step["tangent_stiffness"], TANGENT_N_M[2], label="tangent"
        )
        self.assertEqual(step["elements"][0]["regime"], "plastic")
        self.assertClose(
            step["elements"][0]["eps_p"], EPS_P_LEFT[2], rel=1e-9, label="eps_p"
        )
        self.assertClose(
            step["elements"][0]["alpha"], ALPHA_LEFT[2], rel=1e-9, label="alpha"
        )


class TestFineCycleReference(Base):
    def test_fine_cycle_matches_goal_reference(self):
        steps = run_chain(
            build_input(
                MATERIALS, ELEMENTS, [d * 1e-3 for d in D_MM]
            )
        )
        self.assertEqual(len(steps), len(D_MM))
        work = 0.0
        previous_force = 0.0
        previous_d = 0.0
        previous_energy = 0.0
        previous_diss = 0.0
        for i, step in enumerate(steps):
            label = f"step {i + 1}"
            d = D_MM[i] * 1e-3
            force = FORCE_KN[i] * 1e3
            self.assertClose(step["displacement"], d, label=f"{label} D")
            self.assertEqual(len(step["nodes"]), 3)
            self.assertEqual(step["nodes"][0]["u"], 0.0)
            self.assertClose(
                step["nodes"][1]["u"], U_MID_MM[i] * 1e-3,
                label=f"{label} u_mid",
            )
            self.assertClose(step["nodes"][2]["u"], d, label=f"{label} u_right")
            self.assertClose(
                step["force"], force, absolute=1e-8,
                label=f"{label} force",
            )
            self.assertEquilibrium(step)
            self.assertClose(
                step["stored_energy"], ENERGY_J[i], rel=1e-9,
                absolute=1e-9, label=f"{label} stored energy",
            )
            self.assertClose(
                step["cumulative_dissipation"], DISSIPATION_J[i],
                rel=1e-9, absolute=1e-9, label=f"{label} dissipation",
            )
            self.assertClose(
                step["step_dissipation"], STEP_DISSIPATION_J[i],
                rel=1e-9, absolute=1e-9, label=f"{label} step dissipation",
            )
            self.assertClose(
                step["tangent_stiffness"], TANGENT_N_M[i], rel=1e-8,
                label=f"{label} tangent stiffness",
            )
            increment = 0.5 * (previous_force + force) * (d - previous_d)
            work = work + increment
            self.assertClose(
                step["trapezoid_work"], work, rel=1e-9, absolute=1e-9,
                label=f"{label} trapezoid work",
            )
            self.assertClose(
                work, ENERGY_J[i] + DISSIPATION_J[i], rel=1e-9,
                absolute=1e-9, label=f"{label} work = stored + dissipated",
            )
            self.assertClose(
                work - (previous_energy + previous_diss),
                (ENERGY_J[i] - previous_energy) + STEP_DISSIPATION_J[i],
                rel=1e-9, absolute=1e-9, label=f"{label} step balance",
            )
            previous_force = force
            previous_d = d
            previous_energy = ENERGY_J[i]
            previous_diss = DISSIPATION_J[i]

            self.assertEqual(len(step["elements"]), 2)
            left, right = step["elements"]
            for element in (left, right):
                self.assertClose(
                    element["force"], force, rel=1e-9, absolute=1e-8,
                    label=f"{label} element force",
                )
            self.assertEqual(left["regime"], REGIME_LEFT[i])
            self.assertClose(
                left["eps_p"], EPS_P_LEFT[i], rel=1e-9, absolute=1e-12,
                label=f"{label} left eps_p",
            )
            self.assertClose(
                left["alpha"], ALPHA_LEFT[i], rel=1e-9, absolute=1e-12,
                label=f"{label} left alpha",
            )
            self.assertClose(
                left["strain"], U_MID_MM[i] * 1e-3, rel=1e-9,
                absolute=1e-15, label=f"{label} left strain",
            )
            self.assertClose(
                left["stress"], force / AREA, rel=1e-8,
                label=f"{label} left stress",
            )
            self.assertEqual(right["regime"], "elastic")
            self.assertEqual(right["eps_p"], 0.0)
            self.assertEqual(right["alpha"], 0.0)
            self.assertEqual(right["step_dissipation"], 0.0)
            self.assertClose(
                right["strain"], (D_MM[i] - U_MID_MM[i]) * 1e-3,
                rel=1e-8, absolute=1e-15, label=f"{label} right strain",
            )
            self.assertClose(
                right["stress"], force / AREA, rel=1e-8,
                label=f"{label} right stress",
            )
            self.assertClose(
                sum(e["stored_energy"] for e in step["elements"]),
                ENERGY_J[i], rel=1e-9, absolute=1e-9,
                label=f"{label} element energy sum",
            )
            self.assertClose(
                sum(e["cumulative_dissipation"] for e in step["elements"]),
                DISSIPATION_J[i], rel=1e-9, absolute=1e-9,
                label=f"{label} element dissipation sum",
            )


class TestExtremaCoarseCycle(Base):
    def test_extrema_only_cycle_matches_fine_reference(self):
        indices = [0, 2, 5, 6]
        displacements = [D_MM[i] * 1e-3 for i in indices]
        steps = run_chain(build_input(MATERIALS, ELEMENTS, displacements))
        self.assertEqual(len(steps), len(indices))
        for step, i, d in zip(steps, indices, displacements):
            label = f"extrema D={D_MM[i]} mm"
            self.assertClose(step["displacement"], d, label=f"{label} D")
            self.assertClose(
                step["nodes"][1]["u"], U_MID_MM[i] * 1e-3,
                label=f"{label} u_mid",
            )
            self.assertClose(
                step["force"], FORCE_KN[i] * 1e3, absolute=1e-8,
                label=f"{label} force",
            )
            self.assertEquilibrium(step)
            self.assertClose(
                step["stored_energy"], ENERGY_J[i], rel=1e-9,
                absolute=1e-9, label=f"{label} energy",
            )
            self.assertClose(
                step["cumulative_dissipation"], DISSIPATION_J[i],
                rel=1e-9, absolute=1e-9, label=f"{label} dissipation",
            )
            self.assertClose(
                step["tangent_stiffness"], TANGENT_N_M[i], rel=1e-8,
                label=f"{label} tangent",
            )
            left = step["elements"][0]
            self.assertEqual(left["regime"], REGIME_LEFT[i])
            self.assertClose(
                left["eps_p"], EPS_P_LEFT[i], rel=1e-9, absolute=1e-12,
                label=f"{label} eps_p",
            )
            self.assertClose(
                left["alpha"], ALPHA_LEFT[i], rel=1e-9, absolute=1e-12,
                label=f"{label} alpha",
            )


class TestSubdivision(Base):
    def test_mesh_refinement_preserves_interface_states_and_totals(self):
        indices = [0, 2, 5, 6]
        displacements = [D_MM[i] * 1e-3 for i in indices]
        for parts in (2, 3):
            elements = [
                (1.0 / parts, AREA, "left") for _ in range(parts)
            ] + [
                (1.0 / parts, AREA, "right") for _ in range(parts)
            ]
            steps = run_chain(
                build_input(MATERIALS, elements, displacements)
            )
            self.assertEqual(len(steps), len(indices))
            for step, i, d in zip(steps, indices, displacements):
                label = f"parts={parts} D={D_MM[i]} mm"
                self.assertEqual(len(step["nodes"]), 2 * parts + 1)
                self.assertEqual(len(step["elements"]), 2 * parts)
                midpoint = U_MID_MM[i] * 1e-3
                for node in step["nodes"]:
                    k = node["node"]
                    self.assertClose(
                        node["x"], k / parts, rel=1e-12, absolute=1e-12,
                        label=f"{label} node {k} x",
                    )
                    if k <= parts:
                        expected = midpoint * (k / parts)
                    else:
                        expected = midpoint + (d - midpoint) * (
                            (k - parts) / parts
                        )
                    self.assertClose(
                        node["u"], expected, rel=1e-8, absolute=1e-12,
                        label=f"{label} node {k} u",
                    )
                self.assertClose(
                    step["force"], FORCE_KN[i] * 1e3, rel=1e-8,
                    absolute=1e-8, label=f"{label} force",
                )
                self.assertEquilibrium(step)
                self.assertClose(
                    step["stored_energy"], ENERGY_J[i], rel=1e-8,
                    absolute=1e-9, label=f"{label} energy",
                )
                self.assertClose(
                    step["cumulative_dissipation"], DISSIPATION_J[i],
                    rel=1e-8, absolute=1e-9, label=f"{label} dissipation",
                )
                self.assertClose(
                    step["tangent_stiffness"], TANGENT_N_M[i], rel=1e-8,
                    label=f"{label} tangent",
                )
                for element in step["elements"][:parts]:
                    self.assertEqual(element["regime"], REGIME_LEFT[i])
                    self.assertClose(
                        element["strain"], midpoint, rel=1e-8,
                        absolute=1e-15, label=f"{label} left strain",
                    )
                    self.assertClose(
                        element["eps_p"], EPS_P_LEFT[i], rel=1e-8,
                        absolute=1e-12, label=f"{label} left eps_p",
                    )
                    self.assertClose(
                        element["alpha"], ALPHA_LEFT[i], rel=1e-8,
                        absolute=1e-12, label=f"{label} left alpha",
                    )
                for element in step["elements"][parts:]:
                    self.assertEqual(element["regime"], "elastic")
                    self.assertClose(
                        element["strain"], d - midpoint, rel=1e-8,
                        absolute=1e-15, label=f"{label} right strain",
                    )
                    self.assertEqual(element["eps_p"], 0.0)
                    self.assertEqual(element["alpha"], 0.0)

    def test_time_subdivision_preserves_endpoint_states(self):
        coarse_d = [0.0, 4.4, -2.8, 0.0]
        parts = 4
        fine_d = [0.0]
        for a, b in zip(coarse_d[:-1], coarse_d[1:]):
            for j in range(1, parts + 1):
                fine_d.append(a + (b - a) * j / parts)
        coarse = run_chain(
            build_input(
                MATERIALS, ELEMENTS, [d * 1e-3 for d in coarse_d]
            )
        )
        fine = run_chain(
            build_input(
                MATERIALS, ELEMENTS, [d * 1e-3 for d in fine_d]
            )
        )
        coarse_indices = [0, 2, 5, 6]
        fine_indices = [0, 4, 8, 12]
        for coarse_step, fine_step, i in zip(coarse, [
            fine[j] for j in fine_indices
        ], coarse_indices):
            label = f"D={D_MM[i]} mm"
            self.assertClose(
                fine_step["force"], coarse_step["force"], rel=1e-8,
                absolute=1e-8, label=f"{label} force",
            )
            self.assertClose(
                fine_step["nodes"][1]["u"],
                coarse_step["nodes"][1]["u"], rel=1e-8, absolute=1e-12,
                label=f"{label} u_mid",
            )
            self.assertClose(
                fine_step["stored_energy"], coarse_step["stored_energy"],
                rel=1e-8, absolute=1e-9, label=f"{label} energy",
            )
            self.assertClose(
                fine_step["cumulative_dissipation"],
                coarse_step["cumulative_dissipation"], rel=1e-8,
                absolute=1e-9, label=f"{label} dissipation",
            )
            for left_fine, left_coarse in zip(
                fine_step["elements"][:1], coarse_step["elements"][:1]
            ):
                self.assertClose(
                    left_fine["eps_p"], left_coarse["eps_p"],
                    rel=1e-8, absolute=1e-12, label=f"{label} eps_p",
                )
                self.assertClose(
                    left_fine["alpha"], left_coarse["alpha"],
                    rel=1e-8, absolute=1e-12, label=f"{label} alpha",
                )


class TestThresholdRegimes(Base):
    def _expected_element_tangent(self, material, plastic):
        young, _, hardening = material[1], material[2], material[3]
        if not plastic:
            return young
        return young * hardening / (young + hardening)

    def test_refined_meshes_keep_exact_boundaries_elastic_and_inverted(self):
        # Exact elastic boundaries must stay elastic with elastic tangents on
        # refined meshes, including the reverse-yield boundary.
        for parts in (8, 16, 32):
            elements_ref = [
                (1.0 / parts, AREA, "left") for _ in range(parts)
            ] + [
                (1.0 / parts, AREA, "right") for _ in range(parts)
            ]
            steps_ref = run_chain(
                build_input(
                    MATERIALS, elements_ref, [d * 1e-3 for d in D_MM]
                )
            )
            for i, step in enumerate(steps_ref):
                label = f"reference parts={parts} step={i + 1}"
                self.assertClose(
                    step["tangent_stiffness"], TANGENT_N_M[i],
                    rel=1e-8, label=f"{label} tangent stiffness",
                )
                left = step["elements"][:parts]
                right = step["elements"][parts:]
                left_plastic = REGIME_LEFT[i] == "plastic"
                expected_left_tangent = self._expected_element_tangent(
                    MATERIALS[0], left_plastic
                )
                for element in left:
                    self.assertEqual(
                        element["regime"], REGIME_LEFT[i],
                        f"{label} left element {element['element']}",
                    )
                    self.assertClose(
                        element["tangent"], expected_left_tangent,
                        rel=1e-8,
                        label=f"{label} left element tangent",
                    )
                for element in right:
                    self.assertEqual(
                        element["regime"], "elastic",
                        f"{label} right element {element['element']}",
                    )
                    self.assertClose(
                        element["tangent"], E, rel=1e-8,
                        label=f"{label} right element tangent",
                    )
            # The exact boundary steps 2 and 5 must have no plastic elements.
            for i in (1, 4):
                self.assertTrue(
                    all(element["regime"] == "elastic"
                        for element in steps_ref[i]["elements"]),
                    f"parts={parts} step={i + 1} has a spurious plastic element",
                )

        materials_b = [
            ("a", 200e9, 200e6, 20e9),
            ("b", 100e9, 150e6, 10e9),
        ]
        targets_b = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
        for parts in (8, 16, 32):
            elements_b = [
                (0.5 / parts, 1e-4, "a") for _ in range(parts)
            ] + [
                (1.5 / parts, 2e-4, "b") for _ in range(parts)
            ]
            steps_b = run_chain(
                build_input(
                    materials_b, elements_b,
                    [x / 1e6 for x in targets_b],
                )
            )
            for step_index in (1, 5):
                step = steps_b[step_index]
                label = f"two sections parts={parts} step={step_index + 1}"
                self.assertClose(
                    step["tangent_stiffness"], 1e7, rel=1e-8,
                    label=f"{label} all-elastic tangent",
                )
                for element in step["elements"]:
                    self.assertEqual(
                        element["regime"], "elastic",
                        f"{label} element {element['element']}",
                    )
                    material = (
                        materials_b[0]
                        if element["element"] < parts else materials_b[1]
                    )
                    self.assertClose(
                        element["tangent"], material[1], rel=1e-8,
                        label=f"{label} elastic tangent",
                    )
            # Step 3 has only the left section plastic.
            step_left_plastic = steps_b[2]
            for element in step_left_plastic["elements"][:parts]:
                self.assertEqual(element["regime"], "plastic")
                self.assertClose(
                    element["tangent"],
                    self._expected_element_tangent(materials_b[0], True),
                    rel=1e-8, label="left plastic tangent",
                )
            for element in step_left_plastic["elements"][parts:]:
                self.assertEqual(element["regime"], "elastic")

    def test_small_physical_overshoots_remain_plastic_in_both_signs(self):
        delta_d = 2e-9
        # Positive yield boundary at D = 2 mm: just below, exact, just above.
        below = run_chain(
            build_input(MATERIALS, ELEMENTS, [0.002 - delta_d])
        )[0]
        exact = run_chain(build_input(MATERIALS, ELEMENTS, [0.002]))[0]
        above = run_chain(
            build_input(MATERIALS, ELEMENTS, [0.002 + delta_d])
        )[0]
        self.assertEqual(below["elements"][0]["regime"], "elastic")
        self.assertEqual(exact["elements"][0]["regime"], "elastic")
        self.assertEqual(above["elements"][0]["regime"], "plastic")
        self.assertGreater(above["elements"][0]["alpha"], 0.0)
        self.assertEqual(above["elements"][1]["regime"], "elastic")
        self.assertLess(above["tangent_stiffness"], exact["tangent_stiffness"])
        self.assertEqual(exact["elements"][0]["alpha"], 0.0)

        # Reverse yield boundary after loading and unloading: just inside,
        # exact, and just beyond the negative current yield surface.
        prefix = [0.002, 0.0044, 0.002]
        inside_reverse = run_chain(
            build_input(MATERIALS, ELEMENTS, prefix + [-0.0004 + delta_d])
        )[-1]
        exact_reverse = run_chain(
            build_input(MATERIALS, ELEMENTS, prefix + [-0.0004])
        )[-1]
        beyond_reverse = run_chain(
            build_input(MATERIALS, ELEMENTS, prefix + [-0.0004 - delta_d])
        )[-1]
        self.assertEqual(inside_reverse["elements"][0]["regime"], "elastic")
        self.assertEqual(exact_reverse["elements"][0]["regime"], "elastic")
        self.assertEqual(beyond_reverse["elements"][0]["regime"], "plastic")
        self.assertGreater(
            beyond_reverse["elements"][0]["alpha"],
            exact_reverse["elements"][0]["alpha"],
        )
        self.assertLess(
            beyond_reverse["tangent_stiffness"],
            exact_reverse["tangent_stiffness"],
        )

        # The same positive overshoot remains plastic on a refined mesh.
        parts = 16
        refined = [
            (1.0 / parts, AREA, "left") for _ in range(parts)
        ] + [
            (1.0 / parts, AREA, "right") for _ in range(parts)
        ]
        refined_steps = run_chain(
            build_input(
                MATERIALS, refined, [0.002, 0.002 + delta_d]
            )
        )
        self.assertTrue(
            all(element["regime"] == "elastic"
                for element in refined_steps[0]["elements"])
        )
        for element in refined_steps[1]["elements"][:parts]:
            self.assertEqual(element["regime"], "plastic")
            self.assertGreater(element["alpha"], 0.0)
        for element in refined_steps[1]["elements"][parts:]:
            self.assertEqual(element["regime"], "elastic")


class TestInvalidInput(Base):
    def assertRejected(self, text, code=2):
        result = run_raw([]) if text is None else _run_text(text)
        self.assertEqual(
            result.returncode, code,
            f"stdout={result.stdout!r} stderr={result.stderr!r}",
        )
        self.assertEqual(result.stdout, "")
        self.assertTrue(
            result.stderr.startswith("plastic-chain:"), result.stderr
        )
        return result

    def test_invalid_inputs_are_rejected(self):
        cases = {
            "empty": "",
            "comments only": "# nothing\n\n",
            "missing material": (
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "missing element": (
                "material m 200 100 20\n"
                "displacement 0.001\n"
            ),
            "missing displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
            ),
            "duplicate material": (
                "material m 200 100 20\n"
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "zero E": (
                "material m 0 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "negative E": (
                "material m -200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "zero yield": (
                "material m 200 0 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "negative yield": (
                "material m 200 -100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "negative hardening": (
                "material m 200 100 -20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "unknown material": (
                "material m 200 100 20\n"
                "element 1 1e-4 other\n"
                "displacement 0.001\n"
            ),
            "zero length": (
                "material m 200 100 20\n"
                "element 0 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "negative length": (
                "material m 200 100 20\n"
                "element -1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "zero area": (
                "material m 200 100 20\n"
                "element 1 0 m\n"
                "displacement 0.001\n"
            ),
            "negative area": (
                "material m 200 100 20\n"
                "element 1 -1e-4 m\n"
                "displacement 0.001\n"
            ),
            "unknown keyword": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
                "load 1\n"
            ),
            "short material": (
                "material m 200 100\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "long material": (
                "material m 200 100 20 1\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "short element": (
                "material m 200 100 20\n"
                "element 1 1e-4\n"
                "displacement 0.001\n"
            ),
            "long element": (
                "material m 200 100 20\n"
                "element 1 1e-4 m 1\n"
                "displacement 0.001\n"
            ),
            "short displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement\n"
            ),
            "long displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001 2\n"
            ),
            "bad number": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement abc\n"
            ),
            "nan material": (
                "material m nan 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "inf material": (
                "material m inf 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "nan displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement nan\n"
            ),
            "inf displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement inf\n"
            ),
            "negative inf displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement -inf\n"
            ),
            "overflow material": (
                "material m 1e309 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 0.001\n"
            ),
            "underflow displacement": (
                "material m 200 100 20\n"
                "element 1 1e-4 m\n"
                "displacement 1e-400\n"
            ),
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertRejected(text)

    def test_usage_missing_file_and_utf8(self):
        result = run_raw([])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("usage", result.stderr)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "valid.txt"
            path.write_text(build_input(MATERIALS, ELEMENTS, [0.0]))
            result = run_raw([str(path), "extra"])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("plastic-chain:"))
            missing = Path(folder) / "missing.txt"
            result = run_raw([str(missing)])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("cannot read", result.stderr)
            bad = Path(folder) / "bad.txt"
            bad.write_bytes(b"\xff\xfe")
            result = run_raw([str(bad)])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("UTF-8", result.stderr)


def _run_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chain.txt"
        path.write_text(text)
        return run_raw([str(path)])


class TestComputeFailure(Base):
    def test_non_finite_trial_fails_with_clear_diagnostic_and_no_stdout(self):
        text = build_input(
            [("m", 1e308, 1.0, 0.0)],
            [(1.0, 1e-4, "m")],
            [1e308],
        )
        result = _run_text(text)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("plastic-chain:"), result.stderr)
        self.assertIn("step 1", result.stderr)
        self.assertIn("element 1", result.stderr)
        self.assertIn("trial stress", result.stderr)

    def test_late_failure_keeps_stdout_empty(self):
        text = build_input(
            [("m", 210e9, 250e6, 2e9)],
            [(1.0, 1e-4, "m")],
            [0.001, 1e300],
        )
        result = _run_text(text)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("step 2", result.stderr)
        self.assertIn("element 1", result.stderr)
        self.assertIn("trial stress", result.stderr)


class TestExamplesAndCli(Base):
    def test_cycle_example_runs_and_matches_reference(self):
        path = ROOT / "examples" / "chain_cycle.txt"
        result = run_raw([str(path)])
        self.assertEqual(result.returncode, 0, result.stderr)
        header = [
            line for line in result.stdout.splitlines()
            if line.startswith("#")
        ]
        self.assertTrue(any("columns step" in line for line in header))
        self.assertTrue(any("columns node" in line for line in header))
        self.assertTrue(any("columns element" in line for line in header))
        steps = parse(result.stdout)
        self.assertEqual(len(steps), len(D_MM))
        for step, expected_d in zip(steps, D_MM):
            self.assertClose(step["displacement"], expected_d * 1e-3)

    def test_point_mode_is_preserved(self):
        result = subprocess.run(
            [str(BINARY), str(ROOT / "examples" / "cycle.txt")],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            result.stdout.startswith("# plastic uniaxial small strain"),
            result.stdout[:120],
        )


if __name__ == "__main__":
    unittest.main()
