"""Black-box tests of the damage 1D cohesive-interface bar solver.

The binary under test is `build/damage MODEL_FILE`. References are independent
Python computations of the piecewise bilinear law and condensed equilibrium.
Python standard library only.
"""

import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("DAMAGE_BINARY", ROOT / "build" / "damage"))


def build_input(materials, elements, interface, displacements):
    lines = []
    for name, young in materials:
        lines.append(f"material {name} {young!r}")
    for length, area, material in elements:
        lines.append(f"element {length!r} {area!r} {material}")
    position, area, stiffness, strength, gc = interface
    lines.append(
        f"interface {position!r} {area!r} {stiffness!r} "
        f"{strength!r} {gc!r}"
    )
    for displacement in displacements:
        lines.append(f"displacement {displacement!r}")
    return "\n".join(lines) + "\n"


def run_raw(args, timeout=120):
    return subprocess.run(
        [str(BINARY), *args], capture_output=True, text=True, timeout=timeout
    )


def run_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        result = run_raw([str(path)])
        if result.returncode != 0:
            raise AssertionError(f"exit {result.returncode}: {result.stderr!r}")
        return parse_output(result.stdout)


def parse_output(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            assert len(fields) == 15, fields
            record = {
                "step": int(fields[1]),
                "displacement_m": float(fields[2]),
                "iterations": int(fields[3]),
                "residual_N": float(fields[4]),
                "force_N": float(fields[5]),
                "reaction_left_N": float(fields[6]),
                "opening_m": float(fields[7]),
                "damage": float(fields[8]),
                "tangent_N_m": float(fields[9]),
                "stored_energy_J": float(fields[10]),
                "step_dissipation_J": float(fields[11]),
                "cumulative_dissipation_J": float(fields[12]),
                "exact_work_J": float(fields[13]),
                "regime": fields[14],
                "nodes": [],
                "sections": [],
                "interface": None,
            }
            for key in (
                "displacement_m", "residual_N", "force_N",
                "reaction_left_N", "opening_m", "damage", "tangent_N_m",
                "stored_energy_J", "step_dissipation_J",
                "cumulative_dissipation_J", "exact_work_J",
            ):
                assert math.isfinite(record[key]), (key, fields)
            steps.append(record)
        elif kind == "node":
            assert len(fields) == 6, fields
            step = int(fields[1])
            node = {
                "node": int(fields[2]),
                "x_m": float(fields[3]),
                "u_m": float(fields[4]),
                "residual_N": float(fields[5]),
            }
            for key in ("x_m", "u_m", "residual_N"):
                assert math.isfinite(node[key]), (key, fields)
            steps[step - 1]["nodes"].append(node)
        elif kind == "section":
            assert len(fields) == 10, fields
            step = int(fields[1])
            section = {
                "section": int(fields[2]),
                "x_left_m": float(fields[3]),
                "x_right_m": float(fields[4]),
                "strain": float(fields[5]),
                "stress_Pa": float(fields[6]),
                "force_N": float(fields[7]),
                "stiffness_N_m": float(fields[8]),
                "stored_energy_J": float(fields[9]),
            }
            for key in (
                "x_left_m", "x_right_m", "strain", "stress_Pa",
                "force_N", "stiffness_N_m", "stored_energy_J",
            ):
                assert math.isfinite(section[key]), (key, fields)
            steps[step - 1]["sections"].append(section)
        elif kind == "interface":
            assert len(fields) == 13, fields
            step = int(fields[1])
            interface = {
                "x_m": float(fields[2]),
                "opening_m": float(fields[3]),
                "traction_Pa": float(fields[4]),
                "force_N": float(fields[5]),
                "damage": float(fields[6]),
                "secant_stiffness_N_m": float(fields[7]),
                "tangent_N_m": float(fields[8]),
                "stored_energy_J": float(fields[9]),
                "step_dissipation_J": float(fields[10]),
                "cumulative_dissipation_J": float(fields[11]),
                "regime": fields[12],
            }
            for key in (
                "x_m", "opening_m", "traction_Pa", "force_N", "damage",
                "secant_stiffness_N_m", "tangent_N_m", "stored_energy_J",
                "step_dissipation_J", "cumulative_dissipation_J",
            ):
                assert math.isfinite(interface[key]), (key, fields)
            assert steps[step - 1]["interface"] is None
            steps[step - 1]["interface"] = interface
        else:
            raise AssertionError(f"unknown record: {fields}")
    for number, step in enumerate(steps, 1):
        assert step["step"] == number, step
        assert step["interface"] is not None, step
        assert [n["node"] for n in step["nodes"]] == list(
            range(len(step["nodes"]))
        ), (number, step["nodes"])
        assert [s["section"] for s in step["sections"]] == list(
            range(len(step["sections"]))
        ), (number, step["sections"])
    return steps


def interface_params(area, stiffness, strength, gc):
    w0 = strength / stiffness
    wc = 2.0 * gc / strength
    softening = wc - w0
    slope = strength / softening
    return {
        "area": area,
        "K": stiffness,
        "strength": strength,
        "Gc": gc,
        "w0": w0,
        "wc": wc,
        "softening": softening,
        "slope": slope,
        "k0": area * stiffness,
        "k_s": area * slope,
        "n_u": area * strength,
        "gc_energy": area * gc,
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
                - k_el * (target - mid)
            )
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
            / (p["wc"] - p["w0"])
        )
        k_int = -p["k_s"]
        regime = "softening"
        ku = secant_stiffness_reference(w_max, p)
        stored_int = 0.5 * ku * w * w
    force_int = p["area"] * traction
    force_el = k_el * (target - w)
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
            p["gc_energy"] * (w_max - p["w0"]) / (p["wc"] - p["w0"])
        )
    stored_bar = 0.5 * compliance * force_el * force_el
    stored_total = stored_bar + stored_int
    if k_int > 0.0:
        tangent = 1.0 / (compliance + 1.0 / k_int)
    elif k_int < 0.0:
        tangent = k_int / (1.0 + compliance * k_int)
    else:
        tangent = 0.0
    return {
        "w": w,
        "w_max": w_max,
        "traction": traction,
        "force": force_el,
        "force_interface": force_int,
        "damage": damage,
        "secant_stiffness": ku,
        "tangent_interface": k_int,
        "tangent": tangent,
        "stored_bar": stored_bar,
        "stored_interface": stored_int,
        "stored_energy": stored_total,
        "cumulative": cumulative,
        "work": stored_total + cumulative,
        "regime": regime,
    }


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-9, absolute=0.0, label=""):
        limit = rel * max(abs(got), abs(want)) + absolute
        self.assertLessEqual(
            abs(got - want), limit,
            f"{label}: got {got!r}, want {want!r}, limit {limit!r}",
        )

    def assertRejected(self, text, code=2, needle=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(text)
            result = run_raw([str(path)])
        self.assertEqual(result.returncode, code, result)
        self.assertEqual(result.stdout, "")
        self.assertTrue(
            result.stderr.startswith("damage: "), result.stderr
        )
        if needle is not None:
            self.assertIn(needle, result.stderr)


class Precision(unittest.TestCase):
    def rejected(self, model):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.txt"
            path.write_text(model)
            result = run_raw([path])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_limit_compliance(self):
        self.rejected(build_input([("m", 10000)], [(1, 1, "m")] * 10000,
                                  (1, 1, 1, 1, 1), [0]))

    def test_short_section(self):
        self.rejected(build_input([("m", 1)], [(1, 1, "m"), (3e-16, 3e-16, "m")],
                                  (1, 1, 2, 1, 1.2), [.1]))

    def test_near_failure(self):
        step = run_text(build_input([("m", 3)], [(1, 1, "m")],
                                    (.5, 1, 2, 1, 1), [1.999999999]))[0]
        self.assertAlmostEqual(step["force_N"], 6e-9 / 7, delta=2e-15)
        self.assertLess(step["residual_N"], 2e-15)

    def test_open_after_failure(self):
        step = run_text(build_input([("m", 5)], [(1, 1, "m")],
                                    (.5, 1, 2, 1, 1), [2, .11]))[-1]
        self.assertEqual(step["opening_m"], .11)
        self.assertEqual(step["force_N"], 0.)


class TestDamage(Base):
    def test_elastic_loading_work_and_fields(self):
        materials = [("steel", 200e9)]
        elements = [(1.0, 1e-4, "steel")]
        interface = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        steps_in = [0.0, 1e-5, 5e-5, 1e-4]
        p = interface_params(*interface[1:])
        compliance = 1.0 / (1e-4 * 200e9)
        steps = run_text(build_input(materials, elements, interface, steps_in))
        self.assertEqual(len(steps), len(steps_in))
        wm = 0.0
        for record, target in zip(steps, steps_in):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertEqual(record["step"], steps_in.index(target) + 1)
            self.assertEqual(len(record["sections"]), 2)
            self.assertEqual(len(record["nodes"]), 4)
            self.assertClose(record["displacement_m"], target)
            self.assertClose(record["opening_m"], ref["w"], 1e-8)
            self.assertClose(record["force_N"], ref["force"], 1e-8)
            self.assertClose(record["reaction_left_N"], -ref["force"], 1e-8)
            self.assertClose(record["damage"], ref["damage"], 1e-12)
            self.assertLessEqual(record["damage"], 1e-14)
            self.assertClose(record["tangent_N_m"], ref["tangent"], 1e-8)
            self.assertClose(
                record["stored_energy_J"], ref["stored_energy"], 1e-8
            )
            self.assertClose(record["step_dissipation_J"], 0.0, absolute=1e-15)
            self.assertClose(
                record["cumulative_dissipation_J"], 0.0, absolute=1e-15
            )
            self.assertClose(
                record["exact_work_J"], record["stored_energy_J"], 1e-8
            )
            self.assertLessEqual(record["residual_N"], 1e-9 * max(
                abs(record["force_N"]), 1.0
            ))
            self.assertEqual(record["regime"], "elastic")
            interface_record = record["interface"]
            self.assertClose(interface_record["x_m"], 0.5)
            self.assertClose(
                interface_record["opening_m"], record["opening_m"], 1e-12
            )
            self.assertClose(
                interface_record["force_N"], ref["force_interface"], 1e-8
            )
            self.assertClose(
                interface_record["traction_Pa"], ref["traction"], 1e-8
            )
            self.assertClose(
                interface_record["damage"], record["damage"], 1e-12
            )
            total_section_energy = 0.0
            for section in record["sections"]:
                strain = ref["force"] / (1e-4 * 200e9)
                energy = 0.5 * ref["force"] ** 2 / 4e7
                self.assertClose(section["strain"], strain, 1e-8)
                self.assertClose(section["stress_Pa"], 200e9 * strain, 1e-8)
                self.assertClose(section["force_N"], ref["force"], 1e-8)
                self.assertClose(section["stiffness_N_m"], 4e7, 1e-12)
                self.assertClose(section["stored_energy_J"], energy, 1e-8)
                total_section_energy += section["stored_energy_J"]
            self.assertClose(
                record["stored_energy_J"],
                total_section_energy + interface_record["stored_energy_J"],
                1e-8,
            )
            nodes = record["nodes"]
            self.assertEqual(
                [round(n["x_m"], 12) for n in nodes],
                [0.0, 0.5, 0.5, 1.0],
            )
            self.assertClose(nodes[0]["u_m"], 0.0)
            self.assertClose(nodes[3]["u_m"], target, 1e-12)
            self.assertClose(
                nodes[2]["u_m"] - nodes[1]["u_m"],
                record["opening_m"], 1e-9,
            )
            self.assertClose(nodes[0]["residual_N"], -ref["force"], 1e-8)
            self.assertClose(nodes[3]["residual_N"], ref["force"], 1e-8)
            self.assertLessEqual(abs(nodes[1]["residual_N"]), 1e-8 * max(
                abs(ref["force"]), 1.0
            ))
            self.assertClose(nodes[2]["residual_N"], -nodes[1]["residual_N"], 1e-12)

    def test_softening_unloading_closure_and_reloading(self):
        materials = [("steel", 200e9)]
        elements = [(1.0, 1e-4, "steel")]
        interface = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        p = interface_params(*interface[1:])
        compliance = 1.0 / (1e-4 * 200e9)
        targets = [0.0, 3e-4, 2e-4, -5e-5, 2e-4, 4e-4]
        steps = run_text(build_input(materials, elements, interface, targets))
        wm = 0.0
        cumulative_prev = 0.0
        for index, (record, target) in enumerate(zip(steps, targets), 1):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertClose(record["opening_m"], ref["w"], 1e-8)
            self.assertClose(record["force_N"], ref["force"], 1e-8)
            self.assertClose(record["damage"], ref["damage"], 1e-9)
            self.assertClose(record["tangent_N_m"], ref["tangent"], 1e-8)
            self.assertClose(
                record["stored_energy_J"], ref["stored_energy"], 1e-8
            )
            self.assertClose(
                record["cumulative_dissipation_J"], ref["cumulative"], 1e-8
            )
            self.assertClose(
                record["step_dissipation_J"],
                ref["cumulative"] - cumulative_prev,
                1e-8, absolute=1e-12,
            )
            self.assertClose(
                record["exact_work_J"], ref["work"], 1e-8
            )
            self.assertEqual(record["regime"], ref["regime"])
            self.assertGreaterEqual(record["step_dissipation_J"], 0.0)
            cumulative_prev = ref["cumulative"]
            if index == 2:
                self.assertEqual(record["regime"], "softening")
                self.assertGreater(record["damage"], 0.0)
                self.assertLess(record["damage"], 1.0)
                self.assertLess(record["tangent_N_m"], 0.0)
                softening_damage = record["damage"]
                softening_diss = record["cumulative_dissipation_J"]
            elif index == 3:
                self.assertEqual(record["regime"], "unloading")
                self.assertClose(record["damage"], softening_damage, 1e-12)
                self.assertClose(
                    record["cumulative_dissipation_J"], softening_diss, 1e-12
                )
                self.assertClose(record["step_dissipation_J"], 0.0, absolute=1e-15)
                self.assertGreater(record["tangent_N_m"], 0.0)
            elif index == 4:
                self.assertEqual(record["regime"], "compression")
                self.assertLess(record["opening_m"], 0.0)
                self.assertLess(record["force_N"], 0.0)
                self.assertLess(record["interface"]["traction_Pa"], 0.0)
                self.assertGreater(record["tangent_N_m"], 0.0)
                self.assertClose(record["damage"], softening_damage, 1e-12)
                self.assertClose(
                    record["cumulative_dissipation_J"], softening_diss, 1e-12
                )
                self.assertClose(record["step_dissipation_J"], 0.0, absolute=1e-15)
            elif index == 5:
                self.assertEqual(record["regime"], "unloading")
                self.assertClose(record["damage"], softening_damage, 1e-12)
                self.assertClose(
                    record["cumulative_dissipation_J"], softening_diss, 1e-12
                )
                # Reopening keeps the damaged secant, not the initial stiffness.
                self.assertLess(
                    record["force_N"], target / (compliance + 1.0 / p["k0"])
                )
                self.assertClose(
                    record["opening_m"], steps[2]["opening_m"], 1e-8
                )
                self.assertClose(
                    record["force_N"], steps[2]["force_N"], 1e-8
                )
            elif index == 6:
                self.assertEqual(record["regime"], "softening")
                self.assertGreater(record["damage"], softening_damage)
                self.assertLess(record["tangent_N_m"], 0.0)
                self.assertGreater(record["step_dissipation_J"], 0.0)

    def test_rupture_jump_closure_and_no_tensile_restoration(self):
        materials = [("soft", 200e9)]
        elements = [(1.0, 1e-4, "soft")]
        interface = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        p = interface_params(*interface[1:])
        compliance = 1.0 / (1e-4 * 200e9)
        targets = [0.0, 8e-4, 2e-4, -1e-5, 3e-4]
        steps = run_text(build_input(materials, elements, interface, targets))
        self.assertClose(steps[1]["opening_m"], 8e-4, 1e-10)
        self.assertClose(steps[1]["force_N"], 0.0, absolute=1e-9)
        self.assertClose(steps[1]["damage"], 1.0, 1e-12)
        self.assertClose(steps[1]["stored_energy_J"], 0.0, absolute=1e-12)
        self.assertClose(
            steps[1]["cumulative_dissipation_J"], p["gc_energy"], 1e-9
        )
        self.assertClose(steps[1]["step_dissipation_J"], p["gc_energy"], 1e-9)
        self.assertClose(steps[1]["exact_work_J"], p["gc_energy"], 1e-9)
        self.assertClose(steps[1]["tangent_N_m"], 0.0, absolute=1e-12)
        self.assertEqual(steps[1]["regime"], "rupture")
        self.assertEqual(steps[1]["interface"]["secant_stiffness_N_m"], 0.0)

        self.assertClose(steps[2]["opening_m"], 2e-4, 1e-10)
        self.assertClose(steps[2]["force_N"], 0.0, absolute=1e-9)
        self.assertClose(steps[2]["damage"], 1.0, 1e-12)
        self.assertClose(
            steps[2]["cumulative_dissipation_J"], p["gc_energy"], 1e-9
        )
        self.assertEqual(steps[2]["step_dissipation_J"], 0.0)
        self.assertClose(steps[2]["exact_work_J"], p["gc_energy"], 1e-9)
        self.assertEqual(steps[2]["regime"], "rupture")

        ref = reference_solve(compliance, p, 8e-4, -1e-5)
        self.assertEqual(steps[3]["regime"], "compression")
        self.assertLess(steps[3]["opening_m"], 0.0)
        self.assertClose(steps[3]["opening_m"], ref["w"], 1e-8)
        self.assertClose(steps[3]["force_N"], ref["force"], 1e-8)
        self.assertClose(steps[3]["damage"], 1.0, 1e-12)
        self.assertClose(
            steps[3]["cumulative_dissipation_J"], p["gc_energy"], 1e-9
        )
        self.assertEqual(steps[3]["step_dissipation_J"], 0.0)
        self.assertClose(steps[3]["stored_energy_J"], ref["stored_energy"], 1e-8)
        self.assertClose(
            steps[3]["exact_work_J"],
            p["gc_energy"] + ref["stored_energy"], 1e-8,
        )
        self.assertEqual(steps[3]["interface"]["secant_stiffness_N_m"], 0.0)

        self.assertClose(steps[4]["opening_m"], 3e-4, 1e-10)
        self.assertClose(steps[4]["force_N"], 0.0, absolute=1e-9)
        self.assertClose(steps[4]["damage"], 1.0, 1e-12)
        self.assertClose(
            steps[4]["cumulative_dissipation_J"], p["gc_energy"], 1e-9
        )
        self.assertClose(steps[4]["exact_work_J"], p["gc_energy"], 1e-9)
        self.assertEqual(steps[4]["regime"], "rupture")

        # Opening a section of the bar at the interface leaves elastic energy
        # zero after rupture: force is zero everywhere.
        for section in steps[1]["sections"]:
            self.assertClose(section["force_N"], 0.0, absolute=1e-9)
            self.assertClose(section["stored_energy_J"], 0.0, absolute=1e-12)

    def test_single_step_jumps_across_one_and_two_thresholds(self):
        materials = [("steel", 200e9)]
        elements = [(1.0, 1e-4, "steel")]
        interface = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        p = interface_params(*interface[1:])
        compliance = 1.0 / (1e-4 * 200e9)
        p_peak_force = p["n_u"]
        d_peak = p["w0"] + compliance * p_peak_force
        self.assertLess(d_peak, p["wc"])

        soft_target = 4e-4
        self.assertGreater(soft_target, d_peak)
        self.assertLess(soft_target, p["wc"])
        steps = run_text(build_input(
            materials, elements, interface, [0.0, soft_target]
        ))
        ref = reference_solve(compliance, p, 0.0, soft_target)
        self.assertEqual(steps[1]["regime"], "softening")
        self.assertClose(steps[1]["opening_m"], ref["w"], 1e-8)
        self.assertGreater(steps[1]["opening_m"], p["w0"])
        self.assertLess(steps[1]["opening_m"], p["wc"])
        self.assertClose(steps[1]["force_N"], ref["force"], 1e-8)
        self.assertClose(
            steps[1]["damage"], ref["damage"], 1e-9
        )
        self.assertClose(
            steps[1]["cumulative_dissipation_J"],
            p["gc_energy"] * (ref["w"] - p["w0"]) / p["softening"],
            1e-8,
        )
        self.assertClose(
            steps[1]["step_dissipation_J"],
            steps[1]["cumulative_dissipation_J"], 1e-8,
        )
        self.assertClose(
            steps[1]["stored_energy_J"], ref["stored_energy"], 1e-8
        )
        self.assertClose(
            steps[1]["exact_work_J"],
            steps[1]["stored_energy_J"]
            + steps[1]["cumulative_dissipation_J"],
            1e-8,
        )
        self.assertClose(steps[1]["exact_work_J"], ref["work"], 1e-8)

        # Jump directly over both w0 and wc in one step.
        steps_both = run_text(build_input(
            materials, elements, interface, [0.0, 8e-4]
        ))
        self.assertClose(steps_both[1]["opening_m"], 8e-4, 1e-10)
        self.assertClose(steps_both[1]["force_N"], 0.0, absolute=1e-9)
        self.assertClose(steps_both[1]["damage"], 1.0, 1e-12)
        self.assertClose(
            steps_both[1]["cumulative_dissipation_J"], p["gc_energy"], 1e-9
        )
        self.assertClose(
            steps_both[1]["exact_work_J"], p["gc_energy"], 1e-9
        )
        self.assertClose(
            steps_both[1]["stored_energy_J"], 0.0, absolute=1e-12
        )
        self.assertEqual(steps_both[1]["regime"], "rupture")

    def test_heterogeneous_split_and_boundary_geometry(self):
        materials = [
            ("a", 100e9),
            ("b", 150e9),
            ("c", 210e9),
        ]
        elements = [
            (1.0, 2e-4, "a"),
            (1.5, 0.5e-4, "b"),
            (0.5, 1e-4, "c"),
        ]
        position, area, stiffness, strength, gc = (
            1.2, 0.8e-4, 2e13, 25e6, 12000.0
        )
        p = interface_params(area, stiffness, strength, gc)
        compliance = (
            1.0 / (2e-4 * 100e9)
            + 1.5 / (0.5e-4 * 150e9)
            + 0.5 / (1e-4 * 210e9)
        )
        self.assertLess(compliance * p["k_s"], 1.0)
        targets = [0.0, 3e-4, 5e-4, 2e-4, -1e-5, 6e-4]
        steps = run_text(build_input(
            materials, elements, (position, area, stiffness, strength, gc),
            targets,
        ))
        expected_positions = [0.0, 1.0, 1.2, 1.2, 2.5, 3.0]
        expected_sections = [
            (0.0, 1.0),
            (1.0, 1.2),
            (1.2, 2.5),
            (2.5, 3.0),
        ]
        wm = 0.0
        for record, target in zip(steps, targets):
            ref = reference_solve(compliance, p, wm, target)
            wm = ref["w_max"]
            self.assertEqual(len(record["sections"]), 4)
            self.assertEqual(len(record["nodes"]), 6)
            self.assertClose(record["opening_m"], ref["w"], 1e-8)
            self.assertClose(record["force_N"], ref["force"], 1e-8)
            self.assertClose(record["damage"], ref["damage"], 1e-9)
            self.assertClose(
                record["stored_energy_J"], ref["stored_energy"], 1e-8
            )
            self.assertClose(
                record["cumulative_dissipation_J"], ref["cumulative"], 1e-8
            )
            self.assertClose(record["exact_work_J"], ref["work"], 1e-8)
            self.assertEqual(record["regime"], ref["regime"])
            self.assertClose(record["interface"]["x_m"], 1.2)
            self.assertEqual(
                [round(n["x_m"], 12) for n in record["nodes"]],
                expected_positions,
            )
            self.assertEqual(
                [
                    (round(s["x_left_m"], 12), round(s["x_right_m"], 12))
                    for s in record["sections"]
                ],
                expected_sections,
            )
            # The split does not change the original reference geometry.
            for section in record["sections"]:
                self.assertGreater(section["x_right_m"], section["x_left_m"])
            self.assertAlmostEqual(
                record["nodes"][-1]["x_m"], 3.0, places=12
            )
            self.assertClose(record["nodes"][-1]["u_m"], target, 1e-9)
            self.assertClose(
                record["nodes"][3]["u_m"] - record["nodes"][2]["u_m"],
                record["opening_m"], 1e-9,
            )

        # Interface exactly on an existing node leaves three sections.
        boundary_steps = run_text(build_input(
            materials, elements, (1.0, area, stiffness, strength, gc),
            [0.0, 3e-4],
        ))
        self.assertEqual(len(boundary_steps[1]["sections"]), 3)
        self.assertEqual(
            [round(n["x_m"], 12) for n in boundary_steps[1]["nodes"]],
            [0.0, 1.0, 1.0, 2.5, 3.0],
        )
        self.assertClose(boundary_steps[1]["interface"]["x_m"], 1.0)

    def test_snapback_and_invalid_inputs_are_rejected(self):
        materials = [("steel", 200e9)]
        elements = [(1.0, 1e-4, "steel")]
        # w0 = 3e-6; C*k_s = 1 exactly with wc = 1.53e-4.
        exact_gc = 0.5 * 30e6 * 1.53e-4
        for gc in (exact_gc, 2295.0, 2000.0, 1000.0):
            text = build_input(
                materials, elements,
                (0.5, 1e-4, 1e13, 30e6, gc), [0.0, 1e-5],
            )
            self.assertRejected(text, needle="snap-back")
        # wc <= w0.
        self.assertRejected(
            build_input(
                materials, elements,
                (0.5, 1e-4, 1e13, 30e6, 20.0), [0.0],
            ),
            needle="wc",
        )
        valid = build_input(
            materials, elements,
            (0.5, 1e-4, 1e13, 30e6, 10000.0), [0.0, 1e-5],
        )
        default_iface = (0.5, 1e-4, 1e13, 30e6, 10000.0)
        cases = [
            (
                build_input([], elements, default_iface, [0.0]),
                2, "material",
            ),
            (
                build_input(materials, [], default_iface, [0.0]),
                2, "element",
            ),
            (
                valid.replace("element 1.0", "# element 1.0"),
                2, "element",
            ),
            (
                valid.replace("interface 0.5", "# interface 0.5"),
                2, "interface",
            ),
            (
                build_input(materials, elements, default_iface, []),
                2, "displacement",
            ),
            (
                "material steel 200e9\nmaterial steel 200e9\n",
                2, "twice",
            ),
            (
                build_input(
                    materials, [(1.0, 1e-4, "missing")],
                    default_iface, [0.0],
                ),
                2, "unknown material",
            ),
            (
                build_input(
                    materials, elements,
                    (0.0, 1e-4, 1e13, 30e6, 10000.0), [0.0],
                ),
                2, "position",
            ),
            (
                build_input(
                    materials, elements,
                    (1.0, 1e-4, 1e13, 30e6, 10000.0), [0.0],
                ),
                2, "position",
            ),
            (
                build_input(
                    materials, elements,
                    (2.0, 1e-4, 1e13, 30e6, 10000.0), [0.0],
                ),
                2, "position",
            ),
            (
                build_input(
                    materials, elements,
                    (0.5, 1e-4, 0.0, 30e6, 10000.0), [0.0],
                ),
                2, "stiffness",
            ),
            (
                build_input(
                    materials, elements,
                    (0.5, 1e-4, 1e13, -1.0, 10000.0), [0.0],
                ),
                2, "strength",
            ),
            (
                build_input(
                    materials, elements,
                    (0.5, 1e-4, 1e13, 30e6, 0.0), [0.0],
                ),
                2, "fracture",
            ),
            (
                build_input(
                    materials, [(1.0, -1e-4, "steel")],
                    default_iface, [0.0],
                ),
                2, "area",
            ),
            (
                valid.replace("200000000000.0", "nan"),
                2, "not finite",
            ),
            (
                valid.replace("200000000000.0", "inf"),
                2, "not finite",
            ),
            (
                valid.replace("200000000000.0", "1e-400"),
                2, "not finite",
            ),
            (
                valid.replace("material steel", "bogus steel"),
                2, "unknown keyword",
            ),
            (
                valid.replace(
                    "displacement 1e-05", "displacement 1e-05 extra"
                ),
                2, "expected",
            ),
            (
                valid + "interface 0.5 1e-4 1e13 30e6 10000.0\n",
                2, "twice",
            ),
        ]
        for text, code, needle in cases:
            self.assertRejected(text, code=code, needle=needle)

        # Unreadable file, non-UTF-8 file and wrong argument counts.
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.txt"
            bad.write_bytes(b"\xff\xfe\x00")
            result = run_raw([str(bad)])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("damage: "))
            result = run_raw([str(Path(folder) / "missing.txt")])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("damage: "))
        for args in ([], ["a", "b"]):
            result = run_raw(args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("damage: "))

        # Computation failure (overflow in the step) is exit 1 with no stdout
        # even when a previous step in the same file would have succeeded.
        failing = build_input(
            materials, elements,
            (0.5, 1e-4, 1e13, 30e6, 10000.0), [1e-5, 1e308],
        )
        self.assertRejected(failing, code=1, needle="range")

    def test_output_contract_and_python_client(self):
        for model in (
            ROOT / "examples" / "bar_damage_cycle.txt",
            ROOT / "examples" / "bar_rupture.txt",
        ):
            result = run_raw([str(model)])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.startswith("#"))
            steps = parse_output(result.stdout)
            self.assertGreaterEqual(len(steps), 2)
            for record in steps:
                self.assertGreaterEqual(record["damage"], 0.0)
                self.assertLessEqual(record["damage"], 1.0)
                self.assertGreaterEqual(record["step_dissipation_J"], 0.0)
                self.assertGreaterEqual(
                    record["cumulative_dissipation_J"], 0.0
                )
                self.assertClose(
                    record["reaction_left_N"], -record["force_N"], 1e-9
                )
                total_sections = sum(
                    s["stored_energy_J"] for s in record["sections"]
                )
                self.assertClose(
                    record["stored_energy_J"],
                    total_sections
                    + record["interface"]["stored_energy_J"],
                    1e-8,
                )
                self.assertClose(
                    record["exact_work_J"],
                    record["stored_energy_J"]
                    + record["cumulative_dissipation_J"],
                    1e-8,
                )
                self.assertClose(
                    record["interface"]["opening_m"],
                    record["opening_m"],
                    1e-12,
                )
                self.assertClose(
                    record["interface"]["force_N"],
                    record["force_N"],
                    1e-8,
                )
                self.assertClose(
                    record["nodes"][-1]["u_m"],
                    record["displacement_m"],
                    1e-12,
                )
                self.assertLessEqual(
                    record["residual_N"],
                    1e-9 * max(abs(record["force_N"]), 1.0),
                )

        # Run the reference Python client on the cycle example.
        client = ROOT / "examples" / "python_client.py"
        model = ROOT / "examples" / "bar_damage_cycle.txt"
        result = subprocess.run(
            ["python3", "-I", str(client), str(BINARY), str(model)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(len(summary["steps"]), 8)
        self.assertEqual(
            [s["regime"] for s in summary["steps"]],
            [
                "elastic", "elastic", "softening", "unloading",
                "compression", "unloading", "softening", "unloading",
            ],
        )


if __name__ == "__main__":
    unittest.main()
