"""Black-box tests of the 1D quasi-static frictionless contact bar solver.

The binary under test is `build/contact MODEL_FILE`. Reference values are
independent analytical solutions of linear elastic bars in series with rigid
unilateral stops. Python standard library only.
"""

import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("CONTACT_BINARY", ROOT / "build" / "contact"))


def build_input(materials, elements, stops, steps):
    lines = []
    for name, young in materials:
        lines.append(f"material {name} {young!r}")
    for length, area, material in elements:
        lines.append(f"element {length!r} {area!r} {material}")
    for node, gap in stops:
        lines.append(f"stop {node} {gap!r}")
    for loads in steps:
        lines.append("step")
        for node, force in loads:
            lines.append(f"load {node} {force!r}")
    return "\n".join(lines) + "\n"


def run_raw(args, timeout=120):
    return subprocess.run(
        [str(BINARY), *args],
        capture_output=True, text=True, timeout=timeout,
    )


def run_text(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "contact.txt"
        path.write_text(text)
        return run_raw([str(path)])


def parse(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            assert len(fields) == 16, fields
            record = {
                "index": int(fields[1]),
                "iterations": int(fields[2]),
                "active_stops": int(fields[3]),
                "max_penetration": float(fields[4]),
                "min_gap": float(fields[5]),
                "max_complementarity": float(fields[6]),
                "max_equilibrium_residual": float(fields[7]),
                "energy_residual": float(fields[8]),
                "reaction_left": float(fields[9]),
                "total_load": float(fields[10]),
                "total_contact": float(fields[11]),
                "stored_energy": float(fields[12]),
                "load_work": float(fields[13]),
                "contact_term": float(fields[14]),
                "min_contact_force": float(fields[15]),
                "nodes": [],
                "elements": [],
                "stops": [],
            }
            for key in (
                "max_penetration", "min_gap", "max_complementarity",
                "max_equilibrium_residual", "energy_residual", "reaction_left",
                "total_load", "total_contact", "stored_energy", "load_work",
                "contact_term", "min_contact_force",
            ):
                assert math.isfinite(record[key]), (key, fields)
            steps.append(record)
        elif kind == "node":
            assert len(fields) == 5, fields
            step = int(fields[1])
            record = {
                "node": int(fields[2]),
                "x": float(fields[3]),
                "u": float(fields[4]),
            }
            assert math.isfinite(record["x"]) and math.isfinite(record["u"]), fields
            steps[step - 1]["nodes"].append(record)
        elif kind == "element":
            assert len(fields) == 7, fields
            step = int(fields[1])
            record = {
                "element": int(fields[2]),
                "strain": float(fields[3]),
                "stress": float(fields[4]),
                "force": float(fields[5]),
                "stored_energy": float(fields[6]),
            }
            for key in ("strain", "stress", "force", "stored_energy"):
                assert math.isfinite(record[key]), (key, fields)
            steps[step - 1]["elements"].append(record)
        elif kind == "stop":
            assert len(fields) == 9, fields
            step = int(fields[1])
            record = {
                "stop": int(fields[2]),
                "node": int(fields[3]),
                "gap": float(fields[4]),
                "u": float(fields[5]),
                "clearance": float(fields[6]),
                "force": float(fields[7]),
                "status": fields[8],
            }
            for key in ("gap", "u", "clearance", "force"):
                assert math.isfinite(record[key]), (key, fields)
            assert record["status"] in ("contact", "open"), fields
            assert record["force"] >= 0.0, fields
            steps[step - 1]["stops"].append(record)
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
        assert [s["stop"] for s in step["stops"]] == list(
            range(len(step["stops"]))
        ), (number, step["stops"])
    return steps


def run_ok(text):
    result = run_text(text)
    if result.returncode != 0:
        raise AssertionError(f"exit {result.returncode}: {result.stderr!r}")
    return parse(result.stdout)


class ScaleAndSyntax(unittest.TestCase):
    def test_subnormal_intermediate_product(self):
        step = run_ok("material m 3e-164\nelement 1e-160 1e-160 m\n"
                      "stop 1 0.8\nstep\nload 1 3e-164\n")[0]
        self.assertEqual(step["stops"][0]["status"], "contact")
        self.assertEqual(step["nodes"][1]["u"], .8)
        self.assertTrue(math.isclose(step["stops"][0]["force"], 6e-165, rel_tol=1e-12))
        self.assertTrue(math.isclose(step["elements"][0]["force"], 2.4e-164, rel_tol=1e-12))

    def test_attached_comments(self):
        step = run_ok("material m 1#material\nelement 1 1 m#section\n"
                      "step#first\nload 1 1#ok\n")[0]
        self.assertEqual(step["nodes"][1]["u"], 1.)


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-9, absolute=0.0, label=""):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(got), abs(want)) + absolute,
            f"{label}: got {got!r}, want {want!r}",
        )

    def check_solution(self, elements, stops, load_steps, parsed, rel=1e-8):
        """Independent diagnostics from model definitions and output u/forces."""
        n = len(elements)
        stiffness = []
        for length, area, young in elements:
            stiffness.append(young * area / length)
        self.assertEqual(len(parsed), len(load_steps))
        for s, (step, step_loads) in enumerate(zip(parsed, load_steps), 1):
            loads = [0.0] * (n + 1)
            for node, force in step_loads:
                loads[node] = force
            self.assertEqual(len(step["nodes"]), n + 1)
            self.assertEqual(len(step["elements"]), n)
            self.assertEqual(len(step["stops"]), len(stops))
            x = 0.0
            for j, node in enumerate(step["nodes"]):
                self.assertEqual(node["node"], j)
                if j > 0:
                    x += elements[j - 1][0]
                self.assertClose(node["x"], x, rel=rel, label=f"step {s} x{j}")
            u = [node["u"] for node in step["nodes"]]
            self.assertEqual(u[0], 0.0)
            self.assertEqual(step["nodes"][0]["x"], 0.0)

            force_e = []
            stored_sum = 0.0
            for e, (length, area, young) in enumerate(elements):
                record = step["elements"][e]
                du = u[e + 1] - u[e]
                strain = du / length
                stress = young * strain
                force = stiffness[e] * du
                energy = 0.5 * stiffness[e] * du * du
                force_e.append(force)
                stored_sum += energy
                self.assertClose(record["strain"], strain, rel=rel,
                                 absolute=1e-18, label=f"step {s} e{e} strain")
                self.assertClose(record["stress"], stress, rel=rel,
                                 absolute=1e-12, label=f"step {s} e{e} stress")
                self.assertClose(record["force"], force, rel=rel,
                                 absolute=1e-12, label=f"step {s} e{e} force")
                self.assertClose(record["stored_energy"], energy, rel=rel,
                                 absolute=1e-15, label=f"step {s} e{e} energy")

            lambda_node = [0.0] * (n + 1)
            contact_sum = 0.0
            contact_term = 0.0
            max_penetration = 0.0
            min_gap = 0.0
            max_comp = 0.0
            min_force = 0.0
            active_count = 0
            stop_records = step["stops"]
            for a, (node_index, gap) in enumerate(stops):
                record = stop_records[a]
                self.assertEqual(record["node"], node_index)
                self.assertClose(record["gap"], gap, label=f"step {s} stop gap")
                self.assertClose(record["u"], u[node_index], rel=rel,
                                 absolute=1e-18, label=f"step {s} stop u")
                clearance = gap - u[node_index]
                self.assertClose(record["clearance"], clearance, rel=rel,
                                 absolute=1e-18, label=f"step {s} clearance")
                self.assertGreaterEqual(
                    clearance,
                    -1e-8 * max(abs(gap), abs(u[node_index]), 1e-300),
                    f"step {s} stop {a} penetration {clearance}",
                )
                force = record["force"]
                self.assertGreaterEqual(force, 0.0)
                if record["status"] == "contact":
                    active_count += 1
                    self.assertLessEqual(
                        abs(clearance),
                        1e-8 * max(abs(gap), abs(u[node_index]), 1e-300),
                        f"step {s} contact gap {clearance}",
                    )
                else:
                    self.assertLessEqual(
                        force,
                        1e-9 * max(step["total_load"], 1.0),
                        f"step {s} open stop has force {force}",
                    )
                self.assertLessEqual(
                    abs(force * clearance),
                    1e-8 * abs(force) * max(abs(gap), abs(u[node_index]), 1e-300)
                    + 1e-15,
                    f"step {s} complementarity {force * clearance}",
                )
                lambda_node[node_index] = force
                contact_sum += force
                contact_term += force * u[node_index]
                max_penetration = max(max_penetration, max(0.0, -clearance))
                if a == 0:
                    min_gap = clearance
                    min_force = force
                else:
                    min_gap = min(min_gap, clearance)
                    min_force = min(min_force, force)
                max_comp = max(max_comp, abs(force * clearance))
            max_eq = 0.0
            for j in range(1, n + 1):
                term_left = stiffness[j - 1] * (u[j] - u[j - 1])
                term_right = stiffness[j] * (u[j] - u[j + 1]) if j < n else 0.0
                residual = term_left + term_right - loads[j] + lambda_node[j]
                scale = max(
                    abs(term_left), abs(term_right), abs(loads[j]),
                    abs(lambda_node[j]),
                )
                self.assertLessEqual(
                    abs(residual), 1e-8 * scale + 1e-15,
                    f"step {s} equilibrium node {j}: {residual}",
                )
                max_eq = max(max_eq, abs(residual))
            reaction = stiffness[0] * (u[0] - u[1]) - loads[0]
            total_load = sum(loads)
            global_residual = reaction + total_load - contact_sum
            global_scale = max(
                abs(reaction), abs(total_load), abs(contact_sum),
                sum(abs(x) for x in loads),
            )
            self.assertLessEqual(
                abs(global_residual), 1e-8 * global_scale + 1e-15,
                f"step {s} global equilibrium {global_residual}",
            )
            max_eq = max(max_eq, abs(global_residual))

            load_work = sum(loads[j] * u[j] for j in range(n + 1))
            load_abs = sum(abs(loads[j] * u[j]) for j in range(n + 1))
            contact_abs = sum(
                abs(record["force"] * record["u"]) for record in stop_records
            )
            energy_residual = 2.0 * stored_sum - load_work + contact_term
            energy_scale = 2.0 * stored_sum + load_abs + contact_abs
            self.assertLessEqual(
                abs(energy_residual), 1e-8 * energy_scale + 1e-15,
                f"step {s} energy residual {energy_residual}",
            )
            self.assertEqual(step["active_stops"], active_count)

            checks = [
                ("reaction_left", reaction, rel, 1e-9),
                ("total_load", total_load, rel, 1e-9),
                ("total_contact", contact_sum, rel, 1e-9),
                ("stored_energy", stored_sum, rel, 1e-12),
                ("load_work", load_work, rel, 1e-12),
                ("contact_term", contact_term, rel, 1e-12),
                ("max_penetration", max_penetration, rel, 1e-15),
                ("min_gap", min_gap, rel, 1e-15),
                ("max_complementarity", max_comp, rel, 1e-15),
                ("max_equilibrium_residual", max_eq, rel, 1e-12),
                ("energy_residual", energy_residual, rel, 1e-12),
                ("min_contact_force", min_force, rel, 1e-9),
            ]
            for key, wanted, rel_tol, floor in checks:
                self.assertClose(
                    step[key], wanted, rel=rel_tol, absolute=floor,
                    label=f"step {s} {key}",
                )
            self.assertGreaterEqual(step["iterations"], 1)


class TestSingleStopCycle(Base):
    def test_closure_holding_unloading_and_reopening(self):
        young = 200e9
        area = 1e-4
        length = 1.0
        k = young * area / length
        gap = 5e-5
        closure = k * gap
        loads = [0.0, 500.0, 900.0, closure, 1500.0, 2000.0, 250.0, -300.0, 0.0]
        text = build_input(
            [("steel", young)],
            [(length, area, "steel")],
            [(1, gap)],
            [[(1, f)] for f in loads],
        )
        parsed = run_ok(text)
        self.check_solution(
            [(length, area, young)], [(1, gap)],
            [[(1, f)] for f in loads], parsed,
        )
        for s, (step, force) in enumerate(zip(parsed, loads)):
            u = step["nodes"][1]["u"]
            stop = step["stops"][0]
            lam = stop["force"]
            if force < closure:
                want_u = force / k
                want_lam = 0.0
                want_status = "open"
            elif force > closure:
                want_u = gap
                want_lam = force - closure
                want_status = "contact"
            else:
                want_u = gap
                want_lam = 0.0
                want_status = None
            self.assertClose(u, want_u, rel=1e-9, absolute=1e-15,
                             label=f"step {s + 1} u")
            self.assertClose(lam, want_lam, rel=1e-9, absolute=1e-9,
                             label=f"step {s + 1} lambda")
            if want_status is not None:
                self.assertEqual(stop["status"], want_status, step)
            self.assertClose(
                step["elements"][0]["force"], k * u, rel=1e-9, absolute=1e-9,
                label=f"step {s + 1} element force",
            )
            self.assertClose(
                step["reaction_left"], -k * u, rel=1e-9, absolute=1e-9,
                label=f"step {s + 1} left reaction",
            )
            self.assertClose(
                step["stored_energy"], 0.5 * k * u * u, rel=1e-9,
                absolute=1e-12, label=f"step {s + 1} energy",
            )
        statuses = [s["stops"][0]["status"] for s in parsed]
        self.assertEqual(statuses[:3], ["open", "open", "open"])
        self.assertIn(statuses[3], ("open", "contact"))
        self.assertEqual(statuses[4:], ["contact", "contact", "open", "open",
                                        "open"])
        self.assertClose(parsed[4]["stops"][0]["force"], 500.0,
                         rel=1e-9, label="holding lambda")
        self.assertClose(parsed[5]["stops"][0]["force"], 1000.0,
                         rel=1e-9, label="holding larger lambda")
        self.assertClose(parsed[6]["nodes"][1]["u"], 250.0 / k,
                         rel=1e-9, label="reopened u")
        self.assertEqual(parsed[6]["active_stops"], 0)


class TestTwoContacts(Base):
    def test_sequential_two_contacts_and_release(self):
        young = 100e9
        area = 1e-4
        length = 1.0
        k = young * area / length
        gap = 1e-6
        kg = k * gap
        forces = [0.0, 2.0, 6.0, 15.0, 6.0, 2.0, -5.0]
        steps_loads = [[(1, f), (2, f)] for f in forces]
        text = build_input(
            [("alloy", young)],
            [(length, area, "alloy"), (length, area, "alloy")],
            [(1, gap), (2, gap)],
            steps_loads,
        )
        parsed = run_ok(text)
        elements = [(length, area, young), (length, area, young)]
        stops = [(1, gap), (2, gap)]
        self.check_solution(elements, stops, steps_loads, parsed)
        statuses = []
        for s, (step, force) in enumerate(zip(parsed, forces), 1):
            u1 = step["nodes"][1]["u"]
            u2 = step["nodes"][2]["u"]
            lam1 = step["stops"][0]["force"]
            lam2 = step["stops"][1]["force"]
            if force < kg / 3.0:
                want_u1 = 2.0 * force / k
                want_u2 = 3.0 * force / k
                want_lam1 = 0.0
                want_lam2 = 0.0
                want_status = ("open", "open")
            elif force < kg:
                want_u2 = gap
                want_u1 = (gap + force / k) / 2.0
                want_lam1 = 0.0
                want_lam2 = 1.5 * force - 0.5 * kg
                want_status = ("open", "contact")
            else:
                want_u1 = gap
                want_u2 = gap
                want_lam1 = force - kg
                want_lam2 = force
                want_status = ("contact", "contact")
            self.assertClose(u1, want_u1, rel=1e-9, absolute=1e-15,
                             label=f"step {s} u1")
            self.assertClose(u2, want_u2, rel=1e-9, absolute=1e-15,
                             label=f"step {s} u2")
            self.assertClose(lam1, want_lam1, rel=1e-9, absolute=1e-9,
                             label=f"step {s} lambda1")
            self.assertClose(lam2, want_lam2, rel=1e-9, absolute=1e-9,
                             label=f"step {s} lambda2")
            got_status = (step["stops"][0]["status"],
                          step["stops"][1]["status"])
            self.assertEqual(got_status, want_status, f"step {s}")
            statuses.append(got_status)
            self.assertClose(
                step["reaction_left"], -k * u1,
                rel=1e-9, absolute=1e-9, label=f"step {s} reaction",
            )
            self.assertClose(
                step["total_contact"], lam1 + lam2, rel=1e-9,
                absolute=1e-9, label=f"step {s} total contact",
            )
        self.assertEqual(statuses, [
            ("open", "open"),
            ("open", "open"),
            ("open", "contact"),
            ("contact", "contact"),
            ("open", "contact"),
            ("open", "open"),
            ("open", "open"),
        ])
        self.assertClose(parsed[2]["stops"][1]["force"], 4.0, rel=1e-9,
                         label="F=6 node2 lambda")
        self.assertClose(parsed[3]["stops"][0]["force"], 5.0, rel=1e-9,
                         label="F=15 node1 lambda")
        self.assertClose(parsed[3]["stops"][1]["force"], 15.0, rel=1e-9,
                         label="F=15 node2 lambda")
        self.assertClose(parsed[3]["total_contact"], 20.0, rel=1e-9,
                         label="F=15 total contact")


class TestHeterogeneousSections(Base):
    def test_heterogeneous_bar_with_interior_stop(self):
        elements = [
            (0.5, 2e-4, 70e9),
            (1.2, 1e-4, 210e9),
        ]
        k0 = 70e9 * 2e-4 / 0.5
        k1 = 210e9 * 1e-4 / 1.2
        gap = 1e-4
        closure = k0 * gap
        load_steps = [
            [(1, 1000.0), (2, 500.0)],
            [(1, 1500.0), (2, 2000.0)],
            [(1, 500.0), (2, 1000.0)],
            [(1, -500.0), (2, 100.0)],
        ]
        text = build_input(
            [("aluminium", 70e9), ("steel", 210e9)],
            [
                (elements[0][0], elements[0][1], "aluminium"),
                (elements[1][0], elements[1][1], "steel"),
            ],
            [(1, gap)],
            load_steps,
        )
        parsed = run_ok(text)
        self.check_solution(elements, [(1, gap)], load_steps, parsed)
        for s, (step, loads) in enumerate(zip(parsed, load_steps), 1):
            f1 = dict(loads)[1]
            f2 = dict(loads)[2]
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
            self.assertClose(step["nodes"][1]["u"], u1, rel=1e-9,
                             absolute=1e-15, label=f"step {s} u1")
            self.assertClose(step["nodes"][2]["u"], u2, rel=1e-9,
                             absolute=1e-15, label=f"step {s} u2")
            self.assertClose(step["stops"][0]["force"], lam, rel=1e-9,
                             absolute=1e-9, label=f"step {s} lambda")
            self.assertEqual(step["stops"][0]["status"], status)
            self.assertClose(
                step["elements"][0]["force"], k0 * u1, rel=1e-9,
                absolute=1e-9, label=f"step {s} element 0 force",
            )
            self.assertClose(
                step["elements"][1]["force"], k1 * (u2 - u1), rel=1e-9,
                absolute=1e-9, label=f"step {s} element 1 force",
            )
            self.assertClose(
                step["elements"][0]["strain"], u1 / elements[0][0],
                rel=1e-9, label=f"step {s} element 0 strain",
            )
            self.assertClose(
                step["elements"][1]["strain"],
                (u2 - u1) / elements[1][0],
                rel=1e-9, label=f"step {s} element 1 strain",
            )
        self.assertClose(parsed[1]["stops"][0]["force"], 700.0,
                         rel=1e-9, label="heterogeneous lambda")


class TestExamplesAndCli(Base):
    def test_examples_run_and_verify(self):
        cases = [
            (
                ROOT / "examples" / "closure_cycle.txt",
                [(1.0, 1e-4, 200e9)], [(1, 5e-5)],
                [[(1, f)] for f in [0.0, 500.0, 1500.0, 2000.0, 250.0, -300.0]],
            ),
            (
                ROOT / "examples" / "two_contacts.txt",
                [(1.0, 1e-4, 100e9), (1.0, 1e-4, 100e9)],
                [(1, 1e-6), (2, 1e-6)],
                [[(1, f), (2, f)] for f in [0.0, 2.0, 6.0, 15.0, 6.0, 2.0, -5.0]],
            ),
            (
                ROOT / "examples" / "heterogeneous_cycle.txt",
                [(0.5, 2e-4, 70e9), (1.2, 1e-4, 210e9)],
                [(1, 1e-4)],
                [
                    [(1, 1000.0), (2, 500.0)],
                    [(1, 1500.0), (2, 2000.0)],
                    [(1, 500.0), (2, 1000.0)],
                    [(1, -500.0), (2, 100.0)],
                ],
            ),
        ]
        for path, elements, stops, load_steps in cases:
            with self.subTest(path=path.name):
                result = run_raw([str(path)])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("# columns step", result.stdout)
                self.assertIn("# columns stop", result.stdout)
                parsed = parse(result.stdout)
                self.check_solution(elements, stops, load_steps, parsed)

    def test_empty_step_and_node_zero_load_and_determinism(self):
        text = (
            "material m 1e9\n"
            "element 1.0 1e-4 m\n"
            "stop 1 1e-4\n"
            "step\n"
            "step\n"
            "load 0 250.0\n"
        )
        first = run_text(text)
        self.assertEqual(first.returncode, 0, first.stderr)
        second = run_text(text)
        self.assertEqual(first.stdout, second.stdout)
        parsed = parse(first.stdout)
        self.assertEqual(len(parsed), 2)
        zero = parsed[0]
        self.assertEqual(zero["nodes"][1]["u"], 0.0)
        self.assertEqual(zero["stops"][0]["status"], "open")
        loaded = parsed[1]
        self.assertEqual(loaded["nodes"][1]["u"], 0.0)
        self.assertEqual(loaded["reaction_left"], -250.0)
        self.assertClose(loaded["total_load"], 250.0, rel=1e-9)
        self.assertClose(loaded["reaction_left"] + loaded["total_load"]
                         - loaded["total_contact"], 0.0, absolute=1e-12)
        self.check_solution(
            [(1.0, 1e-4, 1e9)], [(1, 1e-4)],
            [[], [(0, 250.0)]], parsed,
        )

    def test_usage_missing_file_and_utf8(self):
        result = run_raw([])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("usage", result.stderr)
        result = run_raw(["a", "b"])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("usage", result.stderr)
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.txt"
            result = run_raw([str(missing)])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("contact:"))
            self.assertIn("cannot read", result.stderr)
            bad = Path(folder) / "bad.txt"
            bad.write_bytes(b"\xff\xfe")
            result = run_raw([str(bad)])
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr.startswith("contact:"))
            self.assertIn("UTF-8", result.stderr)


class TestInvalidInput(Base):
    def assertRejected(self, text, code=2):
        result = run_text(text)
        self.assertEqual(
            result.returncode, code,
            f"stdout={result.stdout!r} stderr={result.stderr!r}",
        )
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("contact:"), result.stderr)
        return result

    def test_malformed_models_are_rejected(self):
        good_mat = "material m 200e9\n"
        good_el = "element 1.0 1e-4 m\n"
        good_step = "step\n"
        cases = {
            "empty": "",
            "comments only": "# nothing\n\n",
            "missing material": good_el + good_step,
            "missing element": good_mat + good_step,
            "missing step": good_mat + good_el,
            "duplicate material": good_mat + "material m 70e9\n" + good_el + good_step,
            "unknown material": good_mat + "element 1 1e-4 other\n" + good_step,
            "zero E": "material m 0\n" + good_el + good_step,
            "negative E": "material m -200\n" + good_el + good_step,
            "nan E": "material m nan\n" + good_el + good_step,
            "inf E": "material m inf\n" + good_el + good_step,
            "overflow E": "material m 1e309\n" + good_el + good_step,
            "underflow E": "material m 1e-400\n" + good_el + good_step,
            "bad E number": "material m abc\n" + good_el + good_step,
            "material after step": good_mat + good_el + good_step + "material x 1\n",
            "element after step": good_mat + good_step + good_el,
            "stop after step": good_mat + good_el + good_step + "stop 1 0\n",
            "stop node zero": good_mat + good_el + "stop 0 0\n" + good_step,
            "stop node beyond n": good_mat + good_el + "stop 2 0\n" + good_step,
            "stop node not number": good_mat + good_el + "stop x 0\n" + good_step,
            "stop node overflow": good_mat + good_el
                + "stop 18446744073709551616 0\n" + good_step,
            "negative gap": good_mat + good_el + "stop 1 -1e-5\n" + good_step,
            "nan gap": good_mat + good_el + "stop 1 nan\n" + good_step,
            "inf gap": good_mat + good_el + "stop 1 inf\n" + good_step,
            "underflow gap": good_mat + good_el + "stop 1 1e-400\n" + good_step,
            "duplicate stop": good_mat + good_el
                + "stop 1 0\nstop 1 1e-5\n" + good_step,
            "zero length": good_mat + "element 0 1e-4 m\n" + good_step,
            "negative length": good_mat + "element -1 1e-4 m\n" + good_step,
            "zero area": good_mat + "element 1 0 m\n" + good_step,
            "negative area": good_mat + "element 1 -1e-4 m\n" + good_step,
            "nan length": good_mat + "element nan 1e-4 m\n" + good_step,
            "inf area": good_mat + "element 1 inf m\n" + good_step,
            "bad length number": good_mat + "element x 1e-4 m\n" + good_step,
            "unknown keyword": good_mat + good_el + "force 1\n" + good_step,
            "short material": "material m\n" + good_el + good_step,
            "long material": "material m 200 1\n" + good_el + good_step,
            "short element": good_mat + "element 1 1e-4\n" + good_step,
            "long element": good_mat + "element 1 1e-4 m 2\n" + good_step,
            "short stop": good_mat + good_el + "stop 1\n" + good_step,
            "long stop": good_mat + good_el + "stop 1 0 2\n" + good_step,
            "step with argument": good_mat + good_el + "step 1\n",
            "load before step": good_mat + good_el + "load 1 10\n" + good_step,
            "short load": good_mat + good_el + good_step + "load 1\n",
            "long load": good_mat + good_el + good_step + "load 1 2 3\n",
            "duplicate load": good_mat + good_el + good_step
                + "load 1 2\nload 1 3\n",
            "load node beyond n": good_mat + good_el + good_step + "load 2 1\n",
            "load bad number": good_mat + good_el + good_step + "load 1 abc\n",
            "load nan": good_mat + good_el + good_step + "load 1 nan\n",
            "load inf": good_mat + good_el + good_step + "load 1 inf\n",
            "load underflow": good_mat + good_el + good_step + "load 1 1e-400\n",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                self.assertRejected(text)

    def test_comments_tabs_crlf_and_arbitrary_order_before_step(self):
        text = (
            "# comments and CRLF\r\n"
            "step\r\n"
            "load\t1\t10\r\n"
        )
        # Structural lines cannot come after a step, so this is rejected.
        self.assertRejected(text)
        text = (
            "element\t1\t1e-4\tlate\r\n"
            "stop 1 0 # gap zero\r\n"
            "material late 100e9 # declares late\r\n"
            "step # empty\r\n"
            "step\r\n"
            "load\t1\t10 # load\r\n"
        )
        parsed = run_ok(text)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["active_stops"], 0)
        self.assertEqual(parsed[1]["stops"][0]["status"], "contact")
        self.assertClose(parsed[1]["stops"][0]["force"], 10.0, rel=1e-9)

    def test_element_and_step_limits(self):
        too_many_elements = "material m 1\n" + "".join(
            "element 1 1 m\n" for _ in range(100001)
        ) + "step\n"
        result = self.assertRejected(too_many_elements)
        self.assertIn("more than 100000 elements", result.stderr)
        too_many_steps = "material m 1\n" + "element 1 1 m\n" + "step\n" * 100001
        result = self.assertRejected(too_many_steps)
        self.assertIn("more than 100000 steps", result.stderr)


class TestComputeFailure(Base):
    def assertFailed(self, text):
        result = run_text(text)
        self.assertEqual(result.returncode, 1,
                         f"stdout={result.stdout!r} stderr={result.stderr!r}")
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("contact:"), result.stderr)
        return result

    def test_unrepresentable_stiffness_fails(self):
        result = self.assertFailed(
            "material m 1e200\n"
            "element 1 1e200 m\n"
            "step\n"
        )
        self.assertIn("stiffness", result.stderr)
        result = self.assertFailed(
            "material m 1e-200\n"
            "element 1 1e-200 m\n"
            "step\n"
        )
        self.assertIn("stiffness", result.stderr)

    def test_energy_overflow_fails_and_late_failure_is_atomic(self):
        text = (
            "material m 1\n"
            "element 1 1 m\n"
            "step\n"
            "load 1 1e308\n"
        )
        result = self.assertFailed(text)
        self.assertIn("step 1", result.stderr)
        self.assertIn("stored energy", result.stderr)
        text = (
            "material m 1\n"
            "element 1 1 m\n"
            "step\n"
            "load 1 0\n"
            "step\n"
            "load 1 1e308\n"
        )
        result = self.assertFailed(text)
        self.assertIn("step 2", result.stderr)
        self.assertIn("stored energy", result.stderr)


if __name__ == "__main__":
    unittest.main()
