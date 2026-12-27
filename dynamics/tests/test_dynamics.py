"""Black-box physical tests of the built dynamics binary, stdlib only.

The reference checks are closed-form one-degree-of-freedom Newmark
recurrences and global physical identities recomputed from the reported nodal
fields. No second finite element solver is implemented here.
"""

import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("DYNAMICS_BINARY", ROOT / "build" / "dynamics"))

STEP_FIELDS = (
    "time", "force", "reaction", "residual",
    "kinetic", "elastic", "work",
)


def run(text, *args):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "history.txt"
        path.write_text(text)
        return subprocess.run(
            [str(BINARY), *args, str(path)],
            capture_output=True, text=True, timeout=120,
        )


def build(dt, elements, forces, u0=None, v0=None):
    lines = [f"dt {dt!r}"]
    for length, area, young, density in elements:
        lines.append(
            f"element {length!r} {area!r} {young!r} {density!r}"
        )
    for force in forces:
        lines.append(f"force {force!r}")
    for index, value in enumerate(u0 or [], 1):
        lines.append(f"initial_displacement {index} {value!r}")
    for index, value in enumerate(v0 or [], 1):
        lines.append(f"initial_velocity {index} {value!r}")
    return "\n".join(lines) + "\n"


class TestCancellation(unittest.TestCase):
    def test_equal_motion_of_stiff_segment(self):
        result = run(build(.01, [(1., 1., 1., 3.), (1., 1., 1e16, 3.)],
                           [0.], [.001, .001]))
        self.assertEqual(result.returncode, 0, result.stderr)
        first = parse(result.stdout)[0]
        self.assertAlmostEqual(first["nodes"][1]["a"], -.004 / 7, delta=1e-16)
        self.assertAlmostEqual(first["nodes"][2]["a"], .002 / 7, delta=1e-16)
        self.assertAlmostEqual(first["reaction"], -.009 / 7, delta=1e-16)

    def test_nanosecond_free_step(self):
        dt = 1e-9
        result = run(build(dt, [(2., 1e-4, 2e11, 8000.)], [0., 0.], [1e-4]))
        self.assertEqual(result.returncode, 0, result.stderr)
        final = parse(result.stdout)[1]
        omega2 = 3 * 2e11 / (8000 * 2**2)
        q = omega2 * dt**2 / 4
        expected = -omega2 * 1e-4 * (1 - q) / (1 + q)
        self.assertAlmostEqual(final["nodes"][1]["a"], expected, delta=1e-9)
        self.assertLess(final["residual"], 1e-9)


def parse(output):
    steps = []
    for line in output.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            assert len(fields) == 9, fields
            record = {"index": int(fields[1])}
            for name, text in zip(STEP_FIELDS, fields[2:]):
                value = float(text)
                assert math.isfinite(value), (name, text)
                record[name] = value
            assert record["index"] == len(steps), record["index"]
            record["nodes"] = []
            record["elements"] = []
            steps.append(record)
        elif kind == "node":
            assert len(fields) == 7, fields
            assert steps, "node before step"
            step = steps[-1]
            assert int(fields[1]) == step["index"], fields
            node = {
                "index": int(fields[2]),
                "x": float(fields[3]),
                "u": float(fields[4]),
                "v": float(fields[5]),
                "a": float(fields[6]),
            }
            assert node["index"] == len(step["nodes"]), fields
            for name in ("x", "u", "v", "a"):
                assert math.isfinite(node[name]), (name, fields)
            step["nodes"].append(node)
        elif kind == "element":
            assert len(fields) == 5, fields
            assert steps, "element before step"
            step = steps[-1]
            assert int(fields[1]) == step["index"], fields
            element = {
                "index": int(fields[2]),
                "strain": float(fields[3]),
                "stress": float(fields[4]),
            }
            assert element["index"] == len(step["elements"]), fields
            assert math.isfinite(element["strain"]) and math.isfinite(element["stress"])
            step["elements"].append(element)
        else:
            raise AssertionError(f"unknown record {line!r}")
    return steps


def solve(text):
    result = run(text)
    if result.returncode != 0:
        raise AssertionError(f"exit {result.returncode}: {result.stderr!r}")
    return parse(result.stdout)


def close(got, want, rel=1e-11, absolute=0.0):
    return abs(got - want) <= rel * max(abs(got), abs(want)) + absolute


def one_dof_reference(dt, element, forces, u0, v0):
    """Independent scalar Newmark recurrence for one fixed-free element."""
    length, area, young, density = element
    stiffness = young * area / length
    total_mass = density * area * length
    mass = total_mass / 3.0
    beta = 0.25
    gamma = 0.5
    c = 1.0 / (beta * dt * dt)
    u = u0
    v = v0
    a = (forces[0] - stiffness * u) / mass
    out = [(u, v, a)]
    for force in forces[1:]:
        predicted = u + dt * v + (0.5 - beta) * dt * dt * a
        unew = (force + c * mass * predicted) / (stiffness + c * mass)
        anew = c * (unew - predicted)
        vnew = v + dt * ((1.0 - gamma) * a + gamma * anew)
        u, v, a = unew, vnew, anew
        out.append((u, v, a))
    return out, stiffness, mass


def recompute(steps, elements, forces):
    """Recompute reported fields and physical identities from the mesh."""
    n = len(elements)
    positions = [0.0]
    for length, _, _, _ in elements:
        positions.append(positions[-1] + length)
    total_mass = [density * area * length
                  for length, area, _, density in elements]
    stiffness = [young * area / length
                 for length, area, young, _ in elements]
    previous_force = None
    previous_right = None
    work = 0.0
    initial_energy = None
    for k, (step, force) in enumerate(zip(steps, forces)):
        assert step["index"] == k
        assert close(step["time"], k * (steps[1]["time"] - steps[0]["time"]) if k else 0.0,
                     rel=1e-12, absolute=1e-18)
        assert len(step["nodes"]) == n + 1
        assert len(step["elements"]) == n
        for node, x in zip(step["nodes"], positions):
            assert close(node["x"], x, rel=1e-12, absolute=1e-18)
        assert step["nodes"][0]["u"] == 0.0
        assert step["nodes"][0]["v"] == 0.0
        assert step["nodes"][0]["a"] == 0.0
        elastic = 0.0
        kinetic = 0.0
        inertia = 0.0
        for e in range(n):
            left = step["nodes"][e]
            right = step["nodes"][e + 1]
            du = right["u"] - left["u"]
            strain = du / elements[e][0]
            stress = elements[e][2] * strain
            item = step["elements"][e]
            assert close(item["strain"], strain, rel=1e-10, absolute=1e-16), (k, e)
            assert close(item["stress"], stress, rel=1e-10, absolute=1e-10), (k, e)
            elastic += 0.5 * stiffness[e] * du * du
            kinetic += (total_mass[e] / 6.0) * (
                left["v"] ** 2 + left["v"] * right["v"] + right["v"] ** 2
            )
            # Summing the element consistent-mass nodal inertia m/6 (2a_l+a_r)
            # and m/6 (a_l+2a_r) over both nodes gives m/2 (a_l+a_r).
            inertia += 0.5 * total_mass[e] * (left["a"] + right["a"])
        assert close(step["elastic"], elastic, rel=1e-10, absolute=1e-16), k
        assert close(step["kinetic"], kinetic, rel=1e-10, absolute=1e-16), k
        assert close(step["force"], force, rel=1e-12, absolute=1e-18), k
        assert close(step["reaction"] + step["force"], inertia,
                     rel=1e-9, absolute=1e-9), k
        if k == 0:
            assert step["work"] == 0.0
            initial_energy = kinetic + elastic
        else:
            right_u = step["nodes"][n]["u"]
            work += 0.5 * (previous_force + force) * (right_u - previous_right)
            assert close(step["work"], work, rel=1e-10, absolute=1e-14), k
            total = kinetic + elastic
            assert close(step["work"], total - initial_energy,
                         rel=1e-9, absolute=1e-10), k
        previous_force = force
        previous_right = step["nodes"][n]["u"]


class Base(unittest.TestCase):
    def assertClose(self, got, want, rel=1e-11, absolute=0.0, label=""):
        self.assertTrue(
            close(got, want, rel, absolute),
            f"{label}: got {got!r}, want {want!r}",
        )


class TestOneElement(Base):
    def check_one_dof(self, element, dt, forces, u0, v0):
        text = build(dt, [element], forces, [u0], [v0])
        steps = solve(text)
        reference, stiffness, mass = one_dof_reference(
            dt, element, forces, u0, v0
        )
        length, area, young, density = element
        total_mass = density * area * length
        self.assertEqual(len(steps), len(forces))
        for k, (step, (u, v, a), force) in enumerate(zip(steps, reference, forces)):
            self.assertClose(step["time"], k * dt, rel=1e-12, absolute=1e-18, label=f"step {k} time")
            node = step["nodes"][1]
            self.assertClose(node["u"], u, rel=2e-11, absolute=1e-18, label=f"step {k} u")
            self.assertClose(node["v"], v, rel=2e-11, absolute=1e-18, label=f"step {k} v")
            self.assertClose(node["a"], a, rel=2e-11, absolute=1e-14, label=f"step {k} a")
            self.assertClose(step["reaction"], total_mass / 6.0 * a - stiffness * u,
                             rel=2e-10, absolute=1e-12, label=f"step {k} reaction")
            self.assertClose(step["kinetic"], 0.5 * mass * v * v,
                             rel=2e-10, absolute=1e-18, label=f"step {k} kinetic")
            self.assertClose(step["elastic"], 0.5 * stiffness * u * u,
                             rel=2e-10, absolute=1e-18, label=f"step {k} elastic")
            self.assertClose(step["elements"][0]["stress"], young * u / length,
                             rel=2e-10, absolute=1e-12, label=f"step {k} stress")
            self.assertLess(step["residual"], 1e-9, f"step {k} residual")
            self.assertClose(step["force"], force, rel=1e-12, label=f"step {k} force")
        self.assertEqual(steps[0]["time"], 0.0)
        if all(force == 0.0 for force in forces):
            self.assertEqual(steps[0]["work"], 0.0)
            initial = steps[0]["kinetic"] + steps[0]["elastic"]
            for step in steps:
                self.assertEqual(step["work"], 0.0)
                self.assertClose(step["kinetic"] + step["elastic"], initial,
                                 rel=1e-10, absolute=1e-18, label="free energy")
        else:
            recompute(steps, [element], forces)

    def test_free_vibration_from_displacement(self):
        element = (2.0, 1.5e-3, 210e9, 7800.0)
        forces = [0.0] * 41
        self.check_one_dof(element, 1e-4, forces, 1e-4, 0.0)

    def test_free_vibration_from_velocity(self):
        element = (0.75, 4e-4, 70e9, 2700.0)
        forces = [0.0] * 31
        self.check_one_dof(element, 5e-5, forces, 0.0, -0.03)

    def test_forced_dynamic_history(self):
        element = (1.5, 2e-4, 110e9, 4500.0)
        forces = [50.0, 100.0, 80.0, -30.0, 0.0, 120.0]
        self.check_one_dof(element, 2e-4, forces, 0.0, 0.0)

    def test_forced_static_limit(self):
        element = (2.0, 1e-3, 200e9, 7000.0)
        length, area, young, _ = element
        stiffness = young * area / length
        force = 1200.0
        u0 = force / stiffness
        steps = solve(build(1e-3, [element], [force] * 5, [u0], [0.0]))
        for step in steps:
            node = step["nodes"][1]
            self.assertClose(node["u"], u0, rel=1e-12, label="static u")
            self.assertClose(node["v"], 0.0, absolute=1e-14, label="static v")
            self.assertClose(node["a"], 0.0, absolute=1e-12, label="static a")
            self.assertClose(step["reaction"], -force, rel=1e-12, label="static reaction")
            self.assertClose(step["elastic"], 0.5 * force * u0, rel=1e-12, label="static U")
            self.assertClose(step["kinetic"], 0.0, absolute=1e-15, label="static T")
            self.assertEqual(step["work"], 0.0)
            self.assertClose(step["elements"][0]["stress"], force / area,
                             rel=1e-12, label="static stress")
            self.assertLess(step["residual"], 1e-9)


class TestMultipleElements(Base):
    def test_heterogeneous_static_bar(self):
        elements = [
            (0.5, 1.0e-4, 210e9, 7800.0),
            (1.25, 2.0e-4, 70e9, 2700.0),
            (0.75, 1.5e-4, 110e9, 4500.0),
        ]
        force = 2500.0
        compliance = 0.0
        u0 = []
        for length, area, young, _ in elements:
            compliance += length / (young * area)
            u0.append(force * compliance)
        forces = [force] * 5
        steps = solve(build(1e-3, elements, forces, u0, [0.0] * 3))
        expected_elastic = 0.5 * force * force * compliance
        for step in steps:
            self.assertClose(step["reaction"], -force, rel=1e-9, label="static reaction")
            self.assertClose(step["elastic"], expected_elastic, rel=1e-9, label="static U")
            self.assertLess(step["kinetic"], 1e-9 * expected_elastic)
            self.assertLess(abs(step["work"]), 1e-9 * expected_elastic)
            for e, (length, area, young, _) in enumerate(elements):
                self.assertClose(step["elements"][e]["strain"], force / (young * area),
                                 rel=1e-9, label=f"strain {e}")
                self.assertClose(step["elements"][e]["stress"], force / area,
                                 rel=1e-9, label=f"stress {e}")
            for index, value in enumerate(u0, 1):
                self.assertClose(step["nodes"][index]["u"], value, rel=1e-9,
                                 label=f"u node {index}")
                self.assertClose(step["nodes"][index]["a"], 0.0, absolute=1e-4,
                                 label=f"a node {index}")
            self.assertLess(step["residual"], 1e-6)

    def test_heterogeneous_forced_energy_and_inertia(self):
        elements = [
            (0.8, 2.0e-4, 210e9, 7850.0),
            (1.1, 1.5e-4, 70e9, 2700.0),
            (0.6, 2.5e-4, 110e9, 4500.0),
        ]
        forces = [10.0, 25.0, -15.0, 40.0, 0.0, -30.0, 20.0]
        u0 = [1e-8, -2e-8, 5e-8]
        v0 = [1e-4, -2e-4, 3e-4]
        steps = solve(build(2e-5, elements, forces, u0, v0))
        recompute(steps, elements, forces)
        for step in steps:
            self.assertLess(step["residual"], 1e-8)
            self.assertGreaterEqual(step["kinetic"], 0.0)
            self.assertGreaterEqual(step["elastic"], 0.0)
        # The force-vs-displacement work balances kinetic plus elastic change.
        self.assertNotEqual(steps[-1]["work"], 0.0)

    def test_time_zero_and_determinism(self):
        elements = [
            (1.0, 1.0e-4, 200e9, 7800.0),
            (1.0, 1.5e-4, 100e9, 3000.0),
        ]
        text = build(1e-4, elements, [0.0, 100.0, 0.0], [1e-6, 0.0], [0.0, 0.02])
        first = run(text)
        second = run(text)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout, second.stdout)
        steps = parse(first.stdout)
        self.assertEqual(len(steps), 3)
        self.assertEqual([s["time"] for s in steps], [0.0, 1e-4, 2e-4])
        self.assertEqual(len(steps[0]["nodes"]), 3)
        self.assertEqual(len(steps[0]["elements"]), 2)


class TestInvalidInput(Base):
    def assertRejected(self, text, code=2):
        result = run(text)
        self.assertEqual(result.returncode, code,
                         f"stdout={result.stdout!r} stderr={result.stderr!r}")
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("dynamics:"), result.stderr)
        return result

    def test_invalid_inputs_are_rejected(self):
        base = "dt 0.01\nelement 1 1 10 1\nforce 0\n"
        cases = {
            "empty": "",
            "comments only": "# nothing\n\n",
            "missing dt": "element 1 1 10 1\nforce 0\n",
            "missing element": "dt 0.01\nforce 0\n",
            "missing force": "dt 0.01\nelement 1 1 10 1\n",
            "duplicate dt": "dt 0.01\ndt 0.02\nelement 1 1 10 1\nforce 0\n",
            "zero dt": "dt 0\nelement 1 1 10 1\nforce 0\n",
            "negative dt": "dt -0.1\nelement 1 1 10 1\nforce 0\n",
            "zero length": "dt 0.01\nelement 0 1 10 1\nforce 0\n",
            "negative length": "dt 0.01\nelement -1 1 10 1\nforce 0\n",
            "zero area": "dt 0.01\nelement 1 0 10 1\nforce 0\n",
            "negative area": "dt 0.01\nelement 1 -1 10 1\nforce 0\n",
            "zero E": "dt 0.01\nelement 1 1 0 1\nforce 0\n",
            "negative E": "dt 0.01\nelement 1 1 -10 1\nforce 0\n",
            "zero density": "dt 0.01\nelement 1 1 10 0\nforce 0\n",
            "negative density": "dt 0.01\nelement 1 1 10 -1\nforce 0\n",
            "unknown keyword": base + "load 1\n",
            "short dt": "dt\nelement 1 1 10 1\nforce 0\n",
            "long dt": "dt 0.01 2\nelement 1 1 10 1\nforce 0\n",
            "short element": "dt 0.01\nelement 1 1 10\nforce 0\n",
            "long element": "dt 0.01\nelement 1 1 10 1 1\nforce 0\n",
            "short force": "dt 0.01\nelement 1 1 10 1\nforce\n",
            "long force": "dt 0.01\nelement 1 1 10 1\nforce 0 1\n",
            "bad number": "dt abc\nelement 1 1 10 1\nforce 0\n",
            "nan dt": "dt nan\nelement 1 1 10 1\nforce 0\n",
            "inf force": "dt 0.01\nelement 1 1 10 1\nforce inf\n",
            "overflow parameter": "dt 0.01\nelement 1 1 1e309 1\nforce 0\n",
            "underflow force": "dt 0.01\nelement 1 1 10 1\nforce 1e-400\n",
            "node zero": base + "initial_displacement 0 1\n",
            "node beyond mesh": base + "initial_displacement 2 1\n",
            "velocity node beyond mesh": base + "initial_velocity 2 1\n",
            "negative node": base + "initial_displacement -1 1\n",
            "noninteger node": base + "initial_displacement 1.5 1\n",
            "duplicate displacement": base + "initial_displacement 1 1\ninitial_displacement 1 2\n",
            "duplicate velocity": base + "initial_velocity 1 1\ninitial_velocity 1 2\n",
            "short initial": base + "initial_displacement 1\n",
            "long initial": base + "initial_displacement 1 0 2\n",
            "nan initial": base + "initial_velocity 1 nan\n",
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertRejected(text)

    def test_comments_tabs_order_and_crlf_are_accepted(self):
        text = (
            "# initial values may precede the mesh\r\n"
            "initial_velocity\t1\t0.0 # zero speed\r\n"
            "force\t0\r\n"
            "element\t1\t1\t10\t1\r\n"
            "initial_displacement 1 0.1\r\n"
            "dt 0.01\r\n"
        )
        result = run(text)
        self.assertEqual(result.returncode, 0, result.stderr)
        steps = parse(result.stdout)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["nodes"][1]["u"], 0.1)

    def test_usage_and_missing_file(self):
        result = subprocess.run([str(BINARY)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("usage", result.stderr)
        result = run("dt 0.01\nelement 1 1 10 1\nforce 0\n", "extra")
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

    def test_computation_failures_have_no_stdout(self):
        cases = {
            "underflowing dt": "dt 1e-200\nelement 1 1 10 1\nforce 0\n",
            "overflowing stiffness": "dt 0.01\nelement 1 1e200 1e200 1\nforce 0\n",
        }
        for name, text in cases.items():
            with self.subTest(name):
                result = self.assertRejected(text, code=1)
                self.assertIn("dynamics:", result.stderr)

    def test_later_failure_keeps_stdout_empty(self):
        text = "dt 1.0\nelement 1 1 1 1\nforce 0\nforce 1e308\n"
        result = run(text)
        self.assertEqual(result.returncode, 1,
                         f"stdout={result.stdout!r} stderr={result.stderr!r}")
        self.assertEqual(result.stdout, "")
        self.assertTrue(result.stderr.startswith("dynamics:"), result.stderr)


class TestExamples(Base):
    def test_examples_run_and_parse(self):
        for name, steps_expected, elements_expected in (
            ("bar_free.txt", 5, 1),
            ("bar_forced.txt", 6, 2),
        ):
            with self.subTest(name):
                result = subprocess.run(
                    [str(BINARY), str(ROOT / "examples" / name)],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                header = [line for line in result.stdout.splitlines() if line.startswith("#")]
                self.assertTrue(any("columns step time_s" in line for line in header))
                self.assertTrue(any("columns node step node x_m" in line for line in header))
                self.assertTrue(any("columns element step element strain" in line for line in header))
                steps = parse(result.stdout)
                self.assertEqual(len(steps), steps_expected)
                self.assertEqual(len(steps[0]["elements"]), elements_expected)
                self.assertEqual(len(steps[0]["nodes"]), elements_expected + 1)
                for step in steps:
                    self.assertGreaterEqual(step["residual"], 0.0)
                    self.assertGreaterEqual(step["kinetic"], 0.0)
                    self.assertGreaterEqual(step["elastic"], 0.0)


if __name__ == "__main__":
    unittest.main()
