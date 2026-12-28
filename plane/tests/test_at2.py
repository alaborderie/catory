"""Black-box checks for the isotropic AT2 plane-stress path."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("PLANE_BINARY", ROOT / "build" / "plane"))
STRIP = (ROOT / "examples" / "at2_strip.txt").read_text()
LAW = "at2 0.00001 0.1 0.0001"


def solve(text, *flags):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "model.txt"
        source.write_text(text)
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            result = subprocess.run([str(BINARY), *flags, str(source)], stdout=out,
                                    stderr=err, timeout=5)
            out.seek(0)
            err.seek(0)
            return result.returncode, out.read(65536).decode(), err.read(65536).decode()


class At2Tests(unittest.TestCase):
    def test_bad_law_or_seed(self):
        for line in ("at2 0 1 0.1", "at2 1 -1 0.1", "at2 1 1 0", "at2 1 1 1",
                     "at2 1 1 2", "at2 1 1", "at2_crack 2", LAW + "\n" + LAW,
                     LAW + "\nat2_crack 10", LAW + "\nat2_crack 1\nat2_crack 1",
                     LAW + "\nplastic 2 3", LAW + "\nhyperelastic",
                     LAW + "\nmazars 1 1 1 1 1", LAW + "\nexpansion 1 0",
                     LAW + "\nfriction 2 0 0.5"):
            with self.subTest(line=line):
                code, out, err = solve(STRIP.replace(LAW, line))
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn("at2", err)
                self.assertNotIn("unavailable", err)

    def test_strip_loading_unloading(self):
        # Recover the state at each accepted fraction using independent prefixes.
        # Uniform strain makes the gradient zero and reduces the phase problem
        # to (Gc/ell + 2(1-eta)H)d = 2(1-eta)H, subject to irreversibility.
        fractions = [0.5, 1.0, 0.35, 0.0, 0.8]
        base = STRIP.split("fractions ")[0]
        eta = 1e-4
        damage = 0.0
        for index, fraction in enumerate(fractions):
            strain = 0.0003 * fraction
            drive = (1 - eta) * 1000 * strain**2
            damage = max(damage, drive / (drive + 1e-5 / 0.1))
            stress = (eta + (1 - eta) * (1 - damage)**2) * 1000 * strain
            text = base + "fractions " + " ".join(map(str, fractions[:index+1])) + "\n"
            for flags in ((), ("--direct",)):
                with self.subTest(fraction=fraction, flags=flags):
                    code, out, err = solve(text, *flags)
                    self.assertEqual(code, 0, err)
                    nodes = [s.split() for s in out.splitlines() if s.startswith("node ")]
                    elements = [s.split() for s in out.splitlines() if s.startswith("element ")]
                    self.assertEqual(len(nodes), 9)
                    self.assertEqual(len(elements), 8)
                    right = sum(float(r[6]) for r in nodes if r[1] in ("3", "6", "9"))
                    self.assertAlmostEqual(right, 0.02 * stress, delta=1e-9)
                    for r in elements:
                        self.assertAlmostEqual(float(r[2]), stress, delta=1e-8)
                        self.assertAlmostEqual(float(r[3]), 0, delta=1e-8)
                        self.assertAlmostEqual(float(r[4]), 0, delta=1e-8)

    def test_energy_history(self):
        code, out, err = solve(STRIP)
        self.assertEqual(code, 0, err)
        rows = [s.split() for s in out.splitlines() if s.startswith("at2_")]
        steps = [r for r in rows if r[0] == "at2_step"]
        self.assertEqual([float(r[2]) for r in steps], [0.5, 1, 0.35, 0, 0.8])
        damage = 0.0
        for index, row in enumerate(steps, 1):
            self.assertEqual(int(row[1]), index)
            nodes = [r for r in rows if r[:2] == ["at2_node", str(index)]]
            elements = [r for r in rows if r[:2] == ["at2_element", str(index)]]
            self.assertEqual(len(nodes), 9)
            self.assertEqual(len(elements), 8)
            strain = 0.0003 * float(row[2])
            h = 500 * strain**2
            drive = 2 * (1 - 1e-4) * h
            damage = max(damage, drive / (drive + 1e-4))
            g = 1e-4 + (1 - 1e-4) * (1 - damage)**2
            for node in nodes:
                self.assertAlmostEqual(float(node[3]), damage, delta=1e-8)
            for element in elements:
                self.assertAlmostEqual(float(element[3]), g, delta=1e-8)
            reaction = sum(float(n[6]) for n in nodes if n[2] in ("3", "6", "9"))
            self.assertAlmostEqual(reaction, 0.02 * g * 1000 * strain, delta=1e-9)
            elastic = 0.02 * h * g
            fracture = 0.02 * 0.5 * 1e-4 * damage**2
            self.assertLessEqual(float(row[6]), 1e-9)
            self.assertLessEqual(float(row[7]), 1e-9)
            for got, want in zip(map(float, row[8:]), (elastic, fracture, elastic + fracture), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-14)

    def test_force_driven_triangle(self):
        text = """thickness 0.1
material 1000 0
at2 1 0.1 0.001
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 1 y 0
fix 2 y 0
fix 3 x 0
fix 3 y 0
force 2 x 0.05
"""
        for flags in ((), ("--direct",)):
            code, out, err = solve(text, *flags)
            self.assertEqual(code, 0, err)
            rows = [s.split() for s in out.splitlines() if s.startswith("at2_node ")]
            self.assertEqual(len(rows), 3)
            strain = float(rows[1][4])
            drive = 0.999 * 1000 * strain**2
            damage = drive / (drive + 10)
            g = 0.001 + 0.999 * (1 - damage)**2
            self.assertAlmostEqual(float(rows[0][6]), -0.05, delta=1e-10)
            self.assertAlmostEqual(50 * g * strain, 0.05, delta=1e-10)
            for row in rows:
                self.assertAlmostEqual(float(row[3]), damage, delta=1e-12)

    def test_seeded_strip_energy_and_irreversibility(self):
        text = "at2_crack 2\n" + STRIP
        paths = []
        for flags in ((), ("--direct",)):
            code, out, err = solve(text, *flags)
            self.assertEqual(code, 0, err)
            rows = [s.split() for s in out.splitlines()]
            old = [0.0] * 9
            old[1] = 1.0
            path = []
            for step in range(1, 6):
                records = [r for r in rows if r[:2] == ["at2_node", str(step)]]
                damage = [float(r[3]) for r in records]
                self.assertEqual(len(damage), 9)
                self.assertEqual(damage[1], 1)
                self.assertTrue(all(lo <= d <= 1 for lo, d in zip(old, damage)))
                summary, = [r for r in rows if r[:2] == ["at2_step", str(step)]]
                # Linear equilibrium at fixed damage gives 2 U = u dot R.
                work = sum(float(r[4])*float(r[6]) + float(r[5])*float(r[7]) for r in records)
                self.assertAlmostEqual(work, 2 * float(summary[8]), delta=1e-14)
                # Each right triangle has legs 0.5 and 0.1. Integrate d²
                # by exact midpoint quadrature on its three edges.
                fracture = 0.0
                for corner in (0, 1, 3, 4):
                    for i, j, k in ((1, 0, 4), (3, 4, 0)):
                        a, b, c = (damage[corner + m] for m in (i, j, k))
                        mean_square = ((a+b)**2 + (b+c)**2 + (c+a)**2) / 12
                        grad_square = ((a-b)/0.5)**2 + ((a-c)/0.1)**2
                        fracture += 0.025 * 0.1 * 0.5e-5 * (mean_square/0.1 + 0.1*grad_square)
                self.assertAlmostEqual(fracture, float(summary[9]), delta=1e-17)
                path.append(damage)
                old = damage
            self.assertGreater(path[1][4], path[0][4] + 0.1)
            self.assertEqual(path[1], path[3])
            paths.append(path)
        for pcg, direct in zip(*paths):
            for a, b in zip(pcg, direct):
                self.assertAlmostEqual(a, b, delta=1e-9)

    def test_unrepresentable_physical_fields_fail_without_partial_history(self):
        for thickness, young, law, load in (
            ("1e200", "1", "at2 1e-300 1 0.5", "fix 2 x 1e-170"),
            ("1e200", "1", "at2 1 1 1e-200", "fix 2 x 1e-130\nat2_crack 1\nat2_crack 2\nat2_crack 3"),
            ("1e-150", "1e-150", "at2 1e150 1 0.5", "force 2 x 1e-200\nfractions 1e-130"),
            ("1", "1", "at2 1 1 0.5", "fix 2 x 1e-10\nfractions 1 1e-300"),
        ):
            text = f"""thickness {thickness}
material {young} 0
{law}
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 1 y 0
fix 2 y 0
fix 3 x 0
fix 3 y 0
{load}
"""
            for flags in ((), ("--direct",)):
                with self.subTest(load=load, flags=flags):
                    code, out, err = solve(text, *flags)
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn("range", err)

    def test_rigid_rotation_cannot_hide_small_normal_stress(self):
        for rotation in ("0", "0.01"):
            for extension in ("0", "1e-26"):
                text = f"""thickness 1e300
material 1e-300 0
at2 1e-300 1 0.5
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 1 y 0
fix 2 y {rotation}
fix 2 x {extension}
fix 3 x -{rotation}
fix 3 y 0
"""
                for flags in ((), ("--direct",)):
                    with self.subTest(rotation=rotation, extension=extension, flags=flags):
                        code, out, err = solve(text, *flags)
                        if extension == "0":
                            self.assertEqual(code, 0, err)
                            step, = [s for s in out.splitlines() if s.startswith("at2_step ")]
                            self.assertEqual(float(step.split()[-1]), 0.0)
                        else:
                            self.assertEqual(code, 1)
                            self.assertEqual(out, "")
                            self.assertIn("range", err)

    def test_permuted_rotation_with_small_extension(self):
        for order in ("1 2 3", "2 3 1", "3 1 2", "1 3 2", "3 2 1", "2 1 3"):
            for rotation in ("0", "0.01"):
                for flags in ((), ("--direct",)):
                    with self.subTest(order=order, rotation=rotation, flags=flags):
                        text = f"""thickness 1
material 1 0
at2 5e-53 1 0.5
node 1 0 0
node 2 1 0
node 3 0 1
element 1 {order}
fix 1 x 0
fix 1 y 0
fix 2 y {rotation}
fix 2 x 1e-26
fix 3 x -{rotation}
fix 3 y 0
"""
                        code, out, err = solve(text, *flags)
                        self.assertEqual(code, 0, err)
                        step, = [s.split() for s in out.splitlines() if s.startswith("at2_step ")]
                        self.assertAlmostEqual(float(step[-1]) / 1.875e-53, 1, delta=1e-10)
                        nodes = [s.split() for s in out.splitlines() if s.startswith("at2_node ")]
                        self.assertEqual(len(nodes), 3)
                        for node in nodes:
                            self.assertAlmostEqual(float(node[3]), 0.5, delta=1e-9)
                        tiny = text.replace("thickness 1\nmaterial 1 0", "thickness 1e300\nmaterial 1e-300 0")
                        code, out, err = solve(tiny.replace("5e-53", "1e-300"), *flags)
                        self.assertEqual(code, 1)
                        self.assertEqual(out, "")
                        self.assertIn("range", err)

    def test_free_extension_is_invariant_under_rotation(self):
        # At zero Poisson ratio the vertical extension changes the damage
        # and energy but leaves the horizontal equilibrium q = 2a/3 intact.
        cases = (("0", "0", "5e-27"), ("0.01", "0", "5e-27"),
                 ("0", "1e-10", "5e5"), ("0.01", "1e-10", "5e5"))
        for rotation, transverse, gc in cases:
            for flags in ((), ("--direct",)):
                with self.subTest(rotation=rotation, transverse=transverse, flags=flags):
                    text = f"""thickness 1
material 1e26 0
at2 {gc} 1 0.5
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 y 0
fix 2 y {rotation}
fix 2 x 1e-26
fix 3 x -{rotation}
fix 3 y {transverse}
"""
                    code, out, err = solve(text, *flags)
                    self.assertEqual(code, 0, err)
                    node, = [s.split() for s in out.splitlines() if s.startswith("at2_node 1 1 ")]
                    step, = [s.split() for s in out.splitlines() if s.startswith("at2_step ")]
                    self.assertAlmostEqual(float(node[4]) / 1e-26, 2/3, delta=1e-10)
                    self.assertAlmostEqual(float(node[3]), 0.25 if transverse == "0" else 0.5, delta=1e-9)
                    self.assertLess(abs(float(node[6])), 1e-10)
                    expected = 35e-27 / 48 if transverse == "0" else 187500.0
                    self.assertAlmostEqual(float(step[-1]) / expected, 1, delta=1e-10)
