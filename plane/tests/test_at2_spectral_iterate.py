"""Iterate correction regressions: relative strain and representability constraints."""

import math
import unittest

from test_at2 import solve

COORDS = ((0., 0.), (1., 0.), (2., 0.), (0., 0.2), (1., 0.2), (2., 0.2))
STRIP = """thickness 0.1
material 30e9 0
at2_spectral 996.09375 0.1 0.00390625
node 1 0 0
node 2 1 0
node 3 2 0
node 4 0 0.2
node 5 1 0.2
node 6 2 0.2
element 1 1 2 5
element 2 1 5 4
element 3 2 3 6
element 4 2 6 5
"""


def translated_patch(shift_x, shift_y):
    lines = [STRIP]
    for node, (x, y) in enumerate(COORDS, 1):
        ux = shift_x + 0.00025 * x
        uy = shift_y + 0.0 * y
        lines.append(f"fix {node} x {ux!r}\n")
        lines.append(f"fix {node} y {uy!r}\n")
    return "".join(lines)


def records(output, prefix):
    return [line.split() for line in output.splitlines() if line.startswith(prefix)]


class SpectralIterate(unittest.TestCase):
    def test_representable_rigid_translation_preserves_fields(self):
        base_text = translated_patch(0.0, 0.0)
        shifted_texts = {
            "ux_1m": translated_patch(1.0, 0.0),
            "uy_1m": translated_patch(0.0, 1.0),
        }
        for flags in ((), ("--direct",)):
            with self.subTest(flags=flags, shift="base"):
                code, out, err = solve(base_text, *flags)
                self.assertEqual(code, 0, err)
                base_out = out
            base_nodes = records(base_out, "at2_node ")
            base_elements = records(base_out, "at2_element ")
            base_step = records(base_out, "at2_step ")[0]
            reaction_scale = max(
                max(abs(float(row[6])), abs(float(row[7])))
                for row in base_nodes
            )
            stress_scale = max(
                max(map(float, row[3:]))
                for row in records(base_out, "element ")
            )
            self.assertGreater(reaction_scale, 0.0)
            for name, text in shifted_texts.items():
                with self.subTest(flags=flags, shift=name):
                    code, out, err = solve(text, *flags)
                    self.assertEqual(code, 0, err)
                    nodes = records(out, "at2_node ")
                    elements = records(out, "at2_element ")
                    step = records(out, "at2_step ")[0]
                    self.assertEqual(len(nodes), len(base_nodes))
                    self.assertEqual(len(nodes), len(COORDS))
                    self.assertEqual(len(elements), len(base_elements))
                    for got, want, (x, _y) in zip(nodes, base_nodes, COORDS, strict=True):
                        self.assertAlmostEqual(
                            float(got[3]), float(want[3]), delta=1e-9,
                        )
                        for axis in (6, 7):
                            self.assertLessEqual(
                                abs(float(got[axis]) - float(want[axis])),
                                1e-9 * reaction_scale,
                            )
                        # The prescribed displacement still carries the
                        # requested rigid translation.
                        if name == "ux_1m":
                            self.assertAlmostEqual(
                                float(got[4]), 1.0 + 0.00025 * x, delta=1e-15,
                            )
                        else:
                            self.assertAlmostEqual(
                                float(got[5]), 1.0, delta=1e-15,
                            )
                    for got, want in zip(elements, base_elements, strict=True):
                        self.assertAlmostEqual(
                            float(got[3]), float(want[3]), delta=1e-9,
                        )
                    for idx in (8, 9, 10):
                        self.assertLessEqual(
                            abs(float(step[idx]) - float(base_step[idx])),
                            1e-9 * max(abs(float(base_step[idx])), 1.0),
                        )
                    base_stress_records = records(base_out, "element ")
                    stress_records = records(out, "element ")
                    self.assertEqual(len(stress_records), len(base_stress_records))
                    for got, want in zip(stress_records, base_stress_records, strict=True):
                        for axis in range(2, 6):
                            self.assertLessEqual(
                                abs(float(got[axis]) - float(want[axis])),
                                1e-8 * stress_scale,
                            )

    def test_weak_transverse_load_keeps_axial_dofs_frozen(self):
        text = STRIP.replace(
            "at2_spectral 996.09375", "at2_spectral 1e200"
        ) + (
            "fix 1 x 0\n"
            "fix 1 y 0\n"
            "fix 4 x 0\n"
            "fix 3 x 0.0005\n"
            "fix 6 x 0.0005\n"
            "force 2 y 1e-11\n"
        )
        axial_ulp = math.ulp(0.00025)
        self.assertGreater(axial_ulp, 5e-20)
        for flags in ((), ("--direct",)):
            with self.subTest(flags=flags):
                code, out, err = solve(text, *flags)
                self.assertEqual(code, 0, err)
                step = records(out, "at2_step ")[0]
                self.assertLessEqual(float(step[6]), 1e-10)
                self.assertLessEqual(float(step[7]), 1e-9)
                for row in records(out, "at2_element "):
                    self.assertEqual(float(row[3]), 1.0)
                nodes = {int(row[2]): row for row in records(out, "at2_node ")}
                # Free axial coordinates 2 and 5 hold the exact binary64
                # values they started from: the coupled correction is below
                # half an axial ulp and is rounded away.
                self.assertEqual(float(nodes[2][4]), 0.00025)
                self.assertEqual(float(nodes[5][4]), 0.00025)
                for node in (2, 5):
                    uy = abs(float(nodes[node][5]))
                    self.assertGreater(uy, 0.0)
                    self.assertLess(uy, axial_ulp)
                self.assertLess(abs(float(nodes[2][5])), 4e-20)
                # The applied transverse force is balanced on the free DOF.
                self.assertLessEqual(abs(float(nodes[2][7])), 1e-20)
                self.assertAlmostEqual(float(nodes[1][7]), -1e-11, delta=1e-20)

    def test_synthetic_band_f025_pcg_and_direct_accept_homogeneous_branch(self):
        from fractions import Fraction

        # Exact rational branch and local-minimum certificate at f = 1/4.
        young = Fraction(30_000_000_000)
        eps = Fraction(1, 4000)
        ell = Fraction(1, 10)
        gc = Fraction(31875, 32)
        eta = Fraction(1, 256)
        k = 1 - eta
        w = young * eps * eps * ell / gc
        damage = w * k / (1 + w * k)
        g = eta + k * (1 - damage) ** 2
        a = k * (1 - damage) / (2 * g)
        q = w * g * a * a - w * k * (1 - damage) * a + (1 + w * k) / 6 + ell * ell / 2
        self.assertEqual(damage, Fraction(3, 19))
        self.assertEqual(a, Fraction(38760, 65641))
        self.assertEqual(q, Fraction(24623167, 157538400))
        r = 1 - damage
        h = Fraction(1, 16)
        bracket = (1 + Fraction(3, 16)) - Fraction(3, 16) * (
            ((2 * r + h) / (r - h)) ** 2
        )
        self.assertEqual(bracket, Fraction(1537, 6241))
        self.assertGreater(bracket, 0)

        text = STRIP + (
            "fix 1 x 0\n"
            "fix 1 y 0\n"
            "fix 4 x 0\n"
            "fix 3 x 0.002\n"
            "fix 6 x 0.002\n"
            "fractions 0.25\n"
        )
        for flags in ((), ("--direct",)):
            with self.subTest(flags=flags):
                code, out, err = solve(text, *flags)
                self.assertEqual(code, 0, err)
                steps = records(out, "at2_step ")
                self.assertEqual(len(steps), 1)
                self.assertLessEqual(float(steps[0][6]), 1e-10)
                self.assertLessEqual(float(steps[0][7]), 1e-9)
                elements = records(out, "at2_element ")
                nodes = {int(row[2]): row for row in records(out, "at2_node ")}
                sigma = float(g) * float(young) * float(eps)
                for row in elements:
                    self.assertAlmostEqual(float(row[3]), float(g), delta=1e-9)
                for row in records(out, "element "):
                    self.assertAlmostEqual(float(row[2]) / sigma, 1.0, delta=1e-9)
                    self.assertLessEqual(abs(float(row[3])), 1e-4 * sigma)
                    self.assertLessEqual(abs(float(row[4])), 1e-4 * sigma)
                for node in range(1, 7):
                    row = nodes[node]
                    self.assertAlmostEqual(float(row[3]), float(damage), delta=1e-9)
                self.assertAlmostEqual(float(nodes[2][4]), 0.00025, delta=1e-11)
                self.assertAlmostEqual(float(nodes[3][4]), 0.0005, delta=1e-15)
                self.assertAlmostEqual(float(nodes[5][4]), 0.00025, delta=1e-11)
                self.assertAlmostEqual(float(nodes[6][4]), 0.0005, delta=1e-15)
                for node in range(1, 7):
                    self.assertLessEqual(abs(float(nodes[node][5])), 1e-14)

    def test_cyclic_connectivities_preserve_small_strain_under_rotation(self):
        expected = 8.131516293641283e-10
        ux = (2.0 ** -10, 0.0, 2.0 ** -65)
        uy = (0.0, 0.0, -(2.0 ** -10))
        energies = []
        for conn in ("1 2 3", "2 3 1", "3 1 2"):
            text = (
                "thickness 1\n"
                "material 30e9 0\n"
                "at2_spectral 1e15 1 0.5\n"
                "node 1 0 1\n"
                "node 2 0 0\n"
                "node 3 1 0\n"
                f"element 1 {conn}\n"
            )
            for node, (dx, dy) in enumerate(zip(ux, uy, strict=True), 1):
                text += f"fix {node} x {dx!r}\nfix {node} y {dy!r}\n"
            with self.subTest(conn=conn):
                code, out, err = solve(text)
                self.assertEqual(code, 0, err)
                elements = records(out, "element ")
                self.assertEqual(len(elements), 1)
                self.assertAlmostEqual(
                    float(elements[0][2]), expected, delta=1e-18,
                )
                self.assertLessEqual(
                    abs(float(elements[0][3])), 1e-18,
                )
                steps = records(out, "at2_step ")
                self.assertEqual(len(steps), 1)
                elastic = float(steps[0][8])
                fracture = float(steps[0][9])
                self.assertGreater(elastic, 0.0)
                self.assertGreaterEqual(fracture, 0.0)
                energies.append((elastic, fracture, float(steps[0][10])))
        for energy in energies[1:]:
            for got, want in zip(energy, energies[0], strict=True):
                self.assertTrue(
                    math.isclose(got, want, rel_tol=1e-12, abs_tol=0.0),
                    msg=f"energy mismatch: got {got!r}, want {want!r}",
                )


if __name__ == "__main__":
    unittest.main()
