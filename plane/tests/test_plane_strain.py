"""Independent plane-strain solutions for the plane executable."""

import math
import os
import subprocess
import tempfile
import unittest
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("PLANE_BINARY", ROOT / "build" / "plane"))
TRIANGLE = """plane_strain
thickness 2
material 1000 0.25
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 1 y 0
fix 2 y 0
"""
THERMAL = """expansion 0.001 10
temperature 1 15
temperature 2 20
temperature 3 25
"""


def invoke(model, *options):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(model)
        return subprocess.run([str(BINARY), *options, str(path)],
                              capture_output=True, timeout=120)


def mises(xx, yy, zz, xy):
    return math.sqrt(((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) / 2 + 3 * xy**2)


def bilayer(dt, alternate, clockwise):
    """Two side-by-side squares. Continuity fixes sx, tau and ey across x=1."""
    t, sx, tau, ey = F(1, 10), F(12_000_000), F(4_000_000), F(1, 10000)
    materials = [(200_000_000_000, F(1, 4), F(12, 10**6)),
                 (90_000_000_000, F(-1, 5), F(18, 10**6))]
    lines = ["plane_strain", "thickness 0.1", "material 200e9 0.25"]
    if dt:
        lines.append("expansion 12e-6 10")
    for e in (3, 4):
        lines.append(f"material_element {e} 90e9 -0.2")
        if dt:
            lines.append(f"expansion_element {e} 18e-6")
    for i in range(6):
        lines.append(f"node {i+1} {i%3} {i//3}")
        if dt:
            lines.append(f"temperature {i+1} {10+dt}")

    loads = [[F(0), F(0)] for _ in range(6)]
    offsets = [(F(0), F(0))]
    stresses = []
    energy = F(0)
    for k, (young, nu, alpha) in enumerate(materials):
        eps = alpha * dt
        # Invert 3D compliance with ez=0 and prescribed ey.
        sy = (young * (ey / (1 + nu) - eps) + nu * sx) / (1 - nu)
        sz = nu * (sx + sy) - young * eps
        ex = (sx - nu * (sy + sz)) / young + eps
        shear = 2 * (1 + nu) * tau / young
        ux, uy = offsets[-1]
        offsets.append((ux + ex, uy + shear))
        energy += t * (sx * (ex - eps) + sy * (ey - eps) - sz * eps + tau * shear) / 2
        stresses.extend([(sx, sy, sz, tau, mises(sx, sy, sz, tau))] * 2)

        # Integrate each constant edge traction. Interface contributions cancel.
        a, b, c, d = k, k + 1, k + 4, k + 3
        for i, j, fx, fy in [(a, b, -tau, -sy), (b, c, sx, tau),
                             (c, d, tau, sy), (d, a, -sx, -tau)]:
            for node in (i, j):
                loads[node][0] += t * fx / 2
                loads[node][1] += t * fy / 2
        cells = [(a, b, d), (b, c, d)] if alternate else [(a, b, c), (a, c, d)]
        for e, (i, j, l) in enumerate(cells, 2*k + 1):
            if clockwise:
                j, l = l, j
            lines.append(f"element {e} {i+1} {j+1} {l+1}")

    expected = []
    for i, load in enumerate(loads):
        ux, uy = offsets[i % 3]
        reaction = [F(0), F(0)]
        for j, axis in enumerate("xy"):
            if (i, axis) in {(0, "x"), (0, "y"), (3, "x")}:
                lines.append(f"fix {i+1} {axis} 0")
                reaction[j] = load[j]
            else:
                lines.append(f"force {i+1} {axis} {float(load[j])}")
        expected.append((ux, uy + (i // 3) * ey, *reaction))
    return "\n".join(lines) + "\n", expected, stresses, energy


class PlaneStrain(unittest.TestCase):
    def solve(self, model, *options):
        run = invoke(model, *options)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.decode().splitlines()
        self.assertTrue(lines[0].startswith("# catory plane: nodes "))
        self.assertTrue(lines[1].startswith("# dofs total "))
        self.assertTrue(lines[2].startswith("# solver "))
        self.assertEqual(lines[3].split()[2::2], ["sum_fx_N", "sum_fy_N", "sum_mz_Nm"])
        balance = list(map(float, lines[3].split()[3::2]))
        self.assertEqual(lines[4], "# hypothesis plane_strain")
        self.assertEqual(lines[5].split()[:3], ["#", "energy", "elastic_J"])
        energy = float(lines[5].split()[3])
        self.assertTrue(math.isfinite(energy) and energy >= 0)
        self.assertEqual(lines[6], "# node id x_m y_m ux_m uy_m rx_N ry_N")
        n, m = map(int, lines[0].split()[4:7:2])
        self.assertEqual(lines[7+n], "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa")
        self.assertEqual(len(lines), 8 + n + m)

        def rows(start, count, label, width):
            result = []
            for i, line in enumerate(lines[start:start+count], 1):
                fields = line.split()
                self.assertEqual(fields[:2], [label, str(i)])
                self.assertEqual(len(fields), width + 2)
                result.append(tuple(map(float, fields[2:])))
            return result

        return rows(7, n, "node", 6), rows(8+n, m, "element", 5), energy, balance

    def close(self, actual, expected, absolute=1e-10):
        self.assertAlmostEqual(actual, float(expected),
                               delta=absolute + 1e-7 * abs(float(expected)))

    def test_exact_bilayer(self):
        for options in ((), ("--direct",)):
            for dt in (0, 20):
                for alternate in (False, True):
                    for clockwise in (False, True):
                        with self.subTest(options=options, dt=dt, diagonal=alternate, cw=clockwise):
                            model, want_nodes, want_stress, want_u = bilayer(dt, alternate, clockwise)
                            nodes, stresses, energy, balance = self.solve(model, *options)
                            self.assertEqual((len(nodes), len(stresses)), (6, 4))
                            for node, want in zip(nodes, want_nodes):
                                for got, ref, tol in zip(node[2:], want, (1e-12, 1e-12, 0.01, 0.01)):
                                    self.close(got, ref, tol)
                            for stress, want in zip(stresses, want_stress):
                                for got, ref in zip(stress, want):
                                    self.close(got, ref, 0.1)
                            self.close(energy, want_u)
                            for value in balance:
                                self.close(value, 0, 0.01)

    def test_free_and_blocked_heating(self):
        model = TRIANGLE + THERMAL
        nodes, stresses, energy, _ = self.solve(model)
        self.close(nodes[1][2], 0.0125)
        self.close(nodes[2][3], 0.0125)
        for got, ref in zip(stresses[0], (0, 0, -10, 0, 10)):
            self.close(got, ref)
        self.close(energy, 0.05)
        blocked = model + "fix 2 x 0\nfix 3 x 0\nfix 3 y 0\n"
        for thickness in (1, 2, 4):
            nodes, stresses, energy, _ = self.solve(
                blocked.replace("thickness 2", f"thickness {thickness}"))
            for got, ref in zip(stresses[0], (-20, -20, -20, 0, 0)):
                self.close(got, ref)
            self.close(energy, 0.15 * thickness)
            self.close(nodes[0][4], 10 * thickness)
            self.close(nodes[0][5], 10 * thickness)

    def test_fractions_scale_load_and_prescription_only(self):
        for thermal in ("", THERMAL):
            model = TRIANGLE + thermal
            actual = self.solve(model + "force 2 x 8\nfix 3 y 0.02\nfractions 0.25 1 0.5\n")
            expected = self.solve(model + "force 2 x 4\nfix 3 y 0.01\n")
            for table, reference in zip(actual[:2], expected[:2]):
                for row, want in zip(table, reference):
                    for got, ref in zip(row, want):
                        self.close(got, ref)
            self.close(actual[2], expected[2])
            for value in actual[3]:
                self.close(value, 0)

    def test_invalid_input(self):
        for extra in ("plane_strain", "plastic 1 0", "plastic_element 1 1 0",
                      "hyperelastic", "mazars 1 0 0 0 0", "at2 1 1 0.1",
                      "at2_spectral 1 1 0.1", "at2_crack 1", "at2_platen 1 0",
                      "friction 3 0 0"):
            with self.subTest(extra=extra):
                run = invoke(TRIANGLE + extra + "\n")
                self.assertEqual(run.returncode, 2)
                self.assertEqual(run.stdout, b"")
                self.assertIn(b"plane_strain", run.stderr)
                self.assertIn(extra.split()[0].encode(), run.stderr)
        for model in (TRIANGLE.replace("plane_strain", "plane_strain 1"),
                      TRIANGLE.replace("0.25", "0.5"), TRIANGLE.replace("0.25", "-1"),
                      TRIANGLE + "material_element 1 1000 0.5000000000000001\n"):
            run = invoke(model)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, b"")

    def test_default_plane_stress_bytes(self):
        run = invoke((ROOT / "examples/cantilever.txt").read_text())
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, (ROOT / "tests/golden/cantilever_example.stdout").read_bytes())

    def test_lame_quarter_annulus(self):
        a, b, young, nu, pressure, depth = 0.1, 0.2, 210e9, 0.3, 10e6, 0.05
        constant = pressure * a*a / (b*b - a*a)
        inverse = constant * b*b

        def radial(r):
            return (1 + nu) / young * ((1 - 2*nu) * constant * r + inverse / r)

        # Half the pressure work on the inner quarter-circle.
        exact_energy = math.pi * a * depth * pressure * radial(a) / 4
        errors = []
        for n in (4, 8, 16):
            sectors = 3*n
            lines = ["plane_strain", f"thickness {depth}", f"material {young} {nu}"]
            points = []
            cells = []
            for i in range(n + 1):
                r = a + (b - a) * i / n
                for j in range(sectors + 1):
                    theta = math.pi * j / (2 * sectors)
                    x = 0.0 if j == sectors else r * math.cos(theta)
                    y = r * math.sin(theta)
                    points.append((x, y))
                    node = len(points)
                    lines.append(f"node {node} {x} {y}")
                    if j == 0:
                        lines.append(f"fix {node} y 0")
                    if j == sectors:
                        lines.append(f"fix {node} x 0")
            for i in range(n):
                for j in range(sectors):
                    k = i * (sectors + 1) + j
                    l = k + sectors + 1
                    cells.extend([(k, l, l+1), (k, l+1, k+1)])
            for e, (i, j, k) in enumerate(cells, 1):
                lines.append(f"element {e} {i+1} {j+1} {k+1}")
            for j in range(sectors):
                # Exact integral of pressure normal to the straight chord.
                x0, y0 = points[j]
                x1, y1 = points[j+1]
                for node in (j+1, j+2):
                    lines.append(f"force {node} x {pressure * depth * (y1-y0) / 2}")
                    lines.append(f"force {node} y {pressure * depth * (x0-x1) / 2}")

            nodes, stresses, energy, balance = self.solve("\n".join(lines) + "\n")
            self.assertEqual(len(nodes), len(points))
            self.assertEqual(len(stresses), len(cells))
            resultant = pressure * a * depth
            for value, scale in zip(balance, (resultant, resultant, resultant*b)):
                self.assertLess(abs(value), 1e-7 * scale)
            for axis in (4, 5):
                self.close(sum(row[axis] for row in nodes), -resultant, 1e-4)

            # Nodal RMS radial error and area-weighted RMS stress errors at
            # triangle centroids. Normalize stress by pressure (srr(b) = 0).
            displacement_err = 0.0
            for x, y, ux, uy, _, _ in nodes:
                r = math.hypot(x, y)
                displacement_err += ((x*ux + y*uy) / r - radial(r))**2
            stress_err = [0.0] * 4
            area = 0.0
            for (i, j, k), (xx, yy, zz, xy, vm) in zip(cells, stresses):
                x0, y0 = points[i]
                x1, y1 = points[j]
                x2, y2 = points[k]
                weight = abs((x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)) / 2
                area += weight
                x, y = (x0+x1+x2)/3, (y0+y1+y2)/3
                r = math.hypot(x, y)
                c, s = x/r, y/r
                rr = xx*c*c + yy*s*s + 2*xy*c*s
                tt = xx*s*s + yy*c*c - 2*xy*c*s
                sr, st, sz = constant - inverse/r**2, constant + inverse/r**2, 2*nu*constant
                exact = (sr, st, sz, mises(sr, st, sz, 0))
                for axis, (got, ref) in enumerate(zip((rr, tt, zz, vm), exact)):
                    stress_err[axis] += weight * ((got - ref) / pressure)**2
            errors.append([math.sqrt(displacement_err / len(nodes)) / radial(a),
                           abs(energy / exact_energy - 1),
                           *(math.sqrt(value / area) for value in stress_err)])

        for name, sequence, minimum, limit in zip(
                ("ur", "energy", "srr", "stt", "szz", "vm"), zip(*errors),
                (1.5, 1.5, 0.7, 0.7, 0.7, 0.7), (0.01, 0.01, 0.08, 0.08, 0.05, 0.08)):
            with self.subTest(quantity=name, errors=sequence):
                self.assertLess(sequence[-1], limit)
                for coarse, fine in zip(sequence, sequence[1:]):
                    self.assertGreater(math.log2(coarse / fine), minimum)


if __name__ == "__main__":
    unittest.main()
