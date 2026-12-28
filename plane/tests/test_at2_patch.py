"""Rotated homogeneous strain patches with an off-centre free node."""

import unittest

from test_at2 import solve

# Unit area, thickness one, E=120, nu=1/4: lambda_2D=32, mu=48.
POINTS = ((0., 0.), (1., 0.), (1., 1.), (0., 1.), (0.25, 0.375))
FRACTIONS = (0.5, 1., 0.25, 0., 0.75)


def patch(law, first, second, c, s):
    lines = ["thickness 1", "material 120 0.25", f"{law} 0.1 1 0.25"]
    exact = []
    for i, (x, y) in enumerate(POINTS, 1):
        lines.append(f"node {i} {x} {y}")
        u = first * (x*c + y*s)
        v = second * (y*c - x*s)
        exact.append((u*c - v*s, u*s + v*c))
    for i in range(4):
        lines.append(f"element {i+1} {i+1} {(i+1)%4+1} 5")
    for i, (ux, uy) in enumerate(exact[:4], 1):
        lines.extend((f"fix {i} x {ux}", f"fix {i} y {uy}"))
    lines.append("fractions " + " ".join(map(str, FRACTIONS)))
    return "\n".join(lines) + "\n", exact


def density(a, b):
    return 16 * (a + b)**2 + 48 * (a*a + b*b)


def positive_density(a, b):
    return 16 * max(a + b, 0.)**2 + 48 * (max(a, 0.)**2 + max(b, 0.)**2)


class At2Patch(unittest.TestCase):
    def check_patch(self, law, a, b, c, s, flags):
        text, exact = patch(law, a, b, c, s)
        code, out, err = solve(text, *flags)
        self.assertEqual(code, 0, err)
        rows = [line.split() for line in out.splitlines() if line.startswith("at2_")]
        steps = [r for r in rows if r[0] == "at2_step"]
        self.assertEqual([float(r[2]) for r in steps], list(FRACTIONS))
        damage = 0.
        for i, step in enumerate(steps, 1):
            t = float(step[2])
            total = density(t*a, t*b)
            active = total if law == "at2" else positive_density(t*a, t*b)
            drive = 1.5 * active
            damage = max(damage, drive / (0.1 + drive))
            g = 0.25 + 0.75 * (1 - damage)**2
            elastic = g * active + (total - active)
            fracture = 0.05 * damage**2
            for got, want in zip(step[8:], (elastic, fracture, elastic + fracture), strict=True):
                self.assertAlmostEqual(float(got), want, delta=1e-9)
            nodes = [r for r in rows if r[:2] == ["at2_node", str(i)]]
            self.assertEqual(len(nodes), 5)
            # Integrate the uniform traction on both edges of each corner.
            # Each adjacent edge contributes half its resultant.
            def weight(value):
                return g if law == "at2" or value > 0 else 1.

            pressure = 32 * t * (a + b) * weight(a + b)
            sa = pressure + 96 * t * a * weight(a)
            sb = pressure + 96 * t * b * weight(b)
            sx = sa*c*c + sb*s*s
            sy = sa*s*s + sb*c*c
            tau = (sa - sb)*c*s
            normals = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0))
            work = 0.
            for row, (ux, uy), (nx, ny) in zip(nodes, exact, normals):
                d, x, y, rx, ry = map(float, row[3:])
                self.assertAlmostEqual(d, damage, delta=1e-8)
                self.assertAlmostEqual(x, t*ux, delta=1e-10)
                self.assertAlmostEqual(y, t*uy, delta=1e-10)
                self.assertAlmostEqual(rx, (sx*nx + tau*ny)/2, delta=1e-8)
                self.assertAlmostEqual(ry, (tau*nx + sy*ny)/2, delta=1e-8)
                work += x*rx + y*ry
            self.assertAlmostEqual(work, 2 * elastic, delta=1e-9)

    def run_law(self, law):
        for a, b in ((0.02, -0.01), (0.01, -0.02), (-0.02, -0.01), (0.02, 0.01)):
            for c, s in ((1., 0.), (0.6, 0.8)):
                for flags in ((), ("--direct",)):
                    with self.subTest(law=law, a=a, b=b, c=c, flags=flags):
                        self.check_patch(law, a, b, c, s, flags)

    def test_spectral_weak_free_load_across_axes_and_unloading(self):
        # A compressive stress of 2 GPa in the orthogonal direction
        # contributes nothing to the free equation at zero Poisson ratio.
        for axis, loaded, compressed in (("y", 3, 2), ("x", 2, 3)):
            other = "x" if axis == "y" else "y"
            text = f"""thickness 1
material 2e12 0
at2_spectral 1 1 1e-8
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
at2_crack 1
at2_crack 2
at2_crack 3
fix 1 x 0
fix 1 y 0
fix {compressed} {other} -0.001
fix {compressed} {axis} 0
fix {loaded} {other} 0
force {loaded} {axis} 0.001
fractions 1 1e-12
"""
            for flags in ((), ("--direct",)):
                with self.subTest(axis=axis, flags=flags):
                    code, out, err = solve(text, *flags)
                    self.assertEqual(code, 0, err)
                    rows = [r.split() for r in out.splitlines() if r.startswith("at2_node ")]
                    offset = int(axis == "y")
                    for step, factor in enumerate((1., 1e-12)):
                        node = rows[3*step + loaded - 1]
                        self.assertAlmostEqual(float(node[4+offset]) / (factor*1e-7), 1., delta=1e-8)
                        self.assertLess(abs(float(node[6+offset])), factor*1e-11)
                    element = next(r.split() for r in out.splitlines() if r.startswith("element "))
                    self.assertAlmostEqual(float(element[2+offset]) / 2e-15, 1., delta=1e-8)

    def test_isotropic(self):
        self.run_law("at2")

    def test_spectral(self):
        self.run_law("at2_spectral")
