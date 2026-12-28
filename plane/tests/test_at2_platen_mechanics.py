"""Upper stop on a homogeneous triangle, including damage-driven recontact."""

import unittest

from test_at2 import solve


def triangle(extension, stop):
    return f"""thickness 1
material 120 0.25
at2_spectral 0.1 1 0.01
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 1 y 0
fix 2 x {extension}
fix 2 y 0
fix 3 x 0
at2_platen 3 {stop}
fractions 0.1 1 0 0.5
"""


class Platen(unittest.TestCase):
    def path(self, extension, stop, flags):
        code, out, err = solve(triangle(extension, stop), *flags)
        self.assertEqual(code, 0, err)
        self.assertIn("# dofs total 6 free 1\n", out)
        nodes = [r.split() for r in out.splitlines() if r.startswith("at2_node ")]
        self.assertEqual(len(nodes), 12)
        for k, fraction in enumerate((.1, 1., 0., .5)):
            d, ux, uy, rx, ry = map(float, nodes[3*k+2][3:])
            self.assertLessEqual(uy, fraction * stop)
            self.assertLessEqual(ry, 0.)
            if uy < fraction * stop:
                self.assertEqual(ry, 0.)
            yield fraction, d, uy, ry

    def test_compression_and_lift(self):
        for flags in ((), ("--direct",)):
            for stop in (-.01, .01):
                with self.subTest(stop=stop, flags=flags):
                    for f, d, uy, ry in self.path(0., stop, flags):
                        self.assertEqual(d, 0.)
                        self.assertEqual(uy, min(0., f * stop))
                        self.assertAlmostEqual(ry, 64 * uy, delta=1e-12)

    def test_recontact_after_loss_of_transverse_contraction(self):
        # lambda_2D=32, 2 mu=96. With exx>0, eyy<0 and positive
        # trace, only the volumetric term of sigma_yy is degraded.
        for flags in ((), ("--direct",)):
            with self.subTest(flags=flags):
                rows = list(self.path(.05, -.0075, flags))
                self.assertLess(rows[0][2], -.00075)
                self.assertLess(rows[1][3], 0.)
                self.assertLess(rows[3][3], 0.)
                previous = 0.
                for f, d, uy, ry in rows:
                    self.assertGreaterEqual(d, previous)
                    g = .01 + .99 * (1 - d)**2
                    free = -32 * g * .05 * f / (96 + 32 * g)
                    self.assertAlmostEqual(uy, min(free, -.0075 * f), delta=1e-11)
                    self.assertAlmostEqual(ry, (96 * uy + 32 * g * (.05*f + uy)) / 2,
                                           delta=1e-9)
                    drive = .99 * (96 * (.05*f)**2 + 32 * (.05*f + uy)**2)
                    self.assertAlmostEqual(d, max(previous, drive / (.1 + drive)),
                                           delta=1e-9)
                    previous = d
