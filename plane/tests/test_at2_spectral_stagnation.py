"""Spectral Newton roundoff stagnation keeps the best feasible iterate."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from test_at2 import BINARY, solve


def solve_long(text, timeout=30):
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "model.txt"
        source.write_text(text)
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            result = subprocess.run(
                [str(BINARY), str(source)], stdout=out, stderr=err,
                timeout=timeout)
            out.seek(0)
            err.seek(0)
            return (result.returncode, out.read(1 << 20).decode(),
                    err.read(1 << 20).decode())


def mesh_text(travel=4e-6, fractions="0.05"):
    nx, ny = 60, 10
    length, height = 0.6, 0.10
    thickness = 0.01
    gc, ell, eta = 9.51638246386917, 0.01, 1e-5
    xs = [-length / 2 + length * i / nx for i in range(nx + 1)]
    ys = [height * j / ny for j in range(ny + 1)]
    points = [(xs[i], ys[j]) for j in range(ny + 1) for i in range(nx + 1)]
    index = {(i, j): j * (nx + 1) + i + 1
             for j in range(ny + 1) for i in range(nx + 1)}
    cells = []
    for j in range(ny):
        for i in range(nx):
            a, b = index[i, j], index[i + 1, j]
            c, d = index[i + 1, j + 1], index[i, j + 1]
            if i >= nx // 2:
                cells += [(a, b, c), (a, c, d)]
            else:
                cells += [(a, b, d), (b, c, d)]
    lines = [f"thickness {thickness}", "material 37e9 0.21",
             f"at2_spectral {gc} {ell} {eta}"]
    lines += [f"node {i} {x!r} {y!r}" for i, (x, y) in enumerate(points, 1)]
    lines += [f"element {i} {a} {b} {c}"
              for i, (a, b, c) in enumerate(cells, 1)]
    bottom = [index[i, 0] for i in range(nx + 1)]
    left = min(bottom, key=lambda k: abs(points[k - 1][0] + 0.25 * length))
    right = min(bottom, key=lambda k: abs(points[k - 1][0] - 0.25 * length))
    lines += [f"fix {left} x 0", f"fix {left} y 0", f"fix {right} y 0"]
    for i in range(nx + 1):
        if abs(xs[i]) <= 0.06 / 2 + 1e-15:
            lines.append(f"at2_platen {index[i, ny]} {-travel!r}")
    lines.append("fractions " + fractions)
    return "\n".join(lines) + "\n"


class SpectralStagnation(unittest.TestCase):
    def test_best_feasible_iterate_is_accepted_at_roundoff_floor(self):
        # Full Newton corrections used to cycle through neighboring f64
        # states until the 50-correction cap and fail on a state just above
        # 1e-10 even though earlier states met the same final force bound.
        text = mesh_text()
        for flags in ((), ("--direct",)):
            with self.subTest(flags=flags):
                code, out, err = solve(text, *flags)
                self.assertEqual(code, 0, err)
                steps = [row.split() for row in out.splitlines()
                         if row.startswith("at2_step ")]
                self.assertEqual(len(steps), 1)
                row = steps[0]
                self.assertEqual(float(row[2]), 0.05)
                mechanical, damage = float(row[6]), float(row[7])
                self.assertLessEqual(mechanical, 1e-10)
                self.assertLessEqual(damage, 1e-10)
                elastic, fracture, total = map(float, row[8:11])
                self.assertAlmostEqual(total, elastic + fracture, delta=1e-15)
                self.assertGreater(total, 0.0)

    def test_pcg_two_fractions_keeps_parent_path(self):
        # The early-stop variant returned an earlier iterate here and made
        # the following alternating iteration fail at Newton 50.
        code, out, err = solve_long(mesh_text(fractions="0.3 0.6"))
        self.assertEqual(code, 0, err)
        steps = [row.split() for row in out.splitlines()
                 if row.startswith("at2_step ")]
        self.assertEqual([float(row[2]) for row in steps], [0.3, 0.6])
        previous_damage = None
        for row in steps:
            self.assertLessEqual(float(row[6]), 1e-10)
            self.assertLessEqual(float(row[7]), 1e-10)
            damage = [float(line.split()[3]) for line in out.splitlines()
                      if line.startswith(
                          f"at2_node {row[1]} ")]
            self.assertEqual(len(damage), 671)
            if previous_damage is not None:
                self.assertTrue(all(b >= a - 1e-15
                                    for a, b in zip(previous_damage, damage)))
            previous_damage = damage


if __name__ == "__main__":
    unittest.main()
