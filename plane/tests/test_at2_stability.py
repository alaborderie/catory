"""Opt-in `at2_stability`: negative-curvature search and branch switch."""

import unittest

from test_at2 import solve

COORDS = ((0., 0.), (1., 0.), (2., 0.), (0., 0.2), (1., 0.2), (2., 0.2))
LEFT = {"slash": ((1, 2, 5), (1, 5, 4)), "backslash": ((1, 2, 4), (2, 5, 4))}
RIGHT = {"slash": ((2, 3, 6), (2, 6, 5)), "backslash": ((2, 3, 5), (3, 6, 5))}
METHODS = ((), ("--direct",))
# Energy drop of the same switch computed by an independent Python
# minimisation of this strip.
DROP_J = -0.007146124149


def strip(left, right, fractions, option="at2_stability\n"):
    lines = ["thickness 0.1\nmaterial 30e9 0\n",
             "at2_spectral 996.09375 0.1 0.00390625\n", option,
             f"fractions {fractions}\n"]
    lines += [f"node {i} {x!r} {y!r}\n" for i, (x, y) in enumerate(COORDS, 1)]
    lines += [f"element {i} {a} {b} {c}\n"
              for i, (a, b, c) in enumerate(LEFT[left] + RIGHT[right], 1)]
    lines.append("fix 1 x 0\nfix 1 y 0\nfix 4 x 0\nfix 3 x 0.002\nfix 6 x 0.002\n")
    return "".join(lines)


def reports(output):
    """step -> (outcome, switches, ratio, potential, detected ratio, before)."""
    found = {}
    for line in output.splitlines():
        row = line.split()
        if row[:2] == ["#", "at2_stability"] and row[2] != "step":
            found[int(row[2])] = (row[3], int(row[4]), *map(float, row[5:]))
    return found


def damage(output, step):
    return [float(line.split()[3]) for line in output.splitlines()
            if line.startswith(f"at2_node {step} ")]


def without_stability(output):
    return "".join(line for line in output.splitlines(keepends=True)
                   if not line.startswith("# at2_stability"))


class At2Stability(unittest.TestCase):
    def run_ok(self, text, *flags):
        code, out, err = solve(text, *flags)
        self.assertEqual(code, 0, err)
        return out

    def test_stable_load_does_not_switch_on_any_diagonal(self):
        for left in LEFT:
            for right in RIGHT:
                for flags in METHODS:
                    with self.subTest(left=left, right=right, flags=flags):
                        out = self.run_ok(strip(left, right, "0.25"), *flags)
                        outcome, switches, ratio, potential, detected, before = reports(out)[1]
                        self.assertEqual((outcome, switches, detected), ("not_detected", 0, 0.0))
                        self.assertEqual(potential, before)
                        self.assertLess(ratio, 1.0)
                        plain = self.run_ok(strip(left, right, "0.25", ""), *flags)
                        self.assertEqual(without_stability(out), plain)

    def test_unstable_load_switches_to_lower_energy_branch(self):
        # From zero damage this mesh converges exactly on the homogeneous
        # state d = 3/4, which the default path accepts.
        for flags in METHODS:
            with self.subTest(flags=flags):
                plain = self.run_ok(strip("backslash", "backslash", "1.0", ""), *flags)
                self.assertNotIn("at2_stability", plain)
                for value in damage(plain, 1):
                    self.assertAlmostEqual(value, 0.75, delta=1e-9)
                out = self.run_ok(strip("backslash", "backslash", "1.0"), *flags)
                outcome, switches, ratio, potential, detected, before = reports(out)[1]
                self.assertEqual((outcome, switches), ("not_detected", 1))
                self.assertGreater(detected, 1.0)
                self.assertLess(ratio, 1.0)
                self.assertAlmostEqual(potential - before, DROP_J, delta=1e-9)
                d = damage(out, 1)
                self.assertTrue(all(0.75 - 1e-9 <= value <= 1.0 for value in d), d)
                self.assertGreater(max(d) - min(d), 0.04)

    def test_switched_damage_is_kept_over_later_steps(self):
        for flags in METHODS:
            with self.subTest(flags=flags):
                out = self.run_ok(
                    strip("backslash", "backslash", "1.0 0.5 1.0"), *flags)
                found = reports(out)
                self.assertEqual([found[i][1] for i in (1, 2, 3)], [1, 0, 0])
                switched = damage(out, 1)
                self.assertEqual(damage(out, 2), switched)
                for old, new in zip(switched, damage(out, 3), strict=True):
                    self.assertGreaterEqual(new, old)

    def test_bad_option_is_refused(self):
        good = strip("slash", "slash", "0.25")
        bad = {
            "argument": good.replace("at2_stability\n", "at2_stability switch\n"),
            "twice": good.replace("at2_stability\n", "at2_stability\nat2_stability\n"),
            "misspelled": good.replace("at2_stability\n", "at2_stable\n"),
            "isotropic": good.replace("at2_spectral ", "at2 "),
            "no law": good.replace("at2_spectral 996.09375 0.1 0.00390625\n", ""),
        }
        for name, text in bad.items():
            with self.subTest(name=name):
                code, out, err = solve(text)
                self.assertEqual(code, 2, err)
                self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
