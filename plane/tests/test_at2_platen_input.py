"""Rejected input cases for the spectral AT2 frictionless platen keyword."""

import unittest

from test_at2 import solve

BASE = """thickness 1
material 1000 0.3
at2_spectral 1 1 0.1
node 1 0 0
node 2 1 0
node 3 0 1
element 1 1 2 3
fix 1 x 0
fix 2 x 0
fix 3 x 0
"""


class At2PlatenInput(unittest.TestCase):
    def refuse(self, text, message):
        for flags in ((), ("--direct",)):
            with self.subTest(message=message, flags=flags):
                code, out, err = solve(text, *flags)
                self.assertEqual(code, 2, err)
                self.assertEqual(out, "")
                self.assertIn(message, err)

    def test_bad_syntax_node_and_displacement(self):
        cases = [
            ("at2_platen 1\n", "expected: at2_platen NODE UY"),
            ("at2_platen 1 -0.1 2\n", "expected: at2_platen NODE UY"),
            ("at2_platen x -0.1\n", "not a positive integer"),
            ("at2_platen 0 -0.1\n", "identifiers start at 1"),
            ("at2_platen 9 -0.1\n", "node 9 does not exist"),
            ("at2_platen 1 nan\n", "not finite"),
            ("at2_platen 1 inf\n", "not finite"),
        ]
        for line, message in cases:
            with self.subTest(line=line):
                self.refuse(BASE + line, message)

    def test_duplicates_are_refused(self):
        self.refuse(BASE + "at2_platen 1 -0.1\nat2_platen 1 0.2\n", "given twice")

    def test_spectral_at2_is_required(self):
        no_law = BASE.replace("at2_spectral 1 1 0.1\n", "")
        isotropic = BASE.replace("at2_spectral 1 1 0.1", "at2 1 1 0.1")
        for text in (no_law, isotropic):
            with self.subTest(text=text):
                self.refuse(text + "at2_platen 1 -0.1\n", "requires 'at2_spectral'")

    def test_y_fix_is_rejected_in_either_order(self):
        platen = "at2_platen 1 -0.1\n"
        fixed = "fix 1 y 0\n"
        for text in (BASE + fixed + platen, platen + BASE + fixed):
            with self.subTest(text=text):
                self.refuse(text, "cannot have a 'fix' on y")

    def test_y_force_is_rejected_in_either_order(self):
        platen = "at2_platen 1 -0.1\n"
        forced = "force 1 y 1\n"
        for text in (BASE + forced + platen, platen + BASE + forced):
            with self.subTest(text=text):
                self.refuse(text, "cannot have a 'force' on y")


if __name__ == "__main__":
    unittest.main()
