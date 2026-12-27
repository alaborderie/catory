from dataclasses import replace
import unittest

from check import State, check_path
from reference import paths


class Check(unittest.TestCase):
    def setUp(self):
        self.rows = paths()["midpoint"][:4]
        self.states = [
            State(0, 0, 0, 0, 0, 0, 0, (0, 0, 0, 0)),
            State(500, -500, 5e-6, 0, .01375, 0, .01375, (0, 25e-6, 30e-6, 55e-6)),
            State(1000, -1000, 10e-6, 0, .055, 0, .055, (0, 50e-6, 60e-6, 110e-6)),
            State(500, -500, 505e-6, 100/101, .13875, .25, .38875,
                  (0, 25e-6, 530e-6, 555e-6)),
        ]

    def test_checkpoints(self):
        errors = check_path(self.rows, self.states, 1)
        self.assertLess(max(errors.values()), 1e-15)

    def test_reject_corruption(self):
        for key in vars(self.states[-1]):
            for value in (0., float("nan")):
                if key == "displacements_m":
                    value = (0, value, 530e-6, 555e-6)
                bad = replace(self.states[-1], **{key: value})
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    check_path(self.rows, self.states[:-1] + [bad], 1)

    def test_reject_missing_interface_node_and_missing_step(self):
        with self.assertRaises(ValueError):
            check_path(self.rows, self.states[:-1], 1)
        bad = replace(self.states[-1], displacements_m=(0, 25e-6, 555e-6))
        with self.assertRaises(ValueError):
            check_path(self.rows, self.states[:-1] + [bad], 1)
