"""Offline checks for the pinned fan and Blood model records."""

import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .geometry_cert import build_fan_model_text, certify_geometry, exact_decimal, load_fan
else:
    from geometry_cert import build_fan_model_text, certify_geometry, exact_decimal, load_fan


class GeometryTests(unittest.TestCase):
    def test_nominal_fan_certificate(self):
        X, Y, P, T, _, _ = load_fan()
        cert = certify_geometry(X, Y, P, T)
        self.assertEqual(cert["node_count"], 2307)
        self.assertEqual(cert["triangle_count"], 4419)
        self.assertEqual(cert["free_dofs"], 4577)
        self.assertEqual(cert["boundary_lengths"], [X, Y, X, Y])
        self.assertEqual(len(cert["fixed_x"]), 13)
        self.assertEqual(cert["fixed_y"], [0])
        self.assertEqual(len(cert["driven_x"]), 23)
        self.assertEqual(cert["total_area_m2"], 0.12)
        self.assertAlmostEqual(cert["min_edge_m"] * 1e6, 34.53, delta=0.01)
        self.assertEqual(len(cert["bar_owners"]), 71)
        previous = 0
        for owner, triangle, a, b in cert["bar_owners"]:
            self.assertEqual(tuple(P[a]), (previous, 3072))
            self.assertGreater(P[b][0], previous)
            self.assertEqual(P[b][1], 3072)
            previous = P[b][0]
            incident = [i for i, t in enumerate(T) if a in t and b in t]
            self.assertEqual(len(incident), 2)
            self.assertEqual(owner, min(incident))
            self.assertEqual(triangle, tuple(T[owner]))
        self.assertEqual(previous, X)

        lines = build_fan_model_text(X, Y, P, T, cert).splitlines()
        self.assertEqual(lines[:6], [
            "concrete_elastic 30000000000 0.2",
            "steel 210000000000 500000000 2000000000",
            "thickness 0.1",
            "net_volume uniform_smeared_net",
            "solver sparse_elastic_direct",
            "nodes 2307",
        ])
        self.assertIn("bar 0.0003 0 0.075 0.8 0.075", lines)
        self.assertEqual(lines[-1], "load 0.00004")
        counts = Counter(line.split()[0] for line in lines)
        self.assertEqual(counts, {
            "concrete_elastic": 1, "steel": 1, "thickness": 1, "net_volume": 1,
            "solver": 1, "nodes": 1, "node": 2307, "element": 4419, "bar": 1,
            "segment": 71, "fix": 14, "drive": 23, "load": 1,
        })
        self.assertEqual(counts["displacement"], 0)

    def test_exact_decimal(self):
        self.assertEqual(exact_decimal(32768), "0.8")
        self.assertEqual(exact_decimal(6144), "0.15")
        self.assertEqual(exact_decimal(3072), "0.075")
        self.assertEqual(exact_decimal(1), "0.0000244140625")

    def test_negative_mutations(self):
        X, Y, P, T, _, _ = load_fan()
        a, b, c = T[0]
        with self.assertRaisesRegex(ValueError, "determinant"):
            certify_geometry(X, Y, P, [(a, c, b)] + T[1:])
        with self.assertRaisesRegex(ValueError, "twice-area"):
            certify_geometry(X, Y, P, T[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate point"):
            certify_geometry(X, Y, [P[1]] + P[1:], T)
        with self.assertRaisesRegex(ValueError, "duplicate directed edge"):
            certify_geometry(X, Y, P, T + [T[0]])
        with self.assertRaisesRegex(ValueError, "isosceles right"):
            certify_geometry(X, Y, [[0, 0], [2, 0], [0, 1]], [(0, 1, 2)])
        with patch.object(Path, "read_bytes", return_value=b"invalid JSON"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_fan()

    def test_fault_model_builders(self):
        X, Y, P, T, _, _ = load_fan()
        cert = certify_geometry(X, Y, P, T)

        def model(fault=None):
            return build_fan_model_text(X, Y, P, T, cert, fault=fault).splitlines()

        nominal = model()
        solver = nominal.index("solver sparse_elastic_direct")
        self.assertEqual(model("dense_cap"), nominal[:solver] + nominal[solver + 1:])
        limited = nominal.copy()
        limited[solver] = "solver sparse_elastic_direct 1KiB"
        self.assertEqual(model("factor_limit_1kib"), limited)

        segments = [i for i, line in enumerate(nominal) if line.startswith("segment ")]
        first, last = segments[0], segments[-1]
        self.assertEqual(model("omission_gap"), nominal[:last] + nominal[last + 1:])
        doubled = model("double_count")
        self.assertEqual(doubled[:first + 1] + doubled[first + 2:], nominal)
        owner, _, a, b = cert["bar_owners"][0]
        other, = (t for i, t in enumerate(T) if a in t and b in t and i != owner)
        record = doubled[first + 1].split()
        self.assertEqual(record[:4], ["segment", *map(str, other)])
        self.assertEqual(record[4:], [
            exact_decimal(v) for i in (*other, a, b) for v in P[i]
        ])
        self.assertEqual(record[-4:], nominal[first].split()[-4:])


if __name__ == "__main__":
    unittest.main()
