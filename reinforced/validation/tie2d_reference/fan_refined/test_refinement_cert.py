"""Offline checks for the refined fan certificate and Blood input records."""

import hashlib
import json
import unittest
from collections import Counter
from unittest.mock import patch

if __package__:
    from . import refinement_cert as rc
else:
    import refinement_cert as rc


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = rc.load_coarse_fan()
        cls.X, cls.Y, cls.P, cls.T, cls.parents = rc.refine_red(*cls.coarse)
        cls.mesh = cls.X, cls.Y, cls.P, cls.T
        cls.cert = rc.certify_refined_geometry(*cls.coarse, *cls.mesh)

    def test_exact_decimal(self):
        self.assertEqual(rc.exact_decimal(0), "0")
        self.assertEqual(rc.exact_decimal(1), "0.00001220703125")
        self.assertEqual(rc.exact_decimal(65536), "0.8")
        self.assertEqual(rc.exact_decimal(6144), "0.075")
        self.assertEqual(rc.exact_decimal(-9, 8), "-1.125")
        self.assertEqual(rc.exact_decimal(6, 3), "2")
        with self.assertRaises(ValueError):
            rc.exact_decimal(1, 3)

    def test_pin(self):
        with patch.object(rc.Path, "read_bytes", return_value=b"[]"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                rc.load_coarse_fan()

    def test_certificate(self):
        cert = self.cert
        self.assertEqual((self.X, self.Y), (65536, 12288))
        self.assertEqual(cert["node_count"], 9032)
        self.assertEqual(cert["triangle_count"], 17676)
        self.assertEqual(cert["bar_segment_count"], 142)
        self.assertEqual(cert["free_dofs"], 17993)
        self.assertEqual(cert["total_area_m2"], 0.12)
        self.assertTrue(cert["nested_from_coarse"])
        self.assertTrue(cert["within_sparse_node_cap"])
        self.assertGreater(cert["min_det"], 0)
        self.assertAlmostEqual((cert["min_edge_m"] * rc.UNITS_PER_M) ** 2, cert["min_det"])
        self.assertEqual(cert["fixed_x"], [i for i, (x, _) in enumerate(self.P) if x == 0])
        self.assertEqual(cert["fixed_y"], [self.P.index([0, 0])])
        self.assertEqual(cert["driven_x"], [
            i for i, (x, y) in enumerate(self.P) if x == 65536 and y >= 8192
        ])
        raw = json.dumps(self.mesh, separators=(",", ":")).encode("ascii")
        self.assertEqual(cert["mesh_sha256"], hashlib.sha256(raw).hexdigest())

    def test_nesting_and_midpoint_order(self):
        _, _, P0, T0 = self.coarse
        self.assertEqual(self.P[:len(P0)], [[2 * x, 2 * y] for x, y in P0])
        indices = {}

        def area2(points, triangle):
            a, b, c = triangle
            return sum(points[i][0] * points[j][1] - points[j][0] * points[i][1]
                       for i, j in ((a, b), (b, c), (c, a)))

        for k, (a, b, c) in enumerate(T0):
            mids = []
            for i, j in ((a, b), (b, c), (c, a)):
                edge = tuple(sorted((i, j)))
                m = indices.setdefault(edge, len(P0) + len(indices))
                self.assertEqual(self.P[m], [P0[i][s] + P0[j][s] for s in (0, 1)])
                mids.append(m)
            d, e, f = mids
            children = self.T[4 * k:4 * k + 4]
            self.assertEqual(children, [[a, d, f], [d, b, e], [f, e, c], [d, e, f]])
            self.assertEqual([area2(self.P, t) for t in children], [area2(P0, T0[k])] * 4)
        self.assertEqual(self.parents, list(indices))
        self.assertEqual(len(indices), 9032 - len(P0))

    def test_bar(self):
        edges = {(i, j): k for k, (a, b, c) in enumerate(self.T)
                 for i, j in ((a, b), (b, c), (c, a))}
        nodes = sorted((x, i) for i, (x, y) in enumerate(self.P) if y == 6144)
        self.assertEqual(len(nodes), 143)
        self.assertEqual((nodes[0][0], nodes[-1][0]), (0, self.X))
        owners = self.cert["bar_owners"]
        self.assertEqual(len(owners), 142)
        self.assertEqual(len({record[0] for record in owners}), 142)
        for record, (x, a), (u, b) in zip(owners, nodes, nodes[1:]):
            self.assertLess(x, u)
            above, below = edges[a, b], edges[b, a]
            self.assertTrue(all(self.P[i][1] >= 6144 for i in self.T[above]))
            self.assertTrue(all(self.P[i][1] <= 6144 for i in self.T[below]))
            owner = min(above, below)
            self.assertEqual(record, (owner, tuple(self.T[owner]), a, b))

    def test_duplicate_node(self):
        points = self.P[:-1] + [self.P[0]]
        with self.assertRaisesRegex(ValueError, "duplicate point"):
            rc.certify_refined_geometry(*self.coarse, self.X, self.Y, points, self.T)

    def test_flipped_triangle(self):
        a, b, c = self.T[0]
        with self.assertRaisesRegex(ValueError, "determinant"):
            rc.certify_refined_geometry(*self.coarse, self.X, self.Y, self.P,
                                        [[a, c, b]] + self.T[1:])

    def test_non_isosceles_triangle(self):
        corners = [self.P.index(p) for p in ([0, 0], [self.X, 0], [0, self.Y])]
        with self.assertRaisesRegex(ValueError, "isosceles right"):
            rc.certify_refined_geometry(*self.coarse, self.X, self.Y, self.P,
                                        [corners] + self.T[1:])

    def test_broken_midpoint_nesting(self):
        # Rotating the central child preserves its geometry and directed edges.
        triangles = self.T.copy()
        d, e, f = triangles[3]
        triangles[3] = [e, f, d]
        with self.assertRaisesRegex(ValueError, "nesting"):
            rc.certify_refined_geometry(*self.coarse, self.X, self.Y, self.P, triangles)

    def test_bar_gap_and_overlap(self):
        edges = {(i, j): k for k, (a, b, c) in enumerate(self.T)
                 for i, j in ((a, b), (b, c), (c, a))}
        _, _, a, b = self.cert["bar_owners"][0]
        below = edges.pop((b, a))
        with self.assertRaisesRegex(ValueError, "bar gap"):
            rc._bar_owners(*self.mesh, edges)
        edges[b, a] = below
        points = self.P.copy()
        points[b] = points[a]
        with self.assertRaisesRegex(ValueError, "overlap"):
            rc._bar_owners(self.X, self.Y, points, self.T, edges)

    def test_model_and_faults(self):
        def records(**kwargs):
            return rc.build_blood_model(*self.mesh, self.cert, **kwargs).splitlines()

        lines = records()
        self.assertEqual(lines[:6], [
            "concrete_elastic 30000000000 0.2",
            "steel 210000000000 500000000 2000000000",
            "thickness 0.1",
            "net_volume uniform_smeared_net",
            "solver sparse_elastic_direct",
            "nodes 9032",
        ])
        self.assertEqual(lines[-1], "load 4e-5")
        counts = Counter(line.split()[0] for line in lines)
        self.assertEqual(counts, {
            "concrete_elastic": 1, "steel": 1, "thickness": 1, "net_volume": 1,
            "solver": 1, "nodes": 1, "node": 9032, "element": 17676, "bar": 1,
            "segment": 142, "fix": 26, "drive": 45, "load": 1,
        })
        first = lines.index("bar 0.0003 0 0.075 0.8 0.075") + 1
        self.assertEqual(lines[first].split()[-4:-2], ["0", "0.075"])
        self.assertEqual(lines[first + 141].split()[-2:], ["0.8", "0.075"])
        self.assertEqual(records(fault="dense_cap"), lines[:4] + lines[5:])
        self.assertEqual(records(fault="factor_limit_1kib"),
                         lines[:4] + ["solver sparse_elastic_direct 1KiB"] + lines[5:])
        self.assertEqual(records(fault="omission_gap"), lines[:first + 141] + lines[first + 142:])
        self.assertEqual(records(fault="double_count"), lines[:first + 1] + lines[first:])
        with self.assertRaises(ValueError):
            records(fault="unknown")


if __name__ == "__main__":
    unittest.main()
