"""Notched three-point bending beam Gmsh mesh generator tests.

Every generated file is read back through ``catory.read_gmsh`` so the checks
exercise the same ASCII Gmsh 2.2 path as the public Python API.
"""

import math
import sys
import tempfile
import unittest
from collections import Counter, deque
from itertools import chain, combinations
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / "studies" / "notched_beam"))
import catory  # noqa: E402
from footprint import probe  # noqa: E402
from bending_path import simulate  # noqa: E402
from elastic import measure  # noqa: E402
import mesh_writer as generator  # noqa: E402

DEFAULT = {
    "length": 0.5,
    "height": 0.1,
    "span": 0.4,
    "notch_width": 0.05,
    "notch_depth": 0.025,
    "h": 0.02,
}


def signed_area(mesh, cell):
    x0, y0 = mesh.points[cell[0]]
    x1, y1 = mesh.points[cell[1]]
    x2, y2 = mesh.points[cell[2]]
    return ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2.0


class MeshCase(unittest.TestCase):
    def params(self, **overrides):
        values = dict(DEFAULT)
        values.update(overrides)
        return values

    def write(self, values=None, name="beam.msh"):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / name
        generator.write_mesh(path, **(values or self.params()))
        return path

    def read(self, **overrides):
        values = self.params(**overrides)
        return catory.read_gmsh(self.write(values))

    def check_geometry(self, mesh, values):
        length = values["length"]
        height = values["height"]
        span = values["span"]
        width = values["notch_width"]
        depth = values["notch_depth"]
        h = values["h"]

        expected_area = length * height - width * depth
        areas = [signed_area(mesh, cell) for cell in mesh.cells]
        self.assertGreater(min(areas), 0.0)
        self.assertAlmostEqual(
            math.fsum(areas) / expected_area, 1.0, places=12)

        self.assertEqual(set(mesh.boundaries), set(generator.BOUNDARY_GROUPS))
        lengths = {
            "bottom": length - width,
            "top": length,
            "left": height,
            "right": height,
            "notch": width + 2.0 * depth,
        }
        for name, expected in lengths.items():
            measured = math.fsum(mesh.measure(facet)
                                 for facet in mesh.boundaries[name])
            self.assertAlmostEqual(measured, expected, places=12, msg=name)

        points = set(mesh.points)
        landmarks = {
            (-length / 2, 0.0), (length / 2, 0.0),
            (-length / 2, height), (length / 2, height),
            (-width / 2, 0.0), (width / 2, 0.0),
            (-width / 2, depth), (width / 2, depth),
            (-span / 2, 0.0), (span / 2, 0.0),
            (0.0, height), (0.0, depth),
        }
        for landmark in landmarks:
            self.assertIn(landmark, points)

        bottom_nodes = {mesh.points[node] for node in mesh.nodes("bottom")}
        self.assertIn((-span / 2, 0.0), bottom_nodes)
        self.assertIn((span / 2, 0.0), bottom_nodes)
        top_nodes = {mesh.points[node] for node in mesh.nodes("top")}
        self.assertIn((0.0, height), top_nodes)
        self.assertEqual(sum(1 for x, y in top_nodes if x == 0.0), 1)

        # Every triangle edge respects h.
        max_edge = 0.0
        for cell in mesh.cells:
            for a, b in combinations(cell, 2):
                max_edge = max(max_edge, math.dist(mesh.points[a], mesh.points[b]))
        self.assertLessEqual(max_edge, h * (1.0 + 1e-9))

        # Reflection symmetry is exact in coordinates and connectivity.
        node_at = {point: index for index, point in enumerate(mesh.points)}
        self.assertEqual(len(node_at), len(mesh.points))
        cell_sets = {frozenset(cell) for cell in mesh.cells}
        for x, y in mesh.points:
            self.assertIn((-x, y), node_at)
        for cell in mesh.cells:
            mirrored = frozenset(
                node_at[(-mesh.points[node][0], mesh.points[node][1])]
                for node in cell)
            self.assertIn(mirrored, cell_sets)

        # The notch is entirely empty.
        half_width = width / 2.0
        for x, y in mesh.points:
            self.assertFalse(abs(x) < half_width and 0.0 <= y < depth)
        for cell in mesh.cells:
            cx = math.fsum(mesh.points[node][0] for node in cell) / 3.0
            cy = math.fsum(mesh.points[node][1] for node in cell) / 3.0
            self.assertFalse(abs(cx) < half_width and cy < depth)
        self.assertGreater(len(mesh.nodes("notch")), 0)

        # Boundary edges and notch walls follow the expected geometry.
        for name, facets in mesh.boundaries.items():
            self.assertEqual(facets, sorted(facets), name)
            for facet in facets:
                self.assertEqual(facet, tuple(sorted(facet)), name)
        for facet in mesh.boundaries["bottom"]:
            for node in facet:
                x, y = mesh.points[node]
                self.assertEqual(y, 0.0)
                self.assertGreaterEqual(abs(x), half_width)
        for facet in mesh.boundaries["notch"]:
            for node in facet:
                x, y = mesh.points[node]
                on_side = (abs(x) == half_width and 0.0 <= y <= depth)
                on_crown = (y == depth and abs(x) <= half_width)
                self.assertTrue(on_side or on_crown, (x, y))
        for facet in mesh.boundaries["top"]:
            self.assertTrue(all(mesh.points[n][1] == height for n in facet))
        for name, x in (("left", -length / 2), ("right", length / 2)):
            for facet in mesh.boundaries[name]:
                self.assertTrue(all(mesh.points[n][0] == x for n in facet))


class ValidMesh(MeshCase):
    def test_platen_edges_stay_fixed_under_refinement(self):
        for h in (.02, .015, .0125, .01):
            values = self.params(h=h, notch_width=.002, platen_width=.02)
            mesh, _ = self.read(**values)
            self.check_geometry(mesh, values)
            for x in (-.01, .01):
                self.assertIn((x, values["height"]), mesh.points)
        for width in (.01, .51, math.nan, True):
            with self.assertRaises(ValueError):
                self.read(platen_width=width)

    def test_gmsh22_roundtrip_and_groups(self):
        path = self.write()
        text = path.read_bytes().decode("ascii")
        self.assertTrue(text.startswith("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"))
        self.assertIn("$PhysicalNames\n", text)
        self.assertIn('2 10 "concrete"\n', text)
        mesh, groups = catory.read_gmsh(path)
        self.assertIsInstance(mesh, catory.Mesh)
        self.assertEqual(mesh.dim, 2)
        self.assertEqual(set(groups), {"concrete"})
        self.assertIsInstance(groups["concrete"], catory.CellGroup)
        self.assertIs(groups["concrete"].mesh, mesh)
        self.assertEqual(groups["concrete"].cells,
                         tuple(range(len(mesh.cells))))
        self.check_geometry(mesh, DEFAULT)

    def test_deterministic_output(self):
        first = self.write(name="first.msh")
        second = self.write(name="second.msh")
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_connectivity_and_conformity(self):
        mesh, _ = self.read()
        used_nodes = set(chain.from_iterable(mesh.cells))
        self.assertEqual(used_nodes, set(range(len(mesh.points))))
        self.assertTrue(all(len(cell) == 3 for cell in mesh.cells))
        edge_cells = {}
        for index, cell in enumerate(mesh.cells):
            for a, b in combinations(cell, 2):
                edge = (a, b) if a < b else (b, a)
                edge_cells.setdefault(edge, []).append(index)
        self.assertLessEqual(max(len(owners) for owners in edge_cells.values()), 2)
        exterior = {edge for edge, owners in edge_cells.items()
                    if len(owners) == 1}
        listed = [tuple(sorted(facet))
                  for facets in mesh.boundaries.values() for facet in facets]
        self.assertEqual(len(listed), len(set(listed)))
        self.assertEqual(set(listed), exterior)

        neighbours = {index: set() for index in range(len(mesh.cells))}
        for owners in edge_cells.values():
            if len(owners) == 2:
                a, b = owners
                neighbours[a].add(b)
                neighbours[b].add(a)
        seen = {0}
        queue = deque([0])
        while queue:
            current = queue.popleft()
            for other in neighbours[current] - seen:
                seen.add(other)
                queue.append(other)
        self.assertEqual(seen, set(range(len(mesh.cells))))

    def test_refinement_keeps_landmarks_and_increases_cells(self):
        coarse, _ = self.read(h=0.05)
        fine_path = self.write(self.params(h=0.02), name="fine.msh")
        fine, _ = catory.read_gmsh(fine_path)
        self.assertGreater(len(fine.cells), len(coarse.cells))
        self.check_geometry(fine, self.params(h=0.02))

    def test_single_interval_geometry_and_span_equal_length(self):
        cases = [
            self.params(length=1.0, height=0.2, span=1.0,
                        notch_width=0.2, notch_depth=0.05, h=2.0),
            self.params(length=0.4, height=0.12, span=0.3,
                        notch_width=0.02, notch_depth=0.03, h=0.015),
            self.params(length=0.6, height=0.15, span=0.55,
                        notch_width=0.1, notch_depth=0.075, h=0.03),
        ]
        for values in cases:
            with self.subTest(values=values):
                mesh, groups = catory.read_gmsh(self.write(values))
                self.assertEqual(set(groups), {"concrete"})
                self.check_geometry(mesh, values)

    def test_invalid_parameters_leave_no_file(self):
        bad_cases = [
            {"length": 0.0}, {"length": -0.5}, {"length": math.nan},
            {"height": 0.0}, {"height": -0.1}, {"height": math.inf},
            {"span": 0.0}, {"span": -0.4}, {"span": math.nan},
            {"notch_width": 0.0}, {"notch_width": -0.05},
            {"notch_width": math.inf},
            {"notch_depth": 0.0}, {"notch_depth": -0.025},
            {"notch_depth": math.nan},
            {"h": 0.0}, {"h": -0.01}, {"h": math.inf},
            {"notch_depth": 0.1}, {"notch_depth": 0.2},
            {"notch_width": 0.5}, {"notch_width": 0.6},
            {"span": 0.6}, {"span": 0.05}, {"span": 0.04},
            {"h": True}, {"length": "0.5"}, {"span": None},
        ]
        for overrides in bad_cases:
            values = self.params(**overrides)
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            path = Path(folder.name) / "invalid.msh"
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    generator.write_mesh(path, **values)
                self.assertFalse(path.exists())

    def test_size_limit_rejected_before_writing(self):
        for overrides, pattern in (
                ({"h": 1e-9}, "size limit"),
                ({"length": 1.0, "height": 1.0, "span": 1.0,
                  "notch_width": 0.999, "notch_depth": 0.999,
                  "h": 0.0007}, "grid cells")):
            values = self.params(**overrides)
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            path = Path(folder.name) / "too_large.msh"
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, pattern):
                    generator.write_mesh(path, **values)
                self.assertFalse(path.exists())


class ElasticBeam(unittest.TestCase):
    def test_ep134_equilibrium_symmetry_and_reciprocity(self):
        geometry = dict(length=0.35, height=0.101, span=0.25, thickness=0.0502,
                        notch_width=0.002, notch_depth=0.0507)
        for h in (0.02, 0.01):
            results = [measure(geometry, h, direct=direct) for direct in (False, True)]
            for row in results:
                self.assertAlmostEqual(row["horizontal_N"], 0., delta=1e-6)
                for key in ("left_N", "right_N"):
                    self.assertAlmostEqual(row[key], 50., delta=1e-6)
                self.assertLess(row["symmetry_error_m"], 1e-14)
                self.assertGreater(row["cmod_m"], 0.)
                self.assertGreater(row["load_point_travel_m"], 0.)
                self.assertAlmostEqual(row["reciprocal_cmod_m"] / row["cmod_m"],
                                       1., delta=1e-8)
            for key in ("cmod_m", "load_point_travel_m"):
                self.assertAlmostEqual(results[0][key] / results[1][key], 1., delta=1e-8)


class Footprint(unittest.TestCase):
    def test_path_fields_and_irreversibility(self):
        geometry = dict(length=0.35, height=0.101, span=0.25, thickness=0.0502,
                        notch_width=0.002, notch_depth=0.0507)
        case = probe(geometry, 0.02, 0.02, spectral=True, fields=True,
                     fractions=(0.5, 1.), travel=2e-5)
        first, last = case["history"]
        self.assertEqual((first["travel_m"], last["travel_m"]), (1e-5, 2e-5))
        self.assertEqual(len(case["points"]), len(first["damage"]))
        self.assertTrue(case["cells"])
        self.assertEqual(max(last["damage"]), last["max_damage"])
        self.assertTrue(all(0 <= a <= b <= 1 for a, b in zip(first["damage"], last["damage"])))
        self.assertLessEqual(last["mechanical_residual"], 1e-10)
        self.assertLessEqual(last["damage_residual"], 1e-9)
        self.assertAlmostEqual(last["work_trapezoid_J"],
                               (2 * first["force_N"] + last["force_N"]) * 5e-6)
        for fractions in ((), (0., 1.), (1., 1.), (.5, .4, 1.), (.5,), (math.nan, 1.)):
            with self.assertRaises(ValueError):
                probe(geometry, 0.02, 0.02, fractions=fractions)
        for travel in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                probe(geometry, 0.02, 0.02, travel=travel)

    def test_simulation_summary_and_units(self):
        record = dict(specimen="synthetic", role="test", source="synthetic",
                      geometry_m=dict(length=0.35, height=0.101, span=0.25, thickness=0.0502,
                                      notch_width=0.002, notch_depth=0.0507))
        args = dict(h=.02, width=.02, travel=2e-5, steps=2, gc=100.,
                    binary=None, direct=True, timeout=30)
        case = simulate(record, **args)
        self.assertEqual(case["peak_sample"], 2)
        self.assertTrue(case["peak_at_boundary"])
        self.assertTrue(case["bilateral_loading"])
        self.assertEqual(case["method"], "direct")
        for row in case["history"]:
            self.assertLess(abs(row["force_imbalance_N"]), 1e-6)
            self.assertAlmostEqual(row["work_gap_J"], row["work_trapezoid_J"]
                                   - row["elastic_J"] - row["fracture_J"])
        for key, value in (("steps", 0), ("steps", True), ("gc", -1.),
                           ("h", 0.), ("timeout", math.inf), ("travel", math.nan)):
            with self.assertRaises(ValueError):
                simulate(record, **{**args, key: value})

    def test_closed_platen_matches_prescription_and_added_steps(self):
        geometry = dict(length=.35, height=.101, span=.25, thickness=.0502,
                        notch_width=.002, notch_depth=.0507)
        record = dict(specimen="synthetic", role="test", source="synthetic",
                      geometry_m=geometry)
        args = dict(h=.02, width=.02, travel=1e-5, steps=2, gc=100.,
                    binary=None, direct=True, timeout=30)
        case = simulate(record, **args, unilateral=True, extra_fractions=(.75, .5, .25))
        self.assertFalse(case["bilateral_loading"])
        self.assertEqual(case["peak_sample"], 4)
        self.assertTrue(case["peak_at_boundary"])
        baseline = simulate(record, **{**args, "steps": 4})
        count = len(case["platen_nodes"])
        self.assertGreater(count, 0)
        for row, expected in zip(case["history"], baseline["history"], strict=True):
            self.assertEqual(row["pad_gap_m"], [0.] * count)
            self.assertTrue(all(f > 0 for f in row["pad_compression_N"]))
            self.assertAlmostEqual(row["force_N"], expected["force_N"], delta=1e-7)
            self.assertEqual(row["travel_m"], expected["travel_m"])
        for f in (0., 1., math.nan, math.inf, -.1):
            with self.assertRaises(ValueError):
                simulate(record, **args, extra_fractions=(f,))
        with self.assertRaisesRegex(ValueError, "spectral"):
            probe(geometry, .02, .02, unilateral=True)

    def test_spectral_peak_at_notch_with_point_loading(self):
        geometry = dict(length=0.35, height=0.101, span=0.25, thickness=0.0502,
                        notch_width=0.002, notch_depth=0.0507)
        case = probe(geometry, 0.01, 0., spectral=True)
        for step in case["history"]:
            self.assertEqual(step["max_damage"], step["crown_damage"])
            self.assertGreater(step["crown_damage"], step["pad_damage"])
            self.assertAlmostEqual(step["left_N"] + step["right_N"], step["force_N"], delta=1e-6)
            self.assertAlmostEqual(2 * step["elastic_J"] / step["travel_m"],
                                   step["force_N"], delta=1e-5)

    def test_isotropic_probe_balances_and_localization(self):
        geometry = dict(length=0.35, height=0.101, span=0.25, thickness=0.0502,
                        notch_width=0.002, notch_depth=0.0507)
        for width in (0., 0.04):
            case = probe(geometry, 0.01, width)
            self.assertLessEqual(case["driven_span_m"], width)
            self.assertEqual(len(case["history"]), 5)
            for step in case["history"]:
                self.assertGreater(step["cmod_m"], 0.)
                self.assertEqual(step["tensile_pad_N"], 0.)
                for key in ("left_N", "right_N"):
                    self.assertAlmostEqual(step[key] / step["force_N"], 0.5, delta=1e-8)
                self.assertAlmostEqual(2 * step["elastic_J"] / step["travel_m"],
                                       step["force_N"], delta=1e-5)
                stored = step["elastic_J"] + step["fracture_J"]
                self.assertAlmostEqual(step["work_trapezoid_J"] / stored, 1., delta=0.001)
            last = case["history"][-1]
            self.assertEqual(last["max_damage"], last["pad_damage" if width == 0 else "crown_damage"])


if __name__ == "__main__":
    unittest.main()
