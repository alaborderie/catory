"""Steel nodal forces of the coupled T3 tie.

With N_s the axial force of segment s and d_s its barycentric increments, the
nodal force is sum_s N_s d_s, and its work on the nodal displacements is
sum_s N_s eps_s L_s. A crossing point shared by two segments must not leave a
force of its own, and a segment keeps its accuracy however short it is.
Numerical verification only, not experimental validation.
"""
import math
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = Path(os.environ.get("REINFORCED_BINARY", ROOT / "build" / "reinforced"))
sys.path.insert(0, str(ROOT))
import pilot  # noqa: E402
import tie2d_adapter  # noqa: E402

LENGTH, HEIGHT, THICKNESS, AS = 0.8, 0.15, 0.1, 3e-4
STEEL = pilot.Steel(210e9, 500e6, 2e9)


def model(nx, ny, concrete, formulation, bar_y=(0.075, 0.075),
          bar_x=(0.0, LENGTH), area=AS):
    nodes = [(LENGTH * i / nx, HEIGHT * j / ny)
             for j in range(ny + 1) for i in range(nx + 1)]
    triangles = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 1, a + nx + 2
            triangles.extend(((a, b, d), (a, d, c)))
    fixed = tuple((j * (nx + 1), 0) for j in range(ny + 1)) + ((0, 1),)
    driven = tuple((j * (nx + 1) + nx, 0) for j in range(ny + 1))
    return pilot.CoupledTieModel(
        concrete, STEEL, THICKNESS, formulation, nodes, triangles,
        pilot.Rebar(area, bar_x[0], bar_y[0], bar_x[1], bar_y[1]), fixed, driven)


def solve_raw(text):
    """Runs the binary and returns its steel, node and global lines."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tie.txt"
        path.write_text(text, encoding="ascii")
        proc = subprocess.run([str(BINARY), str(path)], capture_output=True,
                              text=True, timeout=60)
    if proc.returncode != 0:
        raise AssertionError(proc.stderr)
    rows = {"steel": [], "node": [], "global": []}
    for line in proc.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] in rows:
            rows[fields[0]].append(fields)
    return rows


def solve(tie, load):
    return solve_raw(pilot.format_coupled_model(tie, (load,)))


def segment_sum(tie, rows):
    """Nodal forces sum_s N_s (w(q_s) - w(p_s)) e, in exact rationals."""
    segments = pilot.partition_bar(tie.nodes, tie.triangles, tie.rebar)
    axial = [Q(float(fields[14])) for fields in rows["steel"]]
    if len(axial) != len(segments):
        raise AssertionError("segment count differs")
    dx = tie.rebar.qx - tie.rebar.px
    dy = tie.rebar.qy - tie.rebar.py
    direction = (Q(dx / math.hypot(dx, dy)), Q(dy / math.hypot(dx, dy)))

    def weights(x, y, corners):
        (x0, y0), (x1, y1), (x2, y2) = corners
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / det
        v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / det
        return 1 - u - v, u, v

    forces = [[Q(0), Q(0)] for _ in tie.nodes]
    for force, segment in zip(axial, segments):
        corners = [tuple(map(Q, tie.nodes[n])) for n in segment.nodes]
        start = weights(Q(segment.px), Q(segment.py), corners)
        end = weights(Q(segment.qx), Q(segment.qy), corners)
        for node, a, b in zip(segment.nodes, start, end):
            for axis in range(2):
                forces[node][axis] += force * (b - a) * direction[axis]
    return segments, [[float(v) for v in pair] for pair in forces]


def steel_work(rows):
    """Work of the nodal steel forces, and sum_s N_s eps_s L_s."""
    nodal = sum(Q(float(f[7 + axis])) * Q(float(f[3 + axis]))
                for f in rows["node"] for axis in range(2))
    axial = sum(Q(float(f[14])) * Q(float(f[4])) * Q(float(f[3]))
                for f in rows["steel"])
    return float(nodal), float(axial)


class SteelScatter(unittest.TestCase):
    def check_forces(self, tie, rows, work_rel):
        segments, expected = segment_sum(tie, rows)
        scale = max(abs(v) for pair in expected for v in pair)
        self.assertGreater(scale, 0.0)
        for fields in rows["node"]:
            node = int(fields[2])
            for axis in range(2):
                self.assertAlmostEqual(float(fields[7 + axis]),
                                       expected[node][axis],
                                       delta=work_rel * scale)
        nodal, axial = steel_work(rows)
        self.assertAlmostEqual(nodal, axial, delta=work_rel * abs(axial))
        return segments, expected

    def test_refined_mazars_tie_states_stay_uniform(self):
        # Meshes on which the adapter's 1e-15 strain uniformity threshold is
        # sensitive to a spurious force at the crossing points.
        concrete = pilot.MazarsConcrete(30e9, 0.0, 1e-4, 0.8, 1e4)
        loads = (0.0, 4e-05, 0.0002, 0.0008, 0.0024, 0.0032, 0.0008, 0.0)
        for formulation, nx, ny in (("local_net_volume", 20, 11),
                                    ("uniform_smeared_net", 16, 9)):
            with self.subTest(formulation=formulation, nx=nx, ny=ny):
                result = pilot.solve_coupled_tie(
                    model(nx, ny, concrete, formulation), loads,
                    binary=BINARY, timeout=120.0)
                history = tie2d_adapter.build_history_payload(result)
                self.assertEqual(len(history["steps"]), len(loads))

    def shifted_tie(self, shift):
        """A straight tie with every shared point moved along the bar."""
        tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.0), "local_net_volume")
        lines = pilot.format_coupled_model(tie, (4e-05,)).splitlines()
        segments = [i for i, line in enumerate(lines)
                    if line.startswith("segment ")]
        for before, after in zip(segments, segments[1:]):
            left, right = lines[before].split(), lines[after].split()
            self.assertEqual(left[-2:], right[-4:-2])
            moved = format(float(right[-4]) + shift, ".17g")
            left[-2] = right[-4] = moved
            lines[before], lines[after] = " ".join(left), " ".join(right)
        rows = solve_raw("\n".join(lines) + "\n")
        self.assertEqual(len(rows["steel"]), len(segments))
        return tie, rows

    def test_crossing_point_off_the_shared_edge_leaves_no_force(self):
        # A point 2**-48 m off the shared edge, the size of a rounding, has
        # different weights in the two neighbouring triangles. Loading it once
        # per segment leaves a spurious force of about N * 2**-48 / 0.2 at
        # interior nodes. Loaded once, a point cannot pass on more than the
        # jump of the axial force.
        tie, rows = self.shifted_tie(2.0 ** -48)
        axial = [float(fields[14]) for fields in rows["steel"]]
        jumps = math.fsum(abs(b - a) for a, b in zip(axial, axial[1:]))
        checked = 0
        for fields in rows["node"]:
            x = tie.nodes[int(fields[2])][0]
            if x in (0.0, LENGTH):
                continue
            checked += 1
            self.assertLessEqual(abs(float(fields[7])), jumps * (1 + 1e-12))
        self.assertGreater(checked, 0)

    def test_tiny_end_segments_in_both_orientations(self):
        # A bar end that rounding leaves just past a mesh line makes a segment
        # whose own direction is badly rounded. The bar has one direction. The
        # steel is heavy so that any error shows.
        for bar_x, bar_y in (((0.013, 0.6 + 1e-11), (0.023, 0.126)),
                             ((0.2 - 1e-11, 0.73), (0.031, 0.119))):
            forces = []
            for way in (1, -1):
                with self.subTest(bar_x=bar_x[::way]):
                    tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.2),
                                "uniform_smeared_net", bar_y=bar_y[::way],
                                bar_x=bar_x[::way], area=0.01)
                    rows = solve(tie, 4e-05)
                    nodal = [[float(f[7]), float(f[8])] for f in rows["node"]]
                    forces.append(nodal)
                    segments, _ = self.check_forces(tie, rows, 1e-12)
                    tiny = segments[-1 if (way == 1) == (bar_x[0] == 0.013)
                                    else 0]
                    self.assertLess(tiny.length, 1e-10)
                    largest = max(abs(float(f[14])) for f in rows["steel"])
                    for axis in range(2):
                        self.assertLessEqual(
                            abs(math.fsum(pair[axis] for pair in nodal)),
                            1e-12 * largest)
            scale = max(abs(v) for pair in forces[0] for v in pair)
            for one, other in zip(*forces):
                for a, b in zip(one, other):
                    self.assertAlmostEqual(a, b, delta=1e-12 * scale)

    def test_inclined_bar_through_vertices_matches_segment_by_segment_sum(self):
        # y = 0.025 + x/8 passes through mesh vertices at x = 0.2 and x = 0.6.
        tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.2),
                    "uniform_smeared_net", bar_y=(0.025, 0.125))
        _, expected = self.check_forces(tie, solve(tie, 4e-05), 1e-12)
        self.assertTrue(any(abs(pair[1]) > 1.0 for pair in expected))

    def test_short_segment_inside_a_chain(self):
        # Passing 1e-9 m above the vertex (0.2, 0.05) cuts a corner there.
        tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.2),
                    "uniform_smeared_net",
                    bar_y=(0.025 + 1e-9, 0.125 + 1e-9))
        segments, _ = self.check_forces(tie, solve(tie, 4e-05), 1e-12)
        lengths = [segment.length for segment in segments]
        self.assertLess(min(lengths[1:-1]), 1e-7)

    def test_short_bar_keeps_its_forces(self):
        # One ULP long inside a triangle, then 1e-7 m long across the edge
        # x = 0.2. A difference of the rounded end weights would lose the first
        # bar entirely; its increments must come from Q - P.
        for bar_x, count, rel in (
                ((0.015, math.nextafter(0.015, 1.0)), 1, 1e-12),
                ((0.2 - 5e-8, 0.2 + 5e-8), 2, 1e-7)):
            with self.subTest(bar_x=bar_x):
                tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.2),
                            "uniform_smeared_net", bar_x=bar_x)
                segments, _ = self.check_forces(tie, solve(tie, 4e-05), rel)
                self.assertEqual(len(segments), count)

    def test_bar_across_the_load_keeps_the_work_identity(self):
        # The nodes move far more than this bar stretches, so anything but one
        # reference force per bar shows the rigid motion in its work. It ends
        # 1e-13 m above the bottom edge.
        tie = model(8, 5, pilot.ElasticConcrete(30e9, 0.2),
                    "uniform_smeared_net", area=0.01,
                    bar_x=(0.24519106501886345, 0.2028838716412909),
                    bar_y=(0.09670146309834873, 1.168033206074557e-13))
        nodal, axial = steel_work(solve(tie, 4e-05))
        self.assertAlmostEqual(nodal, axial, delta=1e-12 * abs(axial))

    def test_stressed_tiny_first_segment_keeps_the_work_identity(self):
        # 8e-10 m before the line x = 0.4, then 0.2 m beyond it. The tiny
        # segment carries 13 times the force of the long one.
        tie = model(4, 3, pilot.ElasticConcrete(30e9, 0.2),
                    "uniform_smeared_net", area=0.01,
                    bar_x=(0.3999999992107974, 0.5996280563225677),
                    bar_y=(0.15, 0.1499998178931078))
        nodal, axial = steel_work(solve(tie, 4e-05))
        self.assertAlmostEqual(nodal, axial, delta=1e-12 * abs(axial))

    def test_tangent_matches_the_reaction_on_a_non_affine_tie(self):
        # Central difference of the driven reaction against the condensed
        # tangent, with damaged concrete and an inclined bar.
        tie = model(4, 3, pilot.MazarsConcrete(30e9, 0.2, 1e-4, 0.8, 1e4),
                    "uniform_smeared_net", bar_y=(0.025, 0.125))
        load, step = 1.2e-4, 1.2e-8
        low, mid, high = (solve(tie, load + k * step) for k in (-1, 0, 1))
        strains = [float(fields[4]) for fields in mid["steel"]]
        self.assertGreater(max(strains) - min(strains), 1e-6)
        difference = (float(high["global"][0][20])
                      - float(low["global"][0][20])) / (2 * step)
        tangent = float(mid["global"][0][9])
        self.assertAlmostEqual(difference, tangent, delta=1e-5 * abs(tangent))


if __name__ == "__main__":
    unittest.main()
