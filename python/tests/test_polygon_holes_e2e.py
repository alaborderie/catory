"""Perforated plate through Blood's thermal solver and independent VTU readback."""

from collections import defaultdict
from fractions import Fraction
import math
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import catory  # noqa: E402
from catory.polygon import polygon_with_holes  # noqa: E402
from test_vtu_chain import validate_vtu  # noqa: E402

OUTER = ((0, 0), (8, 0), (8, 3), (5, 3), (5, 5), (0, 5))
HOLES = (
    ((1, 1), (1, 4), (2, 4), (2, 1)),
    ((4, 1), (4, 2), (7, 2), (7, 1)),
)
MOMENTS = (28, 100, 64, Fraction(1486, 3), 208, Fraction(622, 3))


def square_reference(refine):
    """Integrate solid unit squares and cancel their shared CCW sides."""
    moments = [Fraction()] * 6
    edges = set()
    for x in range(8):
        for y in range(5):
            if (x >= 5 and y >= 3) or (x == 1 and 1 <= y < 4) or (4 <= x < 7 and y == 1):
                continue
            cx, cy = x + Fraction(1, 2), y + Fraction(1, 2)
            terms = (1, cx, cy, cx**2 + Fraction(1, 12), cx*cy, cy**2 + Fraction(1, 12))
            moments = [a + b for a, b in zip(moments, terms)]
            square = ((x, y), (x+1, y), (x+1, y+1), (x, y+1))
            for a, b in zip(square, square[1:] + square[:1]):
                if (b, a) in edges:
                    edges.remove((b, a))
                else:
                    edges.add((a, b))

    # Merge each straight run before splitting it into 2**refine equal facets.
    reactions = defaultdict(Fraction)
    steps = 2**refine
    for (x, y), (a, b) in edges:
        u, v = a - x, b - y
        if ((x-u, y-v), (x, y)) in edges:
            continue
        while ((a, b), (a+u, b+v)) in edges:
            a, b = a + u, b + v
        dx, dy = Fraction(a - x, steps), Fraction(b - y, steps)
        for i in range(steps):
            for j in (i, i+1):
                reactions[x + j*dx, y + j*dy] += 3*dy + 2*dx
    return tuple(moments), dict(reactions)


def triangle_moments(mesh):
    """Exact T3 integration by the three edge midpoints (degree two)."""
    totals = [Fraction()] * 6
    for cell in mesh.cells:
        a, b, c = [tuple(map(Fraction, mesh.points[i])) for i in cell]
        area = ((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])) / 2
        for p, q in ((a, b), (b, c), (c, a)):
            x, y = (p[0]+q[0])/2, (p[1]+q[1])/2
            for i, term in enumerate((1, x, y, x*x, x*y, y*y)):
                totals[i] += area * term / 3
    return tuple(totals)


def thermal_model(mesh):
    return catory.ThermalModel(mesh, conductivity=50.0, thickness=0.04, temperature_unit="degC")


def prescribed_hole_loads():
    """Integrate uniform hole line loads directly in physical coordinates (refine=2).

    Heater hole [1,2]x[1,4]: q=100 W/m^2, t=0.04 m -> 4 W/m (perimeter 8 m -> +32 W).
    Cooler hole [4,7]x[1,2]: q=-50 W/m^2, t=0.04 m -> -2 W/m (perimeter 8 m -> -16 W).
    """
    load = defaultdict(float)
    for x, y, width, height, watts_per_m in ((1, 1, 1, 3, 4.0), (4, 1, 3, 1, -2.0)):
        for i in range(5):
            weight = (0.5 if i in (0, 4) else 1.0) * watts_per_m / 4.0
            for side in (0, 1):
                load[(x + i * width / 4.0, y + side * height)] += width * weight
                load[(x + side * width, y + i * height / 4.0)] += height * weight
    return dict(load)


def verify_heated_plate_balance(mesh, flux, reaction, temperature):
    """Independent nodal heat equilibrium and thermal work/dissipation identity."""
    load = prescribed_hole_loads()
    points = [tuple(p) for p in mesh.points]
    if len(set(points)) != len(points) or not load.keys() <= set(points):
        raise ValueError("missing or repeated contour point")
    if len(flux) != len(mesh.cells) or len(points) != len(reaction) or len(points) != len(temperature):
        raise ValueError("wrong array length")
    external = [load.get(p, 0.0) + r for p, r in zip(points, reaction)]
    internal = [[] for _ in points]
    dissipation = []
    for (a, b, c), (qx, qy) in zip(mesh.cells, flux):
        x, y = points[a]
        u, v = points[b]
        w, z = points[c]
        area = ((u - x) * (z - y) - (w - x) * (v - y)) / 2.0
        if not area > 0.0:
            raise ValueError("nonpositive element")
        dissipation.append(0.04 * area * (qx * qx + qy * qy) / 50.0)
        # -thickness * area * grad(N_i) . q, with cyclic opposite edge j -> k.
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            dx = points[k][0] - points[j][0]
            dy = points[k][1] - points[j][1]
            internal[i].append(0.02 * (dy * qx - dx * qy))
    for point, terms, expected in zip(points, internal, external):
        residual = math.fsum(terms) - expected
        if not math.isfinite(residual) or abs(residual) > 1e-6:
            raise ValueError(f"unbalanced heat at {point}: {residual} W")
    work = math.fsum((t - 20.0) * f for t, f in zip(temperature, external))
    loss = math.fsum(dissipation)
    if not (math.isfinite(loss) and math.isfinite(work) and loss > 0.0
            and abs(loss - work) <= 1e-5 + 1e-7 * loss):
        raise ValueError(f"thermal work mismatch {work} vs {loss} W K")


class PerforatedPlateE2E(unittest.TestCase):
    def check_vtu(self, result):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plate.vtu"
            result.write_vtu(path)
            point, cell = validate_vtu(
                path, dim=2, expected_measure=28.0, conductivity=50.0, temperature_unit="degC",
                expect_arrays={"temperature_degC", "reaction_W", "heat_flux_W_m2"},
            )
        self.assertEqual(point["temperature_degC"], tuple(result.temperature))
        self.assertEqual(point["reaction_W"], tuple(result.reaction))
        self.assertEqual(cell["heat_flux_W_m2"], tuple((x, y, 0.0) for x, y in result.flux))

    def test_affine_patch(self):
        for refine in (0, 2):
            moments, expected = square_reference(refine)
            self.assertEqual(moments, MOMENTS)
            self.assertEqual(len(expected), 14 * 2**refine)
            self.assertEqual(expected[1, 1], Fraction(7, 2**refine))
            self.assertEqual(expected[4, 1], Fraction(-3, 2**refine))
            for step in (1, -1):
                mesh = polygon_with_holes(OUTER[::step], [h[::step] for h in HOLES], refine=refine)
                self.assertEqual(triangle_moments(mesh), moments)
                boundary = mesh.nodes("boundary")
                self.assertEqual({tuple(mesh.points[i]) for i in boundary}, set(expected))
                model = thermal_model(mesh)
                for i in boundary:
                    x, y = mesh.points[i]
                    model.temperature(i, 20 + 3*x - 2*y)
                for direct in (False, True):
                    with self.subTest(refine=refine, step=step, direct=direct):
                        result = model.solve(direct=direct)
                        self.assertEqual(result.method, "ldlt" if direct else "cg")
                        t, q = result.temperature, result.reaction
                        for i, (x, y) in enumerate(mesh.points):
                            self.assertAlmostEqual(t[i], 20 + 3*x - 2*y, delta=1e-7)
                            self.assertAlmostEqual(q[i], float(expected.get((x, y), 0)),
                                                   delta=1e-6, msg=f"reaction at {(x, y)}")
                        for fx, fy in result.flux:
                            self.assertAlmostEqual(fx, -150, delta=1e-4)
                            self.assertAlmostEqual(fy, 100, delta=1e-4)
                        self.assertAlmostEqual(math.fsum(q), 0, delta=1e-6)
                        for axis, target in enumerate((168, -112)):
                            moment = math.fsum(p[axis]*r for p, r in zip(mesh.points, q))
                            self.assertAlmostEqual(moment, target, delta=1e-5)
                        power = math.fsum(value*r for value, r in zip(t, q))
                        self.assertAlmostEqual(power, 728, delta=1e-5)
                        self.check_vtu(result)

    def test_heated_and_cooled_holes(self):
        mesh = polygon_with_holes(
            OUTER, HOLES, refine=2,
            outer_boundaries={"rim": range(6)},
            hole_boundaries={"heater": [(0, i) for i in range(4)],
                             "cooler": [(1, i) for i in range(4)]},
        )
        model = thermal_model(mesh)
        model.temperature("rim", 20.0)
        model.flux("heater", 100.0)
        model.flux("cooler", -50.0)
        # Each hole has perimeter 8 m. Net entering heat is 8 * 0.04 * (100 - 50) W.
        for direct in (False, True):
            with self.subTest(direct=direct):
                result = model.solve(direct=direct)
                self.assertAlmostEqual(result.energy["boundary_flux_W"], 16, delta=1e-8)
                self.assertAlmostEqual(result.energy["imbalance_W"], 0, delta=1e-6)
                support = math.fsum(result.reaction[i] for i in mesh.nodes("rim"))
                self.assertAlmostEqual(support, -16, delta=1e-6)
                for group, sign in (("heater", 1), ("cooler", -1)):
                    change = math.fsum(result.temperature[i] - 20 for i in mesh.nodes(group))
                    self.assertGreater(sign * change, 0)
                load = prescribed_hole_loads()
                self.assertEqual(len(load), 32)
                self.assertEqual(math.fsum(load.values()), 16.0)
                self.assertEqual(math.fsum(x * f for (x, y), f in load.items()), -40.0)
                self.assertEqual(math.fsum(y * f for (x, y), f in load.items()), 56.0)
                verify_heated_plate_balance(mesh, result.flux, result.reaction, result.temperature)
                # Mutation 1: move heat between two rim supports while preserving net sum.
                a, b = list(mesh.nodes("rim"))[:2]
                bad_reactions = list(result.reaction)
                bad_reactions[a] += 0.25
                bad_reactions[b] -= 0.25
                with self.assertRaisesRegex(ValueError, "unbalanced heat"):
                    verify_heated_plate_balance(mesh, result.flux, bad_reactions, result.temperature)
                # Mutation 2: alter temperature alone on a loaded node, preserving all fluxes.
                bad_temps = list(result.temperature)
                bad_temps[[tuple(p) for p in mesh.points].index((1.0, 1.0))] += 1.0
                with self.assertRaisesRegex(ValueError, "thermal work mismatch"):
                    verify_heated_plate_balance(mesh, result.flux, result.reaction, bad_temps)
                self.check_vtu(result)


if __name__ == "__main__":
    unittest.main()
