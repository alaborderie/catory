"""End-to-end engineering tests for `catory.polygon` through the real `plane` solver and VTU readback."""

from fractions import Fraction
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import catory  # noqa: E402
from catory.polygon import polygon  # noqa: E402
from test_vtu_chain import MECHANICAL, validate_vtu  # noqa: E402

L_BRACKET = (
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 1.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (0.0, 2.0),
)

# Plane stress affine patch witness:
# E = 30 GPa, nu = 0.2, thickness = 0.04 m
# u(x, y) = (3 x + 2 y) * 1e-5 m, v(x, y) = (x - 2 y) * 1e-5 m
E = 30e9
NU = 0.2
THICKNESS = 0.04
K = 1e-5
SIGMA_XX = 812_500.0
SIGMA_YY = -437_500.0
SIGMA_XY = 375_000.0
EXACT_ENERGY_J = 3.55


def affine_displacement(x, y):
    return ((3.0 * x + 2.0 * y) * K, (x - 2.0 * y) * K)


def expected_nodal_reactions(mesh, boundary_facets):
    """Exact nodal reactions on a CCW boundary for uniform stress (SIGMA_XX, SIGMA_YY, SIGMA_XY).

    For each CCW boundary segment (p0 -> p1), outward normal * length is (dy, -dx).
    Constant traction integrates to half of the segment force on each endpoint.
    """
    rx = [0.0] * len(mesh.points)
    ry = [0.0] * len(mesh.points)
    for u, v in boundary_facets:
        x0, y0 = mesh.points[u]
        x1, y1 = mesh.points[v]
        dx = x1 - x0
        dy = y1 - y0
        fx = THICKNESS * (SIGMA_XX * dy - SIGMA_XY * dx)
        fy = THICKNESS * (SIGMA_XY * dy - SIGMA_YY * dx)
        rx[u] += 0.5 * fx
        ry[u] += 0.5 * fy
        rx[v] += 0.5 * fx
        ry[v] += 0.5 * fy
    return list(zip(rx, ry))


class PolygonPlanePatchE2E(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_l_bracket_affine_patch_and_vtu_readback(self):
        # Verify analytical constants with exact rationals independently.
        q_e, q_nu, q_t, q_k = Fraction(30 * 10**9), Fraction(1, 5), Fraction(1, 25), Fraction(1, 100000)
        self.assertEqual(q_e * q_k * (3 - 2 * q_nu) / (1 - q_nu**2), Fraction(812500))
        self.assertEqual(q_e * q_k * (-2 + 3 * q_nu) / (1 - q_nu**2), Fraction(-437500))
        self.assertEqual(q_e * q_k * 3 / (2 * (1 + q_nu)), Fraction(375000))

        for contour_name, contour in (("ccw", L_BRACKET), ("cw", tuple(reversed(L_BRACKET)))):
            for refine in (0, 2):
                for direct in (False, True):
                    with self.subTest(contour=contour_name, refine=refine, direct=direct):
                        mesh = polygon(contour, refine=refine)
                        model = catory.PlaneModel(mesh, young=E, poisson=NU, thickness=THICKNESS)
                        boundary_nodes = mesh.nodes("boundary")
                        for node in boundary_nodes:
                            x, y = mesh.points[node]
                            ux, uy = affine_displacement(x, y)
                            model.fix(node, ux=ux, uy=uy)

                        result = model.solve(direct=direct)
                        self.assertEqual(result.method, "ldlt" if direct else "cg")

                        # 1. Displacements at every node (including interior nodes for refine=2).
                        for idx, (x, y) in enumerate(mesh.points):
                            ux_ex, uy_ex = affine_displacement(x, y)
                            ux, uy = result.displacement[idx]
                            self.assertAlmostEqual(ux, ux_ex, delta=1e-12)
                            self.assertAlmostEqual(uy, uy_ex, delta=1e-12)

                        # 2. Constant element stresses on every triangle.
                        for sxx, syy, sxy in result.stress:
                            self.assertAlmostEqual(sxx, SIGMA_XX, delta=1e-2)
                            self.assertAlmostEqual(syy, SIGMA_YY, delta=1e-2)
                            self.assertAlmostEqual(sxy, SIGMA_XY, delta=1e-2)

                        # 3. Nodal reactions at every boundary corner, edge midpoint, and interior node.
                        expected_r = expected_nodal_reactions(mesh, mesh.group("boundary"))
                        for idx, ((rx, ry), (ex_rx, ex_ry)) in enumerate(
                            zip(result.reaction, expected_r)
                        ):
                            self.assertAlmostEqual(rx, ex_rx, delta=1e-4, msg=f"node {idx} Rx")
                            self.assertAlmostEqual(ry, ex_ry, delta=1e-4, msg=f"node {idx} Ry")

                        # 4. Global force and moment equilibrium.
                        sum_rx = math.fsum(r[0] for r in result.reaction)
                        sum_ry = math.fsum(r[1] for r in result.reaction)
                        sum_mz = math.fsum(
                            x * ry - y * rx
                            for (x, y), (rx, ry) in zip(mesh.points, result.reaction)
                        )
                        self.assertAlmostEqual(sum_rx, 0.0, delta=1e-4)
                        self.assertAlmostEqual(sum_ry, 0.0, delta=1e-4)
                        self.assertAlmostEqual(sum_mz, 0.0, delta=1e-4)

                        # 5. Exact strain energy W = 0.5 * sum(u . R) = 3.55 J.
                        energy = 0.5 * math.fsum(
                            u[0] * r[0] + u[1] * r[1]
                            for u, r in zip(result.displacement, result.reaction)
                        )
                        self.assertAlmostEqual(energy, EXACT_ENERGY_J, delta=1e-7)

                        # 6. VTU export and independent readback.
                        vtu_path = self.folder / f"l_bracket_{contour_name}_r{refine}_{result.method}.vtu"
                        result.write_vtu(vtu_path)
                        point_data, cell_data = validate_vtu(
                            vtu_path,
                            dim=2,
                            expected_measure=4.0,
                            young=E,
                            poisson=NU,
                            expect_arrays=MECHANICAL,
                        )
                        self.assertEqual(len(point_data["displacement_m"]), len(mesh.points))
                        self.assertEqual(len(cell_data["stress_Pa"]), len(mesh.cells))
                        for stress in cell_data["stress_Pa"]:
                            self.assertAlmostEqual(stress[0], SIGMA_XX, delta=1e-2)
                            self.assertAlmostEqual(stress[1], SIGMA_YY, delta=1e-2)
                            self.assertAlmostEqual(stress[3], SIGMA_XY, delta=1e-2)

    def test_named_boundary_groups_on_cw_l_bracket_load_case(self):
        # CW L-bracket: edge 5 is bottom (y=0), edge 4 is right vertical (x=3, y in [0,1]).
        cw = ((0.0, 0.0), (0.0, 2.0), (1.0, 2.0), (1.0, 1.0), (3.0, 1.0), (3.0, 0.0))
        mesh = polygon(cw, boundaries={"bottom": [5], "right": [4]}, refine=2)
        model = catory.PlaneModel(mesh, young=E, poisson=NU, thickness=THICKNESS)
        model.clamp("bottom")
        model.traction("right", ty=-1e6)  # -40 kN total vertical load on 1 m x 0.04 m
        result = model.solve(direct=True)

        total_ry = math.fsum(result.reaction[n][1] for n in mesh.nodes("bottom"))
        self.assertAlmostEqual(total_ry, 40_000.0, delta=1e-2)
        mean_uy_right = math.fsum(result.displacement[n][1] for n in mesh.nodes("right")) / len(mesh.nodes("right"))
        self.assertLess(mean_uy_right, 0.0)

        vtu_path = self.folder / "l_bracket_load.vtu"
        result.write_vtu(vtu_path)
        validate_vtu(
            vtu_path,
            dim=2,
            expected_measure=4.0,
            young=E,
            poisson=NU,
            expect_arrays=MECHANICAL,
        )


if __name__ == "__main__":
    unittest.main()
