"""Principal stress post-processing, nodal averaging and strict refusals."""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import (PrincipalStress2D, PrincipalStress3D,  # noqa: E402
                    element_principal_stresses, nodal_stress_average,
                    principal_stresses_2d, principal_stresses_3d)


def _rotation(axis, angle):
    x, y, z = axis
    norm = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / norm, y / norm, z / norm
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def _rotate_tensor_3d(tensor, q):
    result = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            result[i][j] = sum(
                q[r][i] * tensor[r][s] * q[s][j]
                for r in range(3) for s in range(3))
    return result


def _components_3d(tensor):
    return (tensor[0][0], tensor[1][1], tensor[2][2],
            tensor[0][1], tensor[1][2], tensor[0][2])


def _components_2d(tensor):
    return tensor[0][0], tensor[1][1], tensor[0][1]


class Analytic2DTests(unittest.TestCase):
    def test_uniaxial_tension(self):
        result = principal_stresses_2d(120.0, 0.0, 0.0)
        self.assertIsInstance(result, PrincipalStress2D)
        self.assertEqual((result.sigma_1_Pa, result.sigma_2_Pa,
                          result.sigma_3_Pa), (120.0, 0.0, 0.0))
        self.assertEqual(result.principal_in_plane, (120.0, 0.0))
        self.assertAlmostEqual(result.angle_rad, 0.0, places=15)
        self.assertTrue(math.isclose(result.von_mises_Pa, 120.0,
                                     rel_tol=1e-14))
        self.assertTrue(math.isclose(result.tresca_Pa, 120.0,
                                     rel_tol=1e-14))
        self.assertTrue(math.isclose(result.hydrostatic_Pa, 40.0,
                                     rel_tol=1e-14))
        self.assertEqual(result.hydrostatic_Pa, result.mean_stress_Pa)
        self.assertEqual(result.tresca_Pa,
                         result.sigma_1_Pa - result.sigma_3_Pa)

    def test_pure_shear_and_angle_domain(self):
        result = principal_stresses_2d(0.0, 0.0, 50.0)
        self.assertEqual((result.sigma_1_Pa, result.sigma_2_Pa,
                          result.sigma_3_Pa), (50.0, 0.0, -50.0))
        self.assertEqual(result.principal_in_plane, (50.0, -50.0))
        self.assertTrue(math.isclose(result.angle_rad, math.pi / 4.0,
                                     rel_tol=1e-14))
        self.assertTrue(math.isclose(result.von_mises_Pa, 50.0 * math.sqrt(3.0),
                                     rel_tol=1e-14))
        self.assertTrue(math.isclose(result.tresca_Pa, 100.0, rel_tol=1e-14))
        self.assertEqual(result.hydrostatic_Pa, 0.0)
        negative = principal_stresses_2d(0.0, 0.0, -50.0)
        self.assertTrue(math.isclose(negative.angle_rad, -math.pi / 4.0,
                                     rel_tol=1e-14))
        # sxy = -0.0 must stay in (-pi/2, pi/2].
        boundary = principal_stresses_2d(1.0, 2.0, -0.0)
        self.assertEqual(boundary.angle_rad, math.pi / 2.0)
        self.assertGreater(boundary.angle_rad, -math.pi / 2.0)
        self.assertLessEqual(boundary.angle_rad, math.pi / 2.0)

    def test_hydrostatic_compression_and_plane_strain_szz(self):
        hydro = principal_stresses_2d(-80.0, -80.0, 0.0, szz=-80.0)
        self.assertEqual((hydro.sigma_1_Pa, hydro.sigma_2_Pa,
                          hydro.sigma_3_Pa), (-80.0, -80.0, -80.0))
        self.assertEqual(hydro.principal_in_plane, (-80.0, -80.0))
        self.assertEqual(hydro.angle_rad, 0.0)
        self.assertEqual(hydro.von_mises_Pa, 0.0)
        self.assertEqual(hydro.tresca_Pa, 0.0)
        self.assertEqual(hydro.hydrostatic_Pa, -80.0)
        plane_strain = principal_stresses_2d(100.0, 0.0, 0.0, szz=30.0)
        self.assertEqual((plane_strain.sigma_1_Pa, plane_strain.sigma_2_Pa,
                          plane_strain.sigma_3_Pa), (100.0, 30.0, 0.0))
        self.assertEqual(plane_strain.principal_in_plane, (100.0, 0.0))
        self.assertEqual(plane_strain.tresca_Pa,
                         plane_strain.sigma_1_Pa - plane_strain.sigma_3_Pa)
        self.assertTrue(math.isclose(plane_strain.hydrostatic_Pa,
                                     130.0 / 3.0, rel_tol=1e-14))
        # Out-of-plane stress between in-plane eigenvalues tests 3D sorting.
        middle = principal_stresses_2d(10.0, -10.0, 0.0, szz=50.0)
        self.assertEqual((middle.sigma_1_Pa, middle.sigma_2_Pa,
                          middle.sigma_3_Pa), (50.0, 10.0, -10.0))
        self.assertEqual(middle.principal_in_plane, (10.0, -10.0))
        self.assertEqual(middle.tresca_Pa, 60.0)
        expected_vm = math.sqrt(2800.0)
        self.assertTrue(math.isclose(middle.von_mises_Pa, expected_vm,
                                     rel_tol=1e-14))


class Analytic3DTests(unittest.TestCase):
    def test_uniaxial_tension_and_invariants(self):
        result = principal_stresses_3d(120.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertIsInstance(result, PrincipalStress3D)
        self.assertEqual(result.principal_stresses, (120.0, 0.0, 0.0))
        self.assertEqual(result.directions,
                         ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        self.assertTrue(math.isclose(result.von_mises_Pa, 120.0,
                                     rel_tol=1e-14))
        self.assertEqual(result.tresca_Pa, 120.0)
        self.assertEqual(result.hydrostatic_Pa, 40.0)
        self.assertEqual(result.mean_stress_Pa, 40.0)
        self.assertEqual(result.i1_Pa, 120.0)
        self.assertTrue(math.isclose(result.j2_Pa2, 4800.0, rel_tol=1e-14))
        self.assertTrue(math.isclose(result.j3_Pa3, 128000.0, rel_tol=1e-14))
        self.assertTrue(math.isclose(result.triaxiality, 1.0 / 3.0,
                                     rel_tol=1e-14))
        self.assertTrue(math.isclose(
            result.octahedral_shear_Pa,
            math.sqrt(2.0 / 3.0) * 120.0, rel_tol=1e-14))

    def test_pure_shear_and_hydrostatic_compression(self):
        shear = principal_stresses_3d(0.0, 0.0, 0.0, 50.0, 0.0, 0.0)
        self.assertTrue(math.isclose(shear.sigma_1_Pa, 50.0, rel_tol=1e-14))
        self.assertTrue(math.isclose(shear.sigma_2_Pa, 0.0, abs_tol=1e-14))
        self.assertTrue(math.isclose(shear.sigma_3_Pa, -50.0, rel_tol=1e-14))
        self.assertTrue(math.isclose(
            shear.von_mises_Pa, 50.0 * math.sqrt(3.0), rel_tol=1e-14))
        self.assertTrue(math.isclose(shear.tresca_Pa, 100.0, rel_tol=1e-14))
        self.assertEqual(shear.hydrostatic_Pa, 0.0)
        self.assertEqual(shear.triaxiality, 0.0)
        hydro = principal_stresses_3d(-80.0, -80.0, -80.0, 0.0, 0.0, 0.0)
        self.assertEqual(hydro.principal_stresses, (-80.0, -80.0, -80.0))
        self.assertEqual(hydro.directions,
                         ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        self.assertEqual(hydro.von_mises_Pa, 0.0)
        self.assertEqual(hydro.tresca_Pa, 0.0)
        self.assertEqual(hydro.hydrostatic_Pa, -80.0)
        self.assertEqual(hydro.i1_Pa, -240.0)
        self.assertEqual(hydro.j2_Pa2, 0.0)
        self.assertEqual(hydro.j3_Pa3, 0.0)
        self.assertIsNone(hydro.triaxiality)
        zero = principal_stresses_3d(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(zero.triaxiality, 0.0)
        self.assertEqual(zero.von_mises_Pa, 0.0)
        self.assertEqual(zero.j2_Pa2, 0.0)
        self.assertEqual(zero.j3_Pa3, 0.0)

    def test_arbitrary_rotation_recovers_eigenvalues_and_vectors(self):
        eigenvalues = (120.0, -30.0, -90.0)
        diagonal = [[eigenvalues[i] if i == j else 0.0
                     for j in range(3)] for i in range(3)]
        rotation = _rotation((1.0, 2.0, 3.0), 0.7)
        tensor = _rotate_tensor_3d(diagonal, rotation)
        result = principal_stresses_3d(*_components_3d(tensor))
        for got, expected in zip(result.principal_stresses, eigenvalues):
            self.assertTrue(math.isclose(got, expected, rel_tol=1e-12,
                                         abs_tol=1e-12))
        self.assertTrue(math.isclose(result.tresca_Pa, 210.0, rel_tol=1e-12))
        self.assertTrue(math.isclose(result.hydrostatic_Pa, 0.0,
                                     abs_tol=1e-12))
        self.assertTrue(math.isclose(result.i1_Pa, 0.0, abs_tol=1e-12))
        expected_vm = math.sqrt(0.5 * (
            (120.0 + 30.0) ** 2 + (-30.0 + 90.0) ** 2
            + (-90.0 - 120.0) ** 2))
        self.assertTrue(math.isclose(result.von_mises_Pa, expected_vm,
                                     rel_tol=1e-12))
        self.assertTrue(math.isclose(
            result.octahedral_shear_Pa,
            math.sqrt(2.0 / 3.0) * expected_vm, rel_tol=1e-12))
        # Reconstruct the original tensor from the returned eigenpairs.
        for i in range(3):
            for j in range(3):
                reconstructed = sum(
                    result.principal_stresses[k]
                    * result.directions[k][i] * result.directions[k][j]
                    for k in range(3))
                self.assertLessEqual(abs(reconstructed - tensor[i][j]),
                                     1e-11 * 120.0)
        for vector in result.directions:
            dominant = max(range(3), key=lambda index: abs(vector[index]))
            self.assertGreater(vector[dominant], 0.0)
        determinant = (
            result.directions[0][0] * (
                result.directions[1][1] * result.directions[2][2]
                - result.directions[1][2] * result.directions[2][1])
            - result.directions[0][1] * (
                result.directions[1][0] * result.directions[2][2]
                - result.directions[1][2] * result.directions[2][0])
            + result.directions[0][2] * (
                result.directions[1][0] * result.directions[2][1]
                - result.directions[1][1] * result.directions[2][0]))
        self.assertTrue(math.isclose(determinant, 1.0, abs_tol=1e-12))

    def test_degenerate_eigenvalues_remain_orthonormal(self):
        rotation = _rotation((2.0, -1.0, 0.5), 0.9)
        for eigenvalues in ((100.0, 50.0, 50.0), (100.0, 100.0, 50.0),
                            (40.0, 40.0, 40.0)):
            with self.subTest(eigenvalues=eigenvalues):
                diagonal = [[eigenvalues[i] if i == j else 0.0
                             for j in range(3)] for i in range(3)]
                tensor = _rotate_tensor_3d(diagonal, rotation)
                result = principal_stresses_3d(*_components_3d(tensor))
                for got, expected in zip(result.principal_stresses,
                                         sorted(eigenvalues, reverse=True)):
                    self.assertTrue(math.isclose(got, expected, rel_tol=1e-12,
                                                 abs_tol=1e-12))
                vectors = result.directions
                for i in range(3):
                    self.assertTrue(math.isclose(
                        sum(value * value for value in vectors[i]), 1.0,
                        abs_tol=1e-12))
                    for j in range(i + 1, 3):
                        self.assertTrue(math.isclose(
                            sum(vectors[i][k] * vectors[j][k]
                                for k in range(3)), 0.0, abs_tol=1e-12))
                determinant = (
                    vectors[0][0] * (vectors[1][1] * vectors[2][2]
                                     - vectors[1][2] * vectors[2][1])
                    - vectors[0][1] * (vectors[1][0] * vectors[2][2]
                                       - vectors[1][2] * vectors[2][0])
                    + vectors[0][2] * (vectors[1][0] * vectors[2][1]
                                       - vectors[1][1] * vectors[2][0]))
                self.assertTrue(math.isclose(determinant, 1.0, abs_tol=1e-12))
                for i in range(3):
                    for j in range(3):
                        reconstructed = sum(
                            result.principal_stresses[k] * vectors[k][i]
                            * vectors[k][j] for k in range(3))
                        self.assertLessEqual(
                            abs(reconstructed - tensor[i][j]), 1e-10 * 100.0)


class RotationInvarianceTests(unittest.TestCase):
    def assertInvariantsEqual(self, first, second, scale):
        for name in ("von_mises_Pa", "tresca_Pa", "hydrostatic_Pa",
                     "mean_stress_Pa", "octahedral_shear_Pa"):
            self.assertTrue(math.isclose(
                getattr(first, name), getattr(second, name),
                rel_tol=1e-12, abs_tol=1e-12 * scale), name)

    def test_2d_rotation_invariance(self):
        original = [[60.0, 30.0], [30.0, -20.0]]
        angle = 0.37
        c, s = math.cos(angle), math.sin(angle)
        q = [[c, -s], [s, c]]
        rotated = [[
            sum(q[r][i] * original[r][t] * q[t][j]
                for r in range(2) for t in range(2))
            for j in range(2)] for i in range(2)]
        first = principal_stresses_2d(
            original[0][0], original[1][1], original[0][1], szz=-5.0)
        second = principal_stresses_2d(
            rotated[0][0], rotated[1][1], rotated[0][1], szz=-5.0)
        self.assertInvariantsEqual(first, second, 100.0)
        for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa"):
            self.assertTrue(math.isclose(
                getattr(first, name), getattr(second, name),
                rel_tol=1e-12, abs_tol=1e-12 * 100.0))
        for left, right in zip(first.principal_in_plane,
                               second.principal_in_plane):
            self.assertTrue(math.isclose(left, right, rel_tol=1e-12,
                                         abs_tol=1e-12 * 100.0))

    def test_3d_rotation_invariance(self):
        rotation = _rotation((1.0, -2.0, 3.0), 0.55)
        second_rotation = _rotation((-2.0, 1.0, 0.5), 1.2)
        base = [[70.0, 20.0, -10.0], [20.0, -30.0, 15.0],
                [-10.0, 15.0, 10.0]]
        rotated = _rotate_tensor_3d(base, rotation)
        rotated_twice = _rotate_tensor_3d(
            rotated, second_rotation)
        first = principal_stresses_3d(*_components_3d(rotated))
        second = principal_stresses_3d(*_components_3d(rotated_twice))
        self.assertInvariantsEqual(first, second, 100.0)
        for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa",
                     "i1_Pa"):
            self.assertTrue(math.isclose(
                getattr(first, name), getattr(second, name),
                rel_tol=1e-12, abs_tol=1e-12 * 100.0))
        self.assertTrue(math.isclose(first.j2_Pa2, second.j2_Pa2,
                                     rel_tol=1e-12))
        self.assertTrue(math.isclose(first.j3_Pa3, second.j3_Pa3,
                                     rel_tol=1e-11, abs_tol=1e-11 * 1e6))
        self.assertTrue(math.isclose(first.triaxiality, second.triaxiality,
                                     rel_tol=1e-12))


class ExtremeScaleTests(unittest.TestCase):
    def assertScaled(self, value, reference, scale, ratio):
        self.assertTrue(math.isfinite(value))
        expected = reference * ratio
        self.assertTrue(math.isclose(value, expected, rel_tol=1e-12,
                                     abs_tol=1e-15 * abs(scale)))

    def test_2d_extreme_scales_without_underflow_or_overflow(self):
        base = (0.6, -0.2, 0.3, -0.05)
        reference = principal_stresses_2d(base[0], base[1], base[2],
                                          szz=base[3])
        for scale in (1e-200, 1e307):
            with self.subTest(scale=scale):
                result = principal_stresses_2d(
                    base[0] * scale, base[1] * scale, base[2] * scale,
                    szz=base[3] * scale)
                self.assertGreater(result.sigma_1_Pa, 0.0)
                self.assertGreater(result.von_mises_Pa, 0.0)
                self.assertGreater(result.tresca_Pa, 0.0)
                for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa",
                             "von_mises_Pa", "tresca_Pa", "hydrostatic_Pa",
                             "mean_stress_Pa", "octahedral_shear_Pa"):
                    self.assertScaled(
                        getattr(result, name), getattr(reference, name),
                        scale, scale)
                self.assertEqual(result.angle_rad, reference.angle_rad)
                json.dumps(result.to_dict(), allow_nan=False)

    def test_3d_extreme_scales_without_underflow_or_overflow(self):
        base = (0.6, -0.2, 0.15, 0.3, -0.25, 0.1)
        reference = principal_stresses_3d(*base)
        for scale in (1e-200, 1e307):
            with self.subTest(scale=scale):
                result = principal_stresses_3d(*(component * scale
                                                 for component in base))
                self.assertGreater(result.sigma_1_Pa, 0.0)
                self.assertGreater(result.von_mises_Pa, 0.0)
                self.assertGreater(result.octahedral_shear_Pa, 0.0)
                for name in ("sigma_1_Pa", "sigma_2_Pa", "sigma_3_Pa",
                             "von_mises_Pa", "tresca_Pa", "hydrostatic_Pa",
                             "mean_stress_Pa", "i1_Pa",
                             "octahedral_shear_Pa"):
                    self.assertScaled(
                        getattr(result, name), getattr(reference, name),
                        scale, scale)
                self.assertTrue(math.isclose(
                    result.triaxiality, reference.triaxiality,
                    rel_tol=1e-12))
                # j2 (squared) and j3 (cubed) are not representable here.
                self.assertIsNone(result.j2_Pa2)
                self.assertIsNone(result.j3_Pa3)
                for vector in result.directions:
                    self.assertTrue(math.isclose(
                        sum(value * value for value in vector), 1.0,
                        abs_tol=1e-12))
                json.dumps(result.to_dict(), allow_nan=False)

    def test_extreme_nodal_average(self):
        tiny = 1e-200
        fake_mesh = _MeshLike(
            points=((0.0, 0.0), (tiny, 0.0), (0.0, tiny)),
            cells=((0, 1, 2),))
        stress = (0.6 * tiny, -0.2 * tiny, 0.3 * tiny)
        averaged = nodal_stress_average(fake_mesh, [stress])
        self.assertEqual(len(averaged), 3)
        for row in averaged:
            self.assertTrue(math.isclose(row[0], stress[0], rel_tol=1e-12))
            self.assertTrue(math.isclose(row[1], stress[1], rel_tol=1e-12))
            self.assertTrue(math.isclose(row[2], stress[2], rel_tol=1e-12))
        huge = 1e307
        huge_mesh = _MeshLike(
            points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            cells=((0, 1, 2),))
        huge_stress = (0.6 * huge, -0.2 * huge, 0.3 * huge)
        averaged_huge = nodal_stress_average(huge_mesh, [huge_stress])
        for row in averaged_huge:
            self.assertEqual(row, huge_stress)


class ResultIntegrationTests(unittest.TestCase):
    E = 1000.0
    NU = 0.25

    def test_mechanical_result_2d_and_3d_and_raw_tuples(self):
        mesh2 = catory.rectangle(1.0, 1.0, 1, 1)
        mechanical2 = catory.MechanicalResult(
            mesh=mesh2,
            displacement=[(0.0, 0.0)] * len(mesh2.points),
            reaction=[(0.0, 0.0)] * len(mesh2.points),
            stress=[(10.0, -5.0, 2.0)],
            von_mises=[math.sqrt(175.0)],
            iterations=0,
            residual=0.0,
            equilibrium={},
            method="direct",
            factor_bytes=0,
        )
        principal2 = element_principal_stresses(mechanical2)[0]
        expected2 = principal_stresses_2d(10.0, -5.0, 2.0)
        self.assertEqual(principal2.to_dict(), expected2.to_dict())
        plane_strain = catory.MechanicalResult(
            mesh=mesh2,
            displacement=[(0.0, 0.0)] * len(mesh2.points),
            reaction=[(0.0, 0.0)] * len(mesh2.points),
            stress=[(10.0, -5.0, 2.0)],
            von_mises=[math.sqrt(175.0)],
            iterations=0,
            residual=0.0,
            equilibrium={},
            method="direct",
            factor_bytes=0,
            stress_zz=[25.0],
            hypothesis="plane_strain",
        )
        with_z = element_principal_stresses(plane_strain)[0]
        self.assertEqual(
            with_z.to_dict(),
            principal_stresses_2d(10.0, -5.0, 2.0, szz=25.0).to_dict())

        mesh3 = catory.box(1.0, 1.0, 1.0, 1, 1, 1)
        mechanical3 = catory.MechanicalResult(
            mesh=mesh3,
            displacement=[(0.0, 0.0, 0.0)] * len(mesh3.points),
            reaction=[(0.0, 0.0, 0.0)] * len(mesh3.points),
            stress=[(10.0, -5.0, 25.0, 2.0, 1.0, -1.0)],
            von_mises=[20.0],
            iterations=0,
            residual=0.0,
            equilibrium={},
            method="direct",
            factor_bytes=0,
        )
        principal3 = element_principal_stresses(mechanical3)[0]
        self.assertEqual(
            principal3.to_dict(),
            principal_stresses_3d(10.0, -5.0, 25.0, 2.0, 1.0, -1.0).to_dict())

        raw2 = element_principal_stresses(((10.0, -5.0, 2.0),))
        self.assertEqual(raw2[0].to_dict(), expected2.to_dict())
        raw2_vm = element_principal_stresses(((10.0, -5.0, 2.0, 99.0),))
        self.assertEqual(raw2_vm[0].to_dict(), expected2.to_dict())
        raw3 = element_principal_stresses(
            ((10.0, -5.0, 25.0, 2.0, 1.0, -1.0),))
        self.assertEqual(raw3[0].to_dict(), principal3.to_dict())
        raw3_vm = element_principal_stresses(
            ((10.0, -5.0, 25.0, 2.0, 1.0, -1.0, 77.0),))
        self.assertEqual(raw3_vm[0].to_dict(), principal3.to_dict())
        single = element_principal_stresses((10.0, -5.0, 2.0))
        self.assertEqual(single[0].to_dict(), expected2.to_dict())
        self.assertEqual(element_principal_stresses(()), ())

    def test_t6_constant_patch_and_nodal_average(self):
        base = catory.rectangle(2.0, 2.0, 2, 2)
        mesh = catory.t3_to_t6(base)
        strain = 1e-3
        fixed = {}
        for node, (x, y) in enumerate(mesh.points):
            if (abs(x) <= 1e-12 or abs(x - 2.0) <= 1e-12
                    or abs(y) <= 1e-12 or abs(y - 2.0) <= 1e-12):
                fixed[(node, "x")] = strain * x
                fixed[(node, "y")] = -self.NU * strain * y
        result = catory.solve_t6(
            mesh, young_Pa=self.E, poisson=self.NU,
            thickness_m=1.0, plane_strain=False, fixed_dofs=fixed)
        expected = self.E * strain
        for sxx, syy, sxy, _ in result.element_stresses_Pa:
            self.assertLessEqual(abs(sxx - expected), 1e-12 * expected)
            self.assertLessEqual(abs(syy), 1e-12 * expected)
            self.assertLessEqual(abs(sxy), 1e-12 * expected)
        principal = element_principal_stresses(result)
        self.assertEqual(len(principal), len(mesh.cells))
        for item in principal:
            self.assertIsInstance(item, PrincipalStress2D)
            self.assertLessEqual(abs(item.sigma_1_Pa - expected),
                                 1e-12 * expected)
            self.assertLessEqual(abs(item.sigma_2_Pa), 1e-12 * expected)
        averaged = nodal_stress_average(
            mesh, result.element_stresses_Pa)
        self.assertEqual(len(averaged), len(mesh.points))
        for row in averaged:
            self.assertEqual(len(row), 3)
            self.assertLessEqual(abs(row[0] - expected), 1e-12 * expected)
            self.assertLessEqual(abs(row[1]), 1e-12 * expected)
            self.assertLessEqual(abs(row[2]), 1e-12 * expected)

    def test_t10_constant_patch_and_nodal_average(self):
        mesh = catory.t4_to_t10(catory.box(2.0, 0.5, 0.5, 1, 1, 1))
        bounds = ((0.0, 2.0), (0.0, 0.5), (0.0, 0.5))
        strain = 1e-3
        fixed = {}
        for node, point in enumerate(mesh.points):
            if any(abs(value - low) <= 1e-12 or abs(value - high) <= 1e-12
                   for value, (low, high) in zip(point, bounds)):
                fixed[(node, "x")] = strain * point[0]
                fixed[(node, "y")] = 0.0
                fixed[(node, "z")] = 0.0
        result = catory.solve_t10(
            mesh, young_Pa=self.E, poisson=self.NU, fixed_dofs=fixed)
        lam = self.E * self.NU / ((1.0 + self.NU) * (1.0 - 2.0 * self.NU))
        mu = self.E / (2.0 * (1.0 + self.NU))
        expected = (lam + 2.0 * mu) * strain
        transverse = lam * strain
        for row in result.element_stresses_Pa:
            sxx, syy, szz, sxy, syz, sxz, _ = row
            self.assertLessEqual(abs(sxx - expected), 1e-12 * expected)
            for value in (syy - transverse, szz - transverse, sxy, syz, sxz):
                self.assertLessEqual(abs(value), 1e-12 * expected)
        principal = element_principal_stresses(result)
        self.assertEqual(len(principal), len(mesh.cells))
        for item in principal:
            self.assertIsInstance(item, PrincipalStress3D)
            self.assertLessEqual(abs(item.sigma_1_Pa - expected),
                                 1e-12 * expected)
            self.assertLessEqual(abs(item.sigma_2_Pa - transverse),
                                 1e-12 * expected)
        averaged = nodal_stress_average(
            mesh, result.element_stresses_Pa)
        self.assertEqual(len(averaged), len(mesh.points))
        expected_row = (expected, transverse, transverse, 0.0, 0.0, 0.0)
        for row in averaged:
            self.assertEqual(len(row), 6)
            for got, want in zip(row, expected_row):
                self.assertLessEqual(abs(got - want), 1e-12 * expected)

    def test_h8_constant_patch_and_nodal_average_when_available(self):
        solve_h8 = getattr(catory, "solve_h8", None)
        box_h8 = getattr(catory, "box_h8", None)
        if solve_h8 is None or box_h8 is None:
            self.skipTest("H8 solver not present on this branch yet")
        mesh = box_h8(2.0, 1.0, 1.0, 2, 2, 2)
        bounds = ((0.0, 2.0), (0.0, 1.0), (0.0, 1.0))
        strain = 1e-3
        fixed = {}
        for node, point in enumerate(mesh.points):
            if any(abs(value - low) <= 1e-12 or abs(value - high) <= 1e-12
                   for value, (low, high) in zip(point, bounds)):
                fixed[(node, "x")] = strain * point[0]
                fixed[(node, "y")] = 0.0
                fixed[(node, "z")] = 0.0
        result = solve_h8(
            mesh, young_Pa=self.E, poisson=self.NU, fixed_dofs=fixed)
        lam = self.E * self.NU / ((1.0 + self.NU) * (1.0 - 2.0 * self.NU))
        mu = self.E / (2.0 * (1.0 + self.NU))
        expected = (lam + 2.0 * mu) * strain
        transverse = lam * strain
        for row in result.element_stresses_Pa:
            sxx, syy, szz, sxy, syz, sxz, _ = row
            self.assertLessEqual(abs(sxx - expected), 1e-12 * expected)
            for value in (syy - transverse, szz - transverse, sxy, syz, sxz):
                self.assertLessEqual(abs(value), 1e-12 * expected)
        principal = element_principal_stresses(result)
        self.assertEqual(len(principal), len(mesh.cells))
        for item in principal:
            self.assertIsInstance(item, PrincipalStress3D)
            self.assertLessEqual(abs(item.sigma_1_Pa - expected),
                                 1e-12 * expected)
        averaged = nodal_stress_average(mesh, result.element_stresses_Pa)
        self.assertEqual(len(averaged), len(mesh.points))
        expected_row = (expected, transverse, transverse, 0.0, 0.0, 0.0)
        for row in averaged:
            self.assertEqual(len(row), 6)
            for got, want in zip(row, expected_row):
                self.assertLessEqual(abs(got - want), 1e-12 * expected)

    def test_duck_typed_h8_rows(self):
        class H8Like:
            element_stresses_Pa = (
                (10.0, -5.0, 25.0, 2.0, 1.0, -1.0, 20.0),)

        principal = element_principal_stresses(H8Like())
        self.assertEqual(
            principal[0].to_dict(),
            principal_stresses_3d(10.0, -5.0, 25.0, 2.0, 1.0, -1.0).to_dict())


class NodalWeightingTests(unittest.TestCase):
    def test_area_weighted_average_with_unequal_triangles(self):
        mesh = catory.Mesh(
            points=[(0.0, 0.0), (2.0, 0.0), (0.0, 1.0), (-1.0, 1.0)],
            cells=[(0, 1, 2), (0, 2, 3)])
        # Triangle A area = 1, triangle B area = 0.5.
        stresses = [(30.0, 0.0, 0.0), (0.0, 60.0, 0.0)]
        averaged = nodal_stress_average(mesh, stresses)
        self.assertEqual(averaged[1], (30.0, 0.0, 0.0))
        self.assertEqual(averaged[3], (0.0, 60.0, 0.0))
        expected_shared = (20.0, 20.0, 0.0)
        for node in (0, 2):
            for got, want in zip(averaged[node], expected_shared):
                self.assertTrue(math.isclose(got, want, rel_tol=1e-14,
                                             abs_tol=1e-14))

    def test_volume_weighted_average_with_unequal_tetrahedra(self):
        mesh = _MeshLike(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                    (0.0, 0.0, -3.0)),
            cells=((0, 1, 2, 3), (0, 1, 2, 4)))
        # Volumes are proportional to 1 and 3.
        stresses = ((40.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    (0.0, 80.0, 0.0, 0.0, 0.0, 0.0))
        averaged = nodal_stress_average(mesh, stresses)
        expected_shared = (10.0, 60.0, 0.0, 0.0, 0.0, 0.0)
        for node in (0, 1, 2):
            for got, want in zip(averaged[node], expected_shared):
                self.assertTrue(math.isclose(got, want, rel_tol=1e-14,
                                             abs_tol=1e-14))
        self.assertEqual(averaged[3], stresses[0])
        self.assertEqual(averaged[4], stresses[1])

    def test_hexahedron_volume_weighting(self):
        mesh = _MeshLike(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
                    (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        stress = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        averaged = nodal_stress_average(mesh, [stress])
        self.assertEqual(len(averaged), 8)
        for row in averaged:
            self.assertEqual(row, stress)


class JsonAndRefusalTests(unittest.TestCase):
    def test_frozen_and_strict_json(self):
        results = (
            principal_stresses_2d(10.0, -5.0, 2.0, szz=3.0),
            principal_stresses_3d(10.0, -5.0, 25.0, 2.0, 1.0, -1.0),
            principal_stresses_2d(0.0, 0.0, 0.0),
            principal_stresses_3d(-80.0, -80.0, -80.0, 0.0, 0.0, 0.0),
        )
        for item in results:
            with self.subTest(type=type(item).__name__):
                payload = item.to_dict()
                encoded = json.dumps(payload, allow_nan=False)
                self.assertIsInstance(json.loads(encoded), dict)
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    item.sigma_1_Pa = 0.0
                if isinstance(item, PrincipalStress3D):
                    self.assertEqual(len(payload["directions"]), 3)

    def test_refuses_bool_nan_inf_and_huge_integers(self):
        bad_values = (True, False, float("nan"), float("inf"),
                      float("-inf"), 10 ** 5000, "1", None)
        for bad in bad_values:
            with self.subTest(type=type(bad).__name__):
                with self.assertRaises(catory.ModelError) as caught:
                    principal_stresses_2d(bad, 0.0, 0.0)
                self.assertLess(len(str(caught.exception)), 200)
                with self.assertRaises(catory.ModelError):
                    principal_stresses_2d(0.0, 0.0, 0.0, szz=bad)
                with self.assertRaises(catory.ModelError):
                    principal_stresses_3d(bad, 0.0, 0.0, 0.0, 0.0, 0.0)
                with self.assertRaises(catory.ModelError):
                    principal_stresses_3d(0.0, 0.0, 0.0, 0.0, 0.0, bad)
                with self.assertRaises(catory.ModelError):
                    nodal_stress_average(
                        _MeshLike(
                            points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                            cells=((0, 1, 2),)),
                        ((bad, 0.0, 0.0),))
                with self.assertRaises(catory.ModelError):
                    element_principal_stresses(((0.0, 0.0, bad),))

    def test_constructor_validation_and_bad_result_types(self):
        with self.assertRaises(catory.ModelError):
            PrincipalStress2D(float("nan"), 0.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(catory.ModelError):
            PrincipalStress3D(0.0, 0.0, 0.0,
                              ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(catory.ModelError):
            element_principal_stresses(42)
        with self.assertRaises(catory.ModelError):
            element_principal_stresses(((1.0, 2.0), (3.0, 4.0)))
        with self.assertRaises(catory.ModelError):
            element_principal_stresses(
                ((1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0)))
        with self.assertRaises(catory.ModelError):
            element_principal_stresses(((1.0, 2.0, 3.0), 4.0))

    def test_nodal_average_compatibility_and_mesh_refusals(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(mesh, [(1.0, 2.0, 3.0)])
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(
                mesh, [(1.0, 2.0, 3.0), (1.0, 2.0)])
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(mesh, [(1.0, 2.0)])
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(object(), [(1.0, 2.0, 3.0)])
        isolated = _MeshLike(
            points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (2.0, 2.0)),
            cells=((0, 1, 2),))
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(isolated, [(1.0, 2.0, 3.0)])
        degenerate = _MeshLike(
            points=((0.0, 0.0), (1.0, 0.0), (2.0, 0.0)),
            cells=((0, 1, 2),))
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(degenerate, [(1.0, 2.0, 3.0)])
        degenerate_hex = _MeshLike(
            points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
                    (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
            cells=((0, 1, 2, 3, 4, 5, 6, 7),))
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(
                degenerate_hex, [(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)])
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(
                _MeshLike(
                    points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                    cells=((0, 1, 9),)),
                [(1.0, 2.0, 3.0)])
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(
                _MeshLike(
                    points=((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                    cells=((0, 1, True),)),
                [(1.0, 2.0, 3.0)])

    def test_malformed_mesh_types_give_model_error(self):
        t6 = catory.t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
        bad_t6 = type(t6)(
            points=t6.points + ((5.0, 5.0),),
            cells=t6.cells)
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(bad_t6, [(1.0, 2.0, 3.0)] * len(t6.cells))
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(t6, [(1.0, 2.0, 3.0)])

    def test_astra_regressions_deviatoric_trace_2d_scale_per_node_collinear_folded_h8(self):
        # 1. Deviatoric stress preserved under huge hydrostatic stress (3D & 2D).
        p3 = principal_stresses_3d(1e20, 1e20, 1e20, 1.0, 0.0, 0.0)
        self.assertAlmostEqual(p3.von_mises_Pa, math.sqrt(3.0), places=12)
        self.assertAlmostEqual(p3.tresca_Pa, 2.0, places=12)
        self.assertAlmostEqual(p3.j2_Pa2, 1.0, places=12)
        self.assertAlmostEqual(
            p3.triaxiality, 1e20 / math.sqrt(3.0), delta=1e8)

        p2_hydro = principal_stresses_2d(1.0, 1.0, 1e-17, szz=1.0)
        self.assertAlmostEqual(
            p2_hydro.von_mises_Pa, math.sqrt(3.0) * 1e-17, delta=1e-29)
        self.assertAlmostEqual(p2_hydro.tresca_Pa, 2e-17, delta=1e-29)

        # 2. Exact trace cancellation preserved in i1, mean_stress, j3.
        p3_trace = principal_stresses_3d(1e16, 1.0, -1e16, 0.0, 0.0, 0.0)
        self.assertEqual(p3_trace.i1_Pa, 1.0)
        self.assertAlmostEqual(p3_trace.mean_stress_Pa, 1.0 / 3.0, places=15)
        self.assertTrue(
            math.isclose(p3_trace.j3_Pa3, -2.0e32 / 3.0, rel_tol=1e-12))

        # 3. Huge out-of-plane szz does not destroy in-plane 2D principal values.
        p2_szz = principal_stresses_2d(1e-200, 0.0, 1e-200, szz=1e307)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        self.assertTrue(
            math.isclose(p2_szz.principal_in_plane[0], phi * 1e-200, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(p2_szz.principal_in_plane[1], (1.0 - phi) * 1e-200, rel_tol=1e-12))
        self.assertAlmostEqual(p2_szz.angle_rad, 0.5 * math.atan2(2.0, 1.0), places=12)

        # 4. Per-node scaling avoids cross-element underflow in nodal_stress_average.
        def _two_tri(a, b):
            return _MeshLike(
                points=((0.0, 0.0), (a, 0.0), (0.0, a), (-b, 0.0), (0.0, -b)),
                cells=((0, 1, 2), (0, 3, 4)),
            )

        avg_stress = nodal_stress_average(
            _two_tri(1.0, 1.0), [(1e307, 0.0, 0.0), (1e-200, 0.0, 0.0)])
        self.assertEqual(avg_stress[3][0], 1e-200)
        self.assertEqual(avg_stress[4][0], 1e-200)

        avg_scale = nodal_stress_average(
            _two_tri(1e155, 1e-160), [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
        self.assertEqual(avg_scale[1][0], 1.0)
        self.assertEqual(avg_scale[3][0], 2.0)

        # 5. Exact collinear triangle is refused.
        collinear = _MeshLike(
            points=((0.0, 0.0), (1.0, 15.0), (3.0, 45.0)),
            cells=((0, 1, 2),),
        )
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(collinear, [(1.0, 2.0, 3.0)])

        # 6. Locally folded H8 (negative Jacobian at corner 6) is refused.
        folded_h8 = _MeshLike(
            points=(
                (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.5, 0.5, 0.5), (0.0, 1.0, 1.0),
            ),
            cells=(tuple(range(8)),),
        )
        with self.assertRaises(catory.ModelError):
            nodal_stress_average(folded_h8, [(1.0,) * 6])


class _MeshLike:
    def __init__(self, points, cells):
        self.points = points
        self.cells = cells


if __name__ == "__main__":
    unittest.main()
