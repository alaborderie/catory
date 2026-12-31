"""3D Euler-Bernoulli frame modal analysis: analytic, algebra and refusals."""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError, SolveFailed  # noqa: E402
from catory.frame_modal3d import (DENSE_DOF_LIMIT,  # noqa: E402
                                  FrameModalMember3D, FrameModalResult3D,
                                  FrameMode3D, solve_frame_modal_3d)


E = 210e9
G = 80e9
A = 0.01
IY = 2.0e-5
IZ = 3.0e-5
J = 7.0e-5
RHO = 7850.0
L = 2.0


def beam_mesh(n_elements, length=L, *, density=RHO):
    nodes = [(length * index / n_elements, 0.0, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember3D(index, index + 1, E, G, A, IY, IZ, J, density)
        for index in range(n_elements)
    ]
    return nodes, members


def close(actual, expected, rel=1e-10, abs_tol=1e-10):
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol)


def clamp_nodes(*nodes):
    return [(node, axis) for node in nodes for axis in range(6)]


def max_abs_component(mode, indices):
    return max(abs(mode.displacements[node][index])
               for node in range(len(mode.displacements))
               for index in indices)


class AnalyticCantilever3D(unittest.TestCase):
    def test_four_families_match_closed_form(self):
        nodes, members = beam_mesh(8)
        result = solve_frame_modal_3d(
            nodes, members, clamp_nodes(0), n_modes=8)
        self.assertEqual(result.n_nodes, 9)
        self.assertEqual(result.n_members, 8)
        self.assertEqual(result.n_free_dofs, 48)
        self.assertEqual(result.n_requested_modes, 8)
        self.assertEqual(result.mass_formulation, "consistent")
        self.assertAlmostEqual(result.total_mass_kg, RHO * A * L, places=9)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-10)
        self.assertEqual(len(result.modes), 8)

        frequencies = [mode.frequency_Hz for mode in result.modes]
        self.assertEqual(frequencies, sorted(frequencies))
        for number, mode in enumerate(result.modes, 1):
            self.assertEqual(mode.mode_index, number)
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertAlmostEqual(
                mode.angular_frequency_rad_s,
                2.0 * math.pi * mode.frequency_Hz, places=9)
            self.assertAlmostEqual(
                mode.period_s, 1.0 / mode.frequency_Hz, places=12)
            self.assertAlmostEqual(mode.generalized_mass_kg, 1.0, delta=1e-9)
            self.assertAlmostEqual(
                mode.generalized_stiffness_N_m,
                mode.angular_frequency_rad_s ** 2
                * mode.generalized_mass_kg,
                delta=1e-8 * mode.generalized_stiffness_N_m)
            self.assertEqual(len(mode.displacements), 9)
            for row in mode.displacements:
                self.assertEqual(len(row), 6)
            for value in mode.displacements[0]:
                self.assertEqual(value, 0.0)

        beta = (1.87510407, 4.69409113)
        bend_y = [
            value ** 2 / (2.0 * math.pi * L ** 2)
            * math.sqrt(E * IZ / (RHO * A))
            for value in beta
        ]
        bend_z = [
            value ** 2 / (2.0 * math.pi * L ** 2)
            * math.sqrt(E * IY / (RHO * A))
            for value in beta
        ]
        torsion = math.sqrt(G * J / (RHO * (IY + IZ))) / (4.0 * L)
        axial = math.sqrt(E / RHO) / (4.0 * L)

        def nearest(target):
            return min(
                result.modes,
                key=lambda mode: abs(mode.frequency_Hz - target))

        for target in bend_y + bend_z:
            mode = nearest(target)
            relative_error = abs(mode.frequency_Hz - target) / target
            self.assertLess(relative_error, 0.005, target)
        for target in (torsion, axial):
            mode = nearest(target)
            relative_error = abs(mode.frequency_Hz - target) / target
            self.assertLess(relative_error, 0.005, target)

        y_mode = nearest(bend_y[0])
        self.assertGreater(
            max_abs_component(y_mode, (1, 5)),
            1e3 * max_abs_component(y_mode, (0, 2, 3, 4)))
        z_mode = nearest(bend_z[0])
        self.assertGreater(
            max_abs_component(z_mode, (2, 4)),
            1e3 * max_abs_component(z_mode, (0, 1, 3, 5)))
        torsion_mode = nearest(torsion)
        self.assertGreater(
            max_abs_component(torsion_mode, (3,)),
            1e3 * max_abs_component(torsion_mode, (0, 1, 2, 4, 5)))
        axial_mode = nearest(axial)
        self.assertGreater(
            max_abs_component(axial_mode, (0,)),
            1e3 * max_abs_component(axial_mode, (1, 2, 3, 4, 5)))


def orthogonal_matrix(a, b, c):
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rx = ((1.0, 0.0, 0.0), (0.0, ca, -sa), (0.0, sa, ca))
    ry = ((cb, 0.0, sb), (0.0, 1.0, 0.0), (-sb, 0.0, cb))
    rz = ((cc, -sc, 0.0), (sc, cc, 0.0), (0.0, 0.0, 1.0))

    def multiply(left, right):
        return tuple(
            tuple(math.fsum(left[i][k] * right[k][j] for k in range(3))
                  for j in range(3))
            for i in range(3)
        )

    return multiply(rx, multiply(ry, rz))


def apply_rotation(matrix, vector):
    return tuple(
        math.fsum(matrix[i][j] * vector[j] for j in range(3))
        for i in range(3)
    )


class PortalInvariances3D(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            (0.0, 0.0, 0.0), (0.0, 0.0, 3.0),
            (4.0, 0.0, 3.0), (4.0, 0.0, 0.0),
        ]
        self.specs = [
            (0, 1, (0.0, 1.0, 0.0)),
            (1, 2, (0.0, 0.0, 1.0)),
            (2, 3, (0.0, 1.0, 0.0)),
        ]
        self.members = [
            FrameModalMember3D(
                node_i, node_j, E, G, 0.02, IY, IZ, J, RHO,
                ref_axis=ref)
            for node_i, node_j, ref in self.specs
        ]
        self.fixed = clamp_nodes(0, 3)

    def solve(self, nodes, members=None, **options):
        return solve_frame_modal_3d(
            nodes, self.members if members is None else members,
            fixed_dofs=self.fixed, n_modes=6, **options)

    def test_rigid_rotation_invariance(self):
        base = self.solve(self.nodes)
        Q = orthogonal_matrix(0.7, -0.4, 1.1)
        rotated_nodes = [apply_rotation(Q, point) for point in self.nodes]
        rotated_members = [
            FrameModalMember3D(
                node_i, node_j, E, G, 0.02, IY, IZ, J, RHO,
                ref_axis=apply_rotation(Q, ref))
            for node_i, node_j, ref in self.specs
        ]
        rotated = self.solve(rotated_nodes, rotated_members)
        self.assertEqual(len(rotated.modes), len(base.modes))
        for mode, other in zip(base.modes, rotated.modes):
            self.assertLess(
                abs(mode.frequency_Hz - other.frequency_Hz)
                / mode.frequency_Hz, 1e-9)
            transformed = []
            for row in mode.displacements:
                translation = apply_rotation(Q, row[:3])
                rotation = apply_rotation(Q, row[3:])
                transformed.append(translation + rotation)
            flat_a = [value for row in transformed for value in row]
            flat_b = [
                value for row in other.displacements for value in row]
            dot = math.fsum(a * b for a, b in zip(flat_a, flat_b))
            if dot < 0.0:
                flat_b = [-value for value in flat_b]
            scale = max(abs(value) for value in flat_a)
            self.assertLess(
                max(abs(a - b) for a, b in zip(flat_a, flat_b)),
                1e-8 * max(scale, 1.0))
        for result in (base, rotated):
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)

    def test_translation_by_2_pow_52_invariance(self):
        base = self.solve(self.nodes)
        shift = float(2 ** 52)
        shifted_nodes = [
            (x + shift, y - shift, z + shift) for x, y, z in self.nodes
        ]
        shifted = self.solve(shifted_nodes)
        self.assertEqual(shifted.n_free_dofs, base.n_free_dofs)
        for mode, other in zip(base.modes, shifted.modes):
            self.assertLess(
                abs(mode.frequency_Hz - other.frequency_Hz)
                / mode.frequency_Hz, 1e-10)
            for row_a, row_b in zip(
                    mode.displacements, other.displacements):
                for a, b in zip(row_a, row_b):
                    self.assertLess(abs(a - b), 1e-9)
        self.assertLessEqual(shifted.max_orthogonality_error, 1e-10)
        for mode in shifted.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)

    def test_tolerance_one_keeps_strict_spectral_order(self):
        reference = self.solve(self.nodes, tol=1e-12)
        loose = self.solve(self.nodes, tol=1.0)
        reference_freqs = [mode.frequency_Hz for mode in reference.modes]
        loose_freqs = [mode.frequency_Hz for mode in loose.modes]
        self.assertEqual(loose_freqs, sorted(loose_freqs))
        for a, b in zip(reference_freqs, loose_freqs):
            self.assertLess(abs(a - b) / a, 1e-10)
        self.assertEqual(
            [round(value, 12) for value in loose_freqs],
            [round(value, 12) for value in reference_freqs])
        self.assertLessEqual(loose.max_relative_residual, 1e-10)
        self.assertLessEqual(loose.max_orthogonality_error, 1e-10)

    def test_consistent_and_lumped_agree_on_mass_and_have_valid_modes(self):
        consistent = self.solve(self.nodes, mass_formulation="consistent")
        lumped = self.solve(self.nodes, mass_formulation="lumped")
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertAlmostEqual(
            consistent.total_mass_kg, lumped.total_mass_kg, places=10)
        for result in (consistent, lumped):
            self.assertEqual(len(result.modes), 6)
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)
            for mode in result.modes:
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertGreater(mode.generalized_mass_kg, 0.0)
        differences = [
            abs(a.frequency_Hz - b.frequency_Hz) / a.frequency_Hz
            for a, b in zip(consistent.modes, lumped.modes)
        ]
        self.assertGreater(max(differences), 1e-4)


def reference_local_matrices(length, formulation):
    """Independent axis-aligned local 12x12 K and M for a member along x."""
    m_el = RHO * A * length
    polar = IY + IZ
    K = [[0.0] * 12 for _ in range(12)]
    M = [[0.0] * 12 for _ in range(12)]

    def put(matrix, i, j, value):
        matrix[i][j] = value
        matrix[j][i] = value

    axial = E * A / length
    put(K, 0, 0, axial)
    put(K, 0, 6, -axial)
    put(K, 6, 6, axial)
    torsion = G * J / length
    put(K, 3, 3, torsion)
    put(K, 3, 9, -torsion)
    put(K, 9, 9, torsion)

    def bending(indices, inertia, signs):
        az = 12.0 * E * inertia / length ** 3
        bz = 6.0 * E * inertia / length ** 2
        cz = 4.0 * E * inertia / length
        dz = 2.0 * E * inertia / length
        raw = (
            (az, bz, -az, bz),
            (bz, cz, -bz, dz),
            (-az, -bz, az, -bz),
            (bz, dz, -bz, cz),
        )
        for r, i in enumerate(indices):
            for c, j in enumerate(indices):
                put(K, i, j, signs[r] * signs[c] * raw[r][c])

    bending((1, 5, 7, 11), IZ, (1, 1, 1, 1))
    bending((2, 4, 8, 10), IY, (1, -1, 1, -1))

    if formulation == "consistent":
        m3 = m_el / 3.0
        m6 = m_el / 6.0
        put(M, 0, 0, m3)
        put(M, 0, 6, m6)
        put(M, 6, 6, m3)
        t3 = RHO * polar * length / 3.0
        t6 = RHO * polar * length / 6.0
        put(M, 3, 3, t3)
        put(M, 3, 9, t6)
        put(M, 9, 9, t3)
        raw = (
            (156.0, 22.0 * length, 54.0, -13.0 * length),
            (22.0 * length, 4.0 * length ** 2, 13.0 * length,
             -3.0 * length ** 2),
            (54.0, 13.0 * length, 156.0, -22.0 * length),
            (-13.0 * length, -3.0 * length ** 2, -22.0 * length,
             4.0 * length ** 2),
        )
        for indices, signs in (((1, 5, 7, 11), (1, 1, 1, 1)),
                               ((2, 4, 8, 10), (1, -1, 1, -1))):
            for r, i in enumerate(indices):
                for c, j in enumerate(indices):
                    put(M, i, j,
                        signs[r] * signs[c] * m_el * raw[r][c] / 420.0)
    else:
        for position in (0, 1, 2, 6, 7, 8):
            M[position][position] = m_el / 2.0
        for position in (4, 5, 10, 11):
            M[position][position] = m_el * length ** 2 / 420.0
        for position in (3, 9):
            M[position][position] = RHO * polar * length / 2.0
    return K, M


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


class AlgebraAndContract3D(unittest.TestCase):
    def test_reference_matrices_orthonormality_and_residual(self):
        nodes = [(0.0, 0.0, 0.0), (L, 0.0, 0.0)]
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                member = FrameModalMember3D(0, 1, E, G, A, IY, IZ, J, RHO)
                result = solve_frame_modal_3d(
                    nodes, [member], clamp_nodes(0), n_modes=6,
                    mass_formulation=formulation)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertEqual(result.n_free_dofs, 6)
                self.assertEqual(result.n_requested_modes, 6)
                self.assertAlmostEqual(
                    result.total_mass_kg, RHO * A * L, places=9)
                K_ref, M_ref = reference_local_matrices(L, formulation)
                K_ref = [row[6:] for row in K_ref[6:]]
                M_ref = [row[6:] for row in M_ref[6:]]
                vectors = []
                for mode in result.modes:
                    self.assertEqual(mode.mode_index, len(vectors) + 1)
                    self.assertAlmostEqual(
                        mode.angular_frequency_rad_s,
                        2.0 * math.pi * mode.frequency_Hz, places=9)
                    self.assertAlmostEqual(
                        mode.period_s, 1.0 / mode.frequency_Hz, places=12)
                    self.assertLessEqual(mode.relative_residual, 1e-10)
                    self.assertEqual(len(mode.displacements), 2)
                    flat = [
                        value for row in mode.displacements for value in row]
                    largest_index = max(
                        range(len(flat)), key=lambda j: abs(flat[j]))
                    self.assertGreaterEqual(flat[largest_index], 0.0)
                    free = list(mode.displacements[1])
                    vectors.append(free)
                    k_free = matvec(K_ref, free)
                    m_free = matvec(M_ref, free)
                    residual = math.hypot(
                        *(a - mode.angular_frequency_rad_s ** 2 * b
                          for a, b in zip(k_free, m_free)))
                    denominator = (
                        math.hypot(*k_free)
                        + mode.angular_frequency_rad_s ** 2
                        * math.hypot(*m_free))
                    self.assertLessEqual(residual / denominator, 1e-9)
                    expected_mass = dot(free, m_free)
                    expected_stiffness = dot(free, k_free)
                    self.assertAlmostEqual(
                        mode.generalized_mass_kg, expected_mass, delta=1e-8)
                    self.assertAlmostEqual(
                        mode.generalized_stiffness_N_m,
                        expected_stiffness,
                        delta=1e-7 * expected_stiffness)
                for i in range(6):
                    for j in range(6):
                        value = dot(vectors[i], matvec(M_ref, vectors[j]))
                        expected = 1.0 if i == j else 0.0
                        self.assertLessEqual(abs(value - expected), 1e-8)
                freqs = [mode.frequency_Hz for mode in result.modes]
                self.assertEqual(freqs, sorted(freqs))
                if formulation == "consistent":
                    consistent_freqs = freqs
                else:
                    self.assertGreater(
                        max(abs(a - b) / a
                            for a, b in zip(consistent_freqs, freqs)), 1e-4)

    def test_frozen_dataclasses_and_strict_json(self):
        nodes, members = beam_mesh(4)
        result = solve_frame_modal_3d(
            nodes, members, clamp_nodes(0), n_modes=3)
        self.assertIsInstance(result, FrameModalResult3D)
        self.assertIsInstance(result.modes[0], FrameMode3D)
        self.assertIsInstance(members[0], FrameModalMember3D)
        for item, field, value in (
                (result, "n_nodes", 0),
                (result.modes[0], "frequency_Hz", 0.0),
                (members[0], "young_Pa", 1.0)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)

        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "modes", "total_mass_kg", "mass_formulation", "n_nodes",
            "n_members", "n_free_dofs", "n_requested_modes",
            "max_relative_residual", "max_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "frequency_Hz", "angular_frequency_rad_s",
            "period_s", "generalized_mass_kg", "generalized_stiffness_N_m",
            "relative_residual", "displacements",
        })
        self.assertEqual(set(members[0].to_dict()), {
            "n0", "n1", "young_Pa", "shear_modulus_Pa", "area_m2",
            "inertia_y_m4", "inertia_z_m4", "torsion_J_m4",
            "density_kg_m3", "ref_axis",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

        bad = dataclasses.replace(result, total_mass_kg=math.nan)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad_mode = dataclasses.replace(
            result.modes[0], relative_residual=math.inf)
        with self.assertRaises(ModelError):
            bad_mode.to_dict()
        bad = dataclasses.replace(result, modes=(bad_mode,))
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(
            result.modes[0],
            displacements=((math.nan,) + (0.0,) * 5,) * result.n_nodes)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result, mass_formulation="rowsum")
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result.modes[0], generalized_mass_kg=0.0)
        with self.assertRaises(ModelError):
            bad.to_dict()


class Refusals3D(unittest.TestCase):
    nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]

    def member(self, **overrides):
        values = dict(
            n0=0, n1=1, young_Pa=E, shear_modulus_Pa=G, area_m2=A,
            inertia_y_m4=IY, inertia_z_m4=IZ, torsion_J_m4=J,
            density_kg_m3=RHO,
        )
        values.update(overrides)
        return FrameModalMember3D(**values)

    def test_member_and_parameter_refusals(self):
        huge = 10 ** 5000
        numeric_fields = (
            "young_Pa", "shear_modulus_Pa", "area_m2", "inertia_y_m4",
            "inertia_z_m4", "torsion_J_m4", "density_kg_m3")
        for name in numeric_fields:
            for value in (0.0, -1.0, True, math.nan, math.inf,
                          huge, -huge, "1.0"):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ModelError) as caught:
                        self.member(**{name: value})
                    self.assertLess(len(str(caught.exception)), 200)
        for name in ("n0", "n1"):
            for value in (True, -1, 1.5, huge):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ModelError):
                        self.member(**{name: value})
        for bad_ref in ((0.0, 0.0, 0.0), (1.0, 2.0), (huge, 0.0, 0.0),
                        (0.0, math.nan, 0.0), "q", True, [0.0, 0.0]):
            with self.subTest(bad_ref=bad_ref):
                with self.assertRaises(ModelError) as caught:
                    self.member(ref_axis=bad_ref)
                self.assertLess(len(str(caught.exception)), 200)

        good_member = self.member()
        fixed = clamp_nodes(0)
        for kwargs in (
                {"n_modes": 0}, {"n_modes": -1}, {"n_modes": True},
                {"n_modes": 1.5}, {"n_modes": huge},
                {"tol": 0.0}, {"tol": -1e-12}, {"tol": math.nan},
                {"tol": math.inf}, {"tol": 2.0}, {"tol": True},
                {"max_sweeps": 0}, {"max_sweeps": -1},
                {"max_sweeps": True}, {"max_sweeps": 1.5},
                {"max_sweeps": huge},
                {"mass_formulation": "rowsum"},
                {"mass_formulation": None}, {"mass_formulation": 1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_modal_3d(
                        self.nodes, [good_member], fixed_dofs=fixed,
                        **kwargs)
                self.assertLess(len(str(caught.exception)), 500)
        for bad_nodes in (
                [], "bad", [(0.0, 0.0), (1.0, 0.0, 0.0)],
                [(0.0, math.nan, 0.0), (1.0, 0.0, 0.0)],
                [(0.0, 0.0, 0.0), (huge, 0.0, 0.0)]):
            with self.assertRaises(ModelError):
                solve_frame_modal_3d(
                    bad_nodes, [good_member], fixed_dofs=fixed, n_modes=1)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_frame_modal_3d(
                    self.nodes, bad_members, fixed_dofs=fixed, n_modes=1)
        for bad_fixed in (
                [(0, "zz")], [(99, "x")], [(True, "x")], [(0, 6)],
                [(0, True)], "x", [("bad",)], [(0,)], [(0, 0, 0)],
                {(0, "x"): 1e-6}, {(0, "x"): True},
                {(0, "x"): math.nan}, {(0, "x"): huge},
                {(huge, "x"): 0.0},
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_modal_3d(
                        self.nodes, [good_member], fixed_dofs=bad_fixed,
                        n_modes=1)
                self.assertLess(len(str(caught.exception)), 500)
        string_fixed = [
            (0, "x"), (0, "y"), (0, "z"), (0, "rx"), (0, "ry"),
            (0, "rz"),
        ]
        result = solve_frame_modal_3d(
            self.nodes, [good_member], fixed_dofs=string_fixed, n_modes=1)
        self.assertGreater(result.modes[0].frequency_Hz, 0.0)
        with self.assertRaises(ModelError):
            solve_frame_modal_3d(
                self.nodes, [self.member(n0=0, n1=2)],
                fixed_dofs=fixed, n_modes=1)

    def test_geometry_and_support_refusals(self):
        fixed = clamp_nodes(0)
        with self.assertRaises(ModelError):
            solve_frame_modal_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [self.member(n0=0, n1=0)],
                fixed_dofs=fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_frame_modal_3d(
                [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_frame_modal_3d(
                [(-1.5e308, 0.0, 0.0), (1.5e308, 0.0, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_frame_modal_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (3.0, 0.0, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_modal_3d(
                self.nodes, [self.member()],
                fixed_dofs=clamp_nodes(0, 1), n_modes=1)
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_modal_3d(
                self.nodes, [self.member()], fixed_dofs=fixed, n_modes=7)
        with self.assertRaisesRegex(ModelError, "collinear"):
            solve_frame_modal_3d(
                self.nodes, [self.member(ref_axis=(1.0, 0.0, 0.0))],
                fixed_dofs=fixed, n_modes=1)

    def test_mechanisms_refused_at_any_young_and_with_loose_tol(self):
        for young in (1.0, 1e-170):
            with self.subTest(young=young):
                member = self.member(young_Pa=young)
                for fixed in (
                        [],
                        [(0, "x")],
                        [(0, "x"), (0, "y"), (0, "z")],
                        [(0, "x"), (0, "y"), (0, "z"),
                         (0, "rx"), (0, "ry")],
                        [(0, "x"), (1, "x")],
                ):
                    with self.subTest(fixed=fixed):
                        with self.assertRaisesRegex(
                                ModelError,
                                "rigid|mechanism|definite"):
                            solve_frame_modal_3d(
                                self.nodes, [member], fixed_dofs=fixed,
                                n_modes=1, tol=1.0)
        # A stable very soft cantilever still solves accurately.
        soft = solve_frame_modal_3d(
            self.nodes,
            [self.member(young_Pa=1e-170, density_kg_m3=1.0)],
            fixed_dofs=clamp_nodes(0), n_modes=1, tol=1.0)
        self.assertGreater(soft.modes[0].frequency_Hz, 0.0)
        self.assertLessEqual(soft.modes[0].relative_residual, 1e-10)

    def test_total_mass_overflow_and_dense_dof_limit(self):
        nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
        members = [
            FrameModalMember3D(
                0, 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e308),
            FrameModalMember3D(
                1, 2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e308),
        ]
        with self.assertRaisesRegex(ModelError, "total_mass_kg"):
            solve_frame_modal_3d(
                nodes, members, fixed_dofs=clamp_nodes(0), n_modes=1)

        count = DENSE_DOF_LIMIT // 6 + 3
        many_nodes = [(float(index), 0.0, 0.0) for index in range(count)]
        many_members = [
            FrameModalMember3D(index, index + 1, E, G, A, IY, IZ, J, RHO)
            for index in range(count - 1)
        ]
        self.assertGreater(6 * (count - 1), DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_modal_3d(
                many_nodes, many_members, fixed_dofs=clamp_nodes(0),
                n_modes=1)

    def test_astra_regressions_subnormal_and_huge_json_ints(self):
        # 1. Subnormal stiffness or mass coefficients must raise SolveFailed
        #    instead of inverting or truncating the spectral ordering.
        nodes = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        for e_val, shear_val, rho_val in (
                (8e-322, G, RHO),
                (E, 8e-322, RHO),
                (E, G, 8e-322),
        ):
            with self.subTest(e=e_val, shear=shear_val, rho=rho_val):
                member = FrameModalMember3D(
                    0, 1, e_val, shear_val, 1.0, 0.008, 0.008, 1.0,
                    rho_val)
                with self.assertRaises(SolveFailed):
                    solve_frame_modal_3d(
                        nodes, [member], fixed_dofs=clamp_nodes(0),
                        n_modes=1, tol=1.0)

        # 2. Huge integer counters in result/mode must raise ModelError in
        #    to_dict() without formatting or echoing the huge integer.
        base = solve_frame_modal_3d(
            nodes, [FrameModalMember3D(0, 1, 1.0, 1.0, 1.0, 0.008,
                                       0.008, 1.0, 1.0)],
            fixed_dofs=clamp_nodes(0), n_modes=1)
        huge = 10 ** 5000
        for field_name in (
                "n_nodes", "n_members", "n_free_dofs",
                "n_requested_modes"):
            with self.subTest(field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        base, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(ModelError):
            dataclasses.replace(base.modes[0], mode_index=huge).to_dict()

        # 3. Direct omega evaluation from frexp/divmod survives scales whose
        #    squared angular frequency underflows f64.
        extreme = solve_frame_modal_3d(
            nodes,
            [FrameModalMember3D(
                0, 1, 1e-296, 1e9, 0.01, 2e-5, 3e-5, 1e-5, 1e290)],
            fixed_dofs=clamp_nodes(0), n_modes=1, tol=1.0)
        mode = extreme.modes[0]
        self.assertGreater(mode.frequency_Hz, 0.0)
        self.assertGreater(mode.angular_frequency_rad_s, 0.0)
        self.assertTrue(math.isfinite(mode.period_s))
        self.assertGreater(mode.period_s, 0.0)
        self.assertLessEqual(mode.relative_residual, 1e-10)
        self.assertGreaterEqual(mode.generalized_stiffness_N_m, 0.0)

        # 4. Extreme dynamic range in K_ff whose normalisation produces
        #    subnormal diagonals must raise SolveFailed instead of silently
        #    inverting mode order.
        star_nodes = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        ]
        star_members = [
            FrameModalMember3D(0, i, e_val, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
            for i, e_val in enumerate((1e-300, 8e-301, 1.4e23), 1)
        ]
        star_fixed = [
            (i, j) for i in range(4) for j in range(6) if j != i - 1
        ]
        with self.assertRaises(SolveFailed):
            solve_frame_modal_3d(
                star_nodes, star_members, star_fixed, n_modes=1, tol=1.0)


if __name__ == "__main__":
    unittest.main()
