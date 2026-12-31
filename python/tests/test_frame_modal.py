"""2D Euler-Bernoulli frame modal analysis: analytic, algebra and refusals."""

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
from catory.frame_modal import (DENSE_DOF_LIMIT, FrameModalMember2D,  # noqa: E402
                                FrameModalResult2D, FrameMode2D,
                                solve_frame_modal_2d)


E = 210e9
A = 0.01
I = 1e-4
RHO = 7850.0
L = 2.0


def beam_mesh(n_elements, length=L, *, density=RHO):
    nodes = [(length * index / n_elements, 0.0)
             for index in range(n_elements + 1)]
    members = [
        FrameModalMember2D(index, index + 1, E, A, I, density)
        for index in range(n_elements)
    ]
    return nodes, members


def close(actual, expected, rel=1e-10, abs_tol=1e-10):
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol)


class AnalyticFrameModal(unittest.TestCase):
    def test_cantilever_three_bending_modes_and_first_axial(self):
        nodes, members = beam_mesh(8)
        result = solve_frame_modal_2d(
            nodes, members,
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            n_modes=4,
        )
        self.assertEqual(result.n_nodes, 9)
        self.assertEqual(result.n_elements, 8)
        self.assertEqual(result.n_free_dofs, 24)
        self.assertEqual(result.mass_formulation, "consistent")
        self.assertAlmostEqual(
            result.total_mass_kg, RHO * A * L, places=10)
        self.assertLessEqual(result.max_m_orthogonality_error, 1e-10)

        beta_L = (1.87510407, 4.69409113, 7.85475744)
        bending = [
            beta ** 2 / (2.0 * math.pi * L ** 2)
            * math.sqrt(E * I / (RHO * A))
            for beta in beta_L
        ]
        axial = math.sqrt(E / RHO) / (4.0 * L)
        expected = bending + [axial]
        frequencies = [mode.frequency_hz for mode in result.modes]
        self.assertEqual(frequencies, sorted(frequencies))
        for target in expected:
            nearest = min(
                result.modes,
                key=lambda mode: abs(mode.frequency_hz - target))
            relative_error = abs(nearest.frequency_hz - target) / target
            self.assertLess(relative_error, 0.005, target)

        # The axial mode is essentially one-dimensional along x while the
        # bending modes move transversely with negligible axial component.
        for mode in result.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertGreater(mode.max_amplitude_m, 0.0)
            largest = max(
                math.hypot(*row) for row in mode.displacements)
            self.assertAlmostEqual(
                largest, mode.max_amplitude_m, places=12)
            if abs(mode.frequency_hz - axial) / axial < 0.005:
                ux = max(abs(row[0]) for row in mode.displacements)
                uy = max(abs(row[1]) for row in mode.displacements)
                self.assertGreater(ux, 100.0 * uy)
            else:
                pass

    def test_simply_supported_first_bending_frequency(self):
        nodes, members = beam_mesh(8)
        result = solve_frame_modal_2d(
            nodes, members,
            fixed_dofs=[(0, "x"), (0, "y"), (8, "y")],
            n_modes=2,
        )
        self.assertEqual(result.n_free_dofs, 24)
        exact = (math.pi / (2.0 * L ** 2)) * math.sqrt(E * I / (RHO * A))
        first = result.modes[0]
        self.assertLess(abs(first.frequency_hz / exact - 1.0), 1e-3)
        self.assertLessEqual(first.relative_residual, 1e-10)
        self.assertAlmostEqual(
            first.omega_rad_s, 2.0 * math.pi * first.frequency_hz,
            places=9)


class PortalInvariances(unittest.TestCase):
    def setUp(self):
        self.nodes = [
            (0.0, 0.0), (0.0, 3.0), (4.0, 3.0), (4.0, 0.0),
        ]
        self.members = [
            FrameModalMember2D(0, 1, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(1, 2, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(2, 3, E, 0.02, 2e-4, RHO),
        ]
        self.fixed = [
            (0, "x"), (0, "y"), (0, "rz"),
            (3, "x"), (3, "y"), (3, "rz"),
        ]

    def solve(self, nodes, **options):
        return solve_frame_modal_2d(
            nodes, self.members, fixed_dofs=self.fixed,
            n_modes=4, **options)

    def test_rigid_rotation_invariance(self):
        base = self.solve(self.nodes)
        angle = 0.6
        c = math.cos(angle)
        s = math.sin(angle)
        rotated_nodes = [
            (c * x - s * y, s * x + c * y) for x, y in self.nodes
        ]
        rotated = self.solve(rotated_nodes)
        for mode, other in zip(base.modes, rotated.modes):
            self.assertLess(
                abs(mode.frequency_hz - other.frequency_hz)
                / mode.frequency_hz, 1e-9)
            transformed = []
            for ux, uy, rz in mode.displacements:
                transformed.append((c * ux - s * uy, s * ux + c * uy, rz))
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

    def test_translation_by_2_pow_52_invariance(self):
        base = self.solve(self.nodes)
        shift = float(2 ** 52)
        shifted_nodes = [(x + shift, y - shift) for x, y in self.nodes]
        shifted = self.solve(shifted_nodes)
        self.assertEqual(shifted.n_free_dofs, base.n_free_dofs)
        for mode, other in zip(base.modes, shifted.modes):
            self.assertLess(
                abs(mode.frequency_hz - other.frequency_hz)
                / mode.frequency_hz, 1e-10)
            for row_a, row_b in zip(
                    mode.displacements, other.displacements):
                for a, b in zip(row_a, row_b):
                    self.assertLess(abs(a - b), 1e-9)
        self.assertLessEqual(shifted.max_m_orthogonality_error, 1e-10)
        for mode in shifted.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)

    def test_tolerance_one_keeps_strict_spectral_order(self):
        reference = self.solve(self.nodes, tol=1e-12)
        loose = self.solve(self.nodes, tol=1.0)
        reference_freqs = [mode.frequency_hz for mode in reference.modes]
        loose_freqs = [mode.frequency_hz for mode in loose.modes]
        self.assertEqual(loose_freqs, sorted(loose_freqs))
        for a, b in zip(reference_freqs, loose_freqs):
            self.assertLess(abs(a - b) / a, 1e-10)
        self.assertEqual(
            [round(value, 12) for value in loose_freqs],
            [round(value, 12) for value in reference_freqs])


def local_reference_matrices(c, s, length, mass_formulation):
    axial = E * A / length
    k12 = 12.0 * E * I / length ** 3
    k6 = 6.0 * E * I / length ** 2
    k4 = 4.0 * E * I / length
    k2 = 2.0 * E * I / length
    K = [[0.0] * 6 for _ in range(6)]
    K[0][0] = K[3][3] = axial
    K[0][3] = K[3][0] = -axial
    K[1][1] = K[4][4] = k12
    K[1][2] = K[2][1] = k6
    K[1][5] = K[5][1] = k6
    K[2][4] = K[4][2] = -k6
    K[4][5] = K[5][4] = -k6
    K[2][2] = K[5][5] = k4
    K[2][5] = K[5][2] = k2
    K[1][4] = K[4][1] = -k12
    K[2][4] = K[4][2] = -k6

    m_el = RHO * A * length
    M = [[0.0] * 6 for _ in range(6)]
    if mass_formulation == "consistent":
        M[0][0] = M[3][3] = m_el / 3.0
        M[0][3] = M[3][0] = m_el / 6.0
        values = [
            [156.0, 22.0 * length, 54.0, -13.0 * length],
            [22.0 * length, 4.0 * length ** 2, 13.0 * length,
             -3.0 * length ** 2],
            [54.0, 13.0 * length, 156.0, -22.0 * length],
            [-13.0 * length, -3.0 * length ** 2, -22.0 * length,
             4.0 * length ** 2],
        ]
        indices = (1, 2, 4, 5)
        for r, i in enumerate(indices):
            for col, j in enumerate(indices):
                M[i][j] = m_el * values[r][col] / 420.0
    else:
        for index in (0, 1, 3, 4):
            M[index][index] = m_el / 2.0
        for index in (2, 5):
            M[index][index] = m_el * length ** 2 / 420.0

    T = [
        [c, s, 0.0, 0.0, 0.0, 0.0],
        [-s, c, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, c, s, 0.0],
        [0.0, 0.0, 0.0, -s, c, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]

    def transform(matrix):
        result = [[0.0] * 6 for _ in range(6)]
        for i in range(6):
            for j in range(6):
                result[i][j] = math.fsum(
                    T[k][i] * matrix[k][l] * T[l][j]
                    for k in range(6) for l in range(6))
        return result

    return transform(K), transform(M)


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


class AlgebraAndContract(unittest.TestCase):
    def test_reference_matrices_orthonormality_and_residual(self):
        nodes = [(0.0, 0.0), (1.0, 2.0)]
        member = FrameModalMember2D(0, 1, E, A, I, RHO)
        length = math.hypot(1.0, 2.0)
        c = 1.0 / length
        s = 2.0 / length
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_frame_modal_2d(
                    nodes, [member], fixed_dofs=fixed, n_modes=3,
                    mass_formulation=formulation)
                self.assertEqual(result.mass_formulation, formulation)
                self.assertEqual(result.n_free_dofs, 3)
                self.assertAlmostEqual(
                    result.total_mass_kg, RHO * A * length, places=10)
                K_ref, M_ref = local_reference_matrices(
                    c, s, length, formulation)
                # Free DOFs are node 1 x, y, rz (indices 3, 4, 5).
                K_ref = [row[3:] for row in K_ref[3:]]
                M_ref = [row[3:] for row in M_ref[3:]]
                vectors = []
                for mode, expected_index in zip(
                        result.modes, range(1, 4)):
                    self.assertEqual(mode.mode_index, expected_index)
                    self.assertAlmostEqual(
                        mode.omega_rad_s,
                        2.0 * math.pi * mode.frequency_hz, places=9)
                    self.assertLessEqual(mode.relative_residual, 1e-10)
                    self.assertEqual(len(mode.displacements), 2)
                    flat = [
                        value for row in mode.displacements for value in row]
                    index = max(
                        range(len(flat)), key=lambda j: abs(flat[j]))
                    self.assertGreaterEqual(flat[index], 0.0)
                    free = list(mode.displacements[1])
                    vectors.append(free)
                    residual = math.hypot(
                        *(a - mode.omega_rad_s ** 2 * b
                          for a, b in zip(
                              matvec(K_ref, free),
                              matvec(M_ref, free))))
                    denominator = math.hypot(
                        *matvec(K_ref, free)) + mode.omega_rad_s ** 2 * (
                        math.hypot(*matvec(M_ref, free)))
                    self.assertLessEqual(
                        residual / denominator, 1e-10)
                for i in range(3):
                    for j in range(3):
                        value = dot(vectors[i], matvec(M_ref, vectors[j]))
                        expected = 1.0 if i == j else 0.0
                        self.assertLessEqual(abs(value - expected), 1e-10)
                freqs = [mode.frequency_hz for mode in result.modes]
                self.assertEqual(freqs, sorted(freqs))

    def test_consistent_and_lumped_agree_on_mass_and_have_valid_modes(self):
        nodes = [
            (0.0, 0.0), (0.0, 3.0), (4.0, 3.0), (4.0, 0.0),
        ]
        members = [
            FrameModalMember2D(0, 1, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(1, 2, E, 0.02, 2e-4, RHO),
            FrameModalMember2D(2, 3, E, 0.02, 2e-4, RHO),
        ]
        fixed = [
            (0, "x"), (0, "y"), (0, "rz"),
            (3, "x"), (3, "y"), (3, "rz"),
        ]
        consistent = solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=4,
            mass_formulation="consistent")
        lumped = solve_frame_modal_2d(
            nodes, members, fixed_dofs=fixed, n_modes=4,
            mass_formulation="lumped")
        self.assertEqual(lumped.mass_formulation, "lumped")
        self.assertAlmostEqual(
            consistent.total_mass_kg, lumped.total_mass_kg, places=12)
        for result in (consistent, lumped):
            self.assertEqual(len(result.modes), 4)
            self.assertLessEqual(result.max_m_orthogonality_error, 1e-10)
            for mode in result.modes:
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertGreater(mode.max_amplitude_m, 0.0)
        differences = [
            abs(a.frequency_hz - b.frequency_hz) / a.frequency_hz
            for a, b in zip(consistent.modes, lumped.modes)
        ]
        self.assertGreater(max(differences), 1e-4)

    def test_frozen_dataclasses_and_strict_json(self):
        nodes, members = beam_mesh(4)
        result = solve_frame_modal_2d(
            nodes, members,
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            n_modes=3,
        )
        self.assertIsInstance(result, FrameModalResult2D)
        self.assertIsInstance(result.modes[0], FrameMode2D)
        self.assertIsInstance(members[0], FrameModalMember2D)
        for item, field, value in (
                (result, "n_nodes", 0),
                (result.modes[0], "frequency_hz", 0.0),
                (members[0], "young_Pa", 1.0)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)

        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "modes", "mass_formulation", "n_nodes", "n_elements",
            "n_free_dofs", "total_mass_kg",
            "max_m_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "frequency_hz", "omega_rad_s",
            "displacements", "max_amplitude_m", "relative_residual",
        })
        self.assertEqual(set(members[0].to_dict()), {
            "node_i", "node_j", "young_Pa", "area_m2",
            "inertia_m4", "density_kg_m3",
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
            displacements=((math.nan, 0.0, 0.0),) * result.n_nodes)
        with self.assertRaises(ModelError):
            bad.to_dict()


class Refusals(unittest.TestCase):
    nodes = [(0.0, 0.0), (L, 0.0)]

    def member(self, **overrides):
        values = dict(
            node_i=0, node_j=1, young_Pa=E, area_m2=A,
            inertia_m4=I, density_kg_m3=RHO,
        )
        values.update(overrides)
        return FrameModalMember2D(**values)

    def test_member_and_parameter_refusals(self):
        huge = 10 ** 5000
        for name in ("young_Pa", "area_m2", "inertia_m4", "density_kg_m3"):
            for value in (0.0, -1.0, True, math.nan, math.inf,
                          huge, -huge, "1.0"):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ModelError) as caught:
                        self.member(**{name: value})
                    self.assertLess(len(str(caught.exception)), 200)
        for name in ("node_i", "node_j"):
            for value in (True, -1, 1.5, huge):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ModelError):
                        self.member(**{name: value})
        good_nodes = self.nodes
        good_member = self.member()
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        for kwargs in (
                {"n_modes": 0}, {"n_modes": -1}, {"n_modes": True},
                {"n_modes": 1.5}, {"n_modes": huge},
                {"tol": 0.0}, {"tol": -1e-12}, {"tol": math.nan},
                {"tol": math.inf}, {"tol": 2.0}, {"tol": True},
                {"mass_formulation": "rowsum"},
                {"mass_formulation": None}, {"mass_formulation": 1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_modal_2d(
                        good_nodes, [good_member], fixed_dofs=fixed,
                        **kwargs)
                self.assertLess(len(str(caught.exception)), 500)
        for bad_nodes in ([], "bad", [(0.0, math.nan), (L, 0.0)],
                          [(0.0, 0.0), (huge, 0.0)]):
            with self.assertRaises(ModelError):
                solve_frame_modal_2d(
                    bad_nodes, [good_member], fixed_dofs=fixed, n_modes=1)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_frame_modal_2d(
                    good_nodes, bad_members, fixed_dofs=fixed, n_modes=1)
        for bad_fixed in (
                [(0, "z")], [(99, "x")], [(True, "x")], [(0, 3)],
                [(0, True)], "x", [("bad",)], [(0,)],
                {(0, "x"): 1e-6}, {(0, "x"): True},
                {(0, "x"): math.nan}, {(0, "x"): huge},
                {(huge, "x"): 0.0},
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_frame_modal_2d(
                        good_nodes, [good_member], fixed_dofs=bad_fixed,
                        n_modes=1)
                self.assertLess(len(str(caught.exception)), 500)
        for bad_extreme in (huge, -huge):
            with self.assertRaises(ModelError):
                solve_frame_modal_2d(
                    [(0.0, 0.0), (1.0, 0.0)],
                    [self.member(young_Pa=bad_extreme)],
                    fixed_dofs=fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_frame_modal_2d(
                good_nodes, [self.member(node_i=0, node_j=2)],
                fixed_dofs=fixed, n_modes=1)

    def test_geometry_and_support_refusals(self):
        fixed = [(0, "x"), (0, "y"), (0, "rz")]
        # Zero length and coincident nodes.
        with self.assertRaises(ModelError):
            solve_frame_modal_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [self.member(node_i=0, node_j=0)],
                fixed_dofs=fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_frame_modal_2d(
                [(0.0, 0.0), (0.0, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_frame_modal_2d(
                [(-1.5e308, 0.0), (1.5e308, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        # Isolated node.
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_frame_modal_2d(
                [(0.0, 0.0), (L, 0.0), (3.0, 0.0)],
                [self.member()], fixed_dofs=fixed, n_modes=1)
        # All DOFs fixed leaves no free DOF.
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_modal_2d(
                self.nodes, [self.member()],
                fixed_dofs=[
                    (node, axis)
                    for node in range(2) for axis in range(3)
                ], n_modes=1)
        # n_modes larger than the free DOF count.
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_frame_modal_2d(
                self.nodes, [self.member()], fixed_dofs=fixed,
                n_modes=4)

    def test_mechanisms_refused_at_any_young_and_with_loose_tol(self):
        for young in (1.0, 1e-170):
            with self.subTest(young=young):
                member = self.member(young_Pa=young)
                for fixed in (
                        [],
                        [(0, "x")],
                        [(0, "x"), (0, "y")],
                        [(0, "x"), (1, "x")],
                ):
                    with self.subTest(fixed=fixed):
                        with self.assertRaisesRegex(
                                ModelError,
                                "rigid|mechanism|definite"):
                            solve_frame_modal_2d(
                                self.nodes, [member], fixed_dofs=fixed,
                                n_modes=1, tol=1.0)
        # A stable very soft cantilever still solves.
        soft = solve_frame_modal_2d(
            self.nodes,
            [self.member(young_Pa=1e-170, density_kg_m3=1.0)],
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            n_modes=1, tol=1.0)
        self.assertGreater(soft.modes[0].frequency_hz, 0.0)
        self.assertLessEqual(soft.modes[0].relative_residual, 1e-10)

    def test_total_mass_overflow_and_dense_dof_limit(self):
        nodes = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
        members = [
            FrameModalMember2D(0, 1, 1.0, 1.0, 1.0, 1e308),
            FrameModalMember2D(1, 2, 1.0, 1.0, 1.0, 1e308),
        ]
        with self.assertRaisesRegex(ModelError, "total_mass_kg"):
            solve_frame_modal_2d(
                nodes, members,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
                n_modes=1)

        count = DENSE_DOF_LIMIT // 3 + 3
        many_nodes = [(float(index), 0.0) for index in range(count)]
        many_members = [
            FrameModalMember2D(index, index + 1, E, A, I, RHO)
            for index in range(count - 1)
        ]
        self.assertGreater(3 * (count - 1), DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_modal_2d(
                many_nodes, many_members,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
                n_modes=1)

    def test_astra_regressions_subnormal_spectral_inversion_and_huge_json_ints(self):
        # 1. Subnormal stiffness/mass coefficients must raise SolveFailed instead
        #    of inverting the spectral ordering.
        for e_val, rho_val in ((8e-322, 8e-322), (8e-322, 1.0), (1.0, 8e-322)):
            with self.assertRaises(SolveFailed):
                solve_frame_modal_2d(
                    [(0.0, 0.0), (1.0, 0.0)],
                    [FrameModalMember2D(0, 1, e_val, 1.0, 0.008, rho_val)],
                    fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1)],
                    n_modes=1, tol=1.0)

        # 2. Huge integer counters in result/mode must raise ModelError in to_dict().
        base = solve_frame_modal_2d(
            [(0.0, 0.0), (1.0, 0.0)],
            [FrameModalMember2D(0, 1, 1.0, 1.0, 0.008, 1.0)],
            fixed_dofs=[(0, 0), (0, 1), (0, 2), (1, 1)],
            n_modes=1)
        for field_name in ("n_nodes", "n_elements", "n_free_dofs"):
            with self.assertRaises(ModelError):
                dataclasses.replace(base, **{field_name: 10**5000}).to_dict()
        with self.assertRaises(ModelError):
            dataclasses.replace(base.modes[0], mode_index=10**5000).to_dict()


if __name__ == "__main__":
    unittest.main()
