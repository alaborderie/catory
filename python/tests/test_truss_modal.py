"""2D and 3D pin-jointed truss modal analysis: analytic, algebra and refusals."""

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
from catory.truss_modal import (DENSE_DOF_LIMIT,  # noqa: E402
                                TrussModalMember, TrussModalResult,
                                TrussMode, solve_truss_modal_2d,
                                solve_truss_modal_3d)


E = 210e9
A = 0.01
RHO = 7850.0
L = 2.0


def close(actual, expected, rel=1e-10, abs_tol=1e-10):
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol)


def matvec(matrix, vector):
    return [math.fsum(a * b for a, b in zip(row, vector)) for row in matrix]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def clamp_nodes(*nodes, dim=2):
    return [(node, axis) for node in nodes for axis in range(dim)]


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


def reference_matrices(nodes, members, fixed, dim, formulation):
    """Independent dense free K and M assembled directly from the bars."""
    fixed_set = set()
    for node, axis in fixed:
        if isinstance(axis, str):
            axis = "xyz".index(axis)
        fixed_set.add((node, axis))
    free = []
    free_index = {}
    for node in range(len(nodes)):
        for axis in range(dim):
            if (node, axis) not in fixed_set:
                free_index[(node, axis)] = len(free)
                free.append((node, axis))
    n_free = len(free)
    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for member in members:
        point_i = nodes[member.n0]
        point_j = nodes[member.n1]
        differences = [point_j[a] - point_i[a] for a in range(dim)]
        length = math.hypot(*differences)
        direction = [value / length for value in differences]
        stiffness = member.young_Pa * member.area_m2 / length
        mass = member.density_kg_m3 * member.area_m2 * length
        dofs = (
            [(member.n0, axis) for axis in range(dim)]
            + [(member.n1, axis) for axis in range(dim)]
        )
        n_local = 2 * dim
        for p in range(n_local):
            row = free_index.get(dofs[p])
            if row is None:
                continue
            for q in range(n_local):
                column = free_index.get(dofs[q])
                if column is None:
                    continue
                sign = 1.0 if (p < dim) == (q < dim) else -1.0
                K[row][column] += (
                    sign * stiffness * direction[p % dim] * direction[q % dim])
        if formulation == "consistent":
            for p in range(n_local):
                row = free_index.get(dofs[p])
                if row is None:
                    continue
                for q in range(n_local):
                    column = free_index.get(dofs[q])
                    if column is None or p % dim != q % dim:
                        continue
                    same_node = (p < dim) == (q < dim)
                    M[row][column] += (
                        mass / 6.0 * (2.0 if same_node else 1.0))
        else:
            for p in range(n_local):
                row = free_index.get(dofs[p])
                if row is not None:
                    M[row][row] += mass / 2.0
    return free, K, M


def check_modes_against_reference(test, result, nodes, members, fixed, dim,
                                  formulation):
    free, K_ref, M_ref = reference_matrices(
        nodes, members, fixed, dim, formulation)
    test.assertEqual(result.n_free_dofs, len(free))
    test.assertEqual(result.mass_formulation, formulation)
    test.assertEqual(result.dimension, dim)
    vectors = []
    for mode in result.modes:
        vector = [
            mode.displacements[node][axis] for node, axis in free]
        vectors.append(vector)
        K_phi = matvec(K_ref, vector)
        M_phi = matvec(M_ref, vector)
        omega = mode.angular_frequency_rad_s
        omega2 = omega * omega
        residual = math.hypot(
            *(a - omega2 * b for a, b in zip(K_phi, M_phi)))
        denominator = math.hypot(*K_phi) + omega2 * math.hypot(*M_phi)
        test.assertLessEqual(residual / denominator, 1e-9)
        mass = dot(vector, M_phi)
        stiffness = dot(vector, K_phi)
        test.assertAlmostEqual(mode.generalized_mass_kg, mass, delta=1e-8)
        test.assertAlmostEqual(mode.generalized_mass_kg, 1.0, delta=1e-8)
        test.assertAlmostEqual(
            mode.generalized_stiffness_N_m,
            stiffness, delta=1e-7 * abs(stiffness))
        test.assertAlmostEqual(
            mode.angular_frequency_rad_s,
            2.0 * math.pi * mode.frequency_Hz, places=9)
        test.assertAlmostEqual(
            mode.period_s, 1.0 / mode.frequency_Hz, places=12)
        test.assertLessEqual(mode.relative_residual, 1e-10)
        flipped = [value for row in mode.displacements for value in row]
        largest = max(range(len(flipped)), key=lambda j: abs(flipped[j]))
        test.assertGreaterEqual(flipped[largest], 0.0)
    for i in range(len(vectors)):
        for j in range(len(vectors)):
            value = dot(vectors[i], matvec(M_ref, vectors[j]))
            target = 1.0 if i == j else 0.0
            test.assertLessEqual(abs(value - target), 1e-8)
    test.assertLessEqual(result.max_relative_residual, 1e-10)
    test.assertLessEqual(result.max_orthogonality_error, 1e-10)
    frequencies = [mode.frequency_Hz for mode in result.modes]
    test.assertEqual(frequencies, sorted(frequencies))


class AxialBarAnalytic(unittest.TestCase):
    def mesh_2d(self, n_elements):
        nodes = [(L * index / n_elements, 0.0)
                 for index in range(n_elements + 1)]
        members = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(n_elements)
        ]
        fixed = [(0, "x"), (0, "y")] + [
            (node, "y") for node in range(1, n_elements + 1)]
        return nodes, members, fixed

    def mesh_3d(self, n_elements):
        nodes = [(L * index / n_elements, 0.0, 0.0)
                 for index in range(n_elements + 1)]
        members = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(n_elements)
        ]
        fixed = [(0, "x"), (0, "y"), (0, "z")] + [
            (node, axis)
            for node in range(1, n_elements + 1)
            for axis in ("y", "z")
        ]
        return nodes, members, fixed

    def test_single_element_closed_forms_2d_and_3d(self):
        nodes2 = [(0.0, 0.0), (L, 0.0)]
        member = TrussModalMember(0, 1, E, A, RHO)
        fixed2 = [(0, "x"), (0, "y"), (1, "y")]
        mass_el = RHO * A * L
        for formulation, factor in (("consistent", 3.0), ("lumped", 2.0)):
            with self.subTest(dim=2, formulation=formulation):
                result = solve_truss_modal_2d(
                    nodes2, [member], fixed2, n_modes=1,
                    mass_formulation=formulation)
                expected = (
                    math.sqrt(factor * E / (RHO * L * L))
                    / (2.0 * math.pi))
                self.assertAlmostEqual(
                    result.modes[0].frequency_Hz, expected, places=9)
                self.assertAlmostEqual(
                    result.total_mass_kg, mass_el, places=9)
                self.assertEqual(result.dimension, 2)
                self.assertEqual(result.n_nodes, 2)
                self.assertEqual(result.n_members, 1)
                self.assertEqual(result.n_free_dofs, 1)
                self.assertEqual(result.n_requested_modes, 1)
        nodes3 = [(0.0, 0.0, 0.0), (L, 0.0, 0.0)]
        fixed3 = [(0, "x"), (0, "y"), (0, "z"), (1, "y"), (1, "z")]
        for formulation, factor in (("consistent", 3.0), ("lumped", 2.0)):
            with self.subTest(dim=3, formulation=formulation):
                result = solve_truss_modal_3d(
                    nodes3, [member], fixed3, n_modes=1,
                    mass_formulation=formulation)
                expected = (
                    math.sqrt(factor * E / (RHO * L * L))
                    / (2.0 * math.pi))
                self.assertAlmostEqual(
                    result.modes[0].frequency_Hz, expected, places=9)
                self.assertAlmostEqual(
                    result.total_mass_kg, mass_el, places=9)
                self.assertEqual(result.dimension, 3)

    def test_meshed_bar_converges_to_continuum_axial_frequency(self):
        expected = math.sqrt(E / RHO) / (4.0 * L)
        nodes2, members2, fixed2 = self.mesh_2d(16)
        result2 = solve_truss_modal_2d(
            nodes2, members2, fixed2, n_modes=3)
        self.assertEqual(result2.n_free_dofs, 16)
        self.assertLess(
            abs(result2.modes[0].frequency_Hz - expected) / expected, 1e-3)
        self.assertLessEqual(result2.max_relative_residual, 1e-10)
        self.assertLessEqual(result2.max_orthogonality_error, 1e-10)
        self.assertAlmostEqual(
            result2.total_mass_kg, RHO * A * L, places=8)

        nodes3, members3, fixed3 = self.mesh_3d(16)
        result3 = solve_truss_modal_3d(
            nodes3, members3, fixed3, n_modes=3)
        self.assertEqual(result3.n_free_dofs, 16)
        self.assertLess(
            abs(result3.modes[0].frequency_Hz - expected) / expected, 1e-3)
        self.assertLessEqual(result3.max_relative_residual, 1e-10)
        self.assertLessEqual(result3.max_orthogonality_error, 1e-10)


class TriangularAndTetrahedralReference(unittest.TestCase):
    def test_triangle_2d_reference_matrices_and_formulations(self):
        nodes = [(0.0, 0.0), (8.0, 0.0), (4.0, 3.0)]
        members = [
            TrussModalMember(0, 1, E, A, RHO),
            TrussModalMember(0, 2, E, A, RHO),
            TrussModalMember(1, 2, E, A, RHO),
        ]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        frequencies = {}
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_truss_modal_2d(
                    nodes, members, fixed, n_modes=3,
                    mass_formulation=formulation)
                check_modes_against_reference(
                    self, result, nodes, members, fixed, 2, formulation)
                self.assertEqual(len(result.modes), 3)
                frequencies[formulation] = [
                    mode.frequency_Hz for mode in result.modes]
        consistent = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=3,
            mass_formulation="consistent")
        lumped = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=3,
            mass_formulation="lumped")
        self.assertAlmostEqual(
            consistent.total_mass_kg, lumped.total_mass_kg, places=9)
        differences = [
            abs(a.frequency_Hz - b.frequency_Hz) / a.frequency_Hz
            for a, b in zip(consistent.modes, lumped.modes)
        ]
        self.assertGreater(max(differences), 1e-4)

    def test_tetrahedron_3d_reference_matrices_and_formulations(self):
        nodes = [
            (0.0, 0.0, 0.0), (3.0, 0.0, 0.0),
            (0.0, 4.0, 0.0), (0.0, 0.0, 5.0),
        ]
        members = [
            TrussModalMember(0, 1, E, A, RHO),
            TrussModalMember(1, 2, E, A, RHO),
            TrussModalMember(2, 0, E, A, RHO),
            TrussModalMember(0, 3, E, A, RHO),
            TrussModalMember(1, 3, E, A, RHO),
            TrussModalMember(2, 3, E, A, RHO),
        ]
        fixed = clamp_nodes(0, 1, 2, dim=3)
        for formulation in ("consistent", "lumped"):
            with self.subTest(formulation=formulation):
                result = solve_truss_modal_3d(
                    nodes, members, fixed, n_modes=3,
                    mass_formulation=formulation)
                check_modes_against_reference(
                    self, result, nodes, members, fixed, 3, formulation)
                self.assertEqual(result.n_free_dofs, 3)
                self.assertEqual(result.n_nodes, 4)
                self.assertEqual(result.n_members, 6)
                self.assertAlmostEqual(
                    result.total_mass_kg,
                    RHO * A * (3.0 + 5.0 + 4.0 + 5.0
                               + math.sqrt(34.0) + math.sqrt(41.0)),
                    places=8)


class Invariances(unittest.TestCase):
    nodes_2d = [(0.0, 0.0), (8.0, 0.0), (4.0, 3.0)]

    def members_2d(self, density=RHO):
        return [
            TrussModalMember(0, 1, E, A, density),
            TrussModalMember(0, 2, E, A, density),
            TrussModalMember(1, 2, E, A, density),
        ]

    fixed_2d_clamped = [
        (0, "x"), (0, "y"), (1, "x"), (1, "y")]

    def assert_equivalent(self, base, other, transform=None,
                          freq_rel=1e-9, vec_rel=1e-8):
        self.assertEqual(len(base.modes), len(other.modes))
        for mode, shifted in zip(base.modes, other.modes):
            self.assertLess(
                abs(mode.frequency_Hz - shifted.frequency_Hz)
                / mode.frequency_Hz, freq_rel)
            if transform is None:
                transformed = [
                    value for row in mode.displacements for value in row]
            else:
                transformed = []
                for row in mode.displacements:
                    transformed.extend(transform(row))
            actual = [
                value for row in shifted.displacements for value in row]
            if dot(transformed, actual) < 0.0:
                actual = [-value for value in actual]
            scale = max(
                max(abs(value) for value in transformed),
                max(abs(value) for value in actual), 1.0)
            self.assertLess(
                max(abs(a - b) for a, b in zip(transformed, actual)),
                vec_rel * scale)
        for result in (base, other):
            self.assertLessEqual(result.max_relative_residual, 1e-10)
            self.assertLessEqual(result.max_orthogonality_error, 1e-10)

    def test_rotation_invariance_2d(self):
        members = self.members_2d()
        base = solve_truss_modal_2d(
            self.nodes_2d, members, self.fixed_2d_clamped, n_modes=2)
        angle = 0.7
        c = math.cos(angle)
        s = math.sin(angle)
        rotated_nodes = [
            (c * x - s * y, s * x + c * y)
            for x, y in self.nodes_2d
        ]
        rotated = solve_truss_modal_2d(
            rotated_nodes, members, self.fixed_2d_clamped, n_modes=2)
        self.assert_equivalent(
            base, rotated,
            transform=lambda row: (c * row[0] - s * row[1],
                                   s * row[0] + c * row[1]))

    def test_rotation_invariance_3d(self):
        nodes = [
            (0.0, 0.0, 0.0), (3.0, 0.0, 0.0),
            (0.0, 4.0, 0.0), (0.0, 0.0, 5.0),
        ]
        members = [
            TrussModalMember(0, 1, E, A, RHO),
            TrussModalMember(1, 2, E, A, RHO),
            TrussModalMember(2, 0, E, A, RHO),
            TrussModalMember(0, 3, E, A, RHO),
            TrussModalMember(1, 3, E, A, RHO),
            TrussModalMember(2, 3, E, A, RHO),
        ]
        fixed = clamp_nodes(0, 1, 2, dim=3)
        base = solve_truss_modal_3d(nodes, members, fixed, n_modes=3)
        Q = orthogonal_matrix(0.7, -0.4, 1.1)
        rotated_nodes = [apply_rotation(Q, point) for point in nodes]
        rotated = solve_truss_modal_3d(
            rotated_nodes, members, fixed, n_modes=3)
        self.assert_equivalent(
            base, rotated,
            transform=lambda row: apply_rotation(Q, row))

    def test_translation_by_2_pow_52_2d_and_3d(self):
        shift = float(2 ** 52)
        members = self.members_2d()
        base2 = solve_truss_modal_2d(
            self.nodes_2d, members, self.fixed_2d_clamped, n_modes=2)
        shifted_nodes2 = [
            (x + shift, y - shift) for x, y in self.nodes_2d]
        shifted2 = solve_truss_modal_2d(
            shifted_nodes2, members, self.fixed_2d_clamped, n_modes=2)
        self.assert_equivalent(
            base2, shifted2, freq_rel=1e-10, vec_rel=1e-9)

        nodes3 = [
            (0.0, 0.0, 0.0), (3.0, 0.0, 0.0),
            (0.0, 4.0, 0.0), (0.0, 0.0, 5.0),
        ]
        members3 = [
            TrussModalMember(0, 1, E, A, RHO),
            TrussModalMember(1, 2, E, A, RHO),
            TrussModalMember(2, 0, E, A, RHO),
            TrussModalMember(0, 3, E, A, RHO),
            TrussModalMember(1, 3, E, A, RHO),
            TrussModalMember(2, 3, E, A, RHO),
        ]
        fixed3 = clamp_nodes(0, 1, 2, dim=3)
        base3 = solve_truss_modal_3d(nodes3, members3, fixed3, n_modes=3)
        shifted_nodes3 = [
            (x + shift, y - shift, z + shift) for x, y, z in nodes3]
        shifted3 = solve_truss_modal_3d(
            shifted_nodes3, members3, fixed3, n_modes=3)
        self.assert_equivalent(
            base3, shifted3, freq_rel=1e-10, vec_rel=1e-9)

    def test_tolerance_one_keeps_strict_spectral_order(self):
        nodes = self.nodes_2d
        members = self.members_2d()
        fixed = self.fixed_2d_clamped
        reference = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=2, tol=1e-12)
        loose = solve_truss_modal_2d(
            nodes, members, fixed, n_modes=2, tol=1.0)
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


class ContractAndJson(unittest.TestCase):
    def test_frozen_dataclasses_and_strict_json(self):
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        member = TrussModalMember(0, 1, E, A, RHO)
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        result = solve_truss_modal_2d(
            nodes, [member], fixed, n_modes=1)
        self.assertIsInstance(result, TrussModalResult)
        self.assertIsInstance(result.modes[0], TrussMode)
        self.assertIsInstance(member, TrussModalMember)
        for item, field, value in (
                (result, "n_nodes", 0),
                (result.modes[0], "frequency_Hz", 0.0),
                (member, "young_Pa", 1.0)):
            with self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(item, field, value)

        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dimension", "modes", "total_mass_kg", "mass_formulation",
            "n_nodes", "n_members", "n_free_dofs", "n_requested_modes",
            "max_relative_residual", "max_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "frequency_Hz", "angular_frequency_rad_s",
            "period_s", "generalized_mass_kg", "generalized_stiffness_N_m",
            "relative_residual", "displacements",
        })
        self.assertEqual(set(member.to_dict()), {
            "n0", "n1", "young_Pa", "area_m2", "density_kg_m3",
        })
        self.assertEqual(payload["dimension"], 2)
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

        bad = dataclasses.replace(result, total_mass_kg=math.nan)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result, dimension=4)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result, mass_formulation="rowsum")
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
            displacements=((math.nan, 0.0), (0.0, 0.0)))
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result.modes[0], generalized_mass_kg=0.0)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result.modes[0], frequency_Hz=0.0)
        with self.assertRaises(ModelError):
            bad.to_dict()
        bad = dataclasses.replace(result, modes=())
        with self.assertRaises(ModelError):
            bad.to_dict()

    def test_member_and_parameter_refusals(self):
        huge = 10 ** 5000
        for name in ("young_Pa", "area_m2", "density_kg_m3"):
            for value in (0.0, -1.0, True, math.nan, math.inf, -math.inf,
                          huge, -huge, "1.0"):
                with self.subTest(name=name, value=value):
                    kwargs = dict(
                        young_Pa=E, area_m2=A, density_kg_m3=RHO)
                    kwargs[name] = value
                    with self.assertRaises(ModelError) as caught:
                        TrussModalMember(0, 1, **kwargs)
                    self.assertLess(len(str(caught.exception)), 200)
        for name in ("n0", "n1"):
            for value in (True, -1, 1.5, huge):
                with self.subTest(name=name, value=value):
                    kwargs = dict(n0=0, n1=1)
                    kwargs[name] = value
                    with self.assertRaises(ModelError) as caught:
                        TrussModalMember(
                            kwargs["n0"], kwargs["n1"], E, A, RHO)
                    self.assertLess(len(str(caught.exception)), 200)

        member = TrussModalMember(0, 1, E, A, RHO)
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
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
                    solve_truss_modal_2d(
                        nodes, [member], fixed, **kwargs)
                self.assertLess(len(str(caught.exception)), 500)
        for bad_nodes in (
                [], "bad", [(0.0, 0.0), (1.0, 0.0, 0.0)],
                [(0.0, math.nan), (1.0, 0.0)],
                [(0.0, 0.0), (huge, 0.0)],
                [("0", 0.0), (1.0, 0.0)],
                [(True, 0.0), (1.0, 0.0)]):
            with self.assertRaises(ModelError):
                solve_truss_modal_2d(
                    bad_nodes, [member], fixed, n_modes=1)
        for bad_nodes in (
                [], "bad", [(0.0, 0.0), (1.0, 0.0)],
                [(0.0, 0.0, math.nan), (1.0, 0.0, 0.0)],
                [(0.0, 0.0, 0.0), (1.0, 0.0, huge)]):
            with self.assertRaises(ModelError):
                solve_truss_modal_3d(
                    bad_nodes, [member], fixed_dofs=[], n_modes=1)
        for bad_members in ([], "bad", [object()]):
            with self.assertRaises(ModelError):
                solve_truss_modal_2d(
                    nodes, bad_members, fixed, n_modes=1)
        for bad_fixed in (
                [(0, "z")], [(99, "x")], [(True, "x")], [(0, 2)],
                [(0, True)], "x", [("bad",)], [(0,)], [(0, 0, 0)],
                {(0, "x"): 1e-6}, {(0, "x"): True},
                {(0, "x"): math.nan}, {(0, "x"): huge},
                {(huge, "x"): 0.0},
        ):
            with self.subTest(bad_fixed=bad_fixed):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_modal_2d(
                        nodes, [member], bad_fixed, n_modes=1)
                self.assertLess(len(str(caught.exception)), 500)
        string_fixed = [(0, "x"), (0, "y"), (1, "y")]
        result = solve_truss_modal_2d(
            nodes, [member], string_fixed, n_modes=1)
        self.assertGreater(result.modes[0].frequency_Hz, 0.0)
        for bad_fixed in (
                [(0, "w")], [(0, 3)], [(0, True)],
                {(0, "x"): 1e-6}, {(0, "x"): math.nan}):
            with self.assertRaises(ModelError):
                solve_truss_modal_3d(
                    [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                    [member], bad_fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_modal_2d(
                nodes, [TrussModalMember(0, 2, E, A, RHO)],
                fixed, n_modes=1)

    def test_geometry_support_and_dense_limit_refusals(self):
        member = TrussModalMember(0, 1, E, A, RHO)
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        with self.assertRaises(ModelError):
            solve_truss_modal_2d(
                [(0.0, 0.0), (0.0, 0.0)], [member], fixed)
        with self.assertRaises(ModelError):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussModalMember(0, 0, E, A, RHO)], fixed)
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.0, 0.0), (3.0, 0.0)],
                [member], fixed)
        with self.assertRaises(ModelError):
            solve_truss_modal_2d(
                [(-1.5e308, 0.0), (1.5e308, 0.0)], [member], fixed)
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.0, 0.0)], [member],
                [(0, "x"), (0, "y"), (1, "x"), (1, "y")])
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.0, 0.0)], [member], fixed, n_modes=2)
        with self.assertRaises(ModelError):
            solve_truss_modal_3d(
                [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
                [member], [(0, "x"), (0, "y"), (0, "z"),
                           (1, "y"), (1, "z")])
        with self.assertRaisesRegex(ModelError, "isolated"):
            solve_truss_modal_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                [member], [(0, "x"), (0, "y"), (0, "z")])

        count = DENSE_DOF_LIMIT // 2 + 3
        many_nodes = [(float(index), 0.0) for index in range(count)]
        many_members = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count - 1)
        ]
        self.assertGreater(2 * count - 2, DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_modal_2d(
                many_nodes, many_members, [(0, "x"), (0, "y")],
                n_modes=1)
        count3 = DENSE_DOF_LIMIT // 3 + 3
        many_nodes3 = [
            (float(index), 0.0, 0.0) for index in range(count3)]
        many_members3 = [
            TrussModalMember(index, index + 1, E, A, RHO)
            for index in range(count3 - 1)
        ]
        self.assertGreater(3 * count3 - 3, DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_modal_3d(
                many_nodes3, many_members3,
                [(0, "x"), (0, "y"), (0, "z")], n_modes=1)

    def test_total_mass_overflow(self):
        side = 1.0
        height = math.sqrt(3.0) / 2.0
        nodes = [(0.0, 0.0), (side, 0.0), (0.5 * side, height)]
        members = [
            TrussModalMember(0, 2, 1.0, 1.0, 1e308),
            TrussModalMember(1, 2, 1.0, 1.0, 1e308),
        ]
        fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
        with self.assertRaisesRegex(ModelError, "total_mass_kg"):
            solve_truss_modal_2d(
                nodes, members, fixed, n_modes=1)


class MechanismsAndNumerics(unittest.TestCase):
    def test_mechanisms_refused_at_any_young_and_with_loose_tol(self):
        nodes2 = [(0.0, 0.0), (1.0, 0.0)]
        for young in (1.0, 1e-170, 1e-310):
            with self.subTest(young=young):
                member = TrussModalMember(0, 1, young, 1.0, 1.0)
                for fixed in (
                        [],
                        [(0, "x"), (0, "y")],
                        [(0, "x"), (1, "x")],
                        [(0, "x"), (0, "y"), (1, "x")],
                ):
                    with self.subTest(fixed=fixed):
                        with self.assertRaisesRegex(
                                ModelError, "mechanism|rigid|definite"):
                            solve_truss_modal_2d(
                                nodes2, [member], fixed, n_modes=1,
                                tol=1.0)
        # A square with four perimeter bars violates Maxwell and hinges.
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        square_members = [
            TrussModalMember(0, 1, 1.0, 1.0, 1.0),
            TrussModalMember(1, 2, 1.0, 1.0, 1.0),
            TrussModalMember(2, 3, 1.0, 1.0, 1.0),
            TrussModalMember(3, 0, 1.0, 1.0, 1.0),
        ]
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_modal_2d(
                square, square_members,
                [(0, "x"), (0, "y"), (1, "y")], n_modes=1, tol=1.0)
        # Duplicate bar keeps enough rows but not enough rank.
        chain_nodes = [(0.0, 0.0), (44.0, 44.0), (88.0, 89.0)]
        for young in (1.0, 1e-170, 1e-310):
            with self.assertRaises(ModelError):
                solve_truss_modal_2d(
                    chain_nodes,
                    [TrussModalMember(0, 1, young, 1.0, 1.0),
                     TrussModalMember(0, 1, young, 1.0, 1.0),
                     TrussModalMember(1, 2, young, 1.0, 1.0)],
                    [(0, 0), (0, 1), (2, 1)], n_modes=1, tol=1.0)

        nodes3 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        for young in (1.0, 1e-170, 1e-310):
            with self.subTest(dim=3, young=young):
                member3 = TrussModalMember(0, 1, young, 1.0, 1.0)
                for fixed in (
                        [],
                        [(0, "x"), (0, "y"), (0, "z")],
                        [(0, "x"), (0, "y"), (0, "z"), (1, "x")],
                ):
                    with self.subTest(fixed=fixed):
                        with self.assertRaisesRegex(
                                ModelError, "mechanism|rigid|definite"):
                            solve_truss_modal_3d(
                                nodes3, [member3], fixed, n_modes=1,
                                tol=1.0)
        planar_nodes = [
            (0.0, 0.0, 0.0), (44.0, 44.0, 0.0), (88.0, 89.0, 0.0)]
        for young in (1.0, 1e-170):
            with self.assertRaises(ModelError):
                solve_truss_modal_3d(
                    planar_nodes,
                    [TrussModalMember(0, 1, young, 1.0, 1.0),
                     TrussModalMember(0, 1, young, 1.0, 1.0),
                     TrussModalMember(1, 2, young, 1.0, 1.0)],
                    [(0, 0), (0, 1), (0, 2), (1, 2), (2, 1), (2, 2)],
                    n_modes=1, tol=1.0)
        # Tripod missing one bar has a free transverse mode.
        tripod_nodes = [
            (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
        ]
        fixed = clamp_nodes(0, 1, 2, dim=3)
        with self.assertRaisesRegex(
                ModelError, "mechanism|rigid|definite"):
            solve_truss_modal_3d(
                tripod_nodes,
                [TrussModalMember(0, 3, 1.0, 1.0, 1.0),
                 TrussModalMember(1, 3, 1.0, 1.0, 1.0),
                 TrussModalMember(2, 0, 1.0, 1.0, 1.0)],
                fixed, n_modes=1, tol=1.0)

    def test_stable_soft_truss_solves_with_loose_tolerance(self):
        result = solve_truss_modal_2d(
            [(0.0, 0.0), (1.0, 0.0)],
            [TrussModalMember(0, 1, 1e-170, 1.0, 1.0)],
            [(0, "x"), (0, "y"), (1, "y")],
            n_modes=1, tol=1.0)
        self.assertGreater(result.modes[0].frequency_Hz, 0.0)
        self.assertLessEqual(result.modes[0].relative_residual, 1e-10)

    def test_coefficient_underflow_and_overflow_refusals(self):
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        for young, area, density in (
                (8e-322, 1.0, 1.0),
                (1e-200, 1e-200, 1.0),
                (1.0, 1.0, 8e-322),
                (1.5e308, 10.0, 1.0),
        ):
            with self.subTest(young=young, area=area, density=density):
                member = TrussModalMember(0, 1, young, area, density)
                with self.assertRaises(SolveFailed):
                    solve_truss_modal_2d(
                        nodes, [member], fixed, n_modes=1, tol=1.0)
        # Overflow specifically in the density*area*length product.
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                [(0.0, 0.0), (10.0, 0.0)],
                [TrussModalMember(0, 1, 1.0, 1.0, 1.5e308)],
                [(0, "x"), (0, "y"), (1, "y")], n_modes=1)
        # Subnormal mass multiplication also refused.
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussModalMember(0, 1, 1.0, 1e-200, 1e-200)],
                [(0, "x"), (0, "y"), (1, "y")], n_modes=1)

    def test_subnormal_eigenvalue_uses_direct_omega(self):
        for solve, nodes, fixed, member in (
            (solve_truss_modal_2d,
             [(0.0, 0.0), (1.0, 0.0)],
             [(0, "x"), (0, "y"), (1, "y")],
             TrussModalMember(0, 1, 1e-296, 0.01, 1e290)),
            (solve_truss_modal_3d,
             [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
             [(0, "x"), (0, "y"), (0, "z"), (1, "y"), (1, "z")],
             TrussModalMember(0, 1, 1e-296, 0.01, 1e290)),
        ):
            with self.subTest(solve=solve.__name__):
                result = solve(nodes, [member], fixed, n_modes=1, tol=1.0)
                mode = result.modes[0]
                self.assertGreater(mode.frequency_Hz, 0.0)
                self.assertGreater(mode.angular_frequency_rad_s, 0.0)
                self.assertTrue(math.isfinite(mode.period_s))
                self.assertGreater(mode.period_s, 0.0)
                self.assertLessEqual(mode.relative_residual, 1e-10)
                self.assertGreaterEqual(mode.generalized_stiffness_N_m, 0.0)

    def test_extreme_dynamic_range_normalisation_refuses(self):
        # Two orthogonal bars: K diagonals differ by 1e308 -> subnormal K_s.
        nodes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        members = [
            TrussModalMember(0, 1, 1e308, 1.0, 1.0),
            TrussModalMember(0, 2, 1.0, 1.0, 1.0),
        ]
        fixed = [(0, "x"), (0, "y"), (1, "y"), (2, "x")]
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                nodes, members, fixed, n_modes=1, tol=1.0)

        # Same geometry with mass diagonals differing by 1e308 -> M_s.
        members = [
            TrussModalMember(0, 1, 1.0, 1.0, 1e308),
            TrussModalMember(0, 2, 1.0, 1.0, 1.0),
        ]
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                nodes, members, fixed, n_modes=1, tol=1.0)

        # 3D variant.
        nodes3 = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        members3 = [
            TrussModalMember(0, 1, 1e308, 1.0, 1.0),
            TrussModalMember(0, 2, 1.0, 1.0, 1.0),
        ]
        fixed3 = [(0, "x"), (0, "y"), (0, "z"),
                  (1, "y"), (1, "z"), (2, "x"), (2, "z")]
        with self.assertRaises(SolveFailed):
            solve_truss_modal_3d(
                nodes3, members3, fixed3, n_modes=1, tol=1.0)

    def test_huge_json_counters_rejected_without_echo(self):
        nodes = [(0.0, 0.0), (1.0, 0.0)]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        base = solve_truss_modal_2d(
            nodes, [TrussModalMember(0, 1, 1.0, 1.0, 1.0)],
            fixed, n_modes=1)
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

    def test_inputs_are_not_modified(self):
        nodes = [(0.0, 0.0), (8.0, 0.0), (4.0, 3.0)]
        members = [
            TrussModalMember(0, 1, E, A, RHO),
            TrussModalMember(0, 2, E, A, RHO),
            TrussModalMember(1, 2, E, A, RHO),
        ]
        fixed = [(0, "x"), (0, "y"), (1, "y")]
        nodes_before = list(nodes)
        members_before = list(members)
        fixed_before = list(fixed)
        solve_truss_modal_2d(nodes, members, fixed, n_modes=3)
        self.assertEqual(nodes, nodes_before)
        self.assertEqual(members, members_before)
        self.assertEqual(fixed, fixed_before)

    def test_astra_regressions_subnormal_projected_stiffness_and_length(self):
        # 1. Subnormal projected stiffness k_e * u_x^2 in 2D and 3D -> SolveFailed.
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                [(0.0, 0.0), (1.1e-10, 1.0)],
                [TrussModalMember(0, 1, 1.0, 3e-302, 1.0)],
                [(0, 0), (0, 1), (1, 1)],
                n_modes=1, tol=1.0)
        with self.assertRaises(SolveFailed):
            solve_truss_modal_3d(
                [(0.0, 0.0, 0.0), (1.1e-10, 1.0, 0.0)],
                [TrussModalMember(0, 1, 1.0, 3e-302, 1.0)],
                [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                n_modes=1, tol=1.0)

        # 2. Subnormal member length in 2D and 3D -> SolveFailed.
        d = 5e-324
        with self.assertRaises(SolveFailed):
            solve_truss_modal_2d(
                [(0.0, 0.0), (d, d)],
                [TrussModalMember(0, 1, 1e-300, 1.0, 1e308)],
                [(0, 0), (0, 1), (1, 1)],
                n_modes=1)
        with self.assertRaises(SolveFailed):
            solve_truss_modal_3d(
                [(0.0, 0.0, 0.0), (d, d, 0.0)],
                [TrussModalMember(0, 1, 1e-300, 1.0, 1e308)],
                [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                n_modes=1)


if __name__ == "__main__":
    unittest.main()
