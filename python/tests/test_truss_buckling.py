"""2D and 3D pin-jointed truss linear buckling: analytic, invariants, JSON."""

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
from catory.truss import (TrussElementResult, TrussMember,  # noqa: E402
                          TrussResult)
from catory.truss_buckling import (DENSE_DOF_LIMIT,  # noqa: E402
                                   TrussBucklingMode, TrussBucklingResult,
                                   _scaled_relative_residual,
                                   solve_truss_buckling_2d,
                                   solve_truss_buckling_3d)

E = 210e9
A = 0.01
F = 1e5


def close(actual, expected, rel=1e-12, abs_tol=1e-12):
    return math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol)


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


def von_mises_2d(a=2.0, h=1.0, force=-F):
    nodes = [(-a, 0.0), (a, 0.0), (0.0, h)]
    members = [
        TrussMember(0, 2, E, A),
        TrussMember(1, 2, E, A),
    ]
    fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
    load = {(2, "y"): force}
    return nodes, members, fixed, load


def tripod_3d(radius=1.0, height=2.0, force=-F):
    base = [
        (radius * math.cos(2.0 * math.pi * k / 3.0),
         radius * math.sin(2.0 * math.pi * k / 3.0),
         0.0)
        for k in range(3)
    ]
    nodes = base + [(0.0, 0.0, height)]
    members = [TrussMember(k, 3, E, A) for k in range(3)]
    fixed = [
        (node, axis)
        for node in range(3)
        for axis in ("x", "y", "z")
    ]
    load = {(3, "z"): force}
    return nodes, members, fixed, load


class BucklingCase(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-12):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")


class TestVonMises2D(BucklingCase):
    def test_exact_analytic_load_factor(self):
        a, h = 2.0, 1.0
        length = math.hypot(a, h)
        expected = 2.0 * E * A * h**3 / (F * a * a * length)
        nodes, members, fixed, load = von_mises_2d(a, h)
        result = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1)
        self.assertIsInstance(result, TrussBucklingResult)
        self.assertIsInstance(result.modes[0], TrussBucklingMode)
        self.assertIsInstance(result.prebuckling, TrussResult)
        self.assertEqual(result.dimension, 2)
        self.assertEqual(result.n_nodes, 3)
        self.assertEqual(result.n_members, 2)
        self.assertEqual(result.n_free_dofs, 2)
        self.assertEqual(result.n_requested_modes, 1)
        self.assertLessEqual(result.prebuckling.relative_residual, 1e-10)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-8)
        self.assertClose(result.modes[0].load_factor, expected, rel=1e-12)
        self.assertLessEqual(result.modes[0].relative_residual, 1e-10)
        self.assertEqual(
            max(abs(value)
                for row in result.modes[0].displacements for value in row),
            1.0)
        self.assertAlmostEqual(
            result.modes[0].displacements[2][1], 1.0, places=12)
        self.assertAlmostEqual(
            result.modes[0].displacements[2][0], 0.0, places=12)
        for row in result.modes[0].displacements[:2]:
            self.assertEqual(row, (0.0, 0.0))

    def test_second_mode_and_json(self):
        a, h = 2.0, 1.0
        length = math.hypot(a, h)
        expected_y = 2.0 * E * A * h**3 / (F * a * a * length)
        expected_x = 2.0 * E * A * a * a / (F * length * h)
        nodes, members, fixed, load = von_mises_2d(a, h)
        result = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=2)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertClose(factors[0], expected_y, rel=1e-12)
        self.assertClose(factors[1], expected_x, rel=1e-12)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-8)

        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "dimension", "modes", "prebuckling", "n_nodes", "n_members",
            "n_free_dofs", "n_requested_modes", "max_relative_residual",
            "max_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "load_factor", "relative_residual",
            "displacements",
        })
        self.assertEqual(
            payload["prebuckling"], result.prebuckling.to_dict())
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)

    def test_tolerance_one_still_hardened(self):
        nodes, members, fixed, load = von_mises_2d()
        reference = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1,
            tol=1e-10)
        loose = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1, tol=1.0)
        self.assertClose(
            loose.modes[0].load_factor,
            reference.modes[0].load_factor, rel=1e-12)
        self.assertLessEqual(loose.max_relative_residual, 1e-10)

    def test_json_counters_and_nested_prebuckling_are_capped(self):
        nodes, members, fixed, load = von_mises_2d()
        base = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1)
        huge = 10**5000
        for field_name in (
                "n_nodes", "n_members", "n_free_dofs",
                "n_requested_modes"):
            with self.subTest(field=field_name):
                with self.assertRaises(ModelError) as caught:
                    dataclasses.replace(
                        base, **{field_name: huge}).to_dict()
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(ModelError) as caught:
            dataclasses.replace(
                base.modes[0], mode_index=huge).to_dict()
        self.assertLess(len(str(caught.exception)), 300)

        for bad_value in (10**9 + 1, huge):
            # Bypass TrussElementResult.__post_init__ to forge nested counts
            # as an attacker could with object.__setattr__.
            source = base.prebuckling.element_forces[0]
            bad_element = object.__new__(TrussElementResult)
            bad_element.__dict__.update(source.__dict__)
            object.__setattr__(bad_element, "element", bad_value)
            bad_pre = dataclasses.replace(
                base.prebuckling,
                element_forces=(bad_element,)
                + base.prebuckling.element_forces[1:])
            with self.assertRaises(ModelError):
                dataclasses.replace(base, prebuckling=bad_pre)
            mutated = dataclasses.replace(base)
            object.__setattr__(mutated, "prebuckling", bad_pre)
            with self.assertRaises(ModelError):
                mutated.to_dict()

    def test_inputs_are_not_modified(self):
        nodes, members, fixed, load = von_mises_2d()
        nodes_before = list(nodes)
        members_before = list(members)
        fixed_before = list(fixed)
        load_before = dict(load)
        solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1)
        self.assertEqual(nodes, nodes_before)
        self.assertEqual(members, members_before)
        self.assertEqual(fixed, fixed_before)
        self.assertEqual(load, load_before)


class TestTripod3D(BucklingCase):
    def test_degenerate_lateral_modes_and_analytic_values(self):
        radius, height = 1.0, 2.0
        length = math.hypot(radius, height)
        expected_lateral = (
            3.0 * E * A * radius**2 * height
            / (F * length * (length**2 + height**2)))
        expected_vertical = (
            3.0 * E * A * height**3 / (F * radius**2 * length))
        nodes, members, fixed, load = tripod_3d(radius, height)
        result = solve_truss_buckling_3d(
            nodes, members, fixed, nodal_forces=load, n_modes=3)
        self.assertIsInstance(result, TrussBucklingResult)
        self.assertIsInstance(result.prebuckling, TrussResult)
        self.assertEqual(result.dimension, 3)
        self.assertEqual(result.n_nodes, 4)
        self.assertEqual(result.n_members, 3)
        self.assertEqual(result.n_free_dofs, 3)
        self.assertEqual(result.n_requested_modes, 3)
        self.assertLessEqual(result.prebuckling.relative_residual, 1e-10)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-8)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertClose(factors[0], expected_lateral, rel=1e-12)
        self.assertClose(factors[1], expected_lateral, rel=1e-12)
        self.assertAlmostEqual(
            factors[0], factors[1],
            delta=1e-9 * expected_lateral)
        self.assertClose(factors[2], expected_vertical, rel=1e-12)
        for mode in result.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.assertEqual(
                max(abs(value)
                    for row in mode.displacements for value in row),
                1.0)
            self.assertEqual(mode.displacements[3][2] != 0.0, True)

    def test_rotation_and_load_scaling(self):
        nodes, members, fixed, load = tripod_3d()
        base = solve_truss_buckling_3d(
            nodes, members, fixed, nodal_forces=load, n_modes=2)
        rotation = orthogonal_matrix(0.3, -0.5, 0.8)
        rotated_nodes = [
            apply_rotation(rotation, point) for point in nodes]
        force = apply_rotation(rotation, (0.0, 0.0, -F))
        rotated_load = {
            (3, "x"): force[0], (3, "y"): force[1], (3, "z"): force[2]}
        rotated = solve_truss_buckling_3d(
            rotated_nodes, members, fixed, nodal_forces=rotated_load,
            n_modes=2)
        for left, right in zip(base.modes, rotated.modes):
            self.assertClose(left.load_factor, right.load_factor, rel=1e-9)
        self.assertLessEqual(rotated.prebuckling.relative_residual, 1e-10)

        scale = 3.5
        _, _, _, scaled_load = tripod_3d(
            force=-scale * F)
        scaled = solve_truss_buckling_3d(
            nodes, members, fixed, nodal_forces=scaled_load, n_modes=2)
        for left, right in zip(base.modes, scaled.modes):
            self.assertClose(
                left.load_factor / scale, right.load_factor, rel=1e-12)

    def test_translation_2p52_with_integer_nodes(self):
        nodes = [
            (0.0, 0.0, 0.0), (2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0), (0.0, 0.0, 2.0),
        ]
        members = [
            TrussMember(0, 3, E, A),
            TrussMember(1, 3, E, A),
            TrussMember(2, 3, E, A),
        ]
        fixed = [
            (node, axis)
            for node in range(3)
            for axis in range(3)
        ]
        load = {(3, 2): -F}
        base = solve_truss_buckling_3d(
            nodes, members, fixed, nodal_forces=load, n_modes=1)
        shift = float(2**52)
        shifted_nodes = [
            (x + shift, y + shift, z + shift) for x, y, z in nodes]
        shifted = solve_truss_buckling_3d(
            shifted_nodes, members, fixed, nodal_forces=load, n_modes=1)
        self.assertClose(
            shifted.modes[0].load_factor,
            base.modes[0].load_factor, rel=1e-12)
        self.assertEqual(
            shifted.modes[0].displacements,
            base.modes[0].displacements)


class TestInvariants2D(BucklingCase):
    def test_rotation_2d(self):
        nodes, members, fixed, load = von_mises_2d()
        base = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=2)
        angle = 0.7
        c, s = math.cos(angle), math.sin(angle)
        rotated_nodes = [
            (c * x - s * y, s * x + c * y) for x, y in nodes]
        force = (s * F, -c * F)
        rotated_load = {(2, "x"): force[0], (2, "y"): force[1]}
        rotated = solve_truss_buckling_2d(
            rotated_nodes, members, fixed, nodal_forces=rotated_load,
            n_modes=2)
        for left, right in zip(base.modes, rotated.modes):
            self.assertClose(left.load_factor, right.load_factor, rel=1e-11)
        self.assertLessEqual(rotated.max_relative_residual, 1e-10)

    def test_translation_2d_and_load_scaling(self):
        nodes, members, fixed, load = von_mises_2d()
        base = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=load, n_modes=1)
        shift = float(2**52)
        shifted_nodes = [(x + shift, y + shift) for x, y in nodes]
        shifted = solve_truss_buckling_2d(
            shifted_nodes, members, fixed, nodal_forces=load, n_modes=1)
        self.assertClose(
            shifted.modes[0].load_factor,
            base.modes[0].load_factor, rel=1e-12)
        self.assertEqual(
            shifted.modes[0].displacements,
            base.modes[0].displacements)
        scale = 4.0
        _, _, _, scaled_load = von_mises_2d(force=-scale * F)
        scaled = solve_truss_buckling_2d(
            nodes, members, fixed, nodal_forces=scaled_load, n_modes=1)
        self.assertClose(
            base.modes[0].load_factor / scale,
            scaled.modes[0].load_factor, rel=1e-12)


class TestRefusals(BucklingCase):
    def test_zero_load_and_pure_tension(self):
        nodes, members, fixed, _ = von_mises_2d()
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, fixed, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, fixed,
                nodal_forces={(2, "y"): 0.0}, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, fixed,
                nodal_forces={(2, "y"): F}, n_modes=1)

    def test_supports_and_mechanisms(self):
        nodes, members, fixed, load = von_mises_2d()
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, {(0, "x"): 1.0},
                nodal_forces=load, n_modes=1)
        all_fixed = [
            (node, axis)
            for node in range(3)
            for axis in ("x", "y")
        ]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            solve_truss_buckling_2d(
                nodes, members, all_fixed, nodal_forces=load, n_modes=1)

        for young in (1.0, 1e-170):
            with self.assertRaises(ModelError):
                solve_truss_buckling_2d(
                    [(0.0, 0.0), (44.0, 44.0), (88.0, 89.0)],
                    [TrussMember(0, 1, young, 1.0),
                     TrussMember(1, 2, young, 1.0)],
                    fixed_dofs=[(0, 0), (0, 1), (2, 1)],
                    nodal_forces={(2, 0): -1.0}, n_modes=1)
            with self.assertRaises(ModelError):
                solve_truss_buckling_2d(
                    [(0.0, 0.0), (44.0, 44.0), (88.0, 89.0)],
                    [TrussMember(0, 1, young, 1.0),
                     TrussMember(0, 1, young, 1.0),
                     TrussMember(1, 2, young, 1.0)],
                    fixed_dofs=[(0, 0), (0, 1), (2, 1)],
                    nodal_forces={(2, 0): -1.0}, n_modes=1)
            with self.assertRaises(ModelError):
                solve_truss_buckling_3d(
                    [(0.0, 0.0, 0.0), (44.0, 44.0, 0.0),
                     (88.0, 89.0, 0.0)],
                    [TrussMember(0, 1, young, 1.0),
                     TrussMember(0, 1, young, 1.0),
                     TrussMember(1, 2, young, 1.0)],
                    fixed_dofs=[
                        (0, 0), (0, 1), (0, 2),
                        (1, 2), (2, 1), (2, 2)],
                    nodal_forces={(2, 0): -1.0}, n_modes=1)

    def test_dense_dof_limit_2d_and_3d(self):
        count = DENSE_DOF_LIMIT // 2 + 3
        nodes = [(float(index), 0.0) for index in range(count)]
        members = [
            TrussMember(index, index + 1, 1e9, 1.0)
            for index in range(count - 1)
        ]
        self.assertGreater(2 * count - 2, DENSE_DOF_LIMIT)
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_buckling_2d(
                nodes, members, fixed_dofs=[(0, "x"), (0, "y")],
                nodal_forces={(count - 1, "x"): -1.0}, n_modes=1)
        nodes3 = [(float(index), 0.0, 0.0) for index in range(count)]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_truss_buckling_3d(
                nodes3, members,
                fixed_dofs=[(0, "x"), (0, "y"), (0, "z")],
                nodal_forces={(count - 1, "x"): -1.0}, n_modes=1)

    def test_invalid_arguments_and_huge_values(self):
        nodes, members, fixed, load = von_mises_2d()
        huge = 10**5000
        for index, value in enumerate(
                (True, 0, -1, 1.5, "2", huge, math.nan, math.inf)):
            with self.subTest(n_modes=index):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_buckling_2d(
                        nodes, members, fixed, nodal_forces=load,
                        n_modes=value)
                self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, fixed, nodal_forces=load, n_modes=3)
        for index, value in enumerate(
                (True, 0.0, -1.0, 2.0, math.nan, math.inf, huge, "1")):
            with self.subTest(tol=index):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_buckling_2d(
                        nodes, members, fixed, nodal_forces=load,
                        n_modes=1, tol=value)
                self.assertLess(len(str(caught.exception)), 300)
        for index, value in enumerate(
                (True, 0, -1, huge, math.inf, "60")):
            with self.subTest(max_sweeps=index):
                with self.assertRaises(ModelError) as caught:
                    solve_truss_buckling_2d(
                        nodes, members, fixed, nodal_forces=load,
                        n_modes=1, max_sweeps=value)
                self.assertLess(len(str(caught.exception)), 300)
        for force in (math.nan, math.inf, -math.inf, huge, -huge, "1"):
            with self.assertRaises(ModelError):
                solve_truss_buckling_2d(
                    nodes, members, fixed,
                    nodal_forces={(2, "y"): force}, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                [(0.0, math.nan), (1.0, 0.0), (0.0, 1.0)],
                members, fixed, nodal_forces=load, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, [], fixed, nodal_forces=load, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, [object()], fixed, nodal_forces=load, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, [(0, "z")],
                nodal_forces=load, n_modes=1)
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                nodes, members, [(0, 0)], nodal_forces=load, n_modes=1)

    def test_subnormal_length_and_stiffness(self):
        direction = 5e-324
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                [(0.0, 0.0), (direction, direction)],
                [TrussMember(0, 1, 1e-300, 1.0)],
                [(0, 0), (0, 1), (1, 1)],
                nodal_forces={(1, 0): -1e-300}, n_modes=1)
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_3d(
                [(0.0, 0.0, 0.0), (direction, direction, 0.0)],
                [TrussMember(0, 1, 1e-300, 1.0)],
                [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)],
                nodal_forces={(1, 0): -1e-300}, n_modes=1)

        # Subnormal axial stiffness EA / L.
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussMember(0, 1, 1e-200, 1e-200)],
                [(0, 0), (0, 1), (1, 1)],
                nodal_forces={(1, 0): -1.0}, n_modes=1)
        # Overflowing axial stiffness.
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                [(0.0, 0.0), (1.0, 0.0)],
                [TrussMember(0, 1, 1.5e308, 10.0)],
                [(0, 0), (0, 1), (1, 1)],
                nodal_forces={(1, 0): -1.0}, n_modes=1)
        # Subnormal projected stiffness k_e * u_x^2.
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                [(0.0, 0.0), (1.1e-10, 1.0)],
                [TrussMember(0, 1, 1.0, 3e-302)],
                [(0, 0), (0, 1), (1, 1)],
                nodal_forces={(1, 0): -1.0}, n_modes=1, tol=1.0)

    def test_subnormal_geometric_and_extreme_dynamic_range(self):
        # Subnormal N / L coefficient.
        nodes, members, fixed, _ = von_mises_2d()
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                nodes, members, fixed,
                nodal_forces={(2, "y"): -1e-305}, n_modes=1,
                tol=1.0)
        # Subnormal projected geometric stiffness N/L * (I - u u^T).
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                [(0.0, 0.0), (1.0, 1e-10)],
                [TrussMember(0, 1, 1.0, 1.0)],
                [(0, 0), (0, 1), (1, 1)],
                nodal_forces={(1, 0): -4e-302}, n_modes=1, tol=1.0)

        # Extreme dynamic range in K (1e200 vs 1e-200).
        two_nodes = [
            (0.0, 0.0), (2.0, 0.0), (1.0, 1.0),
            (10.0, 0.0), (12.0, 0.0), (11.0, 1.0),
        ]
        two_fixed = [
            (node, axis)
            for node in (0, 1, 3, 4)
            for axis in range(2)
        ]
        extreme_members = [
            TrussMember(0, 2, 1e200, 1.0),
            TrussMember(1, 2, 1e200, 1.0),
            TrussMember(3, 5, 1e-200, 1.0),
            TrussMember(4, 5, 1e-200, 1.0),
        ]
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                two_nodes, extreme_members, two_fixed,
                nodal_forces={(2, "y"): -1.0, (5, "y"): -1.0},
                n_modes=1, tol=1.0)

        # Extreme dynamic range in K_g (1e200 vs 1e-200).
        extreme_kg_members = [
            TrussMember(0, 2, 1.0, 1.0),
            TrussMember(1, 2, 1.0, 1.0),
            TrussMember(3, 5, 1.0, 1.0),
            TrussMember(4, 5, 1.0, 1.0),
        ]
        with self.assertRaises(SolveFailed):
            solve_truss_buckling_2d(
                two_nodes, extreme_kg_members, two_fixed,
                nodal_forces={(2, "y"): -1e200, (5, "y"): -1e-200},
                n_modes=1, tol=1.0)

    def test_mode_and_result_dataclass_validation(self):
        valid_rows = ((0.0, 0.0), (0.0, 1.0))
        for load_factor in (0.0, -1.0, math.nan, math.inf, 10**5000):
            with self.assertRaises(ModelError) as caught:
                TrussBucklingMode(1, load_factor, 0.0, valid_rows)
            self.assertLess(len(str(caught.exception)), 300)
        with self.assertRaises(ModelError):
            TrussBucklingMode(1, 1.0, -1.0, valid_rows)
        with self.assertRaises(ModelError):
            TrussBucklingMode(0, 1.0, 0.0, valid_rows)
        with self.assertRaises(ModelError):
            TrussBucklingMode(10**9 + 1, 1.0, 0.0, valid_rows)
        for rows in (
                (),
                ((0.0,),),
                ((0.0, 0.0, 0.0, 0.0),),
                ((0.0, 0.0), (0.0, 0.0, 0.0))):
            with self.subTest(rows=rows):
                with self.assertRaises(ModelError):
                    TrussBucklingMode(1, 1.0, 0.0, rows)
        self.assertEqual(
            _scaled_relative_residual([1.0], math.nan, [1.0]), math.inf)
        self.assertEqual(
            _scaled_relative_residual([1e-310], 1.0, [-1e-310]), 0.0)

    def test_module_exports(self):
        for name in (
                "TrussBucklingMode", "TrussBucklingResult",
                "solve_truss_buckling_2d", "solve_truss_buckling_3d"):
            self.assertTrue(hasattr(catory, name), name)

    def test_astra_regressions_offdiag_underflow_order_and_decimal_support(self):
        from decimal import Decimal

        # 1. Off-diagonal underflow in K_scaled and Kg_scaled -> SolveFailed.
        nodes = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 0.0)]
        fixed = [(i, j) for i in range(3) for j in range(2)]
        base = [TrussMember(0, 3, 1e200, 1.0), TrussMember(1, 3, 1e200, 1.0)]
        for member, fy in (
            (TrussMember(2, 3, 1e-200, 1.0), 1e200),
            (TrussMember(2, 3, 1.0, 1.0, thermal_strain=1e-150), -1e200),
        ):
            with self.assertRaises(SolveFailed):
                solve_truss_buckling_2d(
                    nodes, base + [member], fixed,
                    nodal_forces={(3, 0): 1e200, (3, 1): fy},
                    n_modes=1, tol=1.0)

        # 2. Strict non-decreasing spectral order after refinement under 3D
        #    rotation with degenerate modes and tol=1.
        n, m, f, _ = tripod_3d()
        rot = orthogonal_matrix(0.27, -0.5, 0.8)
        r = solve_truss_buckling_3d(
            [apply_rotation(rot, p) for p in n], m, f,
            nodal_forces={(3, j): v for j, v in
                          enumerate(apply_rotation(rot, (0.0, 0.0, -F)))},
            tol=1.0, n_modes=3)
        factors = [mode.load_factor for mode in r.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertEqual([mode.mode_index for mode in r.modes], [1, 2, 3])

        # 3. Non-zero Decimal("1e-500") support must raise ModelError.
        n2, m2, f2, l2 = von_mises_2d()
        with self.assertRaises(ModelError):
            solve_truss_buckling_2d(
                n2, m2, dict.fromkeys(f2, Decimal("1e-500")),
                nodal_forces=l2, n_modes=1)


if __name__ == "__main__":
    unittest.main()
