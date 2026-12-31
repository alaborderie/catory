"""3D Euler-Bernoulli frame buckling: Euler columns, invariants, JSON, refusals."""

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
from catory.frame3d import FrameMember3D, FrameResult3D  # noqa: E402
from catory.frame_buckling3d import (DENSE_DOF_LIMIT,  # noqa: E402
                                     FrameBucklingMode3D,
                                     FrameBucklingResult3D,
                                     _jacobi_eigen, _mode_residual,
                                     solve_frame_buckling_3d)

E = 210e9
SHEAR = 80e9
A = 0.01
IY = 2.0e-5
IZ = 3.0e-5
J_TORSION = 5.0e-5
L = 2.0


def column_nodes(n=8, length=L):
    return [(length * index / n, 0.0, 0.0) for index in range(n + 1)]


def column_members(n=8, **overrides):
    values = dict(
        young_Pa=E, shear_Pa=SHEAR, area_m2=A,
        iy_m4=IY, iz_m4=IZ, j_torsion_m4=J_TORSION,
    )
    values.update(overrides)
    return [
        FrameMember3D(index, index + 1, **values)
        for index in range(n)
    ]


def clamp_nodes(*nodes):
    return [(node, axis) for node in nodes for axis in range(6)]


def apply_rotation(matrix, vector):
    return tuple(
        math.fsum(matrix[i][j] * vector[j] for j in range(3))
        for i in range(3)
    )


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


class BucklingCase3D(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-12):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")


class TestEulerColumns3D(BucklingCase3D):
    def solve(self, fixed, n_modes=2, force=-1.0):
        return solve_frame_buckling_3d(
            column_nodes(), column_members(),
            fixed_dofs=fixed,
            nodal_forces={(8, "x"): force},
            n_modes=n_modes)

    def check_normalisation(self, mode):
        self.assertEqual(
            max(abs(value) for row in mode.displacements for value in row),
            1.0)
        self.assertTrue(any(
            abs(value) == 1.0 for row in mode.displacements for value in row))

    def check_column(self, fixed, exact_weak, exact_strong, tolerance):
        result = self.solve(fixed, n_modes=2)
        self.assertIsInstance(result, FrameBucklingResult3D)
        self.assertIsInstance(result.prebuckling, FrameResult3D)
        self.assertEqual(result.n_nodes, 9)
        self.assertEqual(result.n_members, 8)
        self.assertEqual(result.n_requested_modes, 2)
        self.assertLessEqual(result.prebuckling.relative_residual, 1e-10)
        self.assertLessEqual(result.max_relative_residual, 1e-10)
        self.assertLessEqual(result.max_orthogonality_error, 1e-9)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        for mode in result.modes:
            self.assertLessEqual(mode.relative_residual, 1e-10)
            self.check_normalisation(mode)
        self.assertLessEqual(
            abs(factors[0] - exact_weak) / exact_weak, tolerance)
        self.assertLessEqual(
            abs(factors[1] - exact_strong) / exact_strong, tolerance)
        return result

    def test_cantilever_weak_then_strong_plane(self):
        result = self.check_column(
            clamp_nodes(0),
            math.pi ** 2 * E * IY / (4.0 * L ** 2),
            math.pi ** 2 * E * IZ / (4.0 * L ** 2), 1e-3)
        weak, strong = result.modes
        # Weak plane is local x-z (iy_m4): w dominates, ry = -dw/dx, so a
        # positive increasing w has ry of the opposite sign.
        tip_weak = weak.displacements[8]
        self.assertGreater(abs(tip_weak[2]), 10.0 * abs(tip_weak[1]))
        self.assertLess(abs(tip_weak[1]), 1e-6)
        self.assertLess(abs(tip_weak[5]), 1e-6)
        self.assertNotEqual(tip_weak[4], 0.0)
        # w increases toward the free tip and dw/dx = -ry.
        self.assertLess(tip_weak[2] * tip_weak[4], 0.0)
        # Strong plane is local x-y (iz_m4): v dominates, rz = +dv/dx.
        tip_strong = strong.displacements[8]
        self.assertGreater(abs(tip_strong[1]), 10.0 * abs(tip_strong[2]))
        self.assertLess(abs(tip_strong[2]), 1e-6)
        self.assertLess(abs(tip_strong[4]), 1e-6)
        self.assertNotEqual(tip_strong[5], 0.0)
        self.assertGreater(tip_strong[1] * tip_strong[5], 0.0)
        # Sign of the interpolation slope across all interior nodes proves
        # both bending-plane conventions: dw/dx = -ry and dv/dx = +rz.
        weak_coupling = 0.0
        strong_coupling = 0.0
        for index in range(1, 8):
            w_prev, w_next = (
                weak.displacements[index + offset][2]
                for offset in (-1, 1))
            ry = weak.displacements[index][4]
            weak_coupling += (w_next - w_prev) * ry
            v_prev, v_next = (
                strong.displacements[index + offset][1]
                for offset in (-1, 1))
            rz = strong.displacements[index][5]
            strong_coupling += (v_next - v_prev) * rz
            self.assertEqual(weak.displacements[index][1], 0.0)
            self.assertEqual(weak.displacements[index][5], 0.0)
            self.assertEqual(strong.displacements[index][2], 0.0)
            self.assertEqual(strong.displacements[index][4], 0.0)
        self.assertLess(weak_coupling, 0.0)
        self.assertGreater(strong_coupling, 0.0)

    def test_simply_supported_weak_then_strong_plane(self):
        fixed = [
            (0, "x"), (0, "y"), (0, "z"), (0, "rx"),
            (8, "y"), (8, "z"),
        ]
        result = self.check_column(
            fixed,
            math.pi ** 2 * E * IY / L ** 2,
            math.pi ** 2 * E * IZ / L ** 2, 1e-3)
        weak, strong = result.modes
        weak_coupling = 0.0
        strong_coupling = 0.0
        for index in range(1, 8):
            w_prev, w_next = (
                weak.displacements[index + offset][2]
                for offset in (-1, 1))
            ry = weak.displacements[index][4]
            weak_coupling += (w_next - w_prev) * ry
            v_prev, v_next = (
                strong.displacements[index + offset][1]
                for offset in (-1, 1))
            rz = strong.displacements[index][5]
            strong_coupling += (v_next - v_prev) * rz
            self.assertEqual(weak.displacements[index][1], 0.0)
            self.assertEqual(weak.displacements[index][5], 0.0)
            self.assertEqual(strong.displacements[index][2], 0.0)
            self.assertEqual(strong.displacements[index][4], 0.0)
        self.assertLess(weak_coupling, 0.0)
        self.assertGreater(strong_coupling, 0.0)

    def test_modes_sorted_and_k_orthogonal(self):
        result = self.solve(clamp_nodes(0), n_modes=4)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 for value in factors))
        self.assertEqual(
            [mode.mode_index for mode in result.modes], [1, 2, 3, 4])
        self.assertLessEqual(result.max_orthogonality_error, 1e-9)
        self.assertLessEqual(result.max_relative_residual, 1e-10)


class TestSelfWeightAndInvariance3D(BucklingCase3D):
    def test_self_weight_cantilever_orientation_invariance(self):
        n_el = 8
        nodes = [(index / n_el, 0.0, 0.0) for index in range(n_el + 1)]
        values = dict(
            young_Pa=1.0, shear_Pa=1.0, area_m2=1.0,
            iy_m4=1.0, iz_m4=1.0, j_torsion_m4=1.0)
        forward = [
            FrameMember3D(index, index + 1,
                          distributed_x_N_m=-1.0, **values)
            for index in range(n_el)
        ]
        reversed_members = [
            FrameMember3D(index + 1, index,
                          distributed_x_N_m=1.0, **values)
            for index in range(n_el)
        ]
        fixed = clamp_nodes(0)
        result_fwd = solve_frame_buckling_3d(
            nodes, forward, fixed, n_modes=1)
        result_rev = solve_frame_buckling_3d(
            nodes, reversed_members, fixed, n_modes=1)
        factor_fwd = result_fwd.modes[0].load_factor
        factor_rev = result_rev.modes[0].load_factor
        self.assertTrue(
            math.isclose(factor_fwd, factor_rev, rel_tol=1e-12))
        self.assertTrue(
            math.isclose(factor_fwd, 7.83734744, rel_tol=2e-3))
        self.assertLessEqual(result_fwd.modes[0].relative_residual, 1e-10)
        self.assertLessEqual(result_rev.modes[0].relative_residual, 1e-10)

    def test_rotation_invariance(self):
        nodes = column_nodes()
        members = column_members()
        fixed = clamp_nodes(0)
        base = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(8, "x"): -1.0}, n_modes=2)
        Q = orthogonal_matrix(0.3, -0.7, 1.1)
        rotated_nodes = tuple(apply_rotation(Q, point) for point in nodes)
        rotated_members = tuple(
            dataclasses.replace(
                item, ref_up=apply_rotation(Q, item.ref_up))
            for item in members
        )
        rotated_force = apply_rotation(Q, (-1.0, 0.0, 0.0))
        rotated_forces = {
            (8, axis): rotated_force[axis] for axis in range(3)
        }
        rotated = solve_frame_buckling_3d(
            rotated_nodes, rotated_members, fixed,
            nodal_forces=rotated_forces, n_modes=2)
        for first, second in zip(base.modes, rotated.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-8)
            self.assertLessEqual(second.relative_residual, 1e-10)
            self.assertLessEqual(rotated.prebuckling.relative_residual, 1e-10)

    def test_translation_invariance_at_2_pow_52(self):
        # Integer nodal coordinates remain exact when shifted by 2**52.
        nodes = [(float(index), 0.0, 0.0) for index in range(5)]
        members = column_members(4)
        fixed = clamp_nodes(0)
        base = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(4, "x"): -1.0}, n_modes=2)
        shift = float(2 ** 52)
        shifted_nodes = [
            (point[0] + shift, point[1] - shift, point[2] + shift)
            for point in nodes
        ]
        shifted = solve_frame_buckling_3d(
            shifted_nodes, members, fixed,
            nodal_forces={(4, "x"): -1.0}, n_modes=2)
        for first, second in zip(base.modes, shifted.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)
        self.assertLessEqual(shifted.prebuckling.relative_residual, 1e-10)

    def test_load_scaling_invariance(self):
        nodes = column_nodes()
        members = column_members()
        fixed = clamp_nodes(0)
        base = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(8, "x"): -1.0}, n_modes=2)
        doubled = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(8, "x"): -2.0}, n_modes=2)
        for first, second in zip(base.modes, doubled.modes):
            relative = abs(2.0 * second.load_factor - first.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)

        # Distributed axial loading scales the same way.
        n_el = 4
        pts = [(index / n_el, 0.0, 0.0) for index in range(n_el + 1)]
        values = dict(
            young_Pa=1.0, shear_Pa=1.0, area_m2=1.0,
            iy_m4=1.0, iz_m4=1.0, j_torsion_m4=1.0)
        loaded = [
            FrameMember3D(index, index + 1,
                          distributed_x_N_m=-1.0, **values)
            for index in range(n_el)
        ]
        twice = [
            FrameMember3D(index, index + 1,
                          distributed_x_N_m=-2.0, **values)
            for index in range(n_el)
        ]
        one = solve_frame_buckling_3d(
            pts, loaded, clamp_nodes(0), n_modes=1)
        two = solve_frame_buckling_3d(
            pts, twice, clamp_nodes(0), n_modes=1)
        self.assertLessEqual(
            abs(2.0 * two.modes[0].load_factor
                - one.modes[0].load_factor) / one.modes[0].load_factor,
            1e-10)

    def test_tol_one_preserves_exact_spectral_order(self):
        nodes = column_nodes()
        members = column_members()
        fixed = clamp_nodes(0)
        default = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(8, "x"): -1.0}, n_modes=3)
        coarse = solve_frame_buckling_3d(
            nodes, members, fixed,
            nodal_forces={(8, "x"): -1.0}, n_modes=3, tol=1.0)
        self.assertEqual(
            [mode.load_factor for mode in default.modes],
            [mode.load_factor for mode in coarse.modes])
        self.assertEqual(
            [mode.mode_index for mode in coarse.modes], [1, 2, 3])
        matrix = [[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 3.0]]
        eigenvalues_default, _ = _jacobi_eigen(matrix, 1e-12)
        eigenvalues_coarse, _ = _jacobi_eigen(matrix, 1.0)
        self.assertEqual(
            sorted(eigenvalues_default), sorted(eigenvalues_coarse))

    def test_scaled_residual_near_f64_max_and_small_values(self):
        value = _mode_residual(
            [1.0], 1.0, [[8.9e307]], [[-9.2e307]])
        self.assertAlmostEqual(value, 0.3 / 18.1, delta=1e-15)
        self.assertEqual(_mode_residual([1.0], 1.0, [[0.0]], [[0.0]]), 0.0)
        self.assertTrue(_mode_residual(
            [1.0], 2.0, [[1.0]], [[1e308]]) is math.inf)


class TestContractAndRefusals3D(BucklingCase3D):
    def setUp(self):
        self.nodes = column_nodes()
        self.members = column_members()
        self.fixed = clamp_nodes(0)

    def solve(self, nodes=None, members=None, fixed=None, **kwargs):
        arguments = dict(
            fixed_dofs=self.fixed if fixed is None else fixed,
            nodal_forces={(8, "x"): -1.0},
            n_modes=1)
        arguments.update(kwargs)
        return solve_frame_buckling_3d(
            self.nodes if nodes is None else nodes,
            self.members if members is None else members,
            **arguments)

    def test_frozen_dataclasses_and_strict_json(self):
        result = self.solve(n_modes=2)
        mode = result.modes[0]
        self.assertIsInstance(result, FrameBucklingResult3D)
        self.assertIsInstance(mode, FrameBucklingMode3D)
        self.assertIsInstance(result.prebuckling, FrameResult3D)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mode.load_factor = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.n_free_dofs = 0
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "modes", "prebuckling", "n_nodes", "n_members",
            "n_free_dofs", "n_requested_modes",
            "max_relative_residual", "max_orthogonality_error",
        })
        self.assertEqual(payload["prebuckling"],
                         result.prebuckling.to_dict())
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "load_factor", "relative_residual",
            "displacements",
        })
        self.assertEqual(
            len(payload["modes"][0]["displacements"]), result.n_nodes)
        self.assertTrue(all(
            len(row) == 6
            for row in payload["modes"][0]["displacements"]))
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        good_row = ((0.0,) * 6,)
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(1, math.nan, 0.0, good_row)
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(1, 1.0, math.nan, good_row)
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(1, 1.0, -1.0, good_row)
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(
                1, 1.0, 0.0, ((math.inf,) + (0.0,) * 5,))
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(1, 1.0, 0.0, ((0.0, 0.0, 0.0),))
        with self.assertRaises(ModelError):
            FrameBucklingMode3D(True, 1.0, 0.0, good_row)
        with self.assertRaises(ModelError):
            FrameBucklingResult3D(
                (), result.prebuckling, 1, 1, 1, 1, math.inf, 0.0)
        with self.assertRaises(ModelError):
            FrameBucklingResult3D(
                (), result.prebuckling, 1, 1, 1, 1, 0.0, -1.0)
        with self.assertRaises(ModelError):
            FrameBucklingResult3D(
                (), "not a frame result", 1, 1, 1, 1, 0.0, 0.0)

    def test_giant_counters_are_refused_with_short_messages(self):
        result = self.solve()
        huge = 10 ** 5000
        for field in ("n_nodes", "n_members", "n_free_dofs",
                      "n_requested_modes"):
            for value in (10 ** 9 + 1, huge, -1, True, 1.0):
                with self.subTest(field=field, value=type(value).__name__):
                    with self.assertRaises(ModelError) as caught:
                        dataclasses.replace(result, **{field: value})
                    self.assertLess(len(str(caught.exception)), 200)
        with self.assertRaises(ModelError) as caught:
            FrameBucklingMode3D(10 ** 9 + 1, 1.0, 0.0, ((0.0,) * 6,))
        self.assertLess(len(str(caught.exception)), 200)
        with self.assertRaises(ModelError) as caught:
            FrameBucklingMode3D(huge, 1.0, 0.0, ((0.0,) * 6,))
        self.assertLess(len(str(caught.exception)), 200)
        # Counter corruption through object.__setattr__ is caught by to_dict.
        corrupt = self.solve()
        object.__setattr__(corrupt, "n_nodes", 10 ** 9 + 1)
        with self.assertRaises(ModelError):
            corrupt.to_dict()

    def test_absence_of_load_is_refused(self):
        for kwargs in (
            {"nodal_forces": None},
            {"nodal_forces": {}},
            {"nodal_forces": {(8, "x"): 0.0}},
            {"nodal_forces": {(0, "x"): -1.0}},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ModelError, "load"):
                    self.solve(**kwargs)

    def test_pure_tension_has_no_positive_mode(self):
        with self.assertRaisesRegex(ModelError, "no positive buckling mode"):
            self.solve(nodal_forces={(8, "x"): 1.0})

    def test_invalid_supports_are_refused(self):
        bad_fixed = (
            {(0, "x"): 1e-9},
            {(0, "x"): True},
            {(0, "x"): math.nan},
            {(0, "x"): math.inf},
            "xyz",
            [(0, "x", 0)],
            [(0, "rq")],
            [(0, 6)],
            [(True, "x")],
            [(10 ** 5000, "x")],
            [(0, 10 ** 5000)],
        )
        for position, fixed in enumerate(bad_fixed):
            with self.subTest(case=position):
                with self.assertRaises(ModelError):
                    self.solve(fixed=fixed)

    def test_invalid_forces_and_huge_values(self):
        huge = 10 ** 5000
        bad_forces = (
            "bad",
            [(0, "x", -1.0)],
            {(0, "rq"): -1.0},
            {(0, 6): -1.0},
            {(True, "x"): -1.0},
            {(2, "x"): math.nan},
            {(2, "x"): math.inf},
            {(2, "x"): huge},
            {(2, "x"): -huge},
            {(2, "x"): True},
            {(2, "x"): 1e308, (2, 0): 1e308},
        )
        for position, forces in enumerate(bad_forces):
            with self.subTest(case=position):
                with self.assertRaises(ModelError) as context:
                    self.solve(nodal_forces=forces)
                self.assertLess(len(str(context.exception)), 200)
        for position, value in enumerate((True, math.nan, math.inf, huge)):
            with self.subTest(fixed_value=position):
                with self.assertRaises(ModelError) as context:
                    self.solve(fixed={(0, "x"): value})
                self.assertLess(len(str(context.exception)), 200)
        for position, value in enumerate(
                (True, 0.0, -1.0, 1.5, math.nan, math.inf, huge)):
            with self.subTest(tol=position):
                with self.assertRaises(ModelError) as context:
                    self.solve(tol=value)
                self.assertLess(len(str(context.exception)), 200)
        for position, value in enumerate(
                (True, 0, -1, 2.0, "2", huge)):
            with self.subTest(n_modes=position):
                with self.assertRaises(ModelError) as context:
                    self.solve(n_modes=value)
                self.assertLess(len(str(context.exception)), 200)
        for position, value in enumerate(
                (True, 0, -1, 1.5, "60", huge)):
            with self.subTest(max_sweeps=position):
                with self.assertRaises(ModelError) as context:
                    self.solve(max_sweeps=value)
                self.assertLess(len(str(context.exception)), 200)
        with self.assertRaises(ModelError) as context:
            self.solve(nodes=[(huge, 0.0, 0.0), (L, 0.0, 0.0)])
        self.assertLess(len(str(context.exception)), 200)

    def test_mechanisms_and_all_fixed_are_refused(self):
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[])
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[(0, "x"), (0, "y"), (0, "z")])
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[(0, "rx")])
        all_fixed = [
            (node, axis)
            for node in range(len(self.nodes))
            for axis in range(6)
        ]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            self.solve(fixed=all_fixed)

    def test_dense_dof_limit(self):
        count = DENSE_DOF_LIMIT // 6 + 10
        nodes = [(float(index), 0.0, 0.0) for index in range(count)]
        members = [
            FrameMember3D(index, index + 1, 1e9, 1.0, 1.0,
                          1.0, 1.0, 1.0)
            for index in range(count - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_buckling_3d(
                nodes, members, fixed_dofs=self.fixed,
                nodal_forces={(count - 1, "x"): -1.0}, n_modes=1)

    def test_astra_regressions_subnormal_K_and_Kg(self):
        # 1a. Subnormal K must raise SolveFailed rather than inverting modes.
        u = math.ulp(0.0)
        nodes = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (1.0, 1.0, 0.0),
        ]
        fixed = {
            (node, axis): 0.0
            for node in range(4) for axis in range(6)
            if not ((node in (1, 3)) and axis == 0)
        }
        members = [
            FrameMember3D(0, 1, 20 * u, 1.0, 1.0, 1.0, 1.0, 1.0),
            FrameMember3D(2, 3, 20 * u, 1.0, 1.0, 1.0, 1.001, 1.0),
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_3d(
                nodes, members, fixed_dofs=fixed,
                nodal_forces={(1, 0): -1e-300, (3, 0): -1.0005e-300},
                n_modes=2, tol=1.0)

        # 1b. Subnormal K_g must raise SolveFailed instead of merging modes.
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [FrameMember3D(0, 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                               distributed_x_N_m=-1e-305)],
                fixed_dofs=clamp_nodes(0), n_modes=1)

        # 1c. Overflowing stiffness is refused as SolveFailed.
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_3d(
                [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                [FrameMember3D(0, 1, 1.5e308, 1.0, 1.0, 1.0, 1.0, 1.0)],
                fixed_dofs=clamp_nodes(0),
                nodal_forces={(1, 0): -1.0}, n_modes=1)

    def test_prebuckling_reference_and_metadata(self):
        result = self.solve(n_modes=2)
        self.assertEqual(result.n_nodes, len(self.nodes))
        self.assertEqual(result.n_members, len(self.members))
        self.assertEqual(result.n_free_dofs, 6 * (len(self.nodes) - 1))
        self.assertEqual(result.n_requested_modes, 2)
        self.assertEqual(result.prebuckling.n_nodes, len(self.nodes))
        self.assertEqual(result.prebuckling.n_elements, len(self.members))
        self.assertEqual(result.prebuckling.n_free_dofs,
                         result.n_free_dofs)
        self.assertAlmostEqual(
            result.max_relative_residual,
            max(mode.relative_residual for mode in result.modes),
            delta=0.0)
        self.assertLessEqual(
            result.prebuckling.relative_residual, 1e-10)

    def test_astra_regressions_small_qx_kg_underflow_and_nested_counters(self):
        # 1. Small distributed load (-1e-14 / +1e-14 reversed) must preserve
        #    exact load-scaling and member-orientation invariance.
        n_elem = 8
        pts = [(i / n_elem, 0.0, 0.0) for i in range(n_elem + 1)]
        m_dir = [
            FrameMember3D(i, i + 1, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0,
                          distributed_x_N_m=-1e-14)
            for i in range(n_elem)
        ]
        m_rev = [
            FrameMember3D(i + 1, i, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0,
                          distributed_x_N_m=+1e-14)
            for i in range(n_elem)
        ]
        r_dir = solve_frame_buckling_3d(
            pts, m_dir, fixed_dofs=clamp_nodes(0), n_modes=1, tol=1.0)
        r_rev = solve_frame_buckling_3d(
            pts, m_rev, fixed_dofs=clamp_nodes(0), n_modes=1, tol=1.0)
        self.assertAlmostEqual(
            r_dir.modes[0].load_factor * 1e-14, 7.83745149, places=6)
        self.assertAlmostEqual(
            r_rev.modes[0].load_factor * 1e-14,
            r_dir.modes[0].load_factor * 1e-14,
            places=10,
        )

        # 2. Extreme dynamic range in Kg (1e200 vs 1e-200) must raise
        #    SolveFailed instead of silently dropping the second block.
        two_nodes = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
            (0.0, 5.0, 0.0), (1.0, 5.0, 0.0),
        ]
        two_members = [
            FrameMember3D(0, 1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            FrameMember3D(2, 3, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_3d(
                two_nodes,
                two_members,
                fixed_dofs=clamp_nodes(0, 2),
                nodal_forces={(1, 0): -1e200, (3, 0): -1e-200},
                n_modes=1,
            )

        # 3. Nested huge integer in prebuckling.element_forces[0].element
        #    must raise ModelError both on construction and in to_dict().
        base = self.solve(n_modes=1)
        for bad_val in (10**9 + 1, 10**5000):
            bad_ef = dataclasses.replace(
                base.prebuckling.element_forces[0], element=bad_val)
            bad_pre = dataclasses.replace(
                base.prebuckling,
                element_forces=(bad_ef,) + base.prebuckling.element_forces[1:])
            with self.assertRaises(catory.ModelError):
                dataclasses.replace(base, prebuckling=bad_pre)
            mutated = dataclasses.replace(base)
            object.__setattr__(mutated, "prebuckling", bad_pre)
            with self.assertRaises(catory.ModelError):
                mutated.to_dict()


if __name__ == "__main__":
    unittest.main()
