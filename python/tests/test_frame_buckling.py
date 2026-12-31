"""2D Euler-Bernoulli frame buckling: Euler columns, frames, JSON and refusals."""

import dataclasses
import json
import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory.errors import ModelError  # noqa: E402
from catory.frame2d import FrameMember2D  # noqa: E402
from catory.frame_buckling import (DENSE_DOF_LIMIT,  # noqa: E402
                                   FrameBucklingMode2D,
                                   FrameBucklingResult2D,
                                   _jacobi_eigen, _mode_residual,
                                   solve_frame_buckling_2d)

E = 210e9
A = 0.01
I = 1e-4
L = 2.0


def column_nodes(n=8, length=L):
    return [(length * index / n, 0.0) for index in range(n + 1)]


def column_members(n=8, **kwargs):
    return [
        FrameMember2D(index, index + 1, E, A, I, **kwargs)
        for index in range(n)
    ]


def u_portal(height=4.0, width=4.0):
    """Inverted U portal with clamped bases and 4 elements per member."""
    nodes = []

    def add(x, y):
        nodes.append((x, y))
        return len(nodes) - 1

    base_left = add(0.0, 0.0)
    left = [base_left]
    for step in range(1, 5):
        left.append(add(0.0, height * step / 4.0))
    base_right = add(width, 0.0)
    right = [base_right]
    for step in range(1, 5):
        right.append(add(width, height * step / 4.0))
    beam = [left[-1]]
    for step in range(1, 4):
        beam.append(add(width * step / 4.0, height))
    beam.append(right[-1])
    members = [
        FrameMember2D(a, b, E, A, I)
        for chain in (left, right, beam)
        for a, b in zip(chain, chain[1:])
    ]
    fixed = [
        (base_left, "x"), (base_left, "y"), (base_left, "rz"),
        (base_right, "x"), (base_right, "y"), (base_right, "rz"),
    ]
    top_left = left[-1]
    top_right = right[-1]
    return nodes, members, fixed, top_left, top_right


class BucklingCase(unittest.TestCase):
    def assertClose(self, actual, expected, rel=1e-12, abs_tol=1e-12):
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol),
            f"{actual!r} != {expected!r} (rel={rel}, abs={abs_tol})")


class TestEulerColumns(BucklingCase):
    def solve(self, fixed, n_modes=2, force=-1.0):
        return solve_frame_buckling_2d(
            column_nodes(), column_members(),
            fixed_dofs=fixed,
            nodal_forces={(8, "x"): force},
            n_modes=n_modes)

    def check_column(self, fixed, exact, tolerance):
        result = self.solve(fixed, n_modes=2)
        self.assertEqual(result.n_nodes, 9)
        self.assertEqual(result.n_elements, 8)
        self.assertLessEqual(result.static_relative_residual, 1e-10)
        self.assertLessEqual(result.max_k_orthogonality_error, 1e-9)
        mode = result.modes[0]
        self.assertEqual(mode.mode_index, 1)
        self.assertLessEqual(mode.relative_residual, 1e-10)
        self.assertEqual(
            max(max(abs(ux), abs(uy))
                for ux, uy, _ in mode.displacements),
            1.0)
        self.assertTrue(any(
            abs(value) == 1.0 for row in mode.displacements for value in row))
        self.assertLessEqual(
            abs(mode.load_factor - exact) / exact, tolerance)
        return result

    def test_simply_supported(self):
        self.check_column(
            [(0, "x"), (0, "y"), (8, "y")],
            math.pi ** 2 * E * I / L ** 2, 1e-3)

    def test_cantilever(self):
        self.check_column(
            [(0, "x"), (0, "y"), (0, "rz")],
            math.pi ** 2 * E * I / (4.0 * L ** 2), 1e-3)

    def test_clamped_pinned(self):
        self.check_column(
            [(0, "x"), (0, "y"), (0, "rz"), (8, "y")],
            math.pi ** 2 * E * I / (0.6991556596 * L) ** 2, 2e-3)

    def test_clamped_clamped(self):
        self.check_column(
            [(0, "x"), (0, "y"), (0, "rz"), (8, "y"), (8, "rz")],
            4.0 * math.pi ** 2 * E * I / L ** 2, 2e-3)

    def test_modes_are_sorted_and_k_orthogonal(self):
        result = self.solve([(0, "x"), (0, "y"), (0, "rz")], n_modes=4)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        self.assertTrue(all(value > 0.0 for value in factors))
        self.assertEqual(
            [mode.mode_index for mode in result.modes], [1, 2, 3, 4])
        self.assertLessEqual(result.max_k_orthogonality_error, 1e-9)


class TestFrameBuckling(BucklingCase):
    def solve_portal(self, forces=None, n_modes=2, **kwargs):
        nodes, members, fixed, top_left, top_right = u_portal()
        if forces is None:
            forces = {(top_left, "y"): -5e4, (top_right, "y"): -5e4}
        return solve_frame_buckling_2d(
            nodes, members, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=n_modes, **kwargs), \
            (nodes, members, fixed, top_left, top_right)

    def test_portal_sway_mode(self):
        result, (_, _, _, top_left, top_right) = self.solve_portal(n_modes=3)
        self.assertLessEqual(result.static_relative_residual, 1e-10)
        self.assertLessEqual(result.max_k_orthogonality_error, 1e-9)
        factors = [mode.load_factor for mode in result.modes]
        self.assertEqual(factors, sorted(factors))
        mode = result.modes[0]
        self.assertLessEqual(mode.relative_residual, 1e-10)
        left = mode.displacements[top_left]
        right = mode.displacements[top_right]
        # Sway: both top joints move laterally in the same direction, with
        # the lateral component dominating the vertical one.
        self.assertGreater(abs(left[0]), 0.5)
        self.assertGreater(abs(right[0]), 0.5)
        self.assertGreater(left[0] * right[0], 0.0)
        self.assertGreater(abs(left[0]), 10.0 * abs(left[1]))

    def test_rotation_invariance(self):
        base, (nodes, members, fixed, top_left, top_right) = self.solve_portal(
            n_modes=2)
        angle = 0.4
        c = math.cos(angle)
        s = math.sin(angle)
        rotated_nodes = [
            (c * x - s * y, s * x + c * y) for x, y in nodes
        ]
        forces = {(top_left, "y"): -5e4, (top_right, "y"): -5e4}
        rotated_forces = {}
        for (node, axis), value in forces.items():
            fx = value if axis == "x" else 0.0
            fy = value if axis == "y" else 0.0
            rotated_forces[(node, "x")] = c * fx - s * fy
            rotated_forces[(node, "y")] = s * fx + c * fy
        rotated = solve_frame_buckling_2d(
            rotated_nodes, members, fixed_dofs=fixed,
            nodal_forces=rotated_forces, n_modes=2)
        for first, second in zip(base.modes, rotated.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-8)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_translation_invariance_at_2_pow_52(self):
        nodes, members, fixed, top_left, top_right = u_portal()
        forces = {(top_left, "y"): -5e4, (top_right, "y"): -5e4}
        base = solve_frame_buckling_2d(
            nodes, members, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
        shift = float(2 ** 52)
        shifted_nodes = [(x + shift, y + shift) for x, y in nodes]
        shifted = solve_frame_buckling_2d(
            shifted_nodes, members, fixed_dofs=fixed,
            nodal_forces=forces, n_modes=2)
        for first, second in zip(base.modes, shifted.modes):
            relative = abs(first.load_factor - second.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)
            self.assertLessEqual(second.relative_residual, 1e-10)

    def test_load_scaling_invariance(self):
        base, (nodes, members, fixed, top_left, top_right) = self.solve_portal(
            n_modes=2)
        doubled_forces = {
            (top_left, "y"): -1e5, (top_right, "y"): -1e5}
        doubled = solve_frame_buckling_2d(
            nodes, members, fixed_dofs=fixed,
            nodal_forces=doubled_forces, n_modes=2)
        for first, second in zip(base.modes, doubled.modes):
            relative = abs(2.0 * second.load_factor - first.load_factor)
            relative /= first.load_factor
            self.assertLess(relative, 1e-10)

    def test_distributed_loads_drive_buckling(self):
        nodes, members, fixed, top_left, top_right = u_portal()
        loaded = []
        for member in members:
            if abs(nodes[member.node_i][1]
                   - nodes[member.node_j][1]) < 1e-12:
                loaded.append(FrameMember2D(
                    member.node_i, member.node_j, E, A, I,
                    distributed_n_N_m=-1e4))
            else:
                loaded.append(member)
        result = solve_frame_buckling_2d(
            nodes, loaded, fixed_dofs=fixed, n_modes=2)
        self.assertTrue(all(
            math.isfinite(mode.load_factor) and mode.load_factor > 0.0
            for mode in result.modes))
        self.assertLessEqual(result.max_k_orthogonality_error, 1e-9)
        self.assertLessEqual(result.static_relative_residual, 1e-10)
        self.assertLessEqual(
            result.modes[0].relative_residual, 1e-10)

        # Distributed axial compression on a cantilever column.
        axial_members = column_members(distributed_t_N_m=-100.0)
        axial = solve_frame_buckling_2d(
            column_nodes(), axial_members,
            fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
            n_modes=1)
        self.assertGreater(axial.modes[0].load_factor, 0.0)
        self.assertLessEqual(axial.modes[0].relative_residual, 1e-10)

    def test_tol_one_preserves_exact_spectral_order(self):
        default, _ = self.solve_portal(n_modes=3)
        coarse, _ = self.solve_portal(n_modes=3, tol=1.0)
        self.assertEqual(
            [mode.load_factor for mode in default.modes],
            [mode.load_factor for mode in coarse.modes])
        self.assertEqual(
            [mode.mode_index for mode in coarse.modes], [1, 2, 3])
        eigenvalues_default, _ = _jacobi_eigen(
            [[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 3.0]],
            1e-12)
        eigenvalues_coarse, _ = _jacobi_eigen(
            [[2.0, 0.5, 0.0], [0.5, 1.0, 0.25], [0.0, 0.25, 3.0]],
            1.0)
        self.assertEqual(
            sorted(eigenvalues_default), sorted(eigenvalues_coarse))


class TestContractAndRefusals(BucklingCase):
    def setUp(self):
        self.nodes = column_nodes()
        self.members = column_members()
        self.fixed = [(0, "x"), (0, "y"), (0, "rz")]

    def solve(self, nodes=None, members=None, fixed=None, **kwargs):
        arguments = dict(
            fixed_dofs=self.fixed if fixed is None else fixed,
            nodal_forces={(8, "x"): -1.0},
            n_modes=1)
        arguments.update(kwargs)
        return solve_frame_buckling_2d(
            self.nodes if nodes is None else nodes,
            self.members if members is None else members,
            **arguments)

    def test_frozen_dataclasses_and_strict_json(self):
        result = self.solve()
        mode = result.modes[0]
        self.assertIsInstance(result, FrameBucklingResult2D)
        self.assertIsInstance(mode, FrameBucklingMode2D)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mode.load_factor = 0.0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.n_free_dofs = 0
        payload = result.to_dict()
        self.assertEqual(set(payload), {
            "modes", "n_nodes", "n_elements", "n_free_dofs",
            "static_relative_residual", "max_k_orthogonality_error",
        })
        self.assertEqual(set(payload["modes"][0]), {
            "mode_index", "load_factor", "displacements",
            "max_amplitude_m", "relative_residual",
        })
        encoded = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(encoded), payload)
        with self.assertRaises(ModelError):
            FrameBucklingMode2D(
                1, math.nan, ((0.0, 0.0, 0.0),), 0.0, 0.0)
        with self.assertRaises(ModelError):
            FrameBucklingMode2D(
                1, 1.0, ((math.inf, 0.0, 0.0),), 0.0, 0.0)
        with self.assertRaises(ModelError):
            FrameBucklingMode2D(
                1, 1.0, ((0.0, 0.0, 0.0),), -1.0, 0.0)
        with self.assertRaises(ModelError):
            FrameBucklingResult2D(
                (), 1, 1, 1, math.inf, 0.0)
        with self.assertRaises(ModelError):
            FrameBucklingResult2D(
                (), 1, 1, 1, 0.0, -1.0)

    def test_absence_of_load_is_refused(self):
        for kwargs in (
            {"nodal_forces": None},
            {"nodal_forces": {}},
            {"nodal_forces": {(8, "x"): 0.0}},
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
            [(0, "z")],
            [(0, 2)],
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
            {(0, "z"): -1.0},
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
        with self.assertRaises(ModelError) as context:
            self.solve(nodes=[(huge, 0.0), (L, 0.0)])
        self.assertLess(len(str(context.exception)), 200)

    def test_mechanisms_and_all_fixed_are_refused(self):
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[])
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[(0, "x"), (0, "y")])
        with self.assertRaisesRegex(ModelError, "rigid|mechanism|definite"):
            self.solve(fixed=[(0, "rz")])
        all_fixed = [
            (node, axis)
            for node in range(len(self.nodes))
            for axis in ("x", "y", "rz")
        ]
        with self.assertRaisesRegex(ModelError, "free DOF"):
            self.solve(fixed=all_fixed)

    def test_dense_dof_limit(self):
        count = DENSE_DOF_LIMIT // 3 + 10
        nodes = [(float(index), 0.0) for index in range(count)]
        members = [
            FrameMember2D(index, index + 1, 1e9, 1.0, 1.0)
            for index in range(count - 1)
        ]
        with self.assertRaisesRegex(ModelError, str(DENSE_DOF_LIMIT)):
            solve_frame_buckling_2d(
                nodes, members, fixed_dofs=self.fixed,
                nodal_forces={(count - 1, "x"): -1.0}, n_modes=1)

    def test_scaled_residual_near_f64_max_and_small_values(self):
        value = _mode_residual(
            [1.0], 1.0, [[8.9e307]], [[-9.2e307]])
        self.assertAlmostEqual(value, 0.3 / 18.1, delta=1e-15)
        self.assertEqual(_mode_residual([1.0], 1.0, [[0.0]], [[0.0]]), 0.0)
        self.assertTrue(_mode_residual(
            [1.0], 2.0, [[1.0]], [[1e308]]) is math.inf)

    def test_astra_regressions_subnormal_and_distributed_axial_orientation(self):
        # 1a. Subnormal K must raise SolveFailed instead of inverting mode order.
        u = math.ulp(0.0)
        fixed_cols = [
            (i, a) for i in range(4) for a in range(3)
            if i % 2 == 0 or a == 1
        ]
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_2d(
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                [FrameMember2D(0, 1, 20 * u, 1.0, 1.0),
                 FrameMember2D(2, 3, 20 * u, 1.0, 1.001)],
                fixed_dofs=fixed_cols,
                nodal_forces={(1, 0): -1e-300, (3, 0): -1.0005e-300},
                n_modes=2, tol=1.0)

        # 1b. Subnormal K_g must raise SolveFailed instead of merging modes.
        with self.assertRaises(catory.SolveFailed):
            solve_frame_buckling_2d(
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
                [FrameMember2D(0, 1, 1e-300, 1.0, 1.0),
                 FrameMember2D(2, 3, 1e-300, 1.0, 1.0)],
                fixed_dofs=fixed_cols,
                nodal_forces={(1, 0): -20 * u, (3, 0): -21 * u},
                n_modes=2, tol=1.0)

        # 2. Uniform distributed axial load (self-weight cantilever column):
        #    orientation 0->1 with q=-1 must match 1->0 with q=+1 identically
        #    and converge toward the analytical self-weight value 7.83734744.
        r_fwd = solve_frame_buckling_2d(
            [(0.0, 0.0), (1.0, 0.0)],
            [FrameMember2D(0, 1, 1.0, 1.0, 1.0, distributed_t_N_m=-1.0)],
            fixed_dofs=[(0, 0), (0, 1), (0, 2)],
            n_modes=1)
        r_rev = solve_frame_buckling_2d(
            [(0.0, 0.0), (1.0, 0.0)],
            [FrameMember2D(1, 0, 1.0, 1.0, 1.0, distributed_t_N_m=1.0)],
            fixed_dofs=[(0, 0), (0, 1), (0, 2)],
            n_modes=1)
        self.assertTrue(
            math.isclose(r_fwd.modes[0].load_factor,
                         r_rev.modes[0].load_factor, rel_tol=1e-12))
        # Refined 8-element self-weight cantilever matches 7.83734744 within 0.2%.
        n_el = 8
        pts = [(i / n_el, 0.0) for i in range(n_el + 1)]
        m_fwd = [FrameMember2D(i, i + 1, 1.0, 1.0, 1.0, distributed_t_N_m=-1.0)
                 for i in range(n_el)]
        m_rev = [FrameMember2D(i + 1, i, 1.0, 1.0, 1.0, distributed_t_N_m=1.0)
                 for i in range(n_el)]
        lf_fwd = solve_frame_buckling_2d(
            pts, m_fwd, fixed_dofs=[(0, 0), (0, 1), (0, 2)], n_modes=1
        ).modes[0].load_factor
        lf_rev = solve_frame_buckling_2d(
            pts, m_rev, fixed_dofs=[(0, 0), (0, 1), (0, 2)], n_modes=1
        ).modes[0].load_factor
        self.assertTrue(math.isclose(lf_fwd, lf_rev, rel_tol=1e-12))
        self.assertTrue(math.isclose(lf_fwd, 7.83734744, rel_tol=2e-3))


if __name__ == "__main__":
    unittest.main()
