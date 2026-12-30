#!/usr/bin/env python3
"""Tests for solid/validation/bending3d (analytical, quadrature, mesh, verifier, negative controls, solver)."""

import io
import math
import sys
import tempfile
import unittest
from fractions import Fraction as Q
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bending as b

SOLID_BINARY = b.SOLID_ROOT / "build" / "solid"


def _solve_dense(A, rhs):
    """Gaussian elimination with partial pivoting (standard library only, small m=1 systems)."""
    n = len(rhs)
    M = [row[:] + [rhs[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) == 0.0:
            raise RuntimeError("singular matrix in synthetic T4 solve")
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def _synthetic_t4_solution(m=1, orientation="kuhn_xyz"):
    """Assemble and solve the exact discrete T4 linear system in pure Python for tiny m."""
    mesh = b.Mesh(m, orientation=orientation)
    buf = io.StringIO()
    b.write_model(mesh, buf)
    model_text = buf.getvalue()
    material, nodes, elements, fixed, forces = b.read_model(model_text.splitlines())

    ndofs = 3 * len(nodes)
    K = [[0.0] * ndofs for _ in range(ndofs)]
    shear = b.YOUNG / (2.0 * (1.0 + b.POISSON))
    lame = b.YOUNG * b.POISSON / ((1.0 + b.POISSON) * (1.0 - 2.0 * b.POISSON))
    D = [
        [lame + 2.0 * shear, lame, lame, 0.0, 0.0, 0.0],
        [lame, lame + 2.0 * shear, lame, 0.0, 0.0, 0.0],
        [lame, lame, lame + 2.0 * shear, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, shear, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, shear, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, shear],
    ]

    elem_geom = []
    for tet in elements:
        p = [nodes[c] for c in tet]
        e1 = (p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2])
        e2 = (p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2])
        e3 = (p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2])
        n1, n2, n3 = b.cross(e2, e3), b.cross(e3, e1), b.cross(e1, e2)
        det = e1[0] * n1[0] + e1[1] * n1[1] + e1[2] * n1[2]
        vol = det / 6.0
        g1 = (n1[0] / det, n1[1] / det, n1[2] / det)
        g2 = (n2[0] / det, n2[1] / det, n2[2] / det)
        g3 = (n3[0] / det, n3[1] / det, n3[2] / det)
        g0 = (-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2]))
        grads = (g0, g1, g2, g3)
        B = [[0.0] * 12 for _ in range(6)]
        for a, (gx, gy, gz) in enumerate(grads):
            col = 3 * a
            B[0][col + 0] = gx
            B[1][col + 1] = gy
            B[2][col + 2] = gz
            B[3][col + 0] = gy
            B[3][col + 1] = gx
            B[4][col + 1] = gz
            B[4][col + 2] = gy
            B[5][col + 0] = gz
            B[5][col + 2] = gx
        DB = [[sum(D[r][k] * B[k][c] for k in range(6)) for c in range(12)] for r in range(6)]
        dofs = [3 * c + ax for c in tet for ax in range(3)]
        for i in range(12):
            for j in range(12):
                K[dofs[i]][dofs[j]] += vol * sum(B[k][i] * DB[k][j] for k in range(6))
        elem_geom.append((dofs, DB))

    f_vec = [0.0] * ndofs
    for (node_i, axis), val in forces.items():
        f_vec[3 * node_i + axis] = val

    fixed_dofs = {3 * n + ax: val for (n, ax), val in fixed.items()}
    free_dofs = [d for d in range(ndofs) if d not in fixed_dofs]

    K_ff = [[K[r][c] for c in free_dofs] for r in free_dofs]
    rhs_f = [
        f_vec[r] - sum(K[r][c] * val for c, val in fixed_dofs.items())
        for r in free_dofs
    ]
    u_f = _solve_dense(K_ff, rhs_f)
    u = [0.0] * ndofs
    for d, val in fixed_dofs.items():
        u[d] = val
    for d, val in zip(free_dofs, u_f):
        u[d] = val

    # Compute reactions r = K u - f, true free residual, and element stresses
    reaction = [sum(K[r][c] * u[c] for c in range(ndofs)) - f_vec[r] for r in range(ndofs)]
    res_norm = math.sqrt(sum(reaction[d] ** 2 for d in free_dofs))
    rhs_norm = math.sqrt(sum(v * v for v in rhs_f))
    rel_res = res_norm / rhs_norm

    stresses = []
    for dofs, DB in elem_geom:
        ul = [u[d] for d in dofs]
        s = [sum(DB[r][c] * ul[c] for c in range(12)) for r in range(6)]
        stresses.append((*s, b.von_mises(*s)))

    # Format as exact `solid` stdout
    out_lines = [
        f"# catory solid: nodes {len(nodes)} elements {len(elements)} dofs {ndofs}",
        f"# dofs total {ndofs} free {len(free_dofs)}",
        f"# solver ldlt rcm iterations 1 relative_residual {rel_res!r} factor_bytes 1024",
        "# equilibrium sum_fx_N 0 sum_fy_N 0 sum_fz_N 0 sum_mx_Nm 0 sum_my_Nm 0 sum_mz_Nm 0",
        b.NODE_COLUMNS,
    ]
    for i, (x, y, z) in enumerate(nodes):
        out_lines.append(
            f"node {i + 1} {x!r} {y!r} {z!r} "
            f"{u[3*i]!r} {u[3*i+1]!r} {u[3*i+2]!r} "
            f"{reaction[3*i]!r} {reaction[3*i+1]!r} {reaction[3*i+2]!r}"
        )
    out_lines.append(b.ELEMENT_COLUMNS)
    for i, s in enumerate(stresses):
        out_lines.append(f"element {i + 1} " + " ".join(repr(v) for v in s))
    return model_text, "\n".join(out_lines) + "\n"


class TestAnalyticalReference(unittest.TestCase):
    def test_exact_rational_integrals(self):
        E = Q(30_000_000_000, 1)
        nu = Q(1, 5)
        k = Q(1, 10_000)
        L, H, B = Q(2, 1), Q(1, 1), Q(1, 1)

        def int_1d(lo, hi, p):
            return (hi ** (p + 1) - lo ** (p + 1)) / Q(p + 1)

        def int_box(terms):
            return sum(
                c * int_1d(Q(0), L, px) * int_1d(-H / 2, H / 2, py) * int_1d(-B / 2, B / 2, pz)
                for c, px, py, pz in terms
            )

        u2 = int_box([(k * k, 2, 2, 0)])
        v2 = int_box([
            (k * k / 4, 4, 0, 0),
            (k * k * nu * nu / 4, 0, 4, 0),
            (k * k * nu * nu / 4, 0, 0, 4),
            (k * k * nu / 2, 2, 2, 0),
            (-k * k * nu / 2, 2, 0, 2),
            (-k * k * nu * nu / 2, 0, 2, 2),
        ])
        w2 = int_box([(k * k * nu * nu, 0, 2, 2)])
        self.assertEqual(u2 + v2 + w2, Q(1823, 10 ** 11))

        sig2 = int_box([(E * E * k * k, 0, 2, 0)])
        self.assertEqual(sig2, Q(15 * 10 ** 11, 1))
        self.assertEqual(sig2 / (2 * E), Q(25, 1))

        fx = E * k * int_1d(-H / 2, H / 2, 1) * int_1d(-B / 2, B / 2, 0)
        mz = -E * k * int_1d(-H / 2, H / 2, 2) * int_1d(-B / 2, B / 2, 0)
        self.assertEqual(fx, Q(0))
        self.assertEqual(mz, Q(-250_000))

        self.assertAlmostEqual(b.EXACT_U_L2_SQ, float(Q(1823, 10 ** 11)), places=24)
        self.assertEqual(b.EXACT_SIGMA_L2_SQ, 1.5e12)
        self.assertEqual(b.EXACT_ENERGY, 25.0)
        self.assertEqual(b.MOMENT_Z, -250_000.0)


class TestQuadrature(unittest.TestCase):
    def test_weights_and_barycentric_bounds(self):
        self.assertEqual(len(b.TET_QUADRATURE), 14)
        self.assertAlmostEqual(sum(w for _, w in b.TET_QUADRATURE), 1.0, places=15)
        for lam, w in b.TET_QUADRATURE:
            self.assertGreater(w, 0.0)
            self.assertAlmostEqual(sum(lam), 1.0, places=15)
            for c in lam:
                self.assertGreater(c, 0.0)
                self.assertLess(c, 1.0)

    def test_exact_for_all_monomials_up_to_degree_5(self):
        for deg in range(6):
            for p in range(deg + 1):
                for q in range(deg + 1 - p):
                    for r in range(deg + 1 - p - q):
                        s = deg - p - q - r
                        exact = (
                            6.0
                            * math.factorial(p)
                            * math.factorial(q)
                            * math.factorial(r)
                            * math.factorial(s)
                            / math.factorial(deg + 3)
                        )
                        approx = sum(
                            w * (lam[0] ** p) * (lam[1] ** q) * (lam[2] ** r) * (lam[3] ** s)
                            for lam, w in b.TET_QUADRATURE
                        )
                        self.assertAlmostEqual(approx, exact, places=14)


class TestMeshAndLoads(unittest.TestCase):
    def test_conformity_volume_and_loads_both_orientations(self):
        for orient in b.ORIENTATIONS:
            mesh = b.Mesh(2, orientation=orient)
            c = b.counts(2)
            self.assertEqual(len(mesh.nodes), c["nodes"])
            self.assertEqual(len(mesh.elements), c["elements"])

            face_count = {}
            vols = []
            for tet in mesh.elements:
                p = [mesh.nodes[i] for i in tet]
                e1 = tuple(p[1][a] - p[0][a] for a in range(3))
                e2 = tuple(p[2][a] - p[0][a] for a in range(3))
                e3 = tuple(p[3][a] - p[0][a] for a in range(3))
                c23 = b.cross(e2, e3)
                det = e1[0] * c23[0] + e1[1] * c23[1] + e1[2] * c23[2]
                self.assertGreater(det, 0.0)
                vols.append(det / 6.0)
                for omit in range(4):
                    face = tuple(sorted(tet[i] for i in range(4) if i != omit))
                    face_count[face] = face_count.get(face, 0) + 1

            self.assertAlmostEqual(math.fsum(vols), b.VOLUME, places=14)
            for cnt in face_count.values():
                self.assertIn(cnt, (1, 2))

            b_areas = []
            for face, cnt in face_count.items():
                if cnt == 1:
                    pa, pb, pc = (mesh.nodes[i] for i in face)
                    ab = tuple(pb[a] - pa[a] for a in range(3))
                    ac = tuple(pc[a] - pa[a] for a in range(3))
                    b_areas.append(0.5 * math.hypot(*b.cross(ab, ac)))
            self.assertAlmostEqual(math.fsum(b_areas), 10.0, places=14)

            loads, end_area = b.consistent_loads_from_mesh(mesh.nodes, mesh.elements)
            self.assertAlmostEqual(end_area, 1.0, places=14)
            fx = math.fsum(val for (_, ax), val in loads.items() if ax == 0)
            mz = math.fsum(-mesh.nodes[n][1] * val for (n, ax), val in loads.items() if ax == 0)
            self.assertAlmostEqual(fx, 0.0, delta=1e-9)
            self.assertAlmostEqual(mz, b.MOMENT_Z, delta=1e-8)

    def test_orientations_are_non_equivalent(self):
        m_xyz = b.Mesh(2, orientation="kuhn_xyz")
        m_chk = b.Mesh(2, orientation="kuhn_checker")
        f_xyz = set(b.boundary_faces_at_x_end(m_xyz.nodes, m_xyz.elements))
        f_chk = set(b.boundary_faces_at_x_end(m_chk.nodes, m_chk.elements))
        self.assertNotEqual(f_xyz, f_chk)


class TestSyntheticAndNegativeControls(unittest.TestCase):
    def setUp(self):
        self.model_text, self.output_text = _synthetic_t4_solution(m=1, orientation="kuhn_xyz")

    def _verify_texts(self, model_text, output_text):
        material, nodes, elements, fixed, forces = b.read_model(model_text.splitlines())
        header, xyz, u, reaction, stress = b.read_output(output_text.splitlines())
        return b.verify_solution(
            material, nodes, elements, fixed, forces, header, xyz, u, reaction, stress
        )

    def test_synthetic_solutions_pass_are_distinct_and_have_nonzero_reaction_work(self):
        results = {}
        for orient in b.ORIENTATIONS:
            m_txt, o_txt = _synthetic_t4_solution(m=1, orientation=orient)
            metrics = self._verify_texts(m_txt, o_txt)
            failures = b.check_level_metrics(metrics, label=f"synthetic {orient}")
            self.assertEqual(failures, [])
            self.assertGreater(abs(metrics["work_reaction_J"]), 1e-3)
            gap_without_react = abs(2.0 * metrics["strain_energy_J"] - metrics["work_external_J"]) / (
                2.0 * metrics["strain_energy_J"]
            )
            self.assertGreater(gap_without_react, 1e-4)
            self.assertLess(metrics["discrete_energy_balance_rel"], 1e-12)
            results[orient] = metrics
        # Prove kuhn_checker is NOT a mirror copy of kuhn_xyz (distinct discrete errors)
        self.assertGreater(
            abs(results["kuhn_xyz"]["l2_u_relative"] - results["kuhn_checker"]["l2_u_relative"]),
            1e-4,
        )

    def test_negative_control_perturbed_free_displacement(self):
        lines = self.output_text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("node 12 "):
                f = line.split()
                f[5] = repr(float(f[5]) + 1e-4)
                lines[i] = " ".join(f)
                break
        metrics = self._verify_texts(self.model_text, "\n".join(lines) + "\n")
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("true_relative_residual_rhs" in msg for msg in failures))

    def test_negative_control_perturbed_prescribed_displacement(self):
        lines = self.output_text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("node 1 "):
                f = line.split()
                f[6] = repr(float(f[6]) + 1e-8)
                lines[i] = " ".join(f)
                break
        metrics = self._verify_texts(self.model_text, "\n".join(lines) + "\n")
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("prescribed_u_error_max_m" in msg for msg in failures))

    def test_negative_control_perturbed_stress_and_von_mises(self):
        for col in (2, 8):
            lines = self.output_text.splitlines()
            for i, line in enumerate(lines):
                if line.startswith("element 1 "):
                    f = line.split()
                    f[col] = repr(float(f[col]) + 1e4)
                    lines[i] = " ".join(f)
                    break
            metrics = self._verify_texts(self.model_text, "\n".join(lines) + "\n")
            failures = b.check_level_metrics(metrics)
            self.assertTrue(any("stress_vs_displacement_max_rel" in msg for msg in failures))

    def test_negative_control_perturbed_reaction(self):
        lines = self.output_text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("node 1 "):
                f = line.split()
                f[8] = repr(float(f[8]) + 500.0)
                lines[i] = " ".join(f)
                break
        metrics = self._verify_texts(self.model_text, "\n".join(lines) + "\n")
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("reaction_vs_internal_max_rel" in msg for msg in failures))

    def test_negative_control_bogus_declared_resultants_and_residual(self):
        # Bogus sum_fx_N in # equilibrium header
        bad_eq = self.output_text.replace("sum_fx_N 0", "sum_fx_N 1e9", 1)
        metrics = self._verify_texts(self.model_text, bad_eq)
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("declared_force_balance_rel" in msg for msg in failures))
        self.assertTrue(any("declared_force_gap_rel" in msg for msg in failures))

        # Bogus sum_mz_Nm in # equilibrium header
        bad_mz = self.output_text.replace("sum_mz_Nm 0", "sum_mz_Nm 1e9", 1)
        metrics = self._verify_texts(self.model_text, bad_mz)
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("declared_moment_balance_rel" in msg for msg in failures))
        self.assertTrue(any("declared_moment_gap_rel" in msg for msg in failures))

        # Mismatched declared residual (still <= 1e-8 but far from recomputed ~1e-16)
        lines = self.output_text.splitlines()
        f = lines[2].split()
        f[7] = "5e-9"
        lines[2] = " ".join(f)
        metrics = self._verify_texts(self.model_text, "\n".join(lines) + "\n")
        failures = b.check_level_metrics(metrics)
        self.assertTrue(any("declared residual" in msg for msg in failures))

    def test_negative_control_nan_inf_and_malformed(self):
        for bad_val in ("nan", "inf", "-inf"):
            lines = self.output_text.splitlines()
            for i, line in enumerate(lines):
                if line.startswith("node 1 "):
                    f = line.split()
                    f[5] = bad_val
                    lines[i] = " ".join(f)
                    break
            with self.assertRaises(b.Rejected):
                self._verify_texts(self.model_text, "\n".join(lines) + "\n")

        truncated = "\n".join(self.output_text.splitlines()[:-1]) + "\n"
        with self.assertRaises(b.Rejected):
            self._verify_texts(self.model_text, truncated)

        reordered = self.output_text.replace("element 1 ", "element 2 ", 1)
        with self.assertRaises(b.Rejected):
            self._verify_texts(self.model_text, reordered)

    def test_negative_control_inverted_tetrahedron_rejected(self):
        lines = self.model_text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith("element 1 "):
                f = line.split()
                f[4], f[5] = f[5], f[4]  # swap last two nodes -> negative volume
                lines[i] = " ".join(f)
                break
        with self.assertRaisesRegex(b.Rejected, "non-positive tetrahedron volume"):
            self._verify_texts("\n".join(lines) + "\n", self.output_text)

    def test_negative_control_statically_equivalent_lumped_couple_rejected(self):
        # 1. Statically equivalent non-consistent nodal couple on x=2 with EXACT
        #    F=(0,0,0) and M=(0,0,-250000) Nm, but non-consistent nodal weights.
        _, nodes, elements, _, _ = b.read_model(self.model_text.splitlines())
        base_lines = [ln for ln in self.model_text.splitlines() if not ln.startswith("force ")]
        eq_lines = list(base_lines)
        couple = []
        for idx, (x, y, z) in enumerate(nodes, 1):
            if x == b.LENGTH:
                mag = 200_000.0 if z < 0.0 else 50_000.0
                val = mag if y > 0.0 else -mag
                couple.append((y, z, val))
                eq_lines.append(f"force {idx} x {val!r}")
        self.assertEqual(sum(v for _, _, v in couple), 0.0)
        self.assertEqual(sum(z * v for _, z, v in couple), 0.0)
        self.assertEqual(sum(-y * v for y, _, v in couple), b.MOMENT_Z)
        with self.assertRaisesRegex(b.Rejected, "consistent traction"):
            self._verify_texts("\n".join(eq_lines) + "\n", self.output_text)

        # 2. Classic area-lumped nodal traction f_a = sum_{T ni a} (A_T / 3) * E * k * y_a
        lumped = {}
        for a, c_i, d_i in b.boundary_faces_at_x_end(nodes, elements):
            pa, pb, pc = nodes[a], nodes[c_i], nodes[d_i]
            area = 0.5 * abs((pb[1] - pa[1]) * (pc[2] - pa[2]) - (pc[1] - pa[1]) * (pb[2] - pa[2]))
            for node_i in (a, c_i, d_i):
                lumped[node_i] = lumped.get(node_i, 0.0) + (area / 3.0) * b.YOUNG * b.CURVATURE * nodes[node_i][1]
        lump_lines = list(base_lines) + [f"force {n + 1} x {v!r}" for n, v in sorted(lumped.items())]
        with self.assertRaisesRegex(b.Rejected, "consistent traction"):
            self._verify_texts("\n".join(lump_lines) + "\n", self.output_text)

    def test_negative_control_wrong_material_and_domain_rejected(self):
        bad_mat = self.model_text.replace(f"material {b.YOUNG!r} {b.POISSON!r}", "material 210e9 0.3")
        with self.assertRaisesRegex(b.Rejected, "unexpected material"):
            self._verify_texts(bad_mat, self.output_text)

        # Wrong domain (scale x=2 -> x=3 in both model and output)
        bad_m = self.model_text.replace(" 2.0 ", " 3.0 ")
        bad_o = self.output_text.replace(" 2.0 ", " 3.0 ")
        with self.assertRaisesRegex(b.Rejected, "mesh domain"):
            self._verify_texts(bad_m, bad_o)


class TestVerdictNegativeControls(unittest.TestCase):
    def _make_level(self, m, method="cg jacobi", factor_bytes=0):
        h = 1.0 / m
        return {
            "m": m,
            "h_m": h,
            "solver_method": method,
            "solver_factor_bytes": factor_bytes,
            "prescribed_u_error_max_m": 0.0,
            "true_relative_residual_rhs": 1e-11,
            "solver_reported_residual": 1e-11,
            "declared_residual_consistent": True,
            "stress_vs_displacement_max_rel": 1e-13,
            "reaction_vs_internal_max_rel": 1e-13,
            "force_balance_rel": 1e-13,
            "moment_balance_rel": 1e-13,
            "declared_force_balance_rel": 1e-13,
            "declared_moment_balance_rel": 1e-13,
            "declared_force_gap_rel": 1e-13,
            "declared_moment_gap_rel": 1e-13,
            "discrete_energy_balance_rel": 1e-13,
            "volume_error_rel": 0.0,
            "boundary_area_error_rel": 0.0,
            "load_consistency_rel": 0.0,
            "load_resultant_rel": 0.0,
            "load_moment_rel": 0.0,
            "l2_u_relative": 0.4 * (h ** 2),
            "energy_error_relative": 0.5 * h,
            "l2_stress_relative": 0.5 * h,
            "identical_output_across_runs": True,
        }

    def _make_passing_study(self):
        orientations = {}
        for orient in b.ORIENTATIONS:
            levels = [self._make_level(m, method="cg jacobi") for m in b.DEFAULT_LEVELS]
            b.add_orders(levels)
            orientations[orient] = levels
        direct = [
            {
                "orientation": orient,
                "m": m,
                "direct_metrics": self._make_level(m, method="ldlt rcm", factor_bytes=4096),
                "diff": {
                    "l2_u_diff_rel": 1e-11,
                    "energy_diff_rel": 1e-11,
                    "max_nodal_u_diff_rel": 1e-11,
                    "max_stress_diff_rel": 1e-11,
                },
            }
            for orient in b.ORIENTATIONS
            for m in b.DEFAULT_DIRECT_LEVELS
        ]
        return orientations, direct

    def test_passing_study_accepted(self):
        orientations, direct = self._make_passing_study()
        self.assertEqual(b.verdict(orientations, direct), [])

    def test_non_compliant_plan_rejected(self):
        # Missing m=16
        orientations, direct = self._make_passing_study()
        orientations["kuhn_xyz"] = orientations["kuhn_xyz"][:-1]
        self.assertTrue(b.verdict(orientations, direct))

        # Incomplete direct levels (missing m=8)
        orientations, direct = self._make_passing_study()
        direct = [d for d in direct if not (d["orientation"] == "kuhn_xyz" and d["m"] == 8)]
        self.assertTrue(b.verdict(orientations, direct))

        # repeat=1 or threads!=1
        orientations, direct = self._make_passing_study()
        self.assertTrue(b.verdict(orientations, direct, repeat=1))
        self.assertTrue(b.verdict(orientations, direct, threads=4))

        # Unmeasured or missing determinism key
        orientations, direct = self._make_passing_study()
        direct[0]["direct_metrics"]["identical_output_across_runs"] = None
        self.assertTrue(b.verdict(orientations, direct))

        orientations, direct = self._make_passing_study()
        del orientations["kuhn_xyz"][0]["identical_output_across_runs"]
        self.assertTrue(b.verdict(orientations, direct))

    def test_wrong_solver_method_rejected(self):
        # Direct comparison accidentally run with CG instead of LDLt
        orientations, direct = self._make_passing_study()
        direct[0]["direct_metrics"]["solver_method"] = "cg jacobi"
        failures = b.verdict(orientations, direct)
        self.assertTrue(any("ldlt rcm" in msg for msg in failures))

        # Primary ladder missing solver_method
        orientations, direct = self._make_passing_study()
        orientations["kuhn_xyz"][0]["solver_method"] = "ldlt rcm"
        failures = b.verdict(orientations, direct)
        self.assertTrue(any("cg jacobi" in msg for msg in failures))

    def test_degraded_orders_rejected(self):
        for key in ("order_l2_u", "order_energy", "order_l2_stress"):
            orientations, direct = self._make_passing_study()
            orientations["kuhn_xyz"][-1][key] = 0.5
            failures = b.verdict(orientations, direct)
            self.assertTrue(any(key in msg for msg in failures))

    def test_missing_alternative_orientation_rejected(self):
        orientations, direct = self._make_passing_study()
        del orientations["kuhn_checker"]
        failures = b.verdict(orientations, direct)
        self.assertTrue(any("kuhn_checker" in msg for msg in failures))

    def test_direct_vs_cg_mismatch_rejected(self):
        orientations, direct = self._make_passing_study()
        direct[0]["diff"]["energy_diff_rel"] = 1e-5
        failures = b.verdict(orientations, direct)
        self.assertTrue(any("energy_diff_rel" in msg for msg in failures))

    def test_non_monotone_error_rejected(self):
        orientations, direct = self._make_passing_study()
        orientations["kuhn_checker"][-1]["l2_u_relative"] = (
            orientations["kuhn_checker"][-2]["l2_u_relative"] * 1.05
        )
        failures = b.verdict(orientations, direct)
        self.assertTrue(any("did not decrease" in msg for msg in failures))


class TestSolidBinary(unittest.TestCase):
    """Real solver integration tests (requires built `solid/build/solid`; fails if missing)."""

    def test_cg_and_direct_on_m2_both_orientations(self):
        self.assertTrue(
            SOLID_BINARY.is_file(),
            f"solver binary missing at {SOLID_BINARY}; build with `make -C solid solid`",
        )
        for orient in b.ORIENTATIONS:
            lvl_cg, nodes, elements, u_cg, s_cg = b.measure_level(
                SOLID_BINARY, 2, orient, repeat=2, direct=False, threads=1
            )
            self.assertEqual(b.check_level_metrics(lvl_cg, label=f"cg {orient}"), [])
            lvl_dir, _, _, u_dir, s_dir = b.measure_level(
                SOLID_BINARY, 2, orient, repeat=2, direct=True, threads=1
            )
            self.assertEqual(b.check_level_metrics(lvl_dir, label=f"direct {orient}"), [])
            diff = b.compare_solutions(nodes, elements, u_cg, s_cg, u_dir, s_dir)
            for key, val in diff.items():
                self.assertLessEqual(val, b.LIMITS["direct_vs_cg"], f"{orient} {key}={val}")

    def test_cli_write_and_verify_roundtrip(self):
        self.assertTrue(SOLID_BINARY.is_file(), f"solver binary missing at {SOLID_BINARY}")
        with tempfile.TemporaryDirectory(prefix="bending3d_test_") as tmp:
            folder = Path(tmp)
            model = folder / "m2.txt"
            self.assertEqual(
                b.main(["--write", str(model), "--m", "2", "--orientation", "kuhn_checker"]), 0
            )
            out, _ = b.run_solver(SOLID_BINARY, model, folder, direct=True, threads=1)
            metrics = b.verify_files(model, out)
            self.assertEqual(b.check_level_metrics(metrics, label="roundtrip"), [])


if __name__ == "__main__":
    unittest.main()
