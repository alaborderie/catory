"""Unit and regression tests for the NAFEMS LE1 diagnostic suite.

Run with:
    python3 -m unittest discover -s plane/validation/le1_diagnostic -v
"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LE1_DIR = HERE.parent / "le1"
sys.path.insert(0, str(HERE))

import benchmarks  # noqa: E402
import estimators  # noqa: E402
import run_diagnostic  # noqa: E402
import solver  # noqa: E402


class TestSolverAndInputs(unittest.TestCase):
    def test_invalid_mesh_inputs_refused(self):
        with self.assertRaises(ValueError):
            solver.rect_mesh(1)
        with self.assertRaises(ValueError):
            solver.elliptic_mesh(4, pattern="invalid_pattern")

    def test_inverted_element_refused(self):
        mesh = solver.rect_mesh(2, pattern="diag_NE")
        # Swap two vertices of element 0 to invert its orientation
        mesh.elements[0, 1], mesh.elements[0, 2] = mesh.elements[0, 2], mesh.elements[0, 1]
        with self.assertRaises(ValueError):
            solver.element_matrices_and_stresses(mesh, benchmarks.YOUNG, benchmarks.POISSON, benchmarks.THICKNESS)

    def test_constant_stress_patch_all_patterns_and_shear_and_ellipse(self):
        s0 = 100e6
        # 1. Uniaxial tension on rectangle across all 4 patterns
        for pat in ("diag_NE", "diag_NW", "diag_alt", "diag_cross"):
            with self.subTest(case="rect_uniaxial", pattern=pat):
                mesh = solver.rect_mesh(4, pattern=pat)
                fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
                fixed[2 * mesh.node(mesh.n, 0)] = 0.0
                edges = [(mesh.node(i, mesh.m), mesh.node(i - 1, mesh.m))
                         for i in range(mesh.n, 0, -1)]
                forces = solver.consistent_edge_loads(
                    mesh, edges, lambda x, y, nx, ny: (0.0, s0 * ny), benchmarks.THICKNESS
                )
                sol = solver.solve_fem(mesh, benchmarks.YOUNG, benchmarks.POISSON,
                                       benchmarks.THICKNESS, fixed, forces)
                self.assertLess(sol["true_relative_residual"], 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 1] - s0)) / s0), 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 0])) / s0), 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 2])) / s0), 1e-13)

        # 2. Pure shear on rectangle (diag_alt and diag_cross)
        tau0 = 50e6
        for pat in ("diag_alt", "diag_cross"):
            with self.subTest(case="rect_shear", pattern=pat):
                mesh = solver.rect_mesh(4, pattern=pat)
                # Pin bottom-left (0,0) in x,y and bottom-right (n,0) in y
                fixed = {2 * mesh.node(0, 0): 0.0, 2 * mesh.node(0, 0) + 1: 0.0,
                         2 * mesh.node(mesh.n, 0) + 1: 0.0}
                edges = (
                    [(mesh.node(i, 0), mesh.node(i + 1, 0)) for i in range(mesh.n)]
                    + [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
                    + [(mesh.node(i, mesh.m), mesh.node(i - 1, mesh.m)) for i in range(mesh.n, 0, -1)]
                    + [(mesh.node(0, j), mesh.node(0, j - 1)) for j in range(mesh.m, 0, -1)]
                )
                forces = solver.consistent_edge_loads(
                    mesh, edges, lambda x, y, nx, ny: (tau0 * ny, tau0 * nx), benchmarks.THICKNESS
                )
                sol = solver.solve_fem(mesh, benchmarks.YOUNG, benchmarks.POISSON,
                                       benchmarks.THICKNESS, fixed, forces)
                self.assertLess(sol["true_relative_residual"], 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 2] - tau0)) / tau0), 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 0])) / tau0), 1e-13)
                self.assertLess(float(np.max(np.abs(sol["stress"][:, 1])) / tau0), 1e-13)

        # 3. Constant hydrostatic tension on elliptical LE1 mesh (inner + outer arcs)
        p0 = 40e6
        mesh = solver.elliptic_mesh(4, pattern="diag_alt")
        fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
        fixed.update({(2 * mesh.node(i, mesh.m)): 0.0 for i in range(mesh.n + 1)})
        edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
        edges += [(mesh.node(0, j + 1), mesh.node(0, j)) for j in range(mesh.m)]
        forces = solver.consistent_edge_loads(
            mesh, edges, lambda x, y, nx, ny: (p0 * nx, p0 * ny), benchmarks.THICKNESS
        )
        sol = solver.solve_fem(mesh, benchmarks.YOUNG, benchmarks.POISSON,
                               benchmarks.THICKNESS, fixed, forces)
        self.assertLess(sol["true_relative_residual"], 1e-13)
        self.assertLess(float(np.max(np.abs(sol["stress"][:, 0] - p0)) / p0), 1e-13)
        self.assertLess(float(np.max(np.abs(sol["stress"][:, 1] - p0)) / p0), 1e-13)
        self.assertLess(float(np.max(np.abs(sol["stress"][:, 2])) / p0), 1e-13)

    def test_analytical_fields_satisfy_hooke_equilibrium_and_bcs(self):
        eps = 1e-6
        c = benchmarks.YOUNG / (1.0 - benchmarks.POISSON ** 2)
        g = benchmarks.YOUNG / (2.0 * (1.0 + benchmarks.POISSON))
        pts = [(2.4, 0.7), (2.1, 0.2), (2.8, 1.1)]
        for name, dfn, sfn in [
            ("K1", benchmarks.k1_exact_disp, benchmarks.k1_exact_stress),
            ("K2", benchmarks.k2_exact_disp, benchmarks.k2_exact_stress),
            ("K3", benchmarks.k3_exact_disp, benchmarks.k3_exact_stress),
            ("V1", benchmarks.v1_exact_disp, benchmarks.v1_exact_stress),
        ]:
            with self.subTest(case=name):
                for x, y in pts:
                    uxp, uyp = dfn(x + eps, y)
                    uxm, uym = dfn(x - eps, y)
                    uxq, uyq = dfn(x, y + eps)
                    uxr, uyr = dfn(x, y - eps)
                    exx = (uxp - uxm) / (2.0 * eps)
                    eyy = (uyq - uyr) / (2.0 * eps)
                    gxy = (uxq - uxr) / (2.0 * eps) + (uyp - uym) / (2.0 * eps)
                    sxx, syy, sxy = sfn(x, y)
                    scale = max(abs(sxx), abs(syy), abs(sxy))
                    self.assertLess(abs(sxx - c * (exx + benchmarks.POISSON * eyy)) / scale, 1e-8)
                    self.assertLess(abs(syy - c * (eyy + benchmarks.POISSON * exx)) / scale, 1e-8)
                    self.assertLess(abs(sxy - g * gxy) / scale, 1e-8)

                    sxx_p, _, sxy_px = sfn(x + eps, y)
                    sxx_m, _, sxy_mx = sfn(x - eps, y)
                    _, syy_p, sxy_py = sfn(x, y + eps)
                    _, syy_m, sxy_my = sfn(x, y - eps)
                    div_x = ((sxx_p - sxx_m) + (sxy_py - sxy_my)) / (2.0 * eps)
                    div_y = ((sxy_px - sxy_mx) + (syy_p - syy_m)) / (2.0 * eps)
                    self.assertLess(max(abs(div_x), abs(div_y)) / scale, 1e-8)
                # Symmetry u_y(x, 0) = 0 for all cases
                self.assertEqual(dfn(2.5, 0.0)[1], 0.0)
                if name != "K1":
                    self.assertEqual(dfn(0.0, 2.2)[0], 0.0)
        # K1 free edge at x = 2
        for y in (0.0, 0.5, 1.5):
            sxx, _, sxy = benchmarks.k1_exact_stress(2.0, y)
            self.assertEqual(sxx, 0.0)
            self.assertEqual(sxy, 0.0)


class TestHistoricalPreservationAndVerification(unittest.TestCase):
    def test_historical_le1_verdict_preserved(self):
        rep = json.loads((LE1_DIR / "replay.json").read_text())
        self.assertIs(rep["passed"], False)
        self.assertEqual(len(rep["failures"]), 1)
        self.assertAlmostEqual(rep["levels"][-1]["estimate_order"], -0.04495291047054602, places=15)

    def test_solver_matches_le1_replay_up_to_n32(self):
        gate = run_diagnostic.verify_solver_gate((4, 8, 16, 32))
        for row in gate["le1_replay_agreement"]:
            self.assertLess(row["rel_diff_E0"], 1e-8)
            self.assertLess(row["rel_diff_corner"], 1e-8)
            self.assertLess(row["rel_diff_energy"], 1e-8)

    def test_diag_alt_model_writer_produces_valid_catory_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "le1_alt_4.txt"
            run_diagnostic.write_le1_alt_model(4, p)
            lines = p.read_text().splitlines()
            self.assertTrue(lines[0].startswith("thickness "))
            self.assertTrue(lines[1].startswith("material "))
            nodes = [ln.split() for ln in lines if ln.startswith("node ")]
            elems = [ln.split() for ln in lines if ln.startswith("element ")]
            fixes = [ln.split() for ln in lines if ln.startswith("fix ")]
            forces = [ln.split() for ln in lines if ln.startswith("force ")]
            self.assertEqual(len(nodes), 45)
            self.assertEqual(len(elems), 64)
            self.assertEqual(len(fixes), 10)
            # Check exact pressure resultant (2.75, 3.25) MN
            fx = math.fsum(float(f[3]) for f in forces if f[2] == "x")
            fy = math.fsum(float(f[3]) for f in forces if f[2] == "y")
            self.assertAlmostEqual(fx / 2.75e6, 1.0, delta=1e-14)
            self.assertAlmostEqual(fy / 3.25e6, 1.0, delta=1e-14)
            # Cell (0,0) is NE (diagonal 1-7), cell (1,0) is NW (diagonal 3-7)
            self.assertEqual(tuple(int(v) for v in elems[0][2:]), (1, 2, 7))
            self.assertEqual(tuple(int(v) for v in elems[2][2:]), (2, 3, 7))

    def test_diag_cross_model_writer_and_evaluator_roundtrip(self):
        sol = benchmarks.run_le1(4, pattern="diag_cross")
        mesh = sol["mesh"]
        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "le1_cross_4.txt"
            opath = Path(tmp) / "le1_cross_4.out"
            run_diagnostic.write_le1_model(4, mpath, pattern="diag_cross")
            lines = mpath.read_text().splitlines()
            self.assertEqual(sum(1 for ln in lines if ln.startswith("node ")), len(mesh.nodes))
            self.assertEqual(sum(1 for ln in lines if ln.startswith("element ")), len(mesh.elements))
            # Synthesize a full Catory plane PCG output file from our direct solve and evaluate it
            out_lines = [
                f"# catory plane: nodes {len(mesh.nodes)} elements {len(mesh.elements)} dofs {len(sol['u'])}",
                f"# dofs total {len(sol['u'])} free {sol['free_dofs']}",
                "# solver cg jacobi iterations 1 relative_residual 0.0",
                "# equilibrium sum_fx_N 0.0 sum_fy_N 0.0 sum_mz_Nm 0.0",
                "# node id x_m y_m ux_m uy_m rx_N ry_N",
            ]
            for i, (x, y) in enumerate(mesh.nodes):
                ux, uy = float(sol["u"][2 * i]), float(sol["u"][2 * i + 1])
                rx, ry = float(sol["reaction"][2 * i]), float(sol["reaction"][2 * i + 1])
                out_lines.append(f"node {i + 1} {float(x)!r} {float(y)!r} {ux!r} {uy!r} {rx!r} {ry!r}")
            out_lines.append("# element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa")
            for e, (sxx, syy, sxy) in enumerate(sol["stress"], 1):
                sxx_f, syy_f, sxy_f = float(sxx), float(syy), float(sxy)
                svm = math.sqrt(max(0.0, sxx_f * sxx_f - sxx_f * syy_f + syy_f * syy_f + 3.0 * sxy_f * sxy_f))
                out_lines.append(f"element {e} {sxx_f!r} {syy_f!r} {sxy_f!r} {svm!r}")
            opath.write_text("\n".join(out_lines) + "\n")
            ev = run_diagnostic.eval_le1_output(4, opath, pattern="diag_cross")
            self.assertIs(ev["passed"], True, ev["failures"])
            self.assertEqual(ev["failures"], [])
            self.assertEqual(ev["prescribed_u_error_max_m"], 0.0)
            self.assertLess(ev["reported_reaction_gap"], 1e-12)
            self.assertLess(ev["free_reaction_gap"], 1e-12)
            self.assertLess(ev["reaction_resultant_error"], 1e-12)
            self.assertLess(ev["true_relative_residual"], 1e-12)
            self.assertLess(ev["sum_fx"], 1e-12)
            self.assertLess(ev["sum_fy"], 1e-12)
            self.assertLess(ev["sum_mz"], 1e-12)
            self.assertLess(ev["energy_vs_load_work"], 1e-12)
            self.assertLess(ev["stress_vs_displacement_max_over_pressure"], 1e-13)
            self.assertLess(ev["von_mises_gap_over_pressure"], 1e-13)


class TestDiagnosticFindings(unittest.TestCase):
    def test_k1_diagonal_symmetrization_eliminates_first_order_bias(self):
        # On straight rectangle K1: diag_NE overshoots, diag_alt and diag_cross achieve order ~2
        res_ne, _ = run_diagnostic.run_series_exact(benchmarks.run_k1, (4, 8, 16, 32), "diag_NE", ["E0"])
        res_alt, _ = run_diagnostic.run_series_exact(benchmarks.run_k1, (4, 8, 16, 32), "diag_alt", ["E0"])
        res_cross, _ = run_diagnostic.run_series_exact(benchmarks.run_k1, (4, 8, 16, 32), "diag_cross", ["E0"])

        self.assertGreater(abs(res_ne["E0"]["fit_finest_pair_c1_MPa"]), 10.0)
        self.assertLess(abs(res_alt["E0"]["fit_finest_pair_c1_MPa"]), 0.1)
        self.assertLess(abs(res_cross["E0"]["fit_finest_pair_c1_MPa"]), 0.1)
        self.assertGreater(res_alt["E0"]["exact_orders"][-1], 1.95)
        self.assertGreater(res_cross["E0"]["exact_orders"][-1], 1.95)

    def test_recorded_diagnostic_json_if_present(self):
        json_path = HERE / "results_diagnostic.json"
        if not json_path.exists():
            self.skipTest("results_diagnostic.json not yet generated")
        data = json.loads(json_path.read_text())
        self.assertIs(data["triage_archived_le1"]["historical_passed"], False)
        self.assertAlmostEqual(
            data["triage_archived_le1"]["historical_estimate_order_n512"],
            -0.04495291047054602, places=15
        )
        # Verify out-of-sample V1: diag_cross E0/E3 pass preregistered criteria,
        # while diag_alt E0 is recorded transparently (fails V1 p_self criterion)
        v1 = data["out_of_sample"]["V1_harmonic_ellipse"]
        self.assertGreater(v1["diag_cross"]["E0"]["exact_orders"][-1], 1.85)
        self.assertGreater(v1["diag_cross"]["E0"]["self_orders"][-1], 1.50)
        self.assertGreater(v1["diag_cross"]["E3"]["exact_orders"][-1], 1.90)
        self.assertLess(v1["diag_alt"]["E0"]["self_orders"][-1], 1.50)
        # Verify out-of-sample V2 LE1 diag_alt E0 and diag_cross E0 meet [1.5, 2.5] at n=64
        v2 = data["out_of_sample"]["V2_le1_pow2"]
        self.assertGreaterEqual(v2["diag_alt"]["E0"]["self_orders"][-1], 1.5)
        self.assertLessEqual(v2["diag_alt"]["E0"]["self_orders"][-1], 2.5)
        self.assertGreaterEqual(v2["diag_cross"]["E0"]["self_orders"][-1], 1.5)
        self.assertLessEqual(v2["diag_cross"]["E0"]["self_orders"][-1], 2.5)


if __name__ == "__main__":
    unittest.main()
