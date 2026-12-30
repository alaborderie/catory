"""Zero-solver synthetic witness and mutation tests for the LE1 output evaluator.

Tests check_le1_fields, streaming file-integrity validation (all 6 headers,
title counts, coordinates, von Mises, # equilibrium, --direct rejection without
modifying bending.py), numerical protocol verdicts (preserving measurements on
failure, including overflow safety), and CLI exit codes (0 / 1 / 2).
Runs in < 0.3 s with zero FEM solver calls.

    python3 -m unittest plane/validation/le1_diagnostic/test_evaluator.py -v
"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchmarks  # noqa: E402
import run_diagnostic  # noqa: E402
import solver  # noqa: E402


def _make_hydrostatic_witness(n=2, pattern="diag_cross", p0=10e6):
    """Exact analytical zero-solve witness on the elliptical LE1 mesh under
    uniform hydrostatic tension p0 on BOTH inner and outer arcs."""
    mesh = solver.elliptic_mesh(n, pattern=pattern)
    ndof = 2 * len(mesh.nodes)
    u = np.empty(ndof, dtype=np.float64)
    fac = (1.0 - benchmarks.POISSON) * p0 / benchmarks.YOUNG
    u[0::2] = fac * mesh.nodes[:, 0]
    u[1::2] = fac * mesh.nodes[:, 1]
    held_dofs = ({2 * mesh.node(i, mesh.m) for i in range(mesh.n + 1)}
                 | {2 * mesh.node(i, 0) + 1 for i in range(mesh.n + 1)})
    for d in held_dofs:
        u[d] = 0.0

    area, bx, by, _, stress, _ = solver.element_matrices_and_stresses(
        mesh, benchmarks.YOUNG, benchmarks.POISSON, benchmarks.THICKNESS, u=u
    )
    internal = np.zeros(ndof, dtype=np.float64)
    w = benchmarks.THICKNESS * area
    for k in range(3):
        nk = mesh.elements[:, k]
        np.add.at(internal, 2 * nk, w * (bx[:, k] * stress[:, 0] + by[:, k] * stress[:, 2]))
        np.add.at(internal, 2 * nk + 1, w * (by[:, k] * stress[:, 1] + bx[:, k] * stress[:, 2]))

    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    edges += [(mesh.node(0, j + 1), mesh.node(0, j)) for j in range(mesh.m)]
    forces = solver.consistent_edge_loads(
        mesh, edges, lambda x, y, nx, ny: (p0 * nx, p0 * ny), benchmarks.THICKNESS
    )
    reactions = internal - forces
    fx_ref = p0 * benchmarks.THICKNESS * (2.75 - 1.0)
    fy_ref = p0 * benchmarks.THICKNESS * (3.25 - 2.0)
    return mesh, u, reactions, stress, forces, held_dofs, fx_ref, fy_ref, p0


def _format_output(mesh, u, reactions, stress, free_dofs, *,
                   iterations=12, rel_res=1e-12, eq_sums=(0.0, 0.0, 0.0),
                   omit_headers=(), duplicate_headers=(),
                   solver_line_override=None, title_override=None,
                   dofs_total_override=None, dofs_free_override=None,
                   coord_override=None, vm_override=None,
                   node_id_override=None, bad_node_line=False):
    """Emit a full Catory plane PCG output file with all 6 standard headers."""
    title_line = title_override or (
        f"# catory plane: nodes {len(mesh.nodes)} elements {len(mesh.elements)} dofs {len(u)}"
    )
    dofs_line = (
        f"# dofs total {dofs_total_override if dofs_total_override is not None else len(u)} "
        f"free {dofs_free_override if dofs_free_override is not None else free_dofs}"
    )
    solver_line = solver_line_override or (
        f"# solver cg jacobi iterations {iterations} relative_residual {rel_res!r}"
    )
    eq_line = f"# equilibrium sum_fx_N {eq_sums[0]!r} sum_fy_N {eq_sums[1]!r} sum_mz_Nm {eq_sums[2]!r}"
    node_hdr = "# node id x_m y_m ux_m uy_m rx_N ry_N"
    elem_hdr = "# element id sxx_Pa syy_Pa sxy_Pa von_mises_Pa"

    header_map = {
        "title": title_line,
        "dofs": dofs_line,
        "solver": solver_line,
        "equilibrium": eq_line,
        "node": node_hdr,
        "element": elem_hdr,
    }
    lines = []
    for key in ("title", "dofs", "solver", "equilibrium", "node"):
        if key not in omit_headers:
            lines.append(header_map[key])
            if key in duplicate_headers:
                lines.append(header_map[key])

    for i, (x, y) in enumerate(mesh.nodes):
        if bad_node_line and i == 0:
            lines.append("node 1 2.0 0.0")
            continue
        nid = node_id_override.get(i, i + 1) if node_id_override else i + 1
        xf, yf = float(x), float(y)
        if coord_override and i in coord_override:
            xf, yf = coord_override[i]
        ux, uy = float(u[2 * i]), float(u[2 * i + 1])
        rx, ry = float(reactions[2 * i]), float(reactions[2 * i + 1])
        lines.append(f"node {nid} {xf!r} {yf!r} {ux!r} {uy!r} {rx!r} {ry!r}")

    if "element" not in omit_headers:
        lines.append(elem_hdr)
        if "element" in duplicate_headers:
            lines.append(elem_hdr)

    for e, (sxx, syy, sxy) in enumerate(stress, 1):
        sxx_f, syy_f, sxy_f = float(sxx), float(syy), float(sxy)
        svm = math.sqrt(max(0.0, sxx_f * sxx_f - sxx_f * syy_f + syy_f * syy_f + 3.0 * sxy_f * sxy_f))
        if vm_override and e in vm_override:
            svm = vm_override[e]
        lines.append(f"element {e} {sxx_f!r} {syy_f!r} {sxy_f!r} {svm!r}")
    return "\n".join(lines) + "\n"


class TestCheckLe1Fields(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            u=np.array([0.0, 0.1, 0.2, 0.0]),
            reactions=[-2.0, 0.0, 0.0, -3.0],
            internal=np.array([-2.0, 3.0, 2.0, -3.0]),
            forces=np.array([0.0, 3.0, 2.0, 0.0]),
            free=np.array([False, True, True, False]),
            meta=dict(dofs_total=4, dofs_free=2, iterations=2, relative_residual=1e-12),
            scale=4.0,
        )

    def test_witness_passes_cleanly(self):
        res = run_diagnostic.check_le1_fields(**self.data)
        self.assertEqual(res["failures"], [])
        self.assertEqual(res["prescribed_u_error_max_m"], 0.0)
        self.assertEqual(res["reported_reaction_gap"], 0.0)
        self.assertEqual(res["free_reaction_gap"], 0.0)

    def test_integrity_mutations_raise_value_error(self):
        meta = self.data["meta"]
        integrity_cases = [
            (dict(reactions=[-2.0, 0.0, 0.0, float("nan")]), "non-finite"),
            (dict(reactions=[0.0]), "shapes disagree"),
            (dict(meta={}), "DOF counts"),
            (dict(meta=dict(meta, dofs_free=3)), "DOF counts"),
            (dict(meta=dict(meta, dofs_total=3)), "DOF counts"),
            (dict(meta=dict(meta, iterations=-1)), "invalid solver diagnostics"),
            (dict(scale=0.0), "invalid force scale"),
        ]
        for change, pattern in integrity_cases:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, pattern):
                run_diagnostic.check_le1_fields(**{**self.data, **change})

    def test_protocol_mutations_preserve_measurements_and_fail(self):
        meta = self.data["meta"]
        protocol_cases = [
            ("zeroed support reactions", dict(reactions=[0.0] * 4), "reported_reaction_gap"),
            ("bad free reaction", dict(reactions=[-2.0, 1.0, 0.0, -3.0]), "free_reaction_gap"),
            ("nonzero prescribed u", dict(u=np.array([1e-9, 0.1, 0.2, 0.0])), "prescribed_u_error_max_m"),
            ("high solver residual", dict(meta=dict(meta, relative_residual=1e-6)), "solver_reported_residual"),
        ]
        for label, change, expected_key in protocol_cases:
            with self.subTest(label=label):
                res = run_diagnostic.check_le1_fields(**{**self.data, **change})
                self.assertTrue(any(expected_key in f for f in res["failures"]), res["failures"])
                self.assertTrue(math.isfinite(res["reported_reaction_gap"]))
                self.assertTrue(math.isfinite(res["free_reaction_gap"]))


class TestEvaluatePlaneOutputStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.witness = _make_hydrostatic_witness(n=2, pattern="diag_cross", p0=10e6)

    def _eval(self, text):
        mesh, _, _, _, forces, held_dofs, fx_ref, fy_ref, p0 = self.witness
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.txt"
            p.write_text(text)
            return run_diagnostic.evaluate_plane_output(
                mesh, forces, held_dofs, fx_ref, fy_ref, 3.25, p0, p, pattern="diag_cross"
            )

    def test_zero_solve_witness_passes_all_checks(self):
        mesh, u, reactions, stress, _, held_dofs, _, _, _ = self.witness
        text = _format_output(mesh, u, reactions, stress, len(u) - len(held_dofs))
        ev = self._eval(text)
        self.assertIs(ev["passed"], True, ev["failures"])
        self.assertEqual(ev["failures"], [])
        self.assertEqual(ev["prescribed_u_error_max_m"], 0.0)
        for key in (
            "reported_reaction_gap", "free_reaction_gap", "reaction_resultant_error",
            "true_relative_residual", "sum_fx", "sum_fy", "sum_mz",
            "reported_sum_fx", "reported_sum_fy", "reported_sum_mz",
            "energy_vs_load_work", "stress_vs_displacement_max_over_pressure",
            "von_mises_gap_over_pressure",
        ):
            self.assertLess(ev[key], 1e-13, key)

    def test_all_six_headers_missing_or_duplicated_raise_value_error(self):
        mesh, u, reactions, stress, _, held_dofs, _, _, _ = self.witness
        nfree = len(u) - len(held_dofs)
        for hdr in ("title", "dofs", "solver", "equilibrium", "node", "element"):
            with self.subTest(missing=hdr), self.assertRaisesRegex(ValueError, "missing required header"):
                self._eval(_format_output(mesh, u, reactions, stress, nfree, omit_headers=(hdr,)))
            with self.subTest(duplicate=hdr), self.assertRaisesRegex(ValueError, f"duplicate header.*{hdr}"):
                self._eval(_format_output(mesh, u, reactions, stress, nfree, duplicate_headers=(hdr,)))

    def test_file_integrity_mutations_raise_value_error_with_cause(self):
        mesh, u, reactions, stress, _, held_dofs, _, _, _ = self.witness
        nfree = len(u) - len(held_dofs)
        bad_files = [
            ("empty file", "", "missing required header"),
            ("direct ldlt header", _format_output(
                mesh, u, reactions, stress, nfree,
                solver_line_override="# solver ldlt rcm iterations 0 relative_residual 1e-15 factor_bytes 1024",
            ), "unsupported --direct"),
            ("title count mismatch", _format_output(
                mesh, u, reactions, stress, nfree,
                title_override=f"# catory plane: nodes {len(mesh.nodes) + 1} elements {len(mesh.elements)} dofs {len(u)}",
            ), "title counts"),
            ("wrong dofs_free", _format_output(
                mesh, u, reactions, stress, nfree, dofs_free_override=nfree + 1
            ), "DOF counts"),
            ("corrupted x_m", _format_output(
                mesh, u, reactions, stress, nfree,
                coord_override={0: (float(mesh.nodes[0, 0]) + 1e-6, float(mesh.nodes[0, 1]))},
            ), "coordinates"),
            ("corrupted y_m", _format_output(
                mesh, u, reactions, stress, nfree,
                coord_override={1: (float(mesh.nodes[1, 0]), float(mesh.nodes[1, 1]) + 1e-6)},
            ), "coordinates"),
            ("out of order node id", _format_output(
                mesh, u, reactions, stress, nfree, node_id_override={0: 2, 1: 1}
            ), "node id"),
            ("malformed node line", _format_output(
                mesh, u, reactions, stress, nfree, bad_node_line=True
            ), "malformed line"),
            ("negative von Mises", _format_output(
                mesh, u, reactions, stress, nfree, vm_override={1: -1.0}
            ), "negative von Mises"),
            ("NaN von Mises", _format_output(
                mesh, u, reactions, stress, nfree, vm_override={1: float("nan")}
            ), "non-finite"),
            ("truncated output", "\n".join(
                _format_output(mesh, u, reactions, stress, nfree).splitlines()[:-2]
            ) + "\n", "output dimensions"),
        ]
        for label, text, regex in bad_files:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, regex):
                self._eval(text)

    def test_numerical_failures_preserve_measurements_and_fail_verdict(self):
        mesh, u, reactions, stress, _, held_dofs, _, _, p0 = self.witness
        nfree = len(u) - len(held_dofs)

        # 1. Corrupted von Mises alone
        ev_vm = self._eval(_format_output(mesh, u, reactions, stress, nfree, vm_override={1: p0 * 1.01}))
        self.assertIs(ev_vm["passed"], False)
        self.assertAlmostEqual(ev_vm["von_mises_gap_over_pressure"], 0.01, places=6)
        self.assertTrue(any("von_mises_gap" in f for f in ev_vm["failures"]))

        # 2. Corrupted printed stress alone
        s_bad = stress.copy()
        s_bad[0, 1] *= 1.01
        ev_s = self._eval(_format_output(mesh, u, reactions, s_bad, nfree))
        self.assertIs(ev_s["passed"], False)
        self.assertTrue(any("stress_vs_displacement" in f for f in ev_s["failures"]))

        # 3. Corrupted free-DOF reaction alone
        r_bad = reactions.copy()
        free_dof = next(d for d in range(len(u)) if d not in held_dofs)
        r_bad[free_dof] += 1e4
        ev_fr = self._eval(_format_output(mesh, u, r_bad, stress, nfree))
        self.assertIs(ev_fr["passed"], False)
        self.assertTrue(any("free_reaction_gap" in f for f in ev_fr["failures"]))

        # 4. Zeroed reactions
        ev_r = self._eval(_format_output(mesh, u, np.zeros_like(reactions), stress, nfree))
        self.assertIs(ev_r["passed"], False)
        self.assertTrue(any("reported_reaction_gap" in f for f in ev_r["failures"]))
        self.assertTrue(any("reaction_resultant_error" in f for f in ev_r["failures"]))

        # 5. Corrupted # equilibrium header sum
        ev_eq = self._eval(_format_output(mesh, u, reactions, stress, nfree, eq_sums=(1e6, 0.0, 0.0)))
        self.assertIs(ev_eq["passed"], False)
        self.assertTrue(any("reported_sum_fx" in f for f in ev_eq["failures"]))

        # 6. Nonzero prescribed displacement
        u_bad = u.copy()
        u_bad[next(iter(held_dofs))] = 1e-7
        ev_bc = self._eval(_format_output(mesh, u_bad, reactions, stress, nfree))
        self.assertIs(ev_bc["passed"], False)
        self.assertAlmostEqual(ev_bc["prescribed_u_error_max_m"], 1e-7)
        self.assertTrue(any("prescribed_u_error_max_m" in f for f in ev_bc["failures"]))

        # 7. Perturbed free displacement (fails residual and energy_vs_load_work)
        u_pert = u.copy()
        u_pert[free_dof] *= 1.05
        ev_p = self._eval(_format_output(mesh, u_pert, reactions, stress, nfree))
        self.assertIs(ev_p["passed"], False)
        self.assertTrue(any("true_relative_residual" in f for f in ev_p["failures"]))
        self.assertTrue(any("energy_vs_load_work" in f for f in ev_p["failures"]))

        # 8. Non-positive work (u = 0)
        ev_zero = self._eval(_format_output(mesh, np.zeros_like(u), reactions, stress, nfree))
        self.assertIs(ev_zero["passed"], False)
        self.assertIsNone(ev_zero["energy_vs_load_work"])
        self.assertTrue(any("non-positive or non-finite load work" in f for f in ev_zero["failures"]))

        # 9. Extreme finite displacement causing stress^2 overflow still serializes JSON cleanly
        u_huge = u.copy()
        u_huge[free_dof] = 1e150
        ev_huge = self._eval(_format_output(mesh, u_huge, reactions, stress, nfree))
        self.assertIs(ev_huge["passed"], False)
        json.dumps(ev_huge, allow_nan=False)  # Must not raise ValueError on NaN/inf


class TestCliExitCodes(unittest.TestCase):
    def test_cli_exit_codes_1_numerical_2_integrity_2_missing_and_alt_alias(self):
        mesh = solver.elliptic_mesh(2, pattern="diag_cross")
        ndof = 2 * len(mesh.nodes)
        held_dofs = ({2 * mesh.node(i, mesh.m) for i in range(mesh.n + 1)}
                     | {2 * mesh.node(i, 0) + 1 for i in range(mesh.n + 1)})
        nfree = ndof - len(held_dofs)
        u = np.zeros(ndof)
        reactions = np.zeros(ndof)
        stress = np.zeros((len(mesh.elements), 3))

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Numerical failure -> exit 1 + JSON on stdout
            num_file = Path(tmp) / "num_fail.out"
            num_file.write_text(_format_output(mesh, u, reactions, stress, nfree))
            p1 = subprocess.run(
                [sys.executable, str(HERE / "run_diagnostic.py"),
                 "--eval-le1-model", "diag_cross", "2", str(num_file)],
                capture_output=True, text=True,
            )
            self.assertEqual(p1.returncode, 1, p1.stderr)
            payload = json.loads(p1.stdout)
            self.assertIs(payload["passed"], False)
            self.assertTrue(payload["failures"])
            self.assertIn("estimates_Pa", payload)

            # 2. Structural integrity failure -> exit 2 + empty stdout
            int_file = Path(tmp) / "int_fail.out"
            int_file.write_text(_format_output(
                mesh, u, reactions, stress, nfree, duplicate_headers=("dofs",)
            ))
            p2 = subprocess.run(
                [sys.executable, str(HERE / "run_diagnostic.py"),
                 "--eval-le1-model", "diag_cross", "2", str(int_file)],
                capture_output=True, text=True,
            )
            self.assertEqual(p2.returncode, 2)
            self.assertEqual(p2.stdout, "")
            self.assertIn("file integrity check failed", p2.stderr)

            # 3. Missing file (OSError) -> exit 2 + empty stdout
            p3 = subprocess.run(
                [sys.executable, str(HERE / "run_diagnostic.py"),
                 "--eval-le1-model", "diag_cross", "2", str(Path(tmp) / "does_not_exist.out")],
                capture_output=True, text=True,
            )
            self.assertEqual(p3.returncode, 2)
            self.assertEqual(p3.stdout, "")
            self.assertIn("file integrity check failed", p3.stderr)

            # 4. --eval-le1-alt alias on missing file -> exit 2
            p4 = subprocess.run(
                [sys.executable, str(HERE / "run_diagnostic.py"),
                 "--eval-le1-alt", "2", str(Path(tmp) / "does_not_exist.out")],
                capture_output=True, text=True,
            )
            self.assertEqual(p4.returncode, 2)
            self.assertEqual(p4.stdout, "")


if __name__ == "__main__":
    unittest.main()
