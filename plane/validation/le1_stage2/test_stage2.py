"""Tests of the stage-2 LE1 cross mesh and preregistered E0 verdict.

    python3 -m unittest discover -s validation/le1_stage2 -v
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stage2  # noqa: E402

RESULTS = HERE / "results.json"


def triangle_area(mesh, tri):
    (x1, y1), (x2, y2), (x3, y3) = (mesh.nodes[n] for n in tri)
    return ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 2.0


def total_area(mesh):
    return math.fsum(triangle_area(mesh, tri) for tri in mesh.elements)


class CrossMesh(unittest.TestCase):
    def test_boundary_nodes_lie_on_ellipses_and_axes(self):
        mesh = stage2.Stage2Mesh(5, pattern="diag_cross")
        for j in range(mesh.m + 1):
            for i, (a, b) in ((0, stage2.le1.INNER), (mesh.n, stage2.le1.OUTER)):
                x, y = mesh.nodes[mesh.node(i, j)]
                self.assertAlmostEqual((x / a) ** 2 + (y / b) ** 2, 1.0, delta=1e-14)
        self.assertEqual(mesh.nodes[mesh.node(0, 0)], (2.0, 0.0))
        self.assertTrue(all(mesh.nodes[mesh.node(i, mesh.m)][0] == 0.0
                            for i in range(mesh.n + 1)))
        self.assertTrue(all(mesh.nodes[mesh.node(i, 0)][1] == 0.0
                            for i in range(mesh.n + 1)))
        self.assertTrue(all(math.isfinite(v) for p in mesh.nodes for v in p))
        # Counts include one center node per cell and four triangles per cell.
        c = stage2.counts(5, "diag_cross")
        self.assertEqual(len(mesh.nodes), c["nodes"])
        self.assertEqual(len(mesh.elements), c["elements"])
        self.assertEqual((c["nodes"], c["elements"], c["dofs"], c["free_dofs"]),
                         (66 + 50, 200, 232, 220))

    def test_crossed_cells_partition_the_historical_mesh_area(self):
        for n in (4, 7):
            with self.subTest(n=n):
                historical = stage2.le1.Mesh(n)
                crossed = stage2.Stage2Mesh(n, pattern="diag_cross")
                self.assertGreater(total_area(crossed), 0.0)
                self.assertTrue(all(triangle_area(crossed, tri) > 0.0
                                    for tri in crossed.elements))
                self.assertAlmostEqual(total_area(crossed), total_area(historical),
                                       delta=1e-12 * total_area(historical))
                # The center node of cell (0, 0) is the average of its corners.
                center = crossed.nodes[crossed._center_id[(0, 0)]]
                corners = [crossed.nodes[crossed.node(i, j)]
                           for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
                self.assertEqual(center,
                                 (sum(p[0] for p in corners) / 4,
                                  sum(p[1] for p in corners) / 4))

    def test_loads_act_outwards_on_the_outer_arc_with_exact_resultant(self):
        mesh = stage2.Stage2Mesh(6, pattern="diag_cross")
        forces = stage2.le1.loads(mesh)
        self.assertEqual({n for n, _ in forces},
                         {mesh.node(mesh.n, j) for j in range(mesh.m + 1)})
        self.assertTrue(all(v >= 0 for v in forces.values()))
        for axis, expected in enumerate((10e6 * 0.1 * 2.75, 10e6 * 0.1 * 3.25)):
            total = math.fsum(v for (_, a), v in forces.items() if a == axis)
            self.assertAlmostEqual(total / expected, 1.0, delta=1e-14)

    def test_estimator_uses_all_four_triangles_of_each_cell(self):
        mesh = stage2.Stage2Mesh(4, pattern="diag_cross")
        stress = [(0.0, 0.0, 0.0)] * len(mesh.elements)
        for e, value in zip(mesh.cell_elements[(0, 0)], (1.0, 2.0, 3.0, 4.0)):
            stress[e] = (0.0, value, 0.0)
        for e, value in zip(mesh.cell_elements[(1, 0)], (5.0, 6.0, 7.0, 8.0)):
            stress[e] = (0.0, value, 0.0)
        estimates = stage2.estimates(mesh, stress)
        self.assertAlmostEqual(estimates["corner_cell"], 2.5, places=14)
        self.assertAlmostEqual(estimates["extrapolated"], 1.5 * 2.5 - 0.5 * 6.5, places=14)

    def test_estimator_is_exact_for_a_field_linear_across(self):
        mesh = stage2.Stage2Mesh(4, pattern="diag_cross")
        stress = [(0.0, 0.0, 0.0)] * len(mesh.elements)
        for i in range(2):
            value = 7.0 - 2.0 * (i + 0.5)
            for e in mesh.cell_elements[(i, 0)]:
                stress[e] = (0.0, value, 0.0)
        self.assertEqual(stage2.estimates(mesh, stress)["extrapolated"], 7.0)

    def test_historical_patterns_keep_their_counts_and_orientation(self):
        for pattern in ("diag_NE", "diag_alt"):
            with self.subTest(pattern=pattern):
                mesh = stage2.Stage2Mesh(4, pattern=pattern)
                reference = stage2.le1.Mesh(4)
                self.assertEqual(len(mesh.nodes), len(reference.nodes))
                self.assertEqual(len(mesh.elements), len(reference.elements))
                self.assertTrue(all(triangle_area(mesh, tri) > 0.0
                                    for tri in mesh.elements))
                self.assertAlmostEqual(total_area(mesh), total_area(reference), delta=1e-12)

    def test_too_coarse_mesh_and_unknown_pattern_are_refused(self):
        with self.assertRaises(ValueError):
            stage2.Stage2Mesh(1)
        with self.assertRaises(ValueError):
            stage2.Stage2Mesh(4, pattern="bad")

    def test_recorded_mesh_limits_fit_the_ten_million_cap(self):
        c = stage2.counts(512, "diag_cross")
        self.assertEqual((c["nodes"], c["elements"], c["dofs"], c["free_dofs"]),
                         (1_050_113, 2_097_152, 2_100_226, 2_099_200))
        self.assertLess(c["dofs"], stage2.MAX_DOFS)
        preflight = stage2.memory_preflight(512, "diag_cross")
        self.assertLessEqual(preflight["estimated_peak_mib"], stage2.MEMORY_CAP_MIB)


class RealSolver(unittest.TestCase):
    def test_cross_mesh_matches_independent_solver_at_n8(self):
        binary = stage2.bending.ROOT / "build" / "plane"
        if not binary.exists():
            self.skipTest("build/plane not built")
        levels = stage2.run_ladder(binary, [8], repeat=1, pattern="diag_cross",
                                   progress=False)
        check = stage2.crosscheck(levels, [8], pattern="diag_cross")
        self.assertTrue(check["passed"], check)
        self.assertLess(check["max_relative"], 1e-8)
        self.assertEqual(levels[0]["dofs"], stage2.counts(8, "diag_cross")["dofs"])
        self.assertEqual(levels[0]["pattern"], "diag_cross")

    def test_short_ladder_cli_is_incomplete_and_exits_nonzero(self):
        binary = stage2.bending.ROOT / "build" / "plane"
        if not binary.exists():
            self.skipTest("build/plane not built")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "short.json"
            done = subprocess.run(
                [sys.executable, str(HERE / "stage2.py"), "--n", "16", "32", "64",
                 "--json", str(output)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(done.returncode, 0, done.stderr)
            report = json.loads(output.read_text())
        self.assertIs(report["passed"], False)
        self.assertEqual(report["verdict"], "INCOMPLETE")
        self.assertTrue(any("incomplete ladder" in f for f in report["failures"]))
        self.assertTrue(any("cross-check missing" in f for f in report["failures"]))


class RecordedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RESULTS.exists():
            raise unittest.SkipTest("results.json not yet generated")
        cls.report = json.loads(RESULTS.read_text())

    def test_published_record_is_unchanged(self):
        # The two original binaries and their results belong to revision 993a1168.
        self.assertEqual(hashlib.sha256(RESULTS.read_bytes()).hexdigest(),
                         "6b02c60bf1ba277ee55def0fe5091be12754d87ebb45c6655eab1191c433583c")

    def test_common_case_and_honest_two_verdict_structure(self):
        report = self.report
        self.assertEqual(report["case"]["mesh_pattern"], "diag_cross")
        self.assertEqual(report["limits"]["estimate_order"],
                         list(stage2.le1.ORDER))
        self.assertEqual(report["case"]["reference_sigma_yy_D_Pa"],
                         stage2.le1.REFERENCE)
        self.assertEqual(report["control_diag_NE"]["source"],
                         "plane/validation/le1/replay.json")
        self.assertIs(report["control_diag_NE"]["passed"], False)
        self.assertIn("stock_binary", report)
        self.assertIn("raised_ceiling_binary", report)
        self.assertNotIn("passed", report)  # no single ambiguous verdict

    def test_stock_verdict_is_not_pass_missing_n512(self):
        stock = self.report["stock_binary"]
        self.assertEqual([r["n_across"] for r in stock["levels"]],
                         [4, 8, 16, 32, 64, 128, 256])
        self.assertIs(stock["passed"], False)
        self.assertIn("NOT PASS", stock["verdict"])
        self.assertEqual(stock["missing_levels"], [512])
        self.assertTrue(any("n = 512" in f for f in stock["failures"]))
        self.assertTrue(all(r["solver_binary_kind"] == "stock"
                            for r in stock["levels"]))
        self.assertTrue(all(r["solver_binary_sha256"] == stock["binary_sha256"]
                            for r in stock["levels"]))
        self.assertEqual(stock["binary_sha256"], stock["environment"]["solver_binary_sha256"])
        self.assertEqual(stock["source_sha256"],
                         stock["environment"]["solver_sources_sha256"])
        self.assertEqual(stage2.le1.verdict(stock["levels"]),
                         stock["available_levels_failures"])
        self.assertEqual(stock["n512_failure"]["exit_code"], 2)
        self.assertIn("1000000 nodes", stock["n512_failure"]["stderr"])

    def test_raised_verdict_recomputed_from_raw_numbers(self):
        raised = self.report["raised_ceiling_binary"]
        self.assertEqual([r["n_across"] for r in raised["levels"]],
                         list(stage2.LEVELS))
        failures = stage2.le1.verdict(raised["levels"])
        self.assertEqual(raised["failures"], failures)
        self.assertIs(raised["passed"], not failures)
        self.assertEqual(raised["verdict"], "PASS" if not failures else "FAIL")
        self.assertEqual(raised["fits_last_three"],
                         stage2.fit_last_three(raised["levels"]))
        self.assertTrue(all(r["solver_binary_kind"] == "raised_ceiling"
                            for r in raised["levels"]))
        self.assertTrue(all(r["solver_binary_sha256"] == raised["binary_sha256"]
                            for r in raised["levels"]))
        self.assertEqual(raised["environment"]["solver_sources_sha256"],
                         raised["source_sha256"])
        self.assertEqual(raised["environment"]["solver_binary_sha256"],
                         raised["binary_sha256"])
        self.assertNotEqual(raised["source_sha256"], raised["stock_source_sha256"])
        self.assertNotEqual(raised["binary_sha256"], raised["stock_binary_sha256"])
        self.assertEqual([(p["old"], p["new"]) for p in raised["patch"]], [
            ("const MAX_NODES: u64 = 1000000", "const MAX_NODES: u64 = 1200000"),
            ("const MAX_ELEMENTS: u64 = 2000000", "const MAX_ELEMENTS: u64 = 2400000"),
        ])
        self.assertEqual(raised["rebuild_script"],
                         "plane/validation/le1_stage2/rebuild_raised.py")
        self.assertEqual(raised["sidecar"]["suffix"], ".provenance.json")
        self.assertTrue(raised["sidecar"]["verified"])
        self.assertTrue(raised["crosscheck"]["passed"])
        self.assertLessEqual(raised["crosscheck"]["max_relative"], 1e-8)
        self.assertEqual([r["n"] for r in raised["crosscheck"]["levels"]],
                         [4, 8, 16, 32, 64])
        equivalence = raised["equivalence_with_stock_n_4_to_256"]
        self.assertTrue(equivalence["passed"])
        self.assertEqual(equivalence["max_relative_difference"], 0.0)
        assessed = stage2.assess(raised["levels"], raised["crosscheck"])
        self.assertIs(assessed["passed"], True)
        self.assertEqual(assessed["verdict"], "PASS")

    def test_incomplete_ladder_with_passing_crosscheck_is_not_pass(self):
        stock_levels = self.report["stock_binary"]["levels"]
        crosscheck_result = self.report["raised_ceiling_binary"]["crosscheck"]
        assessed = stage2.assess(stock_levels, crosscheck_result)
        self.assertIs(assessed["passed"], False)
        self.assertEqual(assessed["verdict"], "INCOMPLETE")
        self.assertTrue(any("incomplete ladder" in f for f in assessed["failures"]))
        short = [row for row in stock_levels if row["n_across"] in (16, 32, 64)]
        assessed_short = stage2.assess(short, None)
        self.assertIs(assessed_short["passed"], False)
        self.assertEqual(assessed_short["verdict"], "INCOMPLETE")
        self.assertTrue(any("incomplete ladder" in f for f in assessed_short["failures"]))
        self.assertTrue(any("cross-check missing" in f for f in assessed_short["failures"]))

    def test_corrupted_estimate_and_orders_are_refused(self):
        for key in ("sigma_yy_D_Pa", "sigma_yy_D_corner_cell_Pa", "error_vs_reference",
                    "corner_order", "estimate_order", "corner_limit_Pa"):
            with self.subTest(key=key):
                levels = json.loads(RESULTS.read_text())["raised_ceiling_binary"]["levels"]
                levels[-1][key] = 0.0
                self.assertTrue(any("inconsistent" in f
                                    for f in stage2.le1.verdict(levels)))


class RebuildScript(unittest.TestCase):
    def test_rebuild_raised_sidecar_and_stage2_verification(self):
        if not RESULTS.exists():
            self.skipTest("results.json not yet generated")
        blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
        if not Path(blood).exists():
            self.skipTest("blood compiler not available")
        raised = json.loads(RESULTS.read_text())["raised_ceiling_binary"]
        stock_hash = stage2.bending.sources_sha256()
        patched = stage2.apply_raised_patch()
        source_hash = stage2.bending.sources_sha256(
            replaced={"plane/src/input.blood": patched})
        with tempfile.TemporaryDirectory() as folder:
            binary_out = Path(folder) / "plane_raised"
            command = [sys.executable, str(HERE / "rebuild_raised.py"),
                       "--binary-out", str(binary_out)]
            # Only the original sources can reproduce the archived build.
            if stock_hash != raised["stock_source_sha256"]:
                command.append("--no-check-results")
            done = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            got = json.loads(done.stdout)
            binary_hash = hashlib.sha256(binary_out.read_bytes()).hexdigest()
            self.assertEqual(got["stock_source_sha256"], stock_hash)
            self.assertEqual(got["source_sha256"], source_hash)
            self.assertEqual(got["binary_sha256"], binary_hash)
            self.assertEqual(got["patched_input_sha256"], hashlib.sha256(patched).hexdigest())
            self.assertEqual([tuple(p) for p in got["patch"]],
                             [(p["old"], p["new"]) for p in raised["patch"]])
            self.assertTrue(got["sidecar_written"])
            sidecar = Path(str(binary_out) + stage2.SIDECAR_SUFFIX)
            self.assertTrue(sidecar.is_file())
            payload = json.loads(sidecar.read_text())
            self.assertEqual(payload["binary_sha256"], binary_hash)
            self.assertEqual(payload["source_sha256"], source_hash)
            self.assertEqual(payload["patch"], raised["patch"])
            env = stage2.binary_environment(binary_out)
            self.assertEqual(env["solver_sources_sha256"], source_hash)
            self.assertEqual(env["solver_binary_sha256"], binary_hash)
            self.assertEqual(env["binary_provenance"]["kind"], "raised_ceiling")
            self.assertTrue(env["binary_provenance"]["sidecar_verified"])

            unknown = Path(folder) / "unknown_plane"
            unknown.write_bytes(binary_out.read_bytes())
            unknown.chmod(0o755)
            with self.assertRaises(ValueError):
                stage2.binary_environment(unknown)
            refused = subprocess.run(
                [sys.executable, str(HERE / "stage2.py"), "--binary", str(unknown),
                 "--n", "4"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("sidecar", refused.stderr)
            bad_sidecar = Path(str(unknown) + stage2.SIDECAR_SUFFIX)
            bad_payload = dict(payload)
            bad_payload["binary_sha256"] = "0" * 64
            bad_sidecar.write_text(json.dumps(bad_payload))
            with self.assertRaises(ValueError):
                stage2.binary_environment(unknown)
            bad_sidecar.write_text(json.dumps({**payload, "patch": []}))
            with self.assertRaises(ValueError):
                stage2.binary_environment(unknown)


class ProbeClassification(unittest.TestCase):
    @staticmethod
    def _script(path, message):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\necho {json.dumps(message)} >&2\nexit 2\n")
        path.chmod(0o755)
        return path

    @staticmethod
    def _payload(binary, kind="raised_ceiling"):
        patched = stage2.apply_raised_patch()
        return {
            "binary_kind": kind,
            "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "source_sha256": stage2.bending.sources_sha256(
                replaced={"plane/src/input.blood": patched}),
            "stock_source_sha256": stage2.bending.sources_sha256(),
            "patched_input_sha256": hashlib.sha256(patched).hexdigest(),
            "patch": stage2.raised_patch(),
        }

    def test_stock_behavior_ignores_path_and_refuses_sidecar(self):
        with tempfile.TemporaryDirectory() as folder:
            stock = self._script(Path(folder) / "custom" / "plane",
                                 stage2.PROBE_STOCK_REFUSAL)
            env = stage2.binary_environment(stock)
            self.assertEqual(env["binary_provenance"]["kind"], "stock")
            self.assertEqual(env["binary_provenance"]["probe"], "ceiling_refused")
            self.assertEqual(env["solver_sources_sha256"],
                             stage2.bending.sources_sha256())
            sidecar = Path(str(stock) + stage2.SIDECAR_SUFFIX)
            sidecar.write_text(json.dumps(self._payload(stock)))
            with self.assertRaises(ValueError) as error:
                stage2.binary_environment(stock)
            self.assertIn("sidecar", str(error.exception))

    def test_raised_behavior_requires_agreeing_sidecar_whatever_path(self):
        with tempfile.TemporaryDirectory() as folder:
            raised = self._script(Path(folder) / "plane" / "build" / "plane",
                                  stage2.PROBE_RAISED_REFUSAL)
            with self.assertRaises(ValueError) as error:
                stage2.binary_environment(raised)
            self.assertIn("sidecar", str(error.exception))
            sidecar = Path(str(raised) + stage2.SIDECAR_SUFFIX)
            sidecar.write_text(json.dumps(self._payload(raised)))
            env = stage2.binary_environment(raised)
            self.assertEqual(env["binary_provenance"]["kind"], "raised_ceiling")
            self.assertEqual(env["binary_provenance"]["probe"], "ceiling_passed")
            self.assertTrue(env["binary_provenance"]["sidecar_verified"])
            self.assertEqual(env["solver_sources_sha256"],
                             self._payload(raised)["source_sha256"])
            sidecar.write_text(json.dumps(self._payload(raised, kind="stock")))
            with self.assertRaises(ValueError) as error:
                stage2.binary_environment(raised)
            self.assertIn("binary_kind", str(error.exception))
            unknown = self._script(Path(folder) / "unknown",
                                   "plane: something else")
            with self.assertRaises(ValueError) as error:
                stage2.binary_environment(unknown)
            self.assertIn("unrecognized binary behavior", str(error.exception))


if __name__ == "__main__":
    unittest.main()
