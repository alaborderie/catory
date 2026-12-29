#!/usr/bin/env python3
"""Light tests for compare_archives.py: no solver, GPU, build, lock, network,
campaign or temporary file.  Mutations stay in memory and SHA-256 is verified
on exact bytes before any parsing or analysis."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_archives as CA  # noqa: E402


NY8 = HERE / "results" / "ny8-hybrid.json"
NY16 = HERE / "results" / "ny16-hybrid.json"
OPERATOR = PHASE5 / "operator" / "results" / "ny128.json"
GPU_OPERATOR = PHASE5 / "gpu" / "results" / "ny128.json"
PARALLEL_512 = PHASE5 / "parallel" / "results" / "ny512-parallel-traced.json"
SCRIPT = str(HERE / "compare_archives.py")


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw8, cls.raw16 = NY8.read_bytes(), NY16.read_bytes()
        cls.ny8 = CA._parse_archive(cls.raw8, "ny8")
        cls.ny16 = CA._parse_archive(cls.raw16, "ny16")

    def fresh(self):
        return copy.deepcopy(self.ny8), copy.deepcopy(self.ny16)

    def reject(self, mutate8=None, mutate16=None, needle=None):
        doc8, doc16 = self.fresh()
        if mutate8:
            mutate8(doc8)
        if mutate16:
            mutate16(doc16)
        report = CA._verify_documents(doc8, doc16)
        self.assertFalse(report["passed"], "mutation was accepted")
        if needle:
            self.assertIn(needle, "\n".join(report["failures"]), report["failures"])
        return report


class TestPositive(Fixture):
    def test_real_bytes_pass_with_exact_sha_and_vram_unknown(self):
        report = CA.verify_bytes(self.raw8, self.raw16)
        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual(report["classification"], {"ny8": "hybrid_pcg_f64", "ny16": "hybrid_pcg_f64"})
        self.assertFalse(report["speedup_claimed"])
        self.assertEqual(report["timing_verdict"], "not_a_speedup_comparison_single_run_per_archive")
        self.assertEqual(report["archive_sha256"]["ny8"]["verified"], CA.PINNED_SHA256[8])
        self.assertEqual(report["archive_sha256"]["ny16"]["verified"], CA.PINNED_SHA256[16])
        for key, free, iterations, calls in (("8", 303, 173, 174), ("16", 1119, 369, 370)):
            details = report["cases"][key]
            self.assertEqual(details["counts"]["free_dofs"], free)
            self.assertEqual(details["iterations"]["cpu_reference"], iterations)
            self.assertEqual(details["iterations"]["operator_calls"], calls)
            copies = details["copy_costs_and_storage"]
            self.assertEqual(copies["buffer_count"], 2)
            self.assertFalse(copies["device_local"])
            self.assertIsNone(copies["vram_global_bytes"])
            self.assertFalse(copies["vram_global_measured"])
            self.assertNotIn("vram_allocated_bytes", copies)
            self.assertEqual(copies["transfer_timing_kind"], "host_mapped_memory_copy_not_pcie_dma")
            self.assertFalse(details["repetitions"]["recorded"])
        self.assertEqual(report["cases"]["8"]["copy_costs_and_storage"]["total_transfer_bytes"], 851904)
        self.assertEqual(report["cases"]["16"]["copy_costs_and_storage"]["total_transfer_bytes"], 6642240)
        excluded = "\n".join(str(item) for item in report["excluded_scopes"])
        self.assertIn("ny128", excluded)
        self.assertIn("ny512", excluded)
        limits = "\n".join(report["limits"])
        self.assertIn("device_local", limits)
        self.assertIn("VRAM is unknown", limits)

    def test_cli_human_json_and_errors(self):
        human = subprocess.run([sys.executable, "-B", SCRIPT], capture_output=True, text=True)
        self.assertEqual(human.returncode, 0, human.stderr)
        self.assertIn("PASS:", human.stdout)
        self.assertIn("no speedup claim", human.stdout)
        self.assertIn("global VRAM unknown", human.stdout)
        payload = subprocess.run([sys.executable, "-B", SCRIPT, "--json"], capture_output=True, text=True)
        self.assertEqual(payload.returncode, 0, payload.stderr)
        parsed = json.loads(payload.stdout)
        self.assertTrue(parsed["passed"])
        self.assertFalse(parsed["speedup_claimed"])
        swapped = subprocess.run([sys.executable, "-B", SCRIPT, str(NY16), str(NY8)],
                                 capture_output=True, text=True)
        self.assertEqual(swapped.returncode, 2)
        self.assertIn("SHA-256 mismatch", swapped.stdout)
        missing = subprocess.run([sys.executable, "-B", SCRIPT, "/nonexistent/catory-ny8.json", str(NY16)],
                                 capture_output=True, text=True)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("cannot read archive", missing.stderr)


class TestShaBytesAndDiscovery(Fixture):
    def test_sha_checked_before_any_parse_or_analysis(self):
        mutated = self.raw8.replace(b'"free_dofs": 303', b'"free_dofs": 304', 1)
        self.assertNotEqual(mutated, self.raw8)
        report = CA.verify_bytes(mutated, self.raw16)
        self.assertFalse(report["passed"])
        self.assertIn("SHA-256 mismatch", "\n".join(report["failures"]))
        malformed = CA.verify_bytes(b"not json", self.raw16)
        self.assertFalse(malformed["passed"])
        self.assertIn("SHA-256 mismatch", "\n".join(malformed["failures"]))
        self.assertNotIn("invalid JSON", "\n".join(malformed["failures"]))
        for raw8, raw16, needle in (
            (self.raw16, self.raw8, "ny8: archive SHA-256 mismatch"),
            (self.raw8, self.raw8, "ny16: archive SHA-256 mismatch"),
            (self.raw16, self.raw16, "ny8: archive SHA-256 mismatch"),
        ):
            rejected = CA.verify_bytes(raw8, raw16)
            self.assertFalse(rejected["passed"])
            self.assertIn(needle, "\n".join(rejected["failures"]))
        self.assertFalse(hasattr(CA, "verify_archives"))

    def test_strict_json_parsing_in_memory_and_classification(self):
        for text in (b'{"x": NaN}', b'{"x": Infinity}', b'{"a": 1, "a": 2}', b"[]"):
            with self.subTest(text=text):
                with self.assertRaises(CA.ArchiveError):
                    CA._parse_archive(text, "memory")
        for path, expected in ((OPERATOR, "pkx_operator_only"),
                               (GPU_OPERATOR, "pkx_operator_only"),
                               (PARALLEL_512, "parallel_blood_solver_ny512")):
            doc = CA._parse_archive(path.read_bytes(), path.name)
            self.assertEqual(CA.classify_archive(doc), expected)
            report = CA.verify_bytes(path.read_bytes(), self.raw16)
            self.assertFalse(report["passed"])
            self.assertIn("SHA-256 mismatch", "\n".join(report["failures"]))

    def test_permutation_rejected_structurally_and_by_bytes(self):
        self.assertTrue(CA.verify_bytes(self.raw8, self.raw16)["passed"])
        self.assertFalse(CA.verify_bytes(self.raw16, self.raw8)["passed"])
        self.assertFalse(CA._verify_documents(copy.deepcopy(self.ny16), copy.deepcopy(self.ny8))["passed"])


class TestStructuralMutations(Fixture):
    def test_case_geometry_counts_rhs_energy_witnesses(self):
        def witness_x(d):
            d["cases"][0]["hybrid_candidate"]["result"]["verification"]["witnesses"]["center"]["x_m"] = 1.1
        def witness_exact(d):
            d["cases"][0]["cpu_reference"]["result"]["verification"]["witnesses"]["right_top"]["exact_uy_m"] = 0.0
        def witness_node(d):
            d["cases"][0]["cpu_reference"]["result"]["verification"]["witnesses"]["left_mid"]["node_id"] = 2
        def rhs_and_norm_doubled(d):
            for side in ("cpu_reference", "hybrid_candidate"):
                ver = d["cases"][0][side]["result"]["verification"]
                ver["rhs_free_norm_N"] *= 2.0
                ver["independent_true_residual_norm_N"] *= 2.0
        mutations = (
            ("counts", lambda d: d["cases"][0]["counts"].__setitem__("free_dofs", 304), "counts mismatch"),
            ("nnz1", lambda d: d["cases"][0]["counts"].__setitem__("nnz", 1), "counts mismatch"),
            ("ny", lambda d: d["cases"][0].__setitem__("ny", 9), "case.ny"),
            ("architecture", lambda d: d.__setitem__("architecture", "gpu_f32"), "other_architecture"),
            ("witness_x", witness_x, "witness center.x_m"),
            ("witness_exact", witness_exact, "right_top.exact_uy_m"),
            ("witness_node", witness_node, "left_mid.node_id"),
            ("rhs_norm_doubled", rhs_and_norm_doubled, "rhs_free_norm_N disagrees"),
            ("reaction", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"]["reactions"].__setitem__("rx_middle_N", 1.0), "reaction rx_middle_N"),
            ("balance", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"]["balance"].__setitem__("total_fy_N", 1.0), "balance total_fy_N"),
            ("energy_ratio", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"].__setitem__("strain_energy_J", d["cases"][0]["cpu_reference"]["result"]["verification"]["strain_energy_J"] * 1.01), "strain_energy_over_exact"),
            ("missing_witness", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"]["witnesses"].pop("center"), "witness set mismatch"),
        )
        for name, mutate, needle in mutations:
            with self.subTest(name=name):
                self.reject(mutate8=mutate, needle=needle)
        self.reject(mutate8=rhs_and_norm_doubled, mutate16=rhs_and_norm_doubled,
                    needle="rhs_free_norm_N disagrees")

    def test_precision_thresholds_residuals_iterations_gaps(self):
        mutations = (
            ("shader", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["device"].__setitem__("shader_float64", False), "shaderFloat64"),
            ("device_local", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["device"]["memory"].__setitem__("memory_type_device_local", True), "device-local"),
            ("full_gpu_root", lambda d: d["hybrid_split"].__setitem__("full_gpu", True), "hybrid_split full_gpu"),
            ("full_gpu_result", lambda d: d["cases"][0]["hybrid_candidate"]["result"].__setitem__("full_gpu", True), "hybrid full_gpu"),
            ("speedup_root", lambda d: d.__setitem__("speedup_claimed", True), "speedup key"),
            ("speedup_nested", lambda d: d["cases"][0]["comparison"].__setitem__("speedup", 2.0), "speedup key"),
            ("accept", lambda d: d["cases"][0]["cpu_reference"]["result"].__setitem__("accept", 1e-9), "PCG accept"),
            ("target", lambda d: d["cases"][0]["hybrid_candidate"]["result"].__setitem__("target", 6e-11), "PCG target"),
            ("solver_above", lambda d: d["cases"][0]["hybrid_candidate"]["result"].__setitem__("solver_true_relative_residual", 2e-10), "solver_true_relative_residual exceeds"),
            ("norm_only", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"].__setitem__("independent_true_residual_norm_N", d["cases"][0]["cpu_reference"]["result"]["verification"]["independent_true_residual_norm_N"] * 1.5), "not norm/rhs_free_norm"),
            ("independent_above", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["verification"].__setitem__("independent_true_relative_residual", 2e-10), "independent_true_relative_residual exceeds"),
            ("check_false", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["verification"]["checks"].__setitem__("work_equals_twice_energy", False), "verification check not true"),
            ("verification_failed", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"].__setitem__("passed", False), "verification.passed"),
            ("pass_true", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["passes"][-1].__setitem__("true_relative_residual", d["cases"][0]["hybrid_candidate"]["result"]["passes"][-1]["true_relative_residual"] * 1.1), "final pass true residual"),
            ("iterations", lambda d: d["cases"][0]["hybrid_candidate"]["result"].__setitem__("iterations", d["cases"][0]["hybrid_candidate"]["result"]["iterations"] + 1), "iteration counts differ"),
            ("calls", lambda d: d["cases"][0]["cpu_reference"]["result"].__setitem__("operator_calls", d["cases"][0]["cpu_reference"]["result"]["operator_calls"] + 1), "operator_calls != iterations + 1"),
            ("pass_status", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["passes"][-1].__setitem__("status", "restart"), "final pass status"),
        )
        for name, mutate, needle in mutations:
            with self.subTest(name=name):
                self.reject(mutate8=mutate, needle=needle)

    def test_solution_gaps_rel_gap_and_sha_u(self):
        def rel_gap(d):
            d["cases"][0]["comparison"]["witness_gaps"]["center"]["rel_gap"] = 1e-3
        def u_rel(d):
            d["cases"][0]["comparison"]["u_relative_l2"] = 2e-9
        mutations = (
            ("passed", lambda d: d["cases"][0]["comparison"].__setitem__("passed", False), "comparison.passed"),
            ("comp_check", lambda d: d["cases"][0]["comparison"]["checks"].__setitem__("energy_rel_gap_within_tol", False), "comparison check not true"),
            ("u_relative_l2", u_rel, "u_relative_l2 exceeds"),
            ("rel_gap", rel_gap, "center.rel_gap not reproducible"),
            ("energy_gap", lambda d: d["cases"][0]["comparison"].__setitem__("energy_rel_gap", 1e-12), "energy_rel_gap not reproducible"),
            ("work_gap", lambda d: d["cases"][0]["comparison"].__setitem__("work_rel_gap", 1e-12), "work_rel_gap not reproducible"),
            ("energy_value", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["verification"].__setitem__("strain_energy_J", d["cases"][0]["hybrid_candidate"]["result"]["verification"]["strain_energy_J"] * 1.001), "recomputed energy_rel_gap exceeds"),
            ("reaction_value", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"]["reactions"].__setitem__("rx_top_N", d["cases"][0]["cpu_reference"]["result"]["verification"]["reactions"]["rx_top_N"] + 0.01), "recomputed reaction gap exceeds"),
            ("witness_gap", lambda d: d["cases"][0]["comparison"]["witness_gaps"]["center"].__setitem__("abs_dux_m", 1e-3), "abs_dux_m not reproducible"),
            ("worst_mismatch", lambda d: d["cases"][0]["comparison"].__setitem__("worst_witness_rel_gap", 1e-3), "worst_witness_rel_gap inconsistent"),
            ("missing_gap_key", lambda d: d["cases"][0]["comparison"]["witness_gaps"].pop("center"), "witness gap keys mismatch"),
            ("sha_u_cpu", lambda d: d["cases"][0]["cpu_reference"]["result"]["verification"].__setitem__("u_raw_sha256", "xyz"), "u_raw_sha256 is not a lowercase SHA-256"),
            ("sha_u_hybrid_upper", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["verification"].__setitem__("u_raw_sha256", "A" * 64), "u_raw_sha256 is not a lowercase SHA-256"),
        )
        for name, mutate, needle in mutations:
            with self.subTest(name=name):
                self.reject(mutate8=mutate, needle=needle)

    def test_timing_nesting_copies_process_and_cross_archive(self):
        def omit_init(d):
            result = d["cases"][0]["hybrid_candidate"]["result"]
            result["timings_ns"]["total_ns"] = (
                result["transfers"]["init_ns"] + result["timings_ns"]["solve_total_ns"]
                + result["timings_ns"]["verify_ns"])
        def operator_below_copies(d):
            result = d["cases"][0]["hybrid_candidate"]["result"]
            tr = result["transfers"]
            result["timings_ns"]["operator_ns"] = tr["upload_ns"] + tr["submit_wall_ns"] + tr["readback_ns"] - 1
        mutations = (
            ("negative_transfer", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("upload_ns", -1), "upload_ns invalid"),
            ("negative_timing", lambda d: d["cases"][0]["cpu_reference"]["result"]["timings_ns"].__setitem__("verify_ns", -1), "verify_ns invalid"),
            ("missing_operator", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["timings_ns"].pop("operator_ns"), "operator_ns invalid"),
            ("absurd_total", lambda d: d["cases"][0]["cpu_reference"]["result"]["timings_ns"].__setitem__("total_ns", 1), "exceed outer timing"),
            ("omit_init", omit_init, "total_ns below init+solve_total+verify"),
            ("operator_below_copies", operator_below_copies, "operator_ns below upload+submit+readback"),
            ("wall_short", lambda d: d["cases"][0]["hybrid_candidate"]["process_cost"].__setitem__("wall_s", 0.01), "wall_s is shorter"),
            ("guarded_short", lambda d: d["cases"][0]["cpu_reference"]["process_cost"].__setitem__("guarded_monotonic_s", 0.01), "guarded_monotonic_s shorter"),
            ("rss", lambda d: d["cases"][0]["hybrid_candidate"]["process_cost"].__setitem__("peak_rss_MiB", 1.0), "peak_rss_MiB inconsistent"),
            ("cpu_s", lambda d: d["cases"][0]["cpu_reference"]["process_cost"].__setitem__("user_s", 5.0), "cpu_s inconsistent"),
            ("transfer_count", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("h2d_transfers", d["cases"][0]["hybrid_candidate"]["result"]["transfers"]["h2d_transfers"] + 1), "h2d/d2h/dispatch counts"),
            ("transfer_bytes", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("h2d_bytes", d["cases"][0]["hybrid_candidate"]["result"]["transfers"]["h2d_bytes"] + 8), "transfer bytes differ"),
            ("total_bytes", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("total_transfer_bytes", d["cases"][0]["hybrid_candidate"]["result"]["transfers"]["total_transfer_bytes"] + 8), "total transfer accounting"),
            ("pcie_kind", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("transfer_timing_kind", "pcie_dma"), "host_mapped_memory_copy_not_pcie_dma"),
            ("simulated_transfer", lambda d: d["cases"][0]["hybrid_candidate"]["result"]["transfers"].__setitem__("simulated", True), "simulated=true"),
            ("cpu_transfers", lambda d: d["cases"][0]["cpu_reference"]["result"].__setitem__("transfers", {}), "CPU unexpectedly reports GPU transfers"),
            ("cpu_device", lambda d: d["cases"][0]["cpu_reference"]["result"].__setitem__("device", {"name": "fake"}), "CPU unexpectedly reports a GPU device"),
        )
        for name, mutate, needle in mutations:
            with self.subTest(name=name):
                self.reject(mutate8=mutate, needle=needle)
        self.reject(mutate16=lambda d: d["provenance"]["shader"].__setitem__("sha256", "0" * 64),
                    needle="cross: provenance differs")
        self.reject(mutate16=lambda d: d["host_platform"].__setitem__("python", "0.0"),
                    needle="cross: host_platform differs")
        self.reject(mutate16=lambda d: d["local_gpu_precheck"].__setitem__("device_id", 1),
                    needle="cross: local_gpu_precheck differs")
        self.reject(mutate8=lambda d: d["provenance"]["shader"].__setitem__("spirv_version", "1.6"),
                    needle="SPIR-V 1.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
