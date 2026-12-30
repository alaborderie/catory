"""Offline unit tests for the Lot 7 red-refined fan CLI harness (zero Blood calls)."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import exact_eval  # noqa: E402
import harness  # noqa: E402
import refinement_cert  # noqa: E402


class HarnessOfflineTests(unittest.TestCase):
    def test_display_binary_sanitizes_paths(self) -> None:
        inside = harness.REPO_ROOT / "reinforced/build/reinforced"
        self.assertEqual(harness.display_binary(inside), "reinforced/build/reinforced")
        outside = Path("/tmp/external-blood-bin")
        self.assertEqual(harness.display_binary(outside), "<external>/external-blood-bin")

    def test_provenance_gate_matches_archived_lot4_and_lot6(self) -> None:
        prov = harness.load_provenance()
        self.assertEqual(prov["lot4_results_sha256"], harness.LOT4_RESULTS_SHA256)
        self.assertEqual(prov["lot6_results_sha256"], harness.LOT6_RESULTS_SHA256)
        self.assertEqual(prov["lot6_stdout_sha256"], exact_eval.LOT6_RAW_STDOUT_SHA256)
        self.assertEqual(prov["lot6_enclosure_outward_N"], ["14701.740163", "14701.740164"])

    def test_parser_distinct_column_mapping(self) -> None:
        sample = "\n".join([
            "# solver sparse_elastic_direct: factor_limit_bytes=67108864",
            "concrete 0 0 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115",
            "steel 0 0 201 202 203 204 205 206 207 208 209 210 elastic 211 212 213",
            "node 0 0 301 302 303 304 305 306 307 308",
            "global 0 401 17993 1 0 405 406 407 408 409 410 411 412 413 414 415 416 417 418 419 420 421 422 423",
        ])
        parsed = harness.parse_blood_stdout(sample, n_nodes=1, n_elems=1, n_segs=1)
        c = parsed["concrete"][0]
        self.assertEqual(c["area"], 101.0)
        self.assertEqual(c["thickness"], 102.0)
        self.assertEqual(c["volume"], 103.0)
        self.assertEqual(c["damage"], 110.0)
        self.assertEqual(c["energy_density"], 114.0)
        self.assertEqual(c["stored_energy"], 115.0)
        s = parsed["steel"][0]
        self.assertEqual(s["length"], 201.0)
        self.assertEqual(s["stress"], 203.0)
        self.assertEqual(s["regime"], "elastic")
        self.assertEqual(s["axial_force"], 211.0)
        self.assertEqual(s["segment_energy"], 212.0)
        self.assertEqual(s["segment_diss_step"], 213.0)
        n = parsed["node"][0]
        self.assertEqual(n["ux_str"], "301")
        self.assertEqual(n["uy_str"], "302")
        self.assertEqual(n["fx"], 307.0)
        self.assertEqual(n["fy"], 308.0)
        g = parsed["global_row"]
        self.assertEqual(g["free_dofs"], 17993)
        self.assertEqual(g["residual_max"], 405.0)
        self.assertEqual(g["energy_total"], 411.0)
        self.assertEqual(g["diss_total_cum"], 417.0)
        self.assertEqual(g["reaction_fixed_x"], 418.0)
        self.assertEqual(g["reaction_driven_x"], 419.0)
        self.assertEqual(g["reaction_fixed_y"], 420.0)
        self.assertEqual(g["volume_concrete"], 422.0)
        self.assertEqual(g["volume_steel"], 423.0)

    def test_parser_rejects_bad_rows_and_missing_header(self) -> None:
        base = [
            "concrete 0 0 1 2 3 4 5 6 7 8 9 0 0 0 0 0 0",
            "steel 0 0 1 0 0 500e6 0 0 210e9 0 0 0 elastic 0 0 0",
            "node 0 0 0 0 0 0 0 0 0 0",
            "global 0 4e-5 1 1 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0.01 0.0002",
        ]
        with self.assertRaises(harness.AuditError):
            harness.parse_blood_stdout("\n".join(base), 1, 1, 1)
        with self.assertRaises(harness.AuditError):
            harness.parse_blood_stdout(
                "\n".join(["# solver sparse_elastic_direct: ok", *base, base[2]]), 1, 1, 1
            )

    def test_parse_coarse_nodes_and_factor_bytes(self) -> None:
        raw = "\n".join([
            "# header",
            "node 0 0 0.0 0.0 0 0 0 0 0 0",
            "node 0 1 1e-5 -2e-6 0 0 0 0 0 0",
        ])
        u, v = harness.parse_coarse_nodes_from_stdout(raw, 2)
        self.assertEqual(u, ["0.0", "1e-5"])
        self.assertEqual(v, ["0.0", "-2e-6"])
        self.assertEqual(
            harness.parse_factor_bytes_from_stderr(
                "reinforced: step 0: sparse elastic LDLt factor requires 14965832 bytes, exceeding limit 1024 bytes"
            ),
            14965832,
        )
        with self.assertRaises(harness.AuditError):
            harness.parse_factor_bytes_from_stderr("unrelated error")

    def test_enclosure_block_matches_exact_eval_keys(self) -> None:
        X0, Y0, P0, T0 = refinement_cert.load_coarse_fan()
        X, Y, P, T, _ = refinement_cert.refine_red(X0, Y0, P0, T0)
        # Affine uniaxial tension field: ux = (U / 0.8) * x, uy = -nu * (U / 0.8) * y
        raw_u = [Fraction(x, X) * exact_eval.U for x, _ in P]
        raw_v = [-exact_eval.NU * Fraction(y, X) * exact_eval.U for _, y in P]
        enc = exact_eval.enclose_raw_displacements(X, Y, P, T, raw_u, raw_v)
        block = harness.format_enclosure_block(enc, True, 0.0)
        self.assertEqual(block["lo_outward_N"], enc["lo_outward"])
        self.assertEqual(block["hi_outward_N"], "25200.000000")
        self.assertEqual(block["hi_outward_N"], enc["hi_outward"])
        self.assertTrue(block["steel_elastic"])
        self.assertTrue(block["blood_compatible_within_tol"])

    def test_refusal_fault_table(self) -> None:
        self.assertEqual(
            dict(harness.REFUSAL_FAULTS),
            {
                "dense_cap": 2,
                "factor_limit_1kib": 1,
                "omission_gap": 2,
                "double_count": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()
