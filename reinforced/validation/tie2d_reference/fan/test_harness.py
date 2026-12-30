"""Pure offline unit tests for the Lot 6 fan CLI harness (no Blood execution)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import exact_eval  # noqa: E402
import geometry_cert  # noqa: E402
import harness  # noqa: E402


class ReplayOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.originals = {}
        for relative in (
            "linear_bounds/results.json",
            "fan/results.json",
            "fan_refined/results.json",
            "fan/data/fan.json",
            "shared_edge/results.json",
            "reference.json",
        ):
            copy = self.root / relative
            copy.parent.mkdir(parents=True, exist_ok=True)
            self.originals[copy] = (HERE.parent / relative).read_bytes()
            copy.write_bytes(self.originals[copy])

        self.mesh = self.root / "fan/data/fan.json"
        paths = patch.object(harness, "HERE", self.root / HERE.name)
        paths.start()
        self.addCleanup(paths.stop)
        mesh_path = patch.object(geometry_cert, "DATA_PATH", self.mesh)
        mesh_path.start()
        self.addCleanup(mesh_path.stop)
        self.assertEqual(set(harness.protected_paths()), set(self.originals))

    def assert_copies_unchanged(self) -> None:
        for copy, original in self.originals.items():
            self.assertEqual(copy.read_bytes(), original, str(copy))

    def assert_refused_before_work(self, target: str) -> None:
        for mode in ("--dry-run", "--solve"):
            with self.subTest(mode=mode, target=target):
                argv = ["harness.py", mode, "--out", target]
                with patch.object(sys, "argv", argv), patch.object(
                    geometry_cert, "load_fan"
                ) as first_step:
                    with self.assertRaisesRegex(harness.AuditError, "--out"):
                        harness.main()
                    first_step.assert_not_called()
                self.assert_copies_unchanged()

    def test_refuses_protected_out_before_work_in_both_modes(self) -> None:
        for copy in self.originals:
            folder = copy.parent
            link = folder / "link.json"
            link.symlink_to(copy)
            linked_dir = self.root / (folder.name + "-link")
            linked_dir.symlink_to(folder, target_is_directory=True)
            hard_link = folder / "hard.json"
            os.link(copy, hard_link)
            indirect = folder / "indirect.json"
            indirect.symlink_to(hard_link)
            for target in (
                str(copy),
                os.path.relpath(copy),
                str(folder / "missing" / ".." / copy.name),
                f"{folder}/..//./{folder.name}/{copy.name}",
                str(link),
                str(linked_dir / copy.name),
                str(hard_link),
                str(indirect),
            ):
                self.assert_refused_before_work(target)

    def test_refuses_dangling_symlink_to_absent_reference(self) -> None:
        reference = self.root / "reference.json"
        reference.unlink()
        del self.originals[reference]
        link = self.root / "dangling.json"
        link.symlink_to(reference)
        self.assert_refused_before_work(str(link))
        self.assertTrue(link.is_symlink())
        self.assertFalse(reference.exists())

    def test_dry_run_writes_distinct_replay(self) -> None:
        replay = self.root / "replay.json"
        argv = ["harness.py", "--dry-run", "--out", str(replay)]
        mesh = geometry_cert.load_fan(self.mesh)
        with patch.object(sys, "argv", argv), patch.object(
            geometry_cert, "load_fan", return_value=mesh
        ):
            harness.main()
        report = json.loads(replay.read_text(encoding="ascii"))
        self.assertEqual(report["status"], "dry_run_ok")
        self.assert_copies_unchanged()


class HarnessOfflineTests(unittest.TestCase):
    def test_display_binary_sanitizes_paths(self):
        in_repo = harness.REPO_ROOT / "reinforced/build/reinforced"
        self.assertEqual(harness.display_binary(in_repo), "reinforced/build/reinforced")
        external = Path("/tmp/custom_reinforced_bin")
        self.assertEqual(harness.display_binary(external), "<external>/custom_reinforced_bin")

    def test_parser_distinct_column_mapping(self):
        # Every column has a distinct value so any off-by-one slice fails immediately.
        text = (
            "# solver sparse_elastic_direct: synthetic\n"
            "concrete 0 0 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115\n"
            "steel 0 0 201 202 203 204 205 206 207 208 209 210 elastic 211 212 213\n"
            "node 0 0 301 302 303 304 305 306 307 308\n"
            "global 0 401 4577 2 0 405 406 407 408 409 410 411 412 413 414 415 416 417 418 419 420 421 422 423\n"
        )
        parsed = harness.parse_blood_stdout(text, 1, 1, 1)
        c = parsed["concrete"][0]
        self.assertEqual(c["area"], 101.0)
        self.assertEqual(c["thickness"], 102.0)
        self.assertEqual(c["volume"], 103.0)
        self.assertEqual(c["damage"], 110.0)
        self.assertEqual(c["energy_density"], 114.0)
        self.assertEqual(c["stored_energy"], 115.0)

        s = parsed["steel"][0]
        self.assertEqual(s["length"], 201.0)
        self.assertEqual(s["strain"], 202.0)
        self.assertEqual(s["stress"], 203.0)
        self.assertEqual(s["yield_stress"], 204.0)
        self.assertEqual(s["plastic_strain"], 205.0)
        self.assertEqual(s["alpha"], 206.0)
        self.assertEqual(s["dissipation"], 208.0)
        self.assertEqual(s["dissipation_step"], 209.0)
        self.assertEqual(s["regime"], "elastic")
        self.assertEqual(s["axial_force"], 211.0)
        self.assertEqual(s["segment_energy"], 212.0)
        self.assertEqual(s["segment_diss_step"], 213.0)

        n = parsed["node"][0]
        self.assertEqual((n["ux_str"], n["uy_str"]), ("301", "302"))
        self.assertEqual((n["ux"], n["uy"], n["fxc"], n["fyc"], n["fxs"], n["fys"], n["fx"], n["fy"]),
                         (301.0, 302.0, 303.0, 304.0, 305.0, 306.0, 307.0, 308.0))

        g = parsed["global_row"]
        self.assertEqual(g["u_bar"], 401.0)
        self.assertEqual(g["free_dofs"], 4577)
        self.assertEqual(g["iterations"], 2)
        self.assertEqual(g["predictor_used"], 0)
        self.assertEqual(g["residual_max"], 405.0)
        self.assertEqual(g["tangent_condensed"], 408.0)
        self.assertEqual(g["energy_concrete"], 409.0)
        self.assertEqual(g["energy_steel"], 410.0)
        self.assertEqual(g["energy_total"], 411.0)
        self.assertEqual(g["diss_total_cum"], 417.0)
        self.assertEqual(g["reaction_fixed_x"], 418.0)
        self.assertEqual(g["reaction_driven_x"], 419.0)
        self.assertEqual(g["reaction_fixed_y"], 420.0)
        self.assertEqual(g["reaction_driven_y"], 421.0)
        self.assertEqual(g["volume_concrete"], 422.0)
        self.assertEqual(g["volume_steel"], 423.0)

    def test_parser_rejects_missing_sparse_header_and_bad_rows(self):
        body = (
            "concrete 0 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n"
            "steel 0 0 1 2 3 4 5 6 7 8 9 10 elastic 11 12 13\n"
            "node 0 0 1 2 3 4 5 6 7 8\n"
            "global 0 4e-5 4577 1 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0.01176 0.00024\n"
        )
        with self.assertRaisesRegex(harness.AuditError, "sparse_elastic_direct"):
            harness.parse_blood_stdout(body, 1, 1, 1)
        header = "# solver sparse_elastic_direct: synthetic\n"
        with self.assertRaisesRegex(harness.AuditError, "concrete row width"):
            harness.parse_blood_stdout(header + "concrete 0 0 1 2\n", 1, 1, 1)
        dup_node = (
            header
            + "concrete 0 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n"
            + "steel 0 0 1 2 3 4 5 6 7 8 9 10 elastic 11 12 13\n"
            + "node 0 0 1 2 3 4 5 6 7 8\n"
            + "node 0 0 1 2 3 4 5 6 7 8\n"
        )
        with self.assertRaisesRegex(harness.AuditError, "duplicate node"):
            harness.parse_blood_stdout(dup_node, 1, 1, 1)

    def test_enclosure_block_matches_exact_eval_keys(self):
        X, Y, P, T, ux, uy = geometry_cert.load_fan()
        scale = exact_eval.U / Fraction(10**12)
        u_trial = [Fraction(v) * scale for v in ux]
        v_trial = [Fraction(v) * scale for v in uy]
        enc = exact_eval.enclose_raw_displacements(X, Y, P, T, u_trial, v_trial)
        block = harness.format_enclosure_block(enc, True)
        self.assertEqual(block["lo_outward_N"], enc["lo_outward"])
        self.assertEqual(block["hi_outward_N"], enc["hi_outward"])
        self.assertTrue(block["blood_compatible_with_enclosure"])
        self.assertLessEqual(block["Q_N"], 14730.34)

    def test_refusal_fault_table(self):
        names = [name for name, _ in harness.REFUSAL_FAULTS]
        self.assertEqual(
            names, ["dense_cap", "factor_limit_1kib", "omission_gap", "double_count"]
        )


if __name__ == "__main__":
    unittest.main()
