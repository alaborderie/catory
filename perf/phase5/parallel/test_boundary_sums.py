#!/usr/bin/env python3
"""Lightweight tests for the boundary-only initial-reduction diagnostic.

No solver, build, lock, network, temporary file or global grid vector is used.
The archived report is read only for geometry counts; arithmetic inputs come
from the left/right boundary formulas and their global dof indices.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import boundary_sums as bs  # noqa: E402

NY512 = HERE / "results" / "ny512-parallel-traced.json"


class ArchivedNy512BoundarySums(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = bs.analyze_archive(NY512)
        cls.terms, cls.counts = bs.boundary_contributions(512)

    def test_archived_geometry_and_boundary_counts(self):
        geometry = self.report["geometry"]
        self.assertEqual(
            geometry["sha256"],
            "5700ee41b2be45d7cebcdecd44772ea0a5a9be727dc876c25c0a05863cd58ce5",
        )
        self.assertEqual(geometry["ny"], 512)
        self.assertEqual(geometry["nx"], 1024)
        self.assertEqual(geometry["nodes"], 525825)
        self.assertEqual(geometry["elements"], 1048576)
        self.assertEqual(geometry["dofs"], 1051650)
        self.assertEqual(geometry["free_dofs"], 1051647)

        boundary = self.report["boundary"]
        self.assertEqual(boundary["free_boundary_x_terms"], 1024)
        self.assertEqual(boundary["nonzero_boundary_terms"], 1023)
        self.assertEqual(boundary["zero_boundary_terms"], 1)
        self.assertEqual(boundary["left_terms"], 511)
        self.assertEqual(boundary["right_terms"], 513)
        self.assertEqual(boundary["total_zero_dofs"], 1051650 - 1023)
        self.assertEqual(boundary["omitted_zero_dofs"], 1051650 - 1024)
        self.assertEqual(boundary["total_zero_dofs"], 1050627)
        self.assertEqual(boundary["omitted_zero_dofs"], 1050626)
        self.assertEqual(
            boundary["total_zero_dofs"] - boundary["omitted_zero_dofs"],
            boundary["zero_boundary_terms"],
        )
        self.assertEqual(
            [item["global_dof"] for item in boundary["fixed_x_skipped"]],
            [524800, 1049600],
        )
        self.assertEqual(
            [item["j"] for item in boundary["fixed_x_skipped"]],
            [256, 512],
        )
        self.assertEqual(len(self.terms), 1024)
        self.assertEqual(
            sum(1 for term in self.terms if term.r != 0.0), 1023
        )
        zero_detail = boundary["zero_boundary_terms_detail"]
        self.assertEqual(len(zero_detail), 1)
        self.assertEqual(zero_detail[0]["edge"], "right")
        self.assertEqual(zero_detail[0]["j"], 256)
        self.assertEqual(zero_detail[0]["global_dof"], 526848)

    def test_global_indices_and_4096_blocks_are_not_compressed(self):
        dofs = [term.global_dof for term in self.terms]
        self.assertEqual(dofs, sorted(dofs))
        self.assertEqual(len(set(dofs)), len(dofs))
        for term in self.terms:
            self.assertEqual(term.global_dof, 2 * term.node)
            self.assertEqual(term.global_dof % 2, 0)
            self.assertEqual(term.block, term.global_dof // 4096)
            self.assertIn(term.i, (0, 1024))
            self.assertTrue(0 <= term.j <= 512)

        # Row-major global order alternates left/right with stride 1025 nodes.
        self.assertEqual(dofs[:4], [0, 2048, 2050, 4098])
        self.assertEqual(dofs[-4:], [1047548, 1047550, 1049598, 1051648])
        self.assertEqual(self.terms[1].edge, "right")
        self.assertEqual(self.terms[1].block, 0)
        self.assertEqual(self.terms[3].global_dof, 4098)
        self.assertEqual(self.terms[3].block, 1)

        self.assertNotIn("nonzero_per_block", self.report["boundary"])
        per_block = self.report["boundary"]["kept_terms_per_block"]
        self.assertEqual(len(per_block), 257)
        self.assertEqual(sum(per_block), 1024)
        self.assertEqual(self.report["boundary"]["nonempty_blocks"], 257)
        self.assertEqual(per_block[0], 3)
        self.assertEqual(per_block[128], 3)
        self.assertEqual(per_block[256], 2)
        self.assertEqual(per_block[1], 4)
        midpoint_block = self.report["boundary"]["zero_boundary_terms_detail"][0][
            "block"
        ]
        self.assertEqual(midpoint_block, 128)
        nonzero_in_block = sum(
            1 for term in self.terms
            if term.block == midpoint_block and term.r != 0.0
        )
        self.assertEqual(per_block[midpoint_block], nonzero_in_block + 1)

    def test_source_diagonal_and_initial_terms_at_boundary(self):
        first = self.terms[0]
        self.assertEqual(first.global_dof, 0)
        self.assertEqual(first.edge, "left")
        self.assertEqual(first.r, 975.2909342447916)
        self.assertEqual(first.diagonal, 1557692307.6923075)
        self.assertEqual(first.inverse, 6.419753086419754e-10)
        self.assertEqual(first.p, 6.261126985275206e-07)
        self.assertEqual(first.rz_term, 0.0006106420386894332)

        last = self.terms[-1]
        self.assertEqual(last.global_dof, 1051648)
        self.assertEqual(last.edge, "right")
        self.assertEqual(last.r, 975.2909342447916)
        self.assertEqual(last.diagonal, 1557692307.6923075)
        self.assertEqual(last.p, 6.261126985275206e-07)

        midpoint = next(
            term for term in self.terms
            if term.edge == "right" and term.j == 256
        )
        self.assertEqual(midpoint.global_dof, 526848)
        self.assertEqual(midpoint.node, 263424)
        self.assertEqual(midpoint.i, 1024)
        self.assertEqual(midpoint.block, 128)
        self.assertEqual(midpoint.r, 0.0)
        self.assertEqual(midpoint.p, 0.0)
        self.assertEqual(midpoint.rz_term, 0.0)
        self.assertEqual(midpoint.r.hex(), "0x0.0p+0")
        self.assertEqual(midpoint.p.hex(), "0x0.0p+0")
        self.assertEqual(midpoint.rz_term.hex(), "0x0.0p+0")

        interior = self.terms[2]
        self.assertEqual(interior.j, 1)
        self.assertEqual(interior.diagonal, 3115384615.384615)
        self.assertEqual(interior.inverse, 3.209876543209877e-10)
        self.assertEqual(
            {term.diagonal for term in self.terms},
            {1557692307.6923075, 3115384615.384615},
        )
        for term in self.terms:
            self.assertEqual(term.p, term.inverse * term.r)
            self.assertEqual(term.rz_term, term.r * term.p)
            self.assertGreater(term.diagonal, 0.0)
            self.assertGreater(term.inverse, 0.0)
            self.assertGreaterEqual(term.rz_term, 0.0)
            if term.r != 0.0:
                self.assertGreater(term.rz_term, 0.0)
        self.assertEqual(
            sum(1 for term in self.terms if term.rz_term == 0.0), 1
        )

    def test_bnorm_and_initial_rz_both_differ_bitwise(self):
        bnorm = self.report["bnorm"]
        self.assertTrue(bnorm["differs"])
        self.assertEqual(bnorm["sequential_hex"], "0x1.1964962791455p+15")
        self.assertEqual(bnorm["fixed_block_hex"], "0x1.1964962791452p+15")
        self.assertEqual(
            bnorm["sequential"], float.fromhex("0x1.1964962791455p+15")
        )
        self.assertEqual(
            bnorm["fixed_block"], float.fromhex("0x1.1964962791452p+15")
        )
        self.assertEqual(bnorm["fixed_block_minus_sequential"],
                         -2.1827872842550278e-11)
        self.assertEqual(bnorm["top_abs_r"], 1945.49560546875)

        rz = self.report["initial_rz"]
        self.assertTrue(rz["differs"])
        self.assertEqual(rz["sequential_hex"], "0x1.ab5ae002ee173p-2")
        self.assertEqual(rz["fixed_block_hex"], "0x1.ab5ae002ee16ep-2")
        self.assertEqual(
            rz["sequential"], float.fromhex("0x1.ab5ae002ee173p-2")
        )
        self.assertEqual(
            rz["fixed_block"], float.fromhex("0x1.ab5ae002ee16ep-2")
        )
        self.assertEqual(rz["fixed_block_minus_sequential"],
                         -2.7755575615628914e-16)
        self.assertEqual(
            rz["fixed_block_minus_sequential"], -5 * math.ulp(rz["sequential"])
        )
        self.assertEqual(
            bnorm["fixed_block_minus_sequential"],
            -3 * math.ulp(bnorm["sequential"]),
        )

    def test_fraction_fsum_references_and_error_ordering(self):
        bnorm_ref = self.report["bnorm"]["reference"]
        top = self.report["bnorm"]["top_abs_r"]
        square_terms = [
            (term.r / top) * (term.r / top) for term in self.terms
        ]
        exact_squares = sum(
            (Fraction.from_float(value) for value in square_terms),
            Fraction(0),
        )
        self.assertEqual(
            bnorm_ref["scaled_square_sum_fraction"],
            f"{exact_squares.numerator}/{exact_squares.denominator}",
        )
        self.assertEqual(
            bnorm_ref["math_fsum_scaled_square_sum"], math.fsum(square_terms)
        )
        self.assertEqual(
            bnorm_ref["math_fsum_norm"],
            top * math.sqrt(math.fsum(square_terms)),
        )
        self.assertTrue(all(value >= 0.0 for value in square_terms))
        self.assertGreaterEqual(min(square_terms), 0.0)
        self.assertEqual(sum(1 for value in square_terms if value == 0.0), 1)
        bnorm_errors = bnorm_ref["errors"]
        self.assertLess(
            Decimal(bnorm_errors["math_fsum"]["relative_error_decimal_100"]),
            Decimal(bnorm_errors["fixed_block"]["relative_error_decimal_100"]),
        )
        self.assertLess(
            Decimal(bnorm_errors["fixed_block"]["relative_error_decimal_100"]),
            Decimal(bnorm_errors["sequential"]["relative_error_decimal_100"]),
        )

        rz_ref = self.report["initial_rz"]["reference"]
        rz_terms = [term.rz_term for term in self.terms]
        self.assertTrue(all(value >= 0.0 for value in rz_terms))
        self.assertEqual(sum(1 for value in rz_terms if value == 0.0), 1)
        exact_rz = sum(
            (Fraction.from_float(value) for value in rz_terms),
            Fraction(0),
        )
        self.assertEqual(
            rz_ref["exact_fraction"],
            f"{exact_rz.numerator}/{exact_rz.denominator}",
        )
        self.assertEqual(rz_ref["math_fsum"], math.fsum(rz_terms))
        rz_errors = rz_ref["errors"]
        self.assertLess(
            Decimal(rz_errors["math_fsum"]["relative_error_decimal_100"]),
            Decimal(rz_errors["sequential"]["relative_error_decimal_100"]),
        )
        self.assertLess(
            Decimal(rz_errors["sequential"]["relative_error_decimal_100"]),
            Decimal(rz_errors["fixed_block"]["relative_error_decimal_100"]),
        )
        # The fixed block order is not uniformly more accurate than sequential.
        self.assertLess(
            Decimal(bnorm_errors["fixed_block"]["relative_error_decimal_100"]),
            Decimal(bnorm_errors["sequential"]["relative_error_decimal_100"]),
        )
        self.assertLess(
            Decimal(rz_errors["sequential"]["relative_error_decimal_100"]),
            Decimal(rz_errors["fixed_block"]["relative_error_decimal_100"]),
        )

    def test_report_proof_limits_and_json_serialization(self):
        self.assertFalse(self.report["proof"]["grid_vector_allocated"])
        self.assertFalse(self.report["proof"]["operator_or_iteration_run"])
        self.assertTrue(self.report["proof"]["global_indices_preserved"])
        self.assertEqual(
            self.report["proof"]["block_assignment"],
            "global_dof // 4096",
        )
        self.assertEqual(len(self.report["limits"]), 4)
        self.assertTrue(any(
            "does not attribute" in limit for limit in self.report["limits"]
        ))
        self.assertIn("non_negativity", self.report["proof"])
        self.assertIn("kept_zero_term", self.report["proof"])
        text = "\n".join(bs.format_report(self.report))
        self.assertIn("differs=True", text)
        self.assertIn(
            "boundary free=1024 nonzero=1023 zero_kept=1", text
        )
        self.assertIn("omitted_zero=1050626 total_zero=1050627", text)
        self.assertIn(
            "kept right j=256 global_dof=526848 has r=p=r*p=+0.0", text
        )
        self.assertEqual(
            self.report["proof"]["kept_zero_term"],
            "right j=256 global_dof=526848: r=p=r*p=+0.0",
        )
        self.assertIn(
            "right j=256 global_dof=526848", self.report["proof"]["basis"]
        )
        self.assertIn("all norm squares and r*p are >= +0.0", text)
        self.assertIn("global x-dofs preserved", text)
        self.assertIn("limit: source-level binary64 model", text)
        json.dumps(self.report)

    def test_proof_and_text_handle_absent_zero_detail(self):
        for mutate in ("empty", "missing"):
            report = json.loads(json.dumps(self.report))
            if mutate == "empty":
                report["boundary"]["zero_boundary_terms_detail"] = []
            else:
                report["boundary"].pop("zero_boundary_terms_detail")
            proof = bs._proof_report(report["boundary"])
            self.assertEqual(proof["kept_zero_term"], "none")
            self.assertIn("no kept zero boundary terms", proof["basis"])
            self.assertIn(
                "strictly positive for every kept term",
                proof["non_negativity"],
            )
            json.dumps(proof)
            text = "\n".join(bs.format_report(report))
            self.assertIn("no kept zero boundary terms", text)
            self.assertNotIn("j=256", text)
            self.assertNotIn("526848", text)

    def test_report_paths_and_errors_hide_private_paths(self):
        geometry = self.report["geometry"]
        self.assertEqual(
            geometry["path"], "results/ny512-parallel-traced.json"
        )
        self.assertFalse(Path(geometry["path"]).is_absolute())
        text = "\n".join(bs.format_report(self.report))
        payload = json.dumps(self.report)
        for output in (text, payload):
            self.assertNotIn("/home/", output)
            self.assertNotIn(str(HERE), output)
        private_report = "/private/secret/missing.json"
        self.assertEqual(bs.display_path(private_report), "missing.json")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = bs.main(["--report", private_report])
        self.assertEqual(code, 2)
        message = stderr.getvalue()
        self.assertIn("missing.json", message)
        self.assertNotIn("private", message)
        self.assertNotIn("secret", message)
        self.assertNotIn("/home/", message)
        with self.assertRaises(ValueError) as caught:
            bs.load_archived_geometry(private_report)
        self.assertNotIn("private", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception))
        self.assertNotIn("/home/", str(caught.exception))


class ArchivedRealGeometryBoundarySums(unittest.TestCase):
    EXPECTED = {
        128: (
            "d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67",
            "0x1.17d75f26c9241p+16",
            "0x1.17d75f26c9242p+16",
            "0x1.a9732cfabb85ap+0",
            "0x1.a9732cfabb85cp+0",
        ),
        256: (
            "71b50c4b602cf1b9a7e6dad6edf34256f2948302449115e4dce34b73953c9414",
            "0x1.8d3803fa7dbadp+15",
            "0x1.8d3803fa7dbacp+15",
            "0x1.aab922111e8d2p-1",
            "0x1.aab922111e8d5p-1",
        ),
        512: (
            "5700ee41b2be45d7cebcdecd44772ea0a5a9be727dc876c25c0a05863cd58ce5",
            "0x1.1964962791455p+15",
            "0x1.1964962791452p+15",
            "0x1.ab5ae002ee173p-2",
            "0x1.ab5ae002ee16ep-2",
        ),
    }

    def test_real_archives_counts_blocks_and_sums(self):
        for ny, expected in self.EXPECTED.items():
            with self.subTest(ny=ny):
                sha, bseq, bfix, rseq, rfix = expected
                report = bs.analyze_archive(
                    HERE / "results" / f"ny{ny}-parallel-traced.json"
                )
                geometry = report["geometry"]
                self.assertEqual(geometry["sha256"], sha)
                self.assertEqual(geometry["ny"], ny)
                self.assertEqual(geometry["nx"], 2 * ny)
                self.assertEqual(geometry["nodes"], (2 * ny + 1) * (ny + 1))
                self.assertEqual(geometry["elements"], 4 * ny * ny)
                self.assertEqual(geometry["dofs"], 2 * geometry["nodes"])
                self.assertEqual(geometry["free_dofs"], geometry["dofs"] - 3)

                boundary = report["boundary"]
                self.assertEqual(boundary["free_boundary_x_terms"], 2 * ny)
                self.assertEqual(boundary["nonzero_boundary_terms"], 2 * ny - 1)
                self.assertEqual(boundary["zero_boundary_terms"], 1)
                self.assertEqual(boundary["left_terms"], ny - 1)
                self.assertEqual(boundary["right_terms"], ny + 1)
                self.assertNotIn("nonzero_per_block", boundary)
                kept = boundary["kept_terms_per_block"]
                block_count = (geometry["dofs"] + 4095) // 4096
                self.assertEqual(len(kept), block_count)
                self.assertEqual(sum(kept), 2 * ny)
                self.assertEqual(
                    boundary["nonempty_blocks"],
                    sum(1 for value in kept if value),
                )

                detail = boundary["zero_boundary_terms_detail"]
                self.assertEqual(len(detail), 1)
                zero = detail[0]
                node = (ny // 2) * (2 * ny + 1) + 2 * ny
                dof = 2 * node
                self.assertEqual(zero["edge"], "right")
                self.assertEqual(zero["j"], ny // 2)
                self.assertEqual(zero["node"], node)
                self.assertEqual(zero["global_dof"], dof)
                self.assertEqual(zero["block"], dof // 4096)
                self.assertEqual(zero["r"], 0.0)
                self.assertEqual(zero["p"], 0.0)
                self.assertEqual(zero["rz_term"], 0.0)
                nonzero_per_block = [0] * block_count
                for term in report["boundary_terms"]:
                    if term["r"] != 0.0:
                        nonzero_per_block[term["block"]] += 1
                self.assertEqual(
                    kept[zero["block"]],
                    nonzero_per_block[zero["block"]] + 1,
                )
                for block_index, count in enumerate(kept):
                    if block_index != zero["block"]:
                        self.assertEqual(count, nonzero_per_block[block_index])

                bnorm = report["bnorm"]
                rz = report["initial_rz"]
                self.assertEqual(bnorm["sequential_hex"], bseq)
                self.assertEqual(bnorm["fixed_block_hex"], bfix)
                self.assertEqual(rz["sequential_hex"], rseq)
                self.assertEqual(rz["fixed_block_hex"], rfix)
                self.assertTrue(bnorm["differs"])
                self.assertTrue(rz["differs"])

                label = f"right j={ny // 2} global_dof={dof}"
                text = "\n".join(bs.format_report(report))
                self.assertIn(
                    f"kept {label} has r=p=r*p=+0.0", text
                )
                self.assertEqual(
                    report["proof"]["kept_zero_term"],
                    f"{label}: r=p=r*p=+0.0",
                )
                self.assertIn(label, report["proof"]["basis"])
                self.assertIn(label, report["proof"]["non_negativity"])
                payload = json.dumps(report)
                self.assertIn(label, payload)
                if ny != 512:
                    self.assertNotIn("j=256", text)
                    self.assertNotIn("526848", payload)


class BoundaryModelInvariants(unittest.TestCase):
    def test_single_block_small_geometry_has_no_reduction_split(self):
        small = bs.analyze_geometry(8)
        self.assertEqual(small["geometry"]["dofs"], 306)
        self.assertEqual(small["boundary"]["free_boundary_x_terms"], 16)
        self.assertEqual(small["boundary"]["nonzero_boundary_terms"], 15)
        self.assertEqual(small["boundary"]["zero_boundary_terms"], 1)
        self.assertEqual(small["boundary"]["nonempty_blocks"], 1)
        self.assertEqual(small["boundary"]["fixed_x_skipped"][0]["j"], 4)
        self.assertEqual(small["boundary"]["fixed_x_skipped"][1]["j"], 8)
        for name in ("bnorm", "initial_rz"):
            self.assertFalse(small[name]["differs"], name)
            self.assertEqual(
                small[name]["sequential"], small[name]["fixed_block"], name
            )
        self.assertEqual(
            small["bnorm"]["reference"]["errors"]["sequential"][
                "relative_error_decimal_100"
            ],
            small["bnorm"]["reference"]["errors"]["fixed_block"][
                "relative_error_decimal_100"
            ],
        )

    def test_invalid_geometry_is_rejected(self):
        for ny in (0, 1, 3, True, 512.0):
            with self.assertRaises(ValueError):
                bs.boundary_contributions(ny)
        geometry = bs.load_archived_geometry(NY512)
        broken = dict(geometry)
        broken["dofs"] += 2
        with self.assertRaises(ValueError):
            bs.analyze_geometry(512, broken)

    def test_fixed_block_sum_preserves_global_block_boundaries(self):
        # Two terms in different global blocks must be combined at block end,
        # even when they are adjacent in the sparse list.
        indexed = [(0, 2.0 ** 53), (4096, 1.0), (4097, 1.0)]
        self.assertEqual(bs._fixed_block_sum(indexed, 8192), 2.0 ** 53 + 2.0)
        one_block = [(0, 2.0 ** 53), (1, 1.0), (2, 1.0)]
        self.assertEqual(bs._fixed_block_sum(one_block, 8192), 2.0 ** 53)


if __name__ == "__main__":
    unittest.main()
