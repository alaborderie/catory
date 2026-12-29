#!/usr/bin/env python3
"""Lightweight synthetic tests for diagnostic_1024 (no solver, no build)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diagnostic_1024 as diagnostic  # noqa: E402

WITNESS_PATH = (
    HERE.parent / "scale" / "results" / "ny1024-trial-traced.json"
)


def _analytic_points(parsed):
    bending = diagnostic.bending
    rows_cols = {
        "left_mid": (1024 // 2, 0),
        "right_mid": (1024 // 2, 2048),
        "left_bottom": (0, 0),
        "right_top": (1024, 2048),
        "center": (1024 // 2, 2048 // 2),
    }
    points = {}
    worst = 0.0
    for name, (row, col) in rows_cols.items():
        x = bending.LENGTH * col / 2048
        y = bending.HEIGHT * (row / 1024 - 0.5)
        ux, uy = bending.exact_u(x, y)
        item = parsed["witnesses"][name]
        scale = max(abs(ux), abs(uy), 1e-12)
        gap_x = abs(item["ux_m"] - ux) / scale
        gap_y = abs(item["uy_m"] - uy) / scale
        gap = max(gap_x, gap_y)
        worst = max(worst, gap)
        points[name] = {
            "analytic_ux_m": ux,
            "analytic_uy_m": uy,
            "gap_ux": gap_x,
            "gap_uy": gap_y,
            "relative_gap": gap,
        }
    return {"max_relative_gap": worst, "points": points}


def _refresh_analytic(prototype):
    parsed = prototype["parsed_last"]
    analytic = _analytic_points(parsed)
    validation = prototype["validation_last"]
    validation["witness_analytic_max_relative_gap"] = analytic["max_relative_gap"]
    detail = validation["witness_analytic"]
    detail["max_relative_gap"] = analytic["max_relative_gap"]
    detail["points"] = copy.deepcopy(analytic["points"])
    within = analytic["max_relative_gap"] <= diagnostic.ANALYTIC_TOLERANCE
    detail["finite"] = True
    detail["within_tolerance"] = within
    detail["status"] = (
        "within_tolerance" if within else "above_tolerance_discrete_convergence"
    )
    validation["checks"]["witness_analytic_within_tolerance"] = within


def _refresh_ratios(prototype):
    parsed = prototype["parsed_last"]
    validation = prototype["validation_last"]
    paired = parsed["true_relative_residual_paired"]
    rounded = parsed["true_relative_residual_rounded"]
    validation["paired_over_rounded_ratio"] = (
        paired / rounded if rounded > 0.0 else None
    )
    validation["sqrt_square_difference_indicator"] = math.sqrt(
        abs(rounded * rounded - paired * paired)
    )


def _clean_prototype(witness):
    parsed_w = witness["parsed_last"]
    first_recursive = witness["passes_last"][0]["reported_relative_residual"]
    paired = 5.0e-11
    rounded = 5.1e-11
    difference = 1.1e-11
    header = {
        "mode": "pair", "ny": 1024, "nodes": 2_100_225,
        "elements": 4_194_304, "dofs": 4_200_450, "free": 4_200_447,
    }
    parsed = {
        "header": header,
        "iterations": 26_187,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "external_work_J": parsed_w["external_work_J"],
        "strain_energy_J": parsed_w["strain_energy_J"],
        "strain_energy_over_exact": parsed_w["strain_energy_over_exact"],
        "reaction": copy.deepcopy(parsed_w["reaction"]),
        "balance": copy.deepcopy(parsed_w["balance"]),
        "witnesses": copy.deepcopy(parsed_w["witnesses"]),
    }
    pass_entry = {
        "index": 1,
        "pass_iterations": 26_187,
        "total_iterations": 26_187,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "best_true_relative_residual": paired,
        "status": "accept",
    }
    sample = {
        "stdout_path": "/tmp/prototype.out",
        "stderr_path": "/tmp/prototype.err",
        "wall_s": 2000.0,
        "user_s": 1999.0,
        "system_s": 0.1,
        "cpu_s": 1999.1,
        "peak_rss_kib": 150_000,
        "peak_rss_MiB": round(150_000 / 1024.0, 1),
        "guarded_monotonic_s": 2000.001,
        "address_space_limit_bytes": diagnostic.EXPECTED_RLIMIT_AS_BYTES,
        "timeout_s": diagnostic.EXPECTED_TIMEOUT_S,
        "mode": "pair",
        "ny": 1024,
        "nodes": 2_100_225,
        "elements": 4_194_304,
        "dofs": 4_200_450,
        "free": 4_200_447,
        "iterations": 26_187,
        "reported_relative_residual": first_recursive,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": difference,
        "passes": [copy.deepcopy(pass_entry)],
        "setup_ns": 1000,
        "assembly_ns": 1000,
        "solve_ns": 2_000_000_000_000,
        "residual_ns": 1000,
        "write_ns": 1000,
        "total_ns": 2_000_000_004_000,
        "output_sha256": "a" * 64,
        "hard_guard": {
            "address_space_limit_bytes": diagnostic.EXPECTED_RLIMIT_AS_BYTES,
            "timeout_s": diagnostic.EXPECTED_TIMEOUT_S,
            "vector_count": 6,
            "allocated_vector_bytes": diagnostic.ALLOCATED_VECTOR_BYTES,
            "estimated_peak_bytes": diagnostic.EXPECTED_ESTIMATE_BYTES,
            "required_bytes": diagnostic.EXPECTED_REQUIRED_BYTES,
            "safety_factor": diagnostic.SAFETY_FACTOR,
            "reserve_bytes": diagnostic.RESERVE_BYTES,
            "timeout_reference_ny": 256,
            "timeout_safety_factor": 8.0,
            "timeout_base_s": 120.0,
            "timeout_max_s": 43200.0,
        },
    }
    analytic = _analytic_points(parsed)
    detail = {
        "max_relative_gap": analytic["max_relative_gap"],
        "finite": True,
        "required_for_acceptance": True,
        "tolerance_enforced": True,
        "tolerance": diagnostic.ANALYTIC_TOLERANCE,
        "within_tolerance": True,
        "status": "within_tolerance",
        "criterion": "required_acceptance_finite_relative_gap",
        "points": copy.deepcopy(analytic["points"]),
    }
    validation = {
        "checks": {
            name: True for name in sorted(diagnostic.PROTOTYPE_REQUIRED_CHECKS)
        },
        "failures": [],
        "passed": True,
        "witness_analytic": detail,
        "witness_analytic_max_relative_gap": analytic["max_relative_gap"],
        "witness_analytic_finite": True,
        "witness_analytic_required_for_acceptance": True,
        "paired_over_rounded_ratio": paired / rounded,
        "sqrt_square_difference_indicator": math.sqrt(
            abs(rounded * rounded - paired * paired)
        ),
    }
    preflight = copy.deepcopy(witness["preflight"])
    preflight.update({
        "effective_available_bytes": 17_575_616_512,
        "estimated_peak_bytes": diagnostic.EXPECTED_ESTIMATE_BYTES,
        "allocated_vector_bytes": diagnostic.ALLOCATED_VECTOR_BYTES,
        "safety_factor": diagnostic.SAFETY_FACTOR,
        "reserve_bytes": diagnostic.RESERVE_BYTES,
        "required_bytes": diagnostic.EXPECTED_REQUIRED_BYTES,
        "margin_bytes": (
            17_575_616_512 - diagnostic.EXPECTED_REQUIRED_BYTES),
        "margin_ok": True,
        "swap_excluded": True,
        "estimate_basis": (
            "6 length-dof f64 vectors (201621600 bytes) + 33554432 bytes "
            "runtime base; no parser or matrix"),
        "refused": False,
    })
    build_preflight = copy.deepcopy(witness["build_preflight"])
    build_preflight.update({
        "effective_available_bytes": 17_575_616_512,
        "estimated_peak_bytes": diagnostic.BUILD_ESTIMATE_BYTES,
        "safety_factor": diagnostic.SAFETY_FACTOR,
        "reserve_bytes": diagnostic.RESERVE_BYTES,
        "required_bytes": diagnostic.BUILD_EXPECTED_REQUIRED_BYTES,
        "margin_bytes": (
            17_575_616_512 - diagnostic.BUILD_EXPECTED_REQUIRED_BYTES),
        "margin_ok": True,
        "swap_excluded": True,
        "refused": False,
    })
    build_preflight.pop("allocated_vector_bytes", None)
    return {
        "completed": True,
        "preflight": preflight,
        "build_preflight": build_preflight,
        "sample": sample,
        "parsed_last": parsed,
        "passes_last": [copy.deepcopy(pass_entry)],
        "validation_last": validation,
    }


def _set_residuals(prototype, *, reported=None, paired=None, rounded=None,
                   difference=None):
    parsed = prototype["parsed_last"]
    sample = prototype["sample"]
    entry = prototype["passes_last"][0]
    changes = {}
    if reported is not None:
        changes["reported_relative_residual"] = reported
    if paired is not None:
        changes["true_relative_residual_paired"] = paired
    if rounded is not None:
        changes["true_relative_residual_rounded"] = rounded
    if difference is not None:
        changes["residual_difference_relative"] = difference
    for key, value in changes.items():
        parsed[key] = value
        sample[key] = value
        entry[key] = value
    entry["best_true_relative_residual"] = parsed[
        "true_relative_residual_paired"]
    sample["passes"] = [copy.deepcopy(entry)]
    _refresh_ratios(prototype)


def _set_iterations(prototype, iterations):
    parsed = prototype["parsed_last"]
    sample = prototype["sample"]
    entry = prototype["passes_last"][0]
    parsed["iterations"] = iterations
    sample["iterations"] = iterations
    entry["pass_iterations"] = iterations
    entry["total_iterations"] = iterations
    sample["passes"] = [copy.deepcopy(entry)]


def _set_time(prototype, *, wall=None, guarded=None, solve_ns=None,
              total_ns=None):
    sample = prototype["sample"]
    if wall is not None:
        sample["wall_s"] = wall
    if guarded is not None:
        sample["guarded_monotonic_s"] = guarded
    if solve_ns is not None:
        sample["solve_ns"] = solve_ns
        phases = sum(sample[key] for key in (
            "setup_ns", "assembly_ns", "solve_ns",
            "residual_ns", "write_ns",
        ))
        sample["total_ns"] = max(sample["total_ns"], phases)
    if total_ns is not None:
        sample["total_ns"] = total_ns


class Diagnostic1024(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = WITNESS_PATH.read_bytes()
        cls.witness_sha = hashlib.sha256(data).hexdigest()
        cls.witness = json.loads(data.decode("utf-8"))

    def setUp(self):
        self.prototype = _clean_prototype(self.witness)

    def assertNeverAuthorizes(self, result):
        self.assertIs(result["authorizes_10m"], False)
        self.assertIs(result["automatic_10m_authorization"], False)
        json.dumps(result, allow_nan=False)

    def test_historical_witness_sha_and_clean_prototype(self):
        self.assertEqual(self.witness_sha,
                         "a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10")
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertNeverAuthorizes(result)
        self.assertTrue(result["passed"], result["failures"])
        self.assertEqual(result["failures"], [])
        self.assertFalse(result["pause_required"], result["pause_triggers"])
        self.assertEqual(result["decision"],
                         "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY")
        self.assertEqual(diagnostic.WITNESS_CANONICAL_SHA256,
                         "f0e3b3d3bd0a5bb466da2af706ca5661cac3c77d2cd33cf2dde63c7f25057cc1")
        self.assertEqual(diagnostic.canonical_json_sha256(self.witness),
                         diagnostic.WITNESS_CANONICAL_SHA256)
        self.assertTrue(result["criteria"]["witness_archived"]["ok"])
        self.assertTrue(result["criteria"]["prototype_block"]["ok"])
        self.assertTrue(result["criteria"]["acceptance"]["ok"])
        self.assertTrue(result["criteria"]["analytic"]["ok"])
        self.assertTrue(result["criteria"]["balance_and_reactions"]["ok"])
        self.assertTrue(result["criteria"]["points_vs_witness"]["ok"])
        self.assertAlmostEqual(
            result["criteria"]["analytic"]["witness"]["max_relative_gap"],
            0.00012108342635529583, places=15)
        self.assertLessEqual(
            result["criteria"]["analytic"]["prototype"]["max_relative_gap"],
            diagnostic.ANALYTIC_TOLERANCE)
        self.assertLessEqual(
            result["criteria"]["balance_and_reactions"]["prototype"]
            ["max_normalized"], 1e-8)
        info = result["criteria"]["iterations_vs_witness"]
        self.assertEqual(info["prototype_iterations"], 26187)
        self.assertEqual(info["witness_final_iterations"], 41363)
        self.assertEqual(info["additional_iterations_witness_minus_prototype"],
                         15176)
        self.assertEqual(info["witness_remaining_passes_iterations"],
                         [15169, 7])
        self.assertEqual(info["witness_remaining_iterations_sum"], 15176)
        self.assertEqual(
            result["criteria"]["points_vs_witness"]["max_relative_gap"], 0.0)

    def test_planned_guard_constants(self):
        self.assertEqual(diagnostic.ALLOCATED_VECTOR_BYTES, 201_621_600)
        self.assertEqual(diagnostic.EXPECTED_ESTIMATE_BYTES, 235_176_032)
        self.assertEqual(diagnostic.EXPECTED_REQUIRED_BYTES, 1_544_093_888)
        self.assertEqual(diagnostic.WITNESS_ALLOCATED_VECTOR_BYTES, 168_018_000)
        self.assertEqual(diagnostic.WITNESS_EXPECTED_ESTIMATE_BYTES,
                         201_572_432)
        self.assertEqual(diagnostic.WITNESS_EXPECTED_REQUIRED_BYTES,
                         1_476_886_688)
        self.assertEqual(diagnostic.BUILD_EXPECTED_REQUIRED_BYTES,
                         1_207_959_552)
        self.assertEqual(diagnostic.EXPECTED_RLIMIT_AS_BYTES, 1_074_921_856)
        self.assertEqual(diagnostic.EXPECTED_WITNESS_RLIMIT_AS_BYTES,
                         940_507_456)
        self.assertEqual(diagnostic.EXPECTED_TIMEOUT_S, 9918.674)
        self.assertEqual(diagnostic.TRACTION, 250_000.0)
        self.assertEqual(diagnostic.MOMENT_SCALE, diagnostic.bending.MOMENT)
        self.assertAlmostEqual(diagnostic.MOMENT_SCALE, 166_666.66666666666,
                               places=9)
        self.assertEqual(diagnostic.expected_counts_row()["free_dofs"],
                         4_200_447)

    def test_preflight_schema_exact_needs_and_rejections(self):
        prototype = _clean_prototype(self.witness)
        self.assertEqual(prototype["preflight"]["required_bytes"],
                         1_544_093_888)
        self.assertEqual(prototype["build_preflight"]["required_bytes"],
                         1_207_959_552)
        self.assertEqual(prototype["preflight"]["allocated_vector_bytes"],
                         201_621_600)
        self.assertEqual(
            prototype["sample"]["hard_guard"]["allocated_vector_bytes"],
            201_621_600)
        self.assertNotIn("allocated_vector_bytes",
                         prototype["build_preflight"])
        for key in ("host", "cgroup", "effective_available_bytes",
                    "estimated_peak_bytes", "safety_factor", "reserve_bytes",
                    "required_bytes", "margin_bytes", "margin_ok",
                    "swap_excluded", "estimate_basis"):
            self.assertIn(key, prototype["preflight"])
            self.assertIn(key, prototype["build_preflight"])
        for key in ("vector_count", "allocated_vector_bytes",
                    "estimated_peak_bytes", "required_bytes", "safety_factor",
                    "reserve_bytes", "timeout_reference_ny"):
            self.assertIn(key, prototype["sample"]["hard_guard"])

        # Inclusive limit: exactly enough memory is accepted for both
        # resolution and build preflights (margin_bytes == 0).
        prototype = _clean_prototype(self.witness)
        for section in ("preflight", "build_preflight"):
            block = prototype[section]
            block["effective_available_bytes"] = block["required_bytes"]
            block["margin_bytes"] = 0
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertTrue(result["criteria"]["prototype_block"]["ok"])

        # One byte below required_bytes is refused even with a consistent
        # negative margin.
        prototype = _clean_prototype(self.witness)
        block = prototype["preflight"]
        block["effective_available_bytes"] = block["required_bytes"] - 1
        block["margin_bytes"] = -1
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertFalse(result["passed"])
        self.assertEqual(result["decision"], "FAILED")

        mutations = [
            # Omissions of required fields.
            lambda p: p["preflight"].pop("required_bytes"),
            lambda p: p["preflight"].pop("estimated_peak_bytes"),
            lambda p: p["preflight"].pop("safety_factor"),
            lambda p: p["preflight"].pop("reserve_bytes"),
            lambda p: p["preflight"].pop("allocated_vector_bytes"),
            lambda p: p["build_preflight"].pop("required_bytes"),
            lambda p: p["build_preflight"].pop("estimated_peak_bytes"),
            lambda p: p["build_preflight"].pop("safety_factor"),
            lambda p: p["build_preflight"].pop("reserve_bytes"),
            lambda p: p["sample"]["hard_guard"].pop("allocated_vector_bytes"),
            lambda p: p["sample"]["hard_guard"].pop("required_bytes"),
            lambda p: p["sample"]["hard_guard"].pop("estimated_peak_bytes"),
            # required_bytes = 0 with an arithmetically consistent margin.
            lambda p: p["preflight"].update({
                "required_bytes": 0,
                "margin_bytes": p["preflight"][
                    "effective_available_bytes"],
            }),
            lambda p: p["build_preflight"].update({
                "required_bytes": 0,
                "margin_bytes": p["build_preflight"][
                    "effective_available_bytes"],
            }),
            lambda p: p["sample"]["hard_guard"].update({
                "required_bytes": 0,
            }),
            # Off-by-one or wrong formula needs with adjusted margins.
            lambda p: p["preflight"].update({
                "required_bytes": p["preflight"]["required_bytes"] + 1,
                "margin_bytes": p["preflight"]["margin_bytes"] - 1,
            }),
            lambda p: p["build_preflight"].update({
                "required_bytes": p["build_preflight"]["required_bytes"] - 1,
                "margin_bytes": p["build_preflight"]["margin_bytes"] + 1,
            }),
            lambda p: p["sample"]["hard_guard"].update({
                "required_bytes": p["sample"]["hard_guard"][
                    "required_bytes"] + 1,
            }),
            lambda p: p["preflight"].__setitem__(
                "estimated_peak_bytes",
                p["preflight"]["estimated_peak_bytes"] + 1),
            lambda p: p["build_preflight"].__setitem__(
                "estimated_peak_bytes",
                p["build_preflight"]["estimated_peak_bytes"] - 1),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "estimated_peak_bytes",
                p["sample"]["hard_guard"]["estimated_peak_bytes"] + 1),
            lambda p: p["preflight"].__setitem__("safety_factor", 1),
            lambda p: p["build_preflight"].__setitem__("reserve_bytes", 0),
            # allocated_vector_bytes omission, zero and wrong count.
            lambda p: p["preflight"].__setitem__(
                "allocated_vector_bytes", 0),
            lambda p: p["preflight"].__setitem__(
                "allocated_vector_bytes", 168_018_000),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "allocated_vector_bytes", 0),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "allocated_vector_bytes", 168_018_000),
            # Booleans are never accepted as byte counts or factors.
            lambda p: p["preflight"].__setitem__(
                "effective_available_bytes", True),
            lambda p: p["preflight"].__setitem__("required_bytes", True),
            lambda p: p["preflight"].__setitem__("margin_bytes", True),
            lambda p: p["preflight"].__setitem__(
                "estimated_peak_bytes", True),
            lambda p: p["preflight"].__setitem__(
                "allocated_vector_bytes", True),
            lambda p: p["preflight"].__setitem__("safety_factor", True),
            lambda p: p["preflight"].__setitem__("reserve_bytes", True),
            lambda p: p["build_preflight"].__setitem__(
                "required_bytes", True),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "allocated_vector_bytes", True),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(preflight_mutation=index):
                prototype = _clean_prototype(self.witness)
                mutate(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertTrue(result["pause_required"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        witness_mutations = [
            lambda w: w["preflight"].update({
                "required_bytes": 0,
                "margin_bytes": w["preflight"]["effective_available_bytes"],
            }),
            lambda w: w["build_preflight"].pop("required_bytes"),
            lambda w: w["preflight"].pop("allocated_vector_bytes"),
            lambda w: w["samples"][0]["hard_guard"].pop(
                "allocated_vector_bytes"),
            lambda w: w["preflight"].__setitem__("required_bytes", True),
        ]
        for index, mutate in enumerate(witness_mutations):
            with self.subTest(witness_preflight_mutation=index):
                witness = copy.deepcopy(self.witness)
                mutate(witness)
                result = diagnostic.evaluate_diagnostic(witness, self.prototype)
                self.assertFalse(result["passed"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

    def test_pause_true_residual_boundaries(self):
        _set_residuals(self.prototype, paired=8e-11, rounded=8e-11)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertNotIn("true_residual_above_8e-11", result["pause_triggers"])
        self.assertEqual(result["triggers"], [])
        self.assertNeverAuthorizes(result)

        _set_residuals(self.prototype, paired=math.nextafter(8e-11, math.inf),
                       rounded=8e-11)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("true_residual_above_8e-11", result["pause_triggers"])
        self.assertEqual(result["decision"], "PAUSE")
        self.assertTrue(result["pause_required"])
        self.assertNeverAuthorizes(result)

        self.prototype = _clean_prototype(self.witness)
        _set_residuals(self.prototype, paired=8e-11,
                       rounded=math.nextafter(8e-11, math.inf))
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertIn("true_residual_above_8e-11", result["pause_triggers"])
        self.assertTrue(result["passed"], result["failures"])

        self.prototype = _clean_prototype(self.witness)
        _set_residuals(self.prototype, paired=1e-10, rounded=8e-11)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("true_residual_above_8e-11", result["pause_triggers"])
        self.assertNotIn("check_failed", result["pause_triggers"])

        self.prototype = _clean_prototype(self.witness)
        _set_residuals(self.prototype,
                       paired=math.nextafter(1e-10, math.inf))
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertFalse(result["passed"])
        self.assertTrue(result["pause_required"])
        self.assertEqual(result["decision"], "FAILED")
        self.assertTrue(any("true_relative_residual_paired" in item
                            for item in result["failures"]))
        self.assertNeverAuthorizes(result)

        self.prototype = _clean_prototype(self.witness)
        _set_residuals(self.prototype,
                       rounded=math.nextafter(1e-10, math.inf))
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertFalse(result["passed"])
        self.assertTrue(any("true_relative_residual_rounded" in item
                            for item in result["failures"]))

    def test_pause_single_accept_pass_and_recursive_identity(self):
        _set_iterations(self.prototype, 26_186)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("not_single_accept_pass_at_26187_iterations",
                      result["pause_triggers"])
        self.assertEqual(result["decision"], "PAUSE")
        self.assertNeverAuthorizes(result)

        self.prototype = _clean_prototype(self.witness)
        entry = self.prototype["passes_last"][0]
        first = copy.deepcopy(entry)
        first.update({
            "index": 1, "status": "restart",
            "pass_iterations": 26_187, "total_iterations": 26_187,
        })
        second = copy.deepcopy(entry)
        second.update({
            "index": 2, "status": "accept",
            "pass_iterations": 1, "total_iterations": 26_188,
        })
        self.prototype["passes_last"] = [first, second]
        self.prototype["sample"]["passes"] = copy.deepcopy([first, second])
        self.prototype["sample"]["iterations"] = 26_188
        self.prototype["parsed_last"]["iterations"] = 26_188
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("not_single_accept_pass_at_26187_iterations",
                      result["pause_triggers"])
        self.assertEqual(result["decision"], "PAUSE")

        self.prototype = _clean_prototype(self.witness)
        original = self.prototype["passes_last"][0][
            "reported_relative_residual"]
        changed = math.nextafter(original, math.inf)
        _set_residuals(self.prototype, reported=changed)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertNotIn("not_single_accept_pass_at_26187_iterations",
                         result["pause_triggers"])
        self.assertIn("recursive_residual_not_witness_pass1",
                      result["pause_triggers"])
        self.assertEqual(result["decision"], "PAUSE")
        self.assertFalse(result["criteria"]["diagnostic_pause"]
                         ["recursive_matches_witness_pass1"])

    def test_pause_rss_and_time_exact_boundaries(self):
        self.prototype["sample"]["peak_rss_kib"] = 256_000
        self.prototype["sample"]["peak_rss_MiB"] = 250.0
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertNotIn("rss_above_256000_kib", result["pause_triggers"])
        self.assertEqual(result["criteria"]["diagnostic_pause"]
                         ["peak_rss_kib"], 256000)

        self.prototype["sample"]["peak_rss_kib"] = 256_001
        self.prototype["sample"]["peak_rss_MiB"] = 250.0
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("rss_above_256000_kib", result["pause_triggers"])
        self.assertEqual(result["decision"], "PAUSE")
        self.assertNeverAuthorizes(result)

        self.prototype = _clean_prototype(self.witness)
        _set_time(self.prototype, wall=3200.0, guarded=3200.0,
                  solve_ns=3_199_999_996_000)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertNotIn("time_above_3200_s", result["pause_triggers"])
        self.assertEqual(result["criteria"]["diagnostic_pause"]["max_time_s"],
                         3200.0)
        self.assertEqual(
            result["criteria"]["diagnostic_pause"]["time_values_s"]
            ["total_ns_over_1e9"], 3200.0)

        _set_time(self.prototype, wall=math.nextafter(3200.0, math.inf))
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("time_above_3200_s", result["pause_triggers"])

        self.prototype = _clean_prototype(self.witness)
        _set_time(self.prototype, guarded=3200.1)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertIn("time_above_3200_s", result["pause_triggers"])

        self.prototype = _clean_prototype(self.witness)
        _set_time(self.prototype, solve_ns=3_200_000_000_001)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertIn("time_above_3200_s", result["pause_triggers"])

        # total_ns participates in the time ceiling on its own.
        self.prototype = _clean_prototype(self.witness)
        _set_time(self.prototype, wall=3200.0, guarded=3200.0,
                  solve_ns=3_199_999_996_000,
                  total_ns=3_200_000_000_001)
        result = diagnostic.evaluate_diagnostic(self.witness, self.prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertIn("time_above_3200_s", result["pause_triggers"])
        self.assertGreater(
            result["criteria"]["diagnostic_pause"]["max_time_s"], 3200.0)
        self.assertEqual(
            result["criteria"]["diagnostic_pause"]["time_values_s"]
            ["total_ns_over_1e9"], 3200.000000001)

    def test_nonfinite_and_missing_fields_fail_closed(self):
        mutations = [
            ("paired", lambda p: _set_residuals(
                p, paired=float("nan"))),
            ("rounded", lambda p: _set_residuals(
                p, rounded=float("inf"))),
            ("reported", lambda p: _set_residuals(
                p, reported=float("-inf"))),
            ("balance", lambda p: p["parsed_last"]["balance"].__setitem__(
                "total_fx_N", float("nan"))),
            ("reaction", lambda p: p["parsed_last"]["reaction"].__setitem__(
                "rx_middle_N", float("inf"))),
            ("point", lambda p: p["parsed_last"]["witnesses"]["center"]
                .__setitem__("ux_m", float("nan"))),
            ("wall", lambda p: _set_time(p, wall=float("nan"))),
            ("rss", lambda p: p["sample"].__setitem__(
                "peak_rss_MiB", float("nan"))),
            ("validation_gap", lambda p: p["validation_last"].__setitem__(
                "witness_analytic_max_relative_gap", float("nan"))),
        ]
        for name, mutate in mutations:
            with self.subTest(mutation=name):
                prototype = _clean_prototype(self.witness)
                mutate(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertTrue(result["pause_required"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        for key in ("completed", "preflight", "build_preflight", "sample",
                    "parsed_last", "passes_last", "validation_last"):
            with self.subTest(missing_top=key):
                prototype = _clean_prototype(self.witness)
                del prototype[key]
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertTrue(result["pause_required"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        nested = [
            lambda p: p["sample"].pop("peak_rss_kib"),
            lambda p: p["sample"].pop("true_relative_residual_paired"),
            lambda p: p["sample"].pop("passes"),
            lambda p: p["sample"].pop("hard_guard"),
            lambda p: p["parsed_last"].pop("reaction"),
            lambda p: p["parsed_last"]["witnesses"].pop("center"),
            lambda p: p["validation_last"].pop("checks"),
            lambda p: p["validation_last"]["checks"].pop(
                "witness_analytic_within_tolerance"),
            lambda p: p["validation_last"].pop("witness_analytic"),
            lambda p: p["sample"]["hard_guard"].pop("vector_count"),
        ]
        for index, mutate in enumerate(nested):
            with self.subTest(missing_nested=index):
                prototype = _clean_prototype(self.witness)
                mutate(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        for bad in (None, [], "not-a-dict", 3):
            result = diagnostic.evaluate_diagnostic(self.witness, bad)
            self.assertFalse(result["passed"])
            self.assertNeverAuthorizes(result)
            result = diagnostic.evaluate_diagnostic(bad, self.prototype)
            self.assertFalse(result["passed"])
            self.assertNeverAuthorizes(result)

    def test_validation_completeness_and_falsification(self):
        mutations = [
            lambda p: p["validation_last"].__setitem__("passed", False),
            lambda p: p["validation_last"].__setitem__("failures", ["x"]),
            lambda p: p["validation_last"].__setitem__("error", "boom"),
            lambda p: p["validation_last"]["checks"].__setitem__(
                "balance_fx", False),
            lambda p: p["validation_last"]["checks"].__setitem__(
                "balance_fx", 1),
            lambda p: p["validation_last"]["checks"].pop("paired_residual_within_accept"),
            lambda p: p["validation_last"].__setitem__(
                "paired_over_rounded_ratio", 2.0),
            lambda p: p["validation_last"].__setitem__(
                "sqrt_square_difference_indicator", 1.0),
            lambda p: p["validation_last"].__setitem__(
                "witness_analytic_finite", False),
            lambda p: p["validation_last"]["witness_analytic"].__setitem__(
                "within_tolerance", False),
            lambda p: p["validation_last"]["witness_analytic"].__setitem__(
                "status", "above_tolerance"),
            lambda p: p["validation_last"]["witness_analytic"].__setitem__(
                "max_relative_gap", 0.123),
            lambda p: p["validation_last"]["witness_analytic"]["points"]
                ["center"].__setitem__("relative_gap", 0.123),
            lambda p: p["validation_last"].__setitem__("passed", 1),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(validation_mutation=index):
                prototype = _clean_prototype(self.witness)
                mutate(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        # Independent computation catches data tampering even when the
        # validation dictionary still claims every check is true.
        prototype = _clean_prototype(self.witness)
        prototype["parsed_last"]["balance"]["total_fx_N"] = 0.01
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertFalse(result["passed"])
        self.assertFalse(result["criteria"]["balance_and_reactions"]["ok"])
        self.assertTrue(result["criteria"]["prototype_block"]["ok"])

    def test_structure_ddl_and_consistency(self):
        geometry_mutations = [
            lambda p: p["sample"].__setitem__("ny", 1000),
            lambda p: p["sample"].__setitem__("nodes", 2_100_226),
            lambda p: p["sample"].__setitem__("free", 4_200_446),
            lambda p: p["parsed_last"]["header"].__setitem__("dofs", 4_200_451),
            lambda p: p["parsed_last"]["header"].__setitem__("mode", "stencil"),
            lambda p: p["sample"].__setitem__("mode", "stencil"),
            lambda p: p["sample"].__setitem__("output_sha256", "0" * 64),
            lambda p: p["sample"].__setitem__("output_sha256", "abc"),
            lambda p: p["sample"].__setitem__("true_relative_residual_paired",
                                               6.0e-11),
            lambda p: p["passes_last"][0].__setitem__(
                "true_relative_residual_paired", 6.0e-11),
            lambda p: p["sample"].__setitem__("passes",
                                              p["passes_last"][:0]),
            lambda p: p["sample"].__setitem__(
                "address_space_limit_bytes", 123),
            lambda p: p["sample"].__setitem__("timeout_s", 1.0),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "address_space_limit_bytes", 123),
            lambda p: p["sample"]["hard_guard"].__setitem__(                "timeout_s", 1.0),
            lambda p: p["sample"]["hard_guard"].__setitem__("vector_count", 5),
            lambda p: p["sample"]["hard_guard"].__setitem__(
                "allocated_vector_bytes", 1),
            lambda p: p["preflight"].__setitem__("allocated_vector_bytes", 1),
            lambda p: p["preflight"].__setitem__("margin_ok", False),
            lambda p: p["preflight"].__setitem__("margin_bytes", 1),
            lambda p: p["build_preflight"].__setitem__("margin_bytes", 1),
            lambda p: p["preflight"].__setitem__("refused", True),
            lambda p: p["preflight"].__setitem__("swap_excluded", False),
            lambda p: p["sample"].__setitem__("total_ns", 1000),
            lambda p: p["sample"]["passes"][0].__setitem__(
                "reported_relative_residual", 5.0e-11),
            lambda p: p["sample"]["passes"][0].__setitem__(
                "true_relative_residual_paired", 5.2e-11),
            lambda p: p.__setitem__("completed", False),
            lambda p: p.__setitem__("failure_kind", "timeout"),
            lambda p: p.__setitem__("post_run_error", "boom"),
            lambda p: p.__setitem__("interrupted_signal", 15),
            lambda p: (p["sample"].__setitem__("peak_rss_kib", 400000),
                       p["sample"].__setitem__("peak_rss_MiB", 250.0)),
        ]
        for index, mutate in enumerate(geometry_mutations):
            with self.subTest(structure_mutation=index):
                prototype = _clean_prototype(self.witness)
                mutate(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        prototype = _clean_prototype(self.witness)
        prototype["sample"]["passes"][0]["reported_relative_residual"] = 5.0e-11
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertTrue(any(
            "passes_last contradicts sample.passes" in issue
            for issue in result["criteria"]["prototype_block"]["issues"]))

        prototype = _clean_prototype(self.witness)
        prototype["preflight"]["margin_bytes"] = 1
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertTrue(any(
            "margin_bytes inconsistent" in issue
            for issue in result["criteria"]["prototype_block"]["issues"]))

        witness_mutations = [
            lambda w: w["case"].__setitem__("ny", 1000),
            lambda w: w["case"].__setitem__("nodes", 2_100_226),
            lambda w: w["provenance"].__setitem__("pcg_source_unchanged",
                                                   False),
            lambda w: w["validation_last"]["checks"].__setitem__(
                "balance_fx", False),
            lambda w: w["validation_last"].__setitem__(
                "witness_analytic_max_relative_gap", 0.2),
            lambda w: w.__setitem__("passed", False),
            lambda w: w.__setitem__("failures", ["x"]),
            lambda w: w["passes_last"][0].__setitem__("pass_iterations", 1),
            lambda w: w["samples"][0]["passes"][0].__setitem__(
                "reported_relative_residual", 4.9e-11),
            lambda w: w["hard_guard"].__setitem__(
                "address_space_limit_bytes", 1),
            lambda w: w["parsed_last"]["witnesses"].pop("right_top"),
        ]
        for index, mutate in enumerate(witness_mutations):
            with self.subTest(witness_mutation=index):
                witness = copy.deepcopy(self.witness)
                mutate(witness)
                result = diagnostic.evaluate_diagnostic(witness, self.prototype)
                self.assertFalse(result["passed"])
                self.assertEqual(result["decision"], "FAILED")
                self.assertNeverAuthorizes(result)

        witness = copy.deepcopy(self.witness)
        witness["samples"][0]["passes"][0]["reported_relative_residual"] = \
            4.9e-11
        result = diagnostic.evaluate_diagnostic(witness, self.prototype)
        self.assertTrue(any(
            "passes_last contradicts samples[0].passes" in issue
            for issue in result["criteria"]["witness_archived"]["issues"]))

    def test_analytic_and_normalized_boundaries(self):
        # Informative point differences stay non-blocking when the analytic
        # acceptance remains satisfied and the validation block is refreshed.
        prototype = _clean_prototype(self.witness)
        prototype["parsed_last"]["witnesses"]["right_mid"]["uy_m"] += 1e-8
        _refresh_analytic(prototype)
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertTrue(result["passed"], result["failures"])
        self.assertGreater(
            result["criteria"]["points_vs_witness"]["points"]["right_mid"]
            ["relative"], 0.0)
        self.assertGreater(
            result["criteria"]["points_vs_witness"]["max_relative_gap"], 0.0)

        # Analytic above 5e-3 fails even if the check dict claims success.
        prototype = _clean_prototype(self.witness)
        center = prototype["parsed_last"]["witnesses"]["center"]
        center["ux_m"] = abs(center["uy_m"]) * 0.0051
        _refresh_analytic(prototype)
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertFalse(result["passed"])
        self.assertFalse(result["criteria"]["analytic"]["ok"])
        self.assertTrue(any("prototype" in item and "analytic" in item
                            for item in result["failures"]))

        # Balance and reaction normalization inclusive 1e-8 boundary.
        prototype = _clean_prototype(self.witness)
        prototype["parsed_last"]["balance"]["total_fx_N"] = (
            1e-8 * diagnostic.TRACTION)
        prototype["parsed_last"]["balance"]["total_mz_Nm"] = (
            1e-8 * diagnostic.MOMENT_SCALE)
        prototype["parsed_last"]["reaction"]["rx_middle_N"] = (
            1e-8 * diagnostic.TRACTION)
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertTrue(result["criteria"]["balance_and_reactions"]["ok"],
                        result["criteria"]["balance_and_reactions"]["issues"])
        self.assertTrue(result["passed"], result["failures"])

        for key, scale in (("total_fx_N", diagnostic.TRACTION),
                           ("total_mz_Nm", diagnostic.MOMENT_SCALE)):
            with self.subTest(normalized_above=key):
                prototype = _clean_prototype(self.witness)
                prototype["parsed_last"]["balance"][key] = math.nextafter(
                    1e-8 * scale, math.inf)
                result = diagnostic.evaluate_diagnostic(self.witness,
                                                        prototype)
                self.assertFalse(result["criteria"]
                                 ["balance_and_reactions"]["ok"])
                self.assertFalse(result["passed"])

        prototype = _clean_prototype(self.witness)
        prototype["parsed_last"]["reaction"]["rx_middle_N"] = math.nextafter(
            1e-8 * diagnostic.TRACTION, math.inf)
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertFalse(result["criteria"]["balance_and_reactions"]["ok"])

        # mz=4e-3 is 8e-9 under the old T*L scale but above 1e-8 against
        # bending.MOMENT even when every validation flag still claims true.
        prototype = _clean_prototype(self.witness)
        prototype["parsed_last"]["balance"]["total_mz_Nm"] = 4.0e-3
        self.assertTrue(prototype["validation_last"]["passed"])
        self.assertTrue(prototype["validation_last"]["checks"]["balance_mz"])
        result = diagnostic.evaluate_diagnostic(self.witness, prototype)
        self.assertFalse(result["passed"])
        self.assertFalse(result["criteria"]["balance_and_reactions"]["ok"])
        self.assertGreater(
            result["criteria"]["balance_and_reactions"]["prototype"]
            ["max_balance_moment_over_moment"], 1e-8)
        self.assertEqual(
            result["criteria"]["balance_and_reactions"]["moment_scale_Nm"],
            diagnostic.bending.MOMENT)

    def test_informative_points_missing_or_nonfinite_refused(self):
        for mutation in (
            lambda p: p["parsed_last"]["witnesses"].pop("left_mid"),
            lambda p: p["parsed_last"]["witnesses"].__setitem__(
                "center", None),
            lambda p: p["parsed_last"]["witnesses"]["center"].__setitem__(
                "uy_m", float("inf")),
            lambda p: p["parsed_last"]["witnesses"]["center"].__setitem__(
                "node", 0),
            lambda p: p["parsed_last"]["witnesses"]["center"].__setitem__(
                "x_m", 2.0),
        ):
            with self.subTest(points_mutation=mutation):
                prototype = _clean_prototype(self.witness)
                mutation(prototype)
                result = diagnostic.evaluate_diagnostic(self.witness, prototype)
                self.assertFalse(result["passed"])
                self.assertFalse(result["criteria"]["points_vs_witness"]["ok"]
                                 and result["criteria"]["prototype_block"]["ok"])
                self.assertNeverAuthorizes(result)

    def test_canonical_witness_pin_and_simultaneous_falsification(self):
        # The canonical JSON fingerprint is independent of the validation
        # fields and rejects any content change, even an ignored extra key.
        witness = copy.deepcopy(self.witness)
        witness["unexpected_extra_key"] = True
        result = diagnostic.evaluate_diagnostic(witness, self.prototype)
        self.assertFalse(result["passed"])
        self.assertEqual(result["decision"], "FAILED")
        self.assertFalse(result["criteria"]["witness_archived"]["ok"])
        self.assertTrue(any(
            "canonical" in issue
            for issue in result["criteria"]["witness_archived"]["issues"]))
        self.assertTrue(result["criteria"]["prototype_block"]["ok"])
        self.assertNeverAuthorizes(result)

        # Falsify the recursive residual to 4.9e-11 in both the archived
        # witness copy and the prototype so their identity check would match.
        falsified_witness = copy.deepcopy(self.witness)
        for passes in (falsified_witness["passes_last"],
                       falsified_witness["samples"][0]["passes"]):
            passes[0]["reported_relative_residual"] = 4.9e-11
        falsified_prototype = _clean_prototype(self.witness)
        _set_residuals(falsified_prototype, reported=4.9e-11)
        api_result = diagnostic.evaluate_diagnostic(
            falsified_witness, falsified_prototype)
        self.assertFalse(api_result["passed"])
        self.assertEqual(api_result["decision"], "FAILED")
        self.assertFalse(api_result["criteria"]["witness_archived"]["ok"])
        self.assertTrue(any(
            "canonical" in issue
            for issue in api_result["criteria"]["witness_archived"]["issues"]))
        self.assertTrue(api_result["criteria"]["prototype_block"]["ok"],
                        api_result["criteria"]["prototype_block"]["issues"])
        self.assertNeverAuthorizes(api_result)

        payload = json.dumps(falsified_prototype).encode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            tampered_path = Path(temp_dir) / "tampered-witness.json"
            tampered_path.write_text(
                json.dumps(falsified_witness), encoding="utf-8")
            tampered_sha = hashlib.sha256(
                tampered_path.read_bytes()).hexdigest()
            self.assertNotEqual(tampered_sha,
                                diagnostic.HISTORICAL_WITNESS_SHA256)
            base_command = [
                sys.executable, "-I", str(HERE / "diagnostic_1024.py"),
                "--witness", str(tampered_path),
                "--prototype-block", "-",
            ]
            for extra in ([], ["--require-sha256", tampered_sha],
                          ["--require-sha256",
                           diagnostic.HISTORICAL_WITNESS_SHA256]):
                with self.subTest(cli_extra=extra):
                    done = subprocess.run(
                        base_command + extra, input=payload,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        timeout=20, cwd=str(HERE),
                    )
                    self.assertEqual(done.returncode, 2)
                    self.assertEqual(done.stdout, b"")

            genuine_payload = json.dumps(self.prototype).encode("utf-8")
            for extra in (["--require-sha256", tampered_sha],):
                done = subprocess.run(
                    [
                        sys.executable, "-I",
                        str(HERE / "diagnostic_1024.py"),
                        "--witness", str(WITNESS_PATH),
                        "--prototype-block", "-", *extra,
                    ],
                    input=genuine_payload, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, timeout=20, cwd=str(HERE),
                )
                self.assertEqual(done.returncode, 2)
                self.assertEqual(done.stdout, b"")

    def test_cli_read_only_and_witness_pin(self):
        payload = json.dumps(self.prototype).encode("utf-8")
        command = [
            sys.executable, "-I", str(HERE / "diagnostic_1024.py"),
            "--witness", str(WITNESS_PATH),
            "--prototype-block", "-",
        ]
        done = subprocess.run(
            command, input=payload, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=20, cwd=str(HERE),
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8"))
        report = json.loads(done.stdout.decode("utf-8"))
        self.assertEqual(report["decision"],
                         "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY")
        self.assertIs(report["authorizes_10m"], False)
        self.assertEqual(report["inputs"]["witness_sha256"],
                         self.witness_sha)
        self.assertEqual(report["inputs"]["required_witness_sha256"],
                         self.witness_sha)

        with_option = command + [
            "--require-sha256",
            "a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10",
        ]
        done = subprocess.run(
            with_option, input=payload, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=20, cwd=str(HERE),
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8"))

        bad_command = command + ["--require-sha256", "0" * 64]
        done = subprocess.run(
            bad_command, input=payload, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=20, cwd=str(HERE),
        )
        self.assertEqual(done.returncode, 2)
        self.assertEqual(done.stdout, b"")


if __name__ == "__main__":
    unittest.main()
