"""Synthetic tests for the offline notched-beam external audit kit.

No solver, no network and no experimental archive are used.  Every number
below is a hand-built test fixture and is not a physical result.
"""

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import audit  # noqa: E402
from comparison import GRID_POINTS  # noqa: E402
from extract import SHA256, SPECIMENS  # noqa: E402
from peak_fit import summarize  # noqa: E402

_OFFICIAL_DIGESTS = dict(audit.RECORD_DIGESTS)
# Keep synthetic fixtures short.  The production validator still enforces
# acquisition counts from the extractor contract; only these test fixtures
# use shortened synthetic counts with patched fingerprints.
for _specimen, _count in {"Ep134": 33, "Ep235": 37, "Ep121": 41}.items():
    _role, _length, _height, _span, _thickness, _depth, _ = (
        SPECIMENS[_specimen])
    SPECIMENS[_specimen] = (
        _role, _length, _height, _span, _thickness, _depth, _count)


def make_record(specimen="Ep134", **overrides):
    """Build a synthetic extracted-style SI record with the official count."""
    role, length, height, span, thickness, depth, count = SPECIMENS[specimen]
    samples = []
    for index in range(count):
        ratio = index / (count - 1)
        cmod = 1e-4 * ratio
        force = 100.0 * math.sin(math.pi * ratio)
        travel = 2e-4 * ratio
        samples.append([force, travel, cmod, 1.0 + 0.01 * index])
    record = {
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "archive_sha256": SHA256,
        "member": "zenodo.24785838/synthetic.txt",
        "specimen": specimen,
        "role": role,
        "self_weight_corrected": False,
        "geometry_m": {
            "length": length / 1000.0,
            "height": height / 1000.0,
            "span": span / 1000.0,
            "thickness": thickness / 1000.0,
            "notch_width": 0.002,
            "notch_depth": depth / 1000.0,
        },
        "nominal_dimensions": ["length", "notch_width"],
        "columns": ["force_N", "machine_travel_m", "cmod_m", "time_s"],
        "samples": samples,
    }
    record.update(overrides)
    return record


def _make_protocol_case(record, *, gc, total_travel, steps=20,
                        cmod_max=4e-5, increasing_force=False):
    """Build a synthetic unilateral aligned-platen history and real mesh."""
    total_travel = float(total_travel)
    nominal = total_travel / 20.0
    geometry = record["geometry_m"]
    points, cells = audit.expected_mesh(geometry, 0.01, 0.02)
    height = geometry["height"]
    platen = [
        i for i, (x, y) in enumerate(points)
        if y == height and abs(x) <= 0.01]
    case = {
        "specimen": record["specimen"],
        "role": record["role"],
        "geometry_m": copy.deepcopy(geometry),
        "h_m": 0.01,
        "at2": [gc, 0.01, 1e-5],
        "spectral": True,
        "bilateral_loading": False,
        "requested_width_m": 0.02,
        "driven_span_m": 0.02,
        "driven_nodes": len(platen),
        "platen_nodes": list(platen),
        "points": points,
        "cells": cells,
        "method": "direct",
    }
    unit = [1.0] * len(points)
    fracture_unit = audit.fracture_energy(case, unit)
    forces = []
    for index in range(1, steps + 1):
        if increasing_force:
            force = 20.0 * index
        elif index <= steps // 2:
            force = 250.0 * index / (steps // 2)
        else:
            force = (250.0 * (steps + 1 - index)
                     / (steps + 1 - steps // 2))
        forces.append(force)
    history = []
    work = 0.0
    previous_travel = 0.0
    previous_force = 0.0
    previous_damage_value = 0.0
    for index, force in enumerate(forces, 1):
        travel = index * nominal
        work += ((travel - previous_travel)
                 * (force + previous_force) / 2.0)
        elastic = force * travel / 2.0
        if increasing_force or index <= steps // 2:
            damage_value = 0.0
        else:
            excess = work - elastic
            desired = 0.97 * excess if excess > 0.0 else 0.0
            damage_value = (
                math.sqrt(desired / fracture_unit)
                if desired > 0.0 else 0.0)
            damage_value = max(damage_value, previous_damage_value)
            damage_value = min(1.0, damage_value)
        previous_damage_value = damage_value
        damage = [damage_value] * len(points)
        fracture = audit.fracture_energy(case, damage)
        gap = work - elastic - fracture
        pressure = [force / len(platen)] * len(platen)
        history.append({
            "travel_m": travel,
            "force_N": force,
            "cmod_m": cmod_max * index / steps,
            "left_N": force / 2.0,
            "right_N": force / 2.0,
            "force_imbalance_N": 0.0,
            "tensile_pad_N": 0.0,
            "pad_compression_N": pressure,
            "pad_gap_m": [0.0] * len(platen),
            "work_trapezoid_J": work,
            "elastic_J": elastic,
            "fracture_J": fracture,
            "work_gap_J": gap,
            "damage": damage,
            "mechanical_residual": 1e-11,
            "damage_residual": 5e-11,
        })
        previous_travel, previous_force = travel, force
    case["history"] = history
    peak = max(range(len(history)), key=lambda i: history[i]["force_N"])
    case["peak_at_boundary"] = peak in (0, len(history) - 1)
    return case


SYNTHETIC_RECORDS = {
    specimen: make_record(specimen)
    for specimen in ("Ep134", "Ep235", "Ep121")
}
_SYNTHETIC_DIGESTS = {
    specimen: audit.record_digest(record)
    for specimen, record in SYNTHETIC_RECORDS.items()
}
# Keep the real pinned digests available for an explicit rejection check.
audit.RECORD_DIGESTS.update(_SYNTHETIC_DIGESTS)
_ENV = {}


def build_fixtures():
    if _ENV:
        return _ENV
    records = copy.deepcopy(SYNTHETIC_RECORDS)
    reference = _make_protocol_case(
        records["Ep134"], gc=100.0, total_travel=1e-4,
        cmod_max=1.1e-4)
    reference_audit = audit.fit_case(records["Ep134"], reference)
    parameters = reference_audit["parameters"]
    fitted = {}
    for specimen in ("Ep134", "Ep235"):
        fitted[specimen] = _make_protocol_case(
            records[specimen], gc=parameters["gc_J_m2"],
            total_travel=parameters["travel_m"], cmod_max=4e-5)
    short = _make_protocol_case(
        records["Ep121"], gc=parameters["gc_J_m2"],
        total_travel=parameters["travel_m"], steps=18,
        cmod_max=1e-4, increasing_force=True)
    full_ep121 = _make_protocol_case(
        records["Ep121"], gc=parameters["gc_J_m2"],
        total_travel=parameters["travel_m"], cmod_max=4e-5)
    failed = {
        "specimen": "Ep121",
        "role": "size_transfer_check",
        "method": "direct",
        "solved": False,
        "failure": "Newton iteration limit at fraction 0.95",
    }
    report = {
        "archive_sha256": SHA256,
        "parameters": {
            "scale": parameters["scale"],
            "gc_J_m2": parameters["gc_J_m2"],
            "travel_m": parameters["travel_m"],
        },
        "cases": [
            summarize(records["Ep134"], fitted["Ep134"]),
            summarize(records["Ep235"], fitted["Ep235"]),
            copy.deepcopy(failed),
        ],
    }
    complete_report = copy.deepcopy(report)
    complete_report["cases"][2] = summarize(records["Ep121"], full_ep121)
    _ENV.update(
        records=records, reference=reference, parameters=parameters,
        fitted=fitted, short=short, full_ep121=full_ep121, failed=failed,
        report=report, complete_report=complete_report)
    return _ENV


class RecordAudit(unittest.TestCase):
    def test_specimens_and_roles_are_enforced(self):
        for specimen in ("Ep134", "Ep235", "Ep121"):
            summary = audit.validate_record(SYNTHETIC_RECORDS[specimen])
            self.assertEqual(summary["specimen"], specimen)
            self.assertEqual(summary["role"], SPECIMENS[specimen][0])
            self.assertEqual(
                summary["role_category"],
                "calibration" if specimen == "Ep134" else "control")
            self.assertFalse(summary["self_weight_corrected"])
            self.assertEqual(summary["units"]["energy"], "J")
            self.assertEqual(
                summary["record_sha256"],
                _SYNTHETIC_DIGESTS[specimen])

    def test_tampered_records_are_refused(self):
        base = SYNTHETIC_RECORDS["Ep134"]
        broken = copy.deepcopy(base)
        broken["role"] = "same_size_check"
        with self.assertRaisesRegex(ValueError, "role"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["archive_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["geometry_m"]["thickness"] *= 1.01
        with self.assertRaisesRegex(ValueError, "geometry"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["samples"] = broken["samples"][:-1]
        with self.assertRaisesRegex(ValueError, "acquisitions"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["specimen"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["self_weight_corrected"] = True
        with self.assertRaises(ValueError):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["member"] = "changed.txt"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        broken["source"] = "altered"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.validate_record(broken)
        broken = copy.deepcopy(base)
        for row in broken["samples"]:
            row[0] *= 2.0
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.validate_record(broken)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.validate_record(SYNTHETIC_RECORDS["Ep235"],
                                  digests=_OFFICIAL_DIGESTS)
        with self.assertRaisesRegex(ValueError, "pinned archive"):
            audit.validate_record(base, archive="/nonexistent/data.zip")


class HistoryAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = build_fixtures()

    def audit_ep235(self, case):
        env = self.env
        return audit.audit_history(
            case, env["records"]["Ep235"],
            reference=env["reference"],
            calibration_record=env["records"]["Ep134"])

    def test_consistent_full_histories_pass_without_interpolated_series(self):
        env = self.env
        for specimen in ("Ep134", "Ep235"):
            with self.subTest(specimen=specimen):
                report = audit.audit_history(
                    env["fitted"][specimen], env["records"][specimen],
                    reference=env["reference"],
                    calibration_record=env["records"]["Ep134"])
                self.assertTrue(report["passed"], report["checks"])
                self.assertEqual(report["run_scope"], "full")
                self.assertTrue(report["complete_control"])
                self.assertFalse(report["short_run"])
                self.assertAlmostEqual(
                    report["protocol"]["at2"][0],
                    env["parameters"]["gc_J_m2"])
                self.assertAlmostEqual(
                    report["protocol"]["final_travel_m"],
                    env["parameters"]["travel_m"])
                self.assertEqual(report["protocol"]["steps"], 20)
                comparison = report["comparison"]
                self.assertEqual(comparison["grid"]["points"], GRID_POINTS)
                self.assertEqual(
                    comparison["grid"]["evaluated_points"], GRID_POINTS)
                self.assertTrue(comparison["interpolated_series_omitted"])
                self.assertEqual(
                    set(comparison["grid"]),
                    {"points", "evaluated_points", "step_m"})
                self.assertNotIn("force_experimental_N", json.dumps(report))
                self.assertNotIn(
                    "residual_simulated_minus_experimental_N",
                    json.dumps(report))
                self.assertNotIn("samples", json.dumps(report))

    def test_reference_protocol_is_exact(self):
        env = self.env
        report = audit.audit_reference(
            env["records"]["Ep134"], env["reference"])
        self.assertTrue(report["passed"], report["checks"])
        self.assertEqual(report["run_scope"], "reference_protocol")
        self.assertEqual(report["protocol"]["h_m"], 0.01)
        self.assertEqual(report["protocol"]["at2"][0], 100.0)
        self.assertEqual(report["protocol"]["final_travel_m"], 1e-4)
        mutations = {
            "mesh": lambda case: case.update(h_m=0.02),
            "gc": lambda case: case["at2"].__setitem__(0, 50.0),
            "bilateral": lambda case: case.update(bilateral_loading=True),
            "aligned": lambda case: case.update(driven_span_m=0.01),
            "short": lambda case: case["history"].pop(),
            "grid": lambda case: case["history"][3].update(
                travel_m=case["history"][3]["travel_m"] * 1.01),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                broken = copy.deepcopy(env["reference"])
                mutate(broken)
                with self.assertRaises(ValueError):
                    audit.audit_reference(env["records"]["Ep134"], broken)
        broken = copy.deepcopy(env["reference"])
        gaps = [0.0] * len(broken["platen_nodes"])
        gaps[0] = 1e-9
        broken["history"][0]["pad_gap_m"] = gaps
        report = audit.audit_reference(env["records"]["Ep134"], broken)
        self.assertFalse(report["checks"]["unilateral_platen"]["ok"])
        self.assertFalse(report["passed"])
        with self.assertRaisesRegex(ValueError, "Ep134"):
            audit.audit_reference(env["records"]["Ep235"], env["reference"])

    def test_controls_must_match_recomputed_calibration(self):
        env = self.env
        parameters = env["parameters"]
        original = env["fitted"]["Ep235"]
        scale = 0.5
        broken = copy.deepcopy(original)
        broken["at2"][0] *= scale * scale
        for row in broken["history"]:
            for field in ("force_N", "left_N", "right_N",
                          "force_imbalance_N", "cmod_m", "travel_m"):
                row[field] *= scale
            for field in ("work_trapezoid_J", "elastic_J", "fracture_J",
                          "work_gap_J"):
                row[field] *= scale * scale
        with self.assertRaisesRegex(ValueError, "Gc"):
            self.audit_ep235(broken)
        broken = copy.deepcopy(original)
        for row in broken["history"]:
            row["travel_m"] *= 2.0
        with self.assertRaisesRegex(ValueError, "uniform protocol grid"):
            self.audit_ep235(broken)
        with self.assertRaisesRegex(ValueError, "calibration record"):
            audit.audit_history(
                original, env["records"]["Ep235"],
                reference=env["reference"])
        with self.assertRaisesRegex(ValueError, "platen"):
            broken = copy.deepcopy(original)
            broken["requested_width_m"] = 0.01
            self.audit_ep235(broken)
        with self.assertRaisesRegex(ValueError, "mesh size"):
            broken = copy.deepcopy(original)
            broken["h_m"] = 0.02
            self.audit_ep235(broken)
        self.assertAlmostEqual(
            parameters["gc_J_m2"], original["at2"][0])

    def test_energy_force_elastic_and_damage_failures(self):
        env = self.env
        base = env["fitted"]["Ep235"]

        def mutate(change):
            case = copy.deepcopy(base)
            change(case)
            return self.audit_ep235(case)

        mutations = {
            "work": (lambda c: c["history"][10].__setitem__(
                "work_trapezoid_J",
                c["history"][10]["work_trapezoid_J"] + 1e-3),
                "trapezoidal_work_recurrence"),
            "fracture": (lambda c: c["history"][10].__setitem__(
                "fracture_J", c["history"][10]["fracture_J"] + 1e-3),
                "fracture_energy_quadrature"),
            "gap": (lambda c: c["history"][10].__setitem__(
                "work_gap_J", c["history"][10]["work_gap_J"] + 1e-3),
                "work_gap_identity"),
            "force": (lambda c: c["history"][10].__setitem__(
                "left_N", c["history"][10]["left_N"] + 1.0),
                "force_balance"),
            "declared_force": (lambda c: c["history"][10].__setitem__(
                "force_imbalance_N", 1.0),
                "declared_force_imbalance"),
        }

        def half_elastic(case):
            row = case["history"][10]
            delta = row["elastic_J"] * 0.5
            row["elastic_J"] -= delta
            row["work_gap_J"] += delta

        mutations["elastic_halved_gap_compensated"] = (
            half_elastic, "elastic_energy_half_force_travel")

        def scale_forces(case):
            for row in case["history"]:
                for field in ("force_N", "left_N", "right_N",
                              "force_imbalance_N", "work_trapezoid_J"):
                    row[field] *= 0.92
                row["work_gap_J"] = (row["work_trapezoid_J"]
                                     - row["elastic_J"] - row["fracture_J"])

        mutations["forces_scaled"] = (
            scale_forces, "elastic_energy_half_force_travel")

        def damage_step(case):
            case["history"][10]["damage"][0] += 0.1

        mutations["damage"] = (
            damage_step, "damage_bounds_and_irreversibility")
        for name, (change, failed_check) in mutations.items():
            with self.subTest(name=name):
                report = mutate(change)
                self.assertFalse(report["passed"])
                self.assertFalse(report["checks"][failed_check]["ok"])

        def decrease_damage(case):
            case["history"][12]["damage"][0] = 0.0

        report = mutate(decrease_damage)
        self.assertFalse(
            report["checks"]["damage_bounds_and_irreversibility"]["ok"])
        report = mutate(lambda c: c["history"][10].__setitem__(
            "damage", [1.2] + [0.0] * (len(c["points"]) - 1)))
        self.assertFalse(
            report["checks"]["damage_bounds_and_irreversibility"]["ok"])

    def test_unilateral_platen_and_malformed_point(self):
        env = self.env
        base = env["fitted"]["Ep235"]
        broken = copy.deepcopy(base)
        gaps = [0.0] * len(broken["platen_nodes"])
        gaps[0] = 1e-9
        broken["history"][5]["pad_gap_m"] = gaps
        report = self.audit_ep235(broken)
        self.assertFalse(report["checks"]["unilateral_platen"]["ok"])
        self.assertFalse(report["passed"])
        broken = copy.deepcopy(base)
        broken["history"][5]["tensile_pad_N"] = 1.0
        report = self.audit_ep235(broken)
        self.assertFalse(report["checks"]["unilateral_platen"]["ok"])
        broken = copy.deepcopy(base)
        broken["history"][5]["pad_compression_N"] = [
            1.0] * len(broken["platen_nodes"])
        report = self.audit_ep235(broken)
        self.assertFalse(report["checks"]["unilateral_platen"]["ok"])
        broken = copy.deepcopy(base)
        broken["points"][broken["cells"][0][0]] = []
        with self.assertRaises(ValueError):
            self.audit_ep235(broken)
        broken = copy.deepcopy(base)
        broken["history"][3]["travel_m"] = broken["history"][2]["travel_m"]
        with self.assertRaises(ValueError):
            self.audit_ep235(broken)
        broken = copy.deepcopy(base)
        broken["history"][3]["force_N"] = math.nan
        with self.assertRaises(ValueError):
            self.audit_ep235(broken)
        broken = copy.deepcopy(base)
        del broken["history"][2]["damage"]
        with self.assertRaisesRegex(ValueError, "missing field"):
            self.audit_ep235(broken)

    def test_nonzero_gap_is_reported_and_short_ep121_is_distinct(self):
        env = self.env
        base = env["fitted"]["Ep235"]
        changed = copy.deepcopy(base)
        for row in changed["history"]:
            delta = row["elastic_J"] * 0.1
            row["elastic_J"] -= delta
            row["work_gap_J"] += delta
        # Halving elastic is compensated by the gap but still fails the
        # half-force-times-travel check above; this checks gap reporting.
        report = self.audit_ep235(changed)
        self.assertFalse(report["passed"])
        self.assertGreater(
            report["energy_balance"]["max_gap_ratio"], 0.0)
        self.assertTrue(
            report["energy_balance"]["gap_is_reported_not_forced_to_zero"])
        short = audit.audit_history(
            env["short"], env["records"]["Ep121"],
            reference=env["reference"],
            calibration_record=env["records"]["Ep134"])
        self.assertTrue(short["passed"], short["checks"])
        self.assertTrue(short["short_run"])
        self.assertFalse(short["complete_control"])
        self.assertTrue(short["cannot_replace_full_control"])
        self.assertEqual(short["run_scope"], "Ep121_short_partial")
        self.assertEqual(short["protocol"]["steps"], 18)
        self.assertAlmostEqual(
            short["protocol"]["final_travel_m"],
            0.9 * env["parameters"]["travel_m"])
        self.assertTrue(any(
            "cannot replace a complete control" in item
            for item in short["limitations"]))
        self.assertFalse(any(
            "failed control" in item for item in short["limitations"]))
        self.assertTrue(short["comparison"]["peaks"]["simulated"]
                        ["position"] == "boundary")

    def test_scaled_reference_loads_with_absorbed_gap_are_refused(self):
        env = self.env
        for scale in (2.0, 1.1, 0.5):
            with self.subTest(scale=scale):
                broken = copy.deepcopy(env["reference"])
                for row in broken["history"]:
                    for field in ("force_N", "left_N", "right_N",
                                  "tensile_pad_N", "work_trapezoid_J",
                                  "elastic_J"):
                        row[field] *= scale
                    row["pad_compression_N"] = [
                        value * scale for value in row["pad_compression_N"]]
                    row["force_imbalance_N"] = math.fsum(
                        (row["left_N"], row["right_N"], -row["force_N"]))
                    row["work_gap_J"] = math.fsum(
                        (row["work_trapezoid_J"], -row["elastic_J"],
                         -row["fracture_J"]))
                report = audit.audit_reference(
                    env["records"]["Ep134"], broken)
                self.assertFalse(report["passed"])
                self.assertFalse(
                    report["checks"]["energy_gap_before_peak"]["ok"]
                    and report["checks"]["energy_gap_global"]["ok"])
                self.assertGreater(
                    report["energy_balance"]["max_gap_ratio"],
                    audit.GLOBAL_GAP_RATIO_MAX)
                with self.assertRaisesRegex(ValueError, "reference failed"):
                    audit.fit_case(env["records"]["Ep134"], broken)
                with self.assertRaisesRegex(ValueError, "reference failed"):
                    audit.audit_history(
                        env["fitted"]["Ep235"], env["records"]["Ep235"],
                        reference=broken,
                        calibration_record=env["records"]["Ep134"])
                with self.assertRaisesRegex(ValueError, "reference failed"):
                    audit.audit_fit_report(
                        env["report"], records=env["records"],
                        reference=broken, cases=env["fitted"])

    def test_mesh_reconstruction_and_platen_are_checked(self):
        env = self.env
        base = env["fitted"]["Ep235"]

        def recompute_energy(case):
            for row in case["history"]:
                row["fracture_J"] = audit.fracture_energy(
                    case, row["damage"])
                row["work_gap_J"] = math.fsum((
                    row["work_trapezoid_J"], -row["elastic_J"],
                    -row["fracture_J"]))

        broken = copy.deepcopy(base)
        broken["points"] = [[2.0 * x, 2.0 * y]
                            for x, y in broken["points"]]
        recompute_energy(broken)
        with self.assertRaisesRegex(ValueError, "mesh points"):
            self.audit_ep235(broken)
        broken = copy.deepcopy(base)
        broken["cells"] = broken["cells"][:1]
        recompute_energy(broken)
        with self.assertRaisesRegex(ValueError, "mesh cells"):
            self.audit_ep235(broken)
        broken = copy.deepcopy(base)
        broken["platen_nodes"] = list(range(len(broken["platen_nodes"])))
        with self.assertRaisesRegex(ValueError, "platen_nodes"):
            self.audit_ep235(broken)

    def test_declared_solver_residuals_are_bounded(self):
        env = self.env
        base = env["fitted"]["Ep235"]
        boundary_mechanical = 1e-10
        boundary_damage = 1e-9
        ep121_failed_mechanical = 1.0935973192428088e-10

        def with_residuals(mechanical, damage):
            case = copy.deepcopy(base)
            for row in case["history"]:
                row["mechanical_residual"] = mechanical
                row["damage_residual"] = damage
            return self.audit_ep235(case)

        report = with_residuals(boundary_mechanical, boundary_damage)
        self.assertTrue(report["passed"], report["checks"])
        check = report["checks"]["declared_solver_residuals"]
        self.assertEqual(check["mechanical_tolerance"], 1e-10)
        self.assertEqual(check["damage_tolerance"], 1e-9)

        report = with_residuals(
            boundary_mechanical, ep121_failed_mechanical)
        self.assertTrue(report["passed"], report["checks"])

        report = with_residuals(
            ep121_failed_mechanical, ep121_failed_mechanical)
        self.assertFalse(report["passed"])
        self.assertFalse(
            report["checks"]["declared_solver_residuals"]["ok"])
        self.assertGreater(
            report["checks"]["declared_solver_residuals"]
            ["max_mechanical_residual"], 1e-10)

        report = with_residuals(1e-10, 1.1e-9)
        self.assertFalse(
            report["checks"]["declared_solver_residuals"]["ok"])

        report = with_residuals(1e9, 1e9)
        self.assertFalse(report["passed"])
        self.assertFalse(
            report["checks"]["declared_solver_residuals"]["ok"])
        self.assertTrue(any(
            "Declared solver residuals" in item
            for item in report["limitations"]))
        self.assertTrue(any(
            "Young modulus 37 GPa" in item
            for item in report["limitations"]))

    def test_peak_at_boundary_is_recomputed_from_history(self):
        env = self.env
        broken = copy.deepcopy(env["fitted"]["Ep235"])
        broken["peak_at_boundary"] = True
        with self.assertRaisesRegex(ValueError, "peak_at_boundary"):
            self.audit_ep235(broken)

    def test_broken_reference_blocks_fit_history_and_report(self):
        env = self.env
        broken = copy.deepcopy(env["reference"])
        for row in broken["history"]:
            row["force_N"] *= 2.0
        reference_report = audit.audit_reference(
            env["records"]["Ep134"], broken)
        self.assertFalse(reference_report["passed"])
        with self.assertRaisesRegex(ValueError, "reference failed"):
            audit.fit_case(env["records"]["Ep134"], broken)
        with self.assertRaisesRegex(ValueError, "reference failed"):
            audit.audit_history(
                env["fitted"]["Ep235"], env["records"]["Ep235"],
                reference=broken,
                calibration_record=env["records"]["Ep134"])
        # Even a consistently rescaled Ep235 cannot pass with that reference.
        scale = 0.5
        tuned = copy.deepcopy(env["fitted"]["Ep235"])
        tuned["at2"][0] *= scale * scale
        for row in tuned["history"]:
            for field in ("force_N", "left_N", "right_N",
                          "force_imbalance_N", "cmod_m", "travel_m",
                          "tensile_pad_N"):
                row[field] *= scale
            for field in ("pad_gap_m", "pad_compression_N"):
                row[field] = [value * scale for value in row[field]]
            for field in ("work_trapezoid_J", "elastic_J", "fracture_J",
                          "work_gap_J"):
                row[field] *= scale * scale
        with self.assertRaisesRegex(ValueError, "reference failed"):
            audit.audit_history(
                tuned, env["records"]["Ep235"], reference=broken,
                calibration_record=env["records"]["Ep134"])
        with self.assertRaisesRegex(ValueError, "reference failed"):
            audit.audit_fit_report(
                env["report"], records=env["records"],
                reference=broken, cases=env["fitted"])

    def test_control_role_is_preserved_in_report(self):
        env = self.env
        report = self.audit_ep235(env["fitted"]["Ep235"])
        self.assertEqual(report["role"], "same_size_check")
        self.assertEqual(report["role_category"], "control")
        self.assertIn("must not be used",
                      report["comparison"]["role_note"])


class FitAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = build_fixtures()

    def test_report_is_verified_against_real_records_and_histories(self):
        env = self.env
        report = audit.audit_fit_report(
            env["report"], records=env["records"],
            reference=env["reference"],
            cases=env["fitted"], short_case=env["short"])
        self.assertTrue(report["audit_valid"])
        self.assertFalse(report["all_cases_solved"])
        self.assertEqual(report["failed_controls"], ["Ep121"])
        self.assertTrue(report["declared_failures_unverified"])
        reference_balance = report["reference_energy_balance"]
        self.assertLessEqual(
            reference_balance["max_pre_peak_gap_ratio"],
            audit.PRE_PEAK_GAP_RATIO_MAX)
        self.assertLessEqual(
            reference_balance["max_gap_ratio"],
            audit.GLOBAL_GAP_RATIO_MAX)
        self.assertIn("criteria", reference_balance)
        for case_summary in report["cases"][:2]:
            self.assertIn("energy_balance_max_pre_peak_gap_ratio",
                          case_summary)
            self.assertIn("energy_balance_criteria", case_summary)
            self.assertTrue(all(
                check["ok"] for check in
                case_summary["energy_balance_checks"].values()))
            residuals = case_summary["declared_solver_residuals"]
            self.assertTrue(residuals["ok"])
            self.assertEqual(residuals["mechanical_tolerance"], 1e-10)
            self.assertEqual(residuals["damage_tolerance"], 1e-9)
        self.assertEqual(
            report["reference_checks"]["declared_solver_residuals"]
            ["mechanical_tolerance"], 1e-10)
        self.assertEqual(
            report["reference_checks"]["declared_solver_residuals"]
            ["damage_tolerance"], 1e-9)
        self.assertEqual(
            report["recomputed_parameters"],
            {key: env["parameters"][key]
             for key in ("scale", "gc_J_m2", "travel_m")})
        failed = report["cases"][-1]
        self.assertFalse(failed["solved"])
        self.assertEqual(
            set(failed), {"specimen", "role", "role_category", "method",
                          "solved", "failure"})
        self.assertIn("Newton", failed["failure"])
        short = report["short_control"]
        self.assertEqual(short["run_scope"], "Ep121_short_partial")
        self.assertFalse(short["complete_control"])
        self.assertTrue(short["cannot_replace_full_control"])
        self.assertEqual(short["steps"], 18)
        # Ep134 observed peak lies outside the common domain while its
        # full-series relative peak error remains reported.
        ep134 = report["cases"][0]
        self.assertEqual(ep134["observed_peak_in_domain"], "outside_above")
        self.assertFalse(ep134["peak_at_boundary"])
        self.assertIn("relative_peak_error", ep134)
        self.assertNotIn("samples", json.dumps(report))
        self.assertNotIn("force_experimental_N", json.dumps(report))

    def test_complete_report_with_solved_ep121(self):
        env = self.env
        report = audit.audit_fit_report(
            env["complete_report"], records=env["records"],
            reference=env["reference"],
            cases={**env["fitted"], "Ep121": env["full_ep121"]})
        self.assertTrue(report["all_cases_solved"])
        self.assertEqual(report["failed_controls"], [])
        self.assertIsNone(report["short_control"])
        self.assertTrue(any(
            "Controls are reported as completed or explicitly failed" in item
            for item in report["limitations"]))
        self.assertTrue(any(
            "optional short Ep121 case is partial and kept separate" in item
            for item in report["limitations"]))
        self.assertFalse(any(
            "failed full control" in item or "replace the failed" in item
            for item in report["limitations"]))

    def test_report_limitations_success_failure_with_and_without_short(self):
        env = self.env
        cases_solved = {**env["fitted"], "Ep121": env["full_ep121"]}
        combinations = (
            ("success_without_short", env["complete_report"], cases_solved,
             None, True, []),
            ("success_with_short", env["complete_report"], cases_solved,
             env["short"], True, []),
            ("failure_without_short", env["report"], env["fitted"],
             None, False, ["Ep121"]),
            ("failure_with_short", env["report"], env["fitted"],
             env["short"], False, ["Ep121"]),
        )
        for name, payload, cases, short, solved, failed in combinations:
            with self.subTest(name=name):
                report = audit.audit_fit_report(
                    payload, records=env["records"],
                    reference=env["reference"], cases=cases,
                    short_case=short)
                self.assertEqual(report["all_cases_solved"], solved)
                self.assertEqual(report["failed_controls"], failed)
                if short is None:
                    self.assertIsNone(report["short_control"])
                else:
                    self.assertIsNotNone(report["short_control"])
                    self.assertFalse(
                        report["short_control"]["complete_control"])
                    self.assertTrue(
                        report["short_control"]
                        ["cannot_replace_full_control"])
                    self.assertTrue(any(
                        "cannot replace a complete control" in item
                        for item in report["short_control"]["limitations"]))
                    self.assertFalse(any(
                        "failed control" in item
                        for item in report["short_control"]["limitations"]))
                limitations = report["limitations"]
                self.assertTrue(any(
                    "Controls are reported as completed or explicitly failed"
                    in item for item in limitations))
                self.assertTrue(any(
                    "optional short Ep121 case is partial and kept separate"
                    in item for item in limitations))
                self.assertFalse(any(
                    "failed full control" in item
                    or "replace the failed" in item
                    for item in limitations))
                self.assertTrue(any(
                    "does not establish fracture validation" in item
                    for item in limitations))

    def test_tampered_report_metrics_peaks_and_parameters_are_refused(self):
        env = self.env
        cases = env["fitted"]
        mutations = {
            "ep235_relative_error_zero":
                lambda r: r["cases"][1].update(relative_peak_error=0.0),
            "ep134_observed_peak_999":
                lambda r: r["cases"][0].update(observed_peak_N=999.0),
            "ep235_predicted_1577":
                lambda r: r["cases"][1].update(predicted_peak_N=1577.41),
            "ep235_rms_gt_max":
                lambda r: r["cases"][1]["metrics"].update(rms_N=1e6),
            "ep134_position_lie":
                lambda r: r["cases"][0].update(
                    observed_peak_in_domain="interior"),
            "failed_control_metrics":
                lambda r: r["cases"][2].update(rms_N=1.0, peaks={}),
            "bad_scale":
                lambda r: r["parameters"].update(scale=0.41),
            "bad_gc":
                lambda r: r["parameters"].update(gc_J_m2=15.0),
            "bad_domain":
                lambda r: r["cases"][0]["common_cmod_m"].update(width=2e-4),
            "bad_peak_boundary":
                lambda r: r["cases"][0].update(peak_at_boundary=True),
            "missing_relative_error":
                lambda r: r["cases"][0].pop("relative_peak_error"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                broken = copy.deepcopy(env["report"])
                mutate(broken)
                with self.assertRaises(ValueError):
                    audit.audit_fit_report(
                        broken, records=env["records"],
                        reference=env["reference"], cases=cases)

    def test_report_requires_authenticated_records_and_histories(self):
        env = self.env
        broken = copy.deepcopy(env["records"])
        broken["Ep235"] = copy.deepcopy(env["records"]["Ep134"])
        with self.assertRaisesRegex(ValueError, "different specimen"):
            audit.audit_fit_report(
                env["report"], records=broken,
                reference=env["reference"], cases=env["fitted"])
        missing = dict(env["records"])
        missing.pop("Ep121")
        with self.assertRaisesRegex(ValueError, "authenticated"):
            audit.audit_fit_report(
                env["report"], records=missing,
                reference=env["reference"], cases=env["fitted"])
        with self.assertRaisesRegex(ValueError, "requires its history"):
            audit.audit_fit_report(
                env["report"], records=env["records"],
                reference=env["reference"],
                cases={"Ep134": env["fitted"]["Ep134"]})
        with self.assertRaisesRegex(ValueError, "failed control"):
            audit.audit_fit_report(
                env["report"], records=env["records"],
                reference=env["reference"],
                cases={**env["fitted"], "Ep121": env["short"]})
        with self.assertRaisesRegex(ValueError, "short"):
            audit.audit_fit_report(
                env["complete_report"], records=env["records"],
                reference=env["reference"],
                cases={**env["fitted"], "Ep121": env["short"]})
        with self.assertRaisesRegex(ValueError, "short_case"):
            audit.audit_fit_report(
                env["report"], records=env["records"],
                reference=env["reference"], cases=env["fitted"],
                short_case=env["fitted"]["Ep235"])
        with self.assertRaisesRegex(ValueError, "record must be a dict"):
            audit.audit_fit_report(
                env["report"],
                records={**env["records"], "Ep235": []},
                reference=env["reference"], cases=env["fitted"])
        # Flipping the boundary flag in both history and report cannot hide
        # the relative peak error.
        flipped = copy.deepcopy(env["fitted"]["Ep235"])
        flipped["peak_at_boundary"] = True
        forged_report = copy.deepcopy(env["report"])
        forged_report["cases"][1]["peak_at_boundary"] = True
        forged_report["cases"][1].pop("relative_peak_error")
        with self.assertRaisesRegex(ValueError, "peak_at_boundary"):
            audit.audit_fit_report(
                forged_report, records=env["records"],
                reference=env["reference"],
                cases={**env["fitted"], "Ep235": flipped})

    def test_calibration_only_fit_and_reference_protocol(self):
        env = self.env
        result = audit.fit_case(
            env["records"]["Ep134"], env["reference"])
        self.assertAlmostEqual(result["parameters"]["scale"], 0.4)
        self.assertAlmostEqual(result["parameters"]["gc_J_m2"], 16.0)
        self.assertAlmostEqual(result["parameters"]["travel_m"], 4e-5)
        self.assertEqual(
            result["reference_protocol"]["run_scope"],
            "reference_protocol")
        self.assertIn("reference_energy_balance", result)
        self.assertLessEqual(
            result["reference_energy_balance"]["max_pre_peak_gap_ratio"],
            audit.PRE_PEAK_GAP_RATIO_MAX)
        self.assertLessEqual(
            result["reference_energy_balance"]["max_gap_ratio"],
            audit.GLOBAL_GAP_RATIO_MAX)
        self.assertIn("energy_gap_global",
                      result["reference_energy_balance"]["checks"])
        for specimen in ("Ep235", "Ep121"):
            with self.subTest(specimen=specimen):
                with self.assertRaisesRegex(ValueError, "Ep134"):
                    audit.fit_case(
                        env["records"][specimen], env["reference"])
        mutations = {
            "mesh": lambda c: c.update(h_m=0.02),
            "gc": lambda c: c["at2"].__setitem__(0, 50.0),
            "bilateral": lambda c: c.update(bilateral_loading=True),
            "short": lambda c: c["history"].pop(),
            "width": lambda c: c.update(requested_width_m=0.01),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                broken = copy.deepcopy(env["reference"])
                mutate(broken)
                with self.assertRaises(ValueError):
                    audit.fit_case(env["records"]["Ep134"], broken)
        broken = copy.deepcopy(env["records"]["Ep134"])
        for row in broken["samples"]:
            row[0] *= 2.0
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            audit.fit_case(broken, env["reference"])


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = build_fixtures()

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = audit.main([str(item) for item in argv])
        return status, out.getvalue(), err.getvalue()

    def write(self, root, name, payload):
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_exit_codes_and_json_only_on_stdout(self):
        env = self.env
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = {}
            for specimen in ("Ep134", "Ep235", "Ep121"):
                files[specimen] = self.write(
                    root, f"{specimen}.json", env["records"][specimen])
            reference = self.write(root, "reference.json", env["reference"])
            short = self.write(root, "short.json", env["short"])
            ep134_case = self.write(
                root, "ep134-case.json", env["fitted"]["Ep134"])
            ep235_case = self.write(
                root, "ep235-case.json", env["fitted"]["Ep235"])
            report = self.write(root, "report.json", env["report"])
            complete = self.write(
                root, "complete.json", env["complete_report"])
            ep121_full = self.write(
                root, "ep121-full.json", env["full_ep121"])

            status, out, err = self.run_main(
                "record", files["Ep134"])
            self.assertEqual(status, 0, err)
            self.assertEqual(json.loads(out)["role"], "calibration")

            status, out, err = self.run_main(
                "reference", files["Ep134"], reference)
            self.assertEqual(status, 0, err)
            self.assertTrue(json.loads(out)["passed"])

            status, out, err = self.run_main(
                "fit", files["Ep134"], reference)
            self.assertEqual(status, 0, err)
            self.assertAlmostEqual(
                json.loads(out)["parameters"]["gc_J_m2"], 16.0)

            status, out, err = self.run_main(
                "history", files["Ep235"], ep235_case,
                "--reference", reference,
                "--calibration", files["Ep134"])
            self.assertEqual(status, 0, err)
            self.assertTrue(json.loads(out)["passed"])

            status, out, err = self.run_main(
                "history", files["Ep121"], short,
                "--reference", reference,
                "--calibration", files["Ep134"])
            self.assertEqual(status, 0, err)
            self.assertTrue(json.loads(out)["short_run"])

            bad_case = copy.deepcopy(env["fitted"]["Ep235"])
            bad_case["points"][bad_case["cells"][0][0]] = []
            bad_path = self.write(root, "bad-point.json", bad_case)
            status, out, err = self.run_main(
                "history", files["Ep235"], bad_path,
                "--reference", reference,
                "--calibration", files["Ep134"])
            self.assertEqual(status, 2)
            self.assertEqual(out, "")
            self.assertIn("error:", err)

            bad_work = copy.deepcopy(env["fitted"]["Ep235"])
            bad_work["history"][5]["work_trapezoid_J"] += 1.0
            bad_work_path = self.write(root, "bad-work.json", bad_work)
            status, out, err = self.run_main(
                "history", files["Ep235"], bad_work_path,
                "--reference", reference,
                "--calibration", files["Ep134"])
            self.assertEqual(status, 1, err)
            self.assertFalse(json.loads(out)["passed"])

            base_args = [
                "fit-report", report, "--reference", reference,
                "--record", f"Ep134={files['Ep134']}",
                "--record", f"Ep235={files['Ep235']}",
                "--record", f"Ep121={files['Ep121']}",
                "--case", f"Ep134={ep134_case}",
                "--case", f"Ep235={ep235_case}",
                "--short-case", short,
            ]
            status, out, err = self.run_main(*base_args)
            self.assertEqual(status, 1, err)
            payload = json.loads(out)
            self.assertFalse(payload["all_cases_solved"])
            self.assertEqual(payload["failed_controls"], ["Ep121"])
            self.assertEqual(
                payload["short_control"]["run_scope"],
                "Ep121_short_partial")

            complete_args = [
                "fit-report", complete, "--reference", reference,
                "--record", f"Ep134={files['Ep134']}",
                "--record", f"Ep235={files['Ep235']}",
                "--record", f"Ep121={files['Ep121']}",
                "--case", f"Ep134={ep134_case}",
                "--case", f"Ep235={ep235_case}",
                "--case", f"Ep121={ep121_full}",
            ]
            status, out, err = self.run_main(*complete_args)
            self.assertEqual(status, 0, err)
            self.assertTrue(json.loads(out)["all_cases_solved"])
            self.assertIsNone(json.loads(out)["short_control"])

            status, out, err = self.run_main(
                *complete_args, "--short-case", short)
            self.assertEqual(status, 0, err)
            complete_payload = json.loads(out)
            self.assertTrue(complete_payload["all_cases_solved"])
            self.assertEqual(complete_payload["failed_controls"], [])
            self.assertEqual(
                complete_payload["short_control"]["run_scope"],
                "Ep121_short_partial")
            self.assertFalse(
                complete_payload["short_control"]["complete_control"])

            list_record = root / "list.json"
            list_record.write_text("[]", encoding="utf-8")
            status, out, err = self.run_main(
                "fit-report", report, "--reference", reference,
                "--record", f"Ep134={files['Ep134']}",
                "--record", f"Ep235={list_record}",
                "--record", f"Ep121={files['Ep121']}",
                "--case", f"Ep134={ep134_case}",
                "--case", f"Ep235={ep235_case}")
            self.assertEqual(status, 2)
            self.assertEqual(out, "")
            self.assertIn("error:", err)
            self.assertNotIn("Traceback", err)

            invalid = root / "invalid.json"
            invalid.write_text("{not json", encoding="utf-8")
            status, out, err = self.run_main("record", invalid)
            self.assertEqual(status, 2)
            self.assertEqual(out, "")
            self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
