"""Light offline tests and mutations for the compact tie2d non-affine proof.

The fixture is fully synthetic and built with the existing offline helpers in
`test_nonaffine.py`; no Blood binary is invoked, no real heavy lock is taken,
and every temporary file lives under the caller's private TMPDIR.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nonaffine as na  # noqa: E402
import proof as pf  # noqa: E402
import test_nonaffine as tn  # noqa: E402


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _preflight_fixture(key, requested):
    required = na.GUARD_MIN_AVAILABLE_BYTES
    effective = 6 * 1024 ** 3
    levels = [{
        "level": 0,
        "node": "/synthetic/cgroup/test",
        "memory_max_bytes": None,
        "memory_high_bytes": None,
        "memory_current_bytes": 1024,
        "headroom_max_bytes": None,
        "headroom_high_bytes": effective,
        "swap_current_bytes": 0,
        "swap_max_bytes": None,
    }]
    return {
        "key": key,
        "report": {
            "host": {
                "memtotal_bytes": 16 * 1024 ** 3,
                "memavailable_bytes": 8 * 1024 ** 3,
            },
            "cgroup": {
                "cgroup_v2_verified": True,
                "ancestor_count": 1,
                "levels": levels,
                "mount_root_memory_interface": False,
                "effective_headroom_bytes": effective,
                "limiting_constraint": {
                    "level": 0,
                    "field": "memory.max",
                    "headroom_bytes": effective,
                },
                "finite_limit_present": True,
                "swap_excluded": True,
            },
            "effective_available_bytes": effective,
            "swap_excluded": True,
            "requested_bytes": requested,
            "minimum_available_bytes": required,
            "required_bytes": required,
            "margin_bytes": effective - required,
            "margin_ok": True,
            "lock": {
                "path": "/synthetic/fake-heavy.lock",
                "held": (
                    "caller must hold the exclusive flock around preflight "
                    "and solve"
                ),
            },
        },
    }


def _build_synthetic_report():
    plan = na.build_plan()
    plan_budget = plan["memory_budget"]
    case_reports = []
    recomputed_cases = []
    for domain in na.DOMAINS:
        for level in na.LEVELS:
            payload = tn._valid_case(domain, level)
            mesh, segments, rows = tn._assemble_stiffness(domain, level)
            raw = tn._raw_coupled_stdout(
                domain, level, payload, mesh, segments, rows
            )
            computed = na.evaluate_case(domain, level, payload)
            input_sha, input_size = pf.EXPECTED_INPUTS[na.case_key(domain, level)]
            stdout_sha = _sha_bytes(raw.encode("utf-8"))
            case = copy.deepcopy(computed)
            case.update({
                "solver_returncode": 0,
                "stdout": raw,
                "stderr": "",
                "stdout_sha256": stdout_sha,
                "stderr_sha256": pf.EMPTY_SHA256,
                "input_sha256": input_sha,
                "input_size_bytes": input_size,
                "model_input_sha256": input_sha,
                "model_input_size_bytes": input_size,
                "solver_evidence": {
                    "returncode": 0,
                    "stdout": raw,
                    "stderr": "",
                    "stdout_sha256": stdout_sha,
                    "stderr_sha256": pf.EMPTY_SHA256,
                },
            })
            case_reports.append(case)
            recomputed_cases.append(computed)
    study = na.evaluate_study(recomputed_cases)
    memory_budget = {
        "max_free_dofs": plan_budget["max_free_dofs"],
        "max_elements": plan_budget["max_elements"],
        "max_output_records": plan_budget["max_output_records"],
        "counted_total_dofs": plan_budget["counted_total_dofs"],
        "base_bytes": na.GUARD_BASE_BYTES,
        "dense_bytes_per_dof_squared": na.GUARD_DENSE_BYTES_PER_DOF_SQUARED,
        "element_bytes": na.GUARD_ELEMENT_BYTES,
        "parser_record_bytes": na.GUARD_PARSER_RECORD_BYTES,
        "parser_bytes": (
            na.GUARD_PARSER_RECORD_BYTES * plan_budget["max_output_records"]
        ),
        "estimated_peak_bytes": plan_budget["estimated_peak_bytes"],
        "safety_factor": na.GUARD_SAFETY_FACTOR,
        "reserve_bytes": na.GUARD_RESERVE_BYTES,
        "required_bytes": plan_budget["required_bytes"],
        "required_MiB": plan_budget["required_MiB"],
        "basis": "synthetic test budget mirroring the shared guard formula",
    }
    provenance = {
        "pilot_sha256": pf.EXPECTED_PILOT_SHA256,
        "pilot_path": "reinforced/pilot.py",
        "nonaffine_sha256": pf.EXPECTED_NONAFFINE_SHA256,
        "nonaffine_path": "reinforced/validation/tie2d_nonaffine/nonaffine.py",
        "git_state": {
            "commit": pf.EXPECTED_BASE_COMMIT,
            "branch": "main",
            "dirty": False,
            "status_entries": 0,
            "status_porcelain_sha256": pf.EMPTY_SHA256,
        },
        "preflight_commit": "af585a6",
        "preflight_path": na.GUARD_RELATIVE_PATH,
        "preflight_expected_sha256": pf.EXPECTED_PREFLIGHT_SHA256,
        "preflight_loaded_sha256": pf.EXPECTED_PREFLIGHT_SHA256,
    }
    binary_sha = _sha_bytes(b"synthetic reinforced binary")
    report = {
        "schema_version": na.SCHEMA_VERSION,
        "scope": plan["scope"],
        "binary": "reinforced/build/reinforced",
        "binary_sha256": binary_sha,
        "binary_size_bytes": 12345,
        "binary_prelock_sha256": binary_sha,
        "binary_verified_under_lock": True,
        "provenance": provenance,
        "memory_budget": memory_budget,
        "plan_memory_budget": plan["memory_budget"],
        "criteria": copy.deepcopy(plan["criteria"]),
        "complete": True,
        "passed": True,
        "preflights": [
            _preflight_fixture(case["key"], plan_budget["required_bytes"])
            for case in case_reports
        ],
        "cases": case_reports,
        "study": study,
    }
    report_bytes = json.dumps(
        report, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    report = json.loads(report_bytes.decode("utf-8"))
    return report, report_bytes, _sha_bytes(report_bytes), recomputed_cases


class NonAffineProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.report,
            cls.report_bytes,
            cls.report_sha,
            cls.recomputed_cases,
        ) = _build_synthetic_report()
        cls.proof = pf.build_proof(cls.report, cls.report_sha)

    def _report_copy(self):
        return copy.deepcopy(self.report)

    def test_positive_compact_proof(self):
        proof = self.proof
        self.assertIs(pf.assert_public_proof(proof), proof)
        json.dumps(proof, allow_nan=False)
        self.assertEqual(proof["kind"], pf.PROOF_KIND)
        self.assertEqual(proof["source_report_sha256"], self.report_sha)
        self.assertEqual(
            pf._canonical(proof["criteria"]), pf._canonical(na.CRITERIA)
        )
        self.assertEqual(proof["provenance"]["base_commit"], pf.EXPECTED_BASE_COMMIT)
        self.assertEqual(proof["provenance"]["pilot_sha256"],
                         pf.EXPECTED_PILOT_SHA256)
        self.assertEqual(proof["provenance"]["preflight_sha256"],
                         pf.EXPECTED_PREFLIGHT_SHA256)
        self.assertEqual(
            proof["criteria_sha256"],
            hashlib.sha256(pf._canonical(na.CRITERIA).encode()).hexdigest(),
        )
        self.assertEqual(len(proof["cases"]), 6)
        self.assertEqual(
            [case["key"] for case in proof["cases"]],
            list(pf.EXPECTED_KEYS),
        )
        self.assertEqual(len(proof["preflights"]), 6)
        for case in proof["cases"]:
            self.assertTrue(case["passed"])
            self.assertEqual(case["failures"], 0)
            self.assertEqual(len(case["raw"]["stdout_sha256"]), 64)
            self.assertNotIn("stdout", case)
            self.assertLessEqual(case["max_ratio"], 1.0)
            self.assertTrue(case["elasticity"]["all_steel_regime_elastic"])
            self.assertEqual(case["elasticity"]["max_damage"], 0.0)
            self.assertEqual(case["elasticity"]["max_kappa"], 0.0)
            self.assertEqual(
                case["elasticity"]["max_abs_steel_plastic_strain"], 0.0
            )
            self.assertEqual(case["elasticity"]["max_abs_steel_alpha"], 0.0)
            self.assertEqual(
                case["elasticity"]["max_abs_global_dissipation_J"], 0.0
            )
            self.assertEqual(len(case["reactions_by_step"]), 2)
            if case["domain"] == "trapezoid":
                self.assertGreaterEqual(case["nonaffinity"], na.NONAFFINITY_MIN)
            else:
                self.assertLessEqual(
                    case["nonaffinity"], na.AFFINE_NONAFFINITY_MAX
                )
        energies = proof["study"]["energies_J"]
        self.assertGreater(energies["trapezoid"]["L0"],
                           energies["trapezoid"]["L1"])
        self.assertGreater(energies["trapezoid"]["L1"],
                           energies["trapezoid"]["L2"])
        self.assertAlmostEqual(energies["rectangle"]["L0"], 0.534, places=12)
        self.assertEqual(len(proof["study"]["pairs"]), 6)
        for pair in proof["study"]["pairs"]:
            self.assertLessEqual(pair["abs_difference_over_tolerance"], 1.0)
        self.assertLessEqual(proof["study"]["max_ratio"], 1.0)
        self.assertIs(proof["interpretation"]["convergence_order_proven"], False)
        self.assertIs(proof["interpretation"]["experimental_validation"], False)
        self.assertIn("heterogeneity", proof["interpretation"]["nonaffinity_meaning"])
        self.assertEqual(proof["links"]["notice"], "RESULTATS.md")
        self.assertEqual(proof["links"]["generator"], "proof.py")
        serialized = pf._canonical(proof)
        for marker in ("/" + "home/", "/" + "tmp", "." + "private",
                       "work" + "trees", "# reinforced coupled"):
            self.assertNotIn(marker, serialized)

    def test_committed_proof_and_notice_links(self):
        proof_path = HERE / "PROOF.json"
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        pf.assert_public_proof(proof)
        self.assertEqual(proof["source_report_sha256"], pf.PINNED_REPORT_SHA256)
        self.assertEqual(proof["provenance"]["base_commit"],
                         pf.EXPECTED_BASE_COMMIT)
        self.assertEqual(proof["links"]["notice"], "RESULTATS.md")
        self.assertEqual(proof["links"]["generator"], "proof.py")
        notice = (HERE / "RESULTATS.md").read_text(encoding="utf-8")
        self.assertIn("PROOF.json", notice)
        self.assertIn("hétérogénéité", notice.lower())
        self.assertIn("pas une erreur", notice.lower())
        readme = (HERE / "README.md").read_text(encoding="utf-8")
        self.assertIn("5,994e-5", readme)
        self.assertIn("RESULTATS.md", readme)

    def test_provenance_mutations_rejected(self):
        mutations = {
            "schema": lambda r: r.__setitem__("schema_version", 2),
            "scope": lambda r: r.__setitem__("scope", r["scope"] + " extra"),
            "stopped": lambda r: r.__setitem__("stopped", {"reason": "x"}),
            "complete": lambda r: r.__setitem__("complete", False),
            "passed": lambda r: r.__setitem__("passed", False),
            "binary_sha_mismatch": lambda r: r.__setitem__(
                "binary_sha256", "0" * 64
            ),
            "binary_prelock_mismatch": lambda r: r.__setitem__(
                "binary_prelock_sha256", "1" * 64
            ),
            "binary_unverified": lambda r: r.__setitem__(
                "binary_verified_under_lock", False
            ),
            "binary_size": lambda r: r.__setitem__("binary_size_bytes", 0),
            "binary_missing": lambda r: r.pop("binary"),
            "pilot_sha": lambda r: r["provenance"].__setitem__(
                "pilot_sha256", "0" * 64
            ),
            "pilot_path": lambda r: r["provenance"].__setitem__(
                "pilot_path", "/" + "home/example/pilot.py"
            ),
            "nonaffine_sha": lambda r: r["provenance"].__setitem__(
                "nonaffine_sha256", "0" * 64
            ),
            "nonaffine_path": lambda r: r["provenance"].__setitem__(
                "nonaffine_path", "reinforced/other.py"
            ),
            "preflight_expected": lambda r: r["provenance"].__setitem__(
                "preflight_expected_sha256", "0" * 64
            ),
            "preflight_loaded": lambda r: r["provenance"].__setitem__(
                "preflight_loaded_sha256", "0" * 64
            ),
            "preflight_commit": lambda r: r["provenance"].__setitem__(
                "preflight_commit", "0000000"
            ),
            "preflight_path": lambda r: r["provenance"].__setitem__(
                "preflight_path", "reinforced/validation/other.py"
            ),
            "provenance_missing_key": lambda r: r["provenance"].pop(
                "pilot_sha256"
            ),
            "git_commit": lambda r: r["provenance"]["git_state"].__setitem__(
                "commit", "0" * 40
            ),
            "git_branch": lambda r: r["provenance"]["git_state"].__setitem__(
                "branch", "other"
            ),
            "git_dirty": lambda r: r["provenance"]["git_state"].__setitem__(
                "dirty", True
            ),
            "git_entries": lambda r: r["provenance"]["git_state"].__setitem__(
                "status_entries", 1
            ),
            "git_porcelain": lambda r: r["provenance"]["git_state"].__setitem__(
                "status_porcelain_sha256", "0" * 64
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                report = self._report_copy()
                mutate(report)
                with self.assertRaises(pf.ProofError):
                    pf.validate_provenance(report)

    def test_criteria_and_memory_mutations_rejected(self):
        mutations = {
            "criteria_energy": lambda r: r["criteria"].__setitem__(
                "energy_rel", 1e-8
            ),
            "criteria_nonaffinity": lambda r: r["criteria"].__setitem__(
                "nonaffinity_min", 0.0
            ),
            "criteria_levels": lambda r: r["criteria"].__setitem__(
                "levels", [0, 1, 2, 3]
            ),
            "criteria_missing": lambda r: r["criteria"].pop("work_rel"),
            "criteria_tolerance_text": lambda r: r["criteria"].__setitem__(
                "combined_tolerance", "looser"
            ),
            "plan_budget": lambda r: r["plan_memory_budget"].__setitem__(
                "required_bytes", r["plan_memory_budget"]["required_bytes"] + 1
            ),
            "budget_required": lambda r: r["memory_budget"].__setitem__(
                "required_bytes", r["memory_budget"]["required_bytes"] + 1
            ),
            "budget_peak": lambda r: r["memory_budget"].__setitem__(
                "estimated_peak_bytes",
                r["memory_budget"]["estimated_peak_bytes"] + 1,
            ),
            "budget_base": lambda r: r["memory_budget"].__setitem__(
                "base_bytes", 0
            ),
            "budget_mib": lambda r: r["memory_budget"].__setitem__(
                "required_MiB", r["memory_budget"]["required_MiB"] + 1.0
            ),
            "budget_parser": lambda r: r["memory_budget"].__setitem__(
                "parser_bytes", r["memory_budget"]["parser_bytes"] + 1
            ),
            "budget_safety": lambda r: r["memory_budget"].__setitem__(
                "safety_factor", 3
            ),
            "budget_basis": lambda r: r["memory_budget"].__setitem__(
                "basis", ""
            ),
            "budget_missing": lambda r: r["memory_budget"].pop("reserve_bytes"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                report = self._report_copy()
                mutate(report)
                with self.assertRaises(pf.ProofError):
                    pf.validate_criteria_and_memory(report)

    def test_preflight_mutations_rejected(self):
        mutations = {
            "count": lambda r: r["preflights"].pop(),
            "order": lambda r: r["preflights"].reverse(),
            "error_entry": lambda r: (
                r["preflights"][0].pop("report"),
                r["preflights"][0].__setitem__("error", "refused"),
            ),
            "requested": lambda r: r["preflights"][0]["report"].__setitem__(
                "requested_bytes",
                r["preflights"][0]["report"]["requested_bytes"] + 1,
            ),
            "required": lambda r: r["preflights"][0]["report"].__setitem__(
                "required_bytes", na.GUARD_MIN_AVAILABLE_BYTES - 1
            ),
            "minimum": lambda r: r["preflights"][0]["report"].__setitem__(
                "minimum_available_bytes", na.GUARD_MIN_AVAILABLE_BYTES - 1
            ),
            "effective_below": lambda r: r["preflights"][0]["report"].__setitem__(
                "effective_available_bytes", 1
            ),
            "margin_value": lambda r: r["preflights"][0]["report"].__setitem__(
                "margin_bytes",
                r["preflights"][0]["report"]["margin_bytes"] + 1,
            ),
            "margin_flag": lambda r: r["preflights"][0]["report"].__setitem__(
                "margin_ok", False
            ),
            "swap_flag": lambda r: r["preflights"][0]["report"].__setitem__(
                "swap_excluded", False
            ),
            "host_order": lambda r: r["preflights"][0]["report"]["host"].__setitem__(
                "memavailable_bytes", 17 * 1024 ** 3
            ),
            "effective_host": lambda r: r["preflights"][0]["report"].__setitem__(
                "host", {"memtotal_bytes": 8 * 1024 ** 3,
                         "memavailable_bytes": 1024}
            ),
            "cgroup_flag": lambda r: r["preflights"][0]["report"]["cgroup"].__setitem__(
                "cgroup_v2_verified", False
            ),
            "cgroup_swap": lambda r: r["preflights"][0]["report"]["cgroup"].__setitem__(
                "swap_excluded", False
            ),
            "cgroup_finite": lambda r: r["preflights"][0]["report"]["cgroup"].__setitem__(
                "finite_limit_present", False
            ),
            "cgroup_count": lambda r: r["preflights"][0]["report"]["cgroup"].__setitem__(
                "ancestor_count", 2
            ),
            "cgroup_levels": lambda r: r["preflights"][0]["report"]["cgroup"]["levels"].pop(),
            "cgroup_headroom": lambda r: r["preflights"][0]["report"]["cgroup"].__setitem__(
                "effective_headroom_bytes",
                r["preflights"][0]["report"]["cgroup"]["effective_headroom_bytes"] + 1,
            ),
            "limiting_field": lambda r: r["preflights"][0]["report"]["cgroup"][
                "limiting_constraint"
            ].__setitem__("field", "memory.swap.max"),
            "limiting_level": lambda r: r["preflights"][0]["report"]["cgroup"][
                "limiting_constraint"
            ].__setitem__("level", 99),
            "limiting_headroom": lambda r: r["preflights"][0]["report"]["cgroup"][
                "limiting_constraint"
            ].__setitem__(
                "headroom_bytes",
                r["preflights"][0]["report"]["cgroup"]["limiting_constraint"][
                    "headroom_bytes"
                ] + 1,
            ),
            "lock_path": lambda r: r["preflights"][0]["report"]["lock"].__setitem__(
                "path", ""
            ),
            "lock_held": lambda r: r["preflights"][0]["report"]["lock"].pop("held"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                report = self._report_copy()
                mutate(report)
                with self.assertRaises(pf.ProofError):
                    pf.validate_preflights(report)

    def test_case_mutations_rejected(self):
        base_case = self.report["cases"][0]

        def assert_rejected(mutate):
            case = copy.deepcopy(base_case)
            mutate(case)
            with self.assertRaises(pf.ProofError):
                pf.validate_case(case, "trapezoid|L0")

        mutations = {
            "key": lambda c: c.__setitem__("key", "trapezoid|L1"),
            "passed": lambda c: c.__setitem__("passed", False),
            "failures": lambda c: c.__setitem__(
                "failures", [{"category": "force", "field": "x"}]
            ),
            "empty_stdout": lambda c: c.__setitem__("stdout", ""),
            "stderr": lambda c: c.__setitem__("stderr", "warning"),
            "returncode": lambda c: c.__setitem__("solver_returncode", 1),
            "stdout_sha": lambda c: c.__setitem__("stdout_sha256", "0" * 64),
            "stderr_sha": lambda c: c.__setitem__("stderr_sha256", "0" * 64),
            "evidence_stdout": lambda c: c["solver_evidence"].__setitem__(
                "stdout", c["stdout"] + "# extra\n"
            ),
            "evidence_returncode": lambda c: c["solver_evidence"].__setitem__(
                "returncode", 1
            ),
            "evidence_sha": lambda c: c["solver_evidence"].__setitem__(
                "stdout_sha256", "0" * 64
            ),
            "input_sha": lambda c: c.__setitem__("input_sha256", "0" * 64),
            "input_size": lambda c: c.__setitem__(
                "input_size_bytes", c["input_size_bytes"] + 1
            ),
            "model_input_sha": lambda c: c.__setitem__(
                "model_input_sha256", "0" * 64
            ),
            "stored_energy": lambda c: c.__setitem__(
                "stored_energy_J", c["stored_energy_J"] * 1.01
            ),
            "energy_by_step": lambda c: c["stored_energy_by_step_J"].__setitem__(
                1, c["stored_energy_by_step_J"][1] * 1.01
            ),
            "nonaffinity": lambda c: c.__setitem__("nonaffinity", 0.0),
            "max_ratio": lambda c: c["max_ratios"].__setitem__(
                "equilibrium:free_residual_bound", 2.0
            ),
            "geometry": lambda c: c["geometry"].__setitem__(
                "area_m2", c["geometry"]["area_m2"] + 1e-3
            ),
            "final_displacements": lambda c: c["final_displacements"].__setitem__(
                0, c["final_displacements"][0] + 1e-6
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                assert_rejected(mutate)

        def mutate_raw_between_thresholds(case):
            lines = case["stdout"].splitlines()
            for index, line in enumerate(lines):
                fields = line.split()
                if (
                    len(fields) == 18
                    and fields[0] == "concrete"
                    and fields[1] == "1"
                    and fields[2] == "0"
                ):
                    fields[9] = tn._fmt(float(fields[9]) * (1.0 + 5e-9))
                    lines[index] = " ".join(fields)
                    raw = "\n".join(lines) + "\n"
                    sha = _sha_bytes(raw.encode("utf-8"))
                    case["stdout"] = raw
                    case["stdout_sha256"] = sha
                    case["solver_evidence"]["stdout"] = raw
                    case["solver_evidence"]["stdout_sha256"] = sha
                    return
            raise AssertionError("raw concrete line not found")

        with self.subTest(mutation="raw_between_thresholds"):
            assert_rejected(mutate_raw_between_thresholds)

        def mutate_raw_truncated(case):
            raw = case["stdout"].rsplit("\n", 2)[0] + "\n"
            sha = _sha_bytes(raw.encode("utf-8"))
            case["stdout"] = raw
            case["stdout_sha256"] = sha
            case["solver_evidence"]["stdout"] = raw
            case["solver_evidence"]["stdout_sha256"] = sha

        with self.subTest(mutation="raw_truncated"):
            assert_rejected(mutate_raw_truncated)

    def test_sequence_study_and_nonfinite_mutations_rejected(self):
        header_mutations = {
            "missing_header_key": lambda r: r.pop("study"),
            "missing_case": lambda r: r["cases"].pop(),
            "reordered_cases": lambda r: r["cases"].reverse(),
            "nonfinite_case": lambda r: r["cases"][0].__setitem__(
                "stored_energy_J", float("nan")
            ),
            "duplicate_case": lambda r: r["cases"].__setitem__(
                1, copy.deepcopy(r["cases"][0])
            ),
        }
        for label, mutate in header_mutations.items():
            with self.subTest(mutation=label):
                report = self._report_copy()
                mutate(report)
                with self.assertRaises(pf.ProofError):
                    pf.build_proof(report, self.report_sha)

        study_mutations = {
            "passed": lambda r: r["study"].__setitem__("passed", False),
            "failures": lambda r: r["study"].__setitem__(
                "failures", [{"category": "study", "field": "x"}]
            ),
            "difference": lambda r: r["study"]["details"]["pairs"][
                "trapezoid|L0-L1"
            ].__setitem__("difference_J", 1e-3),
            "Q": lambda r: r["study"]["details"]["pairs"][
                "trapezoid|L0-L1"
            ].__setitem__(
                "Q_J",
                r["study"]["details"]["pairs"]["trapezoid|L0-L1"]["Q_J"] * 2,
            ),
            "missing_pair": lambda r: r["study"]["details"]["pairs"].pop(
                "rectangle|L0-L2"
            ),
            "max_ratio": lambda r: r["study"]["max_ratios"].__setitem__(
                next(iter(r["study"]["max_ratios"])), 1.5
            ),
        }
        for label, mutate in study_mutations.items():
            with self.subTest(mutation=label):
                report = self._report_copy()
                mutate(report)
                with self.assertRaises(pf.ProofError):
                    pf.validate_study(report, self.recomputed_cases)

        increasing_cases = copy.deepcopy(self.recomputed_cases)
        for case in increasing_cases:
            if case["key"] == "trapezoid|L2":
                case["stored_energy_J"] = 1.0
        increasing_study = na.evaluate_study(increasing_cases)
        report = self._report_copy()
        report["study"] = increasing_study
        with self.assertRaises(pf.ProofError):
            pf.validate_study(report, increasing_cases)

        shifted_cases = copy.deepcopy(self.recomputed_cases)
        for case in shifted_cases:
            if case["key"] == "trapezoid|L2":
                case["final_displacements"] = [
                    value * 1.5 for value in case["final_displacements"]
                ]
        shifted_study = na.evaluate_study(shifted_cases)
        report = self._report_copy()
        report["study"] = shifted_study
        with self.assertRaises(pf.ProofError):
            pf.validate_study(report, shifted_cases)

    def test_public_proof_sanitizer_and_cli(self):
        sanitizer_mutations = {
            "private_path": lambda p: p["provenance"].__setitem__(
                "pilot_path", "/" + "home/example/pilot.py"
            ),
            "absolute_path": lambda p: p["interpretation"].__setitem__(
                "scope_kind", "/" + "tmp/result"
            ),
            "private_word": lambda p: p["provenance"].__setitem__(
                "branch", "." + "private-branch"
            ),
            "raw_stdout_key": lambda p: p["cases"][0].__setitem__(
                "stdout", "raw output"
            ),
            "raw_binary_key": lambda p: p.__setitem__("binary", "path"),
            "newline": lambda p: p["interpretation"].__setitem__(
                "scope_kind", "line one\nline two"
            ),
            "nan": lambda p: p["memory"].__setitem__(
                "required_MiB", float("nan")
            ),
            "null": lambda p: p["memory"].__setitem__("required_bytes", None),
            "long_string": lambda p: p["interpretation"].__setitem__(
                "scope_kind", "a" * 2050
            ),
            "oversize_proof": lambda p: p.__setitem__(
                "extra", ["x" * 2000 for _ in range(40)]
            ),
        }
        for label, mutate in sanitizer_mutations.items():
            with self.subTest(mutation=label):
                proof = copy.deepcopy(self.proof)
                mutate(proof)
                with self.assertRaises(pf.ProofError):
                    pf.assert_public_proof(proof)

        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            report_path = temp / "report.json"
            report_path.write_bytes(self.report_bytes)
            out_path = temp / "proof.json"
            self.assertEqual(
                pf.main([
                    "--report", str(report_path),
                    "--out", str(out_path),
                    "--report-sha256", self.report_sha,
                ]),
                0,
            )
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")),
                self.proof,
            )
            self.assertEqual(
                pf.main([
                    "--report", str(report_path),
                    "--verify-proof", str(out_path),
                    "--report-sha256", self.report_sha,
                ]),
                0,
            )
            wrong_out = temp / "wrong.json"
            self.assertEqual(
                pf.main([
                    "--report", str(report_path),
                    "--out", str(wrong_out),
                    "--report-sha256", "0" * 64,
                ]),
                2,
            )
            self.assertFalse(wrong_out.exists())
            tampered = json.loads(out_path.read_text(encoding="utf-8"))
            tampered["study"]["passed"] = False
            tampered_path = temp / "tampered.json"
            tampered_path.write_text(
                json.dumps(tampered), encoding="utf-8"
            )
            self.assertEqual(
                pf.main([
                    "--report", str(report_path),
                    "--verify-proof", str(tampered_path),
                    "--report-sha256", self.report_sha,
                ]),
                2,
            )
            nan_report = temp / "nan.json"
            nan_report.write_text(
                self.report_bytes.decode("utf-8").replace(
                    '"required_MiB": 404.27545166015625',
                    '"required_MiB": NaN',
                    1,
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                pf.main(["--report", str(nan_report), "--out", str(temp / "x.json")]),
                2,
            )


if __name__ == "__main__":
    unittest.main()
