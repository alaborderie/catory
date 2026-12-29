"""Offline generator for the compact bisect-3 refusal record.

This module records the single refused bisect-3 launch distinctly from any
success proof.  It never launches the solver, never fabricates accepted
bisect-3 fields or steps and copies no private path into the proof.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h8_refinement as study  # noqa: E402

SCHEMA = "h8_bisect3_refusal_v1"
SUCCESS_SCHEMA = "h8_bisect3_offline_review_v1"
PLAN_SCHEMA = "h8_bisect3_localization_plan_v1"
PROOF1_SCHEMA = "h8_bisect1_offline_review_v1"
PROOF2_SCHEMA = "h8_bisect2_offline_review_v1"
HEX_COMMIT = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")

EXPECTED_ARCHIVE_SHA256 = (
    "842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859")
HISTORICAL_BISECT1_PROOF_SHA256 = (
    "2dd3757ac60901e07f02ee092357c627d11b725848ead4acd064c3f77f7dfb5f")
HISTORICAL_BISECT2_PROOF_SHA256 = (
    "158bacac4d56407f43b55ea87bc9b96ee293353ea7d424e900343b07d7ac7643")

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
EXPECTED_SOLVER_RETURNCODE = 1
PILOT_CLI_REFUSAL_EXIT_CODE = 2
EXPECTED_FAILURE_FRACTION = 1.0
EXPECTED_ITERATION = 50
EXPECTED_NEWTON = 50
ALTERNATION_LIMIT = 500
NEWTON_CORRECTION_LIMIT = 50
NEWTON_TARGET_RESIDUAL = 1e-11
EXPECTED_RESIDUAL_AFTER_ALLOWANCE = 1.1690266600430535e-10
EXPECTED_RESIDUAL_BEFORE_ALLOWANCE = 3.4741692433809243e-10

STDERR_RE = re.compile(
    r"^plane: at2 spectral fraction "
    r"(?P<fraction>[0-9]+(?:\.[0-9]+)?): iteration "
    r"(?P<iteration>[0-9]+): Newton (?P<newton>[0-9]+): "
    r"fixed-damage Newton did not converge "
    r"\(residual (?P<residual>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?), "
    r"before displacement allowance "
    r"(?P<before>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\)\n?$")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_json(path, label):
    path = Path(path)
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON") from error
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def _field(obj, key, label):
    _require(isinstance(obj, dict) and key in obj,
             f"{label} missing {key}")
    return obj[key]


def _nested(obj, path, label):
    current = obj
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            raise ValueError(f"{label} missing {path}")
        current = current[key]
    return current


def _number(value, label):
    _require(isinstance(value, (int, float))
             and not isinstance(value, bool)
             and math.isfinite(value),
             f"{label} must be a finite number")
    return float(value)


def _safe_child(run_dir, name, label):
    _require(isinstance(name, str) and bool(name)
             and Path(name).name == name,
             f"invalid run {label} file name")
    path = run_dir / name
    _require(path.resolve().parent == run_dir.resolve(),
             f"run {label} file escapes work directory")
    return path


def _metric_summary(metric, label):
    _require(isinstance(metric, dict), f"{label} metric missing")
    return {
        "samples": _field(metric, "samples", label),
        "max_abs_difference": _field(metric, "max_abs_difference", label),
        "max_relative_difference": _field(
            metric, "max_relative_difference", label),
        "max_normalised_change": _field(
            metric, "max_normalised_change", label),
        "violations": _field(metric, "violations", label),
        "pass": _field(metric, "pass", label)}


def _failing_metrics(metrics, label):
    _require(isinstance(metrics, dict) and bool(metrics),
             f"{label} metrics missing")
    return {
        field: _metric_summary(metric, f"{label}.{field}")
        for field, metric in metrics.items()
        if metric.get("pass") is not True}


def _validate_plan_attestation(
        plan_path, frozen_plan_path, pilot_source_path, attestation_path,
        run_path, expected_pilot_commit):
    _require(isinstance(expected_pilot_commit, str)
             and bool(HEX_COMMIT.fullmatch(expected_pilot_commit)),
             "expected-pilot-commit must be a full launch HEAD")
    plan, plan_sha = _load_json(plan_path, "bisect-3 launch plan")
    attestation, attestation_sha = _load_json(
        attestation_path, "launch attestation")
    frozen_plan_sha = _sha_file(frozen_plan_path)
    pilot_source_sha = _sha_file(pilot_source_path)

    _require(plan.get("schema") == PLAN_SCHEMA,
             "launch plan schema mismatch")
    _require(plan.get("level") == "bisect-3",
             "launch plan level mismatch")
    _require(plan.get("status") == "prepared_not_launched",
             "launch plan status mismatch")
    _require(plan.get("input_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"],
             "launch plan input SHA-256 mismatch")
    _require(_nested(plan, "archive.sha256", "launch plan")
             == EXPECTED_ARCHIVE_SHA256,
             "launch plan archive SHA-256 mismatch")
    _require(_nested(plan, "binary.sha256", "launch plan")
             == study.H8_SOLVER_SHA256,
             "launch plan binary SHA-256 mismatch")
    _require(_nested(plan, "baseline.file_sha256", "launch plan")
             == study.H8_DIRECT_SHA256
             and _nested(plan, "baseline.canonical_sha256", "launch plan")
             == study.H8_DIRECT_CANONICAL_SHA256,
             "launch plan baseline identity mismatch")
    frozen = _nested(plan, "frozen_protocol", "launch plan")
    _require(frozen.get("thresholds_modified") is False,
             "launch plan modifies frozen thresholds")
    _require(frozen.get("plan_sha256") == frozen_plan_sha,
             "launch plan frozen plan SHA-256 mismatch")
    _require(frozen.get("mechanical_residual_max")
             == study.MECHANICAL_TOLERANCE
             and frozen.get("damage_residual_max")
             == study.DAMAGE_TOLERANCE
             and frozen.get("stability_relative_tolerance")
             == study.STABILITY_REL
             and frozen.get("convergence_relative_tolerance")
             == study.CONVERGENCE_REL
             and frozen.get("target_grid_resolution")
             == study.TARGET_GRID_RESOLUTION,
             "launch plan threshold values differ from frozen protocol")
    _require(_nested(plan, "localization_only.no_stability_or_convergence_claim",
                     "launch plan") is True,
             "launch plan loses localization-only no-claim flag")
    launch = _nested(plan, "launch", "launch plan")
    _require(launch.get("launch_count") == 1
             and launch.get("single_level_only") is True
             and launch.get("no_retry") is True
             and launch.get("stop_on_first_refusal") is True
             and launch.get("fresh_work_directory_required") is True,
             "launch plan does not enforce one launch and no retry")
    timeout = _number(launch.get("timeout_requested_s"), "plan timeout")
    _require(timeout > 0, "launch plan timeout must be positive")
    memory_plan = _nested(plan, "launch.memory_preflight", "launch plan")
    _require(_number(memory_plan.get("minimum_bytes"),
                     "plan memory minimum") >= study.MEMORY_REQUIRED_BYTES,
             "launch plan memory minimum below frozen 4 GiB requirement")
    _require(memory_plan.get("swap_excluded") is True,
             "launch plan memory preflight must exclude swap")
    virtual_plan = _number(_nested(
        plan, "launch.virtual_memory_limit_bytes", "launch plan"),
        "plan virtual memory limit")
    _require(virtual_plan == study.SOLVER_VIRTUAL_MEMORY_LIMIT_BYTES,
             "launch plan virtual memory limit differs from frozen 4 GiB")
    fractions = _field(plan, "fractions", "launch plan")
    _require(isinstance(fractions, list)
             and plan.get("steps") == len(fractions) == 27
             and fractions[-1] == 1.0,
             "launch plan fraction grid is not the frozen 27-step grid")

    _require(attestation.get("schema") == "h8_launch_attestation_v1",
             "attestation schema mismatch")
    _require(attestation.get("level") == "bisect-3",
             "attestation level mismatch")
    _require(attestation.get("launch_plan_schema") == PLAN_SCHEMA,
             "attestation launch plan schema mismatch")
    operator = attestation.get("operator")
    _require(isinstance(operator, str) and bool(operator.strip()),
             "attestation operator missing or empty")
    head = attestation.get("pilot_commit")
    _require(isinstance(head, str) and bool(HEX_COMMIT.fullmatch(head)),
             "attestation declared pilot HEAD invalid")
    _require(head == expected_pilot_commit,
             "attestation declared pilot HEAD differs from expected")
    _require(attestation.get("launch_plan_sha256") == plan_sha,
             "attestation launch plan SHA-256 mismatch")
    _require(attestation.get("frozen_plan_sha256") == frozen_plan_sha,
             "attestation frozen plan SHA-256 mismatch")
    _require(attestation.get("pilot_source_sha256") == pilot_source_sha,
             "attestation pilot source SHA-256 mismatch")
    _require(attestation.get("archive_sha256") == EXPECTED_ARCHIVE_SHA256,
             "attestation archive SHA-256 mismatch")
    _require(attestation.get("binary_sha256") == study.H8_SOLVER_SHA256,
             "attestation binary SHA-256 mismatch")
    _require(attestation.get("input_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"],
             "attestation input SHA-256 mismatch")
    _require(attestation.get("model_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"],
             "attestation model SHA-256 mismatch")
    _require(attestation.get("baseline_file_sha256")
             == study.H8_DIRECT_SHA256
             and attestation.get("baseline_canonical_sha256")
             == study.H8_DIRECT_CANONICAL_SHA256,
             "attestation baseline identity mismatch")
    _require(attestation.get("git_worktree_clean") is True,
             "attestation does not declare clean git worktree")
    _require(attestation.get("work_dir_absent_at_attestation") is True,
             "attestation work directory was not absent")
    _require(attestation.get("attestation_external_to_fresh_work_dir") is True,
             "attestation is not external to fresh work directory")
    _require(attestation.get("fresh_work_directory_required") is True,
             "attestation does not require fresh work directory")
    _require(attestation.get("timeout_requested_s") == timeout,
             "attestation timeout differs from launch plan")
    command = attestation.get("command")
    _require(isinstance(command, list)
             and all(isinstance(part, str) for part in command),
             "attestation command missing")
    _require("run" in command and "--levels" in command,
             "attestation command is not a run command")
    levels_index = command.index("--levels")
    _require(levels_index + 1 < len(command)
             and command[levels_index + 1] == "bisect-3",
             "attestation command level mismatch")
    _require("--retry" not in command,
             "attestation command contains a retry option")

    run_dir = Path(run_path).resolve().parent
    attestation_file = Path(attestation_path).resolve()
    _require(Path(str(attestation.get("work_dir", ""))).resolve()
             == run_dir,
             "attestation work_dir does not match run directory")
    _require(Path(str(attestation.get("attestation_path", ""))).resolve()
             == attestation_file,
             "attestation path field mismatch")
    _require(attestation_file
             == Path(str(run_dir) + ".attestation.json"),
             "attestation is not external beside fresh work directory")
    return {
        "plan": plan, "plan_sha256": plan_sha,
        "attestation": attestation,
        "attestation_sha256": attestation_sha,
        "frozen_plan_sha256": frozen_plan_sha,
        "pilot_source_sha256": pilot_source_sha,
        "operator": operator.strip(),
        "declared_head": head,
        "expected_pilot_commit": expected_pilot_commit,
        "timeout_requested_s": timeout,
        "virtual_memory_limit_bytes": virtual_plan,
        "plan_fraction_count": len(fractions),
        "fraction_at_failure_expected": fractions[-1]}


def _parse_stderr(stderr_bytes):
    try:
        text = stderr_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("stderr.txt is not valid UTF-8") from error
    match = STDERR_RE.fullmatch(text)
    _require(match is not None,
             "stderr diagnostic does not match the recorded refusal format")
    fraction = float(match.group("fraction"))
    iteration = int(match.group("iteration"))
    newton = int(match.group("newton"))
    residual = float(match.group("residual"))
    before = float(match.group("before"))
    _require(math.isfinite(residual) and math.isfinite(before),
             "stderr residual values must be finite")
    _require(fraction == EXPECTED_FAILURE_FRACTION,
             "stderr failure fraction differs from 1.0")
    _require(iteration == EXPECTED_ITERATION,
             "stderr iteration differs from 50")
    _require(newton == EXPECTED_NEWTON,
             "stderr Newton count differs from 50")
    _require(residual == EXPECTED_RESIDUAL_AFTER_ALLOWANCE,
             "stderr residual differs from the recorded refusal")
    _require(before == EXPECTED_RESIDUAL_BEFORE_ALLOWANCE,
             "stderr before-allowance residual differs from the recorded refusal")
    tolerance = study.MECHANICAL_TOLERANCE
    _require(tolerance == 1e-10,
             "frozen mechanical tolerance differs from 1e-10")
    _require(residual > tolerance,
             "stderr residual does not exceed the mechanical tolerance")
    _require(before > tolerance and residual < before,
             "stderr before/after displacement residual ordering invalid")
    excess_percent = (residual - tolerance) / tolerance * 100.0
    return {
        "source": "stderr.txt",
        "stderr_text": text,
        "spectral_fraction": fraction,
        "iteration": iteration,
        "newton_count": newton,
        "fixed_damage_newton_converged": False,
        "failure_stage": "fixed-damage Newton did not converge",
        "residual_after_displacement_allowance": residual,
        "residual_before_displacement_allowance": before,
        "residual_units": "dimensionless",
        "mechanical_tolerance": tolerance,
        "tolerance_exceeded_after_displacement_allowance": True,
        "tolerance_excess_percent_after_displacement_allowance": (
            excess_percent),
        "newton_target_residual": NEWTON_TARGET_RESIDUAL,
        "residual_over_newton_target_factor": (
            residual / NEWTON_TARGET_RESIDUAL),
        "pre_displacement_allowance_note": (
            "the residual before displacement allowance retains the "
            "deformation tolerance; the two maxima may lie on different DOFs"),
        "alternation_counter": {
            "used": iteration, "limit": ALTERNATION_LIMIT},
        "newton_correction_cap": {
            "used": newton, "limit": NEWTON_CORRECTION_LIMIT},
        "alternation_and_newton_cap_distinct": True,
        "preceding_planned_fraction_count": None}


def _validate_run_and_artifacts(run_path, stderr_path, stdout_path,
                                model_path, checks):
    run_dir = Path(run_path).resolve().parent
    run, run_sha = _load_json(run_path, "run.json")
    plan = checks["plan"]
    attestation = checks["attestation"]
    timeout = checks["timeout_requested_s"]
    virtual_plan = checks["virtual_memory_limit_bytes"]

    _require(run.get("level") == "bisect-3", "run level mismatch")
    _require(run.get("status") == "solver_failed",
             "refused run must have solver_failed status")
    code = run.get("returncode")
    _require(isinstance(code, int) and not isinstance(code, bool)
             and code == EXPECTED_SOLVER_RETURNCODE,
             "run solver returncode differs from recorded code 1")
    _require(run.get("error") == f"compute process ended with code {code}",
             "run refusal error text mismatch")
    _require(run.get("timed_out") is False and run.get("group_reaped") is True,
             "run did not finish cleanly with reaped group")
    _require(run.get("interrupted_signal") is None,
             "run was interrupted by a signal")
    _require(run.get("simulation_sha256") is None,
             "refused run must not carry a simulation SHA-256")
    _require(run.get("validation") is None,
             "refused run must not carry accepted validation")
    run_timeout = _number(run.get("timeout_requested_s"),
                          "run timeout_requested_s")
    _require(run_timeout == timeout,
             "run timeout_requested_s differs from plan/attestation")
    hard_timeout = _number(run.get("hard_timeout_s"),
                           "run hard_timeout_s")
    _require(hard_timeout == timeout + study.CHILD_TIMEOUT_MARGIN_S,
             "run hard_timeout_s differs from timeout plus margin")
    run_virtual = _number(run.get("virtual_memory_limit_bytes"),
                          "run virtual_memory_limit_bytes")
    _require(run_virtual == virtual_plan,
             "run virtual memory limit differs from plan")
    run_effective = _number(
        run.get("virtual_memory_limit_effective_bytes"),
        "run virtual_memory_limit_effective_bytes")
    _require(0 < run_effective <= run_virtual,
             "run effective virtual memory limit is out of range")
    duration = _number(run.get("duration_s"), "run duration_s")
    peak_rss = _number(run.get("peak_rss_kib"), "run peak_rss_kib")
    _require(duration >= 0 and peak_rss >= 0,
             "run duration or peak RSS invalid")
    lock = _field(run, "lock", "run")
    _require(lock.get("acquired") is True
             and lock.get("fd_passed_to_compute_child") is True,
             "run lock was not acquired and passed to compute child")

    run_memory = _nested(run, "preflight.memory", "run")
    required = _number(run_memory.get("required_bytes"),
                       "run preflight required_bytes")
    minimum = _number(run_memory.get("minimum_required_bytes"),
                     "run preflight minimum")
    available = _number(run_memory.get("effective_available_bytes"),
                        "run preflight effective available")
    _require(required >= study.MEMORY_REQUIRED_BYTES
             and minimum >= study.MEMORY_REQUIRED_BYTES,
             "run preflight memory minimum/required below 4 GiB")
    _require(available >= required,
             "run preflight effective available below required")
    _require(run_memory.get("swap_excluded") is True,
             "run preflight memory must exclude swap")
    _require(run_memory.get("margin_ok") is True,
             "run preflight memory margin not ok")
    _require(run.get("preflight", {}).get("model_file_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"],
             "run preflight model SHA-256 mismatch")
    static = _nested(run, "preflight.static_under_lock", "run")
    _require(static.get("level") == "bisect-3"
             and static.get("input_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"]
             and static.get("input_model_matches_frozen_sha") is True,
             "run static preflight input identity mismatch")
    _require(static.get("archive_sha256") == EXPECTED_ARCHIVE_SHA256
             and static.get("binary_sha256") == study.H8_SOLVER_SHA256,
             "run static preflight archive/binary identity mismatch")
    _require(static.get("baseline_file_sha256") == study.H8_DIRECT_SHA256
             and static.get("baseline_canonical_sha256")
             == study.H8_DIRECT_CANONICAL_SHA256,
             "run static preflight baseline identity mismatch")
    static_model = _nested(static, "model", "run")
    _require(static_model.get("sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"]
             and static_model.get("nodes") == study.H8_MESH["nodes"]
             and static_model.get("triangles") == study.H8_MESH["triangles"]
             and static_model.get("points_sha256")
             == study.H8_MESH["points_sha256"]
             and static_model.get("cells_sha256")
             == study.H8_MESH["cells_sha256"],
             "run static preflight model mesh identity mismatch")

    _require(run.get("input_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"]
             == attestation.get("input_sha256")
             == plan.get("input_sha256"),
             "run input SHA-256 differs from plan/attestation")
    _require(run.get("binary_sha256") == study.H8_SOLVER_SHA256
             == attestation.get("binary_sha256"),
             "run binary SHA-256 differs from plan/attestation")

    stdout_file = _field(run, "stdout_file", "run")
    stderr_file = _field(run, "stderr_file", "run")
    input_file = _field(run, "input_file", "run")
    output_file = run.get("output_file", stdout_file)
    _require(output_file == stdout_file,
             "run output_file differs from stdout_file")
    run_stdout = _safe_child(run_dir, stdout_file, "stdout_file")
    run_stderr = _safe_child(run_dir, stderr_file, "stderr_file")
    run_model = _safe_child(run_dir, input_file, "input_file")
    _require(Path(stdout_path).resolve() == run_stdout.resolve(),
             "supplied stdout path differs from run stdout_file")
    _require(Path(stderr_path).resolve() == run_stderr.resolve(),
             "supplied stderr path differs from run stderr_file")
    _require(Path(model_path).resolve() == run_model.resolve(),
             "supplied model path differs from run input_file")
    _require(run_stdout.is_file() and run_stderr.is_file()
             and run_model.is_file(),
             "run stdout/stderr/model files are missing")

    stdout_bytes = run_stdout.read_bytes()
    stderr_bytes = run_stderr.read_bytes()
    model_bytes = run_model.read_bytes()
    stdout_sha = hashlib.sha256(stdout_bytes).hexdigest()
    stderr_sha = hashlib.sha256(stderr_bytes).hexdigest()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    _require(stdout_sha == EMPTY_SHA256 and stdout_bytes == b"",
             "run stdout must be empty")
    _require(run.get("stdout_sha256") == stdout_sha,
             "run stdout SHA-256 differs from durable stdout file")
    _require(run.get("output_sha256") == stdout_sha,
             "run output SHA-256 differs from empty raw stdout SHA-256")
    _require(run.get("stderr_sha256") == stderr_sha,
             "run stderr SHA-256 differs from durable stderr file")
    _require(model_sha == run.get("input_sha256")
             == study.LEVEL_INPUT_SHA256["bisect-3"]
             == attestation.get("model_sha256")
             == plan.get("input_sha256"),
             "model.txt SHA-256 differs from frozen/run/attestation input")
    diagnostic = _parse_stderr(stderr_bytes)
    diagnostic["preceding_planned_fraction_count"] = (
        checks["plan_fraction_count"] - 1)
    _require(checks["fraction_at_failure_expected"]
             == diagnostic["spectral_fraction"],
             "launch plan last fraction differs from refusal fraction")
    return {
        "run": run, "run_json_sha256": run_sha,
        "stdout_sha256": stdout_sha, "stdout_size_bytes": len(stdout_bytes),
        "stderr_sha256": stderr_sha, "model_sha256": model_sha,
        "duration_s": duration, "peak_rss_kib": peak_rss,
        "run_timeout": run_timeout, "hard_timeout": hard_timeout,
        "run_virtual": run_virtual, "run_effective": run_effective,
        "run_memory_required": required,
        "run_memory_minimum": minimum,
        "run_memory_available": available,
        "lock_acquired": True, "lock_fd_passed": True,
        "diagnostic": diagnostic}


def _compact_failing_fields(metrics, label):
    failing = _failing_metrics(metrics, label)
    _require(failing, f"{label} has no failing field")
    for metric in failing.values():
        _require(metric["pass"] is False,
                 f"{label} failing field pass flag mismatch")
    return failing


def _summarize_accepted_levels(proof1_path, proof2_path, frozen_plan_sha,
                               historical_proof_hashes):
    if historical_proof_hashes is None:
        expected_proof1_sha = HISTORICAL_BISECT1_PROOF_SHA256
        expected_proof2_sha = HISTORICAL_BISECT2_PROOF_SHA256
    else:
        _require(len(historical_proof_hashes) == 2,
                 "historical_proof_hashes must have two SHA-256 values")
        expected_proof1_sha, expected_proof2_sha = historical_proof_hashes
    proof1, proof1_sha = _load_json(proof1_path, "historical bisect-1 proof")
    proof2, proof2_sha = _load_json(proof2_path, "historical bisect-2 proof")
    _require(proof1_sha == expected_proof1_sha,
             "historical bisect-1 proof SHA-256 differs from pinned proof")
    _require(proof2_sha == expected_proof2_sha,
             "historical bisect-2 proof SHA-256 differs from pinned proof")
    _require(proof1.get("schema") == PROOF1_SCHEMA,
             "historical bisect-1 proof schema mismatch")
    _require(proof2.get("schema") == PROOF2_SCHEMA,
             "historical bisect-2 proof schema mismatch")

    prov1 = _field(proof1, "provenance", "bisect-1 proof")
    prov2 = _field(proof2, "provenance", "bisect-2 proof")
    for label, provenance, level in (
            ("bisect-1 proof", prov1, "bisect-1"),
            ("bisect-2 proof", prov2, "bisect-2")):
        _require(provenance.get("run_status") == "accepted"
                 and provenance.get("run_returncode") == 0
                 and provenance.get("run_timed_out") is False
                 and provenance.get("run_group_reaped") is True,
                 f"{label} does not record an accepted code-0 run")
        _require(provenance.get("input_sha256")
                 == study.LEVEL_INPUT_SHA256[level],
                 f"{label} input SHA-256 mismatch")
        _require(provenance.get("binary_sha256")
                 == study.H8_SOLVER_SHA256,
                 f"{label} binary SHA-256 mismatch")
        _require(provenance.get("baseline_file_sha256")
                 == study.H8_DIRECT_SHA256
                 and provenance.get("baseline_canonical_sha256")
                 == study.H8_DIRECT_CANONICAL_SHA256,
                 f"{label} baseline identity mismatch")
        _require(provenance.get("frozen_plan_sha256") == frozen_plan_sha,
                 f"{label} frozen plan SHA-256 mismatch")
    _require(prov2.get("bisect1_proof_sha256") == proof1_sha,
             "historical bisect-1 proof SHA-256 differs from bisect-2 proof")
    _require(prov2.get("attestation_git_worktree_clean") is True
             and prov2.get("attestation_external_to_fresh_work_dir") is True
             and prov2.get("attestation_work_dir_absent") is True,
             "bisect-2 attestation protections mismatch")

    local1 = _field(proof1, "local_field_comparison", "bisect-1 proof")
    _require(local1.get("candidate_step_count") == 21
             and local1.get("reference_step_count") == 20,
             "bisect-1 accepted step count mismatch")
    local2 = _field(proof2, "local_field_comparisons", "bisect-2 proof")
    compare2_ref = _field(local2, "bisect2_vs_reference", "bisect-2 proof")
    compare2_b1 = _field(local2, "bisect2_vs_bisect1", "bisect-2 proof")
    _require(compare2_ref.get("candidate_step_count") == 23
             and compare2_ref.get("reference_step_count") == 20
             and compare2_b1.get("candidate_step_count") == 23,
             "bisect-2 accepted step count mismatch")

    prefix1 = _field(proof1, "prefix_up_to_0_90", "bisect-1 proof")
    _require(prefix1.get("comparison_pass") is True
             and prefix1.get("fraction_count") == 18
             and prefix1.get("all_max_abs_differences_zero") is True,
             "bisect-1 prefix up to 0.90 is not exact")
    for field, metric in _field(
            prefix1, "fields", "bisect-1 proof").items():
        _require(metric.get("max_abs_difference") == 0.0
                 and metric.get("max_relative_difference") == 0.0
                 and metric.get("violations") == 0
                 and metric.get("pass") is True,
                 f"bisect-1 prefix field {field} is not exact")
    prefix2 = _field(proof2, "prefix_up_to_0_90", "bisect-2 proof")
    _require(prefix2.get("vs_reference_pass") is True
             and prefix2.get("vs_reference_fraction_count") == 18
             and prefix2.get("vs_reference_all_max_abs_differences_zero")
             is True
             and prefix2.get("vs_bisect1_local_direct_exact_equal") is True
             and prefix2.get("vs_bisect1_fraction_count") == 18
             and prefix2.get("vs_bisect1_max_local_direct_difference") == 0.0,
             "bisect-2 prefix up to 0.90 is not exact")
    for label, compare in (("reference", compare2_ref),
                           ("bisect1", compare2_b1)):
        prefix_local = _nested(
            compare, "prefix_0_90", f"bisect-2 vs {label}")
        _require(prefix_local.get("fraction_count") == 18
                 and prefix_local.get("all_local_direct_exact_equal") is True
                 and prefix_local.get("max_local_direct_difference") == 0.0,
                 f"bisect-2 local prefix vs {label} is not exact")

    frozen1 = _field(proof1, "frozen_verdict", "bisect-1 proof")
    conclusion1 = _field(proof1, "conclusion", "bisect-1 proof")
    _require(frozen1.get("global_pass") is False
             and frozen1.get("localization_pass") is False
             and frozen1.get("stability_pass") is False
             and frozen1.get("convergence_pass") is False
             and frozen1.get("prefix_comparison_pass") is True
             and frozen1.get("definitive_global_criteria_failure") is True
             and frozen1.get("no_stability_convergence_validation") is True
             and frozen1.get("thresholds_or_protocol_changed") is False,
             "bisect-1 frozen verdict mismatch")
    _require(conclusion1.get("global_frozen_criteria_failure") is True
             and conclusion1.get("prefix_up_to_0_90_succeeded") is True
             and conclusion1.get(
                 "stability_or_convergence_or_validation_claimed") is False
             and conclusion1.get("thresholds_or_protocol_modified") is False,
             "bisect-1 conclusion mismatch")

    loc = _field(proof2, "localization_only", "bisect-2 proof")
    drop = _field(loc, "dominant_drop", "bisect-2 proof")
    _require(loc.get("inside_window") is True
             and loc.get("grid_resolution") == 0.0125
             and loc.get("target_grid_resolution")
             == study.TARGET_GRID_RESOLUTION == 0.00625
             and loc.get("target_reached") is False
             and loc.get("dominant_drop_ambiguous") is False
             and loc.get("localization_pass_global") is False,
             "bisect-2 localization scope mismatch")
    _require(drop.get("status") == "present"
             and drop.get("present") is True
             and drop.get("ambiguous") is False
             and drop.get("before_fraction") == 0.9125
             and drop.get("after_fraction") == 0.925
             and drop.get("grid_resolution") == 0.0125
             and drop.get("inside_window") is True
             and drop.get("grid_resolution_within_target") is False
             and drop.get("quasi_tie_count") == 0,
             "bisect-2 last localization interval mismatch")
    measured_drop = {
        "status": drop["status"],
        "present": drop["present"],
        "ambiguous": drop["ambiguous"],
        "before_fraction": drop["before_fraction"],
        "after_fraction": drop["after_fraction"],
        "before_force_N": _field(drop, "before_force_N", "bisect-2 drop"),
        "after_force_N": _field(drop, "after_force_N", "bisect-2 drop"),
        "drop_N": _field(drop, "drop_N", "bisect-2 drop"),
        "relative_drop": _field(drop, "relative_drop", "bisect-2 drop"),
        "grid_resolution": drop["grid_resolution"],
        "inside_window": drop["inside_window"],
        "grid_resolution_within_target": (
            drop["grid_resolution_within_target"]),
        "candidate_count": _field(drop, "candidate_count", "bisect-2 drop"),
        "quasi_tie_count": drop["quasi_tie_count"]}
    _require(_number(measured_drop["drop_N"], "bisect-2 drop_N") > 0
             and 0 < _number(measured_drop["relative_drop"],
                              "bisect-2 relative_drop") < 1
             and measured_drop["candidate_count"] >= 1,
             "bisect-2 dominant drop values invalid")

    first_pair_failure = _nested(
        proof2, "global_first_pair_failure", "bisect-2 proof")
    _require(first_pair_failure.get(
                 "definitive_global_criteria_failure") is True,
             "bisect-2 proof does not preserve definitive global failure")
    first = _field(first_pair_failure, "first_pair", "bisect-2 proof")
    _require(first.get("bracket_nested") is True
             and first.get("stability_pass") is False
             and first.get("convergence_pass") is False,
             "bisect-2 first-pair failure mismatch")
    first_stability_fail = _compact_failing_fields(
        _field(first, "stability_failing_fields", "first pair"),
        "first pair stability")
    first_convergence_fail = _compact_failing_fields(
        _field(first, "convergence_failing_fields", "first pair"),
        "first pair convergence")
    _require("work_gap_J" in first_stability_fail
             and "work_gap_J" in first_convergence_fail,
             "first pair failure does not identify work_gap_J")
    _require(first_pair_failure.get("levels_present")
             == ["baseline", "bisect-1", "bisect-2"]
             and first_pair_failure.get("missing_levels") == ["bisect-3"],
             "bisect-2 proof level inventory mismatch")
    global_verdict2 = _field(
        first_pair_failure, "global_verdict", "bisect-2 proof")
    _require(global_verdict2.get("all_four_levels_present") is False
             and global_verdict2.get("global_pass") is False
             and global_verdict2.get("localization_pass") is False
             and global_verdict2.get("stability_pass") is False
             and global_verdict2.get("convergence_pass") is False,
             "bisect-2 global verdict mismatch")

    pair12 = _field(proof2, "pair_bisect1_to_bisect2", "bisect-2 proof")
    _require(pair12.get("bracket_nested") is True
             and pair12.get("stability_pass") is False
             and pair12.get("convergence_pass") is False,
             "bisect-1 to bisect-2 pair failure mismatch")
    amplitude12 = _field(pair12, "amplitude", "bisect-2 proof")
    _require(amplitude12.get("stability_pass") is True
             and amplitude12.get("convergence_pass") is True,
             "bisect-1 to bisect-2 amplitude pass flags mismatch")
    pair12_stability_fail = _compact_failing_fields(
        _field(pair12, "stability_failing_fields", "pair12"),
        "pair12 stability")
    pair12_convergence_fail = _compact_failing_fields(
        _field(pair12, "convergence_failing_fields", "pair12"),
        "pair12 convergence")
    _require("work_gap_J" in pair12_stability_fail
             and "work_gap_J" in pair12_convergence_fail,
             "pair12 failure does not identify work_gap_J")
    missing_pair = _field(pair12, "missing_next_pair", "bisect-2 proof")
    _require(missing_pair.get("status") == "missing_level"
             and missing_pair.get("previous_level") == "bisect-2"
             and missing_pair.get("next_level") == "bisect-3"
             and missing_pair.get("stability_pass") is False
             and missing_pair.get("convergence_pass") is False,
             "bisect-2 missing next pair record mismatch")
    conclusion2 = _field(proof2, "conclusion", "bisect-2 proof")
    _require(conclusion2.get("global_frozen_criteria_failure") is True
             and conclusion2.get("first_pair_failure_definitive") is True
             and conclusion2.get("prefix_up_to_0_90_succeeded") is True
             and conclusion2.get("localization_only") is True
             and conclusion2.get("target_reached") is False
             and conclusion2.get("missing_bisect3") is True
             and conclusion2.get(
                 "stability_or_convergence_or_validation_claimed") is False
             and conclusion2.get("thresholds_or_protocol_modified") is False,
             "bisect-2 conclusion mismatch")

    baseline = study.load_h8_direct()
    baseline_steps = len(_field(baseline, "per_step", "baseline"))
    _require(baseline_steps == 20, "accepted baseline step count mismatch")
    return {
        "accepted_levels": {
            "present": ["baseline", "bisect-1", "bisect-2"],
            "missing": ["bisect-3"],
            "all_four_levels_present": False,
            "baseline": {
                "accepted": True,
                "step_count": baseline_steps,
                "input_sha256": study.LEVEL_INPUT_SHA256["baseline"],
                "stdout_sha256": study.H8_STDOUT_SHA256,
                "file_sha256": study.H8_DIRECT_SHA256,
                "canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256},
            "bisect1": {
                "accepted": True,
                "run_status": "accepted",
                "run_returncode": 0,
                "step_count": local1["candidate_step_count"],
                "input_sha256": prov1["input_sha256"],
                "stdout_sha256": prov1["stdout_sha256"],
                "stderr_sha256": prov1["stderr_sha256"],
                "simulation_sha256": prov1["simulation_sha256"],
                "proof_sha256": proof1_sha},
            "bisect2": {
                "accepted": True,
                "run_status": "accepted",
                "run_returncode": 0,
                "step_count": compare2_ref["candidate_step_count"],
                "input_sha256": prov2["input_sha256"],
                "stdout_sha256": prov2["stdout_sha256"],
                "stderr_sha256": prov2["stderr_sha256"],
                "simulation_sha256": prov2["simulation_sha256"],
                "proof_sha256": proof2_sha}},
        "prefixes_up_to_0_90": {
            "scope": ["baseline", "bisect-1", "bisect-2"],
            "bisect1_vs_reference": {
                "fraction_count": prefix1["fraction_count"],
                "all_max_abs_differences_zero": (
                    prefix1["all_max_abs_differences_zero"]),
                "comparison_pass": prefix1["comparison_pass"]},
            "bisect2_vs_reference": {
                "fraction_count": prefix2["vs_reference_fraction_count"],
                "all_max_abs_differences_zero": (
                    prefix2["vs_reference_all_max_abs_differences_zero"]),
                "comparison_pass": prefix2["vs_reference_pass"]},
            "bisect2_vs_bisect1": {
                "fraction_count": prefix2["vs_bisect1_fraction_count"],
                "local_direct_exact_equal": (
                    prefix2["vs_bisect1_local_direct_exact_equal"]),
                "max_local_direct_difference": (
                    prefix2["vs_bisect1_max_local_direct_difference"])},
            "bisect3_prefix_evaluated": False,
            "bisect3_prefix_pass": None,
            "note": (
                "prefix agreement is reported only for accepted levels "
                "baseline, bisect-1 and bisect-2; the refused bisect-3 "
                "launch contributed no accepted step to compare")},
        "last_accepted_localization": {
            "level": "bisect-2",
            "dominant_drop": measured_drop,
            "inside_window": loc["inside_window"],
            "grid_resolution": loc["grid_resolution"],
            "target_grid_resolution": loc["target_grid_resolution"],
            "target_reached": loc["target_reached"],
            "dominant_drop_ambiguous": loc["dominant_drop_ambiguous"],
            "localization_pass_global": loc["localization_pass_global"],
            "bisect3_attempted_and_refused": True,
            "bisect3_interval": None,
            "bisect3_grid_resolution": None,
            "target_00625_reached": False,
            "note": (
                "the last accepted local interval remains bisect-2 "
                "0.9125->0.925 at grid 0.0125; the refused bisect-3 "
                "attempt supplies no finer interval and no localization "
                "at 0.00625")},
        "global_frozen_failure": {
            "definitive_global_criteria_failure": True,
            "first_pair": {
                "pair": "baseline->bisect-1",
                "bracket_nested": first["bracket_nested"],
                "stability_pass": first["stability_pass"],
                "convergence_pass": first["convergence_pass"],
                "amplitude_relative_difference": _field(
                    first, "amplitude_relative_difference",
                    "first pair"),
                "stability_failing_fields": first_stability_fail,
                "convergence_failing_fields": first_convergence_fail},
            "bisect1_to_bisect2": {
                "pair": "bisect-1->bisect-2",
                "bracket_nested": pair12["bracket_nested"],
                "stability_pass": pair12["stability_pass"],
                "convergence_pass": pair12["convergence_pass"],
                "amplitude": {
                    "relative_difference": _field(
                        amplitude12, "relative_difference", "pair12"),
                    "stability_pass": amplitude12["stability_pass"],
                    "convergence_pass": amplitude12["convergence_pass"]},
                "stability_failing_fields": pair12_stability_fail,
                "convergence_failing_fields": pair12_convergence_fail},
            "missing_next_pair": {
                "previous_level": missing_pair["previous_level"],
                "next_level": missing_pair["next_level"],
                "status": missing_pair["status"],
                "stability_pass": missing_pair["stability_pass"],
                "convergence_pass": missing_pair["convergence_pass"]},
            "levels_present": ["baseline", "bisect-1", "bisect-2"],
            "missing_levels": ["bisect-3"],
            "global_verdict": {
                "all_four_levels_present": False,
                "prefix_agreement_up_to_0_90_pass": False,
                "localization_pass": False,
                "stability_pass": False,
                "convergence_pass": False,
                "global_pass": False},
            "note": (
                "the frozen global verdict failed definitively at the first "
                "pair baseline->bisect-1; bisect-2 does not repair it and the "
                "refused bisect-3 attempt leaves all four levels incomplete")},
        "historical_proofs": {
            "bisect1": {
                "schema": proof1["schema"],
                "sha256": proof1_sha,
                "expected_sha256": expected_proof1_sha,
                "pinned_match": True},
            "bisect2": {
                "schema": proof2["schema"],
                "sha256": proof2_sha,
                "expected_sha256": expected_proof2_sha,
                "pinned_match": True},
            "accepted_prefix_and_global_failure_verified": True}}


def generate_bisect3_refusal(
        attestation_path, run_path, stderr_path, stdout_path, model_path, *,
        expected_pilot_commit,
        launch_plan_path=HERE / "bisect3_plan.json",
        frozen_plan_path=HERE / "plan.json",
        pilot_source_path=HERE / "h8_refinement.py",
        bisect1_proof_path=HERE / "bisect1_proof.json",
        bisect2_proof_path=HERE / "bisect2_proof.json",
        historical_proof_hashes=None):
    """Validate the refused launch artifacts and return a compact proof."""
    checks = _validate_plan_attestation(
        launch_plan_path, frozen_plan_path, pilot_source_path,
        attestation_path, run_path, expected_pilot_commit)
    run_info = _validate_run_and_artifacts(
        run_path, stderr_path, stdout_path, model_path, checks)
    accepted = _summarize_accepted_levels(
        bisect1_proof_path, bisect2_proof_path,
        checks["frozen_plan_sha256"], historical_proof_hashes)
    diagnostic = run_info["diagnostic"]
    run = run_info["run"]
    proof = {
        "schema": SCHEMA,
        "scope": (
            "offline refusal record for the unique bisect-3 launch on "
            f"{checks['declared_head']}; distinct from any success proof; "
            "no retry, no accepted bisect-3 case and no localization claim"),
        "outcome": "refused",
        "proof_kind": "refusal_only",
        "success_proof_schema": SUCCESS_SCHEMA,
        "distinct_from_success_proof": True,
        "success_proof_written": False,
        "launch_count": 1,
        "no_retry": True,
        "provenance": {
            "expected_pilot_commit": checks["expected_pilot_commit"],
            "attestation_declared_pilot_commit": checks["declared_head"],
            "expected_pilot_commit_matches_attestation": True,
            "attestation_schema": checks["attestation"]["schema"],
            "attestation_operator": checks["operator"],
            "attestation_git_worktree_clean": True,
            "attestation_work_dir_absent_at_attestation": True,
            "attestation_external_to_fresh_work_dir": True,
            "attestation_fresh_work_directory_required": True,
            "attestation_link": (
                "indirect via SHA-256 and selected attestation fields only; "
                "no work directory, attestation path, command path, archive "
                "path or binary path is copied into this refusal proof"),
            "attestation_sha256": checks["attestation_sha256"],
            "run_json_sha256": run_info["run_json_sha256"],
            "run_json_has_pilot_commit": any(
                "commit" in key.lower() for key in run),
            "launch_plan_sha256": checks["plan_sha256"],
            "frozen_plan_sha256": checks["frozen_plan_sha256"],
            "pilot_source_sha256": checks["pilot_source_sha256"],
            "input_sha256": checks["plan"]["input_sha256"],
            "model_txt_sha256": run_info["model_sha256"],
            "model_txt_matches_frozen_input_sha": True,
            "model_mesh_identity": {
                "nodes": study.H8_MESH["nodes"],
                "triangles": study.H8_MESH["triangles"],
                "points_sha256": study.H8_MESH["points_sha256"],
                "cells_sha256": study.H8_MESH["cells_sha256"]},
            "archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "binary_sha256": study.H8_SOLVER_SHA256,
            "baseline_file_sha256": study.H8_DIRECT_SHA256,
            "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
            "stdout_sha256": run_info["stdout_sha256"],
            "stdout_empty": True,
            "stdout_size_bytes": run_info["stdout_size_bytes"],
            "stderr_sha256": run_info["stderr_sha256"],
            "simulation_sha256": None,
            "validation": None,
            "timeout_requested_s": checks["timeout_requested_s"],
            "hard_timeout_s": run_info["hard_timeout"],
            "virtual_memory_limit_bytes": checks[
                "virtual_memory_limit_bytes"],
            "virtual_memory_limit_effective_bytes": run_info[
                "run_effective"],
            "preflight_memory": {
                "required_bytes": run_info["run_memory_required"],
                "minimum_required_bytes": run_info["run_memory_minimum"],
                "effective_available_bytes": run_info[
                    "run_memory_available"],
                "swap_excluded": True,
                "margin_ok": True},
            "lock_acquired": run_info["lock_acquired"],
            "lock_fd_passed_to_compute_child": run_info[
                "lock_fd_passed"]},
        "attestation_sha_checks": {
            "attestation_schema_level_and_plan_schema": True,
            "operator_explicit_nonempty": True,
            "declared_head_format_valid": True,
            "expected_head_checked_and_matches_declared": True,
            "launch_plan_sha_matches_attestation": True,
            "frozen_plan_sha_matches_attestation_and_plan": True,
            "pilot_source_sha_matches_measured_pilot": True,
            "archive_binary_input_model_baseline_match": True,
            "work_dir_placement_matches_run_directory": True,
            "attestation_external_beside_fresh_work_dir": True,
            "single_launch_no_retry_plan": True,
            "timeout_matches_plan_attestation_and_run": True,
            "memory_limits_match_plan_and_4gib_minimum": True,
            "run_lock_acquired_and_passed_to_child": True},
        "run_refusal": {
            "level": "bisect-3",
            "status": run["status"],
            "error": run["error"],
            "solver_returncode": run["returncode"],
            "solver_returncode_nonzero": True,
            "pilot_cli_refusal_exit_code": PILOT_CLI_REFUSAL_EXIT_CODE,
            "pilot_cli_refusal_exit_code_source": (
                "h8_refinement.main returns 2 on RunRefused; launch status "
                "metadata file is not read"),
            "timed_out": False,
            "interrupted_signal": None,
            "group_reaped": True,
            "lock_acquired": True,
            "lock_fd_passed_to_compute_child": True,
            "duration_s": run_info["duration_s"],
            "peak_rss_kib": run_info["peak_rss_kib"],
            "stdout_empty": True,
            "stdout_size_bytes": run_info["stdout_size_bytes"],
            "stdout_sha256": run_info["stdout_sha256"],
            "stderr_sha256": run_info["stderr_sha256"],
            "simulation_sha256": None,
            "validation": None,
            "accepted": False,
            "accepted_steps": 0,
            "accepted_fields": [],
            "no_accepted_case": True,
            "no_complete_summary": True,
            "no_localization_observation": True},
        "failure_diagnostic": diagnostic,
        "failure_diagnostic_scope": {
            "planned_fraction_count": checks["plan_fraction_count"],
            "fraction_at_failure": diagnostic["spectral_fraction"],
            "preceding_planned_fraction_count": diagnostic[
                "preceding_planned_fraction_count"],
            "preceding_fractions_inferred_from_code_path_only": True,
            "verifiable_step_outputs_available": False,
            "step_outputs_available_for_preceding_fractions": False,
            "no_inference_from_refusal": True,
            "not_inferred": [
                "rounding cause",
                "physical instability",
                "absence of equilibrium",
                "localization"],
            "note": (
                "the 26 fractions before fraction 1.0 are inferred from the "
                "code path only; stdout is empty and no verifiable output "
                "exists for those earlier steps")},
        **accepted,
        "conclusion": {
            "outcome": "refused",
            "single_launch_no_retry": True,
            "bisect3_accepted": False,
            "accepted_step_count_bisect3": 0,
            "accepted_fields_bisect3": [],
            "complete_summary_produced": False,
            "localization_updated": False,
            "localization_target_00625_reached": False,
            "last_accepted_interval_preserved_from_bisect2": True,
            "global_frozen_criteria_failure_preserved": True,
            "prefix_claims_limited_to_accepted_levels": True,
            "stability_convergence_validation_claimed": False,
            "causal_claims": False,
            "thresholds_or_protocol_modified": False,
            "success_proof_fabricated": False},
        "limitations": [
            "This is a refusal record only, not a success proof and not a "
            "simulation.",
            "The refused bisect-3 launch produced no accepted step, field, "
            "complete summary or localization.",
            "The 26 fractions preceding 1.0 are inferred from the code path "
            "only; no verifiable output exists for those steps.",
            "No rounding cause, physical instability, absence of equilibrium "
            "or localization is inferred from the Newton refusal.",
            "Prefix claims cover accepted levels baseline, bisect-1 and "
            "bisect-2 only; bisect-3 contributes no prefix evaluation.",
            "The last accepted localization interval remains bisect-2 "
            "0.9125->0.925 at grid 0.0125; the 0.00625 target is not "
            "reached.",
            "The definitive first-pair global frozen criteria failure stands; "
            "no stability, convergence, spatial or validation claim is made.",
            "No retry is authorized or implied by this record."]
    }
    return proof


def write_output_exclusive(path, text):
    """Create the refusal proof exclusively; refuse to overwrite anything."""
    path = Path(path)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser(
        "generate", help="validate refused bisect-3 artifacts and write proof")
    gen.add_argument("--attestation", type=Path, required=True)
    gen.add_argument("--run", type=Path, required=True)
    gen.add_argument("--stderr", type=Path, required=True)
    gen.add_argument("--stdout", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--expected-pilot-commit", required=True,
                     help="full launch HEAD; must match attestation")
    gen.add_argument("--launch-plan", type=Path,
                     default=HERE / "bisect3_plan.json")
    gen.add_argument("--frozen-plan", type=Path, default=HERE / "plan.json")
    gen.add_argument("--pilot-source", type=Path,
                     default=HERE / "h8_refinement.py")
    gen.add_argument("--bisect1-proof", type=Path,
                     default=HERE / "bisect1_proof.json")
    gen.add_argument("--bisect2-proof", type=Path,
                     default=HERE / "bisect2_proof.json")
    gen.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        proof = generate_bisect3_refusal(
            args.attestation, args.run, args.stderr, args.stdout, args.model,
            expected_pilot_commit=args.expected_pilot_commit,
            launch_plan_path=args.launch_plan,
            frozen_plan_path=args.frozen_plan,
            pilot_source_path=args.pilot_source,
            bisect1_proof_path=args.bisect1_proof,
            bisect2_proof_path=args.bisect2_proof)
        text = json.dumps(proof, allow_nan=False, indent=2) + "\n"
        if args.output:
            write_output_exclusive(args.output, text)
        else:
            sys.stdout.write(text)
    except FileExistsError:
        print("error: refusal proof output file already exists",
              file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
