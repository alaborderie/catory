"""Offline external launch attestation for bisect-2 and bisect-3 plans.

This module leaves the measured h8_refinement.py pilot untouched.  It
preserves the bisect-2 schema/protections and adds the bisect-3 plan schema,
writing an exclusive <WORK_DIR>.attestation.json outside a fresh work
directory.  It never starts a solver, never takes the heavy lock and never
creates the work directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h8_refinement as study  # noqa: E402

SUPPORTED_PLAN_SCHEMAS = {
    "h8_bisect2_localization_plan_v1": "bisect-2",
    "h8_bisect3_localization_plan_v1": "bisect-3",
}


def attest_launch(work_dir, *, operator, archive, binary, launch_plan,
                  level=None, repo_root=study.REPO_ROOT,
                  pilot_source=HERE / "h8_refinement.py",
                  frozen_plan=HERE / "plan.json", now=None):
    """Write an exclusive external attestation beside a fresh work dir."""
    if not isinstance(operator, str) or not operator.strip():
        raise study.RunRefused(
            "--operator must be a non-empty accountable operator name")
    operator = operator.strip()
    work = study._check_work_dir(work_dir)
    if os.path.lexists(work):
        raise study.RunRefused(
            f"fresh work directory required; {work} already exists")
    attestation_path = Path(str(work) + ".attestation.json")
    if os.path.lexists(attestation_path):
        raise study.RunRefused("external attestation path already exists")
    plan_path = Path(launch_plan)
    plan_bytes = plan_path.read_bytes()
    try:
        plan = json.loads(plan_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise study.RunRefused("launch plan is not valid JSON") from error
    schema = plan.get("schema")
    if schema not in SUPPORTED_PLAN_SCHEMAS:
        raise study.RunRefused("unexpected launch plan schema")
    plan_level = SUPPORTED_PLAN_SCHEMAS[schema]
    if level is not None and level != plan_level:
        raise study.RunRefused(
            "launch plan level differs from requested level")
    level = plan_level
    if plan.get("level") != level:
        raise study.RunRefused("launch plan level differs from its schema")
    if plan.get("status") != "prepared_not_launched":
        raise study.RunRefused("launch plan status is not prepared_not_launched")
    frozen_protocol = plan.get("frozen_protocol")
    if (not isinstance(frozen_protocol, dict)
            or frozen_protocol.get("thresholds_modified") is not False):
        raise study.RunRefused("launch plan does not preserve frozen thresholds")
    localization = plan.get("localization_only")
    if (not isinstance(localization, dict)
            or localization.get("no_stability_or_convergence_claim") is not True):
        raise study.RunRefused("launch plan loses localization-only no-claim flag")
    frozen_plan_path = Path(frozen_plan)
    frozen_sha = study._sha256_bytes(frozen_plan_path.read_bytes())
    if frozen_protocol.get("plan_sha256") != frozen_sha:
        raise study.RunRefused(
            "frozen plan SHA-256 does not match plan reference")
    input_sha = plan.get("input_sha256")
    if input_sha != study.LEVEL_INPUT_SHA256[level]:
        raise study.RunRefused(
            "launch plan input SHA-256 differs from frozen level")
    plan_baseline = plan.get("baseline")
    if (not isinstance(plan_baseline, dict)
            or plan_baseline.get("file_sha256") != study.H8_DIRECT_SHA256
            or plan_baseline.get("canonical_sha256")
            != study.H8_DIRECT_CANONICAL_SHA256):
        raise study.RunRefused(
            "launch plan baseline identity differs from frozen baseline")
    study.load_h8_direct()
    pilot_source = Path(pilot_source)
    if not pilot_source.is_file():
        raise study.RunRefused("pilot source file is missing")
    pilot_source_sha = study._sha256_file(pilot_source)
    archive = Path(archive)
    binary = Path(binary)
    if not archive.is_file():
        raise study.RunRefused(f"archive not found: {archive}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise study.RunRefused(f"solver binary is not executable: {binary}")
    archive_sha = study._sha256_file(archive)
    if archive_sha != plan.get("archive", {}).get("sha256"):
        raise study.RunRefused("archive SHA-256 does not match launch plan")
    binary_sha = study._sha256_file(binary)
    if binary_sha != plan.get("binary", {}).get("sha256"):
        raise study.RunRefused("binary SHA-256 does not match launch plan")
    head = study._git_head_and_clean(repo_root)
    model = study.generate_model(level=level)
    if model["sha256"] != input_sha:
        raise study.RunRefused(
            "generated model input SHA-256 differs from launch plan")
    timeout = study._number(
        plan.get("launch", {}).get("timeout_requested_s"),
        "launch.timeout_requested_s")
    if timeout <= 0:
        raise study.RunRefused("launch timeout must be positive")
    plan_sha = study._sha256_bytes(plan_bytes)
    attested_at = (now or datetime.now(timezone.utc)).isoformat().replace(
        "+00:00", "Z")
    command = ["python3", "-I", "-B", str(pilot_source), "run",
               "--archive", str(archive), "--binary", str(binary),
               "--work-dir", str(work), "--levels", level,
               "--timeout", str(timeout)]
    attestation = {
        "schema": "h8_launch_attestation_v1",
        "operator": operator,
        "attested_at_utc": attested_at,
        "pilot_commit": head,
        "git_worktree_clean": True,
        "level": level,
        "launch_plan_schema": schema,
        "pilot_source_sha256": pilot_source_sha,
        "frozen_plan_sha256": frozen_sha,
        "launch_plan_sha256": plan_sha,
        "archive_sha256": archive_sha,
        "binary_sha256": binary_sha,
        "input_sha256": input_sha,
        "model_sha256": model["sha256"],
        "baseline_file_sha256": study.H8_DIRECT_SHA256,
        "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
        "work_dir": str(work),
        "work_dir_absent_at_attestation": True,
        "attestation_path": str(attestation_path),
        "attestation_external_to_fresh_work_dir": True,
        "fresh_work_directory_required": True,
        "command": command,
        "timeout_requested_s": timeout}
    try:
        fd = os.open(str(attestation_path),
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as error:
        raise study.RunRefused(
            "external attestation path already exists") from error
    except OSError as error:
        raise study.RunRefused(
            f"cannot create external attestation: {error}") from error
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(attestation, stream, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return attestation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    attest = sub.add_parser(
        "attest", help="write exclusive external attestation; no solve")
    attest.add_argument("--work-dir", type=Path, required=True)
    attest.add_argument("--operator", required=True)
    attest.add_argument("--archive", type=Path, required=True)
    attest.add_argument("--binary", type=Path, required=True)
    attest.add_argument("--launch-plan", type=Path,
                        default=HERE / "bisect3_plan.json")
    attest.add_argument("--level", choices=study.RUNNABLE_LEVELS)
    attest.add_argument("--repo-root", type=Path, default=study.REPO_ROOT)
    attest.add_argument("--pilot-source", type=Path,
                        default=HERE / "h8_refinement.py")
    attest.add_argument("--frozen-plan", type=Path,
                        default=HERE / "plan.json")
    args = parser.parse_args(argv)
    try:
        result = attest_launch(
            args.work_dir, operator=args.operator, archive=args.archive,
            binary=args.binary, launch_plan=args.launch_plan,
            level=args.level, repo_root=args.repo_root,
            pilot_source=args.pilot_source, frozen_plan=args.frozen_plan)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, OSError, study.RunRefused) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
