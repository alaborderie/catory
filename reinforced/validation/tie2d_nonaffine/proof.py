#!/usr/bin/env python3
"""Compact proof generator for the offline tie2d non-affine report.

The generator reads a completed `report.json` produced by `nonaffine.py`, checks
its provenance, criteria, raw-output fingerprints, per-mesh energies, reactions,
equilibrium, non-affinity, elasticity and Galerkin energy identity, then writes
a compact JSON proof without raw solver output or private paths.  It reuses the
existing offline controls in `nonaffine.py` and never launches the solver,
takes the heavy lock, or modifies the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import nonaffine as na  # noqa: E402

PROOF_SCHEMA_VERSION = 1
PROOF_KIND = "tie2d_nonaffine_compact_spatial_proof"
EXPECTED_BASE_COMMIT = "8442108274efd8bf3160a4639106c54d45b50eba"
EXPECTED_PILOT_SHA256 = (
    "b321806395bd0016527b7b45b33638b7798ec967245106c84adb46dba9e470d0"
)
EXPECTED_NONAFFINE_SHA256 = (
    "fdf93b410d644809654b5a683cbf9e6d67a76aebc6b68a1d885007912842bcdf"
)
EXPECTED_PREFLIGHT_SHA256 = (
    "a0af5e69a4736e632adcfdc0073e8cb145adc7e6631c8257e7aba3e5251da38f"
)
PINNED_REPORT_SHA256 = (
    "9814effa4c181f0ed48567c4229bf06b679b59f23d9a333ba286dcb6f3b78356"
)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
EXPECTED_KEYS = tuple(
    f"{domain}|L{level}" for domain in na.DOMAINS for level in na.LEVELS
)
EXPECTED_INPUTS = {
    "trapezoid|L0": (
        "19d11673fc41bee0ec0efe4cbb291506fb8f9585701358dfff6cbe5776153ba0",
        3853,
    ),
    "trapezoid|L1": (
        "0e1dbfce42dbe73dc4b0923f90fb016248313809c0a3f3f6feeba778bf60f2e1",
        9596,
    ),
    "trapezoid|L2": (
        "918ec19861eeeadc8ca02730106daf3dff2fe64f8435e7d51a431e6c45bff81a",
        28311,
    ),
    "rectangle|L0": (
        "6313541fc60403ca53e082531a5fb31a0ef289374aada7fc842be92bdcfc3aa3",
        3930,
    ),
    "rectangle|L1": (
        "6159f5e17cdee1a06ad65bfe4bf129ea78bd9fa76af171cf39c809b7bf467062",
        9792,
    ),
    "rectangle|L2": (
        "0f8b7457876bab1c7c328339c08bafda108bf5f01a3f14e207e3919c003b764f",
        26909,
    ),
}
MAX_PROOF_BYTES = 65536
FORBIDDEN_SUBSTRINGS = (
    "/" + "home/",
    "/" + "tmp",
    "/" + "sys/",
    "." + "private",
    "work" + "trees",
    "/." + "t3",
    "catory" + "-heavy",
    "user." + "slice",
    "\n",
    "\r",
    "\x00",
)
FORBIDDEN_KEYS = {"stdout", "stderr", "binary", "binary_path", "lock", "host", "cgroup"}


class ProofError(ValueError):
    """Raised when a report or compact proof fails verification."""


def _require_mapping(value, label):
    if not isinstance(value, dict):
        raise ProofError(f"{label} must be a mapping")
    return value


def _require_list(value, label):
    if not isinstance(value, list):
        raise ProofError(f"{label} must be a list")
    return value


def _require_keys(mapping, keys, label):
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ProofError(f"{label} missing keys: {', '.join(missing)}")


def _require_int(value, label, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProofError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ProofError(f"{label} must be >= {minimum}")
    return value


def _require_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProofError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ProofError(f"{label} must be finite")
    return number


def _require_sha(value, label):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ProofError(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _reject_nonfinite(value, label):
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ProofError(f"{label} contains a non-string key")
            _reject_nonfinite(item, f"{label}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite(item, f"{label}[{index}]")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ProofError(f"{label} contains a non-finite number")


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def _sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reject_json_constant(token):
    raise ProofError(f"non-finite JSON constant: {token}")


def _load_json_text(text, label):
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except ProofError:
        raise
    except (TypeError, ValueError) as error:
        raise ProofError(f"{label} is not valid JSON: {error}") from error


def validate_provenance(report, *, check_repo=True):
    report = _require_mapping(report, "report")
    schema = report.get("schema_version")
    if isinstance(schema, bool) or schema != na.SCHEMA_VERSION:
        raise ProofError("report schema_version mismatch")
    expected_scope = na.build_plan()["scope"]
    if report.get("scope") != expected_scope:
        raise ProofError("report scope differs from the frozen driver scope")
    if "no convergence-order proof" not in report["scope"]:
        raise ProofError("report scope does not state the no-order limitation")
    if "no experimental validation" not in report["scope"]:
        raise ProofError("report scope does not state the experimental limit")
    if "stopped" in report:
        raise ProofError("report contains a stopped marker")
    if report.get("complete") is not True:
        raise ProofError("report is not complete")
    if report.get("passed") is not True:
        raise ProofError("report did not pass")

    binary_sha = _require_sha(report.get("binary_sha256"), "binary_sha256")
    prelock_sha = _require_sha(
        report.get("binary_prelock_sha256"), "binary_prelock_sha256"
    )
    if binary_sha != prelock_sha:
        raise ProofError("binary provenance changed between prelock and lock")
    _require_int(report.get("binary_size_bytes"), "binary_size_bytes", minimum=1)
    if report.get("binary_verified_under_lock") is not True:
        raise ProofError("binary was not verified under the lock")
    if not isinstance(report.get("binary"), str) or not report["binary"]:
        raise ProofError("report binary path is missing")

    provenance = _require_mapping(report.get("provenance"), "provenance")
    _require_keys(
        provenance,
        (
            "pilot_sha256",
            "pilot_path",
            "nonaffine_sha256",
            "nonaffine_path",
            "git_state",
            "preflight_commit",
            "preflight_path",
            "preflight_expected_sha256",
            "preflight_loaded_sha256",
        ),
        "provenance",
    )
    if provenance["pilot_path"] != "reinforced/pilot.py":
        raise ProofError("unexpected pilot path provenance")
    if (
        provenance["nonaffine_path"]
        != "reinforced/validation/tie2d_nonaffine/nonaffine.py"
    ):
        raise ProofError("unexpected nonaffine path provenance")
    if provenance["preflight_path"] != na.GUARD_RELATIVE_PATH:
        raise ProofError("unexpected preflight path provenance")
    if na.GUARD_PREFLIGHT_SHA256 != EXPECTED_PREFLIGHT_SHA256:
        raise ProofError("driver preflight SHA constant drifted")

    pilot_sha = _require_sha(provenance["pilot_sha256"], "pilot_sha256")
    nonaffine_sha = _require_sha(
        provenance["nonaffine_sha256"], "nonaffine_sha256"
    )
    preflight_expected = _require_sha(
        provenance["preflight_expected_sha256"], "preflight_expected_sha256"
    )
    preflight_loaded = _require_sha(
        provenance["preflight_loaded_sha256"], "preflight_loaded_sha256"
    )
    if pilot_sha != EXPECTED_PILOT_SHA256:
        raise ProofError("pilot SHA differs from the pinned base commit")
    if nonaffine_sha != EXPECTED_NONAFFINE_SHA256:
        raise ProofError("nonaffine SHA differs from the pinned base commit")
    if (
        preflight_expected != EXPECTED_PREFLIGHT_SHA256
        or preflight_loaded != EXPECTED_PREFLIGHT_SHA256
    ):
        raise ProofError("preflight SHA differs from the pinned guard")
    if provenance["preflight_commit"] != "af585a6":
        raise ProofError("preflight commit differs from af585a6")
    if check_repo:
        repo_root = Path(na.REPO_ROOT)
        current = {
            "reinforced/pilot.py": _file_sha256(
                repo_root / "reinforced" / "pilot.py"
            ),
            "reinforced/validation/tie2d_nonaffine/nonaffine.py": _file_sha256(
                repo_root / "reinforced" / "validation" / "tie2d_nonaffine"
                / "nonaffine.py"
            ),
            "reinforced/validation/tie2d_refinement/preflight.py": _file_sha256(
                repo_root / na.GUARD_RELATIVE_PATH
            ),
        }
        if current["reinforced/pilot.py"] != EXPECTED_PILOT_SHA256:
            raise ProofError("current pilot.py drifted from the pinned SHA")
        if (
            current["reinforced/validation/tie2d_nonaffine/nonaffine.py"]
            != EXPECTED_NONAFFINE_SHA256
        ):
            raise ProofError("current nonaffine.py drifted from the pinned SHA")
        if current[na.GUARD_RELATIVE_PATH] != EXPECTED_PREFLIGHT_SHA256:
            raise ProofError("current preflight.py drifted from the pinned SHA")

    git_state = _require_mapping(provenance["git_state"], "git_state")
    _require_keys(
        git_state,
        (
            "commit",
            "branch",
            "dirty",
            "status_entries",
            "status_porcelain_sha256",
        ),
        "git_state",
    )
    if git_state["commit"] != EXPECTED_BASE_COMMIT:
        raise ProofError("report commit differs from the pinned main commit")
    if git_state["branch"] != "main":
        raise ProofError("report branch is not main")
    if git_state["dirty"] is not False:
        raise ProofError("report working tree was not clean")
    _require_int(git_state["status_entries"], "status_entries", minimum=0)
    if git_state["status_entries"] != 0:
        raise ProofError("report status_entries is not zero")
    if git_state["status_porcelain_sha256"] != EMPTY_SHA256:
        raise ProofError("report status porcelain digest is not the clean digest")

    return {
        "base_commit": EXPECTED_BASE_COMMIT,
        "branch": "main",
        "clean": True,
        "status_porcelain_sha256": EMPTY_SHA256,
        "pilot_path": provenance["pilot_path"],
        "pilot_sha256": pilot_sha,
        "nonaffine_path": provenance["nonaffine_path"],
        "nonaffine_sha256": nonaffine_sha,
        "preflight_commit": provenance["preflight_commit"],
        "preflight_path": provenance["preflight_path"],
        "preflight_sha256": preflight_loaded,
        "binary_sha256": binary_sha,
        "binary_sha256_prelock": prelock_sha,
        "binary_size_bytes": report["binary_size_bytes"],
        "binary_verified_under_lock": True,
    }


def validate_criteria_and_memory(report):
    report = _require_mapping(report, "report")
    plan = na.build_plan()
    criteria = report.get("criteria")
    _require_mapping(criteria, "criteria")
    if _canonical(criteria) != _canonical(plan["criteria"]):
        raise ProofError("report criteria differ from the frozen driver criteria")
    if _canonical(criteria) != _canonical(na.CRITERIA):
        raise ProofError("report criteria differ from nonaffine.CRITERIA")
    criteria_sha = hashlib.sha256(_canonical(criteria).encode("utf-8")).hexdigest()

    plan_budget = _require_mapping(
        report.get("plan_memory_budget"), "plan_memory_budget"
    )
    if _canonical(plan_budget) != _canonical(plan["memory_budget"]):
        raise ProofError("plan_memory_budget differs from the frozen plan budget")
    budget = _require_mapping(report.get("memory_budget"), "memory_budget")
    _require_keys(
        budget,
        (
            "max_free_dofs",
            "max_elements",
            "max_output_records",
            "counted_total_dofs",
            "base_bytes",
            "dense_bytes_per_dof_squared",
            "element_bytes",
            "parser_record_bytes",
            "parser_bytes",
            "estimated_peak_bytes",
            "safety_factor",
            "reserve_bytes",
            "required_bytes",
            "required_MiB",
            "basis",
        ),
        "memory_budget",
    )
    expected_fields = {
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
    }
    for field, expected in expected_fields.items():
        if budget[field] != expected:
            raise ProofError(f"memory_budget[{field}] differs from expected")
    for field in (
        "max_free_dofs",
        "max_elements",
        "max_output_records",
        "counted_total_dofs",
        "base_bytes",
        "dense_bytes_per_dof_squared",
        "element_bytes",
        "parser_record_bytes",
        "parser_bytes",
        "estimated_peak_bytes",
        "safety_factor",
        "reserve_bytes",
        "required_bytes",
    ):
        _require_int(budget[field], f"memory_budget.{field}", minimum=0)
    _require_number(budget["required_MiB"], "memory_budget.required_MiB")
    if budget["parser_bytes"] != (
        budget["parser_record_bytes"] * budget["max_output_records"]
    ):
        raise ProofError("memory_budget parser bytes inconsistent")
    recomputed_estimate = (
        budget["base_bytes"]
        + budget["dense_bytes_per_dof_squared"]
        * budget["counted_total_dofs"] ** 2
        + budget["element_bytes"] * budget["max_elements"]
        + budget["parser_bytes"]
    )
    if budget["estimated_peak_bytes"] != recomputed_estimate:
        raise ProofError("memory_budget estimated peak inconsistent")
    recomputed_required = (
        int(math.ceil(budget["estimated_peak_bytes"] * budget["safety_factor"]))
        + budget["reserve_bytes"]
    )
    if budget["required_bytes"] != recomputed_required:
        raise ProofError("memory_budget required bytes inconsistent")
    if abs(
        budget["required_MiB"] - budget["required_bytes"] / (1024 ** 2)
    ) > 1e-12:
        raise ProofError("memory_budget required MiB inconsistent")
    if budget["required_bytes"] >= na.GUARD_MIN_AVAILABLE_BYTES:
        raise ProofError("memory_budget exceeds the 4 GiB floor")
    if not isinstance(budget["basis"], str) or not budget["basis"]:
        raise ProofError("memory_budget basis is missing")

    return (
        {"criteria_sha256": criteria_sha, "criteria": criteria},
        {
            "max_free_dofs": budget["max_free_dofs"],
            "max_elements": budget["max_elements"],
            "max_output_records": budget["max_output_records"],
            "counted_total_dofs": budget["counted_total_dofs"],
            "estimated_peak_bytes": budget["estimated_peak_bytes"],
            "required_bytes": budget["required_bytes"],
            "required_MiB": budget["required_MiB"],
            "minimum_available_bytes": na.GUARD_MIN_AVAILABLE_BYTES,
        },
    )


def validate_preflights(report):
    report = _require_mapping(report, "report")
    budget = _require_mapping(report.get("memory_budget"), "memory_budget")
    preflights = _require_list(report.get("preflights"), "preflights")
    if len(preflights) != len(EXPECTED_KEYS):
        raise ProofError("report must contain exactly six preflight records")
    compact = []
    for index, entry in enumerate(preflights):
        entry = _require_mapping(entry, f"preflights[{index}]")
        if entry.get("key") != EXPECTED_KEYS[index]:
            raise ProofError(f"preflights[{index}] key mismatch")
        if "error" in entry or "report" not in entry:
            raise ProofError(f"preflights[{index}] is not a successful report")
        info = _require_mapping(entry["report"], f"preflights[{index}].report")
        _require_keys(
            info,
            (
                "host",
                "cgroup",
                "effective_available_bytes",
                "swap_excluded",
                "requested_bytes",
                "minimum_available_bytes",
                "required_bytes",
                "margin_bytes",
                "margin_ok",
                "lock",
            ),
            f"preflights[{index}].report",
        )
        requested = _require_int(
            info["requested_bytes"], f"preflights[{index}].requested_bytes",
            minimum=1,
        )
        required = _require_int(
            info["required_bytes"], f"preflights[{index}].required_bytes",
            minimum=1,
        )
        minimum_available = _require_int(
            info["minimum_available_bytes"],
            f"preflights[{index}].minimum_available_bytes", minimum=1,
        )
        effective = _require_int(
            info["effective_available_bytes"],
            f"preflights[{index}].effective_available_bytes", minimum=1,
        )
        margin = _require_int(
            info["margin_bytes"], f"preflights[{index}].margin_bytes",
            minimum=0,
        )
        if requested != budget["required_bytes"]:
            raise ProofError(f"preflights[{index}] requested budget mismatch")
        if required != na.GUARD_MIN_AVAILABLE_BYTES:
            raise ProofError(f"preflights[{index}] required floor mismatch")
        if minimum_available != na.GUARD_MIN_AVAILABLE_BYTES:
            raise ProofError(f"preflights[{index}] minimum floor mismatch")
        if effective < required:
            raise ProofError(f"preflights[{index}] available below floor")
        if margin != effective - required:
            raise ProofError(f"preflights[{index}] margin inconsistent")
        if info["margin_ok"] is not True:
            raise ProofError(f"preflights[{index}] margin_ok is not true")
        if info["swap_excluded"] is not True:
            raise ProofError(f"preflights[{index}] swap_excluded is not true")

        host = _require_mapping(info["host"], f"preflights[{index}].host")
        _require_keys(
            host, ("memtotal_bytes", "memavailable_bytes"),
            f"preflights[{index}].host",
        )
        memtotal = _require_int(
            host["memtotal_bytes"], f"preflights[{index}].host.memtotal_bytes",
            minimum=1,
        )
        memavailable = _require_int(
            host["memavailable_bytes"],
            f"preflights[{index}].host.memavailable_bytes", minimum=1,
        )
        if memavailable > memtotal:
            raise ProofError(f"preflights[{index}] host availability invalid")
        if effective > memavailable:
            raise ProofError(f"preflights[{index}] effective exceeds host")

        cgroup = _require_mapping(info["cgroup"], f"preflights[{index}].cgroup")
        _require_keys(
            cgroup,
            (
                "cgroup_v2_verified",
                "ancestor_count",
                "levels",
                "effective_headroom_bytes",
                "limiting_constraint",
                "finite_limit_present",
                "swap_excluded",
            ),
            f"preflights[{index}].cgroup",
        )
        if cgroup["cgroup_v2_verified"] is not True:
            raise ProofError(f"preflights[{index}] cgroup v2 not verified")
        if cgroup["swap_excluded"] is not True:
            raise ProofError(f"preflights[{index}] cgroup swap not excluded")
        if cgroup["finite_limit_present"] is not True:
            raise ProofError(f"preflights[{index}] no finite cgroup limit")
        ancestor_count = _require_int(
            cgroup["ancestor_count"],
            f"preflights[{index}].cgroup.ancestor_count", minimum=1,
        )
        levels = _require_list(
            cgroup["levels"], f"preflights[{index}].cgroup.levels"
        )
        if len(levels) != ancestor_count:
            raise ProofError(f"preflights[{index}] cgroup level count mismatch")
        headroom = _require_int(
            cgroup["effective_headroom_bytes"],
            f"preflights[{index}].cgroup.effective_headroom_bytes", minimum=1,
        )
        if headroom != effective:
            raise ProofError(f"preflights[{index}] cgroup headroom mismatch")
        if effective > headroom:
            raise ProofError(f"preflights[{index}] effective exceeds headroom")
        limiting = _require_mapping(
            cgroup["limiting_constraint"],
            f"preflights[{index}].cgroup.limiting_constraint",
        )
        _require_keys(
            limiting, ("level", "field", "headroom_bytes"),
            f"preflights[{index}].cgroup.limiting_constraint",
        )
        limit_level = _require_int(
            limiting["level"],
            f"preflights[{index}].cgroup.limiting_constraint.level",
            minimum=0,
        )
        if limit_level >= ancestor_count:
            raise ProofError(f"preflights[{index}] limiting level invalid")
        if limiting["field"] not in ("memory.max", "memory.high"):
            raise ProofError(f"preflights[{index}] limiting field invalid")
        if limiting["headroom_bytes"] != effective:
            raise ProofError(f"preflights[{index}] limiting headroom mismatch")
        for level_index, level in enumerate(levels):
            level = _require_mapping(
                level, f"preflights[{index}].cgroup.levels[{level_index}]"
            )
            if level.get("level") != level_index:
                raise ProofError(f"preflights[{index}] cgroup level index mismatch")
            if not isinstance(level.get("node"), str) or not level["node"].startswith(
                "/"
            ):
                raise ProofError(f"preflights[{index}] cgroup node invalid")

        lock = _require_mapping(info["lock"], f"preflights[{index}].lock")
        _require_keys(lock, ("path", "held"), f"preflights[{index}].lock")
        if not isinstance(lock["path"], str) or not lock["path"]:
            raise ProofError(f"preflights[{index}] lock path missing")
        if not isinstance(lock["held"], str) or not lock["held"]:
            raise ProofError(f"preflights[{index}] lock held marker missing")
        compact.append({
            "key": entry["key"],
            "requested_bytes": requested,
            "required_bytes": required,
            "minimum_available_bytes": minimum_available,
            "effective_available_bytes": effective,
            "margin_bytes": margin,
            "margin_ok": True,
            "swap_excluded": True,
            "cgroup_v2_verified": True,
            "finite_limit_present": True,
            "ancestor_count": ancestor_count,
        })
    return compact


def validate_case(case, expected_key):
    case = _require_mapping(case, "case")
    _require_keys(
        case,
        (
            "key",
            "domain",
            "level",
            "passed",
            "failures",
            "max_ratios",
            "stored_energy_J",
            "stored_energy_by_step_J",
            "final_displacements",
            "nonaffinity",
            "geometry",
            "partition",
            "formulation",
            "solver_returncode",
            "stdout",
            "stderr",
            "stdout_sha256",
            "stderr_sha256",
            "input_sha256",
            "input_size_bytes",
            "model_input_sha256",
            "model_input_size_bytes",
            "solver_evidence",
        ),
        f"case {expected_key}",
    )
    domain = case["domain"]
    level = case["level"]
    if domain not in na.DOMAINS or level not in na.LEVELS:
        raise ProofError(f"case {expected_key} has an unknown domain or level")
    if case["key"] != expected_key or case["key"] != na.case_key(domain, level):
        raise ProofError(f"case key mismatch: expected {expected_key}")
    if case["passed"] is not True:
        raise ProofError(f"{expected_key}: case did not pass")
    if case["failures"] != []:
        raise ProofError(f"{expected_key}: case has failures")
    if not isinstance(domain, str) or not isinstance(expected_key, str):
        raise ProofError(f"{expected_key}: invalid identifiers")

    stdout = case["stdout"]
    stderr = case["stderr"]
    if not isinstance(stdout, str) or not stdout:
        raise ProofError(f"{expected_key}: raw stdout is missing")
    if not isinstance(stderr, str) or stderr != "":
        raise ProofError(f"{expected_key}: raw stderr is not empty")
    if isinstance(case["solver_returncode"], bool) or case["solver_returncode"] != 0:
        raise ProofError(f"{expected_key}: solver return code is not zero")
    stdout_sha = _require_sha(case["stdout_sha256"], f"{expected_key}.stdout_sha256")
    if stdout_sha != _sha_text(stdout):
        raise ProofError(f"{expected_key}: stdout SHA does not match raw stdout")
    stderr_sha = _require_sha(case["stderr_sha256"], f"{expected_key}.stderr_sha256")
    if stderr_sha != EMPTY_SHA256 or stderr_sha != _sha_text(stderr):
        raise ProofError(f"{expected_key}: stderr SHA is not the empty digest")

    evidence = _require_mapping(
        case["solver_evidence"], f"{expected_key}.solver_evidence"
    )
    _require_keys(
        evidence,
        ("returncode", "stdout", "stderr", "stdout_sha256", "stderr_sha256"),
        f"{expected_key}.solver_evidence",
    )
    if isinstance(evidence["returncode"], bool) or evidence["returncode"] != 0:
        raise ProofError(f"{expected_key}: solver evidence return code mismatch")
    if evidence["stdout"] != stdout or evidence["stderr"] != stderr:
        raise ProofError(f"{expected_key}: solver evidence raw text mismatch")
    if (
        evidence["stdout_sha256"] != stdout_sha
        or evidence["stderr_sha256"] != stderr_sha
    ):
        raise ProofError(f"{expected_key}: solver evidence SHA mismatch")

    input_sha = _require_sha(case["input_sha256"], f"{expected_key}.input_sha256")
    model_input_sha = _require_sha(
        case["model_input_sha256"], f"{expected_key}.model_input_sha256"
    )
    if input_sha != model_input_sha:
        raise ProofError(f"{expected_key}: input SHA mismatch")
    input_size = _require_int(
        case["input_size_bytes"], f"{expected_key}.input_size_bytes", minimum=1
    )
    model_input_size = _require_int(
        case["model_input_size_bytes"],
        f"{expected_key}.model_input_size_bytes", minimum=1,
    )
    if input_size != model_input_size:
        raise ProofError(f"{expected_key}: input size mismatch")

    expected_input_sha, expected_input_size = EXPECTED_INPUTS[expected_key]
    if input_sha != expected_input_sha or input_size != expected_input_size:
        raise ProofError(
            f"{expected_key}: input fingerprint differs from the pinned model"
        )
    _model, mesh, _fixed, _driven = na.get_model_bundle(domain, level)
    segments = na.get_segments(domain, level)

    try:
        payload = na.parse_raw_coupled_stdout(
            stdout,
            len(na.LOADS),
            len(mesh.triangles),
            len(segments),
            len(mesh.nodes),
        )
    except Exception as error:
        raise ProofError(
            f"{expected_key}: raw stdout rejected: "
            f"{type(error).__name__}: {error}"
        ) from error

    recomputed = na.evaluate_case(domain, level, payload)
    if recomputed.get("passed") is not True or recomputed.get("failures"):
        raise ProofError(f"{expected_key}: recomputed case did not pass")
    for field in (
        "key",
        "domain",
        "level",
        "passed",
        "failures",
        "max_ratios",
        "stored_energy_J",
        "stored_energy_by_step_J",
        "final_displacements",
        "nonaffinity",
        "geometry",
        "partition",
        "formulation",
    ):
        if recomputed.get(field) != case.get(field):
            raise ProofError(
                f"{expected_key}: report field {field} differs from "
                "raw stdout recomputation"
            )

    max_ratios = _require_mapping(
        recomputed["max_ratios"], f"{expected_key}.max_ratios"
    )
    if not max_ratios:
        raise ProofError(f"{expected_key}: empty max_ratios")
    categories = {}
    for name, ratio in max_ratios.items():
        value = _require_number(ratio, f"{expected_key}.max_ratios.{name}")
        if value < 0.0 or value > 1.0:
            raise ProofError(
                f"{expected_key}: ratio {name} outside [0, 1] for passed case"
            )
        category = name.split(":", 1)[0]
        if value > categories.get(category, 0.0):
            categories[category] = value
    max_ratio = max(max_ratios.values())

    steps = payload["steps"]
    if len(steps) != len(na.LOADS):
        raise ProofError(f"{expected_key}: unexpected raw step count")
    reactions_by_step = []
    for expected_step, step in enumerate(steps):
        if step["step"] != expected_step:
            raise ProofError(f"{expected_key}: raw step index mismatch")
        reactions_by_step.append({
            "step": expected_step,
            "u_bar_m": float(step["u_bar_m"]),
            "residual_max_N": float(step["residual_max_N"]),
            "reaction_fixed_x_N": float(step["reaction_fixed_x_N"]),
            "reaction_driven_x_N": float(step["reaction_driven_x_N"]),
            "reaction_fixed_y_N": float(step["reaction_fixed_y_N"]),
            "reaction_driven_y_N": float(step["reaction_driven_y_N"]),
            "energy_total_J": float(step["energy_total_J"]),
        })
    _reject_nonfinite(reactions_by_step, f"{expected_key}.reactions_by_step")

    steel_rows = [row for step in steps for row in step["steel"]]
    concrete_rows = [row for step in steps for row in step["concrete"]]
    if not steel_rows or not concrete_rows:
        raise ProofError(f"{expected_key}: missing element or steel rows")
    max_steel_strain = max(abs(float(row["strain"])) for row in steel_rows)
    max_damage = max(abs(float(row["damage"])) for row in concrete_rows)
    max_kappa = max(abs(float(row["kappa"])) for row in concrete_rows)
    max_plastic = max(
        abs(float(row["steel_plastic_strain"])) for row in steel_rows
    )
    max_alpha = max(abs(float(row["steel_alpha"])) for row in steel_rows)
    all_steel_elastic = all(
        row["steel_regime"] == "elastic" for row in steel_rows
    )
    if not all_steel_elastic:
        raise ProofError(f"{expected_key}: steel regime is not elastic")
    max_steel_dissipation_density = max(
        max(
            abs(float(row["steel_dissipation_J_m3"])),
            abs(float(row["steel_dissipation_step_J_m3"])),
        )
        for row in steel_rows
    )
    max_segment_dissipation = max(
        abs(float(row["segment_dissipation_step_J"])) for row in steel_rows
    )
    global_dissipation_keys = (
        "dissipation_concrete_step_J",
        "dissipation_concrete_cum_J",
        "dissipation_steel_step_J",
        "dissipation_steel_cum_J",
        "dissipation_total_step_J",
        "dissipation_total_cum_J",
    )
    max_global_dissipation = max(
        abs(float(step[key])) for step in steps for key in global_dissipation_keys
    )
    yield_strain = na.FY / na.ES
    elasticity = {
        "max_abs_steel_strain": max_steel_strain,
        "yield_strain": yield_strain,
        "yield_strain_fraction": max_steel_strain / yield_strain,
        "max_damage": max_damage,
        "max_kappa": max_kappa,
        "max_abs_steel_plastic_strain": max_plastic,
        "max_abs_steel_alpha": max_alpha,
        "all_steel_regime_elastic": True,
        "max_abs_steel_dissipation_density_J_m3": max_steel_dissipation_density,
        "max_abs_segment_dissipation_step_J": max_segment_dissipation,
        "max_abs_global_dissipation_J": max_global_dissipation,
    }
    _reject_nonfinite(elasticity, f"{expected_key}.elasticity")

    geo = recomputed["geometry"]
    part = recomputed["partition"]
    form = recomputed["formulation"]
    compact = {
        "key": expected_key,
        "domain": domain,
        "level": level,
        "passed": True,
        "failures": 0,
        "raw": {
            "stdout_sha256": stdout_sha,
            "stdout_bytes": len(stdout.encode("utf-8")),
            "stderr_sha256": stderr_sha,
            "input_sha256": input_sha,
            "input_bytes": input_size,
            "solver_returncode": 0,
        },
        "geometry": {
            "nodes": geo["nodes"],
            "triangles": geo["triangles"],
            "free_dofs": geo["free_dofs"],
            "area_m2": geo["area_m2"],
            "min_node_distance_m": geo["min_node_distance_m"],
            "bar_min_vertex_clearance_m": geo["bar_min_vertex_clearance_m"],
        },
        "partition": {
            "segments": part["segments"],
            "total_length_m": part["total_length_m"],
            "min_length_m": part["min_length_m"],
            "max_length_m": part["max_length_m"],
            "max_endpoint_outside": part["max_endpoint_outside"],
        },
        "formulation": {
            "formulation": form["formulation"],
            "uniform_thickness_m": form["uniform_thickness_m"],
            "concrete_volume_m3": form["concrete_volume_m3"],
            "steel_volume_m3": form["steel_volume_m3"],
            "gross_volume_m3": form["gross_volume_m3"],
        },
        "stored_energy_by_step_J": list(recomputed["stored_energy_by_step_J"]),
        "stored_energy_J": recomputed["stored_energy_J"],
        "nonaffinity": recomputed["nonaffinity"],
        "reactions_by_step": reactions_by_step,
        "max_ratio": max_ratio,
        "max_ratio_by_category": dict(sorted(categories.items())),
        "elasticity": elasticity,
    }
    _reject_nonfinite(compact, expected_key)
    return compact, recomputed


def validate_study(report, recomputed_cases):
    report = _require_mapping(report, "report")
    study_reported = _require_mapping(report.get("study"), "study")
    _require_keys(
        study_reported, ("passed", "failures", "max_ratios", "details"),
        "study",
    )
    if not isinstance(recomputed_cases, list) or len(recomputed_cases) != 6:
        raise ProofError("six recomputed cases are required for the study")
    recomputed_study = na.evaluate_study(recomputed_cases)
    if _canonical(recomputed_study) != _canonical(study_reported):
        raise ProofError("reported study differs from recomputed study")
    if study_reported["passed"] is not True or study_reported["failures"] != []:
        raise ProofError("study did not pass")
    study_ratios = _require_mapping(
        study_reported["max_ratios"], "study.max_ratios"
    )
    if not study_ratios:
        raise ProofError("study max_ratios is empty")
    for name, ratio in study_ratios.items():
        value = _require_number(ratio, f"study.max_ratios.{name}")
        if value < 0.0 or value > 1.0:
            raise ProofError(f"study ratio {name} outside [0, 1]")
    study_max_ratio = max(study_ratios.values())

    details = _require_mapping(study_reported["details"], "study.details")
    domains = _require_mapping(details["domains"], "study.details.domains")
    pairs = _require_mapping(details["pairs"], "study.details.pairs")
    trapezoid = _require_mapping(domains["trapezoid"], "study.domains.trapezoid")
    rectangle = _require_mapping(domains["rectangle"], "study.domains.rectangle")
    trap_energies = _require_list(
        trapezoid["stored_energy_J"], "study.trapezoid.energies"
    )
    rect_energies = _require_list(
        rectangle["stored_energy_J"], "study.rectangle.energies"
    )
    if len(trap_energies) != 3 or len(rect_energies) != 3:
        raise ProofError("study domain energies must have three levels")
    for index, value in enumerate(trap_energies + rect_energies):
        _require_number(value, f"study.energies[{index}]")
    decrease = _require_number(
        trapezoid.get("total_energy_decrease_J"),
        "study.trapezoid.total_energy_decrease_J",
    )
    if decrease < na.ENERGY_DECREASE_MIN_J:
        raise ProofError("trapezoid energy decrease below frozen floor")
    for coarse, fine in ((0, 1), (1, 2)):
        tolerance = max(
            na.ENERGY_MONOTONE_TOL_ABS_J,
            na.ENERGY_MONOTONE_TOL_REL * abs(trap_energies[coarse]),
        )
        if trap_energies[fine] > trap_energies[coarse] + tolerance:
            raise ProofError("trapezoid stored energy increases with refinement")
    for level in (1, 2):
        tolerance = max(
            na.AFFINE_ENERGY_ABS_J,
            na.AFFINE_ENERGY_REL * abs(rect_energies[0]),
        )
        if abs(rect_energies[level] - rect_energies[0]) > tolerance:
            raise ProofError("rectangle affine energy differs across levels")
    if abs(
        decrease - (trap_energies[0] - trap_energies[2])
    ) > 1e-12:
        raise ProofError("trapezoid total decrease inconsistent")

    pair_rows = []
    for domain in na.DOMAINS:
        for coarse, fine in ((0, 1), (1, 2), (0, 2)):
            name = f"{domain}|L{coarse}-L{fine}"
            if name not in pairs:
                raise ProofError(f"study pair {name} missing")
            pair = _require_mapping(pairs[name], f"study.pairs.{name}")
            _require_keys(
                pair,
                (
                    "coarse_level",
                    "fine_level",
                    "Q_J",
                    "I_concrete_J",
                    "I_steel_J",
                    "I_total_J",
                    "difference_J",
                ),
                f"study.pairs.{name}",
            )
            if pair["coarse_level"] != coarse or pair["fine_level"] != fine:
                raise ProofError(f"study pair {name} level mismatch")
            for field in (
                "Q_J",
                "I_concrete_J",
                "I_steel_J",
                "I_total_J",
                "difference_J",
            ):
                _require_number(pair[field], f"study.pairs.{name}.{field}")
            tolerance = max(
                na.ENERGY_IDENTITY_ABS_J,
                na.ENERGY_IDENTITY_REL
                * max(abs(pair["Q_J"]), abs(pair["I_total_J"])),
            )
            error = abs(pair["difference_J"])
            if error > tolerance:
                raise ProofError(f"study pair {name} exceeds identity tolerance")
            pair_rows.append({
                "pair": name,
                "coarse_level": coarse,
                "fine_level": fine,
                "Q_J": pair["Q_J"],
                "I_concrete_J": pair["I_concrete_J"],
                "I_steel_J": pair["I_steel_J"],
                "I_total_J": pair["I_total_J"],
                "difference_J": pair["difference_J"],
                "tolerance_J": tolerance,
                "abs_difference_over_tolerance": (
                    error / tolerance if tolerance > 0.0 else math.inf
                ),
            })
    return {
        "passed": True,
        "failures": 0,
        "max_ratio": study_max_ratio,
        "max_ratios": study_ratios,
        "energies_J": {
            "trapezoid": {
                "L0": trap_energies[0],
                "L1": trap_energies[1],
                "L2": trap_energies[2],
                "total_decrease_L0_L2": decrease,
            },
            "rectangle": {
                "L0": rect_energies[0],
                "L1": rect_energies[1],
                "L2": rect_energies[2],
            },
        },
        "pairs": pair_rows,
    }


def assert_public_proof(proof):
    proof = _require_mapping(proof, "proof")
    _reject_nonfinite(proof, "proof")

    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ProofError(f"{path}: non-string key")
                if key in FORBIDDEN_KEYS:
                    raise ProofError(f"{path}.{key}: raw or private key forbidden")
                _check_string(key, f"{path}.{key}")
                visit(item, f"{path}.{key}")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        if isinstance(value, str):
            _check_string(value, path)
            return
        if value is None:
            raise ProofError(f"{path}: null value forbidden")
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            _require_number(value, path)
            return
        raise ProofError(f"{path}: unsupported proof value type")

    def _check_string(text, path):
        if len(text) > 2048:
            raise ProofError(f"{path}: string is too long for a compact proof")
        for marker in FORBIDDEN_SUBSTRINGS:
            if marker in text:
                raise ProofError(f"{path}: forbidden private or raw marker")
        if text.startswith("/") or text.startswith("~"):
            raise ProofError(f"{path}: absolute path forbidden in compact proof")

    visit(proof, "proof")
    encoded = _canonical(proof).encode("utf-8")
    if len(encoded) > MAX_PROOF_BYTES:
        raise ProofError(
            f"compact proof exceeds {MAX_PROOF_BYTES} bytes ({len(encoded)})"
        )
    return proof


def validate_report_header(report):
    report = _require_mapping(report, "report")
    _require_keys(
        report,
        (
            "schema_version",
            "scope",
            "binary",
            "binary_sha256",
            "binary_size_bytes",
            "binary_prelock_sha256",
            "binary_verified_under_lock",
            "provenance",
            "memory_budget",
            "plan_memory_budget",
            "criteria",
            "complete",
            "passed",
            "preflights",
            "cases",
            "study",
        ),
        "report",
    )


def build_proof(
    report,
    report_sha256,
    *,
    expected_report_sha256=None,
    check_repo=True,
):
    _reject_nonfinite(report, "report")
    validate_report_header(report)
    _require_sha(report_sha256, "report_sha256")
    if expected_report_sha256 is not None:
        _require_sha(expected_report_sha256, "expected_report_sha256")
        if report_sha256 != expected_report_sha256:
            raise ProofError("report SHA-256 differs from the expected digest")
    provenance = validate_provenance(report, check_repo=check_repo)
    criteria_info, memory_info = validate_criteria_and_memory(report)
    preflights = validate_preflights(report)

    cases = _require_list(report["cases"], "cases")
    if len(cases) != len(EXPECTED_KEYS):
        raise ProofError("report must contain exactly six cases")
    compact_cases = []
    recomputed_cases = []
    for index, expected_key in enumerate(EXPECTED_KEYS):
        compact, recomputed = validate_case(cases[index], expected_key)
        compact_cases.append(compact)
        recomputed_cases.append(recomputed)
    study = validate_study(report, recomputed_cases)

    proof = {
        "schema_version": PROOF_SCHEMA_VERSION,
        "kind": PROOF_KIND,
        "source_report_sha256": report_sha256,
        "scope": report["scope"],
        "provenance": provenance,
        "criteria_sha256": criteria_info["criteria_sha256"],
        "criteria": criteria_info["criteria"],
        "memory": memory_info,
        "preflights": preflights,
        "cases": compact_cases,
        "study": study,
        "interpretation": {
            "scope_kind": "offline spatial verification on three nested meshes",
            "nonaffinity_meaning": (
                "heterogeneity of the strain field, not a numerical error"
            ),
            "convergence_order_proven": False,
            "experimental_validation": False,
            "elastic_only": True,
            "solver_rerun_by_generator": False,
        },
        "links": {
            "notice": "RESULTATS.md",
            "generator": "proof.py",
            "readme": "README.md",
        },
    }
    assert_public_proof(proof)
    return proof


def _read_report_file(path, expected_report_sha256=None):
    data = Path(path).read_bytes()
    report_sha = hashlib.sha256(data).hexdigest()
    if expected_report_sha256 is not None and report_sha != expected_report_sha256:
        raise ProofError("report SHA-256 differs from the expected digest")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProofError(f"report is not UTF-8: {error}") from error
    report = _load_json_text(text, "report")
    return report, report_sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", required=True, help="read-only full report JSON")
    parser.add_argument("--out", help="write the compact proof JSON here")
    parser.add_argument(
        "--verify-proof", help="verify that an existing compact proof matches"
    )
    parser.add_argument(
        "--report-sha256",
        help="expected SHA-256 of the full report file",
    )
    args = parser.parse_args(argv)
    if bool(args.out) == bool(args.verify_proof):
        parser.error("exactly one of --out or --verify-proof is required")
    try:
        expected = args.report_sha256
        if expected is not None:
            _require_sha(expected, "expected report SHA-256")
        report, report_sha = _read_report_file(args.report, expected)
        proof = build_proof(
            report,
            report_sha,
            expected_report_sha256=expected,
        )
        if args.out:
            output = Path(args.out)
            if not output.parent.is_dir():
                raise ProofError("output directory does not exist")
            payload = (
                json.dumps(
                    proof, indent=2, sort_keys=True, ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            output.write_text(payload, encoding="utf-8")
            return 0
        existing_text = Path(args.verify_proof).read_text(encoding="utf-8")
        existing = _load_json_text(existing_text, "existing proof")
        assert_public_proof(existing)
        if _canonical(existing) != _canonical(proof):
            raise ProofError("existing compact proof differs from the report")
        return 0
    except (ProofError, OSError) as error:
        sys.stderr.write(f"proof error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
