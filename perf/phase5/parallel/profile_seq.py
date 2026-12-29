#!/usr/bin/env python3
"""Profile the sequential PCG stencil loops at ny<=512 under lock/preflight/guard.

One complete sequential solve in one guarded process; records stencil, updates,
fixed reductions, checks, true-residual phase and total times plus RSS and SHA.
Only perf/phase5/parallel/ files are written.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
import gen_parallel  # noqa: E402
import parallel_common as common  # noqa: E402
import parallel_preflight as preflight  # noqa: E402

PROFILE = HERE / "build" / "profile" / "profile"
GENERATED = HERE / "build" / "profile" / "gen" / "src" / "main.blood"
PROFILE_RE = re.compile(
    r"^profile ny=([0-9]+) nodes=([0-9]+) dofs=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) init_ns=([0-9]+) "
    r"stencil_ns=([0-9]+) update_ns=([0-9]+) reduction_ns=([0-9]+) "
    r"check_ns=([0-9]+) true_residual_ns=([0-9]+) solve_ns=([0-9]+) "
    r"total_ns=([0-9]+)$"
)
PASS_RE = re.compile(
    r"^pass index=([0-9]+) iterations=([0-9]+) total_iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) "
    r"best_true_relative_residual=([-+0-9.eE]+) "
    r"status=(restart|accept|not_converged|stagnated)$"
)
PCG_ACCEPT = 1e-10
TIMEOUT_NS = 1_000_000_000


def environment():
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    try:
        version = subprocess.run(
            [blood, "--version"], capture_output=True, text=True, timeout=10,
            env=common.clean_environment(),
        ).stdout.splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        version = None
    cores = set()
    package = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "physical id":
                package = value.strip()
            elif key.strip() == "core id":
                cores.add((package, value.strip()))
    except OSError:
        pass
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "physical_cores": len(cores) or None,
        "logical_cpus": os.cpu_count(),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "blood": version,
        "load_average_before": [round(v, 2) for v in os.getloadavg()],
    }


def provenance():
    files = {}
    for name in ("gen_parallel.py", "src/profile_tail.blood", "src/parallel_tail.blood",
                 "parallel_preflight.py", "parallel_common.py", "profile_seq.py",
                 "Makefile"):
        path = HERE / name
        files[name] = common.sha256_file(path) if path.is_file() else None
    return {
        "reference_commit": gen_parallel.REFERENCE_COMMIT,
        "scale_generated_source_sha256": gen_parallel.SCALE_GENERATED_SHA256,
        "pcg_source_sha256": gen_parallel.PCG_MAIN_SHA256,
        "scale_preflight_sha256": common.sha256_file(preflight.base.__file__),
        "scale_preflight_expected_sha256": preflight.REFERENCE_PREFLIGHT_SHA256,
        "profile_generated_source_sha256": (
            common.sha256_file(GENERATED) if GENERATED.is_file() else None),
        "profile_binary_sha256": (
            common.sha256_file(PROFILE) if PROFILE.is_file() else None),
        "harness_files_sha256": files,
    }


def parse_profile_line(stderr_text, ny, max_iterations):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    profile_lines = [line for line in lines if line.startswith("profile ")]
    pass_lines = [line for line in lines if line.startswith("pass ")]
    other = [line for line in lines
             if not line.startswith("profile ") and not line.startswith("pass ")]
    if len(profile_lines) != 1 or other:
        raise common.HarnessError(
            "profile stderr must contain one profile line and pass trace")
    match = PROFILE_RE.match(profile_lines[0])
    if not match:
        raise common.HarnessError("malformed profile output line")
    counts = preflight.counts(ny)
    got_ny, nodes, dofs, iterations = (int(match.group(i)) for i in (1, 2, 3, 4))
    if (got_ny, nodes, dofs) != (ny, counts["nodes"], counts["dofs"]):
        raise common.HarnessError("profile counts disagree with case")
    if not 1 <= iterations <= max_iterations:
        raise common.HarnessError("profile iteration count out of bounds")
    reported = float(match.group(5))
    true_rel = float(match.group(6))
    if not (0.0 <= true_rel <= PCG_ACCEPT):
        raise common.HarnessError("profile true residual above accept")
    import math
    if not (math.isfinite(reported) and math.isfinite(true_rel)):
        raise common.HarnessError("non-finite profile residual")
    if not pass_lines:
        raise common.HarnessError("missing profile pass trace")
    passes = []
    running_total = 0
    best_seen = None
    for expected_index, line in enumerate(pass_lines, 1):
        pass_match = PASS_RE.match(line)
        if not pass_match:
            raise common.HarnessError("malformed profile pass trace line")
        index = int(pass_match.group(1))
        pass_iterations = int(pass_match.group(2))
        pass_total = int(pass_match.group(3))
        pass_reported = float(pass_match.group(4))
        pass_true = float(pass_match.group(5))
        pass_best = float(pass_match.group(6))
        status = pass_match.group(7)
        if index != expected_index or pass_iterations < 1:
            raise common.HarnessError("profile pass index/iterations invalid")
        if pass_total != running_total + pass_iterations:
            raise common.HarnessError("profile pass iteration totals disagree")
        running_total = pass_total
        if not all(math.isfinite(v) and v >= 0.0
                   for v in (pass_reported, pass_true, pass_best)):
            raise common.HarnessError("non-finite profile pass residual")
        if best_seen is None:
            if pass_best != pass_true:
                raise common.HarnessError("profile pass best residual invalid")
        else:
            if pass_best != min(best_seen, pass_true):
                raise common.HarnessError("profile pass best residual disagrees")
        best_seen = pass_best
        if expected_index < len(pass_lines):
            if status != "restart" or pass_true <= PCG_ACCEPT:
                raise common.HarnessError("profile non-final pass invalid")
        elif status != "accept":
            raise common.HarnessError("profile final pass must be accepted")
        passes.append({
            "index": index,
            "pass_iterations": pass_iterations,
            "total_iterations": pass_total,
            "reported_relative_residual": pass_reported,
            "true_relative_residual": pass_true,
            "best_true_relative_residual": pass_best,
            "status": status,
        })
    if running_total != iterations:
        raise common.HarnessError("profile pass total disagrees with iterations")
    if (passes[-1]["true_relative_residual"] != true_rel
            or passes[-1]["reported_relative_residual"] != reported):
        raise common.HarnessError("profile final pass disagrees with line")
    names = ("init_ns", "stencil_ns", "update_ns", "reduction_ns",
             "check_ns", "true_residual_ns", "solve_ns", "total_ns")
    result = {
        "ny": ny,
        "nodes": nodes,
        "dofs": dofs,
        "iterations": iterations,
        "reported_relative_residual": reported,
        "true_relative_residual": true_rel,
        "passes": passes,
    }
    for name, value in zip(names, (int(match.group(i)) for i in range(7, 15))):
        if value < 0:
            raise common.HarnessError(f"negative profile field {name}")
        result[name] = value
    main_loop_ns = (
        result["init_ns"] + result["stencil_ns"] + result["update_ns"]
        + result["reduction_ns"] + result["check_ns"]
    )
    result["main_loop_ns"] = main_loop_ns
    result["other_solve_ns"] = max(
        0, result["solve_ns"] - main_loop_ns - result["true_residual_ns"])
    denom = max(main_loop_ns, 1)
    result["shares_of_main_loop"] = {
        name: round(result[name] / denom, 6)
        for name in ("init_ns", "stencil_ns", "update_ns", "reduction_ns", "check_ns")
    }
    return result


def measure(ny=128, max_iterations=1_000_000):
    preflight.check_compute_allowed(ny)
    if not PROFILE.is_file() or not os.access(PROFILE, os.X_OK):
        raise common.HarnessError(f"missing executable {PROFILE}")
    limit = preflight.hard_address_limit(ny, 1, allocated=True)
    timeout = preflight.case_timeout(ny)
    env = {"BLOOD_THREADS": "1", "CATORY_THREADS": "1", "CATORY_PARALLEL_MIN": "0"}
    with preflight.HeavyLock():
        check = preflight.preflight_memory(ny, 1, allocated=True)
        build_check = preflight.preflight_build()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = common.execute_guarded(
                [str(PROFILE), str(ny), str(max_iterations)], folder, "profile",
                timeout=timeout, address_limit_bytes=limit, extra_env=env,
            )
            out_text, out_cut = common.read_bounded(cost["stdout_path"])
            if out_cut or out_text:
                raise common.HarnessError("unexpected profile stdout")
            err_text, err_cut = common.read_bounded(cost["stderr_path"])
            if err_cut:
                raise common.HarnessError("profile stderr exceeded bound")
    parsed = parse_profile_line(err_text, ny, max_iterations)
    public_cost = {
        key: value for key, value in cost.items()
        if key not in ("stdout_path", "stderr_path")
    }
    return {
        "schema": "catory-phase5-parallel-profile-v1",
        "kind": "sequential-loop-profile",
        "case": {
            "name": "pure bending T3 PCG stencil sequential loop profile",
            "ny": ny,
            **preflight.counts(ny),
            "scale_core_sha256": gen_parallel.SCALE_GENERATED_SHA256,
            "target": "PCG_TARGET=5e-11 recursive, true accept 1e-10",
        },
        "provenance": provenance(),
        "environment": {
            **environment(),
            "load_average_after": [round(v, 2) for v in os.getloadavg()],
            "threads": 1,
            "BLOOD_THREADS": "1",
            "CATORY_THREADS": "1",
            "CATORY_PARALLEL_MIN": "0",
        },
        "preflight": check,
        "build_preflight": build_check,
        "hard_guard": {
            "address_space_limit_bytes": limit,
            "timeout_s": cost["timeout_s"],
        },
        "cost": public_cost,
        "profile": parsed,
        "stderr_pass_lines": [
            line for line in err_text.splitlines()
            if line.strip().startswith("pass ")
        ],
        "stderr_profile_line": next(
            line for line in err_text.splitlines()
            if line.strip().startswith("profile ")),
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--max-iterations", type=int, default=1_000_000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"refusing to overwrite existing report {args.out}")
    try:
        report = measure(args.ny, args.max_iterations)
    except (common.HarnessError, preflight.PreflightError) as error:
        print(f"profile_seq: {error}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"report={args.out} sha256={common.sha256_file(args.out)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
