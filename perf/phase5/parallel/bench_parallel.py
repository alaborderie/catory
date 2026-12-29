#!/usr/bin/env python3
"""Reproducible ny<=512 campaign for the parallel p5 stencil PCG binary.

Supports bounded tiers up to ny=512 (1,051,650 DOFs, 1,051,647 free DOFs):
one complete solve per guarded process for each configured thread count
1/2/4/8/16, plus one pinned sequential scale reference (generated from verified
commit 2c2c4fea9 sources, capped at ny<=512 without modifying frozen snapshots)
per round.  Both binaries emit their pass trace and compare the compensated
true residual.  Every heavy process runs under /tmp/catory-heavy.lock (released
between variants) with a fresh strict host + cgroup-v2-ancestor preflight (swap
excluded), an RLIMIT_AS guard adapted to vectors + fixed-block workspace +
thread stacks, and a size-adapted bounded wall deadline.  The signal-safe
driver kills/reaps the whole child group before the lock can be released.  The
campaign stops on the first failure while preserving partial results in the
output report.  Only perf/phase5/parallel/ files are written and no calculation
above ny=512 is allowed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import signal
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

PARALLEL = HERE / "build" / "parallel"
REFERENCE = HERE / "build" / "scale-ref"
PARALLEL_GENERATED = HERE / "build" / "gen" / "src" / "main.blood"
REFERENCE_GENERATED = HERE / "build" / "reference" / "src" / "main.blood"
PROFILE_REPORT = HERE / "results" / "ny128-profile-traced.json"
REFERENCE_256_BINARY_SHA256 = "da8b785695a2e594b9ef1a096be2f0fe2737448a640b56a98bf40739a3ec6ea5"
REFERENCE_BINARY_SHA256 = "f05c72ad2db851a653392ae86d86c9c67c96cfbe0909e9427f61a5d95d62d85b"
PARALLEL_BINARY_SHA256 = "852a1527dcebea77dac13200bdc7466b821ba8977bd460eea8bc5db7aec2f442"
PARALLEL_GENERATED_SHA256 = "8633e5970a413633f90b5669065dc6a2f6190295b17541fc72ad06d6056b6bc4"
REFERENCE_GENERATED_SHA256 = "7441a0ad65109b4549d80324d48a058d8835b5d4dc1964d43c06a3f5e7059014"
RAW_OUTPUT_CAPTURE_LIMIT = 8192
COST_KEYS = (
    "wall_s", "user_s", "system_s", "cpu_s",
    "peak_rss_kib", "peak_rss_MiB",
    "guarded_monotonic_s", "address_space_limit_bytes",
    "timeout_s",
)
CAMPAIGN_SIGNALS = tuple(
    value for value in (
        getattr(signal, "SIGINT", None),
        getattr(signal, "SIGTERM", None),
        getattr(signal, "SIGHUP", None),
    ) if value is not None
)
PCG_ACCEPT = 1e-10
MAX_ITERATIONS = 1_000_000
LENGTH = 2.0
HEIGHT = 1.0
THICKNESS = 0.01
YOUNG = 210e9
POISSON = 0.3
SIGMA_MAX = 100e6
CURVATURE_K = SIGMA_MAX / (YOUNG * HEIGHT / 2.0)
TRACTION = THICKNESS * SIGMA_MAX * HEIGHT / 4.0
MOMENT = THICKNESS * YOUNG * CURVATURE_K * HEIGHT ** 3 / 12.0
EXACT_ENERGY = MOMENT * CURVATURE_K * LENGTH / 2.0
MAX_RESIDUAL = 1e-8
WITNESS_ANALYTIC_TOLERANCE = 5e-3
WITNESS_ANALYTIC_REQUIRED_MIN_NY = 512
DEFAULT_THREADS = (1, 2, 4, 8, 16)
DEFAULT_REPEATS = 3
PARALLEL_MIN = 50000

TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) free=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) solve_ns=([0-9]+) residual_ns=([0-9]+) "
    r"write_ns=([0-9]+) total_ns=([0-9]+) threads_requested=([0-9]+) "
    r"pool_width=([0-9]+) parallel=(true|false) tasks=([0-9]+) "
    r"tasks_apply=([0-9]+) tasks_update=([0-9]+) tasks_reduce=([0-9]+) "
    r"threshold_dofs=([0-9]+) solve_stencil_ns=([0-9]+) "
    r"solve_update_ns=([0-9]+) solve_reduction_ns=([0-9]+) "
    r"solve_check_ns=([0-9]+)$"
)
REFERENCE_TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) free=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) solve_ns=([0-9]+) residual_ns=([0-9]+) "
    r"write_ns=([0-9]+) total_ns=([0-9]+)$"
)
PASS_RE = re.compile(
    r"^pass index=([0-9]+) iterations=([0-9]+) total_iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) "
    r"best_true_relative_residual=([-+0-9.eE]+) "
    r"status=(restart|accept|not_converged|stagnated)$"
)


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
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() == "physical id":
                package = value.strip()
            elif sep and key.strip() == "core id":
                cores.add((package, value.strip()))
            elif sep and key.strip() == "model name" and cpu is None:
                cpu = value.strip()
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


def provenance(include_profile=True):
    files = {}
    for name in (
        "gen_parallel.py", "src/parallel_tail.blood", "src/profile_tail.blood",
        "src/package.blood", "parallel_preflight.py", "parallel_common.py",
        "run_locked.py", "bench_parallel.py", "profile_seq.py", "test_parallel.py",
        "Makefile", "reference/scale/scale_preflight.py",
    ):
        path = HERE / name
        files[name] = common.sha256_file(path) if path.is_file() else None
    return {
        "reference_commit": gen_parallel.REFERENCE_COMMIT,
        "pinned_pcg_source_sha256": common.sha256_file(gen_parallel.PCG_MAIN),
        "pinned_pcg_source_expected_sha256": gen_parallel.PCG_MAIN_SHA256,
        "pinned_scale_gen_sha256": common.sha256_file(gen_parallel.SCALE_GEN),
        "pinned_scale_gen_expected_sha256": gen_parallel.SCALE_GEN_SHA256,
        "pinned_scale_tail_sha256": common.sha256_file(gen_parallel.SCALE_TAIL),
        "pinned_scale_tail_expected_sha256": gen_parallel.SCALE_TAIL_SHA256,
        "pinned_scale_preflight_sha256": common.sha256_file(preflight.base.__file__),
        "pinned_scale_preflight_expected_sha256": preflight.REFERENCE_PREFLIGHT_SHA256,
        "scale_generated_source_sha256": (
            common.sha256_file(REFERENCE_GENERATED)
            if REFERENCE_GENERATED.is_file() else None),
        "scale_pinned_256_source_expected_sha256": gen_parallel.SCALE_GENERATED_SHA256,
        "scale_generated_source_expected_sha256": common.sha256_text(
            gen_parallel.scale_reference_generated()),
        "parallel_generated_source_sha256": (
            common.sha256_file(PARALLEL_GENERATED)
            if PARALLEL_GENERATED.is_file() else None),
        "parallel_generated_source_expected_sha256": PARALLEL_GENERATED_SHA256,
        "parallel_binary_sha256": (
            common.sha256_file(PARALLEL) if PARALLEL.is_file() else None),
        "parallel_binary_expected_sha256": PARALLEL_BINARY_SHA256,
        "reference_binary_sha256": (
            common.sha256_file(REFERENCE) if REFERENCE.is_file() else None),
        "reference_binary_expected_sha256": REFERENCE_BINARY_SHA256,
        "profile_report_sha256": (
            common.sha256_file(PROFILE_REPORT)
            if include_profile and PROFILE_REPORT.is_file() else None),
        "harness_files_sha256": files,
        "source_generation": (
            "gen_parallel.py verifies pinned 2c2c4fea9 snapshots, reproduces exact "
            "scale generated source SHA a99f1508..., extends the bounded cap to "
            f"ny<={gen_parallel.COMPUTE_MAX_NY} (dofs<={gen_parallel.COMPUTE_MAX_DOFS}) "
            "for p5scale/p5parallel/p5profile without modifying frozen sources, and "
            "appends src/parallel_tail.blood for p5parallel"
        ),
    }


def parse_timing(stderr_text, mode, ny, counts, iterations, *, reference=False):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing_lines = [line for line in lines if line.startswith("timing ")]
    pass_lines = [line for line in lines if line.startswith("pass ")]
    other = [line for line in lines
             if not line.startswith("timing ") and not line.startswith("pass ")]
    if len(timing_lines) != 1 or other:
        raise common.HarnessError("unexpected stderr output")
    if not pass_lines:
        raise common.HarnessError("missing pass trace")
    passes = []
    running_total = 0
    best_seen = None
    for expected_index, line in enumerate(pass_lines, 1):
        pass_match = PASS_RE.match(line)
        if not pass_match:
            raise common.HarnessError("malformed pass trace line")
        try:
            index = int(pass_match.group(1))
            pass_iterations = int(pass_match.group(2))
            pass_total = int(pass_match.group(3))
            pass_reported = float(pass_match.group(4))
            pass_true = float(pass_match.group(5))
            pass_best = float(pass_match.group(6))
        except ValueError as error:
            raise common.HarnessError("malformed pass trace value") from error
        status = pass_match.group(7)
        if index != expected_index or pass_iterations < 1:
            raise common.HarnessError("pass index/iterations invalid")
        if pass_total != running_total + pass_iterations:
            raise common.HarnessError("pass iteration totals disagree")
        running_total = pass_total
        if not all(math.isfinite(v) and v >= 0.0
                   for v in (pass_reported, pass_true, pass_best)):
            raise common.HarnessError("non-finite pass residual")
        if best_seen is None:
            if pass_best != pass_true:
                raise common.HarnessError("pass best residual invalid at first pass")
        else:
            expected_best = min(best_seen, pass_true)
            if pass_best != expected_best:
                raise common.HarnessError("pass best residual disagrees")
        best_seen = pass_best
        if expected_index < len(pass_lines):
            if status != "restart":
                raise common.HarnessError("non-final pass must restart")
            if pass_true <= PCG_ACCEPT:
                raise common.HarnessError("pass restarted below acceptance")
        else:
            if status != "accept":
                raise common.HarnessError("final pass must be accepted")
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
        raise common.HarnessError("pass trace totals disagree with iterations")
    pattern = REFERENCE_TIMING_RE if reference else TIMING_RE
    match = pattern.match(timing_lines[0])
    if not match:
        raise common.HarnessError("malformed timing line")
    if match.group(1) != mode or int(match.group(2)) != ny:
        raise common.HarnessError("timing mode/ny mismatch")
    ints = [int(match.group(i)) for i in (2, 3, 4, 5, 6, 7)]
    if (ints[1], ints[2], ints[3], ints[4], ints[5]) != (
            counts["nodes"], counts["elements"], counts["dofs"],
            counts["free_dofs"], iterations):
        raise common.HarnessError("timing counts/iterations disagree")
    try:
        reported = float(match.group(8))
        true_rel = float(match.group(9))
    except ValueError as error:
        raise common.HarnessError("malformed timing residual") from error
    if not (math.isfinite(reported) and math.isfinite(true_rel)):
        raise common.HarnessError("non-finite timing residual")
    if (passes[-1]["true_relative_residual"] != true_rel
            or passes[-1]["reported_relative_residual"] != reported):
        raise common.HarnessError("final pass trace disagrees with timing line")
    base_names = ("setup_ns", "assembly_ns", "solve_ns", "residual_ns",
                  "write_ns", "total_ns")
    result = {
        "mode": mode, "ny": ny, "nodes": ints[1], "elements": ints[2],
        "dofs": ints[3], "free": ints[4], "iterations": ints[5],
        "reported_relative_residual": reported,
        "true_relative_residual": true_rel,
        "passes": passes,
    }
    for name, value in zip(base_names, (int(match.group(i)) for i in range(10, 16))):
        if value < 0:
            raise common.HarnessError(f"negative timing {name}")
        result[name] = value
    if sum(result[name] for name in base_names[:-1]) > result["total_ns"]:
        raise common.HarnessError("phase times exceed total_ns")
    if not reference:
        result.update({
            "threads_requested": int(match.group(16)),
            "pool_width": int(match.group(17)),
            "parallel": match.group(18) == "true",
            "tasks": int(match.group(19)),
            "tasks_apply": int(match.group(20)),
            "tasks_update": int(match.group(21)),
            "tasks_reduce": int(match.group(22)),
            "threshold_dofs": int(match.group(23)),
            "solve_stencil_ns": int(match.group(24)),
            "solve_update_ns": int(match.group(25)),
            "solve_reduction_ns": int(match.group(26)),
            "solve_check_ns": int(match.group(27)),
        })
        if sum(result[name] for name in (
                "solve_stencil_ns", "solve_update_ns",
                "solve_reduction_ns", "solve_check_ns")) > result["solve_ns"]:
            raise common.HarnessError("internal solve phases exceed solve_ns")
        if result["tasks"] < 1:
            raise common.HarnessError("tasks below 1")
    return result


def parse_compact_output(text, counts, mode, expected_name):
    lines = [line.rstrip("\n") for line in text.splitlines() if line.strip()]
    if len(lines) != 10:
        raise common.HarnessError(f"output must have 10 lines, got {len(lines)}")
    fields = lines[0].split()
    if len(fields) != 14 or fields[:2] != ["#", expected_name] or fields[2] != "mode":
        raise common.HarnessError("malformed compact header")
    if (fields[4], fields[6], fields[8], fields[10], fields[12]) != (
            "ny", "nodes", "elements", "dofs", "free"):
        raise common.HarnessError("malformed header keys")
    try:
        header = {
            "mode": fields[3], "ny": int(fields[5]), "nodes": int(fields[7]),
            "elements": int(fields[9]), "dofs": int(fields[11]),
            "free": int(fields[13]),
        }
    except ValueError as error:
        raise common.HarnessError("malformed header integer") from error
    if header["mode"] != mode or header["ny"] != counts["ny"]:
        raise common.HarnessError("header mode/ny mismatch")
    for key in ("nodes", "elements", "dofs"):
        if header[key] != counts[key]:
            raise common.HarnessError(f"header {key} mismatch")
    if header["free"] != counts["free_dofs"]:
        raise common.HarnessError("header free mismatch")

    def fl(parts, index, what):
        try:
            value = float(parts[index])
        except (IndexError, ValueError) as error:
            raise common.HarnessError(f"malformed {what}") from error
        if not math.isfinite(value):
            raise common.HarnessError(f"non-finite {what}")
        return value

    residual_fields = lines[1].split()
    if len(residual_fields) != 7 or residual_fields[0] != "residual" \
            or residual_fields[1] != "iterations" \
            or residual_fields[3] != "reported_relative_residual" \
            or residual_fields[5] != "true_relative_residual":
        raise common.HarnessError("malformed residual line")
    try:
        iterations = int(residual_fields[2])
    except ValueError as error:
        raise common.HarnessError("malformed iterations") from error
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise common.HarnessError("iteration count out of bounds")
    residual = {
        "iterations": iterations,
        "reported_relative_residual": fl(residual_fields, 4, "reported residual"),
        "true_relative_residual": fl(residual_fields, 6, "true residual"),
    }
    energy_fields = lines[2].split()
    if len(energy_fields) != 7 or energy_fields[0] != "energy" \
            or energy_fields[1] != "external_work_J" \
            or energy_fields[3] != "strain_energy_J" \
            or energy_fields[5] != "strain_energy_over_exact":
        raise common.HarnessError("malformed energy line")
    energy = {
        "external_work_J": fl(energy_fields, 2, "work"),
        "strain_energy_J": fl(energy_fields, 4, "energy"),
        "strain_energy_over_exact": fl(energy_fields, 6, "energy ratio"),
    }
    reaction_fields = lines[3].split()
    if len(reaction_fields) != 7 or reaction_fields[0] != "reaction" \
            or reaction_fields[1] != "rx_middle_N" \
            or reaction_fields[3] != "ry_middle_N" \
            or reaction_fields[5] != "rx_top_N":
        raise common.HarnessError("malformed reaction line")
    reaction = {
        "rx_middle_N": fl(reaction_fields, 2, "rx middle"),
        "ry_middle_N": fl(reaction_fields, 4, "ry middle"),
        "rx_top_N": fl(reaction_fields, 6, "rx top"),
    }
    balance_fields = lines[4].split()
    if len(balance_fields) != 7 or balance_fields[0] != "balance" \
            or balance_fields[1] != "total_fx_N" \
            or balance_fields[3] != "total_fy_N" \
            or balance_fields[5] != "total_mz_Nm":
        raise common.HarnessError("malformed balance line")
    balance = {
        "total_fx_N": fl(balance_fields, 2, "balance fx"),
        "total_fy_N": fl(balance_fields, 4, "balance fy"),
        "total_mz_Nm": fl(balance_fields, 6, "balance mz"),
    }
    nx = counts["nx"]
    stride = nx + 1
    ny = counts["ny"]
    expected_witnesses = {
        "left_mid": (ny // 2) * stride,
        "right_mid": (ny // 2) * stride + nx,
        "left_bottom": 0,
        "right_top": ny * stride + nx,
        "center": (ny // 2) * stride + nx // 2,
    }
    witnesses = {}
    for line in lines[5:]:
        parts = line.split()
        if (len(parts) != 12 or parts[0] != "witness" or parts[2] != "node"
                or parts[4] != "x_m" or parts[6] != "y_m"
                or parts[8] != "ux_m" or parts[10] != "uy_m"):
            raise common.HarnessError("malformed witness line")
        name = parts[1]
        try:
            node = int(parts[3])
        except ValueError as error:
            raise common.HarnessError("malformed witness node") from error
        if name not in expected_witnesses or name in witnesses:
            raise common.HarnessError("unexpected/duplicate witness")
        if node != expected_witnesses[name]:
            raise common.HarnessError("witness node mismatch")
        item = {
            "node": node,
            "x_m": fl(parts, 5, "witness x"),
            "y_m": fl(parts, 7, "witness y"),
            "ux_m": fl(parts, 9, "witness ux"),
            "uy_m": fl(parts, 11, "witness uy"),
        }
        i = node % stride
        j = node // stride
        if abs(item["x_m"] - 2.0 * i / nx) > 1e-12 \
                or abs(item["y_m"] - (j / ny - 0.5)) > 1e-12:
            raise common.HarnessError("witness coordinate mismatch")
        witnesses[name] = item
    if set(witnesses) != set(expected_witnesses):
        raise common.HarnessError("missing witness")
    return {"header": header, **residual, **energy, "reaction": reaction,
            "balance": balance, "witnesses": witnesses}


def exact_witness_displacement(row, col, nx, ny):
    x = LENGTH * col / nx
    y = HEIGHT * (row / ny - 0.5)
    ux = CURVATURE_K * x * y
    uy = -CURVATURE_K * (x * x + POISSON * y * y) / 2.0
    return x, y, ux, uy


def witness_analytic_report(parsed, counts, *,
                            tolerance=WITNESS_ANALYTIC_TOLERANCE):
    ny = counts["ny"]
    nx = counts["nx"]
    required = ny >= WITNESS_ANALYTIC_REQUIRED_MIN_NY
    rows_cols = {
        "left_mid": (ny // 2, 0),
        "right_mid": (ny // 2, nx),
        "left_bottom": (0, 0),
        "right_top": (ny, nx),
        "center": (ny // 2, nx // 2),
    }
    worst = 0.0
    finite = True
    points = {}
    witnesses = parsed.get("witnesses", {})
    for name, (row, col) in rows_cols.items():
        _x, _y, ux, uy = exact_witness_displacement(row, col, nx, ny)
        item = witnesses.get(name)
        if not isinstance(item, dict):
            finite = False
            points[name] = {
                "analytic_ux_m": ux, "analytic_uy_m": uy,
                "gap_ux": None, "gap_uy": None, "relative_gap": None,
            }
            continue
        got_ux = item.get("ux_m")
        got_uy = item.get("uy_m")
        if not (_finite_number(got_ux) and _finite_number(got_uy)):
            finite = False
            points[name] = {
                "analytic_ux_m": ux, "analytic_uy_m": uy,
                "gap_ux": None, "gap_uy": None, "relative_gap": None,
            }
            continue
        scale = max(abs(ux), abs(uy), 1e-12)
        gap_x = abs(got_ux - ux) / scale
        gap_y = abs(got_uy - uy) / scale
        gap = max(gap_x, gap_y)
        if not (math.isfinite(gap_x) and math.isfinite(gap_y) and math.isfinite(gap)):
            finite = False
            points[name] = {
                "analytic_ux_m": ux, "analytic_uy_m": uy,
                "gap_ux": None, "gap_uy": None, "relative_gap": None,
            }
        else:
            worst = max(worst, gap)
            points[name] = {
                "analytic_ux_m": ux, "analytic_uy_m": uy,
                "gap_ux": gap_x, "gap_uy": gap_y, "relative_gap": gap,
            }
    finite = finite and math.isfinite(worst)
    tol_ok = _finite_number(tolerance) and tolerance >= 0.0
    within = finite and tol_ok and worst <= tolerance
    return {
        "max_relative_gap": worst if finite else None,
        "finite": finite,
        "required_for_acceptance": required,
        "tolerance_enforced": required,
        "tolerance": tolerance,
        "within_tolerance": within,
        "points": points,
    }


def validate_result(parsed, counts, *,
                    witness_analytic_tolerance=WITNESS_ANALYTIC_TOLERANCE):
    checks = {}
    ny = counts["ny"]
    reported = parsed["reported_relative_residual"]
    true_rel = parsed["true_relative_residual"]
    numeric_values = []
    for witness in parsed["witnesses"].values():
        numeric_values.extend((witness["ux_m"], witness["uy_m"]))
    numeric_values.extend(parsed["reaction"].values())
    numeric_values.extend(parsed["balance"].values())
    numeric_values.extend((
        parsed["external_work_J"], parsed["strain_energy_J"],
        parsed["strain_energy_over_exact"], reported, true_rel,
    ))
    checks["all_numeric_finite"] = all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
        for value in numeric_values
    )
    checks["iterations_positive"] = parsed["iterations"] >= 1
    checks["reported_residual_within_accept"] = (
        math.isfinite(reported) and 0.0 <= reported <= PCG_ACCEPT)
    checks["true_residual_within_accept"] = (
        math.isfinite(true_rel) and 0.0 <= true_rel <= PCG_ACCEPT)
    reaction = parsed["reaction"]
    checks["support_reaction_middle_x"] = (
        abs(reaction["rx_middle_N"]) / TRACTION <= MAX_RESIDUAL)
    checks["support_reaction_middle_y"] = (
        abs(reaction["ry_middle_N"]) / TRACTION <= MAX_RESIDUAL)
    checks["support_reaction_top_x"] = (
        abs(reaction["rx_top_N"]) / TRACTION <= MAX_RESIDUAL)
    balance = parsed["balance"]
    checks["balance_fx"] = abs(balance["total_fx_N"]) / TRACTION <= MAX_RESIDUAL
    checks["balance_fy"] = abs(balance["total_fy_N"]) / TRACTION <= MAX_RESIDUAL
    checks["balance_mz"] = (
        abs(balance["total_mz_Nm"]) / MOMENT <= MAX_RESIDUAL)
    work = parsed["external_work_J"]
    energy = parsed["strain_energy_J"]
    ratio = parsed["strain_energy_over_exact"]
    checks["work_positive"] = math.isfinite(work) and work > 0.0
    checks["energy_positive"] = math.isfinite(energy) and energy > 0.0
    checks["work_equals_twice_energy"] = (
        work > 0.0 and abs(work - 2.0 * energy) / work <= 1e-8)
    checks["energy_not_above_exact"] = (
        math.isfinite(ratio) and 0.0 < ratio <= 1.0 + MAX_RESIDUAL)
    checks["energy_ratio_matches_values"] = (
        energy > 0.0 and abs(ratio - energy / EXACT_ENERGY)
        / max(abs(ratio), 1e-300) <= 1e-12)
    checks["energy_ratio_reasonable"] = ratio >= 0.99 if ny >= 128 else True
    w = parsed["witnesses"]
    checks["fixed_witness_middle_exact_zero"] = (
        w["left_mid"]["ux_m"] == 0.0 and w["left_mid"]["uy_m"] == 0.0)
    analytic = witness_analytic_report(
        parsed, counts, tolerance=witness_analytic_tolerance)
    checks["witness_analytic_finite"] = analytic["finite"]
    if analytic["required_for_acceptance"]:
        checks["witness_analytic_within_tolerance"] = (
            analytic["finite"] and analytic["within_tolerance"])
    failures = [name for name, ok in checks.items() if not ok]
    return {
        "checks": checks,
        "failures": failures,
        "passed": not failures,
        "witness_analytic": analytic,
        "witness_analytic_max_relative_gap": analytic["max_relative_gap"],
        "witness_analytic_finite": analytic["finite"],
        "witness_analytic_required_for_acceptance": analytic[
            "required_for_acceptance"],
    }


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def compare_to_reference(sample_parsed, reference_parsed):
    expected_nodes = {
        "left_mid": sample_parsed["witnesses"]["left_mid"]["node"],
        "right_mid": sample_parsed["witnesses"]["right_mid"]["node"],
        "left_bottom": sample_parsed["witnesses"]["left_bottom"]["node"],
        "right_top": sample_parsed["witnesses"]["right_top"]["node"],
        "center": sample_parsed["witnesses"]["center"]["node"],
    }
    numeric_values = []
    witness_gaps = {}
    worst = 0.0
    for name, node in expected_nodes.items():
        a = sample_parsed["witnesses"][name]
        b = reference_parsed["witnesses"][name]
        numeric_values.extend((
            a["x_m"], a["y_m"], a["ux_m"], a["uy_m"],
            b["x_m"], b["y_m"], b["ux_m"], b["uy_m"],
        ))
        if not all(_finite_number(value) for value in (
                a["x_m"], a["y_m"], a["ux_m"], a["uy_m"],
                b["x_m"], b["y_m"], b["ux_m"], b["uy_m"])):
            witness_gaps[name] = math.inf
            worst = math.inf
            continue
        gap = max(abs(a["ux_m"] - b["ux_m"]), abs(a["uy_m"] - b["uy_m"])) \
            / max(abs(b["ux_m"]), abs(b["uy_m"]), 1e-30)
        if not math.isfinite(gap):
            gap = math.inf
        witness_gaps[name] = gap
        worst = max(worst, gap)
    reaction_gaps = {}
    for key in ("rx_middle_N", "ry_middle_N", "rx_top_N"):
        sample_value = sample_parsed["reaction"][key]
        reference_value = reference_parsed["reaction"][key]
        numeric_values.extend((sample_value, reference_value))
        if not all(_finite_number(value) for value in (sample_value, reference_value)):
            reaction_gaps[key] = math.inf
        else:
            reaction_gaps[key] = abs(sample_value - reference_value)
    reaction_scaled = max(reaction_gaps.values()) / TRACTION
    if not math.isfinite(reaction_scaled):
        reaction_scaled = math.inf
    sample_energy = sample_parsed["strain_energy_J"]
    reference_energy = reference_parsed["strain_energy_J"]
    sample_work = sample_parsed["external_work_J"]
    reference_work = reference_parsed["external_work_J"]
    residual_sample = sample_parsed["true_relative_residual"]
    residual_reference = reference_parsed["true_relative_residual"]
    reported_sample = sample_parsed["reported_relative_residual"]
    reported_reference = reference_parsed["reported_relative_residual"]
    ratio_sample = sample_parsed["strain_energy_over_exact"]
    ratio_reference = reference_parsed["strain_energy_over_exact"]
    numeric_values.extend((
        sample_energy, reference_energy, sample_work, reference_work,
        residual_sample, residual_reference,
        reported_sample, reported_reference,
        ratio_sample, ratio_reference,
    ))
    all_finite = all(_finite_number(value) for value in numeric_values)
    if all_finite:
        energy_gap = abs(sample_energy - reference_energy) \
            / max(abs(reference_energy), 1e-300)
        work_gap = abs(sample_work - reference_work) \
            / max(abs(reference_work), 1e-300)
    else:
        energy_gap = math.inf
        work_gap = math.inf
    if not math.isfinite(energy_gap):
        energy_gap = math.inf
    if not math.isfinite(work_gap):
        work_gap = math.inf
    balance_gaps = {}
    for key, scale in (
        ("total_fx_N", TRACTION), ("total_fy_N", TRACTION),
        ("total_mz_Nm", MOMENT),
    ):
        sample_value = sample_parsed["balance"][key]
        reference_value = reference_parsed["balance"][key]
        numeric_values.extend((sample_value, reference_value))
        if not all(_finite_number(value) for value in (sample_value, reference_value)):
            all_finite = False
            balance_gaps[key] = math.inf
        else:
            balance_gaps[key] = abs(sample_value - reference_value)
    balance_scaled = max(
        balance_gaps["total_fx_N"] / TRACTION,
        balance_gaps["total_fy_N"] / TRACTION,
        balance_gaps["total_mz_Nm"] / MOMENT,
    )
    if not math.isfinite(balance_scaled):
        balance_scaled = math.inf
    if all_finite:
        residual_gap = abs(residual_sample - residual_reference)
    else:
        residual_gap = math.inf
    if not math.isfinite(residual_gap):
        residual_gap = math.inf
    all_finite = all_finite and all(
        _finite_number(value) for value in (
            worst, energy_gap, work_gap, balance_scaled, residual_gap))
    # Iteration count is diagnostic after a restart: different summation order
    # between the parallel reduction blocks and the sequential reference can
    # change the number of iterations while the converged solution and true
    # residual remain within the strict unchanged tolerances.  The 1-thread
    # witness still requires strict equality via t1_matches_reference_numerically.
    checks = {
        "all_values_finite": all_finite,
        "witness_gap_tight": worst <= 1e-10,
        "reaction_gap_tight": reaction_scaled <= 1e-10,
        "energy_gap_tight": energy_gap <= 1e-10,
        "work_gap_tight": work_gap <= 1e-10,
        "balance_gap_tight": balance_scaled <= 1e-10,
        "true_residual_gap_tight": residual_gap <= 1e-12,
    }
    return {
        "iterations_sample": sample_parsed["iterations"],
        "iterations_reference": reference_parsed["iterations"],
        "iterations_equal": sample_parsed["iterations"]
        == reference_parsed["iterations"],
        "iterations_diagnostic_only": True,
        "witness_worst_relative_gap": worst,
        "witness_gaps": witness_gaps,
        "reaction_max_over_traction": reaction_scaled,
        "reaction_gaps_N": reaction_gaps,
        "strain_energy_relative_gap": energy_gap,
        "external_work_relative_gap": work_gap,
        "balance_max_scaled": balance_scaled,
        "balance_gaps": balance_gaps,
        "true_residual_abs_gap": residual_gap,
        "checks": checks,
        "failures": [k for k, v in checks.items() if not v],
        "passed": all(checks.values()),
    }


def t1_matches_reference_numerically(t1_samples, reference_samples):
    """Strict t1-vs-reference check: iterations and every value exactly equal."""
    if not t1_samples or len(t1_samples) != len(reference_samples):
        return False
    for run, reference in zip(t1_samples, reference_samples):
        try:
            sample = run["parsed"]
            ref = reference["parsed"]
            comparison = compare_to_reference(sample, ref)
            if not comparison["passed"]:
                return False
            if sample["iterations"] != ref["iterations"]:
                return False
            for name, witness in sample["witnesses"].items():
                other = ref["witnesses"][name]
                for key in ("x_m", "y_m", "ux_m", "uy_m"):
                    if not _finite_number(witness[key]):
                        return False
                    if witness[key] != other[key]:
                        return False
            for key in ("rx_middle_N", "ry_middle_N", "rx_top_N"):
                if not _finite_number(sample["reaction"][key]):
                    return False
                if sample["reaction"][key] != ref["reaction"][key]:
                    return False
            for key in ("total_fx_N", "total_fy_N", "total_mz_Nm"):
                if not _finite_number(sample["balance"][key]):
                    return False
                if sample["balance"][key] != ref["balance"][key]:
                    return False
            for key in ("external_work_J", "strain_energy_J",
                        "strain_energy_over_exact",
                        "true_relative_residual",
                        "reported_relative_residual"):
                if not _finite_number(sample[key]):
                    return False
                if sample[key] != ref[key]:
                    return False
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
    return True

def preflight_summary(check):
    return {
        "host_memavailable_bytes": check["host"]["memavailable_bytes"],
        "effective_available_bytes": check["effective_available_bytes"],
        "required_bytes": check["required_bytes"],
        "margin_bytes": check["margin_bytes"],
        "swap_excluded": check["swap_excluded"],
        "threads": check["threads"],
        "estimated_peak_bytes": check["estimated_peak_bytes"],
        "allocated_vector_bytes": check["allocated_vector_bytes"],
        "workspace_bytes": check["workspace_bytes"],
        "thread_stack_bytes": check["thread_stack_bytes"],
        "cgroup_levels_checked": len(check["cgroup"]["levels"]),
        "cgroup_v2_verified": check["cgroup"]["cgroup_v2_verified"],
        "cgroup_limiting_constraint": check["cgroup"]["limiting_constraint"],
    }


def _bound_text(text, already_truncated=False, limit=RAW_OUTPUT_CAPTURE_LIMIT):
    data = text.encode("utf-8", "replace")
    if len(data) > limit:
        return data[:limit].decode("utf-8", "replace"), True
    return text, bool(already_truncated)


def extract_raw_quantities(parsed):
    return {
        "witnesses": parsed["witnesses"],
        "energy": {
            "external_work_J": parsed["external_work_J"],
            "strain_energy_J": parsed["strain_energy_J"],
            "strain_energy_over_exact": parsed["strain_energy_over_exact"],
        },
        "reaction": parsed["reaction"],
        "balance": parsed["balance"],
        "residuals": {
            "iterations": parsed["iterations"],
            "reported_relative_residual": parsed["reported_relative_residual"],
            "true_relative_residual": parsed["true_relative_residual"],
        },
    }


def _verify_file_sha256(path, expected, label, *, executable=False):
    path = Path(path)
    if not path.is_file():
        raise common.HarnessError(f"missing {label}: {path}")
    if executable and not os.access(path, os.X_OK):
        raise common.HarnessError(f"non-executable {label}: {path}")
    try:
        observed = common.sha256_file(path)
    except OSError as error:
        raise common.HarnessError(f"cannot read {label}: {error}") from error
    if observed != expected:
        raise common.HarnessError(
            f"{label} SHA-256 mismatch: got {observed}, expected {expected}"
        )
    return observed


def verify_pinned_sources():
    return {
        "pcg_main_sha256": _verify_file_sha256(
            gen_parallel.PCG_MAIN, gen_parallel.PCG_MAIN_SHA256,
            "pinned pcg source"),
        "scale_gen_sha256": _verify_file_sha256(
            gen_parallel.SCALE_GEN, gen_parallel.SCALE_GEN_SHA256,
            "pinned scale generator"),
        "scale_tail_sha256": _verify_file_sha256(
            gen_parallel.SCALE_TAIL, gen_parallel.SCALE_TAIL_SHA256,
            "pinned scale tail"),
        "scale_preflight_sha256": _verify_file_sha256(
            Path(preflight.base.__file__), preflight.REFERENCE_PREFLIGHT_SHA256,
            "pinned scale preflight"),
    }


def verify_runtime_artifacts(*, binary, is_reference,
                             expected_binary_sha256=None,
                             generated_source=None,
                             expected_generated_sha256=None):
    pinned = verify_pinned_sources()
    if is_reference:
        exp_bin = (
            REFERENCE_BINARY_SHA256
            if expected_binary_sha256 is None else expected_binary_sha256)
        gen_path = (
            REFERENCE_GENERATED
            if generated_source is None else Path(generated_source))
        exp_gen = (
            REFERENCE_GENERATED_SHA256
            if expected_generated_sha256 is None else expected_generated_sha256)
        if expected_generated_sha256 is None:
            recomputed = common.sha256_text(
                gen_parallel.scale_reference_generated())
            if recomputed != exp_gen:
                raise common.HarnessError(
                    "recomputed reference generated source SHA-256 mismatch: "
                    f"got {recomputed}, expected {exp_gen}"
                )
        label_prefix = "reference"
    else:
        exp_bin = (
            PARALLEL_BINARY_SHA256
            if expected_binary_sha256 is None else expected_binary_sha256)
        gen_path = (
            PARALLEL_GENERATED
            if generated_source is None else Path(generated_source))
        exp_gen = (
            PARALLEL_GENERATED_SHA256
            if expected_generated_sha256 is None else expected_generated_sha256)
        if expected_generated_sha256 is None:
            recomputed = common.sha256_text(
                gen_parallel.generate(
                    HERE / "src" / "parallel_tail.blood", "p5parallel",
                    "usage: p5parallel <witness|stencil> NY MAX_ITERATIONS"
                ).decode("utf-8")
            )
            if recomputed != exp_gen:
                raise common.HarnessError(
                    "recomputed parallel generated source SHA-256 mismatch: "
                    f"got {recomputed}, expected {exp_gen}"
                )
        label_prefix = "parallel"
    gen_sha = _verify_file_sha256(
        gen_path, exp_gen, f"{label_prefix} generated source")
    bin_sha = _verify_file_sha256(
        binary, exp_bin, f"{label_prefix} binary", executable=True)
    return {
        **pinned,
        "binary_sha256": bin_sha,
        "generated_source_sha256": gen_sha,
    }


def verify_launch_artifacts():
    ref = verify_runtime_artifacts(binary=REFERENCE, is_reference=True)
    par = verify_runtime_artifacts(binary=PARALLEL, is_reference=False)
    return {
        "reference_binary_sha256": ref["binary_sha256"],
        "reference_generated_source_sha256": ref["generated_source_sha256"],
        "parallel_binary_sha256": par["binary_sha256"],
        "parallel_generated_source_sha256": par["generated_source_sha256"],
    }


def reserve_output_path(out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    os.close(fd)
    return out_path


def write_report_atomic(out_path, report):
    out_path = Path(out_path)
    text = json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_mask = hasattr(signal, "pthread_sigmask")
    original_mask = None
    tmp_path = None
    try:
        if has_mask and CAMPAIGN_SIGNALS:
            original_mask = signal.pthread_sigmask(
                signal.SIG_BLOCK, CAMPAIGN_SIGNALS)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.", suffix=".tmp",
            dir=str(out_path.parent),
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
        try:
            dir_fd = os.open(str(out_path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        if original_mask is not None:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
            except (AttributeError, OSError):
                pass
    return text


def run_one(binary, ny, mode, *, threads, is_reference=False,
            timeout=None, parallel_min=PARALLEL_MIN,
            verify_artifacts=True, expected_binary_sha256=None,
            generated_source=None, expected_generated_sha256=None,
            lock_path=None):
    counts = preflight.check_compute_allowed(ny)
    binary = Path(binary)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise common.HarnessError(f"missing executable {binary}")
    preflight_threads = max(1, threads)
    limit = preflight.hard_address_limit(
        ny, preflight_threads, allocated=True)
    effective_timeout = preflight.case_timeout(ny) if timeout is None else timeout
    if is_reference:
        extra_env = {"BLOOD_THREADS": "1", "CATORY_THREADS": "1"}
    else:
        extra_env = {
            "BLOOD_THREADS": str(threads),
            "CATORY_THREADS": str(threads),
            "CATORY_PARALLEL_MIN": str(parallel_min),
        }
    verified_artifacts = None
    active_lock = preflight.LOCK_PATH if lock_path is None else Path(lock_path)
    with preflight.HeavyLock(active_lock):
        if verify_artifacts:
            verified_artifacts = verify_runtime_artifacts(
                binary=binary,
                is_reference=is_reference,
                expected_binary_sha256=expected_binary_sha256,
                generated_source=generated_source,
                expected_generated_sha256=expected_generated_sha256,
            )
        check = preflight.preflight_memory(
            ny, preflight_threads, allocated=True)
        with tempfile.TemporaryDirectory() as temporary:
            temp_dir = Path(temporary)
            try:
                cost = common.execute_guarded(
                    [str(binary), mode, str(ny), str(MAX_ITERATIONS)],
                    temp_dir, "run", extra_env=extra_env,
                    timeout=effective_timeout, address_limit_bytes=limit,
                )
            except common.HarnessError as error:
                diag = {"stage": "execution"}
                out_file = temp_dir / "run.out"
                err_file = temp_dir / "run.err"
                if out_file.is_file():
                    raw_out, raw_out_cut = common.read_bounded(
                        out_file, RAW_OUTPUT_CAPTURE_LIMIT)
                    diag["raw_stdout"] = raw_out
                    diag["raw_stdout_truncated"] = raw_out_cut
                if err_file.is_file():
                    raw_err, raw_err_cut = common.read_bounded(
                        err_file, RAW_OUTPUT_CAPTURE_LIMIT)
                    diag["raw_stderr"] = raw_err
                    diag["raw_stderr_truncated"] = raw_err_cut
                error.diagnostics = diag
                raise
            out_text, out_cut = common.read_bounded(cost["stdout_path"])
            err_text, err_cut = common.read_bounded(cost["stderr_path"])
    raw_stdout, raw_stdout_truncated = _bound_text(
        out_text, out_cut, RAW_OUTPUT_CAPTURE_LIMIT)
    raw_stderr, raw_stderr_truncated = _bound_text(
        err_text, err_cut, RAW_OUTPUT_CAPTURE_LIMIT)
    stdout_sha = common.sha256_text(out_text)
    try:
        if out_cut:
            raise common.HarnessError("stdout exceeded bound")
        if err_cut:
            raise common.HarnessError("stderr exceeded bound")
        if is_reference:
            parsed = parse_compact_output(out_text, counts, mode, "p5scale")
            timing = parse_timing(
                err_text, mode, ny, counts, parsed["iterations"],
                reference=True)
        else:
            parsed = parse_compact_output(out_text, counts, mode, "p5parallel")
            timing = parse_timing(
                err_text, mode, ny, counts, parsed["iterations"],
                reference=False)
            if abs(timing["true_relative_residual"]
                   - parsed["true_relative_residual"]) > 1e-15:
                raise common.HarnessError("timing/stdout true residual disagree")
    except common.HarnessError as error:
        error.diagnostics = {
            "stage": "parsing",
            "raw_stdout": raw_stdout,
            "raw_stdout_truncated": raw_stdout_truncated,
            "raw_stderr": raw_stderr,
            "raw_stderr_truncated": raw_stderr_truncated,
            "stdout_sha256": stdout_sha,
            "cost": {k: cost[k] for k in COST_KEYS if k in cost},
            "preflight": preflight_summary(check),
        }
        raise
    return {
        "counts": counts,
        "parsed": parsed,
        "raw_quantities": extract_raw_quantities(parsed),
        "raw_stdout": raw_stdout,
        "raw_stdout_truncated": raw_stdout_truncated,
        "timing": timing,
        "cost": cost,
        "stdout_sha256": stdout_sha,
        "validation": validate_result(parsed, counts),
        "preflight": check,
        "verified_artifacts": verified_artifacts,
        "hard_guard": {
            "address_space_limit_bytes": limit,
            "timeout_s": cost["timeout_s"],
            "timeout_policy": {
                "reference_ny": preflight.TIMEOUT_REFERENCE_NY,
                "reference_dofs": preflight.TIMEOUT_REFERENCE_DOFS,
                "reference_solve_s": preflight.TIMEOUT_REFERENCE_SOLVE_S,
                "safety_factor": preflight.TIMEOUT_SAFETY_FACTOR,
                "base_s": preflight.TIMEOUT_BASE_S,
                "max_s": preflight.TIMEOUT_MAX_S,
            },
            "threads": preflight_threads,
        },
    }


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def summarize(samples, fields):
    result = {}
    for field in fields:
        values = [s[field] for s in samples]
        result[field] = {
            "median": median(values), "min": min(values), "max": max(values),
        }
    return result


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    return value


def measure(ny=128, repeats=3, thread_counts=DEFAULT_THREADS, *,
            runner=None, verify_binaries=True, out_path=None,
            lock_path=None, after_write_hook=None):
    if ny > preflight.COMPUTE_MAX_NY:
        raise common.HarnessError(
            f"parallel campaign is bounded to ny <= {preflight.COMPUTE_MAX_NY}")
    if repeats < 1:
        raise common.HarnessError("repeats must be >= 1")
    thread_counts = tuple(thread_counts)
    if not thread_counts:
        raise common.HarnessError("thread_counts must be non-empty")
    for t in thread_counts:
        preflight.validate_threads(t)
    counts = preflight.check_compute_allowed(ny)
    if verify_binaries:
        verify_launch_artifacts()
    prov = provenance(include_profile=True)
    env = environment()
    active_lock = preflight.LOCK_PATH if lock_path is None else Path(lock_path)
    with preflight.HeavyLock(active_lock):
        if verify_binaries:
            verify_launch_artifacts()
        build_check = preflight.preflight_build()
        initial_check = preflight.preflight_memory(
            ny, max(thread_counts), allocated=True)
    if out_path is not None:
        out_path = Path(out_path)
        try:
            reserve_output_path(out_path)
        except FileExistsError as error:
            raise common.HarnessError(
                f"refusing to overwrite existing report {out_path}"
            ) from error
    if runner is None:
        def execute(binary, case_ny, mode, *, threads, is_reference=False):
            return run_one(
                binary, case_ny, mode, threads=threads,
                is_reference=is_reference, verify_artifacts=verify_binaries,
                lock_path=active_lock,
            )
    else:
        execute = runner

    samples = {f"t{t}": [] for t in thread_counts}
    reference_samples = []
    reference_detail = []
    t1_parsed = []
    reference_parsed = []
    trials = []
    failures = []
    stopped_early = False
    stopped_at = None
    completed_rounds = 0
    interrupted_signal = None

    def build_report(*, in_progress=False):
        local_failures = list(failures)
        if not in_progress:
            for group_name, group in [("reference", reference_samples),
                                      *[(k, v) for k, v in samples.items()]]:
                if group and not all(run["validation"]["passed"] for run in group):
                    msg = f"{group_name} validation failed"
                    if msg not in local_failures and not any(
                            f.startswith(msg) for f in local_failures):
                        local_failures.append(msg)
            for name, group in samples.items():
                if group and not all(
                        s["comparison_to_reference"]["passed"] for s in group):
                    msg = f"{name} comparison to reference failed"
                    if msg not in local_failures and not any(
                            f.startswith(msg) for f in local_failures):
                        local_failures.append(msg)
                if group and len({s["stdout_sha256"] for s in group}) != 1:
                    msg = f"{name} stdout not deterministic across rounds"
                    if msg not in local_failures:
                        local_failures.append(msg)
        t1_matches = (
            t1_matches_reference_numerically(
                [{"parsed": parsed} for parsed in t1_parsed],
                [{"parsed": parsed}
                 for parsed in reference_parsed[:len(t1_parsed)]])
            if t1_parsed else False
        )
        if (not in_progress and 1 in thread_counts and not stopped_early
                and not t1_matches):
            msg = "t1 does not match reference numerically"
            if msg not in local_failures:
                local_failures.append(msg)
        parallel_groups = [
            name for name, group in samples.items() if name != "t1" and group
        ]
        parallel_shas = {
            s["stdout_sha256"]
            for name in parallel_groups
            for s in samples[name]
        }
        if not in_progress and parallel_groups and len(parallel_shas) != 1:
            msg = "parallel configs 2..16 stdout SHA differ"
            if msg not in local_failures:
                local_failures.append(msg)
        reference_shas = {run["stdout_sha256"] for run in reference_samples}
        if not in_progress and reference_samples and len(reference_shas) != 1:
            msg = "reference stdout not deterministic across rounds"
            if msg not in local_failures:
                local_failures.append(msg)

        timing_fields = (
            "setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns",
            "total_ns", "solve_stencil_ns", "solve_update_ns",
            "solve_reduction_ns", "solve_check_ns",
        )
        summary = {}
        if reference_samples:
            last_ref = reference_samples[-1]
            reference_summary = {
                "samples": len(reference_samples),
                "stdout_sha256_set": sorted(reference_shas),
                "timing": summarize(
                    [{"wall_s": r["cost"]["wall_s"],
                      "RSS_MiB": r["cost"]["peak_rss_MiB"],
                      **r["timing"]} for r in reference_samples],
                    ("setup_ns", "assembly_ns", "solve_ns", "residual_ns",
                     "write_ns", "total_ns", "wall_s", "RSS_MiB"),
                ),
                "iterations": last_ref["parsed"]["iterations"],
                "true_relative_residual":
                    last_ref["parsed"]["true_relative_residual"],
                "reported_relative_residual":
                    last_ref["parsed"]["reported_relative_residual"],
                "witness_analytic_max_relative_gap":
                    last_ref["validation"].get(
                        "witness_analytic_max_relative_gap"),
                "passes_last": last_ref["timing"]["passes"],
                "raw_quantities": extract_raw_quantities(last_ref["parsed"]),
                "raw_stdout": last_ref.get("raw_stdout"),
                "raw_stdout_truncated": bool(
                    last_ref.get("raw_stdout_truncated", False)),
                "samples_detail": list(reference_detail),
            }
        else:
            reference_summary = {
                "samples": 0,
                "stdout_sha256_set": [],
                "timing": None,
                "iterations": None,
                "true_relative_residual": None,
                "reported_relative_residual": None,
                "witness_analytic_max_relative_gap": None,
                "passes_last": [],
                "raw_quantities": None,
                "raw_stdout": None,
                "raw_stdout_truncated": False,
                "samples_detail": [],
            }
        t1_median_solve = None
        t1_median_total = None
        t1_median_wall = None
        for name in sorted(samples, key=lambda key: int(key[1:])):
            group = samples[name]
            if not group:
                continue
            timing_summary = summarize(
                [{"wall_s": s["cost"]["wall_s"],
                  "RSS_MiB": s["cost"]["peak_rss_MiB"],
                  **s["timing"]} for s in group],
                (*timing_fields, "wall_s", "RSS_MiB"),
            )
            if name == "t1":
                t1_median_solve = timing_summary["solve_ns"]["median"]
                t1_median_total = timing_summary["total_ns"]["median"]
                t1_median_wall = timing_summary["wall_s"]["median"]
            entry = {
                "samples": len(group),
                "requested_threads": group[0]["requested_threads"],
                "BLOOD_THREADS": str(group[0]["requested_threads"]),
                "pool_width": group[0]["timing"]["pool_width"],
                "parallel_path": group[0]["timing"]["parallel"],
                "tasks_actual": {
                    "max": group[0]["timing"]["tasks"],
                    "apply": group[0]["timing"]["tasks_apply"],
                    "update": group[0]["timing"]["tasks_update"],
                    "reduce": group[0]["timing"]["tasks_reduce"],
                },
                "timing": timing_summary,
                "iterations": group[-1]["iterations"],
                "reported_relative_residual":
                    group[-1]["reported_relative_residual"],
                "true_relative_residual": group[-1]["true_relative_residual"],
                "witness_analytic_max_relative_gap":
                    group[-1]["validation"].get(
                        "witness_analytic_max_relative_gap"),
                "passes_last": group[-1]["timing"]["passes"],
                "raw_quantities": group[-1]["raw_quantities"],
                "raw_stdout": group[-1].get("raw_stdout"),
                "raw_stdout_truncated": bool(
                    group[-1].get("raw_stdout_truncated", False)),
                "stdout_sha256_set": sorted({s["stdout_sha256"] for s in group}),
                "worst_gaps_vs_reference": {
                    "witness_relative": max(
                        s["comparison_to_reference"]["witness_worst_relative_gap"]
                        for s in group),
                    "reaction_over_traction": max(
                        s["comparison_to_reference"]["reaction_max_over_traction"]
                        for s in group),
                    "strain_energy_relative": max(
                        s["comparison_to_reference"]["strain_energy_relative_gap"]
                        for s in group),
                    "external_work_relative": max(
                        s["comparison_to_reference"]["external_work_relative_gap"]
                        for s in group),
                    "balance_scaled": max(
                        s["comparison_to_reference"]["balance_max_scaled"]
                        for s in group),
                    "true_residual_abs": max(
                        s["comparison_to_reference"]["true_residual_abs_gap"]
                        for s in group),
                },
                "median_phase_shares_of_solve": {
                    key: round(
                        timing_summary[key]["median"]
                        / max(timing_summary["solve_ns"]["median"], 1), 6)
                    for key in ("solve_stencil_ns", "solve_update_ns",
                                "solve_reduction_ns", "solve_check_ns")
                },
                "samples_detail": list(group),
            }
            if name != "t1" and t1_median_solve is not None:
                entry["speedup_vs_t1"] = {
                    "solve": round(
                        t1_median_solve / max(
                            timing_summary["solve_ns"]["median"], 1), 4),
                    "total": round(
                        t1_median_total / max(
                            timing_summary["total_ns"]["median"], 1), 4),
                    "wall": round(
                        t1_median_wall / max(
                            timing_summary["wall_s"]["median"], 1e-12), 4),
                }
            summary[name] = entry

        completed = (not in_progress) and (not stopped_early) and (
            completed_rounds == repeats)
        passed = completed and (not local_failures) and (
            interrupted_signal is None)
        if in_progress:
            status = "in_progress"
        elif interrupted_signal is not None and not completed:
            status = "interrupted"
        elif completed and not local_failures:
            status = "completed"
        else:
            status = "partial_failed"
        return {
            "schema": "catory-phase5-parallel-v1",
            "kind": f"ny{ny}-thread-campaign",
            "status": status,
            "partial": not completed,
            "interrupted_signal": interrupted_signal,
            "case": {
                "name": "pure bending T3 PCG stencil compact parallel variant",
                "ny": ny,
                **counts,
                "rounds": repeats,
                "thread_counts": list(thread_counts),
                "one_complete_solve_per_process_per_config": True,
                "parallel_min_dofs": PARALLEL_MIN,
                "target": "recursive PCG_TARGET=5e-11",
                "accept": "PCG_ACCEPT=1e-10",
                "max_passes": 16,
                "max_stagnant_passes": 2,
                "residual_reconstruction":
                    "Neumaier-compensated T3 displacement differences",
                "tol_witness": 1e-10,
                "tol_reaction": 1e-10,
                "tol_energy": 1e-10,
                "tol_work": 1e-10,
                "tol_balance": 1e-10,
                "tol_true_residual_gap": 1e-12,
                "witness_analytic_tolerance": WITNESS_ANALYTIC_TOLERANCE,
                "witness_analytic_required_min_ny":
                    WITNESS_ANALYTIC_REQUIRED_MIN_NY,
                "witness_analytic_enforced":
                    ny >= WITNESS_ANALYTIC_REQUIRED_MIN_NY,
                "case_timeout_s": preflight.case_timeout(ny),
                "pre_trial_policy": {
                    "witness_gap_tolerance": 1e-10,
                    "stop_on_first_violation": True,
                    "no_retry": True,
                    "repeat_one_proves_repeatability": False,
                },
            },
            "provenance": prov,
            "environment": {
                **env,
                "load_average_after": [round(v, 2) for v in os.getloadavg()],
            },
            "initial_preflight": initial_check,
            "build_preflight": build_check,
            "trials": list(trials),
            "reference": reference_summary,
            "configs": summary,
            "determinism": {
                "per_config_stdout_sha_equal": (
                    len(local_failures) == 0 and completed),
                "reference_stdout_sha256_set": sorted(reference_shas),
                "parallel_configs_2_16_single_sha": (
                    len(parallel_shas) == 1 if parallel_groups else False),
                "parallel_configs_2_16_stdout_sha256":
                    sorted(parallel_shas)[0] if len(parallel_shas) == 1 else None,
                "t1_matches_reference_numerically": t1_matches,
                "repeatability_proven": (
                    repeats >= 2 and completed and len(local_failures) == 0),
                "repeat_one_warning": repeats == 1,
            },
            "completed": completed,
            "stopped_on_first_failure": stopped_early,
            "stopped_at": stopped_at,
            "partial_results": {
                "preserved": True,
                "explicit_partial": not completed,
                "completed_rounds": completed_rounds,
                "reference_samples": len(reference_samples),
                "completed_configs": {k: len(v) for k, v in samples.items() if v},
                "interrupted_signal": interrupted_signal,
            },
            "failures": local_failures,
            "passed": passed,
        }

    pending_signum = None
    signal_defer_depth = 0
    old_handlers = {}

    def on_campaign_signal(signum, _frame):
        nonlocal pending_signum
        if pending_signum is None:
            pending_signum = signum
        if signal_defer_depth:
            return
        raise common.SignalExit(signum)

    def _write_atomic_now(*, in_progress):
        nonlocal signal_defer_depth
        if out_path is None:
            return
        signal_defer_depth += 1
        try:
            write_report_atomic(
                out_path, build_report(in_progress=in_progress))
        finally:
            signal_defer_depth -= 1

    def persist(stage_label, *, in_progress=True):
        if out_path is None:
            return
        _write_atomic_now(in_progress=in_progress)
        if after_write_hook is not None:
            after_write_hook(stage_label, out_path)

    def record_signal(round_number, config_name, signum, *, before_next=False):
        nonlocal interrupted_signal, stopped_early, stopped_at
        interrupted_signal = signum
        if before_next:
            reason = f"interrupted by signal {signum} before {config_name}"
        else:
            reason = f"{config_name} interrupted by signal {signum}"
        failures.append(reason)
        stopped_early = True
        stopped_at = {
            "round": round_number, "config": config_name,
            "stage": "signal", "signal": signum, "reason": reason,
        }
        trials.append({
            "round": round_number, "config": config_name,
            "status": "interrupted", "stage": "signal",
            "signal": signum, "reason": reason,
        })
        _write_atomic_now(in_progress=False)

    def record_execution_error(round_number, config_name, error):
        nonlocal stopped_early, stopped_at
        diag = getattr(error, "diagnostics", None) or {}
        stage = diag.get("stage", "execution")
        reason = f"{config_name} {stage} failed: {error}"
        failures.append(reason)
        stopped_early = True
        stopped_at = {
            "round": round_number, "config": config_name,
            "stage": stage, "error_type": type(error).__name__,
            "reason": str(error),
        }
        trial_entry = {
            "round": round_number, "config": config_name,
            "status": "failed", "stage": stage,
            "error_type": type(error).__name__,
            "reason": str(error),
        }
        for key in (
            "raw_stdout", "raw_stdout_truncated",
            "raw_stderr", "raw_stderr_truncated",
            "stdout_sha256", "cost", "preflight",
        ):
            if key in diag:
                stopped_at[key] = diag[key]
                trial_entry[key] = diag[key]
        trials.append(trial_entry)
        persist(f"failed:{config_name}", in_progress=False)

    for signum in CAMPAIGN_SIGNALS:
        try:
            old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, on_campaign_signal)
        except (ValueError, OSError):
            pass

    try:
        try:
            persist("init", in_progress=True)
        except common.SignalExit as sig_err:
            record_signal(1, "reference", sig_err.signum, before_next=True)
        if not stopped_early and pending_signum is not None:
            record_signal(1, "reference", pending_signum, before_next=True)

        for round_number in range(1, repeats + 1):
            if stopped_early:
                break
            if pending_signum is not None:
                record_signal(
                    round_number, "reference", pending_signum,
                    before_next=True)
                break
            try:
                ref_run = execute(
                    REFERENCE, ny, "stencil", threads=1, is_reference=True)
            except common.SignalExit as sig_err:
                record_signal(round_number, "reference", sig_err.signum)
                break
            except (common.HarnessError, preflight.PreflightError,
                    OSError) as error:
                record_execution_error(round_number, "reference", error)
                break
            reference_samples.append(ref_run)
            reference_parsed.append(ref_run["parsed"])
            reference_detail.append({
                "round": round_number,
                "config": "reference",
                "timing": ref_run["timing"],
                "iterations": ref_run["parsed"]["iterations"],
                "reported_relative_residual":
                    ref_run["parsed"]["reported_relative_residual"],
                "true_relative_residual":
                    ref_run["parsed"]["true_relative_residual"],
                "stdout_sha256": ref_run["stdout_sha256"],
                "raw_stdout": ref_run.get("raw_stdout"),
                "raw_stdout_truncated": bool(
                    ref_run.get("raw_stdout_truncated", False)),
                "raw_quantities": extract_raw_quantities(ref_run["parsed"]),
                "cost": {
                    key: ref_run["cost"][key]
                    for key in COST_KEYS if key in ref_run["cost"]
                },
                "validation": {
                    "passed": ref_run["validation"]["passed"],
                    "failures": ref_run["validation"]["failures"],
                    "witness_analytic_max_relative_gap":
                        ref_run["validation"].get(
                            "witness_analytic_max_relative_gap"),
                    "witness_analytic_finite":
                        ref_run["validation"].get("witness_analytic_finite"),
                    "witness_analytic_required_for_acceptance":
                        ref_run["validation"].get(
                            "witness_analytic_required_for_acceptance"),
                },
                "hard_guard": ref_run["hard_guard"],
                "verified_artifacts": ref_run.get("verified_artifacts"),
            })
            trials.append({
                "round": round_number, "config": "reference",
                "status": "passed" if ref_run["validation"]["passed"] else "failed",
                "preflight": preflight_summary(ref_run["preflight"]),
                "hard_guard": ref_run["hard_guard"],
                "verified_artifacts": ref_run.get("verified_artifacts"),
            })
            if not ref_run["validation"]["passed"]:
                reason = (
                    "reference validation failed: "
                    f"{ref_run['validation']['failures']}")
                failures.append(reason)
                stopped_early = True
                stopped_at = {
                    "round": round_number, "config": "reference",
                    "stage": "validation", "reason": reason,
                }
                persist("reference", in_progress=False)
                break
            if len({r["stdout_sha256"] for r in reference_samples}) != 1:
                reason = "reference stdout not deterministic across rounds"
                failures.append(reason)
                stopped_early = True
                stopped_at = {
                    "round": round_number, "config": "reference",
                    "stage": "determinism", "reason": reason,
                }
                persist("reference", in_progress=False)
                break
            try:
                persist("reference", in_progress=True)
            except common.SignalExit as sig_err:
                record_signal(
                    round_number, f"t{thread_counts[0]}", sig_err.signum,
                    before_next=True)
                break
            if pending_signum is not None:
                record_signal(
                    round_number, f"t{thread_counts[0]}", pending_signum,
                    before_next=True)
                break

            for idx, t in enumerate(thread_counts):
                config_name = f"t{t}"
                if pending_signum is not None:
                    record_signal(
                        round_number, config_name, pending_signum,
                        before_next=True)
                    break
                run = None
                execution_stopped = False
                while True:
                    try:
                        if run is None:
                            try:
                                run = execute(
                                    PARALLEL, ny, "stencil", threads=t)
                            except common.SignalExit:
                                raise
                            except (common.HarnessError, preflight.PreflightError,
                                    OSError) as error:
                                record_execution_error(
                                    round_number, config_name, error)
                                execution_stopped = True
                                break
                        # A completed run is held with signals deferred while it
                        # is validated and atomically persisted.  A signal in
                        # the transition after execute() returns is recorded and
                        # the deferral acquisition retried, never losing run.
                        signal_defer_depth += 1
                        break
                    except common.SignalExit as sig_err:
                        if pending_signum is None:
                            pending_signum = sig_err.signum
                        if run is None:
                            record_signal(
                                round_number, config_name, sig_err.signum)
                            execution_stopped = True
                            break
                if execution_stopped:
                    break
                try:
                    comparison = compare_to_reference(
                        run["parsed"], ref_run["parsed"])
                    sample = {
                        "round": round_number,
                        "config": config_name,
                        "requested_threads": t,
                        "env": {
                            "BLOOD_THREADS": str(t),
                            "CATORY_THREADS": str(t),
                            "CATORY_PARALLEL_MIN": str(PARALLEL_MIN),
                        },
                        "timing": run["timing"],
                        "iterations": run["parsed"]["iterations"],
                        "reported_relative_residual":
                            run["parsed"]["reported_relative_residual"],
                        "true_relative_residual":
                            run["parsed"]["true_relative_residual"],
                        "stdout_sha256": run["stdout_sha256"],
                        "raw_stdout": run.get("raw_stdout"),
                        "raw_stdout_truncated": bool(
                            run.get("raw_stdout_truncated", False)),
                        "raw_quantities": extract_raw_quantities(run["parsed"]),
                        "cost": {
                            key: run["cost"][key]
                            for key in COST_KEYS if key in run["cost"]
                        },
                        "tasks": {
                            "actual_max": run["timing"]["tasks"],
                            "apply": run["timing"]["tasks_apply"],
                            "update": run["timing"]["tasks_update"],
                            "reduce": run["timing"]["tasks_reduce"],
                            "pool_width": run["timing"]["pool_width"],
                            "parallel": run["timing"]["parallel"],
                        },
                        "validation": {
                            "passed": run["validation"]["passed"],
                            "failures": run["validation"]["failures"],
                            "witness_analytic_max_relative_gap":
                                run["validation"].get(
                                    "witness_analytic_max_relative_gap"),
                            "witness_analytic_finite":
                                run["validation"].get("witness_analytic_finite"),
                            "witness_analytic_required_for_acceptance":
                                run["validation"].get(
                                    "witness_analytic_required_for_acceptance"),
                        },
                        "comparison_to_reference": comparison,
                        "hard_guard": run["hard_guard"],
                        "verified_artifacts": run.get("verified_artifacts"),
                    }
                    samples[config_name].append(sample)
                    if t == 1:
                        t1_parsed.append(run["parsed"])
                    step_failure = None
                    step_stage = None
                    if not run["validation"]["passed"]:
                        step_stage = "validation"
                        step_failure = (
                            f"{config_name} validation failed: "
                            f"{run['validation']['failures']}")
                    elif not comparison["passed"]:
                        step_stage = "comparison"
                        step_failure = (
                            f"{config_name} comparison to reference failed: "
                            f"{comparison['failures']}")
                    elif t == 1 and not t1_matches_reference_numerically(
                            [{"parsed": run["parsed"]}],
                            [{"parsed": ref_run["parsed"]}]):
                        step_stage = "t1_strict_match"
                        step_failure = (
                            "t1 witness does not strictly match reference")
                    elif len({s["stdout_sha256"]
                              for s in samples[config_name]}) != 1:
                        step_stage = "determinism"
                        step_failure = (
                            f"{config_name} stdout not deterministic across rounds")
                    elif t != 1:
                        seen_parallel = {
                            s["stdout_sha256"]
                            for name, group in samples.items()
                            if name != "t1"
                            for s in group
                        }
                        if len(seen_parallel) > 1:
                            step_stage = "parallel_determinism"
                            step_failure = "parallel configs 2..16 stdout SHA differ"
                    trials.append({
                        "round": round_number, "config": config_name,
                        "status": "passed" if step_failure is None else "failed",
                        "preflight": preflight_summary(run["preflight"]),
                        "hard_guard": run["hard_guard"],
                        "verified_artifacts": run.get("verified_artifacts"),
                    })
                    if step_failure is not None:
                        failures.append(step_failure)
                        stopped_early = True
                        stopped_at = {
                            "round": round_number, "config": config_name,
                            "stage": step_stage, "reason": step_failure,
                        }
                        persist(config_name, in_progress=False)
                        variant_stopped = True
                    else:
                        is_last_step = (
                            round_number == repeats
                            and idx == len(thread_counts) - 1)
                        if is_last_step:
                            completed_rounds = round_number
                            if pending_signum is not None:
                                interrupted_signal = pending_signum
                        persist(config_name, in_progress=not is_last_step)
                        variant_stopped = False
                finally:
                    signal_defer_depth -= 1
                if variant_stopped:
                    break
                if pending_signum is not None:
                    if is_last_step:
                        if interrupted_signal is None:
                            interrupted_signal = pending_signum
                            _write_atomic_now(in_progress=False)
                    else:
                        next_cfg = (
                            f"t{thread_counts[idx + 1]}"
                            if idx + 1 < len(thread_counts) else "reference"
                        )
                        next_round = (
                            round_number if idx + 1 < len(thread_counts)
                            else round_number + 1
                        )
                        record_signal(
                            next_round, next_cfg, pending_signum,
                            before_next=True)
                    break
            if stopped_early or interrupted_signal is not None:
                break
            completed_rounds = round_number

        if out_path is not None:
            if not stopped_early and interrupted_signal is None:
                try:
                    persist("final", in_progress=False)
                except common.SignalExit as sig_err:
                    interrupted_signal = sig_err.signum
                    _write_atomic_now(in_progress=False)
                if pending_signum is not None and interrupted_signal is None:
                    interrupted_signal = pending_signum
                    _write_atomic_now(in_progress=False)
            else:
                _write_atomic_now(in_progress=False)
        return build_report(in_progress=False)
    finally:
        for signum, handler in old_handlers.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--threads", type=int, nargs="+",
                        default=list(DEFAULT_THREADS))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = measure(
            args.ny, args.repeat, tuple(args.threads), out_path=args.out)
    except common.SignalExit as sig_err:
        print(f"bench_parallel: {sig_err}", file=sys.stderr)
        return 128 + sig_err.signum
    except (common.HarnessError, preflight.PreflightError) as error:
        print(f"bench_parallel: {error}", file=sys.stderr)
        return 2
    size = args.out.stat().st_size if args.out.is_file() else 0
    digest = common.sha256_file(args.out) if args.out.is_file() else None
    print(
        f"report={args.out} status={report['status']} passed={report['passed']} "
        f"completed={report['completed']} partial={report['partial']} "
        f"interrupted_signal={report['interrupted_signal']} "
        f"bytes={size} sha256={digest}",
        file=sys.stderr,
    )
    if report["interrupted_signal"] is not None:
        return 128 + int(report["interrupted_signal"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
