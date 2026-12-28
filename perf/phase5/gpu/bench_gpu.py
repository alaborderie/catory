#!/usr/bin/env python3
"""Measure the Blood CSR reference and the Vulkan compute FP64 T3 operator.

Three complete rounds in the order reference CPU (1 Blood thread) then GPU.
Each process performs 100 identical applications of y = P K x at ny=128; heavy
processes run under the exclusive flock /tmp/catory-heavy.lock with a strict
host/ancestor-cgroup memory preflight and an explicit GPU probe.  Standard
library only; no 10M case and no extrapolation.

    flock /tmp/catory-heavy.lock make -C perf/phase5/gpu all
    python3 -I perf/phase5/gpu/bench_gpu.py --out perf/phase5/gpu/results/ny128-replay.json
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(PHASE5))
import bench  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

LOCK_PATH = Path("/tmp/catory-heavy.lock")
DEFAULT_NY = 128
DEFAULT_APPS = 100
DEFAULT_REPEATS = 3
MODES = ("reference", "gpu")
MILESTONE_MAX_NY = 128
MILESTONE_MAX_DOFS = 70000
MAX_APPS = 1000000
VECTOR_BYTES_PER_DOF = 64
VECTOR_BYTES_SLACK = 64
OUTPUT_BYTES_PER_DOF = 128
OUTPUT_BYTES_SLACK = 4096

REFERENCE_OPERATOR_COMMIT = "83f2c2516e2fbc4fa518d00dbae443a80ac4ba81"
REFERENCE_SOURCE_SHA256 = (
    "6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9"
)
REFERENCE_BINARY_SHA256 = (
    "6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de"
)
VENDOR_AMD = 0x1002
DEVICE_RX6900XT = 0x73BF
THRESHOLD = 1e-12

TIMING_RE = re.compile(
    r"^timing mode=reference ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) apps=([0-9]+) read_ns=([0-9]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) apply_ns=([0-9]+) write_ns=([0-9]+) "
    r"total_ns=([0-9]+) checksum=([-+0-9.eE]+)$"
)
REFERENCE_FIELDS = (
    "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib",
    "peak_rss_MiB", "read_ns", "setup_ns", "assembly_ns", "apply_ns",
    "write_ns", "total_ns", "apply_us_per_app", "checksum",
)
GPU_FIELDS = (
    "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib",
    "peak_rss_MiB", "read_ns", "init_ns", "upload_ns", "record_ns",
    "submit_wall_ns", "gpu_timestamp_ns", "readback_ns", "write_ns",
    "end_to_end_with_transfers_ns", "total_ns", "gpu_kernel_us_per_app",
    "submit_wall_us_per_app", "end_to_end_with_transfers_us_per_app",
    "checksum",
)


class GpuHarnessError(RuntimeError):
    """Invalid case, refused GPU, or untrustworthy evidence."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bounded(path, limit=65536):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def generate_vector(dofs, seed=0x6A09E667F3BCC909):
    if isinstance(dofs, bool) or not isinstance(dofs, int) or dofs < 1:
        raise GpuHarnessError("dofs must be a positive integer")
    state = seed & ((1 << 64) - 1)
    values = []
    mask = (1 << 64) - 1
    for _ in range(dofs):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        values.append(((state >> 11) / float(1 << 53)) * 2.0 - 1.0)
    if not any(values):
        raise GpuHarnessError("generated vector is identically zero")
    return values


def check_case_allowed(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise GpuHarnessError("ny must be an integer")
    try:
        counts = bending.counts(ny)
    except ValueError as error:
        raise GpuHarnessError(str(error)) from error
    if ny > MILESTONE_MAX_NY or counts["dofs"] > MILESTONE_MAX_DOFS:
        raise GpuHarnessError(
            f"refused ny={ny} ({counts['dofs']} dofs): cap is "
            f"ny<={MILESTONE_MAX_NY} and dofs<={MILESTONE_MAX_DOFS}; "
            "no large campaign or 10M run is enabled"
        )
    if counts["nodes"] > bench.PARSER_MAX_NODES or counts["elements"] > bench.PARSER_MAX_ELEMENTS:
        raise GpuHarnessError(f"refused ny={ny}: parser ceiling exceeded")
    return counts


def canonical_sha256(values):
    if sys.byteorder != "little":
        raise GpuHarnessError("little-endian host required for canonical SHA")
    payload = array.array("d", values).tobytes()
    return hashlib.sha256(payload).hexdigest()


def load_vector(path, expected):
    limit = OUTPUT_BYTES_PER_DOF * expected + OUTPUT_BYTES_SLACK
    try:
        stat = Path(path).stat()
    except OSError as error:
        raise GpuHarnessError(f"cannot stat vector output: {error}") from error
    if not Path(path).is_file() or stat.st_size > limit:
        raise GpuHarnessError("vector output is not a bounded regular file")
    values = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = float(line)
            except ValueError as error:
                raise GpuHarnessError("malformed vector output value") from error
            if not math.isfinite(value):
                raise GpuHarnessError("non-finite vector output value")
            values.append(value)
            if len(values) > expected:
                raise GpuHarnessError("vector output has too many values")
    if len(values) != expected:
        raise GpuHarnessError(
            f"vector output has {len(values)} values, expected {expected}")
    return values


def vector_gap(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise GpuHarnessError("output vectors have different lengths")
    scale = max(max((abs(v) for v in reference), default=0.0), 1e-300)
    sum_sq = 0.0
    norm_sq = 0.0
    max_abs = 0.0
    for a, b in zip(reference, candidate):
        diff = b - a
        max_abs = max(max_abs, abs(diff))
        sum_sq += diff * diff
        norm_sq += a * a
    return {
        "relative_l2": math.sqrt(sum_sq / norm_sq) if norm_sq > 0 else None,
        "max_abs": max_abs,
        "max_over_scale": max_abs / scale,
    }


def parse_time_file(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise GpuHarnessError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise GpuHarnessError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss = int(fields[3])
    except ValueError as error:
        raise GpuHarnessError("malformed GNU time stats") from error
    if not all(math.isfinite(value) and value >= 0 for value in (wall, user, system)):
        raise GpuHarnessError("non-finite or negative GNU time")
    if rss < 0:
        raise GpuHarnessError("negative GNU time RSS")
    return {
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss,
        "peak_rss_MiB": round(rss / 1024, 1),
    }


def probe_gpu():
    script = HERE / "vulkan_fp64.py"
    command = [sys.executable, "-I", str(script), "--probe"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GpuHarnessError(f"GPU probe could not run: {error}") from error
    if done.returncode != 0:
        raise GpuHarnessError(
            f"GPU preflight refused: {done.stderr.strip()[:500]}")
    if len(done.stdout) > 65536 or len(done.stderr) > 4096:
        raise GpuHarnessError("GPU probe output exceeded bounded read")
    try:
        info = json.loads(done.stdout)
    except json.JSONDecodeError as error:
        raise GpuHarnessError("GPU probe did not return valid JSON") from error
    selected = info.get("selected")
    if not isinstance(selected, dict):
        raise GpuHarnessError("GPU probe lacks a selected device")
    name = str(selected.get("name", ""))
    if (
        selected.get("vendor_id") != VENDOR_AMD
        or selected.get("device_id") != DEVICE_RX6900XT
        or selected.get("shader_float64") is not True
        or "radv" not in name.lower()
        or "llvmpipe" in name.lower()
    ):
        raise GpuHarnessError(
            "GPU preflight refused: selected device is not the required "
            "AMD Radeon RX 6900 XT RADV FP64 (0x1002:0x73bf)")
    return info


def parse_reference_timing(stderr_text, ny, apps, counts):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1 or other:
        raise GpuHarnessError("unexpected reference stderr output")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise GpuHarnessError("malformed reference timing line")
    got_ny, got_nodes, got_elements, got_dofs, got_apps = (
        int(match.group(i)) for i in range(1, 6))
    if (got_ny, got_nodes, got_elements, got_dofs, got_apps) != (
        ny, counts["nodes"], counts["elements"], counts["dofs"], apps):
        raise GpuHarnessError("reference timing line does not match the request")
    checksum = float(match.group(12))
    if not math.isfinite(checksum):
        raise GpuHarnessError("reference checksum is not finite")
    result = {"checksum": checksum}
    names = ("read_ns", "setup_ns", "assembly_ns", "apply_ns", "write_ns", "total_ns")
    values = [int(match.group(i)) for i in range(6, 12)]
    for name, value in zip(names, values):
        if value < 0:
            raise GpuHarnessError(f"negative reference timing field {name}")
        result[name] = value
    phase_sum = sum(result[name] for name in names[:-1])
    if phase_sum > result["total_ns"]:
        raise GpuHarnessError("reference phase times exceed total_ns")
    return result


def execute_reference(binary, ny, apps, vector_path, folder):
    out = folder / "reference.out"
    err = folder / "reference.err"
    stats = folder / "reference.time"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env.update({"BLOOD_THREADS": "1", "CATORY_THREADS": "1"})
    load_before = os.getloadavg()[0]
    command = [
        "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats),
        str(binary), "reference", str(ny), str(apps), str(vector_path),
    ]
    try:
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            done = subprocess.run(command, stdout=stdout, stderr=stderr, env=env)
    except OSError as error:
        raise GpuHarnessError(f"cannot start reference or /usr/bin/time: {error}") from error
    if done.returncode != 0:
        message, _ = read_bounded(err, 2000)
        raise GpuHarnessError(f"reference exit {done.returncode}: {message.strip()}")
    stderr_text, truncated = read_bounded(err)
    if truncated:
        raise GpuHarnessError("reference stderr exceeded bounded limit")
    stats_text, truncated = read_bounded(stats, 4096)
    if truncated:
        raise GpuHarnessError("reference GNU time stats exceeded bounded limit")
    counts = bending.counts(ny)
    timing = parse_reference_timing(stderr_text, ny, apps, counts)
    cost = parse_time_file(stats_text)
    values = load_vector(out, counts["dofs"])
    raw_sha = canonical_sha256(values)
    expected_checksum = apps * (values[0] + values[-1])
    checksum_scale = max(abs(expected_checksum), abs(timing["checksum"]), 1.0)
    checksum_gap = abs(timing["checksum"] - expected_checksum) / checksum_scale
    if checksum_gap > 1e-12:
        raise GpuHarnessError("reference checksum does not match output")
    fixed = (2 * ((ny // 2) * (2 * ny + 1)),
             2 * ((ny // 2) * (2 * ny + 1)) + 1,
             2 * (ny * (2 * ny + 1)))
    for dof in fixed:
        if values[dof] != 0.0:
            raise GpuHarnessError(f"reference fixed dof {dof} is not zero")
    sample = {
        **cost,
        **timing,
        "apply_us_per_app": timing["apply_ns"] / apps / 1e3,
        "requested_threads": 1,
        "BLOOD_THREADS": "1",
        "CATORY_THREADS": "1",
        "load_1min": round(load_before, 1),
        "load_1min_after": round(os.getloadavg()[0], 1),
        "output_raw_sha256": raw_sha,
        "output_text_sha256": file_sha256(out),
        "checksum_relative_gap": checksum_gap,
    }
    return raw_sha, sample, values


def execute_gpu(ny, apps, vector_path, folder, shader):
    out = folder / "gpu.out"
    err = folder / "gpu.err"
    stats = folder / "gpu.time"
    script = HERE / "vulkan_fp64.py"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    load_before = os.getloadavg()[0]
    command = [
        "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats),
        sys.executable, "-I", str(script), "--shader", str(shader),
        "--ny", str(ny), "--apps", str(apps), "--input", str(vector_path),
        "--output", str(out),
    ]
    try:
        with open(err, "wb") as stderr:
            done = subprocess.run(command, stdout=subprocess.DEVNULL,
                                  stderr=stderr, env=env)
    except OSError as error:
        raise GpuHarnessError(f"cannot start GPU harness or /usr/bin/time: {error}") from error
    if done.returncode != 0:
        message, _ = read_bounded(err, 2000)
        raise GpuHarnessError(f"GPU exit {done.returncode}: {message.strip()}")
    stderr_text, truncated = read_bounded(err, 65536)
    if truncated:
        raise GpuHarnessError("GPU stderr exceeded bounded limit")
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing_lines = [line for line in lines if line.startswith("timing ")]
    if len(timing_lines) != 1 or len(lines) != 1:
        raise GpuHarnessError("unexpected GPU stderr output")
    try:
        report = json.loads(timing_lines[0][len("timing "):])
    except json.JSONDecodeError as error:
        raise GpuHarnessError("malformed GPU timing JSON") from error
    counts = bending.counts(ny)
    expected_simple = {
        "backend": "vulkan_compute_fp64",
        "ny": ny,
        "nx": 2 * ny,
        "nodes": counts["nodes"],
        "elements": counts["elements"],
        "dofs": counts["dofs"],
        "apps": apps,
    }
    for key, expected in expected_simple.items():
        if report.get(key) != expected:
            raise GpuHarnessError(f"GPU report field {key} does not match request")
    device = report.get("device", {})
    if (
        device.get("vendor_id") != VENDOR_AMD
        or device.get("device_id") != DEVICE_RX6900XT
        or device.get("shader_float64") is not True
        or "radv" not in str(device.get("name", "")).lower()
        or "llvmpipe" in str(device.get("name", "")).lower()
    ):
        raise GpuHarnessError("GPU execution used an unapproved device")
    limits = report.get("limits", {})
    checks = limits.get("required_checks", {})
    if not checks or not all(checks.values()):
        raise GpuHarnessError("GPU device limit check failed")
    memory = report.get("memory", {})
    dofs = counts["dofs"]
    if (
        memory.get("buffer_bytes_each") != dofs * 8
        or memory.get("buffer_bytes_total") != dofs * 16
        or memory.get("memory_type_host_visible") is not True
        or memory.get("memory_type_host_coherent") is not True
    ):
        raise GpuHarnessError("GPU buffer memory accounting mismatch")
    if report.get("result_values_read") != dofs:
        raise GpuHarnessError("GPU did not report reading all result values")
    expected_fixed = [
        2 * ((ny // 2) * (2 * ny + 1)),
        2 * ((ny // 2) * (2 * ny + 1)) + 1,
        2 * (ny * (2 * ny + 1)),
    ]
    if report.get("fixed_dofs") != expected_fixed:
        raise GpuHarnessError("GPU fixed DOF metadata mismatch")
    timing_fields = (
        "read_ns", "init_ns", "upload_ns", "record_ns", "submit_wall_ns",
        "readback_ns", "write_ns", "end_to_end_with_transfers_ns", "total_ns",
    )
    for name in timing_fields:
        value = report.get(name)
        if not isinstance(value, int) or value < 0:
            raise GpuHarnessError(f"GPU timing field {name} is invalid")
    timestamp = report.get("gpu_timestamp_ns")
    if timestamp is not None:
        if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise GpuHarnessError("GPU timestamp value is invalid")
    expected_e2e = (
        report["upload_ns"] + report["record_ns"] +
        report["submit_wall_ns"] + report["readback_ns"]
    )
    if report["end_to_end_with_transfers_ns"] != expected_e2e:
        raise GpuHarnessError("GPU end-to-end transfer accounting mismatch")
    values = load_vector(out, dofs)
    raw_sha = canonical_sha256(values)
    if raw_sha != report.get("output_raw_sha256"):
        raise GpuHarnessError(
            "GPU output values read by harness do not match raw GPU buffer SHA")
    if file_sha256(out) != report.get("output_file_sha256"):
        raise GpuHarnessError("GPU output text SHA mismatch")
    checksum = float(report.get("checksum"))
    if not math.isfinite(checksum):
        raise GpuHarnessError("GPU checksum is not finite")
    expected_checksum = apps * (values[0] + values[-1])
    checksum_scale = max(abs(expected_checksum), abs(checksum), 1.0)
    checksum_gap = abs(checksum - expected_checksum) / checksum_scale
    if checksum_gap > 1e-12:
        raise GpuHarnessError("GPU checksum does not match output")
    for dof in expected_fixed:
        if values[dof] != 0.0:
            raise GpuHarnessError(f"GPU fixed dof {dof} is not zero")
    stats_text, stats_truncated = read_bounded(stats, 4096)
    if stats_truncated:
        raise GpuHarnessError("GPU GNU time stats exceeded bounded limit")
    cost = parse_time_file(stats_text)
    offload = float(timestamp) if timestamp is not None else None
    sample = {
        **cost,
        "read_ns": report["read_ns"],
        "init_ns": report["init_ns"],
        "upload_ns": report["upload_ns"],
        "record_ns": report["record_ns"],
        "submit_wall_ns": report["submit_wall_ns"],
        "gpu_timestamp_ns": offload,
        "readback_ns": report["readback_ns"],
        "write_ns": report["write_ns"],
        "end_to_end_with_transfers_ns": report["end_to_end_with_transfers_ns"],
        "total_ns": report["total_ns"],
        "checksum": checksum,
        "gpu_kernel_us_per_app": (
            offload / apps / 1e3 if offload is not None else None),
        "submit_wall_us_per_app": report["submit_wall_ns"] / apps / 1e3,
        "end_to_end_with_transfers_us_per_app":
            report["end_to_end_with_transfers_ns"] / apps / 1e3,
        "load_1min": round(load_before, 1),
        "load_1min_after": round(os.getloadavg()[0], 1),
        "output_raw_sha256": raw_sha,
        "output_text_sha256": file_sha256(out),
        "checksum_relative_gap": checksum_gap,
        "workgroup_size": report["workgroup_size"],
        "workgroups": report["workgroups"],
        "device": device,
        "limits": limits,
        "memory": memory,
        "result_values_read": report["result_values_read"],
        "result_actually_read_in_process": True,
        "result_actually_read_by_harness": True,
    }
    return raw_sha, sample, values


def summarize_samples(samples, fields):
    summary = {}
    medians = {}
    for field in fields:
        values = [sample[field] for sample in samples]
        if any(value is None for value in values):
            summary[field] = {"median": None, "min": None, "max": None}
            medians[field] = None
            continue
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 0:
            median = (ordered[mid - 1] + ordered[mid]) / 2.0
        else:
            median = ordered[mid]
        summary[field] = {
            "median": median,
            "min": ordered[0],
            "max": ordered[-1],
        }
        medians[field] = median
    return summary, medians


def build_provenance(binary, shader_spv, script, *, campaign=None):
    environment = bending.environment(binary)
    environment.pop("solver_binary_sha256", None)
    reference_source = HERE / "src" / "main.blood"
    operator_source = PHASE5 / "operator" / "src" / "main.blood"
    source_sha = file_sha256(reference_source)
    operator_source_sha = file_sha256(operator_source)
    if source_sha != REFERENCE_SOURCE_SHA256 or operator_source_sha != REFERENCE_SOURCE_SHA256:
        raise GpuHarnessError(
            "Blood reference source diverges from the unchanged operator source "
            f"{REFERENCE_SOURCE_SHA256}")
    binary_sha = file_sha256(binary)
    if binary_sha != REFERENCE_BINARY_SHA256:
        raise GpuHarnessError(
            "clean Blood reference rebuild does not match the expected binary "
            f"{REFERENCE_BINARY_SHA256}")
    checks = bench.inspect_solver_provenance(
        environment["solver_sources_sha256"], repository=REPOSITORY,
        campaign=campaign)
    environment["reference_binary_sha256"] = binary_sha
    environment["reference_binary_name"] = binary.name
    environment["shader_spv_sha256"] = file_sha256(shader_spv)
    provenance = {
        "operator_pinned_commit": REFERENCE_OPERATOR_COMMIT,
        "reference_source_sha256": source_sha,
        "operator_source_sha256": operator_source_sha,
        "reference_source_matches_operator": source_sha == operator_source_sha,
        "reference_source_matches_expected": source_sha == REFERENCE_SOURCE_SHA256,
        "reference_binary_sha256": binary_sha,
        "reference_binary_matches_expected": binary_sha == REFERENCE_BINARY_SHA256,
        "shader_source_sha256": file_sha256(HERE / "shader" / "operator.comp"),
        "shader_spv_sha256": file_sha256(shader_spv),
        "vulkan_script_sha256": file_sha256(script),
        "gpu_harness_sha256": file_sha256(Path(__file__)),
        "phase5_bench_sha256": file_sha256(PHASE5 / "bench.py"),
        **checks,
        "pinned_base_commit": checks["campaign_commit"],
        "solver_sources_sha256": environment["solver_sources_sha256"],
        "lock": {
            "path": str(LOCK_PATH),
            "mode": "exclusive flock (LOCK_EX) per heavy process; build and "
                    "execution lock separately, never nested",
        },
    }
    return environment, provenance


def measure_case(*, ny=DEFAULT_NY, apps=DEFAULT_APPS, repeats=DEFAULT_REPEATS,
                 binary=None, shader=None, script=None, campaign=None):
    if isinstance(apps, bool) or not isinstance(apps, int) or apps < 1 or apps > MAX_APPS:
        raise GpuHarnessError(f"applications must be an integer in [1, {MAX_APPS}]")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise GpuHarnessError("repeats must be a positive integer")
    binary = Path(binary) if binary is not None else HERE / "build" / "reference"
    shader = Path(shader) if shader is not None else HERE / "build" / "operator.spv"
    script = Path(script) if script is not None else HERE / "vulkan_fp64.py"
    for path, desc in ((binary, "Blood reference binary"),
                       (shader, "compiled shader"), (script, "Vulkan script")):
        if not path.is_file():
            raise GpuHarnessError(f"{desc} is missing: {path}")
    if not os.access(binary, os.X_OK):
        raise GpuHarnessError(f"Blood reference binary is not executable: {binary}")
    counts = check_case_allowed(ny)
    dofs = counts["dofs"]
    initial_preflight = bench.preflight_memory(ny)
    with bench.heavy_lock():
        initial_gpu_probe = probe_gpu()
    environment, provenance = build_provenance(
        binary, shader, script, campaign=campaign)
    try:
        bench.validate_solver_provenance(provenance)
    except bench.HarnessError as error:
        raise GpuHarnessError(str(error)) from error

    vector = generate_vector(dofs)
    load_before = [round(value, 1) for value in os.getloadavg()]
    samples = {mode: [] for mode in MODES}
    digests = {mode: set() for mode in MODES}
    final_values = {}
    rechecks = 0
    gpu_probes_under_lock = 0
    min_available = initial_preflight["effective_available_bytes"]
    sequence = 0
    gpu_meta = None

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        vector_path = folder / "vector.txt"
        with open(vector_path, "w") as stream:
            for value in vector:
                stream.write(f"{value!r}\n")
        vector_sha256 = file_sha256(vector_path)
        for round_number in range(1, repeats + 1):
            for mode in MODES:
                sequence += 1
                with bench.heavy_lock():
                    check = bench.preflight_memory(ny)
                    rechecks += 1
                    min_available = min(
                        min_available, check["effective_available_bytes"])
                    if mode == "gpu":
                        probe_gpu()
                        gpu_probes_under_lock += 1
                        digest, sample, values = execute_gpu(
                            ny, apps, vector_path, folder, shader)
                    else:
                        digest, sample, values = execute_reference(
                            binary, ny, apps, vector_path, folder)
                sample["round"] = round_number
                sample["order"] = sequence
                sample["mode"] = mode
                samples[mode].append(sample)
                digests[mode].add(digest)
                final_values[mode] = values
                if mode == "gpu" and gpu_meta is None:
                    gpu_meta = {
                        "device": sample["device"],
                        "limits": sample["limits"],
                        "memory": sample["memory"],
                        "workgroup_size": sample["workgroup_size"],
                        "workgroups": sample["workgroups"],
                    }
                if mode == "gpu":
                    print(
                        f"ny={ny} apps={apps} round={round_number} mode=gpu "
                        f"wall={sample['wall_s']:.3f}s "
                        f"gpu_kernel={sample['gpu_timestamp_ns'] / 1e9:.4f}s "
                        f"e2e={sample['end_to_end_with_transfers_ns'] / 1e9:.4f}s "
                        f"rss={sample['peak_rss_MiB']:.1f}MiB",
                        file=sys.stderr, flush=True)
                else:
                    print(
                        f"ny={ny} apps={apps} round={round_number} mode=reference "
                        f"wall={sample['wall_s']:.3f}s "
                        f"apply={sample['apply_ns'] / 1e9:.4f}s "
                        f"rss={sample['peak_rss_MiB']:.1f}MiB",
                        file=sys.stderr, flush=True)

    failures = []
    summaries = {}
    medians_by_mode = {}
    for mode in MODES:
        if len(samples[mode]) != repeats:
            raise GpuHarnessError(f"{mode} lacks repetitions")
        fields = REFERENCE_FIELDS if mode == "reference" else GPU_FIELDS
        summary, medians = summarize_samples(samples[mode], fields)
        medians_by_mode[mode] = medians
        summaries[mode] = summary
        if len(digests[mode]) != 1:
            failures.append(f"{mode} output changed across repetitions")
    gap = vector_gap(final_values["reference"], final_values["gpu"])
    if gap["relative_l2"] is None or gap["relative_l2"] > THRESHOLD:
        failures.append(
            f"GPU differs from reference at ny={ny}: relative_l2={gap['relative_l2']!r}")
    if gap["max_over_scale"] > THRESHOLD:
        failures.append(
            f"GPU max gap differs from reference at ny={ny}: "
            f"max_over_scale={gap['max_over_scale']!r}")

    report = {
        "schema": "catory-phase5-gpu-v1",
        "case": {
            "name": "pure bending, plane stress, T3, structured rectangular mesh",
            "ny": ny,
            "nx": counts["nx"],
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": dofs,
            "free_dofs": dofs - 3,
            "supports": 3,
            "thickness_m": bending.THICKNESS,
            "young_Pa": bending.YOUNG,
            "poisson": bending.POISSON,
            "applications": apps,
            "rounds": repeats,
            "round_order": list(MODES),
            "threads_requested": 1,
            "BLOOD_THREADS": "1",
            "CATORY_THREADS": "1",
            "vector_generator": (
                "64-bit LCG seed 0x6A09E667F3BCC909, "
                "value=((state>>11)/2^53)*2-1"),
            "vector_sha256": vector_sha256,
            "milestone_cap": {
                "max_ny": MILESTONE_MAX_NY,
                "max_dofs": MILESTONE_MAX_DOFS,
                "max_apps": MAX_APPS,
            },
            "no_10m_extrapolation": True,
        },
        "provenance": provenance,
        "environment": environment,
        "preflight": {
            **initial_preflight,
            "rechecks": rechecks,
            "rechecks_under_lock": True,
            "min_effective_available_bytes": min_available,
            "lock_path": str(LOCK_PATH),
            "gpu_initial_probe": initial_gpu_probe,
            "gpu_probes_under_lock": gpu_probes_under_lock,
        },
        "load_average_before_after": [
            load_before, [round(value, 1) for value in os.getloadavg()],
        ],
        "operators": {
            "reference": {
                "role": "Blood CSR sequential T3 reference, fixed rows zeroed",
                "samples": samples["reference"],
                "summary": summaries["reference"],
                "output_raw_sha256": next(iter(digests["reference"])),
            },
            "gpu": {
                "role": "Vulkan compute FP64 per-node gather T3 P K x",
                "samples": samples["gpu"],
                "summary": summaries["gpu"],
                "output_raw_sha256": next(iter(digests["gpu"])),
                "metadata": gpu_meta,
            },
        },
        "ny128_output_gap_gpu_vs_reference": gap,
        "failures": failures,
        "passed": not failures,
    }
    return report


def format_table(report):
    lines = [
        f"ny={report['case']['ny']} dofs={report['case']['dofs']} "
        f"apps={report['case']['applications']} rounds={report['case']['rounds']}",
        "| mode | kernel/apply s | us/app | end-to-end s | wall s [min, max] | RSS MiB |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    ref = report["operators"]["reference"]["summary"]
    gpu = report["operators"]["gpu"]["summary"]
    ref_wall = ref["wall_s"]
    lines.append(
        f"| reference | {ref['apply_ns']['median'] / 1e9:.4f} "
        f"| {ref['apply_us_per_app']['median']:.1f} "
        f"| {ref_wall['median']:.3f} "
        f"| {ref_wall['median']:.3f} [{ref_wall['min']:.3f}, {ref_wall['max']:.3f}] "
        f"| {ref['peak_rss_MiB']['median']:.1f} |")
    gpu_wall = gpu["wall_s"]
    lines.append(
        f"| gpu | {gpu['gpu_timestamp_ns']['median'] / 1e9:.4f} "
        f"| {gpu['gpu_kernel_us_per_app']['median']:.1f} "
        f"| {gpu['end_to_end_with_transfers_ns']['median'] / 1e9:.4f} "
        f"| {gpu_wall['median']:.3f} [{gpu_wall['min']:.3f}, {gpu_wall['max']:.3f}] "
        f"| {gpu['peak_rss_MiB']['median']:.1f} |")
    gap = report["ny128_output_gap_gpu_vs_reference"]
    lines.append(
        f"gpu vs reference: rel_l2={gap['relative_l2']:.3e} "
        f"max_over_scale={gap['max_over_scale']:.3e}; "
        f"passed={report['passed']}")
    return "\n".join(lines)


def write_report(report, out):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out is not None:
        with open(out, "x") as stream:
            stream.write(text)
    print(format_table(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    parser.add_argument("--apps", type=int, default=DEFAULT_APPS)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--binary", type=Path, default=HERE / "build" / "reference")
    parser.add_argument("--shader", type=Path, default=HERE / "build" / "operator.spv")
    parser.add_argument("--script", type=Path, default=HERE / "vulkan_fp64.py")
    parser.add_argument("--campaign", choices=sorted(bench.SOLVER_VERSIONS),
                        help="explicit campaign identity; default detects it "
                             "from the exact solver source fingerprint")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} exists")
    try:
        report = measure_case(
            ny=args.ny, apps=args.apps, repeats=args.repeat,
            binary=args.binary, shader=args.shader, script=args.script,
            campaign=args.campaign)
    except bench.PreflightError as error:
        print(f"p5gpu: preflight refused: {error}", file=sys.stderr)
        return 2
    except GpuHarnessError as error:
        print(f"p5gpu: {error}", file=sys.stderr)
        return 2
    write_report(report, args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
