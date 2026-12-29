#!/usr/bin/env python3
"""Guarded comparison harness for perf/phase5/gpu_pcg/.

Runs independent sequential CPU f64 reference PCG and hybrid Vulkan FP64 PKx +
CPU Jacobi/reductions/updates PCG in separate guarded processes so timings and
peak RSS memory are strictly separated.

Every heavy launch acquires /tmp/catory-heavy.lock once (no nested lock), runs
strict host + cgroup v2 ancestor memory preflight (swap excluded), and guards
the child with RLIMIT_AS, bounded wall timeout, and process-group cleanup via
perf/phase5/parallel/parallel_common.py (imported without modification).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent

for _path in (HERE, PHASE5 / "parallel", PHASE5 / "gpu"):
    _s = str(_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import gpu_pcg_preflight as preflight  # noqa: E402
import parallel_common as common  # noqa: E402
import reference_cpu  # noqa: E402
import vulkan_fp64  # noqa: E402
import vulkan_pcg  # noqa: E402

WORKER_SCRIPT = HERE / "vulkan_pcg.py"
DEFAULT_SHADER = HERE / "build" / "operator.spv"
REUSED_SHADER_SOURCE = PHASE5 / "gpu" / "shader" / "operator.comp"
REUSED_VULKAN_MODULE = PHASE5 / "gpu" / "vulkan_fp64.py"
REUSED_PREFLIGHT_MODULE = PHASE5 / "scale" / "scale_preflight.py"
REUSED_COMMON_MODULE = PHASE5 / "parallel" / "parallel_common.py"

SPIRV_MAGIC = b"\x03\x02\x23\x07"
SPIRV_VERSION_1_0 = 0x00010000


class HarnessError(RuntimeError):
    """Refused case, invalid shader, or failed guarded comparison."""


def _shader_provenance_path(path):
    """Return a stable, non-private path label for the shader provenance."""
    resolved = Path(path).resolve()
    if resolved == DEFAULT_SHADER.resolve():
        return "build/operator.spv"
    try:
        return resolved.relative_to(HERE.resolve()).as_posix()
    except ValueError:
        return f"<external>/{Path(path).name}"


def validate_spirv_file(shader_path):
    """Validate SPIR-V binary magic, alignment, size, and API 1.0 target."""
    path = Path(shader_path)
    if not path.is_file():
        raise HarnessError(f"missing compiled SPIR-V shader: {path}")
    data = path.read_bytes()
    if len(data) < 20 or len(data) % 4 != 0:
        raise HarnessError(f"invalid SPIR-V size ({len(data)} bytes): {path}")
    if data[:4] != SPIRV_MAGIC:
        raise HarnessError(f"invalid SPIR-V magic header in {path}")
    version = struct.unpack("<I", data[4:8])[0]
    if version != SPIRV_VERSION_1_0:
        major = version >> 16
        minor = (version >> 8) & 0xFF
        raise HarnessError(
            f"SPIR-V version {major}.{minor} in {path} does not match Vulkan "
            "API instance 1.0 target (expected SPIR-V 1.0; rebuild with "
            "`make -C perf/phase5/gpu_pcg shader`)"
        )
    return {
        "path": _shader_provenance_path(path),
        "bytes": len(data),
        "sha256": common.sha256_file(path),
        "spirv_version": "1.0",
    }


def check_local_gpu_available():
    """Verify the required local RX 6900 XT RADV GPU before any heavy launch."""
    try:
        info = vulkan_fp64.device_info_public()
    except (vulkan_fp64.GPUUnavailable, vulkan_fp64.VulkanError, OSError) as error:
        raise HarnessError(f"local Vulkan GPU unavailable: {error}") from error
    return info["selected"]


def _write_json_exclusive(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def _load_vector(path, expected_dofs):
    values = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            s = line.strip()
            if not s:
                continue
            values.append(float(s))
    if len(values) != expected_dofs:
        raise HarnessError(
            f"vector file {path} has {len(values)} values, expected {expected_dofs}"
        )
    return values


def _run_guarded_worker(
    mode,
    ny,
    *,
    shader_path,
    max_iterations,
    work_dir,
    lock_path=preflight.LOCK_PATH,
    timeout_override=None,
    address_limit_override=None,
):
    """Acquire HeavyLock once, run strict preflight, execute guarded worker."""
    preflight.assert_no_nested_lock()
    c = preflight.check_case_allowed(ny)
    is_gpu = (mode == "hybrid-gpu")
    timeout = float(timeout_override) if timeout_override is not None else preflight.case_timeout(ny)
    addr_limit = (
        int(address_limit_override)
        if address_limit_override is not None
        else preflight.hard_address_limit(ny, gpu=is_gpu)
    )

    out_json = Path(work_dir) / f"{mode}-ny{ny}.json"
    out_vec = Path(work_dir) / f"{mode}-ny{ny}.vec"
    cmd = [
        sys.executable,
        "-I",
        str(WORKER_SCRIPT),
        "--mode",
        mode,
        "--ny",
        str(ny),
        "--max-iterations",
        str(max_iterations),
        "--out",
        str(out_json),
        "--vector-out",
        str(out_vec),
    ]
    if is_gpu:
        cmd.extend(["--shader", str(shader_path)])

    extra_env = {preflight.LOCK_ENV_MARKER: "1"}
    with preflight.HeavyLock(lock_path):
        mem_check = preflight.preflight_memory(ny)
        cost = common.execute_guarded(
            cmd,
            work_dir,
            f"{mode}-ny{ny}",
            extra_env=extra_env,
            timeout=timeout,
            address_limit_bytes=addr_limit,
            check=True,
        )

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    vector = _load_vector(out_vec, c["dofs"])
    return {
        "result": payload,
        "vector": vector,
        "process_cost": {
            "wall_s": cost["wall_s"],
            "user_s": cost["user_s"],
            "system_s": cost["system_s"],
            "cpu_s": cost["cpu_s"],
            "peak_rss_kib": cost["peak_rss_kib"],
            "peak_rss_MiB": cost["peak_rss_MiB"],
            "guarded_monotonic_s": cost["guarded_monotonic_s"],
            "address_space_limit_bytes": cost["address_space_limit_bytes"],
            "timeout_s": cost["timeout_s"],
        },
        "preflight": mem_check,
    }


def run_comparison(
    nys,
    *,
    shader_path=DEFAULT_SHADER,
    simulated=False,
    max_iterations=reference_cpu.DEFAULT_MAX_ITERATIONS,
    lock_path=preflight.LOCK_PATH,
    out_path=None,
):
    """Compare CPU f64 reference vs hybrid PCG; fail fast, keep partial results."""
    if not nys:
        raise HarnessError("at least one ny in (8, 16) is required")
    for ny in nys:
        preflight.check_case_allowed(ny)
    if out_path is not None and Path(out_path).exists():
        raise HarnessError(f"refusing to overwrite existing output: {out_path}")

    shader_info = validate_spirv_file(shader_path) if not simulated else (
        validate_spirv_file(shader_path) if Path(shader_path).is_file() else None
    )
    gpu_precheck = None if simulated else check_local_gpu_available()

    def _base_report(cases, *, all_passed, stopped_early, error=None):
        return {
            "schema": "catory-phase5-gpu-pcg-v1",
            "architecture": vulkan_pcg.HYBRID_ARCHITECTURE,
            "hybrid_split": vulkan_pcg.HYBRID_SPLIT,
            "simulated_only": bool(simulated),
            "allowed_nys": list(preflight.ALLOWED_NYS),
            "host_platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
            "local_gpu_precheck": gpu_precheck,
            "provenance": {
                "shader": shader_info,
                "reused_operator_comp_sha256": common.sha256_file(REUSED_SHADER_SOURCE),
                "reused_vulkan_fp64_sha256": common.sha256_file(REUSED_VULKAN_MODULE),
                "reused_scale_preflight_sha256": common.sha256_file(REUSED_PREFLIGHT_MODULE),
                "reused_parallel_common_sha256": common.sha256_file(REUSED_COMMON_MODULE),
            },
            "cases": list(cases),
            "all_passed": all_passed,
            "stopped_early": stopped_early,
            "error": error,
        }

    candidate_mode = "hybrid-simulated" if simulated else "hybrid-gpu"
    cases = []
    try:
        with tempfile.TemporaryDirectory(prefix="catory-gpu-pcg-") as tmp:
            for ny in nys:
                ref_run = _run_guarded_worker(
                    "cpu-ref",
                    ny,
                    shader_path=shader_path,
                    max_iterations=max_iterations,
                    work_dir=tmp,
                    lock_path=lock_path,
                )
                cand_run = _run_guarded_worker(
                    candidate_mode,
                    ny,
                    shader_path=shader_path,
                    max_iterations=max_iterations,
                    work_dir=tmp,
                    lock_path=lock_path,
                )
                comparison = reference_cpu.compare_solutions(
                    ref_run["vector"],
                    cand_run["vector"],
                    ref_run["result"]["verification"],
                    cand_run["result"]["verification"],
                )
                case = {
                    "ny": ny,
                    "counts": ref_run["result"]["counts"],
                    "cpu_reference": {
                        "result": ref_run["result"],
                        "process_cost": ref_run["process_cost"],
                        "preflight": ref_run["preflight"],
                    },
                    "hybrid_candidate": {
                        "result": cand_run["result"],
                        "process_cost": cand_run["process_cost"],
                        "preflight": cand_run["preflight"],
                    },
                    "comparison": comparison,
                }
                cases.append(case)
                if not comparison["passed"]:
                    raise HarnessError(
                        f"comparison failed at ny={ny}: {comparison['failures']}"
                    )
    except BaseException as error:
        if out_path is not None:
            partial = _base_report(
                cases,
                all_passed=False,
                stopped_early=True,
                error=f"{type(error).__name__}: {error}",
            )
            _write_json_exclusive(out_path, partial)
        raise

    report = _base_report(cases, all_passed=True, stopped_early=False)
    if out_path is not None:
        _write_json_exclusive(out_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--shader", type=Path, default=DEFAULT_SHADER)
    parser.add_argument(
        "--simulated",
        action="store_true",
        help="Run light CPU-simulated operator instead of Vulkan GPU (testing only)",
    )
    parser.add_argument(
        "--dry-preflight",
        action="store_true",
        help="Run strict host/cgroup memory preflight and shader check without solving",
    )
    parser.add_argument(
        "--max-iterations", type=int, default=reference_cpu.DEFAULT_MAX_ITERATIONS
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        if args.out is not None and args.out.exists():
            raise HarnessError(f"refusing to overwrite existing output: {args.out}")

        if args.dry_preflight:
            report = {
                "schema": "catory-phase5-gpu-pcg-preflight-v1",
                "shader": validate_spirv_file(args.shader)
                if args.shader.is_file()
                else None,
                "preflight": {
                    str(ny): preflight.preflight_memory(ny) for ny in args.ny
                },
            }
            if args.out is not None:
                _write_json_exclusive(args.out, report)
            else:
                print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
            return 0

        report = run_comparison(
            args.ny,
            shader_path=args.shader,
            simulated=args.simulated,
            max_iterations=args.max_iterations,
            out_path=args.out,
        )
        if args.out is None:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0 if report["all_passed"] else 1
    except (
        HarnessError,
        preflight.PreflightError,
        common.HarnessError,
        reference_cpu.SolveError,
        OSError,
        ValueError,
    ) as error:
        print(f"p5gpu-pcg-bench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
