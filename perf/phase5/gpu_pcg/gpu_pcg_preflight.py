#!/usr/bin/env python3
"""Strict host/cgroup v2 memory preflight, GPU limits check, and case caps.

Reuses perf/phase5/scale/scale_preflight.py and perf/phase5/gpu/vulkan_fp64.py
by import without modifying them.  Only small prototype cases ny in (8, 16) are
allowed in this phase.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent

for _path in (PHASE5 / "scale", PHASE5 / "gpu"):
    _s = str(_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import scale_preflight as _scale_preflight  # noqa: E402
import vulkan_fp64  # noqa: E402

LOCK_PATH = _scale_preflight.LOCK_PATH
HeavyLock = _scale_preflight.HeavyLock
PreflightError = _scale_preflight.PreflightError
parse_meminfo = _scale_preflight.parse_meminfo
parse_proc_cgroup = _scale_preflight.parse_proc_cgroup
read_cgroup_memory = _scale_preflight.read_cgroup_memory
counts = _scale_preflight.counts

LENGTH = _scale_preflight.LENGTH
HEIGHT = _scale_preflight.HEIGHT
THICKNESS = _scale_preflight.THICKNESS
YOUNG = _scale_preflight.YOUNG
POISSON = _scale_preflight.POISSON
SIGMA_MAX = _scale_preflight.SIGMA_MAX
CURVATURE = _scale_preflight.CURVATURE
MOMENT = _scale_preflight.MOMENT
EXACT_ENERGY = _scale_preflight.EXACT_ENERGY

VENDOR_AMD = vulkan_fp64.VENDOR_AMD
DEVICE_RX6900XT = vulkan_fp64.DEVICE_RX6900XT
WORKGROUP_SIZE = vulkan_fp64.WORKGROUP_SIZE
GPUUnavailable = vulkan_fp64.GPUUnavailable
VulkanError = vulkan_fp64.VulkanError

ALLOWED_NYS = (8, 16)
HOST_VECTOR_COUNT = 5  # x, r, p, ap, inv_diag
GPU_BUFFER_COUNT = 2   # storage buffers x, y
HOST_BASE_BYTES = 64 * 1024 * 1024
SAFETY_FACTOR = 2
RESERVE_BYTES = 1024 * 1024 * 1024
BUILD_ESTIMATE_BYTES = 64 * 1024 * 1024

# RLIMIT_AS bounds: CPU reference needs only Python + tiny vectors; Vulkan ICD
# (Mesa RADV) maps virtual address space for GPU heaps/queues, so GPU worker
# gets a larger but still strictly bounded virtual address limit.
CPU_REF_ADDRESS_LIMIT_BYTES = 512 * 1024 * 1024
GPU_WORKER_ADDRESS_LIMIT_BYTES = 4 * 1024 * 1024 * 1024
BUILD_ADDRESS_LIMIT_BYTES = 1024 * 1024 * 1024

LOCK_ENV_MARKER = "CATORY_GPU_PCG_LOCK_HELD"


def check_case_allowed(ny):
    """Allow only the small prototype cases ny in (8, 16)."""
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise PreflightError("ny must be an integer")
    if ny not in ALLOWED_NYS:
        raise PreflightError(
            f"refused ny={ny}: gpu_pcg prototype allows only ny in {ALLOWED_NYS}"
        )
    return counts(ny)


def estimate_for_case(ny):
    """Estimate host + GPU-mapped memory for hybrid PCG at ny."""
    c = check_case_allowed(ny)
    host_vector_bytes = HOST_VECTOR_COUNT * 8 * c["dofs"]
    gpu_buffer_bytes = GPU_BUFFER_COUNT * 8 * c["dofs"]
    estimate = HOST_BASE_BYTES + host_vector_bytes + gpu_buffer_bytes
    required = int(math.ceil(estimate * SAFETY_FACTOR)) + RESERVE_BYTES
    basis = (
        f"{HOST_VECTOR_COUNT} host f64 vectors ({host_vector_bytes} B) + "
        f"{GPU_BUFFER_COUNT} GPU f64 storage buffers ({gpu_buffer_bytes} B) + "
        f"{HOST_BASE_BYTES} B Python/Vulkan runtime base"
    )
    return estimate, required, basis, host_vector_bytes, gpu_buffer_bytes


def preflight_memory(ny, *, meminfo_text=None, proc_cgroup_text=None,
                     cgroup_root=Path("/sys/fs/cgroup")):
    """Strict host MemAvailable + all-ancestor cgroup v2 headroom (swap excluded)."""
    c = check_case_allowed(ny)
    try:
        if meminfo_text is None:
            meminfo_text = Path("/proc/meminfo").read_text()
    except OSError as error:
        raise PreflightError("cannot read /proc/meminfo") from error
    host_total, host_available = parse_meminfo(meminfo_text)
    try:
        if proc_cgroup_text is None:
            proc_cgroup_text = Path("/proc/self/cgroup").read_text()
    except OSError as error:
        raise PreflightError("cannot read /proc/self/cgroup") from error
    cgroup_path = parse_proc_cgroup(proc_cgroup_text)
    cgroup = read_cgroup_memory(cgroup_root, cgroup_path)
    available_values = [host_available]
    if cgroup["effective_headroom_bytes"] is not None:
        available_values.append(cgroup["effective_headroom_bytes"])
    effective = min(available_values)
    estimate, required, basis, host_vec_b, gpu_buf_b = estimate_for_case(ny)
    if effective < required:
        raise PreflightError(
            "memory preflight refused: required "
            f"{required} bytes (estimate {estimate} x {SAFETY_FACTOR} "
            f"+ {RESERVE_BYTES} reserve), available {effective} bytes"
        )
    return {
        "ny": ny,
        "counts": c,
        "host": {
            "memtotal_bytes": host_total,
            "memavailable_bytes": host_available,
        },
        "cgroup": cgroup,
        "effective_available_bytes": effective,
        "swap_excluded": True,
        "estimated_peak_bytes": estimate,
        "host_vector_bytes": host_vec_b,
        "gpu_buffer_bytes": gpu_buf_b,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "required_bytes": required,
        "margin_bytes": effective - required,
        "margin_ok": True,
        "estimate_basis": basis,
        "lock": {
            "path": str(LOCK_PATH),
            "priority_note": "shared lock with h8 priority; caller holds flock without nesting",
        },
    }


def preflight_build(*, meminfo_text=None, proc_cgroup_text=None,
                    cgroup_root=Path("/sys/fs/cgroup")):
    """Strict host + cgroup v2 memory preflight for shader compilation."""
    return _scale_preflight.preflight_build(
        meminfo_text=meminfo_text,
        proc_cgroup_text=proc_cgroup_text,
        cgroup_root=cgroup_root,
    )


def validate_gpu_device(devices):
    """Require AMD RX 6900 XT RADV with shaderFloat64; refuse llvmpipe/others."""
    if not isinstance(devices, (list, tuple)) or not devices:
        raise GPUUnavailable("no Vulkan physical devices enumerated")
    return vulkan_fp64.choose_device(list(devices))


def validate_gpu_limits(limits, ny, *, heap_size_bytes=None):
    """Validate Vulkan device limits required for the FP64 PKx compute shader."""
    c = check_case_allowed(ny)
    dofs = c["dofs"]
    nodes = c["nodes"]
    bytes_each = dofs * 8
    workgroups = (nodes + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE

    if not isinstance(limits, dict):
        raise VulkanError("GPU limits record must be a dict")

    def _get_int(key):
        if key not in limits or isinstance(limits[key], bool) or not isinstance(limits[key], int):
            raise VulkanError(f"missing or invalid GPU limit: {key}")
        return limits[key]

    def _get_vec0(key):
        val = limits.get(key)
        if not isinstance(val, (list, tuple)) or not val:
            raise VulkanError(f"missing or invalid GPU limit vector: {key}")
        v0 = val[0]
        if isinstance(v0, bool) or not isinstance(v0, int):
            raise VulkanError(f"invalid GPU limit {key}[0]")
        return v0

    checks = [
        ("maxStorageBufferRange", _get_int("maxStorageBufferRange") >= bytes_each),
        ("maxComputeSharedMemorySize", _get_int("maxComputeSharedMemorySize") >= 576),
        ("maxComputeWorkGroupInvocations",
         _get_int("maxComputeWorkGroupInvocations") >= WORKGROUP_SIZE),
        ("maxComputeWorkGroupSize[0]", _get_vec0("maxComputeWorkGroupSize") >= WORKGROUP_SIZE),
        ("maxComputeWorkGroupCount[0]", _get_vec0("maxComputeWorkGroupCount") >= workgroups),
        ("maxPushConstantsSize", _get_int("maxPushConstantsSize") >= 16),
        ("maxPerStageDescriptorStorageBuffers",
         _get_int("maxPerStageDescriptorStorageBuffers") >= 2),
        ("maxDescriptorSetStorageBuffers",
         _get_int("maxDescriptorSetStorageBuffers") >= 2),
        # maxMemoryAllocationCount is already enforced by the shared backend
        # perf/phase5/gpu/vulkan_fp64.py (VulkanOperator.initialize) and is not
        # part of its exported limits dict; do not duplicate that check here.
    ]
    if heap_size_bytes is not None:
        if isinstance(heap_size_bytes, bool) or not isinstance(heap_size_bytes, int):
            raise VulkanError("invalid GPU heap_size_bytes")
        checks.append(("heap_size_bytes", heap_size_bytes >= GPU_BUFFER_COUNT * bytes_each))

    failed = [name for name, ok in checks if not ok]
    if failed:
        raise VulkanError(
            f"GPU device limits insufficient for ny={ny} ({dofs} dofs): "
            + ", ".join(failed)
        )
    return {
        "ny": ny,
        "dofs": dofs,
        "buffer_bytes_each": bytes_each,
        "buffer_bytes_total": GPU_BUFFER_COUNT * bytes_each,
        "workgroups": workgroups,
        "checks": {name: ok for name, ok in checks},
        "all_ok": True,
    }


def hard_address_limit(ny, *, gpu=False):
    """Bounded RLIMIT_AS for a child process."""
    check_case_allowed(ny)
    return GPU_WORKER_ADDRESS_LIMIT_BYTES if gpu else CPU_REF_ADDRESS_LIMIT_BYTES


def case_timeout(ny):
    """Bounded wall timeout in seconds for ny in (8, 16)."""
    check_case_allowed(ny)
    return 120.0 if ny == 8 else 300.0


def assert_no_nested_lock():
    """Guard against accidental double-locking of /tmp/catory-heavy.lock."""
    if os.environ.get(LOCK_ENV_MARKER) == "1":
        raise PreflightError(
            f"refusing nested flock on {LOCK_PATH}: {LOCK_ENV_MARKER}=1 is already set"
        )
