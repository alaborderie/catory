#!/usr/bin/env python3
"""Strict host + cgroup-v2 ancestor memory preflight for the parallel p5 path.

Reuses the verified scale preflight parsers/lock (read-only) and adds the
reduction workspace and per-thread stack reserve to the estimate.  Swap is
recorded but never counted.  No calculation above ny=512 (dofs=1051650) is
allowed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference" / "scale"
sys.path.insert(0, str(REFERENCE))
import scale_preflight as base  # noqa: E402

REFERENCE_COMMIT = "2c2c4fea9c17b8509d685f6e3676f296d11fb8a2"
REFERENCE_PREFLIGHT_SHA256 = "41d2024389f5bdfd1e31663a9aa1a93331da7b8c572a59ba9fccf5f605b79770"

PreflightError = base.PreflightError
HeavyLock = base.HeavyLock
LOCK_PATH = base.LOCK_PATH
counts = base.counts

VECTOR_COUNT = 5
BASE_BYTES = 32 * 1024 * 1024
REDUCTION_BLOCK = 4096
THREAD_STACK_BYTES = 8 * 1024 * 1024
SAFETY_FACTOR = 2
RESERVE_BYTES = 1024 * 1024 * 1024
BUILD_ESTIMATE_BYTES = 64 * 1024 * 1024
COMPUTE_MAX_NY = 512
COMPUTE_MAX_DOFS = 1_051_650
TIMEOUT_REFERENCE_NY = 256
TIMEOUT_REFERENCE_DOFS = 263_682
TIMEOUT_REFERENCE_SOLVE_S = 19.222150845
TIMEOUT_SAFETY_FACTOR = 8.0
TIMEOUT_BASE_S = 120.0
TIMEOUT_MAX_S = 12.0 * 3600.0


def check_compute_allowed(ny):
    c = counts(ny)
    if ny > COMPUTE_MAX_NY or c["dofs"] > COMPUTE_MAX_DOFS:
        raise PreflightError(
            f"refused ny={ny} ({c['dofs']} dofs): this parallel wave computes "
            f"only ny<={COMPUTE_MAX_NY} and dofs<={COMPUTE_MAX_DOFS}; no "
            f"calculation above ny={COMPUTE_MAX_NY} is allowed"
        )
    return c


def case_timeout(ny):
    """Bounded wall deadline scaling with projected work (ny * dofs)."""
    c = counts(ny)
    projected = (
        TIMEOUT_REFERENCE_SOLVE_S
        * (ny / TIMEOUT_REFERENCE_NY)
        * (c["dofs"] / TIMEOUT_REFERENCE_DOFS)
    )
    return round(
        min(TIMEOUT_MAX_S,
            max(TIMEOUT_BASE_S,
                TIMEOUT_BASE_S + TIMEOUT_SAFETY_FACTOR * projected)),
        3,
    )

PARSE_MEMINFO = base.parse_meminfo
PARSE_PROC_CGROUP = base.parse_proc_cgroup
READ_CGROUP_MEMORY = base.read_cgroup_memory


def validate_threads(threads):
    if isinstance(threads, bool) or not isinstance(threads, int):
        raise PreflightError("threads must be an integer")
    if threads < 1 or threads > 4096:
        raise PreflightError("threads must be in [1, 4096]")
    return threads


def allocation_budget(ny, threads=1):
    validate_threads(threads)
    c = counts(ny)
    vector_bytes = VECTOR_COUNT * 8 * c["dofs"]
    blocks = (c["dofs"] + REDUCTION_BLOCK - 1) // REDUCTION_BLOCK
    workspace_bytes = blocks * 8
    stack_bytes = threads * THREAD_STACK_BYTES
    estimate = BASE_BYTES + vector_bytes + workspace_bytes + stack_bytes
    required = int(math.ceil(estimate * SAFETY_FACTOR)) + RESERVE_BYTES
    return {
        **c,
        "threads": threads,
        "vectors": VECTOR_COUNT,
        "vector_bytes": vector_bytes,
        "reduction_block": REDUCTION_BLOCK,
        "reduction_blocks": blocks,
        "workspace_bytes": workspace_bytes,
        "thread_stack_bytes_each": THREAD_STACK_BYTES,
        "thread_stack_bytes": stack_bytes,
        "base_bytes": BASE_BYTES,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "estimated_peak_bytes": estimate,
        "required_bytes": required,
        "required_MiB": required / (1024 ** 2),
    }


def preflight_memory(ny, threads=1, *, allocated=True, meminfo_text=None,
                     proc_cgroup_text=None, cgroup_root=Path("/sys/fs/cgroup")):
    validate_threads(threads)
    if allocated:
        check_compute_allowed(ny)
    else:
        counts(ny)
    try:
        if meminfo_text is None:
            meminfo_text = Path("/proc/meminfo").read_text()
    except OSError as error:
        raise PreflightError("cannot read /proc/meminfo") from error
    host_total, host_available = PARSE_MEMINFO(meminfo_text)
    try:
        if proc_cgroup_text is None:
            proc_cgroup_text = Path("/proc/self/cgroup").read_text()
    except OSError as error:
        raise PreflightError("cannot read /proc/self/cgroup") from error
    cgroup_path = PARSE_PROC_CGROUP(proc_cgroup_text)
    cgroup = READ_CGROUP_MEMORY(cgroup_root, cgroup_path)
    values = [host_available]
    if cgroup["effective_headroom_bytes"] is not None:
        values.append(cgroup["effective_headroom_bytes"])
    available = min(values)
    budget = allocation_budget(ny, threads)
    if not allocated:
        budget = {
            **budget,
            "vector_bytes": 0,
            "workspace_bytes": 0,
            "estimated_peak_bytes": BASE_BYTES + budget["thread_stack_bytes"],
            "required_bytes": int(math.ceil(
                (BASE_BYTES + budget["thread_stack_bytes"]) * SAFETY_FACTOR
            )) + RESERVE_BYTES,
        }
        budget["required_MiB"] = budget["required_bytes"] / (1024 ** 2)
    if available < budget["required_bytes"]:
        raise PreflightError(
            "memory preflight refused: required "
            f"{budget['required_bytes']} bytes (estimate "
            f"{budget['estimated_peak_bytes']} x {SAFETY_FACTOR} "
            f"+ {RESERVE_BYTES} reserve), available {available} bytes"
        )
    return {
        "host": {
            "memtotal_bytes": host_total,
            "memavailable_bytes": host_available,
        },
        "cgroup": cgroup,
        "effective_available_bytes": available,
        "swap_excluded": True,
        "allocated": allocated,
        "threads": threads,
        "budget": budget,
        "estimated_peak_bytes": budget["estimated_peak_bytes"],
        "allocated_vector_bytes": budget["vector_bytes"],
        "workspace_bytes": budget["workspace_bytes"],
        "thread_stack_bytes": budget["thread_stack_bytes"],
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "required_bytes": budget["required_bytes"],
        "margin_bytes": available - budget["required_bytes"],
        "margin_ok": True,
        "estimate_basis": (
            "5 length-dof f64 vectors + fixed-block reduction workspace + "
            "8 MiB per-thread stack reserve + runtime base; swap excluded"
        ),
        "lock": {
            "path": str(LOCK_PATH),
            "held": "caller must hold exclusive flock for the load/build",
        },
    }


def preflight_build(meminfo_text=None, proc_cgroup_text=None,
                    cgroup_root=Path("/sys/fs/cgroup")):
    try:
        raw = base.preflight_build(
            meminfo_text=meminfo_text,
            proc_cgroup_text=proc_cgroup_text,
            cgroup_root=cgroup_root,
        )
    except PreflightError:
        raise
    return {
        **raw,
        "estimate_basis": "build path: compiler/runtime base 64 MiB x 2 + 1 GiB reserve",
    }


HARD_ADDRESS_MIN_BYTES = 256 * 1024 * 1024


def hard_address_limit(ny, threads=1, *, allocated=True):
    validate_threads(threads)
    budget = allocation_budget(ny, threads)
    vector_bytes = budget["vector_bytes"] if allocated else 0
    workspace_bytes = budget["workspace_bytes"] if allocated else 0
    stacks = (threads + 1) * THREAD_STACK_BYTES
    return max(
        HARD_ADDRESS_MIN_BYTES,
        4 * (vector_bytes + workspace_bytes) + HARD_ADDRESS_MIN_BYTES + stacks,
    )
