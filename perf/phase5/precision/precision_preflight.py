#!/usr/bin/env python3
"""Memory preflight specific to the isolated six-vector p5prec path.

No parser and no sparse matrix are involved: for a computed case the only
large allocations are the six length-dof f64 vectors (x_hi, x_lo, r, p, Kp
and the inverse Jacobi diagonal).  The host MemAvailable and every finite memory.high
or memory.max headroom on the full cgroup v2 ancestor chain (mount root
included) are checked; swap is recorded but never counted.
"""

from __future__ import annotations

import fcntl
import math
from pathlib import Path

LOCK_PATH = Path("/tmp/catory-heavy.lock")

LENGTH, HEIGHT, THICKNESS = 2.0, 1.0, 0.01
YOUNG, POISSON, SIGMA_MAX = 210e9, 0.3, 100e6
CURVATURE = SIGMA_MAX / (YOUNG * HEIGHT / 2.0)
MOMENT = THICKNESS * YOUNG * CURVATURE * HEIGHT ** 3 / 12.0
EXACT_ENERGY = MOMENT * CURVATURE * LENGTH / 2.0

VECTOR_COUNT = 6
BASE_BYTES = 32 * 1024 * 1024
SAFETY_FACTOR = 2
RESERVE_BYTES = 1024 * 1024 * 1024
BUILD_ESTIMATE_BYTES = 64 * 1024 * 1024
# Prepared ceiling for the six-vector prototype (including the separate
# ny=1024 prototype-only diagnostic against the archived scale witness).
COMPUTE_MAX_NY = 1024
COMPUTE_MAX_DOFS = 4_200_450
# The historical witness-replay comparison path remains capped at ny=768.
STANDARD_COMPARE_MAX_NY = 768
STANDARD_COMPARE_MAX_DOFS = 2_363_906


class PreflightError(RuntimeError):
    """Refused memory state, invalid case, or malformed host/cgroup data."""


class HeavyLock:
    """Exclusive blocking flock /tmp/catory-heavy.lock around a heavy process.

    Acquisition waits without a timeout or deadline; only the guarded child
    computation has a bounded wall deadline (case_timeout).
    """

    def __init__(self, path=LOCK_PATH):
        self.path = Path(path)
        self._stream = None

    def __enter__(self):
        self._stream = open(self.path, "a+b")
        fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        finally:
            self._stream.close()
            self._stream = None
        return False


def counts(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise PreflightError("ny must be an integer")
    if ny < 2 or ny % 2 != 0:
        raise PreflightError("ny must be an even integer >= 2")
    nx = 2 * ny
    nodes = (nx + 1) * (ny + 1)
    elements = 2 * nx * ny
    dofs = 2 * nodes
    free = dofs - 3
    degree_sum = nodes + 2 * nx * (ny + 1) + 2 * (nx + 1) * ny + 2 * nx * ny
    nnz = 4 * degree_sum
    return {
        "ny": ny, "nx": nx, "nodes": nodes, "elements": elements,
        "dofs": dofs, "free_dofs": free, "nnz": nnz,
    }


def check_compute_allowed(ny):
    c = counts(ny)
    if ny > COMPUTE_MAX_NY or c["dofs"] > COMPUTE_MAX_DOFS:
        raise PreflightError(
            f"refused ny={ny} ({c['dofs']} dofs): p5prec computes only "
            f"ny<={COMPUTE_MAX_NY} and dofs<={COMPUTE_MAX_DOFS}"
        )
    return c


def check_standard_compute_allowed(ny):
    """Keep the standard witness-replay comparison path capped at ny=768."""
    c = counts(ny)
    if ny > STANDARD_COMPARE_MAX_NY or c["dofs"] > STANDARD_COMPARE_MAX_DOFS:
        raise PreflightError(
            f"refused ny={ny} ({c['dofs']} dofs): standard comparison "
            f"computes only ny<={STANDARD_COMPARE_MAX_NY} and "
            f"dofs<={STANDARD_COMPARE_MAX_DOFS}; ny=1024 requires the "
            "explicit prototype-only diagnostic mode"
        )
    return c


def allocation_budget(ny):
    c = counts(ny)
    vector_bytes = VECTOR_COUNT * 8 * c["dofs"]
    estimate = BASE_BYTES + vector_bytes
    required = estimate * SAFETY_FACTOR + RESERVE_BYTES
    return {
        **c,
        "vectors": VECTOR_COUNT,
        "vector_bytes": vector_bytes,
        "vector_MiB": vector_bytes / (1024 ** 2),
        "base_bytes": BASE_BYTES,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "estimated_peak_bytes": estimate,
        "required_bytes": required,
        "required_MiB": required / (1024 ** 2),
    }


def estimate_for_case(ny, *, allocated=True):
    c = counts(ny)
    if allocated:
        vector_bytes = VECTOR_COUNT * 8 * c["dofs"]
        basis = (
            f"{VECTOR_COUNT} length-dof f64 vectors ({vector_bytes} bytes) "
            f"+ {BASE_BYTES} bytes runtime base; no parser or matrix"
        )
    else:
        vector_bytes = 0
        basis = (
            f"no solver vectors allocated (dry/build path); {BASE_BYTES} bytes base"
        )
    estimate = BASE_BYTES + vector_bytes
    required = int(math.ceil(estimate * SAFETY_FACTOR)) + RESERVE_BYTES
    return estimate, required, basis, vector_bytes


def parse_positive_int(text, what):
    text = text.strip()
    if not text.isascii() or not text.isdigit():
        raise PreflightError(f"{what} is not an unsigned integer")
    value = int(text)
    if value < 0:
        raise PreflightError(f"{what} is negative")
    return value


def parse_meminfo(text):
    wanted = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        if key not in ("MemTotal", "MemAvailable"):
            continue
        fields = rest.split()
        if len(fields) < 2 or fields[1] != "kB":
            raise PreflightError(f"/proc/meminfo {key} is not in kB")
        try:
            value = int(fields[0])
        except ValueError as error:
            raise PreflightError(f"/proc/meminfo {key} is not an integer") from error
        if value <= 0:
            raise PreflightError(f"/proc/meminfo {key} is not positive")
        wanted[key] = value * 1024
    for key in ("MemTotal", "MemAvailable"):
        if key not in wanted:
            raise PreflightError(f"/proc/meminfo lacks {key}")
    if wanted["MemAvailable"] > wanted["MemTotal"]:
        raise PreflightError("/proc/meminfo MemAvailable exceeds MemTotal")
    return wanted["MemTotal"], wanted["MemAvailable"]


def parse_proc_cgroup(text):
    unified = []
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            unified.append(parts[2].strip())
    if len(unified) != 1:
        raise PreflightError(
            f"expected exactly one cgroup v2 unified entry, found {len(unified)}"
        )
    path = unified[0]
    if not path.startswith("/"):
        raise PreflightError("cgroup v2 path is not absolute")
    parts = [part for part in path.split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise PreflightError("cgroup v2 path contains a relative component")
    return "/" + "/".join(parts) if parts else "/"


def _cgroup_chain(cgroup_root, relative_path):
    root = Path(cgroup_root)
    if not (root / "cgroup.controllers").is_file():
        raise PreflightError("cgroup v2 mount not verified: cgroup.controllers missing")
    node = root if relative_path == "/" else root / relative_path.lstrip("/")
    try:
        resolved_root = root.resolve()
        resolved_node = node.resolve()
    except OSError as error:
        raise PreflightError("cannot resolve cgroup v2 path") from error
    if resolved_node != resolved_root and resolved_root not in resolved_node.parents:
        raise PreflightError("cgroup v2 path lies outside the mounted hierarchy")
    if not resolved_node.is_dir():
        raise PreflightError("own cgroup v2 directory is missing")
    chain = []
    current = resolved_node
    while True:
        chain.append(current)
        if current == resolved_root:
            break
        current = current.parent
    return resolved_root, chain


def _optional_line(node, name):
    try:
        return (node / name).read_text().strip()
    except OSError:
        return None


def read_cgroup_memory(cgroup_root, relative_path):
    """Check memory.high/memory.max minus memory.current at every ancestor."""
    root, chain = _cgroup_chain(cgroup_root, relative_path)
    levels = []
    candidates = []
    root_interface = False
    for index, node in enumerate(chain):
        is_root = node == root
        texts = {}
        missing = []
        for name in ("memory.max", "memory.high", "memory.current"):
            try:
                texts[name] = (node / name).read_text()
            except FileNotFoundError:
                missing.append(name)
            except OSError as error:
                raise PreflightError(
                    f"cgroup memory interfaces unreadable at level {index}"
                ) from error
        if missing:
            if is_root and len(missing) == 3:
                continue
            raise PreflightError(
                f"cgroup memory interface partial or missing at level {index}: "
                + ", ".join(missing)
            )
        if is_root:
            root_interface = True
        max_text = texts["memory.max"].strip()
        high_text = texts["memory.high"].strip()
        max_bytes = None if max_text == "max" else parse_positive_int(
            max_text, f"memory.max at level {index}")
        high_bytes = None if high_text == "max" else parse_positive_int(
            high_text, f"memory.high at level {index}")
        current_bytes = parse_positive_int(
            texts["memory.current"], f"memory.current at level {index}")
        headroom_max = None if max_bytes is None else max_bytes - current_bytes
        headroom_high = None if high_bytes is None else high_bytes - current_bytes
        if headroom_max is not None:
            candidates.append((headroom_max, index, "memory.max"))
        if headroom_high is not None:
            candidates.append((headroom_high, index, "memory.high"))
        swap_current = _optional_line(node, "memory.swap.current")
        swap_max = _optional_line(node, "memory.swap.max")
        levels.append({
            "level": index,
            "memory_max_bytes": max_bytes,
            "memory_high_bytes": high_bytes,
            "memory_current_bytes": current_bytes,
            "headroom_max_bytes": headroom_max,
            "headroom_high_bytes": headroom_high,
            "swap_current_bytes": int(swap_current) if swap_current and swap_current.isdigit() else None,
            "swap_max_bytes": int(swap_max) if swap_max and swap_max.isdigit() else None,
        })
    if not candidates:
        limiting = None
        effective_headroom = None
    else:
        effective_headroom, limiting_level, limiting_field = min(candidates)
        limiting = {
            "level": limiting_level,
            "field": limiting_field,
            "headroom_bytes": effective_headroom,
        }
    return {
        "cgroup_v2_verified": True,
        "levels": levels,
        "mount_root_memory_interface": root_interface,
        "effective_headroom_bytes": effective_headroom,
        "limiting_constraint": limiting,
        "finite_limit_present": bool(candidates),
        "swap_excluded": True,
    }


def preflight_memory(ny, *, allocated=True, meminfo_text=None,
                     proc_cgroup_text=None, cgroup_root=Path("/sys/fs/cgroup")):
    if not allocated:
        raise PreflightError("p5prec has no dry allocation-free path")
    check_compute_allowed(ny)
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
    estimate, required, basis, vector_bytes = estimate_for_case(ny, allocated=allocated)
    if effective < required:
        raise PreflightError(
            "memory preflight refused: required "
            f"{required} bytes (estimate {estimate} x {SAFETY_FACTOR} "
            f"+ {RESERVE_BYTES} reserve), available {effective} bytes"
        )
    return {
        "host": {
            "memtotal_bytes": host_total,
            "memavailable_bytes": host_available,
        },
        "cgroup": cgroup,
        "effective_available_bytes": effective,
        "swap_excluded": True,
        "estimated_peak_bytes": estimate,
        "allocated_vector_bytes": vector_bytes,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "required_bytes": required,
        "margin_bytes": effective - required,
        "margin_ok": True,
        "estimate_basis": basis,
        "lock": {
            "path": str(LOCK_PATH),
            "held": "caller must hold exclusive flock for the load/build",
        },
    }


def preflight_build(meminfo_text=None, proc_cgroup_text=None,
                    cgroup_root=Path("/sys/fs/cgroup")):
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
    cgroup = read_cgroup_memory(cgroup_root, parse_proc_cgroup(proc_cgroup_text))
    values = [host_available]
    if cgroup["effective_headroom_bytes"] is not None:
        values.append(cgroup["effective_headroom_bytes"])
    effective = min(values)
    estimate = BUILD_ESTIMATE_BYTES
    required = int(math.ceil(estimate * SAFETY_FACTOR)) + RESERVE_BYTES
    if effective < required:
        raise PreflightError(
            f"build preflight refused: required {required} bytes, available {effective}"
        )
    return {
        "host": {"memtotal_bytes": host_total, "memavailable_bytes": host_available},
        "cgroup": cgroup,
        "effective_available_bytes": effective,
        "swap_excluded": True,
        "estimated_peak_bytes": estimate,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "required_bytes": required,
        "margin_bytes": effective - required,
        "margin_ok": True,
        "estimate_basis": "build path: compiler/runtime base estimate, no parser or matrix",
    }
