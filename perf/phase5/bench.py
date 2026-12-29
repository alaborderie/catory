#!/usr/bin/env python3
"""Phase 5 milestone 1: profile the existing linear plane bending solve.

This is a profiling harness, not an optimization.  It profiles one of the
explicitly registered solver versions (70f71081, ba421d34, e3d01d94, 93e6d91d
or the unmeasured build identities d1ddcd1, a49697d and e4a4f23) on one small
pure-bending case, with
a strict host/cgroup memory preflight, an exclusive
flock around every heavy solver process, three complete solves per requested
thread count, and an independent recomputation of the residual and of the
solution differences.

    flock /tmp/catory-heavy.lock make -C plane plane
    python3 -I perf/phase5/bench.py --campaign 70f71081 --out perf/phase5/results/bending-ny128-replay.json

Standard library only; the case, model writer, output reader and independent
checker are imported from plane/validation/bending.py.
"""

from __future__ import annotations

import argparse
import fcntl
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
REPOSITORY = HERE.parent.parent
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

LOCK_PATH = Path("/tmp/catory-heavy.lock")

PINNED_BASE_COMMIT = "70f71081ead7d1f41baf301ea0a03adeca582290"
PINNED_SOLVER_SOURCES_SHA256 = (
    "7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13"
)
HISTORICAL_REPORT_SHA256 = (
    "23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340"
)
HISTORICAL_HARNESS_SHA256 = (
    "5d1d151f3f568fc3f2e71ef7f8b00d9c82117ddbb82112829c032c2dd5089a10"
)
HISTORICAL_BINARY_SHA256 = (
    "4384e3fd6d284709acc95258c0b073b1a10bc3528ffac291b27b2269ddbb8fb0"
)

# Each campaign identity is fixed by its exact commit, solver source digest and
# observed clean-build binary digest.  The historical JSON keeps the 70f71081
# identity; ba421d34 is the Newton campaign, e3d01d94 is the J2 campaign, and
# 93e6d91d is the AT2 campaign.  d1ddcd1, a49697d and e4a4f23 are unmeasured
# build identities only: their exact pinned sources and clean-build binary are
# admitted, without a campaign report or a measurement.  The a49697d identity
# pins reference commit a49697deb637258165f5a8c2554601e8947e67a3, whose 38
# solver sources are identical to archive 6f2f987534bc6888f2ee455d15fd4aa42b9c42b7;
# its shared binary was built and verified from archive 6f2f987, not rebuilt
# from a49697d.  The e4a4f23 identity pins the J2 candidate commit; its 38
# solver sources are identical to dbc909f718a11e655a678d98a697124d9ef4499f,
# where the clean-build plane binary was rebuilt and measured; no perf/phase5
# campaign report is registered or attributed to e4a4f23, and the historical
# e3d01d94 J2 campaign is kept unchanged.
SOLVER_VERSIONS = {
    "70f71081": {
        "commit": PINNED_BASE_COMMIT,
        "sources_sha256": PINNED_SOLVER_SOURCES_SHA256,
        "binary_sha256": HISTORICAL_BINARY_SHA256,
    },
    "ba421d34": {
        "commit": "ba421d3436cfcd2541d3f28d42e6e649d7deff66",
        "sources_sha256": (
            "12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37"
        ),
        "binary_sha256": (
            "fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b"
        ),
    },
    "e3d01d94": {
        "commit": "e3d01d94ca76d236807e5902ee0047744b5d65b2",
        "sources_sha256": (
            "4be46a69a5c1fa5d48a83738dfd3055f5ffa4d20c1dbdbc45fe71037d031438b"
        ),
        "binary_sha256": (
            "8335398af79ecc7a434833748e65ac0550a0319722804a185e140aee935ee9f1"
        ),
    },
    "93e6d91d": {
        "commit": "93e6d91d1861d458784fe59c2d0f0094d343326d",
        "sources_sha256": (
            "6a928591e4fa469209f0ded2e06b384cb69c433f66aa6664c26ffc893360219d"
        ),
        "binary_sha256": (
            "084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b"
        ),
    },
    "d1ddcd1": {
        "commit": "d1ddcd19d431455f8caa1526ac52d460100a4cf1",
        "sources_sha256": (
            "ab2ec60244302c06353e25184ae516d755e11adc49db9253b09a182367fcdb03"
        ),
        "binary_sha256": (
            "3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab"
        ),
    },
    "a49697d": {
        "commit": "a49697deb637258165f5a8c2554601e8947e67a3",
        "sources_sha256": (
            "c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777"
        ),
        "binary_sha256": (
            "505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38"
        ),
    },
    "e4a4f23": {
        "commit": "e4a4f238d60eb2b389f7d87d48e3ba923880d3e6",
        "sources_sha256": (
            "55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1"
        ),
        "binary_sha256": (
            "f0968d1c8798feaa856fb689312872bebf1bebb52574814e7d31b1ca32ce3549"
        ),
    },
}

DEFAULT_NY = 128
DEFAULT_THREADS = (1, 2, 4, 8, 16)
DEFAULT_REPEATS = 3
# fem/parallel.blood: DEFAULT_MIN_ROWS = 50000.  ny=128 has 66306 dofs, above
# the default threshold, so the requested thread counts are exercised without
# overriding the engine's threshold.
DEFAULT_PARALLEL_MIN = 50000

# Milestone 1 deliberately refuses larger cases, even with ample memory.
MILESTONE_MAX_NY = 128
MILESTONE_MAX_DOFS = 70000

# The plane text parser caps the integrated bending path as well; keep the
# exact constants here for an explicit refusal before any model is written.
PARSER_MAX_NODES = 1_000_000
PARSER_MAX_ELEMENTS = 2_000_000

# Conservative RSS bound: 16 MiB base + 2 KiB per dof (about four times the
# historical ny=512 peak), then 2 x estimated peak + 2 GiB margin.  Swap is
# deliberately never counted as available memory.
MEMORY_BASE_BYTES = 16 * 1024 * 1024
MEMORY_PER_DOF_BYTES = 2048
MEMORY_SAFETY_FACTOR = 2.0
MEMORY_RESERVE_BYTES = 2 * 1024 * 1024 * 1024

TIMING_RE = re.compile(
    r"^timing tasks=([0-9]+) parse_ns=([0-9]+) assembly_ns=([0-9]+) "
    r"supports_ns=([0-9]+) solve_ns=([0-9]+) total_ns=([0-9]+)$"
)

SUMMARY_FIELDS = (
    "wall_s",
    "user_s",
    "system_s",
    "cpu_s",
    "peak_rss_kib",
    "peak_rss_MiB",
    "tasks",
    "parse_ns",
    "assembly_ns",
    "supports_ns",
    "solve_ns",
    "post_and_write_ns",
    "total_ns",
)


class PreflightError(RuntimeError):
    """The strict memory preflight or the milestone cap refused the run."""


class HarnessError(RuntimeError):
    """The solver or the harness could not produce trustworthy evidence."""


def _positive_int(text, what):
    text = text.strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise PreflightError(f"{what} is not an unsigned integer")
    value = int(text)
    if value < 0:
        raise PreflightError(f"{what} is negative")
    return value


def parse_meminfo(text):
    """Return (MemTotal bytes, MemAvailable bytes) from /proc/meminfo text."""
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
    """Return the unified cgroup v2 path from /proc/self/cgroup, or refuse."""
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
        raise PreflightError(
            "cgroup v2 mount not verified: cgroup.controllers is missing"
        )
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
    """Walk the real cgroup v2 hierarchy, including the mount root.

    Every level exposing the memory interface is checked: its memory.high and
    memory.max are compared with its own memory.current.  The mount root may be
    the limited container cgroup, so it is checked when present; a genuinely
    interface-less mount root is skipped, but a partial or malformed interface
    at any level, including the root, refuses.  Swap is recorded for context
    and never counted.
    """
    root, chain = _cgroup_chain(cgroup_root, relative_path)
    levels = []
    candidates = []
    mount_root_has_memory_interface = False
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
                f"cgroup memory interface is partial or missing at level {index}: "
                + ", ".join(missing)
            )
        if is_root:
            mount_root_has_memory_interface = True
        max_text = texts["memory.max"].strip()
        high_text = texts["memory.high"].strip()
        current_text = texts["memory.current"]
        if max_text == "max":
            max_bytes = None
        else:
            max_bytes = _positive_int(max_text, f"memory.max at level {index}")
        if high_text == "max":
            high_bytes = None
        else:
            high_bytes = _positive_int(high_text, f"memory.high at level {index}")
        current_bytes = _positive_int(
            current_text, f"memory.current at level {index}"
        )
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
        "mount_root_memory_interface": mount_root_has_memory_interface,
        "effective_headroom_bytes": effective_headroom,
        "limiting_constraint": limiting,
        "finite_limit_present": bool(candidates),
        "swap_excluded": True,
    }


def check_case_allowed(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise PreflightError("ny must be an integer")
    try:
        bending.check_ny(ny)
    except ValueError as error:
        raise PreflightError(str(error)) from error
    counts = bending.counts(ny)
    check_parser_limits(counts, ny)
    if ny > MILESTONE_MAX_NY or counts["dofs"] > MILESTONE_MAX_DOFS:
        raise PreflightError(
            f"phase 5 milestone 1 refuses ny={ny} ({counts['dofs']} dofs): "
            f"cap is ny<={MILESTONE_MAX_NY} and dofs<={MILESTONE_MAX_DOFS}; "
            "large-scale campaigns and 10M are not enabled yet"
        )
    return counts


def check_parser_limits(counts, ny=None):
    if counts["nodes"] > PARSER_MAX_NODES or counts["elements"] > PARSER_MAX_ELEMENTS:
        label = f"ny={ny} " if ny is not None else ""
        raise PreflightError(
            f"refused {label}({counts['nodes']} nodes, {counts['elements']} elements): "
            f"parser caps are {PARSER_MAX_NODES} nodes and "
            f"{PARSER_MAX_ELEMENTS} elements"
        )
    return {
        "max_nodes": PARSER_MAX_NODES,
        "max_elements": PARSER_MAX_ELEMENTS,
        "nodes_below_cap": counts["nodes"] <= PARSER_MAX_NODES,
        "elements_below_cap": counts["elements"] <= PARSER_MAX_ELEMENTS,
        "path": "plane/src/input.blood:3-4,262-274 -> main.blood:139",
    }


def estimate_peak_bytes(dofs):
    if isinstance(dofs, bool) or not isinstance(dofs, int) or dofs <= 0:
        raise PreflightError("cannot estimate memory for an unknown dof count")
    return MEMORY_BASE_BYTES + MEMORY_PER_DOF_BYTES * dofs


def required_memory_bytes(estimate):
    return int(math.ceil(estimate * MEMORY_SAFETY_FACTOR)) + MEMORY_RESERVE_BYTES


def preflight_memory(
    ny, *, meminfo_text=None, proc_cgroup_text=None, cgroup_root=Path("/sys/fs/cgroup")
):
    """Strict memory preflight from the host and the real cgroup v2 hierarchy."""
    counts = check_case_allowed(ny)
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
    estimate = estimate_peak_bytes(counts["dofs"])
    required = required_memory_bytes(estimate)
    if effective < required:
        raise PreflightError(
            "memory preflight refused: required "
            f"{required} bytes (estimated peak {estimate} x {MEMORY_SAFETY_FACTOR} "
            f"+ {MEMORY_RESERVE_BYTES} reserve), available {effective} bytes"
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
        "safety_factor": MEMORY_SAFETY_FACTOR,
        "reserve_bytes": MEMORY_RESERVE_BYTES,
        "required_bytes": required,
        "margin_ok": True,
        "estimate_basis": (
            f"{MEMORY_BASE_BYTES} + {MEMORY_PER_DOF_BYTES} * dofs bytes, conservative"
        ),
    }


def read_cgroup_cpu(cgroup_root, relative_path):
    """Optional CPU availability evidence; never used for the memory refusal."""
    try:
        root, chain = _cgroup_chain(cgroup_root, relative_path)
    except PreflightError:
        return {"self_cpu_max": None, "finite_quota_cpus": None}
    self_cpu_max = None
    finite = []
    for node in chain:
        path = node / "cpu.max"
        if not path.is_file():
            continue
        try:
            text = path.read_text().strip()
        except OSError:
            continue
        if node == chain[0]:
            self_cpu_max = text
        parts = text.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if quota > 0 and period > 0:
                finite.append(max(1, quota // period))
    return {
        "self_cpu_max": self_cpu_max,
        "finite_quota_cpus": min(finite) if finite else None,
    }


def plan_threads(
    requested=DEFAULT_THREADS, *, logical_cpus=None, affinity_cpus=None,
    quota_cpus=None
):
    if not requested or any(isinstance(t, bool) or not isinstance(t, int) or t < 1
                            for t in requested):
        raise HarnessError("thread counts must be positive integers")
    if len(set(requested)) != len(requested):
        raise HarnessError("thread counts must be distinct")
    limits = [value for value in (logical_cpus, affinity_cpus, quota_cpus)
              if value is not None and value > 0]
    if not limits:
        raise HarnessError("cannot determine available CPU count")
    available = min(limits)
    executed = [t for t in requested if t <= available]
    skipped = [
        {"threads": t, "reason": f"only {available} CPUs available"}
        for t in requested if t > available
    ]
    if 1 not in executed:
        raise HarnessError("one requested worker thread is required")
    return {
        "requested": list(requested),
        "executed": executed,
        "skipped": skipped,
        "logical_cpus": logical_cpus,
        "affinity_cpus": affinity_cpus,
        "cgroup_quota_cpus": quota_cpus,
        "effective_cpus": available,
    }


class heavy_lock:
    """Exclusive flock on /tmp/catory-heavy.lock around one heavy process."""

    def __init__(self, path=LOCK_PATH):
        self.path = Path(path)
        self.fd = None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        except Exception:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.fd is not None:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None
        return False


def parse_timing(stderr_text):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1:
        raise HarnessError(f"expected exactly one timing line, found {len(timing)}")
    if other:
        raise HarnessError(f"unexpected solver stderr line: {other[0][:120]!r}")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise HarnessError("malformed timing line from the solver")
    tasks, parse_ns, assembly_ns, supports_ns, solve_ns, total_ns = (
        int(value) for value in match.groups()
    )
    if tasks < 1:
        raise HarnessError("timing line reports zero tasks")
    phase_sum = parse_ns + assembly_ns + supports_ns + solve_ns
    post_ns = total_ns - phase_sum
    if post_ns < 0:
        raise HarnessError("timing line has phases exceeding total_ns")
    return {
        "tasks": tasks,
        "parse_ns": parse_ns,
        "assembly_ns": assembly_ns,
        "supports_ns": supports_ns,
        "solve_ns": solve_ns,
        "post_and_write_ns": post_ns,
        "total_ns": total_ns,
    }


def parse_time_file(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise HarnessError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise HarnessError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss = int(fields[3])
    except ValueError as error:
        raise HarnessError("malformed GNU time stats") from error
    if not all(math.isfinite(value) and value >= 0 for value in (wall, user, system)):
        raise HarnessError("GNU time reported a non-finite or negative time")
    if rss < 0:
        raise HarnessError("GNU time reported a negative RSS")
    return {
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss,
        "peak_rss_MiB": round(rss / 1024, 1),
    }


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


def execute_solver(binary, model, folder, threads, parallel_min):
    out = folder / "out.txt"
    err = folder / "err.txt"
    stats = folder / "time.txt"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env.update({
        "CATORY_THREADS": str(threads),
        "BLOOD_THREADS": str(threads),
        "CATORY_PARALLEL_MIN": str(parallel_min),
        "CATORY_TIMING": "1",
    })
    load_before = os.getloadavg()[0]
    command = [
        "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats),
        str(binary), str(model),
    ]
    try:
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            done = subprocess.run(command, stdout=stdout, stderr=stderr, env=env)
    except OSError as error:
        raise HarnessError(f"cannot start solver or /usr/bin/time: {error}") from error
    if done.returncode != 0:
        message, _ = read_bounded(err, 2000)
        raise HarnessError(
            f"solver exit {done.returncode}: {message.strip()}"
        )
    stderr_text, truncated = read_bounded(err)
    if truncated:
        raise HarnessError("solver stderr exceeded the bounded limit")
    stats_text, truncated = read_bounded(stats, 4096)
    if truncated:
        raise HarnessError("GNU time stats exceeded the bounded limit")
    timing = parse_timing(stderr_text)
    cost = parse_time_file(stats_text)
    digest = file_sha256(out)
    sample = {
        **cost,
        **timing,
        "requested_threads": threads,
        "load_1min": round(load_before, 1),
        "load_1min_after": round(os.getloadavg()[0], 1),
        "output_sha256": digest,
    }
    return digest, sample


def evaluate_output(path, mesh, counts, free_dofs):
    with open(path) as stream:
        u, reaction, stress, solver = bending.read_output(stream)
    evaluation = bending.evaluate(mesh, u, reaction, stress)
    if (solver.get("dofs_total"), solver.get("dofs_free")) != (
        counts["dofs"], free_dofs
    ):
        raise HarnessError(
            "solver reports other dof counts: "
            f"{solver.get('dofs_total')}/{solver.get('dofs_free')} against "
            f"{counts['dofs']}/{free_dofs}"
        )
    if not isinstance(solver.get("iterations"), int) or solver["iterations"] < 1:
        raise HarnessError("solver reports an invalid iteration count")
    return (u, reaction, stress), solver, evaluation, verify_evaluation(evaluation)


def verify_evaluation(evaluation):
    failures = []
    for key, value in evaluation.items():
        if isinstance(value, float) and not math.isfinite(value):
            failures.append(f"{key} is not finite")
    if evaluation.get("prescribed_u_error_max_m") != 0.0:
        failures.append(
            "prescribed_u_error_max_m = "
            f"{evaluation.get('prescribed_u_error_max_m')!r}"
        )
    for key in (
        "true_relative_residual",
        "reaction_max_over_half_edge_force",
        "reported_reaction_gap_over_half_edge_force",
        "sum_fx_over_half_edge_force",
        "sum_fy_over_half_edge_force",
        "sum_mz_over_moment",
        "stress_vs_displacement_max_over_sigma_max",
    ):
        value = evaluation.get(key)
        if not (isinstance(value, (int, float)) and value <= bending.MAX_RESIDUAL):
            failures.append(f"{key} = {value!r}")
    energy_ratio = evaluation.get("strain_energy_over_exact")
    if not (isinstance(energy_ratio, (int, float))
            and energy_ratio <= 1 + bending.MAX_RESIDUAL):
        failures.append(f"strain_energy_over_exact = {energy_ratio!r}")
    return failures


def largest_gap(witness, other):
    gaps = {}
    for name, a, b in zip(("displacement", "reaction", "stress"), witness, other):
        if name == "stress":
            a = [value for vector in a for value in vector]
            b = [value for vector in b for value in vector]
        if len(a) != len(b):
            raise HarnessError(
                f"{name}: {len(b)} values, witness has {len(a)}"
            )
        if name == "reaction":
            scale = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4
        else:
            scale = max((abs(value) for value in a), default=0.0) or 1.0
        gaps[name] = max((abs(x - y) for x, y in zip(a, b)), default=0.0) / scale
    return gaps


def summarize_samples(samples):
    summary = {}
    medians = {}
    for field in SUMMARY_FIELDS:
        values = [sample[field] for sample in samples]
        if field == "tasks" and all(isinstance(value, int) for value in values):
            ordered = sorted(values)
            median = ordered[len(ordered) // 2]
            summary[field] = {
                "median": median,
                "min": ordered[0],
                "max": ordered[-1],
            }
        else:
            ordered = sorted(values)
            mid = len(ordered) // 2
            median = (ordered[mid - 1] + ordered[mid]) / 2 if len(ordered) % 2 == 0 else ordered[mid]
            summary[field] = {
                "median": median,
                "min": ordered[0],
                "max": ordered[-1],
            }
        medians[field] = summary[field]["median"]
    total = medians["total_ns"]
    if total <= 0:
        raise HarnessError("non-positive total_ns")
    summary["shares_of_total_median"] = {
        "parse": medians["parse_ns"] / total,
        "assembly": medians["assembly_ns"] / total,
        "supports": medians["supports_ns"] / total,
        "solve": medians["solve_ns"] / total,
        "post_and_write": medians["post_and_write_ns"] / total,
    }
    return summary, medians


def add_speedups(summary, medians, witness_medians):
    speedups = {}
    for field in ("wall_s", "cpu_s", "solve_ns", "total_ns"):
        base = witness_medians[field]
        value = medians[field]
        # GNU time reports centisecond resolution.  A zero median (for example
        # ny=16 finishing within one tick) carries no ratio information: never
        # divide by zero, never turn an unmeasurable 0/positive into a fake 0.
        if base > 0 and value > 0:
            speedups[field] = base / value
        else:
            speedups[field] = None
    summary["speedup_vs_witness"] = speedups


def format_speedup(value):
    return "insufficient resolution" if value is None else f"{value:.3f}"


def git_query(args, repository=REPOSITORY):
    try:
        done = subprocess.run(
            ["git", "-C", str(repository), *args],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    return done.returncode, done.stdout


def inspect_solver_provenance(
    sources_sha256, *, repository=REPOSITORY, campaign=None
):
    """Verify the solver sources by campaign fingerprint and, when possible, git.

    An explicit campaign identity selects the exact accepted source digest and
    commit; without it the digest selects the unique matching campaign.  The
    private campaign commit is frequently absent from published snapshots (git
    history stripped, or git unavailable).  In that case matching the exact
    campaign source SHA-256 is sufficient; commit-unavailable and divergence
    are reported separately, and any mutation, mismatch or dirtiness refuses.
    """
    if campaign is not None and campaign not in SOLVER_VERSIONS:
        raise HarnessError(
            f"unknown campaign {campaign!r}; allowed campaigns are "
            + ", ".join(sorted(SOLVER_VERSIONS))
        )
    if campaign is not None:
        selected_campaign = campaign
        version = SOLVER_VERSIONS[campaign]
        sources_pinned = sources_sha256 == version["sources_sha256"]
    else:
        selected_campaign = next(
            (name for name, entry in SOLVER_VERSIONS.items()
             if sources_sha256 == entry["sources_sha256"]),
            None,
        )
        version = (
            SOLVER_VERSIONS[selected_campaign]
            if selected_campaign is not None else None
        )
        sources_pinned = version is not None
    campaign_commit = version["commit"] if version is not None else None
    campaign_sources = version["sources_sha256"] if version is not None else None
    campaign_binary = version["binary_sha256"] if version is not None else None
    rc_inside, inside_text = git_query(
        ["rev-parse", "--is-inside-work-tree"], repository
    )
    inside_work_tree = (
        rc_inside == 0
        and inside_text is not None
        and inside_text.strip() == "true"
    )
    git_toplevel = None
    if inside_work_tree:
        rc_toplevel, toplevel_text = git_query(
            ["rev-parse", "--show-toplevel"], repository
        )
        if rc_toplevel == 0 and toplevel_text and toplevel_text.strip():
            git_toplevel = Path(toplevel_text.strip())
    try:
        effective_root_matches = (
            git_toplevel is not None
            and git_toplevel.resolve() == Path(repository).resolve()
        )
    except OSError:
        effective_root_matches = False
    git_parent_repository = (
        inside_work_tree
        and git_toplevel is not None
        and not effective_root_matches
    )
    # A copy nested in another Git repository is untracked relative to that
    # parent; it is not a worktree of its own.  Only the repository whose
    # effective root is this directory can provide git provenance/status.
    git_available = inside_work_tree and effective_root_matches
    head = None
    commit_available = False
    status_ok = None
    diff_ok = None
    dirty = None
    diff_nonempty = None
    if git_available:
        rc_head, head_text = git_query(["rev-parse", "HEAD"], repository)
        if rc_head == 0 and head_text and head_text.strip():
            head = head_text.strip().splitlines()[0]
        if campaign_commit is not None:
            rc_commit, _ = git_query(
                ["cat-file", "-e", f"{campaign_commit}^{{commit}}"], repository
            )
            commit_available = rc_commit == 0
        rc_status, status_text = git_query([
            "status", "--porcelain", "--",
            "workspace.blood", "fem", "plane/src",
        ], repository)
        status_ok = rc_status == 0
        dirty = bool(status_text.strip()) if status_ok else None
        if commit_available:
            rc_diff, diff_text = git_query([
                "diff", "--name-only", campaign_commit, "--",
                "workspace.blood", "fem", "plane/src",
            ], repository)
            diff_ok = rc_diff == 0
            diff_nonempty = bool(diff_text.strip()) if diff_ok else None

    if not sources_pinned:
        verification = "divergence_sources_hash"
    elif not git_available:
        verification = "hash_only_no_git"
    elif status_ok is not True:
        verification = "ambiguous_git_status"
    elif dirty:
        verification = "mutation_git_worktree"
    elif commit_available and diff_ok is not True:
        verification = "ambiguous_git_diff"
    elif commit_available and diff_nonempty:
        verification = "divergence_from_pinned_commit"
    elif not commit_available:
        verification = "hash_only_commit_unavailable"
    else:
        verification = "hash_and_commit_match"

    verified = verification in (
        "hash_and_commit_match",
        "hash_only_no_git",
        "hash_only_commit_unavailable",
    )
    if verification == "hash_and_commit_match":
        matches_base = True
    elif verification in (
        "divergence_sources_hash",
        "mutation_git_worktree",
        "divergence_from_pinned_commit",
    ):
        matches_base = False
    else:
        matches_base = None
    return {
        "campaign": selected_campaign,
        "campaign_commit": campaign_commit,
        "campaign_solver_sources_sha256": campaign_sources,
        "campaign_solver_binary_sha256": campaign_binary,
        "git_available": git_available,
        "git_parent_repository": git_parent_repository,
        "pinned_base_commit_available": commit_available,
        "measured_head_commit": head,
        "solver_sources_match_pinned_base": matches_base,
        "solver_sources_hash_matches_pinned": sources_pinned,
        "solver_sources_hash_matches_campaign": sources_pinned,
        "solver_sources_verification": verification,
        "solver_sources_verified": verified,
    }


def verify_archived_report(path):
    """Verify the unchanged historical JSON as archived data.

    This integrity check is intentionally independent of the current solver
    sources: a later source drift invalidates a new measurement, not the
    archived report.  It checks the frozen file digest and the recorded
    provenance/witness fields without reading the worktree.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise HarnessError(f"cannot read archived report: {error}") from error
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HISTORICAL_REPORT_SHA256:
        raise HarnessError(
            "archived report digest differs from the frozen historical file: "
            f"{digest}"
        )
    try:
        report = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise HarnessError("archived report is not valid UTF-8 JSON") from error
    if report.get("schema") != "catory-phase5-profile-v1":
        raise HarnessError("archived report has an unexpected schema")
    if report.get("passed") is not True or report.get("failures") != []:
        raise HarnessError("archived report does not record a passing run")
    witness = report.get("witness")
    if not isinstance(witness, dict) or witness.get("verified") is not True:
        raise HarnessError("archived report lacks a verified sequential witness")
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise HarnessError("archived report lacks provenance")
    expected = {
        "pinned_base_commit": PINNED_BASE_COMMIT,
        "solver_sources_sha256": PINNED_SOLVER_SOURCES_SHA256,
        "solver_binary_sha256": HISTORICAL_BINARY_SHA256,
        "harness_sha256": HISTORICAL_HARNESS_SHA256,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise HarnessError(f"archived report has unexpected {key}")
    return report


def validate_solver_provenance(provenance, require_pinned_sources=True):
    if not require_pinned_sources:
        return
    if provenance.get("solver_sources_verified") is True:
        return
    verification = provenance.get("solver_sources_verification")
    if verification in ("divergence_sources_hash", "divergence_from_pinned_commit"):
        allowed = ", ".join(
            f"{name}={entry['sources_sha256']}"
            for name, entry in sorted(SOLVER_VERSIONS.items())
        )
        raise HarnessError(
            "solver sources diverge from the allowed campaign fingerprints "
            f"({allowed}): {verification}"
        )
    if verification == "mutation_git_worktree":
        raise HarnessError(
            "solver sources show a local mutation in the git worktree: "
            f"{verification}"
        )
    raise HarnessError(
        "solver sources could not be verified against the campaign baseline "
        f"{provenance.get('campaign_commit')}: {verification}"
    )


def build_provenance(binary, *, repository=REPOSITORY, campaign=None):
    environment = bending.environment(binary)
    checks = inspect_solver_provenance(
        environment["solver_sources_sha256"], repository=repository,
        campaign=campaign,
    )
    expected_binary = checks["campaign_solver_binary_sha256"]
    actual_binary = environment["solver_binary_sha256"]
    return environment, {
        **checks,
        "pinned_base_commit": checks["campaign_commit"],
        "solver_binary_matches_campaign": (
            expected_binary is not None and actual_binary == expected_binary
        ),
        "solver_sources_sha256": environment["solver_sources_sha256"],
        "solver_binary_sha256": actual_binary,
        "harness_sha256": file_sha256(Path(__file__)),
        "lock": {
            "path": str(LOCK_PATH),
            "mode": "exclusive flock (LOCK_EX) per heavy solver process",
        },
    }


def measure_case(
    *,
    ny=DEFAULT_NY,
    threads=DEFAULT_THREADS,
    repeats=DEFAULT_REPEATS,
    parallel_min=DEFAULT_PARALLEL_MIN,
    binary=None,
    require_pinned_sources=True,
    campaign=None,
):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise HarnessError("repeats must be a positive integer")
    if isinstance(parallel_min, bool) or not isinstance(parallel_min, int) or parallel_min < 0:
        raise HarnessError("parallel_min must be a non-negative integer")
    binary = Path(binary) if binary is not None else REPOSITORY / "plane" / "build" / "plane"
    if not binary.is_file():
        raise HarnessError(f"plane binary is missing: {binary}")
    if not os.access(binary, os.X_OK):
        raise HarnessError(f"plane binary is not executable: {binary}")

    counts = check_case_allowed(ny)
    initial_preflight = preflight_memory(ny)

    environment, provenance = build_provenance(binary, campaign=campaign)
    validate_solver_provenance(provenance, require_pinned_sources)
    if provenance.get("solver_binary_matches_campaign") is not True:
        raise HarnessError(
            "solver binary does not match campaign "
            f"{provenance.get('campaign')!r}: observed "
            f"{provenance.get('solver_binary_sha256')}, expected "
            f"{provenance.get('campaign_solver_binary_sha256')}"
        )

    try:
        proc_cgroup_text = Path("/proc/self/cgroup").read_text()
        cgroup_path = parse_proc_cgroup(proc_cgroup_text)
        cpu_info = read_cgroup_cpu(Path("/sys/fs/cgroup"), cgroup_path)
    except (OSError, PreflightError):
        cpu_info = {"self_cpu_max": None, "finite_quota_cpus": None}
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    thread_plan = plan_threads(
        threads,
        logical_cpus=os.cpu_count(),
        affinity_cpus=len(affinity) or None,
        quota_cpus=cpu_info["finite_quota_cpus"],
    )
    executed = thread_plan["executed"]

    mesh = bending.Mesh(ny)
    free_dofs = counts["dofs"] - len(bending.supports(mesh))
    load_before = [round(value, 1) for value in os.getloadavg()]

    samples = {str(t): [] for t in executed}
    digests = {str(t): set() for t in executed}
    outputs = {}
    evaluations = {}
    solver_metadata = {}
    verification_failures = {}
    rechecks = 0
    min_available = initial_preflight["effective_available_bytes"]

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        model = folder / "model.txt"
        with open(model, "w") as stream:
            bending.write_model(mesh, stream)
        sequence = 0
        for round_number in range(1, repeats + 1):
            for requested in executed:
                sequence += 1
                with heavy_lock():
                    check = preflight_memory(ny)
                    rechecks += 1
                    min_available = min(
                        min_available, check["effective_available_bytes"]
                    )
                    digest, sample = execute_solver(
                        binary, model, folder, requested, parallel_min
                    )
                sample["round"] = round_number
                sample["order"] = sequence
                if digest not in outputs:
                    solution, solver, evaluation, failures = evaluate_output(
                        folder / "out.txt", mesh, counts, free_dofs
                    )
                    outputs[digest] = solution
                    evaluations[digest] = evaluation
                    solver_metadata[digest] = {
                        "iterations": solver["iterations"],
                        "reported_residual": solver["relative_residual"],
                    }
                    verification_failures[digest] = failures
                key = str(requested)
                samples[key].append(sample)
                digests[key].add(digest)
                print(
                    f"ny={ny} round={round_number} threads={requested} "
                    f"tasks={sample['tasks']} wall={sample['wall_s']:.2f}s "
                    f"solve={sample['solve_ns'] / 1e9:.2f}s",
                    file=sys.stderr, flush=True,
                )

    configurations = {}
    for requested in executed:
        key = str(requested)
        if len(samples[key]) != repeats:
            raise HarnessError(f"configuration {key} lacks repetitions")
        summary, medians = summarize_samples(samples[key])
        configurations[key] = {
            "requested_threads": requested,
            "role": "sequential_witness" if requested == 1 else "candidate",
            "samples": samples[key],
            "summary": summary,
            "_medians": medians,
        }

    witness_medians = configurations["1"]["_medians"]
    for key, config in configurations.items():
        add_speedups(config["summary"], config["_medians"], witness_medians)

    failures = []
    witness_key = "1"
    witness_digests = digests[witness_key]
    if len(witness_digests) != 1:
        failures.append("sequential witness produced several distinct outputs")
    witness_digest = next(iter(witness_digests))
    witness_samples = samples[witness_key]
    if any(sample["tasks"] != 1 for sample in witness_samples):
        failures.append("sequential witness ran with tasks != 1")
    if len(set(sample["output_sha256"] for sample in witness_samples)) != 1:
        failures.append("sequential witness output changed across repetitions")
    for digest, digest_failures in verification_failures.items():
        if digest_failures:
            failures.append(
                f"output {digest[:12]}: " + "; ".join(digest_failures)
            )
    for key, keys in digests.items():
        if len(keys) != 1:
            failures.append(f"configuration {key} produced several distinct outputs")

    all_digests = sorted(set().union(*(digests[key] for key in digests)))
    all_outputs_identical = len(all_digests) == 1
    witness_solution = outputs[witness_digest]
    output_report = {}
    for digest in all_digests:
        output_report[digest] = {
            "configurations": [
                key for key in digests if digest in digests[key]
            ],
            "iterations": solver_metadata[digest]["iterations"],
            "reported_residual": solver_metadata[digest]["reported_residual"],
            "evaluation": evaluations[digest],
            "verification_failures": verification_failures[digest],
            "verified": not verification_failures[digest],
            "largest_gap_to_witness": largest_gap(
                witness_solution, outputs[digest]
            ),
        }

    witness_evaluation = evaluations[witness_digest]
    witness_record = {
        "requested_threads": 1,
        "role": "sequential reference",
        "output_sha256": witness_digest,
        "tasks_used": [sample["tasks"] for sample in witness_samples],
        "runs_identical": (
            len(set(sample["output_sha256"] for sample in witness_samples)) == 1
        ),
        "evaluation": witness_evaluation,
        "verification_failures": verification_failures[witness_digest],
        "verified": not verification_failures[witness_digest]
        and len(witness_digests) == 1
        and all(sample["tasks"] == 1 for sample in witness_samples),
    }

    witness_summary = configurations["1"]["summary"]
    witness_medians = configurations["1"]["_medians"]
    shares = witness_summary["shares_of_total_median"]
    wall_medians = {
        key: configurations[key]["summary"]["wall_s"]["median"]
        for key in configurations
    }
    if all(value > 0 for value in wall_medians.values()):
        best_key = min(
            configurations,
            key=lambda key: (wall_medians[key], int(key)),
        )
    else:
        best_key = None
    if best_key is None:
        best_wall_threads = None
        best_wall_median = None
        best_wall_speedup = None
        best_solve_speedup = None
    else:
        best_wall_threads = int(best_key)
        best_wall_median = wall_medians[best_key]
        best_wall_speedup = (
            configurations[best_key]["summary"]["speedup_vs_witness"]["wall_s"]
        )
        best_solve_speedup = (
            configurations[best_key]["summary"]["speedup_vs_witness"]["solve_ns"]
        )
    bottleneck = {
        "sequential_wall_median_s": witness_medians["wall_s"],
        "sequential_total_median_ns": witness_medians["total_ns"],
        "sequential_solve_median_ns": witness_medians["solve_ns"],
        "sequential_assembly_median_ns": witness_medians["assembly_ns"],
        "sequential_parse_median_ns": witness_medians["parse_ns"],
        "sequential_supports_median_ns": witness_medians["supports_ns"],
        "sequential_post_and_write_median_ns": witness_medians["post_and_write_ns"],
        "sequential_shares_of_total_median": shares,
        "dominant_phase": max(shares, key=shares.get),
        "best_wall_configuration": best_key,
        "best_wall_configuration_threads": best_wall_threads,
        "best_wall_median_s": best_wall_median,
        "best_wall_speedup_vs_witness": best_wall_speedup,
        "best_solve_speedup_vs_witness": best_solve_speedup,
        "tasks_by_configuration": {
            key: configurations[key]["summary"]["tasks"]["median"]
            for key in configurations
        },
    }

    for config in configurations.values():
        config.pop("_medians", None)

    report = {
        "schema": "catory-phase5-profile-v1",
        "case": {
            "name": "pure bending, plane stress, T3",
            "ny": ny,
            "nx": counts["nx"],
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": counts["dofs"],
            "free_dofs": free_dofs,
            "supports": len(bending.supports(mesh)),
            "h_m": mesh.h,
            "length_m": bending.LENGTH,
            "height_m": bending.HEIGHT,
            "thickness_m": bending.THICKNESS,
            "young_Pa": bending.YOUNG,
            "poisson": bending.POISSON,
            "sigma_max_Pa": bending.SIGMA_MAX,
            "curvature_per_m": bending.K,
            "moment_Nm": bending.MOMENT,
            "exact_strain_energy_J": bending.ENERGY,
            "milestone_cap": {
                "max_ny": MILESTONE_MAX_NY,
                "max_dofs": MILESTONE_MAX_DOFS,
            },
            "parser_caps": check_parser_limits(counts, ny),
            "solver_controls": {
                "method": "plane default PCG/Jacobi",
                "CATORY_PARALLEL_MIN": parallel_min,
                "CATORY_TIMING": "1",
                "threads_requested": list(threads),
                "threads_executed": executed,
                "BLOOD_THREADS": "equals requested thread count per run",
            },
        },
        "provenance": {
            **provenance,
            "harness_sha256": file_sha256(Path(__file__)),
        },
        "environment": environment,
        "preflight": {
            **initial_preflight,
            "rechecks": rechecks,
            "rechecks_under_solver_lock": True,
            "min_effective_available_bytes": min_available,
            "lock_path": str(LOCK_PATH),
        },
        "thread_availability": {
            **thread_plan,
            "cgroup_cpu_max": cpu_info["self_cpu_max"],
        },
        "rounds": repeats,
        "load_average_before_after": [
            load_before,
            [round(value, 1) for value in os.getloadavg()],
        ],
        "configurations": configurations,
        "distinct_outputs": output_report,
        "witness": witness_record,
        "all_outputs_identical": all_outputs_identical,
        "bottleneck": bottleneck,
        "failures": failures,
        "passed": not failures,
    }
    if not witness_record["verified"]:
        if "sequential witness did not verify" not in report["failures"]:
            report["failures"].append("sequential witness did not verify")
        report["passed"] = False
    return report


def format_table(report):
    lines = []
    lines.append(
        f"ny={report['case']['ny']} dofs={report['case']['dofs']} "
        f"free={report['case']['free_dofs']} repeats={report['rounds']}"
    )
    lines.append(
        "| threads | tasks | assembly s | solve s | total s | wall s [min, max] "
        "| speedup wall | speedup solve | CPU s | peak RSS MiB |"
    )
    lines.append(
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"
    )
    for key in sorted(report["configurations"], key=int):
        config = report["configurations"][key]
        summary = config["summary"]
        med = lambda name: summary[name]["median"]
        wall = summary["wall_s"]
        lines.append(
            f"| {key} | {med('tasks'):.0f} | {med('assembly_ns') / 1e9:.4f} "
            f"| {med('solve_ns') / 1e9:.4f} | {med('total_ns') / 1e9:.4f} "
            f"| {wall['median']:.3f} [{wall['min']:.3f}, {wall['max']:.3f}] "
            f"| {format_speedup(summary['speedup_vs_witness']['wall_s'])} "
            f"| {format_speedup(summary['speedup_vs_witness']['solve_ns'])} "
            f"| {med('cpu_s'):.2f} | {med('peak_rss_MiB'):.1f} |"
        )
    return "\n".join(lines)


def write_report(report, out):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out is not None:
        with open(out, "x") as stream:
            stream.write(text)
    print(format_table(report))
    bottleneck = report["bottleneck"]
    if bottleneck["best_wall_configuration_threads"] is None:
        best_wall = "best wall=insufficient resolution"
    else:
        best_wall = (
            f"best wall threads={bottleneck['best_wall_configuration_threads']} "
            f"speedup={format_speedup(bottleneck['best_wall_speedup_vs_witness'])}"
        )
    print(
        f"bottleneck: dominant={bottleneck['dominant_phase']} "
        f"(sequential solve share "
        f"{bottleneck['sequential_shares_of_total_median']['solve']:.3f}); "
        f"{best_wall}; "
        f"witness_verified={report['witness']['verified']}; "
        f"identical_outputs={report['all_outputs_identical']}; "
        f"passed={report['passed']}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=DEFAULT_NY,
                        help="small safe even mesh height count (default 128)")
    parser.add_argument("--threads", type=int, nargs="+",
                        default=list(DEFAULT_THREADS),
                        help="requested thread counts in order (default 1 2 4 8 16)")
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEATS,
                        help="complete solves per thread count (default 3)")
    parser.add_argument("--parallel-min", type=int, default=DEFAULT_PARALLEL_MIN,
                        help="CATORY_PARALLEL_MIN in dofs (default 50000)")
    parser.add_argument("--binary", type=Path,
                        default=REPOSITORY / "plane" / "build" / "plane",
                        help="plane binary built from the campaign sources")
    parser.add_argument("--campaign", choices=sorted(SOLVER_VERSIONS),
                        help="explicit campaign identity; default detects it "
                             "from the exact solver source fingerprint")
    parser.add_argument("--out", type=Path,
                        help="JSON report path; an existing file is not replaced")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} exists")
    try:
        report = measure_case(
            ny=args.ny,
            threads=tuple(args.threads),
            repeats=args.repeat,
            parallel_min=args.parallel_min,
            binary=args.binary,
            campaign=args.campaign,
        )
    except PreflightError as error:
        print(f"phase5: preflight refused: {error}", file=sys.stderr)
        return 2
    except HarnessError as error:
        print(f"phase5: {error}", file=sys.stderr)
        return 1
    write_report(report, args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
