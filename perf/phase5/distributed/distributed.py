#!/usr/bin/env python3
"""Local multi-process halo-exchange T3 PKx harness (standard library only).

Each rank is a separate Blood process.  Adjacent ranks receive the two ends of
a Unix-domain socketpair (AF_UNIX, SOCK_STREAM, no network) and exchange one
halo row per existing interface at every operator application.  Only the
owned row slice of x is written to each rank's input file and only owned output
rows are collected back.  No global matrix is assembled or replicated.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROW_DIM = 2

TIMING_RE = re.compile(
    r"^timing mode=distributed ny=([0-9]+) apps=([0-9]+) lo=([0-9]+) "
    r"hi=([0-9]+) owned_rows=([0-9]+) owned_dofs=([0-9]+) read_ns=([0-9]+) "
    r"setup_ns=([0-9]+) exchange_ns=([0-9]+) compute_ns=([0-9]+) "
    r"apply_ns=([0-9]+) write_ns=([0-9]+) total_ns=([0-9]+) "
    r"halo_bytes_per_app=([0-9]+) checksum=([-+0-9.eE]+)$"
)


REFERENCE_TIMING_RE = re.compile(
    r"^timing mode=reference ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) apps=([0-9]+) read_ns=([0-9]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) apply_ns=([0-9]+) write_ns=([0-9]+) "
    r"total_ns=([0-9]+) checksum=([-+0-9.eE]+)$"
)


class DistributedError(RuntimeError):
    """Refused partition/input, nonzero rank, or untrustworthy evidence."""


class DistributedTimeout(DistributedError):
    """A rank did not finish before the harness deadline."""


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


def counts(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise DistributedError("ny must be an integer")
    if ny < 2 or ny % 2 != 0 or ny > 128:
        raise DistributedError("ny must be an even integer in [2, 128]")
    nx = 2 * ny
    stride = nx + 1
    nodes = (nx + 1) * (ny + 1)
    dofs = 2 * nodes
    if dofs > 70000:
        raise DistributedError("dofs exceed the small-case cap 70000")
    return {
        "ny": ny,
        "nx": nx,
        "stride": stride,
        "nodes": nodes,
        "elements": 2 * nx * ny,
        "dofs": dofs,
        "row_dofs": 2 * stride,
        "rows": ny + 1,
    }


def generate_vector(dofs, seed=0x6A09E667F3BCC909):
    """Deterministic non-trivial vector in [-1, 1) from a 64-bit LCG."""
    if isinstance(dofs, bool) or not isinstance(dofs, int) or dofs < 1:
        raise DistributedError("dofs must be a positive integer")
    state = seed & ((1 << 64) - 1)
    mask = (1 << 64) - 1
    values = []
    for _ in range(dofs):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        values.append(((state >> 11) / float(1 << 53)) * 2.0 - 1.0)
    if not any(values):
        raise DistributedError("generated vector is identically zero")
    return values


def fixed_dofs(ny):
    n = counts(ny)
    stride = n["stride"]
    middle = 2 * ((ny // 2) * stride)
    top = 2 * (ny * stride)
    return (middle, middle + 1, top)


def make_vector(kind, ny, bands=None):
    """Build test vectors covering supports, interfaces and corners."""
    n = counts(ny)
    dofs = n["dofs"]
    stride = n["stride"]
    row_dofs = n["row_dofs"]
    if kind == "general":
        return generate_vector(dofs)
    values = [0.0] * dofs
    if kind == "supports":
        for i, dof in enumerate(fixed_dofs(ny)):
            values[dof] = (1.0, -0.75, 1.25)[i]
            values[dof - 1 if dof > 0 else dof] = 0.5
            if dof + 1 < dofs:
                values[dof + 1] = -0.25
        # Corners and a few general interior values so supports are not isolated.
        for row, col in ((0, 0), (0, stride - 1), (ny, 0), (ny, stride - 1)):
            values[2 * (row * stride + col)] = 1.5
            values[2 * (row * stride + col) + 1] = -1.5
        for k in range(0, dofs, 97):
            values[k] = values[k] + 0.125 * ((k % 13) - 6)
        return values
    if kind == "interface":
        if bands is None:
            raise DistributedError("interface vector needs bands")
        for lo, hi in bands:
            for row in (lo, hi - 1):
                if 0 <= row < ny + 1:
                    start = row * row_dofs
                    for j in range(row_dofs):
                        values[start + j] = (
                            1.0 + 0.01 * (j % 17 - 8) + 0.1 * row
                        ) * (-1.0 if (j + row) % 2 else 1.0)
        for row, col in ((0, 0), (0, stride - 1), (ny, 0), (ny, stride - 1)):
            values[2 * (row * stride + col)] = 3.5
            values[2 * (row * stride + col) + 1] = -2.5
        return values
    raise DistributedError(f"unknown vector kind {kind!r}")


def balanced_bands(ny, processes):
    if isinstance(processes, bool) or not isinstance(processes, int) or processes < 1:
        raise DistributedError("processes must be a positive integer")
    rows = ny + 1
    if processes > rows:
        raise DistributedError("cannot create more nonempty row bands than rows")
    base, extra = divmod(rows, processes)
    bands = []
    lo = 0
    for rank in range(processes):
        size = base + (1 if rank < extra else 0)
        bands.append((lo, lo + size))
        lo += size
    return bands


def validate_bands(ny, bands):
    rows = ny + 1
    if not isinstance(bands, (list, tuple)) or not bands:
        raise DistributedError("bands must be a nonempty list")
    parsed = []
    expected = 0
    for entry in bands:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise DistributedError("each band must be a (lo, hi) pair")
        lo, hi = entry
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (lo, hi)):
            raise DistributedError("band bounds must be integers")
        if lo != expected:
            raise DistributedError(
                f"bands must be contiguous from 0: expected lo={expected}, got {lo}"
            )
        if hi <= lo or hi > rows:
            raise DistributedError(
                f"invalid nonempty band [{lo}, {hi}) for {rows} node rows"
            )
        parsed.append((lo, hi))
        expected = hi
    if expected != rows:
        raise DistributedError(
            f"bands must cover all {rows} node rows, ended at {expected}"
        )
    return parsed


def split_vector(values, ny, bands):
    n = counts(ny)
    if len(values) != n["dofs"]:
        raise DistributedError("vector length does not match mesh dofs")
    row_dofs = n["row_dofs"]
    slices = []
    for lo, hi in bands:
        slices.append(values[lo * row_dofs:hi * row_dofs])
    return slices


def _cleanup_process_groups(processes, *, kill=True):
    """Reap this harness run's processes, killing their groups on failure.

    Every Popen uses start_new_session=True, so its process group id is its
    initial pid.  On failure, killpg is attempted for each recorded group even
    when the group leader (for example /usr/bin/time) has already exited:
    surviving rank processes can still belong to that group.  Groups are never
    targeted outside the recorded children, and the harness own group is
    refused.  On clean success all direct children were already polled/reaped
    and killpg is skipped to avoid targeting a recycled pid.
    """
    if kill:
        own_pgid = os.getpgrp()
        own_pid = os.getpid()
        for proc in processes:
            pgid = proc.pid
            if not isinstance(pgid, int) or pgid <= 0:
                continue
            if pgid == own_pgid or pgid == own_pid:
                continue
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
    for proc in processes:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if kill:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                raise


def parse_rank_timing(stderr_text, ny, apps, lo, hi):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1 or other:
        raise DistributedError("unexpected rank stderr output")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise DistributedError("malformed rank timing line")
    vals = [int(match.group(i)) for i in range(1, 15)]
    checksum = float(match.group(15))
    if not math.isfinite(checksum):
        raise DistributedError("non-finite rank checksum")
    got_ny, got_apps, got_lo, got_hi, owned_rows, owned_dofs = vals[:6]
    n = counts(ny)
    expected_owned_dofs = (hi - lo) * n["row_dofs"]
    if (got_ny, got_apps, got_lo, got_hi) != (ny, apps, lo, hi):
        raise DistributedError("rank timing line does not match request")
    if owned_rows != hi - lo or owned_dofs != expected_owned_dofs:
        raise DistributedError("rank timing owned sizes mismatch")
    names = (
        "read_ns", "setup_ns", "exchange_ns", "compute_ns", "apply_ns",
        "write_ns", "total_ns", "halo_bytes_per_app",
    )
    result = {
        "ny": got_ny,
        "apps": got_apps,
        "lo": got_lo,
        "hi": got_hi,
        "owned_rows": owned_rows,
        "owned_dofs": owned_dofs,
        "checksum": checksum,
    }
    for name, value in zip(names, vals[6:]):
        if value < 0:
            raise DistributedError(f"negative timing field {name}")
        result[name] = value
    if result["exchange_ns"] + result["compute_ns"] > result["apply_ns"]:
        raise DistributedError("exchange + compute exceeds apply_ns")
    if result["apply_ns"] > result["total_ns"]:
        raise DistributedError("apply_ns exceeds total_ns")
    return result


def parse_time_file(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise DistributedError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise DistributedError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss = int(fields[3])
    except ValueError as error:
        raise DistributedError("malformed GNU time stats") from error
    if not all(math.isfinite(v) and v >= 0 for v in (wall, user, system)) or rss < 0:
        raise DistributedError("invalid GNU time stats")
    return {
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss,
        "peak_rss_MiB": round(rss / 1024, 1),
    }


def load_vector_file(path):
    values = []
    with open(path) as stream:
        for line in stream:
            if not line.strip():
                continue
            value = float(line)
            if not math.isfinite(value):
                raise DistributedError("non-finite output vector")
            values.append(value)
    return values


def vector_gap(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise DistributedError("output vectors have different lengths")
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


def parse_reference_timing(stderr_text, ny, apps):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1 or other:
        raise DistributedError("unexpected reference stderr output")
    match = REFERENCE_TIMING_RE.match(timing[0])
    if not match:
        raise DistributedError("malformed reference timing line")
    n = counts(ny)
    vals = [int(match.group(i)) for i in range(1, 12)]
    checksum = float(match.group(12))
    got_ny, nodes, elements, dofs, got_apps = vals[:5]
    if (got_ny, nodes, elements, dofs, got_apps) != (
        ny, n["nodes"], n["elements"], n["dofs"], apps,
    ):
        raise DistributedError("reference timing line does not match request")
    if not math.isfinite(checksum):
        raise DistributedError("non-finite reference checksum")
    names = ("read_ns", "setup_ns", "assembly_ns", "apply_ns", "write_ns", "total_ns")
    result = {
        "ny": got_ny, "nodes": nodes, "elements": elements, "dofs": dofs,
        "apps": got_apps, "checksum": checksum,
    }
    for name, value in zip(names, vals[5:]):
        if value < 0:
            raise DistributedError(f"negative reference timing {name}")
        result[name] = value
    if sum(result[name] for name in names[:-1]) > result["total_ns"]:
        raise DistributedError("reference phase times exceed total_ns")
    return result


def run_reference(binary, ny, apps, values, *, timeout=30.0, time_stats=False):
    """Run the sequential CSR Blood reference in a separate process."""
    n = counts(ny)
    if len(values) != n["dofs"]:
        raise DistributedError("vector length does not match mesh dofs")
    if isinstance(apps, bool) or not isinstance(apps, int) or apps < 1:
        raise DistributedError("apps must be a positive integer")
    binary = Path(binary)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise DistributedError(f"reference binary is missing or not executable: {binary}")
    tempdir = Path(tempfile.mkdtemp(prefix="catory-p5dist-ref-"))
    vector_path = tempdir / "vector.in"
    out_path = tempdir / "reference.out"
    err_path = tempdir / "reference.err"
    stats_path = tempdir / "reference.time"
    processes = []
    completed = False
    try:
        with open(vector_path, "w") as stream:
            for value in values:
                stream.write(f"{value!r}\n")
        cmd = [str(binary), "reference", str(ny), str(apps), str(vector_path)]
        if time_stats:
            cmd = [
                "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats_path),
            ] + cmd
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("CATORY_", "BLOOD_"))
        }
        env.update({"BLOOD_THREADS": "1", "CATORY_THREADS": "1"})
        started = time.monotonic()
        with open(out_path, "wb") as stdout, open(err_path, "wb") as stderr:
            proc = subprocess.Popen(
                cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True,
            )
        processes.append(proc)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise DistributedTimeout(f"reference ny={ny} timed out after {timeout}s")
        wall_s = time.monotonic() - started
        if proc.returncode != 0:
            message, _ = read_bounded(err_path, 2000)
            raise DistributedError(
                f"reference exit {proc.returncode}: {message.strip()}"
            )
        err_text, truncated = read_bounded(err_path)
        if truncated:
            raise DistributedError("reference stderr exceeded bounded limit")
        timing = parse_reference_timing(err_text, ny, apps)
        out_text, truncated = read_bounded(out_path, n["dofs"] * 64 + 64)
        if truncated:
            raise DistributedError("reference output exceeded bounded limit")
        rank_values = load_vector_file(out_path)
        if len(rank_values) != n["dofs"]:
            raise DistributedError("reference output length mismatch")
        expected_checksum = apps * (rank_values[0] + rank_values[-1])
        scale = max(abs(expected_checksum), abs(timing["checksum"]), 1.0)
        gap = abs(timing["checksum"] - expected_checksum) / scale
        if gap > 1e-12:
            raise DistributedError("reference checksum inconsistent")
        result = {
            **timing,
            "vector_sha256": file_sha256(vector_path),
            "output_sha256": file_sha256(out_path),
            "values": rank_values,
            "checksum_relative_gap": gap,
            "harness_wall_s": wall_s,
        }
        if time_stats:
            stats_text, truncated = read_bounded(stats_path, 4096)
            if truncated:
                raise DistributedError("reference GNU time stats truncated")
            result.update(parse_time_file(stats_text))
        completed = True
        return result
    finally:
        if processes:
            _cleanup_process_groups(processes, kill=not completed)
        shutil.rmtree(tempdir, ignore_errors=True)


def run_distributed(
    binary,
    ny,
    apps,
    bands,
    values,
    *,
    timeout=30.0,
    time_stats=False,
    rank_binary_override=None,
    env_extra=None,
):
    """Run one distributed PKx trial with separate local rank processes.

    Returns a dict with per-rank evidence, summed halo volumes, wall time,
    aggregated output values and SHA-256 of the concatenated rank outputs.
    All processes are reaped and the temporary directory removed on success,
    failure or timeout.
    """
    n = counts(ny)
    bands = validate_bands(ny, bands)
    if isinstance(apps, bool) or not isinstance(apps, int) or apps < 1:
        raise DistributedError("apps must be a positive integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise DistributedError("timeout must be positive")
    binary = Path(binary)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise DistributedError(f"rank binary is missing or not executable: {binary}")
    slices = split_vector(values, ny, bands)
    p = len(bands)
    override = rank_binary_override or {}
    tempdir = Path(tempfile.mkdtemp(prefix="catory-p5dist-"))
    sockets = []
    processes = []
    stats_paths = []
    out_paths = []
    err_paths = []
    input_paths = []
    timing_by_rank = []
    started = time.monotonic()
    completed = False
    try:
        # One Unix-domain socketpair per internal row interface.
        pairs = []
        for _ in range(p - 1):
            left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            sockets.extend((left, right))
            pairs.append((left, right))
        for rank, ((lo, hi), local_values) in enumerate(zip(bands, slices)):
            input_path = tempdir / f"rank{rank}.in"
            with open(input_path, "w") as stream:
                for value in local_values:
                    stream.write(f"{value!r}\n")
            input_paths.append(input_path)
            out_path = tempdir / f"rank{rank}.out"
            err_path = tempdir / f"rank{rank}.err"
            stats_path = tempdir / f"rank{rank}.time"
            out_paths.append(out_path)
            err_paths.append(err_path)
            stats_paths.append(stats_path)
            down_fd = pairs[rank - 1][1].fileno() if rank > 0 else None
            up_fd = pairs[rank][0].fileno() if rank < p - 1 else None
            pass_fds = []
            if down_fd is not None:
                pass_fds.append(down_fd)
            if up_fd is not None:
                pass_fds.append(up_fd)
            args = [
                str(binary), str(ny), str(apps), str(lo), str(hi),
                str(down_fd) if down_fd is not None else "-1",
                str(up_fd) if up_fd is not None else "-1",
                str(input_path),
            ]
            if rank in override:
                cmd = list(override[rank])
            else:
                cmd = args
                if time_stats:
                    cmd = [
                        "/usr/bin/time", "-f", "%e %U %S %M", "-o",
                        str(stats_path),
                    ] + cmd
            env = {
                key: value for key, value in os.environ.items()
                if not key.startswith(("CATORY_", "BLOOD_"))
            }
            env.update({"BLOOD_THREADS": "1", "CATORY_THREADS": "1"})
            if env_extra:
                env.update(env_extra)
            with open(out_path, "wb") as stdout, open(err_path, "wb") as stderr:
                proc = subprocess.Popen(
                    cmd,
                    stdout=stdout,
                    stderr=stderr,
                    pass_fds=tuple(pass_fds),
                    env=env,
                    start_new_session=True,
                    close_fds=True,
                )
            processes.append(proc)
        # Parent must release every endpoint so a dead peer gives EOF/EPIPE.
        for sock in sockets:
            sock.close()
        sockets.clear()

        deadline = started + timeout
        while True:
            alive = [proc for proc in processes if proc.poll() is None]
            if not alive:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise DistributedTimeout(
                    f"distributed ny={ny} p={p} timed out after {timeout}s"
                )
            try:
                alive[0].wait(timeout=min(remaining, 0.05))
            except subprocess.TimeoutExpired:
                pass
        wall_s = time.monotonic() - started
        returncodes = [proc.returncode for proc in processes]
        errors = []
        for rank, code in enumerate(returncodes):
            if code != 0:
                message, _ = read_bounded(err_paths[rank], 2000)
                errors.append(f"rank {rank} exit {code}: {message.strip()}")
        if errors:
            raise DistributedError("; ".join(errors))

        per_rank = []
        all_values = []
        digest = hashlib.sha256()
        for rank, (lo, hi) in enumerate(bands):
            err_text, truncated = read_bounded(err_paths[rank])
            if truncated:
                raise DistributedError(f"rank {rank} stderr exceeded bounded limit")
            timing = parse_rank_timing(err_text, ny, apps, lo, hi)
            if time_stats:
                stats_text, truncated = read_bounded(stats_paths[rank], 4096)
                if truncated:
                    raise DistributedError(f"rank {rank} GNU time stats truncated")
                cost = parse_time_file(stats_text)
            else:
                cost = {}
            raw, truncated = read_bounded(
                out_paths[rank], timing["owned_dofs"] * 64 + 64
            )
            if truncated:
                raise DistributedError(f"rank {rank} output exceeded bounded limit")
            rank_values = load_vector_file(out_paths[rank])
            if len(rank_values) != timing["owned_dofs"]:
                raise DistributedError(
                    f"rank {rank} wrote {len(rank_values)} values, "
                    f"expected {timing['owned_dofs']}"
                )
            expected_checksum = apps * (rank_values[0] + rank_values[-1])
            scale = max(abs(expected_checksum), abs(timing["checksum"]), 1.0)
            gap = abs(timing["checksum"] - expected_checksum) / scale
            if gap > 1e-12:
                raise DistributedError(
                    f"rank {rank} checksum {timing['checksum']} inconsistent"
                )
            digest.update(Path(out_paths[rank]).read_bytes())
            all_values.extend(rank_values)
            record = {
                **timing,
                **cost,
                "rank": rank,
                "checksum_relative_gap": gap,
                "input_sha256": file_sha256(input_paths[rank]),
            }
            if time_stats:
                record["output_sha256"] = file_sha256(out_paths[rank])
            per_rank.append(record)
        if len(all_values) != n["dofs"]:
            raise DistributedError(
                f"aggregated output has {len(all_values)} values, expected {n['dofs']}"
            )
        total_halo_bytes = sum(r["halo_bytes_per_app"] for r in per_rank) * apps
        result = {
            "ny": ny,
            "apps": apps,
            "processes": p,
            "bands": [list(b) for b in bands],
            "ranks": per_rank,
            "output_sha256": digest.hexdigest(),
            "values": all_values,
            "halo_bytes_per_app_total": sum(r["halo_bytes_per_app"] for r in per_rank),
            "halo_bytes_total": total_halo_bytes,
            "harness_wall_s": wall_s,
            "temp_removed": True,
        }
        if time_stats:
            result["cpu_s_total"] = round(sum(r["cpu_s"] for r in per_rank), 2)
            result["peak_rss_kib_sum"] = sum(r["peak_rss_kib"] for r in per_rank)
            result["peak_rss_MiB_sum"] = round(result["peak_rss_kib_sum"] / 1024, 1)
            result["peak_rss_MiB_max_rank"] = max(r["peak_rss_MiB"] for r in per_rank)
        completed = True
        return result
    finally:
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass
        if processes:
            _cleanup_process_groups(processes, kill=not completed)
        shutil.rmtree(tempdir, ignore_errors=True)
