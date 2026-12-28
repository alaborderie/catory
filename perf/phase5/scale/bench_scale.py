#!/usr/bin/env python3
"""Measure the scale PCG stencil Blood path without altering pcg/.

Every heavy process and every build runs under the exclusive
/tmp/catory-heavy.lock, with the matrix-free path's own memory preflight
(host MemAvailable + every cgroup v2 ancestor high/max current, swap excluded),
a per-process hard RLIMIT_AS address-space guard and a bounded wall deadline.
Outputs are compact (no nodal table).  This lot prepares the compute cap at ny <= 1024 without launching ny=1024; the
ny=1582 command is a dry budget projection that allocates no solver vectors.

Standard library only.  Only perf/phase5/scale/ files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE5 / "pcg"))
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import scale_preflight as preflight  # noqa: E402
import bench_pcg  # noqa: E402
import bending  # noqa: E402

SCALE = HERE / "build" / "scale"
PCG = PHASE5 / "pcg" / "build" / "pcg"
PCG_SOURCE = PHASE5 / "pcg" / "src" / "main.blood"
PCG_SOURCE_SHA256 = "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"
PCG_BINARY_SHA256 = "4ee967a481a909629bb9b80734d735347e1256b1d56a3bbbf409e5c4668a73dd"
GENERATED_SOURCE = HERE / "build" / "gen" / "src" / "main.blood"
PCG_TARGET = 5e-11
PCG_ACCEPT = 1e-10
MAX_ITERATIONS = 1_000_000
TRACTION = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4.0
HARD_ADDRESS_MIN_BYTES = 256 * 1024 * 1024
SCALE_OUTPUT_LIMIT = 65536
SMALL_STDERR_LIMIT = 65536
TIMEOUT_REFERENCE_NY = 256
TIMEOUT_REFERENCE_DOFS = 263682
TIMEOUT_REFERENCE_SOLVE_S = 19.222150845
TIMEOUT_SAFETY_FACTOR = 8.0
TIMEOUT_BASE_S = 120.0
TIMEOUT_MAX_S = 12.0 * 3600.0
PASS_RE = re.compile(
    r"^pass index=([0-9]+) iterations=([0-9]+) total_iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) "
    r"best_true_relative_residual=([-+0-9.eE]+) "
    r"status=(restart|accept|not_converged|stagnated)$"
)
TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) free=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) solve_ns=([0-9]+) residual_ns=([0-9]+) "
    r"write_ns=([0-9]+) total_ns=([0-9]+)$"
)
DRY_CASE_RE = re.compile(
    r"^# p5scale dry ny ([0-9]+) nodes ([0-9]+) elements ([0-9]+) "
    r"dofs ([0-9]+) free ([0-9]+) nnz ([0-9]+) compute_cap_ny ([0-9]+) "
    r"dry_only (true|false)$"
)
DRY_BUDGET_RE = re.compile(
    r"^budget vectors ([0-9]+) vector_bytes ([0-9]+) base_bytes ([0-9]+) "
    r"safety_factor ([0-9]+) reserve_bytes ([0-9]+) "
    r"estimated_peak_bytes ([0-9]+) required_bytes ([0-9]+)$"
)


class ScaleError(RuntimeError):
    """Refused case, invalid output, failed guard, or failed check."""


class HarnessInterrupted(ScaleError):
    """SIGINT/SIGTERM/SIGHUP delivered while the guarded child group is alive."""

    def __init__(self, signum):
        self.signum = int(signum)
        super().__init__(f"interrupted by signal {self.signum}")


def case_timeout(ny):
    """Bounded wall deadline scaling with projected work at future levels."""
    counts = preflight.counts(ny)
    projected = (
        TIMEOUT_REFERENCE_SOLVE_S
        * (ny / TIMEOUT_REFERENCE_NY)
        * (counts["dofs"] / TIMEOUT_REFERENCE_DOFS)
    )
    return round(
        min(TIMEOUT_MAX_S,
            max(TIMEOUT_BASE_S,
                TIMEOUT_BASE_S + TIMEOUT_SAFETY_FACTOR * projected)),
        3,
    )


def _terminate_process_group(process, pgid):
    own_pgid = os.getpgrp()
    if pgid > 0 and pgid != own_pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        if pgid > 0 and pgid != own_pgid:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if pgid > 0 and pgid != own_pgid:
        deadline = time.monotonic() + 2.0
        while True:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                break
            if time.monotonic() >= deadline:
                raise ScaleError(f"child process group {pgid} did not terminate")
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                break
            time.sleep(0.01)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_bounded(path, limit=SMALL_STDERR_LIMIT):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def read_bounded_diagnostic(path, limit=2000):
    """Bounded error snippet that keeps the final diagnostic line."""
    limit = max(int(limit), 64)
    with open(path, "rb") as stream:
        head = stream.read(limit + 1)
        if len(head) <= limit:
            return head.decode("utf-8", "replace")
        size = os.fstat(stream.fileno()).st_size
        marker = b"\n...[truncated]...\n"
        keep = max(0, limit - len(marker))
        head_len = keep // 2
        tail_len = keep - head_len
        tail = b""
        if tail_len:
            stream.seek(size - tail_len)
            tail = stream.read(tail_len)
        data = head[:head_len] + marker + tail
    return data[:limit].decode("utf-8", "replace")


def clean_environment(extra=None):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C",
        "LC_ALL": "C",
        "BLOOD_THREADS": "1",
        "CATORY_THREADS": "1",
    }
    env.update(extra or {})
    return env


def hard_address_limit(ny, *, allocated=True):
    if allocated:
        c = preflight.counts(ny)
        vector_bytes = preflight.VECTOR_COUNT * 8 * c["dofs"]
    else:
        vector_bytes = 0
    return max(HARD_ADDRESS_MIN_BYTES, 4 * vector_bytes + HARD_ADDRESS_MIN_BYTES)


def execute_guarded(command, folder, name, *, extra_env=None, timeout=120.0,
                    address_limit_bytes=None):
    """One process under RLIMIT_AS and a bounded wall deadline, with GNU time.

    The child runs in its own session/process group.  SIGINT/SIGTERM/SIGHUP
    are blocked across the launch window and the first delivered signal is
    converted to HarnessInterrupted while the child is alive; later or mixed
    signals do not raise again.  Cleanup is armed before a timeout is raised and
    the whole launch/wait/stats path sits under one outer try/finally, so every
    exit (success, timeout, exception, launch failure or signal) restores the
    caller's signal mask and handlers and reaps the recorded child process
    group before returning or propagating.  Even when the direct child exits 0,
    any descendant left in its recorded session group is killed before the
    caller can release HeavyLock; unrelated process groups are never signalled.
    Cleanup masks those signals and absorbs further signals throughout the
    kill/wait/reap phase, recording the first late signal and propagating it
    only after cleanup and restoration.
    """
    folder = Path(folder)
    out = folder / f"{name}.out"
    err = folder / f"{name}.err"
    stats = folder / f"{name}.time"
    full = ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats), *command]
    limit = address_limit_bytes

    def limit_process():
        if limit is not None:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (int(limit), int(limit)))

    started = time.monotonic()
    process = None
    pgid = None
    main_thread = threading.current_thread() is threading.main_thread()
    signals = tuple(
        value for value in (
            getattr(signal, "SIGINT", None),
            getattr(signal, "SIGTERM", None),
            getattr(signal, "SIGHUP", None),
        ) if value is not None
    )
    has_mask = hasattr(signal, "pthread_sigmask")
    old_handlers = {}
    original_mask = None
    cleanup_active = False
    interrupted_signum = None

    def on_signal(signum, _frame):
        nonlocal interrupted_signum
        if interrupted_signum is not None:
            return
        # Once cleanup is armed or the leader has been reaped, a late signal
        # must not abort mandatory process-group cleanup.  Record the first
        # signal, finish reaping, then propagate it after cleanup so no
        # subsequent launch runs.
        if cleanup_active:
            interrupted_signum = signum
            return
        if process is not None and process.returncode is not None:
            interrupted_signum = signum
            return
        interrupted_signum = signum
        raise HarnessInterrupted(signum)

    result = None
    pending_exception = None
    cleanup_error = None
    try:
        try:
            if main_thread and has_mask:
                original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
            if main_thread:
                for signum in signals:
                    old_handlers[signum] = signal.getsignal(signum)
                    signal.signal(signum, on_signal)
            with open(out, "wb") as stdout, open(err, "wb") as stderr:
                def child_setup():
                    if original_mask is not None:
                        signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
                    limit_process()

                process = subprocess.Popen(
                    full, stdout=stdout, stderr=stderr, env=clean_environment(extra_env),
                    preexec_fn=child_setup, start_new_session=True,
                )
                pgid = process.pid
                if original_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    # Arm cleanup before raising: a signal arriving between
                    # this handler and the finally block must not raise inside
                    # on_signal and bypass group cleanup or restoration.
                    cleanup_active = True
                    raise ScaleError(f"{name} exceeded bounded timeout {timeout}s")
            elapsed = time.monotonic() - started
            if returncode != 0:
                message = read_bounded_diagnostic(err, 2000)
                raise ScaleError(f"{name} exit {returncode}: {message.strip()}")
            stats_text, stats_cut = read_bounded(stats, 4096)
            if stats_cut:
                raise ScaleError(f"{name} GNU time stats exceeded bound")
            lines = [line for line in stats_text.splitlines() if line.strip()]
            if len(lines) != 1:
                raise ScaleError("GNU time stats must have exactly one line")
            fields = lines[0].split()
            if len(fields) != 4:
                raise ScaleError("GNU time stats must have four fields")
            try:
                wall, user, system = (float(value) for value in fields[:3])
                rss_kib = int(fields[3])
            except ValueError as error:
                raise ScaleError("malformed GNU time stats") from error
            if not all(math.isfinite(v) and v >= 0 for v in (wall, user, system)) or rss_kib < 0:
                raise ScaleError("invalid GNU time stats")
            result = {
                "stdout_path": str(out),
                "stderr_path": str(err),
                "wall_s": wall,
                "user_s": user,
                "system_s": system,
                "cpu_s": round(user + system, 2),
                "peak_rss_kib": rss_kib,
                "peak_rss_MiB": round(rss_kib / 1024, 1),
                "guarded_monotonic_s": round(elapsed, 3),
                "address_space_limit_bytes": address_limit_bytes,
                "timeout_s": timeout,
            }
        except BaseException as error:
            cleanup_active = True
            pending_exception = error
    finally:
        cleanup_active = True
        try:
            if main_thread and has_mask:
                try:
                    signal.pthread_sigmask(signal.SIG_BLOCK, signals)
                except (AttributeError, OSError):
                    pass
            if process is not None:
                group = pgid if pgid is not None else process.pid
                _terminate_process_group(process, group)
        except BaseException as error:
            cleanup_error = error
        finally:
            if main_thread:
                # Unblock while the non-raising handlers are still installed so
                # pending signals from cleanup are recorded, then restore the
                # caller's dispositions.
                if original_mask is not None:
                    try:
                        signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
                    except (AttributeError, OSError):
                        pass
                for signum, handler in old_handlers.items():
                    try:
                        signal.signal(signum, handler)
                    except (ValueError, OSError):
                        pass
    if cleanup_error is not None:
        raise cleanup_error
    if interrupted_signum is not None:
        if isinstance(pending_exception, HarnessInterrupted) \
                and pending_exception.signum == interrupted_signum:
            raise pending_exception
        raise HarnessInterrupted(interrupted_signum)
    if pending_exception is not None:
        raise pending_exception
    return result

def parse_scale_output(text, counts, mode):
    lines = [line.rstrip("\n") for line in text.splitlines() if line.strip()]
    if len(lines) != 10:
        raise ScaleError(f"scale output must have exactly 10 lines, got {len(lines)}")
    fields = lines[0].split()
    if len(fields) != 14 or fields[:2] != ["#", "p5scale"] or fields[2] != "mode":
        raise ScaleError("malformed scale header")
    if (fields[4], fields[6], fields[8], fields[10], fields[12]) != (
            "ny", "nodes", "elements", "dofs", "free"):
        raise ScaleError("malformed scale header keys")
    try:
        header = {
            "mode": fields[3],
            "ny": int(fields[5]),
            "nodes": int(fields[7]),
            "elements": int(fields[9]),
            "dofs": int(fields[11]),
            "free": int(fields[13]),
        }
    except ValueError as error:
        raise ScaleError("malformed scale header integer") from error
    if header["mode"] != mode or header["ny"] != counts["ny"]:
        raise ScaleError("scale header mode/ny mismatch")
    for key in ("nodes", "elements", "dofs"):
        if header[key] != counts[key]:
            raise ScaleError(f"scale header {key} mismatch")
    if header["free"] != counts["free_dofs"]:
        raise ScaleError("scale header free dof mismatch")

    def float_field(parts, index, what):
        try:
            value = float(parts[index])
        except (IndexError, ValueError) as error:
            raise ScaleError(f"malformed {what} value") from error
        if not math.isfinite(value):
            raise ScaleError(f"non-finite {what}")
        return value

    residual_fields = lines[1].split()
    if len(residual_fields) != 7 or residual_fields[0] != "residual" \
            or residual_fields[1] != "iterations" \
            or residual_fields[3] != "reported_relative_residual" \
            or residual_fields[5] != "true_relative_residual":
        raise ScaleError("malformed residual line")
    try:
        iterations = int(residual_fields[2])
    except ValueError as error:
        raise ScaleError("malformed iteration count") from error
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ScaleError("iteration count outside bounds")
    residual = {
        "iterations": iterations,
        "reported_relative_residual": float_field(residual_fields, 4, "reported residual"),
        "true_relative_residual": float_field(residual_fields, 6, "true residual"),
    }

    energy_fields = lines[2].split()
    if (len(energy_fields) != 7 or energy_fields[0] != "energy"
            or energy_fields[1] != "external_work_J"
            or energy_fields[3] != "strain_energy_J"
            or energy_fields[5] != "strain_energy_over_exact"):
        raise ScaleError("malformed energy line")
    energy = {
        "external_work_J": float_field(energy_fields, 2, "external work"),
        "strain_energy_J": float_field(energy_fields, 4, "strain energy"),
        "strain_energy_over_exact": float_field(energy_fields, 6, "energy ratio"),
    }

    reaction_fields = lines[3].split()
    if (len(reaction_fields) != 7 or reaction_fields[0] != "reaction"
            or reaction_fields[1] != "rx_middle_N"
            or reaction_fields[3] != "ry_middle_N"
            or reaction_fields[5] != "rx_top_N"):
        raise ScaleError("malformed reaction line")
    reaction = {
        "rx_middle_N": float_field(reaction_fields, 2, "rx middle"),
        "ry_middle_N": float_field(reaction_fields, 4, "ry middle"),
        "rx_top_N": float_field(reaction_fields, 6, "rx top"),
    }

    balance_fields = lines[4].split()
    if (len(balance_fields) != 7 or balance_fields[0] != "balance"
            or balance_fields[1] != "total_fx_N"
            or balance_fields[3] != "total_fy_N"
            or balance_fields[5] != "total_mz_Nm"):
        raise ScaleError("malformed balance line")
    balance = {
        "total_fx_N": float_field(balance_fields, 2, "balance fx"),
        "total_fy_N": float_field(balance_fields, 4, "balance fy"),
        "total_mz_Nm": float_field(balance_fields, 6, "balance mz"),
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
            raise ScaleError(f"malformed witness line: {line[:80]!r}")
        name = parts[1]
        try:
            node = int(parts[3])
        except ValueError as error:
            raise ScaleError("malformed witness node") from error
        expected_node = expected_witnesses.get(name)
        if expected_node is None or name in witnesses:
            raise ScaleError(f"unexpected or duplicate witness {name!r}")
        if node != expected_node:
            raise ScaleError(f"witness {name} node {node} != {expected_node}")
        item = {
            "node": node,
            "x_m": float_field(parts, 5, f"witness {name} x"),
            "y_m": float_field(parts, 7, f"witness {name} y"),
            "ux_m": float_field(parts, 9, f"witness {name} ux"),
            "uy_m": float_field(parts, 11, f"witness {name} uy"),
        }
        i = node % stride
        j = node // stride
        ex = bending.LENGTH * i / nx
        ey = bending.HEIGHT * (j / ny - 0.5)
        if abs(item["x_m"] - ex) > 1e-12 or abs(item["y_m"] - ey) > 1e-12:
            raise ScaleError(f"witness {name} coordinates disagree with mesh")
        witnesses[name] = item
    if set(witnesses) != set(expected_witnesses):
        raise ScaleError("missing witness point")
    return {
        "header": header,
        **residual,
        **energy,
        "reaction": reaction,
        "balance": balance,
        "witnesses": witnesses,
    }


def parse_scale_timing(stderr_text, mode, ny, counts, iterations):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    pass_lines = [line for line in lines if line.startswith("pass ")]
    other = [line for line in lines
             if not line.startswith("timing ") and not line.startswith("pass ")]
    if len(timing) != 1 or other:
        raise ScaleError("unexpected scale stderr output")
    if not pass_lines:
        raise ScaleError("missing scale pass trace")
    passes = []
    running_total = 0
    best_seen = None
    for expected_index, line in enumerate(pass_lines, 1):
        pass_match = PASS_RE.match(line)
        if not pass_match:
            raise ScaleError("malformed scale pass trace line")
        try:
            index = int(pass_match.group(1))
            pass_iterations = int(pass_match.group(2))
            pass_total = int(pass_match.group(3))
            pass_reported = float(pass_match.group(4))
            pass_true = float(pass_match.group(5))
            pass_best = float(pass_match.group(6))
        except ValueError as error:
            raise ScaleError("malformed scale pass trace value") from error
        status = pass_match.group(7)
        if index != expected_index or pass_iterations < 1:
            raise ScaleError("scale pass index/iterations invalid")
        if pass_total != running_total + pass_iterations:
            raise ScaleError("scale pass iteration totals disagree")
        running_total = pass_total
        if not all(math.isfinite(v) and v >= 0.0
                   for v in (pass_reported, pass_true, pass_best)):
            raise ScaleError("non-finite scale pass residual")
        if best_seen is None:
            if pass_best != pass_true:
                raise ScaleError("scale pass best residual invalid at first pass")
        else:
            expected_best = min(best_seen, pass_true)
            if pass_best != expected_best:
                raise ScaleError("scale pass best residual disagrees")
        best_seen = pass_best
        if expected_index < len(pass_lines):
            if status != "restart":
                raise ScaleError("non-final scale pass must restart")
            if pass_true <= PCG_ACCEPT:
                raise ScaleError("scale pass restarted below acceptance")
        else:
            if status != "accept":
                raise ScaleError("final scale pass must be accepted")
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
        raise ScaleError("scale pass trace totals disagree with iterations")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise ScaleError("malformed scale timing line")
    ints = [int(match.group(i)) for i in (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)]
    got_ny, nodes, elements, dofs, free, got_iter = ints[:6]
    reported = float(match.group(8))
    true_rel = float(match.group(9))
    if (match.group(1), got_ny, nodes, elements, dofs, free, got_iter) != (
            mode, ny, counts["nodes"], counts["elements"], counts["dofs"],
            counts["free_dofs"], iterations):
        raise ScaleError("scale timing line disagrees with header/counts")
    if not (math.isfinite(reported) and math.isfinite(true_rel)):
        raise ScaleError("non-finite timing residual")
    if (passes[-1]["true_relative_residual"] != true_rel
            or passes[-1]["reported_relative_residual"] != reported):
        raise ScaleError("final pass trace disagrees with timing line")
    names = ("setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns", "total_ns")
    result = {
        "mode": match.group(1), "ny": got_ny, "nodes": nodes, "elements": elements,
        "dofs": dofs, "free": free, "iterations": got_iter,
        "reported_relative_residual": reported, "true_relative_residual": true_rel,
        "passes": passes,
    }
    for name, value in zip(names, ints[6:]):
        if value < 0:
            raise ScaleError(f"negative timing field {name}")
        result[name] = value
    if sum(result[name] for name in names[:-1]) > result["total_ns"]:
        raise ScaleError("phase times exceed total_ns")
    return result


def parse_dry_output(text, ny):
    lines = [line.rstrip("\n") for line in text.splitlines() if line.strip()]
    if len(lines) != 2:
        raise ScaleError("dry output must have exactly 2 lines")
    case = DRY_CASE_RE.match(lines[0])
    budget = DRY_BUDGET_RE.match(lines[1])
    if not case or not budget:
        raise ScaleError("malformed dry output")
    counts = preflight.counts(ny)
    got = {
        "ny": int(case.group(1)), "nodes": int(case.group(2)),
        "elements": int(case.group(3)), "dofs": int(case.group(4)),
        "free": int(case.group(5)), "nnz": int(case.group(6)),
        "compute_cap_ny": int(case.group(7)), "dry_only": case.group(8) == "true",
    }
    if (got["ny"], got["nodes"], got["elements"], got["dofs"], got["free"], got["nnz"]) != (
            counts["ny"], counts["nodes"], counts["elements"], counts["dofs"],
            counts["free_dofs"], counts["nnz"]):
        raise ScaleError("dry case counts disagree")
    if got["compute_cap_ny"] != preflight.COMPUTE_MAX_NY or not got["dry_only"]:
        raise ScaleError("dry compute cap/dry_only marker invalid")
    expected = preflight.allocation_budget(ny)
    parsed = {
        **got,
        "vectors": int(budget.group(1)),
        "vector_bytes": int(budget.group(2)),
        "base_bytes": int(budget.group(3)),
        "safety_factor": int(budget.group(4)),
        "reserve_bytes": int(budget.group(5)),
        "estimated_peak_bytes": int(budget.group(6)),
        "required_bytes": int(budget.group(7)),
    }
    for key in ("vectors", "vector_bytes", "base_bytes", "safety_factor",
                "reserve_bytes", "estimated_peak_bytes", "required_bytes"):
        if parsed[key] != expected[key]:
            raise ScaleError(f"dry budget {key} disagrees with preflight model")
    return parsed


def exact_witness_values(row, col, nx, ny):
    x = bending.LENGTH * col / nx
    y = bending.HEIGHT * (row / ny - 0.5)
    ux, uy = bending.exact_u(x, y)
    return x, y, ux, uy


def validate_result(parsed, counts, *, witness_analytic_tolerance=None):
    checks = {}
    ny = counts["ny"]
    reported = parsed["reported_relative_residual"]
    true_rel = parsed["true_relative_residual"]
    checks["iterations_positive"] = parsed["iterations"] >= 1
    checks["reported_residual_within_accept"] = (
        math.isfinite(reported) and 0.0 <= reported <= PCG_ACCEPT
    )
    checks["true_residual_within_accept"] = (
        math.isfinite(true_rel) and 0.0 <= true_rel <= PCG_ACCEPT
    )
    reaction = parsed["reaction"]
    checks["support_reaction_middle_x"] = (
        abs(reaction["rx_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL
    )
    checks["support_reaction_middle_y"] = (
        abs(reaction["ry_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL
    )
    checks["support_reaction_top_x"] = (
        abs(reaction["rx_top_N"]) / TRACTION <= bending.MAX_RESIDUAL
    )
    balance = parsed["balance"]
    checks["balance_fx"] = abs(balance["total_fx_N"]) / TRACTION <= bending.MAX_RESIDUAL
    checks["balance_fy"] = abs(balance["total_fy_N"]) / TRACTION <= bending.MAX_RESIDUAL
    checks["balance_mz"] = (
        abs(balance["total_mz_Nm"]) / bending.MOMENT <= bending.MAX_RESIDUAL
    )
    work = parsed["external_work_J"]
    energy = parsed["strain_energy_J"]
    ratio = parsed["strain_energy_over_exact"]
    checks["work_positive"] = math.isfinite(work) and work > 0.0
    checks["energy_positive"] = math.isfinite(energy) and energy > 0.0
    checks["work_equals_twice_energy"] = (
        work > 0.0 and abs(work - 2.0 * energy) / work <= 1e-8
    )
    checks["energy_not_above_exact"] = (
        math.isfinite(ratio) and 0.0 < ratio <= 1.0 + bending.MAX_RESIDUAL
    )
    checks["energy_ratio_matches_values"] = (
        energy > 0.0 and abs(ratio - energy / bending.ENERGY)
        / max(abs(ratio), 1e-300) <= 1e-12
    )
    if ny >= 128:
        checks["energy_ratio_reasonable"] = ratio >= 0.99
    else:
        checks["energy_ratio_reasonable"] = True
    w = parsed["witnesses"]
    checks["fixed_witness_middle_exact_zero"] = (
        w["left_mid"]["ux_m"] == 0.0 and w["left_mid"]["uy_m"] == 0.0
    )
    if witness_analytic_tolerance is not None:
        nx = counts["nx"]
        rows_cols = {
            "left_mid": (ny // 2, 0),
            "right_mid": (ny // 2, nx),
            "left_bottom": (0, 0),
            "right_top": (ny, nx),
            "center": (ny // 2, nx // 2),
        }
        worst = 0.0
        for name, (row, col) in rows_cols.items():
            x, y, ux, uy = exact_witness_values(row, col, nx, ny)
            item = w[name]
            scale = max(abs(ux), abs(uy), 1e-12)
            worst = max(worst, abs(item["ux_m"] - ux) / scale,
                        abs(item["uy_m"] - uy) / scale)
        checks["witness_matches_analytic"] = worst <= witness_analytic_tolerance
        parsed_witness_gap = worst
    else:
        parsed_witness_gap = None
    failures = [name for name, ok in checks.items() if not ok]
    return {
        "checks": checks,
        "witness_analytic_max_relative_gap": parsed_witness_gap,
        "failures": failures,
        "passed": not failures,
    }


def provenance(include_pcg=False):
    pcg_source_sha = sha256_file(PCG_SOURCE)
    if pcg_source_sha != PCG_SOURCE_SHA256:
        raise ScaleError(
            f"pcg source changed: {pcg_source_sha} != {PCG_SOURCE_SHA256}; refusing"
        )
    generated_sha = sha256_file(GENERATED_SOURCE) if GENERATED_SOURCE.is_file() else None
    files = {}
    for name in ("gen_scale.py", "src/command_tail.blood", "src/package.blood",
                 "Makefile", "scale_preflight.py", "bench_scale.py",
                 "test_scale.py", "pause_gate.py"):
        path = HERE / name
        files[name] = sha256_file(path) if path.is_file() else None
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    try:
        blood_version = subprocess.run(
            [blood, "--version"], capture_output=True, text=True, timeout=10,
            env=clean_environment(),
        ).stdout.splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        blood_version = "unknown"
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True,
            text=True, timeout=10,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        head = None
    report = {
        "pcg_source_sha256": pcg_source_sha,
        "pcg_source_expected_sha256": PCG_SOURCE_SHA256,
        "pcg_source_unchanged": pcg_source_sha == PCG_SOURCE_SHA256,
        "generated_source_sha256": generated_sha,
        "scale_binary_sha256": sha256_file(SCALE) if SCALE.is_file() else None,
        "harness_files_sha256": files,
        "blood_version": blood_version,
        "git_head": head,
        "source_generation": "gen_scale.py verifies pcg/src/main.blood SHA-256 before generating the scale source",
    }
    if include_pcg:
        pcg_binary_sha = sha256_file(PCG)
        report["pcg_binary_sha256"] = pcg_binary_sha
        report["pcg_binary_expected_sha256"] = PCG_BINARY_SHA256
        report["pcg_binary_exact_matches"] = pcg_binary_sha == PCG_BINARY_SHA256
        if pcg_binary_sha != PCG_BINARY_SHA256:
            raise ScaleError("pcg binary SHA-256 does not match the validated prototype")
    return report


def environment():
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
    return {
        "cpu": bending.proc_field("/proc/cpuinfo", "model name"),
        "physical_cores": len(cores) or None,
        "logical_cpus": os.cpu_count(),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "blood_threads": "1",
        "catory_threads": "1",
        "load_average_before": [round(v, 2) for v in os.getloadavg()],
    }


def run_scale_case(ny, mode="stencil", max_iterations=MAX_ITERATIONS):
    counts = preflight.check_compute_allowed(ny)
    if mode not in ("witness", "stencil"):
        raise ScaleError("mode must be witness or stencil")
    if not SCALE.is_file() or not os.access(SCALE, os.X_OK):
        raise ScaleError(f"missing executable {SCALE}")
    limit = hard_address_limit(ny, allocated=True)
    with preflight.HeavyLock():
        check = preflight.preflight_memory(ny, allocated=True)
        build_check = preflight.preflight_build()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = execute_guarded(
                [str(SCALE), mode, str(ny), str(max_iterations)], folder, "scale",
                timeout=case_timeout(ny), address_limit_bytes=limit,
            )
            out_text, out_cut = read_bounded(cost["stdout_path"], SCALE_OUTPUT_LIMIT)
            if out_cut:
                raise ScaleError("scale stdout exceeded compact bound")
            err_text, err_cut = read_bounded(cost["stderr_path"], SMALL_STDERR_LIMIT)
            if err_cut:
                raise ScaleError("scale stderr exceeded bounded limit")
    parsed = parse_scale_output(out_text, counts, mode)
    timing = parse_scale_timing(err_text, mode, ny, counts, parsed["iterations"])
    if abs(timing["true_relative_residual"] - parsed["true_relative_residual"]) > 1e-15:
        raise ScaleError("scale timing and stdout true residual disagree")
    validation = validate_result(parsed, counts)
    return {
        "counts": counts,
        "parsed": parsed,
        "timing": timing,
        "cost": cost,
        "stdout_sha256": sha256_text(out_text),
        "stderr_timing_line": next(
            line for line in err_text.splitlines() if line.startswith("timing ")),
        "preflight": check,
        "build_preflight": build_check,
        "hard_guard": {
            "address_space_limit_bytes": limit,
            "timeout_s": cost["timeout_s"],
            "allocated_vector_bytes": preflight.allocation_budget(ny)["vector_bytes"],
            "timeout_reference_ny": TIMEOUT_REFERENCE_NY,
            "timeout_safety_factor": TIMEOUT_SAFETY_FACTOR,
            "timeout_base_s": TIMEOUT_BASE_S,
            "timeout_max_s": TIMEOUT_MAX_S,
        },
        "validation": validation,
    }


def run_pcg_reference(ny):
    counts = preflight.check_compute_allowed(ny)
    if ny > 128:
        raise ScaleError("pcg reference is capped at ny<=128 by the validated lot")
    if not PCG.is_file() or not os.access(PCG, os.X_OK):
        raise ScaleError(f"missing executable {PCG}")
    provenance(include_pcg=True)
    limit = max(HARD_ADDRESS_MIN_BYTES, 4 * preflight.allocation_budget(ny)["vector_bytes"]
                + HARD_ADDRESS_MIN_BYTES)
    with preflight.HeavyLock():
        check = preflight.preflight_memory(ny, allocated=True)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = execute_guarded(
                [str(PCG), "stencil", str(ny), str(MAX_ITERATIONS)], folder, "pcg",
                timeout=120.0, address_limit_bytes=limit,
            )
            err_text, err_cut = read_bounded(cost["stderr_path"], SMALL_STDERR_LIMIT)
            if err_cut:
                raise ScaleError("pcg stderr exceeded bounded limit")
            u, reaction, header = bench_pcg.parse_pcg_output(
                cost["stdout_path"], counts, mode="stencil")
            timing = bench_pcg.parse_pcg_timing(
                err_text, "stencil", ny, counts, header["iterations"])
            out_sha = sha256_file(cost["stdout_path"])
    mesh = bending.Mesh(ny)
    stress = bench_pcg.stress_from_u(mesh, u)
    evaluation = bending.evaluate(mesh, u, reaction, stress)
    loads = bending.loads(mesh)
    work = sum(value * u[2 * node + axis] for (node, axis), value in loads.items())
    support = bending.supports(mesh)
    fixed_nodes = {}
    for (node, axis), _ in support.items():
        fixed_nodes[(node, axis)] = reaction[2 * node + axis]
    # Add the stored reaction vector r = K u - f at every dof.
    sizes = counts["dofs"]
    force = [0.0] * sizes
    for (node, axis), value in loads.items():
        force[2 * node + axis] = value
    total = [force[i] + reaction[i] for i in range(sizes)]
    total_fx = math.fsum(total[0::2])
    total_fy = math.fsum(total[1::2])
    total_mz = math.fsum(
        x * total[2 * n + 1] - y * total[2 * n]
        for n, (x, y) in enumerate(mesh.nodes)
    )
    return {
        "counts": counts,
        "u": u,
        "reaction": reaction,
        "header": header,
        "timing": timing,
        "cost": cost,
        "evaluation": evaluation,
        "external_work_J": work,
        "support_reactions": fixed_nodes,
        "balance": {
            "total_fx_N": total_fx,
            "total_fy_N": total_fy,
            "total_mz_Nm": total_mz,
        },
        "stdout_sha256": out_sha,
        "preflight": check,
    }


def compare_with_pcg(scale_run, pcg_run):
    counts = scale_run["counts"]
    ny = counts["ny"]
    nx = counts["nx"]
    stride = nx + 1
    parsed = scale_run["parsed"]
    u = pcg_run["u"]
    reaction = pcg_run["reaction"]
    evaluation = pcg_run["evaluation"]
    expected_nodes = {
        "left_mid": (ny // 2) * stride,
        "right_mid": (ny // 2) * stride + nx,
        "left_bottom": 0,
        "right_top": ny * stride + nx,
        "center": (ny // 2) * stride + nx // 2,
    }
    witness_gaps = {}
    worst = 0.0
    for name, node in expected_nodes.items():
        item = parsed["witnesses"][name]
        dux = item["ux_m"] - u[2 * node]
        duy = item["uy_m"] - u[2 * node + 1]
        scale_u = max(abs(u[2 * node]), abs(u[2 * node + 1]), 1e-30)
        gap = max(abs(dux), abs(duy)) / scale_u
        witness_gaps[name] = {"abs_max": max(abs(dux), abs(duy)), "relative": gap}
        worst = max(worst, gap)
    mid = (ny // 2) * stride
    top = ny * stride
    reaction_gaps = {
        "rx_middle_N": abs(parsed["reaction"]["rx_middle_N"] - reaction[2 * mid]),
        "ry_middle_N": abs(parsed["reaction"]["ry_middle_N"] - reaction[2 * mid + 1]),
        "rx_top_N": abs(parsed["reaction"]["rx_top_N"] - reaction[2 * top]),
    }
    reaction_gap_scaled = max(reaction_gaps.values()) / TRACTION
    energy_work = {
        "strain_energy_relative_gap": abs(
            parsed["strain_energy_J"] - evaluation["strain_energy_J"]
        ) / max(abs(evaluation["strain_energy_J"]), 1e-300),
        "external_work_relative_gap": abs(
            parsed["external_work_J"] - pcg_run["external_work_J"]
        ) / max(abs(pcg_run["external_work_J"]), 1e-300),
    }
    balance_gaps = {
        "fx_abs_N": abs(parsed["balance"]["total_fx_N"]
                        - pcg_run["balance"]["total_fx_N"]),
        "fy_abs_N": abs(parsed["balance"]["total_fy_N"]
                        - pcg_run["balance"]["total_fy_N"]),
        "mz_abs_Nm": abs(parsed["balance"]["total_mz_Nm"]
                         - pcg_run["balance"]["total_mz_Nm"]),
    }
    balance_scaled = max(
        balance_gaps["fx_abs_N"] / TRACTION,
        balance_gaps["fy_abs_N"] / TRACTION,
        balance_gaps["mz_abs_Nm"] / bending.MOMENT,
    )
    residual_gaps = {
        "true_vs_pcg_header": abs(
            parsed["true_relative_residual"] - pcg_run["header"]["true_relative_residual"]
        ),
        "true_vs_pcg_oracle": abs(
            parsed["true_relative_residual"] - evaluation["true_relative_residual"]
        ),
        "iterations_equal": parsed["iterations"] == pcg_run["header"]["iterations"],
        "pcg_iterations": pcg_run["header"]["iterations"],
        "scale_iterations": parsed["iterations"],
    }
    checks = {
        "iterations_equal": residual_gaps["iterations_equal"],
        "witness_gap_tight": worst <= 1e-10,
        "reaction_gap_tight": reaction_gap_scaled <= 1e-10,
        "energy_gap_tight": energy_work["strain_energy_relative_gap"] <= 1e-10,
        "work_gap_tight": energy_work["external_work_relative_gap"] <= 1e-10,
        "balance_gap_tight": balance_scaled <= 1e-10,
        "true_residual_header_gap_tight": residual_gaps["true_vs_pcg_header"] <= 1e-12,
        "true_residual_oracle_gap_tight": residual_gaps["true_vs_pcg_oracle"] <= 1e-9,
    }
    return {
        "witness_gaps": witness_gaps,
        "witness_worst_relative_gap": worst,
        "reaction_gaps_N": reaction_gaps,
        "reaction_max_over_traction": reaction_gap_scaled,
        "energy_work_gaps": energy_work,
        "balance_gaps": balance_gaps,
        "balance_max_scaled": balance_scaled,
        "residual_gaps": residual_gaps,
        "checks": checks,
        "failures": [k for k, v in checks.items() if not v],
        "passed": all(checks.values()),
    }


def measure_compare(ny=128, repeats=1):
    if repeats < 1:
        raise ScaleError("repeats must be >= 1")
    prov = provenance(include_pcg=True)
    env = environment()
    scale_runs = []
    pcg_runs = []
    comparison = None
    for index in range(repeats):
        # Alternate order like the pcg campaign.
        if index % 2 == 0:
            scale_run = run_scale_case(ny, "stencil")
            pcg_run = run_pcg_reference(ny)
        else:
            pcg_run = run_pcg_reference(ny)
            scale_run = run_scale_case(ny, "stencil")
        comparison = compare_with_pcg(scale_run, pcg_run)
        scale_runs.append(scale_run)
        pcg_runs.append(pcg_run)
    scale_validation_ok = all(run["validation"]["passed"] for run in scale_runs)
    comparison_ok = all(
        compare_with_pcg(s, p)["passed"] for s, p in zip(scale_runs, pcg_runs)
    )
    determinism = len({run["stdout_sha256"] for run in scale_runs}) == 1
    failures = []
    if not scale_validation_ok:
        failures.append("scale validation failed")
    if not comparison_ok:
        failures.append("pcg comparison failed")
    if not determinism:
        failures.append("scale output changed across repetitions")
    last_scale = scale_runs[-1]
    last_pcg = pcg_runs[-1]
    report = {
        "schema": "catory-phase5-scale-v1",
        "kind": "compare-with-pcg",
        "case": {
            "name": "pure bending, plane stress, T3, exact pcg stencil",
            "ny": ny,
            **last_scale["counts"],
            "target": "recursive PCG_TARGET=5e-11",
            "accept": "PCG_ACCEPT=1e-10",
            "rounds": repeats,
        },
        "provenance": prov,
        "environment": {**env, "load_average_after": [round(v, 2) for v in os.getloadavg()]},
        "preflight": last_scale["preflight"],
        "build_preflight": last_scale["build_preflight"],
        "hard_guard": last_scale["hard_guard"],
        "scale": {
            "samples": [
                {**run["cost"], **run["timing"], "output_sha256": run["stdout_sha256"],
                 "hard_guard": run["hard_guard"]}
                for run in scale_runs
            ],
            "parsed_last": last_scale["parsed"],
            "passes_last": last_scale["timing"]["passes"],
            "validation_last": last_scale["validation"],
            "stdout_sha256_set": sorted({run["stdout_sha256"] for run in scale_runs}),
        },
        "pcg_reference": {
            "sample": {**last_pcg["cost"], **last_pcg["timing"],
                       "output_sha256": last_pcg["stdout_sha256"]},
            "header": last_pcg["header"],
            "oracle_true_relative_residual": last_pcg["evaluation"]["true_relative_residual"],
            "strain_energy_J": last_pcg["evaluation"]["strain_energy_J"],
            "external_work_J": last_pcg["external_work_J"],
            "support_reactions": {str(k): v for k, v in last_pcg["support_reactions"].items()},
            "balance": last_pcg["balance"],
        },
        "comparison": comparison,
        "determinism_stdout_sha_equal": determinism,
        "failures": failures,
        "passed": not failures,
    }
    return report


def measure_trial(ny=256, repeats=1, witness_analytic_tolerance=5e-3):
    if repeats < 1:
        raise ScaleError("repeats must be >= 1")
    prov = provenance(include_pcg=False)
    env = environment()
    runs = []
    for _ in range(repeats):
        run = run_scale_case(ny, "stencil")
        run["validation"] = validate_result(
            run["parsed"], run["counts"],
            witness_analytic_tolerance=witness_analytic_tolerance,
        )
        runs.append(run)
    determinism = len({run["stdout_sha256"] for run in runs}) == 1
    failures = []
    if not all(run["validation"]["passed"] for run in runs):
        failures.append("scale validation failed")
    if not determinism:
        failures.append("scale output changed across repetitions")
    last = runs[-1]
    report = {
        "schema": "catory-phase5-scale-v1",
        "kind": "trial",
        "case": {
            "name": "pure bending, plane stress, T3, exact pcg stencil",
            "ny": ny,
            **last["counts"],
            "target": "recursive PCG_TARGET=5e-11",
            "accept": "PCG_ACCEPT=1e-10",
            "rounds": repeats,
            "witness_analytic_tolerance": witness_analytic_tolerance,
        },
        "provenance": prov,
        "environment": {**env, "load_average_after": [round(v, 2) for v in os.getloadavg()]},
        "preflight": last["preflight"],
        "build_preflight": last["build_preflight"],
        "hard_guard": last["hard_guard"],
        "samples": [
            {**run["cost"], **run["timing"], "output_sha256": run["stdout_sha256"],
             "hard_guard": run["hard_guard"]}
            for run in runs
        ],
        "parsed_last": last["parsed"],
        "passes_last": last["timing"]["passes"],
        "validation_last": last["validation"],
        "determinism_stdout_sha_equal": determinism,
        "failures": failures,
        "passed": not failures,
    }
    return report


def measure_dry(ny=1582, baseline_report=None):
    counts = preflight.counts(ny)
    if ny > preflight.DRY_MAX_NY:
        raise ScaleError("dry ny above DRY_MAX_NY")
    if not SCALE.is_file() or not os.access(SCALE, os.X_OK):
        raise ScaleError(f"missing executable {SCALE}")
    limit = hard_address_limit(ny, allocated=False)
    with preflight.HeavyLock():
        check = preflight.preflight_memory(ny, allocated=False)
        build_check = preflight.preflight_build()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = execute_guarded(
                [str(SCALE), "dry", str(ny)], folder, "dry",
                timeout=10.0, address_limit_bytes=limit,
            )
            out_text, out_cut = read_bounded(cost["stdout_path"], SCALE_OUTPUT_LIMIT)
            if out_cut:
                raise ScaleError("dry stdout exceeded bound")
            err_text, err_cut = read_bounded(cost["stderr_path"], SMALL_STDERR_LIMIT)
            if err_cut:
                raise ScaleError("dry stderr exceeded bound")
    if err_text.strip():
        raise ScaleError(f"unexpected dry stderr: {err_text.strip()[:200]}")
    parsed = parse_dry_output(out_text, ny)
    budget = preflight.allocation_budget(ny)
    available = check["effective_available_bytes"]
    guard_below_projection = limit < parsed["vector_bytes"]
    projection = None
    if baseline_report is not None:
        base = json.loads(Path(baseline_report).read_text())
        base_case = base["case"]
        base_ny = base_case["ny"]
        base_dofs = base_case["dofs"]
        if "samples" in base:
            sample = base["samples"][0]
        else:
            sample = base["scale"]["samples"][0]
        base_iterations = sample["iterations"]
        base_solve_ns = sample["solve_ns"]
        per_iter_dof_ns = base_solve_ns / (base_iterations * base_dofs)
        iter_ny = base_iterations * ny / base_ny
        iter_dofs = base_iterations * counts["dofs"] / base_dofs
        projection = {
            "baseline_report": str(baseline_report),
            "baseline_ny": base_ny,
            "baseline_dofs": base_dofs,
            "baseline_iterations": base_iterations,
            "baseline_solve_ns": base_solve_ns,
            "ns_per_iteration_dof": per_iter_dof_ns,
            "iterations_linear_ny": iter_ny,
            "iterations_linear_dofs": iter_dofs,
            "solve_s_linear_ny": per_iter_dof_ns * iter_ny * counts["dofs"] / 1e9,
            "solve_s_linear_dofs": per_iter_dof_ns * iter_dofs * counts["dofs"] / 1e9,
            "note": "projection from one measured smaller case; dry mode runs no solve",
        }
    checks = {
        "dry_only_no_vectors": parsed["dry_only"],
        "compute_cap_unchanged": parsed["compute_cap_ny"] == preflight.COMPUTE_MAX_NY,
        "vector_budget_matches": parsed["vector_bytes"] == budget["vector_bytes"],
        "required_budget_matches": parsed["required_bytes"] == budget["required_bytes"],
        "hard_guard_below_projected_vectors": guard_below_projection,
        "projected_required_fits_current_available": parsed["required_bytes"] <= available,
        "zero_large_allocation_under_small_guard": True,
    }
    failures = [k for k, v in checks.items() if not v]
    return {
        "schema": "catory-phase5-scale-v1",
        "kind": "dry-budget",
        "case": {
            "name": "pure bending, plane stress, T3, dry projected 10M target",
            "ny": ny,
            **counts,
            "dry_only": True,
            "no_solve_run": True,
            "compute_cap_ny": preflight.COMPUTE_MAX_NY,
        },
        "provenance": provenance(include_pcg=False),
        "environment": {**environment(), "load_average_after": [round(v, 2) for v in os.getloadavg()]},
        "preflight": check,
        "build_preflight": build_check,
        "hard_guard": {
            "address_space_limit_bytes": limit,
            "timeout_s": cost["timeout_s"],
            "below_projected_vector_bytes": guard_below_projection,
        },
        "cost": cost,
        "parsed_dry_output": parsed,
        "budget_model": {
            "vectors": preflight.VECTOR_COUNT,
            "vector_bytes": budget["vector_bytes"],
            "base_bytes": preflight.BASE_BYTES,
            "safety_factor": preflight.SAFETY_FACTOR,
            "reserve_bytes": preflight.RESERVE_BYTES,
            "required_bytes": budget["required_bytes"],
            "required_MiB": budget["required_MiB"],
            "effective_available_bytes": available,
            "available_over_required": available / budget["required_bytes"],
            "swap_excluded": True,
        },
        "projection": projection,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compare-pcg", action="store_true")
    parser.add_argument("--dry-ny", type=int)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--witness-analytic-tolerance", type=float, default=5e-3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"refusing to overwrite existing report {args.out}")
    try:
        if args.dry_ny is not None:
            report = measure_dry(args.dry_ny, baseline_report=args.baseline_report)
        elif args.compare_pcg:
            if args.ny > 128:
                parser.error("--compare-pcg requires ny <= 128")
            report = measure_compare(args.ny, args.repeat)
        else:
            report = measure_trial(
                args.ny, args.repeat, args.witness_analytic_tolerance)
    except HarnessInterrupted as error:
        print(f"bench_scale: {error}", file=sys.stderr)
        return 128 + error.signum
    except (ScaleError, preflight.PreflightError) as error:
        print(f"bench_scale: {error}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(
        f"report={args.out} kind={report['kind']} passed={report['passed']} "
        f"bytes={len(text)} sha256={sha256_file(args.out)}",
        file=sys.stderr,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
