#!/usr/bin/env python3
"""Compare the isolated six-vector paired prototype with the frozen scale witness.

Standard library only.  Every heavy process holds /tmp/catory-heavy.lock with a
strict host + all-ancestor cgroup preflight (swap excluded), a hard RLIMIT_AS
guard and a bounded wall deadline.  The five-vector scale witness binary is
pinned by SHA-256 and never rebuilt or modified here.  Only
perf/phase5/precision/ files are written.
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
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PHASE5 / "pcg"))
sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import precision_preflight as preflight  # noqa: E402

# Import the frozen witness harness read-only (no scale file is written).
sys.path.insert(0, str(PHASE5 / "scale"))
import bench_scale as witness_harness  # noqa: E402
import bending  # noqa: E402
import gen_precision  # noqa: E402
import gen_scale as witness_gen  # noqa: E402
import diagnostic_1024 as diagnostic_1024  # noqa: E402

PRECISION = HERE / "build" / "precision"
GENERATED_SOURCE = HERE / "build" / "gen" / "src" / "main.blood"
PCG_SOURCE = PHASE5 / "pcg" / "src" / "main.blood"
PCG_SOURCE_SHA256 = "5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025"
PRECISION_TAIL = HERE / "src" / "precision_tail.blood"
PRECISION_GENERATED_SOURCE_SHA256 = (
    "b102d373b113d9b5cba4dd3c65c3abbafc3b54311b9327577f9b088ffbeef417")
PRECISION_BINARY_SHA256 = (
    "3514f2a62ed16f02c8ef90ce694988122d1aa8ce609435de4e06bb311f7d8450")
WITNESS = PHASE5 / "scale" / "build" / "scale"
WITNESS_SHA256 = "fde77637556c36ec011e98a9d22ed53f538682d3d6d628046700a4b39b24d561"
WITNESS_SOURCE = PHASE5 / "scale" / "build" / "gen" / "src" / "main.blood"
WITNESS_SOURCE_SHA256 = "97309d882195c1c0ab6ec1113ef1b3bd65dda3caf16ff83a5bcba7dde0562e84"
WITNESS_TAIL = PHASE5 / "scale" / "src" / "command_tail.blood"
ARCHIVED_WITNESS_REPORT = (
    PHASE5 / "scale" / "results" / "ny1024-trial-traced.json")
ARCHIVED_WITNESS_REPORT_SHA256 = (
    "a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10")
ARCHIVED_WITNESS_REPORT_RELATIVE = "../scale/results/ny1024-trial-traced.json"
ARCHIVED_WITNESS_REPORT_LIMIT = 4 * 1024 * 1024
IMPORTED_MODULE_PATHS = {
    "perf/phase5/scale/bench_scale.py": PHASE5 / "scale" / "bench_scale.py",
    "perf/phase5/scale/scale_preflight.py": (
        PHASE5 / "scale" / "scale_preflight.py"),
    "perf/phase5/scale/gen_scale.py": PHASE5 / "scale" / "gen_scale.py",
    "plane/validation/bending.py": (
        REPOSITORY / "plane" / "validation" / "bending.py"),
    "perf/phase5/bench.py": PHASE5 / "bench.py",
    "perf/phase5/pcg/bench_pcg.py": PHASE5 / "pcg" / "bench_pcg.py",
}
IMPORTED_MODULE_EXPECTED_SHA256 = {
    "perf/phase5/scale/bench_scale.py": (
        "805e5c72b40753436207d929d85283eb1799b33c56f1809b0192d62955febde1"),
    "perf/phase5/scale/scale_preflight.py": (
        "438a5980e9b193f4761032d75699bc113ce71f390c442777751912df92f12f3a"),
    "perf/phase5/scale/gen_scale.py": (
        "077a826b917547400295a898ed80cbe7918ad81344e83f6371d8ee2503346e2a"),
    "plane/validation/bending.py": (
        "7b0763ade4366115f7545fadeaaf7832c241a024db25d974a136c10eadec8bc0"),
    "perf/phase5/bench.py": (
        "77d0adf17266c42cff5d167b6bc4cd8024872e54666cc4d792115de68ded10c9"),
    "perf/phase5/pcg/bench_pcg.py": (
        "ea53cc5e91cc9fae8b34116fa9cfe9eeb7e7c9fcc845853168e5d858c318879a"),
}
GIT_MODIFIED_FILES_LIMIT = 64
DIAGNOSTIC_1024_NY = 1024
DIAGNOSTIC_1024_MODE = "diagnostic-1024"
DIAGNOSTIC_1024_KIND = (
    "prototype-only-ny1024-vs-archived-scale-witness-diagnostic")
STANDARD_COMPARE_MAX_NY = preflight.STANDARD_COMPARE_MAX_NY
PCG_TARGET = 5e-11
PCG_ACCEPT = 1e-10
ORACLE_ABS_TOLERANCE = 2e-16
WITNESS_ANALYTIC_TOLERANCE = 5e-3
WITNESS_ANALYTIC_REQUIRED_NY = 512
MAX_ITERATIONS = 1_000_000
TRACTION = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4.0
HARD_ADDRESS_MIN_BYTES = 256 * 1024 * 1024
SCALE_OUTPUT_LIMIT = 65536
EXPORT_OUTPUT_LIMIT = 2 * 1024 * 1024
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
    r"true_relative_residual_paired=([-+0-9.eE]+) "
    r"true_relative_residual_rounded=([-+0-9.eE]+) "
    r"residual_difference_relative=([-+0-9.eE]+) "
    r"best_true_relative_residual=([-+0-9.eE]+) "
    r"status=(restart|accept|not_converged|stagnated)$"
)
TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) free=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual_paired=([-+0-9.eE]+) "
    r"true_relative_residual_rounded=([-+0-9.eE]+) "
    r"residual_difference_relative=([-+0-9.eE]+) "
    r"setup_ns=([0-9]+) assembly_ns=([0-9]+) solve_ns=([0-9]+) "
    r"residual_ns=([0-9]+) write_ns=([0-9]+) total_ns=([0-9]+)$"
)

class PrecisionError(RuntimeError):
    """Refused case, invalid output, failed guard, or failed check."""

class HarnessInterrupted(PrecisionError):
    def __init__(self, signum):
        self.signum = int(signum)
        super().__init__(f"interrupted by signal {self.signum}")

class WitnessValidationError(PrecisionError):
    """The witness completed but its complete validation (including ny>=512
    analytic acceptance) failed before any prototype launch."""


class ArchivedWitnessError(PrecisionError):
    """The archived scale witness report is missing, malformed or has a wrong SHA."""


class ImportedModuleError(PrecisionError):
    """An imported harness or validation module is missing or has a wrong SHA."""


class SignalGuard:
    """Convert SIGINT/SIGTERM/SIGHUP into HarnessInterrupted around a run."""

    SIGNALS = tuple(
        value for value in (
            getattr(signal, "SIGINT", None),
            getattr(signal, "SIGTERM", None),
            getattr(signal, "SIGHUP", None),
        ) if value is not None
    )

    def __init__(self):
        self._main_thread = threading.current_thread() is threading.main_thread()
        self._old_handlers = {}

    def _on_signal(self, signum, _frame):
        raise HarnessInterrupted(signum)

    def __enter__(self):
        if self._main_thread:
            for signum in self.SIGNALS:
                self._old_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self._on_signal)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._main_thread:
            for signum, handler in self._old_handlers.items():
                signal.signal(signum, handler)
            self._old_handlers.clear()
        return False

class BlockedSignals:
    """Block SignalGuard signals around reservations and final report writes."""

    def __enter__(self):
        self._old_mask = None
        if (threading.current_thread() is threading.main_thread()
                and hasattr(signal, "pthread_sigmask")):
            self._old_mask = signal.pthread_sigmask(
                signal.SIG_BLOCK, set(SignalGuard.SIGNALS))
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._old_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, self._old_mask)
        return False


class ExclusiveOutput:
    """Reserve and write a report path with real O_CREAT|O_EXCL semantics."""

    def __init__(self, path):
        self.path = Path(path)
        self._fd = None
        self._committed = False
        self._written_size = None

    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        try:
            self._fd = os.open(self.path, flags, 0o644)
        except FileExistsError as error:
            raise PrecisionError(
                f"refusing to overwrite existing report {self.path}") from error
        except OSError as error:
            raise PrecisionError(
                f"cannot create report {self.path}: {error}") from error
        return self

    def write(self, text):
        if self._fd is None:
            raise PrecisionError("report output is not open")
        data = text.encode("utf-8")
        try:
            view = memoryview(data)
            while view:
                written = os.write(self._fd, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
            os.fsync(self._fd)
            os.close(self._fd)
        except BaseException:
            self.abort()
            raise
        self._fd = None
        self._committed = True
        self._written_size = len(data)

    def abort(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if not self._committed:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

def case_timeout(ny):
    counts = preflight.counts(ny)
    projected = (
        TIMEOUT_REFERENCE_SOLVE_S
        * (ny / TIMEOUT_REFERENCE_NY)
        * (counts["dofs"] / TIMEOUT_REFERENCE_DOFS)
    )
    return round(min(TIMEOUT_MAX_S,
                     max(TIMEOUT_BASE_S,
                         TIMEOUT_BASE_S + TIMEOUT_SAFETY_FACTOR * projected)), 3)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finite_or_none(value):
    """Keep a JSON-safe value: non-finite computed floats become null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def hard_address_limit(ny):
    c = preflight.counts(ny)
    vector_bytes = preflight.VECTOR_COUNT * 8 * c["dofs"]
    return max(HARD_ADDRESS_MIN_BYTES, 4 * vector_bytes + HARD_ADDRESS_MIN_BYTES)

def read_bounded(path, limit=SMALL_STDERR_LIMIT):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def _absent_stream_evidence(limit):
    return {
        "present": False,
        "text": None,
        "bytes": None,
        "captured_bytes": 0,
        "limit_bytes": int(limit),
        "truncated": False,
        "sha256": None,
    }


def _capture_stream_evidence(path, limit):
    """Capture bounded text, truncation flag, byte size and full SHA-256."""
    limit = int(limit)
    try:
        digest = hashlib.sha256()
        head = bytearray()
        total_bytes = 0
        with open(path, "rb") as stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                total_bytes += len(chunk)
                remaining = limit - len(head)
                if remaining > 0:
                    head.extend(chunk[:remaining])
    except OSError:
        return _absent_stream_evidence(limit), ""
    text = bytes(head).decode("utf-8", "replace")
    return {
        "present": True,
        "text": text,
        "bytes": total_bytes,
        "captured_bytes": len(head),
        "limit_bytes": limit,
        "truncated": total_bytes > limit,
        "sha256": digest.hexdigest(),
    }, text


def _try_read_partial_cost(time_path, out_path, err_path, limit, timeout_s):
    """Best-effort GNU time recovery if prec.time was written before failure."""
    try:
        stats_text, stats_cut = read_bounded(time_path, 4096)
    except OSError:
        return None
    if stats_cut:
        return None
    lines = [line.strip() for line in stats_text.splitlines() if line.strip()]
    if not lines:
        return None
    fields = lines[-1].split()
    if len(fields) != 4:
        return None
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss_kib = int(fields[3])
    except ValueError:
        return None
    if not all(math.isfinite(v) and v >= 0 for v in (wall, user, system)) or rss_kib < 0:
        return None
    return {
        "stdout_path": str(out_path),
        "stderr_path": str(err_path),
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss_kib,
        "peak_rss_MiB": round(rss_kib / 1024, 1),
        "address_space_limit_bytes": limit,
        "timeout_s": timeout_s,
        "partial_from_time_file": True,
    }


def _extract_exit_code(error):
    match = re.search(r"\bexit\s+(-?[0-9]+)\b", str(error))
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _build_hard_guard(ny, limit, budget, timeout_s):
    return {
        "address_space_limit_bytes": limit,
        "timeout_s": timeout_s,
        "vector_count": preflight.VECTOR_COUNT,
        "allocated_vector_bytes": budget["vector_bytes"],
        "estimated_peak_bytes": budget["estimated_peak_bytes"],
        "required_bytes": budget["required_bytes"],
        "safety_factor": budget["safety_factor"],
        "reserve_bytes": budget["reserve_bytes"],
        "timeout_reference_ny": TIMEOUT_REFERENCE_NY,
        "timeout_safety_factor": TIMEOUT_SAFETY_FACTOR,
        "timeout_base_s": TIMEOUT_BASE_S,
        "timeout_max_s": TIMEOUT_MAX_S,
    }


def _build_failure_evidence(error, *, stage, stdout, stderr, preflight_check,
                            build_preflight, hard_guard, cost,
                            exit_code=None):
    kind = classify_prototype_failure(error)
    signum = failure_signal(error)
    if exit_code is None:
        if cost is not None and not cost.get("partial_from_time_file"):
            exit_code = 0
        else:
            exit_code = _extract_exit_code(error)
    if signum is not None:
        status = "signal"
    elif kind == "timeout":
        status = "timeout"
    elif kind == "preflight":
        status = "preflight_refused"
    elif stage in ("stdout_limit", "stderr_limit"):
        status = stage
    elif stage == "parse_output_or_timing":
        status = "output_invalid"
    elif exit_code is not None and exit_code != 0:
        status = f"exit_{exit_code}"
    else:
        status = kind
    return {
        "stage": stage,
        "status": status,
        "exit_code": exit_code,
        "signal": signum,
        "stdout": stdout,
        "stderr": stderr,
        "preflight": preflight_check,
        "build_preflight": build_preflight,
        "hard_guard": hard_guard,
        "cost": cost,
    }


def _attach_failure_evidence(error, evidence):
    try:
        setattr(error, "precision_evidence", evidence)
    except (AttributeError, TypeError):
        pass
    return error

def parse_precision_output(text, counts, mode):
    lines = [line.rstrip("\n") for line in text.splitlines() if line.strip()]
    expected_compact = 10
    if mode == "export":
        if len(lines) != expected_compact + counts["nodes"]:
            raise PrecisionError(
                f"export output must have 10+{counts['nodes']} lines, got {len(lines)}")
    elif len(lines) != expected_compact:
        raise PrecisionError(f"precision output must have exactly 10 lines, got {len(lines)}")

    fields = lines[0].split()
    if len(fields) != 14 or fields[:2] != ["#", "p5prec"] or fields[2] != "mode":
        raise PrecisionError("malformed precision header")
    if (fields[4], fields[6], fields[8], fields[10], fields[12]) != (
            "ny", "nodes", "elements", "dofs", "free"):
        raise PrecisionError("malformed precision header keys")
    try:
        header = {
            "mode": fields[3], "ny": int(fields[5]), "nodes": int(fields[7]),
            "elements": int(fields[9]), "dofs": int(fields[11]),
            "free": int(fields[13]),
        }
    except ValueError as error:
        raise PrecisionError("malformed precision header integer") from error
    if header["mode"] != mode or header["ny"] != counts["ny"]:
        raise PrecisionError("precision header mode/ny mismatch")
    for key in ("nodes", "elements", "dofs"):
        if header[key] != counts[key]:
            raise PrecisionError(f"precision header {key} mismatch")
    if header["free"] != counts["free_dofs"]:
        raise PrecisionError("precision header free dof mismatch")

    def float_field(parts, index, what):
        try:
            value = float(parts[index])
        except (IndexError, ValueError) as error:
            raise PrecisionError(f"malformed {what} value") from error
        if not math.isfinite(value):
            raise PrecisionError(f"non-finite {what}")
        return value

    residual_fields = lines[1].split()
    if (len(residual_fields) != 11 or residual_fields[0] != "residual"
            or residual_fields[1] != "iterations"
            or residual_fields[3] != "reported_relative_residual"
            or residual_fields[5] != "true_relative_residual_paired"
            or residual_fields[7] != "true_relative_residual_rounded"
            or residual_fields[9] != "residual_difference_relative"):
        raise PrecisionError("malformed residual line")
    try:
        iterations = int(residual_fields[2])
    except ValueError as error:
        raise PrecisionError("malformed iteration count") from error
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise PrecisionError("iteration count outside bounds")
    residual = {
        "iterations": iterations,
        "reported_relative_residual": float_field(residual_fields, 4, "reported residual"),
        "true_relative_residual_paired": float_field(residual_fields, 6, "paired residual"),
        "true_relative_residual_rounded": float_field(residual_fields, 8, "rounded residual"),
        "residual_difference_relative": float_field(residual_fields, 10, "residual difference"),
    }

    energy_fields = lines[2].split()
    if (len(energy_fields) != 7 or energy_fields[0] != "energy"
            or energy_fields[1] != "external_work_J"
            or energy_fields[3] != "strain_energy_J"
            or energy_fields[5] != "strain_energy_over_exact"):
        raise PrecisionError("malformed energy line")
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
        raise PrecisionError("malformed reaction line")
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
        raise PrecisionError("malformed balance line")
    balance = {
        "total_fx_N": float_field(balance_fields, 2, "balance fx"),
        "total_fy_N": float_field(balance_fields, 4, "balance fy"),
        "total_mz_Nm": float_field(balance_fields, 6, "balance mz"),
    }

    nx, ny = counts["nx"], counts["ny"]
    stride = nx + 1
    expected_witnesses = {
        "left_mid": (ny // 2) * stride,
        "right_mid": (ny // 2) * stride + nx,
        "left_bottom": 0,
        "right_top": ny * stride + nx,
        "center": (ny // 2) * stride + nx // 2,
    }
    witnesses = {}
    for line in lines[5:10]:
        parts = line.split()
        if (len(parts) != 12 or parts[0] != "witness" or parts[2] != "node"
                or parts[4] != "x_m" or parts[6] != "y_m"
                or parts[8] != "ux_m" or parts[10] != "uy_m"):
            raise PrecisionError(f"malformed witness line: {line[:80]!r}")
        name = parts[1]
        try:
            node = int(parts[3])
        except ValueError as error:
            raise PrecisionError("malformed witness node") from error
        expected_node = expected_witnesses.get(name)
        if expected_node is None or name in witnesses or node != expected_node:
            raise PrecisionError(f"unexpected, duplicate or wrong witness {name!r}")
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
            raise PrecisionError(f"witness {name} coordinates disagree with mesh")
        witnesses[name] = item
    if set(witnesses) != set(expected_witnesses):
        raise PrecisionError("missing witness point")

    parsed = {
        "header": header, **residual, **energy,
        "reaction": reaction, "balance": balance, "witnesses": witnesses,
    }
    if mode == "export":
        pairs = []
        for expected_id, line in enumerate(lines[10:], 1):
            parts = line.split()
            if (len(parts) != 11 or parts[0] != "pair" or parts[1] != "node"
                    or parts[3] != "ux_hi" or parts[5] != "ux_lo"
                    or parts[7] != "uy_hi" or parts[9] != "uy_lo"):
                raise PrecisionError(f"malformed pair export line {expected_id}")
            try:
                node_id = int(parts[2])
            except ValueError as error:
                raise PrecisionError("malformed pair node id") from error
            if node_id != expected_id:
                raise PrecisionError("pair export node ids are not sequential")
            pairs.append((
                float_field(parts, 4, "ux_hi"), float_field(parts, 6, "ux_lo"),
                float_field(parts, 8, "uy_hi"), float_field(parts, 10, "uy_lo"),
            ))
        parsed["pair_export"] = pairs
    return parsed

def parse_precision_timing(stderr_text, mode, ny, counts, iterations):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    pass_lines = [line for line in lines if line.startswith("pass ")]
    other = [line for line in lines
             if not line.startswith("timing ") and not line.startswith("pass ")]
    if len(timing) != 1 or other:
        raise PrecisionError("unexpected precision stderr output")
    if not pass_lines:
        raise PrecisionError("missing precision pass trace")
    passes = []
    running_total = 0
    best_seen = None
    for expected_index, line in enumerate(pass_lines, 1):
        match = PASS_RE.match(line)
        if not match:
            raise PrecisionError("malformed precision pass trace line")
        try:
            index = int(match.group(1))
            pass_iterations = int(match.group(2))
            pass_total = int(match.group(3))
            reported = float(match.group(4))
            paired = float(match.group(5))
            rounded = float(match.group(6))
            diff = float(match.group(7))
            best = float(match.group(8))
        except ValueError as error:
            raise PrecisionError("malformed precision pass trace value") from error
        status = match.group(9)
        if index != expected_index or pass_iterations < 1:
            raise PrecisionError("precision pass index/iterations invalid")
        if pass_total != running_total + pass_iterations:
            raise PrecisionError("precision pass iteration totals disagree")
        running_total = pass_total
        if not all(math.isfinite(v) and v >= 0.0
                   for v in (reported, paired, rounded, diff, best)):
            raise PrecisionError("non-finite precision pass residual")
        if best_seen is None:
            if best != paired:
                raise PrecisionError("precision pass best invalid at first pass")
        else:
            if best != min(best_seen, paired):
                raise PrecisionError("precision pass best disagrees")
        best_seen = best
        if expected_index < len(pass_lines):
            if status != "restart":
                raise PrecisionError("non-final precision pass must restart")
            if paired <= PCG_ACCEPT:
                raise PrecisionError("precision pass restarted below acceptance")
        else:
            if status != "accept":
                raise PrecisionError("final precision pass must be accepted")
        passes.append({
            "index": index, "pass_iterations": pass_iterations,
            "total_iterations": pass_total, "reported_relative_residual": reported,
            "true_relative_residual_paired": paired,
            "true_relative_residual_rounded": rounded,
            "residual_difference_relative": diff,
            "best_true_relative_residual": best, "status": status,
        })
    if running_total != iterations:
        raise PrecisionError("precision pass totals disagree with iterations")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise PrecisionError("malformed precision timing line")
    ints = [int(match.group(i)) for i in (2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17)]
    got_ny, nodes, elements, dofs, free, got_iter = ints[:6]
    reported = float(match.group(8))
    paired = float(match.group(9))
    rounded = float(match.group(10))
    diff = float(match.group(11))
    if (match.group(1), got_ny, nodes, elements, dofs, free, got_iter) != (
            mode, ny, counts["nodes"], counts["elements"], counts["dofs"],
            counts["free_dofs"], iterations):
        raise PrecisionError("precision timing line disagrees with header/counts")
    if not all(math.isfinite(v) for v in (reported, paired, rounded, diff)):
        raise PrecisionError("non-finite timing residual")
    last = passes[-1]
    if (last["true_relative_residual_paired"] != paired
            or last["true_relative_residual_rounded"] != rounded
            or last["residual_difference_relative"] != diff
            or last["reported_relative_residual"] != reported):
        raise PrecisionError("final precision trace disagrees with timing line")
    names = ("setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns", "total_ns")
    result = {
        "mode": match.group(1), "ny": got_ny, "nodes": nodes, "elements": elements,
        "dofs": dofs, "free": free, "iterations": got_iter,
        "reported_relative_residual": reported,
        "true_relative_residual_paired": paired,
        "true_relative_residual_rounded": rounded,
        "residual_difference_relative": diff,
        "passes": passes,
    }
    for name, value in zip(names, ints[6:]):
        if value < 0:
            raise PrecisionError(f"negative timing field {name}")
        result[name] = value
    if sum(result[name] for name in names[:-1]) > result["total_ns"]:
        raise PrecisionError("phase times exceed total_ns")
    return result

def witness_analytic_required(ny):
    """ny>=512 is the prepared protocol where 5e-3 is an acceptance criterion."""
    return ny >= WITNESS_ANALYTIC_REQUIRED_NY


def analytic_gap_within_tolerance(gap, tolerance):
    """Finite, non-negative relative gap within a finite tolerance (inclusive)."""
    return (isinstance(gap, (int, float)) and math.isfinite(gap)
            and math.isfinite(tolerance) and 0.0 <= gap <= tolerance)


def witness_analytic_report(parsed, counts,
                            *, tolerance=WITNESS_ANALYTIC_TOLERANCE):
    """Expose and, at ny>=512, enforce the analytic witness gap.

    The five fixed witness points compare the discrete T3 solution with the
    analytic bending field.  At coarse meshes (ny<=256) the corner/edge
    discretization error exceeds 5e-3 (mesh convergence, not a solver
    failure), so the status is informational there.  At ny>=512 the finite
    gap must be <= 5e-3 for both variants and is part of acceptance.
    Computed gaps that overflow or are non-finite from finite extreme input
    are recorded as null (never serialized as Infinity) while the witness
    itself stays preserved in the report.
    """
    if tolerance is None:
        tolerance = WITNESS_ANALYTIC_TOLERANCE
    ny, nx = counts["ny"], counts["nx"]
    required = witness_analytic_required(ny)
    rows_cols = {
        "left_mid": (ny // 2, 0), "right_mid": (ny // 2, nx),
        "left_bottom": (0, 0), "right_top": (ny, nx),
        "center": (ny // 2, nx // 2),
    }
    w = parsed["witnesses"]
    points = {}
    worst = 0.0
    finite = True
    for name, (row, col) in rows_cols.items():
        x = bending.LENGTH * col / nx
        y = bending.HEIGHT * (row / ny - 0.5)
        ux, uy = bending.exact_u(x, y)
        item = w[name]
        scale = max(abs(ux), abs(uy), 1e-12)
        gap_x = abs(item["ux_m"] - ux) / scale
        gap_y = abs(item["uy_m"] - uy) / scale
        gap = max(gap_x, gap_y)
        point_finite = (math.isfinite(gap_x) and math.isfinite(gap_y)
                        and math.isfinite(gap))
        if not point_finite:
            finite = False
        else:
            worst = max(worst, gap)
        points[name] = {
            "analytic_ux_m": finite_or_none(ux),
            "analytic_uy_m": finite_or_none(uy),
            "gap_ux": finite_or_none(gap_x),
            "gap_uy": finite_or_none(gap_y),
            "relative_gap": finite_or_none(gap),
        }
    finite = finite and math.isfinite(worst)
    max_relative_gap = finite_or_none(worst) if finite else None
    gap_for_check = worst if finite else math.inf
    within = finite and analytic_gap_within_tolerance(gap_for_check, tolerance)
    if not finite:
        status = "non_finite_gap"
    elif within:
        status = "within_tolerance"
    else:
        status = "above_tolerance_discrete_convergence"
    criterion = ("required_acceptance_finite_relative_gap"
                 if required else
                 "informational_only_discrete_mesh_convergence")
    return {
        "max_relative_gap": max_relative_gap,
        "finite": finite,
        "required_for_acceptance": required,
        "tolerance_enforced": required,
        "tolerance": tolerance,
        "within_tolerance": within,
        "status": status,
        "criterion": criterion,
        "points": points,
    }


def validate_precision_result(parsed, counts,
                              *, witness_analytic_tolerance=WITNESS_ANALYTIC_TOLERANCE):
    checks = {}
    ny = counts["ny"]
    reported = parsed["reported_relative_residual"]
    paired = parsed["true_relative_residual_paired"]
    rounded = parsed["true_relative_residual_rounded"]
    diff = parsed["residual_difference_relative"]
    checks["iterations_positive"] = parsed["iterations"] >= 1
    checks["reported_residual_within_accept"] = (
        math.isfinite(reported) and 0.0 <= reported <= PCG_ACCEPT)
    checks["paired_residual_within_accept"] = (
        math.isfinite(paired) and 0.0 <= paired <= PCG_ACCEPT)
    checks["rounded_residual_within_accept"] = (
        math.isfinite(rounded) and 0.0 <= rounded <= PCG_ACCEPT)
    checks["residual_difference_finite_nonnegative"] = (
        math.isfinite(diff) and diff >= 0.0)
    reaction = parsed["reaction"]
    checks["support_reaction_middle_x"] = (
        abs(reaction["rx_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL)
    checks["support_reaction_middle_y"] = (
        abs(reaction["ry_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL)
    checks["support_reaction_top_x"] = (
        abs(reaction["rx_top_N"]) / TRACTION <= bending.MAX_RESIDUAL)
    balance = parsed["balance"]
    checks["balance_fx"] = abs(balance["total_fx_N"]) / TRACTION <= bending.MAX_RESIDUAL
    checks["balance_fy"] = abs(balance["total_fy_N"]) / TRACTION <= bending.MAX_RESIDUAL
    checks["balance_mz"] = abs(balance["total_mz_Nm"]) / bending.MOMENT <= bending.MAX_RESIDUAL
    work = parsed["external_work_J"]
    energy = parsed["strain_energy_J"]
    ratio = parsed["strain_energy_over_exact"]
    checks["work_positive"] = math.isfinite(work) and work > 0.0
    checks["energy_positive"] = math.isfinite(energy) and energy > 0.0
    checks["work_equals_twice_energy"] = (
        work > 0.0 and abs(work - 2.0 * energy) / work <= 1e-8)
    checks["energy_not_above_exact"] = (
        math.isfinite(ratio) and 0.0 < ratio <= 1.0 + bending.MAX_RESIDUAL)
    checks["energy_ratio_matches_values"] = (
        energy > 0.0 and abs(ratio - energy / bending.ENERGY)
        / max(abs(ratio), 1e-300) <= 1e-12)
    checks["energy_ratio_reasonable"] = ratio >= 0.99 if ny >= 128 else True
    w = parsed["witnesses"]
    checks["fixed_witness_middle_exact_zero"] = (
        w["left_mid"]["ux_m"] == 0.0 and w["left_mid"]["uy_m"] == 0.0)
    analytic = witness_analytic_report(
        parsed, counts, tolerance=witness_analytic_tolerance)
    if analytic["required_for_acceptance"]:
        checks["witness_analytic_within_tolerance"] = (
            analytic["finite"] and analytic["within_tolerance"])
    failures = [name for name, ok in checks.items() if not ok]
    return {
        "checks": checks, "failures": failures, "passed": not failures,
        "witness_analytic": analytic,
        "witness_analytic_max_relative_gap": analytic["max_relative_gap"],
        "witness_analytic_finite": analytic["finite"],
        "witness_analytic_required_for_acceptance": analytic[
            "required_for_acceptance"],
        "paired_over_rounded_ratio": finite_or_none(
            paired / rounded if rounded > 0.0 else None),
        "sqrt_square_difference_indicator": finite_or_none(
            math.sqrt(abs(rounded * rounded - paired * paired))),
    }

def _require_pinned_file(path, expected_sha, label):
    if not path.is_file():
        raise PrecisionError(f"missing {label} {path}")
    actual = sha256_file(path)
    if actual != expected_sha:
        raise PrecisionError(
            f"{label} SHA-256 mismatch: {actual} != {expected_sha}; refusing stale artifact")
    return actual


def _read_archived_witness_bytes(path=None):
    path = Path(ARCHIVED_WITNESS_REPORT if path is None else path)
    try:
        with open(path, "rb") as stream:
            data = stream.read(ARCHIVED_WITNESS_REPORT_LIMIT + 1)
    except OSError as error:
        raise ArchivedWitnessError(
            f"cannot read archived witness report {path}: {error}") from error
    if len(data) > ARCHIVED_WITNESS_REPORT_LIMIT:
        raise ArchivedWitnessError(
            "archived witness report exceeds bounded size")
    return data


def _check_archived_witness_bytes(data, expected_sha):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha:
        raise ArchivedWitnessError(
            "archived witness report SHA-256 mismatch: "
            f"{actual} != {expected_sha}; refusing")
    return actual


def verify_archived_witness_report(path=None,
                                   expected_sha=ARCHIVED_WITNESS_REPORT_SHA256):
    """Verify the full archived witness report SHA-256 before any calculation."""
    data = _read_archived_witness_bytes(path)
    return _check_archived_witness_bytes(data, expected_sha)


def load_archived_witness_report(path=None,
                                 expected_sha=ARCHIVED_WITNESS_REPORT_SHA256):
    """Load the exact archived witness object from SHA-verified bytes only."""
    data = _read_archived_witness_bytes(path)
    actual = _check_archived_witness_bytes(data, expected_sha)
    try:
        report = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError,
            RecursionError) as error:
        raise ArchivedWitnessError(
            f"malformed archived witness report JSON: {error}") from error
    if not isinstance(report, dict):
        raise ArchivedWitnessError(
            "archived witness report is not a JSON object")
    return report, actual, len(data)


def verify_artifacts(*, pcg_source=PCG_SOURCE, generated_source=GENERATED_SOURCE,
                     precision_binary=PRECISION, witness_binary=WITNESS,
                     witness_source=WITNESS_SOURCE, check_witness=True):
    """Refuse stale prototype/witness binaries and generated sources.

    Both generated Blood sources must match their pinned SHA-256 and the
    deterministic output of their generators from the verified shared pcg
    core; the binaries must match their pinned SHA-256.  Compilation is thus
    verifiable from the exact source inputs and binary artifacts, and any
    stale or substituted artifact is refused before a heavy run.
    """
    pcg_source = Path(pcg_source)
    generated_source = Path(generated_source)
    precision_binary = Path(precision_binary)
    witness_binary = Path(witness_binary)
    witness_source = Path(witness_source)
    pcg_sha = _require_pinned_file(pcg_source, PCG_SOURCE_SHA256, "pcg source")
    try:
        expected_generated = gen_precision.generate(pcg_source, PRECISION_TAIL)
    except (OSError, ValueError) as error:
        raise PrecisionError(f"prototype source generation failed: {error}") from error
    generated_sha = _require_pinned_file(
        generated_source, PRECISION_GENERATED_SOURCE_SHA256,
        "prototype generated source")
    if generated_source.read_bytes() != expected_generated:
        raise PrecisionError(
            "prototype generated source differs from deterministic regeneration; "
            "refusing stale source")
    precision_sha = _require_pinned_file(
        precision_binary, PRECISION_BINARY_SHA256, "prototype binary")
    witness_sha = None
    witness_source_sha = None
    if check_witness:
        try:
            expected_witness = witness_gen.generate(pcg_source, WITNESS_TAIL)
        except (OSError, ValueError) as error:
            raise PrecisionError(
                f"witness source generation failed: {error}") from error
        witness_source_sha = _require_pinned_file(
            witness_source, WITNESS_SOURCE_SHA256,
            "frozen witness generated source")
        if witness_source.read_bytes() != expected_witness:
            raise PrecisionError(
                "frozen witness generated source differs from deterministic "
                "regeneration; refusing stale source")
        witness_sha = _require_pinned_file(
            witness_binary, WITNESS_SHA256, "frozen witness binary")
    return {
        "pcg_source_sha256": pcg_sha,
        "generated_source_sha256": generated_sha,
        "generated_source_regenerated_match": True,
        "precision_binary_sha256": precision_sha,
        "witness_generated_source_sha256": witness_source_sha,
        "witness_generated_source_regenerated_match": check_witness,
        "witness_binary_sha256": witness_sha,
    }


def verify_imported_modules(*, module_paths=None, expected_shas=None,
                            strict=True):
    """Compute and optionally enforce pinned SHA-256 for imported modules.

    In diagnostic mode (strict=True), any missing or mutated import is refused
    so worktree edits (e.g. concurrent agent changes to bench.py/bench_pcg.py)
    cannot silently alter the provenance of a diagnostic run.  In standard
    comparisons (strict=False), real SHAs and mismatch flags are always
    recorded without blocking historical comparisons.
    """
    paths = IMPORTED_MODULE_PATHS if module_paths is None else module_paths
    expected_map = (IMPORTED_MODULE_EXPECTED_SHA256
                    if expected_shas is None else expected_shas)
    actual_shas = {}
    expected_record = {}
    matches = {}
    mismatches = []
    for rel_path, expected_sha in expected_map.items():
        path = Path(paths[rel_path])
        expected_record[rel_path] = expected_sha
        if not path.is_file():
            actual_shas[rel_path] = None
            matches[rel_path] = False
            mismatches.append(rel_path)
            if strict:
                raise ImportedModuleError(
                    f"missing imported module {rel_path} ({path})")
            continue
        actual = sha256_file(path)
        actual_shas[rel_path] = actual
        ok = actual == expected_sha
        matches[rel_path] = ok
        if not ok:
            mismatches.append(rel_path)
            if strict:
                raise ImportedModuleError(
                    f"imported module {rel_path} SHA-256 mismatch: "
                    f"{actual} != {expected_sha}; refusing mutated import")
    return {
        "sha256": actual_shas,
        "expected_sha256": expected_record,
        "matches_pinned": matches,
        "all_pinned_match": not mismatches,
        "mismatched": mismatches,
        "strict_enforced": bool(strict),
    }


def git_worktree_state(repository=REPOSITORY):
    """Return git HEAD and dirty state only if repository is the real root.

    An archive nested inside another git worktree must not inherit the outer
    repository's HEAD or dirty status; a missing/not-repository archive yields
    null for git_head, git_dirty and git_modified_files.
    """
    absent = {
        "is_git_worktree": False,
        "git_head": None,
        "git_dirty": None,
        "git_modified_files": None,
        "git_modified_truncated": None,
    }
    repository_path = Path(repository).resolve()
    try:
        top = witness_harness.subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=repository_path,
            capture_output=True, text=True, timeout=10)
    except (OSError, witness_harness.subprocess.SubprocessError):
        return absent
    if top.returncode != 0:
        return absent
    top_text = top.stdout.strip()
    if not top_text:
        return absent
    try:
        if Path(top_text).resolve() != repository_path:
            return absent
    except OSError:
        return absent
    head_value = None
    try:
        head = witness_harness.subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_path,
            capture_output=True, text=True, timeout=10)
        if head.returncode == 0:
            head_value = head.stdout.strip() or None
    except (OSError, witness_harness.subprocess.SubprocessError):
        head_value = None
    dirty = None
    modified_files = None
    modified_truncated = None
    try:
        status = witness_harness.subprocess.run(
            ["git", "status", "--porcelain=v1"], cwd=repository_path,
            capture_output=True, text=True, timeout=10)
        if status.returncode == 0:
            entries = [
                line.rstrip("\r\n")
                for line in status.stdout.splitlines()
                if line.strip()
            ]
            dirty = bool(entries)
            modified_files = entries[:GIT_MODIFIED_FILES_LIMIT]
            modified_truncated = len(entries) > GIT_MODIFIED_FILES_LIMIT
    except (OSError, witness_harness.subprocess.SubprocessError):
        pass
    return {
        "is_git_worktree": True,
        "git_head": head_value,
        "git_dirty": dirty,
        "git_modified_files": modified_files,
        "git_modified_truncated": modified_truncated,
    }


def git_head_for_repository(repository=REPOSITORY):
    """Return HEAD only if repository is the real git worktree root."""
    return git_worktree_state(repository)["git_head"]


def provenance(*, strict_imports=False):
    artifacts = verify_artifacts()
    imports = verify_imported_modules(strict=strict_imports)
    files = {}
    for name in ("gen_precision.py", "src/precision_tail.blood",
                 "src/package.blood", "Makefile", "precision_preflight.py",
                 "bench_precision.py", "test_precision.py",
                 "diagnostic_1024.py", "test_diagnostic_1024.py"):
        path = HERE / name
        files[name] = sha256_file(path) if path.is_file() else None
    blood = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    try:
        blood_version = witness_harness.subprocess.run(
            [blood, "--version"], capture_output=True, text=True, timeout=10,
            env=witness_harness.clean_environment()).stdout.splitlines()[0]
    except (OSError, IndexError, witness_harness.subprocess.SubprocessError):
        blood_version = "unknown"
    git_state = git_worktree_state(REPOSITORY)
    return {
        "pcg_source_sha256": artifacts["pcg_source_sha256"],
        "pcg_source_expected_sha256": PCG_SOURCE_SHA256,
        "pcg_source_unchanged": True,
        "generated_source_sha256": artifacts["generated_source_sha256"],
        "generated_source_expected_sha256": PRECISION_GENERATED_SOURCE_SHA256,
        "generated_source_regenerated_match": artifacts[
            "generated_source_regenerated_match"],
        "precision_binary_sha256": artifacts["precision_binary_sha256"],
        "precision_binary_expected_sha256": PRECISION_BINARY_SHA256,
        "precision_binary_pinned_match": True,
        "witness_binary_path": "../scale/build/scale",
        "witness_binary_sha256": artifacts["witness_binary_sha256"],
        "witness_binary_expected_sha256": WITNESS_SHA256,
        "witness_binary_frozen_match": True,
        "witness_generated_source_sha256": artifacts[
            "witness_generated_source_sha256"],
        "witness_generated_source_expected_sha256": WITNESS_SOURCE_SHA256,
        "witness_generated_source_regenerated_match": artifacts[
            "witness_generated_source_regenerated_match"],
        "harness_files_sha256": files,
        "imported_modules_sha256": imports["sha256"],
        "imported_modules_expected_sha256": imports["expected_sha256"],
        "imported_modules_matches_pinned": imports["matches_pinned"],
        "imported_modules_all_pinned_match": imports["all_pinned_match"],
        "imported_modules_mismatched": imports["mismatched"],
        "imported_modules_strict_enforced": imports["strict_enforced"],
        "blood_version": blood_version,
        "is_git_worktree": git_state["is_git_worktree"],
        "git_head": git_state["git_head"],
        "git_dirty": git_state["git_dirty"],
        "git_modified_files": git_state["git_modified_files"],
        "git_modified_truncated": git_state["git_modified_truncated"],
        "source_generation": (
            "gen_precision.py verifies pcg/src/main.blood SHA-256 before "
            "generating; both generated sources are regenerated and compared "
            "to the pinned on-disk files before any heavy run"),
    }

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
        "blood_threads": "1", "catory_threads": "1",
        "load_average_before": [round(v, 2) for v in os.getloadavg()],
    }

def run_precision_case(ny, mode="pair", max_iterations=MAX_ITERATIONS):
    counts = preflight.check_compute_allowed(ny)
    if mode not in ("pair", "export"):
        raise PrecisionError("mode must be pair or export")
    if mode == "export" and ny > 16:
        raise PrecisionError("export is bounded to ny <= 16")
    limit = hard_address_limit(ny)
    budget = preflight.allocation_budget(ny)
    timeout_s = case_timeout(ny)
    hard_guard = _build_hard_guard(ny, limit, budget, timeout_s)
    out_limit = EXPORT_OUTPUT_LIMIT if mode == "export" else SCALE_OUTPUT_LIMIT
    check = None
    build_check = None
    cost = None
    stdout_evidence = _absent_stream_evidence(out_limit)
    stderr_evidence = _absent_stream_evidence(SMALL_STDERR_LIMIT)
    out_text = ""
    err_text = ""
    with preflight.HeavyLock():
        verify_artifacts()
        if ny == DIAGNOSTIC_1024_NY:
            verify_imported_modules(strict=True)
            verify_archived_witness_report()
        if not os.access(PRECISION, os.X_OK):
            raise PrecisionError(f"missing executable {PRECISION}")
        try:
            check = preflight.preflight_memory(ny, allocated=True)
            build_check = preflight.preflight_build()
        except BaseException as error:
            _attach_failure_evidence(
                error,
                _build_failure_evidence(
                    error,
                    stage="preflight",
                    stdout=stdout_evidence,
                    stderr=stderr_evidence,
                    preflight_check=check,
                    build_preflight=build_check,
                    hard_guard=hard_guard,
                    cost=None,
                ),
            )
            raise
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            out_path = folder / "prec.out"
            err_path = folder / "prec.err"
            time_path = folder / "prec.time"
            stage = "execute_guarded"
            try:
                cost = witness_harness.execute_guarded(
                    [str(PRECISION), mode, str(ny), str(max_iterations)],
                    folder, "prec", timeout=timeout_s,
                    address_limit_bytes=limit)
                if isinstance(cost, dict):
                    if cost.get("stdout_path"):
                        out_path = Path(cost["stdout_path"])
                    if cost.get("stderr_path"):
                        err_path = Path(cost["stderr_path"])
                    if "timeout_s" in cost:
                        hard_guard["timeout_s"] = cost["timeout_s"]
                stage = "capture_streams"
                stdout_evidence, out_text = _capture_stream_evidence(
                    out_path, out_limit)
                stderr_evidence, err_text = _capture_stream_evidence(
                    err_path, SMALL_STDERR_LIMIT)
                if not stdout_evidence["present"]:
                    stage = "stdout_missing"
                    raise PrecisionError("missing precision stdout file")
                if stdout_evidence["truncated"]:
                    stage = "stdout_limit"
                    raise PrecisionError("precision stdout exceeded bounded limit")
                if not stderr_evidence["present"]:
                    stage = "stderr_missing"
                    raise PrecisionError("missing precision stderr file")
                if stderr_evidence["truncated"]:
                    stage = "stderr_limit"
                    raise PrecisionError("precision stderr exceeded bounded limit")
            except BaseException as error:
                with BlockedSignals():
                    if not stdout_evidence["present"] and out_path.is_file():
                        stdout_evidence, _ = _capture_stream_evidence(
                            out_path, out_limit)
                    if not stderr_evidence["present"] and err_path.is_file():
                        stderr_evidence, _ = _capture_stream_evidence(
                            err_path, SMALL_STDERR_LIMIT)
                    if cost is None and time_path.is_file():
                        cost = _try_read_partial_cost(
                            time_path, out_path, err_path, limit, timeout_s)
                    _attach_failure_evidence(
                        error,
                        _build_failure_evidence(
                            error,
                            stage=stage,
                            stdout=stdout_evidence,
                            stderr=stderr_evidence,
                            preflight_check=check,
                            build_preflight=build_check,
                            hard_guard=hard_guard,
                            cost=cost,
                        ),
                    )
                raise
    try:
        parsed = parse_precision_output(out_text, counts, mode)
        timing = parse_precision_timing(
            err_text, mode, ny, counts, parsed["iterations"])
        for key in ("reported_relative_residual", "true_relative_residual_paired",
                    "true_relative_residual_rounded",
                    "residual_difference_relative"):
            if abs(timing[key] - parsed[key]) > 1e-15:
                raise PrecisionError(f"precision timing and stdout {key} disagree")
    except BaseException as error:
        _attach_failure_evidence(
            error,
            _build_failure_evidence(
                error,
                stage="parse_output_or_timing",
                stdout=stdout_evidence,
                stderr=stderr_evidence,
                preflight_check=check,
                build_preflight=build_check,
                hard_guard=hard_guard,
                cost=cost,
                exit_code=0,
            ),
        )
        raise
    validation = validate_precision_result(parsed, counts)
    return {
        "counts": counts, "parsed": parsed, "timing": timing, "cost": cost,
        "stdout_sha256": sha256_text(out_text),
        "stderr_timing_line": next(
            line for line in err_text.splitlines() if line.startswith("timing ")),
        "preflight": check, "build_preflight": build_check,
        "hard_guard": hard_guard,
        "validation": validation,
    }

def run_witness_case(ny, mode="stencil", max_iterations=MAX_ITERATIONS):
    """Run the frozen scale witness with artifacts rechecked under the lock."""
    witness_preflight = witness_harness.preflight
    counts = witness_preflight.check_compute_allowed(ny)
    if ny > STANDARD_COMPARE_MAX_NY:
        raise witness_harness.ScaleError(
            f"frozen witness replay is capped at ny<={STANDARD_COMPARE_MAX_NY}; "
            "ny=1024 uses the archived report without replay")
    if mode not in ("witness", "stencil"):
        raise witness_harness.ScaleError("mode must be witness or stencil")
    if not WITNESS.is_file() or not os.access(WITNESS, os.X_OK):
        raise witness_harness.ScaleError(f"missing executable {WITNESS}")
    limit = witness_harness.hard_address_limit(ny, allocated=True)
    with preflight.HeavyLock():
        verify_artifacts()
        check = witness_preflight.preflight_memory(ny, allocated=True)
        build_check = witness_preflight.preflight_build()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cost = witness_harness.execute_guarded(
                [str(WITNESS), mode, str(ny), str(max_iterations)], folder, "scale",
                timeout=case_timeout(ny), address_limit_bytes=limit)
            out_text, out_cut = read_bounded(
                cost["stdout_path"], witness_harness.SCALE_OUTPUT_LIMIT)
            if out_cut:
                raise witness_harness.ScaleError("scale stdout exceeded compact bound")
            err_text, err_cut = read_bounded(
                cost["stderr_path"], witness_harness.SMALL_STDERR_LIMIT)
            if err_cut:
                raise witness_harness.ScaleError(
                    "scale stderr exceeded bounded limit")
    parsed = witness_harness.parse_scale_output(out_text, counts, mode)
    timing = witness_harness.parse_scale_timing(
        err_text, mode, ny, counts, parsed["iterations"])
    if abs(timing["true_relative_residual"]
           - parsed["true_relative_residual"]) > 1e-15:
        raise witness_harness.ScaleError(
            "scale timing and stdout true residual disagree")
    validation = witness_harness.validate_result(parsed, counts)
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
            "allocated_vector_bytes": witness_preflight.allocation_budget(ny)[
                "vector_bytes"],
            "timeout_reference_ny": witness_harness.TIMEOUT_REFERENCE_NY,
            "timeout_safety_factor": witness_harness.TIMEOUT_SAFETY_FACTOR,
            "timeout_base_s": witness_harness.TIMEOUT_BASE_S,
            "timeout_max_s": witness_harness.TIMEOUT_MAX_S,
        },
        "validation": validation,
    }


def decimal_oracle(pairs, counts):
    """Independent T3 residual in Decimal (60 digits) on exported pairs."""
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 60
        D = Decimal
        ny, nx = counts["ny"], counts["nx"]
        mesh = bending.Mesh(ny)
        if len(pairs) != len(mesh.nodes):
            raise PrecisionError("pair export node count mismatch")
        height = D(1)
        thickness = D("0.01")
        young = D("210e9")
        poisson = D("0.3")
        sigma_max = D("100e6")
        curvature = sigma_max / (young * height / D(2))
        c = young / (D(1) - poisson * poisson)
        shear = young / (D(2) * (D(1) + poisson))
        nodes = [(D.from_float(x), D.from_float(y)) for x, y in mesh.nodes]
        disp_pair = [D(0)] * (2 * len(pairs))
        disp_rounded = [D(0)] * (2 * len(pairs))
        for node, (uxh, uxl, uyh, uyl) in enumerate(pairs):
            disp_pair[2 * node] = D.from_float(uxh) + D.from_float(uxl)
            disp_pair[2 * node + 1] = D.from_float(uyh) + D.from_float(uyl)
            disp_rounded[2 * node] = D.from_float(uxh + uxl)
            disp_rounded[2 * node + 1] = D.from_float(uyh + uyl)
        internal_pair = [D(0)] * len(disp_pair)
        internal_rounded = [D(0)] * len(disp_rounded)
        for tri in mesh.elements:
            (x1, y1), (x2, y2), (x3, y3) = (nodes[n] for n in tri)
            det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
            area = det / D(2)
            grad = (
                ((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det),
            )
            for disp, internal in ((disp_pair, internal_pair),
                                   (disp_rounded, internal_rounded)):
                ux = [disp[2 * n] for n in tri]
                uy = [disp[2 * n + 1] for n in tri]
                exx = sum(g[0] * v for g, v in zip(grad, ux))
                eyy = sum(g[1] * v for g, v in zip(grad, uy))
                gxy = sum(g[1] * a + g[0] * b for g, a, b in zip(grad, ux, uy))
                sxx = c * (exx + poisson * eyy)
                syy = c * (eyy + poisson * exx)
                sxy = shear * gxy
                for g, n in zip(grad, tri):
                    internal[2 * n] += thickness * area * (g[0] * sxx + g[1] * sxy)
                    internal[2 * n + 1] += thickness * area * (g[1] * syy + g[0] * sxy)
        force = [D(0)] * len(disp_pair)
        for i, normal in ((0, D(-1)), (nx, D(1))):
            for j in range(ny):
                a = mesh.node(i, j)
                b = mesh.node(i, j + 1)
                ya = nodes[a][1]
                yb = nodes[b][1]
                factor = normal * thickness * young * curvature * (yb - ya) / D(6)
                force[2 * a] += factor * (D(2) * ya + yb)
                force[2 * b] += factor * (ya + D(2) * yb)
        middle = mesh.node(0, ny // 2)
        top = mesh.node(0, ny)
        fixed = {2 * middle, 2 * middle + 1, 2 * top}
        free = [d for d in range(len(disp_pair)) if d not in fixed]
        pair_res = [internal_pair[d] - force[d] for d in free]
        rounded_res = [internal_rounded[d] - force[d] for d in free]
        diff_res = [a - b for a, b in zip(pair_res, rounded_res)]
        den = sum(force[d] ** 2 for d in free).sqrt()
        pair_norm = sum(v * v for v in pair_res).sqrt() / den
        rounded_norm = sum(v * v for v in rounded_res).sqrt() / den
        diff_norm = sum(v * v for v in diff_res).sqrt() / den
        return {
            "precision_digits": 60,
            "paired_relative_residual": float(pair_norm),
            "rounded_relative_residual": float(rounded_norm),
            "residual_difference_relative": float(diff_norm),
            "bnorm": float(den),
        }

def oracle_checks(oracle, parsed, *, tolerance=ORACLE_ABS_TOLERANCE):
    """Absolute agreement checks between Decimal oracle and prototype output."""
    return {
        "oracle_paired_matches_reported": abs(
            oracle["paired_relative_residual"]
            - parsed["true_relative_residual_paired"]) <= tolerance,
        "oracle_rounded_matches_reported": abs(
            oracle["rounded_relative_residual"]
            - parsed["true_relative_residual_rounded"]) <= tolerance,
        "oracle_difference_matches_reported": abs(
            oracle["residual_difference_relative"]
            - parsed["residual_difference_relative"]) <= tolerance,
        "oracle_paired_within_accept": (
            oracle["paired_relative_residual"] <= PCG_ACCEPT),
        "oracle_rounded_within_accept": (
            oracle["rounded_relative_residual"] <= PCG_ACCEPT),
    }


def oracle_deltas(oracle, parsed):
    """Absolute oracle/output deltas retained to justify the tight tolerance."""
    return {
        "paired_relative_residual": abs(
            oracle["paired_relative_residual"]
            - parsed["true_relative_residual_paired"]),
        "rounded_relative_residual": abs(
            oracle["rounded_relative_residual"]
            - parsed["true_relative_residual_rounded"]),
        "residual_difference_relative": abs(
            oracle["residual_difference_relative"]
            - parsed["residual_difference_relative"]),
    }


def compare_witness_prototype(ny, witness_run, prec_run):
    counts = prec_run["counts"]
    nx, stride = counts["nx"], counts["nx"] + 1
    w = witness_run["parsed"]
    p = prec_run["parsed"]
    expected_nodes = {
        "left_mid": (ny // 2) * stride,
        "right_mid": (ny // 2) * stride + nx,
        "left_bottom": 0, "right_top": ny * stride + nx,
        "center": (ny // 2) * stride + nx // 2,
    }
    gaps = {}
    worst = 0.0
    worst_finite = True
    for name, node in expected_nodes.items():
        dux = p["witnesses"][name]["ux_m"] - w["witnesses"][name]["ux_m"]
        duy = p["witnesses"][name]["uy_m"] - w["witnesses"][name]["uy_m"]
        scale = max(abs(w["witnesses"][name]["ux_m"]),
                    abs(w["witnesses"][name]["uy_m"]), 1e-30)
        abs_max = max(abs(dux), abs(duy))
        gap = abs_max / scale
        if math.isfinite(gap) and math.isfinite(abs_max):
            worst = max(worst, gap)
        else:
            worst_finite = False
        gaps[name] = {
            "abs_max": finite_or_none(abs_max),
            "relative": finite_or_none(gap),
        }
    reaction_gaps_raw = {
        key: abs(p["reaction"][key] - w["reaction"][key])
        for key in ("rx_middle_N", "ry_middle_N", "rx_top_N")
    }
    reaction_scaled = max(reaction_gaps_raw.values()) / TRACTION
    energy_raw = {
        "strain_energy_relative_gap": abs(
            p["strain_energy_J"] - w["strain_energy_J"])
        / max(abs(w["strain_energy_J"]), 1e-300),
        "external_work_relative_gap": abs(
            p["external_work_J"] - w["external_work_J"])
        / max(abs(w["external_work_J"]), 1e-300),
    }
    balance_raw = {
        "fx_abs_N": abs(p["balance"]["total_fx_N"] - w["balance"]["total_fx_N"]),
        "fy_abs_N": abs(p["balance"]["total_fy_N"] - w["balance"]["total_fy_N"]),
        "mz_abs_Nm": abs(p["balance"]["total_mz_Nm"] - w["balance"]["total_mz_Nm"]),
    }
    balance_scaled = max(
        balance_raw["fx_abs_N"] / TRACTION,
        balance_raw["fy_abs_N"] / TRACTION,
        balance_raw["mz_abs_Nm"] / bending.MOMENT,
    )
    indicator_den = max(math.sqrt(abs(
        p["true_relative_residual_rounded"]
        * p["true_relative_residual_rounded"]
        - p["true_relative_residual_paired"]
        * p["true_relative_residual_paired"])), 1e-300)
    residual = {
        "witness_true_relative_residual": w["true_relative_residual"],
        "prototype_paired_relative_residual": p["true_relative_residual_paired"],
        "prototype_rounded_relative_residual": p["true_relative_residual_rounded"],
        "prototype_residual_difference_relative": p["residual_difference_relative"],
        "witness_minus_paired": finite_or_none(
            w["true_relative_residual"] - p["true_relative_residual_paired"]),
        "witness_minus_rounded": finite_or_none(
            w["true_relative_residual"] - p["true_relative_residual_rounded"]),
        "actual_difference_norm_over_sqrt_square_indicator": finite_or_none(
            p["residual_difference_relative"] / indicator_den),
        "iterations": {
            "witness": w["iterations"], "prototype": p["iterations"],
        },
    }
    checks = {
        "witness_points_consistent": worst_finite and math.isfinite(worst)
        and worst <= 1e-8,
        "reactions_consistent": math.isfinite(reaction_scaled)
        and reaction_scaled <= 1e-8,
        "energy_consistent": math.isfinite(energy_raw[
            "strain_energy_relative_gap"]) and energy_raw[
            "strain_energy_relative_gap"] <= 1e-8,
        "work_consistent": math.isfinite(energy_raw[
            "external_work_relative_gap"]) and energy_raw[
            "external_work_relative_gap"] <= 1e-8,
        "balance_consistent": math.isfinite(balance_scaled)
        and balance_scaled <= 1e-8,
    }
    return {
        "witness_gaps": gaps,
        "witness_worst_relative_gap": finite_or_none(worst)
        if worst_finite else None,
        "reaction_gaps_N": {
            key: finite_or_none(value) for key, value in reaction_gaps_raw.items()},
        "reaction_max_over_traction": finite_or_none(reaction_scaled),
        "energy_work_gaps": {
            key: finite_or_none(value) for key, value in energy_raw.items()},
        "balance_gaps": {
            key: finite_or_none(value) for key, value in balance_raw.items()},
        "balance_max_scaled": finite_or_none(balance_scaled),
        "residual": residual,
        "checks": checks, "failures": [k for k, v in checks.items() if not v],
        "passed": all(checks.values()),
    }

def classify_prototype_failure(error):
    if isinstance(error, WitnessValidationError):
        return "witness_validation"
    if isinstance(error, (HarnessInterrupted, witness_harness.HarnessInterrupted)):
        return "signal"
    if isinstance(error, preflight.PreflightError):
        return "preflight"
    if isinstance(error, OSError):
        return "os_error"
    text = str(error).lower()
    if "timeout" in text:
        return "timeout"
    if "stagnat" in text:
        return "stagnation"
    if "did not converge" in text or "not_converged" in text:
        return "not_converged"
    return "error"


def failure_signal(error):
    if isinstance(error, (HarnessInterrupted, witness_harness.HarnessInterrupted)):
        return int(error.signum)
    return None


def prototype_report_block(run):
    return {
        "completed": True,
        "preflight": run["preflight"],
        "build_preflight": run["build_preflight"],
        "sample": {**run["cost"], **run["timing"],
                   "output_sha256": run["stdout_sha256"],
                   "hard_guard": run["hard_guard"]},
        "parsed_last": run["parsed"],
        "passes_last": run["timing"]["passes"],
        "validation_last": run["validation"],
    }


def attach_witness_analytic(run):
    validation = run["validation"]
    analytic = witness_analytic_report(run["parsed"], run["counts"])
    validation["witness_analytic"] = analytic
    validation["witness_analytic_max_relative_gap"] = analytic["max_relative_gap"]
    validation["witness_analytic_finite"] = analytic["finite"]
    validation["witness_analytic_required_for_acceptance"] = analytic[
        "required_for_acceptance"]
    checks = validation.setdefault("checks", {})
    if analytic["required_for_acceptance"]:
        checks["witness_analytic_within_tolerance"] = (
            analytic["finite"] and analytic["within_tolerance"])
    failures = [name for name, ok in checks.items() if not ok]
    validation["failures"] = failures
    validation["passed"] = not failures
    return analytic


def witness_report_block(run):
    return {
        "preflight": run["preflight"],
        "build_preflight": run["build_preflight"],
        "sample": {**run["cost"], **run["timing"],
                   "output_sha256": run["stdout_sha256"],
                   "hard_guard": run["hard_guard"]},
        "parsed_last": run["parsed"],
        "passes_last": run["timing"]["passes"],
        "validation_last": run["validation"],
    }


def analytic_summary(analytic):
    if analytic is None:
        return None
    return {
        "max_relative_gap": analytic["max_relative_gap"],
        "finite": analytic["finite"],
        "required_for_acceptance": analytic["required_for_acceptance"],
        "tolerance_enforced": analytic["tolerance_enforced"],
        "tolerance": analytic["tolerance"],
        "within_tolerance": analytic["within_tolerance"],
        "status": analytic["status"],
        "criterion": analytic["criterion"],
    }


def witness_analytic_block(ny, analytic, prototype_analytic):
    required = witness_analytic_required(ny)
    return {
        "tolerance": WITNESS_ANALYTIC_TOLERANCE,
        "required_for_acceptance": required,
        "tolerance_enforced": required,
        "criterion": ("required_acceptance_finite_relative_gap"
                      if required else
                      "informational_only_discrete_mesh_convergence"),
        "witness": analytic_summary(analytic),
        "prototype": analytic_summary(prototype_analytic),
    }


def case_block(ny, counts, export):
    return {
        "name": "pure bending, plane stress, T3, six-vector paired PCG",
        "ny": ny, **counts,
        "target": "recursive PCG_TARGET=5e-11",
        "accept": "PCG_ACCEPT=1e-10",
        "rounds": 1,
        "order": ["witness_five_vector_scale", "prototype_six_vector_paired"],
        "prototype_mode": "export" if export else "pair",
        "strict_vector_budget": 6,
        "export_bounded_ny_max": 16,
        "trial_cap_ny_max": STANDARD_COMPARE_MAX_NY,
        "witness_analytic_tolerance": WITNESS_ANALYTIC_TOLERANCE,
        "witness_analytic_required_for_acceptance": witness_analytic_required(ny),
        "oracle_absolute_tolerance": ORACLE_ABS_TOLERANCE,
    }


def build_partial_report(ny, prov, env, witness_run, counts, export, error,
                         prototype_run=None):
    """Preserve the completed witness run and diagnostic on any failure."""
    analytic = attach_witness_analytic(witness_run)
    kind = classify_prototype_failure(error)
    signum = failure_signal(error)
    if prototype_run is None:
        prototype = prototype_failure_block(error)
        if kind == "witness_validation":
            prototype["not_run"] = True
        proto_analytic = None
        failures = ([str(error)] if kind == "witness_validation"
                    else [f"prototype failed ({kind}): {error}"])
    else:
        prototype = prototype_report_block(prototype_run)
        prototype["post_run_failure_kind"] = kind
        prototype["post_run_error"] = str(error)
        proto_analytic = analytic_summary(
            prototype_run["validation"]["witness_analytic"])
        failures = [f"prototype post-run failure ({kind}): {error}"]
    if signum is not None:
        prototype["interrupted_signal"] = signum
    if (not witness_run["validation"]["passed"]
            and kind != "witness_validation"):
        failures.append("witness validation failed")
    report = {
        "schema": "catory-phase5-precision-v1",
        "kind": "paired-six-vector-vs-frozen-scale-witness",
        "partial": True,
        "case": case_block(ny, counts, export),
        "provenance": prov,
        "environment": {**env,
                        "load_average_after": [round(v, 2) for v in os.getloadavg()]},
        "witness": witness_report_block(witness_run),
        "prototype": prototype,
        "comparison": None,
        "oracle_decimal60": None,
        "witness_analytic": witness_analytic_block(
            ny, analytic, proto_analytic),
        "failures": failures,
        "passed": False,
    }
    if signum is not None:
        report["interrupted_signal"] = signum
    return report


def diagnostic_case_block(counts, witness_sha):
    return {
        "name": (
            "pure bending, plane stress, T3, six-vector paired PCG "
            "(prototype-only diagnostic)"),
        "ny": DIAGNOSTIC_1024_NY, **counts,
        "target": "recursive PCG_TARGET=5e-11",
        "accept": "PCG_ACCEPT=1e-10",
        "rounds": 1,
        "mode": DIAGNOSTIC_1024_MODE,
        "prototype_mode": "pair",
        "witness_replayed": False,
        "witness_report_path": ARCHIVED_WITNESS_REPORT_RELATIVE,
        "witness_report_sha256": witness_sha,
        "witness_report_expected_sha256": ARCHIVED_WITNESS_REPORT_SHA256,
        "standard_compare_cap_ny_max": STANDARD_COMPARE_MAX_NY,
        "diagnostic_cap_ny_max": preflight.COMPUTE_MAX_NY,
        "strict_vector_budget": 6,
        "export_bounded_ny_max": 16,
        "witness_analytic_tolerance": WITNESS_ANALYTIC_TOLERANCE,
        "witness_analytic_required_for_acceptance": True,
        "oracle_absolute_tolerance": ORACLE_ABS_TOLERANCE,
        "authorizes_10m": False,
        "automatic_10m_authorization": False,
    }


def prototype_failure_block(error):
    """Raw incomplete prototype block preserved when the run raises."""
    block = {
        "completed": False,
        "failure_kind": classify_prototype_failure(error),
        "error": str(error),
    }
    signum = failure_signal(error)
    if signum is not None:
        block["interrupted_signal"] = signum
    evidence = getattr(error, "precision_evidence", None)
    if isinstance(evidence, dict):
        block["failure_evidence"] = evidence
        block["status"] = evidence.get("status")
        if evidence.get("exit_code") is not None:
            block["exit_code"] = evidence["exit_code"]
        if evidence.get("signal") is not None:
            block.setdefault("interrupted_signal", evidence["signal"])
        if evidence.get("preflight") is not None:
            block["preflight"] = evidence["preflight"]
        if evidence.get("build_preflight") is not None:
            block["build_preflight"] = evidence["build_preflight"]
        if evidence.get("hard_guard") is not None:
            block["hard_guard"] = evidence["hard_guard"]
        if evidence.get("cost") is not None:
            block["cost"] = evidence["cost"]
        block["stdout"] = evidence.get("stdout")
        block["stderr"] = evidence.get("stderr")
    return block


def evaluate_diagnostic_fail_closed(witness_report, prototype_block):
    """Call evaluate_diagnostic(witness_report, prototype_block), fail closed."""
    try:
        result = diagnostic_1024.evaluate_diagnostic(
            witness_report, prototype_block)
    except Exception as error:
        return {
            "schema": "catory-phase5-precision-diagnostic-1024-v1",
            "kind": "prototype-only-vs-archived-scale-witness-diagnostic",
            "authorizes_10m": False,
            "automatic_10m_authorization": False,
            "passed": False,
            "failures": [
                f"diagnostic raised {type(error).__name__}: {error}"],
            "pause_triggers": [],
            "triggers": [],
            "trigger_labels": [],
            "pause_required": True,
            "decision": "FAILED",
        }
    if not isinstance(result, dict):
        return {
            "schema": "catory-phase5-precision-diagnostic-1024-v1",
            "kind": "prototype-only-vs-archived-scale-witness-diagnostic",
            "authorizes_10m": False,
            "automatic_10m_authorization": False,
            "passed": False,
            "failures": ["diagnostic returned a non-object result"],
            "pause_triggers": [],
            "triggers": [],
            "trigger_labels": [],
            "pause_required": True,
            "decision": "FAILED",
        }
    result = dict(result)
    result["authorizes_10m"] = False
    result["automatic_10m_authorization"] = False
    return result


def _diagnostic_provenance(base, witness_sha, witness_bytes):
    provenance_value = dict(base) if isinstance(base, dict) else {}
    provenance_value.update({
        "diagnostic_mode": DIAGNOSTIC_1024_MODE,
        "witness_report_path": ARCHIVED_WITNESS_REPORT_RELATIVE,
        "witness_report_sha256": witness_sha,
        "witness_report_expected_sha256": ARCHIVED_WITNESS_REPORT_SHA256,
        "witness_report_bytes": witness_bytes,
        "witness_report_verified_before_launch": True,
        "witness_report_replayed": False,
    })
    return provenance_value


def build_diagnostic_report(ny, counts, prov, env, witness_sha, witness_bytes,
                            prototype_block, diagnostic, failure=None):
    """Preserve the raw prototype block and diagnostic even on failure."""
    run_failures = []
    failure_kind = None
    failure_message = None
    signum = None
    if failure is not None:
        failure_kind = classify_prototype_failure(failure)
        failure_message = str(failure)
        signum = failure_signal(failure)
        run_failures.append(
            f"prototype failed ({failure_kind}): {failure_message}")
    diagnostic_failures = []
    raw_failures = diagnostic.get("failures") if isinstance(diagnostic, dict) else None
    if isinstance(raw_failures, list):
        diagnostic_failures = list(dict.fromkeys(str(item) for item in raw_failures))
    failures = list(dict.fromkeys(run_failures + diagnostic_failures))
    decision = diagnostic.get("decision") if isinstance(diagnostic, dict) else None
    if not isinstance(decision, str):
        decision = "FAILED"
    diagnostic_passed = (
        isinstance(diagnostic, dict) and diagnostic.get("passed") is True)
    passed = (
        failure is None
        and diagnostic_passed
        and decision == "NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY")
    pause_required = bool(
        failure is not None
        or not passed
        or not isinstance(diagnostic, dict)
        or diagnostic.get("pause_required") is True)
    if failure is None and diagnostic_passed and decision != "FAILED" \
            and not diagnostic.get("pause_required"):
        pause_required = False
    triggers = diagnostic.get("pause_triggers") if isinstance(
        diagnostic, dict) else None
    if not isinstance(triggers, list):
        triggers = []
    report = {
        "schema": "catory-phase5-precision-v1",
        "kind": DIAGNOSTIC_1024_KIND,
        "mode": DIAGNOSTIC_1024_MODE,
        "partial": failure is not None,
        "case": diagnostic_case_block(counts, witness_sha),
        "provenance": prov,
        "environment": {
            **(env if isinstance(env, dict) else {}),
            "load_average_after": [round(v, 2) for v in os.getloadavg()],
        },
        "witness": {
            "archived": True,
            "replayed": False,
            "path": ARCHIVED_WITNESS_REPORT_RELATIVE,
            "sha256": witness_sha,
            "expected_sha256": ARCHIVED_WITNESS_REPORT_SHA256,
            "bytes": witness_bytes,
            "sha256_verified_before_launch": True,
            "loaded_from_verified_bytes": True,
        },
        "prototype_block": prototype_block,
        "prototype": prototype_block,
        "prototype_failure": (
            {
                "kind": failure_kind,
                "error": failure_message,
                **({"interrupted_signal": signum} if signum is not None else {}),
                **(
                    {
                        "status": failure.precision_evidence.get("status"),
                        "exit_code": failure.precision_evidence.get("exit_code"),
                        "signal": failure.precision_evidence.get("signal"),
                    }
                    if isinstance(
                        getattr(failure, "precision_evidence", None), dict)
                    else {}
                ),
            }
            if failure is not None else None
        ),
        "diagnostic": diagnostic,
        "diagnostic_passed": diagnostic_passed,
        "authorizes_10m": False,
        "automatic_10m_authorization": False,
        "passed": passed,
        "pause_required": pause_required,
        "decision": decision,
        "pause_triggers": triggers,
        "triggers": triggers,
        "failures": failures,
    }
    if signum is not None:
        report["interrupted_signal"] = signum
    return report


def measure_diagnostic_1024(ny=DIAGNOSTIC_1024_NY, result_holder=None):
    """Run only the six-vector prototype at ny=1024 against archived witness.

    The archived five-vector witness report is never replayed.  Its exact bytes
    are SHA-256 verified before the prototype launch (again under the lock in
    ``run_precision_case``), the unchanged ``evaluate_diagnostic(witness_report,
    prototype_block)`` API is called, and the raw prototype block plus the
    diagnostic are preserved even on failure.  No output authorizes 10M.
    """
    if isinstance(ny, bool) or not isinstance(ny, int) \
            or ny != DIAGNOSTIC_1024_NY:
        raise PrecisionError(
            f"diagnostic mode supports only ny={DIAGNOSTIC_1024_NY}")
    counts = preflight.check_compute_allowed(ny)
    result = None
    prov = None
    env = None
    witness_report = None
    witness_sha = None
    witness_bytes = None
    prototype_block = None
    diagnostic = None
    failure = None
    try:
        with SignalGuard():
            prov = provenance(strict_imports=True)
            witness_report, witness_sha, witness_bytes = \
                load_archived_witness_report()
            prov = _diagnostic_provenance(prov, witness_sha, witness_bytes)
            env = environment()
            try:
                prec_run = run_precision_case(DIAGNOSTIC_1024_NY, "pair")
                prototype_block = prototype_report_block(prec_run)
                failure = None
            except (ArchivedWitnessError, ImportedModuleError):
                raise
            except PrecisionError as error:
                if "archived witness report" in str(error):
                    raise
                failure = error
                prototype_block = prototype_failure_block(error)
            except Exception as error:
                failure = error
                prototype_block = prototype_failure_block(error)
            diagnostic = evaluate_diagnostic_fail_closed(
                witness_report, prototype_block)
            result = build_diagnostic_report(
                ny, counts, prov, env, witness_sha, witness_bytes,
                prototype_block, diagnostic, failure=failure)
            if result_holder is not None:
                result_holder.append(result)
    except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
        if result is None and witness_report is not None and prov is not None:
            try:
                post_run = prototype_block is not None and failure is None
                block = (prototype_block if prototype_block is not None
                         else prototype_failure_block(error))
                diagnostic = evaluate_diagnostic_fail_closed(
                    witness_report, block)
                result = build_diagnostic_report(
                    ny, counts, prov, env, witness_sha, witness_bytes,
                    block, diagnostic,
                    failure=(None if post_run else error))
                if post_run:
                    result["interrupted_after_completion"] = True
            except Exception:
                result = None
        if result is None:
            raise
        result.setdefault("interrupted_signal", int(error.signum))
        if not result.get("partial"):
            result.setdefault("interrupted_after_completion", True)
        if (result_holder is not None
                and not any(item is result for item in result_holder)):
            result_holder.append(result)
        return result
    return result


def measure_compare(ny, repeats=1, result_holder=None):
    if repeats != 1:
        raise PrecisionError("this campaign runs exactly one resolution per variant and size")
    counts = preflight.check_standard_compute_allowed(ny)
    export = ny <= 16
    witness_run = None
    prototype_run = None
    failure = None
    report = None
    result = None
    prov = None
    env = None
    try:
        with SignalGuard():
            try:
                prov = provenance()
                env = environment()
                # Same order for every size: frozen five-vector witness first.
                witness_run = run_witness_case(ny, "stencil")
                witness_analytic = attach_witness_analytic(witness_run)
                if not witness_run["validation"]["passed"]:
                    failures = ", ".join(
                        witness_run["validation"].get("failures") or ["unknown"])
                    raise WitnessValidationError(
                        f"witness validation failed: {failures}")
                try:
                    prec_run = run_precision_case(ny, "export" if export else "pair")
                    prototype_run = prec_run
                    comparison = compare_witness_prototype(ny, witness_run, prec_run)
                    oracle = None
                    if export:
                        pairs = prec_run["parsed"].pop("pair_export")
                        oracle = decimal_oracle(pairs, prec_run["counts"])
                        p = prec_run["parsed"]
                        checks = oracle_checks(oracle, p)
                        deltas = oracle_deltas(oracle, p)
                        oracle["tolerance_absolute"] = ORACLE_ABS_TOLERANCE
                        oracle["deltas"] = deltas
                        oracle["max_absolute_delta"] = max(deltas.values())
                        oracle["tolerance_margin"] = (
                            ORACLE_ABS_TOLERANCE - oracle["max_absolute_delta"])
                        oracle["checks"] = checks
                        oracle["failures"] = [k for k, v in checks.items() if not v]
                        oracle["passed"] = not oracle["failures"]
                    failures = []
                    if not witness_run["validation"]["passed"]:
                        failures.append("witness validation failed")
                    if not prec_run["validation"]["passed"]:
                        failures.append("prototype validation failed")
                    if not comparison["passed"]:
                        failures.append("witness/prototype comparison failed")
                    if oracle is not None and not oracle["passed"]:
                        failures.append("decimal oracle failed")
                    report = {
                        "schema": "catory-phase5-precision-v1",
                        "kind": "paired-six-vector-vs-frozen-scale-witness",
                        "partial": False,
                        "case": case_block(ny, prec_run["counts"], export),
                        "provenance": prov,
                        "environment": {**env,
                                        "load_average_after": [
                                            round(v, 2) for v in os.getloadavg()]},
                        "witness": witness_report_block(witness_run),
                        "prototype": prototype_report_block(prec_run),
                        "comparison": comparison,
                        "oracle_decimal60": oracle,
                        "witness_analytic": witness_analytic_block(
                            ny, witness_analytic,
                            prec_run["validation"]["witness_analytic"]),
                        "failures": failures,
                        "passed": not failures,
                    }
                except Exception as error:
                    failure = error
            except Exception as error:
                if witness_run is None:
                    raise
                failure = error
            if failure is not None:
                result = build_partial_report(
                    ny, prov, env, witness_run, counts, export, failure,
                    prototype_run=prototype_run)
            else:
                result = report
            if result_holder is not None:
                result_holder.append(result)
    except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
        if result is None and witness_run is not None and prov is not None:
            try:
                result = build_partial_report(
                    ny, prov, env, witness_run, counts, export, error,
                    prototype_run=prototype_run)
            except Exception:
                result = None
        if result is None:
            raise
        result.setdefault("interrupted_signal", int(error.signum))
        if not result.get("partial"):
            result.setdefault("interrupted_after_completion", True)
        if (result_holder is not None
                and not any(item is result for item in result_holder)):
            result_holder.append(result)
        return result
    return result


def _mark_interrupted_result(report, signum):
    report.setdefault("interrupted_signal", int(signum))
    if not report.get("partial"):
        report.setdefault("interrupted_after_completion", True)
    return report


def commit_report(output, report, args, *, forced_signal=None):
    """Serialize and write the report with signals blocked through fsync/close.

    A signal received during the final stderr display is also absorbed: the
    already committed report stays intact and the exit status remains
    ``128 + signal`` (143 for SIGTERM).  A repeated commit on an already
    committed output is idempotent and never fails with "not open".
    """
    text = None
    written = bool(getattr(output, "_committed", False))
    pending_signal = forced_signal
    while True:
        try:
            with BlockedSignals():
                if text is None:
                    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
                if not written:
                    output.write(text)
                    written = True
            break
        except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
            if pending_signal is None:
                pending_signal = int(error.signum)
            if written:
                break
        except (OSError, PrecisionError) as error:
            if written:
                break
            output.abort()
            print(f"bench_precision: {error}", file=sys.stderr)
            return 1
        except BaseException:
            if not written:
                output.abort()
            raise
    digest = None
    while digest is None:
        try:
            digest = sha256_file(args.out)
        except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
            if pending_signal is None:
                pending_signal = int(error.signum)
    signal_value = report.get("interrupted_signal")
    if signal_value is None and pending_signal is not None:
        signal_value = int(pending_signal)
    case = report.get("case")
    report_ny = case.get("ny", args.ny) if isinstance(case, dict) else args.ny
    text_size = len(text) if text is not None else getattr(
        output, "_written_size", None)
    if text_size is None:
        try:
            text_size = Path(args.out).stat().st_size
        except OSError:
            text_size = 0
    messages_done = False
    while not messages_done:
        try:
            with BlockedSignals():
                if signal_value is not None:
                    if report.get("partial"):
                        print(
                            f"bench_precision: interrupted by signal "
                            f"{signal_value}; partial report={args.out}",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"bench_precision: interrupted by signal "
                            f"{signal_value}; complete report preserved="
                            f"{args.out}",
                            file=sys.stderr,
                        )
                print(
                    f"report={args.out} ny={report_ny} "
                    f"passed={report['passed']} bytes={text_size} "
                    f"sha256={digest}",
                    file=sys.stderr,
                )
                messages_done = True
        except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
            if pending_signal is None:
                pending_signal = int(error.signum)
            signal_value = int(pending_signal)
    if signal_value is not None:
        return 128 + int(signal_value)
    return 0 if report["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int)
    parser.add_argument(
        "--diagnostic-1024", action="store_true",
        help=("explicit prototype-only ny=1024 diagnostic against the "
              "archived scale witness report (never replayed)"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.diagnostic_1024:
        if args.ny is not None and args.ny != DIAGNOSTIC_1024_NY:
            parser.error("--diagnostic-1024 supports only ny=1024")
    elif args.ny is None:
        parser.error("--ny is required unless --diagnostic-1024 is used")
    output = None
    report_holder = []
    try:
        with SignalGuard():
            with BlockedSignals():
                try:
                    output = ExclusiveOutput(args.out).open()
                except PrecisionError as error:
                    parser.error(str(error))
            try:
                if args.diagnostic_1024:
                    report = measure_diagnostic_1024(
                        result_holder=report_holder)
                else:
                    report = measure_compare(
                        args.ny, result_holder=report_holder)
            except (HarnessInterrupted,
                    witness_harness.HarnessInterrupted) as error:
                if report_holder:
                    report = _mark_interrupted_result(
                        report_holder[-1], error.signum)
                    return commit_report(
                        output, report, args, forced_signal=error.signum)
                output.abort()
                print(f"bench_precision: {error}", file=sys.stderr)
                return 128 + error.signum
            except (PrecisionError, preflight.PreflightError,
                    witness_harness.ScaleError, OSError) as error:
                output.abort()
                print(f"bench_precision: {error}", file=sys.stderr)
                return 2
            except BaseException:
                output.abort()
                raise
            return commit_report(output, report, args)
    except (HarnessInterrupted, witness_harness.HarnessInterrupted) as error:
        if report_holder:
            report = _mark_interrupted_result(
                report_holder[-1], error.signum)
            return commit_report(
                output, report, args, forced_signal=error.signum)
        if output is not None:
            output.abort()
        print(f"bench_precision: {error}", file=sys.stderr)
        return 128 + error.signum

if __name__ == "__main__":
    sys.exit(main())
