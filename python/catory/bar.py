"""Standalone Python interface to the 1D elastic bar Blood solver (`./build/bar`).

All finite element assembly, solve and equilibrium verification happen in the
compiled Blood executable. This module validates SI inputs, locates the
executable without implicit PATH or CWD lookup, runs it directly without a
shell under bounded memory and optional wall-clock timeout, strictly validates
the complete ASCII nodal output, and returns immutable results.

Units (SI):
- ``length_m``: bar length in metres (> 0, normal f64).
- ``area_m2``: cross-sectional area in m^2 (> 0, normal f64).
- ``young_pa``: Young's modulus in Pa (> 0, normal f64).
- ``force_n``: signed axial tip force at x = L in N (0 or normal f64; positive pulls).
- ``elements``: integer element count in 1..1_000_000 (giving elements + 1 nodes).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import operator
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import time
from typing import Optional, Tuple, Union

from .errors import (
    BinaryNotFoundError,
    InputRejected,
    ModelError,
    OutputError,
    SolveFailed,
    SolverError,
)

MAX_ELEMENTS = 1_000_000
MIN_NORMAL = sys.float_info.min
DEFAULT_MAX_OUTPUT_BYTES = 256 * 1024 * 1024

_EPS = sys.float_info.epsilon
_PRINT_REL = 1e-11
_MAX_STDERR_BYTES = 64 * 1024
_MAX_STDERR_DRAIN_BYTES = 4 * 1024 * 1024
_READ_CHUNK_BYTES = 65536
_SELECT_SLICE_S = 60.0

_FLOAT_BYTES = rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_LINE_RE = re.compile(
    rb"^([0-9]+) (" + _FLOAT_BYTES + rb") (" + _FLOAT_BYTES + rb") (" + _FLOAT_BYTES + rb")$"
)
_NONZERO_MANTISSA_BYTES = re.compile(rb"^[+-]?0*\.?0*[1-9]")

PathLike = Union[str, os.PathLike]

__all__ = [
    "Bar1D",
    "BarNode",
    "BarResult",
    "MAX_ELEMENTS",
    "MIN_NORMAL",
    "find_binary",
    "solve",
]


def _short_repr(value: object) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1000:
        return f"<int with {value.bit_length()} bits>"
    try:
        text = repr(value)
    except ValueError:
        return f"<{type(value).__name__}>"
    if len(text) > 120:
        return text[:117] + "..."
    return text


def _validate_float(value: object, name: str, *, strictly_positive: bool) -> float:
    if isinstance(value, (bool, str, bytes, bytearray, memoryview)):
        raise ModelError(f"{name} must be a real number, got {_short_repr(value)}")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ModelError(f"{name} must be a real number, got {_short_repr(value)}") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite, got {result!r}")
    if strictly_positive:
        if not result > 0.0:
            raise ModelError(f"{name} must be greater than zero, got {result!r}")
        if result < MIN_NORMAL:
            raise ModelError(
                f"{name} must be in the normal f64 range (>= {MIN_NORMAL!r}), got {result!r}"
            )
    else:
        if result == 0.0:
            try:
                is_zero = bool(value == 0)
            except Exception:
                is_zero = False
            if not is_zero:
                raise ModelError(
                    f"{name} must be zero or in the normal f64 range (>= {MIN_NORMAL!r}), "
                    f"got non-zero value {_short_repr(value)} that underflows to 0.0"
                )
            return 0.0
        if abs(result) < MIN_NORMAL:
            raise ModelError(
                f"{name} must be zero or in the normal f64 range (>= {MIN_NORMAL!r}), got {result!r}"
            )
    return result


def _validate_elements(value: object) -> int:
    if isinstance(value, bool):
        raise ModelError(f"elements must be an integer, got {value!r}")
    try:
        count = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ModelError(f"elements must be an integer, got {_short_repr(value)}") from None
    if not 1 <= count <= MAX_ELEMENTS:
        raise ModelError(
            f"elements must be between 1 and {MAX_ELEMENTS}, got {_short_repr(count)}"
        )
    return count


def _validate_timeout(timeout: object) -> Optional[float]:
    if timeout is None:
        return None
    if isinstance(timeout, (bool, str, bytes, bytearray, memoryview)):
        raise ModelError(
            f"timeout must be a positive finite number or None, got {_short_repr(timeout)}"
        )
    try:
        seconds = float(timeout)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ModelError(
            f"timeout must be a positive finite number or None, got {_short_repr(timeout)}"
        ) from None
    if not (math.isfinite(seconds) and seconds > 0.0):
        raise ModelError(f"timeout must be positive and finite, got {seconds!r}")
    return seconds


def _validate_max_output_bytes(value: object, elements: int) -> int:
    if value is None:
        return min(DEFAULT_MAX_OUTPUT_BYTES, max(65536, (elements + 1) * 256))
    if isinstance(value, bool):
        raise ModelError(f"max_output_bytes must be a positive integer, got {value!r}")
    try:
        limit = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ModelError(
            f"max_output_bytes must be a positive integer, got {_short_repr(value)}"
        ) from None
    if limit < 1:
        raise ModelError(f"max_output_bytes must be >= 1, got {_short_repr(limit)}")
    return limit


def _tol_x(n: int) -> float:
    return max(1e-12, 4.0 * _EPS * n)


def _tol_u(n: int) -> float:
    return max(1e-9, 16.0 * _EPS * n * n)


def _tol_reaction(n: int) -> float:
    return max(1e-9, 64.0 * _EPS * n)


def _scale_fraction_pow2(value: Fraction, exp: int) -> Fraction:
    if exp >= 0:
        return value * (1 << exp)
    return value / (1 << (-exp))


def _ldexp_checked(value: float, exp: int, label: str) -> float:
    if not math.isfinite(value):
        raise OutputError(f"{label}: non-finite value {value!r}")
    try:
        scaled = math.ldexp(value, exp)
    except OverflowError:
        raise OutputError(f"{label}: value {value!r} out of scale") from None
    if not math.isfinite(scaled):
        raise OutputError(f"{label}: value {value!r} out of scale")
    return scaled


def _check_close(actual: float, expected: float, tolerance: float, label: str) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected) and math.isfinite(tolerance)):
        raise OutputError(
            f"{label}: non-finite comparison actual={actual!r}, expected={expected!r}, tol={tolerance!r}"
        )
    if not abs(actual - expected) <= tolerance:
        raise OutputError(
            f"{label}: got {actual!r}, expected {expected!r} +/- {tolerance:.3e}"
        )


def find_binary(binary: Optional[PathLike] = None) -> Path:
    """Locate the compiled 1D ``bar`` executable.

    Resolution priority:
    1. Explicit ``binary`` argument.
    2. ``CATORY_BAR`` environment variable.
    3. ``$CATORY_HOME/build/bar``.
    4. ``<source_tree>/build/bar`` when imported from the Catory source tree.

    An explicit setting that does not point to an executable file raises
    ``BinaryNotFoundError`` immediately without falling back. ``PATH`` and the
    current working directory are never searched implicitly.
    """
    if binary is not None:
        if isinstance(binary, (bool, int, float, bytes, bytearray)):
            raise ModelError(f"binary must be a path or None, got {_short_repr(binary)}")
        try:
            raw = os.fspath(binary)
        except TypeError:
            raise ModelError(f"binary must be a path or None, got {_short_repr(binary)}") from None
        if not isinstance(raw, str):
            raise ModelError(f"binary path must be text, got {_short_repr(binary)}")
        if not raw.strip():
            raise BinaryNotFoundError("binary argument is empty")
        origin = "binary argument"
        path = Path(raw)
    elif os.environ.get("CATORY_BAR"):
        origin = "CATORY_BAR"
        path = Path(os.environ["CATORY_BAR"])
    elif os.environ.get("CATORY_HOME"):
        origin = "CATORY_HOME"
        path = Path(os.environ["CATORY_HOME"]) / "build" / "bar"
    else:
        origin = "source tree"
        parents = Path(__file__).resolve().parents
        if (len(parents) <= 2 or parents[1].name != "python"
                or not (parents[2] / "src" / "main.blood").is_file()):
            raise BinaryNotFoundError(
                "bar solver not found (installed outside a Catory source tree). "
                "Build it with 'make bar' in the Catory repository, then pass binary=... "
                "or set CATORY_BAR or CATORY_HOME."
            )
        path = parents[2] / "build" / "bar"

    try:
        path = path.expanduser().absolute()
    except (RuntimeError, OSError) as error:
        raise BinaryNotFoundError(
            f"bar solver path from {origin} could not be resolved: {error}"
        ) from None
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise BinaryNotFoundError(
            f"bar solver not found or not executable at {path} (from {origin}). "
            "Build it with 'make bar' in the Catory repository, then pass binary=... "
            "or set CATORY_BAR or CATORY_HOME."
        )
    return path


def _signal_label(code: int) -> str:
    signum = -code
    try:
        name = signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"
    return f"{name} (signal {signum})"


def _failure(returncode: int, stderr: str) -> SolverError:
    detail = stderr.strip() or "no diagnostic"
    if returncode < 0:
        return SolverError(
            f"bar solver terminated by {_signal_label(returncode)}: {detail}",
            returncode=returncode,
            stderr=stderr.strip(),
        )
    if returncode == 2:
        return InputRejected(
            f"bar solver rejected the input: {detail}",
            returncode=2,
            stderr=stderr.strip(),
        )
    if returncode == 1:
        return SolveFailed(
            f"bar solver failed to solve: {detail}",
            returncode=1,
            stderr=stderr.strip(),
        )
    return SolverError(
        f"bar solver ended with status {returncode}: {detail}",
        returncode=returncode,
        stderr=stderr.strip(),
    )


def _kill_and_reap(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_process(
    executable: Path,
    argv: Tuple[str, str, str, str, str],
    *,
    timeout: Optional[float],
    max_output_bytes: int,
) -> bytes:
    cmd = [str(executable), *argv]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
    except OSError as error:
        raise BinaryNotFoundError(f"cannot execute {executable}: {error}") from None

    assert proc.stdout is not None
    assert proc.stderr is not None

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stderr_total = 0
    stderr_truncated = False
    deadline = time.monotonic() + timeout if timeout is not None else None

    selector = selectors.DefaultSelector()
    try:
        selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, "stderr")

        while selector.get_map():
            select_timeout: Optional[float] = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _kill_and_reap(proc)
                    raise SolverError(
                        f"bar solver exceeded the timeout of {timeout} s",
                        returncode=None,
                        stderr=stderr_buf.decode("utf-8", errors="replace").strip(),
                    )
                select_timeout = min(remaining, _SELECT_SLICE_S)

            events = selector.select(timeout=select_timeout)
            if not events:
                if deadline is not None and time.monotonic() < deadline:
                    continue
                _kill_and_reap(proc)
                raise SolverError(
                    f"bar solver exceeded the timeout of {timeout} s",
                    returncode=None,
                    stderr=stderr_buf.decode("utf-8", errors="replace").strip(),
                )

            for key, _ in events:
                chunk = os.read(key.fd, _READ_CHUNK_BYTES)
                if not chunk:
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                if key.data == "stdout":
                    if len(stdout_buf) + len(chunk) > max_output_bytes:
                        _kill_and_reap(proc)
                        raise OutputError(
                            f"bar solver stdout exceeded memory bound of {max_output_bytes} bytes"
                        )
                    stdout_buf.extend(chunk)
                else:
                    stderr_total += len(chunk)
                    if stderr_total > _MAX_STDERR_DRAIN_BYTES:
                        _kill_and_reap(proc)
                        raise SolverError(
                            f"bar solver stderr exceeded {_MAX_STDERR_DRAIN_BYTES} bytes",
                            returncode=None,
                            stderr=stderr_buf.decode("utf-8", errors="replace").strip(),
                        )
                    if len(stderr_buf) < _MAX_STDERR_BYTES:
                        take = _MAX_STDERR_BYTES - len(stderr_buf)
                        stderr_buf.extend(chunk[:take])
                        if len(chunk) > take:
                            stderr_truncated = True
                    else:
                        stderr_truncated = True

        while True:
            wait_timeout: Optional[float] = None
            if deadline is not None:
                remaining_wait = deadline - time.monotonic()
                if remaining_wait <= 0.0:
                    _kill_and_reap(proc)
                    raise SolverError(
                        f"bar solver exceeded the timeout of {timeout} s",
                        returncode=None,
                        stderr=stderr_buf.decode("utf-8", errors="replace").strip(),
                    )
                wait_timeout = min(remaining_wait, _SELECT_SLICE_S)
            try:
                returncode = proc.wait(timeout=wait_timeout)
                break
            except subprocess.TimeoutExpired:
                if deadline is not None and time.monotonic() < deadline:
                    continue
                _kill_and_reap(proc)
                raise SolverError(
                    f"bar solver exceeded the timeout of {timeout} s",
                    returncode=None,
                    stderr=stderr_buf.decode("utf-8", errors="replace").strip(),
                ) from None
    except BaseException:
        if proc.poll() is None:
            _kill_and_reap(proc)
        raise
    finally:
        for key in list(selector.get_map().values()):
            try:
                selector.unregister(key.fileobj)
            except (KeyError, ValueError):
                pass
            try:
                key.fileobj.close()
            except OSError:
                pass
        selector.close()

    stderr_text = stderr_buf.decode("utf-8", errors="replace")
    if stderr_truncated:
        stderr_text = stderr_text.rstrip() + " [stderr truncated]"

    if returncode != 0:
        raise _failure(returncode, stderr_text)

    return bytes(stdout_buf)


@dataclass(frozen=True)
class BarNode:
    """Nodal state of a 1D bar solution (SI units)."""

    index: int
    x_m: float
    u_m: float
    reaction_n: float


@dataclass(frozen=True)
class BarResult:
    """Validated nodal solution returned by `./build/bar` (SI units)."""

    length_m: float
    area_m2: float
    young_pa: float
    force_n: float
    elements: int
    nodes: Tuple[BarNode, ...]

    @property
    def x_m(self) -> Tuple[float, ...]:
        """Nodal coordinates x_i in metres."""
        return tuple(node.x_m for node in self.nodes)

    @property
    def u_m(self) -> Tuple[float, ...]:
        """Nodal axial displacements u_i in metres."""
        return tuple(node.u_m for node in self.nodes)

    @property
    def reaction_n(self) -> Tuple[float, ...]:
        """Nodal force residuals K u - f in newtons (-F at clamp, ~0 elsewhere)."""
        return tuple(node.reaction_n for node in self.nodes)

    @property
    def tip_displacement_m(self) -> float:
        """Axial displacement at the loaded end x = L (m)."""
        return self.nodes[-1].u_m

    @property
    def support_reaction_n(self) -> float:
        """Reaction force at the clamped end x = 0 (N)."""
        return self.nodes[0].reaction_n

    @property
    def max_free_residual_n(self) -> float:
        """Maximum absolute nodal residual on free nodes 1..n (N)."""
        return max((abs(node.reaction_n) for node in self.nodes[1:]), default=0.0)

    @property
    def equilibrium_error_n(self) -> float:
        """Absolute global force balance error |sum(reaction_n) + force_n| (N)."""
        if self.force_n == 0.0:
            return abs(math.fsum(node.reaction_n for node in self.nodes))
        _, f_exp = math.frexp(abs(self.force_n))
        total_s = math.fsum(
            [*(math.ldexp(node.reaction_n, -f_exp) for node in self.nodes),
             math.ldexp(self.force_n, -f_exp)]
        )
        return math.ldexp(abs(total_s), f_exp)

    @property
    def element_forces_n(self) -> Tuple[float, ...]:
        """Recomputed axial force k * (u_{e+1} - u_e) per element in newtons.

        If ``|force_n|`` is within a few ULPs of ``sys.float_info.max`` and
        1-ULP displacement rounding pushes ``k * (u_{e+1} - u_e)`` slightly
        beyond ``sys.float_info.max``, the value is computed in exact rational
        arithmetic and saturated to ``+/-sys.float_info.max`` rather than
        raising ``OverflowError``.
        """
        if self.force_n == 0.0:
            return (0.0,) * self.elements
        q_stiff = (
            Fraction(self.young_pa)
            * Fraction(self.area_m2)
            * self.elements
            / Fraction(self.length_m)
        )
        q_tip = (
            Fraction(self.force_n)
            * Fraction(self.length_m)
            / (Fraction(self.young_pa) * Fraction(self.area_m2))
        )
        _, u_exp = math.frexp(abs(float(q_tip)))
        _, f_exp = math.frexp(abs(self.force_n))
        k_dim = float(_scale_fraction_pow2(q_stiff, u_exp - f_exp))
        forces = []
        for e in range(self.elements):
            u0 = self.nodes[e].u_m
            u1 = self.nodes[e + 1].u_m
            u0_s = math.ldexp(u0, -u_exp)
            u1_s = math.ldexp(u1, -u_exp)
            try:
                axial = math.ldexp(k_dim * (u1_s - u0_s), f_exp)
            except OverflowError:
                q_axial = q_stiff * (Fraction(u1) - Fraction(u0))
                try:
                    axial = float(q_axial)
                except OverflowError:
                    axial = math.copysign(
                        sys.float_info.max, 1.0 if q_axial >= 0 else -1.0
                    )
            forces.append(axial)
        return tuple(forces)


def _parse_and_validate_output(
    raw_stdout: bytes,
    length_m: float,
    area_m2: float,
    young_pa: float,
    force_n: float,
    elements: int,
) -> Tuple[BarNode, ...]:
    if not raw_stdout or not raw_stdout.endswith(b"\n"):
        raise OutputError("bar solver output must be non-empty ASCII ending with '\\n'")

    expected_nodes = elements + 1
    line_count = raw_stdout.count(b"\n")
    if line_count != expected_nodes:
        raise OutputError(
            f"bar solver output has {line_count} lines, expected {expected_nodes}"
        )

    lines = raw_stdout[:-1].split(b"\n")
    nodes = []
    for i, line in enumerate(lines):
        match = _LINE_RE.match(line)
        if match is None:
            preview = line[:120].decode("ascii", errors="backslashreplace")
            raise OutputError(f"line {i + 1}: invalid strict ASCII nodal record {preview!r}")
        if match.group(1) != str(i).encode("ascii"):
            preview = match.group(1)[:40].decode("ascii", errors="backslashreplace")
            raise OutputError(f"line {i + 1}: expected node index {i}, got {preview!r}")
        raw_x, raw_u, raw_r = match.group(2), match.group(3), match.group(4)
        x_val = float(raw_x)
        u_val = float(raw_u)
        r_val = float(raw_r)
        if not (math.isfinite(x_val) and math.isfinite(u_val) and math.isfinite(r_val)):
            raise OutputError(f"line {i + 1}: non-finite value in nodal record")
        if (
            (x_val == 0.0 and _NONZERO_MANTISSA_BYTES.match(raw_x))
            or (u_val == 0.0 and _NONZERO_MANTISSA_BYTES.match(raw_u))
            or (r_val == 0.0 and _NONZERO_MANTISSA_BYTES.match(raw_r))
        ):
            raise OutputError(f"line {i + 1}: non-zero value underflowed to 0.0")
        if i > 0 and not x_val > nodes[-1].x_m:
            raise OutputError(
                f"node {i}: coordinate x_m={x_val!r} is not strictly greater than previous {nodes[-1].x_m!r}"
            )
        nodes.append(BarNode(index=i, x_m=x_val, u_m=u_val, reaction_n=r_val))

    _, len_exp = math.frexp(length_m)
    len_s = math.ldexp(length_m, -len_exp)
    x_tol_s = _tol_x(elements) * len_s

    if force_n == 0.0:
        for node in nodes:
            x_s = _ldexp_checked(node.x_m, -len_exp, f"node {node.index} x_m")
            _check_close(x_s, len_s * (node.index / elements), x_tol_s, f"node {node.index} x_m")
            _check_close(node.u_m, 0.0, 0.0, f"node {node.index} u_m")
            _check_close(node.reaction_n, 0.0, 0.0, f"node {node.index} reaction_N")
        return tuple(nodes)

    q_len = Fraction(length_m)
    q_area = Fraction(area_m2)
    q_young = Fraction(young_pa)
    q_force = Fraction(force_n)
    q_tip = q_force * q_len / (q_young * q_area)
    q_stiff = q_young * q_area * elements / q_len

    try:
        tip = float(q_tip)
    except OverflowError:
        raise OutputError("bar solver succeeded on a case whose tip displacement overflows f64") from None
    if not math.isfinite(tip) or tip == 0.0:
        raise OutputError(f"bar solver succeeded on an unrepresentable tip displacement ({tip!r})")

    _, u_exp = math.frexp(abs(tip))
    tip_s = math.ldexp(tip, -u_exp)
    _, f_exp = math.frexp(abs(force_n))
    f_s = math.ldexp(force_n, -f_exp)
    f_abs_s = abs(f_s)

    k_dim = float(_scale_fraction_pow2(q_stiff, u_exp - f_exp))
    if not math.isfinite(k_dim) or k_dim <= 0.0:
        raise OutputError(f"non-finite scaled stiffness: {k_dim!r}")

    u_tol_s = _tol_u(elements) * abs(tip_s)
    r_tol_s = _tol_reaction(elements) * f_abs_s

    u_scaled = []
    r_scaled = []
    for node in nodes:
        x_s = _ldexp_checked(node.x_m, -len_exp, f"node {node.index} x_m")
        u_s = _ldexp_checked(node.u_m, -u_exp, f"node {node.index} u_m")
        r_s = _ldexp_checked(node.reaction_n, -f_exp, f"node {node.index} reaction_N")
        _check_close(x_s, len_s * (node.index / elements), x_tol_s, f"node {node.index} x_m")
        if node.index == 0:
            _check_close(node.u_m, 0.0, 0.0, "node 0 u_m (clamped)")
        else:
            _check_close(u_s, tip_s * (node.index / elements), u_tol_s, f"node {node.index} u_m")
        expected_r_s = -f_s if node.index == 0 else 0.0
        _check_close(r_s, expected_r_s, r_tol_s, f"node {node.index} reaction_N")
        u_scaled.append(u_s)
        r_scaled.append(r_s)

    total_s = math.fsum(r_scaled)
    _check_close(total_s + f_s, 0.0, (elements + 1) * r_tol_s, "equilibrium")

    element_tol_s = max(1e-7, 2.0 * elements * _tol_u(elements)) * f_abs_s
    cum_r_s = 0.0
    cum_c_s = 0.0
    for e in range(elements):
        r_e = r_scaled[e]
        t = cum_r_s + r_e
        if abs(cum_r_s) >= abs(r_e):
            cum_c_s += (cum_r_s - t) + r_e
        else:
            cum_c_s += (r_e - t) + cum_r_s
        cum_r_s = t

        u0_s = u_scaled[e]
        u1_s = u_scaled[e + 1]
        axial_s = k_dim * (u1_s - u0_s)
        _check_close(axial_s, f_s, element_tol_s, f"element {e} axial force")

        expected_from_residuals_s = -(cum_r_s + cum_c_s)
        compat_tol_s = (
            _PRINT_REL * (f_abs_s + k_dim * (abs(u0_s) + abs(u1_s)))
            + 64.0 * _EPS * (e + 1) * f_abs_s
        )
        _check_close(
            axial_s,
            expected_from_residuals_s,
            compat_tol_s,
            f"element {e} axial force vs cumulative residual",
        )

    return tuple(nodes)


@dataclass(frozen=True)
class Bar1D:
    """Uniform 1D elastic bar clamped at x = 0 with axial force at x = L (SI units)."""

    length_m: float
    area_m2: float
    young_pa: float
    force_n: float
    elements: int = 1

    def __post_init__(self) -> None:
        length = _validate_float(self.length_m, "length_m", strictly_positive=True)
        area = _validate_float(self.area_m2, "area_m2", strictly_positive=True)
        young = _validate_float(self.young_pa, "young_pa", strictly_positive=True)
        force = _validate_float(self.force_n, "force_n", strictly_positive=False)
        count = _validate_elements(self.elements)
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "young_pa", young)
        object.__setattr__(self, "force_n", force)
        object.__setattr__(self, "elements", count)

    def argv(self) -> Tuple[str, str, str, str, str]:
        """Positional SI command-line arguments passed to `./build/bar`."""
        return (
            repr(self.length_m),
            repr(self.area_m2),
            repr(self.young_pa),
            repr(self.force_n),
            str(self.elements),
        )

    def solve(
        self,
        *,
        binary: Optional[PathLike] = None,
        timeout: Optional[float] = None,
        max_output_bytes: Optional[int] = None,
    ) -> BarResult:
        """Run `./build/bar` and return the validated nodal `BarResult`."""
        timeout_s = _validate_timeout(timeout)
        output_limit = _validate_max_output_bytes(max_output_bytes, self.elements)
        executable = find_binary(binary)
        raw_stdout = _run_process(
            executable,
            self.argv(),
            timeout=timeout_s,
            max_output_bytes=output_limit,
        )
        nodes = _parse_and_validate_output(
            raw_stdout,
            self.length_m,
            self.area_m2,
            self.young_pa,
            self.force_n,
            self.elements,
        )
        return BarResult(
            length_m=self.length_m,
            area_m2=self.area_m2,
            young_pa=self.young_pa,
            force_n=self.force_n,
            elements=self.elements,
            nodes=nodes,
        )


def solve(
    length_m: float,
    area_m2: float,
    young_pa: float,
    force_n: float,
    elements: int = 1,
    *,
    binary: Optional[PathLike] = None,
    timeout: Optional[float] = None,
    max_output_bytes: Optional[int] = None,
) -> BarResult:
    """Convenience wrapper: build `Bar1D(...)` and call `.solve(...)`."""
    model = Bar1D(
        length_m=length_m,
        area_m2=area_m2,
        young_pa=young_pa,
        force_n=force_n,
        elements=elements,
    )
    return model.solve(
        binary=binary,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
    )
