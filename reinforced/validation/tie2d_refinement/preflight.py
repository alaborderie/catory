"""Non-blocking exclusive heavy lock and strict memory preflight.

Execution of the Blood solver is only allowed after taking the shared
exclusive lock /tmp/catory-heavy.lock without waiting (an already-held lock is
a clear refusal) and checking both host MemAvailable and every finite
memory.high / memory.max limit on the full cgroup v2 ancestor chain (own cgroup
through the mount root, root included) against a minimum 4 GiB floor and the
model budget.  The preflight is repeated before every case.  Swap is recorded
but never counted as available memory.

Standard library only.  Parsers and cgroup inspection are injectable with text
and temporary directories so the offline tests never touch a solver or a real
heavy reservation.
"""

from __future__ import annotations

import fcntl
import math
from pathlib import Path

LOCK_PATH = Path("/tmp/catory-heavy.lock")

BASE_BYTES = 64 * 1024 * 1024
DENSE_BYTES_PER_DOF_SQUARED = 32
ELEMENT_BYTES = 256
PARSER_RECORD_BYTES = 2048
SAFETY_FACTOR = 2
RESERVE_BYTES = 256 * 1024 * 1024
MIN_AVAILABLE_BYTES = 4 * 1024 * 1024 * 1024


class PreflightError(RuntimeError):
    """Refused lock state, malformed host/cgroup data or insufficient memory."""


class HeavyLock:
    """Non-blocking exclusive flock on /tmp/catory-heavy.lock (or override)."""

    def __init__(self, path=LOCK_PATH):
        self.path = Path(path)
        self._stream = None

    def __enter__(self):
        self._stream = open(self.path, "a+b")
        try:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._stream.close()
            self._stream = None
            raise PreflightError(
                f"heavy lock is already held: {self.path} "
                "(do not wrap the pilot in an external flock)"
            ) from error
        except Exception:
            self._stream.close()
            self._stream = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._stream is not None:
                fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        finally:
            if self._stream is not None:
                self._stream.close()
                self._stream = None
        return False


def parse_positive_int(text, what):
    value_text = text.strip()
    if not value_text or not value_text.isascii() or not value_text.isdigit():
        raise PreflightError(f"{what} is not an unsigned integer")
    return int(value_text)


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
        value = parse_positive_int(fields[0], f"/proc/meminfo {key}")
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
        raise PreflightError(
            "cgroup v2 mount not verified: cgroup.controllers missing"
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
        if current == current.parent:
            raise PreflightError("cgroup v2 ancestor chain escaped the mount root")
    return resolved_root, chain


def _optional_line(node, name):
    try:
        return (node / name).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def cgroup_memory_report(cgroup_root, relative_path):
    """Check memory.high/memory.max minus memory.current at every ancestor.

    The chain is ordered from the current cgroup up to and including the
    mounted cgroup v2 root.  Any missing or malformed interface on a non-root
    level is refused; a root without the memory interface at all is accepted
    (memory controller not exposed there), otherwise a partial root is refused.
    """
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
                texts[name] = (node / name).read_text(encoding="utf-8")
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
        max_bytes = (
            None
            if max_text == "max"
            else parse_positive_int(max_text, f"memory.max at level {index}")
        )
        high_bytes = (
            None
            if high_text == "max"
            else parse_positive_int(high_text, f"memory.high at level {index}")
        )
        current_bytes = parse_positive_int(
            texts["memory.current"], f"memory.current at level {index}"
        )
        headroom_max = None if max_bytes is None else max_bytes - current_bytes
        headroom_high = (
            None if high_bytes is None else high_bytes - current_bytes
        )
        if headroom_max is not None:
            candidates.append((headroom_max, index, "memory.max"))
        if headroom_high is not None:
            candidates.append((headroom_high, index, "memory.high"))
        swap_current_text = _optional_line(node, "memory.swap.current")
        swap_max_text = _optional_line(node, "memory.swap.max")
        levels.append(
            {
                "level": index,
                "node": str(node),
                "memory_max_bytes": max_bytes,
                "memory_high_bytes": high_bytes,
                "memory_current_bytes": current_bytes,
                "headroom_max_bytes": headroom_max,
                "headroom_high_bytes": headroom_high,
                "swap_current_bytes": (
                    int(swap_current_text)
                    if swap_current_text and swap_current_text.isdigit()
                    else None
                ),
                "swap_max_bytes": (
                    int(swap_max_text)
                    if swap_max_text and swap_max_text.isdigit()
                    else None
                ),
            }
        )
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
        "ancestor_count": len(levels),
        "levels": levels,
        "mount_root_memory_interface": root_interface,
        "effective_headroom_bytes": effective_headroom,
        "limiting_constraint": limiting,
        "finite_limit_present": bool(candidates),
        "swap_excluded": True,
    }


def estimate_required_bytes(max_free_dofs, max_elements, max_output_records=0):
    """Conservative deterministic budget for the largest planned model.

    The Blood coupled solver assembles dense global/free tangent matrices.  A
    reserve of two 2D f64 matrices of size total_dof x total_dof is counted as
    DENSE_BYTES_PER_DOF_SQUARED * dofs^2, plus a per-element buffer, a parser
    record allowance for the Python lists built from stdout, and a fixed
    runtime base.  The estimate is doubled and a fixed reserve is added before
    comparing with the available memory.
    """
    for name, value in (
        ("max_free_dofs", max_free_dofs),
        ("max_elements", max_elements),
        ("max_output_records", max_output_records),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise PreflightError(f"{name} must be an integer")
        if value < 0:
            raise PreflightError(f"{name} must be non-negative")
    if max_free_dofs < 1 or max_elements < 1:
        raise PreflightError("model size must be positive")
    # Prescribed DOFs are a small fraction; guard against undercounting by
    # using a total-DOF allowance slightly above the free-DOF count.
    dofs = max_free_dofs + 64
    parser_bytes = PARSER_RECORD_BYTES * max_output_records
    estimate = (
        BASE_BYTES
        + DENSE_BYTES_PER_DOF_SQUARED * dofs * dofs
        + ELEMENT_BYTES * max_elements
        + parser_bytes
    )
    required = int(math.ceil(estimate * SAFETY_FACTOR)) + RESERVE_BYTES
    return {
        "max_free_dofs": max_free_dofs,
        "max_elements": max_elements,
        "max_output_records": max_output_records,
        "counted_total_dofs": dofs,
        "base_bytes": BASE_BYTES,
        "dense_bytes_per_dof_squared": DENSE_BYTES_PER_DOF_SQUARED,
        "element_bytes": ELEMENT_BYTES,
        "parser_record_bytes": PARSER_RECORD_BYTES,
        "parser_bytes": parser_bytes,
        "estimated_peak_bytes": estimate,
        "safety_factor": SAFETY_FACTOR,
        "reserve_bytes": RESERVE_BYTES,
        "required_bytes": required,
        "required_MiB": required / (1024 ** 2),
        "basis": (
            "fixed runtime base + two dense dof x dof f64 matrices + "
            "per-element buffer + per-output-record Python parser allowance; "
            "estimate doubled plus fixed reserve; conservative bound, not a "
            "measured Blood peak"
        ),
    }


def preflight_memory(
    required_bytes,
    *,
    min_available_bytes=MIN_AVAILABLE_BYTES,
    meminfo_text=None,
    proc_cgroup_text=None,
    cgroup_root=Path("/sys/fs/cgroup"),
):
    for name, value in (
        ("required_bytes", required_bytes),
        ("min_available_bytes", min_available_bytes),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise PreflightError(f"{name} must be an integer")
        if value < 0:
            raise PreflightError(f"{name} must be non-negative")
    threshold = max(required_bytes, min_available_bytes)
    try:
        if meminfo_text is None:
            meminfo_text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError as error:
        raise PreflightError("cannot read /proc/meminfo") from error
    host_total, host_available = parse_meminfo(meminfo_text)
    if host_available < threshold:
        raise PreflightError(
            "memory preflight refused: host MemAvailable "
            f"{host_available} bytes below required {threshold} bytes "
            f"(budget {required_bytes}, floor {min_available_bytes}; swap excluded)"
        )
    try:
        if proc_cgroup_text is None:
            proc_cgroup_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
    except OSError as error:
        raise PreflightError("cannot read /proc/self/cgroup") from error
    cgroup_path = parse_proc_cgroup(proc_cgroup_text)
    cgroup = cgroup_memory_report(cgroup_root, cgroup_path)
    ancestor_headroom = cgroup["effective_headroom_bytes"]
    if ancestor_headroom is not None and ancestor_headroom < threshold:
        raise PreflightError(
            "memory preflight refused: cgroup ancestor headroom "
            f"{ancestor_headroom} bytes below required {threshold} bytes "
            f"(limiting {cgroup['limiting_constraint']}; swap excluded)"
        )
    available_values = [host_available]
    if ancestor_headroom is not None:
        available_values.append(ancestor_headroom)
    effective_available = min(available_values)
    return {
        "host": {
            "memtotal_bytes": host_total,
            "memavailable_bytes": host_available,
        },
        "cgroup": cgroup,
        "effective_available_bytes": effective_available,
        "swap_excluded": True,
        "requested_bytes": required_bytes,
        "minimum_available_bytes": min_available_bytes,
        "required_bytes": threshold,
        "margin_bytes": effective_available - threshold,
        "margin_ok": True,
        "lock": {
            "path": str(LOCK_PATH),
            "held": "caller must hold the exclusive flock around preflight and solve",
        },
    }
