#!/usr/bin/env python3
"""Shared bounded-process helpers with signal-safe process-group cleanup.

Every child is started in its own session/process group.  On any exit path,
including SIGINT/SIGTERM/SIGHUP delivered to the driver while the child is
running or immediately after a normal leader exit, the whole process group is
SIGKILLed and the leader reaped before the exception unwinds out of the
caller's /tmp/catory-heavy.lock context.  The cleanup window is non-interruptible
(handlers absorb signals and signals are masked) so the exclusive lock is
never released while a child or background grandchild survives.
"""

from __future__ import annotations

import hashlib
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class HarnessError(RuntimeError):
    """Refused case, invalid output, failed guard, or failed check."""


class SignalExit(BaseException):
    """Driver terminated by SIGINT/SIGTERM/SIGHUP; unwinds cleanup before unlock."""

    def __init__(self, signum):
        super().__init__(f"terminated by signal {signum}")
        self.signum = signum


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_bounded(path, limit=65536):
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
            stream.seek(max(len(head), size - tail_len))
            tail = stream.read(tail_len)
        data = head[:head_len] + marker + tail
    return data[:limit].decode("utf-8", "replace")


def clean_environment(extra=None):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C",
        "LC_ALL": "C",
    }
    env.update(extra or {})
    return env


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def terminate_process_group(process, grace_s=10.0):
    """SIGKILL the child's whole process group and reap its leader."""
    if process is None:
        return
    pgid = process.pid
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait()
    # Give killed group members a brief moment to disappear/reap before unlock.
    deadline = time.monotonic() + 5.0
    while _group_alive(pgid) and time.monotonic() < deadline:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    if _group_alive(pgid):
        raise HarnessError(f"child process group {pgid} survived SIGKILL cleanup")


def execute_guarded(command, folder, name, *, extra_env=None, timeout=120.0,
                    address_limit_bytes=None, check=True):
    """One process under RLIMIT_AS and a bounded wall deadline, with GNU time.

    SIGINT/SIGTERM/SIGHUP are blocked across the launch window and the first
    delivered signal raises SignalExit while the child is alive; later or mixed
    signals do not raise again.  A signal arriving after the leader has been
    reaped or during cleanup (masked or occurring at any cleanup point) is
    recorded without raising so cleanup still kills any surviving background
    grandchild, then propagated as SignalExit after cleanup before any next
    launch.  Cleanup masks those signals, absorbs further signals throughout
    kill/wait/reap, and completes before propagating out of the caller's
    HeavyLock context, so the lock is never released with a child still alive.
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
    process = None
    started = time.monotonic()

    def on_signal(signum, _frame):
        nonlocal interrupted_signum
        if interrupted_signum is not None:
            return
        # Once the leader has been reaped (or cleanup is already underway), a
        # late signal must not abort the mandatory process-group cleanup
        # (normal exit can still leave a background grandchild in the group).
        # Record it, clean up fully, then propagate SignalExit after cleanup so
        # no subsequent launch runs.
        if cleanup_active:
            interrupted_signum = signum
            return
        if process is not None and process.returncode is not None:
            interrupted_signum = signum
            return
        interrupted_signum = signum
        raise SignalExit(signum)

    for signum in signals:
        try:
            old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, on_signal)
        except (ValueError, OSError):
            pass
    try:
        if has_mask:
            original_mask = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            def child_setup():
                if original_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
                limit_process()

            process = subprocess.Popen(
                full, stdout=stdout, stderr=stderr,
                env=clean_environment(extra_env),
                preexec_fn=child_setup, start_new_session=True,
            )
        if original_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, original_mask)
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            cleanup_active = True
            terminate_process_group(process)
            raise HarnessError(f"{name} exceeded bounded timeout {timeout}s")
        except BaseException:
            cleanup_active = True
            terminate_process_group(process)
            raise
    except BaseException:
        cleanup_active = True
        if process is not None and process.returncode is None:
            terminate_process_group(process)
        raise
    finally:
        cleanup_active = True
        try:
            if has_mask:
                try:
                    signal.pthread_sigmask(signal.SIG_BLOCK, signals)
                except (AttributeError, OSError):
                    pass
            if process is not None and process.returncode is None:
                terminate_process_group(process)
            # Make sure any killed group is gone before returning/unlocking,
            # including a leftover background grandchild after normal exit.
            if process is not None and process.returncode is not None:
                deadline = time.monotonic() + 5.0
                while _group_alive(process.pid) and time.monotonic() < deadline:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        break
                    time.sleep(0.01)
                if _group_alive(process.pid):
                    raise HarnessError(
                        f"child process group {process.pid} survived cleanup")
        finally:
            # Unblock while non-raising handlers are still installed so pending
            # mixed/extra signals from cleanup are swallowed, then restore.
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
    if interrupted_signum is not None:
        raise SignalExit(interrupted_signum)
    elapsed = time.monotonic() - started
    if returncode != 0 and check:
        message = read_bounded_diagnostic(err, 2000)
        raise HarnessError(f"{name} exit {returncode}: {message.strip()}")
    stats_text, stats_cut = read_bounded(stats, 4096)
    if stats_cut:
        raise HarnessError(f"{name} GNU time stats exceeded bound")
    lines = [
        line for line in stats_text.splitlines()
        if line.strip() and not line.startswith((
            "Command exited with", "Command terminated by"))
    ]
    if len(lines) != 1:
        raise HarnessError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise HarnessError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss_kib = int(fields[3])
    except ValueError as error:
        raise HarnessError("malformed GNU time stats") from error
    if not all(math.isfinite(v) and v >= 0 for v in (wall, user, system)) or rss_kib < 0:
        raise HarnessError("invalid GNU time stats")
    return {
        "returncode": returncode,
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
