#!/usr/bin/env python3
"""Run a build or heavy command under flock + strict preflight + hard guard.

Usage:
    python3 -I perf/phase5/parallel/run_locked.py [--timeout S] [--mib M] -- CMD ...

The exclusive /tmp/catory-heavy.lock is held from before preflight until after
the entire child process group has been killed and reaped on any exit path
(including SIGINT/SIGTERM).  This is the only build/measurement driver used by
the parallel lot; the vulnerable scale driver is not used.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parallel_common as common  # noqa: E402
import parallel_preflight as preflight  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--mib", type=int, default=4096,
                        help="hard RLIMIT_AS address-space guard in MiB")
    parser.add_argument("--build", action="store_true",
                        help="run build preflight instead of compute preflight")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("missing command after --")
    limit = args.mib * 1024 * 1024
    try:
        with preflight.HeavyLock():
            if args.build:
                check = preflight.preflight_build()
            else:
                check = preflight.preflight_memory(
                    args.ny, args.threads, allocated=True)
            with tempfile.TemporaryDirectory() as temporary:
                cost = common.execute_guarded(
                    command, temporary, "locked",
                    timeout=args.timeout, address_limit_bytes=limit,
                    extra_env={"HOME": os.environ.get("HOME", "")},
                )
                out, cut = common.read_bounded(cost["stdout_path"], 1 << 20)
                err, errcut = common.read_bounded(cost["stderr_path"], 1 << 20)
        if err:
            sys.stderr.write(err)
            if errcut:
                sys.stderr.write("[stderr truncated]\n")
        if out:
            sys.stdout.write(out)
            if cut:
                sys.stdout.write("[stdout truncated]\n")
        print(
            f"run_locked: ok wall_s={cost['wall_s']} rss_MiB={cost['peak_rss_MiB']} "
            f"guard_bytes={limit} timeout_s={args.timeout} "
            f"available_bytes={check['effective_available_bytes']} "
            f"required_bytes={check['required_bytes']} lock_released_after_reap=true",
            file=sys.stderr,
        )
    except common.SignalExit as error:
        return 128 + error.signum
    except (common.HarnessError, preflight.PreflightError) as error:
        print(f"run_locked: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
