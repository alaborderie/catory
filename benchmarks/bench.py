#!/usr/bin/env python3
"""End-to-end benchmark of the built ``./build/bar`` (Linux and macOS, stdlib only).

Run ``make bar`` first, then ``python3 benchmarks/bench.py``. See README.md.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASE = {"L_m": "2", "A_m2": "1e-4", "E_Pa": "210e9", "F_N": "1000"}
SIZES = (1000, 10000, 100000, 1000000)
# Acceptance bound on every normalised quantity, the engine's own equilibrium bound.
TOLERANCE = 1e-8

# The child is started by a fresh, small interpreter: on Linux a child's ru_maxrss
# starts from the peak of the process that spawned it, and this script gets large
# while it validates. posix_spawn + wait4 gives the usage of that one child.
LAUNCHER = """
import json, os, sys, time
out = sys.argv[1]
argv = sys.argv[2:]
actions = [(os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
           (os.POSIX_SPAWN_OPEN, 1, out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)]
start = time.perf_counter()
pid = os.posix_spawn(argv[0], argv, os.environ, file_actions=actions)
_, status, usage = os.wait4(pid, 0)
wall = time.perf_counter() - start
print(json.dumps([os.waitstatus_to_exitcode(status), wall, usage.ru_maxrss,
                  usage.ru_utime, usage.ru_stime]))
"""


class BenchError(Exception):
    pass


def shown(path):
    """A path as published in a report: inside the repository, or its name only."""
    path = Path(path).resolve()
    if path.is_relative_to(ROOT):
        return f"./{path.relative_to(ROOT).as_posix()}"
    return f"<external>/{path.name}"


def rss_bytes(ru_maxrss, system=None):
    """ru_maxrss is in bytes on macOS and in KiB on Linux."""
    system = system or platform.system()
    units = {"Darwin": 1, "Linux": 1024}
    if system not in units:
        raise BenchError(f"unsupported system for RSS units: {system}")
    return ru_maxrss * units[system]


def measure(argv, out, timeout):
    """Run ``argv`` with stdout in the file ``out``; return time and memory."""
    helper = subprocess.Popen(
        [sys.executable, "-I", "-S", "-c", LAUNCHER, str(out), *argv],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = helper.communicate(timeout=timeout)
    except BaseException:
        os.killpg(helper.pid, signal.SIGKILL)
        helper.communicate()
        raise
    if helper.returncode != 0:
        raise BenchError(f"launcher failed: {stderr.strip()[-500:]}")
    code, wall, maxrss, user, system = json.loads(stdout)
    if code != 0:
        raise BenchError(f"{argv} exited with {code}: {stderr.strip()[-500:]}")
    return {"wall_s": wall, "user_s": user, "sys_s": system, "rss_bytes": rss_bytes(maxrss)}


def verify(lines, length, area, young, force, n):
    """Check ``index x u reaction`` rows against u(x) = F x / (E A).

    Returns the normalised errors. Raises BenchError on a malformed table or when
    any of them exceeds TOLERANCE. The field is linear, so linear elements are
    exact at the nodes and these errors are rounding only.
    """
    if force == 0 or n < 1:
        raise BenchError("verification needs F != 0 and n >= 1")
    tip = force / young / area * length
    stiffness = young / length * area * n
    error_u = error_x = residual = residual_from_u = 0.0
    reaction = previous_u = previous_tension = None
    count = 0
    for line in lines:
        if count > n:
            raise BenchError(f"more than {n + 1} rows")
        fields = line.split()
        try:
            if len(fields) != 4 or int(fields[0]) != count:
                raise ValueError
            x, u, r = map(float, fields[1:])
        except ValueError:
            raise BenchError(f"bad row {count}: {line!r}") from None
        if not (math.isfinite(x) and math.isfinite(u) and math.isfinite(r)):
            raise BenchError(f"non finite value in row {count}: {line!r}")
        error_x = max(error_x, abs(x - length * (count / n)) / length)
        error_u = max(error_u, abs(u - tip * (count / n)) / abs(tip))
        if count == 0:
            reaction = r
        else:
            residual = max(residual, abs(r) / abs(force))
            tension = stiffness * (u - previous_u)
            if previous_tension is not None:  # equilibrium of node count - 1
                residual_from_u = max(residual_from_u, abs(previous_tension - tension) / abs(force))
            previous_tension = tension
        previous_u = u
        count += 1
    if count != n + 1:
        raise BenchError(f"expected {n + 1} rows, got {count}")
    # Loaded node: element tension must equal the applied force.
    residual_from_u = max(residual_from_u, abs(previous_tension - force) / abs(force))
    metrics = {
        "max_u_error": error_u,
        "max_x_error": error_x,
        "max_free_residual": residual,
        "max_free_residual_from_u": residual_from_u,
        "reaction_N": reaction,
        "reaction_error": abs(reaction + force) / abs(force),
    }
    for name, value in metrics.items():
        if name != "reaction_N" and not value <= TOLERANCE:
            raise BenchError(f"{name} = {value:.3e} exceeds {TOLERANCE:.0e}")
    return metrics


def first_line(command):
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, cwd=ROOT)
    except OSError:
        return None
    lines = done.stdout.strip().splitlines()
    return lines[0] if done.returncode == 0 and lines else None


def cpu_model():
    if platform.system() == "Darwin":
        return first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def metadata(binary, blood):
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":!benchmarks/results", ":!src/.blood"],
        capture_output=True, text=True, cwd=ROOT)
    return {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "commit": first_line(["git", "rev-parse", "HEAD"]),
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "python": platform.python_version(),
        "blood": first_line([blood, "--version"]),
        "clang": first_line(["clang", "--version"]),
        "make": first_line(["make", "--version"]),
    }


def benchmark(binary, sizes, repetitions, timeout, log=print):
    cases = []
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "bar.out"
        true = shutil.which("true")
        if not true:
            raise BenchError("`true` not found, cannot measure the RSS floor")
        floor = max(measure([true], out, timeout)["rss_bytes"] for _ in range(3))
        for n in sizes:
            argv = [str(binary), *CASE.values(), str(n)]
            measure(argv, out, timeout)  # warm-up, discarded
            runs = []
            for _ in range(repetitions):
                run = measure(argv, out, timeout)
                start = time.perf_counter()
                with out.open() as lines:
                    metrics = verify(lines, *map(float, CASE.values()), n)
                run["validation_s"] = time.perf_counter() - start
                run["output_bytes"] = out.stat().st_size
                runs.append({**run, **metrics})
            walls = [run["wall_s"] for run in runs]
            peak = max(run["rss_bytes"] for run in runs)
            case = {
                "free_dofs": n,
                "command": shlex.join([shown(binary), *argv[1:]]),
                "output_bytes": runs[0]["output_bytes"],
                "wall_s": {"median": statistics.median(walls), "min": min(walls), "max": max(walls)},
                "validation_s_median": statistics.median(run["validation_s"] for run in runs),
                "rss_peak_bytes": peak,
                # At or near the launcher's own floor, the figure is only an upper bound.
                "rss_is_upper_bound_only": peak <= 1.2 * floor,
                **{key: max(run[key] for run in runs) for key in (
                    "max_u_error", "max_x_error", "max_free_residual",
                    "max_free_residual_from_u", "reaction_error")},
                "reaction_N": runs[0]["reaction_N"],
                "runs": {key: [run[key] for run in runs] for key in (
                    "wall_s", "user_s", "sys_s", "validation_s", "rss_bytes")},
            }
            cases.append(case)
            log(f"n={n:>7}  wall {case['wall_s']['median']:.4f} s  "
                f"rss {peak / 2**20:.1f} MiB{' (<=)' if case['rss_is_upper_bound_only'] else ''}  "
                f"u err {case['max_u_error']:.2e}  residual {case['max_free_residual']:.2e}")
    return floor, cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "bar")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), help="free DOFs (= elements)")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300, help="seconds per run")
    parser.add_argument("--blood", default=str(Path.home() / ".local" / "bin" / "blood"))
    parser.add_argument("--output", type=Path, help="JSON file (default: benchmarks/results/...)")
    args = parser.parse_args(argv)
    if args.repetitions < 1 or any(not 1000 <= n <= 1000000 for n in args.sizes):
        parser.error("need --repetitions >= 1 and sizes from 1000 to 1000000")
    binary = args.binary.resolve()
    try:
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            raise BenchError(f"binary not found: {binary} (run `make bar`)")
        meta = metadata(binary, args.blood)
        floor, cases = benchmark(binary, args.sizes, args.repetitions, args.timeout)
    except (BenchError, subprocess.TimeoutExpired) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 1
    # Rebuilt from the parsed options, so that no local directory is published.
    command = ["python3", "benchmarks/bench.py"]
    for action in parser._actions:
        value = getattr(args, action.dest, action.default)
        if action.dest == "help" or value == action.default:
            continue
        values = value if isinstance(value, list) else [value]
        is_path = action.dest in ("binary", "blood", "output")
        command += [action.option_strings[0], *(shown(v) if is_path else str(v) for v in values)]
    built = binary == (ROOT / "build" / "bar").resolve()
    report = {
        "schema": 1,
        "scope": "end to end: process start, parsing, assembly, solve, engine checks, text "
                 "output to a temporary file. validation_s is this script, not included in wall_s.",
        "commands": (["make bar"] if built else []) + [shlex.join(command)],
        "case": CASE,
        "repetitions": args.repetitions,
        "warmup_runs": 1,
        "tolerance": TOLERANCE,
        "rss_floor_bytes": floor,
        "meta": meta,
        "cases": cases,
    }
    output = args.output or ROOT / "benchmarks" / "results" / (
        f"{platform.system()}-{platform.machine()}-{(meta['commit'] or 'nogit')[:7]}.json".lower())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(f"wrote {os.path.relpath(output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
