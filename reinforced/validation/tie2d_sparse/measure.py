"""Measure and verify raw coupled tie runs after P6 GO."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
try:
    import test_tie2d_coupled_sparse as tie
finally:
    sys.path.pop(0)

TIME = Path("/usr/bin/time")


def display_binary(path):
    repo_root = ROOT.parent
    try:
        return str(path.relative_to(repo_root))
    except ValueError:
        return f"<external>/{path.name}"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_memory(minimum):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            _, value, unit = line.split()
            if unit != "kB":
                raise RuntimeError(f"unknown MemAvailable unit {unit}")
            available = int(value) / 2**20
            if available < minimum:
                raise RuntimeError(f"MemAvailable {available:.3f} GiB below {minimum} GiB")
            return available
    raise RuntimeError("MemAvailable absent from /proc/meminfo")


def measure(args, folder, case, source, sparse, refusal=None):
    path = folder / "model.txt"
    path.write_text(source)
    stats = folder / "time.txt"
    command = [str(args.binary), str(path)]
    timed = os.access(TIME, os.X_OK)
    if timed:
        command = [str(TIME), "-v", "-o", str(stats), *command]
    times, peaks = [], []
    record = case.counts()
    step = None
    for _ in range(args.repeat):
        check_memory(args.min_mem_gib)
        start = time.perf_counter_ns()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env={**os.environ, "LC_ALL": "C"},
                              start_new_session=True) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=60)
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        times.append((time.perf_counter_ns()-start)/1e6)
        if timed:
            match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)",
                              stats.read_text())
            if not match:
                raise RuntimeError("missing peak RSS from /usr/bin/time -v")
            peaks.append(int(match[1]))
        else:
            peaks.append(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        if refusal:
            code, pattern = refusal
            if (proc.returncode != code or stdout
                    or not re.search(pattern, stderr, re.I)):
                raise RuntimeError(f"expected refusal {code}, got {proc.returncode} "
                                   f"with {len(stdout)} stdout bytes and {stderr!r}")
            record.update(exit_code=code, diagnostic=stderr.strip())
        else:
            if proc.returncode:
                raise RuntimeError(f"exit {proc.returncode} {stderr}")
            step, = tie.parse(stdout, case, sparse)
            record.update(tie.verify(case, step))
    record.update(wall_ms=dict(min=min(times), median=statistics.median(times),
                               max=max(times)), peak_rss_kib=max(peaks))
    return record, step


def benchmark(args, folder):
    solved, refused = {}, {}
    for size in (tie.SMALL, tie.LARGE):
        for name, case in tie.witnesses(size):
            key = f"{case.nx}x{case.ny}_{name}"
            if size == tie.SMALL:
                dense_record, dense = measure(args, folder, case, tie.model(case, None), False)
                solved[key+"_dense"] = dense_record
            record, sparse = measure(args, folder, case, tie.model(case), True)
            solved[key+"_sparse"] = record
            if size == tie.SMALL:
                diffs = list(tie.differences(dense, sparse, partial=case.partial))
                scaled, field, _ = max(diffs)
                _, absolute_field, absolute = max(diffs, key=lambda item: item[2])
                if scaled > tie.TOL:
                    raise RuntimeError(f"{key} mismatch in {field} ({scaled:g})")
                record["dense_vs_sparse"] = dict(max_scaled=scaled, field=field,
                                                 max_absolute=absolute,
                                                 absolute_field=absolute_field)
    for name, case, source, code, pattern in tie.refusals():
        refused[name], _ = measure(args, folder, case, source, name != "dense_cap",
                                   (code, pattern))
    return dict(binary=display_binary(args.binary),
                binary_sha256=file_sha256(args.binary),
                repeat=args.repeat, min_mem_gib=args.min_mem_gib,
                rss_source="GNU time" if os.access(TIME, os.X_OK) else "RUSAGE_CHILDREN",
                solved=solved, refused=refused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/reinforced")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--min-mem-gib", type=float, default=6.)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.repeat < 1 or not math.isfinite(args.min_mem_gib) or args.min_mem_gib < 0:
        parser.error("repeat must be positive and minimum memory finite and nonnegative")
    with ExitStack() as stack:
        if args.lock:
            lock = stack.enter_context(args.lock.open("a"))
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"lock busy {args.lock}")
        try:
            available = check_memory(args.min_mem_gib)
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            report = benchmark(args, folder)
            report["initial_mem_available_gib"] = available
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        except (OSError, RuntimeError, AssertionError, subprocess.TimeoutExpired) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
