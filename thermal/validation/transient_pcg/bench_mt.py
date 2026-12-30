"""Benchmark transient thermal PCG against a verified sequential history. Requires P6 GO."""

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
THERMAL = HERE.parents[1]
REPO = THERMAL.parent
TIMER = Path("/usr/bin/time")
PHASES = ("parse_ns", "references_ns", "assembly_ns", "solve_ns", "write_ns")
FIELDS = {"tasks", *PHASES, "pcg_ns", "post_ns", "total_ns"}
_spec = importlib.util.spec_from_file_location("witness", HERE / "witness.py")
witness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(witness)


def available_cpus():
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def blood_version():
    blood = Path(os.environ.get("BLOOD", Path.home() / ".local" / "bin" / "blood"))
    if blood.is_file() and os.access(blood, os.X_OK):
        try:
            return subprocess.check_output([str(blood), "--version"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return "unknown"


def source_digest():
    digest = hashlib.sha256()
    paths = [REPO / "workspace.blood"]
    paths.extend(sorted((REPO / "fem").glob("*.blood")))
    paths.extend(sorted((THERMAL / "src").glob("*.blood")))
    paths.extend(HERE / name for name in ("PROTOCOL.md", "bench_mt.py", "profile_seq.py", "witness.py"))
    for path in paths:
        if path.is_file():
            digest.update(path.relative_to(REPO).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def dimensions(meta):
    fixed = meta["fixed"]
    used = set()
    for element in meta["elements"]:
        if any(index not in fixed for index in element):
            used.update(element)
    nodes = len(meta["nodes"])
    return dict(nodes=nodes, elements=len(meta["elements"]), free=nodes-len(fixed),
                used=len(used), blocks=(len(used)+4095)//4096)


def timing(stderr, threads, blocks):
    lines = [line for line in stderr.splitlines() if line.startswith("timing ")]
    if len(lines) != 1:
        raise ValueError(f"expected a single timing record: {stderr[-1500:]}")
    values = {}
    for field in lines[0].split()[1:]:
        key, _, value = field.partition("=")
        if key not in FIELDS or key in values or not value.isascii() or not value.isdecimal():
            raise ValueError(f"invalid timing field {field!r}")
        values[key] = int(value)
    if values.keys() != FIELDS:
        raise ValueError(f"missing timing fields {FIELDS - values.keys()}")
    if sum(values[key] for key in PHASES) != values["total_ns"]:
        raise ValueError(f"phase sum differs from total: {values}")
    if not values["pcg_ns"] or values["pcg_ns"] + values["post_ns"] > values["solve_ns"]:
        raise ValueError(f"inconsistent solve timings: {values}")
    expected_tasks = min(threads, blocks)
    if values["tasks"] != expected_tasks:
        raise ValueError(f"expected tasks={expected_tasks}, got {values['tasks']} for threads={threads}, blocks={blocks}")
    return values


def run(binary, path, threads, blocks, force_parallel):
    env = dict(PATH=os.defpath, LC_ALL="C", CATORY_THREADS=str(threads),
               BLOOD_THREADS=str(threads), CATORY_TIMING="1")
    if force_parallel:
        env["CATORY_PARALLEL_MIN"] = "0"
    cmd = [str(binary), str(path)]
    use_timer = TIMER.is_file() and os.access(TIMER, os.X_OK)
    if use_timer:
        cmd = [str(TIMER), "-v", *cmd]
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, env=env)
    wall = time.perf_counter() - start
    stderr = proc.stderr.decode(errors="replace")
    if proc.returncode:
        raise RuntimeError(f"solver exit {proc.returncode}, no retry: {stderr[-3000:]}")
    record = timing(stderr, threads, blocks)
    if use_timer:
        rss, = [int(line.partition(":")[2]) for line in stderr.splitlines()
                if line.strip().startswith("Maximum resident set size (kbytes):")]
    else:
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if sys.platform == "darwin":
            rss /= 1024
    record.update(wall_s=wall, peak_rss_kib=rss)
    return record, proc.stdout


def measure(args, path, meta, counts, threads, ref_parsed, baseline):
    n = meta["n"]
    force = n < args.default_threshold_from
    runs = []
    for repeat in range(args.repeat):
        record, output = run(args.binary, path, threads, counts["blocks"], force)
        digest = hashlib.sha256(output).hexdigest()
        if repeat == 0:
            first_digest = digest
            parsed = witness.parse_transient_output(output.decode(), counts["nodes"],
                                                    counts["elements"], args.steps, args.dt)
            if any(step["solver"] != "cg" for step in parsed["steps"]):
                raise ValueError("expected CG throughout the history")
            if threads == 1:
                checks = witness.verify_transient_result(parsed, meta)
                ref_parsed = parsed
            else:
                checks = witness.verify_transient_result(
                    parsed, meta, reference_parsed=ref_parsed, mt_tol_k=1e-10)
            del parsed
        elif digest != first_digest or record["tasks"] != runs[0]["tasks"]:
            raise ValueError(f"n={n} threads={threads} repeat={repeat+1}: stdout or tasks changed")
        del output
        runs.append(record)

    metrics = {}
    for key in runs[0]:
        if key != "tasks":
            samples = [run[key] for run in runs]
            metrics[key] = dict(median=statistics.median(samples), min=min(samples), max=max(samples))
    ref_sha256 = first_digest if threads == 1 else baseline["stdout_sha256"]
    if first_digest != ref_sha256:
        raise ValueError(f"n={n} threads={threads}: stdout differs from 1-thread reference")
    case = dict(n=n, **counts, threads=threads, tasks=runs[0]["tasks"],
                parallel_min=0 if force else 50000, runs=runs, metrics=metrics, checks=checks,
                stdout_sha256=first_digest, ref_sha256=ref_sha256,
                exact_stdout_match=first_digest == ref_sha256)
    reference = metrics if threads == 1 else baseline["metrics"]
    for phase in ("total", "solve", "pcg", "wall"):
        key = "wall_s" if phase == "wall" else phase + "_ns"
        case["speedup_" + phase] = reference[key]["median"] / metrics[key]["median"]
    return case, ref_parsed


def checkpoint(path, report, *, initial=False):
    if path is None:
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if initial:
            # Atomically claim the output name without replacing an earlier campaign.
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def campaign(args):
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((s.partition(":")[2].strip() for s in cpuinfo.read_text().splitlines()
                    if s.startswith("model name")), cpu)
    try:
        binary_rel = args.binary.relative_to(REPO).as_posix()
    except ValueError:
        binary_rel = f"<external>/{args.binary.name}"
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "workspace.blood", "fem", "thermal/src",
             "thermal/validation/transient_pcg/PROTOCOL.md", "thermal/validation/transient_pcg/witness.py",
             "thermal/validation/transient_pcg/profile_seq.py", "thermal/validation/transient_pcg/bench_mt.py"],
            cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        git_head, dirty = "no-git", None
    report = dict(status="partial",
                  git_head=git_head,
                  git_dirty=dirty,
                  blood_version=blood_version(),
                  cpu=cpu,
                  system=platform.platform(),
                  available_cpus=available_cpus(),
                  rss_source="GNU time" if TIMER.is_file() and os.access(TIMER, os.X_OK) else "children high-water mark",
                  pcg_ns_scope="wall time around fem.solve_planned (includes scaling, restarts and CG kernels; not pure parallelizable work)",
                  source_sha256=source_digest(),
                  binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                  binary=binary_rel, sizes=args.sizes, threads=args.threads,
                  dt=args.dt, steps=args.steps, modes=args.modes, repeat=args.repeat,
                  default_threshold_from=args.default_threshold_from, cases=[])
    checkpoint(args.out, report, initial=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        for n in args.sizes:
            model, meta = witness.generate_cube_model(
                n, args.dt, args.steps, modes=witness.MODES[args.modes])
            path.write_text(model)
            del model
            counts = dimensions(meta)
            baseline = ref_parsed = None
            for threads in args.threads:
                case, ref_parsed = measure(args, path, meta, counts, threads, ref_parsed, baseline)
                if threads == 1:
                    baseline = case
                report["cases"].append(case)
                checkpoint(args.out, report)
            del ref_parsed, meta
    report["source_sha256_after"] = source_digest()
    report["binary_sha256_after"] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    if (report["source_sha256_after"] != report["source_sha256"] or
            report["binary_sha256_after"] != report["binary_sha256"]):
        checkpoint(args.out, report)
        raise RuntimeError("source or binary changed during campaign")
    report["status"] = "complete"
    checkpoint(args.out, report)
    if args.out is None:
        print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=THERMAL / "build" / "thermal")
    parser.add_argument("--sizes", nargs="+", type=int, default=[24, 36])
    default_threads = [1, 2, 4, 8]
    cpus = available_cpus()
    if cpus not in default_threads and 1 <= cpus <= 4096:
        default_threads.append(cpus)
    parser.add_argument("--threads", nargs="+", type=int, default=default_threads)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--modes", choices=witness.MODES, default="multi")
    parser.add_argument("--default-threshold-from", type=int, default=36)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lock", type=Path, default=Path("/tmp/catory-heavy.lock"))
    parser.add_argument("--no-lock", action="store_true")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.threads[0] != 1 or any(not 1 <= t <= 4096 for t in args.threads):
        parser.error("--threads must start with 1 and contain values in 1..4096")
    if len(set(args.threads)) != len(args.threads):
        parser.error("--threads must contain distinct counts")
    if min(args.sizes) < 2 or args.repeat < 1 or not 1 <= args.steps <= 100000:
        parser.error("expected sizes >= 2, repeat >= 1 and steps in 1..100000")
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt must be finite and positive")
    if args.out and os.path.lexists(args.out):
        parser.error(f"refusing to overwrite {args.out}")
    with (nullcontext() if args.no_lock else args.lock.open("a")) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"benchmark aborted: {error}")
