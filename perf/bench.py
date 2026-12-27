#!/usr/bin/env python3
"""Repeated timings of ``build/bar`` for several thread counts and mesh sizes.

    make bar && python3 -I perf/bench.py --out perf/results/<name>.json

Each round runs every configuration once, in a shuffled order, so that a change
of machine load hits all of them. Reported times are medians over the rounds,
with the minimum and maximum of ``wall``. The phase times come from the
program itself (``CATORY_TIMING=1``), ``wall`` from outside. Peak RSS and CPU
time need GNU time (``/usr/bin/time``, ``gtime`` or ``time`` in ``PATH``);
without it they are absent from the report and shown as ``-``.
The bench always sets ``CATORY_PARALLEL_MIN=0``, overriding the caller and the
engine default of 50000 rows: a request above 1 is parallel at every size that
has more than one 4096-row block, unlike a default run of ``bar``.
``requested`` is ``CATORY_THREADS``. ``effective`` is the ``threads=`` value of
the timing line: the most blocks formatted at once (bounded by the number of
4096-row blocks and by the pool width), not a count of OS threads.
Output goes to ``/dev/null`` or, with ``--sink file``, to a file in a private
temporary directory: the script never takes an output path for the rows, and
``--out`` refuses to replace an existing file. All configurations of a size must
give identical bytes, checked once before the rounds and, with ``--sink file``,
after every timed run. ``--base PATH`` adds another build of ``bar`` (no timing
line) to the rounds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PHYSICS = ("2", "1e-4", "210e9", "1000")
GNU_TIME_CANDIDATES = ("/usr/bin/time", "gtime", "time")
IMPOSED = {"CATORY_PARALLEL_MIN": "0", "CATORY_TIMING": "1"}


def find_gnu_time(candidates=None):
    """Path of a GNU time, or None. BSD and BusyBox ``time`` lack its format option."""
    for name in GNU_TIME_CANDIDATES if candidates is None else candidates:
        path = shutil.which(name)
        if not path:
            continue
        try:
            done = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and "GNU" in done.stdout + done.stderr:
            return path
    return None


def command_output(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return None


def filesystem(path):
    return command_output("findmnt", "-n", "-o", "FSTYPE", "-T", str(path))


def environment(binary, blood):
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = command_output("sysctl", "-n", "machdep.cpu.brand_string")
    memory = None
    if hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "memory_bytes": memory,
        "blood": command_output(blood, "--version"),
        "python": platform.python_version(),
        "commit": command_output("git", "rev-parse", "HEAD"),
        "dirty": bool(command_output("git", "status", "--porcelain", "--", "src", "Makefile", "perf/bench.py")),
        "script_sha256": digest(Path(__file__)),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "load_average_before": os.getloadavg(),
    }


def run_once(binary, n, threads, sink, rss_file, gnu_time):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CATORY_", "BLOOD_"))}
    if threads is not None:
        env.update(IMPOSED, CATORY_THREADS=str(threads))
    command = [str(binary), *PHYSICS, str(n)]
    if gnu_time:
        command = [gnu_time, "-f", "%M %U %S", "-o", rss_file, *command]
    load = os.getloadavg()[0]
    with open(sink, "wb") as out:
        start = time.perf_counter_ns()
        done = subprocess.run(command, stdout=out, stderr=subprocess.PIPE, env=env, check=True)
        wall = time.perf_counter_ns() - start
    sample = {"wall_ns": wall, "load_1m": round(load, 2)}
    if gnu_time:
        rss, user, system = Path(rss_file).read_text().split()[-3:]
        sample["rss_kib"] = int(rss)
        sample["cpu_ns"] = round((float(user) + float(system)) * 1e9)
    for line in done.stderr.decode().splitlines():
        if line.startswith("timing "):
            sample.update((k, int(v)) for k, v in (f.split("=") for f in line.split()[1:]))
    if "threads" in sample:
        sample["effective_threads"] = sample.pop("threads")
    return sample


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_json(report):
    """Indented JSON with each sample on one line."""
    samples = [r.pop("samples") for r in report["results"]]
    for index, r in enumerate(report["results"]):
        r["samples"] = f"@{index}@"
    text = json.dumps(report, indent=1)
    for index, runs in enumerate(samples):
        lines = ",\n".join("    " + json.dumps(run, separators=(",", ":")) for run in runs)
        text = text.replace(f'"@{index}@"', f"[\n{lines}\n   ]")
        report["results"][index]["samples"] = runs
    return text + "\n"


def result(n, requested, sha256, runs):
    """One configuration. ``requested`` is None for the ``--base`` build."""
    effective = {run.get("effective_threads") for run in runs}
    if len(effective) != 1:
        raise SystemExit(f"n={n}, requested {requested}: effective threads varied: {effective}")
    return {
        "n": n,
        "build": "base" if requested is None else "bar",
        "requested_threads": requested,
        "effective_threads": effective.pop(),
        "output_sha256": sha256,
        "median": {k: statistics.median(r[k] for r in runs) for k in runs[0] if k != "effective_threads"},
        "wall_min_ns": min(r["wall_ns"] for r in runs),
        "wall_max_ns": max(r["wall_ns"] for r in runs),
        "samples": runs,
    }


def table(report):
    print("fem = assembly + solve + check, sequential at any thread count. format is the parallel kernel.")
    print("effective = most blocks formatted at once, as reported by the engine; speedup is against requested 1.\n")
    print("| n | requested | effective | fem (seq) | format | write | total | wall [min, max] | speedup | CPU | peak RSS MiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    reference = {r["n"]: r["median"]["wall_ns"] for r in report["results"] if r["requested_threads"] == 1}
    for r in report["results"]:
        m = r["median"]
        fem = "-"
        if "solve_ns" in m:
            total = statistics.median(s["assembly_ns"] + s["solve_ns"] + s["check_ns"] for s in r["samples"])
            fem = f"{total / 1e6:.2f}"
        requested = r["requested_threads"] or r["build"]
        effective = r["effective_threads"] or "-"
        phases = [f"{m[k] / 1e6:.2f}" if k in m else "-" for k in ("format_ns", "write_ns", "total_ns")]
        speedup = f"{reference[r['n']] / m['wall_ns']:.2f}" if r["n"] in reference else "-"
        cpu = f"{m['cpu_ns'] / 1e6:.0f}" if "cpu_ns" in m else "-"
        rss = f"{m['rss_kib'] / 1024:.1f}" if "rss_kib" in m else "-"
        print(f"| {r['n']} | {requested} | {effective} | {fem} | {' | '.join(phases)} "
              f"| {m['wall_ns'] / 1e6:.2f} [{r['wall_min_ns'] / 1e6:.2f}, {r['wall_max_ns'] / 1e6:.2f}] "
              f"| {speedup} | {cpu} | {rss} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "bar")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--blood", default=shutil.which("blood") or str(Path.home() / ".local/bin/blood"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 20000, 100000, 1000000])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, os.cpu_count()])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--sink", choices=("devnull", "file"), default="devnull", help="where bar writes its rows")
    parser.add_argument("--base-label", help="provenance of --base, e.g. its commit")
    parser.add_argument("--out", type=Path, help="JSON report, must not exist yet")
    args = parser.parse_args()
    binary = args.binary.resolve()
    if args.out and args.out.exists():
        parser.error(f"--out {args.out} exists, not replacing it")

    gnu_time = find_gnu_time()
    report = {"environment": environment(binary, args.blood), "rounds": args.rounds,
              "gnu_time": gnu_time is not None, "imposed_env": IMPOSED,
              "sink": args.sink, "physics": PHYSICS, "sizes": args.sizes, "requested_threads": args.threads,
              "results": []}
    if args.base:
        report["base"] = {"label": args.base_label, "binary_sha256": digest(args.base)}
    order = random.Random(0)
    with tempfile.TemporaryDirectory() as scratch:
        rss_file = os.path.join(scratch, "rss")
        check = os.path.join(scratch, "rows")
        sink = os.devnull
        if args.sink == "file":
            sink = os.path.join(scratch, "sink")
            report["environment"]["sink_filesystem"] = filesystem(scratch)
        for n in args.sizes:
            configs = [(str(t), binary, t) for t in sorted(set(args.threads))]
            if args.base:
                configs.append(("base", args.base.resolve(), None))
            digests = set()
            for _, program, threads in configs:
                run_once(program, n, threads, check, rss_file, gnu_time)
                digests.add(digest(check))
                with open(check, "rb") as rows:
                    if sum(1 for _ in rows) != n + 1:
                        raise SystemExit(f"n={n}: wrong number of rows")
            if len(digests) != 1:
                raise SystemExit(f"n={n}: outputs differ between configurations")
            samples = {name: [] for name, _, _ in configs}
            for _ in range(args.rounds):
                order.shuffle(configs)
                for name, program, threads in configs:
                    samples[name].append(run_once(program, n, threads, sink, rss_file, gnu_time))
                    if args.sink == "file" and digest(sink) not in digests:
                        raise SystemExit(f"n={n}, threads={name}: timed run gave other bytes")
            for name in sorted(samples, key=lambda s: (s == "base", len(s), s)):
                requested = None if name == "base" else int(name)
                report["results"].append(result(n, requested, next(iter(digests)), samples[name]))
    report["environment"]["load_average_after"] = os.getloadavg()

    env = report["environment"]
    print(f"{env['cpu']}, {env['logical_cpus']} logical CPUs, {env['blood']}")
    print(f"load before {env['load_average_before']}, after {env['load_average_after']}")
    print(f"{args.rounds} rounds, rows written to {args.sink}. Times in ms, medians.")
    print("CATORY_PARALLEL_MIN=0 is imposed: the default 50000-row threshold does not apply here.")
    if not gnu_time:
        print("No GNU time found: CPU and peak RSS are not measured.")
    table(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "x") as out:
            out.write(to_json(report))


if __name__ == "__main__":
    main()
