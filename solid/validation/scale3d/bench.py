#!/usr/bin/env python3
"""Runs the traction case on growing meshes, checks every output, writes JSON.

    make -C solid solid
    python3 -I solid/validation/scale3d/bench.py --out new.json

Before each mesh, memory, time and disk are extrapolated from the previous one.
The run stops if the machine has less than twice the predicted memory plus 2 GiB
available. Each process runs in a systemd user scope with a hard memory cap and
no swap, at nice 10.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GIB = 1024 ** 3


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_of(*command):
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    return done.stdout.strip() if done.returncode == 0 else None


# What the solver binary is built from.
ENGINE = ("fem", "solid/src", "solid/Makefile", "workspace.blood")


def source_state(root=ROOT, reference=None):
    """The revision and state of the sources. Without a Git checkout rooted here,
    they are unknown (None), never "not modified". The file digest needs no Git.
    With `reference`, a revision, the engine files must be exactly its own."""
    digest = hashlib.sha256()
    for name in ENGINE:
        top = root / name
        for path in sorted(top.rglob("*") if top.is_dir() else [top]):
            if path.is_file() and (path.suffix == ".blood" or path.name == "Makefile"):
                digest.update(f"{path.relative_to(root).as_posix()} {sha256(path)}\n".encode())

    def git(*command):
        try:
            done = subprocess.run(["git", *command], capture_output=True, text=True, cwd=root)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    here = top is not None and Path(top).resolve() == root.resolve()
    status = git("status", "--porcelain", "--untracked-files=all", "--", *ENGINE) if here else None
    matched = None
    if reference is not None:
        matched = git("rev-parse", "--verify", f"{reference}^{{commit}}") if status == "" else None
        if matched is None or git("diff", "--quiet", matched, "--", *ENGINE) is None:
            raise ValueError(f"cannot show that the engine sources are those of {reference}")
    return {
        "commit": git("rev-parse", "HEAD") if here else None,
        "engine_matches_commit": matched,
        "solver_sources_modified": None if status is None else status != "",
        "engine_sources_sha256": digest.hexdigest(),
    }


def meminfo(name):
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(name + ":"):
            return int(line.split()[1]) * 1024
    raise KeyError(name)


def environment():
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), None)
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "memory_GiB": round(meminfo("MemTotal") / GIB, 1),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "blood": text_of(str(Path.home() / ".local/bin/blood"), "--version"),
        "clang": (text_of("clang", "--version") or "").splitlines()[0],
    }


def measured(command, folder, stdout, cap, env=None):
    """One process under the memory cap: stderr, wall, CPU and peak RSS."""
    stats = folder / "time.txt"
    wrapped = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
               "nice", "-n", "10", "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats), *command]
    load = os.getloadavg()[0]
    with open(stdout, "w") as out:
        done = subprocess.run(wrapped, stdout=out, stderr=subprocess.PIPE, text=True, env={**os.environ, **(env or {})})
    if done.returncode != 0:
        raise SystemExit(f"{command[0]} exit {done.returncode}: {done.stderr.strip()[-500:]}")
    wall, user, system, rss = stats.read_text().split()
    return done.stderr, {"wall_s": float(wall), "cpu_s": round(float(user) + float(system), 2),
                         "peak_rss_MiB": round(int(rss) / 1024, 1), "load_1min_before": round(load, 1)}


def predict(previous, n):
    """Memory, files and time of mesh n from the last one measured. Memory, files
    and checking grow like the elements (n^3), the solve like n^4 because the
    iteration count grows like n."""
    size = (n / previous["cells_per_side"]) ** 3
    runs = previous["runs"]
    return {
        "solver_peak_rss_MiB": round(max(r["peak_rss_MiB"] for r in runs) * size),
        "solver_wall_s": round(max(r["wall_s"] for r in runs) * size * n / previous["cells_per_side"], 1),
        "verify_wall_s": round(previous["verify"]["wall_s"] * size, 1),
        "files_MiB": round((previous["model_bytes"] + previous["output_bytes"]) * size / 2 ** 20),
    }


def stage(n, threads, previous, folder, binary):
    record = {"cells_per_side": n}
    cap = GIB
    if previous:
        estimate = predict(previous, n)
        record["estimate"] = estimate
        need = 2 * estimate["solver_peak_rss_MiB"] * 2 ** 20 + 2 * GIB
        free_disk = shutil.disk_usage(folder).free
        print(f"n={n} estimate {estimate}", flush=True)
        if meminfo("MemAvailable") < need or free_disk < 3 * estimate["files_MiB"] * 2 ** 20 + 5 * GIB:
            raise SystemExit(f"n={n}: not enough available memory or disk, stopping")
        cap = max(GIB, 2 * estimate["solver_peak_rss_MiB"] * 2 ** 20)
    record["memory_available_GiB"] = round(meminfo("MemAvailable") / GIB, 1)
    record["memory_cap_MiB"] = cap // 2 ** 20

    model, output, report = folder / "model.txt", folder / "output.txt", folder / "report.json"
    check = [sys.executable, "-I", str(HERE / "tension.py")]
    _, record["generate"] = measured([*check, "generate", str(n), str(model)], folder, report, cap)
    record["model_bytes"] = model.stat().st_size
    record["model_sha256"] = sha256(model)

    record["runs"] = []
    for count in threads:
        stderr, sample = measured([str(binary), str(model)], folder, output, cap,
                                  env={"CATORY_THREADS": str(count), "CATORY_TIMING": "1"})
        fields = dict(field.split("=") for field in stderr.split()[1:])
        sample["threads_requested"] = count
        sample["tasks_used"] = int(fields.pop("tasks"))
        for name, value in fields.items():
            sample[name.removesuffix("_ns") + "_s"] = round(int(value) / 1e9, 3)
        sample["output_sha256"] = sha256(output)
        record["runs"].append(sample)
        print(f"n={n} run {sample}", flush=True)
    if len({r["output_sha256"] for r in record["runs"]}) != 1:
        raise SystemExit(f"n={n}: outputs differ between thread counts")
    record["output_bytes"] = output.stat().st_size

    _, record["verify"] = measured([*check, "verify", str(model), str(output)], folder, report, cap)
    record["figures"] = json.loads(report.read_text())
    print(f"n={n} verified {record['verify']} {record['figures']}", flush=True)
    return record


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--cells", type=int, nargs="+", default=[8, 16, 24, 32, 48, 69])
    args.add_argument("--threads", type=int, default=8)
    args.add_argument("--compare", type=int, nargs="*", default=[48, 69],
                      help="meshes also solved on 1 thread, whose output must be identical")
    args.add_argument("--binary", type=Path, default=ROOT / "solid/build/solid")
    args.add_argument("--work", default="/var/tmp", help="directory for the large temporary files")
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--engine-commit", help="refuse to run unless the engine files are those of this revision")
    options = args.parse_args()
    if options.out.exists():
        args.error(f"{options.out.name} exists: measurements are not overwritten")
    try:
        source = source_state(reference=options.engine_commit)
    except ValueError as error:
        args.error(str(error))

    result = {
        "case": "uniaxial traction on a T4 cube",
        "date": time.strftime("%Y-%m-%d"),
        "environment": environment(),
        "source": {
            **source,
            "binary_sha256": sha256(options.binary),
            "tension_py_sha256": sha256(HERE / "tension.py"),
            "bench_py_sha256": sha256(__file__),
        },
        "commands": [
            "make -C solid solid",
            "python3 -I solid/validation/scale3d/bench.py --cells " + " ".join(map(str, options.cells))
            + f" --threads {options.threads} --compare " + " ".join(map(str, options.compare))
            + (f" --engine-commit {options.engine_commit}" if options.engine_commit else "") + " --out OUT.json",
        ],
        "stages": [],
    }
    options.out.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    with tempfile.TemporaryDirectory(prefix="scale3d-", dir=options.work) as folder:
        for n in options.cells:
            threads = [options.threads] + ([1] if n in options.compare and options.threads != 1 else [])
            previous = stage(n, threads, previous, Path(folder), options.binary.resolve())
            result["stages"].append(previous)
            options.out.write_text(json.dumps(result, indent=1) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
