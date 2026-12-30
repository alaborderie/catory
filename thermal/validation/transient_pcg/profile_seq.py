"""Sequential transient campaign. Obtain P6 GO before execution."""

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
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

if __package__:
    from . import witness
else:
    import importlib.util
    _spec = importlib.util.spec_from_file_location("witness", Path(__file__).resolve().with_name("witness.py"))
    witness = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(witness)

THERMAL = Path(__file__).resolve().parents[2]
REPO = THERMAL.parent
TIMER = Path("/usr/bin/time")
PHASES = ("parse", "references", "assembly", "solve", "pcg", "post", "write", "total")


def blood_version():
    blood = Path(os.environ.get("BLOOD", Path.home() / ".local" / "bin" / "blood"))
    if blood.is_file() and os.access(blood, os.X_OK):
        try:
            return subprocess.check_output([str(blood), "--version"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return "unknown"


def source_digest():
    h = hashlib.sha256()
    files = [REPO / "workspace.blood"]
    files.extend(p for p in sorted((REPO / "fem").glob("*.blood")) if p.is_file())
    files.extend(p for p in sorted((THERMAL / "src").glob("*.blood")) if p.is_file())
    files.extend(
        (THERMAL / "validation" / "transient_pcg" / name)
        for name in ("PROTOCOL.md", "witness.py", "profile_seq.py")
    )
    for p in files:
        rel = p.relative_to(REPO).as_posix()
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def timing(stderr):
    lines = [line for line in stderr.splitlines() if line.startswith("timing ")]
    if len(lines) != 1:
        raise ValueError(f"expected one timing record: {stderr[-1500:]}")
    values = {}
    for field in lines[0].split()[1:]:
        key, sep, value = field.partition("=")
        if not sep or not key or not value or key in values:
            raise ValueError(f"invalid timing field {field!r}")
        values[key] = value
    if values.get("tasks") != "1":
        raise ValueError(f"expected tasks=1 in {lines[0]}")
    ns = {"tasks": 1}
    for phase in PHASES:
        key = phase + "_ns"
        if not values.get(key, "").isdecimal():
            raise ValueError(f"invalid or missing {key} in {lines[0]}")
        ns[key] = int(values[key])
    phase_sum = (ns["parse_ns"] + ns["references_ns"] + ns["assembly_ns"]
                 + ns["solve_ns"] + ns["write_ns"])
    if phase_sum != ns["total_ns"]:
        raise ValueError(f"phase sum {phase_sum} != total_ns {ns['total_ns']}")
    if ns["pcg_ns"] + ns["post_ns"] > ns["solve_ns"] or not ns["solve_ns"] or not ns["total_ns"]:
        raise ValueError(f"inconsistent solve timings {ns}")
    return ns


def run(binary, path):
    env = dict(PATH=os.defpath, LC_ALL="C", CATORY_THREADS="1", BLOOD_THREADS="1",
               CATORY_TIMING="1")
    cmd = [str(binary), str(path)]
    if TIMER.is_file():
        cmd = [str(TIMER), "-v", *cmd]
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, env=env)
    wall = time.perf_counter()-start
    stderr = proc.stderr.decode(errors="replace")
    if proc.returncode:
        raise RuntimeError(f"solver exit {proc.returncode}, no retry: {stderr[-3000:]}")
    ns = timing(stderr)
    if TIMER.is_file():
        rss, = [int(line.split(":")[-1]) for line in stderr.splitlines()
                if line.strip().startswith("Maximum resident set size (kbytes):")]
    else:
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if sys.platform == "darwin":
            rss /= 1024
    record = dict(ns, wall_s=wall, peak_rss_kib=rss,
                  pcg_share_of_solve=ns["pcg_ns"]/ns["solve_ns"],
                  pcg_share_of_total=ns["pcg_ns"]/ns["total_ns"])
    record.update({p+"_s": ns[p+"_ns"]/1e9 for p in PHASES})
    return record, proc.stdout


def dimensions(meta):
    """Structural rows for the connected cube, including consistent mass couplings."""
    fixed = meta["fixed"]
    used = set()
    for element in meta["elements"]:
        if any(i not in fixed for i in element):
            used.update(element)
    total = len(meta["nodes"])
    return dict(nodes=total, elements=len(meta["elements"]), free=total-len(fixed),
                used=len(used), blocks=(len(used)+4095)//4096)


def profile(args, n, steps, dt, path):
    model, meta = witness.generate_cube_model(n, dt, steps, modes=witness.MODES[args.modes])
    path.write_text(model)
    counts = dimensions(meta)
    runs = []
    for repeat in range(args.repeat):
        record, output = run(args.binary, path)
        digest = hashlib.sha256(output).hexdigest()
        if repeat == 0:
            baseline = digest
            parsed = witness.parse_transient_output(output.decode(), counts["nodes"],
                                                    counts["elements"], steps, dt)
            if any(b["solver"] != "cg" for b in parsed["steps"]):
                raise ValueError("expected CG")
            checks = witness.verify_transient_result(parsed, meta)
            final = parsed["steps"][-1]["temperature"]
            del parsed
        elif digest != baseline:
            raise ValueError(f"n={n} steps={steps} repeat={repeat+1}: stdout changed")
        del output
        for key in ("iterations", "true_residual_rel", "max_energy_err",
                    "final_max_discretization_err_K"):
            record[key] = checks[key]
        runs.append(record)
    dispersion = {}
    for key in runs[0]:
        samples = [r[key] for r in runs]
        dispersion[key] = dict(median=statistics.median(samples), min=min(samples), max=max(samples))
    return dict(n=n, dt=dt, steps=steps, **counts, stdout_sha256=baseline,
                verification=checks, runs=runs, dispersion=dispersion), final


def write_atomic(path, report):
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def campaign(args):
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((s.partition(":")[2].strip() for s in cpuinfo.read_text().splitlines()
                    if s.startswith("model name")), cpu)
    src_before = source_digest()
    bin_before = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=THERMAL, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "workspace.blood", "fem", "thermal/src",
             "thermal/validation/transient_pcg/PROTOCOL.md", "thermal/validation/transient_pcg/witness.py",
             "thermal/validation/transient_pcg/profile_seq.py"],
            cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        git_head, dirty = "no-git", None
    try:
        binary_rel = args.binary.relative_to(REPO).as_posix()
    except ValueError:
        binary_rel = f"<external>/{args.binary.name}"
    report = dict(status="partial",
                  git_head=git_head,
                  git_dirty=dirty,
                  blood_version=blood_version(),
                  source_sha256_before=src_before,
                  binary_sha256_before=bin_before,
                  binary_sha256=bin_before,
                  binary=binary_rel, cpu=cpu, system=platform.platform(),
                  available_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                  else os.cpu_count(), modes=args.modes, repeat=args.repeat,
                  pcg_ns_scope="wall time around fem.solve_planned (includes scaling, restarts and CG kernels; not pure parallelizable work)",
                  rss_source="GNU time" if TIMER.is_file() else "children high-water mark",
                  cases=[])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"cube.txt"
        fields = {}
        for n in args.sizes:
            case, final = profile(args, n, args.steps, args.dt, path)
            report["cases"].append(case)
            if args.out:
                write_atomic(args.out, report)
            if args.convergence:
                fields[n] = case["verification"]["steps"][-1]["spatial"]["l2_err_K"]
                if n == 12:
                    middle = final
        if args.convergence:
            report["spatial_orders"] = [math.log(fields[a]/fields[b])/math.log(b/a)
                                        for a, b in ((8, 12), (12, 16))]
            solutions = {8: middle}
            for steps in (4, 16):
                case, solutions[steps] = profile(args, 12, steps, 0.04/steps, path)
                report["cases"].append(case)
                if args.out:
                    write_atomic(args.out, report)
            differences = [math.dist(solutions[a], solutions[b])/math.sqrt(len(middle))
                           for a, b in ((4, 8), (8, 16))]
            report["temporal_rms_differences_K"] = differences
            report["temporal_order"] = math.log2(differences[0]/differences[1])
    src_after = source_digest()
    bin_after = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    report["source_sha256_after"] = src_after
    report["binary_sha256_after"] = bin_after
    if src_after != src_before or bin_after != bin_before:
        raise RuntimeError("source or binary changed during campaign")
    report["status"] = "complete"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=THERMAL/"build"/"thermal")
    parser.add_argument("--sizes", nargs="+", type=int, default=[8, 12, 16, 24, 32])
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--modes", choices=witness.MODES, default="multi")
    parser.add_argument("--convergence", action="store_true",
                        help="include fixed-end-time temporal cases and estimate orders")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--lock", type=Path, default=Path("/tmp/catory-heavy.lock"))
    parser.add_argument("--no-lock", action="store_true", help="external lock already held")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.repeat < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("require positive repeat and distinct sizes")
    if args.convergence and (args.modes != "single" or args.steps != 8 or args.dt != 0.005
                             or not {8, 12, 16}.issubset(args.sizes)):
        parser.error("--convergence requires --modes single, sizes 8 12 16 and default time grid")
    if args.out and args.out.exists():
        raise FileExistsError(f"refusing to overwrite existing output file: {args.out}")
    context = nullcontext() if args.no_lock else args.lock.open("a")
    with context as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = campaign(args)
        if args.out:
            write_atomic(args.out, report)
        else:
            print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"profile aborted: {error}")
