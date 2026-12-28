#!/usr/bin/env python3
"""Measure sequential CSR Blood reference and distributed PKx ranks at ny=128.

Every heavy execution acquires the shared exclusive flock
/tmp/catory-heavy.lock and runs the strict host + all-ancestor cgroup memory
preflight under that lock (host MemAvailable and every cgroup v2 ancestor
memory.high/memory.max minus memory.current, swap excluded).  Each of the
three rounds runs the sequential reference first, then distributed 1, 2 and 4
rank processes, one Blood thread per process, with the same explicit number of
applications per trial.  Each trial launches separate local OS processes.

The safe build/check/test commands are documented in README.md: each takes
flock /tmp/catory-heavy.lock and runs the strict preflight under that same
lock.  This harness takes its own lock per heavy trial, so it must not be
wrapped in an external flock; a replay must use a fresh output path because
--out refuses an existing file and the historical results/ny128.json is kept
intact:

    python3 -I perf/phase5/distributed/bench_distributed.py \
        --out perf/phase5/distributed/results/ny128-replay.json

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(PHASE5))
import bench  # noqa: E402

sys.path.insert(0, str(HERE))
import distributed as dist  # noqa: E402

LOCK_PATH = Path("/tmp/catory-heavy.lock")
REFERENCE_BINARY_SHA256 = (
    "6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de"
)
REFERENCE_SOURCE_SHA256 = (
    "6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9"
)
DEFAULT_NY = 128
DEFAULT_APPS = 1000
DEFAULT_REPEATS = 3
PROCESS_COUNTS = (1, 2, 4)
CONFIGS = ("reference", "p1", "p2", "p4")


class BenchError(RuntimeError):
    """Invalid evidence or failed measurement."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_strict(ny, processes=1):
    """Strict preflight, conservative for `processes` independent ranks."""
    base = bench.preflight_memory(ny)
    estimate = base["estimated_peak_bytes"]
    required = int(math.ceil(
        estimate * bench.MEMORY_SAFETY_FACTOR * processes
    )) + bench.MEMORY_RESERVE_BYTES
    if base["effective_available_bytes"] < required:
        raise bench.PreflightError(
            "distributed memory preflight refused: required "
            f"{required} bytes (estimated peak {estimate} x safety "
            f"{bench.MEMORY_SAFETY_FACTOR} x {processes} processes + "
            f"{bench.MEMORY_RESERVE_BYTES} reserve), available "
            f"{base['effective_available_bytes']} bytes"
        )
    return {
        **base,
        "processes": processes,
        "required_bytes": required,
        "required_basis": (
            f"ceil({estimate} * {bench.MEMORY_SAFETY_FACTOR} * {processes}) "
            f"+ {bench.MEMORY_RESERVE_BYTES} reserve bytes"
        ),
    }


def summarize(values, fields):
    summary = {}
    medians = {}
    for field in fields:
        ordered = sorted(sample[field] for sample in values)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 0:
            median = (ordered[mid - 1] + ordered[mid]) / 2.0
        else:
            median = ordered[mid]
        summary[field] = {"median": median, "min": ordered[0], "max": ordered[-1]}
        medians[field] = median
    return summary, medians


def environment(rank_binary, reference_binary):
    blood_path = os.environ.get("BLOOD", str(Path.home() / ".local/bin/blood"))
    try:
        blood_version = subprocess.run(
            [blood_path, "--version"], stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=10,
        ).stdout.decode("utf-8", "replace").splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        blood_version = None
    return {
        "cpu": next(
            (line.split(":", 1)[1].strip()
             for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")),
            None,
        ),
        "logical_cpus": os.cpu_count(),
        "kernel": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": sys.version.split()[0],
        "blood": blood_version,
        "reference_binary_sha256": file_sha256(reference_binary),
        "rank_binary_sha256": file_sha256(rank_binary),
        "rank_source_sha256": file_sha256(HERE / "src" / "rank.blood"),
        "reference_source_sha256": file_sha256(
            HERE / "reference" / "src" / "main.blood"
        ),
        "harness_sha256": file_sha256(Path(__file__)),
        "library_sha256": file_sha256(HERE / "distributed.py"),
        "operator_source_matches_copy": (
            file_sha256(REPOSITORY / "perf" / "phase5" / "operator" / "src" / "main.blood")
            == REFERENCE_SOURCE_SHA256
        ),
    }


def local_layout(ny, bands):
    n = dist.counts(ny)
    row_dofs = n["row_dofs"]
    row_bytes = row_dofs * 8
    ranks = []
    total_owned = 0
    total_buf_bytes = 0
    for lo, hi in bands:
        has_down = lo > 0
        has_up = hi < n["rows"]
        owned_rows = hi - lo
        owned_dofs = owned_rows * row_dofs
        buf_rows = owned_rows + (1 if has_down else 0) + (1 if has_up else 0)
        buf_bytes = buf_rows * row_dofs * 8
        out_bytes = owned_dofs * 8
        total_owned += owned_dofs
        total_buf_bytes += buf_bytes
        ranks.append({
            "lo": lo,
            "hi": hi,
            "owned_rows": owned_rows,
            "owned_dofs": owned_dofs,
            "has_down": has_down,
            "has_up": has_up,
            "local_x_and_halo_bytes": buf_bytes,
            "local_out_bytes": out_bytes,
            "local_vectors_bytes": buf_bytes + out_bytes,
            "halo_bytes_per_app": row_bytes * (2 if has_down else 0) + row_bytes * (2 if has_up else 0),
        })
    p = len(bands)
    return {
        "ny": ny,
        "processes": p,
        "bands": [list(b) for b in bands],
        "row_dofs": row_dofs,
        "row_bytes": row_bytes,
        "total_owned_dofs": total_owned,
        "interfaces": p - 1,
        "halo_messages_per_app": 2 * (p - 1),
        "halo_bytes_per_app_total": 2 * (p - 1) * row_bytes,
        "local_vectors_bytes_total": total_buf_bytes + total_owned * 8,
        "ranks": ranks,
    }


def measure_case(
    *,
    ny=DEFAULT_NY,
    apps=DEFAULT_APPS,
    repeats=DEFAULT_REPEATS,
    rank_binary=None,
    reference_binary=None,
):
    if isinstance(apps, bool) or not isinstance(apps, int) or apps < 1:
        raise BenchError("applications must be a positive integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise BenchError("repeats must be a positive integer")
    if ny != DEFAULT_NY:
        # Keep this campaign explicitly bounded to the profiled small mesh.
        dist.counts(ny)
        if ny > 128:
            raise BenchError("ny above 128 is refused by the small-case cap")
    n = dist.counts(ny)
    rank_binary = Path(rank_binary) if rank_binary else HERE / "build" / "p5dist"
    reference_binary = (
        Path(reference_binary) if reference_binary
        else HERE / "build" / "operator-reference"
    )
    for label, path in (("rank", rank_binary), ("reference", reference_binary)):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise BenchError(f"{label} binary missing or not executable: {path}")
    if file_sha256(reference_binary) != REFERENCE_BINARY_SHA256:
        raise BenchError(
            "rebuilt reference binary SHA differs from 6432f9fe...: "
            f"{file_sha256(reference_binary)}"
        )
    if file_sha256(HERE / "reference" / "src" / "main.blood") != REFERENCE_SOURCE_SHA256:
        raise BenchError("reference source copy SHA differs from operator source")

    vector = dist.generate_vector(n["dofs"])
    vector_sha = hashlib.sha256(
        "".join(f"{v!r}\n" for v in vector).encode()
    ).hexdigest()
    bands_by_p = {
        1: dist.balanced_bands(ny, 1),
        2: dist.balanced_bands(ny, 2),
        4: dist.balanced_bands(ny, 4),
    }
    layouts = {p: local_layout(ny, bands_by_p[p]) for p in PROCESS_COUNTS}

    with bench.heavy_lock():
        initial_preflight = preflight_strict(ny, max(PROCESS_COUNTS))
    env = environment(rank_binary, reference_binary)
    load_before = [round(v, 1) for v in os.getloadavg()]
    samples = {name: [] for name in CONFIGS}
    digests = {name: set() for name in CONFIGS}
    final_values = {}
    preflights = []
    min_available_by_p = {p: None for p in PROCESS_COUNTS}
    rechecks = 0
    sequence = 0
    for round_number in range(1, repeats + 1):
        for name in CONFIGS:
            sequence += 1
            if name == "reference":
                processes = 1
                with bench.heavy_lock():
                    check = preflight_strict(ny, processes)
                    rechecks += 1
                    preflights.append({
                        "round": round_number,
                        "config": name,
                        "processes": processes,
                        "effective_available_bytes": check["effective_available_bytes"],
                        "required_bytes": check["required_bytes"],
                    })
                    result = dist.run_reference(
                        reference_binary, ny, apps, vector,
                        timeout=180.0, time_stats=True,
                    )
                method = "sequential CSR Blood reference"
            else:
                processes = int(name[1:])
                with bench.heavy_lock():
                    check = preflight_strict(ny, processes)
                    rechecks += 1
                    preflights.append({
                        "round": round_number,
                        "config": name,
                        "processes": processes,
                        "effective_available_bytes": check["effective_available_bytes"],
                        "required_bytes": check["required_bytes"],
                    })
                    min_available_by_p[processes] = min(
                        min_available_by_p[processes] or check["effective_available_bytes"],
                        check["effective_available_bytes"],
                    )
                    result = dist.run_distributed(
                        rank_binary, ny, apps, bands_by_p[processes], vector,
                        timeout=180.0, time_stats=True,
                    )
                method = f"local distributed {processes} rank process(es), 1 thread each"
            sample = {
                "round": round_number,
                "order": sequence,
                "method": method,
                "processes": processes,
                "wall_s": result["harness_wall_s"] if "harness_wall_s" in result else None,
                "load_1min": round(os.getloadavg()[0], 1),
                "output_sha256": result["output_sha256"],
            }
            if name == "reference":
                sample.update({
                    key: result[key] for key in (
                        "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib",
                        "peak_rss_MiB", "read_ns", "setup_ns", "assembly_ns",
                        "apply_ns", "write_ns", "total_ns", "checksum",
                    )
                })
                sample["apply_ns_per_app"] = result["apply_ns"] / apps
            else:
                ranks = result["ranks"]
                sample.update({
                    "harness_wall_s": result["harness_wall_s"],
                    "wall_s": result["harness_wall_s"],
                    "cpu_s": result["cpu_s_total"],
                    "peak_rss_kib_sum": result["peak_rss_kib_sum"],
                    "peak_rss_MiB_sum": result["peak_rss_MiB_sum"],
                    "peak_rss_MiB_max_rank": result["peak_rss_MiB_max_rank"],
                    "apply_ns_max_rank": max(r["apply_ns"] for r in ranks),
                    "apply_ns_min_rank": min(r["apply_ns"] for r in ranks),
                    "exchange_ns_max_rank": max(r["exchange_ns"] for r in ranks),
                    "compute_ns_max_rank": max(r["compute_ns"] for r in ranks),
                    "halo_bytes_per_app_total": result["halo_bytes_per_app_total"],
                    "halo_bytes_total": result["halo_bytes_total"],
                    "rank_output_sha256": [r["output_sha256"] for r in ranks],
                    "rank_wall_s": [r["wall_s"] for r in ranks],
                    "rank_rss_MiB": [r["peak_rss_MiB"] for r in ranks],
                    "rank_timings": ranks,
                })
                sample["apply_ns_per_app_max_rank"] = sample["apply_ns_max_rank"] / apps
            samples[name].append(sample)
            digests[name].add(result["output_sha256"])
            final_values[name] = result["values"]
            print(
                f"ny={ny} apps={apps} round={round_number} config={name} "
                f"wall={sample['wall_s']:.3f}s "
                f"rss={sample.get('peak_rss_MiB_sum', sample.get('peak_rss_MiB')):.1f}MiB",
                file=sys.stderr, flush=True,
            )

    failures = []
    summaries = {}
    medians_by_config = {}
    for name in CONFIGS:
        if len(samples[name]) != repeats:
            raise BenchError(f"{name} lacks repetitions")
        fields = (
            ["wall_s", "cpu_s", "peak_rss_MiB", "assembly_ns", "apply_ns", "total_ns",
             "apply_ns_per_app"]
            if name == "reference" else
            ["wall_s", "harness_wall_s", "cpu_s", "peak_rss_MiB_sum",
             "peak_rss_MiB_max_rank", "apply_ns_max_rank", "exchange_ns_max_rank",
             "compute_ns_max_rank", "apply_ns_per_app_max_rank",
             "halo_bytes_total"]
        )
        summary, medians = summarize(samples[name], fields)
        summaries[name] = summary
        medians_by_config[name] = medians
        if len(digests[name]) != 1:
            failures.append(f"{name} output changed across repetitions")

    distributed_shas = {next(iter(digests[name])) for name in ("p1", "p2", "p4")}
    if len(distributed_shas) != 1:
        failures.append("distributed output differs across process counts")

    gaps = {}
    for name in ("p1", "p2", "p4"):
        gap = dist.vector_gap(final_values["reference"], final_values[name])
        gaps[name] = gap
        if gap["relative_l2"] is None or gap["relative_l2"] > 1e-12:
            failures.append(f"{name} relative L2 error above 1e-12: {gap['relative_l2']!r}")
        if gap["max_over_scale"] > 1e-12:
            failures.append(
                f"{name} max/scale error above 1e-12: {gap['max_over_scale']!r}"
            )
        fixed = dist.fixed_dofs(ny)
        if any(final_values[name][dof] != 0.0 for dof in fixed):
            failures.append(f"{name} has nonzero fixed rows")

    # Local-vector array budget from actual partition geometry (no matrix).
    for p in PROCESS_COUNTS:
        layout = layouts[p]
        layout["halo_bytes_total"] = layout["halo_bytes_per_app_total"] * apps
    reference_csr_nnz = 4 * (
        n["nodes"]
        + 2 * n["nx"] * (ny + 1)
        + 2 * (n["nx"] + 1) * ny
        + 2 * n["nx"] * ny
    )
    report = {
        "schema": "catory-phase5-distributed-v1",
        "case": {
            "name": "pure bending, plane stress, T3, structured rectangular mesh",
            "ny": ny,
            "nx": n["nx"],
            "nodes": n["nodes"],
            "elements": n["elements"],
            "dofs": n["dofs"],
            "free_dofs": n["dofs"] - 3,
            "nnz_reference": reference_csr_nnz,
            "applications": apps,
            "rounds": repeats,
            "round_order": ["reference", "p1", "p2", "p4"],
            "threads_per_process": 1,
            "BLOOD_THREADS": "1",
            "CATORY_THREADS": "1",
            "vector_generator": (
                "64-bit LCG seed 0x6A09E667F3BCC909, value=((state>>11)/2^53)*2-1"
            ),
            "vector_sha256": vector_sha,
            "partitioning": {
                "rule": "contiguous node-row bands [lo, hi), contiguous cover of 0..ny",
                "balanced_bands": {str(p): [list(b) for b in bands_by_p[p]] for p in PROCESS_COUNTS},
            },
            "milestone_cap": {"max_ny": 128, "max_dofs": 70000},
        },
        "provenance": {
            "reference_binary_sha256": file_sha256(reference_binary),
            "expected_reference_binary_sha256": REFERENCE_BINARY_SHA256,
            "reference_source_sha256": file_sha256(
                HERE / "reference" / "src" / "main.blood"
            ),
            "expected_reference_source_sha256": REFERENCE_SOURCE_SHA256,
            "rank_binary_sha256": file_sha256(rank_binary),
            "rank_source_sha256": file_sha256(HERE / "src" / "rank.blood"),
            "harness_sha256": file_sha256(Path(__file__)),
            "library_sha256": file_sha256(HERE / "distributed.py"),
            "blood_source_sha256": file_sha256(HERE / "reference" / "src" / "main.blood"),
            "lock": {
                "path": str(LOCK_PATH),
                "mode": "exclusive flock (LOCK_EX) per heavy trial",
            },
        },
        "environment": env,
        "preflight": {
            **initial_preflight,
            "rechecks": rechecks,
            "rechecks_under_lock": True,
            "min_effective_available_bytes_by_processes": {
                str(p): min_available_by_p[p] for p in PROCESS_COUNTS
            },
            "trials": preflights,
            "lock_path": str(LOCK_PATH),
            "swap_excluded": True,
        },
        "load_average_before_after": [
            load_before, [round(v, 1) for v in os.getloadavg()],
        ],
        "configs": {
            name: {
                "samples": samples[name],
                "summary": summaries[name],
                "median": medians_by_config[name],
                "output_sha256": next(iter(digests[name])),
            }
            for name in CONFIGS
        },
        "distributed_vs_reference": gaps,
        "memory_and_volumes": {
            "method": (
                "per-rank GNU time peak RSS (KiB); sum is an upper bound if all "
                "ranks peak simultaneously; max rank reported separately; parent "
                "Python orchestrator memory is reported separately and not included "
                "in the per-rank sum"
            ),
            "orchestrator_self_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "orchestrator_self_peak_rss_MiB": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
            ),
            "theoretical_local_vectors": {str(p): layouts[p] for p in PROCESS_COUNTS},
            "notes": [
                "no global matrix is stored by a rank; CSR reference nnz only for comparison",
                "theoretical bytes count x buffer (owned rows plus halo rows) and owned output only",
                "GNU time RSS includes process runtime overhead and OS page granularity",
                "parent holds one input vector for the sequential reference and validation",
            ],
        },
        "failures": failures,
        "passed": not failures,
    }
    return report


def format_table(report):
    c = report["case"]
    lines = [
        f"ny={c['ny']} dofs={c['dofs']} apps={c['applications']} rounds={c['rounds']}",
        "| config | procs | wall s [min, max] | apply ms/app | exchange tot max ms | CPU s | RSS sum MiB | max rank MiB | halo MiB |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in CONFIGS:
        cfg = report["configs"][name]
        med = cfg["median"]
        wall = cfg["summary"]["wall_s"]
        if name == "reference":
            lines.append(
                f"| reference | 1 | {wall['median']:.3f} [{wall['min']:.3f}, {wall['max']:.3f}] "
                f"| {med['apply_ns_per_app'] / 1e6:.3f} | - | {med['cpu_s']:.2f} "
                f"| {med['peak_rss_MiB']:.1f} | {med['peak_rss_MiB']:.1f} "
                f"| - |"
            )
        else:
            lines.append(
                f"| {name} | {int(name[1:])} | {wall['median']:.3f} "
                f"[{wall['min']:.3f}, {wall['max']:.3f}] "
                f"| {med['apply_ns_per_app_max_rank'] / 1e6:.3f} "
                f"| {med['exchange_ns_max_rank'] / 1e6:.3f} "
                f"| {med['cpu_s']:.2f} | {med['peak_rss_MiB_sum']:.1f} "
                f"| {med['peak_rss_MiB_max_rank']:.1f} "
                f"| {cfg['summary']['halo_bytes_total']['median'] / (1024 ** 2):.2f} |"
            )
    for name, gap in report["distributed_vs_reference"].items():
        lines.append(
            f"{name} vs reference: L2 rel={gap['relative_l2']:.3e} "
            f"max/scale={gap['max_over_scale']:.3e}"
        )
    lines.append(f"passed={report['passed']} failures={report['failures']}")
    return "\n".join(lines)


def write_report(report, out):
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out is not None:
        with open(out, "x") as stream:
            stream.write(text)
    print(format_table(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    parser.add_argument("--apps", type=int, default=DEFAULT_APPS)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--rank-binary", type=Path, default=HERE / "build" / "p5dist")
    parser.add_argument(
        "--reference-binary", type=Path,
        default=HERE / "build" / "operator-reference",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} exists")
    try:
        report = measure_case(
            ny=args.ny, apps=args.apps, repeats=args.repeat,
            rank_binary=args.rank_binary, reference_binary=args.reference_binary,
        )
    except (bench.PreflightError, dist.DistributedError, BenchError) as error:
        print(f"p5dist-bench: {error}", file=sys.stderr)
        return 2
    write_report(report, args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
