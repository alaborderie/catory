#!/usr/bin/env python3
"""Measure the isolated CSR reference and matrix-free T3 operators on ny=128.

The binary is a standalone Blood program under perf/phase5/operator/ (no
solver package is modified).  Every heavy execution is wrapped in the shared
exclusive flock /tmp/catory-heavy.lock and preceded, under that lock, by the
strict host and ancestor-cgroup memory preflight from perf/phase5/bench.py.
Each of the three rounds runs the sequential CSR reference first and the
matrix-free prototype second, both with the same documented number of Kx
applications and one Blood thread.

    flock /tmp/catory-heavy.lock make -C perf/phase5/operator operator
    python3 -I perf/phase5/operator/bench_operator.py --out perf/phase5/operator/results/ny128.json

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(PHASE5))
import bench  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

LOCK_PATH = Path("/tmp/catory-heavy.lock")
HISTORICAL_REPORT_SHA256 = (
    "0e367a1c20350aa4f709a2f2bc609941270ab7140d8b89cd12d2b6427cf56b33"
)
HISTORICAL_HARNESS_SHA256 = (
    "34be56ad66a2ca3f217f46855357739e6debcf04a413b08cc3dc811fe499a1bb"
)
HISTORICAL_BINARY_SHA256 = (
    "6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de"
)
HISTORICAL_BLOOD_SOURCE_SHA256 = (
    "6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9"
)
DEFAULT_NY = 128
DEFAULT_APPS = 1000
DEFAULT_REPEATS = 3
OPERATOR_MODES = ("reference", "prototype")
MILESTONE_MAX_NY = 128
MILESTONE_MAX_DOFS = 70000
TARGET_DOFS = 10_000_000

TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) apps=([0-9]+) read_ns=([0-9]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) apply_ns=([0-9]+) write_ns=([0-9]+) "
    r"total_ns=([0-9]+) checksum=([-+0-9.eE]+)$"
)
TIMING_FIELDS = (
    "read_ns", "setup_ns", "assembly_ns", "apply_ns", "write_ns", "total_ns",
)
SUMMARY_FIELDS = (
    "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib",
    "peak_rss_MiB", "read_ns", "setup_ns", "assembly_ns", "apply_ns",
    "write_ns", "total_ns", "apply_ns_per_app", "checksum",
)


class OperatorError(RuntimeError):
    """Invalid input, refused case, or untrustworthy evidence."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_bounded(path, limit=65536):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def generate_vector(dofs, seed=0x6A09E667F3BCC909):
    """Deterministic non-trivial vector in [-1, 1) from a 64-bit LCG."""
    if isinstance(dofs, bool) or not isinstance(dofs, int) or dofs < 1:
        raise OperatorError("dofs must be a positive integer")
    state = seed & ((1 << 64) - 1)
    values = []
    mask = (1 << 64) - 1
    for _ in range(dofs):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        values.append(((state >> 11) / float(1 << 53)) * 2.0 - 1.0)
    if not any(values):
        raise OperatorError("generated vector is identically zero")
    return values


def check_case_allowed(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise OperatorError("ny must be an integer")
    try:
        counts = bending.counts(ny)
    except ValueError as error:
        raise OperatorError(str(error)) from error
    if ny > MILESTONE_MAX_NY or counts["dofs"] > MILESTONE_MAX_DOFS:
        raise OperatorError(
            f"refused ny={ny} ({counts['dofs']} dofs): cap is "
            f"ny<={MILESTONE_MAX_NY} and dofs<={MILESTONE_MAX_DOFS}; "
            "no large campaign or 10M run is enabled"
        )
    if counts["nodes"] > bench.PARSER_MAX_NODES or counts["elements"] > bench.PARSER_MAX_ELEMENTS:
        raise OperatorError(
            f"refused ny={ny}: parser ceiling exceeded "
            f"({counts['nodes']} nodes, {counts['elements']} elements)"
        )
    return counts


def structured_degrees(ny):
    """Number of neighbours including self, summed over all nodes."""
    if isinstance(ny, bool) or not isinstance(ny, int) or ny < 2 or ny % 2:
        raise OperatorError("ny must be an even integer at least 2")
    nx = 2 * ny
    nodes = (nx + 1) * (ny + 1)
    degree_sum = (
        nodes
        + 2 * nx * (ny + 1)
        + 2 * (nx + 1) * ny
        + 2 * nx * ny
    )
    return degree_sum


def structured_nnz(ny):
    """Exact number of CSR entries in the structured pattern."""
    return 4 * structured_degrees(ny)


def target_ny_for_dofs(target=TARGET_DOFS):
    ny = 2
    while True:
        dofs = bending.counts(ny)["dofs"]
        if dofs >= target:
            return ny
        ny += 2


def project_memory(ny=DEFAULT_NY, target_dofs=TARGET_DOFS):
    """Measured-mesh array counts and core array projection to target_dofs."""
    counts = bending.counts(ny)
    dofs = counts["dofs"]
    nnz = structured_nnz(ny)
    return {
        "basis": (
            "array bytes only; text I/O temporaries in the prototype CLI and "
            "Blood runtime overhead are additional measured terms"
        ),
        "measured_mesh": {
            "ny": ny,
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": dofs,
            "free_dofs": dofs - 3,
            "nnz": nnz,
            "nnz_per_dof": nnz / dofs,
        },
        "projected_target": projected_budget(target_dofs),
    }


def projected_budget(target_dofs=TARGET_DOFS):
    """Core array budget for a mesh with at least target_dofs total dofs.

    Structured pattern nnz/dof ~14 for large meshes.  CSR stores start (u64),
    col (u64) and val (f64) = 24 bytes per nnz plus 8 bytes per row.  The
    matrix-free operator needs two vectors x and out (16 bytes per dof); a
    five-vector PCG working set (x, residual, direction, product, work) is
    40 bytes per dof and needs no stored mesh, connectivity or diagonal in
    this homogeneous prototype (the diagonal has a closed form).
    """
    ny = target_ny_for_dofs(target_dofs)
    counts = bending.counts(ny)
    dofs = counts["dofs"]
    nnz = structured_nnz(ny)
    csr_array_bytes = (dofs + 1) * 8 + nnz * (8 + 8)
    prototype_operator_bytes = 2 * dofs * 8
    prototype_pcg_vectors_bytes = 5 * dofs * 8
    return {
        "target_dofs": target_dofs,
        "ny": ny,
        "nodes": counts["nodes"],
        "elements": counts["elements"],
        "dofs": dofs,
        "free_dofs": dofs - 3,
        "nnz": nnz,
        "parser_node_cap": bench.PARSER_MAX_NODES,
        "exceeds_current_parser_node_cap": counts["nodes"] > bench.PARSER_MAX_NODES,
        "csr_array_bytes": csr_array_bytes,
        "csr_array_MiB": csr_array_bytes / (1024 ** 2),
        "prototype_operator_arrays_bytes": prototype_operator_bytes,
        "prototype_operator_arrays_MiB": prototype_operator_bytes / (1024 ** 2),
        "prototype_pcg_vectors_bytes": prototype_pcg_vectors_bytes,
        "prototype_pcg_vectors_MiB": prototype_pcg_vectors_bytes / (1024 ** 2),
        "csr_over_prototype_operator_ratio": csr_array_bytes / prototype_operator_bytes,
        "note": (
            "projection only; no 10M mesh is generated, stored or run. "
            "The current plane parser cap of 1M nodes would refuse this mesh; "
            "a future 10M driver must generate cells without storing the mesh."
        ),
    }


def parse_timing(stderr_text, mode, ny, apps, counts):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1 or other:
        raise OperatorError("unexpected operator stderr output")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise OperatorError("malformed operator timing line")
    text_mode = match.group(1)
    values = [int(match.group(i)) for i in range(2, 13)]
    checksum = float(match.group(13))
    got_mode = text_mode
    got_ny, got_nodes, got_elements, got_dofs, got_apps = values[:5]
    if (got_mode, got_ny, got_nodes, got_elements, got_dofs, got_apps) != (
        mode, ny, counts["nodes"], counts["elements"], counts["dofs"], apps,
    ):
        raise OperatorError("operator timing line does not match the request")
    if not math.isfinite(checksum):
        raise OperatorError("operator checksum is not finite")
    result = {
        "mode_internal": got_mode,
        "ny": got_ny,
        "nodes": got_nodes,
        "elements": got_elements,
        "dofs": got_dofs,
        "apps": got_apps,
        "checksum": checksum,
    }
    names = ("read_ns", "setup_ns", "assembly_ns", "apply_ns", "write_ns", "total_ns")
    for name, value in zip(names, values[5:]):
        if value < 0:
            raise OperatorError(f"negative timing field {name}")
        result[name] = value
    phase_sum = sum(result[name] for name in names[:-1])
    if phase_sum > result["total_ns"]:
        raise OperatorError("operator phase times exceed total_ns")
    return result


def parse_time_file(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise OperatorError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise OperatorError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss = int(fields[3])
    except ValueError as error:
        raise OperatorError("malformed GNU time stats") from error
    if not all(math.isfinite(value) and value >= 0 for value in (wall, user, system)):
        raise OperatorError("non-finite or negative GNU time")
    if rss < 0:
        raise OperatorError("negative GNU time RSS")
    return {
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss,
        "peak_rss_MiB": round(rss / 1024, 1),
    }


def load_vector(path):
    values = []
    with open(path) as stream:
        for line in stream:
            if not line.strip():
                continue
            value = float(line)
            if not math.isfinite(value):
                raise OperatorError("non-finite operator output")
            values.append(value)
    return values


def vector_gap(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise OperatorError("output vectors have different lengths")
    scale = max(max((abs(v) for v in reference), default=0.0), 1e-300)
    sum_sq = 0.0
    norm_sq = 0.0
    max_abs = 0.0
    for a, b in zip(reference, candidate):
        diff = b - a
        max_abs = max(max_abs, abs(diff))
        sum_sq += diff * diff
        norm_sq += a * a
    return {
        "relative_l2": math.sqrt(sum_sq / norm_sq) if norm_sq > 0 else None,
        "max_abs": max_abs,
        "max_over_scale": max_abs / scale,
    }


def execute_operator(binary, mode, ny, apps, vector_path, folder):
    out = folder / f"{mode}.out"
    err = folder / f"{mode}.err"
    stats = folder / f"{mode}.time"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env.update({
        "BLOOD_THREADS": "1",
        "CATORY_THREADS": "1",
    })
    load_before = os.getloadavg()[0]
    command = [
        "/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats),
        str(binary), mode, str(ny), str(apps), str(vector_path),
    ]
    try:
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            done = subprocess.run(command, stdout=stdout, stderr=stderr, env=env)
    except OSError as error:
        raise OperatorError(f"cannot start operator or /usr/bin/time: {error}") from error
    if done.returncode != 0:
        message, _ = read_bounded(err, 2000)
        raise OperatorError(
            f"{mode} exit {done.returncode}: {message.strip()}"
        )
    stderr_text, truncated = read_bounded(err)
    if truncated:
        raise OperatorError("operator stderr exceeded the bounded limit")
    stats_text, truncated = read_bounded(stats, 4096)
    if truncated:
        raise OperatorError("GNU time stats exceeded the bounded limit")
    counts = bending.counts(ny)
    timing = parse_timing(stderr_text, mode, ny, apps, counts)
    cost = parse_time_file(stats_text)
    output_sha256 = file_sha256(out)
    values = load_vector(out)
    if len(values) != counts["dofs"]:
        raise OperatorError(
            f"{mode} wrote {len(values)} values, expected {counts['dofs']}"
        )
    expected_checksum = apps * (values[0] + values[-1])
    checksum_scale = max(abs(expected_checksum), abs(timing["checksum"]), 1.0)
    checksum_gap = abs(timing["checksum"] - expected_checksum) / checksum_scale
    if checksum_gap > 1e-12:
        raise OperatorError(
            f"{mode} checksum {timing['checksum']} does not match "
            f"{apps} applications ({expected_checksum})"
        )
    sample = {
        **cost,
        **timing,
        "apply_ns_per_app": timing["apply_ns"] / apps,
        "requested_threads": 1,
        "BLOOD_THREADS": "1",
        "CATORY_THREADS": "1",
        "load_1min": round(load_before, 1),
        "load_1min_after": round(os.getloadavg()[0], 1),
        "output_sha256": output_sha256,
        "checksum_relative_gap": checksum_gap,
    }
    return output_sha256, sample, values


def summarize_samples(samples):
    summary = {}
    medians = {}
    for field in SUMMARY_FIELDS:
        ordered = sorted(sample[field] for sample in samples)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 0:
            median = (ordered[mid - 1] + ordered[mid]) / 2.0
        else:
            median = ordered[mid]
        summary[field] = {
            "median": median,
            "min": ordered[0],
            "max": ordered[-1],
        }
        medians[field] = median
    return summary, medians


def build_provenance(binary):
    environment = bending.environment(binary)
    environment.pop("solver_binary_sha256", None)
    environment["operator_binary_sha256"] = file_sha256(binary)
    environment["operator_binary_name"] = binary.name
    checks = bench.inspect_solver_provenance(
        environment["solver_sources_sha256"], repository=REPOSITORY
    )
    return environment, {
        **checks,
        "pinned_base_commit": checks["campaign_commit"],
        "solver_sources_sha256": environment["solver_sources_sha256"],
        "operator_binary_sha256": environment["operator_binary_sha256"],
        "operator_harness_sha256": file_sha256(Path(__file__)),
        "blood_source_sha256": file_sha256(HERE / "src" / "main.blood"),
        "lock": {
            "path": str(LOCK_PATH),
            "mode": "exclusive flock (LOCK_EX) per heavy operator process",
        },
    }


def verify_archived_report(path):
    """Verify the historical ny128 JSON as archived data.

    This integrity check is intentionally independent of the current operator
    sources and harness: a later source or harness change invalidates a new
    measurement, not the archived report.  It checks the frozen file digest,
    the schema and the provenance recorded by the historical harness.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise OperatorError(f"cannot read archived report: {error}") from error
    digest = hashlib.sha256(raw).hexdigest()
    if digest != HISTORICAL_REPORT_SHA256:
        raise OperatorError(
            "archived report digest differs from the frozen historical file: "
            f"{digest}"
        )
    try:
        report = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise OperatorError("archived report is not valid UTF-8 JSON") from error
    if report.get("schema") != "catory-phase5-operator-v1":
        raise OperatorError("archived report has an unexpected schema")
    if report.get("passed") is not True or report.get("failures") != []:
        raise OperatorError("archived report does not record a passing run")
    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise OperatorError("archived report lacks provenance")
    expected = {
        "pinned_solver_commit": bench.PINNED_BASE_COMMIT,
        "solver_sources_sha256": bench.PINNED_SOLVER_SOURCES_SHA256,
        "operator_binary_sha256": HISTORICAL_BINARY_SHA256,
        "operator_harness_sha256": HISTORICAL_HARNESS_SHA256,
        "blood_source_sha256": HISTORICAL_BLOOD_SOURCE_SHA256,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise OperatorError(f"archived report has unexpected {key}")
    return report


def measure_case(
    *,
    ny=DEFAULT_NY,
    apps=DEFAULT_APPS,
    repeats=DEFAULT_REPEATS,
    binary=None,
):
    if isinstance(apps, bool) or not isinstance(apps, int) or apps < 1:
        raise OperatorError("applications must be a positive integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise OperatorError("repeats must be a positive integer")
    binary = Path(binary) if binary is not None else HERE / "build" / "operator"
    if not binary.is_file():
        raise OperatorError(f"operator binary is missing: {binary}")
    if not os.access(binary, os.X_OK):
        raise OperatorError(f"operator binary is not executable: {binary}")
    counts = check_case_allowed(ny)
    dofs = counts["dofs"]
    initial_preflight = bench.preflight_memory(ny)
    environment, provenance = build_provenance(binary)
    try:
        bench.validate_solver_provenance(provenance)
    except bench.HarnessError as error:
        raise OperatorError(str(error)) from error

    vector = generate_vector(dofs)
    load_before = [round(value, 1) for value in os.getloadavg()]
    samples = {mode: [] for mode in OPERATOR_MODES}
    digests = {mode: set() for mode in OPERATOR_MODES}
    final_values = {}
    rechecks = 0
    min_available = initial_preflight["effective_available_bytes"]
    sequence = 0

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        vector_path = folder / "vector.txt"
        with open(vector_path, "w") as stream:
            for value in vector:
                stream.write(f"{value!r}\n")
        vector_sha256 = file_sha256(vector_path)
        for round_number in range(1, repeats + 1):
            for mode in OPERATOR_MODES:
                sequence += 1
                with bench.heavy_lock():
                    check = bench.preflight_memory(ny)
                    rechecks += 1
                    min_available = min(
                        min_available, check["effective_available_bytes"]
                    )
                    digest, sample, values = execute_operator(
                        binary, mode, ny, apps, vector_path, folder
                    )
                sample["round"] = round_number
                sample["order"] = sequence
                samples[mode].append(sample)
                digests[mode].add(digest)
                final_values[mode] = values
                print(
                    f"ny={ny} apps={apps} round={round_number} mode={mode} "
                    f"wall={sample['wall_s']:.3f}s "
                    f"apply={sample['apply_ns'] / 1e9:.3f}s "
                    f"rss={sample['peak_rss_MiB']:.1f}MiB",
                    file=sys.stderr, flush=True,
                )

    failures = []
    summaries = {}
    medians_by_mode = {}
    for mode in OPERATOR_MODES:
        if len(samples[mode]) != repeats:
            raise OperatorError(f"{mode} lacks repetitions")
        summary, medians = summarize_samples(samples[mode])
        medians_by_mode[mode] = medians
        summaries[mode] = summary
        if len(digests[mode]) != 1:
            failures.append(f"{mode} output changed across repetitions")
    gap = vector_gap(final_values["reference"], final_values["prototype"])
    if gap["relative_l2"] is None or gap["relative_l2"] > 1e-12:
        failures.append(
            f"prototype differs from reference at ny={ny}: "
            f"relative_l2={gap['relative_l2']!r}"
        )
    if gap["max_over_scale"] > 1e-12:
        failures.append(
            f"prototype max gap differs from reference at ny={ny}: "
            f"max_over_scale={gap['max_over_scale']!r}"
        )

    report = {
        "schema": "catory-phase5-operator-v1",
        "case": {
            "name": "pure bending, plane stress, T3, structured rectangular mesh",
            "ny": ny,
            "nx": counts["nx"],
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": dofs,
            "free_dofs": dofs - 3,
            "supports": 3,
            "h_m": bending.HEIGHT / ny,
            "length_m": bending.LENGTH,
            "height_m": bending.HEIGHT,
            "thickness_m": bending.THICKNESS,
            "young_Pa": bending.YOUNG,
            "poisson": bending.POISSON,
            "nnz_reference": structured_nnz(ny),
            "applications": apps,
            "rounds": repeats,
            "round_order": ["reference", "prototype"],
            "threads_requested": 1,
            "BLOOD_THREADS": "1",
            "CATORY_THREADS": "1",
            "vector_generator": (
                "64-bit LCG seed 0x6A09E667F3BCC909, value=((state>>11)/2^53)*2-1"
            ),
            "vector_sha256": vector_sha256,
            "parser_caps": {
                "max_nodes": bench.PARSER_MAX_NODES,
                "max_elements": bench.PARSER_MAX_ELEMENTS,
                "nodes_below_cap": counts["nodes"] <= bench.PARSER_MAX_NODES,
                "elements_below_cap": counts["elements"] <= bench.PARSER_MAX_ELEMENTS,
            },
            "milestone_cap": {
                "max_ny": MILESTONE_MAX_NY,
                "max_dofs": MILESTONE_MAX_DOFS,
            },
        },
        "provenance": provenance,
        "environment": environment,
        "preflight": {
            **initial_preflight,
            "rechecks": rechecks,
            "rechecks_under_operator_lock": True,
            "min_effective_available_bytes": min_available,
            "lock_path": str(LOCK_PATH),
        },
        "load_average_before_after": [
            load_before, [round(value, 1) for value in os.getloadavg()],
        ],
        "operators": {
            "reference": {
                "role": "sequential CSR assembled T3 operator, fixed rows zeroed",
                "samples": samples["reference"],
                "summary": summaries["reference"],
                "output_sha256": next(iter(digests["reference"])),
            },
            "prototype": {
                "role": "matrix-free element-by-element T3 Kx, no mesh stored, fixed rows zeroed",
                "samples": samples["prototype"],
                "summary": summaries["prototype"],
                "output_sha256": next(iter(digests["prototype"])),
            },
        },
        "ny128_output_gap_prototype_vs_reference": gap,
        "memory_projection": project_memory(ny),
        "failures": failures,
        "passed": not failures,
    }
    return report


def format_table(report):
    lines = [
        f"ny={report['case']['ny']} dofs={report['case']['dofs']} "
        f"nnz={report['case']['nnz_reference']} "
        f"apps={report['case']['applications']} rounds={report['case']['rounds']}",
        "| mode | assembly s | apply s | us/app | wall s [min, max] | CPU s | RSS MiB |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for mode in OPERATOR_MODES:
        summary = report["operators"][mode]["summary"]
        med = lambda name: summary[name]["median"]
        wall = summary["wall_s"]
        lines.append(
            f"| {mode} | {med('assembly_ns') / 1e9:.4f} "
            f"| {med('apply_ns') / 1e9:.4f} "
            f"| {med('apply_ns_per_app') / 1e3:.1f} "
            f"| {wall['median']:.3f} [{wall['min']:.3f}, {wall['max']:.3f}] "
            f"| {med('cpu_s'):.2f} | {med('peak_rss_MiB'):.1f} |"
        )
    gap = report["ny128_output_gap_prototype_vs_reference"]
    lines.append(
        f"prototype vs reference output: rel_l2={gap['relative_l2']:.3e} "
        f"max_over_scale={gap['max_over_scale']:.3e}; "
        f"passed={report['passed']}"
    )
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
    parser.add_argument("--binary", type=Path, default=HERE / "build" / "operator")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} exists")
    try:
        report = measure_case(
            ny=args.ny, apps=args.apps, repeats=args.repeat, binary=args.binary,
        )
    except bench.PreflightError as error:
        print(f"p5operator: preflight refused: {error}", file=sys.stderr)
        return 2
    except OperatorError as error:
        print(f"p5operator: {error}", file=sys.stderr)
        return 2
    write_report(report, args.out)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
