#!/usr/bin/env python3
"""Measure plane PCG (1 thread) vs the isolated matrix-free Blood PCG prototype.

One resolution per process.  Each heavy process runs under the shared exclusive
flock /tmp/catory-heavy.lock and, under that lock, after the strict host and
ancestor-cgroup memory preflight from perf/phase5/bench.py.  Three rounds
alternate the order of the plane reference and the prototype (stencil mode):
plane then prototype, prototype then plane, plane then prototype.  Plane and
solver sources are checked against the exact registered campaign digests
(commit, 38 sources and plane binary) from perf/phase5/bench.py; Git is optional.

    flock /tmp/catory-heavy.lock make -C perf/phase5/pcg pcg
    python3 -I perf/phase5/pcg/bench_pcg.py --ny 128 --repeat 3 \
      --out perf/phase5/pcg/results/NEW-NAME.json

Standard library only.  Only perf/phase5/pcg/ files are written.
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

# Reuse the validated bi-version provenance harness from 16a53cd / bench.py:
# exact commit, exact 38-source digest and exact plane binary digest per
# campaign, with hash-only acceptance outside Git.

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent
sys.path.insert(0, str(PHASE5))
import bench  # noqa: E402

sys.path.insert(0, str(REPOSITORY / "plane" / "validation"))
import bending  # noqa: E402

LOCK_PATH = Path("/tmp/catory-heavy.lock")
SOLVER_VERSIONS = bench.SOLVER_VERSIONS
PINNED_SOLVER_COMMIT = SOLVER_VERSIONS["70f71081"]["commit"]
PINNED_SOLVER_SOURCES_SHA256 = SOLVER_VERSIONS["70f71081"]["sources_sha256"]
PINNED_PLANE_BINARY_SHA256 = SOLVER_VERSIONS["70f71081"]["binary_sha256"]
PHASE3_SOLVER_COMMIT = SOLVER_VERSIONS["ba421d34"]["commit"]
PHASE3_SOLVER_SOURCES_SHA256 = SOLVER_VERSIONS["ba421d34"]["sources_sha256"]
PHASE3_PLANE_BINARY_SHA256 = SOLVER_VERSIONS["ba421d34"]["binary_sha256"]
J2_SOLVER_COMMIT = SOLVER_VERSIONS["e3d01d94"]["commit"]
J2_SOLVER_SOURCES_SHA256 = SOLVER_VERSIONS["e3d01d94"]["sources_sha256"]
J2_PLANE_BINARY_SHA256 = SOLVER_VERSIONS["e3d01d94"]["binary_sha256"]
AT2_SOLVER_COMMIT = SOLVER_VERSIONS["93e6d91d"]["commit"]
AT2_SOLVER_SOURCES_SHA256 = SOLVER_VERSIONS["93e6d91d"]["sources_sha256"]
AT2_PLANE_BINARY_SHA256 = SOLVER_VERSIONS["93e6d91d"]["binary_sha256"]
KNOWN_PLANE_SOURCES = {
    entry["commit"]: entry["sources_sha256"]
    for entry in SOLVER_VERSIONS.values()
}
KNOWN_PLANE_BINARIES = {
    entry["commit"]: entry["binary_sha256"]
    for entry in SOLVER_VERSIONS.values()
}
PCG_TARGET = 5e-11
PCG_ACCEPT = 1e-10
ARCHIVED_REPORTS = {
    "ny128.json": "d727056a270824e42f5ee0dba4ec6785c42975a996f3558892a99910b010bd7b",
    "ny128-ba421d3.json": "7987fbcc56c775bb5e69189047da1ae6fced98b09d0133afd7b95c81ce1c7f5d",
}
DEFAULT_NY = 128
DEFAULT_REPEATS = 3
MAX_ITERATIONS = 1_000_000
MILESTONE_MAX_NY = 128
MILESTONE_MAX_DOFS = 70000
TARGET_DOFS = 10_000_000
PROTOTYPE_MODE = "stencil"
PROTOTYPE_VECTORS = 5  # x, r, p, Kp, inverse diagonal
TIMING_RE = re.compile(
    r"^timing mode=([a-z]+) ny=([0-9]+) nodes=([0-9]+) elements=([0-9]+) "
    r"dofs=([0-9]+) free=([0-9]+) iterations=([0-9]+) "
    r"reported_relative_residual=([-+0-9.eE]+) "
    r"true_relative_residual=([-+0-9.eE]+) setup_ns=([0-9]+) "
    r"assembly_ns=([0-9]+) solve_ns=([0-9]+) residual_ns=([0-9]+) "
    r"write_ns=([0-9]+) total_ns=([0-9]+)$"
)
HEADER_RE = re.compile(
    r"^# p5pcg mode ([a-z]+) ny ([0-9]+) nodes ([0-9]+) elements ([0-9]+) "
    r"dofs ([0-9]+) free ([0-9]+) iterations ([0-9]+) "
    r"reported_relative_residual ([-+0-9.eE]+) "
    r"true_relative_residual ([-+0-9.eE]+)$"
)


class PcgError(RuntimeError):
    """Invalid input, refused case, or untrustworthy evidence."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def campaign_for_commit(plane_commit):
    for name, entry in SOLVER_VERSIONS.items():
        if entry["commit"] == plane_commit:
            return name
    raise PcgError(
        f"unknown plane commit {plane_commit!r}; allowed campaigns are "
        + ", ".join(
            f"{name}={entry['commit']}" for name, entry in sorted(SOLVER_VERSIONS.items())
        )
    )


def expected_plane_binary_sha256(plane_commit):
    campaign_for_commit(plane_commit)
    return KNOWN_PLANE_BINARIES[plane_commit]


def plane_binary_matches(plane_binary_sha256, plane_commit):
    expected = expected_plane_binary_sha256(plane_commit)
    return plane_binary_sha256 == expected, expected


def verify_archived_report(path):
    path = Path(path)
    expected = ARCHIVED_REPORTS.get(path.name)
    if expected is None:
        raise PcgError(f"not an archived pcg report: {path.name}")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise PcgError(f"cannot read archived report {path.name}: {error}") from error
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected:
        raise PcgError(
            f"archived report {path.name} changed: {digest} != {expected}"
        )
    try:
        report = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PcgError(f"archived report {path.name} is not valid JSON") from error
    if report.get("schema") != "catory-phase5-pcg-v1" or report.get("passed") is not True:
        raise PcgError(f"archived report {path.name} has unexpected contents")
    return report


def read_bounded(path, limit=65536):
    with open(path, "rb") as stream:
        data = stream.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def check_case_allowed(ny):
    if isinstance(ny, bool) or not isinstance(ny, int):
        raise PcgError("ny must be an integer")
    try:
        counts = bending.counts(ny)
    except ValueError as error:
        raise PcgError(str(error)) from error
    if ny > MILESTONE_MAX_NY or counts["dofs"] > MILESTONE_MAX_DOFS:
        raise PcgError(
            f"refused ny={ny} ({counts['dofs']} dofs): cap is "
            f"ny<={MILESTONE_MAX_NY} and dofs<={MILESTONE_MAX_DOFS}; "
            "no large campaign or 10M run is enabled"
        )
    if counts["nodes"] > bench.PARSER_MAX_NODES or counts["elements"] > bench.PARSER_MAX_ELEMENTS:
        raise PcgError(
            f"refused ny={ny}: parser ceiling exceeded "
            f"({counts['nodes']} nodes, {counts['elements']} elements)"
        )
    return counts


def structured_nnz(ny):
    nx = 2 * ny
    nodes = (nx + 1) * (ny + 1)
    degree_sum = (
        nodes
        + 2 * nx * (ny + 1)
        + 2 * (nx + 1) * ny
        + 2 * nx * ny
    )
    return 4 * degree_sum


def target_ny_for_dofs(target=TARGET_DOFS):
    ny = 2
    while True:
        if bending.counts(ny)["dofs"] >= target:
            return ny
        ny += 2


def project_memory(ny=DEFAULT_NY, target_dofs=TARGET_DOFS):
    counts = bending.counts(ny)
    target_ny = target_ny_for_dofs(target_dofs)
    target = bending.counts(target_ny)
    target_dofs_actual = target["dofs"]
    vector_bytes = PROTOTYPE_VECTORS * 8 * target_dofs_actual
    csr_bytes = (target_dofs_actual + 1) * 8 + structured_nnz(target_ny) * 16
    estimator = 16 * 1024 * 1024 + 2048 * target_dofs_actual
    required = int(math.ceil(estimator * 2.0)) + 2 * 1024 * 1024 * 1024
    return {
        "basis": (
            "array bytes only: 5 full vectors (x, r, p, Kp, inv_diag) at 8 bytes "
            "per dof; no mesh, connectivity or CSR stored.  Text output buffers "
            "and runtime overhead are additional and not suited to 10M as-is."
        ),
        "measured_mesh": {
            "ny": ny,
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": counts["dofs"],
            "free_dofs": counts["dofs"] - 3,
            "nnz": structured_nnz(ny),
            "prototype_array_bytes": vector_bytes if ny == target_ny else
                PROTOTYPE_VECTORS * 8 * counts["dofs"],
        },
        "projected_target": {
            "target_dofs": target_dofs,
            "ny": target_ny,
            "nodes": target["nodes"],
            "elements": target["elements"],
            "dofs": target_dofs_actual,
            "free_dofs": target_dofs_actual - 3,
            "nnz": structured_nnz(target_ny),
            "prototype_vector_bytes": vector_bytes,
            "prototype_vector_MiB": vector_bytes / (1024 ** 2),
            "csr_array_bytes": csr_bytes,
            "csr_array_MiB": csr_bytes / (1024 ** 2),
            "csr_over_prototype_ratio": csr_bytes / vector_bytes,
            "current_strict_preflight_estimate_bytes": estimator,
            "current_strict_preflight_required_bytes": required,
            "current_parser_node_cap": bench.PARSER_MAX_NODES,
            "exceeds_current_parser_node_cap": target["nodes"] > bench.PARSER_MAX_NODES,
            "note": (
                "projection only; no 10M mesh is generated, stored or resolved. "
                "The prototype array budget fits the host, but the existing "
                "conservative preflight estimator (2 KiB/dof x 2 + 2 GiB reserve) "
                "and the plane parser node cap would refuse this size without a "
                "measured, size-specific memory model."
            ),
        },
    }


def parse_pcg_output(path, counts, mode=None):
    """Read the compact p5pcg output and return u, reaction, header."""
    header = None
    u, reaction = [], []
    seen = 0
    with open(path) as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "#":
                match = HEADER_RE.match(line.rstrip("\n"))
                if match:
                    if header is not None:
                        raise PcgError("duplicate p5pcg header")
                    header = {
                        "mode": match.group(1),
                        "ny": int(match.group(2)),
                        "nodes": int(match.group(3)),
                        "elements": int(match.group(4)),
                        "dofs": int(match.group(5)),
                        "free": int(match.group(6)),
                        "iterations": int(match.group(7)),
                        "reported_relative_residual": float(match.group(8)),
                        "true_relative_residual": float(match.group(9)),
                    }
                continue
            if fields[0] != "node":
                raise PcgError(f"malformed p5pcg output line: {line[:80]!r}")
            if len(fields) != 6:
                raise PcgError("malformed p5pcg node line")
            seen += 1
            if fields[1] != str(seen):
                raise PcgError(f"node id {fields[1]!r}, expected {seen}")
            try:
                values = [float(text) for text in fields[2:]]
            except ValueError as error:
                raise PcgError("non-numeric p5pcg output") from error
            if not all(math.isfinite(value) for value in values):
                raise PcgError("non-finite p5pcg output")
            ux, uy, rx, ry = values
            u += [ux, uy]
            reaction += [rx, ry]
    if header is None:
        raise PcgError("missing p5pcg header")
    if (mode is not None and header["mode"] != mode) or header["ny"] != counts["ny"]:
        raise PcgError("p5pcg header mode or ny mismatch")
    for key in ("nodes", "elements", "dofs"):
        if header[key] != counts[key]:
            raise PcgError(f"p5pcg header {key} mismatch")
    if header["free"] != counts["dofs"] - 3:
        raise PcgError("p5pcg header free dof mismatch")
    if seen != counts["nodes"] or len(u) != 2 * counts["nodes"]:
        raise PcgError("p5pcg output node count mismatch")
    if header["iterations"] < 1:
        raise PcgError("p5pcg reports invalid iteration count")
    for key in ("reported_relative_residual", "true_relative_residual"):
        value = header[key]
        if not (math.isfinite(value) and value <= PCG_ACCEPT):
            raise PcgError(f"p5pcg {key} is not acceptable: {value!r}")
    return u, reaction, header


def stress_from_u(mesh, u):
    """Independent physical-coordinate T3 plane-stress recovery from u."""
    E, nu, t = bending.YOUNG, bending.POISSON, bending.THICKNESS
    c = E / (1.0 - nu * nu)
    shear = E / (2.0 * (1.0 + nu))
    stress = []
    for tri in mesh.elements:
        (x1, y1), (x2, y2), (x3, y3) = (mesh.nodes[n] for n in tri)
        det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        grad = (((y2 - y3) / det, (x3 - x2) / det),
                ((y3 - y1) / det, (x1 - x3) / det),
                ((y1 - y2) / det, (x2 - x1) / det))
        ux = [u[2 * n] for n in tri]
        uy = [u[2 * n + 1] for n in tri]
        exx = sum(g[0] * v for g, v in zip(grad, ux))
        eyy = sum(g[1] * v for g, v in zip(grad, uy))
        gxy = sum(g[1] * a + g[0] * b for g, a, b in zip(grad, ux, uy))
        stress.append((c * (exx + nu * eyy),
                       c * (eyy + nu * exx),
                       shear * gxy))
    return stress


def parse_pcg_timing(stderr_text, mode, ny, counts, iterations):
    lines = [line for line in stderr_text.splitlines() if line.strip()]
    timing = [line for line in lines if line.startswith("timing ")]
    other = [line for line in lines if not line.startswith("timing ")]
    if len(timing) != 1 or other:
        raise PcgError("unexpected p5pcg stderr output")
    match = TIMING_RE.match(timing[0])
    if not match:
        raise PcgError("malformed p5pcg timing line")
    text_mode = match.group(1)
    ints = [int(match.group(i)) for i in (2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)]
    got_ny, nodes, elements, dofs, free, got_iter = ints[:6]
    reported = float(match.group(8))
    true_rel = float(match.group(9))
    if (text_mode, got_ny, nodes, elements, dofs, free, got_iter) != (
        mode, ny, counts["nodes"], counts["elements"], counts["dofs"],
        counts["dofs"] - 3, iterations,
    ):
        raise PcgError("p5pcg timing line does not match the request or header")
    if not (math.isfinite(reported) and math.isfinite(true_rel)):
        raise PcgError("p5pcg reported non-finite residual")
    if not (0.0 <= true_rel <= PCG_ACCEPT):
        raise PcgError(f"p5pcg true relative residual refused: {true_rel!r}")
    names = ("setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns", "total_ns")
    result = {
        "mode": text_mode,
        "ny": got_ny,
        "nodes": nodes,
        "elements": elements,
        "dofs": dofs,
        "free": free,
        "iterations": got_iter,
        "reported_relative_residual": reported,
        "true_relative_residual": true_rel,
    }
    for name, value in zip(names, ints[6:]):
        if value < 0:
            raise PcgError(f"negative timing field {name}")
        result[name] = value
    phase_sum = sum(result[name] for name in names[:-1])
    if phase_sum > result["total_ns"]:
        raise PcgError("p5pcg phase times exceed total_ns")
    return result


def parse_time_file(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise PcgError("GNU time stats must have exactly one line")
    fields = lines[0].split()
    if len(fields) != 4:
        raise PcgError("GNU time stats must have four fields")
    try:
        wall, user, system = (float(value) for value in fields[:3])
        rss = int(fields[3])
    except ValueError as error:
        raise PcgError("malformed GNU time stats") from error
    if not all(math.isfinite(value) and value >= 0 for value in (wall, user, system)):
        raise PcgError("non-finite or negative GNU time")
    if rss < 0:
        raise PcgError("negative GNU time RSS")
    return {
        "wall_s": wall,
        "user_s": user,
        "system_s": system,
        "cpu_s": round(user + system, 2),
        "peak_rss_kib": rss,
        "peak_rss_MiB": round(rss / 1024, 1),
    }


def clean_environment(extra):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CATORY_", "BLOOD_"))}
    env.update({
        "BLOOD_THREADS": "1",
        "CATORY_THREADS": "1",
    })
    env.update(extra)
    return env


def execute(command, folder, name, extra_env):
    out = folder / f"{name}.out"
    err = folder / f"{name}.err"
    stats = folder / f"{name}.time"
    env = clean_environment(extra_env)
    full = ["/usr/bin/time", "-f", "%e %U %S %M", "-o", str(stats), *command]
    try:
        with open(out, "wb") as stdout, open(err, "wb") as stderr:
            done = subprocess.run(full, stdout=stdout, stderr=stderr, env=env)
    except OSError as error:
        raise PcgError(f"cannot start {name}: {error}") from error
    if done.returncode != 0:
        message, _ = read_bounded(err, 2000)
        raise PcgError(f"{name} exit {done.returncode}: {message.strip()}")
    err_text, err_cut = read_bounded(err)
    if err_cut:
        raise PcgError(f"{name} stderr exceeded bounded limit")
    stats_text, stats_cut = read_bounded(stats, 4096)
    if stats_cut:
        raise PcgError(f"{name} GNU time stats exceeded bounded limit")
    return out, err_text, parse_time_file(stats_text)


def vector_gap(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise PcgError("vectors have different or empty lengths")
    scale = max(max((abs(v) for v in reference), default=0.0), 1e-300)
    sum_sq = 0.0
    norm_sq = 0.0
    max_abs = 0.0
    max_rel = 0.0
    for a, b in zip(reference, candidate):
        diff = b - a
        max_abs = max(max_abs, abs(diff))
        if a != 0.0:
            max_rel = max(max_rel, abs(diff) / abs(a))
        sum_sq += diff * diff
        norm_sq += a * a
    return {
        "relative_l2": math.sqrt(sum_sq / norm_sq) if norm_sq > 0 else None,
        "max_abs": max_abs,
        "max_over_scale": max_abs / scale,
        "max_pointwise_over_reference": max_rel,
    }


def reaction_scaled_gap(reference, candidate):
    traction = bending.THICKNESS * bending.SIGMA_MAX * bending.HEIGHT / 4.0
    if len(reference) != len(candidate) or not reference:
        raise PcgError("reaction vectors have different or empty lengths")
    diff_sq = sum((a - b) ** 2 for a, b in zip(reference, candidate))
    max_abs = max(abs(a - b) for a, b in zip(reference, candidate))
    return {
        "max_abs_N": max_abs,
        "max_over_traction": max_abs / traction,
        "rms_over_traction": math.sqrt(diff_sq / len(reference)) / traction,
        "traction_scale_N": traction,
        "note": "reactions at the three natural-zero supports are roundoff; difference is normalised by traction",
    }


def summarize_samples(samples, fields):
    summary = {}
    for field in fields:
        ordered = sorted(sample[field] for sample in samples)
        mid = len(ordered) // 2
        median = (ordered[mid - 1] + ordered[mid]) / 2.0 if len(ordered) % 2 == 0 else ordered[mid]
        summary[field] = {"median": median, "min": ordered[0], "max": ordered[-1]}
    return summary


def sources_sha256_from_dir(root):
    root = Path(root)
    files = []
    for pattern in ("workspace.blood", "fem/*.blood", "plane/src/*.blood"):
        found = sorted(p.relative_to(root).as_posix()
                       for p in root.glob(pattern) if p.is_file())
        if not found:
            raise PcgError(f"plane source tree lacks {pattern}")
        files += found
    digest = hashlib.sha256()
    for name in files:
        content = (root / name).read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


def provenance(plane_binary, pcg_binary, *, plane_commit=PINNED_SOLVER_COMMIT,
               plane_source_dir=None):
    campaign = campaign_for_commit(plane_commit)
    expected_sources = KNOWN_PLANE_SOURCES[plane_commit]
    environment = bending.environment(plane_binary)
    environment.pop("solver_binary_sha256", None)
    source_root = (
        Path(plane_source_dir).resolve() if plane_source_dir is not None else REPOSITORY
    )
    if plane_source_dir is None:
        sources_sha = bending.sources_sha256()
        source_origin = "current source tree (hash verified; git optional)"
    else:
        sources_sha = sources_sha256_from_dir(source_root)
        source_origin = "explicit source tree (hash verified; git optional)"
    environment["solver_sources_sha256"] = sources_sha
    checks = bench.inspect_solver_provenance(
        sources_sha, repository=source_root, campaign=campaign,
    )
    try:
        bench.validate_solver_provenance(checks, require_pinned_sources=True)
    except bench.HarnessError as error:
        raise PcgError(str(error)) from error
    binary_sha = file_sha256(plane_binary)
    binary_matches, expected_binary = plane_binary_matches(binary_sha, plane_commit)
    sources_match = sources_sha == expected_sources
    return environment, {
        **checks,
        "campaign": campaign,
        "pinned_solver_commit": plane_commit,
        "historical_pinned_solver_commit": PINNED_SOLVER_COMMIT,
        "measured_head_commit": checks.get("measured_head_commit"),
        "solver_sources_origin": source_origin,
        "solver_sources_sha256": sources_sha,
        "expected_solver_sources_sha256": expected_sources,
        "solver_sources_hash_matches_pinned": sources_match,
        "plane_binary_sha256": binary_sha,
        "expected_plane_binary_sha256": expected_binary,
        "plane_binary_sha256_exact_matches": binary_matches,
        "pcg_binary_sha256": file_sha256(pcg_binary),
        "pcg_blood_source_sha256": file_sha256(HERE / "src" / "main.blood"),
        "harness_sha256": file_sha256(Path(__file__)),
        "lock": {
            "path": str(LOCK_PATH),
            "mode": "exclusive flock (LOCK_EX) per heavy process before preflight",
        },
    }


def plane_evaluation(plane_out, mesh, counts):
    with open(plane_out) as stream:
        u, reaction, stress, solver = bending.read_output(stream)
    evaluation = bending.evaluate(mesh, u, reaction, stress)
    if (solver.get("dofs_total"), solver.get("dofs_free")) != (
        counts["dofs"], counts["dofs"] - 3
    ):
        raise PcgError("plane reports other dof counts")
    return u, reaction, solver, evaluation


def pcg_evaluation(pcg_out, stderr_text, mesh, counts):
    u, reaction, header = parse_pcg_output(pcg_out, counts)
    stress = stress_from_u(mesh, u)
    evaluation = bending.evaluate(mesh, u, reaction, stress)
    timing = parse_pcg_timing(
        stderr_text, header["mode"], counts["ny"], counts, header["iterations"]
    )
    if abs(timing["true_relative_residual"] - header["true_relative_residual"]) > 1e-15:
        raise PcgError("p5pcg header and timing true residual disagree")
    return u, reaction, header, evaluation, timing


def measure_case(*, ny=DEFAULT_NY, repeats=DEFAULT_REPEATS,
                 max_iterations=MAX_ITERATIONS, pcg_binary=None, plane_binary=None,
                 pcg_mode=PROTOTYPE_MODE, plane_commit=PINNED_SOLVER_COMMIT,
                 plane_source_dir=None):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise PcgError("repeats must be a positive integer")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) \
            or max_iterations < 1 or max_iterations > MAX_ITERATIONS:
        raise PcgError("max_iterations is outside [1, 1000000]")
    if pcg_mode not in ("witness", "stencil"):
        raise PcgError("pcg_mode must be witness or stencil")
    pcg_binary = Path(pcg_binary) if pcg_binary is not None else HERE / "build" / "pcg"
    plane_binary = Path(plane_binary) if plane_binary is not None else REPOSITORY / "plane" / "build" / "plane"
    for binary in (pcg_binary, plane_binary):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise PcgError(f"missing executable {binary}")
    counts = check_case_allowed(ny)
    mesh = bending.Mesh(ny)
    initial_preflight = bench.preflight_memory(ny)
    environment, prov = provenance(
        plane_binary, pcg_binary, plane_commit=plane_commit,
        plane_source_dir=plane_source_dir,
    )
    if not prov["solver_sources_hash_matches_pinned"]:
        raise PcgError("plane sources do not match the expected fingerprint for this commit")
    if not prov["plane_binary_sha256_exact_matches"]:
        raise PcgError(
            "plane binary SHA-256 does not match the campaign exactly: "
            f"{prov['plane_binary_sha256']} != {prov['expected_plane_binary_sha256']}"
        )

    load_before = [round(value, 1) for value in os.getloadavg()]
    samples = {"plane": [], "prototype": []}
    digests = {"plane": set(), "prototype": set()}
    final = {}
    rechecks = 0
    min_available = initial_preflight["effective_available_bytes"]
    sequence = 0
    round_orders = []
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        model = folder / "model.txt"
        with open(model, "w") as stream:
            bending.write_model(mesh, stream)
        model_sha = file_sha256(model)
        for round_number in range(1, repeats + 1):
            order = ("plane", "prototype") if round_number % 2 == 1 else (
                "prototype", "plane"
            )
            round_orders.append(list(order))
            for role in order:
                sequence += 1
                if role == "plane":
                    # Plane reference, 1 thread, one resolution per process, locked.
                    with bench.heavy_lock():
                        check = bench.preflight_memory(ny)
                        rechecks += 1
                        min_available = min(
                            min_available, check["effective_available_bytes"]
                        )
                        out, err_text, cost = execute(
                            [str(plane_binary), str(model)], folder,
                            f"plane-{round_number}",
                            {"CATORY_PARALLEL_MIN": "50000", "CATORY_TIMING": "1"},
                        )
                    timing = bench.parse_timing(err_text)
                    if timing["tasks"] != 1:
                        raise PcgError("plane reference did not run on one task")
                    digest = file_sha256(out)
                    digests["plane"].add(digest)
                    sample = {**cost, **timing, "round": round_number, "order": sequence,
                              "output_sha256": digest}
                    samples["plane"].append(sample)
                    u, reaction, solver, evaluation = plane_evaluation(out, mesh, counts)
                    final["plane"] = {
                        "u": u, "reaction": reaction, "solver": solver,
                        "evaluation": evaluation, "iterations": solver["iterations"],
                        "reported_relative_residual": solver["relative_residual"],
                        "true_relative_residual": evaluation["true_relative_residual"],
                    }
                    print(
                        f"ny={ny} round={round_number} plane wall={cost['wall_s']:.3f}s "
                        f"it={solver['iterations']} rss={cost['peak_rss_MiB']:.1f}MiB",
                        file=sys.stderr, flush=True,
                    )
                else:
                    # Prototype, 1 thread, one resolution per process, locked.
                    with bench.heavy_lock():
                        check = bench.preflight_memory(ny)
                        rechecks += 1
                        min_available = min(
                            min_available, check["effective_available_bytes"]
                        )
                        out, err_text, cost = execute(
                            [str(pcg_binary), pcg_mode, str(ny), str(max_iterations)],
                            folder, f"pcg-{round_number}", {},
                        )
                    digest = file_sha256(out)
                    digests["prototype"].add(digest)
                    u, reaction, header, evaluation, timing = pcg_evaluation(
                        out, err_text, mesh, counts
                    )
                    sample = {**cost, **timing, "round": round_number, "order": sequence,
                              "output_sha256": digest}
                    samples["prototype"].append(sample)
                    final["prototype"] = {
                        "u": u, "reaction": reaction, "header": header,
                        "evaluation": evaluation, "iterations": header["iterations"],
                        "reported_relative_residual": header["reported_relative_residual"],
                        "true_relative_residual": evaluation["true_relative_residual"],
                        "header_true_relative_residual": header["true_relative_residual"],
                    }
                    print(
                        f"ny={ny} round={round_number} prototype wall={cost['wall_s']:.3f}s "
                        f"it={header['iterations']} rss={cost['peak_rss_MiB']:.1f}MiB",
                        file=sys.stderr, flush=True,
                    )

    failures = []
    for mode in ("plane", "prototype"):
        if len(digests[mode]) != 1:
            failures.append(f"{mode} output changed across repetitions")
    for mode in ("plane", "prototype"):
        evaluation = final[mode]["evaluation"]
        for key, value in evaluation.items():
            if isinstance(value, float) and not math.isfinite(value):
                failures.append(f"{mode} evaluation {key} is not finite")
        if evaluation["prescribed_u_error_max_m"] != 0.0:
            failures.append(f"{mode} prescribed displacement nonzero")
        for key in (
            "true_relative_residual", "reaction_max_over_half_edge_force",
            "reported_reaction_gap_over_half_edge_force",
            "sum_fx_over_half_edge_force", "sum_fy_over_half_edge_force",
            "sum_mz_over_moment", "stress_vs_displacement_max_over_sigma_max",
        ):
            if not evaluation[key] <= bending.MAX_RESIDUAL:
                failures.append(f"{mode} {key}={evaluation[key]!r}")
        if not evaluation["strain_energy_over_exact"] <= 1 + bending.MAX_RESIDUAL:
            failures.append(f"{mode} strain energy above exact")
        reported = final[mode]["reported_relative_residual"]
        if not (math.isfinite(reported) and reported <= bending.MAX_RESIDUAL):
            failures.append(f"{mode} reported residual refused: {reported!r}")
        if mode == "prototype":
            if not evaluation["true_relative_residual"] <= PCG_ACCEPT:
                failures.append(
                    f"prototype true residual above {PCG_ACCEPT}: "
                    f"{evaluation['true_relative_residual']!r}"
                )
            if not reported <= PCG_ACCEPT:
                failures.append(f"prototype reported residual above {PCG_ACCEPT}: {reported!r}")
            reported_true = final[mode]["header_true_relative_residual"]
            if not reported_true <= PCG_ACCEPT:
                failures.append(
                    f"prototype header true residual above {PCG_ACCEPT}: {reported_true!r}"
                )
            if abs(reported_true - evaluation["true_relative_residual"]) > 1e-9:
                failures.append(f"{mode} reported true residual differs from oracle")

    u_gap = vector_gap(final["plane"]["u"], final["prototype"]["u"])
    r_gap = reaction_scaled_gap(final["plane"]["reaction"], final["prototype"]["reaction"])
    if u_gap["relative_l2"] is None or u_gap["relative_l2"] > 1e-8:
        failures.append(f"prototype displacement gap too large: {u_gap['relative_l2']!r}")
    if r_gap["max_over_traction"] > 1e-8:
        failures.append(f"prototype reaction gap too large: {r_gap['max_over_traction']!r}")

    plane_fields = (
        "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib", "peak_rss_MiB",
        "tasks", "parse_ns", "assembly_ns", "supports_ns", "solve_ns",
        "post_and_write_ns", "total_ns",
    )
    pcg_fields = (
        "wall_s", "user_s", "system_s", "cpu_s", "peak_rss_kib", "peak_rss_MiB",
        "iterations", "reported_relative_residual", "true_relative_residual",
        "setup_ns", "assembly_ns", "solve_ns", "residual_ns", "write_ns",
        "total_ns",
    )
    plane_summary = summarize_samples(samples["plane"], plane_fields)
    pcg_summary = summarize_samples(samples["prototype"], pcg_fields)
    solve_plane = plane_summary["solve_ns"]["median"]
    solve_proto = pcg_summary["solve_ns"]["median"]
    timing_comparison = {
        "solve_ns_median_plane": solve_plane,
        "solve_ns_median_prototype": solve_proto,
        "solve_ns_plane_over_prototype": (
            solve_plane / solve_proto if solve_proto > 0 else None
        ),
        "wall_s_median_plane": plane_summary["wall_s"]["median"],
        "wall_s_median_prototype": pcg_summary["wall_s"]["median"],
        "total_ns_median_plane": plane_summary["total_ns"]["median"],
        "total_ns_median_prototype": pcg_summary["total_ns"]["median"],
        "note": (
            "solve_ns of the prototype includes the strict true-residual "
            "recomputation and any restarts; residual_ns is only reaction "
            "reconstruction and final checks."
        ),
    }
    report = {
        "schema": "catory-phase5-pcg-v2",
        "case": {
            "name": "pure bending, plane stress, T3, structured rectangular mesh",
            "ny": ny,
            "nx": counts["nx"],
            "nodes": counts["nodes"],
            "elements": counts["elements"],
            "dofs": counts["dofs"],
            "free_dofs": counts["dofs"] - 3,
            "supports": 3,
            "h_m": bending.HEIGHT / ny,
            "length_m": bending.LENGTH,
            "height_m": bending.HEIGHT,
            "thickness_m": bending.THICKNESS,
            "young_Pa": bending.YOUNG,
            "poisson": bending.POISSON,
            "sigma_max_Pa": bending.SIGMA_MAX,
            "curvature_per_m": bending.K,
            "moment_Nm": bending.MOMENT,
            "exact_strain_energy_J": bending.ENERGY,
            "rounds": repeats,
            "round_order": "alternating plane/prototype per round, starting with plane",
            "round_orders": round_orders,
            "threads_requested": 1,
            "BLOOD_THREADS": "1",
            "CATORY_THREADS": "1",
            "prototype_mode": pcg_mode,
            "prototype_max_iterations": max_iterations,
            "target": "PCG_TARGET=5e-11",
            "accept": "PCG_ACCEPT=1e-10",
            "restart_when_true_above": PCG_ACCEPT,
            "model_sha256": model_sha,
            "model_deleted_after_run": True,
            "plane_commit": plane_commit,
            "milestone_cap": {"max_ny": MILESTONE_MAX_NY, "max_dofs": MILESTONE_MAX_DOFS},
        },
        "provenance": prov,
        "environment": environment,
        "preflight": {
            **initial_preflight,
            "rechecks": rechecks,
            "rechecks_under_lock": True,
            "min_effective_available_bytes": min_available,
            "lock_path": str(LOCK_PATH),
        },
        "load_average_before_after": [
            load_before, [round(value, 1) for value in os.getloadavg()],
        ],
        "plane": {
            "role": "plane PCG/Jacobi reference, 1 thread, CSR, one solve per process",
            "samples": samples["plane"],
            "summary": plane_summary,
            "output_sha256": next(iter(digests["plane"])),
            "iterations": final["plane"]["iterations"],
            "reported_relative_residual": final["plane"]["reported_relative_residual"],
            "oracle_true_relative_residual": final["plane"]["true_relative_residual"],
            "evaluation": final["plane"]["evaluation"],
        },
        "prototype": {
            "role": (
                "isolated matrix-free Blood PCG/Jacobi, 1 thread, no mesh or CSR "
                "stored, stencil rows interior/boundary, one solve per process"
            ),
            "samples": samples["prototype"],
            "summary": pcg_summary,
            "output_sha256": next(iter(digests["prototype"])),
            "iterations": final["prototype"]["iterations"],
            "reported_relative_residual": final["prototype"]["reported_relative_residual"],
            "oracle_true_relative_residual": final["prototype"]["true_relative_residual"],
            "header_true_relative_residual": final["prototype"]["header"]["true_relative_residual"],
            "evaluation": final["prototype"]["evaluation"],
        },
        "gaps_prototype_vs_plane": {
            "displacement": u_gap,
            "reaction": r_gap,
        },
        "timing_comparison": timing_comparison,
        "memory_projection": project_memory(ny),
        "failures": failures,
        "passed": not failures,
    }
    return report


def format_table(report):
    p = report["plane"]["summary"]
    q = report["prototype"]["summary"]
    med = lambda summary, name: summary[name]["median"]
    lines = [
        f"ny={report['case']['ny']} dofs={report['case']['dofs']} "
        f"rounds={report['case']['rounds']} mode={report['case']['prototype_mode']}",
        "| solver | iterations | solve s | total s | wall s [min, max] | RSS MiB | true rel resid |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
        f"| plane 1t | {report['plane']['iterations']} | "
        f"{med(p, 'solve_ns') / 1e9:.4f} | {med(p, 'total_ns') / 1e9:.4f} | "
        f"{med(p, 'wall_s'):.3f} [{p['wall_s']['min']:.3f}, {p['wall_s']['max']:.3f}] | "
        f"{med(p, 'peak_rss_MiB'):.1f} | "
        f"{report['plane']['oracle_true_relative_residual']:.3e} |",
        f"| prototype | {report['prototype']['iterations']} | "
        f"{med(q, 'solve_ns') / 1e9:.4f} | {med(q, 'total_ns') / 1e9:.4f} | "
        f"{med(q, 'wall_s'):.3f} [{q['wall_s']['min']:.3f}, {q['wall_s']['max']:.3f}] | "
        f"{med(q, 'peak_rss_MiB'):.1f} | "
        f"{report['prototype']['oracle_true_relative_residual']:.3e} |",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--mode", choices=("witness", "stencil"), default=PROTOTYPE_MODE)
    parser.add_argument("--binary", type=Path, default=HERE / "build" / "pcg")
    parser.add_argument("--plane-binary", type=Path, default=REPOSITORY / "plane" / "build" / "plane")
    parser.add_argument("--plane-commit", choices=sorted(KNOWN_PLANE_BINARIES),
                        default=PINNED_SOLVER_COMMIT)
    parser.add_argument("--plane-source-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"refusing to overwrite existing report {args.out}")
    report = measure_case(
        ny=args.ny, repeats=args.repeat, max_iterations=args.max_iterations,
        pcg_binary=args.binary, plane_binary=args.plane_binary, pcg_mode=args.mode,
        plane_commit=args.plane_commit, plane_source_dir=args.plane_source_dir,
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(format_table(report), file=sys.stderr)
    print(f"report={args.out} bytes={len(text)} sha256={file_sha256(args.out)}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
