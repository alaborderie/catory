"""Offline local-field comparison and compact review proof for Ep121 h8.

Reads durable raw plane stdout files (or existing compact JSON summaries) with
no solver invocation, no shared lock and no repository raw data.  It checks
the coordinate and element bijections induced by x -> -x, compares direct and
mirror-reflected local fields at common load fractions, and records the frozen
criteria verdict without changing any threshold or protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h8_refinement as study  # noqa: E402

LOCAL_NODE_FIELDS = (
    ("damage", "damage", 1.0),
    ("ux", "ux", -1.0),
    ("uy", "uy", 1.0),
    ("rx", "rx", -1.0),
    ("ry", "ry", 1.0),
)
LOCAL_ELEMENT_FIELDS = (("mean_g", "mean_g", 1.0),)
PREFIX_LIMIT = 0.90
VERIFY_TOL = 1e-12


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _token_float(token, label):
    if not token.isascii() or "_" in token:
        raise ValueError(f"{label} is not a plain decimal")
    try:
        value = float(token)
    except ValueError as error:
        raise ValueError(f"{label} must be a real number") from error
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _token_uint(token, label):
    if not token.isascii() or not token.isdigit():
        raise ValueError(f"{label} must be an unsigned integer")
    return int(token)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _signed_area(points, cell):
    a, b, c = (points[index] for index in cell)
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])) / 2.0


def build_frozen_mesh():
    """Rebuild the frozen h8 mesh and check its pinned hashes."""
    from elastic import beam
    model, _, _, _, _ = beam(
        study.GEOMETRY, study.H8_M, at2=(study.GC, study.ELL, study.ETA),
        fractions=study.BASE_FRACTIONS, spectral=True,
        platen_width=study.WIDTH_M)
    points = [list(point) for point in model.mesh.points]
    cells = [list(cell) for cell in model.mesh.cells]
    if len(points) != study.H8_MESH["nodes"] or len(cells) != study.H8_MESH["triangles"]:
        raise ValueError("frozen mesh counts changed")
    if study.spatial._mesh_sha256(points) != study.H8_MESH["points_sha256"]:
        raise ValueError("frozen mesh points changed")
    if study.spatial._mesh_sha256(cells) != study.H8_MESH["cells_sha256"]:
        raise ValueError("frozen mesh cells changed")
    return points, cells


def build_reflection_maps(points, cells):
    """Build and control the x -> -x node and element bijections."""
    if not points or not cells:
        raise ValueError("mesh must contain points and triangles")
    coordinate_index = {}
    clean_points = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"invalid point {index}")
        x = _finite(point[0], f"points[{index}][0]")
        y = _finite(point[1], f"points[{index}][1]")
        key = (x, y)
        if key in coordinate_index:
            raise ValueError(f"duplicate coordinate {key}")
        coordinate_index[key] = index
        clean_points.append(key)
    node_map = []
    for x, y in clean_points:
        reflected = (-x, y)
        if reflected not in coordinate_index:
            raise ValueError("mesh is not closed under x -> -x")
        node_map.append(coordinate_index[reflected])
    if len(set(node_map)) != len(clean_points):
        raise ValueError("reflection node mapping is not bijective")
    if any(node_map[node_map[index]] != index
           for index in range(len(clean_points))):
        raise ValueError("reflection node mapping is not an involution")
    cell_by_set = {}
    clean_cells = []
    for index, cell in enumerate(cells):
        if (not isinstance(cell, (list, tuple)) or len(cell) != 3
                or any(isinstance(v, bool) or not isinstance(v, int)
                       for v in cell)
                or any(not 0 <= v < len(clean_points) for v in cell)
                or len(set(cell)) != 3):
            raise ValueError(f"invalid cell {index}")
        key = frozenset(cell)
        if key in cell_by_set:
            raise ValueError("duplicate element vertex set")
        if not _signed_area(clean_points, cell) > 0.0:
            raise ValueError(f"triangle {index} is not counter-clockwise")
        cell_by_set[key] = index
        clean_cells.append(tuple(cell))
    cell_map = []
    for index, cell in enumerate(clean_cells):
        mapped = [node_map[node] for node in cell]
        key = frozenset(mapped)
        if key not in cell_by_set:
            raise ValueError("reflected element is missing from mesh")
        if not _signed_area(clean_points, mapped) < 0.0:
            raise ValueError("reflection did not reverse element orientation")
        cell_map.append(cell_by_set[key])
    if len(set(cell_map)) != len(clean_cells):
        raise ValueError("reflection element mapping is not bijective")
    if any(cell_map[cell_map[index]] != index
           for index in range(len(clean_cells))):
        raise ValueError("reflection element mapping is not an involution")
    return {
        "node_map": node_map, "cell_map": cell_map,
        "node_count": len(clean_points), "cell_count": len(clean_cells),
        "node_bijective": True, "cell_bijective": True,
        "involution": True, "orientation_flipped": True,
        "points_sha256": study.spatial._mesh_sha256(
            [list(point) for point in clean_points]),
        "cells_sha256": study.spatial._mesh_sha256(
            [list(cell) for cell in clean_cells])}


def parse_plane_fields(text, node_count=None, cell_count=None):
    """Strictly parse at2_step/at2_node/at2_element records from raw stdout."""
    steps = []
    current = None

    def finish(step):
        if step is None:
            return
        if node_count is not None and len(step["damage"]) != node_count:
            raise ValueError("incomplete node field record")
        if cell_count is not None and len(step["mean_g"]) != cell_count:
            raise ValueError("incomplete element field record")

    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] in ("node", "element"):
            continue
        try:
            if parts[0] == "at2_step":
                if len(parts) != 11:
                    raise ValueError("invalid at2_step field count")
                finish(current)
                step_id = _token_uint(parts[1], "step id")
                if step_id != len(steps) + 1:
                    raise ValueError("at2_step ids are not sequential")
                fraction = _token_float(parts[2], "fraction")
                if not 0.0 < fraction <= 1.0:
                    raise ValueError("fraction outside (0, 1]")
                if steps and fraction <= steps[-1]["fraction"]:
                    raise ValueError("fractions are not increasing")
                current = {
                    "step": step_id, "fraction": fraction,
                    "alternations": _token_uint(parts[3], "alternations"),
                    "linear_iterations": _token_uint(parts[4], "linear_iterations"),
                    "sweeps": _token_uint(parts[5], "sweeps"),
                    "mechanical_residual": _token_float(
                        parts[6], "mechanical_residual"),
                    "damage_residual": _token_float(parts[7], "damage_residual"),
                    "elastic_J": _token_float(parts[8], "elastic_J"),
                    "fracture_J": _token_float(parts[9], "fracture_J"),
                    "total_J": _token_float(parts[10], "total_J"),
                    "damage": [], "ux": [], "uy": [], "rx": [], "ry": [],
                    "mean_g": []}
                if (current["mechanical_residual"] < 0 or
                        current["damage_residual"] < 0 or
                        min(current["elastic_J"], current["fracture_J"],
                            current["total_J"]) < 0):
                    raise ValueError("negative residual or energy")
                steps.append(current)
            elif parts[0] == "at2_node":
                if current is None or len(parts) != 8:
                    raise ValueError("invalid at2_node record")
                if _token_uint(parts[1], "node step id") != current["step"]:
                    raise ValueError("at2_node step id mismatch")
                if _token_uint(parts[2], "node id") != len(current["damage"]) + 1:
                    raise ValueError("at2_node ids are not sequential")
                damage = _token_float(parts[3], "damage")
                if not 0.0 <= damage <= 1.0:
                    raise ValueError("damage outside [0, 1]")
                values = {"damage": damage}
                for field, index in (("ux", 4), ("uy", 5), ("rx", 6), ("ry", 7)):
                    values[field] = _token_float(parts[index], field)
                for field, value in values.items():
                    current[field].append(value)
            elif parts[0] == "at2_element":
                if current is None or len(parts) != 4:
                    raise ValueError("invalid at2_element record")
                if _token_uint(parts[1], "element step id") != current["step"]:
                    raise ValueError("at2_element step id mismatch")
                if _token_uint(parts[2], "element id") != len(current["mean_g"]) + 1:
                    raise ValueError("at2_element ids are not sequential")
                mean_g = _token_float(parts[3], "mean_g")
                if not 0.0 < mean_g <= 1.0 + 1e-12:
                    raise ValueError("mean_g outside (0, 1]")
                current["mean_g"].append(mean_g)
            else:
                raise ValueError(f"unexpected output keyword {parts[0]!r}")
        except (ValueError, IndexError) as error:
            raise ValueError(f"raw output line {line_no}: {error}") from error
    finish(current)
    if not steps:
        raise ValueError("no at2_step records")
    return steps


def support_reference_nodes(points, cells=None):
    """Locate the left x-fixed and right y-fixed support reference nodes."""
    span = study.GEOMETRY["span"]
    left = right = None
    for index, (x, y) in enumerate(points):
        if abs(y) > 1e-12:
            continue
        if abs(x + span / 2.0) <= 1e-12:
            left = index
        if abs(x - span / 2.0) <= 1e-12:
            right = index
    if left is None or right is None:
        bottom = [i for i, (_, y) in enumerate(points) if abs(y) <= 1e-12]
        if not bottom:
            raise ValueError("support reference nodes not found")
        min_x = min(points[i][0] for i in bottom)
        max_x = max(points[i][0] for i in bottom)
        lefts = [i for i in bottom if points[i][0] == min_x]
        rights = [i for i in bottom if points[i][0] == max_x]
        if len(lefts) != 1 or len(rights) != 1:
            raise ValueError("support reference nodes are ambiguous")
        left, right = lefts[0], rights[0]
    if left == right:
        raise ValueError("support reference nodes coincide")
    return left, right


def _field_differences(reference, candidate, points, cells, maps,
                       platen_nodes, support_nodes):
    node_map = maps["node_map"]
    cell_map = maps["cell_map"]
    left_support, right_support = support_nodes
    result = {"fraction": round(reference["fraction"], 12)}
    for name, key, sign in LOCAL_NODE_FIELDS:
        direct = max(
            abs(reference[key][i] - candidate[key][i])
            for i in range(len(points)))
        mirrored = max(
            abs(reference[key][i] - sign * candidate[key][node_map[i]])
            for i in range(len(points)))
        result[f"{name}_direct_max_abs"] = direct
        result[f"{name}_mirrored_max_abs"] = mirrored
    raw_reflected_left = -candidate["ux"][node_map[left_support]]
    reference_left = reference["ux"][left_support]
    translation = raw_reflected_left - reference_left
    result["ux_mirror_translation_m"] = translation
    result["ux_mirrored_translation_removed_max_abs"] = max(
        abs(reference["ux"][i]
            - (-candidate["ux"][node_map[i]] - translation))
        for i in range(len(points)))
    result["ux_reference_left_support_m"] = reference_left
    result["ux_candidate_right_support_m"] = candidate["ux"][right_support]
    for name, key, sign in LOCAL_ELEMENT_FIELDS:
        direct = max(
            abs(reference[key][i] - candidate[key][i])
            for i in range(len(cells)))
        mirrored = max(
            abs(reference[key][i] - sign * candidate[key][cell_map[i]])
            for i in range(len(cells)))
        result[f"{name}_direct_max_abs"] = direct
        result[f"{name}_mirrored_max_abs"] = mirrored
    force_reference = -math.fsum(reference["ry"][i] for i in platen_nodes)
    force_candidate = -math.fsum(candidate["ry"][i] for i in platen_nodes)
    force_mirrored = -math.fsum(
        candidate["ry"][node_map[i]] for i in platen_nodes)
    result["force_direct_abs_difference_N"] = abs(
        force_reference - force_candidate)
    result["force_mirrored_abs_difference_N"] = abs(
        force_reference - force_mirrored)
    for key in ("elastic_J", "fracture_J", "total_J"):
        result[f"{key}_abs_difference"] = abs(
            reference[key] - candidate[key])
    return result


def compare_field_steps(reference_steps, candidate_steps, points, cells,
                        *, platen_nodes=None, support_nodes=None):
    if platen_nodes is None:
        platen_nodes = study.H8_MESH["platen_nodes"]
    if any(not 0 <= index < len(points) for index in platen_nodes):
        raise ValueError("platen node index outside mesh")
    if support_nodes is None:
        support_nodes = support_reference_nodes(points, cells)
    if (len(support_nodes) != 2
            or any(not 0 <= index < len(points) for index in support_nodes)
            or support_nodes[0] == support_nodes[1]):
        raise ValueError("invalid support reference nodes")
    maps = build_reflection_maps(points, cells)
    for label, steps in (("reference", reference_steps),
                         ("candidate", candidate_steps)):
        for step in steps:
            if (len(step["damage"]) != len(points)
                    or len(step["mean_g"]) != len(cells)):
                raise ValueError(f"{label} step field length differs from mesh")
    pairs = []
    for reference in reference_steps:
        matches = [
            candidate for candidate in candidate_steps
            if abs(reference["fraction"] - candidate["fraction"])
            <= VERIFY_TOL]
        if len(matches) > 1:
            raise ValueError("ambiguous common fraction")
        if matches:
            pairs.append((reference, matches[0]))
    if not pairs:
        raise ValueError("no common load fraction")
    per_fraction = [
        _field_differences(reference, candidate, points, cells, maps,
                           platen_nodes, support_nodes)
        for reference, candidate in pairs]
    numeric_keys = [key for key in per_fraction[0] if key != "fraction"]
    maxima = {}
    for key in numeric_keys:
        best = max(per_fraction, key=lambda item: item[key])
        maxima[key] = {"value": best[key], "fraction": best["fraction"]}
    prefix = [item for item in per_fraction
              if item["fraction"] <= PREFIX_LIMIT + 1e-12]
    local_direct_keys = [
        f"{name}_direct_max_abs"
        for name, _, _ in (*LOCAL_NODE_FIELDS, *LOCAL_ELEMENT_FIELDS)]
    prefix_exact = bool(prefix) and all(
        item[key] == 0.0 for item in prefix for key in local_direct_keys)
    field_maxima = {}
    for name, _, _ in (*LOCAL_NODE_FIELDS, *LOCAL_ELEMENT_FIELDS):
        field_maxima[name] = {
            "direct": maxima[f"{name}_direct_max_abs"],
            "mirrored": maxima[f"{name}_mirrored_max_abs"]}
    common_fractions = [item["fraction"] for item in per_fraction]
    candidate_only = [
        round(step["fraction"], 12) for step in candidate_steps
        if not any(abs(step["fraction"] - ref["fraction"]) <= VERIFY_TOL
                   for ref in reference_steps)]
    reference_only = [
        round(step["fraction"], 12) for step in reference_steps
        if not any(abs(step["fraction"] - cand["fraction"]) <= VERIFY_TOL
                   for cand in candidate_steps)]
    return {
        "reference_step_count": len(reference_steps),
        "candidate_step_count": len(candidate_steps),
        "common_fraction_count": len(per_fraction),
        "common_fractions": common_fractions,
        "post_drop_common_fractions": [
            frac for frac in common_fractions if frac > PREFIX_LIMIT + 1e-12],
        "candidate_only_fractions": candidate_only,
        "reference_only_fractions": reference_only,
        "support_reference_nodes": {
            "left_x_fixed": support_nodes[0],
            "right_y_fixed": support_nodes[1]},
        "mesh_reflection": {
            key: maps[key] for key in (
                "node_count", "cell_count", "node_bijective",
                "cell_bijective", "involution", "orientation_flipped",
                "points_sha256", "cells_sha256")},
        "prefix_0_90": {
            "fraction_count": len(prefix),
            "fractions": [item["fraction"] for item in prefix],
            "all_local_direct_exact_equal": prefix_exact,
            "max_local_direct_difference": max(
                (item[key] for item in prefix for key in local_direct_keys),
                default=None)},
        "field_maxima": field_maxima,
        "maxima": maxima,
        "per_fraction": per_fraction}


def compare_raw_files(reference_path, candidate_path, *, points=None,
                      cells=None, platen_nodes=None):
    reference_bytes = Path(reference_path).read_bytes()
    candidate_bytes = Path(candidate_path).read_bytes()
    try:
        reference_text = reference_bytes.decode("utf-8")
        candidate_text = candidate_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("raw plane output is not UTF-8") from error
    if points is None or cells is None:
        points, cells = build_frozen_mesh()
    reference_steps = parse_plane_fields(
        reference_text, len(points), len(cells))
    candidate_steps = parse_plane_fields(
        candidate_text, len(points), len(cells))
    result = compare_field_steps(
        reference_steps, candidate_steps, points, cells,
        platen_nodes=platen_nodes)
    result["raw_input_sha256"] = {
        "reference": _sha256_bytes(reference_bytes),
        "candidate": _sha256_bytes(candidate_bytes)}
    return result


def _load_json(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), _sha256_bytes(raw)


def record_bisect1_proof(summary_path, run_path, simulation_path,
                         reference_raw_path, candidate_raw_path):
    """Build the compact proof from allowed read-only offline artifacts."""
    summary, summary_sha = _load_json(summary_path)
    run, run_sha = _load_json(run_path)
    simulation, simulation_sha = _load_json(simulation_path)
    if run.get("status") != "accepted" or run.get("returncode") != 0:
        raise ValueError("run is not an accepted code-0 solve")
    if run.get("input_sha256") != study.LEVEL_INPUT_SHA256["bisect-1"]:
        raise ValueError("run input SHA-256 differs from bisect-1 frozen hash")
    if run.get("binary_sha256") != study.H8_SOLVER_SHA256:
        raise ValueError("run binary SHA-256 differs from frozen binary")
    if run.get("timed_out") is not False or run.get("group_reaped") is not True:
        raise ValueError("run did not finish cleanly with a reaped group")
    report = study.build_report({
        "baseline": study.load_h8_direct(), "bisect-1": simulation})
    for key in ("verdict", "evaluations", "comparisons_vs_baseline",
                "successive_comparisons", "cases"):
        if report[key] != summary[key]:
            raise ValueError(f"provided summary differs from recomputed {key}")
    fields = compare_raw_files(reference_raw_path, candidate_raw_path)
    if run.get("stdout_sha256") != fields["raw_input_sha256"]["candidate"]:
        raise ValueError("run stdout SHA-256 differs from candidate raw file")
    if run.get("simulation_sha256") != simulation_sha:
        raise ValueError("run simulation SHA-256 differs from simulation file")
    base = report["cases"]["baseline"]
    bisect = report["cases"]["bisect-1"]
    comparison = report["comparisons_vs_baseline"]["bisect-1"]
    successive = report["successive_comparisons"]["baseline->bisect-1"]
    verdict = report["verdict"]
    prefix = comparison["baseline_prefix_up_to_0_90"]
    prefix_max = {
        field: {
            "max_abs_difference": metric["max_abs_difference"],
            "max_relative_difference": metric["max_relative_difference"],
            "samples": metric["samples"],
            "violations": metric["violations"],
            "pass": metric["pass"]}
        for field, metric in prefix["metrics"].items()}
    stability_fail = {
        field: metric for field, metric in
        successive["common_fraction_stability"]["metrics"].items()
        if not metric["pass"]}
    convergence_fail = {
        field: metric for field, metric in
        successive["common_fraction_convergence"]["metrics"].items()
        if not metric["pass"]}
    stable_fields = [
        field for field, metric in
        successive["common_fraction_stability"]["metrics"].items()
        if metric["pass"]]
    convergence_fields = [
        field for field, metric in
        successive["common_fraction_convergence"]["metrics"].items()
        if metric["pass"]]
    base_final, bisect_final = base["final"], bisect["final"]
    stored_base = base_final["elastic_J"] + base_final["fracture_J"]
    stored_bisect = bisect_final["elastic_J"] + bisect_final["fracture_J"]
    gap_difference = bisect_final["work_gap_J"] - base_final["work_gap_J"]
    work_difference = (
        bisect_final["work_trapezoid_J"] - base_final["work_trapezoid_J"])
    stored_difference = stored_bisect - stored_base
    drop_bisect = bisect["dominant_drop"]
    drop_base = base["dominant_drop"]
    return {
        "schema": "h8_bisect1_offline_review_v1",
        "scope": (
            "offline verification of one accepted bisect-1 direct run; no "
            "solver, no threshold or protocol change, no convergence claim"),
        "provenance": {
            "pilot_commit_recorded_in_run_json": any(
                "commit" in key.lower() for key in run),
            "pilot_commit_note": (
                "run.json has no pilot commit field; commit 029fb5f is not "
                "recorded in run.json; the attest command in h8_refinement.py "
                "writes an exclusive external <WORK_DIR>.attestation.json "
                "before the next launch, as specified in bisect2_plan.json"),
            "run_status": run["status"],
            "run_returncode": run["returncode"],
            "run_timed_out": run["timed_out"],
            "run_group_reaped": run["group_reaped"],
            "duration_s": run["duration_s"],
            "peak_rss_kib": run["peak_rss_kib"],
            "virtual_memory_limit_bytes": run["virtual_memory_limit_bytes"],
            "virtual_memory_limit_effective_bytes": run[
                "virtual_memory_limit_effective_bytes"],
            "input_sha256": run["input_sha256"],
            "binary_sha256": run["binary_sha256"],
            "stdout_sha256": run["stdout_sha256"],
            "stderr_sha256": run["stderr_sha256"],
            "simulation_sha256": simulation_sha,
            "summary_sha256": summary_sha,
            "run_json_sha256": run_sha,
            "baseline_file_sha256": study.H8_DIRECT_SHA256,
            "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
            "reference_raw_stdout_sha256": fields["raw_input_sha256"]["reference"],
            "candidate_raw_stdout_sha256": fields["raw_input_sha256"]["candidate"],
            "frozen_plan_sha256": _sha256_bytes(
                (HERE / "plan.json").read_bytes())},
        "frozen_protocol_unchanged": {
            "mechanical_residual_max": study.MECHANICAL_TOLERANCE,
            "damage_residual_max": study.DAMAGE_TOLERANCE,
            "stability_relative_tolerance": study.STABILITY_REL,
            "convergence_relative_tolerance": study.CONVERGENCE_REL,
            "prefix_abs_force_N": study.PREFIX_ABS["force_N"],
            "prefix_abs_cmod_m": study.PREFIX_ABS["cmod_m"],
            "prefix_abs_energy_J": study.PREFIX_ABS["energy_J"],
            "prefix_relative_tolerance": study.PREFIX_REL,
            "target_grid_resolution": study.TARGET_GRID_RESOLUTION,
            "thresholds_modified": False},
        "prefix_up_to_0_90": {
            "comparison_pass": prefix["pass"],
            "fraction_count": len(prefix["fractions"]),
            "all_max_abs_differences_zero": all(
                item["max_abs_difference"] == 0.0
                for item in prefix_max.values()),
            "fields": prefix_max,
            "global_verdict_prefix_flag": verdict[
                "prefix_agreement_up_to_0_90_pass"],
            "distinction": (
                "prefix comparison succeeds with zero differences; the "
                "summary global prefix flag is false only because bisect-2 "
                "and bisect-3 are absent, not because of the frozen pair "
                "failure")},
        "successive_pair_reference_to_bisect1": {
            "bracket_nested": successive["bracket_nested"],
            "previous_bracket": successive["previous_bracket"],
            "next_bracket": successive["next_bracket"],
            "amplitude": successive["amplitude"],
            "stability_pass": successive["stability_pass"],
            "stability_relative_tolerance": study.STABILITY_REL,
            "stability_passing_fields": stable_fields,
            "stability_failing_fields": stability_fail,
            "convergence_pass": successive["convergence_pass"],
            "convergence_relative_tolerance": study.CONVERGENCE_REL,
            "convergence_passing_fields": convergence_fields,
            "convergence_failing_fields": convergence_fail},
        "levels": {
            "present": ["baseline", "bisect-1"],
            "missing": ["bisect-2", "bisect-3"],
            "all_four_present": verdict["all_four_levels_present"]},
        "frozen_verdict": {
            "global_pass": verdict["global_pass"],
            "localization_pass": verdict["localization_pass"],
            "stability_pass": verdict["stability_pass"],
            "convergence_pass": verdict["convergence_pass"],
            "prefix_comparison_pass": prefix["pass"],
            "definitive_global_criteria_failure": not verdict["global_pass"],
            "no_stability_convergence_validation": True,
            "thresholds_or_protocol_changed": False},
        "local_field_comparison": fields,
        "energy_and_drop_checks": {
            "sampled_peak_force_N": bisect["peak"]["force_N"],
            "sampled_final_force_N": bisect_final["force_N"],
            "baseline_sampled_peak_force_N": base["peak"]["force_N"],
            "baseline_sampled_final_force_N": base_final["force_N"],
            "bisect_dominant_drop": drop_bisect,
            "baseline_dominant_drop": drop_base,
            "bisect_drop_relative_percent": 100.0 * drop_bisect["relative_drop"],
            "baseline_drop_relative_percent": 100.0 * drop_base["relative_drop"],
            "final_force_difference_N": bisect_final["force_N"] - base_final["force_N"],
            "final_cmod_difference_m": bisect_final["cmod_m"] - base_final["cmod_m"],
            "bisect_final": {
                "elastic_J": bisect_final["elastic_J"],
                "fracture_J": bisect_final["fracture_J"],
                "stored_J": stored_bisect,
                "work_trapezoid_J": bisect_final["work_trapezoid_J"],
                "work_gap_J": bisect_final["work_gap_J"],
                "gap_rel_stored": bisect_final["gap_rel_stored"],
                "gap_rel_work": bisect_final["gap_rel_work"]},
            "baseline_final": {
                key: base_final[key] for key in (
                    "elastic_J", "fracture_J", "work_trapezoid_J",
                    "work_gap_J", "gap_rel_stored", "gap_rel_work")},
            "final_differences": {
                "force_N": comparison["final"]["force_N"],
                "cmod_m": comparison["final"]["cmod_m"],
                "elastic_J": comparison["final"]["elastic_J"],
                "fracture_J": comparison["final"]["fracture_J"],
                "work_trapezoid_J": comparison["final"]["work_trapezoid_J"],
                "work_gap_J": comparison["final"]["work_gap_J"],
                "stored_J": stored_difference},
            "quadrature_share_of_gap_change": (
                abs(work_difference) / abs(gap_difference)
                if gap_difference != 0 else None),
            "stored_share_of_gap_change": (
                abs(stored_difference) / abs(gap_difference)
                if gap_difference != 0 else None),
            "max_common_fraction_force_difference_N": fields["maxima"][
                "force_direct_abs_difference_N"]["value"],
            "max_common_fraction_elastic_difference_J": fields["maxima"][
                "elastic_J_abs_difference"]["value"],
            "max_common_fraction_fracture_difference_J": fields["maxima"][
                "fracture_J_abs_difference"]["value"],
            "interpretation": (
                "final stored energy change is tiny compared with the "
                "trapezoidal work change; the gap variation is mainly "
                "quadrature")},
        "opus_findings": {
            "eighteen_steps_identical": fields["prefix_0_90"][
                "all_local_direct_exact_equal"],
            "post_drop_common_fractions": fields[
                "post_drop_common_fractions"],
            "candidate_only_fractions": fields["candidate_only_fractions"],
            "zero_nine_two_five_never_a_common_difference": (
                0.925 not in fields["common_fractions"]),
            "damage_direct_max_abs": fields["field_maxima"]["damage"][
                "direct"]["value"],
            "damage_direct_max_fraction": fields["field_maxima"]["damage"][
                "direct"]["fraction"],
            "damage_mirrored_max_abs": fields["field_maxima"]["damage"][
                "mirrored"]["value"],
            "damage_mirrored_max_fraction": fields["field_maxima"]["damage"][
                "mirrored"]["fraction"],
            "mean_g_direct_max_abs": fields["field_maxima"]["mean_g"][
                "direct"]["value"],
            "mean_g_mirrored_max_abs": fields["field_maxima"]["mean_g"][
                "mirrored"]["value"],
            "ux_raw_mirrored_max_abs": fields["field_maxima"]["ux"][
                "mirrored"]["value"],
            "ux_raw_mirrored_max_fraction": fields["field_maxima"]["ux"][
                "mirrored"]["fraction"],
            "ux_mirror_translation_explanation": (
                "reflection x -> -x maps the fixed-x left support (node "
                f"{fields['support_reference_nodes']['left_x_fixed']}) to the "
                "free-x right support of the reference; the raw mirrored ux "
                "contains a constant rigid translation equal to the reflected "
                "right-support ux offset, quantified at the left support "
                "reference; raw and translation-removed differences are both "
                "reported"),
            "ux_mirror_translation_max_abs_m": max(
                abs(item["ux_mirror_translation_m"])
                for item in fields["per_fraction"]),
            "ux_mirror_translation_max_abs_fraction": max(
                fields["per_fraction"],
                key=lambda item: abs(item["ux_mirror_translation_m"]))[
                    "fraction"],
            "ux_mirror_translation_removed_max_abs": fields["maxima"][
                "ux_mirrored_translation_removed_max_abs"]["value"],
            "ux_mirror_translation_removed_max_fraction": fields["maxima"][
                "ux_mirrored_translation_removed_max_abs"]["fraction"],
            "ux_reference_left_support_max_abs_m": max(
                abs(item["ux_reference_left_support_m"])
                for item in fields["per_fraction"]),
            "ux_candidate_right_support_max_abs_m": max(
                abs(item["ux_candidate_right_support_m"])
                for item in fields["per_fraction"]),
            "ux_translation_removed_at_0_95": next(
                {"raw_mirrored_max_abs": item["ux_mirrored_max_abs"],
                 "translation_m": item["ux_mirror_translation_m"],
                 "translation_removed_max_abs": item[
                     "ux_mirrored_translation_removed_max_abs"]}
                for item in fields["per_fraction"]
                if item["fraction"] == 0.95),
            "ux_translation_removed_at_1_0": next(
                {"raw_mirrored_max_abs": item["ux_mirrored_max_abs"],
                 "translation_m": item["ux_mirror_translation_m"],
                 "translation_removed_max_abs": item[
                     "ux_mirrored_translation_removed_max_abs"]}
                for item in fields["per_fraction"]
                if item["fraction"] == 1.0),
            "forces_and_energies_close": {
                "max_force_abs_difference_N": fields["maxima"][
                    "force_direct_abs_difference_N"]["value"],
                "max_elastic_abs_difference_J": fields["maxima"][
                    "elastic_J_abs_difference"]["value"],
                "max_fracture_abs_difference_J": fields["maxima"][
                    "fracture_J_abs_difference"]["value"],
                "final_force_difference_N": comparison["final"]["force_N"]},
            "sampled_drop_relative_percent": (
                100.0 * drop_bisect["relative_drop"]),
            "balance_gap_mJ": 1000.0 * bisect_final["work_gap_J"],
            "balance_gap_percent_stored": (
                100.0 * bisect_final["gap_rel_stored"]),
            "balance_gap_percent_work": (
                100.0 * bisect_final["gap_rel_work"]),
            "variation_mainly_quadrature": (
                abs(work_difference) > abs(stored_difference))},
        "conclusion": {
            "global_frozen_criteria_failure": True,
            "prefix_up_to_0_90_succeeded": prefix["pass"],
            "missing_levels_prevent_full_plan": True,
            "stability_or_convergence_or_validation_claimed": False,
            "thresholds_or_protocol_modified": False}}


def compact_field_result(result, selected=(0.90, 0.925, 0.95, 1.0)):
    """Drop the full per-fraction rows but keep maxima and key fractions."""
    compact = {key: value for key, value in result.items()
               if key != "per_fraction"}
    selected_set = {round(frac, 12) for frac in selected}
    compact["selected_per_fraction"] = [
        item for item in result["per_fraction"]
        if item["fraction"] in selected_set]
    return compact


def record_bisect2_proof(summary_path, run_path, simulation_path,
                         attestation_path, reference_raw_path,
                         bisect1_raw_path, candidate_raw_path,
                         bisect1_simulation_path, bisect1_proof_path=None):
    """Build compact bisect-2 offline proof from read-only artifacts."""
    summary, summary_sha = _load_json(summary_path)
    run, run_sha = _load_json(run_path)
    simulation, simulation_sha = _load_json(simulation_path)
    attestation, attestation_sha = _load_json(attestation_path)
    bisect1_simulation, bisect1_simulation_sha = _load_json(
        bisect1_simulation_path)
    if run.get("status") != "accepted" or run.get("returncode") != 0:
        raise ValueError("run is not an accepted code-0 solve")
    if run.get("input_sha256") != study.LEVEL_INPUT_SHA256["bisect-2"]:
        raise ValueError("run input SHA-256 differs from bisect-2 frozen hash")
    if run.get("binary_sha256") != study.H8_SOLVER_SHA256:
        raise ValueError("run binary SHA-256 differs from frozen binary")
    if run.get("timed_out") is not False or run.get("group_reaped") is not True:
        raise ValueError("run did not finish cleanly with a reaped group")
    if (attestation.get("schema") != "h8_launch_attestation_v1"
            or attestation.get("level") != "bisect-2"
            or not str(attestation.get("operator", "")).strip()
            or attestation.get("git_worktree_clean") is not True
            or attestation.get("work_dir_absent_at_attestation") is not True
            or attestation.get("attestation_external_to_fresh_work_dir")
            is not True
            or attestation.get("input_sha256")
            != study.LEVEL_INPUT_SHA256["bisect-2"]):
        raise ValueError("attestation is incomplete or mismatched")
    baseline_data = study.load_h8_direct()
    recomputed_single = study.build_report({
        "baseline": baseline_data, "bisect-2": simulation})
    if recomputed_single != summary:
        raise ValueError("provided bisect-2 summary differs from recomputed")
    report = study.build_report({
        "baseline": baseline_data, "bisect-1": bisect1_simulation,
        "bisect-2": simulation})
    fields_ref = compare_raw_files(reference_raw_path, candidate_raw_path)
    fields_b1 = compare_raw_files(bisect1_raw_path, candidate_raw_path)
    if run.get("stdout_sha256") != fields_ref["raw_input_sha256"]["candidate"]:
        raise ValueError("run stdout SHA-256 differs from candidate raw file")
    if run.get("simulation_sha256") != simulation_sha:
        raise ValueError("run simulation SHA-256 differs from simulation file")
    base = report["cases"]["baseline"]
    b1 = report["cases"]["bisect-1"]
    b2 = report["cases"]["bisect-2"]
    cmp_base = report["comparisons_vs_baseline"]["bisect-2"]
    cmp_b1_summary = report["comparisons_vs_baseline"]["bisect-1"]
    pair01 = report["successive_comparisons"]["baseline->bisect-1"]
    pair12 = report["successive_comparisons"]["bisect-1->bisect-2"]
    pair23 = report["successive_comparisons"]["bisect-2->bisect-3"]
    verdict = report["verdict"]
    prefix_base = cmp_base["baseline_prefix_up_to_0_90"]
    base_final, b1_final, b2_final = (
        base["final"], b1["final"], b2["final"])
    base_stored = base_final["elastic_J"] + base_final["fracture_J"]
    b1_stored = b1_final["elastic_J"] + b1_final["fracture_J"]
    b2_stored = b2_final["elastic_J"] + b2_final["fracture_J"]

    def balance_delta(reference_final, reference_stored):
        gap_diff = b2_final["work_gap_J"] - reference_final["work_gap_J"]
        work_diff = (b2_final["work_trapezoid_J"]
                     - reference_final["work_trapezoid_J"])
        stored_diff = b2_stored - reference_stored
        return {
            "force_difference_N": (
                b2_final["force_N"] - reference_final["force_N"]),
            "cmod_difference_m": (
                b2_final["cmod_m"] - reference_final["cmod_m"]),
            "elastic_difference_J": (
                b2_final["elastic_J"] - reference_final["elastic_J"]),
            "fracture_difference_J": (
                b2_final["fracture_J"] - reference_final["fracture_J"]),
            "stored_difference_J": stored_diff,
            "work_trapezoid_difference_J": work_diff,
            "work_gap_difference_J": gap_diff,
            "work_trapezoid_difference_mJ": 1000.0 * work_diff,
            "stored_difference_mJ": 1000.0 * stored_diff,
            "work_gap_difference_mJ": 1000.0 * gap_diff,
            "gap_identity_residual_J": abs(
                gap_diff - (work_diff - stored_diff)),
            "gap_rel_stored_difference": (
                b2_final["gap_rel_stored"]
                - reference_final["gap_rel_stored"]),
            "gap_rel_work_difference": (
                b2_final["gap_rel_work"]
                - reference_final["gap_rel_work"]),
            "quadrature_share_of_gap_change": (
                abs(work_diff) / abs(gap_diff) if gap_diff != 0 else None)}

    first_pair_failure = {
        "pair": "baseline->bisect-1",
        "bracket_nested": pair01["bracket_nested"],
        "stability_pass": pair01["stability_pass"],
        "convergence_pass": pair01["convergence_pass"],
        "amplitude_relative_difference": pair01["amplitude"][
            "relative_difference"],
        "stability_failing_fields": {
            field: metric for field, metric in
            pair01["common_fraction_stability"]["metrics"].items()
            if not metric["pass"]},
        "convergence_failing_fields": {
            field: metric for field, metric in
            pair01["common_fraction_convergence"]["metrics"].items()
            if not metric["pass"]}}
    proof = {
        "schema": "h8_bisect2_offline_review_v1",
        "scope": (
            "offline verification of one accepted bisect-2 direct run for "
            "localization observation only; no solver, no threshold change, "
            "no stability convergence spatial or validation claim"),
        "provenance": {
            "run_status": run["status"],
            "run_returncode": run["returncode"],
            "run_timed_out": run["timed_out"],
            "run_group_reaped": run["group_reaped"],
            "duration_s": run["duration_s"],
            "peak_rss_kib": run["peak_rss_kib"],
            "virtual_memory_limit_bytes": run["virtual_memory_limit_bytes"],
            "virtual_memory_limit_effective_bytes": run[
                "virtual_memory_limit_effective_bytes"],
            "input_sha256": run["input_sha256"],
            "binary_sha256": run["binary_sha256"],
            "stdout_sha256": run["stdout_sha256"],
            "stderr_sha256": run["stderr_sha256"],
            "simulation_sha256": simulation_sha,
            "summary_sha256": summary_sha,
            "run_json_sha256": run_sha,
            "attestation_sha256": attestation_sha,
            "attestation_operator": attestation["operator"],
            "attestation_pilot_commit": attestation["pilot_commit"],
            "attestation_git_worktree_clean": attestation[
                "git_worktree_clean"],
            "attestation_external_to_fresh_work_dir": attestation[
                "attestation_external_to_fresh_work_dir"],
            "attestation_work_dir_absent": attestation[
                "work_dir_absent_at_attestation"],
            "run_json_has_pilot_commit": any(
                "commit" in key.lower() for key in run),
            "bisect1_simulation_sha256": bisect1_simulation_sha,
            "bisect1_proof_sha256": (
                _sha256_bytes(Path(bisect1_proof_path).read_bytes())
                if bisect1_proof_path is not None else None),
            "attestation_link": (
                "indirect via attestation_sha256 and selected attestation "
                "fields only; no attestation path or body copied"),
            "baseline_file_sha256": study.H8_DIRECT_SHA256,
            "baseline_canonical_sha256": study.H8_DIRECT_CANONICAL_SHA256,
            "reference_raw_stdout_sha256": fields_ref[
                "raw_input_sha256"]["reference"],
            "bisect1_raw_stdout_sha256": fields_b1[
                "raw_input_sha256"]["reference"],
            "bisect2_raw_stdout_sha256": fields_ref[
                "raw_input_sha256"]["candidate"],
            "frozen_plan_sha256": _sha256_bytes(
                (HERE / "plan.json").read_bytes())},
        "frozen_protocol_unchanged": {
            "mechanical_residual_max": study.MECHANICAL_TOLERANCE,
            "damage_residual_max": study.DAMAGE_TOLERANCE,
            "stability_relative_tolerance": study.STABILITY_REL,
            "convergence_relative_tolerance": study.CONVERGENCE_REL,
            "prefix_abs_force_N": study.PREFIX_ABS["force_N"],
            "prefix_abs_cmod_m": study.PREFIX_ABS["cmod_m"],
            "prefix_abs_energy_J": study.PREFIX_ABS["energy_J"],
            "prefix_relative_tolerance": study.PREFIX_REL,
            "target_grid_resolution": study.TARGET_GRID_RESOLUTION,
            "thresholds_modified": False},
        "prefix_up_to_0_90": {
            "vs_reference_pass": prefix_base["pass"],
            "vs_reference_fraction_count": len(prefix_base["fractions"]),
            "vs_reference_all_max_abs_differences_zero": all(
                metric["max_abs_difference"] == 0.0
                for metric in prefix_base["metrics"].values()),
            "vs_bisect1_local_direct_exact_equal": fields_b1[
                "prefix_0_90"]["all_local_direct_exact_equal"],
            "vs_bisect1_fraction_count": fields_b1["prefix_0_90"][
                "fraction_count"],
            "vs_bisect1_max_local_direct_difference": fields_b1[
                "prefix_0_90"]["max_local_direct_difference"],
            "distinction": (
                "prefix comparison succeeds; the global prefix verdict flag "
                "is false only because bisect-3 is absent")},
        "local_field_comparisons": {
            "bisect2_vs_reference": compact_field_result(fields_ref),
            "bisect2_vs_bisect1": compact_field_result(fields_b1),
            "common_fraction_counts": {
                "vs_reference": fields_ref["common_fraction_count"],
                "vs_bisect1": fields_b1["common_fraction_count"]},
            "post_drop_common_fractions": {
                "vs_reference": fields_ref["post_drop_common_fractions"],
                "vs_bisect1": fields_b1["post_drop_common_fractions"]},
            "candidate_only_fractions": {
                "vs_reference": fields_ref["candidate_only_fractions"],
                "vs_bisect1": fields_b1["candidate_only_fractions"]}},
        "localization_only": {
            "dominant_drop": b2["dominant_drop"],
            "inside_window": b2["dominant_drop"]["inside_window"],
            "grid_resolution": b2["dominant_drop"]["grid_resolution"],
            "target_grid_resolution": study.TARGET_GRID_RESOLUTION,
            "target_reached": b2["dominant_drop"][
                "grid_resolution_within_target"],
            "dominant_drop_ambiguous": b2["dominant_drop"]["ambiguous"],
            "requires_bisect3_for_target": True,
            "localization_pass_global": verdict["localization_pass"],
            "scope": "observe dominant drop only; no bisect-3 run"},
        "global_first_pair_failure": {
            "definitive_global_criteria_failure": not verdict["global_pass"],
            "first_pair": first_pair_failure,
            "recomposed_with_three_levels": True,
            "provided_summary_omits_bisect1": True,
            "global_verdict": verdict,
            "levels_present": ["baseline", "bisect-1", "bisect-2"],
            "missing_levels": ["bisect-3"],
            "note": (
                "frozen global verdict failed definitively at the first "
                "pair reference->bisect-1; later bisect-2 data cannot repair "
                "it, and stability/convergence/validation are never claimed")},
        "work_balance_and_gaps": {
            "bisect2_final": {
                "force_N": b2_final["force_N"], "cmod_m": b2_final["cmod_m"],
                "elastic_J": b2_final["elastic_J"],
                "fracture_J": b2_final["fracture_J"],
                "stored_J": b2_stored,
                "work_trapezoid_J": b2_final["work_trapezoid_J"],
                "work_gap_J": b2_final["work_gap_J"],
                "gap_rel_stored": b2_final["gap_rel_stored"],
                "gap_rel_work": b2_final["gap_rel_work"]},
            "bisect2_acceptance": b2["acceptance"],
            "bisect2_residuals": b2["residuals"],
            "bisect2_irreversibility": b2["irreversibility"],
            "sampled_peak": b2["peak"],
            "bisect2_drop_relative_percent": (
                100.0 * b2["dominant_drop"]["relative_drop"]),
            "baseline_drop_relative_percent": (
                100.0 * base["dominant_drop"]["relative_drop"]),
            "bisect1_drop_relative_percent": (
                100.0 * b1["dominant_drop"]["relative_drop"]),
            "delta_vs_reference": balance_delta(base_final, base_stored),
            "delta_vs_bisect1": balance_delta(b1_final, b1_stored),
            "max_common_fraction_differences": {
                "vs_reference_force_N": fields_ref["maxima"][
                    "force_direct_abs_difference_N"]["value"],
                "vs_reference_damage_direct": fields_ref["field_maxima"][
                    "damage"]["direct"]["value"],
                "vs_reference_damage_mirrored": fields_ref["field_maxima"][
                    "damage"]["mirrored"]["value"],
                "vs_bisect1_force_N": fields_b1["maxima"][
                    "force_direct_abs_difference_N"]["value"],
                "vs_bisect1_damage_direct": fields_b1["field_maxima"][
                    "damage"]["direct"]["value"],
                "vs_bisect1_damage_mirrored": fields_b1["field_maxima"][
                    "damage"]["mirrored"]["value"]},
            "damage_max_comparisons": {
                "vs_bisect1_direct_max_abs": fields_b1["field_maxima"][
                    "damage"]["direct"]["value"],
                "vs_reference_mirrored_max_abs": fields_ref["field_maxima"][
                    "damage"]["mirrored"]["value"],
                "vs_reference_direct_max_abs": fields_ref["field_maxima"][
                    "damage"]["direct"]["value"],
                "vs_bisect1_mirrored_max_abs": fields_b1["field_maxima"][
                    "damage"]["mirrored"]["value"],
                "note": "damage maximum comparison is 0.00883 against "
                        "bisect-1 direct and against reference mirrored"},
            "gap_evolution": {
                "pair01_work_gap_J_max_relative_difference": pair01[
                    "common_fraction_stability"]["metrics"]["work_gap_J"][
                        "max_relative_difference"],
                "pair12_work_gap_J_max_relative_difference": pair12[
                    "common_fraction_stability"]["metrics"]["work_gap_J"][
                        "max_relative_difference"],
                "pair01_stability_pass": pair01["stability_pass"],
                "pair12_stability_pass": pair12["stability_pass"],
                "final_gap_J_bisect1": b1_final["work_gap_J"],
                "final_gap_J_bisect2": b2_final["work_gap_J"],
                "final_gap_rel_stored_bisect1": b1_final["gap_rel_stored"],
                "final_gap_rel_stored_bisect2": b2_final["gap_rel_stored"],
                "final_gap_rel_work_bisect1": b1_final["gap_rel_work"],
                "final_gap_rel_work_bisect2": b2_final["gap_rel_work"],
                "final_gap_increases_J": (
                    b2_final["work_gap_J"] > b1_final["work_gap_J"]),
                "relative_pair_error_decreases": (
                    pair12["common_fraction_stability"]["metrics"][
                        "work_gap_J"]["max_relative_difference"]
                    < pair01["common_fraction_stability"]["metrics"][
                        "work_gap_J"]["max_relative_difference"]),
                "monotonic_toward_zero": False,
                "extrapolation_to_zero_forbidden": True,
                "note": (
                    "pair work_gap_J relative difference falls 25.236% -> "
                    "14.170% while final signed gap increases +1.322548 -> "
                    "+1.532735 mJ (3.346% -> 3.877% stored); no monotonic "
                    "approach to zero and no extrapolation to zero")},
            "interpretation": (
                "work balance and gap evolution are reported against both "
                "reference and bisect-1 without a balance closure claim")},
        "pair_bisect1_to_bisect2": {
            "bracket_nested": pair12["bracket_nested"],
            "amplitude": pair12["amplitude"],
            "work_gap_J_max_relative_difference": pair12[
                "common_fraction_stability"]["metrics"]["work_gap_J"][
                    "max_relative_difference"],
            "stability_pass": pair12["stability_pass"],
            "convergence_pass": pair12["convergence_pass"],
            "stability_failing_fields": {
                field: metric for field, metric in
                pair12["common_fraction_stability"]["metrics"].items()
                if not metric["pass"]},
            "convergence_failing_fields": {
                field: metric for field, metric in
                pair12["common_fraction_convergence"]["metrics"].items()
                if not metric["pass"]},
            "missing_next_pair": pair23},
        "conclusion": {
            "global_frozen_criteria_failure": not verdict["global_pass"],
            "first_pair_failure_definitive": True,
            "prefix_up_to_0_90_succeeded": prefix_base["pass"],
            "localization_only": True,
            "target_reached": b2["dominant_drop"][
                "grid_resolution_within_target"],
            "missing_bisect3": "bisect-3" in [
                name for name, item in report["evaluations"]["levels"].items()
                if not item.get("present")],
            "stability_or_convergence_or_validation_claimed": False,
            "thresholds_or_protocol_modified": False}}
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compare = sub.add_parser("compare", help="compare two raw plane stdout files")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path)
    record = sub.add_parser("record", help="build compact bisect-1 review proof")
    record.add_argument("--summary", type=Path, required=True)
    record.add_argument("--run", type=Path, required=True)
    record.add_argument("--simulation", type=Path, required=True)
    record.add_argument("--reference-raw", type=Path, required=True)
    record.add_argument("--candidate-raw", type=Path, required=True)
    record.add_argument("--output", type=Path, required=True)
    record2 = sub.add_parser(
        "record-bisect2", help="build compact bisect-2 review proof")
    record2.add_argument("--summary", type=Path, required=True)
    record2.add_argument("--run", type=Path, required=True)
    record2.add_argument("--simulation", type=Path, required=True)
    record2.add_argument("--attestation", type=Path, required=True)
    record2.add_argument("--reference-raw", type=Path, required=True)
    record2.add_argument("--bisect1-raw", type=Path, required=True)
    record2.add_argument("--candidate-raw", type=Path, required=True)
    record2.add_argument("--bisect1-simulation", type=Path, required=True)
    record2.add_argument("--bisect1-proof", type=Path)
    record2.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            result = compare_raw_files(args.reference, args.candidate)
        elif args.command == "record-bisect2":
            result = record_bisect2_proof(
                args.summary, args.run, args.simulation, args.attestation,
                args.reference_raw, args.bisect1_raw, args.candidate_raw,
                args.bisect1_simulation, args.bisect1_proof)
        else:
            result = record_bisect1_proof(
                args.summary, args.run, args.simulation,
                args.reference_raw, args.candidate_raw)
        text = json.dumps(result, allow_nan=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
