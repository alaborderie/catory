"""Compact offline record of an Ep121 h8 bisect-3 rerun with a newer solver.

The frozen launch of bisect-3 was refused on its pinned solver and that
refusal stands (bisect3_refusal.json). This record is about a direct
`plane --direct` run of the same input with a later binary. It applies the
frozen functions and thresholds of h8_refinement.py without changing them
and launches no solver. The raw bisect-1 output is not needed: its two pair
verdicts are taken from the pinned historical proofs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import h8_refinement as study  # noqa: E402

SCHEMA = "h8_bisect3_newer_solver_rerun_v1"
HISTORICAL_SHA256 = {
    "bisect1_proof.json":
        "2dd3757ac60901e07f02ee092357c627d11b725848ead4acd064c3f77f7dfb5f",
    "bisect2_proof.json":
        "158bacac4d56407f43b55ea87bc9b96ee293353ea7d424e900343b07d7ac7643",
}
# Public commit whose plane/src, fem and workspace.blood are those of the run.
PUBLIC_COMMIT = "3a97c5ab65362e4c245b483ee92e8d1e8256a036"
PROVENANCE_KEYS = (
    "commit", "tree_clean", "at2_spectral_sha256", "binary_sha256",
    "input_sha256", "started_utc", "exit_code",
    "stdout_sha256", "stderr_sha256")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_provenance(path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(" ")
        if key in PROVENANCE_KEYS:
            _require(key not in found, f"provenance repeats {key}")
            found[key] = value.strip()
    missing = [key for key in PROVENANCE_KEYS if key not in found]
    _require(not missing, f"provenance lacks {missing}")
    return found


def _pinned_proof(name):
    path = HERE / name
    digest = study._sha256_file(path)
    _require(digest == HISTORICAL_SHA256[name], f"{name} SHA-256 changed")
    return json.loads(path.read_text(encoding="utf-8")), digest


def _case(level, path, expected_sha256):
    _require(study._sha256_file(path) == expected_sha256,
             f"{level} stdout SHA-256 differs from its record")
    case = study.parse_raw_case(level, path.read_text(encoding="utf-8"))
    validated = study.validate_refined_case(case, name=level, level=level)
    return case, study.summarize_refined_case(validated)


def _row_differences(first, second, limit):
    """Largest absolute differences over the common load fractions <= limit."""
    left = {round(f, 12): row for f, row in
            zip(study.row_fraction_values(first), first)}
    right = {round(f, 12): row for f, row in
             zip(study.row_fraction_values(second), second)}
    common = sorted(f for f in left if f in right and f <= limit + 1e-12)
    largest = {}
    for field in (*study.SCALAR_FIELDS, "damage"):
        worst = 0.0
        for fraction in common:
            a, b = left[fraction][field], right[fraction][field]
            pairs = zip(a, b) if field == "damage" else ((a, b),)
            worst = max(worst, max(abs(x - y) for x, y in pairs))
        largest[field] = worst
    return {"fraction_count": len(common), "max_abs_difference": largest}


def _compact_pair(pair):
    keys = ("previous_level", "next_level", "both_drops_present",
            "bracket_nested", "previous_bracket", "next_bracket", "amplitude",
            "normalised_changes", "stability_pass", "convergence_pass")
    compact = {key: pair[key] for key in keys}
    for name in ("common_fraction_stability", "common_fraction_convergence"):
        block = pair[name]
        compact[name] = {
            "relative_tolerance": block["relative_tolerance"],
            "pass": block["pass"],
            "failing_fields": {field: item for field, item in
                               block["metrics"].items() if not item["pass"]}}
    return compact


def build(run_dir, bisect2_stdout):
    run_dir = Path(run_dir)
    provenance = _read_provenance(run_dir / "provenance.txt")
    _require(provenance["exit_code"] == "0",
             "the run was not accepted; this record covers accepted runs only")
    _require(provenance["input_sha256"]
             == study.LEVEL_INPUT_SHA256["bisect-3"]
             == study._sha256_file(run_dir / "model.txt"),
             "input is not the frozen bisect-3 model")
    stderr = study._sha256_file(run_dir / "stderr.txt")
    _require(stderr == provenance["stderr_sha256"], "stderr changed")

    proof1, proof1_sha = _pinned_proof("bisect1_proof.json")
    proof2, proof2_sha = _pinned_proof("bisect2_proof.json")
    baseline_data = study.load_h8_direct()
    baseline = study.summarize_h8_direct(baseline_data)
    baseline_rows = [dict(row, travel_m=row["fraction"] * study.TRAVEL_M)
                     for row in baseline_data["per_step"]]
    case2, summary2 = _case(
        "bisect-2", Path(bisect2_stdout), proof2["provenance"]["stdout_sha256"])
    _require(summary2["dominant_drop"]
             == proof2["localization_only"]["dominant_drop"],
             "bisect-2 drop does not reproduce its proof")
    case3, summary3 = _case(
        "bisect-3", run_dir / "stdout.txt", provenance["stdout_sha256"])
    rows2, rows3 = case2["history"], case3["history"]

    against_baseline = study.compare_to_baseline(
        baseline, baseline_rows, summary3, rows3)
    pair = study.compare_successive(summary2, rows2, summary3, rows3)
    first = proof2["global_first_pair_failure"]["first_pair"]
    second = proof2["pair_bisect1_to_bisect2"]
    drops = {
        "baseline": baseline["dominant_drop"],
        "bisect-1": proof1["energy_and_drop_checks"]["bisect_dominant_drop"],
        "bisect-2": summary2["dominant_drop"],
        "bisect-3": summary3["dominant_drop"],
    }
    localization = bool(
        all(d["present"] and not d["ambiguous"] and d["inside_window"]
            for d in drops.values())
        and drops["bisect-3"]["grid_resolution"]
        <= study.TARGET_GRID_RESOLUTION + 1e-12)
    prefix_pass = bool(
        against_baseline["baseline_prefix_up_to_0_90"]["pass"]
        and proof1["prefix_up_to_0_90"]["comparison_pass"]
        and proof2["prefix_up_to_0_90"]["vs_reference_pass"])
    stability = bool(prefix_pass and first["stability_pass"]
                     and second["stability_pass"] and pair["stability_pass"])
    convergence = bool(prefix_pass and first["convergence_pass"]
                       and second["convergence_pass"]
                       and pair["convergence_pass"])
    final = rows3[-1]
    return {
        "schema": SCHEMA,
        "scope": "rerun of the bisect-3 input with a solver newer than the "
                 "frozen one, called directly; not the frozen-plan launch. "
                 "The refusal in bisect3_refusal.json stands. No spatial, "
                 "validation or general convergence claim.",
        "provenance": {
            "solver_commit": PUBLIC_COMMIT,
            "solver_tree_clean": provenance["tree_clean"] == "true",
            "at2_spectral_sha256": provenance["at2_spectral_sha256"],
            "binary_sha256": provenance["binary_sha256"],
            "frozen_binary_sha256": study.H8_SOLVER_SHA256,
            "command": "plane --direct /dev/stdin < model.txt",
            "input_sha256": provenance["input_sha256"],
            "stdout_sha256": provenance["stdout_sha256"],
            "stderr_sha256": provenance["stderr_sha256"],
            "returncode": 0,
            "started_utc": provenance["started_utc"],
            "bisect2_stdout_sha256": proof2["provenance"]["stdout_sha256"],
            "bisect1_proof_sha256": proof1_sha,
            "bisect2_proof_sha256": proof2_sha,
            "refusal_record_sha256": study._sha256_file(
                HERE / "bisect3_refusal.json"),
        },
        "frozen_protocol_unchanged": proof2["frozen_protocol_unchanged"],
        "solve": {
            "steps": summary3["n_steps"],
            "residuals": summary3["residuals"],
            "irreversibility": summary3["irreversibility"],
            "total_alternations": sum(r["alternations"] for r in rows3),
            "final": {
                "force_N": final["force_N"], "cmod_m": final["cmod_m"],
                "elastic_J": final["elastic_J"],
                "fracture_J": final["fracture_J"],
                "work_trapezoid_J": final["work_trapezoid_J"],
                "work_gap_J": final["work_gap_J"],
                "max_damage": summary3["final_max_damage"]},
        },
        "history_fractions_force_N": [
            [f, row["force_N"]] for f, row in
            zip(summary3["fractions"], rows3)],
        "prefix_up_to_0_90": {
            "vs_baseline": against_baseline["baseline_prefix_up_to_0_90"],
            "vs_bisect2_old_solver": _row_differences(rows2, rows3, 0.9),
        },
        "common_fractions_vs_bisect2": _row_differences(rows2, rows3, 1.0),
        "localization": {
            "dominant_drop": summary3["dominant_drop"],
            "all_levels_inside_window_and_target_reached": localization,
        },
        "acceptance": summary3["acceptance"],
        "pair_bisect2_to_bisect3": _compact_pair(pair),
        "recorded_earlier_pairs": {
            "baseline->bisect-1": {
                "source": "bisect2_proof.json",
                "stability_pass": first["stability_pass"],
                "convergence_pass": first["convergence_pass"]},
            "bisect-1->bisect-2": {
                "source": "bisect2_proof.json",
                "stability_pass": second["stability_pass"],
                "convergence_pass": second["convergence_pass"]},
        },
        "frozen_verdict": {
            "levels_from_two_solver_versions": True,
            "prefix_agreement_up_to_0_90_pass": prefix_pass,
            "localization_pass": localization,
            "stability_pass": stability,
            "convergence_pass": convergence,
            "global_pass": bool(
                prefix_pass and localization and stability and convergence),
            "thresholds_or_protocol_changed": False,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--bisect2-stdout", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    record = build(args.run_dir, args.bisect2_stdout)
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
