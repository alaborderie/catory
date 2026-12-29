#!/usr/bin/env python3
"""Read-only witness/threshold diagnostic for archived phase-5 parallel PCG.

This tool is deliberately outside the solver: it never launches a binary, takes
no heavy lock, builds nothing and only reads the archived JSON reports plus a
small fixed-input numerical model of the Blood arithmetic.  Standard library
only.

It recomputes, from archived raw stdout when available, all five witnesses,
their denominators and absolute/relative gaps, the reaction/energy/work/balance
and true-residual thresholds, and locates the earliest divergence observable in
the archived pass traces.  A small fixed-input experiment reproduces the exact
sequential and fixed-4096-block reduction orders used by the Blood sources and
checks that the row-partitioned stencil kernels preserve per-dof arithmetic
order.  The experiment is a source-level binary64 model, not a solver replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_REPORTS = (
    RESULTS / "ny512-parallel-traced.json",
    RESULTS / "ny256-parallel-traced.json",
    RESULTS / "ny128-parallel-traced.json",
    RESULTS / "ny128-regression-512-cap.json",
)

# Physics constants copied from reference/pcg/main.blood and bench_parallel.py.
LENGTH = 2.0
HEIGHT = 1.0
THICKNESS = 0.01
YOUNG = 210e9
POISSON = 0.3
SIGMA_MAX = 100e6
CURVATURE_K = SIGMA_MAX / (YOUNG * HEIGHT / 2.0)
TRACTION = THICKNESS * SIGMA_MAX * HEIGHT / 4.0
MOMENT = THICKNESS * YOUNG * CURVATURE_K * HEIGHT ** 3 / 12.0
EXACT_ENERGY = MOMENT * CURVATURE_K * LENGTH / 2.0

# Solver/reduction constants copied from parallel_tail.blood.
REDUCTION_BLOCK = 4096
WITNESS_MIN_DENOMINATOR = 1e-30
WITNESS_ANALYTIC_TOLERANCE = 5e-3
WITNESS_ANALYTIC_REQUIRED_MIN_NY = 512
DEFAULT_THRESHOLDS = {
    "tol_witness": 1e-10,
    "tol_reaction": 1e-10,
    "tol_energy": 1e-10,
    "tol_work": 1e-10,
    "tol_balance": 1e-10,
    "tol_true_residual_gap": 1e-12,
}

WITNESS_NAMES = ("left_mid", "right_mid", "left_bottom", "right_top", "center")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _strict_float(text: str, field: str) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"malformed float for {field}: {text!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"non-finite value for {field}: {text!r}")
    return value


def _strict_int(text: str, field: str) -> int:
    try:
        return int(text)
    except ValueError as error:
        raise ValueError(f"malformed integer for {field}: {text!r}") from error


def parse_raw_stdout(text: str) -> dict:
    """Parse the compact 10-line solver stdout, rejecting truncation/garbage."""
    if not isinstance(text, str):
        raise ValueError("raw stdout is not text")
    lines = text.splitlines()
    if len(lines) != 10:
        raise ValueError(f"expected 10 stdout lines, got {len(lines)}")

    header = lines[0].split()
    if (
        len(header) != 14
        or header[0] != "#"
        or header[1] not in ("p5parallel", "p5scale", "p5profile")
        or header[2] != "mode"
        or header[4] != "ny"
        or header[6] != "nodes"
        or header[8] != "elements"
        or header[10] != "dofs"
        or header[12] != "free"
    ):
        raise ValueError("malformed header line")
    mode = header[3]
    if mode not in ("witness", "stencil"):
        raise ValueError(f"unexpected mode {mode!r}")
    ny = _strict_int(header[5], "ny")
    nodes = _strict_int(header[7], "nodes")
    elements = _strict_int(header[9], "elements")
    dofs = _strict_int(header[11], "dofs")
    free_dofs = _strict_int(header[13], "free")
    nx = 2 * ny
    if nodes != (nx + 1) * (ny + 1) or elements != 2 * nx * ny:
        raise ValueError("header geometry inconsistent")
    if dofs != 2 * nodes or free_dofs != dofs - 3:
        raise ValueError("header dof counts inconsistent")

    residual = lines[1].split()
    if (
        len(residual) != 7
        or residual[0] != "residual"
        or residual[1] != "iterations"
        or residual[3] != "reported_relative_residual"
        or residual[5] != "true_relative_residual"
    ):
        raise ValueError("malformed residual line")
    iterations = _strict_int(residual[2], "iterations")
    reported = _strict_float(residual[4], "reported_relative_residual")
    true_relative = _strict_float(residual[6], "true_relative_residual")

    energy_fields = lines[2].split()
    if (
        len(energy_fields) != 7
        or energy_fields[0] != "energy"
        or energy_fields[1] != "external_work_J"
        or energy_fields[3] != "strain_energy_J"
        or energy_fields[5] != "strain_energy_over_exact"
    ):
        raise ValueError("malformed energy line")
    energy = {
        "external_work_J": _strict_float(energy_fields[2], "external_work_J"),
        "strain_energy_J": _strict_float(energy_fields[4], "strain_energy_J"),
        "strain_energy_over_exact": _strict_float(
            energy_fields[6], "strain_energy_over_exact"
        ),
    }

    reaction_fields = lines[3].split()
    if (
        len(reaction_fields) != 7
        or reaction_fields[0] != "reaction"
        or reaction_fields[1] != "rx_middle_N"
        or reaction_fields[3] != "ry_middle_N"
        or reaction_fields[5] != "rx_top_N"
    ):
        raise ValueError("malformed reaction line")
    reaction = {
        "rx_middle_N": _strict_float(reaction_fields[2], "rx_middle_N"),
        "ry_middle_N": _strict_float(reaction_fields[4], "ry_middle_N"),
        "rx_top_N": _strict_float(reaction_fields[6], "rx_top_N"),
    }

    balance_fields = lines[4].split()
    if (
        len(balance_fields) != 7
        or balance_fields[0] != "balance"
        or balance_fields[1] != "total_fx_N"
        or balance_fields[3] != "total_fy_N"
        or balance_fields[5] != "total_mz_Nm"
    ):
        raise ValueError("malformed balance line")
    balance = {
        "total_fx_N": _strict_float(balance_fields[2], "total_fx_N"),
        "total_fy_N": _strict_float(balance_fields[4], "total_fy_N"),
        "total_mz_Nm": _strict_float(balance_fields[6], "total_mz_Nm"),
    }

    stride = nx + 1
    expected_nodes = {
        "left_mid": (ny // 2) * stride,
        "right_mid": (ny // 2) * stride + nx,
        "left_bottom": 0,
        "right_top": ny * stride + nx,
        "center": (ny // 2) * stride + nx // 2,
    }
    witnesses = {}
    for line in lines[5:]:
        parts = line.split()
        if (
            len(parts) != 12
            or parts[0] != "witness"
            or parts[2] != "node"
            or parts[4] != "x_m"
            or parts[6] != "y_m"
            or parts[8] != "ux_m"
            or parts[10] != "uy_m"
        ):
            raise ValueError("malformed witness line")
        name = parts[1]
        if name not in expected_nodes or name in witnesses:
            raise ValueError(f"unexpected/duplicate witness {name!r}")
        node = _strict_int(parts[3], "witness node")
        if node != expected_nodes[name]:
            raise ValueError(f"witness node mismatch for {name}")
        item = {
            "node": node,
            "x_m": _strict_float(parts[5], "witness x_m"),
            "y_m": _strict_float(parts[7], "witness y_m"),
            "ux_m": _strict_float(parts[9], "witness ux_m"),
            "uy_m": _strict_float(parts[11], "witness uy_m"),
        }
        i = node % stride
        j = node // stride
        if (
            abs(item["x_m"] - LENGTH * i / nx) > 1e-12
            or abs(item["y_m"] - HEIGHT * (j / ny - 0.5)) > 1e-12
        ):
            raise ValueError(f"witness coordinate mismatch for {name}")
        witnesses[name] = item
    if set(witnesses) != set(expected_nodes):
        raise ValueError("missing witness")

    return {
        "tool": header[1],
        "mode": mode,
        "counts": {
            "ny": ny,
            "nx": nx,
            "nodes": nodes,
            "elements": elements,
            "dofs": dofs,
            "free_dofs": free_dofs,
        },
        "iterations": iterations,
        "reported_relative_residual": reported,
        "true_relative_residual": true_relative,
        "energy": energy,
        "reaction": reaction,
        "balance": balance,
        "witnesses": witnesses,
    }


def extract_raw_quantities(parsed: dict) -> dict:
    """Rewrite parsed stdout in the archive's raw_quantities schema."""
    return {
        "witnesses": {
            name: {
                "node": parsed["witnesses"][name]["node"],
                "x_m": parsed["witnesses"][name]["x_m"],
                "y_m": parsed["witnesses"][name]["y_m"],
                "ux_m": parsed["witnesses"][name]["ux_m"],
                "uy_m": parsed["witnesses"][name]["uy_m"],
            }
            for name in WITNESS_NAMES
        },
        "energy": dict(parsed["energy"]),
        "reaction": dict(parsed["reaction"]),
        "balance": dict(parsed["balance"]),
        "residuals": {
            "iterations": parsed["iterations"],
            "reported_relative_residual": parsed["reported_relative_residual"],
            "true_relative_residual": parsed["true_relative_residual"],
        },
    }


def exact_witness_displacement(row: int, col: int, nx: int, ny: int) -> tuple:
    x = LENGTH * col / nx
    y = HEIGHT * (row / ny - 0.5)
    ux = CURVATURE_K * x * y
    uy = -CURVATURE_K * (x * x + POISSON * y * y) / 2.0
    return x, y, ux, uy


def recompute_witness_analytic(parsed: dict, counts: dict, *,
                               tolerance: float = WITNESS_ANALYTIC_TOLERANCE) -> dict:
    ny = counts["ny"]
    nx = counts["nx"]
    rows_cols = {
        "left_mid": (ny // 2, 0),
        "right_mid": (ny // 2, nx),
        "left_bottom": (0, 0),
        "right_top": (ny, nx),
        "center": (ny // 2, nx // 2),
    }
    worst = 0.0
    points = {}
    finite = True
    for name, (row, col) in rows_cols.items():
        _x, _y, ux, uy = exact_witness_displacement(row, col, nx, ny)
        item = parsed["witnesses"].get(name)
        if not isinstance(item, dict):
            finite = False
            points[name] = {
                "analytic_ux_m": ux,
                "analytic_uy_m": uy,
                "gap_ux": None,
                "gap_uy": None,
                "relative_gap": None,
            }
            continue
        got_ux = item.get("ux_m")
        got_uy = item.get("uy_m")
        if not (_finite_number(got_ux) and _finite_number(got_uy)):
            finite = False
            points[name] = {
                "analytic_ux_m": ux,
                "analytic_uy_m": uy,
                "gap_ux": None,
                "gap_uy": None,
                "relative_gap": None,
            }
            continue
        scale = max(abs(ux), abs(uy), 1e-12)
        gap_x = abs(got_ux - ux) / scale
        gap_y = abs(got_uy - uy) / scale
        gap = max(gap_x, gap_y)
        worst = max(worst, gap)
        points[name] = {
            "analytic_ux_m": ux,
            "analytic_uy_m": uy,
            "gap_ux": gap_x,
            "gap_uy": gap_y,
            "relative_gap": gap,
        }
    required = counts["ny"] >= WITNESS_ANALYTIC_REQUIRED_MIN_NY
    return {
        "max_relative_gap": worst if finite and math.isfinite(worst) else None,
        "finite": finite and math.isfinite(worst),
        "required_for_acceptance": required,
        "tolerance": tolerance,
        "within_tolerance": (
            finite and math.isfinite(worst) and worst <= tolerance
        ),
        "points": points,
    }


def compare_parsed_to_reference(sample: dict, reference: dict, case: dict) -> dict:
    """Recompute all comparison thresholds exactly as bench_parallel.py does."""
    thresholds = {
        key: case.get(key, default)
        for key, default in DEFAULT_THRESHOLDS.items()
    }
    witness_gaps = {}
    witness_details = {}
    worst = 0.0
    all_finite = True
    for name in WITNESS_NAMES:
        a = sample["witnesses"][name]
        b = reference["witnesses"][name]
        values = (
            a["x_m"], a["y_m"], a["ux_m"], a["uy_m"],
            b["x_m"], b["y_m"], b["ux_m"], b["uy_m"],
        )
        finite = all(_finite_number(value) for value in values)
        all_finite = all_finite and finite
        if not finite:
            witness_gaps[name] = math.inf
            worst = math.inf
            witness_details[name] = {
                "finite": False,
                "reference": b,
                "sample": a,
                "delta_ux": None,
                "delta_uy": None,
                "abs_delta_max": None,
                "denominator_reference": None,
                "denominator_sample": None,
                "relative_gap": math.inf,
                "relative_gap_sample_denominator": math.inf,
                "threshold": thresholds["tol_witness"],
                "threshold_ratio": math.inf,
                "within_threshold": False,
            }
            continue
        delta_ux = a["ux_m"] - b["ux_m"]
        delta_uy = a["uy_m"] - b["uy_m"]
        abs_delta_max = max(abs(delta_ux), abs(delta_uy))
        denominator_reference = max(
            abs(b["ux_m"]), abs(b["uy_m"]), WITNESS_MIN_DENOMINATOR
        )
        denominator_sample = max(
            abs(a["ux_m"]), abs(a["uy_m"]), WITNESS_MIN_DENOMINATOR
        )
        gap = abs_delta_max / denominator_reference
        if not math.isfinite(gap):
            gap = math.inf
        gap_sample_denominator = abs_delta_max / denominator_sample
        if not math.isfinite(gap_sample_denominator):
            gap_sample_denominator = math.inf
        witness_gaps[name] = gap
        worst = max(worst, gap)
        witness_details[name] = {
            "finite": True,
            "node": b.get("node"),
            "reference": {
                "ux_m": b["ux_m"],
                "uy_m": b["uy_m"],
            },
            "sample": {
                "ux_m": a["ux_m"],
                "uy_m": a["uy_m"],
            },
            "delta_ux": delta_ux,
            "delta_uy": delta_uy,
            "abs_delta_ux": abs(delta_ux),
            "abs_delta_uy": abs(delta_uy),
            "abs_delta_max": abs_delta_max,
            "denominator_reference": denominator_reference,
            "denominator_sample": denominator_sample,
            "relative_gap": gap,
            "relative_gap_sample_denominator": gap_sample_denominator,
            "threshold": thresholds["tol_witness"],
            "threshold_ratio": (
                gap / thresholds["tol_witness"]
                if thresholds["tol_witness"] > 0.0 else math.inf
            ),
            "within_threshold": gap <= thresholds["tol_witness"],
        }

    reaction_gaps = {}
    for key in ("rx_middle_N", "ry_middle_N", "rx_top_N"):
        sample_value = sample["reaction"][key]
        reference_value = reference["reaction"][key]
        finite = _finite_number(sample_value) and _finite_number(reference_value)
        all_finite = all_finite and finite
        reaction_gaps[key] = (
            abs(sample_value - reference_value) if finite else math.inf
        )
    reaction_scaled = max(reaction_gaps.values()) / TRACTION
    if not math.isfinite(reaction_scaled):
        reaction_scaled = math.inf

    sample_energy = sample["energy"]["strain_energy_J"]
    reference_energy = reference["energy"]["strain_energy_J"]
    sample_work = sample["energy"]["external_work_J"]
    reference_work = reference["energy"]["external_work_J"]
    residual_sample = sample["true_relative_residual"]
    residual_reference = reference["true_relative_residual"]
    reported_sample = sample["reported_relative_residual"]
    reported_reference = reference["reported_relative_residual"]
    ratio_sample = sample["energy"]["strain_energy_over_exact"]
    ratio_reference = reference["energy"]["strain_energy_over_exact"]
    for value in (
        sample_energy, reference_energy, sample_work, reference_work,
        residual_sample, residual_reference,
        reported_sample, reported_reference,
        ratio_sample, ratio_reference,
    ):
        all_finite = all_finite and _finite_number(value)
    if all_finite:
        energy_gap = abs(sample_energy - reference_energy) / max(
            abs(reference_energy), 1e-300
        )
        work_gap = abs(sample_work - reference_work) / max(
            abs(reference_work), 1e-300
        )
    else:
        energy_gap = math.inf
        work_gap = math.inf
    if not math.isfinite(energy_gap):
        energy_gap = math.inf
    if not math.isfinite(work_gap):
        work_gap = math.inf

    balance_gaps = {}
    for key, scale in (
        ("total_fx_N", TRACTION),
        ("total_fy_N", TRACTION),
        ("total_mz_Nm", MOMENT),
    ):
        sample_value = sample["balance"][key]
        reference_value = reference["balance"][key]
        finite = _finite_number(sample_value) and _finite_number(reference_value)
        all_finite = all_finite and finite
        balance_gaps[key] = (
            abs(sample_value - reference_value) if finite else math.inf
        )
    balance_scaled = max(
        balance_gaps["total_fx_N"] / TRACTION,
        balance_gaps["total_fy_N"] / TRACTION,
        balance_gaps["total_mz_Nm"] / MOMENT,
    )
    if not math.isfinite(balance_scaled):
        balance_scaled = math.inf

    if all_finite:
        residual_gap = abs(residual_sample - residual_reference)
    else:
        residual_gap = math.inf
    if not math.isfinite(residual_gap):
        residual_gap = math.inf
    all_finite = all_finite and all(
        _finite_number(value)
        for value in (worst, energy_gap, work_gap, balance_scaled, residual_gap)
    )

    checks = {
        "all_values_finite": all_finite,
        "witness_gap_tight": worst <= thresholds["tol_witness"],
        "reaction_gap_tight": reaction_scaled <= thresholds["tol_reaction"],
        "energy_gap_tight": energy_gap <= thresholds["tol_energy"],
        "work_gap_tight": work_gap <= thresholds["tol_work"],
        "balance_gap_tight": balance_scaled <= thresholds["tol_balance"],
        "true_residual_gap_tight": residual_gap
        <= thresholds["tol_true_residual_gap"],
    }
    return {
        "thresholds": thresholds,
        "iterations_sample": sample["iterations"],
        "iterations_reference": reference["iterations"],
        "iterations_equal": sample["iterations"] == reference["iterations"],
        "iterations_diagnostic_only": True,
        "witness_worst_relative_gap": worst,
        "witness_gaps": witness_gaps,
        "witness_details": witness_details,
        "reaction_max_over_traction": reaction_scaled,
        "reaction_gaps_N": reaction_gaps,
        "strain_energy_relative_gap": energy_gap,
        "external_work_relative_gap": work_gap,
        "balance_max_scaled": balance_scaled,
        "balance_gaps": balance_gaps,
        "true_residual_abs_gap": residual_gap,
        "checks": checks,
        "failures": [key for key, ok in checks.items() if not ok],
        "passed": all(checks.values()),
    }


def first_pass_divergence(reference_passes: list, config_passes: list) -> dict | None:
    """Earliest archived pass whose fields differ from the reference."""
    fields = (
        "pass_iterations",
        "total_iterations",
        "reported_relative_residual",
        "true_relative_residual",
        "best_true_relative_residual",
        "status",
    )
    for index in range(min(len(reference_passes), len(config_passes))):
        ref = reference_passes[index]
        cfg = config_passes[index]
        differing = {}
        for field in fields:
            if ref.get(field) != cfg.get(field):
                differing[field] = {
                    "reference": ref.get(field),
                    "config": cfg.get(field),
                    "delta": (
                        cfg.get(field) - ref.get(field)
                        if isinstance(ref.get(field), (int, float))
                        and isinstance(cfg.get(field), (int, float))
                        else None
                    ),
                }
        if differing:
            return {
                "pass_index": ref.get("index", index + 1),
                "fields": differing,
                "reference_pass": ref,
                "config_pass": cfg,
            }
    if len(reference_passes) != len(config_passes):
        return {
            "pass_index": min(len(reference_passes), len(config_passes)) + 1,
            "fields": {
                "pass_count": {
                    "reference": len(reference_passes),
                    "config": len(config_passes),
                    "delta": None,
                }
            },
            "reference_pass": None,
            "config_pass": None,
        }
    return None


def _stored_comparison(report: dict, config_name: str) -> dict | None:
    config = report.get("configs", {}).get(config_name, {})
    samples = config.get("samples_detail")
    comparisons = []
    if isinstance(samples, list):
        for sample in samples:
            comparison = sample.get("comparison_to_reference")
            if isinstance(comparison, dict):
                comparisons.append(comparison)
    if not comparisons:
        return None
    witness_gaps = {}
    for name in WITNESS_NAMES:
        values = [
            comp.get("witness_gaps", {}).get(name)
            for comp in comparisons
            if _finite_number(comp.get("witness_gaps", {}).get(name))
        ]
        if values:
            witness_gaps[name] = max(values)
    worst = max(
        (comp.get("witness_worst_relative_gap") for comp in comparisons
         if _finite_number(comp.get("witness_worst_relative_gap"))),
        default=None,
    )
    checks = {}
    failures = []
    for comp in comparisons:
        for key, ok in comp.get("checks", {}).items():
            checks[key] = checks.get(key, True) and bool(ok)
        for failure in comp.get("failures", []):
            if failure not in failures:
                failures.append(failure)
    return {
        "samples": len(comparisons),
        "witness_gaps": witness_gaps,
        "witness_worst_relative_gap": worst,
        "checks": checks,
        "failures": failures,
        "passed": all(checks.values()) if checks else None,
        "comparison": comparisons[-1],
    }


def _parse_optional_raw(entry: dict) -> tuple[dict | None, dict]:
    info = {
        "raw_stdout_present": isinstance(entry.get("raw_stdout"), str),
        "raw_stdout_truncated": bool(entry.get("raw_stdout_truncated", False)),
        "raw_stdout_sha256_matches": None,
        "raw_quantities_match": None,
    }
    raw = entry.get("raw_stdout")
    if not isinstance(raw, str):
        return None, info
    if info["raw_stdout_truncated"]:
        return None, info
    digest = sha256_bytes(raw.encode("utf-8"))
    stored_shas = entry.get("stdout_sha256_set")
    if isinstance(stored_shas, list) and stored_shas:
        info["raw_stdout_sha256_matches"] = digest in stored_shas
    parsed = parse_raw_stdout(raw)
    extracted = extract_raw_quantities(parsed)
    archived = entry.get("raw_quantities")
    if isinstance(archived, dict):
        info["raw_quantities_match"] = archived == extracted
    return parsed, info


def _worst_gaps_summary(comparison: dict) -> dict:
    return {
        "witness_relative": comparison["witness_worst_relative_gap"],
        "reaction_over_traction": comparison["reaction_max_over_traction"],
        "strain_energy_relative": comparison["strain_energy_relative_gap"],
        "external_work_relative": comparison["external_work_relative_gap"],
        "balance_scaled": comparison["balance_max_scaled"],
        "true_residual_abs": comparison["true_residual_abs_gap"],
    }


def _stored_matches_computed(stored: dict | None, computed: dict) -> dict | None:
    if not isinstance(stored, dict):
        return None
    fields = {}
    all_match = True
    for key, computed_value in computed.items():
        if key not in stored:
            continue
        stored_value = stored[key]
        finite = _finite_number(stored_value) and _finite_number(computed_value)
        exact = finite and stored_value == computed_value
        delta = (
            computed_value - stored_value if finite else None
        )
        relative = (
            abs(delta) / max(abs(stored_value), abs(computed_value), 1e-300)
            if finite else None
        )
        all_match = all_match and exact
        fields[key] = {
            "stored": stored_value,
            "computed": computed_value,
            "exact_equal": exact,
            "delta": delta,
            "relative_delta": relative,
        }
    return {"exact_equal_all": all_match, "fields": fields}


def display_path(path) -> str:
    """Return a path relative to the diagnostic directory, never absolute."""
    return os.path.relpath(Path(path).resolve(), HERE)


def analyze_report(path) -> dict:
    path = Path(path)
    raw_bytes = path.read_bytes()
    report = json.loads(raw_bytes)
    case = report.get("case", {})
    reference_entry = report.get("reference", {})
    reference_parsed, reference_raw_info = _parse_optional_raw(reference_entry)
    reference_passes = reference_entry.get("passes_last") or []

    reference_analysis = {
        "raw_available": reference_parsed is not None,
        **reference_raw_info,
        "iterations": reference_entry.get("iterations"),
        "reported_relative_residual": reference_entry.get(
            "reported_relative_residual"
        ),
        "true_relative_residual": reference_entry.get("true_relative_residual"),
        "passes": reference_passes,
    }
    if reference_parsed is not None:
        reference_analysis["analytic"] = recompute_witness_analytic(
            reference_parsed, reference_parsed["counts"]
        )
        if _finite_number(
            reference_entry.get("witness_analytic_max_relative_gap")
        ):
            reference_analysis["analytic"]["stored_max_relative_gap"] = (
                reference_entry["witness_analytic_max_relative_gap"]
            )
            reference_analysis["analytic"]["stored_matches"] = (
                reference_entry["witness_analytic_max_relative_gap"]
                == reference_analysis["analytic"]["max_relative_gap"]
            )

    configs_analysis = {}
    for name, entry in report.get("configs", {}).items():
        parsed, raw_info = _parse_optional_raw(entry)
        comparison = None
        stored_compare = _stored_comparison(report, name)
        passes = entry.get("passes_last") or []
        config_result = {
            "raw_available": parsed is not None,
            **raw_info,
            "iterations": entry.get("iterations"),
            "reported_relative_residual": entry.get(
                "reported_relative_residual"
            ),
            "true_relative_residual": entry.get("true_relative_residual"),
            "passes": passes,
            "pass_divergence": first_pass_divergence(reference_passes, passes),
            "iterations_delta": (
                entry.get("iterations") - reference_entry.get("iterations")
                if isinstance(entry.get("iterations"), int)
                and isinstance(reference_entry.get("iterations"), int)
                else None
            ),
            "stored_worst_gaps_vs_reference": entry.get(
                "worst_gaps_vs_reference"
            ),
        }
        if parsed is not None and reference_parsed is not None:
            comparison = compare_parsed_to_reference(
                parsed, reference_parsed, case
            )
            config_result["recomputed_from_raw"] = True
            config_result["comparison"] = comparison
            config_result["stored_matches_recomputed"] = _stored_matches_computed(
                entry.get("worst_gaps_vs_reference"),
                _worst_gaps_summary(comparison),
            )
            config_result["raw_quantities_equal_reference"] = (
                extract_raw_quantities(parsed)
                == extract_raw_quantities(reference_parsed)
            )
            config_result["raw_stdout_equal_reference"] = (
                entry.get("raw_stdout") == reference_entry.get("raw_stdout")
            )
            config_result["analytic"] = recompute_witness_analytic(
                parsed, parsed["counts"]
            )
            if _finite_number(
                entry.get("witness_analytic_max_relative_gap")
            ):
                config_result["analytic"]["stored_max_relative_gap"] = (
                    entry["witness_analytic_max_relative_gap"]
                )
                config_result["analytic"]["stored_matches"] = (
                    entry["witness_analytic_max_relative_gap"]
                    == config_result["analytic"]["max_relative_gap"]
                )
        else:
            config_result["recomputed_from_raw"] = False
            config_result["comparison"] = None
        config_result["stored_comparison"] = stored_compare
        configs_analysis[name] = config_result

    return {
        "path": display_path(path),
        "sha256": sha256_bytes(raw_bytes),
        "schema": report.get("schema"),
        "kind": report.get("kind"),
        "status": report.get("status"),
        "passed": report.get("passed"),
        "case": case,
        "reference": reference_analysis,
        "configs": configs_analysis,
        "failures": report.get("failures"),
    }


# ---------------------------------------------------------------------------
# Faithful source-level arithmetic model for the mini discriminant cases.
# ---------------------------------------------------------------------------


def dot_sequential(a: list, b: list) -> float:
    total = 0.0
    for x, y in zip(a, b):
        total = total + x * y
    return total


def weighted_sequential(a: list, inverse: list) -> float:
    total = 0.0
    for i in range(len(a)):
        z = inverse[i] * a[i]
        total = total + a[i] * z
    return total


def norm_sequential(values: list) -> float:
    top = 0.0
    for value in values:
        if not math.isfinite(value):
            return math.inf
        top = max(top, abs(value))
    if not (top > 0.0):
        return top
    total = 0.0
    for value in values:
        s = value / top
        total = total + s * s
    return top * math.sqrt(total)


def reduce_block(op: str, a: list, b: list, c: list, block: int, n: int,
                 *, top: float = 0.0) -> float:
    first = block * REDUCTION_BLOCK
    end = min(first + REDUCTION_BLOCK, n)
    total = 0.0
    if op == "dot":
        for i in range(first, end):
            total = total + a[i] * b[i]
    elif op == "weighted":
        for i in range(first, end):
            z = b[i] * a[i]
            total = total + a[i] * z
    elif op == "squares":
        for i in range(first, end):
            s = a[i] / top
            total = total + s * s
    elif op == "largest":
        for i in range(first, end):
            size = abs(a[i]) if math.isfinite(a[i]) else math.inf
            total = max(total, size)
    elif op == "nonfinite3":
        for i in range(first, end):
            if (
                not math.isfinite(a[i])
                or not math.isfinite(b[i])
                or not math.isfinite(c[i])
            ):
                total = 1.0
    else:
        raise ValueError(f"unknown reduction op {op!r}")
    return total


def reduce_planned(op: str, a: list, b: list, c: list, tasks: int = 1,
                   *, top: float = 0.0) -> float:
    n = len(a)
    blocks = (n + REDUCTION_BLOCK - 1) // REDUCTION_BLOCK
    workspace = [0.0] * blocks
    if tasks <= 1 or blocks == 0:
        chunk = blocks
    else:
        chunk = (blocks + tasks - 1) // tasks
    # Mimic par_for_chunks_mut writing disjoint block slots, then combine in
    # block order regardless of task count.
    first_block = 0
    while first_block < blocks:
        end_block = min(first_block + chunk, blocks) if chunk else blocks
        for block in range(first_block, end_block):
            workspace[block] = reduce_block(
                op, a, b, c, block, n, top=top
            )
        first_block = end_block
        if chunk == 0:
            break
    total = 0.0
    for value in workspace:
        if op == "largest":
            total = max(total, value)
        else:
            total = total + value
    return total


def norm_planned(values: list, tasks: int = 1) -> float:
    top = reduce_planned("largest", values, values, values, tasks)
    if not (top > 0.0 and math.isfinite(top)):
        return top
    total = reduce_planned("squares", values, values, values, tasks, top=top)
    return top * math.sqrt(total)


def all_finite_planned(x: list, r: list, p: list, tasks: int = 1) -> bool:
    return reduce_planned("nonfinite3", x, r, p, tasks) == 0.0


def _decimal_from_fraction(value: Fraction, precision: int = 100) -> Decimal:
    with localcontext() as context:
        context.prec = precision
        return Decimal(value.numerator) / Decimal(value.denominator)


def exact_dot_fraction(a: list, b: list) -> Fraction:
    total = Fraction(0)
    for x, y in zip(a, b):
        total += Fraction.from_float(x) * Fraction.from_float(y)
    return total


def exact_weighted_fraction(a: list, inverse: list) -> Fraction:
    total = Fraction(0)
    for i in range(len(a)):
        av = Fraction.from_float(a[i])
        total += Fraction.from_float(inverse[i]) * av * av
    return total


def exact_norm_decimal(values: list, precision: int = 100) -> Decimal:
    top = 0.0
    for value in values:
        if not math.isfinite(value):
            return Decimal("Infinity")
        top = max(top, abs(value))
    if not (top > 0.0):
        return Decimal.from_float(top)
    top_fraction = Fraction.from_float(top)
    total = Fraction(0)
    for value in values:
        scaled = Fraction.from_float(value) / top_fraction
        total += scaled * scaled
    with localcontext() as context:
        context.prec = precision
        exact_sum = _decimal_from_fraction(total, precision)
        return Decimal.from_float(top) * exact_sum.sqrt()


def _relative_error_decimal(value: float, exact: Decimal,
                            precision: int = 100) -> float:
    with localcontext() as context:
        context.prec = precision
        candidate = Decimal.from_float(value)
        if exact == 0:
            return float(abs(candidate))
        return float(abs(candidate - exact) / abs(exact))


def _fixed_dot_inputs():
    n = 2 * REDUCTION_BLOCK
    a = [0.0] * n
    b = [1.0] * n
    for i in range(REDUCTION_BLOCK):
        a[i] = float(2 ** 41)
    for i in range(REDUCTION_BLOCK, n):
        a[i] = float(2 ** -10)
    return a, b


def _fixed_weighted_inputs():
    n = 2 * REDUCTION_BLOCK
    a = [0.0] * n
    inverse = [1.0] * n
    for i in range(REDUCTION_BLOCK):
        a[i] = float(2 ** 20)
        inverse[i] = 2.0
    for i in range(REDUCTION_BLOCK, n):
        a[i] = float(2 ** -5)
        inverse[i] = 1.0
    return a, inverse


def _fixed_norm_inputs():
    n = 2 * REDUCTION_BLOCK
    values = [0.0] * n
    for i in range(REDUCTION_BLOCK):
        values[i] = 1.0
    for i in range(REDUCTION_BLOCK, n):
        values[i] = float(2 ** -22)
    return values


def _case_report(sequential: float, planned: float, exact_dec: Decimal,
                 *, exact_fraction: Fraction | None = None) -> dict:
    return {
        "n": 2 * REDUCTION_BLOCK,
        "block_size": REDUCTION_BLOCK,
        "sequential": sequential,
        "fixed_block": planned,
        "differs": sequential != planned,
        "absolute_difference": abs(sequential - planned),
        "exact_decimal": str(exact_dec),
        "sequential_relative_error": _relative_error_decimal(
            sequential, exact_dec
        ),
        "fixed_block_relative_error": _relative_error_decimal(
            planned, exact_dec
        ),
        "exact_fraction_integer": (
            str(exact_fraction.numerator)
            if exact_fraction is not None and exact_fraction.denominator == 1
            else None
        ),
    }


def reduction_experiment() -> dict:
    dot_a, dot_b = _fixed_dot_inputs()
    dot_exact_fraction = exact_dot_fraction(dot_a, dot_b)
    dot_case = _case_report(
        dot_sequential(dot_a, dot_b),
        reduce_planned("dot", dot_a, dot_b, dot_b),
        _decimal_from_fraction(dot_exact_fraction),
        exact_fraction=dot_exact_fraction,
    )
    dot_case["task_invariance"] = {
        str(tasks): reduce_planned("dot", dot_a, dot_b, dot_b, tasks)
        for tasks in (1, 2, 4, 8, 16)
    }
    dot_case["task_independent"] = len(set(dot_case["task_invariance"].values())) == 1

    w_a, w_inverse = _fixed_weighted_inputs()
    w_exact_fraction = exact_weighted_fraction(w_a, w_inverse)
    weighted_case = _case_report(
        weighted_sequential(w_a, w_inverse),
        reduce_planned("weighted", w_a, w_inverse, w_inverse),
        _decimal_from_fraction(w_exact_fraction),
        exact_fraction=w_exact_fraction,
    )
    weighted_case["task_invariance"] = {
        str(tasks): reduce_planned("weighted", w_a, w_inverse, w_inverse, tasks)
        for tasks in (1, 2, 4, 8, 16)
    }
    weighted_case["task_independent"] = (
        len(set(weighted_case["task_invariance"].values())) == 1
    )

    values = _fixed_norm_inputs()
    exact_norm = exact_norm_decimal(values)
    norm_case = _case_report(
        norm_sequential(values),
        norm_planned(values),
        exact_norm,
    )
    norm_case["n"] = len(values)
    norm_case["task_invariance"] = {
        str(tasks): norm_planned(values, tasks) for tasks in (1, 2, 4, 8, 16)
    }
    norm_case["task_independent"] = (
        len(set(norm_case["task_invariance"].values())) == 1
    )

    # Partial final block check (4096 + 7 terms): 2^53 plus 7 x 0.5.
    partial_n = REDUCTION_BLOCK + 7
    partial_a = [float(2 ** 41)] * REDUCTION_BLOCK + [0.5] * 7
    partial_b = [1.0] * partial_n
    partial_seq = dot_sequential(partial_a, partial_b)
    partial_planned = reduce_planned("dot", partial_a, partial_b, partial_b)
    partial_exact = exact_dot_fraction(partial_a, partial_b)
    partial_case = {
        "n": partial_n,
        "blocks": (partial_n + REDUCTION_BLOCK - 1) // REDUCTION_BLOCK,
        "sequential": partial_seq,
        "fixed_block": partial_planned,
        "differs": partial_seq != partial_planned,
        "absolute_difference": abs(partial_seq - partial_planned),
        "exact_decimal": str(_decimal_from_fraction(partial_exact)),
    }

    return {
        "block_size": REDUCTION_BLOCK,
        "dot": dot_case,
        "weighted": weighted_case,
        "norm": norm_case,
        "dot_partial_block": partial_case,
        "all_discriminate": all(
            case["differs"]
            for case in (dot_case, weighted_case, norm_case, partial_case)
        ),
    }


def _unit_triangle(second: bool):
    if not second:
        return [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], 0.5
    return [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], 0.5


def _elasticity():
    d11 = 1.0 / (1.0 - POISSON * POISSON)
    return d11, POISSON * d11, 0.5 / (1.0 + POISSON)


def _local_matrix(second: bool) -> list:
    gx, gy, area = _unit_triangle(second)
    d11, d12, d33 = _elasticity()
    factor = YOUNG * THICKNESS
    out = [0.0] * 36
    for row in range(6):
        for col in range(6):
            i = row // 2
            j = col // 2
            if row % 2 == 0:
                if col % 2 == 0:
                    a = gx[i] * d11 * gx[j]
                else:
                    a = gx[i] * d12 * gy[j]
            else:
                if col % 2 == 0:
                    a = gy[i] * d12 * gx[j]
                else:
                    a = gy[i] * d11 * gy[j]
            if row % 2 == 0:
                if col % 2 == 0:
                    b = gy[i] * d33 * gy[j]
                else:
                    b = gy[i] * d33 * gx[j]
            else:
                if col % 2 == 0:
                    b = gx[i] * d33 * gy[j]
                else:
                    b = gx[i] * d33 * gx[j]
            out[row * 6 + col] = ((a + b) * area) * factor
    return out


def _add_tri_blocks(blocks: list, ke: list, n0: int, n1: int, n2: int) -> None:
    nodes = (n0, n1, n2)
    ref = 4
    for p in range(3):
        if nodes[p] == ref:
            for q in range(3):
                other = nodes[q]
                qx = other % 3
                qy = other // 3
                bi = qx * 3 + qy
                for ar in range(2):
                    for ac in range(2):
                        at = bi * 4 + ar * 2 + ac
                        blocks[at] = (
                            blocks[at] + ke[(2 * p + ar) * 6 + (2 * q + ac)]
                        )


def build_stencil_blocks(ke1: list, ke2: list) -> list:
    blocks = [0.0] * 36
    for cy in range(2):
        for cx in range(2):
            a = cy * 3 + cx
            b = a + 1
            c = a + 3 + 1
            d = a + 3
            _add_tri_blocks(blocks, ke1, a, b, c)
            _add_tri_blocks(blocks, ke2, a, c, d)
    return blocks


def _block_row(blocks: list, bi: int, node: int, x: list) -> tuple:
    x0 = x[2 * node]
    x1 = x[2 * node + 1]
    at = bi * 4
    return (
        blocks[at] * x0 + blocks[at + 1] * x1,
        blocks[at + 2] * x0 + blocks[at + 3] * x1,
    )


def _tri_row_add_part(ke: list, nodes: tuple, node: int, x: list,
                      out: list, off: int) -> None:
    for p in range(3):
        if nodes[p] == node:
            for ar in range(2):
                total = 0.0
                for q in range(3):
                    nb = nodes[q]
                    for ac in range(2):
                        total = (
                            total
                            + ke[(2 * p + ar) * 6 + (2 * q + ac)]
                            * x[2 * nb + ac]
                        )
                out[off + ar] = out[off + ar] + total


def _boundary_row_part(node: int, i: int, j: int, nx: int, ny: int,
                       stride: int, ke1: list, ke2: list, x: list,
                       out: list, off: int) -> None:
    out[off] = 0.0
    out[off + 1] = 0.0
    if i > 0 and j > 0:
        ci = i - 1
        cj = j - 1
        a = cj * stride + ci
        b = a + 1
        c = a + stride + 1
        d = a + stride
        _tri_row_add_part(ke1, (a, b, c), node, x, out, off)
        _tri_row_add_part(ke2, (a, c, d), node, x, out, off)
    if i > 0 and j < ny:
        ci = i - 1
        a = j * stride + ci
        b = a + 1
        c = a + stride + 1
        d = a + stride
        _tri_row_add_part(ke1, (a, b, c), node, x, out, off)
        _tri_row_add_part(ke2, (a, c, d), node, x, out, off)
    if i < nx and j > 0:
        cj = j - 1
        a = cj * stride + i
        b = a + 1
        c = a + stride + 1
        d = a + stride
        _tri_row_add_part(ke1, (a, b, c), node, x, out, off)
        _tri_row_add_part(ke2, (a, c, d), node, x, out, off)
    if i < nx and j < ny:
        a = j * stride + i
        b = a + 1
        c = a + stride + 1
        d = a + stride
        _tri_row_add_part(ke1, (a, b, c), node, x, out, off)
        _tri_row_add_part(ke2, (a, c, d), node, x, out, off)


def _stencil_rows_part(ke1: list, ke2: list, blocks: list, x: list,
                       ny: int, nx: int, stride: int, first_row: int,
                       part: list) -> None:
    row_dofs = 2 * stride
    rows = len(part) // row_dofs
    for lr in range(rows):
        j = first_row + lr
        base = lr * row_dofs
        for i in range(nx + 1):
            node = j * stride + i
            off = base + 2 * i
            if 1 <= j < ny and 1 <= i < nx:
                a0, a1 = _block_row(blocks, 4, node, x)
                b0, b1 = _block_row(blocks, 7, node + 1, x)
                c0, c1 = _block_row(blocks, 8, node + stride + 1, x)
                d0, d1 = _block_row(blocks, 5, node + stride, x)
                e0, e1 = _block_row(blocks, 1, node - 1, x)
                f0, f1 = _block_row(blocks, 0, node - stride - 1, x)
                g0, g1 = _block_row(blocks, 3, node - stride, x)
                part[off] = a0 + b0 + c0 + d0 + e0 + f0 + g0
                part[off + 1] = a1 + b1 + c1 + d1 + e1 + f1 + g1
            else:
                _boundary_row_part(
                    node, i, j, nx, ny, stride, ke1, ke2, x, part, off
                )


def _zero_fixed_rows(ny: int, nx: int, out: list) -> None:
    stride = nx + 1
    middle = 2 * ((ny // 2) * stride)
    top = 2 * (ny * stride)
    out[middle] = 0.0
    out[middle + 1] = 0.0
    out[top] = 0.0


def apply_stencil_sequential(ke1: list, ke2: list, blocks: list,
                             x: list, ny: int, *,
                             zero_fixed: bool = True) -> list:
    nx = 2 * ny
    stride = nx + 1
    out = [0.0] * len(x)
    for j in range(1, ny):
        row = j * stride
        for i in range(1, nx):
            node = row + i
            a0, a1 = _block_row(blocks, 4, node, x)
            b0, b1 = _block_row(blocks, 7, node + 1, x)
            c0, c1 = _block_row(blocks, 8, node + stride + 1, x)
            d0, d1 = _block_row(blocks, 5, node + stride, x)
            e0, e1 = _block_row(blocks, 1, node - 1, x)
            f0, f1 = _block_row(blocks, 0, node - stride - 1, x)
            g0, g1 = _block_row(blocks, 3, node - stride, x)
            out[2 * node] = a0 + b0 + c0 + d0 + e0 + f0 + g0
            out[2 * node + 1] = a1 + b1 + c1 + d1 + e1 + f1 + g1
    for j in range(ny + 1):
        left = j * stride
        _boundary_row_part(
            left, 0, j, nx, ny, stride, ke1, ke2, x, out, 2 * left
        )
        right = left + nx
        _boundary_row_part(
            right, nx, j, nx, ny, stride, ke1, ke2, x, out, 2 * right
        )
    for i in range(1, nx):
        bottom = i
        _boundary_row_part(
            bottom, i, 0, nx, ny, stride, ke1, ke2, x, out, 2 * bottom
        )
        top = ny * stride + i
        _boundary_row_part(
            top, i, ny, nx, ny, stride, ke1, ke2, x, out, 2 * top
        )
    if zero_fixed:
        _zero_fixed_rows(ny, nx, out)
    return out


def apply_stencil_parallel(ke1: list, ke2: list, blocks: list,
                           x: list, ny: int, tasks: int, *,
                           zero_fixed: bool = True) -> list:
    nx = 2 * ny
    stride = nx + 1
    rows = ny + 1
    row_dofs = 2 * stride
    chunk_rows = (rows + tasks - 1) // tasks
    chunk_elems = chunk_rows * row_dofs
    n = len(x)
    out = [0.0] * n
    start = 0
    while start < n:
        end = min(start + chunk_elems, n)
        part = out[start:end]
        chunk_index = start // chunk_elems
        _stencil_rows_part(
            ke1, ke2, blocks, x, ny, nx, stride,
            chunk_index * chunk_rows, part,
        )
        out[start:end] = part
        start = end
    if zero_fixed:
        _zero_fixed_rows(ny, nx, out)
    return out


def _bitwise_equal(left: list, right: list) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if struct.pack(">d", a) != struct.pack(">d", b):
            return False
    return True


def kernel_experiment(ny: int = 4) -> dict:
    nx = 2 * ny
    stride = nx + 1
    dofs = 2 * stride * (ny + 1)
    x = [((i * 37) % 101 - 50) / 7.0 for i in range(dofs)]
    ke1 = _local_matrix(False)
    ke2 = _local_matrix(True)
    blocks = build_stencil_blocks(ke1, ke2)
    sequential = apply_stencil_sequential(ke1, ke2, blocks, x, ny)
    comparisons = {}
    all_bitwise_equal = True
    for tasks in (2, 3, 4, 8, 16):
        parallel = apply_stencil_parallel(
            ke1, ke2, blocks, x, ny, tasks
        )
        max_diff = max(abs(a - b) for a, b in zip(sequential, parallel))
        bitwise = _bitwise_equal(sequential, parallel)
        all_bitwise_equal = all_bitwise_equal and bitwise
        comparisons[str(tasks)] = {
            "bitwise_equal": bitwise,
            "max_abs_difference": max_diff,
        }
    return {
        "ny": ny,
        "nx": nx,
        "dofs": dofs,
        "tasks": "-".join(str(t) for t in (2, 3, 4, 8, 16)),
        "comparisons": comparisons,
        "all_bitwise_equal": all_bitwise_equal,
        "failed_fixed_rows_zero": all(
            sequential[index] == 0.0
            for index in (
                2 * ((ny // 2) * stride),
                2 * ((ny // 2) * stride) + 1,
                2 * (ny * stride),
            )
        ),
    }


def mini_experiment() -> dict:
    reductions = reduction_experiment()
    kernel = kernel_experiment()
    return {
        "description": (
            "fixed-input source-level binary64 model; not a solver replay; "
            "assumes round-to-nearest IEEE binary64 without FMA contraction "
            "or compiler reassociation"
        ),
        "reductions": reductions,
        "kernel_partition": kernel,
        "separation": {
            "reduction_order_differs_on_fixed_input": reductions[
                "all_discriminate"
            ],
            "kernel_partition_differs_on_fixed_input": not kernel[
                "all_bitwise_equal"
            ],
            "interpretation": (
                "on fixed inputs the 4096-block reduction order can change "
                "the result while the row-partitioned stencil formulas are "
                "bit-identical across task counts; this supports reduction "
                "grouping as a source-level path difference, not as a proven "
                "cause of the archived ny=512 trajectory"
            ),
        },
    }


# ---------------------------------------------------------------------------
# CLI / formatting
# ---------------------------------------------------------------------------


def _format_number(value, digits: int = 12) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if value == 0.0:
            return "0"
        return f"{value:.{digits}g}"
    return str(value)


def format_report(analysis: dict) -> list:
    lines = []
    lines.append(
        f"REPORT {analysis['path']} sha256={analysis['sha256']} "
        f"status={analysis['status']} passed={analysis['passed']}"
    )
    case = analysis.get("case", {})
    lines.append(
        f"  case ny={case.get('ny')} kind={analysis.get('kind')} "
        f"reference_raw={analysis['reference']['raw_available']}"
    )
    for name in sorted(analysis["configs"], key=lambda key: int(key[1:])):
        entry = analysis["configs"][name]
        lines.append(
            f"  CONFIG {name} raw={entry['raw_available']} "
            f"iterations={entry['iterations']} "
            f"delta_iterations={entry['iterations_delta']}"
        )
        if entry.get("raw_available"):
            lines.append(
                f"    raw checks: sha_match={entry['raw_stdout_sha256_matches']} "
                f"quantities_match={entry['raw_quantities_match']} "
                f"quantities_equal_reference="
                f"{entry.get('raw_quantities_equal_reference')}"
            )
            comparison = entry["comparison"]
            for witness in WITNESS_NAMES:
                detail = comparison["witness_details"][witness]
                lines.append(
                    f"    witness {witness:12s} "
                    f"ref=({detail['reference']['ux_m']:.17g},"
                    f"{detail['reference']['uy_m']:.17g}) "
                    f"sample=({detail['sample']['ux_m']:.17g},"
                    f"{detail['sample']['uy_m']:.17g}) "
                    f"d=({detail['delta_ux']:.6g},{detail['delta_uy']:.6g}) "
                    f"max_abs={detail['abs_delta_max']:.6g} "
                    f"denom={detail['denominator_reference']:.6g} "
                    f"gap={detail['relative_gap']:.12g} "
                    f"ratio={detail['threshold_ratio']:.6g} "
                    f"ok={detail['within_threshold']}"
                )
            checks = comparison["checks"]
            lines.append(
                "    thresholds: "
                + " ".join(
                    f"{key}={value}" for key, value in checks.items()
                )
                + f" failures={comparison['failures']}"
            )
            lines.append(
                "    other gaps: "
                f"reaction_over_traction={comparison['reaction_max_over_traction']:.6g} "
                f"energy={comparison['strain_energy_relative_gap']:.6g} "
                f"work={comparison['external_work_relative_gap']:.6g} "
                f"balance={comparison['balance_max_scaled']:.6g} "
                f"true_residual_abs={comparison['true_residual_abs_gap']:.6g}"
            )
            stored_match = entry.get("stored_matches_recomputed")
            if stored_match is not None:
                lines.append(
                    f"    stored_vs_recomputed_exact="
                    f"{stored_match['exact_equal_all']}"
                )
        else:
            stored = entry.get("stored_comparison")
            if stored:
                lines.append(
                    f"    raw stdout unavailable; stored comparison only: "
                    f"worst={stored['witness_worst_relative_gap']:.12g} "
                    f"checks={stored['checks']} failures={stored['failures']}"
                )
                for witness, gap in stored["witness_gaps"].items():
                    threshold = case.get(
                        "tol_witness", DEFAULT_THRESHOLDS["tol_witness"]
                    )
                    lines.append(
                        f"    stored witness {witness:12s} gap={gap:.12g} "
                        f"ratio={gap / threshold:.6g} "
                        f"ok={gap <= threshold}"
                    )
            else:
                lines.append("    stored comparison unavailable")
        divergence = entry.get("pass_divergence")
        if divergence is None:
            lines.append("    first pass divergence: none archived (pass trace equal)")
        else:
            fields = ", ".join(divergence["fields"].keys())
            lines.append(
                f"    first archived pass divergence: pass "
                f"{divergence['pass_index']} fields=[{fields}] "
                f"(no per-iteration trace archived)"
            )
    return lines


def format_mini(experiment: dict) -> list:
    lines = ["MINI EXPERIMENT " + experiment["description"]]
    reductions = experiment["reductions"]
    for name in ("dot", "weighted", "norm", "dot_partial_block"):
        case = reductions[name]
        lines.append(
            f"  reduction {name:18s} n={case['n']} "
            f"sequential={case['sequential']:.17g} "
            f"fixed_block={case['fixed_block']:.17g} "
            f"differs={case['differs']} "
            f"abs_diff={case['absolute_difference']:.6g}"
        )
        if "sequential_relative_error" in case:
            lines.append(
                f"    high_precision: seq_rel_err="
                f"{case['sequential_relative_error']:.6g} "
                f"block_rel_err="
                f"{case['fixed_block_relative_error']:.6g} "
                f"task_independent={case.get('task_independent')}"
            )
    kernel = experiment["kernel_partition"]
    lines.append(
        f"  kernel partition ny={kernel['ny']} dofs={kernel['dofs']} "
        f"all_bitwise_equal={kernel['all_bitwise_equal']} "
        f"fixed_rows_zero={kernel['failed_fixed_rows_zero']}"
    )
    lines.append(
        "  separation: reduction_differs="
        f"{experiment['separation']['reduction_order_differs_on_fixed_input']} "
        "kernel_differs="
        f"{experiment['separation']['kernel_partition_differs_on_fixed_input']}"
    )
    return lines


def run(report_paths, *, include_mini: bool = True) -> dict:
    return {
        "reports": [analyze_report(path) for path in report_paths],
        "mini": mini_experiment() if include_mini else None,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report", action="append", type=Path,
        help="archived JSON report (repeatable; default: four parallel archives)",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON",
    )
    parser.add_argument(
        "--skip-mini", action="store_true",
        help="skip the fixed-input arithmetic experiment",
    )
    args = parser.parse_args(argv)
    report_paths = args.report if args.report else list(DEFAULT_REPORTS)
    try:
        result = run(report_paths, include_mini=not args.skip_mini)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"diagnose_witness: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        for analysis in result["reports"]:
            print("\n".join(format_report(analysis)))
            print()
        if result["mini"] is not None:
            print("\n".join(format_mini(result["mini"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
