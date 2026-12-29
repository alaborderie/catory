#!/usr/bin/env python3
"""Read-only verifier for the two immutable archived ny=8/ny=16 PCG reports.
Exact SHA-256 bytes are checked for both slots before JSON parsing or analysis.
Archived scalar fields are verified; only what is possible without vectors is
recomputed (norm/RHS quotient, energy/work/reaction/witness gaps, witness
geometry/exact values).  K u, forces, energy and physical residual are never
recomputed; no solver/GPU/build/lock/network/write/run and no speedup claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import reference_cpu as REF  # noqa: E402
import vulkan_pcg  # noqa: E402


BEND, PRE = REF.bending, REF.preflight
DEFAULT_NY8, DEFAULT_NY16 = (HERE / "results" / f"ny{ny}-hybrid.json" for ny in (8, 16))
PINNED_SHA256 = {
    8: "cc082155e823cea92d339bf160e5f3e904a95ea25330f2f51da824af83b5c122",
    16: "f49e4362e11026e1443b446c7c0d8c3570d47528f838be0a8a39eb8ea4326253",
}
SCHEMA, CPU_ARCH = "catory-phase5-gpu-pcg-v1", "sequential_cpu_f64_reference"
U_REL_TOL = REF.compare_solutions.__kwdefaults__["u_rel_tol"]
WITNESS_NAMES = ("center", "left_bottom", "left_mid", "right_mid", "right_top")
EXPECTED_CHECKS = set(
    "balance_fx balance_fy balance_mz energy_not_above_exact energy_positive "
    "fixed_dofs_exact_zero independent_true_residual_within_accept "
    "support_reaction_middle_x support_reaction_middle_y support_reaction_top_x "
    "work_equals_twice_energy work_positive".split())
EXPECTED_COMPARISON = set(
    "candidate_passed energy_rel_gap_within_tol reaction_gap_within_tol "
    "reference_passed u_max_over_scale_within_tol u_relative_l2_within_tol "
    "work_rel_gap_within_tol".split())
TIMING_KEYS = tuple("cpu_pcg_ns operator_ns setup_ns solve_total_ns total_ns verify_ns".split())
TRANSFER_TIMING_KEYS = tuple(
    "gpu_timestamp_ns init_ns readback_ns record_ns submit_wall_ns upload_ns".split())
PROCESS_KEYS = tuple(
    "wall_s user_s system_s cpu_s guarded_monotonic_s peak_rss_kib peak_rss_MiB".split())
COMPARISON_GAPS = ("u_relative_l2", "u_max_abs_m", "u_max_over_scale", "energy_rel_gap",
                   "work_rel_gap", "reaction_max_gap_over_traction", "worst_witness_rel_gap")


class ArchiveError(ValueError):
    """Malformed or unsupported archive input."""


def _reject_constant(token):
    raise ArchiveError(f"non-finite JSON constant refused: {token}")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArchiveError(f"duplicate JSON key refused: {key}")
        result[key] = value
    return result


def _parse_archive(raw, label):
    try:
        doc = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    except ArchiveError:
        raise
    except (ValueError, TypeError, UnicodeDecodeError) as error:
        raise ArchiveError(f"invalid JSON in {label}: {error}") from error
    if not isinstance(doc, dict):
        raise ArchiveError(f"archive root is not an object: {label}")
    return doc


def classify_archive(doc):
    if not isinstance(doc, dict):
        return "invalid"
    schema = doc.get("schema")
    if schema == SCHEMA:
        if doc.get("architecture") != vulkan_pcg.HYBRID_ARCHITECTURE:
            return "hybrid_pcg_other_architecture"
        return "hybrid_pcg_f64" if doc.get("simulated_only") is False else "hybrid_pcg_simulated"
    if schema in ("catory-phase5-operator-v1", "catory-phase5-gpu-v1"):
        return "pkx_operator_only"
    if schema == "catory-phase5-parallel-v1":
        case = doc.get("case") if isinstance(doc.get("case"), dict) else {}
        return "parallel_blood_solver_ny512" if case.get("ny") == 512 else "parallel_blood_solver"
    return "unknown"


def _is_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(a, b, *, rel=1e-12, abs_tol=1e-15):
    return _is_num(a) and _is_num(b) and math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def _c(failures, condition, message):
    if not condition:
        failures.append(message)
    return bool(condition)


def _must(failures, tag, pairs):
    for condition, message in pairs:
        _c(failures, condition, f"{tag}: {message}")


def _numbers(failures, tag, obj, keys, *, nonneg=True):
    for key in keys:
        value = obj.get(key)
        _c(failures, _is_num(value) and (not nonneg or value >= 0.0), f"{tag}: {key} invalid")


def _speedup_keys(obj, where=""):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{where}.{key}" if where else str(key)
            if "speedup" in str(key).lower():
                found.append(path)
            found.extend(_speedup_keys(value, path))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            found.extend(_speedup_keys(value, f"{where}[{index}]"))
    return found


def _expected_rhs_norm(ny):
    fixed = set(REF.fixed_dofs(ny))
    free = [0.0 if i in fixed else value for i, value in enumerate(REF.build_load_vector(ny))]
    return REF.norm2(free)


def _check_side(failures, tag, side, ny, counts, rhs_expected, preflight_expected):
    res, proc, pre = side["result"], side["process_cost"], side["preflight"]
    host_expected, gpu_expected = preflight_expected
    _must(failures, tag, (
        (res.get("ny") == ny, "result.ny mismatch"), (res.get("counts") == counts, "result.counts mismatch"),
        (pre.get("ny") == ny, "preflight.ny mismatch"), (pre.get("counts") == counts, "preflight.counts mismatch")))
    ver = res["verification"]
    checks = ver.get("checks", {})
    _must(failures, tag, (
        (ver.get("passed") is True, "verification.passed is not true"),
        (ver.get("failures") == [], "verification.failures not empty"),
        (set(checks) == EXPECTED_CHECKS, "verification check keys mismatch"),
        (all(value is True for value in checks.values()), "verification check not true")))
    witnesses, nx = ver.get("witnesses", {}), counts["nx"]
    stride = nx + 1
    _c(failures, set(witnesses) == set(WITNESS_NAMES), f"{tag}: witness set mismatch")
    for name in WITNESS_NAMES:
        witness = witnesses.get(name)
        if not isinstance(witness, dict):
            failures.append(f"{tag}: witness {name} malformed")
            continue
        row, col = witness.get("row"), witness.get("col")
        if not (isinstance(row, int) and not isinstance(row, bool) and isinstance(col, int)
                and not isinstance(col, bool) and 0 <= row <= ny and 0 <= col <= nx):
            failures.append(f"{tag}: witness {name} row/col invalid")
            continue
        x, y = REF.LENGTH * col / nx, REF.HEIGHT * (row / ny - 0.5)
        ex_ux, ex_uy = BEND.exact_u(x, y)
        expected = {"node_id": row * stride + col + 1, "x_m": x, "y_m": y,
                    "exact_ux_m": ex_ux, "exact_uy_m": ex_uy}
        for key, value in expected.items():
            ok = witness.get(key) == value if key == "node_id" else _close(
                witness.get(key), value, rel=1e-13, abs_tol=1e-16)
            _c(failures, ok, f"{tag}: witness {name}.{key} mismatch")
        _numbers(failures, f"{tag}: witness {name}", witness, ("ux_m", "uy_m"), nonneg=False)
    rhs_norm = ver.get("rhs_free_norm_N")
    _must(failures, tag, (
        (_is_num(rhs_norm) and rhs_norm > 0.0, "rhs_free_norm_N invalid"),
        (_close(rhs_norm, rhs_expected, rel=1e-13, abs_tol=1e-9),
         "rhs_free_norm_N disagrees with original load model")))
    reactions, balance = ver.get("reactions", {}), ver.get("balance", {})
    for key in ("rx_middle_N", "ry_middle_N", "rx_top_N"):
        value = reactions.get(key)
        _c(failures, _is_num(value) and abs(value) / REF.TRACTION <= BEND.MAX_RESIDUAL,
           f"{tag}: reaction {key} invalid or exceeds MAX_RESIDUAL")
    _c(failures, _is_num(reactions.get("max_free_reaction_N")), f"{tag}: max_free_reaction_N invalid")
    for key, scale in (("total_fx_N", REF.TRACTION), ("total_fy_N", REF.TRACTION),
                       ("total_mz_Nm", REF.MOMENT)):
        value = balance.get(key)
        _c(failures, _is_num(value) and abs(value) / scale <= BEND.MAX_RESIDUAL,
           f"{tag}: balance {key} invalid or exceeds MAX_RESIDUAL")
    energy, work, ratio = (ver.get("strain_energy_J"), ver.get("external_work_J"),
                           ver.get("strain_energy_over_exact"))
    if all(_is_num(v) for v in (energy, work, ratio)):
        _must(failures, tag, (
            (energy > 0.0 and work > 0.0, "non-positive energy or work"),
            (_close(ratio, energy / REF.EXACT_ENERGY),
             "strain_energy_over_exact inconsistent with strain_energy_J"),
            (0.0 < ratio <= 1.0 + BEND.MAX_RESIDUAL, "energy ratio outside verified range"),
            (work > 0.0 and abs(work - 2.0 * energy) / work <= 1e-8,
             "work != 2 * strain energy within 1e-8")))
    else:
        failures.append(f"{tag}: energy/work fields invalid")
    _must(failures, tag, ((res.get("target") == REF.PCG_TARGET, "PCG target mismatch"),
                          (res.get("accept") == REF.PCG_ACCEPT, "PCG accept mismatch")))
    solver, reported = res.get("solver_true_relative_residual"), res.get("reported_relative_residual")
    independent = ver.get("independent_true_relative_residual")
    ind_norm = ver.get("independent_true_residual_norm_N")
    if all(_is_num(v) for v in (solver, reported, independent, ind_norm, rhs_norm)):
        for label, value in (("solver_true_relative_residual", solver),
                             ("reported_relative_residual", reported),
                             ("independent_true_relative_residual", independent)):
            _c(failures, 0.0 <= value <= REF.PCG_ACCEPT, f"{tag}: {label} exceeds accept")
        _must(failures, tag, (
            (_close(ind_norm / rhs_norm, independent, rel=1e-13, abs_tol=1e-30),
             "independent true residual is not norm/rhs_free_norm"),
            (abs(solver - independent) / max(independent, 1e-300) <= 1e-3,
             "solver/independent true residuals disagree beyond 1e-3")))
    else:
        failures.append(f"{tag}: residual fields invalid")
    iterations, calls, passes = res.get("iterations"), res.get("operator_calls"), res.get("passes")
    if not (isinstance(iterations, int) and not isinstance(iterations, bool) and iterations > 0
            and isinstance(calls, int) and not isinstance(calls, bool)
            and isinstance(passes, list) and passes):
        failures.append(f"{tag}: iterations/operator_calls/passes malformed")
    else:
        _c(failures, calls == iterations + 1, f"{tag}: operator_calls != iterations + 1")
        last = passes[-1]
        if isinstance(last, dict):
            pass_iterations = last.get("pass_iterations")
            _must(failures, tag, (
                (last.get("status") == "accept", "final pass status not accept"),
                (last.get("total_iterations") == iterations, "final pass total_iterations mismatch"),
                (isinstance(pass_iterations, int) and not isinstance(pass_iterations, bool)
                 and 0 < pass_iterations <= iterations, "final pass pass_iterations invalid")))
            for field in ("true_relative_residual", "reported_relative_residual",
                          "best_true_relative_residual"):
                value = last.get(field)
                _c(failures, _is_num(value) and 0.0 <= value <= REF.PCG_ACCEPT,
                   f"{tag}: final pass {field} invalid or above accept")
            _must(failures, tag, (
                (_close(last.get("true_relative_residual"), solver, rel=1e-13, abs_tol=1e-30),
                 "final pass true residual differs from result"),
                (_close(last.get("reported_relative_residual"), reported, rel=1e-13, abs_tol=1e-30),
                 "final pass reported residual differs from result")))
        else:
            failures.append(f"{tag}: final pass malformed")
    architecture, transfers = res.get("architecture"), res.get("transfers")
    if tag == "cpu_reference":
        _must(failures, tag, (
            (architecture == CPU_ARCH, "CPU architecture mismatch"),
            (res.get("full_gpu") is False and res.get("mode") == "cpu-ref", "CPU mode/full_gpu mismatch"),
            (res.get("device") is None, "CPU unexpectedly reports a GPU device"),
            (transfers is None, "CPU unexpectedly reports GPU transfers")))
    else:
        device, memory = res.get("device", {}), res.get("device", {}).get("memory", {})
        bytes_each = gpu_expected // PRE.GPU_BUFFER_COUNT
        _must(failures, tag, (
            (architecture == vulkan_pcg.HYBRID_ARCHITECTURE, "hybrid architecture mismatch"),
            (res.get("mode") == "hybrid-gpu", "hybrid mode mismatch"),
            (res.get("full_gpu", False) is False, "hybrid full_gpu is not false"),
            (res.get("hybrid_split") == vulkan_pcg.HYBRID_SPLIT, "hybrid_split mismatch"),
            (device.get("shader_float64") is True, "shaderFloat64 is not true"),
            (memory.get("memory_type_device_local") is False, "buffers unexpectedly device-local"),
            (memory.get("memory_type_host_visible") is True
             and memory.get("memory_type_host_coherent") is True
             and memory.get("memory_type_flags") == 6,
             "buffers are not host-visible coherent (flags=6)"),
            (memory.get("buffer_bytes_each") == bytes_each
             and memory.get("allocation_bytes_each") == bytes_each
             and memory.get("buffer_bytes_total") == gpu_expected,
             "GPU buffer byte accounting mismatch")))
    _must(failures, tag, (
        (pre.get("host_vector_bytes") == host_expected, "host_vector_bytes != 5 f64 vectors"),
        (pre.get("gpu_buffer_bytes") == gpu_expected, "gpu_buffer_bytes != 2 f64 buffers"),
        (pre.get("margin_ok") is True and pre.get("swap_excluded") is True,
         "preflight memory margin/swap exclusion invalid")))
    if tag == "hybrid_candidate":
        transfers = transfers if isinstance(transfers, dict) else {}
        expected_bytes = bytes_each * calls if isinstance(calls, int) and not isinstance(calls, bool) else None
        _must(failures, tag, (
            (transfers.get("simulated") is False, "transfers mark simulated=true"),
            (transfers.get("transfer_timing_kind") == "host_mapped_memory_copy_not_pcie_dma",
             "transfer timing kind is not host_mapped_memory_copy_not_pcie_dma"),
            (calls is not None and transfers.get("h2d_transfers") == calls
             and transfers.get("d2h_transfers") == calls and transfers.get("gpu_dispatches") == calls,
             "h2d/d2h/dispatch counts differ from operator calls"),
            (expected_bytes is not None and transfers.get("h2d_bytes") == expected_bytes
             and transfers.get("d2h_bytes") == expected_bytes,
             "transfer bytes differ from 8*dofs per operator call"),
            (expected_bytes is not None and transfers.get("total_transfer_bytes") == 2 * expected_bytes
             and transfers.get("total_transfers") == 2 * calls, "total transfer accounting mismatch")))
        _numbers(failures, tag, transfers, TRANSFER_TIMING_KEYS)
    timings = res.get("timings_ns", {})
    _numbers(failures, tag, timings, TIMING_KEYS)
    solve, total = timings.get("solve_total_ns"), timings.get("total_ns")
    setup, operator, verify = timings.get("setup_ns"), timings.get("operator_ns"), timings.get("verify_ns")
    if all(_is_num(v) for v in (solve, total, setup, operator, verify)):
        _c(failures, solve <= total and verify <= total and operator <= solve,
           f"{tag}: solve_total_ns/verify_ns/operator_ns exceed outer timing")
        base = setup + solve + verify
        if tag == "hybrid_candidate":
            init, upload, submit, readback = (transfers.get("init_ns"), transfers.get("upload_ns"),
                                              transfers.get("submit_wall_ns"), transfers.get("readback_ns"))
            if all(_is_num(v) for v in (init, upload, submit, readback)):
                _must(failures, tag, (
                    (operator >= upload + submit + readback, "operator_ns below upload+submit+readback"),
                    (total >= init + base, "total_ns below init+solve_total+verify")))
            else:
                failures.append(f"{tag}: transfer timing fields invalid for nesting")
        else:
            _c(failures, total >= base, f"{tag}: total_ns below setup+solve_total+verify")
    _numbers(failures, tag, proc, PROCESS_KEYS)
    wall = proc.get("wall_s")
    if _is_num(total) and _is_num(wall):
        _c(failures, wall >= total / 1e9 * 0.999,
           f"{tag}: process wall_s is shorter than reported total_ns")
    if _is_num(wall) and _is_num(proc.get("guarded_monotonic_s")):
        _c(failures, proc["guarded_monotonic_s"] >= wall * 0.999,
           f"{tag}: guarded_monotonic_s shorter than wall_s")
    if _is_num(proc.get("peak_rss_kib")) and _is_num(proc.get("peak_rss_MiB")):
        _c(failures, abs(proc["peak_rss_MiB"] - proc["peak_rss_kib"] / 1024.0) <= 0.11,
           f"{tag}: peak_rss_MiB inconsistent with peak_rss_kib")
    if all(_is_num(proc.get(k)) for k in ("user_s", "system_s", "cpu_s")):
        _c(failures, abs(proc["cpu_s"] - (proc["user_s"] + proc["system_s"])) <= 0.02,
           f"{tag}: cpu_s inconsistent with user_s + system_s")


def _fail_details(classification, failures):
    return {"classification": classification, "failures": failures, "details": None}


def _verify_one(doc, ny):
    failures, tag = [], f"ny{ny}"
    classification = classify_archive(doc)
    if classification != "hybrid_pcg_f64":
        return _fail_details(classification, [f"{tag}: archive kind {classification!r} is out of scope"])
    speedups = _speedup_keys(doc)
    if speedups:
        failures.append(f"{tag}: forbidden speedup key(s): {', '.join(speedups)}")
    _must(failures, tag, (
        (doc.get("schema") == SCHEMA, "schema mismatch"),
        (doc.get("architecture") == vulkan_pcg.HYBRID_ARCHITECTURE, "architecture mismatch"),
        (doc.get("simulated_only") is False, "simulated_only is not false"),
        (doc.get("all_passed") is True, "all_passed is not true"),
        (doc.get("stopped_early") is False, "stopped_early is not false"),
        (doc.get("error") is None, "error is not null"),
        (doc.get("allowed_nys") == list(PRE.ALLOWED_NYS), "allowed_nys mismatch"),
        (doc.get("hybrid_split") == vulkan_pcg.HYBRID_SPLIT, "hybrid_split full_gpu must be false"),
        (doc.get("local_gpu_precheck", {}).get("shader_float64") is True,
         "local_gpu_precheck.shader_float64 is not true"),
        (doc.get("provenance", {}).get("shader", {}).get("spirv_version") == "1.0",
         "shader is not SPIR-V 1.0")))
    cases = doc.get("cases")
    if not isinstance(cases, list):
        failures.append(f"{tag}: cases missing")
        cases = []
    _c(failures, len(cases) == 1, f"{tag}: archive must contain exactly one case")
    if not cases:
        return _fail_details(classification, failures)
    case = cases[0]
    if not isinstance(case, dict):
        failures.append(f"{tag}: case malformed")
        return _fail_details(classification, failures)
    _c(failures, case.get("ny") == ny, f"{tag}: case.ny mismatch")
    expected_counts = dict(PRE.check_case_allowed(ny))
    counts = case.get("counts")
    if counts != expected_counts:
        failures.append(f"{tag}: counts mismatch (including nnz)")
        counts = counts if isinstance(counts, dict) else expected_counts
    cpu, hybrid = case.get("cpu_reference"), case.get("hybrid_candidate")
    if not (isinstance(cpu, dict) and isinstance(hybrid, dict) and all(
            isinstance(side.get(k), dict) for side in (cpu, hybrid)
            for k in ("result", "process_cost", "preflight"))):
        failures.append(f"{tag}: sides or side fields missing")
        return _fail_details(classification, failures)
    rhs_expected, estimate = _expected_rhs_norm(ny), PRE.estimate_for_case(ny)
    preflight_expected = (estimate[3], estimate[4])
    _check_side(failures, "cpu_reference", cpu, ny, expected_counts, rhs_expected, preflight_expected)
    _check_side(failures, "hybrid_candidate", hybrid, ny, expected_counts, rhs_expected, preflight_expected)
    ref_res, cand_res = cpu["result"], hybrid["result"]
    ref_ver, cand_ver = ref_res["verification"], cand_res["verification"]
    _must(failures, tag, (
        (ref_res.get("iterations") == cand_res.get("iterations"), "CPU and hybrid iteration counts differ"),
        (_close(ref_ver.get("rhs_free_norm_N"), cand_ver.get("rhs_free_norm_N"), rel=1e-14, abs_tol=1e-12),
         "CPU and hybrid rhs_free_norm_N differ (loads not identical)")))
    for name in WITNESS_NAMES:
        rw = ref_ver.get("witnesses", {}).get(name, {})
        cw = cand_ver.get("witnesses", {}).get(name, {})
        for key in ("node_id", "row", "col", "x_m", "y_m", "exact_ux_m", "exact_uy_m"):
            _c(failures, rw.get(key) == cw.get(key), f"{tag}: CPU/hybrid witness {name}.{key} differ")
    comp = case.get("comparison", {})
    comp_checks = comp.get("checks", {})
    _must(failures, tag, (
        (comp.get("passed") is True, "comparison.passed is not true"),
        (comp.get("failures") == [], "comparison.failures not empty"),
        (set(comp_checks) == EXPECTED_COMPARISON, "comparison check keys mismatch"),
        (all(value is True for value in comp_checks.values()), "comparison check not true")))
    _numbers(failures, tag, comp, COMPARISON_GAPS)
    for key in ("u_relative_l2", "u_max_over_scale"):
        value = comp.get(key)
        _c(failures, _is_num(value) and value <= U_REL_TOL,
           f"{tag}: comparison.{key} exceeds {U_REL_TOL}")
    ref_e, cand_e = ref_ver.get("strain_energy_J"), cand_ver.get("strain_energy_J")
    ref_w, cand_w = ref_ver.get("external_work_J"), cand_ver.get("external_work_J")
    if all(_is_num(v) for v in (ref_e, cand_e, ref_w, cand_w)):
        for key, gap in (("energy_rel_gap", abs(cand_e - ref_e) / max(abs(ref_e), 1e-300)),
                         ("work_rel_gap", abs(cand_w - ref_w) / max(abs(ref_w), 1e-300))):
            _c(failures, _close(comp.get(key), gap, rel=1e-11, abs_tol=1e-30),
               f"{tag}: comparison.{key} not reproducible from verification")
            _c(failures, gap <= U_REL_TOL, f"{tag}: recomputed {key} exceeds {U_REL_TOL}")
    else:
        failures.append(f"{tag}: energy/work fields invalid for gap recomputation")
    ref_rx, cand_rx = ref_ver.get("reactions", {}), cand_ver.get("reactions", {})
    reaction_keys = ("rx_middle_N", "ry_middle_N", "rx_top_N")
    if all(_is_num(ref_rx.get(k)) and _is_num(cand_rx.get(k)) for k in reaction_keys):
        reaction_gap = max(abs(cand_rx[k] - ref_rx[k]) / REF.TRACTION for k in reaction_keys)
        _c(failures, _close(comp.get("reaction_max_gap_over_traction"), reaction_gap, rel=1e-11, abs_tol=1e-30),
           f"{tag}: comparison reaction gap not reproducible from verification")
        _c(failures, reaction_gap <= BEND.MAX_RESIDUAL,
           f"{tag}: recomputed reaction gap exceeds {BEND.MAX_RESIDUAL}")
    else:
        failures.append(f"{tag}: reaction fields invalid for gap recomputation")
    witness_gaps = comp.get("witness_gaps", {})
    _c(failures, set(witness_gaps) == set(WITNESS_NAMES),
       f"{tag}: comparison witness gap keys mismatch")
    max_abs, max_over = comp.get("u_max_abs_m"), comp.get("u_max_over_scale")
    scale = (max_abs / max_over if _is_num(max_abs) and _is_num(max_over)
             and max_abs > 0.0 and max_over > 0.0 else None)
    if scale is None:
        failures.append(f"{tag}: impossible to reconstruct displacement scale")
    max_rel_gap = 0.0
    for name in WITNESS_NAMES:
        entry = witness_gaps.get(name)
        if not isinstance(entry, dict):
            failures.append(f"{tag}: witness gap {name} malformed")
            continue
        rw = ref_ver.get("witnesses", {}).get(name, {})
        cw = cand_ver.get("witnesses", {}).get(name, {})
        if not all(_is_num(v) for v in (rw.get("ux_m"), rw.get("uy_m"), cw.get("ux_m"), cw.get("uy_m"))):
            failures.append(f"{tag}: witness {name} displacement fields invalid")
            continue
        dux, duy = abs(cw["ux_m"] - rw["ux_m"]), abs(cw["uy_m"] - rw["uy_m"])
        _c(failures, _close(entry.get("abs_dux_m"), dux, rel=1e-11, abs_tol=1e-30),
           f"{tag}: witness gap {name}.abs_dux_m not reproducible")
        _c(failures, _close(entry.get("abs_duy_m"), duy, rel=1e-11, abs_tol=1e-30),
           f"{tag}: witness gap {name}.abs_duy_m not reproducible")
        rel_gap = entry.get("rel_gap")
        _c(failures, _is_num(rel_gap) and rel_gap >= 0.0, f"{tag}: witness gap {name}.rel_gap invalid")
        if scale is not None and _is_num(rel_gap):
            expected_rel = max(dux, duy) / max(abs(rw["ux_m"]), abs(rw["uy_m"]), scale)
            _c(failures, _close(rel_gap, expected_rel, rel=1e-12, abs_tol=1e-30),
               f"{tag}: witness gap {name}.rel_gap not reproducible")
        if _is_num(rel_gap):
            max_rel_gap = max(max_rel_gap, rel_gap)
    _c(failures, _close(comp.get("worst_witness_rel_gap"), max_rel_gap, rel=1e-12, abs_tol=1e-30),
       f"{tag}: comparison.worst_witness_rel_gap inconsistent with witness gaps")
    for label, verification in (("cpu_reference", ref_ver), ("hybrid_candidate", cand_ver)):
        value = verification.get("u_raw_sha256")
        _c(failures, isinstance(value, str) and len(value) == 64
           and all(c in "0123456789abcdef" for c in value),
           f"{tag}: {label}.u_raw_sha256 is not a lowercase SHA-256 hex digest")
    norm_over_rhs = {
        side: ver.get("independent_true_residual_norm_N") / ver.get("rhs_free_norm_N")
        for side, ver in (("cpu_reference", ref_ver), ("hybrid_candidate", cand_ver))}
    memory = cand_res.get("device", {}).get("memory", {})
    transfers = cand_res.get("transfers", {})
    details = {
        "ny": ny, "counts": dict(expected_counts),
        "iterations": {"cpu_reference": ref_res.get("iterations"),
                       "hybrid_candidate": cand_res.get("iterations"),
                       "operator_calls": cand_res.get("operator_calls")},
        "residuals": {
            "archived": {
                side: {"solver_true": result.get("solver_true_relative_residual"),
                       "independent_true": ver.get("independent_true_relative_residual"),
                       "independent_true_norm_N": ver.get("independent_true_residual_norm_N"),
                       "rhs_free_norm_N": ver.get("rhs_free_norm_N"), "accept": result.get("accept")}
                for side, result, ver in (("cpu_reference", ref_res, ref_ver),
                                          ("hybrid_candidate", cand_res, cand_ver))},
            "recomputed_without_vectors": {"norm_over_rhs": norm_over_rhs,
                                           "rhs_norm_from_original_load_model": rhs_expected}},
        "solution_gaps": {
            "archived_not_recomputable_without_vectors": {
                "u_relative_l2": comp.get("u_relative_l2"), "u_max_abs_m": comp.get("u_max_abs_m"),
                "u_max_over_scale": comp.get("u_max_over_scale"),
                "u_raw_sha256_cpu": ref_ver.get("u_raw_sha256"),
                "u_raw_sha256_hybrid": cand_ver.get("u_raw_sha256"), "u_rel_tol": U_REL_TOL},
            "recomputed_from_archived_fields": {
                "energy_rel_gap": comp.get("energy_rel_gap"), "work_rel_gap": comp.get("work_rel_gap"),
                "reaction_max_gap_over_traction": comp.get("reaction_max_gap_over_traction"),
                "worst_witness_rel_gap": comp.get("worst_witness_rel_gap"),
                "reaction_tol": BEND.MAX_RESIDUAL}},
        "timing_perimeters_ns": {
            "cpu_reference": dict(ref_res.get("timings_ns", {})),
            "hybrid_candidate_solve": dict(cand_res.get("timings_ns", {})),
            "hybrid_candidate_transfers": dict(transfers)},
        "process_cost": {"cpu_reference": dict(cpu["process_cost"]),
                         "hybrid_candidate": dict(hybrid["process_cost"])},
        "copy_costs_and_storage": {
            "buffer_count": PRE.GPU_BUFFER_COUNT,
            "buffer_bytes_each": memory.get("buffer_bytes_each"),
            "buffer_bytes_total": memory.get("buffer_bytes_total"),
            "device_local": memory.get("memory_type_device_local"),
            "transfer_timing_kind": transfers.get("transfer_timing_kind"),
            "h2d_bytes": transfers.get("h2d_bytes"), "d2h_bytes": transfers.get("d2h_bytes"),
            "total_transfer_bytes": transfers.get("total_transfer_bytes"),
            "total_transfers": transfers.get("total_transfers"),
            "vram_global_bytes": None, "vram_global_measured": False},
        "repetitions": {"recorded": False,
                        "note": "one archived result and one process_cost per side; no samples/median"}}
    return {"classification": classification, "failures": failures, "details": details}


def _safe_verify_one(doc, ny):
    try:
        return _verify_one(doc, ny)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, ZeroDivisionError) as error:
        return _fail_details(classify_archive(doc),
                             [f"ny{ny}: malformed archive: {type(error).__name__}: {error}"])


def _make_report(failures, cases, classification, archive_sha256=None):
    report = {
        "schema": "catory-phase5-gpu-pcg-comparison-v1",
        "scope": "archived hybrid PCG ny=8 and ny=16 only; no campaign, build or GPU run",
        "passed": not failures, "failures": failures, "speedup_claimed": False,
        "timing_verdict": "not_a_speedup_comparison_single_run_per_archive",
        "classification": classification, "cases": cases,
        "repetitions": {"recorded": False,
                        "note": "one result per side; passes are PCG restarts, not measurements"},
        "excluded_scopes": [
            {"kind": "pkx_operator_only",
             "archives": ["perf/phase5/operator/results/ny128.json",
                          "perf/phase5/gpu/results/ny128.json"],
             "reason": "operator y=P K x only at ny=128, not an end-to-end PCG solve"},
            {"kind": "parallel_blood_solver_ny512",
             "archive": "perf/phase5/parallel/results/ny512-parallel-traced.json",
             "reason": "different Blood CPU parallel solver at ny=512, partial failed campaign"}],
        "limits": [
            "Raw vectors, mesh connectivity and per-DOF loads are not embedded: K u, physical true residual, forces, reactions and energy are not recomputed; only archived scalar consistency and gap formulas are checked.",
            "CPU model, load average, run duration, gpu_pcg harness provenance and repetition statistics are not embedded; timing context is unverifiable from the archive alone.",
            "Only two application buffers are reported, host-visible coherent and not device_local; global/driver VRAM is unknown (vram_global_bytes=null), and copies are host-mapped, not PCIe/DMA.",
            "CPU reference and hybrid candidate share reference_cpu.py; agreement checks operator consistency, not an independent solver or model validation.",
            "One run per side and size: no median, dispersion or speedup conclusion is possible."]}
    if archive_sha256 is not None:
        report["archive_sha256"] = archive_sha256
    return report


def _verify_documents(doc8, doc16):
    failures, results = [], {}
    for ny, doc in ((8, doc8), (16, doc16)):
        outcome = _safe_verify_one(doc, ny)
        results[ny] = outcome
        failures.extend(outcome["failures"])
    if classify_archive(doc8) == "hybrid_pcg_f64" and classify_archive(doc16) == "hybrid_pcg_f64":
        for key in ("architecture", "hybrid_split", "provenance", "host_platform", "local_gpu_precheck"):
            if doc8.get(key) != doc16.get(key):
                failures.append(f"cross: {key} differs between ny=8 and ny=16 archives")
    return _make_report(
        failures, {"8": results[8]["details"], "16": results[16]["details"]},
        {"ny8": results[8]["classification"], "ny16": results[16]["classification"]})


def verify_bytes(ny8_bytes, ny16_bytes):
    """Verify exact SHA-256 of both byte strings before parsing or analysis."""
    failures, checked = [], {}
    for ny, raw in ((8, ny8_bytes), (16, ny16_bytes)):
        expected = PINNED_SHA256[ny]
        if not isinstance(raw, (bytes, bytearray)):
            failures.append(f"ny{ny}: archive bytes missing")
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected:
            failures.append(f"ny{ny}: archive SHA-256 mismatch: expected {expected}, got {digest}")
        else:
            checked[ny] = (raw, digest)
    if failures:
        return _make_report(failures, {}, {"ny8": None, "ny16": None})
    docs = {}
    try:
        for ny in (8, 16):
            docs[ny] = _parse_archive(checked[ny][0], f"ny{ny}")
    except ArchiveError as error:
        return _make_report([str(error)], {}, {"ny8": None, "ny16": None})
    report = _verify_documents(docs[8], docs[16])
    report["archive_sha256"] = {
        f"ny{ny}": {"expected": PINNED_SHA256[ny], "verified": checked[ny][1]} for ny in (8, 16)}
    return report


def verify_paths(ny8_path=DEFAULT_NY8, ny16_path=DEFAULT_NY16):
    """Read two exact archive paths as bytes, then verify their pinned SHA-256."""
    raw = {}
    for ny, path in ((8, ny8_path), (16, ny16_path)):
        try:
            raw[ny] = Path(path).read_bytes()
        except OSError as error:
            raise ArchiveError(f"cannot read archive {path}: {error}") from error
    return verify_bytes(raw[8], raw[16])


def _print_human(report):
    print(f"{'PASS' if report['passed'] else 'FAIL'}: archived hybrid PCG ny=8/ny=16 "
          "equal-precision comparison verification")
    for ny_key in ("8", "16"):
        details = report["cases"].get(ny_key)
        if not details:
            continue
        res, gaps = details["residuals"]["archived"], details["solution_gaps"]
        archived, recomp = gaps["archived_not_recomputable_without_vectors"], gaps["recomputed_from_archived_fields"]
        copies, timing, proc = details["copy_costs_and_storage"], details["timing_perimeters_ns"], details["process_cost"]
        it = details["iterations"]
        print(f"ny={ny_key}: dofs={details['counts']['dofs']} free_dofs={details['counts']['free_dofs']} "
              f"iterations={it['cpu_reference']}/{it['hybrid_candidate']}")
        print(f"  archived true residuals CPU/hybrid: {res['cpu_reference']['independent_true']:.6e} / "
              f"{res['hybrid_candidate']['independent_true']:.6e} (accept {res['cpu_reference']['accept']:.1e})")
        print("  archived u_l2={:.3e} recomputed gaps energy={:.3e} work={:.3e} reaction={:.3e}".format(
            archived["u_relative_l2"], recomp["energy_rel_gap"], recomp["work_rel_gap"],
            recomp["reaction_max_gap_over_traction"]))
        print("  timing_ns CPU total={} hybrid total={} (single runs, no speedup claim)".format(
            timing["cpu_reference"].get("total_ns"), timing["hybrid_candidate_solve"].get("total_ns")))
        print("  process wall_s CPU={} hybrid={} peak_rss_MiB CPU={} hybrid={}".format(
            proc["cpu_reference"].get("wall_s"), proc["hybrid_candidate"].get("wall_s"),
            proc["cpu_reference"].get("peak_rss_MiB"), proc["hybrid_candidate"].get("peak_rss_MiB")))
        print("  two non-device_local host-mapped buffers: {} bytes ({} transfers), global VRAM unknown".format(
            copies["total_transfer_bytes"], copies["total_transfers"]))
    print("Excluded: PKx operator-only ny=128 archives; Blood parallel ny=512 archive.")
    print("Speedup claimed: no. Repetitions recorded: no.")
    if report["failures"]:
        print(f"Failures ({len(report['failures'])}):")
        for failure in report["failures"]:
            print(f"  - {failure}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ny8", nargs="?", type=Path, default=DEFAULT_NY8)
    parser.add_argument("ny16", nargs="?", type=Path, default=DEFAULT_NY16)
    parser.add_argument("--json", action="store_true",
                        help="print the verification report as JSON instead of a human summary")
    args = parser.parse_args(argv)
    try:
        report = verify_paths(args.ny8, args.ny16)
    except ArchiveError as error:
        print(f"compare_archives: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        _print_human(report)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
