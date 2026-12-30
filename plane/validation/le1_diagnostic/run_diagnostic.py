#!/usr/bin/env python3
"""Reproducible diagnostic suite for NAFEMS LE1 extrapolation order failure.

Implements the preregistered protocol in PROTOCOL.md:
  1. Triage of archived plane/validation/le1/{results,replay}.json
  2. Solver verification gate (patch test + replay.json agreement)
  3. H1/H2/H3 discrimination on K1, K2, K3a (interpolant), K3b (Galerkin)
  4. Calibration estimator comparison on K1, K2, K3b
  5. Out-of-sample validation on V1 (non-polynomial harmonic ellipse) and V2 (LE1)

Usage:
    python3 plane/validation/le1_diagnostic/run_diagnostic.py --json plane/validation/le1_diagnostic/results_diagnostic.json
    python3 plane/validation/le1_diagnostic/run_diagnostic.py --write-le1-model diag_cross 128 le1_cross_128.txt
    python3 plane/validation/le1_diagnostic/run_diagnostic.py --eval-le1-model diag_cross 128 le1_cross_128.out
"""

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import benchmarks  # noqa: E402
import estimators  # noqa: E402
import solver  # noqa: E402

LE1_DIR = HERE.parent / "le1"
GATE_MAX_PATCH_ERROR = 1e-13
GATE_MAX_REPLAY_DIFF = 1e-8
MAX_EVAL_RESIDUAL = 1e-8
MAX_COORD_REL_GAP = 1e-12


def _exact_order(e_prev, e_curr):
    if e_prev is None or e_curr is None or e_prev * e_curr <= 0.0:
        return None
    return float(math.log2(e_prev / e_curr))


def _fit_c1_c2_exact(n1, e1, n2, e2):
    h1, h2 = 1.0 / n1, 1.0 / n2
    c1, c2 = np.linalg.solve([[h1, h1 * h1], [h2, h2 * h2]], [e1, e2])
    return float(c1), float(c2)


def _fit_3pt(ns, vals, powers=(0, 1, 2)):
    hs = np.array([1.0 / n for n in ns], dtype=np.float64)
    A = np.vstack([hs ** p for p in powers]).T
    coef = np.linalg.solve(A, np.asarray(vals, dtype=np.float64))
    return [float(c) for c in coef]


def triage_archived_le1():
    """Analyze existing results.json and replay.json without running any solver."""
    old = json.loads((LE1_DIR / "results.json").read_text())
    rep = json.loads((LE1_DIR / "replay.json").read_text())
    lv = rep["levels"]

    max_phys_diff = 0.0
    for a, b in zip(old["levels"], lv, strict=True):
        for k in ("sigma_yy_D_Pa", "sigma_yy_D_corner_cell_Pa", "strain_energy_J",
                  "true_relative_residual"):
            max_phys_diff = max(max_phys_diff, abs(a[k] - b[k]))

    ns = [r["n_across"] for r in lv]
    ext = [r["sigma_yy_D_Pa"] / 1e6 for r in lv]
    cor = [r["sigma_yy_D_corner_cell_Pa"] / 1e6 for r in lv]
    ene = [r["strain_energy_J"] for r in lv]

    energy_orders = []
    for k in range(2, len(lv)):
        d1 = ene[k - 1] - ene[k - 2]
        d2 = ene[k] - ene[k - 1]
        energy_orders.append({"n": ns[k], "order": float(math.log2(d1 / d2))})

    ext_fit = _fit_3pt(ns[-3:], ext[-3:], (0, 1, 2))
    cor_fit = _fit_3pt(ns[-3:], cor[-3:], (0, 1, 2))
    ene_fit = _fit_3pt(ns[-3:], ene[-3:], (0, 1, 2))

    return {
        "historical_passed": rep["passed"],
        "historical_failures": rep["failures"],
        "historical_estimate_order_n512": lv[-1]["estimate_order"],
        "max_physical_diff_results_vs_replay": max_phys_diff,
        "finest_n512_true_relative_residual": lv[-1]["true_relative_residual"],
        "finest_n512_energy_vs_load_work": lv[-1]["energy_vs_load_work"],
        "finest_n512_stress_vs_disp": lv[-1]["stress_vs_displacement_max_over_pressure"],
        "finest_n512_delta_extrap_MPa": ext[-1] - ext[-2],
        "reference_rounding_half_width_MPa": 0.05,
        "strain_energy_self_orders": energy_orders,
        "fit_128_256_512_extrapolated_MPa": {
            "s0": ext_fit[0], "c1": ext_fit[1], "c2": ext_fit[2],
            "predicted_extremum_n": float(-2.0 * ext_fit[2] / ext_fit[1]),
        },
        "fit_128_256_512_corner_cell_MPa": {
            "s0": cor_fit[0], "c1": cor_fit[1], "c2": cor_fit[2],
        },
        "fit_128_256_512_strain_energy_J": {
            "E0": ene_fit[0], "c1": ene_fit[1], "c2": ene_fit[2],
        },
    }


def verify_solver_gate(ns=(4, 8, 16, 32, 64)):
    """Verify independent NumPy solver against replay.json and constant-strain patch test."""
    rep = json.loads((LE1_DIR / "replay.json").read_text())
    rep_by_n = {r["n_across"]: r for r in rep["levels"]}

    # Constant-strain patch test on all 4 diagonal patterns
    patch_errors = {}
    s0 = 100e6
    for pat in ("diag_NE", "diag_NW", "diag_alt", "diag_cross"):
        mesh = solver.rect_mesh(4, x0=2.0, x1=3.25, y0=0.0, y1=1.5, pattern=pat)
        fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
        fixed[2 * mesh.node(mesh.n, 0)] = 0.0
        edges = [(mesh.node(i, mesh.m), mesh.node(i - 1, mesh.m)) for i in range(mesh.n, 0, -1)]
        forces = solver.consistent_edge_loads(
            mesh, edges, lambda x, y, nx, ny: (0.0, s0 * ny), benchmarks.THICKNESS
        )
        sol = solver.solve_fem(mesh, benchmarks.YOUNG, benchmarks.POISSON,
                               benchmarks.THICKNESS, fixed, forces)
        err = float(np.max(np.abs(sol["stress"][:, 1] - s0)) / s0)
        if not err <= GATE_MAX_PATCH_ERROR:
            raise RuntimeError(f"patch test failed for {pat}: rel err {err:.3e} > {GATE_MAX_PATCH_ERROR:.1e}")
        patch_errors[pat] = err

    # LE1 reproduction against replay.json
    le1_checks = []
    for n in ns:
        sol = benchmarks.run_le1(n, pattern="diag_NE")
        est = estimators.evaluate_all_estimators(sol["mesh"], sol["u"], sol["stress"])
        ref = rep_by_n[n]
        rel_e0 = abs(est["E0"] - ref["sigma_yy_D_Pa"]) / ref["sigma_yy_D_Pa"]
        rel_cor = abs(est["corner_cell"] - ref["sigma_yy_D_corner_cell_Pa"]) / ref["sigma_yy_D_corner_cell_Pa"]
        rel_ene = abs(sol["strain_energy_J"] - ref["strain_energy_J"]) / ref["strain_energy_J"]
        if max(rel_e0, rel_cor, rel_ene) > GATE_MAX_REPLAY_DIFF:
            raise RuntimeError(
                f"LE1 replay gate failed at n={n}: E0={rel_e0:.3e}, corner={rel_cor:.3e}, energy={rel_ene:.3e}"
            )
        le1_checks.append({
            "n": n,
            "true_relative_residual": sol["true_relative_residual"],
            "rel_diff_E0": rel_e0,
            "rel_diff_corner": rel_cor,
            "rel_diff_energy": rel_ene,
        })
    return {
        "thresholds": {"max_patch_error": GATE_MAX_PATCH_ERROR, "max_replay_diff": GATE_MAX_REPLAY_DIFF},
        "patch_test_max_rel_error": patch_errors,
        "le1_replay_agreement": le1_checks,
    }


def run_series_exact(runner, ns, pattern, est_names):
    sols = [runner(n, pattern=pattern) for n in ns]
    exact = sols[0]["exact_sigma_yy_D"]
    all_ests = [estimators.evaluate_all_estimators(s["mesh"], s["u"], s["stress"]) for s in sols]
    out = {}
    for ename in est_names:
        vals = [e[ename] / 1e6 for e in all_ests]
        errs = [(e[ename] - exact) / 1e6 for e in all_ests]
        p_ex = [_exact_order(errs[k - 1], errs[k]) for k in range(1, len(ns))]
        p_self = [estimators.self_convergence_order(vals[k - 2], vals[k - 1], vals[k])
                  for k in range(2, len(ns))]
        c1, c2 = _fit_c1_c2_exact(ns[-2], errs[-2], ns[-1], errs[-1])
        out[ename] = {
            "ns": list(ns),
            "exact_MPa": exact / 1e6,
            "values_MPa": vals,
            "errors_MPa": errs,
            "exact_orders": p_ex,
            "self_orders": p_self,
            "fit_finest_pair_c1_MPa": c1,
            "fit_finest_pair_c2_MPa": c2,
        }
    return out, sols


def boundary_layer_profile(sol, n_cells=5):
    m = sol["mesh"]
    sfn = sol["exact_stress_fn"]
    prof = []
    for i in range(n_cells):
        cx, cy = m.cell_centroid(i, 0)
        v = m.cell_mean_stress(sol["stress"], i, 0, area_weighted=True)
        ex = sfn(cx, cy)[1]
        prof.append(float((v - ex) / 1e6 * m.n))
    return prof


def run_le1_series(ns, pattern, est_names):
    sols = [benchmarks.run_le1(n, pattern=pattern) for n in ns]
    all_ests = [estimators.evaluate_all_estimators(s["mesh"], s["u"], s["stress"]) for s in sols]
    out = {}
    for ename in est_names:
        vals = [e[ename] / 1e6 for e in all_ests]
        p_self = [estimators.self_convergence_order(vals[k - 2], vals[k - 1], vals[k])
                  for k in range(2, len(ns))]
        fit_012 = _fit_3pt(ns[-3:], vals[-3:], (0, 1, 2))
        fit_023 = _fit_3pt(ns[-3:], vals[-3:], (0, 2, 3))
        out[ename] = {
            "ns": list(ns),
            "values_MPa": vals,
            "self_orders": p_self,
            "fit_012_s0_c1_c2": fit_012,
            "fit_023_s0_c2_c3": fit_023,
        }
    return out


def write_le1_model(n, path, pattern="diag_alt"):
    """Write NAFEMS LE1 model with the requested diagonal pattern
    ('diag_NE', 'diag_NW', 'diag_alt', 'diag_cross') in Catory plane format."""
    mesh = solver.elliptic_mesh(n, pattern=pattern)
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    forces = solver.consistent_edge_loads(
        mesh, edges, lambda x, y, nx, ny: (benchmarks.LE1_PRESSURE * nx, benchmarks.LE1_PRESSURE * ny),
        benchmarks.THICKNESS,
    )
    with open(path, "w") as out:
        out.write(f"thickness {benchmarks.THICKNESS!r}\n")
        out.write(f"material {benchmarks.YOUNG!r} {benchmarks.POISSON!r}\n")
        for idx, (x, y) in enumerate(mesh.nodes, 1):
            out.write(f"node {idx} {float(x)!r} {float(y)!r}\n")
        for idx, (a, b, c) in enumerate(mesh.elements, 1):
            out.write(f"element {idx} {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")
        for i in range(mesh.n + 1):
            out.write(f"fix {mesh.node(i, mesh.m) + 1} x 0.0\n")
            out.write(f"fix {mesh.node(i, 0) + 1} y 0.0\n")
        for node_idx in range(len(mesh.nodes)):
            fx, fy = float(forces[2 * node_idx]), float(forces[2 * node_idx + 1])
            if fx != 0.0:
                out.write(f"force {node_idx + 1} x {fx!r}\n")
            if fy != 0.0:
                out.write(f"force {node_idx + 1} y {fy!r}\n")


def write_le1_alt_model(n, path):
    write_le1_model(n, path, pattern="diag_alt")


def _safe_finite(value):
    """Return float(value) if finite, else None (so JSON with allow_nan=False
    never crashes on extreme overflow inputs)."""
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _stream_and_validate_lines(lines, mesh, von_mises_out, header_state):
    """Streaming wrapper around solver output lines fed to bending.read_output
    (without modifying bending.py). Enforces file-integrity checks ignored by
    bending.read_output:
      - all 6 solver headers (# title, # dofs, # solver, # equilibrium, # node, # element)
        present once each, no duplicates (PCG cg jacobi format only)
      - # title counts (nodes, elements, dofs) match mesh
      - captures # equilibrium printed sums (sum_fx_N, sum_fy_N, sum_mz_Nm)
      - printed node coordinates (x_m, y_m) match mesh.nodes within MAX_COORD_REL_GAP
      - captures printed element von_mises_Pa (finite and non-negative)
    """
    sys.path.insert(0, str(HERE.parent))
    import bending  # noqa: E402

    seen_headers = set()
    node_idx = 0
    for line in lines:
        fields = line.split()
        kind = fields[0] if fields else ""
        if kind == "#":
            if len(fields) >= 3 and fields[1] == "solver" and fields[2] == "ldlt":
                raise ValueError("unsupported --direct (ldlt) solver output: PCG (cg jacobi) only")
            name, values = bending.comment(fields)
            if name in seen_headers:
                raise ValueError(f"duplicate header comment in solver output: {name}")
            seen_headers.add(name)
            if name == "title":
                n_nodes, n_elems, n_dofs = int(values[0]), int(values[1]), int(values[2])
                if (n_nodes != len(mesh.nodes) or n_elems != len(mesh.elements)
                        or n_dofs != 2 * len(mesh.nodes)):
                    raise ValueError(
                        f"title counts ({n_nodes}, {n_elems}, {n_dofs}) disagree with mesh "
                        f"({len(mesh.nodes)}, {len(mesh.elements)}, {2 * len(mesh.nodes)})"
                    )
            elif name == "equilibrium":
                header_state["equilibrium"] = tuple(float(v) for v in values)
        elif kind == "node" and len(fields) == bending.ROW_FIELDS["node"]:
            if node_idx >= len(mesh.nodes):
                raise ValueError("solver output has more nodes than the mesh")
            x_pr = bending.number(fields[2])
            y_pr = bending.number(fields[3])
            x_ex, y_ex = float(mesh.nodes[node_idx, 0]), float(mesh.nodes[node_idx, 1])
            tol = MAX_COORD_REL_GAP * max(1.0, math.hypot(x_ex, y_ex))
            if abs(x_pr - x_ex) > tol or abs(y_pr - y_ex) > tol:
                raise ValueError(
                    f"node {node_idx + 1} coordinates ({x_pr}, {y_pr}) disagree with mesh ({x_ex}, {y_ex})"
                )
            node_idx += 1
        elif kind == "element" and len(fields) == bending.ROW_FIELDS["element"]:
            vm = bending.number(fields[5])
            if vm < 0.0:
                raise ValueError(f"negative von Mises stress in solver output: {vm}")
            von_mises_out.append(vm)
        yield line

    required_headers = {"title", "dofs", "solver", "equilibrium", "node", "element"}
    missing = sorted(required_headers - seen_headers)
    if missing:
        raise ValueError(f"missing required header comment(s) in solver output: {', '.join(missing)}")


def check_le1_fields(u, reactions, internal, forces, free, meta, scale):
    """Validate structural integrity (raising ValueError) and evaluate numerical
    protocol criteria for prescribed DOFs, solver residual metadata, and reported
    nodal reactions (returning measurements and a list of protocol failures).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    reaction = np.asarray(reactions, dtype=np.float64)
    internal_arr = np.asarray(internal, dtype=np.float64)
    forces_arr = np.asarray(forces, dtype=np.float64)
    free_mask = np.asarray(free, dtype=bool)

    # --- File / structural integrity checks (hard ValueError) ---
    if not (u_arr.ndim == 1 and reaction.shape == u_arr.shape
            and internal_arr.shape == u_arr.shape and forces_arr.shape == u_arr.shape
            and free_mask.shape == u_arr.shape):
        raise ValueError("array shapes disagree with mesh DOFs")
    if not (math.isfinite(scale) and scale > 0.0):
        raise ValueError("invalid force scale")
    if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(reaction))
            and np.all(np.isfinite(internal_arr)) and np.all(np.isfinite(forces_arr))):
        raise ValueError("non-finite value in nodal arrays")
    if (meta.get("dofs_total") != u_arr.size
            or meta.get("dofs_free") != int(np.count_nonzero(free_mask))):
        raise ValueError("solver DOF counts disagree with mesh")
    if "iterations" not in meta or "relative_residual" not in meta:
        raise ValueError("missing solver diagnostics header")
    iterations = meta["iterations"]
    rel_res = meta["relative_residual"]
    if (not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 0
            or not isinstance(rel_res, (int, float)) or not math.isfinite(rel_res) or rel_res < 0.0):
        raise ValueError("invalid solver diagnostics values")

    # --- Protocol / numerical criteria (measurements always preserved) ---
    held_mask = ~free_mask
    prescribed_err = float(np.max(np.abs(u_arr[held_mask]))) if np.any(held_mask) else 0.0
    mismatch = np.abs(reaction - (internal_arr - forces_arr))
    reported_gap = float(np.max(mismatch[held_mask])) / scale if np.any(held_mask) else 0.0
    free_gap = float(np.max(mismatch[free_mask])) / scale if np.any(free_mask) else 0.0

    failures = []
    if rel_res > MAX_EVAL_RESIDUAL:
        failures.append(f"solver_reported_residual = {rel_res:.3e} > {MAX_EVAL_RESIDUAL:.1e}")
    if prescribed_err != 0.0:
        failures.append(f"prescribed_u_error_max_m = {prescribed_err:.3e} != 0")
    if reported_gap > MAX_EVAL_RESIDUAL:
        failures.append(f"reported_reaction_gap = {reported_gap:.3e} > {MAX_EVAL_RESIDUAL:.1e}")
    if free_gap > MAX_EVAL_RESIDUAL:
        failures.append(f"free_reaction_gap = {free_gap:.3e} > {MAX_EVAL_RESIDUAL:.1e}")

    return {
        "prescribed_u_error_max_m": prescribed_err,
        "reported_reaction_gap": reported_gap,
        "free_reaction_gap": free_gap,
        "failures": failures,
    }


def evaluate_plane_output(mesh, forces, held_dofs, fx_ref, fy_ref, moment_arm,
                          stress_scale, output_path, pattern="diag_alt"):
    """Evaluate a Catory `plane` output file against a mesh, loads, and supports.

    File/structural integrity errors raise ValueError. Numerical/protocol failures
    preserve all measurements and are reported in `failures` with `passed = False`.
    """
    sys.path.insert(0, str(HERE.parent))
    import bending  # noqa: E402

    von_mises_printed = []
    header_state = {}
    with open(output_path) as f:
        u, reaction, stress, solver_meta = bending.read_output(
            _stream_and_validate_lines(f, mesh, von_mises_printed, header_state)
        )
    u_arr = np.asarray(u, dtype=np.float64)
    r_arr = np.asarray(reaction, dtype=np.float64)
    s_arr = np.asarray(stress, dtype=np.float64)
    vm_arr = np.asarray(von_mises_printed, dtype=np.float64)
    if (len(u_arr) != 2 * len(mesh.nodes) or len(r_arr) != len(u_arr)
            or len(s_arr) != len(mesh.elements) or len(vm_arr) != len(mesh.elements)):
        raise ValueError("output dimensions do not match mesh")

    area, bx, by, _, recomputed_stress, energy = solver.element_matrices_and_stresses(
        mesh, benchmarks.YOUNG, benchmarks.POISSON, benchmarks.THICKNESS, u=u_arr
    )
    stress_gap = _safe_finite(np.max(np.abs(s_arr - recomputed_stress)) / stress_scale)
    sxx = recomputed_stress[:, 0]
    syy = recomputed_stress[:, 1]
    sxy = recomputed_stress[:, 2]
    with np.errstate(over="ignore", invalid="ignore"):
        vm_recomputed = np.sqrt(np.maximum(0.0, sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy))
        vm_gap = _safe_finite(np.max(np.abs(vm_arr - vm_recomputed)) / stress_scale)

    # Recompute internal nodal forces Ku directly from recomputed element stresses
    ndof = len(u_arr)
    internal = np.zeros(ndof, dtype=np.float64)
    w = benchmarks.THICKNESS * area
    for k in range(3):
        nodes_k = mesh.elements[:, k]
        np.add.at(internal, 2 * nodes_k, w * (bx[:, k] * sxx + by[:, k] * sxy))
        np.add.at(internal, 2 * nodes_k + 1, w * (by[:, k] * syy + bx[:, k] * sxy))

    free_mask = np.ones(ndof, dtype=bool)
    for d in held_dofs:
        free_mask[d] = False

    scale = math.hypot(fx_ref, fy_ref)
    field_report = check_le1_fields(
        u_arr, r_arr, internal, forces, free_mask, solver_meta, scale
    )
    failures = list(field_report["failures"])

    res_free = internal[free_mask] - forces[free_mask]
    f_free_norm = float(np.linalg.norm(forces[free_mask]))
    if f_free_norm > 0.0:
        true_rel_res = _safe_finite(np.linalg.norm(res_free) / f_free_norm)
    else:
        true_rel_res = _safe_finite(np.linalg.norm(res_free) / scale)

    held_x = [d for d in held_dofs if d % 2 == 0]
    held_y = [d for d in held_dofs if d % 2 == 1]
    reaction_resultant_error = _safe_finite(math.hypot(
        float(np.sum(r_arr[held_x])) + fx_ref,
        float(np.sum(r_arr[held_y])) + fy_ref,
    ) / scale)

    total = forces.copy()
    for d in held_dofs:
        total[d] += internal[d] - forces[d]
    sum_fx = _safe_finite(abs(float(np.sum(total[0::2]))) / scale)
    sum_fy = _safe_finite(abs(float(np.sum(total[1::2]))) / scale)
    sum_mz = _safe_finite(
        abs(float(np.sum(mesh.nodes[:, 0] * total[1::2] - mesh.nodes[:, 1] * total[0::2]))) / (scale * moment_arm)
    )
    eq_fx, eq_fy, eq_mz = header_state["equilibrium"]
    rep_sum_fx = _safe_finite(abs(eq_fx) / scale)
    rep_sum_fy = _safe_finite(abs(eq_fy) / scale)
    rep_sum_mz = _safe_finite(abs(eq_mz) / (scale * moment_arm))

    energy_val = _safe_finite(energy)
    work = _safe_finite(0.5 * float(np.dot(forces, u_arr)))
    if energy_val is not None and work is not None and work > 0.0:
        energy_gap = _safe_finite(abs(energy_val - work) / work)
    else:
        energy_gap = None
        failures.append(f"non-positive or non-finite load work/energy: work={work}, energy={energy_val}")

    for name, value in (
        ("true_relative_residual", true_rel_res),
        ("reaction_resultant_error", reaction_resultant_error),
        ("sum_fx", sum_fx),
        ("sum_fy", sum_fy),
        ("sum_mz", sum_mz),
        ("reported_sum_fx", rep_sum_fx),
        ("reported_sum_fy", rep_sum_fy),
        ("reported_sum_mz", rep_sum_mz),
        ("stress_vs_displacement_max_over_pressure", stress_gap),
        ("von_mises_gap_over_pressure", vm_gap),
    ):
        if value is None or not (0.0 <= value <= MAX_EVAL_RESIDUAL):
            failures.append(f"{name} = {value} > {MAX_EVAL_RESIDUAL:.1e}")
    if energy_gap is not None and not (0.0 <= energy_gap <= MAX_EVAL_RESIDUAL):
        failures.append(f"energy_vs_load_work = {energy_gap:.3e} > {MAX_EVAL_RESIDUAL:.1e}")

    est_raw = estimators.evaluate_all_estimators(mesh, u_arr, s_arr)
    est = {k: _safe_finite(v) for k, v in est_raw.items()}
    return {
        "n_across": mesh.n,
        "pattern": pattern,
        "solver": solver_meta,
        "prescribed_u_error_max_m": field_report["prescribed_u_error_max_m"],
        "reported_reaction_gap": field_report["reported_reaction_gap"],
        "free_reaction_gap": field_report["free_reaction_gap"],
        "reaction_resultant_error": reaction_resultant_error,
        "true_relative_residual": true_rel_res,
        "sum_fx": sum_fx,
        "sum_fy": sum_fy,
        "sum_mz": sum_mz,
        "reported_sum_fx": rep_sum_fx,
        "reported_sum_fy": rep_sum_fy,
        "reported_sum_mz": rep_sum_mz,
        "strain_energy_J": energy_val,
        "load_work_J": work,
        "energy_vs_load_work": energy_gap,
        "stress_vs_displacement_max_over_pressure": stress_gap,
        "von_mises_gap_over_pressure": vm_gap,
        "estimates_Pa": est,
        "failures": failures,
        "passed": not failures,
    }


def eval_le1_output(n, output_path, pattern="diag_alt"):
    """Evaluate a Catory `plane` output file produced from `--write-le1-model`,
    including streaming integrity checks, reaction/DOF/BC/von Mises checks, and
    explicit verdict preserving measurements on numerical failure."""
    mesh = solver.elliptic_mesh(n, pattern=pattern)
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    forces = solver.consistent_edge_loads(
        mesh, edges, lambda x, y, nx, ny: (benchmarks.LE1_PRESSURE * nx, benchmarks.LE1_PRESSURE * ny),
        benchmarks.THICKNESS,
    )
    held_dofs = ({2 * mesh.node(i, mesh.m) for i in range(mesh.n + 1)}
                 | {2 * mesh.node(i, 0) + 1 for i in range(mesh.n + 1)})
    fx_ref = benchmarks.LE1_PRESSURE * benchmarks.THICKNESS * 2.75
    fy_ref = benchmarks.LE1_PRESSURE * benchmarks.THICKNESS * 3.25
    return evaluate_plane_output(
        mesh, forces, held_dofs, fx_ref, fy_ref, 3.25, benchmarks.LE1_PRESSURE,
        output_path, pattern=pattern,
    )


def eval_le1_alt_output(n, output_path):
    return eval_le1_output(n, output_path, pattern="diag_alt")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="write full diagnostic JSON report")
    parser.add_argument("--write-le1-model", nargs=3, metavar=("PATTERN", "N", "PATH"),
                        help="write LE1 model (diag_NE|diag_NW|diag_alt|diag_cross) for Catory plane")
    parser.add_argument("--eval-le1-model", nargs=3, metavar=("PATTERN", "N", "OUTPUT"),
                        help="evaluate Catory plane PCG (cg jacobi) output; exits 0=pass, 1=protocol fail, 2=integrity/IO error")
    parser.add_argument("--write-le1-alt", nargs=2, metavar=("N", "PATH"),
                        help="alias for --write-le1-model diag_alt N PATH")
    parser.add_argument("--eval-le1-alt", nargs=2, metavar=("N", "OUTPUT"),
                        help="alias for --eval-le1-model diag_alt N OUTPUT")
    args = parser.parse_args()

    if args.write_le1_model:
        pat, n_str, path = args.write_le1_model
        write_le1_model(int(n_str), Path(path), pattern=pat)
        return 0
    if args.eval_le1_model:
        pat, n_str, out_path = args.eval_le1_model
        try:
            res = eval_le1_output(int(n_str), Path(out_path), pattern=pat)
        except (ValueError, OSError) as exc:
            print(f"error: file integrity check failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1
    if args.write_le1_alt:
        n = int(args.write_le1_alt[0])
        write_le1_alt_model(n, Path(args.write_le1_alt[1]))
        return 0
    if args.eval_le1_alt:
        n = int(args.eval_le1_alt[0])
        try:
            res = eval_le1_alt_output(n, Path(args.eval_le1_alt[1]))
        except (ValueError, OSError) as exc:
            print(f"error: file integrity check failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1

    report = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "triage_archived_le1": triage_archived_le1(),
        "solver_verification_gate": verify_solver_gate((4, 8, 16, 32, 64)),
        "discrimination": {},
        "calibration": {},
        "out_of_sample": {},
    }

    # Discrimination (H1, H2, H3) on K1, K2, K3a, K3b at n=4,8,16,32
    disc_cases = [
        ("K1_straight", benchmarks.run_k1),
        ("K2_circular_lame", benchmarks.run_k2),
        ("K3a_ellipse_interp", lambda n, pattern: benchmarks.run_k3(n, pattern=pattern, mode="interpolant")),
        ("K3b_ellipse_galerkin", lambda n, pattern: benchmarks.run_k3(n, pattern=pattern, mode="galerkin")),
    ]
    for cname, runner in disc_cases:
        entry = {"patterns": {}, "boundary_layer_profile_diag_NE": {}}
        for pat in ("diag_NE", "diag_NW", "diag_alt", "diag_cross"):
            res, sols = run_series_exact(runner, (4, 8, 16, 32), pat, ["E0"])
            entry["patterns"][pat] = res["E0"]
            if pat == "diag_NE":
                entry["boundary_layer_profile_diag_NE"] = {
                    "n16": boundary_layer_profile(sols[2]),
                    "n32": boundary_layer_profile(sols[3]),
                }
        report["discrimination"][cname] = entry

    # Calibration on K1, K2 (n=4..64) and K3b (n=4..32)
    for cname, runner, cal_ns in [
        ("K1_straight", benchmarks.run_k1, (4, 8, 16, 32, 64)),
        ("K2_circular_lame", benchmarks.run_k2, (4, 8, 16, 32, 64)),
        ("K3b_ellipse_galerkin", lambda n, pattern: benchmarks.run_k3(n, pattern=pattern, mode="galerkin"), (4, 8, 16, 32)),
    ]:
        report["calibration"][cname] = {}
        for pat, elist in [
            ("diag_NE", ["corner_cell", "E0", "E0x", "E1", "E2a", "E2b", "E3"]),
            ("diag_alt", ["E0", "E0x", "E2a", "E3"]),
            ("diag_cross", ["E0", "E0x", "E2a", "E3"]),
        ]:
            res, _ = run_series_exact(runner, cal_ns, pat, elist)
            report["calibration"][cname][pat] = res

    # Out-of-sample V1 (non-polynomial harmonic ellipse) up to n=64
    report["out_of_sample"]["V1_harmonic_ellipse"] = {}
    for pat, elist in [
        ("diag_NE", ["E0", "E0x", "E1", "E2a", "E2b", "E3"]),
        ("diag_NW", ["E0"]),
        ("diag_alt", ["E0"]),
        ("diag_cross", ["E0", "E3"]),
    ]:
        res, _ = run_series_exact(benchmarks.run_v1, (4, 8, 16, 32, 64), pat, elist)
        report["out_of_sample"]["V1_harmonic_ellipse"][pat] = res

    # Out-of-sample V2 (NAFEMS LE1) up to n=64 + intermediate ladder (12, 24, 48)
    report["out_of_sample"]["V2_le1_pow2"] = {}
    for pat, elist in [
        ("diag_NE", ["corner_cell", "E0", "E1", "E2a", "E3"]),
        ("diag_NW", ["E0"]),
        ("diag_alt", ["E0"]),
        ("diag_cross", ["E0", "E3"]),
    ]:
        report["out_of_sample"]["V2_le1_pow2"][pat] = run_le1_series((4, 8, 16, 32, 64), pat, elist)

    report["out_of_sample"]["V2_le1_triad_12_24_48"] = {}
    for pat, elist in [("diag_NE", ["E0"]), ("diag_alt", ["E0"]), ("diag_cross", ["E0", "E3"])]:
        report["out_of_sample"]["V2_le1_triad_12_24_48"][pat] = run_le1_series((12, 24, 48), pat, elist)

    # Combined 32/48/64 fits (both free O(h)+O(h^2) and constrained O(h^2)+O(h^3))
    report["out_of_sample"]["V2_le1_fits_32_48_64"] = {}
    for pat in ("diag_alt", "diag_cross"):
        v32 = report["out_of_sample"]["V2_le1_pow2"][pat]["E0"]["values_MPa"][3]
        v48 = report["out_of_sample"]["V2_le1_triad_12_24_48"][pat]["E0"]["values_MPa"][2]
        v64 = report["out_of_sample"]["V2_le1_pow2"][pat]["E0"]["values_MPa"][4]
        report["out_of_sample"]["V2_le1_fits_32_48_64"][pat] = {
            "ns": [32, 48, 64],
            "values_MPa": [v32, v48, v64],
            "fit_012_s0_c1_c2": _fit_3pt([32, 48, 64], [v32, v48, v64], (0, 1, 2)),
            "fit_023_s0_c2_c3": _fit_3pt([32, 48, 64], [v32, v48, v64], (0, 2, 3)),
        }

    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
