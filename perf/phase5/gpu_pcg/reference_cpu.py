#!/usr/bin/env python3
"""Independent sequential CPU f64 reference PCG and mechanical verifier.

Implements the exact same structured T3 plane-stress pure-bending problem as
plane/validation/bending.py, perf/phase5/pcg, perf/phase5/scale, and
perf/phase5/parallel (3 fixed DOFs, linear bending edge loads, f64 arithmetic,
PCG_TARGET=5e-11 recursive / PCG_ACCEPT=1e-10 true residual with restart).

Also provides:
- solve_pcg_with_operator(): deterministic sequential CPU Jacobi/reductions/
  updates PCG loop taking any callable apply_pkx(x) -> (y, op_stats).
- verify_solution_independently(): independent K u recomputation from element
  stiffness scatter, true residual, reactions, force/moment balances, strain
  energy, external work, and 5 witness points.
- compare_solutions(): structured comparison between independent CPU reference
  and hybrid GPU (or simulated) PCG solutions.
"""

from __future__ import annotations

import array
import hashlib
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE5 = HERE.parent
REPOSITORY = PHASE5.parent.parent

for _path in (HERE, REPOSITORY / "plane" / "validation"):
    _s = str(_path)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import bending  # noqa: E402
import gpu_pcg_preflight as preflight  # noqa: E402

LENGTH = preflight.LENGTH
HEIGHT = preflight.HEIGHT
THICKNESS = preflight.THICKNESS
YOUNG = preflight.YOUNG
POISSON = preflight.POISSON
SIGMA_MAX = preflight.SIGMA_MAX
CURVATURE = preflight.CURVATURE
MOMENT = preflight.MOMENT
EXACT_ENERGY = preflight.EXACT_ENERGY
TRACTION = THICKNESS * SIGMA_MAX * HEIGHT / 4.0

PCG_TARGET = 5e-11
PCG_ACCEPT = 1e-10
DEFAULT_MAX_ITERATIONS = 20000
MAX_RESTARTS = 32


class SolveError(RuntimeError):
    """PCG breakdown, non-finite intermediate value, or non-convergence."""


def fixed_dofs(ny):
    """Return the exact 3 fixed DOFs (middle ux, middle uy, top ux)."""
    c = preflight.counts(ny)
    stride = c["nx"] + 1
    middle = (ny // 2) * stride
    top = ny * stride
    return (2 * middle, 2 * middle + 1, 2 * top)


def local_matrices():
    """Return (ke1, ke2) 6x6 flat f64 T3 stiffness matrices (matching operator.comp)."""
    d11 = 1.0 / (1.0 - POISSON * POISSON)
    d12 = POISSON * d11
    d33 = 0.5 / (1.0 + POISSON)
    factor = 0.5 * (YOUNG * THICKNESS)

    def _build(gx, gy):
        ke = [0.0] * 36
        for row in range(6):
            i = row // 2
            r_even = (row % 2 == 0)
            for col in range(6):
                j = col // 2
                c_even = (col % 2 == 0)
                if r_even:
                    a = gx[i] * d11 * gx[j] if c_even else gx[i] * d12 * gy[j]
                    b = gy[i] * d33 * gy[j] if c_even else gy[i] * d33 * gx[j]
                else:
                    a = gy[i] * d12 * gx[j] if c_even else gy[i] * d11 * gy[j]
                    b = gx[i] * d33 * gy[j] if c_even else gx[i] * d33 * gx[j]
                ke[row * 6 + col] = (a + b) * factor
        return tuple(ke)

    ke1 = _build((-1.0, 1.0, 0.0), (0.0, -1.0, 1.0))
    ke2 = _build((0.0, 1.0, -1.0), (-1.0, 0.0, 1.0))
    return ke1, ke2


def _segment_loads(ya, yb, normal):
    factor = normal * THICKNESS * YOUNG * CURVATURE * (yb - ya) / 6.0
    return factor * (2.0 * ya + yb), factor * (ya + 2.0 * yb)


def _edge_node_load(j, ny, normal):
    out = 0.0
    if j > 0:
        k = j - 1
        ya = HEIGHT * ((k / ny) - 0.5)
        yb = HEIGHT * (((k + 1) / ny) - 0.5)
        _, fb = _segment_loads(ya, yb, normal)
        out = fb
    if j < ny:
        k = j
        ya = HEIGHT * ((k / ny) - 0.5)
        yb = HEIGHT * (((k + 1) / ny) - 0.5)
        fa, _ = _segment_loads(ya, yb, normal)
        out += fa
    return out


def build_load_vector(ny):
    """Exact nodal force vector f (length dofs) matching bending.py / p5pcg."""
    c = preflight.counts(ny)
    nx = c["nx"]
    stride = nx + 1
    f = [0.0] * c["dofs"]
    for j in range(ny + 1):
        left_node = j * stride
        right_node = j * stride + nx
        f[2 * left_node] = _edge_node_load(j, ny, -1.0)
        f[2 * right_node] = _edge_node_load(j, ny, 1.0)
    return f


def build_inv_diagonal(ny, ke1=None, ke2=None):
    """Inverse Jacobi diagonal (0.0 on the 3 fixed DOFs)."""
    if ke1 is None or ke2 is None:
        ke1, ke2 = local_matrices()
    c = preflight.counts(ny)
    nx = c["nx"]
    stride = nx + 1
    diag = [0.0] * c["dofs"]
    d1 = (ke1[0], ke1[7], ke1[14], ke1[21], ke1[28], ke1[35])
    d2 = (ke2[0], ke2[7], ke2[14], ke2[21], ke2[28], ke2[35])
    for j in range(ny):
        row_base = j * stride
        for i in range(nx):
            a = row_base + i
            b = a + 1
            cc = a + stride + 1
            d = a + stride
            diag[2 * a] += d1[0] + d2[0]
            diag[2 * a + 1] += d1[1] + d2[1]
            diag[2 * b] += d1[2]
            diag[2 * b + 1] += d1[3]
            diag[2 * cc] += d1[4] + d2[2]
            diag[2 * cc + 1] += d1[5] + d2[3]
            diag[2 * d] += d2[4]
            diag[2 * d + 1] += d2[5]
    fixed = set(fixed_dofs(ny))
    inv = [0.0] * c["dofs"]
    for idx, val in enumerate(diag):
        if idx in fixed:
            inv[idx] = 0.0
        else:
            if not (math.isfinite(val) and val > 0.0):
                raise SolveError(f"non-positive diagonal entry at dof {idx}: {val!r}")
            inv[idx] = 1.0 / val
    return inv


def apply_k_cpu(x, ny, ke1=None, ke2=None, *, zero_fixed=False):
    """Independent element-by-element scatter K x (or P K x if zero_fixed=True)."""
    if ke1 is None or ke2 is None:
        ke1, ke2 = local_matrices()
    c = preflight.counts(ny)
    nx = c["nx"]
    stride = nx + 1
    if len(x) != c["dofs"]:
        raise ValueError(f"vector length {len(x)} != {c['dofs']}")
    out = [0.0] * c["dofs"]
    for j in range(ny):
        row_base = j * stride
        for i in range(nx):
            a = row_base + i
            b = a + 1
            cc = a + stride + 1
            d = a + stride
            # Triangle 1: (a, b, c) with ke1
            ia, ib, ic = 2 * a, 2 * b, 2 * cc
            u0, u1 = x[ia], x[ia + 1]
            u2, u3 = x[ib], x[ib + 1]
            u4, u5 = x[ic], x[ic + 1]
            out[ia] += (ke1[0] * u0 + ke1[1] * u1 + ke1[2] * u2
                        + ke1[3] * u3 + ke1[4] * u4 + ke1[5] * u5)
            out[ia + 1] += (ke1[6] * u0 + ke1[7] * u1 + ke1[8] * u2
                            + ke1[9] * u3 + ke1[10] * u4 + ke1[11] * u5)
            out[ib] += (ke1[12] * u0 + ke1[13] * u1 + ke1[14] * u2
                        + ke1[15] * u3 + ke1[16] * u4 + ke1[17] * u5)
            out[ib + 1] += (ke1[18] * u0 + ke1[19] * u1 + ke1[20] * u2
                            + ke1[21] * u3 + ke1[22] * u4 + ke1[23] * u5)
            out[ic] += (ke1[24] * u0 + ke1[25] * u1 + ke1[26] * u2
                        + ke1[27] * u3 + ke1[28] * u4 + ke1[29] * u5)
            out[ic + 1] += (ke1[30] * u0 + ke1[31] * u1 + ke1[32] * u2
                            + ke1[33] * u3 + ke1[34] * u4 + ke1[35] * u5)
            # Triangle 2: (a, c, d) with ke2
            id_ = 2 * d
            v0, v1 = u0, u1
            v2, v3 = u4, u5
            v4, v5 = x[id_], x[id_ + 1]
            out[ia] += (ke2[0] * v0 + ke2[1] * v1 + ke2[2] * v2
                        + ke2[3] * v3 + ke2[4] * v4 + ke2[5] * v5)
            out[ia + 1] += (ke2[6] * v0 + ke2[7] * v1 + ke2[8] * v2
                            + ke2[9] * v3 + ke2[10] * v4 + ke2[11] * v5)
            out[ic] += (ke2[12] * v0 + ke2[13] * v1 + ke2[14] * v2
                        + ke2[15] * v3 + ke2[16] * v4 + ke2[17] * v5)
            out[ic + 1] += (ke2[18] * v0 + ke2[19] * v1 + ke2[20] * v2
                            + ke2[21] * v3 + ke2[22] * v4 + ke2[23] * v5)
            out[id_] += (ke2[24] * v0 + ke2[25] * v1 + ke2[26] * v2
                         + ke2[27] * v3 + ke2[28] * v4 + ke2[29] * v5)
            out[id_ + 1] += (ke2[30] * v0 + ke2[31] * v1 + ke2[32] * v2
                             + ke2[33] * v3 + ke2[34] * v4 + ke2[35] * v5)
    if zero_fixed:
        for dof in fixed_dofs(ny):
            out[dof] = 0.0
    return out


def apply_pkx_gather_cpu(x, ny, ke1=None, ke2=None):
    """Per-node gather P K x mirroring perf/phase5/gpu/shader/operator.comp.

    Used ONLY for simulated/mock CPU tests; never claimed as GPU execution.
    """
    if ke1 is None or ke2 is None:
        ke1, ke2 = local_matrices()
    c = preflight.counts(ny)
    nx = c["nx"]
    stride = nx + 1
    nodes = c["nodes"]
    middle_node = (ny // 2) * stride
    top_node = ny * stride
    out = [0.0] * c["dofs"]
    for node in range(nodes):
        i = node % stride
        j = node // stride
        acc0 = 0.0
        acc1 = 0.0
        for cj in range(max(0, j - 1), min(ny, j + 1)):
            for ci in range(max(0, i - 1), min(nx, i + 1)):
                a = cj * stride + ci
                b = a + 1
                cc = a + stride + 1
                d = a + stride
                # First triangle (a, b, c) with ke1
                ln = 0 if node == a else (1 if node == b else (2 if node == cc else 99))
                if ln < 3:
                    r0 = 2 * ln
                    r1 = r0 + 1
                    for q, cn in enumerate((a, b, cc)):
                        ux = x[2 * cn]
                        uy = x[2 * cn + 1]
                        acc0 += ke1[r0 * 6 + 2 * q] * ux + ke1[r0 * 6 + 2 * q + 1] * uy
                        acc1 += ke1[r1 * 6 + 2 * q] * ux + ke1[r1 * 6 + 2 * q + 1] * uy
                # Second triangle (a, c, d) with ke2
                ln = 0 if node == a else (1 if node == cc else (2 if node == d else 99))
                if ln < 3:
                    r0 = 2 * ln
                    r1 = r0 + 1
                    for q, cn in enumerate((a, cc, d)):
                        ux = x[2 * cn]
                        uy = x[2 * cn + 1]
                        acc0 += ke2[r0 * 6 + 2 * q] * ux + ke2[r0 * 6 + 2 * q + 1] * uy
                        acc1 += ke2[r1 * 6 + 2 * q] * ux + ke2[r1 * 6 + 2 * q + 1] * uy
        if node == middle_node:
            acc0 = 0.0
            acc1 = 0.0
        if node == top_node:
            acc0 = 0.0
        out[2 * node] = acc0
        out[2 * node + 1] = acc1
    return out


def dot(a, b):
    """Deterministic sequential f64 inner product in fixed index order."""
    total = 0.0
    for u, v in zip(a, b):
        total += u * v
    return total


def norm2(v):
    """Overflow/underflow-safe deterministic sequential Euclidean norm."""
    top = 0.0
    for value in v:
        if not math.isfinite(value):
            return math.inf
        av = abs(value)
        if av > top:
            top = av
    if not (top > 0.0):
        return top
    inv = 1.0 / top
    acc = 0.0
    for value in v:
        s = value * inv
        acc += s * s
    return top * math.sqrt(acc)


def all_finite(v):
    return all(math.isfinite(value) for value in v)


def canonical_sha256(values):
    if sys.byteorder != "little":
        raise RuntimeError("little-endian host required for canonical SHA-256")
    return hashlib.sha256(array.array("d", values).tobytes()).hexdigest()


def solve_pcg_with_operator(
    ny,
    apply_pkx_fn,
    *,
    max_iterations=DEFAULT_MAX_ITERATIONS,
    target=PCG_TARGET,
    accept=PCG_ACCEPT,
):
    """Run Jacobi-preconditioned PCG with deterministic CPU reductions/updates.

    apply_pkx_fn(vec) must return y = P K vec (length dofs, exact 0 on the 3
    fixed DOFs).  True free residual is recomputed via apply_pkx_fn(x) at the
    end of each pass (since r_free = P f - P K x), restarting if above `accept`.
    """
    c = preflight.check_case_allowed(ny)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise SolveError("max_iterations must be a positive integer")
    dofs = c["dofs"]
    fixed = fixed_dofs(ny)
    fixed_set = set(fixed)

    t_setup_start = time.perf_counter_ns()
    ke1, ke2 = local_matrices()
    f_full = build_load_vector(ny)
    f_free = [0.0 if i in fixed_set else val for i, val in enumerate(f_full)]
    inv_diag = build_inv_diagonal(ny, ke1, ke2)
    t_setup_done = time.perf_counter_ns()

    bnorm = norm2(f_free)
    if not (math.isfinite(bnorm) and bnorm > 0.0):
        raise SolveError(f"invalid RHS norm: {bnorm!r}")

    x = [0.0] * dofs
    r = list(f_free)
    target_norm = target * bnorm

    total_iterations = 0
    operator_calls = 0
    operator_ns = 0
    passes = []
    best_true = math.inf
    t_solve_start = time.perf_counter_ns()

    for pass_index in range(1, MAX_RESTARTS + 1):
        p = [inv_diag[i] * r[i] for i in range(dofs)]
        rz = dot(r, p)
        if not (math.isfinite(rz) and rz > 0.0):
            raise SolveError(f"PCG breakdown: initial r^T z = {rz!r}")
        pass_iters = 0
        while total_iterations < max_iterations:
            rnorm = norm2(r)
            if not math.isfinite(rnorm):
                raise SolveError("non-finite recursive residual norm")
            if rnorm <= target_norm:
                break
            t_op0 = time.perf_counter_ns()
            ap = apply_pkx_fn(p)
            t_op1 = time.perf_counter_ns()
            operator_ns += t_op1 - t_op0
            operator_calls += 1

            curvature = dot(p, ap)
            if not (math.isfinite(curvature) and curvature > 0.0):
                raise SolveError(f"PCG breakdown: non-positive curvature {curvature!r}")
            alpha = rz / curvature
            if not math.isfinite(alpha):
                raise SolveError("non-finite step length alpha")
            for i in range(dofs):
                x[i] += alpha * p[i]
                r[i] -= alpha * ap[i]
            next_rz = 0.0
            for i in range(dofs):
                ri = r[i]
                next_rz += ri * (inv_diag[i] * ri)
            if not (math.isfinite(next_rz) and next_rz >= 0.0):
                raise SolveError(f"non-finite next r^T z: {next_rz!r}")
            beta = next_rz / rz if rz > 0.0 else 0.0
            for i in range(dofs):
                p[i] = inv_diag[i] * r[i] + beta * p[i]
            if not (all_finite(x) and all_finite(r) and all_finite(p)):
                raise SolveError("non-finite iterate in PCG")
            rz = next_rz
            pass_iters += 1
            total_iterations += 1

        final_rec = norm2(r)
        if not math.isfinite(final_rec):
            raise SolveError("non-finite final recursive residual")
        reported_rel = final_rec / bnorm

        # Recompute true free residual via operator: r_free = P f - P K x
        t_op0 = time.perf_counter_ns()
        kx_free = apply_pkx_fn(x)
        t_op1 = time.perf_counter_ns()
        operator_ns += t_op1 - t_op0
        operator_calls += 1
        if not all_finite(kx_free):
            raise SolveError("non-finite operator output during true residual check")
        for i in range(dofs):
            r[i] = 0.0 if i in fixed_set else (f_free[i] - kx_free[i])
        true_norm = norm2(r)
        if not math.isfinite(true_norm):
            raise SolveError("non-finite true residual norm")
        true_rel = true_norm / bnorm
        best_true = min(best_true, true_rel)

        if true_rel <= accept:
            status = "accept"
        elif total_iterations >= max_iterations or pass_index == MAX_RESTARTS:
            status = "not_converged"
        else:
            status = "restart"

        passes.append({
            "index": pass_index,
            "pass_iterations": pass_iters,
            "total_iterations": total_iterations,
            "reported_relative_residual": reported_rel,
            "true_relative_residual": true_rel,
            "best_true_relative_residual": best_true,
            "status": status,
        })
        if status == "accept":
            t_solve_done = time.perf_counter_ns()
            solve_total_ns = t_solve_done - t_solve_start
            return {
                "ny": ny,
                "counts": c,
                "u": x,
                "iterations": total_iterations,
                "operator_calls": operator_calls,
                "passes": passes,
                "reported_relative_residual": reported_rel,
                "solver_true_relative_residual": true_rel,
                "target": target,
                "accept": accept,
                "timings_ns": {
                    "setup_ns": t_setup_done - t_setup_start,
                    "operator_ns": operator_ns,
                    "cpu_pcg_ns": max(0, solve_total_ns - operator_ns),
                    "solve_total_ns": solve_total_ns,
                },
            }
        if status == "not_converged":
            raise SolveError(
                f"PCG did not converge after {total_iterations} iterations "
                f"(passes={pass_index}): true relative residual {true_rel:.3e} > {accept:.3e}"
            )
    raise SolveError("PCG exhausted maximum restarts without convergence")


def solve_cpu_reference(ny, *, max_iterations=DEFAULT_MAX_ITERATIONS):
    """Independent sequential CPU f64 PCG reference (element-by-element scatter)."""
    preflight.check_case_allowed(ny)
    ke1, ke2 = local_matrices()

    def _op(vec):
        return apply_k_cpu(vec, ny, ke1, ke2, zero_fixed=True)

    result = solve_pcg_with_operator(ny, _op, max_iterations=max_iterations)
    result["architecture"] = "sequential_cpu_f64_reference"
    result["full_gpu"] = False
    return result


def verify_solution_independently(ny, u, *, accept=PCG_ACCEPT):
    """Independent CPU f64 recomputation of K u, true residual, reactions,
    force/moment balances, energy, work, and 5 witness points.
    """
    c = preflight.check_case_allowed(ny)
    nx = c["nx"]
    stride = nx + 1
    dofs = c["dofs"]
    if len(u) != dofs or not all_finite(u):
        raise SolveError("candidate displacement vector has invalid length or non-finite values")

    ke1, ke2 = local_matrices()
    f = build_load_vector(ny)
    ku = apply_k_cpu(u, ny, ke1, ke2, zero_fixed=False)
    if not all_finite(ku):
        raise SolveError("independent K u produced non-finite values")

    f_dofs = fixed_dofs(ny)
    fixed_set = set(f_dofs)

    free_res = [0.0 if i in fixed_set else (f[i] - ku[i]) for i in range(dofs)]
    f_free = [0.0 if i in fixed_set else f[i] for i in range(dofs)]
    bnorm = norm2(f_free)
    true_res_norm = norm2(free_res)
    true_rel = true_res_norm / bnorm

    reactions = [ku[i] - f[i] for i in range(dofs)]
    middle_node = (ny // 2) * stride
    top_node = ny * stride
    support_reactions = {
        "rx_middle_N": reactions[2 * middle_node],
        "ry_middle_N": reactions[2 * middle_node + 1],
        "rx_top_N": reactions[2 * top_node],
    }
    max_free_reaction = max(
        (abs(reactions[i]) for i in range(dofs) if i not in fixed_set),
        default=0.0,
    )

    total_fx = 0.0
    total_fy = 0.0
    total_mz = 0.0
    for node in range(c["nodes"]):
        col = node % stride
        row = node // stride
        x_coord = LENGTH * col / nx
        y_coord = HEIGHT * (row / ny - 0.5)
        fx_net = f[2 * node] + (reactions[2 * node] if (2 * node) in fixed_set else 0.0)
        fy_net = f[2 * node + 1] + (reactions[2 * node + 1] if (2 * node + 1) in fixed_set else 0.0)
        total_fx += fx_net
        total_fy += fy_net
        total_mz += x_coord * fy_net - y_coord * fx_net

    external_work = dot(f, u)
    strain_energy = 0.5 * dot(u, ku)
    energy_ratio = strain_energy / EXACT_ENERGY

    witness_specs = {
        "left_mid": (ny // 2, 0),
        "right_mid": (ny // 2, nx),
        "left_bottom": (0, 0),
        "right_top": (ny, nx),
        "center": (ny // 2, nx // 2),
    }
    witnesses = {}
    for name, (row, col) in witness_specs.items():
        node = row * stride + col
        x_coord = LENGTH * col / nx
        y_coord = HEIGHT * (row / ny - 0.5)
        ex_ux, ex_uy = bending.exact_u(x_coord, y_coord)
        witnesses[name] = {
            "node_id": node + 1,
            "row": row,
            "col": col,
            "x_m": x_coord,
            "y_m": y_coord,
            "ux_m": u[2 * node],
            "uy_m": u[2 * node + 1],
            "exact_ux_m": ex_ux,
            "exact_uy_m": ex_uy,
        }

    checks = {
        "fixed_dofs_exact_zero": all(u[dof] == 0.0 for dof in f_dofs),
        "independent_true_residual_within_accept": (
            math.isfinite(true_rel) and 0.0 <= true_rel <= accept
        ),
        "support_reaction_middle_x": (
            abs(support_reactions["rx_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL
        ),
        "support_reaction_middle_y": (
            abs(support_reactions["ry_middle_N"]) / TRACTION <= bending.MAX_RESIDUAL
        ),
        "support_reaction_top_x": (
            abs(support_reactions["rx_top_N"]) / TRACTION <= bending.MAX_RESIDUAL
        ),
        "balance_fx": abs(total_fx) / TRACTION <= bending.MAX_RESIDUAL,
        "balance_fy": abs(total_fy) / TRACTION <= bending.MAX_RESIDUAL,
        "balance_mz": abs(total_mz) / MOMENT <= bending.MAX_RESIDUAL,
        "work_positive": math.isfinite(external_work) and external_work > 0.0,
        "energy_positive": math.isfinite(strain_energy) and strain_energy > 0.0,
        "work_equals_twice_energy": (
            external_work > 0.0
            and abs(external_work - 2.0 * strain_energy) / external_work <= 1e-8
        ),
        "energy_not_above_exact": (
            math.isfinite(energy_ratio) and 0.0 < energy_ratio <= 1.0 + bending.MAX_RESIDUAL
        ),
    }
    failures = [k for k, ok in checks.items() if not ok]
    return {
        "independent_true_relative_residual": true_rel,
        "independent_true_residual_norm_N": true_res_norm,
        "rhs_free_norm_N": bnorm,
        "u_raw_sha256": canonical_sha256(u),
        "reactions": {
            **support_reactions,
            "max_free_reaction_N": max_free_reaction,
        },
        "balance": {
            "total_fx_N": total_fx,
            "total_fy_N": total_fy,
            "total_mz_Nm": total_mz,
        },
        "external_work_J": external_work,
        "strain_energy_J": strain_energy,
        "strain_energy_over_exact": energy_ratio,
        "witnesses": witnesses,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }


def compare_solutions(ref_u, cand_u, ref_ver, cand_ver, *, u_rel_tol=1e-9):
    """Compare candidate displacement/energy/reactions/witnesses to CPU reference."""
    if len(ref_u) != len(cand_u) or not ref_u:
        raise SolveError("displacement vectors have mismatched lengths")
    scale = max(max((abs(v) for v in ref_u), default=0.0), 1e-300)
    diff_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    for a, b in zip(ref_u, cand_u):
        d = b - a
        if abs(d) > max_abs:
            max_abs = abs(d)
        diff_sq += d * d
        ref_sq += a * a
    rel_l2 = math.sqrt(diff_sq / ref_sq) if ref_sq > 0.0 else 0.0
    max_over_scale = max_abs / scale

    witness_gaps = {}
    worst_witness_gap = 0.0
    for name in ref_ver["witnesses"]:
        rw = ref_ver["witnesses"][name]
        cw = cand_ver["witnesses"][name]
        dux = abs(cw["ux_m"] - rw["ux_m"])
        duy = abs(cw["uy_m"] - rw["uy_m"])
        wscale = max(abs(rw["ux_m"]), abs(rw["uy_m"]), scale)
        rel = max(dux, duy) / wscale
        worst_witness_gap = max(worst_witness_gap, rel)
        witness_gaps[name] = {
            "abs_dux_m": dux,
            "abs_duy_m": duy,
            "rel_gap": rel,
        }

    energy_rel_gap = (
        abs(cand_ver["strain_energy_J"] - ref_ver["strain_energy_J"])
        / max(abs(ref_ver["strain_energy_J"]), 1e-300)
    )
    work_rel_gap = (
        abs(cand_ver["external_work_J"] - ref_ver["external_work_J"])
        / max(abs(ref_ver["external_work_J"]), 1e-300)
    )
    reaction_max_gap_scaled = max(
        abs(cand_ver["reactions"][k] - ref_ver["reactions"][k]) / TRACTION
        for k in ("rx_middle_N", "ry_middle_N", "rx_top_N")
    )
    checks = {
        "reference_passed": bool(ref_ver["passed"]),
        "candidate_passed": bool(cand_ver["passed"]),
        "u_relative_l2_within_tol": rel_l2 <= u_rel_tol,
        "u_max_over_scale_within_tol": max_over_scale <= u_rel_tol,
        "energy_rel_gap_within_tol": energy_rel_gap <= u_rel_tol,
        "work_rel_gap_within_tol": work_rel_gap <= u_rel_tol,
        "reaction_gap_within_tol": reaction_max_gap_scaled <= bending.MAX_RESIDUAL,
    }
    failures = [k for k, ok in checks.items() if not ok]
    return {
        "u_relative_l2": rel_l2,
        "u_max_abs_m": max_abs,
        "u_max_over_scale": max_over_scale,
        "energy_rel_gap": energy_rel_gap,
        "work_rel_gap": work_rel_gap,
        "reaction_max_gap_over_traction": reaction_max_gap_scaled,
        "witness_gaps": witness_gaps,
        "worst_witness_rel_gap": worst_witness_gap,
        "checks": checks,
        "failures": failures,
        "passed": not failures,
    }
