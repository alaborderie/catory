#!/usr/bin/env python3
"""Boundary-only initial-reduction diagnostic for archived phase-5 geometry.

The sequential and fixed-4096-block paths initialize the same binary64 vectors
``r = b`` (with ``x0 = 0``) and ``p = inverse_diag * r``.  Only the left and
right vertical edges can have nonzero entries in ``r`` and ``p``.  This module
reconstructs those O(ny) boundary contributions, keeps their global degree-of-
freedom indices, reproduces the Blood source operations and reduction orders,
and compares ``bnorm`` and ``initial_rz`` with Fraction/math.fsum references.
The fixed-block workspace and block statistics add O(number of blocks) where
``number of blocks = ceil(dofs / 4096)``, so the total complexity is
O(ny + number of blocks), not O(ny) alone.

Proof of the boundary-only reduction:
  * At ``ny=512`` there are 1024 free boundary x terms (511 left, 513 right)
    after skipping the two fixed x dofs.  The kept right midpoint
    ``right_mid`` (``j=256``, global dof 526848) has ``r = p = r*p = +0.0``,
    so only 1023 boundary terms are nonzero.  There are 1050627 zeros in the
    full vector (``1051650 - 1023``), of which 1050626 are omitted
    (``1051650 - 1024``) because that zero midpoint term is kept.
  * Every omitted entry has ``r[i] = +0.0`` and ``p[i] = +0.0``.  A norm
    square adds ``(0.0 / top) * (0.0 / top) = +0.0`` and a dot product adds
    ``0.0 * 0.0 = +0.0``.  For kept terms, ``inverse > 0`` gives
    ``p = inverse * r`` the sign of ``r``, so ``r * p >= +0.0`` (strictly
    positive except the kept zero midpoint) and every norm square is
    nonnegative.  Both accumulators start at ``+0.0`` and receive only
    nonnegative terms, so inserting the omitted ``+0.0`` entries preserves
    every binary64 bit, including in empty blocks.
  * Terms stay attached to their global x-dof ``2 * node``.  Block boundaries
    are therefore global index boundaries ``dof // 4096``, not compressed
    boundary positions.
  * ``boundary_x_diagonal`` follows the source ``prepare_diagonal`` cell order
    for each boundary node type; only its eight local contribution patterns are
    evaluated, never the full mesh diagonal.

Limits: this is a source-level IEEE-754 binary64 model, not a Blood binary
replay.  It assumes round-to-nearest-even, no FMA contraction and no compiler
reassociation.  It does not build a mesh or vector, apply an operator, run a
PCG iteration, read solver output as numerical input, or change any archive,
threshold, report, journal or main branch.  A difference in these initial
scalars is a proved arithmetic fact on the archived geometry; it does not by
itself attribute the archived ``ny=512`` witness trajectory gap to them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPORT = HERE / "results" / "ny512-parallel-traced.json"

# Constants and formulas copied from reference/pcg/main.blood and
# src/parallel_tail.blood.
LENGTH = 2.0
HEIGHT = 1.0
THICKNESS = 0.01
YOUNG = 210e9
POISSON = 0.3
SIGMA_MAX = 100e6
CURVATURE = SIGMA_MAX / (YOUNG * HEIGHT / 2.0)
REDUCTION_BLOCK = 4096
DECIMAL_PRECISION = 100


def _unit_triangle(second: bool):
    if not second:
        return [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], 0.5
    return [0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], 0.5


def _elasticity():
    d11 = 1.0 / (1.0 - POISSON * POISSON)
    return d11, POISSON * d11, 0.5 / (1.0 + POISSON)


def _unit_entry(gx, gy, area, d11, d12, d33, row, col):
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
    return (a + b) * area


def _local_matrix(second: bool):
    gx, gy, area = _unit_triangle(second)
    d11, d12, d33 = _elasticity()
    factor = YOUNG * THICKNESS
    out = [0.0] * 36
    for row in range(6):
        for col in range(6):
            out[row * 6 + col] = (
                _unit_entry(gx, gy, area, d11, d12, d33, row, col) * factor
            )
    return out


KE1 = _local_matrix(False)
KE2 = _local_matrix(True)


def _local_diagonal(ke, vertex: int, axis: int = 0) -> float:
    index = 2 * vertex + axis
    return ke[index * 6 + index]


def _boundary_contribution_sequence(i: int, j: int, ny: int):
    """Return (matrix, local_vertex) pairs in prepare_diagonal source order."""
    nx = 2 * ny
    if i == 0:
        if j == 0:
            return ((KE1, 0), (KE2, 0))
        if j == ny:
            return ((KE2, 2),)
        if 0 < j < ny:
            return ((KE2, 2), (KE1, 0), (KE2, 0))
    if i == nx:
        if j == 0:
            return ((KE1, 1),)
        if j == ny:
            return ((KE2, 1), (KE1, 2))
        if 0 < j < ny:
            return ((KE2, 1), (KE1, 2), (KE1, 1))
    if 0 < i < nx and j == 0:
        return ((KE1, 1), (KE1, 0), (KE2, 0))
    if 0 < i < nx and j == ny:
        return ((KE2, 1), (KE1, 2), (KE2, 2))
    raise ValueError(f"node ({i}, {j}) is not on the grid boundary")


def boundary_x_diagonal(i: int, j: int, ny: int) -> float:
    """Boundary x diagonal in the exact source cell-add order, O(1)."""
    total = 0.0
    for matrix, vertex in _boundary_contribution_sequence(i, j, ny):
        total = total + _local_diagonal(matrix, vertex, 0)
    return total


def _segment_loads(ya: float, yb: float, normal: float):
    factor = normal * THICKNESS * YOUNG * CURVATURE * (yb - ya) / 6.0
    return factor * (2.0 * ya + yb), factor * (ya + 2.0 * yb)


def _edge_node_load(j: int, ny: int, normal: float) -> float:
    out = 0.0
    if j > 0:
        k = j - 1
        ya = HEIGHT * ((float(k) / float(ny)) - 0.5)
        yb = HEIGHT * ((float(k + 1) / float(ny)) - 0.5)
        _, fb = _segment_loads(ya, yb, normal)
        out = fb
    if j < ny:
        k = j
        ya = HEIGHT * ((float(k) / float(ny)) - 0.5)
        yb = HEIGHT * ((float(k + 1) / float(ny)) - 0.5)
        fa, _ = _segment_loads(ya, yb, normal)
        out = out + fa
    return out


def _force_x(node: int, ny: int) -> float:
    nx = 2 * ny
    stride = nx + 1
    i = node % stride
    j = node // stride
    if i == 0:
        return _edge_node_load(j, ny, -1.0)
    if i == nx:
        return _edge_node_load(j, ny, 1.0)
    return 0.0


def _fixed_x_dof(dof: int, ny: int) -> bool:
    stride = 2 * ny + 1
    middle = 2 * ((ny // 2) * stride)
    top = 2 * (ny * stride)
    return dof == middle or dof == top


@dataclass(frozen=True)
class BoundaryContribution:
    global_dof: int
    node: int
    edge: str
    i: int
    j: int
    r: float
    diagonal: float
    inverse: float
    p: float
    rz_term: float
    block: int


def boundary_contributions(ny: int):
    """Enumerate free left/right boundary x terms, kept zero terms included, O(ny)."""
    if isinstance(ny, bool) or not isinstance(ny, int) or ny < 2 or ny % 2:
        raise ValueError(f"ny must be an even integer >= 2, got {ny!r}")
    nx = 2 * ny
    stride = nx + 1
    nodes = stride * (ny + 1)
    dofs = 2 * nodes
    terms = []
    skipped = []
    for j in range(ny + 1):
        for edge, i in (("left", 0), ("right", nx)):
            node = j * stride + i
            dof = 2 * node
            if _fixed_x_dof(dof, ny):
                skipped.append({
                    "global_dof": dof,
                    "node": node,
                    "edge": edge,
                    "j": j,
                })
                continue
            r = _force_x(node, ny)
            diagonal = boundary_x_diagonal(i, j, ny)
            inverse = 1.0 / diagonal
            p = inverse * r
            rz_term = r * p
            if not all(
                math.isfinite(value)
                for value in (r, diagonal, inverse, p, rz_term)
            ):
                raise ValueError(f"non-finite boundary contribution at dof {dof}")
            if not (diagonal > 0.0 and inverse > 0.0):
                raise ValueError(f"non-positive boundary inverse at dof {dof}")
            if not (rz_term >= 0.0):
                raise ValueError(f"negative initial_rz term at dof {dof}")
            terms.append(BoundaryContribution(
                global_dof=dof,
                node=node,
                edge=edge,
                i=i,
                j=j,
                r=r,
                diagonal=diagonal,
                inverse=inverse,
                p=p,
                rz_term=rz_term,
                block=dof // REDUCTION_BLOCK,
            ))
    for previous, current in zip(terms, terms[1:]):
        if previous.global_dof >= current.global_dof:
            raise ValueError("boundary contributions are not in global order")
    nonzero_terms = [term for term in terms if term.r != 0.0]
    zero_terms = [term for term in terms if term.r == 0.0]
    if any(term.p != 0.0 or term.rz_term != 0.0 for term in zero_terms):
        raise ValueError("zero boundary term has nonzero p or r*p")
    return terms, {
        "nx": nx,
        "stride": stride,
        "nodes": nodes,
        "dofs": dofs,
        "free_dofs": dofs - 3,
        "free_boundary_x_terms": len(terms),
        "nonzero_boundary_terms": len(nonzero_terms),
        "zero_boundary_terms": len(zero_terms),
        "zero_boundary_terms_detail": [asdict(term) for term in zero_terms],
        "left_terms": sum(1 for term in terms if term.edge == "left"),
        "right_terms": sum(1 for term in terms if term.edge == "right"),
        "fixed_x_skipped": skipped,
        "total_zero_dofs": dofs - len(nonzero_terms),
        "omitted_zero_dofs": dofs - len(terms),
    }


def _norm_top(terms) -> float:
    top = 0.0
    for term in terms:
        top = max(top, abs(term.r))
    return top


def _scaled_square_terms(terms, top: float):
    indexed = []
    values = []
    for term in terms:
        s = term.r / top
        square = s * s
        indexed.append((term.global_dof, square))
        values.append(square)
    return indexed, values


def _fixed_block_sum(indexed_values, dofs: int) -> float:
    """Fixed 4096-block sum in global order, then ordered block combine.

    Time and workspace are O(len(indexed_values) + block_count), where
    block_count = ceil(dofs / 4096).
    """
    block_count = (dofs + REDUCTION_BLOCK - 1) // REDUCTION_BLOCK
    workspace = [0.0] * block_count
    for dof, value in indexed_values:
        block = dof // REDUCTION_BLOCK
        workspace[block] = workspace[block] + value
    total = 0.0
    for value in workspace:
        total = total + value
    return total


def norm_sequential(terms) -> float:
    """Source ``norm`` restricted to kept boundary terms, zeros included."""
    top = _norm_top(terms)
    if not (top > 0.0):
        return top
    total = 0.0
    for term in terms:
        s = term.r / top
        total = total + s * s
    return top * math.sqrt(total)


def norm_fixed_block(terms, dofs: int) -> float:
    """Source ``norm_planned`` on boundary terms, O(ny + block_count)."""
    top = _norm_top(terms)
    if not (top > 0.0):
        return top
    indexed, _ = _scaled_square_terms(terms, top)
    total = _fixed_block_sum(indexed, dofs)
    return top * math.sqrt(total)


def dot_sequential(terms) -> float:
    """Source ``dot(r, p)`` restricted to kept boundary terms, zeros included."""
    total = 0.0
    for term in terms:
        total = total + term.rz_term
    return total


def dot_fixed_block(terms, dofs: int) -> float:
    """Source ``reduce_planned(.Dot, r, p, p)`` on boundary terms.

    Time and workspace are O(ny + block_count), block_count=ceil(dofs/4096).
    """
    indexed = [(term.global_dof, term.rz_term) for term in terms]
    return _fixed_block_sum(indexed, dofs)


def _fraction_sum(values) -> Fraction:
    total = Fraction(0)
    for value in values:
        total += Fraction.from_float(value)
    return total


def _decimal_from_fraction(value: Fraction) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        return Decimal(value.numerator) / Decimal(value.denominator)


def _decimal_error(value: float, exact: Decimal) -> dict:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        candidate = Decimal.from_float(value)
        signed = candidate - exact
        absolute = abs(signed)
        relative = absolute / abs(exact) if exact != 0 else absolute
        return {
            "candidate": value,
            "candidate_hex": value.hex(),
            "signed_error_decimal_100": str(signed),
            "absolute_error_decimal_100": str(absolute),
            "relative_error_decimal_100": str(relative),
        }


def _difference_report(sequential: float, fixed_block: float) -> dict:
    absolute = abs(fixed_block - sequential)
    return {
        "sequential": sequential,
        "sequential_hex": sequential.hex(),
        "fixed_block": fixed_block,
        "fixed_block_hex": fixed_block.hex(),
        "differs": sequential != fixed_block,
        "fixed_block_minus_sequential": fixed_block - sequential,
        "absolute_difference": absolute,
        "relative_difference": absolute / max(
            abs(sequential), abs(fixed_block), 1e-300
        ),
    }


def _norm_reference(terms, top: float, sequential: float,
                    fixed_block: float) -> dict:
    _, values = _scaled_square_terms(terms, top)
    fraction = _fraction_sum(values)
    exact_square_sum = _decimal_from_fraction(fraction)
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        exact_norm = Decimal.from_float(top) * exact_square_sum.sqrt()
    fsum_sum = math.fsum(values)
    fsum_norm = top * math.sqrt(fsum_sum)
    return {
        "reference_kind": (
            "exact Fraction sum of source-rounded (r/top)^2 terms; "
            "Decimal 100-digit sqrt times exact top"
        ),
        "scaled_square_sum_fraction": (
            f"{fraction.numerator}/{fraction.denominator}"
        ),
        "scaled_square_sum_decimal_100": str(exact_square_sum),
        "exact_norm_decimal_100": str(exact_norm),
        "math_fsum_scaled_square_sum": fsum_sum,
        "math_fsum_norm": fsum_norm,
        "errors": {
            "sequential": _decimal_error(sequential, exact_norm),
            "fixed_block": _decimal_error(fixed_block, exact_norm),
            "math_fsum": _decimal_error(fsum_norm, exact_norm),
        },
    }


def _dot_reference(terms, sequential: float, fixed_block: float) -> dict:
    values = [term.rz_term for term in terms]
    fraction = _fraction_sum(values)
    exact_decimal = _decimal_from_fraction(fraction)
    fsum_value = math.fsum(values)
    return {
        "reference_kind": (
            "exact Fraction sum of source-rounded r*p terms; "
            "math.fsum on the same binary64 terms"
        ),
        "exact_fraction": f"{fraction.numerator}/{fraction.denominator}",
        "exact_decimal_100": str(exact_decimal),
        "math_fsum": fsum_value,
        "math_fsum_hex": fsum_value.hex(),
        "errors": {
            "sequential": _decimal_error(sequential, exact_decimal),
            "fixed_block": _decimal_error(fixed_block, exact_decimal),
            "math_fsum": _decimal_error(fsum_value, exact_decimal),
        },
    }


def _scalar_analysis(terms, dofs: int, kind: str) -> dict:
    if kind == "bnorm":
        top = _norm_top(terms)
        sequential = norm_sequential(terms)
        fixed_block = norm_fixed_block(terms, dofs)
        result = _difference_report(sequential, fixed_block)
        result["top_abs_r"] = top
        if top > 0.0:
            result["reference"] = _norm_reference(
                terms, top, sequential, fixed_block
            )
        return result
    if kind == "initial_rz":
        sequential = dot_sequential(terms)
        fixed_block = dot_fixed_block(terms, dofs)
        result = _difference_report(sequential, fixed_block)
        result["reference"] = _dot_reference(
            terms, sequential, fixed_block
        )
        return result
    raise ValueError(f"unknown scalar {kind!r}")


def display_path(path) -> str:
    """Return a path relative to HERE or only the basename, never a private path."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(HERE))
    except (OSError, ValueError):
        name = path.name
        return name if name else "report"


def load_archived_geometry(path=DEFAULT_REPORT) -> dict:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as error:
        reason = error.strerror or error.__class__.__name__
        raise ValueError(
            f"cannot read archived report {display_path(path)}: {reason}"
        ) from None
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("archived report must be a JSON object")
    case = data.get("case")
    if not isinstance(case, dict):
        raise ValueError("archived report has no case geometry")
    ny = case.get("ny")
    nx = case.get("nx")
    nodes = case.get("nodes")
    elements = case.get("elements")
    dofs = case.get("dofs")
    free_dofs = case.get("free_dofs")
    if not all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in (ny, nx, nodes, elements, dofs, free_dofs)
    ):
        raise ValueError("archived geometry fields must be integers")
    expected_nx = 2 * ny
    expected_nodes = (expected_nx + 1) * (ny + 1)
    if (
        nx != expected_nx
        or nodes != expected_nodes
        or elements != 2 * expected_nx * ny
        or dofs != 2 * expected_nodes
        or free_dofs != dofs - 3
    ):
        raise ValueError("archived geometry counts are inconsistent")
    return {
        "path": display_path(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "ny": ny,
        "nx": nx,
        "nodes": nodes,
        "elements": elements,
        "dofs": dofs,
        "free_dofs": free_dofs,
    }


def _zero_term_labels(detail) -> list:
    labels = []
    for item in detail or ():
        labels.append(
            f"{item.get('edge', 'unknown')} j={item.get('j')} "
            f"global_dof={item.get('global_dof')}"
        )
    return labels


def _proof_report(boundary: dict) -> dict:
    labels = _zero_term_labels(boundary.get("zero_boundary_terms_detail"))
    if labels:
        joined = "; ".join(labels)
        basis_zero = (
            f"kept zero boundary term(s) {joined} have r=p=r*p=+0.0"
        )
        nonneg_zero = f"strictly positive except kept zero term(s) {joined}"
        kept_zero = "; ".join(
            f"{label}: r=p=r*p=+0.0" for label in labels
        )
    else:
        basis_zero = "no kept zero boundary terms"
        nonneg_zero = "strictly positive for every kept term"
        kept_zero = "none"
    return {
        "basis": (
            "omitted dofs have r=p=+0.0 and add +0.0; "
            f"{basis_zero}; all norm squares and r*p terms are >= +0.0"
        ),
        "non_negativity": (
            "norm square (r/top)^2 >= 0; p=inverse*r with inverse>0 gives "
            f"r*p >= +0.0 ({nonneg_zero})"
        ),
        "kept_zero_term": kept_zero,
        "global_indices_preserved": True,
        "block_assignment": "global_dof // 4096",
        "order_preserved": "ascending global x-dof 2*node",
        "grid_vector_allocated": False,
        "operator_or_iteration_run": False,
    }


def analyze_geometry(ny: int, geometry: dict | None = None) -> dict:
    """Analyze boundary sums on a geometry in O(ny + number of blocks)."""
    terms, counts = boundary_contributions(ny)
    if geometry is None:
        geometry = {
            "ny": ny,
            "nx": counts["nx"],
            "nodes": counts["nodes"],
            "elements": 2 * counts["nx"] * ny,
            "dofs": counts["dofs"],
            "free_dofs": counts["free_dofs"],
        }
    else:
        for key in ("ny", "nx", "nodes", "dofs", "free_dofs"):
            expected = ny if key == "ny" else counts[key]
            if geometry.get(key) != expected:
                raise ValueError(
                    f"geometry mismatch for {key}: "
                    f"{geometry.get(key)!r} != {expected!r}"
                )
    dofs = counts["dofs"]
    block_count = (dofs + REDUCTION_BLOCK - 1) // REDUCTION_BLOCK
    per_block = [0] * block_count
    for term in terms:
        per_block[term.block] += 1
    return {
        "tool": "boundary_sums",
        "description": (
            "boundary-only source-level binary64 analysis of initial bnorm "
            "and initial_rz on archived phase-5 geometry"
        ),
        "geometry": geometry,
        "source_model": {
            "reduction_block": REDUCTION_BLOCK,
            "block_count": block_count,
            "sequential_norm": "norm(r): global increasing index sum",
            "block_norm": (
                "norm_planned(r): fixed 4096 blocks summed in order, "
                "then blocks combined in order"
            ),
            "sequential_initial_rz": (
                "dot(r, p) with p[i] = inverse[i] * r[i], global index sum"
            ),
            "block_initial_rz": (
                "reduce_planned(.Dot, r, p, p): same fixed blocks and "
                "ordered block combine"
            ),
            "binary64_assumption": (
                "round-to-nearest-even, separate multiply/add, no FMA or "
                "compiler reassociation"
            ),
            "complexity": (
                "O(ny + block_count) time and workspace, "
                "block_count = ceil(dofs / 4096)"
            ),
        },
        "boundary": {
            **counts,
            "first_terms": [asdict(term) for term in terms[:4]],
            "last_terms": [asdict(term) for term in terms[-4:]],
            "kept_terms_per_block": per_block,
            "nonempty_blocks": sum(1 for value in per_block if value),
        },
        "boundary_terms": [asdict(term) for term in terms],
        "bnorm": _scalar_analysis(terms, dofs, "bnorm"),
        "initial_rz": _scalar_analysis(terms, dofs, "initial_rz"),
        "proof": _proof_report(counts),
        "limits": [
            (
                "source-level binary64 model, not a replay of the Blood 0.0.22 "
                "binary; assumes no FMA contraction or compiler reassociation"
            ),
            (
                "computes only initial bnorm and initial_rz with b=r and x0=0; "
                "does not evaluate later iterations or final witness residuals"
            ),
            (
                "an initial scalar difference does not attribute the archived "
                "ny=512 left_bottom trajectory gap to either reduction"
            ),
            (
                "reads archived geometry counts only; no report, threshold, "
                "journal, main branch, build, lock or solver is modified"
            ),
        ],
    }


def analyze_archive(path=DEFAULT_REPORT) -> dict:
    geometry = load_archived_geometry(path)
    return analyze_geometry(geometry["ny"], geometry)


def _format_scalar(name: str, scalar: dict) -> list:
    lines = [
        f"{name} sequential={scalar['sequential']:.17g} "
        f"hex={scalar['sequential_hex']} "
        f"fixed_block={scalar['fixed_block']:.17g} "
        f"hex={scalar['fixed_block_hex']} differs={scalar['differs']} "
        f"delta={scalar['fixed_block_minus_sequential']:.17g}"
    ]
    reference = scalar.get("reference")
    if reference:
        if name == "bnorm":
            exact = reference["exact_norm_decimal_100"]
        else:
            exact = reference["exact_decimal_100"]
        lines.append(
            f"  exact100={exact} math_fsum="
            f"{reference.get('math_fsum_norm', reference.get('math_fsum')):.17g}"
        )
        for label in ("sequential", "fixed_block", "math_fsum"):
            error = reference["errors"][label]
            lines.append(
                f"  {label:11s} relative_error="
                f"{error['relative_error_decimal_100']}"
            )
    return lines


def format_report(report: dict) -> list:
    geometry = report["geometry"]
    boundary = report["boundary"]
    lines = [
        f"REPORT boundary_sums archive={geometry.get('path')} "
        f"sha256={geometry.get('sha256')}",
        f"geometry ny={geometry['ny']} nx={geometry['nx']} "
        f"nodes={geometry['nodes']} elements={geometry.get('elements')} "
        f"dofs={geometry['dofs']} free={geometry['free_dofs']}",
        f"boundary free={boundary['free_boundary_x_terms']} "
        f"nonzero={boundary['nonzero_boundary_terms']} "
        f"zero_kept={boundary['zero_boundary_terms']} "
        f"left={boundary['left_terms']} right={boundary['right_terms']} "
        f"omitted_zero={boundary['omitted_zero_dofs']} "
        f"total_zero={boundary['total_zero_dofs']} "
        f"fixed_skipped={len(boundary['fixed_x_skipped'])} "
        f"blocks={boundary['nonempty_blocks']}/"
        f"{report['source_model']['block_count']} "
        f"block_size={report['source_model']['reduction_block']}",
    ]
    lines.extend(_format_scalar("bnorm", report["bnorm"]))
    lines.extend(_format_scalar("initial_rz", report["initial_rz"]))
    labels = _zero_term_labels(boundary.get("zero_boundary_terms_detail"))
    if labels:
        kept_zero = "; ".join(
            f"kept {label} has r=p=r*p=+0.0" for label in labels
        )
    else:
        kept_zero = "no kept zero boundary terms"
    lines.append(
        f"proof: omitted zeros are exact +0.0; {kept_zero}; "
        "all norm squares and r*p are >= +0.0; "
        "global x-dofs preserved; ordered 4096 blocks; no grid vector or operator"
    )
    for limit in report["limits"]:
        lines.append(f"limit: {limit}")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--report", type=Path, default=DEFAULT_REPORT,
        help="archived JSON report whose geometry case is read",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON",
    )
    args = parser.parse_args(argv)
    try:
        result = analyze_archive(args.report)
    except OSError as error:
        reason = error.strerror or error.__class__.__name__
        print(
            f"boundary_sums: cannot read archived report "
            f"{display_path(args.report)}: {reason}",
            file=sys.stderr,
        )
        return 2
    except (ValueError, json.JSONDecodeError) as error:
        print(f"boundary_sums: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print("\n".join(format_report(result)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
