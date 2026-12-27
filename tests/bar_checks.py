"""Analytic oracle and output checks for ``bar L_m A_m2 E_Pa F_N n``.

Model: uniform bar of length L, section A and Young modulus E, clamped at x=0,
axial force F at x=L (positive = traction), n equal two-node elements, hence
n+1 nodes. The exact nodal solution is

    x_i = i L / n,    u_i = F x_i / (E A)

Reaction column: the nodal force residual K u - f_ext, so -F at the clamped node
and 0 at every free node.

This module computes no finite element solution. It only compares printed rows
with the closed form above.

Tolerances (IEEE binary64, eps = 2.2e-16). They require the program to print at
least 12 significant digits.

* x:        max(1e-12, 4 eps n) L. Summing h = L/n n times drifts by ~n eps.
* u:        max(1e-9, 16 eps n^2) |F L / (E A)|. The condition number of the
            clamped 1D chain grows like n^2, so this bounds the forward error of
            a backward stable solve. The 1e-9 floor leaves room for an
            iterative solver stopped near 1e-10.
* reaction: max(1e-9, 64 eps n) |F|. K u subtracts neighbouring displacements,
            which amplifies rounding by ~n.
* element force recomputed from printed u: 2 n tol_u |F|, never below
            1e-7 |F|. This is the error two displacements at the limit of tol_u
            can produce, so it catches a residual column hard-coded to zero.
* F = 0:    u and reactions are exactly zero (zero right-hand side).
"""

from __future__ import annotations

import math
import re
import sys

EPS = sys.float_info.epsilon

_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_INDEX = re.compile(r"\d+")


def tol_x(n):
    return max(1e-12, 4 * EPS * n)


def tol_u(n):
    return max(1e-9, 16 * EPS * n * n)


def tol_reaction(n):
    return max(1e-9, 64 * EPS * n)


def parse_rows(stdout):
    """Return [(index, x, u, reaction)] or raise AssertionError."""
    if not stdout.endswith("\n"):
        raise AssertionError("stdout must be non-empty and end with a newline")
    rows = []
    for number, line in enumerate(stdout[:-1].split("\n"), 1):
        fields = [field for field in line.split(" ") if field]
        if len(fields) != 4:
            raise AssertionError(f"line {number}: expected 4 fields, got {line!r}")
        if not _INDEX.fullmatch(fields[0]):
            raise AssertionError(f"line {number}: bad index {fields[0]!r}")
        for field in fields[1:]:
            if not _NUMBER.fullmatch(field) or not math.isfinite(float(field)):
                raise AssertionError(f"line {number}: not a finite number {field!r}")
        rows.append((int(fields[0]), *map(float, fields[1:])))
    return rows


def _close(actual, expected, tolerance, label):
    # "not <=" so that a NaN can never pass.
    if not abs(actual - expected) <= tolerance:
        raise AssertionError(
            f"{label}: got {actual!r}, expected {expected!r} +/- {tolerance:.3e}"
        )


def check_rows(rows, length, area, young, force, n):
    """Compare parsed rows with the analytic solution."""
    if len(rows) != n + 1:
        raise AssertionError(f"expected {n + 1} nodes, got {len(rows)}")
    # Divide one factor at a time: E*A alone may overflow or underflow.
    tip = force / young / area * length
    force_scale = abs(force)
    for i, (index, x, u, reaction) in enumerate(rows):
        if index != i:
            raise AssertionError(f"node {i}: index {index}")
        _close(x, length * (i / n), tol_x(n) * length, f"node {i} x_m")
        _close(u, tip * (i / n), tol_u(n) * abs(tip), f"node {i} u_m")
        expected = -force if i == 0 else 0.0
        _close(reaction, expected, tol_reaction(n) * force_scale, f"node {i} reaction_N")

    total = math.fsum(row[3] for row in rows)
    _close(total + force, 0.0, (n + 1) * tol_reaction(n) * force_scale, "equilibrium")

    stiffness = young / length * area * n
    element_tolerance = max(1e-7, 2 * n * tol_u(n)) * force_scale
    for e in range(n):
        axial = stiffness * (rows[e + 1][2] - rows[e][2])
        _close(axial, force, element_tolerance, f"element {e} axial force")


def check_success(result, length, area, young, force, n):
    """``result`` has returncode, stdout and stderr, like CompletedProcess."""
    if result.returncode != 0:
        raise AssertionError(
            f"exit code {result.returncode}, stderr: {result.stderr[:500]!r}"
        )
    check_rows(parse_rows(result.stdout), length, area, young, force, n)


def check_rejection(result):
    """A deliberate refusal: positive exit code, diagnostic, no data."""
    if result.returncode == 0:
        raise AssertionError(f"input accepted, stdout: {result.stdout[:200]!r}")
    if result.returncode < 0:
        raise AssertionError(f"killed by signal {-result.returncode}")
    if not result.stderr.strip():
        raise AssertionError("no diagnostic on stderr")
    if result.stdout:
        raise AssertionError(f"data on stdout despite failure: {result.stdout[:200]!r}")
