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
* element force recomputed from printed u:
            - compared to F within max(1e-7, 2 n tol_u) |F|;
            - compared to the cumulative printed residual -sum_{j<=e} r_j
              within 1e-11 (|F| + k (|u_e| + |u_{e+1}|)) + 64 eps (e+1) |F|.
              For exact nodal residuals r = K u - f, the axial force in element e
              equals -sum_{j<=e} r_j identically; only printing rounding of u
              (>= 12 digits) and floating-point summation can separate them.
              This catches oscillatory displacement corruption at large n where
              2 n tol_u |F| would otherwise exceed |F|, as well as a residual
              column hard-coded to zero.
* F = 0:    u and reactions are exactly zero (zero right-hand side).
"""

from __future__ import annotations

from fractions import Fraction
import math
import re
import sys

EPS = sys.float_info.epsilon
_PRINT_REL = 1e-11

_NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", re.ASCII)
_INDEX = re.compile(r"0|[1-9]\d{0,18}", re.ASCII)
_NONZERO_MANTISSA = re.compile(r"^[+-]?0*\.?0*[1-9]", re.ASCII)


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
        vals = []
        for field in fields[1:]:
            if not _NUMBER.fullmatch(field):
                raise AssertionError(f"line {number}: not a finite number {field!r}")
            val = float(field)
            if not math.isfinite(val):
                raise AssertionError(f"line {number}: not a finite number {field!r}")
            if val == 0.0 and _NONZERO_MANTISSA.match(field):
                raise AssertionError(f"line {number}: underflowed non-zero number {field!r}")
            vals.append(val)
        rows.append((int(fields[0]), vals[0], vals[1], vals[2]))
    return rows


def _close(actual, expected, tolerance, label):
    # "not <=" so that a NaN can never pass.
    if not (math.isfinite(actual) and math.isfinite(expected) and math.isfinite(tolerance)):
        raise AssertionError(
            f"{label}: non-finite comparison actual={actual!r}, expected={expected!r}, tol={tolerance!r}"
        )
    if not abs(actual - expected) <= tolerance:
        raise AssertionError(
            f"{label}: got {actual!r}, expected {expected!r} +/- {tolerance:.3e}"
        )


def _ldexp_checked(value, exp, label):
    if not math.isfinite(value):
        raise AssertionError(f"{label}: non-finite value {value!r}")
    try:
        scaled = math.ldexp(value, exp)
    except OverflowError:
        raise AssertionError(f"{label}: value {value!r} out of scale") from None
    if not math.isfinite(scaled):
        raise AssertionError(f"{label}: value {value!r} out of scale")
    return scaled


def _scale_fraction_pow2(value, exp):
    if exp >= 0:
        return value * (1 << exp)
    return value / (1 << (-exp))


def _check_zero_force_rows(rows, length, n):
    _, len_exp = math.frexp(length)
    len_s = math.ldexp(length, -len_exp)
    x_tol_s = tol_x(n) * len_s
    for i, (index, x, u, reaction) in enumerate(rows):
        if index != i:
            raise AssertionError(f"node {i}: index {index}")
        x_s = _ldexp_checked(x, -len_exp, f"node {i} x_m")
        _close(x_s, len_s * (i / n), x_tol_s, f"node {i} x_m (scaled 2^{len_exp})")
        _close(u, 0.0, 0.0, f"node {i} u_m")
        _close(reaction, 0.0, 0.0, f"node {i} reaction_N")


def check_rows(rows, length, area, young, force, n):
    """Compare parsed rows with the analytic solution."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise AssertionError(f"invalid element count: {n!r}")
    for name, val in (("length", length), ("area", area), ("young", young)):
        if not (isinstance(val, (int, float)) and not isinstance(val, bool)
                and math.isfinite(val) and val > 0.0):
            raise AssertionError(f"{name} must be finite and positive, got {val!r}")
    if not (isinstance(force, (int, float)) and not isinstance(force, bool)
            and math.isfinite(force)):
        raise AssertionError(f"force must be finite, got {force!r}")
    if len(rows) != n + 1:
        raise AssertionError(f"expected {n + 1} nodes, got {len(rows)}")

    length = float(length)
    area = float(area)
    young = float(young)
    force = float(force)

    if force == 0.0:
        _check_zero_force_rows(rows, length, n)
        return

    # Exact rational tip displacement and element stiffness avoid any
    # intermediate binary64 overflow or underflow when L, A, E, F span
    # extreme exponents.
    q_len = Fraction(length)
    q_area = Fraction(area)
    q_young = Fraction(young)
    q_force = Fraction(force)
    q_tip = q_force * q_len / (q_young * q_area)
    q_stiff = q_young * q_area * n / q_len

    try:
        tip = float(q_tip)
    except OverflowError:
        raise AssertionError("analytic tip displacement overflows binary64") from None
    if not math.isfinite(tip):
        raise AssertionError(f"analytic tip displacement is not finite: {tip!r}")
    if tip == 0.0:
        raise AssertionError("analytic tip displacement underflows binary64")

    _, len_exp = math.frexp(length)
    len_s = math.ldexp(length, -len_exp)
    _, u_exp = math.frexp(abs(tip))
    tip_s = math.ldexp(tip, -u_exp)
    _, f_exp = math.frexp(abs(force))
    f_s = math.ldexp(force, -f_exp)
    f_abs_s = abs(f_s)

    # Dimensionless stiffness k * 2^(u_exp - f_exp) is always in (0.5 n, 2 n).
    k_dim = float(_scale_fraction_pow2(q_stiff, u_exp - f_exp))
    if not math.isfinite(k_dim) or k_dim <= 0.0:
        raise AssertionError(f"non-finite scaled stiffness: {k_dim!r}")

    x_tol_s = tol_x(n) * len_s
    u_tol_s = tol_u(n) * abs(tip_s)
    r_tol_s = tol_reaction(n) * f_abs_s

    r_scaled = []
    u_scaled = []
    for i, (index, x, u, reaction) in enumerate(rows):
        if index != i:
            raise AssertionError(f"node {i}: index {index}")
        x_s = _ldexp_checked(x, -len_exp, f"node {i} x_m")
        u_s = _ldexp_checked(u, -u_exp, f"node {i} u_m")
        r_s = _ldexp_checked(reaction, -f_exp, f"node {i} reaction_N")
        _close(x_s, len_s * (i / n), x_tol_s, f"node {i} x_m (scaled 2^{len_exp})")
        if i == 0:
            _close(u, 0.0, 0.0, "node 0 u_m (clamped)")
        else:
            _close(u_s, tip_s * (i / n), u_tol_s, f"node {i} u_m (scaled 2^{u_exp})")
        expected_r_s = -f_s if i == 0 else 0.0
        _close(r_s, expected_r_s, r_tol_s, f"node {i} reaction_N (scaled 2^{f_exp})")
        u_scaled.append(u_s)
        r_scaled.append(r_s)

    total_s = math.fsum(r_scaled)
    _close(total_s + f_s, 0.0, (n + 1) * r_tol_s, f"equilibrium (scaled 2^{f_exp})")

    element_tol_s = max(1e-7, 2 * n * tol_u(n)) * f_abs_s
    # Neumaier compensated running sum of printed nodal residuals r_0 + ... + r_e.
    cum_r_s = 0.0
    cum_c_s = 0.0
    for e in range(n):
        r_e = r_scaled[e]
        t = cum_r_s + r_e
        if abs(cum_r_s) >= abs(r_e):
            cum_c_s += (cum_r_s - t) + r_e
        else:
            cum_c_s += (r_e - t) + cum_r_s
        cum_r_s = t

        u0_s = u_scaled[e]
        u1_s = u_scaled[e + 1]
        axial_s = k_dim * (u1_s - u0_s)
        _close(axial_s, f_s, element_tol_s, f"element {e} axial force (scaled 2^{f_exp})")

        expected_from_residuals_s = -(cum_r_s + cum_c_s)
        compat_tol_s = (
            _PRINT_REL * (f_abs_s + k_dim * (abs(u0_s) + abs(u1_s)))
            + 64 * EPS * (e + 1) * f_abs_s
        )
        _close(
            axial_s,
            expected_from_residuals_s,
            compat_tol_s,
            f"element {e} axial force vs cumulative residual (scaled 2^{f_exp})",
        )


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
