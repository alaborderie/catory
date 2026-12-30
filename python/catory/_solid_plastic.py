"""Private parser and final-state checks for 3D solid von Mises plasticity.

Strictly enforces the `solid` binary stderr/stdout contract documented in
`solid/README.md` without modifying `results.py` or inventing fields absent
from the binary.
"""

import math
import re

from .errors import OutputError
from .results import SolidFractionRecord

_DECIMAL = re.compile(r"[+-]?([0-9]+(?:\.[0-9]+)?)(?:[eE][+-]?[0-9]+)?")
_ITERATION_RE = re.compile(
    r"^# fraction (\S+): iteration ([0-9]+) residual_norm (\S+)$")
_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+)$")
_TIMING_RE = re.compile(
    r"^timing tasks=[0-9]+ parse_ns=[0-9]+ assembly_ns=[0-9]+ supports_ns=[0-9]+ "
    r"solve_ns=[0-9]+ total_ns=[0-9]+$")
_MAX_NEWTON_ITERATIONS = 50


def _number(text, line):
    match = _DECIMAL.fullmatch(text)
    if not match:
        raise OutputError(f"invalid number in solid plastic diagnostics: {line!r}")
    value = float(text)
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in solid plastic diagnostics: {line!r}")
    if value == 0.0 and match.group(1).strip("0."):
        raise OutputError(f"number underflow in solid plastic diagnostics: {line!r}")
    return value


def parse_solid_plastic_history(stderr, expected_fractions):
    """Strictly parses per-fraction Newton diagnostics from `solid` stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` when `fractions` is omitted, repeated
    values kept as separate records). Each fraction requires consecutive
    Newton iteration traces starting at iteration 0 (`<= 50`) followed by a
    `newton iterations N accepted_residual_norm R` summary whose iteration count
    and residual match the last trace. No reaction resultants or hyperelastic
    lines are accepted because the `solid` plastic binary does not emit them.
    An optional trailing `timing ...` line is allowed once all fractions have
    been read. Any missing, truncated, extra, reordered, malformed, non-finite
    or underflowed diagnostic raises OutputError.
    """
    expected = tuple(float(value) for value in expected_fractions)
    if not expected:
        raise OutputError("solid plastic diagnostics require at least one fraction")
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    seen_timing = False

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected solid plastic fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"solid plastic diagnostic reports fraction {value!r} "
                f"instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in solid plastic diagnostics: {line!r}")
        if (next_iteration == 0 and summary_index == len(expected)
                and not seen_timing and _TIMING_RE.match(line)):
            seen_timing = True
            continue
        trace = _ITERATION_RE.match(line)
        summary = None if trace else _SUMMARY_RE.match(line)
        if trace is not None:
            fraction = _number(trace.group(1), line)
            check_current_fraction(fraction, line)
            try:
                iterations = int(trace.group(2))
            except ValueError:
                raise OutputError(f"invalid iteration count: {line!r}") from None
            residual = _number(trace.group(3), line)
            if iterations > _MAX_NEWTON_ITERATIONS or residual < 0.0:
                raise OutputError(f"impossible Newton diagnostic: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        if summary is None:
            raise OutputError(
                f"unexpected line in solid plastic diagnostics: {line!r}")
        fraction = _number(summary.group(1), line)
        check_current_fraction(fraction, line)
        try:
            iterations = int(summary.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(summary.group(3), line)
        if iterations > _MAX_NEWTON_ITERATIONS or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        if not next_iteration:
            raise OutputError(
                f"missing Newton trace for solid plastic model: {line!r}")
        if iterations != next_iteration - 1:
            raise OutputError(f"inconsistent iteration count: {line!r}")
        if last_residual is not None and last_residual != residual:
            raise OutputError(f"inconsistent accepted residual: {line!r}")
        records.append(SolidFractionRecord(
            fraction=fraction,
            newton_iterations=iterations,
            accepted_residual_norm=residual,
        ))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if next_iteration != 0:
        raise OutputError(
            f"truncated solid plastic diagnostics for fraction "
            f"{expected[summary_index]!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} solid plastic fraction diagnostics, "
            f"read {summary_index}")
    return tuple(records)


def check_solid_plastic_final(result, history, mesh, loads, fixed, nodal_forces):
    """Checks final solid plastic diagnostics against solver line and balance."""
    final = history[-1]
    if (result.iterations != final.newton_iterations
            or result.residual != final.accepted_residual_norm):
        raise OutputError(
            "final solid plastic fraction disagrees with the solver line: "
            f"({final.newton_iterations!r}, {final.accepted_residual_norm!r}) "
            f"instead of ({result.iterations!r}, {result.residual!r})")

    nodes = len(mesh.points)
    raw = {}
    for load in loads:
        for node, axis, value in nodal_forces(load):
            raw.setdefault((node, axis), []).append(value)
    scaled = [[0.0, 0.0, 0.0] for _ in range(nodes)]
    for (node, axis), values in raw.items():
        scaled[node][axis] = math.fsum(values) * final.fraction

    fixed_keys = set(fixed)
    forces = [[0.0, 0.0, 0.0] for _ in range(nodes)]
    total_force = [0.0, 0.0, 0.0]
    total_moment = [0.0, 0.0, 0.0]
    force_terms = [0.0, 0.0, 0.0]
    moment_terms = [0.0, 0.0, 0.0]
    for node in range(nodes):
        point = mesh.points[node]
        node_mag = [0.0, 0.0, 0.0]
        for axis in range(3):
            external = scaled[node][axis]
            if (node, axis) in fixed_keys:
                reaction = result.reaction[node][axis]
                value = reaction + external
                mag = abs(value) + abs(reaction) + abs(external)
            else:
                value = external
                mag = abs(value)
            forces[node][axis] = value
            node_mag[axis] = mag
            total_force[axis] += value
            force_terms[axis] += mag
        terms = (
            point[1] * forces[node][2], point[2] * forces[node][1],
            point[2] * forces[node][0], point[0] * forces[node][2],
            point[0] * forces[node][1], point[1] * forces[node][0],
        )
        total_moment[0] += terms[0] - terms[1]
        total_moment[1] += terms[2] - terms[3]
        total_moment[2] += terms[4] - terms[5]
        mag_terms = (
            abs(point[1]) * node_mag[2], abs(point[2]) * node_mag[1],
            abs(point[2]) * node_mag[0], abs(point[0]) * node_mag[2],
            abs(point[0]) * node_mag[1], abs(point[1]) * node_mag[0],
        )
        for axis in range(3):
            moment_terms[axis] += mag_terms[2 * axis] + mag_terms[2 * axis + 1]

    fields = (
        ("sum_fx_N", total_force[0], force_terms[0]),
        ("sum_fy_N", total_force[1], force_terms[1]),
        ("sum_fz_N", total_force[2], force_terms[2]),
        ("sum_mx_Nm", total_moment[0], moment_terms[0]),
        ("sum_my_Nm", total_moment[1], moment_terms[1]),
        ("sum_mz_Nm", total_moment[2], moment_terms[2]),
    )
    for name, computed, terms in fields:
        reported = result.equilibrium[name]
        scale = max(abs(computed), abs(reported), terms, 1e-300)
        if abs(reported - computed) > 1e-7 * scale:
            raise OutputError(
                f"solid plastic equilibrium {name} {reported!r} disagrees with "
                f"solved loads and reactions {computed!r}")
