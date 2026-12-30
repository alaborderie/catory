"""Private parser and final-state checks for 3D solid von Mises plasticity.

Strictly enforces the `solid` binary stderr/stdout contract documented in
`solid/README.md` without inventing fields absent from the binary.
"""

import math
import re

from . import _linear_balance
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


def _t4_strain(mesh, cell, index, displacement):
    """Engineering strain from displacement differences relative to vertex 0."""
    size, gradients, _ = _linear_balance._geometry(mesh, cell, index)
    origin = displacement[cell[0]]
    grad = [[sum((displacement[node][i] - origin[i]) / size * shape[j]
                 for node, shape in zip(cell[1:], gradients[1:]))
             for j in range(3)] for i in range(3)]
    return (grad[0][0], grad[1][1], grad[2][2], grad[0][1] + grad[1][0],
            grad[1][2] + grad[2][1], grad[2][0] + grad[0][2])


def _check_state(result, mesh, young, poisson, plastic, overrides):
    if young is None or poisson is None or plastic is None:
        raise OutputError("missing solid plastic material")
    if not (len(result.plastic_strain) == len(result.equivalent_plastic_strain)
            == len(mesh.cells)):
        raise OutputError("incomplete solid plastic state")
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    d_norm = abs(lam + 2 * mu) + 2 * abs(lam)
    for e, cell in enumerate(mesh.cells):
        ep = result.plastic_strain[e]
        p = result.equivalent_plastic_strain[e]
        if (len(ep) != 6 or not all(map(math.isfinite, (*ep, p)))
                or p < 0 or (p == 0 and any(ep))):
            raise OutputError(f"invalid plastic strain in element {e}")
        if abs(sum(ep[:3])) > 1e-7 * max(p, *map(abs, ep)):
            raise OutputError(f"nonzero plastic trace in element {e}")
        net = math.sqrt(2 / 3) * math.hypot(*ep, *ep[3:])
        if not math.isfinite(net) or p + 1e-7 * max(p, net, 1e-300) < net:
            raise OutputError(f"accumulated strain below net strain in element {e}")
        _linear_balance._check_vm(result, e, 3)
        sy, hardening = overrides.get(e, plastic)
        yield_now = sy + hardening * p
        if not math.isfinite(yield_now) or result.von_mises[e] > yield_now * (1 + 1e-6):
            raise OutputError(f"yield condition violated in element {e}")

        total = _t4_strain(mesh, cell, e, result.displacement)
        plastic_eng = (*ep[:3], *(2 * shear for shear in ep[3:]))
        elastic = [a - b for a, b in zip(total, plastic_eng)]
        pressure_term = lam * sum(elastic[:3])
        expected = [2 * mu * x + pressure_term for x in elastic[:3]]
        expected.extend(mu * x for x in elastic[3:])
        stress = result.stress[e]
        strain_scale = max(map(abs, total + plastic_eng))
        tol = max(1e-6 * max(yield_now, *map(abs, stress)), 1e-11 * d_norm * strain_scale)
        if not math.isfinite(tol) or any(
                not math.isfinite(b) or abs(a - b) > tol for a, b in zip(stress, expected)):
            raise OutputError(f"inconsistent elastoplastic stress in element {e}")


def check_solid_plastic_final(result, history, mesh, loads, fixed, nodal_forces, *,
                              young=None, poisson=None, plastic=None, plastic_elements=None):
    """Checks final solid plastic diagnostics against solver line and balance."""
    final = history[-1]
    if (result.iterations != final.newton_iterations
            or result.residual != final.accepted_residual_norm):
        raise OutputError(
            "final solid plastic fraction disagrees with the solver line: "
            f"({final.newton_iterations!r}, {final.accepted_residual_norm!r}) "
            f"instead of ({result.iterations!r}, {result.residual!r})")

    if result.plastic_strain or result.equivalent_plastic_strain:
        _check_state(result, mesh, young, poisson, plastic, plastic_elements or {})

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
