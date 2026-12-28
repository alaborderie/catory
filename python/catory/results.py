"""Strict reading of solver output, and VTU export.

Every node and element record must be present, in order, finite and for the
expected mesh. Anything else raises OutputError.
"""

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import NamedTuple

from .errors import OutputError
from .mesh import Mesh


class FractionRecord(NamedTuple):
    """One per-fraction diagnostic summary from the plane solver's stderr.

    `sum_rx_N` and `sum_fy_N` are the sums of the reaction components on the
    driven prescribed dofs (prescribed non-zero in the model before fraction
    scaling), computed like the equilibrium line.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float


class HyperelasticFractionRecord(NamedTuple):
    """Plane fraction with stored energy in J and dimensionless extrema
    of the three-dimensional determinant and thickness stretch.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    energy_J: float
    min_J: float
    max_J: float
    min_thickness: float
    max_thickness: float


class SolidFractionRecord(NamedTuple):
    """One per-fraction diagnostic summary from the linear solid solver."""

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float


class SolidHyperelasticFractionRecord(NamedTuple):
    """Solid fraction with reaction resultants, stored energy in J and the
    dimensionless extrema of the three-dimensional determinant J.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_ry_N: float
    sum_rz_N: float
    energy_J: float
    min_J: float
    max_J: float


@dataclass(frozen=True)
class FrictionNodeRecord:
    """Immutable contact diagnostic of one declared friction node at one step.

    `node` is the 0-based mesh node. `status` is `"open"`, `"stick"`,
    `"slip_pos"` or `"slip_neg"`. `normal_N` is the normal contact reaction
    `N >= 0` on the body in `+y` and `tangential_N` is the signed tangential
    effort `T` in `+x`; neither is a support reaction. `clearance_M` is
    `GAP_M + uy`, `slip_M` is the signed tangential increment `ux - ux_previous`
    (zero when open or sticking), and `dissipation_J` is `-T * slip_M` (zero
    when open or sticking). Lengths are in m, forces in N and energy in J.
    """

    node: int
    status: str
    normal_N: float
    tangential_N: float
    clearance_M: float
    slip_M: float
    dissipation_J: float

    @property
    def is_open(self):
        """True when `N = T = 0` and the node is clear of the plane."""
        return self.status == "open"

    @property
    def is_sticking(self):
        """True when the node is closed with zero tangential increment."""
        return self.status == "stick"

    @property
    def is_sliding(self):
        """True on signed sliding (`slip_pos` or `slip_neg`)."""
        return self.status in ("slip_pos", "slip_neg")


@dataclass(frozen=True)
class SolidFrictionNodeRecord:
    """Immutable 3D contact diagnostic of one declared friction node at one step.

    `node` is the 0-based mesh node. `status` is `"open"`, `"stick"` or `"slip"`.
    `normal_N` is the normal contact reaction `N >= 0` on the body in `+z`;
    `tangential_x_N` and `tangential_y_N` are the signed tangential contact
    force components on the body and `tangential_N` is their Euclidean norm.
    `clearance_M` is `GAP_M + uz`, `slip_x_M` and `slip_y_M` are the signed
    tangential displacement increments since the last accepted tangential
    reference, and `slip_M` is their Euclidean norm. Lengths are in m, forces
    in N and energy in J.
    """

    node: int
    status: str
    normal_N: float
    tangential_x_N: float
    tangential_y_N: float
    tangential_N: float
    clearance_M: float
    slip_x_M: float
    slip_y_M: float
    slip_M: float
    dissipation_J: float
    clearance_tol_M: float
    tangential_tol_M: float
    force_tol_N: float

    @property
    def is_open(self):
        """True when `N = T = 0` and the node is clear of the plane."""
        return self.status == "open"

    @property
    def is_sticking(self):
        """True when the node is closed with zero tangential increment."""
        return self.status == "stick"

    @property
    def is_sliding(self):
        """True on three-dimensional slip (`slip`)."""
        return self.status == "slip"


@dataclass(frozen=True)
class FrictionFractionRecord:
    """Immutable plane friction diagnostic of one accepted load fraction.

    `fraction` is the value asked in the model (repeated values keep separate
    records) and `step` is the 1-based position in the `fractions` sequence.
    `active_set_iterations` and `accepted_residual_norm` come from the contact
    step line. `sum_rx_N` and `sum_fy_N` are the reaction resultants on the
    driven prescribed degrees of freedom, not contact efforts; the support
    reactions are in `result.reaction` and the contact efforts `N`, `T` are in
    `nodes`. `active`, `open`, `stick` and `slip` count the nodes of each state
    (`slip` is a count of sliding nodes, not a distance). `dissipation_J` is
    the increment of this fraction, `cumulative_dissipation_J` the
    non-decreasing total, and `max_penetration_M`/`max_slip_M` are the largest
    penetration and absolute slip increment over the declared nodes. `nodes`
    holds one `FrictionNodeRecord` per declared friction node in declaration
    order.
    """

    fraction: float
    step: int
    active_set_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    active: int
    open: int
    stick: int
    slip: int
    dissipation_J: float
    cumulative_dissipation_J: float
    max_penetration_M: float
    max_slip_M: float
    nodes: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def slip_count(self):
        """Number of sliding contact nodes (`slip` is not a distance)."""
        return self.slip

    @property
    def incremental_dissipation_J(self):
        """Friction dissipation increment of this fraction, in J."""
        return self.dissipation_J


@dataclass(frozen=True)
class SolidFrictionFractionRecord:
    """Immutable 3D friction diagnostic of one accepted load fraction.

    `sum_rx_N`, `sum_ry_N` and `sum_rz_N` are the reaction resultants on the
    driven prescribed degrees of freedom, not contact efforts. `active`, `open`,
    `stick` and `slip` count the nodes of each state. `dissipation_J` is the
    increment of this fraction, `cumulative_dissipation_J` the non-decreasing
    total, and `max_penetration_M`/`max_slip_M` are the largest penetration and
    Euclidean slip increment over the declared nodes. `sum_fx_N` through
    `sum_mz_Nm` are the force and moment balance resultants of this step.
    `nodes` holds one `SolidFrictionNodeRecord` per declared friction node in
    declaration order.
    """

    fraction: float
    step: int
    active_set_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_ry_N: float
    sum_rz_N: float
    active: int
    open: int
    stick: int
    slip: int
    dissipation_J: float
    cumulative_dissipation_J: float
    max_penetration_M: float
    max_slip_M: float
    sum_fx_N: float
    sum_fy_N: float
    sum_fz_N: float
    sum_mx_Nm: float
    sum_my_Nm: float
    sum_mz_Nm: float
    nodes: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def slip_count(self):
        """Number of sliding contact nodes (`slip` is not a distance)."""
        return self.slip

    @property
    def incremental_dissipation_J(self):
        """Friction dissipation increment of this fraction, in J."""
        return self.dissipation_J


@dataclass
class MechanicalResult:
    """Indexed like the mesh. Vectors have 2 (plane) or 3 (solid) components."""

    mesh: Mesh
    displacement: list  # m, per node
    reaction: list  # N, per node: K u - f, the support reaction on fixed components
    stress: list  # Pa, per cell: (sxx, syy, sxy) or (sxx, syy, szz, sxy, syz, szx);
    # plane hyperelastic stresses are plane-stress Cauchy stresses
    von_mises: list  # Pa, per cell
    iterations: int
    residual: float  # relative, recomputed by the solver
    equilibrium: dict  # resultant and moment of loads plus reactions, e.g. sum_fx_N
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # storage of the LDLt factor, 0 with "cg"
    fraction_history: tuple = ()  # One immutable record per load fraction
    plastic_strain: list = field(default_factory=list)  # per cell (ep_xx, ep_yy, ep_xy), tensor components
    equivalent_plastic_strain: list = field(default_factory=list)  # per cell p = sqrt(2/3 ep:ep)

    @property
    def fractions(self):
        """Alias of `fraction_history`."""
        return self.fraction_history

    def write_vtu(self, path):
        """VTK XML unstructured grid for ParaView."""
        stress = self.stress
        if self.mesh.dim == 2:  # plane stress: szz = syz = sxz = 0
            stress = [(sxx, syy, 0.0, sxy, 0.0, 0.0) for sxx, syy, sxy in stress]
        cell_data = [("stress_Pa", stress, ("XX", "YY", "ZZ", "XY", "YZ", "XZ"))]
        if self.plastic_strain:
            plastic = [(exx, eyy, -(exx + eyy), exy, 0.0, 0.0)
                       for exx, eyy, exy in self.plastic_strain]
            cell_data += [
                ("plastic_strain", plastic, ("XX", "YY", "ZZ", "XY", "YZ", "XZ")),
                ("equivalent_plastic_strain",
                 [(p,) for p in self.equivalent_plastic_strain], None),
            ]
        cell_data.append(("von_mises_Pa", [(v,) for v in self.von_mises], None))
        _write_vtu(path, self.mesh,
                   [("displacement_m", _pad(self.displacement), "XYZ"),
                    ("reaction_N", _pad(self.reaction), "XYZ")],
                   cell_data)

@dataclass
class ThermalResult:
    """Indexed like the mesh."""

    mesh: Mesh
    temperature: list  # in `temperature_unit`, per node
    reaction: list  # W, per node: heat supplied by the support (near 0 on free nodes)
    flux: list  # W/m2, per cell: q = -k grad T
    temperature_unit: str
    iterations: int
    residual: float
    energy: dict  # source_W, boundary_flux_W, reaction_W, imbalance_W
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # largest LDLt factor among the systems solved, 0 with "cg"

    def write_vtu(self, path):
        """VTK XML unstructured grid for ParaView."""
        _write_vtu(path, self.mesh,
                   [(f"temperature_{self.temperature_unit}", [(t,) for t in self.temperature], None),
                    ("reaction_W", [(r,) for r in self.reaction], None)],
                   [("heat_flux_W_m2", _pad(self.flux), "XYZ")])


_ITERATION_RE = re.compile(
    r"^# fraction (\S+): iteration ([0-9]+) residual_norm (\S+)$")
_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) "
    r"sum_rx_N (\S+) sum_fy_N (\S+)$")
_HYPERELASTIC_RE = re.compile(
    r"^# fraction (\S+): hyperelastic energy_J (\S+) min_J (\S+) "
    r"max_J (\S+) min_thickness (\S+) max_thickness (\S+)$")
_SOLID_HYPER_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_ry_N (\S+) "
    r"sum_rz_N (\S+)$")
_SOLID_HYPER_STATE_RE = re.compile(
    r"^# fraction (\S+): hyperelastic energy_J (\S+) min_J (\S+) max_J (\S+)$")
_SOLID_LINEAR_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+)$")
_FRICTION_NODE_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) node ([0-9]+) "
    r"status (\S+) normal_N (\S+) tangential_N (\S+) clearance_M (\S+) "
    r"slip_M (\S+) dissipation_J (\S+) clearance_tol_M (\S+)$")
_FRICTION_CONTACT_RE = re.compile(
    r"^# fraction (\S+): contact step ([0-9]+) active_set_iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_fy_N (\S+)$")
_FRICTION_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) active ([0-9]+) "
    r"open ([0-9]+) stick ([0-9]+) slip ([0-9]+) dissipation_J (\S+) "
    r"cumulative_dissipation_J (\S+) max_penetration_M (\S+) max_slip_M (\S+)$")
_SOLID_FRICTION_NODE_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) node ([0-9]+) "
    r"status (\S+) normal_N (\S+) tangential_x_N (\S+) "
    r"tangential_y_N (\S+) tangential_N (\S+) clearance_M (\S+) "
    r"slip_x_M (\S+) slip_y_M (\S+) slip_M (\S+) dissipation_J (\S+) "
    r"clearance_tol_M (\S+) tangential_tol_M (\S+) force_tol_N (\S+)$")
_SOLID_CONTACT_RE = re.compile(
    r"^# fraction (\S+): contact step ([0-9]+) active_set_iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_ry_N (\S+) "
    r"sum_rz_N (\S+)$")
_SOLID_FRICTION_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) active ([0-9]+) "
    r"open ([0-9]+) stick ([0-9]+) slip ([0-9]+) dissipation_J (\S+) "
    r"cumulative_dissipation_J (\S+) max_penetration_M (\S+) "
    r"max_slip_M (\S+) sum_fx_N (\S+) sum_fy_N (\S+) sum_fz_N (\S+) "
    r"sum_mx_Nm (\S+) sum_my_Nm (\S+) sum_mz_Nm (\S+)$")
_FRICTION_STATUSES = ("open", "stick", "slip_pos", "slip_neg")
_SOLID_FRICTION_STATUSES = ("open", "stick", "slip")
_FRICTION_REL = 1e-8
_TIMING_RE = re.compile(
    r"^timing tasks=[0-9]+ parse_ns=[0-9]+ assembly_ns=[0-9]+ supports_ns=[0-9]+ "
    r"solve_ns=[0-9]+ total_ns=[0-9]+$")


_DECIMAL = re.compile(r"[+-]?([0-9]+(?:\.[0-9]+)?)(?:[eE][+-]?[0-9]+)?")


def _number(text, line):
    match = _DECIMAL.fullmatch(text)
    if not match:
        raise OutputError(f"invalid number in solver output: {line!r}")
    value = float(text)
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in solver output: {line!r}")
    if value == 0.0 and match.group(1).strip("0."):
        raise OutputError(f"number underflow in solver output: {line!r}")
    return value


def parse_fraction_history(stderr, expected_fractions, *, plastic,
                           hyperelastic=False, auxetic=False):
    """Strictly parses per-fraction diagnostics from the plane solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a plastic or hyperelastic model without
    `fractions`, empty for a linear model without `fractions`). Every expected
    summary line must be present, in order, with the reaction resultants; a
    hyperelastic model also requires the matching `hyperelastic ...` state line
    immediately after each summary. Newton traces are required for nonlinear
    paths, including iteration zero when no correction is needed. Repeated
    fraction values stay separate records. Any missing, extra, reordered,
    malformed, non-finite or underflowed value raises OutputError instead of
    inventing data.
    """
    expected = tuple(float(value) for value in expected_fractions)
    nonlinear = bool(plastic or hyperelastic)
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    pending = None

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"fraction diagnostic reports {value!r} instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in fraction diagnostics: {line!r}")
        if pending is None and _TIMING_RE.match(line):
            continue
        hyper = _HYPERELASTIC_RE.match(line)
        trace = None if hyper else _ITERATION_RE.match(line)
        summary = None if hyper or trace else _SUMMARY_RE.match(line)
        match = hyper or trace or summary
        if not match:
            raise OutputError(f"unexpected line in fraction diagnostics: {line!r}")
        if hyper:
            if not hyperelastic:
                raise OutputError(f"unexpected hyperelastic diagnostic: {line!r}")
            if pending is None:
                raise OutputError(
                    f"unexpected hyperelastic diagnostic without a fraction summary: {line!r}")
            hyper_fraction = _number(match.group(1), line)
            if hyper_fraction != pending["fraction"]:
                raise OutputError(
                    f"hyperelastic diagnostic reports fraction {hyper_fraction!r} "
                    f"instead of {pending['fraction']!r}: {line!r}")
            energy, min_j, max_j, min_t, max_t = (
                _number(match.group(index), line) for index in range(2, 7))
            # Negative lambda permits signed stored energy on the
            # stable thickness branch under biaxial compression.
            if ((energy < 0.0 and not auxetic) or min_j <= 0.0 or max_j <= 0.0
                    or min_t <= 0.0 or max_t <= 0.0
                    or min_j > max_j or min_t > max_t):
                raise OutputError(f"invalid hyperelastic diagnostic: {line!r}")
            records.append(HyperelasticFractionRecord(
                **pending, energy_J=energy, min_J=min_j, max_J=max_j,
                min_thickness=min_t, max_thickness=max_t))
            pending = None
            continue
        if pending is not None:
            raise OutputError(
                f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}: {line!r}")
        fraction = _number(match.group(1), line)
        if not math.isfinite(fraction):
            raise OutputError(f"non-finite fraction in diagnostic: {line!r}")
        check_current_fraction(fraction, line)
        try:
            iterations = int(match.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(match.group(3), line)
        if iterations > 50 or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        if trace:
            if not nonlinear:
                raise OutputError(f"unexpected Newton trace for linear model: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        # Linear fractions have only a summary. Nonlinear traces start at
        # zero and end at the residual reported in the summary.
        if nonlinear and not next_iteration:
            raise OutputError(f"missing Newton trace for nonlinear model: {line!r}")
        if iterations != max(0, next_iteration - 1):
            raise OutputError(f"inconsistent iteration count: {line!r}")
        if last_residual is not None and last_residual != residual:
            raise OutputError(f"inconsistent accepted residual: {line!r}")
        base = {
            "fraction": fraction,
            "newton_iterations": iterations,
            "accepted_residual_norm": residual,
            "sum_rx_N": _number(match.group(4), line),
            "sum_fy_N": _number(match.group(5), line),
        }
        if hyperelastic:
            pending = base
        else:
            records.append(FractionRecord(**base))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if pending is not None:
        raise OutputError(
            f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} fraction diagnostics, read {summary_index}")
    return tuple(records)


def parse_solid_fraction_history(stderr, expected_fractions, *, hyperelastic,
                                 auxetic=False):
    """Strictly parses per-fraction diagnostics from the solid solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a hyperelastic model without
    `fractions`, empty for a linear model without `fractions`). A hyperelastic
    fraction requires a Newton trace starting at iteration zero, a summary
    with the three reaction resultants and the matching
    `hyperelastic energy_J ... min_J ... max_J ...` state line immediately
    after. Energy must be non-negative unless the material is auxetic.
    Determinants must be positive and ordered,
    and a zero fraction must be exactly the stress-free state. Linear
    fractions accept only a summary with zero Newton iterations. Repeated
    fraction values keep separate records. Any missing, extra, reordered,
    malformed, non-finite or underflowed diagnostic raises OutputError.
    """
    expected = tuple(float(value) for value in expected_fractions)
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    pending = None

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"fraction diagnostic reports {value!r} instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in solid fraction diagnostics: {line!r}")
        if (pending is None and next_iteration == 0
                and summary_index == len(expected) and _TIMING_RE.match(line)):
            continue
        state = _SOLID_HYPER_STATE_RE.match(line)
        trace = None if state else _ITERATION_RE.match(line)
        hyper_summary = None
        linear_summary = None
        if state is None and trace is None:
            hyper_summary = _SOLID_HYPER_SUMMARY_RE.match(line)
            if hyper_summary is None:
                linear_summary = _SOLID_LINEAR_SUMMARY_RE.match(line)
        if state is not None:
            if not hyperelastic:
                raise OutputError(f"unexpected solid hyperelastic diagnostic: {line!r}")
            if pending is None:
                raise OutputError(
                    f"unexpected hyperelastic diagnostic without a fraction summary: {line!r}")
            state_fraction = _number(state.group(1), line)
            if state_fraction != pending["fraction"]:
                raise OutputError(
                    f"hyperelastic diagnostic reports fraction {state_fraction!r} "
                    f"instead of {pending['fraction']!r}: {line!r}")
            energy, min_j, max_j = (
                _number(state.group(index), line) for index in range(2, 5))
            if (energy < 0.0 and not auxetic) or min_j <= 0.0 or min_j > max_j:
                raise OutputError(f"invalid solid hyperelastic state: {line!r}")
            if pending["fraction"] == 0.0:
                if (pending["newton_iterations"] != 0
                        or pending["accepted_residual_norm"] != 0.0
                        or pending["sum_rx_N"] != 0.0
                        or pending["sum_ry_N"] != 0.0
                        or pending["sum_rz_N"] != 0.0
                        or energy != 0.0 or min_j != 1.0 or max_j != 1.0):
                    raise OutputError(
                        f"zero fraction must report the stress-free state: {line!r}")
            records.append(SolidHyperelasticFractionRecord(
                **pending, energy_J=energy, min_J=min_j, max_J=max_j))
            pending = None
            continue
        if pending is not None:
            raise OutputError(
                f"missing solid hyperelastic state for fraction "
                f"{pending['fraction']!r}: {line!r}")
        if trace is not None:
            if not hyperelastic:
                raise OutputError(
                    f"unexpected Newton trace for linear solid model: {line!r}")
            fraction = _number(trace.group(1), line)
            check_current_fraction(fraction, line)
            try:
                iterations = int(trace.group(2))
            except ValueError:
                raise OutputError(f"invalid iteration count: {line!r}") from None
            residual = _number(trace.group(3), line)
            if iterations > 50 or residual < 0.0:
                raise OutputError(f"impossible Newton diagnostic: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        if hyper_summary is not None:
            if not hyperelastic:
                raise OutputError(
                    f"unexpected solid hyperelastic summary for linear model: {line!r}")
            match = hyper_summary
            fraction = _number(match.group(1), line)
            if not math.isfinite(fraction):
                raise OutputError(f"non-finite fraction in diagnostic: {line!r}")
            check_current_fraction(fraction, line)
            try:
                iterations = int(match.group(2))
            except ValueError:
                raise OutputError(f"invalid iteration count: {line!r}") from None
            residual = _number(match.group(3), line)
            if iterations > 50 or residual < 0.0:
                raise OutputError(f"impossible Newton diagnostic: {line!r}")
            if not next_iteration:
                raise OutputError(f"missing Newton trace for hyperelastic model: {line!r}")
            if iterations != next_iteration - 1:
                raise OutputError(f"inconsistent iteration count: {line!r}")
            if last_residual is not None and last_residual != residual:
                raise OutputError(f"inconsistent accepted residual: {line!r}")
            pending = {
                "fraction": fraction,
                "newton_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(match.group(4), line),
                "sum_ry_N": _number(match.group(5), line),
                "sum_rz_N": _number(match.group(6), line),
            }
            summary_index += 1
            next_iteration = 0
            last_residual = None
            continue
        if linear_summary is None:
            raise OutputError(f"unexpected line in solid fraction diagnostics: {line!r}")
        if hyperelastic:
            raise OutputError(
                f"missing reaction resultants in solid hyperelastic summary: {line!r}")
        fraction = _number(linear_summary.group(1), line)
        check_current_fraction(fraction, line)
        try:
            iterations = int(linear_summary.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(linear_summary.group(3), line)
        if iterations != 0 or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        records.append(SolidFractionRecord(
            fraction=fraction, newton_iterations=iterations,
            accepted_residual_norm=residual))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if pending is not None:
        raise OutputError(
            f"missing solid hyperelastic state for fraction {pending['fraction']!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} solid fraction diagnostics, read {summary_index}")
    return tuple(records)


def parse_friction_history(stderr, expected_fractions, frictions, *,
                           displacement=None, expected_final_reactions=None):
    """Strictly parses nodal friction diagnostics from the plane solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a friction model without `fractions`),
    repeated values included. `frictions` is the ordered declaration sequence
    of `(node, gap_M, mu)` with 0-based node indices. Every step requires the
    node lines in declaration order, then the contact summary, then the
    friction summary. Missing, extra, reordered, malformed, non-finite or
    underflowed lines, wrong fractions, step numbers or node ids, statuses or
    signs outside the Coulomb conditions, inconsistent counts, node and
    cumulative dissipation, or a final clearance disagreeing with the solved
    displacement raise OutputError. When provided, `displacement` is the final
    stdout displacement and `expected_final_reactions` is `(sum_rx, sum_fy,
    scale)` recomputed from the final stdout support reactions.
    """
    expected = tuple(float(value) for value in expected_fractions)
    specs = tuple((int(node), float(gap), float(mu))
                  for node, gap, mu in frictions)
    if not specs:
        raise OutputError("friction diagnostics require at least one friction node")
    records = []
    step_index = 0
    node_index = 0
    partial_nodes = []
    contact = None
    cumulative_previous = 0.0
    max_active = 64 + 4 * len(specs)

    def check_step(line, fraction_text, step_text):
        if step_index >= len(expected):
            raise OutputError(f"unexpected friction diagnostic: {line!r}")
        fraction = _number(fraction_text, line)
        want = expected[step_index]
        if fraction != want:
            raise OutputError(
                f"friction diagnostic reports fraction {fraction!r} instead of {want!r}: {line!r}")
        step = int(step_text)
        if step != step_index + 1:
            raise OutputError(
                f"friction diagnostic reports step {step} instead of {step_index + 1}: {line!r}")
        return fraction, step

    def close(got, want, label, line):
        scale = max(abs(got), abs(want), 1e-300)
        if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * scale:
            raise OutputError(
                f"inconsistent friction {label} ({got!r} instead of {want!r}): {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in friction diagnostics: {line!r}")
        if _TIMING_RE.match(line):
            if partial_nodes or contact is not None:
                raise OutputError(f"timing line inside a friction step: {line!r}")
            continue
        node_match = _FRICTION_NODE_RE.match(line)
        if node_match:
            if contact is not None:
                raise OutputError(f"friction node line after the contact summary: {line!r}")
            if node_index >= len(specs):
                raise OutputError(f"extra friction node line for step {step_index + 1}: {line!r}")
            check_step(line, node_match.group(1), node_match.group(2))
            node_id = int(node_match.group(3))
            spec_node, gap, mu = specs[node_index]
            if node_id != spec_node + 1:
                raise OutputError(
                    f"friction diagnostic reports node {node_id} instead of {spec_node + 1}: {line!r}")
            status = node_match.group(4)
            if status not in _FRICTION_STATUSES:
                raise OutputError(f"unknown friction status in solver output: {line!r}")
            normal, tangential, clearance, slip, dissipation = (
                _number(node_match.group(index), line) for index in range(5, 10))
            tolerance = _number(node_match.group(10), line)
            if (tolerance < 0.0 or clearance < -tolerance
                    or (status != "open" and clearance > tolerance)):
                raise OutputError(f"clearance incompatible with contact status: {line!r}")
            if normal < 0.0:
                raise OutputError(f"negative normal contact reaction: {line!r}")
            if status == "open":
                if (normal != 0.0 or tangential != 0.0
                        or slip != 0.0 or dissipation != 0.0):
                    raise OutputError(f"open contact with non-zero force, slip or dissipation: {line!r}")
            elif status == "stick":
                if slip != 0.0 or dissipation != 0.0:
                    raise OutputError(f"sticking contact with non-zero slip or dissipation: {line!r}")
                limit = mu * normal
                if abs(tangential) > limit + _FRICTION_REL * max(
                        abs(tangential), limit, 1e-300):
                    raise OutputError(f"sticking force outside the Coulomb cone: {line!r}")
            else:
                direction = 1 if status == "slip_pos" else -1
                if direction * slip <= 0.0:
                    raise OutputError(f"sliding direction disagrees with increment: {line!r}")
                close(tangential, -direction * mu * normal,
                      f"sliding force of node {spec_node + 1}", line)
            if dissipation < 0.0:
                raise OutputError(f"negative node friction dissipation: {line!r}")
            raw = -tangential * slip
            close(dissipation, raw, f"dissipation of node {spec_node + 1}", line)
            partial_nodes.append(FrictionNodeRecord(
                node=spec_node, status=status, normal_N=normal,
                tangential_N=tangential, clearance_M=clearance,
                slip_M=slip, dissipation_J=dissipation))
            node_index += 1
            continue
        contact_match = _FRICTION_CONTACT_RE.match(line)
        if contact_match:
            if contact is not None:
                raise OutputError(f"repeated contact summary in friction diagnostics: {line!r}")
            if node_index != len(specs):
                raise OutputError(f"contact summary before all friction node lines: {line!r}")
            check_step(line, contact_match.group(1), contact_match.group(2))
            iterations = int(contact_match.group(3))
            if not 1 <= iterations <= max_active:
                raise OutputError(f"impossible active-set iteration count: {line!r}")
            residual = _number(contact_match.group(4), line)
            if residual < 0.0:
                raise OutputError(f"negative contact residual norm: {line!r}")
            contact = {
                "active_set_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(contact_match.group(5), line),
                "sum_fy_N": _number(contact_match.group(6), line),
            }
            continue
        summary_match = _FRICTION_SUMMARY_RE.match(line)
        if summary_match:
            if contact is None:
                raise OutputError(f"friction summary without contact summary: {line!r}")
            check_step(line, summary_match.group(1), summary_match.group(2))
            active, open_count, stick, slip_count = (
                int(summary_match.group(index)) for index in range(3, 7))
            dissipation, cumulative, max_penetration, max_slip = (
                _number(summary_match.group(index), line) for index in range(7, 11))
            statuses = [record.status for record in partial_nodes]
            if (active + open_count != len(specs)
                    or stick + slip_count != active
                    or open_count != statuses.count("open")
                    or stick != statuses.count("stick")
                    or slip_count != sum(status in ("slip_pos", "slip_neg")
                                         for status in statuses)
                    or active != len(specs) - open_count):
                raise OutputError(f"inconsistent friction status counts: {line!r}")
            if dissipation < 0.0 or cumulative < 0.0:
                raise OutputError(f"negative dissipation in friction summary: {line!r}")
            if max_penetration < 0.0 or max_slip < 0.0:
                raise OutputError(f"negative maximum penetration or slip: {line!r}")
            node_dissipation = 0.0
            node_penetration = 0.0
            node_slip = 0.0
            for record in partial_nodes:
                node_dissipation += record.dissipation_J
                if record.clearance_M < 0.0:
                    node_penetration = max(node_penetration, -record.clearance_M)
                node_slip = max(node_slip, abs(record.slip_M))
            close(dissipation, node_dissipation, "step dissipation", line)
            close(cumulative, cumulative_previous + dissipation,
                  "cumulative dissipation", line)
            close(max_penetration, node_penetration, "maximum penetration", line)
            close(max_slip, node_slip, "maximum slip", line)
            if step_index == len(expected) - 1 and displacement is not None:
                for record, (node, gap, _) in zip(partial_nodes, specs):
                    if node >= len(displacement):
                        raise OutputError(
                            f"friction diagnostic names node {node + 1} outside the mesh: {line!r}")
                    expected_clearance = gap + displacement[node][1]
                    close(record.clearance_M, expected_clearance,
                          f"clearance of node {node + 1}", line)
            fraction = expected[step_index]
            records.append(FrictionFractionRecord(
                fraction=fraction, step=step_index + 1,
                active=active, open=open_count, stick=stick, slip=slip_count,
                dissipation_J=dissipation,
                cumulative_dissipation_J=cumulative,
                max_penetration_M=max_penetration, max_slip_M=max_slip,
                nodes=tuple(partial_nodes), **contact))
            cumulative_previous = cumulative
            step_index += 1
            node_index = 0
            partial_nodes = []
            contact = None
            continue
        raise OutputError(f"unexpected line in friction diagnostics: {line!r}")

    if contact is not None or partial_nodes:
        raise OutputError("incomplete friction diagnostic for the last fraction")
    if step_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} friction steps, read {step_index}")
    if expected_final_reactions is not None and records:
        want_rx, want_fy, scale = expected_final_reactions
        scale = max(abs(want_rx), abs(want_fy), abs(scale), 1e-300)
        last = records[-1]
        if (abs(last.sum_rx_N - want_rx) > _FRICTION_REL * scale
                or abs(last.sum_fy_N - want_fy) > _FRICTION_REL * scale):
            raise OutputError(
                "final friction reaction resultants disagree with the solved reactions: "
                f"got ({last.sum_rx_N!r}, {last.sum_fy_N!r}) instead of "
                f"({want_rx!r}, {want_fy!r})")
    return tuple(records)


def parse_solid_friction_history(
        stderr, expected_fractions, frictions, *, displacement=None,
        expected_final_reactions=None, expected_final_balance=None):
    """Strictly parses 3D nodal friction diagnostics from the solid solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a friction model without `fractions`),
    repeated values included. `frictions` is the ordered declaration sequence
    of `(node, gap_M, mu)` with 0-based node indices. Every step requires the
    node lines in declaration order, then the contact summary, then the
    friction summary. Missing, extra, reordered, malformed, non-finite or
    underflowed lines, wrong fractions, step numbers or node ids, statuses,
    Euclidean tangential and slip norms, Coulomb disk and vector opposition
    laws, dissipation signs, counts, node and cumulative dissipation, maximum
    penetration and slip, or a final clearance disagreeing with the solved
    displacement raise OutputError. When provided, `displacement` is the final
    stdout displacement, `expected_final_reactions` is `(sum_rx, sum_ry,
    sum_rz, scale)` recomputed from the final stdout support reactions and
    `expected_final_balance` maps each summary balance field to `(value,
    scale)`.
    """
    expected = tuple(float(value) for value in expected_fractions)
    specs = tuple((int(node), float(gap), float(mu))
                  for node, gap, mu in frictions)
    if not specs:
        raise OutputError("friction diagnostics require at least one friction node")
    records = []
    step_index = 0
    node_index = 0
    partial_nodes = []
    contact = None
    cumulative_previous = 0.0
    max_active = 64 + 6 * len(specs)

    def check_step(line, fraction_text, step_text):
        if step_index >= len(expected):
            raise OutputError(f"unexpected friction diagnostic: {line!r}")
        fraction = _number(fraction_text, line)
        want = expected[step_index]
        if fraction != want:
            raise OutputError(
                f"friction diagnostic reports fraction {fraction!r} instead of {want!r}: {line!r}")
        step = int(step_text)
        if step != step_index + 1:
            raise OutputError(
                f"friction diagnostic reports step {step} instead of {step_index + 1}: {line!r}")
        return fraction, step

    def close(got, want, label, line, scale=None):
        size = max(abs(got), abs(want),
                   1e-300 if scale is None else abs(scale))
        if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * size:
            raise OutputError(
                f"inconsistent friction {label} ({got!r} instead of {want!r}): {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in 3D friction diagnostics: {line!r}")
        if _TIMING_RE.match(line):
            if partial_nodes or contact is not None:
                raise OutputError(f"timing line inside a 3D friction step: {line!r}")
            continue
        node_match = _SOLID_FRICTION_NODE_RE.match(line)
        if node_match:
            if contact is not None:
                raise OutputError(f"friction node line after the contact summary: {line!r}")
            if node_index >= len(specs):
                raise OutputError(f"extra friction node line for step {step_index + 1}: {line!r}")
            check_step(line, node_match.group(1), node_match.group(2))
            node_id = int(node_match.group(3))
            spec_node, gap, mu = specs[node_index]
            if node_id != spec_node + 1:
                raise OutputError(
                    f"friction diagnostic reports node {node_id} instead of {spec_node + 1}: {line!r}")
            status = node_match.group(4)
            if status not in _SOLID_FRICTION_STATUSES:
                raise OutputError(f"unknown 3D friction status in solver output: {line!r}")
            values = [_number(node_match.group(index), line)
                      for index in range(5, 17)]
            (normal, tx, ty, tangential, clearance, slip_x, slip_y, slip,
             dissipation, clearance_tol, tangential_tol, force_tol) = values
            if clearance_tol < 0.0 or tangential_tol < 0.0 or force_tol < 0.0:
                raise OutputError(f"negative friction tolerance: {line!r}")
            if (clearance < -clearance_tol
                    or (status != "open" and abs(clearance) > clearance_tol)):
                raise OutputError(f"clearance incompatible with 3D contact status: {line!r}")
            if normal < 0.0:
                raise OutputError(f"negative normal contact reaction: {line!r}")
            tangent_norm = math.hypot(tx, ty)
            slip_norm = math.hypot(slip_x, slip_y)
            close(tangential, tangent_norm, "tangential norm", line)
            close(slip, slip_norm, "slip norm", line)
            force_scale = max(abs(normal), mu * max(normal, 0.0),
                              abs(tangential), abs(tx), abs(ty), 1e-300)
            if status == "open":
                if (normal != 0.0 or tx != 0.0 or ty != 0.0
                        or tangential != 0.0 or slip_x != 0.0
                        or slip_y != 0.0 or slip != 0.0
                        or dissipation != 0.0):
                    raise OutputError(
                        f"open 3D contact with non-zero force, slip or dissipation: {line!r}")
            elif status == "stick":
                if (slip_x != 0.0 or slip_y != 0.0 or slip != 0.0
                        or dissipation != 0.0):
                    raise OutputError(
                        f"sticking 3D contact with non-zero slip or dissipation: {line!r}")
                limit = mu * normal
                if tangential > limit + _FRICTION_REL * max(
                        abs(tangential), limit, abs(normal), 1e-300):
                    raise OutputError(
                        f"sticking 3D force outside the Euclidean Coulomb disk: {line!r}")
            else:
                if slip <= 0.0:
                    raise OutputError(
                        f"sliding 3D contact with non-positive slip magnitude: {line!r}")
                dir_x, dir_y = slip_x / slip, slip_y / slip
                close(tx, -mu * normal * dir_x,
                      f"vector opposition of node {spec_node + 1} x", line,
                      force_scale)
                close(ty, -mu * normal * dir_y,
                      f"vector opposition of node {spec_node + 1} y", line,
                      force_scale)
            if dissipation < 0.0:
                raise OutputError(f"negative 3D node friction dissipation: {line!r}")
            raw = -(tx * slip_x + ty * slip_y)
            close(dissipation, raw, f"dissipation of node {spec_node + 1}", line)
            partial_nodes.append(SolidFrictionNodeRecord(
                node=spec_node, status=status, normal_N=normal,
                tangential_x_N=tx, tangential_y_N=ty, tangential_N=tangential,
                clearance_M=clearance, slip_x_M=slip_x, slip_y_M=slip_y,
                slip_M=slip, dissipation_J=dissipation,
                clearance_tol_M=clearance_tol,
                tangential_tol_M=tangential_tol, force_tol_N=force_tol))
            node_index += 1
            continue
        contact_match = _SOLID_CONTACT_RE.match(line)
        if contact_match:
            if contact is not None:
                raise OutputError(f"repeated contact summary in 3D friction diagnostics: {line!r}")
            if node_index != len(specs):
                raise OutputError(f"contact summary before all friction node lines: {line!r}")
            check_step(line, contact_match.group(1), contact_match.group(2))
            iterations = int(contact_match.group(3))
            if not 1 <= iterations <= max_active:
                raise OutputError(f"impossible 3D active-set iteration count: {line!r}")
            residual = _number(contact_match.group(4), line)
            if residual < 0.0:
                raise OutputError(f"negative 3D contact residual norm: {line!r}")
            contact = {
                "active_set_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(contact_match.group(5), line),
                "sum_ry_N": _number(contact_match.group(6), line),
                "sum_rz_N": _number(contact_match.group(7), line),
            }
            continue
        summary_match = _SOLID_FRICTION_SUMMARY_RE.match(line)
        if summary_match:
            if contact is None:
                raise OutputError(f"3D friction summary without contact summary: {line!r}")
            check_step(line, summary_match.group(1), summary_match.group(2))
            active, open_count, stick, slip_count = (
                int(summary_match.group(index)) for index in range(3, 7))
            numbers = [_number(summary_match.group(index), line)
                       for index in range(7, 17)]
            (dissipation, cumulative, max_penetration, max_slip,
             sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz) = numbers[:10]
            statuses = [record.status for record in partial_nodes]
            if (active + open_count != len(specs)
                    or stick + slip_count != active
                    or open_count != statuses.count("open")
                    or stick != statuses.count("stick")
                    or slip_count != statuses.count("slip")
                    or active != len(specs) - open_count):
                raise OutputError(f"inconsistent 3D friction status counts: {line!r}")
            if dissipation < 0.0 or cumulative < 0.0:
                raise OutputError(f"negative dissipation in 3D friction summary: {line!r}")
            if max_penetration < 0.0 or max_slip < 0.0:
                raise OutputError(f"negative maximum penetration or slip: {line!r}")
            node_dissipation = 0.0
            node_penetration = 0.0
            node_slip = 0.0
            for record in partial_nodes:
                node_dissipation += record.dissipation_J
                if record.clearance_M < 0.0:
                    node_penetration = max(node_penetration, -record.clearance_M)
                node_slip = max(node_slip, record.slip_M)
            close(dissipation, node_dissipation, "step dissipation", line)
            close(cumulative, cumulative_previous + dissipation,
                  "cumulative dissipation", line)
            close(max_penetration, node_penetration, "maximum penetration", line)
            close(max_slip, node_slip, "maximum slip", line)
            if step_index == len(expected) - 1 and displacement is not None:
                for record, (node, gap, _) in zip(partial_nodes, specs):
                    if node >= len(displacement):
                        raise OutputError(
                            f"3D friction diagnostic names node {node + 1} outside the mesh: {line!r}")
                    expected_clearance = gap + displacement[node][2]
                    close(record.clearance_M, expected_clearance,
                          f"clearance of node {node + 1}", line)
            fraction = expected[step_index]
            records.append(SolidFrictionFractionRecord(
                fraction=fraction, step=step_index + 1,
                active=active, open=open_count, stick=stick, slip=slip_count,
                dissipation_J=dissipation,
                cumulative_dissipation_J=cumulative,
                max_penetration_M=max_penetration, max_slip_M=max_slip,
                sum_fx_N=sum_fx, sum_fy_N=sum_fy, sum_fz_N=sum_fz,
                sum_mx_Nm=sum_mx, sum_my_Nm=sum_my, sum_mz_Nm=sum_mz,
                nodes=tuple(partial_nodes), **contact))
            cumulative_previous = cumulative
            step_index += 1
            node_index = 0
            partial_nodes = []
            contact = None
            continue
        raise OutputError(f"unexpected line in 3D friction diagnostics: {line!r}")

    if contact is not None or partial_nodes:
        raise OutputError("incomplete 3D friction diagnostic for the last fraction")
    if step_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} 3D friction steps, read {step_index}")
    if expected_final_reactions is not None and records:
        want_rx, want_ry, want_rz, scale = expected_final_reactions
        size = max(abs(want_rx), abs(want_ry), abs(want_rz), abs(scale), 1e-300)
        last = records[-1]
        if (abs(last.sum_rx_N - want_rx) > _FRICTION_REL * size
                or abs(last.sum_ry_N - want_ry) > _FRICTION_REL * size
                or abs(last.sum_rz_N - want_rz) > _FRICTION_REL * size):
            raise OutputError(
                "final 3D friction reaction resultants disagree with the solved reactions: "
                f"got ({last.sum_rx_N!r}, {last.sum_ry_N!r}, {last.sum_rz_N!r}) instead of "
                f"({want_rx!r}, {want_ry!r}, {want_rz!r})")
    if expected_final_balance is not None and records:
        last = records[-1]
        for name, (want, scale) in expected_final_balance.items():
            got = getattr(last, name)
            size = max(abs(got), abs(want), abs(scale), 1e-300)
            if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * size:
                raise OutputError(
                    f"final 3D friction {name} {got!r} disagrees with the solved balance {want!r}")
    return tuple(records)


def _named(line, head, names):
    """Values of a `head name value ...` line holding exactly `names`, in order."""
    fields = line.split()[len(head):]
    if fields[0::2] != list(names) or len(fields) != 2 * len(names):
        raise OutputError(f"unexpected diagnostic in solver output: {line!r}")
    return {name: _number(value, line) for name, value in zip(names, fields[1::2])}


_SOLVER_LINES = {
    "cg": (("#", "solver", "cg", "jacobi"), ("iterations", "relative_residual")),
    "ldlt": (("#", "solver", "ldlt", "rcm"),
             ("iterations", "relative_residual", "factor_bytes")),
}


def _records(solver, mesh, output, method, node_values, cell_values, balance_key, balance_names):
    """Returns (node rows, cell rows, solver diagnostic, balance)."""
    if not output.startswith(f"# catory {solver}:") or not output.endswith("\n"):
        raise OutputError(f"missing or truncated output of the {solver} solver")
    rows = {"node": [], "element": []}
    widths = {"node": mesh.dim + node_values, "element": cell_values}
    diagnostic = None
    balance = None
    for line in output.splitlines():
        fields = line.split()
        if fields[:2] == ["#", "solver"]:
            if diagnostic is not None:
                raise OutputError(f"repeated solver line: {line!r}")
            named = _named(line, *_SOLVER_LINES[method])
            counts = [named["iterations"], named.get("factor_bytes", 0.0)]
            if any(v < 0 or not v.is_integer() for v in counts) or named["relative_residual"] < 0:
                raise OutputError(f"impossible solver diagnostic: {line!r}")
            diagnostic = {"iterations": int(counts[0]), "residual": named["relative_residual"],
                          "method": method, "factor_bytes": int(counts[1])}
        elif fields[:2] == ["#", balance_key]:
            if balance is not None:
                raise OutputError(f"repeated {balance_key} line: {line!r}")
            balance = _named(line, ("#", balance_key), balance_names)
        elif fields and fields[0] != "#":
            kind = fields[0]
            if kind not in rows or len(fields) != 2 + widths[kind]:
                raise OutputError(f"unexpected line in solver output: {line!r}")
            if fields[1] != str(len(rows[kind]) + 1):
                raise OutputError(f"record out of order in solver output: {line!r}")
            rows[kind].append(tuple(_number(v, line) for v in fields[2:]))
    nodes, cells = rows["node"], rows["element"]
    if len(nodes) != len(mesh.points) or len(cells) != len(mesh.cells):
        raise OutputError(f"expected {len(mesh.points)} nodes and {len(mesh.cells)} elements, "
                          f"read {len(nodes)} and {len(cells)}")
    if diagnostic is None or balance is None:
        raise OutputError(f"solver or {balance_key} line missing from the output")
    for point, row in zip(mesh.points, nodes):
        if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in zip(point, row)):
            raise OutputError(f"solver echoed coordinates {row[:mesh.dim]} for point {point}")
    return [row[mesh.dim:] for row in nodes], cells, diagnostic, balance


_EQUILIBRIUM = {
    2: ("sum_fx_N", "sum_fy_N", "sum_mz_Nm"),
    3: ("sum_fx_N", "sum_fy_N", "sum_fz_N", "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"),
}
_ENERGY = ("source_W", "boundary_flux_W", "reaction_W", "imbalance_W")


def read_mechanical(solver, mesh, output, method="cg", fraction_history=(),
                    plastic_strain=None, equivalent_plastic_strain=None):
    dim = mesh.dim
    components = 3 if dim == 2 else 6
    nodes, cells, diagnostic, balance = _records(
        solver, mesh, output, method, 2 * dim, components + 1, "equilibrium", _EQUILIBRIUM[dim])
    return MechanicalResult(
        mesh=mesh,
        displacement=[row[:dim] for row in nodes],
        reaction=[row[dim:] for row in nodes],
        stress=[row[:components] for row in cells],
        von_mises=[row[components] for row in cells],
        equilibrium=balance,
        fraction_history=tuple(fraction_history),
        plastic_strain=[] if plastic_strain is None else plastic_strain,
        equivalent_plastic_strain=([] if equivalent_plastic_strain is None
                                   else equivalent_plastic_strain),
        **diagnostic)


def read_thermal(mesh, output, temperature_unit, method="cg"):
    nodes, cells, diagnostic, balance = _records(
        "thermal", mesh, output, method, 2, mesh.dim, "energy", _ENERGY)
    return ThermalResult(
        mesh=mesh,
        temperature=[row[0] for row in nodes],
        reaction=[row[1] for row in nodes],
        flux=cells,
        temperature_unit=temperature_unit,
        energy=balance, **diagnostic)


def _pad(vectors):
    return [tuple(v) + (0.0,) * (3 - len(v)) for v in vectors]


def _array(parent, kind, name, rows, components=None):
    attributes = {"type": kind, "Name": name, "format": "ascii"}
    width = len(rows[0])
    if width > 1 and name != "connectivity":
        attributes["NumberOfComponents"] = str(width)
        for i, component in enumerate(components or ()):
            attributes[f"ComponentName{i}"] = component
    element = ET.SubElement(parent, "DataArray", attributes)
    element.text = "\n" + "\n".join(" ".join(map(repr, row)) for row in rows) + "\n"


def _write_vtu(path, mesh, point_data, cell_data):
    root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    piece = ET.SubElement(ET.SubElement(root, "UnstructuredGrid"), "Piece",
                          NumberOfPoints=str(len(mesh.points)), NumberOfCells=str(len(mesh.cells)))
    for tag, arrays in (("PointData", point_data), ("CellData", cell_data)):
        parent = ET.SubElement(piece, tag)
        for name, rows, components in arrays:
            _array(parent, "Float64", name, rows, components)
    _array(ET.SubElement(piece, "Points"), "Float64", "points", _pad(mesh.points))
    cells = ET.SubElement(piece, "Cells")
    size = mesh.dim + 1
    _array(cells, "Int64", "connectivity", mesh.cells)
    _array(cells, "Int64", "offsets", [(size * (i + 1),) for i in range(len(mesh.cells))])
    vtk_type = 5 if mesh.dim == 2 else 10  # VTK_TRIANGLE, VTK_TETRA
    _array(cells, "UInt8", "types", [(vtk_type,)] * len(mesh.cells))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
