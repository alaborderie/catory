"""One-dimensional elastic bar in series with one mode-I cohesive interface.

The Python side validates arguments, writes the documented text model, runs
the Blood `damage` binary and reads its records. All equilibrium, cohesive-law
and energy computation happens in the binary. SI units: m for lengths and
displacements, m^2 for areas, Pa for stresses and moduli, Pa/m for the initial
interface stiffness, J/m^2 for the fracture energy, N for forces, N/m for
stiffnesses, J for energies and work. Every value is immutable; a history is
returned whole and no call modifies a previous model or history.
"""

import math
import sys
from dataclasses import dataclass
from typing import Tuple

from . import _check, engine
from .chain import ChainHistory, PlasticChain
from .errors import ModelError, OutputError
from .finite_strain import FiniteStrainBar, FiniteStrainHistory

_MIN_NORMAL = sys.float_info.min
_MAX_ELEMENTS = 100000
_MAX_BISECTIONS = 200
_REL = 1e-9
_TIGHT = 1e-12
_REGIMES = ("compression", "elastic", "unloading", "softening", "rupture")


def _number(value, name):
    result = _check.number(value, name)
    if result != 0.0 and abs(result) < _MIN_NORMAL:
        raise ModelError(
            f"{name} must be zero or in the normal f64 range, got {result!r}")
    return result


def _positive(value, name):
    result = _number(value, name)
    if not result > 0.0:
        raise ModelError(f"{name} must be greater than zero, got {result!r}")
    return result


def _displacements(displacements):
    if isinstance(displacements, (str, bytes)):
        raise ModelError("displacements must be an iterable of numbers, not text")
    try:
        values = tuple(displacements)
    except TypeError:
        raise ModelError(
            f"displacements must be an iterable of numbers, got {displacements!r}") from None
    if not values:
        raise ModelError("displacements must contain at least one value")
    return tuple(_number(value, f"displacement at step {index}")
                 for index, value in enumerate(values, 1))


@dataclass(frozen=True)
class CohesiveElement:
    """One linear elastic bar element in SI units.

    `length_m > 0` (m), `area_m2 > 0` (m^2) and `young_pa > 0` (Pa). The volume
    `length_m * area_m2` must stay finite and in the normal f64 range.
    """

    length_m: float
    area_m2: float
    young_pa: float

    def __post_init__(self):
        length = _positive(self.length_m, "length_m")
        area = _positive(self.area_m2, "area_m2")
        young = _positive(self.young_pa, "young_pa")
        volume = length * area
        if not math.isfinite(volume) or not volume >= _MIN_NORMAL:
            raise ModelError(
                f"element volume length_m * area_m2 must be in the normal f64 "
                f"range, got {volume!r}")
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "young_pa", young)

    @property
    def volume_m3(self):
        """Element reference volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2

    @property
    def axial_stiffness_n_m(self):
        """Element axial stiffness E * A / L (N/m)."""
        return self.young_pa * self.area_m2 / self.length_m


@dataclass(frozen=True)
class CohesiveInterface:
    """Bilinear mode-I cohesive interface at a prescribed bar position.

    `position_m` (m) must lie strictly inside the bar; `area_m2` (m^2) is the
    interface area; `stiffness_pa_per_m` (Pa/m) is the initial traction
    stiffness K; `strength_pa` (Pa) is the peak traction; and
    `fracture_energy_j_m2` (J/m^2) is the fracture energy Gc. The bilinear law
    requires `wc = 2 Gc / strength > w0 = strength / K` and displacement-control
    stability `C_el A strength / (wc - w0) < 1`; those two conditions are
    checked by the Blood binary when the model is run.
    """

    position_m: float
    area_m2: float
    stiffness_pa_per_m: float
    strength_pa: float
    fracture_energy_j_m2: float

    def __post_init__(self):
        position = _positive(self.position_m, "position_m")
        area = _positive(self.area_m2, "area_m2")
        stiffness = _positive(self.stiffness_pa_per_m, "stiffness_pa_per_m")
        strength = _positive(self.strength_pa, "strength_pa")
        gc = _positive(self.fracture_energy_j_m2, "fracture_energy_j_m2")
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "stiffness_pa_per_m", stiffness)
        object.__setattr__(self, "strength_pa", strength)
        object.__setattr__(self, "fracture_energy_j_m2", gc)

    @property
    def x_m(self):
        """Alias for `position_m` (m)."""
        return self.position_m

    @property
    def gc_j_m2(self):
        """Alias for `fracture_energy_j_m2` (J/m^2)."""
        return self.fracture_energy_j_m2

    @property
    def peak_opening_m(self):
        """Opening at peak traction w0 = strength / K (m)."""
        return self.strength_pa / self.stiffness_pa_per_m

    @property
    def rupture_opening_m(self):
        """Opening at complete rupture wc = 2 Gc / strength (m)."""
        return 2.0 * self.fracture_energy_j_m2 / self.strength_pa


@dataclass(frozen=True)
class CohesiveBar:
    """Elastic sections in series and one cohesive interface.

    `elements` is an iterable of `CohesiveElement` or `(length_m, area_m2,
    young_pa)` triples, ordered from the fixed left end to the right end, at
    least one and at most 100000. `interface` is a `CohesiveInterface` or the
    5-tuple `(position_m, area_m2, stiffness_pa_per_m, strength_pa,
    fracture_energy_j_m2)`. If the interface lies inside an element, the binary
    splits that element into two elastic sections with the same area and
    modulus at the interface position.
    """

    elements: Tuple[CohesiveElement, ...]
    interface: CohesiveInterface

    def __post_init__(self):
        if isinstance(self.elements, (str, bytes)):
            raise ModelError("elements must be an iterable of elements, not text")
        try:
            items = tuple(self.elements)
        except TypeError:
            raise ModelError(
                f"elements must be an iterable of elements, got {self.elements!r}") from None
        if not items:
            raise ModelError("at least one element is required")
        if len(items) > _MAX_ELEMENTS:
            raise ModelError(
                f"at most {_MAX_ELEMENTS} elements are accepted, got {len(items)}")
        normalized = []
        for index, item in enumerate(items):
            if isinstance(item, CohesiveElement):
                element = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(
                        f"element {index} must be a CohesiveElement or a triple")
                try:
                    length, area, young = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"element {index} must be a CohesiveElement or "
                        "(length_m, area_m2, young_pa)") from None
                element = CohesiveElement(
                    length_m=length, area_m2=area, young_pa=young)
            normalized.append(element)
        x = 0.0
        for element in normalized:
            next_x = x + element.length_m
            if not math.isfinite(next_x):
                raise ModelError("total bar length is not finite")
            if not next_x > x:
                raise ModelError("node positions must be strictly increasing")
            x = next_x
        total_length = x

        interface = self.interface
        if not isinstance(interface, CohesiveInterface):
            if isinstance(interface, (str, bytes)):
                raise ModelError(
                    "interface must be a CohesiveInterface or a 5-tuple")
            try:
                position, area, stiffness, strength, gc = interface
            except (TypeError, ValueError):
                raise ModelError(
                    "interface must be a CohesiveInterface or a 5-tuple "
                    "(position_m, area_m2, stiffness_pa_per_m, strength_pa, "
                    "fracture_energy_j_m2)") from None
            interface = CohesiveInterface(
                position_m=position, area_m2=area,
                stiffness_pa_per_m=stiffness, strength_pa=strength,
                fracture_energy_j_m2=gc)
        if not (0.0 < interface.position_m < total_length):
            raise ModelError(
                f"interface position_m must satisfy 0 < position_m < total length "
                f"{total_length!r}, got {interface.position_m!r}")
        object.__setattr__(self, "elements", tuple(normalized))
        object.__setattr__(self, "interface", interface)

    @classmethod
    def from_plastic_chain(cls, chain, interface):
        """Builds a cohesive bar from a `PlasticChain` and an interface.

        The chain contributes only its ordered reference geometry (`length_m`,
        `area_m2` per element) and each element's elastic modulus
        `material.young_pa`. Yield stresses, hardening, plastic strains,
        accumulated plastic strain, residual stresses and any plastic history
        have no representation in this elastic-cohesive model and are not
        transferred.
        """
        if not isinstance(chain, PlasticChain):
            raise ModelError("chain must be a catory.PlasticChain")
        return cls(
            [
                CohesiveElement(
                    length_m=element.length_m,
                    area_m2=element.area_m2,
                    young_pa=element.material.young_pa)
                for element in chain.elements
            ],
            interface,
        )

    @classmethod
    def from_finite_strain_bar(cls, bar, interface):
        """Builds a cohesive bar from a `FiniteStrainBar` and an interface.

        Only the ordered reference geometry (`length_m`, `area_m2`) and each
        element's small-strain modulus `young_pa` are transferred. Stretches,
        finite-strain stresses, stored energies and any previous history are
        not transferred.
        """
        if not isinstance(bar, FiniteStrainBar):
            raise ModelError("bar must be a catory.FiniteStrainBar")
        return cls(
            [
                CohesiveElement(
                    length_m=element.length_m,
                    area_m2=element.area_m2,
                    young_pa=element.young_pa)
                for element in bar.elements
            ],
            interface,
        )

    @classmethod
    def from_finite_strain(cls, bar, interface):
        """Alias of `from_finite_strain_bar`."""
        return cls.from_finite_strain_bar(bar, interface)

    @property
    def total_length_m(self):
        """Total reference bar length in m."""
        return sum(element.length_m for element in self.elements)

    @property
    def node_positions_m(self):
        """Tuple of resolved node x coordinates (m), including two interface nodes.

        The left and right interface nodes share the same coordinate, in the
        order written by the binary: left elastic nodes, left interface node,
        right interface node, right elastic nodes.
        """
        _, _, nodes, _, _ = _geometry(self)
        return tuple(nodes)

    @property
    def interface_node_index(self):
        """0-based index of the left interface node; its right face is index + 1."""
        _, _, _, index, _ = _geometry(self)
        return index

    def to_text(self, displacements):
        """Text model read by `damage MODEL_FILE`.

        `displacements` are prescribed right-end displacements (m) at the end
        of each step. Each step is an absolute target; the initial state is
        zero displacement, zero opening, zero damage and zero energy.
        """
        values = _displacements(displacements)
        materials = []
        names = []
        for element in self.elements:
            try:
                position = materials.index(element.young_pa)
            except ValueError:
                position = len(materials)
                materials.append(element.young_pa)
            names.append(f"material_{position + 1}")
        lines = [
            f"material material_{position} {young!r}"
            for position, young in enumerate(materials, 1)
        ]
        lines.extend(
            f"element {element.length_m!r} {element.area_m2!r} {name}"
            for element, name in zip(self.elements, names))
        iface = self.interface
        lines.append(
            f"interface {iface.position_m!r} {iface.area_m2!r} "
            f"{iface.stiffness_pa_per_m!r} {iface.strength_pa!r} "
            f"{iface.fracture_energy_j_m2!r}")
        lines.extend(f"displacement {value!r}" for value in values)
        return "\n".join(lines) + "\n"

    def history(self, displacements, binary=None, workdir=None, timeout=None):
        """Runs the displacement history through the Blood `damage` binary.

        Returns an immutable `CohesiveHistory`. `displacements` prescribes the
        right-end displacement (m) at the end of every step. `binary`: path of
        the executable (default: see README). `workdir`: keep `model.txt` and
        `results.txt` there. `timeout`: seconds.
        """
        values = _displacements(displacements)
        text = self.to_text(values)
        output = engine.run("damage", text, binary=binary, workdir=workdir,
                            timeout=timeout)
        return CohesiveHistory(
            bar=self, steps=_parse_history(self, values, output))

    def replay(self, history, binary=None, workdir=None, timeout=None):
        """Replays the displacement sequence of an existing history from zero.

        `history` may be a `ChainHistory`, `FiniteStrainHistory` or
        `CohesiveHistory`. Only its ordered displacements are reused; no
        plastic, finite-strain or cohesive state is transferred. The cohesive
        run starts from the initial zero state and recomputes its own history
        maximum opening.
        """
        if not isinstance(history, (ChainHistory, FiniteStrainHistory,
                                    CohesiveHistory)):
            raise ModelError(
                "history must be a catory.ChainHistory, "
                "catory.FiniteStrainHistory or catory.CohesiveHistory")
        return self.history(history.displacements, binary=binary,
                            workdir=workdir, timeout=timeout)


@dataclass(frozen=True)
class CohesiveNodeState:
    """Immutable position, displacement and residual of one bar node."""

    index: int
    x_m: float
    displacement_m: float
    residual_n: float


@dataclass(frozen=True)
class CohesiveSectionState:
    """Immutable elastic result of one section in one step.

    `index` is 0-based and follows the resolved sections after an optional
    split at the interface. `strain` is dimensionless, `stress_pa` and
    `young_pa` are in Pa, `length_m` and coordinates are in m, `area_m2` in
    m^2, forces in N, stiffnesses in N/m and energies in J.
    """

    index: int
    x_left_m: float
    x_right_m: float
    length_m: float
    area_m2: float
    young_pa: float
    strain: float
    stress_pa: float
    force_n: float
    stiffness_n_m: float
    stored_energy_j: float

    @property
    def volume_m3(self):
        """Resolved section volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2

    @property
    def energy_j(self):
        """Alias for `stored_energy_j` (J)."""
        return self.stored_energy_j


@dataclass(frozen=True)
class CohesiveInterfaceState:
    """Immutable cohesive-interface state in one step.

    `x_m` and openings are in m, `traction_pa` in Pa, `force_n` in N,
    `damage` is dimensionless, stiffnesses in N/m, energies and dissipations
    in J and `regime` is one of `compression`, `elastic`, `unloading`,
    `softening` or `rupture`. `max_opening_m` is the historical maximum
    opening w_max retained by the irreversible law.
    """

    x_m: float
    opening_m: float
    max_opening_m: float
    traction_pa: float
    force_n: float
    damage: float
    secant_stiffness_n_m: float
    tangent_stiffness_n_m: float
    stored_energy_j: float
    step_dissipation_j: float
    cumulative_dissipation_j: float
    regime: str

    @property
    def x(self):
        """Alias for `x_m` (m)."""
        return self.x_m

    @property
    def tangent_n_m(self):
        """Alias for `tangent_stiffness_n_m` (N/m)."""
        return self.tangent_stiffness_n_m

    @property
    def energy_j(self):
        """Alias for `stored_energy_j` (J)."""
        return self.stored_energy_j


@dataclass(frozen=True)
class CohesiveStep:
    """Immutable result of one prescribed right-end displacement step.

    `number` is the 1-based step index. Displacements are in m, forces and
    residual in N, tangent stiffness in N/m, energies and work in J. `nodes`
    holds all `n + 2` nodes in order (including the two distinct interface
    nodes), `sections` all `n` resolved elastic sections in order, and
    `interface` the cohesive-interface state.
    """

    number: int
    displacement_m: float
    iterations: int
    residual_n: float
    force_n: float
    reaction_left_n: float
    opening_m: float
    damage: float
    tangent_stiffness_n_m: float
    stored_energy_j: float
    step_dissipation_j: float
    cumulative_dissipation_j: float
    exact_work_j: float
    regime: str
    nodes: Tuple[CohesiveNodeState, ...]
    sections: Tuple[CohesiveSectionState, ...]
    interface: CohesiveInterfaceState

    @property
    def node_displacements_m(self):
        """Tuple of nodal displacements (m), including both interface faces."""
        return tuple(node.displacement_m for node in self.nodes)

    @property
    def elements(self):
        """Alias for `sections` (resolved elastic sections)."""
        return self.sections

    @property
    def section_strains(self):
        """Tuple of resolved section axial strains (dimensionless)."""
        return tuple(section.strain for section in self.sections)

    @property
    def section_stresses_pa(self):
        """Tuple of resolved section axial stresses (Pa)."""
        return tuple(section.stress_pa for section in self.sections)

    @property
    def section_forces_n(self):
        """Tuple of resolved section axial forces (N), positive in tension."""
        return tuple(section.force_n for section in self.sections)

    @property
    def element_forces_n(self):
        """Alias for `section_forces_n`."""
        return self.section_forces_n

    @property
    def interface_state(self):
        """Alias for `interface`."""
        return self.interface

    @property
    def tangent_n_m(self):
        """Alias for `tangent_stiffness_n_m` (N/m)."""
        return self.tangent_stiffness_n_m

    @property
    def work_j(self):
        """Alias for `exact_work_j` (J)."""
        return self.exact_work_j


@dataclass(frozen=True)
class CohesiveHistory:
    """Immutable ordered history returned by `CohesiveBar.history`."""

    bar: CohesiveBar
    steps: Tuple[CohesiveStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))

    def __iter__(self):
        return iter(self.steps)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, index):
        return self.steps[index]

    @property
    def displacements(self):
        """Prescribed right-end displacements, in order (m)."""
        return tuple(step.displacement_m for step in self.steps)

    @property
    def final_step(self):
        """Last step of the history."""
        return self.steps[-1]

    def resume(self, displacements, binary=None, workdir=None, timeout=None):
        """Resumes after this history by replaying the whole past.

        The previous displacement sequence is replayed from the initial state
        followed by `displacements`, so the irreversible maximum opening and
        damage are preserved without transferring solver state directly. The
        returned history includes the replayed past steps and the new steps.
        The original history is unchanged.
        """
        extra = _displacements(displacements)
        return self.bar.history(self.displacements + extra, binary=binary,
                                workdir=workdir, timeout=timeout)


def _geometry(bar):
    """Resolved sections, bar boundaries, resolved nodes and interface index.

    Mirrors the documented interface placement: an interface within the small
    roundoff distance of an existing node uses that node; otherwise the
    containing element is split at the interface position.
    """
    elements = bar.elements
    boundaries = [0.0]
    x = 0.0
    for element in elements:
        x = x + element.length_m
        boundaries.append(x)
    total = x
    position = bar.interface.position_m
    snap = 64.0 * sys.float_info.epsilon * total
    boundary_index = len(elements)
    for index in range(1, len(elements)):
        if abs(boundaries[index] - position) <= snap:
            boundary_index = index
            break
    sections = []
    positions = [0.0]
    if boundary_index < len(elements):
        for index, element in enumerate(elements):
            left, right = boundaries[index], boundaries[index + 1]
            sections.append(
                (left, right, element.length_m, element.area_m2, element.young_pa))
            positions.append(right)
        interface_node = boundary_index
    else:
        found = False
        for index, element in enumerate(elements):
            left, right = boundaries[index], boundaries[index + 1]
            if not found and position > left and position < right:
                sections.append(
                    (left, position, position - left,
                     element.area_m2, element.young_pa))
                positions.append(position)
                interface_node = len(sections)
                sections.append(
                    (position, right, element.length_m - (position - left),
                     element.area_m2, element.young_pa))
                positions.append(right)
                found = True
            else:
                sections.append(
                    (left, right, element.length_m,
                     element.area_m2, element.young_pa))
                positions.append(right)
        if not found:
            raise ModelError("could not resolve interface position in the bar")
    nodes = (list(positions[:interface_node + 1])
             + [positions[interface_node]]
             + list(positions[interface_node + 1:]))
    return tuple(sections), tuple(positions), tuple(nodes), interface_node, total


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in damage solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in damage solver output: {line!r}")
    return value


def _output_int(text, line, what):
    try:
        value = int(text)
    except ValueError:
        raise OutputError(
            f"invalid {what} in damage solver output: {line!r}") from None
    if str(value) != text:
        raise OutputError(f"invalid {what} in damage solver output: {line!r}")
    return value


def _close(got, want, scale, label, step, rel=_REL, absolute=0.0):
    if (not math.isfinite(got) or not math.isfinite(want)
            or not math.isfinite(scale) or not math.isfinite(absolute)):
        raise OutputError(
            f"non-finite {label} at step {step} in damage solver output")
    if not abs(got - want) <= rel * max(abs(scale), abs(want)) + max(absolute, 0.0):
        raise OutputError(
            f"inconsistent {label} at step {step}: got {got!r}, expected {want!r}")


def _finite(value, label, step):
    if not math.isfinite(value):
        raise OutputError(
            f"non-finite {label} at step {step} in damage solver output")
    return value


def _parse_history(bar, displacements, output):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the damage solver")
    records = []
    for line in output.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in damage solver output: {line!r}")
        if line.startswith("#"):
            continue
        records.append(line)
    sections_ref, _, node_positions, interface_node, total = _geometry(bar)
    section_count = len(sections_ref)
    node_count = section_count + 2
    iface = bar.interface
    if not iface.position_m > 0.0:
        raise OutputError("reference interface position is not positive")
    w0 = iface.strength_pa / iface.stiffness_pa_per_m
    wc = 2.0 * iface.fracture_energy_j_m2 / iface.strength_pa
    softening = wc - w0
    for value, label in ((w0, "peak opening"), (wc, "rupture opening"),
                         (softening, "softening range")):
        if not math.isfinite(value) or not value > 0.0:
            raise OutputError(f"reference {label} is not positive and finite")
    slope = iface.strength_pa / softening
    k0 = iface.area_m2 * iface.stiffness_pa_per_m
    n_u = iface.area_m2 * iface.strength_pa
    k_s = iface.area_m2 * slope
    gc_energy = iface.area_m2 * iface.fracture_energy_j_m2
    for value, label in ((k0, "interface force stiffness"),
                         (n_u, "interface force strength"),
                         (k_s, "interface softening stiffness"),
                         (gc_energy, "interface fracture energy")):
        if not math.isfinite(value) or not value > 0.0:
            raise OutputError(
                f"reference {label} is not positive and finite")
    compliance = math.fsum(length / (area * young)
                           for _, _, length, area, young in sections_ref)
    if not math.isfinite(compliance) or not compliance > 0.0:
        raise OutputError("reference bar compliance is not positive and finite")
    bar_stiffness = 1.0 / compliance
    if not math.isfinite(bar_stiffness) or not bar_stiffness > 0.0:
        raise OutputError("reference bar stiffness is not positive and finite")

    previous_damage = 0.0
    previous_cumulative = 0.0
    previous_max = 0.0
    max_opening = 0.0
    steps = []
    cursor = 0

    def take(step_number, what):
        nonlocal cursor
        if cursor >= len(records):
            raise OutputError(
                f"missing {what} for step {step_number} in damage solver output")
        line = records[cursor]
        cursor += 1
        return line

    for step_number, target in enumerate(displacements, 1):
        line = take(step_number, "step record")
        fields = line.split()
        if len(fields) != 15 or fields[0] != "step":
            raise OutputError(
                f"unexpected step record in damage solver output: {line!r}")
        if fields[1] != str(step_number):
            raise OutputError(
                f"step out of order in damage solver output: {line!r}")
        displacement = _output_number(fields[2], line)
        if displacement != target:
            raise OutputError(
                f"damage solver echoed displacement {displacement!r} "
                f"instead of {target!r} at step {step_number}")
        iterations = _output_int(fields[3], line, "iteration count")
        if not 0 <= iterations <= _MAX_BISECTIONS:
            raise OutputError(
                f"impossible iteration count in damage output: {line!r}")
        (residual_n, force_n, reaction_left_n, opening_m, damage,
         tangent_n_m, stored_energy_j, step_dissipation_j,
         cumulative_dissipation_j, exact_work_j) = (
            _output_number(text, line) for text in fields[4:14])
        regime = fields[14]
        if regime not in _REGIMES:
            raise OutputError(
                f"unknown regime in damage solver output: {line!r}")
        if residual_n < 0.0:
            raise OutputError(f"negative residual in damage solver output: {line!r}")
        if stored_energy_j < 0.0 or step_dissipation_j < 0.0:
            raise OutputError(
                f"negative energy or dissipation in damage solver output: {line!r}")
        if cumulative_dissipation_j < 0.0:
            raise OutputError(
                f"negative cumulative dissipation in damage solver output: {line!r}")
        if exact_work_j < 0.0:
            raise OutputError(
                f"negative work in damage solver output: {line!r}")
        if not 0.0 <= damage <= 1.0:
            raise OutputError(
                f"damage outside [0, 1] in damage solver output: {line!r}")
        if damage < previous_damage - _REL * max(damage, previous_damage):
            raise OutputError(
                f"decreasing damage in damage solver output: {line!r}")
        if cumulative_dissipation_j < previous_cumulative - (
                _REL * max(cumulative_dissipation_j, previous_cumulative)):
            raise OutputError(
                f"decreasing cumulative dissipation in damage solver output: {line!r}")

        node_states = []
        for node_index in range(node_count):
            line = take(step_number, f"node {node_index}")
            fields = line.split()
            if len(fields) != 6 or fields[0] != "node":
                raise OutputError(
                    f"unexpected node record in damage solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"node step out of order in damage solver output: {line!r}")
            if fields[2] != str(node_index):
                raise OutputError(
                    f"node index out of order in damage solver output: {line!r}")
            x = _output_number(fields[3], line)
            u = _output_number(fields[4], line)
            node_residual = _output_number(fields[5], line)
            _close(x, node_positions[node_index],
                   max(abs(x), abs(node_positions[node_index]), total),
                   f"node {node_index} position", step_number, rel=_TIGHT)
            if node_index == 0 and u != 0.0:
                raise OutputError(
                    f"fixed node displacement is not zero in damage output: {line!r}")
            if node_index == node_count - 1 and u != target:
                raise OutputError(
                    f"right node displacement differs from the prescribed value: {line!r}")
            node_states.append(CohesiveNodeState(
                index=node_index, x_m=x, displacement_m=u,
                residual_n=node_residual))

        section_states = []
        for section_index, reference in enumerate(sections_ref):
            (x_left_ref, x_right_ref, length, area, young) = reference
            line = take(step_number, f"section {section_index}")
            fields = line.split()
            if len(fields) != 10 or fields[0] != "section":
                raise OutputError(
                    f"unexpected section record in damage solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"section step out of order in damage solver output: {line!r}")
            if fields[2] != str(section_index):
                raise OutputError(
                    f"section index out of order in damage solver output: {line!r}")
            (x_left, x_right, strain, stress, section_force, stiffness,
             section_energy) = (
                _output_number(text, line) for text in fields[3:10])
            left_node = section_index + int(section_index >= interface_node)
            if (x_left >= x_right or x_left != node_states[left_node].x_m
                    or x_right != node_states[left_node + 1].x_m):
                raise OutputError(
                    f"invalid section geometry in damage output: {line!r}")
            _close(x_left, x_left_ref,
                   max(abs(x_left), abs(x_left_ref), total),
                   f"section {section_index} left position", step_number,
                   rel=_TIGHT)
            _close(x_right, x_right_ref,
                   max(abs(x_right), abs(x_right_ref), total),
                   f"section {section_index} right position", step_number,
                   rel=_TIGHT)
            if section_energy < 0.0:
                raise OutputError(
                    f"negative section stored energy in damage output: {line!r}")
            expected_stiffness = _finite(
                area * young / length,
                f"section {section_index} stiffness", step_number)
            _close(stiffness, expected_stiffness,
                   max(abs(stiffness), abs(expected_stiffness)),
                   f"section {section_index} stiffness", step_number)
            expected_strain = _finite(
                section_force / (area * young),
                f"section {section_index} strain", step_number)
            _close(strain, expected_strain,
                   max(abs(strain), abs(expected_strain)),
                   f"section {section_index} strain", step_number)
            expected_stress = _finite(
                young * strain,
                f"section {section_index} stress", step_number)
            _close(stress, expected_stress,
                   max(abs(stress), abs(expected_stress)),
                   f"section {section_index} stress", step_number)
            expected_force = _finite(
                area * stress,
                f"section {section_index} force", step_number)
            _close(section_force, expected_force,
                   max(abs(section_force), abs(expected_force)),
                   f"section {section_index} force", step_number)
            expected_energy = _finite(
                0.5 * section_force * section_force * length / (area * young),
                f"section {section_index} stored energy", step_number)
            _close(section_energy, expected_energy,
                   max(abs(section_energy), abs(expected_energy)),
                   f"section {section_index} stored energy", step_number)
            _close(section_force, force_n,
                   max(abs(section_force), abs(force_n)),
                   f"section {section_index} common force", step_number,
                   rel=_TIGHT)
            left_node = section_index if section_index < interface_node else section_index + 1
            u_left = node_states[left_node].displacement_m
            u_right = node_states[left_node + 1].displacement_m
            node_strain = _finite(
                (u_right - u_left) / length,
                f"section {section_index} nodal strain", step_number)
            _close(strain, node_strain,
                   max(abs(strain), abs(node_strain),
                       (abs(u_left) + abs(u_right)) / length),
                   f"section {section_index} nodal strain", step_number)
            section_states.append(CohesiveSectionState(
                index=section_index,
                x_left_m=x_left,
                x_right_m=x_right,
                length_m=length,
                area_m2=area,
                young_pa=young,
                strain=strain,
                stress_pa=stress,
                force_n=section_force,
                stiffness_n_m=stiffness,
                stored_energy_j=section_energy,
            ))

        line = take(step_number, "interface record")
        fields = line.split()
        if len(fields) != 13 or fields[0] != "interface":
            raise OutputError(
                f"unexpected interface record in damage solver output: {line!r}")
        if fields[1] != str(step_number):
            raise OutputError(
                f"interface step out of order in damage solver output: {line!r}")
        (interface_x, interface_opening, traction, interface_force,
         interface_damage, secant_stiffness, interface_tangent,
         interface_stored, interface_step_dissipation,
         interface_cumulative) = (
            _output_number(text, line) for text in fields[2:12])
        interface_regime = fields[12]
        if interface_regime not in _REGIMES:
            raise OutputError(
                f"unknown interface regime in damage solver output: {line!r}")
        if interface_stored < 0.0 or interface_step_dissipation < 0.0:
            raise OutputError(
                f"negative interface energy in damage solver output: {line!r}")
        if interface_cumulative < 0.0:
            raise OutputError(
                f"negative interface dissipation in damage solver output: {line!r}")
        if not 0.0 <= interface_damage <= 1.0:
            raise OutputError(
                f"interface damage outside [0, 1] in damage output: {line!r}")
        _close(interface_x, iface.position_m,
               max(abs(interface_x), abs(iface.position_m), total),
               "interface position", step_number, rel=_TIGHT)
        _close(interface_opening, opening_m,
               max(abs(interface_opening), abs(opening_m)),
               "step and interface opening", step_number, rel=_TIGHT)
        left_face = node_states[interface_node].displacement_m
        right_face = node_states[interface_node + 1].displacement_m
        face_opening = right_face - left_face
        _close(interface_opening, face_opening,
               max(abs(interface_opening), abs(face_opening)),
               "interface opening and node jump", step_number,
               absolute=64.0 * sys.float_info.epsilon
               * max(abs(left_face), abs(right_face)))
        _close(damage, interface_damage,
               max(abs(damage), abs(interface_damage)),
               "step and interface damage", step_number, rel=_TIGHT)
        _close(cumulative_dissipation_j, interface_cumulative,
               max(abs(cumulative_dissipation_j), abs(interface_cumulative)),
               "step and interface cumulative dissipation", step_number,
               rel=_TIGHT)
        _close(step_dissipation_j, interface_step_dissipation,
               max(abs(step_dissipation_j), abs(interface_step_dissipation)),
               "step and interface dissipation increment", step_number,
               rel=_TIGHT)

        max_opening = max(max_opening, interface_opening)
        if interface_opening < 0.0:
            expected_regime = "compression"
        elif max_opening >= wc:
            expected_regime = "rupture"
        elif max_opening <= w0:
            expected_regime = "elastic"
        elif interface_opening < max_opening:
            expected_regime = "unloading"
        else:
            expected_regime = "softening"
        if interface_regime != expected_regime:
            raise OutputError(
                f"inconsistent interface regime at step {step_number}: "
                f"got {interface_regime!r}, expected {expected_regime!r}")
        if regime != expected_regime:
            raise OutputError(
                f"inconsistent step regime at step {step_number}: "
                f"got {regime!r}, expected {expected_regime!r}")

        if max_opening <= w0:
            secant_ref = k0
            damage_ref = 0.0
            cumulative_ref = 0.0
        elif max_opening >= wc:
            secant_ref = 0.0
            damage_ref = 1.0
            cumulative_ref = gc_energy
        else:
            secant_ref = _finite(
                k_s * (wc - max_opening) / max_opening,
                "interface secant stiffness", step_number)
            damage_ref = min(1.0, max(0.0, 1.0 - secant_ref / k0))
            cumulative_ref = _finite(
                gc_energy * (max_opening - w0) / (wc - w0),
                "interface cumulative dissipation", step_number)
        _close(secant_stiffness, secant_ref,
               max(abs(secant_stiffness), abs(secant_ref)),
               "interface secant stiffness", step_number)
        _close(interface_damage, damage_ref,
               max(abs(interface_damage), abs(damage_ref)),
               "interface damage law", step_number)
        _close(interface_cumulative, cumulative_ref,
               max(abs(interface_cumulative), abs(cumulative_ref)),
               "interface cumulative dissipation law", step_number)

        if interface_opening < 0.0:
            tangent_ref = k0
            traction_ref = (k0 / iface.area_m2) * interface_opening
            stored_ref = 0.5 * k0 * interface_opening * interface_opening
        elif max_opening >= wc:
            tangent_ref = 0.0
            traction_ref = 0.0
            stored_ref = 0.0
        elif max_opening <= w0:
            tangent_ref = k0
            traction_ref = (k0 / iface.area_m2) * interface_opening
            stored_ref = 0.5 * k0 * interface_opening * interface_opening
        elif interface_opening < max_opening:
            tangent_ref = secant_ref
            traction_ref = (secant_ref / iface.area_m2) * interface_opening
            stored_ref = 0.5 * secant_ref * interface_opening * interface_opening
        else:
            tangent_ref = -k_s
            traction_ref = (
                (n_u / iface.area_m2) * (wc - interface_opening)
                / (wc - w0))
            stored_ref = 0.5 * secant_ref * interface_opening * interface_opening
        for value, label in ((tangent_ref, "interface tangent reference"),
                             (traction_ref, "interface traction reference"),
                             (stored_ref, "interface stored energy reference")):
            _finite(value, label, step_number)
        _close(interface_tangent, tangent_ref,
               max(abs(interface_tangent), abs(tangent_ref)),
               "interface tangent stiffness", step_number)
        _close(traction, traction_ref,
               max(abs(traction), abs(traction_ref)),
               "interface traction law", step_number)
        force_ref = iface.area_m2 * traction
        _close(interface_force, force_ref,
               max(abs(interface_force), abs(force_ref)),
               "interface force from traction", step_number)
        _close(interface_stored, stored_ref,
               max(abs(interface_stored), abs(stored_ref)),
               "interface stored energy law", step_number)

        expected_step_dissipation = (
            interface_cumulative - previous_cumulative
            if max_opening > previous_max else 0.0)
        if expected_step_dissipation < 0.0:
            raise OutputError(
                f"negative expected dissipation increment at step {step_number}")
        _close(interface_step_dissipation, expected_step_dissipation,
               max(abs(interface_step_dissipation), abs(expected_step_dissipation)),
               "interface dissipation increment", step_number)
        _close(step_dissipation_j, expected_step_dissipation,
               max(abs(step_dissipation_j), abs(expected_step_dissipation)),
               "step dissipation increment", step_number)

        expected_bar_force = bar_stiffness * (target - interface_opening)
        if not math.isfinite(expected_bar_force):
            raise OutputError(
                f"non-finite bar force at step {step_number} in damage output")
        _close(force_n, expected_bar_force,
               max(abs(force_n), abs(expected_bar_force)),
               "bar force from series equilibrium", step_number,
               absolute=64.0 * sys.float_info.epsilon * bar_stiffness
               * max(abs(target), abs(interface_opening)))
        _close(reaction_left_n, -force_n,
               max(abs(reaction_left_n), abs(force_n)),
               "left reaction", step_number, rel=_TIGHT)
        _close(residual_n, abs(interface_force - force_n),
               max(abs(residual_n), abs(interface_force - force_n)),
               "maximum interface residual", step_number, rel=_TIGHT)
        equilibrium_scale = max(abs(interface_force), abs(force_n))
        tolerance = _REL * equilibrium_scale
        if interface_opening > 0.0 and w0 < max_opening < wc:
            rounding = 2.0 * sys.float_info.epsilon * interface_opening * bar_stiffness
            if math.isfinite(rounding):
                tolerance = max(tolerance, min(rounding, _REL * n_u))
        if residual_n > tolerance * (1.0 + 1e-12):
            raise OutputError(
                f"force equilibrium failure at step {step_number}")

        expected_node_residuals = [0.0] * node_count
        expected_node_residuals[0] = -force_n
        expected_node_residuals[node_count - 1] = force_n
        expected_node_residuals[interface_node] = force_n - interface_force
        expected_node_residuals[interface_node + 1] = interface_force - force_n
        for node_index, node in enumerate(node_states):
            expected = expected_node_residuals[node_index]
            _close(node.residual_n, expected,
                   max(abs(node.residual_n), abs(expected)),
                   f"node {node_index} residual", step_number)
        max_node_residual = max(
            abs(node.residual_n) for node in node_states[1:-1])
        _close(residual_n, max_node_residual,
               max(abs(residual_n), max_node_residual),
               "maximum nodal residual", step_number, rel=_TIGHT)

        if tangent_ref > 0.0:
            denom = 1.0 + compliance * tangent_ref
            if not math.isfinite(denom) or not denom > 0.0:
                raise OutputError(
                    f"inconsistent global tangent denominator at step {step_number}")
            expected_global_tangent = tangent_ref / denom
        elif tangent_ref < 0.0:
            denom = 1.0 + compliance * tangent_ref
            if not math.isfinite(denom) or not denom > 0.0:
                raise OutputError(
                    f"softening branch lost stability at step {step_number}")
            expected_global_tangent = tangent_ref / denom
        else:
            expected_global_tangent = 0.0
        _finite(expected_global_tangent, "global tangent", step_number)
        _close(tangent_n_m, expected_global_tangent,
               max(abs(tangent_n_m), abs(expected_global_tangent)),
               "global tangent stiffness", step_number)

        stored_total = 0.0
        for item in section_states:
            stored_total = stored_total + item.stored_energy_j
        stored_total = stored_total + interface_stored
        _finite(stored_total, "stored energy total", step_number)
        _close(stored_energy_j, stored_total,
               max(abs(stored_energy_j), abs(stored_total)),
               "stored energy total", step_number)
        expected_work = stored_energy_j + interface_cumulative
        _finite(expected_work, "exact work", step_number)
        _close(exact_work_j, expected_work,
               max(abs(exact_work_j), abs(expected_work)),
               "exact work", step_number)

        interface_state = CohesiveInterfaceState(
            x_m=interface_x,
            opening_m=interface_opening,
            max_opening_m=max_opening,
            traction_pa=traction,
            force_n=interface_force,
            damage=interface_damage,
            secant_stiffness_n_m=secant_stiffness,
            tangent_stiffness_n_m=interface_tangent,
            stored_energy_j=interface_stored,
            step_dissipation_j=interface_step_dissipation,
            cumulative_dissipation_j=interface_cumulative,
            regime=interface_regime,
        )
        steps.append(CohesiveStep(
            number=step_number,
            displacement_m=displacement,
            iterations=iterations,
            residual_n=residual_n,
            force_n=force_n,
            reaction_left_n=reaction_left_n,
            opening_m=opening_m,
            damage=damage,
            tangent_stiffness_n_m=tangent_n_m,
            stored_energy_j=stored_energy_j,
            step_dissipation_j=step_dissipation_j,
            cumulative_dissipation_j=cumulative_dissipation_j,
            exact_work_j=exact_work_j,
            regime=regime,
            nodes=tuple(node_states),
            sections=tuple(section_states),
            interface=interface_state,
        ))
        previous_damage = damage
        previous_cumulative = interface_cumulative
        previous_max = max_opening

    if cursor != len(records):
        raise OutputError(
            f"unexpected extra record in damage solver output: {records[cursor]!r}")
    if len(steps) != len(displacements):
        raise OutputError(
            f"expected {len(displacements)} steps from the damage solver, "
            f"read {len(steps)}")
    return tuple(steps)
