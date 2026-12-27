"""One-dimensional linear elastic longitudinal dynamics of a bar in series.

The Python side validates arguments, writes the documented text model, runs the
Blood `dynamics` binary and reads its records. All finite element and time
integration computation happens in the binary. SI units: m for lengths and
displacements, m^2 for areas, Pa for elastic moduli and stresses, kg/m^3 for
densities, N for forces, s for time, m/s for velocities, m/s^2 for
accelerations, J for energies and work. Every value is immutable; a history is
returned whole and no call modifies a previous model, initial field or history.
"""

import math
import operator
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Tuple

from . import _check, engine
from .chain import (ChainElementState, ChainHistory, ChainNodeState, ChainStep,
                    PlasticChain)
from .errors import ModelError, OutputError

_MIN_NORMAL = sys.float_info.min
_MAX_ELEMENTS = 100000
_REL = 1e-9
_TIGHT = 1e-12
_ENERGY_REL = 1e-8
_RESIDUAL_TOL = 1e-7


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


def _forces(forces):
    if isinstance(forces, (str, bytes)):
        raise ModelError("forces must be an iterable of numbers, not text")
    try:
        values = tuple(forces)
    except TypeError:
        raise ModelError(
            f"forces must be an iterable of numbers, got {forces!r}") from None
    if not values:
        raise ModelError("forces must contain at least one right-end force")
    return tuple(_number(value, f"force at step {index}")
                 for index, value in enumerate(values))


def _time_step(dt_s):
    return _positive(dt_s, "dt_s")


def _nodal_field(values, node_count, name):
    """Returns sorted (node index, value) pairs and the full n + 1 tuple."""
    zero = (0.0,) * node_count
    if values is None:
        return (), zero
    if isinstance(values, Mapping):
        entries = {}
        for key, value in values.items():
            if isinstance(key, bool):
                raise ModelError(f"{name} node index must be an integer, got {key!r}")
            try:
                index = operator.index(key)
            except TypeError:
                raise ModelError(
                    f"{name} node index must be an integer, got {key!r}") from None
            if not 0 <= index < node_count:
                raise ModelError(
                    f"{name} node index {index} is out of range 0..{node_count - 1}")
            number = _number(value, f"{name} at node {index}")
            if index == 0:
                if number != 0.0:
                    raise ModelError(
                        f"{name} at fixed node 0 must be zero, got {number!r}")
                continue
            entries[index] = number
        full = [0.0] * node_count
        for index, number in entries.items():
            full[index] = number
        return tuple(sorted(entries.items())), tuple(full)
    if isinstance(values, (str, bytes)):
        raise ModelError(f"{name} must be a mapping or sequence of numbers, not text")
    try:
        items = tuple(values)
    except TypeError:
        raise ModelError(
            f"{name} must be a mapping or sequence of numbers, got {values!r}") from None
    if len(items) == node_count:
        numbers = tuple(
            _number(value, f"{name} at node {index}")
            for index, value in enumerate(items))
        if numbers[0] != 0.0:
            raise ModelError(
                f"{name} at fixed node 0 must be zero, got {numbers[0]!r}")
        return tuple((index, numbers[index]) for index in range(1, node_count)), numbers
    if len(items) == node_count - 1:
        free = tuple(
            _number(value, f"{name} at node {index}")
            for index, value in enumerate(items, 1))
        full = (0.0,) + free
        return tuple((index, full[index]) for index in range(1, node_count)), full
    raise ModelError(
        f"{name} must contain {node_count - 1} free-node values or {node_count} "
        f"node values including fixed node 0, got {len(items)}")


def _prepare(bar, forces, dt_s, initial_displacements, initial_velocities):
    values = _forces(forces)
    dt = _time_step(dt_s)
    node_count = len(bar.elements) + 1
    displacement_pairs, initial_u = _nodal_field(
        initial_displacements, node_count, "initial_displacements")
    velocity_pairs, initial_v = _nodal_field(
        initial_velocities, node_count, "initial_velocities")
    lines = [f"dt {dt!r}"]
    lines.extend(
        f"element {element.length_m!r} {element.area_m2!r} "
        f"{element.young_pa!r} {element.density_kg_m3!r}"
        for element in bar.elements)
    lines.extend(f"force {value!r}" for value in values)
    lines.extend(
        f"initial_displacement {index} {value!r}"
        for index, value in displacement_pairs)
    lines.extend(
        f"initial_velocity {index} {value!r}"
        for index, value in velocity_pairs)
    return "\n".join(lines) + "\n", values, dt, initial_u, initial_v


@dataclass(frozen=True)
class DynamicElement:
    """One longitudinal linear elastic bar element in SI units.

    `length_m > 0` (m), `area_m2 > 0` (m^2), `young_pa > 0` (Pa) and
    `density_kg_m3 > 0` (kg/m^3). The volume `length_m * area_m2` must stay
    finite and in the normal f64 range.
    """

    length_m: float
    area_m2: float
    young_pa: float
    density_kg_m3: float

    def __post_init__(self):
        length = _positive(self.length_m, "length_m")
        area = _positive(self.area_m2, "area_m2")
        young = _positive(self.young_pa, "young_pa")
        density = _positive(self.density_kg_m3, "density_kg_m3")
        volume = length * area
        if not math.isfinite(volume) or not volume >= _MIN_NORMAL:
            raise ModelError(
                f"element volume length_m * area_m2 must be in the normal f64 range, "
                f"got {volume!r}")
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "young_pa", young)
        object.__setattr__(self, "density_kg_m3", density)

    @property
    def volume_m3(self):
        """Element volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2

    @property
    def mass_kg(self):
        """Consistent element total mass density * volume (kg)."""
        return self.density_kg_m3 * self.volume_m3

    @property
    def axial_stiffness_n_m(self):
        """Element axial stiffness E * A / L (N/m)."""
        return self.young_pa * self.area_m2 / self.length_m


@dataclass(frozen=True)
class DynamicBar:
    """Bar elements in series, ordered from the fixed left end to the right end.

    `elements` is an iterable of `DynamicElement` or `(length_m, area_m2,
    young_pa, density_kg_m3)` tuples. At least one and at most 100000 elements
    are accepted.
    """

    elements: Tuple[DynamicElement, ...]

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
            if isinstance(item, DynamicElement):
                element = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(f"element {index} must be a DynamicElement or a tuple")
                try:
                    length, area, young, density = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"element {index} must be a DynamicElement or "
                        "(length_m, area_m2, young_pa, density_kg_m3)") from None
                element = DynamicElement(
                    length_m=length, area_m2=area, young_pa=young,
                    density_kg_m3=density)
            normalized.append(element)
        x = 0.0
        for element in normalized:
            next_x = x + element.length_m
            if not math.isfinite(next_x):
                raise ModelError("total bar length is not finite")
            if not next_x > x:
                raise ModelError("node positions must be strictly increasing")
            x = next_x
        object.__setattr__(self, "elements", tuple(normalized))

    @classmethod
    def from_plastic_chain(cls, chain, densities_kg_m3):
        """Builds a dynamic bar from a `PlasticChain` and explicit densities.

        The chain contributes only its reference geometry (`length_m`,
        `area_m2` per element) and each element's elastic modulus
        `material.young_pa`. Densities `densities_kg_m3` (kg/m^3) are supplied
        separately, one positive value per element.

        No plastic state is transferred: `initial_yield_pa`, `hardening_pa`,
        `PlasticState`, `PlasticHistory` and any accumulated plastic strain or
        residual stress have no representation in the linear elastic dynamics
        model. Use this transfer only when the dynamic initial state is elastic
        (zero stress at zero prescribed displacement), not to continue a
        plastic loading history.
        """
        if not isinstance(chain, PlasticChain):
            raise ModelError("chain must be a catory.PlasticChain")
        if isinstance(densities_kg_m3, (str, bytes)):
            raise ModelError("densities_kg_m3 must be an iterable of numbers, not text")
        try:
            values = tuple(densities_kg_m3)
        except TypeError:
            raise ModelError(
                f"densities_kg_m3 must be an iterable of numbers, got "
                f"{densities_kg_m3!r}") from None
        count = len(chain.elements)
        if len(values) != count:
            raise ModelError(
                f"densities_kg_m3 must contain one density per element: expected "
                f"{count}, got {len(values)}")
        densities = tuple(
            _positive(value, f"density_kg_m3 at element {index}")
            for index, value in enumerate(values))
        return cls([
            DynamicElement(
                length_m=element.length_m,
                area_m2=element.area_m2,
                young_pa=element.material.young_pa,
                density_kg_m3=density)
            for element, density in zip(chain.elements, densities)
        ])

    def history_from_preload(self, preload, forces, dt_s, binary=None,
                             workdir=None, timeout=None):
        """Runs `forces` from the final displacement of a static elastic preload.

        `preload` must be a real `ChainHistory` returned by
        `PlasticChain.history` for a chain with the same ordered element
        lengths, areas and elastic moduli as this bar. The chain history must
        stay purely elastic at every step: any plastic flow, plastic strain,
        accumulated plastic strain or dissipation, including an elastic step
        after unloading, is refused. The final nodal displacement is transferred
        exactly as `initial_displacements`; initial velocities are zero.

        `forces`, `dt_s`, `binary`, `workdir` and `timeout` have the semantics
        of `history`. The returned `DynamicHistory` restarts at `t = 0`, so
        `forces[0]` is the right-end force at that time, not a continuation of
        the static load history. Holding the final static force keeps the
        preload at rest; releasing it to zero starts the free vibration from
        the preloaded displacement with zero initial velocity and no external
        work.
        """
        if not isinstance(preload, ChainHistory):
            raise ModelError("preload must be a catory.ChainHistory")
        chain = preload.chain
        if not isinstance(chain, PlasticChain):
            raise ModelError("preload must come from a catory.PlasticChain")
        if not preload.steps:
            raise ModelError("preload must contain at least one step")
        bar_elements = self.elements
        chain_elements = chain.elements
        count = len(bar_elements)
        if len(chain_elements) != count:
            raise ModelError(
                f"preload chain must have the same number of elements as the bar: "
                f"expected {count}, got {len(chain_elements)}")
        for index, (element, source) in enumerate(zip(bar_elements, chain_elements)):
            if element.length_m != source.length_m:
                raise ModelError(
                    f"preload element {index} length_m must match the bar: "
                    f"expected {element.length_m!r}, got {source.length_m!r}")
            if element.area_m2 != source.area_m2:
                raise ModelError(
                    f"preload element {index} area_m2 must match the bar: "
                    f"expected {element.area_m2!r}, got {source.area_m2!r}")
            if element.young_pa != source.material.young_pa:
                raise ModelError(
                    f"preload element {index} young_pa must match the bar: "
                    f"expected {element.young_pa!r}, got {source.material.young_pa!r}")
        if self.node_positions_m != chain.node_positions_m:
            raise ModelError(
                "preload chain node positions must match the bar order and support")
        for position, step in enumerate(preload.steps):
            if not isinstance(step, ChainStep):
                raise ModelError(
                    f"preload step {position} must be a catory.ChainStep")
            if len(step.nodes) != count + 1 or len(step.elements) != count:
                raise ModelError(
                    f"preload step {position} must contain {count} elements and "
                    f"{count + 1} nodes")
            for element_index, element in enumerate(step.elements):
                if not isinstance(element, ChainElementState):
                    raise ModelError(
                        f"preload step {position} element {element_index} must be "
                        "a catory.ChainElementState")
                if element.index != element_index:
                    raise ModelError(
                        f"preload step {position} element order is invalid at "
                        f"index {element_index}")
                if (element.is_plastic or element.plastic_strain != 0.0
                        or element.accumulated_plastic_strain != 0.0
                        or element.step_dissipation_j != 0.0
                        or element.cumulative_dissipation_j != 0.0):
                    raise ModelError(
                        "preload history must stay purely elastic: plastic state "
                        f"found at step {step.number}, element {element_index}")
        final = preload.final_step
        positions = chain.node_positions_m
        for node_index, node in enumerate(final.nodes):
            if not isinstance(node, ChainNodeState):
                raise ModelError(
                    f"preload final node {node_index} must be a catory.ChainNodeState")
            if node.index != node_index:
                raise ModelError(
                    f"preload final node order is invalid at index {node_index}")
            scale = max(abs(positions[node_index]), abs(node.x_m))
            if abs(node.x_m - positions[node_index]) > _REL * scale:
                raise ModelError(
                    f"preload final node {node_index} position must match the bar")
        if final.nodes[0].displacement_m != 0.0:
            raise ModelError("preload fixed node 0 must have zero displacement")
        if final.nodes[-1].displacement_m != final.displacement_m:
            raise ModelError(
                "preload final right node displacement must match the step value")
        return self.history(
            forces, dt_s,
            initial_displacements=final.node_displacements_m,
            initial_velocities=None,
            binary=binary,
            workdir=workdir,
            timeout=timeout,
        )

    @property
    def node_positions_m(self):
        """Tuple of node x coordinates (m), starting at 0 and ending at the total length."""
        positions = [0.0]
        x = 0.0
        for element in self.elements:
            x = x + element.length_m
            positions.append(x)
        return tuple(positions)

    @property
    def node_count(self):
        """Number of nodes, equal to the element count plus one."""
        return len(self.elements) + 1

    def to_text(self, forces, dt_s, initial_displacements=None, initial_velocities=None):
        """Text model read by the `dynamics` binary.

        `forces` are the right-end nodal forces (N) at times `0, dt_s, 2 dt_s,
        ...`; at least one is required. `dt_s > 0` is the constant time step
        (s). `initial_displacements` (m) and `initial_velocities` (m/s) are
        optional: either a mapping from free node index 1..n to value, a
        sequence of `n + 1` values including the fixed node 0 (which must be
        zero), or a sequence of `n` free-node values. Node 0 is fixed.
        """
        return _prepare(
            self, forces, dt_s, initial_displacements, initial_velocities)[0]

    def history(self, forces, dt_s, initial_displacements=None,
                initial_velocities=None, binary=None, workdir=None, timeout=None):
        """Runs the force history through the Blood `dynamics` binary.

        Returns an immutable `DynamicHistory`. `forces` gives the right-end
        force (N) at the end of every step including `t = 0`; `dt_s` is the
        constant step (s). `initial_displacements` (m) and
        `initial_velocities` (m/s) use the forms documented in `to_text`.
        `binary`: path of the executable (default: see README). `workdir`: keep
        `model.txt` and `results.txt` there. `timeout`: seconds.
        """
        text, values, dt, initial_u, initial_v = _prepare(
            self, forces, dt_s, initial_displacements, initial_velocities)
        output = engine.run("dynamics", text, binary=binary, workdir=workdir,
                            timeout=timeout)
        steps = _parse_history(self, values, dt, initial_u, initial_v, output)
        return DynamicHistory(
            bar=self,
            dt_s=dt,
            forces=values,
            initial_displacements_m=initial_u,
            initial_velocities_m_s=initial_v,
            steps=steps,
        )


@dataclass(frozen=True)
class DynamicNodeState:
    """Immutable nodal result at one step, in SI units.

    `index` is the 0-based node index (node 0 is fixed). `x_m` is the
    reference position, `displacement_m`, `velocity_m_s` and
    `acceleration_m_s2` are the translational fields along the bar.
    """

    index: int
    x_m: float
    displacement_m: float
    velocity_m_s: float
    acceleration_m_s2: float


@dataclass(frozen=True)
class DynamicElementState:
    """Immutable element result at one step, in SI units.

    `index` is the 0-based element index; `strain` is dimensionless and
    `stress_pa` is the axial stress in Pa.
    """

    index: int
    strain: float
    stress_pa: float


@dataclass(frozen=True)
class DynamicStep:
    """Immutable result of one time step, including step 0 at `t = 0`.

    `number` is the 0-based step index. Forces and reaction in N, residual in
    N, energies and cumulative trapezoidal work in J. `nodes` holds all
    `n + 1` nodes in order and `elements` all `n` elements in order.
    """

    number: int
    time_s: float
    force_right_n: float
    reaction_left_n: float
    residual_max_n: float
    kinetic_energy_j: float
    elastic_energy_j: float
    external_work_j: float
    nodes: Tuple[DynamicNodeState, ...]
    elements: Tuple[DynamicElementState, ...]

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "elements", tuple(self.elements))

    @property
    def node_displacements_m(self):
        """Tuple of nodal displacements (m), including fixed node 0, reusable as initial fields."""
        return tuple(node.displacement_m for node in self.nodes)

    @property
    def node_velocities_m_s(self):
        """Tuple of nodal velocities (m/s), including fixed node 0, reusable as initial fields."""
        return tuple(node.velocity_m_s for node in self.nodes)

    @property
    def node_accelerations_m_s2(self):
        """Tuple of nodal accelerations (m/s^2), including fixed node 0."""
        return tuple(node.acceleration_m_s2 for node in self.nodes)

    @property
    def element_strains(self):
        """Tuple of element axial strains (dimensionless)."""
        return tuple(element.strain for element in self.elements)

    @property
    def element_stresses_pa(self):
        """Tuple of element axial stresses (Pa)."""
        return tuple(element.stress_pa for element in self.elements)


@dataclass(frozen=True)
class DynamicHistory:
    """Immutable ordered history returned by `DynamicBar.history`."""

    bar: DynamicBar
    dt_s: float
    forces: Tuple[float, ...]
    initial_displacements_m: Tuple[float, ...]
    initial_velocities_m_s: Tuple[float, ...]
    steps: Tuple[DynamicStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "forces", tuple(self.forces))
        object.__setattr__(self, "initial_displacements_m",
                           tuple(self.initial_displacements_m))
        object.__setattr__(self, "initial_velocities_m_s",
                           tuple(self.initial_velocities_m_s))
        object.__setattr__(self, "steps", tuple(self.steps))

    def __iter__(self):
        return iter(self.steps)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, index):
        return self.steps[index]

    @property
    def initial_step(self):
        """Step 0 at `t = 0`."""
        return self.steps[0]

    @property
    def final_step(self):
        """Last step of the history."""
        return self.steps[-1]

    @property
    def times_s(self):
        """Tuple of step times (s), starting at 0."""
        return tuple(step.time_s for step in self.steps)

    def resume(self, step_index, binary=None, workdir=None, timeout=None):
        """Re-runs the remaining force history from an existing step.

        `step_index` is the 0-based index into `steps` (equal to the step
        number). The nodal displacement and velocity at that step become the
        new initial fields and the forces from that step onward are solved
        again, with time and external work restarting at zero. The original
        history is unchanged.
        """
        index = _check.index(step_index, len(self.steps), "step")
        step = self.steps[index]
        return self.bar.history(
            self.forces[index:],
            self.dt_s,
            initial_displacements=step.node_displacements_m,
            initial_velocities=step.node_velocities_m_s,
            binary=binary,
            workdir=workdir,
            timeout=timeout,
        )


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in dynamics solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in dynamics solver output: {line!r}")
    return value


def _output_int(text, line, what):
    try:
        value = int(text)
    except ValueError:
        raise OutputError(
            f"invalid {what} in dynamics solver output: {line!r}") from None
    if str(value) != text:
        raise OutputError(f"invalid {what} in dynamics solver output: {line!r}")
    return value


def _close(got, want, scale, label, step, rel=_REL, absolute=0.0):
    if (not math.isfinite(got) or not math.isfinite(want)
            or not math.isfinite(scale) or not math.isfinite(absolute)):
        raise OutputError(
            f"non-finite {label} at step {step} in dynamics solver output")
    if not abs(got - want) <= rel * max(abs(scale), abs(want)) + max(absolute, 0.0):
        raise OutputError(
            f"inconsistent {label} at step {step}: got {got!r}, expected {want!r}")


def _parse_history(bar, forces, dt_s, initial_u, initial_v, output):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the dynamics solver")
    records = []
    for line in output.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            continue
        records.append(line)
    if not records:
        raise OutputError("missing records in dynamics solver output")
    elements = bar.elements
    element_count = len(elements)
    node_count = element_count + 1
    positions = bar.node_positions_m
    stiffnesses = []
    masses = []
    for element in elements:
        stiffness = element.axial_stiffness_n_m
        mass = element.mass_kg
        if not math.isfinite(stiffness) or not stiffness > 0.0:
            raise OutputError("reference element axial stiffness is not finite")
        if not math.isfinite(mass) or not mass > 0.0:
            raise OutputError("reference element mass is not finite")
        stiffnesses.append(stiffness)
        masses.append(mass)

    steps = []
    cursor = 0
    previous_work = 0.0
    previous_force = 0.0
    previous_u_right = 0.0
    reference_energy = 0.0
    peak_energy = 0.0

    def take(step_number, what):
        nonlocal cursor
        if cursor >= len(records):
            raise OutputError(
                f"missing {what} for step {step_number} in dynamics solver output")
        line = records[cursor]
        cursor += 1
        return line

    for number, expected_force in enumerate(forces):
        line = take(number, "step record")
        fields = line.split()
        if len(fields) != 9 or fields[0] != "step":
            raise OutputError(
                f"unexpected step record in dynamics solver output: {line!r}")
        if _output_int(fields[1], line, "step index") != number:
            raise OutputError(
                f"step out of order in dynamics solver output: {line!r}")
        time_s, force, reaction, residual, kinetic, elastic, work = (
            _output_number(text, line) for text in fields[2:9])
        expected_time = number * dt_s
        if not math.isfinite(expected_time):
            raise OutputError(f"non-finite expected time at step {number}")
        _close(time_s, expected_time, max(abs(time_s), abs(expected_time)),
               "time", number, rel=_TIGHT)
        _close(force, expected_force, max(abs(force), abs(expected_force)),
               "right-end force echo", number, rel=_TIGHT)
        if residual < 0.0:
            raise OutputError(
                f"negative maximum residual in dynamics solver output: {line!r}")
        if kinetic < 0.0 or elastic < 0.0:
            raise OutputError(
                f"negative energy in dynamics solver output: {line!r}")

        node_states = []
        for node_index in range(node_count):
            line = take(number, f"node {node_index}")
            fields = line.split()
            if len(fields) != 7 or fields[0] != "node":
                raise OutputError(
                    f"unexpected node record in dynamics solver output: {line!r}")
            if _output_int(fields[1], line, "node step index") != number:
                raise OutputError(
                    f"node step out of order in dynamics solver output: {line!r}")
            if _output_int(fields[2], line, "node index") != node_index:
                raise OutputError(
                    f"node index out of order in dynamics solver output: {line!r}")
            x, u, v, a = (_output_number(text, line) for text in fields[3:7])
            _close(x, positions[node_index],
                   max(abs(x), abs(positions[node_index])),
                   f"node {node_index} position", number, rel=_TIGHT)
            if node_index == 0:
                if u != 0.0 or v != 0.0 or a != 0.0:
                    raise OutputError(
                        f"fixed node 0 has non-zero motion in dynamics solver "
                        f"output: {line!r}")
            elif number == 0:
                _close(u, initial_u[node_index],
                       max(abs(u), abs(initial_u[node_index])),
                       f"initial displacement at node {node_index}", number,
                       rel=_TIGHT)
                _close(v, initial_v[node_index],
                       max(abs(v), abs(initial_v[node_index])),
                       f"initial velocity at node {node_index}", number,
                       rel=_TIGHT)
            node_states.append(DynamicNodeState(
                index=node_index, x_m=x, displacement_m=u,
                velocity_m_s=v, acceleration_m_s2=a))

        element_states = []
        for element_index, element in enumerate(elements):
            line = take(number, f"element {element_index}")
            fields = line.split()
            if len(fields) != 5 or fields[0] != "element":
                raise OutputError(
                    f"unexpected element record in dynamics solver output: {line!r}")
            if _output_int(fields[1], line, "element step index") != number:
                raise OutputError(
                    f"element step out of order in dynamics solver output: {line!r}")
            if _output_int(fields[2], line, "element index") != element_index:
                raise OutputError(
                    f"element index out of order in dynamics solver output: {line!r}")
            strain, stress = (_output_number(text, line) for text in fields[3:5])
            left = node_states[element_index]
            right = node_states[element_index + 1]
            expected_strain = (
                (right.displacement_m - left.displacement_m) / element.length_m)
            if not math.isfinite(expected_strain):
                raise OutputError(
                    f"non-finite element strain reference at step {number}")
            rounding = (32.0 * sys.float_info.epsilon
                        * max(abs(left.displacement_m), abs(right.displacement_m))
                        / element.length_m)
            if not math.isfinite(rounding):
                rounding = 0.0
            _close(strain, expected_strain,
                   max(abs(strain), abs(expected_strain)),
                   f"element {element_index} strain", number,
                   rel=_REL, absolute=rounding)
            expected_stress = element.young_pa * strain
            if not math.isfinite(expected_stress):
                raise OutputError(
                    f"non-finite element stress reference at step {number}")
            _close(stress, expected_stress,
                   max(abs(stress), abs(expected_stress)),
                   f"element {element_index} stress", number, rel=_REL)
            element_states.append(DynamicElementState(
                index=element_index, strain=strain, stress_pa=stress))

        for node in node_states:
            for value in (node.x_m, node.displacement_m, node.velocity_m_s,
                          node.acceleration_m_s2):
                if not math.isfinite(value):
                    raise OutputError("non-finite nodal value in dynamics solver output")
        for element_state in element_states:
            if not (math.isfinite(element_state.strain)
                    and math.isfinite(element_state.stress_pa)):
                raise OutputError("non-finite element value in dynamics solver output")

        kinetic_expected = 0.0
        elastic_expected = 0.0
        for index in range(element_count):
            left = node_states[index]
            right = node_states[index + 1]
            mass_term = (masses[index] / 6.0) * (
                left.velocity_m_s * left.velocity_m_s
                + left.velocity_m_s * right.velocity_m_s
                + right.velocity_m_s * right.velocity_m_s)
            strain = element_states[index].strain
            energy_term = 0.5 * elements[index].young_pa * elements[index].area_m2 \
                * elements[index].length_m * strain * strain
            if not math.isfinite(mass_term) or not math.isfinite(energy_term):
                raise OutputError(
                    f"non-finite reference energy at step {number}")
            kinetic_expected += mass_term
            elastic_expected += energy_term
        if not math.isfinite(kinetic_expected) or not math.isfinite(elastic_expected):
            raise OutputError(f"non-finite reference energy at step {number}")
        _close(kinetic, kinetic_expected,
               max(abs(kinetic), abs(kinetic_expected)),
               "kinetic energy total", number, rel=_REL)
        _close(elastic, elastic_expected,
               max(abs(elastic), abs(elastic_expected)),
               "elastic energy total", number, rel=_REL)

        term_mass = (masses[0] / 6.0) * node_states[1].acceleration_m_s2
        term_stiffness = -stiffnesses[0] * node_states[1].displacement_m
        expected_reaction = term_mass + term_stiffness
        if not math.isfinite(expected_reaction):
            raise OutputError(f"non-finite reference reaction at step {number}")
        _close(reaction, expected_reaction,
               max(abs(reaction), abs(expected_reaction),
                   abs(term_mass), abs(term_stiffness)),
               "left reaction", number, rel=_REL)

        residual_expected = 0.0
        local_scale = 0.0
        for node_index in range(1, node_count):
            ma_value = 0.0
            ku_value = 0.0
            previous_element = node_index - 1
            # Element previous_element connects node_index - 1 and node_index.
            ma_value += (masses[previous_element] / 6.0) * (
                node_states[node_index - 1].acceleration_m_s2
                + 2.0 * node_states[node_index].acceleration_m_s2)
            ku_value += stiffnesses[previous_element] * (
                node_states[node_index].displacement_m
                - node_states[node_index - 1].displacement_m)
            if node_index < node_count - 1:
                next_element = node_index
                ma_value += (masses[next_element] / 6.0) * (
                    2.0 * node_states[node_index].acceleration_m_s2
                    + node_states[node_index + 1].acceleration_m_s2)
                ku_value += stiffnesses[next_element] * (
                    node_states[node_index].displacement_m
                    - node_states[node_index + 1].displacement_m)
            applied = expected_force if node_index == node_count - 1 else 0.0
            residual_value = ma_value + ku_value - applied
            if not math.isfinite(residual_value):
                raise OutputError(
                    f"non-finite reference residual at step {number}")
            residual_expected = max(residual_expected, abs(residual_value))
            local = abs(ma_value) + abs(ku_value) + abs(applied)
            if not math.isfinite(local):
                raise OutputError(
                    f"non-finite residual scale at step {number}")
            local_scale = max(local_scale, local)
        _close(residual, residual_expected,
               max(residual, residual_expected, local_scale),
               "maximum nodal residual", number, rel=_REL)
        residual_rounding = 128.0 * sys.float_info.epsilon * local_scale
        if residual_expected > ((_RESIDUAL_TOL + _REL) * local_scale
                                + residual_rounding):
            raise OutputError(
                f"equilibrium residual exceeds tolerance at step {number}")

        if number == 0:
            expected_work = 0.0
            _close(work, expected_work, abs(work),
                   "external work at step 0", number, rel=_TIGHT)
            reference_energy = kinetic_expected + elastic_expected
            if not math.isfinite(reference_energy):
                raise OutputError("non-finite reference initial energy")
        else:
            du_right = node_states[-1].displacement_m - previous_u_right
            average_force = 0.5 * (previous_force + expected_force)
            increment = average_force * du_right
            expected_work = previous_work + increment
            if not math.isfinite(expected_work):
                raise OutputError(
                    f"non-finite reference trapezoidal work at step {number}")
            work_rounding = (abs(average_force) * 32.0 * sys.float_info.epsilon
                             * max(abs(node_states[-1].displacement_m),
                                   abs(previous_u_right)))
            _close(work, expected_work,
                   max(abs(work), abs(expected_work),
                       abs(previous_work), abs(increment)),
                   "trapezoidal external work", number, rel=_REL,
                   absolute=work_rounding)
            balance_expected = kinetic_expected + elastic_expected - reference_energy
            if not math.isfinite(balance_expected):
                raise OutputError(
                    f"non-finite reference work-energy balance at step {number}")
            balance_scale = max(abs(kinetic_expected), abs(elastic_expected),
                                abs(reference_energy), abs(work),
                                abs(balance_expected))
            # A return to rest cancels work accumulated at a larger scale.
            # Only the absolute roundoff term uses the history maximum.
            peak_energy = max(peak_energy, balance_scale)
            balance_rounding = 64.0 * sys.float_info.epsilon * peak_energy
            _close(work, balance_expected, balance_scale,
                   "work-energy balance", number, rel=_ENERGY_REL,
                   absolute=balance_rounding)

        steps.append(DynamicStep(
            number=number,
            time_s=time_s,
            force_right_n=force,
            reaction_left_n=reaction,
            residual_max_n=residual,
            kinetic_energy_j=kinetic,
            elastic_energy_j=elastic,
            external_work_j=work,
            nodes=tuple(node_states),
            elements=tuple(element_states),
        ))
        previous_work = work
        previous_force = expected_force
        previous_u_right = node_states[-1].displacement_m

    if cursor != len(records):
        raise OutputError(
            f"unexpected extra record in dynamics solver output: {records[cursor]!r}")
    if len(steps) != len(forces):
        raise OutputError(
            f"expected {len(forces)} steps from the dynamics solver, "
            f"read {len(steps)}")
    return tuple(steps)
