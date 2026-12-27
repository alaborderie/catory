"""One-dimensional quasi-static frictionless unilateral contact bar.

The Python side validates arguments, writes the documented text model, runs
the Blood `contact` binary and reads its records. All finite element and
contact computation happens in the binary. SI units: m for lengths and
displacements, m^2 for areas, Pa for moduli and stresses, N for forces and
reactions, N/m for stiffnesses, J for energies and work. Every value is
immutable; a history is returned whole and no call modifies a previous model,
preload or history.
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
from .dynamics import DynamicBar
from .errors import ModelError, OutputError

_MIN_NORMAL = sys.float_info.min
_MAX_ELEMENTS = 100000
_MAX_STEPS = 100000
_MAX_LOADS = 1000000
_REL = 1e-9
_PHYS = 1e-8
_TIGHT = 1e-12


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


def _integer(value, name):
    if isinstance(value, bool):
        raise ModelError(f"{name} must be an integer, got {value!r}")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(f"{name} must be an integer, got {value!r}") from None
    return result


def _as_tuple(values, name, what):
    if isinstance(values, (str, bytes)):
        raise ModelError(f"{name} must be an iterable of {what}, not text")
    try:
        return tuple(values)
    except TypeError:
        raise ModelError(
            f"{name} must be an iterable of {what}, got {values!r}") from None


@dataclass(frozen=True)
class ContactElement:
    """One linear elastic bar element in SI units.

    `length_m > 0` (m), `area_m2 > 0` (m^2) and `young_pa > 0` (Pa). The
    volume `length_m * area_m2` must stay finite and in the normal f64 range.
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
        """Element volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2

    @property
    def axial_stiffness_n_m(self):
        """Element axial stiffness E * A / L (N/m)."""
        return self.young_pa * self.area_m2 / self.length_m


@dataclass(frozen=True)
class ContactStop:
    """Rigid unilateral stop at a free node in +x, with an initial gap.

    `node` is the 0-based free node index `1 .. n`; `gap_m >= 0` (m) is the
    displacement limit `u_node <= gap_m`.
    """

    node: int
    gap_m: float

    def __post_init__(self):
        node = _integer(self.node, "node")
        if node < 1:
            raise ModelError(
                f"stop node must be a free node index greater than zero, got {node}")
        gap = _number(self.gap_m, "gap_m")
        if gap < 0.0:
            raise ModelError(f"gap_m must be non-negative, got {gap!r}")
        object.__setattr__(self, "node", node)
        object.__setattr__(self, "gap_m", gap)


@dataclass(frozen=True)
class ContactBar:
    """Bar elements in series and rigid stops, ordered from the fixed left end.

    `elements` is an iterable of `ContactElement` or `(length_m, area_m2,
    young_pa)` triples, at least one and at most 100000. `stops` is an
    iterable of `ContactStop` or `(node, gap_m)` pairs (or a mapping from
    free node index to gap), at most one per free node `1 .. n`.
    """

    elements: Tuple[ContactElement, ...]
    stops: Tuple[ContactStop, ...] = ()

    def __post_init__(self):
        items = _as_tuple(self.elements, "elements", "elements")
        if not items:
            raise ModelError("at least one element is required")
        if len(items) > _MAX_ELEMENTS:
            raise ModelError(
                f"at most {_MAX_ELEMENTS} elements are accepted, got {len(items)}")
        normalized = []
        for index, item in enumerate(items):
            if isinstance(item, ContactElement):
                element = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(
                        f"element {index} must be a ContactElement or a triple")
                try:
                    length, area, young = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"element {index} must be a ContactElement or "
                        "(length_m, area_m2, young_pa)") from None
                element = ContactElement(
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
        count = len(normalized)

        if isinstance(self.stops, Mapping):
            raw_stops = list(self.stops.items())
        else:
            raw_stops = _as_tuple(self.stops, "stops",
                                  "ContactStop or (node, gap_m) pairs")
        stops = []
        seen = set()
        for index, item in enumerate(raw_stops):
            if isinstance(item, ContactStop):
                stop = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(
                        f"stop {index} must be a ContactStop or a (node, gap_m) pair")
                try:
                    node, gap = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"stop {index} must be a ContactStop or a (node, gap_m) pair") from None
                stop = ContactStop(node=node, gap_m=gap)
            if stop.node > count:
                raise ModelError(
                    f"stop node {stop.node} is out of range 1..{count}")
            if stop.node in seen:
                raise ModelError(f"duplicate stop for node {stop.node}")
            seen.add(stop.node)
            stops.append(stop)
        object.__setattr__(self, "elements", tuple(normalized))
        object.__setattr__(self, "stops", tuple(stops))

    @classmethod
    def from_plastic_chain(cls, chain, stops=()):
        """Builds a contact bar from a `PlasticChain` and optional stops.

        Only the ordered reference geometry (`length_m`, `area_m2`) and each
        element's elastic modulus `material.young_pa` are transferred. Yield
        stresses, hardening, plastic strains, accumulated plastic strain,
        residual stresses and any plastic history have no representation in
        the linear elastic frictionless contact model and are not transferred.
        """
        if not isinstance(chain, PlasticChain):
            raise ModelError("chain must be a catory.PlasticChain")
        return cls(
            [
                ContactElement(
                    length_m=element.length_m,
                    area_m2=element.area_m2,
                    young_pa=element.material.young_pa)
                for element in chain.elements
            ],
            stops,
        )

    @classmethod
    def from_dynamic_bar(cls, bar, stops=()):
        """Builds a contact bar from a `DynamicBar` and optional stops.

        Only the ordered reference geometry (`length_m`, `area_m2`) and each
        element's elastic modulus `young_pa` are transferred. Densities,
        velocities, accelerations and any dynamic history are not transferred.
        """
        if not isinstance(bar, DynamicBar):
            raise ModelError("bar must be a catory.DynamicBar")
        return cls(
            [
                ContactElement(
                    length_m=element.length_m,
                    area_m2=element.area_m2,
                    young_pa=element.young_pa)
                for element in bar.elements
            ],
            stops,
        )

    @property
    def node_positions_m(self):
        """Tuple of node x coordinates (m), starting at 0 and ending at total length."""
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

    def to_text(self, load_steps):
        """Text model read by the `contact` binary.

        `load_steps` is an iterable of load steps; at least one and at most
        100000 are required. Each step is a mapping `{node: force_n}`, a
        sequence of `(node, force_n)` pairs, a sequence of `n` free-node
        forces (nodes 1..n), a sequence of `n + 1` nodal forces including
        fixed node 0, or `None` for a zero-load step. Forces are signed in +x
        and in N; node 0 loads are accepted and carried to the clamp.
        """
        values = _normalize_loads(self, load_steps)
        return _model_text(self, values)

    def history(self, load_steps, binary=None, workdir=None, timeout=None):
        """Runs the load steps through the Blood `contact` binary.

        Returns an immutable `ContactHistory`. `load_steps` uses the forms
        documented in `to_text`. `binary`: path of the executable (default:
        see README). `workdir`: keep `model.txt` and `results.txt` there.
        `timeout`: seconds.
        """
        values = _normalize_loads(self, load_steps)
        text = _model_text(self, values)
        output = engine.run("contact", text, binary=binary, workdir=workdir,
                            timeout=timeout)
        return ContactHistory(
            bar=self,
            loads_n=values,
            steps=_parse_history(self, values, output),
        )

    def history_from_preload(self, preload, load_steps, binary=None,
                             workdir=None, timeout=None):
        """Runs `load_steps` after checking an elastic static preload field.

        `preload` must be a real `ChainHistory` returned by
        `PlasticChain.history` for a chain with the same ordered element
        lengths, areas and elastic moduli as this bar. The chain history must
        stay purely elastic at every step: any plastic flow, plastic strain,
        accumulated plastic strain or dissipation is refused. Its final nodal
        displacement field must also respect every declaredstop gap.

        The contact binary has no initial-displacement input and the linear
        elastic contact equilibrium is path independent. `load_steps` are
        therefore total nodal loads in the forms documented in `to_text`;
        holding the preload's final right-end force reproduces its final
        displacement field when stops are open, and releasing to zero returns
        the bar to rest. The returned `ContactHistory` is a new immutable
        object; the preload and this bar are unchanged.
        """
        self._check_preload(preload)
        return self.history(
            load_steps, binary=binary, workdir=workdir, timeout=timeout)

    def _check_preload(self, preload):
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
                f"preload chain must have the same number of elements as the "
                f"bar: expected {count}, got {len(chain_elements)}")
        for index, (element, source) in enumerate(
                zip(bar_elements, chain_elements)):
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
        positions = self.node_positions_m
        for node_index, node in enumerate(final.nodes):
            if not isinstance(node, ChainNodeState):
                raise ModelError(
                    f"preload final node {node_index} must be a catory.ChainNodeState")
            if node.index != node_index:
                raise ModelError(
                    f"preload final node order is invalid at index {node_index}")
            scale = max(abs(positions[node_index]), abs(node.x_m))
            if not math.isfinite(node.x_m) or abs(node.x_m - positions[node_index]) > _REL * scale:
                raise ModelError(
                    f"preload final node {node_index} position must match the bar")
        if final.nodes[0].displacement_m != 0.0:
            raise ModelError("preload fixed node 0 must have zero displacement")
        if final.nodes[-1].displacement_m != final.displacement_m:
            raise ModelError(
                "preload final right node displacement must match the step value")
        for element_index, (state, element) in enumerate(
                zip(final.elements, bar_elements)):
            left = final.nodes[element_index]
            right = final.nodes[element_index + 1]
            du = right.displacement_m - left.displacement_m
            expected_strain = du / element.length_m
            rounding_strain = (
                32.0 * sys.float_info.epsilon
                * max(abs(left.displacement_m), abs(right.displacement_m))
                / element.length_m)
            if not (math.isfinite(state.strain)
                    and math.isfinite(expected_strain)
                    and abs(state.strain - expected_strain)
                    <= _PHYS * max(abs(state.strain), abs(expected_strain))
                    + (rounding_strain if math.isfinite(rounding_strain) else 0.0)):
                raise ModelError(
                    f"preload element {element_index} strain is incompatible "
                    "with the nodal displacement field")
            expected_stress = element.young_pa * expected_strain
            if not (math.isfinite(state.stress_pa)
                    and math.isfinite(expected_stress)
                    and abs(state.stress_pa - expected_stress)
                    <= _PHYS * max(abs(state.stress_pa), abs(expected_stress))
                    + element.young_pa * (
                        rounding_strain if math.isfinite(rounding_strain) else 0.0)):
                raise ModelError(
                    f"preload element {element_index} stress is incompatible "
                    "with the nodal displacement field")
            stiffness = element.axial_stiffness_n_m
            if not math.isfinite(stiffness) or not stiffness > 0.0:
                raise ModelError(
                    f"preload element {element_index} stiffness is not finite")
            expected_force = stiffness * du
            if not math.isclose(state.force_n, final.force_n, rel_tol=_PHYS):
                raise ModelError(f"preload element {element_index} disagrees with final force")
            if not (math.isfinite(state.force_n)
                    and math.isfinite(expected_force)
                    and abs(state.force_n - expected_force)
                    <= _PHYS * max(abs(state.force_n), abs(expected_force))
                    + stiffness * (
                        rounding_strain * element.length_m if math.isfinite(rounding_strain) else 0.0)):
                raise ModelError(
                    f"preload element {element_index} force is incompatible "
                    "with the nodal displacement field")
            expected_energy = 0.5 * stiffness * du * du
            if not (math.isfinite(state.stored_energy_j)
                    and math.isfinite(expected_energy)
                    and abs(state.stored_energy_j - expected_energy)
                    <= _PHYS * max(abs(state.stored_energy_j),
                                   abs(expected_energy))):
                raise ModelError(
                    f"preload element {element_index} stored energy is "
                    "incompatible with the nodal displacement field")
        if not math.isclose(final.reaction_left_n, -final.force_n, rel_tol=_PHYS):
            raise ModelError("preload support reaction disagrees with final force")
        if not math.isclose(final.stored_energy_j, math.fsum(
                e.stored_energy_j for e in final.elements), rel_tol=_PHYS):
            raise ModelError("preload stored energy disagrees with element energies")
        displacements = final.node_displacements_m
        for stop in self.stops:
            clearance = stop.gap_m - displacements[stop.node]
            scale = max(abs(stop.gap_m), abs(displacements[stop.node]), 1e-300)
            if clearance < -_REL * scale:
                raise ModelError(
                    f"preload final displacement penetrates stop at node "
                    f"{stop.node}: clearance {clearance!r} m")


def _normalize_loads(bar, load_steps):
    count = len(bar.elements)
    node_count = count + 1
    raw_steps = _as_tuple(load_steps, "load_steps", "load steps")
    if not raw_steps:
        raise ModelError("at least one load step is required")
    if len(raw_steps) > _MAX_STEPS:
        raise ModelError(
            f"at most {_MAX_STEPS} load steps are accepted, got {len(raw_steps)}")
    normalized = []
    load_lines = 0
    for step_index, step in enumerate(raw_steps, 1):
        full = [0.0] * node_count
        if step is None:
            normalized.append(tuple(full))
            continue
        if isinstance(step, Mapping):
            for key, value in step.items():
                node = _integer(key, f"load node at step {step_index}")
                if not 0 <= node <= count:
                    raise ModelError(
                        f"load node {node} is out of range 0..{count} at step {step_index}")
                full[node] = _number(value, f"load at step {step_index} node {node}")
        else:
            if isinstance(step, (str, bytes)):
                raise ModelError(
                    f"load step {step_index} must be a mapping, a sequence of "
                    "(node, force) pairs, a sequence of forces or None, not text")
            try:
                items = tuple(step)
            except TypeError:
                raise ModelError(
                    f"load step {step_index} must be a mapping, a sequence of "
                    "(node, force) pairs, a sequence of forces or None, got "
                    f"{step!r}") from None
            pair_like = all(_is_pair(item) for item in items) if items else False
            if not items:
                pass
            elif pair_like:
                seen = set()
                for item in items:
                    node_raw, force_raw = item
                    node = _integer(
                        node_raw, f"load node at step {step_index}")
                    if not 0 <= node <= count:
                        raise ModelError(
                            f"load node {node} is out of range 0..{count} at "
                            f"step {step_index}")
                    if node in seen:
                        raise ModelError(
                            f"duplicate load for node {node} at step {step_index}")
                    seen.add(node)
                    full[node] = _number(
                        force_raw, f"load at step {step_index} node {node}")
            else:
                numbers = tuple(
                    _number(value, f"load at step {step_index} entry {index}")
                    for index, value in enumerate(items))
                if len(numbers) == node_count:
                    full = list(numbers)
                elif len(numbers) == count:
                    full = [0.0] + list(numbers)
                else:
                    raise ModelError(
                        f"load at step {step_index} must contain {count} free-node "
                        f"forces or {node_count} node forces, got {len(numbers)}")
        load_lines += sum(1 for value in full if value != 0.0)
        if load_lines > _MAX_LOADS:
            raise ModelError(
                f"at most {_MAX_LOADS} load lines are accepted")
        normalized.append(tuple(full))
    return tuple(normalized)


def _is_pair(item):
    if isinstance(item, (str, bytes, Mapping)):
        return False
    try:
        return len(item) == 2
    except TypeError:
        return False


def _model_text(bar, values):
    materials = []
    names = []
    for element in bar.elements:
        try:
            position = materials.index(element.young_pa)
        except ValueError:
            position = len(materials)
            materials.append(element.young_pa)
        names.append(f"material_{position + 1}")
    lines = []
    for position, young in enumerate(materials, 1):
        lines.append(f"material material_{position} {young!r}")
    for element, name in zip(bar.elements, names):
        lines.append(f"element {element.length_m!r} {element.area_m2!r} {name}")
    for stop in bar.stops:
        lines.append(f"stop {stop.node!r} {stop.gap_m!r}")
    for loads in values:
        lines.append("step")
        for node, force in enumerate(loads):
            if force != 0.0:
                lines.append(f"load {node} {force!r}")
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ContactNodeState:
    """Immutable position and displacement of one node at one step, in SI units."""

    index: int
    x_m: float
    displacement_m: float


@dataclass(frozen=True)
class ContactElementState:
    """Immutable element result at one step, in SI units.

    `index` is 0-based; `strain` is dimensionless, `stress_pa` is in Pa,
    `force_n` is the axial force positive in tension (N) and `stored_energy_j`
    is the element elastic energy (J).
    """

    index: int
    strain: float
    stress_pa: float
    force_n: float
    stored_energy_j: float


@dataclass(frozen=True)
class ContactStopState:
    """Immutable rigid stop result at one step, in SI units.

    `gap_m`, `displacement_m` and `clearance_m = gap_m - displacement_m` are in
    m; `contact_force_n` is the non-negative multiplier magnitude in N.
    """

    index: int
    node: int
    gap_m: float
    displacement_m: float
    clearance_m: float
    contact_force_n: float
    is_active: bool

    @property
    def status(self):
        """`"contact"` when the stop is active, `"open"` otherwise."""
        return "contact" if self.is_active else "open"


@dataclass(frozen=True)
class ContactStep:
    """Immutable result of one nodal load step.

    `number` is the 1-based step index. Forces and reactions are in N,
    energies and work terms in J, lengths and displacements in m. `nodes`
    holds all `n + 1` nodes in order, `elements` all `n` elements in order and
    `stops` all declared stops in input order.
    """

    number: int
    loads_n: Tuple[float, ...]
    iterations: int
    active_stops: int
    max_penetration_m: float
    min_gap_m: float
    max_complementarity_n_m: float
    max_equilibrium_residual_n: float
    energy_residual_j: float
    reaction_left_n: float
    total_load_n: float
    total_contact_force_n: float
    stored_energy_j: float
    load_work_term_j: float
    contact_term_j: float
    min_contact_force_n: float
    nodes: Tuple[ContactNodeState, ...]
    elements: Tuple[ContactElementState, ...]
    stops: Tuple[ContactStopState, ...]

    def __post_init__(self):
        object.__setattr__(self, "loads_n", tuple(self.loads_n))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "stops", tuple(self.stops))

    @property
    def node_displacements_m(self):
        """Tuple of nodal displacements (m), including fixed node 0."""
        return tuple(node.displacement_m for node in self.nodes)

    @property
    def element_strains(self):
        """Tuple of element axial strains (dimensionless)."""
        return tuple(element.strain for element in self.elements)

    @property
    def element_stresses_pa(self):
        """Tuple of element axial stresses (Pa)."""
        return tuple(element.stress_pa for element in self.elements)

    @property
    def element_forces_n(self):
        """Tuple of element axial forces (N), positive in tension."""
        return tuple(element.force_n for element in self.elements)

    @property
    def contact_forces_n(self):
        """Tuple of contact multipliers (N), in declared stop order."""
        return tuple(stop.contact_force_n for stop in self.stops)

    @property
    def stop_statuses(self):
        """Tuple of `"contact"` or `"open"` statuses, in declared stop order."""
        return tuple(stop.status for stop in self.stops)


@dataclass(frozen=True)
class ContactHistory:
    """Immutable ordered history returned by `ContactBar.history`."""

    bar: ContactBar
    loads_n: Tuple[Tuple[float, ...], ...]
    steps: Tuple[ContactStep, ...]

    def __post_init__(self):
        object.__setattr__(
            self, "loads_n", tuple(tuple(loads) for loads in self.loads_n))
        object.__setattr__(self, "steps", tuple(self.steps))

    def __iter__(self):
        return iter(self.steps)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, index):
        return self.steps[index]

    @property
    def final_step(self):
        """Last step of the history."""
        return self.steps[-1]

    def resume(self, step_index, binary=None, workdir=None, timeout=None):
        """Replays the remaining load steps from an existing step.

        `step_index` is the 0-based index into `steps`. Because the contact
        equilibrium is path independent, the remaining total nodal loads
        reproduce the same fields with step numbering restarting at 1. The
        original history is unchanged.
        """
        index = _check.index(step_index, len(self.steps), "step")
        return self.bar.history(
            self.loads_n[index:], binary=binary, workdir=workdir, timeout=timeout)


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in contact solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in contact solver output: {line!r}")
    return value


def _output_int(text, line, what):
    try:
        value = int(text)
    except ValueError:
        raise OutputError(
            f"invalid {what} in contact solver output: {line!r}") from None
    if str(value) != text:
        raise OutputError(f"invalid {what} in contact solver output: {line!r}")
    return value


def _close(got, want, scale, label, step, rel=_REL, absolute=0.0):
    if (not math.isfinite(got) or not math.isfinite(want)
            or not math.isfinite(scale) or not math.isfinite(absolute)):
        raise OutputError(
            f"non-finite {label} at step {step} in contact solver output")
    if not abs(got - want) <= rel * max(abs(scale), abs(want)) + max(absolute, 0.0):
        raise OutputError(
            f"inconsistent {label} at step {step}: got {got!r}, expected {want!r}")


def _parse_history(bar, load_values, output):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the contact solver")
    records = []
    for line in output.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            continue
        records.append(line)
    if not records:
        raise OutputError("missing records in contact solver output")
    elements = bar.elements
    stops = bar.stops
    count = len(elements)
    stop_count = len(stops)
    node_count = count + 1
    positions = bar.node_positions_m
    stiffnesses = []
    for element in elements:
        stiffness = element.axial_stiffness_n_m
        if not math.isfinite(stiffness) or not stiffness > 0.0:
            raise OutputError("reference element axial stiffness is not finite")
        stiffnesses.append(stiffness)
    steps = []
    cursor = 0

    def take(step_number, what):
        nonlocal cursor
        if cursor >= len(records):
            raise OutputError(
                f"missing {what} for step {step_number} in contact solver output")
        line = records[cursor]
        cursor += 1
        return line

    for step_number, loads in enumerate(load_values, 1):
        line = take(step_number, "step record")
        fields = line.split()
        if len(fields) != 16 or fields[0] != "step":
            raise OutputError(
                f"unexpected step record in contact solver output: {line!r}")
        if _output_int(fields[1], line, "step index") != step_number:
            raise OutputError(
                f"step out of order in contact solver output: {line!r}")
        iterations = _output_int(fields[2], line, "iteration count")
        if not 1 <= iterations <= 64 + 4 * stop_count:
            raise OutputError(
                f"impossible iteration count in contact solver output: {line!r}")
        active_stops = _output_int(fields[3], line, "active stop count")
        if not 0 <= active_stops <= stop_count:
            raise OutputError(
                f"impossible active stop count in contact solver output: {line!r}")
        (max_penetration, min_gap, max_complementarity,
         max_equilibrium_residual, energy_residual, reaction_left, total_load,
         total_contact, stored_energy, load_work, contact_term,
         min_contact_force) = (
            _output_number(text, line) for text in fields[4:16])
        if (max_penetration < 0.0 or max_complementarity < 0.0
                or max_equilibrium_residual < 0.0 or total_contact < 0.0
                or stored_energy < 0.0 or contact_term < 0.0
                or min_contact_force < 0.0):
            raise OutputError(
                f"negative diagnostic in contact solver output: {line!r}")

        node_states = []
        u_values = []
        for node_index in range(node_count):
            line = take(step_number, f"node {node_index}")
            fields = line.split()
            if len(fields) != 5 or fields[0] != "node":
                raise OutputError(
                    f"unexpected node record in contact solver output: {line!r}")
            if _output_int(fields[1], line, "node step index") != step_number:
                raise OutputError(
                    f"node step out of order in contact solver output: {line!r}")
            if _output_int(fields[2], line, "node index") != node_index:
                raise OutputError(
                    f"node index out of order in contact solver output: {line!r}")
            x = _output_number(fields[3], line)
            u = _output_number(fields[4], line)
            _close(x, positions[node_index],
                   max(abs(x), abs(positions[node_index])),
                   f"node {node_index} position", step_number, rel=_TIGHT)
            if node_index == 0 and u != 0.0:
                raise OutputError(
                    f"fixed node displacement is not zero in contact output: {line!r}")
            u_values.append(u)
            node_states.append(ContactNodeState(
                index=node_index, x_m=x, displacement_m=u))

        element_states = []
        stored_sum = 0.0
        for element_index, element in enumerate(elements):
            line = take(step_number, f"element {element_index}")
            fields = line.split()
            if len(fields) != 7 or fields[0] != "element":
                raise OutputError(
                    f"unexpected element record in contact solver output: {line!r}")
            if _output_int(fields[1], line, "element step index") != step_number:
                raise OutputError(
                    f"element step out of order in contact solver output: {line!r}")
            if _output_int(fields[2], line, "element index") != element_index:
                raise OutputError(
                    f"element index out of order in contact solver output: {line!r}")
            strain, stress, force, energy = (
                _output_number(text, line) for text in fields[3:7])
            left = node_states[element_index]
            right = node_states[element_index + 1]
            du = right.displacement_m - left.displacement_m
            expected_strain = du / element.length_m
            if not math.isfinite(expected_strain):
                raise OutputError(
                    f"non-finite element strain reference at step {step_number}")
            strain_rounding = (
                32.0 * sys.float_info.epsilon
                * max(abs(left.displacement_m), abs(right.displacement_m))
                / element.length_m)
            if not math.isfinite(strain_rounding):
                strain_rounding = 0.0
            _close(strain, expected_strain,
                   max(abs(strain), abs(expected_strain)),
                   f"element {element_index} strain", step_number,
                   rel=_PHYS, absolute=strain_rounding)
            expected_stress = element.young_pa * strain
            if not math.isfinite(expected_stress):
                raise OutputError(
                    f"non-finite element stress reference at step {step_number}")
            _close(stress, expected_stress,
                   max(abs(stress), abs(expected_stress)),
                   f"element {element_index} stress", step_number, rel=_PHYS)
            expected_force = stiffnesses[element_index] * du
            if not math.isfinite(expected_force):
                raise OutputError(
                    f"non-finite element force reference at step {step_number}")
            force_rounding = (
                32.0 * sys.float_info.epsilon
                * max(abs(left.displacement_m), abs(right.displacement_m))
                / element.length_m * stiffnesses[element_index])
            if not math.isfinite(force_rounding):
                force_rounding = 0.0
            _close(force, expected_force,
                   max(abs(force), abs(expected_force)),
                   f"element {element_index} force", step_number,
                   rel=_PHYS, absolute=force_rounding)
            _close(force, element.area_m2 * stress,
                   max(abs(force), abs(element.area_m2 * stress)),
                   f"element {element_index} stress-force relation",
                   step_number, rel=_PHYS)
            expected_energy = 0.5 * expected_force * du
            if not math.isfinite(expected_energy):
                raise OutputError(
                    f"non-finite element energy reference at step {step_number}")
            _close(energy, expected_energy,
                   max(abs(energy), abs(expected_energy)),
                   f"element {element_index} stored energy", step_number,
                   rel=_PHYS)
            stored_sum = stored_sum + energy
            element_states.append(ContactElementState(
                index=element_index, strain=strain, stress_pa=stress,
                force_n=force, stored_energy_j=energy))

        lambda_node = [0.0] * node_count
        stop_states = []
        contact_sum = 0.0
        contact_term_expected = 0.0
        active_count = 0
        max_penetration_expected = 0.0
        min_gap_expected = 0.0
        max_complementarity_expected = 0.0
        min_force_expected = 0.0
        for stop_index, stop in enumerate(stops):
            line = take(step_number, f"stop {stop_index}")
            fields = line.split()
            if len(fields) != 9 or fields[0] != "stop":
                raise OutputError(
                    f"unexpected stop record in contact solver output: {line!r}")
            if _output_int(fields[1], line, "stop step index") != step_number:
                raise OutputError(
                    f"stop step out of order in contact solver output: {line!r}")
            if _output_int(fields[2], line, "stop index") != stop_index:
                raise OutputError(
                    f"stop index out of order in contact solver output: {line!r}")
            node_index = _output_int(fields[3], line, "stop node index")
            if node_index != stop.node:
                raise OutputError(
                    f"stop {stop_index} node does not match the model: {line!r}")
            gap, stop_u, clearance, force = (
                _output_number(text, line) for text in fields[4:8])
            status = fields[8]
            if status not in ("contact", "open"):
                raise OutputError(
                    f"unknown stop status in contact solver output: {line!r}")
            _close(gap, stop.gap_m, max(abs(gap), abs(stop.gap_m)),
                   f"stop {stop_index} gap", step_number, rel=_TIGHT)
            _close(stop_u, u_values[stop.node],
                   max(abs(stop_u), abs(u_values[stop.node])),
                   f"stop {stop_index} displacement", step_number, rel=_PHYS)
            expected_clearance = stop.gap_m - u_values[stop.node]
            clearance_rounding = (
                32.0 * sys.float_info.epsilon
                * max(abs(stop.gap_m), abs(u_values[stop.node])))
            if not math.isfinite(clearance_rounding):
                clearance_rounding = 0.0
            _close(clearance, expected_clearance,
                   max(abs(clearance), abs(expected_clearance)),
                   f"stop {stop_index} clearance", step_number,
                   rel=_PHYS, absolute=clearance_rounding)
            gap_scale = max(abs(stop.gap_m), abs(u_values[stop.node]), 1e-300)
            if clearance < -_PHYS * gap_scale:
                raise OutputError(
                    f"stop {stop_index} penetrates at step {step_number}: "
                    f"clearance {clearance!r} m")
            if force < 0.0:
                raise OutputError(
                    f"negative contact force in contact solver output: {line!r}")
            if status == "contact":
                active_count += 1
                if abs(clearance) > _PHYS * gap_scale:
                    raise OutputError(
                        f"active stop {stop_index} has non-zero clearance at "
                        f"step {step_number}: {clearance!r} m")
            else:
                if force != 0.0:
                    raise OutputError(
                        f"open stop {stop_index} has non-zero contact force at "
                        f"step {step_number}: {force!r} N")
            product = force * clearance
            if (not math.isfinite(product)
                    or abs(product) > _PHYS * abs(force) * gap_scale + 1e-15):
                raise OutputError(
                    f"complementarity violation at stop {stop_index}, step "
                    f"{step_number}: {product!r} N m")
            lambda_node[stop.node] = force
            contact_sum = contact_sum + force
            contact_term_expected = (
                contact_term_expected + force * u_values[stop.node])
            max_penetration_expected = max(
                max_penetration_expected, max(0.0, -clearance))
            if stop_index == 0:
                min_gap_expected = clearance
                min_force_expected = force
            else:
                min_gap_expected = min(min_gap_expected, clearance)
                min_force_expected = min(min_force_expected, force)
            max_complementarity_expected = max(
                max_complementarity_expected, abs(product))
            stop_states.append(ContactStopState(
                index=stop_index, node=stop.node, gap_m=gap,
                displacement_m=stop_u, clearance_m=clearance,
                contact_force_n=force, is_active=status == "contact"))

        if active_stops != active_count:
            raise OutputError(
                f"active stop count mismatch at step {step_number}: "
                f"got {active_stops}, expected {active_count}")

        max_equilibrium = 0.0
        for node_index in range(1, node_count):
            term_left = stiffnesses[node_index - 1] * (
                u_values[node_index] - u_values[node_index - 1])
            term_right = 0.0
            if node_index < count:
                term_right = stiffnesses[node_index] * (
                    u_values[node_index] - u_values[node_index + 1])
            residual = (term_left + term_right - loads[node_index]
                        + lambda_node[node_index])
            local_scale = max(abs(term_left), abs(term_right),
                              abs(loads[node_index]),
                              abs(lambda_node[node_index]))
            # A nearly rigid translation can leave forces of a few ulps
            # of nodal displacement times the adjacent stiffnesses.
            rounding = sum(stiffnesses[i] * (
                math.ulp(u_values[i]) + math.ulp(u_values[i + 1]))
                for i in range(node_index - 1, min(node_index + 1, count)))
            if (not math.isfinite(residual) or not math.isfinite(rounding)
                    or abs(residual) > _PHYS * local_scale + 8 * rounding + 1e-15):
                raise OutputError(
                    f"free-node equilibrium failure at node {node_index}, "
                    f"step {step_number}: residual {residual!r} N")
            max_equilibrium = max(max_equilibrium, abs(residual))
        reaction_expected = (
            stiffnesses[0] * (u_values[0] - u_values[1]) - loads[0])
        if not math.isfinite(reaction_expected):
            raise OutputError(
                f"non-finite left reaction reference at step {step_number}")
        total_load_expected = 0.0
        load_abs = 0.0
        load_work_expected = 0.0
        for node_index in range(node_count):
            total_load_expected = total_load_expected + loads[node_index]
            load_abs = load_abs + abs(loads[node_index])
            load_work_expected = (
                load_work_expected + loads[node_index] * u_values[node_index])
        if not (math.isfinite(total_load_expected)
                and math.isfinite(load_work_expected)):
            raise OutputError(
                f"non-finite load reference at step {step_number}")
        global_residual = (
            reaction_expected + total_load_expected - contact_sum)
        global_scale = max(abs(reaction_expected), abs(total_load_expected),
                           abs(contact_sum), load_abs)
        if (not math.isfinite(global_residual)
                or abs(global_residual) > _PHYS * global_scale + 1e-15):
            raise OutputError(
                f"global equilibrium failure at step {step_number}: "
                f"residual {global_residual!r} N")
        max_equilibrium = max(max_equilibrium, abs(global_residual))

        contact_term_abs = sum(
            abs(state.contact_force_n * u_values[state.node])
            for state in stop_states)
        energy_scale = (2.0 * stored_sum + abs(load_work_expected)
                        + contact_term_abs)
        energy_residual_expected = (
            2.0 * stored_sum - load_work_expected + contact_term_expected)
        if not (math.isfinite(energy_scale)
                and math.isfinite(energy_residual_expected)):
            raise OutputError(
                f"non-finite energy reference at step {step_number}")
        if abs(energy_residual_expected) > _PHYS * energy_scale + 1e-15:
            raise OutputError(
                f"energy identity failure at step {step_number}: "
                f"residual {energy_residual_expected!r} J")

        _close(reaction_left, reaction_expected,
               max(abs(reaction_left), abs(reaction_expected)),
               "left reaction", step_number, rel=_PHYS, absolute=1e-9)
        _close(total_load, total_load_expected,
               max(abs(total_load), abs(total_load_expected)),
               "total load", step_number, rel=_PHYS, absolute=1e-9)
        _close(total_contact, contact_sum,
               max(abs(total_contact), abs(contact_sum)),
               "total contact force", step_number, rel=_PHYS, absolute=1e-9)
        _close(stored_energy, stored_sum,
               max(abs(stored_energy), abs(stored_sum)),
               "stored energy total", step_number, rel=_PHYS, absolute=1e-12)
        _close(load_work, load_work_expected,
               max(abs(load_work), abs(load_work_expected)),
               "load work term", step_number, rel=_PHYS, absolute=1e-12)
        _close(contact_term, contact_term_expected,
               max(abs(contact_term), abs(contact_term_expected)),
               "contact term", step_number, rel=_PHYS, absolute=1e-12)
        _close(max_penetration, max_penetration_expected,
               max(abs(max_penetration), abs(max_penetration_expected)),
               "maximum penetration", step_number, rel=_PHYS, absolute=1e-15)
        _close(min_gap, min_gap_expected,
               max(abs(min_gap), abs(min_gap_expected)),
               "minimum gap", step_number, rel=_PHYS, absolute=1e-15)
        _close(max_complementarity, max_complementarity_expected,
               max(abs(max_complementarity), abs(max_complementarity_expected)),
               "maximum complementarity", step_number, rel=_PHYS, absolute=1e-15)
        _close(max_equilibrium_residual, max_equilibrium,
               max(abs(max_equilibrium_residual), abs(max_equilibrium)),
               "maximum equilibrium residual", step_number, rel=_PHYS,
               absolute=1e-12)
        _close(energy_residual, energy_residual_expected,
               max(abs(energy_residual), abs(energy_residual_expected)),
               "energy residual", step_number, rel=_PHYS, absolute=1e-12)
        _close(min_contact_force, min_force_expected,
               max(abs(min_contact_force), abs(min_force_expected)),
               "minimum contact force", step_number, rel=_PHYS, absolute=1e-9)

        steps.append(ContactStep(
            number=step_number,
            loads_n=tuple(loads),
            iterations=iterations,
            active_stops=active_stops,
            max_penetration_m=max_penetration,
            min_gap_m=min_gap,
            max_complementarity_n_m=max_complementarity,
            max_equilibrium_residual_n=max_equilibrium_residual,
            energy_residual_j=energy_residual,
            reaction_left_n=reaction_left,
            total_load_n=total_load,
            total_contact_force_n=total_contact,
            stored_energy_j=stored_energy,
            load_work_term_j=load_work,
            contact_term_j=contact_term,
            min_contact_force_n=min_contact_force,
            nodes=tuple(node_states),
            elements=tuple(element_states),
            stops=tuple(stop_states),
        ))

    if cursor != len(records):
        raise OutputError(
            f"unexpected extra record in contact solver output: {records[cursor]!r}")
    if len(steps) != len(load_values):
        raise OutputError(
            f"expected {len(load_values)} steps from the contact solver, "
            f"read {len(steps)}")
    return tuple(steps)
