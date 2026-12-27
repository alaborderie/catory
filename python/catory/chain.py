"""One-dimensional nonlinear bar of elastoplastic elements in series.

The Python side validates arguments, writes the documented text model, runs
`plastic chain MODEL_FILE` and reads its records. All finite element and
constitutive computation happens in the Blood binary. SI units: m for lengths
and displacements, m^2 for areas, Pa for stresses and moduli, N for forces,
N/m for tangent stiffness, J for energies. Every value is immutable; a history
is returned whole and no call modifies a previous model or history.
"""

import math
import sys
from dataclasses import dataclass
from typing import Tuple

from . import _check, engine
from .errors import ModelError, OutputError
from .plastic import PlasticMaterial, PlasticState

_MIN_NORMAL = sys.float_info.min
_MAX_ELEMENTS = 100000
_REL = 1e-9


def _number(value, name):
    result = _check.number(value, name)
    if result != 0.0 and abs(result) < _MIN_NORMAL:
        raise ModelError(
            f"{name} must be zero or in the normal f64 range, got {result!r}")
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
class ChainElement:
    """One bar element in SI units.

    `length_m > 0` (m), `area_m2 > 0` (m^2) and `material` is a
    `PlasticMaterial`. The volume `length_m * area_m2` must stay finite and in
    the normal f64 range.
    """

    length_m: float
    area_m2: float
    material: PlasticMaterial

    def __post_init__(self):
        length = _number(self.length_m, "length_m")
        area = _number(self.area_m2, "area_m2")
        if not length > 0.0:
            raise ModelError(f"length_m must be greater than zero, got {length!r}")
        if not area > 0.0:
            raise ModelError(f"area_m2 must be greater than zero, got {area!r}")
        if not isinstance(self.material, PlasticMaterial):
            raise ModelError("material must be a catory.PlasticMaterial")
        volume = length * area
        if not math.isfinite(volume) or not volume >= _MIN_NORMAL:
            raise ModelError(
                f"element volume length_m * area_m2 must be in the normal f64 range, "
                f"got {volume!r}")
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "area_m2", area)

    @property
    def volume_m3(self):
        """Element volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2


@dataclass(frozen=True)
class PlasticChain:
    """Bar elements in series, ordered from the fixed left end to the right end.

    `elements` is an iterable of `ChainElement` or `(length_m, area_m2,
    PlasticMaterial)` triples. At least one and at most 100000 elements are
    accepted. Elements share the same `PlasticMaterial` object or equal values.
    """

    elements: Tuple[ChainElement, ...]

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
            raise ModelError(f"at most {_MAX_ELEMENTS} elements are accepted, got {len(items)}")
        normalized = []
        for index, item in enumerate(items):
            if isinstance(item, ChainElement):
                element = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(f"element {index} must be a ChainElement or a triple")
                try:
                    length, area, material = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"element {index} must be a ChainElement or "
                        "(length_m, area_m2, material)") from None
                element = ChainElement(length_m=length, area_m2=area, material=material)
            normalized.append(element)
        positions = [0.0]
        x = 0.0
        for element in normalized:
            x = x + element.length_m
            if not math.isfinite(x):
                raise ModelError("total bar length is not finite")
            positions.append(x)
        object.__setattr__(self, "elements", tuple(normalized))

    @property
    def node_positions_m(self):
        """Tuple of node x coordinates (m), starting at 0 and ending at the total length."""
        positions = [0.0]
        x = 0.0
        for element in self.elements:
            x = x + element.length_m
            positions.append(x)
        return tuple(positions)

    def to_text(self, displacements):
        """Text model read by `plastic chain MODEL_FILE`.

        `displacements` are prescribed right-end displacements (m) at the end
        of each step. The first increment starts from zero and each later
        increment is `displacement_n - displacement_{n-1}`.
        """
        values = _displacements(displacements)
        materials = []
        names = []
        for element in self.elements:
            try:
                position = materials.index(element.material)
            except ValueError:
                position = len(materials)
                materials.append(element.material)
            names.append(f"material_{position + 1}")
        lines = []
        for position, material in enumerate(materials, 1):
            lines.append(
                f"material material_{position} {material.young_pa!r} "
                f"{material.initial_yield_pa!r} {material.hardening_pa!r}")
        for element, name in zip(self.elements, names):
            lines.append(f"element {element.length_m!r} {element.area_m2!r} {name}")
        lines.extend(f"displacement {value!r}" for value in values)
        return "\n".join(lines) + "\n"

    def history(self, displacements, binary=None, workdir=None, timeout=None):
        """Runs the displacement history through the Blood binary.

        Returns an immutable `ChainHistory`. `displacements` prescribes the
        right-end displacement (m) at the end of every step. `binary`: path of
        the executable (default: see README). `workdir`: keep `model.txt` and
        `results.txt` there. `timeout`: seconds.
        """
        values = _displacements(displacements)
        text = self.to_text(values)
        output = engine.run("plastic", text, binary=binary, workdir=workdir,
                            timeout=timeout, subcommand="chain")
        return ChainHistory(chain=self, steps=_parse_history(self, values, output))


@dataclass(frozen=True)
class ChainNodeState:
    """Immutable position and prescribed or solved displacement of one node."""

    index: int
    x_m: float
    displacement_m: float


@dataclass(frozen=True)
class ChainElementState:
    """Immutable result of one element in one step.

    `index` is 0-based. `strain` is the total axial strain (dimensionless),
    `stress_pa`, `current_yield_pa` and `consistent_tangent_pa` are in Pa.
    `stored_energy_j`, `step_dissipation_j` and `cumulative_dissipation_j` are
    integrated over the element volume in J; `force_n` is in N.
    `state` is the immutable `PlasticState` of the element, with dissipation
    per unit volume in J/m^3.
    """

    index: int
    strain: float
    stress_pa: float
    state: PlasticState
    current_yield_pa: float
    consistent_tangent_pa: float
    stored_energy_j: float
    step_dissipation_j: float
    cumulative_dissipation_j: float
    force_n: float
    is_plastic: bool

    @property
    def total_strain(self):
        """Total axial strain (dimensionless)."""
        return self.strain

    @property
    def plastic_strain(self):
        """Signed plastic strain (dimensionless)."""
        return self.state.plastic_strain

    @property
    def accumulated_plastic_strain(self):
        """Accumulated plastic strain alpha >= 0 (dimensionless)."""
        return self.state.accumulated_plastic_strain

    @property
    def cumulative_dissipation_j_m3(self):
        """Cumulative dissipation density in J/m^3."""
        return self.state.cumulative_dissipation_j_m3

    @property
    def regime(self):
        """`"plastic"` or `"elastic"`, as written by the solver."""
        return "plastic" if self.is_plastic else "elastic"


@dataclass(frozen=True)
class ChainStep:
    """Immutable result of one prescribed right-end displacement step.

    `number` is the 1-based step index. Displacements are in m, forces and
    residual in N, tangent stiffness in N/m, energies and work in J. `nodes`
    holds all `n + 1` nodes in order and `elements` all `n` elements in order.
    """

    number: int
    displacement_m: float
    iterations: int
    residual_n: float
    force_n: float
    reaction_left_n: float
    tangent_stiffness_n_m: float
    stored_energy_j: float
    step_dissipation_j: float
    cumulative_dissipation_j: float
    trapezoid_work_j: float
    nodes: Tuple[ChainNodeState, ...]
    elements: Tuple[ChainElementState, ...]

    @property
    def node_displacements_m(self):
        """Tuple of nodal displacements (m), from the fixed end to the right end."""
        return tuple(node.displacement_m for node in self.nodes)

    @property
    def element_forces_n(self):
        """Tuple of element axial forces (N), positive in tension."""
        return tuple(element.force_n for element in self.elements)


@dataclass(frozen=True)
class ChainHistory:
    """Immutable ordered history returned by `PlasticChain.history`."""

    chain: PlasticChain
    steps: Tuple[ChainStep, ...]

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
    def initial_states(self):
        """Zero `PlasticState` for each element before the first step."""
        return tuple(PlasticState.initial() for _ in self.chain.elements)

    @property
    def final_step(self):
        """Last step of the history."""
        return self.steps[-1]


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in plastic chain solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in plastic chain solver output: {line!r}")
    return value


def _output_int(text, line, what):
    try:
        value = int(text)
    except ValueError:
        raise OutputError(
            f"invalid {what} in plastic chain solver output: {line!r}") from None
    if str(value) != text:
        raise OutputError(f"invalid {what} in plastic chain solver output: {line!r}")
    return value


def _close(got, want, scale, label, step, rel=_REL):
    if not abs(got - want) <= rel * max(abs(scale), abs(want)):
        raise OutputError(
            f"inconsistent {label} at step {step}: got {got!r}, expected {want!r}")


def _parse_history(chain, displacements, output):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the plastic chain solver")
    records = []
    for line in output.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in plastic chain solver output: {line!r}")
        if line.startswith("#"):
            continue
        records.append(line)
    elements = chain.elements
    count = len(elements)
    positions = chain.node_positions_m
    previous_elements = None
    previous_displacement = 0.0
    previous_force = 0.0
    previous_work = 0.0
    previous_cumulative = 0.0
    steps = []
    cursor = 0

    def take(step_index, what):
        nonlocal cursor
        if cursor >= len(records):
            raise OutputError(
                f"missing {what} for step {step_index} in plastic chain solver output")
        line = records[cursor]
        cursor += 1
        return line

    for step_number, target in enumerate(displacements, 1):
        line = take(step_number, "step record")
        fields = line.split()
        if len(fields) != 12 or fields[0] != "step":
            raise OutputError(f"unexpected step record in plastic chain solver output: {line!r}")
        if fields[1] != str(step_number):
            raise OutputError(f"step out of order in plastic chain solver output: {line!r}")
        displacement = _output_number(fields[2], line)
        if displacement != target:
            raise OutputError(
                f"plastic chain solver echoed displacement {displacement!r} "
                f"instead of {target!r} at step {step_number}")
        iterations = _output_int(fields[3], line, "iteration count")
        if not 1 <= iterations <= 60:
            raise OutputError(f"impossible iteration count in plastic chain output: {line!r}")
        (residual_n, force_n, reaction_left_n, tangent_stiffness_n_m, stored_energy_j,
         step_dissipation_j, cumulative_dissipation_j, trapezoid_work_j) = (
            _output_number(text, line) for text in fields[4:12])
        if residual_n < 0.0:
            raise OutputError(f"negative residual in plastic chain solver output: {line!r}")
        if (stored_energy_j < 0.0 or step_dissipation_j < 0.0
                or cumulative_dissipation_j < 0.0 or tangent_stiffness_n_m < 0.0):
            raise OutputError(f"negative energy or stiffness in plastic chain output: {line!r}")
        if cumulative_dissipation_j < previous_cumulative - (
                _REL * max(cumulative_dissipation_j, previous_cumulative)):
            raise OutputError(
                f"decreasing cumulative dissipation in plastic chain output: {line!r}")

        node_states = []
        for node_index in range(count + 1):
            line = take(step_number, f"node {node_index}")
            fields = line.split()
            if len(fields) != 5 or fields[0] != "node":
                raise OutputError(
                    f"unexpected node record in plastic chain solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"node step out of order in plastic chain solver output: {line!r}")
            if fields[2] != str(node_index):
                raise OutputError(
                    f"node index out of order in plastic chain solver output: {line!r}")
            x = _output_number(fields[3], line)
            u = _output_number(fields[4], line)
            _close(x, positions[node_index],
                   max(abs(positions[node_index]), abs(x), positions[-1]),
                   f"node {node_index} position", step_number, rel=1e-12)
            if node_index == 0 and u != 0.0:
                raise OutputError(
                    f"fixed node displacement is not zero in plastic chain output: {line!r}")
            if node_index == count and u != target:
                raise OutputError(
                    f"right node displacement differs from the prescribed value: {line!r}")
            node_states.append(ChainNodeState(index=node_index, x_m=x, displacement_m=u))

        element_states = []
        element_stiffnesses = []
        for element_index, element in enumerate(elements):
            line = take(step_number, f"element {element_index}")
            fields = line.split()
            if len(fields) != 14 or fields[0] != "element":
                raise OutputError(
                    f"unexpected element record in plastic chain solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"element step out of order in plastic chain solver output: {line!r}")
            if fields[2] != str(element_index):
                raise OutputError(
                    f"element index out of order in plastic chain solver output: {line!r}")
            (strain, stress, plastic_strain, alpha, current_yield, tangent,
             stored_j, step_diss_j, cumulative_j, force) = (
                _output_number(text, line) for text in fields[3:13])
            regime = fields[13]
            if regime not in ("elastic", "plastic"):
                raise OutputError(
                    f"unknown regime in plastic chain solver output: {line!r}")
            if alpha < 0.0 or cumulative_j < 0.0 or step_diss_j < 0.0 or stored_j < 0.0:
                raise OutputError(
                    f"negative plastic state or energy in plastic chain output: {line!r}")
            if not current_yield > 0.0 or tangent < 0.0:
                raise OutputError(
                    f"invalid yield stress or tangent in plastic chain output: {line!r}")

            material = element.material
            volume = element.volume_m3
            expected_strain = (
                (node_states[element_index + 1].displacement_m
                 - node_states[element_index].displacement_m) / element.length_m)
            if not math.isfinite(expected_strain):
                raise OutputError(
                    f"non-finite element strain from nodal displacements at step {step_number}")
            _close(strain, expected_strain,
                   max(abs(strain), abs(expected_strain)),
                   f"element {element_index} strain", step_number, rel=1e-12)
            expected_force = element.area_m2 * stress
            if not math.isfinite(expected_force):
                raise OutputError(
                    f"non-finite element force from stress at step {step_number}")
            _close(force, expected_force, max(abs(force), abs(expected_force)),
                   f"element {element_index} force", step_number, rel=1e-12)
            stiffness = element.area_m2 * tangent / element.length_m
            if not math.isfinite(stiffness):
                raise OutputError(
                    f"non-finite element tangent stiffness at step {step_number}")
            element_stiffnesses.append(stiffness)

            if previous_elements is None:
                previous_strain = 0.0
                previous = ChainElementState(
                    index=element_index, strain=0.0, stress_pa=0.0,
                    state=PlasticState.initial(), current_yield_pa=0.0,
                    consistent_tangent_pa=0.0, stored_energy_j=0.0,
                    step_dissipation_j=0.0, cumulative_dissipation_j=0.0,
                    force_n=0.0, is_plastic=False)
            else:
                previous = previous_elements[element_index]
                previous_strain = previous.strain
            strain_increment = strain - previous_strain
            if not math.isfinite(strain_increment):
                raise OutputError(
                    f"non-finite strain increment at step {step_number}")
            flow = abs(plastic_strain - previous.plastic_strain)
            if (abs(plastic_strain) > alpha + _REL * alpha
                    or not math.isclose(alpha, previous.accumulated_plastic_strain + flow,
                                        rel_tol=_REL, abs_tol=0.0)):
                raise OutputError(
                    f"inconsistent plastic strain for element {element_index} "
                    f"at step {step_number}")
            if (not math.isclose(cumulative_j,
                                 previous.cumulative_dissipation_j + step_diss_j,
                                 rel_tol=_REL, abs_tol=0.0)):
                raise OutputError(
                    f"inconsistent cumulative dissipation for element {element_index} "
                    f"at step {step_number}")
            expected_dissipation = (
                material.initial_yield_pa * alpha * volume)
            if not math.isfinite(expected_dissipation):
                raise OutputError(
                    f"non-finite reference dissipation at step {step_number}")
            _close(cumulative_j, expected_dissipation,
                   max(abs(cumulative_j), abs(expected_dissipation)),
                   f"element {element_index} cumulative dissipation", step_number)
            expected_yield = material.initial_yield_pa + material.hardening_pa * alpha
            _close(current_yield, expected_yield,
                   max(abs(current_yield), abs(expected_yield)),
                   f"element {element_index} yield stress", step_number)
            # Plastic unloading can cancel nearly equal strain components.
            elastic_stress = material.young_pa * (strain - plastic_strain)
            rounding = (32 * sys.float_info.epsilon * max(abs(strain), abs(plastic_strain))
                        * material.young_pa)
            if (not math.isfinite(elastic_stress) or not math.isfinite(rounding)
                    or abs(stress - elastic_stress) > rounding + _REL * abs(stress)):
                raise OutputError(
                    f"inconsistent elastic strain and stress for element {element_index} "
                    f"at step {step_number}")
            if abs(stress) > current_yield * (1 + _REL) + rounding:
                raise OutputError(
                    f"stress exceeds yield for element {element_index} at step {step_number}")
            if regime == "plastic":
                signed_yield = math.copysign(current_yield, plastic_strain - previous.plastic_strain)
                _close(stress, signed_yield, current_yield,
                       f"element {element_index} plastic flow stress", step_number)
            stored_density = (
                stress * stress / (2.0 * material.young_pa)
                + 0.5 * material.hardening_pa * alpha * alpha)
            expected_stored = stored_density * volume
            if not math.isfinite(expected_stored):
                raise OutputError(
                    f"non-finite reference stored energy at step {step_number}")
            _close(stored_j, expected_stored,
                   max(abs(stored_j), abs(expected_stored)),
                   f"element {element_index} stored energy", step_number)
            if regime == "elastic":
                expected_tangent = material.young_pa
                if (alpha != previous.accumulated_plastic_strain
                        or plastic_strain != previous.plastic_strain
                        or step_diss_j != 0.0
                        or cumulative_j != previous.cumulative_dissipation_j):
                    raise OutputError(
                        f"elastic step changed plastic state for element {element_index} "
                        f"at step {step_number}")
            else:
                expected_tangent = (
                    material.young_pa * material.hardening_pa
                    / (material.young_pa + material.hardening_pa)
                    if material.hardening_pa > 0.0 else 0.0)
                if not (step_diss_j > 0.0
                        and alpha > previous.accumulated_plastic_strain
                        and flow > 0.0 and strain_increment != 0.0
                        and (plastic_strain > previous.plastic_strain)
                        == (strain_increment > 0.0)):
                    raise OutputError(
                        f"plastic step without plastic evolution for element "
                        f"{element_index} at step {step_number}")
            _close(tangent, expected_tangent,
                   max(abs(tangent), abs(expected_tangent)),
                   f"element {element_index} tangent", step_number)
            state = PlasticState(
                total_strain=strain,
                plastic_strain=plastic_strain,
                accumulated_plastic_strain=alpha,
                cumulative_dissipation_j_m3=cumulative_j / volume,
            )
            if not math.isfinite(state.cumulative_dissipation_j_m3):
                raise OutputError(
                    f"non-finite dissipation density at step {step_number}")
            element_states.append(ChainElementState(
                index=element_index,
                strain=strain,
                stress_pa=stress,
                state=state,
                current_yield_pa=current_yield,
                consistent_tangent_pa=tangent,
                stored_energy_j=stored_j,
                step_dissipation_j=step_diss_j,
                cumulative_dissipation_j=cumulative_j,
                force_n=force,
                is_plastic=regime == "plastic",
            ))

        equilibrium_scale = max(
            [abs(previous_force), abs(force_n), abs(reaction_left_n)]
            + [abs(item.force_n) for item in element_states])
        _close(force_n, element_states[-1].force_n,
               max(abs(force_n), abs(element_states[-1].force_n)),
               "right force and last element force", step_number, rel=1e-12)
        _close(reaction_left_n, -element_states[0].force_n,
               max(abs(reaction_left_n), abs(element_states[0].force_n)),
               "left reaction and first element force", step_number, rel=1e-12)
        # Match the local cancellation bound in Blood. A hold may retain
        # the previous accepted residual when the force scale collapses.
        tolerance = _REL * equilibrium_scale
        if steps and target == previous_displacement:
            tolerance = max(tolerance, steps[-1].residual_n)
        max_residual = 0.0
        previous_bound = 0.0
        for index, element in enumerate(elements):
            magnitude = max(abs(node_states[index].displacement_m),
                            abs(node_states[index + 1].displacement_m))
            bound = (8 * sys.float_info.epsilon * magnitude / element.length_m
                     * element.material.young_pa * element.area_m2)
            if not math.isfinite(bound):
                bound = 0.0
            if index:
                gap = abs(element_states[index].force_n - element_states[index - 1].force_n)
                if gap > max(tolerance, previous_bound, bound):
                    raise OutputError(f"force equilibrium failure at node {index}, step {step_number}")
                max_residual = max(max_residual, gap)
            previous_bound = bound
        _close(residual_n, max_residual, max(residual_n, max_residual),
               "maximum nodal residual", step_number)
        stored_total = 0.0
        step_diss_total = 0.0
        cumulative_total = 0.0
        for item in element_states:
            stored_total = stored_total + item.stored_energy_j
            step_diss_total = step_diss_total + item.step_dissipation_j
            cumulative_total = cumulative_total + item.cumulative_dissipation_j
        for got, want, label in (
                (stored_energy_j, stored_total, "stored energy total"),
                (step_dissipation_j, step_diss_total, "step dissipation total"),
                (cumulative_dissipation_j, cumulative_total, "cumulative dissipation total")):
            _close(got, want, max(abs(got), abs(want)), label, step_number)
        if all(value > 0.0 for value in element_stiffnesses):
            compliance = 0.0
            for stiffness in element_stiffnesses:
                compliance = compliance + 1.0 / stiffness
            if not math.isfinite(compliance) or compliance <= 0.0:
                raise OutputError(
                    f"inconsistent series tangent compliance at step {step_number}")
            expected_stiffness = 1.0 / compliance
            if not math.isfinite(expected_stiffness):
                raise OutputError(
                    f"inconsistent series tangent stiffness at step {step_number}")
        else:
            expected_stiffness = 0.0
        _close(tangent_stiffness_n_m, expected_stiffness,
               max(abs(tangent_stiffness_n_m), abs(expected_stiffness)),
               "global tangent stiffness", step_number)
        expected_work = (
            previous_work
            + 0.5 * (previous_force + force_n) * (target - previous_displacement))
        if not math.isfinite(expected_work):
            raise OutputError(f"non-finite trapezoidal work at step {step_number}")
        _close(trapezoid_work_j, expected_work,
               max(abs(trapezoid_work_j), abs(expected_work)),
               "trapezoidal work", step_number)

        steps.append(ChainStep(
            number=step_number,
            displacement_m=displacement,
            iterations=iterations,
            residual_n=residual_n,
            force_n=force_n,
            reaction_left_n=reaction_left_n,
            tangent_stiffness_n_m=tangent_stiffness_n_m,
            stored_energy_j=stored_energy_j,
            step_dissipation_j=step_dissipation_j,
            cumulative_dissipation_j=cumulative_dissipation_j,
            trapezoid_work_j=trapezoid_work_j,
            nodes=tuple(node_states),
            elements=tuple(element_states),
        ))
        previous_elements = element_states
        previous_displacement = target
        previous_force = force_n
        previous_work = trapezoid_work_j
        previous_cumulative = cumulative_dissipation_j

    if cursor != len(records):
        raise OutputError(
            f"unexpected extra record in plastic chain solver output: {records[cursor]!r}")
    if len(steps) != len(displacements):
        raise OutputError(
            f"expected {len(displacements)} steps from the plastic chain solver, "
            f"read {len(steps)}")
    return tuple(steps)
