"""One-dimensional finite-strain hyperelastic bar in series.

The Python side validates arguments, writes the documented text model, runs
the Blood `finite_strain` binary and reads its records. All finite element and
constitutive computation happens in the binary. SI units: m for lengths and
displacements, m^2 for areas, Pa for stresses and moduli, N for forces, N/m for
tangent stiffness, J for energies and work. Every value is immutable; a history
is returned whole and no call modifies a previous model or history.
"""

import math
import sys
from dataclasses import dataclass
from typing import Tuple

from . import _check, engine
from .chain import PlasticChain
from .errors import ModelError, OutputError

_MIN_NORMAL = sys.float_info.min
_MAX_ELEMENTS = 100000
_MAX_NEWTON = 60
_REL = 1e-9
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
class FiniteStrainElement:
    """One hyperelastic bar element in SI units.

    `length_m > 0` (m), `area_m2 > 0` (m^2) and `young_pa > 0` (Pa, the
    small-strain Young's modulus). The volume `length_m * area_m2` must stay
    finite and in the normal f64 range.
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
                f"element volume length_m * area_m2 must be in the normal f64 range, "
                f"got {volume!r}")
        object.__setattr__(self, "length_m", length)
        object.__setattr__(self, "area_m2", area)
        object.__setattr__(self, "young_pa", young)

    @property
    def volume_m3(self):
        """Element reference volume length_m * area_m2 (m^3)."""
        return self.length_m * self.area_m2


@dataclass(frozen=True)
class FiniteStrainBar:
    """Bar elements in series, ordered from the fixed left end to the right end.

    `elements` is an iterable of `FiniteStrainElement` or `(length_m, area_m2,
    young_pa)` triples. At least one and at most 100000 elements are accepted.
    """

    elements: Tuple[FiniteStrainElement, ...]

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
            if isinstance(item, FiniteStrainElement):
                element = item
            else:
                if isinstance(item, (str, bytes)):
                    raise ModelError(
                        f"element {index} must be a FiniteStrainElement or a triple")
                try:
                    length, area, young = item
                except (TypeError, ValueError):
                    raise ModelError(
                        f"element {index} must be a FiniteStrainElement or "
                        "(length_m, area_m2, young_pa)") from None
                element = FiniteStrainElement(
                    length_m=length, area_m2=area, young_pa=young)
            normalized.append(element)
        x = 0.0
        for element in normalized:
            x = x + element.length_m
            if not math.isfinite(x):
                raise ModelError("total bar length is not finite")
        object.__setattr__(self, "elements", tuple(normalized))

    @classmethod
    def from_plastic_chain(cls, chain):
        """Builds a finite-strain bar from a `PlasticChain`.

        The chain contributes only its reference geometry (`length_m`,
        `area_m2` per element, in order) and each element's elastic modulus
        `material.young_pa`. Two chains with the same geometry and ordered
        moduli produce equal bars, whatever their yield stresses, hardening or
        loading history.

        No plastic state is transferred: `initial_yield_pa`, `hardening_pa`,
        `PlasticState`, `PlasticHistory`, accumulated plastic strain and
        residual stress have no representation in the hyperelastic model. The
        hyperelastic bar starts stress-free at zero displacement; use
        `chain.history(...).displacements` to replay the same displacement
        history. Do not use this transfer to continue a plastic state.
        """
        if not isinstance(chain, PlasticChain):
            raise ModelError("chain must be a catory.PlasticChain")
        return cls(
            FiniteStrainElement(
                length_m=element.length_m,
                area_m2=element.area_m2,
                young_pa=element.material.young_pa)
            for element in chain.elements)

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
        """Text model read by `finite_strain MODEL_FILE`.

        `displacements` are prescribed right-end displacements (m) at the end
        of each step. Each step is an absolute target; the initial state is
        zero displacement and zero stress.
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
        lines.extend(f"displacement {value!r}" for value in values)
        return "\n".join(lines) + "\n"

    def history(self, displacements, binary=None, workdir=None, timeout=None):
        """Runs the displacement history through the Blood `finite_strain` binary.

        Returns an immutable `FiniteStrainHistory`. `displacements` prescribes
        the right-end displacement (m) at the end of every step. `binary`: path
        of the executable (default: see README). `workdir`: keep `model.txt`
        and `results.txt` there. `timeout`: seconds.
        """
        values = _displacements(displacements)
        text = self.to_text(values)
        output = engine.run("finite_strain", text, binary=binary, workdir=workdir,
                            timeout=timeout)
        return FiniteStrainHistory(
            bar=self, steps=_parse_history(self, values, output))


@dataclass(frozen=True)
class FiniteStrainNodeState:
    """Immutable position, displacement and residual of one node."""

    index: int
    x_m: float
    displacement_m: float
    residual_n: float


@dataclass(frozen=True)
class FiniteStrainElementState:
    """Immutable hyperelastic result of one element in one step.

    `index` is 0-based. `stretch` is F > 0 (dimensionless), `strain` is
    F - 1, `nominal_stress_pa` is P(F) with respect to the reference area and
    `tangent_pa` is C(F) = dP/dF. `stiffness_n_m` is A C / L, `force_n` is
    A P, `current_length_m` is L F, `energy_density_j_m3` is W(F) and
    `energy_j` is the element stored energy integrated over L A.
    """

    index: int
    stretch: float
    strain: float
    nominal_stress_pa: float
    tangent_pa: float
    stiffness_n_m: float
    force_n: float
    current_length_m: float
    energy_density_j_m3: float
    energy_j: float


@dataclass(frozen=True)
class FiniteStrainStep:
    """Immutable result of one prescribed right-end displacement step.

    `number` is the 1-based step index. Displacements are in m, forces and
    residuals in N, tangent stiffness in N/m, energies and work in J. `nodes`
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
    trapezoid_work_j: float
    nodes: Tuple[FiniteStrainNodeState, ...]
    elements: Tuple[FiniteStrainElementState, ...]

    @property
    def node_displacements_m(self):
        """Tuple of nodal displacements (m), from the fixed end to the right end."""
        return tuple(node.displacement_m for node in self.nodes)

    @property
    def element_forces_n(self):
        """Tuple of element nominal forces (N), positive in tension."""
        return tuple(element.force_n for element in self.elements)

    @property
    def element_stretches(self):
        """Tuple of element stretches F (dimensionless)."""
        return tuple(element.stretch for element in self.elements)


@dataclass(frozen=True)
class FiniteStrainHistory:
    """Immutable ordered history returned by `FiniteStrainBar.history`."""

    bar: FiniteStrainBar
    steps: Tuple[FiniteStrainStep, ...]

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


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(
            f"not a number in finite_strain solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(
            f"non-finite value in finite_strain solver output: {line!r}")
    return value


def _output_int(text, line, what):
    try:
        value = int(text)
    except ValueError:
        raise OutputError(
            f"invalid {what} in finite_strain solver output: {line!r}") from None
    if str(value) != text:
        raise OutputError(
            f"invalid {what} in finite_strain solver output: {line!r}")
    return value


def _close(got, want, scale, label, step, rel=_REL):
    if (not math.isfinite(got) or not math.isfinite(want)
            or not math.isfinite(scale)):
        raise OutputError(
            f"non-finite {label} at step {step} in finite_strain solver output")
    if not abs(got - want) <= rel * max(abs(scale), abs(want)):
        raise OutputError(
            f"inconsistent {label} at step {step}: got {got!r}, expected {want!r}")


def _energy_density(young, strain):
    """Scale before squaring so a small strain can have a finite elastic energy."""
    if abs(strain) <= 0.01:
        h = 1.0 / 6.0
        h = h * strain - 2.0 / 11.0
        h = h * strain + 1.0 / 5.0
        h = h * strain - 2.0 / 9.0
        h = h * strain + 1.0 / 4.0
        h = h * strain - 2.0 / 7.0
        h = h * strain + 1.0 / 3.0
        h = h * strain - 2.0 / 5.0
        h = h * strain + 1.0 / 2.0
        h = h * strain - 2.0 / 3.0
        h = h * strain + 2.0
        return (0.25 * young) * (strain * h) * strain
    return 0.25 * young * (strain * (2.0 + strain) - 2.0 * math.log1p(strain))


def _parse_history(bar, displacements, output):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the finite_strain solver")
    records = []
    for line in output.splitlines():
        if not line.strip():
            raise OutputError(
                f"blank line in finite_strain solver output: {line!r}")
        if line.startswith("#"):
            continue
        records.append(line)
    elements = bar.elements
    count = len(elements)
    positions = bar.node_positions_m
    previous_displacement = 0.0
    previous_force = 0.0
    previous_work = 0.0
    steps = []
    cursor = 0

    def take(step_index, what):
        nonlocal cursor
        if cursor >= len(records):
            raise OutputError(
                f"missing {what} for step {step_index} in finite_strain solver output")
        line = records[cursor]
        cursor += 1
        return line

    for step_number, target in enumerate(displacements, 1):
        line = take(step_number, "step record")
        fields = line.split()
        if len(fields) != 10 or fields[0] != "step":
            raise OutputError(
                f"unexpected step record in finite_strain solver output: {line!r}")
        if fields[1] != str(step_number):
            raise OutputError(
                f"step out of order in finite_strain solver output: {line!r}")
        displacement = _output_number(fields[2], line)
        if displacement != target:
            raise OutputError(
                f"finite_strain solver echoed displacement {displacement!r} "
                f"instead of {target!r} at step {step_number}")
        iterations = _output_int(fields[3], line, "iteration count")
        if not 0 <= iterations <= _MAX_NEWTON:
            raise OutputError(
                f"impossible iteration count in finite_strain output: {line!r}")
        (residual_n, force_n, reaction_left_n, tangent_stiffness_n_m,
         stored_energy_j, trapezoid_work_j) = (
            _output_number(text, line) for text in fields[4:10])
        if residual_n < 0.0:
            raise OutputError(
                f"negative residual in finite_strain solver output: {line!r}")
        if tangent_stiffness_n_m <= 0.0:
            raise OutputError(
                f"non-positive tangent stiffness in finite_strain output: {line!r}")
        if stored_energy_j < 0.0:
            raise OutputError(
                f"negative stored energy in finite_strain solver output: {line!r}")

        node_states = []
        for node_index in range(count + 1):
            line = take(step_number, f"node {node_index}")
            fields = line.split()
            if len(fields) != 6 or fields[0] != "node":
                raise OutputError(
                    f"unexpected node record in finite_strain solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"node step out of order in finite_strain solver output: {line!r}")
            if fields[2] != str(node_index):
                raise OutputError(
                    f"node index out of order in finite_strain solver output: {line!r}")
            x = _output_number(fields[3], line)
            u = _output_number(fields[4], line)
            node_residual = _output_number(fields[5], line)
            _close(x, positions[node_index],
                   max(abs(positions[node_index]), abs(x), positions[-1]),
                   f"node {node_index} position", step_number, rel=_TIGHT)
            if node_index == 0 and u != 0.0:
                raise OutputError(
                    f"fixed node displacement is not zero in finite_strain output: {line!r}")
            if node_index == count and u != target:
                raise OutputError(
                    f"right node displacement differs from the prescribed value: {line!r}")
            node_states.append(FiniteStrainNodeState(
                index=node_index, x_m=x, displacement_m=u,
                residual_n=node_residual))

        element_states = []
        for element_index, element in enumerate(elements):
            line = take(step_number, f"element {element_index}")
            fields = line.split()
            if len(fields) != 12 or fields[0] != "element":
                raise OutputError(
                    f"unexpected element record in finite_strain solver output: {line!r}")
            if fields[1] != str(step_number):
                raise OutputError(
                    f"element step out of order in finite_strain solver output: {line!r}")
            if fields[2] != str(element_index):
                raise OutputError(
                    f"element index out of order in finite_strain solver output: {line!r}")
            (stretch, strain, nominal, tangent, stiffness, force, current_length,
             energy_density, energy) = (
                _output_number(text, line) for text in fields[3:12])
            if not stretch > 0.0 or not current_length > 0.0:
                raise OutputError(
                    f"non-positive stretch or current length in finite_strain output: {line!r}")
            if not tangent > 0.0 or not stiffness > 0.0:
                raise OutputError(
                    f"non-positive tangent in finite_strain output: {line!r}")
            if energy_density < 0.0 or energy < 0.0:
                raise OutputError(
                    f"negative energy in finite_strain solver output: {line!r}")

            expected_strain = (
                (node_states[element_index + 1].displacement_m
                 - node_states[element_index].displacement_m) / element.length_m)
            if not math.isfinite(expected_strain):
                raise OutputError(
                    f"non-finite element strain from nodal displacements at step {step_number}")
            expected_stretch = 1.0 + expected_strain
            if not math.isfinite(expected_stretch) or not expected_stretch > 0.0:
                raise OutputError(
                    f"non-positive element stretch from nodal displacements at step {step_number}")
            _close(strain, expected_strain,
                   max(abs(strain), abs(expected_strain)),
                   f"element {element_index} strain", step_number, rel=_TIGHT)
            _close(stretch, expected_stretch,
                   max(abs(stretch), abs(expected_stretch)),
                   f"element {element_index} stretch", step_number, rel=_TIGHT)

            young = element.young_pa
            numerator = strain * (2.0 + strain)
            if not math.isfinite(numerator):
                raise OutputError(
                    f"non-finite stress factor at step {step_number}")
            expected_nominal = 0.5 * young * (numerator / expected_stretch)
            inverse = 1.0 / expected_stretch
            expected_tangent = 0.5 * young * (1.0 + inverse * inverse)
            expected_density = _energy_density(young, expected_strain)
            if not math.isfinite(expected_density):
                raise OutputError(
                    f"non-finite reference energy density at step {step_number}")
            _close(nominal, expected_nominal,
                   max(abs(nominal), abs(expected_nominal)),
                   f"element {element_index} nominal stress", step_number)
            _close(tangent, expected_tangent,
                   max(abs(tangent), abs(expected_tangent)),
                   f"element {element_index} tangent", step_number)
            expected_force = element.area_m2 * expected_nominal
            _close(force, expected_force, max(abs(force), abs(expected_force)),
                   f"element {element_index} force", step_number)
            expected_stiffness = element.area_m2 * expected_tangent / element.length_m
            _close(stiffness, expected_stiffness,
                   max(abs(stiffness), abs(expected_stiffness)),
                   f"element {element_index} stiffness", step_number)
            _close(current_length, element.length_m * expected_stretch,
                   max(abs(current_length), abs(element.length_m * expected_stretch)),
                   f"element {element_index} current length", step_number)
            expected_energy = element.volume_m3 * expected_density
            _close(energy, expected_energy, max(abs(energy), abs(expected_energy)),
                   f"element {element_index} energy", step_number)
            _close(energy_density, expected_density,
                   max(abs(energy_density), abs(expected_density)),
                   f"element {element_index} energy density", step_number)
            element_states.append(FiniteStrainElementState(
                index=element_index,
                stretch=stretch,
                strain=strain,
                nominal_stress_pa=nominal,
                tangent_pa=tangent,
                stiffness_n_m=stiffness,
                force_n=force,
                current_length_m=current_length,
                energy_density_j_m3=energy_density,
                energy_j=energy,
            ))

        force_scale = max(abs(item.force_n) for item in element_states)
        _close(force_n, element_states[-1].force_n,
               max(abs(force_n), abs(element_states[-1].force_n)),
               "right force and last element force", step_number, rel=_TIGHT)
        _close(reaction_left_n, -element_states[0].force_n,
               max(abs(reaction_left_n), abs(element_states[0].force_n)),
               "left reaction and first element force", step_number, rel=_TIGHT)
        _close(node_states[0].residual_n, -element_states[0].force_n,
               max(abs(node_states[0].residual_n), abs(element_states[0].force_n)),
               "left node residual", step_number)
        _close(node_states[-1].residual_n, element_states[-1].force_n,
               max(abs(node_states[-1].residual_n),
                   abs(element_states[-1].force_n)),
               "right node residual", step_number)
        for index in range(1, count):
            expected_residual = (
                element_states[index - 1].force_n - element_states[index].force_n)
            _close(node_states[index].residual_n, expected_residual,
                   max(abs(node_states[index].residual_n), abs(expected_residual)),
                   f"node {index} residual", step_number)
        max_residual = max(
            (abs(node_states[index].residual_n) for index in range(1, count)),
            default=0.0)
        _close(residual_n, max_residual, max(abs(residual_n), max_residual),
               "maximum nodal residual", step_number)
        imbalance = force_n + reaction_left_n
        if force_scale == 0.0:
            if residual_n != 0.0 or imbalance != 0.0:
                raise OutputError(
                    f"equilibrium failure at zero force, step {step_number}")
        else:
            if residual_n > _REL * force_scale:
                raise OutputError(
                    f"force equilibrium failure at step {step_number}")
            if abs(imbalance) > _REL * force_scale:
                raise OutputError(
                    f"global equilibrium failure at step {step_number}")
        stored_total = sum(item.energy_j for item in element_states)
        _close(stored_energy_j, stored_total,
               max(abs(stored_energy_j), abs(stored_total)),
               "stored energy total", step_number)
        compliance = 0.0
        for item in element_states:
            compliance = compliance + 1.0 / item.stiffness_n_m
            if not math.isfinite(compliance) or not compliance > 0.0:
                raise OutputError(
                    f"inconsistent series tangent compliance at step {step_number}")
        expected_stiffness = 1.0 / compliance
        if not math.isfinite(expected_stiffness):
            raise OutputError(
                f"inconsistent series tangent stiffness at step {step_number}")
        _close(tangent_stiffness_n_m, expected_stiffness,
               max(abs(tangent_stiffness_n_m), abs(expected_stiffness)),
               "global tangent stiffness", step_number)
        expected_work = (
            previous_work
            + 0.5 * (previous_force + force_n) * (target - previous_displacement))
        if not math.isfinite(expected_work):
            raise OutputError(
                f"non-finite trapezoidal work at step {step_number}")
        _close(trapezoid_work_j, expected_work,
               max(abs(trapezoid_work_j), abs(expected_work)),
               "trapezoidal work", step_number)

        steps.append(FiniteStrainStep(
            number=step_number,
            displacement_m=displacement,
            iterations=iterations,
            residual_n=residual_n,
            force_n=force_n,
            reaction_left_n=reaction_left_n,
            tangent_stiffness_n_m=tangent_stiffness_n_m,
            stored_energy_j=stored_energy_j,
            trapezoid_work_j=trapezoid_work_j,
            nodes=tuple(node_states),
            elements=tuple(element_states),
        ))
        previous_displacement = target
        previous_force = force_n
        previous_work = trapezoid_work_j

    if cursor != len(records):
        raise OutputError(
            f"unexpected extra record in finite_strain solver output: {records[cursor]!r}")
    if len(steps) != len(displacements):
        raise OutputError(
            f"expected {len(displacements)} steps from the finite_strain solver, "
            f"read {len(steps)}")
    return tuple(steps)
