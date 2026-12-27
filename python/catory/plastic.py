"""Uniaxial small-strain elastoplastic point material with linear isotropic hardening.

The Python side only checks arguments, writes the documented text model, runs
the Blood `plastic` binary and reads its records. All constitutive computation
happens in the binary. SI units: Pa for stress and moduli, dimensionless strain,
J/m^3 for energy densities. Every value is immutable; a history update returns a
new value and never changes a previous state or history.
"""

import math
import sys
from dataclasses import dataclass
from typing import Tuple

from . import _check, engine
from .errors import ModelError, OutputError

_MIN_NORMAL = sys.float_info.min


def _number(value, name):
    result = _check.number(value, name)
    if result != 0.0 and abs(result) < _MIN_NORMAL:
        raise ModelError(
            f"{name} must be zero or in the normal f64 range, got {result!r}")
    return result


def _strains(strains):
    if isinstance(strains, (str, bytes)):
        raise ModelError("strains must be an iterable of numbers, not text")
    try:
        values = tuple(strains)
    except TypeError:
        raise ModelError(f"strains must be an iterable of numbers, got {strains!r}") from None
    if not values:
        raise ModelError("strains must contain at least one total strain")
    return tuple(_number(value, f"total strain at step {index}")
                 for index, value in enumerate(values, 1))


@dataclass(frozen=True)
class PlasticMaterial:
    """Uniaxial elastoplastic material in SI units.

    `young_pa` (E > 0), `initial_yield_pa` (yield stress > 0) and `hardening_pa`
    (linear isotropic hardening H >= 0, zero for perfect plasticity) are in Pa.
    """

    young_pa: float
    initial_yield_pa: float
    hardening_pa: float

    def __post_init__(self):
        young = _number(self.young_pa, "young_pa")
        initial_yield = _number(self.initial_yield_pa, "initial_yield_pa")
        hardening = _number(self.hardening_pa, "hardening_pa")
        if not young > 0.0:
            raise ModelError(f"young_pa must be greater than zero, got {young!r}")
        if not initial_yield > 0.0:
            raise ModelError(
                f"initial_yield_pa must be greater than zero, got {initial_yield!r}")
        if not hardening >= 0.0:
            raise ModelError(f"hardening_pa must be non-negative, got {hardening!r}")
        object.__setattr__(self, "young_pa", young)
        object.__setattr__(self, "initial_yield_pa", initial_yield)
        object.__setattr__(self, "hardening_pa", hardening)

    def to_text(self, strains):
        """Text model read by the `plastic` binary.

        `strains` are prescribed total axial strains (dimensionless m/m) at the
        end of each step. The first increment is the first total strain and each
        later increment is `strain_n - strain_{n-1}`.
        """
        values = _strains(strains)
        lines = [f"material {self.young_pa!r} {self.initial_yield_pa!r} {self.hardening_pa!r}"]
        lines.extend(f"strain {value!r}" for value in values)
        return "\n".join(lines) + "\n"

    def history(self, strains, binary=None, workdir=None, timeout=None):
        """Runs `strains` through the Blood binary and returns an immutable history.

        `strains` prescribes the total axial strain at the end of every step.
        `binary`: path of the executable (default: see README). `workdir`: keep
        `model.txt` and `results.txt` there. `timeout`: seconds.
        """
        values = _strains(strains)
        text = self.to_text(values)
        output = engine.run("plastic", text, binary=binary, workdir=workdir, timeout=timeout)
        return PlasticHistory(self, _parse_history(values, output, self.initial_yield_pa))


@dataclass(frozen=True)
class PlasticState:
    """Immutable material state after a step.

    `total_strain` and signed `plastic_strain` are dimensionless (m/m);
    `accumulated_plastic_strain` is non-negative and dimensionless;
    `cumulative_dissipation_j_m3` is in J/m^3.
    """

    total_strain: float
    plastic_strain: float
    accumulated_plastic_strain: float
    cumulative_dissipation_j_m3: float

    @classmethod
    def initial(cls):
        """Zero strain, zero plastic strain, zero hardening and zero dissipation."""
        return cls(0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PlasticStep:
    """Immutable result of one prescribed-strain step.

    `number` is the 1-based step index; `strain_increment`, total strain, signed
    plastic strain and accumulated plastic strain are dimensionless. Stresses
    and moduli are in Pa, energies per unit volume in J/m^3. `is_plastic` is
    true for a plastic return-mapping step and false for an elastic step.
    """

    number: int
    strain_increment: float
    stress_pa: float
    state: PlasticState
    current_yield_pa: float
    consistent_tangent_pa: float
    dissipation_increment_j_m3: float
    stored_energy_j_m3: float
    is_plastic: bool

    @property
    def total_strain(self):
        """Prescribed total strain at the end of this step (dimensionless)."""
        return self.state.total_strain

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
        """Cumulative dissipation in J/m^3."""
        return self.state.cumulative_dissipation_j_m3

    @property
    def regime(self):
        """`"plastic"` or `"elastic"`, as written by the solver."""
        return "plastic" if self.is_plastic else "elastic"


@dataclass(frozen=True)
class PlasticHistory:
    """Immutable ordered history returned by `PlasticMaterial.history`."""

    material: PlasticMaterial
    steps: Tuple[PlasticStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))

    def __iter__(self):
        return iter(self.steps)

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, index):
        return self.steps[index]

    @property
    def initial_state(self):
        """State before the first step (all zeros)."""
        return PlasticState.initial()

    @property
    def final_step(self):
        """Last step of the history."""
        return self.steps[-1]

    @property
    def final_state(self):
        """State after the last step."""
        return self.final_step.state

    @property
    def strains(self):
        """Prescribed total strains, in order (dimensionless)."""
        return tuple(step.total_strain for step in self.steps)


def _output_number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in plastic solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in plastic solver output: {line!r}")
    return value


def _parse_history(strains, output, initial_yield_pa):
    if not output or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the plastic solver")
    steps = []
    previous = {"alpha": 0.0, "plastic_strain": 0.0, "dissipation": 0.0}
    previous_strain = 0.0
    for line in output.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in plastic solver output: {line!r}")
        if line.startswith("#"):
            continue
        fields = line.split()
        number = len(steps) + 1
        if len(fields) != 13 or fields[0] != "step":
            raise OutputError(f"unexpected line in plastic solver output: {line!r}")
        if number > len(strains):
            raise OutputError("plastic solver returned more steps than requested")
        if fields[1] != str(number):
            raise OutputError(f"step out of order in plastic solver output: {line!r}")
        values = [_output_number(text, line) for text in fields[2:12]]
        (total_strain, strain_increment, stress, plastic_strain, alpha,
         current_yield, tangent, ddiss, dissipation, energy) = values
        regime = fields[12]
        if regime not in ("elastic", "plastic"):
            raise OutputError(f"unknown regime in plastic solver output: {line!r}")
        expected_strain = strains[number - 1]
        if total_strain != expected_strain:
            raise OutputError(
                f"plastic solver echoed total strain {total_strain!r} "
                f"instead of {expected_strain!r}")
        expected_increment = expected_strain - previous_strain
        if strain_increment != expected_increment:
            raise OutputError(
                f"plastic solver echoed strain increment {strain_increment!r} "
                f"instead of {expected_increment!r}")
        if alpha < 0.0 or dissipation < 0.0 or ddiss < 0.0 or energy < 0.0:
            raise OutputError(f"negative state or energy in plastic solver output: {line!r}")
        if current_yield <= 0.0 or tangent < 0.0:
            raise OutputError(
                f"invalid yield stress or tangent in plastic solver output: {line!r}")
        if alpha < previous["alpha"] or dissipation < previous["dissipation"]:
            raise OutputError(f"decreasing plastic state in plastic solver output: {line!r}")
        # Check cumulative identities at the scale of the history, including
        # unloading and reversal where signed plastic strain can decrease.
        flow = abs(plastic_strain - previous["plastic_strain"])
        if (abs(plastic_strain) > alpha + 1e-9 * alpha
                or not math.isclose(alpha, previous["alpha"] + flow, rel_tol=1e-9)):
            raise OutputError(f"inconsistent plastic strain at step {number}")
        if (not math.isclose(dissipation, previous["dissipation"] + ddiss, rel_tol=1e-9)
                or not math.isclose(dissipation, initial_yield_pa * alpha, rel_tol=1e-9)):
            raise OutputError(f"inconsistent plastic dissipation at step {number}")
        if regime == "elastic":
            if (alpha != previous["alpha"] or plastic_strain != previous["plastic_strain"]
                    or ddiss != 0.0 or dissipation != previous["dissipation"]):
                raise OutputError(
                    f"elastic step changed plastic state in solver output: {line!r}")
        elif not (ddiss > 0.0 and alpha > previous["alpha"] and flow > 0.0
                  and strain_increment != 0.0
                  and (plastic_strain > previous["plastic_strain"]) == (strain_increment > 0.0)):
            raise OutputError(
                f"plastic step without plastic evolution in solver output: {line!r}")
        state = PlasticState(
            total_strain=total_strain,
            plastic_strain=plastic_strain,
            accumulated_plastic_strain=alpha,
            cumulative_dissipation_j_m3=dissipation,
        )
        steps.append(PlasticStep(
            number=number,
            strain_increment=strain_increment,
            stress_pa=stress,
            state=state,
            current_yield_pa=current_yield,
            consistent_tangent_pa=tangent,
            dissipation_increment_j_m3=ddiss,
            stored_energy_j_m3=energy,
            is_plastic=regime == "plastic",
        ))
        previous = {"alpha": alpha, "plastic_strain": plastic_strain,
                    "dissipation": dissipation}
        previous_strain = expected_strain
    if len(steps) != len(strains):
        raise OutputError(
            f"expected {len(strains)} steps from the plastic solver, read {len(steps)}")
    return tuple(steps)
