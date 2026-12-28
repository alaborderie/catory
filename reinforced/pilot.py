"""Python driver for the autonomous Blood reinforced-tie executable.

Standard library only.  The Blood binary owns every constitutive computation
and validation; this module validates and formats the model, invokes the
binary with a timeout, and strictly parses and cross-checks its stdout.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "Concrete", "Steel", "Section", "StepRecord", "Result",
    "InputRejected", "SolveFailed", "PilotError",
    "format_model", "solve",
]


class PilotError(Exception):
    """Base error for the Python driver."""


class InputRejected(PilotError):
    """The Blood executable rejected the model text (exit status 2)."""


class SolveFailed(PilotError):
    """The Blood executable failed during a step or write (exit status 1)."""


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class Concrete:
    """Uniaxial Mazars tension-damage concrete (Pa, dimensionless)."""
    Ec: float
    K0: float
    AT: float
    BT: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "Ec", _finite(self.Ec, "Ec"))
        object.__setattr__(self, "K0", _finite(self.K0, "K0"))
        object.__setattr__(self, "AT", _finite(self.AT, "AT"))
        object.__setattr__(self, "BT", _finite(self.BT, "BT"))
        if not self.Ec > 0.0:
            raise ValueError("Ec must be greater than zero")
        if not self.K0 > 0.0:
            raise ValueError("K0 must be greater than zero")
        if not 0.0 <= self.AT <= 1.0:
            raise ValueError("AT must lie in [0, 1]")
        if not self.BT >= 0.0:
            raise ValueError("BT must be non-negative")


@dataclass(frozen=True)
class Steel:
    """Uniaxial elastoplastic steel with linear isotropic hardening (Pa)."""
    Es: float
    fy: float
    H: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "Es", _finite(self.Es, "Es"))
        object.__setattr__(self, "fy", _finite(self.fy, "fy"))
        object.__setattr__(self, "H", _finite(self.H, "H"))
        if not self.Es > 0.0:
            raise ValueError("Es must be greater than zero")
        if not self.fy > 0.0:
            raise ValueError("fy must be greater than zero")
        if not self.H >= 0.0:
            raise ValueError("H must be non-negative")


@dataclass(frozen=True)
class Section:
    """Net concrete and steel areas (m^2)."""
    Ac: float
    As: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "Ac", _finite(self.Ac, "Ac"))
        object.__setattr__(self, "As", _finite(self.As, "As"))
        if not self.Ac > 0.0:
            raise ValueError("Ac must be greater than zero")
        if not self.As > 0.0:
            raise ValueError("As must be greater than zero")


@dataclass(frozen=True)
class StepRecord:
    step: int
    strain: float
    concrete_damage: float
    concrete_stress: float
    concrete_tangent: float
    concrete_regime: str
    concrete_energy: float
    steel_stress: float
    steel_yield: float
    steel_plastic_strain: float
    steel_alpha: float
    steel_tangent: float
    steel_dissipation: float
    steel_energy: float
    steel_regime: str
    concrete_force: float
    steel_force: float
    force: float
    tangent: float


@dataclass(frozen=True)
class Result:
    concrete: Concrete
    steel: Steel
    section: Section
    steps: tuple[StepRecord, ...]


_COLUMNS = (
    "step", "strain", "concrete_damage", "concrete_stress_Pa",
    "concrete_tangent_Pa", "concrete_regime", "concrete_energy_J_m3",
    "steel_stress_Pa", "steel_yield_Pa", "steel_plastic_strain",
    "steel_alpha", "steel_tangent_Pa", "steel_dissipation_J_m3",
    "steel_energy_J_m3", "steel_regime", "concrete_force_N",
    "steel_force_N", "force_N", "tangent_N",
)
_CONCRETE_REGIMES = {"elastic", "damage", "secant"}
_STEEL_REGIMES = {"elastic", "plastic"}


def _num(text: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise PilotError(f"malformed numeric field {name}: {text!r}") from exc
    if not math.isfinite(value):
        raise PilotError(f"non-finite numeric field {name}: {text!r}")
    return value


def _close(got: float, want: float, scale: float, tol: float = 1e-8) -> bool:
    return abs(got - want) <= tol * max(abs(got), abs(want), abs(scale), 1e-300)


def _format_number(value: float) -> str:
    return format(float(value), ".17g")


def format_model(
    concrete: Concrete, steel: Steel, section: Section,
    strains: Sequence[float],
) -> str:
    if not isinstance(concrete, Concrete):
        raise ValueError("concrete must be a Concrete instance")
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(section, Section):
        raise ValueError("section must be a Section instance")
    values = [_finite(x, "strain") for x in strains]
    if not values:
        raise ValueError("at least one strain step is required")
    lines = [
        "# reinforced uniaxial tie model",
        "concrete " + " ".join(_format_number(x) for x in
                               (concrete.Ec, concrete.K0, concrete.AT, concrete.BT)),
        "steel " + " ".join(_format_number(x) for x in
                            (steel.Es, steel.fy, steel.H)),
        "section " + " ".join(_format_number(x) for x in (section.Ac, section.As)),
    ]
    lines.extend("strain " + _format_number(x) for x in values)
    return "\n".join(lines) + "\n"


def _parse_output(
    stdout: str, concrete: Concrete, steel: Steel, section: Section,
    strains: tuple[float, ...],
) -> tuple[StepRecord, ...]:
    lines = stdout.splitlines()
    headers = [line for line in lines if line.startswith("#")]
    data = [line for line in lines if not line.startswith("#")]
    if len(headers) != 5:
        raise PilotError(f"expected 5 header lines, got {len(headers)}")
    if not headers[0].startswith("# reinforced uniaxial tie"):
        raise PilotError("missing reinforced tie identity header")
    if not headers[1].startswith("# concrete "):
        raise PilotError("missing concrete header")
    if not headers[2].startswith("# steel "):
        raise PilotError("missing steel header")
    if not headers[3].startswith("# section "):
        raise PilotError("missing section header")
    columns = headers[4].split()
    if columns[:2] != ["#", "columns"] or tuple(columns[2:]) != _COLUMNS:
        raise PilotError("unexpected column header")
    if len(data) != len(strains):
        raise PilotError(f"expected {len(strains)} steps, got {len(data)}")
    records: list[StepRecord] = []
    previous_kappa = 0.0
    previous_steel_alpha = 0.0
    previous_steel_eps_p = 0.0
    previous_steel_diss = 0.0
    for expected_index, (line, target) in enumerate(zip(data, strains), 1):
        fields = line.split()
        if len(fields) != 20:
            raise PilotError(f"step {expected_index}: expected 20 fields, got {len(fields)}")
        if fields[0] != "step":
            raise PilotError(f"step {expected_index}: missing step keyword")
        try:
            index = int(fields[1])
        except ValueError as exc:
            raise PilotError(f"step {expected_index}: invalid index") from exc
        if index != expected_index:
            raise PilotError(f"step {expected_index}: index is {index}")
        strain = _num(fields[2], "strain")
        if not _close(strain, target, abs(target), 0.0) and strain != target:
            raise PilotError(f"step {index}: strain differs from input target")
        c_damage = _num(fields[3], "concrete_damage")
        c_stress = _num(fields[4], "concrete_stress")
        c_tangent = _num(fields[5], "concrete_tangent")
        c_regime = fields[6]
        c_energy = _num(fields[7], "concrete_energy")
        s_stress = _num(fields[8], "steel_stress")
        s_yield = _num(fields[9], "steel_yield")
        s_eps_p = _num(fields[10], "steel_plastic_strain")
        s_alpha = _num(fields[11], "steel_alpha")
        s_tangent = _num(fields[12], "steel_tangent")
        s_diss = _num(fields[13], "steel_dissipation")
        s_energy = _num(fields[14], "steel_energy")
        s_regime = fields[15]
        c_force = _num(fields[16], "concrete_force")
        s_force = _num(fields[17], "steel_force")
        force = _num(fields[18], "force")
        tangent = _num(fields[19], "tangent")
        if c_regime not in _CONCRETE_REGIMES:
            raise PilotError(f"step {index}: invalid concrete regime {c_regime!r}")
        if s_regime not in _STEEL_REGIMES:
            raise PilotError(f"step {index}: invalid steel regime {s_regime!r}")
        if not 0.0 <= c_damage <= 1.0:
            raise PilotError(f"step {index}: concrete damage outside [0, 1]")
        kappa = max(previous_kappa, max(strain, 0.0))
        if kappa < previous_kappa or not math.isfinite(kappa):
            raise PilotError(f"step {index}: invalid concrete history")
        previous_kappa = kappa
        if s_alpha < previous_steel_alpha or s_alpha < abs(s_eps_p) - 1e-9 * max(s_alpha, 1.0):
            raise PilotError(f"step {index}: invalid steel hardening state")
        if s_diss < previous_steel_diss:
            raise PilotError(f"step {index}: steel dissipation decreased")
        if s_yield < steel.fy - 1e-9 * steel.fy:
            raise PilotError(f"step {index}: steel yield below initial yield")
        if abs(s_stress) > s_yield * (1.0 + 1e-8):
            raise PilotError(f"step {index}: steel stress violates yield")
        # Equilibrium and tangent sums from the reported component values.
        c_force_ref = section.Ac * c_stress
        s_force_ref = section.As * s_stress
        force_ref = c_force_ref + s_force_ref
        tangent_ref = section.Ac * c_tangent + section.As * s_tangent
        if not _close(c_force, c_force_ref, abs(force_ref)) \
                or not _close(s_force, s_force_ref, abs(force_ref)) \
                or not _close(force, force_ref, abs(force_ref)):
            raise PilotError(f"step {index}: force sum does not match section stresses")
        if not _close(tangent, tangent_ref, abs(tangent_ref)):
            raise PilotError(f"step {index}: tangent does not match section sum")
        c_stress_ref = (1.0 - c_damage) * concrete.Ec * strain
        # Near complete damage the text reports D = 1 - keep in binary64;
        # subtracting 1 - D cancels, so the stress check needs an absolute
        # allowance in addition to the relative one.  The cancellation of D
        # costs at most about half an ulp near one, and multiplication by
        # Ec*|strain| adds another rounding: 4 * 2^-52 * Ec * |strain| bounds
        # the total rounding while staying far below any physical mismatch.
        stress_scale = max(abs(c_stress), abs(c_stress_ref))
        absolute_roundoff = 4.0 * 2.0 ** -52 * concrete.Ec * abs(strain)
        if abs(c_stress - c_stress_ref) > 1e-8 * stress_scale + absolute_roundoff:
            raise PilotError(f"step {index}: concrete stress does not match damaged elasticity")
        c_energy_ref = 0.5 * c_stress * strain
        if not _close(c_energy, c_energy_ref, abs(c_energy_ref)):
            raise PilotError(f"step {index}: concrete energy mismatch")
        previous_steel_alpha = s_alpha
        previous_steel_eps_p = s_eps_p
        previous_steel_diss = s_diss
        records.append(StepRecord(
            step=index, strain=strain, concrete_damage=c_damage,
            concrete_stress=c_stress, concrete_tangent=c_tangent,
            concrete_regime=c_regime, concrete_energy=c_energy,
            steel_stress=s_stress, steel_yield=s_yield,
            steel_plastic_strain=s_eps_p, steel_alpha=s_alpha,
            steel_tangent=s_tangent, steel_dissipation=s_diss,
            steel_energy=s_energy, steel_regime=s_regime,
            concrete_force=c_force, steel_force=s_force,
            force=force, tangent=tangent,
        ))
    return tuple(records)


def solve(
    concrete: Concrete, steel: Steel, section: Section,
    strains: Iterable[float], *,
    binary: str | Path | None = None, timeout: float = 30.0,
) -> Result:
    """Run one strain history through the Blood executable."""
    strain_tuple = tuple(_finite(x, "strain") for x in strains)
    text = format_model(concrete, steel, section, strain_tuple)
    if binary is None:
        binary = Path(__file__).resolve().parent / "build" / "reinforced"
    binary = Path(binary)
    if not binary.is_file():
        raise PilotError(f"reinforced binary not found: {binary}")
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout must be positive and finite")
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".txt", delete=True,
        ) as handle:
            handle.write(text)
            handle.flush()
            proc = subprocess.run(
                [str(binary), handle.name],
                capture_output=True, text=True, timeout=timeout,
                check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise SolveFailed("reinforced executable timed out") from exc
    if proc.returncode == 2:
        raise InputRejected(proc.stderr.strip() or "input rejected")
    if proc.returncode != 0:
        raise SolveFailed(
            f"exit status {proc.returncode}: {proc.stderr.strip()}"
        )
    if proc.stderr:
        raise PilotError(f"unexpected stderr on success: {proc.stderr!r}")
    records = _parse_output(proc.stdout, concrete, steel, section, strain_tuple)
    return Result(concrete=concrete, steel=steel, section=section, steps=records)
