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

MAZARS_LOADING_REL = 1e-12

__all__ = [
    "Concrete", "Steel", "Section", "StepRecord", "Result",
    "Triangle", "Rebar", "BarStepRecord", "BarResult",
    "MeshBarSegment", "MeshBarSegmentStep", "MeshBarStepRecord",
    "MeshBarResult", "partition_bar", "format_mesh_bar_model",
    "solve_bar_mesh",
    "ElasticConcrete", "MazarsConcrete", "CoupledTieModel",
    "CoupledConcreteElementStep", "CoupledSteelSegmentStep",
    "CoupledNodeStep", "CoupledStepRecord", "CoupledResult",
    "format_coupled_model", "solve_coupled_tie",
    "InputRejected", "SolveFailed", "PilotError",
    "format_model", "solve", "format_bar_model", "solve_bar",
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


# ---- Embedded rectilinear steel rebar element in a 2D T3 triangle ----------

_BAR_INSIDE_TOL = 1e-12
_BAR_MIN_SHAPE = 1e-10
_MIN_NORMAL = 2.2250738585072014e-308


@dataclass(frozen=True)
class Triangle:
    """2D T3 triangle coordinates in metres, counter- or clockwise."""
    x1: float
    y1: float
    x2: float
    y2: float
    x3: float
    y3: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2", "x3", "y3"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        _triangle_check(self)


@dataclass(frozen=True)
class Rebar:
    """Rectilinear steel bar: area As in m^2, endpoints P and Q in metres."""
    As: float
    px: float
    py: float
    qx: float
    qy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "As", _finite(self.As, "As"))
        for name in ("px", "py", "qx", "qy"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not self.As > 0.0:
            raise ValueError("As must be greater than zero")


@dataclass(frozen=True)
class BarStepRecord:
    step: int
    displacement: tuple[float, ...]
    strain: float
    steel_stress: float
    steel_yield: float
    steel_plastic_strain: float
    steel_alpha: float
    steel_tangent: float
    steel_dissipation: float
    steel_energy: float
    steel_regime: str
    axial_force: float
    forces: tuple[float, ...]
    tangent: tuple[float, ...]


@dataclass(frozen=True)
class BarResult:
    steel: Steel
    triangle: Triangle
    rebar: Rebar
    steps: tuple[BarStepRecord, ...]


def _triangle_normalized(triangle: Triangle):
    x0, y0 = triangle.x1, triangle.y1
    raw = (
        triangle.x2 - x0, triangle.y2 - y0,
        triangle.x3 - x0, triangle.y3 - y0,
        triangle.x3 - triangle.x2, triangle.y3 - triangle.y2,
    )
    if not all(math.isfinite(v) for v in raw):
        raise ValueError("triangle edge differences must be finite")
    scale = max(abs(v) for v in raw)
    if not math.isfinite(scale) or not scale >= _MIN_NORMAL:
        raise ValueError("triangle has no finite positive extent")
    ux, uy, vx, vy = (v / scale for v in raw[:4])
    det = ux * vy - uy * vx
    edge = max(
        ux * ux + uy * uy,
        vx * vx + vy * vy,
        (vx - ux) ** 2 + (vy - uy) ** 2,
    )
    if not math.isfinite(det) or not abs(det) > _BAR_MIN_SHAPE * edge:
        raise ValueError("degenerate triangle (collinear or repeated vertices)")
    return x0, y0, scale, ux, uy, vx, vy, det


def _triangle_check(triangle: Triangle) -> None:
    _triangle_normalized(triangle)


def _bar_geometry(triangle: Triangle, rebar: Rebar):
    x0, y0, scale, ux, uy, vx, vy, det = _triangle_normalized(triangle)

    def bary(px: float, py: float):
        rx = (px - x0) / scale
        ry = (py - y0) / scale
        if not (math.isfinite(rx) and math.isfinite(ry)):
            raise ValueError("normalized bar endpoint is not finite")
        l2 = (rx * vy - vx * ry) / det
        l3 = (ux * ry - rx * uy) / det
        l1 = 1.0 - l2 - l3
        if not all(math.isfinite(v) for v in (l1, l2, l3)):
            raise ValueError("barycentric coordinates are not finite")
        if min(l1, l2, l3) < -_BAR_INSIDE_TOL:
            raise ValueError("bar endpoint lies outside the triangle")
        return rx, ry, l1, l2, l3

    px, py, lp1, lp2, lp3 = bary(rebar.px, rebar.py)
    qx, qy, lq1, lq2, lq3 = bary(rebar.qx, rebar.qy)
    delta_x = rebar.qx - rebar.px
    delta_y = rebar.qy - rebar.py
    if not (math.isfinite(delta_x) and math.isfinite(delta_y)):
        raise ValueError("bar endpoint separation is not finite")
    dx = delta_x / scale
    dy = delta_y / scale
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError("normalized bar separation is not finite")
    l_norm = math.sqrt(dx * dx + dy * dy)
    if not math.isfinite(l_norm) or not l_norm > 0.0:
        raise ValueError("bar has zero or non-finite length")
    length = scale * l_norm
    if not math.isfinite(length) or not length >= _MIN_NORMAL:
        raise ValueError("bar length is outside the normal f64 range")
    ex = dx / l_norm
    ey = dy / l_norm
    if not (math.isfinite(ex) and math.isfinite(ey)):
        raise ValueError("bar direction is not finite")
    # Difference barycentric interpolation directly from Q - P so short
    # bars do not lose relative accuracy by subtracting endpoint lambdas.
    d2 = (dx * vy - vx * dy) / det
    d3 = (ux * dy - dx * uy) / det
    d1 = -(d2 + d3)
    if not all(math.isfinite(v) for v in (d1, d2, d3)):
        raise ValueError("bar barycentric increments are not finite")
    c1, c2, c3 = d1 / length, d2 / length, d3 / length
    if not all(math.isfinite(c) for c in (c1, c2, c3)):
        raise ValueError("bar shape coefficients are not finite")
    b = (c1 * ex, c1 * ey, c2 * ex, c2 * ey, c3 * ex, c3 * ey)
    if not all(math.isfinite(v) for v in b) or not max(abs(v) for v in b) > 0.0:
        raise ValueError("bar shape vector vanishes or is not finite")
    area = abs(det) * scale * scale * 0.5
    if not math.isfinite(area) or not area >= _MIN_NORMAL:
        raise ValueError("triangle area is outside the normal f64 range")
    return {
        "b": b, "length": length, "area": area,
        "lambda_p": (lp1, lp2, lp3), "lambda_q": (lq1, lq2, lq3),
        "direction": (ex, ey),
    }


def _bar_displacements(displacements) -> tuple[tuple[float, ...], ...]:
    out = []
    for step in displacements:
        try:
            values = list(step)
        except TypeError as exc:
            raise ValueError("each displacement step must contain 6 values") from exc
        if len(values) != 6:
            raise ValueError("each displacement step must contain 6 values")
        out.append(tuple(_finite(x, "displacement") for x in values))
    if not out:
        raise ValueError("at least one displacement step is required")
    return tuple(out)


def format_bar_model(
    steel: Steel, triangle: Triangle, rebar: Rebar,
    displacements: Sequence[Sequence[float]],
) -> str:
    """Format an embedded steel rebar T3 model without the 1D tie fields."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(triangle, Triangle):
        raise ValueError("triangle must be a Triangle instance")
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    _bar_geometry(triangle, rebar)
    values = _bar_displacements(displacements)
    lines = [
        "# reinforced embedded rebar T3 model",
        "steel " + " ".join(_format_number(x) for x in
                            (steel.Es, steel.fy, steel.H)),
        "triangle " + " ".join(_format_number(x) for x in
                               (triangle.x1, triangle.y1, triangle.x2,
                                triangle.y2, triangle.x3, triangle.y3)),
        "bar " + " ".join(_format_number(x) for x in
                          (rebar.As, rebar.px, rebar.py, rebar.qx, rebar.qy)),
    ]
    lines.extend("displacement " + " ".join(_format_number(x) for x in step)
                 for step in values)
    return "\n".join(lines) + "\n"


_STEEL_ROUNDOFF = 4.0 * 2.0 ** -52


def _steel_parallel(steel: Steel) -> float:
    if steel.H == 0.0:
        return 0.0
    if steel.H > steel.Es:
        return steel.Es / (1.0 + steel.Es / steel.H)
    return steel.H / (1.0 + steel.H / steel.Es)


def _steel_multiplier(excess: float, steel: Steel) -> float:
    if steel.Es >= steel.H:
        return (excess / steel.Es) / (1.0 + steel.H / steel.Es)
    return (excess / steel.H) / (1.0 + steel.Es / steel.H)


def _steel_ref_step(steel: Steel, state, strain: float):
    """Independent replay of the uniaxial steel law from the previous state."""
    eps_p, alpha, diss = state
    trial = steel.Es * (strain - eps_p)
    yield_old = steel.fy + steel.H * alpha
    roundoff = _STEEL_ROUNDOFF * max(
        steel.Es * (abs(strain) + abs(eps_p)), yield_old,
    )
    excess = abs(trial) - yield_old
    if excess <= roundoff:
        stress = trial
        if excess > 0.0:
            stress = math.copysign(yield_old, trial)
        energy = 0.5 * stress * stress / steel.Es + 0.5 * steel.H * alpha * alpha
        return {
            "state": state, "stress": stress, "yield": yield_old,
            "eps_p": eps_p, "alpha": alpha, "dissipation": diss,
            "ddiss": 0.0, "tangent": steel.Es, "regime": "elastic",
            "energy": energy,
        }
    multiplier = _steel_multiplier(excess, steel)
    if not (multiplier > 0.0) or not math.isfinite(multiplier):
        raise PilotError("invalid steel plastic multiplier in replay")
    sign = 1.0 if trial > 0.0 else -1.0
    alpha_new = alpha + multiplier
    eps_p_new = eps_p + sign * multiplier
    if not alpha_new > alpha:
        bound = _STEEL_ROUNDOFF * max(
            alpha, abs(eps_p), yield_old / steel.Es,
        )
        if not (multiplier <= bound):
            raise PilotError("steel rounding plateau exceeds replay bound")
        stress = math.copysign(yield_old, trial)
        energy = 0.5 * stress * stress / steel.Es + 0.5 * steel.H * alpha * alpha
        return {
            "state": state, "stress": stress, "yield": yield_old,
            "eps_p": eps_p, "alpha": alpha, "dissipation": diss,
            "ddiss": 0.0, "tangent": steel.Es, "regime": "elastic",
            "energy": energy,
        }
    yield_new = steel.fy + steel.H * alpha_new
    stress = sign * yield_new
    ddiss = steel.fy * multiplier
    dissipation = diss + ddiss
    energy = (0.5 * stress * stress / steel.Es
              + 0.5 * steel.H * alpha_new * alpha_new)
    return {
        "state": (eps_p_new, alpha_new, dissipation), "stress": stress,
        "yield": yield_new, "eps_p": eps_p_new, "alpha": alpha_new,
        "dissipation": dissipation, "ddiss": ddiss,
        "tangent": _steel_parallel(steel), "regime": "plastic",
        "energy": energy,
    }


def _check_header_value(text: str, name: str, want: float) -> None:
    got = _num(text, name)
    if not _close(got, want, max(abs(want), 1e-300), 1e-12):
        raise PilotError(f"{name} header does not match the model")


def _check_bar_headers(headers, steel: Steel, triangle: Triangle,
                       rebar: Rebar, geometry) -> None:
    steel_tokens = headers[1].split()
    if (len(steel_tokens) != 8
            or steel_tokens[:3] != ["#", "steel", "Es_Pa"]
            or steel_tokens[4] != "fy_Pa" or steel_tokens[6] != "H_Pa"):
        raise PilotError("malformed steel header")
    _check_header_value(steel_tokens[3], "steel Es_Pa", steel.Es)
    _check_header_value(steel_tokens[5], "steel fy_Pa", steel.fy)
    _check_header_value(steel_tokens[7], "steel H_Pa", steel.H)

    tri_tokens = headers[2].split()
    tri_labels = ("x1_m", "y1_m", "x2_m", "y2_m", "x3_m", "y3_m")
    tri_values = (triangle.x1, triangle.y1, triangle.x2,
                  triangle.y2, triangle.x3, triangle.y3)
    if len(tri_tokens) != 14 or tri_tokens[:2] != ["#", "triangle"]:
        raise PilotError("malformed triangle header")
    for i, (label, value) in enumerate(zip(tri_labels, tri_values)):
        if tri_tokens[2 + 2 * i] != label:
            raise PilotError("malformed triangle header")
        _check_header_value(tri_tokens[3 + 2 * i], f"triangle {label}", value)

    bar_tokens = headers[3].split()
    if (len(bar_tokens) != 15
            or bar_tokens[:3] != ["#", "bar", "As_m2"]
            or bar_tokens[4] != "length_m" or bar_tokens[6] != "area_m2"
            or bar_tokens[8] != "b"):
        raise PilotError("malformed bar header")
    _check_header_value(bar_tokens[3], "bar As_m2", rebar.As)
    _check_header_value(bar_tokens[5], "bar length_m", geometry["length"])
    _check_header_value(bar_tokens[7], "bar area_m2", geometry["area"])
    for i in range(6):
        _check_header_value(bar_tokens[9 + i], f"bar b{i}", geometry["b"][i])


_BAR_COLUMNS = (
    "step", "u1x_m", "u1y_m", "u2x_m", "u2y_m", "u3x_m", "u3y_m",
    "strain", "steel_stress_Pa", "steel_yield_Pa", "steel_plastic_strain",
    "steel_alpha", "steel_tangent_Pa", "steel_dissipation_J_m3",
    "steel_energy_J_m3", "steel_regime", "axial_force_N",
    "force1x_N", "force1y_N", "force2x_N", "force2y_N", "force3x_N", "force3y_N",
) + tuple(f"tangent{r}{c}" for r in range(6) for c in range(6))


def _parse_bar_output(
    stdout: str, steel: Steel, triangle: Triangle, rebar: Rebar,
    displacements: tuple[tuple[float, ...], ...],
) -> tuple[BarStepRecord, ...]:
    geometry = _bar_geometry(triangle, rebar)
    b = geometry["b"]
    lines = stdout.splitlines()
    headers = [line for line in lines if line.startswith("#")]
    data = [line for line in lines if not line.startswith("#")]
    if len(headers) != 5:
        raise PilotError(f"expected 5 header lines, got {len(headers)}")
    if not headers[0].startswith("# reinforced embedded rebar element"):
        raise PilotError("missing embedded rebar identity header")
    if not headers[1].startswith("# steel Es_Pa "):
        raise PilotError("missing steel header")
    if not headers[2].startswith("# triangle x1_m "):
        raise PilotError("missing triangle header")
    if not headers[3].startswith("# bar As_m2 "):
        raise PilotError("missing bar header")
    _check_bar_headers(headers, steel, triangle, rebar, geometry)
    length = geometry["length"]
    columns = headers[4].split()
    if columns[:2] != ["#", "columns"] or tuple(columns[2:]) != _BAR_COLUMNS:
        raise PilotError("unexpected column header")
    if len(data) != len(displacements):
        raise PilotError(f"expected {len(displacements)} steps, got {len(data)}")
    records: list[BarStepRecord] = []
    steel_state = (0.0, 0.0, 0.0)
    for expected_index, (line, target) in enumerate(zip(data, displacements), 1):
        fields = line.split()
        if len(fields) != 60:
            raise PilotError(f"step {expected_index}: expected 60 fields, got {len(fields)}")
        if fields[0] != "step":
            raise PilotError(f"step {expected_index}: missing step keyword")
        try:
            index = int(fields[1])
        except ValueError as exc:
            raise PilotError(f"step {expected_index}: invalid index") from exc
        if index != expected_index:
            raise PilotError(f"step {expected_index}: index is {index}")
        displacement = tuple(_num(fields[2 + i], "displacement") for i in range(6))
        for i, (got, want) in enumerate(zip(displacement, target)):
            if got != want:
                raise PilotError(f"step {index}: displacement {i} differs from target")
        strain = _num(fields[8], "strain")
        s_stress = _num(fields[9], "steel_stress")
        s_yield = _num(fields[10], "steel_yield")
        s_eps_p = _num(fields[11], "steel_plastic_strain")
        s_alpha = _num(fields[12], "steel_alpha")
        s_tangent = _num(fields[13], "steel_tangent")
        s_diss = _num(fields[14], "steel_dissipation")
        s_energy = _num(fields[15], "steel_energy")
        s_regime = fields[16]
        axial = _num(fields[17], "axial_force")
        forces = tuple(_num(fields[18 + i], "force") for i in range(6))
        tangent = tuple(_num(fields[24 + i], "tangent") for i in range(36))
        if s_regime not in _STEEL_REGIMES:
            raise PilotError(f"step {index}: invalid steel regime {s_regime!r}")
        strain_terms = [b[i] * displacement[i] for i in range(6)]
        strain_ref = sum(strain_terms)
        strain_scale = max(abs(strain_ref),
                           sum(abs(v) for v in strain_terms))
        if abs(strain - strain_ref) > 1e-9 * strain_scale + 1e-300:
            raise PilotError(f"step {index}: strain does not match barycentric interpolation")
        ref = _steel_ref_step(steel, steel_state, strain)
        if s_regime != ref["regime"]:
            raise PilotError(f"step {index}: steel regime does not match constitutive replay")
        if not _close(s_stress, ref["stress"], abs(ref["stress"]), 1e-8):
            raise PilotError(f"step {index}: steel stress does not satisfy E(eps-eps_p) and return mapping")
        if not _close(s_yield, ref["yield"], abs(ref["yield"]), 1e-8):
            raise PilotError(f"step {index}: steel yield does not follow hardening history")
        if not _close(s_eps_p, ref["eps_p"],
                      max(abs(ref["eps_p"]), abs(strain)), 1e-8):
            raise PilotError(f"step {index}: steel plastic strain does not satisfy history")
        if not _close(s_alpha, ref["alpha"],
                      max(abs(ref["alpha"]), abs(ref["eps_p"]), abs(strain)), 1e-8):
            raise PilotError(f"step {index}: steel accumulated plastic strain does not satisfy history")
        if not _close(s_diss, ref["dissipation"], abs(ref["dissipation"]), 1e-8):
            raise PilotError(f"step {index}: steel dissipation does not satisfy history")
        if not _close(s_tangent, ref["tangent"], abs(ref["tangent"]), 1e-8):
            raise PilotError(f"step {index}: steel tangent does not match active branch")
        if not _close(s_energy, ref["energy"], abs(ref["energy"]), 1e-8):
            raise PilotError(f"step {index}: steel energy mismatch")
        # Independent elastic stress check sigma = E (eps - eps_p).
        elastic_stress = steel.Es * (strain - s_eps_p)
        if abs(s_stress - elastic_stress) > (
                1e-8 * max(abs(s_stress), abs(elastic_stress))
                + _STEEL_ROUNDOFF
                * max(steel.Es * (abs(strain) + abs(s_eps_p)), s_yield)):
            raise PilotError(f"step {index}: steel stress does not equal E(eps-eps_p)")
        axial_ref = rebar.As * s_stress
        if not _close(axial, axial_ref, abs(axial_ref)):
            raise PilotError(f"step {index}: axial force does not match As times stress")
        for i in range(6):
            ref_force = axial_ref * length * b[i]
            if not _close(forces[i], ref_force, abs(ref_force)):
                raise PilotError(f"step {index}: nodal force {i} does not match N L b")
        stiffness = rebar.As * s_tangent * length
        for r in range(6):
            for c in range(6):
                ref_tangent = stiffness * (b[r] * b[c])
                if not _close(tangent[6 * r + c], ref_tangent,
                              abs(ref_tangent)):
                    raise PilotError(
                        f"step {index}: tangent entry ({r},{c}) mismatch"
                    )
        steel_state = ref["state"]
        records.append(BarStepRecord(
            step=index, displacement=displacement, strain=strain,
            steel_stress=s_stress, steel_yield=s_yield,
            steel_plastic_strain=s_eps_p, steel_alpha=s_alpha,
            steel_tangent=s_tangent, steel_dissipation=s_diss,
            steel_energy=s_energy, steel_regime=s_regime,
            axial_force=axial, forces=forces, tangent=tangent,
        ))
    return tuple(records)


def solve_bar(
    steel: Steel, triangle: Triangle, rebar: Rebar,
    displacements: Sequence[Sequence[float]], *,
    binary: str | Path | None = None, timeout: float = 30.0,
) -> BarResult:
    """Run one displacement history through the embedded steel rebar element."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(triangle, Triangle):
        raise ValueError("triangle must be a Triangle instance")
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    displacement_tuple = _bar_displacements(displacements)
    text = format_bar_model(steel, triangle, rebar, displacement_tuple)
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
    records = _parse_bar_output(
        proc.stdout, steel, triangle, rebar, displacement_tuple,
    )
    return BarResult(steel=steel, triangle=triangle, rebar=rebar,
                     steps=records)


# ---- Assembly of a rectilinear steel rebar crossing conforming T3 triangles --

_MESH_BARY_TOL = 1e-9
_MESH_BREAK_TOL = 1e-12
_MESH_SEGMENT_COLUMNS = (
    "seg", "step", "length_m", "strain", "steel_stress_Pa",
    "steel_yield_Pa", "steel_plastic_strain", "steel_alpha",
    "steel_tangent_Pa", "steel_dissipation_J_m3",
    "steel_dissipation_step_J_m3", "steel_energy_J_m3",
    "steel_regime", "axial_force_N", "segment_energy_J",
)
_MESH_GLOBAL_COLUMNS = (
    "global", "step", "length_m", "energy_J",
    "dissipation_step_J", "force_nnz", "tangent_nnz",
)


@dataclass(frozen=True)
class MeshBarSegment:
    """One bar piece owned by exactly one triangle, ordered from P to Q."""
    index: int
    nodes: tuple[int, int, int]
    triangle: Triangle
    px: float
    py: float
    qx: float
    qy: float
    length: float


@dataclass(frozen=True)
class MeshBarSegmentStep:
    step: int
    segment: int
    length: float
    strain: float
    steel_stress: float
    steel_yield: float
    steel_plastic_strain: float
    steel_alpha: float
    steel_tangent: float
    steel_dissipation: float
    steel_dissipation_step: float
    steel_energy: float
    steel_regime: str
    axial_force: float
    segment_energy: float


@dataclass(frozen=True)
class MeshBarStepRecord:
    step: int
    length: float
    energy: float
    dissipation_step: float
    forces: tuple[tuple[int, float], ...]
    tangent: tuple[tuple[int, int, float], ...]
    segments: tuple[MeshBarSegmentStep, ...]


@dataclass(frozen=True)
class MeshBarResult:
    steel: Steel
    nodes: tuple[tuple[float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    rebar: Rebar
    segments: tuple[MeshBarSegment, ...]
    length: float
    steps: tuple[MeshBarStepRecord, ...]


def _barycentric_normalized(triangle: Triangle, px: float, py: float):
    x0, y0, scale, ux, uy, vx, vy, det = _triangle_normalized(triangle)
    rx = (px - x0) / scale
    ry = (py - y0) / scale
    if not (math.isfinite(rx) and math.isfinite(ry)):
        raise ValueError("normalized point is not finite")
    l2 = (rx * vy - vx * ry) / det
    l3 = (ux * ry - rx * uy) / det
    l1 = 1.0 - l2 - l3
    if not all(math.isfinite(v) for v in (l1, l2, l3)):
        raise ValueError("barycentric coordinates are not finite")
    return (l1, l2, l3)


def _triangle_from_nodes(nodes, conn) -> Triangle:
    (x1, y1), (x2, y2), (x3, y3) = (nodes[conn[0]], nodes[conn[1]],
                                    nodes[conn[2]])
    return Triangle(x1, y1, x2, y2, x3, y3)


def _segments_touch(a, b, c, d, eps: float) -> bool:
    def cross(ox, oy, px, py, qx, qy):
        return (px - ox) * (qy - oy) - (py - oy) * (qx - ox)

    def orient(p, q, r):
        return cross(p[0], p[1], q[0], q[1], r[0], r[1])

    def on_segment(p, q, r):
        return (min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
                and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps)

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    scale = max(1.0, abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]),
                abs(c[0]), abs(c[1]), abs(d[0]), abs(d[1]))
    tol = eps * scale * scale
    if (o1 > tol and o2 < -tol or o1 < -tol and o2 > tol) \
            and (o3 > tol and o4 < -tol or o3 < -tol and o4 > tol):
        return True
    if abs(o1) <= tol and on_segment(a, c, b):
        return True
    if abs(o2) <= tol and on_segment(a, d, b):
        return True
    if abs(o3) <= tol and on_segment(c, a, d):
        return True
    if abs(o4) <= tol and on_segment(c, b, d):
        return True
    return False


def _prepare_mesh(nodes, triangles):
    if isinstance(nodes, (str, bytes)):
        raise ValueError("nodes must be a sequence of (x, y) pairs")
    node_list = []
    for item in nodes:
        try:
            x, y = item
        except (TypeError, ValueError) as exc:
            raise ValueError("each node must be a pair (x, y)") from exc
        node_list.append((_finite(x, "node x"), _finite(y, "node y")))
    if len(node_list) < 3:
        raise ValueError("a conforming mesh needs at least three nodes")
    span = max(max(abs(x), abs(y)) for x, y in node_list)
    if not span > 0.0:
        raise ValueError("mesh has zero extent")
    coord_tol = 1e-12 * max(1.0, span)
    for i in range(len(node_list)):
        for j in range(i + 1, len(node_list)):
            dx = node_list[i][0] - node_list[j][0]
            dy = node_list[i][1] - node_list[j][1]
            if math.hypot(dx, dy) <= coord_tol:
                raise ValueError("mesh has duplicate node coordinates")
    try:
        tri_iter = list(triangles)
    except TypeError as exc:
        raise ValueError("triangles must be a sequence of node triples") from exc
    if not tri_iter:
        raise ValueError("at least one triangle is required")
    tri_list = []
    seen = set()
    for tri in tri_iter:
        try:
            vals = list(tri)
        except TypeError as exc:
            raise ValueError("each triangle must contain three node indices") from exc
        if len(vals) != 3:
            raise ValueError("each triangle must contain three node indices")
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError("triangle node indices must be integers")
            if not 0 <= v < len(node_list):
                raise ValueError("triangle node index out of range")
        if len(set(vals)) != 3:
            raise ValueError("triangle repeats a node")
        conn = (vals[0], vals[1], vals[2])
        _triangle_check(_triangle_from_nodes(node_list, conn))
        key = tuple(sorted(conn))
        if key in seen:
            raise ValueError("duplicate triangle in mesh")
        seen.add(key)
        tri_list.append(conn)
    # Conforming triangulation: each edge belongs to at most two triangles.
    edge_owners: dict[tuple[int, int], list[int]] = {}
    tri_edges = []
    for ti, conn in enumerate(tri_list):
        edges = []
        for a, b in ((conn[0], conn[1]), (conn[1], conn[2]),
                     (conn[2], conn[0])):
            key = (a, b) if a < b else (b, a)
            edge_owners.setdefault(key, []).append(ti)
            edges.append(key)
        tri_edges.append(edges)
    for key, owners in edge_owners.items():
        if len(owners) > 2:
            raise ValueError("non-manifold mesh edge shared by more than two triangles")
    # No node may lie inside another triangle or in the interior of its edge.
    tri_objs = [_triangle_from_nodes(node_list, conn) for conn in tri_list]
    for ni, (x, y) in enumerate(node_list):
        for ti, conn in enumerate(tri_list):
            if ni in conn:
                continue
            bary = _barycentric_normalized(tri_objs[ti], x, y)
            if min(bary) >= -_MESH_BARY_TOL:
                raise ValueError(
                    "nonconforming mesh: node lies on or inside a triangle "
                    "it is not connected to"
                )
    # Distinct triangle edges may not cross or touch without a shared node.
    all_edges = []
    for ti, edges in enumerate(tri_edges):
        for a, b in edges:
            all_edges.append((ti, a, b))
    for i in range(len(all_edges)):
        ti, a, b = all_edges[i]
        pa, pb = node_list[a], node_list[b]
        for j in range(i + 1, len(all_edges)):
            tj, c, d = all_edges[j]
            if ti == tj:
                continue
            if a == c or a == d or b == c or b == d:
                continue
            pc, pd = node_list[c], node_list[d]
            if _segments_touch(pa, pb, pc, pd, 1e-12):
                raise ValueError(
                    "nonconforming mesh: triangle edges cross or touch "
                    "without a shared node"
                )
    return tuple(node_list), tuple(tri_list)


def partition_bar(nodes, triangles, rebar: Rebar):
    """Split a straight bar across conforming T3 triangles.

    Each positive-length piece is owned by exactly one triangle. A piece lying
    on a shared edge or passing through a vertex is assigned to the triangle
    with the smallest index; strict interiors must be unique. Gaps and
    ambiguous overlaps are refused; the piece lengths sum to |Q - P| once.
    """
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    node_list, tri_list = _prepare_mesh(nodes, triangles)
    px, py, qx, qy = rebar.px, rebar.py, rebar.qx, rebar.qy
    dx, dy = qx - px, qy - py
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError("bar endpoints separation is not finite")
    scale = max(abs(dx), abs(dy))
    if not scale > 0.0 or not math.isfinite(scale):
        raise ValueError("bar has zero or non-finite length")
    total = scale * math.hypot(dx / scale, dy / scale)
    if not math.isfinite(total) or total < _MIN_NORMAL:
        raise ValueError("bar length is outside the normal f64 range")
    tri_objs = [_triangle_from_nodes(node_list, conn) for conn in tri_list]
    breaks = [0.0]
    roots = []
    for tri in tri_objs:
        lp = _barycentric_normalized(tri, px, py)
        lq = _barycentric_normalized(tri, qx, qy)
        for i in range(3):
            delta = lq[i] - lp[i]
            if delta != 0.0:
                t = -lp[i] / delta
                if 0.0 < t < 1.0 and math.isfinite(t):
                    roots.append(t)
    roots.sort()
    for t in roots:
        if t - breaks[-1] > _MESH_BREAK_TOL:
            breaks.append(t)
    if 1.0 - breaks[-1] > _MESH_BREAK_TOL:
        breaks.append(1.0)
    else:
        breaks[-1] = 1.0
    if len(breaks) < 2:
        raise ValueError("bar partition produced no interval")
    intervals = []
    for k in range(len(breaks) - 1):
        t0, t1 = breaks[k], breaks[k + 1]
        if not t1 > t0:
            continue
        tm = 0.5 * (t0 + t1)
        mx = px + tm * dx
        my = py + tm * dy
        strict = []
        contained = []
        for ti, tri in enumerate(tri_objs):
            bary = _barycentric_normalized(tri, mx, my)
            if min(bary) < -_BAR_INSIDE_TOL:
                continue
            # A T3 is convex. Use the same endpoint test as _bar_geometry
            # before applying the index tie-break on a shared edge.
            if any(min(_barycentric_normalized(tri, px + t * dx, py + t * dy))
                   < -_BAR_INSIDE_TOL for t in (t0, t1)):
                continue
            contained.append(ti)
            if min(bary) > _BAR_INSIDE_TOL:
                strict.append(ti)
        if len(strict) > 1:
            raise ValueError("ambiguous bar overlap: interval lies inside multiple triangles")
        if len(strict) == 1:
            owner = strict[0]
        else:
            if not contained:
                raise ValueError("bar gap: an interval is not covered by any triangle")
            owner = min(contained)
        intervals.append((t0, t1, owner))
    merged = []
    for t0, t1, owner in intervals:
        if merged and merged[-1][2] == owner:
            merged[-1] = (merged[-1][0], t1, owner)
        else:
            merged.append((t0, t1, owner))
    segments = []
    length_sum = 0.0
    for index, (t0, t1, owner) in enumerate(merged):
        conn = tri_list[owner]
        triangle = tri_objs[owner]
        spx = px + t0 * dx
        spy = py + t0 * dy
        sqx = px + t1 * dx
        sqy = py + t1 * dy
        seg_rebar = Rebar(rebar.As, spx, spy, sqx, sqy)
        geometry = _bar_geometry(triangle, seg_rebar)
        length = geometry["length"]
        if not length > 0.0:
            raise ValueError("partition produced a non-positive segment length")
        length_sum += length
        segments.append(MeshBarSegment(
            index=index, nodes=conn, triangle=triangle,
            px=spx, py=spy, qx=sqx, qy=sqy, length=length,
        ))
    if abs(length_sum - total) > 1e-8 * max(total, length_sum):
        raise ValueError("partition segment lengths do not add up to the full bar length")
    if not segments:
        raise ValueError("bar partition produced no segment")
    return tuple(segments)


def _mesh_displacements(displacements, dof: int):
    out = []
    if isinstance(displacements, (str, bytes)):
        raise ValueError("displacements must be a sequence of step vectors")
    for step in displacements:
        try:
            values = list(step)
        except TypeError as exc:
            raise ValueError("each displacement step must be a sequence") from exc
        if len(values) != dof:
            raise ValueError(
                f"each mesh displacement step must contain {dof} values"
            )
        out.append(tuple(_finite(x, "displacement") for x in values))
    if not out:
        raise ValueError("at least one displacement step is required")
    return tuple(out)


def _mesh_segments_for(steel: Steel, nodes, triangles, rebar: Rebar):
    node_list, tri_list = _prepare_mesh(nodes, triangles)
    segments = partition_bar(node_list, tri_list, rebar)
    total = sum(seg.length for seg in segments)
    return node_list, tri_list, segments, total


def format_mesh_bar_model(
    steel: Steel, nodes, triangles, rebar: Rebar,
    displacements,
) -> str:
    """Format the conforming T3 mesh rebar assembly model."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    node_list, tri_list, segments, total = _mesh_segments_for(
        steel, nodes, triangles, rebar,
    )
    values = _mesh_displacements(displacements, 2 * len(node_list))
    lines = [
        "# reinforced embedded rebar mesh model",
        "steel " + " ".join(_format_number(x) for x in
                            (steel.Es, steel.fy, steel.H)),
        f"nodes {len(node_list)}",
        "bar " + " ".join(_format_number(x) for x in
                          (rebar.As, rebar.px, rebar.py, rebar.qx, rebar.qy)),
    ]
    for seg in segments:
        tri = seg.triangle
        lines.append(
            "segment "
            + " ".join(str(v) for v in seg.nodes)
            + " "
            + " ".join(_format_number(x) for x in (
                tri.x1, tri.y1, tri.x2, tri.y2, tri.x3, tri.y3,
                seg.px, seg.py, seg.qx, seg.qy,
            ))
        )
    for step in values:
        lines.append("displacement " + " ".join(_format_number(x) for x in step))
    return "\n".join(lines) + "\n"


def _parse_mesh_headers(headers, steel: Steel, nodes, triangles, rebar: Rebar,
                        segments):
    if len(headers) != 6 + len(segments):
        raise PilotError(f"expected {6 + len(segments)} header lines, got {len(headers)}")
    if not headers[0].startswith("# reinforced embedded rebar mesh:"):
        raise PilotError("missing embedded rebar mesh identity header")
    steel_tokens = headers[1].split()
    if (len(steel_tokens) != 8 or steel_tokens[:3] != ["#", "steel", "Es_Pa"]
            or steel_tokens[4] != "fy_Pa" or steel_tokens[6] != "H_Pa"):
        raise PilotError("malformed mesh steel header")
    _check_header_value(steel_tokens[3], "steel Es_Pa", steel.Es)
    _check_header_value(steel_tokens[5], "steel fy_Pa", steel.fy)
    _check_header_value(steel_tokens[7], "steel H_Pa", steel.H)
    bar_tokens = headers[2].split()
    if (len(bar_tokens) != 8 or bar_tokens[:3] != ["#", "bar", "As_m2"]
            or bar_tokens[4] != "length_m" or bar_tokens[6] != "segment_count"):
        raise PilotError("malformed mesh bar header")
    _check_header_value(bar_tokens[3], "bar As_m2", rebar.As)
    total = sum(seg.length for seg in segments)
    _check_header_value(bar_tokens[5], "bar length_m", total)
    try:
        count = int(bar_tokens[7])
    except ValueError as exc:
        raise PilotError("malformed segment_count header") from exc
    if count != len(segments):
        raise PilotError("segment_count does not match the partition")
    node_tokens = headers[3].split()
    if len(node_tokens) != 3 or node_tokens[:2] != ["#", "nodes"]:
        raise PilotError("malformed nodes header")
    try:
        node_count = int(node_tokens[2])
    except ValueError as exc:
        raise PilotError("malformed nodes header count") from exc
    if node_count != len(nodes):
        raise PilotError("nodes header count does not match the mesh")
    for i, seg in enumerate(segments):
        tokens = headers[4 + i].split()
        if len(tokens) != 23 or tokens[:2] != ["#", "segment"]:
            raise PilotError(f"malformed segment header {i}")
        try:
            header_index = int(tokens[2])
            header_nodes = (int(tokens[3]), int(tokens[4]), int(tokens[5]))
        except ValueError as exc:
            raise PilotError(f"malformed segment header {i}") from exc
        if header_index != seg.index or header_nodes != seg.nodes:
            raise PilotError(f"segment header {i} index or nodes mismatch")
        tri = seg.triangle
        expected = (
            tri.x1, tri.y1, tri.x2, tri.y2, tri.x3, tri.y3,
            seg.px, seg.py, seg.qx, seg.qy, seg.length,
        )
        for k, want in enumerate(expected):
            _check_header_value(tokens[6 + k], f"segment {i} geometry", want)
        geometry = _bar_geometry(
            tri, Rebar(rebar.As, seg.px, seg.py, seg.qx, seg.qy),
        )
        _check_header_value(tokens[16], f"segment {i} length", geometry["length"])
        for k in range(6):
            _check_header_value(tokens[17 + k], f"segment {i} b{k}",
                                geometry["b"][k])
    seg_cols = headers[4 + len(segments)].split()
    if seg_cols[:2] != ["#", "segment_columns"] \
            or tuple(seg_cols[2:]) != _MESH_SEGMENT_COLUMNS:
        raise PilotError("unexpected segment column header")
    glob_cols = headers[5 + len(segments)].split()
    if glob_cols[:2] != ["#", "global_columns"] \
            or tuple(glob_cols[2:]) != _MESH_GLOBAL_COLUMNS:
        raise PilotError("unexpected global column header")


def _compare_sparse(reported, reference, what: str, step: int, identity):
    reported_map = {}
    previous = None
    for key in reported:
        if previous is not None and key <= previous:
            raise PilotError(f"step {step}: {what} entries are not strictly sorted")
        previous = key
    for item in reported:
        if identity == "force":
            row, value = item
            key = row
        else:
            row, col, value = item
            key = (row, col)
        if key in reported_map:
            raise PilotError(f"step {step}: duplicate {what} entry")
        reported_map[key] = value
    scale = max([abs(v) for v in reported_map.values()] + [0.0])
    for key in set(reported_map) | set(reference):
        a = reported_map.get(key, 0.0)
        b = reference.get(key, 0.0)
        if abs(a - b) > 1e-8 * max(scale, abs(a), abs(b), 1e-300):
            raise PilotError(
                f"step {step}: {what} entry {key} disagrees with segment assembly"
            )


def _parse_mesh_bar_output(
    stdout: str, steel: Steel, nodes, triangles, rebar: Rebar,
    segments, displacements,
):
    node_list = tuple(nodes)
    tri_list = tuple(triangles)
    dof = 2 * len(node_list)
    lines = stdout.splitlines()
    headers = [line for line in lines if line.startswith("#")]
    data = [line for line in lines if not line.startswith("#")]
    _parse_mesh_headers(headers, steel, node_list, tri_list, rebar, segments)
    geometries = []
    for seg in segments:
        geometry = _bar_geometry(
            seg.triangle, Rebar(rebar.As, seg.px, seg.py, seg.qx, seg.qy),
        )
        geometries.append(geometry)
    states = [(0.0, 0.0, 0.0) for _ in segments]
    pos = 0
    records = []
    for expected_step, target in enumerate(displacements, 1):
        seg_records = []
        force_ref: dict[int, float] = {}
        tan_ref: dict[tuple[int, int], float] = {}
        energy_ref = 0.0
        ddiss_ref = 0.0
        for s, seg in enumerate(segments):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing segment {s} record")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 16 or fields[0] != "segment":
                raise PilotError(f"step {expected_step}: malformed segment record")
            try:
                seg_index = int(fields[1])
                step_index = int(fields[2])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid segment indices") from exc
            if seg_index != s or step_index != expected_step:
                raise PilotError(f"step {expected_step}: segment index/step mismatch")
            length = _num(fields[3], "segment length")
            strain = _num(fields[4], "segment strain")
            s_stress = _num(fields[5], "segment stress")
            s_yield = _num(fields[6], "segment yield")
            s_eps_p = _num(fields[7], "segment plastic strain")
            s_alpha = _num(fields[8], "segment alpha")
            s_tangent = _num(fields[9], "segment tangent")
            s_diss = _num(fields[10], "segment dissipation")
            s_ddiss = _num(fields[11], "segment step dissipation")
            s_energy = _num(fields[12], "segment energy")
            regime = fields[13]
            axial = _num(fields[14], "segment axial force")
            seg_energy = _num(fields[15], "segment energy total")
            if regime not in _STEEL_REGIMES:
                raise PilotError(f"step {expected_step}: invalid segment regime")
            geometry = geometries[s]
            b = geometry["b"]
            local = []
            for node in seg.nodes:
                local.extend((target[2 * node], target[2 * node + 1]))
            strain_terms = [b[i] * local[i] for i in range(6)]
            strain_ref = sum(strain_terms)
            strain_scale = max(abs(strain_ref),
                               sum(abs(v) for v in strain_terms))
            if abs(strain - strain_ref) > 1e-9 * strain_scale + 1e-300:
                raise PilotError(
                    f"step {expected_step}: segment {s} strain does not match "
                    "bonded interpolation"
                )
            ref = _steel_ref_step(steel, states[s], strain)
            if regime != ref["regime"]:
                raise PilotError(f"step {expected_step}: segment {s} regime mismatch")
            if not _close(s_stress, ref["stress"], abs(ref["stress"]), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} stress mismatch")
            if not _close(s_yield, ref["yield"], abs(ref["yield"]), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} yield mismatch")
            if not _close(s_eps_p, ref["eps_p"],
                          max(abs(ref["eps_p"]), abs(strain)), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} plastic strain mismatch")
            if not _close(s_alpha, ref["alpha"],
                          max(abs(ref["alpha"]), abs(ref["eps_p"]), abs(strain)), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} alpha mismatch")
            if not _close(s_tangent, ref["tangent"], abs(ref["tangent"]), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} tangent mismatch")
            if not _close(s_diss, ref["dissipation"], abs(ref["dissipation"]), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} dissipation mismatch")
            if not _close(s_ddiss, ref["ddiss"], max(abs(ref["ddiss"]), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} step dissipation mismatch")
            if not _close(s_energy, ref["energy"], abs(ref["energy"]), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} energy mismatch")
            if not _close(length, seg.length, abs(seg.length), 1e-9):
                raise PilotError(f"step {expected_step}: segment {s} length mismatch")
            axial_ref = rebar.As * s_stress
            if not _close(axial, axial_ref, abs(axial_ref)):
                raise PilotError(f"step {expected_step}: segment {s} axial force mismatch")
            seg_energy_ref = rebar.As * seg.length * ref["energy"]
            if not _close(seg_energy, seg_energy_ref, abs(seg_energy_ref), 1e-8):
                raise PilotError(f"step {expected_step}: segment {s} total energy mismatch")
            states[s] = ref["state"]
            energy_ref += seg_energy_ref
            ddiss_ref += rebar.As * seg.length * ref["ddiss"]
            f_local = [axial_ref * seg.length * b[i] for i in range(6)]
            stiffness = rebar.As * ref["tangent"] * seg.length
            for i in range(6):
                row = 2 * seg.nodes[i // 2] + i % 2
                force_ref[row] = force_ref.get(row, 0.0) + f_local[i]
                for j in range(6):
                    col = 2 * seg.nodes[j // 2] + j % 2
                    key = (row, col)
                    tan_ref[key] = tan_ref.get(key, 0.0) + stiffness * b[i] * b[j]
            seg_records.append(MeshBarSegmentStep(
                step=expected_step, segment=s, length=length, strain=strain,
                steel_stress=s_stress, steel_yield=s_yield,
                steel_plastic_strain=s_eps_p, steel_alpha=s_alpha,
                steel_tangent=s_tangent, steel_dissipation=s_diss,
                steel_dissipation_step=s_ddiss, steel_energy=s_energy,
                steel_regime=regime, axial_force=axial,
                segment_energy=seg_energy,
            ))
        if pos >= len(data):
            raise PilotError(f"step {expected_step}: missing global record")
        fields = data[pos].split()
        pos += 1
        if len(fields) != 7 or fields[0] != "global":
            raise PilotError(f"step {expected_step}: malformed global record")
        try:
            g_step = int(fields[1])
            nnz_f = int(fields[5])
            nnz_t = int(fields[6])
        except ValueError as exc:
            raise PilotError(f"step {expected_step}: invalid global record integers") from exc
        if g_step != expected_step:
            raise PilotError(f"step {expected_step}: global step mismatch")
        g_length = _num(fields[2], "global length")
        g_energy = _num(fields[3], "global energy")
        g_ddiss = _num(fields[4], "global step dissipation")
        total = sum(seg.length for seg in segments)
        if not _close(g_length, total, total, 1e-9):
            raise PilotError(f"step {expected_step}: global length mismatch")
        if not _close(g_energy, energy_ref, abs(energy_ref), 1e-8):
            raise PilotError(f"step {expected_step}: global energy is not additive")
        if not _close(g_ddiss, ddiss_ref, abs(ddiss_ref), 1e-8):
            raise PilotError(f"step {expected_step}: global dissipation is not additive")
        if nnz_f < 0 or nnz_t < 0:
            raise PilotError(f"step {expected_step}: negative sparse counts")
        forces = []
        prev_row = -1
        for _ in range(nnz_f):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing force entry")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 4 or fields[0] != "force":
                raise PilotError(f"step {expected_step}: malformed force entry")
            try:
                f_step = int(fields[1])
                row = int(fields[2])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid force indices") from exc
            if f_step != expected_step or not 0 <= row < dof:
                raise PilotError(f"step {expected_step}: force step or row out of range")
            if row <= prev_row:
                raise PilotError(f"step {expected_step}: force rows not strictly sorted")
            prev_row = row
            value = _num(fields[3], "force value")
            if value == 0.0:
                raise PilotError(f"step {expected_step}: zero force stored in sparse output")
            forces.append((row, value))
        tangent = []
        prev_key = (-1, -1)
        for _ in range(nnz_t):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing tangent entry")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 5 or fields[0] != "tangent":
                raise PilotError(f"step {expected_step}: malformed tangent entry")
            try:
                t_step = int(fields[1])
                row = int(fields[2])
                col = int(fields[3])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid tangent indices") from exc
            if t_step != expected_step or not 0 <= row < dof or not 0 <= col < dof:
                raise PilotError(f"step {expected_step}: tangent step or indices out of range")
            if (row, col) <= prev_key:
                raise PilotError(f"step {expected_step}: tangent entries not strictly sorted")
            prev_key = (row, col)
            value = _num(fields[4], "tangent value")
            if value == 0.0:
                raise PilotError(f"step {expected_step}: zero tangent stored in sparse output")
            tangent.append((row, col, value))
        _compare_sparse(forces, force_ref, "force", expected_step, "force")
        _compare_sparse(tangent, tan_ref, "tangent", expected_step, "tangent")
        records.append(MeshBarStepRecord(
            step=expected_step, length=g_length, energy=g_energy,
            dissipation_step=g_ddiss, forces=tuple(forces),
            tangent=tuple(tangent), segments=tuple(seg_records),
        ))
    if pos != len(data):
        raise PilotError("unexpected extra data lines after the last step")
    return tuple(records)


def solve_bar_mesh(
    steel: Steel, nodes, triangles, rebar: Rebar, displacements, *,
    binary: str | Path | None = None, timeout: float = 30.0,
) -> MeshBarResult:
    """Partition a bar across a conforming T3 mesh and run the Blood assembly."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    node_list, tri_list, segments, total = _mesh_segments_for(
        steel, nodes, triangles, rebar,
    )
    displacement_tuple = _mesh_displacements(displacements, 2 * len(node_list))
    text = format_mesh_bar_model(
        steel, node_list, tri_list, rebar, displacement_tuple,
    )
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
    records = _parse_mesh_bar_output(
        proc.stdout, steel, node_list, tri_list, rebar, segments,
        displacement_tuple,
    )
    return MeshBarResult(
        steel=steel, nodes=node_list, triangles=tri_list, rebar=rebar,
        segments=segments, length=total, steps=records,
    )


# ---- Coupled T3 concrete + embedded rebar tie --------------------------------

_COUPLED_FORMULATIONS = ("local_net_volume", "uniform_smeared_net")
_COUPLED_CONCRETE_COLUMNS = (
    "step", "element", "area_m2", "thickness_m", "volume_m3", "exx", "eyy",
    "gamma_xy", "sxx_Pa", "syy_Pa", "sxy_Pa", "damage", "kappa",
    "tangent_Pa", "secant_Pa", "energy_density_J_m3", "stored_energy_J",
)
_COUPLED_STEEL_COLUMNS = (
    "step", "segment", "length_m", "strain", "steel_stress_Pa",
    "steel_yield_Pa", "steel_plastic_strain", "steel_alpha",
    "steel_tangent_Pa", "steel_dissipation_J_m3",
    "steel_dissipation_step_J_m3", "steel_energy_J_m3", "steel_regime",
    "axial_force_N", "segment_energy_J", "segment_dissipation_step_J",
)
_COUPLED_NODE_COLUMNS = (
    "step", "node", "ux_m", "uy_m", "fx_concrete_N", "fy_concrete_N",
    "fx_steel_N", "fy_steel_N", "fx_total_N", "fy_total_N",
)
_COUPLED_GLOBAL_COLUMNS = (
    "step", "u_bar_m", "free_dofs", "newton_iterations", "predictor_used",
    "residual_max_N", "residual_x_N", "residual_y_N",
    "tangent_condensed_N_per_m", "energy_concrete_J", "energy_steel_J",
    "energy_total_J", "diss_concrete_step_J", "diss_concrete_cum_J",
    "diss_steel_step_J", "diss_steel_cum_J", "diss_total_step_J",
    "diss_total_cum_J", "reaction_fixed_x_N", "reaction_driven_x_N",
    "reaction_fixed_y_N", "reaction_driven_y_N", "volume_concrete_m3",
    "volume_steel_m3",
)


@dataclass(frozen=True)
class ElasticConcrete:
    """Plane-stress elastic concrete with Young modulus Ec (Pa) and nu."""
    Ec: float
    nu: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "Ec", _finite(self.Ec, "Ec"))
        object.__setattr__(self, "nu", _finite(self.nu, "nu"))
        if not self.Ec > 0.0:
            raise ValueError("Ec must be greater than zero")
        if not -1.0 < self.nu < 0.5:
            raise ValueError("nu must satisfy -1 < nu < 0.5")


@dataclass(frozen=True)
class MazarsConcrete:
    """Plane-stress 2D Mazars tension-damage concrete (nu, K0, AT, BT)."""
    Ec: float
    nu: float
    K0: float
    AT: float
    BT: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "Ec", _finite(self.Ec, "Ec"))
        object.__setattr__(self, "nu", _finite(self.nu, "nu"))
        object.__setattr__(self, "K0", _finite(self.K0, "K0"))
        object.__setattr__(self, "AT", _finite(self.AT, "AT"))
        object.__setattr__(self, "BT", _finite(self.BT, "BT"))
        if not self.Ec > 0.0:
            raise ValueError("Ec must be greater than zero")
        if not -1.0 < self.nu < 0.5:
            raise ValueError("nu must satisfy -1 < nu < 0.5")
        if not self.K0 > 0.0:
            raise ValueError("K0 must be greater than zero")
        if not 0.0 <= self.AT <= 1.0:
            raise ValueError("AT must lie in [0, 1]")
        if not self.BT >= 0.0:
            raise ValueError("BT must be non-negative")


@dataclass(frozen=True)
class CoupledTieModel:
    """Coupled T3 concrete membrane plus one straight embedded steel bar."""
    concrete: ElasticConcrete | MazarsConcrete
    steel: Steel
    thickness: float
    formulation: str
    nodes: tuple[tuple[float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    rebar: Rebar
    fixed: tuple[tuple[int, int], ...]
    driven: tuple[tuple[int, int], ...]
    experimental_line_search: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.experimental_line_search, bool):
            raise ValueError("experimental_line_search must be a boolean")
        if not isinstance(self.concrete, (ElasticConcrete, MazarsConcrete)):
            raise ValueError(
                "concrete must be an ElasticConcrete or MazarsConcrete instance"
            )
        if not isinstance(self.steel, Steel):
            raise ValueError("steel must be a Steel instance")
        if not isinstance(self.rebar, Rebar):
            raise ValueError("rebar must be a Rebar instance")
        object.__setattr__(self, "thickness", _finite(self.thickness, "thickness"))
        if not self.thickness > 0.0:
            raise ValueError("thickness must be greater than zero")
        if self.formulation not in _COUPLED_FORMULATIONS:
            raise ValueError(
                "formulation must be local_net_volume or uniform_smeared_net"
            )
        try:
            nodes_in = list(self.nodes)
            tris_in = list(self.triangles)
        except TypeError as exc:
            raise ValueError("nodes and triangles must be sequences") from exc
        nodes = []
        for item in nodes_in:
            try:
                x, y = item
            except (TypeError, ValueError) as exc:
                raise ValueError("each node must be a pair (x, y)") from exc
            nodes.append((_finite(x, "node x"), _finite(y, "node y")))
        triangles = []
        for item in tris_in:
            try:
                raw = list(item)
            except TypeError as exc:
                raise ValueError("each triangle must contain three node indices") from exc
            if len(raw) != 3:
                raise ValueError("each triangle must contain three node indices")
            for value in raw:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError("triangle node indices must be integers")
            triangles.append((raw[0], raw[1], raw[2]))
        node_list, tri_list = _prepare_mesh(nodes, triangles)
        _mesh_segments_for(self.steel, node_list, tri_list, self.rebar)
        object.__setattr__(self, "nodes", node_list)
        object.__setattr__(self, "triangles", tri_list)

        def clean(pairs, name):
            out = []
            seen = set()
            try:
                raw = list(pairs)
            except TypeError as exc:
                raise ValueError(f"{name} must be a sequence of (node, axis) pairs") from exc
            for item in raw:
                try:
                    node, axis = item
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} entries must be (node, axis) pairs") from exc
                if isinstance(node, bool) or not isinstance(node, int):
                    raise ValueError(f"{name} node index must be an integer")
                if isinstance(axis, bool) or not isinstance(axis, int) or axis not in (0, 1):
                    raise ValueError(f"{name} axis must be 0 (x) or 1 (y)")
                if not 0 <= node < len(node_list):
                    raise ValueError(f"{name} node index out of range")
                key = (node, axis)
                if key in seen:
                    raise ValueError(f"{name} repeats dof {key}")
                seen.add(key)
                out.append(key)
            return tuple(out)

        fixed = clean(self.fixed, "fixed")
        driven = clean(self.driven, "driven")
        overlap = set(fixed) & set(driven)
        if overlap:
            raise ValueError("a dof cannot be both fixed and driven")
        if not (fixed or driven):
            raise ValueError("at least one fixed or driven dof is required")
        dof = 2 * len(node_list)
        prescribed = {(2 * n + a) for n, a in fixed} | {
            (2 * n + a) for n, a in driven
        }
        if len(prescribed) == dof:
            raise ValueError("the model has no free dof")
        object.__setattr__(self, "fixed", fixed)
        object.__setattr__(self, "driven", driven)


@dataclass(frozen=True)
class CoupledConcreteElementStep:
    step: int
    element: int
    area: float
    thickness: float
    volume: float
    exx: float
    eyy: float
    gxy: float
    sxx: float
    syy: float
    sxy: float
    damage: float
    kappa: float
    tangent: float
    secant: float
    energy_density: float
    stored_energy: float


@dataclass(frozen=True)
class CoupledSteelSegmentStep:
    step: int
    segment: int
    length: float
    strain: float
    steel_stress: float
    steel_yield: float
    steel_plastic_strain: float
    steel_alpha: float
    steel_tangent: float
    steel_dissipation: float
    steel_dissipation_step: float
    steel_energy: float
    steel_regime: str
    axial_force: float
    segment_energy: float
    segment_dissipation_step: float


@dataclass(frozen=True)
class CoupledNodeStep:
    step: int
    node: int
    ux: float
    uy: float
    fx_concrete: float
    fy_concrete: float
    fx_steel: float
    fy_steel: float
    fx_total: float
    fy_total: float


@dataclass(frozen=True)
class CoupledStepRecord:
    step: int
    u_bar: float
    free_dofs: int
    newton_iterations: int
    predictor_used: bool
    residual_max: float
    residual_x: float
    residual_y: float
    tangent_condensed: float
    energy_concrete: float
    energy_steel: float
    energy_total: float
    diss_concrete_step: float
    diss_concrete_cum: float
    diss_steel_step: float
    diss_steel_cum: float
    diss_total_step: float
    diss_total_cum: float
    reaction_fixed_x: float
    reaction_driven_x: float
    reaction_fixed_y: float
    reaction_driven_y: float
    volume_concrete: float
    volume_steel: float
    concrete_elements: tuple[CoupledConcreteElementStep, ...]
    steel_segments: tuple[CoupledSteelSegmentStep, ...]
    nodes: tuple[CoupledNodeStep, ...]


@dataclass(frozen=True)
class CoupledResult:
    model: CoupledTieModel
    loads: tuple[float, ...]
    segments: tuple[MeshBarSegment, ...]
    length: float
    steps: tuple[CoupledStepRecord, ...]


def _coupled_plane_stress_constants(concrete: ElasticConcrete):
    E, nu = concrete.Ec, concrete.nu
    d11 = E / (1.0 - nu * nu)
    d12 = nu * d11
    d33 = 0.5 * E / (1.0 + nu)
    return d11, d12, d33


def _mazars_decay(arg: float) -> float:
    if math.isnan(arg) or arg < 0.0:
        raise PilotError("Mazars damage exponent is not finite")
    if not math.isfinite(arg) or arg > 1500.0:
        return 0.0
    return math.exp(-arg)


def _mazars_keep(kappa: float, k0: float, at: float, bt: float) -> float:
    if not kappa > k0:
        return 1.0
    delta = kappa - k0
    decay = _mazars_decay(bt * delta)
    value = (1.0 - at) * (k0 / kappa) + at * decay
    if not math.isfinite(value):
        raise PilotError("Mazars retained stiffness is not finite")
    return min(1.0, max(0.0, value))


def _mazars_d_prime(kappa: float, k0: float, at: float, bt: float) -> float:
    if not kappa > k0:
        return 0.0
    decay = _mazars_decay(bt * (kappa - k0))
    value = (1.0 - at) * (k0 / (kappa * kappa)) + at * bt * decay
    if not math.isfinite(value) or value < 0.0:
        raise PilotError("Mazars damage slope is not finite")
    return value


def _mazars_diss_exp_antiderivative(concrete, kappa: float) -> float:
    e, k0, at, bt = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    if not math.isfinite(kappa) or not kappa >= k0:
        raise PilotError("Mazars dissipation evaluation point is invalid")
    if at == 0.0 or bt == 0.0:
        return 0.0
    arg = bt * (kappa - k0)
    decay = _mazars_decay(arg)
    if decay == 0.0:
        return 0.0
    inv = 1.0 / bt
    poly = kappa * kappa + 2.0 * kappa * inv + 2.0 * inv * inv
    value = -0.5 * e * at * poly * decay
    if not math.isfinite(value):
        raise PilotError("Mazars dissipation antiderivative is not finite")
    return value


_GAUSS_X5 = (
    -0.9061798459386640, -0.5384693101056831, 0.0,
    0.5384693101056831, 0.9061798459386640,
)
_GAUSS_W5 = (
    0.2369268850561891, 0.47862867049936647, 0.5688888888888889,
    0.47862867049936647, 0.2369268850561891,
)


def _mazars_diss_increment(concrete, previous_kappa: float, new_kappa: float) -> float:
    if not new_kappa > previous_kappa or not new_kappa > concrete.K0:
        return 0.0
    low = max(previous_kappa, concrete.K0)
    span = new_kappa - low
    if not math.isfinite(span) or not span > 0.0:
        return 0.0
    e, k0, at, bt = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    linear = 0.5 * e * (1.0 - at) * k0 * span
    if not math.isfinite(linear):
        raise PilotError("Mazars linear dissipation increment is not finite")
    exp_part = 0.0
    if at != 0.0 and bt != 0.0:
        delta_arg = bt * span
        if math.isfinite(delta_arg) and delta_arg <= 1.0:
            mid = 0.5 * (low + new_kappa)
            half = 0.5 * span
            total = 0.0
            for gx, gw in zip(_GAUSS_X5, _GAUSS_W5):
                node = mid + half * gx
                decay = _mazars_decay(bt * (node - k0))
                term = 0.5 * e * at * bt * node * node * decay
                if not math.isfinite(term):
                    raise PilotError("Mazars quadrature term is not finite")
                total += gw * term
            exp_part = half * total
        else:
            exp_part = (
                _mazars_diss_exp_antiderivative(concrete, new_kappa)
                - _mazars_diss_exp_antiderivative(concrete, low)
            )
        if not math.isfinite(exp_part):
            raise PilotError("Mazars exponential dissipation increment is not finite")
    value = linear + exp_part
    if not math.isfinite(value) or value < 0.0:
        raise PilotError("Mazars dissipation increment is not finite")
    return value


def _mazars_plane_trial(concrete: MazarsConcrete, previous_kappa: float,
                        exx: float, eyy: float, gxy: float):
    if not math.isfinite(previous_kappa) or previous_kappa < 0.0:
        raise PilotError("concrete kappa history is invalid")
    if not all(math.isfinite(v) for v in (exx, eyy, gxy)):
        raise PilotError("concrete plane strain is not finite")
    E, nu = concrete.Ec, concrete.nu
    a, b, gam = exx, eyy, gxy
    peak = max(abs(a), abs(b), abs(gam))
    if peak == 0.0:
        e1 = e2 = 0.0
        v1x, v1y, v2x, v2y = 1.0, 0.0, 0.0, 1.0
    else:
        sa, sb, sg = a / peak, b / peak, gam / peak
        c = 0.5 * sg
        d = 0.5 * (sa - sb)
        mid = 0.5 * (sa + sb)
        r = math.hypot(d, c)
        e1 = (mid + r) * peak
        e2 = (mid - r) * peak
        if r == 0.0:
            v1x, v1y, v2x, v2y = 1.0, 0.0, 0.0, 1.0
        else:
            theta = 0.5 * math.atan2(c, d)
            ct, st = math.cos(theta), math.sin(theta)
            v1x, v1y, v2x, v2y = ct, st, -st, ct
    ezz_factor = -nu / (1.0 - nu)
    e3 = ezz_factor * (exx + eyy)
    p1, p2, p3 = max(e1, 0.0), max(e2, 0.0), max(e3, 0.0)
    top = max(p1, p2, p3)
    eps_eq = 0.0 if top == 0.0 else top * math.sqrt(
        (p1 / top) ** 2 + (p2 / top) ** 2 + (p3 / top) ** 2
    )
    loading = (
        eps_eq > previous_kappa
        and eps_eq - previous_kappa
        > MAZARS_LOADING_REL * max(previous_kappa, concrete.K0)
    )
    kappa = eps_eq if loading else previous_kappa
    keep = _mazars_keep(kappa, concrete.K0, concrete.AT, concrete.BT)
    damage = 1.0 - keep
    d11 = E / (1.0 - nu * nu)
    d12 = nu * d11
    d33 = 0.5 * E / (1.0 + nu)
    eff = (
        d11 * exx + d12 * eyy,
        d12 * exx + d11 * eyy,
        d33 * gxy,
    )
    stress = tuple(keep * v for v in eff)
    if eps_eq > 0.0:
        gx = (p1 * v1x * v1x + p2 * v2x * v2x + p3 * ezz_factor) / eps_eq
        gy = (p1 * v1y * v1y + p2 * v2y * v2y + p3 * ezz_factor) / eps_eq
        gg = (p1 * v1x * v1y + p2 * v2x * v2y) / eps_eq
    else:
        gx = gy = gg = 0.0
    active_damage = loading and kappa > concrete.K0
    if active_damage:
        keep_lin = (1.0 - concrete.AT) * concrete.K0 / kappa
        keep_exp = concrete.AT * _mazars_decay(concrete.BT * (kappa - concrete.K0))
    else:
        keep_lin = keep_exp = 0.0
    dmat = (d11, d12, 0.0, d12, d11, 0.0, 0.0, 0.0, d33)
    gvec = (gx, gy, gg)
    tangent_list = []
    for i in range(3):
        for j in range(3):
            dij = dmat[3 * i + j]
            if active_damage:
                value = ((keep_lin / kappa)
                         * (kappa * dij - eff[i] * gvec[j])
                         + keep_exp * (dij - concrete.BT * eff[i] * gvec[j]))
            else:
                value = keep * dij
            tangent_list.append(value)
    tangent = tuple(tangent_list)
    secant = (
        keep * d11, keep * d12, 0.0,
        keep * d12, keep * d11, 0.0,
        0.0, 0.0, keep * d33,
    )
    if not all(math.isfinite(v) for v in stress + tangent + secant):
        raise PilotError("Mazars plane response is not finite")
    energy = 0.5 * (stress[0] * exx + stress[1] * eyy + stress[2] * gxy)
    diss_step = _mazars_diss_increment(concrete, previous_kappa, kappa)
    diss_cum = _mazars_diss_increment(concrete, 0.0, kappa)
    if kappa <= concrete.K0:
        regime = "elastic"
    elif loading:
        regime = "damage"
    else:
        regime = "secant"
    return {
        "stress": stress,
        "keep": keep,
        "damage": damage,
        "kappa": kappa,
        "eps_eq": eps_eq,
        "tangent": tangent,
        "tangent_scalar": tangent[0],
        "secant": secant,
        "secant_scalar": keep * E,
        "energy": energy,
        "loading": loading,
        "regime": regime,
        "diss_step": diss_step,
        "diss_cum": diss_cum,
    }


def _elastic_plane_response(concrete, exx, eyy, gxy):
    E, nu = concrete.Ec, concrete.nu
    d11 = E / (1.0 - nu * nu)
    d12 = nu * d11
    d33 = 0.5 * E / (1.0 + nu)
    sxx = d11 * exx + d12 * eyy
    syy = d12 * exx + d11 * eyy
    sxy = d33 * gxy
    tangent = (d11, d12, 0.0, d12, d11, 0.0, 0.0, 0.0, d33)
    return {
        "stress": (sxx, syy, sxy),
        "damage": 0.0,
        "kappa": 0.0,
        "tangent": tangent,
        "tangent_scalar": E,
        "secant_scalar": E,
        "energy": 0.5 * (sxx * exx + syy * eyy + sxy * gxy),
        "regime": "elastic",
        "diss_step": 0.0,
        "diss_cum": 0.0,
    }


def _coupled_triangle_geometry(nodes, conn):
    x0, y0 = nodes[conn[0]]
    x1, y1 = nodes[conn[1]]
    x2, y2 = nodes[conn[2]]
    raw = (
        x1 - x0, y1 - y0, x2 - x0, y2 - y0, x2 - x1, y2 - y1,
    )
    if not all(math.isfinite(v) for v in raw):
        raise PilotError("triangle edge difference is not finite")
    scale = max(abs(v) for v in raw)
    if not math.isfinite(scale) or not scale >= _MIN_NORMAL:
        raise PilotError("triangle has no finite positive extent")
    ux, uy, vx, vy = (v / scale for v in raw[:4])
    det = ux * vy - uy * vx
    edge = max(
        ux * ux + uy * uy,
        vx * vx + vy * vy,
        (vx - ux) ** 2 + (vy - uy) ** 2,
    )
    if not math.isfinite(det) or not abs(det) > 1e-10 * edge:
        raise PilotError("degenerate triangle in coupled mesh")
    gx = (
        ((uy - vy) / det) / scale,
        (vy / det) / scale,
        (-uy / det) / scale,
    )
    gy = (
        ((vx - ux) / det) / scale,
        (-vx / det) / scale,
        (ux / det) / scale,
    )
    area = abs(det) * scale * scale * 0.5
    if not math.isfinite(area) or not area >= _MIN_NORMAL:
        raise PilotError("triangle area outside the normal f64 range")
    return gx, gy, area


def _coupled_element_thicknesses(model: CoupledTieModel, segments):
    triangle_count = len(model.triangles)
    areas = []
    owned = [0.0] * triangle_count
    keys = [tuple(sorted(tri)) for tri in model.triangles]
    if len(set(keys)) != len(keys):
        raise PilotError("duplicate triangle in coupled mesh")
    for tri in model.triangles:
        _, _, area = _coupled_triangle_geometry(model.nodes, tri)
        areas.append(area)
    for seg in segments:
        key = tuple(sorted(seg.nodes))
        matches = [i for i, tri_key in enumerate(keys) if tri_key == key]
        if len(matches) != 1:
            raise PilotError("segment owner triangle is not declared exactly once")
        owned[matches[0]] += seg.length
    total_area = math.fsum(areas)
    total_length = math.fsum(seg.length for seg in segments)
    if model.formulation == "local_net_volume":
        thicknesses = [
            model.thickness - model.rebar.As * owned[i] / areas[i]
            for i in range(triangle_count)
        ]
    else:
        t_net = model.thickness - model.rebar.As * total_length / total_area
        thicknesses = [t_net] * triangle_count
    if any((not math.isfinite(t) or not t > 0.0) for t in thicknesses):
        raise PilotError("net concrete thickness is not positive and finite")
    return areas, thicknesses


def _dense_solve(a, b, n):
    mat = [list(a[i * n:(i + 1) * n]) for i in range(n)]
    rhs = list(b)
    for row in range(n):
        scale = max(abs(v) for v in mat[row])
        if not math.isfinite(scale) or not scale > 0.0:
            raise PilotError("dense solve singular row")
        for col in range(n):
            mat[row][col] /= scale
        rhs[row] /= scale
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        best = abs(mat[pivot][col])
        if not math.isfinite(best) or not best > 1e-14:
            raise PilotError("dense solve singular pivot")
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        diagonal = mat[col][col]
        for row in range(col + 1, n):
            factor = mat[row][col] / diagonal
            mat[row][col] = 0.0
            if factor != 0.0:
                for k in range(col + 1, n):
                    mat[row][k] -= factor * mat[col][k]
                rhs[row] -= factor * rhs[col]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = (rhs[i] - math.fsum(mat[i][j] * x[j] for j in range(i + 1, n))) / mat[i][i]
        if not math.isfinite(value):
            raise PilotError("dense solve produced a non-finite value")
        x[i] = value
    return x


def format_coupled_model(model: CoupledTieModel, loads) -> str:
    if not isinstance(model, CoupledTieModel):
        raise ValueError("model must be a CoupledTieModel instance")
    if isinstance(loads, (str, bytes)):
        raise ValueError("loads must be a sequence of u_bar values")
    try:
        load_list = list(loads)
    except TypeError as exc:
        raise ValueError("loads must be a sequence of u_bar values") from exc
    if not load_list:
        raise ValueError("at least one load step is required")
    values = [_finite(x, "load") for x in load_list]
    node_list, tri_list, segments, _ = _mesh_segments_for(
        model.steel, model.nodes, model.triangles, model.rebar,
    )
    if isinstance(model.concrete, MazarsConcrete):
        concrete_line = "concrete_mazars " + " ".join(
            _format_number(x) for x in (
                model.concrete.Ec, model.concrete.nu,
                model.concrete.K0, model.concrete.AT, model.concrete.BT,
            )
        )
    else:
        concrete_line = "concrete_elastic " + " ".join(
            _format_number(x) for x in (model.concrete.Ec, model.concrete.nu)
        )
    lines = [
        "# reinforced coupled T3 tie model",
        concrete_line,
        "steel " + " ".join(_format_number(x) for x in
                            (model.steel.Es, model.steel.fy, model.steel.H)),
        "thickness " + _format_number(model.thickness),
        "net_volume " + model.formulation,
    ]
    if model.experimental_line_search:
        lines.append("solver experimental_line_search")
    lines.append(f"nodes {len(node_list)}")
    for i, (x, y) in enumerate(node_list):
        lines.append(f"node {i} {_format_number(x)} {_format_number(y)}")
    for e, conn in enumerate(tri_list):
        lines.append(f"element {e} {conn[0]} {conn[1]} {conn[2]}")
    lines.append("bar " + " ".join(_format_number(x) for x in (
        model.rebar.As, model.rebar.px, model.rebar.py,
        model.rebar.qx, model.rebar.qy,
    )))
    for seg in segments:
        tri = seg.triangle
        lines.append(
            "segment "
            + " ".join(str(v) for v in seg.nodes)
            + " "
            + " ".join(_format_number(x) for x in (
                tri.x1, tri.y1, tri.x2, tri.y2, tri.x3, tri.y3,
                seg.px, seg.py, seg.qx, seg.qy,
            ))
        )
    for node, axis in model.fixed:
        lines.append(f"fix {node} {'x' if axis == 0 else 'y'}")
    for node, axis in model.driven:
        lines.append(f"drive {node} {'x' if axis == 0 else 'y'}")
    for target in values:
        lines.append("load " + _format_number(target))
    return "\n".join(lines) + "\n"


def _parse_coupled_headers(headers, model: CoupledTieModel, segments):
    node_count = len(model.nodes)
    element_count = len(model.triangles)
    segment_count = len(segments)
    warning_headers = 1 if model.experimental_line_search else 0
    expected_headers = 8 + node_count + element_count + segment_count + warning_headers
    if len(headers) != expected_headers:
        raise PilotError(
            f"expected {expected_headers} coupled header lines, got {len(headers)}"
        )
    if not headers[0].startswith("# reinforced coupled T3 concrete + embedded rebar tie:"):
        raise PilotError("missing coupled tie identity header")
    tokens = headers[1].split()
    if isinstance(model.concrete, MazarsConcrete):
        if (len(tokens) != 13 or tokens[:4] != ["#", "concrete", "mazars", "Ec_Pa"]
                or tokens[5] != "nu" or tokens[7] != "K0"
                or tokens[9] != "AT" or tokens[11] != "BT"):
            raise PilotError("malformed coupled Mazars concrete header")
        _check_header_value(tokens[4], "concrete Ec_Pa", model.concrete.Ec)
        _check_header_value(tokens[6], "concrete nu", model.concrete.nu)
        _check_header_value(tokens[8], "concrete K0", model.concrete.K0)
        _check_header_value(tokens[10], "concrete AT", model.concrete.AT)
        _check_header_value(tokens[12], "concrete BT", model.concrete.BT)
    else:
        if (len(tokens) != 7 or tokens[:4] != ["#", "concrete", "elastic", "Ec_Pa"]
                or tokens[5] != "nu"):
            raise PilotError("malformed coupled concrete header")
        _check_header_value(tokens[4], "concrete Ec_Pa", model.concrete.Ec)
        _check_header_value(tokens[6], "concrete nu", model.concrete.nu)
    tokens = headers[2].split()
    if (len(tokens) != 8 or tokens[:3] != ["#", "steel", "Es_Pa"]
            or tokens[4] != "fy_Pa" or tokens[6] != "H_Pa"):
        raise PilotError("malformed coupled steel header")
    _check_header_value(tokens[3], "steel Es_Pa", model.steel.Es)
    _check_header_value(tokens[5], "steel fy_Pa", model.steel.fy)
    _check_header_value(tokens[7], "steel H_Pa", model.steel.H)
    tokens = headers[3].split()
    if (len(tokens) != 16 or tokens[:3] != ["#", "model", "thickness_m"]
            or tokens[4] != "formulation" or tokens[6] != "nodes"
            or tokens[8] != "elements" or tokens[10] != "segments"
            or tokens[12] != "bar_As_m2" or tokens[14] != "bar_length_m"):
        raise PilotError("malformed coupled model header")
    _check_header_value(tokens[3], "model thickness_m", model.thickness)
    if tokens[5] != model.formulation:
        raise PilotError("model formulation header does not match the input")
    for idx, want in ((7, node_count), (9, element_count), (11, segment_count)):
        if tokens[idx] != str(want):
            raise PilotError("coupled model header count mismatch")
    _check_header_value(tokens[13], "model bar_As_m2", model.rebar.As)
    _check_header_value(tokens[15], "model bar_length_m",
                        math.fsum(seg.length for seg in segments))
    pos = 4
    for i in range(node_count):
        tokens = headers[pos].split()
        pos += 1
        if len(tokens) != 5 or tokens[:2] != ["#", "node_coord"]:
            raise PilotError(f"malformed node_coord header {i}")
        if tokens[2] != str(i):
            raise PilotError(f"node_coord header {i} index mismatch")
        _check_header_value(tokens[3], f"node {i} x", model.nodes[i][0])
        _check_header_value(tokens[4], f"node {i} y", model.nodes[i][1])
    for i, conn in enumerate(model.triangles):
        tokens = headers[pos].split()
        pos += 1
        if len(tokens) != 6 or tokens[:2] != ["#", "element"]:
            raise PilotError(f"malformed element header {i}")
        if tokens[2] != str(i) or tuple(int(t) for t in tokens[3:]) != conn:
            raise PilotError(f"element header {i} mismatch")
    for s, seg in enumerate(segments):
        tokens = headers[pos].split()
        pos += 1
        if len(tokens) != 23 or tokens[:2] != ["#", "segment"]:
            raise PilotError(f"malformed segment header {s}")
        if int(tokens[2]) != seg.index:
            raise PilotError(f"segment header {s} index mismatch")
        if tuple(int(t) for t in tokens[3:6]) != seg.nodes:
            raise PilotError(f"segment header {s} node mismatch")
        tri = seg.triangle
        expected = (
            tri.x1, tri.y1, tri.x2, tri.y2, tri.x3, tri.y3,
            seg.px, seg.py, seg.qx, seg.qy, seg.length,
        )
        for k, want in enumerate(expected):
            _check_header_value(tokens[6 + k], f"segment {s} geometry", want)
        geometry = _bar_geometry(
            tri, Rebar(model.rebar.As, seg.px, seg.py, seg.qx, seg.qy),
        )
        _check_header_value(tokens[16], f"segment {s} length", geometry["length"])
        for k in range(6):
            _check_header_value(tokens[17 + k], f"segment {s} b{k}", geometry["b"][k])
    tokens = headers[pos].split()
    if tokens[:2] != ["#", "concrete_columns"] or tuple(tokens[2:]) != _COUPLED_CONCRETE_COLUMNS:
        raise PilotError("unexpected concrete column header")
    tokens = headers[pos + 1].split()
    if tokens[:2] != ["#", "steel_columns"] or tuple(tokens[2:]) != _COUPLED_STEEL_COLUMNS:
        raise PilotError("unexpected steel column header")
    tokens = headers[pos + 2].split()
    if tokens[:2] != ["#", "node_columns"] or tuple(tokens[2:]) != _COUPLED_NODE_COLUMNS:
        raise PilotError("unexpected node column header")
    tokens = headers[pos + 3].split()
    if tokens[:2] != ["#", "global_columns"] or tuple(tokens[2:]) != _COUPLED_GLOBAL_COLUMNS:
        raise PilotError("unexpected global column header")
    if model.experimental_line_search:
        if headers[pos + 4] != (
            "# solver experimental_line_search: explicit opt-in, "
            "may select another equilibrium branch"
        ):
            raise PilotError("missing experimental line-search provenance header")


def _parse_coupled_output(stdout: str, model: CoupledTieModel,
                          loads: tuple[float, ...], segments):
    node_list = model.nodes
    tri_list = model.triangles
    node_count = len(node_list)
    element_count = len(tri_list)
    segment_count = len(segments)
    dof = 2 * node_count
    fixed_set = {2 * n + a for n, a in model.fixed}
    driven_set = {2 * n + a for n, a in model.driven}
    free_idx = [i for i in range(dof) if i not in fixed_set and i not in driven_set]
    lines = stdout.splitlines()
    headers = [line for line in lines if line.startswith("#")]
    data = [line for line in lines if not line.startswith("#")]
    areas, thicknesses = _coupled_element_thicknesses(model, segments)
    _parse_coupled_headers(headers, model, segments)
    geometries = []
    for seg in segments:
        geometries.append(_bar_geometry(
            seg.triangle,
            Rebar(model.rebar.As, seg.px, seg.py, seg.qx, seg.qy),
        ))
    d11, d12, d33 = _coupled_plane_stress_constants(model.concrete)
    free_count = len(free_idx)
    pos = 0
    steel_states = [(0.0, 0.0, 0.0) for _ in segments]
    concrete_volume = math.fsum(areas[i] * thicknesses[i] for i in range(element_count))
    steel_volume = model.rebar.As * math.fsum(seg.length for seg in segments)
    is_mazars = isinstance(model.concrete, MazarsConcrete)
    concrete_states = [0.0] * element_count
    records = []
    for expected_step, target in enumerate(loads):
        concrete_raw = []
        concrete_diss_step_ref = 0.0
        concrete_diss_cum_ref = 0.0
        for e in range(element_count):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing concrete line {e}")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 18 or fields[0] != "concrete":
                raise PilotError(f"step {expected_step}: malformed concrete line")
            try:
                step_i = int(fields[1])
                elem_i = int(fields[2])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid concrete indices") from exc
            if step_i != expected_step or elem_i != e:
                raise PilotError(f"step {expected_step}: concrete index/step mismatch")
            vals = [_num(fields[3 + k], "concrete value") for k in range(15)]
            (area, thick, volume, exx, eyy, gxy, sxx, syy, sxy,
             damage, kappa, tangent, secant, edens, stored) = vals
            if not _close(area, areas[e], areas[e], 1e-9):
                raise PilotError(f"step {expected_step}: concrete element {e} area mismatch")
            if not _close(thick, thicknesses[e], thicknesses[e], 1e-9):
                raise PilotError(f"step {expected_step}: concrete element {e} thickness mismatch")
            if not _close(volume, areas[e] * thicknesses[e], volume, 1e-9):
                raise PilotError(f"step {expected_step}: concrete element {e} volume mismatch")
            prev_kappa = concrete_states[e] if is_mazars else 0.0
            if is_mazars:
                ref = _mazars_plane_trial(
                    model.concrete, prev_kappa, exx, eyy, gxy,
                )
                sxx_ref, syy_ref, sxy_ref = ref["stress"]
                edens_ref = ref["energy"]
                stored_ref = volume * edens_ref
                eps_scale = max(abs(exx), abs(eyy), abs(gxy), 1e-300)
                stress_scale = max(
                    abs(sxx_ref), abs(syy_ref), abs(sxy_ref),
                    model.concrete.Ec * eps_scale,
                )
                if (not _close(sxx, sxx_ref, stress_scale, 1e-8)
                        or not _close(syy, syy_ref, stress_scale, 1e-8)
                        or not _close(sxy, sxy_ref, stress_scale, 1e-8)):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars stress mismatch"
                    )
                if not _close(damage, ref["damage"], 1.0, 1e-8):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars damage mismatch"
                    )
                if kappa < prev_kappa - 1e-12 * max(prev_kappa, 1e-300):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} kappa decreased"
                    )
                if not _close(kappa, ref["kappa"], max(abs(ref["kappa"]), 1e-300), 1e-8):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars kappa mismatch"
                    )
                if not _close(tangent, ref["tangent_scalar"],
                              max(abs(ref["tangent_scalar"]), model.concrete.Ec), 1e-8):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars tangent mismatch"
                    )
                if not _close(secant, ref["secant_scalar"],
                              max(abs(ref["secant_scalar"]), model.concrete.Ec), 1e-8):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars secant mismatch"
                    )
                if not _close(edens, edens_ref,
                              max(abs(edens_ref), model.concrete.Ec * eps_scale * eps_scale),
                              1e-8) \
                        or not _close(stored, stored_ref, max(abs(stored_ref), abs(volume * edens_ref)), 1e-8):
                    raise PilotError(
                        f"step {expected_step}: concrete element {e} Mazars energy mismatch"
                    )
                concrete_states[e] = kappa
                concrete_diss_step_ref += volume * ref["diss_step"]
                concrete_diss_cum_ref += volume * ref["diss_cum"]
                reported_damage, reported_kappa = damage, kappa
                reported_tangent, reported_secant = tangent, secant
            else:
                if not (_close(damage, 0.0, 1.0, 1e-12) and _close(kappa, 0.0, 1.0, 1e-12)):
                    raise PilotError(f"step {expected_step}: elastic concrete has non-zero damage history")
                if not _close(tangent, model.concrete.Ec, model.concrete.Ec, 1e-12) \
                        or not _close(secant, model.concrete.Ec, model.concrete.Ec, 1e-12):
                    raise PilotError(f"step {expected_step}: elastic concrete tangent/secant mismatch")
                sxx_ref = d11 * exx + d12 * eyy
                syy_ref = d12 * exx + d11 * eyy
                sxy_ref = d33 * gxy
                if not _close(sxx, sxx_ref, max(abs(sxx_ref), model.concrete.Ec * abs(exx)), 1e-8) \
                        or not _close(syy, syy_ref, max(abs(syy_ref), model.concrete.Ec * abs(eyy)), 1e-8) \
                        or not _close(sxy, sxy_ref, max(abs(sxy_ref), model.concrete.Ec * abs(gxy)), 1e-8):
                    raise PilotError(f"step {expected_step}: concrete element {e} stress mismatch")
                edens_ref = 0.5 * (sxx_ref * exx + syy_ref * eyy + sxy_ref * gxy)
                stored_ref = volume * edens_ref
                if not _close(edens, edens_ref, abs(edens_ref), 1e-8) \
                        or not _close(stored, stored_ref, abs(stored_ref), 1e-8):
                    raise PilotError(f"step {expected_step}: concrete element {e} energy mismatch")
                reported_damage, reported_kappa = 0.0, 0.0
                reported_tangent, reported_secant = model.concrete.Ec, model.concrete.Ec
            concrete_raw.append((exx, eyy, gxy, sxx_ref, syy_ref, sxy_ref,
                                 volume, edens_ref, stored_ref, prev_kappa,
                                 reported_damage, reported_kappa,
                                 reported_tangent, reported_secant))
        steel_raw = []
        for s in range(segment_count):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing steel line {s}")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 17 or fields[0] != "steel":
                raise PilotError(f"step {expected_step}: malformed steel line")
            try:
                step_i = int(fields[1])
                seg_i = int(fields[2])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid steel indices") from exc
            if step_i != expected_step or seg_i != s:
                raise PilotError(f"step {expected_step}: steel index/step mismatch")
            length = _num(fields[3], "steel length")
            strain = _num(fields[4], "steel strain")
            s_stress = _num(fields[5], "steel stress")
            s_yield = _num(fields[6], "steel yield")
            s_eps_p = _num(fields[7], "steel plastic strain")
            s_alpha = _num(fields[8], "steel alpha")
            s_tangent = _num(fields[9], "steel tangent")
            s_diss = _num(fields[10], "steel dissipation")
            s_ddiss = _num(fields[11], "steel step dissipation")
            s_energy = _num(fields[12], "steel energy")
            regime = fields[13]
            axial = _num(fields[14], "steel axial force")
            seg_energy = _num(fields[15], "steel segment energy")
            seg_diss = _num(fields[16], "steel segment dissipation")
            if regime not in _STEEL_REGIMES:
                raise PilotError(f"step {expected_step}: invalid steel regime")
            if not _close(length, segments[s].length, segments[s].length, 1e-9):
                raise PilotError(f"step {expected_step}: steel segment {s} length mismatch")
            ref = _steel_ref_step(model.steel, steel_states[s], strain)
            if regime != ref["regime"]:
                raise PilotError(f"step {expected_step}: steel segment {s} regime mismatch")
            for got, key, scale in (
                (s_stress, "stress", abs(ref["stress"])),
                (s_yield, "yield", abs(ref["yield"])),
                (s_tangent, "tangent", abs(ref["tangent"])),
                (s_diss, "dissipation", abs(ref["dissipation"])),
                (s_energy, "energy", abs(ref["energy"])),
                (s_eps_p, "eps_p", max(abs(ref["eps_p"]), abs(strain))),
                (s_alpha, "alpha", max(abs(ref["alpha"]), abs(ref["eps_p"]), abs(strain))),
            ):
                if not _close(got, ref[key], scale, 1e-8):
                    raise PilotError(f"step {expected_step}: steel segment {s} {key} mismatch")
            if not _close(s_ddiss, ref["ddiss"], max(abs(ref["ddiss"]), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: steel segment {s} step dissipation mismatch")
            axial_ref = model.rebar.As * s_stress
            if not _close(axial, axial_ref, max(abs(axial_ref), 1e-300)):
                raise PilotError(f"step {expected_step}: steel segment {s} axial force mismatch")
            seg_energy_ref = model.rebar.As * length * ref["energy"]
            seg_diss_ref = model.rebar.As * length * ref["ddiss"]
            if not _close(seg_energy, seg_energy_ref, max(abs(seg_energy_ref), 1e-300), 1e-8) \
                    or not _close(seg_diss, seg_diss_ref, max(abs(seg_diss_ref), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: steel segment {s} total energy mismatch")
            steel_states[s] = ref["state"]
            steel_raw.append((length, strain, s_stress, s_yield, s_eps_p,
                              s_alpha, s_tangent, s_diss, s_ddiss, s_energy,
                              regime, axial, seg_energy, seg_diss, ref))
        node_raw = []
        for n in range(node_count):
            if pos >= len(data):
                raise PilotError(f"step {expected_step}: missing node line {n}")
            fields = data[pos].split()
            pos += 1
            if len(fields) != 11 or fields[0] != "node":
                raise PilotError(f"step {expected_step}: malformed node line")
            try:
                step_i = int(fields[1])
                node_i = int(fields[2])
            except ValueError as exc:
                raise PilotError(f"step {expected_step}: invalid node indices") from exc
            if step_i != expected_step or node_i != n:
                raise PilotError(f"step {expected_step}: node index/step mismatch")
            vals = [_num(fields[3 + k], "node value") for k in range(8)]
            ux, uy, fxc, fyc, fxs, fys, fxt, fyt = vals
            if not _close(fxt, fxc + fxs, max(abs(fxt), abs(fxc), abs(fxs), 1e-300), 1e-8) \
                    or not _close(fyt, fyc + fys, max(abs(fyt), abs(fyc), abs(fys), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: node {n} total force is not the sum of parts")
            node_raw.append((ux, uy, fxc, fyc, fxs, fys, fxt, fyt))
        if pos >= len(data):
            raise PilotError(f"step {expected_step}: missing global line")
        fields = data[pos].split()
        pos += 1
        if len(fields) != 25 or fields[0] != "global":
            raise PilotError(f"step {expected_step}: malformed global line")
        try:
            g_step = int(fields[1])
            free_dofs = int(fields[3])
            iterations = int(fields[4])
            predictor = int(fields[5])
        except ValueError as exc:
            raise PilotError(f"step {expected_step}: invalid global integers") from exc
        if g_step != expected_step or free_dofs != free_count:
            raise PilotError(f"step {expected_step}: global step/free_dof count mismatch")
        if iterations < 0 or predictor not in (0, 1):
            raise PilotError(f"step {expected_step}: invalid iteration/predictor fields")
        u_bar = _num(fields[2], "u_bar")
        res_max = _num(fields[6], "residual_max")
        res_x = _num(fields[7], "residual_x")
        res_y = _num(fields[8], "residual_y")
        tan_cond = _num(fields[9], "tangent_condensed")
        e_c = _num(fields[10], "energy_concrete")
        e_s = _num(fields[11], "energy_steel")
        e_tot = _num(fields[12], "energy_total")
        dc_step = _num(fields[13], "diss_concrete_step")
        dc_cum = _num(fields[14], "diss_concrete_cum")
        ds_step = _num(fields[15], "diss_steel_step")
        ds_cum = _num(fields[16], "diss_steel_cum")
        dt_step = _num(fields[17], "diss_total_step")
        dt_cum = _num(fields[18], "diss_total_cum")
        rf_x = _num(fields[19], "reaction_fixed_x")
        rd_x = _num(fields[20], "reaction_driven_x")
        rf_y = _num(fields[21], "reaction_fixed_y")
        rd_y = _num(fields[22], "reaction_driven_y")
        vc = _num(fields[23], "volume_concrete")
        vs = _num(fields[24], "volume_steel")
        if not math.isclose(u_bar, target, rel_tol=1e-14, abs_tol=1e-15):
            raise PilotError(f"step {expected_step}: global u_bar does not match input load")
        u = [0.0] * dof
        fc_rep = [0.0] * dof
        fs_rep = [0.0] * dof
        for n, (ux, uy, fxc, fyc, fxs, fys, fxt, fyt) in enumerate(node_raw):
            u[2 * n] = ux
            u[2 * n + 1] = uy
            fc_rep[2 * n] = fxc
            fc_rep[2 * n + 1] = fyc
            fs_rep[2 * n] = fxs
            fs_rep[2 * n + 1] = fys
        fc_ref = [0.0] * dof
        fs_ref = [0.0] * dof
        tangent_global = [0.0] * (dof * dof)
        energy_c_ref = 0.0
        for e, conn in enumerate(tri_list):
            gx, gy, area = _coupled_triangle_geometry(node_list, conn)
            n0, n1, n2 = conn
            exx = gx[0] * u[2 * n0] + gx[1] * u[2 * n1] + gx[2] * u[2 * n2]
            eyy = gy[0] * u[2 * n0 + 1] + gy[1] * u[2 * n1 + 1] + gy[2] * u[2 * n2 + 1]
            gxy = (gy[0] * u[2 * n0] + gx[0] * u[2 * n0 + 1]
                   + gy[1] * u[2 * n1] + gx[1] * u[2 * n1 + 1]
                   + gy[2] * u[2 * n2] + gx[2] * u[2 * n2 + 1])
            (exx_o, eyy_o, gxy_o, sxx_o, syy_o, sxy_o, vol_o, ed_o, st_o,
             prev_kappa, _rep_damage, _rep_kappa, _rep_tangent,
             _rep_secant) = concrete_raw[e]
            exx_scale = abs(gx[0] * u[2 * n0]) + abs(gx[1] * u[2 * n1]) + abs(gx[2] * u[2 * n2])
            eyy_scale = (abs(gy[0] * u[2 * n0 + 1]) + abs(gy[1] * u[2 * n1 + 1])
                         + abs(gy[2] * u[2 * n2 + 1]))
            gxy_scale = (
                abs(gy[0] * u[2 * n0]) + abs(gx[0] * u[2 * n0 + 1])
                + abs(gy[1] * u[2 * n1]) + abs(gx[1] * u[2 * n1 + 1])
                + abs(gy[2] * u[2 * n2]) + abs(gx[2] * u[2 * n2 + 1])
            )
            for got, want, scale in (
                (exx_o, exx, max(abs(exx), exx_scale, 1e-300)),
                (eyy_o, eyy, max(abs(eyy), eyy_scale, 1e-300)),
                (gxy_o, gxy, max(abs(gxy), gxy_scale, 1e-300)),
            ):
                if not _close(got, want, scale, 1e-8):
                    raise PilotError(f"step {expected_step}: concrete element {e} strain mismatch")
            vol = areas[e] * thicknesses[e]
            if is_mazars:
                response = _mazars_plane_trial(
                    model.concrete, prev_kappa, exx, eyy, gxy,
                )
                sxx, syy, sxy = response["stress"]
                cmat = response["tangent"]
                edens = response["energy"]
            else:
                response = _elastic_plane_response(model.concrete, exx, eyy, gxy)
                sxx, syy, sxy = response["stress"]
                cmat = response["tangent"]
                edens = response["energy"]
            energy_c_ref += vol * edens
            for i in range(3):
                ni = conn[i]
                fxi = vol * (gx[i] * sxx + gy[i] * sxy)
                fyi = vol * (gy[i] * syy + gx[i] * sxy)
                fc_ref[2 * ni] += fxi
                fc_ref[2 * ni + 1] += fyi
                for j in range(3):
                    nj = conn[j]
                    gxi, gyi = gx[i], gy[i]
                    gxj, gyj = gx[j], gy[j]
                    kxx = vol * (
                        gxi * gxj * cmat[0] + gxi * gyj * cmat[2]
                        + gyi * gxj * cmat[6] + gyi * gyj * cmat[8]
                    )
                    kxy = vol * (
                        gxi * gyj * cmat[1] + gxi * gxj * cmat[2]
                        + gyi * gyj * cmat[7] + gyi * gxj * cmat[8]
                    )
                    kyx = vol * (
                        gyi * gxj * cmat[3] + gyi * gyj * cmat[5]
                        + gxi * gxj * cmat[6] + gxi * gyj * cmat[8]
                    )
                    kyy = vol * (
                        gyi * gyj * cmat[4] + gyi * gxj * cmat[5]
                        + gxi * gyj * cmat[7] + gxi * gxj * cmat[8]
                    )
                    tangent_global[(2 * ni) * dof + 2 * nj] += kxx
                    tangent_global[(2 * ni) * dof + 2 * nj + 1] += kxy
                    tangent_global[(2 * ni + 1) * dof + 2 * nj] += kyx
                    tangent_global[(2 * ni + 1) * dof + 2 * nj + 1] += kyy
        energy_s_ref = 0.0
        diss_s_step_ref = 0.0
        diss_s_cum_ref = 0.0
        for s, seg in enumerate(segments):
            geom = geometries[s]
            b = geom["b"]
            local = []
            for node in seg.nodes:
                local.extend((u[2 * node], u[2 * node + 1]))
            strain = math.fsum(b[i] * local[i] for i in range(6))
            (length, strain_o, s_stress, s_yield, s_eps_p, s_alpha,
             s_tangent, s_diss, s_ddiss, s_energy, regime, axial,
             seg_energy, seg_diss, ref) = steel_raw[s]
            if not _close(strain_o, strain, max(abs(strain), sum(abs(b[i] * local[i]) for i in range(6)), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: steel segment {s} strain does not match bonded field")
            f_local = [axial * length * b[i] for i in range(6)]
            stiffness = model.rebar.As * s_tangent * length
            for i in range(6):
                ni = seg.nodes[i // 2]
                row = 2 * ni + i % 2
                fs_ref[row] += f_local[i]
                for j in range(6):
                    nj = seg.nodes[j // 2]
                    col = 2 * nj + j % 2
                    tangent_global[row * dof + col] += stiffness * b[i] * b[j]
            energy_s_ref += seg_energy
            diss_s_step_ref += seg_diss
            diss_s_cum_ref += model.rebar.As * length * s_diss
        scale_c = max([abs(v) for v in fc_ref] + [1.0])
        scale_s = max([abs(v) for v in fs_ref] + [1.0])
        for i in range(dof):
            if abs(fc_rep[i] - fc_ref[i]) > 1e-8 * max(scale_c, abs(fc_ref[i])):
                raise PilotError(f"step {expected_step}: concrete nodal force mismatch at dof {i}")
            if abs(fs_rep[i] - fs_ref[i]) > 1e-8 * max(scale_s, abs(fs_ref[i])):
                raise PilotError(f"step {expected_step}: steel nodal force mismatch at dof {i}")
        force_total = [fc_ref[i] + fs_ref[i] for i in range(dof)]
        res_x_ref = max([abs(force_total[i]) for i in free_idx if i % 2 == 0] + [0.0])
        res_y_ref = max([abs(force_total[i]) for i in free_idx if i % 2 == 1] + [0.0])
        res_max_ref = max(res_x_ref, res_y_ref)
        res_scale = max(res_max_ref, 1.0)
        if not _close(res_max, res_max_ref, res_scale, 1e-7) \
                or not _close(res_x, res_x_ref, res_scale, 1e-7) \
                or not _close(res_y, res_y_ref, res_scale, 1e-7):
            raise PilotError(f"step {expected_step}: reported real residual mismatch")
        rf_x_ref = sum(force_total[i] for i in fixed_set if i % 2 == 0)
        rd_x_ref = sum(force_total[i] for i in driven_set if i % 2 == 0)
        rf_y_ref = sum(force_total[i] for i in fixed_set if i % 2 == 1)
        rd_y_ref = sum(force_total[i] for i in driven_set if i % 2 == 1)
        for got, want, label in (
            (rf_x, rf_x_ref, "fixed x reaction"),
            (rd_x, rd_x_ref, "driven x reaction"),
            (rf_y, rf_y_ref, "fixed y reaction"),
            (rd_y, rd_y_ref, "driven y reaction"),
        ):
            if not _close(got, want, max(abs(want), 1.0), 1e-8):
                raise PilotError(f"step {expected_step}: {label} mismatch")
        nfree = len(free_idx)
        a_free = [0.0] * (nfree * nfree)
        rhs = [0.0] * nfree
        lhs = [0.0] * nfree
        for i, row in enumerate(free_idx):
            for j, col in enumerate(free_idx):
                a_free[i * nfree + j] = tangent_global[row * dof + col]
            rhs[i] = math.fsum(
                tangent_global[row * dof + col]
                for col in range(dof) if col in driven_set
            )
            lhs[i] = math.fsum(
                tangent_global[r * dof + row]
                for r in range(dof) if r in driven_set
            )
        x = _dense_solve(a_free, rhs, nfree)
        direct = math.fsum(
            tangent_global[i * dof + j]
            for i in driven_set for j in driven_set
        )
        coupling = math.fsum(lhs[k] * x[k] for k in range(nfree))
        tan_ref = direct - coupling
        if not _close(tan_cond, tan_ref, max(abs(tan_ref), 1e-300), 1e-8):
            raise PilotError(f"step {expected_step}: condensed tangent mismatch")
        if not _close(e_c, energy_c_ref, max(abs(energy_c_ref), 1e-300), 1e-8) \
                or not _close(e_s, energy_s_ref, max(abs(energy_s_ref), 1e-300), 1e-8):
            raise PilotError(f"step {expected_step}: component energy mismatch")
        if not _close(e_tot, energy_c_ref + energy_s_ref,
                      max(abs(energy_c_ref + energy_s_ref), 1e-300), 1e-8):
            raise PilotError(f"step {expected_step}: total energy mismatch")
        if is_mazars:
            step_abs = 1e-12 * max(
                abs(concrete_diss_cum_ref), abs(dc_cum), 1e-300,
            )
            if abs(dc_step - concrete_diss_step_ref) > \
                    1e-8 * max(abs(dc_step), abs(concrete_diss_step_ref), 1e-300) \
                    + step_abs:
                raise PilotError(f"step {expected_step}: concrete dissipation mismatch")
            if not _close(dc_cum, concrete_diss_cum_ref,
                          max(abs(concrete_diss_cum_ref), 1e-300), 1e-8):
                raise PilotError(f"step {expected_step}: concrete dissipation mismatch")
        elif not (_close(dc_step, 0.0, 1.0, 1e-12) and _close(dc_cum, 0.0, 1.0, 1e-12)):
            raise PilotError(f"step {expected_step}: elastic concrete dissipation is non-zero")
        if not _close(ds_step, diss_s_step_ref, max(abs(diss_s_step_ref), 1e-300), 1e-8) \
                or not _close(ds_cum, diss_s_cum_ref, max(abs(diss_s_cum_ref), 1e-300), 1e-8):
            raise PilotError(f"step {expected_step}: steel dissipation mismatch")
        total_step_abs = 1e-12 * max(abs(dt_cum), abs(dc_cum) + abs(ds_cum), 1e-300)
        if abs(dt_step - (dc_step + ds_step)) > \
                1e-8 * max(abs(dt_step), abs(dc_step) + abs(ds_step), 1e-300) \
                + total_step_abs \
                or not _close(dt_cum, dc_cum + ds_cum,
                              max(abs(dc_cum) + abs(ds_cum), 1e-300), 1e-8):
            raise PilotError(f"step {expected_step}: total dissipation is not concrete plus steel")
        if not _close(vc, concrete_volume, concrete_volume, 1e-9) \
                or not _close(vs, steel_volume, steel_volume, 1e-9):
            raise PilotError(f"step {expected_step}: volume mismatch")
        concrete_records = []
        for e in range(element_count):
            (exx, eyy, gxy, sxx, syy, sxy, vol, edens, stored,
             _prev_kappa, rep_damage, rep_kappa, rep_tangent,
             rep_secant) = concrete_raw[e]
            concrete_records.append(CoupledConcreteElementStep(
                step=expected_step, element=e, area=areas[e],
                thickness=thicknesses[e], volume=vol, exx=exx, eyy=eyy,
                gxy=gxy, sxx=sxx, syy=syy, sxy=sxy, damage=rep_damage,
                kappa=rep_kappa, tangent=rep_tangent, secant=rep_secant,
                energy_density=edens, stored_energy=stored,
            ))
        steel_records = []
        for s in range(segment_count):
            (length, strain, s_stress, s_yield, s_eps_p, s_alpha, s_tangent,
             s_diss, s_ddiss, s_energy, regime, axial, seg_energy, seg_diss, ref) = steel_raw[s]
            steel_records.append(CoupledSteelSegmentStep(
                step=expected_step, segment=s, length=length, strain=strain,
                steel_stress=s_stress, steel_yield=s_yield,
                steel_plastic_strain=s_eps_p, steel_alpha=s_alpha,
                steel_tangent=s_tangent, steel_dissipation=s_diss,
                steel_dissipation_step=s_ddiss, steel_energy=s_energy,
                steel_regime=regime, axial_force=axial,
                segment_energy=seg_energy,
                segment_dissipation_step=seg_diss,
            ))
        node_records = []
        for n, (ux, uy, fxc, fyc, fxs, fys, fxt, fyt) in enumerate(node_raw):
            node_records.append(CoupledNodeStep(
                step=expected_step, node=n, ux=ux, uy=uy,
                fx_concrete=fxc, fy_concrete=fyc, fx_steel=fxs, fy_steel=fys,
                fx_total=fxt, fy_total=fyt,
            ))
        records.append(CoupledStepRecord(
            step=expected_step, u_bar=u_bar, free_dofs=free_dofs,
            newton_iterations=iterations, predictor_used=bool(predictor),
            residual_max=res_max_ref, residual_x=res_x_ref, residual_y=res_y_ref,
            tangent_condensed=tan_cond, energy_concrete=energy_c_ref,
            energy_steel=energy_s_ref, energy_total=energy_c_ref + energy_s_ref,
            diss_concrete_step=dc_step, diss_concrete_cum=dc_cum,
            diss_steel_step=diss_s_step_ref, diss_steel_cum=diss_s_cum_ref,
            diss_total_step=dt_step, diss_total_cum=dt_cum,
            reaction_fixed_x=rf_x_ref, reaction_driven_x=rd_x_ref,
            reaction_fixed_y=rf_y_ref, reaction_driven_y=rd_y_ref,
            volume_concrete=concrete_volume, volume_steel=steel_volume,
            concrete_elements=tuple(concrete_records),
            steel_segments=tuple(steel_records), nodes=tuple(node_records),
        ))
    if pos != len(data):
        raise PilotError("unexpected extra coupled data lines after the last step")
    return tuple(records)


def solve_coupled_tie(
    model: CoupledTieModel, loads,
    *, binary: str | Path | None = None, timeout: float = 30.0,
) -> CoupledResult:
    """Run a coupled T3 concrete + embedded rebar tie model through Blood."""
    if not isinstance(model, CoupledTieModel):
        raise ValueError("model must be a CoupledTieModel instance")
    if isinstance(loads, (str, bytes)):
        raise ValueError("loads must be a sequence of u_bar values")
    try:
        load_tuple = tuple(_finite(x, "load") for x in loads)
    except TypeError as exc:
        raise ValueError("loads must be a sequence of u_bar values") from exc
    if not load_tuple:
        raise ValueError("at least one load step is required")
    text = format_coupled_model(model, load_tuple)
    node_list, tri_list, segments, total = _mesh_segments_for(
        model.steel, model.nodes, model.triangles, model.rebar,
    )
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
    records = _parse_coupled_output(proc.stdout, model, load_tuple, segments)
    return CoupledResult(
        model=model, loads=load_tuple, segments=segments, length=total,
        steps=records,
    )
