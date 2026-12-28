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
    "Triangle", "Rebar", "BarStepRecord", "BarResult",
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
