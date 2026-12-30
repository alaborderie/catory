"""Reinforced-concrete Python interface (`catory.reinforced`).

Exposes the four paths of the Catory Blood `reinforced` solver:

- :func:`solve`: 1D uniaxial reinforced-concrete tie (Mazars tension-damage
  concrete + elastoplastic steel with linear isotropic hardening, perfect bond).
- :func:`solve_bar`: single-triangle 2D T3 embedded steel rebar element.
- :func:`solve_bar_mesh`: straight embedded steel rebar partitioned across a
  conforming 2D T3 mesh (sparse COO force and tangent assembly).
- :func:`solve_coupled_tie`: coupled 2D plane-stress T3 concrete membrane
  (elastic or local Mazars tension damage) + straight embedded steel rebar tie.

All constitutive laws, text formatting, geometry partitioning and output
cross-checks come directly from the packaged pilot module
(``catory._reinforced_pilot``, kept byte-for-byte identical to
``reinforced/pilot.py``).  All finite element and material-point computation
happens in the Blood ``reinforced`` binary.  Binary discovery uses
:func:`catory.engine.find_binary` (explicit ``binary=``, ``$CATORY_REINFORCED``,
``$CATORY_HOME/reinforced/build/reinforced``, or source tree; never ``PATH``
or the current working directory).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

from . import _reinforced_pilot as _pilot
from . import engine
from .errors import (
    BinaryNotFoundError,
    CatoryError,
    InputRejected as _CatoryInputRejected,
    OutputError as _CatoryOutputError,
    SolveFailed as _CatorySolveFailed,
    SolverError as _CatorySolverError,
)

MAZARS_LOADING_REL = _pilot.MAZARS_LOADING_REL

Concrete = _pilot.Concrete
Steel = _pilot.Steel
Section = _pilot.Section
StepRecord = _pilot.StepRecord
Result = _pilot.Result
Triangle = _pilot.Triangle
Rebar = _pilot.Rebar
BarStepRecord = _pilot.BarStepRecord
BarResult = _pilot.BarResult
MeshBarSegment = _pilot.MeshBarSegment
MeshBarSegmentStep = _pilot.MeshBarSegmentStep
MeshBarStepRecord = _pilot.MeshBarStepRecord
MeshBarResult = _pilot.MeshBarResult
ElasticConcrete = _pilot.ElasticConcrete
MazarsConcrete = _pilot.MazarsConcrete
CoupledTieModel = _pilot.CoupledTieModel
CoupledConcreteElementStep = _pilot.CoupledConcreteElementStep
CoupledSteelSegmentStep = _pilot.CoupledSteelSegmentStep
CoupledNodeStep = _pilot.CoupledNodeStep
CoupledStepRecord = _pilot.CoupledStepRecord
CoupledResult = _pilot.CoupledResult

partition_bar = _pilot.partition_bar
format_model = _pilot.format_model
format_bar_model = _pilot.format_bar_model
format_mesh_bar_model = _pilot.format_mesh_bar_model

def format_coupled_model(model, loads, *, sparse_elastic_direct=False):
    """Only add a solver directive for an explicit elastic sparse request."""
    if not isinstance(sparse_elastic_direct, bool):
        raise ValueError("sparse_elastic_direct must be a boolean")
    if not sparse_elastic_direct:
        return _pilot.format_coupled_model(model, loads)
    return _sparse_request(model, loads)[0]


def _sparse_request(model, loads):
    if (not isinstance(model, CoupledTieModel) or model.experimental_line_search
            or not isinstance(model.concrete, ElasticConcrete)):
        raise ValueError("elastic concrete without line search required")
    if isinstance(loads, (str, bytes)):
        raise ValueError("load sequence required")
    try:
        values = tuple(_pilot._finite(x, "load") for x in loads)
    except TypeError as exc:
        raise ValueError("load sequence required") from exc
    if not any(values):
        raise ValueError("sparse tangent verification needs a nonzero load")
    dense = _pilot.format_coupled_model(model, values)
    prefix, marker, rest = dense.partition("\nnodes ")
    if not marker or "\nsolver " in dense:
        raise ValueError("incompatible coupled model format")
    _, _, segments, total = _pilot._mesh_segments_for(
        model.steel, model.nodes, model.triangles, model.rebar)
    try:
        areas, thickness = _pilot._coupled_element_thicknesses(model, segments)
        if any(not 0. < a*t < math.inf for a,t in zip(areas, thickness)):
            raise ValueError("net concrete volume is not positive and finite")
    except (_pilot.PilotError, ArithmeticError) as exc:
        raise ValueError(str(exc)) from exc
    text = prefix + "\nsolver sparse_elastic_direct" + marker + rest
    return text, segments, total, (areas, thickness)


__all__ = [
    "MAZARS_LOADING_REL",
    "Concrete", "Steel", "Section", "StepRecord", "Result",
    "Triangle", "Rebar", "BarStepRecord", "BarResult",
    "MeshBarSegment", "MeshBarSegmentStep", "MeshBarStepRecord",
    "MeshBarResult", "partition_bar", "format_mesh_bar_model",
    "solve_bar_mesh",
    "ElasticConcrete", "MazarsConcrete", "CoupledTieModel",
    "CoupledConcreteElementStep", "CoupledSteelSegmentStep",
    "CoupledNodeStep", "CoupledStepRecord", "CoupledResult",
    "format_coupled_model", "solve_coupled_tie",
    "BinaryNotFoundError", "OutputError",
    "InputRejected", "SolveFailed", "PilotError",
    "find_binary",
    "format_model", "solve", "format_bar_model", "solve_bar",
]


class PilotError(_pilot.PilotError, CatoryError):
    """Base error for ``catory.reinforced`` (also a ``CatoryError``)."""


class InputRejected(_pilot.InputRejected, PilotError, _CatoryInputRejected):
    """The Blood ``reinforced`` executable rejected the model (exit status 2)."""

    def __init__(self, message, returncode=2, stderr="", input_line=None):
        _CatoryInputRejected.__init__(
            self, message, returncode=returncode, stderr=stderr,
            input_line=input_line,
        )


class SolveFailed(_pilot.SolveFailed, PilotError, _CatorySolveFailed):
    """The Blood ``reinforced`` executable failed or timed out."""

    def __init__(self, message, returncode=1, stderr="", input_line=None):
        _CatorySolveFailed.__init__(
            self, message, returncode=returncode, stderr=stderr,
            input_line=input_line,
        )


class OutputError(PilotError, _CatoryOutputError):
    """The Blood ``reinforced`` executable exited 0 with truncated or invalid output."""


def find_binary(binary: str | Path | None = None) -> Path:
    """Locate the Blood ``reinforced`` executable via ``catory.engine.find_binary``.

    Search order: explicit ``binary`` argument, ``$CATORY_REINFORCED``,
    ``$CATORY_HOME/reinforced/build/reinforced``, then the repository source
    tree when imported from a checkout.  ``PATH`` and the current working
    directory are never searched.
    """
    return engine.find_binary("reinforced", binary)


def _validate_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError("timeout must be positive and finite")
    try:
        value = float(timeout)
    except OverflowError as exc:
        raise ValueError("timeout must be positive and finite") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("timeout must be positive and finite")
    return value


def _run_reinforced(
    text: str,
    *,
    binary: str | Path | None = None,
    workdir: str | Path | None = None,
    timeout: float = 30.0,
) -> str:
    timeout_s = _validate_timeout(timeout)
    executable = find_binary(binary)
    try:
        stdout, stderr = engine.run_captured(
            "reinforced", text, binary=executable, workdir=workdir,
            timeout=timeout_s,
        )
    except _CatoryInputRejected as exc:
        raise InputRejected(
            exc.stderr or str(exc) or "input rejected",
            returncode=exc.returncode,
            stderr=exc.stderr,
            input_line=exc.input_line,
        ) from None
    except _CatorySolveFailed as exc:
        raise SolveFailed(
            f"exit status {exc.returncode}: {exc.stderr}"
            if exc.returncode is not None else str(exc),
            returncode=exc.returncode,
            stderr=exc.stderr,
            input_line=exc.input_line,
        ) from None
    except _CatorySolverError as exc:
        if exc.returncode is None:
            raise SolveFailed(
                "reinforced executable timed out",
                returncode=None,
                stderr=exc.stderr,
            ) from None
        raise SolveFailed(
            f"exit status {exc.returncode}: {exc.stderr}",
            returncode=exc.returncode,
            stderr=exc.stderr,
            input_line=exc.input_line,
        ) from None
    if stderr:
        raise OutputError(f"unexpected stderr on success: {stderr!r}")
    if not stdout or not stdout.endswith("\n"):
        raise OutputError(
            "missing or truncated output of the reinforced solver"
        )
    return stdout


def _check_concrete_cycle(
    concrete: Concrete,
    records: Sequence[StepRecord],
) -> None:
    kappa = 0.0
    ec, k0, at, bt = concrete.Ec, concrete.K0, concrete.AT, concrete.BT
    for row in records:
        loading = row.strain > kappa
        kappa = max(kappa, row.strain)
        keep = _pilot._mazars_keep(kappa, k0, at, bt)
        # Blood evaluates exp(-x) as exp(-x/2) squared. Allow ulps at
        # cancellation, including when damage rounds all the way to zero.
        damage_ref = 1.0 - keep
        if abs(row.concrete_damage - damage_ref) > 1e-8 * damage_ref + 8 * math.ulp(1.0):
            raise OutputError(f"step {row.step}: concrete damage history mismatch")
        if kappa <= k0 and row.concrete_damage != 0.0:
            raise OutputError(f"step {row.step}: damage below threshold")
        regime = (
            ("damage" if row.concrete_damage > 0.0 else "elastic")
            if loading else "secant"
        )
        if row.concrete_regime != regime:
            raise OutputError(f"step {row.step}: concrete regime mismatch")
        secant = keep * ec
        correction = 0.0
        if regime == "damage":
            if kappa * kappa == 0.0:
                raise OutputError(f"step {row.step}: concrete tangent out of range")
            correction = ec * row.strain * _pilot._mazars_d_prime(kappa, k0, at, bt)
        tangent = secant - correction
        if (not math.isfinite(tangent)
                or not _pilot._close(
                    row.concrete_tangent, tangent,
                    max(abs(secant), abs(correction)),
                )):
            raise OutputError(f"step {row.step}: concrete tangent mismatch")


def _check_tie_output(
    stdout: str,
    concrete: Concrete,
    steel: Steel,
    section: Section,
    records: tuple[StepRecord, ...],
) -> None:
    lines = stdout.splitlines()
    if len(lines) < 5:
        raise OutputError("missing reinforced tie header lines")
    if lines[0] != (
        "# reinforced uniaxial tie: perfect bond, common imposed strain, "
        "additive forces"
    ):
        raise OutputError("unexpected tie identity")
    expected = (
        ("concrete", ("Ec_Pa", "K0", "AT", "BT"),
         (concrete.Ec, concrete.K0, concrete.AT, concrete.BT)),
        ("steel", ("Es_Pa", "fy_Pa", "H_Pa"),
         (steel.Es, steel.fy, steel.H)),
        ("section", ("Ac_m2", "As_m2"), (section.Ac, section.As)),
    )
    for line, (label, keys, values) in zip(lines[1:4], expected):
        fields = line.split()
        if (fields[:2] != ["#", label]
                or len(fields) != 2 + 2 * len(keys)
                or tuple(fields[2::2]) != keys):
            raise OutputError(f"invalid {label} header")
        for key, value, token in zip(keys, values, fields[3::2]):
            _pilot._check_header_value(token, key, value)
    if lines[4].split()[:2] != ["#", "columns"]:
        raise OutputError("misplaced column header")
    _check_concrete_cycle(concrete, records)
    steel_state = (0.0, 0.0, 0.0)
    for row in records:
        if row.concrete_energy < 0.0 or row.steel_energy < 0.0:
            raise OutputError(f"step {row.step}: negative stored energy")
        ref = _pilot._steel_ref_step(steel, steel_state, row.strain)
        steel_state = ref["state"]
        if row.steel_regime != ref["regime"]:
            raise OutputError(f"step {row.step}: steel regime mismatch")
        for key, got in (
            ("stress", row.steel_stress),
            ("yield", row.steel_yield),
            ("eps_p", row.steel_plastic_strain),
            ("alpha", row.steel_alpha),
            ("tangent", row.steel_tangent),
            ("energy", row.steel_energy),
            ("dissipation", row.steel_dissipation),
        ):
            scale = abs(row.strain) if key in ("eps_p", "alpha") else 0.0
            if not math.isfinite(ref[key]) or not _pilot._close(got, ref[key], scale):
                raise OutputError(f"step {row.step}: steel {key} mismatch")


def solve(
    concrete: Concrete,
    steel: Steel,
    section: Section,
    strains: Iterable[float],
    *,
    binary: str | Path | None = None,
    workdir: str | Path | None = None,
    timeout: float = 30.0,
) -> Result:
    """Run one 1D uniaxial reinforced-concrete tie strain history through Blood."""
    strain_tuple = tuple(_pilot._finite(x, "strain") for x in strains)
    text = format_model(concrete, steel, section, strain_tuple)
    stdout = _run_reinforced(
        text, binary=binary, workdir=workdir, timeout=timeout,
    )
    try:
        records = _pilot._parse_output(
            stdout, concrete, steel, section, strain_tuple,
        )
    except _pilot.PilotError as exc:
        raise OutputError(str(exc)) from exc
    try:
        _check_tie_output(stdout, concrete, steel, section, records)
    except _pilot.PilotError as exc:
        raise OutputError(str(exc)) from exc
    return Result(
        concrete=concrete, steel=steel, section=section, steps=records,
    )


def solve_bar(
    steel: Steel,
    triangle: Triangle,
    rebar: Rebar,
    displacements: Sequence[Sequence[float]],
    *,
    binary: str | Path | None = None,
    workdir: str | Path | None = None,
    timeout: float = 30.0,
) -> BarResult:
    """Run one displacement history through the 2D T3 embedded steel rebar element."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(triangle, Triangle):
        raise ValueError("triangle must be a Triangle instance")
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    displacement_tuple = _pilot._bar_displacements(displacements)
    text = format_bar_model(steel, triangle, rebar, displacement_tuple)
    stdout = _run_reinforced(
        text, binary=binary, workdir=workdir, timeout=timeout,
    )
    try:
        records = _pilot._parse_bar_output(
            stdout, steel, triangle, rebar, displacement_tuple,
        )
    except _pilot.PilotError as exc:
        raise OutputError(str(exc)) from exc
    return BarResult(
        steel=steel, triangle=triangle, rebar=rebar, steps=records,
    )


def solve_bar_mesh(
    steel: Steel,
    nodes,
    triangles,
    rebar: Rebar,
    displacements,
    *,
    binary: str | Path | None = None,
    workdir: str | Path | None = None,
    timeout: float = 30.0,
) -> MeshBarResult:
    """Partition a rebar across a conforming T3 mesh and run the Blood assembly."""
    if not isinstance(steel, Steel):
        raise ValueError("steel must be a Steel instance")
    if not isinstance(rebar, Rebar):
        raise ValueError("rebar must be a Rebar instance")
    node_list, tri_list, segments, total = _pilot._mesh_segments_for(
        steel, nodes, triangles, rebar,
    )
    displacement_tuple = _pilot._mesh_displacements(
        displacements, 2 * len(node_list),
    )
    text = format_mesh_bar_model(
        steel, node_list, tri_list, rebar, displacement_tuple,
    )
    stdout = _run_reinforced(
        text, binary=binary, workdir=workdir, timeout=timeout,
    )
    try:
        records = _pilot._parse_mesh_bar_output(
            stdout, steel, node_list, tri_list, rebar, segments,
            displacement_tuple,
        )
    except _pilot.PilotError as exc:
        raise OutputError(str(exc)) from exc
    return MeshBarResult(
        steel=steel, nodes=node_list, triangles=tri_list, rebar=rebar,
        segments=segments, length=total, steps=records,
    )



def _check_prescribed(model, record, target):
    """A rigid translation can preserve forces, energy and all strains."""
    for constraints, value in ((model.fixed, 0.0), (model.driven, target)):
        for n, axis in constraints:
            node = record.nodes[n]
            displacement = node.uy if axis else node.ux
            if not math.isclose(displacement, value, rel_tol=1e-14, abs_tol=0.0):
                raise OutputError(
                    f"prescribed displacement mismatch at node {n}, axis {axis}"
                )


def solve_coupled_tie(
    model: CoupledTieModel,
    loads,
    *,
    sparse_elastic_direct: bool = False,
    binary: str | Path | None = None,
    workdir: str | Path | None = None,
    timeout: float = 30.0,
) -> CoupledResult:
    """Run a coupled 2D T3 concrete + embedded steel rebar tie through Blood."""
    if not isinstance(model, CoupledTieModel):
        raise ValueError("model must be a CoupledTieModel instance")
    if isinstance(loads, (str, bytes)):
        raise ValueError("loads must be a sequence of u_bar values")
    try:
        load_tuple = tuple(_pilot._finite(x, "load") for x in loads)
    except TypeError as exc:
        raise ValueError("loads must be a sequence of u_bar values") from exc
    if not load_tuple:
        raise ValueError("at least one load step is required")
    if sparse_elastic_direct is True:
        from . import _sparse_tie
        text, segments, total, sections = _sparse_request(model, load_tuple)
    else:
        text = format_coupled_model(
            model, load_tuple, sparse_elastic_direct=sparse_elastic_direct)
        _, _, segments, total = _pilot._mesh_segments_for(
            model.steel, model.nodes, model.triangles, model.rebar)
    stdout = _run_reinforced(
        text, binary=binary, workdir=workdir, timeout=timeout,
    )
    try:
        if sparse_elastic_direct:
            records = _sparse_tie.parse(stdout, model, load_tuple, segments, sections)
        else:
            records = _pilot._parse_coupled_output(
                stdout, model, load_tuple, segments)
    except (_pilot.PilotError, ValueError, ArithmeticError) as exc:
        raise OutputError(str(exc)) from exc
    for record, target in zip(records, load_tuple):
        _check_prescribed(model, record, target)
    return CoupledResult(
        model=model, loads=load_tuple, segments=segments, length=total,
        steps=records,
    )
