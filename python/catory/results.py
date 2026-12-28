"""Strict reading of solver output, and VTU export.

Every node and element record must be present, in order, finite and for the
expected mesh. Anything else raises OutputError.
"""

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import NamedTuple

from .errors import OutputError
from .mesh import Mesh


class FractionRecord(NamedTuple):
    """One per-fraction diagnostic summary from the plane solver's stderr.

    `sum_rx_N` and `sum_fy_N` are the sums of the reaction components on the
    driven prescribed dofs (prescribed non-zero in the model before fraction
    scaling), computed like the equilibrium line.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float


class HyperelasticFractionRecord(NamedTuple):
    """Plane fraction with stored energy in J and dimensionless extrema
    of the three-dimensional determinant and thickness stretch.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    energy_J: float
    min_J: float
    max_J: float
    min_thickness: float
    max_thickness: float


@dataclass
class MechanicalResult:
    """Indexed like the mesh. Vectors have 2 (plane) or 3 (solid) components."""

    mesh: Mesh
    displacement: list  # m, per node
    reaction: list  # N, per node: K u - f, the support reaction on fixed components
    stress: list  # Pa, per cell: (sxx, syy, sxy) or (sxx, syy, szz, sxy, syz, szx);
    # plane hyperelastic stresses are plane-stress Cauchy stresses
    von_mises: list  # Pa, per cell
    iterations: int
    residual: float  # relative, recomputed by the solver
    equilibrium: dict  # resultant and moment of loads plus reactions, e.g. sum_fx_N
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # storage of the LDLt factor, 0 with "cg"
    fraction_history: tuple = ()  # One immutable record per plane load fraction
    plastic_strain: list = field(default_factory=list)  # per cell (ep_xx, ep_yy, ep_xy), tensor components
    equivalent_plastic_strain: list = field(default_factory=list)  # per cell p = sqrt(2/3 ep:ep)

    @property
    def fractions(self):
        """Alias of `fraction_history`."""
        return self.fraction_history

    def write_vtu(self, path):
        """VTK XML unstructured grid for ParaView."""
        stress = self.stress
        if self.mesh.dim == 2:  # plane stress: szz = syz = sxz = 0
            stress = [(sxx, syy, 0.0, sxy, 0.0, 0.0) for sxx, syy, sxy in stress]
        cell_data = [("stress_Pa", stress, ("XX", "YY", "ZZ", "XY", "YZ", "XZ"))]
        if self.plastic_strain:
            plastic = [(exx, eyy, -(exx + eyy), exy, 0.0, 0.0)
                       for exx, eyy, exy in self.plastic_strain]
            cell_data += [
                ("plastic_strain", plastic, ("XX", "YY", "ZZ", "XY", "YZ", "XZ")),
                ("equivalent_plastic_strain",
                 [(p,) for p in self.equivalent_plastic_strain], None),
            ]
        cell_data.append(("von_mises_Pa", [(v,) for v in self.von_mises], None))
        _write_vtu(path, self.mesh,
                   [("displacement_m", _pad(self.displacement), "XYZ"),
                    ("reaction_N", _pad(self.reaction), "XYZ")],
                   cell_data)

@dataclass
class ThermalResult:
    """Indexed like the mesh."""

    mesh: Mesh
    temperature: list  # in `temperature_unit`, per node
    reaction: list  # W, per node: heat supplied by the support (near 0 on free nodes)
    flux: list  # W/m2, per cell: q = -k grad T
    temperature_unit: str
    iterations: int
    residual: float
    energy: dict  # source_W, boundary_flux_W, reaction_W, imbalance_W
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # largest LDLt factor among the systems solved, 0 with "cg"

    def write_vtu(self, path):
        """VTK XML unstructured grid for ParaView."""
        _write_vtu(path, self.mesh,
                   [(f"temperature_{self.temperature_unit}", [(t,) for t in self.temperature], None),
                    ("reaction_W", [(r,) for r in self.reaction], None)],
                   [("heat_flux_W_m2", _pad(self.flux), "XYZ")])


_ITERATION_RE = re.compile(
    r"^# fraction (\S+): iteration ([0-9]+) residual_norm (\S+)$")
_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) "
    r"sum_rx_N (\S+) sum_fy_N (\S+)$")
_HYPERELASTIC_RE = re.compile(
    r"^# fraction (\S+): hyperelastic energy_J (\S+) min_J (\S+) "
    r"max_J (\S+) min_thickness (\S+) max_thickness (\S+)$")
_TIMING_RE = re.compile(
    r"^timing tasks=[0-9]+ parse_ns=[0-9]+ assembly_ns=[0-9]+ supports_ns=[0-9]+ "
    r"solve_ns=[0-9]+ total_ns=[0-9]+$")


_DECIMAL = re.compile(r"[+-]?([0-9]+(?:\.[0-9]+)?)(?:[eE][+-]?[0-9]+)?")


def _number(text, line):
    match = _DECIMAL.fullmatch(text)
    if not match:
        raise OutputError(f"invalid number in solver output: {line!r}")
    value = float(text)
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in solver output: {line!r}")
    if value == 0.0 and match.group(1).strip("0."):
        raise OutputError(f"number underflow in solver output: {line!r}")
    return value


def parse_fraction_history(stderr, expected_fractions, *, plastic,
                           hyperelastic=False, auxetic=False):
    """Strictly parses per-fraction diagnostics from the plane solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a plastic or hyperelastic model without
    `fractions`, empty for a linear model without `fractions`). Every expected
    summary line must be present, in order, with the reaction resultants; a
    hyperelastic model also requires the matching `hyperelastic ...` state line
    immediately after each summary. Newton traces are required for nonlinear
    paths, including iteration zero when no correction is needed. Repeated
    fraction values stay separate records. Any missing, extra, reordered,
    malformed, non-finite or underflowed value raises OutputError instead of
    inventing data.
    """
    expected = tuple(float(value) for value in expected_fractions)
    nonlinear = bool(plastic or hyperelastic)
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    pending = None

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"fraction diagnostic reports {value!r} instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in fraction diagnostics: {line!r}")
        if pending is None and _TIMING_RE.match(line):
            continue
        hyper = _HYPERELASTIC_RE.match(line)
        trace = None if hyper else _ITERATION_RE.match(line)
        summary = None if hyper or trace else _SUMMARY_RE.match(line)
        match = hyper or trace or summary
        if not match:
            raise OutputError(f"unexpected line in fraction diagnostics: {line!r}")
        if hyper:
            if not hyperelastic:
                raise OutputError(f"unexpected hyperelastic diagnostic: {line!r}")
            if pending is None:
                raise OutputError(
                    f"unexpected hyperelastic diagnostic without a fraction summary: {line!r}")
            hyper_fraction = _number(match.group(1), line)
            if hyper_fraction != pending["fraction"]:
                raise OutputError(
                    f"hyperelastic diagnostic reports fraction {hyper_fraction!r} "
                    f"instead of {pending['fraction']!r}: {line!r}")
            energy, min_j, max_j, min_t, max_t = (
                _number(match.group(index), line) for index in range(2, 7))
            # Negative lambda permits signed stored energy on the
            # stable thickness branch under biaxial compression.
            if ((energy < 0.0 and not auxetic) or min_j <= 0.0 or max_j <= 0.0
                    or min_t <= 0.0 or max_t <= 0.0
                    or min_j > max_j or min_t > max_t):
                raise OutputError(f"invalid hyperelastic diagnostic: {line!r}")
            records.append(HyperelasticFractionRecord(
                **pending, energy_J=energy, min_J=min_j, max_J=max_j,
                min_thickness=min_t, max_thickness=max_t))
            pending = None
            continue
        if pending is not None:
            raise OutputError(
                f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}: {line!r}")
        fraction = _number(match.group(1), line)
        if not math.isfinite(fraction):
            raise OutputError(f"non-finite fraction in diagnostic: {line!r}")
        check_current_fraction(fraction, line)
        try:
            iterations = int(match.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(match.group(3), line)
        if iterations > 50 or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        if trace:
            if not nonlinear:
                raise OutputError(f"unexpected Newton trace for linear model: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        # Linear fractions have only a summary. Nonlinear traces start at
        # zero and end at the residual reported in the summary.
        if nonlinear and not next_iteration:
            raise OutputError(f"missing Newton trace for nonlinear model: {line!r}")
        if iterations != max(0, next_iteration - 1):
            raise OutputError(f"inconsistent iteration count: {line!r}")
        if last_residual is not None and last_residual != residual:
            raise OutputError(f"inconsistent accepted residual: {line!r}")
        base = {
            "fraction": fraction,
            "newton_iterations": iterations,
            "accepted_residual_norm": residual,
            "sum_rx_N": _number(match.group(4), line),
            "sum_fy_N": _number(match.group(5), line),
        }
        if hyperelastic:
            pending = base
        else:
            records.append(FractionRecord(**base))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if pending is not None:
        raise OutputError(
            f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} fraction diagnostics, read {summary_index}")
    return tuple(records)


def _named(line, head, names):
    """Values of a `head name value ...` line holding exactly `names`, in order."""
    fields = line.split()[len(head):]
    if fields[0::2] != list(names) or len(fields) != 2 * len(names):
        raise OutputError(f"unexpected diagnostic in solver output: {line!r}")
    return {name: _number(value, line) for name, value in zip(names, fields[1::2])}


_SOLVER_LINES = {
    "cg": (("#", "solver", "cg", "jacobi"), ("iterations", "relative_residual")),
    "ldlt": (("#", "solver", "ldlt", "rcm"),
             ("iterations", "relative_residual", "factor_bytes")),
}


def _records(solver, mesh, output, method, node_values, cell_values, balance_key, balance_names):
    """Returns (node rows, cell rows, solver diagnostic, balance)."""
    if not output.startswith(f"# catory {solver}:") or not output.endswith("\n"):
        raise OutputError(f"missing or truncated output of the {solver} solver")
    rows = {"node": [], "element": []}
    widths = {"node": mesh.dim + node_values, "element": cell_values}
    diagnostic = None
    balance = None
    for line in output.splitlines():
        fields = line.split()
        if fields[:2] == ["#", "solver"]:
            if diagnostic is not None:
                raise OutputError(f"repeated solver line: {line!r}")
            named = _named(line, *_SOLVER_LINES[method])
            counts = [named["iterations"], named.get("factor_bytes", 0.0)]
            if any(v < 0 or not v.is_integer() for v in counts) or named["relative_residual"] < 0:
                raise OutputError(f"impossible solver diagnostic: {line!r}")
            diagnostic = {"iterations": int(counts[0]), "residual": named["relative_residual"],
                          "method": method, "factor_bytes": int(counts[1])}
        elif fields[:2] == ["#", balance_key]:
            if balance is not None:
                raise OutputError(f"repeated {balance_key} line: {line!r}")
            balance = _named(line, ("#", balance_key), balance_names)
        elif fields and fields[0] != "#":
            kind = fields[0]
            if kind not in rows or len(fields) != 2 + widths[kind]:
                raise OutputError(f"unexpected line in solver output: {line!r}")
            if fields[1] != str(len(rows[kind]) + 1):
                raise OutputError(f"record out of order in solver output: {line!r}")
            rows[kind].append(tuple(_number(v, line) for v in fields[2:]))
    nodes, cells = rows["node"], rows["element"]
    if len(nodes) != len(mesh.points) or len(cells) != len(mesh.cells):
        raise OutputError(f"expected {len(mesh.points)} nodes and {len(mesh.cells)} elements, "
                          f"read {len(nodes)} and {len(cells)}")
    if diagnostic is None or balance is None:
        raise OutputError(f"solver or {balance_key} line missing from the output")
    for point, row in zip(mesh.points, nodes):
        if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in zip(point, row)):
            raise OutputError(f"solver echoed coordinates {row[:mesh.dim]} for point {point}")
    return [row[mesh.dim:] for row in nodes], cells, diagnostic, balance


_EQUILIBRIUM = {
    2: ("sum_fx_N", "sum_fy_N", "sum_mz_Nm"),
    3: ("sum_fx_N", "sum_fy_N", "sum_fz_N", "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"),
}
_ENERGY = ("source_W", "boundary_flux_W", "reaction_W", "imbalance_W")


def read_mechanical(solver, mesh, output, method="cg", fraction_history=(),
                    plastic_strain=None, equivalent_plastic_strain=None):
    dim = mesh.dim
    components = 3 if dim == 2 else 6
    nodes, cells, diagnostic, balance = _records(
        solver, mesh, output, method, 2 * dim, components + 1, "equilibrium", _EQUILIBRIUM[dim])
    return MechanicalResult(
        mesh=mesh,
        displacement=[row[:dim] for row in nodes],
        reaction=[row[dim:] for row in nodes],
        stress=[row[:components] for row in cells],
        von_mises=[row[components] for row in cells],
        equilibrium=balance,
        fraction_history=tuple(fraction_history),
        plastic_strain=[] if plastic_strain is None else plastic_strain,
        equivalent_plastic_strain=([] if equivalent_plastic_strain is None
                                   else equivalent_plastic_strain),
        **diagnostic)


def read_thermal(mesh, output, temperature_unit, method="cg"):
    nodes, cells, diagnostic, balance = _records(
        "thermal", mesh, output, method, 2, mesh.dim, "energy", _ENERGY)
    return ThermalResult(
        mesh=mesh,
        temperature=[row[0] for row in nodes],
        reaction=[row[1] for row in nodes],
        flux=cells,
        temperature_unit=temperature_unit,
        energy=balance, **diagnostic)


def _pad(vectors):
    return [tuple(v) + (0.0,) * (3 - len(v)) for v in vectors]


def _array(parent, kind, name, rows, components=None):
    attributes = {"type": kind, "Name": name, "format": "ascii"}
    width = len(rows[0])
    if width > 1 and name != "connectivity":
        attributes["NumberOfComponents"] = str(width)
        for i, component in enumerate(components or ()):
            attributes[f"ComponentName{i}"] = component
    element = ET.SubElement(parent, "DataArray", attributes)
    element.text = "\n" + "\n".join(" ".join(map(repr, row)) for row in rows) + "\n"


def _write_vtu(path, mesh, point_data, cell_data):
    root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    piece = ET.SubElement(ET.SubElement(root, "UnstructuredGrid"), "Piece",
                          NumberOfPoints=str(len(mesh.points)), NumberOfCells=str(len(mesh.cells)))
    for tag, arrays in (("PointData", point_data), ("CellData", cell_data)):
        parent = ET.SubElement(piece, tag)
        for name, rows, components in arrays:
            _array(parent, "Float64", name, rows, components)
    _array(ET.SubElement(piece, "Points"), "Float64", "points", _pad(mesh.points))
    cells = ET.SubElement(piece, "Cells")
    size = mesh.dim + 1
    _array(cells, "Int64", "connectivity", mesh.cells)
    _array(cells, "Int64", "offsets", [(size * (i + 1),) for i in range(len(mesh.cells))])
    vtk_type = 5 if mesh.dim == 2 else 10  # VTK_TRIANGLE, VTK_TETRA
    _array(cells, "UInt8", "types", [(vtk_type,)] * len(mesh.cells))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
