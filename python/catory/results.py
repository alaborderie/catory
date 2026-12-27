"""Strict reading of solver output, and VTU export.

Every node and element record must be present, in order, finite and for the
expected mesh. Anything else raises OutputError.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .errors import OutputError
from .mesh import Mesh


@dataclass
class MechanicalResult:
    """Indexed like the mesh. Vectors have 2 (plane) or 3 (solid) components."""

    mesh: Mesh
    displacement: list  # m, per node
    reaction: list  # N, per node: K u - f, the support reaction on fixed components
    stress: list  # Pa, per cell: (sxx, syy, sxy) or (sxx, syy, szz, sxy, syz, szx)
    von_mises: list  # Pa, per cell
    iterations: int
    residual: float  # relative, recomputed by the solver
    equilibrium: dict  # resultant and moment of loads plus reactions, e.g. sum_fx_N
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # storage of the LDLt factor, 0 with "cg"

    def write_vtu(self, path):
        """VTK XML unstructured grid for ParaView."""
        stress = self.stress
        if self.mesh.dim == 2:  # plane stress: szz = syz = szx = 0
            stress = [(sxx, syy, 0.0, sxy, 0.0, 0.0) for sxx, syy, sxy in stress]
        _write_vtu(path, self.mesh,
                   [("displacement_m", _pad(self.displacement), "XYZ"),
                    ("reaction_N", _pad(self.reaction), "XYZ")],
                   [("stress_Pa", stress, ("XX", "YY", "ZZ", "XY", "YZ", "XZ")),
                    ("von_mises_Pa", [(v,) for v in self.von_mises], None)])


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


def _number(text, line):
    try:
        value = float(text)
    except ValueError:
        raise OutputError(f"not a number in solver output: {line!r}") from None
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in solver output: {line!r}")
    return value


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


def read_mechanical(solver, mesh, output, method="cg"):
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
        equilibrium=balance, **diagnostic)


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
