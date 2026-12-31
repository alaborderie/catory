"""Steady and transient 2D heat conduction on Q4 quadrilaterals, pure Python.

This module implements a self-contained finite element solver for scalar heat
conduction on conforming bilinear quadrilateral meshes (``VTK_QUAD = 9``) using
the standard 2x2 Gauss-Legendre quadrature.  It supports:

* steady conduction with Dirichlet temperatures, uniform or per-element
  volumetric heat sources and nodal heat inflows;
* implicit transient conduction with backward Euler and Crank-Nicolson time
  integration and consistent or row-sum lumped capacity;
* exact Q4 element conduction and capacity matrices, consistent source vectors,
  centroid heat fluxes ``q = -k grad T`` and nodal support reactions.

Assembly, scaled Cholesky factorisation, one iterative refinement pass, strict
residual checks and VTU export use only the Python standard library.  Input
meshes are never modified.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import stat
import sys
import tempfile
import xml.etree.ElementTree as ET

from .errors import ModelError, SolveFailed
from .q4 import (
    MeshQ4,
    _GAUSS_POINTS,
    _JACOBIAN_CHECK_POINTS,
    _SIGNS,
    _reference_gradients_scaled,
    _validate_mesh_q4,
)

DENSE_DOF_LIMIT = 300
VTK_QUAD = 9
_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_NORMAL_FLOOR = sys.float_info.min * 1e6
_MAX_COUNTER = 10**9
_MAX_TRANSIENT_STEPS = 2000
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")
_UNSET = object()


def _number(value, name):
    """Finite float, refusing booleans and never echoing huge inputs."""
    if isinstance(value, (str, bytes, bytearray, bool)):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ModelError(
            f"{name} must be a finite number ({type(value).__name__})") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _integer_in_range(value, name, low, high):
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if not low <= result <= high:
        raise ModelError(f"{name} must be between {low} and {high}")
    return int(result)


def _index_value(value, count, name):
    """A 0-based index below ``count``, without formatting the raw value."""
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if not 0 <= result < count:
        raise ModelError(f"{name} index is out of range 0..{count - 1}")
    return int(result)


def _finite_json_number(value, name):
    """Validate a finite JSON-compatible number without echoing huge input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise ModelError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ModelError(f"{name} must be finite")
    return result


def _fsum(terms, label):
    """Protected ``math.fsum`` converting numeric failures to ``SolveFailed``."""
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _mul_factors(factors, label):
    """Combine non-zero factors through frexp/ldexp and refuse under/overflow."""
    mantissa = 1.0
    exponent = 0
    for factor in factors:
        if factor == 0.0:
            return 0.0
        fm, fe = math.frexp(factor)
        mantissa *= fm
        exponent += fe
    try:
        value = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(f"{label} overflowed f64") from None
    if not math.isfinite(value) or value == 0.0:
        raise SolveFailed(
            f"{label} underflowed or overflowed f64")
    return value


def _divide_scaled(value, divisor, label):
    """Return ``value / divisor`` through frexp/ldexp with range checks."""
    if value == 0.0:
        return 0.0
    vm, ve = math.frexp(value)
    dm, de = math.frexp(divisor)
    try:
        result = math.ldexp(vm / dm, ve - de)
    except OverflowError:
        raise SolveFailed(f"{label} overflowed f64") from None
    if not math.isfinite(result):
        raise SolveFailed(f"{label} overflowed f64")
    if result == 0.0 or abs(result) < _NORMAL_FLOOR:
        raise SolveFailed(f"{label} underflowed or is subnormal")
    return result


def _product_checked(left, right, label):
    if left == 0.0 or right == 0.0:
        return 0.0
    result = left * right
    if not math.isfinite(result):
        raise SolveFailed(f"{label} overflowed f64")
    if result == 0.0:
        raise SolveFailed(f"{label} underflowed f64")
    return result


def _shape_values(xi, eta):
    return tuple(
        0.25 * (1.0 + sx * xi) * (1.0 + sy * eta)
        for sx, sy in _SIGNS
    )


def _string_option(value, name, allowed):
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(repr(item) for item in allowed)
        raise ModelError(f"{name} must be one of {choices}")
    return value


@dataclass(frozen=True)
class ThermalQ4Result:
    """Result of a steady 2D Q4 heat conduction analysis.

    Temperatures are in K at every mesh node, reactions in W at every node
    (positive support reaction is the residual ``K T - f``), and element heat
    fluxes in W/m^2 evaluated at element centroids as ``(qx, qy)``.
    """

    temperatures_K: tuple
    reactions_W: tuple
    element_fluxes_W_m2: tuple
    relative_residual: float
    energy_balance_W: float
    thickness_m: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        temperatures, reactions, fluxes = _validate_result_arrays(self)
        return {
            "temperatures_K": list(temperatures),
            "reactions_W": list(reactions),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "relative_residual": self.relative_residual,
            "energy_balance_W": self.energy_balance_W,
            "thickness_m": self.thickness_m,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }

    def write_vtu(self, mesh, path):
        """Write temperature, reactions and centroid heat flux as VTK XML.

        Cells use VTK type 9 (VTK_QUAD).  Symbolic links on the target path
        or any of its parent directories, as well as the shared heavy lock
        target ``/tmp/catory-heavy.lock``, are refused explicitly.
        """
        if not isinstance(mesh, MeshQ4):
            raise ModelError("mesh must be a catory.MeshQ4")
        points, cells = _validate_mesh_q4(mesh)
        temperatures, reactions, fluxes = _validate_result_arrays(self)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the thermal result")
        if (len(temperatures) != self.n_nodes
                or len(reactions) != self.n_nodes
                or len(fluxes) != self.n_elements):
            raise ModelError("thermal result arrays do not match mesh counts")
        try:
            raw_path = os.fspath(path)
        except TypeError:
            raise ModelError("path must be a filesystem path") from None
        if not isinstance(raw_path, str):
            raise ModelError("path must be a text filesystem path")
        if (not raw_path
                or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_path)):
            raise ModelError(
                "VTU path must not be empty or contain control characters")
        target = Path(raw_path)
        if not target.name or target.name in (".", ".."):
            raise ModelError("VTU target must be a regular file path")
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")
        parent_dir = target.parent
        try:
            parent_stat = os.lstat(parent_dir)
        except OSError:
            raise ModelError(
                "VTU parent directory does not exist") from None
        if not stat.S_ISDIR(parent_stat.st_mode):
            raise ModelError("VTU parent path is not a directory")
        try:
            target_stat = os.lstat(target)
        except FileNotFoundError:
            target_stat = None
        except OSError:
            raise ModelError("unable to inspect VTU target path") from None
        if target_stat is not None:
            if stat.S_ISLNK(target_stat.st_mode):
                raise ModelError(
                    "refusing to write VTU through a symbolic link")
            if not stat.S_ISREG(target_stat.st_mode):
                raise ModelError(
                    "refusing to overwrite non-regular VTU target")
        normalized = Path(os.path.abspath(raw_path))
        lock = Path(os.path.abspath(os.fspath(_HEAVY_LOCK)))
        if normalized == lock or lock in normalized.parents:
            raise ModelError(
                "refusing to write VTU over the heavy lock "
                "/tmp/catory-heavy.lock")
        try:
            if (lock.exists() and target_stat is not None
                    and os.path.samefile(target, lock)):
                raise ModelError(
                    "refusing to write VTU over the heavy lock "
                    "/tmp/catory-heavy.lock")
        except OSError:
            pass

        point_data = [
            ("temperature_K", [(value,) for value in temperatures], None),
            ("reaction_W", [(value,) for value in reactions], None),
        ]
        cell_data = [
            ("heat_flux_W_m2",
             [(qx, qy) for qx, qy in fluxes],
             ("X", "Y")),
        ]

        root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                          byte_order="LittleEndian")
        grid = ET.SubElement(root, "UnstructuredGrid")
        piece = ET.SubElement(
            grid, "Piece", NumberOfPoints=str(len(points)),
            NumberOfCells=str(len(cells)))
        for tag, arrays in (("PointData", point_data), ("CellData", cell_data)):
            parent = ET.SubElement(piece, tag)
            for name, rows, components in arrays:
                width = len(rows[0]) if rows else 0
                attributes = {"type": "Float64", "Name": name,
                              "format": "ascii"}
                if width > 1:
                    attributes["NumberOfComponents"] = str(width)
                    for i, component in enumerate(components or ()):
                        attributes[f"ComponentName{i}"] = component
                array = ET.SubElement(parent, "DataArray", attributes)
                array.text = "\n" + "\n".join(
                    " ".join(map(repr, row)) for row in rows) + "\n"
        points_array = ET.SubElement(
            ET.SubElement(piece, "Points"), "DataArray",
            {"type": "Float64", "Name": "points",
             "NumberOfComponents": "3", "format": "ascii"})
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} 0.0" for x, y in points) + "\n"
        cell_arrays = ET.SubElement(piece, "Cells")
        connectivity = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "Int64", "Name": "connectivity", "format": "ascii"})
        connectivity.text = "\n" + "\n".join(
            " ".join(map(str, cell)) for cell in cells) + "\n"
        offsets = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "Int64", "Name": "offsets", "format": "ascii"})
        offsets.text = "\n" + "\n".join(
            str(4 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUAD) for _ in cells) + "\n"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=parent_dir,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                ET.ElementTree(root).write(
                    handle, encoding="utf-8", xml_declaration=True)
                handle.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


@dataclass(frozen=True)
class ThermalQ4TransientStep:
    """One transient temperature field, including step 0 at ``t = 0``."""

    step: int
    time_s: float
    temperatures_K: tuple
    min_temperature_K: float
    max_temperature_K: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        temperatures = _validate_transient_step(self)
        return {
            "step": self.step,
            "time_s": self.time_s,
            "temperatures_K": list(temperatures),
            "min_temperature_K": self.min_temperature_K,
            "max_temperature_K": self.max_temperature_K,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class ThermalQ4TransientResult:
    """Result of a transient 2D Q4 heat conduction analysis."""

    steps: tuple
    dt_s: float
    scheme: str
    capacity_formulation: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _string_option(
            self.scheme, "scheme", ("backward_euler", "crank_nicolson"))
        _string_option(
            self.capacity_formulation, "capacity_formulation",
            ("consistent", "lumped"))
        for name in ("n_nodes", "n_elements", "n_free_dofs"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, int)
                    or value < 0 or value > _MAX_COUNTER):
                raise ModelError(f"{name} must be a non-negative integer")
        dt = _finite_json_number(self.dt_s, "dt_s")
        if not dt > 0.0:
            raise ModelError("dt_s must be greater than zero")
        try:
            steps = tuple(self.steps)
        except TypeError:
            raise ModelError("invalid transient steps storage") from None
        if not steps:
            raise ModelError("transient result requires at least one step")
        payload_steps = []
        previous_step = None
        for step in steps:
            if not isinstance(step, ThermalQ4TransientStep):
                raise ModelError(
                    "steps must contain ThermalQ4TransientStep values")
            payload = step.to_dict()
            if len(payload["temperatures_K"]) != self.n_nodes:
                raise ModelError(
                    "transient step temperature count does not match n_nodes")
            if previous_step is not None and step.step <= previous_step:
                raise ModelError("transient step indices must increase")
            previous_step = step.step
            payload_steps.append(payload)
        return {
            "steps": payload_steps,
            "dt_s": self.dt_s,
            "scheme": self.scheme,
            "capacity_formulation": self.capacity_formulation,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }


def _validate_result_arrays(result):
    if isinstance(result.n_nodes, bool) or not isinstance(
            result.n_nodes, int):
        raise ModelError("n_nodes must be a non-negative integer")
    if isinstance(result.n_elements, bool) or not isinstance(
            result.n_elements, int):
        raise ModelError("n_elements must be a non-negative integer")
    if isinstance(result.n_free_dofs, bool) or not isinstance(
            result.n_free_dofs, int):
        raise ModelError("n_free_dofs must be a non-negative integer")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        value = getattr(result, name)
        if not 0 <= value <= _MAX_COUNTER:
            raise ModelError(f"{name} must be a non-negative integer")
    residual = _finite_json_number(
        result.relative_residual, "relative_residual")
    balance = _finite_json_number(
        result.energy_balance_W, "energy_balance_W")
    thickness = _finite_json_number(result.thickness_m, "thickness_m")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    for name, values, count in (
            ("temperatures_K", result.temperatures_K, result.n_nodes),
            ("reactions_W", result.reactions_W, result.n_nodes)):
        if not isinstance(values, (tuple, list)):
            raise ModelError(f"invalid {name} storage")
        if len(values) != count:
            raise ModelError(f"{name} length does not match n_nodes")
        clean = []
        for value in values:
            clean.append(_finite_json_number(value, name))
        if name == "temperatures_K":
            temperatures = tuple(clean)
        else:
            reactions = tuple(clean)
    if not isinstance(result.element_fluxes_W_m2, (tuple, list)):
        raise ModelError("invalid element_fluxes_W_m2 storage")
    if len(result.element_fluxes_W_m2) != result.n_elements:
        raise ModelError(
            "element_fluxes_W_m2 length does not match n_elements")
    fluxes = []
    for row in result.element_fluxes_W_m2:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ModelError("element flux rows must have 2 components")
        fluxes.append(tuple(
            _finite_json_number(value, "heat flux") for value in row))
    return temperatures, reactions, tuple(fluxes)


def _validate_transient_step(step):
    if (isinstance(step.step, bool) or not isinstance(step.step, int)
            or not 0 <= step.step <= _MAX_COUNTER):
        raise ModelError("step must be a non-negative integer")
    time_s = _finite_json_number(step.time_s, "time_s")
    if time_s < 0.0:
        raise ModelError("time_s must be non-negative")
    if not isinstance(step.temperatures_K, (tuple, list)):
        raise ModelError("invalid temperatures_K storage")
    if not step.temperatures_K:
        raise ModelError("temperatures_K must not be empty")
    temperatures = tuple(
        _finite_json_number(value, "temperatures_K")
        for value in step.temperatures_K)
    minimum = _finite_json_number(
        step.min_temperature_K, "min_temperature_K")
    maximum = _finite_json_number(
        step.max_temperature_K, "max_temperature_K")
    residual = _finite_json_number(
        step.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    if minimum > maximum:
        raise ModelError(
            "min_temperature_K must not exceed max_temperature_K")
    return temperatures


def _element_geometry(points, cell, element_index):
    """Validate all Q4 Jacobian check points and return Gauss data."""
    for xi, eta in _JACOBIAN_CHECK_POINTS:
        _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
    gauss = []
    length_scale = None
    for xi, eta in _GAUSS_POINTS:
        dndx_hat, dndy_hat, det_hat, scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        length_scale = scale
        gauss.append((
            dndx_hat, dndy_hat, det_hat, _shape_values(xi, eta)))
    if length_scale is None or not math.isfinite(length_scale) \
            or not length_scale > 0.0:
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    gauss = tuple(gauss)
    unit_area = _fsum(
        (entry[2] for entry in gauss),
        f"element {element_index} quadrature area")
    if not unit_area > 0.0:
        raise SolveFailed(
            f"element {element_index} has a non-positive quadrature area")
    shape_area = []
    for k in range(4):
        value = _fsum(
            (entry[2] * entry[3][k] for entry in gauss),
            f"element {element_index} shape integral")
        if not math.isfinite(value) or not value > 0.0:
            raise SolveFailed(
                f"element {element_index} shape integral is invalid")
        shape_area.append(value)
    return length_scale, gauss, tuple(shape_area), unit_area


def _element_stiffness(gauss, conductance, element_index):
    stiffness = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            unit = _fsum(
                (det * (dndx[i] * dndx[j] + dndy[i] * dndy[j])
                 for dndx, dndy, det, _shape in gauss),
                f"element {element_index} stiffness quadrature")
            if unit == 0.0:
                value = 0.0
            else:
                value = _mul_factors(
                    (conductance, unit),
                    f"element {element_index} stiffness")
                if not math.isfinite(value) or (
                        value != 0.0 and abs(value) < sys.float_info.min):
                    raise SolveFailed(
                        f"element {element_index} stiffness is subnormal or "
                        "not finite")
            stiffness[i][j] = value
    for i in range(4):
        if not stiffness[i][i] > 0.0 or not math.isfinite(stiffness[i][i]):
            raise SolveFailed(
                f"element {element_index} stiffness diagonal is not positive")
    return stiffness


def _element_capacity(
        gauss, length_scale, capacity_factor, formulation, element_index):
    scale = _mul_factors(
        (capacity_factor, length_scale, length_scale),
        f"element {element_index} capacity scale")
    matrix = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            unit = _fsum(
                (det * shape[i] * shape[j]
                 for _dndx, _dndy, det, shape in gauss),
                f"element {element_index} capacity quadrature")
            if unit == 0.0:
                value = 0.0
            else:
                value = _mul_factors(
                    (scale, unit),
                    f"element {element_index} capacity")
                if not math.isfinite(value) or (
                        value != 0.0 and abs(value) < sys.float_info.min):
                    raise SolveFailed(
                        f"element {element_index} capacity is subnormal or "
                        "not finite")
            matrix[i][j] = value
    if formulation == "lumped":
        lumped = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            diagonal = _fsum(
                (matrix[i][j] for j in range(4)),
                f"element {element_index} capacity row sum")
            if (not math.isfinite(diagonal) or not diagonal > 0.0
                    or diagonal < _NORMAL_FLOOR):
                raise SolveFailed(
                    f"element {element_index} lumped capacity diagonal "
                    "is not strictly positive and normal")
            lumped[i][i] = diagonal
        return lumped
    return matrix


def _fixed_temperatures_from(raw, n_nodes):
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_temperatures must be a mapping or an iterable of "
            "node/value pairs")
    fixed = {}

    def add(node_value, temperature_value):
        node = _index_value(node_value, n_nodes, "node")
        temperature = _number(temperature_value, "fixed temperature")
        if temperature != 0.0 and abs(temperature) < sys.float_info.min:
            raise SolveFailed(
                "fixed temperature is subnormal and cannot be resolved")
        old = fixed.get(node)
        if old is not None and old != temperature:
            raise ModelError("conflicting fixed temperatures for node")
        fixed[node] = temperature

    if isinstance(raw, Mapping):
        for key, value in raw.items():
            add(key, value)
        return fixed
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "fixed_temperatures must be a mapping or an iterable of "
            "node/value pairs") from None
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError("invalid fixed_temperatures entry")
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ModelError(
                    "fixed_temperatures pairs must be (node, temperature)")
            add(entry[0], entry[1])
        else:
            add(entry, 0.0)
    return fixed


def _initial_temperatures_from(raw, n_nodes, fixed):
    if raw is None:
        values = [0.0] * n_nodes
    elif isinstance(raw, Mapping):
        values = [0.0] * n_nodes
        for key, value in raw.items():
            node = _index_value(key, n_nodes, "node")
            values[node] = _number(value, "initial temperature")
    elif isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "initial_temperatures must be a number, a mapping, or an "
            "iterable of values or (node, temperature) pairs")
    elif isinstance(raw, (int, float)):
        temperature = _number(raw, "initial temperature")
        values = [temperature] * n_nodes
    else:
        try:
            items = list(raw)
        except TypeError:
            raise ModelError(
                "initial_temperatures must be a number, a mapping, or an "
                "iterable of values or (node, temperature) pairs") from None
        if items and all(
                not isinstance(item, (tuple, list)) for item in items):
            if len(items) != n_nodes:
                raise ModelError(
                    "initial_temperatures length does not match n_nodes")
            values = [
                _number(value, "initial temperature") for value in items]
        else:
            values = [0.0] * n_nodes
            seen = set()
            for entry in items:
                if isinstance(entry, (str, bytes, bytearray)):
                    raise ModelError("invalid initial_temperatures entry")
                if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                    raise ModelError(
                        "initial_temperatures pairs must be "
                        "(node, temperature)")
                node = _index_value(entry[0], n_nodes, "node")
                temperature = _number(entry[1], "initial temperature")
                if node in seen:
                    if values[node] != temperature:
                        raise ModelError(
                            "conflicting initial temperatures for node")
                    continue
                seen.add(node)
                values[node] = temperature
    for node, temperature in fixed.items():
        values[node] = temperature
    for node, temperature in enumerate(values):
        if not math.isfinite(temperature):
            raise SolveFailed("non-finite initial temperature")
    return values


def _heat_sources(raw, n_elements):
    if raw is None:
        return [0.0] * n_elements
    if isinstance(raw, Mapping):
        values = [0.0] * n_elements
        for key, value in raw.items():
            element = _index_value(key, n_elements, "element")
            source = _number(value, "heat_source_W_m3")
            if source != 0.0 and abs(source) < sys.float_info.min:
                raise SolveFailed(
                    "heat_source_W_m3 is subnormal and cannot be resolved")
            values[element] = source
        return values
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "heat_source_W_m3 must be a number, a mapping or a sequence")
    if isinstance(raw, (int, float)):
        source = _number(raw, "heat_source_W_m3")
        if source != 0.0 and abs(source) < sys.float_info.min:
            raise SolveFailed(
                "heat_source_W_m3 is subnormal and cannot be resolved")
        return [source] * n_elements
    try:
        items = list(raw)
    except TypeError:
        raise ModelError(
            "heat_source_W_m3 must be a number, a mapping or a sequence"
        ) from None
    if len(items) != n_elements:
        raise ModelError(
            "heat_source_W_m3 sequence length does not match n_elements")
    values = []
    for value in items:
        source = _number(value, "heat_source_W_m3")
        if source != 0.0 and abs(source) < sys.float_info.min:
            raise SolveFailed(
                "heat_source_W_m3 is subnormal and cannot be resolved")
        values.append(source)
    return values


def _nodal_fluxes_W_from(raw, n_nodes):
    if raw is None:
        return [0.0] * n_nodes
    values = [0.0] * n_nodes
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            node = _index_value(key, n_nodes, "node")
            flux = _number(value, "nodal_fluxes_W")
            if flux != 0.0 and abs(flux) < sys.float_info.min:
                raise SolveFailed(
                    "nodal flux is subnormal and cannot be resolved")
            values[node] = flux
        return values
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "nodal_fluxes_W must be a mapping or a sequence")
    try:
        items = list(raw)
    except TypeError:
        raise ModelError(
            "nodal_fluxes_W must be a mapping or a sequence") from None
    if len(items) != n_nodes:
        raise ModelError(
            "nodal_fluxes_W sequence length does not match n_nodes")
    for index, value in enumerate(items):
        flux = _number(value, "nodal_fluxes_W")
        if flux != 0.0 and abs(flux) < sys.float_info.min:
            raise SolveFailed(
                "nodal flux is subnormal and cannot be resolved")
        values[index] = flux
    return values


def _connected_components(n_nodes, cells):
    adjacency = [set() for _ in range(n_nodes)]
    for cell in cells:
        for a in cell:
            for b in cell:
                if a != b:
                    adjacency[a].add(b)
    visited = [False] * n_nodes
    components = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacency[node]:
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        components.append(component)
    return components


def _cholesky(matrix, label, pivot_limit=0.0):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = matrix[i]
        lower_i = lower[i]
        for j in range(i + 1):
            lower_j = lower[j]
            value = row_i[j]
            for k in range(j):
                value -= lower_i[k] * lower_j[k]
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
            if i == j:
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
                if not value > 0.0 or value <= pivot_limit:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); check Dirichlet temperatures")
                lower_i[j] = math.sqrt(value)
            else:
                divisor = lower_j[j]
                if divisor == 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(zero pivot at DOF {j})")
                lower_i[j] = value / divisor
                if not math.isfinite(lower_i[j]):
                    raise SolveFailed(f"{label} factorization overflowed f64")
    return lower


def _solve_lower(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        row = lower[i]
        value = vector[i]
        for k in range(i):
            value -= row[k] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("forward substitution overflowed f64")
        result[i] = value / row[i]
        if not math.isfinite(result[i]):
            raise SolveFailed("forward substitution produced a non-finite value")
    return result


def _solve_upper_transpose(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, n):
            value -= lower[k][i] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("back substitution overflowed f64")
        result[i] = value / lower[i][i]
        if not math.isfinite(result[i]):
            raise SolveFailed("back substitution produced a non-finite value")
    return result


def _solve_cholesky(lower, vector):
    return _solve_upper_transpose(lower, _solve_lower(lower, vector))


def _matvec(matrix, vector, label):
    out = []
    for row in matrix:
        value = _fsum(
            (a * b for a, b in zip(row, vector)), label)
        out.append(value)
    return out


def _scaled_relative_residual(ku, rhs):
    if (any(not math.isfinite(value) for value in ku)
            or any(not math.isfinite(value) for value in rhs)):
        return math.inf
    max_ku = max((abs(value) for value in ku), default=0.0)
    max_rhs = max((abs(value) for value in rhs), default=0.0)
    scale = max(max_ku, max_rhs)
    if not math.isfinite(scale):
        return math.inf
    if scale == 0.0:
        return 0.0
    ku_scaled = [value / scale for value in ku]
    rhs_scaled = [value / scale for value in rhs]
    try:
        numerator = math.hypot(
            *(a - b for a, b in zip(ku_scaled, rhs_scaled)))
        denominator = math.hypot(*ku_scaled) + math.hypot(*rhs_scaled)
    except (OverflowError, ValueError):
        return math.inf
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator == 0.0):
        return math.inf
    return numerator / denominator


def _resolve_required_alias(primary, alias, primary_name, alias_name):
    if primary is _UNSET and alias is _UNSET:
        raise ModelError(f"{primary_name} is required")
    if primary is not _UNSET and alias is not _UNSET:
        left = _number(primary, primary_name)
        right = _number(alias, alias_name)
        if left != right:
            raise ModelError(
                f"conflicting {primary_name} and {alias_name}")
        return left
    if primary is not _UNSET:
        return _number(primary, primary_name)
    return _number(alias, alias_name)


def _resolve_exclusive_alias(default, label, **values):
    """Resolve keyword aliases, rejecting more than one specified alias."""
    chosen = [
        (name, value) for name, value in values.items()
        if value is not _UNSET]
    if len(chosen) > 1:
        names = ", ".join(values)
        raise ModelError(f"{label}: specify only one of {names}")
    if not chosen:
        return default
    return chosen[0][1]


def _configured_steady_inputs(
        k_primary, k_alias, thickness_m, fixed_temperatures,
        fixed_temperatures_K, dirichlet_alias, heat_source_W_m3,
        nodal_fluxes_W, nodal_heat_loads_W):
    conductivity = _resolve_required_alias(
        k_primary, k_alias, "conductivity_W_mK", "k_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    fixed_temperatures = _resolve_exclusive_alias(
        (), "fixed_temperatures",
        fixed_temperatures=fixed_temperatures,
        fixed_temperatures_K=fixed_temperatures_K,
        dirichlet_temperatures=dirichlet_alias)
    nodal_fluxes_W = _resolve_exclusive_alias(
        None, "nodal heat loads",
        nodal_fluxes_W=nodal_fluxes_W,
        nodal_heat_loads_W=nodal_heat_loads_W)
    return (
        conductivity, thickness, fixed_temperatures,
        heat_source_W_m3, nodal_fluxes_W)


def solve_thermal_q4(
        mesh: MeshQ4,
        *,
        conductivity_W_mK=_UNSET,
        thickness_m: float = 1.0,
        fixed_temperatures=_UNSET,
        heat_source_W_m3=0.0,
        nodal_fluxes_W=_UNSET,
        k_W_mK=_UNSET,
        dirichlet_temperatures=_UNSET,
        fixed_temperatures_K=_UNSET,
        nodal_heat_loads_W=_UNSET,
) -> ThermalQ4Result:
    """Solve 2D steady heat conduction on a Q4 mesh.

    ``conductivity_W_mK`` is the isotropic thermal conductivity ``k`` in
    W/(m K), ``thickness_m`` the out-of-plane thickness.  ``fixed_temperatures``
    accepts a mapping ``{node: T}`` or an iterable of ``(node, T)`` pairs
    (bare nodes impose ``T = 0``).  ``heat_source_W_m3`` is a uniform source or
    a mapping/sequence of per-element sources in W/m^3.  ``nodal_fluxes_W`` are
    nodal heat inflows in W (mapping ``{node: Q}`` or a sequence in node order).
    Every connected component needs at least one Dirichlet node.  The dense
    solver accepts at most :data:`DENSE_DOF_LIMIT` free temperatures.
    ``fixed_temperatures_K`` and ``nodal_heat_loads_W`` are accepted as
    unified aliases for ``fixed_temperatures`` and ``nodal_fluxes_W``;
    specifying both a legacy name and its alias raises :class:`ModelError`.
    """
    (conductivity, thickness, fixed_temperatures,
     heat_source_W_m3, nodal_fluxes_W) = _configured_steady_inputs(
        conductivity_W_mK, k_W_mK, thickness_m, fixed_temperatures,
        fixed_temperatures_K, dirichlet_temperatures, heat_source_W_m3,
        nodal_fluxes_W, nodal_heat_loads_W)
    # Validate the mesh first so malformed storage reports a mesh error.
    points, cells = _validate_mesh_q4(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_temperatures_from(fixed_temperatures, n_nodes)
    sources = _heat_sources(heat_source_W_m3, n_elements)
    nodal_flux = _nodal_fluxes_W_from(nodal_fluxes_W, n_nodes)

    free_map = [-1] * n_nodes
    free_nodes = []
    for node in range(n_nodes):
        if node in fixed:
            continue
        free_map[node] = len(free_nodes)
        free_nodes.append(node)
    n_free = len(free_nodes)
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python thermal Q4 "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    for component in _connected_components(n_nodes, cells):
        if not any(node in fixed for node in component):
            raise ModelError(
                "each connected component needs at least one Dirichlet "
                "temperature")

    conductance = _mul_factors(
        (conductivity, thickness), "conductivity*thickness")
    if conductance < _NORMAL_FLOOR:
        raise SolveFailed(
            "conductivity*thickness is subnormal and cannot be resolved")

    source_terms = [[] for _ in range(n_nodes)]
    source_pieces = []
    records = []
    for element_index, cell in enumerate(cells):
        length_scale, gauss, shape_area, _unit_area = _element_geometry(
            points, cell, element_index)
        stiffness = _element_stiffness(
            gauss, conductance, element_index)
        records.append((cell, stiffness))
        source = sources[element_index]
        if source != 0.0:
            scale = _mul_factors(
                (thickness, source, length_scale, length_scale),
                f"element {element_index} source scale")
            local_source = []
            for i in range(4):
                value = _mul_factors(
                    (scale, shape_area[i]),
                    f"element {element_index} source")
                local_source.append(value)
                source_terms[cell[i]].append(value)
            source_pieces.append(_fsum(
                local_source, f"element {element_index} source power"))

    source = [
        _fsum(terms, "assembled volumetric source") if terms else 0.0
        for terms in source_terms
    ]
    external_terms = [
        [source[node], nodal_flux[node]] for node in range(n_nodes)]
    external = [
        _fsum(terms, "assembled external heat") for terms in external_terms]

    stiffness_terms = [[None] * n_free for _ in range(n_free)]
    rhs_terms = [[] for _ in range(n_free)]
    for node in free_nodes:
        rhs_terms[free_map[node]].append(external[node])

    for cell, stiffness in records:
        local_free = [free_map[node] for node in cell]
        for i in range(4):
            gi = local_free[i]
            if gi < 0:
                continue
            row_terms = stiffness_terms[gi]
            for j in range(4):
                gj = local_free[j]
                value = stiffness[i][j]
                if gj >= 0:
                    bucket = row_terms[gj]
                    if bucket is None:
                        row_terms[gj] = [value]
                    else:
                        bucket.append(value)
                else:
                    prescribed = fixed[cell[j]]
                    if prescribed != 0.0:
                        rhs_terms[gi].append(_product_checked(
                            -value, prescribed,
                            "prescribed temperature contribution"))

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    for i in range(n_free):
        row_terms = stiffness_terms[i]
        row = stiffness[i]
        for j in range(n_free):
            bucket = row_terms[j]
            if bucket is not None:
                row[j] = _fsum(bucket, "assembled free stiffness")
    rhs = [
        _fsum(terms, "assembled free right-hand side") if terms else 0.0
        for terms in rhs_terms]
    if (not all(math.isfinite(value)
                for row in stiffness for value in row)
            or not all(math.isfinite(value) for value in rhs)):
        raise SolveFailed(
            "assembled stiffness matrix or heat load vector is not finite")

    if n_free > 0:
        k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
        if not math.isfinite(k_scale) or not k_scale > 0.0:
            raise ModelError(
                "stiffness matrix K_ff is degenerate; check Dirichlet "
                "temperatures")
        stiffness_scaled = []
        for row in stiffness:
            scaled_row = []
            for value in row:
                scaled = value / k_scale
                if not math.isfinite(scaled):
                    raise SolveFailed("normalized stiffness matrix is not finite")
                scaled_row.append(scaled)
            stiffness_scaled.append(scaled_row)
        lower_scaled = _cholesky(
            stiffness_scaled, "stiffness matrix K_ff")
        if min(lower_scaled[i][i] * lower_scaled[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "stiffness matrix K_ff is numerically semi-definite; check "
                "Dirichlet temperatures")
        rhs_scaled = []
        for value in rhs:
            scaled = value / k_scale
            if not math.isfinite(scaled):
                raise SolveFailed("scaled right-hand side is not finite")
            rhs_scaled.append(scaled)
        u_free = _solve_cholesky(lower_scaled, rhs_scaled)
        if not all(math.isfinite(value) for value in u_free):
            raise SolveFailed("non-finite temperature solution")

        k_u_scaled = _matvec(
            stiffness_scaled, u_free, "scaled free conduction product")
        relative_residual = _scaled_relative_residual(k_u_scaled, rhs_scaled)

        def refine_state(solution):
            product = _matvec(
                stiffness_scaled, solution, "scaled free conduction product")
            residual = _scaled_relative_residual(product, rhs_scaled)
            return residual, product

        if math.isfinite(relative_residual):
            scaled_residual = [
                _fsum((rhs_scaled[i], -k_u_scaled[i]),
                      "scaled iterative refinement residual")
                for i in range(n_free)]
            correction = _solve_cholesky(lower_scaled, scaled_residual)
            candidate = [
                _fsum((u, d), "iterative refinement update")
                for u, d in zip(u_free, correction)]
            if all(math.isfinite(value) for value in candidate):
                refined_residual, _ = refine_state(candidate)
                if (math.isfinite(refined_residual)
                        and refined_residual < relative_residual):
                    u_free = candidate
                    relative_residual = refined_residual
        if (not math.isfinite(relative_residual)
                or relative_residual > _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"relative residual {relative_residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")
        if not all(math.isfinite(value) for value in u_free):
            raise SolveFailed("non-finite temperature solution")
    else:
        relative_residual = 0.0
        u_free = []

    full_temperatures = [0.0] * n_nodes
    for node in range(n_nodes):
        index = free_map[node]
        if index >= 0:
            full_temperatures[node] = u_free[index]
        else:
            full_temperatures[node] = fixed[node]
    if not all(math.isfinite(value) for value in full_temperatures):
        raise SolveFailed("non-finite nodal temperature")

    internal_terms = [[] for _ in range(n_nodes)]
    for cell, stiffness in records:
        local_temperature = [full_temperatures[node] for node in cell]
        local_force = _matvec(
            stiffness, local_temperature, "element conduction flux")
        for k, node in enumerate(cell):
            internal_terms[node].append(local_force[k])
    internal = [
        _fsum(terms, "assembled internal conduction flux") if terms else 0.0
        for terms in internal_terms]

    reactions = []
    for node in range(n_nodes):
        reaction = _fsum(
            (internal[node], -source[node], -nodal_flux[node]),
            "nodal thermal reaction")
        if not math.isfinite(reaction):
            raise SolveFailed("non-finite nodal thermal reaction")
        reactions.append(reaction)

    sum_reactions = _fsum(reactions, "reaction power balance")
    total_nodal_flux = _fsum(nodal_flux, "nodal flux power balance")
    total_source = _fsum(
        source_pieces, "volumetric source power balance") \
        if source_pieces else 0.0
    energy_balance = _fsum(
        (sum_reactions, total_nodal_flux, total_source),
        "global thermal energy balance")
    magnitude_terms = []
    for value in reactions:
        magnitude_terms.append(abs(value))
    for value in nodal_flux:
        magnitude_terms.append(abs(value))
    for value in source:
        magnitude_terms.append(abs(value))
    magnitude = _fsum(
        magnitude_terms, "global thermal energy balance scale") \
        if magnitude_terms else 0.0
    if abs(energy_balance) > _EQUILIBRIUM_LIMIT * max(1.0, magnitude):
        raise SolveFailed("global thermal energy balance check failed")

    element_fluxes = []
    for element_index, (cell, _stiffness) in enumerate(records):
        dndx_hat, dndy_hat, _det_hat, length_scale = (
            _reference_gradients_scaled(points, cell, 0.0, 0.0, element_index))
        local_temperature = [full_temperatures[node] for node in cell]
        reference = local_temperature[0]
        differences = []
        for value in local_temperature:
            difference = value - reference
            if not math.isfinite(difference):
                raise SolveFailed("temperature difference overflowed f64")
            differences.append(difference)
        grad_x_hat = _fsum(
            (dndx_hat[k] * differences[k] for k in range(4)),
            "scaled temperature x gradient")
        grad_y_hat = _fsum(
            (dndy_hat[k] * differences[k] for k in range(4)),
            "scaled temperature y gradient")
        k_over_l = _divide_scaled(
            conductivity, length_scale, "heat flux conductivity/length scale")
        qx = (0.0 if grad_x_hat == 0.0
              else _mul_factors((-k_over_l, grad_x_hat), "heat flux x"))
        qy = (0.0 if grad_y_hat == 0.0
              else _mul_factors((-k_over_l, grad_y_hat), "heat flux y"))
        if not math.isfinite(qx) or not math.isfinite(qy):
            raise SolveFailed("non-finite element heat flux")
        element_fluxes.append((qx, qy))

    return ThermalQ4Result(
        temperatures_K=tuple(full_temperatures),
        reactions_W=tuple(reactions),
        element_fluxes_W_m2=tuple(element_fluxes),
        relative_residual=relative_residual,
        energy_balance_W=energy_balance,
        thickness_m=thickness,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )


def solve_thermal_transient_q4(
        mesh: MeshQ4,
        *,
        conductivity_W_mK=_UNSET,
        density_kg_m3=_UNSET,
        specific_heat_J_kgK=_UNSET,
        thickness_m: float = 1.0,
        fixed_temperatures=_UNSET,
        initial_temperatures=_UNSET,
        heat_source_W_m3=0.0,
        nodal_fluxes_W=_UNSET,
        dt_s=_UNSET,
        n_steps=_UNSET,
        scheme: str = "backward_euler",
        capacity_formulation: str = "consistent",
        k_W_mK=_UNSET,
        rho_kg_m3=_UNSET,
        cp_J_kgK=_UNSET,
        initial_temperature_K=_UNSET,
        dirichlet_temperatures=_UNSET,
        fixed_temperatures_K=_UNSET,
        initial_temperatures_K=_UNSET,
        nodal_heat_loads_W=_UNSET,
) -> ThermalQ4TransientResult:
    """Solve transient 2D heat conduction on a Q4 mesh.

    The semi-discrete system is ``C T_dot + K T = f`` with consistent or
    row-sum lumped capacity.  ``dt_s > 0`` and ``1 <= n_steps <= 2000``;
    ``scheme`` is ``"backward_euler"`` or ``"crank_nicolson"``.  Step 0 at
    ``t = 0`` is included.  The effective matrix ``C / dt + theta K`` is
    factorised once and reused for every step.  Unified aliases
    ``fixed_temperatures_K``, ``initial_temperatures_K`` and
    ``nodal_heat_loads_W`` are accepted; specifying both a legacy name and
    its alias raises :class:`ModelError`.
    """
    conductivity = _resolve_required_alias(
        conductivity_W_mK, k_W_mK, "conductivity_W_mK", "k_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    density = _resolve_required_alias(
        density_kg_m3, rho_kg_m3, "density_kg_m3", "rho_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    specific_heat = _resolve_required_alias(
        specific_heat_J_kgK, cp_J_kgK,
        "specific_heat_J_kgK", "cp_J_kgK")
    if not specific_heat > 0.0:
        raise ModelError("specific_heat_J_kgK must be greater than zero")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    dt = _number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    n_steps = _integer_in_range(
        n_steps, "n_steps", 1, _MAX_TRANSIENT_STEPS)
    scheme = _string_option(
        scheme, "scheme", ("backward_euler", "crank_nicolson"))
    capacity_formulation = _string_option(
        capacity_formulation, "capacity_formulation",
        ("consistent", "lumped"))
    fixed_temperatures = _resolve_exclusive_alias(
        (), "fixed_temperatures",
        fixed_temperatures=fixed_temperatures,
        fixed_temperatures_K=fixed_temperatures_K,
        dirichlet_temperatures=dirichlet_temperatures)
    initial_temperatures = _resolve_exclusive_alias(
        None, "initial_temperatures",
        initial_temperatures=initial_temperatures,
        initial_temperatures_K=initial_temperatures_K,
        initial_temperature_K=initial_temperature_K)
    nodal_fluxes_W = _resolve_exclusive_alias(
        None, "nodal heat loads",
        nodal_fluxes_W=nodal_fluxes_W,
        nodal_heat_loads_W=nodal_heat_loads_W)

    points, cells = _validate_mesh_q4(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_temperatures_from(fixed_temperatures, n_nodes)
    initial = _initial_temperatures_from(
        initial_temperatures, n_nodes, fixed)
    sources = _heat_sources(heat_source_W_m3, n_elements)
    nodal_flux = _nodal_fluxes_W_from(nodal_fluxes_W, n_nodes)

    conductance = _mul_factors(
        (conductivity, thickness), "conductivity*thickness")
    if conductance < _NORMAL_FLOOR:
        raise SolveFailed(
            "conductivity*thickness is subnormal and cannot be resolved")
    capacity_factor = _mul_factors(
        (thickness, density, specific_heat), "thickness*density*cp")
    if capacity_factor < _NORMAL_FLOOR:
        raise SolveFailed(
            "capacity thickness*density*cp is subnormal and cannot be "
            "resolved")

    free_map = [-1] * n_nodes
    free_nodes = []
    for node in range(n_nodes):
        if node in fixed:
            continue
        free_map[node] = len(free_nodes)
        free_nodes.append(node)
    n_free = len(free_nodes)
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python thermal Q4 "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")

    source_terms = [[] for _ in range(n_nodes)]
    stiffness_terms = [[None] * n_free for _ in range(n_free)]
    capacity_terms = [[None] * n_free for _ in range(n_free)]
    rhs_terms = [[] for _ in range(n_free)]
    kc_terms = [[] for _ in range(n_free)]

    for element_index, cell in enumerate(cells):
        length_scale, gauss, shape_area, _unit_area = _element_geometry(
            points, cell, element_index)
        stiffness = _element_stiffness(
            gauss, conductance, element_index)
        capacity = _element_capacity(
            gauss, length_scale, capacity_factor,
            capacity_formulation, element_index)
        source = sources[element_index]
        if source != 0.0:
            scale = _mul_factors(
                (thickness, source, length_scale, length_scale),
                f"element {element_index} source scale")
            for i in range(4):
                value = _mul_factors(
                    (scale, shape_area[i]),
                    f"element {element_index} source")
                source_terms[cell[i]].append(value)
        local_free = [free_map[node] for node in cell]
        for i in range(4):
            gi = local_free[i]
            if gi < 0:
                continue
            for j in range(4):
                gj = local_free[j]
                kval = stiffness[i][j]
                cval = capacity[i][j]
                if gj >= 0:
                    bucket = stiffness_terms[gi][gj]
                    if bucket is None:
                        stiffness_terms[gi][gj] = [kval]
                    else:
                        bucket.append(kval)
                    bucket = capacity_terms[gi][gj]
                    if bucket is None:
                        capacity_terms[gi][gj] = [cval]
                    else:
                        bucket.append(cval)
                else:
                    prescribed = fixed[cell[j]]
                    if prescribed != 0.0:
                        kc_terms[gi].append(_product_checked(
                            kval, prescribed,
                            "prescribed transient stiffness contribution"))

    source = [
        _fsum(terms, "assembled volumetric source") if terms else 0.0
        for terms in source_terms
    ]
    external = [
        _fsum((source[node], nodal_flux[node]), "assembled external heat")
        for node in range(n_nodes)]
    for node in free_nodes:
        rhs_terms[free_map[node]].append(external[node])

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    capacity = [[0.0] * n_free for _ in range(n_free)]
    for i in range(n_free):
        for j in range(n_free):
            k_bucket = stiffness_terms[i][j]
            c_bucket = capacity_terms[i][j]
            if k_bucket is not None:
                stiffness[i][j] = _fsum(
                    k_bucket, "assembled free stiffness")
            if c_bucket is not None:
                capacity[i][j] = _fsum(
                    c_bucket, "assembled free capacity")
    rhs_external = [
        _fsum(terms, "assembled free load") if terms else 0.0
        for terms in rhs_terms]
    kc = [
        _fsum(terms, "prescribed stiffness coupling") if terms else 0.0
        for terms in kc_terms]
    for matrix, label in ((stiffness, "stiffness matrix"),
                          (capacity, "capacity matrix")):
        if not all(math.isfinite(value) for row in matrix for value in row):
            raise SolveFailed(f"assembled {label} is not finite")
    if (not all(math.isfinite(value) for value in rhs_external)
            or not all(math.isfinite(value) for value in kc)):
        raise SolveFailed("assembled transient load or coupling is not finite")

    theta = 1.0 if scheme == "backward_euler" else 0.5
    one_minus_theta = 1.0 - theta

    if n_free > 0:
        capacity_dt = [[0.0] * n_free for _ in range(n_free)]
        for i in range(n_free):
            for j in range(n_free):
                value = capacity[i][j]
                if value != 0.0:
                    capacity_dt[i][j] = _divide_scaled(
                        value, dt, "capacity time derivative")

        effective = [[0.0] * n_free for _ in range(n_free)]
        previous = [[0.0] * n_free for _ in range(n_free)]
        for i in range(n_free):
            for j in range(n_free):
                k_value = stiffness[i][j]
                c_dt = capacity_dt[i][j]
                effective_value = _fsum(
                    (c_dt, theta * k_value),
                    "effective transient matrix entry")
                previous_value = _fsum(
                    (c_dt, -one_minus_theta * k_value),
                    "previous-step matrix entry")
                if (not math.isfinite(effective_value)
                        or not math.isfinite(previous_value)):
                    raise SolveFailed(
                        "effective transient matrix is not finite")
                effective[i][j] = effective_value
                previous[i][j] = previous_value
        constant_rhs = []
        for i in range(n_free):
            # Prescribed temperatures are constant in time: the capacity
            # coupling C_fc/dt * T_c cancels between the two time levels and
            # only the stiffness coupling -K_fc * T_c remains.
            value = _fsum(
                (-kc[i], rhs_external[i]),
                "transient constant right-hand side")
            if not math.isfinite(value):
                raise SolveFailed(
                    "transient constant right-hand side is not finite")
            constant_rhs.append(value)

        a_scale = max(abs(effective[i][i]) for i in range(n_free))
        if not math.isfinite(a_scale) or not a_scale > 0.0:
            raise ModelError(
                "effective transient matrix is degenerate; check capacity "
                "and Dirichlet temperatures")
        effective_scaled = []
        for row in effective:
            scaled_row = []
            for value in row:
                scaled = value / a_scale
                if not math.isfinite(scaled):
                    raise SolveFailed(
                        "normalized effective transient matrix is not finite")
                scaled_row.append(scaled)
            effective_scaled.append(scaled_row)
        lower_scaled = _cholesky(
            effective_scaled, "effective transient matrix")
        if min(lower_scaled[i][i] * lower_scaled[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "effective transient matrix is numerically semi-definite; "
                "check capacity and Dirichlet temperatures")
        previous_scaled = []
        for row in previous:
            scaled_row = []
            for value in row:
                scaled = value / a_scale
                if not math.isfinite(scaled):
                    raise SolveFailed(
                        "normalized previous-step transient matrix is not "
                        "finite")
                scaled_row.append(scaled)
            previous_scaled.append(scaled_row)
        constant_rhs_scaled = []
        for value in constant_rhs:
            scaled = value / a_scale
            if not math.isfinite(scaled):
                raise SolveFailed(
                    "normalized transient constant right-hand side is not "
                    "finite")
            constant_rhs_scaled.append(scaled)
    else:
        previous_scaled = []
        constant_rhs_scaled = []
        effective_scaled = []
        a_scale = 1.0
        lower_scaled = []

    full_temperatures = list(initial)
    for node in range(n_nodes):
        if free_map[node] < 0:
            full_temperatures[node] = fixed[node]

    def make_step(index, time_s, temperatures, residual):
        minimum = min(temperatures)
        maximum = max(temperatures)
        if not (math.isfinite(minimum) and math.isfinite(maximum)
                and math.isfinite(residual)):
            raise SolveFailed("non-finite transient temperature or residual")
        if not math.isfinite(time_s):
            raise SolveFailed("transient time overflowed f64")
        return ThermalQ4TransientStep(
            step=index,
            time_s=time_s,
            temperatures_K=tuple(temperatures),
            min_temperature_K=minimum,
            max_temperature_K=maximum,
            relative_residual=residual,
        )

    def solve_step(rhs_scaled):
        candidate = _solve_cholesky(lower_scaled, rhs_scaled)
        if not all(math.isfinite(value) for value in candidate):
            raise SolveFailed("non-finite transient temperature solution")
        product_scaled = _matvec(
            effective_scaled, candidate,
            "scaled effective transient matrix product")
        residual = _scaled_relative_residual(product_scaled, rhs_scaled)
        if math.isfinite(residual) and residual > 1e-13:
            correction_scaled = [
                _fsum((rhs_scaled[i], -product_scaled[i]),
                      "scaled transient iterative refinement residual")
                for i in range(n_free)]
            correction = _solve_cholesky(lower_scaled, correction_scaled)
            refined = [
                _fsum((a, b), "transient iterative refinement update")
                for a, b in zip(candidate, correction)]
            if all(math.isfinite(value) for value in refined):
                refined_product = _matvec(
                    effective_scaled, refined,
                    "scaled effective transient matrix product")
                refined_residual = _scaled_relative_residual(
                    refined_product, rhs_scaled)
                if (math.isfinite(refined_residual)
                        and refined_residual < residual):
                    candidate = refined
                    residual = refined_residual
        if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"transient relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")
        return candidate, residual

    steps = [make_step(0, 0.0, full_temperatures, 0.0)]
    free_previous = [full_temperatures[node] for node in free_nodes]
    for step_index in range(1, n_steps + 1):
        time_s = _product_checked(
            float(step_index), dt, "transient time")
        if not math.isfinite(time_s):
            raise SolveFailed("transient time overflowed f64")
        if n_free > 0:
            previous_product = _matvec(
                previous_scaled, free_previous,
                "scaled previous-step matrix product")
            rhs_scaled = []
            for i in range(n_free):
                value = _fsum(
                    (previous_product[i], constant_rhs_scaled[i]),
                    "scaled transient step right-hand side")
                if not math.isfinite(value):
                    raise SolveFailed(
                        "scaled transient step right-hand side is not finite")
                rhs_scaled.append(value)
            free_next, residual = solve_step(rhs_scaled)
            free_previous = free_next
            full_temperatures = [0.0] * n_nodes
            for node in range(n_nodes):
                index = free_map[node]
                if index >= 0:
                    full_temperatures[node] = free_next[index]
                else:
                    full_temperatures[node] = fixed[node]
        else:
            residual = 0.0
            full_temperatures = [fixed[node] for node in range(n_nodes)]
        if not all(math.isfinite(value) for value in full_temperatures):
            raise SolveFailed("non-finite transient nodal temperature")
        steps.append(make_step(
            step_index, time_s, full_temperatures, residual))

    return ThermalQ4TransientResult(
        steps=tuple(steps),
        dt_s=dt,
        scheme=scheme,
        capacity_formulation=capacity_formulation,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )
