"""Steady and transient 2D heat conduction on quadratic Q8 quadrilaterals.

The module is a pure-standard-library dense finite element solver for scalar
heat conduction on conforming 8-node quadratic serendipity quadrilateral
meshes (``VTK_QUADRATIC_QUAD = 23``).  It supports:

* steady conduction with Dirichlet temperatures, uniform or per-element
  volumetric heat sources and nodal heat inflows;
* implicit transient conduction with backward Euler and Crank-Nicolson time
  integration and consistent or HRZ-lumped capacity;
* standard 3x3 Gauss-Legendre integration of the conductivity and consistent
  capacity matrices (exact on affine/parallelogram Q8 elements), consistent
  volumetric source vectors, centroid heat fluxes ``q = -k grad T`` and nodal
  support reactions.

Every element Jacobian determinant is certified strictly positive everywhere
on the reference square with the bicubic Bernstein bounds check reused from
:mod:`catory.q8`, so locally inverted curved Q8 elements are rejected.
Element matrices combine their scale factors through ``frexp``/``ldexp``.
Reduced steady and transient systems are normalised before Cholesky with full
entry-wise subnormal checks, and right-hand sides are assembled from
normalised coupling matrices so uniform temperatures at tiny scales (for
example ``k = rho = 1e-170`` and ``T = 1e-170``) are preserved.  Centroid
heat fluxes normalise temperature differences before forming gradients and
combine conductivity, temperature scale and inverse length scale through
``frexp``/``ldexp``.  Input meshes are never modified.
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
from .q8 import (
    MeshQ8,
    _GAUSS_QUADRATURE,
    _HORIZONTAL_MIDS,
    _VERTEX_SIGNS,
    _VERTICAL_MIDS,
    _certify_q8_jacobian_positive,
    _reference_gradients_scaled,
    _validate_mesh_q8,
    q4_to_q8,
)

DENSE_NODE_LIMIT = 300
VTK_QUADRATIC_QUAD = 23
MAX_STEPS = 2000
_RESIDUAL_LIMIT = 1e-10
_HEAT_BALANCE_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_MAX_COUNTER = 10**9
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

_SCHEMES = ("backward_euler", "crank_nicolson")
_CAPACITY_FORMULATIONS = ("consistent", "lumped")
_NORMAL_MIN = sys.float_info.min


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


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def _json_number(value, name):
    """Validate a finite JSON-compatible number without echoing huge input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"{name} must be a finite number")
    if isinstance(value, int) and abs(value) > _MAX_COUNTER:
        raise ModelError(f"{name} integer exceeds 10**9")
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
        raise SolveFailed(f"{label} underflowed or overflowed f64")
    return value


def _product_checked(left, right, label):
    if left == 0.0 or right == 0.0:
        return 0.0
    result = left * right
    if not math.isfinite(result):
        raise SolveFailed(f"{label} overflowed f64")
    if (result == 0.0
            and abs(left) >= _NORMAL_MIN and abs(right) >= _NORMAL_MIN):
        raise SolveFailed(f"{label} underflowed f64")
    return result


def _factor_product(items, label):
    """Combine ``value**power`` positive factors into mantissa and exponent."""
    mantissa = 1.0
    exponent = 0
    for value, power in items:
        if not math.isfinite(value) or not value > 0.0:
            raise SolveFailed(f"{label} has a non-positive scale factor")
        fm, fe = math.frexp(value)
        if fm == 0.0:
            raise SolveFailed(f"{label} has a zero scale factor")
        try:
            mantissa *= fm ** power
        except OverflowError:
            raise SolveFailed(f"{label} overflows f64") from None
        exponent += fe * power
    if not math.isfinite(mantissa) or mantissa == 0.0:
        raise SolveFailed(f"{label} overflows or underflows f64")
    nm, ne = math.frexp(mantissa)
    return nm, exponent + ne


def _signed_factor_product(items, label):
    """Combine signed factors into mantissa and exponent with range checks."""
    mantissa = 1.0
    exponent = 0
    for value, power in items:
        if not math.isfinite(value) or value == 0.0:
            raise SolveFailed(f"{label} has a zero or non-finite scale factor")
        fm, fe = math.frexp(value)
        try:
            mantissa *= fm ** power
        except OverflowError:
            raise SolveFailed(f"{label} overflows f64") from None
        exponent += fe * power
    if not math.isfinite(mantissa) or mantissa == 0.0:
        raise SolveFailed(f"{label} overflows or underflows f64")
    nm, ne = math.frexp(mantissa)
    return nm, exponent + ne


def _scaled_entry(value, factor_m, factor_e, label):
    if value == 0.0:
        return 0.0
    vm, ve = math.frexp(value)
    try:
        scaled = math.ldexp(vm * factor_m, ve + factor_e)
    except OverflowError:
        raise SolveFailed(f"{label} overflows f64") from None
    if not math.isfinite(scaled):
        raise SolveFailed(f"{label} is not finite")
    if scaled == 0.0:
        raise SolveFailed(f"{label} underflowed f64")
    if abs(scaled) < _NORMAL_MIN:
        raise SolveFailed(f"{label} entry is subnormal")
    return scaled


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
    if result == 0.0 or abs(result) < _NORMAL_MIN:
        raise SolveFailed(f"{label} underflowed to subnormal precision")
    return result


def _normalize_value(value, scale, label):
    if value == 0.0:
        return 0.0
    if not math.isfinite(scale) or not scale > 0.0:
        raise SolveFailed(f"{label} scale is not finite and positive")
    result = value / scale
    if not math.isfinite(result):
        raise SolveFailed(f"{label} is not finite")
    if result == 0.0 or abs(result) < _NORMAL_MIN:
        raise SolveFailed(f"{label} underflowed to subnormal precision")
    return result


def _normalized_matrix(matrix, scale, label):
    if not math.isfinite(scale) or not scale > 0.0:
        raise ModelError(f"{label} is degenerate")
    if scale < _NORMAL_MIN:
        raise SolveFailed(f"{label} scale underflowed to subnormal precision")
    n = len(matrix)
    normalized = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = matrix[i]
        target = normalized[i]
        for j in range(n):
            value = row[j]
            if not math.isfinite(value):
                raise SolveFailed(f"assembled {label} has non-finite entries")
            if value == 0.0:
                target[j] = 0.0
                continue
            scaled = value / scale
            if not math.isfinite(scaled):
                raise SolveFailed(f"normalized {label} is not finite")
            if scaled == 0.0 or abs(scaled) < _NORMAL_MIN:
                raise SolveFailed(
                    f"normalized {label} entry ({i}, {j}) underflowed to "
                    "subnormal precision before Cholesky")
            target[j] = scaled
    return normalized


def _shape_functions(xi, eta):
    """Serendipity Q8 shape functions in VTK node order."""
    shape = [0.0] * 8
    for k, (sx, sy) in enumerate(_VERTEX_SIGNS):
        shape[k] = (
            0.25 * (1.0 + sx * xi) * (1.0 + sy * eta)
            * (sx * xi + sy * eta - 1.0))
    for k, sy in _HORIZONTAL_MIDS:
        shape[k] = 0.5 * (1.0 - xi * xi) * (1.0 + sy * eta)
    for k, sx in _VERTICAL_MIDS:
        shape[k] = 0.5 * (1.0 + sx * xi) * (1.0 - eta * eta)
    return tuple(shape)


def _string_option(value, name, allowed):
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(repr(item) for item in allowed)
        raise ModelError(f"{name} must be one of {choices}")
    return value


def _validate_counter(value, name):
    if type(value) is not int or not 0 <= value <= _MAX_COUNTER:
        raise ModelError(
            f"{name} must be a non-negative integer no larger than 10**9")


def _validate_counter_positive(value, name, high=_MAX_COUNTER):
    if type(value) is not int or not 1 <= value <= high:
        raise ModelError(
            f"{name} must be a positive integer no larger than {high}")


def _validate_scalar_array(values, count, name):
    if not isinstance(values, (tuple, list)):
        raise ModelError(f"invalid {name} storage")
    if len(values) != count:
        raise ModelError(f"{name} length does not match {count}")
    return tuple(_json_number(value, name) for value in values)


def _validate_flux_array(rows, count):
    if not isinstance(rows, (tuple, list)):
        raise ModelError("invalid element_fluxes_W_m2 storage")
    if len(rows) != count:
        raise ModelError(
            "element_fluxes_W_m2 length does not match n_elements")
    clean = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ModelError("element flux rows must have 2 components")
        clean.append((
            _json_number(row[0], "element heat flux"),
            _json_number(row[1], "element heat flux")))
    return tuple(clean)


def _validate_result(result):
    if not isinstance(result, ThermalQ8Result):
        raise ModelError("invalid Q8 thermal result object")
    for name in ("n_nodes", "n_elements", "n_free_nodes"):
        _validate_counter(getattr(result, name), name)
    if result.n_free_nodes > result.n_nodes:
        raise ModelError("n_free_nodes must not exceed n_nodes")
    thickness = _json_number(result.thickness_m, "thickness_m")
    conductivity = _json_number(result.conductivity_W_mK, "conductivity_W_mK")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    temperatures = _validate_scalar_array(
        result.temperatures_K, result.n_nodes, "temperatures_K")
    reactions = _validate_scalar_array(
        result.nodal_heat_reactions_W, result.n_nodes,
        "nodal_heat_reactions_W")
    fluxes = _validate_flux_array(
        result.element_fluxes_W_m2, result.n_elements)
    heat_error = _json_number(
        result.heat_balance_error_W, "heat_balance_error_W")
    residual = _json_number(result.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    return (
        temperatures, reactions, fluxes, thickness, conductivity,
        heat_error, residual)


def _validate_step(step, n_nodes=None, n_elements=None):
    if not isinstance(step, ThermalQ8TransientStep):
        raise ModelError("invalid Q8 thermal transient step object")
    _validate_counter(step.step_index, "step_index")
    time_s = _json_number(step.time_s, "time_s")
    if time_s < 0.0:
        raise ModelError("time_s must be non-negative")
    temperatures = step.temperatures_K
    if not isinstance(temperatures, (tuple, list)):
        raise ModelError("invalid temperatures_K storage")
    if n_nodes is not None and len(temperatures) != n_nodes:
        raise ModelError("temperatures_K length does not match n_nodes")
    if not temperatures:
        raise ModelError("temperatures_K must not be empty")
    clean_temperatures = tuple(
        _json_number(value, "temperatures_K") for value in temperatures)
    if n_elements is None:
        n_elements = len(step.element_fluxes_W_m2) \
            if isinstance(step.element_fluxes_W_m2, (tuple, list)) else 0
    clean_fluxes = _validate_flux_array(
        step.element_fluxes_W_m2, n_elements)
    residual = _json_number(step.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    return clean_temperatures, clean_fluxes, time_s, residual


def _validate_transient_result(result):
    if not isinstance(result, ThermalQ8TransientResult):
        raise ModelError("invalid Q8 thermal transient result object")
    if (not isinstance(result.capacity_formulation, str)
            or result.capacity_formulation not in _CAPACITY_FORMULATIONS):
        raise ModelError(
            "capacity_formulation must be 'consistent' or 'lumped'")
    if (not isinstance(result.scheme, str)
            or result.scheme not in _SCHEMES):
        raise ModelError(
            "scheme must be 'backward_euler' or 'crank_nicolson'")
    for name in ("n_nodes", "n_elements", "n_free_nodes"):
        _validate_counter(getattr(result, name), name)
    if result.n_free_nodes > result.n_nodes:
        raise ModelError("n_free_nodes must not exceed n_nodes")
    _validate_counter_positive(result.n_steps, "n_steps", MAX_STEPS)
    thickness = _json_number(result.thickness_m, "thickness_m")
    conductivity = _json_number(result.conductivity_W_mK, "conductivity_W_mK")
    density = _json_number(result.density_kg_m3, "density_kg_m3")
    specific_heat = _json_number(
        result.specific_heat_J_kgK, "specific_heat_J_kgK")
    dt = _json_number(result.dt_s, "dt_s")
    for name, value in (
            ("thickness_m", thickness),
            ("conductivity_W_mK", conductivity),
            ("density_kg_m3", density),
            ("specific_heat_J_kgK", specific_heat),
            ("dt_s", dt)):
        if not value > 0.0:
            raise ModelError(f"{name} must be greater than zero")
    max_residual = _json_number(
        result.max_relative_residual, "max_relative_residual")
    if max_residual < 0.0:
        raise ModelError("max_relative_residual must be non-negative")
    steps = result.steps
    if not isinstance(steps, (tuple, list)) or not steps:
        raise ModelError("invalid transient steps storage")
    if len(steps) != result.n_steps + 1:
        raise ModelError("transient steps count does not match n_steps")
    clean_steps = []
    previous_time = -1.0
    for index, step in enumerate(steps):
        temperatures, fluxes, time_s, residual = _validate_step(
            step, result.n_nodes, result.n_elements)
        if step.step_index != index:
            raise ModelError("transient steps must be numbered consecutively")
        if time_s < previous_time:
            raise ModelError("transient step times must be non-decreasing")
        previous_time = time_s
        clean_steps.append((step, temperatures, fluxes, time_s, residual))
    return clean_steps


def _canonical_path(raw):
    abs_path = os.path.abspath(raw)
    if abs_path.startswith("//"):
        abs_path = "/" + abs_path.lstrip("/")
    return Path(abs_path).resolve(strict=False)


def _prepare_vtu_target(path):
    try:
        raw_path = os.fspath(path)
    except (TypeError, ValueError):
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
    normalized = _canonical_path(raw_path)
    lock = _canonical_path(os.fspath(_HEAVY_LOCK))
    if normalized == lock or lock in normalized.parents:
        raise ModelError(
            "refusing to write VTU over the heavy lock "
            "/tmp/catory-heavy.lock")
    if target.is_symlink() or any(
            parent.is_symlink() for parent in target.parents):
        raise ModelError("refusing to write VTU through a symbolic link")
    parent_dir = target.parent
    try:
        parent_stat = os.lstat(parent_dir)
    except OSError:
        raise ModelError("VTU parent directory does not exist") from None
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
        try:
            if lock.exists() and os.path.samefile(target, lock):
                raise ModelError(
                    "refusing to write VTU over the heavy lock "
                    "/tmp/catory-heavy.lock")
        except OSError:
            pass
    return target, parent_dir


def _write_vtu(mesh, path, temperatures, reactions, fluxes):
    if not isinstance(mesh, MeshQ8):
        raise ModelError("mesh must be a catory.MeshQ8")
    points, cells = _validate_mesh_q8(mesh)
    if len(points) != len(temperatures) or len(cells) != len(fluxes):
        raise ModelError("mesh size does not match the thermal result")
    if reactions is not None and len(points) != len(reactions):
        raise ModelError("thermal reaction array does not match mesh counts")
    target, parent_dir = _prepare_vtu_target(path)

    point_data = [("temperature_K", [(value,) for value in temperatures])]
    if reactions is not None:
        point_data.append(("reaction_W", [(value,) for value in reactions]))
    cell_data = [
        ("heat_flux_W_m2", [(qx, qy) for qx, qy in fluxes]),
    ]
    root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                      byte_order="LittleEndian")
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(
        grid, "Piece", NumberOfPoints=str(len(points)),
        NumberOfCells=str(len(cells)))
    point_parent = ET.SubElement(piece, "PointData")
    for name, rows in point_data:
        array = ET.SubElement(
            point_parent, "DataArray",
            {"type": "Float64", "Name": name, "format": "ascii"})
        array.text = "\n" + "\n".join(
            " ".join(map(repr, row)) for row in rows) + "\n"
    cell_parent = ET.SubElement(piece, "CellData")
    flux_array = ET.SubElement(
        cell_parent, "DataArray",
        {"type": "Float64", "Name": "heat_flux_W_m2",
         "NumberOfComponents": "2", "ComponentName0": "X",
         "ComponentName1": "Y", "format": "ascii"})
    flux_array.text = "\n" + "\n".join(
        " ".join(map(repr, row)) for row in cell_data[0][1]) + "\n"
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
        str(8 * (i + 1)) for i in range(len(cells))) + "\n"
    types = ET.SubElement(
        cell_arrays, "DataArray",
        {"type": "UInt8", "Name": "types", "format": "ascii"})
    types.text = "\n" + "\n".join(
        str(VTK_QUADRATIC_QUAD) for _ in cells) + "\n"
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
    except OSError:
        raise ModelError("could not write the VTU file") from None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@dataclass(frozen=True)
class ThermalQ8Result:
    """Result of a steady 2D Q8 heat conduction analysis."""

    n_nodes: int
    n_elements: int
    n_free_nodes: int
    thickness_m: float
    conductivity_W_mK: float
    temperatures_K: tuple[float, ...]
    nodal_heat_reactions_W: tuple[float, ...]
    element_fluxes_W_m2: tuple[tuple[float, float], ...]
    heat_balance_error_W: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        (
            temperatures, reactions, fluxes, thickness, conductivity,
            heat_error, residual) = _validate_result(self)
        return {
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_nodes": self.n_free_nodes,
            "thickness_m": thickness,
            "conductivity_W_mK": conductivity,
            "temperatures_K": list(temperatures),
            "nodal_heat_reactions_W": list(reactions),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "heat_balance_error_W": heat_error,
            "relative_residual": residual,
        }

    def write_vtu(self, mesh, path):
        """Write temperature, reactions and centroid flux as VTK XML.

        Cells use VTK type 23 (VTK_QUADRATIC_QUAD).  Symbolic links on the
        target path or any of its parent directories, non-regular targets,
        control characters in the path and the shared heavy lock
        ``/tmp/catory-heavy.lock`` (including ``//`` aliases) are refused.
        The file is written atomically through a temporary file in the target
        directory followed by ``os.replace``.
        """
        (
            temperatures, reactions, fluxes, _thickness, _conductivity,
            _heat_error, _residual) = _validate_result(self)
        if not isinstance(mesh, MeshQ8):
            raise ModelError("mesh must be a catory.MeshQ8")
        points, cells = _validate_mesh_q8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the Q8 thermal result")
        _write_vtu(mesh, path, temperatures, reactions, fluxes)


@dataclass(frozen=True)
class ThermalQ8TransientStep:
    """One transient Q8 temperature field, including step 0 at ``t = 0``."""

    step_index: int
    time_s: float
    temperatures_K: tuple[float, ...]
    element_fluxes_W_m2: tuple[tuple[float, float], ...]
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        temperatures, fluxes, time_s, residual = _validate_step(self)
        return {
            "step_index": self.step_index,
            "time_s": time_s,
            "temperatures_K": list(temperatures),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "relative_residual": residual,
        }

    def write_vtu(self, mesh, path):
        """Write this transient temperature field as VTK XML (type 23)."""
        temperatures, fluxes, _time_s, _residual = _validate_step(self)
        if not isinstance(mesh, MeshQ8):
            raise ModelError("mesh must be a catory.MeshQ8")
        points, cells = _validate_mesh_q8(mesh)
        if len(points) != len(temperatures) or len(cells) != len(fluxes):
            raise ModelError("mesh size does not match the transient step")
        _write_vtu(mesh, path, temperatures, None, fluxes)


@dataclass(frozen=True)
class ThermalQ8TransientResult:
    """Result of a transient 2D Q8 heat conduction analysis."""

    n_nodes: int
    n_elements: int
    n_free_nodes: int
    thickness_m: float
    conductivity_W_mK: float
    density_kg_m3: float
    specific_heat_J_kgK: float
    capacity_formulation: str
    scheme: str
    dt_s: float
    n_steps: int
    max_relative_residual: float
    steps: tuple[ThermalQ8TransientStep, ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        clean_steps = _validate_transient_result(self)
        return {
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_nodes": self.n_free_nodes,
            "thickness_m": self.thickness_m,
            "conductivity_W_mK": self.conductivity_W_mK,
            "density_kg_m3": self.density_kg_m3,
            "specific_heat_J_kgK": self.specific_heat_J_kgK,
            "capacity_formulation": self.capacity_formulation,
            "scheme": self.scheme,
            "dt_s": self.dt_s,
            "n_steps": self.n_steps,
            "max_relative_residual": self.max_relative_residual,
            "steps": [step.to_dict() for step, *_ in clean_steps],
        }

    def write_vtu(self, mesh, path):
        """Write the final transient temperature field as VTK XML (type 23)."""
        clean_steps = _validate_transient_result(self)
        if not isinstance(mesh, MeshQ8):
            raise ModelError("mesh must be a catory.MeshQ8")
        points, cells = _validate_mesh_q8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the Q8 thermal result")
        _step, temperatures, fluxes, _time_s, _residual = clean_steps[-1]
        _write_vtu(mesh, path, temperatures, None, fluxes)


def _element_geometry(points, cell, element_index):
    """Certify positive Jacobian everywhere on Q8 and retain 9 Gauss points."""
    _certify_q8_jacobian_positive(points, cell, element_index)
    gauss = []
    length_scale = None
    for xi, eta, weight in _GAUSS_QUADRATURE:
        dndx, dndy, det_hat, scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        if length_scale is None:
            length_scale = scale
        shape = _shape_functions(xi, eta)
        gauss.append((shape, dndx, dndy, det_hat, weight))
    if (length_scale is None or not math.isfinite(length_scale)
            or not length_scale > 0.0):
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    gauss = tuple(gauss)
    area_hat = _fsum(
        (weight * det_hat
         for _shape, _dx, _dy, det_hat, weight in gauss),
        f"element {element_index} quadrature area")
    if not area_hat > 0.0:
        raise SolveFailed(
            f"element {element_index} has a non-positive quadrature area")
    shape_integrals = []
    for k in range(8):
        value = _fsum(
            (weight * det_hat * shape[k]
             for shape, _dx, _dy, det_hat, weight in gauss),
            f"element {element_index} shape integral")
        if not math.isfinite(value):
            raise SolveFailed(
                f"element {element_index} shape integral is not finite")
        shape_integrals.append(value)
    centroid_x, centroid_y, _det_c, _scale_c = _reference_gradients_scaled(
        points, cell, 0.0, 0.0, element_index)
    return (
        length_scale,
        gauss,
        area_hat,
        tuple(shape_integrals),
        (centroid_x, centroid_y),
    )


def _element_stiffness(gauss, conductivity, thickness, element_index):
    label = f"element {element_index} thermal stiffness"
    factor_m, factor_e = _factor_product(
        ((conductivity, 1), (thickness, 1)), label)
    stiffness = [[0.0] * 8 for _ in range(8)]
    max_entry = 0.0
    for a in range(8):
        for b in range(a, 8):
            terms = []
            for _shape, dndx, dndy, det_hat, weight in gauss:
                try:
                    x_part = (det_hat * dndx[a]) * dndx[b]
                    y_part = (det_hat * dndy[a]) * dndy[b]
                    terms.append(weight * (x_part + y_part))
                except OverflowError:
                    raise SolveFailed(f"{label} overflows f64") from None
            unit = _fsum(terms, label)
            scaled = _scaled_entry(unit, factor_m, factor_e, label)
            stiffness[a][b] = scaled
            stiffness[b][a] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(f"{label} is subnormal or zero")
    for a in range(8):
        if not stiffness[a][a] > 0.0 or not math.isfinite(stiffness[a][a]):
            raise SolveFailed(f"{label} diagonal is not positive")
    return stiffness


def _element_capacity(gauss, area_hat, length_scale, density, specific_heat,
                      thickness, formulation, element_index):
    label = f"element {element_index} thermal capacity"
    integral = [[0.0] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(a, 8):
            value = _fsum(
                (weight * det_hat * shape[a] * shape[b]
                 for shape, _dx, _dy, det_hat, weight in gauss), label)
            if a == b and not value > 0.0:
                raise SolveFailed(
                    f"{label} has a non-positive mass integral")
            integral[a][b] = value
            integral[b][a] = value
    factor_m, factor_e = _factor_product(
        ((density, 1), (specific_heat, 1), (thickness, 1),
         (length_scale, 2)), label)
    capacity = [[0.0] * 8 for _ in range(8)]
    max_entry = 0.0
    if formulation == "consistent":
        for a in range(8):
            for b in range(a, 8):
                scaled = _scaled_entry(
                    integral[a][b], factor_m, factor_e, label)
                if a == b and not scaled > 0.0:
                    raise SolveFailed(f"{label} diagonal is not positive")
                capacity[a][b] = scaled
                capacity[b][a] = scaled
                magnitude = abs(scaled)
                if magnitude > max_entry:
                    max_entry = magnitude
    else:
        diagonal = [integral[a][a] for a in range(8)]
        diag_sum = _fsum(diagonal, label)
        if not math.isfinite(diag_sum) or not diag_sum > 0.0:
            raise SolveFailed(f"{label} has a degenerate HRZ diagonal")
        for a in range(8):
            ratio = diagonal[a] / diag_sum
            if not math.isfinite(ratio) or not ratio > 0.0:
                raise SolveFailed(f"{label} has a non-positive HRZ ratio")
            weight = area_hat * ratio
            if not math.isfinite(weight) or not weight > 0.0:
                raise SolveFailed(
                    f"{label} has a non-positive HRZ nodal capacity")
            scaled = _scaled_entry(weight, factor_m, factor_e, label)
            if not scaled > 0.0:
                raise SolveFailed(
                    f"{label} lumped diagonal is not strictly positive")
            capacity[a][a] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(f"{label} is subnormal or zero")
    return capacity


def _element_source(shape_integrals, area_hat, length_scale, source,
                    thickness, element_index):
    label = f"element {element_index} volumetric heat source"
    if source == 0.0:
        return [0.0] * 8, 0.0
    factor_m, factor_e = _signed_factor_product(
        ((source, 1), (thickness, 1), (length_scale, 2)), label)
    vector = [
        _scaled_entry(value, factor_m, factor_e, label)
        for value in shape_integrals]
    total = _scaled_entry(area_hat, factor_m, factor_e, label)
    return vector, total


def _parse_fixed_temperatures(raw, n_nodes):
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_temperatures_K must be a mapping or an iterable of "
            "(node, temperature) pairs")
    fixed = {}

    def add(node_value, temperature_value):
        node = _index_value(node_value, n_nodes, "node")
        temperature = _number(temperature_value, "fixed temperature")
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
            "fixed_temperatures_K must be a mapping or an iterable of "
            "(node, temperature) pairs") from None
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError("invalid fixed_temperatures_K entry")
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ModelError(
                    "fixed_temperatures_K pairs must be "
                    "(node, temperature)")
            add(entry[0], entry[1])
        else:
            add(entry, 0.0)
    return fixed


def _parse_initial_temperatures(raw, n_nodes, fixed):
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "initial_temperatures_K must be a number, a mapping, or a "
            "sequence of nodal temperatures")
    if isinstance(raw, Mapping):
        values = [0.0] * n_nodes
        for key, value in raw.items():
            node = _index_value(key, n_nodes, "node")
            values[node] = _number(value, "initial temperature")
    elif isinstance(raw, (int, float)):
        temperature = _number(raw, "initial temperature")
        values = [temperature] * n_nodes
    else:
        try:
            items = list(raw)
        except TypeError:
            raise ModelError(
                "initial_temperatures_K must be a number, a mapping, or a "
                "sequence of nodal temperatures") from None
        if len(items) != n_nodes:
            raise ModelError(
                "initial_temperatures_K length does not match n_nodes")
        values = [
            _number(value, "initial temperature") for value in items]
    for node, temperature in fixed.items():
        values[node] = temperature
    for value in values:
        if not math.isfinite(value):
            raise SolveFailed("non-finite initial temperature")
    return values


def _parse_heat_sources(raw, n_elements):
    if raw is None:
        return [0.0] * n_elements
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "heat_source_W_m3 must be a number, a mapping or a sequence")
    if isinstance(raw, Mapping):
        values = [0.0] * n_elements
        for key, value in raw.items():
            element = _index_value(key, n_elements, "element")
            source = _number(value, "heat_source_W_m3")
            if source != 0.0 and abs(source) < _NORMAL_MIN:
                raise SolveFailed(
                    "heat_source_W_m3 is subnormal and cannot be resolved")
            values[element] = source
        return values
    if isinstance(raw, (int, float)):
        source = _number(raw, "heat_source_W_m3")
        if source != 0.0 and abs(source) < _NORMAL_MIN:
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
        if source != 0.0 and abs(source) < _NORMAL_MIN:
            raise SolveFailed(
                "heat_source_W_m3 is subnormal and cannot be resolved")
        values.append(source)
    return values


def _parse_nodal_loads(raw, n_nodes):
    if raw is None:
        return [0.0] * n_nodes
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "nodal_heat_loads_W must be a mapping or a sequence")
    values = [0.0] * n_nodes
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            node = _index_value(key, n_nodes, "node")
            load = _number(value, "nodal heat load")
            if load != 0.0 and abs(load) < _NORMAL_MIN:
                raise SolveFailed(
                    "nodal heat load is subnormal and cannot be resolved")
            values[node] = load
        return values
    try:
        items = list(raw)
    except TypeError:
        raise ModelError(
            "nodal_heat_loads_W must be a mapping or a sequence") from None
    if len(items) != n_nodes:
        raise ModelError(
            "nodal_heat_loads_W sequence length does not match n_nodes")
    for index, value in enumerate(items):
        load = _number(value, "nodal heat load")
        if load != 0.0 and abs(load) < _NORMAL_MIN:
            raise SolveFailed(
                "nodal heat load is subnormal and cannot be resolved")
        values[index] = load
    return values


def _check_component_dirichlet(points, cells, fixed):
    n_nodes = len(points)
    adjacency = [[] for _ in range(n_nodes)]
    for cell in cells:
        for node in cell:
            adjacency[node].extend(
                other for other in cell if other != node)
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        anchored = False
        while stack:
            node = stack.pop()
            if node in fixed:
                anchored = True
            for neighbour in adjacency[node]:
                if not visited[neighbour]:
                    visited[neighbour] = True
                    stack.append(neighbour)
        if not anchored:
            raise ModelError(
                "every connected component needs at least one Dirichlet "
                "temperature (no prescribed temperature in component "
                f"containing node {start})")


def _free_map(n_nodes, fixed):
    free_map = [-1] * n_nodes
    free_nodes = []
    for node in range(n_nodes):
        if node not in fixed:
            free_map[node] = len(free_nodes)
            free_nodes.append(node)
    return free_map, free_nodes


def _assemble(points, cells, conductivity, thickness, sources, nodal_loads,
              fixed, capacity_spec=None):
    n_nodes = len(points)
    n_elements = len(cells)
    free_map, free_nodes = _free_map(n_nodes, fixed)
    n_free = len(free_nodes)
    stiffness_terms = [[None] * n_free for _ in range(n_free)]
    capacity_terms = (
        [[None] * n_free for _ in range(n_free)]
        if capacity_spec is not None else None)
    coupling_terms = {}
    source_terms = [[] for _ in range(n_nodes)]
    source_powers = []
    records = []

    for element_index, cell in enumerate(cells):
        (
            length_scale,
            gauss,
            area_hat,
            shape_integrals,
            centroid,
        ) = _element_geometry(points, cell, element_index)
        stiffness = _element_stiffness(
            gauss, conductivity, thickness, element_index)
        capacity = None
        if capacity_spec is not None:
            density, specific_heat, formulation = capacity_spec
            capacity = _element_capacity(
                gauss, area_hat, length_scale, density, specific_heat,
                thickness, formulation, element_index)
        source_vector, source_power = _element_source(
            shape_integrals, area_hat, length_scale,
            sources[element_index], thickness, element_index)
        source_powers.append(source_power)
        records.append(
            (cell, length_scale, centroid, stiffness, capacity))
        local_free = [free_map[node] for node in cell]
        for a in range(8):
            node_a = cell[a]
            if source_vector[a] != 0.0:
                source_terms[node_a].append(source_vector[a])
            gi = local_free[a]
            if gi < 0:
                continue
            for b in range(8):
                gj = local_free[b]
                kval = stiffness[a][b]
                if gj >= 0:
                    if kval != 0.0:
                        bucket = stiffness_terms[gi][gj]
                        if bucket is None:
                            stiffness_terms[gi][gj] = [kval]
                        else:
                            bucket.append(kval)
                    if capacity is not None:
                        cval = capacity[a][b]
                        if cval != 0.0:
                            bucket = capacity_terms[gi][gj]
                            if bucket is None:
                                capacity_terms[gi][gj] = [cval]
                            else:
                                bucket.append(cval)
                else:
                    if kval != 0.0:
                        key = (gi, cell[b])
                        bucket = coupling_terms.get(key)
                        if bucket is None:
                            coupling_terms[key] = [kval]
                        else:
                            bucket.append(kval)

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    capacity = (
        [[0.0] * n_free for _ in range(n_free)]
        if capacity_terms is not None else None)
    for i in range(n_free):
        for j in range(n_free):
            k_bucket = stiffness_terms[i][j]
            if k_bucket is not None:
                stiffness[i][j] = _fsum(
                    k_bucket, "assembled free stiffness")
            if capacity is not None:
                c_bucket = capacity_terms[i][j]
                if c_bucket is not None:
                    capacity[i][j] = _fsum(
                        c_bucket, "assembled free capacity")
    if not all(math.isfinite(value)
               for row in stiffness for value in row):
        raise SolveFailed("assembled stiffness matrix is not finite")
    if capacity is not None and not all(
            math.isfinite(value) for row in capacity for value in row):
        raise SolveFailed("assembled capacity matrix is not finite")
    couplings = []
    for (gi, fixed_node), terms in sorted(coupling_terms.items()):
        value = _fsum(terms, "assembled prescribed stiffness coupling")
        if not math.isfinite(value):
            raise SolveFailed(
                "assembled prescribed stiffness coupling is not finite")
        couplings.append((gi, fixed_node, value))
    source = []
    for terms in source_terms:
        value = _fsum(terms, "assembled volumetric source") \
            if terms else 0.0
        source.append(value)
    external = []
    for node in range(n_nodes):
        value = _fsum(
            (source[node], nodal_loads[node]), "assembled external heat")
        external.append(value)
    total_source = _fsum(
        source_powers, "volumetric source power balance") \
        if source_powers else 0.0
    return (
        free_map, free_nodes, n_free, records, stiffness, capacity,
        couplings, source, external, total_source)


def _cholesky(matrix, label):
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = matrix[i]
        lower_i = lower[i]
        for j in range(i + 1):
            lower_j = lower[j]
            try:
                value = row_i[j] - math.fsum(
                    lower_i[k] * lower_j[k] for k in range(j))
            except (OverflowError, ValueError):
                raise SolveFailed(
                    f"{label} factorization overflowed f64") from None
            if not math.isfinite(value):
                raise SolveFailed(
                    f"{label} factorization overflowed f64")
            if i == j:
                if not value > 0.0:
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
        value = _fsum((a * b for a, b in zip(row, vector)), label)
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


def _solve_with_refinement(matrix, rhs, lower, label):
    solution = _solve_cholesky(lower, rhs)
    if not all(math.isfinite(value) for value in solution):
        raise SolveFailed(f"{label} produced a non-finite solution")
    product = _matvec(matrix, solution, f"{label} product")
    residual = _scaled_relative_residual(product, rhs)

    def refine(current_product, current_residual):
        if not math.isfinite(current_residual):
            raise SolveFailed(f"{label} relative residual is not finite")
        correction_rhs = [
            _fsum((b, -a), f"{label} iterative refinement residual")
            for a, b in zip(current_product, rhs)]
        correction = _solve_cholesky(lower, correction_rhs)
        candidate = [
            _fsum((a, b), f"{label} iterative refinement update")
            for a, b in zip(solution, correction)]
        if all(math.isfinite(value) for value in candidate):
            candidate_product = _matvec(
                matrix, candidate, f"{label} product")
            candidate_residual = _scaled_relative_residual(
                candidate_product, rhs)
            if (math.isfinite(candidate_residual)
                    and candidate_residual < current_residual):
                return candidate, candidate_product, candidate_residual
        return solution, current_product, current_residual

    if math.isfinite(residual):
        solution, product, residual = refine(product, residual)
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"{label} relative residual {residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value) for value in solution):
        raise SolveFailed(f"{label} produced a non-finite solution")
    return solution, residual


def _centroid_flux(conductivity, grad_unit, t_scale, length_scale,
                   element_index):
    if grad_unit == 0.0 or t_scale == 0.0 or conductivity == 0.0:
        return 0.0
    try:
        gm, ge = math.frexp(-grad_unit)
        tm, te = math.frexp(t_scale)
        km, ke = math.frexp(conductivity)
        lm, le = math.frexp(length_scale)
        value = math.ldexp(
            (km * tm * gm) / lm, ke + te + ge - le)
    except (OverflowError, ValueError, ZeroDivisionError):
        raise SolveFailed(
            f"element {element_index} centroid flux overflows f64") from None
    if not math.isfinite(value):
        raise SolveFailed(
            f"element {element_index} centroid flux is not finite")
    if value == 0.0:
        return 0.0
    return value


def _element_centroid_flux(record, temperatures, conductivity,
                           element_index):
    cell, length_scale, (dndx, dndy), _stiffness, _capacity = record
    local_t = [temperatures[node] for node in cell]
    reference = local_t[0]
    shifted = []
    for value in local_t:
        difference = value - reference
        if not math.isfinite(difference):
            raise SolveFailed(
                f"element {element_index} temperature difference overflowed")
        shifted.append(difference)
    components = []
    for axis_name, weights in (("x", dndx), ("y", dndy)):
        t_scale = max(
            (abs(shifted[k]) for k in range(8) if weights[k] != 0.0),
            default=0.0)
        if t_scale == 0.0:
            components.append(0.0)
            continue
        terms = []
        for k in range(8):
            w = weights[k]
            dt_k = shifted[k]
            if w == 0.0 or dt_k == 0.0:
                continue
            unit_t = dt_k / t_scale
            if abs(unit_t) < _SUBNORMAL_FLOOR:
                raise SolveFailed(
                    f"element {element_index} centroid temperature {axis_name} "
                    "gradient dynamic range underflows f64 precision")
            terms.append(w * unit_t)
        grad_axis = _fsum(
            terms,
            f"element {element_index} scaled temperature {axis_name} gradient")
        components.append(_centroid_flux(
            conductivity, grad_axis, t_scale, length_scale, element_index))
    return (components[0], components[1])


def _element_fluxes(records, temperatures, conductivity):
    return tuple(
        _element_centroid_flux(record, temperatures, conductivity, index)
        for index, record in enumerate(records))


def solve_thermal_q8(
        mesh,
        *,
        conductivity_W_mK,
        fixed_temperatures_K,
        thickness_m=1.0,
        heat_source_W_m3=0.0,
        nodal_heat_loads_W=None,
):
    """Solve steady 2D heat conduction on a Q8 mesh.

    ``fixed_temperatures_K`` maps nodes to Dirichlet temperatures or lists
    ``(node, temperature)`` pairs.  ``heat_source_W_m3`` is a uniform source,
    a ``{element: q}`` mapping or a sequence of per-element sources.
    ``nodal_heat_loads_W`` are positive heat powers entering the solid.
    Every connected component needs at least one Dirichlet node.  The dense
    solver accepts at most :data:`DENSE_NODE_LIMIT` free nodes.
    """
    conductivity = _number(conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    points, cells = _validate_mesh_q8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    sources = _parse_heat_sources(heat_source_W_m3, n_elements)
    nodal_loads = _parse_nodal_loads(nodal_heat_loads_W, n_nodes)
    # Connectivity is validated before any element or subnormal scale check.
    _check_component_dirichlet(points, cells, fixed)
    free_map, free_nodes = _free_map(n_nodes, fixed)
    n_free = len(free_nodes)
    if n_free > DENSE_NODE_LIMIT:
        raise ModelError(
            f"n_free_nodes={n_free} exceeds the dense pure-Python thermal Q8 "
            f"solver limit of {DENSE_NODE_LIMIT} free nodes")

    (
        free_map, free_nodes, n_free, records, stiffness, _capacity,
        couplings, source, external, total_source) = _assemble(
            points, cells, conductivity, thickness, sources, nodal_loads,
            fixed)

    relative_residual = 0.0
    free_solution = []
    if n_free > 0:
        k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
        if not math.isfinite(k_scale) or not k_scale > 0.0:
            raise ModelError(
                "stiffness matrix K_ff is degenerate; check Dirichlet "
                "temperatures")
        stiffness_scaled = _normalized_matrix(
            stiffness, k_scale, "stiffness matrix K_ff")
        rhs_terms = [[] for _ in range(n_free)]
        for node in free_nodes:
            gi = free_map[node]
            source_value = source[node]
            if source_value != 0.0:
                rhs_terms[gi].append(_normalize_value(
                    source_value, k_scale,
                    "normalised volumetric source"))
            load_value = nodal_loads[node]
            if load_value != 0.0:
                rhs_terms[gi].append(_normalize_value(
                    load_value, k_scale,
                    "normalised nodal heat load"))
        for gi, fixed_node, value in couplings:
            scaled_k = _normalize_value(
                value, k_scale, "normalised Dirichlet stiffness coupling")
            prescribed = fixed[fixed_node]
            if prescribed != 0.0 and scaled_k != 0.0:
                term = _product_checked(
                    scaled_k, prescribed,
                    "prescribed temperature contribution")
                rhs_terms[gi].append(-term)
        rhs_scaled = [
            _fsum(terms, "normalised thermal right-hand side")
            if terms else 0.0
            for terms in rhs_terms]
        if not all(math.isfinite(value) for value in rhs_scaled):
            raise SolveFailed(
                "normalised thermal right-hand side is not finite")
        lower_scaled = _cholesky(
            stiffness_scaled, "stiffness matrix K_ff")
        if min(lower_scaled[i][i] * lower_scaled[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "stiffness matrix K_ff is numerically semi-definite; check "
                "Dirichlet temperatures")
        free_solution, relative_residual = _solve_with_refinement(
            stiffness_scaled, rhs_scaled, lower_scaled,
            "stiffness matrix K_ff")

    full_temperatures = [0.0] * n_nodes
    for node in range(n_nodes):
        index = free_map[node]
        if index >= 0:
            full_temperatures[node] = free_solution[index]
        else:
            full_temperatures[node] = fixed[node]
    if not all(math.isfinite(value) for value in full_temperatures):
        raise SolveFailed("non-finite nodal temperature")

    internal_terms = [[] for _ in range(n_nodes)]
    for record in records:
        cell, _length_scale, _centroid, elem_stiffness, _capacity = record
        local_t = [full_temperatures[node] for node in cell]
        reference = local_t[0]
        shifted = []
        for value in local_t:
            difference = value - reference
            if not math.isfinite(difference):
                raise SolveFailed("element temperature difference overflowed")
            shifted.append(difference)
        for a, node in enumerate(cell):
            value = _fsum(
                (elem_stiffness[a][b] * shifted[b] for b in range(8)),
                "element internal conduction flux")
            internal_terms[node].append(value)
    reactions = []
    for node in range(n_nodes):
        internal = _fsum(
            internal_terms[node], "assembled internal conduction flux") \
            if internal_terms[node] else 0.0
        reaction = _fsum(
            (internal, -source[node], -nodal_loads[node]),
            "nodal thermal reaction")
        if not math.isfinite(reaction):
            raise SolveFailed("non-finite nodal thermal reaction")
        reactions.append(reaction)

    sum_reactions = _fsum(reactions, "reaction power balance")
    total_nodal_load = _fsum(nodal_loads, "nodal heat load balance")
    heat_balance_error = _fsum(
        (sum_reactions, total_nodal_load, total_source),
        "global thermal heat balance")
    magnitude_terms = [abs(value) for value in reactions]
    magnitude_terms.extend(abs(value) for value in nodal_loads)
    magnitude_terms.extend(abs(value) for value in source)
    magnitude = _fsum(
        magnitude_terms, "global thermal heat balance scale") \
        if magnitude_terms else 0.0
    if abs(heat_balance_error) > _HEAT_BALANCE_LIMIT * max(1.0, magnitude):
        raise SolveFailed("global thermal heat balance check failed")

    element_fluxes = _element_fluxes(records, full_temperatures, conductivity)

    return ThermalQ8Result(
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_nodes=n_free,
        thickness_m=thickness,
        conductivity_W_mK=conductivity,
        temperatures_K=tuple(full_temperatures),
        nodal_heat_reactions_W=tuple(reactions),
        element_fluxes_W_m2=element_fluxes,
        heat_balance_error_W=heat_balance_error,
        relative_residual=relative_residual,
    )


def solve_thermal_transient_q8(
        mesh,
        *,
        conductivity_W_mK,
        density_kg_m3,
        specific_heat_J_kgK,
        dt_s,
        n_steps,
        initial_temperatures_K,
        fixed_temperatures_K=None,
        thickness_m=1.0,
        heat_source_W_m3=0.0,
        nodal_heat_loads_W=None,
        scheme="backward_euler",
        capacity_formulation="consistent",
):
    """Solve transient 2D heat conduction on a Q8 mesh.

    The semi-discrete system is ``C T_dot + K T = f`` with consistent or HRZ
    lumped capacity.  ``dt_s > 0`` and ``1 <= n_steps <= 2000``; ``scheme`` is
    ``"backward_euler"`` or ``"crank_nicolson"``.  Step 0 at ``t = 0`` is
    included.  The normalised effective matrix is factorised once and reused
    for every step.
    """
    conductivity = _number(conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    specific_heat = _number(
        specific_heat_J_kgK, "specific_heat_J_kgK")
    if not specific_heat > 0.0:
        raise ModelError("specific_heat_J_kgK must be greater than zero")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    dt = _number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    n_steps = _integer_in_range(n_steps, "n_steps", 1, MAX_STEPS)
    scheme = _string_option(scheme, "scheme", _SCHEMES)
    capacity_formulation = _string_option(
        capacity_formulation, "capacity_formulation", _CAPACITY_FORMULATIONS)

    points, cells = _validate_mesh_q8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    initial = _parse_initial_temperatures(
        initial_temperatures_K, n_nodes, fixed)
    sources = _parse_heat_sources(heat_source_W_m3, n_elements)
    nodal_loads = _parse_nodal_loads(nodal_heat_loads_W, n_nodes)
    free_map, free_nodes = _free_map(n_nodes, fixed)
    n_free = len(free_nodes)
    if n_free > DENSE_NODE_LIMIT:
        raise ModelError(
            f"n_free_nodes={n_free} exceeds the dense pure-Python thermal Q8 "
            f"solver limit of {DENSE_NODE_LIMIT} free nodes")

    (
        free_map, free_nodes, n_free, records, stiffness, capacity,
        couplings, source, external, _total_source) = _assemble(
            points, cells, conductivity, thickness, sources, nodal_loads,
            fixed,
            capacity_spec=(density, specific_heat, capacity_formulation))

    theta = 1.0 if scheme == "backward_euler" else 0.5
    one_minus_theta = 1.0 - theta

    lower_scaled = []
    previous_scaled = []
    constant_rhs_scaled = []
    if n_free > 0:
        k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
        if not math.isfinite(k_scale) or not k_scale > 0.0:
            raise ModelError(
                "stiffness matrix K_ff is degenerate; check element "
                "geometry and Dirichlet temperatures")
        _normalized_matrix(stiffness, k_scale, "stiffness matrix K_ff")
        for _gi, _fixed_node, value in couplings:
            _normalize_value(
                value, k_scale, "normalised Dirichlet stiffness coupling")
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
                    (c_dt, -(one_minus_theta * k_value)),
                    "previous-step matrix entry")
                effective[i][j] = effective_value
                previous[i][j] = previous_value
        a_scale = max(abs(effective[i][i]) for i in range(n_free))
        if not math.isfinite(a_scale) or not a_scale > 0.0:
            raise ModelError(
                "effective transient matrix is degenerate; check capacity "
                "and Dirichlet temperatures")
        effective_scaled = _normalized_matrix(
            effective, a_scale, "effective transient matrix")
        previous_scaled = _normalized_matrix(
            previous, a_scale, "previous-step transient matrix")
        constant_terms = [[] for _ in range(n_free)]
        for node in free_nodes:
            gi = free_map[node]
            load_value = external[node]
            if load_value != 0.0:
                constant_terms[gi].append(_normalize_value(
                    load_value, a_scale,
                    "normalised transient external heat"))
        coupling_terms = {}
        for gi, fixed_node, value in couplings:
            key = (gi, fixed_node)
            bucket = coupling_terms.get(key)
            if bucket is None:
                coupling_terms[key] = [value]
            else:
                bucket.append(value)
        for (gi, fixed_node), terms in sorted(coupling_terms.items()):
            value = _fsum(terms, "assembled transient coupling")
            scaled_k = _normalize_value(
                value, a_scale, "normalised transient Dirichlet coupling")
            prescribed = fixed[fixed_node]
            if prescribed != 0.0 and scaled_k != 0.0:
                term = _product_checked(
                    scaled_k, prescribed,
                    "prescribed transient temperature contribution")
                constant_terms[gi].append(-term)
        constant_rhs_scaled = [
            _fsum(terms, "normalised transient right-hand side")
            if terms else 0.0
            for terms in constant_terms]
        if not all(math.isfinite(value) for value in constant_rhs_scaled):
            raise SolveFailed(
                "normalised transient right-hand side is not finite")
        lower_scaled = _cholesky(
            effective_scaled, "effective transient matrix")
        if min(lower_scaled[i][i] * lower_scaled[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "effective transient matrix is numerically semi-definite; "
                "check capacity and Dirichlet temperatures")
    else:
        effective_scaled = []

    full_temperatures = list(initial)
    for node in range(n_nodes):
        if free_map[node] < 0:
            full_temperatures[node] = fixed[node]
    if not all(math.isfinite(value) for value in full_temperatures):
        raise SolveFailed("non-finite initial nodal temperature")

    def make_step(index, time_s, temperatures, fluxes, residual):
        if not math.isfinite(time_s):
            raise SolveFailed("transient time overflowed f64")
        if not math.isfinite(residual):
            raise SolveFailed("non-finite transient relative residual")
        return ThermalQ8TransientStep(
            step_index=index,
            time_s=time_s,
            temperatures_K=tuple(temperatures),
            element_fluxes_W_m2=tuple(fluxes),
            relative_residual=residual,
        )

    steps = [make_step(
        0, 0.0, full_temperatures,
        _element_fluxes(records, full_temperatures, conductivity), 0.0)]
    free_previous = [full_temperatures[node] for node in free_nodes]

    for step_index in range(1, n_steps + 1):
        try:
            time_s = float(step_index) * dt
        except OverflowError:
            raise SolveFailed("transient time overflowed f64") from None
        if not math.isfinite(time_s):
            raise SolveFailed("transient time overflowed f64")
        if n_free > 0:
            previous_product = _matvec(
                previous_scaled, free_previous,
                "scaled previous-step transient matrix product")
            rhs_scaled = []
            for i in range(n_free):
                value = _fsum(
                    (previous_product[i], constant_rhs_scaled[i]),
                    "scaled transient step right-hand side")
                if not math.isfinite(value):
                    raise SolveFailed(
                        "scaled transient step right-hand side is not finite")
                rhs_scaled.append(value)
            free_next, residual = _solve_with_refinement(
                effective_scaled, rhs_scaled, lower_scaled,
                "effective transient matrix")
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
        fluxes = _element_fluxes(
            records, full_temperatures, conductivity)
        steps.append(make_step(
            step_index, time_s, full_temperatures, fluxes, residual))

    max_relative_residual = max(
        step.relative_residual for step in steps)
    return ThermalQ8TransientResult(
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_nodes=n_free,
        thickness_m=thickness,
        conductivity_W_mK=conductivity,
        density_kg_m3=density,
        specific_heat_J_kgK=specific_heat,
        capacity_formulation=capacity_formulation,
        scheme=scheme,
        dt_s=dt,
        n_steps=n_steps,
        max_relative_residual=max_relative_residual,
        steps=tuple(steps),
    )
