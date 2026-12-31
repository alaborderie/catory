"""Steady and transient 3D heat conduction on quadratic T10 tetrahedra.

This module implements a self-contained finite element solver for scalar heat
conduction on conforming quadratic 10-node tetrahedral meshes
(``VTK_QUADRATIC_TETRA = 24``) with exact cubic Bernstein-Bezier Jacobian
certification everywhere on the reference tetrahedron.  It supports:

* steady conduction with Dirichlet temperatures, uniform or per-element
  volumetric heat sources and nodal heat inflows;
* implicit transient conduction with backward Euler and Crank-Nicolson time
  integration and consistent or strictly positive HRZ lumped capacity;
* exact T10 conduction matrices using the four-point Hammer-Stroud rule that
  is exact for quadratic polynomials, degree-5 14-point Keast capacity
  matrices, consistent source vectors, centroid heat fluxes ``q = -k grad T``
  and nodal support reactions.

All assembly, pre-scaled Cholesky factorisations, iterative refinement,
residual checks and atomic VTU export use only the Python standard library.
Input meshes are never modified.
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

from .buckling_t10 import _certify_t10_jacobian_positive
from .errors import ModelError, SolveFailed
from .t10 import (
    MeshT10,
    _shape_functions,
    _validate_t10_mesh,
    t4_to_t10,
)

# Alias matching the other quadratic thermal solvers.
_validate_mesh_t10 = _validate_t10_mesh

VTK_QUADRATIC_TETRA = 24
DENSE_NODE_LIMIT = 300
DENSE_DOF_LIMIT = DENSE_NODE_LIMIT
MAX_STEPS = 2000

_RESIDUAL_LIMIT = 1e-10
_EQUILIBRIUM_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_MIN_NORMAL = sys.float_info.min
_SUBNORMAL_FLOOR = _MIN_NORMAL * 1e6
_JSON_COUNTER_LIMIT = 10**9
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

_SCHEMES = ("backward_euler", "crank_nicolson")
_CAPACITY_FORMULATIONS = ("consistent", "lumped")

# Barycentric coordinates of the 10 T10 nodes (L0, L1, L2, L3).
_NODE_BARYCENTRIC = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0, 0.0),
    (0.0, 0.5, 0.5, 0.0),
    (0.5, 0.0, 0.5, 0.0),
    (0.5, 0.0, 0.0, 0.5),
    (0.0, 0.5, 0.0, 0.5),
    (0.0, 0.0, 0.5, 0.5),
)
_CENTROID_BARYCENTRIC = (0.25, 0.25, 0.25, 0.25)

# Four-point interior Hammer-Stroud rule, exact for degree <= 2 on a
# straight-sided T10 tetrahedron.  Weights sum to the reference volume 1/6.
_SQRT5 = math.sqrt(5.0)
_HS_A = (5.0 + 3.0 * _SQRT5) / 20.0
_HS_B = (5.0 - _SQRT5) / 20.0
_STIFFNESS_GAUSS = (
    ((_HS_A, _HS_B, _HS_B, _HS_B), 1.0 / 24.0),
    ((_HS_B, _HS_A, _HS_B, _HS_B), 1.0 / 24.0),
    ((_HS_B, _HS_B, _HS_A, _HS_B), 1.0 / 24.0),
    ((_HS_B, _HS_B, _HS_B, _HS_A), 1.0 / 24.0),
)


def _build_capacity_quadrature():
    """14-point degree-5 positive-weight symmetric tetrahedral rule.

    Rule weights sum to 1; they are divided by the reference tetrahedron
    volume factor 6 so the quadrature directly uses the barycentric measure
    of the affine reference tetrahedron (sum of weights = 1/6).
    """
    a1, w1 = 0.09273525031089123, 0.07349304311636194
    a2, w2 = 0.31088591926330061, 0.11268792571801585
    c3, w3 = 0.04550370412564965, 0.04254602077708147
    d3 = 0.5 - c3
    points = []
    for a, weight in ((a1, w1), (a2, w2)):
        b = 1.0 - 3.0 * a
        points.extend((
            ((b, a, a, a), weight / 6.0),
            ((a, b, a, a), weight / 6.0),
            ((a, a, b, a), weight / 6.0),
            ((a, a, a, b), weight / 6.0),
        ))
    for perm in (
            (c3, c3, d3, d3),
            (c3, d3, c3, d3),
            (c3, d3, d3, c3),
            (d3, c3, c3, d3),
            (d3, c3, d3, c3),
            (d3, d3, c3, c3)):
        points.append((perm, w3 / 6.0))
    return tuple(points)


_CAPACITY_GAUSS = _build_capacity_quadrature()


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


def _json_counter(value, name, *, minimum=0, maximum=_JSON_COUNTER_LIMIT):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > maximum):
        raise ModelError(f"{name} must be an integer in range")
    return value


def _validate_json_payload(payload, label):
    """Recursively validate counters and finite numbers of a JSON payload."""
    if isinstance(payload, bool):
        raise ModelError(f"{label} contains an unsupported JSON value")
    if isinstance(payload, int):
        if not 0 <= payload <= _JSON_COUNTER_LIMIT:
            raise ModelError(
                f"{label} contains an integer counter outside 0..10**9")
        return
    if isinstance(payload, float):
        if not math.isfinite(payload):
            raise ModelError(f"{label} contains a non-finite number")
        return
    if isinstance(payload, str):
        return
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if not isinstance(key, str):
                raise ModelError(f"{label} contains a non-string key")
            _validate_json_payload(value, f"{label}.{key}")
        return
    if isinstance(payload, (tuple, list)):
        for value in payload:
            _validate_json_payload(value, label)
        return
    raise ModelError(f"{label} contains an unsupported JSON value")


def _string_option(value, name, allowed):
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(repr(item) for item in allowed)
        raise ModelError(f"{name} must be one of {choices}")
    return value


def _fsum(terms, label):
    """Protected ``math.fsum`` converting numeric failures to ``SolveFailed``."""
    try:
        value = math.fsum(terms)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed or is not finite") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _scaled_product(value, factors, label):
    """Return ``value * prod(factor**power)`` through frexp/ldexp.

    ``factors`` is an iterable of ``(factor, power)`` pairs.  Combining
    mantissas and exponents directly avoids intermediate overflow when a
    ratio, volume or conductivity factor contributes to a representable
    result.
    """
    if value == 0.0:
        return 0.0
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    mantissa, exponent = math.frexp(value)
    for factor, power in factors:
        if factor == 0.0:
            return 0.0
        fm, fe = math.frexp(factor)
        try:
            mantissa *= fm ** power
        except OverflowError:
            raise SolveFailed(f"{label} overflowed f64") from None
        exponent += fe * power
    try:
        result = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(f"{label} overflowed f64") from None
    if not math.isfinite(result):
        raise SolveFailed(f"{label} is not finite")
    if result == 0.0:
        raise SolveFailed(f"{label} underflowed f64")
    return result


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
    if result == 0.0 or abs(result) < _MIN_NORMAL:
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


@dataclass(frozen=True)
class ThermalT10Result:
    """Result of a steady 3D T10 heat conduction analysis.

    Temperatures are in K at every mesh node, nodal heat reactions in W at
    every node (positive support reaction is the residual ``K T - f``), and
    element heat fluxes in W/m^2 evaluated at element centroids as
    ``(qx, qy, qz)``.
    """

    n_nodes: int
    n_elements: int
    n_free_nodes: int
    conductivity_W_mK: float
    temperatures_K: tuple[float, ...]
    nodal_heat_reactions_W: tuple[float, ...]
    element_fluxes_W_m2: tuple[tuple[float, float, float], ...]
    heat_balance_error_W: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        temperatures, reactions, fluxes = _validate_steady_result(self)
        payload = {
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_nodes": self.n_free_nodes,
            "conductivity_W_mK": self.conductivity_W_mK,
            "temperatures_K": list(temperatures),
            "nodal_heat_reactions_W": list(reactions),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "heat_balance_error_W": self.heat_balance_error_W,
            "relative_residual": self.relative_residual,
        }
        _validate_json_payload(payload, "ThermalT10Result")
        return payload

    def write_vtu(self, mesh, path):
        """Write temperature, reactions and centroid heat flux as VTK XML.

        Cells use VTK type 24 (VTK_QUADRATIC_TETRA).  Symbolic links on the
        target path or any of its parent directories, non-regular targets
        (FIFO, directory), control characters, and the shared heavy lock
        ``/tmp/catory-heavy.lock`` are refused explicitly.  The write is
        atomic through a temporary file in the target directory and
        ``os.replace``, so hard-link aliases keep their old contents.
        """
        _validate_steady_result(self)
        if not isinstance(mesh, MeshT10):
            raise ModelError("mesh must be a catory.t10.MeshT10")
        points, cells = _validate_mesh_t10(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the T10 thermal result")
        if (len(self.temperatures_K) != self.n_nodes
                or len(self.nodal_heat_reactions_W) != self.n_nodes
                or len(self.element_fluxes_W_m2) != self.n_elements):
            raise ModelError(
                "T10 thermal result arrays do not match mesh counts")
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

        def _canonical_path(raw):
            abs_path = os.path.abspath(raw)
            if abs_path.startswith("//"):
                abs_path = "/" + abs_path.lstrip("/")
            return Path(abs_path).resolve(strict=False)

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
        try:
            if (lock.exists() and target_stat is not None
                    and os.path.samefile(target, lock)):
                raise ModelError(
                    "refusing to write VTU over the heavy lock "
                    "/tmp/catory-heavy.lock")
        except OSError:
            pass

        root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1",
                          byte_order="LittleEndian")
        grid = ET.SubElement(root, "UnstructuredGrid")
        piece = ET.SubElement(
            grid, "Piece", NumberOfPoints=str(len(points)),
            NumberOfCells=str(len(cells)))
        point_parent = ET.SubElement(piece, "PointData")
        for name, rows in (
                ("temperature_K",
                 [(value,) for value in self.temperatures_K]),
                ("reaction_W",
                 [(value,) for value in self.nodal_heat_reactions_W])):
            array = ET.SubElement(
                point_parent, "DataArray",
                {"type": "Float64", "Name": name, "format": "ascii"})
            array.text = "\n" + "\n".join(
                " ".join(map(repr, row)) for row in rows) + "\n"
        cell_parent = ET.SubElement(piece, "CellData")
        flux_array = ET.SubElement(
            cell_parent, "DataArray",
            {"type": "Float64", "Name": "heat_flux_W_m2",
             "NumberOfComponents": "3", "ComponentName0": "X",
             "ComponentName1": "Y", "ComponentName2": "Z",
             "format": "ascii"})
        flux_array.text = "\n" + "\n".join(
            " ".join(map(repr, row))
            for row in self.element_fluxes_W_m2) + "\n"
        points_array = ET.SubElement(
            ET.SubElement(piece, "Points"), "DataArray",
            {"type": "Float64", "Name": "points",
             "NumberOfComponents": "3", "format": "ascii"})
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} {z!r}" for x, y, z in points) + "\n"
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
            str(10 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUADRATIC_TETRA) for _ in cells) + "\n"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode="wb", dir=parent_dir, prefix=f".{target.name}.",
                    suffix=".tmp", delete=False) as handle:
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
class ThermalT10TransientStep:
    """One transient temperature field, including step 0 at ``t = 0``."""

    step_index: int
    time_s: float
    temperatures_K: tuple[float, ...]
    element_fluxes_W_m2: tuple[tuple[float, float, float], ...]
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        temperatures, fluxes = _validate_transient_step(self)
        payload = {
            "step_index": self.step_index,
            "time_s": self.time_s,
            "temperatures_K": list(temperatures),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "relative_residual": self.relative_residual,
        }
        _validate_json_payload(payload, "ThermalT10TransientStep")
        return payload


@dataclass(frozen=True)
class ThermalT10TransientResult:
    """Result of a transient 3D T10 heat conduction analysis."""

    n_nodes: int
    n_elements: int
    n_free_nodes: int
    conductivity_W_mK: float
    density_kg_m3: float
    specific_heat_J_kgK: float
    capacity_formulation: str
    scheme: str
    dt_s: float
    n_steps: int
    max_relative_residual: float
    steps: tuple[ThermalT10TransientStep, ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        steps = _validate_transient_result(self)
        payload = {
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_nodes": self.n_free_nodes,
            "conductivity_W_mK": self.conductivity_W_mK,
            "density_kg_m3": self.density_kg_m3,
            "specific_heat_J_kgK": self.specific_heat_J_kgK,
            "capacity_formulation": self.capacity_formulation,
            "scheme": self.scheme,
            "dt_s": self.dt_s,
            "n_steps": self.n_steps,
            "max_relative_residual": self.max_relative_residual,
            "steps": steps,
        }
        _validate_json_payload(payload, "ThermalT10TransientResult")
        return payload


def _validate_steady_result(result):
    if not isinstance(result, ThermalT10Result):
        raise ModelError("invalid T10 thermal result object")
    _json_counter(result.n_nodes, "n_nodes")
    _json_counter(result.n_elements, "n_elements")
    _json_counter(result.n_free_nodes, "n_free_nodes")
    if result.n_free_nodes > result.n_nodes:
        raise ModelError("n_free_nodes must not exceed n_nodes")
    conductivity = _finite_json_number(
        result.conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    heat_balance = _finite_json_number(
        result.heat_balance_error_W, "heat_balance_error_W")
    residual = _finite_json_number(
        result.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    if not isinstance(result.temperatures_K, (tuple, list)):
        raise ModelError("invalid temperatures_K storage")
    if not isinstance(result.nodal_heat_reactions_W, (tuple, list)):
        raise ModelError("invalid nodal_heat_reactions_W storage")
    if len(result.temperatures_K) != result.n_nodes:
        raise ModelError("temperatures_K length does not match n_nodes")
    if len(result.nodal_heat_reactions_W) != result.n_nodes:
        raise ModelError(
            "nodal_heat_reactions_W length does not match n_nodes")
    temperatures = tuple(
        _finite_json_number(value, "temperatures_K")
        for value in result.temperatures_K)
    reactions = tuple(
        _finite_json_number(value, "nodal_heat_reactions_W")
        for value in result.nodal_heat_reactions_W)
    if not isinstance(result.element_fluxes_W_m2, (tuple, list)):
        raise ModelError("invalid element_fluxes_W_m2 storage")
    if len(result.element_fluxes_W_m2) != result.n_elements:
        raise ModelError(
            "element_fluxes_W_m2 length does not match n_elements")
    fluxes = []
    for row in result.element_fluxes_W_m2:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("element flux rows must have 3 components")
        fluxes.append(tuple(
            _finite_json_number(value, "heat flux") for value in row))
    _ = heat_balance
    return temperatures, reactions, tuple(fluxes)


def _validate_transient_step(step):
    if not isinstance(step, ThermalT10TransientStep):
        raise ModelError("invalid T10 transient step object")
    _json_counter(step.step_index, "step_index")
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
    if not isinstance(step.element_fluxes_W_m2, (tuple, list)):
        raise ModelError("invalid element_fluxes_W_m2 storage")
    if not step.element_fluxes_W_m2:
        raise ModelError("element_fluxes_W_m2 must not be empty")
    fluxes = []
    for row in step.element_fluxes_W_m2:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("element flux rows must have 3 components")
        fluxes.append(tuple(
            _finite_json_number(value, "heat flux") for value in row))
    residual = _finite_json_number(
        step.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    return temperatures, tuple(fluxes)


def _validate_transient_result(result):
    if not isinstance(result, ThermalT10TransientResult):
        raise ModelError("invalid T10 transient result object")
    _json_counter(result.n_nodes, "n_nodes")
    _json_counter(result.n_elements, "n_elements")
    _json_counter(result.n_free_nodes, "n_free_nodes")
    if result.n_free_nodes > result.n_nodes:
        raise ModelError("n_free_nodes must not exceed n_nodes")
    conductivity = _finite_json_number(
        result.conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    density = _finite_json_number(result.density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    specific_heat = _finite_json_number(
        result.specific_heat_J_kgK, "specific_heat_J_kgK")
    if not specific_heat > 0.0:
        raise ModelError("specific_heat_J_kgK must be greater than zero")
    _string_option(result.capacity_formulation, "capacity_formulation",
                   _CAPACITY_FORMULATIONS)
    _string_option(result.scheme, "scheme", _SCHEMES)
    dt = _finite_json_number(result.dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    _json_counter(result.n_steps, "n_steps", minimum=1,
                  maximum=MAX_STEPS)
    max_residual = _finite_json_number(
        result.max_relative_residual, "max_relative_residual")
    if max_residual < 0.0:
        raise ModelError("max_relative_residual must be non-negative")
    if not isinstance(result.steps, (tuple, list)):
        raise ModelError("invalid steps storage")
    if not result.steps:
        raise ModelError("transient result requires at least one step")
    if len(result.steps) != result.n_steps + 1:
        raise ModelError("transient steps count does not match n_steps")
    payload_steps = []
    previous_step = None
    for step in result.steps:
        if not isinstance(step, ThermalT10TransientStep):
            raise ModelError(
                "steps must contain ThermalT10TransientStep values")
        temperatures, fluxes = _validate_transient_step(step)
        if len(temperatures) != result.n_nodes:
            raise ModelError(
                "transient step temperature count does not match n_nodes")
        if len(fluxes) != result.n_elements:
            raise ModelError(
                "transient step flux count does not match n_elements")
        if previous_step is not None and step.step_index <= previous_step:
            raise ModelError("transient step indices must increase")
        previous_step = step.step_index
        payload_steps.append({
            "step_index": step.step_index,
            "time_s": step.time_s,
            "temperatures_K": list(temperatures),
            "element_fluxes_W_m2": [list(row) for row in fluxes],
            "relative_residual": step.relative_residual,
        })
    return payload_steps


def _scaled_shape_data(xs, ys, zs, barycentric, element_index):
    """Shape functions, gradients and determinant on scaled coordinates."""
    values, dxi, deta, dzeta = _shape_functions(*barycentric)
    message = f"element {element_index} has a non-finite Jacobian"
    try:
        dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(10))
        dx_deta = math.fsum(deta[k] * xs[k] for k in range(10))
        dx_dzeta = math.fsum(dzeta[k] * xs[k] for k in range(10))
        dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(10))
        dy_deta = math.fsum(deta[k] * ys[k] for k in range(10))
        dy_dzeta = math.fsum(dzeta[k] * ys[k] for k in range(10))
        dz_dxi = math.fsum(dxi[k] * zs[k] for k in range(10))
        dz_deta = math.fsum(deta[k] * zs[k] for k in range(10))
        dz_dzeta = math.fsum(dzeta[k] * zs[k] for k in range(10))
    except (OverflowError, ValueError):
        raise ModelError(message) from None
    if not all(math.isfinite(value) for value in (
            dx_dxi, dx_deta, dx_dzeta, dy_dxi, dy_deta, dy_dzeta,
            dz_dxi, dz_deta, dz_dzeta)):
        raise ModelError(message)
    a, b, c = dx_dxi, dx_deta, dx_dzeta
    d, e, f = dy_dxi, dy_deta, dy_dzeta
    g, h, i = dz_dxi, dz_deta, dz_dzeta
    try:
        det = math.fsum((
            a * (e * i - f * h),
            -b * (d * i - f * g),
            c * (d * h - e * g),
        ))
    except (OverflowError, ValueError):
        raise ModelError(message) from None
    if not math.isfinite(det) or det <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det!r} (degenerate, inverted or concave "
            "T10 tetrahedron)")
    try:
        inv = 1.0 / det
        inv00 = (e * i - f * h) * inv
        inv01 = (c * h - b * i) * inv
        inv02 = (b * f - c * e) * inv
        inv10 = (f * g - d * i) * inv
        inv11 = (a * i - c * g) * inv
        inv12 = (c * d - a * f) * inv
        inv20 = (d * h - e * g) * inv
        inv21 = (b * g - a * h) * inv
        inv22 = (a * e - b * d) * inv
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            f"element {element_index} has a singular Jacobian") from None
    if not all(math.isfinite(value) for value in (
            inv00, inv01, inv02, inv10, inv11, inv12,
            inv20, inv21, inv22)):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian inverse")
    dndx = tuple(
        inv00 * dxi[k] + inv10 * deta[k] + inv20 * dzeta[k]
        for k in range(10))
    dndy = tuple(
        inv01 * dxi[k] + inv11 * deta[k] + inv21 * dzeta[k]
        for k in range(10))
    dndz = tuple(
        inv02 * dxi[k] + inv12 * deta[k] + inv22 * dzeta[k]
        for k in range(10))
    if not all(math.isfinite(value)
               for value in dndx + dndy + dndz):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return values, dndx, dndy, dndz, det


def _element_geometry(points, cell, element_index):
    """Recenter and scale a T10 element, certifying positive Jacobian everywhere."""
    x0, y0, z0 = points[cell[0]]
    try:
        dxs = [points[node][0] - x0 for node in cell]
        dys = [points[node][1] - y0 for node in cell]
        dzs = [points[node][2] - z0 for node in cell]
    except (OverflowError, TypeError):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates"
        ) from None
    if not all(math.isfinite(value) for value in dxs + dys + dzs):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates")
    length_scale = max(
        max(abs(value) for value in dxs),
        max(abs(value) for value in dys),
        max(abs(value) for value in dzs))
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    xs = [value / length_scale for value in dxs]
    ys = [value / length_scale for value in dys]
    zs = [value / length_scale for value in dzs]

    _certify_t10_jacobian_positive(xs, ys, zs, element_index)
    stiffness_gauss = []
    for barycentric, weight in _STIFFNESS_GAUSS:
        _shape, dndx, dndy, dndz, det_hat = _scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        stiffness_gauss.append((weight, dndx, dndy, dndz, det_hat))
    capacity_gauss = []
    for barycentric, weight in _CAPACITY_GAUSS:
        shape, _dx, _dy, _dz, det_hat = _scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        capacity_gauss.append((shape, weight, det_hat))
    _cshape, centroid_dndx, centroid_dndy, centroid_dndz, _det_c = (
        _scaled_shape_data(
            xs, ys, zs, _CENTROID_BARYCENTRIC, element_index))
    unit_volume = _fsum(
        (weight * det_hat for _shape, weight, det_hat in capacity_gauss),
        f"element {element_index} quadrature volume")
    if not math.isfinite(unit_volume) or not unit_volume > 0.0:
        raise SolveFailed(
            f"element {element_index} has a non-positive quadrature volume")
    shape_integrals = []
    for k in range(10):
        value = _fsum(
            (weight * det_hat * shape[k]
             for shape, weight, det_hat in capacity_gauss),
            f"element {element_index} shape integral")
        if not math.isfinite(value):
            raise SolveFailed(
                f"element {element_index} shape integral is invalid")
        shape_integrals.append(value)
    return (length_scale, tuple(stiffness_gauss), tuple(capacity_gauss),
            (centroid_dndx, centroid_dndy, centroid_dndz),
            tuple(shape_integrals), unit_volume)


def _element_stiffness(stiffness_gauss, conductivity, length_scale,
                       element_index):
    label = f"element {element_index} thermal stiffness"
    factors = ((conductivity, 1), (length_scale, 1))
    stiffness = [[0.0] * 10 for _ in range(10)]
    max_entry = 0.0
    for a in range(10):
        for b in range(a, 10):
            terms = []
            for weight, dndx, dndy, dndz, det_hat in stiffness_gauss:
                try:
                    wd = weight * det_hat
                    # Multiply the small det/weight factor first so extreme
                    # aspect ratios do not overflow an intermediate square.
                    t1 = (wd * dndx[a]) * dndx[b]
                    t2 = (wd * dndy[a]) * dndy[b]
                    t3 = (wd * dndz[a]) * dndz[b]
                    terms.append(math.fsum((t1, t2, t3)))
                except (OverflowError, ValueError):
                    raise SolveFailed(
                        f"{label} quadrature overflowed f64") from None
            unit = _fsum(terms, label)
            if unit == 0.0:
                value = 0.0
            else:
                value = _scaled_product(unit, factors, label)
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} is not finite")
            stiffness[a][b] = value
            stiffness[b][a] = value
            magnitude = abs(value)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(f"{label} is subnormal or zero")
    return stiffness


def _element_capacity(gauss, length_scale, density, specific_heat,
                      formulation, element_index):
    label = f"element {element_index} thermal capacity"
    integral = [[0.0] * 10 for _ in range(10)]
    for a in range(10):
        for b in range(a, 10):
            value = _fsum(
                (shape[a] * shape[b] * weight * det
                 for shape, weight, det in gauss), label)
            if not math.isfinite(value):
                raise SolveFailed(f"{label} mass integral is not finite")
            if a == b and not value > 0.0:
                raise SolveFailed(
                    f"{label} diagonal must be strictly positive")
            integral[a][b] = value
            integral[b][a] = value
    factors = (
        (density, 1), (specific_heat, 1), (length_scale, 3),
    )
    capacity = [[0.0] * 10 for _ in range(10)]
    max_entry = 0.0
    if formulation == "consistent":
        for a in range(10):
            for b in range(a, 10):
                value = _scaled_product(integral[a][b], factors, label)
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} is not finite")
                capacity[a][b] = value
                capacity[b][a] = value
                magnitude = abs(value)
                if magnitude > max_entry:
                    max_entry = magnitude
    else:
        diagonals = []
        for a in range(10):
            diagonal = integral[a][a]
            if not math.isfinite(diagonal) or not diagonal > 0.0:
                raise SolveFailed(
                    f"{label} diagonal must be strictly positive")
            diagonals.append(diagonal)
        diag_sum = _fsum(diagonals, f"{label} HRZ diagonal sum")
        if not math.isfinite(diag_sum) or not diag_sum > 0.0:
            raise SolveFailed(
                f"{label} HRZ diagonal sum must be strictly positive")
        unit_volume = _fsum(
            (weight * det for _shape, weight, det in gauss),
            f"{label} reference volume")
        if not math.isfinite(unit_volume) or not unit_volume > 0.0:
            raise SolveFailed(f"{label} reference volume must be positive")
        for a in range(10):
            ratio = diagonals[a] / diag_sum
            if not math.isfinite(ratio) or not 0.0 < ratio <= 1.0:
                raise SolveFailed(f"{label} HRZ ratio is invalid")
            # Ratio first inside the exponent sum so rho * cp = 1e308 shapes
            # never overflow an intermediate element_capacity product.
            value = _scaled_product(
                ratio, ((unit_volume, 1),) + factors, label)
            if not math.isfinite(value) or not value > 0.0:
                raise SolveFailed(
                    f"{label} lumped diagonal must be strictly positive")
            capacity[a][a] = value
            if value > max_entry:
                max_entry = value
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(f"{label} is subnormal or zero")
    return capacity


def _element_source(shape_integrals, unit_volume, length_scale, source,
                    element_index):
    label = f"element {element_index} volumetric heat source"
    if source == 0.0:
        return [0.0] * 10, 0.0
    factors = ((source, 1), (length_scale, 3))
    vector = []
    for value in shape_integrals:
        item = _scaled_product(value, factors, label)
        if not math.isfinite(item):
            raise SolveFailed(f"{label} nodal vector is not finite")
        vector.append(item)
    total = _scaled_product(unit_volume, factors, label)
    if not math.isfinite(total):
        raise SolveFailed(f"{label} total power is not finite")
    return vector, total


def _parse_fixed_temperatures(raw, n_nodes):
    """Parse a node->temperature mapping or iterable of nodes / pairs."""
    if raw is None:
        return {}
    if isinstance(raw, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_temperatures_K must be a mapping or an iterable of "
            "(node, temperature) pairs or node indices")
    fixed = {}

    def add(raw_node, raw_value):
        node = _index_value(raw_node, n_nodes, "node")
        temperature = _number(raw_value, "fixed temperature")
        old = fixed.get(node)
        if old is not None and old != temperature:
            raise ModelError("conflicting fixed temperatures for node")
        fixed[node] = temperature

    if isinstance(raw, Mapping):
        for raw_node, raw_value in raw.items():
            add(raw_node, raw_value)
        return fixed
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "fixed_temperatures_K must be a mapping or an iterable of "
            "(node, temperature) pairs or node indices") from None
    for entry in entries:
        if isinstance(entry, (str, bytes, bytearray)):
            raise ModelError("invalid fixed_temperatures_K entry")
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ModelError(
                    "fixed_temperatures_K pairs must be (node, temperature)")
            add(entry[0], entry[1])
        else:
            add(entry, 0.0)
    return fixed


def _parse_initial_temperatures(raw, n_nodes):
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "initial_temperatures_K must be a finite number or a sequence "
            "of nodal temperatures")
    if isinstance(raw, Mapping):
        raise ModelError(
            "initial_temperatures_K must be a finite number or a sequence "
            "of nodal temperatures")
    if isinstance(raw, (int, float)):
        value = _number(raw, "initial_temperatures_K")
        return [value] * n_nodes
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "initial_temperatures_K must be a finite number or a sequence "
            "of nodal temperatures") from None
    if len(entries) != n_nodes:
        raise ModelError(
            "initial_temperatures_K sequence length must match n_nodes")
    return [_number(value, "initial temperature") for value in entries]


def _parse_heat_source(raw, n_elements):
    if isinstance(raw, (Mapping, str, bytes, bytearray)):
        if isinstance(raw, (str, bytes, bytearray)):
            raise ModelError(
                "heat_source_W_m3 must be a finite number, a mapping "
                "{element: q} or a sequence of per-element values")
        values = [0.0] * n_elements
        for raw_element, raw_value in raw.items():
            element = _index_value(raw_element, n_elements, "element")
            source = _number(raw_value, "heat_source_W_m3")
            if source != 0.0 and abs(source) < _MIN_NORMAL:
                raise SolveFailed(
                    "heat_source_W_m3 is subnormal and cannot be resolved")
            values[element] = source
        return values
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        source = _number(raw, "heat_source_W_m3")
        if source != 0.0 and abs(source) < _MIN_NORMAL:
            raise SolveFailed(
                "heat_source_W_m3 is subnormal and cannot be resolved")
        return [source] * n_elements
    if isinstance(raw, bool):
        raise ModelError(
            "heat_source_W_m3 must be a finite number, a mapping "
            "{element: q} or a sequence of per-element values")
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "heat_source_W_m3 must be a finite number, a mapping "
            "{element: q} or a sequence of per-element values") from None
    if len(entries) != n_elements:
        raise ModelError(
            "heat_source_W_m3 sequence length must match n_elements")
    values = []
    for value in entries:
        source = _number(value, "heat_source_W_m3")
        if source != 0.0 and abs(source) < _MIN_NORMAL:
            raise SolveFailed(
                "heat_source_W_m3 is subnormal and cannot be resolved")
        values.append(source)
    return values


def _parse_nodal_loads(raw, n_nodes):
    if raw is None:
        return [0.0] * n_nodes
    values = [0.0] * n_nodes
    if isinstance(raw, Mapping):
        for raw_node, raw_value in raw.items():
            node = _index_value(raw_node, n_nodes, "node")
            load = _number(raw_value, "nodal_heat_loads_W")
            if load != 0.0 and abs(load) < _MIN_NORMAL:
                raise SolveFailed(
                    "nodal heat load is subnormal and cannot be resolved")
            values[node] = load
        return values
    if isinstance(raw, (str, bytes, bytearray, bool)):
        raise ModelError(
            "nodal_heat_loads_W must be a mapping or a sequence of nodal "
            "powers")
    try:
        entries = list(raw)
    except TypeError:
        raise ModelError(
            "nodal_heat_loads_W must be a mapping or a sequence of nodal "
            "powers") from None
    if len(entries) != n_nodes:
        raise ModelError(
            "nodal_heat_loads_W sequence length must match n_nodes")
    for index, value in enumerate(entries):
        load = _number(value, "nodal_heat_loads_W")
        if load != 0.0 and abs(load) < _MIN_NORMAL:
            raise SolveFailed(
                "nodal heat load is subnormal and cannot be resolved")
        values[index] = load
    return values


def _check_component_dirichlet(n_nodes, cells, fixed):
    """Require at least one prescribed temperature in every mesh component."""
    adjacency = [[] for _ in range(n_nodes)]
    for cell in cells:
        for node in cell:
            adjacency[node].extend(other for other in cell if other != node)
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
        if node in fixed:
            continue
        free_map[node] = len(free_nodes)
        free_nodes.append(node)
    return free_map, free_nodes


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
                    f"{label} factorisation overflowed f64") from None
            if not math.isfinite(value):
                raise SolveFailed(
                    f"{label} factorisation produced a non-finite value")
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
                    raise SolveFailed(
                        f"{label} factorisation produced a non-finite entry")
    return lower


def _solve_cholesky(lower, rhs):
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        try:
            value = rhs[i] - math.fsum(
                lower[i][k] * y[k] for k in range(i))
        except (OverflowError, ValueError):
            raise SolveFailed("Cholesky solve overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed("Cholesky solve produced a non-finite value")
        y[i] = value / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        try:
            value = y[i] - math.fsum(
                lower[k][i] * x[k] for k in range(i + 1, n))
        except (OverflowError, ValueError):
            raise SolveFailed(
                "Cholesky back-substitution overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed(
                "Cholesky back-substitution produced a non-finite value")
        x[i] = value / lower[i][i]
    if not all(math.isfinite(value) for value in x):
        raise SolveFailed("Cholesky solve produced non-finite values")
    return x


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


def _solve_with_refinement(matrix, rhs, lower, label):
    solution = _solve_cholesky(lower, rhs)
    if not all(math.isfinite(value) for value in solution):
        raise SolveFailed(f"{label} produced a non-finite solution")
    ku = _matvec(matrix, solution, label)
    residual = _scaled_relative_residual(ku, rhs)
    if not math.isfinite(residual):
        raise SolveFailed(f"{label} relative residual is not finite")
    if residual > 1e-13:
        residual_vector = [b - a for a, b in zip(ku, rhs)]
        try:
            correction = _solve_cholesky(lower, residual_vector)
            candidate = [a + b for a, b in zip(solution, correction)]
        except SolveFailed:
            candidate = None
        if candidate is not None and all(
                math.isfinite(value) for value in candidate):
            candidate_ku = _matvec(matrix, candidate, label)
            candidate_residual = _scaled_relative_residual(candidate_ku, rhs)
            if (math.isfinite(candidate_residual)
                    and candidate_residual < residual):
                solution = candidate
                residual = candidate_residual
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
        value = math.ldexp((km * tm * gm) / lm, ke + te + ge - le)
    except (OverflowError, ValueError, ZeroDivisionError):
        raise SolveFailed(
            f"element {element_index} centroid flux overflows f64") from None
    if not math.isfinite(value):
        raise SolveFailed(
            f"element {element_index} centroid flux is not finite")
    if value == 0.0:
        return 0.0
    return value


def _element_centroid_flux(geometry, cell, temperatures, conductivity,
                           element_index):
    from fractions import Fraction

    (length_scale, _gauss, _capacity_gauss,
     (dndx, dndy, dndz), _shape_integrals, _unit_volume) = geometry
    local_t = [temperatures[node] for node in cell]
    ref_f = Fraction(local_t[0])
    shifted_f = [Fraction(value) - ref_f for value in local_t]
    if all(value == 0 for value in shifted_f):
        return (0.0, 0.0, 0.0)
    km, ke = math.frexp(conductivity)
    lm, le = math.frexp(length_scale)
    components = []
    for weights in (dndx, dndy, dndz):
        grad_f = sum(
            (Fraction(weights[k]) * shifted_f[k]
             for k in range(10) if weights[k] != 0.0 and shifted_f[k] != 0),
            Fraction(0),
        )
        if grad_f == 0:
            components.append(0.0)
            continue
        shift = (grad_f.numerator.bit_length()
                 - grad_f.denominator.bit_length())
        if shift >= 0:
            scaled_f = grad_f / (1 << shift)
        else:
            scaled_f = grad_f * (1 << (-shift))
        gm, ge = math.frexp(float(scaled_f))
        try:
            q_val = math.ldexp((-km * gm) / lm, ke + ge + shift - le)
        except OverflowError:
            raise SolveFailed(
                f"element {element_index} centroid flux overflows f64"
            ) from None
        if not math.isfinite(q_val):
            raise SolveFailed(
                f"element {element_index} centroid flux is not finite")
        components.append(0.0 if q_val == 0.0 else q_val)
    return (components[0], components[1], components[2])


def _element_tables(points, cells, conductivity, heat_sources,
                    capacity=None):
    elements = []
    for element_index, cell in enumerate(cells):
        geometry = _element_geometry(points, cell, element_index)
        (length_scale, stiffness_gauss, capacity_gauss,
         _centroid, shape_integrals, unit_volume) = geometry
        stiffness = _element_stiffness(
            stiffness_gauss, conductivity, length_scale, element_index)
        source_vector, source_power = _element_source(
            shape_integrals, unit_volume, length_scale,
            heat_sources[element_index], element_index)
        capacity_matrix = None
        if capacity is not None:
            density, specific_heat, formulation = capacity
            capacity_matrix = _element_capacity(
                capacity_gauss, length_scale, density, specific_heat,
                formulation, element_index)
        elements.append((
            cell, geometry, stiffness, source_vector, source_power,
            capacity_matrix))
    return elements


def _external_loads(elements, n_nodes, nodal_loads):
    terms = [[nodal_loads[node]] if nodal_loads[node] != 0.0 else []
             for node in range(n_nodes)]
    for cell, _geometry, _stiffness, source, _power, _capacity in elements:
        for local_index, node in enumerate(cell):
            value = source[local_index]
            if value != 0.0:
                terms[node].append(value)
    return [
        _fsum(bucket, "assembled external heat load") if bucket else 0.0
        for bucket in terms
    ]


def _assemble_terms(terms, n, label):
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_terms = terms[i]
        row = matrix[i]
        for j in range(n):
            bucket = row_terms[j]
            if bucket is not None:
                row[j] = _fsum(bucket, label)
            if not math.isfinite(row[j]):
                raise SolveFailed(f"assembled {label} is not finite")
    return matrix


def _normalised_matrix(matrix, scale, label, *, allow_zero=False):
    """Scale a matrix entry-by-entry and perform full (i, j) subnormal checks."""
    n = len(matrix)
    max_abs = max(
        (abs(value) for row in matrix for value in row), default=0.0)
    if not math.isfinite(max_abs):
        raise SolveFailed(f"{label} is not finite")
    if max_abs == 0.0 and allow_zero:
        return [[0.0] * n for _ in range(n)]
    if max_abs < _MIN_NORMAL:
        raise SolveFailed(f"{label} is subnormal or zero")
    scaled = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            value = matrix[i][j]
            if not math.isfinite(value):
                raise SolveFailed(f"{label} is not finite")
            if value == 0.0:
                continue
            entry = value / scale
            if not math.isfinite(entry):
                raise SolveFailed(f"normalised {label} is not finite")
            if abs(entry) < _MIN_NORMAL:
                raise SolveFailed(
                    f"normalised {label} entry ({i}, {j}) underflowed to "
                    "subnormal precision")
            scaled[i][j] = entry
    return scaled


def _normalise_coupling(coupling_terms, n_free, scale, label):
    scaled_rows = []
    for i in range(n_free):
        entries = []
        buckets = coupling_terms[i]
        for fixed_node in sorted(buckets):
            value = _fsum(buckets[fixed_node], f"assembled {label}")
            if not math.isfinite(value):
                raise SolveFailed(f"assembled {label} is not finite")
            if value == 0.0:
                continue
            entry = value / scale
            if not math.isfinite(entry):
                raise SolveFailed(f"normalised {label} is not finite")
            if abs(entry) < _MIN_NORMAL:
                raise SolveFailed(
                    f"normalised {label} entry underflowed to subnormal "
                    "precision")
            entries.append((fixed_node, entry))
        scaled_rows.append(entries)
    return scaled_rows


def _normalised_load(value, scale, label):
    if value == 0.0:
        return 0.0
    entry = value / scale
    if not math.isfinite(entry):
        raise SolveFailed(f"normalised {label} is not finite")
    if entry == 0.0 or abs(entry) < _MIN_NORMAL:
        raise SolveFailed(
            f"normalised {label} underflowed to subnormal precision")
    return entry


def solve_thermal_t10(
        mesh: MeshT10,
        *,
        conductivity_W_mK: float,
        fixed_temperatures_K,
        heat_source_W_m3=0.0,
        nodal_heat_loads_W=None,
) -> ThermalT10Result:
    """Solve steady 3D heat conduction on a quadratic T10 mesh.

    ``conductivity_W_mK`` is the isotropic thermal conductivity ``k`` in
    W/(m K).  ``fixed_temperatures_K`` accepts a mapping ``{node: T}`` or an
    iterable of ``(node, T)`` pairs (bare nodes impose ``T = 0``).
    ``heat_source_W_m3`` is a uniform source or a mapping/sequence of
    per-element sources in W/m^3.  ``nodal_heat_loads_W`` are nodal heat
    inflows in W (mapping ``{node: Q}`` or a sequence in node order).  Every
    connected component needs at least one Dirichlet node.  The dense solver
    accepts at most :data:`DENSE_NODE_LIMIT` free temperatures.
    """
    conductivity = _number(conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")

    points, cells = _validate_mesh_t10(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    sources = _parse_heat_source(heat_source_W_m3, n_elements)
    nodal_loads = _parse_nodal_loads(nodal_heat_loads_W, n_nodes)

    # Connectivity is checked before any subnormal material/geometry refusal.
    _check_component_dirichlet(n_nodes, cells, fixed)
    free_map, free_nodes = _free_map(n_nodes, fixed)
    n_free = len(free_nodes)
    if n_free > DENSE_NODE_LIMIT:
        raise ModelError(
            f"n_free_nodes={n_free} exceeds the dense pure-Python thermal T10 "
            f"solver limit of {DENSE_NODE_LIMIT} free nodes")
    if conductivity < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "conductivity_W_mK is subnormal and cannot be resolved")

    elements = _element_tables(points, cells, conductivity, sources)
    external = _external_loads(elements, n_nodes, nodal_loads)

    stiffness_terms = [[None] * n_free for _ in range(n_free)]
    coupling_terms = [{} for _ in range(n_free)]
    for cell, _geometry, stiffness, _source, _power, _capacity in elements:
        local_free = [free_map[node] for node in cell]
        for i in range(10):
            gi = local_free[i]
            if gi < 0:
                continue
            row_terms = stiffness_terms[gi]
            for j in range(10):
                gj = local_free[j]
                value = stiffness[i][j]
                if value == 0.0:
                    continue
                if gj >= 0:
                    bucket = row_terms[gj]
                    if bucket is None:
                        row_terms[gj] = [value]
                    else:
                        bucket.append(value)
                else:
                    node_j = cell[j]
                    bucket = coupling_terms[gi].get(node_j)
                    if bucket is None:
                        coupling_terms[gi][node_j] = [value]
                    else:
                        bucket.append(value)
    stiffness = _assemble_terms(
        stiffness_terms, n_free, "thermal stiffness matrix K_ff")

    solution = []
    relative_residual = 0.0
    if n_free > 0:
        k_abs_max = max(
            (abs(value) for row in stiffness for value in row), default=0.0)
        if not math.isfinite(k_abs_max) or k_abs_max < _MIN_NORMAL:
            raise SolveFailed(
                "stiffness matrix K_ff is subnormal or zero; check material "
                "and geometry")
        k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
        if not math.isfinite(k_scale) or k_scale <= 0.0:
            raise ModelError(
                "stiffness matrix K_ff is degenerate; check Dirichlet "
                "temperatures and element geometry")
        if k_scale < _SUBNORMAL_FLOOR:
            raise SolveFailed(
                "stiffness matrix K_ff is subnormal or zero; check material "
                "and geometry")
        stiffness_scaled = _normalised_matrix(
            stiffness, k_scale, "stiffness matrix K_ff")
        coupling_scaled = _normalise_coupling(
            coupling_terms, n_free, k_scale,
            "prescribed stiffness coupling K_fc")

        rhs_scaled = []
        for i, node in enumerate(free_nodes):
            terms = [_normalised_load(
                external[node], k_scale, "thermal heat load")]
            for fixed_node, scaled_k in coupling_scaled[i]:
                prescribed = fixed[fixed_node]
                if prescribed == 0.0:
                    continue
                try:
                    product = scaled_k * prescribed
                except OverflowError:
                    raise SolveFailed(
                        "prescribed temperature contribution overflowed f64"
                    ) from None
                if not math.isfinite(product):
                    raise SolveFailed(
                        "prescribed temperature contribution is not finite")
                if product == 0.0:
                    raise SolveFailed(
                        "prescribed temperature contribution underflowed f64")
                terms.append(-product)
            rhs_scaled.append(_fsum(
                terms, "assembled scaled right-hand side"))
        lower = _cholesky(stiffness_scaled, "stiffness matrix K_ff")
        if min(lower[i][i] * lower[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "stiffness matrix K_ff is numerically semi-definite; check "
                "Dirichlet temperatures")
        solution, relative_residual = _solve_with_refinement(
            stiffness_scaled, rhs_scaled, lower, "thermal steady system")

    temperatures = [0.0] * n_nodes
    for node in range(n_nodes):
        index = free_map[node]
        temperatures[node] = solution[index] if index >= 0 else fixed[node]
    if not all(math.isfinite(value) for value in temperatures):
        raise SolveFailed("non-finite temperature solution")

    reaction_terms = [
        [-nodal_loads[node]] if nodal_loads[node] != 0.0 else []
        for node in range(n_nodes)
    ]
    for cell, _geometry, stiffness, source, _power, _capacity in elements:
        local_t = [temperatures[node] for node in cell]
        reference = local_t[0]
        shifted = []
        for value in local_t:
            difference = value - reference
            if not math.isfinite(difference):
                raise SolveFailed("element temperature difference overflowed")
            shifted.append(difference)
        any_shifted = any(value != 0.0 for value in shifted)
        for i in range(10):
            terms = []
            if any_shifted:
                for j in range(10):
                    try:
                        terms.append(stiffness[i][j] * shifted[j])
                    except OverflowError:
                        raise SolveFailed(
                            "element conduction reaction overflowed f64"
                        ) from None
            internal = _fsum(
                terms, "element conduction reaction") if any_shifted else 0.0
            if internal != 0.0:
                reaction_terms[cell[i]].append(internal)
            if source[i] != 0.0:
                reaction_terms[cell[i]].append(-source[i])
    reactions = [
        _fsum(bucket, "nodal thermal reaction") if bucket else 0.0
        for bucket in reaction_terms
    ]
    if not all(math.isfinite(value) for value in reactions):
        raise SolveFailed("non-finite nodal thermal reaction")

    total_reactions = _fsum(reactions, "reaction power balance")
    total_loads = _fsum(nodal_loads, "nodal heat load balance")
    total_source = _fsum(
        (record[4] for record in elements),
        "volumetric source power balance") if elements else 0.0
    heat_balance_error = _fsum(
        (total_reactions, total_loads, total_source),
        "global thermal energy balance")
    magnitude_terms = [abs(value) for value in reactions]
    magnitude_terms.extend(abs(value) for value in nodal_loads)
    magnitude_terms.extend(abs(record[4]) for record in elements)
    magnitude = _fsum(
        magnitude_terms, "global thermal energy balance scale") \
        if magnitude_terms else 0.0
    if abs(heat_balance_error) > _EQUILIBRIUM_LIMIT * max(1.0, magnitude):
        raise SolveFailed("global thermal energy balance check failed")

    element_fluxes = []
    for element_index, (cell, geometry, _stiffness, _source, _power,
                        _capacity) in enumerate(elements):
        element_fluxes.append(_element_centroid_flux(
            geometry, cell, temperatures, conductivity, element_index))

    return ThermalT10Result(
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_nodes=n_free,
        conductivity_W_mK=conductivity,
        temperatures_K=tuple(temperatures),
        nodal_heat_reactions_W=tuple(reactions),
        element_fluxes_W_m2=tuple(element_fluxes),
        heat_balance_error_W=heat_balance_error,
        relative_residual=relative_residual,
    )


def solve_thermal_transient_t10(
        mesh: MeshT10,
        *,
        conductivity_W_mK: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        dt_s: float,
        n_steps: int,
        initial_temperatures_K,
        fixed_temperatures_K=None,
        heat_source_W_m3=0.0,
        nodal_heat_loads_W=None,
        scheme: str = "backward_euler",
        capacity_formulation: str = "consistent",
) -> ThermalT10TransientResult:
    """Solve transient 3D heat conduction on a quadratic T10 mesh.

    The semi-discrete system is ``C T_dot + K T = f`` with consistent
    degree-5 Keast capacity or strictly positive HRZ lumped capacity.
    ``dt_s > 0`` and ``1 <= n_steps <= 2000``; ``scheme`` is
    ``"backward_euler"`` or ``"crank_nicolson"``.  Step 0 at ``t = 0`` is
    included.  The effective matrix ``C / dt + theta K`` is pre-scaled and
    factorised once, then reused for every step.
    """
    scheme = _string_option(scheme, "scheme", _SCHEMES)
    capacity_formulation = _string_option(
        capacity_formulation, "capacity_formulation",
        _CAPACITY_FORMULATIONS)
    n_steps_value = _integer_in_range(n_steps, "n_steps", 1, MAX_STEPS)
    dt = _number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    conductivity = _number(conductivity_W_mK, "conductivity_W_mK")
    if not conductivity > 0.0:
        raise ModelError("conductivity_W_mK must be greater than zero")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    specific_heat = _number(specific_heat_J_kgK, "specific_heat_J_kgK")
    if not specific_heat > 0.0:
        raise ModelError("specific_heat_J_kgK must be greater than zero")

    points, cells = _validate_mesh_t10(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    initial = _parse_initial_temperatures(initial_temperatures_K, n_nodes)
    sources = _parse_heat_source(heat_source_W_m3, n_elements)
    nodal_loads = _parse_nodal_loads(nodal_heat_loads_W, n_nodes)

    free_map, free_nodes = _free_map(n_nodes, fixed)
    n_free = len(free_nodes)
    if n_free > DENSE_NODE_LIMIT:
        raise ModelError(
            f"n_free_nodes={n_free} exceeds the dense pure-Python thermal T10 "
            f"solver limit of {DENSE_NODE_LIMIT} free nodes")
    if conductivity < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "conductivity_W_mK is subnormal and cannot be resolved")

    elements = _element_tables(
        points, cells, conductivity, sources,
        capacity=(density, specific_heat, capacity_formulation))
    external = _external_loads(elements, n_nodes, nodal_loads)

    stiffness_terms = [[None] * n_free for _ in range(n_free)]
    capacity_terms = [[None] * n_free for _ in range(n_free)]
    coupling_terms = [{} for _ in range(n_free)]
    for cell, _geometry, stiffness, _source, _power, capacity in elements:
        local_free = [free_map[node] for node in cell]
        for i in range(10):
            gi = local_free[i]
            if gi < 0:
                continue
            row_k = stiffness_terms[gi]
            row_c = capacity_terms[gi]
            for j in range(10):
                gj = local_free[j]
                k_value = stiffness[i][j]
                c_value = capacity[i][j]
                if gj >= 0:
                    if k_value != 0.0:
                        bucket = row_k[gj]
                        if bucket is None:
                            row_k[gj] = [k_value]
                        else:
                            bucket.append(k_value)
                    if c_value != 0.0:
                        bucket = row_c[gj]
                        if bucket is None:
                            row_c[gj] = [c_value]
                        else:
                            bucket.append(c_value)
                elif k_value != 0.0:
                    node_j = cell[j]
                    bucket = coupling_terms[gi].get(node_j)
                    if bucket is None:
                        coupling_terms[gi][node_j] = [k_value]
                    else:
                        bucket.append(k_value)
    stiffness = _assemble_terms(
        stiffness_terms, n_free, "thermal stiffness matrix K_ff")
    capacity = _assemble_terms(
        capacity_terms, n_free, "thermal capacity matrix C_ff")

    theta = 1.0 if scheme == "backward_euler" else 0.5
    one_minus_theta = 1.0 - theta

    effective_scaled = []
    previous_scaled = []
    constant_rhs_scaled = []
    lower = []
    a_scale = 1.0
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
                try:
                    effective_value = _fsum(
                        (c_dt, theta * k_value),
                        "effective transient matrix entry")
                    previous_value = _fsum(
                        (c_dt, -one_minus_theta * k_value),
                        "previous-step matrix entry")
                except OverflowError:
                    raise SolveFailed(
                        "effective transient matrix overflowed f64") from None
                if (not math.isfinite(effective_value)
                        or not math.isfinite(previous_value)):
                    raise SolveFailed(
                        "effective transient matrix is not finite")
                effective[i][j] = effective_value
                previous[i][j] = previous_value
        a_scale = max(abs(effective[i][i]) for i in range(n_free))
        if not math.isfinite(a_scale):
            raise SolveFailed(
                "effective transient matrix scale is not finite")
        if not a_scale > 0.0:
            raise ModelError(
                "effective transient matrix is degenerate; check capacity, "
                "conductivity and Dirichlet temperatures")
        if a_scale < _SUBNORMAL_FLOOR:
            raise SolveFailed(
                "effective transient matrix is subnormal or zero")
        effective_scaled = _normalised_matrix(
            effective, a_scale, "effective transient matrix A_eff")
        previous_scaled = _normalised_matrix(
            previous, a_scale, "previous-step transient matrix B_prev",
            allow_zero=True)
        coupling_scaled = _normalise_coupling(
            coupling_terms, n_free, a_scale,
            "prescribed transient stiffness coupling K_fc")
        for i, node in enumerate(free_nodes):
            terms = [_normalised_load(
                external[node], a_scale, "transient heat load")]
            for fixed_node, scaled_k in coupling_scaled[i]:
                prescribed = fixed[fixed_node]
                if prescribed == 0.0:
                    continue
                try:
                    product = scaled_k * prescribed
                except OverflowError:
                    raise SolveFailed(
                        "prescribed transient temperature contribution "
                        "overflowed f64") from None
                if not math.isfinite(product):
                    raise SolveFailed(
                        "prescribed transient temperature contribution is "
                        "not finite")
                if product == 0.0:
                    raise SolveFailed(
                        "prescribed transient temperature contribution "
                        "underflowed f64")
                terms.append(-product)
            constant_rhs_scaled.append(_fsum(
                terms, "scaled transient constant right-hand side"))
        lower = _cholesky(
            effective_scaled, "effective transient matrix")
        if min(lower[i][i] * lower[i][i]
               for i in range(n_free)) <= _PIVOT_LIMIT:
            raise ModelError(
                "effective transient matrix is numerically semi-definite; "
                "check capacity and Dirichlet temperatures")

    full_temperatures = list(initial)
    for node in range(n_nodes):
        if free_map[node] < 0:
            full_temperatures[node] = fixed[node]
    if not all(math.isfinite(value) for value in full_temperatures):
        raise SolveFailed("non-finite initial temperature")

    def compute_fluxes(values):
        fluxes = []
        for element_index, (cell, geometry, _stiffness, _source, _power,
                            _capacity) in enumerate(elements):
            fluxes.append(_element_centroid_flux(
                geometry, cell, values, conductivity, element_index))
        return tuple(fluxes)

    def make_step(index, time_s, values, residual):
        if not math.isfinite(time_s):
            raise SolveFailed("transient time overflowed f64")
        if not all(math.isfinite(value) for value in values):
            raise SolveFailed("non-finite transient nodal temperature")
        if not math.isfinite(residual):
            raise SolveFailed("non-finite transient residual")
        return ThermalT10TransientStep(
            step_index=index,
            time_s=time_s,
            temperatures_K=tuple(values),
            element_fluxes_W_m2=compute_fluxes(values),
            relative_residual=residual,
        )

    steps = [make_step(0, 0.0, full_temperatures, 0.0)]
    max_relative_residual = 0.0
    free_previous = [full_temperatures[node] for node in free_nodes]
    for step_index in range(1, n_steps_value + 1):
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
            free_next, residual = _solve_with_refinement(
                effective_scaled, rhs_scaled, lower,
                f"thermal transient step {step_index}")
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
        if residual > max_relative_residual:
            max_relative_residual = residual
        steps.append(make_step(
            step_index, time_s, full_temperatures, residual))

    return ThermalT10TransientResult(
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_nodes=n_free,
        conductivity_W_mK=conductivity,
        density_kg_m3=density,
        specific_heat_J_kgK=specific_heat,
        capacity_formulation=capacity_formulation,
        scheme=scheme,
        dt_s=dt,
        n_steps=n_steps_value,
        max_relative_residual=max_relative_residual,
        steps=tuple(steps),
    )
