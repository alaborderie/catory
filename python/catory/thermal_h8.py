"""Steady and transient 3D heat conduction on H8 hexahedra.

The module is a pure-standard-library dense finite element solver for small
and moderate three-dimensional meshes of 8-node hexahedra in the standard VTK
``VTK_HEXAHEDRON = 12`` node ordering.  The isoparametric trilinear formulation
uses exact 2x2x2 Gauss integration for the conductivity matrix
``integral k (grad N)^T (grad N) dV``, the consistent or row-sum lumped
thermal capacity matrix ``integral rho cp N^T N dV`` and the consistent
volumetric source vector ``integral q N dV``.

Element geometry is recentered on its first node and normalised by its
characteristic length, so a translation by ``2**52`` leaves the element
matrices unchanged.  The Jacobian determinant is checked at all eight
vertices, the centroid and the eight Gauss points.  Local matrix factors are
combined with ``frexp``/``ldexp`` to avoid intermediate overflow or underflow.
The reduced system is solved with a scaled Cholesky factorisation, one
iterative-refinement pass and strict a-posteriori residual and energy-balance
checks.  Steady problems require at least one Dirichlet node in every mesh
component; transient problems support backward Euler and Crank-Nicolson with
one factorisation of ``C/dt + theta K`` for the whole history.  The dense
solver is deliberately limited to 300 free thermal DOFs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import stat
import sys
import tempfile
import xml.etree.ElementTree as ET

from . import _check
from .errors import ModelError, SolveFailed
from .h8 import MeshH8, _validate_mesh_h8

DENSE_DOF_LIMIT = 300
VTK_HEXAHEDRON = 12
_RESIDUAL_LIMIT = 1e-10
_ENERGY_LIMIT = 1e-8
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_MAX_STEPS = 2000
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

_SCHEMES = ("backward_euler", "crank_nicolson")
_CAPACITY_FORMULATIONS = ("consistent", "lumped")

# VTK_HEXAHEDRON = 12 node ordering in natural coordinates (xi, eta, zeta).
_SIGNS = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

# 2x2x2 Gauss quadrature on [-1, 1]^3; each weight is 1.0 (sum = 8).
_GAUSS_COORD = 1.0 / math.sqrt(3.0)
_GAUSS_POINTS = tuple(
    (sx * _GAUSS_COORD, sy * _GAUSS_COORD, sz * _GAUSS_COORD)
    for sx in (-1.0, 1.0)
    for sy in (-1.0, 1.0)
    for sz in (-1.0, 1.0)
)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError, TypeError):
        return False


def _sum(values, label):
    """Protected ``math.fsum``: arithmetic failure becomes ``SolveFailed``."""
    try:
        value = math.fsum(values)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} overflowed the finite f64 range") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    return value


def _non_bool_index(value, count, name):
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        index = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if not 0 <= index < count:
        raise ModelError(f"{name} index is out of range 0..{count - 1}")
    return int(index)


@dataclass(frozen=True)
class ThermalH8Result:
    """Result of a steady 3D heat-conduction analysis on an H8 mesh."""

    temperatures_K: tuple[float, ...]
    reactions_W: tuple[float, ...]
    element_fluxes_W_m2: tuple[tuple[float, float, float], ...]
    relative_residual: float
    energy_balance_W: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_result(self)
        return {
            "temperatures_K": list(self.temperatures_K),
            "reactions_W": list(self.reactions_W),
            "element_fluxes_W_m2": [
                list(row) for row in self.element_fluxes_W_m2],
            "relative_residual": self.relative_residual,
            "energy_balance_W": self.energy_balance_W,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }

    def write_vtu(self, mesh, path):
        """Write temperatures, reactions and centroid fluxes as VTK XML.

        Cells use type 12 (VTK_HEXAHEDRON).  Symbolic links on the target path
        or any of its parent directories, and the shared heavy lock
        ``/tmp/catory-heavy.lock``, are refused.  The input mesh is never
        modified.
        """
        _validate_result(self)
        if not isinstance(mesh, MeshH8):
            raise ModelError("mesh must be a catory.MeshH8")
        points, cells = _validate_mesh_h8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the H8 thermal result")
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
        if target.is_symlink() or any(
                parent.is_symlink() for parent in target.parents):
            raise ModelError("refusing to write VTU through a symbolic link")
        normalized = Path(os.path.abspath(raw_path))
        lock = Path(os.path.abspath(os.fspath(_HEAVY_LOCK)))
        if normalized == lock or lock in normalized.parents:
            raise ModelError(
                "refusing to write VTU over the heavy lock "
                "/tmp/catory-heavy.lock")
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
                ("temperature_K", [(value,) for value in self.temperatures_K]),
                ("reaction_W", [(value,) for value in self.reactions_W])):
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
            " ".join(map(repr, row)) for row in self.element_fluxes_W_m2) + "\n"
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
            str(8 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_HEXAHEDRON) for _ in cells) + "\n"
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
class ThermalH8TransientStep:
    """One implicit thermal time step, including step 0 at ``t = 0``."""

    step: int
    time_s: float
    temperatures_K: tuple[float, ...]
    min_temperature_K: float
    max_temperature_K: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_step(self)
        return {
            "step": self.step,
            "time_s": self.time_s,
            "temperatures_K": list(self.temperatures_K),
            "min_temperature_K": self.min_temperature_K,
            "max_temperature_K": self.max_temperature_K,
            "relative_residual": self.relative_residual,
        }


@dataclass(frozen=True)
class ThermalH8TransientResult:
    """Result of a transient 3D heat-conduction analysis on an H8 mesh."""

    steps: tuple[ThermalH8TransientStep, ...]
    dt_s: float
    scheme: str
    capacity_formulation: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_transient_result(self)
        return {
            "steps": [step.to_dict() for step in self.steps],
            "dt_s": self.dt_s,
            "scheme": self.scheme,
            "capacity_formulation": self.capacity_formulation,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
        }


def _validate_counter(value, name):
    if type(value) is not int or not 0 <= value <= 10**9:
        raise ModelError(
            f"{name} must be a non-negative integer no larger than 10**9")


def _validate_scalar_array(rows, count, name):
    if not isinstance(rows, (tuple, list)):
        raise ModelError(f"invalid {name} storage")
    if len(rows) != count:
        raise ModelError(f"{name} length does not match {count}")
    for value in rows:
        if not _finite(value):
            raise ModelError(f"non-finite {name} entry")


def _validate_result(result):
    if not isinstance(result, ThermalH8Result):
        raise ModelError("invalid H8 thermal result object")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _validate_counter(getattr(result, name), name)
    _validate_scalar_array(result.temperatures_K, result.n_nodes,
                           "temperatures_K")
    _validate_scalar_array(result.reactions_W, result.n_nodes, "reactions_W")
    rows = result.element_fluxes_W_m2
    if not isinstance(rows, (tuple, list)):
        raise ModelError("invalid element_fluxes_W_m2 storage")
    if len(rows) != result.n_elements:
        raise ModelError(
            "element_fluxes_W_m2 length does not match n_elements")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("element flux rows must be (qx, qy, qz)")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite heat flux in H8 thermal result")
    if not _finite(result.relative_residual) or result.relative_residual < 0.0:
        raise ModelError(
            "relative_residual must be finite and non-negative")
    if not _finite(result.energy_balance_W):
        raise ModelError("energy_balance_W must be finite")


def _validate_step(step, n_nodes=None):
    if not isinstance(step, ThermalH8TransientStep):
        raise ModelError("invalid H8 thermal transient step object")
    _validate_counter(step.step, "step")
    if not _finite(step.time_s) or step.time_s < 0.0:
        raise ModelError("time_s must be finite and non-negative")
    temperatures = step.temperatures_K
    if not isinstance(temperatures, (tuple, list)):
        raise ModelError("invalid temperatures_K storage")
    if n_nodes is not None and len(temperatures) != n_nodes:
        raise ModelError("temperatures_K length does not match n_nodes")
    if not temperatures:
        raise ModelError("temperatures_K must not be empty")
    for value in temperatures:
        if not _finite(value):
            raise ModelError("non-finite temperature in H8 transient step")
    for name in ("min_temperature_K", "max_temperature_K"):
        if not _finite(getattr(step, name)):
            raise ModelError(f"{name} must be finite")
    if step.min_temperature_K > step.max_temperature_K:
        raise ModelError(
            "min_temperature_K must not exceed max_temperature_K")
    if (step.min_temperature_K != min(temperatures)
            or step.max_temperature_K != max(temperatures)):
        raise ModelError(
            "min_temperature_K and max_temperature_K must match temperatures_K")
    if not _finite(step.relative_residual) or step.relative_residual < 0.0:
        raise ModelError(
            "relative_residual must be finite and non-negative")


def _validate_transient_result(result):
    if not isinstance(result, ThermalH8TransientResult):
        raise ModelError("invalid H8 thermal transient result object")
    if result.scheme not in _SCHEMES:
        raise ModelError(
            "scheme must be 'backward_euler' or 'crank_nicolson'")
    if result.capacity_formulation not in _CAPACITY_FORMULATIONS:
        raise ModelError(
            "capacity_formulation must be 'consistent' or 'lumped'")
    if not _finite(result.dt_s) or not result.dt_s > 0.0:
        raise ModelError("dt_s must be finite and positive")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _validate_counter(getattr(result, name), name)
    steps = result.steps
    if not isinstance(steps, (tuple, list)) or not steps:
        raise ModelError("invalid transient steps storage")
    previous_time = -1.0
    for index, step in enumerate(steps):
        _validate_step(step, result.n_nodes)
        if step.step != index:
            raise ModelError("transient steps must be numbered consecutively")
        if step.time_s < previous_time:
            raise ModelError("transient step times must be non-decreasing")
        previous_time = step.time_s


def _natural_derivatives(xi, eta, zeta):
    dxi = []
    deta = []
    dzeta = []
    for sx, sy, sz in _SIGNS:
        dxi.append(0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta))
        deta.append(0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta))
        dzeta.append(0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta))
    return dxi, deta, dzeta


def _scaled_shape_data(xs, ys, zs, xi, eta, zeta, element_index):
    """Shape gradients and determinant on recentered, scaled coordinates."""
    dxi, deta, dzeta = _natural_derivatives(xi, eta, zeta)
    message = f"element {element_index} has a non-finite Jacobian"
    try:
        dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(8))
        dx_deta = math.fsum(deta[k] * xs[k] for k in range(8))
        dx_dzeta = math.fsum(dzeta[k] * xs[k] for k in range(8))
        dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(8))
        dy_deta = math.fsum(deta[k] * ys[k] for k in range(8))
        dy_dzeta = math.fsum(dzeta[k] * ys[k] for k in range(8))
        dz_dxi = math.fsum(dxi[k] * zs[k] for k in range(8))
        dz_deta = math.fsum(deta[k] * zs[k] for k in range(8))
        dz_dzeta = math.fsum(dzeta[k] * zs[k] for k in range(8))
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
            "H8 hexahedron)")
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
    dndx_hat = tuple(
        inv00 * dxi[k] + inv10 * deta[k] + inv20 * dzeta[k]
        for k in range(8))
    dndy_hat = tuple(
        inv01 * dxi[k] + inv11 * deta[k] + inv21 * dzeta[k]
        for k in range(8))
    dndz_hat = tuple(
        inv02 * dxi[k] + inv12 * deta[k] + inv22 * dzeta[k]
        for k in range(8))
    if not all(math.isfinite(value)
               for value in dndx_hat + dndy_hat + dndz_hat):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx_hat, dndy_hat, dndz_hat, det


def _element_geometry(points, cell, element_index):
    """Recenter and scale an H8 element, checking all 17 Jacobian points."""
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

    # Check the 8 vertices and the centroid, retaining the centroid gradients.
    centroid = None
    for point in _SIGNS + ((0.0, 0.0, 0.0),):
        data = _scaled_shape_data(
            xs, ys, zs, point[0], point[1], point[2], element_index)
        if point == (0.0, 0.0, 0.0):
            centroid = data[:3]
    gauss = []
    for xi, eta, zeta in _GAUSS_POINTS:
        dndx, dndy, dndz, det_hat = _scaled_shape_data(
            xs, ys, zs, xi, eta, zeta, element_index)
        shape = tuple(
            0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta)
            for sx, sy, sz in _SIGNS)
        gauss.append((shape, dndx, dndy, dndz, det_hat))
    return length_scale, tuple(gauss), centroid


def _factor_product(*items):
    """Combine ``value**power`` factors through ``frexp`` exponents."""
    mantissa = 1.0
    exponent = 0
    for value, power in items:
        m, e = math.frexp(value)
        if m == 0.0:
            return 0.0, 0
        mantissa *= m ** power
        exponent += e * power
    return mantissa, exponent


def _check_factor(mantissa, exponent, label):
    try:
        value = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(f"{label} overflows the finite f64 range") from None
    if not math.isfinite(value):
        raise SolveFailed(f"{label} is not finite")
    if not value > 0.0 or value < _SUBNORMAL_FLOOR:
        raise SolveFailed(f"{label} is subnormal or zero")
    return value


def _scaled_entry(value, mantissa, exponent, label):
    if value == 0.0:
        return 0.0
    m, e = math.frexp(value)
    try:
        scaled = math.ldexp(m * mantissa, e + exponent)
    except OverflowError:
        raise SolveFailed(f"{label} overflows the finite f64 range") from None
    if not math.isfinite(scaled):
        raise SolveFailed(f"{label} is not finite")
    return scaled


def _element_stiffness(gauss, length_scale, conductivity, element_index):
    label = f"element {element_index} thermal stiffness"
    factor_m, factor_e = _factor_product(
        (conductivity, 1), (length_scale, 1))
    _check_factor(factor_m, factor_e, label)
    dimless = [[0.0] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(a, 8):
            terms = [
                ((dndx[a] * dndx[b] + dndy[a] * dndy[b]
                  + dndz[a] * dndz[b]) * det_hat)
                for _shape, dndx, dndy, dndz, det_hat in gauss]
            value = _sum(terms, label)
            dimless[a][b] = value
            dimless[b][a] = value
    stiffness = [[0.0] * 8 for _ in range(8)]
    max_entry = 0.0
    for a in range(8):
        for b in range(a, 8):
            value = 0.5 * (dimless[a][b] + dimless[b][a])
            scaled = _scaled_entry(value, factor_m, factor_e, label)
            stiffness[a][b] = scaled
            stiffness[b][a] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"{label} is subnormal or zero (max entry {max_entry!r})")
    return stiffness, max_entry


def _element_capacity(gauss, length_scale, density, specific_heat,
                      formulation, element_index):
    label = f"element {element_index} thermal capacity"
    integral = [[0.0] * 8 for _ in range(8)]
    for a in range(8):
        for b in range(a, 8):
            value = _sum(
                [shape[a] * shape[b] * det_hat
                 for shape, _dx, _dy, _dz, det_hat in gauss], label)
            if not math.isfinite(value) or value <= 0.0:
                raise SolveFailed(
                    f"{label} has a non-positive or non-finite mass integral")
            integral[a][b] = value
            integral[b][a] = value
    factor_m, factor_e = _factor_product(
        (density, 1), (specific_heat, 1), (length_scale, 3))
    _check_factor(factor_m, factor_e, label)
    capacity = [[0.0] * 8 for _ in range(8)]
    max_entry = 0.0
    if formulation == "consistent":
        for a in range(8):
            for b in range(a, 8):
                scaled = _scaled_entry(
                    integral[a][b], factor_m, factor_e, label)
                capacity[a][b] = scaled
                capacity[b][a] = scaled
                magnitude = abs(scaled)
                if magnitude > max_entry:
                    max_entry = magnitude
    else:  # strictly positive row-sum lumping
        for a in range(8):
            row_sum = _sum((integral[a][b] for b in range(8)), label)
            if not math.isfinite(row_sum) or not row_sum > 0.0:
                raise SolveFailed(
                    f"{label} lumped row sum must be strictly positive")
            scaled = _scaled_entry(row_sum, factor_m, factor_e, label)
            if not math.isfinite(scaled) or not scaled > 0.0:
                raise SolveFailed(
                    f"{label} lumped diagonal must be strictly positive")
            capacity[a][a] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(f"{label} is not finite")
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"{label} is subnormal or zero (max entry {max_entry!r})")
    return capacity


def _element_source(gauss, length_scale, source, element_index):
    label = f"element {element_index} volumetric heat source"
    if source == 0.0:
        return [0.0] * 8, 0.0
    shape_integrals = [
        _sum([shape[a] * det_hat
              for shape, _dx, _dy, _dz, det_hat in gauss], label)
        for a in range(8)]
    volume_integral = _sum(
        [det_hat for _shape, _dx, _dy, _dz, det_hat in gauss], label)
    factor_m, factor_e = _factor_product(
        (source, 1), (length_scale, 3))
    vector = [
        _scaled_entry(value, factor_m, factor_e, label)
        for value in shape_integrals]
    total = _scaled_entry(volume_integral, factor_m, factor_e, label)
    if any(not math.isfinite(value) for value in vector):
        raise SolveFailed(f"{label} nodal vector is not finite")
    if not math.isfinite(total):
        raise SolveFailed(f"{label} total power is not finite")
    return vector, total


def _parse_fixed_temperatures(fixed_temperatures_K, n_nodes):
    """Parse node->temperature mapping or iterable of nodes / pairs."""
    fixed = {}
    if isinstance(fixed_temperatures_K, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_temperatures_K must be a mapping or an iterable of "
            "(node, temperature) pairs or node indices")
    if isinstance(fixed_temperatures_K, Mapping):
        entries = []
        for raw_node, raw_value in fixed_temperatures_K.items():
            node = _non_bool_index(raw_node, n_nodes, "node")
            value = _check.number(raw_value, "fixed temperature")
            entries.append((node, value))
    else:
        try:
            entries = list(fixed_temperatures_K)
        except TypeError:
            raise ModelError(
                "fixed_temperatures_K must be a mapping or an iterable of "
                "(node, temperature) pairs or node indices") from None
        parsed = []
        for entry in entries:
            if isinstance(entry, (str, bytes, bytearray)):
                raise ModelError("invalid fixed_temperatures_K entry")
            if isinstance(entry, (tuple, list)):
                if len(entry) != 2:
                    raise ModelError(
                        "fixed_temperatures_K entries must be node indices or "
                        "(node, temperature) pairs")
                node = _non_bool_index(entry[0], n_nodes, "node")
                value = _check.number(entry[1], "fixed temperature")
                parsed.append((node, value))
            elif isinstance(entry, bool):
                raise ModelError(
                    "fixed_temperatures_K nodes must be integers (bool)")
            else:
                node = _non_bool_index(entry, n_nodes, "node")
                parsed.append((node, 0.0))
        entries = parsed
    for node, value in entries:
        fixed[node] = value
    return fixed


def _parse_nodal_fluxes(nodal_fluxes_W, n_nodes):
    values = [0.0] * n_nodes
    if nodal_fluxes_W is None:
        return values
    if isinstance(nodal_fluxes_W, (str, bytes, bytearray)):
        raise ModelError(
            "nodal_fluxes_W must be a mapping or a sequence of nodal powers")
    if isinstance(nodal_fluxes_W, Mapping):
        for raw_node, raw_value in nodal_fluxes_W.items():
            node = _non_bool_index(raw_node, n_nodes, "node")
            values[node] += _check.number(raw_value, "nodal flux")
    else:
        try:
            entries = list(nodal_fluxes_W)
        except TypeError:
            raise ModelError(
                "nodal_fluxes_W must be a mapping or a sequence of nodal "
                "powers") from None
        if len(entries) > n_nodes:
            raise ModelError("nodal_fluxes_W sequence is longer than n_nodes")
        if len(entries) < n_nodes:
            raise ModelError(
                "nodal_fluxes_W sequence must have n_nodes entries")
        for index, raw_value in enumerate(entries):
            values[index] = _check.number(raw_value, "nodal flux")
    if any(not math.isfinite(value) for value in values):
        raise SolveFailed("nodal flux sum overflowed the finite f64 range")
    return values


def _parse_heat_source(heat_source_W_m3, n_elements):
    if not isinstance(heat_source_W_m3, (Mapping, str, bytes, bytearray)):
        if isinstance(heat_source_W_m3, (int, float)) and not isinstance(
                heat_source_W_m3, bool):
            value = _check.number(heat_source_W_m3, "heat_source_W_m3")
            return [value] * n_elements
    if isinstance(heat_source_W_m3, (str, bytes, bytearray)):
        raise ModelError(
            "heat_source_W_m3 must be a finite number, a mapping "
            "{element: q} or a sequence of per-element values")
    if isinstance(heat_source_W_m3, Mapping):
        values = [0.0] * n_elements
        for raw_element, raw_value in heat_source_W_m3.items():
            element = _non_bool_index(raw_element, n_elements, "element")
            values[element] = _check.number(raw_value, "heat_source_W_m3")
        return values
    try:
        entries = list(heat_source_W_m3)
    except TypeError:
        raise ModelError(
            "heat_source_W_m3 must be a finite number, a mapping "
            "{element: q} or a sequence of per-element values") from None
    if len(entries) != n_elements:
        raise ModelError(
            "heat_source_W_m3 sequence length must match n_elements")
    return [_check.number(value, "heat_source_W_m3") for value in entries]


def _parse_initial_temperatures(initial_temperatures_K, n_nodes):
    if (isinstance(initial_temperatures_K, (int, float))
            and not isinstance(initial_temperatures_K, bool)):
        value = _check.number(initial_temperatures_K,
                              "initial_temperatures_K")
        return [value] * n_nodes
    if isinstance(initial_temperatures_K, (str, bytes, bytearray)):
        raise ModelError(
            "initial_temperatures_K must be a finite number, a mapping "
            "{node: T} or a sequence of nodal temperatures")
    if isinstance(initial_temperatures_K, Mapping):
        values = [0.0] * n_nodes
        for raw_node, raw_value in initial_temperatures_K.items():
            node = _non_bool_index(raw_node, n_nodes, "node")
            values[node] = _check.number(raw_value, "initial temperature")
        return values
    try:
        entries = list(initial_temperatures_K)
    except TypeError:
        raise ModelError(
            "initial_temperatures_K must be a finite number, a mapping "
            "{node: T} or a sequence of nodal temperatures") from None
    if len(entries) != n_nodes:
        raise ModelError(
            "initial_temperatures_K sequence length must match n_nodes")
    return [_check.number(value, "initial temperature") for value in entries]


def _check_component_dirichlet(points, cells, fixed):
    """Require at least one prescribed temperature in every mesh component."""
    n_nodes = len(points)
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
    n_free = 0
    for node in range(n_nodes):
        if node not in fixed:
            free_map[node] = n_free
            n_free += 1
    return free_map, n_free


def _matvec(matrix, vector, label="matrix-vector product"):
    result = []
    for row in matrix:
        value = _sum((a * b for a, b in zip(row, vector)), label)
        result.append(value)
    return result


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
                raise ModelError(
                    f"{label} factorisation produced a non-finite pivot")
            if i == j:
                if not value > 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot {value!r} at DOF {i}); a component may be "
                        "unconstrained, check Dirichlet temperatures")
                lower_i[j] = math.sqrt(value)
            else:
                lower_i[j] = value / lower_j[j]
                if not math.isfinite(lower_i[j]):
                    raise ModelError(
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


def _scaled_relative_residual(ku, rhs):
    """Relative residual normalised directly by max(max|Ku|, max|rhs|)."""
    max_ku = max((abs(value) for value in ku), default=0.0)
    max_rhs = max((abs(value) for value in rhs), default=0.0)
    if not (math.isfinite(max_ku) and math.isfinite(max_rhs)):
        return math.inf
    s = max(max_ku, max_rhs)
    if s == 0.0:
        return 0.0
    ku_scaled = [value / s for value in ku]
    rhs_scaled = [value / s for value in rhs]
    numerator = [a - b for a, b in zip(ku_scaled, rhs_scaled)]
    numerator_norm = math.hypot(*numerator)
    denominator = (math.hypot(*ku_scaled)
                   + math.hypot(*rhs_scaled))
    if not math.isfinite(denominator) or denominator == 0.0:
        return math.inf
    if not math.isfinite(numerator_norm):
        return math.inf
    return numerator_norm / denominator


def _solve_with_refinement(matrix_n, rhs_n, lower, label):
    solution = _solve_cholesky(lower, rhs_n)
    ku = _matvec(matrix_n, solution, label)
    residual = _scaled_relative_residual(ku, rhs_n)
    if not math.isfinite(residual):
        raise SolveFailed(f"{label} relative residual is not finite")
    # Single iterative-refinement pass with the already factorised matrix.
    residual_vector = [b - a for a, b in zip(ku, rhs_n)]
    correction = _solve_cholesky(lower, residual_vector)
    candidate = [a + b for a, b in zip(solution, correction)]
    if all(math.isfinite(value) for value in candidate):
        candidate_ku = _matvec(matrix_n, candidate, label)
        candidate_residual = _scaled_relative_residual(candidate_ku, rhs_n)
        if (math.isfinite(candidate_residual)
                and candidate_residual <= residual):
            solution = candidate
            ku = candidate_ku
            residual = candidate_residual
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"{label} relative residual {residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value) for value in solution):
        raise SolveFailed(f"{label} produced a non-finite solution")
    return solution, residual


def _centroid_flux(k, grad_unit, t_scale, length_scale, element_index):
    if grad_unit == 0.0 or t_scale == 0.0:
        return 0.0
    try:
        gm, ge = math.frexp(-grad_unit)
        tm, te = math.frexp(t_scale)
        km, ke = math.frexp(k)
        lm, le = math.frexp(length_scale)
        value = math.ldexp((km * tm * gm) / lm, ke + te + ge - le)
    except (OverflowError, ValueError, ZeroDivisionError):
        raise SolveFailed(
            f"element {element_index} centroid flux overflows f64") from None
    if not math.isfinite(value):
        raise SolveFailed(
            f"element {element_index} centroid flux is not finite")
    return value


def _element_centroid_flux(geometry, cell, temperatures, k, element_index):
    _length_scale, _gauss, (dndx, dndy, dndz) = geometry
    local_t = [temperatures[node] for node in cell]
    # Subtract a local reference because the interpolation gradients sum to
    # zero; this keeps a large constant temperature from cancelling gradients.
    reference = local_t[0]
    shifted = []
    for value in local_t:
        diff = value - reference
        if not math.isfinite(diff):
            raise SolveFailed(
                f"element {element_index} temperature difference overflowed")
        shifted.append(diff)
    t_scale = max((abs(value) for value in shifted), default=0.0)
    if t_scale == 0.0:
        return (0.0, 0.0, 0.0)
    unit_shifted = [value / t_scale for value in shifted]
    components = []
    for weights in (dndx, dndy, dndz):
        try:
            grad_unit = math.fsum(
                weights[node] * unit_shifted[node] for node in range(8))
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"element {element_index} centroid gradient overflowed f64"
            ) from None
        if not math.isfinite(grad_unit):
            raise SolveFailed(
                f"element {element_index} centroid gradient is not finite")
        components.append(_centroid_flux(
            k, grad_unit, t_scale, geometry[0], element_index))
    return tuple(components)


def _reaction_residual(element_K, element_sources, cells, temperatures,
                       nodal_fluxes):
    reactions = [0.0] * len(temperatures)
    for element_index, (cell, stiffness, source) in enumerate(
            zip(cells, element_K, element_sources)):
        local_t = [temperatures[node] for node in cell]
        reference = local_t[0]
        shifted = [value - reference for value in local_t]
        for local_index, node in enumerate(cell):
            internal = _sum(
                (stiffness[local_index][j] * shifted[j]
                 for j in range(8)),
                f"element {element_index} reaction")
            try:
                contribution = internal - source[local_index]
                reactions[node] += contribution
            except OverflowError:
                raise SolveFailed(
                    "thermal reaction sum overflowed f64") from None
            if not math.isfinite(reactions[node]):
                raise SolveFailed("thermal reaction is not finite")
    for node, flux in enumerate(nodal_fluxes):
        try:
            reactions[node] -= flux
        except OverflowError:
            raise SolveFailed("thermal reaction sum overflowed f64") from None
        if not math.isfinite(reactions[node]):
            raise SolveFailed("thermal reaction is not finite")
    return reactions


def _element_tables(points, cells, conductivity, heat_sources,
                    capacity=None):
    elements = []
    for element_index, cell in enumerate(cells):
        geometry = _element_geometry(points, cell, element_index)
        length_scale, gauss, _centroid = geometry
        stiffness, _max_entry = _element_stiffness(
            gauss, length_scale, conductivity, element_index)
        source_vector, source_power = _element_source(
            gauss, length_scale, heat_sources[element_index], element_index)
        capacity_matrix = None
        if capacity is not None:
            density, specific_heat, formulation = capacity
            capacity_matrix = _element_capacity(
                gauss, length_scale, density, specific_heat, formulation,
                element_index)
        elements.append(
            (cell, geometry, stiffness, source_vector, source_power,
             capacity_matrix))
    return elements


def _validate_positive(value, name):
    number = _check.number(value, name)
    if not number > 0.0:
        raise ModelError(f"{name} must be greater than zero")
    return number


def solve_thermal_h8(
        mesh: MeshH8,
        *,
        conductivity_W_mK: float,
        fixed_temperatures_K: Mapping[int, float] | Sequence = (),
        heat_source_W_m3: float | Mapping[int, float] | Sequence[float] = 0.0,
        nodal_fluxes_W: Mapping[int, float] | Sequence[float] | None = None,
) -> ThermalH8Result:
    """Solve steady 3D heat conduction on an H8 mesh.

    ``fixed_temperatures_K`` maps nodes to Dirichlet temperatures or lists
    node indices with temperature zero.  ``heat_source_W_m3`` is either a
    uniform volumetric source, a ``{element: q}`` mapping, or a sequence of
    per-element sources.  ``nodal_fluxes_W`` are positive heat powers entering
    the solid, as a ``{node: P}`` mapping or a sequence of nodal powers.
    Returns an immutable ``ThermalH8Result`` whose energy balance satisfies
    ``sum(reactions_W) + sum(nodal_fluxes_W) + sum(volumetric sources) = 0``.
    """
    conductivity = _validate_positive(conductivity_W_mK, "conductivity_W_mK")
    points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    if not fixed:
        raise ModelError(
            "steady thermal analysis requires at least one Dirichlet "
            "temperature")
    heat_sources = _parse_heat_source(heat_source_W_m3, n_elements)
    nodal_fluxes = _parse_nodal_fluxes(nodal_fluxes_W, n_nodes)
    _check_component_dirichlet(points, cells, fixed)

    free_map, n_free = _free_map(n_nodes, fixed)
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python H8 thermal "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")

    elements = _element_tables(
        points, cells, conductivity, heat_sources)
    element_K = [record[2] for record in elements]
    element_sources = [record[3] for record in elements]
    source_powers = [record[4] for record in elements]

    stiffness = [[0.0] * n_free for _ in range(n_free)]
    for cell, _geometry, local_K, _source, _power, _capacity in elements:
        local_free = [free_map[node] for node in cell]
        for a in range(8):
            ia = local_free[a]
            if ia < 0:
                continue
            for b in range(8):
                ib = local_free[b]
                if ib >= 0:
                    stiffness[ia][ib] += local_K[a][b]
                    if not math.isfinite(stiffness[ia][ib]):
                        raise SolveFailed(
                            "assembled thermal stiffness has non-finite "
                            "entries")
    if any(not math.isfinite(value) for row in stiffness for value in row):
        raise SolveFailed("assembled thermal stiffness has non-finite entries")

    solution = []
    relative_residual = 0.0
    if n_free:
        k_scale = max(abs(stiffness[i][i]) for i in range(n_free))
        if not math.isfinite(k_scale):
            raise SolveFailed("thermal stiffness scale is not finite")
        if not k_scale > 0.0:
            raise ModelError(
                "thermal stiffness matrix K_ff is degenerate; check Dirichlet "
                "temperatures and element geometry")
        if k_scale < _SUBNORMAL_FLOOR:
            raise SolveFailed("thermal stiffness matrix K_ff is subnormal")
        stiffness_n = [
            [value / k_scale for value in row] for row in stiffness]
        rhs_terms = [[] for _ in range(n_free)]
        for cell, _geometry, local_K, source, _power, _capacity in elements:
            local_free = [free_map[node] for node in cell]
            for a in range(8):
                ia = local_free[a]
                if ia < 0:
                    continue
                if source[a] != 0.0:
                    scaled_src = source[a] / k_scale
                    if not math.isfinite(scaled_src):
                        raise SolveFailed(
                            "normalised thermal source is not finite")
                    rhs_terms[ia].append(scaled_src)
                for b in range(8):
                    ib = local_free[b]
                    if ib < 0:
                        prescribed = fixed[cell[b]]
                        if prescribed != 0.0 and local_K[a][b] != 0.0:
                            scaled_k = local_K[a][b] / k_scale
                            try:
                                term = -scaled_k * prescribed
                            except OverflowError:
                                raise SolveFailed(
                                    "thermal Dirichlet load overflowed f64"
                                ) from None
                            if not math.isfinite(term):
                                raise SolveFailed(
                                    "thermal Dirichlet load is not finite")
                            rhs_terms[ia].append(term)
        for node, flux in enumerate(nodal_fluxes):
            index = free_map[node]
            if index >= 0 and flux != 0.0:
                scaled_flux = flux / k_scale
                if not math.isfinite(scaled_flux):
                    raise SolveFailed(
                        "normalised thermal nodal flux is not finite")
                rhs_terms[index].append(scaled_flux)
        rhs_n = [
            _sum(terms, "normalised thermal load vector") if terms else 0.0
            for terms in rhs_terms]
        if (any(not math.isfinite(value)
                for row in stiffness_n for value in row)
                or any(not math.isfinite(value) for value in rhs_n)):
            raise SolveFailed("normalised thermal system is not finite")
        lower = _cholesky(stiffness_n, "thermal conductivity matrix K_ff")
        solution, relative_residual = _solve_with_refinement(
            stiffness_n, rhs_n, lower, "thermal steady system")

    temperatures = [0.0] * n_nodes
    for node in range(n_nodes):
        index = free_map[node]
        temperatures[node] = solution[index] if index >= 0 else fixed[node]
    if any(not math.isfinite(value) for value in temperatures):
        raise SolveFailed("non-finite temperature solution")

    reactions = _reaction_residual(
        element_K, element_sources, cells, temperatures, nodal_fluxes)
    element_fluxes = []
    for element_index, cell in enumerate(cells):
        element_fluxes.append(_element_centroid_flux(
            elements[element_index][1], cell, temperatures, conductivity,
            element_index))

    reaction_sum = _sum(reactions, "thermal reaction balance")
    flux_sum = _sum(nodal_fluxes, "thermal nodal flux balance")
    source_sum = _sum(source_powers, "thermal source balance")
    energy_balance = _sum(
        (reaction_sum, flux_sum, source_sum), "thermal energy balance")
    scale = (
        _sum((abs(value) for value in reactions), "thermal reaction scale")
        + _sum((abs(value) for value in nodal_fluxes),
               "thermal nodal flux scale")
        + _sum((abs(value) for value in source_powers),
               "thermal source scale"))
    if scale == 0.0:
        if energy_balance != 0.0:
            raise SolveFailed("open thermal energy balance")
    elif abs(energy_balance) > _ENERGY_LIMIT * scale:
        raise SolveFailed(
            f"open thermal energy balance: {energy_balance!r} W")

    result = ThermalH8Result(
        temperatures_K=tuple(temperatures),
        reactions_W=tuple(reactions),
        element_fluxes_W_m2=tuple(element_fluxes),
        relative_residual=relative_residual,
        energy_balance_W=energy_balance,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )
    _validate_result(result)
    return result


def solve_thermal_transient_h8(
        mesh: MeshH8,
        *,
        conductivity_W_mK: float,
        density_kg_m3: float,
        specific_heat_J_kgK: float,
        fixed_temperatures_K: Mapping[int, float] | Sequence = (),
        initial_temperatures_K: float | Mapping[int, float] | Sequence[float] = 0.0,
        heat_source_W_m3: float | Mapping[int, float] | Sequence[float] = 0.0,
        nodal_fluxes_W: Mapping[int, float] | Sequence[float] | None = None,
        dt_s: float,
        n_steps: int,
        scheme: str = "backward_euler",
        capacity_formulation: str = "consistent",
) -> ThermalH8TransientResult:
    """Solve transient 3D heat conduction on an H8 mesh.

    The implicit scheme is ``backward_euler`` (theta = 1) or
    ``crank_nicolson`` (theta = 0.5) with a consistent or row-sum lumped
    capacity matrix.  One Cholesky factorisation of ``C/dt + theta K`` is
    used for all steps.  Step 0 is the initial temperature field and is
    included in ``steps``, so ``len(steps) == n_steps + 1``.
    """
    if not isinstance(scheme, str) or scheme not in _SCHEMES:
        raise ModelError(
            "scheme must be 'backward_euler' or 'crank_nicolson' "
            f"({type(scheme).__name__})")
    if (not isinstance(capacity_formulation, str)
            or capacity_formulation not in _CAPACITY_FORMULATIONS):
        raise ModelError(
            "capacity_formulation must be 'consistent' or 'lumped' "
            f"({type(capacity_formulation).__name__})")
    if isinstance(n_steps, bool):
        raise ModelError(
            f"n_steps must be an integer ({type(n_steps).__name__})")
    try:
        steps_count = operator.index(n_steps)
    except TypeError:
        raise ModelError(
            f"n_steps must be an integer ({type(n_steps).__name__})") from None
    if not 1 <= steps_count <= _MAX_STEPS:
        raise ModelError(
            f"n_steps must be between 1 and {_MAX_STEPS}")
    dt = _check.number(dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    conductivity = _validate_positive(conductivity_W_mK, "conductivity_W_mK")
    density = _validate_positive(density_kg_m3, "density_kg_m3")
    specific_heat = _validate_positive(
        specific_heat_J_kgK, "specific_heat_J_kgK")

    points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _parse_fixed_temperatures(fixed_temperatures_K, n_nodes)
    heat_sources = _parse_heat_source(heat_source_W_m3, n_elements)
    nodal_fluxes = _parse_nodal_fluxes(nodal_fluxes_W, n_nodes)
    initial = _parse_initial_temperatures(initial_temperatures_K, n_nodes)

    free_map, n_free = _free_map(n_nodes, fixed)
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python H8 thermal "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")

    elements = _element_tables(
        points, cells, conductivity, heat_sources,
        capacity=(density, specific_heat, capacity_formulation))
    theta = 1.0 if scheme == "backward_euler" else 0.5
    try:
        inv_dt = 1.0 / dt
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed("dt_s is too small for the finite f64 range") from None
    if not math.isfinite(inv_dt):
        raise SolveFailed("dt_s is too small for the finite f64 range")

    effective = [[0.0] * n_free for _ in range(n_free)]
    for cell, _geometry, local_K, _source, _power, local_C in elements:
        local_free = [free_map[node] for node in cell]
        for a in range(8):
            ia = local_free[a]
            if ia < 0:
                continue
            for b in range(8):
                ib = local_free[b]
                if ib < 0:
                    continue
                try:
                    capacity_dt = local_C[a][b] * inv_dt
                    value = capacity_dt + theta * local_K[a][b]
                except OverflowError:
                    raise SolveFailed(
                        "transient effective matrix overflowed f64"
                    ) from None
                if not math.isfinite(value):
                    raise SolveFailed(
                        "transient effective matrix is not finite")
                effective[ia][ib] += value
                if not math.isfinite(effective[ia][ib]):
                    raise SolveFailed(
                        "transient effective matrix is not finite")
    if any(not math.isfinite(value) for row in effective for value in row):
        raise SolveFailed("transient effective matrix is not finite")

    lower = None
    effective_n = []
    a_scale = 0.0
    if n_free:
        a_scale = max(abs(effective[i][i]) for i in range(n_free))
        if not math.isfinite(a_scale):
            raise SolveFailed("transient effective matrix scale is not finite")
        if not a_scale > 0.0:
            raise ModelError(
                "transient effective matrix is degenerate; check capacity, "
                "conductivity and Dirichlet temperatures")
        effective_n = [
            [value / a_scale for value in row] for row in effective]
        lower = _cholesky(
            effective_n, "thermal transient effective matrix")

    steps = []
    steps.append(ThermalH8TransientStep(
        step=0,
        time_s=0.0,
        temperatures_K=tuple(initial),
        min_temperature_K=min(initial),
        max_temperature_K=max(initial),
        relative_residual=0.0,
    ))
    previous = list(initial)
    for step_number in range(1, steps_count + 1):
        rhs_n = [0.0] * n_free
        if n_free:
            rhs_terms = [[] for _ in range(n_free)]
            for element_index, record in enumerate(elements):
                cell, _geometry, local_K, source, _power, local_C = record
                local_prev = [previous[node] for node in cell]
                local_free = [free_map[node] for node in cell]
                for a in range(8):
                    ia = local_free[a]
                    if ia < 0:
                        continue
                    for b in range(8):
                        node_b = cell[b]
                        try:
                            capacity_dt_n = (local_C[a][b] * inv_dt) / a_scale
                            local_k_n = local_K[a][b] / a_scale
                            prev_term = (
                                capacity_dt_n
                                - (1.0 - theta) * local_k_n
                            ) * local_prev[b]
                            next_fixed_term = 0.0
                            if free_map[node_b] < 0:
                                next_fixed_term = (
                                    capacity_dt_n + theta * local_k_n
                                ) * fixed[node_b]
                            term = prev_term - next_fixed_term
                        except OverflowError:
                            raise SolveFailed(
                                "transient right-hand side overflowed f64"
                            ) from None
                        if not math.isfinite(term):
                            raise SolveFailed(
                                "transient right-hand side is not finite")
                        rhs_terms[ia].append(term)
                    if source[a] != 0.0:
                        scaled_src = source[a] / a_scale
                        if not math.isfinite(scaled_src):
                            raise SolveFailed(
                                "transient right-hand side is not finite")
                        rhs_terms[ia].append(scaled_src)
            for node, flux in enumerate(nodal_fluxes):
                index = free_map[node]
                if index >= 0 and flux != 0.0:
                    scaled_flux = flux / a_scale
                    if not math.isfinite(scaled_flux):
                        raise SolveFailed(
                            "transient right-hand side is not finite")
                    rhs_terms[index].append(scaled_flux)
            rhs_n = [
                _sum(terms, "normalised transient right-hand side")
                if terms else 0.0
                for terms in rhs_terms]
            if any(not math.isfinite(value) for value in rhs_n):
                raise SolveFailed(
                    "normalised transient right-hand side is not finite")
            solution, residual = _solve_with_refinement(
                effective_n, rhs_n, lower,
                f"thermal transient step {step_number}")
        else:
            solution = []
            residual = 0.0
        next_temperature = [0.0] * n_nodes
        for node in range(n_nodes):
            index = free_map[node]
            next_temperature[node] = (
                solution[index] if index >= 0 else fixed[node])
        if any(not math.isfinite(value) for value in next_temperature):
            raise SolveFailed("non-finite transient temperature solution")
        try:
            time_s = step_number * dt
        except OverflowError:
            raise SolveFailed("transient time exceeds the finite f64 range"
                              ) from None
        if not math.isfinite(time_s):
            raise SolveFailed("transient time is not finite")
        steps.append(ThermalH8TransientStep(
            step=step_number,
            time_s=time_s,
            temperatures_K=tuple(next_temperature),
            min_temperature_K=min(next_temperature),
            max_temperature_K=max(next_temperature),
            relative_residual=residual,
        ))
        previous = next_temperature

    result = ThermalH8TransientResult(
        steps=tuple(steps),
        dt_s=dt,
        scheme=scheme,
        capacity_formulation=capacity_formulation,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
    )
    _validate_transient_result(result)
    return result
