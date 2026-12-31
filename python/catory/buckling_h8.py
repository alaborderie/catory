"""Linear 3D buckling of linear elastic H8 hexahedral meshes, pure Python.

The module is a self-contained dense solver for small and moderate
three-dimensional meshes of 8-node hexahedra in the standard VTK
``VTK_HEXAHEDRON = 12`` node ordering.  It performs the linear elastic
prebuckling analysis through :func:`catory.h8.solve_h8`, recovers the exact
prebuckling stress tensor at every 2x2x2 Gauss point from the element
displacements on recentered, length-normalised coordinates, and assembles the
consistent geometric stiffness

    G_e = integral (grad N)^T sigma_0 (grad N) dV,    K_g,e = G_e (x) I_3.

The symmetric generalised eigenproblem

    (K_ff + lambda K_g_ff) phi = 0

is solved through the Cholesky transformation of ``K_ff / k_scale`` and the
scaled geometric matrix ``K_g_ff / g_scale``:

    B y = mu y,   B = -L^-1 (K_g_ff / g_scale) L^-T,

diagonalised by cyclic Jacobi rotations whose tolerance is capped at
``min(tol, 1e-12)``.  Positive modes (``mu > 1e-12 * max |mu|``, independent
of the user tolerance) give ``lambda = (k_scale / g_scale) / mu`` sorted by
increasing load factor.  All ratios are combined with ``frexp``/``ldexp`` so
extreme scales neither overflow nor underflow silently.  Every mode is refined
against the exact assembled matrices, checked with a scaled relative residual
(never through ``0.5 / s``), normalised to ``max(|phi|) = 1`` with a
deterministic sign, and verified for K-orthogonality.

The dense solver is limited to 240 free DOFs, accepts only homogeneous zero
supports, requires at least one non-zero free nodal force, rejects any
register ``SolveFailed`` when ``K`` or ``K_g`` is subnormal or when a non-zero
diagonal of a scaled matrix is subnormal, and never modifies the input mesh.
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

from . import _check
from .errors import ModelError, SolveFailed
from .h8 import H8Result, MeshH8, _validate_mesh_h8, solve_h8

DENSE_DOF_LIMIT = 240
VTK_HEXAHEDRON = 12
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_SYMMETRY_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-12
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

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


@dataclass(frozen=True)
class H8BucklingMode:
    """One 3D H8 buckling mode normalised to max(|phi|) = 1."""

    mode_index: int
    load_factor: float
    relative_residual: float
    displacements: tuple[tuple[float, float, float], ...]

    def to_dict(self):
        _validate_mode(self)
        return {
            "mode_index": self.mode_index,
            "load_factor": self.load_factor,
            "relative_residual": self.relative_residual,
            "displacements": [list(row) for row in self.displacements],
        }


@dataclass(frozen=True)
class H8BucklingResult:
    """Result of a linear 3D buckling analysis on an H8 mesh."""

    modes: tuple[H8BucklingMode, ...]
    prebuckling: H8Result
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    n_requested_modes: int
    max_relative_residual: float
    max_orthogonality_error: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_result(self)
        payload = {
            "modes": [mode.to_dict() for mode in self.modes],
            "prebuckling": self.prebuckling.to_dict(),
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "n_requested_modes": self.n_requested_modes,
            "max_relative_residual": self.max_relative_residual,
            "max_orthogonality_error": self.max_orthogonality_error,
        }
        _validate_json_payload(payload)
        return payload

    def write_vtu(self, mesh, path, *, mode_index=1):
        """Write one buckling mode as VTK XML using type 12 (VTK_HEXAHEDRON).

        Symbolic links on the target or any parent directory, non-regular
        targets (FIFO, directory, device), absent parent directories, control
        characters in the path and the shared heavy lock
        ``/tmp/catory-heavy.lock`` are refused.  The file is written through a
        temporary sibling and atomically replaced so hardlink aliases are
        preserved.  The input mesh is never modified.
        """
        _validate_result(self)
        if not isinstance(mesh, MeshH8):
            raise ModelError("mesh must be a catory.MeshH8")
        points, cells = _validate_mesh_h8(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the H8 buckling result")
        if isinstance(mode_index, bool):
            raise ModelError(
                f"mode_index must be an integer ({type(mode_index).__name__})")
        try:
            index = operator.index(mode_index)
        except TypeError:
            raise ModelError(
                f"mode_index must be an integer "
                f"({type(mode_index).__name__})") from None
        if not 1 <= index <= len(self.modes):
            raise ModelError(
                f"mode_index is out of range 1..{len(self.modes)}")
        mode = self.modes[index - 1]
        _validate_mode(mode)
        if len(mode.displacements) != self.n_nodes:
            raise ModelError(
                "mode displacements length does not match n_nodes")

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
        fields = ET.SubElement(grid, "FieldData")
        for name, value in (
                ("mode_index", float(mode.mode_index)),
                ("load_factor", mode.load_factor),
                ("relative_residual", mode.relative_residual)):
            array = ET.SubElement(
                fields, "DataArray", type="Float64", Name=name,
                NumberOfTuples="1", format="ascii")
            array.text = repr(float(value))
        piece = ET.SubElement(
            grid, "Piece", NumberOfPoints=str(len(points)),
            NumberOfCells=str(len(cells)))
        point_parent = ET.SubElement(piece, "PointData")
        displacement_array = ET.SubElement(
            point_parent, "DataArray",
            {"type": "Float64", "Name": "mode_displacement_m",
             "NumberOfComponents": "3", "ComponentName0": "X",
             "ComponentName1": "Y", "ComponentName2": "Z",
             "format": "ascii"})
        displacement_array.text = "\n" + "\n".join(
            " ".join(map(repr, row)) for row in mode.displacements) + "\n"
        ET.SubElement(piece, "CellData")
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


def _validate_counter(value, name):
    if type(value) is not int or not 0 <= value <= 10**9:
        raise ModelError(
            f"{name} must be a non-negative integer no larger than 10**9")


def _validate_mode(mode):
    if not isinstance(mode, H8BucklingMode):
        raise ModelError("invalid H8 buckling mode object")
    _validate_counter(mode.mode_index, "mode_index")
    if mode.mode_index < 1:
        raise ModelError("mode_index must be at least 1")
    if not _finite(mode.load_factor) or not mode.load_factor > 0.0:
        raise ModelError("load_factor must be finite and positive")
    if (not _finite(mode.relative_residual)
            or mode.relative_residual < 0.0):
        raise ModelError(
            "relative_residual must be finite and non-negative")
    rows = mode.displacements
    if not isinstance(rows, (tuple, list)):
        raise ModelError("invalid displacements storage")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("displacements rows must be (ux, uy, uz)")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite displacement in H8 buckling mode")


def _validate_prebuckling(static):
    if not isinstance(static, H8Result):
        raise ModelError("prebuckling must be a catory.H8Result")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _validate_counter(getattr(static, name), f"prebuckling.{name}")
    if not _finite(static.relative_residual) or not static.relative_residual >= 0.0:
        raise ModelError("prebuckling relative_residual must be finite and non-negative")
    if (not isinstance(static.displacements, (tuple, list))
            or len(static.displacements) != static.n_nodes):
        raise ModelError(
            "prebuckling displacements length does not match n_nodes")
    for row in static.displacements:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("prebuckling displacement rows must be triples")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite prebuckling displacement")
    if (not isinstance(static.reactions, (tuple, list))
            or len(static.reactions) != static.n_nodes):
        raise ModelError("prebuckling reactions length does not match n_nodes")
    for row in static.reactions:
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ModelError("prebuckling reaction rows must be triples")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite prebuckling reaction")
    if (not isinstance(static.element_stresses_Pa, (tuple, list))
            or len(static.element_stresses_Pa) != static.n_elements):
        raise ModelError(
            "prebuckling stress count does not match n_elements")
    for row in static.element_stresses_Pa:
        if not isinstance(row, (tuple, list)) or len(row) != 7:
            raise ModelError("prebuckling stress rows must have 7 values")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite prebuckling stress")
    for name in ("sum_fx_N", "sum_fy_N", "sum_fz_N",
                 "sum_mx_Nm", "sum_my_Nm", "sum_mz_Nm"):
        if not _finite(getattr(static, name)):
            raise ModelError(f"prebuckling {name} must be finite")


def _validate_result(result):
    if not isinstance(result, H8BucklingResult):
        raise ModelError("invalid H8 buckling result object")
    for name in ("n_nodes", "n_elements", "n_free_dofs",
                 "n_requested_modes"):
        _validate_counter(getattr(result, name), name)
    if (not _finite(result.max_relative_residual)
            or result.max_relative_residual < 0.0):
        raise ModelError(
            "max_relative_residual must be finite and non-negative")
    if (not _finite(result.max_orthogonality_error)
            or result.max_orthogonality_error < 0.0):
        raise ModelError(
            "max_orthogonality_error must be finite and non-negative")
    _validate_prebuckling(result.prebuckling)
    if result.prebuckling.n_nodes != result.n_nodes:
        raise ModelError("prebuckling node count does not match result")
    if result.prebuckling.n_elements != result.n_elements:
        raise ModelError("prebuckling element count does not match result")
    modes = result.modes
    if not isinstance(modes, (tuple, list)):
        raise ModelError("invalid modes storage")
    if len(modes) != result.n_requested_modes:
        raise ModelError("mode count does not match n_requested_modes")
    for mode in modes:
        _validate_mode(mode)
        if len(mode.displacements) != result.n_nodes:
            raise ModelError(
                "mode displacements length does not match n_nodes")


def _validate_json_payload(value):
    """Reject non-finite floats and integer JSON counters outside 0..1e9."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ModelError("JSON object keys must be strings")
            _validate_json_payload(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_payload(item)
    elif isinstance(value, bool):
        raise ModelError("unexpected boolean in JSON payload")
    elif isinstance(value, int):
        if not 0 <= value <= 10**9:
            raise ModelError("JSON integer counter is outside 0..10**9")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ModelError("non-finite float in JSON payload")
    elif isinstance(value, str):
        pass
    elif value is None:
        pass
    else:
        raise ModelError("non-JSON value in payload")


def _positive_integer(value, name, maximum=None):
    if isinstance(value, bool):
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})")
    try:
        result = operator.index(value)
    except TypeError:
        raise ModelError(
            f"{name} must be an integer ({type(value).__name__})") from None
    if result < 1:
        raise ModelError(f"{name} must be at least 1")
    if maximum is not None and result > maximum:
        raise ModelError(f"{name} is too large")
    return result


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y", "z"):
            raise ModelError("axis must be 'x', 'y', 'z', 0, 1 or 2")
        return "xyz".index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be an integer 0, 1 or 2 ({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            "axis must be 'x', 'y', 'z', 0, 1 or 2") from None
    if axis not in (0, 1, 2):
        raise ModelError("axis must be 'x', 'y', 'z', 0, 1 or 2")
    return int(axis)


def _dof_from_entry(entry, n_nodes, label):
    if isinstance(entry, (str, bytes, bytearray)):
        raise ModelError(f"invalid {label} entry ({type(entry).__name__})")
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        raise ModelError(
            f"{label} entries must be (node, axis) pairs "
            f"({type(entry).__name__})")
    raw_node, raw_axis = entry
    if isinstance(raw_node, bool):
        raise ModelError(
            f"node index must be an integer ({type(raw_node).__name__})")
    try:
        node = operator.index(raw_node)
    except TypeError:
        raise ModelError(
            f"node index must be an integer ({type(raw_node).__name__})") from None
    if not 0 <= node < n_nodes:
        raise ModelError(f"node index is out of range 0..{n_nodes - 1}")
    return (int(node), _axis_index(raw_axis))


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes):
    """Normalise mappings or sequences of homogeneous `(node, axis)` supports."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of "
            "(node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            number = _check.number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "buckling analysis requires homogeneous fixed "
                    "displacements (value 0)")
            entries.append(key)
    else:
        try:
            entries = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
    fixed = set()
    for entry in entries:
        fixed.add(_dof_from_entry(entry, n_nodes, "fixed_dofs"))
    return fixed


def _nodal_forces_full(raw, n_nodes):
    """Validate nodal forces and return the assembled full DOF vector."""
    n_total = 3 * n_nodes
    if raw is None:
        return [0.0] * n_total
    if (isinstance(raw, (str, bytes, bytearray))
            or not isinstance(raw, Mapping)):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to force values "
            "or None")
    terms = [[] for _ in range(n_total)]
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        term = _check.number(value, "nodal_forces")
        terms[3 * dof[0] + dof[1]].append(term)
    forces = []
    for bucket in terms:
        if not bucket:
            forces.append(0.0)
            continue
        try:
            total = math.fsum(bucket)
        except (OverflowError, ValueError):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry") from None
        if not math.isfinite(total):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry")
        forces.append(total)
    return forces


def _recentered_copy(points, cells):
    try:
        x0, y0, z0 = points[0]
        shifted = tuple(
            (x - x0, y - y0, z - z0) for x, y, z in points)
    except (OverflowError, TypeError):
        raise ModelError(
            "mesh coordinates overflow while recentering") from None
    if not all(math.isfinite(value) for row in shifted for value in row):
        raise ModelError("mesh coordinates overflow while recentering")
    return MeshH8(points=shifted, cells=tuple(cells))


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
    dndx = tuple(
        inv00 * dxi[k] + inv10 * deta[k] + inv20 * dzeta[k]
        for k in range(8))
    dndy = tuple(
        inv01 * dxi[k] + inv11 * deta[k] + inv21 * dzeta[k]
        for k in range(8))
    dndz = tuple(
        inv02 * dxi[k] + inv12 * deta[k] + inv22 * dzeta[k]
        for k in range(8))
    if not all(math.isfinite(value) for value in dndx + dndy + dndz):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx, dndy, dndz, det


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

    for xi, eta, zeta in _SIGNS + ((0.0, 0.0, 0.0),):
        _scaled_shape_data(xs, ys, zs, xi, eta, zeta, element_index)
    gauss = []
    for xi, eta, zeta in _GAUSS_POINTS:
        dndx, dndy, dndz, det_hat = _scaled_shape_data(
            xs, ys, zs, xi, eta, zeta, element_index)
        gauss.append((dndx, dndy, dndz, det_hat))
    return length_scale, tuple(gauss)


def _elastic_constants(young, poisson):
    try:
        factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        c11 = factor * (1.0 - poisson)
        c12 = factor * poisson
        c44 = young / (2.0 * (1.0 + poisson))
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed(
            "elastic stiffness coefficients outside the finite f64 range"
        ) from None
    if not all(math.isfinite(value) for value in (c11, c12, c44)):
        raise SolveFailed(
            "elastic stiffness coefficients outside the finite f64 range")
    if c44 == 0.0 or c11 == 0.0:
        raise SolveFailed(
            "elastic stiffness coefficients underflowed to zero")
    return c11, c12, c44


def _element_stiffness(gauss, length_scale, c11, c12, c44, element_index):
    d_scale = max(abs(c11), abs(c12), abs(c44))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise SolveFailed(
            f"element {element_index} has degenerate constitutive matrix")
    d11 = c11 / d_scale
    d12 = c12 / d_scale
    d44 = c44 / d_scale
    dimless = [[0.0] * 24 for _ in range(24)]
    for dndx, dndy, dndz, det_hat in gauss:
        b = [[0.0] * 24 for _ in range(6)]
        for k in range(8):
            i0 = 3 * k
            i1 = i0 + 1
            i2 = i0 + 2
            dx = dndx[k]
            dy = dndy[k]
            dz = dndz[k]
            b[0][i0] = dx
            b[1][i1] = dy
            b[2][i2] = dz
            b[3][i0] = dy
            b[3][i1] = dx
            b[4][i1] = dz
            b[4][i2] = dy
            b[5][i0] = dz
            b[5][i2] = dx
        db = [[0.0] * 24 for _ in range(6)]
        for j in range(24):
            b0 = b[0][j]
            b1 = b[1][j]
            b2 = b[2][j]
            db[0][j] = d11 * b0 + d12 * (b1 + b2)
            db[1][j] = d11 * b1 + d12 * (b0 + b2)
            db[2][j] = d11 * b2 + d12 * (b0 + b1)
            db[3][j] = d44 * b[3][j]
            db[4][j] = d44 * b[4][j]
            db[5][j] = d44 * b[5][j]
        for i in range(24):
            row_b = [b[r][i] for r in range(6)]
            if all(value == 0.0 for value in row_b):
                continue
            row = dimless[i]
            for j in range(24):
                value = (
                    row_b[0] * db[0][j] + row_b[1] * db[1][j]
                    + row_b[2] * db[2][j] + row_b[3] * db[3][j]
                    + row_b[4] * db[4][j] + row_b[5] * db[5][j])
                row[j] += det_hat * value

    lm, le = math.frexp(length_scale)
    dm, de = math.frexp(d_scale)
    stiffness = [[0.0] * 24 for _ in range(24)]
    max_entry = 0.0
    message = (
        f"element {element_index} stiffness is outside the finite f64 range")
    for i in range(24):
        for j in range(i, 24):
            value = 0.5 * (dimless[i][j] + dimless[j][i])
            if value == 0.0:
                scaled = 0.0
            else:
                vm, ve = math.frexp(value)
                try:
                    scaled = math.ldexp(vm * lm * dm, ve + le + de)
                except OverflowError:
                    raise SolveFailed(message) from None
            if not math.isfinite(scaled):
                raise SolveFailed(message)
            stiffness[i][j] = scaled
            stiffness[j][i] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(message)
    if max_entry < sys.float_info.min:
        raise SolveFailed(
            f"element {element_index} stiffness is subnormal or zero "
            f"(max entry {max_entry!r})")
    return stiffness


def _element_geometric_stiffness(
        gauss, u_nodes, c11, c12, c44, element_index):
    """Exact 8x8 scalar geometric stiffness integral on Gauss 2x2x2."""
    ux = [u_nodes[k][0] for k in range(8)]
    uy = [u_nodes[k][1] for k in range(8)]
    uz = [u_nodes[k][2] for k in range(8)]
    integral = [[0.0] * 8 for _ in range(8)]
    for dndx, dndy, dndz, det_hat in gauss:
        try:
            exx = math.fsum(dndx[k] * ux[k] for k in range(8))
            eyy = math.fsum(dndy[k] * uy[k] for k in range(8))
            ezz = math.fsum(dndz[k] * uz[k] for k in range(8))
            gxy = math.fsum(
                dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(8))
            gyz = math.fsum(
                dndz[k] * uy[k] + dndy[k] * uz[k] for k in range(8))
            gzx = math.fsum(
                dndx[k] * uz[k] + dndz[k] * ux[k] for k in range(8))
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"element {element_index} prestress strain overflowed f64"
            ) from None
        if not all(math.isfinite(value) for value in (
                exx, eyy, ezz, gxy, gyz, gzx)):
            raise SolveFailed(
                f"element {element_index} prestress strain is not finite")
        sxx = c11 * exx + c12 * (eyy + ezz)
        syy = c11 * eyy + c12 * (exx + ezz)
        szz = c11 * ezz + c12 * (exx + eyy)
        sxy = c44 * gxy
        syz = c44 * gyz
        sxz = c44 * gzx
        if not all(math.isfinite(value) for value in (
                sxx, syy, szz, sxy, syz, sxz)):
            raise SolveFailed(
                f"element {element_index} prestress is not finite")
        transformed = []
        for k in range(8):
            gx = dndx[k]
            gy = dndy[k]
            gz = dndz[k]
            transformed.append((
                sxx * gx + sxy * gy + sxz * gz,
                sxy * gx + syy * gy + syz * gz,
                sxz * gx + syz * gy + szz * gz,
            ))
        for i in range(8):
            gx = dndx[i]
            gy = dndy[i]
            gz = dndz[i]
            if gx == 0.0 and gy == 0.0 and gz == 0.0:
                continue
            row = integral[i]
            for j in range(i, 8):
                sg = transformed[j]
                try:
                    value = det_hat * math.fsum((
                        gx * sg[0], gy * sg[1], gz * sg[2]))
                except (OverflowError, ValueError):
                    raise SolveFailed(
                        f"element {element_index} geometric stiffness "
                        "overflowed f64") from None
                if not math.isfinite(value):
                    raise SolveFailed(
                        f"element {element_index} geometric stiffness is "
                        "not finite")
                updated = row[j] + value
                if not math.isfinite(updated):
                    raise SolveFailed(
                        f"element {element_index} geometric stiffness "
                        "overflowed f64")
                row[j] = updated
    for i in range(8):
        for j in range(i + 1, 8):
            integral[j][i] = integral[i][j]
    return integral


def _check_rigid_body_constraints(points, cells, fixed):
    """Verify every connected component suppresses all 6 rigid 3D modes."""
    n_nodes = len(points)
    adj = [set() for _ in range(n_nodes)]
    for cell in cells:
        for a in cell:
            for b in cell:
                if a != b:
                    adj[a].add(b)
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start] or not adj[start]:
            continue
        component = []
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adj[node]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        origin = points[component[0]]
        try:
            offsets = [
                (
                    points[node][0] - origin[0],
                    points[node][1] - origin[1],
                    points[node][2] - origin[2],
                )
                for node in component
            ]
        except (OverflowError, TypeError):
            raise ModelError(
                "connected component has non-finite coordinates") from None
        if not all(math.isfinite(value)
                   for row in offsets for value in row):
            raise ModelError("connected component has non-finite coordinates")
        scale = max(
            max(abs(value) for value in row) for row in offsets)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError(
                "connected component has degenerate coordinates")
        rows = []
        for node, (dx, dy, dz) in zip(component, offsets):
            dx /= scale
            dy /= scale
            dz /= scale
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, 0.0, 0.0, dz, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, 0.0, -dz, 0.0, dx])
            if (node, 2) in fixed:
                rows.append([0.0, 0.0, 1.0, dy, -dx, 0.0])
        if len(rows) < 6:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(6):
            pivot_row = max(
                range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= 1e-10:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_p = 1.0 / pivot
            prow = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_p
                if factor != 0.0:
                    for c in range(col, 6):
                        rows[r][c] -= factor * prow[c]
            rank += 1
            if rank == 6:
                break
        if rank < 6:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


def _symmetrise(matrix, label):
    n = len(matrix)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = matrix[i]
        for j in range(i, n):
            value = 0.5 * (row_i[j] + matrix[j][i])
            if not math.isfinite(value):
                raise SolveFailed(f"{label} is not finite")
            result[i][j] = value
            result[j][i] = value
    return result


def _all_finite(matrix):
    return all(math.isfinite(value) for row in matrix for value in row)


def _matrix_max_abs(matrix):
    best = 0.0
    for row in matrix:
        for value in row:
            if not math.isfinite(value):
                return math.inf
            magnitude = abs(value)
            if magnitude > best:
                best = magnitude
    return best


def _check_scaled_diagonal(original, scaled, label):
    for i in range(len(scaled)):
        if original[i][i] != 0.0 and abs(scaled[i][i]) < sys.float_info.min:
            raise SolveFailed(
                f"{label} has a non-zero diagonal entry below the normal "
                "f64 range")


def _cholesky(matrix, label):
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
                if (not math.isfinite(value) or not value > 0.0
                        or value <= _PIVOT_LIMIT):
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot at DOF {i}); a mechanism or unconstrained "
                        "rigid-body mode is present, check fixed_dofs")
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


def _solve_lower_columns(lower, matrix):
    n = len(lower)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = list(matrix[i])
        lower_i = lower[i]
        for k in range(i):
            factor = lower_i[k]
            if factor == 0.0:
                continue
            previous = result[k]
            for column in range(n):
                row[column] -= factor * previous[column]
                if not math.isfinite(row[column]):
                    raise SolveFailed("forward substitution overflowed f64")
        divisor = lower_i[i]
        if divisor == 0.0:
            raise SolveFailed("forward substitution encountered a zero pivot")
        for column in range(n):
            row[column] /= divisor
            if not math.isfinite(row[column]):
                raise SolveFailed("forward substitution overflowed f64")
        result[i] = row
    return result


def _solve_lower_vector(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n):
        value = vector[i]
        lower_i = lower[i]
        for k in range(i):
            value -= lower_i[k] * result[k]
            if not math.isfinite(value):
                raise SolveFailed("forward substitution overflowed f64")
        divisor = lower_i[i]
        if divisor == 0.0:
            raise SolveFailed("forward substitution encountered a zero pivot")
        result[i] = value / divisor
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
        divisor = lower[i][i]
        if divisor == 0.0:
            raise SolveFailed("back substitution encountered a zero pivot")
        result[i] = value / divisor
        if not math.isfinite(result[i]):
            raise SolveFailed("back substitution produced a non-finite value")
    return result


def _matvec(matrix, vector):
    out = []
    for row in matrix:
        try:
            value = math.fsum(a * b for a, b in zip(row, vector))
        except (ValueError, OverflowError):
            raise SolveFailed("matrix-vector product overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed("matrix-vector product is not finite")
        out.append(value)
    return out


def _dot(a, b):
    try:
        value = math.fsum(x * y for x, y in zip(a, b))
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


def _norm(vector):
    if not vector:
        return 0.0
    try:
        return math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf


def _jacobi_eigen(matrix, tol, max_sweeps):
    """Cyclic Jacobi diagonalisation with tolerance capped at min(tol, 1e-12)."""
    n = len(matrix)
    A = [list(row) for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    scale = max((abs(value) for row in A for value in row), default=0.0)
    if not math.isfinite(scale):
        raise SolveFailed("buckling operator is not finite")
    if scale == 0.0:
        return [0.0] * n, V
    threshold = max(min(tol, 1e-12), 1e-15) * scale
    for _sweep in range(max_sweeps):
        for p in range(n - 1):
            Ap = A[p]
            for q in range(p + 1, n):
                apq = Ap[q]
                if apq == 0.0:
                    continue
                app = Ap[p]
                aqq = A[q][q]
                delta = aqq - app
                two = 2.0 * apq
                disc = math.hypot(delta, two)
                if not math.isfinite(disc):
                    raise SolveFailed("buckling operator is not finite")
                denom = (delta + math.copysign(disc, delta)
                         if delta != 0.0 else disc)
                if denom == 0.0:
                    continue
                t = two / denom
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                h = t * apq
                Ap[p] = app - h
                A[q][q] = aqq + h
                Ap[q] = 0.0
                A[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    Ak = A[k]
                    akp = Ak[p]
                    akq = Ak[q]
                    new_p = c * akp - s * akq
                    new_q = s * akp + c * akq
                    Ak[p] = new_p
                    Ak[q] = new_q
                    A[p][k] = new_p
                    A[q][k] = new_q
                for row in V:
                    vp = row[p]
                    vq = row[q]
                    row[p] = c * vp - s * vq
                    row[q] = s * vp + c * vq
        off_max = 0.0
        for i in range(n - 1):
            Ai = A[i]
            for j in range(i + 1, n):
                value = abs(Ai[j])
                if value > off_max:
                    off_max = value
        if off_max <= threshold:
            return [A[i][i] for i in range(n)], V
    raise SolveFailed(
        f"cyclic Jacobi eigensolver did not converge within {max_sweeps} "
        "sweeps")


def _scaled_relative_residual(vec_a, scale_b, vec_b):
    """Relative residual ``||a + scale_b * b|| / (||a|| + ||scale_b * b||)``.

    Uses exponent shifting through ``frexp``/``ldexp`` and never the harmful
    ``0.5 / s`` normalisation, so near-max and subnormal vectors stay finite.
    """
    if (not all(math.isfinite(value) for value in vec_a)
            or not all(math.isfinite(value) for value in vec_b)
            or not math.isfinite(scale_b)):
        return math.inf
    max_a = max((abs(value) for value in vec_a), default=0.0)
    max_b = max((abs(value) for value in vec_b), default=0.0)
    if max_a == 0.0 and (scale_b == 0.0 or max_b == 0.0):
        return 0.0
    n = max(1, len(vec_a), len(vec_b))
    exp_a = math.frexp(max_a)[1] if max_a > 0.0 else -10**9
    if scale_b != 0.0 and max_b > 0.0:
        sb_m, sb_e = math.frexp(scale_b)
        exp_b = sb_e + math.frexp(max_b)[1]
    else:
        sb_m, sb_e = 0.0, 0
        exp_b = -10**9
    shift = max(exp_a, exp_b) + int(math.ceil(math.log2(n))) + 2
    a_s = [0.0 if value == 0.0 else math.ldexp(value, -shift)
           for value in vec_a]
    if scale_b != 0.0 and max_b > 0.0:
        b_s = []
        for value in vec_b:
            if value == 0.0:
                b_s.append(0.0)
            else:
                vm, ve = math.frexp(value)
                b_s.append(math.ldexp(sb_m * vm, sb_e + ve - shift))
    else:
        b_s = [0.0] * len(vec_b)
    denominator = _norm(a_s) + _norm(b_s)
    if denominator == 0.0 or not math.isfinite(denominator):
        return math.inf
    return _norm([x + y for x, y in zip(a_s, b_s)]) / denominator


def _mode_residual(phi, lam, K, Kg):
    Kphi = _matvec(K, phi)
    Kgphi = _matvec(Kg, phi)
    return _scaled_relative_residual(Kphi, lam, Kgphi)


def _rayleigh_load_factor(phi, lam, K, Kg):
    Kphi = _matvec(K, phi)
    Kgphi = _matvec(Kg, phi)
    numerator = _dot(phi, Kphi)
    denominator = _dot(phi, Kgphi)
    if denominator == 0.0:
        return lam
    candidate = -numerator / denominator
    if math.isfinite(candidate) and candidate > 0.0:
        return candidate
    return lam


def _solve_dense(matrix, rhs):
    """Dense LU solve with partial pivoting; returns None when singular."""
    n = len(rhs)
    A = [list(row) for row in matrix]
    b = list(rhs)
    for col in range(n):
        pivot = col
        best = abs(A[col][col])
        for row_index in range(col + 1, n):
            value = abs(A[row_index][col])
            if value > best:
                best = value
                pivot = row_index
        if not math.isfinite(best) or best <= 1e-300:
            return None
        if pivot != col:
            A[col], A[pivot] = A[pivot], A[col]
            b[col], b[pivot] = b[pivot], b[col]
        pivot_row = A[col]
        pivot_value = pivot_row[col]
        for row_index in range(col + 1, n):
            row = A[row_index]
            factor = row[col] / pivot_value
            if factor == 0.0:
                continue
            row[col] = 0.0
            for k in range(col + 1, n):
                row[k] -= factor * pivot_row[k]
                if not math.isfinite(row[k]):
                    return None
            b[row_index] -= factor * b[col]
            if not math.isfinite(b[row_index]):
                return None
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        row = A[i]
        value = b[i]
        for j in range(i + 1, n):
            value -= row[j] * x[j]
        if row[i] == 0.0 or not math.isfinite(value):
            return None
        x[i] = value / row[i]
    if not all(math.isfinite(value) for value in x):
        return None
    return x


def _refine_mode(phi, lam, K, Kg):
    """Rayleigh quotient and bordered Newton refinement against K, Kg."""
    n = len(phi)
    lam = _rayleigh_load_factor(phi, lam, K, Kg)
    residual = _mode_residual(phi, lam, K, Kg)
    for _ in range(3):
        if not math.isfinite(residual) or residual <= 1e-13:
            break
        Kphi = _matvec(K, phi)
        Kgphi = _matvec(Kg, phi)
        residual_vector = [a + lam * b for a, b in zip(Kphi, Kgphi)]
        if not all(math.isfinite(value) for value in residual_vector):
            break
        anchor = 0
        anchor_value = abs(phi[0])
        for i in range(1, n):
            value = abs(phi[i])
            if value > anchor_value:
                anchor_value = value
                anchor = i
        bordered = []
        for i in range(n):
            Ki = K[i]
            Kgi = Kg[i]
            row = [Ki[j] + lam * Kgi[j] for j in range(n)] + [Kgphi[i]]
            if not all(math.isfinite(value) for value in row):
                bordered = None
                break
            bordered.append(row)
        if bordered is None:
            break
        bordered.append(
            [1.0 if j == anchor else 0.0 for j in range(n)] + [0.0])
        rhs = [-value for value in residual_vector] + [0.0]
        correction = _solve_dense(bordered, rhs)
        if correction is None:
            break
        candidate_phi = [phi[i] + correction[i] for i in range(n)]
        candidate_lam = lam + correction[n]
        if (not math.isfinite(candidate_lam) or candidate_lam <= 0.0
                or not all(math.isfinite(value) for value in candidate_phi)):
            break
        try:
            candidate_residual = _mode_residual(
                candidate_phi, candidate_lam, K, Kg)
        except SolveFailed:
            break
        if (not math.isfinite(candidate_residual)
                or candidate_residual >= residual):
            break
        phi = candidate_phi
        lam = candidate_lam
        residual = candidate_residual
    return phi, lam, residual


def _scaled_load_factor(k_scale, g_scale, mu, mode_number):
    km, ke = math.frexp(k_scale)
    gm, ge = math.frexp(g_scale)
    mm, me = math.frexp(mu)
    mantissa = (km / gm) / mm
    exponent = ke - ge - me
    try:
        lam = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"load factor overflowed f64 for mode {mode_number}") from None
    if not math.isfinite(lam) or lam <= 0.0:
        raise SolveFailed(f"invalid load factor for mode {mode_number}")
    return lam


def solve_buckling_h8(
        mesh: MeshH8,
        *,
        young_Pa: float,
        poisson: float,
        fixed_dofs=(),
        nodal_forces=None,
        n_modes: int = 4,
        tol: float = 1e-10,
        max_sweeps: int = 60,
) -> H8BucklingResult:
    """Solve the linear 3D buckling eigenproblem of an H8 mesh.

    The prebuckling state is the linear elastic response to `nodal_forces`;
    the exact 2x2x2 Gauss geometric stiffness is built from the corresponding
    element stress tensor.  Returns the first `n_modes` positive load factors
    (compression in the direction of the applied loading) sorted by
    increasing load factor.
    """
    n_modes = _positive_integer(n_modes, "n_modes")
    max_sweeps = _positive_integer(
        max_sweeps, "max_sweeps", maximum=10**9)
    tol = _check.number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")
    young = _check.number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _check.number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")

    points, cells = _validate_mesh_h8(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes)
    free_map = [-1] * (3 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            if (node, axis) in fixed:
                continue
            free_map[3 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("buckling analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python H8 "
            f"buckling solver limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    forces_full = _nodal_forces_full(nodal_forces, n_nodes)
    has_free_force = any(
        forces_full[3 * node + axis] != 0.0
        for node in range(n_nodes)
        for axis in (0, 1, 2)
        if free_map[3 * node + axis] >= 0)
    if not has_free_force:
        raise ModelError(
            "the mesh has no external load: nodal_forces is zero on all "
            "free degrees of freedom")

    _check_rigid_body_constraints(points, cells, fixed)

    geometries = []
    for element_index, cell in enumerate(cells):
        length_scale, gauss = _element_geometry(points, cell, element_index)
        geometries.append((cell, length_scale, gauss))

    c11, c12, c44 = _elastic_constants(young, nu)

    # Step 1: linear elastic prebuckling stiffness K_ff.
    K = [[0.0] * n_free for _ in range(n_free)]
    for element_index, (cell, length_scale, gauss) in enumerate(geometries):
        ke = _element_stiffness(
            gauss, length_scale, c11, c12, c44, element_index)
        local_free = []
        for node in cell:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        for i in range(24):
            gi = local_free[i]
            if gi < 0:
                continue
            row = K[gi]
            kei = ke[i]
            for j in range(24):
                gj = local_free[j]
                if gj >= 0:
                    row[gj] += kei[j]
    if not _all_finite(K):
        raise SolveFailed(
            "assembled stiffness matrix K_ff has a non-finite entry")
    K = _symmetrise(K, "assembled stiffness matrix K_ff")
    k_max = _matrix_max_abs(K)
    if k_max == 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if not math.isfinite(k_max):
        raise SolveFailed("stiffness matrix K_ff is not finite")
    if k_max < sys.float_info.min:
        raise SolveFailed("stiffness matrix K_ff is subnormal")
    k_scale = max(abs(K[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < sys.float_info.min:
        raise SolveFailed("stiffness matrix K_ff is subnormal")
    K_scaled = [[value / k_scale for value in row] for row in K]
    if not _all_finite(K_scaled):
        raise SolveFailed("normalized stiffness matrix K_ff is not finite")
    _check_scaled_diagonal(K, K_scaled, "normalized stiffness matrix K_ff")
    L = _cholesky(K_scaled, "stiffness matrix K_ff")

    # Step 2: prebuckling solve on a recentered copy of the mesh so that
    # translations (including 2**52) leave the local element geometry exact.
    recentered = _recentered_copy(points, cells)
    nodal_map = {}
    for node in range(n_nodes):
        for axis in (0, 1, 2):
            value = forces_full[3 * node + axis]
            if value != 0.0:
                nodal_map[(node, axis)] = value
    static = solve_h8(
        recentered,
        young_Pa=young,
        poisson=nu,
        fixed_dofs=sorted(fixed),
        nodal_forces=nodal_map,
    )
    if len(static.displacements) != n_nodes:
        raise SolveFailed("prebuckling displacement count mismatch")
    if (not math.isfinite(static.relative_residual)
            or static.relative_residual > _RESIDUAL_LIMIT):
        raise SolveFailed(
            f"prebuckling relative residual {static.relative_residual!r} "
            f"exceeds {_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value)
               for row in static.displacements for value in row):
        raise SolveFailed("prebuckling displacement is not finite")

    # Step 3: exact 2x2x2 Gauss geometric stiffness K_g_ff.
    Kg = [[0.0] * n_free for _ in range(n_free)]
    for element_index, (cell, _length_scale, gauss) in enumerate(geometries):
        u_nodes = [static.displacements[node] for node in cell]
        Ge = _element_geometric_stiffness(
            gauss, u_nodes, c11, c12, c44, element_index)
        local_free = []
        for node in cell:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        for a in range(8):
            for b in range(8):
                value = Ge[a][b]
                if value == 0.0:
                    continue
                for axis in range(3):
                    gi = local_free[3 * a + axis]
                    gj = local_free[3 * b + axis]
                    if gi >= 0 and gj >= 0:
                        Kg[gi][gj] += value
    if not _all_finite(Kg):
        raise SolveFailed(
            "assembled geometric stiffness matrix K_g_ff is not finite")
    Kg = _symmetrise(Kg, "assembled geometric stiffness matrix K_g_ff")
    g_max = _matrix_max_abs(Kg)
    if not math.isfinite(g_max):
        raise SolveFailed(
            "assembled geometric stiffness matrix K_g_ff is not finite")
    if g_max == 0.0:
        raise ModelError("no positive buckling mode")
    if g_max < sys.float_info.min:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is subnormal")
    g_scale = g_max
    Kg_scaled = [[value / g_scale for value in row] for row in Kg]
    if not _all_finite(Kg_scaled):
        raise SolveFailed(
            "normalized geometric stiffness matrix K_g_ff is not finite")
    _check_scaled_diagonal(
        Kg, Kg_scaled, "normalized geometric stiffness matrix K_g_ff")

    # Step 4: B = -L^-1 (K_g_ff / g_scale) L^-T, eigenproblem B y = mu y.
    C = _solve_lower_columns(L, Kg_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    B = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(B):
        raise SolveFailed(
            "transformed buckling operator has a non-finite entry")

    raw_eigenvalues, V = _jacobi_eigen(B, tol, max_sweeps)
    max_abs = max((abs(value) for value in raw_eigenvalues), default=0.0)
    if not math.isfinite(max_abs):
        raise SolveFailed("buckling eigenvalues are not finite")
    if max_abs > 0.0:
        positive_threshold = 1e-12 * max_abs
        positive = [idx for idx in range(n_free)
                    if raw_eigenvalues[idx] > positive_threshold]
    else:
        positive = []
    positive.sort(key=lambda idx: (-raw_eigenvalues[idx], idx))
    if not positive:
        raise ModelError("no positive buckling mode")
    if len(positive) < n_modes:
        raise ModelError(
            f"fewer than n_modes positive buckling modes exist "
            f"({len(positive)} positive modes for n_modes={n_modes})")
    chosen = positive[:n_modes]

    computed = []
    free_vectors = []
    for mode_number, idx in enumerate(chosen, 1):
        mu = raw_eigenvalues[idx]
        if not math.isfinite(mu) or mu <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        lam = _scaled_load_factor(k_scale, g_scale, mu, mode_number)
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L, y)
        phi, lam, residual = _refine_mode(phi, lam, K, Kg)
        if (not math.isfinite(residual)
                or residual > _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")

        max_component = max((abs(value) for value in phi), default=0.0)
        if not math.isfinite(max_component) or max_component <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} has an invalid maximum component")
        phi = [value / max_component for value in phi]
        if not all(math.isfinite(value) for value in phi):
            raise SolveFailed(
                f"mode {mode_number} normalization overflowed f64")
        biggest = 0
        best = abs(phi[0])
        for i in range(1, n_free):
            value = abs(phi[i])
            if value > best:
                best = value
                biggest = i
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        residual = _mode_residual(phi, lam, K, Kg)
        if (not math.isfinite(residual)
                or residual > _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")

        full = []
        for node in range(n_nodes):
            base = 3 * node
            ux = phi[free_map[base]] if free_map[base] >= 0 else 0.0
            uy = phi[free_map[base + 1]] if free_map[base + 1] >= 0 else 0.0
            uz = phi[free_map[base + 2]] if free_map[base + 2] >= 0 else 0.0
            full.append((ux, uy, uz))
        full = tuple(full)
        if not all(math.isfinite(value) for row in full for value in row):
            raise SolveFailed(
                f"mode {mode_number} displacement is not finite")
        computed.append((lam, full, residual, phi))

    # Keep modes sorted by increasing final load factor.
    computed.sort(key=lambda item: item[0])
    free_vectors = [item[3] for item in computed]

    K_products = [_matvec(K, phi) for phi in free_vectors]
    quadratic = [_dot(phi, product)
                 for phi, product in zip(free_vectors, K_products)]
    for mode_number, value in enumerate(quadratic, 1):
        if not math.isfinite(value) or value <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} is not positive definite in energy")
    max_orthogonality_error = 0.0
    for i in range(len(free_vectors)):
        for j in range(i + 1, len(free_vectors)):
            cross = _dot(free_vectors[j], K_products[i])
            denominator = math.sqrt(quadratic[i]) * math.sqrt(quadratic[j])
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise SolveFailed(
                    "K-orthogonality denominator is invalid")
            error = abs(cross) / denominator
            if not math.isfinite(error):
                raise SolveFailed("K-orthogonality error is not finite")
            if error > max_orthogonality_error:
                max_orthogonality_error = error
            if error > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} are not K-orthogonal")

    modes = []
    for mode_number, (lam, full, residual, _phi) in enumerate(computed, 1):
        modes.append(H8BucklingMode(
            mode_index=mode_number,
            load_factor=lam,
            relative_residual=residual,
            displacements=full,
        ))
    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    result = H8BucklingResult(
        modes=tuple(modes),
        prebuckling=static,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        n_requested_modes=n_modes,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )
    _validate_result(result)
    return result
