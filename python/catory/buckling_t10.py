"""Linear 3D buckling of linear elastic T10 quadratic tetrahedra, pure Python.

The module is a self-contained dense solver for small and moderate
three-dimensional meshes of 10-node quadratic tetrahedra in the standard VTK
``VTK_QUADRATIC_TETRA = 24`` node ordering.  It performs the linear elastic
prebuckling analysis through :func:`catory.t10.solve_t10` on a recentered copy
of the mesh, recovers the prebuckling stress tensor at every 14-point Keast
quadrature point from the element displacements on recentered,
length-normalised coordinates, and assembles the exact consistent geometric
stiffness

    G_e = integral (grad N)^T sigma_0 (grad N) dV,    K_g,e = G_e (x) I_3.

The stiffness uses the four-point interior Hammer-Stroud rule that is exact
for quadratic polynomials on a straight-sided T10 element; the dimensionless
constitutive matrix uses ``E = 1`` and all dimensional factors are combined
through ``frexp``/``ldexp`` on ``(young, length_scale, d_scale)``.  The
generalised eigenproblem

    (K_ff + lambda K_g_ff) phi = 0

is solved through the Cholesky transformation of ``K_ff / k_scale`` and the
scaled geometric matrix ``K_g_ff / g_scale``:

    B y = mu y,    B = -L^-1 (K_g_ff / g_scale) L^-T,

diagonalised by cyclic Jacobi rotations whose tolerance is capped at
``min(tol, 1e-12)``.  Positive modes (``mu > 1e-12 * max |mu|``, independent
of the user tolerance) give ``lambda = (k_scale / g_scale) / mu`` sorted by
increasing load factor and re-sorted strictly after refinement.  All ratios
are combined with ``frexp``/``ldexp`` so extreme scales neither overflow nor
underflow silently.  Every mode is refined against the exact assembled
matrices, checked with a scaled relative residual (never through ``0.5 / s``),
normalised to ``max(|phi|) = 1`` with a deterministic sign, and verified for
K-orthogonality.

The dense solver is limited to 240 free DOFs, accepts only homogeneous zero
supports, requires at least one non-zero free nodal force, rejects any
register ``SolveFailed`` when ``K`` or ``K_g`` is subnormal or when a non-zero
entry of a scaled matrix is subnormal, rejects pure tension and any 3D
mechanism independently of ``E`` or ``tol``, and never modifies the input
mesh.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math
import operator
import os
from pathlib import Path
import stat
import sys
import tempfile
import xml.etree.ElementTree as ET

from .errors import ModelError, SolveFailed
from .t10 import (
    MeshT10,
    T10Result,
    _shape_functions,
    _validate_t10_mesh,
    solve_t10,
    t4_to_t10,
)

# Alias matching the modal-analysis naming convention.
_validate_mesh_t10 = _validate_t10_mesh

DENSE_DOF_LIMIT = 240
VTK_QUADRATIC_TETRA = 24
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_PIVOT_LIMIT = 1e-12
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_MAX_COUNTER = 10**9
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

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


def _build_geometric_quadrature():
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


_GEOMETRIC_GAUSS = _build_geometric_quadrature()

# Every Jacobian control point: 10 nodes, centroid and both quadrature rules.
_JACOBIAN_POINTS = (
    _NODE_BARYCENTRIC
    + (_CENTROID_BARYCENTRIC,)
    + tuple(point for point, _weight in _STIFFNESS_GAUSS)
    + tuple(point for point, _weight in _GEOMETRIC_GAUSS)
)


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


@dataclass(frozen=True)
class T10BucklingMode:
    """One 3D T10 buckling mode normalised to max(|phi|) = 1."""

    mode_index: int
    load_factor: float
    relative_residual: float
    displacements: tuple[tuple[float, float, float], ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_mode(self)
        payload = {
            "mode_index": self.mode_index,
            "load_factor": self.load_factor,
            "relative_residual": self.relative_residual,
            "displacements": [list(row) for row in self.displacements],
        }
        _validate_json_payload(payload)
        return payload


@dataclass(frozen=True)
class T10BucklingResult:
    """Result of a linear 3D buckling analysis on a T10 mesh."""

    modes: tuple[T10BucklingMode, ...]
    prebuckling: T10Result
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
        """Write one buckling mode as VTK XML using type 24.

        Symbolic links on the target or any parent directory, non-regular
        targets (FIFO, directory, device), absent parent directories, control
        characters in the path and the shared heavy lock
        ``/tmp/catory-heavy.lock`` are refused.  The file is written through a
        temporary sibling and atomically replaced so hardlink aliases are
        preserved.  The input mesh is never modified.
        """
        _validate_result(self)
        if not isinstance(mesh, MeshT10):
            raise ModelError("mesh must be a catory.t10.MeshT10")
        points, cells = _validate_mesh_t10(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the T10 buckling result")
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
            str(10 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUADRATIC_TETRA) for _ in cells) + "\n"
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
    if type(value) is not int or not 0 <= value <= _MAX_COUNTER:
        raise ModelError(
            f"{name} must be a non-negative integer no larger than 10**9")


def _validate_mode(mode):
    if not isinstance(mode, T10BucklingMode):
        raise ModelError("invalid T10 buckling mode object")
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
            raise ModelError("non-finite displacement in T10 buckling mode")


def _validate_prebuckling(static):
    if not isinstance(static, T10Result):
        raise ModelError("prebuckling must be a catory.T10Result")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _validate_counter(getattr(static, name), f"prebuckling.{name}")
    if (not _finite(static.relative_residual)
            or not static.relative_residual >= 0.0):
        raise ModelError(
            "prebuckling relative_residual must be finite and non-negative")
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
    if not isinstance(result, T10BucklingResult):
        raise ModelError("invalid T10 buckling result object")
    for name in ("n_nodes", "n_elements", "n_free_dofs",
                 "n_requested_modes"):
        _validate_counter(getattr(result, name), name)
    if result.n_requested_modes < 1:
        raise ModelError("n_requested_modes must be at least 1")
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
    if result.prebuckling.n_free_dofs != result.n_free_dofs:
        raise ModelError("prebuckling free DOF count does not match result")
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
        if not 0 <= value <= _MAX_COUNTER:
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


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y", "z"):
            raise ModelError("axis must be 'x', 'y', 'z', 0, 1 or 2")
        return "xyz".index(raw_axis)
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 'z', 0, 1 or 2 "
            f"({type(raw_axis).__name__})")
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
    node = _index_value(raw_node, n_nodes, "node")
    axis = _axis_index(raw_axis)
    return (node, axis)


def _fixed_dofs_from_sequence(fixed_dofs, n_nodes):
    """Normalise mappings or sequences of homogeneous `(node, axis)` supports."""
    if isinstance(fixed_dofs, (str, bytes, bytearray)):
        raise ModelError(
            "fixed_dofs must be a mapping or an iterable of "
            "(node, axis) pairs")
    if isinstance(fixed_dofs, Mapping):
        entries = []
        for key, value in fixed_dofs.items():
            dof = _dof_from_entry(key, n_nodes, "fixed_dofs")
            if isinstance(value, (str, bytes, bytearray, bool)):
                raise ModelError(
                    "fixed displacement must be a finite number "
                    f"({type(value).__name__})")
            try:
                is_zero = (value == 0)
            except (TypeError, ValueError):
                is_zero = False
            if not is_zero:
                raise ModelError(
                    "buckling analysis requires homogeneous fixed "
                    "displacements (value 0)")
            number = _number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "buckling analysis requires homogeneous fixed "
                    "displacements (value 0)")
            entries.append(dof)
    else:
        try:
            items = list(fixed_dofs)
        except TypeError:
            raise ModelError(
                "fixed_dofs must be a mapping or an iterable of "
                "(node, axis) pairs") from None
        entries = [
            _dof_from_entry(item, n_nodes, "fixed_dofs") for item in items]
    fixed = set()
    for dof in entries:
        fixed.add(dof)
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
        term = _number(value, "nodal_forces")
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
    return MeshT10(points=shifted, cells=tuple(cells))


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


_T10_BERNSTEIN_LATTICE = tuple(
    (i, j, k, 3 - i - j - k)
    for i in range(4)
    for j in range(4 - i)
    for k in range(4 - i - j)
)
_T10_BERNSTEIN_MAX_DEPTH = 10
_T10_BERNSTEIN_MAX_TETS = 2048


def _build_t10_bernstein_inv():
    """Exact inverse of the 20x20 cubic tetrahedral Bernstein Vandermonde matrix."""
    fact = (1, 1, 2, 6)
    n = len(_T10_BERNSTEIN_LATTICE)
    aug = []
    for row_idx, (r0, r1, r2, r3) in enumerate(_T10_BERNSTEIN_LATTICE):
        u = (Fraction(r0, 3), Fraction(r1, 3), Fraction(r2, 3), Fraction(r3, 3))
        row = []
        for i, j, k, l in _T10_BERNSTEIN_LATTICE:
            coeff = Fraction(6, fact[i] * fact[j] * fact[k] * fact[l])
            row.append(coeff * (u[0] ** i) * (u[1] ** j) * (u[2] ** k) * (u[3] ** l))
        row.extend(Fraction(1 if col == row_idx else 0) for col in range(n))
        aug.append(row)
    for col in range(n):
        pivot = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [val / scale for val in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return tuple(tuple(float(val) for val in row[n:]) for row in aug)


_T10_BERNSTEIN_INV = _build_t10_bernstein_inv()
_T10_ROOT_VERTICES = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _subdivide_tet_8(v0, v1, v2, v3):
    """Exact 1-to-8 congruent subdivision of a tetrahedron."""
    def mid(a, b):
        return (
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2]),
            0.5 * (a[3] + b[3]),
        )
    m01 = mid(v0, v1)
    m02 = mid(v0, v2)
    m03 = mid(v0, v3)
    m12 = mid(v1, v2)
    m13 = mid(v1, v3)
    m23 = mid(v2, v3)
    return (
        (v0, m01, m02, m03),
        (m01, v1, m12, m13),
        (m02, m12, v2, m23),
        (m03, m13, m23, v3),
        (m01, m23, m02, m03),
        (m01, m23, m03, m13),
        (m01, m23, m13, m12),
        (m01, m23, m12, m02),
    )


def _certify_t10_jacobian_positive(xs, ys, zs, element_index):
    """Certify det J_hat > 0 everywhere on the reference T10 tetrahedron."""
    def eval_patch(verts):
        v0, v1, v2, v3 = verts
        vals = []
        for i, j, k, l in _T10_BERNSTEIN_LATTICE:
            w0 = i / 3.0
            w1 = j / 3.0
            w2 = k / 3.0
            w3 = l / 3.0
            bary = (
                w0 * v0[0] + w1 * v1[0] + w2 * v2[0] + w3 * v3[0],
                w0 * v0[1] + w1 * v1[1] + w2 * v2[1] + w3 * v3[1],
                w0 * v0[2] + w1 * v1[2] + w2 * v2[2] + w3 * v3[2],
                w0 * v0[3] + w1 * v1[3] + w2 * v2[3] + w3 * v3[3],
            )
            _s, _dx, _dy, _dz, det_hat = _scaled_shape_data(
                xs, ys, zs, bary, element_index)
            vals.append(det_hat)
        bernstein = tuple(
            math.fsum(inv_row[c] * vals[c] for c in range(20))
            for inv_row in _T10_BERNSTEIN_INV)
        if not all(math.isfinite(val) for val in bernstein):
            raise ModelError(
                f"element {element_index} has a non-finite Jacobian")
        return vals, bernstein

    root_vals, root_b = eval_patch(_T10_ROOT_VERTICES)
    max_det = max(root_vals)
    min_allowed = 1e-12 * max_det
    if min(root_vals) <= min_allowed:
        raise ModelError(
            f"element {element_index} has non-positive or singular Jacobian "
            "determinant on the T10 reference tetrahedron")
    if min(root_b) > min_allowed:
        return

    stack = [(_T10_ROOT_VERTICES, root_b, 0)]
    visited = 0
    while stack:
        verts, b_coeffs, depth = stack.pop()
        visited += 1
        if min(b_coeffs) > min_allowed:
            continue
        if depth >= _T10_BERNSTEIN_MAX_DEPTH or visited >= _T10_BERNSTEIN_MAX_TETS:
            raise ModelError(
                f"element {element_index} Jacobian determinant could not be "
                "certified strictly positive everywhere on the T10 reference "
                "tetrahedron (degenerate or locally inverted T10)")
        for child_verts in _subdivide_tet_8(*verts):
            child_vals, child_b = eval_patch(child_verts)
            if min(child_vals) <= min_allowed:
                raise ModelError(
                    f"element {element_index} has non-positive or singular "
                    "Jacobian determinant inside the T10 reference tetrahedron "
                    "(locally inverted T10)")
            if min(child_b) > min_allowed:
                continue
            stack.append((child_verts, child_b, depth + 1))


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
    for barycentric in _JACOBIAN_POINTS:
        _scaled_shape_data(xs, ys, zs, barycentric, element_index)

    stiffness_gauss = []
    for barycentric, weight in _STIFFNESS_GAUSS:
        _shape, dndx, dndy, dndz, det_hat = _scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        stiffness_gauss.append((weight, dndx, dndy, dndz, det_hat))
    geometric_gauss = []
    for barycentric, weight in _GEOMETRIC_GAUSS:
        _shape, dndx, dndy, dndz, det_hat = _scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        geometric_gauss.append((weight, dndx, dndy, dndz, det_hat))
    try:
        volume_hat = math.fsum(
            weight * det_hat
            for weight, _dx, _dy, _dz, det_hat in geometric_gauss)
    except (OverflowError, ValueError):
        raise ModelError(
            f"element {element_index} volume integration overflowed"
        ) from None
    if not math.isfinite(volume_hat) or volume_hat <= 0.0:
        raise ModelError(
            f"element {element_index} has a non-positive or non-finite "
            "volume")
    return length_scale, volume_hat, tuple(stiffness_gauss), tuple(geometric_gauss)


def _elastic_constants(poisson):
    """Dimensionless Lamé constants of the isotropic Hooke law (E = 1)."""
    try:
        denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
        lam = poisson / denominator
        mu = 1.0 / (2.0 * (1.0 + poisson))
        c11 = lam + 2.0 * mu
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range") from None
    if not all(math.isfinite(value) for value in (lam, mu, c11)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    if not mu > 0.0:
        raise ModelError(
            "elastic shear modulus is zero or subnormal for this material")
    return lam, mu, c11


def _element_stiffness(stiffness_gauss, length_scale, young, lam, mu,
                       element_index):
    d_scale = max(abs(lam), abs(mu))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise SolveFailed(
            f"element {element_index} has degenerate constitutive matrix")
    dn_lam = lam / d_scale
    dn_mu = mu / d_scale
    d11 = dn_lam + 2.0 * dn_mu
    d12 = dn_lam
    d44 = dn_mu
    dimless = [[0.0] * 30 for _ in range(30)]
    try:
        for weight, dndx, dndy, dndz, det_hat in stiffness_gauss:
            b = [[0.0] * 30 for _ in range(6)]
            for k in range(10):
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
            db = [[0.0] * 30 for _ in range(6)]
            for j in range(30):
                b0 = b[0][j]
                b1 = b[1][j]
                b2 = b[2][j]
                db[0][j] = d11 * b0 + d12 * (b1 + b2)
                db[1][j] = d11 * b1 + d12 * (b0 + b2)
                db[2][j] = d11 * b2 + d12 * (b0 + b1)
                db[3][j] = d44 * b[3][j]
                db[4][j] = d44 * b[4][j]
                db[5][j] = d44 * b[5][j]
            factor = weight * det_hat
            if not math.isfinite(factor) or not factor > 0.0:
                raise SolveFailed(
                    f"element {element_index} has a non-finite stiffness "
                    "integration weight")
            for i in range(30):
                row_b = [b[r][i] for r in range(6)]
                if all(value == 0.0 for value in row_b):
                    continue
                row = dimless[i]
                for j in range(30):
                    value = (
                        row_b[0] * db[0][j] + row_b[1] * db[1][j]
                        + row_b[2] * db[2][j] + row_b[3] * db[3][j]
                        + row_b[4] * db[4][j] + row_b[5] * db[5][j])
                    row[j] += factor * value
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"element {element_index} stiffness calculation overflowed f64"
        ) from None

    ym, ye = math.frexp(young)
    lm, le = math.frexp(length_scale)
    dm, de = math.frexp(d_scale)
    scale_m = ym * lm * dm
    scale_e = ye + le + de
    stiffness = [[0.0] * 30 for _ in range(30)]
    max_entry = 0.0
    message = (
        f"element {element_index} stiffness is outside the finite f64 range")
    for i in range(30):
        for j in range(i, 30):
            value = 0.5 * (dimless[i][j] + dimless[j][i])
            if not math.isfinite(value):
                raise SolveFailed(message)
            if value == 0.0:
                scaled = 0.0
            else:
                vm, ve = math.frexp(value)
                try:
                    scaled = math.ldexp(vm * scale_m, ve + scale_e)
                except OverflowError:
                    raise SolveFailed(message) from None
                if scaled == 0.0:
                    raise SolveFailed(
                        f"element {element_index} stiffness entry "
                        "underflowed to zero")
            if not math.isfinite(scaled):
                raise SolveFailed(message)
            stiffness[i][j] = scaled
            stiffness[j][i] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(message)
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"element {element_index} stiffness is subnormal or zero "
            f"(max entry {max_entry!r})")
    return stiffness


def _element_geometric_stiffness(
        geometric_gauss, u_nodes, young, lam, mu, element_index):
    """T10 geometric stiffness ``G_e (x) I_3`` integrated on the 14-point Keast rule."""
    ux = [u_nodes[k][0] for k in range(10)]
    uy = [u_nodes[k][1] for k in range(10)]
    uz = [u_nodes[k][2] for k in range(10)]
    if (all(value == 0.0 for value in ux)
            and all(value == 0.0 for value in uy)
            and all(value == 0.0 for value in uz)):
        return [[0.0] * 30 for _ in range(30)]
    c11 = lam + 2.0 * mu
    integral = [[0.0] * 10 for _ in range(10)]
    for weight, dndx, dndy, dndz, det_hat in geometric_gauss:
        factor = weight * det_hat
        if not math.isfinite(factor) or not factor > 0.0:
            raise ModelError(
                f"element {element_index} has a non-finite integration weight")
        try:
            exx = math.fsum(dndx[k] * ux[k] for k in range(10))
            eyy = math.fsum(dndy[k] * uy[k] for k in range(10))
            ezz = math.fsum(dndz[k] * uz[k] for k in range(10))
            gxy = math.fsum(
                dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(10))
            gyz = math.fsum(
                dndz[k] * uy[k] + dndy[k] * uz[k] for k in range(10))
            gzx = math.fsum(
                dndx[k] * uz[k] + dndz[k] * ux[k] for k in range(10))
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"element {element_index} prestress strain overflowed f64"
            ) from None
        if not all(math.isfinite(value) for value in (
                exx, eyy, ezz, gxy, gyz, gzx)):
            raise SolveFailed(
                f"element {element_index} prestress strain is not finite")
        try:
            sxx = c11 * exx + lam * (eyy + ezz)
            syy = c11 * eyy + lam * (exx + ezz)
            szz = c11 * ezz + lam * (exx + eyy)
            sxy = mu * gxy
            syz = mu * gyz
            sxz = mu * gzx
        except (OverflowError, ValueError):
            raise SolveFailed(
                f"element {element_index} prestress overflowed f64"
            ) from None
        if not all(math.isfinite(value) for value in (
                sxx, syy, szz, sxy, syz, sxz)):
            raise SolveFailed(
                f"element {element_index} prestress is not finite")
        transformed = []
        for k in range(10):
            dx = dndx[k]
            dy = dndy[k]
            dz = dndz[k]
            transformed.append((
                sxx * dx + sxy * dy + sxz * dz,
                sxy * dx + syy * dy + syz * dz,
                sxz * dx + syz * dy + szz * dz,
            ))
        for i in range(10):
            dx = dndx[i]
            dy = dndy[i]
            dz = dndz[i]
            if dx == 0.0 and dy == 0.0 and dz == 0.0:
                continue
            row = integral[i]
            for j in range(i, 10):
                tx, ty, tz = transformed[j]
                try:
                    value = factor * math.fsum(
                        (dx * tx, dy * ty, dz * tz))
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
    for i in range(10):
        for j in range(i + 1, 10):
            integral[j][i] = integral[i][j]

    ym, ye = math.frexp(young)
    scalar = [[0.0] * 10 for _ in range(10)]
    max_entry = 0.0
    message = (
        f"element {element_index} geometric stiffness is outside the "
        "finite f64 range")
    for a in range(10):
        for b in range(a, 10):
            value = 0.5 * (integral[a][b] + integral[b][a])
            if not math.isfinite(value):
                raise SolveFailed(message)
            if value == 0.0:
                scaled = 0.0
            else:
                vm, ve = math.frexp(value)
                try:
                    scaled = math.ldexp(vm * ym, ve + ye)
                except OverflowError:
                    raise SolveFailed(message) from None
                if scaled == 0.0:
                    raise SolveFailed(
                        f"element {element_index} geometric stiffness entry "
                        "underflowed to zero")
            if not math.isfinite(scaled):
                raise SolveFailed(message)
            scalar[a][b] = scaled
            scalar[b][a] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise SolveFailed(message)
    if 0.0 < max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"element {element_index} geometric stiffness is subnormal "
            f"(max entry {max_entry!r})")

    stiffness = [[0.0] * 30 for _ in range(30)]
    for a in range(10):
        for b in range(10):
            value = scalar[a][b]
            if value == 0.0:
                continue
            for axis in range(3):
                stiffness[3 * a + axis][3 * b + axis] = value
    return stiffness


def _check_pure_tension(static, geometries):
    """Refuse a tension-dominated prebuckling state early.

    The average prebuckling stress tensor is accumulated volume-weighted.  A
    positive-definite average stress (within a narrow tolerance for local
    shear or clamping transverse components) means the loading is pure
    tension and no positive buckling load factor exists.
    """
    stresses = static.element_stresses_Pa
    if len(stresses) != len(geometries):
        return
    entries = []
    max_exp = None
    for stress, geometry in zip(stresses, geometries):
        _cell, length_scale, volume_hat = geometry[0], geometry[1], geometry[2]
        lm, le = math.frexp(length_scale)
        vm, ve = math.frexp(volume_hat)
        mantissa = vm * lm * lm * lm
        exponent = ve + 3 * le
        if mantissa == 0.0 or not math.isfinite(mantissa):
            continue
        entries.append((stress, mantissa, exponent))
        if max_exp is None or exponent > max_exp:
            max_exp = exponent
    if not entries:
        return
    average = [0.0] * 6
    for stress, mantissa, exponent in entries:
        try:
            weight = math.ldexp(mantissa, exponent - max_exp)
        except OverflowError:
            weight = 0.0
        if weight == 0.0:
            continue
        for index in range(6):
            value = stress[index]
            if value != 0.0:
                average[index] += value * weight
    if any(not math.isfinite(value) for value in average):
        return
    scale = max(abs(value) for value in average)
    if not math.isfinite(scale) or scale <= 0.0:
        return
    tensor = [
        [average[0], average[3], average[5]],
        [average[3], average[1], average[4]],
        [average[5], average[4], average[2]],
    ]
    try:
        eigenvalues, _vectors = _jacobi_eigen(tensor, 1e-12, 60)
    except SolveFailed:
        return
    if not all(math.isfinite(value) for value in eigenvalues):
        return
    largest = max(eigenvalues)
    smallest = min(eigenvalues)
    if largest > 0.5 * scale and smallest >= -0.1 * largest:
        raise ModelError("pure tension has no positive buckling mode")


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


def _check_scaled_entries(original, scaled, label):
    n = len(scaled)
    if len(original) != n:
        raise SolveFailed(f"{label} dimension mismatch")
    for i in range(n):
        original_row = original[i]
        scaled_row = scaled[i]
        if len(original_row) != n or len(scaled_row) != n:
            raise SolveFailed(f"{label} dimension mismatch")
        for j in range(n):
            value = scaled_row[j]
            if not math.isfinite(value):
                raise SolveFailed(f"{label} is not finite")
            if (original_row[j] != 0.0
                    and abs(value) < sys.float_info.min):
                raise SolveFailed(
                    f"{label} entry ({i}, {j}) underflowed to subnormal "
                    "precision")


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


def solve_buckling_t10(
        mesh: MeshT10,
        *,
        young_Pa: float,
        poisson: float,
        fixed_dofs=(),
        nodal_forces=None,
        n_modes: int = 4,
        tol: float = 1e-10,
        max_sweeps: int = 60,
) -> T10BucklingResult:
    """Solve the linear 3D buckling eigenproblem of a T10 mesh.

    The prebuckling state is the linear elastic response to `nodal_forces`;
    the exact 14-point Keast geometric stiffness is built from the
    corresponding element stress tensor.  Returns the first `n_modes` positive
    load factors (compression in the direction of the applied loading) sorted
    by increasing load factor.
    """
    n_modes = _integer_in_range(n_modes, "n_modes", 1, _MAX_COUNTER)
    max_sweeps = _integer_in_range(
        max_sweeps, "max_sweeps", 1, _MAX_COUNTER)
    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")

    points, cells = _validate_mesh_t10(mesh)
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
            f"n_free_dofs={n_free} exceeds the dense pure-Python T10 "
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
        (length_scale, volume_hat, stiffness_gauss,
         geometric_gauss) = _element_geometry(points, cell, element_index)
        geometries.append((
            cell, length_scale, volume_hat, stiffness_gauss, geometric_gauss))

    lam, mu, _c11 = _elastic_constants(nu)

    # Step 1: linear elastic prebuckling stiffness K_ff.
    K = [[0.0] * n_free for _ in range(n_free)]
    for element_index, (
            cell, length_scale, _volume_hat, stiffness_gauss,
            _geometric_gauss) in enumerate(geometries):
        stiffness = _element_stiffness(
            stiffness_gauss, length_scale, young, lam, mu, element_index)
        local_free = []
        for node in cell:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        for i in range(30):
            gi = local_free[i]
            if gi < 0:
                continue
            row = K[gi]
            kei = stiffness[i]
            for j in range(30):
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
    if k_max < _SUBNORMAL_FLOOR:
        raise SolveFailed("stiffness matrix K_ff is subnormal or zero")
    k_scale = max(abs(K[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal or zero; check material "
            "and geometry")
    K_scaled = [[value / k_scale for value in row] for row in K]
    for i in range(n_free):
        for j in range(n_free):
            if not math.isfinite(K_scaled[i][j]):
                raise SolveFailed(
                    "normalised stiffness matrix K_ff is not finite")
    _check_scaled_entries(K, K_scaled, "normalised stiffness matrix K_ff")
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
    static = solve_t10(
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
    # Step 3: 14-point Keast geometric stiffness K_g_ff.
    Kg = [[0.0] * n_free for _ in range(n_free)]
    for element_index, (
            cell, _length_scale, _volume_hat, _stiffness_gauss,
            geometric_gauss) in enumerate(geometries):
        u_nodes = [static.displacements[node] for node in cell]
        geometric = _element_geometric_stiffness(
            geometric_gauss, u_nodes, young, lam, mu, element_index)
        local_free = []
        for node in cell:
            base = 3 * node
            local_free.extend((
                free_map[base], free_map[base + 1], free_map[base + 2]))
        for i in range(30):
            gi = local_free[i]
            if gi < 0:
                continue
            row = Kg[gi]
            gei = geometric[i]
            for j in range(30):
                gj = local_free[j]
                if gj >= 0:
                    row[gj] += gei[j]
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
    if g_max < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is subnormal or zero")
    g_scale = g_max
    Kg_scaled = [[value / g_scale for value in row] for row in Kg]
    for i in range(n_free):
        for j in range(n_free):
            if not math.isfinite(Kg_scaled[i][j]):
                raise SolveFailed(
                    "normalised geometric stiffness matrix K_g_ff is not "
                    "finite")
    _check_scaled_entries(
        Kg, Kg_scaled, "normalised geometric stiffness matrix K_g_ff")

    # Step 4: B = -L^-1 (K_g_ff / g_scale) L^-T, eigenproblem B y = mu y.
    C = _solve_lower_columns(L, Kg_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    B = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(B):
        raise SolveFailed(
            "transformed buckling operator has a non-finite entry")

    raw_eigenvalues, V = _jacobi_eigen(B, min(tol, 1e-12), max_sweeps)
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
    for mode_number, idx in enumerate(chosen, 1):
        mu_value = raw_eigenvalues[idx]
        if not math.isfinite(mu_value) or mu_value <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        lam_factor = _scaled_load_factor(
            k_scale, g_scale, mu_value, mode_number)
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L, y)
        phi, lam_factor, residual = _refine_mode(
            phi, lam_factor, K, Kg)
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
        residual = _mode_residual(phi, lam_factor, K, Kg)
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
        computed.append((lam_factor, full, residual, phi))

    # Strict re-sort by increasing final load factor after refinement.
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
    for mode_number, (lam_factor, full, residual, _phi) in enumerate(
            computed, 1):
        modes.append(T10BucklingMode(
            mode_index=mode_number,
            load_factor=lam_factor,
            relative_residual=residual,
            displacements=full,
        ))
    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    result = T10BucklingResult(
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
