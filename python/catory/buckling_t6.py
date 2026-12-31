"""Linear 2D buckling of linear elastic quadratic triangle T6 meshes.

The module is a pure-standard-library dense solver for small and moderate
two-dimensional meshes of quadratic 6-node triangles in the standard VTK
``VTK_QUADRATIC_TRIANGLE = 22`` node ordering.  The prebuckling state is the
linear elastic response to the applied nodal forces computed by
:func:`catory.t6.solve_t6`.  The geometric stiffness is integrated with the
6-point degree-4 Dunavant rule (exact for the degree-3 integrand of a
straight-sided T6 element) from the prebuckling stresses evaluated at every
quadrature point:

    G_e = integral t (grad N)^T sigma_0 (grad N) dOmega,
    K_{g,e} = G_e (x) I_2.

All element geometry is recentered and scaled by the characteristic T6
length, and the stiffness uses dimensionless constitutive entries with
``frexp``/``ldexp`` scaling on the thickness, Young modulus and constitutive
scale, so a subnormal Young modulus compensated by a large thickness keeps
both the prebuckling state and the geometric stiffness exact.  The reduced
symmetric generalised eigenproblem

    (K_ff + lambda K_g_ff) phi = 0

is solved through the Cholesky factor of the normalised stiffness matrix
``K_ff / k_scale`` and cyclic Jacobi rotations capped at ``min(tol, 1e-12)``.
Modes are refined, strictly re-sorted by load factor, checked for
K-orthogonality, normalised to ``max(|phi|) = 1`` and given a deterministic
sign.  The dense solver is deliberately limited to 240 free DOFs and the
input mesh is never modified.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
import operator
import os
from pathlib import Path
import stat
import sys
import tempfile
import xml.etree.ElementTree as ET

from .errors import ModelError, SolveFailed
from .t6 import (
    MeshT6,
    T6Result,
    _GAUSS_POINTS,
    _GAUSS_WEIGHT,
    _shape_derivatives,
    _validate_mesh_t6,
    solve_t6,
    t3_to_t6,
)

DENSE_DOF_LIMIT = 240
VTK_QUADRATIC_TRIANGLE = 22
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_JSON_COUNTER_LIMIT = 10**9
_MIN_NORMAL = sys.float_info.min
_SUBNORMAL_FLOOR = _MIN_NORMAL * 1e6
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

# 6-point degree-4 Dunavant quadrature on the reference triangle
# (0, 0), (1, 0), (0, 1) of area 1/2.  It is exact for degree-4 polynomials,
# hence exact for the degree-3 geometric-stiffness integrand of a
# straight-sided quadratic triangle.
_DUNAVANT_A = 0.4459484909159649
_DUNAVANT_B = 0.09157621350977074
_DUNAVANT_WEIGHT_A = 0.11169079483900574
_DUNAVANT_WEIGHT_B = 0.054975871827660935


def _build_buckling_points():
    points = []
    for a, weight in (
            (_DUNAVANT_A, _DUNAVANT_WEIGHT_A),
            (_DUNAVANT_B, _DUNAVANT_WEIGHT_B)):
        c = 1.0 - 2.0 * a
        points.extend((
            (a, a, weight),
            (c, a, weight),
            (a, c, weight),
        ))
    return tuple(points)


_BUCKLING_POINTS = _build_buckling_points()
_JACOBIAN_CHECK_POINTS = (
    (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
    (0.5, 0.0), (0.5, 0.5), (0.0, 0.5),
    (1.0 / 3.0, 1.0 / 3.0),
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


def _json_counter(value, name, *, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > _JSON_COUNTER_LIMIT):
        raise ModelError(f"{name} must be an integer in range")
    return value


def _validate_json_payload(payload, label):
    """Recursively validate counters and finite numbers of a JSON payload."""
    if isinstance(payload, bool):
        return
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


def _validate_mode(mode):
    if not isinstance(mode, T6BucklingMode):
        raise ModelError("invalid T6 buckling mode object")
    _json_counter(mode.mode_index, "mode_index", minimum=1)
    load_factor = _finite_json_number(mode.load_factor, "load_factor")
    if not load_factor > 0.0:
        raise ModelError("load_factor must be greater than zero")
    residual = _finite_json_number(
        mode.relative_residual, "relative_residual")
    if residual < 0.0:
        raise ModelError("relative_residual must be non-negative")
    rows = mode.displacements
    if not isinstance(rows, (tuple, list)):
        raise ModelError("invalid displacements storage")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ModelError("displacements rows must be (ux, uy) pairs")
        for value in row:
            _finite_json_number(value, "displacement")


def _validate_result(result):
    if not isinstance(result, T6BucklingResult):
        raise ModelError("invalid T6 buckling result object")
    if result.plane_strain is not True and result.plane_strain is not False:
        raise ModelError("plane_strain must be True or False")
    thickness = _finite_json_number(result.thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    _json_counter(result.n_nodes, "n_nodes")
    _json_counter(result.n_elements, "n_elements")
    _json_counter(result.n_free_dofs, "n_free_dofs")
    _json_counter(result.n_requested_modes, "n_requested_modes", minimum=1)
    max_residual = _finite_json_number(
        result.max_relative_residual, "max_relative_residual")
    max_orthogonality = _finite_json_number(
        result.max_orthogonality_error, "max_orthogonality_error")
    if max_residual < 0.0 or max_orthogonality < 0.0:
        raise ModelError(
            "residual and orthogonality errors must be non-negative")
    modes = result.modes
    if not isinstance(modes, (tuple, list)):
        raise ModelError("invalid modes storage")
    if not modes:
        raise ModelError("modes must not be empty")
    for mode in modes:
        _validate_mode(mode)
        if len(mode.displacements) != result.n_nodes:
            raise ModelError(
                "mode displacements length does not match n_nodes")
    prebuckling = result.prebuckling
    if not isinstance(prebuckling, T6Result):
        raise ModelError("prebuckling must be a catory.T6Result")
    payload = prebuckling.to_dict()
    _validate_json_payload(payload, "prebuckling")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _json_counter(
            getattr(prebuckling, name), f"prebuckling.{name}")
    if (prebuckling.n_nodes != result.n_nodes
            or prebuckling.n_elements != result.n_elements):
        raise ModelError("prebuckling counts do not match the buckling result")
    if prebuckling.plane_strain is not result.plane_strain:
        raise ModelError(
            "prebuckling plane_strain does not match the buckling result")


@dataclass(frozen=True)
class T6BucklingMode:
    """One T6 buckling mode normalised to max(|phi|) = 1."""

    mode_index: int
    load_factor: float
    relative_residual: float
    displacements: tuple[tuple[float, float], ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_mode(self)
        return {
            "mode_index": self.mode_index,
            "load_factor": self.load_factor,
            "relative_residual": self.relative_residual,
            "displacements": [list(row) for row in self.displacements],
        }


@dataclass(frozen=True)
class T6BucklingResult:
    """Result of a linear 2D T6 buckling analysis."""

    modes: tuple[T6BucklingMode, ...]
    prebuckling: T6Result
    plane_strain: bool
    thickness_m: float
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    n_requested_modes: int
    max_relative_residual: float
    max_orthogonality_error: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_result(self)
        return {
            "modes": [mode.to_dict() for mode in self.modes],
            "prebuckling": self.prebuckling.to_dict(),
            "plane_strain": self.plane_strain,
            "thickness_m": self.thickness_m,
            "n_nodes": self.n_nodes,
            "n_elements": self.n_elements,
            "n_free_dofs": self.n_free_dofs,
            "n_requested_modes": self.n_requested_modes,
            "max_relative_residual": self.max_relative_residual,
            "max_orthogonality_error": self.max_orthogonality_error,
        }

    def write_vtu(self, mesh, path, *, mode_index=1):
        """Write one buckling mode as VTK XML using type 22 (quadratic triangle).

        Symbolic links on the target path or any of its parent directories,
        non-regular targets (FIFO, directory), control characters in the path
        and the shared heavy lock ``/tmp/catory-heavy.lock`` are refused.  The
        write is atomic through a temporary file in the target directory and
        ``os.replace``, so hard-link aliases keep their old contents.  The
        input mesh is never modified.
        """
        _validate_result(self)
        if not isinstance(mesh, MeshT6):
            raise ModelError("mesh must be a catory.MeshT6")
        points, cells = _validate_mesh_t6(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the buckling result")
        if isinstance(mode_index, bool):
            raise ModelError(
                f"mode_index must be an integer "
                f"({type(mode_index).__name__})")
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
            f"{ux!r} {uy!r} 0.0"
            for ux, uy in mode.displacements) + "\n"
        ET.SubElement(piece, "CellData")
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
            str(6 * (i + 1)) for i in range(len(cells))) + "\n"
        types = ET.SubElement(
            cell_arrays, "DataArray",
            {"type": "UInt8", "Name": "types", "format": "ascii"})
        types.text = "\n" + "\n".join(
            str(VTK_QUADRATIC_TRIANGLE) for _ in cells) + "\n"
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


def _axis_index(raw_axis):
    if isinstance(raw_axis, str):
        if raw_axis not in ("x", "y"):
            raise ModelError("axis must be 'x' or 'y'")
        return 0 if raw_axis == "x" else 1
    if isinstance(raw_axis, bool):
        raise ModelError(
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})")
    try:
        axis = operator.index(raw_axis)
    except TypeError:
        raise ModelError(
            f"axis must be 'x', 'y', 0 or 1 ({type(raw_axis).__name__})"
        ) from None
    if axis not in (0, 1):
        raise ModelError("axis must be 'x', 'y', 0 or 1")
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
    return set(entries)


def _force_vector(raw, n_nodes, free_map, n_free):
    if (isinstance(raw, (str, bytes, bytearray))
            or not isinstance(raw, Mapping)):
        raise ModelError(
            "nodal_forces must be a mapping of (node, axis) to values")
    if len(raw) == 0:
        raise ModelError("nodal_forces must not be empty")
    terms = {}
    for key, value in raw.items():
        dof = _dof_from_entry(key, n_nodes, "nodal_forces")
        number = _number(value, "nodal_forces")
        terms.setdefault(dof, []).append(number)
    forces = [0.0] * n_free
    clean = {}
    for dof, values in terms.items():
        try:
            total = math.fsum(values)
        except (OverflowError, ValueError):
            raise ModelError(
                "summed nodal force outside the finite floating-point range"
            ) from None
        if not math.isfinite(total):
            raise ModelError(
                "assembled nodal force vector has a non-finite entry")
        if total == 0.0:
            continue
        clean[dof] = total
        index = free_map[2 * dof[0] + dof[1]]
        if index >= 0:
            forces[index] = total
    if not any(value != 0.0 for value in forces):
        raise ModelError(
            "nodal_forces is zero on all free degrees of freedom")
    return clean, forces


def _symmetrise(matrix):
    n = len(matrix)
    return [[0.5 * matrix[i][j] + 0.5 * matrix[j][i] for j in range(n)]
            for i in range(n)]


def _all_finite(matrix):
    return all(math.isfinite(value) for row in matrix for value in row)


def _add_term(terms, row, column, value):
    bucket = terms[row][column]
    if bucket is None:
        terms[row][column] = [value]
    else:
        bucket.append(value)


def _finalise_terms(terms, n, label):
    matrix = [[0.0] * n for _ in range(n)]
    try:
        for i in range(n):
            row_terms = terms[i]
            row = matrix[i]
            for j in range(n):
                bucket = row_terms[j]
                if bucket is not None:
                    row[j] = math.fsum(bucket)
    except (OverflowError, ValueError):
        raise SolveFailed(f"{label} assembly overflowed f64") from None
    matrix = _symmetrise(matrix)
    if not _all_finite(matrix):
        raise SolveFailed(f"assembled {label} has a non-finite entry")
    return matrix


def _elastic_matrix_unit(poisson, plane_strain):
    """Dimensionless constitutive entries (E = 1) so small E never underflows."""
    try:
        if plane_strain:
            denominator = (1.0 + poisson) * (1.0 - 2.0 * poisson)
            factor = 1.0 / denominator
            c11 = factor * (1.0 - poisson)
            c12 = factor * poisson
            c33 = factor * 0.5 * (1.0 - 2.0 * poisson)
        else:
            denominator = 1.0 - poisson * poisson
            factor = 1.0 / denominator
            c11 = factor
            c12 = factor * poisson
            c33 = factor * 0.5 * (1.0 - poisson)
    except (OverflowError, ZeroDivisionError):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range") from None
    if not all(math.isfinite(value) for value in (c11, c12, c33)):
        raise ModelError(
            "elastic stiffness coefficients outside the finite range")
    return c11, c12, c33


def _reference_gradients_scaled(points, cell, xi, eta, element_index):
    """Recentered, length-scaled T6 shape gradients and Jacobian determinant."""
    _, dxi, deta = _shape_derivatives(xi, eta)
    x0, y0 = points[cell[0]]
    dxs = [points[node][0] - x0 for node in cell]
    dys = [points[node][1] - y0 for node in cell]
    if not all(math.isfinite(value) for value in dxs + dys):
        raise ModelError(
            f"element {element_index} has non-finite local coordinates")
    length_scale = max(max(abs(value) for value in dxs),
                       max(abs(value) for value in dys))
    if not math.isfinite(length_scale) or length_scale <= 0.0:
        raise ModelError(
            f"element {element_index} is degenerate "
            "(zero characteristic length)")
    xs = [value / length_scale for value in dxs]
    ys = [value / length_scale for value in dys]
    try:
        dx_dxi = math.fsum(dxi[k] * xs[k] for k in range(6))
        dx_deta = math.fsum(deta[k] * xs[k] for k in range(6))
        dy_dxi = math.fsum(dxi[k] * ys[k] for k in range(6))
        dy_deta = math.fsum(deta[k] * ys[k] for k in range(6))
    except (ValueError, OverflowError):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian") from None
    if not all(math.isfinite(value) for value in
               (dx_dxi, dx_deta, dy_dxi, dy_deta)):
        raise ModelError(
            f"element {element_index} has a non-finite Jacobian")
    det_hat = dx_dxi * dy_deta - dy_dxi * dx_deta
    if not math.isfinite(det_hat) or det_hat <= 0.0:
        raise ModelError(
            f"element {element_index} has non-positive or non-finite "
            f"Jacobian determinant {det_hat!r} "
            "(degenerate, inverted or concave T6 triangle)")
    inv = 1.0 / det_hat
    try:
        dndx_hat = tuple(
            math.fsum((dy_deta * dxi[k], -dy_dxi * deta[k])) * inv
            for k in range(6))
        dndy_hat = tuple(
            math.fsum((-dx_deta * dxi[k], dx_dxi * deta[k])) * inv
            for k in range(6))
    except (ValueError, OverflowError):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients") from None
    if not all(math.isfinite(value) for value in dndx_hat + dndy_hat):
        raise ModelError(
            f"element {element_index} has non-finite shape gradients")
    return dndx_hat, dndy_hat, det_hat, length_scale


def _check_t6_jacobian_everywhere(points, cell, element_index):
    """Verify det J(xi, eta) > 0 everywhere on the reference T6 triangle.

    For a quadratic triangle T6, det J(xi, eta) is a quadratic polynomial on
    T = {xi >= 0, eta >= 0, xi + eta <= 1}.  Its global minimum over the closed
    triangle is attained at a vertex, an edge stationary point, or the unique
    interior stationary point (if the Hessian is non-singular).
    """
    _, _, q00, length_scale = _reference_gradients_scaled(
        points, cell, 0.0, 0.0, element_index)
    _, _, q10, _ = _reference_gradients_scaled(
        points, cell, 1.0, 0.0, element_index)
    _, _, q01, _ = _reference_gradients_scaled(
        points, cell, 0.0, 1.0, element_index)
    _, _, qm1, _ = _reference_gradients_scaled(
        points, cell, 0.5, 0.0, element_index)
    _, _, qm2, _ = _reference_gradients_scaled(
        points, cell, 0.5, 0.5, element_index)
    _, _, qm3, _ = _reference_gradients_scaled(
        points, cell, 0.0, 0.5, element_index)

    # Exact quadratic coefficients of q(xi, eta) = a + b*xi + c*eta + d*xi^2 + e*xi*eta + f*eta^2.
    b = 4.0 * qm1 - 3.0 * q00 - q10
    c = 4.0 * qm3 - 3.0 * q00 - q01
    d = 2.0 * q10 + 2.0 * q00 - 4.0 * qm1
    f = 2.0 * q01 + 2.0 * q00 - 4.0 * qm3
    e = 4.0 * (qm2 - qm1 - qm3 + q00)

    candidates = []
    # Edge eta = 0: q(xi, 0) = a + b*xi + d*xi^2.
    if d != 0.0 and math.isfinite(d):
        xi_c = -b / (2.0 * d)
        if math.isfinite(xi_c) and 0.0 < xi_c < 1.0:
            candidates.append((xi_c, 0.0))
    # Edge xi = 0: q(0, eta) = a + c*eta + f*eta^2.
    if f != 0.0 and math.isfinite(f):
        eta_c = -c / (2.0 * f)
        if math.isfinite(eta_c) and 0.0 < eta_c < 1.0:
            candidates.append((0.0, eta_c))
    # Hypotenuse eta = 1 - xi: g(xi) = g0 + g1*xi + g2*xi^2.
    g2 = d - e + f
    g1 = b - c + e - 2.0 * f
    if g2 != 0.0 and math.isfinite(g2):
        xi_c = -g1 / (2.0 * g2)
        if math.isfinite(xi_c) and 0.0 < xi_c < 1.0:
            candidates.append((xi_c, 1.0 - xi_c))
    # Interior stationary point: 2*d*xi + e*eta = -b, e*xi + 2*f*eta = -c.
    det_h = 4.0 * d * f - e * e
    if det_h != 0.0 and math.isfinite(det_h):
        xi_c = (-2.0 * f * b + e * c) / det_h
        eta_c = (e * b - 2.0 * d * c) / det_h
        if (math.isfinite(xi_c) and math.isfinite(eta_c)
                and xi_c > 0.0 and eta_c > 0.0 and xi_c + eta_c < 1.0):
            candidates.append((xi_c, eta_c))

    max_det = max(q00, q10, q01, qm1, qm2, qm3)
    min_allowed = 1e-12 * max_det
    if min(q00, q10, q01, qm1, qm2, qm3) <= min_allowed:
        raise ModelError(
            f"element {element_index} has singular or non-positive Jacobian "
            "determinant on the T6 reference triangle")

    for xi, eta in candidates:
        _, _, det_c, _ = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        if det_c <= min_allowed:
            raise ModelError(
                f"element {element_index} has singular or non-positive "
                f"Jacobian determinant {det_c!r} on the T6 reference triangle")
    return length_scale


def _element_geometry(points, cell, element_index):
    """Validate Jacobian everywhere on T6 and retain stiffness/geometric rules."""
    length_scale = _check_t6_jacobian_everywhere(points, cell, element_index)
    for xi, eta in _JACOBIAN_CHECK_POINTS:
        _reference_gradients_scaled(points, cell, xi, eta, element_index)
    stiffness_gauss = []
    for xi, eta in _GAUSS_POINTS:
        dndx_hat, dndy_hat, det_hat, _scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        stiffness_gauss.append((dndx_hat, dndy_hat, det_hat))
    geometric_gauss = []
    for xi, eta, weight in _BUCKLING_POINTS:
        dndx_hat, dndy_hat, det_hat, _scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        geometric_gauss.append((dndx_hat, dndy_hat, det_hat, weight))
    return length_scale, tuple(stiffness_gauss), tuple(geometric_gauss)


def _element_stiffness(gauss, thickness, young, c11, c12, c33, element_index):
    d_scale = max(abs(c11), abs(c12), abs(c33))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise SolveFailed(
            f"element {element_index} has degenerate constitutive matrix")
    c11_n = c11 / d_scale
    c12_n = c12 / d_scale
    c33_n = c33 / d_scale
    gauss_data = []
    for dndx, dndy, det_hat in gauss:
        bxx = [0.0] * 12
        byy = [0.0] * 12
        bxy = [0.0] * 12
        for k in range(6):
            bxx[2 * k] = dndx[k]
            byy[2 * k + 1] = dndy[k]
            bxy[2 * k] = dndy[k]
            bxy[2 * k + 1] = dndx[k]
        gauss_data.append((bxx, byy, bxy, det_hat))
    dimless = [[0.0] * 12 for _ in range(12)]
    try:
        for i in range(12):
            for j in range(i, 12):
                terms = []
                for bxx, byy, bxy, det_hat in gauss_data:
                    integrand = math.fsum((
                        c11_n * bxx[i] * bxx[j],
                        c11_n * byy[i] * byy[j],
                        c12_n * bxx[i] * byy[j],
                        c12_n * byy[i] * bxx[j],
                        c33_n * bxy[i] * bxy[j],
                    ))
                    terms.append(_GAUSS_WEIGHT * det_hat * integrand)
                value = math.fsum(terms)
                dimless[i][j] = value
                dimless[j][i] = value
    except (OverflowError, ValueError):
        raise SolveFailed(
            f"element {element_index} stiffness calculation overflowed f64"
        ) from None
    tm, te = math.frexp(thickness)
    ym, ye = math.frexp(young)
    dm, de = math.frexp(d_scale)
    scale_m = tm * ym * dm
    scale_e = te + ye + de
    stiffness = [[0.0] * 12 for _ in range(12)]
    message = (
        f"element {element_index} stiffness is outside the finite f64 range")
    for i in range(12):
        for j in range(i, 12):
            value = dimless[i][j]
            if value == 0.0:
                scaled = 0.0
            else:
                vm, ve = math.frexp(value)
                try:
                    scaled = math.ldexp(vm * scale_m, ve + scale_e)
                except OverflowError:
                    raise SolveFailed(message) from None
            if not math.isfinite(scaled):
                raise SolveFailed(message)
            stiffness[i][j] = scaled
            stiffness[j][i] = scaled
    return stiffness


def _check_rigid_body_constraints(points, cells, fixed):
    """Verify every connected component suppresses all 3 rigid 2D modes."""
    n_nodes = len(points)
    adjacency = [set() for _ in range(n_nodes)]
    for cell in cells:
        for a in cell:
            for b in cell:
                if a != b:
                    adjacency[a].add(b)
    visited = [False] * n_nodes
    for start in range(n_nodes):
        if visited[start] or not adjacency[start]:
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
        origin_x, origin_y = points[component[0]]
        try:
            offsets = [
                (points[node][0] - origin_x, points[node][1] - origin_y)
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
        for node, (dx, dy) in zip(component, offsets):
            dx /= scale
            dy /= scale
            if (node, 0) in fixed:
                rows.append([1.0, 0.0, -dy])
            if (node, 1) in fixed:
                rows.append([0.0, 1.0, dx])
        if len(rows) < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")
        rank = 0
        n_rows = len(rows)
        for col in range(3):
            pivot_row = max(
                range(rank, n_rows), key=lambda r: abs(rows[r][col]))
            pivot = rows[pivot_row][col]
            if abs(pivot) <= 1e-10:
                continue
            rows[rank], rows[pivot_row] = rows[pivot_row], rows[rank]
            inv_p = 1.0 / pivot
            pivot_values = rows[rank]
            for r in range(rank + 1, n_rows):
                factor = rows[r][col] * inv_p
                if factor != 0.0:
                    for c in range(col, 3):
                        rows[r][c] -= factor * pivot_values[c]
            rank += 1
            if rank == 3:
                break
        if rank < 3:
            raise ModelError(
                "unconstrained rigid-body mode in connected component, "
                "check fixed_dofs")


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
                if not math.isfinite(value):
                    raise SolveFailed(f"{label} factorization overflowed f64")
                if not value > 0.0:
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


def _solve_lower_columns(lower, right):
    n = len(lower)
    result = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row = list(right[i])
        lower_i = lower[i]
        for k in range(i):
            factor = lower_i[k]
            if factor == 0.0:
                continue
            previous = result[k]
            for col in range(n):
                row[col] -= factor * previous[col]
                if not math.isfinite(row[col]):
                    raise SolveFailed(
                        "Cholesky forward substitution overflowed f64")
        inv = 1.0 / lower_i[i]
        for col in range(n):
            row[col] *= inv
            if not math.isfinite(row[col]):
                raise SolveFailed(
                    "Cholesky forward substitution produced non-finite values")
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
                raise SolveFailed("Cholesky back-substitution overflowed f64")
        result[i] = value / lower[i][i]
        if not math.isfinite(result[i]):
            raise SolveFailed(
                "Cholesky back-substitution produced non-finite values")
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
                raise SolveFailed(
                    "Cholesky forward substitution overflowed f64")
        result[i] = value / lower_i[i]
        if not math.isfinite(result[i]):
            raise SolveFailed(
                "Cholesky forward substitution produced non-finite values")
    return result


def _solve_cholesky(lower, vector):
    return _solve_upper_transpose(lower, _solve_lower_vector(lower, vector))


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
        value = math.hypot(*vector)
    except (OverflowError, ValueError):
        return math.inf
    return value


def _scaled_relative_residual(vec_a, scale_b, vec_b):
    """Relative residual ``||a + scale_b * b|| / (||a|| + ||scale_b b||)``.

    Both vectors are shifted by powers of two through ``frexp``/``ldexp``
    so near-maximum and subnormal magnitudes stay accurate and no ``0.5/s``
    intermediate is formed.
    """
    if not math.isfinite(scale_b):
        return math.inf
    if any(not math.isfinite(value) for value in vec_a):
        return math.inf
    if any(not math.isfinite(value) for value in vec_b):
        return math.inf
    max_a = max((abs(value) for value in vec_a), default=0.0)
    max_b = max((abs(value) for value in vec_b), default=0.0)
    if max_a == 0.0 and (scale_b == 0.0 or max_b == 0.0):
        return 0.0
    exp_a = math.frexp(max_a)[1] if max_a > 0.0 else -10**9
    if scale_b != 0.0 and max_b > 0.0:
        sb_m, sb_e = math.frexp(scale_b)
        exp_b = sb_e + math.frexp(max_b)[1]
    else:
        sb_m, sb_e = 0.0, 0
        exp_b = -10**9
    shift = max(exp_a, exp_b)
    try:
        a_s = [
            0.0 if value == 0.0 else math.ldexp(value, -shift)
            for value in vec_a
        ]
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
    except OverflowError:
        return math.inf
    numerator = _norm([a + b for a, b in zip(a_s, b_s)])
    denominator = _norm(a_s) + _norm(b_s)
    if (not math.isfinite(numerator) or not math.isfinite(denominator)
            or denominator == 0.0):
        return math.inf
    return numerator / denominator


_FMA = getattr(math, "fma", None)
_SPLIT = 134217729.0  # 2**27 + 1, Dekker split for a portable two-product


def _two_product(left, right, product):
    if _FMA is not None:
        try:
            return _FMA(left, right, -product)
        except (OverflowError, ValueError):
            return 0.0
    try:
        ca = _SPLIT * left
        ah = ca - (ca - left)
        al = left - ah
        cb = _SPLIT * right
        bh = cb - (cb - right)
        bl = right - bh
        error = ((ah * bh - product) + ah * bl + al * bh) + al * bl
    except (OverflowError, ValueError):
        return 0.0
    return error if math.isfinite(error) else 0.0


def _accurate_matvec(matrix, vector):
    """Matvec with compensated products so near-cancellation stays visible."""
    result = []
    for row in matrix:
        terms = []
        for a, b in zip(row, vector):
            try:
                product = a * b
            except (OverflowError, ValueError):
                raise SolveFailed(
                    "matrix-vector product overflowed f64") from None
            if not math.isfinite(product):
                raise SolveFailed("matrix-vector product overflowed f64")
            terms.append(product)
            error = _two_product(a, b, product)
            if error != 0.0:
                terms.append(error)
        try:
            value = math.fsum(terms)
        except (ValueError, OverflowError):
            raise SolveFailed("matrix-vector product overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed("matrix-vector product is not finite")
        result.append(value)
    return result


def _accurate_dot(left, right):
    terms = []
    for a, b in zip(left, right):
        try:
            product = a * b
        except (OverflowError, ValueError):
            raise SolveFailed("dot product overflowed f64") from None
        if not math.isfinite(product):
            raise SolveFailed("dot product overflowed f64")
        terms.append(product)
        error = _two_product(a, b, product)
        if error != 0.0:
            terms.append(error)
    try:
        value = math.fsum(terms)
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


def _mode_residual(phi, lam, K, Kg):
    Kphi = _accurate_matvec(K, phi)
    Kgphi = _accurate_matvec(Kg, phi)
    return _scaled_relative_residual(Kphi, lam, Kgphi)


def _rayleigh_load_factor(phi, lam, K, Kg):
    """Rayleigh quotient ``-phi^T K phi / (phi^T K_g phi)`` when valid."""
    Kphi = _accurate_matvec(K, phi)
    Kgphi = _accurate_matvec(Kg, phi)
    numerator = _accurate_dot(phi, Kphi)
    denominator = _accurate_dot(phi, Kgphi)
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
        Kphi = _accurate_matvec(K, phi)
        Kgphi = _accurate_matvec(Kg, phi)
        residual_vector = [
            math.fsum((a, lam * b)) for a, b in zip(Kphi, Kgphi)]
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
                or not all(math.isfinite(value)
                           for value in candidate_phi)):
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


def _jacobi_eigen(matrix, tol, max_sweeps):
    n = len(matrix)
    A = [list(row) for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    diagonal_scale = max(abs(A[i][i]) for i in range(n))
    if not math.isfinite(diagonal_scale) or diagonal_scale <= 0.0:
        raise SolveFailed("transformed buckling matrix has invalid scale")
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
                if not math.isfinite(disc) or disc == 0.0:
                    raise SolveFailed("Jacobi rotation is not finite")
                if delta != 0.0:
                    denom = delta + math.copysign(disc, delta)
                else:
                    denom = disc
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
        converged = True
        for i in range(n - 1):
            Ai = A[i]
            diagonal_i = abs(Ai[i])
            for j in range(i + 1, n):
                value = abs(Ai[j])
                if value == 0.0:
                    continue
                diagonal_j = abs(A[j][j])
                scale = math.sqrt(diagonal_i) * math.sqrt(diagonal_j)
                if scale == 0.0 or value > tol * scale:
                    converged = False
                    break
            if not converged:
                break
        if converged:
            return [A[i][i] for i in range(n)], V
    raise SolveFailed(
        "cyclic Jacobi eigensolver did not converge within "
        f"{max_sweeps} sweeps")


def _scaled_load_factor(k_scale, kg_scale, r, mode_number):
    """Evaluate ``(k_scale / kg_scale) * r`` without intermediate overflow."""
    km, ke = math.frexp(k_scale)
    gm, ge = math.frexp(kg_scale)
    rm, re = math.frexp(r)
    mantissa = (km * rm) / gm
    exponent = ke + re - ge
    try:
        lam = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            f"load factor overflowed f64 for mode {mode_number}") from None
    if not math.isfinite(lam) or lam <= 0.0:
        raise SolveFailed(f"invalid load factor for mode {mode_number}")
    return lam


def _full_vector(values, free_map, n_nodes):
    rows = []
    for node in range(n_nodes):
        ux_index = free_map[2 * node]
        uy_index = free_map[2 * node + 1]
        ux = values[ux_index] if ux_index >= 0 else 0.0
        uy = values[uy_index] if uy_index >= 0 else 0.0
        if not (math.isfinite(ux) and math.isfinite(uy)):
            raise SolveFailed("non-finite mode displacement")
        rows.append((ux, uy))
    return tuple(rows)


def _von_mises(sxx, syy, szz, sxy):
    scale = max(abs(sxx), abs(syy), abs(szz), abs(sxy))
    if not math.isfinite(scale):
        return math.inf
    if scale == 0.0:
        return 0.0
    a = sxx / scale
    b = syy / scale
    c = szz / scale
    t = sxy / scale
    return scale * math.sqrt(
        0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3.0 * t * t)


def _direct_prebuckling(
        recentered_points, cells, geometries, element_matrices, free_map,
        free_forces, clean_forces, fixed, K_scaled, lower, k_scale,
        n_nodes, n_free, young, nu, thickness, plane_strain,
        c11_u, c12_u, c33_u):
    """Fallback linear static solve consistent with the assembled K_ff."""
    try:
        rhs_scaled = [value / k_scale for value in free_forces]
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed("prebuckling force scaling overflowed f64") from None
    if not all(math.isfinite(value) for value in rhs_scaled):
        raise SolveFailed("prebuckling force vector is not finite")
    u_free = _solve_cholesky(lower, rhs_scaled)
    residual = _scaled_relative_residual(
        _matvec(K_scaled, u_free), -1.0, rhs_scaled)
    if math.isfinite(residual) and residual > 1e-13:
        try:
            current = _matvec(K_scaled, u_free)
            correction = _solve_cholesky(
                lower, [a - b for a, b in zip(current, rhs_scaled)])
            candidate = [u + d for u, d in zip(u_free, correction)]
            if all(math.isfinite(value) for value in candidate):
                candidate_residual = _scaled_relative_residual(
                    _matvec(K_scaled, candidate), -1.0, rhs_scaled)
                if (math.isfinite(candidate_residual)
                        and candidate_residual < residual):
                    u_free = candidate
                    residual = candidate_residual
        except SolveFailed:
            pass
    if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
        raise SolveFailed(
            f"prebuckling relative residual {residual!r} exceeds "
            f"{_RESIDUAL_LIMIT}")
    if not all(math.isfinite(value) for value in u_free):
        raise SolveFailed("non-finite displacement solution")

    full_u = [0.0] * (2 * n_nodes)
    for node in range(n_nodes):
        for axis in (0, 1):
            index = free_map[2 * node + axis]
            if index >= 0:
                full_u[2 * node + axis] = u_free[index]
    external = [0.0] * (2 * n_nodes)
    for (node, axis), value in clean_forces.items():
        external[2 * node + axis] = value

    internal_terms = [[] for _ in range(2 * n_nodes)]
    for cell, ke in zip(cells, element_matrices):
        local_u = [full_u[2 * node + axis]
                   for node in cell for axis in (0, 1)]
        local_force = _matvec(ke, local_u)
        for k, node in enumerate(cell):
            internal_terms[2 * node].append(local_force[2 * k])
            internal_terms[2 * node + 1].append(local_force[2 * k + 1])
    try:
        internal = [math.fsum(terms) for terms in internal_terms]
    except (OverflowError, ValueError):
        raise SolveFailed("internal force assembly overflowed f64") from None
    if not all(math.isfinite(value) for value in internal):
        raise SolveFailed("non-finite internal nodal force")

    displacements = []
    reactions = []
    for node in range(n_nodes):
        ux = full_u[2 * node]
        uy = full_u[2 * node + 1]
        try:
            rx = math.fsum((internal[2 * node], -external[2 * node]))
            ry = math.fsum((internal[2 * node + 1], -external[2 * node + 1]))
        except (OverflowError, ValueError):
            raise SolveFailed("reaction computation overflowed f64") from None
        if not all(math.isfinite(value) for value in (ux, uy, rx, ry)):
            raise SolveFailed("non-finite nodal displacement or reaction")
        displacements.append((ux, uy))
        reactions.append((rx, ry))

    element_stresses = []
    for element_index, cell in enumerate(cells):
        dndx_hat, dndy_hat, _det_hat, length_scale = (
            _reference_gradients_scaled(
                recentered_points, cell, 1.0 / 3.0, 1.0 / 3.0,
                element_index))
        dndx = tuple(value / length_scale for value in dndx_hat)
        dndy = tuple(value / length_scale for value in dndy_hat)
        ux = [full_u[2 * node] for node in cell]
        uy = [full_u[2 * node + 1] for node in cell]
        try:
            exx = math.fsum(dndx[k] * ux[k] for k in range(6))
            eyy = math.fsum(dndy[k] * uy[k] for k in range(6))
            gamma_xy = math.fsum(
                dndy[k] * ux[k] + dndx[k] * uy[k] for k in range(6))
            sxx = young * math.fsum((c11_u * exx, c12_u * eyy))
            syy = young * math.fsum((c12_u * exx, c11_u * eyy))
            sxy = young * (c33_u * gamma_xy)
        except (OverflowError, ValueError):
            raise SolveFailed(
                "element stress calculation overflowed f64") from None
        if plane_strain:
            szz = nu * (sxx + syy)
        else:
            szz = 0.0
        von_mises = _von_mises(sxx, syy, szz, sxy)
        if not all(math.isfinite(value)
                   for value in (sxx, syy, sxy, von_mises)):
            raise SolveFailed("non-finite element stress")
        element_stresses.append((sxx, syy, sxy, von_mises))

    fx_terms = []
    fy_terms = []
    moment_terms = []
    for node, (x, y) in enumerate(recentered_points):
        fx = internal[2 * node]
        fy = internal[2 * node + 1]
        fx_terms.append(fx)
        fy_terms.append(fy)
        moment_terms.append(x * fy - y * fx)
    try:
        sum_fx = math.fsum(fx_terms)
        sum_fy = math.fsum(fy_terms)
        sum_mz = math.fsum(moment_terms)
        force_scale = math.fsum(
            abs(internal[2 * node]) + abs(internal[2 * node + 1])
            for node in range(n_nodes))
        moment_scale = math.fsum(
            abs(recentered_points[node][0] * internal[2 * node + 1])
            + abs(recentered_points[node][1] * internal[2 * node])
            for node in range(n_nodes))
        char_length = max(
            (max(abs(x), abs(y)) for x, y in recentered_points),
            default=1.0)
        moment_scale = max(moment_scale, force_scale * char_length)
    except (OverflowError, ValueError):
        raise SolveFailed(
            "global equilibrium sum outside floating-point range") from None
    if not all(math.isfinite(value)
               for value in (sum_fx, sum_fy, sum_mz, force_scale,
                             moment_scale)):
        raise SolveFailed("non-finite global equilibrium sum")
    if (abs(sum_fx) > 1e-8 * max(1.0, force_scale)
            or abs(sum_fy) > 1e-8 * max(1.0, force_scale)
            or abs(sum_mz) > 1e-8 * max(1.0, moment_scale)):
        raise SolveFailed("global equilibrium check failed")

    return T6Result(
        displacements=tuple(displacements),
        reactions=tuple(reactions),
        element_stresses_Pa=tuple(element_stresses),
        n_nodes=n_nodes,
        n_elements=len(cells),
        n_free_dofs=n_free,
        plane_strain=plane_strain,
        relative_residual=residual,
        sum_fx_N=sum_fx,
        sum_fy_N=sum_fy,
        sum_mz_Nm=sum_mz,
    )


def _prebuckling_solution(
        points, cells, geometries, element_matrices, free_map, free_forces,
        clean_forces, young, nu, thickness, plane_strain, fixed, K_scaled,
        lower, k_scale, n_nodes, n_free, c11_u, c12_u, c33_u):
    """Call solve_t6, rescaling E*t for tiny E and falling back if needed.

    The working mesh is recentered on its first node without touching the
    caller's mesh, so a translation by ``2**52`` leaves the prebuckling state
    bit-for-bit unchanged.  If an element length is far outside the safe raw
    range of :func:`catory.t6.solve_t6`, or a subnormal Young modulus would
    underflow a constitutive entry there, a direct static solve consistent
    with the assembled ``K_ff`` is used instead.
    """
    origin_x, origin_y = points[0]
    recentered_points = []
    for x, y in points:
        dx = x - origin_x
        dy = y - origin_y
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise ModelError(
                "recentered mesh coordinates are not finite")
        recentered_points.append((dx, dy))
    working_mesh = MeshT6(points=tuple(recentered_points), cells=tuple(cells))

    def direct_solve():
        return _direct_prebuckling(
            recentered_points, cells, geometries, element_matrices, free_map,
            free_forces, clean_forces, fixed, K_scaled, lower, k_scale,
            n_nodes, n_free, young, nu, thickness, plane_strain,
            c11_u, c12_u, c33_u)

    raw_safe = True
    for _cell, length_scale, _stiff, _geom in geometries:
        if not (2.0 ** -500 <= length_scale <= 2.0 ** 500):
            raw_safe = False
            break
    if not raw_safe:
        return direct_solve()

    risk_underflow = False
    for coefficient in (c11_u, c12_u, c33_u):
        if coefficient == 0.0:
            continue
        try:
            product = young * coefficient
        except OverflowError:
            product = math.inf
        if product == 0.0 or abs(product) < _MIN_NORMAL:
            risk_underflow = True
            break
    supports = {dof: 0.0 for dof in fixed}
    if not risk_underflow:
        try:
            return solve_t6(
                working_mesh,
                young_Pa=young,
                poisson=nu,
                thickness_m=thickness,
                plane_strain=plane_strain,
                fixed_dofs=supports,
                nodal_forces=clean_forces,
            )
        except ModelError as exc:
            text = str(exc)
            if ("non-finite" in text or "finite f64" in text
                    or "outside the finite" in text):
                return direct_solve()
            raise
    try:
        ym, ye = math.frexp(young)
        tm, te = math.frexp(thickness)
        effective_young = math.ldexp(ym * tm, ye + te)
    except (OverflowError, ValueError):
        raise SolveFailed(
            "prebuckling stiffness is outside the finite f64 range") from None
    if (not math.isfinite(effective_young)
            or effective_young < _MIN_NORMAL):
        raise SolveFailed(
            "prebuckling stiffness is subnormal or outside the finite range")
    try:
        result = solve_t6(
            working_mesh,
            young_Pa=effective_young,
            poisson=nu,
            thickness_m=1.0,
            plane_strain=plane_strain,
            fixed_dofs=supports,
            nodal_forces=clean_forces,
        )
    except ModelError as exc:
        text = str(exc)
        if ("non-finite" in text or "finite f64" in text
                or "outside the finite" in text):
            return direct_solve()
        raise
    # solve_t6 reports stress = effective_young * strain = t * sigma_phys.
    scaled_stresses = []
    for row in result.element_stresses_Pa:
        values = []
        for value in row:
            try:
                scaled = value / thickness
            except (OverflowError, ZeroDivisionError):
                raise SolveFailed(
                    "prebuckling stress is outside the finite f64 range"
                ) from None
            if not math.isfinite(scaled):
                raise SolveFailed(
                    "prebuckling stress is outside the finite f64 range")
            values.append(scaled)
        scaled_stresses.append(tuple(values))
    return replace(result, element_stresses_Pa=tuple(scaled_stresses))


def solve_buckling_t6(
        mesh: MeshT6,
        *,
        young_Pa: float,
        poisson: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[
            tuple[int, str]] = (),
        nodal_forces=None,
        n_modes: int = 4,
        tol: float = 1e-10,
        max_sweeps: int = 60,
) -> T6BucklingResult:
    """Solve the linear 2D T6 buckling eigenproblem.

    The prebuckling state is the linear elastic response to ``nodal_forces``
    computed by :func:`catory.t6.solve_t6`.  The geometric stiffness is the
    exact 6-point Dunavant integral of ``t (grad N)^T sigma_0 (grad N)`` from
    the prebuckling displacement field, assembled as ``G_e (x) I_2``.
    Returns the first ``n_modes`` positive load factors (compression in the
    direction of the applied loading) sorted by increasing load factor.
    """
    if not isinstance(plane_strain, bool):
        raise ModelError(
            f"plane_strain must be True or False "
            f"({type(plane_strain).__name__})")
    n_modes_value = _integer_in_range(
        n_modes, "n_modes", 1, _JSON_COUNTER_LIMIT)
    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    if not 1.0 + nu >= 1e-6:
        raise ModelError(
            "poisson is too close to the singular limits -1 or "
            "0.5/1")
    if plane_strain:
        if not 1.0 - 2.0 * nu >= 1e-6:
            raise ModelError(
                "poisson is too close to the singular limits -1 or 0.5 "
                "for plane strain")
    else:
        if not 1.0 - nu >= 1e-6:
            raise ModelError(
                "poisson is too close to the singular limits -1 or 1 "
                "for plane stress")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")
    max_sweeps_value = _integer_in_range(
        max_sweeps, "max_sweeps", 1, _JSON_COUNTER_LIMIT)

    points, cells = _validate_mesh_t6(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes)
    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError("buckling analysis needs at least one free DOF")
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python T6 buckling "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_modes_value > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    clean_forces, free_forces = _force_vector(
        nodal_forces, n_nodes, free_map, n_free)
    c11_u, c12_u, c33_u = _elastic_matrix_unit(nu, plane_strain)

    geometries = []
    for element_index, cell in enumerate(cells):
        length_scale, stiffness_gauss, geometric_gauss = _element_geometry(
            points, cell, element_index)
        geometries.append(
            (cell, length_scale, stiffness_gauss, geometric_gauss))

    _check_rigid_body_constraints(points, cells, fixed)

    # Step 1: assemble and validate the free stiffness matrix K_ff before
    # Cholesky and before the prebuckling solve.
    k_terms = [[None] * n_free for _ in range(n_free)]
    element_matrices = []
    for element_index, (cell, _length_scale, stiffness_gauss,
                        _geometric_gauss) in enumerate(geometries):
        ke = _element_stiffness(
            stiffness_gauss, thickness, young, c11_u, c12_u, c33_u,
            element_index)
        element_matrices.append(ke)
        local_free = [
            free_map[2 * node + axis] for node in cell for axis in (0, 1)]
        for i in range(12):
            gi = local_free[i]
            if gi < 0:
                continue
            ke_i = ke[i]
            for j in range(12):
                gj = local_free[j]
                if gj < 0:
                    continue
                value = ke_i[j]
                if value != 0.0:
                    _add_term(k_terms, gi, gj, value)
    K = _finalise_terms(k_terms, n_free, "stiffness matrix K_ff")

    k_abs_max = max(
        (abs(value) for row in K for value in row), default=0.0)
    if not math.isfinite(k_abs_max) or k_abs_max < _MIN_NORMAL:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal or zero; check material "
            "and geometry")
    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal or zero; check material "
            "and geometry")
    try:
        K_scaled = [[value / k_scale for value in row] for row in K]
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed("stiffness normalisation overflowed f64") from None
    if not _all_finite(K_scaled):
        raise SolveFailed("normalised stiffness matrix is not finite")
    for i in range(n_free):
        for j in range(n_free):
            if (K[i][j] != 0.0
                    and abs(K_scaled[i][j]) < _MIN_NORMAL):
                raise SolveFailed(
                    "normalised stiffness matrix entry underflowed to "
                    "subnormal precision")
    L = _cholesky(K_scaled, "stiffness matrix K_ff")
    if min(L[i][i] * L[i][i] for i in range(n_free)) <= 1e-12:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")

    # Step 2: linear prebuckling state through catory.t6.solve_t6.
    prebuckling = _prebuckling_solution(
        points, cells, geometries, element_matrices, free_map, free_forces,
        clean_forces, young, nu, thickness, plane_strain, fixed, K_scaled,
        L, k_scale, n_nodes, n_free, c11_u, c12_u, c33_u)
    if (not math.isfinite(prebuckling.relative_residual)
            or prebuckling.relative_residual > _RESIDUAL_LIMIT):
        raise SolveFailed(
            f"prebuckling relative residual "
            f"{prebuckling.relative_residual!r} exceeds {_RESIDUAL_LIMIT}")

    # Step 3: exact 6-point Dunavant geometric stiffness from the prebuckling
    # displacement field.
    d_scale = max(abs(c11_u), abs(c12_u), abs(c33_u))
    if not math.isfinite(d_scale) or d_scale <= 0.0:
        raise SolveFailed("degenerate constitutive matrix")
    c11_n = c11_u / d_scale
    c12_n = c12_u / d_scale
    c33_n = c33_u / d_scale
    tm, te = math.frexp(thickness)
    ym, ye = math.frexp(young)
    dm, de = math.frexp(d_scale)
    u_full = prebuckling.displacements

    kg_terms = [[None] * n_free for _ in range(n_free)]
    for element_index, (cell, length_scale, _stiffness_gauss,
                        geometric_gauss) in enumerate(geometries):
        ux = [u_full[node][0] for node in cell]
        uy = [u_full[node][1] for node in cell]
        gauss_terms = [[[] for _ in range(6)] for _ in range(6)]
        for dndx_hat, dndy_hat, det_hat, weight in geometric_gauss:
            try:
                ex_hat = math.fsum(
                    dndx_hat[k] * ux[k] for k in range(6))
                ey_hat = math.fsum(
                    dndy_hat[k] * uy[k] for k in range(6))
                gamma_hat = math.fsum(
                    dndy_hat[k] * ux[k] + dndx_hat[k] * uy[k]
                    for k in range(6))
            except (OverflowError, ValueError):
                raise SolveFailed(
                    "element strain calculation overflowed f64") from None
            if not all(math.isfinite(value)
                       for value in (ex_hat, ey_hat, gamma_hat)):
                raise SolveFailed("element strain is not finite")
            try:
                sxx_n = math.fsum((c11_n * ex_hat, c12_n * ey_hat))
                syy_n = math.fsum((c12_n * ex_hat, c11_n * ey_hat))
                sxy_n = c33_n * gamma_hat
            except (OverflowError, ValueError):
                raise SolveFailed(
                    "element stress calculation overflowed f64") from None
            if not all(math.isfinite(value)
                       for value in (sxx_n, syy_n, sxy_n)):
                raise SolveFailed("element stress is not finite")
            for i in range(6):
                bxi = dndx_hat[i]
                byi = dndy_hat[i]
                for j in range(i, 6):
                    bxj = dndx_hat[j]
                    byj = dndy_hat[j]
                    try:
                        integrand = math.fsum((
                            sxx_n * (bxi * bxj),
                            sxy_n * (bxi * byj + byi * bxj),
                            syy_n * (byi * byj),
                        ))
                        gauss_terms[i][j].append(
                            weight * det_hat * integrand)
                    except (OverflowError, ValueError):
                        raise SolveFailed(
                            "element geometric stiffness integration "
                            "overflowed f64") from None
        lm, le = math.frexp(length_scale)
        geometric = [[0.0] * 6 for _ in range(6)]
        for i in range(6):
            for j in range(i, 6):
                try:
                    unit_entry = math.fsum(gauss_terms[i][j])
                except (OverflowError, ValueError):
                    raise SolveFailed(
                        "element geometric stiffness integration "
                        "overflowed f64") from None
                if unit_entry == 0.0:
                    value = 0.0
                else:
                    vm, ve = math.frexp(unit_entry)
                    try:
                        value = math.ldexp(
                            (vm * tm * ym * dm) / lm,
                            ve + te + ye + de - le)
                    except OverflowError:
                        raise SolveFailed(
                            "element geometric stiffness overflowed f64"
                        ) from None
                if not math.isfinite(value):
                    raise SolveFailed(
                        "element geometric stiffness is not finite")
                geometric[i][j] = value
                geometric[j][i] = value
        local_free = [
            free_map[2 * node + axis] for node in cell for axis in (0, 1)]
        for i in range(6):
            for j in range(6):
                value = geometric[i][j]
                if value == 0.0:
                    continue
                gi_x = local_free[2 * i]
                gj_x = local_free[2 * j]
                gi_y = local_free[2 * i + 1]
                gj_y = local_free[2 * j + 1]
                if gi_x >= 0 and gj_x >= 0:
                    _add_term(kg_terms, gi_x, gj_x, value)
                if gi_y >= 0 and gj_y >= 0:
                    _add_term(kg_terms, gi_y, gj_y, value)
    Kg = _finalise_terms(
        kg_terms, n_free, "geometric stiffness matrix K_g_ff")

    kg_abs_max = max(
        (abs(value) for row in Kg for value in row), default=0.0)
    if not math.isfinite(kg_abs_max) or kg_abs_max < _MIN_NORMAL:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is subnormal or zero; "
            "check loading and geometry")
    kg_scale = max((abs(Kg[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(kg_scale) or kg_scale <= 0.0:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is degenerate or subnormal")
    if kg_scale < _MIN_NORMAL:
        raise SolveFailed(
            "geometric stiffness matrix K_g_ff is subnormal or zero; "
            "check loading and geometry")
    try:
        Kg_scaled = [[value / kg_scale for value in row] for row in Kg]
    except (OverflowError, ZeroDivisionError):
        raise SolveFailed(
            "geometric stiffness normalisation overflowed f64") from None
    if not _all_finite(Kg_scaled):
        raise SolveFailed(
            "normalised geometric stiffness matrix is not finite")
    for i in range(n_free):
        for j in range(n_free):
            if (Kg[i][j] != 0.0
                    and abs(Kg_scaled[i][j]) < _MIN_NORMAL):
                raise SolveFailed(
                    "normalised geometric stiffness matrix entry underflowed "
                    "to subnormal precision")

    # Step 4: standard symmetric eigenproblem
    # A y = mu y with A = -L^-1 Kg_scaled L^-T and lambda = (k/kg)/mu.
    C = _solve_lower_columns(L, Kg_scaled)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L, CT)
    A = [[-0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    if not _all_finite(A):
        raise SolveFailed(
            "transformed buckling operator has a non-finite entry")

    jacobi_tol = min(tol, 1e-12)
    if jacobi_tol < 1e-15:
        jacobi_tol = 1e-15
    raw_eigenvalues, V = _jacobi_eigen(
        A, jacobi_tol, max_sweeps_value)
    if any(not math.isfinite(value) for value in raw_eigenvalues):
        raise SolveFailed("buckling eigenvalues are not finite")
    max_abs_mu = max(
        (abs(value) for value in raw_eigenvalues), default=0.0)
    if max_abs_mu > 0.0:
        positive_threshold = 1e-12 * max_abs_mu
        positive = [
            idx for idx in range(n_free)
            if raw_eigenvalues[idx] > positive_threshold
        ]
    else:
        positive = []
    positive.sort(key=lambda idx: (-raw_eigenvalues[idx], idx))
    if len(positive) < n_modes_value:
        raise ModelError(
            "fewer than n_modes positive buckling modes exist")

    computed_modes = []
    for mode_number, idx in enumerate(positive[:n_modes_value], 1):
        mu = raw_eigenvalues[idx]
        if not math.isfinite(mu) or mu <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        r = 1.0 / mu
        if not math.isfinite(r) or r <= 0.0:
            raise SolveFailed(
                f"invalid buckling eigenvalue for mode {mode_number}")
        y = [V[i][idx] for i in range(n_free)]
        phi = _solve_upper_transpose(L, y)
        if not all(math.isfinite(value) for value in phi):
            raise SolveFailed(
                f"mode {mode_number} eigenvector is not finite")
        max_component = max((abs(value) for value in phi), default=0.0)
        if not math.isfinite(max_component) or max_component <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} has an invalid maximum component")
        mm, me = math.frexp(max_component)
        try:
            phi = [math.ldexp(value, -me) / mm for value in phi]
        except OverflowError:
            raise SolveFailed(
                f"mode {mode_number} normalization overflowed f64") from None
        if not all(math.isfinite(value) for value in phi):
            raise SolveFailed(
                f"mode {mode_number} has a non-finite normalised component")
        biggest = 0
        best = abs(phi[0])
        for i in range(1, n_free):
            value = abs(phi[i])
            if value > best:
                best = value
                biggest = i
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
        phi, r, residual = _refine_mode(phi, r, K_scaled, Kg_scaled)
        if (not math.isfinite(residual)
                or residual > _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")
        biggest = 0
        best = abs(phi[0])
        for i in range(1, n_free):
            value = abs(phi[i])
            if value > best:
                best = value
                biggest = i
        if not best > 0.0 or not math.isfinite(best):
            raise SolveFailed(
                f"mode {mode_number} has an invalid maximum component")
        if best != 1.0:
            try:
                phi = [value / best for value in phi]
            except OverflowError:
                raise SolveFailed(
                    f"mode {mode_number} normalization overflowed f64"
                ) from None
            residual = _mode_residual(phi, r, K_scaled, Kg_scaled)
        if phi[biggest] < 0.0:
            phi = [-value for value in phi]
            residual = _mode_residual(phi, r, K_scaled, Kg_scaled)
        if (not math.isfinite(residual)
                or residual > _RESIDUAL_LIMIT):
            raise SolveFailed(
                f"mode {mode_number} relative residual {residual!r} exceeds "
                f"{_RESIDUAL_LIMIT}")
        lam = _scaled_load_factor(k_scale, kg_scale, r, mode_number)
        computed_modes.append((lam, phi, residual, r))

    # K-orthogonality of distinct modes on the scaled symmetric pair.
    K_products = [_matvec(K_scaled, phi) for _lam, phi, _res, _r
                  in computed_modes]
    quadratic = [
        _dot(phi, product)
        for (_lam, phi, _res, _r), product in zip(computed_modes, K_products)
    ]
    for mode_number, value in enumerate(quadratic, 1):
        if not math.isfinite(value) or value <= 0.0:
            raise SolveFailed(
                f"mode {mode_number} is not positive definite in energy")
    max_orthogonality_error = 0.0
    for i in range(len(computed_modes)):
        for j in range(i + 1, len(computed_modes)):
            cross = _dot(computed_modes[j][1], K_products[i])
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
                    f"modes {i + 1} and {j + 1} are not K-orthogonal "
                    f"(normalized inner product {cross / denominator!r})")

    computed_modes.sort(key=lambda item: item[0])
    modes = []
    max_relative_residual = 0.0
    for mode_number, (lam, phi, residual, _r) in enumerate(
            computed_modes, 1):
        full = _full_vector(phi, free_map, n_nodes)
        if residual > max_relative_residual:
            max_relative_residual = residual
        modes.append(T6BucklingMode(
            mode_index=mode_number,
            load_factor=lam,
            relative_residual=residual,
            displacements=full,
        ))

    result = T6BucklingResult(
        modes=tuple(modes),
        prebuckling=prebuckling,
        plane_strain=plane_strain,
        thickness_m=thickness,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        n_requested_modes=n_modes_value,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )
    _validate_result(result)
    return result
