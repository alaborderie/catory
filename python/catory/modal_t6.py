"""Free-vibration modal analysis of quadratic 6-node triangles (T6).

The module is a pure-standard-library dense eigensolver for small and
moderate two-dimensional meshes of quadratic triangles in the standard VTK
``VTK_QUADRATIC_TRIANGLE = 22`` node ordering.  The stiffness uses the
3-point degree-2 Hammer quadrature of the exact isotropic Hooke law, which is
exact for straight-sided T6 elements.  The consistent mass integrates
``thickness * rho * N^T N`` with the 6-point degree-4 Dunavant rule (exact for
the degree-4 products ``N_i N_j`` of straight-sided T6 elements).  The lumped
mass uses the Hinton-Rock-Zienkiewicz (HRZ) diagonal scaling of that
consistent element mass: every nodal mass is strictly positive and the total
element mass ``rho * thickness * area`` is conserved exactly.  Plain row-sum
lumping is not usable for T6 because the corner-node row sums vanish on a
straight-sided element.

All element geometry is recentered on its first node and scaled by its
characteristic length, so rigid translations (including a shift by 2**52)
leave the element matrices unchanged.  The reduced symmetric generalised
eigenproblem ``K_ff phi = omega^2 M_ff phi`` is solved through Cholesky
scalings of both matrices, cyclic Jacobi diagonalisation capped at
``min(tol, 1e-12)``, and strict a-posteriori residual and M-orthogonality
checks.  The dense solver is deliberately limited to 240 free DOFs.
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

from .errors import ModelError, SolveFailed
from .t6 import (
    MeshT6,
    _GAUSS_POINTS,
    _GAUSS_WEIGHT,
    _shape_derivatives,
    _validate_mesh_t6,
    t3_to_t6,
)

DENSE_DOF_LIMIT = 240
VTK_QUADRATIC_TRIANGLE = 22
_RESIDUAL_LIMIT = 1e-10
_ORTHOGONALITY_LIMIT = 1e-10
_SUBNORMAL_FLOOR = sys.float_info.min * 1e6
_MAX_COUNTER = 10**9
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")

# 6-point degree-4 Dunavant quadrature on the reference triangle
# (0, 0), (1, 0), (0, 1) of area 1/2.  Each orbit of three points carries one
# weight and the six weights sum to 1/2.
_DUNAVANT_A = 0.4459484909159649
_DUNAVANT_B = 0.09157621350977074
_DUNAVANT_WEIGHT_A = 0.11169079483900574
_DUNAVANT_WEIGHT_B = 0.054975871827660935


def _build_mass_points():
    points = []
    for a, weight in (
            (_DUNAVANT_A, _DUNAVANT_WEIGHT_A),
            (_DUNAVANT_B, _DUNAVANT_WEIGHT_B)):
        c = 1.0 - 2.0 * a
        # Barycentric permutations (c, a, a), (a, c, a), (a, a, c) with
        # l0 = 1 - xi - eta, l1 = xi, l2 = eta.
        points.extend((
            (a, a, weight),
            (c, a, weight),
            (a, c, weight),
        ))
    return tuple(points)


_MASS_POINTS = _build_mass_points()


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
class T6ModeShape:
    """One mass-normalised free-vibration mode of a T6 mesh."""

    mode_index: int
    frequency_Hz: float
    angular_frequency_rad_s: float
    period_s: float
    generalized_mass_kg: float
    generalized_stiffness_N_m: float
    relative_residual: float
    displacements: tuple[tuple[float, float], ...]

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        _validate_mode(self)
        return {
            "mode_index": self.mode_index,
            "frequency_Hz": self.frequency_Hz,
            "angular_frequency_rad_s": self.angular_frequency_rad_s,
            "period_s": self.period_s,
            "generalized_mass_kg": self.generalized_mass_kg,
            "generalized_stiffness_N_m": self.generalized_stiffness_N_m,
            "relative_residual": self.relative_residual,
            "displacements": [list(row) for row in self.displacements],
        }


@dataclass(frozen=True)
class T6ModalResult:
    """Result of a 2D free-vibration analysis on a T6 mesh."""

    modes: tuple[T6ModeShape, ...]
    total_mass_kg: float
    mass_formulation: str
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
            "total_mass_kg": self.total_mass_kg,
            "mass_formulation": self.mass_formulation,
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
        """Write one mode shape as VTK XML using type 22 (quadratic triangle).

        Symbolic links on the target path or any of its parent directories,
        non-regular targets (FIFO, directory, device), control characters in
        the path and the shared heavy lock ``/tmp/catory-heavy.lock`` are
        refused.  The file is written atomically through a temporary file in
        the target directory followed by ``os.replace``.  The input mesh is
        never modified.
        """
        _validate_result(self)
        if not isinstance(mesh, MeshT6):
            raise ModelError("mesh must be a catory.MeshT6")
        points, cells = _validate_mesh_t6(mesh)
        if len(points) != self.n_nodes or len(cells) != self.n_elements:
            raise ModelError("mesh size does not match the T6 modal result")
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
        normalized = Path(os.path.abspath(raw_path)).resolve(strict=False)
        lock = Path(os.path.abspath(os.fspath(_HEAVY_LOCK))).resolve(
            strict=False)
        normalized_key = normalized.as_posix().lstrip("/")
        lock_key = lock.as_posix().lstrip("/")
        if (normalized_key == lock_key
                or normalized_key.startswith(lock_key + "/")):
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
        fields = ET.SubElement(grid, "FieldData")
        for name, value in (
                ("mode_index", float(mode.mode_index)),
                ("frequency_Hz", mode.frequency_Hz),
                ("angular_frequency_rad_s", mode.angular_frequency_rad_s),
                ("period_s", mode.period_s),
                ("generalized_mass_kg", mode.generalized_mass_kg),
                ("generalized_stiffness_N_m",
                 mode.generalized_stiffness_N_m),
                ("relative_residual", mode.relative_residual),
                ("frequency_hz", mode.frequency_Hz),
                ("omega_rad_s", mode.angular_frequency_rad_s)):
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


def _validate_mode(mode):
    if not isinstance(mode, T6ModeShape):
        raise ModelError("invalid T6 mode shape object")
    if (type(mode.mode_index) is not int
            or not 1 <= mode.mode_index <= _MAX_COUNTER):
        raise ModelError(
            "mode_index must be a positive integer no larger than 10**9")
    for name in (
            "frequency_Hz", "angular_frequency_rad_s", "period_s",
            "generalized_mass_kg", "generalized_stiffness_N_m",
            "relative_residual"):
        if not _finite(getattr(mode, name)):
            raise ModelError(f"non-finite {name} in T6 mode shape")
    if not mode.frequency_Hz >= 0.0 or not mode.angular_frequency_rad_s >= 0.0:
        raise ModelError("mode frequency must be non-negative")
    if not mode.period_s > 0.0:
        raise ModelError("period_s must be positive")
    if not mode.generalized_mass_kg > 0.0:
        raise ModelError("generalized_mass_kg must be positive")
    if not mode.generalized_stiffness_N_m >= 0.0:
        raise ModelError("generalized_stiffness_N_m must be non-negative")
    if not mode.relative_residual >= 0.0:
        raise ModelError("relative_residual must be non-negative")
    rows = mode.displacements
    if not isinstance(rows, (tuple, list)):
        raise ModelError("invalid displacements storage")
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ModelError("displacements rows must be (ux, uy)")
        if any(not _finite(value) for value in row):
            raise ModelError("non-finite displacement in T6 mode shape")


def _validate_result(result):
    if not isinstance(result, T6ModalResult):
        raise ModelError("invalid T6 modal result object")
    if (not isinstance(result.mass_formulation, str)
            or result.mass_formulation not in ("consistent", "lumped")):
        raise ModelError("mass_formulation must be 'consistent' or 'lumped'")
    if result.plane_strain is not True and result.plane_strain is not False:
        raise ModelError("plane_strain must be True or False")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        value = getattr(result, name)
        if (type(value) is not int
                or not 0 <= value <= _MAX_COUNTER):
            raise ModelError(
                f"{name} must be a non-negative integer no larger than 10**9")
    if (type(result.n_requested_modes) is not int
            or not 1 <= result.n_requested_modes <= _MAX_COUNTER):
        raise ModelError(
            "n_requested_modes must be a positive integer no larger than "
            "10**9")
    if not _finite(result.thickness_m) or not result.thickness_m > 0.0:
        raise ModelError("thickness_m must be finite and positive")
    if not _finite(result.total_mass_kg) or not result.total_mass_kg > 0.0:
        raise ModelError("total_mass_kg must be finite and positive")
    for name in ("max_relative_residual", "max_orthogonality_error"):
        value = getattr(result, name)
        if not _finite(value) or not value >= 0.0:
            raise ModelError(f"{name} must be finite and non-negative")
    modes = result.modes
    if not isinstance(modes, (tuple, list)):
        raise ModelError("invalid modes storage")
    for mode in modes:
        _validate_mode(mode)
        if len(mode.displacements) != result.n_nodes:
            raise ModelError(
                "mode displacements length does not match n_nodes")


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
                    "modal analysis requires homogeneous fixed displacements "
                    "(value 0)")
            number = _number(value, "fixed displacement")
            if number != 0.0:
                raise ModelError(
                    "modal analysis requires homogeneous fixed displacements "
                    "(value 0)")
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
    fixed = {}
    for dof in entries:
        fixed[dof] = 0.0
    return fixed


_JACOBIAN_CHECK_POINTS = (
    (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
    (0.5, 0.0), (0.5, 0.5), (0.0, 0.5),
    (1.0 / 3.0, 1.0 / 3.0),
)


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


def _element_geometry(points, cell, element_index):
    """Check nodes, centroid and all quadrature points; retain both rules."""
    length_scale = None
    for xi, eta in _JACOBIAN_CHECK_POINTS:
        _dx, _dy, _det, scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        if length_scale is None:
            length_scale = scale
    stiffness_gauss = []
    for xi, eta in _GAUSS_POINTS:
        dndx, dndy, det_hat, _scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        stiffness_gauss.append((dndx, dndy, det_hat))
    mass_gauss = []
    for xi, eta, weight in _MASS_POINTS:
        shape, _dxi, _deta = _shape_derivatives(xi, eta)
        _dx, _dy, det_hat, _scale = _reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        mass_gauss.append((shape, det_hat, weight))
    return length_scale, tuple(stiffness_gauss), tuple(mass_gauss)


def _elastic_matrix(poisson, plane_strain):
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


def _scaled_power_product(coefficient, scale, power, message):
    """Compute ``coefficient * scale**power`` without intermediate overflow."""
    try:
        cm, ce = math.frexp(coefficient)
        sm, se = math.frexp(scale)
        if cm == 0.0 or sm == 0.0:
            raise ModelError(message)
        value = math.ldexp(cm * (sm ** power), ce + se * power)
    except (OverflowError, ValueError):
        raise ModelError(message) from None
    if not math.isfinite(value) or value <= 0.0:
        raise ModelError(message)
    return value


def _scaled_product_product(first, second, third, message):
    """Compute ``first * second * third`` through frexp/ldexp."""
    try:
        am, ae = math.frexp(first)
        bm, be = math.frexp(second)
        cm, ce = math.frexp(third)
        if am == 0.0 or bm == 0.0 or cm == 0.0:
            raise ModelError(message)
        value = math.ldexp(am * bm * cm, ae + be + ce)
    except (OverflowError, ValueError):
        raise ModelError(message) from None
    if not math.isfinite(value) or value <= 0.0:
        raise ModelError(message)
    return value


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
    max_entry = 0.0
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
                    raise ModelError(message) from None
            if not math.isfinite(scaled):
                raise ModelError(message)
            stiffness[i][j] = scaled
            stiffness[j][i] = scaled
            magnitude = abs(scaled)
            if magnitude > max_entry:
                max_entry = magnitude
    if not math.isfinite(max_entry):
        raise ModelError(message)
    if max_entry < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"element {element_index} stiffness is subnormal or zero "
            f"(max entry {max_entry!r})")
    return stiffness


def _scaled_mass_factor(thickness, density, length_scale, element_index):
    try:
        tm, te = math.frexp(thickness)
        dm, de = math.frexp(density)
        lm, le = math.frexp(length_scale)
        if tm == 0.0 or dm == 0.0 or lm == 0.0:
            return 0.0
        factor = math.ldexp(tm * dm * lm * lm, te + de + 2 * le)
    except (OverflowError, ValueError):
        raise ModelError(
            f"element {element_index} mass is outside the finite f64 range"
        ) from None
    if not math.isfinite(factor):
        raise ModelError(
            f"element {element_index} mass is outside the finite f64 range")
    return factor


def _element_mass(mass_points, length_scale, thickness, density,
                  mass_formulation, element_index):
    integral = [[0.0] * 6 for _ in range(6)]
    for a in range(6):
        for b in range(a, 6):
            try:
                value = math.fsum(
                    weight * shape[a] * shape[b] * det_hat
                    for shape, det_hat, weight in mass_points)
            except (OverflowError, ValueError):
                raise ModelError(
                    f"element {element_index} mass integration overflowed"
                ) from None
            if not math.isfinite(value):
                raise ModelError(
                    f"element {element_index} has a non-finite mass integral")
            integral[a][b] = value
            integral[b][a] = value
    for a in range(6):
        if not integral[a][a] > 0.0:
            raise ModelError(
                f"element {element_index} has a non-positive diagonal "
                "mass integral")
    mass_factor = _scaled_mass_factor(
        thickness, density, length_scale, element_index)
    mass = [[0.0] * 12 for _ in range(12)]
    if mass_formulation == "consistent":
        for a in range(6):
            for b in range(a, 6):
                value = mass_factor * integral[a][b]
                if not math.isfinite(value):
                    raise ModelError(
                        f"element {element_index} mass is outside the finite "
                        "f64 range")
                for axis in (0, 1):
                    i = 2 * a + axis
                    j = 2 * b + axis
                    mass[i][j] = value
                    mass[j][i] = value
    else:
        # HRZ diagonal scaling (Hinton-Rock-Zienkiewicz): each diagonal entry
        # of the consistent mass matrix is scaled so the sum of the lumped
        # nodal masses per axis equals the exact element mass rho*t*A.
        # Corner row sums vanish for T6, so HRZ keeps every mass positive.
        try:
            sum_diag = math.fsum(integral[a][a] for a in range(6))
            area_hat = math.fsum(
                weight * det_hat for _shape, det_hat, weight in mass_points)
        except (OverflowError, ValueError):
            raise ModelError(
                f"element {element_index} lumped mass overflowed") from None
        if not (math.isfinite(sum_diag) and sum_diag > 0.0
                and math.isfinite(area_hat) and area_hat > 0.0):
            raise SolveFailed(
                f"element {element_index} lumped mass is degenerate")
        ratio = area_hat / sum_diag
        for a in range(6):
            value = mass_factor * (integral[a][a] * ratio)
            if not math.isfinite(value):
                raise ModelError(
                    f"element {element_index} lumped mass is outside the "
                    "finite f64 range")
            if not value > 0.0:
                raise SolveFailed(
                    f"element {element_index} lumped mass is subnormal or "
                    "zero")
            for axis in (0, 1):
                mass[2 * a + axis][2 * a + axis] = value
    max_mass = max(abs(value) for row in mass for value in row)
    if not math.isfinite(max_mass) or max_mass < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            f"element {element_index} mass is subnormal or zero "
            f"(max entry {max_mass!r})")
    return mass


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
                raise ModelError(
                    f"{label} factorisation produced a non-finite pivot")
            if i == j:
                if not value > 0.0:
                    raise ModelError(
                        f"{label} is not strictly positive definite "
                        f"(pivot {value!r} at DOF {i}); a mechanism or "
                        "unconstrained rigid-body mode is present, "
                        "check fixed_dofs")
                lower_i[j] = math.sqrt(value)
            else:
                lower_i[j] = value / lower_j[j]
                if not math.isfinite(lower_i[j]):
                    raise ModelError(
                        f"{label} factorisation produced a non-finite entry")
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
        inv = 1.0 / lower_i[i]
        for col in range(n):
            row[col] *= inv
        if not all(math.isfinite(value) for value in row):
            raise SolveFailed("Cholesky solve produced non-finite values")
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
        result[i] = value / lower_i[i]
    if not all(math.isfinite(value) for value in result):
        raise SolveFailed("Cholesky solve produced non-finite values")
    return result


def _solve_upper_transpose(lower, vector):
    n = len(vector)
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        value = vector[i]
        for k in range(i + 1, n):
            value -= lower[k][i] * result[k]
        result[i] = value / lower[i][i]
    if not all(math.isfinite(value) for value in result):
        raise SolveFailed("Cholesky back-substitution produced non-finite values")
    return result


def _matvec(matrix, vector):
    result = []
    for row in matrix:
        try:
            value = math.fsum(a * b for a, b in zip(row, vector))
        except (ValueError, OverflowError):
            raise SolveFailed("matrix-vector product overflowed f64") from None
        if not math.isfinite(value):
            raise SolveFailed("matrix-vector product is not finite")
        result.append(value)
    return result


def _dot(a, b):
    try:
        value = math.fsum(x * y for x, y in zip(a, b))
    except (ValueError, OverflowError):
        raise SolveFailed("dot product overflowed f64") from None
    if not math.isfinite(value):
        raise SolveFailed("dot product is not finite")
    return value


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
                raise SolveFailed("matrix-vector product overflowed f64") from None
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


def _rayleigh(K, M, x):
    Kx = _accurate_matvec(K, x)
    Mx = _accurate_matvec(M, x)
    density = _accurate_dot(x, Mx)
    if not math.isfinite(density) or not density > 0.0:
        raise SolveFailed("invalid modal mass")
    value = _accurate_dot(x, Kx) / density
    if not math.isfinite(value):
        raise SolveFailed("Rayleigh quotient is not finite")
    return value


def _mode_residual(K, M, phi, lam):
    """Relative residual directly normalised by the largest term `s`."""
    Kphi = _accurate_matvec(K, phi)
    Mphi = _accurate_matvec(M, phi)
    lam_Mphi = [lam * value for value in Mphi]
    if any(not math.isfinite(value) for value in lam_Mphi):
        return math.inf
    max_k = max((abs(value) for value in Kphi), default=0.0)
    max_m = max((abs(value) for value in lam_Mphi), default=0.0)
    if not (math.isfinite(max_k) and math.isfinite(max_m)):
        return math.inf
    s = max(max_k, max_m)
    if s == 0.0:
        return 0.0
    scaled_k = [value / s for value in Kphi]
    scaled_m = [value / s for value in lam_Mphi]
    denominator = math.hypot(*scaled_k) + math.hypot(*scaled_m)
    if not math.isfinite(denominator) or denominator == 0.0:
        return math.inf
    difference = [a - b for a, b in zip(scaled_k, scaled_m)]
    return math.hypot(*difference) / denominator


def _jacobi_eigen(matrix, tol, max_sweeps):
    n = len(matrix)
    A = [list(row) for row in matrix]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return [A[0][0]], V
    for _sweep in range(max_sweeps):
        min_diag = min(abs(A[i][i]) for i in range(n))
        threshold = tol * max(min_diag, 1e-300)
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
                denom = (
                    delta + math.copysign(disc, delta)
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


def _frequency_from_normalised(mu, k_scale, m_scale):
    if not (math.isfinite(mu) and mu > 0.0):
        raise SolveFailed("mode eigenvalue is non-positive or not finite")
    fm, fe = math.frexp(mu)
    fk, ke = math.frexp(k_scale)
    fs, se = math.frexp(m_scale)
    mantissa = (fm * fk) / fs
    exponent = fe + ke - se
    # Compute omega directly from mantissa and exponent so a subnormal
    # eigenvalue lambda = omega^2 never loses precision before sqrt().
    half_e, rem = divmod(exponent, 2)
    omega_m = math.sqrt(mantissa * (2.0 if rem else 1.0))
    try:
        omega = math.ldexp(omega_m, half_e)
    except OverflowError:
        raise SolveFailed(
            "mode frequency is outside the finite f64 range") from None
    frequency = omega / (2.0 * math.pi)
    if not (math.isfinite(omega) and omega > 0.0
            and math.isfinite(frequency) and frequency > 0.0):
        raise SolveFailed("mode frequency is not finite")
    try:
        lam = math.ldexp(mantissa, exponent)
    except OverflowError:
        raise SolveFailed(
            "mode generalized stiffness is outside the finite f64 range"
        ) from None
    if not math.isfinite(lam) or lam < 0.0:
        raise SolveFailed(
            "mode generalized stiffness is not finite")
    return lam, omega, frequency


def solve_modal_t6(
        mesh: MeshT6,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        thickness_m: float = 1.0,
        plane_strain: bool = False,
        fixed_dofs: Mapping[tuple[int, str], float] | Sequence[
            tuple[int, str]] = (),
        n_modes: int = 6,
        mass_formulation: str = "consistent",
        tol: float = 1e-12,
        max_sweeps: int = 60,
) -> T6ModalResult:
    """Solve the free-vibration eigenproblem of a linear elastic T6 mesh.

    Returns the first ``n_modes`` mass-normalised modes sorted by increasing
    frequency.  All parameters are validated eagerly; mechanisms, non-positive
    or degenerate elements, invalid material parameters and meshes above 240
    free DOFs raise ModelError.  ``mass_formulation='lumped'`` uses HRZ
    diagonal scaling of the consistent element mass, so every nodal mass is
    strictly positive and the total element mass is conserved.
    """
    if (not isinstance(mass_formulation, str)
            or mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped' "
            f"({type(mass_formulation).__name__})")
    n_modes = _integer_in_range(n_modes, "n_modes", 1, _MAX_COUNTER)
    max_sweeps = _integer_in_range(
        max_sweeps, "max_sweeps", 1, _MAX_COUNTER)
    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    if plane_strain is not True and plane_strain is not False:
        raise ModelError(
            f"plane_strain must be True or False "
            f"({type(plane_strain).__name__})")
    if plane_strain:
        if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 0.5 "
                "for plane strain")
    else:
        if not (1.0 + nu >= 1e-6 and 1.0 - nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 1 "
                "for plane stress")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")
    thickness = _number(thickness_m, "thickness_m")
    if not thickness > 0.0:
        raise ModelError("thickness_m must be greater than zero")
    tol = _number(tol, "tol")
    if not tol > 0.0:
        raise ModelError("tol must be greater than zero")
    if tol > 1.0:
        raise ModelError("tol must not exceed 1")

    points, cells = _validate_mesh_t6(mesh)
    n_nodes = len(points)
    n_elements = len(cells)

    geometries = []
    volume_terms = []
    for element_index, cell in enumerate(cells):
        length_scale, stiffness_gauss, mass_gauss = _element_geometry(
            points, cell, element_index)
        geometries.append(
            (cell, length_scale, stiffness_gauss, mass_gauss))
        for _shape, det_hat, weight in mass_gauss:
            volume_terms.append(_scaled_power_product(
                weight * det_hat, length_scale, 2,
                "total_mass_kg is outside the finite positive f64 range"))
    try:
        total_volume = math.fsum(volume_terms)
    except (OverflowError, ValueError):
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range") from None
    if not math.isfinite(total_volume) or not total_volume > 0.0:
        raise ModelError(
            "total_mass_kg is outside the finite positive f64 range")
    total_mass = _scaled_product_product(
        thickness, density, total_volume,
        "total_mass_kg is outside the finite positive f64 range")

    fixed = _fixed_dofs_from_sequence(fixed_dofs, n_nodes)
    free_map = [-1] * (2 * n_nodes)
    n_free = 0
    for node in range(n_nodes):
        for axis in (0, 1):
            if (node, axis) in fixed:
                continue
            free_map[2 * node + axis] = n_free
            n_free += 1
    if n_free > DENSE_DOF_LIMIT:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python T6 modal "
            f"solver limit of {DENSE_DOF_LIMIT} free DOFs")
    if n_free == 0:
        raise ModelError("modal analysis needs at least one free DOF")
    if n_modes > n_free:
        raise ModelError(
            f"n_modes exceeds the number of free DOFs ({n_free})")

    _check_rigid_body_constraints(points, cells, fixed)

    c11, c12, c33 = _elastic_matrix(nu, plane_strain)

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for element_index, (cell, length_scale, stiffness_gauss,
                        mass_gauss) in enumerate(geometries):
        stiffness = _element_stiffness(
            stiffness_gauss, thickness, young, c11, c12, c33, element_index)
        mass = _element_mass(
            mass_gauss, length_scale, thickness, density, mass_formulation,
            element_index)
        local_free = []
        for node in cell:
            base = 2 * node
            local_free.extend((free_map[base], free_map[base + 1]))
        for i in range(12):
            gi = local_free[i]
            if gi < 0:
                continue
            Krow = K[gi]
            Mrow = M[gi]
            Kei = stiffness[i]
            Mei = mass[i]
            for j in range(12):
                gj = local_free[j]
                if gj < 0:
                    continue
                Krow[gj] += Kei[j]
                Mrow[gj] += Mei[j]
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise ModelError(
                    f"assembled {label} has non-finite entries")

    k_scale = max(abs(K[i][i]) for i in range(n_free))
    if not math.isfinite(k_scale) or k_scale <= 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if k_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "stiffness matrix K_ff is subnormal or zero; check material "
            "and geometry")
    K_n = [[value / k_scale for value in row] for row in K]
    for i in range(n_free):
        for j in range(n_free):
            if K[i][j] != 0.0 and abs(K_n[i][j]) < sys.float_info.min:
                raise SolveFailed(
                    "normalised stiffness matrix entry underflowed to "
                    "subnormal precision")
    L_stiff = _cholesky(K_n, "stiffness matrix K_ff")
    if min(L_stiff[i][i] * L_stiff[i][i] for i in range(n_free)) <= 1e-12:
        raise ModelError(
            "stiffness matrix K_ff is numerically semi-definite; a mechanism "
            "or unconstrained rigid-body mode is present, check fixed_dofs")

    m_scale = max(abs(M[i][i]) for i in range(n_free))
    if not math.isfinite(m_scale) or m_scale <= 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; check density and geometry")
    if m_scale < _SUBNORMAL_FLOOR:
        raise SolveFailed(
            "mass matrix M_ff is subnormal or zero; check density and "
            "geometry")
    M_n = [[value / m_scale for value in row] for row in M]
    for i in range(n_free):
        for j in range(n_free):
            if M[i][j] != 0.0 and abs(M_n[i][j]) < sys.float_info.min:
                raise SolveFailed(
                    "normalised mass matrix entry underflowed to "
                    "subnormal precision")
    L_mass = _cholesky(M_n, "mass matrix M_ff")

    C = _solve_lower_columns(L_mass, K_n)
    CT = [[C[j][i] for j in range(n_free)] for i in range(n_free)]
    Y = _solve_lower_columns(L_mass, CT)
    A = [[0.5 * (Y[i][j] + Y[j][i]) for j in range(n_free)]
         for i in range(n_free)]
    jacobi_tol = min(tol, 1e-12)
    if jacobi_tol < 1e-15:
        jacobi_tol = 1e-15
    raw_eigenvalues, V = _jacobi_eigen(A, jacobi_tol, max_sweeps)
    order = sorted(
        range(n_free), key=lambda idx: (raw_eigenvalues[idx], idx))
    eigenvalues = [raw_eigenvalues[idx] for idx in order]
    max_eig = max(eigenvalues)
    smallest = eigenvalues[0]
    if not math.isfinite(max_eig) or not math.isfinite(smallest):
        raise SolveFailed("the eigensolver produced a non-finite eigenvalue")
    if smallest <= 0.0:
        raise ModelError(
            "stiffness matrix has a non-positive eigenvalue; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    if max_eig > 0.0 and smallest <= 1e-12 * max_eig:
        raise ModelError(
            "stiffness matrix is numerically semi-definite (near-zero "
            f"eigenvalue {smallest!r}); a mechanism or unconstrained "
            "rigid-body mode is present, check fixed_dofs")

    chosen = order[:n_modes]
    vectors = []
    mus = []
    residuals = []
    for position, idx in enumerate(chosen, 1):
        eigen = raw_eigenvalues[idx]
        if not math.isfinite(eigen) or eigen <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive "
                "eigenvalue; check for a mechanism")
        y = [V[i][idx] for i in range(n_free)]
        x = _solve_upper_transpose(L_mass, y)
        Mx = _accurate_matvec(M_n, x)
        mass_norm = _accurate_dot(x, Mx)
        if not math.isfinite(mass_norm) or not mass_norm > 0.0:
            raise SolveFailed(f"invalid modal mass for mode {position}")
        scale = 1.0 / math.sqrt(mass_norm)
        x = [value * scale for value in x]
        y = [value * scale for value in y]
        eigen = _rayleigh(K_n, M_n, x)
        residual = _mode_residual(K_n, M_n, x, eigen)
        for _ in range(3):
            if math.isfinite(residual) and residual <= 1e-12:
                break
            Kx = _accurate_matvec(K_n, x)
            Mx = _accurate_matvec(M_n, x)
            residual_vector = [
                a - eigen * b for a, b in zip(Kx, Mx)]
            if any(not math.isfinite(value) for value in residual_vector):
                break
            z = _solve_lower_vector(L_mass, residual_vector)
            correction = [0.0] * n_free
            scale_eig = max(abs(eigen), 1e-300)
            for k in range(n_free):
                if k == idx:
                    continue
                difference = raw_eigenvalues[k] - eigen
                if abs(difference) <= 1e-12 * scale_eig:
                    continue
                column = [V[i][k] for i in range(n_free)]
                coefficient = -_accurate_dot(column, z) / difference
                if coefficient != 0.0:
                    for i in range(n_free):
                        correction[i] += coefficient * column[i]
            for i in range(n_free):
                y[i] += correction[i]
            x = _solve_upper_transpose(L_mass, y)
            Mx = _accurate_matvec(M_n, x)
            mass_norm = _accurate_dot(x, Mx)
            if not math.isfinite(mass_norm) or not mass_norm > 0.0:
                raise SolveFailed(f"invalid modal mass for mode {position}")
            scale = 1.0 / math.sqrt(mass_norm)
            x = [value * scale for value in x]
            y = [value * scale for value in y]
            eigen = _rayleigh(K_n, M_n, x)
            residual = _mode_residual(K_n, M_n, x, eigen)
        if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"mode {position} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        vectors.append(x)
        mus.append(eigen)
        residuals.append(residual)

    # Final M-orthonormalisation and strict verification on the retained modes.
    for i in range(n_modes):
        x = vectors[i]
        for _pass in range(2):
            for j in range(i):
                Mxj = _accurate_matvec(M_n, vectors[j])
                coefficient = _accurate_dot(x, Mxj)
                if coefficient != 0.0:
                    x = [a - coefficient * b
                         for a, b in zip(x, vectors[j])]
        Mx = _accurate_matvec(M_n, x)
        mass_norm = _accurate_dot(x, Mx)
        if not math.isfinite(mass_norm) or not mass_norm > 0.0:
            raise SolveFailed(f"invalid modal mass for mode {i + 1}")
        scale = 1.0 / math.sqrt(mass_norm)
        x = [value * scale for value in x]
        eigen = _rayleigh(K_n, M_n, x)
        if not math.isfinite(eigen) or eigen <= 0.0:
            raise ModelError(
                "generalised eigenproblem produced a non-positive eigenvalue; "
                "check for a mechanism")
        residual = _mode_residual(K_n, M_n, x, eigen)
        if not math.isfinite(residual) or residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"mode {i + 1} relative residual exceeds "
                f"{_RESIDUAL_LIMIT}")
        biggest = 0
        best = abs(x[0])
        for index in range(1, n_free):
            value = abs(x[index])
            if value > best:
                best = value
                biggest = index
        if x[biggest] < 0.0:
            x = [-value for value in x]
        vectors[i] = x
        mus[i] = eigen
        residuals[i] = residual

    max_orthogonality_error = 0.0
    for i in range(n_modes):
        Mxi = _matvec(M_n, vectors[i])
        for j in range(i, n_modes):
            value = _dot(vectors[j], Mxi)
            target = 1.0 if i == j else 0.0
            error = abs(value - target)
            if not math.isfinite(error):
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} orthogonality check failed")
            if error > max_orthogonality_error:
                max_orthogonality_error = error
            if error > _ORTHOGONALITY_LIMIT:
                raise SolveFailed(
                    f"modes {i + 1} and {j + 1} are not M-orthonormal "
                    f"(inner product {value!r})")

    order_modes = sorted(
        range(n_modes), key=lambda k: (mus[k], k))
    vectors = [vectors[k] for k in order_modes]
    mus = [mus[k] for k in order_modes]
    residuals = [residuals[k] for k in order_modes]

    sqrt_m_scale = math.sqrt(m_scale)
    if not math.isfinite(sqrt_m_scale) or sqrt_m_scale <= 0.0:
        raise SolveFailed("mass scale is not finite")
    modes = []
    for mode_number, (mu_value, x, residual) in enumerate(
            zip(mus, vectors, residuals), 1):
        lam, omega, frequency = _frequency_from_normalised(
            mu_value, k_scale, m_scale)
        try:
            period = 1.0 / frequency
        except (OverflowError, ZeroDivisionError):
            raise SolveFailed(
                "mode period is outside the finite f64 range") from None
        if not math.isfinite(period) or not period > 0.0:
            raise SolveFailed("mode period is not finite")
        phi = [value / sqrt_m_scale for value in x]
        if any(not math.isfinite(value) for value in phi):
            raise SolveFailed("non-finite modal displacement")
        full = []
        for node in range(n_nodes):
            base = 2 * node
            ix = free_map[base]
            iy = free_map[base + 1]
            ux = phi[ix] if ix >= 0 else 0.0
            uy = phi[iy] if iy >= 0 else 0.0
            full.append((ux, uy))
        modes.append(T6ModeShape(
            mode_index=mode_number,
            frequency_Hz=frequency,
            angular_frequency_rad_s=omega,
            period_s=period,
            generalized_mass_kg=1.0,
            generalized_stiffness_N_m=lam,
            relative_residual=residual,
            displacements=tuple(full),
        ))

    max_relative_residual = max(
        (mode.relative_residual for mode in modes), default=0.0)
    if not math.isfinite(max_relative_residual) or (
            max_relative_residual > _RESIDUAL_LIMIT):
        raise SolveFailed(
            f"max relative residual exceeds {_RESIDUAL_LIMIT}")
    result = T6ModalResult(
        modes=tuple(modes),
        total_mass_kg=total_mass,
        mass_formulation=mass_formulation,
        plane_strain=plane_strain,
        thickness_m=thickness,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        n_requested_modes=n_modes,
        max_relative_residual=max_relative_residual,
        max_orthogonality_error=max_orthogonality_error,
    )
    _validate_result(result)
    return result
