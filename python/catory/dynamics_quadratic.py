"""Transient dynamics of quadratic T6, Q8 and T10 continuum elements.

The module is a pure-standard-library dense implicit Newmark-beta solver for
small and moderate meshes of quadratic triangles (T6), serendipity
quadrilaterals (Q8) and tetrahedra (T10).  It reuses the certified element
geometry, stiffness and mass builders of :mod:`catory.modal_t6`,
:mod:`catory.modal_q8` and :mod:`catory.modal_t10`, together with the exact
curved-Jacobian certificates of :mod:`catory.buckling_t6`,
:mod:`catory.q8` (used by ``modal_q8``) and :mod:`catory.buckling_t10`:

* T6 certifies that the quadratic Jacobian determinant is positive everywhere
  on the reference triangle through its exact polynomial minimum;
* Q8 certifies positivity everywhere on the reference square through the 4x4
  bicubic Bernstein-Bezier representation and adaptive de Casteljau
  subdivision;
* T10 certifies positivity everywhere on the reference tetrahedron through
  the 20x20 cubic tetrahedral Bernstein-Bezier representation and 1-to-8
  subdivision.

The free equations of motion

    M_ff a + C_ff v + K_ff u = f(t),       C_ff = alpha M_ff + beta K_ff

are integrated with the average-acceleration Newmark scheme (``beta = 1/4``,
``gamma = 1/2``).  The increments ``du = u_{n+1} - u_n`` are solved directly
so that no O(1) displacement cancellation occurs at tiny time steps, which
keeps undamped energy conservation below ``1e-11`` over 2000 steps.  The
initial acceleration is obtained from the exact dynamic equilibrium at
``t = 0`` and the effective stiffness

    K_eff = (4 / dt^2) M_ff + (2 / dt) C_ff + K_ff

is factorised once by normalized Cholesky and reused at every step.

Scaling and hardening
---------------------
Every normalized matrix (``K_n``, ``M_n`` and ``K_eff_n``) is checked at every
``(i, j)`` entry for non-zero subnormal underflow before Cholesky.  All right
hand sides, energies and dynamic residuals use ``frexp``/``ldexp`` scaled
vectors that reject mixed-scale underflow in both ``_sv_from_vector`` and
``_sv_add``.  Supports are homogeneous and non-zero values are refused before
any float conversion.  The dense solver is limited to 120 free DOFs and 2000
time steps.  VTU/PVD export is atomic and hardened against symbolic links,
non-regular targets, XML control characters, the shared heavy lock, and old
frame directories are removed only when referenced by the previous PVD XML.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET

from .errors import ModelError, OutputError, SolveFailed
from .dynamics_q4_h8 import (
    _axis_index,
    _check_output_target,
    _cholesky,
    _dof_from_entry,
    _dynamic_relative_residual,
    _energy_scaled,
    _field_mapping,
    _finite_json_number,
    _fixed_dofs_from,
    _force_vector,
    _fsum,
    _full_vectors,
    _json_counter,
    _linear_combination,
    _load_schedule,
    _matvec,
    _normalized_matrix,
    _number,
    _collect_owned_old_pvd_dirs,
    _prepare_output_path,
    _require_zero,
    _solve_cholesky,
    _solve_lower,
    _solve_scaled,
    _solve_upper_transpose,
    _sv_add,
    _sv_div_float,
    _sv_from_vector,
    _sv_inf_norm_aligned,
    _sv_matvec,
    _sv_mul_float,
    _sv_normalize,
    _sv_to_physical,
    _symmetrise,
    _validate_common_options,
    _validate_json_payload,
    _validate_steps,
    _valid_xml_text,
    _write_vtu_atomic,
)
from .buckling_t6 import _check_t6_jacobian_everywhere
from .buckling_t10 import _certify_t10_jacobian_positive
from .modal_t6 import (
    _GAUSS_POINTS as _T6_GAUSS_POINTS,
    _MASS_POINTS as _T6_MASS_POINTS,
    _check_rigid_body_constraints as _check_t6_rigid_body,
    _elastic_matrix as _t6_elastic_matrix,
    _element_mass as _t6_element_mass,
    _element_stiffness as _t6_element_stiffness,
    _reference_gradients_scaled as _t6_reference_gradients_scaled,
    _scaled_power_product,
    _scaled_product_product,
    _shape_derivatives as _t6_shape_derivatives,
)
from .modal_q8 import (
    _check_rigid_body_constraints as _check_q8_rigid_body,
    _elastic_matrix as _q8_elastic_matrix,
    _element_area_hat as _q8_element_area_hat,
    _element_geometry as _q8_element_geometry,
    _element_mass as _q8_element_mass,
    _element_stiffness as _q8_element_stiffness,
)
from .modal_t10 import (
    _JACOBIAN_POINTS as _T10_JACOBIAN_POINTS,
    _MASS_GAUSS as _T10_MASS_GAUSS,
    _STIFFNESS_GAUSS as _T10_STIFFNESS_GAUSS,
    _check_rigid_body_constraints as _check_t10_rigid_body,
    _elastic_constants as _t10_elastic_constants,
    _element_mass as _t10_element_mass,
    _element_stiffness as _t10_element_stiffness,
    _scaled_shape_data as _t10_scaled_shape_data,
)
from .q8 import MeshQ8, _validate_mesh_q8
from .t6 import MeshT6, _validate_mesh_t6
from .t10 import MeshT10, _validate_t10_mesh

MAX_FREE_DOFS = 120
MAX_STEPS = 2000
VTK_QUADRATIC_TRIANGLE = 22
VTK_QUADRATIC_QUAD = 23
VTK_QUADRATIC_TETRA = 24

_RESIDUAL_LIMIT = 1e-8
_PIVOT_LIMIT = 1e-14
_JSON_COUNTER_LIMIT = 10**9
_MIN_NORMAL = sys.float_info.min
_SUBNORMAL_STIFFNESS_FLOOR = sys.float_info.min * 1e6
_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")


# ---------------------------------------------------------------------------
# Certified element geometry
# ---------------------------------------------------------------------------

def _t6_element_geometry(points, cell, element_index):
    """Certified T6 geometry: exact quadratic minimum plus Gauss rules."""
    length_scale = _check_t6_jacobian_everywhere(
        points, cell, element_index)
    stiffness_gauss = []
    for xi, eta in _T6_GAUSS_POINTS:
        dndx, dndy, det_hat, _scale = _t6_reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        stiffness_gauss.append((dndx, dndy, det_hat))
    mass_points = []
    for xi, eta, weight in _T6_MASS_POINTS:
        shape, _dxi, _deta = _t6_shape_derivatives(xi, eta)
        _dx, _dy, det_hat, _scale = _t6_reference_gradients_scaled(
            points, cell, xi, eta, element_index)
        mass_points.append((shape, det_hat, weight))
    return length_scale, tuple(stiffness_gauss), tuple(mass_points)


def _t10_element_geometry(points, cell, element_index):
    """Certified T10 geometry: Bernstein positivity plus mass/stiffness rules."""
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
    for barycentric in _T10_JACOBIAN_POINTS:
        _t10_scaled_shape_data(xs, ys, zs, barycentric, element_index)
    stiffness_gauss = []
    for barycentric, weight in _T10_STIFFNESS_GAUSS:
        _shape, dndx, dndy, dndz, det_hat = _t10_scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        stiffness_gauss.append((weight, dndx, dndy, dndz, det_hat))
    mass_gauss = []
    for barycentric, weight in _T10_MASS_GAUSS:
        shape, _dx, _dy, _dz, det_hat = _t10_scaled_shape_data(
            xs, ys, zs, barycentric, element_index)
        mass_gauss.append((shape, weight, det_hat))
    try:
        volume_hat = math.fsum(
            weight * det_hat for _shape, weight, det_hat in mass_gauss)
    except (OverflowError, ValueError):
        raise ModelError(
            f"element {element_index} volume integration overflowed"
        ) from None
    if not math.isfinite(volume_hat) or volume_hat <= 0.0:
        raise ModelError(
            f"element {element_index} has a non-positive or non-finite volume")
    return (
        length_scale, volume_hat, tuple(stiffness_gauss), tuple(mass_gauss))


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class T6DynamicsStep:
    """Immutable state at one time step of a T6 transient analysis."""

    step_index: int
    time_s: float
    displacements: tuple
    velocities: tuple
    accelerations: tuple
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _step_to_dict(self, 2, "T6DynamicsStep")


@dataclass(frozen=True)
class T6DynamicsResult:
    """Result of a 2D T6 transient dynamic analysis."""

    dimension: int
    element_type: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    dt_s: float
    n_steps: int
    rayleigh_alpha_s_inv: float
    rayleigh_beta_s: float
    total_mass_kg: float
    max_relative_residual: float
    steps: tuple

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _result_to_dict(self, "T6")

    def write_vtu(self, mesh, path, step_index=-1):
        """Write one time step as VTK XML using type 22 (quadratic triangle)."""
        return _write_result_vtu(self, mesh, path, "T6", step_index)

    def write_pvd(self, mesh, path):
        """Write a ParaView PVD collection and one VTU frame per step."""
        return _write_result_pvd(self, mesh, path, "T6")


@dataclass(frozen=True)
class Q8DynamicsStep:
    """Immutable state at one time step of a Q8 transient analysis."""

    step_index: int
    time_s: float
    displacements: tuple
    velocities: tuple
    accelerations: tuple
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _step_to_dict(self, 2, "Q8DynamicsStep")


@dataclass(frozen=True)
class Q8DynamicsResult:
    """Result of a 2D Q8 transient dynamic analysis."""

    dimension: int
    element_type: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    dt_s: float
    n_steps: int
    rayleigh_alpha_s_inv: float
    rayleigh_beta_s: float
    total_mass_kg: float
    max_relative_residual: float
    steps: tuple

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _result_to_dict(self, "Q8")

    def write_vtu(self, mesh, path, step_index=-1):
        """Write one time step as VTK XML using type 23 (quadratic quad)."""
        return _write_result_vtu(self, mesh, path, "Q8", step_index)

    def write_pvd(self, mesh, path):
        """Write a ParaView PVD collection and one VTU frame per step."""
        return _write_result_pvd(self, mesh, path, "Q8")


@dataclass(frozen=True)
class T10DynamicsStep:
    """Immutable state at one time step of a T10 transient analysis."""

    step_index: int
    time_s: float
    displacements: tuple
    velocities: tuple
    accelerations: tuple
    kinetic_energy_J: float
    strain_energy_J: float
    total_energy_J: float
    relative_residual: float

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _step_to_dict(self, 3, "T10DynamicsStep")


@dataclass(frozen=True)
class T10DynamicsResult:
    """Result of a 3D T10 transient dynamic analysis."""

    dimension: int
    element_type: str
    n_nodes: int
    n_elements: int
    n_free_dofs: int
    mass_formulation: str
    dt_s: float
    n_steps: int
    rayleigh_alpha_s_inv: float
    rayleigh_beta_s: float
    total_mass_kg: float
    max_relative_residual: float
    steps: tuple

    def to_dict(self):
        """Strictly JSON-serialisable dictionary (no NaN or infinity)."""
        return _result_to_dict(self, "T10")

    def write_vtu(self, mesh, path, step_index=-1):
        """Write one time step as VTK XML using type 24 (quadratic tetra)."""
        return _write_result_vtu(self, mesh, path, "T10", step_index)

    def write_pvd(self, mesh, path):
        """Write a ParaView PVD collection and one VTU frame per step."""
        return _write_result_pvd(self, mesh, path, "T10")


_STEP_CLASSES = {
    "T6": T6DynamicsStep,
    "Q8": Q8DynamicsStep,
    "T10": T10DynamicsStep,
}
_RESULT_CLASSES = {
    "T6": T6DynamicsResult,
    "Q8": Q8DynamicsResult,
    "T10": T10DynamicsResult,
}
_DIMENSIONS = {"T6": 2, "Q8": 2, "T10": 3}
_WIDTHS = {"T6": 2, "Q8": 2, "T10": 3}
_LOCAL_SIZES = {"T6": 12, "Q8": 16, "T10": 30}
_CELL_NODES = {"T6": 6, "Q8": 8, "T10": 10}
_VTK_TYPES = {
    "T6": VTK_QUADRATIC_TRIANGLE,
    "Q8": VTK_QUADRATIC_QUAD,
    "T10": VTK_QUADRATIC_TETRA,
}


# ---------------------------------------------------------------------------
# Result validation and JSON serialisation
# ---------------------------------------------------------------------------

def _step_to_dict(step, width, label):
    _json_counter(step.step_index, "step_index")
    time_s = _finite_json_number(step.time_s, "time_s")
    if time_s < 0.0:
        raise ModelError("time_s must be non-negative")
    for name in (
            "kinetic_energy_J", "strain_energy_J", "total_energy_J",
            "relative_residual"):
        value = _finite_json_number(getattr(step, name), name)
        if value < 0.0:
            raise ModelError(f"{name} must be non-negative")
    payload_vectors = {}
    row_count = None
    for name in ("displacements", "velocities", "accelerations"):
        try:
            rows = tuple(getattr(step, name))
        except TypeError:
            raise ModelError(f"invalid {name} storage") from None
        if not rows:
            raise ModelError(f"{name} must contain at least one node")
        clean = []
        for row in rows:
            if not isinstance(row, (tuple, list)):
                raise ModelError(f"{name} rows must be component tuples")
            if len(row) != width:
                raise ModelError(
                    f"{name} rows must have {width} components")
            clean.append(tuple(
                _finite_json_number(value, name) for value in row))
        if row_count is None:
            row_count = len(clean)
        elif len(clean) != row_count:
            raise ModelError(
                "displacement, velocity and acceleration counts must match")
        payload_vectors[name] = [list(row) for row in clean]
    payload = {
        "step_index": step.step_index,
        "time_s": step.time_s,
        "displacements": payload_vectors["displacements"],
        "velocities": payload_vectors["velocities"],
        "accelerations": payload_vectors["accelerations"],
        "kinetic_energy_J": step.kinetic_energy_J,
        "strain_energy_J": step.strain_energy_J,
        "total_energy_J": step.total_energy_J,
        "relative_residual": step.relative_residual,
    }
    _validate_json_payload(payload, label)
    return payload


def _validate_result_header(result, element_type):
    if not isinstance(result, _RESULT_CLASSES[element_type]):
        raise ModelError(f"invalid {element_type} transient result object")
    dimension = _DIMENSIONS[element_type]
    if (isinstance(result.dimension, bool)
            or not isinstance(result.dimension, int)
            or result.dimension != dimension):
        raise ModelError(
            f"dimension must be {dimension} for {element_type}")
    if not isinstance(result.element_type, str) or (
            result.element_type != element_type):
        raise ModelError(
            f"element_type must match the result dimension ({element_type})")
    for name in ("n_nodes", "n_elements", "n_free_dofs"):
        _json_counter(getattr(result, name), name)
    _json_counter(result.n_steps, "n_steps", minimum=1)
    if result.n_steps > MAX_STEPS:
        raise ModelError(f"n_steps must not exceed {MAX_STEPS}")
    if result.n_free_dofs > MAX_FREE_DOFS:
        raise ModelError(
            f"n_free_dofs must not exceed {MAX_FREE_DOFS}")
    if not isinstance(result.mass_formulation, str) or (
            result.mass_formulation not in ("consistent", "lumped")):
        raise ModelError(
            "mass_formulation must be 'consistent' or 'lumped'")
    dt = _finite_json_number(result.dt_s, "dt_s")
    if not dt > 0.0:
        raise ModelError("dt_s must be greater than zero")
    alpha = _finite_json_number(
        result.rayleigh_alpha_s_inv, "rayleigh_alpha_s_inv")
    beta = _finite_json_number(
        result.rayleigh_beta_s, "rayleigh_beta_s")
    if alpha < 0.0 or beta < 0.0:
        raise ModelError(
            "Rayleigh damping coefficients must be non-negative")
    total_mass = _finite_json_number(result.total_mass_kg, "total_mass_kg")
    if not total_mass > 0.0:
        raise ModelError("total_mass_kg must be greater than zero")
    max_residual = _finite_json_number(
        result.max_relative_residual, "max_relative_residual")
    if max_residual < 0.0:
        raise ModelError("max_relative_residual must be non-negative")


def _validate_result(result, element_type):
    _validate_result_header(result, element_type)
    try:
        steps = tuple(result.steps)
    except TypeError:
        raise ModelError("invalid steps storage") from None
    if len(steps) != result.n_steps + 1:
        raise ModelError("steps must contain n_steps + 1 entries")
    width = _WIDTHS[element_type]
    step_class = _STEP_CLASSES[element_type]
    for step in steps:
        if not isinstance(step, step_class):
            raise ModelError(
                f"steps must contain {step_class.__name__} values")
        payload = step.to_dict()
        if len(payload["displacements"]) != result.n_nodes:
            raise ModelError(
                "step displacement count does not match n_nodes")
        for name in ("displacements", "velocities", "accelerations"):
            for row in payload[name]:
                if len(row) != width:
                    raise ModelError(
                        f"step {name} width does not match dimension")


def _result_to_dict(result, element_type):
    _validate_result(result, element_type)
    payload = {
        "dimension": result.dimension,
        "element_type": result.element_type,
        "n_nodes": result.n_nodes,
        "n_elements": result.n_elements,
        "n_free_dofs": result.n_free_dofs,
        "mass_formulation": result.mass_formulation,
        "dt_s": result.dt_s,
        "n_steps": result.n_steps,
        "rayleigh_alpha_s_inv": result.rayleigh_alpha_s_inv,
        "rayleigh_beta_s": result.rayleigh_beta_s,
        "total_mass_kg": result.total_mass_kg,
        "max_relative_residual": result.max_relative_residual,
        "steps": [step.to_dict() for step in result.steps],
    }
    _validate_json_payload(payload, f"{element_type}TransientResult")
    return payload


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _export_mesh(mesh, element_type):
    if element_type == "T6":
        if not isinstance(mesh, MeshT6):
            raise ModelError("mesh must be a catory.MeshT6")
        return _validate_mesh_t6(mesh)
    if element_type == "Q8":
        if not isinstance(mesh, MeshQ8):
            raise ModelError("mesh must be a catory.MeshQ8")
        return _validate_mesh_q8(mesh)
    if not isinstance(mesh, MeshT10):
        raise ModelError("mesh must be a catory.MeshT10")
    return _validate_t10_mesh(mesh)


def _build_vtu_root(points, cells, step, element_type):
    is_2d = _DIMENSIONS[element_type] == 2
    root = ET.Element(
        "VTKFile", type="UnstructuredGrid", version="0.1",
        byte_order="LittleEndian")
    grid = ET.SubElement(root, "UnstructuredGrid")
    fields = ET.SubElement(grid, "FieldData")
    for name, value in (
            ("step", float(step.step_index)),
            ("time_s", float(step.time_s)),
            ("kinetic_energy_J", float(step.kinetic_energy_J)),
            ("strain_energy_J", float(step.strain_energy_J)),
            ("total_energy_J", float(step.total_energy_J))):
        array = ET.SubElement(
            fields, "DataArray", type="Float64", Name=name,
            NumberOfTuples="1", format="ascii")
        array.text = repr(value)
    piece = ET.SubElement(
        grid, "Piece", NumberOfPoints=str(len(points)),
        NumberOfCells=str(len(cells)))
    point_parent = ET.SubElement(piece, "PointData")
    for name, attr in (
            ("displacement_m", "displacements"),
            ("velocity_m_s", "velocities"),
            ("acceleration_m_s2", "accelerations")):
        rows = getattr(step, attr)
        array = ET.SubElement(
            point_parent, "DataArray",
            {"type": "Float64", "Name": name,
             "NumberOfComponents": "3", "ComponentName0": "X",
             "ComponentName1": "Y", "ComponentName2": "Z",
             "format": "ascii"})
        if is_2d:
            array.text = "\n" + "\n".join(
                f"{row[0]!r} {row[1]!r} 0.0" for row in rows) + "\n"
        else:
            array.text = "\n" + "\n".join(
                " ".join(map(repr, row)) for row in rows) + "\n"
    ET.SubElement(piece, "CellData")
    points_array = ET.SubElement(
        ET.SubElement(piece, "Points"), "DataArray",
        {"type": "Float64", "Name": "points",
         "NumberOfComponents": "3", "format": "ascii"})
    if is_2d:
        points_array.text = "\n" + "\n".join(
            f"{x!r} {y!r} 0.0" for x, y in points) + "\n"
    else:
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
    width = _CELL_NODES[element_type]
    offsets.text = "\n" + "\n".join(
        str(width * (i + 1)) for i in range(len(cells))) + "\n"
    kinds = ET.SubElement(
        cell_arrays, "DataArray",
        {"type": "UInt8", "Name": "types", "format": "ascii"})
    vtk_type = _VTK_TYPES[element_type]
    kinds.text = "\n" + "\n".join(str(vtk_type) for _ in cells) + "\n"
    return root


def _write_result_vtu(result, mesh, path, element_type, step_index):
    _validate_result(result, element_type)
    points, cells = _export_mesh(mesh, element_type)
    if len(points) != result.n_nodes or len(cells) != result.n_elements:
        raise ModelError(
            f"mesh size does not match the {element_type} result")
    if isinstance(step_index, bool):
        raise ModelError(
            f"step_index must be an integer ({type(step_index).__name__})")
    try:
        index = operator.index(step_index)
    except TypeError:
        raise ModelError(
            f"step_index must be an integer "
            f"({type(step_index).__name__})") from None
    if not -len(result.steps) <= index < len(result.steps):
        raise ModelError(
            f"step_index is out of range -{len(result.steps)}.."
            f"{len(result.steps) - 1}")
    step = result.steps[index]
    step.to_dict()
    target, parent_dir = _prepare_output_path(path, "VTU")
    root = _build_vtu_root(points, cells, step, element_type)
    _write_vtu_atomic(target, parent_dir, root)


def _write_result_pvd(result, mesh, path, element_type):
    _validate_result_header(result, element_type)
    points, cells = _export_mesh(mesh, element_type)
    if len(points) != result.n_nodes or len(cells) != result.n_elements:
        raise ModelError(
            f"mesh size does not match the {element_type} result")
    target, parent = _prepare_output_path(path, "PVD", pvd=True)
    try:
        steps = tuple(result.steps)
    except TypeError:
        raise OutputError("invalid transient history") from None
    if not steps or len(steps) != result.n_steps + 1:
        raise OutputError("invalid transient history")
    width = _WIDTHS[element_type]
    step_class = _STEP_CLASSES[element_type]
    prepared_steps = []
    previous_time = None
    for expected, step in enumerate(steps):
        if not isinstance(step, step_class):
            raise OutputError(
                f"invalid transient step at index {expected}")
        if type(step.step_index) is not int or step.step_index != expected:
            raise OutputError(
                f"invalid transient step at index {expected}")
        time_val = step.time_s
        if (isinstance(time_val, bool)
                or not isinstance(time_val, (int, float))):
            raise OutputError(
                f"invalid transient time at step {step.step_index}")
        try:
            time_f = float(time_val)
        except (OverflowError, ValueError):
            raise OutputError(
                f"invalid transient time at step {step.step_index}") from None
        if not math.isfinite(time_f) or time_f < 0.0:
            raise OutputError(
                f"invalid transient time at step {step.step_index}")
        if previous_time is not None and not time_f > previous_time:
            raise OutputError(
                f"non-increasing transient chronology at step "
                f"{step.step_index}")
        previous_time = time_f
        payload = step.to_dict()
        if len(payload["displacements"]) != result.n_nodes:
            raise OutputError(
                "step displacement count does not match n_nodes")
        for name in ("displacements", "velocities", "accelerations"):
            for row in payload[name]:
                if len(row) != width:
                    raise OutputError(
                        f"step {name} width does not match dimension")
        prepared_steps.append((step, time_f))

    series = ET.Element(
        "VTKFile", type="Collection", version="0.1",
        byte_order="LittleEndian")
    collection = ET.SubElement(series, "Collection")
    gen_dir_name = f"{target.stem}_vtu_{uuid.uuid4().hex[:12]}"
    frame_dir = parent / gen_dir_name
    _check_output_target(frame_dir, "PVD", allow_directory=True)
    frame_specs = []
    for step, time_f in prepared_steps:
        frame_name = f"step_{step.step_index:06d}.vtu"
        frame_specs.append((frame_name, step))
        ET.SubElement(
            collection, "DataSet", timestep=repr(time_f), group="",
            part="0", file=f"{gen_dir_name}/{frame_name}")

    pvd_temp = None
    dir_created = False
    try:
        frame_dir.mkdir(exist_ok=False)
        dir_created = True
        for frame_name, step in frame_specs:
            root = _build_vtu_root(points, cells, step, element_type)
            ET.ElementTree(root).write(
                frame_dir / frame_name, encoding="utf-8",
                xml_declaration=True)
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=parent, prefix=f".{target.name}.",
                suffix=".tmp", delete=False) as handle:
            pvd_temp = Path(handle.name)
            ET.ElementTree(series).write(
                handle, encoding="utf-8", xml_declaration=True)
            handle.flush()
        _check_output_target(target, "PVD")
        _check_output_target(frame_dir, "PVD", allow_directory=True)
        old_dirs = _collect_owned_old_pvd_dirs(
            target, parent, gen_dir_name)
        os.replace(pvd_temp, target)
        pvd_temp = None
        for old_dir in old_dirs:
            shutil.rmtree(old_dir, ignore_errors=True)
    except BaseException:
        if pvd_temp is not None:
            try:
                pvd_temp.unlink()
            except OSError:
                pass
        if dir_created:
            shutil.rmtree(frame_dir, ignore_errors=True)
        raise
    return target


# ---------------------------------------------------------------------------
# Assembly and solver
# ---------------------------------------------------------------------------

def _solve_transient(
        element_type, mesh, young_Pa, poisson, density_kg_m3,
        plane_stress, thickness_m, fixed_dofs, dt_s, n_steps,
        mass_formulation, rayleigh_alpha, rayleigh_beta,
        initial_displacements, initial_velocities, nodal_forces,
        force_history):
    dt, steps_count, alpha, beta_damp, dt2, m_eff, c_eff = (
        _validate_common_options(
            mass_formulation, dt_s, n_steps, rayleigh_alpha, rayleigh_beta))

    dimension = _DIMENSIONS[element_type]
    if dimension == 2:
        if not isinstance(plane_stress, bool):
            raise ModelError(
                f"plane_stress must be True or False "
                f"({type(plane_stress).__name__})")
        plane_strain = not plane_stress
        thick = _number(thickness_m, "thickness_m")
        if not thick > 0.0:
            raise ModelError("thickness_m must be greater than zero")
    else:
        plane_strain = None
        thick = None

    young = _number(young_Pa, "young_Pa")
    if not young > 0.0:
        raise ModelError("young_Pa must be greater than zero")
    nu = _number(poisson, "poisson")
    if not (-1.0 < nu < 0.5):
        raise ModelError("poisson must satisfy -1 < poisson < 0.5")
    if dimension == 2:
        if plane_strain:
            if not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
                raise ModelError(
                    "poisson is too close to the singular limits -1 or 0.5 "
                    "for plane strain")
        elif not (1.0 + nu >= 1e-6 and 1.0 - nu >= 1e-6):
            raise ModelError(
                "poisson is too close to the singular limits -1 or 1 "
                "for plane stress")
    elif not (1.0 + nu >= 1e-6 and 1.0 - 2.0 * nu >= 1e-6):
        raise ModelError(
            "poisson is too close to the singular limits -1 or 0.5")
    density = _number(density_kg_m3, "density_kg_m3")
    if not density > 0.0:
        raise ModelError("density_kg_m3 must be greater than zero")

    if element_type == "T6":
        points, cells = _validate_mesh_t6(mesh)
    elif element_type == "Q8":
        points, cells = _validate_mesh_q8(mesh)
    else:
        points, cells = _validate_t10_mesh(mesh)
    n_nodes = len(points)
    n_elements = len(cells)
    n_dofs = dimension * n_nodes

    fixed = _fixed_dofs_from(fixed_dofs, n_nodes, dimension)
    free_map = [-1] * n_dofs
    n_free = 0
    for node in range(n_nodes):
        for axis in range(dimension):
            if (node, axis) in fixed:
                continue
            free_map[dimension * node + axis] = n_free
            n_free += 1
    if n_free == 0:
        raise ModelError(
            f"transient {element_type} dynamics needs at least one free DOF")
    if n_free > MAX_FREE_DOFS:
        raise ModelError(
            f"n_free_dofs={n_free} exceeds the dense pure-Python "
            f"{element_type} transient solver limit of {MAX_FREE_DOFS} "
            "free DOFs")

    if element_type == "T6":
        _check_t6_rigid_body(points, cells, fixed)
    elif element_type == "Q8":
        _check_q8_rigid_body(points, cells, fixed)
    else:
        _check_t10_rigid_body(points, cells, fixed)

    initial_u = {}
    if initial_displacements is not None:
        initial_u = _field_mapping(
            initial_displacements, n_nodes, fixed, dimension,
            "initial_displacements")
    initial_v = {}
    if initial_velocities is not None:
        initial_v = _field_mapping(
            initial_velocities, n_nodes, fixed, dimension,
            "initial_velocities")

    schedule = _load_schedule(
        nodal_forces, force_history, steps_count, n_nodes, free_map, n_free,
        dimension)

    geometries = []
    volume_terms = []
    message_volume = (
        "total_mass_kg is outside the finite positive f64 range")
    for element_index, cell in enumerate(cells):
        if element_type == "T6":
            length_scale, gauss, mass_points = _t6_element_geometry(
                points, cell, element_index)
            try:
                area_hat = math.fsum(
                    weight * det_hat
                    for _shape, det_hat, weight in mass_points)
            except (OverflowError, ValueError):
                raise ModelError(
                    f"element {element_index} area integration overflowed"
                ) from None
            geometries.append(
                (cell, length_scale, gauss, mass_points, area_hat))
            volume_terms.append(_scaled_power_product(
                area_hat, length_scale, 2, message_volume))
        elif element_type == "Q8":
            length_scale, gauss = _q8_element_geometry(
                points, cell, element_index)
            area_hat = _q8_element_area_hat(gauss, element_index)
            geometries.append((cell, length_scale, gauss, area_hat))
            volume_terms.append(_scaled_power_product(
                area_hat, length_scale, 2, message_volume))
        else:
            length_scale, volume_hat, gauss, mass_gauss = (
                _t10_element_geometry(points, cell, element_index))
            geometries.append(
                (cell, length_scale, volume_hat, gauss, mass_gauss))
            volume_terms.append(_scaled_power_product(
                volume_hat, length_scale, 3, message_volume))
    try:
        total_volume = math.fsum(volume_terms)
    except (OverflowError, ValueError):
        raise ModelError(message_volume) from None
    if not math.isfinite(total_volume) or not total_volume > 0.0:
        raise ModelError(message_volume)
    if dimension == 2:
        total_mass = _scaled_product_product(
            thick, density, total_volume, message_volume)
    else:
        try:
            dm, de = math.frexp(density)
            vm, ve = math.frexp(total_volume)
            total_mass = math.ldexp(dm * vm, de + ve)
        except OverflowError:
            raise ModelError(message_volume) from None
        if not math.isfinite(total_mass) or not total_mass > 0.0:
            raise ModelError(message_volume)

    if dimension == 2:
        if element_type == "T6":
            c11, c12, c33 = _t6_elastic_matrix(nu, plane_strain)
        else:
            c11, c12, c33 = _q8_elastic_matrix(nu, plane_strain)
    else:
        lam, mu, _c11 = _t10_elastic_constants(nu)

    stiffness_terms = [{} for _ in range(n_free)]
    mass_buckets = [{} for _ in range(n_free)]
    for element_index, geometry in enumerate(geometries):
        if element_type == "T6":
            cell, length_scale, gauss, mass_points, _area = geometry
            stiffness = _t6_element_stiffness(
                gauss, thick, young, c11, c12, c33, element_index)
            mass = _t6_element_mass(
                mass_points, length_scale, thick, density,
                mass_formulation, element_index)
            local_size = 12
        elif element_type == "Q8":
            cell, length_scale, gauss, area_hat = geometry
            stiffness = _q8_element_stiffness(
                gauss, thick, young, c11, c12, c33, element_index)
            mass = _q8_element_mass(
                gauss, area_hat, length_scale, thick, density,
                mass_formulation, element_index)
            local_size = 16
        else:
            (cell, length_scale, volume_hat, gauss,
             mass_gauss) = geometry
            stiffness = _t10_element_stiffness(
                gauss, length_scale, young, lam, mu, element_index)
            mass = _t10_element_mass(
                mass_gauss, length_scale, density, mass_formulation,
                volume_hat, element_index)
            local_size = 30
        local_free = []
        for node in cell:
            base = dimension * node
            for axis in range(dimension):
                local_free.append(free_map[base + axis])
        for i in range(local_size):
            gi = local_free[i]
            if gi < 0:
                continue
            K_row = stiffness[i]
            M_row = mass[i]
            row_k = stiffness_terms[gi]
            row_m = mass_buckets[gi]
            for j in range(local_size):
                gj = local_free[j]
                if gj < 0:
                    continue
                bucket = row_k.get(gj)
                if bucket is None:
                    row_k[gj] = [K_row[j]]
                else:
                    bucket.append(K_row[j])
                bucket = row_m.get(gj)
                if bucket is None:
                    row_m[gj] = [M_row[j]]
                else:
                    bucket.append(M_row[j])

    K = [[0.0] * n_free for _ in range(n_free)]
    M = [[0.0] * n_free for _ in range(n_free)]
    for row in range(n_free):
        for column, terms in stiffness_terms[row].items():
            K[row][column] = _fsum(terms, "assembled free stiffness")
        for column, terms in mass_buckets[row].items():
            M[row][column] = _fsum(terms, "assembled free mass")
    K = _symmetrise(K, "stiffness symmetrisation")
    M = _symmetrise(M, "mass symmetrisation")
    for matrix, label in ((K, "stiffness matrix"), (M, "mass matrix")):
        for row in matrix:
            if any(not math.isfinite(value) for value in row):
                raise SolveFailed(f"assembled {label} has non-finite entries")

    k_scale = max((abs(K[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_scale) or not k_scale > 0.0:
        raise ModelError(
            "stiffness matrix K_ff is degenerate; a mechanism or "
            "unconstrained rigid-body mode is present, check fixed_dofs")
    K_n = _normalized_matrix(K, k_scale, "stiffness matrix K_ff")
    _cholesky(K_n, "stiffness matrix K_ff", _PIVOT_LIMIT)

    m_scale = max((abs(M[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(m_scale) or not m_scale > 0.0:
        raise ModelError(
            "mass matrix M_ff is degenerate; all free masses are zero")
    M_n = _normalized_matrix(M, m_scale, "mass matrix M_ff")
    lower_mass = _cholesky(M_n, "mass matrix M_ff")

    a_mass = m_eff + c_eff * alpha
    a_stiff = 1.0 + c_eff * beta_damp
    if not math.isfinite(a_mass) or not a_mass > 0.0:
        raise ModelError(
            "effective Newmark mass coefficient is not finite or positive")
    if not math.isfinite(a_stiff) or not a_stiff > 0.0:
        raise ModelError(
            "effective Newmark stiffness coefficient is not finite or positive")
    sm, se = math.frexp(a_mass)
    mm, me = math.frexp(m_scale)
    try:
        mass_factor = math.ldexp(sm * mm, se + me)
    except OverflowError:
        raise SolveFailed("effective stiffness mass factor overflowed") from None
    sk, ske = math.frexp(a_stiff)
    ks, kse = math.frexp(k_scale)
    try:
        stiff_factor = math.ldexp(sk * ks, ske + kse)
    except OverflowError:
        raise SolveFailed("effective stiffness coefficient overflowed") from None
    if not (math.isfinite(mass_factor) and mass_factor > 0.0
            and math.isfinite(stiff_factor) and stiff_factor > 0.0):
        raise SolveFailed(
            "effective stiffness coefficients are not finite and positive")
    K_eff = [[0.0] * n_free for _ in range(n_free)]
    for i in range(n_free):
        for j in range(n_free):
            value = _fsum((
                mass_factor * M_n[i][j],
                stiff_factor * K_n[i][j],
            ), "effective stiffness assembly")
            if not math.isfinite(value):
                raise SolveFailed(
                    "effective stiffness matrix has a non-finite entry")
            K_eff[i][j] = value
    k_eff_scale = max(
        (abs(K_eff[i][i]) for i in range(n_free)), default=0.0)
    if not math.isfinite(k_eff_scale) or not k_eff_scale > 0.0:
        raise SolveFailed("effective stiffness matrix K_eff is degenerate")
    K_eff_n = _normalized_matrix(
        K_eff, k_eff_scale, "effective stiffness matrix K_eff")
    lower_eff = _cholesky(K_eff_n, "effective stiffness matrix K_eff")

    u = [0.0] * n_free
    v = [0.0] * n_free
    for (node, axis), value in initial_u.items():
        index = free_map[dimension * node + axis]
        if index >= 0:
            u[index] = value
    for (node, axis), value in initial_v.items():
        index = free_map[dimension * node + axis]
        if index >= 0:
            v[index] = value

    def load_for(step_index, time_s):
        kind, payload = schedule
        if kind == "constant":
            return payload
        if kind == "sequence":
            return payload[step_index]
        return payload(time_s)

    f0 = load_for(0, 0.0)

    rhs_terms = [
        _sv_div_float(
            _sv_from_vector(f0), m_scale, "initial acceleration force"),
    ]
    if alpha != 0.0:
        mv = _sv_matvec(M_n, _sv_from_vector(v), "initial acceleration M v")
        rhs_terms.append(_sv_mul_float(
            mv, -alpha, "initial acceleration M v"))
    if beta_damp != 0.0:
        kv = _sv_matvec(K_n, _sv_from_vector(v), "initial acceleration K v")
        kv_term = _sv_mul_float(
            _sv_mul_float(kv, -beta_damp, "initial acceleration K v"),
            k_scale, "initial acceleration K v")
        kv_term = _sv_div_float(kv_term, m_scale, "initial acceleration K v")
        rhs_terms.append(kv_term)
    ku = _sv_matvec(K_n, _sv_from_vector(u), "initial acceleration K u")
    ku_term = _sv_mul_float(
        _sv_mul_float(ku, -1.0, "initial acceleration K u"),
        k_scale, "initial acceleration K u")
    ku_term = _sv_div_float(ku_term, m_scale, "initial acceleration K u")
    rhs_terms.append(ku_term)
    rhs_sv = _sv_add(rhs_terms, "initial acceleration right-hand side")
    a = _solve_scaled(
        lower_mass, M_n, rhs_sv, 1.0, "initial acceleration")

    step_class = _STEP_CLASSES[element_type]
    result_class = _RESULT_CLASSES[element_type]

    def make_step(step_index, time_s, u_state, v_state, a_state, f_state):
        kinetic = _energy_scaled(
            M_n, m_scale, v_state, 0.5, "kinetic energy")
        strain = _energy_scaled(
            K_n, k_scale, u_state, 0.5, "strain energy")
        total = _fsum((kinetic, strain), "total mechanical energy")
        if not math.isfinite(total):
            raise SolveFailed(
                f"step {step_index}: total energy is not finite")
        residual = _dynamic_relative_residual(
            M_n, m_scale, K_n, k_scale, alpha, beta_damp,
            u_state, v_state, a_state, f_state, f"step {step_index}")
        if not math.isfinite(residual):
            raise SolveFailed(
                f"step {step_index}: relative dynamic residual is not finite")
        if residual > _RESIDUAL_LIMIT:
            raise SolveFailed(
                f"step {step_index}: relative dynamic residual "
                f"{residual!r} exceeds {_RESIDUAL_LIMIT}")
        return step_class(
            step_index=step_index,
            time_s=time_s,
            displacements=_full_vectors(
                u_state, free_map, n_nodes, dimension),
            velocities=_full_vectors(
                v_state, free_map, n_nodes, dimension),
            accelerations=_full_vectors(
                a_state, free_map, n_nodes, dimension),
            kinetic_energy_J=kinetic,
            strain_energy_J=strain,
            total_energy_J=total,
            relative_residual=residual,
        )

    steps = [make_step(0, 0.0, u, v, a, f0)]
    for step_index in range(1, steps_count + 1):
        time_s = step_index * dt
        if not math.isfinite(time_s):
            raise SolveFailed(f"step {step_index}: time overflowed f64")
        f = load_for(step_index, time_s)
        rhs_terms = [
            _sv_div_float(
                _sv_from_vector(f), k_eff_scale,
                f"step {step_index} force")
        ]
        k_u = _sv_matvec(
            K_n, _sv_from_vector(u), f"step {step_index} K u")
        term = _sv_mul_float(k_u, -k_scale, f"step {step_index} K u")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} K u")
        rhs_terms.append(term)

        v_coeff = 2.0 * c_eff + alpha  # 4/dt + alpha
        m_v = _sv_matvec(
            M_n, _sv_from_vector(v), f"step {step_index} M v")
        term = _sv_mul_float(m_v, v_coeff, f"step {step_index} M v")
        term = _sv_mul_float(term, m_scale, f"step {step_index} M v")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} M v")
        rhs_terms.append(term)

        m_a = _sv_matvec(
            M_n, _sv_from_vector(a), f"step {step_index} M a")
        term = _sv_mul_float(m_a, m_scale, f"step {step_index} M a")
        term = _sv_div_float(term, k_eff_scale, f"step {step_index} M a")
        rhs_terms.append(term)

        if beta_damp != 0.0:
            k_v = _sv_matvec(
                K_n, _sv_from_vector(v), f"step {step_index} K v")
            term = _sv_mul_float(k_v, beta_damp, f"step {step_index} K v")
            term = _sv_mul_float(term, k_scale, f"step {step_index} K v")
            term = _sv_div_float(term, k_eff_scale, f"step {step_index} K v")
            rhs_terms.append(term)

        rhs_sv = _sv_add(
            rhs_terms, f"step {step_index} effective right-hand side")
        du = _solve_scaled(
            lower_eff, K_eff_n, rhs_sv, 1.0,
            f"step {step_index} displacement increment")
        u_new = _linear_combination(
            ((u, 1.0), (du, 1.0)),
            f"step {step_index} displacement")
        v_new = _linear_combination(
            ((du, c_eff), (v, -1.0)),
            f"step {step_index} velocity")
        a_new = _linear_combination(
            ((du, m_eff), (v, -2.0 * c_eff), (a, -1.0)),
            f"step {step_index} acceleration")
        steps.append(make_step(
            step_index, time_s, u_new, v_new, a_new, f))
        u, v, a = u_new, v_new, a_new

    max_residual = max(
        (step.relative_residual for step in steps), default=0.0)
    result = result_class(
        dimension=dimension,
        element_type=element_type,
        n_nodes=n_nodes,
        n_elements=n_elements,
        n_free_dofs=n_free,
        mass_formulation=mass_formulation,
        dt_s=dt,
        n_steps=steps_count,
        rayleigh_alpha_s_inv=alpha,
        rayleigh_beta_s=beta_damp,
        total_mass_kg=total_mass,
        max_relative_residual=max_residual,
        steps=tuple(steps),
    )
    _validate_result(result, element_type)
    return result


# ---------------------------------------------------------------------------
# Public solvers
# ---------------------------------------------------------------------------

def solve_transient_t6(
        mesh: MeshT6,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs=(),
        dt_s: float,
        n_steps: int,
        plane_stress: bool = True,
        thickness_m: float = 1.0,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> T6DynamicsResult:
    """Solve the transient dynamics of a 2D linear elastic T6 mesh.

    The returned history contains step 0 at ``t = 0`` and ``n_steps``
    subsequent average-acceleration Newmark steps.  At most
    :data:`MAX_FREE_DOFS` free DOFs and :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_transient(
        "T6", mesh, young_Pa, poisson, density_kg_m3, plane_stress,
        thickness_m, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)


def solve_transient_q8(
        mesh: MeshQ8,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs=(),
        dt_s: float,
        n_steps: int,
        plane_stress: bool = True,
        thickness_m: float = 1.0,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> Q8DynamicsResult:
    """Solve the transient dynamics of a 2D linear elastic Q8 mesh.

    The returned history contains step 0 at ``t = 0`` and ``n_steps``
    subsequent average-acceleration Newmark steps.  At most
    :data:`MAX_FREE_DOFS` free DOFs and :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_transient(
        "Q8", mesh, young_Pa, poisson, density_kg_m3, plane_stress,
        thickness_m, fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)


def solve_transient_t10(
        mesh: MeshT10,
        *,
        young_Pa: float,
        poisson: float,
        density_kg_m3: float,
        fixed_dofs=(),
        dt_s: float,
        n_steps: int,
        mass_formulation: str = "consistent",
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        initial_displacements=None,
        initial_velocities=None,
        nodal_forces=None,
        force_history=None,
) -> T10DynamicsResult:
    """Solve the transient dynamics of a 3D linear elastic T10 mesh.

    The returned history contains step 0 at ``t = 0`` and ``n_steps``
    subsequent average-acceleration Newmark steps.  At most
    :data:`MAX_FREE_DOFS` free DOFs and :data:`MAX_STEPS` steps are accepted.
    """
    return _solve_transient(
        "T10", mesh, young_Pa, poisson, density_kg_m3, None, None,
        fixed_dofs, dt_s, n_steps, mass_formulation,
        rayleigh_alpha, rayleigh_beta, initial_displacements,
        initial_velocities, nodal_forces, force_history)
