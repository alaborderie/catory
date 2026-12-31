"""Strict reading of solver output, and VTU export.

Every node and element record must be present, in order, finite and for the
expected mesh. Anything else raises OutputError.
"""

import hashlib
import math
import os
import re
import shutil
import stat
import struct
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import InitVar, dataclass, field
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import NamedTuple, Optional

from .errors import ModelError, OutputError
from .mesh import CellGroup, Mesh


class FractionRecord(NamedTuple):
    """One per-fraction diagnostic summary from the plane solver's stderr.

    `sum_rx_N` and `sum_fy_N` are the sums of the reaction components on the
    driven prescribed dofs (prescribed non-zero in the model before fraction
    scaling), computed like the equilibrium line.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float


class HyperelasticFractionRecord(NamedTuple):
    """Plane fraction with stored energy in J and dimensionless extrema
    of the three-dimensional determinant and thickness stretch.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    energy_J: float
    min_J: float
    max_J: float
    min_thickness: float
    max_thickness: float


@dataclass(frozen=True)
class MazarsElementRecord:
    """Immutable Mazars history and damage state of one T3 element at a fraction.

    `element` is the 0-based mesh cell. `kappa` is the irreversible scalar
    history `max(eps_eq)` (never decreases), `damage` is the combined scalar
    damage `alpha_t d_t + alpha_c d_c` in `[0, 1]`, `eps_eq` is the equivalent
    strain of the current accepted state, `alpha_t` and `alpha_c` are the
    tension/compression weights, and `d_t` and `d_c` are the branch damages
    evaluated at `kappa`. At `eps_eq = 0` the weights and current damage are
    zero while `kappa`, `d_t` and `d_c` retain their history.
    """

    element: int
    kappa: float
    damage: float
    eps_eq: float
    alpha_t: float
    alpha_c: float
    d_t: float
    d_c: float

    @property
    def index(self):
        """Alias for the 0-based element index."""
        return self.element

    @property
    def equivalent_strain(self):
        """Alias for `eps_eq`."""
        return self.eps_eq

    @property
    def damage_t(self):
        """Alias for the tension branch damage `d_t`."""
        return self.d_t

    @property
    def damage_c(self):
        """Alias for the compression branch damage `d_c`."""
        return self.d_c


@dataclass(frozen=True)
class MazarsFractionRecord:
    """Immutable Mazars diagnostics of one accepted load fraction.

    `fraction` is the value requested in the model (repeated values keep
    separate records) and `step` is the 1-based position in the fraction
    sequence. `iterations` is the number of secant corrections of the fraction
    (`0` is valid). `accepted_residual_norm` is the accepted relative free
    residual and `sum_rx_N`/`sum_fy_N` are reaction resultants on driven
    prescribed dofs (non-zero prescribed value before fraction scaling), not
    element stresses. `elements` holds one frozen `MazarsElementRecord` per
    mesh cell in 0-based cell order.
    """

    fraction: float
    step: int
    iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    elements: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "elements", tuple(self.elements))

    @property
    def newton_iterations(self):
        """Alias of `iterations` for consistency with `FractionRecord`."""
        return self.iterations

    @property
    def secant_iterations(self):
        """Explicit alias of `iterations` (bounded secant corrections)."""
        return self.iterations


@dataclass(frozen=True)
class At2NodeRecord:
    """Immutable AT2 nodal state of one load fraction.

    `node` is the 0-based mesh node. `damage` is the nodal phase field in
    `[0, 1]` (0 intact, 1 fully damaged), `ux_m`/`uy_m` are the nodal
    displacements in m and `rx_N`/`ry_N` the support reactions in N.
    """

    node: int
    damage: float
    ux_m: float
    uy_m: float
    rx_N: float
    ry_N: float

    @property
    def index(self):
        """Alias of the 0-based node index."""
        return self.node

    @property
    def displacement_m(self):
        """Token pair `(ux_m, uy_m)` in m."""
        return (self.ux_m, self.uy_m)

    @property
    def reaction_N(self):
        """Token pair `(rx_N, ry_N)` in N."""
        return (self.rx_N, self.ry_N)


@dataclass(frozen=True)
class At2ElementRecord:
    """Immutable AT2 element mean degradation of one load fraction.

    `element` is the 0-based mesh cell and `mean_g` is the exact element mean
    of `g(d) = eta + (1 - eta) (1 - d)^2` over the T3 triangle. On the spectral
    path it degrades only the positive split part.
    """

    element: int
    mean_g: float

    @property
    def index(self):
        """Alias of the 0-based element index."""
        return self.element

    @property
    def degradation(self):
        """Alias of `mean_g`."""
        return self.mean_g


@dataclass(frozen=True)
class At2FractionRecord:
    """Immutable AT2 history and energies of one accepted load fraction.

    `fraction` is the requested load factor and `step` its 1-based position.
    `alternations` counts mechanical/damage alternating iterations,
    `linear_iterations` the last mechanical linear solve and `sweeps` the last
    scalar projected Gauss-Seidel damage solve. `mechanical_residual` and
    `damage_residual` are the accepted relative residuals. `elastic_energy_J`
    is the degraded elastic energy (`g H` on the isotropic path, `g psi_plus
    + psi_minus` on the spectral path), `fracture_energy_J` the AT2 fracture
    energy and `total_energy_J` their sum, all in J. `nodes` and `elements`
    hold one `At2NodeRecord` and one `At2ElementRecord` per mesh node and cell
    in 0-based order.
    """

    fraction: float
    step: int
    alternations: int
    linear_iterations: int
    sweeps: int
    mechanical_residual: float
    damage_residual: float
    elastic_energy_J: float
    fracture_energy_J: float
    total_energy_J: float
    nodes: tuple = ()
    elements: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "elements", tuple(self.elements))

    @property
    def iterations(self):
        """Alias of `alternations` (alternating mechanical/damage iterations)."""
        return self.alternations

    @property
    def damage_iterations(self):
        """Alias of `sweeps` (projected Gauss-Seidel sweeps of the last damage solve)."""
        return self.sweeps

    @property
    def accepted_residual_norm(self):
        """Alias of `mechanical_residual`."""
        return self.mechanical_residual

    @property
    def elastic_J(self):
        """Alias of `elastic_energy_J` (J)."""
        return self.elastic_energy_J

    @property
    def fracture_J(self):
        """Alias of `fracture_energy_J` (J)."""
        return self.fracture_energy_J

    @property
    def total_J(self):
        """Alias of `total_energy_J` (J)."""
        return self.total_energy_J


class SolidFractionRecord(NamedTuple):
    """One per-fraction diagnostic summary from the linear solid solver."""

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float


class SolidHyperelasticFractionRecord(NamedTuple):
    """Solid fraction with reaction resultants, stored energy in J and the
    dimensionless extrema of the three-dimensional determinant J.
    """

    fraction: float
    newton_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_ry_N: float
    sum_rz_N: float
    energy_J: float
    min_J: float
    max_J: float


@dataclass(frozen=True)
class FrictionNodeRecord:
    """Immutable contact diagnostic of one declared friction node at one step.

    `node` is the 0-based mesh node. `status` is `"open"`, `"stick"`,
    `"slip_pos"` or `"slip_neg"`. `normal_N` is the normal contact reaction
    `N >= 0` on the body in `+y` and `tangential_N` is the signed tangential
    effort `T` in `+x`; neither is a support reaction. `clearance_M` is
    `GAP_M + uy`, `slip_M` is the signed tangential increment `ux - ux_previous`
    (zero when open or sticking), and `dissipation_J` is `-T * slip_M` (zero
    when open or sticking). Lengths are in m, forces in N and energy in J.
    """

    node: int
    status: str
    normal_N: float
    tangential_N: float
    clearance_M: float
    slip_M: float
    dissipation_J: float

    @property
    def is_open(self):
        """True when `N = T = 0` and the node is clear of the plane."""
        return self.status == "open"

    @property
    def is_sticking(self):
        """True when the node is closed with zero tangential increment."""
        return self.status == "stick"

    @property
    def is_sliding(self):
        """True on signed sliding (`slip_pos` or `slip_neg`)."""
        return self.status in ("slip_pos", "slip_neg")


@dataclass(frozen=True)
class SolidFrictionNodeRecord:
    """Immutable 3D contact diagnostic of one declared friction node at one step.

    `node` is the 0-based mesh node. `status` is `"open"`, `"stick"` or `"slip"`.
    `normal_N` is the normal contact reaction `N >= 0` on the body in `+z`;
    `tangential_x_N` and `tangential_y_N` are the signed tangential contact
    force components on the body and `tangential_N` is their Euclidean norm.
    `clearance_M` is `GAP_M + uz`, `slip_x_M` and `slip_y_M` are the signed
    tangential displacement increments since the last accepted tangential
    reference, and `slip_M` is their Euclidean norm. Lengths are in m, forces
    in N and energy in J.
    """

    node: int
    status: str
    normal_N: float
    tangential_x_N: float
    tangential_y_N: float
    tangential_N: float
    clearance_M: float
    slip_x_M: float
    slip_y_M: float
    slip_M: float
    dissipation_J: float
    clearance_tol_M: float
    tangential_tol_M: float
    force_tol_N: float

    @property
    def is_open(self):
        """True when `N = T = 0` and the node is clear of the plane."""
        return self.status == "open"

    @property
    def is_sticking(self):
        """True when the node is closed with zero tangential increment."""
        return self.status == "stick"

    @property
    def is_sliding(self):
        """True on three-dimensional slip (`slip`)."""
        return self.status == "slip"


@dataclass(frozen=True)
class FrictionFractionRecord:
    """Immutable plane friction diagnostic of one accepted load fraction.

    `fraction` is the value asked in the model (repeated values keep separate
    records) and `step` is the 1-based position in the `fractions` sequence.
    `active_set_iterations` and `accepted_residual_norm` come from the contact
    step line. `sum_rx_N` and `sum_fy_N` are the reaction resultants on the
    driven prescribed degrees of freedom, not contact efforts; the support
    reactions are in `result.reaction` and the contact efforts `N`, `T` are in
    `nodes`. `active`, `open`, `stick` and `slip` count the nodes of each state
    (`slip` is a count of sliding nodes, not a distance). `dissipation_J` is
    the increment of this fraction, `cumulative_dissipation_J` the
    non-decreasing total, and `max_penetration_M`/`max_slip_M` are the largest
    penetration and absolute slip increment over the declared nodes. `nodes`
    holds one `FrictionNodeRecord` per declared friction node in declaration
    order.
    """

    fraction: float
    step: int
    active_set_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_fy_N: float
    active: int
    open: int
    stick: int
    slip: int
    dissipation_J: float
    cumulative_dissipation_J: float
    max_penetration_M: float
    max_slip_M: float
    nodes: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def slip_count(self):
        """Number of sliding contact nodes (`slip` is not a distance)."""
        return self.slip

    @property
    def incremental_dissipation_J(self):
        """Friction dissipation increment of this fraction, in J."""
        return self.dissipation_J


@dataclass(frozen=True)
class SolidFrictionFractionRecord:
    """Immutable 3D friction diagnostic of one accepted load fraction.

    `sum_rx_N`, `sum_ry_N` and `sum_rz_N` are the reaction resultants on the
    driven prescribed degrees of freedom, not contact efforts. `active`, `open`,
    `stick` and `slip` count the nodes of each state. `dissipation_J` is the
    increment of this fraction, `cumulative_dissipation_J` the non-decreasing
    total, and `max_penetration_M`/`max_slip_M` are the largest penetration and
    Euclidean slip increment over the declared nodes. `sum_fx_N` through
    `sum_mz_Nm` are the force and moment balance resultants of this step.
    `nodes` holds one `SolidFrictionNodeRecord` per declared friction node in
    declaration order.
    """

    fraction: float
    step: int
    active_set_iterations: int
    accepted_residual_norm: float
    sum_rx_N: float
    sum_ry_N: float
    sum_rz_N: float
    active: int
    open: int
    stick: int
    slip: int
    dissipation_J: float
    cumulative_dissipation_J: float
    max_penetration_M: float
    max_slip_M: float
    sum_fx_N: float
    sum_fy_N: float
    sum_fz_N: float
    sum_mx_Nm: float
    sum_my_Nm: float
    sum_mz_Nm: float
    nodes: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def slip_count(self):
        """Number of sliding contact nodes (`slip` is not a distance)."""
        return self.slip

    @property
    def incremental_dissipation_J(self):
        """Friction dissipation increment of this fraction, in J."""
        return self.dissipation_J


class _ResultBinding:
    """Supply the source mesh and snapshot when dataclasses.replace copies an InitVar."""

    def __get__(self, result, owner):
        if result is None:
            return None
        return result.mesh, getattr(result, "_result_geometry", None)


class _IndexedResult:
    def __post_init__(self, _binding):
        # A copy with the same mesh must not silently adopt edits. Explicitly
        # replacing the mesh with a different object constructs a new result.
        if _binding is not None and _binding[0] is self.mesh:
            self._result_geometry = _binding[1]
            return
        # Keep the original domain even if another model later revalidates
        # this same mutable Mesh. Preserve validation at point of use for
        # manually constructed results with malformed meshes.
        self._result_geometry = None
        if isinstance(self.mesh, Mesh):
            try:
                self._result_geometry = self.mesh._geometry_for_model()
            except (ModelError, AttributeError):
                pass

    def _require_geometry(self, error=OutputError):
        try:
            valid = (self._result_geometry is not None and isinstance(self.mesh, Mesh)
                     and self.mesh._matches_geometry(self._result_geometry))
        except AttributeError:
            valid = False
        if not valid:
            raise error("result mesh changed or invalid, recompute on the intended domain")


@dataclass
class MechanicalResult(_IndexedResult):
    """Indexed like the mesh. Vectors have 2 (plane) or 3 (solid) components."""

    mesh: Mesh
    displacement: list  # m, per node
    reaction: list  # N, per node: K u - f, the support reaction on fixed components
    stress: list  # Pa, per cell: (sxx, syy, sxy) or (sxx, syy, szz, sxy, syz, szx);
    # plane hyperelastic stresses are plane-stress Cauchy stresses
    von_mises: list  # Pa, per cell
    iterations: int
    residual: float  # relative, recomputed by the solver
    equilibrium: dict  # resultant and moment of loads plus reactions, e.g. sum_fx_N
    method: str  # "cg" or "ldlt"
    factor_bytes: int  # storage of the LDLt factor, 0 with "cg"
    fraction_history: tuple = ()  # One immutable record per load fraction
    # Per cell, tensor shears: XX YY XY in 2D, XX YY ZZ XY YZ XZ in 3D.
    plastic_strain: list = field(default_factory=list)
    # Net sqrt(2/3 ep:ep) in 2D, solver's accepted cumulative p in 3D.
    equivalent_plastic_strain: list = field(default_factory=list)
    damage: list = field(default_factory=list)  # per cell Mazars damage or per node AT2 damage, dimensionless
    kappa: list = field(default_factory=list)  # per cell irreversible Mazars history, dimensionless
    mean_g: list = field(default_factory=list)  # per cell AT2 mean degradation, dimensionless
    stress_zz: list = field(default_factory=list)  # Pa per cell in plane strain
    stress_tt: list = field(default_factory=list)  # Pa per cell hoop stress in axisymmetric
    hypothesis: Optional[str] = None  # plane_stress, plane_strain or axisymmetric for plane
    elastic_energy: Optional[float] = None  # J in plane strain
    _binding: InitVar[tuple] = _ResultBinding()

    @property
    def fractions(self):
        """Alias of `fraction_history`."""
        return self.fraction_history

    @property
    def stress_theta(self):
        """Per-cell hoop stress (Pa) in the axisymmetric hypothesis, else empty."""
        return self.stress_tt

    @property
    def stress_hoop(self):
        """Alias of `stress_tt` (per-cell hoop stress in Pa)."""
        return self.stress_tt

    @property
    def accumulated_plastic_strain(self):
        """Final accumulated strain per solid cell, empty for plane results."""
        return self.equivalent_plastic_strain if self.mesh.dim == 3 else []

    @property
    def mazars_damage(self):
        """Alias of `damage` (per-cell Mazars damage)."""
        return self.damage

    @property
    def mazars_kappa(self):
        """Alias of `kappa` (per-cell irreversible Mazars history)."""
        return self.kappa

    @property
    def mazars_elements(self):
        """Final accepted `MazarsElementRecord` tuple, or empty for other paths."""
        if (self.fraction_history
                and isinstance(self.fraction_history[-1], MazarsFractionRecord)):
            return self.fraction_history[-1].elements
        return ()

    def _final_at2(self):
        if (self.fraction_history
                and isinstance(self.fraction_history[-1], At2FractionRecord)):
            return self.fraction_history[-1]
        return None

    @property
    def at2_damage(self):
        """Alias of nodal `damage` on the AT2 path."""
        return self.damage

    @property
    def at2_mean_g(self):
        """Alias of per-cell `mean_g` on the AT2 path."""
        return self.mean_g

    @property
    def at2_nodes(self):
        """Final accepted `At2NodeRecord` tuple, or empty for other paths."""
        final = self._final_at2()
        return () if final is None else final.nodes

    @property
    def at2_elements(self):
        """Final accepted `At2ElementRecord` tuple, or empty for other paths."""
        final = self._final_at2()
        return () if final is None else final.elements

    @property
    def elastic_energy_J(self):
        """Elastic energy in J for plane strain or degraded AT2, otherwise None."""
        final = self._final_at2()
        return self.elastic_energy if final is None else final.elastic_energy_J

    @property
    def fracture_energy_J(self):
        """Final AT2 fracture energy in J, or None on other paths."""
        final = self._final_at2()
        return None if final is None else final.fracture_energy_J

    @property
    def total_energy_J(self):
        """Final AT2 total energy in J, or None on other paths."""
        final = self._final_at2()
        return None if final is None else final.total_energy_J

    def write_vtu(self, path, *, cell_groups=None):
        """VTK XML grid, optionally with one UInt8 mask per named cell group.

        Pass the cell_groups mapping returned by read_gmsh for this mesh.
        Overlapping groups are preserved as separate group_<name> arrays.
        """
        self._require_geometry()
        n, m = _mesh_counts(self.mesh)
        dim = self.mesh.dim
        width = 3 if dim == 2 else 6
        _rows("displacement", self.displacement, n, dim)
        _rows("reaction", self.reaction, n, dim)
        _rows("stress", self.stress, m, width)
        _scalars("von_mises", self.von_mises, m, minimum=0)
        has_plastic = bool(_length(self.plastic_strain) or _length(self.equivalent_plastic_strain))
        has_mean_g = bool(_length(self.mean_g))
        has_damage = bool(_length(self.damage))
        has_kappa = bool(_length(self.kappa))
        if has_plastic:
            if has_mean_g or has_damage or has_kappa:
                raise OutputError("plastic fields cannot coexist with damage fields")
            _rows("plastic_strain", self.plastic_strain, m, width)
            _scalars("equivalent_plastic_strain", self.equivalent_plastic_strain, m, minimum=0)
        if has_mean_g:
            if has_kappa:
                raise OutputError("AT2 mean_g cannot coexist with Mazars kappa")
            _scalars("mean_g", self.mean_g, m, maximum=1.0 + 64.0 * sys.float_info.epsilon)
            if any(g <= 0 for g in self.mean_g):
                raise OutputError("mean_g must be positive")
            _scalars("damage", self.damage, n, minimum=0, maximum=1)
        elif has_damage or has_kappa:
            if not (has_damage and has_kappa):
                raise OutputError("Mazars damage and kappa must be provided together")
            _scalars("damage", self.damage, m, minimum=0, maximum=1)
            _scalars("kappa", self.kappa, m, minimum=0)

        stress = self.stress
        has_zz = bool(_length(self.stress_zz))
        has_tt = bool(_length(self.stress_tt))
        if has_zz:
            if dim != 2:
                raise OutputError("stress_zz is only valid for a 2D mesh")
            if self.hypothesis == "plane_stress":
                raise OutputError("plane_stress cannot have stress_zz")
            if self.hypothesis == "axisymmetric":
                raise OutputError("axisymmetric cannot have stress_zz")
            _scalars("stress_zz", self.stress_zz, m)
        elif self.hypothesis == "plane_strain":
            raise OutputError("plane_strain requires stress_zz")
        if has_tt:
            if dim != 2:
                raise OutputError("stress_tt is only valid for a 2D mesh")
            if self.hypothesis != "axisymmetric":
                raise OutputError("stress_tt is only valid for axisymmetric results")
            _scalars("stress_tt", self.stress_tt, m)
        elif self.hypothesis == "axisymmetric":
            raise OutputError("axisymmetric requires stress_tt")
        if dim == 2:
            third = self.stress_tt if has_tt else self.stress_zz
            stress = [(sxx, syy, third[i] if (has_tt or has_zz) else 0.0, sxy, 0.0, 0.0)
                      for i, (sxx, syy, sxy) in enumerate(stress)]
        cell_data = [("stress_Pa", stress, ("XX", "YY", "ZZ", "XY", "YZ", "XZ"))]
        if has_zz:
            cell_data.append(("stress_zz_Pa", [(szz,) for szz in self.stress_zz], None))
        if has_tt:
            cell_data.append(("stress_tt_Pa", [(stt,) for stt in self.stress_tt], None))
        if self.plastic_strain:
            plastic = self.plastic_strain
            if dim == 2:
                plastic = [(exx, eyy, -(exx + eyy), exy, 0.0, 0.0)
                           for exx, eyy, exy in plastic]
            cell_data += [
                ("plastic_strain", plastic, ("XX", "YY", "ZZ", "XY", "YZ", "XZ")),
                ("equivalent_plastic_strain",
                 [(p,) for p in self.equivalent_plastic_strain], None),
            ]
        point_data = [("displacement_m", _pad(self.displacement), "XYZ"),
                      ("reaction_N", _pad(self.reaction), "XYZ")]
        if self.mean_g:
            point_data.append(("damage", [(v,) for v in self.damage], None))
            cell_data.append(("mean_g", [(v,) for v in self.mean_g], None))
        else:
            if self.damage:
                cell_data.append(("damage", [(v,) for v in self.damage], None))
            if self.kappa:
                cell_data.append(("kappa", [(v,) for v in self.kappa], None))
        cell_data.append(("von_mises_Pa", [(v,) for v in self.von_mises], None))
        _write_vtu(path, self.mesh, point_data, cell_data, cell_groups=cell_groups,
                   geometry=self._result_geometry)

@dataclass(frozen=True)
class ConvectionResult:
    """Net Robin convection diagnostics from `# convection`."""

    heat_W: float
    neumann_flux_W: float
    facets: int


@dataclass
class ThermalStepResult:
    """State of one transient thermal time step, indexed like the mesh."""

    step: int
    time_s: float
    temperature: list  # in `temperature_unit`, per node
    reaction: list  # W, per node: heat supplied by the support (residual on free nodes)
    flux: list  # W/m2, per cell: q = -k grad T
    iterations: int
    residual: float
    energy: dict  # source_W, boundary_flux_W, reaction_W, storage_W, imbalance_W
    method: str  # "cg" or "ldlt"
    factor_bytes: int
    convection: Optional[ConvectionResult] = None


@dataclass
class ThermalTransientResult(_IndexedResult):
    """Step-by-step history of a transient thermal conduction solve."""

    mesh: Mesh
    temperature_unit: str
    scheme: str
    dt_s: float
    steps: tuple  # tuple[ThermalStepResult, ...]
    method: str
    _binding: InitVar[tuple] = _ResultBinding()

    @property
    def temperature(self):
        return self.steps[-1].temperature

    @property
    def reaction(self):
        return self.steps[-1].reaction

    @property
    def flux(self):
        return self.steps[-1].flux

    @property
    def energy(self):
        return self.steps[-1].energy

    @property
    def convection(self):
        return self.steps[-1].convection

    def write_pvd(self, directory, *, cell_groups=None):
        """Create a new directory of VTU frames and return its series.pvd path.

        Times are in seconds. Only solved steps are included, starting at dt_s.
        Move the whole directory together to preserve the relative frame paths.
        """
        if (self.scheme != "backward_euler" or not _finite(self.dt_s)
                or self.dt_s <= 0 or not 1 <= _length(self.steps) <= 100000):
            raise OutputError("invalid transient history")
        self._require_geometry()
        folder = Path(directory)
        index = folder / "series.pvd"
        series = ET.Element("VTKFile", type="Collection", version="0.1",
                            byte_order="LittleEndian")
        collection = ET.SubElement(series, "Collection")
        previous = 0.0
        expected_facets = None
        prepared = (list(_connectivity(self.mesh)),
                    list(_group_masks(self.mesh, cell_groups, self._result_geometry)))
        # Validate even the last step before creating any output. Retain only
        # scalar metadata per frame, never a series of serialized grids.
        metadata = []
        for i, step in enumerate(self.steps, 1):
            if (not isinstance(step, ThermalStepResult)
                    or type(step.step) is not int or step.step != i
                    or not _finite(step.time_s) or step.time_s <= previous
                    or not math.isclose(step.time_s, i * float(self.dt_s),
                                        rel_tol=1e-12, abs_tol=0.0)):
                raise OutputError(f"invalid transient step or time at {i}")
            previous = step.time_s
            metadata.append(_transient_fields(step))
            facets = None if step.convection is None else step.convection.facets
            if i == 1:
                expected_facets = facets
            elif facets != expected_facets:
                raise OutputError(f"inconsistent convection at step {i}")
            _validate_thermal_grid(self.mesh, self.temperature_unit, step)
        self._require_geometry()
        created = []
        folder.mkdir()
        try:
            for i, (step, fields) in enumerate(zip(self.steps, metadata), 1):
                frame = folder / f"step_{i:06d}.vtu"
                with frame.open("xb") as out:
                    created.append(frame)
                    _write_thermal_grid(out, self.mesh, self.temperature_unit, step,
                                        field_data=fields, prepared=prepared,
                                        geometry=self._result_geometry)
                ET.SubElement(collection, "DataSet", timestep=repr(float(step.time_s)),
                              group="", part="0", file=frame.name)
            with index.open("xb") as out:
                created.append(index)
                ET.ElementTree(series).write(out, encoding="utf-8", xml_declaration=True)
        except BaseException:
            for path in reversed(created):
                with suppress(OSError):
                    path.unlink()
            with suppress(OSError):
                folder.rmdir()
            raise
        return index


@dataclass
class ThermalResult(_IndexedResult):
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
    convection: Optional[ConvectionResult] = None
    _binding: InitVar[tuple] = _ResultBinding()

    def write_vtu(self, path, *, cell_groups=None):
        """VTK XML grid, optionally with one UInt8 mask per named cell group.

        Pass the cell_groups mapping returned by read_gmsh for this mesh.
        Overlapping groups are preserved as separate group_<name> arrays.
        """
        self._require_geometry()
        _validate_thermal_grid(self.mesh, self.temperature_unit, self)
        _write_thermal_grid(path, self.mesh, self.temperature_unit, self,
                            cell_groups=cell_groups, geometry=self._result_geometry)


def _transient_fields(step):
    fields = {"TimeValue": float(step.time_s)}
    for key in _TRANSIENT_ENERGY:
        if not isinstance(step.energy, Mapping) or not _finite(step.energy.get(key)):
            raise OutputError(f"missing or invalid transient balance: {key}")
        fields["balance_" + key] = step.energy[key]
    film = step.convection
    if film is not None:
        if (not isinstance(film, ConvectionResult) or not _finite(film.heat_W)
                or not _finite(film.neumann_flux_W)
                or type(film.facets) is not int or film.facets <= 0):
            raise OutputError("invalid convection diagnostic")
        fields["convection_W"] = film.heat_W
        fields["neumann_flux_W"] = film.neumann_flux_W
    _check_transient_energy(step.energy, step.convection)
    return fields


def _validate_thermal_grid(mesh, unit, state):
    n, m = _mesh_counts(mesh)
    if unit not in ("K", "degC"):
        raise OutputError("temperature_unit must be K or degC")
    _scalars("temperature", state.temperature, n)
    _scalars("reaction", state.reaction, n)
    _rows("flux", state.flux, m, mesh.dim)


def _write_thermal_grid(path, mesh, unit, state, *, geometry, cell_groups=None,
                        field_data=None, prepared=None):
    _write_vtu(path, mesh,
               [(f"temperature_{unit}", [(t,) for t in state.temperature], None),
                ("reaction_W", [(r,) for r in state.reaction], None)],
               [("heat_flux_W_m2", _pad(state.flux), "XYZ")],
               cell_groups=cell_groups, field_data=field_data, prepared=prepared,
               geometry=geometry)


_ITERATION_RE = re.compile(
    r"^# fraction (\S+): iteration ([0-9]+) residual_norm (\S+)$")
_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) "
    r"sum_rx_N (\S+) sum_fy_N (\S+)$")
_HYPERELASTIC_RE = re.compile(
    r"^# fraction (\S+): hyperelastic energy_J (\S+) min_J (\S+) "
    r"max_J (\S+) min_thickness (\S+) max_thickness (\S+)$")
_SOLID_HYPER_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_ry_N (\S+) "
    r"sum_rz_N (\S+)$")
_SOLID_HYPER_STATE_RE = re.compile(
    r"^# fraction (\S+): hyperelastic energy_J (\S+) min_J (\S+) max_J (\S+)$")
_SOLID_LINEAR_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): newton iterations ([0-9]+) "
    r"accepted_residual_norm (\S+)$")
_MAZARS_TRACE_RE = re.compile(
    r"^# fraction (\S+): mazars step ([0-9]+) iteration ([0-9]+) "
    r"residual_norm (\S+)$")
_MAZARS_ELEMENT_RE = re.compile(
    r"^# fraction (\S+): mazars step ([0-9]+) element ([0-9]+) "
    r"kappa (\S+) damage (\S+) eps_eq (\S+) alpha_t (\S+) alpha_c (\S+) "
    r"d_t (\S+) d_c (\S+)$")
_MAZARS_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): mazars step ([0-9]+) iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_fy_N (\S+)$")
_FRICTION_NODE_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) node ([0-9]+) "
    r"status (\S+) normal_N (\S+) tangential_N (\S+) clearance_M (\S+) "
    r"slip_M (\S+) dissipation_J (\S+) clearance_tol_M (\S+)$")
_FRICTION_CONTACT_RE = re.compile(
    r"^# fraction (\S+): contact step ([0-9]+) active_set_iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_fy_N (\S+)$")
_FRICTION_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) active ([0-9]+) "
    r"open ([0-9]+) stick ([0-9]+) slip ([0-9]+) dissipation_J (\S+) "
    r"cumulative_dissipation_J (\S+) max_penetration_M (\S+) max_slip_M (\S+)$")
_SOLID_FRICTION_NODE_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) node ([0-9]+) "
    r"status (\S+) normal_N (\S+) tangential_x_N (\S+) "
    r"tangential_y_N (\S+) tangential_N (\S+) clearance_M (\S+) "
    r"slip_x_M (\S+) slip_y_M (\S+) slip_M (\S+) dissipation_J (\S+) "
    r"clearance_tol_M (\S+) tangential_tol_M (\S+) force_tol_N (\S+)$")
_SOLID_CONTACT_RE = re.compile(
    r"^# fraction (\S+): contact step ([0-9]+) active_set_iterations ([0-9]+) "
    r"accepted_residual_norm (\S+) sum_rx_N (\S+) sum_ry_N (\S+) "
    r"sum_rz_N (\S+)$")
_SOLID_FRICTION_SUMMARY_RE = re.compile(
    r"^# fraction (\S+): friction step ([0-9]+) active ([0-9]+) "
    r"open ([0-9]+) stick ([0-9]+) slip ([0-9]+) dissipation_J (\S+) "
    r"cumulative_dissipation_J (\S+) max_penetration_M (\S+) "
    r"max_slip_M (\S+) sum_fx_N (\S+) sum_fy_N (\S+) sum_fz_N (\S+) "
    r"sum_mx_Nm (\S+) sum_my_Nm (\S+) sum_mz_Nm (\S+)$")
_FRICTION_STATUSES = ("open", "stick", "slip_pos", "slip_neg")
_SOLID_FRICTION_STATUSES = ("open", "stick", "slip")
_FRICTION_REL = 1e-8
_MAZARS_REL = 1e-9
_MAZARS_HISTORY_REL = 1e-12
_MAZARS_REACTION_REL = 1e-8
_AT2_REL = 1e-7
_AT2_KIN_REL = 1e-9
_AT2_HISTORY_REL = 1e-12
_AT2_FINAL_REL = 1e-12
_AT2_ENERGY_REL = 1e-8
_AT2_TOTAL_REL = 1e-12
_AT2_MECHANICAL_BOUND = 1e-9
_AT2_DAMAGE_BOUND = 1e-9
_AT2_MAX_ALTERNATIONS = 500
_AT2_MAX_SWEEPS = 100000
_AT2_STEP_HEADER = (
    "# at2_step id fraction alternations linear_iterations sweeps "
    "mechanical_residual damage_residual elastic_J fracture_J total_J")
_AT2_NODE_HEADER = "# at2_node step node damage ux_m uy_m rx_N ry_N"
_AT2_ELEMENT_HEADER = "# at2_element step element mean_g"
_TIMING_RE = re.compile(
    r"^timing tasks=[0-9]+ parse_ns=[0-9]+ assembly_ns=[0-9]+ supports_ns=[0-9]+ "
    r"solve_ns=[0-9]+ total_ns=[0-9]+$")


_DECIMAL = re.compile(r"[+-]?([0-9]+(?:\.[0-9]+)?)(?:[eE][+-]?[0-9]+)?")


def _number(text, line):
    match = _DECIMAL.fullmatch(text)
    if not match:
        raise OutputError(f"invalid number in solver output: {line!r}")
    value = float(text)
    if not math.isfinite(value):
        raise OutputError(f"non-finite value in solver output: {line!r}")
    if value == 0.0 and match.group(1).strip("0."):
        raise OutputError(f"number underflow in solver output: {line!r}")
    return value


def parse_fraction_history(stderr, expected_fractions, *, plastic,
                           hyperelastic=False, auxetic=False):
    """Strictly parses per-fraction diagnostics from the plane solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a plastic or hyperelastic model without
    `fractions`, empty for a linear model without `fractions`). Every expected
    summary line must be present, in order, with the reaction resultants; a
    hyperelastic model also requires the matching `hyperelastic ...` state line
    immediately after each summary. Newton traces are required for nonlinear
    paths, including iteration zero when no correction is needed. Repeated
    fraction values stay separate records. Any missing, extra, reordered,
    malformed, non-finite or underflowed value raises OutputError instead of
    inventing data.
    """
    expected = tuple(float(value) for value in expected_fractions)
    nonlinear = bool(plastic or hyperelastic)
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    pending = None

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"fraction diagnostic reports {value!r} instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in fraction diagnostics: {line!r}")
        if pending is None and _TIMING_RE.match(line):
            continue
        hyper = _HYPERELASTIC_RE.match(line)
        trace = None if hyper else _ITERATION_RE.match(line)
        summary = None if hyper or trace else _SUMMARY_RE.match(line)
        match = hyper or trace or summary
        if not match:
            raise OutputError(f"unexpected line in fraction diagnostics: {line!r}")
        if hyper:
            if not hyperelastic:
                raise OutputError(f"unexpected hyperelastic diagnostic: {line!r}")
            if pending is None:
                raise OutputError(
                    f"unexpected hyperelastic diagnostic without a fraction summary: {line!r}")
            hyper_fraction = _number(match.group(1), line)
            if hyper_fraction != pending["fraction"]:
                raise OutputError(
                    f"hyperelastic diagnostic reports fraction {hyper_fraction!r} "
                    f"instead of {pending['fraction']!r}: {line!r}")
            energy, min_j, max_j, min_t, max_t = (
                _number(match.group(index), line) for index in range(2, 7))
            # Negative lambda permits signed stored energy on the
            # stable thickness branch under biaxial compression.
            if ((energy < 0.0 and not auxetic) or min_j <= 0.0 or max_j <= 0.0
                    or min_t <= 0.0 or max_t <= 0.0
                    or min_j > max_j or min_t > max_t):
                raise OutputError(f"invalid hyperelastic diagnostic: {line!r}")
            records.append(HyperelasticFractionRecord(
                **pending, energy_J=energy, min_J=min_j, max_J=max_j,
                min_thickness=min_t, max_thickness=max_t))
            pending = None
            continue
        if pending is not None:
            raise OutputError(
                f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}: {line!r}")
        fraction = _number(match.group(1), line)
        if not math.isfinite(fraction):
            raise OutputError(f"non-finite fraction in diagnostic: {line!r}")
        check_current_fraction(fraction, line)
        try:
            iterations = int(match.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(match.group(3), line)
        if iterations > 50 or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        if trace:
            if not nonlinear:
                raise OutputError(f"unexpected Newton trace for linear model: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        # Linear fractions have only a summary. Nonlinear traces start at
        # zero and end at the residual reported in the summary.
        if nonlinear and not next_iteration:
            raise OutputError(f"missing Newton trace for nonlinear model: {line!r}")
        if iterations != max(0, next_iteration - 1):
            raise OutputError(f"inconsistent iteration count: {line!r}")
        if last_residual is not None and last_residual != residual:
            raise OutputError(f"inconsistent accepted residual: {line!r}")
        base = {
            "fraction": fraction,
            "newton_iterations": iterations,
            "accepted_residual_norm": residual,
            "sum_rx_N": _number(match.group(4), line),
            "sum_fy_N": _number(match.group(5), line),
        }
        if hyperelastic:
            pending = base
        else:
            records.append(FractionRecord(**base))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if pending is not None:
        raise OutputError(
            f"missing hyperelastic diagnostic for fraction {pending['fraction']!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} fraction diagnostics, read {summary_index}")
    return tuple(records)


def _mazars_branch(kappa, k0, a, b, line):
    """Mazars branch law, bounded to [0, 1], matching the Blood kernel."""
    if not kappa > k0:
        return 0.0
    delta = kappa - k0
    if not math.isfinite(delta) or delta < 0.0:
        raise OutputError(f"invalid Mazars kappa increment: {line!r}")
    arg = b * delta
    if math.isnan(arg) or arg < 0.0:
        raise OutputError(f"invalid Mazars damage exponent: {line!r}")
    half = math.exp(-0.5 * arg)
    linear = (1.0 - a) * (k0 / kappa)
    nonlinear = (a * half) * half
    retained = linear + nonlinear
    if not math.isfinite(retained):
        raise OutputError(f"invalid Mazars retained stiffness: {line!r}")
    if linear < 0 and abs(retained) <= 16 * math.ulp(1.0) * (nonlinear - linear):
        raise OutputError(f"unresolved Mazars stiffness cancellation: {line!r}")
    return 1.0 - min(1.0, max(0.0, retained))


def parse_mazars_history(stderr, expected_fractions, *, elements, parameters,
                         expected_final_reactions=None):
    """Strictly parses per-fraction and per-element Mazars diagnostics.

    `expected_fractions` is the ordered sequence of fractions (one `1.0` for a
    Mazars model without `fractions`, repeated values included), `elements` is
    the number of T3 mesh cells and `parameters` is `(K0, AT, BT, AC, BC)`.
    Every fraction requires consecutive secant traces starting at iteration
    zero, one line per element in 1-based element order, and a summary whose
    iteration count and accepted residual match the last trace. Each element
    line must satisfy the irreversible non-decreasing history
    `kappa = max(previous kappa, eps_eq)`, the branch laws, the `[0, 1]`
    bounds, the tension/compression weight rules and `damage = 0` whenever
    `eps_eq = 0` (while `kappa` and the branch values are retained). A zero
    fraction must be exactly the stress-free state with unchanged history.
    Missing, extra, reordered, malformed, non-finite, numeric-separator or
    underflowed tokens, wrong fractions/steps/element ids, inconsistent
    residual or trace counts, branch or weight violations, decreasing kappa
    and non-zero damage at zero equivalent strain raise OutputError. When
    provided, `expected_final_reactions` is `(sum_rx, sum_fy, scale)`
    recomputed from the final stdout support reactions and the final summary
    resultants must agree with it.
    """
    if isinstance(elements, bool) or not isinstance(elements, int) or elements < 1:
        raise OutputError(f"Mazars diagnostics require a positive element count, got {elements!r}")
    try:
        k0, at, bt, ac, bc = (float(value) for value in parameters)
    except (TypeError, ValueError):
        raise OutputError("invalid Mazars parameter tuple") from None
    if not (math.isfinite(k0) and k0 > 0.0
            and all(math.isfinite(value) and value >= 0.0
                    for value in (at, bt, ac, bc))):
        raise OutputError("invalid Mazars parameters for diagnostics")
    expected = tuple(float(value) for value in expected_fractions)
    if not expected:
        raise OutputError("Mazars diagnostics require at least one fraction")
    records = []
    step_index = 0
    previous_kappa = [0.0] * elements
    current = None

    def canonical_uint(text, label, line):
        if not re.fullmatch(r"0|[1-9][0-9]*", text):
            raise OutputError(f"invalid {label} in Mazars diagnostic: {line!r}")
        return int(text)

    def check_current(fraction_text, step_text, line):
        fraction = _number(fraction_text, line)
        step = canonical_uint(step_text, "step number", line)
        if fraction != current["fraction"] or step != current["step"]:
            raise OutputError(
                f"Mazars diagnostic switches fraction/step inside a step: {line!r}")
        return fraction, step

    def close(got, want, label, line, rel=_MAZARS_REL):
        size = max(abs(got), abs(want), 1e-300)
        if (not math.isfinite(want)
                or abs(got - want) > rel * size + 1e-12):
            raise OutputError(
                f"Mazars {label} {got!r} disagrees with {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in Mazars diagnostics: {line!r}")
        if _TIMING_RE.match(line):
            if current is not None:
                raise OutputError(f"timing line inside a Mazars step: {line!r}")
            continue
        trace_match = _MAZARS_TRACE_RE.match(line)
        element_match = _MAZARS_ELEMENT_RE.match(line) if trace_match is None else None
        summary_match = (_MAZARS_SUMMARY_RE.match(line)
                         if trace_match is None and element_match is None else None)
        if trace_match is None and element_match is None and summary_match is None:
            raise OutputError(f"unexpected line in Mazars diagnostics: {line!r}")
        if trace_match is not None:
            fraction = _number(trace_match.group(1), line)
            step = canonical_uint(trace_match.group(2), "step number", line)
            iteration = canonical_uint(trace_match.group(3), "iteration", line)
            residual = _number(trace_match.group(4), line)
            if current is None:
                if step_index >= len(expected):
                    raise OutputError(f"unexpected Mazars diagnostic: {line!r}")
                want = expected[step_index]
                if fraction != want:
                    raise OutputError(
                        f"Mazars diagnostic reports fraction {fraction!r} "
                        f"instead of {want!r}: {line!r}")
                if step != step_index + 1:
                    raise OutputError(
                        f"Mazars diagnostic reports step {step} instead of "
                        f"{step_index + 1}: {line!r}")
                current = {"fraction": fraction, "step": step,
                           "traces": [], "elements": []}
            else:
                check_current(trace_match.group(1), trace_match.group(2), line)
            if current["elements"]:
                raise OutputError(
                    f"Mazars iteration trace after an element line: {line!r}")
            wanted_iteration = len(current["traces"])
            if iteration != wanted_iteration:
                raise OutputError(
                    f"expected Mazars iteration {wanted_iteration}: {line!r}")
            if iteration > 100:
                raise OutputError(f"impossible Mazars iteration count: {line!r}")
            if residual < 0.0:
                raise OutputError(f"negative Mazars residual norm: {line!r}")
            current["traces"].append((iteration, residual))
            continue
        if current is None:
            raise OutputError(
                f"Mazars diagnostic without an iteration trace: {line!r}")
        if element_match is not None:
            fraction, _ = check_current(element_match.group(1),
                                        element_match.group(2), line)
            element_id = canonical_uint(element_match.group(3), "element id", line)
            if element_id != len(current["elements"]) + 1:
                raise OutputError(
                    f"Mazars element out of order (expected "
                    f"{len(current['elements']) + 1}): {line!r}")
            if element_id > elements:
                raise OutputError(
                    f"Mazars diagnostic names element {element_id} outside the mesh: {line!r}")
            values = [_number(element_match.group(index), line)
                      for index in range(4, 11)]
            kappa, damage, eps_eq, alpha_t, alpha_c, d_t, d_c = values
            if (kappa < 0.0 or eps_eq < 0.0 or damage < 0.0 or damage > 1.0
                    or not 0.0 <= alpha_t <= 1.0
                    or not 0.0 <= alpha_c <= 1.0
                    or not 0.0 <= d_t <= 1.0 or not 0.0 <= d_c <= 1.0):
                raise OutputError(f"invalid Mazars element bounds: {line!r}")
            idx = element_id - 1
            previous = previous_kappa[idx]
            expected_kappa = max(previous, eps_eq)
            tolerance = _MAZARS_HISTORY_REL * max(
                abs(kappa), abs(eps_eq), abs(previous), 1e-300)
            if kappa < previous - tolerance or abs(kappa - expected_kappa) > tolerance:
                raise OutputError(
                    f"Mazars history kappa is not max(previous, eps_eq): {line!r}")
            if eps_eq == 0.0:
                if alpha_t != 0.0 or alpha_c != 0.0 or damage != 0.0:
                    raise OutputError(
                        f"Mazars weights or damage non-zero at eps_eq = 0: {line!r}")
            elif abs(alpha_t + alpha_c - 1.0) > _MAZARS_REL:
                raise OutputError(
                    f"Mazars weights do not sum to one: {line!r}")
            expected_dt = _mazars_branch(kappa, k0, at, bt, line)
            expected_dc = _mazars_branch(kappa, k0, ac, bc, line)
            close(d_t, expected_dt, "tension branch damage", line)
            close(d_c, expected_dc, "compression branch damage", line)
            expected_damage = alpha_t * d_t + alpha_c * d_c
            expected_damage = min(1.0, max(0.0, expected_damage))
            close(damage, expected_damage, "combined damage", line)
            if fraction == 0.0:
                tol_zero = _MAZARS_HISTORY_REL * max(abs(kappa), abs(previous), 1e-300)
                if abs(kappa - previous) > tol_zero:
                    raise OutputError(
                        f"Mazars zero fraction changed kappa: {line!r}")
                if eps_eq != 0.0 or damage != 0.0 or alpha_t != 0.0 or alpha_c != 0.0:
                    raise OutputError(
                        f"Mazars zero fraction is not stress-free: {line!r}")
            previous_kappa[idx] = kappa
            current["elements"].append(MazarsElementRecord(
                element=idx, kappa=kappa, damage=damage, eps_eq=eps_eq,
                alpha_t=alpha_t, alpha_c=alpha_c, d_t=d_t, d_c=d_c))
            continue
        # summary
        fraction, _ = check_current(summary_match.group(1),
                                    summary_match.group(2), line)
        iterations = canonical_uint(summary_match.group(3), "iteration count", line)
        residual = _number(summary_match.group(4), line)
        sum_rx = _number(summary_match.group(5), line)
        sum_fy = _number(summary_match.group(6), line)
        if not current["traces"]:
            raise OutputError(f"Mazars summary without an iteration trace: {line!r}")
        if len(current["elements"]) != elements:
            raise OutputError(
                f"Mazars summary after {len(current['elements'])} element lines "
                f"instead of {elements}: {line!r}")
        last_iteration, last_residual = current["traces"][-1]
        if iterations != last_iteration or iterations > 100:
            raise OutputError(f"inconsistent Mazars iteration count: {line!r}")
        if residual < 0.0 or last_residual != residual:
            raise OutputError(f"inconsistent Mazars accepted residual: {line!r}")
        if fraction == 0.0:
            if (iterations != 0 or residual != 0.0
                    or sum_rx != 0.0 or sum_fy != 0.0):
                raise OutputError(
                    f"Mazars zero fraction must report the stress-free state: {line!r}")
        records.append(MazarsFractionRecord(
            fraction=fraction, step=step_index + 1, iterations=iterations,
            accepted_residual_norm=residual, sum_rx_N=sum_rx,
            sum_fy_N=sum_fy, elements=tuple(current["elements"])))
        step_index += 1
        current = None

    if current is not None:
        raise OutputError("incomplete Mazars diagnostic for the last fraction")
    if step_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} Mazars steps, read {step_index}")
    if expected_final_reactions is not None and records:
        want_rx, want_fy, scale = expected_final_reactions
        size = max(abs(want_rx), abs(want_fy), abs(scale), 1e-300)
        last = records[-1]
        if (abs(last.sum_rx_N - want_rx) > _MAZARS_REACTION_REL * size
                or abs(last.sum_fy_N - want_fy) > _MAZARS_REACTION_REL * size):
            raise OutputError(
                "final Mazars reaction resultants disagree with the solved reactions: "
                f"got ({last.sum_rx_N!r}, {last.sum_fy_N!r}) instead of "
                f"({want_rx!r}, {want_fy!r})")
    return tuple(records)


def _at2_mean_g_value(d0, d1, d2, eta):
    """Exact T3 mean of g(d) = eta + (1 - eta) (1 - d)^2 from nodal values."""
    r0 = 1.0 - d0
    r1 = 1.0 - d1
    r2 = 1.0 - d2
    remaining = r0 + r1 + r2
    mean_square = (remaining * remaining + r0 * r0 + r1 * r1 + r2 * r2) / 12.0
    return eta + (1.0 - eta) * mean_square


def _at2_product(*factors, divisor=1.0):
    """Combine the exponents before rounding a physical force or energy."""
    denominator, shift = math.frexp(divisor)
    product, exponent = 1.0 / denominator, -shift
    for value in factors:
        mantissa, shift = math.frexp(value)
        product *= mantissa
        exponent += shift
    try:
        return math.ldexp(product, exponent)
    except OverflowError as exc:
        raise OutputError("AT2 physical product outside floating-point range") from exc


def _at2_spectral_split(young, poisson, xx, yy, xy, det):
    """Split the integer-grid strain with independent decimal exponents.

    Keep trace, deviator and determinant numerators exact before division.
    A common binary64 scale could erase shear or the smaller principal mode.
    """
    with localcontext(Context(prec=50)):
        e, nu = Decimal(young), Decimal(poisson)
        lam = e * nu / (1 - nu * nu)
        mu = e / (2 * (1 + nu))
        trace = Decimal(xx + yy) / det
        dev = Decimal(xx - yy) / (2 * det)
        shear = Decimal(xy) / (2 * det)
        radius = (dev * dev + shear * shear).sqrt()
        product = Decimal(4 * xx * yy - xy * xy) / (4 * det * det)
        if trace >= 0:
            first = trace / 2 + radius
            second = product / first if first else Decimal(0)
        else:
            second = trace / 2 - radius
            first = product / second

        def density(tr, v1, v2):
            return float(lam * tr * tr / 2 + mu * (v1 * v1 + v2 * v2))

        def stress(tr, x, y, z):
            mean = lam * tr
            return float(mean + 2 * mu * x), float(mean + 2 * mu * y), float(2 * mu * z)

        tp, tn = max(trace, 0), min(trace, 0)
        if second >= 0 or first <= 0:
            full = stress(trace, Decimal(xx) / det, Decimal(yy) / det, shear)
            zero = (0., 0., 0.)
            plus, minus = (full, zero) if second >= 0 else (zero, full)
        else:
            large = (1 + abs(dev) / radius) / 2
            off = shear / (2 * radius)
            small = off * off / large
            x, y = (large, small) if dev >= 0 else (small, large)
            plus = stress(tp, first*x, first*y, first*off)
            minus = stress(tn, second*y, second*x, -second*off)
        return (density(tp, max(first, 0), max(second, 0)),
                density(tn, min(first, 0), min(second, 0)), plus, minus)


def _at2_triangle_response(mesh, cell, u, young, poisson, spectral=False):
    """Independent T3 strain, stress and energy response.

    The isotropic path returns the undegraded plane-stress stress and energy
    density `H`. With `spectral=True`, it returns the undegraded 2D spectral
    densities `positive`/`negative` and split stresses `stress_plus`/
    `stress_minus` (degraded stress is `g * stress_plus + stress_minus`).
    """
    a, b, c = cell
    x0, y0 = mesh.points[a]
    x1, y1 = mesh.points[b]
    x2, y2 = mesh.points[c]
    dx1, dy1 = x1 - x0, y1 - y0
    dx2, dy2 = x2 - x0, y2 - y0
    edges = (dx1, dy1, dx2, dy2, x2 - x1, y2 - y1)
    size = max(map(abs, edges))
    if not (math.isfinite(size) and size >= sys.float_info.min):
        raise OutputError("invalid AT2 triangle geometry in reference mesh")
    if any(v and abs(v / size) < sys.float_info.min for v in edges):
        raise OutputError("AT2 normalized edge projection outside the normal range")
    # All input floats are dyadic. Lift coordinates and displacements to
    # a common integer grid before differencing, then divide once. The
    # grid spacing cancels between numerator and determinant. This retains
    # small extensions even in the presence of a much larger rigid motion.
    ratios = [value.as_integer_ratio() for node in cell
              for value in (*mesh.points[node], *u[node])]
    denominator = max(q for _, q in ratios)
    grid = [p * (denominator // q) for p, q in ratios]
    x_b, y_b, u_b, v_b = (grid[i + 4] - grid[i] for i in range(4))
    x_c, y_c, u_c, v_c = (grid[i + 8] - grid[i] for i in range(4))
    det = x_b * y_c - y_b * x_c
    if not det:
        raise OutputError("degenerate AT2 triangle in reference mesh")
    size_num, size_den = size.as_integer_ratio()
    twice = abs(det) * size_den**2 / (denominator * size_num)**2
    # Keep strain numerators on the integer grid. Even a strain below
    # the smallest binary64 subnormal can give a normal stress after E.
    xx = u_b * y_c - u_c * y_b
    yy = x_b * v_c - x_c * v_b
    xy = x_b * u_c - x_c * u_b + v_b * y_c - v_c * y_b

    def gradients(projections):
        values = tuple(v * denominator / det for v in projections)
        if any(v and abs(g) < sys.float_info.min for v, g in zip(projections, values)):
            raise OutputError("AT2 edge gradient outside the normal floating-point range")
        return values

    if spectral:
        if (not math.isfinite(young) or not young > 0.0
                or not math.isfinite(poisson) or not 0.0 <= poisson < 0.5):
            raise OutputError("invalid material for AT2 spectral diagnostics")
        area_factors = (0.5 * twice, size, size)
        grad_x = gradients((y_b - y_c, y_c, -y_b))
        grad_y = gradients((x_c - x_b, -x_c, x_b))
        positive, negative, stress_plus, stress_minus = _at2_spectral_split(
            young, poisson, xx, yy, xy, det)
        values = (positive, negative, *stress_plus, *stress_minus)
        if (not all(math.isfinite(value) for value in values)
                or positive < 0.0 or negative < 0.0):
            raise OutputError("non-finite AT2 spectral element response")
        return {
            "positive": positive, "negative": negative,
            "stress_plus": stress_plus, "stress_minus": stress_minus,
            "area_factors": area_factors, "grad_x": grad_x, "grad_y": grad_y,
        }

    # Form the plane-stress law directly from the input ratios so
    # the two normal coefficients are not independently rounded.
    e, q = young.as_integer_ratio()
    p, r = poisson.as_integer_ratio()
    normal = q * (r - p) * (r + p) * det
    try:
        sxx = e * r * (r * xx + p * yy) / normal
        syy = e * r * (p * xx + r * yy) / normal
        sxy = e * r * xy / (2 * q * (r + p) * det)
    except OverflowError as exc:
        raise OutputError("AT2 stress outside the floating-point range") from exc
    scale = max(abs(sxx), abs(syy), abs(sxy))
    if scale == 0.0:
        h = 0.0
    else:
        a_n = sxx / scale - poisson * (syy / scale)
        b_n = syy / scale
        c_n = sxy / scale
        shape = (a_n * a_n + (1.0 - poisson * poisson) * b_n * b_n
                 + 2.0 * (1.0 + poisson) * c_n * c_n)
        h = _at2_product(0.5, shape, scale, scale, divisor=young)
    values = (sxx, syy, sxy, h)
    if not all(math.isfinite(value) for value in values):
        raise OutputError("non-finite AT2 element kinematics in reference mesh")
    return {
        "sxx": sxx, "syy": syy, "sxy": sxy, "H": h,
        "area_factors": (0.5 * twice, size, size),
        "grad_x": gradients((y_b - y_c, y_c, -y_b)),
        "grad_y": gradients((x_c - x_b, -x_c, x_b)),
    }


def _at2_free_roundoff(mesh, elements, nodes, axis, u, reaction,
                       materials, degradation, thickness):
    """Probe a virtual translation of one or more free coordinates."""
    direction = -math.copysign(math.inf, reaction)
    bound = 0.0
    for element in elements:
        cell = mesh.cells[element]
        local = {j: list(u[j]) for j in cell}
        material = materials[element]
        base = _at2_triangle_response(mesh, cell, local, *material, spectral=True)
        corners = [k for k, j in enumerate(cell) if j in nodes]
        if len(corners) == 3:
            continue  # The resultant of all three internal forces is zero.
        grad = tuple(math.fsum(base[key][k] for k in corners)
                     for key in ("grad_x", "grad_y"))
        volume = (thickness, *base["area_factors"])
        for k in corners:
            node = cell[k]
            value = u[node][axis]
            if value != 0.0:
                neighbor = math.nextafter(value, direction)
                if not math.isfinite(neighbor):
                    return 0.0
                local[node][axis] = neighbor
        trial = _at2_triangle_response(mesh, cell, local, *material, spectral=True)
        changes = []
        for branch, weight in (("stress_plus", degradation[element]),
                               ("stress_minus", 1.0)):
            for component, slope in ((axis, grad[axis]), (2, grad[1 - axis])):
                delta = trial[branch][component] - base[branch][component]
                changes.append(_at2_product(*volume, slope, weight, delta, 0.75))
        bound += abs(math.fsum(changes))
    return bound


def _at2_close(got, want, label, line, rel=_AT2_REL, scale=0.0, abs_tol=0.0):
    if (not math.isfinite(got) or not math.isfinite(want)
            or not math.isfinite(scale) or not math.isfinite(abs_tol)):
        raise OutputError(f"non-finite {label} in AT2 history: {line!r}")
    size = max(abs(got), abs(want), abs(scale), 1e-300)
    if abs(got - want) > max(rel * size, abs_tol):
        raise OutputError(
            f"inconsistent AT2 {label}: got {got!r}, expected {want!r}: {line!r}")


def parse_at2_output(output, expected_fractions, *, mesh, gc, length, eta,
                     thickness, materials, fixed=None, cracks=(), forces=None,
                     spectral=False, platens=None):
    """Strictly parses the AT2 history prefix and returns `(history, mechanics)`.

    The Blood AT2 path writes `at2_step`, `at2_node` and `at2_element` records
    to stdout before the ordinary plane state. Every step is checked for
    canonical ids, finite canonical numbers, exact expected fraction and node
    and element counts and order, nodal damage bounds, initial crack values at
    one and non-decreasing damage, fixed prescribed kinematics, exact element
    mean degradation from nodal damage, residual bounds, energy non-negativity
    and independent energy oracles from the mesh, material, displacement and
    damage. With `spectral=True`, the energy and stress oracles use the 2D
    plane-stress spectral split (`g psi+ + psi-` and `g sigma+ + sigma-`) and
    each material must satisfy `0 <= nu < 0.5`. `platens` maps 0-based nodes
    to their signed upper-stop displacement `uy`; each candidate must be on
    the spectral path, have no permanent y fix and no y nodal force, and at
    every fraction satisfy the exact complementary conditions `uy_actual <=
    fraction * uy`, `ry <= 0` and `ry == 0` when `uy_actual < fraction * uy`,
    in addition to the reconstructed nodal force check. The remaining stdout
    from `# catory plane:` onward is returned for strict mechanical parsing.
    """
    if not isinstance(spectral, bool):
        raise OutputError(f"invalid AT2 spectral flag: {spectral!r}")
    try:
        expected = tuple(float(value) for value in expected_fractions)
    except (TypeError, ValueError):
        raise OutputError("invalid expected AT2 fractions") from None
    if not expected:
        raise OutputError("AT2 history requires at least one fraction")
    if any(not math.isfinite(value) or value < 0.0 for value in expected):
        raise OutputError("invalid expected AT2 fractions")
    if not isinstance(output, str) or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the plane solver")
    marker = "# catory plane:"
    if output.count(marker) != 1:
        raise OutputError("missing or repeated plane state header after AT2 history")
    index = output.index(marker)
    head = output[:index]
    mechanics = output[index:]
    if not head.endswith("\n"):
        raise OutputError("truncated AT2 history before the plane state")
    lines = head.splitlines()
    if (len(lines) < 3 or lines[0] != _AT2_STEP_HEADER
            or lines[1] != _AT2_NODE_HEADER
            or lines[2] != _AT2_ELEMENT_HEADER):
        raise OutputError("missing or malformed AT2 history header")
    lines = lines[3:]
    node_count = len(mesh.points)
    cell_count = len(mesh.cells)
    if len(materials) != cell_count:
        raise OutputError("AT2 materials must match the mesh element count")
    material_list = []
    for young, poisson in materials:
        if not math.isfinite(young) or not young > 0.0 or not math.isfinite(poisson):
            raise OutputError("invalid material for AT2 diagnostics")
        if spectral:
            if not 0.0 <= poisson < 0.5:
                raise OutputError(
                    "invalid material for AT2 spectral diagnostics: "
                    "poisson must satisfy 0 <= nu < 0.5")
        elif not -1.0 < poisson < 0.5:
            raise OutputError("invalid material for AT2 diagnostics")
        material_list.append((young, poisson))
    if (not math.isfinite(gc) or not gc > 0.0
            or not math.isfinite(length) or not length > 0.0
            or not math.isfinite(eta) or not 0.0 < eta < 1.0
            or not math.isfinite(thickness) or not thickness > 0.0):
        raise OutputError("invalid AT2 parameters for diagnostics")
    crack_set = set()
    for node in cracks:
        if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < node_count:
            raise OutputError(f"invalid AT2 crack node for diagnostics: {node!r}")
        crack_set.add(node)
    prescribed = dict(fixed or {})
    platen_map = {}
    if platens is not None:
        if isinstance(platens, Mapping):
            platen_items = list(platens.items())
        else:
            if isinstance(platens, (str, bytes, set)):
                raise OutputError(
                    "AT2 platens must map 0-based nodes to signed uy values")
            try:
                platen_items = list(platens)
            except TypeError:
                raise OutputError(
                    "AT2 platens must map 0-based nodes to signed uy values") from None
        for entry in platen_items:
            if isinstance(entry, (str, bytes, set)):
                raise OutputError(
                    f"invalid AT2 platen entry for diagnostics: {entry!r}")
            try:
                node, raw = entry
            except (TypeError, ValueError):
                raise OutputError(
                    f"invalid AT2 platen entry for diagnostics: {entry!r}") from None
            if (isinstance(node, bool) or not isinstance(node, int)
                    or not 0 <= node < node_count):
                raise OutputError(
                    f"invalid AT2 platen node for diagnostics: {node!r}")
            if node in platen_map:
                raise OutputError(
                    f"repeated AT2 platen node for diagnostics: {node!r}")
            try:
                if isinstance(raw, (str, bytes, bool)):
                    raise TypeError
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                raise OutputError(
                    f"invalid AT2 platen uy for diagnostics: {raw!r}") from None
            if not math.isfinite(value):
                raise OutputError(
                    f"invalid AT2 platen uy for diagnostics: {raw!r}")
            platen_map[node] = value
    if platen_map:
        if not spectral:
            raise OutputError("AT2 platen requires spectral AT2 diagnostics")
        for node in sorted(platen_map):
            if (node, 1) in prescribed:
                raise OutputError(
                    f"AT2 platen node {node + 1} cannot have a permanent y fix")
    records = []
    previous_damage = [1.0 if node in crack_set else 0.0 for node in range(node_count)]
    position = 0

    def canonical_uint(text, label, line):
        if (len(text) > 20 or not re.fullmatch(r"0|[1-9][0-9]*", text)
                or int(text) >= 1 << 64):
            raise OutputError(f"invalid AT2 {label}: {line!r}")
        return int(text)

    loads = forces or {}
    if platen_map:
        for node in sorted(platen_map):
            if (node, 1) in loads:
                raise OutputError(
                    f"AT2 platen node {node + 1} cannot have a y nodal force")

    def take(what):
        nonlocal position
        if position >= len(lines):
            raise OutputError(f"missing {what} in AT2 history")
        line = lines[position]
        position += 1
        return line

    # The mechanical state may carry the optional dofs summary. The free count
    # excludes permanent fixes only; unilateral platen candidates remain free.
    dofs_seen = False
    for state_line in mechanics.splitlines():
        fields = state_line.split()
        if fields[:2] != ["#", "dofs"]:
            continue
        if dofs_seen or len(fields) != 6 or fields[2] != "total" or fields[4] != "free":
            raise OutputError(f"malformed AT2 dofs line: {state_line!r}")
        total_dofs = canonical_uint(fields[3], "total dofs", state_line)
        free_dofs = canonical_uint(fields[5], "free dofs", state_line)
        expected_total = 2 * node_count
        permanent = len(prescribed)
        if total_dofs != expected_total or free_dofs != expected_total - permanent:
            raise OutputError(
                f"AT2 dofs free count {free_dofs} disagrees with permanent fixes "
                f"({permanent} fixed of {expected_total}): {state_line!r}")
        dofs_seen = True

    incident = None
    for step, want_fraction in enumerate(expected, 1):
        line = take(f"at2_step record for step {step}")
        fields = line.split()
        if len(fields) != 11 or fields[0] != "at2_step":
            raise OutputError(f"unexpected AT2 step record: {line!r}")
        step_id = canonical_uint(fields[1], "step id", line)
        if step_id != step:
            raise OutputError(
                f"AT2 step id {step_id} is out of order, expected {step}: {line!r}")
        fraction = _number(fields[2], line)
        if fraction != want_fraction:
            raise OutputError(
                f"AT2 step reports fraction {fraction!r} instead of "
                f"{want_fraction!r}: {line!r}")
        platen_targets = {}
        for node, raw_target in platen_map.items():
            target = raw_target if fraction == 1.0 else raw_target * fraction
            if (not math.isfinite(target)
                    or (raw_target != 0.0 and fraction != 0.0
                        and abs(target) < sys.float_info.min)):
                raise OutputError(
                    f"step {step} platen target for node {node + 1} is outside "
                    f"the normal floating-point range: {line!r}")
            platen_targets[node] = target
        alternations = canonical_uint(fields[3], "alternation count", line)
        linear_iterations = canonical_uint(fields[4], "linear iteration count", line)
        sweeps = canonical_uint(fields[5], "sweep count", line)
        if not 1 <= alternations <= _AT2_MAX_ALTERNATIONS:
            raise OutputError(f"impossible AT2 alternation count: {line!r}")
        if not 1 <= sweeps <= _AT2_MAX_SWEEPS:
            raise OutputError(f"impossible AT2 sweep count: {line!r}")
        mechanical, damage, elastic, fracture, total = (
            _number(fields[index], line) for index in range(6, 11))
        if (mechanical < 0.0
                or mechanical > _AT2_MECHANICAL_BOUND * (1.0 + 1e-12)):
            raise OutputError(f"invalid AT2 mechanical residual: {line!r}")
        if damage < 0.0 or damage > _AT2_DAMAGE_BOUND * (1.0 + 1e-12):
            raise OutputError(f"invalid AT2 damage residual: {line!r}")
        if elastic < 0.0 or fracture < 0.0 or total < 0.0:
            raise OutputError(f"negative AT2 energy: {line!r}")
        total_scale = max(abs(total), abs(elastic), abs(fracture), 1e-300)
        if abs(total - (elastic + fracture)) > _AT2_TOTAL_REL * total_scale:
            raise OutputError(f"inconsistent AT2 total energy: {line!r}")

        node_records = []
        damage_values = []
        displacement_values = []
        for node in range(node_count):
            line = take(f"at2_node record for step {step} node {node + 1}")
            fields = line.split()
            if len(fields) != 8 or fields[0] != "at2_node":
                raise OutputError(f"unexpected AT2 node record: {line!r}")
            step_field = canonical_uint(fields[1], "node step id", line)
            if step_field != step:
                raise OutputError(f"AT2 node step id out of order: {line!r}")
            node_field = canonical_uint(fields[2], "node id", line)
            if node_field != node + 1:
                raise OutputError(
                    f"AT2 node id {node_field} is out of order, expected "
                    f"{node + 1}: {line!r}")
            damage_value, ux, uy, rx, ry = (
                _number(fields[index], line) for index in range(3, 8))
            if not 0.0 <= damage_value <= 1.0:
                raise OutputError(f"AT2 nodal damage outside [0, 1]: {line!r}")
            previous = previous_damage[node]
            if node in crack_set:
                if damage_value != 1.0:
                    raise OutputError(
                        f"AT2 initial crack node {node + 1} lost full damage: {line!r}")
            elif damage_value < previous:
                raise OutputError(f"AT2 damage decreased at node {node + 1}: {line!r}")
            for axis, value in ((0, ux), (1, uy)):
                if (node, axis) in prescribed:
                    raw = float(prescribed[(node, axis)])
                    want = raw if fraction == 1.0 else raw * fraction
                    _at2_close(value, want, f"prescribed displacement at node "
                               f"{node + 1} axis {'xy'[axis]}", line, rel=_AT2_KIN_REL)
            if node in platen_targets:
                target = platen_targets[node]
                if uy > target:
                    raise OutputError(
                        f"step {step} platen node {node + 1} exceeds upper stop: "
                        f"uy {uy!r} > {target!r}: {line!r}")
                if ry > 0.0:
                    raise OutputError(
                        f"step {step} platen node {node + 1} has positive reaction "
                        f"ry {ry!r}: {line!r}")
                if uy < target and ry != 0.0:
                    raise OutputError(
                        f"step {step} separated platen node {node + 1} has nonzero "
                        f"reaction ry {ry!r}: {line!r}")
            node_records.append(At2NodeRecord(
                node=node, damage=damage_value, ux_m=ux, uy_m=uy,
                rx_N=rx, ry_N=ry))
            damage_values.append(damage_value)
            displacement_values.append((ux, uy))

        element_records = []
        mean_g_values = []
        for element in range(cell_count):
            line = take(
                f"at2_element record for step {step} element {element + 1}")
            fields = line.split()
            if len(fields) != 4 or fields[0] != "at2_element":
                raise OutputError(f"unexpected AT2 element record: {line!r}")
            step_field = canonical_uint(fields[1], "element step id", line)
            if step_field != step:
                raise OutputError(f"AT2 element step id out of order: {line!r}")
            element_field = canonical_uint(fields[2], "element id", line)
            if element_field != element + 1:
                raise OutputError(
                    f"AT2 element id {element_field} is out of order, expected "
                    f"{element + 1}: {line!r}")
            mean_g = _number(fields[3], line)
            if not mean_g > 0.0 or mean_g > 1.0 + 64.0 * sys.float_info.epsilon:
                raise OutputError(f"AT2 mean degradation outside (0, 1]: {line!r}")
            cell = mesh.cells[element]
            expected_mean_g = _at2_mean_g_value(
                damage_values[cell[0]], damage_values[cell[1]],
                damage_values[cell[2]], eta)
            _at2_close(mean_g, expected_mean_g,
                       f"element {element + 1} mean degradation", line,
                       rel=_AT2_HISTORY_REL)
            element_records.append(At2ElementRecord(
                element=element, mean_g=mean_g))
            mean_g_values.append(mean_g)

        elastic_terms = []
        fracture_terms = []
        # Recover nodal forces directly from the stress integral at each
        # accepted step, including the steps before the final state.
        internal = [[[], []] for _ in range(node_count)]
        rounding = [[0.0, 0.0] for _ in range(node_count)]
        for element, cell in enumerate(mesh.cells):
            young, poisson = material_list[element]
            response = _at2_triangle_response(
                mesh, cell, displacement_values, young, poisson,
                spectral=spectral)
            d0 = damage_values[cell[0]]
            d1 = damage_values[cell[1]]
            d2 = damage_values[cell[2]]
            g_value = mean_g_values[element]
            grad_x = math.fsum((response["grad_x"][1] * (d1 - d0),
                                response["grad_x"][2] * (d2 - d0)))
            grad_y = math.fsum((response["grad_y"][1] * (d1 - d0),
                                response["grad_y"][2] * (d2 - d0)))
            volume = (thickness, *response["area_factors"])
            # Cancellation in a normal stress involves the Poisson term
            # from the other normal component. It vanishes when nu is zero.
            # Include the rounding factor before restoring the exponent.
            # The unscaled Poisson contribution need not fit in binary64.
            ulps = 128 * sys.float_info.epsilon
            if spectral:
                positive = response["positive"]
                negative = response["negative"]
                stress_plus = response["stress_plus"]
                stress_minus = response["stress_minus"]
                sx = math.fsum((g_value * stress_plus[0], stress_minus[0]))
                sy = math.fsum((g_value * stress_plus[1], stress_minus[1]))
                tau = math.fsum((g_value * stress_plus[2], stress_minus[2]))
                if not all(math.isfinite(value) for value in (sx, sy, tau)):
                    raise OutputError("non-finite AT2 spectral stress")
                sx_part = math.fsum((abs(g_value * stress_plus[0]),
                                     abs(stress_minus[0])))
                sy_part = math.fsum((abs(g_value * stress_plus[1]),
                                     abs(stress_minus[1])))
                tau_part = math.fsum((abs(g_value * stress_plus[2]),
                                      abs(stress_minus[2])))
                # Bound cancellation using the two parts of this component.
                # An unrelated large normal stress must not hide a small one.
            else:
                sx, sy, tau = (
                    g_value * response[key] for key in ("sxx", "syy", "sxy"))
                coupled = abs(poisson) / (1 - poisson * poisson)
            for node, gx, gy in zip(cell, response["grad_x"], response["grad_y"]):
                if spectral:
                    rounding[node][0] += (
                        abs(_at2_product(*volume, sx_part, gx, ulps))
                        + abs(_at2_product(*volume, tau_part, gy, ulps)))
                    rounding[node][1] += (
                        abs(_at2_product(*volume, sy_part, gy, ulps))
                        + abs(_at2_product(*volume, tau_part, gx, ulps)))
                else:
                    rounding[node][0] += abs(
                        _at2_product(*volume, sy, gx, coupled, ulps))
                    rounding[node][1] += abs(
                        _at2_product(*volume, sx, gy, coupled, ulps))
                internal[node][0].extend((_at2_product(*volume, sx, gx),
                                          _at2_product(*volume, tau, gy)))
                internal[node][1].extend((_at2_product(*volume, tau, gx),
                                          _at2_product(*volume, sy, gy)))
            fracture_element = math.fsum(
                [_at2_product(*volume, gc, v, v, 1 / 24, divisor=length)
                 for v in (d0 + d1 + d2, d0, d1, d2)]
                + [_at2_product(*volume, 0.5, gc, length, v, v)
                   for v in (grad_x, grad_y)])
            if spectral:
                elastic_element = math.fsum((
                    _at2_product(*volume, g_value, positive),
                    _at2_product(*volume, negative)))
            else:
                elastic_element = _at2_product(*volume, g_value, response["H"])
            if (not math.isfinite(fracture_element)
                    or not math.isfinite(elastic_element)
                    or fracture_element < 0.0 or elastic_element < 0.0):
                raise OutputError("non-finite AT2 reference energy")
            elastic_terms.append(elastic_element)
            fracture_terms.append(fracture_element)
        free_rows = [{}, {}]
        probes = [set(), set()]
        unresolved_node = None
        for node, record in enumerate(node_records):
            for axis, reaction in enumerate((record.rx_N, record.ry_N)):
                terms = internal[node][axis]
                terms.append(-fraction * loads.get((node, axis), 0.0))
                try:
                    expected_force = math.fsum(terms)
                    # Apply the relative tolerance before summing magnitudes
                    # so cancelling large forces retain a finite bound.
                    force_tol = math.fsum(_AT2_REL * abs(t) for t in terms)
                except (OverflowError, ValueError) as exc:
                    raise OutputError("AT2 nodal force outside floating-point range") from exc
                force_tol += rounding[node][axis]
                platen_y = axis == 1 and node in platen_targets and record.uy_m == platen_targets[node]
                if (node, axis) not in prescribed and not platen_y:
                    # Opposing spectral branches can balance to within the
                    # mechanical solve tolerance rather than machine epsilon.
                    # Keep the independent reaction reconstruction stricter.
                    free_tol = force_tol
                    if spectral:
                        free_tol += rounding[node][axis] * (_AT2_MECHANICAL_BOUND / ulps)
                        free_rows[axis][node] = (reaction, free_tol)
                        if abs(reaction) > free_tol:
                            applied = fraction * loads.get((node, axis), 0.0)
                            if applied and abs(reaction) >= abs(applied):
                                unresolved_node = node
                            probes[axis].add(node)
                            if incident is None:
                                incident = [[] for _ in range(node_count)]
                                for e, triangle in enumerate(mesh.cells):
                                    for j in triangle:
                                        incident[j].append(e)
                            free_tol += _at2_free_roundoff(
                                mesh, incident[node], {node}, axis, displacement_values,
                                reaction, material_list, mean_g_values, thickness)
                    _at2_close(reaction, 0.0, f"step {step} free force at node {node + 1}",
                               line, abs_tol=free_tol)
                _at2_close(reaction, expected_force,
                           f"step {step} node {node + 1} reaction {'xy'[axis]}",
                           line, abs_tol=force_tol)
        # A one-node perturbation may excite stiff shear that cancels
        # when connected free nodes move together. Check the resultant
        # independently for each such component, excluding fixed rows.
        for axis, pending in enumerate(probes):
            rows = free_rows[axis]
            while pending:
                stack = [pending.pop()]
                group = set(stack)
                elements = set()
                while stack:
                    for e in incident[stack.pop()]:
                        if e in elements:
                            continue
                        elements.add(e)
                        for j in mesh.cells[e]:
                            if j in rows and j not in group:
                                group.add(j)
                                stack.append(j)
                pending.difference_update(group)
                if len(group) < 2:
                    continue
                resultant = math.fsum(rows[j][0] for j in group)
                tolerance = math.fsum(rows[j][1] for j in group)
                if abs(resultant) > tolerance:
                    tolerance += _at2_free_roundoff(
                        mesh, elements, group, axis, displacement_values, resultant,
                        material_list, mean_g_values, thickness)
                    _at2_close(resultant, 0., f"step {step} free resultant {'xy'[axis]}",
                               line, abs_tol=tolerance)
        if unresolved_node is not None:
            raise OutputError(
                f"step {step} free force at node {unresolved_node + 1} "
                "does not resolve the applied nodal load")
        elastic_ref = math.fsum(elastic_terms)
        fracture_ref = math.fsum(fracture_terms)
        _at2_close(elastic, elastic_ref, "elastic energy", line,
                   rel=_AT2_ENERGY_REL,
                   scale=math.fsum(abs(term) for term in elastic_terms))
        _at2_close(fracture, fracture_ref, "fracture energy", line,
                   rel=_AT2_ENERGY_REL,
                   scale=math.fsum(abs(term) for term in fracture_terms))

        records.append(At2FractionRecord(
            fraction=fraction, step=step, alternations=alternations,
            linear_iterations=linear_iterations, sweeps=sweeps,
            mechanical_residual=mechanical, damage_residual=damage,
            elastic_energy_J=elastic, fracture_energy_J=fracture,
            total_energy_J=total, nodes=tuple(node_records),
            elements=tuple(element_records)))
        previous_damage = damage_values

    if position != len(lines):
        raise OutputError(f"unexpected extra AT2 history line: {lines[position]!r}")
    if any(not line.strip() for line in mechanics.splitlines()):
        raise OutputError("blank line in plane solver output")
    return tuple(records), mechanics


def verify_at2_final(result, final, mesh, materials, spectral=False, *, platens=()):
    """Checks the final AT2 records against the solved mechanical stdout state."""
    if not isinstance(spectral, bool):
        raise OutputError(f"invalid AT2 spectral flag: {spectral!r}")
    node_count = len(mesh.points)
    cell_count = len(mesh.cells)
    if (len(result.displacement) != node_count
            or len(result.reaction) != node_count
            or len(result.stress) != cell_count
            or len(result.von_mises) != cell_count):
        raise OutputError("AT2 mechanical state dimensions do not match the mesh")
    if len(final.nodes) != node_count or len(final.elements) != cell_count:
        raise OutputError("AT2 final record dimensions do not match the mesh")
    for node, record in enumerate(final.nodes):
        # Both records serialize the same state. One ulp can change an
        # active constraint into penetration or a loaded open gap.
        if node in platens and (result.displacement[node][1] != record.uy_m
                                or result.reaction[node][1] != record.ry_N):
            raise OutputError(f"final platen node {node + 1} disagrees with AT2 history")
        for got, want, label in (
                (result.displacement[node][0], record.ux_m, "ux_m"),
                (result.displacement[node][1], record.uy_m, "uy_m"),
                (result.reaction[node][0], record.rx_N, "rx_N"),
                (result.reaction[node][1], record.ry_N, "ry_N")):
            _at2_close(got, want, f"final node {node + 1} {label}",
                       f"node {node + 1}", rel=_AT2_FINAL_REL)
    expected_stress = []
    spectral_tolerances = []
    for element, cell in enumerate(mesh.cells):
        young, poisson = materials[element]
        response = _at2_triangle_response(
            mesh, cell, result.displacement, young, poisson,
            spectral=spectral)
        g_value = final.elements[element].mean_g
        if spectral:
            stress_plus = response["stress_plus"]
            stress_minus = response["stress_minus"]
            sxx = math.fsum((g_value * stress_plus[0], stress_minus[0]))
            syy = math.fsum((g_value * stress_plus[1], stress_minus[1]))
            sxy = math.fsum((g_value * stress_plus[2], stress_minus[2]))
            if not all(math.isfinite(value) for value in (sxx, syy, sxy)):
                raise OutputError("non-finite AT2 spectral final stress")
            ulps = 128 * sys.float_info.epsilon
            spectral_tolerances.append(tuple(
                ulps * abs(g_value * pos) + ulps * abs(neg)
                for pos, neg in zip(stress_plus, stress_minus)))
        else:
            sxx = g_value * response["sxx"]
            syy = g_value * response["syy"]
            sxy = g_value * response["sxy"]
        scale = max(abs(sxx), abs(syy), abs(sxy))
        if scale == 0.0:
            vm = 0.0
        else:
            a = sxx / scale
            b = syy / scale
            c = sxy / scale
            vm = scale * math.sqrt(a * a - a * b + b * b + 3.0 * c * c)
        expected_stress.append((sxx, syy, sxy, vm))
    stress_scale = max(
        [abs(component) for row in expected_stress for component in row[:3]]
        + [abs(row[3]) for row in expected_stress]
        + [1e-300])
    for element, row in enumerate(expected_stress):
        expected = row[:3]
        vm_expected = row[3]
        got = result.stress[element]
        if len(got) != 3:
            raise OutputError("AT2 final stress does not have three components")
        tol = spectral_tolerances[element] if spectral else (0., 0., 0.)
        for value, want, label, allowance in zip(
                got, expected, ("sxx_Pa", "syy_Pa", "sxy_Pa"), tol):
            _at2_close(value, want, f"final element {element + 1} {label}",
                       f"element {element + 1}", rel=_AT2_REL,
                       scale=0. if spectral else stress_scale, abs_tol=allowance)
        _at2_close(result.von_mises[element], vm_expected,
                   f"final element {element + 1} von_mises_Pa",
                   f"element {element + 1}", rel=_AT2_REL,
                   scale=0. if spectral else stress_scale, abs_tol=2 * sum(tol))



def parse_solid_fraction_history(stderr, expected_fractions, *, hyperelastic,
                                 auxetic=False):
    """Strictly parses per-fraction diagnostics from the solid solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a hyperelastic model without
    `fractions`, empty for a linear model without `fractions`). A hyperelastic
    fraction requires a Newton trace starting at iteration zero, a summary
    with the three reaction resultants and the matching
    `hyperelastic energy_J ... min_J ... max_J ...` state line immediately
    after. Energy must be non-negative unless the material is auxetic.
    Determinants must be positive and ordered,
    and a zero fraction must be exactly the stress-free state. Linear
    fractions accept only a summary with zero Newton iterations. Repeated
    fraction values keep separate records. Any missing, extra, reordered,
    malformed, non-finite or underflowed diagnostic raises OutputError.
    """
    expected = tuple(float(value) for value in expected_fractions)
    records = []
    next_iteration = 0
    last_residual = None
    summary_index = 0
    pending = None

    def check_current_fraction(value, line):
        if summary_index >= len(expected):
            raise OutputError(f"unexpected fraction diagnostic: {line!r}")
        want = expected[summary_index]
        if value != want:
            raise OutputError(
                f"fraction diagnostic reports {value!r} instead of {want!r}: {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in solid fraction diagnostics: {line!r}")
        if (pending is None and next_iteration == 0
                and summary_index == len(expected) and _TIMING_RE.match(line)):
            continue
        state = _SOLID_HYPER_STATE_RE.match(line)
        trace = None if state else _ITERATION_RE.match(line)
        hyper_summary = None
        linear_summary = None
        if state is None and trace is None:
            hyper_summary = _SOLID_HYPER_SUMMARY_RE.match(line)
            if hyper_summary is None:
                linear_summary = _SOLID_LINEAR_SUMMARY_RE.match(line)
        if state is not None:
            if not hyperelastic:
                raise OutputError(f"unexpected solid hyperelastic diagnostic: {line!r}")
            if pending is None:
                raise OutputError(
                    f"unexpected hyperelastic diagnostic without a fraction summary: {line!r}")
            state_fraction = _number(state.group(1), line)
            if state_fraction != pending["fraction"]:
                raise OutputError(
                    f"hyperelastic diagnostic reports fraction {state_fraction!r} "
                    f"instead of {pending['fraction']!r}: {line!r}")
            energy, min_j, max_j = (
                _number(state.group(index), line) for index in range(2, 5))
            if (energy < 0.0 and not auxetic) or min_j <= 0.0 or min_j > max_j:
                raise OutputError(f"invalid solid hyperelastic state: {line!r}")
            if pending["fraction"] == 0.0:
                if (pending["newton_iterations"] != 0
                        or pending["accepted_residual_norm"] != 0.0
                        or pending["sum_rx_N"] != 0.0
                        or pending["sum_ry_N"] != 0.0
                        or pending["sum_rz_N"] != 0.0
                        or energy != 0.0 or min_j != 1.0 or max_j != 1.0):
                    raise OutputError(
                        f"zero fraction must report the stress-free state: {line!r}")
            records.append(SolidHyperelasticFractionRecord(
                **pending, energy_J=energy, min_J=min_j, max_J=max_j))
            pending = None
            continue
        if pending is not None:
            raise OutputError(
                f"missing solid hyperelastic state for fraction "
                f"{pending['fraction']!r}: {line!r}")
        if trace is not None:
            if not hyperelastic:
                raise OutputError(
                    f"unexpected Newton trace for linear solid model: {line!r}")
            fraction = _number(trace.group(1), line)
            check_current_fraction(fraction, line)
            try:
                iterations = int(trace.group(2))
            except ValueError:
                raise OutputError(f"invalid iteration count: {line!r}") from None
            residual = _number(trace.group(3), line)
            if iterations > 50 or residual < 0.0:
                raise OutputError(f"impossible Newton diagnostic: {line!r}")
            if iterations != next_iteration:
                raise OutputError(f"expected iteration {next_iteration}: {line!r}")
            next_iteration += 1
            last_residual = residual
            continue
        if hyper_summary is not None:
            if not hyperelastic:
                raise OutputError(
                    f"unexpected solid hyperelastic summary for linear model: {line!r}")
            match = hyper_summary
            fraction = _number(match.group(1), line)
            if not math.isfinite(fraction):
                raise OutputError(f"non-finite fraction in diagnostic: {line!r}")
            check_current_fraction(fraction, line)
            try:
                iterations = int(match.group(2))
            except ValueError:
                raise OutputError(f"invalid iteration count: {line!r}") from None
            residual = _number(match.group(3), line)
            if iterations > 50 or residual < 0.0:
                raise OutputError(f"impossible Newton diagnostic: {line!r}")
            if not next_iteration:
                raise OutputError(f"missing Newton trace for hyperelastic model: {line!r}")
            if iterations != next_iteration - 1:
                raise OutputError(f"inconsistent iteration count: {line!r}")
            if last_residual is not None and last_residual != residual:
                raise OutputError(f"inconsistent accepted residual: {line!r}")
            pending = {
                "fraction": fraction,
                "newton_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(match.group(4), line),
                "sum_ry_N": _number(match.group(5), line),
                "sum_rz_N": _number(match.group(6), line),
            }
            summary_index += 1
            next_iteration = 0
            last_residual = None
            continue
        if linear_summary is None:
            raise OutputError(f"unexpected line in solid fraction diagnostics: {line!r}")
        if hyperelastic:
            raise OutputError(
                f"missing reaction resultants in solid hyperelastic summary: {line!r}")
        fraction = _number(linear_summary.group(1), line)
        check_current_fraction(fraction, line)
        try:
            iterations = int(linear_summary.group(2))
        except ValueError:
            raise OutputError(f"invalid iteration count: {line!r}") from None
        residual = _number(linear_summary.group(3), line)
        if iterations != 0 or residual < 0.0:
            raise OutputError(f"impossible Newton diagnostic: {line!r}")
        records.append(SolidFractionRecord(
            fraction=fraction, newton_iterations=iterations,
            accepted_residual_norm=residual))
        summary_index += 1
        next_iteration = 0
        last_residual = None

    if pending is not None:
        raise OutputError(
            f"missing solid hyperelastic state for fraction {pending['fraction']!r}")
    if summary_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} solid fraction diagnostics, read {summary_index}")
    return tuple(records)


def parse_friction_history(stderr, expected_fractions, frictions, *,
                           displacement=None, expected_final_reactions=None):
    """Strictly parses nodal friction diagnostics from the plane solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a friction model without `fractions`),
    repeated values included. `frictions` is the ordered declaration sequence
    of `(node, gap_M, mu)` with 0-based node indices. Every step requires the
    node lines in declaration order, then the contact summary, then the
    friction summary. Missing, extra, reordered, malformed, non-finite or
    underflowed lines, wrong fractions, step numbers or node ids, statuses or
    signs outside the Coulomb conditions, inconsistent counts, node and
    cumulative dissipation, or a final clearance disagreeing with the solved
    displacement raise OutputError. When provided, `displacement` is the final
    stdout displacement and `expected_final_reactions` is `(sum_rx, sum_fy,
    scale)` recomputed from the final stdout support reactions.
    """
    expected = tuple(float(value) for value in expected_fractions)
    specs = tuple((int(node), float(gap), float(mu))
                  for node, gap, mu in frictions)
    if not specs:
        raise OutputError("friction diagnostics require at least one friction node")
    records = []
    step_index = 0
    node_index = 0
    partial_nodes = []
    contact = None
    cumulative_previous = 0.0
    max_active = 64 + 4 * len(specs)

    def check_step(line, fraction_text, step_text):
        if step_index >= len(expected):
            raise OutputError(f"unexpected friction diagnostic: {line!r}")
        fraction = _number(fraction_text, line)
        want = expected[step_index]
        if fraction != want:
            raise OutputError(
                f"friction diagnostic reports fraction {fraction!r} instead of {want!r}: {line!r}")
        step = int(step_text)
        if step != step_index + 1:
            raise OutputError(
                f"friction diagnostic reports step {step} instead of {step_index + 1}: {line!r}")
        return fraction, step

    def close(got, want, label, line):
        scale = max(abs(got), abs(want), 1e-300)
        if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * scale:
            raise OutputError(
                f"inconsistent friction {label} ({got!r} instead of {want!r}): {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in friction diagnostics: {line!r}")
        if _TIMING_RE.match(line):
            if partial_nodes or contact is not None:
                raise OutputError(f"timing line inside a friction step: {line!r}")
            continue
        node_match = _FRICTION_NODE_RE.match(line)
        if node_match:
            if contact is not None:
                raise OutputError(f"friction node line after the contact summary: {line!r}")
            if node_index >= len(specs):
                raise OutputError(f"extra friction node line for step {step_index + 1}: {line!r}")
            check_step(line, node_match.group(1), node_match.group(2))
            node_id = int(node_match.group(3))
            spec_node, gap, mu = specs[node_index]
            if node_id != spec_node + 1:
                raise OutputError(
                    f"friction diagnostic reports node {node_id} instead of {spec_node + 1}: {line!r}")
            status = node_match.group(4)
            if status not in _FRICTION_STATUSES:
                raise OutputError(f"unknown friction status in solver output: {line!r}")
            normal, tangential, clearance, slip, dissipation = (
                _number(node_match.group(index), line) for index in range(5, 10))
            tolerance = _number(node_match.group(10), line)
            if (tolerance < 0.0 or clearance < -tolerance
                    or (status != "open" and clearance > tolerance)):
                raise OutputError(f"clearance incompatible with contact status: {line!r}")
            if normal < 0.0:
                raise OutputError(f"negative normal contact reaction: {line!r}")
            if status == "open":
                if (normal != 0.0 or tangential != 0.0
                        or slip != 0.0 or dissipation != 0.0):
                    raise OutputError(f"open contact with non-zero force, slip or dissipation: {line!r}")
            elif status == "stick":
                if slip != 0.0 or dissipation != 0.0:
                    raise OutputError(f"sticking contact with non-zero slip or dissipation: {line!r}")
                limit = mu * normal
                if abs(tangential) > limit + _FRICTION_REL * max(
                        abs(tangential), limit, 1e-300):
                    raise OutputError(f"sticking force outside the Coulomb cone: {line!r}")
            else:
                direction = 1 if status == "slip_pos" else -1
                if direction * slip <= 0.0:
                    raise OutputError(f"sliding direction disagrees with increment: {line!r}")
                close(tangential, -direction * mu * normal,
                      f"sliding force of node {spec_node + 1}", line)
            if dissipation < 0.0:
                raise OutputError(f"negative node friction dissipation: {line!r}")
            raw = -tangential * slip
            close(dissipation, raw, f"dissipation of node {spec_node + 1}", line)
            partial_nodes.append(FrictionNodeRecord(
                node=spec_node, status=status, normal_N=normal,
                tangential_N=tangential, clearance_M=clearance,
                slip_M=slip, dissipation_J=dissipation))
            node_index += 1
            continue
        contact_match = _FRICTION_CONTACT_RE.match(line)
        if contact_match:
            if contact is not None:
                raise OutputError(f"repeated contact summary in friction diagnostics: {line!r}")
            if node_index != len(specs):
                raise OutputError(f"contact summary before all friction node lines: {line!r}")
            check_step(line, contact_match.group(1), contact_match.group(2))
            iterations = int(contact_match.group(3))
            if not 1 <= iterations <= max_active:
                raise OutputError(f"impossible active-set iteration count: {line!r}")
            residual = _number(contact_match.group(4), line)
            if residual < 0.0:
                raise OutputError(f"negative contact residual norm: {line!r}")
            contact = {
                "active_set_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(contact_match.group(5), line),
                "sum_fy_N": _number(contact_match.group(6), line),
            }
            continue
        summary_match = _FRICTION_SUMMARY_RE.match(line)
        if summary_match:
            if contact is None:
                raise OutputError(f"friction summary without contact summary: {line!r}")
            check_step(line, summary_match.group(1), summary_match.group(2))
            active, open_count, stick, slip_count = (
                int(summary_match.group(index)) for index in range(3, 7))
            dissipation, cumulative, max_penetration, max_slip = (
                _number(summary_match.group(index), line) for index in range(7, 11))
            statuses = [record.status for record in partial_nodes]
            if (active + open_count != len(specs)
                    or stick + slip_count != active
                    or open_count != statuses.count("open")
                    or stick != statuses.count("stick")
                    or slip_count != sum(status in ("slip_pos", "slip_neg")
                                         for status in statuses)
                    or active != len(specs) - open_count):
                raise OutputError(f"inconsistent friction status counts: {line!r}")
            if dissipation < 0.0 or cumulative < 0.0:
                raise OutputError(f"negative dissipation in friction summary: {line!r}")
            if max_penetration < 0.0 or max_slip < 0.0:
                raise OutputError(f"negative maximum penetration or slip: {line!r}")
            node_dissipation = 0.0
            node_penetration = 0.0
            node_slip = 0.0
            for record in partial_nodes:
                node_dissipation += record.dissipation_J
                if record.clearance_M < 0.0:
                    node_penetration = max(node_penetration, -record.clearance_M)
                node_slip = max(node_slip, abs(record.slip_M))
            close(dissipation, node_dissipation, "step dissipation", line)
            close(cumulative, cumulative_previous + dissipation,
                  "cumulative dissipation", line)
            close(max_penetration, node_penetration, "maximum penetration", line)
            close(max_slip, node_slip, "maximum slip", line)
            if step_index == len(expected) - 1 and displacement is not None:
                for record, (node, gap, _) in zip(partial_nodes, specs):
                    if node >= len(displacement):
                        raise OutputError(
                            f"friction diagnostic names node {node + 1} outside the mesh: {line!r}")
                    expected_clearance = gap + displacement[node][1]
                    close(record.clearance_M, expected_clearance,
                          f"clearance of node {node + 1}", line)
            fraction = expected[step_index]
            records.append(FrictionFractionRecord(
                fraction=fraction, step=step_index + 1,
                active=active, open=open_count, stick=stick, slip=slip_count,
                dissipation_J=dissipation,
                cumulative_dissipation_J=cumulative,
                max_penetration_M=max_penetration, max_slip_M=max_slip,
                nodes=tuple(partial_nodes), **contact))
            cumulative_previous = cumulative
            step_index += 1
            node_index = 0
            partial_nodes = []
            contact = None
            continue
        raise OutputError(f"unexpected line in friction diagnostics: {line!r}")

    if contact is not None or partial_nodes:
        raise OutputError("incomplete friction diagnostic for the last fraction")
    if step_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} friction steps, read {step_index}")
    if expected_final_reactions is not None and records:
        want_rx, want_fy, scale = expected_final_reactions
        scale = max(abs(want_rx), abs(want_fy), abs(scale), 1e-300)
        last = records[-1]
        if (abs(last.sum_rx_N - want_rx) > _FRICTION_REL * scale
                or abs(last.sum_fy_N - want_fy) > _FRICTION_REL * scale):
            raise OutputError(
                "final friction reaction resultants disagree with the solved reactions: "
                f"got ({last.sum_rx_N!r}, {last.sum_fy_N!r}) instead of "
                f"({want_rx!r}, {want_fy!r})")
    return tuple(records)


def parse_solid_friction_history(
        stderr, expected_fractions, frictions, *, displacement=None,
        expected_final_reactions=None, expected_final_balance=None):
    """Strictly parses 3D nodal friction diagnostics from the solid solver stderr.

    `expected_fractions` is the ordered sequence of fractions the model asks
    the solver to report (one `1.0` for a friction model without `fractions`),
    repeated values included. `frictions` is the ordered declaration sequence
    of `(node, gap_M, mu)` with 0-based node indices. Every step requires the
    node lines in declaration order, then the contact summary, then the
    friction summary. Missing, extra, reordered, malformed, non-finite or
    underflowed lines, wrong fractions, step numbers or node ids, statuses,
    Euclidean tangential and slip norms, Coulomb disk and vector opposition
    laws, dissipation signs, counts, node and cumulative dissipation, maximum
    penetration and slip, or a final clearance disagreeing with the solved
    displacement raise OutputError. When provided, `displacement` is the final
    stdout displacement, `expected_final_reactions` is `(sum_rx, sum_ry,
    sum_rz, scale)` recomputed from the final stdout support reactions and
    `expected_final_balance` maps each summary balance field to `(value,
    scale)`.
    """
    expected = tuple(float(value) for value in expected_fractions)
    specs = tuple((int(node), float(gap), float(mu))
                  for node, gap, mu in frictions)
    if not specs:
        raise OutputError("friction diagnostics require at least one friction node")
    records = []
    step_index = 0
    node_index = 0
    partial_nodes = []
    contact = None
    cumulative_previous = 0.0
    max_active = 64 + 6 * len(specs)

    def check_step(line, fraction_text, step_text):
        if step_index >= len(expected):
            raise OutputError(f"unexpected friction diagnostic: {line!r}")
        fraction = _number(fraction_text, line)
        want = expected[step_index]
        if fraction != want:
            raise OutputError(
                f"friction diagnostic reports fraction {fraction!r} instead of {want!r}: {line!r}")
        step = int(step_text)
        if step != step_index + 1:
            raise OutputError(
                f"friction diagnostic reports step {step} instead of {step_index + 1}: {line!r}")
        return fraction, step

    def close(got, want, label, line, scale=None):
        size = max(abs(got), abs(want),
                   1e-300 if scale is None else abs(scale))
        if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * size:
            raise OutputError(
                f"inconsistent friction {label} ({got!r} instead of {want!r}): {line!r}")

    for line in stderr.splitlines():
        if not line.strip():
            raise OutputError(f"blank line in 3D friction diagnostics: {line!r}")
        if _TIMING_RE.match(line):
            if partial_nodes or contact is not None:
                raise OutputError(f"timing line inside a 3D friction step: {line!r}")
            continue
        node_match = _SOLID_FRICTION_NODE_RE.match(line)
        if node_match:
            if contact is not None:
                raise OutputError(f"friction node line after the contact summary: {line!r}")
            if node_index >= len(specs):
                raise OutputError(f"extra friction node line for step {step_index + 1}: {line!r}")
            check_step(line, node_match.group(1), node_match.group(2))
            node_id = int(node_match.group(3))
            spec_node, gap, mu = specs[node_index]
            if node_id != spec_node + 1:
                raise OutputError(
                    f"friction diagnostic reports node {node_id} instead of {spec_node + 1}: {line!r}")
            status = node_match.group(4)
            if status not in _SOLID_FRICTION_STATUSES:
                raise OutputError(f"unknown 3D friction status in solver output: {line!r}")
            values = [_number(node_match.group(index), line)
                      for index in range(5, 17)]
            (normal, tx, ty, tangential, clearance, slip_x, slip_y, slip,
             dissipation, clearance_tol, tangential_tol, force_tol) = values
            if clearance_tol < 0.0 or tangential_tol < 0.0 or force_tol < 0.0:
                raise OutputError(f"negative friction tolerance: {line!r}")
            if (clearance < -clearance_tol
                    or (status != "open" and abs(clearance) > clearance_tol)):
                raise OutputError(f"clearance incompatible with 3D contact status: {line!r}")
            if normal < 0.0:
                raise OutputError(f"negative normal contact reaction: {line!r}")
            tangent_norm = math.hypot(tx, ty)
            slip_norm = math.hypot(slip_x, slip_y)
            close(tangential, tangent_norm, "tangential norm", line)
            close(slip, slip_norm, "slip norm", line)
            force_scale = max(abs(normal), mu * max(normal, 0.0),
                              abs(tangential), abs(tx), abs(ty), 1e-300)
            if status == "open":
                if (normal != 0.0 or tx != 0.0 or ty != 0.0
                        or tangential != 0.0 or slip_x != 0.0
                        or slip_y != 0.0 or slip != 0.0
                        or dissipation != 0.0):
                    raise OutputError(
                        f"open 3D contact with non-zero force, slip or dissipation: {line!r}")
            elif status == "stick":
                if (slip_x != 0.0 or slip_y != 0.0 or slip != 0.0
                        or dissipation != 0.0):
                    raise OutputError(
                        f"sticking 3D contact with non-zero slip or dissipation: {line!r}")
                limit = mu * normal
                if tangential > limit + _FRICTION_REL * max(
                        abs(tangential), limit, abs(normal), 1e-300):
                    raise OutputError(
                        f"sticking 3D force outside the Euclidean Coulomb disk: {line!r}")
            else:
                if slip <= 0.0:
                    raise OutputError(
                        f"sliding 3D contact with non-positive slip magnitude: {line!r}")
                dir_x, dir_y = slip_x / slip, slip_y / slip
                close(tx, -mu * normal * dir_x,
                      f"vector opposition of node {spec_node + 1} x", line,
                      force_scale)
                close(ty, -mu * normal * dir_y,
                      f"vector opposition of node {spec_node + 1} y", line,
                      force_scale)
            if dissipation < 0.0:
                raise OutputError(f"negative 3D node friction dissipation: {line!r}")
            raw = -(tx * slip_x + ty * slip_y)
            close(dissipation, raw, f"dissipation of node {spec_node + 1}", line)
            partial_nodes.append(SolidFrictionNodeRecord(
                node=spec_node, status=status, normal_N=normal,
                tangential_x_N=tx, tangential_y_N=ty, tangential_N=tangential,
                clearance_M=clearance, slip_x_M=slip_x, slip_y_M=slip_y,
                slip_M=slip, dissipation_J=dissipation,
                clearance_tol_M=clearance_tol,
                tangential_tol_M=tangential_tol, force_tol_N=force_tol))
            node_index += 1
            continue
        contact_match = _SOLID_CONTACT_RE.match(line)
        if contact_match:
            if contact is not None:
                raise OutputError(f"repeated contact summary in 3D friction diagnostics: {line!r}")
            if node_index != len(specs):
                raise OutputError(f"contact summary before all friction node lines: {line!r}")
            check_step(line, contact_match.group(1), contact_match.group(2))
            iterations = int(contact_match.group(3))
            if not 1 <= iterations <= max_active:
                raise OutputError(f"impossible 3D active-set iteration count: {line!r}")
            residual = _number(contact_match.group(4), line)
            if residual < 0.0:
                raise OutputError(f"negative 3D contact residual norm: {line!r}")
            contact = {
                "active_set_iterations": iterations,
                "accepted_residual_norm": residual,
                "sum_rx_N": _number(contact_match.group(5), line),
                "sum_ry_N": _number(contact_match.group(6), line),
                "sum_rz_N": _number(contact_match.group(7), line),
            }
            continue
        summary_match = _SOLID_FRICTION_SUMMARY_RE.match(line)
        if summary_match:
            if contact is None:
                raise OutputError(f"3D friction summary without contact summary: {line!r}")
            check_step(line, summary_match.group(1), summary_match.group(2))
            active, open_count, stick, slip_count = (
                int(summary_match.group(index)) for index in range(3, 7))
            numbers = [_number(summary_match.group(index), line)
                       for index in range(7, 17)]
            (dissipation, cumulative, max_penetration, max_slip,
             sum_fx, sum_fy, sum_fz, sum_mx, sum_my, sum_mz) = numbers[:10]
            statuses = [record.status for record in partial_nodes]
            if (active + open_count != len(specs)
                    or stick + slip_count != active
                    or open_count != statuses.count("open")
                    or stick != statuses.count("stick")
                    or slip_count != statuses.count("slip")
                    or active != len(specs) - open_count):
                raise OutputError(f"inconsistent 3D friction status counts: {line!r}")
            if dissipation < 0.0 or cumulative < 0.0:
                raise OutputError(f"negative dissipation in 3D friction summary: {line!r}")
            if max_penetration < 0.0 or max_slip < 0.0:
                raise OutputError(f"negative maximum penetration or slip: {line!r}")
            node_dissipation = 0.0
            node_penetration = 0.0
            node_slip = 0.0
            for record in partial_nodes:
                node_dissipation += record.dissipation_J
                if record.clearance_M < 0.0:
                    node_penetration = max(node_penetration, -record.clearance_M)
                node_slip = max(node_slip, record.slip_M)
            close(dissipation, node_dissipation, "step dissipation", line)
            close(cumulative, cumulative_previous + dissipation,
                  "cumulative dissipation", line)
            close(max_penetration, node_penetration, "maximum penetration", line)
            close(max_slip, node_slip, "maximum slip", line)
            if step_index == len(expected) - 1 and displacement is not None:
                for record, (node, gap, _) in zip(partial_nodes, specs):
                    if node >= len(displacement):
                        raise OutputError(
                            f"3D friction diagnostic names node {node + 1} outside the mesh: {line!r}")
                    expected_clearance = gap + displacement[node][2]
                    close(record.clearance_M, expected_clearance,
                          f"clearance of node {node + 1}", line)
            fraction = expected[step_index]
            records.append(SolidFrictionFractionRecord(
                fraction=fraction, step=step_index + 1,
                active=active, open=open_count, stick=stick, slip=slip_count,
                dissipation_J=dissipation,
                cumulative_dissipation_J=cumulative,
                max_penetration_M=max_penetration, max_slip_M=max_slip,
                sum_fx_N=sum_fx, sum_fy_N=sum_fy, sum_fz_N=sum_fz,
                sum_mx_Nm=sum_mx, sum_my_Nm=sum_my, sum_mz_Nm=sum_mz,
                nodes=tuple(partial_nodes), **contact))
            cumulative_previous = cumulative
            step_index += 1
            node_index = 0
            partial_nodes = []
            contact = None
            continue
        raise OutputError(f"unexpected line in 3D friction diagnostics: {line!r}")

    if contact is not None or partial_nodes:
        raise OutputError("incomplete 3D friction diagnostic for the last fraction")
    if step_index != len(expected):
        raise OutputError(
            f"expected {len(expected)} 3D friction steps, read {step_index}")
    if expected_final_reactions is not None and records:
        want_rx, want_ry, want_rz, scale = expected_final_reactions
        size = max(abs(want_rx), abs(want_ry), abs(want_rz), abs(scale), 1e-300)
        last = records[-1]
        if (abs(last.sum_rx_N - want_rx) > _FRICTION_REL * size
                or abs(last.sum_ry_N - want_ry) > _FRICTION_REL * size
                or abs(last.sum_rz_N - want_rz) > _FRICTION_REL * size):
            raise OutputError(
                "final 3D friction reaction resultants disagree with the solved reactions: "
                f"got ({last.sum_rx_N!r}, {last.sum_ry_N!r}, {last.sum_rz_N!r}) instead of "
                f"({want_rx!r}, {want_ry!r}, {want_rz!r})")
    if expected_final_balance is not None and records:
        last = records[-1]
        for name, (want, scale) in expected_final_balance.items():
            got = getattr(last, name)
            size = max(abs(got), abs(want), abs(scale), 1e-300)
            if not math.isfinite(want) or abs(got - want) > _FRICTION_REL * size:
                raise OutputError(
                    f"final 3D friction {name} {got!r} disagrees with the solved balance {want!r}")
    return tuple(records)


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
            head, names = _SOLVER_LINES[method]
            if fields[:len(head)] != list(head):
                raise OutputError(f"unexpected solver diagnostic: {line!r}")
            named = _named(line, head, names)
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


def read_mechanical(solver, mesh, output, method="cg", fraction_history=(),
                    plastic_strain=None, equivalent_plastic_strain=None, plane_strain=False,
                    expect_plastic_state=False, axisymmetric=False):
    dim = mesh.dim
    if expect_plastic_state and dim != 3:
        raise OutputError("solid plastic state requires a 3D mesh")
    solid_header = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa syz_Pa szx_Pa von_mises_Pa"
    if expect_plastic_state:
        solid_header += " epxx_p epyy_p epzz_p gxy_p gyz_p gzx_p p"
    if plane_strain and dim != 2:
        raise OutputError("plane_strain requires a 2D mesh")
    if axisymmetric and dim != 2:
        raise OutputError("axisymmetric requires a 2D mesh")
    if plane_strain and axisymmetric:
        raise OutputError("plane_strain cannot be combined with axisymmetric")
    hypothesis = "axisymmetric" if axisymmetric else ("plane_stress" if dim == 2 else None)
    energy = None
    header = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa".split()
    axis_header = "# element id srr_Pa szz_Pa stt_Pa srz_Pa von_mises_Pa".split()
    have_header = False
    have_hypothesis = not axisymmetric
    seen_node = False
    seen_element = False
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "node":
            seen_node = True
            continue
        if fields[0] == "element":
            seen_element = True
            continue
        if fields[0] != "#":
            continue
        if fields[:2] == ["#", "hypothesis"]:
            if axisymmetric:
                if (have_hypothesis or energy is not None or have_header
                        or seen_node or seen_element
                        or fields != ["#", "hypothesis", "axisymmetric"]):
                    raise OutputError(f"unexpected hypothesis: {line!r}")
                have_hypothesis = True
                continue
            if (not plane_strain or hypothesis == "plane_strain"
                    or energy is not None or have_header or seen_node or seen_element
                    or fields != ["#", "hypothesis", "plane_strain"]):
                raise OutputError(f"unexpected hypothesis: {line!r}")
            hypothesis = "plane_strain"
        elif fields[:2] == ["#", "energy"]:
            if (not plane_strain or energy is not None
                    or hypothesis != "plane_strain" or have_header or seen_node or seen_element):
                raise OutputError(f"unexpected energy: {line!r}")
            energy = _named(line, ("#", "energy"), ("elastic_J",))["elastic_J"]
            if energy < 0:
                raise OutputError("negative elastic energy in solver output")
        elif dim == 3 and fields[:2] == ["#", "element"]:
            if line != solid_header or (expect_plastic_state and (have_header or seen_element)):
                raise OutputError(f"unexpected solid element header: {line!r}")
            have_header = True
        elif axisymmetric and fields[:2] == ["#", "element"]:
            if (not have_hypothesis or have_header or seen_element
                    or fields != axis_header):
                raise OutputError(f"unexpected axisymmetric element header: {line!r}")
            have_header = True
        elif plane_strain and fields[:2] == ["#", "element"]:
            if (have_header or hypothesis != "plane_strain" or energy is None
                    or seen_element or fields != header):
                raise OutputError(f"unexpected plane_strain element header: {line!r}")
            have_header = True
    if axisymmetric:
        if not have_hypothesis or not have_header:
            raise OutputError("missing axisymmetric hypothesis or element header")
    elif plane_strain and (hypothesis != "plane_strain" or energy is None or not have_header):
        raise OutputError("missing plane_strain hypothesis, energy or element header")
    if expect_plastic_state and not have_header:
        raise OutputError("missing solid plastic element header")
    components = 4 if (plane_strain or axisymmetric) else (3 if dim == 2 else 6)
    cell_values = 14 if expect_plastic_state else components + 1
    balance_names = ("sum_fr_N", "sum_fz_N") if axisymmetric else _EQUILIBRIUM[dim]
    nodes, cells, diagnostic, balance = _records(
        solver, mesh, output, method, 2 * dim, cell_values, "equilibrium", balance_names)
    if expect_plastic_state:
        equivalent_plastic_strain = [row[13] for row in cells]
        if any(p < 0 for p in equivalent_plastic_strain):
            raise OutputError("negative accumulated plastic strain")
        plastic_strain = [row[7:10] + tuple(0.5 * g for g in row[10:13]) for row in cells]
    if any(row[components] < 0 for row in cells):
        raise OutputError("negative von_mises in solver output")
    if axisymmetric:
        stress = [(row[0], row[1], row[3]) for row in cells]
    elif plane_strain:
        stress = [(row[0], row[1], row[3]) for row in cells]
    else:
        stress = [row[:components] for row in cells]
    return MechanicalResult(
        mesh=mesh,
        displacement=[row[:dim] for row in nodes],
        reaction=[row[dim:] for row in nodes],
        stress=stress,
        stress_zz=[row[2] for row in cells] if plane_strain else [],
        stress_tt=[row[2] for row in cells] if axisymmetric else [],
        hypothesis=hypothesis,
        elastic_energy=energy,
        von_mises=[row[components] for row in cells],
        equilibrium=balance,
        fraction_history=tuple(fraction_history),
        plastic_strain=[] if plastic_strain is None else plastic_strain,
        equivalent_plastic_strain=([] if equivalent_plastic_strain is None
                                   else equivalent_plastic_strain),
        **diagnostic)


_CONVECTION = ("heat_W", "neumann_flux_W", "facets")
_TRANSIENT_ENERGY = ("source_W", "boundary_flux_W", "reaction_W", "storage_W", "imbalance_W")
_THERMAL_CLOSURE = 16.0 * sys.float_info.epsilon


def _parse_thermal_convection(output):
    energy_idx = None
    convection = None
    for idx, line in enumerate(output.splitlines()):
        fields = line.split()
        if fields[:2] == ["#", "energy"]:
            energy_idx = idx
        elif fields[:2] == ["#", "convection"]:
            if convection is not None:
                raise OutputError(f"repeated convection line: {line!r}")
            if energy_idx is None or idx != energy_idx + 1:
                raise OutputError(
                    f"convection line must immediately follow energy line: {line!r}")
            named = _named(line, ("#", "convection"), _CONVECTION)
            raw_facets = fields[7]
            if not raw_facets.isdigit() or raw_facets[0] == "0":
                raise OutputError(f"invalid convection facet count in solver output: {line!r}")
            convection = ConvectionResult(
                heat_W=named["heat_W"],
                neumann_flux_W=named["neumann_flux_W"],
                facets=int(raw_facets),
            )
    return convection


def _scaled_closure(terms):
    top = max(abs(x) for x in terms)
    if top == 0.0:
        return 0.0, 0.0
    scale = math.ldexp(1.0, min(1022, -math.frexp(top)[1]))
    gap = math.fsum(x * scale for x in terms)
    size = math.fsum(abs(x) * scale for x in terms)
    return abs(gap), size


def _check_thermal_energy(balance, convection):
    if convection is not None:
        diff, scale = _scaled_closure((
            balance["boundary_flux_W"],
            -convection.neumann_flux_W,
            -convection.heat_W,
        ))
        if diff > _THERMAL_CLOSURE * scale:
            raise OutputError(
                f"thermal boundary_flux_W {balance['boundary_flux_W']!r} disagrees with "
                f"neumann_flux_W + convection.heat_W "
                f"({convection.neumann_flux_W!r} + {convection.heat_W!r})")
    gap, size = _scaled_closure((
        balance["source_W"],
        balance["boundary_flux_W"],
        balance["reaction_W"],
        -balance["imbalance_W"],
    ))
    if gap > _THERMAL_CLOSURE * size:
        raise OutputError(
            f"thermal energy balance is inconsistent: source_W + boundary_flux_W + "
            f"reaction_W - imbalance_W = {gap!r}")


def read_thermal(mesh, output, temperature_unit, method="cg",
                 expected_convection_facets=None):
    nodes, cells, diagnostic, balance = _records(
        "thermal", mesh, output, method, 2, mesh.dim, "energy", _ENERGY)
    convection = _parse_thermal_convection(output)
    if expected_convection_facets is not None:
        if expected_convection_facets > 0:
            if convection is None:
                raise OutputError("missing convection diagnostic for model with convection")
            if convection.facets != expected_convection_facets:
                raise OutputError(
                    f"convection facets {convection.facets} disagrees with "
                    f"expected {expected_convection_facets}")
        elif convection is not None:
            raise OutputError("unexpected convection diagnostic for model without convection")
    _check_thermal_energy(balance, convection)
    return ThermalResult(
        mesh=mesh,
        temperature=[row[0] for row in nodes],
        reaction=[row[1] for row in nodes],
        flux=cells,
        temperature_unit=temperature_unit,
        energy=balance,
        convection=convection,
        **diagnostic)


def _length(values):
    if not isinstance(values, (list, tuple)):
        raise OutputError("expected a list or tuple of VTU values")
    return len(values)


def _mesh_counts(mesh):
    if not isinstance(mesh, Mesh) or type(mesh.dim) is not int or mesh.dim not in (2, 3):
        raise OutputError("expected a 2D or 3D Mesh")
    n, m = _length(mesh.points), _length(mesh.cells)
    if not n or not m:
        raise OutputError("empty VTU mesh")
    return n, m


def _finite(value):
    return type(value) in (float, int) and -sys.float_info.max <= value <= sys.float_info.max


def _scalars(name, values, count, minimum=-math.inf, maximum=math.inf):
    if _length(values) != count:
        raise OutputError(f"{name}: expected {count} values")
    for i, value in enumerate(values):
        if not _finite(value) or not minimum <= value <= maximum:
            raise OutputError(f"{name}: invalid value at index {i}")


def _rows(name, rows, count, width):
    if _length(rows) != count or not width:
        raise OutputError(f"{name}: expected {count} non-empty rows")
    for i, row in enumerate(rows):
        if _length(row) != width or not all(map(_finite, row)):
            raise OutputError(f"{name}: expected {width} finite components at index {i}")


def _scaled_determinant(vertices):
    # Float denominators are powers of two. Scale each axis independently
    # to integers before subtracting, preserving the exact orientation sign.
    edges = []
    for axis in zip(*vertices):
        ratios = [float(x).as_integer_ratio() for x in axis]
        scale = max(d for _, d in ratios)
        origin, *others = [n * (scale // d) for n, d in ratios]
        edges.append([x - origin for x in others])
    if len(edges) == 2:
        (a, b), (c, d) = edges
        return a*d - b*c
    (a, b, c), (d, e, f), (g, h, i) = edges
    return a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)


def _connectivity(mesh):
    n, _ = _mesh_counts(mesh)
    _rows("points", mesh.points, n, mesh.dim)
    for i, cell in enumerate(mesh.cells):
        if (_length(cell) != mesh.dim + 1
                or any(type(v) is not int or not 0 <= v < n for v in cell)
                or len(set(cell)) != len(cell)):
            raise OutputError(f"invalid connectivity for cell {i}")
        det = _scaled_determinant([mesh.points[v] for v in cell])
        if not det:
            raise OutputError(f"degenerate cell {i}")
        yield cell if det > 0 else (cell[0], cell[2], cell[1], *cell[3:])


def _check_transient_energy(balance, convection):
    if convection is not None:
        diff, scale = _scaled_closure((
            balance["boundary_flux_W"],
            -convection.neumann_flux_W,
            -convection.heat_W,
        ))
        if diff > _THERMAL_CLOSURE * scale:
            raise OutputError(
                f"thermal boundary_flux_W {balance['boundary_flux_W']!r} disagrees with "
                f"neumann_flux_W + convection.heat_W "
                f"({convection.neumann_flux_W!r} + {convection.heat_W!r})")
    gap, size = _scaled_closure((
        balance["source_W"],
        balance["boundary_flux_W"],
        balance["reaction_W"],
        -balance["storage_W"],
        -balance["imbalance_W"],
    ))
    if gap > _THERMAL_CLOSURE * size:
        raise OutputError(
            f"transient thermal energy balance is inconsistent: source_W + "
            f"boundary_flux_W + reaction_W - storage_W - imbalance_W = {gap!r}")


def read_thermal_transient(mesh, output, temperature_unit, method="cg",
                           expected_steps=None, expected_dt=None,
                           expected_convection_facets=None):
    if not output.startswith("# catory thermal:") or not output.endswith("\n"):
        raise OutputError("missing or truncated output of the thermal solver")
    lines = output.splitlines()
    scheme = None
    dt_s = None
    total_steps = None
    step_starts = []
    for idx, line in enumerate(lines):
        fields = line.split()
        if fields[:2] == ["#", "transient"]:
            if scheme is not None:
                raise OutputError(f"repeated transient header: {line!r}")
            if len(fields) != 8 or fields[2] != "scheme" or fields[4] != "dt" or fields[6] != "steps":
                raise OutputError(f"unexpected transient header: {line!r}")
            scheme = fields[3]
            if scheme != "backward_euler":
                raise OutputError(f"unsupported transient scheme {scheme!r}")
            dt_s = _number(fields[5], line)
            if not (dt_s > 0.0):
                raise OutputError(f"invalid transient dt in solver output: {line!r}")
            raw_steps = fields[7]
            if not raw_steps.isdigit() or raw_steps[0] == "0":
                raise OutputError(f"invalid transient step count in solver output: {line!r}")
            total_steps = int(raw_steps)
        elif fields[:2] == ["#", "step"]:
            step_starts.append(idx)
        elif not step_starts and fields and fields[0] != "#":
            raise OutputError(f"unexpected record before first transient step: {line!r}")
    if scheme is None:
        raise OutputError("missing '# transient' header in solver output")
    if expected_steps is not None and total_steps != expected_steps:
        raise OutputError(f"transient steps {total_steps} disagrees with expected {expected_steps}")
    if expected_dt is not None and not math.isclose(dt_s, expected_dt, rel_tol=1e-12, abs_tol=0.0):
        raise OutputError(f"transient dt {dt_s!r} disagrees with expected {expected_dt!r}")
    if len(step_starts) != total_steps:
        raise OutputError(f"expected {total_steps} transient step blocks, found {len(step_starts)}")

    head, names = _SOLVER_LINES[method]
    widths = {"node": mesh.dim + 2, "element": mesh.dim}
    step_results = []
    for s_idx, start_line in enumerate(step_starts):
        end_line = step_starts[s_idx + 1] if s_idx + 1 < len(step_starts) else len(lines)
        block = lines[start_line:end_line]
        step_fields = block[0].split()
        if len(step_fields) != 5 or step_fields[3] != "time_s":
            raise OutputError(f"unexpected transient step header: {block[0]!r}")
        raw_step = step_fields[2]
        if not raw_step.isdigit() or raw_step[0] == "0" or int(raw_step) != s_idx + 1:
            raise OutputError(f"transient step out of order: {block[0]!r}")
        step_num = int(raw_step)
        time_s = _number(step_fields[4], block[0])
        if not math.isclose(time_s, step_num * dt_s, rel_tol=1e-12, abs_tol=0.0):
            raise OutputError(f"step {step_num} time_s {time_s!r} disagrees with {step_num * dt_s!r}")

        rows = {"node": [], "element": []}
        diagnostic = None
        balance = None
        energy_offset = None
        convection = None
        for offset, line in enumerate(block[1:], start=1):
            fields = line.split()
            if fields[:2] == ["#", "solver"]:
                if diagnostic is not None:
                    raise OutputError(f"repeated solver line in step {step_num}: {line!r}")
                if fields[:len(head)] != list(head):
                    raise OutputError(f"unexpected solver diagnostic: {line!r}")
                named = _named(line, head, names)
                counts = [named["iterations"], named.get("factor_bytes", 0.0)]
                if any(v < 0 or not v.is_integer() for v in counts) or named["relative_residual"] < 0:
                    raise OutputError(f"impossible solver diagnostic: {line!r}")
                diagnostic = {"iterations": int(counts[0]), "residual": named["relative_residual"],
                              "method": method, "factor_bytes": int(counts[1])}
            elif fields[:2] == ["#", "energy"]:
                if balance is not None:
                    raise OutputError(f"repeated energy line in step {step_num}: {line!r}")
                balance = _named(line, ("#", "energy"), _TRANSIENT_ENERGY)
                energy_offset = offset
            elif fields[:2] == ["#", "convection"]:
                if convection is not None:
                    raise OutputError(f"repeated convection line in step {step_num}: {line!r}")
                if energy_offset is None or offset != energy_offset + 1:
                    raise OutputError(
                        f"convection line must immediately follow energy line: {line!r}")
                named = _named(line, ("#", "convection"), _CONVECTION)
                raw_facets = fields[7]
                if not raw_facets.isdigit() or raw_facets[0] == "0":
                    raise OutputError(f"invalid convection facet count in solver output: {line!r}")
                convection = ConvectionResult(
                    heat_W=named["heat_W"],
                    neumann_flux_W=named["neumann_flux_W"],
                    facets=int(raw_facets),
                )
            elif fields and fields[0] != "#":
                kind = fields[0]
                if kind not in rows or len(fields) != 2 + widths[kind]:
                    raise OutputError(f"unexpected line in solver output: {line!r}")
                if fields[1] != str(len(rows[kind]) + 1):
                    raise OutputError(f"record out of order in solver output: {line!r}")
                rows[kind].append(tuple(_number(v, line) for v in fields[2:]))

        nodes, cells = rows["node"], rows["element"]
        if len(nodes) != len(mesh.points) or len(cells) != len(mesh.cells):
            raise OutputError(
                f"step {step_num}: expected {len(mesh.points)} nodes and {len(mesh.cells)} elements, "
                f"read {len(nodes)} and {len(cells)}")
        if diagnostic is None or balance is None:
            raise OutputError(f"step {step_num}: solver or energy line missing from output")
        for point, row in zip(mesh.points, nodes):
            if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0) for a, b in zip(point, row)):
                raise OutputError(f"solver echoed coordinates {row[:mesh.dim]} for point {point}")
        if expected_convection_facets is not None:
            if expected_convection_facets > 0:
                if convection is None:
                    raise OutputError(f"step {step_num}: missing convection diagnostic")
                if convection.facets != expected_convection_facets:
                    raise OutputError(
                        f"step {step_num}: convection facets {convection.facets} disagrees "
                        f"with expected {expected_convection_facets}")
            elif convection is not None:
                raise OutputError(f"step {step_num}: unexpected convection diagnostic")
        _check_transient_energy(balance, convection)
        step_results.append(ThermalStepResult(
            step=step_num,
            time_s=time_s,
            temperature=[row[mesh.dim] for row in nodes],
            reaction=[row[mesh.dim + 1] for row in nodes],
            flux=cells,
            energy=balance,
            convection=convection,
            **diagnostic))

    return ThermalTransientResult(
        mesh=mesh,
        temperature_unit=temperature_unit,
        scheme=scheme,
        dt_s=dt_s,
        steps=tuple(step_results),
        method=method)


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


def _valid_array_name(name):
    return (isinstance(name, str) and name.strip()
            and not re.search(r"[\x00-\x1f\x7f\ud800-\udfff\ufffe\uffff]", name))


def _group_masks(mesh, groups, geometry=None):
    if groups is None:
        return
    if not isinstance(groups, Mapping):
        raise OutputError("cell_groups must map names to CellGroup instances")
    for name in groups:
        if not _valid_array_name(name):
            raise OutputError("invalid cell group name")
    count = len(mesh.cells)
    for name in sorted(groups):
        group = groups[name]
        if not isinstance(group, CellGroup) or group.mesh is not mesh:
            raise OutputError(f"{name}: expected a CellGroup from this mesh")
        rows = [(0,)] * count
        for index in group._indices_for(geometry, error=OutputError):
            if type(index) is not int or not 0 <= index < count:
                raise OutputError(f"{name}: cell index outside mesh")
            rows[index] = (1,)
        yield "group_" + name, rows


def _write_vtu(path, mesh, point_data, cell_data, *, cell_groups=None, field_data=None,
               prepared=None, geometry=None):
    if prepared is None:
        connectivity = list(_connectivity(mesh))
        masks = _group_masks(mesh, cell_groups, geometry)
    else:
        connectivity, masks = prepared
    root = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    grid = ET.SubElement(root, "UnstructuredGrid")
    if field_data is not None and not isinstance(field_data, Mapping):
        raise OutputError("field_data must map names to finite scalars")
    if field_data:
        fields = ET.SubElement(grid, "FieldData")
        for name, value in field_data.items():
            if not _valid_array_name(name) or not _finite(value):
                raise OutputError(f"invalid FieldData array: {name!r}")
            array = ET.SubElement(fields, "DataArray", type="Float64", Name=name,
                                  NumberOfTuples="1", format="ascii")
            array.text = repr(float(value))
    # All frames use the same immutable points as the prepared connectivity.
    dim, points, cells = geometry if geometry is not None else (mesh.dim, mesh.points, mesh.cells)
    piece = ET.SubElement(grid, "Piece",
                          NumberOfPoints=str(len(points)), NumberOfCells=str(len(cells)))
    for tag, arrays in (("PointData", point_data), ("CellData", cell_data)):
        parent = ET.SubElement(piece, tag)
        names = set()
        count = len(points) if tag == "PointData" else len(cells)
        for name, rows, components in arrays:
            if not isinstance(name, str) or not name or name in names:
                raise OutputError(f"invalid or duplicate {tag} array name: {name!r}")
            names.add(name)
            width = _length(rows[0]) if _length(rows) else 0
            _rows(name, rows, count, width)
            if components is not None and (
                    not isinstance(components, (str, list, tuple)) or len(components) != width
                    or any(not isinstance(c, str) or not c for c in components)):
                raise OutputError(f"{name}: invalid component names")
            _array(parent, "Float64", name, rows, components)
        if tag == "CellData":
            for name, mask in masks:
                if name in names:
                    raise OutputError(f"duplicate CellData name: {name!r}")
                names.add(name)
                _array(parent, "UInt8", name, mask)
    if prepared is None and geometry is not None and not mesh._matches_geometry(geometry):
        raise OutputError("result mesh changed during export")
    _array(ET.SubElement(piece, "Points"), "Float64", "points", _pad(points))
    cell_arrays = ET.SubElement(piece, "Cells")
    size = dim + 1
    _array(cell_arrays, "Int64", "connectivity", connectivity)
    _array(cell_arrays, "Int64", "offsets", [(size * (i + 1),) for i in range(len(cells))])
    vtk_type = 5 if dim == 2 else 10  # VTK_TRIANGLE, VTK_TETRA
    _array(cell_arrays, "UInt8", "types", [(vtk_type,)] * len(cells))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


_HEAVY_LOCK = Path("/tmp/catory-heavy.lock")


def _check_dynamics_output(target):
    """Refuse symbolic links anywhere on target or its ancestors, and lock collisions."""
    if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
        raise ModelError("refusing to write PVD/VTU through a symbolic link")
    normalized = Path(os.path.abspath(os.fspath(target)))
    lock = Path(os.path.abspath(os.fspath(_HEAVY_LOCK)))
    if normalized == lock or lock in normalized.parents:
        raise ModelError(
            "refusing to write PVD/VTU over the heavy lock /tmp/catory-heavy.lock")
    try:
        if lock.exists() and target.exists() and os.path.samefile(target, lock):
            raise ModelError(
                "refusing to write PVD/VTU over the heavy lock /tmp/catory-heavy.lock")
    except OSError:
        pass


def _mesh_geometry_fingerprint(mesh):
    """Exact SHA-256 digest of a Mesh's dimension, coordinates, and connectivity."""
    try:
        dim = mesh.dim
        points = mesh.points
        cells = mesh.cells
    except AttributeError:
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if type(dim) is not int or dim not in (2, 3):
        raise ModelError("invalid mesh dimension")
    digest = hashlib.sha256()
    digest.update(struct.pack("<III", dim, len(points), len(cells)))
    for point in points:
        if len(point) != dim:
            raise ModelError("invalid mesh point dimension")
        for coord in point:
            if not _finite(coord):
                raise ModelError("mesh coordinates must be finite")
            value = float(coord)
            if value == 0.0:
                value = 0.0
            digest.update(struct.pack("<d", value))
    width = dim + 1
    for cell in cells:
        if len(cell) != width:
            raise ModelError("invalid mesh cell connectivity")
        for node in cell:
            if type(node) is not int or node < 0 or node >= len(points):
                raise ModelError("invalid mesh cell node index")
            digest.update(struct.pack("<I", node))
    return digest.hexdigest()


def _write_dynamics_pvd(result, mesh, path, *, dim, cell_groups=None):
    """Write a ParaView PVD collection and one VTU frame per transient step."""
    if not isinstance(mesh, Mesh):
        raise ModelError("mesh must be a catory.Mesh")
    if type(mesh.dim) is not int or mesh.dim != dim:
        raise ModelError(f"transient {dim}D PVD export needs a {dim}D mesh")
    try:
        points = mesh.points
        cells = mesh.cells
        n_nodes, n_elements = len(points), len(cells)
    except (TypeError, AttributeError):
        raise ModelError("invalid mesh storage, rebuild the Mesh") from None
    if n_nodes != result.n_nodes or n_elements != result.n_elements:
        raise ModelError("mesh size does not match the transient result")
    expected_fp = getattr(result, "_mesh_fingerprint", "")
    if expected_fp and _mesh_geometry_fingerprint(mesh) != expected_fp:
        raise ModelError("mesh geometry does not match the transient result")
    if not isinstance(path, (str, os.PathLike)):
        raise ModelError(
            f"path must be a filesystem path ({type(path).__name__})")
    raw_path = os.fspath(path)
    if (not isinstance(raw_path, str) or not raw_path.strip()
            or raw_path.endswith("/")
            or (os.sep != "/" and raw_path.endswith(os.sep))):
        raise ModelError("invalid PVD output path")
    target = Path(raw_path)
    if (target.name in ("", ".", "..")
            or not _valid_array_name(target.name)
            or not _valid_array_name(target.stem)):
        raise ModelError("invalid PVD output path")
    _check_dynamics_output(target)
    try:
        st = target.lstat()
    except FileNotFoundError:
        st = None
    except OSError:
        raise ModelError("invalid PVD output path") from None
    if st is not None:
        if stat.S_ISDIR(st.st_mode):
            raise ModelError("PVD output path is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ModelError("PVD output path is not a regular file")
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise ModelError("PVD output parent directory does not exist")

    steps = result.steps
    if not isinstance(steps, (tuple, list)) or not steps:
        raise OutputError("invalid transient history")
    if len(steps) > 100001:
        raise OutputError("invalid transient history")
    # Validate the mesh, groups and every step before creating any output.
    prepared = (list(_connectivity(mesh)),
                list(_group_masks(mesh, cell_groups)))
    series = ET.Element("VTKFile", type="Collection", version="0.1",
                        byte_order="LittleEndian")
    collection = ET.SubElement(series, "Collection")
    gen_dir_name = f"{target.stem}_vtu_{uuid.uuid4().hex[:12]}"
    frame_dir = parent / gen_dir_name
    _check_dynamics_output(frame_dir)
    frame_specs = []
    prev_time = None
    for expected, step in enumerate(steps):
        if type(getattr(step, "step", None)) is not int or step.step != expected:
            raise OutputError(f"invalid transient step at index {expected}")
        time_val = getattr(step, "time_s", None)
        if not _finite(time_val) or float(time_val) < 0.0:
            raise OutputError(f"invalid transient time at step {step.step}")
        time_f = float(time_val)
        if prev_time is not None and not time_f > prev_time:
            raise OutputError(
                f"non-increasing transient chronology at step {step.step}")
        prev_time = time_f
        for name in ("displacements", "velocities", "accelerations"):
            _rows(name, getattr(step, name, None), n_nodes, dim)
        for name in ("kinetic_energy_J", "strain_energy_J", "total_energy_J"):
            if not _finite(getattr(step, name, None)):
                raise OutputError(
                    f"invalid transient energy {name} at step {step.step}")
        frame_name = f"step_{step.step:06d}.vtu"
        frame = frame_dir / frame_name
        frame_specs.append((frame, step))
        ET.SubElement(collection, "DataSet",
                      timestep=repr(time_f),
                      group="", part="0",
                      file=f"{gen_dir_name}/{frame_name}")

    pvd_temp = None
    dir_created = False
    try:
        frame_dir.mkdir(exist_ok=False)
        dir_created = True
        for frame, step in frame_specs:
            def vectors(name):
                rows = getattr(step, name)
                if dim == 2:
                    return [(row[0], row[1], 0.0) for row in rows]
                return [(row[0], row[1], row[2]) for row in rows]

            point_data = [
                ("displacement_m", vectors("displacements"), ("X", "Y", "Z")),
                ("velocity_m_s", vectors("velocities"), ("X", "Y", "Z")),
                ("acceleration_m_s2", vectors("accelerations"), ("X", "Y", "Z")),
            ]
            field_data = {
                "step": float(step.step),
                "time_s": float(step.time_s),
                "kinetic_energy_J": float(step.kinetic_energy_J),
                "strain_energy_J": float(step.strain_energy_J),
                "total_energy_J": float(step.total_energy_J),
            }
            _write_vtu(frame, mesh, point_data, [], field_data=field_data,
                       prepared=prepared)
        fd, temp_name = tempfile.mkstemp(
            dir=parent, prefix=f".{target.name}.", suffix=".tmp")
        os.close(fd)
        pvd_temp = Path(temp_name)
        ET.ElementTree(series).write(pvd_temp, encoding="utf-8",
                                     xml_declaration=True)
        # Recheck target immediately before atomically publishing the collection.
        _check_dynamics_output(target)
        _check_dynamics_output(frame_dir)
        old_gen_dirs = []
        try:
            st_pre = target.lstat()
        except FileNotFoundError:
            st_pre = None
        if st_pre is not None:
            if not stat.S_ISREG(st_pre.st_mode):
                raise ModelError("PVD output path is not a regular file")
            with suppress(OSError, ET.ParseError):
                old_root = ET.parse(target).getroot()
                prefix = f"{target.stem}_vtu_"
                seen = set()
                for ds in old_root.findall("./Collection/DataSet"):
                    rel = ds.get("file", "")
                    parts = Path(rel).parts
                    if (len(parts) == 2 and parts[0].startswith(prefix)
                            and parts[0] != gen_dir_name and parts[0] not in seen):
                        cand = parent / parts[0]
                        if not cand.is_symlink() and cand.is_dir():
                            seen.add(parts[0])
                            old_gen_dirs.append(cand)
        os.replace(pvd_temp, target)
        pvd_temp = None
        for old_dir in old_gen_dirs:
            shutil.rmtree(old_dir, ignore_errors=True)
    except BaseException:
        if pvd_temp is not None:
            with suppress(OSError):
                pvd_temp.unlink()
        if dir_created:
            shutil.rmtree(frame_dir, ignore_errors=True)
        raise
    return target
