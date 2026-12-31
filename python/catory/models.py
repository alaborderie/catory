"""Model definition and translation to the solvers' text format.

Python indices are 0-based; the text files and solver messages count from 1.
"""

import math
import operator
import sys
from collections.abc import ItemsView, Mapping, Set

from . import _check, _linear_balance, _transient_balance, engine, results
from ._thermal_balance import verify_steady_thermal
from .errors import InputRejected, ModelError, OutputError
from .material import Material
from .mesh import CellGroup, Mesh


def _batch_entries(values, name):
    """Materializes a mapping or ordered iterable of batch entries."""
    if isinstance(values, Mapping):
        return list(values.items()), True
    if isinstance(values, ItemsView):
        return list(values), False
    if isinstance(values, (str, bytes, bytearray, Set)):
        raise ModelError(f"{name} must be a mapping or an ordered iterable of entries")
    try:
        iterator = iter(values)
    except TypeError:
        raise ModelError(
            f"{name} must be a mapping or an ordered iterable of entries, got {values!r}") from None
    return list(iterator), False


def _assign_material(model, table, group, material, required, label, check=None):
    """Validates a group/material assignment, then records it all at once."""
    if not isinstance(group, CellGroup):
        raise ModelError("group must be a catory.CellGroup")
    if not isinstance(material, Material):
        raise ModelError("material must be a catory.Material")
    if group.mesh is not model.mesh:
        raise ModelError("cell group belongs to another mesh (same Mesh object required)")
    missing = [name for name in required if getattr(material, name) is None]
    if missing:
        raise ModelError(f"{label} material lacks " + ", ".join(missing))
    if check is not None:
        check(material)
    model._require_geometry()
    indices = group._indices_for(model._bound_geometry)
    for cell in indices:
        old = table.get(cell)
        if old is not None and old != material:
            raise ModelError(
                f"conflicting material for cell {cell} (solver element {cell + 1}): "
                f"{old!r} and {material!r}")
    for cell in indices:
        table[cell] = material


def _plastic_law(value, name="plastic"):
    """Validates a (sy, H) pair in Pa: sy > 0 and H >= 0."""
    if isinstance(value, (str, bytes, Set)):
        raise ModelError(f"{name} must be a (sy, H) pair of numbers, got {value!r}")
    try:
        items = tuple(value)
    except TypeError:
        raise ModelError(f"{name} must be a (sy, H) pair of numbers, got {value!r}") from None
    if len(items) != 2:
        raise ModelError(f"{name} must be a (sy, H) pair, got {value!r}")
    sy = _check.number(items[0], f"{name} sy")
    hardening = _check.number(items[1], f"{name} H")
    if not sy > 0.0:
        raise ModelError(f"{name} sy must be greater than zero, got {sy!r}")
    if not hardening >= 0.0:
        raise ModelError(f"{name} H must be non-negative, got {hardening!r}")
    return (sy, hardening)


def _mazars_law(value, name="mazars"):
    """Validates a (K0, AT, BT, AC, BC) Mazars parameter tuple."""
    if isinstance(value, (str, bytes, Set)):
        raise ModelError(
            f"{name} must be a (K0, AT, BT, AC, BC) tuple of numbers, got {value!r}")
    try:
        items = tuple(value)
    except TypeError:
        raise ModelError(
            f"{name} must be a (K0, AT, BT, AC, BC) tuple of numbers, got {value!r}") from None
    if len(items) != 5:
        raise ModelError(
            f"{name} must be a (K0, AT, BT, AC, BC) tuple, got {value!r}")
    k0 = _check.number(items[0], f"{name} K0")
    at = _check.number(items[1], f"{name} AT")
    bt = _check.number(items[2], f"{name} BT")
    ac = _check.number(items[3], f"{name} AC")
    bc = _check.number(items[4], f"{name} BC")
    if not k0 > 0.0:
        raise ModelError(f"{name} K0 must be greater than zero, got {k0!r}")
    for label, value_ in (("AT", at), ("BT", bt), ("AC", ac), ("BC", bc)):
        if not value_ >= 0.0:
            raise ModelError(
                f"{name} {label} must be non-negative, got {value_!r}")
    return (k0, at, bt, ac, bc)


def _at2_law(value, name="at2"):
    """Validates a (Gc, length, eta) AT2 phase-field parameter tuple."""
    if isinstance(value, (str, bytes, Set)):
        raise ModelError(
            f"{name} must be a (Gc, length, eta) tuple of numbers, got {value!r}")
    try:
        items = tuple(value)
    except TypeError:
        raise ModelError(
            f"{name} must be a (Gc, length, eta) tuple of numbers, got {value!r}") from None
    if len(items) != 3:
        raise ModelError(
            f"{name} must be a (Gc, length, eta) tuple, got {value!r}")
    gc = _check.number(items[0], f"{name} Gc")
    length = _check.number(items[1], f"{name} length")
    eta = _check.number(items[2], f"{name} eta")
    if not gc > 0.0:
        raise ModelError(f"{name} Gc must be greater than zero, got {gc!r}")
    if not length > 0.0:
        raise ModelError(
            f"{name} length must be greater than zero, got {length!r}")
    if not 0.0 < eta < 1.0:
        raise ModelError(f"{name} eta must satisfy 0 < eta < 1, got {eta!r}")
    return (gc, length, eta)


def _boolean(value, name):
    """Validates an explicit True/False option."""
    if not isinstance(value, bool):
        raise ModelError(f"{name} must be True or False, got {value!r}")
    return value


def _friction_spec(value, name="friction"):
    """Validates a (gap_m, mu) pair: both finite and non-negative."""
    if isinstance(value, (str, bytes, Set)):
        raise ModelError(f"{name} must be a (gap_m, mu) pair of numbers, got {value!r}")
    try:
        items = tuple(value)
    except TypeError:
        raise ModelError(f"{name} must be a (gap_m, mu) pair of numbers, got {value!r}") from None
    if len(items) != 2:
        raise ModelError(f"{name} must be a (gap_m, mu) pair, got {value!r}")
    gap = _check.number(items[0], f"{name} gap_m")
    mu = _check.number(items[1], f"{name} mu")
    if gap < 0.0:
        raise ModelError(f"{name} gap_m must be non-negative, got {gap!r}")
    if mu < 0.0:
        raise ModelError(f"{name} mu must be non-negative, got {mu!r}")
    return (gap, mu)


def _fraction_values(values):
    """Validates a non-empty sequence of finite load fractions >= 0."""
    if isinstance(values, (str, bytes, Set)):
        raise ModelError("fractions require an ordered iterable of numbers")
    try:
        items = tuple(values)
    except TypeError:
        raise ModelError(f"fractions must be an iterable of numbers, got {values!r}") from None
    if not items:
        raise ModelError("fractions must contain at least one value")
    result = []
    for index, value in enumerate(items):
        number = _check.number(value, f"fraction at position {index + 1}")
        if not number >= 0.0:
            raise ModelError(f"fraction values must be non-negative, got {number!r}")
        result.append(number)
    return tuple(result)


class _Model:
    _solver = None

    def __init__(self, mesh, dim):
        if not isinstance(mesh, Mesh):
            raise ModelError("mesh must be a catory.Mesh")
        if type(mesh.dim) is not int or mesh.dim not in dim:
            raise ModelError(f"{type(self).__name__} needs a {dim[0]}D mesh, got {mesh.dim}D")
        self.mesh = mesh
        self._bound_geometry = mesh._geometry_for_model()

    def _prescribe(self, table, entries):
        """Records (key, value, name) entries, all or none. Repeating a value is
        allowed, changing it is not."""
        added = {}
        for key, value, name in entries:
            old = table[key] if key in table else added.setdefault(key, value)
            if old != value:
                raise ModelError(f"conflicting {name}: {old!r} and {value!r}")
        self._require_geometry()
        table.update(added)

    def _mesh_lines(self):
        for i, point in enumerate(self.mesh.points, 1):
            yield f"node {i} " + " ".join(map(repr, point))
        for i, cell in enumerate(self.mesh.cells, 1):
            yield f"element {i} " + " ".join(str(n + 1) for n in cell)

    def _require_geometry(self):
        if (not isinstance(self.mesh, Mesh)
                or not self.mesh._matches_geometry(self._bound_geometry)):
            raise ModelError("target mesh changed after model creation (geometry or connectivity), "
                             "rebuild the model and reapply loads and materials")

    def to_text(self):
        """The model file read by the solver."""
        self._require_geometry()
        return "\n".join(self._lines()) + "\n"

    def solve(self, binary=None, workdir=None, timeout=None, direct=False,
              pass_fds=()):
        """Runs the solver and returns a result.

        `binary`: path of the executable (default: see README). `workdir`: keep
        `model.txt` and `results.txt` there. `timeout`: seconds.
        `direct`: False for the conjugate gradient, True for the sparse LDLt
        factorization (factor limited to 512 MiB), or the limit in MiB.
        `pass_fds`: file descriptors kept open in the solver process for its
        whole lifetime (for example a lock descriptor held by a caller).
        """
        options = _check.direct(direct)
        text = self.to_text()
        output, stderr = engine.run_captured(
            self._solver, text, binary, workdir, timeout, options,
            pass_fds=pass_fds)
        self._require_geometry()
        result = self._read(output, "ldlt" if options else "cg", stderr=stderr)
        if hasattr(result, "_result_geometry") and result.mesh is self.mesh:
            result._result_geometry = self._bound_geometry
        return result


class _Mechanical(_Model):
    def __init__(self, mesh, young, poisson, dim):
        super().__init__(mesh, (dim,))
        self.young = _check.number(young, "young")
        self.poisson = _check.number(poisson, "poisson")
        self._fixed = {}
        # ("force", node, axis, N) and ("traction", group, facets, [(axis, Pa)]),
        # in call order.
        self._loads = []

    def _check_thermal_mesh(self, result):
        result._require_geometry(ModelError)
        self._require_geometry()
        if not result.mesh._matches_geometry(self._bound_geometry):
            raise ModelError("thermal result mesh does not match the model mesh "
                             "(same points and cells in order are required)")

    def _components(self, values, prefix):
        """[(axis, value)] of the given components; refuses z in 2D."""
        if self.mesh.dim == 2 and values[2] is not None:
            raise ModelError(f"{prefix}z does not exist in a plane model")
        found = [(a, _check.number(v, prefix + "xyz"[a]))
                 for a, v in enumerate(values) if v is not None]
        if not found:
            raise ModelError(f"give at least one of {prefix}x, {prefix}y, {prefix}z")
        return found

    def _check_fix(self, nodes, axes):
        """Hook for model-specific fixed-dof restrictions."""

    def _check_load(self, entries):
        """Hook for model-specific restrictions on nodal load entries."""

    def fix(self, where, ux=None, uy=None, uz=None):
        """Prescribes displacement components (m) on a group or nodes."""
        self._require_geometry()
        values = self._components((ux, uy, uz), "u")
        nodes = self.mesh.nodes(where)
        self._check_fix(nodes, [axis for axis, _ in values])
        self._prescribe(self._fixed, [
            ((node, axis), value, f"u{'xyz'[axis]} at node {node}")
            for node in nodes for axis, value in values])

    def clamp(self, where):
        """Sets every displacement component to zero."""
        self.fix(where, 0.0, 0.0, 0.0 if self._bound_geometry[0] == 3 else None)

    def force(self, node, fx=None, fy=None, fz=None):
        """Adds a force (N) on one node. Forces on the same node add up."""
        self._require_geometry()
        node = _check.index(node, len(self.mesh.points), "node")
        components = self._components((fx, fy, fz), "f")
        self._check_load([(node, axis, value) for axis, value in components])
        self._loads += [("force", node, a, v) for a, v in components]

    def force_many(self, loads):
        """Adds nodal forces (N) for a batch of 0-based nodes atomically.

        `loads` is a mapping `{node: (fx, fy)}` (plane) or `{node: (fx, fy, fz)}`
        (solid), or an ordered iterable of `(node, fx, fy)` / `(node, (fx, fy))`
        entries in 2D and `(node, fx, fy, fz)` / `(node, (fx, fy, fz))` entries
        in 3D. Use `None` to omit a component; at least one component per entry
        must be given. Forces on the same node add up in the exact order given.
        On any error the model is left unchanged.
        """
        dim = self._bound_geometry[0]
        node_count = len(self._bound_geometry[1])
        expected = "(fx, fy)" if dim == 2 else "(fx, fy, fz)"
        entry_desc = (
            "(node, fx, fy) or (node, (fx, fy))" if dim == 2
            else "(node, fx, fy, fz) or (node, (fx, fy, fz))")
        raw_entries, from_mapping = _batch_entries(loads, "loads")
        staged_entries = []
        staged_loads = []
        for entry in raw_entries:
            if from_mapping:
                raw_node, spec = entry
                if isinstance(spec, (str, bytes, bytearray, Set, Mapping)):
                    raise ModelError(
                        f"force_many components must be {expected}, got {spec!r}")
                try:
                    raw_values = tuple(spec)
                except TypeError:
                    raise ModelError(
                        f"force_many components must be {expected}, got {spec!r}") from None
                if dim == 2 and len(raw_values) == 3 and raw_values[2] is not None:
                    raise ModelError("fz does not exist in a plane model")
                if len(raw_values) != dim:
                    raise ModelError(
                        f"force_many components must be {expected}, got {spec!r}")
            else:
                if isinstance(entry, (str, bytes, bytearray, Set, Mapping)):
                    raise ModelError(
                        f"force_many entries must be {entry_desc}, got {entry!r}")
                try:
                    items = tuple(entry)
                except TypeError:
                    raise ModelError(
                        f"force_many entries must be {entry_desc}, got {entry!r}") from None
                if len(items) == 2:
                    raw_node, spec = items
                    if isinstance(spec, (str, bytes, bytearray, Set, Mapping)):
                        raise ModelError(
                            f"force_many components must be {expected}, got {spec!r}")
                    try:
                        raw_values = tuple(spec)
                    except TypeError:
                        raise ModelError(
                            f"force_many components must be {expected}, got {spec!r}") from None
                    if dim == 2 and len(raw_values) == 3 and raw_values[2] is not None:
                        raise ModelError("fz does not exist in a plane model")
                    if len(raw_values) != dim:
                        raise ModelError(
                            f"force_many components must be {expected}, got {spec!r}")
                elif len(items) == dim + 1:
                    raw_node = items[0]
                    raw_values = items[1:]
                elif dim == 2 and len(items) == 4 and items[3] is not None:
                    raise ModelError("fz does not exist in a plane model")
                else:
                    raise ModelError(
                        f"force_many entries must be {entry_desc}, got {entry!r}")
            node = int(_check.index(raw_node, node_count, "node"))
            components = [(axis, _check.number(val, "f" + "xyz"[axis]))
                          for axis, val in enumerate(raw_values) if val is not None]
            if not components:
                raise ModelError("give at least one of fx, fy, fz")
            for axis, value in components:
                staged_entries.append((node, axis, value))
                staged_loads.append(("force", node, axis, value))
        self._check_load(staged_entries)
        self._require_geometry()
        self._loads.extend(staged_loads)

    def traction(self, group, tx=None, ty=None, tz=None):
        """Uniform traction (Pa, global axes) on a boundary group.

        Converted to the equivalent nodal forces: each node of a facet receives
        an equal share of traction x length x thickness (plane) or x area (solid).
        The conversion uses the thickness the model has when it is written.
        """
        self._require_geometry()
        values = self._components((tx, ty, tz), "t")
        facets = self.mesh._checked_facets(group, exterior=True)
        load = ("traction", group, facets, values)
        entries = self._nodal_forces(load)  # refuses a force that is not finite
        self._check_load(entries)
        self._loads.append(load)

    def _nodal_forces(self, load):
        """[(node, axis, N)] of one entry of `_loads`."""
        if load[0] == "force":
            return [load[1:]]
        _, group, facets, values = load
        forces = []
        for facet in facets:
            area = self.mesh.measure(facet) * getattr(self, "thickness", 1.0)
            for axis, value in values:
                share = _check.number(value * area / len(facet), "nodal force")
                forces += [(node, axis, share) for node in facet]
        return forces

    def _load_lines(self):
        for (node, axis), value in self._fixed.items():
            yield f"fix {node + 1} {'xyz'[axis]} {value!r}"
        for load in self._loads:
            for node, axis, value in self._nodal_forces(load):
                yield f"force {node + 1} {'xyz'[axis]} {value!r}"

    def _read(self, output, method, stderr=""):
        return results.read_mechanical(self._solver, self.mesh, output, method)


class PlaneModel(_Mechanical):
    """Plane stress on T3: linear isotropic elasticity, small-strain von Mises
    plasticity, local Mazars scalar damage or finite-strain compressible
    neo-Hookean hyperelasticity (with optional nodal Coulomb friction).
    Set plane_strain=True for linear (thermo)elastic plane strain instead,
    or axisymmetric=True for linear axisymmetric elasticity in (r, z) = (x, y),
    which rejects thickness. A non-axisymmetric plane model requires an explicit
    thickness.
    T3 elements may exhibit volumetric locking as poisson approaches 0.5.
    SI units: m, N, Pa.
    """

    _solver = "plane"

    def __init__(self, mesh, young, poisson, thickness=None, plastic=None,
                 plastic_elements=None, fractions=None, hyperelastic=False,
                 frictions=None, mazars=None, at2=None, at2_cracks=None, *,
                 at2_spectral=False, at2_platens=None, plane_strain=False,
                 axisymmetric=False):
        flag = _boolean(hyperelastic, "hyperelastic")
        spectral = _boolean(at2_spectral, "at2_spectral")
        self._plane_strain = _boolean(plane_strain, "plane_strain")
        self._axisymmetric = _boolean(axisymmetric, "axisymmetric")
        thickness_value = None if thickness is None else _check.number(
            thickness, "thickness")
        if self._axisymmetric and thickness_value is not None:
            raise ModelError("'axisymmetric' cannot be combined with thickness")
        if not self._axisymmetric and thickness_value is None:
            raise ModelError(
                "a plane model requires thickness unless axisymmetric=True")
        if self._axisymmetric and self._plane_strain:
            raise ModelError("'axisymmetric' cannot be combined with 'plane_strain'")
        if self._plane_strain and (flag or spectral or any(
                value is not None for value in (plastic, plastic_elements, mazars,
                                                at2, at2_cracks, at2_platens, frictions))):
            raise ModelError("'plane_strain' requires linear elasticity without contact")
        if self._axisymmetric and (flag or spectral or any(
                value is not None for value in (plastic, plastic_elements, mazars,
                                                at2, at2_cracks, at2_platens, frictions))):
            raise ModelError(
                "'axisymmetric' requires linear elasticity without plastic, "
                "damage, hyperelasticity or friction")
        if flag and (plastic is not None or plastic_elements is not None):
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        mazars_law = None
        if mazars is not None:
            mazars_law = _mazars_law(mazars, "mazars")
            if flag:
                raise ModelError("'mazars' cannot be combined with 'hyperelastic'")
            if plastic is not None or plastic_elements is not None:
                raise ModelError("'mazars' cannot be combined with 'plastic'")
        at2_law = None
        if at2 is not None:
            at2_law = _at2_law(at2, "at2")
            if mazars_law is not None:
                raise ModelError("'at2' cannot be combined with 'mazars'")
            if flag:
                raise ModelError("'at2' cannot be combined with 'hyperelastic'")
            if plastic is not None or plastic_elements is not None:
                raise ModelError("'at2' cannot be combined with 'plastic'")
        if spectral and at2_law is None:
            raise ModelError("at2_spectral requires at2")
        super().__init__(mesh, young, poisson, 2)
        self.thickness = thickness_value
        self._thermal = None
        self._materials = {}
        self._plastic = None
        self._plastic_elements = {}
        self._fractions = None
        self._hyperelastic = flag
        self._frictions = {}
        self._mazars = mazars_law
        self._at2 = at2_law
        self._at2_spectral = False
        self._at2_cracks = set()
        self._at2_platens = {}
        if spectral:
            self._check_at2_spectral_materials()
            self._at2_spectral = True
        if plastic is not None:
            self._plastic = _plastic_law(plastic, "plastic")
        if plastic_elements is not None:
            if self._plastic is None:
                raise ModelError("plastic_element requires a global plastic law")
            self._plastic_elements = self._parse_plastic_elements(plastic_elements)
        if frictions is not None:
            self._add_friction_batch(self._parse_frictions(frictions))
        if at2_cracks is not None:
            nodes = self._parse_at2_selection(at2_cracks, "at2_cracks")
            if at2_law is None:
                raise ModelError("at2_crack requires at2")
            self._at2_cracks = set(nodes)
        if fractions is not None:
            self._fractions = _fraction_values(fractions)
        if at2_platens is not None:
            if isinstance(at2_platens, Mapping):
                entries = list(at2_platens.items())
            else:
                if isinstance(at2_platens, (str, bytes, Set)):
                    raise ModelError(
                        "at2_platens must map nodes to signed uy values")
                try:
                    entries = list(at2_platens)
                except TypeError:
                    raise ModelError(
                        "at2_platens must map nodes to signed uy values, "
                        f"got {at2_platens!r}") from None
            for entry in entries:
                if isinstance(entry, (str, bytes, Set)):
                    raise ModelError(
                        f"at2_platens entries must be (node, uy) pairs, got {entry!r}")
                try:
                    node, value = entry
                except (TypeError, ValueError):
                    raise ModelError(
                        f"at2_platens entries must be (node, uy) pairs, got {entry!r}") from None
                self.at2_platen(node, value)

    @property
    def plane_strain(self) -> bool:
        """Whether the out-of-plane strain is constrained to zero."""
        return self._plane_strain

    @plane_strain.setter
    def plane_strain(self, value):
        flag = _boolean(value, "plane_strain")
        if flag and self._axisymmetric:
            raise ModelError("'axisymmetric' cannot be combined with 'plane_strain'")
        if flag and (self._hyperelastic or self._plastic or self._plastic_elements
                     or self._mazars or self._at2 or self._at2_spectral
                     or self._at2_cracks or self._at2_platens or self._frictions):
            raise ModelError("'plane_strain' requires linear elasticity without contact")
        self._plane_strain = flag

    @property
    def axisymmetric(self) -> bool:
        """Whether the axisymmetric (r, z) hypothesis is selected."""
        return self._axisymmetric

    @axisymmetric.setter
    def axisymmetric(self, value):
        flag = _boolean(value, "axisymmetric")
        if flag:
            if self._plane_strain:
                raise ModelError("'axisymmetric' cannot be combined with 'plane_strain'")
            if (self._hyperelastic or self._plastic is not None or self._plastic_elements
                    or self._mazars is not None or self._at2 is not None
                    or self._at2_spectral or self._at2_cracks or self._at2_platens
                    or self._frictions or self._thermal is not None):
                raise ModelError(
                    "'axisymmetric' requires linear elasticity without plastic, "
                    "damage, hyperelasticity, expansion or friction")
            if self.thickness is not None:
                raise ModelError("'axisymmetric' cannot be combined with thickness")
        else:
            if self.thickness is None:
                raise ModelError(
                    "a plane model requires thickness unless axisymmetric=True")
        self._axisymmetric = flag

    @property
    def hypothesis(self) -> str:
        """The selected two-dimensional kinematic or stress assumption."""
        if self._axisymmetric:
            return "axisymmetric"
        return "plane_strain" if self._plane_strain else "plane_stress"

    def _require_plane_stress(self, option):
        if self._plane_strain:
            raise ModelError(f"'{option}' cannot be combined with 'plane_strain'")
        if self._axisymmetric:
            raise ModelError(f"'{option}' cannot be combined with 'axisymmetric'")

    @property
    def hyperelastic(self):
        """True when the finite-strain plane-stress neo-Hookean path is selected."""
        return self._hyperelastic

    @hyperelastic.setter
    def hyperelastic(self, value):
        flag = _boolean(value, "hyperelastic")
        if flag:
            self._require_plane_stress("hyperelastic")
            if self._plastic is not None or self._plastic_elements:
                raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
            if self._thermal is not None:
                raise ModelError("'hyperelastic' cannot be combined with 'expansion'")
            if self._frictions:
                raise ModelError("'friction' cannot be combined with 'hyperelastic'")
            if self._mazars is not None:
                raise ModelError("'hyperelastic' cannot be combined with 'mazars'")
            if self._at2 is not None:
                raise ModelError("'hyperelastic' cannot be combined with 'at2'")
        self._hyperelastic = flag

    @property
    def plastic(self):
        """Global `(sy, H)` plastic law in Pa, or None for linear elasticity."""
        return self._plastic

    @plastic.setter
    def plastic(self, value):
        self._require_geometry()
        if value is None:
            if self._plastic_elements:
                raise ModelError("cannot remove the plastic law while plastic_element overrides exist")
            self._plastic = None
        else:
            self._require_plane_stress("plastic")
            if self._hyperelastic:
                raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
            if self._frictions:
                raise ModelError("'friction' cannot be combined with 'plastic'")
            if self._mazars is not None:
                raise ModelError("'plastic' cannot be combined with 'mazars'")
            if self._at2 is not None:
                raise ModelError("'plastic' cannot be combined with 'at2'")
            self._plastic = _plastic_law(value, "plastic")

    @property
    def mazars(self):
        """Global `(K0, AT, BT, AC, BC)` Mazars damage parameters, or None."""
        return self._mazars

    @mazars.setter
    def mazars(self, value):
        if value is None:
            self._mazars = None
            return
        self._require_plane_stress("mazars")
        law = _mazars_law(value, "mazars")
        if self._hyperelastic:
            raise ModelError("'mazars' cannot be combined with 'hyperelastic'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'mazars' cannot be combined with 'plastic'")
        if self._thermal is not None:
            raise ModelError("'mazars' cannot be combined with 'expansion'")
        if self._frictions:
            raise ModelError("'mazars' cannot be combined with 'friction'")
        if self._at2 is not None:
            raise ModelError("'mazars' cannot be combined with 'at2'")
        self._mazars = law

    @property
    def at2(self):
        """Global `(Gc, length, eta)` AT2 phase-field parameters, or None."""
        return self._at2

    @at2.setter
    def at2(self, value):
        if value is None:
            if self._at2_platens:
                raise ModelError(
                    "cannot remove at2 while at2_platen nodes exist")
            if self._at2_cracks:
                raise ModelError(
                    "cannot remove at2 while at2_crack nodes exist")
            if self._at2_spectral:
                raise ModelError(
                    "cannot remove at2 while at2_spectral is active")
            self._at2 = None
            return
        self._require_plane_stress("at2")
        law = _at2_law(value, "at2")
        if self._hyperelastic:
            raise ModelError("'at2' cannot be combined with 'hyperelastic'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'at2' cannot be combined with 'plastic'")
        if self._mazars is not None:
            raise ModelError("'at2' cannot be combined with 'mazars'")
        if self._thermal is not None:
            raise ModelError("'at2' cannot be combined with 'expansion'")
        if self._frictions:
            raise ModelError("'at2' cannot be combined with 'friction'")
        self._at2 = law

    def _check_at2_spectral_materials(self):
        """Requires 0 <= nu < 0.5 for the global and every assigned plane material."""
        materials = [("global", self.young, self.poisson)]
        for cell in sorted(self._materials):
            material = self._materials[cell]
            materials.append(
                (f"cell {cell} (solver element {cell + 1})",
                 material.young, material.poisson))
        for label, _young, poisson in materials:
            if not 0.0 <= poisson < 0.5:
                raise ModelError(
                    "at2_spectral requires 0 <= poisson < 0.5 for every material, "
                    f"got {poisson!r} for {label}")

    def _check_at2_spectral_material(self, material):
        """Validates one material assigned while at2_spectral is active."""
        if not 0.0 <= material.poisson < 0.5:
            raise ModelError(
                "at2_spectral requires 0 <= poisson < 0.5 for every material, "
                f"got {material.poisson!r}")

    @property
    def at2_spectral(self):
        """True when AT2 uses the plane-stress spectral strain split."""
        return self._at2_spectral

    @at2_spectral.setter
    def at2_spectral(self, value):
        flag = _boolean(value, "at2_spectral")
        if not flag and self._at2_platens:
            raise ModelError(
                "cannot disable at2_spectral while at2_platen nodes exist")
        if flag:
            if self._at2 is None:
                raise ModelError("at2_spectral requires at2")
            self._check_at2_spectral_materials()
        self._at2_spectral = flag

    @property
    def at2_gc(self):
        """AT2 fracture toughness Gc in J/m2, or None when AT2 is inactive."""
        return None if self._at2 is None else self._at2[0]

    @property
    def at2_length(self):
        """AT2 internal length in m, or None when AT2 is inactive."""
        return None if self._at2 is None else self._at2[1]

    @property
    def at2_eta(self):
        """AT2 residual stiffness eta, or None when AT2 is inactive."""
        return None if self._at2 is None else self._at2[2]

    @property
    def at2_cracks(self):
        """Sorted tuple of 0-based nodes with initial damage one."""
        return tuple(sorted(self._at2_cracks))

    @property
    def at2_crack_nodes(self):
        """Alias of `at2_cracks`."""
        return self.at2_cracks

    @at2_crack_nodes.setter
    def at2_crack_nodes(self, where):
        self.at2_cracks = where

    @at2_cracks.setter
    def at2_cracks(self, where):
        self._require_geometry()
        if where is None:
            self._at2_cracks = set()
            return
        nodes = self._parse_at2_selection(where, "at2_cracks")
        if self._at2 is None:
            raise ModelError("at2_crack requires at2")
        self._require_geometry()
        self._at2_cracks = set(nodes)

    def _parse_at2_selection(self, where, name):
        """Validates a group name, node index or iterable for at2_crack."""
        if isinstance(where, (bytes, bool, CellGroup)):
            raise ModelError(
                f"{name} must be a group name, node index or iterable of nodes")
        try:
            scalar = operator.index(where)
        except TypeError:
            scalar = None
        if scalar is not None:
            return (_check.index(scalar, len(self.mesh.points), "node"),)
        if isinstance(where, str):
            return tuple(self.mesh.nodes(where))
        if isinstance(where, Set):
            raise ModelError(
                f"{name} must be an ordered iterable of nodes or group names")
        try:
            items = tuple(where)
        except TypeError:
            raise ModelError(
                f"{name} must be a group name, node index or iterable of nodes, "
                f"got {where!r}") from None
        if not items:
            raise ModelError(f"{name} must select at least one node")
        chosen = set()
        for item in items:
            if isinstance(item, bytes):
                raise ModelError(
                    f"{name} entries must be node indices or group names")
            if isinstance(item, str):
                chosen.update(self.mesh.nodes(item))
            else:
                chosen.add(_check.index(item, len(self.mesh.points), "node"))
        return tuple(sorted(chosen))

    def at2_crack(self, where):
        """Declares nodes with initial AT2 damage d = 1.

        `where` is a boundary group name (including Gmsh groups), a 0-based
        node index or an ordered iterable of node indices or group names. The
        AT2 model must already be selected. Repeating a node is idempotent and
        the selection is stored sorted. Invalid input or a model without AT2
        raises ModelError and leaves the model unchanged.
        """
        if self._at2 is None:
            raise ModelError("at2_crack requires at2")
        self._require_geometry()
        nodes = self._parse_at2_selection(where, "at2_crack")
        self._require_geometry()
        self._at2_cracks.update(nodes)

    add_at2_crack = at2_crack
    crack = at2_crack

    @property
    def at2_platens(self):
        """Mapping of 0-based candidate node to signed upper-stop uy (m)."""
        return dict(self._at2_platens)

    @property
    def at2_platen_nodes(self):
        """Sorted 0-based nodes of the unilateral upper-stop candidates."""
        return tuple(sorted(self._at2_platens))

    def at2_platen(self, node, uy):
        """Adds a unilateral upper-stop candidate `node` with signed `uy` (m).

        The candidate is only available on the spectral AT2 path. `node` is
        a 0-based mesh node, not repeated, without a permanent y fix or a y
        nodal force (traction contributions included); x remains unrestricted.
        Returns the model for fluent chaining. Invalid input raises ModelError
        and leaves the model unchanged.
        """
        if self._at2 is None or not self._at2_spectral:
            raise ModelError("at2_platen requires at2_spectral")
        self._require_geometry()
        node = _check.index(node, len(self.mesh.points), "node")
        value = _check.number(uy, "uy")
        if node in self._at2_platens:
            raise ModelError(f"repeated at2_platen node {node}")
        if (node, 1) in self._fixed:
            raise ModelError(
                f"at2_platen node {node} cannot have a 'fix' on y")
        if any(n == node and axis == 1 for load in self._loads
               for n, axis, _ in self._nodal_forces(load)):
            raise ModelError(
                f"at2_platen node {node} cannot have a y force")
        self._at2_platens[node] = value
        return self

    def _check_load(self, entries):
        if self._at2_platens:
            for node, axis, _ in entries:
                if axis == 1 and node in self._at2_platens:
                    raise ModelError(f"at2_platen node {node} cannot have a y force")

    @property
    def fractions(self):
        """Tuple of load fractions, or None for a single full-load solve."""
        return self._fractions

    @fractions.setter
    def fractions(self, values):
        self._fractions = None if values is None else _fraction_values(values)

    @property
    def frictions(self):
        """Mapping of 0-based friction node to `(gap_m, mu)`."""
        return dict(self._frictions)

    @property
    def friction_nodes(self):
        """Sorted 0-based friction node indices."""
        return tuple(sorted(self._frictions))

    def _parse_frictions(self, values):
        entries = []
        if isinstance(values, dict):
            entries = list(values.items())
        else:
            if isinstance(values, (str, bytes, Set)):
                raise ModelError(
                    "frictions must map nodes or groups to (gap_m, mu) pairs")
            try:
                raw = list(values)
            except TypeError:
                raise ModelError(
                    "frictions must map nodes or groups to (gap_m, mu) pairs, "
                    f"got {values!r}") from None
            for entry in raw:
                if isinstance(entry, (str, bytes, Set)):
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}")
                try:
                    items = tuple(entry)
                except TypeError:
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}") from None
                if len(items) == 3:
                    where, gap, mu = items
                    entries.append((where, (gap, mu)))
                elif len(items) == 2:
                    entries.append((items[0], items[1]))
                else:
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}")
        additions = {}
        for where, spec in entries:
            pair = _friction_spec(spec, f"friction for {where!r}")
            for node in self.mesh.nodes(where):
                old = additions.get(node)
                if old is not None and old != pair:
                    raise ModelError(
                        f"conflicting friction for node {node}: {old!r} and {pair!r}")
                additions[node] = pair
        return additions

    def _add_friction_batch(self, additions):
        if not additions:
            return
        self._require_plane_stress("friction")
        if self._hyperelastic:
            raise ModelError("'friction' cannot be combined with 'hyperelastic'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._thermal is not None:
            raise ModelError("'friction' cannot be combined with 'expansion'")
        if self._mazars is not None:
            raise ModelError("'friction' cannot be combined with 'mazars'")
        if self._at2 is not None:
            raise ModelError("'friction' cannot be combined with 'at2'")
        for node, pair in additions.items():
            if any(key[0] == node and key[1] in (0, 1) for key in self._fixed):
                raise ModelError(
                    f"friction node {node} cannot have a 'fix' on x or y")
            old = self._frictions.get(node)
            if old is not None and old != pair:
                raise ModelError(
                    f"conflicting friction for node {node}: {old!r} and {pair!r}")
        merged = dict(self._frictions)
        merged.update(additions)
        if len(merged) > 128:
            raise ModelError(
                f"at most 128 friction nodes are accepted, got {len(merged)}")
        self._require_geometry()
        self._frictions = merged

    def _check_fix(self, nodes, axes):
        if self._frictions and any(axis in (0, 1) for axis in axes):
            for node in nodes:
                if node in self._frictions:
                    raise ModelError(
                        f"friction node {node} cannot have a 'fix' on x or y")
        if self._at2_platens and 1 in axes:
            for node in nodes:
                if node in self._at2_platens:
                    raise ModelError(
                        f"at2_platen node {node} cannot have a 'fix' on y")

    def friction(self, where, gap=None, mu=None, *, gap_m=None):
        """Declares nodal unilateral Coulomb contact on nodes selected by `where`.

        `where` is a boundary group name (including Gmsh groups), a 0-based node
        index or an iterable of 0-based node indices. `gap` (or `gap_m`) is the
        initial normal clearance in m and `mu` the Coulomb coefficient; both are
        finite and non-negative. Repeating the same condition on a node is
        idempotent; changing it raises ModelError. A friction node cannot have a
        `fix` on x or y, and at most 128 friction nodes are accepted. The model
        is unchanged when this call raises ModelError.
        """
        if gap_m is not None:
            if gap is not None:
                raise ModelError("give either gap or gap_m, not both")
            gap = gap_m
        if gap is None or mu is None:
            raise ModelError("friction needs both a gap (m) and a coefficient mu")
        self._require_geometry()
        pair = _friction_spec((gap, mu), f"friction for {where!r}")
        additions = {node: pair for node in self.mesh.nodes(where)}
        self._add_friction_batch(additions)

    add_friction = friction

    @property
    def plastic_elements(self):
        """Mapping of 0-based cell index to its `(sy, H)` override."""
        return dict(self._plastic_elements)

    def _parse_plastic_elements(self, values):
        if isinstance(values, dict):
            entries = list(values.items())
        else:
            try:
                entries = list(values)
            except TypeError:
                raise ModelError(
                    f"plastic_elements must map cells to (sy, H) pairs, got {values!r}") from None
        parsed = {}
        for entry in entries:
            try:
                cell, law = entry
            except (TypeError, ValueError):
                raise ModelError(
                    f"plastic_elements entries must be (cell, (sy, H)), got {entry!r}") from None
            index = _check.index(cell, len(self.mesh.cells), "cell")
            if index in parsed:
                raise ModelError(f"duplicate plastic_element for cell {index}")
            parsed[index] = _plastic_law(law, f"plastic_element for cell {index}")
        return parsed

    def plastic_element(self, cell, plastic):
        """Sets the `(sy, H)` plastic override of one 0-based cell.

        A global `plastic` law is required. Repeating the same law is allowed;
        changing an existing override raises ModelError and leaves the model
        unchanged.
        """
        self._require_plane_stress("plastic_element")
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._mazars is not None:
            raise ModelError("'plastic' cannot be combined with 'mazars'")
        if self._at2 is not None:
            raise ModelError("'plastic' cannot be combined with 'at2'")
        if self._plastic is None:
            raise ModelError("plastic_element requires a global plastic law")
        self._require_geometry()
        index = _check.index(cell, len(self.mesh.cells), "cell")
        law = _plastic_law(plastic, f"plastic_element for cell {index}")
        old = self._plastic_elements.get(index)
        if old is not None and old != law:
            raise ModelError(
                f"conflicting plastic law for cell {index} (solver element {index + 1}): "
                f"{old!r} and {law!r}")
        self._plastic_elements[index] = law

    def assign_plastic(self, group, plastic):
        """Assigns the `(sy, H)` plastic override to every cell of a CellGroup."""
        self._require_plane_stress("plastic_element")
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._mazars is not None:
            raise ModelError("'plastic' cannot be combined with 'mazars'")
        if self._at2 is not None:
            raise ModelError("'plastic' cannot be combined with 'at2'")
        if self._plastic is None:
            raise ModelError("plastic_element requires a global plastic law")
        if not isinstance(group, CellGroup):
            raise ModelError("group must be a catory.CellGroup")
        if group.mesh is not self.mesh:
            raise ModelError("cell group belongs to another mesh (same Mesh object required)")
        law = _plastic_law(plastic, "plastic_element")
        self._require_geometry()
        indices = group._indices_for(self._bound_geometry)
        for cell in indices:
            old = self._plastic_elements.get(cell)
            if old is not None and old != law:
                raise ModelError(
                    f"conflicting plastic law for cell {cell} (solver element {cell + 1}): "
                    f"{old!r} and {law!r}")
        for cell in indices:
            self._plastic_elements[cell] = law

    def assign_material(self, group, material):
        """Assigns isotropic `material` to every cell of `group`.

        `group` is a `CellGroup` on this exact mesh. `material` must provide
        `young` and `poisson`. The global material stays as the fallback for
        cells without an assignment. Repeating the same material on a cell is
        allowed; a different material on an already assigned cell raises
        ModelError and leaves the model unchanged.
        """
        _assign_material(
            self, self._materials, group, material,
            ("young", "poisson"), "plane",
            check=self._check_at2_spectral_material
            if self._at2_spectral else None)

    def thermal_expansion(self, result, *, alpha=None, reference, unit="K"):
        """Adds isotropic thermal strain alpha * (T - reference) to the solve.

        `result` is the result of `ThermalModel.solve()` on the same mesh with
        the same ordered nodes and cells. With `alpha` given, this scalar is
        the global coefficient in 1/K and a material's `alpha` overrides it on
        its cells. With `alpha=None`, every cell must have an assigned material
        with an `alpha`. `reference` is in `unit` ("K" or "degC") and the
        temperature field is converted to that unit when needed. Invalid input
        raises ModelError and leaves the model unchanged.
        """
        if self._axisymmetric:
            raise ModelError("'expansion' cannot be combined with 'axisymmetric'")
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'expansion'")
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'expansion'")
        if self._mazars is not None:
            raise ModelError("'expansion' cannot be combined with 'mazars'")
        if self._at2 is not None:
            raise ModelError("'expansion' cannot be combined with 'at2'")
        if not isinstance(result, results.ThermalResult):
            raise ModelError("thermal_expansion needs the result of ThermalModel.solve()")
        if unit not in ("K", "degC"):
            raise ModelError("unit must be 'K' or 'degC'")
        if getattr(result, "temperature_unit", None) not in ("K", "degC"):
            raise ModelError("thermal result has an unknown temperature unit")
        self._check_thermal_mesh(result)
        values = result.temperature
        if not isinstance(values, (list, tuple)) or len(values) != len(self.mesh.points):
            raise ModelError("thermal result does not have one temperature per mesh node")
        if alpha is not None:
            alpha = _check.number(alpha, "alpha")
            default_alpha = alpha
        else:
            for cell in range(len(self.mesh.cells)):
                material = self._materials.get(cell)
                if material is None or material.alpha is None:
                    raise ModelError(
                        "alpha is omitted: every cell needs an assigned material with alpha "
                        f"(cell {cell} has none)")
            default_alpha = self._materials[0].alpha
        reference = _check.number(reference, "reference")
        field = []
        for value in values:
            temperature = _check.number(value, "temperature")
            if result.temperature_unit == "K" and unit == "degC":
                temperature = temperature - 273.15
            elif result.temperature_unit == "degC" and unit == "K":
                temperature = temperature + 273.15
            field.append(_check.number(temperature, "converted temperature"))
        self._check_thermal_mesh(result)
        self._thermal = (default_alpha, reference, tuple(field))

    def _read(self, output, method, stderr=""):
        if self._at2 is not None:
            expected = self._fractions if self._fractions is not None else (1.0,)
            materials = []
            for cell in range(len(self.mesh.cells)):
                material = self._materials.get(cell)
                if material is None:
                    materials.append((self.young, self.poisson))
                else:
                    materials.append((material.young, material.poisson))
            loads = {}
            for load in self._loads:
                for node, axis, value in self._nodal_forces(load):
                    loads.setdefault((node, axis), []).append(value)
            history, mechanics = results.parse_at2_output(
                output, expected, mesh=self.mesh,
                gc=self._at2[0], length=self._at2[1], eta=self._at2[2],
                thickness=self.thickness, materials=tuple(materials),
                fixed=self._fixed, cracks=tuple(sorted(self._at2_cracks)),
                forces={key: math.fsum(values) for key, values in loads.items()},
                spectral=self._at2_spectral, platens=self._at2_platens)
            result = results.read_mechanical(
                self._solver, self.mesh, mechanics, method)
            final = history[-1]
            if (result.iterations != final.linear_iterations
                    or result.residual != final.mechanical_residual):
                raise OutputError(
                    "final AT2 fraction disagrees with the solver line: "
                    f"({final.linear_iterations!r}, {final.mechanical_residual!r}) "
                    f"instead of ({result.iterations!r}, {result.residual!r})")
            results.verify_at2_final(
                result, final, self.mesh, materials,
                spectral=self._at2_spectral, platens=self._at2_platens)
            result.fraction_history = history
            result.damage = [node.damage for node in final.nodes]
            result.mean_g = [element.mean_g for element in final.elements]
            result.kappa = []
            self._check_final_balance(result, final, "AT2")
            return result
        if self._mazars is not None:
            result = results.read_mechanical(self._solver, self.mesh, output, method)
            expected = self._fractions if self._fractions is not None else (1.0,)
            rx_terms = [result.reaction[node][0]
                        for (node, axis), value in self._fixed.items()
                        if axis == 0 and value != 0.0]
            fy_terms = [result.reaction[node][1]
                        for (node, axis), value in self._fixed.items()
                        if axis == 1 and value != 0.0]
            expected_reactions = (
                sum(rx_terms), sum(fy_terms),
                max(sum(abs(value) for value in rx_terms),
                    sum(abs(value) for value in fy_terms)))
            history = results.parse_mazars_history(
                stderr, expected, elements=len(self.mesh.cells),
                parameters=self._mazars,
                expected_final_reactions=expected_reactions)
            final = history[-1]
            if (result.iterations != final.iterations
                    or result.residual != final.accepted_residual_norm):
                raise OutputError(
                    "final Mazars fraction disagrees with the solver line: "
                    f"({final.iterations!r}, {final.accepted_residual_norm!r}) "
                    f"instead of ({result.iterations!r}, {result.residual!r})")
            result.fraction_history = history
            result.damage = [element.damage for element in final.elements]
            result.kappa = [element.kappa for element in final.elements]
            self._check_mazars_balance(result, final)
            return result
        if self._frictions:
            result = results.read_mechanical(self._solver, self.mesh, output, method)
            expected = self._fractions if self._fractions is not None else (1.0,)
            specs = tuple((node, gap, mu)
                          for node, (gap, mu) in sorted(self._frictions.items()))
            rx_terms = [result.reaction[node][0]
                        for (node, axis), value in self._fixed.items()
                        if axis == 0 and value != 0.0]
            fy_terms = [result.reaction[node][1]
                        for (node, axis), value in self._fixed.items()
                        if axis == 1 and value != 0.0]
            expected_reactions = (
                sum(rx_terms), sum(fy_terms),
                max(sum(abs(value) for value in rx_terms),
                    sum(abs(value) for value in fy_terms)))
            history = results.parse_friction_history(
                stderr, expected, specs, displacement=result.displacement,
                expected_final_reactions=expected_reactions)
            result.fraction_history = history
            return result
        if self._fractions is not None:
            expected = self._fractions
        elif self._plastic is not None or self._hyperelastic:
            expected = (1.0,)
        else:
            expected = ()
        history = results.parse_fraction_history(
            stderr, expected, plastic=self._plastic is not None,
            hyperelastic=self._hyperelastic,
            auxetic=self._hyperelastic and (
                (len(self._materials) < len(self.mesh.cells) and self.poisson < 0)
                or any(m.poisson < 0 for m in self._materials.values())))
        result = results.read_mechanical(
            self._solver, self.mesh, output, method, fraction_history=history,
            plane_strain=self._plane_strain, axisymmetric=self._axisymmetric)
        if self._plastic is not None:
            result.plastic_strain, result.equivalent_plastic_strain = self._plastic_fields(result)
        elif not self._hyperelastic and not self._axisymmetric:
            _linear_balance.verify_plane_linear(self, result)
        return result

    def _check_mazars_balance(self, result, final):
        """Checks final Mazars diagnostics against loads, reactions and equilibrium."""
        self._check_final_balance(result, final, "Mazars")

    def _check_final_balance(self, result, final, label):
        """Checks final load fraction against loads, reactions and equilibrium."""
        nodes = len(self.mesh.points)
        raw = {}
        for load in self._loads:
            for node, axis, value in self._nodal_forces(load):
                raw.setdefault((node, axis), []).append(value)
        scaled = [[0.0, 0.0] for _ in range(nodes)]
        for (node, axis), values in raw.items():
            scaled[node][axis] = math.fsum(values) * final.fraction
        fixed = set(self._fixed)
        fixed.update((node, 1) for node in self._at2_platens)
        force_x = [0.0] * nodes
        force_y = [0.0] * nodes
        force_terms = [0.0] * nodes
        moment_terms = [0.0] * nodes
        for node in range(nodes):
            point = self.mesh.points[node]
            for axis in (0, 1):
                external = scaled[node][axis]
                if (node, axis) in fixed:
                    value = result.reaction[node][axis] + external
                else:
                    value = external
                if axis == 0:
                    force_x[node] = value
                else:
                    force_y[node] = value
            force_terms[node] = (
                abs(force_x[node]) + abs(force_y[node])
                + abs(result.reaction[node][0]) + abs(result.reaction[node][1]))
            moment_terms[node] = (
                abs(point[0] * force_y[node]) + abs(point[1] * force_x[node]))
        values = (
            ("sum_fx_N", math.fsum(force_x), math.fsum(force_terms)),
            ("sum_fy_N", math.fsum(force_y), math.fsum(force_terms)),
            ("sum_mz_Nm",
             math.fsum(self.mesh.points[node][0] * force_y[node]
                       - self.mesh.points[node][1] * force_x[node]
                       for node in range(nodes)),
             math.fsum(moment_terms)),
        )
        for name, computed, terms in values:
            reported = result.equilibrium[name]
            scale = max(abs(computed), abs(reported), terms, 1e-300)
            if abs(reported - computed) > 1e-7 * scale:
                raise OutputError(
                    f"{label} equilibrium {name} {reported!r} disagrees with "
                    f"solved loads and reactions {computed!r}")

    def _plastic_fields(self, result):
        """Recovers eps_p and p per cell from displacements and stresses.

        eps_p = B u - D^{-1} sigma - thermal strain, with the plane-stress zz
        closure eps_p_zz = -(eps_p_xx + eps_p_yy). The returned three-component
        plastic strain is (eps_p_xx, eps_p_yy, eps_p_xy) in tensor shear, and
        p = sqrt(2/3 eps_p : eps_p) contracts the full 3D tensor.
        """
        mesh = self.mesh
        nodes = mesh.points
        u = result.displacement
        plastic = []
        equivalent = []
        for cell, tri in enumerate(mesh.cells):
            material = self._materials.get(cell)
            young = material.young if material is not None else self.young
            poisson = material.poisson if material is not None else self.poisson
            alpha = 0.0
            if self._thermal is not None:
                alpha = (material.alpha if material is not None and material.alpha is not None
                         else self._thermal[0])
            a, b, c = tri
            x0, y0 = nodes[a]
            dx1 = nodes[b][0] - x0
            dy1 = nodes[b][1] - y0
            dx2 = nodes[c][0] - x0
            dy2 = nodes[c][1] - y0
            size = max(abs(dx1), abs(dy1), abs(dx2), abs(dy2))
            ux = dx1 / size
            uy = dy1 / size
            vx = dx2 / size
            vy = dy2 / size
            twice = ux * vy - uy * vx
            gx1, gx2 = vy / twice, -uy / twice
            gy1, gy2 = -vx / twice, ux / twice
            dux1 = u[b][0] - u[a][0]
            duy1 = u[b][1] - u[a][1]
            dux2 = u[c][0] - u[a][0]
            duy2 = u[c][1] - u[a][1]
            exx = (gx1 * dux1 + gx2 * dux2) / size
            eyy = (gy1 * duy1 + gy2 * duy2) / size
            gxy = (gy1 * dux1 + gx1 * duy1 + gy2 * dux2 + gx2 * duy2) / size
            if self._thermal is not None:
                reference = self._thermal[1]
                temperature = self._thermal[2]
                mean = ((temperature[a] - reference) + (temperature[b] - reference)
                        + (temperature[c] - reference)) / 3.0
                thermal_strain = alpha * mean
                exx -= thermal_strain
                eyy -= thermal_strain
            sxx, syy, sxy = result.stress[cell]
            eps_el_xx = (sxx - poisson * syy) / young
            eps_el_yy = (syy - poisson * sxx) / young
            eps_el_xy = (1.0 + poisson) / young * sxy
            epxx = exx - eps_el_xx
            epyy = eyy - eps_el_yy
            epxy = 0.5 * gxy - eps_el_xy
            epzz = -(epxx + epyy)
            norm = (epxx * epxx + epyy * epyy + epzz * epzz + 2.0 * epxy * epxy)
            plastic.append((epxx, epyy, epxy))
            equivalent.append(math.sqrt(2.0 / 3.0 * norm))
        return plastic, equivalent

    def _lines(self):
        if self._at2_spectral:
            self._check_at2_spectral_materials()
        if self._axisymmetric:
            if self.thickness is not None:
                raise ModelError("'axisymmetric' cannot be combined with thickness")
        else:
            if self.thickness is None:
                raise ModelError(
                    "a plane model requires thickness unless axisymmetric=True")
            yield f"thickness {self.thickness!r}"
        yield f"material {self.young!r} {self.poisson!r}"
        if self._axisymmetric:
            yield "axisymmetric"
        if self._plane_strain:
            yield "plane_strain"
        if self._hyperelastic:
            yield "hyperelastic"
        if self._thermal is not None:
            alpha, reference, _ = self._thermal
            yield f"expansion {alpha!r} {reference!r}"
        if self._mazars is not None:
            yield "mazars " + " ".join(repr(value) for value in self._mazars)
        if self._at2 is not None:
            keyword = "at2_spectral" if self._at2_spectral else "at2"
            yield keyword + " " + " ".join(repr(value) for value in self._at2)
            for node in sorted(self._at2_cracks):
                yield f"at2_crack {node + 1}"
            for node in sorted(self._at2_platens):
                yield f"at2_platen {node + 1} {self._at2_platens[node]!r}"
        if self._plastic is not None:
            sy, hardening = self._plastic
            yield f"plastic {sy!r} {hardening!r}"
        if self._fractions is not None:
            yield "fractions " + " ".join(repr(v) for v in self._fractions)
        for cell in sorted(self._materials):
            material = self._materials[cell]
            yield f"material_element {cell + 1} {material.young!r} {material.poisson!r}"
        if self._thermal is not None:
            for cell in sorted(self._materials):
                material = self._materials[cell]
                if material.alpha is not None:
                    yield f"expansion_element {cell + 1} {material.alpha!r}"
        for cell in sorted(self._plastic_elements):
            sy, hardening = self._plastic_elements[cell]
            yield f"plastic_element {cell + 1} {sy!r} {hardening!r}"
        for node in sorted(self._frictions):
            gap, mu = self._frictions[node]
            yield f"friction {node + 1} {gap!r} {mu!r}"
        yield from self._mesh_lines()
        if self._thermal is not None:
            for i, value in enumerate(self._thermal[2], 1):
                yield f"temperature {i} {value!r}"
        yield from self._load_lines()


class SolidModel(_Mechanical):
    """3D elasticity on T4: linear isotropic elasticity (with optional
    unidirectional thermal expansion), small-strain von Mises plasticity with
    linear isotropic hardening, finite-strain compressible neo-Hookean
    hyperelasticity, or nodal unilateral Coulomb friction.
    SI units: m, N, Pa. Elastic properties are global by default and may be
    assigned per T4 cell or CellGroup with `assign_material`; thermal expansion
    coefficients and plastic laws may also be overridden per cell or CellGroup;
    loads and supports compose through mesh boundary groups. Per-element
    materials cannot be combined with plasticity, hyperelasticity or friction.
    Thermal expansion is restricted to linear elasticity and cannot be combined
    with plasticity, hyperelasticity or friction. Final accepted `plastic_strain`
    uses tensor shears (XX YY ZZ XY YZ XZ). `equivalent_plastic_strain` and its
    alias `accumulated_plastic_strain` hold the solver's cumulative p. Older
    solid binaries without --plastic-state leave these fields empty.
    """

    _solver = "solid"

    def __init__(self, mesh, young, poisson, fractions=None, hyperelastic=False,
                 frictions=None, plastic=None, plastic_elements=None):
        flag = _boolean(hyperelastic, "hyperelastic")
        if flag and (plastic is not None or plastic_elements is not None):
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        super().__init__(mesh, young, poisson, 3)
        self._fractions = None
        self._materials = {}
        self._hyperelastic = flag
        self._thermal = None
        self._frictions = {}
        self._plastic = None
        self._plastic_elements = {}
        if plastic is not None:
            self._plastic = _plastic_law(plastic, "plastic")
        if plastic_elements is not None:
            if self._plastic is None:
                raise ModelError("plastic_element requires a global plastic law")
            self._plastic_elements = self._parse_plastic_elements(plastic_elements)
        if frictions is not None:
            self._add_friction_batch(self._parse_frictions(frictions))
        if fractions is not None:
            self._fractions = _fraction_values(fractions)

    @property
    def hyperelastic(self):
        """True when the finite-strain 3D neo-Hookean path is selected."""
        return self._hyperelastic

    @hyperelastic.setter
    def hyperelastic(self, value):
        flag = _boolean(value, "hyperelastic")
        if flag:
            if self._plastic is not None or self._plastic_elements:
                raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
            if self._thermal is not None:
                raise ModelError("'hyperelastic' cannot be combined with 'expansion'")
            if self._frictions:
                raise ModelError("'friction' cannot be combined with 'hyperelastic'")
            if self._materials:
                raise ModelError("'material_element' cannot be combined with 'hyperelastic'")
        self._hyperelastic = flag

    @property
    def plastic(self):
        """Global `(sy, H)` plastic law in Pa, or None for linear elasticity."""
        return self._plastic

    @plastic.setter
    def plastic(self, value):
        self._require_geometry()
        if value is None:
            if self._plastic_elements:
                raise ModelError(
                    "cannot remove the plastic law while plastic_element overrides exist")
            self._plastic = None
        else:
            if self._hyperelastic:
                raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
            if self._thermal is not None:
                raise ModelError("'plastic' cannot be combined with 'expansion'")
            if self._frictions:
                raise ModelError("'friction' cannot be combined with 'plastic'")
            if self._materials:
                raise ModelError("'material_element' cannot be combined with 'plastic'")
            self._plastic = _plastic_law(value, "plastic")

    @property
    def plastic_elements(self):
        """Mapping of 0-based T4 cell index to its `(sy, H)` override."""
        return dict(self._plastic_elements)

    def _parse_plastic_elements(self, values):
        if isinstance(values, Mapping):
            entries = list(values.items())
        else:
            if isinstance(values, (str, bytes, Set)):
                raise ModelError(
                    f"plastic_elements must map cells to (sy, H) pairs, got {values!r}")
            try:
                entries = list(values)
            except TypeError:
                raise ModelError(
                    f"plastic_elements must map cells to (sy, H) pairs, got {values!r}") from None
        parsed = {}
        for entry in entries:
            if isinstance(entry, (str, bytes, Set)):
                raise ModelError(
                    f"plastic_elements entries must be (cell, (sy, H)), got {entry!r}")
            try:
                cell, law = entry
            except (TypeError, ValueError):
                raise ModelError(
                    f"plastic_elements entries must be (cell, (sy, H)), got {entry!r}") from None
            index = _check.index(cell, len(self.mesh.cells), "cell")
            if index in parsed:
                raise ModelError(f"duplicate plastic_element for cell {index}")
            parsed[index] = _plastic_law(law, f"plastic_element for cell {index}")
        return parsed

    def plastic_element(self, cell, plastic):
        """Sets the `(sy, H)` plastic override of one 0-based T4 cell.

        A global `plastic` law is required. Repeating the same law is allowed;
        changing an existing override raises ModelError and leaves the model
        unchanged.
        """
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        if self._thermal is not None:
            raise ModelError("'plastic' cannot be combined with 'expansion'")
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._materials:
            raise ModelError("'material_element' cannot be combined with 'plastic'")
        if self._plastic is None:
            raise ModelError("plastic_element requires a global plastic law")
        self._require_geometry()
        index = _check.index(cell, len(self.mesh.cells), "cell")
        law = _plastic_law(plastic, f"plastic_element for cell {index}")
        old = self._plastic_elements.get(index)
        if old is not None and old != law:
            raise ModelError(
                f"conflicting plastic law for cell {index} (solver element {index + 1}): "
                f"{old!r} and {law!r}")
        self._plastic_elements[index] = law

    def assign_plastic(self, group, plastic):
        """Assigns the `(sy, H)` plastic override to every cell of a CellGroup."""
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'plastic'")
        if self._thermal is not None:
            raise ModelError("'plastic' cannot be combined with 'expansion'")
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._materials:
            raise ModelError("'material_element' cannot be combined with 'plastic'")
        if self._plastic is None:
            raise ModelError("plastic_element requires a global plastic law")
        if not isinstance(group, CellGroup):
            raise ModelError("group must be a catory.CellGroup")
        if group.mesh is not self.mesh:
            raise ModelError("cell group belongs to another mesh (same Mesh object required)")
        law = _plastic_law(plastic, "plastic_element")
        self._require_geometry()
        indices = group._indices_for(self._bound_geometry)
        for cell in indices:
            old = self._plastic_elements.get(cell)
            if old is not None and old != law:
                raise ModelError(
                    f"conflicting plastic law for cell {cell} (solver element {cell + 1}): "
                    f"{old!r} and {law!r}")
        for cell in indices:
            self._plastic_elements[cell] = law

    def assign_material(self, group, material):
        """Assigns isotropic `material` to every cell of `group`.

        `group` is a `CellGroup` on this exact mesh. `material` must provide
        `young` and `poisson`. The global material stays as the fallback for
        cells without an assignment. Repeating the same material on a cell is
        allowed; a different material on an already assigned cell raises
        ModelError and leaves the model unchanged. Per-element materials are
        restricted to linear elasticity (with optional thermal expansion) and
        cannot be combined with plasticity, hyperelasticity or friction.
        """
        if self._hyperelastic:
            raise ModelError("'material_element' cannot be combined with 'hyperelastic'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'material_element' cannot be combined with 'plastic'")
        if self._frictions:
            raise ModelError("'material_element' cannot be combined with 'friction'")
        _assign_material(
            self, self._materials, group, material,
            ("young", "poisson"), "solid")

    @property
    def fractions(self):
        """Tuple of load fractions, or None for a single full-load solve."""
        return self._fractions

    @fractions.setter
    def fractions(self, values):
        self._fractions = None if values is None else _fraction_values(values)

    @property
    def frictions(self):
        """Mapping of 0-based friction node to `(gap_m, mu)`."""
        return dict(self._frictions)

    @property
    def friction_nodes(self):
        """Sorted 0-based friction node indices."""
        return tuple(sorted(self._frictions))

    def _parse_frictions(self, values):
        entries = []
        if isinstance(values, dict):
            entries = list(values.items())
        else:
            if isinstance(values, (str, bytes, Set)):
                raise ModelError(
                    "frictions must map nodes or groups to (gap_m, mu) pairs")
            try:
                raw = list(values)
            except TypeError:
                raise ModelError(
                    "frictions must map nodes or groups to (gap_m, mu) pairs, "
                    f"got {values!r}") from None
            for entry in raw:
                if isinstance(entry, (str, bytes, Set)):
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}")
                try:
                    items = tuple(entry)
                except TypeError:
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}") from None
                if len(items) == 3:
                    where, gap, mu = items
                    entries.append((where, (gap, mu)))
                elif len(items) == 2:
                    entries.append((items[0], items[1]))
                else:
                    raise ModelError(
                        f"frictions entries must be (where, gap_m, mu) or (where, (gap_m, mu)), got {entry!r}")
        additions = {}
        for where, spec in entries:
            pair = _friction_spec(spec, f"friction for {where!r}")
            for node in self.mesh.nodes(where):
                old = additions.get(node)
                if old is not None and old != pair:
                    raise ModelError(
                        f"conflicting friction for node {node}: {old!r} and {pair!r}")
                additions[node] = pair
        return additions

    def _add_friction_batch(self, additions):
        if not additions:
            return
        if self._hyperelastic:
            raise ModelError("'friction' cannot be combined with 'hyperelastic'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'friction' cannot be combined with 'plastic'")
        if self._thermal is not None:
            raise ModelError("'friction' cannot be combined with 'expansion'")
        if self._materials:
            raise ModelError("'material_element' cannot be combined with 'friction'")
        for node, pair in additions.items():
            if any(key[0] == node for key in self._fixed):
                raise ModelError(
                    f"friction node {node} cannot have a 'fix' on x, y or z")
            old = self._frictions.get(node)
            if old is not None and old != pair:
                raise ModelError(
                    f"conflicting friction for node {node}: {old!r} and {pair!r}")
        merged = dict(self._frictions)
        merged.update(additions)
        if len(merged) > 128:
            raise ModelError(
                f"at most 128 friction nodes are accepted, got {len(merged)}")
        self._require_geometry()
        self._frictions = merged

    def _check_fix(self, nodes, axes):
        if self._frictions:
            for node in nodes:
                if node in self._frictions:
                    raise ModelError(
                        f"friction node {node} cannot have a 'fix' on x, y or z")

    def friction(self, where, gap=None, mu=None, *, gap_m=None):
        """Declares nodal unilateral Coulomb contact on nodes selected by `where`.

        `where` is a boundary group name (including Gmsh groups), a 0-based node
        index or an iterable of 0-based node indices. `gap` (or `gap_m`) is the
        initial normal clearance in m and `mu` the Coulomb coefficient; both are
        finite and non-negative. Repeating the same condition on a node is
        idempotent; changing it raises ModelError. A friction node cannot have a
        `fix` on x, y or z, and at most 128 friction nodes are accepted. The
        model is unchanged when this call raises ModelError.
        """
        if gap_m is not None:
            if gap is not None:
                raise ModelError("give either gap or gap_m, not both")
            gap = gap_m
        if gap is None or mu is None:
            raise ModelError("friction needs both a gap (m) and a coefficient mu")
        self._require_geometry()
        pair = _friction_spec((gap, mu), f"friction for {where!r}")
        additions = {node: pair for node in self.mesh.nodes(where)}
        self._add_friction_batch(additions)

    add_friction = friction

    def _effective_expansion(self):
        """Cell -> alpha overrides: assigned material alpha, explicit wins."""
        overrides = {}
        for cell in range(len(self.mesh.cells)):
            material = self._materials.get(cell)
            if material is not None and material.alpha is not None:
                overrides[cell] = material.alpha
        overrides.update(self._thermal[3])
        return overrides

    @property
    def expansion_elements(self):
        """Mapping of 0-based T4 cell index to its effective `alpha` (1/K)."""
        if self._thermal is None:
            return {}
        return self._effective_expansion()

    def _parse_expansion_elements(self, values):
        if isinstance(values, Mapping):
            entries = list(values.items())
        else:
            if isinstance(values, (str, bytes, Set)):
                raise ModelError(
                    f"element_alpha must map cells or CellGroups to alpha values, got {values!r}")
            try:
                entries = list(values)
            except TypeError:
                raise ModelError(
                    f"element_alpha must map cells or CellGroups to alpha values, got {values!r}") from None
        parsed = {}
        for entry in entries:
            if isinstance(entry, (str, bytes, Set)):
                raise ModelError(
                    f"element_alpha entries must be (cell_or_group, alpha), got {entry!r}")
            try:
                target, raw_alpha = entry
            except (TypeError, ValueError):
                raise ModelError(
                    f"element_alpha entries must be (cell_or_group, alpha), got {entry!r}") from None
            if isinstance(target, CellGroup):
                if target.mesh is not self.mesh:
                    raise ModelError(
                        "cell group belongs to another mesh (same Mesh object required)")
                cells = target._indices_for(self._bound_geometry)
                value = _check.number(raw_alpha, "element_alpha")
            else:
                index = _check.index(target, len(self.mesh.cells), "cell")
                cells = (index,)
                value = _check.number(raw_alpha, f"element_alpha for cell {index}")
            for cell in cells:
                old = parsed.get(cell)
                if old is not None:
                    raise ModelError(
                        f"duplicate element_alpha for cell {cell} (solver element {cell + 1})")
                parsed[cell] = value
        return parsed

    def thermal_expansion(self, result, *, alpha=None, reference, unit="K",
                          element_alpha=None):
        """Adds isotropic thermal strain alpha * (T - reference) to the solve.

        `result` is the result of `ThermalModel.solve()` on the same 3D T4 mesh
        with the same ordered nodes and cells. With `alpha` given, this scalar
        is the global coefficient in 1/K and `element_alpha` (optional mapping
        or iterable of `(cell_or_group, alpha)`) overrides it on specific T4
        cells. With `alpha=None`, `element_alpha` must cover every cell of the
        mesh. `reference` is in `unit` ("K" or "degC") and the nodal
        temperature field is converted to that unit when needed. Calling
        `thermal_expansion()` again replaces the previous thermal configuration
        and any per-cell overrides. Invalid input or an incompatible
        constitutive option raises ModelError and leaves the model unchanged.
        """
        if self._frictions:
            raise ModelError("'friction' cannot be combined with 'expansion'")
        if self._hyperelastic:
            raise ModelError("'hyperelastic' cannot be combined with 'expansion'")
        if self._plastic is not None or self._plastic_elements:
            raise ModelError("'plastic' cannot be combined with 'expansion'")
        if not isinstance(result, results.ThermalResult):
            raise ModelError("thermal_expansion needs the result of ThermalModel.solve()")
        if unit not in ("K", "degC"):
            raise ModelError("unit must be 'K' or 'degC'")
        if getattr(result, "temperature_unit", None) not in ("K", "degC"):
            raise ModelError("thermal result has an unknown temperature unit")
        self._check_thermal_mesh(result)
        values = result.temperature
        if not isinstance(values, (list, tuple)) or len(values) != len(self.mesh.points):
            raise ModelError("thermal result does not have one temperature per mesh node")
        overrides = ({} if element_alpha is None
                     else self._parse_expansion_elements(element_alpha))
        if alpha is not None:
            default_alpha = _check.number(alpha, "alpha")
        else:
            for cell in range(len(self.mesh.cells)):
                material = self._materials.get(cell)
                has_material_alpha = material is not None and material.alpha is not None
                if cell not in overrides and not has_material_alpha:
                    raise ModelError(
                        "alpha is omitted: every cell needs an element_alpha override "
                        "or an assigned material with alpha "
                        f"(cell {cell} has none)")
            if 0 in overrides:
                default_alpha = overrides[0]
            else:
                default_alpha = self._materials[0].alpha
        reference = _check.number(reference, "reference")
        field = []
        for value in values:
            temperature = _check.number(value, "temperature")
            if result.temperature_unit == "K" and unit == "degC":
                temperature = temperature - 273.15
            elif result.temperature_unit == "degC" and unit == "K":
                temperature = temperature + 273.15
            field.append(_check.number(temperature, "converted temperature"))
        self._check_thermal_mesh(result)
        self._thermal = (default_alpha, reference, tuple(field), overrides)

    def expansion_element(self, cell, alpha):
        """Sets the `alpha` (1/K) override of one 0-based T4 cell.

        Requires `thermal_expansion()` to be configured first. Repeating the
        same value is allowed; changing an existing override raises ModelError
        and leaves the model unchanged.
        """
        if self._thermal is None:
            raise ModelError("expansion_element requires thermal_expansion()")
        self._require_geometry()
        index = _check.index(cell, len(self.mesh.cells), "cell")
        value = _check.number(alpha, f"expansion_element for cell {index}")
        overrides = self._thermal[3]
        old = overrides.get(index)
        if old is not None and old != value:
            raise ModelError(
                f"conflicting expansion_element for cell {index} "
                f"(solver element {index + 1}): {old!r} and {value!r}")
        overrides[index] = value

    def assign_expansion(self, group, alpha):
        """Assigns the `alpha` (1/K) override to every cell of a CellGroup."""
        if self._thermal is None:
            raise ModelError("expansion_element requires thermal_expansion()")
        if not isinstance(group, CellGroup):
            raise ModelError("group must be a catory.CellGroup")
        if group.mesh is not self.mesh:
            raise ModelError("cell group belongs to another mesh (same Mesh object required)")
        value = _check.number(alpha, "expansion_element")
        overrides = self._thermal[3]
        self._require_geometry()
        indices = group._indices_for(self._bound_geometry)
        for cell in indices:
            old = overrides.get(cell)
            if old is not None and old != value:
                raise ModelError(
                    f"conflicting expansion_element for cell {cell} "
                    f"(solver element {cell + 1}): {old!r} and {value!r}")
        for cell in indices:
            overrides[cell] = value

    def _lines(self):
        yield f"material {self.young!r} {self.poisson!r}"
        if self._hyperelastic:
            yield "hyperelastic"
        if self._thermal is not None:
            alpha, reference, _, overrides = self._thermal
            yield f"expansion {alpha!r} {reference!r}"
        if self._plastic is not None:
            sy, hardening = self._plastic
            yield f"plastic {sy!r} {hardening!r}"
        if self._fractions is not None:
            yield "fractions " + " ".join(repr(v) for v in self._fractions)
        for cell in sorted(self._materials):
            material = self._materials[cell]
            yield f"material_element {cell + 1} {material.young!r} {material.poisson!r}"
        if self._thermal is not None:
            overrides = self._effective_expansion()
            for cell in sorted(overrides):
                yield f"expansion_element {cell + 1} {overrides[cell]!r}"
        for cell in sorted(self._plastic_elements):
            sy, hardening = self._plastic_elements[cell]
            yield f"plastic_element {cell + 1} {sy!r} {hardening!r}"
        for node in sorted(self._frictions):
            gap, mu = self._frictions[node]
            yield f"friction {node + 1} {gap!r} {mu!r}"
        yield from self._mesh_lines()
        if self._thermal is not None:
            for i, value in enumerate(self._thermal[2], 1):
                yield f"temperature {i} {value!r}"
        yield from self._load_lines()

    def solve(self, binary=None, workdir=None, timeout=None, direct=False, pass_fds=()):
        """Run solid, requesting the final accepted state for plastic models."""
        if self._plastic is None:
            return super().solve(binary, workdir, timeout, direct, pass_fds)
        options = _check.direct(direct)
        text = self.to_text()
        pass_fds = tuple(pass_fds)
        expect_plastic_state = True
        try:
            output, stderr = engine.run_captured(
                self._solver, text, binary, workdir, timeout,
                options=(*options, "--plastic-state"), pass_fds=pass_fds)
        except InputRejected as error:
            if (error.returncode != 2 or error.stderr.strip() !=
                    "solid: usage: solid [--direct[=MiB]] MODEL_FILE"):
                raise
            expect_plastic_state = False
            output, stderr = engine.run_captured(
                self._solver, text, binary, workdir, timeout,
                options=options, pass_fds=pass_fds)
        self._require_geometry()
        result = self._read(output, "ldlt" if options else "cg", stderr=stderr,
                            expect_plastic_state=expect_plastic_state)
        if hasattr(result, "_result_geometry") and result.mesh is self.mesh:
            result._result_geometry = self._bound_geometry
        return result

    def _read(self, output, method, stderr="", *, expect_plastic_state=False):
        if self._frictions:
            result = results.read_mechanical(self._solver, self.mesh, output, method)
            expected = self._fractions if self._fractions is not None else (1.0,)
            specs = tuple((node, gap, mu)
                          for node, (gap, mu) in sorted(self._frictions.items()))
            reaction_terms = [[], [], []]
            for (node, axis), value in self._fixed.items():
                if value != 0.0:
                    reaction_terms[axis].append(result.reaction[node][axis])
            sums = [sum(terms) for terms in reaction_terms]
            magnitudes = [sum(abs(value) for value in terms)
                          for terms in reaction_terms]
            expected_reactions = (
                sums[0], sums[1], sums[2],
                max([abs(value) for value in sums + magnitudes] + [0.0]))
            history = results.parse_solid_friction_history(
                stderr, expected, specs, displacement=result.displacement,
                expected_final_reactions=expected_reactions)
            result.fraction_history = history
            self._check_friction_balance(result, history)
            return result
        if self._plastic is not None:
            from . import _solid_plastic
            expected = self._fractions if self._fractions is not None else (1.0,)
            history = _solid_plastic.parse_solid_plastic_history(stderr, expected)
            result = results.read_mechanical(
                self._solver, self.mesh, output, method, fraction_history=history,
                expect_plastic_state=expect_plastic_state)
            _solid_plastic.check_solid_plastic_final(
                result, history, self.mesh, self._loads, self._fixed,
                self._nodal_forces, young=self.young, poisson=self.poisson,
                plastic=self._plastic, plastic_elements=self._plastic_elements)
            return result
        if self._fractions is not None:
            expected = self._fractions
        elif self._hyperelastic:
            expected = (1.0,)
        else:
            expected = ()
        history = results.parse_solid_fraction_history(
            stderr, expected, hyperelastic=self._hyperelastic,
            auxetic=self._hyperelastic and self.poisson < 0)
        result = results.read_mechanical(
            self._solver, self.mesh, output, method, fraction_history=history)
        if self._hyperelastic:
            self._check_hyperelastic_balance(result, history[-1])
        else:
            _linear_balance.verify_solid_linear(self, result)
        return result

    def _check_friction_balance(self, result, history):
        """Checks final 3D friction diagnostics against solved loads/reactions."""
        final = history[-1]
        if (result.iterations != final.active_set_iterations
                or result.residual != final.accepted_residual_norm):
            raise OutputError(
                "final solid friction step disagrees with the solver line: "
                f"({final.active_set_iterations!r}, {final.accepted_residual_norm!r}) "
                f"instead of ({result.iterations!r}, {result.residual!r})")
        nodes = len(self.mesh.points)
        raw = {}
        for load in self._loads:
            for node, axis, value in self._nodal_forces(load):
                raw.setdefault((node, axis), []).append(value)
        scaled = [[0.0, 0.0, 0.0] for _ in range(nodes)]
        for (node, axis), values in raw.items():
            scaled[node][axis] = math.fsum(values) * final.fraction
        contacts = {
            record.node: (record.tangential_x_N, record.tangential_y_N,
                          record.normal_N)
            for record in final.nodes
        }
        fixed = set(self._fixed)
        forces = [[0.0, 0.0, 0.0] for _ in range(nodes)]
        total_force = [0.0, 0.0, 0.0]
        total_moment = [0.0, 0.0, 0.0]
        force_terms = [0.0, 0.0, 0.0]
        moment_terms = [0.0, 0.0, 0.0]
        for node in range(nodes):
            point = self.mesh.points[node]
            contact = contacts.get(node, (0.0, 0.0, 0.0))
            for axis in range(3):
                load = scaled[node][axis] + contact[axis]
                if (node, axis) in fixed:
                    value = result.reaction[node][axis] + load
                else:
                    value = load
                forces[node][axis] = value
                total_force[axis] += value
                force_terms[axis] += abs(value)
            terms = (
                point[1] * forces[node][2], point[2] * forces[node][1],
                point[2] * forces[node][0], point[0] * forces[node][2],
                point[0] * forces[node][1], point[1] * forces[node][0],
            )
            total_moment[0] += terms[0] - terms[1]
            total_moment[1] += terms[2] - terms[3]
            total_moment[2] += terms[4] - terms[5]
            for axis in range(3):
                moment_terms[axis] += abs(terms[2 * axis]) + abs(terms[2 * axis + 1])
        fields = (
            ("sum_fx_N", 0, total_force[0], force_terms[0]),
            ("sum_fy_N", 1, total_force[1], force_terms[1]),
            ("sum_fz_N", 2, total_force[2], force_terms[2]),
            ("sum_mx_Nm", 0, total_moment[0], moment_terms[0]),
            ("sum_my_Nm", 1, total_moment[1], moment_terms[1]),
            ("sum_mz_Nm", 2, total_moment[2], moment_terms[2]),
        )
        for name, _, computed, terms in fields:
            summary = getattr(final, name)
            equilibrium = result.equilibrium[name]
            for label, reported in (("summary", summary),
                                    ("equilibrium", equilibrium)):
                scale = max(abs(computed), abs(reported), terms, 1e-300)
                if abs(reported - computed) > 1e-7 * scale:
                    raise OutputError(
                        f"solid friction {label} {name} {reported!r} disagrees with "
                        f"solved loads, reactions and contact forces {computed!r}")

    def _check_hyperelastic_balance(self, result, final):
        """Checks the final fraction summary against the solved state."""
        if (result.iterations != final.newton_iterations
                or result.residual != final.accepted_residual_norm):
            raise OutputError(
                "final solid hyperelastic fraction disagrees with the solver line: "
                f"({final.newton_iterations!r}, {final.accepted_residual_norm!r}) "
                f"instead of ({result.iterations!r}, {result.residual!r})")
        nodes = len(self.mesh.points)
        for axis, field in ((0, "sum_rx_N"), (1, "sum_ry_N"),
                            (2, "sum_rz_N")):
            got = 0.0
            magnitude = 0.0
            for node in range(nodes):
                if self._fixed.get((node, axis), 0.0) != 0.0:
                    value = result.reaction[node][axis]
                    got += value
                    magnitude += abs(value)
            want = getattr(final, field)
            scale = max(abs(got), abs(want), magnitude, 1e-300)
            if abs(want - got) > 1e-8 * scale:
                raise OutputError(
                    f"final solid hyperelastic fraction {field} {want!r} disagrees "
                    f"with solved reactions {got!r}")

        raw = {}
        for load in self._loads:
            for node, axis, value in self._nodal_forces(load):
                raw.setdefault((node, axis), []).append(value)
        scaled = [[0.0, 0.0, 0.0] for _ in range(nodes)]
        for (node, axis), values in raw.items():
            scaled[node][axis] = math.fsum(values) * final.fraction
        fixed = set(self._fixed)
        forces = [[0.0, 0.0, 0.0] for _ in range(nodes)]
        total_force = [0.0, 0.0, 0.0]
        total_moment = [0.0, 0.0, 0.0]
        force_terms = [0.0, 0.0, 0.0]
        moment_terms = [0.0, 0.0, 0.0]
        for node in range(nodes):
            point = self.mesh.points[node]
            displacement = result.displacement[node]
            x = [point[axis] + displacement[axis] for axis in range(3)]
            for axis in range(3):
                external = scaled[node][axis]
                if (node, axis) in fixed:
                    value = result.reaction[node][axis] + external
                else:
                    value = external
                forces[node][axis] = value
                total_force[axis] += value
                force_terms[axis] += abs(value)
            terms = (
                x[1] * forces[node][2], x[2] * forces[node][1],
                x[2] * forces[node][0], x[0] * forces[node][2],
                x[0] * forces[node][1], x[1] * forces[node][0],
            )
            total_moment[0] += terms[0] - terms[1]
            total_moment[1] += terms[2] - terms[3]
            total_moment[2] += terms[4] - terms[5]
            for axis in range(3):
                moment_terms[axis] += abs(terms[2 * axis]) + abs(terms[2 * axis + 1])
        fields = (
            ("sum_fx_N", 0, total_force[0], force_terms[0]),
            ("sum_fy_N", 1, total_force[1], force_terms[1]),
            ("sum_fz_N", 2, total_force[2], force_terms[2]),
            ("sum_mx_Nm", 0, total_moment[0], moment_terms[0]),
            ("sum_my_Nm", 1, total_moment[1], moment_terms[1]),
            ("sum_mz_Nm", 2, total_moment[2], moment_terms[2]),
        )
        for name, _, computed, terms in fields:
            reported = result.equilibrium[name]
            scale = max(abs(computed), abs(reported), terms, 1e-300)
            if abs(reported - computed) > 1e-7 * scale:
                raise OutputError(
                    f"solid equilibrium {name} {reported!r} disagrees with "
                    f"solved loads and reactions {computed!r}")


_UNSET = object()


class ThermalModel(_Model):
    """Steady conduction on T3 (needs `thickness`) or T4. SI units: m, W.

    `temperature_unit` ("K" or "degC") only names the temperatures in results:
    conduction depends on differences, so values are not converted.
    """

    _solver = "thermal"

    def __init__(self, mesh, conductivity, thickness=None, temperature_unit="K"):
        super().__init__(mesh, (2, 3))
        if mesh.dim == 2 and thickness is None:
            raise ModelError("a 2D thermal model needs a thickness")
        if mesh.dim == 3 and thickness is not None:
            raise ModelError("thickness is only valid in 2D")
        if temperature_unit not in ("K", "degC"):
            raise ModelError("temperature_unit must be 'K' or 'degC'")
        self.conductivity = _check.number(conductivity, "conductivity")
        self.thickness = None if thickness is None else _check.number(thickness, "thickness")
        self.temperature_unit = temperature_unit
        self._temperatures = {}
        self._heat = []
        self._materials = {}
        self._convection_facets = set()
        self._capacity = None
        self._cell_capacity = {}
        self._initial_temperatures = {}
        self._transient = None

    def assign_material(self, group, material):
        """Assigns isotropic `material` to every cell of `group`.

        `group` is a `CellGroup` on this exact mesh. `material` must provide
        `conductivity`. The global conductivity stays as the fallback for cells
        without an assignment. Repeating the same material on a cell is allowed;
        a different material on an already assigned cell raises ModelError and
        leaves the model unchanged.
        """
        _assign_material(self, self._materials, group, material,
                         ("conductivity",), "thermal")

    def temperature(self, where, value):
        """Prescribes a temperature on a group or nodes."""
        self._require_geometry()
        value = _check.number(value, "temperature")
        self._prescribe(self._temperatures, [
            (node, value, f"temperature at node {node}") for node in self.mesh.nodes(where)])

    def temperature_many(self, values):
        """Prescribes temperatures (in `temperature_unit`) on 0-based nodes atomically.

        `values` is a mapping `{node: T}` or an ordered iterable of `(node, T)`
        pairs. Repeating the same value on a node is allowed; assigning a
        different value to the same node (in the batch or against an existing
        prescription) raises ModelError and leaves the model unchanged.
        """
        node_count = len(self._bound_geometry[1])
        raw_entries, from_mapping = _batch_entries(values, "temperatures")
        staged = []
        for entry in raw_entries:
            if from_mapping:
                raw_node, raw_value = entry
            else:
                if isinstance(entry, (str, bytes, bytearray, Set, Mapping)):
                    raise ModelError(
                        f"temperature_many entries must be (node, T) pairs, got {entry!r}")
                try:
                    items = tuple(entry)
                except TypeError:
                    raise ModelError(
                        f"temperature_many entries must be (node, T) pairs, got {entry!r}") from None
                if len(items) != 2:
                    raise ModelError(
                        f"temperature_many entries must be (node, T) pairs, got {entry!r}")
                raw_node, raw_value = items
            node = int(_check.index(raw_node, node_count, "node"))
            value = _check.number(raw_value, "temperature")
            staged.append((node, value, f"temperature at node {node}"))
        self._prescribe(self._temperatures, staged)

    def flux(self, group, q):
        """Adds a heat flux density (W/m2), positive INTO the body, on a boundary group."""
        self._require_geometry()
        q = _check.number(q, "flux")
        facets = self.mesh._checked_facets(group)
        self._heat += [f"flux {' '.join(str(n + 1) for n in f)} {q!r}" for f in facets]

    def convection(self, group, h, ambient):
        """Adds a Robin convection film q_in = h * (ambient - T) on a boundary group.

        `h` is in W/(m2 K) (> 0, finite, non-subnormal). `ambient` is in the
        model's `temperature_unit` (finite, non-subnormal). Every facet of
        `group` must be an exterior boundary edge (2D) or triangular face (3D).
        Invalid input raises ModelError and leaves the model unchanged.
        """
        if not isinstance(group, str):
            raise ModelError(f"boundary group name must be a string, got {group!r}")
        self._require_geometry()
        h = _check.number(h, "convection coefficient")
        if h != 0.0 and abs(h) < sys.float_info.min:
            raise ModelError(f"convection coefficient must not be subnormal, got {h!r}")
        if not (h > 0.0):
            raise ModelError(f"convection coefficient must be greater than zero, got {h!r}")
        ambient = _check.number(ambient, "ambient temperature")
        if ambient != 0.0 and abs(ambient) < sys.float_info.min:
            raise ModelError(f"ambient temperature must not be subnormal, got {ambient!r}")
        facets = self.mesh._checked_facets(group, exterior=True)
        canonical = []
        lines = []
        for f in facets:
            key = tuple(sorted(f))
            canonical.append(key)
            lines.append(f"convection {' '.join(str(n + 1) for n in f)} {h!r} {ambient!r}")
        self._heat.extend(lines)
        self._convection_facets.update(canonical)

    def source(self, q, cells=None):
        """Adds volume heat generation (W/m3) on the given cells (default: all)."""
        q = _check.number(q, "source")
        count = len(self._bound_geometry[2])
        if cells is None:
            chosen = range(count)
        elif isinstance(cells, CellGroup):
            if cells.mesh is not self.mesh:
                raise ModelError("cell group belongs to another mesh (same Mesh object required)")
            chosen = cells._indices_for(self._bound_geometry)
        else:
            try:
                if isinstance(cells, (str, bytes, bytearray)):
                    raise TypeError
                chosen = [_check.index(c, count, "cell") for c in cells]
            except TypeError:
                raise ModelError("cells must be an iterable of cell indices") from None
        self._require_geometry()
        self._heat += [f"source {c + 1} {q!r}" for c in chosen]

    def source_many(self, values):
        """Adds volume heat generation (W/m3) on 0-based cells atomically.

        `values` is a mapping `{cell: q}` or an ordered iterable of `(cell, q)`
        pairs. Multiple entries for the same cell add up in the exact order
        given. On any error the model is left unchanged.
        """
        cell_count = len(self._bound_geometry[2])
        raw_entries, from_mapping = _batch_entries(values, "sources")
        lines = []
        for entry in raw_entries:
            if from_mapping:
                raw_cell, raw_q = entry
            else:
                if isinstance(entry, (str, bytes, bytearray, Set, Mapping)):
                    raise ModelError(
                        f"source_many entries must be (cell, q) pairs, got {entry!r}")
                try:
                    items = tuple(entry)
                except TypeError:
                    raise ModelError(
                        f"source_many entries must be (cell, q) pairs, got {entry!r}") from None
                if len(items) != 2:
                    raise ModelError(
                        f"source_many entries must be (cell, q) pairs, got {entry!r}")
                raw_cell, raw_q = items
            cell = int(_check.index(raw_cell, cell_count, "cell"))
            q = _check.number(raw_q, "source")
            lines.append(f"source {cell + 1} {q!r}")
        self._require_geometry()
        self._heat.extend(lines)

    def heat_capacity(self, cv, group=None):
        """Sets volumetric heat capacity rho*c_p in J/(m3 K) (> 0, finite, non-subnormal).

        When `group` is None, sets the global default `capacity`. When `group` is
        a `CellGroup` on this mesh, assigns `capacity_element` overrides atomically.
        """
        self._require_geometry()
        cv = _check.number(cv, "heat capacity")
        if cv != 0.0 and abs(cv) < sys.float_info.min:
            raise ModelError(f"heat capacity must not be subnormal, got {cv!r}")
        if not (cv > 0.0):
            raise ModelError(f"heat capacity must be greater than zero, got {cv!r}")
        if group is None:
            self._capacity = cv
            return
        if not isinstance(group, CellGroup):
            raise ModelError("group must be a catory.CellGroup")
        if group.mesh is not self.mesh:
            raise ModelError("cell group belongs to another mesh (same Mesh object required)")
        indices = group._indices_for(self._bound_geometry)
        for cell in indices:
            old = self._cell_capacity.get(cell)
            if old is not None and old != cv:
                raise ModelError(
                    f"conflicting heat capacity for cell {cell} (solver element {cell + 1}): "
                    f"{old!r} and {cv!r}")
        for cell in indices:
            self._cell_capacity[cell] = cv

    def initial_temperature(self, where, value=_UNSET):
        """Sets initial nodal temperature T0 (in `temperature_unit`) for transient runs.

        With one argument `initial_temperature(T0)`, applies `T0` uniformly to all
        nodes of the mesh. With two arguments `initial_temperature(where, T0)`,
        applies `T0` to the nodes selected by `where`. Conflicting values on the
        same node raise ModelError and leave the model unchanged.
        """
        self._require_geometry()
        if value is _UNSET:
            t0 = _check.number(where, "initial temperature")
            if t0 != 0.0 and abs(t0) < sys.float_info.min:
                raise ModelError(f"initial temperature must not be subnormal, got {t0!r}")
            nodes = range(len(self.mesh.points))
        else:
            t0 = _check.number(value, "initial temperature")
            if t0 != 0.0 and abs(t0) < sys.float_info.min:
                raise ModelError(f"initial temperature must not be subnormal, got {t0!r}")
            nodes = self.mesh.nodes(where)
        self._prescribe(self._initial_temperatures, [
            (node, t0, f"initial temperature at node {node}") for node in nodes])

    def transient(self, dt, steps):
        """Enables Backward Euler transient conduction with time step `dt` (s) and `steps`."""
        dt = _check.number(dt, "time step")
        if dt != 0.0 and abs(dt) < sys.float_info.min:
            raise ModelError(f"time step must not be subnormal, got {dt!r}")
        if not (dt > 0.0):
            raise ModelError(f"time step must be greater than zero, got {dt!r}")
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ModelError(f"steps must be a positive integer, got {steps!r}")
        if not 1 <= steps <= 100000:
            raise ModelError(f"steps must be between 1 and 100000, got {steps}")
        self._transient = (dt, steps)

    def _lines(self):
        yield f"dimension {self.mesh.dim}"
        yield f"conductivity {self.conductivity!r}"
        if self.thickness is not None:
            yield f"thickness {self.thickness!r}"
        if self._capacity is not None:
            yield f"capacity {self._capacity!r}"
        if self._transient is not None:
            dt, steps = self._transient
            yield f"transient {dt!r} {steps}"
        for cell in sorted(self._materials):
            material = self._materials[cell]
            yield f"conductivity_element {cell + 1} {material.conductivity!r}"
        for cell in sorted(self._cell_capacity):
            yield f"capacity_element {cell + 1} {self._cell_capacity[cell]!r}"
        yield from self._mesh_lines()
        for node in sorted(self._initial_temperatures):
            yield f"initial_temperature {node + 1} {self._initial_temperatures[node]!r}"
        for node, value in self._temperatures.items():
            yield f"temperature {node + 1} {value!r}"
        yield from self._heat

    def _read(self, output, method, stderr=""):
        if self._transient is not None:
            dt, steps = self._transient
            parsed = results.read_thermal_transient(
                self.mesh, output, self.temperature_unit, method,
                expected_steps=steps, expected_dt=dt,
                expected_convection_facets=len(self._convection_facets))
            _transient_balance.verify_transient(self, parsed)
            return parsed
        result = results.read_thermal(
            self.mesh, output, self.temperature_unit, method,
            expected_convection_facets=len(self._convection_facets))
        verify_steady_thermal(self, result)
        return result
