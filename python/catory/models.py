"""Model definition and translation to the solvers' text format.

Python indices are 0-based; the text files and solver messages count from 1.
"""

from . import _check, engine, results
from .errors import ModelError
from .material import Material
from .mesh import CellGroup, Mesh


def _assign_material(mesh, table, group, material, required, label):
    """Validates a group/material assignment, then records it all at once."""
    if not isinstance(group, CellGroup):
        raise ModelError("group must be a catory.CellGroup")
    if not isinstance(material, Material):
        raise ModelError("material must be a catory.Material")
    if group.mesh is not mesh:
        raise ModelError("cell group belongs to another mesh (same Mesh object required)")
    missing = [name for name in required if getattr(material, name) is None]
    if missing:
        raise ModelError(f"{label} material lacks " + ", ".join(missing))
    for cell in group.cells:
        old = table.get(cell)
        if old is not None and old != material:
            raise ModelError(
                f"conflicting material for cell {cell} (solver element {cell + 1}): "
                f"{old!r} and {material!r}")
    for cell in group.cells:
        table[cell] = material


class _Model:
    _solver = None

    def __init__(self, mesh, dim):
        if not isinstance(mesh, Mesh):
            raise ModelError("mesh must be a catory.Mesh")
        if mesh.dim not in dim:
            raise ModelError(f"{type(self).__name__} needs a {dim[0]}D mesh, got {mesh.dim}D")
        self.mesh = mesh

    def _prescribe(self, table, entries):
        """Records (key, value, name) entries, all or none. Repeating a value is
        allowed, changing it is not."""
        added = {}
        for key, value, name in entries:
            old = table[key] if key in table else added.setdefault(key, value)
            if old != value:
                raise ModelError(f"conflicting {name}: {old!r} and {value!r}")
        table.update(added)

    def _mesh_lines(self):
        for i, point in enumerate(self.mesh.points, 1):
            yield f"node {i} " + " ".join(map(repr, point))
        for i, cell in enumerate(self.mesh.cells, 1):
            yield f"element {i} " + " ".join(str(n + 1) for n in cell)

    def to_text(self):
        """The model file read by the solver."""
        return "\n".join(self._lines()) + "\n"

    def solve(self, binary=None, workdir=None, timeout=None, direct=False):
        """Runs the solver and returns a result.

        `binary`: path of the executable (default: see README). `workdir`: keep
        `model.txt` and `results.txt` there. `timeout`: seconds.
        `direct`: False for the conjugate gradient, True for the sparse LDLt
        factorization (factor limited to 512 MiB), or the limit in MiB.
        """
        options = _check.direct(direct)
        text = self.to_text()
        output = engine.run(self._solver, text, binary, workdir, timeout, options)
        return self._read(output, "ldlt" if options else "cg")


class _Mechanical(_Model):
    def __init__(self, mesh, young, poisson, dim):
        super().__init__(mesh, (dim,))
        self.young = _check.number(young, "young")
        self.poisson = _check.number(poisson, "poisson")
        self._fixed = {}
        # ("force", node, axis, N) and ("traction", group, facets, [(axis, Pa)]),
        # in call order.
        self._loads = []

    def _components(self, values, prefix):
        """[(axis, value)] of the given components; refuses z in 2D."""
        if self.mesh.dim == 2 and values[2] is not None:
            raise ModelError(f"{prefix}z does not exist in a plane model")
        found = [(a, _check.number(v, prefix + "xyz"[a]))
                 for a, v in enumerate(values) if v is not None]
        if not found:
            raise ModelError(f"give at least one of {prefix}x, {prefix}y, {prefix}z")
        return found

    def fix(self, where, ux=None, uy=None, uz=None):
        """Prescribes displacement components (m) on a group or nodes."""
        values = self._components((ux, uy, uz), "u")
        self._prescribe(self._fixed, [
            ((node, axis), value, f"u{'xyz'[axis]} at node {node}")
            for node in self.mesh.nodes(where) for axis, value in values])

    def clamp(self, where):
        """Sets every displacement component to zero."""
        self.fix(where, 0.0, 0.0, 0.0 if self.mesh.dim == 3 else None)

    def force(self, node, fx=None, fy=None, fz=None):
        """Adds a force (N) on one node. Forces on the same node add up."""
        node = _check.index(node, len(self.mesh.points), "node")
        self._loads += [("force", node, a, v)
                        for a, v in self._components((fx, fy, fz), "f")]

    def traction(self, group, tx=None, ty=None, tz=None):
        """Uniform traction (Pa, global axes) on a boundary group.

        Converted to the equivalent nodal forces: each node of a facet receives
        an equal share of traction x length x thickness (plane) or x area (solid).
        The conversion uses the thickness the model has when it is written.
        """
        values = self._components((tx, ty, tz), "t")
        facets = self.mesh.group(group)
        if not facets:
            raise ModelError(f"boundary group {group!r} is empty")
        exterior = self.mesh.exterior_facets()
        for facet in facets:
            if tuple(sorted(facet)) not in exterior:
                raise ModelError(f"group {group!r}: facet {facet} is not on the boundary")
        load = ("traction", group, tuple(facets), values)
        self._nodal_forces(load)  # refuses a force that is not finite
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

    def _read(self, output, method):
        return results.read_mechanical(self._solver, self.mesh, output, method)


class PlaneModel(_Mechanical):
    """Plane stress, linear isotropic elasticity on T3. SI units: m, N, Pa."""

    _solver = "plane"

    def __init__(self, mesh, young, poisson, thickness):
        super().__init__(mesh, young, poisson, 2)
        self.thickness = _check.number(thickness, "thickness")
        self._thermal = None
        self._materials = {}

    def assign_material(self, group, material):
        """Assigns isotropic `material` to every cell of `group`.

        `group` is a `CellGroup` on this exact mesh. `material` must provide
        `young` and `poisson`. The global material stays as the fallback for
        cells without an assignment. Repeating the same material on a cell is
        allowed; a different material on an already assigned cell raises
        ModelError and leaves the model unchanged.
        """
        _assign_material(self.mesh, self._materials, group, material,
                         ("young", "poisson"), "plane")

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
        if not isinstance(result, results.ThermalResult):
            raise ModelError("thermal_expansion needs the result of ThermalModel.solve()")
        if unit not in ("K", "degC"):
            raise ModelError("unit must be 'K' or 'degC'")
        if getattr(result, "temperature_unit", None) not in ("K", "degC"):
            raise ModelError("thermal result has an unknown temperature unit")
        mesh = result.mesh
        if (not isinstance(mesh, Mesh) or mesh.dim != self.mesh.dim
                or mesh.points != self.mesh.points or mesh.cells != self.mesh.cells):
            raise ModelError("thermal result mesh does not match the model mesh "
                             "(same points and cells in order are required)")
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
        self._thermal = (default_alpha, reference, tuple(field))

    def _lines(self):
        yield f"thickness {self.thickness!r}"
        yield f"material {self.young!r} {self.poisson!r}"
        if self._thermal is not None:
            alpha, reference, _ = self._thermal
            yield f"expansion {alpha!r} {reference!r}"
        for cell in sorted(self._materials):
            material = self._materials[cell]
            yield f"material_element {cell + 1} {material.young!r} {material.poisson!r}"
        if self._thermal is not None:
            for cell in sorted(self._materials):
                material = self._materials[cell]
                if material.alpha is not None:
                    yield f"expansion_element {cell + 1} {material.alpha!r}"
        yield from self._mesh_lines()
        if self._thermal is not None:
            for i, value in enumerate(self._thermal[2], 1):
                yield f"temperature {i} {value!r}"
        yield from self._load_lines()


class SolidModel(_Mechanical):
    """3D linear isotropic elasticity on T4. SI units: m, N, Pa."""

    _solver = "solid"

    def __init__(self, mesh, young, poisson):
        super().__init__(mesh, young, poisson, 3)

    def _lines(self):
        yield f"material {self.young!r} {self.poisson!r}"
        yield from self._mesh_lines()
        yield from self._load_lines()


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

    def assign_material(self, group, material):
        """Assigns isotropic `material` to every cell of `group`.

        `group` is a `CellGroup` on this exact mesh. `material` must provide
        `conductivity`. The global conductivity stays as the fallback for cells
        without an assignment. Repeating the same material on a cell is allowed;
        a different material on an already assigned cell raises ModelError and
        leaves the model unchanged.
        """
        _assign_material(self.mesh, self._materials, group, material,
                         ("conductivity",), "thermal")

    def temperature(self, where, value):
        """Prescribes a temperature on a group or nodes."""
        value = _check.number(value, "temperature")
        self._prescribe(self._temperatures, [
            (node, value, f"temperature at node {node}") for node in self.mesh.nodes(where)])

    def flux(self, group, q):
        """Adds a heat flux density (W/m2), positive INTO the body, on a boundary group."""
        q = _check.number(q, "flux")
        facets = self.mesh.group(group)
        if not facets:
            raise ModelError(f"boundary group {group!r} is empty")
        self._heat += [f"flux {' '.join(str(n + 1) for n in f)} {q!r}" for f in facets]

    def source(self, q, cells=None):
        """Adds volume heat generation (W/m3) on the given cells (default: all)."""
        q = _check.number(q, "source")
        count = len(self.mesh.cells)
        chosen = range(count) if cells is None else [_check.index(c, count, "cell") for c in cells]
        self._heat += [f"source {c + 1} {q!r}" for c in chosen]

    def _lines(self):
        yield f"dimension {self.mesh.dim}"
        yield f"conductivity {self.conductivity!r}"
        if self.thickness is not None:
            yield f"thickness {self.thickness!r}"
        for cell in sorted(self._materials):
            material = self._materials[cell]
            yield f"conductivity_element {cell + 1} {material.conductivity!r}"
        yield from self._mesh_lines()
        for node, value in self._temperatures.items():
            yield f"temperature {node + 1} {value!r}"
        yield from self._heat

    def _read(self, output, method):
        return results.read_thermal(self.mesh, output, self.temperature_unit, method)
