"""Independent ASCII VTU checks and manufactured fields. No solver required."""

import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catory
from catory.results import MechanicalResult, ThermalResult, OutputError, _write_vtu, read_mechanical


XYZ = tuple("XYZ")
TENSOR = ("XX", "YY", "ZZ", "XY", "YZ", "XZ")
MECHANICAL = {"displacement_m": XYZ, "reaction_N": XYZ,
              "stress_Pa": TENSOR, "von_mises_Pa": ()}


def _check(condition, message):
    if not condition:
        raise AssertionError(message)


def _values(array, kind, count, labels=(), width=None):
    if width is None:
        width = len(labels) or 1
    name = array.get("Name")
    _check(array.tag == "DataArray" and not len(array), name)
    _check(array.get("type") == kind and array.get("format") == "ascii", name)
    _check(array.get("NumberOfComponents") == (str(width) if width > 1 else None), name)
    components = {k: v for k, v in array.items() if k.startswith("ComponentName")}
    _check(components == {f"ComponentName{i}": v for i, v in enumerate(labels)}, name)
    cast = float if kind == "Float64" else int
    values = tuple(map(cast, (array.text or "").split()))
    _check(len(values) == count * width and all(map(math.isfinite, values)), name)
    if width == 1:
        return values
    return tuple(values[i:i+width] for i in range(0, len(values), width))


def _arrays(parent):
    arrays = {a.get("Name"): a for a in parent}
    _check(len(arrays) == len(parent) and all(arrays), f"duplicate or missing name in {parent.tag}")
    return arrays


def _det(matrix):
    # Cofactor expansion over exact rationals, independent of export arithmetic.
    if len(matrix) == 1:
        return matrix[0][0]
    return sum((-1)**j * x * _det([r[:j] + r[j+1:] for r in matrix[1:]])
               for j, x in enumerate(matrix[0]))


def _gradient(edges, values):
    # Solve edge . grad = difference in nodal values by Cramer's rule.
    delta = [Fraction(x) - Fraction(values[0]) for x in values[1:]]
    return [float(_det([row[:j] + [v] + row[j+1:] for row, v in zip(edges, delta)])
                  / _det(edges)) for j in range(len(edges))]


def _elastic(edges, u, young, poisson):
    dim = len(edges)
    grad = [_gradient(edges, component) for component in list(zip(*u))[:dim]]
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - (dim - 1) * poisson)
    trace = sum(grad[i][i] for i in range(dim))
    return tuple(mu * (grad[i][j] + grad[j][i]) + (lam * trace if i == j else 0)
                 if max(i, j) < dim else 0
                 for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)))


def _close(actual, expected, label):
    scale = max(map(abs, expected))
    for a, b in zip(actual, expected):
        _check(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9 * scale + 1e-13),
               f"{label}: {actual} != {expected}")


def _check_mechanics(point, cell, dim, geometry, young, poisson):
    if dim == 2:
        for name in ("displacement_m", "reaction_N"):
            _check(all(v[2] == 0 for v in point[name]), name)
    for i, (nodes, edges) in enumerate(geometry):
        stress = cell["stress_Pa"][i]
        x, y, z, xy, yz, xz = stress
        if dim == 2:
            _check(z == yz == xz == 0, "plane stress padding")
        vm = math.hypot(x-y, y-z, z-x, *(math.sqrt(6)*s for s in (xy, yz, xz))) / math.sqrt(2)
        _check(cell["von_mises_Pa"][i] >= 0, "negative von Mises")
        _close([cell["von_mises_Pa"][i]], [vm], "von Mises")
        if young is not None:
            modulus = young[i] if isinstance(young, (list, tuple)) else young
            u = [point["displacement_m"][v] for v in nodes]
            _close(stress, _elastic(edges, u, modulus, poisson), "elastic stress")
        if "plastic_strain" in cell:
            a, b, c, *shears = cell["plastic_strain"][i]
            _close([a+b+c], [0], "plastic trace")
            p = math.sqrt(2/3) * math.hypot(a, b, c, *(math.sqrt(2)*s for s in shears))
            _check(cell["equivalent_plastic_strain"][i] >= 0, "negative plastic strain")
            if dim == 2:
                _close([cell["equivalent_plastic_strain"][i]], [p], "plastic strain")
            else:
                accumulated = cell["equivalent_plastic_strain"][i]
                _check(accumulated >= p - (1e-8 * max(p, accumulated) + 1e-13),
                       "accumulated plastic strain below net norm")
    for data in (point, cell):
        _check(all(0 <= d <= 1 for d in data.get("damage", ())), "damage")
    _check(all(0 < g <= 1.0 + 64.0 * sys.float_info.epsilon for g in cell.get("mean_g", ())), "mean_g")
    _check(all(k >= 0 for k in cell.get("kappa", ())), "kappa")


def validate_vtu(path, *, dim, expected_measure=None, young=None, poisson=None,
                 conductivity=None, temperature_unit=None, expect_arrays=None,
                 expected_groups=None, expected_plastic_strain=None,
                 expected_equivalent_plastic_strain=None):
    """Read only the file. Young's modulus can be scalar or ordered per cell."""
    root = ET.parse(path).getroot()
    _check(dim in (2, 3) and root.tag == "VTKFile", "VTKFile")
    _check(root.get("type") == "UnstructuredGrid" and root.get("version") == "0.1"
           and root.get("byte_order") == "LittleEndian", "header")
    grid, = root
    piece, = grid
    _check(grid.tag == "UnstructuredGrid" and piece.tag == "Piece", "grid")
    _check(sorted(a.tag for a in piece) == ["CellData", "Cells", "PointData", "Points"], "piece")
    n, m = (int(piece.attrib["NumberOf" + key]) for key in ("Points", "Cells"))
    _check(n > 0 and m > 0, "empty grid")
    coords, = piece.find("Points")
    points = _values(coords, "Float64", n, width=3)
    if dim == 2:
        _check(all(p[2] == 0 for p in points), "nonplanar points")
    cells = _arrays(piece.find("Cells"))
    _check(set(cells) == {"connectivity", "offsets", "types"}, "cells")
    size = dim + 1
    conn = _values(cells["connectivity"], "Int64", m * size)
    _check(_values(cells["offsets"], "Int64", m) == tuple(range(size, m*size+1, size)), "offsets")
    _check(_values(cells["types"], "UInt8", m) == ((5 if dim == 2 else 10),)*m, "types")
    geometry = []
    total = Fraction()
    for i in range(0, len(conn), size):
        nodes = conn[i:i+size]
        _check(len(set(nodes)) == size and min(nodes) >= 0 and max(nodes) < n, "connectivity")
        origin = points[nodes[0]]
        edges = [[Fraction(points[v][j]) - Fraction(origin[j]) for j in range(dim)]
                 for v in nodes[1:]]
        measure = _det(edges) / math.factorial(dim)
        _check(measure > 0, "inverted or degenerate cell")
        total += measure
        geometry.append((nodes, edges))
    if expected_measure is not None:
        _check(math.isclose(total, expected_measure, rel_tol=1e-11), "total measure")

    pd, cd = _arrays(piece.find("PointData")), _arrays(piece.find("CellData"))
    if expect_arrays is not None:
        _check(set(pd) | set(cd) == set(expect_arrays), "unexpected fields")
    mechanical = "displacement_m" in pd
    if mechanical:
        _check(temperature_unit is None and conductivity is None, "expected thermal fields")
        _check((young is None) == (poisson is None), "elastic parameters")
        labels = dict(MECHANICAL)
        nodes = {"displacement_m", "reaction_N"}
        if "plastic_strain" in cd:
            labels.update(plastic_strain=TENSOR, equivalent_plastic_strain=())
        if "mean_g" in cd:
            labels.update(mean_g=(), damage=())
            nodes.add("damage")
        elif "damage" in cd:
            labels.update(damage=(), kappa=())
    else:
        _check(young is None and poisson is None, "expected mechanical fields")
        unit = temperature_unit or ("K" if "temperature_K" in pd else "degC")
        _check(unit in ("K", "degC"), "temperature unit")
        temp = "temperature_" + unit
        labels = {temp: (), "reaction_W": (), "heat_flux_W_m2": XYZ}
        nodes = {temp, "reaction_W"}
    group_names = {k for k in cd if k.startswith("group_")}
    _check(set(pd) == nodes and (set(cd) - group_names) == set(labels) - nodes, "field association")
    point = {k: _values(a, "Float64", n, labels[k]) for k, a in pd.items()}
    cell = {k: _values(a, "Float64", m, labels[k]) for k, a in cd.items() if k not in group_names}
    if expected_plastic_strain is not None:
        _check("plastic_strain" in cell and len(expected_plastic_strain) == m, "plastic cells")
        for actual, expected in zip(cell["plastic_strain"], expected_plastic_strain):
            _check(len(expected) == 6, "plastic tensor width")
            _close(actual, expected, "plastic tensor")
    if expected_equivalent_plastic_strain is not None:
        _check("equivalent_plastic_strain" in cell and
               len(expected_equivalent_plastic_strain) == m, "equivalent plastic cells")
        _close(cell["equivalent_plastic_strain"], expected_equivalent_plastic_strain,
               "equivalent plastic strain")
    for k in sorted(group_names):
        mask = _values(cd[k], "UInt8", m)
        _check(all(v in (0, 1) for v in mask), f"non-binary mask {k}")
        cell[k] = mask
    if expected_groups is None:
        _check(not group_names, f"unexpected group arrays {group_names}")
    else:
        want = {"group_" + name: tuple(1 if i in set(cells) else 0 for i in range(m))
                for name, cells in expected_groups.items()}
        _check(group_names == set(want), f"group names {group_names} != {set(want)}")
        for k, expected in want.items():
            _check(cell[k] == expected, f"group mask mismatch for {k}")
    if mechanical:
        _check_mechanics(point, cell, dim, geometry, young, poisson)
    else:
        for (indices, edges), flux in zip(geometry, cell["heat_flux_W_m2"]):
            _check(dim == 3 or flux[2] == 0, "flux padding")
            if conductivity is not None:
                grad = _gradient(edges, [point[temp][v] for v in indices])
                _close(flux[:dim], [-conductivity * g for g in grad], "Fourier flux")
    return point, cell


def _mesh(dim):
    return catory.rectangle(2, 1, 1, 1) if dim == 2 else catory.box(2, 1, 1, 1, 1, 1)


def _mechanical(mesh):
    # E=120, nu=.2, shear modulus 50. Nonzero shear in every available plane.
    if mesh.dim == 2:
        u = [(x+2*y, 2*y) for x, y in mesh.points]
        stress = (175, 275, 100)
        vm = math.sqrt(175**2 + 275**2 - 175*275 + 3*100**2)
    else:
        u = [(x+2*y+4*z, 2*y+3*z, -3*z) for x, y, z in mesh.points]
        stress = (100, 200, -300, 100, 150, 200)
        vm = math.sqrt(1.5 * (100**2 + 200**2 + 300**2 + 2*(100**2 + 150**2 + 200**2)))
    m = len(mesh.cells)
    return MechanicalResult(mesh, u, [(0,)*mesh.dim]*len(u), [stress]*m, [vm]*m,
                            0, 0, {}, "cg", 0)


def _thermal(mesh, unit="K"):
    base = 300 if unit == "K" else 26.85
    t = [base + sum(a*b for a, b in zip(p, (1, -2, 3))) for p in mesh.points]
    return ThermalResult(mesh, t, [0]*len(t), [(-5, 10, -15)[:mesh.dim]]*len(mesh.cells),
                         unit, 0, 0, {}, "cg", 0)


class VTUChain(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "field.vtu"

    def test_affine_fields_and_orientation(self):
        for dim in (2, 3):
            mesh = _mesh(dim)
            positive = mesh.cells.copy()
            for inverted in (False, True):
                if inverted:
                    mesh.cells = [(a, c, b, *tail) for a, b, c, *tail in positive]
                before = mesh.cells.copy()
                for result in (_mechanical(mesh), _thermal(mesh), _thermal(mesh, "degC")):
                    with self.subTest(dim=dim, inverted=inverted, field=type(result).__name__):
                        result.write_vtu(self.path)
                        options = (dict(young=120, poisson=.2, expect_arrays=MECHANICAL)
                                   if isinstance(result, MechanicalResult)
                                   else dict(conductivity=5, temperature_unit=result.temperature_unit))
                        validate_vtu(self.path, dim=dim, expected_measure=2, **options)
                        self.assertEqual(mesh.cells, before)
                        conn = ET.parse(self.path).find(".//DataArray[@Name='connectivity']")
                        self.assertEqual(list(map(int, conn.text.split())), [v for c in positive for v in c])

    def test_optional_fields(self):
        for dim in (2, 3):
            mesh = _mesh(dim)
            n, m = len(mesh.points), len(mesh.cells)
            ep = (1, -1, 2) if dim == 2 else (1, -1, 0, 2, 3, 4)
            p = math.sqrt((10 if dim == 2 else 60) * 2/3)
            for fields in (dict(plastic_strain=[ep]*m, equivalent_plastic_strain=[p]*m),
                           dict(damage=[.2]*m, kappa=[.1]*m),
                           dict(damage=[.25]*n, mean_g=[.5625]*m)):
                with self.subTest(dim=dim, fields=list(fields)):
                    replace(_mechanical(mesh), **fields).write_vtu(self.path)
                    validate_vtu(self.path, dim=dim, expect_arrays=set(MECHANICAL) | set(fields))

    def test_mixed_plastic_tensor_and_accumulation(self):
        mesh = _mesh(3)
        m = len(mesh.cells)
        ep = tuple(3310 / 1331 * x / 12000 for x in (1, 2, -3, 2, -3, 4))
        p = 6830 / 1331 * .001 / math.sqrt(3)
        result = replace(_mechanical(mesh), plastic_strain=[ep]*m,
                         equivalent_plastic_strain=[p]*m)
        result.write_vtu(self.path)
        expected = dict(expected_plastic_strain=[ep]*m,
                        expected_equivalent_plastic_strain=[p]*m)
        validate_vtu(self.path, dim=3, **expected)
        original = self.path.read_text()
        for field, index, value, checks in (
                ("equivalent_plastic_strain", 0, 0, {}),
                ("equivalent_plastic_strain", 0, 2*p, expected),
                ("plastic_strain", 0, 0, {}),
                ("plastic_strain", 3, 2*ep[3], expected),
                ("plastic_strain", 3, None, expected)):
            with self.subTest(field=field, index=index, value=value):
                root = ET.fromstring(original)
                array = root.find(f".//CellData/DataArray[@Name='{field}']")
                values = array.text.split()
                if value is None:
                    values[3], values[4] = values[4], values[3]
                else:
                    values[index] = str(value)
                array.text = " ".join(values)
                ET.ElementTree(root).write(self.path)
                with self.assertRaises(AssertionError):
                    validate_vtu(self.path, dim=3, **checks)

    def test_plane_equivalent_is_still_net(self):
        mesh = _mesh(2)
        m = len(mesh.cells)
        result = replace(_mechanical(mesh), plastic_strain=[(1, -1, 0)]*m,
                         equivalent_plastic_strain=[2]*m)
        self.assertEqual(result.accumulated_plastic_strain, [])
        result.write_vtu(self.path)
        with self.assertRaisesRegex(AssertionError, "plastic strain"):
            validate_vtu(self.path, dim=2)

    def test_extreme_scales(self):
        for dim in (2, 3):
            for scale in (1e-250, 1e250, 1e308):
                mesh = _mesh(dim)
                mesh.points = [tuple((v-1 if j == 0 else v)*scale for j, v in enumerate(p))
                               for p in mesh.points]
                result = _thermal(_mesh(dim))
                replace(result, mesh=mesh).write_vtu(self.path)
                validate_vtu(self.path, dim=dim)

    def rejected(self, result):
        with self.assertRaises(OutputError):
            result.write_vtu(self.path)
        self.assertFalse(self.path.exists())

    def test_bad_fields(self):
        for dim in (2, 3):
            mesh = _mesh(dim)
            n, m = len(mesh.points), len(mesh.cells)
            vec, tensor = (0,)*dim, (0,)*(3 if dim == 2 else 6)
            mechanical, thermal = _mechanical(mesh), _thermal(mesh)
            for result, names in ((mechanical, ("displacement", "reaction", "stress", "von_mises")),
                                  (thermal, ("temperature", "reaction", "flux"))):
                for name in names:
                    values = getattr(result, name)
                    for bad in (values[:-1], values + values[:1], None):
                        with self.subTest(dim=dim, name=name):
                            self.rejected(replace(result, **{name: bad}))
                    for x in (math.inf, math.nan, True, "1", 10**400):
                        bad = values.copy()
                        bad[-1] = (x, *bad[-1][1:]) if isinstance(bad[-1], tuple) else x
                        self.rejected(replace(result, **{name: bad}))
            for changes in (dict(displacement=[vec+(0,)]*n), dict(reaction=[vec[:-1]]*n),
                            dict(stress=[tensor[:-1]]*m), dict(von_mises=[-1]*m),
                            dict(plastic_strain=[tensor]*m), dict(equivalent_plastic_strain=[0]*m),
                            dict(damage=[0]*n), dict(damage=[-1]*m), dict(damage=[1.1]*m),
                            dict(kappa=[-1]*m), dict(kappa=[math.nan]*m), dict(kappa=[1]),
                            dict(mean_g=[1]*m), dict(mean_g=[1]*m, damage=[0]*m),
                            dict(mean_g=[1]*m, damage=[0]*n, kappa=[0]*m),
                            dict(mean_g=[0]*m, damage=[0]*n), dict(mean_g=[1], damage=[0]*n),
                            dict(mean_g=[2.0]*m, damage=[0]*n),
                            dict(damage=[0]*m), dict(kappa=[0]*m),
                            dict(plastic_strain=[tensor]*m, equivalent_plastic_strain=[0]*m,
                                 mean_g=[1]*m, damage=[0]*n),
                            dict(mean_g=[1]*m, damage=[math.inf]*n), dict(mesh=None)):
                with self.subTest(dim=dim, changes=changes):
                    self.rejected(replace(mechanical, **changes))
            for ep, p in (([tensor]*m, [-1]*m), ([tensor]*m, [0]), ([tensor], [0]*m),
                          ([tensor[:-1]]*m, [0]*m), ([(math.inf, *tensor[1:])]*m, [0]*m)):
                self.rejected(replace(mechanical, plastic_strain=ep, equivalent_plastic_strain=p))
            self.rejected(replace(thermal, temperature_unit="C"))
            self.rejected(replace(thermal, flux=[vec[:-1]]*m))

    def test_mutated_mesh(self):
        for dim in (2, 3):
            for field, value in (("dim", 4), ("points", []), ("cells", []),
                                 ("points", (math.inf,)*dim), ("points", (1,)),
                                 ("cells", (0,)*(dim+1)), ("cells", tuple(range(dim))),
                                 ("cells", (*range(dim), 99)), ("cells", (*range(dim), -1)),
                                 ("cells", (*range(dim), True))):
                mesh = _mesh(dim)
                result = _thermal(mesh)
                if isinstance(value, tuple):
                    getattr(mesh, field)[0] = value
                else:
                    setattr(mesh, field, value)
                self.rejected(result)
            mesh = _mesh(dim)
            result = _mechanical(mesh)
            mesh.points[0] = mesh.points[1]
            self.rejected(result)

    def test_existing_file_survives_invalid_export(self):
        result = _mechanical(_mesh(2))
        result.write_vtu(self.path)
        before = self.path.read_bytes()
        result.mesh.cells[-1] = (0, 1, 99)
        with self.assertRaises(OutputError):
            result.write_vtu(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_optional_field_corruption(self):
        mesh = _mesh(2)
        base = _mechanical(mesh)
        plastic = replace(base, plastic_strain=[(1, -.5, 0)]*2, equivalent_plastic_strain=[1]*2)
        at2 = replace(base, mean_g=[.25]*2, damage=[.5]*4)
        mazars = replace(base, damage=[.3]*2, kappa=[.1]*2)
        for result, name, value, reason in (
                (plastic, "plastic_strain", "2", "plastic trace"),
                (plastic, "equivalent_plastic_strain", "2", "plastic strain"),
                (at2, "mean_g", "1.1", "mean_g"), (at2, "damage", "-0.1", "damage"),
                (mazars, "kappa", "-1", "kappa"), (mazars, "damage", "2", "damage")):
            with self.subTest(field=name):
                result.write_vtu(self.path)
                validate_vtu(self.path, dim=2)
                tree = ET.parse(self.path)
                array = tree.find(f".//DataArray[@Name='{name}']")
                array.text = " ".join([value, *array.text.split()[1:]])
                tree.write(self.path)
                with self.assertRaisesRegex(AssertionError, reason):
                    validate_vtu(self.path, dim=2)

    def test_raw_arrays(self):
        mesh = _mesh(2)
        for tag, count in (("PointData", 4), ("CellData", 2)):
            rows = [(0, 1)]*count
            valid = ("v", rows, "XY")
            for arrays in ([valid, valid], [("v", rows[:-1], None)], [("v", rows, "XYZ")],
                           [("v", [*rows[:-1], (0,)], None)],
                           [("v", [*rows[:-1], (0, math.nan)], None)]):
                with self.assertRaises(OutputError):
                    _write_vtu(self.path, mesh, arrays if tag == "PointData" else [],
                               arrays if tag == "CellData" else [])
                self.assertFalse(self.path.exists())

    def test_negative_von_mises_read(self):
        mesh = catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)])
        output = """# catory plane:
# solver cg jacobi iterations 1 relative_residual 0
# equilibrium sum_fx_N 0 sum_fy_N 0 sum_mz_Nm 0
node 1 0 0 0 0 0 0
node 2 1 0 0 0 0 0
node 3 0 1 0 0 0 0
element 1 0 0 0 0
"""
        self.assertEqual(read_mechanical("plane", mesh, output).von_mises, [0])
        with self.assertRaisesRegex(OutputError, "von_mises"):
            read_mechanical("plane", mesh, output[:-2] + "-1\n")

    def test_validator_detects_corruption(self):
        for dim in (2, 3):
            mesh = _mesh(dim)
            for name, value, reason in (("connectivity", None, "inverted"), ("offsets", "1", "offsets"),
                                        ("types", "9", "types"), ("points", "nan", "points"),
                                        ("von_mises_Pa", "1", "von Mises"),
                                        ("displacement_m", "42", "elastic stress"),
                                        ("temperature_K", "42", "Fourier flux")):
                with self.subTest(dim=dim, name=name):
                    if name == "temperature_K":
                        result, options = _thermal(mesh), dict(conductivity=5)
                    else:
                        result, options = _mechanical(mesh), dict(young=120, poisson=.2)
                    result.write_vtu(self.path)
                    tree = ET.parse(self.path)
                    array = tree.find(f".//DataArray[@Name='{name}']")
                    tokens = array.text.split()
                    if value is None:
                        tokens[1], tokens[2] = tokens[2], tokens[1]
                    else:
                        tokens[0] = value
                    array.text = " ".join(tokens)
                    tree.write(self.path)
                    with self.assertRaisesRegex(AssertionError, reason):
                        validate_vtu(self.path, dim=dim, **options)


if __name__ == "__main__":
    unittest.main()
