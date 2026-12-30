"""T3 plane strain. Only PlaneStrainSolves needs the plane and thermal binaries."""

import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
ROOT = PACKAGE.parent
sys.path.insert(0, str(PACKAGE))
import catory
from catory.results import read_mechanical

PLANE = Path(os.environ.get("PLANE_BINARY") or os.environ.get("CATORY_PLANE") or (ROOT / "plane/build/plane"))
THERMAL = Path(os.environ.get("THERMAL_BINARY") or os.environ.get("CATORY_THERMAL") or (ROOT / "thermal/build/thermal"))


def triangle():
    return catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)], {"base": [(0, 1)]})


class PlaneStrainAPI(unittest.TestCase):
    def setUp(self):
        self.mesh = triangle()

    def model(self, **options):
        return catory.PlaneModel(self.mesh, 200e9, .25, .1, **options)

    def rejected(self, model, action):
        before = model.to_text(), model.hypothesis, model.plane_strain
        with self.assertRaises(catory.ModelError):
            action()
        self.assertEqual((model.to_text(), model.hypothesis, model.plane_strain), before)

    def test_toggle(self):
        model = self.model()
        self.assertIs(model.plane_strain, False)
        self.assertEqual(model.hypothesis, "plane_stress")
        original = list(model._lines())
        self.assertNotIn("plane_strain", original)
        model.plane_strain = True
        self.assertEqual(model.hypothesis, "plane_strain")
        self.assertTrue(original[1].startswith("material "))
        self.assertEqual(list(model._lines()), original[:2] + ["plane_strain"] + original[2:])
        self.assertEqual(model.to_text(), self.model(plane_strain=True).to_text())
        model.plane_strain = False
        self.assertEqual(list(model._lines()), original)
        for value in (None, 0, 1, "true"):
            with self.assertRaises(catory.ModelError):
                self.model(plane_strain=value)
            self.rejected(model, lambda: setattr(model, "plane_strain", value))

    def test_incompatible_options_are_atomic(self):
        plastic = (1e8, 1e9)
        at2 = (10, .1, 1e-6)
        mazars = (1e-4, .9, 100, .8, 200)
        for options in (dict(plastic_elements={0: plastic}), dict(at2_spectral=True),
                        dict(at2_cracks=[0]), dict(at2_platens={1: -.01})):
            with self.subTest(options=options), self.assertRaisesRegex(catory.ModelError, "plane_strain"):
                self.model(plane_strain=True, **options)
        for options in (dict(plastic=plastic),
                        dict(plastic=plastic, plastic_elements={0: plastic}),
                        dict(hyperelastic=True), dict(mazars=mazars), dict(at2=at2),
                        dict(at2=at2, at2_cracks=[0]), dict(at2=at2, at2_spectral=True),
                        dict(at2=at2, at2_spectral=True, at2_platens={1: -.01}),
                        dict(frictions={2: (0, .3)})):
            with self.subTest(options=options):
                with self.assertRaises(catory.ModelError):
                    self.model(plane_strain=True, **options)
                model = self.model(**options)
                self.rejected(model, lambda: setattr(model, "plane_strain", True))

        model = self.model(plane_strain=True)
        for name, value in (("hyperelastic", True), ("plastic", plastic), ("mazars", mazars),
                            ("at2", at2), ("at2_spectral", True), ("at2_cracks", [0]),
                            ("at2_crack_nodes", [1])):
            with self.subTest(name=name):
                self.rejected(model, lambda: setattr(model, name, value))
        self.rejected(model, lambda: model.at2_crack(0))
        self.rejected(model, lambda: model.at2_platen(1, -.01))
        self.rejected(model, lambda: model.friction(2, 0, .3))
        self.rejected(model, lambda: model.plastic_element(0, plastic))
        self.rejected(model, lambda: model.assign_plastic(self.mesh.cell_group([0]), plastic))

    def test_loads_and_fractions(self):
        model = self.model(plane_strain=True, fractions=[.5, 1])
        model.clamp("base")
        model.force(2, fy=10)
        model.fix(2, ux=0)
        self.assertIn("fractions 0.5 1.0", model.to_text())


HYPOTHESIS = "# hypothesis plane_strain"
ENERGY = "# energy elastic_J 0.125"
HEADER = "# element id sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa"
ROW = "element 1 11 22 -33 44 99"
STRAIN = f"""# catory plane: nodes 3 elements 1 dofs 6
# dofs total 6 free 3
# solver cg jacobi iterations 3 relative_residual 1e-15
# equilibrium sum_fx_N 0 sum_fy_N 0 sum_mz_Nm 0
{HYPOTHESIS}
{ENERGY}
# node id x_m y_m ux_m uy_m rx_N ry_N
node 1 0 0 0 0 -1 0
node 2 1 0 0.01 0 0 0
node 3 0 1 0 -0.02 0 0
{HEADER}
{ROW}
"""
STRESS = (STRAIN.replace(f"{HYPOTHESIS}\n{ENERGY}\n", "")
          .replace(" szz_Pa", "").replace(" -33", ""))


def export(result):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plane.vtu"
        result.write_vtu(path)
        arrays = ET.parse(path).findall(".//CellData/DataArray")
        return {a.get("Name"): (int(a.get("NumberOfComponents", "1")),
                                list(map(float, a.text.split()))) for a in arrays}


class PlaneStrainOutput(unittest.TestCase):
    def test_read_and_export(self):
        for strain, output in ((False, STRESS), (True, STRAIN)):
            result = read_mechanical("plane", triangle(), output, plane_strain=strain)
            self.assertEqual(result.hypothesis, "plane_strain" if strain else "plane_stress")
            self.assertEqual(result.elastic_energy, .125 if strain else None)
            self.assertEqual(result.elastic_energy_J, result.elastic_energy)
            self.assertEqual(result.stress, [(11, 22, 44)])
            self.assertEqual(result.stress_zz, [-33] if strain else [])
            self.assertEqual(result.von_mises, [99])
            arrays = export(result)
            self.assertEqual(arrays["stress_Pa"], (6, [11, 22, -33 if strain else 0, 44, 0, 0]))
            self.assertEqual(arrays["von_mises_Pa"], (1, [99]))
            if strain:
                self.assertEqual(arrays["stress_zz_Pa"], (1, [-33]))
            else:
                self.assertNotIn("stress_zz_Pa", arrays)

    def test_invalid_output(self):
        for old, new in ((HYPOTHESIS, "# hypothesis plane_stress"),
                         (ENERGY, "# energy elastic_J -1"), (ENERGY, "# energy elastic_J NaN"),
                         (ENERGY, "# energy total_J 1"), (ENERGY, ENERGY + " 1"),
                         (HEADER, HEADER.replace("szz_Pa", "sxy_Pa")),
                         (ROW, ROW + " 1"), (ROW, ROW.replace(" -33", "")),
                         (ROW, ROW.replace("-33", "inf")), (ROW, ROW.replace("99", "-1"))):
            with self.subTest(new=new), self.assertRaises(catory.OutputError):
                read_mechanical("plane", triangle(), STRAIN.replace(old, new), plane_strain=True)
        for line in (HYPOTHESIS, ENERGY, HEADER):
            for replacement in ("", line + "\n" + line):
                with self.subTest(line=line, replacement=replacement), self.assertRaises(catory.OutputError):
                    read_mechanical("plane", triangle(), STRAIN.replace(line, replacement),
                                    plane_strain=True)
        for output in (STRAIN, STRESS + ENERGY + "\n", STRESS + HYPOTHESIS + "\n",
                       STRESS.replace("44 99", "44 99 0")):
            with self.assertRaises(catory.OutputError):
                read_mechanical("plane", triangle(), output)
        with self.assertRaises(catory.OutputError):
            read_mechanical("plane", triangle(), STRESS, plane_strain=True)
        with self.assertRaises(catory.OutputError):
            read_mechanical("solid", catory.box(1, 1, 1, 1, 1, 1), STRAIN, plane_strain=True)

    def test_model_requires_its_own_output_format(self):
        model = catory.PlaneModel(triangle(), 10000, .25, 1, plane_strain=True)
        model.clamp([0, 2])
        model.fix(1, ux=.001, uy=0)
        balanced = f"""# catory plane: nodes 3 elements 1 dofs 6
# dofs total 6 free 0
# solver cg jacobi iterations 0 relative_residual 0
# equilibrium sum_fx_N 0 sum_fy_N 0 sum_mz_Nm 0
{HYPOTHESIS}
# energy elastic_J 0.003
# node id x_m y_m ux_m uy_m rx_N ry_N
node 1 0 0 0 0 -6 -2
node 2 1 0 0.001 0 6 0
node 3 0 1 0 0 0 2
{HEADER}
element 1 12 4 4 0 8
"""
        self.assertEqual(model._read(balanced, "cg").stress_zz, [4])
        with self.assertRaises(catory.OutputError):
            model._read(STRESS, "cg")
        model.plane_strain = False
        with self.assertRaises(catory.OutputError):
            model._read(balanced, "cg")

    def test_invalid_export(self):
        result = read_mechanical("plane", triangle(), STRAIN, plane_strain=True)
        for values in ([], [1, 2], [math.nan], [math.inf]):
            with self.assertRaises(catory.OutputError):
                export(replace(result, stress_zz=values))
        with self.assertRaises(catory.OutputError):
            export(replace(result, hypothesis="plane_stress"))
        mesh = catory.Mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 2, 3)])
        with self.assertRaises(catory.OutputError):
            export(replace(result, mesh=mesh, hypothesis=None, displacement=[(0,)*3]*4,
                           reaction=[(0,)*3]*4, stress=[(0,)*6]))
        # Out-of-order # energy / # hypothesis lines must also be rejected.
        swapped = STRAIN.replace(f"{HYPOTHESIS}\n{ENERGY}\n", f"{ENERGY}\n{HYPOTHESIS}\n")
        self.assertNotEqual(swapped, STRAIN)
        with self.assertRaises(catory.OutputError):
            read_mechanical("plane", triangle(), swapped, plane_strain=True)
        late_energy = STRAIN.replace(f"{ENERGY}\n", "") + f"{ENERGY}\n"
        self.assertNotEqual(late_energy, STRAIN)
        with self.assertRaises(catory.OutputError):
            read_mechanical("plane", triangle(), late_energy, plane_strain=True)


def bilayer(reverse):
    points = [(x, y) for y in range(3) for x in range(2)]
    pair = ((0, 1, 2), (1, 3, 2)) if reverse else ((0, 1, 3), (0, 3, 2))
    cells = [tuple(i + offset for i in cell) for offset in (0, 2) for cell in pair]
    return catory.Mesh(points, cells, {
        "base": [(0, 1)], "top": [(4, 5)],
        "left": [(0, 2), (2, 4)], "right": [(1, 3), (3, 5)],
    })


def bilayer_reference(heated):
    """Two unit squares. Invert 3D compliance for prescribed ex, ez=0, sy and tau."""
    ex, sy, tau, thickness = Q(1, 5000), Q(12_000_000), Q(3_000_000), Q(1, 10)
    displacement = [(0, 0), (ex, 0)]
    reaction = [[-tau*thickness/2, -sy*thickness/2] for _ in range(2)]
    reaction.extend([[Q(0), Q(0)] for _ in range(4)])
    stresses = []
    offset = height_change = energy = Q(0)
    for layer, (young, nu, ppm) in enumerate(((Q(200_000_000_000), Q(1, 4), 12),
                                              (Q(90_000_000_000), Q(-1, 5), 7))):
        theta = Q(ppm * (30 if heated else 0), 10**6)
        sx = (young * (ex - (1 + nu)*theta) + nu*(1 + nu)*sy) / (1 - nu**2)
        sz = nu*(sx + sy) - young*theta
        ey = (sy - nu*(sx + sz))/young + theta
        gamma = 2*(1 + nu)*tau/young
        offset += gamma
        height_change += ey
        displacement.extend([(offset, height_change), (offset + ex, height_change)])
        for node in (2*layer, 2*layer + 2):
            reaction[node][0] -= sx*thickness/2
            reaction[node + 1][0] += sx*thickness/2
        vm2 = ((sx - sy)**2 + (sy - sz)**2 + (sz - sx)**2)/2 + 3*tau**2
        stresses.extend([(sx, sy, tau, sz, math.sqrt(vm2))]*2)
        energy += thickness*(sx*(ex - theta) + sy*(ey - theta) - sz*theta + tau*gamma)/2
    return displacement, reaction, stresses, energy


def quarter_cylinder(n, pressure, young, nu):
    """Unit inner radius, outer radius 2, unit axial length, 2n angular intervals."""
    stride = 2*n + 1
    points = []
    for i in range(n + 1):
        radius = 1 + i/n
        for j in range(stride):
            angle = math.pi*j/(4*n)
            points.append((radius*math.cos(angle) if j < 2*n else 0., radius*math.sin(angle)))
    cells = []
    for i in range(n):
        for j in range(2*n):
            a = i*stride + j
            b = a + stride
            cells.extend([(a, b, b + 1), (a, b + 1, a + 1)])
    mesh = catory.Mesh(points, cells)
    model = catory.PlaneModel(mesh, young, nu, 1, plane_strain=True)
    model.fix(range(0, len(points), stride), uy=0)
    model.fix(range(stride - 1, len(points), stride), ux=0)
    # Integrate pressure times the inward-facing cavity wall's radial normal.
    for j in range(2*n):
        x, y = points[j]
        xx, yy = points[j + 1]
        for node in (j, j + 1):
            model.force(node, fx=pressure*(yy - y)/2, fy=pressure*(x - xx)/2)
    return model


class PlaneStrainSolves(unittest.TestCase):
    def test_bilayer(self):
        for reverse in (False, True):
            for direct in (False, True):
                for heated in (False, True):
                    with self.subTest(reverse=reverse, direct=direct, heated=heated):
                        self.check_bilayer(reverse, direct, heated)

    def check_bilayer(self, reverse, direct, heated):
        mesh = bilayer(reverse)
        model = catory.PlaneModel(mesh, 200e9, .25, .1, plane_strain=True)
        upper = catory.CellGroup(mesh, [2, 3])
        model.assign_material(upper, catory.Material(young=90e9, poisson=-.2, alpha=7e-6))
        if heated:
            thermal = catory.ThermalModel(mesh, 15, thickness=.1)
            thermal.temperature("base", 330)
            thermal.temperature("top", 330)
            field = thermal.solve(binary=THERMAL, direct=direct)
            for value in field.temperature:
                self.assertAlmostEqual(value, 330, delta=1e-8)
            model.thermal_expansion(field, alpha=12e-6, reference=300)
        displacement, reaction, stresses, energy = bilayer_reference(heated)
        for node, (ux, _) in enumerate(displacement):
            model.fix(node, ux=float(ux))
        model.fix("base", uy=0)
        model.traction("left", ty=-3e6)
        model.traction("right", ty=3e6)
        model.traction("top", tx=3e6, ty=12e6)
        result = model.solve(binary=PLANE, direct=direct)
        self.assertEqual(result.method, "ldlt" if direct else "cg")
        self.assertEqual(result.hypothesis, "plane_strain")
        for i in range(6):
            for axis in (0, 1):
                self.assertAlmostEqual(result.displacement[i][axis], float(displacement[i][axis]),
                                       delta=1e-11)
                self.assertAlmostEqual(result.reaction[i][axis], float(reaction[i][axis]), delta=.1)
        arrays = export(result)
        for i, expected in enumerate(stresses):
            actual = (*result.stress[i], result.stress_zz[i], result.von_mises[i])
            for got, want in zip(actual, expected):
                self.assertAlmostEqual(got, float(want), delta=1.)
            sx, sy, tau, sz, vm = actual
            self.assertEqual(arrays["stress_Pa"][1][6*i:6*i+6], [sx, sy, sz, tau, 0, 0])
            self.assertEqual(arrays["stress_zz_Pa"][1][i], sz)
            self.assertEqual(arrays["von_mises_Pa"][1][i], vm)
        self.assertAlmostEqual(result.elastic_energy_J, float(energy), delta=float(energy)*1e-7)
        for key in ("sum_fx_N", "sum_fy_N", "sum_mz_Nm"):
            self.assertAlmostEqual(result.equilibrium[key], 0, delta=.1)

    def test_lame_convergence(self):
        pressure, young, nu = 10e6, 200e9, .3
        # Radial/hoop stresses A -/+ B/r². Energy = half the pressure work.
        a, b = pressure/3, 4*pressure/3
        inner_u = (1 + nu)*((1 - 2*nu)*a + b)/young
        energy = math.pi*pressure*inner_u/4
        for direct in (False, True):
            previous = (math.inf,)*3
            for n in (4, 8, 16):
                with self.subTest(n=n, direct=direct):
                    model = quarter_cylinder(n, pressure, young, nu)
                    result = model.solve(binary=PLANE, direct=direct)
                    self.assertEqual(result.method, "ldlt" if direct else "cg")
                    mesh = model.mesh
                    zz_error = vm_error = area = 0.
                    for i, cell in enumerate(mesh.cells):
                        x, y = (sum(mesh.points[k][axis] for k in cell)/3 for axis in (0, 1))
                        vm = math.hypot((1 - 2*nu)*a, math.sqrt(3)*b/(x*x + y*y))
                        weight = mesh.signed_measure(i)
                        area += weight
                        zz_error += weight*(result.stress_zz[i] - 2*nu*a)**2
                        vm_error += weight*(result.von_mises[i] - vm)**2
                    errors = (math.sqrt(zz_error/area)/pressure,
                              math.sqrt(vm_error/area)/pressure,
                              abs(result.elastic_energy_J/energy - 1))
                    for error, old in zip(errors, previous):
                        self.assertLess(error, old)
                    previous = errors
                    if n == 16:
                        for error, limit in zip(errors, (.05, .08, .02)):
                            self.assertLess(error, limit)

    def test_default_plane_stress(self):
        mesh = catory.rectangle(2, 1, 2, 1)
        model = catory.PlaneModel(mesh, 200e9, .25, .1)
        model.fix("xmin", ux=0)
        model.fix(0, uy=0)
        model.traction("xmax", tx=10e6)
        result = model.solve(binary=PLANE)
        self.assertEqual(result.hypothesis, "plane_stress")
        self.assertEqual(result.stress_zz, [])
        self.assertIsNone(result.elastic_energy_J)
        for (x, y), (ux, uy) in zip(mesh.points, result.displacement):
            self.assertAlmostEqual(ux, 5e-5*x, delta=1e-11)
            self.assertAlmostEqual(uy, -1.25e-5*y, delta=1e-11)
        for sx, sy, tau in result.stress:
            self.assertAlmostEqual(sx, 10e6, delta=1)
            self.assertAlmostEqual(sy, 0, delta=1)
            self.assertAlmostEqual(tau, 0, delta=1)
        self.assertNotIn("stress_zz_Pa", export(result))


if __name__ == "__main__":
    unittest.main()
