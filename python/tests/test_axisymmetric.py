"""Axisymmetric linear T3 elasticity: exact solutions and negative controls."""

import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
ROOT = PACKAGE.parent
sys.path.insert(0, str(PACKAGE))
import catory
from catory.results import read_mechanical

PLANE = Path(os.environ.get("PLANE_BINARY") or os.environ.get("CATORY_PLANE")
             or (ROOT / "plane/build/plane"))
PI = math.pi


def invoke(text, *options):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text(text)
        return subprocess.run([str(PLANE), *options, str(path)],
                              capture_output=True, timeout=120)


def grid_model(nr, nz, a, b, length, young, nu, **kwargs):
    # Build the same mesh through catory so both the API and solver are exercised.
    points = []
    cells = []
    for j in range(nz + 1):
        for i in range(nr + 1):
            points.append((a + (b - a) * i / nr, length * j / nz))
    for j in range(nz):
        for i in range(nr):
            p = j * (nr + 1) + i
            q = p + 1
            s = p + nr + 1
            t = s + 1
            cells.extend([(p, q, t), (p, t, s)])
    mesh = catory.Mesh(points, cells)
    model = catory.PlaneModel(mesh, young, nu, axisymmetric=True)
    if kwargs.get("fix_z", True):
        for i in range(nr + 1):
            model.fix(i, uy=0.0)
    inner_pressure = kwargs.get("inner_pressure", 0.0)
    outer_pressure = kwargs.get("outer_pressure", 0.0)
    if inner_pressure or outer_pressure:
        dz = length / nz
        for j in range(nz):
            lo = j * (nr + 1)
            hi = lo + nr
            fi = PI * a * inner_pressure * dz
            fo = -PI * b * outer_pressure * dz
            for node in (lo, lo + nr + 1):
                model.force(node, fx=fi)
            for node in (hi, hi + nr + 1):
                model.force(node, fx=fo)
    top_stress = kwargs.get("top_stress", 0.0)
    if top_stress:
        dr = (b - a) / nr
        for i in range(nr):
            r0 = a + dr * i
            r1 = r0 + dr
            n0 = nz * (nr + 1) + i
            n1 = n0 + 1
            model.force(n0, fy=2 * PI * top_stress * dr * (2 * r0 + r1) / 6)
            model.force(n1, fy=2 * PI * top_stress * dr * (r0 + 2 * r1) / 6)
    if kwargs.get("unstable_axis", False):
        model.fix(0, ux=0.0)
    return model


class AxisymmetricAPI(unittest.TestCase):
    def mesh(self):
        return catory.Mesh([(0, 0), (1, 0), (0, 1)], [(0, 1, 2)])

    def test_model_and_hypothesis(self):
        model = catory.PlaneModel(self.mesh(), 1000, .25, axisymmetric=True)
        self.assertTrue(model.axisymmetric)
        self.assertEqual(model.hypothesis, "axisymmetric")
        text = model.to_text()
        self.assertIn("\naxisymmetric\n", text)
        self.assertNotIn("thickness", text)
        self.assertIn("material 1000.0 0.25", text)
        with self.assertRaises(catory.ModelError):
            model.axisymmetric = False
        self.assertTrue(model.axisymmetric)
        model.thickness = 1.0
        model.axisymmetric = False
        self.assertEqual(model.hypothesis, "plane_stress")
        self.assertIn("thickness 1.0", model.to_text())

    def test_thickness_is_required_outside_axisymmetric(self):
        mesh = self.mesh()
        for options in ({}, {"plane_strain": True}):
            with self.subTest(options=options):
                with self.assertRaisesRegex(catory.ModelError, "thickness"):
                    catory.PlaneModel(mesh, 1000, .25, **options)
        explicit = catory.PlaneModel(mesh, 1000, .25, 2.0)
        self.assertEqual(explicit.to_text().splitlines()[0], "thickness 2.0")
        with self.assertRaisesRegex(catory.ModelError, "thickness"):
            catory.PlaneModel(mesh, 1000, .25, 1.0, axisymmetric=True)
        axis = catory.PlaneModel(mesh, 1000, .25, axisymmetric=True)
        with self.assertRaisesRegex(catory.ModelError, "thickness"):
            axis.thickness = 1.0
            axis.to_text()

    def test_incompatible_options_are_atomic(self):
        mesh = self.mesh()
        plastic = (1e8, 1e9)
        at2 = (10.0, .1, 1e-6)
        mazars = (1e-4, .9, 100, .8, 200)
        for options in (dict(plane_strain=True),
                        dict(plastic=plastic),
                        dict(plastic_elements={0: plastic}),
                        dict(hyperelastic=True),
                        dict(mazars=mazars),
                        dict(at2=at2),
                        dict(at2_spectral=True),
                        dict(at2_cracks=[0]),
                        dict(at2_platens={1: -.01}),
                        dict(frictions={2: (0, .3)})):
            with self.subTest(options=options):
                with self.assertRaises(catory.ModelError):
                    catory.PlaneModel(mesh, 1000, .25, axisymmetric=True, **options)
        with self.assertRaisesRegex(catory.ModelError, "thickness"):
            catory.PlaneModel(mesh, 1000, .25, 2.0, axisymmetric=True)
        model = catory.PlaneModel(mesh, 1000, .25, axisymmetric=True)
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.plane_strain = True
        model.thickness = 2.0
        with self.assertRaises(catory.ModelError):
            model.axisymmetric = True
        model.thickness = None
        self.assertEqual(model.to_text(), before)
        model.plane_strain = False
        for name, value in (("hyperelastic", True), ("plastic", plastic),
                            ("mazars", mazars), ("at2", at2),
                            ("at2_spectral", True), ("at2_cracks", [0])):
            with self.subTest(name=name), self.assertRaises(catory.ModelError):
                setattr(model, name, value)
        with self.assertRaises(catory.ModelError):
            model.friction(2, 0, .3)
        with self.assertRaises(catory.ModelError):
            model.plastic_element(0, plastic)

    def test_material_element_and_fractions(self):
        mesh = catory.Mesh(
            [(0, 0), (1, 0), (0, 1), (1, 1)],
            [(0, 1, 2), (1, 3, 2)])
        # Two stacked triangles with different moduli in series.
        model = catory.PlaneModel(mesh, 1000.0, .25, axisymmetric=True,
                                  fractions=[.5, 1.0])
        model.fix(0, uy=0)
        model.fix(1, uy=0)
        model.force(2, fy=10.0)
        model.force(3, fy=10.0)
        model.assign_material(catory.CellGroup(mesh, [1]), catory.Material(young=2000.0, poisson=.25))
        text = model.to_text()
        self.assertIn("material_element 2 2000.0 0.25", text)
        self.assertIn("fractions 0.5 1.0", text)
        result = model.solve(binary=PLANE)
        self.assertEqual(result.hypothesis, "axisymmetric")
        self.assertEqual(len(result.fraction_history), 2)
        self.assertEqual(result.fraction_history[-1].fraction, 1.0)
        self.assertEqual(len(result.stress_tt), 2)
        self.assertIn("sum_fr_N", result.equilibrium)
        self.assertIn("sum_fz_N", result.equilibrium)


class AxisymmetricSolver(unittest.TestCase):
    def test_uniform_axial_traction_exact_including_axis(self):
        radius, length = 2.0, 3.0
        young, nu, sigma = 210e9, 0.3, 100e6
        for direct in (False, True):
            with self.subTest(direct=direct):
                model = grid_model(4, 4, 0.0, radius, length, young, nu,
                                   top_stress=sigma)
                result = model.solve(binary=PLANE, direct=direct)
                self.assertEqual(result.method, "ldlt" if direct else "cg")
                self.assertEqual(result.hypothesis, "axisymmetric")
                self.assertEqual(result.stress_tt, [
                    result.stress_tt[i] for i in range(len(result.stress))])
                u_scale = max(sigma * radius / young, sigma * length / young)
                force = sigma * PI * radius ** 2
                for node, (r, z) in enumerate(model.mesh.points):
                    ur, uz = result.displacement[node]
                    self.assertAlmostEqual(ur, -nu * sigma * r / young, delta=1e-9 * u_scale)
                    self.assertAlmostEqual(uz, sigma * z / young, delta=1e-9 * u_scale)
                for (srr, szz, srz), stt, vm in zip(
                        result.stress, result.stress_tt, result.von_mises):
                    self.assertAlmostEqual(srr, 0.0, delta=1e-8 * sigma)
                    self.assertAlmostEqual(stt, 0.0, delta=1e-8 * sigma)
                    self.assertAlmostEqual(srz, 0.0, delta=1e-8 * sigma)
                    self.assertAlmostEqual(szz, sigma, delta=1e-8 * sigma)
                    self.assertAlmostEqual(vm, sigma, delta=1e-8 * sigma)
                self.assertAlmostEqual(result.equilibrium["sum_fr_N"], 0.0, delta=1e-7 * force)
                self.assertAlmostEqual(result.equilibrium["sum_fz_N"], 0.0, delta=1e-7 * force)
                bottom = sum(result.reaction[i][1] for i in range(5))
                self.assertAlmostEqual(bottom, -force, delta=1e-7 * force)

    def test_lame_thick_cylinder_converges(self):
        a, b, length = 1.0, 2.0, 1.0
        young, nu = 1000.0, 0.3
        pi, po = 3.0, 1.0
        denom = b * b - a * a
        A = (pi * a * a - po * b * b) / denom
        B = a * a * b * b * (pi - po) / denom
        radial = 2 * PI * length * (a * pi - b * po)
        for direct in (False, True):
            previous_u = previous_s = math.inf
            for n in (2, 4, 8):
                with self.subTest(direct=direct, n=n):
                    model = grid_model(n, n, a, b, length, young, nu,
                                       inner_pressure=pi, outer_pressure=po)
                    result = model.solve(binary=PLANE, direct=direct)
                    self.assertEqual(result.hypothesis, "axisymmetric")
                    u_scale = abs(((1 - nu) * A * b + (1 + nu) * B / a) / young)
                    err_u = 0.0
                    for node, (r, _z) in enumerate(model.mesh.points):
                        exact = ((1 - nu) * A * r + (1 + nu) * B / r) / young
                        err_u += (result.displacement[node][0] - exact) ** 2
                    err_u = math.sqrt(err_u / len(model.mesh.points)) / u_scale
                    stress_scale = abs(A) + abs(B) / (a * a)
                    err_s = 0.0
                    for cell, (srr, szz, srz), stt in zip(
                            model.mesh.cells, result.stress, result.stress_tt):
                        x, z = (sum(model.mesh.points[node][axis] for node in cell) / 3
                                for axis in (0, 1))
                        exact_rr = A - B / (x * x)
                        exact_tt = A + B / (x * x)
                        err_s += (((srr - exact_rr) / stress_scale) ** 2
                                  + ((stt - exact_tt) / stress_scale) ** 2
                                  + (szz / stress_scale) ** 2
                                  + (srz / stress_scale) ** 2)
                    err_s = math.sqrt(err_s / (4 * len(model.mesh.cells)))
                    if n > 2:
                        self.assertLess(err_u, previous_u * 0.8)
                        self.assertLess(err_s, previous_s * 0.8)
                    previous_u, previous_s = err_u, err_s
                    self.assertAlmostEqual(result.equilibrium["sum_fr_N"], radial,
                                           delta=1e-6 * radial)
                    self.assertAlmostEqual(result.equilibrium["sum_fz_N"], 0.0,
                                           delta=1e-6 * radial)
                    if n == 8:
                        self.assertLess(err_u, 0.03)
                        self.assertLess(err_s, 0.15)

    def test_axis_regularity_and_refused_radial_fix(self):
        base = ("axisymmetric\nmaterial 1000 0.25\n"
                "node 1 0 0\nnode 2 2 0\nnode 3 0 1\n"
                "element 1 1 2 3\n")
        bad = invoke(base + "fix 1 x 1e-6\nfix 1 y 0\n")
        self.assertEqual(bad.returncode, 2, bad.stderr)
        self.assertEqual(bad.stdout, b"")
        self.assertIn(b"axisymmetric", bad.stderr)
        self.assertIn(b"axis", bad.stderr)
        for direct in (False, True):
            with self.subTest(direct=direct):
                model = catory.PlaneModel(
                    catory.Mesh([(0, 0), (2, 0), (0, 1)], [(0, 1, 2)]),
                    1000.0, .25, axisymmetric=True)
                model.fix(0, ux=0.0, uy=0.0)
                model.fix(1, uy=0.0)
                model.fix(2, uy=0.0)
                model.force(1, fx=1.0)
                result = model.solve(binary=PLANE, direct=direct)
                self.assertEqual(result.displacement[0][0], 0.0)
                self.assertEqual(result.displacement[2][0], 0.0)

    def test_axial_equilibrium_with_single_axial_support(self):
        for nu in (0.25, 0.0):
            text = (f"axisymmetric\nmaterial 1000 {nu}\n"
                    "node 1 1 0\nnode 2 2 0\nnode 3 1 1\n"
                    "element 1 1 2 3\nfix 1 y 0\nforce 2 x 1\n")
            for options in ((), ("--direct",)):
                with self.subTest(nu=nu, options=options):
                    run = invoke(text, *options)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    line = next(line for line in run.stdout.decode().splitlines()
                                if line.startswith("# equilibrium"))
                    fields = line.split()
                    fz = float(fields[fields.index("sum_fz_N") + 1])
                    self.assertTrue(math.isfinite(fz))
                    self.assertLess(abs(fz), 1e-10)
        for bad_nu in (-0.9999999999999999, 0.4999999999999999):
            with self.subTest(bad_nu=bad_nu):
                bad = invoke(f"axisymmetric\nmaterial 1000 {bad_nu!r}\n"
                             "node 1 1 0\nnode 2 2 0\nnode 3 1 1\n"
                             "element 1 1 2 3\nfix 1 y 0\nforce 2 x 1\n")
                self.assertEqual(bad.returncode, 2, bad.stderr)
                self.assertIn(b"singular limits", bad.stderr)

    def test_extreme_geometry_scales(self):
        tiny = ("axisymmetric\nmaterial 1000 0.25\n"
                "node 1 0 0\nnode 2 1e-110 0\nnode 3 0 1e-110\n"
                "element 1 1 2 3\n"
                "fix 1 y 0\nfix 2 x 0\nfix 2 y 0\nfix 3 y 1e-113\n")
        expected = 0.4 * math.pi * 1e-220
        for options in ((), ("--direct",)):
            with self.subTest(options=options):
                run = invoke(tiny, *options)
                self.assertEqual(run.returncode, 0, run.stderr)
                rows = {}
                for line in run.stdout.decode().splitlines():
                    fields = line.split()
                    if fields and fields[0] == "node":
                        rows[int(fields[1])] = [float(v) for v in fields[2:]]
                for node in (1, 3):
                    value = rows[node][5]
                    self.assertTrue(math.isfinite(value))
                    self.assertGreater(abs(value), 0.0)
                    self.assertAlmostEqual(abs(value) / expected, 1.0, delta=1e-9)
        huge = tiny.replace("1e-110", "1e110")
        for options in ((), ("--direct",)):
            with self.subTest(options=options, huge=True):
                run = invoke(huge, *options)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertEqual(run.stdout, b"")
                self.assertIn(b"scale", run.stderr)
                self.assertNotIn(b"material contrast", run.stderr)

    def test_negative_controls(self):
        base = ("axisymmetric\nmaterial 1000 0.25\n"
                "node 1 0 0\nnode 2 1 0\nnode 3 0 1\n"
                "element 1 1 2 3\n")
        self.assertEqual(invoke(base + "fix 1 y 0\n").returncode, 0)
        incompatible = [
            "plane_strain",
            "thickness 1",
            "axisymmetric",
            "plastic 1 0",
            "plastic_element 1 1 0",
            "hyperelastic",
            "mazars 1 0 0 0 0",
            "at2 1 1 0.1",
            "at2_spectral 1 1 0.1",
            "at2_crack 1",
            "at2_platen 1 0",
            "friction 1 0 0",
            "expansion 0.001 0\ntemperature 1 0\ntemperature 2 0\ntemperature 3 0",
        ]
        for extra in incompatible:
            with self.subTest(extra=extra):
                text = base + extra + "\n"
                run = invoke(text)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertEqual(run.stdout, b"")
                self.assertIn(b"axisymmetric", run.stderr)
                keyword = extra.split()[0].encode()
                if keyword != b"axisymmetric":
                    self.assertIn(keyword, run.stderr)
        for name, text in (
                ("negative radius", base.replace("node 1 0 0", "node 1 -0.1 0")),
                ("zero centroid", "axisymmetric\nmaterial 1000 0.25\n"
                 "node 1 0 0\nnode 2 0 1\nnode 3 0 2\nelement 1 1 2 3\n"),
                ("mechanism", base + "fix 1 x 0\n")):
            with self.subTest(name=name):
                run = invoke(text)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertEqual(run.stdout, b"")
                self.assertIn(b"axisymmetric" if name != "mechanism" else b"mechanism",
                              run.stderr)
        for extra in ("axisymmetric 1", "axisymmetric\naxisymmetric"):
            with self.subTest(extra=extra):
                run = invoke(base + extra + "\n")
                self.assertEqual(run.returncode, 2)
                self.assertEqual(run.stdout, b"")


if __name__ == "__main__":
    unittest.main()
