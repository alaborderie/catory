"""Engineering cases through the real Blood binaries and the independent VTU reader."""

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path[:0] = [str(HERE.parent), str(HERE)]
import catory
from test_vtu_chain import MECHANICAL, validate_vtu


E, NU, LOAD = 200e9, .3, 10e6


class SolverVTU(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def export(self, result, measure, cell_groups=None, **options):
        path = self.folder / "result.vtu"
        before = result.mesh.cells.copy()
        result.write_vtu(path, cell_groups=cell_groups)
        self.assertEqual(result.mesh.cells, before)
        return validate_vtu(path, dim=result.mesh.dim, expected_measure=measure, **options)

    def test_plane_tension_and_cantilever(self):
        for imported in (False, True):
            for bending in (False, True):
                for direct in (False, True):
                    with self.subTest(imported=imported, bending=bending, direct=direct):
                        if imported:
                            mesh, groups = catory.read_gmsh(DATA / "series_2d_v41.msh")
                            left, right, nu = "left", "right", 0.
                            model = catory.PlaneModel(mesh, E, nu, .02)
                            young = [None]*len(mesh.cells)
                            for group, modulus in (("soft", E/2), ("stiff", E)):
                                material = catory.Material(young=modulus, poisson=nu)
                                model.assign_material(groups[group], material)
                                for i in groups[group].cells:
                                    young[i] = modulus
                            self.assertNotIn(None, young)
                        else:
                            mesh = catory.rectangle(4, .5, 8, 3)
                            left, right, young, nu = "xmin", "xmax", E, NU
                            model = catory.PlaneModel(mesh, E, NU, .02)
                        if bending:
                            model.fix(left, ux=0, uy=0)
                            model.traction(right, ty=-LOAD)
                        else:
                            model.fix(left, ux=0)
                            model.fix(0, uy=0)
                            model.traction(right, tx=LOAD)
                        result = model.solve(direct=direct)
                        self.assertEqual(result.method, "ldlt" if direct else "cg")
                        point, cell = self.export(result, 2, young=young, poisson=nu)
                        if bending:
                            self.assertLess(sum(point["displacement_m"][v][1]
                                                for v in mesh.nodes(right)), 0)
                        else:
                            for stress in cell["stress_Pa"]:
                                self.assertAlmostEqual(stress[0], LOAD, delta=LOAD*1e-7)

    def solid(self, mesh, names, shear):
        left, right, bottom, back = names
        model = catory.SolidModel(mesh, E, NU)
        if shear:
            model.fix(left, ux=0, uy=0, uz=0)
            model.traction(right, ty=LOAD)
        else:
            model.fix(left, ux=0)
            model.fix(bottom, uy=0)
            model.fix(back, uz=0)
            model.traction(right, tx=LOAD)
        point, cell = self.export(model.solve(), 1, young=E, poisson=NU)
        if shear:
            self.assertGreater(sum(point["displacement_m"][v][1] for v in mesh.nodes(right)), 0)
        else:
            for stress in cell["stress_Pa"]:
                self.assertAlmostEqual(stress[0], LOAD, delta=LOAD*1e-7)

    def test_solid_tension_and_shear(self):
        for fixture in (None, "tetra_v22.msh", "tetra_v41.msh"):
            mesh = (catory.read_gmsh(DATA / fixture)[0] if fixture
                    else catory.box(1, 1, 1, 2, 2, 2))
            names = (("1", "2", "3", "4") if fixture == "tetra_v22.msh"
                     else ("xmin", "xmax", "ymin", "zmin"))
            for shear in (False, True):
                with self.subTest(fixture=fixture, shear=shear):
                    self.solid(mesh, names, shear)

    def test_sparse_unordered_gmsh_ids(self):
        lines = (DATA / "tetra_v22.msh").read_text().splitlines()
        nodes = lines.index("$Nodes") + 2
        elements = lines.index("$Elements") + 2
        tags = {str(i): str(1000 - 17*i) for i in range(1, 9)}
        for i in range(nodes, lines.index("$EndNodes")):
            tag, coords = lines[i].split(maxsplit=1)
            lines[i] = tags[tag] + " " + coords
        for i in range(elements, lines.index("$EndElements")):
            fields = lines[i].split()
            fields[0] = str(5000 - 13*int(fields[0]))
            start = 3 + int(fields[2])
            fields[start:] = [tags[v] for v in fields[start:]]
            lines[i] = " ".join(fields)
        path = self.folder / "sparse.msh"
        path.write_text("\n".join(lines) + "\n")
        mesh, _ = catory.read_gmsh(path)
        self.solid(mesh, ("1", "2", "3", "4"), False)

    def test_inverted_simplexes(self):
        for mesh in (catory.rectangle(1, 1, 2, 2), catory.box(1, 1, 1, 2, 2, 2)):
            with self.subTest(dim=mesh.dim):
                mesh.cells = [(a, c, b, *rest) for a, b, c, *rest in mesh.cells]
                before = mesh.cells.copy()
                if mesh.dim == 2:
                    model = catory.PlaneModel(mesh, E, NU, .02)
                    model.fix("xmin", ux=0)
                    model.fix(0, uy=0)
                    model.traction("xmax", tx=LOAD)
                    self.export(model.solve(), 1, young=E, poisson=NU)
                else:
                    self.solid(mesh, ("xmin", "xmax", "ymin", "zmin"), False)
                self.assertEqual(mesh.cells, before)

    def test_conduction(self):
        for mesh in (catory.rectangle(1, 1, 4, 2), catory.box(1, 1, 1, 4, 2, 2)):
            for unit, cold in (("K", 300), ("degC", 26.85)):
                with self.subTest(dim=mesh.dim, unit=unit):
                    model = catory.ThermalModel(mesh, 15, temperature_unit=unit,
                                                thickness=.02 if mesh.dim == 2 else None)
                    model.temperature("xmin", cold)
                    model.temperature("xmax", cold+100)
                    _, cell = self.export(model.solve(), 1, conductivity=15, temperature_unit=unit)
                    for flux in cell["heat_flux_W_m2"]:
                        self.assertAlmostEqual(flux[0], -1500, delta=1e-4)

    def test_thermoelasticity(self):
        mesh = catory.rectangle(1, 1, 3, 2)
        thermal = catory.ThermalModel(mesh, 15, thickness=.02)
        thermal.temperature("xmin", 300)
        thermal.temperature("xmax", 320)
        temperatures = thermal.solve()
        self.export(temperatures, 1, conductivity=15, temperature_unit="K")
        # Free expansion under uniform heating: zero stress, exact affine displacement.
        uniform = catory.ThermalModel(mesh, 15, thickness=.02)
        uniform.temperature(list(range(len(mesh.points))), 310)
        uniform_t = uniform.solve()
        alpha = 1.2e-5
        dt = 10.0
        free = catory.PlaneModel(mesh, E, NU, .02)
        free.fix(0, ux=0, uy=0)
        free.fix(1, uy=0)
        free.thermal_expansion(uniform_t, alpha=alpha, reference=300)
        point, cell = self.export(free.solve(), 1, expect_arrays=MECHANICAL)
        eps_th = alpha * dt
        for (x, y), u in zip(mesh.points, point["displacement_m"]):
            self.assertAlmostEqual(u[0], eps_th * x, delta=1e-9)
            self.assertAlmostEqual(u[1], eps_th * y, delta=1e-9)
        for stress in cell["stress_Pa"]:
            self.assertLess(max(map(abs, stress)), 1e-4 * E * eps_th)
        # Fully clamped under uniform heating: sigma_xx = sigma_yy = -E*alpha*dT/(1-nu).
        clamped = catory.PlaneModel(mesh, E, NU, .02)
        clamped.fix(list(range(len(mesh.points))), ux=0, uy=0)
        clamped.thermal_expansion(uniform_t, alpha=alpha, reference=300)
        _, c_cell = self.export(clamped.solve(), 1, expect_arrays=MECHANICAL)
        want = -E * eps_th / (1 - NU)
        for sxx, syy, szz, sxy, syz, sxz in c_cell["stress_Pa"]:
            self.assertAlmostEqual(sxx, want, delta=1e-5 * abs(want))
            self.assertAlmostEqual(syy, want, delta=1e-5 * abs(want))
            self.assertLess(max(abs(szz), abs(sxy), abs(syz), abs(sxz)), 1e-5 * abs(want))

    def test_nonlinear_strips(self):
        for law, parameters, extra in (
                ("plastic", (100e6, 25e9), {"plastic_strain", "equivalent_plastic_strain"}),
                ("mazars", (1e-4, .5, 2000., 1.34, 2537.), {"damage", "kappa"}),
                ("at2", (1e-5, .1, 1e-4), {"damage", "mean_g"})):
            with self.subTest(law=law):
                if law == "plastic":
                    mesh = catory.rectangle(1, 1, 4, 4)
                    young, nu, thickness, peak = 100e9, 0., 1., 3.5e-3
                else:
                    mesh = catory.rectangle(1, .2, 2, 2)
                    young, nu, thickness, peak = 1000., .3, .1, 3e-4
                model = catory.PlaneModel(mesh, young, nu, thickness, fractions=(.5, 1.),
                                          **{law: parameters})
                model.fix("xmin", ux=0)
                model.fix(0, uy=0)
                model.fix("xmax", ux=peak)
                result = model.solve(direct=law == "at2")
                point, cell = self.export(result, 1 if law == "plastic" else .2,
                                          expect_arrays=set(MECHANICAL) | extra)
                field = "equivalent_plastic_strain" if law == "plastic" else "damage"
                self.assertGreater(max((point if law == "at2" else cell)[field]), 0)

    def test_gmsh_v22_and_v41_cell_groups_real_solves(self):
        # 2D Gmsh 4.1 multi-material (series_2d_v41.msh): mechanical.
        mesh41, groups41 = catory.read_gmsh(DATA / "series_2d_v41.msh")
        stiff = catory.Material(young=200e9, poisson=0.0, conductivity=100.0)
        soft = catory.Material(young=100e9, poisson=0.0, conductivity=50.0)
        plane41 = catory.PlaneModel(mesh41, 200e9, 0.0, 1.0)
        plane41.assign_material(groups41["stiff"], stiff)
        plane41.assign_material(groups41["soft"], soft)
        plane41.fix("left", ux=0.0)
        plane41.fix(0, uy=0.0)
        plane41.traction("right", tx=100e6)
        moduli41 = [200e9 if i in groups41["stiff"].cells else 100e9
                    for i in range(len(mesh41.cells))]
        _, cell41 = self.export(plane41.solve(direct=True), 2.0, cell_groups=groups41,
                                young=moduli41, poisson=0.0, expected_groups=groups41)
        for name, group in groups41.items():
            self.assertEqual([i for i, v in enumerate(cell41["group_" + name]) if v == 1],
                             list(group.cells))
            for idx in group.cells:
                self.assertAlmostEqual(cell41["stress_Pa"][idx][0], 100e6, delta=1e2)

        # 2D Gmsh 2.2 named groups with XML-special characters and distinct conductivities.
        msh22 = self.folder / "bilayer_v22.msh"
        msh22.write_text("""$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
4
1 1 "left"
1 2 "right"
2 10 "zone & A"
2 20 "zone B"
$EndPhysicalNames
$Nodes
6
10 0 0 0
20 1 0 0
30 2 0 0
40 0 1 0
50 1 1 0
60 2 1 0
$EndNodes
$Elements
6
1 1 2 1 1 10 40
2 1 2 2 2 30 60
3 2 2 10 1 10 20 50
4 2 2 10 1 10 50 40
5 2 2 20 2 20 30 60
6 2 2 20 2 20 60 50
$EndElements
""", encoding="utf-8")
        mesh22, groups22 = catory.read_gmsh(msh22)
        self.assertEqual(set(groups22), {"zone & A", "zone B"})
        th22 = catory.ThermalModel(mesh22, 10.0, thickness=1.0, temperature_unit="degC")
        th22.assign_material(groups22["zone & A"], catory.Material(conductivity=20.0))
        th22.assign_material(groups22["zone B"], catory.Material(conductivity=40.0))
        th22.temperature("left", 0.0)
        th22.temperature("right", 60.0)
        # Series thermal resistance: R = 1/20 + 1/40 = 3/40 => q_x = -800 W/m2,
        # and interface temperature at x = 1 is T(1) = 800 / 20 = 40 degC (swapped gives 20 degC).
        th_point22, th_cell22 = self.export(th22.solve(), 2.0, cell_groups=groups22,
                                            temperature_unit="degC", expected_groups=groups22)
        for idx, (x, _) in enumerate(mesh22.points):
            if abs(x - 1.0) <= 1e-12:
                self.assertAlmostEqual(th_point22["temperature_degC"][idx], 40.0, delta=1e-6)
        for name, group in groups22.items():
            self.assertEqual([i for i, v in enumerate(th_cell22["group_" + name]) if v == 1],
                             list(group.cells))
            for idx in group.cells:
                self.assertAlmostEqual(th_cell22["heat_flux_W_m2"][idx][0], -800.0, delta=1e-4)

        # 3D Gmsh 2.2 (numeric fallback "10") and Gmsh 4.1 (named "body"): solid + thermal.
        for fixture, grp_name, bnd in (
                ("tetra_v22.msh", "10", ("1", "2", "3", "4")),
                ("tetra_v41.msh", "body", ("xmin", "xmax", "ymin", "zmin"))):
            with self.subTest(fixture=fixture):
                mesh3d, groups3d = catory.read_gmsh(DATA / fixture)
                self.assertEqual(set(groups3d), {grp_name})
                solid3d = catory.SolidModel(mesh3d, E, NU)
                solid3d.fix(bnd[0], ux=0.0)
                solid3d.fix(bnd[2], uy=0.0)
                solid3d.fix(bnd[3], uz=0.0)
                solid3d.traction(bnd[1], tx=50e6)
                _, c3d = self.export(solid3d.solve(), 1.0, cell_groups=groups3d,
                                     young=E, poisson=NU, expected_groups=groups3d)
                self.assertEqual(c3d["group_" + grp_name], (1,) * len(mesh3d.cells))
                th3d = catory.ThermalModel(mesh3d, 15.0, temperature_unit="K")
                th3d.temperature(bnd[0], 300.0)
                th3d.temperature(bnd[1], 400.0)
                _, tc3d = self.export(th3d.solve(), 1.0, cell_groups=groups3d,
                                      conductivity=15.0, temperature_unit="K",
                                      expected_groups=groups3d)
                self.assertEqual(tc3d["group_" + grp_name], (1,) * len(mesh3d.cells))


if __name__ == "__main__":
    unittest.main()
