"""End to end on the real binaries, against closed-form solutions.

Linear fields are exact for first-order elements, so only the solver tolerance
remains.
"""

import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402

REL = 1e-7


class Case(unittest.TestCase):
    def close(self, got, expected, scale):
        self.assertEqual(len(got), len(expected))
        for g, e in zip(got, expected):
            self.assertLessEqual(abs(g - e), REL * scale, f"{got} != {expected}")


class Mechanics(Case):
    E, NU, S = 210e9, 0.3, 100e6

    def test_plane_tension(self):
        mesh = catory.rectangle(2.0, 0.5, 5, 3)
        model = catory.PlaneModel(mesh, self.E, self.NU, thickness=0.02)
        model.fix("xmin", ux=0)
        model.fix(0, uy=0)
        model.traction("xmax", tx=self.S)
        result = model.solve()
        scale = self.S * 2.0 / self.E
        for (x, y), u in zip(mesh.points, result.displacement):
            self.close(u, (self.S * x / self.E, -self.NU * self.S * y / self.E), scale)
        for stress, vm in zip(result.stress, result.von_mises):
            self.close(stress, (self.S, 0, 0), self.S)
            self.close((vm,), (self.S,), self.S)
        force = self.S * 0.5 * 0.02
        self.close((sum(result.reaction[n][0] for n in mesh.nodes("xmin")),), (-force,), force)

    def test_solid_tension(self):
        mesh = catory.box(1.0, 0.2, 0.3, 4, 2, 2)
        model = catory.SolidModel(mesh, self.E, self.NU)
        model.fix("xmin", ux=0)
        model.fix("ymin", uy=0)
        model.fix("zmin", uz=0)
        model.traction("xmax", tx=self.S)
        result = model.solve()
        scale = self.S / self.E
        for (x, y, z), u in zip(mesh.points, result.displacement):
            self.close(u, (scale * x, -self.NU * scale * y, -self.NU * scale * z), scale)
        for stress, vm in zip(result.stress, result.von_mises):
            self.close(stress, (self.S, 0, 0, 0, 0, 0), self.S)
            self.close((vm,), (self.S,), self.S)
        force = self.S * 0.2 * 0.3
        self.close((sum(result.reaction[n][0] for n in mesh.nodes("xmin")),), (-force,), force)

    def test_nodal_force_and_prescribed_displacement(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        model = catory.PlaneModel(mesh, 1000.0, 0.0, thickness=1.0)
        model.fix("xmin", ux=0)
        model.fix(0, uy=0)
        model.fix("xmax", ux=0.001)
        model.force(1, fy=0.0)
        result = model.solve()
        for stress in result.stress:
            self.close(stress, (1.0, 0, 0), 1.0)


    def test_traction_follows_the_thickness(self):
        model = catory.PlaneModel(catory.rectangle(1, 1, 1, 1), 1000.0, 0.0, thickness=1.0)
        model.clamp("xmin")
        model.traction("xmax", tx=10.0)
        for thickness in (1.0, 2.0):
            model.thickness = thickness
            for stress in model.solve().stress:
                self.close(stress, (10.0, 0, 0), 10.0)


class Thermal(Case):
    def test_plate_with_flux(self):
        mesh = catory.rectangle(0.2, 0.1, 6, 3)
        model = catory.ThermalModel(mesh, 50.0, thickness=0.01, temperature_unit="degC")
        model.temperature("xmin", 100.0)
        model.flux("xmax", 2000.0)
        result = model.solve()
        for (x, _), t in zip(mesh.points, result.temperature):
            self.close((t,), (100 + 40 * x,), 100)
        for q in result.flux:
            self.close(q, (-2000, 0), 2000)
        self.close((sum(result.reaction),), (-2000 * 0.1 * 0.01,), 2)

    def test_block_between_two_temperatures(self):
        mesh = catory.box(0.5, 0.2, 0.1, 4, 2, 2)
        model = catory.ThermalModel(mesh, 15.0)
        model.temperature("xmin", 300.0)
        model.temperature("xmax", 400.0)
        result = model.solve()
        for (x, _, _), t in zip(mesh.points, result.temperature):
            self.close((t,), (300 + 200 * x,), 400)
        for q in result.flux:
            self.close(q, (-15 * 200, 0, 0), 3000)

    def test_source_is_balanced(self):
        mesh = catory.box(0.1, 0.1, 0.1, 3, 3, 3)
        model = catory.ThermalModel(mesh, 15.0)
        model.temperature("xmin", 0.0)
        model.source(1e6)
        result = model.solve()
        self.close((result.energy["source_W"], sum(result.reaction)), (1000.0, -1000.0), 1000)

    def test_source_converges_to_parabola(self):
        # -k T'' = Q with T(0) = T(L) = 0: T(L/2) = Q L^2 / (8 k).
        errors = []
        for n in (4, 8):
            mesh = catory.rectangle(1.0, 0.25, n, 2)
            model = catory.ThermalModel(mesh, 2.0, thickness=1.0)
            model.temperature("xmin", 0.0)
            model.temperature("xmax", 0.0)
            model.source(16.0)
            result = model.solve()
            errors.append(max(abs(t - 4 * x * (1 - x))
                              for (x, _), t in zip(mesh.points, result.temperature)))
        self.assertLess(errors[1], 1e-7 + errors[0] / 3)
        self.assertLess(errors[0], 0.1)


class ThermalExpansion(Case):
    E, NU, ALPHA = 210e9, 0.3, 1.2e-5

    def thermal(self, mesh, values, unit="K", thickness=0.02):
        thermal = catory.ThermalModel(mesh, 1.0, thickness=thickness, temperature_unit=unit)
        if isinstance(values, (int, float)):
            thermal.temperature(list(range(len(mesh.points))), values)
        else:
            for node, value in enumerate(values):
                thermal.temperature(node, value)
        return thermal.solve()

    def test_free_expansion_from_a_thermal_result(self):
        mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        result = self.thermal(mesh, 310.0)
        model = catory.PlaneModel(mesh, self.E, self.NU, thickness=0.02)
        model.fix(0, ux=0, uy=0)
        model.fix(1, uy=0)
        model.thermal_expansion(result, alpha=self.ALPHA, reference=300.0)
        solved = model.solve()
        eps = self.ALPHA * 10.0
        for (x, y), u in zip(mesh.points, solved.displacement):
            self.close(u, (eps * x, eps * y), abs(eps))
        for stress in solved.stress:
            self.close(stress, (0.0, 0.0, 0.0), self.E * eps)
        for reaction in solved.reaction:
            self.close(reaction, (0.0, 0.0), self.E * 0.02 * eps)
        self.assertIn("expansion", model.to_text())
        self.assertIn("temperature 1 310.0", model.to_text())

    def test_units_and_reference_conversion(self):
        mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        cases = (
            (self.thermal(mesh, 30.0, "degC"), 20.0, "degC"),
            (self.thermal(mesh, 30.0, "degC"), 293.15, "K"),
            (self.thermal(mesh, 303.15, "K"), 20.0, "degC"),
            (self.thermal(mesh, 310.0, "K"), 300.0, "K"),
        )
        sigma = -self.E * self.ALPHA * 10.0 / (1 - self.NU)
        for result, reference, unit in cases:
            with self.subTest(unit=unit, reference=reference, source=result.temperature_unit):
                model = catory.PlaneModel(mesh, self.E, self.NU, thickness=0.02)
                model.fix([0, 1, 2], ux=0.0, uy=0.0)
                model.thermal_expansion(result, alpha=self.ALPHA, reference=reference, unit=unit)
                solved = model.solve()
                self.close(solved.stress[0], (sigma, sigma, 0.0), abs(sigma))
                direct = model.solve(direct=True)
                self.close(direct.stress[0], solved.stress[0], abs(sigma))

    def test_negative_input_and_atomic_rejections(self):
        mesh = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])
        result = self.thermal(mesh, 290.0)
        model = catory.PlaneModel(mesh, 1000.0, 0.25, thickness=0.1)
        model.fix([0, 1, 2], ux=0.0, uy=0.0)
        # Negative temperature difference gives tensile thermal stress.
        model.thermal_expansion(result, alpha=1e-4, reference=300.0)
        solved = model.solve()
        want = 1000.0 * 1e-4 * 10.0 / (1 - 0.25)
        self.close(solved.stress[0], (want, want, 0.0), want)
        before = model.to_text()

        bad_mesh = catory.rectangle(2.0, 1.0, 2, 1)
        bad_result = self.thermal(bad_mesh, 0.0)
        reordered = catory.Mesh(mesh.points, [(0, 2, 1)])
        reordered_result = self.thermal(reordered, 0.0)
        for call in (
                lambda: model.thermal_expansion(result, alpha=math.nan, reference=300.0),
                lambda: model.thermal_expansion(result, alpha=math.inf, reference=300.0),
                lambda: model.thermal_expansion(result, alpha="x", reference=300.0),
                lambda: model.thermal_expansion(result, alpha=1e-5, reference=math.nan),
                lambda: model.thermal_expansion(result, alpha=1e-5, reference=300.0, unit="C"),
                lambda: model.thermal_expansion(bad_result, alpha=1e-5, reference=300.0),
                lambda: model.thermal_expansion(reordered_result, alpha=1e-5, reference=300.0),
                lambda: model.thermal_expansion(model.solve(), alpha=1e-5, reference=300.0),
        ):
            with self.subTest(call=call):
                with self.assertRaises(catory.ModelError):
                    call()
                self.assertEqual(model.to_text(), before)
        saved = result.temperature[0]
        result.temperature[0] = math.nan
        try:
            with self.assertRaises(catory.ModelError):
                model.thermal_expansion(result, alpha=1e-5, reference=300.0)
            self.assertEqual(model.to_text(), before)
        finally:
            result.temperature[0] = saved

    def test_mesh_mismatch_with_same_dimension(self):
        mesh = catory.rectangle(1.0, 1.0, 1, 1)
        other = catory.rectangle(1.0, 1.0, 2, 1)
        result = self.thermal(other, 10.0)
        model = catory.PlaneModel(mesh, 1000.0, 0.3, 0.1)
        model.fix([0, 1, 2, 3], ux=0.0, uy=0.0)
        with self.assertRaises(catory.ModelError):
            model.thermal_expansion(result, alpha=1e-5, reference=0.0)


class Direct(Case):
    """`direct=` against the closed forms, and the factor size it reports."""

    def models(self):
        mechanical = []
        for model in (catory.PlaneModel(catory.rectangle(2.0, 0.5, 5, 3), 210e9, 0.3, 0.02),
                      catory.SolidModel(catory.box(1.0, 0.2, 0.3, 4, 2, 2), 210e9, 0.3)):
            model.clamp("xmin")
            model.traction("xmax", tx=1e6)
            mechanical.append((model, "displacement"))
        thermal = catory.ThermalModel(catory.rectangle(0.2, 0.1, 6, 3), 50.0, thickness=0.01)
        thermal.temperature("xmin", 100.0)
        thermal.flux("xmax", 2000.0)
        return mechanical + [(thermal, "temperature")]

    def test_same_field_as_the_default_and_factor_bytes(self):
        for model, field in self.models():
            with self.subTest(type(model).__name__):
                iterative = model.solve()
                direct = model.solve(direct=True)
                self.assertEqual((iterative.method, iterative.factor_bytes), ("cg", 0))
                self.assertEqual(direct.method, "ldlt")
                self.assertGreater(direct.factor_bytes, 0)
                self.assertEqual(model.solve(direct=1).factor_bytes, direct.factor_bytes)
                self.assertLessEqual(direct.residual, 1e-8)
                flat = lambda rows: [v for row in rows
                                     for v in (row if isinstance(row, tuple) else (row,))]
                want = flat(getattr(iterative, field))
                self.close(flat(getattr(direct, field)), want, max(map(abs, want)))

    def test_memory_limit_reaches_python(self):
        model = catory.SolidModel(catory.box(2.0, 1.0, 1.0, 20, 10, 10), 210e9, 0.3)
        model.clamp("xmin")
        model.traction("xmax", ty=1e6)
        with self.assertRaises(catory.SolveFailed) as caught:
            model.solve(direct=1)
        self.assertIn("above the limit of 1048576", caught.exception.stderr)

    def test_bad_values_are_refused_before_any_run(self):
        model = self.models()[0][0]
        for value in (0, -1, 1048577, 1.5, "8", None):
            with self.subTest(value=value), self.assertRaises(catory.ModelError):
                model.solve(binary="/nonexistent/plane", direct=value)

    def test_output_of_the_other_method_is_refused(self):
        model = self.models()[0][0]
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder, "fake")
            fake.write_text('#!/bin/sh\ncat "$(dirname "$0")/reply"\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            for asked in (False, True):
                model.solve(workdir=folder, direct=not asked)
                Path(folder, "reply").write_text(Path(folder, "results.txt").read_text())
                with self.subTest(direct=asked), self.assertRaises(catory.OutputError):
                    model.solve(binary=fake, direct=asked)


class Diagnostics(unittest.TestCase):
    def plane(self, poisson=0.3):
        return catory.PlaneModel(catory.rectangle(1, 1, 2, 2), 1e9, poisson, 0.1)

    def test_mechanism(self):
        with self.assertRaises(catory.InputRejected) as caught:
            self.plane().solve()
        self.assertEqual(caught.exception.returncode, 2)
        self.assertIn("mechanism", str(caught.exception))

    def test_rejected_line_is_quoted(self):
        with self.assertRaises(catory.InputRejected) as caught:
            self.plane(poisson=0.5).solve()
        self.assertEqual(caught.exception.input_line, "material 1000000000.0 0.5")
        self.assertIn("nu must satisfy", str(caught.exception))

    def test_no_temperature_reference(self):
        model = catory.ThermalModel(catory.box(1, 1, 1, 1, 1, 1), 1.0)
        with self.assertRaisesRegex(catory.InputRejected, "no temperature reference"):
            model.solve()

    def test_solve_failure(self):
        model = self.plane()
        model.clamp("xmin")
        model.young = 1e-300
        model.force(8, fx=1e300)
        with self.assertRaises(catory.SolveFailed) as caught:
            model.solve()
        self.assertEqual(caught.exception.returncode, 1)

    def test_python_side_errors(self):
        model = self.plane()
        model.clamp("xmin")
        model.clamp("ymin")  # shared corner, same value
        for call in [lambda: model.fix("xmin", ux=1.0),
                     lambda: model.fix("left", ux=0),
                     lambda: model.fix("xmin", uz=0),
                     lambda: model.force(99, fx=1),
                     lambda: model.force(1, fx=math.nan),
                     lambda: model.traction("xmax"),
                     lambda: catory.SolidModel(model.mesh, 1, 0),
                     lambda: catory.ThermalModel(model.mesh, 1)]:
            with self.assertRaises(catory.ModelError):
                call()

    def test_conflict_leaves_the_model_unchanged(self):
        mesh = catory.rectangle(1, 1, 1, 1)
        plane = catory.PlaneModel(mesh, 1000.0, 0.0, 1.0)
        thermal = catory.ThermalModel(mesh, 1.0, 1.0)
        last = mesh.nodes("xmax")[-1]
        for model, prescribe in (
                (plane, lambda where, v: plane.fix(where, ux=v)),
                (thermal, thermal.temperature)):
            prescribe(last, 0.0)
            before = model.to_text()
            with self.assertRaises(catory.ModelError):
                prescribe("xmax", 1.0)
            self.assertEqual(model.to_text(), before)

    def test_bad_diagnostics_are_refused(self):
        mesh = catory.rectangle(1, 1, 1, 1)
        plane = catory.PlaneModel(mesh, 1e9, 0.3, 0.1)
        solid = catory.SolidModel(catory.box(1, 1, 1, 1, 1, 1), 1e9, 0.3)
        thermal = catory.ThermalModel(mesh, 1.0, 1.0)
        plane.clamp("xmin")
        solid.clamp("xmin")
        thermal.temperature("xmin", 0.0)
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder, "fake")
            fake.write_text('#!/bin/sh\ncat "$(dirname "$0")/reply"\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            for model, head in ((plane, "# equilibrium"), (solid, "# equilibrium"),
                                (thermal, "# energy")):
                model.solve(workdir=folder)
                good = Path(folder, "results.txt").read_text()
                lines = good.splitlines()
                balance = next(line for line in lines if line.startswith(head))
                solver = next(line for line in lines if line.startswith("# solver"))
                pairs = balance.split()[2:]
                bad = [balance + " extra_W 0", balance + " " + " ".join(pairs[-2:]),
                       balance.rsplit(" ", 1)[0], balance.rsplit(" ", 2)[0],
                       balance + "\n" + balance, ""]
                replies = [good.replace(balance, line) for line in bad]
                replies += [good.replace(solver, line) for line in (
                    solver + "\n" + solver, solver.rsplit(" ", 1)[0], solver.rsplit(" ", 1)[0] + " -1",
                    solver.replace("iterations ", "iterations 0.5 ignored "), "")]
                for text in replies:
                    with self.subTest(type(model).__name__, text=text[:400]):
                        Path(folder, "reply").write_text(text)
                        with self.assertRaises(catory.OutputError):
                            model.solve(binary=fake)

    def test_missing_binary(self):
        with self.assertRaisesRegex(catory.BinaryNotFoundError, "binary argument"):
            self.plane().solve(binary="/nonexistent/plane")

    def test_bad_output_is_refused(self):
        """A stand-in binary that alters the real output; exit status stays 0."""
        model = catory.PlaneModel(catory.rectangle(1, 1, 1, 1), 1e9, 0.3, 0.1)
        model.clamp("xmin")
        with tempfile.TemporaryDirectory() as folder:
            model.solve(workdir=folder)
            good = Path(folder, "results.txt").read_text()
            self.assertEqual(Path(folder, "model.txt").read_text(), model.to_text())
            lines = good.splitlines(keepends=True)
            bad = {
                "empty": "",
                "truncated": good[:-7],
                "missing element": "".join(lines[:-1]),
                "nan": good.replace("node 1 0.0", "node 1 nan"),
                "other mesh": good.replace("node 2 1.0", "node 2 3.0"),
                "extra field": good.replace("\nnode 1 ", "\nnode 1 9.0 "),
            }
            fake = Path(folder, "fake")
            fake.write_text('#!/bin/sh\ncat "$(dirname "$0")/reply"\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            for name, text in bad.items():
                with self.subTest(name):
                    self.assertNotEqual(text, good)
                    Path(folder, "reply").write_text(text)
                    with self.assertRaises(catory.OutputError):
                        model.solve(binary=fake)


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {a.get("Name"): (int(a.get("NumberOfComponents", 1)), [float(v) for v in a.text.split()])
              for a in piece.iter("DataArray")}
    return piece, arrays


class Vtu(Case):
    def check_grid(self, mesh, piece, arrays, vtk_type):
        self.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
        self.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
        self.assertEqual(arrays["connectivity"][1], [n for c in mesh.cells for n in c])
        size = mesh.dim + 1
        self.assertEqual(arrays["offsets"][1], [size * (i + 1) for i in range(len(mesh.cells))])
        self.assertEqual(arrays["types"][1], [vtk_type] * len(mesh.cells))
        self.assertEqual(arrays["points"][1],
                         [v for p in mesh.points for v in p + (0.0,) * (3 - mesh.dim)])
        for tag, count in (("PointData", len(mesh.points)), ("CellData", len(mesh.cells))):
            for array in piece.find(tag):
                width, values = arrays[array.get("Name")]
                self.assertEqual(len(values), width * count)

    def test_mechanical(self):
        for mesh, model, vtk_type in (
                (m := catory.rectangle(1, 1, 2, 2), catory.PlaneModel(m, 1e9, 0.3, 0.1), 5),
                (s := catory.box(1, 1, 1, 2, 1, 1), catory.SolidModel(s, 1e9, 0.3), 10)):
            model.clamp("xmin")
            model.traction("xmax", ty=1e5)
            result = model.solve()
            with tempfile.TemporaryDirectory() as folder:
                result.write_vtu(Path(folder, "out.vtu"))
                piece, arrays = read_vtu(Path(folder, "out.vtu"))
            self.check_grid(mesh, piece, arrays, vtk_type)
            pad = (0.0,) * (3 - mesh.dim)
            self.assertEqual(arrays["displacement_m"], (3, [v for u in result.displacement for v in u + pad]))
            self.assertEqual(arrays["reaction_N"], (3, [v for r in result.reaction for v in r + pad]))
            self.assertEqual(arrays["von_mises_Pa"], (1, result.von_mises))
            width, stress = arrays["stress_Pa"]
            self.assertEqual(width, 6)
            xy = [s[2] if mesh.dim == 2 else s[3] for s in result.stress]
            self.assertEqual(stress[3::6], xy)

    def test_thermal(self):
        mesh = catory.box(1, 1, 1, 2, 2, 2)
        model = catory.ThermalModel(mesh, 2.0)
        model.temperature("xmin", 1.0)
        model.flux("zmax", 10.0)
        result = model.solve()
        with tempfile.TemporaryDirectory() as folder:
            result.write_vtu(Path(folder, "out.vtu"))
            piece, arrays = read_vtu(Path(folder, "out.vtu"))
        self.check_grid(mesh, piece, arrays, 10)
        self.assertEqual(arrays["temperature_K"], (1, result.temperature))
        self.assertEqual(arrays["reaction_W"], (1, result.reaction))
        self.assertEqual(arrays["heat_flux_W_m2"], (3, [v for q in result.flux for v in q]))


class Examples(unittest.TestCase):
    def test_examples_run(self):
        env = dict(os.environ, PYTHONPATH=str(PACKAGE))
        for script in sorted((PACKAGE / "examples").glob("*.py")):
            with self.subTest(script.name), tempfile.TemporaryDirectory() as folder:
                done = subprocess.run([sys.executable, str(script), "out.vtu"], cwd=folder,
                                      env=env, capture_output=True, text=True, timeout=300)
                self.assertEqual(done.returncode, 0, done.stderr)
                ET.parse(Path(folder, "out.vtu"))


if __name__ == "__main__":
    unittest.main()
