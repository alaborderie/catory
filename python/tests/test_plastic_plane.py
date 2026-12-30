"""End to end tests of plane-stress 2D plasticity and its Python steering.

The oracle is the uniaxial strip in plane/examples/plastic_strip.txt: a 1 m x 1 m square, thickness 1 m,
E = 100 GPa, nu = 0, sy = 100 MPa, H = 25 GPa, right edge driven by
ux = D * v with D = 3.5 mm at fractions v = 0.5, 1.0, 0.4, 0.0. Because the
solution is affine, every conforming T3 mesh reproduces it exactly.
"""

import json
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

E = 100e9
NU = 0.0
SY = 100e6
H = 25e9
THICKNESS = 1.0
PEAK = 3.5e-3
FRACTIONS = (0.5, 1.0, 0.4, 0.0)
ORACLE_REACTIONS = (1.15e8, 1.5e8, -6e7, -1.6e8)
REL = 1e-8


def make_strip(fractions):
    mesh = catory.rectangle(1.0, 1.0, 4, 4)
    model = catory.PlaneModel(
        mesh, E, NU, THICKNESS, plastic=(SY, H), fractions=fractions)
    model.fix("xmin", ux=0.0)
    model.fix(0, uy=0.0)
    model.fix("xmax", ux=PEAK)
    return model, mesh


def read_vtu(path):
    piece = ET.parse(path).getroot().find("UnstructuredGrid/Piece")
    arrays = {}
    for array in piece.iter("DataArray"):
        name = array.get("Name")
        width = int(array.get("NumberOfComponents", 1))
        values = [float(v) for v in array.text.split()]
        components = [array.get(f"ComponentName{i}")
                      for i in range(width)] if width > 1 else []
        arrays[name] = (width, values, components)
    return piece, arrays


def check_grid(test, mesh, piece, arrays, vtk_type):
    test.assertEqual(int(piece.get("NumberOfPoints")), len(mesh.points))
    test.assertEqual(int(piece.get("NumberOfCells")), len(mesh.cells))
    test.assertEqual(arrays["connectivity"][1],
                     [n for cell in mesh.cells for n in cell])
    size = mesh.dim + 1
    test.assertEqual(arrays["offsets"][1],
                     [size * (i + 1) for i in range(len(mesh.cells))])
    test.assertEqual(arrays["types"][1], [vtk_type] * len(mesh.cells))
    for tag, count in (("PointData", len(mesh.points)),
                       ("CellData", len(mesh.cells))):
        for array in piece.find(tag):
            width, values, _ = arrays[array.get("Name")]
            test.assertEqual(len(values), width * count)


class OracleStrip(unittest.TestCase):
    def close(self, got, want, scale, rel=REL):
        self.assertLessEqual(
            abs(got - want), rel * max(abs(scale), abs(want), 1e-300),
            f"got {got!r}, want {want!r}")

    def test_one_run_curve_reaction_and_final_plastic_state(self):
        model, mesh = make_strip(FRACTIONS)
        result = model.solve()
        records = result.fraction_history
        self.assertIsInstance(records, tuple)
        self.assertEqual(len(records), len(FRACTIONS))
        self.assertIs(result.fractions, records)
        for fraction, record, reaction in zip(
                FRACTIONS, records, ORACLE_REACTIONS):
            self.assertEqual(record.fraction, fraction)
            self.assertGreater(record.newton_iterations, 0)
            self.assertLessEqual(record.accepted_residual_norm, 1e-8)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
            self.close(record.sum_rx_N, reaction, abs(reaction))
            self.close(record.sum_fy_N, 0.0, 1.0, 1e-9)
        # The final stdout reactions on the driven right edge match the final
        # stderr summary.
        right = mesh.nodes("xmax")
        right_rx = sum(result.reaction[n][0] for n in right)
        self.close(right_rx, records[-1].sum_rx_N, 1.6e8, 1e-12)
        # Final stress after reverse flow: uniaxial compression -1.6e8 Pa.
        for sxx, syy, sxy in result.stress:
            self.close(sxx, -1.6e8, 1.6e8)
            self.close(syy, 0.0, 1.6e8)
            self.close(sxy, 0.0, 1.6e8)
        for vm in result.von_mises:
            self.close(vm, 1.6e8, 1.6e8)
        # Final net plastic strain (1.6e-3, -0.8e-3, 0); p from the tensor is
        # 1.6e-3. The engine's accumulated p is 2.4e-3, reached through
        # reverse flow, and is not the norm of the net final plastic strain.
        for index, (eps, p) in enumerate(zip(
                result.plastic_strain, result.equivalent_plastic_strain)):
            exx, eyy, exy = eps
            exz = 0.0
            ezz = -(exx + eyy)
            self.close(exx, 1.6e-3, 1.6e-3, 1e-7)
            self.close(eyy, -8e-4, 1.6e-3, 1e-7)
            self.close(exy, 0.0, 1.6e-3, 1e-7)
            norm = math.sqrt(2.0 / 3.0 * (
                exx * exx + eyy * eyy + ezz * ezz + 2.0 * (exy * exy + exz * exz)))
            self.close(p, norm, 1.6e-3, 1e-12)
            self.close(p, 1.6e-3, 1.6e-3, 1e-7)
            self.assertFalse(math.isclose(p, 2.4e-3, rel_tol=1e-3))
            # The yield surface records the accumulated value: q = sy + H p.
            self.close((abs(result.stress[index][0]) - SY) / H,
                       2.4e-3, 2.4e-3, 1e-8)
        # Lateral contraction after reverse flow is uy = -8e-4 * y everywhere.
        for (x, y), (ux, uy) in zip(mesh.points, result.displacement):
            self.close(ux, 0.0, 3.5e-3)
            self.close(uy, -8e-4 * y, 8e-4, 1e-7)

    def test_p_identity_on_monotonic_unload_and_reverse_prefixes(self):
        cases = (
            ((0.5,), 1.15e8, 6e-4, 6e-4),
            ((0.5, 1.0), 1.5e8, 2e-3, 2e-3),
            ((0.5, 1.0, 0.4), -6e7, 2e-3, 2e-3),
            ((0.5, 1.0, 0.4, 0.0), -1.6e8, 1.6e-3, 2.4e-3),
        )
        for fractions, stress_xx, p_tensor, p_accumulated in cases:
            with self.subTest(fractions=fractions):
                model, _ = make_strip(fractions)
                result = model.solve()
                record = result.fraction_history[-1]
                self.close(record.sum_rx_N, stress_xx, abs(stress_xx))
                for sxx, _, _ in result.stress:
                    self.close(sxx, stress_xx, abs(stress_xx))
                for eps, p in zip(result.plastic_strain,
                                  result.equivalent_plastic_strain):
                    exx, eyy, exy = eps
                    ezz = -(exx + eyy)
                    norm = math.sqrt(2.0 / 3.0 * (
                        exx * exx + eyy * eyy + ezz * ezz + 2.0 * exy * exy))
                    self.close(p, norm, p_tensor, 1e-12)
                    self.close(p, p_tensor, p_tensor, 1e-7)
                # Independent accumulated p from the isotropic hardening law
                # on the yield surface (fraction 0.4 is elastic unloading).
                if abs(stress_xx) > SY:
                    self.close((abs(stress_xx) - SY) / H,
                               p_accumulated, max(p_accumulated, 1e-12), 1e-8)
                else:
                    self.assertLess(abs(stress_xx), SY)

    def test_pcg_and_direct_agree(self):
        model, _ = make_strip(FRACTIONS)
        iterative = model.solve()
        direct = model.solve(direct=True)
        self.assertEqual((iterative.method, iterative.factor_bytes), ("cg", 0))
        self.assertEqual(direct.method, "ldlt")
        self.assertGreater(direct.factor_bytes, 0)
        self.assertEqual(len(iterative.fraction_history),
                         len(direct.fraction_history))
        for a, b in zip(iterative.fraction_history, direct.fraction_history):
            self.assertEqual(a.fraction, b.fraction)
            self.close(a.accepted_residual_norm, b.accepted_residual_norm,
                       1e-12, 1e-3)
            self.close(a.sum_rx_N, b.sum_rx_N, abs(a.sum_rx_N), 1e-7)
            self.close(a.sum_fy_N, b.sum_fy_N, 1.0, 1e-7)
        for rows_a, rows_b in ((iterative.displacement, direct.displacement),
                               (iterative.stress, direct.stress),
                               (iterative.reaction, direct.reaction)):
            for row_a, row_b in zip(rows_a, rows_b):
                for x, y in zip(row_a, row_b):
                    self.close(x, y, max(abs(x), abs(y), 1.0), 1e-7)
        for eps_a, eps_b in zip(iterative.plastic_strain, direct.plastic_strain):
            for x, y in zip(eps_a, eps_b):
                self.close(x, y, max(abs(x), abs(y), 1e-4), 1e-7)
        for a, b in zip(iterative.equivalent_plastic_strain,
                        direct.equivalent_plastic_strain):
            self.close(a, b, max(abs(a), abs(b), 1e-4), 1e-7)

    def test_vtu_exports_plastic_fields(self):
        model, mesh = make_strip(FRACTIONS)
        result = model.solve()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "strip.vtu"
            result.write_vtu(path)
            piece, arrays = read_vtu(path)
        check_grid(self, mesh, piece, arrays, 5)
        self.assertEqual(arrays["displacement_m"][0], 3)
        self.assertEqual(arrays["reaction_N"][0], 3)
        width, stress, components = arrays["stress_Pa"]
        self.assertEqual((width, components),
                         (6, ["XX", "YY", "ZZ", "XY", "YZ", "XZ"]))
        expected_stress = []
        for sxx, syy, sxy in result.stress:
            expected_stress += [sxx, syy, 0.0, sxy, 0.0, 0.0]
        self.assertEqual(stress, expected_stress)
        width, plastic, components = arrays["plastic_strain"]
        self.assertEqual((width, components),
                         (6, ["XX", "YY", "ZZ", "XY", "YZ", "XZ"]))
        expected_plastic = []
        for exx, eyy, exy in result.plastic_strain:
            expected_plastic += [exx, eyy, -(exx + eyy), exy, 0.0, 0.0]
        self.assertEqual(plastic, expected_plastic)
        width, p, _ = arrays["equivalent_plastic_strain"]
        self.assertEqual(width, 1)
        self.assertEqual(p, result.equivalent_plastic_strain)
        self.assertEqual(arrays["von_mises_Pa"][1], result.von_mises)
        # Linear elastic results keep no plastic arrays.
        elastic = catory.PlaneModel(mesh, E, NU, THICKNESS)
        elastic.fix("xmin", ux=0.0)
        elastic.fix(0, uy=0.0)
        elastic.fix("xmax", ux=PEAK)
        elastic_result = elastic.solve()
        self.assertEqual(elastic_result.plastic_strain, [])
        self.assertEqual(elastic_result.equivalent_plastic_strain, [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "elastic.vtu"
            elastic_result.write_vtu(path)
            _, elastic_arrays = read_vtu(path)
        self.assertNotIn("plastic_strain", elastic_arrays)
        self.assertNotIn("equivalent_plastic_strain", elastic_arrays)

    def test_thermal_strain_is_subtracted_in_plastic_recovery(self):
        mesh = catory.rectangle(1.0, 1.0, 2, 2)
        thermal = catory.ThermalModel(mesh, 1.0, thickness=1.0)
        thermal.temperature(list(range(len(mesh.points))), 330.0)
        field = thermal.solve()
        e, nu, sy, hardening = 1000.0, 0.3, 0.5, 100.0
        alpha, reference = 1e-4, 320.0
        eth = alpha * 10.0
        plane = catory.PlaneModel(
            mesh, e, nu, 1.0, plastic=(sy, hardening), fractions=(1.0,))
        plane.clamp(list(range(len(mesh.points))))
        plane.thermal_expansion(field, alpha=alpha, reference=reference)
        result = plane.solve()
        expected_p = (e * eth / (1.0 - nu) - sy) / (
            hardening + e / (2.0 * (1.0 - nu)))
        stress = -(sy + hardening * expected_p)
        for row in result.stress:
            self.close(row[0], stress, abs(stress), 1e-6)
            self.close(row[1], stress, abs(stress), 1e-6)
            self.close(row[2], 0.0, abs(stress), 1e-6)
        for eps, p in zip(result.plastic_strain,
                          result.equivalent_plastic_strain):
            exx, eyy, exy = eps
            self.close(exx, -expected_p / 2.0, expected_p, 1e-5)
            self.close(eyy, -expected_p / 2.0, expected_p, 1e-5)
            self.close(exy, 0.0, expected_p, 1e-5)
            ezz = -(exx + eyy)
            norm = math.sqrt(2.0 / 3.0 * (
                exx * exx + eyy * eyy + ezz * ezz + 2.0 * exy * exy))
            self.close(p, expected_p, expected_p, 1e-5)
            self.close(p, norm, expected_p, 1e-12)


class CurveExample(unittest.TestCase):
    def test_curve_example_one_run_values_and_files(self):
        script = PACKAGE / "examples" / "plastic_curve.py"
        with tempfile.TemporaryDirectory() as folder:
            json_path = Path(folder) / "curve.json"
            vtu_path = Path(folder) / "final.vtu"
            env = dict(os.environ, PYTHONPATH=str(PACKAGE))
            done = subprocess.run(
                [sys.executable, str(script), str(json_path), str(vtu_path)],
                cwd=folder, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            history = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(history), len(FRACTIONS))
            for fraction, row, reaction in zip(
                    FRACTIONS, history, ORACLE_REACTIONS):
                self.assertEqual(row["fraction"], fraction)
                self.assertAlmostEqual(row["prescribed_ux_m"], PEAK * fraction,
                                       delta=1e-15)
                self.assertAlmostEqual(row["sum_reactions_N"], reaction,
                                       delta=1e-6 * abs(reaction))
                self.assertIsInstance(row["iterations"], int)
                self.assertGreater(row["iterations"], 0)
                self.assertGreaterEqual(row["residual"], 0.0)
                self.assertLessEqual(row["residual"], 1e-8)
            piece, arrays = read_vtu(vtu_path)
            self.assertEqual(int(piece.get("NumberOfCells")), 32)
            self.assertEqual(arrays["plastic_strain"][0], 6)
            self.assertEqual(arrays["equivalent_plastic_strain"][0], 1)
            self.assertAlmostEqual(
                max(arrays["equivalent_plastic_strain"][1]), 1.6e-3, delta=1e-9)
            self.assertIn("1.150000e+08", done.stdout)
            self.assertIn("-1.600000e+08", done.stdout)
            self.assertIn("-8.000000e-04", done.stdout)


class PlaneModelApi(unittest.TestCase):
    def setUp(self):
        self.mesh = catory.rectangle(1.0, 1.0, 2, 1)

    def test_linear_fractions_history_and_plastic_element_solve(self):
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, fractions=(0.5, 1.0))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=0.001)
        result = model.solve()
        self.assertEqual([r.fraction for r in result.fraction_history],
                         [0.5, 1.0])
        for record in result.fraction_history:
            self.assertEqual(record.newton_iterations, 0)
            self.assertGreaterEqual(record.accepted_residual_norm, 0.0)
        right = self.mesh.nodes("xmax")
        right_rx = sum(result.reaction[n][0] for n in right)
        self.assertAlmostEqual(
            result.fraction_history[-1].sum_rx_N / right_rx, 1.0, delta=1e-11)
        # Per-element plastic overrides: the soft zone yields, the strong one
        # stays elastic.
        points = [(0.0, 0.0), (0.0, 0.2), (0.5, 0.1), (1.0, 0.0), (1.0, 0.2)]
        cells = [(0, 1, 2), (2, 3, 4)]
        mesh = catory.Mesh(points, cells)
        bowtie = catory.PlaneModel(
            mesh, 1000.0, 0.3, 0.1, plastic=(100.0, 2000.0),
            plastic_elements={1: (300.0, 2000.0)}, fractions=(0.8, 1.0))
        bowtie.fix([0, 1], ux=0.0)
        bowtie.fix(0, uy=0.0)
        bowtie.fix([3, 4], ux=0.2)
        solved = bowtie.solve()
        self.assertEqual(len(solved.fraction_history), 2)
        self.assertGreater(solved.equivalent_plastic_strain[0], 0.0)
        self.assertAlmostEqual(
            solved.equivalent_plastic_strain[1], 0.0, delta=1e-9)
        for exx, eyy, _ in solved.plastic_strain:
            self.assertAlmostEqual(eyy, -exx / 2.0, delta=1e-9)

    def test_to_text_emits_plastic_overrides_and_fractions(self):
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS,
            plastic=(200e6, 10e9), plastic_elements={1: (300e6, 5e9)},
            fractions=(0.5, 1.0, 0.0))
        lines = model.to_text().splitlines()
        self.assertIn("plastic 200000000.0 10000000000.0", lines)
        self.assertIn("plastic_element 2 300000000.0 5000000000.0", lines)
        self.assertIn("fractions 0.5 1.0 0.0", lines)
        self.assertEqual(model.plastic, (200e6, 10e9))
        self.assertEqual(model.plastic_elements, {1: (300e6, 5e9)})
        self.assertEqual(model.fractions, (0.5, 1.0, 0.0))
        # Group assignment and idempotent repeats.
        group = self.mesh.cell_group([0])
        model.assign_plastic(group, (250e6, 2e9))
        self.assertEqual(model.plastic_elements[0], (250e6, 2e9))
        model.plastic_element(0, (250e6, 2e9))
        before = model.to_text()
        with self.assertRaises(catory.ModelError):
            model.plastic_element(0, (260e6, 2e9))
        self.assertEqual(model.to_text(), before)
        # Linear model text stays free of plastic and fraction statements.
        linear = catory.PlaneModel(self.mesh, E, NU, THICKNESS)
        text = linear.to_text()
        self.assertNotIn("plastic", text)
        self.assertNotIn("fractions", text)

    def test_plastic_and_fraction_rejections_are_atomic(self):
        bad_laws = (
            {SY, H}, frozenset((SY, H)),
            (0.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (math.nan, 1.0),
            (1.0, math.inf), (1.0,), (1.0, 2.0, 3.0), "12", True,
        )
        for law in bad_laws:
            with self.subTest(law=law), self.assertRaises(catory.ModelError):
                catory.PlaneModel(self.mesh, E, NU, THICKNESS, plastic=law)
        with self.assertRaises(catory.ModelError) as caught:
            catory.PlaneModel(self.mesh, E, NU, THICKNESS,
                              plastic_elements={0: (200e6, 10e9)})
        self.assertIn("plastic_element requires a global plastic", str(caught.exception))
        model = catory.PlaneModel(self.mesh, E, NU, THICKNESS)
        with self.assertRaises(catory.ModelError):
            model.plastic_element(0, (200e6, 10e9))
        with self.assertRaises(catory.ModelError):
            model.assign_plastic(self.mesh.cell_group([0]), (200e6, 10e9))
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, plastic=(200e6, 10e9))
        before = model.to_text()
        for call in (
                lambda: model.plastic_element(99, (200e6, 10e9)),
                lambda: setattr(model, "plastic", (0.0, 1.0)),
                lambda: setattr(model, "plastic", (1.0, -1.0)),
                lambda: setattr(model, "plastic", (math.nan, 1.0)),
                lambda: model.assign_plastic("xmin", (200e6, 10e9)),
        ):
            with self.subTest(call=call), self.assertRaises(catory.ModelError):
                call()
            self.assertEqual(model.to_text(), before)
        for fractions in ({0.5, 1.0, 0.4, 0.0}, frozenset((0.0, 1.0)), [], (-1.0,), (math.nan,), (math.inf,),
                          "0.5 1.0", (True,), ("x",), (1.0, -0.1)):
            with self.subTest(fractions=fractions):
                with self.assertRaises(catory.ModelError):
                    model.fractions = fractions
                self.assertEqual(model.to_text(), before)

    def test_malformed_or_missing_diagnostics_are_refused(self):
        model = catory.PlaneModel(
            self.mesh, E, NU, THICKNESS, fractions=(0.5, 1.0))
        model.fix("xmin", ux=0.0)
        model.fix(0, uy=0.0)
        model.fix("xmax", ux=0.001)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            real = model.solve(workdir=folder)
            reply = (folder / "results.txt").read_text(encoding="utf-8")
            (folder / "reply").write_text(reply, encoding="utf-8")
            fake = folder / "fake-plane"
            fake.write_text(
                '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
                'cat "$(dirname "$0")/diag" >&2\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            diag = folder / "diag"

            r0, r1 = real.fraction_history
            good = (
                f"# fraction 0.5: newton iterations 0 accepted_residual_norm {r0.accepted_residual_norm!r} "
                f"sum_rx_N {r0.sum_rx_N!r} sum_fy_N {r0.sum_fy_N!r}\n"
                f"# fraction 1.0: newton iterations 0 accepted_residual_norm {real.residual!r} "
                f"sum_rx_N {r1.sum_rx_N!r} sum_fy_N {r1.sum_fy_N!r}\n"
                "timing tasks=1 parse_ns=1 assembly_ns=2 supports_ns=3 "
                "solve_ns=4 total_ns=5\n")
            diag.write_text(good, encoding="utf-8")
            result = model.solve(binary=fake)
            self.assertEqual([r.sum_rx_N for r in result.fraction_history],
                             [r0.sum_rx_N, r1.sum_rx_N])

            node = next(line for line in reply.splitlines() if line.startswith("node 1 "))
            for token in ("1_2", "1e-999"):
                fields = node.split()
                fields[4] = token
                (folder / "reply").write_text(reply.replace(node, " ".join(fields)))
                with self.subTest(token=token), self.assertRaises(catory.OutputError):
                    model.solve(binary=fake)
            (folder / "reply").write_text(reply)
            tiny_diag = (
                "# fraction 0.5: newton iterations 0 accepted_residual_norm 1e-12 "
                "sum_rx_N 0e-999 sum_fy_N 0.0\n"
                "# fraction 1.0: newton iterations 0 accepted_residual_norm 1e-12 "
                "sum_rx_N 5e-324 sum_fy_N 0.0\n")
            history = catory.results.parse_fraction_history(
                tiny_diag, (0.5, 1.0), plastic=False)
            self.assertEqual([r.sum_rx_N for r in history], [0.0, 5e-324])
            diag.write_text(good)
            # The same summary-only reply must never stand in for Newton,
            # even if the claimed correction count is zero.
            model.plastic = (SY, H)
            with self.assertRaises(catory.OutputError):
                model.solve(binary=fake)
            model.plastic = None
            start = "# fraction 0.5: iteration 0 residual_norm 1.0\n"
            bad = {
                "repeated iteration": start + start + good,
                "skipped iteration": start.replace("iteration 0", "iteration 2") + good,
                "missing trace": good.replace("iterations 0", "iterations 1", 1),
                "inconsistent residual": start + good,
                "missing": "",
                "missing last": good.splitlines()[0] + "\n",
                "old format": (
                    "# fraction 0.5: newton iterations 0 accepted_residual_norm 1e-12\n"
                    "# fraction 1.0: newton iterations 0 accepted_residual_norm 1e-12\n"),
                "underflow": good.replace(f"sum_rx_N {r0.sum_rx_N!r}",
                                          "sum_rx_N 1e-999", 1),
                "numeric separator": good.replace(f"sum_rx_N {r0.sum_rx_N!r}",
                                                  "sum_rx_N 1_2", 1),
                "unexpected linear trace": start.replace(
                    "norm 1.0", f"norm {r0.accepted_residual_norm!r}") + good,
                "non-finite sum": good.replace(f"sum_rx_N {r0.sum_rx_N!r}",
                                               "sum_rx_N nan", 1),
                "wrong fraction": good.replace("fraction 0.5", "fraction 0.25", 1),
                "extra summary": good
                + "# fraction 1.0: newton iterations 0 accepted_residual_norm 1e-12 "
                  "sum_rx_N 30.0 sum_fy_N 0.0\n",
                "garbage": good + "solver chatter\n",
                "blank": good + "\n",
                "trailing iteration": good
                + "# fraction 1.0: iteration 1 residual_norm 1e-13\n",
                "non-finite residual": good.replace(
                    f"accepted_residual_norm {r0.accepted_residual_norm!r}",
                    "accepted_residual_norm inf", 1),
            }
            for name, text in bad.items():
                with self.subTest(name=name):
                    self.assertNotEqual(text, good, name)
                    diag.write_text(text, encoding="utf-8")
                    with self.assertRaises(catory.OutputError):
                        model.solve(binary=fake)
        # A linear model without fractions must have empty stderr.
        plain = catory.PlaneModel(self.mesh, E, NU, THICKNESS)
        plain.fix("xmin", ux=0.0)
        plain.fix(0, uy=0.0)
        plain.fix("xmax", ux=0.001)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            plain.solve(workdir=folder)
            (folder / "reply").write_text(
                (folder / "results.txt").read_text(encoding="utf-8"),
                encoding="utf-8")
            (folder / "diag").write_text(good.splitlines()[0] + "\n",
                                         encoding="utf-8")
            fake = folder / "fake-plane"
            fake.write_text(
                '#!/bin/sh\ncat "$(dirname "$0")/reply"\n'
                'cat "$(dirname "$0")/diag" >&2\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(catory.OutputError):
                plain.solve(binary=fake)


if __name__ == "__main__":
    unittest.main()
