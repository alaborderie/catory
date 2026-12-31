"""Hypothèse axisymétrique 2D de l'éditeur : modèle, export, VTU et calcul."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    EDITS_FORMAT_NAME, EDITS_FORMAT_VERSION, EditorModel, ElasticMaterial,
    ModelError, Node, Triangle, VtuError, apply_operations, import_gmsh,
    render_vtu, run, solve,
)
from ui.editor import provenance  # noqa: E402
from ui.editor.model import (  # noqa: E402
    HYPOTHESES, HYPOTHESIS_FORMAT_VERSION,
)
from ui.editor.tests.test_vtu import read_arrays  # noqa: E402

E, NU, T = 210e9, 0.3, 0.01
AXIS = "axisymmetric"
STRIP = Path(__file__).resolve().parents[1] / "examples" / "traction_strip.msh"
BINARY = REPO_ROOT / "plane" / "build" / "plane"
REAL_ENABLED = os.environ.get("CATORY_EDITOR_REAL_TESTS") == "1"


def axisymmetric_model(*, with_groups=True):
    nodes = [
        Node(1, 0.0, 0.0),
        Node(2, 1.0, 0.0),
        Node(3, 1.0, 1.0),
        Node(4, 0.0, 1.0),
    ]
    triangles = [Triangle(1, 1, 2, 3), Triangle(2, 1, 3, 4)]
    groups = None
    if with_groups:
        groups = {
            "nodes": {"n_left": [1, 4], "n_bottom": [1, 2],
                      "n_top": [3, 4]},
            "edges": {"bottom": [[1, 2]], "top": [[3, 4]],
                      "left": [[1, 4]], "right": [[2, 3]]},
            "cells": {"body": [1, 2]},
        }
    return EditorModel(nodes, triangles, ElasticMaterial(E, NU), T,
                       groups=groups, hypothesis=AXIS)


def axisym_mises(rr, zz, tt, rz):
    return math.sqrt(0.5 * ((rr - zz) ** 2 + (zz - tt) ** 2
                            + (tt - rr) ** 2) + 3.0 * rz ** 2)


def fake_result(model, *, iterations=3, residual=1e-12,
                stress=(1e6, 2e6, 3e6), stt=4e6):
    n = len(model.nodes)
    m = len(model.triangles)
    vm = axisym_mises(stress[0], stress[1], stt, stress[2])
    return SimpleNamespace(
        iterations=iterations, residual=residual, hypothesis=AXIS,
        displacement=[[1e-5 * i, -2e-5 * i] for i in range(n)],
        reaction=[[-1.0 * i, 0.5 * i] for i in range(n)],
        stress=[stress] * m, stress_tt=[stt] * m,
        von_mises=[vm] * m,
    )


class AxisymmetricModelTests(unittest.TestCase):
    def test_creation_serialization_and_round_trip(self):
        self.assertIn(AXIS, HYPOTHESES)
        model = axisymmetric_model()
        data = model.to_dict()
        self.assertEqual(data["version"], HYPOTHESIS_FORMAT_VERSION)
        self.assertEqual(data["hypothesis"], AXIS)
        self.assertEqual(data["pressures"], [])
        self.assertEqual(data["material_assignments"], [])
        self.assertEqual(set(data), {
            "format", "version", "units", "nodes", "triangles", "material",
            "thickness_m", "constraints", "forces", "groups", "pressures",
            "material_assignments", "hypothesis",
        })
        text = model.to_json()
        for _ in range(2):
            restored = EditorModel.loads(text)
            self.assertEqual(restored.to_dict(), data)
            self.assertEqual(restored.to_json(), text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            self.assertEqual(EditorModel.load(path).to_dict(), data)
        self.assertTrue(EditorModel.from_dict(data).hypothesis == AXIS)

    def test_import_and_edit_opt_in(self):
        model = import_gmsh(STRIP, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=T, hypothesis=AXIS)
        self.assertEqual(model.hypothesis, AXIS)
        self.assertEqual(model.to_plane_text().splitlines()[0],
                         f"material {E!r} {NU!r}")
        self.assertEqual(model.to_plane_text().splitlines()[1], AXIS)
        self.assertNotIn("thickness ", model.to_plane_text())

        base = import_gmsh(STRIP, unit="mm", E_Pa=E, nu=NU, thickness_m=T)
        edited = apply_operations(base, [
            {"op": "set_hypothesis", "hypothesis": AXIS}])
        self.assertEqual(edited.hypothesis, AXIS)
        self.assertEqual(edited.to_plane_text(), model.to_plane_text())
        # Le modèle source n'est pas modifié par l'édition atomique.
        self.assertEqual(base.hypothesis, "plane_stress")

    def test_to_plane_text_exact_without_thickness(self):
        model = axisymmetric_model()
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "y", 0.0)
        model.force(4, "y", 10.0)
        expected = (
            f"material {E!r} {NU!r}\n"
            "axisymmetric\n"
            "node 1 0.0 0.0\n"
            "node 2 1.0 0.0\n"
            "node 3 1.0 1.0\n"
            "node 4 0.0 1.0\n"
            "element 1 1 2 3\n"
            "element 2 1 3 4\n"
            "fix 1 x 0.0\n"
            "fix 1 y 0.0\n"
            "fix 2 y 0.0\n"
            "force 4 y 10.0\n"
        )
        self.assertEqual(model.to_plane_text(), expected)
        self.assertNotIn("thickness", model.to_plane_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.txt"
            model.write_plane(path)
            self.assertEqual(path.read_text(encoding="ascii"), expected)

    def test_material_assignment_allowed_and_serialized(self):
        model = axisymmetric_model()
        model.assign_material("body", 70e9, 0.2)
        data = model.to_dict()
        self.assertEqual(data["hypothesis"], AXIS)
        self.assertEqual(data["material_assignments"], [
            {"group": "body", "E_Pa": 70e9, "nu": 0.2}])
        lines = model.to_plane_text().splitlines()
        self.assertIn("axisymmetric", lines)
        self.assertIn("material_element 1 70000000000.0 0.2", lines)
        self.assertIn("material_element 2 70000000000.0 0.2", lines)
        restored = EditorModel.loads(model.to_json())
        self.assertEqual(restored.to_dict(), data)

    def test_refuses_negative_radius_everywhere(self):
        nodes = [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0),
                 Node(3, 0.0, 1.0), Node(4, -1.0, 1.0)]
        triangles = [Triangle(1, 1, 2, 3), Triangle(2, 1, 3, 4)]
        with self.assertRaisesRegex(ModelError, "rayon"):
            EditorModel(nodes, triangles, ElasticMaterial(E, NU), T,
                        hypothesis=AXIS)
        model = axisymmetric_model()
        before = model.to_dict()
        with self.assertRaisesRegex(ModelError, "rayon"):
            model.add_node(-1e-3, 2.0)
        self.assertEqual(model.to_dict(), before)
        # Le basculement vers axisymmetric est atomique.
        plane = EditorModel(
            [Node(1, -1.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)], ElasticMaterial(E, NU), T)
        with self.assertRaisesRegex(ModelError, "rayon"):
            plane.set_hypothesis(AXIS)
        self.assertEqual(plane.hypothesis, "plane_stress")
        data = model.to_dict()
        for index, node in enumerate(data["nodes"]):
            if node["id"] == 4:
                data["nodes"][index] = dict(node, x_m=-1.0)
        with self.assertRaisesRegex(ModelError, "rayon"):
            EditorModel.from_dict(data)

    def test_refuses_nonzero_radial_fix_on_axis(self):
        model = axisymmetric_model()
        before = model.to_json()
        with self.assertRaisesRegex(ModelError, "nœud d'axe"):
            model.fix(1, "x", 1e-6)
        self.assertEqual(model.to_json(), before)
        with self.assertRaisesRegex(ModelError, "nœud d'axe"):
            model.fix(4, "x", -1e-6)
        self.assertEqual(model.to_json(), before)
        with self.assertRaisesRegex(ModelError, "nœud d'axe"):
            model.fix_group("n_left", "x", 1e-6)
        self.assertEqual(model.to_json(), before)
        # zéro sur l'axe et x non nul hors axe restent licites.
        model.fix(1, "x", 0.0)
        model.fix(2, "x", 1e-6)
        self.assertEqual(
            [(c.node, c.axis, c.value_m) for c in model.constraints],
            [(1, "x", 0.0), (2, "x", 1e-6)])
        # Même refus par construction directe et relecture JSON.
        with self.assertRaisesRegex(ModelError, "nœud d'axe"):
            EditorModel(model.nodes, model.triangles, model.material, T,
                        constraints=[(type(model.constraints[0]))(1, "x", 1e-6)],
                        hypothesis=AXIS)
        data = model.to_dict()
        data["constraints"] = [
            {"node": 1, "axis": "x", "value_m": 1e-6}]
        with self.assertRaisesRegex(ModelError, "nœud d'axe"):
            EditorModel.from_dict(data)

    def test_refuses_unsupported_axisymmetric_loads(self):
        model = axisymmetric_model()
        before = model.to_json()
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.add_pressure("p", "bottom", 1.0)
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.pressure_group("bottom", 1.0)
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.add_body_force("g", 0.0, -10.0)
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.add_gravity("grav", 1000.0)
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.set_thermal_load(1e-5, 300.0, 350.0)
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            model.force_group("bottom", "x", 10.0, mode="edge_traction")
        self.assertEqual(model.to_json(), before)
        # Les charges nodales ordinaires restent supportées.
        model.force_group("n_bottom", "y", 5.0, mode="per_node")
        self.assertTrue(model.forces)

        # Un modèle plan chargé ne peut pas basculer vers axisymmetric.
        loaded = axisymmetric_model()
        loaded.set_hypothesis("plane_stress")
        loaded.add_pressure("p", "bottom", 1.0)
        snapshot = loaded.to_json()
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            loaded.set_hypothesis(AXIS)
        self.assertEqual(loaded.to_json(), snapshot)

        # Les attributs persistants forgés hors API sont revalidés.
        data = axisymmetric_model().to_dict()
        data["pressures"] = [
            {"name": "p", "group": "bottom", "pressure_Pa": 1.0}]
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            EditorModel.from_dict(data)
        data = axisymmetric_model().to_dict()
        data["body_forces"] = [
            {"name": "g", "group": None, "fx_N_m3": 0.0, "fy_N_m3": -10.0}]
        data["version"] = 5
        with self.assertRaisesRegex(ModelError, "axisymétrie"):
            EditorModel.from_dict(data)

    def test_refuses_singular_poisson_and_bad_numbers(self):
        nodes = [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)]
        triangles = [Triangle(1, 1, 2, 3)]
        with self.assertRaisesRegex(ModelError, "nu"):
            EditorModel(nodes, triangles, ElasticMaterial(E, 0.5 - 1e-7), T,
                        hypothesis=AXIS)
        model = axisymmetric_model()
        for value in (10 ** 5000, True, math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ModelError) as caught:
                    model.set_hypothesis(value)
                self.assertLess(len(str(caught.exception)), 200)
                with self.assertRaises(ModelError) as caught:
                    model.fix(2, "x", value)
                self.assertLess(len(str(caught.exception)), 200)
                with self.assertRaises(ModelError) as caught:
                    model.force(2, "x", value)
                self.assertLess(len(str(caught.exception)), 200)
        self.assertEqual(model.hypothesis, AXIS)

    def test_validate_ready_for_solve_axisymmetric_support(self):
        model = axisymmetric_model()
        model.force(4, "y", 10.0)
        with self.assertRaisesRegex(ModelError, "translation axiale z"):
            model.validate_ready_for_solve()
        # Seul le blocage axial z est requis par composante (pas x ni rotation).
        model.fix(1, "y", 0.0)
        model.validate_ready_for_solve()
        self.assertTrue(model.to_plane_text())


class AxisymmetricVtuTests(unittest.TestCase):
    def test_vtu_model_only_has_no_thickness(self):
        model = axisymmetric_model()
        parsed = read_arrays(render_vtu(model))
        cells = parsed["arrays"]["cell"]
        self.assertEqual(cells["cell_id"]["raw"], [1, 2])
        self.assertEqual(cells["young_Pa"]["raw"], [E, E])
        self.assertEqual(cells["poisson"]["raw"], [NU, NU])
        self.assertNotIn("thickness_m", cells)
        self.assertEqual(parsed["arrays"]["point"], {})
        self.assertEqual(parsed["points"],
                         [0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                          1.0, 1.0, 0.0, 0.0, 1.0, 0.0])

    def test_vtu_axisymmetric_result_fields(self):
        model = axisymmetric_model()
        result = fake_result(model)
        parsed = read_arrays(render_vtu(model, result=result))
        points = parsed["arrays"]["point"]
        cells = parsed["arrays"]["cell"]
        self.assertEqual(cells["srr_Pa"]["raw"], [1e6, 1e6])
        self.assertEqual(cells["szz_Pa"]["raw"], [2e6, 2e6])
        self.assertEqual(cells["stt_Pa"]["raw"], [4e6, 4e6])
        self.assertEqual(cells["srz_Pa"]["raw"], [3e6, 3e6])
        vm = axisym_mises(1e6, 2e6, 4e6, 3e6)
        self.assertEqual(cells["von_mises_Pa"]["raw"], [vm, vm])
        self.assertEqual(points["displacement_m"]["rows"][0], [0.0, 0.0, 0.0])
        self.assertEqual(points["reaction_N"]["rows"][0], [0.0, 0.0, 0.0])
        # Alias stress_theta et dictionnaire sont aussi acceptés.
        alias = SimpleNamespace(
            **{**vars(result), "stress_theta": result.stress_tt})
        del alias.__dict__["stress_tt"]
        self.assertIn('Name="stt_Pa"', render_vtu(model, result=alias))
        as_dict = dict(vars(result))
        self.assertIn('Name="stt_Pa"', render_vtu(model, result=as_dict))

    def test_vtu_axisymmetric_refusals(self):
        model = axisymmetric_model()
        result = fake_result(model)
        cases = [
            ("hypothèse incompatible", {"hypothesis": "plane_strain"},
             "hypothèse du résultat incompatible"),
            ("stt absente", {"stress_tt": None},
             "contrainte circonférentielle stress_tt absente"),
            ("stt courte", {"stress_tt": [4e6]},
             "stress_tt de taille 1, 2 attendu(s)"),
            ("stt nan", {"stress_tt": [math.nan, 4e6]},
             "stress_tt[0] doit être un nombre fini"),
            ("von Mises incohérent", {"von_mises": [0.0, 0.0]},
             "von Mises[0] incohérent avec les contraintes"),
            ("szz hors plan", {"stress_zz": [1.0, 1.0]},
             "contrainte szz hors plan interdite en axisymétrique"),
        ]
        for label, changes, pattern in cases:
            with self.subTest(label=label):
                values = dict(vars(result))
                values.update(changes)
                if changes.get("stress_tt", 0) is None:
                    values.pop("stress_tt", None)
                    values["stress_tt"] = None
                with self.assertRaisesRegex(VtuError, re.escape(pattern)):
                    render_vtu(model, result=SimpleNamespace(**values))


class AxisymmetricSolveContractTests(unittest.TestCase):
    def test_build_plane_model_axisymmetric(self):
        model = axisymmetric_model()
        model.fix(1, "y", 0.0)
        plane = solve.build_plane_model(model, *solve.scaled_loads(model, 1.0))
        self.assertTrue(plane.axisymmetric)
        self.assertEqual(plane.hypothesis, AXIS)
        self.assertIsNone(plane.thickness)

    def test_format_result_v3_and_validation(self):
        model = axisymmetric_model()
        result = fake_result(model)
        text = solve.format_result(model, result)
        lines = text.splitlines()
        self.assertEqual(lines[:3], [
            solve.RESULT_HEADER_V3, "HYPOTHESIS axisymmetric", "NODES 4"])
        self.assertNotIn("ENERGY", text)
        self.assertIn("STRESSES 2", lines)
        rows = lines[lines.index("STRESSES 2") + 1:-1]
        self.assertEqual(len(rows), 2)
        vm = axisym_mises(1e6, 2e6, 4e6, 3e6)
        for row in rows:
            values = list(map(float, row.split()))
            self.assertEqual(values[:4], [1e6, 2e6, 4e6, 3e6])
            self.assertAlmostEqual(values[4], vm, delta=1e-6)
        self.assertEqual(lines[-1], "END")
        data = solve.validate_result(model, result)
        self.assertEqual(data["stress_tt"], [4e6, 4e6])
        # Relecture canonique via provenance V3.
        model.fix(1, "y", 0.0)
        source = model
        text_v3 = solve.format_result(source, result)
        bundle = json.loads(provenance.build_bundle_bytes(
            source, "1", 1.0, "single", text_v3))
        self.assertEqual(bundle["version"], 3)
        self.assertEqual(bundle["result_format"], solve.RESULT_HEADER_V3)
        parsed = provenance.parse_result(text_v3, source)
        self.assertEqual(parsed.stress_tt, [4e6, 4e6])
        self.assertEqual(parsed.hypothesis, AXIS)

    def test_rejects_inconsistent_axisymmetric_results(self):
        model = axisymmetric_model()
        good = fake_result(model)
        for changes, pattern in (
                ({"hypothesis": "plane_stress"}, "hypothèse du résultat"),
                ({"stress_tt": None}, "stress_tt absente"),
                ({"stress_tt": [4e6]}, "stress_tt de taille"),
                ({"stress_zz": [1.0, 1.0]},
                 "contrainte szz hors plan interdite en axisymétrique"),
                ({"von_mises": [0.0, 0.0]},
                 "incohérent avec les contraintes axisymétriques")):
            values = vars(good).copy()
            values.update(changes)
            if changes.get("stress_tt", 0) is None:
                values.pop("stress_tt", None)
                values["stress_tt"] = None
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(
                        solve.ResultError, re.escape(pattern)):
                    solve.format_result(model, SimpleNamespace(**values))

        # set_material must reject near-singular Poisson atomically before mutation.
        for bad_nu in (math.nextafter(0.5, 0.0), math.nextafter(-1.0, 0.0)):
            m = axisymmetric_model()
            old_nu = m.material.nu
            with self.assertRaises(ModelError):
                m.set_material(210e9, bad_nu)
            self.assertEqual(m.material.nu, old_nu)
            m.validate()


class AxisymmetricCliTests(unittest.TestCase):
    def test_cli_import_edit_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.json"
            out = root / "out.json"
            ops = root / "ops.json"
            plane = root / "out.txt"
            errors = io.StringIO()
            with redirect_stderr(errors):
                code = run.main([
                    "import", str(STRIP), "--unit", "mm", "--E", str(E),
                    "--nu", str(NU), "--thickness", str(T),
                    "--model", str(base)])
            self.assertEqual(code, 0, errors.getvalue())
            ops.write_text(json.dumps({
                "format": EDITS_FORMAT_NAME,
                "version": EDITS_FORMAT_VERSION,
                "operations": [{"op": "set_hypothesis",
                                "hypothesis": AXIS}]}), encoding="utf-8")
            errors = io.StringIO()
            with redirect_stderr(errors):
                code = run.main(["edit", str(base), "--ops", str(ops),
                                 "--out", str(out), "--plane", str(plane)])
            self.assertEqual(code, 0, errors.getvalue())
            self.assertEqual(EditorModel.load(out).hypothesis, AXIS)
            text = plane.read_text(encoding="ascii")
            self.assertIn("\naxisymmetric\n", text)
            self.assertNotIn("thickness ", text)
            exported = root / "export.txt"
            with redirect_stderr(io.StringIO()):
                code = run.main(["export", str(out), str(exported)])
            self.assertEqual(code, 0)
            self.assertEqual(exported.read_text(encoding="ascii"), text)


@unittest.skipUnless(
    REAL_ENABLED and BINARY.exists(),
    "tests réels Blood plane désactivés : définir CATORY_EDITOR_REAL_TESTS=1 "
    "et construire plane/build/plane")
class RealAxisymmetricEditorTests(unittest.TestCase):
    def test_real_solve_bundle_and_vtu(self):
        model = axisymmetric_model()
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "y", 0.0)
        model.force(4, "y", 10.0)
        model.validate_ready_for_solve()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.json"
            result = root / "result.txt"
            bundle = root / "bundle.json"
            vtu = root / "model.vtu"
            model.save(source)
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = run.main([
                    "solve", str(source), "1", str(result),
                    "--bundle", str(bundle), "--role", "single"])
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            lines = result.read_text(encoding="ascii").splitlines()
            self.assertEqual(lines[:2], [
                solve.RESULT_HEADER_V3, "HYPOTHESIS axisymmetric"])
            self.assertEqual(lines[-1], "END")
            verified = provenance.verify_bundle(
                bundle, model_path=source, factor_text="1",
                expected_role="single", result_path=result)
            self.assertEqual(verified["result_format"], solve.RESULT_HEADER_V3)
            # Le VTU accepte le résultat axisymétrique réel reparseé.
            parsed = provenance.parse_result(
                verified["result_text"], verified["model"])
            self.assertIn('Name="stt_Pa"', render_vtu(model, result=parsed))
            self.assertTrue(vtu.name)


if __name__ == "__main__":
    unittest.main()
