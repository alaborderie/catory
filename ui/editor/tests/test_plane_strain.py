"""Déformations planes : modèle, résultat V2, bilan mécanique et comparaison."""

import csv
from contextlib import redirect_stderr
import io
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ui.editor import (
    EDITS_FORMAT_NAME, EDITS_FORMAT_VERSION, EditorModel, ElasticMaterial,
    ModelError, Node, Triangle, import_gmsh,
)
from ui.editor import provenance, run, solve
from ui.editor.model import DEFAULT_HYPOTHESIS, HYPOTHESES


STRIP = Path(__file__).resolve().parents[1] / "examples" / "traction_strip.msh"
E, NU, T = 210e9, 0.3, 0.01
STRAIN, STRESS = "plane_strain", "plane_stress"
HEADER = "CATORY-EDITOR-RESULT 2"


def strip(hypothesis=STRESS):
    return import_gmsh(STRIP, unit="mm", E_Pa=E, nu=NU, thickness_m=T,
                       hypothesis=hypothesis)


def mises(xx, yy, zz, xy):
    return math.sqrt(((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) / 2
                     + 3 * xy**2)


def affine(factor=1., hypothesis=STRAIN, renumber=False):
    points = [(0., 0.), (1., 0.), (1., 0.2), (0., 0.2)]
    cells = [(0, 1, 2), (0, 2, 3)]
    order = [2, 3, 0, 1] if renumber else list(range(4))
    if renumber:
        cells.reverse()
    ids = {old: new for new, old in enumerate(order, 1)}
    model = EditorModel(
        [Node(ids[i], *points[i]) for i in order],
        [Triangle(k, *(ids[i] for i in cell)) for k, cell in enumerate(cells, 1)],
        ElasticMaterial(E, NU), T, hypothesis=hypothesis)
    a, b, c, d = 1e-4, 2e-4, -1e-4, -0.5e-4
    displacement = []
    for node in model.nodes:
        x, y = node.x_m, node.y_m
        ux, uy = a*x + b*y, c*x + d*y
        model.fix(node.id, "x", ux)
        model.fix(node.id, "y", uy)
        displacement.append((factor*ux, factor*uy))

    mu = E / (2 * (1 + NU))
    lam = 2 * mu * NU / (1 - 2*NU if hypothesis == STRAIN else 1 - NU)
    trace_term = lam * (a + d) * factor
    xx = trace_term + 2 * mu * a * factor
    yy = trace_term + 2 * mu * d * factor
    zz = trace_term if hypothesis == STRAIN else 0.
    xy = mu * (b + c) * factor
    energy = 0.5 * T * 0.2 * factor * (xx*a + yy*d + xy*(b + c))

    # A * grad(N_i) = (y_j - y_k, x_k - x_j) / 2 pour chaque T3 direct.
    reaction = [[0., 0.] for _ in points]
    for cell in cells:
        for local, i in enumerate(cell):
            xj, yj = points[cell[(local + 1) % 3]]
            xk, yk = points[cell[(local + 2) % 3]]
            dx, dy = (yj - yk) / 2, (xk - xj) / 2
            reaction[ids[i] - 1][0] += T * (xx*dx + xy*dy)
            reaction[ids[i] - 1][1] += T * (xy*dx + yy*dy)
    return model, SimpleNamespace(
        iterations=0, residual=0., hypothesis=hypothesis,
        displacement=displacement, reaction=reaction, stress=[(xx, yy, xy)] * 2,
        stress_zz=[zz] * 2, von_mises=[mises(xx, yy, zz, xy)] * 2,
        elastic_energy=energy)


class CliCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def cli(self, *args, success=True):
        errors = io.StringIO()
        with redirect_stderr(errors):
            code = run.main(list(map(str, args)))
        message = errors.getvalue()
        if success:
            self.assertEqual(code, 0, message)
        else:
            self.assertNotEqual(code, 0)
            self.assertTrue(message)
            self.assertNotIn("échec inattendu", message)
        return message

    def verify_ab(self, a, b, *options, success=True):
        return self.cli("verify-ab", "--model-a", a[0], "--factor-a", "1",
                        "--bundle-a", a[1], "--model-b", b[0], "--factor-b", "0.5",
                        "--bundle-b", b[1], *options, success=success)

    def check_csv(self, path, exact=False, cell_count=2):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        cells = [row for row in rows if row["entity"] == "cell"]
        self.assertEqual(len(cells), 5 * cell_count)
        for cell in range(1, cell_count + 1):
            group = [r for r in cells if int(r["id_a" if exact else "id"]) == cell]
            self.assertEqual([r["field"] for r in group],
                             ["sxx", "syy", "szz", "sxy", "von_mises"])
            if exact:
                self.assertEqual({int(r["id_b"]) for r in group}, {3 - cell})
        for row in rows:
            a = float(row["a"])
            tolerance = max(1e-12, abs(a) * 1e-10)
            self.assertAlmostEqual(float(row["b"]), 0.5*a, delta=tolerance)
            self.assertAlmostEqual(float(row["delta_b_minus_a"]), -0.5*a,
                                   delta=tolerance)
        return cells


class PlaneStrainModelAndCliTests(CliCase):
    def legacy(self, version):
        model = strip()
        if version == 2:
            model.add_pressure("charge", "right", 1e6)
        if version == 3:
            model.add_cell_group("premier", [1])
            model.assign_material("premier", 70e9, 0.2)
        self.assertEqual(model.to_dict()["version"], version)
        return model

    def test_round_trip_and_downgrade(self):
        self.assertEqual(HYPOTHESES, (STRESS, STRAIN))
        self.assertEqual(DEFAULT_HYPOTHESIS, STRESS)
        keys = set(self.legacy(3).to_dict()) | {"hypothesis"}
        for version in (1, 2, 3):
            with self.subTest(version=version):
                original = self.legacy(version).to_json()
                self.assertNotIn("hypothesis", json.loads(original))
                model = EditorModel.loads(original)
                self.assertEqual(model.hypothesis, STRESS)
                model.set_hypothesis(STRAIN)
                data = json.loads(model.to_json())
                self.assertEqual(set(data), keys)
                self.assertEqual(data["version"], 4)
                self.assertEqual(data["hypothesis"], STRAIN)
                restored = EditorModel.loads(model.to_json())
                self.assertEqual(restored.to_dict(), data)
                restored.set_hypothesis(STRESS)
                self.assertEqual(restored.to_json(), original)

    def test_strict_schema(self):
        for version in (1, 2, 3):
            data = self.legacy(version).to_dict()
            with self.subTest(version=version), self.assertRaises(ModelError):
                EditorModel.from_dict(dict(data, hypothesis=STRESS))
        model = strip(STRAIN)
        data = model.to_dict()
        for value in ("axisymmetric", 123, True, None):
            with self.subTest(hypothesis=value):
                with self.assertRaises(ModelError):
                    model.set_hypothesis(value)
                self.assertEqual(model.to_dict(), data)
                with self.assertRaises(ModelError):
                    EditorModel.from_dict(dict(data, hypothesis=value))
        for invalid in (dict(data, version=0), dict(data, version=5),
                        dict(data, extra=0)):
            with self.subTest(keys=list(invalid), version=invalid["version"]):
                with self.assertRaises(ModelError):
                    EditorModel.from_dict(invalid)
        for key in data:
            invalid = data.copy()
            del invalid[key]
            with self.subTest(missing=key), self.assertRaises(ModelError):
                EditorModel.from_dict(invalid)

    def test_plane_directive(self):
        model = strip(STRAIN)
        lines = model.to_plane_text().splitlines()
        index = next(i for i, line in enumerate(lines) if line.startswith("material "))
        self.assertEqual(lines[index + 1], STRAIN)
        self.assertEqual(lines.count(STRAIN), 1)
        model.set_hypothesis(STRESS)
        self.assertNotIn(STRAIN, model.to_plane_text())

    def test_import_and_edit(self):
        base, out, ops, plane = (self.root / name for name in
                                 ("base.json", "out.json", "ops.json", "out.txt"))
        args = ("import", STRIP, "--unit", "mm", "--E", E, "--nu", NU,
                "--thickness", T, "--model", base)
        self.cli(*args, "--hypothesis", STRAIN)
        self.assertEqual(EditorModel.load(base).hypothesis, STRAIN)
        saved = base.read_bytes()
        self.cli(*args, "--hypothesis", "axisymmetric", success=False)
        self.assertEqual(base.read_bytes(), saved)
        self.cli(*args)
        self.assertEqual(EditorModel.load(base).hypothesis, STRESS)

        def edit(source, target, operation, success=True):
            ops.write_text(json.dumps({"format": EDITS_FORMAT_NAME,
                                       "version": EDITS_FORMAT_VERSION,
                                       "operations": [operation]}), encoding="utf-8")
            self.cli("edit", source, "--ops", ops, "--out", target,
                     "--plane", plane, success=success)

        edit(base, out, {"op": "set_hypothesis", "hypothesis": STRAIN})
        self.assertEqual(EditorModel.load(out).hypothesis, STRAIN)
        self.assertIn(STRAIN, plane.read_text())
        edit(out, base, {"op": "set_hypothesis", "hypothesis": STRESS})
        self.assertEqual(EditorModel.load(base).hypothesis, STRESS)
        self.assertNotIn(STRAIN, plane.read_text())
        before = base.read_bytes(), plane.read_bytes()
        for fields in ({}, {"hypothesis": "axisymmetric"},
                       {"hypothesis": STRAIN, "extra": True}):
            with self.subTest(fields=fields):
                ops = self.root / "ops.json"
                ops.write_text(json.dumps({
                    "format": "catory-editor-edits",
                    "version": 1,
                    "operations": [dict(fields, op="set_hypothesis")],
                }))
                stderr = self.cli("edit", out, "--ops", ops, "--out", base,
                                  "--plane", plane, success=False)
                self.assertIn("opération 1 (set_hypothesis)", stderr)
                self.assertEqual((base.read_bytes(), plane.read_bytes()), before)


class PlaneStrainResultAndMechanicsTests(CliCase):
    def bundle(self, model, result, role="A"):
        factor = "1" if role == "A" else "0.5"
        name = f"{model.hypothesis}-{role}"
        source = self.root / f"{name}.json"
        path = self.root / f"{name}.bundle.json"
        model.save(source)
        path.write_bytes(provenance.build_bundle_bytes(
            model, factor, float(factor), role, solve.format_result(model, result)))
        return source, path

    def test_plane_model(self):
        for hypothesis in (STRAIN, STRESS):
            model, _ = affine(hypothesis=hypothesis)
            plane = solve.build_plane_model(model, *solve.scaled_loads(model, 1.))
            self.assertIs(plane.plane_strain, hypothesis == STRAIN)

    def test_affine_v2_and_mechanics(self):
        model, result = affine()
        text = solve.format_result(model, result)
        lines = text.splitlines()
        self.assertEqual(lines[:3], [HEADER, "HYPOTHESIS plane_strain", "NODES 4"])
        self.assertEqual(lines[7], "CELLS 2")
        self.assertTrue(lines[10].startswith("SOLVE "))
        self.assertEqual(lines[11].split(), ["ENERGY", str(result.elastic_energy)])
        self.assertEqual(lines[12], "DISPLACEMENTS 4")
        self.assertEqual(lines[17], "REACTIONS 4")
        self.assertEqual(lines[22], "STRESSES 2")
        xx, yy, xy = result.stress[0]
        expected = [xx, yy, result.stress_zz[0], xy, result.von_mises[0]]
        self.assertTrue(all(expected))
        self.assertGreater(result.elastic_energy, 0.)
        self.assertEqual([list(map(float, row.split())) for row in lines[23:-1]],
                         [expected, expected])
        self.assertEqual(lines[-1], "END")
        source, path = self.bundle(model, result)
        data = json.loads(path.read_bytes())
        self.assertEqual(data["version"], 2)
        self.assertEqual(data["result_format"], HEADER)
        self.assertEqual(data["result_v2"], text)
        self.assertNotIn("result_v1", data)
        loaded = provenance.load_bundle(path)
        self.assertEqual(loaded["result_format"], HEADER)
        self.assertEqual(loaded["result_v2"], text)
        self.assertEqual(loaded["result_text"], text)
        self.assertNotIn("result_v1", loaded)
        verified = provenance.verify_bundle(
            path, model_path=source, factor_text="1", expected_role="A")
        self.assertEqual(verified["result_v2"], text)
        self.assertEqual(verified["model"].hypothesis, STRAIN)
        with patch.object(solve.catory.PlaneModel, "solve") as solver:
            self.cli("verify-bundle", "--model", source, "--factor", "1",
                     "--bundle", path, "--check-mechanics")
            solver.assert_not_called()
        # Enveloppe V2 aux champs croisés refusée à la relecture.
        crossed = dict(data)
        crossed["version"] = 1
        crossed_path = self.root / "crossed-v2.bundle.json"
        crossed_path.write_text(json.dumps(crossed), encoding="utf-8")
        with self.assertRaises(provenance.ProvenanceError):
            provenance.load_bundle(crossed_path)
        # Normalisation anti-débordement du von Mises 3D (carré brut > 1e308).
        huge = SimpleNamespace(
            **{**vars(result),
               "stress": [(1e200, 0., 0.), (1e200, 0., 0.)],
               "stress_zz": [3e199, 3e199],
               "von_mises": [1e200 * math.sqrt(0.79)] * 2})
        self.assertIn("STRESSES 2\n", solve.format_result(model, huge))
        model.set_hypothesis(STRESS)
        model.save(source)
        error = self.cli("verify-bundle", "--model", source, "--factor", "1",
                         "--bundle", path, success=False)
        self.assertIn("hypothèse", error)

    def test_mechanics_rejects_resealed_results(self):
        for field in ("stress_zz", "elastic_energy"):
            with self.subTest(field=field):
                model, result = affine()
                if field == "stress_zz":
                    result.stress_zz[0] *= 2
                    xx, yy, xy = result.stress[0]
                    result.von_mises[0] = mises(xx, yy, result.stress_zz[0], xy)
                else:
                    result.elastic_energy *= 2
                source, path = self.bundle(model, result)
                provenance.verify_bundle(path, model_path=source, factor_text="1")
                with self.assertRaises(provenance.ProvenanceError):
                    provenance.verify_bundle(path, model_path=source, factor_text="1",
                                             check_mechanics=True)

    def test_invalid_result_and_crossed_formats(self):
        model, result = affine()
        xx, yy, xy = result.stress[0]
        for field, value in (("von_mises", [mises(xx, yy, 0., xy)] * 2),
                             ("elastic_energy", -1.), ("hypothesis", STRESS),
                             ("stress_zz", None)):
            with self.subTest(field=field), self.assertRaises(solve.ResultError):
                solve.format_result(model, SimpleNamespace(**{**vars(result), field: value}))
        other, legacy = affine(hypothesis=STRESS)
        for target, wrong in ((model, solve.format_result(other, legacy)),
                              (other, solve.format_result(model, result))):
            with self.subTest(target=target.hypothesis):
                with self.assertRaises(provenance.ProvenanceError):
                    provenance.build_bundle_bytes(target, "1", 1., "A", wrong)

    def test_comparison_and_exact_matching(self):
        a = self.bundle(*affine())
        for exact in (False, True):
            with self.subTest(exact=exact):
                b = self.bundle(*affine(0.5, renumber=exact), role="B")
                path = self.root / f"comparison-{exact}.csv"
                options = ["--match-exact"] if exact else []
                self.verify_ab(a, b, "--comparison", path, "--check-mechanics", *options)
                cells = self.check_csv(path, exact)
                self.assertTrue(all(float(row["a"]) != 0. for row in cells))

    def test_mixed_hypotheses_refused_with_or_without_csv(self):
        a = self.bundle(*affine(hypothesis=STRESS))
        b = self.bundle(*affine(0.5), role="B")
        # Refus même sans --comparison, y compris avec extractions intactes.
        ext_a = self.root / "ext-a.txt"
        ext_b = self.root / "ext-b.txt"
        ext_a.write_bytes(b"ancien-a")
        self.verify_ab(a, b, "--extract-a", ext_a, "--extract-b", ext_b,
                       success=False)
        self.assertEqual(ext_a.read_bytes(), b"ancien-a")
        self.assertFalse(ext_b.exists())
        path = self.root / "mixed.csv"
        self.verify_ab(a, b, "--comparison", path, success=False)
        self.assertFalse(path.exists())
        self.verify_ab(a, b, "--comparison", path, "--match-exact", success=False)
        self.assertFalse(path.exists())
        path.write_bytes(b"ancien")
        with self.assertRaises(provenance.ProvenanceError):
            provenance.verify_ab(a[0], "1", a[1], b[0], "0.5", b[1],
                                 comparison_path=path)
        self.assertEqual(path.read_bytes(), b"ancien")


@unittest.skipUnless(os.environ.get("CATORY_EDITOR_REAL_TESTS") == "1",
                     "tests réels Blood plane désactivés par défaut")
class RealPlaneStrainTests(CliCase):
    def solve_strip(self, hypothesis, role, factor):
        model = strip(hypothesis)
        model.fix_group("left", "x", 0.)
        model.fix_group("bottom_left", "y", 0.)
        model.force_group("right", "x", 42000., mode="total_uniform")
        name = f"{hypothesis}-{role}"
        source = self.root / f"{name}.json"
        bundle = self.root / f"{name}.bundle.json"
        result = self.root / f"{name}.txt"
        model.save(source)
        self.cli("solve", source, factor, result, "--role", role, "--bundle", bundle)
        if hypothesis == STRAIN:
            lines = result.read_text(encoding="ascii").splitlines()
            self.assertEqual(lines[:2], [HEADER, "HYPOTHESIS plane_strain"])
            scale = float(factor)

            def rows(tag, count):
                start = lines.index(f"{tag} {count}") + 1
                return [tuple(map(float, row.split())) for row in lines[start:start+count]]

            energy = next(row for row in lines if row.startswith("ENERGY "))
            self.assertAlmostEqual(float(energy.split()[1]), 1.911*scale**2, delta=1e-6)
            displacement = rows("DISPLACEMENTS", len(model.nodes))
            for node, (ux, uy) in zip(model.nodes, displacement):
                self.assertAlmostEqual(ux, 9.1e-5*node.x_m*scale, delta=1e-11)
                self.assertAlmostEqual(uy, -7.8e-6*node.y_m/0.2*scale, delta=1e-11)
            reaction = rows("REACTIONS", len(model.nodes))
            self.assertAlmostEqual(sum(rx for rx, _ in reaction), -42000.*scale,
                                   delta=1e-3)
            expected = (21e6, 0., 6.3e6, 0., 21e6*math.sqrt(0.79))
            for row in rows("STRESSES", len(model.triangles)):
                self.assertEqual(len(row), 5)
                for actual, value in zip(row, expected):
                    self.assertAlmostEqual(actual, value*scale, delta=1.)
        return source, bundle

    def test_real_strip_and_comparison(self):
        a = self.solve_strip(STRAIN, "A", "1")
        b = self.solve_strip(STRAIN, "B", "0.5")
        path = self.root / "strain.csv"
        self.verify_ab(a, b, "--check-mechanics", "--comparison", path)
        cells = self.check_csv(path, cell_count=len(EditorModel.load(a[0]).triangles))
        for row in cells:
            if row["field"] == "szz":
                self.assertAlmostEqual(float(row["a"]), 6.3e6, delta=1.)
        stress = self.solve_strip(STRESS, "A", "1")
        mixed = self.root / "mixed.csv"
        self.verify_ab(stress, b, "--comparison", mixed, success=False)
        self.assertFalse(mixed.exists())
