"""Éditeur Q4 : import, format v7, refus et calcul réel par `catory.q4`.

Les calculs passent par `run.py solve` depuis un fichier MSH. Seuls le verrou
partagé (remplacé par un verrou temporaire) et le préflight mémoire sont
substitués : le solveur Python et l'écriture du résultat sont réels.
Références indépendantes du code testé : champs à déformation constante et
flexion pure exacte de l'élasticité plane.
"""

import contextlib
import fcntl
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    EditError, EditorModel, GmshError, ModelError, QualityError,
    apply_operations, check_interface_conformity, check_mesh_quality,
    import_gmsh, parse_gmsh_text, provenance, render_conformity_svg,
    render_vtu, run_buckling_analysis, run_harmonic_analysis,
    run_modal_analysis, run_stress_analysis, run_transient_analysis,
)
from ui.editor import q4_solve, run as editor_run, solve  # noqa: E402

E_PA = 210e9
NU = 0.3
THICKNESS_M = 0.01

# Carreau 2 x 1 à quatre quadrangles quelconques : le nœud 5 est intérieur et
# les nœuds de bord ne sont pas au milieu des côtés.
PATCH_POINTS = (
    (0.0, 0.0), (0.8, 0.0), (2.0, 0.0),
    (0.0, 0.62), (1.13, 0.41), (2.0, 0.55),
    (0.0, 1.0), (1.3, 1.0), (2.0, 1.0),
)
PATCH_QUADS = ((1, 2, 5, 4), (2, 3, 6, 5), (4, 5, 8, 7), (5, 6, 9, 8))
PATCH_BOUNDARY = (1, 2, 3, 4, 6, 7, 8, 9)
PATCH_EDGES = {
    "bottom": ((1, 2), (2, 3)), "right": ((3, 6), (6, 9)),
    "top": ((9, 8), (8, 7)), "left": ((7, 4), (4, 1)),
}


def quad_msh(points, quads, edges=None):
    """Texte MSH 2.2 : arêtes en groupes physiques 1D, cellules en `body`."""
    edges = edges or {}
    names = [f'1 {tag} "{name}"' for tag, name in enumerate(edges, 1)]
    names.append(f'2 {len(edges) + 1} "body"')
    elements = []
    for tag, members in enumerate(edges.values(), 1):
        for a, b in members:
            elements.append(f"{len(elements) + 1} 1 2 {tag} 1 {a} {b}")
    for corners in quads:
        elements.append(
            f"{len(elements) + 1} 3 2 {len(edges) + 1} 1 "
            + " ".join(map(str, corners)))
    nodes = [f"{i} {x!r} {y!r} 0" for i, (x, y) in enumerate(points, 1)]
    return "\n".join([
        "$MeshFormat", "2.2 0 8", "$EndMeshFormat",
        "$PhysicalNames", str(len(names)), *names, "$EndPhysicalNames",
        "$Nodes", str(len(nodes)), *nodes, "$EndNodes",
        "$Elements", str(len(elements)), *elements, "$EndElements", ""])


def patch_model(hypothesis="plane_stress"):
    mesh = parse_gmsh_text(
        quad_msh(PATCH_POINTS, PATCH_QUADS, PATCH_EDGES), unit="m")
    model = mesh.to_model(E_PA, NU, THICKNESS_M)
    model.set_hypothesis(hypothesis)
    return model


def elastic_stress(exx, eyy, gxy, hypothesis):
    """Loi de Hooke écrite avec les modules de Lamé."""
    mu = E_PA / (2.0 * (1.0 + NU))
    lam = E_PA * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
    if hypothesis == "plane_stress":
        lam = 2.0 * lam * mu / (lam + 2.0 * mu)
    trace = lam * (exx + eyy)
    return trace + 2.0 * mu * exx, trace + 2.0 * mu * eyy, mu * gxy


@contextlib.contextmanager
def private_lock(folder):
    lock = Path(folder) / "heavy.lock"
    with mock.patch.object(solve, "LOCK_PATH", lock), \
            mock.patch.object(solve, "preflight_memory"):
        yield lock


def cli(*args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = editor_run.main([str(arg) for arg in args])
    return code, stdout.getvalue(), stderr.getvalue()


def solve_model(case, model, factor="1"):
    """`save` puis `run.py solve` ; renvoie le résultat relu strictement."""
    folder = case.folder
    model.save(folder / "model.json")
    with private_lock(folder):
        code, out, err = cli(
            "solve", folder / "model.json", factor, folder / "result.txt")
    case.assertEqual((code, out, err), (0, "", ""))
    text = (folder / "result.txt").read_text(encoding="ascii")
    case.assertTrue(text.startswith(
        "CATORY-EDITOR-RESULT 4\nENGINE catory.q4\nHYPOTHESIS "))
    return provenance.parse_result(text, EditorModel.load(folder / "model.json"))


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)


class PatchTests(Folder):
    """Déformation constante sur quadrangles quelconques : exacte à l'arrondi."""

    EXX, EYY, DU_DY, DV_DX = 3e-4, -1.2e-4, 5e-5, 1.5e-4

    def field(self, x, y):
        return (1e-5 + self.EXX * x + self.DU_DY * y,
                -2e-5 + self.DV_DX * x + self.EYY * y)

    def assert_fields(self, result, expected_u, expected_stress, scale_u):
        for point, (ux, uy) in zip(PATCH_POINTS, result.displacement):
            want = expected_u(*point)
            self.assertAlmostEqual(ux, want[0], delta=1e-12 * scale_u)
            self.assertAlmostEqual(uy, want[1], delta=1e-12 * scale_u)
        scale = max(map(abs, expected_stress))
        for row in result.stress:
            for got, want in zip(row, expected_stress):
                self.assertAlmostEqual(got, want, delta=1e-10 * scale)

    def test_prescribed_boundary_displacements(self):
        for hypothesis in ("plane_stress", "plane_strain"):
            with self.subTest(hypothesis=hypothesis):
                model = patch_model(hypothesis)
                for node in PATCH_BOUNDARY:
                    ux, uy = self.field(*PATCH_POINTS[node - 1])
                    model.fix(node, "x", ux)
                    model.fix(node, "y", uy)
                result = solve_model(self, model)
                stress = elastic_stress(
                    self.EXX, self.EYY, self.DU_DY + self.DV_DX, hypothesis)
                self.assert_fields(result, self.field, stress, 1e-3)
                if hypothesis == "plane_strain":
                    for szz in result.stress_zz:
                        self.assertAlmostEqual(
                            szz, NU * (stress[0] + stress[1]), delta=1.0)

    def test_uniform_edge_traction(self):
        sigma = 5e6
        model = patch_model()
        model.fix_group("left", "x")
        model.fix(1, "y")
        model.force_group(
            "right", "x", sigma * 1.0 * THICKNESS_M, mode="edge_traction")
        result = solve_model(self, model)
        self.assert_fields(
            result,
            lambda x, y: (sigma * x / E_PA, -NU * sigma * y / E_PA),
            (sigma, 0.0, 0.0), 1e-4)

    def test_pressure_on_the_whole_boundary(self):
        pressure = 2e6
        model = patch_model()
        for name in PATCH_EDGES:
            model.add_pressure(f"p-{name}", name, pressure)
        model.fix(1, "x")
        model.fix(1, "y")
        model.fix(3, "y")
        result = solve_model(self, model)
        strain = -(1.0 - NU) * pressure / E_PA
        self.assert_fields(
            result, lambda x, y: (strain * x, strain * y),
            (-pressure, -pressure, 0.0), 1e-4)


def pure_bending(nx, ny, *, length=1.0, height=0.2, sigma=1e8):
    """Poutre encastrée en x, moment d'extrémité σ(y) = σ0 (2y/H - 1).

    MSH en millimètres. Renvoie le modèle et la flèche exacte -κL²/2.
    """
    points = [(1000.0 * length * i / nx, 1000.0 * height * j / ny)
              for j in range(ny + 1) for i in range(nx + 1)]

    def node(i, j):
        return j * (nx + 1) + i + 1

    quads = [(node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
             for j in range(ny) for i in range(nx)]
    edges = {"clamp": [(node(0, j), node(0, j + 1)) for j in range(ny)]}
    mesh = parse_gmsh_text(quad_msh(points, quads, edges), unit="mm")
    model = mesh.to_model(E_PA, NU, THICKNESS_M)
    model.fix_group("clamp", "x")
    model.fix(node(0, ny // 2), "y")
    # Charges consistantes d'une traction linéaire sur chaque arête droite.
    step = height / ny
    for j in range(ny):
        low = sigma * (2.0 * j / ny - 1.0)
        high = sigma * (2.0 * (j + 1) / ny - 1.0)
        for end, value in ((j, 2.0 * low + high), (j + 1, low + 2.0 * high)):
            share = value * step * THICKNESS_M / 6.0
            if share != 0.0:
                model.force(node(nx, end), "x", share)
    curvature = 2.0 * sigma / (E_PA * height)
    return model, node(nx, ny // 2), -curvature * length ** 2 / 2.0


class BendingTests(Folder):
    def test_pure_bending_converges_to_the_exact_deflection(self):
        errors = []
        for nx, ny in ((10, 2), (20, 4)):
            model, tip, exact = pure_bending(nx, ny)
            result = solve_model(self, model)
            ratio = result.displacement[tip - 1][1] / exact
            errors.append(abs(ratio - 1.0))
            # Verrouillage en cisaillement connu du Q4 en flexion pure, pour
            # des éléments a x b dont ny couvrent la hauteur. Exact pour deux
            # couches ; au-delà il ignore leur couplage (écart de 1,5e-5).
            aspect = (1.0 / nx) / (0.2 / ny)
            local = 1.0 / (1.0 - NU ** 2) + aspect ** 2 / (2.0 * (1.0 + NU))
            self.assertAlmostEqual(
                ratio, 1.0 / (1.0 + (local - 1.0) / ny ** 2),
                delta=1e-9 if ny == 2 else 5e-5)
        # Q4 à intégration complète : trop raide, erreur d'ordre h².
        self.assertLess(errors[0], 0.20)
        self.assertLess(errors[1], 0.05)
        self.assertGreater(errors[0] / errors[1], 3.0)


class ImportAndFormatTests(Folder):
    def test_msh_to_version_7_round_trip(self):
        model = patch_model()
        model.fix_group("left", "x")
        data = model.to_dict()
        self.assertEqual(data["version"], 7)
        self.assertNotIn("triangles", data)
        self.assertEqual(data["quads"][0], {"id": 1, "nodes": [1, 2, 5, 4]})
        self.assertEqual(
            (data["hypothesis"], data["pressures"]), ("plane_stress", []))
        model.save(self.folder / "a.json")
        loaded = EditorModel.load(self.folder / "a.json")
        loaded.save(self.folder / "b.json")
        self.assertEqual((self.folder / "a.json").read_bytes(),
                         (self.folder / "b.json").read_bytes())
        self.assertEqual(loaded.groups.cells["body"], (1, 2, 3, 4))
        self.assertEqual(loaded.nodes_in_group("body"), list(range(1, 10)))

    def test_cli_import_and_refused_plane_output(self):
        source = self.folder / "patch.msh"
        source.write_text(quad_msh(PATCH_POINTS, PATCH_QUADS), encoding="ascii")
        base = ["import", source, "--unit", "m", "--E", "210e9", "--nu", "0.3",
                "--thickness", "0.01", "--model", self.folder / "m.json"]
        code, _, err = cli(*base, "--plane", self.folder / "m.txt")
        self.assertEqual(code, 1)
        self.assertIn("catory.q4", err)
        self.assertFalse((self.folder / "m.json").exists())
        self.assertEqual(cli(*base)[0], 0)
        code, _, err = cli(
            "export", self.folder / "m.json", self.folder / "m.txt")
        self.assertEqual(code, 1)
        self.assertIn("catory.q4", err)
        self.assertFalse((self.folder / "m.txt").exists())

    def test_version_keys_are_strict(self):
        data = patch_model().to_dict()
        for label, bad in (
                ("triangles", dict(data, triangles=[])),
                ("empty", dict(data, quads=[])),
                ("v1", dict(data, version=1)),
                ("materials", dict(data, material_assignments=[])),
                ("three nodes", dict(
                    data, quads=[{"id": 1, "nodes": [1, 2, 5]}]))):
            with self.subTest(label=label):
                with self.assertRaises(ModelError):
                    EditorModel.from_dict(bad)

    def test_mixed_mesh_is_refused(self):
        text = quad_msh(PATCH_POINTS[:6], PATCH_QUADS[:2]).replace(
            "$Elements\n2\n", "$Elements\n3\n").replace(
            "$EndElements", "3 2 0 4 5 1\n$EndElements")
        with self.assertRaisesRegex(GmshError, "mixte T3/Q4"):
            parse_gmsh_text(text, unit="m")
        model = patch_model()
        with self.assertRaisesRegex(ModelError, "mixte"):
            model.add_triangle(1, 2, 4)

    def test_bad_quads_are_refused(self):
        square = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        cases = {
            "horaire": (square, (1, 4, 3, 2)),
            "croisé": (square, (1, 2, 4, 3)),
            "non convexe": (
                ((0.0, 0.0), (1.0, 0.0), (0.2, 0.2), (0.0, 1.0)),
                (1, 2, 3, 4)),
            "dégénéré": (
                ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)),
                (1, 2, 3, 4)),
        }
        for word, (points, corners) in cases.items():
            with self.subTest(word=word):
                with self.assertRaisesRegex(GmshError, word):
                    parse_gmsh_text(quad_msh(points, [corners]), unit="m")

    def test_t3_only_features_are_refused_and_leave_the_model_intact(self):
        model = patch_model()
        model.fix_group("left", "x")
        model.fix(1, "y")
        model.force(3, "x", 10.0)
        before = model.to_json()
        refused = {
            "axisymmetric": lambda: model.set_hypothesis("axisymmetric"),
            "thermique": lambda: model.set_thermal_load(1e-5, 300.0, 310.0),
            "matériaux": lambda: model.assign_material("body", 70e9, 0.3),
            "volumiques": lambda: model.add_body_force("g", 0.0, -1.0),
            "gravité": lambda: model.add_gravity("g", 7850.0),
        }
        for word, call in refused.items():
            with self.subTest(word=word):
                with self.assertRaisesRegex(ModelError, word):
                    call()
                self.assertEqual(model.to_json(), before)
        analyses = (
            lambda: run_modal_analysis(model, density_kg_m3=7850.0),
            lambda: run_buckling_analysis(model),
            lambda: run_transient_analysis(
                model, density_kg_m3=7850.0, dt_s=1e-6, n_steps=1),
            lambda: run_harmonic_analysis(
                model, frequencies_Hz=[1.0], density_kg_m3=7850.0),
            lambda: run_stress_analysis(model, {}),
        )
        for call in analyses:
            with self.assertRaisesRegex(ModelError, "Q4 non supporté"):
                call()
        with self.assertRaisesRegex(EditError, "thermique"):
            apply_operations(model, [{
                "op": "set_thermal_load", "alpha_per_K": 1e-5,
                "reference_temperature_K": 300.0, "temperatures": 310.0}])

    def test_group_edits_through_the_edit_batch(self):
        model = apply_operations(patch_model(), [
            {"op": "add_node_group", "name": "coin", "nodes": [1]},
            {"op": "add_edge_group", "name": "mid", "edges": [[2, 5]]},
            {"op": "add_cell_group", "name": "one", "cells": [4]},
            {"op": "fix_group", "group": "left", "axis": "x", "value_m": 0.0},
            {"op": "fix_group", "group": "coin", "axis": "y", "value_m": 0.0},
            {"op": "force_group", "group": "one", "axis": "y",
             "value_N": 8.0, "mode": "total_uniform"},
            {"op": "pressure_group", "group": "right", "pressure_Pa": 1e3,
             "unit": "Pa"},
        ])
        self.assertEqual(model.nodes_in_group("one"), [5, 6, 8, 9])
        total = math.fsum(f.value_N for f in model.forces if f.axis == "x")
        self.assertAlmostEqual(total, -1e3 * 1.0 * THICKNESS_M, delta=1e-12)
        with self.assertRaisesRegex(ModelError, "interne"):
            model.add_pressure("bad", "mid", 1.0)


class DiagnosticTests(Folder):
    def test_quality(self):
        report = check_mesh_quality(patch_model())
        self.assertEqual(report.quad_count, 4)
        self.assertEqual(report.flagged_quads, ())
        self.assertAlmostEqual(
            math.fsum(quad.area_m2 for quad in report.quads), 2.0, delta=1e-12)
        flagged = check_mesh_quality(patch_model(), min_jacobian_ratio=1.0)
        self.assertEqual(len(flagged.flagged_quads), 4)
        with self.assertRaisesRegex(QualityError, "min_jacobian_ratio"):
            check_mesh_quality(patch_model(), min_mean_ratio=0.3)
        patch_model().save(self.folder / "m.json")
        code, out, _ = cli("quality", self.folder / "m.json",
                           "--min-jacobian", "0.5")
        self.assertEqual(code, 0)
        self.assertIn("Qualité géométrique Q4 : 4 quadrangles", out)

    def test_conformity_overlap_and_hinge(self):
        self.assertEqual(check_interface_conformity(patch_model()), ())
        # Le nœud 7 pend au milieu du côté droit du premier quadrangle.
        points = ((0, 0), (1, 0), (1, 2), (0, 2), (2, 0), (2, 1), (1, 1),
                  (2, 2))
        hanging = parse_gmsh_text(quad_msh(
            points, [(1, 2, 3, 4), (2, 5, 6, 7), (7, 6, 8, 3)]),
            unit="m").to_model(E_PA, NU, THICKNESS_M)
        issues = check_interface_conformity(hanging)
        self.assertIn("hanging_node", {issue.kind for issue in issues})
        self.assertIn("cellules Q4", issues[0].message)
        svg = render_conformity_svg(hanging)
        self.assertIn("3 quadrangles Q4", svg)

        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        shifted = [(x + 0.5, y + 0.5) for x, y in square]
        cases = (
            ("superposition d'aire positive entre les quadrangles 1 et 2",
             square + shifted, [(1, 2, 3, 4), (5, 6, 7, 8)], (1, 2, 5, 6)),
            # Deux carrés liés par le seul nœud 3.
            ("mécanisme", square + [(2, 1), (2, 2), (1, 2)],
             [(1, 2, 3, 4), (3, 5, 6, 7)], (1, 2)),
        )
        for message, points, quads, supported in cases:
            with self.subTest(message=message):
                model = parse_gmsh_text(
                    quad_msh(points, quads), unit="m"
                ).to_model(E_PA, NU, THICKNESS_M)
                for node in supported:
                    model.fix(node, "x")
                    model.fix(node, "y")
                with self.assertRaisesRegex(ModelError, message):
                    model.validate_ready_for_solve()

    def test_vtu_uses_vtk_quads(self):
        model = patch_model()
        model.fix_group("left", "x")
        model.fix(1, "y")
        model.force(9, "x", 100.0)
        result = solve_model(self, model)
        text = render_vtu(model, result=result)
        arrays = text.split('Name="types" format="ascii">')[1]
        self.assertEqual(arrays.split("</DataArray>")[0].split(), ["9"] * 4)
        offsets = text.split('Name="offsets" format="ascii">')[1]
        self.assertEqual(offsets.split("</DataArray>")[0].split(),
                         ["4", "8", "12", "16"])
        self.assertIn('Name="von_mises_Pa"', text)
        code, _, err = cli(
            "vtu", self.folder / "model.json", "--out", self.folder / "m.vtu",
            "--result", self.folder / "result.txt")
        self.assertEqual((code, err), (0, ""))
        code, _, err = cli(
            "stress", self.folder / "model.json",
            "--result", self.folder / "result.txt")
        self.assertEqual(code, 1)
        self.assertIn("Q4 non supporté", err)


class SolveContractTests(Folder):
    def loaded_patch(self):
        model = patch_model("plane_strain")
        model.fix_group("left", "x")
        model.fix(1, "y")
        model.add_pressure("vent", "top", 1e5)
        return model

    def test_provenance_comparison_and_mechanics(self):
        folder = self.folder
        model = self.loaded_patch()
        model.save(folder / "m.json")
        with private_lock(folder):
            for role, factor in (("A", "1"), ("B", "0.5")):
                code, _, err = cli(
                    "solve", folder / "m.json", factor, folder / f"{role}.txt",
                    "--bundle", folder / f"{role}.prov", "--role", role)
                self.assertEqual((code, err), (0, ""))
        bundle = json.loads((folder / "A.prov").read_text(encoding="utf-8"))
        self.assertEqual(
            (bundle["version"], bundle["result_format"]),
            (4, "CATORY-EDITOR-RESULT 4"))
        self.assertIn("ENGINE catory.q4\n", bundle["result_v4"])
        args = ["verify-ab", "--check-mechanics", "--match-exact",
                "--comparison", folder / "delta.csv"]
        for role, factor in (("a", "1"), ("b", "0.5")):
            args += [f"--model-{role}", folder / "m.json",
                     f"--factor-{role}", factor,
                     f"--bundle-{role}", folder / f"{role.upper()}.prov",
                     f"--result-{role}", folder / f"{role.upper()}.txt"]
        code, _, err = cli(*args)
        self.assertEqual((code, err), (0, ""))
        rows = (folder / "delta.csv").read_text(encoding="ascii").splitlines()
        # 9 nœuds x 4 champs, 4 cellules x 5 champs, plus l'en-tête.
        self.assertEqual(len(rows), 1 + 9 * 4 + 4 * 5)

    def test_mechanics_check_rejects_a_forged_result(self):
        model = self.loaded_patch()
        result = solve_model(self, model)
        constraints, forces = solve.scaled_loads(model, 1.0)
        for label, forge in (
                ("stress", lambda r: r.stress.__setitem__(
                    0, [value * 1.001 for value in r.stress[0]])),
                ("displacement", lambda r: r.displacement.__setitem__(
                    4, [value * 1.001 for value in r.displacement[4]])),
                ("reaction", lambda r: r.reaction.__setitem__(
                    4, [1.0, 0.0])),
                ("iterations", lambda r: setattr(r, "iterations", 99)),
                ("residual", lambda r: setattr(r, "residual", 1.0))):
            with self.subTest(label=label):
                forged = provenance.parse_result(
                    solve.format_result(model, result), model)
                forge(forged)
                if label == "stress":
                    sxx, syy, sxy = forged.stress[0]
                    forged.von_mises[0] = q4_solve.catory.q4._von_mises(
                        sxx, syy, forged.stress_zz[0], sxy)
                data = solve.validate_result(model, forged)
                with self.assertRaises(solve.ResultError):
                    q4_solve.check_q4_mechanics(
                        model, constraints, forces, data)

    def test_readme_workflow_runs_as_written(self):
        readme = (REPO_ROOT / "ui/editor/README.md").read_text(encoding="utf-8")
        block = readme.split("## Maillages Q4", 1)[1].split("```sh\n", 1)[1].split("```", 1)[0]
        head, operations, tail = re.fullmatch(
            r"(.*)cat > appuis\.json <<'JSON'\n(.*)\nJSON\n(.*)", block, re.S).groups()
        (self.folder / "plaque.msh").write_text(
            quad_msh(PATCH_POINTS, PATCH_QUADS, PATCH_EDGES), encoding="ascii")
        (self.folder / "appuis.json").write_text(operations, encoding="utf-8")
        commands = (head + tail).replace("\\\n", " ").splitlines()
        self.assertEqual(len(commands), 4)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)
        with private_lock(self.folder):
            for command in commands:
                python, script, *args = shlex.split(command)
                self.assertEqual((python, script), ("python3", "ui/editor/run.py"))
                code, _, err = cli(*args)
                self.assertEqual((code, err), (0, ""), command)
        result = provenance.parse_result(
            Path("resultat.txt").read_text(encoding="ascii"), EditorModel.load("plaque.json"))
        # Traction uniforme de 21 MPa sur 2 mm : sigma L / E.
        self.assertAlmostEqual(result.displacement[2][0], 21e6 * 2e-3 / E_PA, delta=1e-18)
        self.assertTrue(Path("plaque.vtu").exists())

    def test_engine_marker_is_required(self):
        model = self.loaded_patch()
        result = solve_model(self, model)
        del result.engine
        with self.assertRaisesRegex(solve.ResultError, "moteur"):
            solve.format_result(model, result)

    def test_busy_lock_and_dense_limit(self):
        model = self.loaded_patch()
        model.save(self.folder / "m.json")
        with private_lock(self.folder) as lock, open(lock, "a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            code, _, err = cli(
                "solve", self.folder / "m.json", "1", self.folder / "r.txt")
        self.assertEqual(code, 1)
        self.assertIn("verrou partagé est occupé", err)
        self.assertFalse((self.folder / "r.txt").exists())

        large, _, _ = pure_bending(40, 4)
        large.save(self.folder / "large.json")
        with private_lock(self.folder), \
                mock.patch.object(solve, "heavy_lock") as heavy:
            code, _, err = cli(
                "solve", self.folder / "large.json", "1",
                self.folder / "r.txt")
        self.assertEqual(code, 1)
        self.assertIn("au plus 300", err)
        heavy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
