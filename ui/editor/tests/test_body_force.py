"""Forces volumiques persistantes (gravité) : modèle, édition et export."""

from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    BODY_FORCE_FORMAT_VERSION, BodyForce, EditorModel, ElasticMaterial,
    ModelError, NodalForce, Node, Triangle, apply_operations, import_gmsh,
    write_vtu,
)
from ui.editor import edit as editor_edit  # noqa: E402
from ui.editor import model as editor_model  # noqa: E402

CANTILEVER = REPO_ROOT / "ui" / "editor" / "examples" / "cantilever_2d.msh"
E, NU = 210e9, 0.3


def square(grid=1, *, thickness_m=0.25, reverse=False):
    """Carre [0, 1]^2 maille en grille reguliere, T3 positifs."""
    points = []
    for j in range(grid + 1):
        for i in range(grid + 1):
            points.append((i / grid, j / grid))
    node_id = {
        (i, j): j * (grid + 1) + i + 1
        for j in range(grid + 1) for i in range(grid + 1)
    }
    cells = []
    for j in range(grid):
        for i in range(grid):
            a = node_id[(i, j)]
            b = node_id[(i + 1, j)]
            c = node_id[(i + 1, j + 1)]
            d = node_id[(i, j + 1)]
            cells.append((a, b, c))
            cells.append((a, c, d))
    if reverse:
        cells.reverse()
        cells = [(c, b, a) for a, b, c in cells]
    nodes = [
        Node(index, x, y)
        for index, (x, y) in enumerate(points, 1)
    ]
    triangles = [
        Triangle(index, *corners)
        for index, corners in enumerate(cells, 1)
    ]
    return EditorModel(nodes, triangles, ElasticMaterial(E, NU), thickness_m)


def exact_total(model, axis):
    return sum(
        (Fraction(force.value_N)
         for force in model.resolved_forces() if force.axis == axis),
        Fraction(0))


def cell_volume(model, cell_ids):
    positions = {n.id: (Fraction(n.x_m), Fraction(n.y_m))
                 for n in model.nodes}
    volume = Fraction(0)
    for cell_id in cell_ids:
        a, b, c = model.triangles[cell_id - 1].nodes
        ax, ay = positions[a]
        bx, by = positions[b]
        cx, cy = positions[c]
        cross = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        volume += abs(cross) / 2 * Fraction(model.thickness_m)
    return volume


class BodyForceModelTests(unittest.TestCase):
    def test_uniform_mesh_exact_global_equilibrium(self):
        model = square(thickness_m=0.25)
        model.add_gravity("gravity", 300.0, gx_m_s2=10.0, gy_m_s2=-10.0)
        self.assertEqual(model.body_forces,
                         [BodyForce("gravity", None, 3000.0, -3000.0)])
        volume = cell_volume(model, range(1, 3))
        self.assertEqual(volume, Fraction(1, 4))
        self.assertEqual(exact_total(model, "x"), Fraction(3000) * volume)
        self.assertEqual(exact_total(model, "y"), Fraction(-3000) * volume)
        # Chaque sommet recoit une contribution consistante A*t*(f)/3.
        by_dof = {(f.node, f.axis): f.value_N for f in model.resolved_forces()}
        self.assertEqual(by_dof, {
            (1, "x"): 250.0, (1, "y"): -250.0,
            (2, "x"): 125.0, (2, "y"): -125.0,
            (3, "x"): 125.0, (3, "y"): -125.0,
            (4, "x"): 250.0, (4, "y"): -250.0,
        })
        self.assertEqual(model.to_plane_text().count("force "), 8)

    def test_partial_cell_group_cantilever(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.125)
        model.add_cell_group("patch", [1, 2, 5, 6, 9, 10])
        added = model.add_body_force("subset", 0.0, -3000.0, group="patch")
        self.assertEqual(added, BodyForce("subset", "patch", 0.0, -3000.0))
        volume = cell_volume(model, model.groups.cells["patch"])
        self.assertEqual(exact_total(model, "x"), 0)
        self.assertAlmostEqual(
            float(exact_total(model, "y")), -3000.0 * float(volume),
            delta=1e-10)
        self.assertEqual({f.axis for f in model.resolved_forces()}, {"y"})
        # Le groupe partiel ne couvre pas tout le maillage.
        self.assertLess(float(volume), float(cell_volume(
            model, range(1, len(model.triangles) + 1))))

    def test_global_body_force_covers_all_cells_and_combines(self):
        model = square(thickness_m=0.25)
        model.add_cell_group("half", [1])
        model.add_body_force("all", 600.0, -1200.0)
        model.add_body_force("half", 600.0, -1200.0, group="half")
        half_volume = cell_volume(model, [1])
        total_volume = cell_volume(model, [1, 2])
        self.assertEqual(exact_total(model, "x"),
                         Fraction(600) * (total_volume + half_volume))
        self.assertEqual(exact_total(model, "y"),
                         Fraction(-1200) * (total_volume + half_volume))

    def test_permutation_and_refinement_invariance(self):
        reference = square(thickness_m=0.25)
        reference.add_body_force("gravity", 0.0, -3000.0)
        reference_total = exact_total(reference, "y")

        permuted = square(thickness_m=0.25, reverse=True)
        permuted.add_body_force("gravity", 0.0, -3000.0)
        self.assertEqual(exact_total(permuted, "y"), reference_total)

        refined = square(grid=2, thickness_m=0.25)
        refined.add_body_force("gravity", 0.0, -3000.0)
        self.assertEqual(exact_total(refined, "y"), reference_total)
        self.assertEqual(exact_total(refined, "x"), 0)

        # Les valeurs nodales ne dependent pas de l'ordre des triangles.
        def by_coordinates(model):
            coords = {n.id: (n.x_m, n.y_m) for n in model.nodes}
            return {
                (coords[f.node], f.axis): f.value_N
                for f in model.resolved_forces()
            }
        self.assertEqual(by_coordinates(reference), by_coordinates(permuted))

    def test_ordering_fixed_pressure_then_body_force(self):
        model = square(thickness_m=0.25)
        model.force(1, "x", 7.0)
        model.add_body_force("z_body", 3.0, -6.0)
        model.add_body_force("a_body", 3.0, -6.0)
        resolved = model.resolved_forces()
        self.assertEqual(resolved[0], NodalForce(1, "x", 7.5))
        self.assertEqual([b.name for b in model.body_forces],
                         ["a_body", "z_body"])
        # Meme DDL cumule exactement, chaque force volumique ajoute sa part.
        model_other = square(thickness_m=0.25)
        model_other.add_body_force("one", 3.0, -6.0)
        self.assertEqual(
            sum(f.value_N for f in resolved if f.axis == "x"),
            7.0 + 2 * sum(f.value_N for f in model_other.resolved_forces()
                          if f.axis == "x"))

    def test_gravity_convention_and_add_body_force(self):
        model = square()
        self.assertEqual(
            model.add_gravity("g", 1000.0, gy_m_s2=-9.81),
            BodyForce("g", None, 0.0, -9810.0))
        model.add_gravity("gx", 20.0, gx_m_s2=2.5, gy_m_s2=0.0)
        self.assertEqual(model.body_forces[1], BodyForce("gx", None, 50.0, 0.0))
        self.assertIsInstance(model.body_forces, list)
        self.assertEqual(model.body_forces[0].fx_N_m3, 0.0)

    def test_crud_set_remove_group_rename_and_group_removal(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.01)
        model.add_cell_group("patch", [1, 2, 3])
        item = model.add_body_force("g", 0.0, -100.0, group="patch")
        self.assertEqual(item, BodyForce("g", "patch", 0.0, -100.0))
        # set_body_force sans groupe conserve le groupe courant.
        updated = model.set_body_force("g", 1.0, -200.0)
        self.assertEqual(updated, BodyForce("g", "patch", 1.0, -200.0))
        moved = model.set_body_force("g", 1.0, -200.0, group="beam")
        self.assertEqual(moved, BodyForce("g", "beam", 1.0, -200.0))
        before = model.resolved_forces()
        model.rename_group("beam", "poutre")
        self.assertEqual(model.body_forces,
                         [BodyForce("g", "poutre", 1.0, -200.0)])
        self.assertEqual(model.resolved_forces(), before)
        with self.assertRaisesRegex(ModelError, "force volumique"):
            model.remove_group("poutre")
        self.assertEqual(model.remove_body_force("g"),
                         BodyForce("g", "poutre", 1.0, -200.0))
        model.remove_group("poutre")

    def test_invalid_inputs_are_rejected_atomically(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.01)
        model.add_body_force("g", 0.0, -10.0)
        before = model.to_json()

        def reject(operation, *args, **kwargs):
            with self.assertRaises(ModelError):
                operation(*args, **kwargs)
            self.assertEqual(model.to_json(), before)

        for name in ("", "g", "bad\nname", "\ud800"):
            reject(model.add_body_force, name, 0.0, -10.0)
        for group in ("missing", "clamp", "tip_load"):
            reject(model.add_body_force, "q", 0.0, -10.0, group=group)
            reject(model.add_gravity, "q", 7800.0, group=group)
        for value in (math.nan, math.inf, -math.inf, True, False,
                      "1", None, 1e-320):
            reject(model.add_body_force, "q", value, -10.0)
            reject(model.add_body_force, "q", 0.0, value)
        for density in (0.0, -1.0, math.nan, math.inf, -math.inf, True,
                        False, 1e-320):
            reject(model.add_gravity, "q", density)
        for g in (math.nan, math.inf, -math.inf, True, False):
            reject(model.add_gravity, "q", 1.0, gy_m_s2=g)
        reject(model.add_gravity, "q", 1e308, gy_m_s2=-10.0)
        reject(model.add_gravity, "q", 1.0, gy_m_s2=-1e-320)
        for operation in (model.set_body_force,):
            for name in ("", "missing"):
                reject(operation, name, 0.0, -10.0)
            for value in (math.nan, math.inf, True, 1e-320):
                reject(operation, "g", 0.0, value)
            reject(operation, "g", 0.0, -10.0, group="clamp")
        reject(model.remove_body_force, "")
        reject(model.remove_body_force, "missing")

    def test_invalid_body_force_records_and_overflow(self):
        base = square(thickness_m=0.25)
        for kwargs in (
                {"body_forces": [BodyForce("a", None, 0.0, -1.0),
                                 BodyForce("a", None, 0.0, -2.0)]},
                {"body_forces": [BodyForce("a", None, math.nan, -1.0)]},
                {"body_forces": [BodyForce("a", None, 0.0, math.inf)]},
                {"body_forces": [BodyForce("", None, 0.0, -1.0)]},
                {"body_forces": [BodyForce("a", "missing", 0.0, -1.0)]},
                {"body_forces": [BodyForce("a", "clamp", 0.0, -1.0)]},
                {"body_forces": [BodyForce("a", None, 0.0, -1.0),
                                 "bad"]},
                {"body_forces": "bad"},
                {"body_forces": [BodyForce("a", None, 1e-320, -1.0)]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ModelError):
                EditorModel(
                    base.nodes, base.triangles, base.material,
                    base.thickness_m, **kwargs)
        model = square(thickness_m=0.25)
        model.add_cell_group("half", [1])
        with self.assertRaisesRegex(ModelError, "groupe de cellules"):
            EditorModel(
                model.nodes, model.triangles, model.material,
                model.thickness_m,
                groups={"nodes": {"clamp": [1]}, "edges": {}, "cells": {}},
                body_forces=[BodyForce("a", "clamp", 0.0, -1.0)])
        model.add_body_force("g", 0.0, -6.0)
        before = model.to_json()
        with self.assertRaises(ModelError):
            model.set_thickness(1e308)
        self.assertEqual(model.to_json(), before)
        self.assertEqual(model.thickness_m, 0.25)
        # Depassement de la somme exacte avec une charge fixe existante.
        loaded = square(thickness_m=0.25)
        loaded.force(1, "y", 1.75e308)
        with self.assertRaises(ModelError):
            loaded.add_body_force("g", 0.0, 1e308)
        # La somme exacte finie reste acceptee avec des termes opposes.
        loaded2 = square(thickness_m=0.25)
        loaded2.force(1, "y", 1e308)
        loaded2.force(1, "y", -1e308)
        loaded2.add_body_force("g", 0.0, 1e308)
        self.assertTrue(loaded2.resolved_forces())


class BodyForceSerializationTests(unittest.TestCase):
    def test_v5_round_trip_and_return_to_v4_and_v1(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.01)
        model.set_hypothesis("plane_strain")
        model.assign_material("beam", 70e9, 0.1)
        model.add_pressure("p", "clamp", 1200.0)
        model.add_cell_group("patch", [1, 2])
        model.add_gravity("g", 7850.0, group="patch")
        original = model.to_dict()
        self.assertEqual(BODY_FORCE_FORMAT_VERSION, 5)
        self.assertEqual(original["version"], 5)
        self.assertEqual(set(original), {
            "format", "version", "units", "nodes", "triangles", "material",
            "thickness_m", "constraints", "forces", "groups", "pressures",
            "material_assignments", "hypothesis", "body_forces",
        })
        self.assertEqual(original["body_forces"], [{
            "name": "g", "group": "patch", "fx_N_m3": 0.0,
            "fy_N_m3": 7850.0 * -9.81,
        }])
        text = model.to_json()
        for _ in range(2):
            model = EditorModel.loads(model.to_json())
            self.assertEqual(model.to_dict(), original)
            self.assertEqual(model.to_json(), text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            loaded = EditorModel.load(path)
            self.assertEqual(loaded.to_dict(), original)

        model.remove_body_force("g")
        data = model.to_dict()
        self.assertEqual(data["version"], 4)
        self.assertNotIn("body_forces", data)
        self.assertEqual(EditorModel.loads(model.to_json()).to_dict(), data)

        plain = square(thickness_m=0.25)
        sync = plain.to_dict()
        self.assertEqual(sync["version"], 1)
        plain.add_body_force("g", 0.0, -10.0)
        self.assertEqual(plain.to_dict()["version"], 5)
        self.assertEqual(plain.to_dict()["pressures"], [])
        self.assertEqual(plain.to_dict()["material_assignments"], [])
        self.assertEqual(plain.to_dict()["hypothesis"], "plane_stress")
        plain.remove_body_force("g")
        self.assertEqual(plain.to_dict(), sync)
        self.assertEqual(EditorModel.loads(plain.to_json()).to_dict(), sync)

    def test_strict_versions_v1_to_v5(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.01)
        model.add_cell_group("patch", [1, 2])
        model.add_gravity("g", 100.0, group="patch")
        v5 = model.to_dict()
        record = v5["body_forces"][0]
        invalid = (
            ("version 6", dict(v5, version=6)),
            ("version bool", dict(v5, version=True)),
            ("missing body_forces", {k: v for k, v in v5.items()
                                     if k != "body_forces"}),
            ("unknown field", dict(v5, body_forces=[
                dict(record, extra=1)])),
            ("unknown record key", dict(v5, body_forces=[
                {"name": "g", "group": None, "fx_N_m3": 0.0}])),
            ("duplicate name", dict(v5, body_forces=[record, record])),
            ("unknown group", dict(v5, body_forces=[
                dict(record, group="missing")])),
            ("node group", dict(v5, body_forces=[
                dict(record, group="clamp")])),
            ("nonfinite", dict(v5, body_forces=[
                dict(record, fy_N_m3=math.inf)])),
            ("missing hypothesis", {k: v for k, v in v5.items()
                                    if k != "hypothesis"}),
            ("missing pressures", {k: v for k, v in v5.items()
                                   if k != "pressures"}),
            ("missing materials", {k: v for k, v in v5.items()
                                   if k != "material_assignments"}),
        )
        for label, data in invalid:
            with self.subTest(label=label), self.assertRaises(ModelError):
                EditorModel.loads(json.dumps(data))

        # v1 a v4 restent acceptes et produisent des forces volumiques vides.
        v4 = {k: v for k, v in v5.items() if k != "body_forces"}
        v4["version"] = 4
        loaded = EditorModel.loads(json.dumps(v4))
        self.assertEqual(loaded.body_forces, [])
        self.assertEqual(len(loaded.groups.cells["patch"]), 2)
        v3 = dict(v4, version=3)
        del v3["hypothesis"]
        loaded = EditorModel.loads(json.dumps(v3))
        self.assertEqual(loaded.body_forces, [])
        v2 = dict(v3, version=2)
        del v2["material_assignments"]
        loaded = EditorModel.loads(json.dumps(v2))
        self.assertEqual(loaded.body_forces, [])
        v1 = dict(v2, version=1)
        del v1["pressures"]
        loaded = EditorModel.loads(json.dumps(v1))
        self.assertEqual(loaded.body_forces, [])
        self.assertEqual(loaded.hypothesis, "plane_stress")
        for data in (dict(v1, body_forces=[]),
                     dict(v2, body_forces=[]),
                     dict(v3, body_forces=[]),
                     dict(v4, body_forces=[])):
            with self.subTest(version=data["version"]), \
                    self.assertRaises(ModelError):
                EditorModel.loads(json.dumps(data))


class BodyForceEditAndIntegrationTests(unittest.TestCase):
    def test_edit_batch_operations(self):
        model = import_gmsh(CANTILEVER, unit="mm", E_Pa=E, nu=NU,
                            thickness_m=0.01)
        model.add_cell_group("patch", [1, 2, 3, 4])
        expected = EditorModel.loads(model.to_json())
        expected.add_body_force("g", 0.0, -100.0, group="patch")
        operations = [
            {"op": "add_body_force", "name": "g", "group": "patch",
             "fx_N_m3": 0.0, "fy_N_m3": -100.0},
            {"op": "add_gravity", "name": "grav", "group": "beam",
             "density_kg_m3": 7800.0, "gx_m_s2": 0.0, "gy_m_s2": -9.81},
        ]
        edited = apply_operations(model, operations)
        expected.add_gravity("grav", 7800.0, group="beam")
        self.assertEqual(edited.to_dict(), expected.to_dict())
        self.assertEqual(edited.to_dict()["version"], 5)
        # Le modele source n'est pas modifie.
        self.assertEqual(model.body_forces, [])

        edited = apply_operations(edited, [
            {"op": "set_body_force", "name": "g",
             "fx_N_m3": 1.0, "fy_N_m3": -200.0},
        ])
        expected.set_body_force("g", 1.0, -200.0)
        self.assertEqual(edited.to_dict(), expected.to_dict())
        edited = apply_operations(edited, [
            {"op": "remove_body_force", "name": "g"},
            {"op": "remove_body_force", "name": "grav"},
        ])
        expected.remove_body_force("g")
        expected.remove_body_force("grav")
        self.assertEqual(edited.to_dict(), expected.to_dict())
        self.assertEqual(edited.to_dict()["version"], 1)

    def test_edit_rejects_invalid_operations_atomically(self):
        model = square(thickness_m=0.25)
        model.add_cell_group("half", [1])
        base = model.to_json()
        for operations in (
                [{"op": "add_body_force", "name": "g", "fx_N_m3": 0.0,
                  "fy_N_m3": True}],
                [{"op": "add_body_force", "name": "g", "fx_N_m3": 0.0,
                  "fy_N_m3": -1.0, "group": "missing"}],
                [{"op": "add_gravity", "name": "g", "density_kg_m3": 0.0}],
                [{"op": "add_gravity", "name": "g", "density_kg_m3": 1.0,
                  "gy_m_s2": math.nan}],
                [{"op": "set_body_force", "name": "missing",
                  "fx_N_m3": 0.0, "fy_N_m3": -1.0}],
                [{"op": "remove_body_force", "name": "missing"}],
                [{"op": "add_gravity", "name": "g", "density_kg_m3": 1e308,
                  "gy_m_s2": -10.0}],
                [{"op": "add_body_force", "name": "g", "fx_N_m3": 0.0,
                  "fy_N_m3": -1.0, "extra": 1}]):
            with self.subTest(operations=operations), \
                    self.assertRaises(editor_edit.EditError):
                apply_operations(model, operations)
            self.assertEqual(model.to_json(), base)
        self.assertEqual(model.body_forces, [])
        self.assertIs(editor_model.BodyForce, BodyForce)

    def test_write_vtu_and_resolved_forces(self):
        model = square(thickness_m=0.25)
        model.fix(1, "x")
        model.fix(1, "y")
        model.fix(2, "y")
        model.add_gravity("g", 300.0, gy_m_s2=-10.0)
        resolved = model.resolved_forces()
        self.assertEqual(exact_total(model, "y"), Fraction(-750))
        self.assertEqual(len(resolved), 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "body.vtu"
            written = write_vtu(model, path)
            self.assertEqual(written, path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("VTKFile", text)
        self.assertIn('Name="thickness_m"', text)
        self.assertIn('Name="points"', text)
        # Le modele reste inchange apres l'export.
        self.assertEqual(len(model.body_forces), 1)
        self.assertEqual(model.forces, [])
        self.assertEqual(exact_total(model, "y"), Fraction(-750))

    def test_gravity_underflow_refused(self):
        model = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1e100, 0.0), Node(3, 0.0, 1e100)],
            [Triangle(1, 1, 2, 3)],
            ElasticMaterial(E, NU),
            1.0,
        )
        with self.assertRaisesRegex(ModelError, "sous-flux"):
            model.add_gravity("tiny", 1e-200, gy_m_s2=-1e-200)
        self.assertEqual(model.body_forces, [])

    def test_exact_cancellation_with_fixed_force(self):
        model = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)],
            ElasticMaterial(E, NU),
            1.0,
        )
        model.add_body_force("big", 6e16, 0.0)
        model.add_body_force("small", 6.0, 0.0)
        model.force(1, "x", -1e16)
        by_dof = {(f.node, f.axis): f.value_N for f in model.resolved_forces()}
        self.assertEqual(by_dof[(1, "x")], 1.0)
        self.assertEqual(by_dof[(2, "x")], 1e16 + 1.0)
        self.assertEqual(by_dof[(3, "x")], 1e16 + 1.0)

    def test_from_dict_huge_int_name_raises_model_error(self):
        model = square(thickness_m=0.25)
        model.add_body_force("g", 0.0, -10.0)
        data = model.to_dict()
        data["body_forces"][0]["name"] = 10**5000
        with self.assertRaises(ModelError):
            EditorModel.from_dict(data)

    def test_force_overflow_is_atomic(self):
        model = square(thickness_m=0.25)
        model.force(1, "x", 1e308)
        with self.assertRaises(ModelError):
            model.force(1, "x", 1e308)
        self.assertEqual(len(model.forces), 1)
        model.validate()


if __name__ == "__main__":
    unittest.main()
