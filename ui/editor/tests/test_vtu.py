"""Export VTU XML ASCII de l'éditeur : modèle seul, résultats V1/V2 et refus."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    EditorError, EditorModel, ElasticMaterial, Node, Triangle, VtuError,
    import_gmsh, render_vtu, write_vtu,
)
from ui.editor import model as model_mod, run, solve  # noqa: E402
from ui.editor.vtu import VTK_TRIANGLE  # noqa: E402

EDITOR = Path(__file__).resolve().parents[1]
EXAMPLES = EDITOR / "examples"


def read_arrays(text):
    root = ET.fromstring(text)
    self = root
    assert self.tag == "VTKFile"
    piece = root.find("./UnstructuredGrid/Piece")
    assert piece is not None
    result = {"point": {}, "cell": {}}
    for tag, key in (("PointData", "point"), ("CellData", "cell")):
        parent = piece.find(tag)
        assert parent is not None
        for array in parent:
            name = array.get("Name")
            assert name and name not in result[key]
            width = int(array.get("NumberOfComponents", "1"))
            cast = float if array.get("type") == "Float64" else int
            values = [cast(token) for token in (array.text or "").split()]
            assert len(values) % width == 0
            rows = [values[i:i + width] for i in range(0, len(values), width)]
            result[key][name] = {
                "type": array.get("type"),
                "rows": rows,
                "raw": values,
                "array": array,
            }
    points = piece.find("./Points/DataArray")
    connectivity = piece.find("./Cells/DataArray[@Name='connectivity']")
    offsets = piece.find("./Cells/DataArray[@Name='offsets']")
    types = piece.find("./Cells/DataArray[@Name='types']")
    return {
        "root": root,
        "piece": piece,
        "arrays": result,
        "points": [float(x) for x in points.text.split()],
        "connectivity": [int(x) for x in connectivity.text.split()],
        "offsets": [int(x) for x in offsets.text.split()],
        "types": [int(x) for x in types.text.split()],
    }


def mises(xx, yy, zz, xy):
    return math.sqrt(((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2
                     + 3 * xy ** 2)


def result_v1(model, *, stress=(10.0, 0.0, 0.0)):
    n = len(model.nodes)
    m = len(model.triangles)
    return SimpleNamespace(
        iterations=0,
        residual=0.0,
        displacement=[[1e-4 * i, -2e-4 * i] for i in range(n)],
        reaction=[[-1.0 * i, 0.5 * i] for i in range(n)],
        stress=[stress] * m,
        von_mises=[mises(stress[0], stress[1], 0.0, stress[2])] * m,
    )


def result_v2(model, *, stress=(5.0, 1.0, 2.0), zz=3.0):
    n = len(model.nodes)
    m = len(model.triangles)
    return SimpleNamespace(
        iterations=2,
        residual=1e-12,
        hypothesis="plane_strain",
        elastic_energy=0.25,
        displacement=[[2e-4 * i, 3e-4 * i] for i in range(n)],
        reaction=[[1.0 * i, -0.5 * i] for i in range(n)],
        stress=[stress] * m,
        stress_zz=[zz] * m,
        von_mises=[mises(stress[0], stress[1], zz, stress[2])] * m,
    )


class VtuExportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.source = self.folder / "model.json"
        self.output = self.folder / "export.vtu"
        self.result = self.folder / "result.txt"
        self.fake_lock = self.folder / "fake.lock"
        lock = patch.object(model_mod, "HEAVY_LOCK_PATH", self.fake_lock)
        lock.start()
        self.addCleanup(lock.stop)

    def example(self, name="traction_strip.msh", hypothesis="plane_stress"):
        return import_gmsh(EXAMPLES / name, unit="mm", E_Pa=210e9, nu=0.3,
                           thickness_m=0.01, hypothesis=hypothesis)

    def test_model_only_geometry_and_material_fields(self):
        model = self.example()
        before = model.to_json()
        text = render_vtu(model)
        self.assertEqual(model.to_json(), before)
        self.assertNotIn("\r", text)
        self.assertTrue(text.startswith('<?xml version="1.0" encoding="UTF-8"?>'))
        parsed = read_arrays(text)
        piece = parsed["piece"]
        self.assertEqual(int(piece.get("NumberOfPoints")), len(model.nodes))
        self.assertEqual(int(piece.get("NumberOfCells")), len(model.triangles))
        expected_points = []
        for node in model.nodes:
            expected_points.extend([node.x_m, node.y_m, 0.0])
        self.assertEqual(parsed["points"], expected_points)
        self.assertEqual(parsed["types"], [VTK_TRIANGLE] * len(model.triangles))
        self.assertEqual(parsed["connectivity"],
                         [index for t in model.triangles
                          for index in (t.n1 - 1, t.n2 - 1, t.n3 - 1)])
        self.assertEqual(parsed["offsets"], [3 * (i + 1) for i in range(len(model.triangles))])
        cells = parsed["arrays"]["cell"]
        for name in ("cell_id", "young_Pa", "poisson", "thickness_m"):
            self.assertIn(name, cells)
        self.assertEqual(cells["cell_id"]["raw"],
                         [t.id for t in model.triangles])
        self.assertEqual(cells["young_Pa"]["raw"],
                         [210e9] * len(model.triangles))
        self.assertEqual(cells["poisson"]["raw"],
                         [0.3] * len(model.triangles))
        self.assertEqual(cells["thickness_m"]["raw"],
                         [0.01] * len(model.triangles))
        self.assertIn("material_group_id", cells)
        self.assertEqual(set(cells["material_group_id"]["raw"]), {1})
        self.assertEqual(parsed["arrays"]["point"], {})

    def test_bimaterial_resolved_materials_and_group_ids(self):
        model = self.example("series_bimaterial.msh")
        model.assign_material("west", 70e9, 0.1)
        cells = read_arrays(render_vtu(model))["arrays"]["cell"]
        east_cells = [c - 1 for c in model.groups.cells["east"]]
        west_cells = [c - 1 for c in model.groups.cells["west"]]
        young = cells["young_Pa"]["raw"]
        poisson = cells["poisson"]["raw"]
        group_ids = cells["material_group_id"]["raw"]
        # Ordre alphabétique des groupes de cellules : east=1, west=2.
        self.assertEqual(set(group_ids[i] for i in east_cells), {1})
        self.assertEqual(set(group_ids[i] for i in west_cells), {2})
        self.assertEqual(set(young[i] for i in west_cells), {70e9})
        self.assertEqual(set(young[i] for i in east_cells), {210e9})
        self.assertEqual(set(poisson[i] for i in west_cells), {0.1})
        self.assertEqual(set(poisson[i] for i in east_cells), {0.3})

    def test_result_v1_plane_stress(self):
        model = self.example()
        result = result_v1(model)
        parsed = read_arrays(render_vtu(model, result=result))
        points = parsed["arrays"]["point"]
        cells = parsed["arrays"]["cell"]
        self.assertNotIn("szz_Pa", cells)
        self.assertEqual(points["displacement_m"]["array"].get("NumberOfComponents"), "3")
        self.assertEqual(points["displacement_m"]["array"].get("ComponentName0"), "X")
        self.assertEqual(
            points["displacement_m"]["rows"],
            [[ux, uy, 0.0] for ux, uy in result.displacement])
        self.assertEqual(
            points["reaction_N"]["rows"],
            [[rx, ry, 0.0] for rx, ry in result.reaction])
        for name, index in (("sxx_Pa", 0), ("syy_Pa", 1), ("sxy_Pa", 2)):
            self.assertEqual(cells[name]["raw"],
                             [s[index] for s in result.stress])
        self.assertEqual(cells["von_mises_Pa"]["raw"], result.von_mises)

    def test_result_v2_plane_strain_with_szz(self):
        model = self.example(hypothesis="plane_strain")
        result = result_v2(model)
        parsed = read_arrays(render_vtu(model, result=result))
        cells = parsed["arrays"]["cell"]
        self.assertEqual(cells["szz_Pa"]["raw"], result.stress_zz)
        self.assertEqual(cells["von_mises_Pa"]["raw"], result.von_mises)
        # Un dictionnaire équivalent est accepté comme résultat.
        as_dict = dict(vars(result))
        self.assertEqual(render_vtu(model, result=as_dict),
                         render_vtu(model, result=result))

    def test_refuse_inconsistent_or_nonfinite_results(self):
        model = self.example()
        self.assertEqual((len(model.nodes), len(model.triangles)), (4, 2))
        valid = result_v1(model)

        def mutated(**changes):
            values = dict(vars(valid), **changes)
            return SimpleNamespace(**values)

        cases = [
            ("displacement court",
             mutated(displacement=valid.displacement[:-1]),
             "déplacements de taille 3, 4 attendu(s)"),
            ("reaction longue",
             mutated(reaction=valid.reaction + [[0.0, 0.0]]),
             "réactions de taille 5, 4 attendu(s)"),
            ("stress court",
             mutated(stress=valid.stress[:-1]),
             "contraintes de taille 1, 2 attendu(s)"),
            ("von Mises vide",
             mutated(von_mises=[]),
             "von Mises de taille 0, 2 attendu(s)"),
            ("déplacement NaN",
             mutated(displacement=[[float("nan"), 0.0]] * len(model.nodes)),
             "déplacements[0][0] doit être un nombre fini"),
            ("réaction infinie",
             mutated(reaction=[[float("inf"), 0.0]] * len(model.nodes)),
             "réactions[0][0] doit être un nombre fini"),
            ("contrainte -inf",
             mutated(stress=[(10.0, float("-inf"), 0.0)] * 2),
             "contraintes[0][1] doit être un nombre fini"),
            ("von Mises NaN",
             mutated(von_mises=[float("nan")] * 2),
             "von Mises[0] doit être un nombre fini"),
            ("von Mises incohérent",
             mutated(stress=[(10.0, 0.0, 0.0)] * 2,
                     von_mises=[5.0, 5.0]),
             "von Mises[0] incohérent avec les contraintes"),
            ("hypothèse incompatible",
             mutated(hypothesis="plane_strain"),
             "hypothèse du résultat incompatible"),
            ("szz interdite",
             mutated(stress_zz=[1.0, 1.0]),
             "contrainte szz interdite"),
            ("résultat incomplet",
             SimpleNamespace(iterations=0, residual=0.0),
             "résultat incomplet : champ 'displacement' absent"),
            ("bool déplacement",
             mutated(displacement=[[True, 0.0]] * 4),
             "déplacements[0][0] doit être un nombre"),
            ("bool réaction",
             mutated(reaction=[[True, 0.0]] * 4),
             "réactions[0][0] doit être un nombre"),
            ("bool contrainte",
             mutated(stress=[(True, 0.0, 0.0)] * 2),
             "contraintes[0][0] doit être un nombre"),
            ("bool von Mises",
             mutated(von_mises=[True, True]),
             "von Mises[0] doit être un nombre"),
            ("bool résidu",
             mutated(residual=True),
             "résidu du solveur doit être un nombre"),
        ]
        for label, result, pattern in cases:
            with self.subTest(label=label):
                with self.assertRaisesRegex(VtuError, re.escape(pattern)):
                    render_vtu(model, result=result)

        # Chaque champ obligatoire manquant est signalé explicitement.
        for missing in ("displacement", "reaction", "stress", "von_mises"):
            values = dict(vars(valid))
            del values[missing]
            with self.subTest(missing=missing):
                with self.assertRaisesRegex(
                        VtuError,
                        re.escape(f"résultat incomplet : champ {missing!r} absent")):
                    render_vtu(model, result=SimpleNamespace(**values))

        strain = self.example(hypothesis="plane_strain")
        v2 = result_v2(strain)
        v2_cases = (
            ("stress_zz court", {"stress_zz": v2.stress_zz[:-1]},
             "stress_zz de taille 1, 2 attendu(s)"),
            ("stress_zz infini", {"stress_zz": [float("inf"), float("inf")]},
             "stress_zz[0] doit être un nombre fini"),
            ("stress_zz booléen", {"stress_zz": [True, True]},
             "stress_zz[0] doit être un nombre"),
            ("hypothèse incompatible", {"hypothesis": "plane_stress"},
             "hypothèse du résultat incompatible"),
            ("énergie négative", {"elastic_energy": -1.0},
             "énergie élastique négative"),
            ("itérations booléennes", {"iterations": True},
             "nombre d'itérations du résultat invalide"),
            ("von Mises incohérent", {"von_mises": [0.0, 0.0]},
             "von Mises[0] incohérent avec les contraintes"),
            ("von Mises NaN",
             {"von_mises": [float("nan"), float("nan")]},
             "von Mises[0] doit être un nombre fini"),
        )
        for label, changes, pattern in v2_cases:
            broken = SimpleNamespace(**dict(vars(v2), **changes))
            with self.subTest(label=label):
                with self.assertRaisesRegex(VtuError, re.escape(pattern)):
                    render_vtu(strain, result=broken)

        values = dict(vars(v2))
        del values["stress_zz"]
        with self.assertRaisesRegex(
                VtuError,
                re.escape("contrainte szz absente")):
            render_vtu(strain, result=SimpleNamespace(**values))

        # Résultat incompatible avec un autre maillage (nombre de nœuds).
        other = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)], ElasticMaterial(210e9, 0.3), 0.01)
        with self.assertRaisesRegex(
                VtuError, re.escape("déplacements de taille 4, 3 attendu(s)")):
            render_vtu(other, result=valid)

    def test_result_identifier_contract(self):
        model = self.example()
        result = result_v1(model)
        base = dict(vars(result))
        node_ids = [node.id for node in model.nodes]
        cell_ids = [triangle.id for triangle in model.triangles]
        # Identifiants exacts acceptés, y compris via les alias.
        render_vtu(model, result=dict(base, node_ids=node_ids, cell_ids=cell_ids))
        render_vtu(model, result=dict(base, nodes=node_ids, triangles=cell_ids))
        render_vtu(model, result=dict(
            base, nodes=[{"id": value} for value in node_ids],
            triangles=[{"id": value} for value in cell_ids]))
        bad = [
            ({"node_ids": [2, 1, 3, 4]}, "node_ids incompatible avec le modèle"),
            ({"node_ids": [1, 2, 3]}, "node_ids incompatible avec le modèle"),
            ({"node_ids": [1, 2, 3, True]}, "node_ids : identifiant"),
            ({"node_ids": "1234"}, "node_ids doit être une liste"),
            ({"cell_ids": [2, 1]}, "cell_ids incompatible avec le modèle"),
            ({"cell_ids": [1]}, "cell_ids incompatible avec le modèle"),
            ({"cell_ids": [1, 2, 3]}, "cell_ids incompatible avec le modèle"),
            ({"nodes": [1, 2, 3, 5]}, "nodes incompatible avec le modèle"),
            ({"triangles": [1, 3]}, "triangles incompatible avec le modèle"),
            ({"node_ids": [1, 2, 3, False]}, "node_ids : identifiant"),
        ]
        for changes, pattern in bad:
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(VtuError, re.escape(pattern)):
                    render_vtu(model, result=dict(base, **changes))

    def test_non_contiguous_identifiers(self):
        model = self.example()
        original_nodes = list(model.nodes)
        original_triangles = list(model.triangles)
        id_map = {1: 10, 2: 20, 3: 30, 4: 40}
        node_index = {id_map[node.id]: index
                      for index, node in enumerate(original_nodes)}
        model.nodes = [Node(id_map[node.id], node.x_m, node.y_m)
                       for node in original_nodes]
        cell_map = {1: 70, 2: 90}
        model.triangles = [
            Triangle(cell_map[triangle.id], id_map[triangle.n1],
                     id_map[triangle.n2], id_map[triangle.n3])
            for triangle in original_triangles
        ]
        model.groups.cells.clear()
        model.groups.cells["zone"] = [90]
        with patch.object(model, "validate", lambda: None), \
                patch.object(model, "resolved_cell_materials", lambda: {}):
            parsed = read_arrays(render_vtu(model))
        self.assertEqual(
            parsed["connectivity"],
            [index for triangle in model.triangles
             for index in (node_index[triangle.n1], node_index[triangle.n2],
                           node_index[triangle.n3])])
        cells = parsed["arrays"]["cell"]
        self.assertEqual(cells["cell_id"]["raw"], [70, 90])
        self.assertEqual(cells["material_group_id"]["raw"], [0, 1])

    def test_refuse_symlinks_and_protected_paths(self):
        model = self.example()
        source = self.folder / "source.bin"
        source.write_bytes(b"source intacte")
        target = self.folder / "target.vtu"
        target.write_bytes(b"cible intacte")
        link = self.folder / "link.vtu"
        link.symlink_to(target.name)
        dangling = self.folder / "dangling.vtu"
        dangling.symlink_to("absent.vtu")
        for path in (link, dangling):
            with self.subTest(path=path):
                before = path.readlink()
                with self.assertRaisesRegex(
                        VtuError, re.escape("lien symbolique")):
                    write_vtu(model, path)
                self.assertTrue(path.is_symlink())
                self.assertEqual(path.readlink(), before)
                self.assertEqual(target.read_bytes(), b"cible intacte")
                self.assertFalse((self.folder / "absent.vtu").exists())

        output = self.folder / "out.vtu"
        output_alias = self.folder / "out-alias.vtu"
        output_alias.symlink_to(output.name)
        relative = self.folder / "sub" / ".." / "out.vtu"
        source_alias = self.folder / "source-alias.json"
        source_alias.symlink_to(self.source.name)
        pairs = (
            (self.source, self.source),
            (self.source, source_alias),
            (output, relative),
            (output, output),
            (output, output_alias),
        )
        for destination, protected in pairs:
            with self.subTest(destination=destination, protected=protected):
                with self.assertRaisesRegex(
                        VtuError, re.escape("chemin protégé")):
                    write_vtu(model, destination, protected_paths=(protected,))
                self.assertFalse(output.exists())
                self.assertEqual(source.read_bytes(), b"source intacte")
        self.assertTrue(output_alias.is_symlink())
        # Des chemins protégés distincts n'empêchent pas l'écriture.
        write_vtu(model, output, protected_paths=(self.source, source, target))
        self.assertTrue(output.read_bytes().startswith(b"<?xml"))
        self.assertTrue(output_alias.is_symlink())

    def test_write_vtu_atomic_and_refusals(self):
        model = self.example()
        existing = b"ancien"
        self.output.write_bytes(existing)
        with patch.object(model_mod.os, "replace", side_effect=OSError("refus")):
            with self.assertRaises(EditorError):
                write_vtu(model, self.output)
        self.assertEqual(self.output.read_bytes(), existing)
        self.assertEqual(set(self.folder.iterdir()), {self.output})
        returned = write_vtu(model, self.output)
        self.assertEqual(returned, self.output)
        self.assertTrue(self.output.read_bytes().startswith(b"<?xml"))

        directory = self.folder / "dossier"
        directory.mkdir()
        self.fake_lock.write_bytes(b"verrou")
        entries = set(self.folder.iterdir())
        for target in (directory, self.fake_lock):
            with self.subTest(target=target):
                with self.assertRaises(EditorError):
                    write_vtu(model, target)
                self.assertEqual(set(self.folder.iterdir()), entries)
                self.assertEqual(self.fake_lock.read_bytes(), b"verrou")

    def cli(self, *args, code=0):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = run.main(list(map(str, args)))
        error = stderr.getvalue()
        self.assertEqual(status, code, error)
        self.assertEqual(stdout.getvalue(), "")
        if code:
            self.assertTrue(error)
            self.assertNotIn("échec inattendu", error)
        else:
            self.assertEqual(error, "")
        return error

    def test_cli_model_only_and_with_result(self):
        model = self.example()
        original = model.to_json().encode("utf-8")
        self.source.write_bytes(original)
        self.cli("vtu", self.source, "--out", self.output)
        self.assertEqual(self.source.read_bytes(), original)
        read_arrays(self.output.read_text(encoding="utf-8"))

        result = result_v1(model)
        result_text = solve.format_result(model, result)
        self.result.write_text(result_text, encoding="ascii")
        before_result = self.result.read_bytes()
        self.output.write_bytes(b"ancien")
        self.cli("vtu", self.source, "--out", self.output,
                 "--result", self.result)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(self.result.read_bytes(), before_result)
        parsed = read_arrays(self.output.read_text(encoding="utf-8"))
        self.assertIn("sxx_Pa", parsed["arrays"]["cell"])

        strain = self.example(hypothesis="plane_strain")
        strain_source = self.folder / "strain.json"
        strain_original = strain.to_json().encode("utf-8")
        strain_source.write_bytes(strain_original)
        strain_result = result_v2(strain)
        strain_result_text = solve.format_result(strain, strain_result)
        self.result.write_text(strain_result_text, encoding="ascii")
        self.cli("vtu", strain_source, "--out", self.output,
                 "--result", self.result, "--result", self.result, code=2)
        self.cli("vtu", strain_source, "--out", self.output,
                 "--result", self.result)
        parsed = read_arrays(self.output.read_text(encoding="utf-8"))
        self.assertIn("szz_Pa", parsed["arrays"]["cell"])
        self.assertEqual(parsed["arrays"]["cell"]["szz_Pa"]["raw"][0], 3.0)

    def test_cli_security_collisions_and_result_untouched(self):
        model = self.example()
        original = model.to_json().encode("utf-8")
        self.source.write_bytes(original)
        alias = self.folder / "alias.vtu"
        alias.symlink_to(self.source.name)
        directory = self.folder / "dossier"
        directory.mkdir()
        self.fake_lock.write_bytes(b"verrou")
        result = result_v1(model)
        self.result.write_text(solve.format_result(model, result), encoding="ascii")
        result_alias = self.folder / "result-alias.vtu"
        result_alias.symlink_to(self.result.name)
        before_result = self.result.read_bytes()
        entries = set(self.folder.iterdir())
        for path in (self.source, self.folder / "dossier" / ".." / self.source.name,
                     alias, directory, self.fake_lock, self.result, result_alias):
            with self.subTest(path=path):
                self.cli("vtu", self.source, "--out", path,
                         "--result", self.result, code=1)
                self.assertEqual(self.source.read_bytes(), original)
                self.assertEqual(self.result.read_bytes(), before_result)
                self.assertTrue(alias.is_symlink())
                self.assertTrue(result_alias.is_symlink())
                self.assertEqual(list(directory.iterdir()), [])
                self.assertEqual(self.fake_lock.read_bytes(), b"verrou")
                self.assertEqual(set(self.folder.iterdir()), entries)
        self.fake_lock.unlink()
        self.cli("vtu", self.source, "--out", self.fake_lock, code=1)
        self.assertFalse(self.fake_lock.exists())

    def test_cli_refuses_symlink_destinations(self):
        model = self.example()
        original = model.to_json().encode("utf-8")
        self.source.write_bytes(original)
        target = self.folder / "target.vtu"
        target.write_bytes(b"cible intacte")
        link = self.folder / "link.vtu"
        link.symlink_to(target.name)
        dangling = self.folder / "dangling.vtu"
        dangling.symlink_to("absent.vtu")
        for path, destination in ((link, target.name),
                                  (dangling, "absent.vtu")):
            with self.subTest(path=path):
                error = self.cli("vtu", self.source, "--out", path, code=1)
                self.assertIn("lien symbolique", error)
                self.assertTrue(path.is_symlink())
                self.assertEqual(str(path.readlink()), destination)
                self.assertEqual(self.source.read_bytes(), original)
                self.assertEqual(target.read_bytes(), b"cible intacte")
                self.assertFalse((self.folder / "absent.vtu").exists())

    def test_cli_usage_corrupt_result_and_atomic_failure(self):
        model = self.example()
        original = model.to_json().encode("utf-8")
        self.source.write_bytes(original)
        other = self.folder / "other.vtu"
        for args in (
            ("vtu",),
            ("vtu", self.source),
            ("vtu", self.source, "--out"),
            ("vtu", self.source, "--out", self.output, "--unknown"),
            ("vtu", self.source, "--out", self.output, "--out", other),
            ("vtu", self.source, "--out", self.output, "--result", self.result,
             "--result", self.result),
            ("vtu", "--out", self.output),
        ):
            with self.subTest(args=args):
                self.cli(*args, code=2)

        bad_payloads = [
            b"pas un resultat\n",
            b"CATORY-EDITOR-RESULT 1\nNODES 1\nEND\n",
            b"CATORY-EDITOR-RESULT 1\n\xff\n",
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self.result.write_bytes(payload)
                self.output.write_bytes(b"ancien")
                self.cli("vtu", self.source, "--out", self.output,
                         "--result", self.result, code=1)
                self.assertEqual(self.output.read_bytes(), b"ancien")
                self.assertEqual(self.source.read_bytes(), original)

        # Résultat valide pour un maillage différent : refus avant écriture.
        other_model = EditorModel(
            [Node(1, 0.0, 0.0), Node(2, 1.0, 0.0), Node(3, 0.0, 1.0)],
            [Triangle(1, 1, 2, 3)], ElasticMaterial(210e9, 0.3), 0.01)
        mismatched = solve.format_result(other_model, result_v1(other_model))
        self.result.write_text(mismatched, encoding="ascii")
        self.output.write_bytes(b"ancien")
        self.cli("vtu", self.source, "--out", self.output,
                 "--result", self.result, code=1)
        self.assertEqual(self.output.read_bytes(), b"ancien")

        # Échec de remplacement atomique : cible précédente conservée.
        self.result.write_text(solve.format_result(model, result_v1(model)),
                               encoding="ascii")
        with patch.object(model_mod.os, "replace", side_effect=OSError("refus simulé")):
            self.cli("vtu", self.source, "--out", self.output,
                     "--result", self.result, code=1)
        self.assertEqual(self.output.read_bytes(), b"ancien")
        self.assertEqual(self.source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
