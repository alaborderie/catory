"""Chargement thermique persistant : modèle, édition, provenance et VTU."""

import copy
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import (  # noqa: E402
    BODY_FORCE_FORMAT_VERSION, EditorError, EditorModel, ElasticMaterial,
    ModelError, Node, Triangle, ThermalLoad, THERMAL_FORMAT_VERSION,
    VtuError, apply_operations, import_gmsh, render_vtu, write_vtu,
)
from ui.editor import edit as editor_edit  # noqa: E402
from ui.editor import model as editor_model  # noqa: E402
from ui.editor import provenance  # noqa: E402
from ui.editor.tests.test_vtu import read_arrays  # noqa: E402

E, NU = 210e9, 0.3
ALPHA = 12e-6
T_REF = 300.0
BINARY = REPO_ROOT / "plane" / "build" / "plane"
REAL_ENABLED = os.environ.get("CATORY_EDITOR_REAL_TESTS") == "1"


def square(grid=1, *, thickness_m=0.25):
    """Carré [0, 1]^2 maillé en grille régulière, triangles T3 positifs."""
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
    nodes = [Node(index, x, y) for index, (x, y) in enumerate(points, 1)]
    triangles = [
        Triangle(index, *corners)
        for index, corners in enumerate(cells, 1)
    ]
    return EditorModel(nodes, triangles, ElasticMaterial(E, NU), thickness_m)


class ThermalModelTests(unittest.TestCase):
    def test_uniform_field_and_plane_text(self):
        model = square(thickness_m=0.25)
        before = model.to_json()
        self.assertIsNone(model.thermal_load)
        self.assertNotIn("expansion ", model.to_plane_text())
        self.assertNotIn("temperature ", model.to_plane_text())

        load = model.set_thermal_load(ALPHA, T_REF, 350.0)
        self.assertEqual(load, ThermalLoad(
            ALPHA, T_REF, ((1, 350.0), (2, 350.0), (3, 350.0), (4, 350.0))))
        self.assertEqual(model.thermal_load, load)
        self.assertIsInstance(model.thermal_load, ThermalLoad)
        with self.assertRaises(Exception):
            model.thermal_load.alpha_per_K = 1.0

        lines = model.to_plane_text().splitlines()
        self.assertEqual(lines[0], "thickness 0.25")
        self.assertEqual(lines[1], "material 210000000000.0 0.3")
        self.assertEqual(lines[2], f"expansion {ALPHA!r} {T_REF!r}")
        self.assertEqual(
            [line for line in lines if line.startswith("temperature ")],
            [f"temperature {node} 350.0" for node in range(1, 5)])
        self.assertEqual(model.to_json(), EditorModel.loads(model.to_json()).to_json())

        previous = model.clear_thermal_load()
        self.assertEqual(previous, load)
        self.assertIsNone(model.thermal_load)
        self.assertEqual(model.to_json(), before)
        self.assertIsNone(model.clear_thermal_load())

    def test_mapping_sequence_pairs_and_nonuniform_field(self):
        model = square(grid=1, thickness_m=0.25)
        mapping = {1: 300.0, 2: 310.0, 3: 320.0, 4: 330.0}
        load = model.set_thermal_load(ALPHA, T_REF, mapping)
        self.assertEqual(load.nodal_temperatures_K,
                         tuple(sorted(mapping.items())))
        self.assertEqual(dict(load.nodal_temperatures_K), mapping)

        # Séquence ordonnée par les nœuds 1..N.
        seq = model.set_thermal_load(ALPHA, T_REF, [300.0, 310.0, 320.0, 330.0])
        self.assertEqual(seq, load)
        # Même chose sous forme de couples désordonnés.
        pairs = model.set_thermal_load(
            ALPHA, T_REF, ((4, 330.0), (2, 310.0), (1, 300.0), (3, 320.0)))
        self.assertEqual(pairs, load)
        text = model.to_plane_text()
        self.assertEqual(
            [line for line in text.splitlines() if line.startswith("temperature ")],
            ["temperature 1 300.0", "temperature 2 310.0",
             "temperature 3 320.0", "temperature 4 330.0"])

        # En déformations planes, expansion suit plane_strain.
        model.set_hypothesis("plane_strain")
        lines = model.to_plane_text().splitlines()
        self.assertEqual(lines[2], "plane_strain")
        self.assertEqual(lines[3], f"expansion {ALPHA!r} {T_REF!r}")

    def test_rejections_are_atomic(self):
        model = square(thickness_m=0.25)
        model.set_thermal_load(ALPHA, T_REF, 320.0)
        before = model.to_json()

        def reject(*args):
            with self.assertRaises(ModelError):
                model.set_thermal_load(*args)
            self.assertEqual(model.to_json(), before)
            self.assertIsNotNone(model.thermal_load)

        huge = 10 ** 5000
        for value in (True, False, math.nan, math.inf, -math.inf,
                      "12e-6", None, huge, 1e-320):
            reject(value, T_REF, 320.0)
            reject(ALPHA, value, 320.0)
        for value in (True, False, math.nan, math.inf, -math.inf,
                      "350", None, huge, 1e-320):
            reject(ALPHA, T_REF, value)
        reject(ALPHA, T_REF, [320.0, 321.0, 322.0])  # trop court
        reject(ALPHA, T_REF, {1: 320.0, 2: 321.0, 3: 322.0})  # manquant
        reject(ALPHA, T_REF, {1: 320.0, 2: 321.0, 3: 322.0, 4: 323.0, 5: 324.0})
        reject(ALPHA, T_REF, {True: 320.0, 2: 321.0, 3: 322.0, 4: 323.0})
        reject(ALPHA, T_REF, {"1": 320.0, "2": 321.0, "3": 322.0, "4": 323.0})
        reject(ALPHA, T_REF, {huge: 320.0, 2: 321.0, 3: 322.0, 4: 323.0})
        reject(ALPHA, T_REF, ((1, 320.0), (1, 321.0), (3, 322.0), (4, 323.0)))
        reject(ALPHA, T_REF, ((True, 320.0), (2, 321.0), (3, 322.0), (4, 323.0)))
        reject(ALPHA, T_REF, (True, 321.0, 322.0, 323.0))
        # Débordement de l'écart exact T - T_ref.
        reject(ALPHA, -1e308, 1e308)
        reject(ALPHA, -1.7e308, 1.7e308)
        # Un écart fini proche du maximum reste accepté.
        model.set_thermal_load(ALPHA, 0.0, 1e308)
        self.assertEqual(model.thermal_load.nodal_temperatures_K[0][1], 1e308)

        # L'ajout de nœud est refusé tant que le champ thermique est actif.
        with self.assertRaises(ModelError):
            model.add_node(2.0, 0.0)
        self.assertEqual(len(model.nodes), 4)

    def test_invalid_thermal_records_and_schema(self):
        base = square(thickness_m=0.25)
        for kwargs in (
                {"thermal_load": ThermalLoad(math.nan, T_REF, ())},
                {"thermal_load": ThermalLoad(math.inf, T_REF, ())},
                {"thermal_load": ThermalLoad(ALPHA, math.nan, ())},
                {"thermal_load": "bad"},
                {"thermal_load": ThermalLoad(
                    ALPHA, T_REF, ((1, 320.0), (1, 321.0)))}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ModelError):
                EditorModel(base.nodes, base.triangles, base.material,
                            base.thickness_m, **kwargs)
        with self.assertRaises(ModelError):
            EditorModel(base.nodes, base.triangles, base.material,
                        base.thickness_m,
                        thermal_load=ThermalLoad(ALPHA, T_REF, ((1, 320.0),)))
        # Couples non triés refusés par validation directe.
        model = square(thickness_m=0.25)
        model.set_thermal_load(ALPHA, T_REF, 320.0)
        model.thermal_load = ThermalLoad(
            ALPHA, T_REF, ((4, 320.0), (1, 320.0), (2, 320.0), (3, 320.0)))
        with self.assertRaisesRegex(ModelError, "non canonique"):
            model.validate()

    def test_serialization_v6_round_trip_and_return_to_v1_v5(self):
        self.assertEqual(THERMAL_FORMAT_VERSION, 6)
        model = square(thickness_m=0.25)
        model.set_hypothesis("plane_strain")
        model.add_cell_group("half", [1])
        model.assign_material("half", 70e9, 0.2)
        model.add_body_force("g", 0.0, -10.0, group="half")
        model.force(1, "x", 5.0)
        model.set_thermal_load(ALPHA, T_REF, {1: 300.0, 2: 310.0,
                                               3: 320.0, 4: 330.0})
        original = model.to_dict()
        self.assertEqual(original["version"], 6)
        self.assertEqual(set(original), {
            "format", "version", "units", "nodes", "triangles", "material",
            "thickness_m", "constraints", "forces", "groups", "pressures",
            "material_assignments", "hypothesis", "body_forces",
            "thermal_load",
        })
        self.assertEqual(original["thermal_load"], {
            "alpha_per_K": ALPHA,
            "reference_temperature_K": T_REF,
            "nodal_temperatures_K": [[1, 300.0], [2, 310.0],
                                     [3, 320.0], [4, 330.0]],
        })
        text = model.to_json()
        for _ in range(2):
            loaded = EditorModel.loads(text)
            self.assertEqual(loaded.to_dict(), original)
            self.assertEqual(loaded.to_json(), text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thermal.json"
            model.save(path)
            loaded = EditorModel.load(path)
            self.assertEqual(loaded.to_dict(), original)

        model.clear_thermal_load()
        v5 = model.to_dict()
        self.assertEqual(v5["version"], BODY_FORCE_FORMAT_VERSION)
        self.assertNotIn("thermal_load", v5)
        self.assertEqual(EditorModel.loads(model.to_json()).to_dict(), v5)
        v5_text = model.to_json()

        # Modèle simple : retour exact à la v1 octet pour octet.
        plain = square(thickness_m=0.25)
        sync = plain.to_json()
        plain.set_thermal_load(ALPHA, T_REF, 350.0)
        v6 = plain.to_dict()
        self.assertEqual(v6["version"], 6)
        for key in ("pressures", "material_assignments", "hypothesis",
                    "body_forces"):
            self.assertIn(key, v6)
        self.assertEqual(EditorModel.loads(plain.to_json()).to_dict(), v6)
        plain.clear_thermal_load()
        self.assertEqual(plain.to_json(), sync)
        self.assertEqual(plain.to_dict(), json.loads(sync))
        self.assertNotEqual(v5_text, "")

    def test_strict_v6_schema_and_v1_v5_unchanged(self):
        model = square(thickness_m=0.25)
        model.set_thermal_load(ALPHA, T_REF, 320.0)
        v6 = model.to_dict()
        record = v6["thermal_load"]

        # v1 à v5 interdisent thermal_load et sont inchangées.
        for version in range(1, 6):
            data = copy.deepcopy(v6)
            data["version"] = version
            del data["thermal_load"]
            if version < 5:
                data.pop("body_forces", None)
            if version < 4:
                data.pop("hypothesis", None)
            if version < 3:
                data.pop("material_assignments", None)
            if version < 2:
                data.pop("pressures", None)
            loaded = EditorModel.loads(json.dumps(data))
            self.assertIsNone(loaded.thermal_load)
            malformed = dict(data, thermal_load=copy.deepcopy(record))
            with self.subTest(version=version), self.assertRaises(ModelError):
                EditorModel.from_dict(malformed)

        invalid = (
            ("missing thermal_load", {k: v for k, v in v6.items()
                                      if k != "thermal_load"}),
            ("extra top field", dict(v6, thermal_extra=1)),
            ("unknown record key", dict(v6, thermal_load=dict(record, extra=1))),
            ("missing record key", dict(v6, thermal_load={
                k: v for k, v in record.items() if k != "alpha_per_K"})),
            ("alpha bool", dict(v6, thermal_load=dict(record, alpha_per_K=True))),
            ("alpha nan", dict(v6, thermal_load=dict(record, alpha_per_K=math.nan))),
            ("alpha inf", dict(v6, thermal_load=dict(record, alpha_per_K=math.inf))),
            ("alpha huge", dict(v6, thermal_load=dict(record, alpha_per_K=10**5000))),
            ("ref bool", dict(v6, thermal_load=dict(record, reference_temperature_K=False))),
            ("ref huge", dict(v6, thermal_load=dict(record, reference_temperature_K=10**5000))),
            ("temps not list", dict(v6, thermal_load=dict(record, nodal_temperatures_K={}))),
            ("row bad", dict(v6, thermal_load=dict(record, nodal_temperatures_K=[[1]]))),
            ("node bool", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[True, 320.0], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("node float", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1.0, 320.0], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("node duplicate", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1, 320.0], [1, 320.0], [3, 320.0], [4, 320.0]]))),
            ("node missing", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1, 320.0], [2, 320.0], [3, 320.0]]))),
            ("node unknown", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1, 320.0], [2, 320.0], [3, 320.0], [5, 320.0]]))),
            ("node huge", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[10**5000, 320.0], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("temp bool", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1, True], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("temp huge", dict(v6, thermal_load=dict(record,
                nodal_temperatures_K=[[1, 10**5000], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("temp overflow delta", dict(v6, thermal_load=dict(record,
                reference_temperature_K=-1e308,
                nodal_temperatures_K=[[1, 1e308], [2, 320.0], [3, 320.0], [4, 320.0]]))),
            ("version 7", dict(v6, version=7)),
            ("version bool", dict(v6, version=True)),
        )
        for label, data in invalid:
            with self.subTest(label=label):
                with self.assertRaises(ModelError) as caught:
                    EditorModel.from_dict(data)
                self.assertLess(len(str(caught.exception)), 1000)
        # Les constantes JSON non finies sont refusées par loads().
        with self.assertRaises(ModelError):
            EditorModel.loads(json.dumps(v6).replace(
                f'"alpha_per_K": {ALPHA!r}', '"alpha_per_K": NaN'))

    def test_vtu_temperature_and_delta_fields(self):
        model = square(thickness_m=0.25)
        without = render_vtu(model)
        parsed = read_arrays(without)
        self.assertNotIn("temperature_K", parsed["arrays"]["point"])
        self.assertNotIn("delta_temperature_K", parsed["arrays"]["point"])

        mapping = {1: 300.0, 2: 310.0, 3: 330.5, 4: 350.0}
        model.set_thermal_load(ALPHA, T_REF, mapping)
        text = render_vtu(model)
        parsed = read_arrays(text)
        point = parsed["arrays"]["point"]
        self.assertIn("temperature_K", point)
        self.assertIn("delta_temperature_K", point)
        self.assertEqual(point["temperature_K"]["type"], "Float64")
        self.assertEqual(point["delta_temperature_K"]["type"], "Float64")
        self.assertEqual(point["temperature_K"]["raw"],
                         [300.0, 310.0, 330.5, 350.0])
        expected = [
            float(Fraction(value) - Fraction(T_REF))
            for value in (300.0, 310.0, 330.5, 350.0)
        ]
        self.assertEqual(point["delta_temperature_K"]["raw"], expected)
        # Le modèle sans chargement reste strictement identique.
        model.clear_thermal_load()
        self.assertEqual(render_vtu(model), without)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thermal.vtu"
            model.set_thermal_load(ALPHA, T_REF, 320.0)
            write_vtu(model, path)
            self.assertIn('Name="temperature_K"',
                          path.read_text(encoding="utf-8"))

    def test_vtu_rejects_delta_overflow_even_if_validation_bypassed(self):
        model = square(thickness_m=0.25)
        model.set_thermal_load(ALPHA, T_REF, 320.0)
        model.thermal_load = ThermalLoad(
            ALPHA, -1e308,
            ((1, 1e308), (2, 320.0), (3, 320.0), (4, 320.0)))
        with mock.patch.object(model, "validate", lambda: model):
            with self.assertRaisesRegex(VtuError, "débordement|T_ref"):
                render_vtu(model)

    def test_exact_f64_max_plus_one_overflow_refused_in_model_and_vtu(self):
        for ref, temp in ((-1.0, sys.float_info.max),
                          (1.0, -sys.float_info.max)):
            with self.subTest(ref=ref, temp=temp):
                model = square(thickness_m=0.25)
                with self.assertRaisesRegex(ModelError, "débordement"):
                    model.set_thermal_load(ALPHA, ref, temp)
                self.assertIsNone(model.thermal_load)
                model.thermal_load = ThermalLoad(
                    ALPHA, ref, tuple((i, temp) for i in range(1, 5)))
                with mock.patch.object(model, "validate", lambda: model):
                    with self.assertRaisesRegex(VtuError, "débordement"):
                        render_vtu(model)


class ThermalEditProvenanceTests(unittest.TestCase):
    def test_edit_operations_and_clear_restore_version(self):
        model = square(thickness_m=0.25)
        base = model.to_json()
        edited = apply_operations(model, [
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF, "temperatures": 350.0},
        ])
        expected = EditorModel.loads(base)
        expected.set_thermal_load(ALPHA, T_REF, 350.0)
        self.assertEqual(edited.to_dict(), expected.to_dict())
        self.assertEqual(edited.to_dict()["version"], 6)
        self.assertEqual(model.to_json(), base)

        edited = apply_operations(model, [
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "temperatures_K": {"1": 300.0, "2": 310.0,
                                "3": 320.0, "4": 330.0}},
        ])
        expected = EditorModel.loads(base)
        expected.set_thermal_load(
            ALPHA, T_REF, {1: 300.0, 2: 310.0, 3: 320.0, 4: 330.0})
        self.assertEqual(edited.to_dict(), expected.to_dict())
        edited = apply_operations(edited, [
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "nodal_temperatures_K": [[1, 300.0], [2, 310.0],
                                      [3, 320.0], [4, 330.0]]},
        ])
        self.assertEqual(edited.to_dict(), expected.to_dict())
        cleared = apply_operations(edited, [{"op": "clear_thermal_load"}])
        self.assertIsNone(cleared.thermal_load)
        self.assertEqual(cleared.to_json(), base)

    def test_edit_rejects_invalid_thermal_operations_atomically(self):
        model = square(thickness_m=0.25)
        model.set_thermal_load(ALPHA, T_REF, 320.0)
        base = model.to_json()
        huge = 10 ** 5000
        bad_ops = (
            {"op": "set_thermal_load", "alpha_per_K": True,
             "reference_temperature_K": T_REF, "temperatures": 320.0},
            {"op": "set_thermal_load", "alpha_per_K": math.nan,
             "reference_temperature_K": T_REF, "temperatures": 320.0},
            {"op": "set_thermal_load", "alpha_per_K": math.inf,
             "reference_temperature_K": T_REF, "temperatures": 320.0},
            {"op": "set_thermal_load", "alpha_per_K": huge,
             "reference_temperature_K": T_REF, "temperatures": 320.0},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF, "temperatures": -math.inf},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": -1e308, "temperatures": 1e308},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "temperatures": {"1": 320.0}},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "temperatures": {"1": 320.0, "2": 321.0, "3": 322.0, "5": 323.0}},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "temperatures": {"01": 320.0, "2": 321.0, "3": 322.0, "4": 323.0}},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF, "temperatures": 320.0,
             "extra": 1},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF,
             "temperatures": 320.0, "temperatures_K": 320.0},
            {"op": "set_thermal_load", "alpha_per_K": ALPHA,
             "reference_temperature_K": T_REF, "temperatures": True},
            {"op": "clear_thermal_load", "extra": 1},
        )
        for operation in bad_ops:
            with self.subTest(operation=operation):
                with self.assertRaises(editor_edit.EditError):
                    apply_operations(model, [operation])
                self.assertEqual(model.to_json(), base)
        self.assertIs(editor_model.ThermalLoad, ThermalLoad)

    def test_provenance_reports_thermal_difference(self):
        first = square(thickness_m=0.25)
        second = EditorModel.loads(first.to_json())
        self.assertEqual(provenance._differences(first, second),
                         "données canoniques")
        first.set_thermal_load(ALPHA, T_REF, 350.0)
        self.assertIn("thermique",
                      provenance._differences(first, second))
        second.set_thermal_load(ALPHA, T_REF, 340.0)
        self.assertIn("thermique",
                      provenance._differences(first, second))
        second.set_thermal_load(ALPHA, T_REF, 350.0)
        self.assertEqual(provenance._differences(first, second),
                         "données canoniques")
        second.set_thermal_load(ALPHA + 1e-9, T_REF, 350.0)
        self.assertIn("thermique",
                      provenance._differences(first, second))


def parse_plane_output(text):
    nodes, elements = [], []
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == "node":
            nodes.append({
                "id": int(fields[1]),
                "x": float(fields[2]), "y": float(fields[3]),
                "ux": float(fields[4]), "uy": float(fields[5]),
                "rx": float(fields[6]), "ry": float(fields[7]),
            })
        elif fields and fields[0] == "element":
            elements.append({
                "id": int(fields[1]),
                "sxx": float(fields[2]), "syy": float(fields[3]),
                "sxy": float(fields[4]), "vm": float(fields[5]),
            })
    if not nodes or not elements:
        raise AssertionError("sortie plane illisible")
    return nodes, elements


@unittest.skipUnless(
    REAL_ENABLED and BINARY.exists(),
    "tests réels Blood plane désactivés : définir CATORY_EDITOR_REAL_TESTS=1 "
    "et construire plane/build/plane")
class RealThermalPlaneTests(unittest.TestCase):
    def run_plane(self, model):
        model.validate_ready_for_solve()
        text = model.to_plane_text()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.txt"
            path.write_text(text, encoding="ascii")
            proc = subprocess.run(
                [str(BINARY), str(path)], capture_output=True, text=True,
                timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return parse_plane_output(proc.stdout)

    def test_free_uniform_expansion_exact_displacement_and_zero_stress(self):
        model = square(thickness_m=0.25)
        delta_t = 50.0
        model.set_thermal_load(ALPHA, T_REF, T_REF + delta_t)
        model.fix(1, "x", 0.0)
        model.fix(1, "y", 0.0)
        model.fix(2, "y", 0.0)
        nodes, elements = self.run_plane(model)
        strain = ALPHA * delta_t
        by_id = {node["id"]: node for node in nodes}
        for node in model.nodes:
            row = by_id[node.id]
            self.assertAlmostEqual(row["ux"], strain * node.x_m, delta=1e-12)
            self.assertAlmostEqual(row["uy"], strain * node.y_m, delta=1e-12)
            self.assertAlmostEqual(row["rx"], 0.0, delta=1e-5)
            self.assertAlmostEqual(row["ry"], 0.0, delta=1e-5)
        for element in elements:
            for field in ("sxx", "syy", "sxy", "vm"):
                self.assertAlmostEqual(element[field], 0.0, delta=1e-2)

    def test_uniaxial_restraint_gives_minus_e_alpha_delta_t(self):
        model = square(thickness_m=0.25)
        delta_t = 50.0
        model.set_thermal_load(ALPHA, T_REF, T_REF + delta_t)
        for node in model.nodes:
            model.fix(node.id, "x", 0.0)
        model.fix(1, "y", 0.0)
        nodes, elements = self.run_plane(model)
        expected_sxx = -E * ALPHA * delta_t
        expected_uy = (1.0 + NU) * ALPHA * delta_t
        by_id = {node["id"]: node for node in nodes}
        for node in model.nodes:
            row = by_id[node.id]
            self.assertAlmostEqual(row["ux"], 0.0, delta=1e-12)
            self.assertAlmostEqual(row["uy"], expected_uy * node.y_m,
                                   delta=1e-12)
        for element in elements:
            self.assertAlmostEqual(element["sxx"], expected_sxx,
                                   delta=abs(expected_sxx) * 1e-7)
            self.assertAlmostEqual(element["syy"], 0.0, delta=1e-2)
            self.assertAlmostEqual(element["sxy"], 0.0, delta=1e-2)


if __name__ == "__main__":
    unittest.main()
