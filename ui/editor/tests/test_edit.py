"""Édition par lots en SI et parcours CLI de la série bimatière."""

import csv
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ui.editor import EditorModel, OutputError, import_gmsh, run  # noqa: E402
from ui.editor import model as editor_model  # noqa: E402
from ui.editor.tests.test_solve import REAL_ENABLED  # noqa: E402

EXAMPLES = REPO_ROOT / "ui" / "editor" / "examples"
MESH = EXAMPLES / "series_bimaterial.msh"
FIX_X = dict(op="fix_group", group="support", axis="x", value_m=0.)
FIX_Y = dict(op="fix", node=1, axis="y", value_m=0.)
PRESSURE = dict(op="add_pressure", name="p", group="loaded",
                pressure_Pa=21e6, unit="Pa")
MATERIAL = dict(op="assign_material", group="west", E_Pa=70e9, nu=0.1)


def batch(*operations):
    return dict(format="catory-editor-edits", version=1, operations=operations)


class SeriesCLI(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = self.root / "base.json"
        self.cli("import", MESH, "--unit", "mm", "--E", "210e9", "--nu", "0.3",
                 "--thickness", "0.01", "--model", self.base)

    def cli(self, *args, code=0):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = run.main(list(map(str, args)))
        error = stderr.getvalue()
        self.assertEqual(status, code, error)
        self.assertEqual(stdout.getvalue(), "")
        if code == 0:
            self.assertEqual(error, "")
        elif code == 1:
            self.assertTrue(error.startswith("erreur : "), error)
            self.assertNotIn("échec inattendu", error)
        else:
            self.assertTrue(error)
        return error

    def edit_example(self, role):
        model = self.root / f"model-{role}.json"
        plane = self.root / f"model-{role}.plane.txt"
        self.cli("edit", self.base, "--ops", EXAMPLES / f"series_ops_{role}.json",
                 "--out", model, "--plane", plane)
        return model, plane


class EditCommandTests(SeriesCLI):
    def setUp(self):
        super().setUp()
        self.ops = self.root / "ops.json"
        self.out = self.root / "out.json"
        self.plane = self.root / "out.plane.txt"
        self.ops.write_text(json.dumps(batch(FIX_X, FIX_Y, PRESSURE)), encoding="utf-8")

    def test_examples_match_python_api_byte_for_byte(self):
        for role, group in (("a", "west"), ("b", "east")):
            with self.subTest(role=role):
                model, plane = self.edit_example(role)
                expected = import_gmsh(MESH, unit="mm", E_Pa=210e9, nu=0.3,
                                       thickness_m=0.01)
                expected.fix_group("support", "x", 0.)
                expected.fix(1, "y", 0.)
                expected.add_pressure("p", "loaded", 21e6)
                expected.assign_material(group, 70e9, 0.1)
                self.assertEqual(json.loads(model.read_bytes())["version"], 3)
                self.assertEqual(model.read_bytes(), expected.to_json().encode("utf-8"))
                self.assertEqual(plane.read_bytes(), expected.to_plane_text().encode("ascii"))

    def edit(self, source, version, expected, *operations):
        self.ops.write_text(json.dumps(batch(*operations)), encoding="utf-8")
        target = self.root / ("next.json" if source == self.out else "out.json")
        before = source.read_bytes()
        self.cli("edit", source, "--ops", self.ops, "--out", target)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(json.loads(target.read_bytes())["version"], version)
        self.assertEqual(target.read_bytes(), expected.to_json().encode("utf-8"))
        return target

    def test_v1_groups_constraints_and_fixed_loads(self):
        expected = EditorModel.load(self.base)
        expected.set_material(80e9, 0.2)
        expected.set_thickness(0.02)
        expected.add_node_group("tips", [3, 6])
        expected.add_edge_group("edge", [(3, 6)])
        expected.add_cell_group("patch", [1, 2])
        expected.rename_group("patch", "zone")
        expected.fix_group("support", "x", 0.)
        expected.fix(1, "y", 0.)
        expected.force(2, "x", 12.)
        expected.force(2, "y", 13.)
        expected.force_group("tips", "y", 40., mode="total_uniform")
        expected.pressure_group("edge", 1e6)
        first = self.edit(
            self.base, 1, expected,
            dict(op="set_material", E_Pa=80e9, nu=0.2),
            dict(op="set_thickness", thickness_m=0.02),
            dict(op="add_node_group", name="tips", nodes=[3, 6]),
            dict(op="add_edge_group", name="edge", edges=[[3, 6]]),
            dict(op="add_cell_group", name="patch", cells=[1, 2]),
            dict(op="rename_group", old_name="patch", new_name="zone"),
            FIX_X, FIX_Y,
            dict(op="force", node=2, axis="x", value_N=12.),
            dict(op="force", node=2, axis="y", value_N=13.),
            dict(op="force_group", group="tips", axis="y", value_N=40.,
                 mode="total_uniform"),
            dict(op="pressure_group", group="edge", pressure_Pa=1e6, unit="Pa"))

        expected.remove_fix(1, "y")
        expected.clear_group_fixes("support", axis="x")
        expected.remove_force(0)
        expected.clear_node_forces(2, axis="y")
        expected.clear_group_forces("tips", axis="y")
        expected.remove_group("zone")
        self.edit(first, 1, expected,
                  dict(op="remove_fix", node=1, axis="y"),
                  dict(op="clear_group_fixes", group="support", axis="x"),
                  dict(op="remove_force", index=0),
                  dict(op="clear_node_forces", node=2, axis="y"),
                  dict(op="clear_group_forces", group="tips", axis="y"),
                  dict(op="remove_group", name="zone"))

    def test_v2_pressure_update_and_removal(self):
        expected = EditorModel.load(self.base)
        expected.add_pressure("p", "loaded", 21e6)
        first = self.edit(self.base, 2, expected, PRESSURE)
        expected.set_pressure("p", 8e6, group="support")
        second = self.edit(first, 2, expected, dict(
            op="set_pressure", name="p", group="support", pressure_Pa=8e6, unit="Pa"))
        expected.remove_pressure("p")
        last = self.edit(second, 1, expected, dict(op="remove_pressure", name="p"))
        self.assertEqual(last.read_bytes(), self.base.read_bytes())

    def test_v3_material_replacement_and_return_to_v2_or_v1(self):
        for pressure in (False, True):
            with self.subTest(pressure=pressure):
                expected = EditorModel.load(self.base)
                operations = []
                if pressure:
                    expected.add_pressure("p", "loaded", 21e6)
                    operations.append(PRESSURE)
                original = expected.to_json()
                expected.assign_material("west", 70e9, 0.1)
                first = self.edit(self.base, 3, expected, *operations, MATERIAL)
                expected.assign_material("west", 100e9, 0.2)
                second = self.edit(first, 3, expected, dict(MATERIAL, E_Pa=100e9, nu=0.2))
                expected.remove_material("west")
                last = self.edit(second, 2 if pressure else 1, expected,
                                 dict(op="remove_material", group="west"))
                self.assertEqual(last.read_bytes(), original.encode("utf-8"))

    def refuse(self, source, ops, out, plane):
        paths = (self.base, self.ops, self.out, self.plane, source, ops, out, plane)
        before = {path: path.read_bytes() for path in paths if path.is_file()}
        error = self.cli("edit", source, "--ops", ops, "--out", out,
                         "--plane", plane, code=1)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data, str(path))
        return error

    def reject_batch(self, raw):
        self.ops.write_text(raw, encoding="utf-8")
        self.out.write_bytes(b"ancien JSON\r\n\xff")
        self.plane.write_bytes(b"ancien plane\x00\n")
        return self.refuse(self.base, self.ops, self.out, self.plane)

    def test_late_error_keeps_both_outputs(self):
        for bad in (dict(PRESSURE, group="absent"), dict(MATERIAL, nu=0.5)):
            with self.subTest(operation=bad):
                error = self.reject_batch(json.dumps(batch(FIX_X, FIX_Y, bad)))
                self.assertIn("opération 3", error)

    def test_invalid_operation(self):
        for bad in (dict(FIX_Y, node=True), dict(FIX_Y, value_m=False),
                    dict(MATERIAL, E_Pa=True), dict(MATERIAL, nu=False),
                    dict(PRESSURE, pressure_Pa=False),
                    dict(op="force", node=2, axis="x", value_N=True),
                    dict(op="add_node_group", name="bad", nodes=[True]),
                    dict(op="__import__"), dict(op="eval"), {},
                    dict(op="fix", node=1, axis="y"), dict(FIX_Y, extra=0)):
            with self.subTest(operation=bad):
                error = self.reject_batch(json.dumps(batch(FIX_X, bad)))
                self.assertIn("opération 2", error)

    def test_invalid_document(self):
        valid = batch(FIX_X, FIX_Y, PRESSURE)
        raw = json.dumps(valid)
        for invalid in (
                raw.replace('"version": 1', '"version": 1, "version": 1'),
                raw.replace('"node": 1', '"node": 1, "node": 1'),
                *(json.dumps(dict(valid, version=v)) for v in (True, 1.0, 2)),
                json.dumps(dict(valid, format="catory-editor")),
                json.dumps(dict(valid, extra=1)),
                json.dumps(dict(valid, operations={})), json.dumps(batch()),
                json.dumps({k: v for k, v in valid.items() if k != "operations"}),
                *(raw.replace('21000000.0', token)
                  for token in ("NaN", "Infinity", "-Infinity", "1e999"))):
            with self.subTest(document=invalid):
                self.reject_batch(invalid)

    def test_path_collisions(self):
        self.out.write_bytes(b"old model")
        self.plane.write_bytes(b"old plane")
        paths = [self.base, self.ops, self.out, self.plane]
        for i, j in ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)):
            for kind in ("direct", "relative", "symlink", "hardlink"):
                with self.subTest(source=i, target=j, kind=kind):
                    args = paths.copy()
                    alias = self.root / f"alias-{i}-{j}-{kind}"
                    if kind == "direct":
                        alias = paths[i]
                    elif kind == "relative":
                        alias = Path(os.path.relpath(paths[i]))
                    elif kind == "symlink":
                        alias.symlink_to(paths[i])
                    else:
                        os.link(paths[i], alias)
                    args[j] = alias
                    stderr = self.refuse(*args)
                    self.assertIn("collision", stderr.lower())

    def test_heavy_lock_target_refused_across_writers(self):
        # Verrou factice temporaire uniquement (ne jamais toucher /tmp/catory-heavy.lock).
        fake_lock = self.root / "fake-heavy.lock"
        symlink_lock = self.root / "lock-symlink"
        symlink_lock.symlink_to(fake_lock)
        hardlink_lock = self.root / "lock-hardlink"
        model = EditorModel.load(self.base)
        with mock.patch.object(editor_model, "HEAVY_LOCK_PATH", fake_lock):
            # 1) Verrou factice absent : chemin canonique et symlink refusés.
            for target in (fake_lock, symlink_lock):
                with self.subTest(state="absent", target=target.name):
                    stderr = self.cli("edit", self.base, "--ops", self.ops,
                                      "--out", target, code=1)
                    self.assertIn("collision", stderr.lower())
                    stderr = self.cli("import", MESH, "--unit", "mm",
                                      "--E", "210e9", "--nu", "0.3",
                                      "--thickness", "0.01", "--model", target,
                                      code=1)
                    self.assertIn("collision", stderr.lower())
                    stderr = self.cli("export", self.base, target, code=1)
                    self.assertIn("collision", stderr.lower())
                    with self.assertRaisesRegex(OutputError, "collision"):
                        model.save(target)
                    with self.assertRaisesRegex(OutputError, "collision"):
                        model.write_plane(target)
            self.assertFalse(fake_lock.exists())

            # 2) Verrou factice présent : chemin direct, symlink et hardlink refusés.
            fake_lock.write_bytes(b"lock-sentinel")
            os.link(fake_lock, hardlink_lock)
            for target in (fake_lock, symlink_lock, hardlink_lock):
                with self.subTest(state="present", target=target.name):
                    stderr = self.cli("edit", self.base, "--ops", self.ops,
                                      "--out", self.out, "--plane", target, code=1)
                    self.assertIn("collision", stderr.lower())
                    with self.assertRaisesRegex(OutputError, "collision"):
                        model.save(target)
                    with self.assertRaisesRegex(OutputError, "collision"):
                        model.write_plane(target)
            self.assertEqual(fake_lock.read_bytes(), b"lock-sentinel")
            self.assertFalse(self.out.exists())

    def test_second_replace_failure_restores_targets_without_debris(self):
        out_dir = self.root / "atomic-fail"
        out_dir.mkdir()
        out_json = out_dir / "model.json"
        out_plane = out_dir / "model.plane.txt"
        old_json = b"\x00old-binary-json\xff\n"
        old_plane = b"\x01old-binary-plane\xfe\n"
        out_json.write_bytes(old_json)
        out_plane.write_bytes(old_plane)
        real_replace = editor_model.os.replace
        calls = []

        def fail_second_replace(src, dst):
            calls.append(Path(dst))
            if Path(dst) == out_plane and len(calls) == 2:
                raise OSError("panne simulée au second remplacement")
            return real_replace(src, dst)

        with mock.patch.object(editor_model.os, "replace",
                               side_effect=fail_second_replace):
            stderr = self.cli("edit", self.base, "--ops", self.ops,
                              "--out", out_json, "--plane", out_plane, code=1)
        self.assertIn("écriture atomique impossible", stderr)
        self.assertEqual(out_json.read_bytes(), old_json)
        self.assertEqual(out_plane.read_bytes(), old_plane)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()),
                         ["model.json", "model.plane.txt"])

    def test_directory_targets(self):
        self.out.write_bytes(b"old model")
        self.plane.write_bytes(b"old plane")
        self.refuse(self.base, self.ops, self.root, self.plane)
        self.refuse(self.base, self.ops, self.out, self.root)

    def test_usage(self):
        valid = ("--ops", self.ops, "--out", self.out)
        for args in ((), ("--ops", self.ops), ("--out", self.out),
                     (*valid, "--plane"), (*valid, "--unknown", "x"),
                     (*valid, "--ops", self.ops), (*valid, "--out", self.out),
                     (*valid, "--plane", self.plane, "--plane", self.plane)):
            with self.subTest(args=args):
                self.cli("edit", self.base, *args, code=2)
                self.assertFalse(self.out.exists())
                self.assertFalse(self.plane.exists())


@unittest.skipUnless(REAL_ENABLED, "CATORY_EDITOR_REAL_TESTS requis")
class RealEditWorkflowTests(SeriesCLI):
    def test_series_from_import_to_mechanical_comparison(self):
        a, _ = self.edit_example("a")
        b, _ = self.edit_example("b")
        ra, rb = self.root / "result-a.txt", self.root / "result-b.txt"
        ba, bb = self.root / "bundle-a.json", self.root / "bundle-b.json"
        self.cli("solve", a, "1", ra, "--bundle", ba, "--role", "A")
        self.cli("solve", b, "1", rb, "--bundle", bb, "--role", "B")
        comparison = self.root / "delta.csv"
        pair = ("verify-ab", "--model-a", a, "--factor-a", "1", "--bundle-a", ba,
                "--result-a", ra, "--model-b", b, "--factor-b", "1", "--bundle-b", bb,
                "--check-mechanics")
        self.cli(*pair, "--result-b", rb, "--comparison", comparison)
        with comparison.open(encoding="ascii", newline="") as stream:
            rows = list(csv.DictReader(stream))
        values = {(r["entity"], int(r["id"]), r["field"], r["unit"]):
                  tuple(float(r[k]) for k in ("a", "b", "delta_b_minus_a"))
                  for r in rows}
        self.assertEqual(len(values), len(rows))

        def check(entity, index, field, unit, expected, tolerance):
            key = entity, index, field, unit
            with self.subTest(key=key):
                for actual, target in zip(values[key], expected):
                    self.assertAlmostEqual(actual, target, delta=tolerance)

        for node in (2, 5):
            check("node", node, "ux", "m", (-150e-6, -50e-6, 100e-6), 1e-11)
        for node in (3, 6):
            check("node", node, "ux", "m", (-200e-6, -200e-6, 0.), 1e-11)
        for node in (4, 5, 6):
            check("node", node, "uy", "m", (6e-6, 6e-6, 0.), 1e-11)
        for node in (1, 4):
            check("node", node, "rx", "N", (21e3, 21e3, 0.), 0.01)
        for cell in range(1, 5):
            check("cell", cell, "sxx", "Pa", (-21e6, -21e6, 0.), 1.0)

        # Le témoin doit passer le contrôle de provenance seul.
        from ui.editor.provenance import compute_binding_sha256

        crossed = self.root / "crossed.json"
        data = json.loads(bb.read_bytes())
        result_a = json.loads(ba.read_bytes())
        for field in ("result_v1", "result_sha256"):
            data[field] = result_a[field]
        data["binding_sha256"] = compute_binding_sha256(
            "B", (1.).hex(), data["model_sha256"], data["result_sha256"])
        crossed.write_text(json.dumps(data), encoding="utf-8")
        verify = ("verify-bundle", "--model", b, "--factor", "1",
                  "--bundle", crossed, "--role", "B", "--result", ra)
        self.cli(*verify)
        self.assertIn("mécanique échouée", self.cli(*verify, "--check-mechanics", code=1))
