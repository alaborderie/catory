"""Tests du contrôleur de dossiers de comparaison natif."""

import csv
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
NATIVE = SCRIPTS.parent
FIXTURES = NATIVE / "tests" / "fixtures"
HELPER = SCRIPTS / "compare_bundle.py"

_spec = importlib.util.spec_from_file_location("native_compare_bundle", HELPER)
bundle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bundle)


def _copy_fixture(name, destination):
    source = FIXTURES / name
    destination.mkdir(parents=True)
    for filename in bundle.BUNDLE_FILES:
        shutil.copyfile(source / filename, destination / filename)
    return destination


def _manifest(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(path, manifest):
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")


def _refresh_output(path, manifest, name):
    raw = (path / name).read_bytes()
    manifest["outputs"][name]["bytes"] = len(raw)
    manifest["outputs"][name]["sha256"] = hashlib.sha256(raw).hexdigest()
    _write_manifest(path, manifest)


def _run_cli(args):
    return subprocess.run(
        [sys.executable, str(HELPER), *args],
        capture_output=True, text=True, timeout=60)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-native-helper-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_real_fixture_bundles_validate(self):
        for name in ("elastic", "at2-200-150"):
            raw = bundle.validate_bundle(FIXTURES / name)
            self.assertEqual(sorted(raw), sorted(bundle.BUNDLE_FILES))
        proc = _run_cli(["validate", str(FIXTURES / "at2-200-150")])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertEqual(proc.stderr, "")

    def test_empty_manifest_and_corrupted_output_hashes_are_rejected(self):
        empty = _copy_fixture("elastic", self.temp / "empty-manifest")
        (empty / "manifest.json").write_text("{}\n", encoding="ascii")
        with self.assertRaises(bundle.ValidationError):
            bundle.validate_bundle(empty)

        for name in ("a.txt", "b.txt", "comparison.csv"):
            target = _copy_fixture("elastic", self.temp / f"bad-{name}")
            if name == "a.txt":
                raw = (target / name).read_bytes().replace(
                    b"20999.99999999923", b"20999.99999999924", 1)
                self.assertNotEqual(raw, (target / name).read_bytes())
                (target / name).write_bytes(raw)
            elif name == "b.txt":
                raw = (target / name).read_bytes().replace(
                    b"20999.99999999923", b"20999.99999999924", 1)
                self.assertNotEqual(raw, (target / name).read_bytes())
                (target / name).write_bytes(raw)
            else:
                manifest = _manifest(target)
                manifest["outputs"]["comparison.csv"]["sha256"] = "0" * 64
                _write_manifest(target, manifest)
            with self.assertRaises(bundle.ValidationError, msg=name):
                bundle.validate_bundle(target)

        target = _copy_fixture("elastic", self.temp / "bad-manifest-hash")
        manifest = _manifest(target)
        manifest["outputs"]["a.txt"]["sha256"] = "0" * 64
        _write_manifest(target, manifest)
        with self.assertRaises(bundle.ValidationError) as caught:
            bundle.validate_bundle(target)
        self.assertIn("empreinte sha256", str(caught.exception))

    def test_data_csv_incoherence_rejected_even_with_updated_manifest_hashes(self):
        target = _copy_fixture("at2-200-150", self.temp / "csv-incoherent")
        manifest = _manifest(target)
        csv_text = (target / "comparison.csv").read_text(encoding="ascii")
        rows = list(csv.reader(io.StringIO(csv_text)))
        header = rows[0]
        delta_index = header.index("delta_displacement_um")
        self.assertEqual(rows[1][delta_index], "-12.5")
        rows[1][delta_index] = "-12.4"
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerows(rows)
        (target / "comparison.csv").write_bytes(buffer.getvalue().encode("ascii"))
        _refresh_output(target, manifest, "comparison.csv")
        with self.assertRaises(bundle.ValidationError) as caught:
            bundle.validate_bundle(target)
        self.assertIn("incohérent", str(caught.exception))

    def test_data_change_with_updated_hashes_and_stale_csv_rejected(self):
        target = _copy_fixture("elastic", self.temp / "data-incoherent")
        manifest = _manifest(target)
        raw = (target / "a.txt").read_text(encoding="ascii")
        raw = raw.replace("FRAME 50.0 20999.99999999923",
                          "FRAME 50.0 21000.0", 1)
        (target / "a.txt").write_text(raw, encoding="ascii")
        _refresh_output(target, manifest, "a.txt")
        with self.assertRaises(bundle.ValidationError):
            bundle.validate_bundle(target)

    def test_manifest_contract_and_corruption_are_rejected(self):
        mutations = [
            ("schema_version", 2),
            ("format", "other"),
            ("units", {"displacement": "mm"}),
            ("summary", {"matched_frames": 99}),
        ]
        for index, (key, value) in enumerate(mutations):
            target = _copy_fixture("elastic", self.temp / f"manifest-{index}")
            manifest = _manifest(target)
            manifest[key] = value
            _write_manifest(target, manifest)
            with self.assertRaises(bundle.ValidationError, msg=key):
                bundle.validate_bundle(target)

        truncated = _copy_fixture("elastic", self.temp / "truncated")
        raw = (truncated / "a.txt").read_bytes()
        (truncated / "a.txt").write_bytes(raw[:-4])
        with self.assertRaises(bundle.ValidationError):
            bundle.validate_bundle(truncated)

        missing = _copy_fixture("elastic", self.temp / "missing")
        (missing / "b.txt").unlink()
        with self.assertRaises(bundle.ValidationError):
            bundle.validate_bundle(missing)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="catory-native-export-"))
        self.addCleanup(shutil.rmtree, self.temp, ignore_errors=True)

    def test_export_copies_exact_validated_bytes(self):
        source = FIXTURES / "at2-200-150"
        dest = self.temp / "copy"
        bundle.export_bundle(source, dest)
        self.assertEqual(sorted(p.name for p in dest.iterdir()),
                         sorted(bundle.BUNDLE_FILES))
        for name in bundle.BUNDLE_FILES:
            self.assertEqual((dest / name).read_bytes(),
                             (source / name).read_bytes())

    def test_export_refuses_existing_targets_without_modifying_them(self):
        source = FIXTURES / "elastic"
        for name in ("nonempty", "empty", "file", "broken"):
            target = self.temp / name
            if name == "nonempty":
                target.mkdir()
                (target / "keep.txt").write_text("INTACT\n", encoding="ascii")
            elif name == "empty":
                target.mkdir()
            elif name == "file":
                target.write_text("FICHIER\n", encoding="ascii")
            else:
                target.symlink_to(self.temp / "missing-target")
            with self.assertRaises(bundle.ExportError):
                bundle.export_bundle(source, target)
            leftovers = [p for p in self.temp.iterdir()
                         if p.name.startswith(f".{name}.")]
            self.assertEqual(leftovers, [])
        self.assertEqual((self.temp / "nonempty" / "keep.txt").read_text(),
                         "INTACT\n")
        self.assertEqual((self.temp / "file").read_text(), "FICHIER\n")
        self.assertEqual(list((self.temp / "empty").iterdir()), [])
        self.assertTrue((self.temp / "broken").is_symlink())

    def test_invalid_source_creates_nothing(self):
        source = _copy_fixture("elastic", self.temp / "bad-source")
        (source / "a.txt").write_text("corrompu\n", encoding="ascii")
        parent = self.temp / "absent-parent"
        dest = parent / "export"
        with self.assertRaises(bundle.ValidationError):
            bundle.export_bundle(source, dest)
        self.assertFalse(parent.exists())
        self.assertFalse(dest.exists())

    def test_interruption_during_write_cleans_staging(self):
        dest = self.temp / "interrupted-write"
        calls = {"n": 0}
        real_write = bundle._write_file

        def interrupting_write(path, data):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            return real_write(path, data)

        with mock.patch.object(bundle, "_write_file", side_effect=interrupting_write):
            with self.assertRaises(KeyboardInterrupt):
                bundle.export_bundle(FIXTURES / "elastic", dest)
        self.assertFalse(dest.exists())
        leftovers = [p for p in self.temp.iterdir()
                     if p.name.startswith(f".{dest.name}.")]
        self.assertEqual(leftovers, [])

    def test_interruption_during_publish_leaves_no_partial_directory(self):
        dest = self.temp / "interrupted-publish"
        with mock.patch.object(
                bundle, "_publish_noreplace", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                bundle.export_bundle(FIXTURES / "elastic", dest)
        self.assertFalse(dest.exists())
        leftovers = [p for p in self.temp.iterdir()
                     if p.name.startswith(f".{dest.name}.")]
        self.assertEqual(leftovers, [])

    def test_cli_exit_codes_and_errors(self):
        dest = self.temp / "dest"
        proc = _run_cli(["export", str(FIXTURES / "elastic"), str(dest)])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        again = _run_cli(["export", str(FIXTURES / "elastic"), str(dest)])
        self.assertEqual(again.returncode, 1)
        self.assertTrue(again.stderr.startswith("erreur : "))
        self.assertEqual(again.stdout, "")
        usage = _run_cli(["inconnu"])
        self.assertEqual(usage.returncode, 2)
        self.assertIn("usage", usage.stderr)


if __name__ == "__main__":
    unittest.main()
