"""Check solver lookup without running any of the empty marker files."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catory import BinaryNotFoundError, bar, engine, reinforced


SOLVERS = ("bar", "contact", "damage", "dynamics", "finite_strain",
           "plane", "plastic", "reinforced", "solid", "thermal")


def locate(name, binary=None):
    if name == "bar":
        return bar.find_binary(binary=binary)
    if name == "reinforced":
        return reinforced.find_binary(binary=binary)
    return engine.find_binary(name, binary=binary)


def solver_dir(root, name):
    return root if name == "bar" else root / name


def marker(path, mode=0o700):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(mode)
    return path


def imported_from(root, name, folder="python"):
    module = bar if name == "bar" else engine
    filename = root / folder / "catory" / Path(module.__file__).name
    return mock.patch.object(module, "__file__", str(filename))


class BinaryLookup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        env = mock.patch.dict(os.environ, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def assert_lookup_error(self, name, binary=None, origin=None):
        with self.assertRaises(BinaryNotFoundError) as caught:
            locate(name, binary)
        message = str(caught.exception)
        for token in (f"{name} solver", "binary=", "CATORY_" + name.upper(), "CATORY_HOME"):
            self.assertIn(token, message)
        if origin:
            self.assertIn(f"(from {origin})", message)

    def test_source_layout_and_matching_source_file(self):
        for name in SOLVERS:
            for folder in ("site-packages", "python"):
                for marked in (False, True):
                    root = self.root / name / folder / str(marked)
                    solver = solver_dir(root, name)
                    target = marker(solver / "build" / name)
                    if marked:
                        marker(solver / "src" / "main.blood", 0o600)
                    with self.subTest(name=name, folder=folder, source=marked), \
                            imported_from(root, name, folder):
                        if folder == "python" and marked:
                            self.assertEqual(locate(name), target)
                        else:
                            self.assert_lookup_error(name)

    def checkout(self, name):
        root = self.root / name / "checkout"
        solver = solver_dir(root, name)
        marker(solver / "src" / "main.blood", 0o600)
        return root, marker(solver / "build" / name)

    def test_priority(self):
        home = self.root / "home"
        for name in SOLVERS:
            root, source = self.checkout(name)
            target = marker(solver_dir(home, name) / "build" / name)
            override = marker(self.root / "override" / name)
            explicit = marker(self.root / "argument" / name)
            with self.subTest(name=name), imported_from(root, name), mock.patch.dict(os.environ):
                self.assertEqual(locate(name), source)
                os.environ["CATORY_HOME"] = str(home)
                self.assertEqual(locate(name), target)
                os.environ["CATORY_" + name.upper()] = str(override)
                self.assertEqual(locate(name), override)
                self.assertEqual(locate(name, explicit), explicit)

    def test_invalid_settings_never_fall_back(self):
        home = self.root / "home"
        for name in SOLVERS:
            root, source = self.checkout(name)
            marker(solver_dir(home, name) / "build" / name)
            variable = "CATORY_" + name.upper()
            override = marker(self.root / "override" / name)
            for problem in ("missing", "non-executable", "directory"):
                bad_home = self.root / problem
                bad = solver_dir(bad_home, name) / "build" / name
                if problem == "non-executable":
                    marker(bad, 0o600)
                elif problem == "directory":
                    bad.mkdir(parents=True, exist_ok=True)
                with self.subTest(name=name, problem=problem), imported_from(root, name), \
                        mock.patch.dict(os.environ):
                    self.assertEqual(locate(name), source)
                    os.environ["CATORY_HOME"] = str(bad_home)
                    self.assert_lookup_error(name, origin="CATORY_HOME")
                    os.environ["CATORY_HOME"] = str(home)
                    os.environ[variable] = str(bad)
                    self.assert_lookup_error(name, origin=variable)
                    self.assertEqual(locate(name, override), override)
                    os.environ[variable] = str(override)
                    self.assert_lookup_error(name, binary=bad, origin="binary argument")

    def test_symlink_and_empty_binary(self):
        for name in SOLVERS:
            root, _ = self.checkout(name)
            target = marker(self.root / "symlink-target" / name)
            link = self.root / "symlink" / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
            with self.subTest(name=name), imported_from(root, name):
                self.assertEqual(locate(name, link), link)
                with self.assertRaises(BinaryNotFoundError):
                    locate(name, "")
