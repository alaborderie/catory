"""Check the public source inventory and reproduce the wheel offline."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
GUIDES = {
    "AT2.md", "BAR.md", "BUCKLING.md", "CONTACT.md", "DAMAGE.md",
    "DYNAMICS.md", "ELEMENTS.md", "FINITE_STRAIN.md", "HARMONIC.md",
    "MAZARS.md", "MODAL.md", "POLYGON.md", "README.md", "REINFORCED.md",
    "ROBIN.md", "SCENARIOS.md", "STRESS.md", "STRUCTURES.md",
    "THERMOELASTIC_SOLID.md", "TRANSIENT.md",
}
MODULES = {
    "catory/__init__.py",
    "catory/_check.py",
    "catory/_linear_balance.py",
    "catory/_polygon_holes.py",
    "catory/_reinforced_pilot.py",
    "catory/_solid_plastic.py",
    "catory/_sparse_tie.py",
    "catory/_thermal_balance.py",
    "catory/_transient_balance.py",
    "catory/bar.py",
    "catory/buckling2d.py",
    "catory/buckling3d.py",
    "catory/buckling_h8.py",
    "catory/buckling_q4.py",
    "catory/buckling_q8.py",
    "catory/buckling_t10.py",
    "catory/buckling_t6.py",
    "catory/chain.py",
    "catory/contact.py",
    "catory/damage.py",
    "catory/dynamics.py",
    "catory/dynamics2d.py",
    "catory/dynamics3d.py",
    "catory/dynamics_q4_h8.py",
    "catory/dynamics_quadratic.py",
    "catory/engine.py",
    "catory/errors.py",
    "catory/finite_strain.py",
    "catory/frame2d.py",
    "catory/frame3d.py",
    "catory/frame_buckling.py",
    "catory/frame_buckling3d.py",
    "catory/frame_dynamics.py",
    "catory/frame_harmonic.py",
    "catory/frame_modal.py",
    "catory/frame_modal3d.py",
    "catory/gmsh.py",
    "catory/gmsh_elements.py",
    "catory/h8.py",
    "catory/harmonic.py",
    "catory/harmonic_q4_h8.py",
    "catory/harmonic_quadratic.py",
    "catory/material.py",
    "catory/materials.py",
    "catory/mesh.py",
    "catory/mesh_refine.py",
    "catory/modal.py",
    "catory/modal3d.py",
    "catory/modal_h8.py",
    "catory/modal_q4.py",
    "catory/modal_q8.py",
    "catory/modal_t10.py",
    "catory/modal_t6.py",
    "catory/models.py",
    "catory/plastic.py",
    "catory/polygon.py",
    "catory/q4.py",
    "catory/q8.py",
    "catory/quality.py",
    "catory/quality_elements.py",
    "catory/reinforced.py",
    "catory/results.py",
    "catory/sections.py",
    "catory/stress.py",
    "catory/t10.py",
    "catory/t6.py",
    "catory/thermal_h8.py",
    "catory/thermal_q4.py",
    "catory/thermal_q8.py",
    "catory/thermal_t10.py",
    "catory/thermal_t6.py",
    "catory/truss.py",
    "catory/truss_buckling.py",
    "catory/truss_dynamics.py",
    "catory/truss_modal.py",
}


def files(pattern):
    return {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.glob(pattern)
        if path.is_file()
    }


class TestDistributionManifest(unittest.TestCase):
    def test_public_sources(self):
        self.assertTrue((ROOT / "pyproject.toml").is_file())
        self.assertEqual(files("*.md"), GUIDES)
        self.assertEqual(files("catory/*.py"), MODULES)
        for pattern, count in (
            ("examples/*.py", 31),
            ("tests/data/*.msh", 5),
        ):
            with self.subTest(pattern=pattern):
                self.assertEqual(len(files(pattern)), count)

    def test_explicit_includes(self):
        guides = GUIDES - {"README.md"}
        expected = guides | files("examples/*.py") | files("tests/data/*.msh")
        lines = (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
        seen = set()
        for number, line in enumerate(lines, 1):
            with self.subTest(line=number):
                self.assertRegex(line, r"^include [a-zA-Z0-9_/]+\.[a-z]+$")
                name = line.removeprefix("include ")
                self.assertNotIn(name, seen)
                self.assertIn(name, expected)
                path = ROOT / name
                self.assertTrue(path.resolve().is_relative_to(ROOT), name)
                self.assertTrue(path.is_file(), name)
                seen.add(name)
        self.assertEqual(seen, expected)


BUILD = """
import os
import sys

os.umask(0o022)

def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("Network access during distribution build")

sys.addaudithook(offline)
from setuptools import build_meta

build = {"sdist": build_meta.build_sdist, "wheel": build_meta.build_wheel}
build[sys.argv[1]](sys.argv[2])
"""


class TestDistributionRecipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from importlib.metadata import version
            found = tuple(int(part) for part in version("setuptools").split(".")[:2])
        except (ImportError, ValueError):
            found = (0, 0)
        if found < (70, 1):
            raise unittest.SkipTest("distribution recipe needs setuptools>=70.1")

    def build(self, source, output, kind):
        output.mkdir()
        env = {
            "PATH": os.defpath,
            "HOME": str(output.parent),
            "TMPDIR": str(output.parent),
            "LC_ALL": "C.UTF-8",
            "SOURCE_DATE_EPOCH": "1704067200",
            "PIP_NO_INDEX": "1",
            "UV_OFFLINE": "1",
        }
        result = subprocess.run(
            [sys.executable, "-IB", "-c", BUILD, kind, str(output)],
            cwd=source,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        artifacts = list(output.iterdir())
        self.assertEqual(len(artifacts), 1, artifacts)
        return artifacts[0]

    def check_sdist(self, archive, destination, modules):
        expected = (
            {"pyproject.toml", "MANIFEST.in"}
            | GUIDES
            | modules
            | files("examples/*.py")
            | files("tests/data/*.msh")
            | files("tests/test_*.py")
        )
        generated = {
            "PKG-INFO",
            "setup.cfg",
            "catory.egg-info/PKG-INFO",
            "catory.egg-info/SOURCES.txt",
            "catory.egg-info/dependency_links.txt",
            "catory.egg-info/top_level.txt",
        }
        self.assertTrue(archive.name.endswith(".tar.gz"))
        root = archive.name.removesuffix(".tar.gz")
        allowed = {f"{root}/{name}" for name in expected | generated}
        directories = {
            str(parent)
            for name in allowed
            for parent in PurePosixPath(name).parents
            if str(parent) != "."
        }
        with tarfile.open(archive, "r:gz") as tar:
            # Validate every path and reject links before legacy extraction.
            seen = set()
            for entry in tar:
                self.assertNotIn(entry.name, seen)
                seen.add(entry.name)
                if entry.isdir():
                    self.assertIn(entry.name, directories)
                else:
                    self.assertTrue(entry.isfile(), entry.name)
                    self.assertIn(entry.name, allowed)
            for name in sorted(expected):
                member = f"{root}/{name}"
                self.assertIn(member, seen)
                with tar.extractfile(member) as stream:
                    self.assertEqual(stream.read(), (ROOT / name).read_bytes(), name)
            if hasattr(tarfile, "data_filter"):
                tar.extractall(destination, filter="data")
            else:
                tar.extractall(destination)
        return destination / root

    def check_wheels(self, direct, rebuilt, modules):
        self.assertEqual(direct.suffix, ".whl")
        self.assertEqual(direct.name, rebuilt.name)
        self.assertTrue(direct.name.endswith("-py3-none-any.whl"))
        metadata = {
            f"catory-0.1.0.dist-info/{name}"
            for name in ("METADATA", "WHEEL", "top_level.txt", "RECORD")
        }
        with zipfile.ZipFile(direct) as first, zipfile.ZipFile(rebuilt) as second:
            self.assertCountEqual(first.namelist(), modules | metadata)
            self.assertEqual(first.namelist(), second.namelist())
            for name in first.namelist():
                data = first.read(name)
                self.assertEqual(data, second.read(name), name)
                if name in modules:
                    self.assertEqual(data, (ROOT / name).read_bytes(), name)
        original = direct.read_bytes()
        reproduced = rebuilt.read_bytes()
        self.assertEqual(
            hashlib.sha256(original).hexdigest(),
            hashlib.sha256(reproduced).hexdigest(),
        )
        self.assertEqual(original, reproduced)

    def test_rebuild_from_sdist(self):
        modules = files("catory/*.py")
        self.assertEqual(modules, MODULES)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            source = shutil.copytree(
                ROOT,
                work / "source",
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "*.egg-info", "dist", "build",
                ),
            )
            # Keep each build independent of the other's generated metadata.
            clean = shutil.copytree(source, work / "direct")
            direct = self.build(clean, work / "wheel", "wheel")
            archive = self.build(source, work / "sdist", "sdist")
            project = self.check_sdist(archive, work / "extracted", modules)
            rebuilt = self.build(project, work / "rebuilt", "wheel")
            self.check_wheels(direct, rebuilt, modules)


if __name__ == "__main__":
    unittest.main()
