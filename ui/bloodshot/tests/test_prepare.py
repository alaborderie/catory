import contextlib
import hashlib
import io
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from ui import examples
from ui.bloodshot import prepare
from ui.glb.glb import decode_glb, decode_static_glb

ROOT = Path(__file__).resolve().parents[3]
BSDIR = ROOT / "ui/bloodshot"
NAMES = ("historique", "ba421d3", "e3d01d9")


def inputs(spec):
    solid = spec["solid"]
    return [f"{solid['dir']}/{n}" for n in (*solid["sha256"], "proof.json")] + [spec["at2"]["path"]]


def present(name):
    return all((ROOT / p).is_file() for p in inputs(prepare.load_spec(name)))


def publication_files():
    # Même filet hors dépôt Git (archive) : parcours hors dossiers ignorés par .gitignore.
    ignored = {line.strip().rstrip("/") for line in (BSDIR / ".gitignore").read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.lstrip().startswith(("#", "!"))}
    files = []
    for directory, dirnames, filenames in os.walk(BSDIR):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored)
        for filename in sorted(filenames):
            files.append((Path(directory) / filename).relative_to(BSDIR).as_posix())
    return sorted(files)


def clone(spec, tmp):
    for path in inputs(spec):
        (Path(tmp) / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, Path(tmp) / path)
SAMPLE = "CATORY 1\nNODES 3\n0 0\n1000 0\n0 200\nCELLS 1\n0 1 2\nFRAMES 1\nFRAME 75 0.5\n0 0 0.1\n75 0 0.1\n0 -2 0.1\nEND\n"


class ParseTests(unittest.TestCase):
    def test_valid(self):
        nodes, cells, frames = prepare.parse_at2(SAMPLE)
        self.assertEqual((len(nodes), cells, frames[0][:2]), (3, [[0, 1, 2]], (75.0, 0.5)))

    def test_rejects_bad_input(self):
        for bad in (SAMPLE.replace("END\n", ""), SAMPLE.replace("0 1 2", "0 1 3"),
                    SAMPLE.replace("75 0 0.1", "75 0 1.5"), SAMPLE.replace("75 0.5", "75 nan"), ""):
            with self.subTest(bad=bad[-40:]), self.assertRaises(prepare.InputError):
                prepare.parse_at2(bad)

    def test_colour_scale(self):
        self.assertAlmostEqual(prepare.colour(0, 1)[2], prepare.linear(84))
        self.assertAlmostEqual(prepare.colour(1, 1)[0], prepare.linear(253))
        with self.assertRaises(prepare.InputError):
            prepare.colour(1.1, 1)

    def test_legend_faces_camera(self):
        right, up = prepare.screen_axes()
        back = prepare.BACK
        for axis in (right, up):
            self.assertAlmostEqual(math.hypot(*axis), 1.0)
            self.assertAlmostEqual(sum(a * b for a, b in zip(axis, back)), 0.0)


class RepositoryTests(unittest.TestCase):
    def test_dataset_is_explicit(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prepare.main([])

    def test_manifest_context_matches_example(self):
        for name in NAMES:
            m = prepare.load_spec(name)["at2"]["material"]
            self.assertEqual(
                (m["young_pa"], m["poisson"], m["thickness_m"], (m["gc_j_m2"], m["length_m"], m["eta"])),
                (examples.DAMAGE_YOUNG, examples.DAMAGE_POISSON, examples.DAMAGE_THICKNESS, examples.DAMAGE_LAW))

    def test_publication_files_are_explicit(self):
        files = publication_files()
        self.assertIn("scripts/setup.sh", files)
        self.assertIn("prepare.py", files)

    def test_publication_filter(self):
        if not (ROOT / "tools/publish.py").is_file():
            self.skipTest("test privé ignoré : tools/publish.py absent")
        from tools import publish
        for name in publication_files():
            with self.subTest(file=name):
                publish.scan(name, (BSDIR / name).read_text(encoding="utf-8"))


class RealStateTests(unittest.TestCase):
    """Campagnes réelles disponibles ; une campagne absente est signalée, jamais substituée."""

    @classmethod
    def setUpClass(cls):
        cls.built = {}

    def require(self, name):
        if not present(name):
            self.skipTest(f"campagne absente : {name} (voir README)")
        if name not in self.built:
            self.built[name] = prepare.build(prepare.load_spec(name))
        return self.built[name]

    def steps(self, name):
        return self.require(name)[1].split("STEP\n")[1:]

    def test_reproducible_without_picking_up_other_files(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                spec = prepare.load_spec(name)
                built = self.require(name)
                with tempfile.TemporaryDirectory() as tmp:
                    clone(spec, tmp)
                    first = prepare.build(spec, Path(tmp))
                    decoy = "ba421d3" if name != "ba421d3" else "historique"
                    extra = Path(tmp) / prepare.load_spec(decoy)["at2"]["path"]
                    extra.parent.mkdir(parents=True, exist_ok=True)
                    extra.write_text(SAMPLE)
                    self.assertEqual(prepare.build(spec, Path(tmp))[:2], first[:2])
                self.assertEqual(first[:2], built[:2])

    def test_altered_input_rejected(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                self.require(name)
                spec = prepare.load_spec(name)
                for victim in (spec["at2"]["path"], spec["solid"]["dir"] + "/solid-tension-state-050.glb"):
                    with self.subTest(campagne=name, victim=victim), tempfile.TemporaryDirectory() as tmp:
                        clone(spec, tmp)
                        target = Path(tmp) / victim
                        data = bytearray(target.read_bytes())
                        data[-2] ^= 1
                        target.write_bytes(bytes(data))
                        with self.assertRaises(prepare.InputError):
                            prepare.build(spec, Path(tmp))

    def test_every_state_shows_its_provenance(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                spec = prepare.load_spec(name)
                built = self.require(name)
                steps = self.steps(name)
                self.assertEqual(len(steps), 7)
                for index, step in enumerate(steps):
                    kind = spec["solid"] if index < 3 else spec["at2"]
                    self.assertIn(f"Provenance [{name}] : {kind['label']}. SHA-256 ", step)
                self.assertEqual(built[1].count("\nC ") + built[1].startswith("C "), 1)

    def test_at2_context_units_and_french(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                steps = self.steps(name)
                for step in steps[3:]:
                    for text in ("E = 1000 Pa", "épaisseur 100 mm", "Gc = 1e-5 J/m²", " mN ", "endommagement d",
                                 "O (0 ; 0)"):
                        self.assertIn(text, step)
                    self.assertNotIn("damage", step)
                self.assertIn("force : 1,999 mN", steps[4])

    def test_scene_keeps_exact_geometry(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                spec = prepare.load_spec(name)
                built = self.require(name)
                document, _, decoded = decode_glb(built[0])
                positions = {n["name"]: decoded[document["meshes"][n["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
                             for n in document["nodes"]}
                for tag in ("025", "050", "100"):
                    source = decode_static_glb(
                        (ROOT / spec["solid"]["dir"] / f"solid-tension-state-{tag}.glb").read_bytes())
                    expected = [tuple(source["positions"][v]) for t in source["triangles"] for v in t]
                    self.assertEqual([tuple(p) for p in positions[f"solid:{tag}"]], expected)
                nodes, cells, frames = prepare.parse_at2((ROOT / spec["at2"]["path"]).read_text())
                for n, (_, _, values) in enumerate(frames):
                    expected = [((nodes[v][0] + 100 * values[v][0] / 1000) / 1000,
                                 (nodes[v][1] + 100 * values[v][1] / 1000) / 1000, 0.0) for c in cells for v in c]
                    for got, want in zip(positions[f"at2:{n}"], expected, strict=True):
                        for a, b in zip(got, want):
                            self.assertAlmostEqual(a, b, delta=1e-7)

    def test_values_match_sources(self):
        for name in NAMES:
            with self.subTest(campagne=name):
                manifest = self.require(name)[2]
                _, _, frames = prepare.parse_at2((ROOT / prepare.load_spec(name)["at2"]["path"]).read_text())
                self.assertEqual([s["force_n"] for s in manifest["steps"] if "force_n" in s], [f[1] for f in frames])
                self.assertEqual(manifest["scene_sha256"], hashlib.sha256(self.require(name)[0]).hexdigest())
                for step in manifest["steps"][:3]:
                    ux_mm = step["stress_mpa"] * 1e6 / 210e9 * 1000
                    self.assertAlmostEqual(step["u_max_mm"], math.hypot(ux_mm, 0.03 * ux_mm, 0.03 * ux_mm), 4)


if __name__ == "__main__":
    unittest.main()
