"""Export SVG de conformité et commande validate, sans solveur."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

EDITOR = Path(__file__).resolve().parents[1]
if str(EDITOR.parents[1]) not in sys.path:
    sys.path.insert(0, str(EDITOR.parents[1]))

from ui.editor import (  # noqa: E402
    MAX_SVG_BYTES, EditorModel, ElasticMaterial, Node, OutputError, Triangle,
    check_interface_conformity, import_gmsh, render_conformity_svg,
    write_conformity_svg,
)
from ui.editor import model as model_mod, run  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"
CONTACT = ((0, 0), (2, 0), (0, 2), (0, 0), (-2, -1), (-1, -2))
TEE = ((10, 0), (14, 4), (10, 4), (12, 2), (13, 0), (14, 1))
CRACK = ((20, 0), (22, 0), (20, 2), (20, 0), (22, 0), (20, -2))


def mesh(points, cells=None):
    if cells is None:
        cells = [(i, i + 1, i + 2) for i in range(1, len(points), 3)]
    return EditorModel(
        [Node(i, float(x), float(y)) for i, (x, y) in enumerate(points, 1)],
        [Triangle(i, *ids) for i, ids in enumerate(cells, 1)],
        ElasticMaterial(210e9, 0.3), 0.01,
    )


def example(name="traction_strip.msh"):
    return import_gmsh(EDITOR / "examples" / name, unit="mm",
                       E_Pa=210e9, nu=0.3, thickness_m=0.01)


def vertices(polygon):
    values = list(map(float, polygon.attrib["points"].replace(",", " ").split()))
    return [(values[i], values[i + 1]) for i in range(0, len(values), 2)]


class ConformitySvgTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.source = self.folder / "model.json"
        self.output = self.folder / "diagnostic.svg"
        self.fake_lock = self.folder / "fake.lock"
        lock = patch.object(model_mod, "HEAVY_LOCK_PATH", self.fake_lock)
        lock.start()
        self.addCleanup(lock.stop)

    def parse_svg(self, svg, model):
        self.assertLessEqual(len(svg.encode("utf-8")), MAX_SVG_BYTES)
        self.assertNotIn("\r", svg)
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, SVG + "svg")
        for key, value in (("width", "1120"), ("height", "720"),
                           ("viewBox", "0 0 1120 720")):
            self.assertEqual(root.get(key), value)
        # Le namespace SVG lui-même contient « http: ».
        self.assertNotRegex(svg.replace('xmlns="http://www.w3.org/2000/svg"', ''),
                            r"(?i)(?:https?|file|data):|xlink:href")
        for element in root.iter():
            self.assertNotIn(element.tag.split("}")[-1].lower(), ("script", "image"))
            for name, value in element.attrib.items():
                self.assertFalse(name.split("}")[-1].lower().startswith("on"), name)
                self.assertNotRegex(value, r"(?i)(?:https?|file|data):")
        groups = {}
        for name in ("axes", "mesh", "issues", "callouts", "legend"):
            matches = root.findall(f".//{SVG}g[@id='{name}']")
            self.assertEqual(len(matches), 1, name)
            groups[name] = matches[0]
        polygons = root.findall(f".//{SVG}polygon[@data-cell]")
        self.assertEqual(polygons, groups["mesh"].findall(f".//{SVG}polygon[@data-cell]"))
        self.assertCountEqual([int(p.get("data-cell")) for p in polygons],
                              [t.id for t in model.triangles])
        return root, groups

    def test_gmsh_examples_and_escaped_title(self):
        title = 'Essai <g id="intrus">&"'
        for name in ("cantilever_2d.msh", "traction_strip.msh", "series_bimaterial.msh"):
            with self.subTest(name=name):
                model = example(name)
                before = model.to_json()
                svg = render_conformity_svg(model, title=title)
                self.assertEqual(model.to_json(), before)
                root, groups = self.parse_svg(svg, model)
                text = " ".join(root.itertext())
                self.assertIn(title, text)
                self.assertRegex(text, r"0 écart|Conforme")
                for label in ("x (m)", "y (m)"):
                    self.assertIn(label, text)
                self.assertFalse(groups["issues"].findall(".//*[@data-kind]"))

    def test_three_families_and_writers(self):
        model = mesh(CONTACT + TEE + CRACK)
        before = model.to_json()
        expected = check_interface_conformity(model)
        svg = render_conformity_svg(model)
        _, groups = self.parse_svg(svg, model)
        markers = groups["issues"].findall(".//*[@data-kind]")
        self.assertEqual({m.get("data-kind") for m in markers},
                         {"coincident_nodes", "hanging_node", "collinear_edges"})

        def shapes(kind, tag):
            return [item for m in markers if m.get("data-kind") == kind
                    for item in m.iter(SVG + tag)]

        diamonds = shapes("coincident_nodes", "polygon")
        self.assertTrue(diamonds)
        for diamond in diamonds:
            points = vertices(diamond)
            self.assertEqual(len(set(points)), 4)
            for axis in (0, 1):
                coords = sorted(p[axis] for p in points)
                self.assertLess(coords[0], coords[1])
                self.assertEqual(coords[1], coords[2])
                self.assertLess(coords[2], coords[3])
        self.assertTrue(shapes("hanging_node", "circle"))
        self.assertGreaterEqual(len(shapes("hanging_node", "line")), 2)
        self.assertTrue(any(line.get("stroke-dasharray")
                            for line in shapes("collinear_edges", "line")))
        legend = " ".join(groups["legend"].itertext())
        for issue in expected:
            for identifier in issue.nodes + issue.cells:
                self.assertRegex(legend, rf"(?<!\d){identifier}(?!\d)")
        for writer in (write_conformity_svg, EditorModel.write_conformity_svg):
            with self.subTest(writer=writer):
                self.output.write_bytes(b"ancien")
                issues = writer(model, self.output, title="Diagnostic été")
                self.assertEqual(issues, tuple(expected))
                content = self.output.read_bytes().decode("utf-8")
                root, _ = self.parse_svg(content, model)
                self.assertIn("Diagnostic été", " ".join(root.itertext()))
                self.assertEqual(model.to_json(), before)

    def test_isotropic_projection_and_y_up(self):
        for width, height in ((10, 2), (2, 10)):
            for offset in (0, 2**20):
                for scale in (1, 1e-4, 1e3):
                    with self.subTest(width=width, height=height, offset=offset, scale=scale):
                        points = [(offset + scale*x, offset + scale*y)
                                  for x, y in ((0, 0), (width, 0), (width, height), (0, height))]
                        model = mesh(points, [(1, 2, 3), (1, 3, 4)])
                        _, groups = self.parse_svg(render_conformity_svg(model), model)
                        cells = {int(p.get("data-cell")): vertices(p)
                                 for p in groups["mesh"].iter(SVG + "polygon")
                                 if "data-cell" in p.attrib}
                        xs, ys = zip(*(cells[1] + cells[2]))
                        ratio = (max(xs) - min(xs)) / (max(ys) - min(ys))
                        self.assertAlmostEqual(ratio, width / height, delta=1e-2)
                        # Les deux sommets de la base basse ont le plus grand py.
                        self.assertCountEqual([y for _, y in cells[1]],
                                              [max(ys), max(ys), min(ys)])
                        self.assertCountEqual([y for _, y in cells[2]],
                                              [min(ys), min(ys), max(ys)])

    def test_callout_limit(self):
        model = mesh([(x + 6*i, y) for i in range(30) for x, y in CONTACT])
        self.assertEqual(len(check_interface_conformity(model)), 30)
        root, groups = self.parse_svg(render_conformity_svg(model), model)
        badges = ["".join(t.itertext()).strip()
                  for t in groups["callouts"].iter(SVG + "text")]
        self.assertEqual(len([s for s in badges if "autres" not in s]), 24)
        self.assertIn("+6 autres", " ".join(root.itertext()))

    def test_large_translation_tiny_overlap_scales_and_budget(self):
        # Grande translation (+2**30) : graduations X et Y distinctes.
        sx, sy = float(2**30), float(2**30) + 100.0
        shifted = mesh(
            ((sx, sy), (sx + 10.0, sy), (sx, sy + 4.0), (sx + 10.0, sy + 4.0)),
            ((1, 2, 3), (2, 4, 3)),
        )
        _, groups = self.parse_svg(render_conformity_svg(shifted), shifted)
        tick_texts = [t.text for t in groups["axes"].findall(f".//{SVG}text")
                      if t.text and "m" not in t.text]
        self.assertEqual(len(set(tick_texts)), len(tick_texts))
        self.assertGreaterEqual(len(tick_texts), 4)

        # Recouvrement colinéaire microscopique (1e-20 m sur emprise 1 m) :
        # le segment tiret-point et ses traits perpendiculaires restent visibles.
        tiny = mesh((
            (0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
            (0.0, 0.0), (1e-20, 0.0), (0.0, -1e-20),
        ))
        _, tiny_groups = self.parse_svg(render_conformity_svg(tiny), tiny)
        coll = [g for g in tiny_groups["issues"]
                if g.attrib.get("data-kind") == "collinear_edges"]
        self.assertEqual(len(coll), 1)
        lines = coll[0].findall(f"{SVG}line")
        self.assertEqual(len(lines), 3)
        x1, y1, x2, y2 = (float(lines[0].attrib[k]) for k in ("x1", "y1", "x2", "y2"))
        self.assertGreaterEqual(math.hypot(x2 - x1, y2 - y1), 13.0)

        # Échelles 1e-6 et 1e6 + refus dépassement budget MAX_SVG_BYTES.
        for scale in (1e-6, 1e6):
            scaled = mesh(((0.0, 0.0), (2.0 * scale, 0.0), (0.0, scale)))
            self.parse_svg(render_conformity_svg(scaled), scaled)
        from ui.editor import conformity_svg
        with patch.object(conformity_svg, "MAX_SVG_BYTES", 200):
            with self.assertRaises(OutputError):
                render_conformity_svg(example())

    def cli(self, *args, code=0):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = run.main(["validate", *map(str, args)])
        error = stderr.getvalue()
        self.assertEqual(status, code, error)
        self.assertEqual(stdout.getvalue(), "")
        if code:
            self.assertTrue(error)
            self.assertNotIn("échec inattendu", error)
        else:
            self.assertEqual(error, "")
        return error

    def test_validate_svg_with_and_without_check(self):
        for model in (example(), mesh(CONTACT)):
            original = model.to_json().encode("utf-8")
            self.source.write_bytes(original)
            issues = check_interface_conformity(model)
            for args in (("--svg", self.output),
                         ("--check-conformity", "--svg", self.output),
                         ("--svg", self.output, "--check-conformity")):
                with self.subTest(args=args, issues=len(issues)):
                    self.output.unlink(missing_ok=True)
                    failed = bool(issues) and "--check-conformity" in args
                    error = self.cli(self.source, *args, code=int(failed))
                    if failed:
                        self.assertIn(issues[0].message, error)
                    self.assertEqual(self.source.read_bytes(), original)
                    _, groups = self.parse_svg(self.output.read_bytes().decode("utf-8"), model)
                    self.assertEqual(bool(groups["issues"].findall(".//*[@data-kind]")),
                                     bool(issues))

    def test_failed_atomic_replace_preserves_previous_svg(self):
        original = example().to_json().encode("utf-8")
        self.source.write_bytes(original)
        self.output.write_bytes(b"ancien")
        with patch.object(model_mod.os, "replace", side_effect=OSError("refus simulé")):
            self.cli(self.source, "--svg", self.output, code=1)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(self.output.read_bytes(), b"ancien")
        self.assertEqual(set(self.folder.iterdir()), {self.source, self.output})

    def test_refuse_collisions_directory_and_lock(self):
        original = example().to_json().encode("utf-8")
        self.source.write_bytes(original)
        alias = self.folder / "alias.svg"
        alias.symlink_to(self.source.name)
        directory = self.folder / "directory"
        directory.mkdir()
        self.fake_lock.write_bytes(b"verrou")
        entries = set(self.folder.iterdir())
        for path in (self.source, directory / ".." / self.source.name, alias,
                     directory, self.fake_lock):
            with self.subTest(path=path):
                self.cli(self.source, "--svg", path, code=1)
                self.assertEqual(self.source.read_bytes(), original)
                self.assertTrue(alias.is_symlink())
                self.assertEqual(alias.readlink(), Path(self.source.name))
                self.assertEqual(list(directory.iterdir()), [])
                self.assertEqual(self.fake_lock.read_bytes(), b"verrou")
                self.assertEqual(set(self.folder.iterdir()), entries)
        self.fake_lock.unlink()
        self.cli(self.source, "--svg", self.fake_lock, code=1)
        self.assertFalse(self.fake_lock.exists())

    def test_invalid_json_and_usage_leave_outputs_untouched(self):
        other = self.folder / "other.svg"
        valid = example().to_json().encode("utf-8")
        for existing in (False, True):
            if existing:
                self.output.write_bytes(b"ancien")
            for data, args, code in (
                (b"{", (self.source, "--svg", self.output), 1),
                (valid, (self.source, "--svg"), 2),
                (valid, (self.source, "--svg", self.output, "--svg", other), 2),
                (valid, (self.source, "--svg", self.output, "--unknown"), 2),
                (valid, ("--svg", self.output), 2),
                (valid, ("--model.json", "--svg", self.output), 2),
            ):
                with self.subTest(existing=existing, args=args):
                    self.source.write_bytes(data)
                    before = {p: p.read_bytes() for p in self.folder.iterdir()}
                    self.cli(*args, code=code)
                    self.assertEqual({p: p.read_bytes() for p in self.folder.iterdir()}, before)

    def test_zero_issue_label_and_large_offset_ticks_have_no_duplicates(self):
        base = float(2**52)
        shifted = mesh(((base, 0.0), (base + 1.0, 0.0), (base, 1.0)))
        svg = render_conformity_svg(shifted)
        self.assertIn("0 écart d'interface détecté", svg)
        self.assertNotIn("Conforme", svg)
        root = ET.fromstring(svg)
        x_labels = [el.text for el in root.findall(f".//{SVG}g[@id='axes']/{SVG}text[@y='631']")]
        self.assertEqual(len(x_labels), len(set(x_labels)))
