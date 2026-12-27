"""python3 -m unittest discover -s article -v   (depuis la racine du dépôt)"""

import json
import re
import shutil
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402

VOID = {"meta", "br", "line", "img", "input", "hr"}
DIGITS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
# Noms qui contiennent un chiffre sans être un résultat.
NAMES = r"T3|T4|LE1|[123]D|L²|x86-64|arm64|Cast3M|binary64|x = 0"


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.stack, self.ids, self.hrefs, self.data, self.prose, self.svgs = [], [], [], [], [], []
        self.errors, self.marks, self.current = [], [], None
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "a":
            self.hrefs.append(a.get("href", ""))
        if tag == "svg":
            self.svgs.append({"attrs": a, "children": set()})
        if tag in ("title", "desc") and any(t == "svg" for t, _ in self.stack):
            self.svgs[-1]["children"].add(tag)
        if "data-y" in a:
            self.marks.append(float(a["data-y"]))
        if tag == "data":
            self.current = {**a, "text": ""}
            self.data.append(self.current)
        if "src" in a:
            self.errors.append(f"ressource externe : {a['src']}")
        if tag not in VOID:
            self.stack.append((tag, a.get("class", "")))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1][0] != tag:
            self.errors.append(f"balise mal fermée : {tag}")
            return
        self.stack.pop()
        if tag == "data":
            self.current = None

    def handle_data(self, text):
        if self.current is not None:
            self.current["text"] += text
        elif not any(t in ("data", "code", "pre", "svg", "style") or c in ("eq", "ref") for t, c in self.stack):
            self.prose.append(text)


def resolve(key, path):
    node = json.loads((ROOT / build.SOURCES[key][0]).read_text(encoding="utf-8"))
    for part in path.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def shown(text):
    """Valeur affichée et demi-unité de son dernier chiffre."""
    text = text.replace("\u202f", "").replace(",", ".")
    mantissa, _, exponent = text.partition("·10")
    scale = 10.0 ** int(exponent.translate(DIGITS)) if exponent else 1.0
    decimals = len(mantissa.partition(".")[2])
    return float(mantissa) * scale, 0.5 * 10.0 ** -decimals * scale


class Article(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = build.render()
        cls.page = Page(cls.text)

    def test_committed_page_is_current_and_deterministic(self):
        self.assertEqual(self.text, build.render())
        self.assertEqual(self.text, build.OUT.read_text(encoding="utf-8"),
                         "relancer : python3 -I article/build.py")

    def test_every_number_matches_its_source(self):
        self.assertGreater(len(self.page.data), 300)
        for item in self.page.data:
            key, path, op = item["data-s"], item["data-p"], item.get("data-op") or ""
            with self.subTest(source=key, path=path, shown=item["text"]):
                if op == "lit":
                    self.assertIn(item["value"], (ROOT / build.SOURCES[key][0]).read_text(encoding="utf-8"))
                    self.assertEqual(item["text"], item["value"].replace(".", ","))
                    continue
                if op == "str":
                    self.assertEqual(str(resolve(key, path))[:len(item["text"])], item["text"])
                    continue
                first, _, second = path.partition("|")
                value = resolve(key, first)
                if op == "ratio":
                    value /= resolve(key, second)
                value = {"mib": value / 2 ** 20, "pct": value * 100, "ns": value / 1e9, "mega": value / 1e6}.get(op, value)
                self.assertEqual(float(item["value"]), value)
                number, half = shown(item["text"])
                self.assertLessEqual(abs(number - value), half * 1.000001)

    def test_no_number_is_typed_by_hand(self):
        for chunk in self.page.prose:
            left = re.sub(NAMES, "", chunk)
            self.assertIsNone(re.search(r"\d", left), chunk.strip())

    def test_html_is_well_formed_offline_and_printable(self):
        self.assertEqual(self.page.errors, [])
        self.assertEqual(self.page.stack, [])
        self.assertEqual(len(self.page.ids), len(set(self.page.ids)))
        for href in self.page.hrefs:
            self.assertTrue(href.startswith("#") and href[1:] in self.page.ids, href)
        for forbidden in ("<script", "<link", "@import", "url(", "<iframe"):
            self.assertNotIn(forbidden, self.text)
        self.assertIn("@media print", self.text)
        self.assertIn('<html lang="fr">', self.text)

    def test_charts_are_accessible_and_backed_by_tables(self):
        self.assertGreater(len(self.page.svgs), 5)
        for svg in self.page.svgs:
            self.assertEqual(svg["attrs"].get("role"), "img")
            self.assertEqual(svg["children"], {"title", "desc"})
            for label in svg["attrs"]["aria-labelledby"].split():
                self.assertIn(label, self.page.ids)
        tabled = {float(i["value"]) for i in self.page.data if i.get("data-op") not in ("str", "lit")}
        self.assertEqual([y for y in self.page.marks if y not in tabled], [])

    def test_nothing_private(self):
        for pattern in (r"/(?:home|Users|root)/", r"\.t3\b", r"\.claude", r"\.agents",
                        r"[\w.+-]+@[\w-]+\.\w+", r"cast3m_data"):
            self.assertIsNone(re.search(pattern, self.text), pattern)


class Update(unittest.TestCase):
    """Régénération des résultats et ajout d'un cas public, sur une copie des sources."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        entries = json.loads((ROOT / build.CASES).read_text(encoding="utf-8"))
        paths = [v[0] for k, v in build.SOURCES.items() if not k.startswith("public")]
        paths.extend(c["result"]["file"] for c in entries if c.get("result"))
        for path in paths:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, self.root / path)

    def edit(self, key, change):
        path = self.root / build.SOURCES[key][0]
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_a_new_measurement_reaches_the_page(self):
        self.edit("s3d", lambda d: d["stages"][-1]["runs"][0].update(peak_rss_MiB=4321.0))
        self.assertIn("4\u202f321</data>", build.render(self.root))

    def refused(self, key, change, message="ne soutiennent plus"):
        path = self.root / build.SOURCES[key][0]
        original = path.read_bytes()
        self.edit(key, change)
        with self.assertRaisesRegex(SystemExit, message):
            build.render(self.root)
        path.write_bytes(original)

    def test_the_untouched_copy_builds(self):
        self.assertEqual(build.render(self.root), build.OUT.read_text(encoding="utf-8"))

    def test_a_result_that_contradicts_the_text_stops_the_build(self):
        self.refused("port", lambda d: d["cases"]["solid"].update(status="failed"))

    def test_invalid_cube_checks_stop_the_build(self):
        for key in ("reaction_exact", "reaction_recomputed", "force_balance", "moment_balance",
                    "volume", "load", "declared_residual"):
            with self.subTest(key=key):
                self.refused("s3d", lambda d: d["stages"][-1]["figures"].update({key: 1.0}))
        self.refused("s3d", lambda d: d["stages"][0]["figures"].update(declared_residual=1e-9))

    def test_cpu_ratio_follows_the_measured_medians(self):
        def double_cpu(data):
            config = data["levels"][0]["configurations"]["8"]
            for row in [config["median"], *config["samples"]]:
                row["cpu_s"] *= 2
        self.edit("t256", double_cpu)
        self.assertIn("4,11</data> fois", build.render(self.root))

    def test_changed_timing_overlap_stops_the_build(self):
        for low, high in ((47, 70), (47, 100)):
            with self.subTest(high=high):
                self.refused("t256", lambda d: d["levels"][0]["configurations"]["8"].update(
                    wall_min_max_s=[low, high]))

    def test_a_failed_bending_validation_stops_the_build(self):
        self.refused("bend", lambda d: d.update(passed=False))
        self.refused("bend", lambda d: d.update(failures=["order"]))
        self.refused("cmp", lambda d: d["cases"]["bending_solid"].update(failures=["order"]))

    def test_a_full_secondary_or_reaction_gap_to_the_oracle_stops_the_build(self):
        for field in ("primary", "secondary", "reaction"):
            for gap in (1.0, float("nan")):
                with self.subTest(field=field, gap=gap):
                    self.refused("cmp", lambda d: d["cases"]["lame_plane"]["levels"][0]["against_oracle"]
                                 .update({field: gap}))
        self.refused("c3m", lambda d: d["cases"]["lame_plane"]["levels"]["8"]["catory_against_cast3m"]
                     .update(secondary=float("nan")))

    def test_a_missing_cylinder_or_level_stops_the_build(self):
        for key in ("cmp", "c3m"):
            with self.subTest(key):
                self.refused(key, lambda d: d["cases"].pop("lame_plane"))
        self.refused("cmp", lambda d: d["cases"]["lame_plane"]["levels"].pop())
        self.refused("c3m", lambda d: d["cases"]["lame_plane"]["levels"].pop("32"))

    def test_campaigns_with_different_outputs_stop_the_build(self):
        self.refused("s3d", lambda d: d["stages"][-1]["runs"][0].update(output_sha256="0"))
        self.refused("s3d", lambda d: d["stages"][-1]["figures"].update(free_residual=1.0))

    def test_a_missing_result_stops_the_build(self):
        (self.root / build.SOURCES["s3d"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_a_failed_thermoelastic_measurement_stops_the_build(self):
        self.refused("thermo", lambda d: d.update(passed=False))
        self.refused("thermo", lambda d: d.update(failures=["controle"]))
        self.refused("thermo", lambda d: d["free"]["levels"][0]["cg"].update(
            displacement_error_scaled=1.0))
        self.refused("thermo", lambda d: d["uniform_summary"].update(
            max_stress_error_scaled=0.0))
        self.refused("thermo", lambda d: d["uniform_summary"].update(
            max_face_reaction_N=0.0))
        self.refused("thermo", lambda d: d["unit_checks"].update(
            max_reaction_gap_scaled=0.0))
        for value in (-1.0, 1.0):
            with self.subTest(value=value):
                self.refused("thermo", lambda d: d["free"]["levels"][0]["thermal"].update(
                    energy_imbalance_W=value))
                self.refused("thermo", lambda d: d["gradient"]["levels"][0]["thermal"].update(
                    energy_imbalance_W=value))

    def test_thermoelastic_gradient_orders_are_rechecked(self):
        self.refused("thermo", lambda d: d["gradient"]["levels"][-1].update(order_u=2.0))
        self.refused("thermo", lambda d: d["gradient"]["levels"][-1]["cg"].update(
            displacement_l2_relative=d["gradient"]["levels"][-2]["cg"]["displacement_l2_relative"]))

    def test_le1_cannot_hide_a_changed_stress_or_verdict(self):
        build.render(self.root)
        self.refused("public0", lambda d: d["levels"][-1].update(sigma_yy_D_Pa=0.0))
        self.refused("public0", lambda d: d.update(passed=True))

    def test_le1_recomputes_orders_even_when_errors_are_updated(self):
        build.render(self.root)

        def change_estimate(report):
            a, b, c = report["levels"][-3:]
            stress = b["sigma_yy_D_Pa"] + (b["sigma_yy_D_Pa"] - a["sigma_yy_D_Pa"]) / 4
            c["sigma_yy_D_Pa"] = stress
            c["error_vs_reference"] = stress / report["case"]["reference_sigma_yy_D_Pa"] - 1

        def change_corner(report):
            report["levels"][-1].update(sigma_yy_D_corner_cell_Pa=0.0,
                                        corner_cell_error_vs_reference=-1.0)

        for change in (change_estimate, change_corner):
            with self.subTest(change=change.__name__):
                self.refused("public0", change)

    def test_a_public_case_is_rendered_once_it_has_a_result(self):
        self.assertIn("critère initial de convergence d’ordre deux a échoué", build.render(self.root))
        self.edit("cases", lambda d: d[0].update(result=None))
        self.assertIn("Aucun résultat Catory enregistré", build.render(self.root))
        (self.root / "case.json").write_text(json.dumps(
            {"passed": True, "levels": [{"dofs": 90, "stress_Pa": 65808510.0}]}), encoding="utf-8")
        entry = {"file": "case.json", "command": "true", "require": {"passed": True}, "levels": "levels",
                 "columns": [{"label": "DDL", "path": "dofs", "format": "int"},
                             {"label": "σ (MPa)", "path": "stress_Pa", "format": "f1", "op": "mega"}]}
        self.edit("cases", lambda d: d[0].update(result=entry))
        page = build.render(self.root)
        self.assertIn(">65,8</data>", page)
        self.assertNotIn("Aucun résultat Catory enregistré", page)
        self.assertEqual(Page(page).errors, [])
        (self.root / "case.json").write_text(json.dumps({"passed": False, "levels": []}), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            build.render(self.root)


if __name__ == "__main__":
    unittest.main()
