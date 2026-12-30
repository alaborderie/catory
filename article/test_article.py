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
NAMES = r"T3|T4|LE1|J2|[123]D|L²|x86-64|arm64|Cast3M|binary64|x = 0"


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


def set_force_imbalance(data):
    data["max_abs_force_imbalance_N"] = 1e-4
    data["residuals"]["max_abs_force_imbalance_N"] = 1e-4


H8_CHANGES = [
    lambda d: d.update(level="h-0.0125"),
    lambda d: d.update(solver="cg"),
    lambda d: d.update(input_sha256="0" * 64),
    lambda d: d.update(input_sha256="a" * 64),
    lambda d: d.update(solver_sha256="0" * 64),
    lambda d: d.update(solver_sha256="x"),
    lambda d: d.update(
        solver_sha256="fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b"),
    lambda d: d.update(
        solver_sha256="3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab"),
    lambda d: d.update(timeout_s=1500),
    lambda d: d.update(timeout_s=2000),
    lambda d: d.update(wall_s=1500.0),
    lambda d: d.update(wall_s=90000.0),
    lambda d: d.update(virtual_memory_limit_KiB=1),
    lambda d: d.update(fractions_exact_frozen_grid=False),
    lambda d: d["fractions"].pop(),
    lambda d: d.update(final_travel_m=1e-5),
    lambda d: d.update(model_roundtrip_exact=False),
    lambda d: d.update(strict_at2_parser_and_final_balance="FAIL"),
    lambda d: d.update(mesh_refinement_validate_case="FAIL"),
    lambda d: d.update(irreversible_node_by_node=False),
    lambda d: d.update(max_negative_damage_change=1.0),
    lambda d: d.update(max_tensile_pad_N=1.0),
    lambda d: d.update(min_pad_gap_m=-1.0),
    lambda d: d.update(max_damage=0.9),
    lambda d: d.update(final_damage_max=0.9),
    lambda d: d["per_step"].pop(),
    lambda d: d["per_step"][0].update(step=2),
    lambda d: d["per_step"][0].update(fraction=0.6),
    lambda d: d["per_step"][0].update(work_gap_J=0.0),
    lambda d: d["per_step"][0].update(gap_rel_stored=0.0),
    lambda d: d["per_step"][0].update(mechanical_residual=2e-10),
    lambda d: d["per_step"][0].update(damage_residual=2e-9),
    lambda d: d["per_step"][1].update(max_damage=0.0),
    lambda d: d.update(max_mechanical_residual=2e-10),
    lambda d: d.update(max_damage_residual=2e-9),
    lambda d: d["peak"].update(force_N=2400.0),
    lambda d: d["peak"].update(fraction=0.95),
    lambda d: d["peak"].update(sample=17),
    lambda d: d["peak"].update(travel_m=1e-5),
    lambda d: d["peak"].update(at_boundary=True),
    lambda d: d["peak"].update(cmod_m=1e-5),
    lambda d: d["peak"].update(max_damage=0.5),
    lambda d: d["final"].update(fraction=0.95),
    lambda d: d["final"].update(force_N=1000.0),
    lambda d: d["final"].update(cmod_m=1e-5),
    lambda d: d["final"].update(elastic_J=0.01),
    lambda d: d["final"].update(fracture_J=0.01),
    lambda d: d["final"].update(work_trapezoid_J=0.01),
    lambda d: d["final"].update(work_gap_J=0.0),
    lambda d: d["final"].update(gap_rel_stored=0.04),
    lambda d: d["final"].update(gap_rel_work=0.04),
    lambda d: d["final"].update(max_damage=0.9),
    lambda d: d["acceptance"].update(max_gap_rel_stored_over_path=0.04),
    lambda d: d["acceptance"].update(max_gap_rel_stored_signed_at_max=0.0),
    lambda d: d["acceptance"].update(max_gap_rel_stored_fraction=0.9),
    lambda d: d["acceptance"].update(global_gap_within_5pct=False),
    lambda d: d["acceptance"].update(peak_at_boundary=True),
    lambda d: d["acceptance"].update(max_gap_rel_stored_before_or_at_peak=0.002),
    lambda d: d["acceptance"].update(
        max_gap_rel_stored_before_or_at_peak_signed=0.0005),
    lambda d: d["acceptance"].update(max_gap_rel_stored_before_or_at_peak_fraction=0.95),
    lambda d: d["acceptance"].update(prepeak_gap_within_0_1pct=False),
    lambda d: d["energy"].update(recomputed_work_trapezoid_J=0.01),
    lambda d: d["energy"].update(max_work_trapezoid_discrepancy_J=1.0),
    lambda d: d["energy"].update(max_fracture_recomputation_discrepancy_J=1.0),
    lambda d: d["energy"].update(max_elastic_half_force_travel_discrepancy_J=1e-11),
    lambda d: d["energy"].update(max_signed_gap_recomputation_discrepancy_J=1.0),
    lambda d: d["energy"].update(max_gap_rel_stored=0.04),
    lambda d: d["energy"].update(max_gap_rel_stored_signed=0.0),
    lambda d: d["energy"].update(max_gap_rel_stored_fraction=0.9),
    lambda d: d["energy"].update(max_gap_rel_work=0.04),
    lambda d: d["energy"].update(max_gap_rel_work_signed=0.0),
    lambda d: d["energy"].update(max_gap_rel_work_fraction=0.9),
    lambda d: d["residuals"].update(max_mechanical_residual=0.0),
    lambda d: d["residuals"].update(max_damage_residual=0.0),
    lambda d: d["residuals"].update(max_abs_force_imbalance_N=0.0),
    lambda d: d["residuals"].update(max_tensile_pad_N=1.0),
    lambda d: d["residuals"].update(min_pad_gap_m=-1.0),
    set_force_imbalance,
    lambda d: d.update(baseline_published_peak_force_N=2400.0),
    lambda d: d.update(baseline_published_peak_fraction=0.95),
    lambda d: d.update(baseline_published_final_force_N=1000.0),
    lambda d: d.update(delta_peak_force_N_vs_baseline=0.0),
    lambda d: d.update(delta_final_force_N_vs_baseline=0.0),
]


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
                    expected = "1 411 N" if item["value"] == "1,411 N" else item["value"].replace(".", ",")
                    self.assertEqual(item["text"], expected)
                    continue
                if op == "str":
                    self.assertEqual(str(resolve(key, path))[:len(item["text"])], item["text"])
                    continue
                first, _, second = path.partition("|")
                value = resolve(key, first)
                if op == "ratio":
                    value /= resolve(key, second)
                value = {"mib": value / 2 ** 20, "pct": value * 100, "ns": value / 1e9,
                         "mega": value / 1e6, "kilo": value / 1e3, "milli": value * 1e3,
                         "mm": value * 1e3, "giga": value / 1e9,
                         "micro": value * 1e6}.get(op, value)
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
                        r"[\w.+-]+@[\w-]+\.\w+", r"cast3m_data", r"\bGOAL(?:\.md)?\b",
                        r"T3-P6-worker", r"attestation_operator", r"stderr_text"):
            self.assertIsNone(re.search(pattern, self.text), pattern)

    def test_bilayer_section_is_rendered_with_its_source(self):
        self.assertIn('id="bicouche"', self.text)
        self.assertIn("plane/validation/bilayer/results.json", self.text)
        self.assertIn("python3 -I -B plane/validation/bilayer/measure.py", self.text)
        self.assertIn("python/examples/bilayer.py", self.text)

    def test_plastic_section_is_rendered_with_its_source(self):
        self.assertIn('id="plastique"', self.text)
        self.assertIn('id="fig-plastique"', self.text)
        self.assertIn("plastic/validation/results.json", self.text)
        self.assertIn("python3 -I plastic/validation/measure.py", self.text)
        self.assertIn("python/examples/plastic_cycle.py", self.text)
        self.assertIn("plastic/validation/README.md", self.text)
        self.assertIn("python/SCENARIOS.md", self.text)
        self.assertIn("solveur EF plastique global", self.text)

    def test_chain_section_is_rendered_with_its_source(self):
        self.assertIn('id="barre-plastique"', self.text)
        self.assertIn('id="fig-barre"', self.text)
        self.assertIn("plastic/chain_validation/results.json", self.text)
        self.assertIn("python3 -I plastic/chain_validation/measure.py", self.text)
        self.assertIn("plastic/chain_validation/README.md", self.text)
        self.assertIn("plastic/CHAIN.md", self.text)
        self.assertIn("python/examples/plastic_bar.py", self.text)
        self.assertIn("PlasticChain", self.text)
        self.assertIn("ChainElement", self.text)
        self.assertIn("ChainHistory", self.text)
        self.assertIn("InputRejected", self.text)
        self.assertIn(">28</data>", self.text)
        self.assertIn(">96</data>", self.text)
        self.assertIn(">260,5</data>", self.text)
        self.assertIn(">45,5</data>", self.text)
        self.assertIn(">215</data>", self.text)
        self.assertIn(">256</data>", self.text)
        self.assertIn("affine par section", self.text)
        self.assertIn("ne mesure pas un ordre de convergence spatial", self.text)
        self.assertIn("convention numérique", self.text)
        self.assertIn('id="dynamique"', self.text)

    def test_contact_section_is_rendered_with_its_source(self):
        self.assertIn('id="contact"', self.text)
        self.assertIn('id="fig-contact"', self.text)
        self.assertIn("contact/validation/results.json", self.text)
        self.assertIn("python3 -I contact/validation/measure.py", self.text)
        self.assertIn("contact/validation/README.md", self.text)
        self.assertIn("python/SCENARIOS.md", self.text)
        self.assertIn("Précharge partagée", self.text)

    def test_finite_strain_section_is_rendered_with_its_source(self):
        self.assertIn('id="grandes-deformations"', self.text)
        self.assertIn('id="fig-travail"', self.text)
        self.assertIn("finite_strain/validation/results.json", self.text)
        self.assertIn("python3 -I finite_strain/validation/work.py", self.text)
        self.assertIn("finite_strain/validation/README.md", self.text)
        self.assertIn("loi et de la tangente", self.text)
        self.assertIn("les empreintes des sources et du binaire", self.text)
        self.assertIn("contrainte nominale P (Pa)", self.text)
        self.assertIn("densité d’énergie par volume initial (J/m³)", self.text)
        self.assertIn("Les pentes tendent vers −2", self.text)

    def test_cohesive_section_is_rendered_with_its_sources(self):
        self.assertIn('id="cohesive"', self.text)
        self.assertIn('id="fig-cohesive"', self.text)
        self.assertIn("benchmarks/cohesive/results.json", self.text)
        self.assertIn("benchmarks/cohesive/README.md", self.text)
        self.assertIn("damage/README.md", self.text)
        self.assertIn("python3 -I benchmarks/cohesive/measure.py", self.text)
        self.assertIn("python3 -I -m unittest discover -s benchmarks/cohesive", self.text)
        self.assertIn("6 195 états", self.text)
        self.assertIn("100/101", self.text)
        self.assertIn("trajet fidèle avec décharges", self.text)
        self.assertIn("point médian", self.text)
        self.assertIn("aucune propagation spatiale", self.text)
        self.assertIn("C_el k_s &lt; 1", self.text)
        self.assertIn("0,07", self.text)
        self.assertIn("0,5", self.text)
        self.assertIn("subdivide_1", self.text)

    def test_notched_beam_ep121_results_are_rendered_with_their_sources(self):
        self.assertIn('id="at2"', self.text)
        self.assertIn("python/studies/notched_beam/refinement/results.json", self.text)
        self.assertIn("python/studies/notched_beam/README.md", self.text)
        self.assertIn("contrôle complet", self.text)
        self.assertIn("échec historique", self.text)
        self.assertIn("13,77%", self.text)
        self.assertIn("8,35%", self.text)
        self.assertIn("miroir", self.text)
        self.assertIn("97,80", self.text)
        self.assertIn("4,941949", self.text)
        self.assertIn("4,946256", self.text)
        self.assertIn("couvrent pas le maximum mesuré", self.text)
        self.assertIn("pas une validation", self.text)
        self.assertIn('<data value="1,411 N" data-s="study" data-p="" data-op="lit">1 411 N</data>',
                      self.text)
        self.assertIn('<data value="0,705" data-s="scenarios" data-p="" data-op="lit">0,705</data> mm',
                      self.text)
        self.assertIn('<data value="fraction 0.95" data-s="study" data-p="" data-op="lit">'
                      'fraction 0,95</data>', self.text)
        self.assertNotIn('data-op="lit">1,411 N</data>', self.text)
        self.assertNotIn('data-op="lit">0 705</data>', self.text)
        self.assertNotIn("les deux\nsolveurs échouent", self.text)
        self.assertNotIn("pic\n  de cette poutre reste donc indéterminé", self.text)
        self.assertNotIn("de cette poutre reste donc indéterminé", self.text)

    def test_integrated_bending_and_synthesis_are_rendered(self):
        for text in (
                "perf/pcg/results/bending-integrated-ny512-t4.json",
                "perf/pcg/results/bending-ny512-t8.json",
                "perf/pcg/results/ny512.json",
                "CATORY_THREADS=4 BLOOD_THREADS=4 nice -n 10",
                "CATORY_THREADS=1 BLOOD_THREADS=1 python3 -I -B plane/validation/bending.py "
                "--ny 8 16 32 64 128 256 --repeat 3 --json plane/validation/results.new.json",
                "python3 -I -B plane/validation/thermoelastic/measure.py "
                "--json plane/validation/thermoelastic/results.new.json",
                "python3 -I -B plane/validation/bilayer/measure.py "
                "--json plane/validation/bilayer/results.new.json",
                "python3 -I -B plane/validation/bending.py --ny 256 512 --repeat 1 "
                "--json perf/pcg/results/bending-integrated-ny512-t4.new.json",
                "a5ae2b19745a2a3b", "b9d3893672450242",
                "quatre tâches demandées", "un seul essai partagé",
                "historique à huit tâches demandées", "Aucune accélération",
                "Ces trois validations restent unidimensionnelles",
                "sans amortissement ni force extérieure ; rien sur les modes supérieurs"):
            self.assertIn(text, self.text)

    def test_spatial_study_and_isolated_pcg_are_distinguished(self):
        for text in (
                "python/studies/notched_beam/mesh_refinement/results.json",
                "python/studies/notched_beam/mesh_refinement/h8_direct.json",
                "python/studies/notched_beam/mesh_refinement/README.md",
                "Raffinement spatial du maillage sur le spécimen entaillé",
                "Cinquième niveau à huit millimètres, essai direct séparé depuis zéro",
                "borne inférieure du pic", "aucune validation prédictive",
                "mesure historique pré-J2", "h = 8 mm",
                "1,93%", "1,754 mJ", "chute vive",
                "ni convergence spatiale ni validation expérimentale",
                "binaire du cinquième niveau spatial", "505ba9a60bdb5f93",
                "perf/phase5/scale/results/ny384-trial-traced.json",
                "perf/phase5/scale/results/ny512-trial-traced.json",
                "perf/phase5/scale/results/ny768-trial-traced.json",
                "perf/phase5/scale/results/ny1024-trial-traced.json",
                "perf/phase5/scale/results/ny1024-pause.json",
                "perf/phase5/parallel/results/ny128-parallel-traced.json",
                "perf/phase5/parallel/results/ny256-parallel-traced.json",
                "perf/phase5/parallel/README.md",
                "perf/phase5/scale/README.md",
                "PCG sans matrice isolé, paliers séquentiels",
                "Décision de PAUSE avant dix millions de DDL",
                "Prototype PCG parallèle plafonné",
                "Le plafond est passé à <code>ny=512</code>",
                "Les campagnes parallèles complètes s’arrêtent à <code>ny=256</code>",
                "perf/phase5/parallel/results/ny512-parallel-traced.json",
                "ni répétabilité ni accélération",
                "Trois séries distinctes, sans extrapolation",
                "prototype PCG sans matrice", "aucune accélération entre",
                "ni loi d'échelle",
                "Aucune autorisation automatique",
                "stagnation", "origine exacte",
                "entre l'archive", "et le rapport de décision",
                "gains affichés pour le prototype parallèle sont internes à sa",
                "compilations préalables",
                "essais uniques", "un seul essai par configuration",
                "reinforced/README.md", "contribution acier", "verify-tie2d",
                "résout les déplacements libres", "déduit localement ou uniformément",
                "un endommagement de Mazars en traction", "recharges non affines",
                "ne constituent pas une validation structurelle",
                "plateau d’arrondi", "déformation", "sans dimension",
                "tangente élastique au plateau",
                "plane/validation/history/results-12a6dd34.json",
                "perf/pcg/results/history/bending-integrated-ny512-t4-12a6dd34.json"):
            self.assertIn(text, self.text)

    def test_h8_nested_refinement_and_tie2d_are_rendered_with_public_proofs(self):
        for text in (
                "python/studies/notched_beam/h8_refinement/bisect1_proof.json",
                "python/studies/notched_beam/h8_refinement/bisect2_proof.json",
                "python/studies/notched_beam/h8_refinement/bisect3_refusal.json",
                "python/studies/notched_beam/h8_refinement/README.md",
                "python/studies/notched_beam/h8_refinement/BISECT2_NOTICE.md",
                "python/studies/notched_beam/h8_refinement/BISECT3_REFUSAL_NOTICE.md",
                "reinforced/validation/tie2d_nonaffine/PROOF.json",
                "reinforced/validation/tie2d_nonaffine/RESULTATS.md",
                "reinforced/validation/tie2d_nonaffine/README.md",
                "Raffinement emboîté du pas de charge à huit millimètres",
                "Le bilan énergétique n'est pas monotone",
                "Aucune extrapolation vers zéro n'est permise",
                "L'écart absolu maximal de dommage entre",
                "en comparaison directe", "après réflexion",
                "passent la stabilité mais échouent la convergence",
                "échoue aux deux seuils",
                "L'unique tentative <code>bisect-3</code>",
                "résidus sans dimension",
                "plafond Newton",
                "distinct du compteur d'alternance",
                "sans sortie vérifiable",
                "aucune sortie\nexploitable",
                "validation expérimentale ou structurelle",
                "aucune relance n'est autorisée",
                'data-s="h8_bisect1"', 'data-s="h8_bisect2"', 'data-s="h8_bisect3"',
                'data-p="energy_and_drop_checks/baseline_final/work_gap_J"',
                'data-p="energy_and_drop_checks/baseline_final/gap_rel_stored"',
                'data-p="pair_bisect1_to_bisect2/work_gap_J_max_relative_difference"',
                'data-p="failure_diagnostic/alternation_counter/used"',
                'data-p="failure_diagnostic/alternation_counter/limit"',
                'data-p="failure_diagnostic/newton_correction_cap/used"',
                'data-p="failure_diagnostic/newton_correction_cap/limit"',
                'data-s="tie2d_proof"',
                "Tirant T3 armé : contrôle élastique non affine",
                "six cas réels", "× deux domaines",
                "dommage nul est imposé par la loi élastique",
                "ne démontrent aucun ordre de convergence spatiale",
                "ni une validation expérimentale ni une validation structurelle",
                "recharges non affines"):
            self.assertIn(text, self.text)
        for obsolete in ("Le dommage local n'est pas unique",
                         "Aucune branche nodale unique n'est établie",
                         "aucun dommage ni aucune dissipation ne sont mesurés"):
            self.assertNotIn(obsolete, self.text)

    def test_exploratory_studies_are_rendered_with_separate_sources_and_limits(self):
        for text in (
                "article/wu_elastic_source.json",
                "article/exploratory_aggregates.json",
                "article/exploratory_notice.md",
                "10.26190/unsworks/23066",
                'data-s="wu_public_source"', 'data-s="exploratory_aggregates"',
                'data-s="exploratory_notice"',
                "Études exploratoires : tirant élastique Wu, bilan énergie-travail à huit millimètres et vérification numérique <code>T3-NONAFF-PLAST</code>",
                "Confrontation élastique exploratoire rétrospective du tirant Wu",
                "Bilan incrémental énergie-travail conditionnel du niveau <code>h = 8 mm</code>",
                "Vérification numérique exploratoire <code>",
                "9,94", "23,04", "-18,72", "-9,04",
                "15,58", "22,33", "-18,26", "-13,48",
                "-29,64", "-25,27", "-1,77", "2,26", "faible retrait",
                "volume net du béton sur le",
                "agrégée <code>R_K</code>", "même maillage",
                "supposée centrée par déduction géométrique", "sous cette hypothèse",
                "durée de la série à retrait élevé",
                "dissipation supplémentaire hors fissuration positive ou nulle",
                "Indépendamment de <code>H_R</code> et <code>H_D</code>",
                "8,64195779·10⁻⁷", "1,39394358·10⁻¹⁷",
                "2,17241095·10⁻⁴", "2,16876648·10⁻⁴", "3,64446523·10⁻⁷",
                "non aveugle et non indépendante",
                "aucune validation expérimentale ou structurelle",
                "sous les seules hypothèses <code>H_R</code>",
                "ne mesure aucune dissipation physique",
                "ne prouve ni stabilité",
                "identité arithmétique sur les états",
                "porte sur les sous-pas vrais et leur statut <code>cohérent</code>",
                "plateaux fermés",
                "Les repères historiques restent conservés",
                "refusée par le solveur", "aucune relance",
                "déduit aucun statut ni refus",
                "R-L1-G1", "T-L0-G1", "T-L1-G1", "T-L2-G1", "T-L1-G2", "T-L1-G4",
                "2\u202f956,963443396", "ACCORD_SPATIAL_DANS_TOLERANCE",
                "INVARIANT_AU_PAS_DANS_LA_TOLERANCE", "8,168·10⁻¹⁶",
                "BORNE_QUADRATURE_RESPECTEE", "-4,086·10⁻⁴", "-2,258·10⁻⁵",
                "invariant exact exclu de la preuve spatiale",
                "ΔE_total = ½ U ΔR_x",
                "Plafond du solveur à 256 nœuds",
                "ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy"):
            self.assertIn(text, self.text)
        start = self.text.index('<section id="etudes-exploratoires">')
        end = self.text.index('<section id="limites">', start)
        section = self.text[start:end]
        for pattern in (r"\b[A-Z]{3}\d{1,2}(?:_\w+)*\b", r"\bphase\d+(?:_\w+)*\b",
                        r"\b[0-9a-f]{32,}\b", r"/(?:home|Users|root)/", r"\.t3\b"):
            self.assertIsNone(re.search(pattern, section), pattern)
        self.assertNotIn("platen fermés", section)
        self.assertNotIn("<code>coherent</code>", section)
        self.assertNotIn("validation expérimentale acquise", section)
        self.assertNotIn("preuve de stabilité", section)

    def test_j2_definition_and_high_p_limits_are_not_hydrostatic_pressure(self):
        self.assertIn("déformation plastique équivalente cumulée", self.text)
        self.assertIn("sans dimension", self.text)
        self.assertIn("et non une pression", self.text)
        self.assertIn("observés même sans pression hydrostatique", self.text)
        self.assertIn("surestime la dissipation cumulée", self.text)
        self.assertIn("sporadiques", self.text)
        self.assertIn("p ≈ 1", self.text)
        self.assertNotRegex(self.text, r"%\s*%")
        self.assertNotIn("pression hydrostatique élevée", self.text)
        self.assertNotIn("pression hydrostatique élevée", build.render())


class Update(unittest.TestCase):
    """Régénération des résultats et ajout d'un cas public, sur une copie des sources."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        entries = json.loads((ROOT / build.CASES).read_text(encoding="utf-8"))
        paths = [v[0] for k, v in build.SOURCES.items() if not k.startswith("public")]
        paths.extend(c["result"]["file"] for c in entries if c.get("result"))
        paths.extend(build.all_source_files(ROOT))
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
        try:
            self.edit(key, change)
            with self.assertRaisesRegex(SystemExit, message):
                build.render(self.root)
        finally:
            path.write_bytes(original)

    def test_integrated_bending_report_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(passed=False),
            lambda d: d.update(failures=["controle"]),
            lambda d: d.update(repeat=2),
            lambda d: d["environment"]["requested_thread_environment"].update(CATORY_THREADS=8),
            lambda d: d["environment"]["requested_thread_environment"].update(BLOOD_THREADS=1),
            lambda d: d["environment"].pop("requested_thread_environment"),
            lambda d: d["environment"].update(kernel="Darwin 25.0 arm64"),
            lambda d: d["environment"].update(solver_binary_sha256="0" * 64),
            lambda d: d["environment"]["solver_sources"].pop(),
            lambda d: d["environment"].update(solver_sources_sha256="0" * 64),
            lambda d: d.update(load_average_before_after=[[1.0, 2.0], [3.0, 4.0]]),
            lambda d: d["case"].update(exact_strain_energy_J=0.0),
            lambda d: d["levels"].pop(),
            lambda d: d["levels"].reverse(),
            lambda d: d["levels"][0].update(free_dofs=1),
            lambda d: d["levels"][0].update(prescribed_u_error_max_m=1e-9),
            lambda d: d["levels"][0].update(true_relative_residual=1.0),
            lambda d: d["levels"][0].update(strain_energy_over_exact=1.1),
            lambda d: d["levels"][0].update(strain_energy_over_exact=1.0),
            lambda d: d["levels"][0].update(l2_u_relative=float("nan")),
            lambda d: d["levels"][1].update(sum_fx_over_half_edge_force=1e-9),
            lambda d: d["levels"][0].update(sum_mz_over_moment=1e-10),
            lambda d: d["levels"][1].update(order_u=1.5),
            lambda d: d["levels"][1].update(order_u=1.87),
            lambda d: d["levels"][0]["wall_s"].update(median=1.0),
            lambda d: d["levels"][0]["cpu_s"].update(min=0.0),
            lambda d: d["levels"][0]["peak_rss_MiB"].pop("max"),
            lambda d: d["levels"][0].update(solver_iterations=0),
            lambda d: d["levels"][0].update(identical_output_across_runs=False),
            lambda d: d["levels"][0].update(model_bytes=0),
            lambda d: d["levels"][0].update(solver_reported_residual=1.0),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("m2di", change)
        self.refused("m2dv", lambda d: d["levels"][0].update(solver_iterations=1))
        self.refused("m2dv", lambda d: d.update(passed=False))

    def test_integrated_bending_missing_fem_source_stops_the_build(self):
        (self.root / "fem/direct.blood").unlink()
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            build.render(self.root)

    def test_a_new_integrated_timing_reaches_the_page(self):
        self.edit("m2di", lambda d: d["levels"][1]["wall_s"].update(
            median=123.45, min=123.45, max=123.45))
        page = build.render(self.root)
        self.assertIn("123,45</data>", page)

    def test_new_scale_and_parallel_timings_reach_the_page(self):
        self.edit("ny384", lambda d: d["samples"][0].update(wall_s=123.45))
        def update_timing(d):
            cfg = d["configs"]["t16"]
            ns = 1234567890
            cfg["timing"]["solve_ns"].update(median=ns, min=ns, max=ns)
            cfg["samples_detail"][0]["timing"]["solve_ns"] = ns
            cfg["speedup_vs_t1"]["solve"] = round(
                d["configs"]["t1"]["timing"]["solve_ns"]["median"] / ns, 4)
        self.edit("par256", update_timing)
        page = build.render(self.root)
        self.assertIn("123,45</data>", page)
        self.assertIn("1,235</data>", page)

    def test_parallel_speedup_must_match_samples(self):
        for key in ("par128", "par256"):
            self.refused(key, lambda d: d["configs"]["t16"]["timing"]["solve_ns"].update(
                median=10 ** 9))
            self.refused(key, lambda d: d["configs"]["t16"]["speedup_vs_t1"].update(solve=99))
            self.refused(key, lambda d: d["configs"]["t16"]["samples_detail"][0]["timing"].update(
                solve_ns=10 ** 9))

    def test_measured_source_fingerprints_are_checked(self):
        build.render(self.root)
        for key, field in (
                ("public0", "solver_sources_sha256"),
                ("bend", "solver_sources_sha256"),
                ("m2di", "solver_sources_sha256"),
                ("thermo", "plane_sources_sha256"),
                ("thermo", "thermal_sources_sha256"),
                ("thermo", "solver_sources_sha256"),
                ("bilayer", "plane_sources_sha256"),
                ("bilayer", "thermal_sources_sha256"),
                ("bilayer", "solver_sources_sha256")):
            with self.subTest(key=key, field=field):
                self.refused(key, lambda d, field=field: d["environment"].update(
                    {field: "a" * 64}))
        self.refused("bend", lambda d: d["environment"].update(
            solver_binary_sha256="0" * 64))
        build.render(self.root)
        self.refused("public0", lambda d: d["environment"].update(
            solver_binary_sha256="0" * 64))
        # Les empreintes courantes de plane/src et thermal/src ne doivent pas faire
        # passer les mesures historiques pour des mesures sur les sources actuelles.
        current_plane = build.solver_sources_sha256(self.root)
        current_thermal = build.thermal_sources_sha256(self.root)
        current_all = build.all_sources_sha256(self.root)
        self.assertNotEqual(current_plane, build.HISTORICAL_PLANE_SOURCES_SHA256)
        self.assertNotEqual(current_thermal, build.HISTORICAL_THERMAL_SOURCES_SHA256)
        self.assertNotEqual(current_all, build.HISTORICAL_ALL_SOURCES_SHA256)
        for key in ("public0", "bend", "m2di"):
            with self.subTest(key=key, field="solver_sources_sha256"):
                self.refused(key, lambda d: d["environment"].update(
                    solver_sources_sha256=current_plane))
        for key in ("thermo", "bilayer"):
            with self.subTest(key=key, field="plane_sources_sha256"):
                self.refused(key, lambda d: d["environment"].update(
                    plane_sources_sha256=current_plane))
            with self.subTest(key=key, field="thermal_sources_sha256"):
                self.refused(key, lambda d: d["environment"].update(
                    thermal_sources_sha256=current_thermal))
            with self.subTest(key=key, field="solver_sources_sha256"):
                self.refused(key, lambda d: d["environment"].update(
                    solver_sources_sha256=current_all))

    def test_thermal_source_evolution_keeps_historical_records_checkable(self):
        path = self.root / "thermal/src/package.blood"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            self.assertNotEqual(build.thermal_sources_sha256(self.root),
                                build.HISTORICAL_THERMAL_SOURCES_SHA256)
            build.render(self.root)
        finally:
            path.write_bytes(original)

    def test_plane_source_evolution_keeps_historical_records_checkable(self):
        path = self.root / "plane/src/package.blood"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            self.assertNotEqual(build.solver_sources_sha256(self.root),
                                build.HISTORICAL_PLANE_SOURCES_SHA256)
            self.assertNotEqual(build.all_sources_sha256(self.root),
                                build.HISTORICAL_ALL_SOURCES_SHA256)
            build.render(self.root)
        finally:
            path.write_bytes(original)

    def test_spatial_refinement_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(specimen="Ep134"),
            lambda d: d.update(simulated_aggregates_only=False),
            lambda d: d.update(refinement_axis="temporal"),
            lambda d: d["protocol"].update(solver="cg"),
            lambda d: d["protocol"].update(unilateral=False),
            lambda d: d["protocol"].update(align_pad=False),
            lambda d: d["protocol"].update(historical_binary_sha256="0" * 64),
            lambda d: d["protocol"].update(historical_binary_sha256="x"),
            lambda d: d["protocol"].update(steps=19),
            lambda d: d["protocol"]["fractions"].pop(),
            lambda d: d["cases"].pop("baseline"),
            lambda d: d["cases"]["baseline"].update(n_steps=19),
            lambda d: d["cases"]["baseline"].update(h_m=0.011),
            lambda d: d["cases"]["baseline"]["peak"].update(at_boundary=True),
            lambda d: d["cases"]["baseline"]["acceptance"].update(
                global_gap_within_5pct=False),
            lambda d: d["cases"]["baseline"]["acceptance"].update(
                max_gap_rel_stored_over_path=0.04),
            lambda d: d["cases"]["baseline"]["final"].update(gap_rel_stored=0.04),
            lambda d: d["cases"]["h-0.020"]["peak"].update(at_boundary=False),
            lambda d: d["cases"]["h-0.020"]["peak"].update(fraction=0.95),
            lambda d: d["cases"]["h-0.020"]["acceptance"].update(
                prepeak_gap_within_0_1pct=False),
            lambda d: d["cases"]["h-0.015"]["acceptance"].update(
                global_gap_within_5pct=True),
            lambda d: d["cases"]["h-0.015"]["acceptance"].update(
                max_gap_rel_stored_over_path=0.04),
            lambda d: d["cases"]["h-0.0125"]["acceptance"].update(
                global_gap_within_5pct=True),
            lambda d: d["cases"]["h-0.0125"]["acceptance"].update(
                max_gap_rel_stored_fraction=0.9),
            lambda d: d["cases"]["h-0.0125"]["final"].update(gap_rel_stored=0.051),
            lambda d: d["comparisons_vs_baseline"]["h-0.020"]["peak"].update(
                force_difference_N=0.0),
            lambda d: d["limitations"].pop(),
            lambda d: d["limitations"].__setitem__(
                0, "Something else changes too"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("spatial", change)
        for index, change in enumerate(H8_CHANGES):
            with self.subTest(h8_mutation=index):
                self.refused("spatial_h8", change)
        path = self.root / build.SOURCES["spatial_note"][0]
        original = path.read_bytes()
        try:
            for old, new in (
                    (b"failed at fraction 1.0", b"passed"),
                    (b"failed at fraction 0.95", b"passed"),
                    (b"both refusals above remain unchanged", b"first refusal removed"),
                    (b"solver changed between runs", b"solver unchanged"),
                    (b"sharp drop between 0.90 and 0.95 unresolved", b"drop resolved"),
                    (b"no repeatability estimate", b"repeatability proved"),
                    (b"spatial convergence nor experimental validation", b"convergence"),
                    (b"Fifth level from a separate direct run", b"Another level"),
                    (b"1,500 s", b"2,000 s"),
                    (b"2,433 s", b"1,000 s")):
                path.write_bytes(original.replace(old, new))
                with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
                    build.render(self.root)
        finally:
            path.write_bytes(original)
        (self.root / build.SOURCES["spatial"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)
        (self.root / build.SOURCES["spatial_h8"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_isolated_pcg_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(passed=False),
            lambda d: d.update(failures=["controle"]),
            lambda d: d.update(kind="campaign"),
            lambda d: d.update(determinism_stdout_sha_equal=False),
            lambda d: d["environment"].update(blood_threads="2"),
            lambda d: d["environment"].update(kernel="Darwin 25.0 arm64"),
            lambda d: d["case"].update(ny=511),
            lambda d: d["case"].update(free_dofs=1),
            lambda d: d["case"].update(rounds=2),
            lambda d: d["samples"].pop(),
            lambda d: d["samples"].append(dict(d["samples"][0])),
            lambda d: d["samples"][0].update(mode="witness"),
            lambda d: d["samples"][0].update(iterations=0),
            lambda d: d["samples"][0].update(wall_s=0.0),
            lambda d: d["samples"][0].update(true_relative_residual=1e-9),
            lambda d: d["samples"][0]["passes"][-1].update(status="restart"),
            lambda d: d["samples"][0]["passes"][-1].update(total_iterations=1),
            lambda d: d["samples"][0]["passes"][0].update(
                best_true_relative_residual=1.0),
            lambda d: d["passes_last"][0].update(pass_iterations=1),
            lambda d: d["parsed_last"].update(iterations=1),
            lambda d: d["parsed_last"].update(
                reported_relative_residual=1.0),
            lambda d: d["validation_last"].update(passed=False),
            lambda d: d["validation_last"].update(failures=["controle"]),
            lambda d: d["validation_last"].update(
                witness_analytic_max_relative_gap=0.01),
            lambda d: d["validation_last"]["checks"].update(
                witness_matches_analytic=False),
            lambda d: d["provenance"].update(pcg_source_unchanged=False),
            lambda d: d["provenance"].update(scale_binary_sha256="0" * 64),
            lambda d: d["provenance"].update(generated_source_sha256="x"),
        ]
        for key in ("ny384", "ny512", "ny768", "ny1024"):
            for index, change in enumerate(changes):
                with self.subTest(key=key, mutation=index):
                    self.refused(key, change)
        for key in ("ny512", "ny768", "ny1024"):
            path = self.root / build.SOURCES[key][0]
            original = path.read_bytes()
            path.unlink()
            try:
                with self.assertRaisesRegex(SystemExit, "résultat absent"):
                    build.render(self.root)
            finally:
                path.write_bytes(original)

    def test_pause_gate_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(schema="other"),
            lambda d: d.update(kind="other"),
            lambda d: d.update(candidate_ny=768),
            lambda d: d.update(baseline_ny=512),
            lambda d: d.update(decision="GO"),
            lambda d: d.update(pause_required=False),
            lambda d: d.update(authorizes_10m=True),
            lambda d: d.update(automatic_10m_authorization=True),
            lambda d: d.update(note="autorisation"),
            lambda d: d["triggers"].pop(),
            lambda d: d["trigger_labels"].pop(),
            lambda d: d["criteria"]["report_identity"].update(ok=False),
            lambda d: d["criteria"]["candidate_schema"].update(issue_count=1),
            lambda d: d["criteria"]["baseline_schema"].update(issues=["x"]),
            lambda d: d["criteria"].update(controls_failed=True),
            lambda d: d["criteria"].update(preflight_refused=True),
            lambda d: d["criteria"].update(baseline_preflight_present_ok=False),
            lambda d: d["criteria"]["residual"].update(
                true_relative_residual=1.0),
            lambda d: d["criteria"]["residual"].update(
                excess_over_recursive=1.0),
            lambda d: d["criteria"]["residual"].update(true_above_limit=True),
            lambda d: d["criteria"]["passes"].update(statuses=["accept"]),
            lambda d: d["criteria"]["passes"].update(count=2),
            lambda d: d["criteria"]["passes"].update(stagnation=False),
            lambda d: d["criteria"]["passes"].update(non_improving=False),
            lambda d: d["criteria"]["iterations"].update(value=1),
            lambda d: d["criteria"]["iterations"].update(triggered=False),
            lambda d: d["criteria"]["iterations"].update(pause_above=50000),
            lambda d: d["criteria"]["time"].update(triggered=True),
            lambda d: d["criteria"]["rss"].update(triggered=True),
            lambda d: d["criteria"]["reactions"].update(triggered=False),
            lambda d: d["criteria"]["reactions"]["keys"].pop("rx_top_N"),
            lambda d: d["criteria"]["reactions"].update(band=0.5),
            lambda d: d["criteria"]["reactions"]["keys"]["rx_middle_N"].update(
                ratio_vs_ny768=1.0),
            lambda d: d["criteria"]["reactions"]["keys"]["ry_middle_N"].update(
                candidate_normalized=1.0),
            lambda d: d["criteria"]["reactions"]["keys"]["rx_top_N"].update(
                allowed_high=0.5),
            lambda d: d["criteria"]["reactions"]["keys"]["rx_top_N"].update(
                triggered=False),
            lambda d: d["inputs"].update(candidate_sha256="0" * 64),
            lambda d: d["inputs"].update(baseline_bytes=1),
            lambda d: d["inputs"].update(pause_gate_sha256="x"),
            lambda d: d["inputs"].update(pause_gate_sha256="a" * 64),
            lambda d: d["inputs"].update(candidate="other.json"),
            lambda d: d["pause_thresholds"].update(true_relative_residual_gt=1e-10),
            lambda d: d["pause_thresholds"].update(true_recursive_excess_gt=1e-10),
            lambda d: d["pause_thresholds"].update(iterations_gt=50000),
            lambda d: d["pause_thresholds"].update(time_s_gt=4000.0),
            lambda d: d["pause_thresholds"].update(peak_rss_kib_gt=300000),
            lambda d: d["criteria"]["residual"].update(pause_true_residual=1e-10),
            lambda d: d["criteria"]["residual"].update(pause_excess_residual=1e-10),
            lambda d: d["criteria"]["time"].update(pause_above_s=4000.0),
            lambda d: d["criteria"]["rss"].update(pause_above_kib=300000),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("pause", change)
        path = self.root / build.SOURCES["pause"][0]
        original = path.read_bytes()
        path.unlink()
        try:
            with self.assertRaisesRegex(SystemExit, "résultat absent"):
                build.render(self.root)
        finally:
            path.write_bytes(original)
        gate = self.root / build.SOURCES["pause_gate"][0]
        gate_original = gate.read_bytes()
        try:
            gate.write_bytes(gate_original + b"\n")
            with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
                build.render(self.root)
        finally:
            gate.write_bytes(gate_original)

    def test_parallel_prototype_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(schema="other"),
            lambda d: d.update(kind="other"),
            lambda d: d.update(passed=False),
            lambda d: d.update(failures=["controle"]),
            lambda d: d["case"].update(ny=129),
            lambda d: d["case"].update(free_dofs=1),
            lambda d: d["case"].update(rounds=2),
            lambda d: d["case"].update(thread_counts=[1, 2, 4, 8]),
            lambda d: d["case"].update(
                one_complete_solve_per_process_per_config=False),
            lambda d: d["case"].update(parallel_min_dofs=1),
            lambda d: d["case"].update(max_passes=64),
            lambda d: d["case"].update(max_stagnant_passes=3),
            lambda d: d["case"].update(tol_witness=1.0),
            lambda d: d["case"].update(tol_reaction=1.0),
            lambda d: d["case"].update(tol_energy=1.0),
            lambda d: d["case"].update(tol_work=1.0),
            lambda d: d["case"].update(tol_balance=1.0),
            lambda d: d["case"].update(tol_true_residual_gap=1e-6),
            lambda d: (
                d["case"].update(tol_witness=1.0),
                d["configs"]["t2"]["worst_gaps_vs_reference"].update(
                    witness_relative=0.5)),
            lambda d: d["configs"]["t2"]["worst_gaps_vs_reference"].update(
                witness_relative=0.5),
            lambda d: d["configs"]["t16"]["timing"]["solve_ns"].update(
                median=10 ** 12),
            lambda d: d["environment"].update(kernel="Darwin 25.0 arm64"),
            lambda d: d["provenance"].update(reference_commit="x"),
            lambda d: d["provenance"].update(
                pinned_pcg_source_expected_sha256="0" * 64),
            lambda d: d["provenance"].update(
                parallel_binary_sha256="x"),
            lambda d: d["reference"].update(samples=99),
            lambda d: d["reference"]["timing"]["solve_ns"].update(median=0),
            lambda d: d["reference"].update(iterations=0),
            lambda d: d["reference"].update(
                true_relative_residual=1e-9),
            lambda d: d["reference"].update(stdout_sha256_set=["0" * 64]),
            lambda d: d["configs"].pop("t16"),
            lambda d: d["configs"]["t2"].update(requested_threads=4),
            lambda d: d["configs"]["t2"].update(samples=2),
            lambda d: d["configs"]["t2"].update(parallel_path=False),
            lambda d: d["configs"]["t2"]["tasks_actual"].update(max=1),
            lambda d: d["configs"]["t2"]["tasks_actual"].update(apply=99),
            lambda d: d["configs"]["t2"]["timing"]["solve_ns"].update(
                median=-1.0),
            lambda d: d["configs"]["t2"].update(iterations=0),
            lambda d: d["configs"]["t2"].update(
                true_relative_residual=1e-9),
            lambda d: d["configs"]["t2"]["passes_last"][0].update(
                pass_iterations=1),
            lambda d: d["configs"]["t2"]["passes_last"][-1].update(
                status="restart"),
            lambda d: d["configs"]["t2"].update(
                stdout_sha256_set=["0" * 64]),
            lambda d: d["configs"]["t2"]["worst_gaps_vs_reference"].update(
                witness_relative=1e-8),
            lambda d: d["configs"]["t1"]["worst_gaps_vs_reference"].update(
                balance_scaled=1e-12),
            lambda d: d["configs"]["t16"].update(
                stdout_sha256_set=["1" * 64]),
            lambda d: d["determinism"].update(
                per_config_stdout_sha_equal=False),
            lambda d: d["determinism"].update(
                t1_matches_reference_numerically=False),
            lambda d: d["determinism"].update(
                parallel_configs_2_16_stdout_sha256="0" * 64),
            lambda d: d["determinism"].update(
                reference_stdout_sha256_set=["0" * 64]),
        ]
        for key in ("par128", "par256"):
            for index, change in enumerate(changes):
                with self.subTest(key=key, mutation=index):
                    self.refused(key, change)
        self.refused("par512", lambda d: d.update(passed=True))
        self.refused("par512", lambda d: d["configs"].update(t4={}))
        self.refused("par512", lambda d: d["configs"]["t2"]["samples_detail"][0]
                     ["comparison_to_reference"]["witness_gaps"].update(left_bottom=0))
        self.refused("par128", lambda d: d["configs"]["t2"]["timing"]["solve_ns"].update(
            median=10 ** 9))
        for key in ("par128", "par256"):
            path = self.root / build.SOURCES[key][0]
            original = path.read_bytes()
            path.unlink()
            try:
                with self.assertRaisesRegex(SystemExit, "résultat absent"):
                    build.render(self.root)
            finally:
                path.write_bytes(original)

    def test_refreshed_records_and_archives_are_rendered(self):
        page = build.render(self.root)
        for text in (
                "plane/validation/history/results-12a6dd34.json",
                "plane/validation/history/le1-replay-12a6dd34.json",
                "plane/validation/history/bilayer-d3306bb5.json",
                "plane/validation/history/thermoelastic-d3306bb5.json",
                "perf/pcg/results/history/bending-integrated-ny512-t4-12a6dd34.json",
                "perf/pcg/results/history/bending-integrated-ny512-t4-6a928591.json",
                "plane/validation/history/results-6a928591.json",
                "plane/validation/history/le1-replay-6a928591.json",
                "plane/validation/history/bilayer-6189aa90.json",
                "plane/validation/history/thermoelastic-6189aa90.json",
                "perf/pcg/results/history/bending-integrated-ny512-t4-4be46a69.json",
                "plane/validation/history/results-4be46a69.json",
                "plane/validation/history/le1-replay-4be46a69.json",
                "plane/validation/history/bilayer-e41aadc5.json",
                "plane/validation/history/thermoelastic-e41aadc5.json",
                "6a928591e4fa4692", "084ca858945cbfde", "6189aa90ca84b278",
                "4be46a69a5c1fa5d", "8335398af79ecc7a",
                "12a6dd34fcb960c7", "fcf858a4fd4cbca6",
                "critère initial de convergence d’ordre deux a échoué"):
            self.assertIn(text, page)
        (self.root / build.SOURCES["bilayer_old"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_dynamic_dispersion(self):
        self.assertIn('id="dynamique"', build.render(self.root))
        self.refused("dynamic", lambda d: d.update(period_s=.01))
        self.refused("dynamic", lambda d: d.update(binary_sha256="0" * 64))
        self.refused("dynamic", lambda d: d["sources"].update({"src/main.blood": "0" * 64}))
        self.refused("dynamic", lambda d: d["sources"].pop("src/solver.blood"))
        self.refused("dynamic", lambda d: d["time"].pop())
        for series in ("space", "time"):
            for field in ("order", "initial_omega_rad_s", "phase_rate_rad_s", "time_error",
                          "space_error", "max_energy_error", "max_residual_N", "dt_s", "elements"):
                with self.subTest(series=series, field=field):
                    self.refused("dynamic", lambda d: d[series][-1].update({field: -1}))

    def test_notched_beam_refinement_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(specimen="Ep134"),
            lambda d: d.update(simulated_aggregates_only=False),
            lambda d: d["protocol"].update(solver="cg"),
            lambda d: d["protocol"].update(unilateral=False),
            lambda d: d["cases"]["baseline"].update(n_steps=19),
            lambda d: d["cases"]["refined-0.01"]["fractions"].pop(),
            lambda d: d["cases"]["refined-0.01"]["fractions"].remove(.96),
            lambda d: d["cases"]["baseline"]["peak"].update(force_N=2440.0),
            lambda d: d["cases"]["baseline"]["peak"].update(at_boundary=True),
            lambda d: d["cases"]["baseline"]["jump"].update(after_fraction=.94),
            lambda d: d["cases"]["baseline"]["jump"].update(drop_N=1000.0),
            lambda d: d["cases"]["baseline"]["final"].update(work_gap_J=0.0018),
            lambda d: d["cases"]["baseline"]["final"].update(gap_rel_stored=0.04),
            lambda d: d["cases"]["baseline"]["final"].update(gap_rel_work=0.04),
            lambda d: d["cases"]["baseline"]["checkpoints"]["1"].update(force_N=1000.0),
            lambda d: d["cases"]["refined-0.01"]["jump"].update(after_fraction=.94),
            lambda d: d["cases"]["refined-0.01"]["force_drops"][1].update(drop_N=100.0),
            lambda d: d["cases"]["refined-0.01"]["force_drops"][1].update(before_fraction=.94),
            lambda d: d["cases"]["refined-0.01"]["residuals"].update(
                max_mechanical_residual=2e-10),
            lambda d: d["cases"]["refined-0.01"]["residuals"].update(max_tensile_pad_N=1.0),
            lambda d: d["cases"]["baseline"]["irreversibility"].update(
                damage_non_decreasing=False),
            lambda d: d["cases"]["baseline"]["energy"].update(max_gap_rel_stored=0.04),
            lambda d: d["cases"]["refined-0.01"]["energy"].update(
                max_gap_rel_stored_fraction=1.0),
            lambda d: d["comparisons_vs_baseline"]["refined-0.01"]["peak"].update(
                force_difference_N=2.0),
            lambda d: d["comparisons_vs_baseline"]["refined-0.01"]["final"].update(
                work_gap_difference_J=0.0),
            lambda d: d["comparisons_vs_baseline"]["refined-0.01"]["common_intervals"]
            ["interval_0_95_to_1_00"].update(share_of_final_gap_difference=0.5),
            lambda d: d["comparisons_vs_baseline"]["refined-0.01"]["common_intervals"]
            ["interval_0_95_to_1_00"].update(case_gap_increment_J=0.0),
            lambda d: d["limitations"].pop(),
            lambda d: d["limitations"].__setitem__(0, "other"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("refine", change)

    def test_a_missing_refinement_result_stops_the_build(self):
        (self.root / build.SOURCES["refine"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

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

    def test_a_failed_bilayer_validation_stops_the_build(self):
        self.refused("bilayer", lambda d: d.update(passed=False))
        self.refused("bilayer", lambda d: d.update(failures=["controle"]))
        self.refused("bilayer", lambda d: d.update(case="autre"))
        self.refused("bilayer", lambda d: d["parameters"].update(applied_flux_W_m2=0.0))
        self.refused("bilayer", lambda d: d["reference"].update(
            T_interfaces_degC=[100.0, 50.0, 20.0]))
        self.refused("bilayer", lambda d: d["reference"].update(interface_jump_Pa=0.0))
        self.refused("bilayer", lambda d: d["reference"]["layer_identities_Pa"].update(
            sum_l_plus_h=1.0))
        self.refused("bilayer", lambda d: d["environment"].update(plane_binary_sha256="0"))
        self.refused("bilayer", lambda d: d["thresholds"]["convergence"].update(
            finest_interface_jump_error_scaled_max=0.5))
        self.refused("bilayer", lambda d: d["levels"][0].update(free_dofs=1))

    def test_bilayer_thermal_faults_stop_the_build(self):
        for field, value in (("temperature_error_degC", 1.0),
                             ("flux_error_scaled", 1.0),
                             ("flux_error_scaled", 0.0),
                             ("boundary_flux_error_W", 1e-6),
                             ("reaction_error_W", 1e-6),
                             ("imbalance_W", -1.0),
                             ("energy_imbalance_abs_W", 1.0),
                             ("boundary_flux_W", 0.0),
                             ("reaction_W", 0.0),
                             ("source_W", 1.0),
                             ("residual", 1.0)):
            with self.subTest(field=field, value=value):
                self.refused("bilayer", lambda d, field=field, value=value:
                             d["levels"][0]["thermal"]["cg"].update({field: value}))

    def test_bilayer_inconsistent_displacement_metrics_stop_the_build(self):
        for method in ("cg", "ldlt"):
            for field in ("prescribed_error_m", "displacement_l2_error_norm",
                          "displacement_l2_exact_norm", "displacement_l2_relative"):
                with self.subTest(method=method, field=field):
                    self.refused("bilayer", lambda d:
                                 d["levels"][-1][method].update({field: 1.0}))

    def test_bilayer_mechanical_and_jump_faults_stop_the_build(self):
        for field, value in (("residual", 1.0),
                             ("prescribed_error_scaled", 1.0),
                             ("support_reaction_scaled", 1.0),
                             ("support_reaction_max_N", 1.0),
                             ("stress_postprocess_gap_scaled", 1.0),
                             ("stress_postprocess_gap_Pa", 1.0),
                             ("stress_l2_error_scaled", 1.0),
                             ("stress_max_error_scaled", 1.0),
                             ("reaction_force_balance_scaled", 1.0),
                             ("reaction_force_balance_N", 1.0),
                             ("reaction_moment_balance_scaled", 1.0),
                             ("reaction_moment_balance_Nm", 1.0),
                             ("applied_load_force_balance_scaled", 1.0),
                             ("applied_load_force_balance_N", 1.0),
                             ("applied_load_moment_balance_scaled", 1.0),
                             ("applied_load_moment_balance_Nm", 1.0),
                             ("reported_equilibrium_force_scaled", 1.0),
                             ("reported_equilibrium_force_N", 1.0),
                             ("reported_equilibrium_moment_scaled", 1.0),
                             ("reported_equilibrium_moment_Nm", 1.0),
                             ("interface_stress_lower_Pa", 1.0)):
            with self.subTest(field=field):
                self.refused("bilayer", lambda d, field=field, value=value:
                             d["levels"][0]["cg"].update({field: value}))
        for field in ("displacement_gap_scaled", "stress_gap_scaled", "reaction_gap_scaled"):
            with self.subTest(gap=field):
                self.refused("bilayer", lambda d, field=field:
                             d["levels"][0]["cg_ldlt"].update({field: 1.0}))
        for field in ("temperature_gap_degC", "flux_gap_scaled", "energy_gap_W"):
            with self.subTest(thermal_gap=field):
                self.refused("bilayer", lambda d, field=field:
                             d["levels"][0]["thermal_cg_ldlt"].update({field: 1.0}))

    def test_bilayer_jump_orders_and_summary_are_rechecked(self):
        for method in ("cg", "ldlt"):
            with self.subTest(method=method):
                self.refused("bilayer", lambda d, m=method:
                             d["levels"][-1][m].update(interface_jump_Pa=0.0))
                self.refused("bilayer", lambda d, m=method:
                             d["levels"][-1][m].update(interface_jump_error_scaled=0.0))
                self.refused("bilayer", lambda d, m=method:
                             d["levels"][-1][m].update(interface_jump_error_scaled=1.0))
        self.refused("bilayer", lambda d: d["levels"][-1]["cg"].update(
            interface_jump_Pa=0.0, interface_jump_error_scaled=0.05))
        self.refused("bilayer", lambda d: d["levels"][-1].update(order_u=2.0))
        self.refused("bilayer", lambda d: d["levels"][-1].update(order_s=0.5))
        self.refused("bilayer", lambda d: d["levels"][-1].update(order_u=0.0))
        self.refused("bilayer", lambda d: d["levels"][-1]["cg"].update(
            displacement_l2_relative=d["levels"][-2]["cg"]["displacement_l2_relative"]))
        self.refused("bilayer", lambda d: d["levels"][-1]["cg"].update(
            stress_l2_error_Pa_m=d["levels"][-2]["cg"]["stress_l2_error_Pa_m"]))
        self.refused("bilayer", lambda d: d["summary"].update(finest_displacement_order=1.0))
        self.refused("bilayer", lambda d: d["summary"].update(max_support_reaction_scaled=0.0))

    def test_plastic_verdict_schema_and_provenance_faults_stop_the_build(self):
        self.refused("plastic", lambda d: d.update(passed=False))
        self.refused("plastic", lambda d: d.update(verdict="FAIL"))
        self.refused("plastic", lambda d: d.update(failures=["controle"]))
        self.refused("plastic", lambda d: d.update(study="autre"))
        self.refused("plastic", lambda d: d["units"].update(stress="MPa"))
        self.refused("plastic", lambda d: d["thresholds"].update(
            stress_error_scaled=0.5))
        self.refused("plastic", lambda d: d["cases"].pop())
        self.refused("plastic", lambda d: d["cases"][0].update(name="autre"))
        self.refused("plastic", lambda d: d["cases"][0].pop("steps"))
        self.refused("plastic", lambda d: d.pop("hardening_comparison"))
        self.refused("plastic", lambda d: d["summary"].update(
            max_stress_error_scaled=float("nan")))
        self.refused("plastic", lambda d: d["provenance"].update(
            binary_sha256="0"))
        self.refused("plastic", lambda d: d["provenance"]["commands"].pop())
        self.refused("plastic", lambda d: d["provenance"]["point_sources"].pop())

    def test_plastic_step_faults_stop_the_build(self):
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["engine"].update(
            stress_Pa=241e6))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["errors_scaled"].update(
            stress_error_scaled=1e-15))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            regime="elastic"))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["engine"].update(
            regime="elastic"))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2].update(
            regime_match=False))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            work_identity_exact=False))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            stored_energy_J_m3=1.0))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            cumulative_work_J_m3=1.0))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            consistent_tangent_Pa=0.0))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"]
                     ["work_segments"][0].update(work_J_m3=1.0))
        self.refused("plastic", lambda d: d["cases"][0]["steps"][2]["reference"]
                     ["work_segments"][0].update(strain_start=0.0))
        for change in (dict(stress_start_Pa=100e6, stress_end_Pa=100e6),
                       dict(regime="plastic_positive")):
            self.refused("plastic", lambda d: d["cases"][1]["steps"][1]["reference"]
                         ["work_segments"][0].update(change))
        self.refused("plastic", lambda d: d["cases"][0].update(
            reference_identities_exact=False))
        self.refused("plastic", lambda d: d["cases"][0]["scales"].update(stress_Pa=1.0))
        self.refused("plastic", lambda d: d["cases"][0]["metrics"].update(
            stress_error_scaled=1.0))
        self.refused("plastic", lambda d: d["cases"][0]["steps"].pop())

    def test_plastic_summary_plateau_subdivision_and_hardening_faults(self):
        self.refused("plastic", lambda d: d["case_summary"][0].update(
            final_stress_Pa=1.0))
        self.refused("plastic", lambda d: d["case_summary"][0].update(plastic_steps=99))
        self.refused("plastic", lambda d: d["summary"].update(
            max_stress_error_scaled=0.0))
        self.refused("plastic", lambda d: d["summary"].update(step_count=41))
        self.refused("plastic", lambda d: d["summary"]["seven_step_final"]["engine"].update(
            stored_energy_J_m3=1.0))
        self.refused("plastic", lambda d: d["cases"][2]["plateau_check"].update(
            dissipation_increment_J_m3=1.0))
        self.refused("plastic", lambda d: d["cases"][2]["plateau_check"].update(
            regime="plastic"))
        self.refused("plastic", lambda d: d["cases"][2]["plateau_check"].update(
            stress_change_scaled=1e-9))
        self.refused("plastic", lambda d: d["cases"][7]["subdivision_invariance"].update(
            stress_gap_scaled=1.0))
        self.refused("plastic", lambda d: d["cases"][7]["subdivision_invariance"].update(
            tangent_gap_scaled=1e-6))
        self.refused("plastic", lambda d: d["cases"][7].update(
            vertex_steps=[1, 2, 3, 4, 5, 6, 7]))
        self.refused("plastic", lambda d: d["hardening_comparison"]
                     ["differences_with_minus_without"].update(final_stress_Pa=0.0))
        self.refused("plastic", lambda d: d["hardening_comparison"]["with_hardening"].update(
            max_abs_stress_Pa=1.0))
        self.refused("plastic", lambda d: d["hardening_comparison"].update(
            path=[0.0, 0.0, 0.0, 0.0]))
        self.refused("plastic", lambda d: d["hardening_comparison"]["without_hardening"].update(
            plastic_tangents_Pa=[1.0]))

    def test_a_missing_plastic_result_stops_the_build(self):
        (self.root / build.SOURCES["plastic"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_chain_verdict_schema_thresholds_and_provenance_faults(self):
        self.refused("chain", lambda d: d["refinements"][0]["steps"][0].update(
            interface_displacement_m=9e-9))
        self.refused("chain", lambda d: d["refinements"][0]["steps"][0]["errors_scaled"].update(
            force_error_scaled=-1))
        self.refused("chain", lambda d: d["provenance"].update(sources_sha256="0" * 64))
        self.refused("chain", lambda d: d.update(passed=False))
        self.refused("chain", lambda d: d.update(verdict="FAIL"))
        self.refused("chain", lambda d: d.update(failures=["controle"]))
        self.refused("chain", lambda d: d.update(issues=["controle"]))
        self.refused("chain", lambda d: d.update(study="autre"))
        self.refused("chain", lambda d: d["units"].update(stress="MPa"))
        self.refused("chain", lambda d: d["thresholds"].update(force_error_scaled=0.5))
        self.refused("chain", lambda d: d["cases"].pop())
        self.refused("chain", lambda d: d["cases"][0].update(name="autre"))
        self.refused("chain", lambda d: d["cases"][0].update(reference_method="autre"))
        self.refused("chain", lambda d: d["cases"][0].update(reference_identities_exact=False))
        self.refused("chain", lambda d: d["provenance"].update(binary="autre"))
        self.refused("chain", lambda d: d["provenance"].update(binary_sha256="0"))
        self.refused("chain", lambda d: d["provenance"].update(sources_sha256="0"))
        self.refused("chain", lambda d: d["provenance"]["commands"].pop())
        self.refused("chain", lambda d: d["provenance"]["sources"].pop())
        self.refused("chain", lambda d: d["provenance"].update(blood_version=""))

    def test_chain_cycle_equilibrium_and_work_faults(self):
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["engine"].update(
            force_N=25000.0))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["reference"].update(
            displacement_m=0.004))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["engine"].update(
            reaction_left_N=-25000.0))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["engine"]["nodes"][1].update(
            u_m=0.003))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["engine"]["elements"][0].update(
            stress_Pa=1.0))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["engine"]["elements"][0].update(
            regime="elastic"))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2].update(
            regime_mismatch_count=1))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["errors_scaled"].update(
            force_error_scaled=1e-3))
        self.refused("chain", lambda d: d["cases"][0]["steps"][2]["equilibrium"].update(
            reaction_balance_scaled=1e-6))
        self.refused("chain", lambda d: d["cases"][1]["steps"][3]["engine"].update(
            trapezoid_work_J=29.0))
        self.refused("chain", lambda d: d["cases"][1]["steps"][3]["reference"].update(
            exact_segmented_work_J=97.0))
        self.refused("chain", lambda d: d["cases"][1]["steps"][1]["reference"]
                     ["work_segments"][0].update(work_J=53.0))
        self.refused("chain", lambda d: d["cases"][1].update(
            max_abs_trapezoid_increment_gap_J=47.0))
        self.refused("chain", lambda d: d["cases"][2]["steps"][7]["reference"].update(
            exact_segmented_work_J=260.0))
        self.refused("chain", lambda d: d["summary"]["cycle_deux_sections_final"]
                     ["reference"].update(exact_segmented_work_J=260.0))
        self.refused("chain", lambda d: d["case_summary"][2]["final"].update(
            exact_segmented_work_J=260.0))
        self.refused("chain", lambda d: d["cases"][6]["subdivision_invariance"].update(
            trapezoid_work_gap_J=0.0))

    def test_chain_refinement_and_yield_convention_faults(self):
        self.refused("chain", lambda d: d["refinements"].pop())
        self.refused("chain", lambda d: d["refinements"][0].update(element_count=5))
        self.refused("chain", lambda d: d["refinements"][0]["steps"][0]["errors_scaled"].update(
            force_error_scaled=1e-3))
        self.refused("chain", lambda d: d["refinements"][0]["metrics"].update(
            force_error_scaled=1.0))
        self.refused("chain", lambda d: d["refinements"][0]["steps"][1].update(
            plastic_indices=[0]))
        self.refused("chain", lambda d: d["refinements"][0]["steps"][0].update(
            series_tangent_N_m=1.0))
        self.refused("chain", lambda d: d["refinements"][0]["steps"][1].update(
            yield_boundary_eligible_element_count=0))
        self.refused("chain", lambda d: d["summary"].update(refinement_max_elements=128))
        self.refused("chain", lambda d: d["summary"].update(
            max_refinement_force_error_scaled=1.0))
        self.refused("chain", lambda d: d["summary"].update(
            yield_boundary_extra_plastic_count_max=1))
        self.refused("chain", lambda d: d["summary"].update(
            yield_boundary_element_tangent_error_scaled_max=1e-6))

        def gap(data):
            data["summary"]["work_quadrature"]["max_trapezoid_increment_gap_by_case"][
                "cycle_reference_grossier"] = 47.0
        self.refused("chain", gap)

    def test_a_missing_chain_result_stops_the_build(self):
        (self.root / build.SOURCES["chain"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_contact_report_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(thresholds_N=[1.0, 10.0]),
            lambda d: d["thresholds_N"].pop(),
            lambda d: d.update(binary_sha256="0" * 64),
            lambda d: d["sources"].pop("src/main.blood"),
            lambda d: d["sources"].update({"src/main.blood": "0" * 64}),
            lambda d: d["levels"].pop(),
            lambda d: d["levels"][0].update(elements=3),
            lambda d: d["levels"][0]["maxima"].pop("work_J"),
            lambda d: d["levels"][0]["maxima"].update(force_N=1e-6),
            lambda d: d["levels"][0]["maxima"].update(displacement_m=float("nan")),
            lambda d: d["levels"][0]["maxima"].update(complementarity_J=-1.0),
            lambda d: d["levels"][0]["steps"].pop(),
            lambda d: d["levels"][0]["steps"][1].update(load_each_N=2.5),
            lambda d: d["levels"][0]["steps"][1].update(u_m=[9e-7, 6e-7]),
            lambda d: d["levels"][0]["steps"][1].update(stop_forces_N=[1.0, 0.0]),
            lambda d: d["levels"][0]["steps"][1].update(reaction_N=-3.0),
            lambda d: d["levels"][0]["steps"][1].update(energy_J=2e-6),
            lambda d: d["levels"][0]["steps"][1].update(integrated_work_J=2e-6),
            lambda d: d["levels"][0]["steps"][5].update(stop_forces_N=[4.0, 15.0]),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("contact", change)

    def test_a_missing_contact_result_stops_the_build(self):
        (self.root / build.SOURCES["contact"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_finite_strain_report_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(binary_sha256="0" * 64),
            lambda d: d["sources"].pop("src/main.blood"),
            lambda d: d["sources"].update({"src/main.blood": "x"}),
            lambda d: d["ramps"].pop(),
            lambda d: d["ramps"][0].update(target_N=-1e6),
            lambda d: d["ramps"][0]["levels"].pop(),
            lambda d: d["ramps"][0]["levels"][0].update(intervals=5),
            lambda d: d["ramps"][0]["levels"][1].pop("order"),
            lambda d: d["ramps"][0]["levels"][1].update(order=1.5),
            lambda d: d["ramps"][0]["levels"][1].update(order=2.1),
            lambda d: d["ramps"][0]["levels"][0].update(work_J=0.0),
            lambda d: d["ramps"][0]["levels"][0].update(exact_energy_J=0.0),
            lambda d: d["ramps"][0]["levels"][0].update(end_displacement_m=0.0),
            lambda d: d["ramps"][0]["levels"][0].update(relative_work_error=0.0),
            lambda d: d["ramps"][0]["levels"][0].update(max_iterations=-1),
            lambda d: d["ramps"][0]["levels"][0].update(max_iterations=61),
            lambda d: d["ramps"][0]["levels"][0]["maxima"].pop("tangent_N_m"),
            lambda d: d["ramps"][0]["levels"][0]["maxima"].update(force_N=1.0),
            lambda d: d["ramps"][0]["levels"][0]["maxima"].update(displacement_m=1e-8),
            lambda d: d["ramps"][0]["levels"][0]["maxima"].update(stretch=-1.0),
            lambda d: d["ramps"][0]["levels"][0]["maxima"].update(tangent_N_m=float("nan")),
            lambda d: d["ramps"][0]["levels"][1].update(
                relative_work_error=d["ramps"][0]["levels"][0]["relative_work_error"]),
            lambda d: d["ramps"][1]["levels"][-1].update(end_displacement_m=-1.0),
            lambda d: d["ramps"][1]["levels"][-1].update(exact_energy_J=1.0),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("finite", change)

    def test_a_missing_finite_strain_result_stops_the_build(self):
        (self.root / build.SOURCES["finite"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_cohesive_report_mutations_stop_the_build(self):
        changes = [
            lambda d: d.update(binary_sha256="0" * 64),
            lambda d: d.update(binary_sha256="a" * 63),
            lambda d: d.update(binary_sha256="g" * 64),
            lambda d: d.pop("sources"),
            lambda d: d["sources"].pop("damage/src/main.blood"),
            lambda d: d["sources"].update({"benchmarks/cohesive/check.py": "0" * 64}),
            lambda d: d["sources"].update({"benchmarks/cohesive/check.py": "x"}),
            lambda d: d["sources"].update({"damage/examples/extra.py": "a" * 64}),
            lambda d: d["levels"].pop(),
            lambda d: d["levels"][0].update(sections=4),
            lambda d: d["levels"][0].pop("paths"),
            lambda d: d["levels"][0]["paths"].pop("midpoint"),
            lambda d: d["levels"][0]["paths"]["jump_to_failure"].update(steps=5),
            lambda d: d["levels"][0]["paths"]["midpoint"].update(steps=12),
            lambda d: d["levels"][0]["paths"]["midpoint"]["maxima"].pop("balance_j"),
            lambda d: d["levels"][0]["paths"]["midpoint"]["maxima"].update(force_n=1e-6),
            lambda d: d["levels"][0]["paths"]["midpoint"]["maxima"].update(force_n=-1.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["maxima"].update(damage=float("nan")),
            lambda d: d["levels"][0]["paths"]["midpoint"]["maxima"].update(balance_j=1e-9),
            lambda d: d["levels"][0]["paths"]["midpoint"].update(final_dissipation_J=1.0),
            lambda d: d["levels"][0]["paths"]["midpoint"].update(final_work_J=0.0),
            lambda d: d["levels"][0]["paths"]["midpoint"].pop("history"),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"].pop(),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].pop("work_J"),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(work_J=0.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(damage=0.5),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(force_N=400.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(dissipated_J=0.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(stored_J=0.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(displacement_m=0.0),
            lambda d: d["levels"][0]["paths"]["midpoint"]["history"][3].update(opening_m=0.0),
            lambda d: d["levels"][0]["paths"]["partial_reloads"]["history"][1].update(force_N=700.0),
            lambda d: d["levels"][0]["paths"]["partial_reloads"]["history"].reverse(),
            lambda d: d["levels"][0]["paths"]["subdivide_1"]["history"][1].update(force_N=999.0),
            lambda d: d["levels"][0]["paths"]["jump_to_failure"]["history"][1].update(force_N=100.0),
            lambda d: d["levels"][0]["paths"]["subdivide_2"].update(history=[]),
            lambda d: d["levels"][0]["paths"]["subdivide_64"].update(steps=1024),
            lambda d: d["levels"][0]["paths"]["subdivide_64"].update(final_work_J=0.4),
            lambda d: d["levels"][1]["paths"]["midpoint"]["history"][3].update(damage=0.5),
            lambda d: d["levels"][2]["paths"]["jump_to_failure"]["history"][1].update(force_N=100.0),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused("cohesive", change)

    def test_cohesive_source_mismatch_stops_the_build(self):
        path = self.root / "benchmarks/cohesive/check.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("changed\n", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            build.render(self.root)

    def test_cohesive_report_accepts_regenerated_fingerprints_and_rounding(self):
        def change(data):
            data["binary_sha256"] = "e" * 64
            data["sources"]["benchmarks/cohesive/check.py"] = "f" * 64
            data["levels"][0]["paths"]["midpoint"]["maxima"]["force_n"] = 1e-12
            data["levels"][0]["paths"]["jump_to_failure"]["maxima"]["displacement_m"] = 0.0

        self.edit("cohesive", change)
        page = build.render(self.root)
        self.assertIn("e" * 16, page)
        self.assertIn("f" * 16, page)
        self.assertEqual(Page(page).errors, [])

    def test_a_missing_cohesive_result_stops_the_build(self):
        (self.root / build.SOURCES["cohesive"][0]).unlink()
        with self.assertRaisesRegex(SystemExit, "résultat absent"):
            build.render(self.root)

    def test_contact_and_finite_reports_accept_regenerated_fingerprints_and_rounding(self):
        def change_contact(data):
            data["binary_sha256"] = "a" * 64
            data["sources"]["src/main.blood"] = "b" * 64
            data["levels"][0]["maxima"]["force_N"] = 1e-12
            data["levels"][0]["maxima"]["energy_J"] = 0.0

        def change_finite(data):
            data["binary_sha256"] = "c" * 64
            data["sources"]["src/main.blood"] = "d" * 64
            data["ramps"][0]["levels"][-1]["maxima"]["tangent_N_m"] = 5e-4
            data["ramps"][1]["levels"][-1]["maxima"]["force_N"] = 2e-4

        self.edit("contact", change_contact)
        self.edit("finite", change_finite)
        page = build.render(self.root)
        self.assertIn("a" * 16, page)
        self.assertIn("c" * 16, page)
        self.assertEqual(Page(page).errors, [])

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


class SpatialOnly(unittest.TestCase):
    """Contrôle léger de la section spatiale sans construire toute la page."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for key in ("spatial", "spatial_note", "spatial_h8"):
            path = build.SOURCES[key][0]
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, self.root / path)

    def render(self):
        return build.spatial_study(build.Doc(self.root))

    def edit_h8(self, change):
        path = self.root / build.SOURCES["spatial_h8"][0]
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_spatial_section_renders_the_fifth_level_separately(self):
        text = self.render()
        page = Page(text)
        self.assertEqual(page.errors, [])
        self.assertIn("quatre maillages", text)
        self.assertIn("Cinquième niveau à huit millimètres", text)
        self.assertIn("python/studies/notched_beam/mesh_refinement/h8_direct.json", text)
        self.assertIn(">2\u202f398,39</data>", text)
        self.assertIn(">2\u202f433</data>", text)
        self.assertIn(">1500 s</data>", text)
        self.assertIn(">1,754 mJ</data>", text)
        self.assertIn("fraction 0,95", text)
        self.assertIn("fraction 1,0", text)
        self.assertIn("ni convergence spatiale ni validation expérimentale", text)

    def test_spatial_h8_mutations_stop_the_section(self):
        for index, change in enumerate(H8_CHANGES):
            with self.subTest(mutation=index):
                path = self.root / build.SOURCES["spatial_h8"][0]
                original = path.read_bytes()
                try:
                    self.edit_h8(change)
                    with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
                        self.render()
                finally:
                    path.write_bytes(original)
        path = self.root / build.SOURCES["spatial"][0]
        original = path.read_bytes()
        try:
            data = json.loads(original)
            data["protocol"]["historical_binary_sha256"] = "0" * 64
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
                self.render()
        finally:
            path.write_bytes(original)


class MemoryDoc(build.Doc):
    """Doc en mémoire : aucune copie ni écriture sur disque."""

    def __init__(self, root=ROOT):
        super().__init__(root)
        self.overrides = {}

    def text(self, key):
        if key in self.overrides:
            return self.overrides[key]
        return super().text(key)


class UncertaintyOnly(unittest.TestCase):
    """Contrôle pur de la section de confrontation et de son rejeu."""

    def render(self, change=None, overrides=None):
        doc = MemoryDoc()
        if change is not None:
            data = json.loads((ROOT / build.SOURCES["uncertainty"][0]).read_text(encoding="utf-8"))
            change(data)
            doc.overrides["uncertainty"] = json.dumps(data)
        for key, value in (overrides or {}).items():
            doc.overrides[key] = value
        return build.uncertainty_study(doc)

    def refused(self, change=None, overrides=None):
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            self.render(change, overrides)

    def test_uncertainty_section_renders_aggregates_and_public_links(self):
        text = self.render()
        page = Page(text)
        self.assertEqual(page.errors, [])
        self.assertNotIn("<svg", text)
        for chunk in page.prose:
            left = re.sub(NAMES, "", chunk)
            self.assertIsNone(re.search(r"\d", left), chunk.strip())
        for pattern in (r"/(?:home|Users|root)/", r"\.t3\b", r"\.claude", r"\.agents",
                        r"[\w.+-]+@[\w-]+\.\w+", r"cast3m_data", r"\bGOAL(?:\.md)?\b"):
            self.assertIsNone(re.search(pattern, text), pattern)
        for expected in (
                "python/studies/notched_beam/uncertainty/results.json",
                "python/studies/notched_beam/uncertainty/README.md",
                "python/studies/notched_beam/uncertainty/provenance.json",
                "python/studies/notched_beam/uncertainty/replay/README.md",
                "python/studies/notched_beam/uncertainty/replay/replay.py",
                "python/studies/notched_beam/uncertainty/replay/minimal_histories.json",
                "Calage <code>Ep134</code>", "à l'écart des contrôles",
                "rapport d'épaisseur", "presque exactement le pic mesuré",
                "hors du domaine", "aucune extrapolation",
                ">101</data> points", "interpolation linéaire",
                "interéprouvettes", "incertitude instrumentale",
                "indisponibles et non estimées", "Aucune courbe individuelle",
                ">8</data> mm", "isolé", "diagnostics hérités",
                "Aucun ordre de convergence", "convergence spatiale",
                "sensibilité numérique", "pas de charge",
                "report_identical_to_results_json: true",
                "python3 -I python/studies/notched_beam/uncertainty/replay/replay.py",
                "zenodo.24785838.zip",
                "10.5281/zenodo.24785838", "CC BY 4.0", "10.1002/nag.2180"):
            self.assertIn(expected, text)

    def test_energy_conformity_and_interior_peak_qualification_match_json(self):
        raw = json.loads((ROOT / build.SOURCES["uncertainty"][0]).read_text(encoding="utf-8"))
        text = self.render()
        flat = re.sub(r"\s+", " ", text)
        controls = raw["controls"]
        levels = raw["numerical_sensitivity"]["mesh"][0]["levels"]
        h20 = controls["Ep121-h20-direct"]
        self.assertIs(h20["predicted_peak_is_boundary"], True)
        self.assertIs(h20["diagnostics"]["meets_documented_diagnostics"], True)
        self.assertIs(h20["diagnostics"]["energy_global_gap_within_5pct"], True)
        self.assertIn("n'est qu'une borne inférieure de pic ; sa conformité énergétique", flat)
        self.assertIn(
            'data-p="controls/Ep121-h20-direct/diagnostics/energy_max_gap_rel_stored_over_path"',
            flat)
        interior = [level for level in levels if not level["predicted_peak_is_boundary"]]
        qualifying = [level for level in interior
                      if controls[level["label"]]["diagnostics"]["meets_documented_diagnostics"]]
        self.assertEqual([level["label"] for level in qualifying], ["Ep121-h10-direct"])
        self.assertIn("Parmi les trois niveaux à pic intérieur, seul h = ", flat)
        self.assertIn('data-p="numerical_sensitivity/mesh/0/levels/3/h_m"', flat)
        named = flat.split("les niveaux à h = ", 1)[1].split("dépassent le critère global", 1)[0]
        self.assertIn('data-p="numerical_sensitivity/mesh/0/levels/1/h_m"', named)
        self.assertIn('data-p="numerical_sensitivity/mesh/0/levels/2/h_m"', named)
        global_gap = flat.split("dépassent le critère global", 1)[1].split(
            "tout en restant", 1)[0]
        self.assertIn(
            'data-p="controls/Ep121-h15-direct/diagnostics/energy_max_gap_rel_stored_over_path"',
            global_gap)
        self.assertIn(
            'data-p="controls/Ep121-h12p5-direct/diagnostics/energy_max_gap_rel_stored_over_path"',
            global_gap)
        block = re.search(r'<table><caption>Sensibilité spatiale.*?</table>', text, re.S)
        self.assertIsNotNone(block)
        for index, level in enumerate(levels):
            row = next((line for line in re.findall(r"<tr>.*?</tr>", block.group(0), re.S)
                        if f'levels/{index}/h_m"' in line), None)
            self.assertIsNotNone(row)
            expected = ("conformes" if controls[level["label"]]["diagnostics"]
                        ["meets_documented_diagnostics"] else "écart global signalé")
            self.assertIn(f"<td>{expected}</td>", row)
        for wrong in ("Seul le niveau de référence satisfait",
                      "les deux niveaux grossiers dépassent"):
            self.assertNotIn(wrong, flat)

    def test_uncertainty_mutations_stop_the_section(self):
        changes = [
            lambda d: d.update(schema="autre"),
            lambda d: d.update(non_blind=False),
            lambda d: d["specimen_roles"].update(Ep134="control"),
            lambda d: d["criteria"]["common_domain_metrics"].update(grid_points=100),
            lambda d: d["criteria"]["common_domain_metrics"].update(extrapolation=True),
            lambda d: d["criteria"]["documented_diagnostic_flags_inherited"].update(
                global_absolute_relative_energy_gap_max=0.1),
            lambda d: d["criteria"].update(predictive_accuracy_pass_fail_threshold=0.1),
            lambda d: d["inputs"].update(provenance_manifest_sha256="0" * 64),
            lambda d: d["solver_fingerprints"].update(
                {"Ep121-h8-direct": d["solver_fingerprints"]["Ep121-h10-direct"]}),
            lambda d: d["calibration_ep134"].update(separate_from_controls=False),
            lambda d: d["calibration_ep134"].update(matches_preserved_fit_report=False),
            lambda d: d["calibration_ep134"]["parameters_recomputed_from_ep134_peak_only"].update(
                scale=0.5),
            lambda d: d["calibration_ep134"]["case"].update(
                calibration_peak_is_imposed_by_fit=False),
            lambda d: d["calibration_ep134"]["case"]["coverage"].update(
                observed_peak_outside_common_m=0.0),
            lambda d: d["controls"]["Ep235-h10-direct"].update(source_sha256="0" * 64),
            lambda d: d["controls"]["Ep235-h10-direct"].update(relative_peak_error=0.0),
            lambda d: d["controls"]["Ep235-h10-direct"]["coverage"].update(
                observed_peak_in_common_domain="outside_above"),
            lambda d: d["controls"]["Ep235-h10-direct"].update(
                thickness_ratio_ep235_over_ep134=1.0),
            lambda d: d["controls"]["Ep235-h10-direct"].update(
                ep134_thickness_scaled_peak_N=1.0),
            lambda d: d["controls"]["Ep121-h10-direct"]["coverage"].update(
                observed_peak_outside_common_m=0.0),
            lambda d: d["controls"]["Ep121-h10-direct"]["diagnostics"].update(
                energy_global_gap_within_5pct=False),
            lambda d: d["controls"]["Ep121-h10-pcg"].update(
                common_domain_metrics=dict(
                    d["controls"]["Ep121-h10-direct"]["common_domain_metrics"], rms_N=0.0)),
            lambda d: d["numerical_sensitivity"]["solver_method"][0].update(
                peak_force_difference_pcg_minus_direct_N=1.0),
            lambda d: d["numerical_sensitivity"]["mesh"][0]["levels"][0].update(h_m=0.03),
            lambda d: d["numerical_sensitivity"]["mesh"][0].update(
                predicted_peak_range_all_levels_N=1.0),
            lambda d: d["numerical_sensitivity"]["mesh"][0].update(
                levels_meeting_documented_diagnostics_h_m=[0.01, 0.0125]),
            lambda d: d["numerical_sensitivity"]["changed_solver_isolated"][0].update(
                changed_solver_sha256=d["solver_fingerprints"]["Ep121-h10-direct"]),
            lambda d: d["numerical_sensitivity"]["changed_solver_isolated"][0].update(
                peak_force_difference_changed_minus_baseline_N=0.0),
            lambda d: d["numerical_sensitivity"]["load_step"][0]["grids"][1].update(n_steps=27),
            lambda d: d["numerical_sensitivity"]["load_step"][0].update(
                peak_force_difference_refined_minus_baseline_N=0.0),
            lambda d: d["experimental_group_dispersion"]["groups"][0].update(n_specimens=1),
            lambda d: d["experimental_group_dispersion"]["groups"][0]["peak_force_N"].update(
                coefficient_of_variation=0.0),
            lambda d: d["experimental_group_dispersion"]["criteria"].update(
                individual_curves_published=True),
            lambda d: d["experimental_group_dispersion"]["groups"][6].update(n_specimens=3),
            lambda d: d["repeatability"].update(comparable_repetitions_available=True),
            lambda d: d["experimental_uncertainty"].update(available=True),
            lambda d: d["instrumental_uncertainty"].update(estimated=True),
            lambda d: d["experimental_uncertainty"].update(
                reason=d["instrumental_uncertainty"]["reason"]),
            lambda d: d["limitations"].pop(),
            lambda d: d["limitations"].__setitem__(0, "autre"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused(change)

    def test_uncertainty_note_and_replay_tampering_stop_the_section(self):
        note = (ROOT / build.SOURCES["uncertainty_note"][0]).read_text(encoding="utf-8")
        replay_note = (ROOT / build.SOURCES["uncertainty_replay_note"][0]).read_text(
            encoding="utf-8")
        replay_code = (ROOT / build.SOURCES["uncertainty_replay"][0]).read_text(
            encoding="utf-8")
        self.refused(overrides={
            "uncertainty_note": note.replace("between-specimen", "other")})
        self.refused(overrides={
            "uncertainty_note": note.replace("No extrapolation", "Extrapolation")})
        self.refused(overrides={
            "uncertainty_replay_note": replay_note.replace(
                "report_identical_to_results_json: true",
                "report_identical_to_results_json: false")})
        self.refused(overrides={
            "uncertainty_replay_note": replay_note.replace(
                "842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859",
                "0" * 64)})
        self.refused(overrides={
            "uncertainty_replay": replay_code.replace("840fc43072393531", "0000000000000000")})
        prov = json.loads((ROOT / build.SOURCES["uncertainty_provenance"][0]).read_text(
            encoding="utf-8"))
        prov["inputs"]["Ep121-h8-direct"]["solver_sha256"] = "0" * 64
        self.refused(overrides={"uncertainty_provenance": json.dumps(prov)})

    def test_missing_uncertainty_inputs_stop_the_section(self):
        with self.assertRaisesRegex(SystemExit, "absent"):
            build.uncertainty_study(type("MissingDoc", (build.Doc,), {
                "text": lambda self, key: (_ for _ in ()).throw(SystemExit("résultat absent"))
            })(ROOT))


class H8RefinementOnly(unittest.TestCase):
    """Contrôle pur de la section de raffinement emboîté à huit millimètres."""

    def render(self, key=None, change=None):
        doc = MemoryDoc()
        if key is not None:
            data = json.loads((ROOT / build.SOURCES[key][0]).read_text(encoding="utf-8"))
            change(data)
            doc.overrides[key] = json.dumps(data)
        return build.h8_refinement(doc)

    def refused(self, key, change):
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            self.render(key, change)

    def test_h8_section_renders_public_proofs_and_limits(self):
        text = self.render()
        page = Page(text)
        self.assertEqual(page.errors, [])
        for pattern in (r"/(?:home|Users|root)/", r"\.t3\b", r"\.claude", r"\.agents",
                        r"[\w.+-]+@[\w-]+\.\w+", r"T3-P6-worker",
                        r"attestation_operator", r"stderr_text"):
            self.assertIsNone(re.search(pattern, text), pattern)
        for chunk in page.prose:
            left = re.sub(NAMES, "", chunk)
            self.assertIsNone(re.search(r"\d", left), chunk.strip())
        for expected in (
                'data-s="h8_bisect1"', 'data-s="h8_bisect2"', 'data-s="h8_bisect3"',
                'data-p="energy_and_drop_checks/baseline_final/work_gap_J"',
                'data-p="energy_and_drop_checks/baseline_final/gap_rel_stored"',
                'data-p="pair_bisect1_to_bisect2/work_gap_J_max_relative_difference"',
                'data-p="failure_diagnostic/alternation_counter/used"',
                'data-p="failure_diagnostic/alternation_counter/limit"',
                'data-p="failure_diagnostic/newton_correction_cap/used"',
                'data-p="failure_diagnostic/newton_correction_cap/limit"',
                "Raffinement emboîté du pas de charge à huit millimètres",
                "Le bilan énergétique n'est pas monotone",
                "Aucune extrapolation vers zéro n'est permise",
                "L'écart absolu maximal de dommage entre",
                "passent la stabilité mais échouent la convergence",
                "échoue aux deux seuils",
                "résidus sans dimension",
                "plafond Newton",
                "distinct du compteur d'alternance",
                "validation expérimentale ou structurelle",
                "sans sortie vérifiable", "aucune relance n'est autorisée"):
            self.assertIn(expected, text)
        self.assertNotIn("Le dommage local n'est pas unique", text)
        self.assertNotIn("Aucune branche nodale unique n'est établie", text)

    def test_h8_mutations_stop_the_section(self):
        changes = [
            ("h8_bisect1", lambda d: d["frozen_protocol_unchanged"].update(
                thresholds_modified=True)),
            ("h8_bisect1", lambda d: d["prefix_up_to_0_90"].update(fraction_count=17)),
            ("h8_bisect1", lambda d: d["energy_and_drop_checks"]["baseline_final"].update(
                work_gap_J=0.001)),
            ("h8_bisect1", lambda d: d["energy_and_drop_checks"]["baseline_final"].update(
                gap_rel_stored=0.04)),
            ("h8_bisect1", lambda d: d["energy_and_drop_checks"]["bisect_dominant_drop"].update(
                drop_N=1.0)),
            ("h8_bisect1", lambda d: d["energy_and_drop_checks"]["bisect_dominant_drop"].update(
                grid_resolution=0.00625)),
            ("h8_bisect1", lambda d: d["successive_pair_reference_to_bisect1"]["amplitude"].update(
                stability_pass=False)),
            ("h8_bisect1", lambda d: d["successive_pair_reference_to_bisect1"]["amplitude"].update(
                convergence_pass=True)),
            ("h8_bisect1", lambda d: d["successive_pair_reference_to_bisect1"]
             ["convergence_failing_fields"]["work_trapezoid_J"].update(
                 max_relative_difference=0.06)),
            ("h8_bisect1", lambda d: d["successive_pair_reference_to_bisect1"]
             ["convergence_failing_fields"]["work_trapezoid_J"].update(
                 max_relative_difference=0.005)),
            ("h8_bisect1", lambda d: d["frozen_verdict"].update(global_pass=True)),
            ("h8_bisect1", lambda d: d["local_field_comparison"]["field_maxima"]["damage"]
             ["mirrored"].update(value=0.5)),
            ("h8_bisect2", lambda d: d["localization_only"]["dominant_drop"].update(
                grid_resolution_within_target=True)),
            ("h8_bisect2", lambda d: d["localization_only"].update(target_reached=True)),
            ("h8_bisect2", lambda d: d["work_balance_and_gaps"]["gap_evolution"].update(
                monotonic_toward_zero=True)),
            ("h8_bisect2", lambda d: d["pair_bisect1_to_bisect2"].update(
                work_gap_J_max_relative_difference=0.0)),
            ("h8_bisect2", lambda d: (
                d["pair_bisect1_to_bisect2"].update(
                    work_gap_J_max_relative_difference=0.04),
                d["work_balance_and_gaps"]["gap_evolution"].update(
                    pair12_work_gap_J_max_relative_difference=0.04))),
            ("h8_bisect2", lambda d: d["pair_bisect1_to_bisect2"]["amplitude"].update(
                convergence_pass=False)),
            ("h8_bisect2", lambda d: d["conclusion"].update(
                stability_or_convergence_or_validation_claimed=True)),
            ("h8_bisect2", lambda d: d["local_field_comparisons"]["bisect2_vs_bisect1"]
             ["field_maxima"]["damage"]["mirrored"].update(value=0.0)),
            ("h8_bisect3", lambda d: d.update(outcome="accepted")),
            ("h8_bisect3", lambda d: d["run_refusal"].update(stdout_size_bytes=1)),
            ("h8_bisect3", lambda d: d["run_refusal"].update(accepted_steps=1)),
            ("h8_bisect3", lambda d: d["run_refusal"].update(solver_returncode=2)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"].update(
                residual_after_displacement_allowance=1e-10)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"].update(newton_count=49)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"].update(
                alternation_and_newton_cap_distinct=False)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"].update(residual_units="Pa")),
            ("h8_bisect3", lambda d: d["failure_diagnostic"]["alternation_counter"].update(
                limit=50)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"]["newton_correction_cap"].update(
                limit=49)),
            ("h8_bisect3", lambda d: d["failure_diagnostic"]["newton_correction_cap"].update(
                used=49)),
            ("h8_bisect3", lambda d: d["failure_diagnostic_scope"].update(
                preceding_planned_fraction_count=25)),
            ("h8_bisect3", lambda d: d["failure_diagnostic_scope"]["not_inferred"].remove(
                "localization")),
            ("h8_bisect3", lambda d: d["last_accepted_localization"].update(target_reached=True)),
            ("h8_bisect3", lambda d: d["conclusion"].update(bisect3_accepted=True)),
        ]
        for index, (key, change) in enumerate(changes):
            with self.subTest(mutation=index, key=key):
                self.refused(key, change)


class Tie2dOnly(unittest.TestCase):
    """Contrôle pur de la section du tirant élastique non affine."""

    def render(self, change=None):
        doc = MemoryDoc()
        if change is not None:
            data = json.loads((ROOT / build.SOURCES["tie2d_proof"][0]).read_text(
                encoding="utf-8"))
            change(data)
            doc.overrides["tie2d_proof"] = json.dumps(data)
        return build.tie2d_nonaffine(doc)

    def refused(self, change):
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            self.render(change)

    def test_tie2d_section_renders_proof_without_validation_claim(self):
        text = self.render()
        page = Page(text)
        self.assertEqual(page.errors, [])
        for pattern in (r"/(?:home|Users|root)/", r"\.t3\b", r"\.claude", r"\.agents",
                        r"[\w.+-]+@[\w-]+\.\w+", r"T3-P6-worker",
                        r"attestation_operator", r"stderr_text"):
            self.assertIsNone(re.search(pattern, text), pattern)
        for chunk in page.prose:
            left = re.sub(NAMES, "", chunk)
            self.assertIsNone(re.search(r"\d", left), chunk.strip())
        for expected in (
                'data-s="tie2d_proof"',
                "Tirant T3 armé : contrôle élastique non affine",
                "six cas réels", "× deux domaines",
                "dommage nul est imposé par la loi élastique",
                "recharges non affines",
                "ne démontrent aucun ordre de convergence spatiale",
                "ni une validation expérimentale ni une validation structurelle"):
            self.assertIn(expected, text)
        self.assertNotIn("aucun dommage ni aucune dissipation ne sont mesurés", text)

    def test_tie2d_mutations_stop_the_section(self):
        changes = [
            lambda d: d["interpretation"].update(convergence_order_proven=True),
            lambda d: d["interpretation"].update(experimental_validation=True),
            lambda d: d["interpretation"].update(elastic_only=False),
            lambda d: d["criteria"].update(nonaffinity_min=0.2),
            lambda d: d["study"].update(passed=False),
            lambda d: d["study"].update(failures=1),
            lambda d: d["cases"][0].update(nonaffinity=1e-5),
            lambda d: d["cases"][3].update(nonaffinity=1e-3),
            lambda d: d["cases"][0].update(passed=False),
            lambda d: d["cases"][0]["elasticity"].update(all_steel_regime_elastic=False),
            lambda d: d["cases"][0]["elasticity"].update(max_abs_steel_plastic_strain=1e-6),
            lambda d: d["cases"][0]["elasticity"].update(max_damage=1e-6),
            lambda d: d["cases"][0]["elasticity"].update(max_kappa=1e-6),
            lambda d: d["cases"][1]["elasticity"].update(max_abs_steel_strain=1.0),
            lambda d: d["cases"][1].update(max_ratio=2.0),
            lambda d: d["study"]["energies_J"]["trapezoid"].update(L1=0.5),
            lambda d: d["study"]["energies_J"]["rectangle"].update(L2=0.535),
            lambda d: d["study"]["pairs"][0].update(abs_difference_over_tolerance=2.0),
        ]
        for index, change in enumerate(changes):
            with self.subTest(mutation=index):
                self.refused(change)


class ExploratoryOnly(unittest.TestCase):
    """Contrôle pur de l'extension exploratoire Wu et bilan énergie-travail du niveau h = 8 mm."""

    def render(self, overrides=None):
        doc = MemoryDoc()
        doc.overrides.update(overrides or {})
        return build.exploratory_studies(doc)

    def json_override(self, key, change):
        data = json.loads((ROOT / build.SOURCES[key][0]).read_text(encoding="utf-8"))
        change(data)
        return {key: json.dumps(data)}

    def refused(self, overrides):
        with self.assertRaisesRegex(SystemExit, "ne soutiennent plus"):
            self.render(overrides)

    def test_exploratory_section_renders_separate_sources_and_limits(self):
        text = self.render()
        page = Page(text)
        self.assertEqual(page.errors, [])
        for chunk in page.prose:
            left = re.sub(NAMES, "", chunk)
            self.assertIsNone(re.search(r"\d", left), chunk.strip())
        for pattern in (r"/(?:home|Users|root)/", r"\.t3\b", r"\.claude", r"\.agents",
                        r"[\w.+-]+@[\w-]+\.\w+", r"\bphase\d+(?:_\w+)*\b",
                        r"\b[0-9a-f]{32,}\b", r"\b[A-Z]{3}\d{1,2}(?:_\w+)*\b"):
            self.assertIsNone(re.search(pattern, text), pattern)
        for benign in ("phase sans chiffre", "H1_0_10", "bisect-1", "h = 8 mm",
                       "r_k_min", "article/exploratory_notice.md"):
            self.assertIsNone(build.PRIVATE_PATH_PATTERN.search(benign), benign)
            self.assertIsNone(build.INDIVIDUAL_ID_PATTERN.search(benign), benign)
        self.assertIsNotNone(build.PRIVATE_PATH_PATTERN.search("phase" + "9_rapport"))
        self.assertIsNotNone(build.INDIVIDUAL_ID_PATTERN.search("ST" + "N99_suite"))
        for expected in (
                "10.26190/unsworks/23066",
                "article/wu_elastic_source.json",
                "article/exploratory_aggregates.json",
                "article/exploratory_notice.md",
                'data-p="wu/h1_0_10/r_k_min"',
                'data-p="wu/h3_0_10/r_k_max"',
                'data-p="wu/h1_10_pcr_high_shrinkage/r_k_min"',
                'data-p="wu/h1_10_pcr_high_shrinkage/r_k_max"',
                'data-p="wu/h1_10_pcr_high_shrinkage/load_10kn_fraction_of_pcr_min"',
                'data-p="wu/h1_10_pcr_low_shrinkage/r_k_min"',
                'data-p="wu/h1_10_pcr_low_shrinkage/r_k_max"',
                "-1,77", "2,26", "faible retrait",
                'data-p="h8/min_margin_M_minus_B_J"',
                'data-p="h8/work_J/quadrature_difference"',
                'data-p="h8/work_J/states_difference"',
                "volume net du béton sur le",
                "agrégée <code>R_K</code>", "du signe observé", "de <code>Pcr</code>",
                "supposée centrée par déduction géométrique",
                "sous cette hypothèse", "durée de la série à retrait élevé",
                "non aveugle et non indépendante",
                "aucune validation expérimentale ou structurelle",
                "aucune reproductibilité publique de données absentes",
                "sous les seules hypothèses <code>H_R</code>",
                "<code>H_D</code> (dissipation supplémentaire hors fissuration positive ou nulle)",
                "Indépendamment de <code>H_R</code> et <code>H_D</code>",
                "décomposition descriptive",
                "identité arithmétique sur les états",
                "porte sur les sous-pas vrais et leur statut <code>cohérent</code>",
                "plateaux fermés",
                "ne mesure aucune dissipation physique",
                "ne prouve ni stabilité, ni convergence",
                "du niveau <code>h = 8 mm</code>",
                "Les repères historiques restent conservés",
                "refusée par le solveur",
                "dernier intervalle accepté reste celui de <code>bisect-2</code>",
                "Décomposition descriptive du travail trapézoïdal (J)",
                'data-p="t3_nonaff_plast/rectangle_analytic/w_exact_J"',
                'data-p="t3_nonaff_plast/spatial_225mm/status"',
                'data-p="t3_nonaff_plast/step_invariance_L1/max_delta_inv"',
                'data-p="t3_nonaff_plast/quadrature/status"',
                "R-L1-G1", "T-L0-G1", "T-L1-G1", "T-L2-G1", "T-L1-G2", "T-L1-G4",
                "ACCORD_SPATIAL_DANS_TOLERANCE",
                "INVARIANT_AU_PAS_DANS_LA_TOLERANCE",
                "BORNE_QUADRATURE_RESPECTEE",
                "vérification numérique uniquement dans les tolérances préenregistrées",
                "aucun essai expérimental n&#x27;est comparé",
                "ne démontre aucun ordre de convergence",
                "Béton élastique sans fissuration et acier élastoplastique en adhérence parfaite",
                "p_obs restant purement descriptif",
                "maillage non tensoriel, concentrations aux extrémités de barre et bords inclinés non résolues",
                "invariant exact exclu de la preuve spatiale",
                "ΔE_total = ½ U ΔR_x",
                "invariance au pas sous charge monotone sans décharge",
                "un seuil plastique dans un pas ou un échec Newton pourrait produire FAIL ou NON_CONCLUANT sans prouver l&#x27;absence d&#x27;équilibre",
                "borne individuelle",
                "à titre purement descriptif",
                "Plafond du solveur à 256 nœuds",
                "ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy"):
            self.assertIn(expected, text)
        self.assertNotIn("platen fermés", text)
        self.assertNotIn("<code>coherent</code>", text)

    def test_exploratory_source_and_aggregate_mutations_stop_the_section(self):
        agg = "exploratory_aggregates"
        src = "wu_public_source"
        changes = [
            (agg, lambda d: d.update(schema="autre")),
            (agg, lambda d: d.update(kind="autre")),
            (agg, lambda d: d.update(public_replay_available=True)),
            (agg, lambda d: d.update(raw_report_published=True)),
            (agg, lambda d: d.update(private_paths_or_fingerprints=True)),
            (agg, lambda d: d.update(raw_report={"path": "absent"})),
            (agg, lambda d: d["wu"].update(conditions=3)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_k_min=-0.01)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_k_max=0.01)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_eps_max=0.01)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_k_min=-0.01)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_k_max=0.01)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_eps_min=0.01)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_k_min=0.12)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_k_max=0.24)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_eps_min=-0.19)),
            (agg, lambda d: d["wu"]["h1_0_10"].update(r_eps_max=-0.08)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_k_min=0.16)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_k_max=0.21)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_eps_min=-0.17)),
            (agg, lambda d: d["wu"]["h3_0_10"].update(r_eps_max=-0.14)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(r_k_min=-0.29)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(r_k_max=-0.26)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(r_eps_min=0.35)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(r_eps_max=0.40)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(
                load_10kn_fraction_of_pcr_min=0.80)),
            (agg, lambda d: d["wu"]["h1_10_pcr_high_shrinkage"].update(
                load_10kn_fraction_of_pcr_max=0.80)),
            (agg, lambda d: d["wu"]["h1_10_pcr_low_shrinkage"].update(r_k_min=-0.02)),
            (agg, lambda d: d["wu"]["h1_10_pcr_low_shrinkage"].update(r_k_max=0.03)),
            (agg, lambda d: d["wu"].update(h3_10_pcr_invariant=False)),
            (agg, lambda d: d["wu"].update(h2_identical_to_h1=False)),
            (agg, lambda d: d["wu"].update(averaging=True)),
            (agg, lambda d: d["wu"].update(calibration=True)),
            (agg, lambda d: d["wu"].update(validation=True)),
            (agg, lambda d: d["wu"].update(causality=True)),
            (agg, lambda d: d["wu"].update(blind=True)),
            (agg, lambda d: d["wu"].update(retrospective=False)),
            (agg, lambda d: d["wu"]["limits"].update(repetitions=1)),
            (agg, lambda d: d["wu"]["limits"].update(uncertainties_documented=True)),
            (agg, lambda d: d["wu"]["limits"].update(origin_equation_a1_computed_not_lvdt=False)),
            (agg, lambda d: d["wu"]["limits"].update(origin_tabulated_mismatch_conditions=1)),
            (agg, lambda d: d["wu"]["limits"].update(prism_length_m=1.2)),
            (agg, lambda d: d["wu"]["limits"].update(transfer_length_max_m=0.1)),
            (agg, lambda d: d["wu"]["limits"].update(
                gauge_centering_deduced_from_geometry=False)),
            (agg, lambda d: d["wu"]["limits"].update(
                gauge_centering_instrumentally_confirmed=True)),
            (agg, lambda d: d["wu"]["limits"].update(extra=1)),
            (agg, lambda d: d["h8"].update(window_min=0.8)),
            (agg, lambda d: d["h8"].update(substeps_total=7)),
            (agg, lambda d: d["h8"].update(substeps_bisect1=4)),
            (agg, lambda d: d["h8"].update(energy_recomposition_states=9)),
            (agg, lambda d: d["h8"].update(reaction_controls=9)),
            (agg, lambda d: d["h8"].update(energy_recomposition_all_pass=False)),
            (agg, lambda d: d["h8"].update(reaction_controls_all_pass=False)),
            (agg, lambda d: d["h8"].update(closed_platens=6)),
            (agg, lambda d: d["h8"].update(open_platens=1)),
            (agg, lambda d: d["h8"].update(all_coherent=False)),
            (agg, lambda d: d["h8"].update(incompatible_count=1)),
            (agg, lambda d: d["h8"].update(indeterminate_count=1)),
            (agg, lambda d: d["h8"].update(min_M_J=-1e-7)),
            (agg, lambda d: d["h8"].update(min_B_J=-1e-17)),
            (agg, lambda d: d["h8"].update(min_margin_M_minus_B_J=1e-7)),
            (agg, lambda d: d["h8"].update(negative_delta_e_steps=0)),
            (agg, lambda d: d["h8"].update(negative_gap_trap_steps=1)),
            (agg, lambda d: d["h8"].update(intermediate_points_checked=1)),
            (agg, lambda d: d["h8"].update(intermediate_exceedances=1)),
            (agg, lambda d: d["h8"]["work_J"].update(total_difference=0.0)),
            (agg, lambda d: d["h8"]["work_J"].update(quadrature_difference=0.001)),
            (agg, lambda d: d["h8"]["work_J"].update(states_difference=0.0)),
            (agg, lambda d: d["h8"]["work_J"].update(extra=1)),
            (agg, lambda d: d["h8"]["intervals"][0].update(quadrature=0.0)),
            (agg, lambda d: d["h8"]["intervals"][0].update(extra=1)),
            (agg, lambda d: d["h8"]["intervals"][1].update(quadrature=1e-7)),
            (agg, lambda d: d["h8"]["intervals"][2].update(restreint=0.0017)),
            (agg, lambda d: d["h8"]["conditional_on"].remove("H_D")),
            (agg, lambda d: d["h8"].update(hr_observable_from_stdout=True)),
            (agg, lambda d: d["h8"].update(hd_observable_from_stdout=True)),
            (agg, lambda d: d["h8"].update(sensitivity_is_error_bound=True)),
            (agg, lambda d: d["h8"].update(physical_dissipation_measured=True)),
            (agg, lambda d: d["h8"].update(stability_proven=True)),
            (agg, lambda d: d["h8"].update(convergence_proven=True)),
            (agg, lambda d: d["h8"].update(causality_inferred=True)),
            (agg, lambda d: d["h8"].update(validation=True)),
            (agg, lambda d: d["h8"].update(gap_control_applied=True)),
            (agg, lambda d: d["h8"].update(historical_bisect3_refused=False)),
            (agg, lambda d: d["h8"].update(historical_refusal_retained=False)),
            (agg, lambda d: d["h8"].update(public_raw_data_available=True)),
            (src, lambda d: d["wu"].update(doi="10.0000/autre")),
            (src, lambda d: d["wu"].update(year=2011)),
            (src, lambda d: d["wu"].update(third_party_tables_reproduced=True)),
            (src, lambda d: d["wu"].update(resultats={"r_k": 0.1})),
            (src, lambda d: d["wu"].update(scope=("ST" + "N99 avant fissuration"))),
            (src, lambda d: d["wu"].update(scope=("ST" + "N99_suite"))),
            (src, lambda d: d["wu"].update(scope=("phase" + "9/rapport"))),
            (src, lambda d: d["wu"].update(scope=("phase" + "9_rapport"))),
            (src, lambda d: d["wu"].update(scope="a" * 64)),
            (src, lambda d: d["wu"].update(scope="quatre tirants courts, intervalle 0→10 kN")),
            (src, lambda d: d["wu"].update(scope="quatre tirants courts, intervalle 10 kN→Pcr")),
            (agg, lambda d: d["t3_nonaff_plast"].update(verdict="FAIL")),
            (agg, lambda d: d["t3_nonaff_plast"].update(cases_completed=5)),
            (agg, lambda d: d["t3_nonaff_plast"].update(cumulative_steps=79)),
            (agg, lambda d: d["t3_nonaff_plast"].update(solver_max_nodes=512)),
            (agg, lambda d: d["t3_nonaff_plast"].update(max_residual_N=1e-7)),
            (agg, lambda d: d["t3_nonaff_plast"].update(extra=1)),
            (agg, lambda d: d["t3_nonaff_plast"]["cases"][0].update(steps=9)),
            (agg, lambda d: d["t3_nonaff_plast"]["cases"][3].update(nodes=300)),
            (agg, lambda d: d["t3_nonaff_plast"]["cases"][1].update(d_steel_cum_J=150.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["rectangle_analytic"].update(energy_diff_J=1.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["rectangle_analytic"].update(w_exact_J=2950.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_225mm"].update(status="FAIL")),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_225mm"].update(decisive=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_225mm"].update(exception_used=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_225mm"]["observables"][0].update(d12=0.02)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_225mm"]["observables"][0].update(p_obs=2.5)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_300mm"].update(plastic_family_excluded=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_300mm"].update(e_total_rx_linked=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["spatial_300mm"].update(delta_e_total_L1_L0_J=-1.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["cases"][1].update(r_x_N=1554000.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["cases"][2].update(e_total_J=2247.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["step_invariance_L1"].update(status="CONVERGE")),
            (agg, lambda d: d["t3_nonaff_plast"]["step_invariance_L1"].update(max_delta_inv=1e-5)),
            (agg, lambda d: d["t3_nonaff_plast"]["step_invariance_L1"].update(monotone_no_unloading=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"].update(status="FAIL")),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"].update(gap_is_physical_dissipation=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["l1_sequence"][0].update(gap_J=-0.5)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["l1_sequence"][0].update(w_trap_over_s_e=0.99)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["l1_sequence"][0].update(abs_gap_over_s_e=1e-3)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["cases"][0].update(abs_gap_over_s_e=0.02)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["cases"][0].update(abs_gap_over_s_e=5e-4)),
            (agg, lambda d: d["t3_nonaff_plast"]["quadrature"]["cases"][1].update(e_plus_d_J=2411.0)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(numerical_verification_only=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(experimental_validation=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(convergence_order_proven=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(p_obs_descriptive_only=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(elastic_concrete_no_cracking=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(step_convergence_proven=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(plastic_family_excluded_at_3mm=False)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(resolves_ep121_h8_first2=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(resolves_mazars_gxy=True)),
            (agg, lambda d: d["t3_nonaff_plast"]["limits"].update(public_raw_data_available=True)),
        ]
        for index, (key, change) in enumerate(changes):
            with self.subTest(mutation=index, key=key):
                self.refused(self.json_override(key, change))

    def test_exploratory_notice_and_historical_mutations_stop_the_section(self):
        notice = (ROOT / build.SOURCES["exploratory_notice"][0]).read_text(encoding="utf-8")
        for old, new in (
                ("aucune validation expérimentale ou structurelle", "validation acquise"),
                ("conditionnel à H_R, H_D et à l'équilibre supposé", "inconditionnel"),
                ("Les refus historiques et le refus unique de bisect-3 restent conservés",
                 "Les refus sont retirés"),
                ("Aucun chemin privé ni aucune empreinte privée", "Chemin public"),
                ("aucune reproductibilité publique de données absentes",
                 "reproductibilité publique acquise"),
                ("supposée centrée par déduction géométrique", "centrée"),
                ("Le bilan énergie-travail du niveau h = 8 mm", "Le bilan énergétique"),
                ("dissipation supplémentaire hors fissuration positive ou nulle",
                 "dissipation négative"),
                ("durée de la série à retrait élevé", "durée"),
                ("vérification numérique uniquement dans les tolérances préenregistrées",
                 "validation expérimentale"),
                ("aucun essai expérimental n'est comparé", "essai comparé"),
                ("ne démontre aucun ordre de convergence", "démontre l'ordre deux"),
                ("Béton élastique sans fissuration et acier élastoplastique en adhérence parfaite",
                 "béton fissuré"),
                ("p_obs restant purement descriptif", "p_obs asymptotique"),
                ("maillage non tensoriel, concentrations aux extrémités de barre et bords inclinés non résolues",
                 "maillage tensoriel"),
                ("invariant exact exclu de la preuve spatiale", "inclus dans la preuve"),
                ("ΔE_total = ½ U ΔR_x", "indépendant"),
                ("invariance au pas sous charge monotone sans décharge", "convergence temporelle"),
                ("un seuil plastique dans un pas ou un échec Newton pourrait produire FAIL ou NON_CONCLUANT sans prouver l'absence d'équilibre",
                 "prouve l'absence d'équilibre"),
                ("Plafond du solveur à 256 nœuds", "sans plafond"),
                ("ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy",
                 "résout tous les refus")):
            with self.subTest(notice=old):
                self.refused({"exploratory_notice": notice.replace(old, new)})
        for token in (("ST" + "N99"), ("ST" + "N99_suite"),
                      ("phase" + "9"), ("phase" + "9_rapport"), "a" * 64):
            with self.subTest(token=token):
                self.refused({"exploratory_notice": notice + "\n" + token + "\n"})
        hist1 = self.json_override(
            "h8_bisect1",
            lambda d: d["frozen_verdict"].update(definitive_global_criteria_failure=False))
        self.refused(hist1)
        hist2 = self.json_override(
            "h8_bisect2",
            lambda d: d["localization_only"].update(target_reached=True))
        self.refused(hist2)
        hist3 = self.json_override(
            "h8_bisect3", lambda d: d.update(no_retry=False))
        self.refused(hist3)


class SourceCommands(unittest.TestCase):
    """Contrôle que les commandes publiées n'écrasent aucune référence et distinguent les statuts."""

    @classmethod
    def setUpClass(cls):
        cls.text = build.render()

    def test_all_85_sources_are_classified_and_safe(self):
        items = re.findall(
            r'<li id="src-([^"]+)" data-kind="([^"]+)">', self.text)
        self.assertEqual(len(items), 85)
        kinds = {k: kind for k, kind in items}
        self.assertEqual(set(kinds.values()), {"replay", "historical", "archive"})
        for label in build.KIND_LABELS.values():
            self.assertIn(label, self.text)
        self.assertEqual(kinds["s3dh"], "archive")
        self.assertEqual(kinds["c3m"], "historical")
        self.assertEqual(kinds["bar"], "historical")
        self.assertEqual(kinds["cmp"], "replay")
        self.assertEqual(kinds["dynamic"], "replay")
        self.assertEqual(kinds["contact"], "replay")
        self.assertEqual(kinds["plastic"], "replay")
        self.assertEqual(kinds["chain"], "replay")
        self.assertEqual(kinds["finite"], "replay")
        self.assertEqual(kinds["refine"], "historical")
        self.assertEqual(kinds["spatial"], "historical")
        self.assertEqual(kinds["uncertainty"], "historical")

    def test_c3m_and_chained_tests_clarifications_are_rendered(self):
        self.assertIn("sans écrire <code>comparisons/cast3m_results.json</code>", self.text)
        self.assertIn("sans écrire comparisons/cast3m_results.json", self.text)
        self.assertNotIn("comparisons/cast3m.py compare", self.text)
        self.assertIn("comparisons/run.py --repeat 5 --json comparisons/results.new.json", self.text)
        self.assertIn("benchmarks/bench.py --output benchmarks/results/bar.new.json", self.text)
        self.assertIn("plane/validation/bilayer/results.json</code>\net non le fichier <code>.new.json</code>",
                      self.text)
        self.assertIn("plastic/validation/results.json</code> (dont la commande historique attestée",
                      self.text)
        self.assertIn("plastic/chain_validation/results.json</code> (dont la commande historique attestée",
                      self.text)
        self.assertIn("sans relire <code>/tmp/cohesive.json</code>", self.text)
        # Les commandes historiques attestées dans les JSON restent inchangées.
        self.assertIn("plastic/validation/results.json", build.PLASTIC_COMMANDS[1])
        self.assertIn("plastic/chain_validation/results.json", build.CHAIN_COMMANDS[1])

    def test_command_mutations_that_overwrite_proofs_are_refused(self):
        used = re.findall(r'<li id="src-([^"]+)"', self.text)
        mutations = (
            ("dynamic", "make -C dynamics dynamics && python3 -I dynamics/validation/measure.py "
                        "--json dynamics/validation/results.json"),
            ("contact", "make -C contact contact && python3 -I contact/validation/measure.py "
                        "--json contact/validation/results.json"),
            ("plastic", "make -C plastic plastic && python3 -I plastic/validation/measure.py "
                        "--json plastic/validation/results.json"),
            ("chain", "make -C plastic plastic && python3 -I plastic/chain_validation/measure.py "
                      "--json plastic/chain_validation/results.json"),
            ("finite", "make -C finite_strain finite_strain && python3 -I finite_strain/validation/work.py "
                       "--json finite_strain/validation/results.json"),
            ("refine", "python3 -I python/studies/notched_beam/refinement/step_refinement.py summarize "
                       "--case baseline=WORK/baseline.json --output python/studies/notched_beam/refinement/results.json"),
            ("spatial", "PYTHONPATH=python python3 -I python/studies/notched_beam/mesh_refinement/mesh_refinement.py "
                        "summarize --case baseline=WORK/baseline.json "
                        "--output python/studies/notched_beam/mesh_refinement/results.json"),
            ("uncertainty", 'study=python/studies/notched_beam; python3 -I "$study/uncertainty/confrontation.py" '
                            '--output "$study/uncertainty/results.json"'),
            ("uncertainty", 'study=python/studies/notched_beam; python3 -I "$study/uncertainty/confrontation.py" '
                            '--output "$study"/uncertainty/results.json'),
            ("plastic", "make -C plastic plastic && python3 -I plastic/validation/measure.py "
                        "--json plastic/../plastic/validation/results.json"),
            ("plastic", "cd plastic && python3 -I validation/measure.py "
                        "--json ../plastic/validation/results.json"),
            ("plastic", "python3 -I plastic/validation/measure.py >| plastic/validation/results.json"),
            ("cmp", "/usr/bin/python3 -B comparisons/run.py --repeat 5"),
            ("cmp", "/usr/bin/python3 -B comparisons/run.py --repeat 5 --json comparisons/results.json"),
            ("bar", "make bar && python3 benchmarks/bench.py"),
            ("bar", "make bar && python3 benchmarks/bench.py --output benchmarks/results/linux-x86_64-318f9fc.json"),
            ("c3m", "CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run && "
                    "/usr/bin/python3 -B comparisons/cast3m.py compare"),
            ("c3m", "CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py --data D compare && "
                    "/usr/bin/python3 -B comparisons/cast3m.py verify # sans écrire comparisons/cast3m_results.json"),
            ("c3m", "CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run && "
                    "/usr/bin/python3 -B comparisons/cast3m.py verify"),
            ("s3dh", "make -C solid solid && python3 -I solid/validation/scale3d/bench.py --out OUT.json"),
        )
        for key, bad_cmd in mutations:
            with self.subTest(key=key, cmd=bad_cmd):
                original = build.SOURCES[key]
                build.SOURCES[key] = (original[0], bad_cmd)
                try:
                    with self.assertRaises(SystemExit):
                        build.check_source_commands(used, self.text)
                finally:
                    build.SOURCES[key] = original

    def test_pre_block_mutation_overwriting_proof_is_refused(self):
        used = re.findall(r'<li id="src-([^"]+)"', self.text)
        for bad_pre in (
            "<pre>python3 -I plastic/validation/measure.py --json plastic/validation/results.json</pre>",
            "<pre>python3 -I plastic/validation/measure.py --json \\\n  plastic/validation/results.json</pre>",
            "<pre>python3 -I contact/validation/measure.py --json contact/validation/results.json</pre>",
            "<pre>/usr/bin/python3 -B comparisons/run.py --repeat 5</pre>",
            "<pre>cd comparisons\n/usr/bin/python3 -B run.py --repeat 5</pre>",
            "<pre>make bar && python3 benchmarks/bench.py</pre>",
            "<pre>/usr/bin/python3 -B comparisons/cast3m.py compare</pre>",
            "<pre>/usr/bin/python3 -B comparisons/cast3m.py --data D compare</pre>",
            "<pre>study=python/studies/notched_beam\npython3 -I \"$study/uncertainty/confrontation.py\" --output \"$study/uncertainty/results.json\"</pre>",
        ):
            with self.subTest(bad_pre=bad_pre):
                with self.assertRaises(SystemExit):
                    build.check_source_commands(used, self.text + bad_pre)


if __name__ == "__main__":
    unittest.main()
