#!/usr/bin/env python3
"""Construit article/catory.html à partir des résultats enregistrés du dépôt.

    python3 -I article/build.py            # réécrit article/catory.html
    python3 -I article/build.py --check    # code 1 si le fichier n'est plus à jour

Bibliothèque standard seule, aucune horloge, aucun réseau : mêmes entrées, mêmes octets.
Tout chiffre du texte passe par `Doc.n` (JSON) ou `Doc.lit` (tableau Markdown), qui
notent la source dans la page. Les phrases qui dépendent d'une valeur sont gardées par
`claim` : si les résultats régénérés ne la soutiennent plus, la construction échoue.
"""

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "catory.html"
CASES = "article/public_cases.json"

# clé -> (fichier, commande de régénération)
SOURCES = {
    "bend": ("plane/validation/results.json",
             "make -C plane plane && (cd plane && python3 validation/bending.py --json validation/results.json)"),
    "thermo": ("plane/validation/thermoelastic/results.json",
               "make -C plane plane && make -C thermal thermal && "
               "python3 -I plane/validation/thermoelastic/measure.py "
               "--json plane/validation/thermoelastic/results.json"),
    "bilayer": ("plane/validation/bilayer/results.json",
                "make -C plane plane && make -C thermal thermal && "
                "python3 -I plane/validation/bilayer/measure.py "
                "--json plane/validation/bilayer/results.json"),
    "bilayer_note": ("plane/validation/bilayer/README.md",
                     "make -C plane plane && make -C thermal thermal && "
                     "python3 -m unittest discover -s plane/validation/bilayer -v"),
    "plastic": ("plastic/validation/results.json",
                "make -C plastic plastic && "
                "python3 -I plastic/validation/measure.py --json plastic/validation/results.json"),
    "cmp": ("comparisons/results.json", "/usr/bin/python3 -B comparisons/run.py --repeat 5"),
    "c3m": ("comparisons/cast3m_results.json",
            "CAST3M=/path/to/launcher /usr/bin/python3 -B comparisons/cast3m.py run && "
            "/usr/bin/python3 -B comparisons/cast3m.py verify"),
    "s3d": ("solid/validation/scale3d/results/ladder-797eff4.json",
            "make -C solid solid && python3 -I solid/validation/scale3d/bench.py --cells 8 16 24 32 48 69 "
            "--threads 8 --compare 48 69 --out OUT.json"),
    "s3dh": ("solid/validation/scale3d/results/ladder.json",
             "make -C solid solid && python3 -I solid/validation/scale3d/bench.py --cells 8 16 24 32 48 69 "
             "--threads 8 --compare 48 69 --out OUT.json"),
    "m2d": ("perf/pcg/results/ny512.json",
            "python3 -I perf/pcg/bench.py --ny 512 --threads 1 8 --rounds 1 --witness $W --out new-ny512.json"),
    "m2dv": ("perf/pcg/results/bending-ny512-t8.json",
             "CATORY_THREADS=8 python3 -I plane/validation/bending.py --ny 256 512 --repeat 1 --json new-bending.json"),
    "t256": ("perf/pcg/results/ny256.json",
             "python3 -I perf/pcg/bench.py --ny 256 --rounds 3 --witness $W --out new-ny256.json"),
    "thr": ("perf/pcg/results/threshold.json",
            "python3 -I perf/pcg/bench.py --ny 32 48 64 96 128 --threads 1 2 4 8 --rounds 9 --witness $W "
            "--out new-threshold.json"),
    "port": ("portability/results/linux-x86_64-integrated.json",
             "python3 -I portability/run.py --repeat 2 --out integrated.json"),
    "bar": ("benchmarks/results/linux-x86_64-318f9fc.json", "make bar && python3 benchmarks/bench.py"),
    "direct": ("fem/DIRECT.md", "make -C fem bench"),
    "cmpmd": ("comparisons/README.md", "/usr/bin/python3 -B comparisons/run.py --bending 12 16 20"),
    "cases": (CASES, "saisie manuelle depuis les publications citées"),
}

CASE_NAMES = {
    "bar_tension": "barre en traction (T3 distordus)",
    "patch_t3": "patch test (T3 distordus)",
    "lame_plane": "cylindre épais (T3)",
    "bending_solid": "flexion pure 3D (T4)",
    "annulus_thermal2d": "couronne thermique (T3)",
    "slab_thermal3d": "paroi avec source (T4)",
}
# Cas et niveaux attendus. Un cas ou un niveau absent d'un fichier de résultats arrête la construction.
CMP_LEVELS = {"lame_plane": 3, "bending_solid": 4, "annulus_thermal2d": 3, "slab_thermal3d": 3}
C3M_LEVELS = {"bar_tension": {"2", "4"}, "patch_t3": {"4"}, "lame_plane": {"8", "16", "32"},
              "bending_solid": {"2", "4"}, "annulus_thermal2d": {"8", "16", "32"}, "slab_thermal3d": {"2", "4", "8"}}

ASKED = {1: "une", 2: "deux", 4: "quatre", 8: "huit", 16: "seize"}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
NNBSP = "\u202f"


def esc(text):
    return html.escape(str(text), quote=True)


def claim(condition, sentence):
    if not condition:
        raise SystemExit("les résultats ne soutiennent plus cette phrase : " + sentence)


def fmt(value, kind):
    claim(math.isfinite(value), f"valeur finie attendue, reçu {value}")
    if kind == "int":
        claim(value == int(value), f"entier attendu, reçu {value}")
        return f"{int(value):,}".replace(",", NNBSP)
    if kind == "g":
        return f"{value:,.12g}".replace(",", NNBSP).replace(".", ",")
    if kind.startswith("f"):
        whole, _, frac = f"{value:,.{int(kind[1:])}f}".partition(".")
        return whole.replace(",", NNBSP) + ("," + frac if frac else "")
    if kind.startswith("s"):
        if value == 0:
            return "0"
        mantissa, exponent = f"{value:.{int(kind[1:]) - 1}e}".split("e")
        return mantissa.replace(".", ",") + "·10" + str(int(exponent)).translate(SUP)
    raise ValueError(kind)


class Doc:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}
        self.used = []

    def text(self, key):
        path = self.root / SOURCES[key][0]
        if not path.is_file():
            raise SystemExit(f"résultat absent : {SOURCES[key][0]}")
        return path.read_text(encoding="utf-8")

    def data(self, key):
        if key not in self.cache:
            self.cache[key] = json.loads(self.text(key))
        return self.cache[key]

    def get(self, key, path):
        node = self.data(key)
        for part in path.split("/"):
            node = node[int(part)] if isinstance(node, list) else node[part]
        return node

    def ref(self, key):
        if key not in self.used:
            self.used.append(key)
        return f'<a class="ref" href="#src-{key}">[{self.used.index(key) + 1}]</a>'

    def n(self, key, path, kind="int", op="", other=None):
        """Un nombre d'un fichier JSON. `op` : ratio (path/other), mib, pct, ns, mega, mm."""
        value = self.get(key, path)
        if op == "ratio":
            value = value / self.get(key, other)
            path += "|" + other
        elif op == "mib":
            value = value / 2 ** 20
        elif op == "pct":
            value = value * 100
        elif op == "ns":
            value = value / 1e9
        elif op == "mega":
            value = value / 1e6
        elif op == "mm":
            value = value * 1e3
        elif op == "giga":
            value = value / 1e9
        self.ref(key)
        return (f'<data value="{value!r}" data-s="{key}" data-p="{esc(path)}" data-op="{op}">'
                f"{fmt(value, kind)}</data>")

    def s(self, key, path):
        """Une chaîne d'un fichier JSON (version, date, matériel)."""
        self.ref(key)
        return f'<data value="{esc(self.get(key, path))}" data-s="{key}" data-p="{esc(path)}" data-op="str">' \
               f"{esc(self.get(key, path))}</data>"

    def lit(self, key, literal):
        """Un nombre écrit tel quel dans un fichier Markdown."""
        claim(literal in self.text(key), f"« {literal} » figure dans {SOURCES[key][0]}")
        self.ref(key)
        return (f'<data value="{esc(literal)}" data-s="{key}" data-p="" data-op="lit">'
                f"{esc(literal.replace('.', ','))}</data>")


def table(caption, head, rows, refs=""):
    out = [f'<div class="scroll"><table><caption>{caption} {refs}</caption><thead><tr>']
    out += [f'<th scope="col">{h}</th>' for h in head]
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append(f'<tr><th scope="row">{row[0]}</th>' + "".join(f"<td>{c}</td>" for c in row[1:]) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def figure(ident, title, description, svg_body, height, legend=(), always=False):
    keys = "".join(f'<span><i class="s{i}"></i>{esc(name)}</span>' for i, name in enumerate(legend, 1))
    return (f'<figure id="{ident}">' + (f'<div class="legend">{keys}</div>' if len(legend) > 1 or always else "")
            + f'<svg viewBox="0 0 640 {height}" role="img" aria-labelledby="{ident}-t {ident}-d">'
            f'<title id="{ident}-t">{esc(title)}</title><desc id="{ident}-d">{esc(description)}</desc>'
            f"{svg_body}</svg><figcaption>{esc(title)}</figcaption></figure>")


def short(x):
    """Étiquette courte d'un graphique."""
    text = f"{x:,.0f}".replace(",", NNBSP) if x >= 1000 else f"{x:.3g}"
    return text.replace(".", ",")


def decades(values):
    low, high = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
    return low, max(high, low + 1)


def loglog(ident, title, description, xlabel, ylabel, series, labels=None):
    """Courbes en échelles logarithmiques. series : [(nom, [(x, y), ...]), ...].

    `labels` : un texte par point, dans la même forme, écrit à côté du point.
    """
    height, left, right, top, bottom = 320, 74, 620, 24, 268
    xs = [x for _, pts in series for x, _ in pts]
    ys = [y for _, pts in series for _, y in pts]
    x0, x1 = math.log10(min(xs)), math.log10(max(xs))
    y0, y1 = decades(ys)

    def px(x):
        return left + (math.log10(x) - x0) / (x1 - x0) * (right - left)

    def py(y):
        return bottom - (math.log10(y) - y0) / (y1 - y0) * (bottom - top)

    body = []
    for e in range(y0, y1 + 1):
        y = py(10.0 ** e)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>'
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">10{str(e).translate(SUP)}</text>')
    ticks = sorted({x for _, pts in series for x, _ in pts})
    shown, last = [], -1e9
    for x in ticks:
        if px(x) - last >= 62:
            shown.append(x)
            last = px(x)
    for x in shown:
        body.append(f'<text x="{px(x):.1f}" y="{bottom + 18}" text-anchor="{"end" if px(x) > right - 30 else "middle"}">{short(x)}</text>')
    body.append(f'<text x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">{esc(xlabel)}</text>'
                f'<text transform="translate(14 {(top + bottom) / 2:.0f}) rotate(-90)" text-anchor="middle">'
                f"{esc(ylabel)}</text>")
    for index, (name, pts) in enumerate(series, 1):
        line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in pts)
        body.append(f'<polyline class="line s{index}" points="{line}"/>')
        for x, y in pts:
            mark = (f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4.5"' if index == 1 else
                    f'<rect x="{px(x) - 4:.1f}" y="{py(y) - 4:.1f}" width="8" height="8"')
            tag = "circle" if index == 1 else "rect"
            body.append(f'{mark} class="mark s{index}" data-y="{y!r}"><title>{esc(name)} : {short(y)} à {short(x)}'
                        f"</title></{tag}>")
        if labels:
            # Première série sous la courbe à droite du point, seconde au-dessus à gauche.
            for (x, y), label in zip(pts, labels[index - 1]):
                flip = index == 2 or px(x) > right - 45
                dy = -9 if index == 2 else 17
                body.append(f'<text x="{px(x) - 5 if flip else px(x) + 6:.1f}" y="{py(y) + dy:.1f}" '
                            f'text-anchor="{"end" if flip else "start"}">{esc(label)}</text>')
    return figure(ident, title, description, "".join(body), height, [n for n, _ in series], bool(labels))


def bars(ident, title, description, rows, unit):
    """Barres horizontales d'une seule série. rows : [(étiquette, valeur), ...]."""
    height, left, right, step = 30 * len(rows) + 36, 190, 560, 30
    peak = max(v for _, v in rows)
    body = []
    for i, (label, value) in enumerate(rows):
        y, width = 8 + i * step, max(value / peak * (right - left), 1)
        body.append(f'<text x="{left - 8}" y="{y + 14}" text-anchor="end">{esc(label)}</text>'
                    f'<rect class="mark s1" x="{left}" y="{y}" width="{width:.1f}" height="18" rx="3" '
                    f'data-y="{value!r}"><title>{esc(label)} : {short(value)} {esc(unit)}</title></rect>'
                    f'<text x="{left + width + 6:.1f}" y="{y + 14}">{short(value)}</text>')
    body.append(f'<text x="{left}" y="{height - 6}">{esc(unit)}</text>')
    return figure(ident, title, description, "".join(body), height)


def intro(d):
    c3 = "cases/bending_solid/levels/4/cast3m_against_analytic/secondary_centroid_rms"
    last = len(d.get("s3d", "stages")) - 1
    status = table("Ce qui est visé, ce qui est mesuré, ce qui manque", ["Cible", "Mesure", "Limite"], [
        ["Plus d'un million de DDL sur la barre",
         f'{d.n("port", "cases/bar/dofs")} DDL au total, dont un appui : la cible n\'est pas dépassée en DDL libres',
         "solution exacte aux nœuds, aucun ordre de convergence"],
        ["Plus d'un million de DDL libres en 3D, Linux",
         f'{d.n("s3d", f"stages/{last}/figures/free_dofs")} DDL libres', "champ exact linéaire : patch test à grande échelle"],
        ["Plus d'un million de DDL libres en 2D",
         f'{d.n("m2dv", "levels/1/free_dofs")} DDL libres sous Linux, avant la fusion avec le solveur direct',
         "non remesuré sur le moteur intégré"],
        ["Couplage thermique vers mécanique T3",
         "dilatation libre, empêchée et gradient homogène à un matériau, puis bicouche à deux matériaux, sur quatre niveaux",
         "unidirectionnel, T3 en contraintes planes seulement"],
        ["Mesures sur Mac (Apple Silicon)", "aucune", "rien n'est mesuré nativement"],
        ["GPU", "aucune", "aucun code, aucune mesure"],
        ["Non-linéaire", "point matériel plastique uniaxial seul, sans maillage ni équilibre",
         "étude limitée au point matériel, hors assemblage et plasticité plane ou 3D"],
    ])
    return f"""
<section id="resume"><h2>Résumé</h2>
<p>Catory est un solveur d'éléments finis en cours de développement, écrit en Blood : barre 1D,
élasticité plane en contraintes planes (T3), élasticité 3D (T4) et conduction stationnaire
(T3, T4). Cet article rassemble les vérifications et les mesures <strong>enregistrées</strong>.
Sur des problèmes à solution connue, les ordres de convergence observés approchent ceux attendus des
éléments linéaires, avec un retard pour les T4 en flexion. Un cube 3D de
{d.n("s3d", f"stages/{last}/figures/free_dofs")} degrés de liberté libres a été résolu et contrôlé.
La précision n'est pas acquise pour autant : en flexion 3D, l'erreur de contrainte vaut encore
{d.n("c3m", c3, "f0", "pct")}&nbsp;% au niveau comparé avec Cast3M, qui commet la même.
Le couplage thermoélastique stationnaire T3 transmet directement le champ thermique au modèle
mécanique sur le même maillage. La dilatation uniforme libre ou empêchée est reproduite aux arrondis
près ; le gradient thermique homogène, à déplacement quadratique, converge sous raffinement.
Un bicouche à deux matériaux, dont la contrainte saute à l'interface, converge aussi sous
raffinement : au maillage le plus fin, les ordres observés valent
{d.n("bilayer", "summary/finest_displacement_order", "f2")} en déplacement et
{d.n("bilayer", "summary/finest_stress_order", "f2")} en contrainte, et l'écart relatif sur le saut
analytique vaut {d.n("bilayer", "levels/3/cg/interface_jump_error_scaled", "f2", "pct")}&nbsp;%.
Les mesures viennent d'une seule machine Linux, le plus souvent chargée, et de plusieurs
constructions successives des sources. Elles ne classent aucun logiciel.</p>
</section>

<section id="statut"><h2>Cibles, mesures, limites</h2>
{status}
</section>
"""


def model(d):
    return """
<section id="modeles"><h2>Hypothèses et équations</h2>
<p>Petites déformations, matériau isotrope, homogène et linéaire, régime stationnaire, unités SI.
Chaque programme assemble un système <em>K u = f</em> sur les degrés de liberté (DDL), impose les
valeurs prescrites et écrit les réactions <em>K u − f</em>.</p>
<h3>Barre 1D</h3>
<p>Encastrée en <em>x = 0</em>, effort <em>F</em> en <em>x = L</em>, raideur élémentaire constante.</p>
<div class="eq">u(x) = F x / (E A) &nbsp;&nbsp; k<sub>e</sub> = (E A / h) [1 −1 ; −1 1]</div>
<h3>Élasticité</h3>
<div class="eq">div σ = 0 &nbsp;·&nbsp; ε = ½ (∇u + ∇uᵀ) &nbsp;·&nbsp; σ = λ tr(ε) I + 2 μ ε &nbsp; (3D)</div>
<div class="eq">contraintes planes : (σ<sub>xx</sub>, σ<sub>yy</sub>, σ<sub>xy</sub>) = E/(1−ν²) · [1 ν 0 ; ν 1 0 ; 0 0 (1−ν)/2] (ε<sub>xx</sub>, ε<sub>yy</sub>, γ<sub>xy</sub>)</div>
<p>Les éléments T3 et T4 ont des fonctions de forme linéaires : la déformation et la contrainte
sont constantes par élément, avec <em>K<sub>e</sub> = V<sub>e</sub> Bᵀ D B</em> (le volume devient
l'aire fois l'épaisseur en 2D). Les charges réparties sont converties en forces nodales par
l'utilisateur. Il n'y a ni force de volume ni chargement thermique en mécanique 3D.</p>
<p>En contraintes planes T3, des matériaux isotropes peuvent être affectés par élément avec
<code>Material</code>, <code>CellGroup</code> et <code>assign_material</code> ; un modèle thermique
et un modèle mécanique peuvent partager le même maillage, les mêmes groupes et les mêmes matériaux.
Le mutateur <code>PlaneModel.thermal_expansion(result, alpha=, reference=, unit=)</code>
ajoute une dilatation thermique isotrope unidirectionnelle issue du champ thermique stationnaire
sur le même maillage, avec une référence commune et un coefficient <em>α</em> global ou propre au
matériau affecté à chaque élément. La déformation
thermique vaut <em>ε<sub>th</sub> = α (T − T<sub>ref</sub>) I</em>, la température élémentaire est
la moyenne des trois températures nodales, le chargement nodal cohérent est
<em>f<sub>th</sub> = ∫ Bᵀ D ε<sub>th</sub> t dA</em> et la contrainte suit
<em>σ = D (ε − ε<sub>th</sub>)</em>. Les appuis restent explicites : le mutateur n'en ajoute aucun.
Les températures et la référence sont converties entre kelvin et degrés Celsius avant de former
l'écart.</p>
<h3>Conduction</h3>
<div class="eq">div(k ∇T) + Q = 0 &nbsp;·&nbsp; q = −k ∇T &nbsp;·&nbsp; K<sub>e</sub> = V<sub>e</sub> k Gᵀ G</div>
<p>Température imposée, flux entrant positif sur une arête ou une face du bord, ailleurs paroi
adiabatique. Ni convection, ni rayonnement, ni transitoire. Le couplage thermique vers mécanique
est unidirectionnel et limité aux T3 en contraintes planes : ni la mécanique 3D ni un retour
thermique ne sont couplés.</p>
<h3>Solveurs</h3>
<p>Par défaut, gradient conjugué préconditionné par Jacobi (PCG, <em>M = diag K</em>), relancé à
partir du résidu recalculé. En option, factorisation creuse <em>K = L D Lᵀ</em> sans pivotage, après
renumérotation de Cuthill-McKee inverse et stockage en profil (« skyline »). Les appuis sont
contrôlés avant résolution par un test de rang numérique, qui n'est pas une preuve exacte.</p>
<h3>Mesures d'erreur</h3>
<div class="eq">erreur L² relative = ‖u − u<sub>h</sub>‖<sub>L²(Ω)</sub> / ‖u‖<sub>L²(Ω)</sub> &nbsp;·&nbsp; ordre p = ln(e₁/e₂) / ln(h₁/h₂)</div>
<div class="eq">erreur nodale relative = √(Σ<sub>nœuds</sub> |u<sub>h</sub> − u|²) / √(Σ<sub>nœuds</sub> |u|²)</div>
<div class="eq">résidu relatif de l'oracle = ‖(K u − f)<sub>F</sub>‖ / ‖(f − K g)<sub>F</sub>‖</div>
<p><em>F</em> désigne les DDL libres. <em>g</em> relève les déplacements ou températures imposés : il prend
leurs valeurs aux DDL fixés et zéro ailleurs. La formule vaut quand le dénominateur est non nul. Quand
<em>g</em> est nul, le second membre se réduit à la charge sur les DDL libres.</p>
<p>La validation en flexion 2D intègre de vraies normes L² sur les triangles. Le cube 3D utilise la
norme euclidienne nodale ci-dessus, sans intégration sur les volumes. Les comparaisons avec l'oracle et
Cast3M utilisent des erreurs quadratiques moyennes aux nœuds et aux centres des éléments. Ces
dernières mesures ne sont pas des normes L² du champ et ne se comparent pas à elles. Un petit résidu
dit que le système discret est résolu, pas que la solution est précise.</p>
</section>

<section id="methodes"><h2>Méthodes : Blood et reproductibilité</h2>
<p>Les programmes sont compilés par <code>blood build</code> avec <code>--opt 2</code> puis Clang. Les
paquets <code>plane</code>, <code>solid</code> et <code>thermal</code> partagent le moteur creux de
<code>fem/</code> (matrice CSR, PCG, LDLᵀ, contrôles d'échelle). Les signatures Blood déclarent les
effets des fonctions, par exemple la lecture de l'environnement qui fixe le nombre de fils.
Le parallélisme se limite aux noyaux du PCG de <code>plane</code> et <code>solid</code> : les
réductions sont sommées par blocs de taille fixe, dans l'ordre, ce qui rend la sortie
indépendante du nombre de fils. L'assemblage est séquentiel.</p>
<p>La vérification s'appuie sur des programmes Python qui lancent les binaires réels et
recalculent les grandeurs depuis les fichiers de modèle et de sortie. Chaque mesure de cet article
renvoie à un fichier de résultats et à sa commande (section <a href="#sources">Sources</a>).
Les temps et la mémoire dépendent de la machine et de sa charge : une nouvelle exécution ne
redonnera pas les mêmes.</p>
</section>
"""


def convergence(d):
    levels = d.get("bend", "levels")
    claim(d.get("bend", "passed") is True and d.get("bend", "failures") == [] and len(levels) == 6,
          "la validation en flexion 2D réussit sur ses six maillages")
    last = len(levels) - 1
    o = levels[last]
    claim(1.8 <= o["order_u_strain_part"] <= 2.2 and 0.9 <= o["order_stress"] <= 1.1,
          "ordres proches de deux en déplacement et de un en contrainte")
    claim(1.8 <= o["order_u"] <= 2.2, "ordre de l'erreur brute proche de deux")
    rows = []
    for i, level in enumerate(levels):
        p = f"levels/{i}/"
        rows.append([d.n("bend", p + "dofs"), d.n("bend", p + "h_m", "f4"),
                     d.n("bend", p + "l2_u_relative", "s3"), d.n("bend", p + "order_u", "f2") if i else "–",
                     d.n("bend", p + "l2_stress_relative", "s3"), d.n("bend", p + "order_stress", "f2") if i else "–",
                     d.n("bend", p + "strain_energy_over_exact", "f5")])
    out = [f"""
<section id="validation"><h2>Validation analytique et convergence</h2>
<h3>Flexion pure en contraintes planes (T3)</h3>
<p>Le champ exact satisfait l'équilibre sans force de volume. Le déplacement est quadratique, donc
hors de l'espace des T3 : l'erreur de discrétisation est visible.</p>
<div class="eq">σ<sub>xx</sub> = E κ y &nbsp;·&nbsp; u = κ x y &nbsp;·&nbsp; v = −κ (x² + ν y²)/2</div>""",
           loglog("fig-bend", "Flexion T3 : erreurs L² relatives selon la taille de maille",
                  "Les erreurs de déplacement et de contrainte décroissent avec la maille, à des pentes différentes.",
                  "taille de maille h (m)", "erreur relative",
                  [("déplacement", [(l["h_m"], l["l2_u_relative"]) for l in levels]),
                   ("contrainte", [(l["h_m"], l["l2_stress_relative"]) for l in levels])]),
           table("Flexion T3, six maillages emboîtés",
                 ["DDL", "h (m)", "erreur u", "ordre", "erreur σ", "ordre", "énergie / exacte"], rows, d.ref("bend")),
           f"""<p>Entre les deux maillages les plus fins, l'ordre observé vaut
{d.n("bend", f"levels/{last}/order_u_strain_part", "f2")} pour le déplacement sans mouvement de corps
rigide, {d.n("bend", f"levels/{last}/order_u", "f2")} pour l'erreur brute et
{d.n("bend", f"levels/{last}/order_stress", "f2")} pour la contrainte. L'écart entre les deux erreurs de
déplacement est un mouvement rigide fixé par les appuis ponctuels ; sa convergence plus lente
n'a pas été expliquée. Un seul problème régulier, une seule famille de maillages structurés.</p>
<h3>Quatre problèmes à solution fermée, avec oracle NumPy</h3>
<p>Cylindre épais sous pression (solution de Lamé, attribution non vérifiée sur source), flexion
pure d'un prisme, conduction radiale dans une couronne, paroi avec source et flux. L'oracle
assemble une matrice dense avec NumPy et la résout par LAPACK, sans code commun avec le
solveur. Écrit par le même auteur à partir de la même formulation, il peut révéler une erreur
d'implémentation, pas une erreur de méthode.</p>"""]
    cases = d.get("cmp", "cases")
    claim({name: len(case["levels"]) for name, case in cases.items()} == CMP_LEVELS,
          "les quatre problèmes à solution fermée sont tous présents, avec tous leurs niveaux")
    rows = []
    for name, case in cases.items():
        claim(not case["failures"], f"le cas {name} passe tous ses critères")
        levels = case["levels"]
        out.append(loglog(f"fig-{name}", CASE_NAMES[name][0].upper() + CASE_NAMES[name][1:],
                          "Erreur aux nœuds et erreur aux éléments selon la taille de maille.",
                          "taille de maille h (m)", "erreur relative",
                          [("nœuds", [(l["h_m"], l["against_analytic"]["primary_nodal_rms"]) for l in levels]),
                           ("éléments", [(l["h_m"], l["against_analytic"]["secondary_centroid_rms"])
                                         for l in levels])]))
        for i, level in enumerate(levels):
            p = f"cases/{name}/levels/{i}/"
            last_level = i == len(levels) - 1
            rows.append([CASE_NAMES[name], d.n("cmp", p + "dofs"),
                         d.n("cmp", p + "against_analytic/primary_nodal_rms", "s3"),
                         d.n("cmp", p + "against_analytic/secondary_centroid_rms", "s3"),
                         d.n("cmp", p + "against_oracle/primary", "s2"),
                         d.n("cmp", p + "residual_independent", "s2"),
                         (d.n("cmp", f"cases/{name}/observed_order/primary", "f2") + " / "
                          + d.n("cmp", f"cases/{name}/observed_order/secondary", "f2")) if last_level else "–"])
    thresholds = (d.n("cmp", "thresholds/field_against_oracle", "s1"), d.n("cmp", "thresholds/residual", "s1"))
    for name, case in cases.items():
        for level in case["levels"]:
            gaps = level["against_oracle"]
            claim(all(gaps[k] <= d.get("cmp", "thresholds/field_against_oracle")
                      for k in ("primary", "secondary", "reaction"))
                  and level["residual_independent"] <= d.get("cmp", "thresholds/residual"),
                  "accord avec l'oracle sous les seuils (champ, grandeur dérivée, réactions, résidu)")
    out.append(table("Erreurs de discrétisation et accord avec l'oracle",
                     ["cas", "DDL", "erreur nœuds", "erreur éléments", "écart nodal à l'oracle", "résidu indépendant",
                      "ordres (nœuds / éléments)"], rows, d.ref("cmp")))
    bending = len(cases["bending_solid"]["levels"]) - 1
    p = f"cases/bending_solid/levels/{bending}/against_analytic/"
    claim(cases["bending_solid"]["levels"][bending]["against_analytic"]["secondary_centroid_rms"] > 0.1,
          "l'erreur de contrainte en flexion T4 reste grande")
    out.append(f"""<p>Tous les écarts à l'oracle (champ nodal, grandeurs par élément, réactions) restent sous
{thresholds[0]} et tous les résidus sous {thresholds[1]} : les deux codes résolvent le même problème discret. L'erreur face à la solution
exacte est tout autre chose.</p>
<h3>La limite des T4 en flexion</h3>
<p>Les tétraèdres linéaires se verrouillent en flexion. Sur le maillage le plus fin du tableau,
l'erreur vaut {d.n("cmp", p + "primary_nodal_rms", "f1", "pct")}&nbsp;% en déplacement et
{d.n("cmp", p + "secondary_centroid_rms", "f1", "pct")}&nbsp;% en contrainte, bien que le cas passe ses
critères d'ordre. La poursuite du raffinement, consignée seulement dans la documentation et sans
oracle, donne en contrainte {d.lit("cmpmd", "18.92")}, {d.lit("cmpmd", "14.43")} puis
{d.lit("cmpmd", "11.64")}&nbsp;%, et en déplacement {d.lit("cmpmd", "3.31")}, {d.lit("cmpmd", "1.98")} puis
{d.lit("cmpmd", "1.33")}&nbsp;% {d.ref("cmpmd")}. Pour une pièce fléchie, il faut raffiner et vérifier la
convergence : le solveur ne fournit aucun estimateur d'erreur.</p>
</section>""")
    return "".join(out)


def thermoelastic(d):
    claim(d.get("thermo", "passed") is True and d.get("thermo", "failures") == [],
          "la mesure thermoélastique couplée réussit tous ses contrôles")
    claim(d.get("thermo", "case/level_count") == 4,
          "la mesure thermoélastique couvre quatre niveaux")
    limits = d.get("thermo", "thresholds/uniform")
    uniform = {}
    rows = []
    for kind, label in (("free", "libre"), ("uniaxial", "empêché uniaxial"),
                        ("biaxial", "empêché biaxial")):
        levels = d.get("thermo", f"{kind}/levels")
        claim(len(levels) == 4 and [l["ny"] for l in levels] == [4, 8, 16, 32],
              f"niveaux thermoélastiques {kind} attendus : ny = 4, 8, 16, 32")
        uniform[kind] = levels
        for i, level in enumerate(levels):
            p = f"{kind}/levels/{i}/"
            for method in ("cg", "ldlt"):
                metrics = level[method]
                claim(metrics["residual"] <= limits["solver_residual"],
                      f"{kind}/{method} : résidu du solveur")
                for key in ("prescribed_error_scaled", "displacement_error_scaled",
                            "stress_error_scaled", "von_mises_error_scaled",
                            "reaction_error_scaled", "face_reaction_error_scaled",
                            "stress_postprocess_gap_scaled",
                            "reaction_force_balance_scaled",
                            "reaction_moment_balance_scaled",
                            "reported_equilibrium_force_scaled",
                            "reported_equilibrium_moment_scaled"):
                    claim(metrics[key] <= limits[key],
                          f"{kind}/{method} : contrôle thermoélastique {key}")
            thermal = level["thermal"]
            claim(thermal["temperature_error_K"] <= limits["thermal_temperature_error_K"]
                  and abs(thermal["energy_imbalance_W"]) <= limits["thermal_energy_imbalance_W"],
                  f"{kind} : champ et bilan thermiques")
            for field in ("displacement_gap_scaled", "stress_gap_scaled",
                          "reaction_gap_scaled"):
                claim(level["cg_ldlt"][field] <= limits["cg_ldlt_" + field],
                      f"{kind} : accord PCG et LDLᵀ ({field})")
            rows.append([label, d.n("thermo", p + "ny"), d.n("thermo", p + "free_dofs"),
                         d.n("thermo", p + "cg/displacement_error_scaled", "s2"),
                         d.n("thermo", p + "cg/stress_error_scaled", "s2"),
                         d.n("thermo", p + "cg/reaction_error_scaled", "s2"),
                         d.n("thermo", p + "cg/reaction_force_balance_scaled", "s2"),
                         d.n("thermo", p + "cg/reaction_moment_balance_scaled", "s2")])

    summary_sources = {
        "max_displacement_error_scaled": "cg/displacement_error_scaled",
        "max_stress_error_scaled": "cg/stress_error_scaled",
        "max_reaction_error_scaled": "cg/reaction_error_scaled",
        "max_face_reaction_N": "cg/max_face_reaction_N",
        "max_face_reaction_error_scaled": "cg/face_reaction_error_scaled",
        "max_reaction_force_balance_scaled": "cg/reaction_force_balance_scaled",
        "max_reaction_moment_balance_scaled": "cg/reaction_moment_balance_scaled",
        "max_reported_equilibrium_force_scaled": "cg/reported_equilibrium_force_scaled",
        "max_reported_equilibrium_moment_scaled": "cg/reported_equilibrium_moment_scaled",
        "max_ldlt_displacement_error_scaled": "ldlt/displacement_error_scaled",
        "max_ldlt_stress_error_scaled": "ldlt/stress_error_scaled",
        "max_ldlt_reaction_error_scaled": "ldlt/reaction_error_scaled",
        "max_cg_ldlt_displacement_gap_scaled": "cg_ldlt/displacement_gap_scaled",
        "max_cg_ldlt_stress_gap_scaled": "cg_ldlt/stress_gap_scaled",
        "max_cg_ldlt_reaction_gap_scaled": "cg_ldlt/reaction_gap_scaled",
    }
    for key, path in summary_sources.items():
        group, field = path.split("/", 1)
        computed = max(level[group][field] for levels in uniform.values()
                       for level in levels)
        claim(math.isclose(d.get("thermo", "uniform_summary/" + key), computed,
                           rel_tol=1e-12, abs_tol=1e-300),
              f"résumé thermoélastique {key} cohérent avec les niveaux")
    for key, field in (("max_thermal_temperature_error_K", "temperature_error_K"),
                       ("max_thermal_energy_imbalance_W", "energy_imbalance_W")):
        computed = max(abs(level["thermal"][field]) for levels in uniform.values()
                       for level in levels)
        claim(math.isclose(d.get("thermo", "uniform_summary/" + key), computed,
                           rel_tol=1e-12, abs_tol=1e-300),
              f"résumé thermique {key} cohérent avec les niveaux")

    gradient_limits = d.get("thermo", "thresholds/gradient")
    gradient = d.get("thermo", "gradient/levels")
    claim(len(gradient) == 4 and [l["ny"] for l in gradient] == [4, 8, 16, 32],
          "niveaux du gradient thermoélastique attendus : ny = 4, 8, 16, 32")
    for i, level in enumerate(gradient):
        for method in ("cg", "ldlt"):
            metrics = level[method]
            claim(metrics["residual"] <= gradient_limits["solver_residual"],
                  f"gradient/{method} : résidu du solveur")
            for key in ("prescribed_error_scaled", "stress_postprocess_gap_scaled",
                        "reaction_force_balance_scaled",
                        "reaction_moment_balance_scaled",
                        "reported_equilibrium_force_scaled",
                        "reported_equilibrium_moment_scaled"):
                claim(metrics[key] <= gradient_limits[key],
                      f"gradient/{method} : contrôle {key}")
        thermal = level["thermal"]
        claim(thermal["max_temperature_error_K"] <= gradient_limits["thermal_temperature_error_K"]
              and thermal["flux_error_scaled"] <= gradient_limits["thermal_flux_error_scaled"],
              "gradient : champ thermique linéaire et flux")
        claim(abs(thermal["energy_imbalance_W"])
              <= gradient_limits["thermal_energy_imbalance_W"],
              "gradient : bilan thermique en valeur absolue")
        for field in ("displacement_gap_scaled", "stress_gap_scaled",
                      "reaction_gap_scaled"):
            claim(level["cg_ldlt"][field] <= gradient_limits["cg_ldlt_" + field],
                  f"gradient : accord PCG et LDLᵀ ({field})")
        if i:
            coarse = gradient[i - 1]
            order_u = math.log2(coarse["cg"]["displacement_l2_relative"]
                                / level["cg"]["displacement_l2_relative"])
            order_s = math.log2(coarse["cg"]["stress_l2_norm_Pa_m"]
                                / level["cg"]["stress_l2_norm_Pa_m"])
            claim(math.isclose(level["order_u"], order_u, rel_tol=1e-12, abs_tol=1e-14)
                  and math.isclose(level["order_s"], order_s, rel_tol=1e-12, abs_tol=1e-14),
                  f"ordres du gradient recalculés au niveau {level['ny']}")
            claim(level["cg"]["displacement_l2_relative"]
                  < coarse["cg"]["displacement_l2_relative"]
                  and level["cg"]["stress_l2_norm_Pa_m"]
                  < coarse["cg"]["stress_l2_norm_Pa_m"],
                  f"erreurs du gradient décroissantes au niveau {level['ny']}")
    finest = gradient[-1]
    claim(gradient_limits["order_u_finest_min"] <= finest["order_u"]
          <= gradient_limits["order_u_finest_max"],
          "ordre du déplacement au maillage le plus fin dans la plage attendue")
    claim(gradient_limits["order_s_finest_min"] <= finest["order_s"]
          <= gradient_limits["order_s_finest_max"],
          "ordre de la contrainte au maillage le plus fin dans la plage attendue")

    units = d.get("thermo", "unit_checks")
    unit_limits = d.get("thermo", "thresholds/units")
    for group in units["levels"]:
        for variant in group["variants"]:
            for key, source in (
                ("max_displacement_gap_scaled", "displacement_gap_scaled"),
                ("max_stress_gap_scaled", "stress_gap_scaled"),
                ("max_reaction_gap_scaled", "reaction_gap_scaled"),
                ("max_temperature_error_K", "temperature_error_K"),
            ):
                claim(variant[source] <= unit_limits[key],
                      f"unités thermoélastiques : {source}")
    for key, source in (
        ("max_displacement_gap_scaled", "displacement_gap_scaled"),
        ("max_stress_gap_scaled", "stress_gap_scaled"),
        ("max_reaction_gap_scaled", "reaction_gap_scaled"),
        ("max_temperature_error_K", "temperature_error_K"),
    ):
        computed = max(variant[source] for group in units["levels"]
                       for variant in group["variants"])
        claim(math.isclose(units[key], computed, rel_tol=1e-12, abs_tol=1e-300),
              f"résumé des unités {key} cohérent avec les niveaux")

    grow = []
    for i, level in enumerate(gradient):
        p = f"gradient/levels/{i}/"
        grow.append([d.n("thermo", p + "ny"), d.n("thermo", p + "free_dofs"),
                     d.n("thermo", p + "cg/displacement_l2_relative", "s3"),
                     d.n("thermo", p + "order_u", "f3") if i else "–",
                     d.n("thermo", p + "cg/stress_l2_norm_Pa_m", "s3"),
                     d.n("thermo", p + "order_s", "f3") if i else "–",
                     d.n("thermo", p + "cg/reaction_force_balance_scaled", "s2"),
                     d.n("thermo", p + "cg/reaction_moment_balance_scaled", "s2")])

    fine_path = "gradient/levels/3/"
    return f"""
<section id="thermoelastique"><h2>Couplage thermoélastique stationnaire (T3)</h2>
<p>La plaque rectangulaire mesure L = {d.n("thermo", "case/length_m", "f1")}&nbsp;m et
H = {d.n("thermo", "case/height_m", "f1")}&nbsp;m, pour une épaisseur
t = {d.n("thermo", "case/thickness_m", "f2")}&nbsp;m. Le matériau est isotrope et homogène :
E = {d.n("thermo", "case/young_Pa", "s3")}&nbsp;Pa, ν = {d.n("thermo", "case/poisson", "f2")},
α = {d.n("thermo", "case/alpha_per_K", "s2")}&nbsp;K⁻¹, conductivité
k = {d.n("thermo", "case/conductivity_W_mK", "f1")}&nbsp;W/(m·K). Pour la dilatation uniforme,
le solveur thermique impose xmin à T = {d.n("thermo", "case/hot_K", "f1")}&nbsp;K et la référence
vaut T_ref = {d.n("thermo", "case/reference_K", "f1")}&nbsp;K, soit
ΔT = {d.n("thermo", "case/delta_T_K", "f1")}&nbsp;K. Pour le gradient homogène, tout le bord est
imposé à T = T_ref + gx x + gy y avec gx = {d.n("thermo", "case/gx_K_m", "f1")}&nbsp;K/m et
gy = {d.n("thermo", "case/gy_K_m", "f1")}&nbsp;K/m.</p>
<p>Chaque niveau appelle réellement le solveur thermique stationnaire puis transmet son résultat à
<code>PlaneModel.thermal_expansion(result, alpha=, reference=, unit=)</code> sur le même maillage,
en PCG et en LDLᵀ. Les deux binaires Blood sont reconstruits depuis les sources dont les empreintes
sont enregistrées. Les appuis sont explicites : trois composantes seulement en dilatation libre,
<code>ux = 0</code> sur xmin et xmax plus <code>uy = 0</code> à l'origine en dilatation empêchée
uniaxiale, tout le bord bloqué en biaxial, et deux nœuds pour le gradient. Le mutateur n'ajoute ni
appui ni condition cachée ; un modèle muté sans appuis est refusé par le contrôle de mécanisme.
La température élémentaire est la moyenne des trois valeurs nodales, conformément à l'intégration
sur le T3. Les chiffres ci-dessous viennent de ce couplage et non des modèles de substitution
préparatoires.</p>
<p>Mesure sur {d.s("thermo", "environment/cpu")}, noyau {d.s("thermo", "environment/kernel")},
Blood {d.s("thermo", "environment/blood")}, Python {d.s("thermo", "environment/python")}. Les
erreurs, écarts et bilans normalisés sont sans dimension dans les tableaux. Pour la dilatation
uniforme, les références sont</p>
<div class="eq">u<sub>ref</sub> = α |ΔT| max(L, H) &nbsp;·&nbsp;
σ<sub>ref</sub> = E α |ΔT| / (1 − ν) &nbsp;·&nbsp;
F<sub>ref</sub> = σ<sub>ref</sub> t max(L, H) &nbsp;·&nbsp;
M<sub>ref</sub> = F<sub>ref</sub> max(L, H)</div>
<p>Pour le gradient homogène, les références sont</p>
<div class="eq">u<sub>ref</sub> = α ‖∇T‖ L² &nbsp;·&nbsp;
σ<sub>ref</sub> = E α ‖∇T‖ H &nbsp;·&nbsp;
F<sub>ref</sub> = σ<sub>ref</sub> t L &nbsp;·&nbsp;
M<sub>ref</sub> = F<sub>ref</sub> L</div>
<p>La norme L² de la contrainte résiduelle du gradient garde son unité, Pa·m, dans son tableau.</p>
<h3>Dilatation libre et empêchée</h3>
<p>Les champs exacts sont linéaires, donc représentés exactement par les T3 : les erreurs mesurées
sont des arrondis de résolution, sans ordre de convergence à interpréter.</p>
{table("Dilatation uniforme couplée, PCG, quatre niveaux par cas",
       ["cas", "ny", "DDL libres", "erreur u", "erreur σ", "erreur réaction", "bilan force",
        "bilan moment"], rows, d.ref("thermo"))}
<p>Sur les quatre niveaux et les trois cas, le maximum de l'erreur normalisée en déplacement vaut
{d.n("thermo", "uniform_summary/max_displacement_error_scaled", "s2")}, en contrainte
{d.n("thermo", "uniform_summary/max_stress_error_scaled", "s2")} et en réaction nodale
{d.n("thermo", "uniform_summary/max_reaction_error_scaled", "s2")}. L'erreur normalisée de la
réaction intégrée par face reste sous
{d.n("thermo", "uniform_summary/max_face_reaction_error_scaled", "s2")} ; dans le cas biaxial, la
réaction normale intégrée par face atteint
{d.n("thermo", "uniform_summary/max_face_reaction_N", "s3")}&nbsp;N, soit F<sub>ref</sub>. Le bilan des
résultantes de réaction vaut au plus
{d.n("thermo", "uniform_summary/max_reaction_force_balance_scaled", "s2")} et celui des moments
{d.n("thermo", "uniform_summary/max_reaction_moment_balance_scaled", "s2")} ; le bilan annoncé par
le solveur reste sous
{d.n("thermo", "uniform_summary/max_reported_equilibrium_force_scaled", "s2")} en force et
{d.n("thermo", "uniform_summary/max_reported_equilibrium_moment_scaled", "s2")} en moment. Les
maxima propres à LDLᵀ valent
{d.n("thermo", "uniform_summary/max_ldlt_displacement_error_scaled", "s2")} en déplacement,
{d.n("thermo", "uniform_summary/max_ldlt_stress_error_scaled", "s2")} en contrainte et
{d.n("thermo", "uniform_summary/max_ldlt_reaction_error_scaled", "s2")} en réaction. L'écart
maximal entre PCG et LDLᵀ vaut
{d.n("thermo", "uniform_summary/max_cg_ldlt_displacement_gap_scaled", "s2")} en déplacement,
{d.n("thermo", "uniform_summary/max_cg_ldlt_stress_gap_scaled", "s2")} en contrainte et
{d.n("thermo", "uniform_summary/max_cg_ldlt_reaction_gap_scaled", "s2")} en réaction. Le bilan
énergétique thermique est nul sur ces champs uniformes ; il est contrôlé en valeur absolue sous
le seuil de {d.n("thermo", "thresholds/uniform/thermal_energy_imbalance_W", "s2")}&nbsp;W.</p>
<h3>Gradient thermique homogène</h3>
<p>La température linéaire est solution exacte de la conduction ; le déplacement exact est
quadratique, donc hors de l'espace des T3. L'erreur L² relative du déplacement et la norme L² de
la contrainte résiduelle décroissent avec le maillage.</p>
{table("Gradient thermique homogène, PCG, quatre niveaux emboîtés",
       ["ny", "DDL libres", "erreur L² relative de u", "ordre u", "norme L² de σ (Pa·m)",
        "ordre σ", "bilan force", "bilan moment"], grow, d.ref("thermo"))}
<p>Au maillage le plus fin, l'ordre observé vaut {d.n("thermo", fine_path + "order_u", "f3")}
pour le déplacement et {d.n("thermo", fine_path + "order_s", "f3")} pour la contrainte, proches
des valeurs asymptotiques attendues pour des T3. L'erreur relative de déplacement passe de
{d.n("thermo", "gradient/levels/0/cg/displacement_l2_relative", "s3")} à
{d.n("thermo", fine_path + "cg/displacement_l2_relative", "s3")} et la norme de contrainte de
{d.n("thermo", "gradient/levels/0/cg/stress_l2_norm_Pa_m", "s3")} à
{d.n("thermo", fine_path + "cg/stress_l2_norm_Pa_m", "s3")}&nbsp;Pa·m. Au niveau le plus fin,
les bilans de réaction valent
{d.n("thermo", fine_path + "cg/reaction_force_balance_scaled", "s2")} en force et
{d.n("thermo", fine_path + "cg/reaction_moment_balance_scaled", "s2")} en moment ; l'écart entre
la contrainte du solveur et le post-traitement thermique indépendant vaut
{d.n("thermo", fine_path + "cg/stress_postprocess_gap_scaled", "s2")} en normalisé. Le champ
thermique s'écarte de la température linéaire exacte d'au plus
{d.n("thermo", fine_path + "thermal/max_temperature_error_K", "s2")}&nbsp;K ; le bilan thermique
annoncé vaut {d.n("thermo", fine_path + "thermal/energy_imbalance_W", "s2")}&nbsp;W et reste
contrôlé en valeur absolue sous le seuil de
{d.n("thermo", "thresholds/gradient/thermal_energy_imbalance_W", "s2")}&nbsp;W.</p>
<h3>Unités et limites</h3>
<p>La conversion kelvin et degrés Celsius, les références croisées et l'unité par défaut sont
mesurées sur le cas empêché uniaxial aux quatre niveaux. L'écart maximal par rapport au calcul en
kelvin vaut {d.n("thermo", "unit_checks/max_displacement_gap_scaled", "s2")} en déplacement,
{d.n("thermo", "unit_checks/max_stress_gap_scaled", "s2")} en contrainte et
{d.n("thermo", "unit_checks/max_reaction_gap_scaled", "s2")} en réaction ; la température
convertie reste exacte à {d.n("thermo", "unit_checks/max_temperature_error_K", "s2")}&nbsp;K près.</p>
<p><strong>Hypothèses et limites.</strong> Petites déformations, élasticité linéaire isotrope et
homogène, contraintes planes T3, coefficient α scalaire unique, conduction stationnaire et maillage
structuré rectangulaire. Le couplage est unidirectionnel et sans retour du champ mécanique sur la
température ; ni la mécanique 3D, ni les matériaux multiples, ni le transitoire ne sont couverts.
Les champs uniformes ne donnent aucun ordre de convergence : leurs erreurs sont des arrondis. Le
gradient quadratique est étudié sur quatre maillages emboîtés seulement : la tendance observée ne
constitue pas une preuve de majoration d'erreur. Aucun million de DDL, aucune mesure native sur Mac
et aucune comparaison Cast3M ne sont revendiqués pour ce couplage. Les seuils de résidu et de bilan
contrôlent la résolution et l'équilibre, pas la discrétisation.</p>
</section>"""


BILAYER_LIMITS = {
    "thermal": {
        "solver_residual": 1e-8, "temperature_error_degC": 1e-6,
        "flux_error_scaled": 1e-6, "energy_imbalance_W": 1e-9,
        "boundary_flux_error_W": 1e-9, "reaction_error_W": 1e-9,
        "cg_ldlt_temperature_gap_degC": 1e-7, "cg_ldlt_flux_gap_scaled": 1e-6,
        "cg_ldlt_energy_gap_W": 1e-9,
    },
    "mechanics": {
        "solver_residual": 1e-8, "prescribed_error_scaled": 1e-11,
        "support_reaction_scaled": 1e-8, "stress_postprocess_gap_scaled": 1e-7,
        "reaction_force_balance_scaled": 1e-8,
        "reaction_moment_balance_scaled": 1e-8,
        "applied_load_force_balance_scaled": 1e-8,
        "applied_load_moment_balance_scaled": 1e-8,
        "reported_equilibrium_force_scaled": 1e-8,
        "reported_equilibrium_moment_scaled": 1e-8,
        "cg_ldlt_displacement_gap_scaled": 1e-7,
        "cg_ldlt_stress_gap_scaled": 1e-7,
        "cg_ldlt_reaction_gap_scaled": 1e-7,
    },
    "convergence": {
        "order_u_finest_min": 1.65, "order_u_finest_max": 2.15,
        "order_s_finest_min": 0.8, "order_s_finest_max": 1.2,
        "finest_displacement_l2_relative_max": 1e-2,
        "finest_stress_l2_error_scaled_max": 1e-1,
        "finest_interface_jump_error_scaled_max": 5e-2,
    },
}


def bilayer(d):
    key = "bilayer"
    claim(d.get(key, "case") == "bicouche_plan_stress_t3",
          "le fichier décrit le bicouche thermoélastique T3")
    claim(d.get(key, "passed") is True and d.get(key, "failures") == [],
          "la validation bicouche thermoélastique réussit tous ses contrôles")
    levels = d.get(key, "levels")
    claim(len(levels) == 4 and [l["ny"] for l in levels] == [4, 8, 16, 32]
          and d.get(key, "parameters/levels_ny") == [4, 8, 16, 32],
          "niveaux bicouche attendus : ny = 4, 8, 16, 32")
    params = d.get(key, "parameters")
    ref = d.get(key, "reference")
    limits = d.get(key, "thresholds")
    claim(limits == BILAYER_LIMITS, "seuils bicouche conformes au banc de validation")
    claim(params["length_m"] > 0 and params["height_m"] > 0
          and params["layer_height_m"] > 0 and params["thickness_m"] > 0
          and params["height_m"] == 2 * params["layer_height_m"],
          "géométrie bicouche cohérente")
    claim(params["T_bottom_degC"] == ref["T_interfaces_degC"][0]
          and params["T_top_degC"] == ref["T_interfaces_degC"][2]
          and ref["T_interfaces_degC"][1] == 40.0,
          "températures d'interface de référence cohérentes")
    claim(math.isclose(params["T_bottom_degC"], 100.0, rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(params["T_top_degC"], 20.0, rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(params["reference_degC"], 20.0, rel_tol=1e-12, abs_tol=1e-12),
          "températures imposées du scénario bicouche")
    claim(math.isclose(params["applied_flux_W_m2"], 6000.0, rel_tol=1e-12, abs_tol=1e-12)
          and ref["heat_flux_W_m2"] == [0.0, params["applied_flux_W_m2"]],
          "flux calculé sous Dirichlet : 6000 W/m² vertical")
    for index, name in enumerate(("lower", "upper")):
        layer = ref["layers"][index]
        material = d.get(key, "materials/" + name)
        claim(layer["index"] == index
              and math.isclose(layer["young_Pa"], material["young"], rel_tol=1e-12)
              and math.isclose(layer["poisson"], material["poisson"], rel_tol=1e-12)
              and math.isclose(layer["alpha_per_K"], material["alpha"], rel_tol=1e-12)
              and math.isclose(layer["conductivity_W_mK"],
                               material["conductivity"], rel_tol=1e-12),
              f"matériau {name} cohérent avec la référence")
    lower, upper = ref["layers"]
    claim(ref["y_interfaces_m"] == [0.0, params["layer_height_m"], params["height_m"]]
          and lower["y0_m"] == 0.0 and lower["y1_m"] == params["layer_height_m"]
          and upper["y0_m"] == params["layer_height_m"]
          and upper["y1_m"] == params["height_m"],
          "interfaces du bicouche cohérentes")
    claim(ref["interface_sigma_xx_Pa"] == [lower["sigma_xx_y1_Pa"],
                                           upper["sigma_xx_y0_Pa"]]
          and math.isclose(ref["interface_jump_Pa"],
                           lower["sigma_xx_y1_Pa"] - upper["sigma_xx_y0_Pa"],
                           rel_tol=1e-12, abs_tol=1e-9),
          "saut analytique cohérent avec les limites des couches")
    claim(lower["sigma_xx_y1_Pa"] > 0 > upper["sigma_xx_y0_Pa"],
          "le saut analytique traverse zéro")
    claim(math.isclose(ref["free_strain_micro_at_y0"],
                       ref["strain_axial_at_y0"] * 1e6, rel_tol=1e-12, abs_tol=1e-12)
          and math.isclose(ref["free_strain_micro_at_interface"],
                           (ref["strain_axial_at_y0"] + ref["strain_gradient_per_m"]
                            * params["layer_height_m"]) * 1e6,
                           rel_tol=1e-12, abs_tol=1e-12),
          "déformations axiales libres cohérentes")
    formula = ref["go_strain_formula_check"]
    claim(math.isclose(formula["z0"], 11040.0 / 13.0, rel_tol=1e-12)
          and math.isclose(formula["z1"], 5160.0 / 13.0, rel_tol=1e-12)
          and math.isclose(ref["free_strain_micro_at_y0"], 11040.0 / 13.0, rel_tol=1e-12)
          and math.isclose(ref["free_strain_micro_at_interface"], 5160.0 / 13.0, rel_tol=1e-12),
          "formule de déformation axiale libre cohérente")
    claim(math.isclose(ref["support_uy_at_L0_m"],
                       ref["support_uy_curvature_formula_m"], rel_tol=1e-12, abs_tol=1e-15)
          and math.isclose(ref["support_uy_at_L0_m"],
                           -0.5 * ref["strain_gradient_per_m"] * params["length_m"] ** 2,
                           rel_tol=1e-12, abs_tol=1e-15),
          "déplacement vertical d'appui cohérent avec la courbure")
    identity = ref["layer_identities_Pa"]
    claim(abs(identity["sum_l_plus_h"]) <= 1e-5
          and abs(identity["sum_weighted_3i1_l_3i2_h"]) <= 1e-5,
          "identités analytiques des efforts aux extrémités vérifiées")
    for field in ("solver_sources_sha256", "plane_sources_sha256",
                  "thermal_sources_sha256", "plane_binary_sha256",
                  "thermal_binary_sha256"):
        claim(re.fullmatch(r"[0-9a-f]{64}",
                           d.get(key, "environment/" + field)) is not None,
              f"empreinte bicouche {field} au format SHA-256")

    sigma_scale = max(abs(layer["sigma_xx_y0_Pa"]) for layer in ref["layers"])
    force_scale = sigma_scale * params["thickness_m"] * params["height_m"]
    moment_scale = force_scale * params["length_m"]
    area_scale = math.sqrt(params["length_m"] * params["height_m"])
    q_scale = abs(ref["heat_flux_W_m2"][1])
    for i, level in enumerate(levels):
        ny = level["ny"]
        claim(level["nx"] == 2 * ny
              and level["nodes"] == (2 * ny + 1) * (ny + 1)
              and level["elements"] == 4 * ny * ny
              and level["dofs"] == 2 * level["nodes"]
              and level["fixed_dofs"] == 3
              and level["free_dofs"] == level["dofs"] - level["fixed_dofs"]
              and math.isclose(level["h_m"], params["length_m"] / (2 * ny),
                               rel_tol=1e-12, abs_tol=1e-15),
              f"géométrie et DDL bicouche cohérents au niveau {ny}")
        for method in ("cg", "ldlt"):
            m = level[method]
            t = level["thermal"][method]
            claim(m["method"] == method and t["method"] == method,
                  f"bicouche/{ny}/{method} : méthode déclarée")
            claim((m["factor_bytes"] == 0) == (method == "cg")
                  and (t["factor_bytes"] == 0) == (method == "cg"),
                  f"bicouche/{ny}/{method} : facteur direct cohérent")
            claim(t["residual"] <= limits["thermal"]["solver_residual"],
                  f"bicouche/{ny}/{method} : résidu thermique")
            for field, limit in (
                    ("temperature_error_degC", "temperature_error_degC"),
                    ("flux_error_scaled", "flux_error_scaled"),
                    ("boundary_flux_error_W", "boundary_flux_error_W"),
                    ("reaction_error_W", "reaction_error_W")):
                claim(t[field] <= limits["thermal"][limit],
                      f"bicouche/{ny}/{method} : contrôle thermique {field}")
            claim(abs(t["imbalance_W"]) <= limits["thermal"]["energy_imbalance_W"]
                  and math.isclose(t["energy_imbalance_abs_W"], abs(t["imbalance_W"]),
                                   rel_tol=1e-12, abs_tol=1e-300),
                  f"bicouche/{ny}/{method} : bilan thermique absolu")
            claim(t["source_W"] == 0.0
                  and math.isclose(t["boundary_flux_W"], 24.0,
                                   rel_tol=1e-12, abs_tol=1e-12)
                  and math.isclose(t["boundary_flux_expected_W"], 24.0,
                                   rel_tol=1e-12, abs_tol=1e-12)
                  and math.isclose(t["reaction_W"], -24.0,
                                   rel_tol=1e-12, abs_tol=1e-9),
                  f"bicouche/{ny}/{method} : charge de 24 W et réaction -24 W")
            claim(math.isclose(t["flux_error_scaled"],
                               t["flux_error_W_m2"] / q_scale,
                               rel_tol=1e-10, abs_tol=1e-300),
                  f"bicouche/{ny}/{method} : normalisation de l'erreur de flux")
            claim(m["residual"] <= limits["mechanics"]["solver_residual"],
                  f"bicouche/{ny}/{method} : résidu mécanique")
            for field in ("prescribed_error_scaled", "support_reaction_scaled",
                          "stress_postprocess_gap_scaled",
                          "reaction_force_balance_scaled",
                          "reaction_moment_balance_scaled",
                          "applied_load_force_balance_scaled",
                          "applied_load_moment_balance_scaled",
                          "reported_equilibrium_force_scaled",
                          "reported_equilibrium_moment_scaled"):
                claim(m[field] <= limits["mechanics"][field],
                      f"bicouche/{ny}/{method} : contrôle mécanique {field}")
            # This benchmark restores all three prescribed DOFs exactly.
            claim(m["prescribed_error_m"] == m["prescribed_error_scaled"] == 0.0,
                  f"bicouche/{ny}/{method} : déplacement imposé non restitué")
            exact_norm = m["displacement_l2_exact_norm"]
            error_norm = m["displacement_l2_error_norm"]
            claim(math.isfinite(exact_norm) and exact_norm > 0
                  and math.isfinite(error_norm) and error_norm >= 0
                  and math.isclose(m["displacement_l2_relative"], error_norm / exact_norm,
                                   rel_tol=1e-10, abs_tol=1e-300),
                  f"bicouche/{ny}/{method} : norme relative du déplacement incohérente")
            for absolute, scaled, scale in (
                    ("support_reaction_max_N", "support_reaction_scaled", force_scale),
                    ("reaction_force_balance_N", "reaction_force_balance_scaled", force_scale),
                    ("reaction_moment_balance_Nm", "reaction_moment_balance_scaled", moment_scale),
                    ("applied_load_force_balance_N", "applied_load_force_balance_scaled", force_scale),
                    ("applied_load_moment_balance_Nm", "applied_load_moment_balance_scaled", moment_scale),
                    ("reported_equilibrium_force_N", "reported_equilibrium_force_scaled", force_scale),
                    ("reported_equilibrium_moment_Nm", "reported_equilibrium_moment_scaled", moment_scale)):
                claim(math.isclose(m[scaled], m[absolute] / scale,
                                   rel_tol=1e-10, abs_tol=1e-300),
                      f"bicouche/{ny}/{method} : relation absolu/normalisé {absolute}")
            claim(math.isclose(m["stress_postprocess_gap_scaled"],
                               m["stress_postprocess_gap_Pa"] / sigma_scale,
                               rel_tol=1e-10, abs_tol=1e-300)
                  and math.isclose(m["stress_l2_error_scaled"],
                                   m["stress_l2_error_Pa_m"] / (sigma_scale * area_scale),
                                   rel_tol=1e-10, abs_tol=1e-300)
                  and math.isclose(m["stress_max_error_scaled"],
                                   m["stress_max_error_Pa"] / sigma_scale,
                                   rel_tol=1e-10, abs_tol=1e-300),
                  f"bicouche/{ny}/{method} : normalisations de contrainte")
            expected = level["cg"]["interface_jump_expected_Pa"]
            claim(math.isclose(m["interface_jump_expected_Pa"], expected,
                               rel_tol=1e-12, abs_tol=1e-300)
                  and math.isclose(m["interface_jump_expected_Pa"],
                                   ref["interface_jump_Pa"], rel_tol=1e-12, abs_tol=1e-9),
                  f"bicouche/{ny}/{method} : saut analytique attendu")
            claim(math.isclose(m["interface_jump_Pa"],
                               m["interface_stress_lower_Pa"] - m["interface_stress_upper_Pa"],
                               rel_tol=1e-12, abs_tol=1e-6),
                  f"bicouche/{ny}/{method} : saut = moyenne sous - moyenne au-dessus")
            error = abs(m["interface_jump_Pa"] - expected) / abs(expected)
            claim(math.isclose(error, m["interface_jump_error_scaled"],
                               rel_tol=1e-12, abs_tol=1e-14),
                  f"bicouche/{ny}/{method} : erreur relative du saut")
        gaps = level["cg_ldlt"]
        for field, limit in (
                ("displacement_gap_scaled", "cg_ldlt_displacement_gap_scaled"),
                ("stress_gap_scaled", "cg_ldlt_stress_gap_scaled"),
                ("reaction_gap_scaled", "cg_ldlt_reaction_gap_scaled")):
            claim(gaps[field] <= limits["mechanics"][limit],
                  f"bicouche/{ny} : accord PCG/LDLᵀ {field}")
        tgaps = level["thermal_cg_ldlt"]
        for field, limit in (
                ("temperature_gap_degC", "cg_ldlt_temperature_gap_degC"),
                ("flux_gap_scaled", "cg_ldlt_flux_gap_scaled"),
                ("energy_gap_W", "cg_ldlt_energy_gap_W")):
            claim(tgaps[field] <= limits["thermal"][limit],
                  f"bicouche/{ny} : accord thermique PCG/LDLᵀ {field}")
        if i:
            coarse = levels[i - 1]
            order_u = math.log2(coarse["cg"]["displacement_l2_relative"]
                                / level["cg"]["displacement_l2_relative"])
            order_s = math.log2(coarse["cg"]["stress_l2_error_Pa_m"]
                                / level["cg"]["stress_l2_error_Pa_m"])
            claim(math.isclose(level["order_u"], order_u, rel_tol=1e-12, abs_tol=1e-14)
                  and math.isclose(level["order_s"], order_s, rel_tol=1e-12, abs_tol=1e-14),
                  f"ordres bicouche recalculés au niveau {ny}")
            for method in ("cg", "ldlt"):
                claim(level[method]["displacement_l2_relative"]
                      < coarse[method]["displacement_l2_relative"]
                      and level[method]["stress_l2_error_Pa_m"]
                      < coarse[method]["stress_l2_error_Pa_m"],
                      f"erreurs bicouche décroissantes au niveau {ny} ({method})")
            claim(level["order_u"] > 0 and level["order_s"] > 0,
                  f"ordres bicouche positifs au niveau {ny}")
        else:
            claim("order_u" not in level and "order_s" not in level,
                  "pas d'ordre au maillage grossier du bicouche")
    finest = levels[-1]
    for method in ("cg", "ldlt"):
        m = finest[method]
        error = abs(m["interface_jump_Pa"] - m["interface_jump_expected_Pa"]) / abs(
            m["interface_jump_expected_Pa"])
        claim(error <= limits["convergence"]["finest_interface_jump_error_scaled_max"],
              f"bicouche : saut à l'interface sous le seuil ({method})")
        claim(finest[method]["displacement_l2_relative"]
              <= limits["convergence"]["finest_displacement_l2_relative_max"],
              f"erreur L² de déplacement bicouche sous le seuil ({method})")
        claim(finest[method]["stress_l2_error_scaled"]
              <= limits["convergence"]["finest_stress_l2_error_scaled_max"],
              f"erreur L² de contrainte bicouche sous le seuil ({method})")
    claim(limits["convergence"]["order_u_finest_min"] <= finest["order_u"]
          <= limits["convergence"]["order_u_finest_max"],
          "ordre du déplacement bicouche au maillage le plus fin dans la plage attendue")
    claim(limits["convergence"]["order_s_finest_min"] <= finest["order_s"]
          <= limits["convergence"]["order_s_finest_max"],
          "ordre de la contrainte bicouche au maillage le plus fin dans la plage attendue")

    summary_values = {
        "max_thermal_temperature_error_degC": max(
            l["thermal"][m]["temperature_error_degC"] for l in levels for m in ("cg", "ldlt")),
        "max_thermal_flux_error_scaled": max(
            l["thermal"][m]["flux_error_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_thermal_energy_imbalance_W": max(
            l["thermal"][m]["energy_imbalance_abs_W"] for l in levels for m in ("cg", "ldlt")),
        "max_thermal_cg_ldlt_temperature_gap_degC": max(
            l["thermal_cg_ldlt"]["temperature_gap_degC"] for l in levels),
        "max_displacement_l2_relative_finest": finest["cg"]["displacement_l2_relative"],
        "finest_displacement_order": finest["order_u"],
        "finest_stress_order": finest["order_s"],
        "max_prescribed_error_scaled": max(
            l[m]["prescribed_error_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_support_reaction_scaled": max(
            l[m]["support_reaction_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_stress_postprocess_gap_scaled": max(
            l[m]["stress_postprocess_gap_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_reaction_force_balance_scaled": max(
            l[m]["reaction_force_balance_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_reaction_moment_balance_scaled": max(
            l[m]["reaction_moment_balance_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_applied_load_force_balance_scaled": max(
            l[m]["applied_load_force_balance_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_applied_load_moment_balance_scaled": max(
            l[m]["applied_load_moment_balance_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_reported_equilibrium_force_scaled": max(
            l[m]["reported_equilibrium_force_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_reported_equilibrium_moment_scaled": max(
            l[m]["reported_equilibrium_moment_scaled"] for l in levels for m in ("cg", "ldlt")),
        "max_cg_ldlt_displacement_gap_scaled": max(
            l["cg_ldlt"]["displacement_gap_scaled"] for l in levels),
        "max_cg_ldlt_stress_gap_scaled": max(
            l["cg_ldlt"]["stress_gap_scaled"] for l in levels),
        "max_cg_ldlt_reaction_gap_scaled": max(
            l["cg_ldlt"]["reaction_gap_scaled"] for l in levels),
    }
    for name, computed in summary_values.items():
        claim(math.isclose(d.get(key, "summary/" + name), computed,
                           rel_tol=1e-12, abs_tol=1e-300),
              f"résumé bicouche {name} cohérent avec les niveaux")

    def max_path(paths):
        best = None
        for path in paths:
            value = d.get(key, path)
            if best is None or value > best[1]:
                best = (path, value)
        return best[0]

    def mechanical_paths(field):
        return [f"levels/{i}/{m}/{field}"
                for i in range(len(levels)) for m in ("cg", "ldlt")]

    def residual_path(method):
        paths = []
        for i in range(len(levels)):
            paths.extend([f"levels/{i}/thermal/{method}/residual",
                          f"levels/{i}/{method}/residual"])
        return max_path(paths)

    material_rows = [
        ["inférieure", d.n(key, "materials/lower/conductivity", "f1"),
         d.n(key, "materials/lower/young", "s3"),
         d.n(key, "materials/lower/poisson", "f2"),
         d.n(key, "materials/lower/alpha", "s2")],
        ["supérieure", d.n(key, "materials/upper/conductivity", "f1"),
         d.n(key, "materials/upper/young", "s3"),
         d.n(key, "materials/upper/poisson", "f2"),
         d.n(key, "materials/upper/alpha", "s2")],
    ]
    reference_rows = [
        ["températures aux interfaces (°C)",
         f'{d.n(key, "reference/T_interfaces_degC/0", "f0")} / '
         f'{d.n(key, "reference/T_interfaces_degC/1", "f0")} / '
         f'{d.n(key, "reference/T_interfaces_degC/2", "f0")}'],
        ["flux vertical calculé (W/m²)",
         d.n(key, "reference/heat_flux_W_m2/1", "f0")],
        ["déformation axiale libre en bas (µε)",
         d.n(key, "reference/free_strain_micro_at_y0", "f3")],
        ["déformation axiale libre à l'interface (µε)",
         d.n(key, "reference/free_strain_micro_at_interface", "f3")],
        ["pente de déformation axiale (m⁻¹)",
         d.n(key, "reference/strain_gradient_per_m", "s3")],
        ["σ_xx limite basse, couche inférieure (MPa)",
         d.n(key, "reference/layers/0/sigma_xx_y0_Pa", "f3", "mega")],
        ["σ_xx limite haute, couche inférieure (MPa)",
         d.n(key, "reference/layers/0/sigma_xx_y1_Pa", "f3", "mega")],
        ["σ_xx limite basse, couche supérieure (MPa)",
         d.n(key, "reference/layers/1/sigma_xx_y0_Pa", "f3", "mega")],
        ["σ_xx limite haute, couche supérieure (MPa)",
         d.n(key, "reference/layers/1/sigma_xx_y1_Pa", "f3", "mega")],
        ["saut analytique à l'interface (MPa)",
         d.n(key, "reference/interface_jump_Pa", "f3", "mega")],
        ["déplacement vertical imposé en bas à droite (mm)",
         d.n(key, "reference/support_uy_at_L0_m", "f3", "mm")],
    ]
    thermal_rows = []
    for i, level in enumerate(levels):
        p = f"levels/{i}/"
        thermal_rows.append([
            d.n(key, p + "ny"),
            d.n(key, p + "thermal/cg/iterations") + " / "
            + d.n(key, p + "thermal/ldlt/iterations"),
            d.n(key, p + "thermal/cg/temperature_error_degC", "s2") + " / "
            + d.n(key, p + "thermal/ldlt/temperature_error_degC", "s2"),
            d.n(key, p + "thermal/cg/flux_error_scaled", "s2") + " / "
            + d.n(key, p + "thermal/ldlt/flux_error_scaled", "s2"),
            d.n(key, p + "thermal/cg/energy_imbalance_abs_W", "s2") + " / "
            + d.n(key, p + "thermal/ldlt/energy_imbalance_abs_W", "s2"),
        ])
    convergence_rows = []
    jump_rows = []
    for i, level in enumerate(levels):
        p = f"levels/{i}/"
        convergence_rows.append([
            d.n(key, p + "ny"),
            d.n(key, p + "free_dofs"),
            d.n(key, p + "cg/displacement_l2_relative", "s3"),
            d.n(key, p + "order_u", "f3") if i else "–",
            d.n(key, p + "cg/stress_l2_error_Pa_m", "s3"),
            d.n(key, p + "cg/stress_l2_error_scaled", "s3"),
            d.n(key, p + "order_s", "f3") if i else "–",
            d.n(key, p + "cg/stress_max_error_Pa", "f1", "mega"),
        ])
        jump_rows.append([
            d.n(key, p + "ny"),
            d.n(key, p + "cg/interface_stress_lower_Pa", "f4", "mega"),
            d.n(key, p + "cg/interface_stress_upper_Pa", "f4", "mega"),
            d.n(key, p + "cg/interface_jump_Pa", "f4", "mega"),
            d.n(key, p + "cg/interface_jump_expected_Pa", "f4", "mega"),
            d.n(key, p + "cg/interface_jump_error_scaled", "s3"),
        ])
    balance_rows = [
        ["écart aux appuis prescrits",
         d.n(key, max_path(mechanical_paths("prescribed_error_m")), "s2"), "m",
         d.n(key, "summary/max_prescribed_error_scaled", "s2")],
        ["réaction d'appui",
         d.n(key, max_path(mechanical_paths("support_reaction_max_N")), "s2"), "N",
         d.n(key, "summary/max_support_reaction_scaled", "s2")],
        ["écart de post-traitement de contrainte",
         d.n(key, max_path(mechanical_paths("stress_postprocess_gap_Pa")), "s2"), "Pa",
         d.n(key, "summary/max_stress_postprocess_gap_scaled", "s2")],
        ["bilan des résultantes de réaction",
         d.n(key, max_path(mechanical_paths("reaction_force_balance_N")), "s2"), "N",
         d.n(key, "summary/max_reaction_force_balance_scaled", "s2")],
        ["bilan des moments de réaction",
         d.n(key, max_path(mechanical_paths("reaction_moment_balance_Nm")), "s2"), "N·m",
         d.n(key, "summary/max_reaction_moment_balance_scaled", "s2")],
        ["bilan des efforts appliqués, force",
         d.n(key, max_path(mechanical_paths("applied_load_force_balance_N")), "s2"), "N",
         d.n(key, "summary/max_applied_load_force_balance_scaled", "s2")],
        ["bilan des efforts appliqués, moment",
         d.n(key, max_path(mechanical_paths("applied_load_moment_balance_Nm")), "s2"), "N·m",
         d.n(key, "summary/max_applied_load_moment_balance_scaled", "s2")],
        ["équilibre annoncé par le solveur, force",
         d.n(key, max_path(mechanical_paths("reported_equilibrium_force_N")), "s2"), "N",
         d.n(key, "summary/max_reported_equilibrium_force_scaled", "s2")],
        ["équilibre annoncé par le solveur, moment",
         d.n(key, max_path(mechanical_paths("reported_equilibrium_moment_Nm")), "s2"), "N·m",
         d.n(key, "summary/max_reported_equilibrium_moment_scaled", "s2")],
        ["écart PCG/LDLᵀ de déplacement", "–", "–",
         d.n(key, "summary/max_cg_ldlt_displacement_gap_scaled", "s2")],
        ["écart PCG/LDLᵀ de contrainte", "–", "–",
         d.n(key, "summary/max_cg_ldlt_stress_gap_scaled", "s2")],
        ["écart PCG/LDLᵀ de réaction", "–", "–",
         d.n(key, "summary/max_cg_ldlt_reaction_gap_scaled", "s2")],
        ["résidu maximal PCG", "–", "–", d.n(key, residual_path("cg"), "s2")],
        ["résidu maximal LDLᵀ", "–", "–", d.n(key, residual_path("ldlt"), "s2")],
    ]
    chart = loglog(
        "fig-bilayer",
        "Bicouche T3 : erreurs normalisées selon la taille de maille",
        "L'erreur L² relative du déplacement et l'erreur L² de contrainte normalisée "
        "décroissent avec la taille de maille.",
        "taille de maille h (m)", "erreur normalisée",
        [("déplacement", [(l["h_m"], l["cg"]["displacement_l2_relative"]) for l in levels]),
         ("contrainte", [(l["h_m"], l["cg"]["stress_l2_error_scaled"]) for l in levels])])
    return f"""
<section id="bicouche"><h2>Bicouche thermoélastique T3 à deux matériaux</h2>
<p>La plaque rectangulaire mesure L = {d.n(key, "parameters/length_m", "f1")}&nbsp;m,
H = {d.n(key, "parameters/height_m", "f1")}&nbsp;m et t = {d.n(key, "parameters/thickness_m", "f2")}&nbsp;m.
Elle est formée de deux couches horizontales de
h<sub>c</sub> = {d.n(key, "parameters/layer_height_m", "f1")}&nbsp;m. Les températures imposées
valent T<sub>bas</sub> = {d.n(key, "parameters/T_bottom_degC", "f0")}&nbsp;°C en bas et
T<sub>haut</sub> = {d.n(key, "parameters/T_top_degC", "f0")}&nbsp;°C en haut, pour une référence
T<sub>ref</sub> = {d.n(key, "parameters/reference_degC", "f0")}&nbsp;°C. Le même maillage, les mêmes
groupes de cellules et les mêmes matériaux servent au modèle thermique et au modèle mécanique ;
<code>assign_material</code> affecte les propriétés par élément et
<code>thermal_expansion(field, reference=20, unit="degC")</code> utilise le coefficient
<em>α</em> propre à chaque matériau sans en ajouter un global.</p>
{table("Matériaux du bicouche, de bas en haut",
       ["couche", "k (W/(m·K))", "E (Pa)", "ν", "α (K⁻¹)"], material_rows, d.ref(key))}
<p>La conduction stationnaire impose la continuité de la température et du flux normal à
l'interface. Les températures imposées déterminent le flux vertical, calculé sous conditions de
Dirichlet : c'est la valeur de référence du flux, et non une condition de Neumann qui piloterait
le champ. Le flux de {d.n(key, "parameters/applied_flux_W_m2", "f0")}&nbsp;W/m² ajouté sur le bord
inférieur déjà à température imposée représente une charge de
{d.n(key, "levels/0/thermal/cg/boundary_flux_W", "f0")}&nbsp;W (produit du flux par la longueur et
l'épaisseur). Cette charge laisse la température et le flux interne inchangés.
La réaction thermique totale signée vaut {d.n(key, "levels/0/thermal/cg/reaction_W", "f0")}&nbsp;W.
Le déséquilibre énergétique est contrôlé en valeur absolue en watts, tandis que l'erreur de flux
est normalisée par le flux de référence et que l'erreur de température est en °C, comme l'écart
en kelvin.</p>
<div class="eq">q<sub>y</sub> = −k<sub>i</sub> dT/dy = constante &nbsp;·&nbsp;
T(y<sub>i</sub><sup>+</sup>) = T(y<sub>i</sub><sup>−</sup>) &nbsp;·&nbsp;
q<sub>y</sub> = (T<sub>bas</sub> − T<sub>haut</sub>) / (h<sub>c</sub>/k<sub>1</sub> + h<sub>c</sub>/k<sub>2</sub>)</div>
<div class="eq">σ = D<sub>i</sub> (ε − α<sub>i</sub> (T − T<sub>ref</sub>) I) &nbsp;·&nbsp;
div σ = 0 &nbsp;·&nbsp;
ε<sub>xx</sub>(y) = a + b y &nbsp;·&nbsp;
σ<sub>xx</sub>(y) = E<sub>i</sub> (ε<sub>xx</sub>(y) − α<sub>i</sub>(T(y) − T<sub>ref</sub>))</div>
<p>La référence analytique indépendante est calculée en virgule flottante. Les tests
vérifient les déformations, les contraintes et les bilans à l’aide de fractions exactes. Les déformations
axiales libres valent {d.n(key, "reference/free_strain_micro_at_y0", "f3")}&nbsp;µε en bas et
{d.n(key, "reference/free_strain_micro_at_interface", "f3")}&nbsp;µε à l'interface, avec une pente
de {d.n(key, "reference/strain_gradient_per_m", "s3")}&nbsp;m⁻¹. Les efforts nodaux analytiques aux
extrémités sont intégrés arête par arête avec les deux valeurs de contrainte de la couche de
l'arête et le signe de la normale sortante ; la discontinuité n'est jamais moyennée. Les appuis
explicites <code>ux = uy = 0</code> en bas à gauche et
<code>uy = {d.n(key, "reference/support_uy_at_L0_m", "s3")}</code>&nbsp;m en bas à droite retirent
seulement les trois mouvements rigides. Le mutateur n'ajoute aucun appui caché : un modèle sans
ces appuis est refusé par le contrôle de mécanisme.</p>
{table("Référence analytique du bicouche T3", ["grandeur", "valeur"], reference_rows, d.ref(key))}
<p>Chaque niveau appelle réellement les binaires <code>plane</code> et <code>thermal</code>, en
PCG et en LDLᵀ, sur quatre maillages conformes <code>ny = 4, 8, 16, 32</code> avec
<code>nx = 2 ny</code>. Les deux bords horizontaux sont à température imposée ; les DDL
thermiques libres valent <code>(2 ny + 1)(ny − 1)</code>. Les DDL mécaniques libres valent
<code>2 N − 3</code>, les trois appuis étant explicites. Les résultats ci-dessous proviennent des
solveurs réels et non de modèles de substitution.</p>
{table("Thermique du bicouche, PCG / LDLᵀ, quatre niveaux",
       ["ny", "itér. PCG / LDLᵀ", "erreur T PCG / LDLᵀ (°C)",
        "erreur flux normalisée PCG / LDLᵀ", "déséquilibre absolu PCG / LDLᵀ (W)"],
       thermal_rows, d.ref(key))}
<p>Sur l'ensemble des niveaux et des deux méthodes, l'erreur maximale de température vaut
{d.n(key, "summary/max_thermal_temperature_error_degC", "s2")}&nbsp;°C, l'erreur de flux
normalisée {d.n(key, "summary/max_thermal_flux_error_scaled", "s2")} et le déséquilibre absolu
maximal {d.n(key, "summary/max_thermal_energy_imbalance_W", "s2")}&nbsp;W, sous le seuil de
{d.n(key, "thresholds/thermal/energy_imbalance_W", "s2")}&nbsp;W. L'écart maximal PCG/LDLᵀ de
température vaut {d.n(key, "summary/max_thermal_cg_ldlt_temperature_gap_degC", "s2")}&nbsp;°C.</p>
<h3>Convergence mécanique et saut à l'interface</h3>
{chart}
{table("Convergence mécanique du bicouche, PCG, quatre maillages emboîtés",
       ["ny", "DDL libres", "erreur L² relative de u", "ordre u", "erreur L² de σ (Pa·m)",
        "erreur σ normalisée", "ordre σ", "erreur σ max (MPa)"],
       convergence_rows, d.ref(key))}
<p>Les erreurs de déplacement et de contrainte diminuent à chaque raffinement. Au maillage le plus
fin, les ordres observés valent {d.n(key, "levels/3/order_u", "f3")} pour le déplacement et
{d.n(key, "levels/3/order_s", "f3")} pour la contrainte, dans les plages attendues. L'erreur L²
relative du déplacement atteint {d.n(key, "summary/max_displacement_l2_relative_finest", "s3")}.
Les deux solveurs coïncident à mieux que
{d.n(key, "summary/max_cg_ldlt_stress_gap_scaled", "s2")} en contrainte normalisée.</p>
<p>La contrainte T3 est constante par triangle. Les valeurs du tableau suivant sont donc des
moyennes de σ_xx sur les rangées de triangles immédiatement sous et au-dessus de l'interface,
et non des valeurs ponctuelles aux nœuds. Les limites analytiques sont des limites unilatérales,
et le saut est leur différence. Pour chaque solveur, le verdict exige au maillage le plus fin une
erreur relative inférieure ou égale à
{d.n(key, "thresholds/convergence/finest_interface_jump_error_scaled_max", "f0", "pct")}&nbsp;%.</p>
{table("Discontinuité de σ_xx à l'interface, moyennes par rangée, PCG",
       ["ny", "σ_xx sous l'interface (MPa)", "σ_xx au-dessus (MPa)", "saut (MPa)",
        "saut analytique (MPa)", "erreur relative du saut"], jump_rows, d.ref(key))}
<p>Les bilans et réactions ci-dessous donnent le maximum sur les quatre niveaux et les deux
méthodes. Les quantités normalisées sont sans dimension : le déplacement par le déplacement
exact maximal, la contrainte par la contrainte de référence
|σ_xx| de la couche inférieure en bas, la force par σ<sub>ref</sub> t H et le moment par la force
de référence fois L. La réaction d'appui est donnée en newtons absolus et en valeur normalisée :
sa valeur absolue reste de l'ordre du résidu du solveur, pas d'un effort imposé. De même, le
bilan thermique et la réaction thermique sont en watts absolus, sans normalisation.</p>
{table("Bilans, réactions et résidus du bicouche, maximum sur les niveaux et méthodes",
       ["grandeur", "maximum absolu", "unité", "maximum normalisé"], balance_rows, d.ref(key))}
<p>Le scénario <code>python/examples/bilayer.py</code> réutilise le même maillage, les mêmes groupes
et la même fonction <code>run_scenario</code> ; il résout le cas de base à interface
{d.n(key, "reference/T_interfaces_degC/1", "f0")}&nbsp;°C puis les matériaux échangés, sans
réécrire les appuis ni les charges, ce qui porte l'interface exacte à
{d.lit("bilayer_note", "80")}&nbsp;°C. Il imprime les valeurs exactes et les moyennes voisines de
l'interface et écrit un VTU si un chemin est fourni. Les empreintes des sources et des binaires
figurent dans la section des constructions et la commande reproductible est :</p>
<pre>make -C plane plane && make -C thermal thermal
python3 -I plane/validation/bilayer/measure.py --json plane/validation/bilayer/results.json
python3 -m unittest discover -s plane/validation/bilayer -v
PYTHONPATH=python python3 python/examples/bilayer.py bilayer.vtu</pre>
<p><strong>Hypothèses et limites.</strong> Contraintes planes T3, petites déformations, élasticité
linéaire isotrope par couche, conduction stationnaire et couplage unidirectionnel sans retour
thermique. Les maillages sont rectangulaires structurés et conformes, avec l'interface portée par
une ligne de nœuds et un champ thermique linéaire par morceaux. Les quatre niveaux mesurent des
ordres empiriques sans estimateur d'erreur ni majoration. La contrainte T3 constante par triangle
interdit d'évaluer directement une valeur ponctuelle à l'interface : le saut est approché par les
moyennes des rangées adjacentes et contrôlé par l'erreur de contrainte et le saut. Aucune mesure
3D, transitoire, à million de DDL, Cast3M ou sur machine virtuelle n'est revendiquée pour ce
bicouche, et aucun lancement différé n'a été effectué.</p>
</section>"""



PLASTIC_CASE_NAMES = (
    "cycle_sept_pas", "trajet_grossier", "palier_00317", "palier_00121",
    "palier_parfait", "inversion_ecrouissage_positif", "inversion_ecrouissage_nul",
    "subdivision_branches",
)
PLASTIC_ERROR_METRICS = (
    "strain_target_error_scaled", "strain_increment_error_scaled",
    "stress_error_scaled", "plastic_strain_error_scaled",
    "accumulated_plastic_strain_error_scaled", "current_yield_error_scaled",
    "tangent_error_scaled", "dissipation_increment_error_scaled",
    "cumulative_dissipation_error_scaled", "stored_energy_error_scaled",
    "work_incremental_error_scaled", "work_cumulative_error_scaled",
)
PLASTIC_THRESHOLDS = {
    "accumulated_plastic_strain_error_scaled": 1e-12,
    "cumulative_dissipation_error_scaled": 1e-12,
    "current_yield_error_scaled": 1e-12,
    "dissipation_increment_error_scaled": 1e-12,
    "plastic_strain_error_scaled": 1e-12,
    "plateau_dissipation_J_m3": 0.0,
    "plateau_energy_change_scaled": 1e-12,
    "plateau_state_change_scaled": 1e-12,
    "plateau_stress_change_scaled": 1e-12,
    "regime_mismatch_count_max": 0,
    "stored_energy_error_scaled": 1e-12,
    "strain_increment_error_scaled": 1e-12,
    "strain_target_error_scaled": 1e-12,
    "stress_error_scaled": 1e-12,
    "subdivision_energy_gap_scaled": 1e-12,
    "subdivision_state_gap_scaled": 1e-12,
    "subdivision_stress_gap_scaled": 1e-12,
    "subdivision_tangent_gap_scaled": 1e-12,
    "tangent_error_scaled": 1e-12,
    "work_cumulative_error_scaled": 1e-12,
    "work_incremental_error_scaled": 1e-12,
}
PLASTIC_COMMANDS = [
    "make -C plastic plastic",
    "python3 -I plastic/validation/measure.py --json plastic/validation/results.json",
    "python3 -m unittest discover -s plastic/validation -v",
]
PLASTIC_PLATEAUS = {
    "palier_00317": (1, 2),
    "palier_00121": (1, 2),
    "palier_parfait": (2, 3),
}


def plastic_chart(ident, steps):
    """Cycle contrainte-déformation : repères numérotés, flèches et unités."""
    strains = [step["engine"]["strain_target"] * 1e4 for step in steps]
    stresses = [step["engine"]["stress_Pa"] / 1e6 for step in steps]
    height, left, right, top, bottom = 340, 74, 620, 26, 270
    xlo, xhi = min(strains), max(strains)
    ylo, yhi = min(stresses), max(stresses)
    xpad = 0.12 * (xhi - xlo) or 1.0
    ypad = 0.14 * (yhi - ylo) or 1.0
    xlo, xhi, ylo, yhi = xlo - xpad, xhi + xpad, ylo - ypad, yhi + ypad

    def px(x):
        return left + (x - xlo) / (xhi - xlo) * (right - left)

    def py(y):
        return bottom - (y - ylo) / (yhi - ylo) * (bottom - top)

    def ticks(lo, hi, target=5):
        span = hi - lo
        raw = span / target
        mag = 10.0 ** math.floor(math.log10(raw))
        step = next(m * mag for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * mag >= raw)
        value = math.ceil(lo / step) * step
        result = []
        while value <= hi + step * 1e-9:
            result.append(0.0 if abs(value) < step * 1e-9 else value)
            value += step
        return result

    body = []
    for value in ticks(ylo, yhi):
        y = py(value)
        body.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>'
                    f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{short(value)}</text>')
    for value in ticks(xlo, xhi):
        x = px(value)
        body.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"/>'
                    f'<text x="{x:.1f}" y="{bottom + 18}" text-anchor="middle">{short(value)}</text>')
    body.append(f'<text x="{(left + right) / 2:.0f}" y="{height - 8}" text-anchor="middle">'
                f'déformation ε (10⁻⁴ m/m)</text>'
                f'<text transform="translate(14 {(top + bottom) / 2:.0f}) rotate(-90)" '
                f'text-anchor="middle">contrainte σ (MPa)</text>')
    line = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(strains, stresses))
    body.append(f'<polyline class="line s1" points="{line}"/>')
    for (x0, y0), (x1, y1) in zip(zip(strains, stresses), zip(strains[1:], stresses[1:])):
        xa, ya, xb, yb = px(x0), py(y0), px(x1), py(y1)
        dx, dy = xb - xa, yb - ya
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ux, uy = dx / length, dy / length
        mx, my = xa + 0.58 * dx, ya + 0.58 * dy
        px_perp, py_perp = -uy, ux
        body.append(
            f'<polygon class="arrow" points="{mx + 5 * ux:.1f},{my + 5 * uy:.1f} '
            f'{mx - 4 * ux + 3 * px_perp:.1f},{my - 4 * uy + 3 * py_perp:.1f} '
            f'{mx - 4 * ux - 3 * px_perp:.1f},{my - 4 * uy - 3 * py_perp:.1f}"/>')
    for index, (x, y) in enumerate(zip(strains, stresses), 1):
        cx, cy = px(x), py(y)
        if index == 1:
            lx, ly, anchor = cx + 8, cy - 7, "start"
        elif index == len(strains):
            lx, ly, anchor = cx - 8, cy + 15, "end"
        else:
            lx, ly, anchor = cx + 8, cy - 7, "start"
        body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" class="mark s1" '
                    f'data-y="{y!r}"><title>étape {index} : σ = {short(y)} MPa à ε = '
                    f'{short(strains[index - 1])}·10⁻⁴</title></circle>'
                    f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{index}</text>')
    return figure(
        ident,
        "Cycle contrainte-déformation : sept étapes numérotées dans l'ordre",
        "Courbe contrainte-déformation du cycle à sept pas ; les repères numérotés "
        "et les flèches donnent l'ordre, les axes portent la déformation en 10⁻⁴ m/m "
        "et la contrainte en MPa.",
        "".join(body), height)


def plastic(d):
    try:
        return _plastic(d)
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise SystemExit("les résultats plastiques ne soutiennent plus cette phrase : " + repr(exc))


def _plastic(d):
    key = "plastic"
    raw = d.data(key)

    def close(a, b, where, rel=1e-12, abs_tol=1e-9):
        claim(isinstance(a, (int, float)) and not isinstance(a, bool)
              and isinstance(b, (int, float)) and not isinstance(b, bool)
              and math.isfinite(a) and math.isfinite(b)
              and abs(a - b) <= abs_tol + rel * max(abs(a), abs(b)),
              f"{where} : {a!r} et {b!r} doivent coïncider")

    def finite(node, where):
        if isinstance(node, dict):
            for name, value in node.items():
                finite(value, where + "/" + str(name))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                finite(value, f"{where}/{index}")
        elif isinstance(node, (bool, str)) or node is None:
            return
        elif isinstance(node, (int, float)):
            claim(math.isfinite(node), f"{where} : nombre fini attendu")
        else:
            claim(False, f"{where} : type JSON inattendu")

    claim(isinstance(raw, dict), "le rapport plastique est un objet JSON")
    for field in ("study", "verdict", "passed", "failures", "units", "thresholds",
                  "cases", "case_summary", "summary", "hardening_comparison", "provenance"):
        claim(field in raw, f"le rapport plastique contient le champ {field}")
    finite(raw, "plastic")
    claim(raw["study"] == "point_materiel_plastique_uniaxial",
          "l'étude plastique est le point matériel uniaxial")
    claim(raw["verdict"] == "PASS" and raw["passed"] is True and raw["failures"] == [],
          "la validation du point plastique réussit sans échec")
    claim(raw["units"] == {"energy_density": "J/m^3", "modulus": "Pa",
                           "strain": "1", "stress": "Pa"},
          "les unités du rapport plastique sont SI (Pa, J/m^3, sans dimension)")
    thresholds = raw["thresholds"]
    claim(thresholds == PLASTIC_THRESHOLDS,
          "les seuils du rapport plastique correspondent au banc de validation")
    cases = raw["cases"]
    claim(isinstance(cases, list) and len(cases) == len(PLASTIC_CASE_NAMES),
          "le rapport plastique contient les huit cas attendus")
    for case, name in zip(cases, PLASTIC_CASE_NAMES):
        claim(isinstance(case, dict) and case.get("name") == name,
              f"le cas plastique {name} est présent dans l'ordre attendu")
    by_name = {case["name"]: case for case in cases}
    all_max = {metric: 0.0 for metric in PLASTIC_ERROR_METRICS}
    all_regimes = 0

    ref_keys = {
        "step", "strain_target", "strain_increment", "stress_Pa", "plastic_strain",
        "accumulated_plastic_strain", "current_yield_Pa", "consistent_tangent_Pa",
        "dissipation_increment_J_m3", "cumulative_dissipation_J_m3",
        "stored_energy_J_m3", "work_increment_J_m3", "cumulative_work_J_m3",
        "regime", "internal_breakpoints_strain", "yield_thresholds_strain",
        "work_identity_exact", "work_segments",
    }
    eng_keys = {
        "strain_target", "strain_increment", "stress_Pa", "plastic_strain",
        "accumulated_plastic_strain", "current_yield_Pa", "consistent_tangent_Pa",
        "dissipation_increment_J_m3", "cumulative_dissipation_J_m3",
        "stored_energy_J_m3", "cumulative_work_J_m3", "regime",
    }
    for case in cases:
        name = case["name"]
        for field in ("name", "description", "material", "strains", "reference_method",
                      "scales", "steps", "metrics", "reference_identities_exact"):
            claim(field in case, f"{name} : champ {field} présent")
        mat = case["material"]
        claim(isinstance(mat, dict) and {"young_Pa", "initial_yield_Pa", "hardening_Pa"} <= set(mat),
              f"{name} : matériau (E, Y, H) présent")
        young, yield0, hardening = (mat["young_Pa"], mat["initial_yield_Pa"],
                                    mat["hardening_Pa"])
        claim(young > 0 and yield0 > 0 and hardening >= 0,
              f"{name} : module positif, limite initiale positive, écrouissage positif ou nul")
        claim(isinstance(case["description"], str) and case["description"]
              and isinstance(case["reference_method"], str) and case["reference_method"],
              f"{name} : description et méthode de référence renseignées")
        claim(case["reference_identities_exact"] is True,
              f"{name} : toutes les identités rationnelles du travail sont exactes")
        strains, steps = case["strains"], case["steps"]
        claim(isinstance(strains, list) and isinstance(steps, list)
              and len(strains) == len(steps) and len(steps) > 0,
              f"{name} : un pas au moins et une déformation cible par pas")
        metrics = case["metrics"]
        claim(isinstance(metrics, dict)
              and set(PLASTIC_ERROR_METRICS) | {"regime_mismatch_count"} <= set(metrics),
              f"{name} : métriques complètes")
        prev_strain = prev_plastic = prev_alpha = prev_stored = prev_work = 0.0
        maxerr = {metric: 0.0 for metric in PLASTIC_ERROR_METRICS}
        mismatches = 0
        for index, (step, target) in enumerate(zip(steps, strains)):
            where = f"{name}/pas {index + 1}"
            claim(isinstance(step, dict) and isinstance(target, (int, float))
                  and not isinstance(target, bool), f"{where} : pas et cible numériques")
            for field in ("step", "reference", "engine", "errors_scaled", "regime_match"):
                claim(field in step, f"{where} : champ {field} présent")
            ref, engine, err = step["reference"], step["engine"], step["errors_scaled"]
            claim(isinstance(ref, dict) and ref_keys <= set(ref),
                  f"{where} : référence complète")
            claim(isinstance(engine, dict) and eng_keys <= set(engine),
                  f"{where} : mesure moteur complète")
            claim(isinstance(err, dict) and set(PLASTIC_ERROR_METRICS) <= set(err),
                  f"{where} : écarts normalisés complets")
            claim(step["step"] == index + 1, f"{where} : numérotation séquentielle")
            close(engine["strain_target"], target, where + " cible moteur")
            close(ref["strain_target"], target, where + " cible référence")
            increment = target - prev_strain
            close(engine["strain_increment"], increment, where + " incrément moteur")
            close(ref["strain_increment"], increment, where + " incrément référence")
            sigma, plastic = ref["stress_Pa"], ref["plastic_strain"]
            alpha = ref["accumulated_plastic_strain"]
            sysy = yield0 + hardening * alpha
            close(ref["current_yield_Pa"], sysy, where + " limite courante",
                  abs_tol=1e-6)
            close(ref["stored_energy_J_m3"],
                  sigma * sigma / (2.0 * young) + 0.5 * hardening * alpha * alpha,
                  where + " énergie stockée", abs_tol=1e-6)
            close(ref["cumulative_dissipation_J_m3"], yield0 * alpha,
                  where + " dissipation cumulée", abs_tol=1e-6)
            close(ref["dissipation_increment_J_m3"],
                  yield0 * (alpha - prev_alpha), where + " dissipation incrémentale",
                  abs_tol=1e-6)
            close(ref["cumulative_work_J_m3"],
                  ref["stored_energy_J_m3"] + ref["cumulative_dissipation_J_m3"],
                  where + " bilan travail = stockée + dissipée", abs_tol=1e-6)
            close(ref["cumulative_work_J_m3"], prev_work + ref["work_increment_J_m3"],
                  where + " cumul du travail", abs_tol=1e-6)
            claim(ref["work_identity_exact"] is True,
                  f"{where} : identité exacte du travail par segments")
            segments = ref["work_segments"]
            claim(isinstance(segments, list), f"{where} : segments de travail")
            close(ref["work_increment_J_m3"],
                  sum(seg["work_J_m3"] for seg in segments),
                  where + " somme des segments", abs_tol=1e-6)
            if segments:
                close(segments[0]["strain_start"], prev_strain,
                      where + " début du premier segment")
                close(segments[-1]["strain_end"], target,
                      where + " fin du dernier segment")
            else:
                claim(increment == 0.0, f"{where} : pas sans incrément sans segment")
            breaks = ref["internal_breakpoints_strain"]
            claim(isinstance(breaks, list) and len(breaks) == max(len(segments) - 1, 0),
                  f"{where} : un seuil interne entre segments consécutifs")
            direction = 1 if increment > 0 else -1
            threshold = prev_plastic + direction * (yield0 + hardening * prev_alpha) / young
            start_stress = young * (prev_strain - prev_plastic)
            for j, seg in enumerate(segments):
                for field in ("regime", "strain_start", "strain_end",
                              "stress_start_Pa", "stress_end_Pa", "work_J_m3"):
                    claim(field in seg, f"{where} : segment {j + 1} champ {field}")
                delta = seg["strain_end"] - seg["strain_start"]
                claim(direction * delta > 0, f"{where} : sens du segment {j + 1}")
                close(seg["stress_start_Pa"], start_stress,
                      where + f" continuité de contrainte {j + 1}", abs_tol=1e-6)
                flowing = direction * (seg["strain_end"] - threshold) > 1e-15
                expected = ("plastic_positive" if direction > 0 else "plastic_negative") if flowing else "elastic"
                claim(seg["regime"] == expected, f"{where} : régime du segment {j + 1}")
                if flowing:
                    close(seg["strain_start"], max(prev_strain, threshold) if direction > 0
                          else min(prev_strain, threshold), where + " entrée en plasticité",
                          abs_tol=1e-15)
                slope = young * hardening / (young + hardening) if flowing else young
                start_stress += slope * delta
                close(seg["stress_end_Pa"], start_stress,
                      where + f" contrainte finale du segment {j + 1}", abs_tol=1e-6)
                close(seg["work_J_m3"],
                      0.5 * (seg["stress_start_Pa"] + seg["stress_end_Pa"])
                      * (seg["strain_end"] - seg["strain_start"]),
                      where + f" travail affine segment {j + 1}", abs_tol=1e-6)
                if j:
                    close(segments[j - 1]["strain_end"], seg["strain_start"],
                          where + f" continuité segment {j}")
                    close(breaks[j - 1], seg["strain_start"],
                          where + f" seuil interne {j}")
            close(start_stress, sigma, where + " contrainte en fin de pas", abs_tol=1e-6)
            thresholds_strain = ref["yield_thresholds_strain"]
            claim(isinstance(thresholds_strain, dict)
                  and {"compression", "tension"} <= set(thresholds_strain),
                  f"{where} : seuils de déformation élastique présents")
            trial_yield = yield0 + hardening * prev_alpha
            close(thresholds_strain["tension"],
                  prev_plastic + trial_yield / young, where + " seuil en traction",
                  abs_tol=1e-12)
            close(thresholds_strain["compression"],
                  prev_plastic - trial_yield / young, where + " seuil en compression",
                  abs_tol=1e-12)
            regime = ref["regime"]
            claim(regime in ("elastic", "plastic"), f"{where} : régime de référence")
            expected_tangent = young if regime == "elastic" else young * hardening / (young + hardening)
            close(ref["consistent_tangent_Pa"], expected_tangent,
                  where + " tangente cohérente", abs_tol=1e-6)
            close(engine["cumulative_work_J_m3"],
                  engine["stored_energy_J_m3"] + engine["cumulative_dissipation_J_m3"],
                  where + " bilan moteur", abs_tol=1e-6)
            claim(engine["dissipation_increment_J_m3"] >= 0.0,
                  f"{where} : dissipation incrémentale positive ou nulle")
            regime_ok = (engine["regime"] == regime and regime in ("elastic", "plastic"))
            claim(regime_ok and step["regime_match"] is True,
                  f"{where} : régimes moteur et référence identiques")
            mismatches += 0 if regime_ok else 1
            scale = case["scales"]
            engine_work_increment = (engine["stored_energy_J_m3"] - prev_stored
                                     + engine["dissipation_increment_J_m3"])
            engine_work = (engine["stored_energy_J_m3"]
                           + engine["cumulative_dissipation_J_m3"])
            expected_errors = {
                "strain_target_error_scaled": abs(engine["strain_target"] - ref["strain_target"]) / scale["strain"],
                "strain_increment_error_scaled": abs(engine["strain_increment"] - ref["strain_increment"]) / scale["strain"],
                "stress_error_scaled": abs(engine["stress_Pa"] - ref["stress_Pa"]) / scale["stress_Pa"],
                "plastic_strain_error_scaled": abs(engine["plastic_strain"] - ref["plastic_strain"]) / scale["strain"],
                "accumulated_plastic_strain_error_scaled": abs(engine["accumulated_plastic_strain"] - ref["accumulated_plastic_strain"]) / scale["strain"],
                "current_yield_error_scaled": abs(engine["current_yield_Pa"] - ref["current_yield_Pa"]) / scale["stress_Pa"],
                "tangent_error_scaled": abs(engine["consistent_tangent_Pa"] - ref["consistent_tangent_Pa"]) / scale["tangent_Pa"],
                "dissipation_increment_error_scaled": abs(engine["dissipation_increment_J_m3"] - ref["dissipation_increment_J_m3"]) / scale["energy_J_m3"],
                "cumulative_dissipation_error_scaled": abs(engine["cumulative_dissipation_J_m3"] - ref["cumulative_dissipation_J_m3"]) / scale["energy_J_m3"],
                "stored_energy_error_scaled": abs(engine["stored_energy_J_m3"] - ref["stored_energy_J_m3"]) / scale["energy_J_m3"],
                "work_incremental_error_scaled": abs(engine_work_increment - ref["work_increment_J_m3"]) / scale["energy_J_m3"],
                "work_cumulative_error_scaled": abs(engine_work - ref["cumulative_work_J_m3"]) / scale["energy_J_m3"],
            }
            for metric in PLASTIC_ERROR_METRICS:
                claim(err[metric] >= 0.0, f"{where} : écart {metric} positif ou nul")
                close(err[metric], expected_errors[metric], where + " " + metric,
                      rel=1e-9, abs_tol=1e-18)
                claim(err[metric] <= thresholds[metric],
                      f"{where} : écart {metric} sous son seuil")
                maxerr[metric] = max(maxerr[metric], err[metric])
            prev_strain, prev_plastic = target, plastic
            prev_alpha = alpha
            prev_stored, prev_work = engine["stored_energy_J_m3"], ref["cumulative_work_J_m3"]
        for metric in PLASTIC_ERROR_METRICS:
            close(metrics[metric], maxerr[metric], f"{name} métrique {metric}",
                  rel=1e-9, abs_tol=1e-18)
            all_max[metric] = max(all_max[metric], metrics[metric])
        claim(metrics["regime_mismatch_count"] == mismatches == 0
              and mismatches <= thresholds["regime_mismatch_count_max"],
              f"{name} : aucun désaccord de régime")
        all_regimes += mismatches

        ref_steps = [step["reference"] for step in steps]
        computed_scales = {
            "stress_Pa": max([abs(x["stress_Pa"]) for x in ref_steps]
                             + [abs(x["current_yield_Pa"]) for x in ref_steps]
                             + [abs(yield0)]),
            "strain": max([abs(x["strain_target"]) for x in ref_steps]
                          + [abs(x["plastic_strain"]) for x in ref_steps]
                          + [abs(x["accumulated_plastic_strain"]) for x in ref_steps]
                          + [1e-12]),
            "tangent_Pa": max(abs(young), abs(hardening), 1.0),
            "energy_J_m3": max([abs(x["stored_energy_J_m3"]) for x in ref_steps]
                               + [abs(x["cumulative_dissipation_J_m3"]) for x in ref_steps]
                               + [abs(x["cumulative_work_J_m3"]) for x in ref_steps]
                               + [abs(x["work_increment_J_m3"]) for x in ref_steps]
                               + [1e-12]),
        }
        claim(isinstance(case["scales"], dict)
              and set(case["scales"]) == set(computed_scales),
              f"{name} : échelles de normalisation complètes")
        for field, value in computed_scales.items():
            close(case["scales"][field], value, f"{name} échelle {field}",
                  rel=1e-10, abs_tol=1e-12)

        if name in PLASTIC_PLATEAUS:
            claim("plateau_check" in case, f"{name} : contrôle de palier présent")
            plateau = case["plateau_check"]
            required = {"first_step", "repeated_step", "stress_change_scaled",
                        "state_change_scaled", "energy_change_scaled",
                        "dissipation_increment_J_m3", "regime", "tangent_Pa",
                        "expected_tangent_Pa", "tangent_error_scaled"}
            claim(isinstance(plateau, dict) and required <= set(plateau),
                  f"{name} : contrôle de palier complet")
            first_no, repeated_no = PLASTIC_PLATEAUS[name]
            claim(plateau["first_step"] == first_no
                  and plateau["repeated_step"] == repeated_no,
                  f"{name} : pas de palier attendus")
            first = steps[first_no - 1]["engine"]
            repeated = steps[repeated_no - 1]["engine"]
            scale = case["scales"]
            stress_change = abs(repeated["stress_Pa"] - first["stress_Pa"]) / scale["stress_Pa"]
            state_change = max(
                abs(repeated["plastic_strain"] - first["plastic_strain"]),
                abs(repeated["accumulated_plastic_strain"]
                    - first["accumulated_plastic_strain"])) / scale["strain"]
            energy_change = max(
                abs(repeated["stored_energy_J_m3"] - first["stored_energy_J_m3"]),
                abs(repeated["cumulative_dissipation_J_m3"]
                    - first["cumulative_dissipation_J_m3"])) / scale["energy_J_m3"]
            close(plateau["stress_change_scaled"], stress_change,
                  f"{name} variation de contrainte au palier", rel=1e-9, abs_tol=1e-18)
            close(plateau["state_change_scaled"], state_change,
                  f"{name} variation d'état au palier", rel=1e-9, abs_tol=1e-18)
            close(plateau["energy_change_scaled"], energy_change,
                  f"{name} variation d'énergie au palier", rel=1e-9, abs_tol=1e-18)
            close(plateau["dissipation_increment_J_m3"],
                  repeated["dissipation_increment_J_m3"],
                  f"{name} dissipation au palier", abs_tol=1e-9)
            close(plateau["dissipation_increment_J_m3"],
                  thresholds["plateau_dissipation_J_m3"],
                  f"{name} dissipation nulle au palier", abs_tol=1e-12)
            claim(plateau["regime"] == repeated["regime"] == "elastic",
                  f"{name} : pas répété élastique")
            close(plateau["tangent_Pa"], repeated["consistent_tangent_Pa"],
                  f"{name} tangente au palier", abs_tol=1e-6)
            close(plateau["expected_tangent_Pa"], young,
                  f"{name} tangente attendue au palier", abs_tol=1e-6)
            tangent_error = abs(repeated["consistent_tangent_Pa"] - young) / scale["tangent_Pa"]
            close(plateau["tangent_error_scaled"], tangent_error,
                  f"{name} erreur de tangente au palier", rel=1e-9, abs_tol=1e-18)
            for field, threshold_key in (
                    ("stress_change_scaled", "plateau_stress_change_scaled"),
                    ("state_change_scaled", "plateau_state_change_scaled"),
                    ("energy_change_scaled", "plateau_energy_change_scaled"),
                    ("tangent_error_scaled", "tangent_error_scaled")):
                claim(plateau[field] <= thresholds[threshold_key],
                      f"{name} : contrôle de palier {field} sous seuil")
        else:
            claim("plateau_check" not in case, f"{name} : pas de contrôle de palier inattendu")

        if name == "subdivision_branches":
            claim("subdivision_invariance" in case, "subdivision : invariance présente")
            inv = case["subdivision_invariance"]
            required = {"source_case", "source_vertex_steps", "vertex_steps",
                        "stress_gap_scaled", "tangent_gap_scaled",
                        "state_gap_scaled", "energy_gap_scaled"}
            claim(isinstance(inv, dict) and required <= set(inv),
                  "subdivision : contrôle d'invariance complet")
            claim(case.get("subdivision_of") == inv["source_case"] == "cycle_sept_pas",
                  "subdivision : cas source cycle à sept pas")
            claim(case.get("vertex_steps") == inv["vertex_steps"]
                  == [1, 3, 5, 7, 9, 11, 13],
                  "subdivision : sommets attendus dans le cas subdivisé")
            claim(case.get("source_vertex_steps") == inv["source_vertex_steps"]
                  == [1, 2, 3, 4, 5, 6, 7],
                  "subdivision : sommets attendus dans le cycle source")
            source = by_name["cycle_sept_pas"]
            scales_source = source["scales"]
            stress_gap = tangent_gap = state_gap = energy_gap = 0.0
            for vertex_step, source_step in zip(inv["vertex_steps"],
                                                inv["source_vertex_steps"]):
                left = steps[vertex_step - 1]["engine"]
                right = source["steps"][source_step - 1]["engine"]
                stress_gap = max(
                    stress_gap,
                    abs(left["stress_Pa"] - right["stress_Pa"]) / scales_source["stress_Pa"],
                    abs(left["current_yield_Pa"] - right["current_yield_Pa"]) / scales_source["stress_Pa"])
                tangent_gap = max(
                    tangent_gap,
                    abs(left["consistent_tangent_Pa"] - right["consistent_tangent_Pa"])
                    / scales_source["tangent_Pa"])
                state_gap = max(
                    state_gap,
                    abs(left["plastic_strain"] - right["plastic_strain"]) / scales_source["strain"],
                    abs(left["accumulated_plastic_strain"]
                        - right["accumulated_plastic_strain"]) / scales_source["strain"])
                energy_gap = max(
                    energy_gap,
                    abs(left["stored_energy_J_m3"] - right["stored_energy_J_m3"])
                    / scales_source["energy_J_m3"],
                    abs(left["cumulative_dissipation_J_m3"]
                        - right["cumulative_dissipation_J_m3"]) / scales_source["energy_J_m3"],
                    abs(left["cumulative_work_J_m3"]
                        - right["cumulative_work_J_m3"]) / scales_source["energy_J_m3"])
            for field, value in (("stress_gap_scaled", stress_gap),
                                 ("tangent_gap_scaled", tangent_gap),
                                 ("state_gap_scaled", state_gap),
                                 ("energy_gap_scaled", energy_gap)):
                close(inv[field], value, "subdivision " + field,
                      rel=1e-9, abs_tol=1e-18)
                claim(inv[field] <= thresholds["subdivision_" + field],
                      f"subdivision : écart {field} sous son seuil")
        else:
            claim("subdivision_invariance" not in case and "subdivision_of" not in case,
                  f"{name} : pas de contrôle de subdivision inattendu")

    summaries = raw["case_summary"]
    claim(isinstance(summaries, list) and len(summaries) == len(cases),
          "résumé par cas : un élément par cas")
    summary_keys = {"name", "description", "step_count", "material", "strains",
                    "elastic_steps", "plastic_steps", "final_stress_Pa",
                    "final_accumulated_plastic_strain", "final_stored_energy_J_m3",
                    "final_cumulative_dissipation_J_m3", "final_cumulative_work_J_m3",
                    "max_stress_error_scaled", "max_tangent_error_scaled",
                    "max_stored_energy_error_scaled",
                    "max_cumulative_dissipation_error_scaled",
                    "max_work_incremental_error_scaled", "max_work_cumulative_error_scaled"}
    for item, case in zip(summaries, cases):
        name = case["name"]
        claim(isinstance(item, dict) and summary_keys <= set(item),
              f"résumé {name} : champs complets")
        claim(item["name"] == name and item["description"] == case["description"]
              and item["material"] == case["material"] and item["strains"] == case["strains"],
              f"résumé {name} : identité du cas")
        elastic = sum(1 for step in case["steps"] if step["engine"]["regime"] == "elastic")
        plastic_steps = sum(1 for step in case["steps"] if step["engine"]["regime"] == "plastic")
        claim(item["step_count"] == len(case["steps"]) == elastic + plastic_steps
              and item["elastic_steps"] == elastic and item["plastic_steps"] == plastic_steps,
              f"résumé {name} : comptage des pas")
        final = case["steps"][-1]["engine"]
        for field, source_field in (
                ("final_stress_Pa", "stress_Pa"),
                ("final_accumulated_plastic_strain", "accumulated_plastic_strain"),
                ("final_stored_energy_J_m3", "stored_energy_J_m3"),
                ("final_cumulative_dissipation_J_m3", "cumulative_dissipation_J_m3"),
                ("final_cumulative_work_J_m3", "cumulative_work_J_m3")):
            close(item[field], final[source_field], f"résumé {name} {field}",
                  abs_tol=1e-6)
        for field, metric in (
                ("max_stress_error_scaled", "stress_error_scaled"),
                ("max_tangent_error_scaled", "tangent_error_scaled"),
                ("max_stored_energy_error_scaled", "stored_energy_error_scaled"),
                ("max_cumulative_dissipation_error_scaled",
                 "cumulative_dissipation_error_scaled"),
                ("max_work_incremental_error_scaled", "work_incremental_error_scaled"),
                ("max_work_cumulative_error_scaled", "work_cumulative_error_scaled")):
            close(item[field], case["metrics"][metric], f"résumé {name} {field}",
                  rel=1e-9, abs_tol=1e-18)

    summary = raw["summary"]
    claim(isinstance(summary, dict), "résumé global présent")
    claim(summary.get("case_count") == len(cases) == 8,
          "résumé global : huit cas")
    total_steps = sum(len(case["steps"]) for case in cases)
    claim(summary.get("step_count") == total_steps == 40,
          "résumé global : quarante pas")
    claim(summary.get("regime_mismatch_count") == all_regimes == 0
          and all_regimes <= thresholds["regime_mismatch_count_max"],
          "résumé global : aucun désaccord de régime")
    summary_metric_map = {
        "max_accumulated_plastic_strain_error_scaled": "accumulated_plastic_strain_error_scaled",
        "max_cumulative_dissipation_error_scaled": "cumulative_dissipation_error_scaled",
        "max_dissipation_increment_error_scaled": "dissipation_increment_error_scaled",
        "max_plastic_strain_error_scaled": "plastic_strain_error_scaled",
        "max_stored_energy_error_scaled": "stored_energy_error_scaled",
        "max_strain_increment_error_scaled": "strain_increment_error_scaled",
        "max_strain_target_error_scaled": "strain_target_error_scaled",
        "max_stress_error_scaled": "stress_error_scaled",
        "max_tangent_error_scaled": "tangent_error_scaled",
        "max_work_cumulative_error_scaled": "work_cumulative_error_scaled",
        "max_work_incremental_error_scaled": "work_incremental_error_scaled",
    }
    for field, metric in summary_metric_map.items():
        claim(field in summary, f"résumé global : champ {field}")
        close(summary[field], all_max[metric], f"résumé global {field}",
              rel=1e-9, abs_tol=1e-18)
        claim(summary[field] <= thresholds[metric],
              f"résumé global : {field} sous son seuil")
    current_yield_max = max(
        step["errors_scaled"]["current_yield_error_scaled"]
        for case in cases for step in case["steps"])
    close(summary["max_current_yield_error_scaled"], current_yield_max,
          "résumé global max_current_yield_error_scaled", rel=1e-9, abs_tol=1e-18)
    claim(summary["max_current_yield_error_scaled"] <= thresholds["current_yield_error_scaled"],
          "résumé global : erreur de limite courante sous seuil")
    subdiv = by_name["subdivision_branches"]["subdivision_invariance"]
    for field, source_field in (
            ("max_subdivision_stress_gap_scaled", "stress_gap_scaled"),
            ("max_subdivision_tangent_gap_scaled", "tangent_gap_scaled"),
            ("max_subdivision_state_gap_scaled", "state_gap_scaled"),
            ("max_subdivision_energy_gap_scaled", "energy_gap_scaled")):
        close(summary[field], subdiv[source_field], f"résumé global {field}",
              rel=1e-9, abs_tol=1e-18)
        claim(summary[field] <= thresholds["subdivision_" + source_field],
              f"résumé global : {field} sous son seuil")
    seven = summary["seven_step_final"]
    claim(isinstance(seven, dict) and isinstance(seven.get("engine"), dict)
          and isinstance(seven.get("reference"), dict)
          and set(seven["engine"]) == set(seven["reference"])
          == {"stress_Pa", "accumulated_plastic_strain", "stored_energy_J_m3",
              "cumulative_dissipation_J_m3", "cumulative_work_J_m3"},
          "résumé global : fin du cycle à sept pas")
    cycle_final = by_name["cycle_sept_pas"]["steps"][-1]
    for side in ("engine", "reference"):
        for field in seven[side]:
            close(seven[side][field], cycle_final[side][field],
                  f"résumé global sept pas {side} {field}", abs_tol=1e-6)

    hc = raw["hardening_comparison"]
    claim(isinstance(hc, dict)
          and {"path", "with_hardening", "without_hardening",
               "differences_with_minus_without"} <= set(hc),
          "comparaison d'écrouissage complète")
    claim(isinstance(hc["path"], list) and len(hc["path"]) == 4
          and all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
                  for a, b in zip(hc["path"], [0.002, 0.0, -0.002, 0.0])),
          "comparaison d'écrouissage : même trajet d'inversion")
    record_keys = {"case", "final_accumulated_plastic_strain",
                   "final_cumulative_dissipation_J_m3", "final_cumulative_work_J_m3",
                   "final_stored_energy_J_m3", "final_stress_Pa",
                   "max_abs_stress_Pa", "max_accumulated_plastic_strain",
                   "plastic_tangents_Pa"}

    def record(case):
        final = case["steps"][-1]["engine"]
        tangents = sorted({step["engine"]["consistent_tangent_Pa"]
                           for step in case["steps"]
                           if step["engine"]["regime"] == "plastic"})
        return {
            "case": case["name"],
            "final_accumulated_plastic_strain": final["accumulated_plastic_strain"],
            "final_cumulative_dissipation_J_m3": final["cumulative_dissipation_J_m3"],
            "final_cumulative_work_J_m3": final["cumulative_work_J_m3"],
            "final_stored_energy_J_m3": final["stored_energy_J_m3"],
            "final_stress_Pa": final["stress_Pa"],
            "max_abs_stress_Pa": max(abs(step["engine"]["stress_Pa"])
                                     for step in case["steps"]),
            "max_accumulated_plastic_strain": max(
                step["engine"]["accumulated_plastic_strain"] for step in case["steps"]),
            "plastic_tangents_Pa": tangents,
        }

    expected_records = {
        "without_hardening": record(by_name["inversion_ecrouissage_nul"]),
        "with_hardening": record(by_name["inversion_ecrouissage_positif"]),
    }
    for side, expected in expected_records.items():
        got = hc[side]
        claim(isinstance(got, dict) and record_keys <= set(got),
              f"comparaison d'écrouissage {side} : champs complets")
        claim(got["case"] == expected["case"],
              f"comparaison d'écrouissage {side} : cas attendu")
        for field in record_keys - {"case", "plastic_tangents_Pa"}:
            close(got[field], expected[field], f"comparaison {side} {field}",
                  abs_tol=1e-6)
        claim(isinstance(got["plastic_tangents_Pa"], list)
              and len(got["plastic_tangents_Pa"]) == len(expected["plastic_tangents_Pa"]),
              f"comparaison {side} : tangentes plastiques")
        for a, b in zip(got["plastic_tangents_Pa"], expected["plastic_tangents_Pa"]):
            close(a, b, f"comparaison {side} tangente plastique", abs_tol=1e-6)
    differences = hc["differences_with_minus_without"]
    diff_keys = {"final_stress_Pa", "max_abs_stress_Pa",
                 "final_accumulated_plastic_strain", "final_stored_energy_J_m3",
                 "final_cumulative_dissipation_J_m3", "final_cumulative_work_J_m3"}
    claim(isinstance(differences, dict) and diff_keys <= set(differences),
          "comparaison d'écrouissage : différences complètes")
    for field in diff_keys:
        close(differences[field],
              hc["with_hardening"][field] - hc["without_hardening"][field],
              f"comparaison différence {field}", abs_tol=1e-6)

    prov = raw["provenance"]
    claim(isinstance(prov, dict), "provenance plastique présente")
    for field in ("binary", "binary_sha256", "blood_version", "commands",
                  "point_sources", "point_sources_sha256", "python_version"):
        claim(field in prov, f"provenance plastique : champ {field}")
    claim(prov["binary"] == "plastic/build/plastic",
          "provenance plastique : binaire plastic attendu")
    for field in ("binary_sha256", "point_sources_sha256"):
        claim(isinstance(prov[field], str)
              and re.fullmatch(r"[0-9a-f]{64}", prov[field]) is not None,
              f"provenance plastique : empreinte {field} SHA-256")
    claim(prov["commands"] == PLASTIC_COMMANDS,
          "provenance plastique : commandes de reproduction attendues")
    expected_sources = {
        "plastic/src/chain_main.blood",
        "plastic/workspace.blood", "plastic/src/constitutive.blood",
        "plastic/src/input.blood", "plastic/src/main.blood",
        "plastic/src/package.blood",
    }
    claim(isinstance(prov["point_sources"], list)
          and len(prov["point_sources"]) == len(expected_sources)
          and set(prov["point_sources"]) == expected_sources,
          "provenance plastique : sources du point listées")
    claim(isinstance(prov["blood_version"], str) and prov["blood_version"]
          and isinstance(prov["python_version"], str) and prov["python_version"],
          "provenance plastique : versions renseignées")

    cycle_steps = cases[0]["steps"]
    cycle_rows = []
    for i in range(len(cycle_steps)):
        p = f"cases/0/steps/{i}/"
        cycle_rows.append([
            d.n(key, p + "step", "int"),
            d.n(key, p + "engine/strain_target", "g"),
            d.n(key, p + "engine/stress_Pa", "g", "mega"),
            d.n(key, p + "engine/plastic_strain", "g"),
            d.n(key, p + "engine/accumulated_plastic_strain", "g"),
            d.n(key, p + "engine/consistent_tangent_Pa", "f2", "giga"),
            d.s(key, p + "engine/regime"),
            d.n(key, p + "engine/stored_energy_J_m3", "f3", "mega"),
            d.n(key, p + "engine/cumulative_dissipation_J_m3", "f3", "mega"),
            d.n(key, p + "engine/cumulative_work_J_m3", "f3", "mega"),
        ])
    work_rows = []
    for step_number in (2, 4):
        idx = step_number - 1
        count = len(d.get(key, f"cases/1/steps/{idx}/reference/work_segments"))
        for j in range(count):
            p = f"cases/1/steps/{idx}/reference/work_segments/{j}/"
            work_rows.append([
                d.n(key, f"cases/1/steps/{idx}/step", "int"),
                d.s(key, p + "regime"),
                f'{d.n(key, p + "strain_start", "g")} → {d.n(key, p + "strain_end", "g")}',
                f'{d.n(key, p + "stress_start_Pa", "f1", "mega")} → '
                f'{d.n(key, p + "stress_end_Pa", "f1", "mega")}',
                d.n(key, p + "work_J_m3", "f3", "mega"),
            ])
        work_rows.append([
            d.n(key, f"cases/1/steps/{idx}/step", "int"),
            "total",
            "–", "–",
            d.n(key, f"cases/1/steps/{idx}/reference/work_increment_J_m3", "f3", "mega"),
        ])
    case_rows = []
    for i, name in enumerate(PLASTIC_CASE_NAMES):
        p = f"cases/{i}/"
        case_rows.append([
            f"<code>{esc(name)}</code>",
            d.n(key, p + "material/young_Pa", "g", "giga"),
            d.n(key, p + "material/initial_yield_Pa", "g", "mega"),
            d.n(key, p + "material/hardening_Pa", "g", "giga"),
            d.n(key, f"case_summary/{i}/step_count", "int"),
            d.n(key, f"case_summary/{i}/elastic_steps", "int") + " / "
            + d.n(key, f"case_summary/{i}/plastic_steps", "int"),
            d.n(key, f"case_summary/{i}/final_accumulated_plastic_strain", "f5"),
            d.n(key, f"case_summary/{i}/final_stress_Pa", "f1", "mega"),
        ])
    plateau_rows = []
    for i, name in enumerate(PLASTIC_CASE_NAMES):
        if name not in PLASTIC_PLATEAUS:
            continue
        p = f"cases/{i}/plateau_check/"
        plateau_rows.append([
            f"<code>{esc(name)}</code>",
            d.n(key, p + "first_step", "int") + " → " + d.n(key, p + "repeated_step", "int"),
            d.s(key, p + "regime"),
            d.n(key, p + "dissipation_increment_J_m3", "f0"),
            d.n(key, p + "tangent_Pa", "f2", "giga"),
            d.n(key, p + "expected_tangent_Pa", "f2", "giga"),
            f'{d.n(key, p + "stress_change_scaled", "s1")} / '
            f'{d.n(key, p + "state_change_scaled", "s1")} / '
            f'{d.n(key, p + "energy_change_scaled", "s1")}',
        ])
    hardening_rows = []
    for label, case_index, side in (
            ("sans écrouissage", 6, "without_hardening"),
            ("écrouissage positif", 5, "with_hardening")):
        p = f"hardening_comparison/{side}/"
        hardening_rows.append([
            label,
            d.n(key, f"cases/{case_index}/material/hardening_Pa", "g", "giga"),
            d.n(key, p + "max_abs_stress_Pa", "f3", "mega"),
            d.n(key, p + "final_accumulated_plastic_strain", "f6"),
            d.n(key, p + "final_stored_energy_J_m3", "f3", "mega"),
            d.n(key, p + "final_cumulative_dissipation_J_m3", "f3", "mega"),
            d.n(key, p + "final_cumulative_work_J_m3", "f3", "mega"),
            d.n(key, p + "plastic_tangents_Pa/0", "f2", "giga"),
            d.n(key, p + "final_stress_Pa", "f2", "mega"),
        ])
    diff = "hardening_comparison/differences_with_minus_without/"
    hardening_rows.append([
        "écart (positif − nul)", "–",
        d.n(key, diff + "max_abs_stress_Pa", "f3", "mega"),
        d.n(key, diff + "final_accumulated_plastic_strain", "f6"),
        d.n(key, diff + "final_stored_energy_J_m3", "f3", "mega"),
        d.n(key, diff + "final_cumulative_dissipation_J_m3", "f3", "mega"),
        d.n(key, diff + "final_cumulative_work_J_m3", "f3", "mega"),
        "–",
        d.n(key, diff + "final_stress_Pa", "f2", "mega"),
    ])
    error_rows = []
    for label, field, threshold_key, kind in (
            ("contrainte σ", "max_stress_error_scaled", "stress_error_scaled", "s2"),
            ("limite courante σ_y", "max_current_yield_error_scaled",
             "current_yield_error_scaled", "s2"),
            ("tangente cohérente", "max_tangent_error_scaled", "tangent_error_scaled", "s2"),
            ("déformation plastique p", "max_plastic_strain_error_scaled",
             "plastic_strain_error_scaled", "s2"),
            ("déformation plastique cumulée α",
             "max_accumulated_plastic_strain_error_scaled",
             "accumulated_plastic_strain_error_scaled", "s2"),
            ("déformation cible", "max_strain_target_error_scaled",
             "strain_target_error_scaled", "s2"),
            ("incrément de déformation", "max_strain_increment_error_scaled",
             "strain_increment_error_scaled", "s2"),
            ("dissipation incrémentale", "max_dissipation_increment_error_scaled",
             "dissipation_increment_error_scaled", "s2"),
            ("dissipation cumulée", "max_cumulative_dissipation_error_scaled",
             "cumulative_dissipation_error_scaled", "s2"),
            ("énergie stockée", "max_stored_energy_error_scaled",
             "stored_energy_error_scaled", "s2"),
            ("travail incrémental", "max_work_incremental_error_scaled",
             "work_incremental_error_scaled", "s2"),
            ("travail cumulé", "max_work_cumulative_error_scaled",
             "work_cumulative_error_scaled", "s2"),
            ("désaccords de régime", "regime_mismatch_count",
             "regime_mismatch_count_max", "int"),
            ("subdivision : contrainte", "max_subdivision_stress_gap_scaled",
             "subdivision_stress_gap_scaled", "s2"),
            ("subdivision : tangente", "max_subdivision_tangent_gap_scaled",
             "subdivision_tangent_gap_scaled", "s2"),
            ("subdivision : état", "max_subdivision_state_gap_scaled",
             "subdivision_state_gap_scaled", "s2"),
            ("subdivision : énergie", "max_subdivision_energy_gap_scaled",
             "subdivision_energy_gap_scaled", "s2")):
        error_rows.append([
            label,
            d.n(key, "summary/" + field, kind),
            d.n(key, "thresholds/" + threshold_key, kind),
        ])
    path = "[" + ", ".join(d.n(key, f"hardening_comparison/path/{i}", "g")
                           for i in range(4)) + "]"
    chart = plastic_chart("fig-plastique", cycle_steps)
    return f"""
<section id="plastique"><h2>Point matériel plastique uniaxial piloté par Python</h2>
<p>Le point matériel uniaxial à petites déformations et écrouissage isotrope linéaire est
calculé par le binaire Blood <code>plastic</code>. Le client Python
<code>catory.PlasticMaterial.history(strains)</code> écrit le modèle texte et lit les
enregistrements du moteur ; les références sont des formules fermées indépendantes en
arithmétique rationnelle exacte. Cette étude isole la loi de comportement.
La barre élastoplastique 1D de Catory utilise cette loi dans un calcul d’équilibre global
distinct, décrit dans <code>plastic/CHAIN.md</code>. Pour un module d'Young <em>E</em> strictement positif, une limite initiale
<em>Y</em> strictement positive, un écrouissage <em>H</em> positif ou nul et une déformation
totale imposée <em>ε</em> :</p>
<div class="eq">σ_tr = E (ε − p⁰) &nbsp;·&nbsp; σ_y = Y + H α⁰ &nbsp;·&nbsp;
si |σ_tr| ≤ σ_y : élastique, p = p⁰, α = α⁰, σ = σ_tr, tangente = E</div>
<div class="eq">sinon, s = signe(σ_tr), dγ = (|σ_tr| − σ_y)/(E + H) &nbsp;·&nbsp;
p = p⁰ + s dγ, α = α⁰ + dγ, σ = s (Y + H α), tangente = E H/(E + H) (0 si H = 0)</div>
<div class="eq">énergie stockée = σ²/(2 E) + H α²/2 &nbsp;·&nbsp; dissipation cumulée = Y α
&nbsp;·&nbsp; travail cumulé = énergie stockée + dissipation cumulée</div>
<p>L'étude enregistrée contient {d.n(key, "summary/case_count")} cas et
{d.n(key, "summary/step_count")} pas. Le cycle à sept pas, tracé ci-dessous avec des repères
numérotés et des flèches dans l'ordre, part de la déformation nulle, atteint le seuil en
traction, passe en plasticité, recharge en compression puis revient à déformation nulle.</p>
{chart}
{table("Cycle à sept pas : déformation, contrainte, état plastique, tangente et énergies",
       ["pas", "ε (m/m)", "σ (MPa)", "p (m/m)", "α (m/m)", "tangente (GPa)",
        "régime", "stockée (MJ/m³)", "dissipation (MJ/m³)", "travail (MJ/m³)"],
       cycle_rows, d.ref(key))}
<p>Au retour final à déformation nulle, la contrainte s'annule, la déformation plastique
cumulée vaut {d.n(key, "summary/seven_step_final/engine/accumulated_plastic_strain", "g")},
l'énergie stockée {d.n(key, "summary/seven_step_final/engine/stored_energy_J_m3", "f2", "mega")}&nbsp;MJ/m³,
la dissipation {d.n(key, "summary/seven_step_final/engine/cumulative_dissipation_J_m3", "f2", "mega")}&nbsp;MJ/m³
et le travail cumulé {d.n(key, "summary/seven_step_final/engine/cumulative_work_J_m3", "f2", "mega")}&nbsp;MJ/m³,
somme exacte des deux précédents. La tangente vaut <em>E</em> sur les pas élastiques et
<em>E H</em>/(<em>E</em> + <em>H</em>) sur les pas plastiques ; elle est nulle lorsque
<em>H</em> est nul.</p>
<h3>Travail découpé aux seuils exacts</h3>
<p>Quand une branche franchit un seuil de plasticité, la contrainte n'est pas affine entre
ses extrémités : le travail de référence est intégré séparément sur chaque segment élastique
ou plastique, aux seuils exacts. Le trajet grossier qui saute les seuils donne ainsi, pour
ses deux branches concernées :</p>
{table("Trajet grossier : segments de travail aux seuils exacts",
       ["pas", "segment", "déformation ε", "contrainte σ (MPa)", "travail (MJ/m³)"],
       work_rows, d.ref(key))}
<p>La somme des segments égale le travail incrémental de chaque pas ; la règle du trapèze
appliquée directement entre les deux extrémités d'une branche qui saute un seuil serait
fausse. Les identités rationnelles exactes du travail sont vérifiées sur les
{d.n(key, "summary/step_count")} pas.</p>
<h3>Huit cas, paliers et invariance de subdivision</h3>
{table("Cas étudiés : matériau, nombre de pas et valeurs finales",
       ["cas", "E (GPa)", "Y (MPa)", "H (GPa)", "pas", "élastiques / plastiques",
        "α final", "σ final (MPa)"], case_rows, d.ref(key))}
<p>Les paliers répétés au voisinage de la surface de charge restent élastiques, sans
dissipation ni variation d'état, d'énergie ou de contrainte. Le palier parfait à écrouissage
nul garde une contrainte plastique constante
{d.n(key, "cases/4/steps/1/engine/stress_Pa", "f1", "mega")}&nbsp;MPa, une tangente plastique
nulle et une énergie stockée constante
{d.n(key, "cases/4/steps/1/engine/stored_energy_J_m3", "f3", "mega")}&nbsp;MJ/m³.</p>
{table("Paliers répétés : dissipation, tangente et variations normalisées",
       ["cas", "premier → répété", "régime", "dissipation incrémentale (J/m³)",
        "tangente (GPa)", "tangente attendue (GPa)", "contrainte / état / énergie"],
       plateau_rows, d.ref(key))}
<p>La subdivision de chaque branche du cycle en deux sous-pas retrouve les sept sommets
d'origine avec des écarts normalisés maximaux de
{d.n(key, "summary/max_subdivision_stress_gap_scaled", "s2")} en contrainte,
{d.n(key, "summary/max_subdivision_tangent_gap_scaled", "s2")} en tangente,
{d.n(key, "summary/max_subdivision_state_gap_scaled", "s2")} en état et
{d.n(key, "summary/max_subdivision_energy_gap_scaled", "s2")} en énergie.</p>
<h3>Écrouissage nul et écrouissage positif</h3>
<p>Sur le même trajet d'inversion <code>{path}</code>, l'écrouissage positif augmente la
contrainte maximale en valeur absolue de
{d.n(key, "hardening_comparison/differences_with_minus_without/max_abs_stress_Pa", "f2", "mega")}&nbsp;MPa
et l'énergie stockée finale de
{d.n(key, "hardening_comparison/differences_with_minus_without/final_stored_energy_J_m3", "f2", "mega")}&nbsp;MJ/m³.
Les écarts signés (avec écrouissage moins sans écrouissage) valent pour la déformation plastique cumulée finale
{d.n(key, "hardening_comparison/differences_with_minus_without/final_accumulated_plastic_strain", "g")},
pour la dissipation finale
{d.n(key, "hardening_comparison/differences_with_minus_without/final_cumulative_dissipation_J_m3", "f2", "mega")}&nbsp;MJ/m³
et pour le travail final
{d.n(key, "hardening_comparison/differences_with_minus_without/final_cumulative_work_J_m3", "f2", "mega")}&nbsp;MJ/m³.
La contrainte finale à déformation nulle reste différente de zéro avec écrouissage.</p>
{table("Inversion comparée : écrouissage nul ou positif",
       ["cas", "H (GPa)", "|σ| max (MPa)", "α final", "stockée finale (MJ/m³)",
        "dissipation finale (MJ/m³)", "travail final (MJ/m³)",
        "tangente plastique (GPa)", "σ final (MPa)"],
       hardening_rows, d.ref(key))}
<h3>Écarts normalisés et seuils</h3>
<p>Pour chaque grandeur <em>X</em> (contrainte, limite courante, tangente, déformations,
dissipations, énergie stockée, travaux), l'écart normalisé est
<em>e<sub>X</sub> = |X<sub>moteur</sub> − X<sub>référence</sub>| / s<sub>X</sub></em>.
Les échelles <em>s<sub>σ</sub></em>, <em>s<sub>ε</sub></em>, <em>s<sub>t</sub></em> et
<em>s<sub>E</sub></em> sont les maxima des valeurs absolues de référence du cas pour la
contrainte (contrainte, limite courante et <em>Y</em>), la déformation (cible, plastique et
cumulée), la tangente (modules <em>E</em>, <em>H</em> et <code>1 Pa</code>) et l'énergie
(stockée, dissipation cumulée, travaux cumulé et incrémental), avec un plancher de
<code>1e-12</code> pour la déformation et l'énergie. Le travail incrémental moteur est déduit de la variation d'énergie stockée et de
la dissipation incrémentale ; le travail cumulé moteur vaut énergie stockée plus dissipation
cumulée. Chaque écart doit rester sous le seuil normalisé
{d.n(key, "thresholds/stress_error_scaled", "s1")}, avec zéro désaccord de régime.
Les paliers et la subdivision sont contrôlés par les mêmes seuils propres.</p>
{table("Écarts normalisés maximaux et seuils sur les huit cas et quarante pas",
       ["grandeur", "écart normalisé maximal", "seuil"], error_rows, d.ref(key))}
<p><strong>Limites.</strong> Point matériel seul, uniaxial, petites déformations, écrouissage
isotrope linéaire uniquement, déformations totales imposées sans contrôle en contrainte.
Aucun état triaxial, contrainte ou déformation plane, écrouissage cinématique,
adoucissement, viscosité, endommagement, dilatation thermique ni couplage éléments finis.
Cette série ne mesure pas le solveur EF plastique global de la barre. Les paliers contrôlent le
comportement d'arrondi du binaire aux valeurs indiquées, sans généralisation à d'autres
échelles. Aucun calcul Cast3M, aucune machine virtuelle et aucun lancement différé n'ont été
utilisés pour cette étude.</p>
<p>Le rapport détaillé, les limites et les contrôles négatifs figurent dans
<code>plastic/validation/README.md</code>, <code>plastic/README.md</code> et
<code>python/README.md</code> ; le scénario correspondant est
<code>python/examples/plastic_cycle.py</code>, décrit dans <code>python/SCENARIOS.md</code>.
Blood : {d.s(key, "provenance/blood_version")} ; Python :
{d.s(key, "provenance/python_version")}. Les empreintes des sources et du binaire sont dans
la section des constructions. Reproduction depuis la racine du dépôt :</p>
<pre>make -C plastic plastic
python3 -I plastic/validation/measure.py --json plastic/validation/results.json
python3 -m unittest discover -s plastic/validation -v
PYTHONPATH=python python3 python/examples/plastic_cycle.py cycle.vtu</pre>
</section>"""


CUBE_LIMITS = {
    "free_residual": 1e-8, "declared_residual": 1e-8, "displacement_max": 1e-6,
    "stress_exact": 1e-5, "stress_recomputed": 1e-7, "reaction_exact": 1e-5,
    "reaction_recomputed": 1e-7, "force_balance": 1e-7, "moment_balance": 1e-7,
    "volume": 1e-10, "load": 1e-10,
}


def scale(d):
    stages = d.get("s3d", "stages")
    before = d.get("s3dh", "stages")
    last = len(stages) - 1
    claim([x["cells_per_side"] for x in stages] == [8, 16, 24, 32, 48, 69]
          == [x["cells_per_side"] for x in before], "les deux campagnes 3D couvrent les six maillages")
    rows = []
    series = {}
    for i, stage in enumerate(stages):
        p = f"stages/{i}/"
        outputs = {run["output_sha256"] for run in stage["runs"] + before[i]["runs"]}
        claim(len(outputs) == 1 and stage["model_sha256"] == before[i]["model_sha256"],
              "modèles et sorties identiques entre les deux campagnes et entre les tâches")
        figures = stage["figures"]
        for key, limit in CUBE_LIMITS.items():
            claim(0 <= figures[key] <= limit, f"seuil du contrôle 3D {key} au niveau {i}")
        residual = figures["free_residual"]
        claim(abs(figures["declared_residual"] - residual) <= 0.01 * residual + 1e-12,
              "le résidu annoncé concorde avec le résidu recalculé du cube")
        for j, run in enumerate(stage["runs"]):
            r = p + f"runs/{j}/"
            rows.append([d.n("s3d", p + "figures/free_dofs"), d.n("s3d", r + "threads_requested"),
                         d.n("s3d", r + "tasks_used"), d.n("s3d", r + "solve_s", "f2"),
                         d.n("s3d", r + "wall_s", "f2"), d.n("s3d", r + "cpu_s", "f1"),
                         d.n("s3d", r + "peak_rss_MiB", "f0"), d.n("s3d", r + "load_1min_before", "f1"),
                         d.n("s3d", p + "verify/wall_s", "f1") if j == 0 else "–"])
            series.setdefault(run["threads_requested"], []).append((figures["free_dofs"], run))
    top = stages[last]
    run = top["runs"][0]
    claim(sorted(series) == [1, 8], "les demandes 3D sont une et huit tâches")
    claim(top["figures"]["free_dofs"] > 1_000_000, "plus d'un million de DDL libres en 3D")
    claim(run["solve_s"] > run["assembly_s"] + run["parse_s"] + run["supports_s"], "la résolution domine")
    p = f"stages/{last}/"

    def plot(ident, title, description, ylabel, key):
        asked = sorted(series, reverse=True)
        names = {8: "huit tâches demandées", 1: "une tâche demandée"}
        return loglog(ident, title, description, "DDL libres", ylabel,
                      [(names[n], [(x, run[key]) for x, run in series[n]]) for n in asked],
                      [[f"réel {run['tasks_used']}" for _, run in series[n]] for n in asked])

    fig_time = plot("fig-3dt", "Cube 3D : temps total selon la taille, tâches demandées et réelles",
                    "Le temps croît plus vite que la taille. Chaque point porte son nombre de tâches réelles.",
                    "temps total (s)", "wall_s")
    fig_mem = plot("fig-3dm", "Cube 3D : pic de mémoire résidente du solveur (un essai par point)",
                   "La mémoire croît avec la taille et dépend peu du nombre de tâches.",
                   "pic RSS (Mio)", "peak_rss_MiB")
    phases = [("lecture", "parse_s"), ("assemblage", "assembly_s"), ("contrôle des appuis", "supports_s"),
              ("résolution", "solve_s")]
    fig_phase = bars("fig-3dp", f"Phases du plus grand cube, essai demandant {ASKED[run['threads_requested']]} tâches",
                     "La résolution domine largement.",
                     [(n, run[k]) for n, k in phases], "s")
    phase_table = table("Phases du plus grand cube, premier essai, tâches demandées "
                        f"{d.n('s3d', p + 'runs/0/threads_requested')} et réelles {d.n('s3d', p + 'runs/0/tasks_used')}", ["phase", "durée (s)"],
                        [[n, d.n("s3d", p + "runs/0/" + k, "f1")] for n, k in phases], d.ref("s3d"))
    campaigns = [[label, d.n(key, p + "runs/0/threads_requested"), d.n(key, p + "runs/0/tasks_used"),
                  d.n(key, p + "runs/0/solve_s", "f1"), d.n(key, p + "runs/0/total_s", "f0"),
                  d.n(key, p + "runs/0/load_1min_before", "f1")]
                 for label, key in (("historique", "s3dh"), ("vérificateur corrigé", "s3d"))]
    out = [f"""
<section id="grande-taille"><h2>Un million de DDL : coût et mémoire</h2>
<h3>3D, moteur intégré</h3>
<p>Cube en traction uniaxiale, trois plans de symétrie, six T4 par cellule, nœuds intérieurs
déplacés aléatoirement avec graine fixée. Le plus grand maillage compte
{d.n("s3d", p + "figures/elements")} éléments. Sur ce maillage, la résolution prend
{d.n("s3d", p + "runs/0/solve_s", "f1")}&nbsp;s et le solveur {d.n("s3d", p + "runs/0/total_s", "f0")}&nbsp;s
au total, avec {d.n("s3d", p + "runs/0/tasks_used")} tâches réelles. Mesure du {d.s("s3d", "date")},
moteur identique au commit public <code>{d.s("s3d", "source/engine_matches_commit")}</code>.
En dessous d'un seuil de taille, le solveur reste sur une tâche quelle que soit la demande.</p>""",
           fig_time, fig_mem,
           table("Échelle 3D, un essai par ligne",
                 ["DDL libres", "tâches demandées", "tâches réelles", "résolution (s)", "total (s)", "CPU (s)",
                  "pic RSS (Mio)", "charge avant", "contrôle (s)"], rows, d.ref("s3d")),
           f"""<p>Au plus grand maillage, le résidu libre recalculé vaut {d.n("s3d", p + "figures/free_residual", "s2")},
l'erreur nodale relative de déplacement, en norme euclidienne, {d.n("s3d", p + "figures/displacement_l2", "s2")}
et l'écart maximal de contrainte, von Mises inclus, {d.n("s3d", p + "figures/stress_exact", "s2")} en relatif.
<strong>Ces erreurs ne mesurent pas la discrétisation</strong> : le champ exact est linéaire, donc
représentable par les T4. Le cas teste l'assemblage, les appuis, les charges, la résolution, les
réactions et les contraintes à grande échelle. Un cube en traction est bien conditionné ; une pièce
élancée demandera bien plus d'itérations.</p>
<h3>Deux campagnes, mêmes sorties</h3>
<p>Une revue avait jugé le premier vérificateur trop permissif face à des sorties altérées. Le
vérificateur corrigé refuse les valeurs non finies et les lignes inattendues, et compare aussi la
contrainte de von Mises et le résidu annoncé. La campagne a été rejouée avec lui. Aux six tailles, les
modèles et les sorties sont identiques octet pour octet entre les deux campagnes, et entre les nombres
de tâches. Les temps diffèrent à travail identique : ils reflètent la charge de la machine et
<strong>ne montrent aucune accélération du solveur</strong>.</p>""",
           table("Plus grand cube : premier essai de chaque campagne",
                 ["campagne", "tâches demandées", "tâches réelles", "résolution (s)", "total (s)",
                  "charge avant"], campaigns, d.ref("s3dh") + d.ref("s3d")),
           fig_phase, phase_table]
    claim(top["runs"][0]["cpu_s"] > top["runs"][1]["cpu_s"], "le parallèle consomme plus de temps CPU")
    out.append(f"""<p>Les essais à une et à huit tâches ont subi des charges différentes : ils ne
constituent pas une étude d'accélération. Le temps CPU passe de {d.n("s3d", p + "runs/1/cpu_s", "f0")}
à {d.n("s3d", p + "runs/0/cpu_s", "f0")}&nbsp;s avec les tâches supplémentaires.</p>""")
    cfg = "levels/0/configurations/"
    claim(d.get("m2d", "levels/0/identical_output_across_threads_and_rounds"), "sorties 2D identiques")
    m2rows = []
    for key, label in (("1", "PCG"), ("8", "PCG"), ("witness", "témoin séquentiel antérieur")):
        c = cfg + key + "/median/"
        asked = "–" if key == "witness" else ASKED[int(key)]
        m2rows.append([label, asked, "–" if key == "witness" else d.n("m2d", c + "tasks"),
                       d.n("m2d", c + "wall_s", "f1"), d.n("m2d", c + "cpu_s", "f0"),
                       d.n("m2d", c + "peak_rss_MiB", "f0"), d.n("m2d", c + "load_1min", "f1")])
    out.append(f"""<h3>2D, avant la fusion des solveurs</h3>
<p>Flexion pure, {d.n("m2dv", "levels/1/elements")} triangles et {d.n("m2dv", "levels/1/free_dofs")} DDL
libres. Ces exécutions précèdent l'intégration du solveur direct et n'ont pas été refaites sur le
moteur fusionné.</p>""")
    out.append(table("Million en 2D, un essai par configuration",
                     ["configuration", "tâches demandées", "tâches réelles", "temps total (s)", "CPU (s)",
                      "médiane des pics RSS (Mio)", "charge"], m2rows, d.ref("m2d")))
    claim(d.get("m2dv", "passed"), "le contrôle indépendant 2D réussit")
    out.append(f"""<p>Le contrôle indépendant a été lancé avec huit tâches demandées ; son fichier n'enregistre
pas les tâches réelles. Il donne {d.n("m2dv", "levels/1/solver_iterations")} itérations,
un résidu relatif vrai de {d.n("m2dv", "levels/1/true_relative_residual", "s2")}, des erreurs L²
relatives de {d.n("m2dv", "levels/1/l2_u_relative", "s3")} en déplacement et
{d.n("m2dv", "levels/1/l2_stress_relative", "s3")} en contrainte. Contrairement au cube, ce cas mesure
une erreur de discrétisation.</p>
</section>""")
    return "".join(out)


def costs(d):
    rows = []
    for name, label in (("bar", "barre"), ("plane", "plane (T3)"), ("solid", "solid (T4)"),
                        ("thermal", "thermal (T4)")):
        p = f"cases/{name}/"
        claim(d.get("port", p + "status") == "verified", f"le cas {name} est vérifié")
        claim(d.get("port", p + "outputs_identical"), f"sorties identiques pour {name}")
        rows.append([label, d.n("port", p + "dofs"), d.n("port", p + "wall_s/median", "f2"),
                     d.n("port", p + "wall_s/min", "f2"), d.n("port", p + "wall_s/max", "f2"),
                     d.n("port", p + "rss_bytes/median", "f0", "mib")])
    bar_rows = []
    for i in range(len(d.get("bar", "cases"))):
        p = f"cases/{i}/"
        bound = d.get("bar", p + "rss_is_upper_bound_only")
        bar_rows.append([d.n("bar", p + "free_dofs"), d.n("bar", p + "wall_s/median", "f4"),
                         ("≤ " if bound else "") + d.n("bar", p + "rss_peak_bytes", "f1", "mib"),
                         d.n("bar", p + "max_u_error", "s2"), d.n("bar", p + "max_free_residual", "s2")])
    return f"""
<section id="couts"><h2>Barre, mécanique T3 et T4, thermique</h2>
<p>Le banc de portabilité construit les quatre programmes et vérifie chacun sur un cas à solution
linéaire. Ce sont des contrôles de bon fonctionnement : ni étude de convergence, ni comparaison de
programmes (tailles et physiques diffèrent). Le temps couvre tout le processus, texte de sortie
compris.</p>
{table("Banc intégré sur Linux, sans demande de tâches (défaut : une)",
       ["programme", "DDL", "médiane (s)", "min (s)", "max (s)", "médiane des pics RSS (Mio)"],
       rows, d.ref("port"))}
<p>Matériel : {d.s("port", "hardware/cpu")}. Compilateur : {d.s("port", "versions/blood")}. Charge sur
une minute avant le banc : {d.n("port", "load_average/before/0", "f1")}.</p>
<h3>Barre, mesures historiques du moteur séquentiel</h3>
<p>Antérieures au formatage parallèle des lignes de sortie. Les petites tailles sont au plancher
mémoire du lanceur : la valeur est un majorant.</p>
{table("Barre : temps et mémoire", ["DDL libres", "médiane (s)", "plus grand pic RSS (Mio)", "erreur u max", "résidu libre max"],
       bar_rows, d.ref("bar"))}
</section>
"""


def solvers(d):
    speed = []
    base = "levels/0/configurations/1/median/wall_s"
    configs = d.get("t256", "levels/0/configurations")
    claim(configs["4"]["median"]["wall_s"] > configs["1"]["median"]["wall_s"] > configs["8"]["median"]["wall_s"],
          "quatre tâches perdent et huit gagnent sur ce cas")
    claim(all(0 < configs[k]["median"]["cpu_s"] < math.inf for k in ("1", "8")),
          "les temps CPU médians sont positifs et finis")
    cpu_ratio = d.n("t256", "levels/0/configurations/8/median/cpu_s", "f2", "ratio",
                    "levels/0/configurations/1/median/cpu_s")
    one, four, eight = (configs[k]["wall_min_max_s"] for k in ("1", "4", "8"))
    claim(max(one[0], eight[0]) <= min(one[1], eight[1]) and max(one[1], eight[1]) < four[0],
          "seules les plages à une et huit tâches se chevauchent parmi ces trois configurations")
    plot = []
    def actual(source, base_path, config):
        """Tâches réelles : la valeur commune aux tours, ou la liste tour par tour."""
        seen = [sample["tasks"] for sample in config["samples"]]
        if len(set(seen)) == 1:
            return d.n(source, base_path + "samples/0/tasks")
        return ", ".join(d.n(source, base_path + f"samples/{i}/tasks") for i in range(len(seen)))

    for key in ("1", "2", "4", "8", "16"):
        c = f"levels/0/configurations/{key}/"
        speed.append([ASKED[int(key)], actual("t256", c, configs[key]),
                      d.n("t256", c + "median/wall_s", "f1"), d.n("t256", c + "wall_min_max_s/0", "f1"),
                      d.n("t256", c + "wall_min_max_s/1", "f1"),
                      d.n("t256", base, "f2", "ratio", c + "median/wall_s"),
                      d.n("t256", c + "median/cpu_s", "f0")])
        real = "/".join(str(n) for n in sorted({x["tasks"] for x in configs[key]["samples"]}))
        plot.append((f"demandé {key}, réel {real}", configs[key]["median"]["wall_s"]))
    levels = d.get("thr", "levels")
    threshold = []
    for i, level in enumerate(levels):
        p = f"levels/{i}/configurations/"
        row = [d.n("thr", f"levels/{i}/dofs")]
        for k in ("2", "4", "8"):
            row += [actual("thr", p + f"{k}/", level["configurations"][k]),
                    d.n("thr", p + "1/median/wall_s", "f2", "ratio", p + f"{k}/median/wall_s")]
        threshold.append(row)

    lines = [l for l in d.text("direct").splitlines() if re.match(r"\| (plane|solid|thermal) ", l)]
    claim(len(lines) % 2 == 0 and lines, "tableau PCG / LDLᵀ lisible")
    direct, wins = [], {}
    for line in lines:
        cells = [c.strip() for c in line.strip("|").split("|")]
        case, dofs, method, seconds, rss = cells[:5]
        wins.setdefault(case, {})[method] = float(seconds)
        direct.append([f"<code>{esc(case)}</code>",
                       d.lit("direct", dofs), method.replace("LDLt", "LDLᵀ"), d.lit("direct", seconds),
                       d.lit("direct", rss), d.lit("direct", cells[6])])
    claim(wins["plane 2D 800x40"]["LDLt"] < wins["plane 2D 800x40"]["PCG"]
          and wins["solid 3D 80x4x4"]["LDLt"] < wins["solid 3D 80x4x4"]["PCG"]
          and wins["solid 3D 20x20x20"]["LDLt"] > wins["solid 3D 20x20x20"]["PCG"],
          "LDLᵀ gagne sur les maillages élancés et perd en 3D compacte")
    return f"""
<section id="solveurs"><h2>PCG et LDLᵀ, parallélisme</h2>
<h3>Threads du PCG</h3>
<p>Cas 2D, trois tours mélangés, machine chargée. L'accélération est le rapport des médianes à une
tâche et à la configuration demandée. Les tâches réelles sont données tour par tour quand elles varient :
la plus grande demande n'a pas toujours été satisfaite, à cause de la largeur du pool de Blood.</p>
{bars("fig-thr", "PCG 2D : temps total médian selon le nombre de tâches",
      "Quatre tâches sont plus lentes qu'une ; huit sont plus rapides.", plot, "s")}
{table("Effet des tâches", ["tâches demandées", "tâches réelles", "médiane (s)", "min (s)", "max (s)", "accélération", "CPU (s)"],
       speed, d.ref("t256"))}
<p>À huit tâches, le temps total médian diminue. Le temps CPU médian vaut {cpu_ratio} fois celui à une tâche.
Les plages de temps observées à une et huit tâches se chevauchent. À quatre tâches, même l’essai
le plus rapide prend plus de temps que tous les essais à une ou huit tâches.
Le réglage par défaut reste une tâche.</p>
{table("Petits systèmes : tâches réelles et accélération médiane, seuil désactivé",
       ["DDL", "réelles (deux demandées)", "accélération", "réelles (quatre demandées)", "accélération",
        "réelles (huit demandées)", "accélération"], threshold, d.ref("thr"))}
<h3>Gradient conjugué contre factorisation directe</h3>
<p>Ce tableau n'existe qu'en texte dans la documentation. Il précède la fusion avec le PCG parallèle,
vient d'une seule campagne sur machine chargée, avec la médiane de trois essais par ligne, solveur à une
tâche. Il n'a pas été refait. Retenir les ordres de grandeur.</p>
{table("PCG et LDLᵀ, temps et mémoire du processus", ["cas", "DDL", "méthode", "temps (s)", "médiane des pics RSS (Mio)",
       "itérations"], direct, d.ref("direct"))}
<p>Sur les maillages élancés, où le PCG demande des milliers d'itérations, LDLᵀ est plus rapide. Sur
le 3D compact, le profil grossit et le PCG l'emporte en temps et en mémoire. La limite mémoire de
<code>--direct</code> ne couvre que le facteur.</p>
</section>
"""


def cast3m(d):
    cases = d.get("c3m", "cases")
    claim({name: set(case["levels"]) for name, case in cases.items()} == C3M_LEVELS,
          "les six cas Cast3M sont tous présents, avec tous leurs niveaux")
    limit = d.get("c3m", "thresholds/field_gap")
    rows = []
    for name, case in cases.items():
        for level, item in case["levels"].items():
            claim(not item["failures"] and all(v <= limit for v in item["catory_against_cast3m"].values()),
                  "les écarts à Cast3M sont sous le seuil")
            p = f"cases/{name}/levels/{level}/"
            rows.append([CASE_NAMES[name], d.n("c3m", p + "elements"),
                         d.n("c3m", p + "catory_against_cast3m/primary", "s2"),
                         d.n("c3m", p + "catory_against_cast3m/secondary", "s2"),
                         d.n("c3m", p + "catory_against_cast3m/reaction", "s2"),
                         d.n("c3m", p + "cast3m_against_analytic/primary_nodal_rms", "s3"),
                         d.n("c3m", p + "cast3m_against_analytic/secondary_centroid_rms", "s3")])
    bend = "cases/bending_solid/levels/4/cast3m_against_analytic/"
    version = d.s("c3m", "cases/bending_solid/levels/4/cast3m/cast3m_version")
    return f"""
<section id="cast3m"><h2>Cast3M en boîte noire</h2>
<p>Version comparée : Cast3M {version}. Cast3M est utilisé uniquement par sa ligne de commande, avec des programmes Gibiane générés pour
cette comparaison : mêmes nœuds, éléments, matériau, valeurs imposées et forces nodales. Aucune
implémentation du CEA n'a été lue. Les opérateurs de chargement de Cast3M ne sont donc
<strong>pas</strong> testés. Cast3M tournait dans un invité macOS arm64 émulé par QEMU, sans réseau :
ce n'est <strong>pas</strong> une mesure native sur Mac et aucun temps n'en est tiré. Seule la synthèse
publique des écarts est utilisée ici : la commande <code>verify</code> la recontrôle sans réécrire,
mais demande des sorties Cast3M produites par le lecteur, qui ne sont pas publiées.</p>
{table("Catory face à Cast3M (écarts relatifs, Cast3M en référence) et erreurs de Cast3M face à la solution exacte",
       ["cas", "éléments", "écart nœuds", "écart éléments", "écart réactions", "erreur Cast3M nœuds",
        "erreur Cast3M éléments"], rows, d.ref("c3m"))}
<p>Tous les écarts restent sous {d.n("c3m", "thresholds/field_gap", "s1")}. L'accord ne valide pas la
précision : en flexion T4 au niveau comparé, les deux programmes commettent
{d.n("c3m", bend + "primary_nodal_rms", "f0", "pct")}&nbsp;% d'erreur en déplacement et
{d.n("c3m", bend + "secondary_centroid_rms", "f0", "pct")}&nbsp;% en contrainte. Le niveau de flexion
suivant n'a pas été exécuté (limite de durée du lanceur, selon la documentation de la comparaison).</p>
</section>
"""


def public_cases(d):
    """Cas publiés par des tiers. Sans résultat enregistré, seule la référence est affichée."""
    public = d.data("cases")
    if not public:
        return ["<p>Aucun cas de référence publié par un tiers n'est encore reproduit.</p></section>"]
    out = []
    for i, case in enumerate(public):
        out.append(f'<h3>{esc(case["title"])}</h3><p>Référence : <cite class="ref">{esc(case["reference"])}</cite></p>')
        for group, caption in (("parameters", "Données du problème"), ("quantities", "Valeurs de référence")):
            rows = [[f'<cite class="ref">{esc(q["name"])}</cite>', esc(q["unit"]),
                     d.n("cases", f"{i}/{group}/{j}/value", "g")] for j, q in enumerate(case.get(group, []))]
            if rows:
                out.append(table(f'{caption} : {esc(case["title"])}', ["grandeur", "unité", "valeur"], rows,
                                 d.ref("cases")))
        result = case.get("result")
        if result is None:
            out.append("<p><strong>Aucun résultat Catory enregistré pour ce cas.</strong> "
                       f'<cite class="ref">{esc(case["protocol"])}</cite></p>')
            continue
        key = f"public{i}"
        SOURCES[key] = (result["file"], result["command"])
        for path, expected in result["require"].items():
            claim(d.get(key, path) == expected, f"{case['title']} : {path} vaut {expected}")
        levels = d.get(key, result["levels"])
        claim(levels, f"{case['title']} : au moins un niveau calculé")
        if result["file"].startswith("plane/validation/le1/"):
            ref = d.get(key, "case/reference_sigma_yy_D_Pa")
            claim(ref == case["quantities"][0]["value"] * 1e6, "référence LE1 cohérente")
            claim([r["n_across"] for r in levels] == [4, 8, 16, 32, 64, 128, 256, 512],
                  "les huit niveaux LE1 sont présents")
            claim(len(d.get(key, "failures")) == 1 and
                  d.get(key, "failures")[0].startswith("extrapolated self-convergence order")
                  and all(0 <= r["free_reaction_gap"] <= 1e-8 and
                          0 <= r["true_relative_residual"] <= 1e-8 for r in levels),
                  "seul le critère d’ordre de l’extrapolation LE1 a échoué")
            for stress, error, order in (
                ("sigma_yy_D_Pa", "error_vs_reference", "estimate_order"),
                ("sigma_yy_D_corner_cell_Pa", "corner_cell_error_vs_reference", "corner_order"),
            ):
                claim(all(math.isfinite(r[stress]) and r[error] == r[stress] / ref - 1 for r in levels),
                      f"les écarts LE1 correspondent aux contraintes {stress}")
                for a, b, c in zip(levels, levels[1:], levels[2:]):
                    first, second = b[stress] - a[stress], c[stress] - b[stress]
                    observed = math.log2(first / second) if first * second > 0 else None
                    stored = c[order]
                    claim((stored is None and observed is None) or
                          (observed is not None and stored is not None and
                           math.isclose(stored, observed, rel_tol=1e-12, abs_tol=1e-14)),
                          f"ordre LE1 {order} recalculé au niveau {c['n_across']}")
            claim(abs(levels[-1]["error_vs_reference"]) < 0.01 and levels[-2]["estimate_order"] is None
                  and levels[-1]["estimate_order"] < 0 and 0.8 <= levels[-1]["corner_order"] <= 1.2,
                  "accord ponctuel LE1 et échec du critère initial de convergence")
        rows = [[d.n(key, f"{result['levels']}/{j}/{c['path']}", c["format"], c.get("op", ""))
                 for c in result["columns"]] for j in range(len(levels))]
        out.append(table(f'Résultats Catory : {esc(case["title"])}', [esc(c["label"]) for c in result["columns"]],
                         rows, d.ref(key)))
        out.append(f'<p><cite class="ref">{esc(case["protocol"])}</cite></p>')
        if result["file"].startswith("plane/validation/le1/"):
            last = f"{result['levels']}/{len(levels) - 1}/"
            out.append(f"""<p>Sur les trois maillages les plus fins, l’ordre observé vaut
{d.n(key, last + "estimate_order", "f3")} pour l’extrapolation et
{d.n(key, last + "corner_order", "f3")} pour la cellule de coin seule.</p>""")
    out.append("</section>")
    return out


def outlook(d):
    last = len(d.get("s3d", "stages")) - 1
    r = f"stages/{last}/runs/0/"
    out = [f"""
<section id="plateformes"><h2>Linux mesuré, Mac non mesuré</h2>
<p>Toutes les mesures de temps et de mémoire viennent de Linux x86-64. Le banc de portabilité contient
des chemins macOS testés avec des réponses simulées, jamais sur un Mac. La portabilité sur Apple
Silicon est une cible, pas un résultat.</p>
</section>

<section id="gpu"><h2>GPU et non-linéaire</h2>
<p>Aucun code GPU ni non linéaire n'est mesuré. Les données disponibles indiquent seulement où irait
l'effort : au plus grand cube, la résolution prend {d.n("s3d", r + "solve_s", "f0")}&nbsp;s sur
{d.n("s3d", r + "total_s", "f0")}&nbsp;s, contre {d.n("s3d", r + "assembly_s", "f0")}&nbsp;s d'assemblage.
Un gain de noyau GPU resterait à démontrer contre les transferts, la précision en double et le
préconditionneur ; ces données ne permettent pas de l'estimer. Le non-linéaire demanderait d'abord
des cas de référence : rien ici ne permet de le juger.</p>
</section>

<section id="cas-publics"><h2>Cas publics de référence</h2>"""]
    out += public_cases(d)
    out.append("""
<section id="limites"><h2>Limites générales</h2>
<ul>
<li>Élasticité et conduction linéaires ; la plasticité reste limitée au point matériel uniaxial et à la barre 1D ; maillages écrits à la main ou par script, sans mailleur ni import.</li>
<li>Couplage thermique stationnaire unidirectionnel limité aux T3 en contraintes planes, avec un ou plusieurs matériaux isotropes par élément et leur propre dilatation α ; rien en 3D, en transitoire ni en retour thermique.</li>
<li>T3 et T4 rigides en flexion et proches du verrouillage quand ν approche un demi ; aucun estimateur d'erreur.</li>
<li>Maillages structurés pour les études de convergence ; rien sur les singularités ni les maillages très distordus.</li>
<li>Assemblage, contraintes et écriture séquentiels ; LDLᵀ monofil.</li>
<li>Temps sur machine chargée, souvent un seul essai : ni référence de performance, ni loi d'échelle.</li>
<li>Les jeux de résultats proviennent de constructions différentes des sources.</li>
</ul>
</section>""")
    return "".join(out)


def reproduce(d):
    claim(d.get("s3d", "source/solver_sources_modified") is False, "le moteur 3D mesuré est sans modification")
    builds = [
        ("bend", "environment/solver_sources_sha256"), ("cmp", "sources_sha256"),
        ("c3m", "catory_sources_sha256"),
        ("thermo", "environment/solver_sources_sha256"),
        ("thermo", "environment/plane_sources_sha256"),
        ("thermo", "environment/thermal_sources_sha256"),
        ("thermo", "environment/plane_binary_sha256"),
        ("thermo", "environment/thermal_binary_sha256"),
        ("bilayer", "environment/solver_sources_sha256"),
        ("bilayer", "environment/plane_sources_sha256"),
        ("bilayer", "environment/thermal_sources_sha256"),
        ("bilayer", "environment/plane_binary_sha256"),
        ("bilayer", "environment/thermal_binary_sha256"),
        ("s3d", "source/engine_matches_commit"), ("s3d", "source/binary_sha256"),
        ("s3dh", "source/binary_sha256"),
        ("m2d", "environment/solver_sources_sha256"), ("m2dv", "environment/solver_sources_sha256"),
        ("t256", "environment/solver_sources_sha256"), ("thr", "environment/solver_sources_sha256"),
        ("port", "versions/sources_sha256"), ("bar", "meta/binary_sha256"),
        ("plastic", "provenance/point_sources_sha256"),
        ("plastic", "provenance/binary_sha256"),
    ]
    labels = {"environment/solver_sources_sha256": "sources", "sources_sha256": "sources",
              "catory_sources_sha256": "sources", "source/engine_matches_commit": "commit public du moteur",
              "source/binary_sha256": "binaire", "versions/sources_sha256": "sources",
              "meta/binary_sha256": "binaire",
              "environment/plane_sources_sha256": "sources plan",
              "environment/thermal_sources_sha256": "sources thermique",
              "environment/plane_binary_sha256": "binaire plane",
              "environment/thermal_binary_sha256": "binaire thermal",
              "provenance/point_sources_sha256": "sources plastic",
              "provenance/binary_sha256": "binaire plastic"}
    rows = [[f"<code>{esc(SOURCES[k][0])}</code>", labels[p],
             f'<code><data value="{esc(d.get(k, p))}" data-s="{k}" data-p="{p}" data-op="str">'
             f"{esc(d.get(k, p))[:16]}</data></code>"] for k, p in builds]
    for k, _ in builds:
        d.ref(k)
    env = [["processeur", d.s("s3d", "environment/cpu")], ["noyau Linux", d.s("s3d", "environment/kernel")],
           ["Blood", d.s("s3d", "environment/blood")], ["Clang", d.s("s3d", "environment/clang")],
           ["Python", d.s("s3d", "environment/python")]]
    refresh = """<p>Pour mettre l'article à jour après une nouvelle mesure : remplacer le fichier de résultats,
puis lancer les deux commandes ci-dessous. La construction échoue si une phrase n'est plus soutenue par
les chiffres ; il faut alors revoir le texte et le générateur.</p>
<pre>python3 -I article/build.py
python3 -m unittest discover -s article -v</pre>"""
    head = ('<section id="reproduction"><h2>Constructions et environnement</h2>'
            + table("Empreinte (début) de la construction mesurée", ["fichier", "nature", "SHA"], rows)
            + table("Environnement de l'échelle 3D", ["élément", "version"], env, d.ref("s3d")) + refresh
            + "</section>")
    items = "".join(f'<li id="src-{k}"><span class="ref">[{i}]</span> <code>{esc(SOURCES[k][0])}</code><br>commande : '
                    f"<code>{esc(SOURCES[k][1])}</code></li>" for i, k in enumerate(d.used, 1))
    return head + f"""<section id="sources"><h2>Sources des chiffres</h2>
<p>Chemins relatifs à la racine du dépôt Catory. <code>$W</code> désigne le binaire témoin, construit
comme décrit dans <code>perf/pcg/README.md</code>. Pour reproduire la seconde campagne du cube,
utiliser la révision publique <code>3faf77e</code> indiquée dans
<code>solid/validation/scale3d/README.md</code>. Sur une version plus récente, la même commande
mesure le moteur installé.</p><ul class="sources">{items}</ul></section>"""


STYLE = """
:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--soft:#5c5c5c;--rule:#d9d9d9;--s1:#257de0;--s2:#c75318}
@media (prefers-color-scheme:dark){:root{--bg:#171717;--ink:#ededed;--soft:#a8a8a8;--rule:#3b3b3b;--s1:#3b92ee;--s2:#e76624}}
body{background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif;max-width:52rem;margin:0 auto;padding:1.5rem}
h1{font-size:1.7rem;line-height:1.25}h2{margin-top:2.5rem;border-bottom:1px solid var(--rule)}
a{color:var(--s1)}.ref{font-size:.75em;text-decoration:none}
.eq{margin:.8rem 0;padding:.5rem .9rem;border-left:3px solid var(--rule);overflow-x:auto;font-family:serif}
.scroll{overflow-x:auto;margin:1rem 0}table{border-collapse:collapse;font-size:.82rem;width:100%}
caption{text-align:left;color:var(--soft);padding-bottom:.3rem}
th,td{border-bottom:1px solid var(--rule);padding:.25rem .5rem;text-align:right;font-variant-numeric:tabular-nums}
#statut td{text-align:left;vertical-align:top}tbody th{vertical-align:top;text-align:left;font-weight:normal}thead th:first-child{text-align:left}
figure{margin:1rem 0}figcaption,.legend{color:var(--soft);font-size:.82rem}
.legend span{margin-right:1.2rem}.legend i{display:inline-block;width:.8em;height:.8em;margin-right:.3em}
.legend i.s1{background:var(--s1);border-radius:50%}.legend i.s2{background:var(--s2)}
cite{font-style:normal}cite.ref{font-size:1em}svg{width:100%;height:auto}svg text{fill:var(--soft);font-size:12px}.grid{stroke:var(--rule);stroke-width:1}
.line{fill:none;stroke-width:2}.line.s1{stroke:var(--s1)}.line.s2{stroke:var(--s2);stroke-dasharray:6 3}
.mark.s1{fill:var(--s1)}.mark.s2{fill:var(--s2)}.arrow{fill:var(--soft)}
code,pre{font-size:.85em;overflow-wrap:anywhere}pre{white-space:pre-wrap}.sources{list-style:none;padding:0}
@media print{:root{--bg:#fff;--ink:#000;--soft:#333;--rule:#bbb;--s1:#1a5fb4;--s2:#a8430f}
body{max-width:none;font-size:10pt;padding:0}figure,tr,.eq{break-inside:avoid}h2,h3,caption{break-after:avoid}
.scroll{overflow:visible}table{font-size:7.5pt}a{color:inherit}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def render(root=ROOT):
    d = Doc(root)
    for key in [k for k in SOURCES if k.startswith("public")]:
        del SOURCES[key]
    # L'ordre des sections fixe la numérotation des sources.
    sections = [intro(d), model(d), convergence(d), thermoelastic(d), bilayer(d), plastic(d),
                scale(d), costs(d), solvers(d), cast3m(d), outlook(d)]
    sections.append(reproduce(d))
    toc = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in
                  re.findall(r'<section id="([^"]+)"><h2>(.*?)</h2>', "".join(sections), re.S)
                  for t in [re.sub(r"<[^>]+>", "", t)])
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Catory : vérification et coût d'un solveur d'éléments finis écrit en Blood</title>
<style>{STYLE}</style>
</head>
<body>
<main>
<h1>Catory : vérification et coût d'un solveur d'éléments finis écrit en Blood</h1>
<p>Rapport technique pour ingénieurs. Généré depuis les résultats enregistrés du dépôt.</p>
<nav aria-label="Sommaire"><ol>{toc}</ol></nav>
{"".join(sections)}
</main>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="échoue si catory.html n'est plus à jour")
    options = parser.parse_args(argv)
    page = render()
    if options.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != page:
            print("article/catory.html n'est pas à jour", file=sys.stderr)
            return 1
        return 0
    # Path.write_text n'accepte `newline` qu'à partir de Python 3.10.
    with OUT.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
